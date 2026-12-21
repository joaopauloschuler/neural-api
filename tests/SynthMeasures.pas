unit SynthMeasures;
(*
The measures of a signal as tests/fixtures/synth/README.md defines them for
sounds.json and instruments.json (sample count, channels, peak, RMS, loudest
400 ms, band shares, centroid, energy per quarter), and the two comparison rules
of those files: exact (within exact_rule) and range (inside the observed range
widened as range_margins and range_widening say). Shared by the instrument tests
(S4), the render tests (S5) and the sound effect tests (S6); also the fixtures'
input formulas, and the checks of scores kept for every test that reads them again.
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Math, fpjson, jsonparser, neuralsynthdsp, neuralsynthscore, neuralsynthrender, neuralsynthcheck;

const
  csSynthBandCount = 10;
  csSynthQuarterCount = 4;
  // exact_rule of the fixtures: relative for peak, rms and centroid; absolute for the rest.
  csExactRelative = 1e-5;
  csExactLufs = 1e-4;
  csExactShare = 1e-6;
  // The thread count of SynthKeptCheck's renders and checks.
  csSynthKeptThreads = 8;

type
  { The README's measures of one signal. Lufs: the loudest 400 ms (NegInfinity for
    silence), set only when HasLufs. }
  // Coded by Claude (AI).
  TSynthMeasures = record
    Samples, Channels: integer;
    Peak, Rms, CentroidHz: Double;
    BandShares: array[0..csSynthBandCount - 1] of Double;
    EnergyQuarters: array[0..csSynthQuarterCount - 1] of Double;
    HasLufs: boolean;
    Lufs: Double;
  end;

  { Largest errors of an exact comparison, per measure (relative for peak, rms and
    centroid; absolute for loudness, band shares and quarters), and whether it passes. }
  // Coded by Claude (AI).
  TSynthExactErrors = record
    SamplesEqual: boolean;
    Peak, Rms, Centroid, Lufs, BandShare, Quarter: Double;
    Passed: boolean;
  end;

  { A range comparison: the measures outside their widened range, and the measure that
    used most of its allowance (Use: 0 inside the observed range, 1 at the widened limit). }
  // Coded by Claude (AI).
  TSynthRangeResult = record
    Outside: string;
    WorstName: string;
    WorstUse: Double;
    CheckCount: integer;
  end;

// The measures of Channels (equal lengths); the loudness too when WithLufs.
function SynthMeasuresOf(var Fft: TSynthFFT; const Channels: TSynthChannels; WithLufs: boolean): TSynthMeasures;
// A fixture's measures object (a `reference`); loudness null is NegInfinity.
function SynthMeasuresFromJson(Measures: TJSONObject): TSynthMeasures;
function SynthExactErrors(const Actual, Reference: TSynthMeasures): TSynthExactErrors;
{ Actual against Range (a fixture's `range` object), widened by Allowance (its `allowance`,
  per measure in its unit) or, without one (nil), by Margins (`range_margins`) and Widening. }
function SynthRangeCheck(const Actual, Reference: TSynthMeasures; Range, Margins: TJSONObject;
  Widening: Double; Allowance: TJSONObject = nil): TSynthRangeResult;
// The path of tests/fixtures/synth/Relative (run from the repo root or from tests/); raises when missing.
function SynthFixturePath(const Relative: string): string;
{ A score file of scores/manifest.json: "beds/<name>.json" is the template examples/Synth/templates/<name>.json
  (the product's copy, the only one), any other "<group>/<name>.json" is under tests/fixtures/synth/scores. }
function SynthScorePath(const ManifestFile: string): string;
// tests/fixtures/synth/Relative parsed; the caller frees it.
function SynthFixtureJson(const Relative: string): TJSONData;
// A fixture's array of numbers.
function SynthFloatsOf(Values: TJSONArray): TSynthSignal;
// The input of a fixture case from its formula (README "dsp.json: inputs as formulas").
function SynthBuildInput(Spec: TJSONObject): TSynthChannels;
// Whether the environment variable NEURAL_SLOW_TESTS is 1: the synth tests' Slow classes are registered too.
function SynthSlowTests: boolean;
{ SynthCheckScore (csSynthKeptThreads, Bars when given, Hop) of the score ScoreText named Origin, and its render;
  checked once per run for the same text, name, bars and hop (0: the hop SynthCheckFrameHop gives). }
function SynthKeptCheck(const ScoreText, Origin: string; const Bars: string; Hop: integer;
  out Render: TSynthRender): TSynthCheckReport;

implementation

type
  // A check SynthKeptCheck made: Key (the score's text, name and bars), its report (and hop) and render.
  // Coded by Claude (AI).
  TKeptCheck = record
    Key: string;
    Report: TSynthCheckReport;
    Render: TSynthRender;
  end;

var
  KeptChecks: array of TKeptCheck;

const
  csBandEdges: array[0..csSynthBandCount] of Double =
    (0.0, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0, 48000.0);

function SynthFixturePath(const Relative: string): string;
begin
  Result := 'fixtures' + DirectorySeparator + 'synth' + DirectorySeparator + Relative;
  if not FileExists(Result) then
    Result := 'tests' + DirectorySeparator + Result;
  if not FileExists(Result) then
    raise Exception.Create('Fixture not found: synth/' + Relative + ' (run tools/synth_fixture.py).');
end;

function SynthScorePath(const ManifestFile: string): string;
const
  csBedsPrefix = 'beds/';
var
  TemplateFile: string;
begin
  if Copy(ManifestFile, 1, Length(csBedsPrefix)) <> csBedsPrefix then
    Exit(SynthFixturePath('scores' + DirectorySeparator + ManifestFile));
  TemplateFile := 'examples' + DirectorySeparator + 'Synth' + DirectorySeparator + 'templates' + DirectorySeparator +
    Copy(ManifestFile, Length(csBedsPrefix) + 1, MaxInt);
  Result := TemplateFile;
  if not FileExists(Result) then Result := '..' + DirectorySeparator + TemplateFile;
  if not FileExists(Result) then
    raise Exception.Create('Template not found: ' + TemplateFile + ' (run from the repo root or from tests/).');
end;

function SynthFixtureJson(const Relative: string): TJSONData;
var
  Text: TStringStream;
begin
  Text := TStringStream.Create('');
  try
    Text.LoadFromFile(SynthFixturePath(Relative));
    Result := GetJSON(Text.DataString);
  finally
    Text.Free;
  end;
end;

function SynthSlowTests: boolean;
begin
  Result := GetEnvironmentVariable('NEURAL_SLOW_TESTS') = '1';
end;

function SynthKeptCheck(const ScoreText, Origin: string; const Bars: string; Hop: integer;
  out Render: TSynthRender): TSynthCheckReport;
var
  Key: string;
  KeptPos: integer;
  Score: TSynthScore;
  Options: TSynthRenderOptions;
begin
  Key := ScoreText + '|' + ChangeFileExt(ExtractFileName(Origin), '') + '|' + Bars;
  for KeptPos := 0 to High(KeptChecks) do
    if (KeptChecks[KeptPos].Key = Key) and ((Hop = KeptChecks[KeptPos].Report.Spectrogram.Hop) or ((Hop = 0) and
      (KeptChecks[KeptPos].Report.Spectrogram.Hop = SynthCheckFrameHop(KeptChecks[KeptPos].Report.Seconds)))) then
    begin
      Render := KeptChecks[KeptPos].Render;
      Exit(KeptChecks[KeptPos].Report);
    end;
  Score := SynthReadScore(ScoreText, Origin);
  Options := SynthDefaultRenderOptions;
  Options.ThreadCount := csSynthKeptThreads;
  if Bars <> '' then
  begin
    Options.Bars := SynthParseBarRange(Bars, Score);
    Options.HasBars := True;
  end;
  Result := SynthCheckScore(Score, Options, Hop, Render);
  SetLength(KeptChecks, Length(KeptChecks) + 1);
  KeptChecks[High(KeptChecks)].Key := Key;
  KeptChecks[High(KeptChecks)].Report := Result;
  KeptChecks[High(KeptChecks)].Render := Render;
end;

function SynthFloatsOf(Values: TJSONArray): TSynthSignal;
var
  ValuePos: integer;
begin
  Result := nil;
  SetLength(Result, Values.Count);
  for ValuePos := 0 to Values.Count - 1 do
    Result[ValuePos] := Values[ValuePos].AsFloat;
end;

function SynthBuildInput(Spec: TJSONObject): TSynthChannels;
var
  SampleCount, ChannelCount, PartPos, ChannelPos, SamplePos, FirstPos, LastPos: integer;
  Part: TJSONObject;
  Amp, Hz, Phase, Step: Double;
  TwoPi: Double;
begin
  Result := nil;
  TwoPi := 2 * Pi;
  SampleCount := Spec.Integers['n'];
  ChannelCount := Spec.Get('channels', 1);
  SetLength(Result, ChannelCount);
  for ChannelPos := 0 to ChannelCount - 1 do
    SetLength(Result[ChannelPos], SampleCount);
  if Spec.Strings['kind'] = 'impulse' then
    Result[0][Spec.Integers['at']] := Spec.Floats['amp']
  else if Spec.Strings['kind'] = 'impulses' then
    for PartPos := 0 to Spec.Arrays['parts'].Count - 1 do
    begin
      Part := Spec.Arrays['parts'].Objects[PartPos];
      Result[Part.Get('ch', 0)][Part.Integers['at']] := Part.Floats['amp'];
    end
  else if Spec.Strings['kind'] = 'geomramp' then
    for SamplePos := 0 to SampleCount - 1 do
      Result[0][SamplePos] := Spec.Floats['from'] * Power(Spec.Floats['to'] / Spec.Floats['from'], SamplePos / (SampleCount - 1))
  else if Spec.Strings['kind'] = 'linspace' then
  begin
    Step := (Spec.Floats['to'] - Spec.Floats['from']) / (SampleCount - 1);
    for SamplePos := 0 to SampleCount - 1 do
      Result[0][SamplePos] := SamplePos * Step + Spec.Floats['from'];
    Result[0][SampleCount - 1] := Spec.Floats['to'];
  end
  else
    for PartPos := 0 to Spec.Arrays['parts'].Count - 1 do
    begin
      Part := Spec.Arrays['parts'].Objects[PartPos];
      ChannelPos := Part.Get('ch', 0);
      Amp := Part.Floats['amp'];
      Hz := Part.Floats['hz'];
      Phase := Part.Get('phase', 0.0);
      FirstPos := Part.Get('from', 0);
      LastPos := Part.Get('to', SampleCount) - 1;
      for SamplePos := FirstPos to LastPos do
        Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] +
          Amp * Sin(TwoPi * Hz * SamplePos / 48000 + Phase);
    end;
end;

function SynthMeasuresOf(var Fft: TSynthFFT; const Channels: TSynthChannels; WithLufs: boolean): TSynthMeasures;
var
  Power, Energy, Re, Im: TSynthSignal;
  SampleCount, ChannelPos, SamplePos, BinPos, BandPos, QuarterPos, BinCount: integer;
  Total, SampleSeconds, BinStep, Hz, Whole, WeightedSum: Double;
  Bounds: array[0..csSynthQuarterCount] of integer;
begin
  Result := Default(TSynthMeasures);
  SampleCount := Length(Channels[0]);
  Result.Samples := SampleCount;
  Result.Channels := Length(Channels);
  BinCount := SampleCount div 2 + 1;
  SetLength(Power, BinCount);
  SetLength(Energy, SampleCount);
  for ChannelPos := 0 to High(Channels) do
  begin
    SynthRealFFT(Fft, Channels[ChannelPos], Re, Im);
    for BinPos := 0 to BinCount - 1 do
      Power[BinPos] := Power[BinPos] + Sqr(Re[BinPos]) + Sqr(Im[BinPos]);
    for SamplePos := 0 to SampleCount - 1 do
    begin
      Energy[SamplePos] := Energy[SamplePos] + Sqr(Channels[ChannelPos][SamplePos]);
      Result.Peak := Max(Result.Peak, Abs(Channels[ChannelPos][SamplePos]));
    end;
  end;
  Whole := 0;
  for SamplePos := 0 to SampleCount - 1 do Whole := Whole + Energy[SamplePos];
  Result.Rms := Sqrt(Whole / (Int64(SampleCount) * Length(Channels)));
  // numpy.fft.rfftfreq(n, 1 / 48000): bin k at k * (1 / (n * (1 / 48000))), each step in Double
  // as numpy does it (a bin can sit exactly on a band edge: 1000 Hz is bin 550 of 26400 samples).
  SampleSeconds := 1.0;
  SampleSeconds := SampleSeconds / csSynthRate; // at run time: a folded constant may be Single or Extended
  BinStep := 1.0 / (SampleCount * SampleSeconds);
  Total := 0;
  for BinPos := 0 to BinCount - 1 do Total := Total + Power[BinPos];
  if Total = 0 then Total := 1.0;
  WeightedSum := 0;
  for BinPos := 0 to BinCount - 1 do
  begin
    Hz := BinPos * BinStep;
    WeightedSum := WeightedSum + Hz * Power[BinPos];
    for BandPos := 0 to csSynthBandCount - 1 do
      if (Hz >= csBandEdges[BandPos]) and (Hz < csBandEdges[BandPos + 1]) then
        Result.BandShares[BandPos] := Result.BandShares[BandPos] + Power[BinPos];
  end;
  for BandPos := 0 to csSynthBandCount - 1 do
    Result.BandShares[BandPos] := Result.BandShares[BandPos] / Total;
  Result.CentroidHz := WeightedSum / Total;
  for QuarterPos := 0 to csSynthQuarterCount do
    Bounds[QuarterPos] := Round(QuarterPos * SampleCount / 4);
  if Whole = 0 then Whole := 1.0;
  for QuarterPos := 0 to csSynthQuarterCount - 1 do
  begin
    for SamplePos := Bounds[QuarterPos] to Bounds[QuarterPos + 1] - 1 do
      Result.EnergyQuarters[QuarterPos] := Result.EnergyQuarters[QuarterPos] + Energy[SamplePos];
    Result.EnergyQuarters[QuarterPos] := Result.EnergyQuarters[QuarterPos] / Whole;
  end;
  Result.HasLufs := WithLufs;
  if WithLufs then Result.Lufs := SynthLoudness(Fft, Channels);
end;

function SynthMeasuresFromJson(Measures: TJSONObject): TSynthMeasures;
var
  ValuePos: integer;
begin
  Result := Default(TSynthMeasures);
  Result.Samples := Measures.Integers['samples'];
  Result.Channels := Measures.Integers['channels'];
  Result.Peak := Measures.Floats['peak'];
  Result.Rms := Measures.Floats['rms'];
  Result.CentroidHz := Measures.Floats['centroid_hz'];
  for ValuePos := 0 to csSynthBandCount - 1 do
    Result.BandShares[ValuePos] := Measures.Arrays['band_shares'].Floats[ValuePos];
  for ValuePos := 0 to csSynthQuarterCount - 1 do
    Result.EnergyQuarters[ValuePos] := Measures.Arrays['energy_quarters'].Floats[ValuePos];
  Result.HasLufs := Measures.IndexOfName('loudest_400ms_lufs') >= 0;
  if Result.HasLufs then
    if Measures.Elements['loudest_400ms_lufs'].JSONType = jtNull then
      Result.Lufs := NegInfinity
    else
      Result.Lufs := Measures.Floats['loudest_400ms_lufs'];
end;

function RelativeError(Actual, Reference: Double): Double;
begin
  Result := Abs(Actual - Reference) / Max(Abs(Reference), 1e-300);
end;

function SynthExactErrors(const Actual, Reference: TSynthMeasures): TSynthExactErrors;
var
  ValuePos: integer;
begin
  Result := Default(TSynthExactErrors);
  Result.SamplesEqual := (Actual.Samples = Reference.Samples) and (Actual.Channels = Reference.Channels);
  Result.Peak := RelativeError(Actual.Peak, Reference.Peak);
  Result.Rms := RelativeError(Actual.Rms, Reference.Rms);
  Result.Centroid := RelativeError(Actual.CentroidHz, Reference.CentroidHz);
  if Reference.HasLufs then
  begin
    if IsInfinite(Reference.Lufs) or IsInfinite(Actual.Lufs) then
    begin
      if IsInfinite(Reference.Lufs) <> IsInfinite(Actual.Lufs) then Result.Lufs := Infinity;
    end
    else
      Result.Lufs := Abs(Actual.Lufs - Reference.Lufs);
  end;
  for ValuePos := 0 to csSynthBandCount - 1 do
    Result.BandShare := Max(Result.BandShare, Abs(Actual.BandShares[ValuePos] - Reference.BandShares[ValuePos]));
  for ValuePos := 0 to csSynthQuarterCount - 1 do
    Result.Quarter := Max(Result.Quarter, Abs(Actual.EnergyQuarters[ValuePos] - Reference.EnergyQuarters[ValuePos]));
  Result.Passed := Result.SamplesEqual and (Result.Peak <= csExactRelative) and (Result.Rms <= csExactRelative) and
    (Result.Centroid <= csExactRelative) and (Result.Lufs <= csExactLufs) and (Result.BandShare <= csExactShare) and
    (Result.Quarter <= csExactShare);
end;

type
  TMeasureUnit = (muPlain, muDecibel, muOctave);

function InUnit(Value: Double; MeasureUnit: TMeasureUnit): Double;
begin
  case MeasureUnit of
    muDecibel: Result := 20 * Log10(Max(Value, 1e-30));
    muOctave: Result := Log2(Max(Value, 1e-30));
  else
    Result := Value;
  end;
end;

{ Value against [ObservedLow, ObservedHigh] widened (in MeasureUnit) by Given if it is not
  negative, else by Margin plus Widening times its width; recorded in Check. }
procedure CheckOne(var Check: TSynthRangeResult; const MeasureName: string; Value, ObservedLow, ObservedHigh, Margin, Widening: Double;
  MeasureUnit: TMeasureUnit; Given: Double);
var
  UnitValue, UnitLow, UnitHigh, Extra, Use: Double;
begin
  Inc(Check.CheckCount);
  UnitValue := InUnit(Value, MeasureUnit);
  UnitLow := InUnit(ObservedLow, MeasureUnit);
  UnitHigh := InUnit(ObservedHigh, MeasureUnit);
  if Given >= 0 then Extra := Given else Extra := Margin + Widening * (UnitHigh - UnitLow);
  Use := Max(0.0, Max(UnitLow - UnitValue, UnitValue - UnitHigh)) / Extra;
  if Use > Check.WorstUse then
  begin
    Check.WorstUse := Use;
    Check.WorstName := MeasureName;
  end;
  if Use > 1 then
    Check.Outside := Check.Outside + Format(' %s=%.6g [%.6g, %.6g]', [MeasureName, Value, ObservedLow, ObservedHigh]);
end;

function SynthRangeCheck(const Actual, Reference: TSynthMeasures; Range, Margins: TJSONObject;
  Widening: Double; Allowance: TJSONObject): TSynthRangeResult;
var
  ValuePos: integer;

  // The fixture's allowance of Key (element ValuePos of a list; -1: a single value), -1 without one.
  function Given(const Key: string; Element: integer = -1): Double;
  begin
    if Allowance = nil then Exit(-1);
    if Element < 0 then Result := Allowance.Floats[Key] else Result := Allowance.Arrays[Key].Floats[Element];
  end;

  function RangeLow(const Key: string): Double;
  begin
    Result := Range.Arrays[Key].Floats[0];
  end;

  function RangeHigh(const Key: string): Double;
  begin
    Result := Range.Arrays[Key].Floats[1];
  end;

begin
  Result := Default(TSynthRangeResult);
  Result.Outside := '';
  Inc(Result.CheckCount);
  if (Actual.Samples <> Reference.Samples) or (Actual.Channels <> Reference.Channels) then
    Result.Outside := Format(' samples/channels %d/%d, expected %d/%d',
      [Actual.Samples, Actual.Channels, Reference.Samples, Reference.Channels]);
  CheckOne(Result, 'peak', Actual.Peak, RangeLow('peak'), RangeHigh('peak'), Margins.Floats['peak_db'], Widening, muDecibel,
    Given('peak'));
  CheckOne(Result, 'rms', Actual.Rms, RangeLow('rms'), RangeHigh('rms'), Margins.Floats['rms_db'], Widening, muDecibel,
    Given('rms'));
  CheckOne(Result, 'centroid_hz', Actual.CentroidHz, RangeLow('centroid_hz'), RangeHigh('centroid_hz'),
    Log2(1 + Margins.Floats['centroid_ratio']), Widening, muOctave, Given('centroid_hz'));
  if Range.IndexOfName('loudest_400ms_lufs') >= 0 then
    CheckOne(Result, 'loudest_400ms_lufs', Actual.Lufs, RangeLow('loudest_400ms_lufs'), RangeHigh('loudest_400ms_lufs'),
      Margins.Floats['lufs'], Widening, muPlain, Given('loudest_400ms_lufs'));
  for ValuePos := 0 to csSynthBandCount - 1 do
    CheckOne(Result, Format('band_shares[%d]', [ValuePos]), Actual.BandShares[ValuePos],
      Range.Arrays['band_shares'].Arrays[ValuePos].Floats[0], Range.Arrays['band_shares'].Arrays[ValuePos].Floats[1],
      Margins.Floats['band_share'], Widening, muPlain, Given('band_shares', ValuePos));
  for ValuePos := 0 to csSynthQuarterCount - 1 do
    CheckOne(Result, Format('energy_quarters[%d]', [ValuePos]), Actual.EnergyQuarters[ValuePos],
      Range.Arrays['energy_quarters'].Arrays[ValuePos].Floats[0],
      Range.Arrays['energy_quarters'].Arrays[ValuePos].Floats[1], Margins.Floats['energy_quarter'], Widening, muPlain,
      Given('energy_quarters', ValuePos));
end;

end.
