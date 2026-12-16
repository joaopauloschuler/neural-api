unit TestNeuralSynthRender;
(*
Tests for neuralsyntheffects.pas and neuralsynthrender.pas. The effects: every
block of tests/fixtures/synth/effects.json (the Python original on formula
inputs) within its stated tolerance, and by properties (filter gains against
the S2 responses, width ends, echo on an impulse, the reverb's predelay, decay
and seed). The render: tests/fixtures/synth/render.json (a one-shot and a loop
of deterministic instruments against the Python render, sample by sample; three
pieces rendered whole and the other 17 as one bar against the original's facts;
warnings without audio), the pan and volume laws, a silent piece, bars as in the
whole piece (per track), the same samples on 1 and 8 threads, exceptions of the
same class on any thread count, the limits, cancel, and the WAV written whole.
Runs about 90 s on an 8-core Colab VM (bar 2 of 17 pieces 29 s, 2 whole pieces 16 s, 1 against 8
threads 15 s).
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}

interface

uses
  Classes, SysUtils, Math, fpcunit, testregistry, fpjson, jsonparser,
  neuralsynthdsp, neuralsynthscore, neuralsyntheffects, neuralsynthrender, SynthMeasures;

type
  TTestNeuralSynthRender = class(TTestCase)
  private
    FCancelAt: Double;
    FCancelCalls: integer;
    function CancelProgress(const Progress: TSynthRenderProgress): boolean;
    function FailingProgress(const Progress: TSynthRenderProgress): boolean;
    // render.json's block Name: length, warnings, measures, kept samples.
    procedure CheckAgainstPython(const Name: string);
  published
    procedure TestEffectCurves;
    procedure TestEffectSmooth;
    procedure TestEffectSweptFilter;
    procedure TestEffectEcho;
    procedure TestEffectWiden;
    procedure TestEffectDuckDip;
    procedure TestEffectGateWindow;
    procedure TestFilterGainsAreTheResponses;
    procedure TestWidthEnds;
    procedure TestEchoOnImpulse;
    procedure TestReverbTail;
    procedure TestOneShotMatchesPython;
    procedure TestLoopMatchesPython;
    { horizon (duck, gate, a swept filter) and time_of_flight (reverb, duck, echo, sweeps) whole:
      finite, loop length, peak, seam, warnings. }
    procedure TestWholePieces;
    // The other 15 templates, dusk_city and orchestra_test as bar 2, all at once: they render, warnings equal.
    procedure TestOtherPiecesAsOneBar;
    // SynthScoreWarnings of all 20 pieces equal the original's warnings.
    procedure TestWarningsWithoutAudio;
    procedure TestPanAndVolumeLaws;
    // Every note left out: silence, gain 1, loudness -inf, a warning.
    procedure TestSilentPiece;
    // As the original's test_bars_sound_as_in_the_whole_score, per track, plus a track with FFT effects.
    procedure TestBarsSoundAsInTheWholePiece;
    // Bar 10 of skyline (reverb, sweeps, duck, gate, caches) on 1 and 8 threads.
    procedure TestSameSamplesOnAnyThreadCount;
    // An exception from OnProgress and a refusal inside a track keep their class on 1 and 3 threads.
    procedure TestExceptionClassOnAnyThreadCount;
    procedure TestLimitsRefused;
    procedure TestCancelStopsPromptly;
    procedure TestWavWrittenWhole;
  end;

implementation

const
  { Pieces with random instruments: the peak within this of the original's (dB); over the
    20 pieces the largest difference seen was 1.35 dB (first_light). }
  csPeakToleranceDb = 2.0;
  // The original's studio check: a finished piece's true peak at most -1 dBFS (a sample peak is under it).
  csPeakCeilingDb = -1.0;
  // A one-shot's length is cut where its random tails fall silent: the original's within this.
  csOneShotLengthSeconds = 0.05;
  // render.json: the kept samples of the deterministic scores within this of the peak.
  csSampleTolerance = 1e-7;
  // The pieces render on this many threads (FPC 3.2.2 reports 1 processor on Linux: a fixed count).
  csTestThreads = 8;

var
  EffectsFixture: TJSONObject = nil;
  RenderFixture: TJSONObject = nil;

function Effects: TJSONObject;
begin
  if EffectsFixture = nil then EffectsFixture := SynthFixtureJson('effects.json') as TJSONObject;
  Result := EffectsFixture;
end;

function RenderFacts: TJSONObject;
begin
  if RenderFixture = nil then RenderFixture := SynthFixtureJson('render.json') as TJSONObject;
  Result := RenderFixture;
end;

function Cases(const BlockName: string): TJSONArray;
begin
  Result := Effects.Objects[BlockName].Arrays['cases'];
end;

function LargestDifference(const Actual, Reference: TSynthSignal): Double;
var
  SamplePos: integer;
begin
  if Length(Actual) <> Length(Reference) then Exit(Infinity);
  Result := 0;
  for SamplePos := 0 to High(Actual) do Result := Max(Result, Abs(Actual[SamplePos] - Reference[SamplePos]));
end;

function StereoDifference(const Actual: TSynthChannels; Reference: TJSONArray): Double;
begin
  Result := Max(LargestDifference(Actual[0], SynthFloatsOf(Reference.Arrays[0])),
    LargestDifference(Actual[1], SynthFloatsOf(Reference.Arrays[1])));
end;

function ChannelsPeak(const Channels: TSynthChannels): Double;
var
  ChannelPos: integer;
begin
  Result := 0;
  for ChannelPos := 0 to High(Channels) do Result := Max(Result, SynthPeak(Channels[ChannelPos]));
end;

function EnergyOf(const X: TSynthSignal; First, Last: integer): Double;
var
  SamplePos: integer;
begin
  Result := 0;
  for SamplePos := Max(First, 0) to Min(Last, High(X)) do Result := Result + Sqr(X[SamplePos]);
end;

function ScoreFile(const Relative: string): TSynthScore;
begin
  Result := SynthLoadScore(SynthScorePath(StringReplace(Relative, DirectorySeparator, '/', [rfReplaceAll])));
end;

function Rendered(const Score: TSynthScore; ThreadCount: integer = 1): TSynthRender;
var
  Options: TSynthRenderOptions;
begin
  Options := SynthDefaultRenderOptions;
  Options.ThreadCount := ThreadCount;
  Result := SynthRenderScore(Score, Options);
end;

function SameChannels(const A, B: TSynthChannels): boolean;
var
  ChannelPos, SamplePos: integer;
begin
  Result := (Length(A) = Length(B));
  for ChannelPos := 0 to High(A) do
  begin
    if not Result then Exit;
    Result := Length(A[ChannelPos]) = Length(B[ChannelPos]);
    if Result then
      for SamplePos := 0 to High(A[ChannelPos]) do
        if A[ChannelPos][SamplePos] <> B[ChannelPos][SamplePos] then Exit(False);
  end;
end;

// The value at Fraction (0 to 1) of X sorted, interpolated as numpy.percentile; X is reordered.
function Quantile(var X: TSynthSignal; Fraction: Double): Double;

  function Select(Rank: integer): Double;
  var
    LowPos, HighPos, Left, Right: integer;
    Pivot, Swap: Double;
  begin
    LowPos := 0;
    HighPos := Length(X) - 1;
    while LowPos < HighPos do
    begin
      Pivot := X[(LowPos + HighPos) div 2];
      Left := LowPos;
      Right := HighPos;
      while Left <= Right do
      begin
        while X[Left] < Pivot do Inc(Left);
        while X[Right] > Pivot do Dec(Right);
        if Left <= Right then
        begin
          Swap := X[Left];
          X[Left] := X[Right];
          X[Right] := Swap;
          Inc(Left);
          Dec(Right);
        end;
      end;
      if Rank <= Right then HighPos := Right
      else if Rank >= Left then LowPos := Left
      else Exit(X[Rank]);
    end;
    Result := X[Rank];
  end;

var
  Position: Double;
  Below: integer;
  BelowValue: Double;
begin
  Position := Fraction * (Length(X) - 1);
  Below := Floor(Position);
  BelowValue := Select(Below);
  if Below + 1 > High(X) then Exit(BelowValue);
  Result := BelowValue + (Select(Below + 1) - BelowValue) * (Position - Below);
end;

// check.py _seam: the step across the loop's end over the 99.9th-percentile step (under 1: no click).
function SeamRatio(const Channels: TSynthChannels): Double;
var
  Steps: TSynthSignal;
  SamplePos, SampleCount: integer;
  Jump: Double;
begin
  SampleCount := Length(Channels[0]);
  SetLength(Steps, SampleCount - 1);
  for SamplePos := 0 to SampleCount - 2 do
    Steps[SamplePos] := Max(Abs(Channels[0][SamplePos + 1] - Channels[0][SamplePos]),
      Abs(Channels[1][SamplePos + 1] - Channels[1][SamplePos]));
  Jump := Max(Abs(Channels[0][0] - Channels[0][SampleCount - 1]), Abs(Channels[1][0] - Channels[1][SampleCount - 1]));
  Result := Jump / Max(Quantile(Steps, 0.999), 1e-12);
end;

function FileBytes(const FileName: string): Int64;
var
  Stream: TFileStream;
begin
  Stream := TFileStream.Create(FileName, fmOpenRead or fmShareDenyNone);
  try
    Result := Stream.Size;
  finally
    Stream.Free;
  end;
end;

function AllFinite(const Channels: TSynthChannels): boolean;
var
  ChannelPos, SamplePos: integer;
begin
  for ChannelPos := 0 to High(Channels) do
    for SamplePos := 0 to High(Channels[ChannelPos]) do
      if IsNan(Channels[ChannelPos][SamplePos]) or IsInfinite(Channels[ChannelPos][SamplePos]) then Exit(False);
  Result := True;
end;

function JsonStrings(Values: TJSONArray): string;
var
  ValuePos: integer;
begin
  Result := '';
  for ValuePos := 0 to Values.Count - 1 do
    Result := Result + StringReplace(Values.Strings[ValuePos], 'schu-video-generator plays', 'Synth plays', []) + LineEnding;
end;

function JoinedLines(const Lines: TStringArray): string;
var
  LinePos: integer;
begin
  Result := '';
  for LinePos := 0 to High(Lines) do Result := Result + Lines[LinePos] + LineEnding;
end;

{ ----- effects.json -------------------------------------------------------------------------- }

procedure TTestNeuralSynthRender.TestEffectCurves;
var
  CasePos, PointPos: integer;
  Item: TJSONObject;
  Curve: TSynthSectionCurve;
  Expected: TSynthSignal;
  Error, Worst: Double;
begin
  Worst := 0;
  for CasePos := 0 to Cases('curves').Count - 1 do
  begin
    Item := Cases('curves').Objects[CasePos];
    Curve := Default(TSynthSectionCurve);
    Curve.Ramp := Item.Booleans['ramp'];
    SetLength(Curve.Points, Item.Arrays['points'].Count);
    for PointPos := 0 to High(Curve.Points) do
    begin
      Curve.Points[PointPos].Bar := Item.Arrays['points'].Arrays[PointPos].Floats[0];
      Curve.Points[PointPos].Value := Item.Arrays['points'].Arrays[PointPos].Floats[1];
    end;
    Expected := SynthFloatsOf(Item.Arrays['samples']);
    Error := LargestDifference(SynthCurveSamples(Curve, Item.Integers['n'], Item.Integers['bar'], Item.Booleans['octaves']),
      Expected) / Max(SynthPeak(Expected), 1e-300);
    Worst := Max(Worst, Error);
    AssertTrue(Item.Strings['name'] + ' relative error ' + FloatToStr(Error), Error <= 1e-11);
  end;
  WriteLn('effects curves: ', Cases('curves').Count, ' cases, largest relative error ', Worst:0:3);
end;

procedure TTestNeuralSynthRender.TestEffectSmooth;
var
  CasePos: integer;
  Item: TJSONObject;
  Error, Worst: Double;
begin
  Worst := 0;
  for CasePos := 0 to Cases('smooth').Count - 1 do
  begin
    Item := Cases('smooth').Objects[CasePos];
    Error := LargestDifference(SynthCurveSmoothed(SynthBuildInput(Item.Objects['input'])[0], Item.Floats['seconds'],
      Item.Booleans['wrap']), SynthFloatsOf(Item.Arrays['output']));
    Worst := Max(Worst, Error);
    AssertTrue(Item.Strings['name'] + ' error ' + FloatToStr(Error), Error <= 1e-12);
  end;
  WriteLn('effects smooth: ', Cases('smooth').Count, ' cases, largest error ', FloatToStr(Worst));
end;

procedure TTestNeuralSynthRender.TestEffectSweptFilter;
var
  CasePos: integer;
  Item: TJSONObject;
  Input: TSynthChannels;
  Fft: TSynthFFT;
  Error, Worst: Double;
begin
  Fft := Default(TSynthFFT);
  Worst := 0;
  try
    for CasePos := 0 to Cases('swept_filter').Count - 1 do
    begin
      Item := Cases('swept_filter').Objects[CasePos];
      Input := SynthBuildInput(Item.Objects['input']);
      Error := StereoDifference(SynthSweptFiltered(Fft, Input, SynthBuildInput(Item.Objects['cutoff'])[0],
        Item.Strings['kind'] = 'lowpass'), Item.Arrays['output']) / ChannelsPeak(Input);
      Worst := Max(Worst, Error);
      AssertTrue(Item.Strings['name'] + ' error ' + FloatToStr(Error), Error <= 2e-12);
    end;
  finally
    SynthFFTRelease(Fft);
  end;
  WriteLn('effects swept filter: ', Cases('swept_filter').Count, ' cases, largest error of the peak ', FloatToStr(Worst));
end;

procedure TTestNeuralSynthRender.TestEffectEcho;
var
  CasePos: integer;
  Item: TJSONObject;
  Sound: TSynthChannels;
  Echo: TSynthEcho;
  Error, Worst: Double;
begin
  Worst := 0;
  for CasePos := 0 to Cases('echo').Count - 1 do
  begin
    Item := Cases('echo').Objects[CasePos];
    Sound := SynthBuildInput(Item.Objects['input']);
    Echo := Default(TSynthEcho);
    Echo.IsOn := True;
    Echo.Delay := Item.Floats['delay'];
    Echo.Feedback := Item.Floats['feedback'];
    Echo.Repeats := Item.Integers['repeats'];
    Echo.PingPong := Item.Booleans['pingpong'];
    SynthAddEchoes(Sound, Echo, Item.Integers['beat'], Item.Booleans['wrap']);
    Error := StereoDifference(Sound, Item.Arrays['output']);
    Worst := Max(Worst, Error);
    AssertTrue(Item.Strings['name'] + ' error ' + FloatToStr(Error), Error <= 1e-12);
  end;
  WriteLn('effects echo: ', Cases('echo').Count, ' cases, largest error ', FloatToStr(Worst));
end;

procedure TTestNeuralSynthRender.TestEffectWiden;
var
  Item: TJSONObject;
  Sound: TSynthChannels;
  Error: Double;
begin
  Item := Cases('widen').Objects[0];
  Sound := SynthBuildInput(Item.Objects['input']);
  SynthWiden(Sound, SynthBuildInput(Item.Objects['width'])[0]);
  Error := StereoDifference(Sound, Item.Arrays['output']);
  AssertTrue('widen error ' + FloatToStr(Error), Error <= 1e-12);
  WriteLn('effects widen: 1 case, error ', FloatToStr(Error));
end;

procedure TTestNeuralSynthRender.TestEffectDuckDip;
var
  CasePos: integer;
  Item: TJSONObject;
  Dip: TSynthSignal;
  Error, Worst: Double;
begin
  Worst := 0;
  for CasePos := 0 to Cases('duck_dip').Count - 1 do
  begin
    Item := Cases('duck_dip').Objects[CasePos];
    Dip := SynthDuckDip(Item.Floats['depth'], Item.Floats['release'], Item.Integers['limit']);
    AssertEquals('duck dip length', Item.Integers['n'], Length(Dip));
    Error := LargestDifference(Dip, SynthFloatsOf(Item.Arrays['samples']));
    Worst := Max(Worst, Error);
    AssertTrue('duck dip error ' + FloatToStr(Error), Error <= 1e-12);
  end;
  WriteLn('effects duck dip: ', Cases('duck_dip').Count, ' cases, largest error ', FloatToStr(Worst));
end;

procedure TTestNeuralSynthRender.TestEffectGateWindow;
var
  CasePos, SamplePos, Every: integer;
  Item: TJSONObject;
  Window, Expected: TSynthSignal;
  Error, Worst: Double;
begin
  Worst := 0;
  for CasePos := 0 to Cases('gate_window').Count - 1 do
  begin
    Item := Cases('gate_window').Objects[CasePos];
    Window := SynthGateWindow(Item.Integers['open'], Item.Floats['level']);
    AssertEquals('gate window length', Item.Integers['n'], Length(Window));
    Expected := SynthFloatsOf(Item.Arrays['samples']);
    Every := Item.Integers['every'];
    AssertEquals('gate window kept samples', (Length(Window) + Every - 1) div Every, Length(Expected));
    for SamplePos := 0 to High(Expected) do
    begin
      Error := Abs(Window[SamplePos * Every] - Expected[SamplePos]);
      Worst := Max(Worst, Error);
      AssertTrue('gate window error ' + FloatToStr(Error), Error <= 1e-12);
    end;
  end;
  WriteLn('effects gate window: ', Cases('gate_window').Count, ' cases, largest error ', FloatToStr(Worst));
end;

{ ----- effects by properties ----------------------------------------------------------------- }

procedure TTestNeuralSynthRender.TestFilterGainsAreTheResponses;
const
  // 1000 Hz and 3000 Hz: whole cycles in 4800 samples, so the circular filter is exact.
  csSampleCount = 4800;
  csCutoff = 2000.0;
var
  Input, Output: TSynthChannels;
  Cutoff: TSynthSignal;
  Fft: TSynthFFT;
  SamplePos, KindPos: integer;
  Expected, Error, Worst: Double;
  IsLowpass: boolean;
begin
  Fft := Default(TSynthFFT);
  SetLength(Input, 2, csSampleCount);
  SetLength(Cutoff, csSampleCount);
  for SamplePos := 0 to csSampleCount - 1 do
  begin
    Input[0][SamplePos] := Sin(2 * Pi * 1000 * SamplePos / csSynthRate);
    Input[1][SamplePos] := Cos(2 * Pi * 3000 * SamplePos / csSynthRate);
    Cutoff[SamplePos] := csCutoff;
  end;
  Worst := 0;
  try
    for KindPos := 0 to 1 do
    begin
      IsLowpass := KindPos = 0;
      Output := SynthSweptFiltered(Fft, Input, Cutoff, IsLowpass);
      for SamplePos := 0 to csSampleCount - 1 do
      begin
        if IsLowpass then Expected := SynthLowpassGain(1000, csCutoff) else Expected := SynthHighpassGain(1000, csCutoff);
        Error := Abs(Output[0][SamplePos] - Expected * Input[0][SamplePos]);
        if IsLowpass then Expected := SynthLowpassGain(3000, csCutoff) else Expected := SynthHighpassGain(3000, csCutoff);
        Error := Max(Error, Abs(Output[1][SamplePos] - Expected * Input[1][SamplePos]));
        Worst := Max(Worst, Error);
      end;
    end;
  finally
    SynthFFTRelease(Fft);
  end;
  AssertTrue('filter gains error ' + FloatToStr(Worst), Worst <= 1e-12);
  WriteLn('filters at a constant cutoff: gains of SynthLowpassGain / SynthHighpassGain within ', FloatToStr(Worst));
end;

procedure TTestNeuralSynthRender.TestWidthEnds;
var
  Sound: TSynthChannels;
  Width: TSynthSignal;
  SamplePos: integer;
  Mid, Side, Error: Double;
begin
  SetLength(Sound, 2, 300);
  SetLength(Width, 300);
  for SamplePos := 0 to 299 do
  begin
    Sound[0][SamplePos] := Sin(SamplePos * 0.1);
    Sound[1][SamplePos] := 0.5 * Cos(SamplePos * 0.37);
    Width[SamplePos] := 0;
  end;
  SynthWiden(Sound, Width);
  for SamplePos := 0 to 299 do
    AssertTrue('width 0 is mono', Sound[0][SamplePos] = Sound[1][SamplePos]);
  Error := 0;
  for SamplePos := 0 to 299 do
  begin
    Sound[0][SamplePos] := Sin(SamplePos * 0.1);
    Sound[1][SamplePos] := 0.5 * Cos(SamplePos * 0.37);
    Width[SamplePos] := 2;
  end;
  SynthWiden(Sound, Width);
  for SamplePos := 0 to 299 do
  begin
    Mid := (Sin(SamplePos * 0.1) + 0.5 * Cos(SamplePos * 0.37)) / 2;
    Side := (Sin(SamplePos * 0.1) - 0.5 * Cos(SamplePos * 0.37)) / 2;
    Error := Max(Error, Abs((Sound[0][SamplePos] + Sound[1][SamplePos]) / 2 - Mid));
    Error := Max(Error, Abs((Sound[0][SamplePos] - Sound[1][SamplePos]) / 2 - 2 * Side));
  end;
  AssertTrue('width 2 doubles the side ' + FloatToStr(Error), Error <= 1e-15);
end;

procedure TTestNeuralSynthRender.TestEchoOnImpulse;
var
  Sound: TSynthChannels;
  Echo: TSynthEcho;
  SamplePos, ChannelPos: integer;
  Expected: array[0..1] of TSynthSignal;
begin
  // Ping-pong: delay 0.5 of a 1000-sample beat, feedback 0.5, 3 repeats; cut at the end.
  SetLength(Sound, 2, 2000);
  Sound[0][0] := 1.0;
  Echo := Default(TSynthEcho);
  Echo.IsOn := True;
  Echo.Delay := 0.5;
  Echo.Feedback := 0.5;
  Echo.Repeats := 3;
  Echo.PingPong := True;
  SynthAddEchoes(Sound, Echo, 1000, False);
  SetLength(Expected[0], 2000);
  SetLength(Expected[1], 2000);
  Expected[0][0] := 1.0;
  Expected[1][500] := 0.5;
  Expected[0][1000] := 0.25;
  Expected[1][1500] := 0.125;
  for ChannelPos := 0 to 1 do
    for SamplePos := 0 to 1999 do
      AssertEquals('ping-pong echo ' + IntToStr(ChannelPos) + ':' + IntToStr(SamplePos), Expected[ChannelPos][SamplePos],
        Sound[ChannelPos][SamplePos], 0);
  // Around a loop: an impulse 100 samples before the end echoes 400 samples after the start.
  Sound := nil;
  SetLength(Sound, 2, 1000);
  Sound[0][900] := 1.0;
  Echo.Repeats := 1;
  Echo.PingPong := False;
  SynthAddEchoes(Sound, Echo, 1000, True);
  AssertEquals('wrapped echo', 0.5, Sound[0][400], 0);
  // Cut: the same echo past the end is dropped.
  Sound[0][400] := 0;
  SynthAddEchoes(Sound, Echo, 1000, False);
  AssertEquals('cut echo', 0, EnergyOf(Sound[0], 0, 899) + EnergyOf(Sound[1], 0, 999), 0);
end;

procedure TTestNeuralSynthRender.TestReverbTail;
const
  csSampleCount = 2 * 48000;
var
  Sound, Again: TSynthChannels;
  Reverb: TSynthReverb;
  Fft: TSynthFFT;
  Early, Late, Before, Total, DecayDb, Error: Double;
  PredelayCount, ChannelPos: integer;

  function Impulse(At: integer): TSynthChannels;
  begin
    Result := nil;
    SetLength(Result, 2, csSampleCount);
    Result[0][At] := 1.0;
    Result[1][At] := 1.0;
  end;

  function Wet(const Channels: TSynthChannels; ChannelPos, At: integer): TSynthSignal;
  begin
    Result := Copy(Channels[ChannelPos]);
    Result[At] := Result[At] - 1.0;
  end;

begin
  Fft := Default(TSynthFFT);
  Reverb := Default(TSynthReverb);
  Reverb.IsOn := True;
  Reverb.Size := 1.0;
  Reverb.Mix := 0.5;
  Reverb.Tone := 8000;
  Reverb.Predelay := 0.02;
  PredelayCount := SynthSampleCount(Reverb.Predelay);
  try
    Sound := Impulse(0);
    SynthAddReverb(Fft, Sound, Reverb, False, 'test:reverb');
    for ChannelPos := 0 to 1 do
    begin
      Total := EnergyOf(Wet(Sound, ChannelPos, 0), 0, csSampleCount - 1);
      Before := EnergyOf(Wet(Sound, ChannelPos, 0), 0, PredelayCount div 2);
      // The tail's envelope is exp(-6.91 t / size): 60 dB over the size, 24 dB over 0.4 s.
      Early := EnergyOf(Wet(Sound, ChannelPos, 0), PredelayCount + 9600, PredelayCount + 14400);
      Late := EnergyOf(Wet(Sound, ChannelPos, 0), PredelayCount + 28800, PredelayCount + 33600);
      DecayDb := 10 * Log10(Late / Early);
      WriteLn('reverb side ', ChannelPos, ': before the predelay ', FloatToStrF(Before / Total, ffExponent, 3, 2),
        ' of the energy; 0.2-0.3 s to 0.6-0.7 s decay ', DecayDb:0:2, ' dB (envelope -24 dB)');
      AssertTrue('nothing before the predelay', Before < 1e-4 * Total);
      AssertTrue('decay of 60 dB per size', Abs(DecayDb + 24) < 2);
      AssertTrue('silent past the size', EnergyOf(Wet(Sound, ChannelPos, 0), PredelayCount + 52800, csSampleCount - 1) < 1e-5 * Total);
    end;
    Again := Impulse(0);
    SynthAddReverb(Fft, Again, Reverb, False, 'test:reverb');
    AssertTrue('same seed, same tail', SameChannels(Sound, Again));
    Again := Impulse(0);
    SynthAddReverb(Fft, Again, Reverb, False, 'test:reverb2');
    Error := LargestDifference(Sound[0], Again[0]);
    AssertTrue('another seed, another tail', Error > 1e-6);
    // Around a loop the tail of an impulse near the end sounds at the start; cut, it is lost.
    Sound := Impulse(csSampleCount - 4800);
    SynthAddReverb(Fft, Sound, Reverb, True, 'test:reverb');
    AssertTrue('wrapped tail', EnergyOf(Sound[0], 0, 24000) > 0.1 * EnergyOf(Wet(Sound, 0, csSampleCount - 4800), 0, csSampleCount - 1));
    Sound := Impulse(csSampleCount - 4800);
    SynthAddReverb(Fft, Sound, Reverb, False, 'test:reverb');
    AssertTrue('cut tail', EnergyOf(Sound[0], 0, 24000) < 1e-6 * EnergyOf(Wet(Sound, 0, csSampleCount - 4800), 0, csSampleCount - 1));
  finally
    SynthFFTRelease(Fft);
  end;
end;

{ ----- render -------------------------------------------------------------------------------- }

const
  // The pieces rendered whole; the others render one bar.
  csWholePieces: array[0..1] of string = ('beds/horizon.json', 'beds/time_of_flight.json');
  // Not rendered: the same 14 orchestral instruments as orchestra_test, six times slower; its warnings are checked.
  csWarningsOnly = 'examples/first_light.json';

procedure TTestNeuralSynthRender.CheckAgainstPython(const Name: string);
var
  Fixture, Window: TJSONObject;
  Score: TSynthScore;
  Render: TSynthRender;
  Fft: TSynthFFT;
  Errors: TSynthExactErrors;
  Kept: TJSONArray;
  Every, ChannelPos, KeptPos, WindowPos, SamplePos, Start: integer;
  Peak, Error, Worst: Double;
begin
  Fixture := RenderFacts.Objects[Name];
  Score := SynthReadScore(Fixture.Objects['score'].AsJSON, Name);
  Render := Rendered(Score);
  AssertEquals(Name + ' samples', Fixture.Integers['samples'], Length(Render.Channels[0]));
  AssertEquals(Name + ' warnings', JsonStrings(Fixture.Arrays['warnings']), JoinedLines(Render.Warnings));
  Fft := Default(TSynthFFT);
  try
    Errors := SynthExactErrors(SynthMeasuresOf(Fft, Render.Channels, True), SynthMeasuresFromJson(Fixture.Objects['measures']));
  finally
    SynthFFTRelease(Fft);
  end;
  WriteLn(Format('%s: %d samples; measures: peak %.2e rms %.2e centroid %.2e lufs %.2e share %.2e quarter %.2e',
    [Name, Length(Render.Channels[0]), Errors.Peak, Errors.Rms, Errors.Centroid, Errors.Lufs, Errors.BandShare, Errors.Quarter]));
  AssertTrue(Name + ' measures within the exact rule', Errors.Passed);
  Peak := ChannelsPeak(Render.Channels);
  Worst := 0;
  Every := Fixture.Integers['every'];
  for ChannelPos := 0 to 1 do
  begin
    Kept := Fixture.Arrays['every_samples'].Arrays[ChannelPos];
    for KeptPos := 0 to Kept.Count - 1 do
      Worst := Max(Worst, Abs(Render.Channels[ChannelPos][KeptPos * Every] - Kept.Floats[KeptPos]));
    for WindowPos := 0 to Fixture.Arrays['windows'].Count - 1 do
    begin
      Window := Fixture.Arrays['windows'].Objects[WindowPos];
      Start := Window.Integers['start'];
      Kept := Window.Arrays['samples'].Arrays[ChannelPos];
      for SamplePos := 0 to Kept.Count - 1 do
        Worst := Max(Worst, Abs(Render.Channels[ChannelPos][Start + SamplePos] - Kept.Floats[SamplePos]));
    end;
  end;
  Error := Worst / Peak;
  WriteLn(Format('%s: kept samples within %.3e of the peak (tolerance %.0e)', [Name, Error, csSampleTolerance]));
  AssertTrue(Name + ' samples', Error <= csSampleTolerance);
end;

procedure TTestNeuralSynthRender.TestOneShotMatchesPython;
begin
  CheckAgainstPython('render_check');
end;

procedure TTestNeuralSynthRender.TestLoopMatchesPython;
begin
  CheckAgainstPython('loop_check');
end;

// The fixture's facts of the piece File.
function PieceFacts(const FileName: string): TJSONObject;
var
  PiecePos: integer;
begin
  for PiecePos := 0 to RenderFacts.Arrays['pieces'].Count - 1 do
    if RenderFacts.Arrays['pieces'].Objects[PiecePos].Strings['file'] = FileName then
      Exit(RenderFacts.Arrays['pieces'].Objects[PiecePos]);
  raise Exception.Create('render.json has no piece ' + FileName);
end;

function IsWholePiece(const FileName: string): boolean;
var
  PiecePos: integer;
begin
  for PiecePos := 0 to High(csWholePieces) do
    if csWholePieces[PiecePos] = FileName then Exit(True);
  Result := False;
end;

type
  // Renders Bars of a piece (all when empty) on its own thread, its tracks on ThreadCount threads.
  // Coded by Claude (AI).
  TPieceThread = class(TThread)
  public
    FileName, Failure, Warnings, Bars: string;
    ThreadCount: integer;
    Render: TSynthRender;
    Bar, SampleCount: Int64;
    Peak: Double;
    Finite: boolean;
    procedure Execute; override;
  end;

procedure TPieceThread.Execute;
var
  Score: TSynthScore;
  Options: TSynthRenderOptions;
begin
  try
    Score := ScoreFile(FileName);
    Bar := Score.Bar;
    Options := SynthDefaultRenderOptions;
    Options.ThreadCount := ThreadCount;
    Options.HasBars := Bars <> '';
    if Options.HasBars then Options.Bars := SynthParseBarRange(Bars, Score);
    Render := SynthRenderScore(Score, Options);
    Finite := AllFinite(Render.Channels);
    Peak := ChannelsPeak(Render.Channels);
    SampleCount := Length(Render.Channels[0]);
    Warnings := JoinedLines(Render.Warnings);
  except
    on E: Exception do Failure := E.ClassName + ': ' + E.Message;
  end;
end;

procedure TTestNeuralSynthRender.TestWholePieces;
var
  Piece: TJSONObject;
  Threads: array of TPieceThread;
  PiecePos: integer;
  Render: TSynthRender;
  PeakDb, OriginalDb, Seam, LengthError: Double;
  Started: QWord;
begin
  Threads := nil;
  Started := GetTickCount64;
  try
    for PiecePos := 0 to High(csWholePieces) do
    begin
      Threads := Concat(Threads, [TPieceThread.Create(True)]);
      Threads[PiecePos].FileName := csWholePieces[PiecePos];
      Threads[PiecePos].ThreadCount := csTestThreads;
      Threads[PiecePos].Start;
    end;
    for PiecePos := 0 to High(Threads) do Threads[PiecePos].WaitFor;
    for PiecePos := 0 to High(Threads) do
    begin
      Piece := PieceFacts(csWholePieces[PiecePos]);
      AssertEquals(Piece.Strings['file'] + ' renders', '', Threads[PiecePos].Failure);
      Render := Threads[PiecePos].Render;
      AssertTrue(Piece.Strings['file'] + ' finite', Threads[PiecePos].Finite);
      PeakDb := 20 * Log10(Threads[PiecePos].Peak);
      OriginalDb := 20 * Log10(Piece.Floats['peak']);
      LengthError := (Length(Render.Channels[0]) - Piece.Integers['samples']) / csSynthRate;
      if Piece.Booleans['loop'] then Seam := SeamRatio(Render.Channels) else Seam := 0;
      WriteLn(Format('  %s: %.2f s (%.3f s from the original); loudness %.4f; peak %.2f dB (original %.2f); warnings %d; seam %.3f',
        [Piece.Strings['file'], Length(Render.Channels[0]) / csSynthRate, LengthError, Render.Loudness, PeakDb, OriginalDb,
        Length(Render.Warnings), Seam]));
      AssertEquals(Piece.Strings['file'] + ' warnings', JsonStrings(Piece.Arrays['warnings']), Threads[PiecePos].Warnings);
      AssertTrue(Piece.Strings['file'] + ' peak under the ceiling', PeakDb <= csPeakCeilingDb);
      AssertTrue(Piece.Strings['file'] + ' peak near the original''s', Abs(PeakDb - OriginalDb) <= csPeakToleranceDb);
      if Piece.Booleans['loop'] then
      begin
        AssertEquals(Piece.Strings['file'] + ' loop length', Piece.Integers['samples'], Length(Render.Channels[0]));
        AssertTrue(Piece.Strings['file'] + ' seam', Seam < 1);
      end
      else
        AssertTrue(Piece.Strings['file'] + ' length', Abs(LengthError) <= csOneShotLengthSeconds);
    end;
  finally
    for PiecePos := 0 to High(Threads) do Threads[PiecePos].Free;
  end;
  WriteLn(Format('%d whole pieces rendered in %d ms', [Length(Threads), GetTickCount64 - Started]));
end;

procedure TTestNeuralSynthRender.TestOtherPiecesAsOneBar;
var
  Pieces: TJSONArray;
  Threads: array of TPieceThread;
  PiecePos, ThreadPos: integer;
  Started: QWord;
  Piece: TPieceThread;
begin
  Pieces := RenderFacts.Arrays['pieces'];
  Threads := nil;
  Started := GetTickCount64;
  try
    // The orchestral example takes ten times longer: its tracks render on csTestThreads threads.
    for PiecePos := 0 to Pieces.Count - 1 do
      if not IsWholePiece(Pieces.Objects[PiecePos].Strings['file']) and (Pieces.Objects[PiecePos].Strings['file'] <> csWarningsOnly) then
      begin
        Piece := TPieceThread.Create(True);
        Threads := Concat(Threads, [Piece]);
        Piece.FileName := Pieces.Objects[PiecePos].Strings['file'];
        Piece.Bars := '2';
        if Pos('examples/', Piece.FileName) = 1 then Piece.ThreadCount := csTestThreads else Piece.ThreadCount := 1;
        Piece.Start;
      end;
    for ThreadPos := 0 to High(Threads) do Threads[ThreadPos].WaitFor;
    for ThreadPos := 0 to High(Threads) do
    begin
      Piece := Threads[ThreadPos];
      AssertEquals(Piece.FileName + ' renders', '', Piece.Failure);
      AssertTrue(Piece.FileName + ' finite', Piece.Finite);
      AssertTrue(Piece.FileName + ' sounds', Piece.Peak > 0);
      AssertTrue(Piece.FileName + ' a bar and its tails', Piece.SampleCount >= Piece.Bar);
      AssertEquals(Piece.FileName + ' warnings', JsonStrings(PieceFacts(Piece.FileName).Arrays['warnings']), Piece.Warnings);
    end;
  finally
    // Free waits for a thread that still runs (a second WaitFor would join it twice).
    for ThreadPos := 0 to High(Threads) do Threads[ThreadPos].Free;
  end;
  WriteLn(Format('bar 2 of %d pieces rendered in %d ms', [Length(Threads), GetTickCount64 - Started]));
  AssertEquals('pieces as one bar', 17, Length(Threads));
end;

procedure TTestNeuralSynthRender.TestWarningsWithoutAudio;
var
  Pieces: TJSONArray;
  PiecePos: integer;
  Started: QWord;
begin
  Pieces := RenderFacts.Arrays['pieces'];
  Started := GetTickCount64;
  for PiecePos := 0 to Pieces.Count - 1 do
    AssertEquals(Pieces.Objects[PiecePos].Strings['file'] + ' warnings', JsonStrings(Pieces.Objects[PiecePos].Arrays['warnings']),
      JoinedLines(SynthScoreWarnings(ScoreFile(Pieces.Objects[PiecePos].Strings['file']))));
  WriteLn(Format('warnings of %d pieces without audio in %d ms', [Pieces.Count, GetTickCount64 - Started]));
end;

const
  // Piano tracks with the same notes: all left at 0 dB and all right at -6 dB; pan 0.5; centred.
  csPanScore =
    '{"key": "A minor", "tempo": 120, "loop": false, "bars": 2, "progression": "Am F",' +
    ' "tracks": {"left": {"instrument": "piano", "steps": "1 . 3 . 5 . 3 .", "pan": -1},' +
    ' "right": {"instrument": "piano", "steps": "1 . 3 . 5 . 3 .", "pan": 1, "volume": -6}}}';
  csHalfRightScore =
    '{"key": "A minor", "tempo": 120, "loop": false, "bars": 2, "progression": "Am F",' +
    ' "tracks": {"keys": {"instrument": "piano", "steps": "1 . 3 . 5 . 3 .", "pan": 0.5}}}';
  csCentreScore =
    '{"key": "A minor", "tempo": 120, "loop": false, "bars": 2, "progression": "Am F",' +
    ' "tracks": {"middle": {"instrument": "piano", "steps": "1 . 3 . 5 . 3 ."}}}';

function RightOverLeft(const Render: TSynthRender): Double;
begin
  Result := Sqrt(EnergyOf(Render.Channels[1], 0, High(Render.Channels[1])) / EnergyOf(Render.Channels[0], 0, High(Render.Channels[0])));
end;

procedure TTestNeuralSynthRender.TestPanAndVolumeLaws;
var
  Render: TSynthRender;
  Ratio: Double;
  SamplePos: integer;
begin
  // Linear pan law (1 - pan, 1 + pan) and volume in dB; the Single rounding of the output allows 1e-6.
  Ratio := RightOverLeft(Rendered(SynthReadScore(csPanScore)));
  WriteLn(Format('pan -1 at 0 dB against pan 1 at -6 dB: right over left %.8f (expected %.8f)', [Ratio, Power(10.0, -6 / 20)]));
  AssertTrue('volume law', Abs(Ratio / Power(10.0, -6 / 20) - 1) < 1e-6);
  Ratio := RightOverLeft(Rendered(SynthReadScore(csHalfRightScore)));
  WriteLn(Format('pan 0.5: right over left %.8f (expected 3)', [Ratio]));
  AssertTrue('pan law', Abs(Ratio / 3 - 1) < 1e-6);
  Render := Rendered(SynthReadScore(csCentreScore));
  for SamplePos := 0 to High(Render.Channels[0]) do
    AssertTrue('centre: both sides equal', Render.Channels[0][SamplePos] = Render.Channels[1][SamplePos]);
end;

procedure TTestNeuralSynthRender.TestSilentPiece;
var
  Render: TSynthRender;
begin
  // A8 three octaves up (56 kHz): every note is left out.
  Render := Rendered(SynthReadScore('{"key": "A minor", "tempo": 120, "loop": false, "bars": 1, "progression": "Am",' +
    ' "tracks": {"high": {"instrument": "piano", "steps": "1 . . .", "octave": 8, "transpose": 36}}}'));
  WriteLn('silent piece: gain ', Render.Gain:0:3, ', loudness ', FloatToStr(Render.Loudness), ', warnings: ', JoinedLines(Render.Warnings));
  AssertEquals('peak', 0, Render.Peak, 0);
  AssertEquals('gain', 1, Render.Gain, 0);
  AssertTrue('loudness -inf', IsInfinite(Render.Loudness) and (Render.Loudness < 0));
  AssertTrue('a warning', Length(Render.Warnings) > 0);
end;

const
  // The original's TINY score (test_music_bars.py): three one-bar sections, a kick with an echo in a and c, a bass in
  // b and c; and a pluck with a low-pass and a reverb (FFTs over the canvas).
  csTinyScore =
    '{"key": "A minor", "tempo": 120, "progression": "i VI",' +
    ' "sections": [{"name": "a", "bars": 1}, {"name": "b", "bars": 1}, {"name": "c", "bars": 1}],' +
    ' "tracks": {"kick": {"instrument": "kick", "steps": "x... x...", "only": ["a", "c"],' +
    ' "echo": {"delay": 1, "feedback": 0.5, "repeats": 3}},' +
    ' "bass": {"instrument": "synth_bass", "steps": ".1.1 .1.1", "only": ["b", "c"]},' +
    ' "pluck": {"instrument": "pluck", "steps": "1 3 5 3", "lowpass": 2000, "reverb": {"size": 0.6, "mix": 0.3}}}}';
  { Bar 2 alone against the whole, relative to the bar's peak: kick and bass as the original's test (1e-7).
    The pluck's filters are zero-phase: bar 3's notes, left out of the bars, reach back into bar 2's end,
    so its last csLeakSamples are not compared; the rest differs by FFT rounding (canvases of other lengths). }
  csBarTolerance: array[0..2] of Double = (1e-7, 1e-7, 1e-9);
  csLeakSamples: array[0..2] of integer = (0, 0, 9600);

procedure TTestNeuralSynthRender.TestBarsSoundAsInTheWholePiece;
var
  Score: TSynthScore;
  Options: TSynthRenderOptions;
  Whole, Part: TSynthTrackStem;
  Render: TSynthRender;
  TrackPos, ChannelPos, SamplePos: integer;
  WholeStart: Int64;
  Error, Loudest: Double;
begin
  Score := SynthReadScore(csTinyScore);
  Options := SynthDefaultRenderOptions;
  for TrackPos := 0 to High(Score.Tracks) do
  begin
    Options.HasBars := False;
    Whole := SynthRenderTrackStem(Score, TrackPos, Options);
    Options.HasBars := True;
    Options.Bars := SynthParseBarRange('2', Score);
    Part := SynthRenderTrackStem(Score, TrackPos, Options);
    WholeStart := Whole.Before + Score.Bar;
    Error := 0;
    Loudest := 0;
    for ChannelPos := 0 to 1 do
      for SamplePos := 0 to Score.Bar - 1 - csLeakSamples[TrackPos] do
      begin
        Error := Max(Error, Abs(Part.Channels[ChannelPos][Part.Before + SamplePos] - Whole.Channels[ChannelPos][WholeStart + SamplePos]));
        Loudest := Max(Loudest, Abs(Whole.Channels[ChannelPos][WholeStart + SamplePos]));
      end;
    WriteLn(Format('bar 2 of %s alone and in the whole piece (all but its last %d samples): largest difference %.2e (peak %.3f)',
      [Whole.Name, csLeakSamples[TrackPos], Error, Loudest]));
    AssertTrue(Whole.Name + ' sounds in bar 2', Loudest > 0.01);
    AssertTrue(Whole.Name + ' as in the whole piece', Error <= csBarTolerance[TrackPos] * Loudest);
  end;
  Options.HasBars := True;
  Options.Bars := SynthParseBarRange('2', Score);
  Render := SynthRenderScore(Score, Options);
  AssertTrue('a bar and its tail', (Length(Render.Channels[0]) >= Score.Bar) and (Length(Render.Channels[0]) < 3 * Score.Bar));
  AssertEquals('first sample', Score.Bar, Render.FirstSample);
end;

procedure TTestNeuralSynthRender.TestSameSamplesOnAnyThreadCount;
var
  One, Several: TPieceThread;
begin
  // Both renders at once (the 1-thread one is the longer).
  One := TPieceThread.Create(True);
  Several := TPieceThread.Create(True);
  try
    One.FileName := 'beds/skyline.json';
    One.Bars := '10';
    One.ThreadCount := 1;
    Several.FileName := One.FileName;
    Several.Bars := One.Bars;
    Several.ThreadCount := csTestThreads;
    One.Start;
    Several.Start;
    One.WaitFor;
    Several.WaitFor;
    AssertEquals('1 thread', '', One.Failure);
    AssertEquals(IntToStr(csTestThreads) + ' threads', '', Several.Failure);
    AssertTrue('1 and ' + IntToStr(csTestThreads) + ' threads, the same samples', SameChannels(One.Render.Channels, Several.Render.Channels));
    WriteLn('skyline.json bar 10: bit-equal on 1 and ', csTestThreads, ' threads (', Length(One.Render.Channels[0]), ' samples)');
  finally
    One.Free;
    Several.Free;
  end;
end;

function TTestNeuralSynthRender.FailingProgress(const Progress: TSynthRenderProgress): boolean;
begin
  Inc(FCancelCalls);
  if FCancelCalls >= 3 then raise EAbort.Create('stopped by the progress handler');
  Result := True;
end;

procedure TTestNeuralSynthRender.TestExceptionClassOnAnyThreadCount;
var
  Score, Broken: TSynthScore;
  Options: TSynthRenderOptions;
  ThreadCount: integer;
  Caught: string;
begin
  Score := SynthReadScore(csTinyScore);
  Broken := SynthReadScore(csTinyScore);
  for ThreadCount := 1 to 3 do
  begin
    if ThreadCount = 2 then Continue;
    Options := SynthDefaultRenderOptions;
    Options.ThreadCount := ThreadCount;
    Options.OnProgress := @FailingProgress;
    FCancelCalls := 0;
    Caught := '';
    try
      SynthRenderScore(Score, Options);
    except
      on E: Exception do Caught := E.ClassName;
    end;
    AssertEquals('OnProgress''s exception on ' + IntToStr(ThreadCount) + ' threads', 'EAbort', Caught);
    // A track ducking under a track that is not there (the reader refuses it; set here): refused inside the track.
    Options.OnProgress := nil;
    Broken.Tracks[2].Parts[0].Duck.IsOn := True;
    Broken.Tracks[2].Parts[0].Duck.Target := 'nosuch';
    Caught := '';
    try
      SynthRenderScore(Broken, Options);
    except
      on E: Exception do Caught := E.ClassName;
    end;
    AssertEquals('a refusal inside a track on ' + IntToStr(ThreadCount) + ' threads', 'ESynthRenderRefused', Caught);
  end;
end;

procedure TTestNeuralSynthRender.TestLimitsRefused;
var
  Score: TSynthScore;
  Message: string;
begin
  Message := '';
  try
    SynthReadScore('{"key": "Am", "tempo": 240, "progression": "i", "sections": [{"name": "a", "bars": 512}, {"name": "b", "bars": 1}],' +
      ' "tracks": {"keys": {"instrument": "piano", "steps": "1"}}}');
  except
    on E: ESynthScoreProblems do Message := E.Message;
  end;
  WriteLn('513 bars, the reader: ', Message);
  AssertTrue('513 bars refused by the reader', Pos('512', Message) > 0);
  Score := SynthReadScore('{"key": "Am", "tempo": 120, "progression": "i", "bars": 4, "tracks": {"keys": {"instrument": "piano", "steps": "1"}}}');
  Score.Sections[0].Bars := 513;
  Message := '';
  try
    Rendered(Score);
  except
    on E: ESynthRenderRefused do Message := E.Message;
  end;
  WriteLn('513 bars, the renderer: ', Message);
  AssertTrue('513 bars refused by the renderer', Pos('at most 512', Message) > 0);
  Score.Sections[0].Bars := 4;
  Score.Bar := Round(601 * csSynthRate / 4) + 1;
  Message := '';
  try
    Rendered(Score);
  except
    on E: ESynthRenderRefused do Message := E.Message;
  end;
  WriteLn('601 s, the renderer: ', Message);
  AssertTrue('601 s refused', Pos('at most 600 s', Message) > 0);
end;

function TTestNeuralSynthRender.CancelProgress(const Progress: TSynthRenderProgress): boolean;
begin
  Inc(FCancelCalls);
  Result := Progress.Fraction < FCancelAt;
end;

procedure TTestNeuralSynthRender.TestCancelStopsPromptly;
var
  Options: TSynthRenderOptions;
  Score: TSynthScore;
  Started, Asked: QWord;
  ThreadCount: integer;
  Cancelled: boolean;
begin
  Score := ScoreFile('beds' + DirectorySeparator + 'skyline.json');
  for ThreadCount := 1 to 2 do
  begin
    Options := SynthDefaultRenderOptions;
    Options.ThreadCount := ThreadCount * 4 - 3;
    Options.OnProgress := @CancelProgress;
    FCancelAt := 0.05;
    FCancelCalls := 0;
    Cancelled := False;
    Started := GetTickCount64;
    try
      SynthRenderScore(Score, Options);
    except
      on E: ESynthRenderCancelled do Cancelled := True;
    end;
    Asked := GetTickCount64 - Started;
    WriteLn(Format('cancel at 5%% of skyline.json on %d threads: stopped after %d ms, %d progress calls',
      [Options.ThreadCount, Asked, FCancelCalls]));
    AssertTrue('cancelled', Cancelled);
    AssertTrue('promptly', Asked < 5000);
  end;
end;

procedure TTestNeuralSynthRender.TestWavWrittenWhole;
var
  Render: TSynthRender;
  FileName, Message: string;
begin
  Render := Rendered(SynthReadScore(csCentreScore));
  FileName := GetTempDir + 'synth-render-test.wav';
  SynthWriteRenderWav(FileName, Render);
  // Again over the same file: replaced.
  SynthWriteRenderWav(FileName, Render);
  try
    AssertEquals('WAV size', 44 + 4 * Int64(Length(Render.Channels[0])), FileBytes(FileName));
    AssertFalse('no part file', FileExists(FileName + '.part'));
  finally
    DeleteFile(FileName);
  end;
  // Nowhere to write: nothing is left.
  FileName := GetTempDir + 'no-such-folder' + DirectorySeparator + 'x.wav';
  Message := '';
  try
    SynthWriteRenderWav(FileName, Render);
  except
    on E: Exception do Message := E.Message;
  end;
  AssertTrue('an unwritable place raises', Message <> '');
  AssertFalse('nothing half-written', FileExists(FileName) or FileExists(FileName + '.part'));
  // The rename fails (the target is a folder): the whole sound is kept in the .part file and the sentence names it.
  FileName := GetTempDir + 'synth-render-test-folder';
  ForceDirectories(FileName);
  Message := '';
  try
    try
      SynthWriteRenderWav(FileName, Render);
    except
      on E: Exception do Message := E.Message;
    end;
    WriteLn('rename onto a folder: ', Message);
    AssertTrue('the sentence names the part file', Pos(FileName + '.part', Message) > 0);
    AssertEquals('the part file is whole', 44 + 4 * Int64(Length(Render.Channels[0])), FileBytes(FileName + '.part'));
  finally
    DeleteFile(FileName + '.part');
    RemoveDir(FileName);
  end;
end;

initialization
  RegisterTest(TTestNeuralSynthRender);

finalization
  EffectsFixture.Free;
  RenderFixture.Free;

end.
