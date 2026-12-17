(*
neuralsynthblocks
Copyright (C) 2026 Joao Paulo Schwarz Schuler

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program; if not, write to the Free Software
Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
*)

// The building blocks of Synth's instruments (the original's music.py): struck
// and plucked notes made of decaying partials, the FM pluck, the analog bass,
// drums and noises (kick, hi-hat, clap, clock tick, riser, gated snare, pulsar
// pulse, radio static) and the PADsynth wave of the pads. Double throughout;
// every random number comes from the TSynthRandom the caller passes. No cache
// and no global state: the blocks may run on several threads at once.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthblocks;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$modeswitch nestedprocvars}
{$ENDIF}
{$Q-}{$R-}{$J-}
{$MINFPCONSTPREC 64}

interface

uses
  SysUtils, Math, neuralsynthdsp;

type
  // A partial of a struck note: frequency ratio, amplitude, share of the decay time.
  // Coded by Claude (AI).
  TSynthPartial = record
    Ratio, Amp, DecayShare: Double;
  end;
  TSynthPartials = array of TSynthPartial;

// The beds' tone shaping at Hz: highpass 40 Hz times lowpass Lowpass Hz, second order each.
function SynthShape(Hz, Lowpass: Double): Double;
// Harmonic h (1 to Count) at 1 / h^Power: the pads' harmonic amplitudes.
function SynthPowerHarmonics(Count: integer; Power: Double): TSynthSignal;
// A strike's envelope over SampleCount samples from 0 s: (1 - e^(-t / Attack)) * e^(-t / Tau).
function SynthStrikeEnvelope(SampleCount: integer; Attack, Tau: Double): TSynthSignal;

{ A struck or plucked note: Partials of Hz shaped by SynthShape, an exponential
  Attack (s), decays Tau * share and a 30 ms linear fade at the end. }
function SynthPartialsNote(Hz: Double; SampleCount: integer; Tau, Attack: Double;
  const Partials: TSynthPartials; Lowpass: Double): TSynthSignal;
function SynthPluck(Hz: Double; SampleCount: integer; Tau, Bright, Lowpass: Double): TSynthSignal;
function SynthBell(Hz: Double; SampleCount: integer; Tau, Lowpass: Double): TSynthSignal;
function SynthPizzicato(Hz: Double; SampleCount: integer; Tau, Lowpass: Double): TSynthSignal;
function SynthMusicBox(Hz: Double; SampleCount: integer; Tau, Lowpass: Double): TSynthSignal;
// Always 60 ms long.
function SynthWoodblock(Hz, Lowpass: Double): TSynthSignal;
function SynthPiano(Hz: Double; SampleCount: integer; Tau, Lowpass: Double): TSynthSignal;
function SynthSquarePluck(Hz: Double; SampleCount: integer; Tau, Lowpass: Double): TSynthSignal;
// Ten saw harmonics shaped at Cutoff, the upper ones dying faster.
function SynthSynthBass(Hz: Double; SampleCount: integer; Tau, Cutoff: Double): TSynthSignal;
// Two-operator FM (modulator at twice the pitch) whose index falls fast; low-passed.
function SynthFmPluck(var Fft: TSynthFFT; Hz: Double; SampleCount: integer;
  Tau, Index, Lowpass: Double): TSynthSignal;
{ Two saws Detune cents apart through a two-pole low-pass closing from CutHigh to
  CutLow Hz (time constant FilterTau); peak 1. }
function SynthAnalogBass(Hz: Double; SampleCount: integer; Tau, CutHigh, CutLow, FilterTau,
  Detune: Double): TSynthSignal;

// A sine gliding from HighHz to LowHz with a low-passed noise click; peak 1.
function SynthKick(var Fft: TSynthFFT; var Rng: TSynthRandom; HighHz, LowHz, Tau, Click,
  Seconds: Double): TSynthSignal;
// A 90 ms noise burst around Center Hz, 4.5-9 kHz; peak 1.
function SynthHat(var Fft: TSynthFFT; var Rng: TSynthRandom; Tau, Center: Double): TSynthSignal;
// Band-passed noise around Center Hz and a short 190 Hz body (110 ms); peak 1.
function SynthClap(var Fft: TSynthFFT; var Rng: TSynthRandom; Center: Double): TSynthSignal;
// A 4 ms burst around Center Hz with a little ring (30 ms); peak 1.
function SynthClock(var Fft: TSynthFFT; var Rng: TSynthRandom; Center: Double): TSynthSignal;
// Noise swept from LowHz to HighHz, swelling to its end; peak 1.
function SynthRiser(var Fft: TSynthFFT; var Rng: TSynthRandom; Seconds, LowHz, HighHz: Double): TSynthSignal;
// A soft snare-like snap (80 ms): a noise burst around Tone Hz, nothing much above 1.8 Tone; peak 1.
function SynthSnap(var Fft: TSynthFFT; var Rng: TSynthRandom; Tone, Decay: Double): TSynthSignal;
// Stereo: a crack, a falling Body Hz tone and a wide noise room cut after Gate s; peak 1.
function SynthGatedSnare(var Fft: TSynthFFT; var Rng: TSynthRandom; Gate, Body: Double): TSynthChannels;
// A chirp falling from HighHz to LowHz and a burst of static, nothing above Lowpass; peak 1.
function SynthPulsarPulse(var Fft: TSynthFFT; var Rng: TSynthRandom; HighHz, LowHz, Sweep, Noise,
  Lowpass: Double): TSynthSignal;
// Stereo noise of Total samples band-limited to LowHz-HighHz (circular), its level wandering; RMS about 1.
function SynthStatic(var Fft: TSynthFFT; var Rng: TSynthRandom; Total: integer; LowHz, HighHz,
  Wander: Double): TSynthChannels;
// X averaged over a centred window of Width samples, wrapping around (as numpy's circular convolution).
function SynthCircularSmooth(const X: TSynthSignal; Width: integer): TSynthSignal;
{ A periodic wave of Count samples (PADsynth): every note's Harmonics (shaped by
  SynthShape) as Gaussian bumps WidthCents wide with random phases; RMS 1. }
function SynthPadWave(var Fft: TSynthFFT; var Rng: TSynthRandom; const Notes: array of Double;
  Count: integer; const Harmonics: array of Double; WidthCents, Lowpass: Double): TSynthSignal;

implementation

uses
  neuralsynththeory;

const
  // Seconds added to a setting before a sample count: Double, so the sum is the original's.
  csSnareTailSeconds: Double = 0.03;
  csPulsarTailSeconds: Double = 0.07;

function SynthShape(Hz, Lowpass: Double): Double;
begin
  Result := SynthHighpassGain(Hz, 40.0, 2) * SynthLowpassGain(Hz, Lowpass, 2);
end;

function SynthPowerHarmonics(Count: integer; Power: Double): TSynthSignal;
var
  HarmonicPos: integer;
begin
  SetLength(Result, Count);
  for HarmonicPos := 1 to Count do
    if Power = 1 then
      Result[HarmonicPos - 1] := 1.0 / HarmonicPos
    else
      Result[HarmonicPos - 1] := 1.0 / Math.Power(HarmonicPos, Power);
end;

// Seconds of sample SamplePos.
function SampleTime(SamplePos: integer): Double; inline;
begin
  Result := SamplePos / csSynthRate;
end;

function SynthStrikeEnvelope(SampleCount: integer; Attack, Tau: Double): TSynthSignal;
var
  SamplePos: integer;
  Seconds: Double;
begin
  Result := nil;
  SetLength(Result, Max(SampleCount, 0));
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Seconds := SampleTime(SamplePos);
    Result[SamplePos] := (1 - Exp(-Seconds / Attack)) * Exp(-Seconds / Tau);
  end;
end;

// (ratio, amplitude, decay share) triples as partials.
function PartialTable(const Values: array of Double): TSynthPartials;
var
  PartialPos: integer;
begin
  SetLength(Result, Length(Values) div 3);
  for PartialPos := 0 to High(Result) do
  begin
    Result[PartialPos].Ratio := Values[3 * PartialPos];
    Result[PartialPos].Amp := Values[3 * PartialPos + 1];
    Result[PartialPos].DecayShare := Values[3 * PartialPos + 2];
  end;
end;

function SynthPartialsNote(Hz: Double; SampleCount: integer; Tau, Attack: Double;
  const Partials: TSynthPartials; Lowpass: Double): TSynthSignal;
var
  PartialPos, SamplePos: integer;
  Gain, Omega, Decay, Seconds: Double;
begin
  Result := nil; // a managed result may arrive holding the caller's old array
  SetLength(Result, Max(SampleCount, 0));
  for PartialPos := 0 to High(Partials) do
  begin
    Gain := Partials[PartialPos].Amp * SynthShape(Hz * Partials[PartialPos].Ratio, Lowpass);
    Omega := 2 * csSynthPi * Hz * Partials[PartialPos].Ratio;
    Decay := Tau * Partials[PartialPos].DecayShare;
    for SamplePos := 0 to SampleCount - 1 do
    begin
      Seconds := SampleTime(SamplePos);
      Result[SamplePos] := Result[SamplePos] + Gain * Sin(Omega * Seconds) * Exp(-Seconds / Decay);
    end;
  end;
  for SamplePos := 0 to SampleCount - 1 do
    Result[SamplePos] := Result[SamplePos] * (1 - Exp(-SampleTime(SamplePos) / Attack));
  SynthLinearFadeOut(Result, SynthSampleCount(0.03));
end;

function SynthPluck(Hz: Double; SampleCount: integer; Tau, Bright, Lowpass: Double): TSynthSignal;
begin
  Result := SynthPartialsNote(Hz, SampleCount, Tau, 0.004,
    PartialTable([1.0, 1.0, 1.0, 2.0, 0.25 * Bright, 0.6, 3.0, 0.08 * Bright, 0.4]), Lowpass);
end;

function SynthBell(Hz: Double; SampleCount: integer; Tau, Lowpass: Double): TSynthSignal;
begin
  Result := SynthPartialsNote(Hz, SampleCount, Tau, 0.002,
    PartialTable([1.0, 1.0, 1.0, 2.0, 0.28, 0.55, 3.0, 0.07, 0.35]), Lowpass);
end;

function SynthPizzicato(Hz: Double; SampleCount: integer; Tau, Lowpass: Double): TSynthSignal;
begin
  Result := SynthPartialsNote(Hz, SampleCount, Tau, 0.003,
    PartialTable([1.0, 1.0, 1.0, 2.0, 0.45, 0.55, 3.0, 0.22, 0.4, 4.0, 0.1, 0.3, 5.0, 0.05, 0.25]), Lowpass);
end;

function SynthMusicBox(Hz: Double; SampleCount: integer; Tau, Lowpass: Double): TSynthSignal;
begin
  // A second tine 3.5 cents sharp (a slow shimmer) and a short ping at 5.4 times the pitch.
  Result := SynthPartialsNote(Hz, SampleCount, Tau, 0.0015,
    PartialTable([1.0, 1.0, 1.0, 1.002, 0.3, 0.9, 2.0, 0.1, 0.4, 5.4, 0.04, 0.08]), Lowpass);
end;

function SynthWoodblock(Hz, Lowpass: Double): TSynthSignal;
begin
  Result := SynthPartialsNote(Hz, SynthSampleCount(0.06), 0.018, 0.0005,
    PartialTable([1.0, 1.0, 1.0, 2.76, 0.3, 0.5]), Lowpass);
end;

function SynthPiano(Hz: Double; SampleCount: integer; Tau, Lowpass: Double): TSynthSignal;
begin
  Result := SynthPartialsNote(Hz, SampleCount, Tau, 0.003,
    PartialTable([1.0, 1.0, 1.0, 2.003, 0.45, 0.6, 3.008, 0.2, 0.45, 4.015, 0.1, 0.35, 5.025, 0.05, 0.28]), Lowpass);
end;

function SynthSquarePluck(Hz: Double; SampleCount: integer; Tau, Lowpass: Double): TSynthSignal;
begin
  Result := SynthPartialsNote(Hz, SampleCount, Tau, 0.003,
    PartialTable([1.0, 1.0, 1.0, 3.0, 0.33, 0.55, 5.0, 0.2, 0.4, 7.0, 0.14, 0.3]), Lowpass);
end;

function SynthSynthBass(Hz: Double; SampleCount: integer; Tau, Cutoff: Double): TSynthSignal;
var
  BassPartials: TSynthPartials;
  HarmonicPos: integer;
begin
  SetLength(BassPartials, 10);
  for HarmonicPos := 1 to 10 do
  begin
    BassPartials[HarmonicPos - 1].Ratio := HarmonicPos;
    BassPartials[HarmonicPos - 1].Amp := 1.0 / HarmonicPos;
    BassPartials[HarmonicPos - 1].DecayShare := 1.0 / (1 + 0.35 * (HarmonicPos - 1));
  end;
  Result := SynthPartialsNote(Hz, SampleCount, Tau, 0.004, BassPartials, Cutoff);
end;

function SynthFmPluck(var Fft: TSynthFFT; Hz: Double; SampleCount: integer;
  Tau, Index, Lowpass: Double): TSynthSignal;
var
  SamplePos: integer;
  Seconds, Omega: Double;
  Tone, Envelope: TSynthSignal;

  function PluckGain(GainHz: Double): Double;
  begin
    Result := SynthLowpassGain(GainHz, Lowpass, 2) * SynthHighpassGain(GainHz, 120.0, 2);
  end;

begin
  SetLength(Tone, Max(SampleCount, 0));
  Envelope := SynthStrikeEnvelope(SampleCount, 0.002, Tau);
  Omega := 2 * csSynthPi * Hz;
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Seconds := SampleTime(SamplePos);
    Tone[SamplePos] := Sin(Omega * Seconds + Index * Exp(-Seconds / (0.25 * Tau)) * Sin(2 * csSynthPi * 2 * Hz * Seconds)) *
      Envelope[SamplePos];
  end;
  Result := SynthFiltered(Fft, Tone, @PluckGain);
  SynthLinearFadeOut(Result, SynthSampleCount(0.02));
end;

function SynthAnalogBass(Hz: Double; SampleCount: integer; Tau, CutHigh, CutLow, FilterTau,
  Detune: Double): TSynthSignal;
var
  Cutoff, Envelope: TSynthSignal;
  SamplePos, HarmonicPos, SawPos: integer;
  SawHz, Phase, Omega, Ratio: Double;
begin
  Result := nil;
  SetLength(Result, Max(SampleCount, 0));
  if SampleCount < 1 then Exit;
  SetLength(Cutoff, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do
    Cutoff[SamplePos] := CutLow + (CutHigh - CutLow) * Exp(-SampleTime(SamplePos) / FilterTau);
  HarmonicPos := 1;
  while HarmonicPos * Hz < Min(3 * CutHigh, 5000.0) do
  begin
    for SawPos := 0 to 1 do
    begin
      if SawPos = 0 then
      begin
        SawHz := Hz;
        Phase := 0.0;
      end
      else
      begin
        SawHz := Hz * Power(2, Detune / 1200);
        Phase := 1.3 * HarmonicPos;
      end;
      Omega := 2 * csSynthPi * HarmonicPos * SawHz;
      for SamplePos := 0 to SampleCount - 1 do
      begin
        Ratio := HarmonicPos * SawHz / Cutoff[SamplePos];
        Result[SamplePos] := Result[SamplePos] + (1.0 / HarmonicPos) / Sqrt(1 + Sqr(Sqr(Ratio))) *
          Sin(Omega * SampleTime(SamplePos) + Phase);
      end;
    end;
    Inc(HarmonicPos);
  end;
  Envelope := SynthStrikeEnvelope(SampleCount, 0.003, Tau);
  for SamplePos := 0 to SampleCount - 1 do Result[SamplePos] := Result[SamplePos] * Envelope[SamplePos];
  SynthLinearFadeOut(Result, SynthSampleCount(0.015));
  SynthScaleToPeak(Result, 1e-12);
end;

function SynthKick(var Fft: TSynthFFT; var Rng: TSynthRandom; HighHz, LowHz, Tau, Click,
  Seconds: Double): TSynthSignal;
var
  SampleCount, SamplePos: integer;
  Glide, Phase, Burst, Clicked, Envelope: TSynthSignal;

  function ClickGain(Hz: Double): Double;
  begin
    Result := SynthLowpassGain(Hz, 2500.0, 2) * SynthHighpassGain(Hz, 400.0, 2);
  end;

begin
  SampleCount := SynthSampleCount(Seconds);
  SetLength(Glide, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do
    Glide[SamplePos] := LowHz + (HighHz - LowHz) * Exp(-SampleTime(SamplePos) / 0.035);
  Phase := SynthTonePhase(Glide);
  Burst := SynthRandomNormals(Rng, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do
    Burst[SamplePos] := Burst[SamplePos] * Exp(-SampleTime(SamplePos) / 0.003);
  Clicked := SynthFiltered(Fft, Burst, @ClickGain);
  SetLength(Result, SampleCount);
  Envelope := SynthStrikeEnvelope(SampleCount, 0.002, Tau);
  for SamplePos := 0 to SampleCount - 1 do
    Result[SamplePos] := Sin(Phase[SamplePos]) * Envelope[SamplePos] + Click * Clicked[SamplePos];
  SynthLinearFadeOut(Result, SynthSampleCount(0.03));
  SynthScaleToPeak(Result);
end;

// SampleCount normal draws times exp(-t / DecaySeconds) and, when RiseSeconds > 0, 1 - exp(-t / RiseSeconds).
function NoiseBurst(var Rng: TSynthRandom; SampleCount: integer; DecaySeconds, RiseSeconds: Double): TSynthSignal;
var
  SamplePos: integer;
  Time, Rise: Double;
begin
  Result := SynthRandomNormals(Rng, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Time := SampleTime(SamplePos);
    if RiseSeconds > 0 then Rise := 1 - Exp(-Time / RiseSeconds) else Rise := 1.0;
    Result[SamplePos] := Result[SamplePos] * Exp(-Time / DecaySeconds) * Rise;
  end;
end;

function SynthHat(var Fft: TSynthFFT; var Rng: TSynthRandom; Tau, Center: Double): TSynthSignal;

  function HatGain(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, Center, 0.3) * SynthHighpassGain(Hz, 4500.0, 4) * SynthLowpassGain(Hz, 9000.0, 4);
  end;

begin
  Result := SynthFiltered(Fft, NoiseBurst(Rng, SynthSampleCount(0.09), Tau, 0.0005), @HatGain);
  SynthLinearFadeOut(Result, SynthSampleCount(0.01));
  SynthScaleToPeak(Result);
end;

function SynthClap(var Fft: TSynthFFT; var Rng: TSynthRandom; Center: Double): TSynthSignal;
var
  SamplePos: integer;
  Time: Double;

  function ClapGain(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, Center, 0.5) * SynthLowpassGain(Hz, 3500.0, 4);
  end;

begin
  Result := SynthFiltered(Fft, NoiseBurst(Rng, SynthSampleCount(0.11), 0.03, 0.001), @ClapGain);
  for SamplePos := 0 to High(Result) do
  begin
    Time := SampleTime(SamplePos);
    Result[SamplePos] := Result[SamplePos] + 0.6 * Sin(2 * csSynthPi * 190 * Time) * Exp(-Time / 0.03);
  end;
  SynthLinearFadeOut(Result, 480);
  SynthScaleToPeak(Result);
end;

function SynthClock(var Fft: TSynthFFT; var Rng: TSynthRandom; Center: Double): TSynthSignal;
var
  SamplePos: integer;
  Time: Double;

  function ClockGain(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, Center, 0.25) * SynthLowpassGain(Hz, 7000.0, 4);
  end;

begin
  Result := SynthFiltered(Fft, NoiseBurst(Rng, SynthSampleCount(0.03), 0.0015, 0), @ClockGain);
  for SamplePos := 0 to High(Result) do
  begin
    Time := SampleTime(SamplePos);
    Result[SamplePos] := Result[SamplePos] + 0.4 * Sin(2 * csSynthPi * Center * Time) * Exp(-Time / 0.004);
  end;
  SynthLinearFadeOut(Result, SynthSampleCount(0.005));
  SynthScaleToPeak(Result);
end;

function SynthRiser(var Fft: TSynthFFT; var Rng: TSynthRandom; Seconds, LowHz, HighHz: Double): TSynthSignal;
var
  SampleCount, SamplePos: integer;
  Swell: Double;

  function SweepCenter(U: Double): Double;
  begin
    Result := LowHz * Power(HighHz / LowHz, U);
  end;

begin
  SampleCount := SynthSampleCount(Seconds);
  Result := SynthBandSweep(Fft, SynthRandomNormals(Rng, SampleCount), @SweepCenter, 0.35);
  for SamplePos := 0 to SampleCount - 1 do
  begin
    if SampleCount > 1 then
      Swell := Sin(0.5 * csSynthPi * (SamplePos / (SampleCount - 1)))
    else
      Swell := 0.0;
    Result[SamplePos] := Result[SamplePos] * (Swell * Swell * Swell);
  end;
  SynthLinearFadeOut(Result, SynthSampleCount(0.01));
  SynthScaleToPeak(Result);
end;

function SynthSnap(var Fft: TSynthFFT; var Rng: TSynthRandom; Tone, Decay: Double): TSynthSignal;

  function SnapGain(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, Tone, 0.6) * SynthLowpassGain(Hz, 1.8 * Tone, 4);
  end;

begin
  Result := SynthFiltered(Fft, NoiseBurst(Rng, SynthSampleCount(0.08), Decay, 0.0008), @SnapGain);
  SynthLinearFadeOut(Result, SynthSampleCount(0.01));
  SynthScaleToPeak(Result);
end;

function SynthGatedSnare(var Fft: TSynthFFT; var Rng: TSynthRandom; Gate, Body: Double): TSynthChannels;
var
  SampleCount, SamplePos, ChannelPos: integer;
  Crack, BodyHz, Tone, Room, GateEnvelope, RoomEnvelope: TSynthSignal;
  Time, CrackPeak, RoomPeak, OutPeak: Double;

  function CrackGain(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 1800.0, 0.6) * SynthLowpassGain(Hz, 4500.0, 4);
  end;

  function RoomGain(Hz: Double): Double;
  begin
    Result := SynthHighpassGain(Hz, 900.0, 2) * SynthLowpassGain(Hz, 4500.0, 4) * SynthBandGain(Hz, 2000.0, 0.9);
  end;

begin
  SampleCount := SynthSampleCount(Gate, csSnareTailSeconds);
  Crack := SynthFiltered(Fft, NoiseBurst(Rng, SampleCount, 0.01, 0), @CrackGain);
  SetLength(BodyHz, SampleCount);
  SetLength(GateEnvelope, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Time := SampleTime(SamplePos);
    BodyHz[SamplePos] := Body * (1 + 0.35 * Exp(-Time / 0.01));
    if Time < Gate then
      GateEnvelope[SamplePos] := 1.0
    else
      GateEnvelope[SamplePos] := Cos(0.5 * csSynthPi * EnsureRange((Time - Gate) / 0.02, 0.0, 1.0));
  end;
  Tone := SynthTonePhase(BodyHz);
  for SamplePos := 0 to SampleCount - 1 do
    Tone[SamplePos] := Sin(Tone[SamplePos]) * Exp(-SampleTime(SamplePos) / 0.05);
  CrackPeak := SynthPeak(Crack);
  RoomEnvelope := SynthStrikeEnvelope(SampleCount, 0.012, 0.5);
  SetLength(Result, 2);
  for ChannelPos := 0 to 1 do
  begin
    Room := SynthFiltered(Fft, SynthRandomNormals(Rng, SampleCount), @RoomGain);
    for SamplePos := 0 to SampleCount - 1 do Room[SamplePos] := Room[SamplePos] * RoomEnvelope[SamplePos];
    RoomPeak := SynthPeak(Room);
    SetLength(Result[ChannelPos], SampleCount);
    for SamplePos := 0 to SampleCount - 1 do
      Result[ChannelPos][SamplePos] := (0.8 * Crack[SamplePos] + 0.9 * Tone[SamplePos] +
        0.7 * Room[SamplePos] / RoomPeak * CrackPeak) * GateEnvelope[SamplePos];
  end;
  OutPeak := Max(SynthPeak(Result[0]), SynthPeak(Result[1]));
  for ChannelPos := 0 to 1 do
    for SamplePos := 0 to SampleCount - 1 do
      Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] / OutPeak;
end;

function SynthPulsarPulse(var Fft: TSynthFFT; var Rng: TSynthRandom; HighHz, LowHz, Sweep, Noise,
  Lowpass: Double): TSynthSignal;
const
  csProfileWidth = 0.006;
var
  SampleCount, SamplePos: integer;
  Glide, Chirp, Burst, Envelope: TSynthSignal;
  Time, BurstPeak: Double;

  function BurstGain(Hz: Double): Double;
  begin
    Result := SynthHighpassGain(Hz, 150.0, 2) * SynthLowpassGain(Hz, Lowpass, 4);
  end;

  function PulseGain(Hz: Double): Double;
  begin
    Result := SynthLowpassGain(Hz, Lowpass, 2) * SynthHighpassGain(Hz, 60.0, 2);
  end;

begin
  SampleCount := SynthSampleCount(Sweep, csPulsarTailSeconds);
  SetLength(Glide, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do
    Glide[SamplePos] := LowHz + (HighHz - LowHz) * Exp(-SampleTime(SamplePos) / (Sweep / 3));
  Chirp := SynthTonePhase(Glide);
  Burst := SynthRandomNormals(Rng, SampleCount);
  Envelope := SynthStrikeEnvelope(SampleCount, 0.0015, Sweep);
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Time := SampleTime(SamplePos);
    Chirp[SamplePos] := Sin(Chirp[SamplePos]) * Envelope[SamplePos];
    // A pulse profile: rises to 1 at csProfileWidth s, then falls.
    Burst[SamplePos] := Burst[SamplePos] * ((Time / csProfileWidth) * Exp(1 - Time / csProfileWidth));
  end;
  Burst := SynthFiltered(Fft, Burst, @BurstGain);
  BurstPeak := Max(SynthPeak(Burst), 1e-12);
  for SamplePos := 0 to SampleCount - 1 do
    Chirp[SamplePos] := Chirp[SamplePos] + Noise * Burst[SamplePos] / BurstPeak;
  Result := SynthFiltered(Fft, Chirp, @PulseGain);
  SynthLinearFadeOut(Result, SynthSampleCount(0.02));
  SynthScaleToPeak(Result);
end;

function SynthCircularSmooth(const X: TSynthSignal; Width: integer): TSynthSignal;
var
  SampleCount, SamplePos, FirstOffset, LastOffset, Offset: integer;
  Sum: Double;
begin
  if Width < 1 then
    raise Exception.Create('SynthCircularSmooth: the window needs at least one sample.');
  SampleCount := Length(X);
  Result := nil;
  SetLength(Result, SampleCount);
  if SampleCount = 0 then Exit;
  if Width >= SampleCount then
  begin
    // The kernel's slice is cut at the signal's length: every weight is 1 / Width.
    Sum := 0;
    for SamplePos := 0 to SampleCount - 1 do Sum := Sum + X[SamplePos];
    for SamplePos := 0 to SampleCount - 1 do Result[SamplePos] := Sum / Width;
    Exit;
  end;
  // Result[i] = (X[i - LastOffset] + ... + X[i + Width div 2]) / Width, indices wrapping.
  FirstOffset := -(Width div 2);
  LastOffset := Width - 1 - Width div 2;
  Sum := 0;
  for Offset := FirstOffset to LastOffset do
    Sum := Sum + X[SynthFloorMod(-Offset, SampleCount)];
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Result[SamplePos] := Sum / Width;
    Sum := Sum + X[SynthFloorMod(SamplePos + 1 - FirstOffset, SampleCount)] -
      X[SynthFloorMod(SamplePos - LastOffset, SampleCount)];
  end;
end;

function SynthStatic(var Fft: TSynthFFT; var Rng: TSynthRandom; Total: integer; LowHz, HighHz,
  Wander: Double): TSynthChannels;
var
  Level, Band: TSynthSignal;
  ChannelPos, SamplePos: integer;
  LevelPeak, Rms: Double;

  function StaticGain(Hz: Double): Double;
  begin
    Result := SynthHighpassGain(Hz, LowHz, 2) * SynthLowpassGain(Hz, HighHz, 3);
  end;

begin
  Level := SynthCircularSmooth(SynthRandomNormals(Rng, Total), SynthSampleCount(Wander));
  LevelPeak := SynthPeak(Level);
  for SamplePos := 0 to Total - 1 do
    Level[SamplePos] := 0.6 + 0.4 * Level[SamplePos] / LevelPeak;
  SetLength(Result, 2);
  for ChannelPos := 0 to 1 do
  begin
    Band := SynthFilteredCircular(Fft, SynthRandomNormals(Rng, Total), @StaticGain);
    Rms := SynthRms(Band);
    SetLength(Result[ChannelPos], Total);
    for SamplePos := 0 to Total - 1 do
      Result[ChannelPos][SamplePos] := Band[SamplePos] / Rms * Level[SamplePos];
  end;
end;

function SynthPadWave(var Fft: TSynthFFT; var Rng: TSynthRandom; const Notes: array of Double;
  Count: integer; const Harmonics: array of Double; WidthCents, Lowpass: Double): TSynthSignal;
var
  SpecRe, SpecIm: TSynthSignal;
  NotePos, HarmonicPos, BinPos, FirstBin, LastBin, BinCount: integer;
  BinHz, PartialHz, Sigma, Amp, Bump, Angle: Double;
  Rms: Double;
  SamplePos: integer;
begin
  BinHz := csSynthRate / Count;
  BinCount := Count div 2 + 1;
  SetLength(SpecRe, BinCount);
  SetLength(SpecIm, BinCount);
  for NotePos := 0 to High(Notes) do
    for HarmonicPos := 1 to Length(Harmonics) do
    begin
      PartialHz := SynthNoteHz(Notes[NotePos]) * HarmonicPos;
      if PartialHz > Lowpass * 2 then Break;
      Sigma := Max(PartialHz * (Power(2, WidthCents / 1200) - 1) / 2, BinHz);
      FirstBin := Max(Trunc((PartialHz - 4 * Sigma) / BinHz), 1);
      LastBin := Min(Trunc((PartialHz + 4 * Sigma) / BinHz) + 2, BinCount) - 1;
      Amp := Harmonics[HarmonicPos - 1] * SynthShape(PartialHz, Lowpass);
      for BinPos := FirstBin to LastBin do
      begin
        Bump := Exp(-0.5 * Sqr((BinPos * BinHz - PartialHz) / Sigma)) / Sqrt(Sigma);
        Angle := SynthRandomUniform(Rng, 0, 2 * csSynthPi);
        SpecRe[BinPos] := SpecRe[BinPos] + Amp * Bump * Cos(Angle);
        SpecIm[BinPos] := SpecIm[BinPos] + Amp * Bump * Sin(Angle);
      end;
    end;
  Result := SynthInverseRealFFT(Fft, SpecRe, SpecIm, Count);
  Rms := Max(SynthRms(Result), 1e-12);
  for SamplePos := 0 to Count - 1 do Result[SamplePos] := Result[SamplePos] / Rms;
end;

end.
