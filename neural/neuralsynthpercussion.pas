(*
neuralsynthpercussion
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

// Orchestral percussion of Synth scores (the original's percussion.py): timpani
// and concert toms played by note name, a taiko, a concert bass drum, a frame
// drum and a snare drum played as drum steps, a suspended cymbal and a tam-tam.
// Every drum is a sum of the modes its head or its metal has: a struck head's
// modes die each at its own speed, the mallet low-passes the blow, the blow
// stretches the head (the pitch starts sharp); metal is single modes below and
// bands of noise above. Rolls and swells are trains of blows through the drum's
// own ring. No cache and no global state (the original remembers its drums).
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthpercussion;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$modeswitch nestedprocvars}
{$ENDIF}
{$Q-}{$R-}{$J-}
{$MINFPCONSTPREC 64}

interface

uses
  SysUtils, Math, neuralsynthdsp, neuralsynthadditive, neuralsynthbrass;

type
  TSynthHeadKind = (shkTimpano, shkTom, shkTaiko, shkBassDrum, shkFrameDrum, shkSnare);
  TSynthMetalKind = (smkCymbal, smkTamTam);

  { A drum's settings (the instrument table's, by name; a setting the drum lacks keeps the
    value given here). Stroke: 0 hit, 1 roll or swell. }
  // Coded by Claude (AI).
  TSynthDrumSettings = record
    Stroke: integer;
    Speed, Mallet, Decay, Ring, Drop, Shell, Pitch, Edge, Players, Apart, Snares, Bloom: Double;
  end;

// Seconds the main mode of the head Kind tuned to Hz takes to fall by 60 dB.
function SynthDrumRingSeconds(Kind: TSynthHeadKind; Hz: Double; Decay: Double = 1.0): Double;
// The frequencies in Hz of the head Kind's modes when it is tuned to Hz.
function SynthDrumModes(Kind: TSynthHeadKind; Hz: Double): TSynthSignal;
{ One blow on the head Kind tuned to Hz, ringing out: mono, its first 0.15 s at RMS 1 (peak
  at most 3.6 times it). DrumText names this one drum (its modes a little off the model's). }
function SynthStruck(var Fft: TSynthFFT; Kind: TSynthHeadKind; Hz, Mallet, Decay, Drop, Edge, Shell: Double;
  const DrumText: string): TSynthSignal;
{ A timpano (Kind shkTimpano) or concert tom at Hz for SampleCount samples: one blow, cut and
  damped, or a roll (SampleCount held plus ring; one no longer than the ring is refused). }
function SynthPitchedDrumNote(var Fft: TSynthFFT; Kind: TSynthHeadKind; Hz: Double; SampleCount: integer;
  const Settings: TSynthDrumSettings; const SeedText: string): TSynthChannels;
{ A taiko, bass drum or frame drum (or an ensemble of Players): mono for one, stereo for
  more. SeedShift 0 draws as the port always does; another value moves every draw (tests). }
function SynthBigDrumHit(var Fft: TSynthFFT; Kind: TSynthHeadKind; const Settings: TSynthDrumSettings;
  SeedShift: integer): TSynthChannels;
// An orchestral snare drum (or a line of them): one blow, or a roll for HeldSamples.
function SynthSnareDrumHit(var Fft: TSynthFFT; const Settings: TSynthDrumSettings; HeldSamples: integer;
  SeedShift: integer): TSynthChannels;
// A cymbal or tam-tam: one blow ringing out, or a swell growing for HeldSamples; stereo.
function SynthMetalHit(var Fft: TSynthFFT; Kind: TSynthMetalKind; const Settings: TSynthDrumSettings;
  HeldSamples: integer; SeedShift: integer): TSynthChannels;
// The seed text of a drum's generator: Text, and the seed shift when it is not 0.
function SynthShiftedSeed(const Text: string; SeedShift: integer): string;

implementation

const
  csMembrane: array[0..15] of Double = (1.0, 1.594, 2.136, 2.296, 2.653, 2.918, 3.156, 3.501, 3.600, 3.652,
    4.060, 4.154, 4.601, 4.832, 5.131, 5.412);
  csKettle: array[0..14] of Double = (1.0, 1.504, 1.99, 2.44, 2.91, 3.36, 3.79, 4.22, 4.65, 5.07, 5.50, 5.93, 6.36,
    6.79, 7.22);
  csLoudSeconds: Double = 0.15;
  csMetalSeconds: Double = 0.4;
  csHighestPeak = 3.6;
  csRollLevel = 0.7;
  csSigns: array[0..10] of Double = (1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
  csDamp: Double = 0.07;
  csTail: Double = 0.05;
  csWiresRise: Double = 0.0015;
  csMetalRise: Double = 0.002;
  csSwellRise: Double = 0.05;
  csBands = 14;

type
  // A further mode: multiple of the pitch, level, share of the lowest mode's ring (or seconds, for a shell).
  // Coded by Claude (AI).
  TExtraMode = record
    Multiple, Level, Ring: Double;
  end;

  { A drum: its Modes (multiples of the pitch), Falls (level m^-falls) and Dies (ring m^-dies),
    Seconds of ring at 110 Hz, ByPitch, the mallet's contact low-pass, its knock, More and Shell modes, Lasting. }
  // Coded by Claude (AI).
  THead = record
    Name: string;
    Modes: TSynthSignal;
    Falls, Dies, Seconds, ByPitch, ContactLow, ContactHigh, KnockLevel, KnockCenter: Double;
    More, Shell: array of TExtraMode;
    Lasting: TSynthSignal;
  end;

  // A cymbal or gong: lowest mode, single modes up to Dense Hz, ring, how much faster high partials die, tilt, bloom.
  // Coded by Claude (AI).
  TMetal = record
    Name: string;
    Lowest: Double;
    Single: integer;
    Dense, Seconds, Faster, Tilt, BloomGrows, BloomMore: Double;
  end;

  TPlayerHit = function(Player: integer): TSynthSignal is nested;

function SynthShiftedSeed(const Text: string; SeedShift: integer): string;
begin
  if SeedShift = 0 then Result := Text else Result := Text + ':shift ' + IntToStr(SeedShift);
end;

function Extra(Multiple, Level, Ring: Double): TExtraMode;
begin
  Result.Multiple := Multiple;
  Result.Level := Level;
  Result.Ring := Ring;
end;

function Values(const Items: array of Double): TSynthSignal;
var
  ItemPos: integer;
begin
  Result := nil;
  SetLength(Result, Length(Items));
  for ItemPos := 0 to High(Items) do Result[ItemPos] := Items[ItemPos];
end;

function Head(Kind: TSynthHeadKind): THead;

  procedure Fill(const Name: string; const Modes: array of Double; Falls, Dies, Seconds, ByPitch, ContactLow,
    ContactHigh, KnockLevel, KnockCenter: Double);
  begin
    Result.Name := Name;
    Result.Modes := Values(Modes);
    Result.Falls := Falls;
    Result.Dies := Dies;
    Result.Seconds := Seconds;
    Result.ByPitch := ByPitch;
    Result.ContactLow := ContactLow;
    Result.ContactHigh := ContactHigh;
    Result.KnockLevel := KnockLevel;
    Result.KnockCenter := KnockCenter;
  end;

begin
  Result := Default(THead);
  case Kind of
    shkTimpano:
      begin
        Fill('timpano', csKettle, 1.3, 0.6, 2.6, 0.5, 160.0, 3000.0, 0.2, 6.0);
        // The kettle's short-lived modes without a line across; the (0,1) under the note is the blow's thump.
        Result.More := [Extra(0.85, 0.5, 0.07), Extra(1.68, 0.25, 0.08), Extra(2.09, 0.2, 0.1), Extra(2.66, 0.12, 0.08)];
        Result.Lasting := Values([1.0, 1.25, 1.15, 0.9]);
      end;
    shkTom:
      begin
        Fill('tom', csMembrane, 1.6, 1.2, 0.95, 0.5, 350.0, 5000.0, 0.2, 9.0);
        Result.Shell := [Extra(3.4, 0.16, 0.16), Extra(5.3, 0.1, 0.11)];
      end;
    shkTaiko:
      begin
        Fill('taiko', csMembrane, 1.3, 1.4, 1.9, 0.4, 500.0, 4200.0, 0.8, 18.0);
        Result.Shell := [Extra(4.6, 0.3, 0.2), Extra(7.1, 0.22, 0.12)];
      end;
    shkBassDrum: Fill('bass drum', csMembrane, 1.2, 0.7, 3.4, 0.3, 110.0, 1500.0, 0.3, 8.0);
    shkFrameDrum: Fill('frame drum', csMembrane, 1.3, 1.0, 0.75, 0.4, 500.0, 5000.0, 0.35, 12.0);
  else
    Fill('snare drum', csMembrane, 0.8, 0.7, 0.3, 0.3, 900.0, 7000.0, 0.3, 14.0);
  end;
end;

function Metal(Kind: TSynthMetalKind): TMetal;
begin
  Result := Default(TMetal);
  if Kind = smkCymbal then
  begin
    Result.Name := 'cymbal';
    Result.Lowest := 310.0;
    Result.Single := 36;
    Result.Dense := 2600.0;
    Result.Seconds := 7.0;
    Result.Faster := 0.25;
    Result.Tilt := -0.5;
  end
  else
  begin
    Result.Name := 'tam-tam';
    Result.Lowest := 58.0;
    Result.Single := 44;
    Result.Dense := 900.0;
    Result.Seconds := 8.0;
    Result.Faster := 0.4;
    Result.Tilt := 0.6;
    Result.BloomGrows := 0.7;
    Result.BloomMore := 3.0;
  end;
end;

function SynthDrumModes(Kind: TSynthHeadKind; Hz: Double): TSynthSignal;
var
  ModePos: integer;
begin
  Result := Copy(Head(Kind).Modes);
  for ModePos := 0 to High(Result) do Result[ModePos] := Hz * Result[ModePos];
end;

function SynthDrumRingSeconds(Kind: TSynthHeadKind; Hz: Double; Decay: Double): Double;
var
  Made: THead;
begin
  Made := Head(Kind);
  // zwj: the original's pow(1.0, ByPitch) is exactly 1.0 (IEEE special case),
  // but FPC's math.Power(1.0, y) lands 2 ulps below 1 (dcc's FPU-based Power is
  // exact), and the ring length's Trunc then trims a sample off every
  // default-pitch struck drum (frame_drum 47399 vs the reference 47400). Pin
  // the exact cases; on Delphi both branches are bit-identical.
  if (110.0 / Hz = 1.0) or (Made.ByPitch = 0.0)
    then Result := Made.Seconds * Decay
    else Result := Made.Seconds * Power(110.0 / Hz, Made.ByPitch) * Decay;
end;

const
  // Samples between exact values of a running exponential or sine (between them a product steps it on).
  csAnchor = 1024;

{ exp(-Rate * n) for n below Count: a product per sample, exact at every csAnchor-th
  (a call to Exp per sample made a 10 s cymbal take seconds). }
function ExpRamp(Count: integer; Rate: Double): TSynthSignal;
var
  SamplePos: integer;
  Step, Value: Double;
begin
  Result := nil;
  SetLength(Result, Max(Count, 0));
  Step := Exp(-Rate);
  Value := 1;
  for SamplePos := 0 to Count - 1 do
  begin
    if SamplePos mod csAnchor = 0 then Value := Exp(-Rate * SamplePos);
    Result[SamplePos] := Value;
    Value := Value * Step;
  end;
end;

// A decay by 60 dB in Seconds over Count samples, faded to nothing over its last tenth.
function Dying(Count: integer; Seconds: Double): TSynthSignal;
begin
  Result := ExpRamp(Count, Ln(1000.0) / (Seconds * csSynthRate));
  SynthLinearFadeOut(Result, Max(Count div 10, 1));
end;

// Count samples of noise between about LowHz and HighHz, nothing above 16 kHz.
function DrumNoise(var Fft: TSynthFFT; var Rng: TSynthRandom; Count: integer; LowHz, HighHz: Double): TSynthSignal;

  function NoiseGain(Hz: Double): Double;
  begin
    Result := 1 / Sqrt(1 + Power(LowHz / Max(Hz, 1.0), 4)) / Sqrt(1 + Power(Hz / Min(HighHz, 12000.0), 6)) *
      EnsureRange((csSynthHighestPartial - Hz) / 2000.0, 0.0, 1.0);
  end;

begin
  Result := SynthFiltered(Fft, SynthRandomNormals(Rng, Count), @NoiseGain);
end;

{ Y with the RMS of its first Seconds set to 1 (a shorter hit counts as if it filled them),
  less when its peak would pass csHighestPeak times that. }
procedure SetUnit(var Y: TSynthSignal; Seconds: Double);
var
  Size, SamplePos: integer;
  Total, Divisor: Double;
begin
  Size := SynthSampleCount(Seconds);
  Total := 0;
  for SamplePos := 0 to Min(Size, Length(Y)) - 1 do Total := Total + Sqr(Y[SamplePos]);
  Divisor := Max(Max(Sqrt(Total / Size), SynthPeak(Y) / csHighestPeak), 1e-30);
  for SamplePos := 0 to High(Y) do Y[SamplePos] := Y[SamplePos] / Divisor;
end;

function SynthStruck(var Fft: TSynthFFT; Kind: TSynthHeadKind; Hz, Mallet, Decay, Drop, Edge, Shell: Double;
  const DrumText: string): TSynthSignal;
var
  Made: THead;
  Rng: TSynthRandom;
  Turns, Fall, Knock, Rise: TSynthSignal;
  Modes: array of TExtraMode;
  Ring, Longest, Cutoff, Falls, Total, ModeHz, Level, Hardness, KnockPeak, OutPeak, Seconds: Double;
  SampleCount, ModePos, SamplePos, Size, BaseCount: integer;
begin
  Made := Head(Kind);
  SynthRandomInit(Rng, 'drum:' + Made.Name + ':' + DrumText);
  Ring := SynthDrumRingSeconds(Kind, Hz, Decay) * (1 - 0.6 * Edge);
  Longest := 1.0;
  for ModePos := 0 to High(Made.Lasting) do Longest := Max(Longest, Made.Lasting[ModePos]);
  SampleCount := SynthSampleCount(Min(1.25 * Ring * Longest, 9.0)) + SynthSampleCount(csTail);
  Cutoff := Made.ContactLow * Power(Made.ContactHigh / Made.ContactLow, EnsureRange(Mallet, 0.0, 1.0));
  // The blow stretches the head: every mode starts sharp by Drop semitones and settles in about 60 ms.
  SetLength(Turns, SampleCount);
  Total := 0;
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Total := Total + Power(2, Drop / 12 * Exp(-(SamplePos / csSynthRate) / (0.045 + 4.0 / Hz)));
    Turns[SamplePos] := Total / csSynthRate;
  end;
  Result := nil;
  SetLength(Result, SampleCount);
  // A hard blow is short: it wakes the upper modes as much as the lower.
  Falls := Made.Falls * (1.5 - EnsureRange(Mallet, 0.0, 1.0));
  BaseCount := Length(Made.Modes);
  SetLength(Modes, BaseCount + Length(Made.More) + Length(Made.Shell));
  for ModePos := 0 to BaseCount - 1 do
  begin
    Modes[ModePos].Multiple := Made.Modes[ModePos];
    Modes[ModePos].Level := Power(Made.Modes[ModePos], -Falls) *
      (Power(1 - Edge, 1.5 / Made.Modes[ModePos]) + Edge * 0.5 * Min(Made.Modes[ModePos], 3.0));
    if ModePos <= High(Made.Lasting) then Modes[ModePos].Ring := Made.Lasting[ModePos]
    else Modes[ModePos].Ring := Power(Made.Modes[ModePos], -Made.Dies);
  end;
  for ModePos := 0 to High(Made.More) do Modes[BaseCount + ModePos] := Made.More[ModePos];
  for ModePos := 0 to High(Made.Shell) do
    Modes[BaseCount + Length(Made.More) + ModePos] := Extra(Made.Shell[ModePos].Multiple, Shell * Made.Shell[ModePos].Level,
      Made.Shell[ModePos].Ring / Max(Ring, 1e-6));
  for ModePos := 0 to High(Modes) do
  begin
    ModeHz := Hz * Modes[ModePos].Multiple;
    if (ModePos > 0) and (DrumText <> '') then ModeHz := ModeHz * (1 + SynthRandomUniform(Rng, -0.005, 0.005));
    if ModeHz > csSynthHighestPartial / 1.2 then Continue;
    Seconds := Ring * Modes[ModePos].Ring;
    Size := Min(SampleCount, SynthSampleCount(1.25 * Seconds) + 64);
    Level := Modes[ModePos].Level / (1 + Sqr(ModeHz / Cutoff));
    Fall := Dying(Size, Seconds);
    for SamplePos := 0 to Size - 1 do
      Result[SamplePos] := Result[SamplePos] + csSigns[ModePos mod Length(csSigns)] * Level *
        Sin(2 * csSynthPi * ModeHz * Turns[SamplePos]) * Fall[SamplePos];
  end;
  // The mallet's own sound: a knock over in milliseconds.
  Hardness := 0.05 + Power(Mallet, 1.5);
  Knock := DrumNoise(Fft, Rng, SampleCount, 0.5 * Made.KnockCenter * Hz * (0.5 + Mallet), Min(2.5 * Cutoff, 12000.0));
  Fall := ExpRamp(SampleCount, 1 / ((0.008 + 1.0 / Cutoff) * csSynthRate));
  for SamplePos := 0 to SampleCount - 1 do Knock[SamplePos] := Knock[SamplePos] * Fall[SamplePos];
  KnockPeak := Max(SynthPeak(Knock), 1e-12);
  OutPeak := SynthPeak(Result);
  for SamplePos := 0 to SampleCount - 1 do
    Result[SamplePos] := Result[SamplePos] + Made.KnockLevel * Hardness * Knock[SamplePos] / KnockPeak * OutPeak;
  Rise := SynthRaisedCosine(SampleCount, Max(Trunc(0.4 * csSynthRate / Cutoff), 8));
  for SamplePos := 0 to SampleCount - 1 do Result[SamplePos] := Result[SamplePos] * Rise[SamplePos];
  SetUnit(Result, csLoudSeconds);
end;

// Hit for Count samples: padded with silence, or cut and damped over its last 70 ms.
function Cut(const Hit: TSynthSignal; Count: integer): TSynthSignal;
var
  Fade: TSynthSignal;
  FadeCount, SamplePos: integer;
begin
  Result := nil;
  SetLength(Result, Count);
  for SamplePos := 0 to Min(Count, Length(Hit)) - 1 do Result[SamplePos] := Hit[SamplePos];
  if Count < Length(Hit) then
  begin
    FadeCount := Min(SynthSampleCount(csDamp), Count);
    Fade := SynthRaisedCosine(FadeCount, FadeCount);
    for SamplePos := 0 to FadeCount - 1 do
      Result[Count - FadeCount + SamplePos] := Result[Count - FadeCount + SamplePos] * (1 - Fade[SamplePos]);
  end;
end;

{ A roll as a train of blows over Held of Count samples: Speed blows a second, each up to 6 %
  early or late; Grows > 0: from 1 / (1 + 30 Grows) of the force to it; Period: blows on whole waves. }
function Strokes(Count, Held: integer; Speed: Double; var Rng: TSynthRandom; Grows: Double = 0;
  Period: Double = 0): TSynthSignal;
var
  BlowCount, BlowPos, At: integer;
  Times, Force: TSynthSignal;
begin
  BlowCount := Max(Trunc(Held / csSynthRate * Speed), 1);
  SetLength(Times, BlowCount);
  Times[0] := 0;
  for BlowPos := 1 to BlowCount - 1 do Times[BlowPos] := SynthRandomUniform(Rng, -0.06, 0.06);
  for BlowPos := 0 to BlowCount - 1 do
  begin
    Times[BlowPos] := (BlowPos + Times[BlowPos]) * (csSynthRate / Speed);
    if Period > 0 then Times[BlowPos] := Round(Times[BlowPos] / Period) * Period;
  end;
  SetLength(Force, BlowCount);
  for BlowPos := 0 to BlowCount - 1 do
  begin
    if BlowPos mod 2 = 0 then Force[BlowPos] := 1.0 else Force[BlowPos] := 0.88;
    Force[BlowPos] := Force[BlowPos] * SynthRandomUniform(Rng, 0.92, 1.08);
    if Grows > 0 then
      Force[BlowPos] := Force[BlowPos] * Power(1 + 30 * Grows, Min(Times[BlowPos] / Max(Held, 1), 1.0) - 1);
  end;
  Result := nil;
  SetLength(Result, Count);
  for BlowPos := 0 to BlowCount - 1 do
  begin
    At := EnsureRange(Trunc(Times[BlowPos]), 0, Count - 1);
    Result[At] := Result[At] + Force[BlowPos];
  end;
end;

{ Train played on a drum whose single blow is Hit (any channels): each blow adds its ring
  to what still sounds (a convolution, summed blow by blow). Held > 0: the roll's level set. }
function Rolled(const Hit: TSynthChannels; const Train: TSynthSignal; Held: integer): TSynthChannels;
var
  Count, ChannelPos, BlowPos, SamplePos, Last: integer;
  Total, Gain: Double;
begin
  Count := Length(Train);
  Result := nil;
  SetLength(Result, Length(Hit));
  for ChannelPos := 0 to High(Hit) do
  begin
    Result[ChannelPos] := nil;
    SetLength(Result[ChannelPos], Count);
    for BlowPos := 0 to Count - 1 do
      if Train[BlowPos] <> 0 then
      begin
        Last := Min(Count - BlowPos, Length(Hit[ChannelPos])) - 1;
        for SamplePos := 0 to Last do
          Result[ChannelPos][BlowPos + SamplePos] := Result[ChannelPos][BlowPos + SamplePos] +
            Train[BlowPos] * Hit[ChannelPos][SamplePos];
      end;
  end;
  if Held > 0 then
  begin
    // Over the last two thirds of its held time the roll has csRollLevel times the RMS of one blow's start.
    Total := 0;
    for ChannelPos := 0 to High(Result) do
      for SamplePos := Held div 3 to Max(Held, 1) - 1 do Total := Total + Sqr(Result[ChannelPos][SamplePos]);
    Gain := csRollLevel / Sqrt(Total / (Length(Result) * Max(Max(Held, 1) - Held div 3, 1)) + 1e-30);
    for ChannelPos := 0 to High(Result) do
      for SamplePos := 0 to Count - 1 do Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] * Gain;
  end;
end;

function MonoOf(const X: TSynthSignal): TSynthChannels;
begin
  Result := nil;
  SetLength(Result, 1);
  Result[0] := X;
end;

function SynthPitchedDrumNote(var Fft: TSynthFFT; Kind: TSynthHeadKind; Hz: Double; SampleCount: integer;
  const Settings: TSynthDrumSettings; const SeedText: string): TSynthChannels;
var
  Hit, Fade: TSynthSignal;
  Rng: TSynthRandom;
  Drop, Shell: Double;
  Held, FadeCount, SamplePos: integer;
begin
  SampleCount := Max(SampleCount, 0);
  if Kind = shkTimpano then
  begin
    Drop := 0.12 * (0.5 + Settings.Mallet);
    Shell := 0.0;
  end
  else
  begin
    Drop := Settings.Drop;
    Shell := Settings.Shell;
  end;
  Hit := SynthStruck(Fft, Kind, SynthRound(Hz, 4), Settings.Mallet, Settings.Decay, Drop, 0.0, Shell, SeedText);
  if Settings.Stroke <> 1 then Exit(MonoOf(Cut(Hit, SampleCount)));
  // A roll is levelled over its held part: with none (a length under the ring) the original's level is 1e15.
  if SampleCount <= SynthSampleCount(Settings.Ring) then
    raise Exception.Create(Format('a roll of %d samples has no held part: a seeded note''s length is held plus ring ' +
      '(ring %d samples)', [SampleCount, SynthSampleCount(Settings.Ring)]));
  Held := Max(SampleCount - SynthSampleCount(Settings.Ring), 1);
  FadeCount := Min(SynthSampleCount(csDamp), SampleCount);
  SynthRandomInit(Rng, 'roll:' + SeedText + ':' + SynthSeedHz(Hz) + ':' + IntToStr(SampleCount));
  Result := Rolled(MonoOf(Hit), Strokes(SampleCount, Held, Settings.Speed, Rng, 0, csSynthRate / Hz), Held);
  Fade := SynthRaisedCosine(SampleCount, FadeCount, SampleCount - FadeCount);
  for SamplePos := 0 to SampleCount - 1 do Result[0][SamplePos] := Result[0][SamplePos] * (1 - Fade[SamplePos]);
end;

{ PlayerCount drums together, MakeHit(k) player k's blow (mono): each up to Apart s late, up
  to 1.5 dB off, spread from left to right, with the energy of one drum; one player: mono. }
function Ensemble(MakeHit: TPlayerHit; PlayerCount: integer; Apart: Double; const Name: string;
  SeedShift: integer): TSynthChannels;
var
  Rng: TSynthRandom;
  Hits: array of TSynthSignal;
  Late, Places: TSynthSignal;
  Earliest, Angle, Gain, OnePower, AllPower: Double;
  PlayerPos, SampleCount, SamplePos, Delay, ChannelPos: integer;
begin
  if PlayerCount <= 1 then Exit(MonoOf(Copy(MakeHit(0))));
  SynthRandomInit(Rng, SynthShiftedSeed('ensemble:' + Name + ':' + IntToStr(PlayerCount), SeedShift));
  SetLength(Late, PlayerCount);
  for PlayerPos := 0 to PlayerCount - 1 do Late[PlayerPos] := Trunc(SynthRandomUniform(Rng, 0.0, Apart) * csSynthRate);
  Earliest := Infinity;
  for PlayerPos := 0 to PlayerCount - 1 do Earliest := Min(Earliest, Late[PlayerPos]);
  SetLength(Hits, PlayerCount);
  SampleCount := 0;
  for PlayerPos := 0 to PlayerCount - 1 do
  begin
    Late[PlayerPos] := Late[PlayerPos] - Earliest;
    Hits[PlayerPos] := MakeHit(PlayerPos);
    SampleCount := Max(SampleCount, Length(Hits[PlayerPos]) + Trunc(Late[PlayerPos]));
  end;
  Places := SynthRandomPermutation(Rng, SynthLinspace(-1.0, 1.0, PlayerCount));
  Result := nil;
  SetLength(Result, 2);
  for ChannelPos := 0 to 1 do
  begin
    Result[ChannelPos] := nil;
    SetLength(Result[ChannelPos], SampleCount);
  end;
  for PlayerPos := 0 to PlayerCount - 1 do
  begin
    Angle := (0.7 * Places[PlayerPos] + 1) * csSynthPi / 4;
    Gain := Power(10, SynthRandomUniform(Rng, -1.5, 1.5) / 20) * Sqrt(2 / PlayerCount);
    Delay := Trunc(Late[PlayerPos]);
    for SamplePos := 0 to High(Hits[PlayerPos]) do
    begin
      Result[0][Delay + SamplePos] := Result[0][Delay + SamplePos] + Hits[PlayerPos][SamplePos] * (Gain * Cos(Angle));
      Result[1][Delay + SamplePos] := Result[1][Delay + SamplePos] + Hits[PlayerPos][SamplePos] * (Gain * Sin(Angle));
    end;
  end;
  // Drums a few milliseconds apart add up by chance: the ensemble's energy is set to one drum's.
  OnePower := 0;
  for SamplePos := 0 to High(Hits[0]) do OnePower := OnePower + Sqr(Hits[0][SamplePos]);
  AllPower := 0;
  for ChannelPos := 0 to 1 do
    for SamplePos := 0 to SampleCount - 1 do AllPower := AllPower + Sqr(Result[ChannelPos][SamplePos]);
  Gain := Sqrt(OnePower / (0.5 * AllPower + 1e-30));
  for ChannelPos := 0 to 1 do
    for SamplePos := 0 to SampleCount - 1 do Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] * Gain;
end;

function SynthBigDrumHit(var Fft: TSynthFFT; Kind: TSynthHeadKind; const Settings: TSynthDrumSettings;
  SeedShift: integer): TSynthChannels;
var
  Rng: TSynthRandom;
  Tuning: TSynthSignal;
  PlayerCount: integer;
  Drop, Edge: Double;

  // Each player's drum up to 3 % higher or lower.
  function PlayerHit(Player: integer): TSynthSignal;
  var
    Tuned: Double;
  begin
    if PlayerCount > 1 then Tuned := Settings.Pitch * (1 + Tuning[Player]) else Tuned := Settings.Pitch;
    Result := SynthStruck(Fft, Kind, SynthRound(Tuned, 4), Settings.Mallet, Settings.Decay, Drop, Edge, 1.0,
      SynthShiftedSeed('player ' + IntToStr(Player), SeedShift));
  end;

begin
  SynthRandomInit(Rng, SynthShiftedSeed('tuning:' + Head(Kind).Name, SeedShift));
  Tuning := SynthRandomUniforms(Rng, 16, -0.03, 0.03);
  PlayerCount := Max(Round(Settings.Players), 1);
  Edge := 0.0;
  case Kind of
    shkTaiko: Drop := Settings.Drop;
    shkBassDrum: Drop := 0.5;
  else
    Drop := 0.6;
    Edge := Settings.Edge;
  end;
  Result := Ensemble(@PlayerHit, PlayerCount, Settings.Apart, Head(Kind).Name, SeedShift);
end;

{ One blow on a snare drum: the head and the snare wires under it rattling (1 to 6 kHz,
  dying in 0.16 Decay s); mono, the first 0.15 s at RMS 1. }
function SnareBlow(var Fft: TSynthFFT; Pitch, Mallet, Snares, Decay: Double; Player, SeedShift: integer): TSynthSignal;
var
  HeadHit, Wires, Rise: TSynthSignal;
  Rng: TSynthRandom;
  Count, SamplePos: integer;
  Seconds, WirePower: Double;
begin
  HeadHit := SynthStruck(Fft, shkSnare, Pitch, Mallet, Decay, 0.3, 0.0, 1.0,
    SynthShiftedSeed('player ' + IntToStr(Player), SeedShift));
  Count := SynthSampleCount(0.45 * Decay + 0.1);
  SynthRandomInit(Rng, SynthShiftedSeed('snares:' + IntToStr(Player), SeedShift));
  Wires := DrumNoise(Fft, Rng, Count, 900.0, 5000.0 * (0.6 + 0.8 * Mallet));
  Rise := SynthRaisedCosine(Count, SynthSampleCount(csWiresRise));
  WirePower := 0;
  for SamplePos := 0 to Count - 1 do
  begin
    Seconds := SamplePos / csSynthRate;
    Wires[SamplePos] := Wires[SamplePos] * (0.25 * Exp(-Seconds / (0.016 * Decay)) + Exp(-Seconds / (0.055 * Decay))) *
      Rise[SamplePos];
    WirePower := WirePower + Sqr(Wires[SamplePos]);
  end;
  Result := nil;
  SetLength(Result, Max(Count, Length(HeadHit)));
  for SamplePos := 0 to High(HeadHit) do Result[SamplePos] := 0.35 * HeadHit[SamplePos];
  WirePower := Sqrt(WirePower / (csLoudSeconds * csSynthRate));
  for SamplePos := 0 to Count - 1 do
    Result[SamplePos] := Result[SamplePos] + 1.6 * Snares * Wires[SamplePos] / WirePower;
  SetUnit(Result, csLoudSeconds);
end;

function SynthSnareDrumHit(var Fft: TSynthFFT; const Settings: TSynthDrumSettings; HeldSamples: integer;
  SeedShift: integer): TSynthChannels;
var
  PlayerCount: integer;
  Roll: boolean;

  function PlayerHit(Player: integer): TSynthSignal;
  var
    Pitch: Double;
    Hit: TSynthSignal;
    Rng: TSynthRandom;
    Count: integer;
    Played: TSynthChannels;
  begin
    if PlayerCount > 1 then Pitch := Settings.Pitch * (1 + 0.02 * (2 * Player / (PlayerCount - 1) - 1))
    else Pitch := Settings.Pitch;
    Hit := SnareBlow(Fft, SynthRound(Pitch, 3), Settings.Mallet, Settings.Snares, Settings.Decay, Player, SeedShift);
    if not Roll then Exit(Hit);
    Count := HeldSamples + Length(Hit);
    SynthRandomInit(Rng, SynthShiftedSeed('snare roll:' + IntToStr(Player) + ':' + IntToStr(HeldSamples), SeedShift));
    // A snare's blow is over in a tenth of a second, its roll is not: the roll a little lower.
    Played := Rolled(MonoOf(Hit), Strokes(Count, HeldSamples, Settings.Speed * (1 + 0.07 * Player / Max(PlayerCount, 1)),
      Rng), HeldSamples);
    Result := Played[0];
    for Count := 0 to High(Result) do Result[Count] := 0.6 * Result[Count];
  end;

begin
  Roll := Settings.Stroke = 1;
  if not Roll then HeldSamples := 0;
  PlayerCount := Max(Round(Settings.Players), 1);
  Result := Ensemble(@PlayerHit, PlayerCount, Settings.Apart, 'snare', SeedShift);
end;

// Stereo Channels with their loudest 0.4 s at RMS 1 (the two sides' mean power).
procedure SetLoudestUnit(var Channels: TSynthChannels);
var
  Window, SamplePos, ChannelPos, Count: integer;
  Total: TSynthSignal;
  Loudest, Gain: Double;
begin
  Window := SynthSampleCount(csMetalSeconds);
  Count := Length(Channels[0]);
  SetLength(Total, Count + 1);
  Total[0] := 0;
  for SamplePos := 0 to Count - 1 do
    Total[SamplePos + 1] := Total[SamplePos] + 0.5 * (Sqr(Channels[0][SamplePos]) + Sqr(Channels[1][SamplePos]));
  Loudest := 0;
  for SamplePos := Window to Count do Loudest := Max(Loudest, Total[SamplePos] - Total[SamplePos - Window]);
  Gain := 1 / Sqrt(Loudest / Window + 1e-30);
  for ChannelPos := 0 to 1 do
    for SamplePos := 0 to Count - 1 do Channels[ChannelPos][SamplePos] := Channels[ChannelPos][SamplePos] * Gain;
end;

{ One blow on the metal Kind ringing out, stereo, its loudest 0.4 s at RMS 1: the lowest
  modes as sines, the rest bands of noise up to 14 kHz, each with its own decay. }
function Clanged(var Fft: TSynthFFT; Kind: TSynthMetalKind; Pitch, Mallet, Decay, Bloom: Double;
  SeedShift: integer): TSynthChannels;
var
  Made: TMetal;
  Rng: TSynthRandom;
  Lowest, Dense, Ring, Cutoff, Place, PartialPhase, PerBand, BandLow, BandHigh, Center, Rms: Double;
  LeftGain, RightGain, Value: Double;
  Run: TSynthSineRun;
  SampleCount, ModePos, Size, SamplePos, BandLength, Transform, FirstBin, LastBin, BandPos, ChannelPos, BinPos: integer;
  ModeHz, Shape, Re, Im, Band, Draws, Edges: TSynthSignal;

  { A partial's level over Count samples: the blow's share of it, its decay (Dying's), the bloom
    ((1 - exp(-t / grow))^2 of the late level), and the rise. One pass, no further arrays. }
  function PartialShape(Hz: Double; Count: integer): TSynthSignal;
  var
    Level, Late, DieRate, DieStep, Dies, WaitRate, WaitStep, Waits, FadeStep: Double;
    Pos, FadeCount, FadeFirst, RiseCount: integer;
  begin
    Level := Power(Lowest / Hz, Made.Tilt) / Sqrt(1 + Sqr(Hz / Cutoff));
    Late := 0;
    WaitRate := 0;
    if Made.BloomGrows > 0 then
    begin
      Late := Bloom * Made.BloomMore * Power(Min(Hz / Dense, 4.0), 1.5) * Power(Lowest / Hz, Made.Tilt);
      WaitRate := 1 / (Made.BloomGrows * (0.4 + Min(Hz / Dense, 3.0)) / 2 * csSynthRate);
    end;
    DieRate := Ln(1000.0) / (Ring * Power(1000.0 / Hz, Made.Faster) * csSynthRate);
    DieStep := Exp(-DieRate);
    WaitStep := Exp(-WaitRate);
    Dies := 1;
    Waits := 1;
    Result := nil;
    SetLength(Result, Max(Count, 0));
    for Pos := 0 to Count - 1 do
    begin
      if Pos mod csAnchor = 0 then
      begin
        Dies := Exp(-DieRate * Pos);
        Waits := Exp(-WaitRate * Pos);
      end;
      Result[Pos] := (Level + Late * Sqr(1 - Waits)) * Dies;
      Dies := Dies * DieStep;
      Waits := Waits * WaitStep;
    end;
    // Dying's fade over the last tenth, as SynthLinearFadeOut.
    FadeCount := Min(Max(Count div 10, 1), Count);
    if FadeCount >= 2 then
    begin
      FadeFirst := Count - FadeCount;
      FadeStep := -1.0 / (FadeCount - 1);
      for Pos := 0 to FadeCount - 2 do Result[FadeFirst + Pos] := Result[FadeFirst + Pos] * (Pos * FadeStep + 1.0);
      Result[Count - 1] := 0;
    end;
    RiseCount := Min(SynthSampleCount(csMetalRise), Count);
    for Pos := 0 to RiseCount - 1 do
      Result[Pos] := Result[Pos] * (0.5 - 0.5 * Cos(csSynthPi * Pos / Max(SynthSampleCount(csMetalRise), 1)));
  end;

begin
  Made := Metal(Kind);
  SynthRandomInit(Rng, SynthShiftedSeed('metal:' + Made.Name, SeedShift));
  Lowest := Made.Lowest * Pitch;
  Dense := Made.Dense * Pitch;
  Ring := Made.Seconds * Decay;
  SampleCount := SynthSampleCount(Min(1.1 * Ring * Power(1000.0 / Lowest, Made.Faster), 10.0));
  Cutoff := 20 * Power(Lowest, 0.6) * Power(20.0, EnsureRange(Mallet, 0.0, 1.0));
  Result := nil;
  SetLength(Result, 2);
  for ChannelPos := 0 to 1 do
  begin
    Result[ChannelPos] := nil;
    SetLength(Result[ChannelPos], SampleCount);
  end;
  // The single modes: spaced as a plate's (ever closer in pitch), each a little to one side.
  Draws := SynthRandomUniforms(Rng, Made.Single, 0.15, 0.85);
  SetLength(ModeHz, Made.Single);
  for ModePos := 0 to Made.Single - 1 do
    ModeHz[ModePos] := Lowest * Power(Dense / Lowest, Power((ModePos + Draws[ModePos]) / Made.Single, 0.8));
  ModeHz[0] := Lowest;
  for ModePos := 0 to Made.Single - 1 do
  begin
    Size := Min(SampleCount, SynthSampleCount(1.1 * Ring * Power(1000.0 / ModeHz[ModePos], Made.Faster)));
    PartialPhase := SynthRandomUniform(Rng);
    Shape := PartialShape(ModeHz[ModePos], Size);
    Place := SynthRandomUniform(Rng, 0.25, 0.75) * csSynthPi / 2;
    LeftGain := Sqrt(2) * Cos(Place);
    RightGain := Sqrt(2) * Sin(Place);
    SynthSineStart(Run, ModeHz[ModePos] / csSynthRate, PartialPhase);
    for SamplePos := 0 to Size - 1 do
    begin
      Value := SynthSineNext(Run) * Shape[SamplePos];
      Result[0][SamplePos] := Result[0][SamplePos] + Value * LeftGain;
      Result[1][SamplePos] := Result[1][SamplePos] + Value * RightGain;
    end;
  end;
  // The dense part: bands of noise (random spectra between the band's edges), each side its own.
  SetLength(Edges, csBands + 1);
  for BandPos := 0 to csBands do Edges[BandPos] := Dense * Power(14000.0 / Dense, BandPos / csBands);
  // A plate's modes lie closer the higher they are: a band holds more of them than the same span below.
  PerBand := 2.5 * Sqrt(Made.Single / Ln(Dense / Lowest) * Ln(Edges[1] / Edges[0]));
  for BandPos := 0 to csBands - 1 do
  begin
    BandLow := Edges[BandPos];
    BandHigh := Edges[BandPos + 1];
    Center := Sqrt(BandLow * BandHigh);
    BandLength := Min(SampleCount, SynthSampleCount(1.1 * Ring * Power(1000.0 / Center, Made.Faster)));
    Transform := 1;
    while Transform < BandLength do Transform := Transform * 2;
    FirstBin := Trunc(BandLow * Transform / csSynthRate);
    LastBin := Max(Trunc(BandHigh * Transform / csSynthRate), FirstBin + 1);
    Shape := PartialShape(Center, BandLength);
    for ChannelPos := 0 to 1 do
    begin
      Re := nil;
      Im := nil;
      SetLength(Re, Transform div 2 + 1);
      SetLength(Im, Transform div 2 + 1);
      Band := SynthRandomNormals(Rng, LastBin - FirstBin);
      for BinPos := FirstBin to LastBin - 1 do Re[BinPos] := Band[BinPos - FirstBin];
      Band := SynthRandomNormals(Rng, LastBin - FirstBin);
      for BinPos := FirstBin to LastBin - 1 do Im[BinPos] := Band[BinPos - FirstBin];
      Band := SynthInverseRealFFT(Fft, Re, Im, Transform);
      Rms := 0;
      for SamplePos := 0 to BandLength - 1 do Rms := Rms + Sqr(Band[SamplePos]);
      Rms := PerBand / Sqrt(2 * Rms / Max(BandLength, 1) + 1e-30);
      for SamplePos := 0 to BandLength - 1 do
        Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] + Band[SamplePos] * Rms * Shape[SamplePos];
    end;
  end;
  SetLoudestUnit(Result);
end;

function SynthMetalHit(var Fft: TSynthFFT; Kind: TSynthMetalKind; const Settings: TSynthDrumSettings;
  HeldSamples: integer; SeedShift: integer): TSynthChannels;
var
  Hit, Soft, Gentle, Hard: TSynthChannels;
  Rng: TSynthRandom;
  Rise: TSynthSignal;
  Bloom: Double;
  Count, ChannelPos, SamplePos: integer;
begin
  if Kind = smkTamTam then Bloom := Settings.Bloom else Bloom := 0.0;
  Hit := Clanged(Fft, Kind, Settings.Pitch, Settings.Mallet, Settings.Decay, Bloom, SeedShift);
  if Settings.Stroke <> 1 then Exit(Hit);
  // A roll with soft mallets that grows until the held steps end: the soft blows' ring first, the harder ones' on top.
  Count := HeldSamples + Length(Hit[0]);
  SynthRandomInit(Rng, SynthShiftedSeed('swell:' + Metal(Kind).Name + ':' + IntToStr(HeldSamples), SeedShift));
  Soft := Clanged(Fft, Kind, Settings.Pitch, Max(Settings.Mallet - 0.35, 0.0), Settings.Decay, Bloom, SeedShift);
  Gentle := Rolled(Soft, Strokes(Count, HeldSamples, Settings.Speed, Rng, 0.5), 0);
  Hard := Rolled(Hit, Strokes(Count, HeldSamples, Settings.Speed, Rng, 3.0), 0);
  Rise := SynthRaisedCosine(Count, SynthSampleCount(csSwellRise));
  Result := nil;
  SetLength(Result, 2);
  for ChannelPos := 0 to 1 do
  begin
    Result[ChannelPos] := nil;
    SetLength(Result[ChannelPos], Count);
    for SamplePos := 0 to Count - 1 do
      Result[ChannelPos][SamplePos] := (0.6 * Gentle[ChannelPos][SamplePos] + 0.8 * Hard[ChannelPos][SamplePos]) *
        Rise[SamplePos];
  end;
  SetLoudestUnit(Result);
end;

end.
