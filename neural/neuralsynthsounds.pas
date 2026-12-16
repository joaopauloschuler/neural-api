(*
neuralsynthsounds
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

// Synth's 41 named sound effects (the original's sfx.py built-in sounds): the
// table of sounds as data (name, description, use, default duration and its
// range; pitch and intensity ranges), a lookup by name that refuses an unknown
// name with the close ones, and the render of a sound from its duration, pitch,
// intensity and seed to the finished mono signal (sfx._finish). Double
// throughout; random numbers come from TSynthRandom seeded with the sound's name
// and the seed, so the samples differ from the original's where it draws them.
// No global state: sounds may be rendered on several threads at once, each with
// its own TSynthFFT.
// The table (csSounds) is typed in from tests/fixtures/synth/sounds.json; TestTableMatchesFixture guards it.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthsounds;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}
{$modeswitch nestedprocvars}
{$Q-}{$R-}{$J-}
// Literals that Single holds exactly count as Double; others (0.07) stay Extended, so a value
// that becomes a sample count is computed through Double parameters or Double(...) literals.
{$MINFPCONSTPREC 64}

interface

uses
  SysUtils, Math, neuralsynthdsp, neuralsynthblocks;

const
  // Semitones (sfx.PITCH_RANGE) and intensity (config.SfxParams), defaults of sfx.synthesize.
  csSynthSoundPitchDefault = 0.0;
  csSynthSoundPitchLow = -24.0;
  csSynthSoundPitchHigh = 24.0;
  csSynthSoundIntensityDefault = 0.5;
  csSynthSoundIntensityLow = 0.0;
  csSynthSoundIntensityHigh = 1.0;
  // The seed of a sound (ours: the original seeds with the name alone), as a score's seed.
  csSynthSoundSeedDefault = 1;
  csSynthSoundSeedHigh = 2147483647;
  // The shortest sound in samples (sfx._builtin).
  csSynthSoundMinSamples = 64;

type
  // A sound name, setting or seed the sounds refuse; the message is a sentence for the user.
  // Coded by Claude (AI).
  ESynthSoundRefused = class(Exception);

  { What a sound's generator gets (the original's Synth): its length, the frequency
    factor of the pitch, the intensity (0 to 1) and the generator seeded for this sound. }
  // Coded by Claude (AI).
  TSynthSoundInput = record
    SampleCount: integer;
    Ratio, Intensity: Double;
    Rng: TSynthRandom;
  end;

  // A sound's generator: the raw mono signal of Input.SampleCount samples, before _finish.
  // Coded by Claude (AI).
  TSynthSoundMaker = function(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;

  { A named sound effect (the original's BuiltinSound): its generator, default duration
    and allowed range in seconds, what it sounds like and when to use it. }
  // Coded by Claude (AI).
  TSynthSound = record
    Name: string;
    Duration, DurationLow, DurationHigh: Double;
    Make: TSynthSoundMaker;
    Description, Use: string;
  end;

  { A setting of a sound (duration, pitch, intensity): default, allowed range, its unit
    ('s', 'semitones' or '') and what it does (the original's SfxParams words). }
  // Coded by Claude (AI).
  TSynthSoundSetting = record
    Name, UnitName, Words: string;
    Default, Low, High: Double;
  end;
  TSynthSoundSettings = array[0..2] of TSynthSoundSetting;

// The sounds in the original's listing order.
function SynthSoundCount: integer;
function SynthSoundAt(SoundPos: integer): TSynthSound;
// The position of the sound Name (exact, case-sensitive), -1 when none.
function SynthSoundIndex(const Name: string): integer;
function SynthSoundNames: TStringArray;
// "unknown sound 'x'; did you mean 'y' or 'z'? (sounds: ...)" (sfx.unknown_sound_message).
function SynthUnknownSoundMessage(const Name: string): string;
// The sound Name; an unknown name raises ESynthSoundRefused with SynthUnknownSoundMessage.
function SynthSoundNamed(const Name: string): TSynthSound;
// Duration (the sound's own), pitch and intensity, in that order.
function SynthSoundSettings(const Sound: TSynthSound): TSynthSoundSettings;
// The sentence refusing the first setting out of its range (NaN included), '' when all fit.
function SynthSoundRefusal(const Sound: TSynthSound; Duration, Pitch, Intensity: Double; Seed: Int64): string;
{ The sound Name finished as the original finishes it (mono, one channel; float32 values):
  refusals raise ESynthSoundRefused. Fft keeps the plans of the sound's length until released. }
function SynthRenderSound(var Fft: TSynthFFT; const Name: string; Duration, Pitch, Intensity: Double;
  Seed: Int64 = csSynthSoundSeedDefault): TSynthChannels;

implementation

uses
  neuralsynththeory;

type
  // A bell note of _notes: start (s, times the caller's scale), frequency (Hz) and amplitude.
  // Coded by Claude (AI).
  TBellNote = record
    StartSeconds, Hz, Amp: Double;
  end;

  // A formant of _breath: centre (Hz), width (octaves) and amplitude.
  // Coded by Claude (AI).
  TBreathFormant = record
    Hz, Width, Amp: Double;
  end;

const
  csRate: Double = csSynthRate;
  csNormalizeFloor: Double = 1e-9;
  csFinishFadeIn: Double = 0.002;
  csFinishFadeOut: Double = 0.01;
  csRiserFadeOut: Double = 0.04;
  csChimePartials: array[0..4] of TSynthPartial = (
    (Ratio: 1.0; Amp: 1.0; DecayShare: 1.0), (Ratio: 2.0; Amp: 0.45; DecayShare: 0.6),
    (Ratio: 3.01; Amp: 0.2; DecayShare: 0.4), (Ratio: 4.17; Amp: 0.1; DecayShare: 0.26),
    (Ratio: 5.43; Amp: 0.05; DecayShare: 0.17));
  csSoftBellPartials: array[0..2] of TSynthPartial = (
    (Ratio: 1.0; Amp: 1.0; DecayShare: 1.0), (Ratio: 2.0; Amp: 0.3; DecayShare: 0.5),
    (Ratio: 3.0; Amp: 0.08; DecayShare: 0.3));
  csBicycleBellPartials: array[0..3] of TSynthPartial = (
    (Ratio: 1.0; Amp: 1.0; DecayShare: 1.0), (Ratio: 2.76; Amp: 0.5; DecayShare: 0.55),
    (Ratio: 5.4; Amp: 0.25; DecayShare: 0.3), (Ratio: 8.93; Amp: 0.1; DecayShare: 0.18));
  csSlamPartials: array[0..3] of TSynthPartial = (
    (Ratio: 1.0; Amp: 1.0; DecayShare: 1.0), (Ratio: 2.32; Amp: 0.6; DecayShare: 0.7),
    (Ratio: 4.16; Amp: 0.4; DecayShare: 0.5), (Ratio: 6.39; Amp: 0.25; DecayShare: 0.35));
  // The crystal drone's partials: Hz, amplitude, swell cycles over the sound (C6 G6 C7 E7 G7).
  csDronePartials: array[0..4, 0..2] of Double = (
    (1046.5, 1.0, 1.0), (1567.98, 0.7, 1.5), (2093.0, 0.55, 2.0), (2637.02, 0.35, 2.5), (3135.96, 0.25, 3.0));
  // The alarm's two tones (Hz), each sounding csSirenHalf seconds, with csSirenEdge s edges.
  csSirenTones: array[0..1] of Double = (960.0, 780.0);
  csSirenHalf: Double = 0.45;
  csSirenEdge: Double = 0.015;

// ----- signal helpers -----------------------------------------------------------------------------

function Zeros(Count: integer): TSynthSignal;
begin
  Result := nil;
  SetLength(Result, Count);
end;

function SoundSeconds(const Input: TSynthSoundInput): Double;
begin
  Result := Input.SampleCount / csRate;
end;

// The sound's length over the length it was designed at (Double division, as the original).
function DurationScale(const Input: TSynthSoundInput; DesignedSeconds: Double): Double;
begin
  Result := SoundSeconds(Input) / DesignedSeconds;
end;

// int(Seconds * Scale * RATE) in Double, as the original's offsets of a scaled start.
function OffsetSamples(Seconds, Scale: Double): integer;
var
  Scaled: Double;
begin
  Scaled := Seconds * Scale;
  Result := SynthSampleCount(Scaled);
end;

// arange(Count) / RATE: the time of each sample (s).
function SampleTimes(Count: integer): TSynthSignal;
var
  SamplePos: integer;
begin
  Result := Zeros(Count);
  for SamplePos := 0 to Count - 1 do Result[SamplePos] := SamplePos / csRate;
end;

// arange(Count) / max(Count - 1, 1): the place of each sample in the sound, 0 to 1.
function SamplePlaces(Count: integer): TSynthSignal;
var
  SamplePos: integer;
  Last: Double;
begin
  Result := Zeros(Count);
  Last := Max(Count - 1, 1);
  for SamplePos := 0 to Count - 1 do Result[SamplePos] := SamplePos / Last;
end;

// _bump: a hump over U in [0, 1], 0 at both ends and 1 at Peak (sine-squared sides).
function BumpAt(U, Peak: Double): Double;
begin
  if U <= Peak then
    Result := Sqr(Sin(0.5 * csSynthPi * EnsureRange(U / Peak, 0.0, 1.0)))
  else
    Result := Sqr(Cos(0.5 * csSynthPi * EnsureRange((U - Peak) / (1 - Peak), 0.0, 1.0)));
end;

// Into[Offset + i] += Gain * X[i] * Y[i] (Y nil: Gain * X[i]).
procedure AddProduct(var Into: TSynthSignal; Offset: integer; Gain: Double; const X: TSynthSignal;
  const Y: TSynthSignal = nil);
var
  SamplePos: integer;
begin
  if Y = nil then
    for SamplePos := 0 to High(X) do
      Into[Offset + SamplePos] := Into[Offset + SamplePos] + Gain * X[SamplePos]
  else
    for SamplePos := 0 to High(X) do
      Into[Offset + SamplePos] := Into[Offset + SamplePos] + Gain * X[SamplePos] * Y[SamplePos];
end;

// X[i] *= Envelope[i], in place.
procedure MultiplyBy(var X: TSynthSignal; const Envelope: TSynthSignal);
var
  SamplePos: integer;
begin
  for SamplePos := 0 to High(X) do X[SamplePos] := X[SamplePos] * Envelope[SamplePos];
end;

// sin(Phase).
function Sines(const Phase: TSynthSignal): TSynthSignal;
var
  SamplePos: integer;
begin
  Result := Zeros(Length(Phase));
  for SamplePos := 0 to High(Phase) do Result[SamplePos] := Sin(Phase[SamplePos]);
end;

// sin of a tone at Hz (one per sample) times SynthStrikeEnvelope(Attack, Tau): a struck tone.
function StruckSine(const Hz: TSynthSignal; Attack, Tau: Double): TSynthSignal;
begin
  Result := Sines(SynthTonePhase(Hz));
  MultiplyBy(Result, SynthStrikeEnvelope(Length(Hz), Attack, Tau));
end;

// StruckSine of a steady Hz over Count samples.
function StruckSine(Hz: Double; Count: integer; Attack, Tau: Double): TSynthSignal;
begin
  Result := Sines(SynthTonePhase(Hz, Count));
  MultiplyBy(Result, SynthStrikeEnvelope(Count, Attack, Tau));
end;

// _normalized: X / max(peak, 1e-9), a new array.
function Normalized(const X: TSynthSignal): TSynthSignal;
begin
  Result := Copy(X);
  SynthScaleToPeak(Result, csNormalizeFloor);
end;

// Count normals through Gain (sfx._filtered of rng.standard_normal(Count)).
function FilteredNoise(var Fft: TSynthFFT; var Rng: TSynthRandom; Count: integer; Gain: TSynthGain): TSynthSignal;
begin
  Result := SynthFiltered(Fft, SynthRandomNormals(Rng, Count), Gain);
end;

// FilteredNoise scaled to peak 1.
function NormalizedNoise(var Fft: TSynthFFT; var Rng: TSynthRandom; Count: integer; Gain: TSynthGain): TSynthSignal;
begin
  Result := FilteredNoise(Fft, Rng, Count, Gain);
  SynthScaleToPeak(Result, csNormalizeFloor);
end;

{ _harmonic_tone: partials h = 1..Harmonics of Phase at Brightness^(h-1) / h^Tilt; Brightness
  holds one value (constant) or one per sample. }
function HarmonicTone(const Phase, Brightness: TSynthSignal; Harmonics: integer; Tilt: Double): TSynthSignal;
var
  HarmonicNumber, SamplePos: integer;
  TiltDivisor, Amplitude: Double;
begin
  Result := Zeros(Length(Phase));
  for HarmonicNumber := 1 to Harmonics do
  begin
    TiltDivisor := Power(HarmonicNumber, Tilt);
    Amplitude := IntPower(Brightness[0], HarmonicNumber - 1) / TiltDivisor;
    for SamplePos := 0 to High(Phase) do
    begin
      if Length(Brightness) > 1 then
        Amplitude := IntPower(Brightness[SamplePos], HarmonicNumber - 1) / TiltDivisor;
      Result[SamplePos] := Result[SamplePos] + Amplitude * Sin(HarmonicNumber * Phase[SamplePos]);
    end;
  end;
end;

function HarmonicTone(const Phase: TSynthSignal; Brightness: Double; Harmonics: integer; Tilt: Double): TSynthSignal;
var
  Constant: TSynthSignal;
begin
  Constant := Zeros(1);
  Constant[0] := Brightness;
  Result := HarmonicTone(Phase, Constant, Harmonics, Tilt);
end;

{ _bell: a struck bell of Count samples, Partials of Hz (ratio, amplitude, decay share of
  Tau), the upper ones louder with Intensity. }
function StruckBell(Count: integer; Hz, Intensity, Tau: Double; const Partials: array of TSynthPartial): TSynthSignal;
var
  PartialPos, SamplePos: integer;
  Bright: Double;
  Phase, Envelope: TSynthSignal;
begin
  Result := Zeros(Count);
  for PartialPos := 0 to High(Partials) do
  begin
    if PartialPos = 0 then Bright := 1.0 else Bright := 0.5 + Intensity;
    Phase := SynthTonePhase(Hz * Partials[PartialPos].Ratio, Count);
    Envelope := SynthStrikeEnvelope(Count, 0.002, Tau * Partials[PartialPos].DecayShare);
    for SamplePos := 0 to Count - 1 do
      Result[SamplePos] := Result[SamplePos] + Partials[PartialPos].Amp * Bright * Sin(Phase[SamplePos]) *
        Envelope[SamplePos];
  end;
end;

{ _notes: bell Notes (start times Scale, Hz times the pitch ratio, amplitude) each
  decaying with Tau, summed over the sound. }
function PlayNotes(const Input: TSynthSoundInput; const Notes: array of TBellNote; Scale, Tau: Double;
  const Partials: array of TSynthPartial): TSynthSignal;
var
  NotePos, StartPos: integer;
begin
  Result := Zeros(Input.SampleCount);
  for NotePos := 0 to High(Notes) do
  begin
    StartPos := OffsetSamples(Notes[NotePos].StartSeconds, Scale);
    if StartPos >= Input.SampleCount then Continue;
    AddProduct(Result, StartPos, Notes[NotePos].Amp, StruckBell(Input.SampleCount - StartPos,
      Notes[NotePos].Hz * Input.Ratio, Input.Intensity, Tau, Partials));
  end;
end;

// _drum: a tom hit, a sine dropping from HighHz to LowHz, decaying with Tau seconds.
function TomHit(Count: integer; HighHz, LowHz, Tau: Double): TSynthSignal;
var
  Hz, Times: TSynthSignal;
  SamplePos: integer;
begin
  Times := SampleTimes(Count);
  Hz := Zeros(Count);
  for SamplePos := 0 to Count - 1 do Hz[SamplePos] := LowHz + (HighHz - LowHz) * Exp(-Times[SamplePos] / 0.04);
  Result := StruckSine(Hz, 0.001, Tau);
end;

{ _breath: one draw of noise through Formants whose centres move by the factor Glide over
  the sound, each band scaled to peak 1 and summed with its amplitude. }
function Breath(var Fft: TSynthFFT; var Input: TSynthSoundInput; const Formants: array of TBreathFormant;
  Glide: Double): TSynthSignal;
var
  Noise: TSynthSignal;
  FormantPos: integer;
  FormantHz: Double;

  function Center(U: Double): Double;
  begin
    Result := FormantHz * Input.Ratio * Power(Glide, U);
  end;

begin
  Noise := SynthRandomNormals(Input.Rng, Input.SampleCount);
  Result := Zeros(Input.SampleCount);
  for FormantPos := 0 to High(Formants) do
  begin
    FormantHz := Formants[FormantPos].Hz;
    AddProduct(Result, 0, Formants[FormantPos].Amp,
      Normalized(SynthBandSweep(Fft, Noise, @Center, Formants[FormantPos].Width)));
  end;
end;

{ numpy's floor_divide and remainder of X >= 0 by Y > 0, exact in Double: each step takes off
  Y * 2^k with Y * 2^k <= Rest < Y * 2^(k+1), a subtraction Double does exactly (Sterbenz). }
function ExactRemainder(X, Y: Double; out Quotient: Int64): Double;
var
  Step: Double;
  StepCount: Int64;
begin
  Result := X;
  Quotient := 0;
  while Result >= Y do
  begin
    Step := Y;
    StepCount := 1;
    while Step * 2 <= Result do
    begin
      Step := Step * 2;
      StepCount := StepCount * 2;
    end;
    Result := Result - Step;
    Quotient := Quotient + StepCount;
  end;
end;

{ sfx.siren: two tones alternating every csSirenHalf s, a buzzy tone (7 harmonics) with
  soft edges, low-passed at 4.5 kHz (times Ratio). }
function Siren(var Fft: TSynthFFT; Count: integer; Ratio, Brightness: Double): TSynthSignal;
var
  SamplePos: integer;
  Times, Hz, Tone: TSynthSignal;
  Halves: Int64;
  Remainder, Into, EdgeShare: Double;

  function Lowpass(Frequency: Double): Double;
  begin
    Result := SynthLowpassGain(Frequency, 4500 * Ratio, 2);
  end;

begin
  Times := SampleTimes(Count);
  Hz := Zeros(Count);
  EdgeShare := csSirenEdge / csSirenHalf;
  Result := Zeros(Count);
  for SamplePos := 0 to Count - 1 do
  begin
    // Python's t // half and t % half, exact in Double on every target.
    Remainder := ExactRemainder(Times[SamplePos], csSirenHalf, Halves);
    Hz[SamplePos] := csSirenTones[Halves mod 2] * Ratio;
    Into := Remainder / csSirenHalf;
    Result[SamplePos] := 0.25 + 0.75 * (EnsureRange(Into / EdgeShare, 0.0, 1.0) * EnsureRange((1.0 - Into) / EdgeShare, 0.0, 1.0));
  end;
  Tone := HarmonicTone(SynthTonePhase(Hz), 0.45 + 0.3 * Brightness, 7, 1.2);
  MultiplyBy(Tone, Result);
  Result := SynthFiltered(Fft, Tone, @Lowpass);
end;

// ----- the sounds ---------------------------------------------------------------------------------

function Whoosh(var Fft: TSynthFFT; var Input: TSynthSoundInput; Rising: boolean): TSynthSignal;
var
  LowHz, HighHz, StartHz, EndHz, Curve, Peak: Double;
  Places: TSynthSignal;
  SamplePos: integer;

  function Center(U: Double): Double;
  begin
    Result := StartHz * Power(EndHz / StartHz, Power(U, Curve));
  end;

  function Lowpass(Hz: Double): Double;
  begin
    Result := SynthLowpassGain(Hz, 7000 * Input.Ratio, 2);
  end;

begin
  LowHz := 380 * Input.Ratio;
  HighHz := (1700 + 2000 * Input.Intensity) * Input.Ratio;
  if Rising then
  begin
    StartHz := LowHz; EndHz := HighHz; Curve := 0.8; Peak := 0.55;
  end
  else
  begin
    StartHz := HighHz; EndHz := LowHz; Curve := 0.6; Peak := 0.3;
  end;
  Result := SynthBandSweep(Fft, SynthRandomNormals(Input.Rng, Input.SampleCount), @Center, 0.55);
  Result := SynthFiltered(Fft, Result, @Lowpass);
  Places := SamplePlaces(Input.SampleCount);
  for SamplePos := 0 to High(Result) do Result[SamplePos] := Result[SamplePos] * BumpAt(Places[SamplePos], Peak);
end;

function MakeWhoosh(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
begin
  Result := Whoosh(Fft, Input, True);
end;

function MakeSwoosh(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
begin
  Result := Whoosh(Fft, Input, False);
end;

function MakePop(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Times, Hz, Phase, Envelope: TSynthSignal;
  SamplePos: integer;
  BaseHz: Double;
begin
  Times := SampleTimes(Input.SampleCount);
  BaseHz := 480 * Input.Ratio;
  Hz := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Hz) do Hz[SamplePos] := BaseHz * (1 + 0.85 * (1 - Exp(-Times[SamplePos] / 0.012)));
  Phase := SynthTonePhase(Hz);
  Envelope := SynthStrikeEnvelope(Input.SampleCount, 0.0012, 0.03 * SoundSeconds(Input) / 0.12);
  Result := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Result) do
    Result[SamplePos] := (Sin(Phase[SamplePos]) + (0.15 + 0.25 * Input.Intensity) * Sin(2 * Phase[SamplePos])) *
      Envelope[SamplePos];
end;

function MakeClick(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  CenterHz, NoisePeak: Double;
  Noise, Tone: TSynthSignal;
  SamplePos: integer;

  function Band(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, CenterHz, 0.45);
  end;

begin
  CenterHz := 3200 * Input.Ratio * Power(2, Input.Intensity - 0.5);
  Noise := FilteredNoise(Fft, Input.Rng, Input.SampleCount, @Band);
  MultiplyBy(Noise, SynthStrikeEnvelope(Input.SampleCount, 0.0003, 0.0028 * SoundSeconds(Input) / 0.03));
  Tone := Sines(SynthTonePhase(2100 * Input.Ratio, Input.SampleCount));
  NoisePeak := Max(SynthPeak(Noise), csNormalizeFloor);
  Result := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Result) do Result[SamplePos] := Noise[SamplePos] / NoisePeak;
  AddProduct(Result, 0, 0.5, Tone, SynthStrikeEnvelope(Input.SampleCount, 0.0004, 0.006 * SoundSeconds(Input) / 0.03));
end;

function MakeTick(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  BaseHz, Scale, KnockPeak: Double;
  Partials: array[0..2, 0..2] of Double;
  Knock: TSynthSignal;
  PartialPos: integer;

  function Band(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 2500 * Input.Ratio, 0.6);
  end;

begin
  BaseHz := 1500 * Input.Ratio;
  Scale := DurationScale(Input, 0.09);
  // (frequency ratio, amplitude, decay seconds before the scale)
  Partials[0, 0] := 1.0; Partials[0, 1] := 1.0; Partials[0, 2] := 0.016;
  Partials[1, 0] := 2.32; Partials[1, 1] := 0.3 + 0.2 * Input.Intensity; Partials[1, 2] := 0.009;
  Partials[2, 0] := 4.1; Partials[2, 1] := 0.08 + 0.12 * Input.Intensity; Partials[2, 2] := 0.005;
  Result := Zeros(Input.SampleCount);
  for PartialPos := 0 to 2 do
    AddProduct(Result, 0, Partials[PartialPos, 1], Sines(SynthTonePhase(BaseHz * Partials[PartialPos, 0],
      Input.SampleCount)), SynthStrikeEnvelope(Input.SampleCount, 0.0005, Partials[PartialPos, 2] * Scale));
  Knock := FilteredNoise(Fft, Input.Rng, Input.SampleCount, @Band);
  MultiplyBy(Knock, SynthStrikeEnvelope(Input.SampleCount, 0.0002, 0.0015));
  KnockPeak := Max(SynthPeak(Knock), csNormalizeFloor);
  AddProduct(Result, 0, 0.3 / KnockPeak, Knock);
end;

// _keystroke: one key of Count samples, its band and level drawn.
function Keystroke(var Fft: TSynthFFT; var Input: TSynthSoundInput; Count: integer): TSynthSignal;
var
  CenterHz, Level: Double;
  Noise, Thock, Fades: TSynthSignal;
  SamplePos: integer;

  function Band(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, CenterHz, 0.6);
  end;

begin
  CenterHz := 2600 * Input.Ratio * SynthRandomUniform(Input.Rng, 0.85, 1.15) * Power(2, Input.Intensity - 0.5);
  Noise := FilteredNoise(Fft, Input.Rng, Count, @Band);
  MultiplyBy(Noise, SynthStrikeEnvelope(Count, 0.0003, 0.004));
  SynthScaleToPeak(Noise, csNormalizeFloor);
  Thock := StruckSine(190 * Input.Ratio, Count, 0.0008, 0.012);
  Fades := SynthFades(Count, 0.0003, 0.015);
  Level := SynthRandomUniform(Input.Rng, 0.55, 1.0);
  Result := Zeros(Count);
  for SamplePos := 0 to Count - 1 do
    Result[SamplePos] := (Noise[SamplePos] + 0.35 * Thock[SamplePos]) * Fades[SamplePos] * Level;
end;

function MakeTyping(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  StrokeCount, StartPos: integer;
  Time: Double;
begin
  Result := Zeros(Input.SampleCount);
  StrokeCount := SynthSampleCount(0.06);
  Time := 0.004;
  repeat
    StartPos := SynthSampleCount(Time);
    if StartPos + StrokeCount > Input.SampleCount then Break;
    AddProduct(Result, StartPos, 1.0, Keystroke(Fft, Input, StrokeCount));
    Time := Time + SynthRandomUniform(Input.Rng, 0.07, 0.16);
  until False;
end;

function MakeRiser(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  LowHz, HighHz: Double;
  Places, Noise, GlideHz, Glide: TSynthSignal;
  SamplePos: integer;

  function Center(V: Double): Double;
  begin
    Result := LowHz * Power(HighHz / LowHz, Power(V, 1.5));
  end;

begin
  Places := SamplePlaces(Input.SampleCount);
  LowHz := 250 * Input.Ratio;
  HighHz := (2800 + 3000 * Input.Intensity) * Input.Ratio;
  Noise := SynthBandSweep(Fft, SynthRandomNormals(Input.Rng, Input.SampleCount), @Center, 0.8);
  SynthScaleToPeak(Noise, csNormalizeFloor);
  GlideHz := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(GlideHz) do GlideHz[SamplePos] := 200 * Input.Ratio * Power(4, Power(Places[SamplePos], 1.5));
  Glide := Sines(SynthTonePhase(GlideHz));
  Result := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Result) do
    Result[SamplePos] := (Noise[SamplePos] + 0.3 * Glide[SamplePos]) * Power(Places[SamplePos], 2.2);
end;

function MakeChime(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
begin
  Result := StruckBell(Input.SampleCount, 880 * Input.Ratio, Input.Intensity, 0.36 * SoundSeconds(Input),
    csChimePartials);
end;

function MakeSuccess(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
const
  csNotes: array[0..1] of TBellNote = ((StartSeconds: 0.0; Hz: 659.26; Amp: 0.8),
    (StartSeconds: 0.11; Hz: 987.77; Amp: 1.0));
begin
  Result := PlayNotes(Input, csNotes, 1.0, 0.3 * SoundSeconds(Input), csSoftBellPartials);
end;

function MakeError(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
const
  csNotes: array[0..1] of TBellNote = ((StartSeconds: 0.0; Hz: 392.0; Amp: 1.0),
    (StartSeconds: 0.16; Hz: 311.13; Amp: 1.0));
var
  SoftSquare: array[0..2] of TSynthPartial;

  function Lowpass(Hz: Double): Double;
  begin
    Result := SynthLowpassGain(Hz, 2500 * Input.Ratio, 2);
  end;

begin
  SoftSquare[0].Ratio := 1.0; SoftSquare[0].Amp := 1.0; SoftSquare[0].DecayShare := 1.0;
  SoftSquare[1].Ratio := 3.0; SoftSquare[1].Amp := 0.22 + 0.15 * Input.Intensity; SoftSquare[1].DecayShare := 0.7;
  SoftSquare[2].Ratio := 5.0; SoftSquare[2].Amp := 0.08; SoftSquare[2].DecayShare := 0.5;
  Result := SynthFiltered(Fft, PlayNotes(Input, csNotes, 1.0, 0.25 * SoundSeconds(Input), SoftSquare), @Lowpass);
end;

function MakeThud(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  BaseHz: Double;
  Times, Hz, Knock: TSynthSignal;
  SamplePos: integer;

  function Band(Frequency: Double): Double;
  begin
    Result := SynthBandGain(Frequency, 320 * Input.Ratio, 0.9);
  end;

begin
  Times := SampleTimes(Input.SampleCount);
  BaseHz := 55 * Input.Ratio;
  Hz := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Hz) do Hz[SamplePos] := BaseHz * (1 + Exp(-Times[SamplePos] / 0.03));
  Result := StruckSine(Hz, 0.002, 0.12 * SoundSeconds(Input) / 0.45);
  Knock := FilteredNoise(Fft, Input.Rng, Input.SampleCount, @Band);
  MultiplyBy(Knock, SynthStrikeEnvelope(Input.SampleCount, 0.0005, 0.012));
  SynthScaleToPeak(Knock, csNormalizeFloor);
  AddProduct(Result, 0, 0.15 + 0.35 * Input.Intensity, Knock);
end;

function MakeFootstep(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Scale, ScuffStart, ScuffLength: Double;
  Times, Heel, Hz, Thump, Scuff: TSynthSignal;
  SamplePos: integer;

  function HeelBand(Frequency: Double): Double;
  begin
    Result := SynthBandGain(Frequency, 260 * Input.Ratio, 0.7);
  end;

  function ScuffBand(Frequency: Double): Double;
  begin
    Result := SynthBandGain(Frequency, 1800 * Input.Ratio * Power(2, Input.Intensity - 0.5), 0.8);
  end;

begin
  Times := SampleTimes(Input.SampleCount);
  Scale := DurationScale(Input, 0.14);
  Heel := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @HeelBand);
  MultiplyBy(Heel, SynthStrikeEnvelope(Input.SampleCount, 0.0015, 0.018 * Scale));
  Hz := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Hz) do Hz[SamplePos] := 95 * Input.Ratio * (1 + 0.5 * Exp(-Times[SamplePos] / 0.01));
  Thump := StruckSine(Hz, 0.002, 0.03 * Scale);
  Scuff := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @ScuffBand);
  ScuffStart := 0.035 * Scale;
  ScuffLength := 0.07 * Scale;
  for SamplePos := 0 to High(Scuff) do
    Scuff[SamplePos] := Scuff[SamplePos] * BumpAt(EnsureRange((Times[SamplePos] - ScuffStart) / ScuffLength, 0.0, 1.0), 0.3);
  Result := Heel;
  AddProduct(Result, 0, 0.6, Thump);
  AddProduct(Result, 0, 0.12 + 0.2 * Input.Intensity, Scuff);
end;

function MakeStepGrass(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Scale: Double;
  Times, Swish, Heel: TSynthSignal;
  SamplePos: integer;

  function SwishGain(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 2500 * Input.Ratio * Power(2, 0.5 * (Input.Intensity - 0.5)), 0.6) *
      SynthLowpassGain(Hz, 5000 * Input.Ratio, 2);
  end;

  function HeelBand(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 180 * Input.Ratio, 0.6);
  end;

begin
  Times := SampleTimes(Input.SampleCount);
  Scale := DurationScale(Input, 0.16);
  Swish := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @SwishGain);
  for SamplePos := 0 to High(Swish) do
    Swish[SamplePos] := Swish[SamplePos] * BumpAt(EnsureRange(Times[SamplePos] / (0.12 * Scale), 0.0, 1.0), 0.22);
  Heel := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @HeelBand);
  MultiplyBy(Heel, SynthStrikeEnvelope(Input.SampleCount, 0.002, 0.015 * Scale));
  Result := Zeros(Input.SampleCount);
  AddProduct(Result, 0, 0.8, Swish);
  AddProduct(Result, 0, 0.5, Heel);
end;

function MakeStepGravel(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Scale: Double;
  GrainCount, GrainPos, SampleCount: integer;
  Grains, Places, Levels, Signs, Heel: TSynthSignal;
  At: array of integer;

  function CrunchBand(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 2200 * Input.Ratio * Power(2, Input.Intensity - 0.5), 0.8);
  end;

  function HeelBand(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 240 * Input.Ratio, 0.7);
  end;

begin
  SampleCount := Input.SampleCount;
  Scale := DurationScale(Input, 0.18);
  Grains := Zeros(SampleCount);
  // 25 to 40 grains, thickest at the start (a beta(1.2, 3) place over 80 ms, times the scale).
  GrainCount := SynthRandomInteger(Input.Rng, 25, 41);
  Places := Zeros(GrainCount);
  for GrainPos := 0 to GrainCount - 1 do Places[GrainPos] := SynthRandomBeta(Input.Rng, 1.2, 3.0);
  Levels := SynthRandomUniforms(Input.Rng, GrainCount, 0.3, 1.0);
  Signs := Zeros(GrainCount);
  for GrainPos := 0 to GrainCount - 1 do Signs[GrainPos] := SynthRandomChoice(Input.Rng, [-1.0, 1.0]);
  At := nil;
  SetLength(At, GrainCount);
  for GrainPos := 0 to GrainCount - 1 do
    At[GrainPos] := EnsureRange(Trunc(Places[GrainPos] * Double(0.08) * Scale * csRate), 0, SampleCount - 1);
  // numpy's assignment: a place drawn twice keeps the later grain.
  for GrainPos := 0 to GrainCount - 1 do Grains[At[GrainPos]] := Levels[GrainPos] * Signs[GrainPos];
  Result := Normalized(SynthFiltered(Fft, Grains, @CrunchBand));
  Heel := NormalizedNoise(Fft, Input.Rng, SampleCount, @HeelBand);
  AddProduct(Result, 0, 0.5, Heel, SynthStrikeEnvelope(SampleCount, 0.0015, 0.018 * Scale));
end;

function MakeStepWood(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Scale: Double;
  Times, Hz, Ring, LowRing, HighRing, Tap: TSynthSignal;
  SamplePos: integer;

  function TapBand(Frequency: Double): Double;
  begin
    Result := SynthBandGain(Frequency, 1200 * Input.Ratio * Power(2, Input.Intensity - 0.5), 0.6);
  end;

begin
  Times := SampleTimes(Input.SampleCount);
  Scale := DurationScale(Input, 0.16);
  Hz := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Hz) do Hz[SamplePos] := 150 * Input.Ratio * (1 + 0.3 * Exp(-Times[SamplePos] / 0.008));
  Result := StruckSine(Hz, 0.0015, 0.035 * Scale);
  LowRing := Sines(SynthTonePhase(340 * Input.Ratio, Input.SampleCount));
  HighRing := Sines(SynthTonePhase(720 * Input.Ratio, Input.SampleCount));
  Ring := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Ring) do Ring[SamplePos] := 0.55 * LowRing[SamplePos] + 0.25 * HighRing[SamplePos];
  AddProduct(Result, 0, 1.0, Ring, SynthStrikeEnvelope(Input.SampleCount, 0.001, 0.045 * Scale));
  Tap := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @TapBand);
  MultiplyBy(Tap, SynthStrikeEnvelope(Input.SampleCount, 0.0005, 0.006));
  AddProduct(Result, 0, 0.25 + 0.3 * Input.Intensity, Tap);
end;

function MakeStepStone(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Scale: Double;

  function ClickBand(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 2800 * Input.Ratio * Power(2, Input.Intensity - 0.5), 0.5);
  end;

begin
  Scale := DurationScale(Input, 0.12);
  Result := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @ClickBand);
  MultiplyBy(Result, SynthStrikeEnvelope(Input.SampleCount, 0.0003, 0.005 * Scale));
  AddProduct(Result, 0, 0.6, Sines(SynthTonePhase(260 * Input.Ratio, Input.SampleCount)),
    SynthStrikeEnvelope(Input.SampleCount, 0.0008, 0.015 * Scale));
end;

function MakeBoing(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Scale, Wobble: Double;
  Times, Hz, Phase, Envelope: TSynthSignal;
  SamplePos: integer;
begin
  Times := SampleTimes(Input.SampleCount);
  Scale := DurationScale(Input, 0.5);
  Hz := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Hz) do
  begin
    Wobble := 1 + 0.07 * Exp(-Times[SamplePos] / (0.18 * Scale)) * Sin(2 * csSynthPi * 12 * Times[SamplePos]);
    Hz[SamplePos] := 140 * Input.Ratio * (1 + 0.85 * (1 - Exp(-Times[SamplePos] / (0.06 * Scale)))) * Wobble;
  end;
  Phase := SynthTonePhase(Hz);
  Envelope := SynthStrikeEnvelope(Input.SampleCount, 0.003, 0.16 * Scale);
  Result := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Result) do
    Result[SamplePos] := (Sin(Phase[SamplePos]) + (0.3 + 0.3 * Input.Intensity) * Sin(2 * Phase[SamplePos]) +
      (0.1 + 0.15 * Input.Intensity) * Sin(3 * Phase[SamplePos])) * Envelope[SamplePos];
end;

// The original's _ring: a bicycle bell, two quick strikes of a small bright bell.
function MakeBicycleBell(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
const
  csStrikes: array[0..1] of Double = (0.0, 0.13);
var
  Scale: Double;
  StrikePos, StartPos, SamplePos: integer;
  Times: TSynthSignal;
begin
  Scale := DurationScale(Input, 0.7);
  Result := Zeros(Input.SampleCount);
  for StrikePos := 0 to High(csStrikes) do
  begin
    StartPos := OffsetSamples(csStrikes[StrikePos], Scale);
    if StartPos >= Input.SampleCount then Continue;
    AddProduct(Result, StartPos, 1.0, StruckBell(Input.SampleCount - StartPos, 2350 * Input.Ratio,
      Input.Intensity, 0.22 * Scale, csBicycleBellPartials));
  end;
  Times := SampleTimes(Input.SampleCount);
  for SamplePos := 0 to High(Result) do
    Result[SamplePos] := Result[SamplePos] * (1 + 0.25 * Sin(2 * csSynthPi * 18 * Times[SamplePos]));
end;

function MakeEngine(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Places, Hz, HalfHz, Tone, Uneven, Rumble: TSynthSignal;
  SamplePos: integer;

  function RumbleBand(Frequency: Double): Double;
  begin
    Result := SynthBandGain(Frequency, 180 * Input.Ratio, 1.2);
  end;

  function Lowpass(Frequency: Double): Double;
  begin
    Result := SynthLowpassGain(Frequency, 1400 * Input.Ratio, 2);
  end;

begin
  Places := SamplePlaces(Input.SampleCount);
  Hz := Zeros(Input.SampleCount);
  HalfHz := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Hz) do
  begin
    Hz[SamplePos] := 42 * Input.Ratio * (1 + 0.55 * BumpAt(EnsureRange(Places[SamplePos] / 0.4, 0.0, 1.0), 0.5));
    HalfHz[SamplePos] := Hz[SamplePos] / 2;
  end;
  Tone := HarmonicTone(SynthTonePhase(Hz), 0.7 + 0.2 * Input.Intensity, 14, 0.7);
  // uneven firing
  Uneven := Sines(SynthTonePhase(HalfHz));
  for SamplePos := 0 to High(Tone) do Tone[SamplePos] := Tone[SamplePos] * (1 + 0.35 * Uneven[SamplePos]);
  Rumble := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @RumbleBand);
  Result := Normalized(Tone);
  AddProduct(Result, 0, 0.25, Rumble);
  Result := SynthFiltered(Fft, Result, @Lowpass);
  MultiplyBy(Result, SynthFades(Input.SampleCount, 0.06, 0.25));
end;

function MakeBrakes(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Places, Times, Hz, Phase, Scrape, Fades: TSynthSignal;
  SamplePos: integer;
  ScrapeGain: Double;

  function ScrapeBand(Frequency: Double): Double;
  begin
    Result := SynthBandGain(Frequency, 1500 * Input.Ratio, 1.0);
  end;

begin
  Places := SamplePlaces(Input.SampleCount);
  Times := SampleTimes(Input.SampleCount);
  Hz := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Hz) do
    Hz[SamplePos] := 2100 * Input.Ratio * (1 - 0.06 * Places[SamplePos]) *
      (1 + 0.012 * Sin(2 * csSynthPi * 9 * Times[SamplePos]));
  Phase := SynthTonePhase(Hz);
  Scrape := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @ScrapeBand);
  Fades := SynthFades(Input.SampleCount, 0.02, 0.04);
  ScrapeGain := 0.25 + 0.3 * Input.Intensity;
  Result := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Result) do
    Result[SamplePos] := (Sin(Phase[SamplePos]) + 0.3 * Sin(2 * Phase[SamplePos]) + ScrapeGain * Scrape[SamplePos]) *
      BumpAt(Places[SamplePos], 0.6) * Fades[SamplePos];
end;

function MakeBurner(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Times, Hiss, Fades: TSynthSignal;
  SamplePos: integer;
  HissGain: Double;

  function RoarGain(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 450 * Input.Ratio, 1.6) * SynthLowpassGain(Hz, 1400 * Input.Ratio, 2);
  end;

  function HissBand(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 2600 * Input.Ratio, 0.8);
  end;

begin
  Result := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @RoarGain);
  Hiss := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @HissBand);
  Times := SampleTimes(Input.SampleCount);
  Fades := SynthFades(Input.SampleCount, 0.03, 0.3);
  HissGain := 0.08 + 0.12 * Input.Intensity;
  for SamplePos := 0 to High(Result) do
    Result[SamplePos] := (Result[SamplePos] + HissGain * Hiss[SamplePos]) *
      (1 + 0.12 * Sin(2 * csSynthPi * 9 * Times[SamplePos])) * Fades[SamplePos];
end;

function MakeLaunch(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Times, Places, Hz, Whump, Fizz, Draws, Normals, Crackle: TSynthSignal;
  SamplePos: integer;
  CrackleGain: Double;

  function FizzCenter(V: Double): Double;
  begin
    Result := 1500 * Input.Ratio * Power(Double(5000) / Double(1500), V);
  end;

  function CrackleBand(Frequency: Double): Double;
  begin
    Result := SynthBandGain(Frequency, 3500 * Input.Ratio, 1.0);
  end;

begin
  Times := SampleTimes(Input.SampleCount);
  Places := SamplePlaces(Input.SampleCount);
  Hz := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Hz) do Hz[SamplePos] := 75 * Input.Ratio * (1 + Exp(-Times[SamplePos] / 0.04));
  Whump := StruckSine(Hz, 0.002, 0.08);
  Fizz := Normalized(SynthBandSweep(Fft, SynthRandomNormals(Input.Rng, Input.SampleCount), @FizzCenter, 0.7));
  // A tiny click on about 0.4 % of the samples.
  Draws := SynthRandomUniforms(Input.Rng, Input.SampleCount, 0.0, 1.0);
  Normals := SynthRandomNormals(Input.Rng, Input.SampleCount);
  Crackle := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Crackle) do
    if Draws[SamplePos] < Double(0.004) then Crackle[SamplePos] := Normals[SamplePos];
  Crackle := Normalized(SynthFiltered(Fft, Crackle, @CrackleBand));
  CrackleGain := 0.2 + 0.3 * Input.Intensity;
  Result := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Result) do
    Result[SamplePos] := 0.8 * Whump[SamplePos] + (Fizz[SamplePos] + CrackleGain * Crackle[SamplePos]) *
      EnsureRange(Places[SamplePos] / 0.06, 0.0, 1.0) * Power(1 - Places[SamplePos], 1.5);
end;

function MakePhone(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
const
  csPulses: array[0..1, 0..1] of Double = ((0.0, 0.42), (0.5, 0.92));
  csEdge: Double = 0.02;
var
  Times, Places, Hz, Phase: TSynthSignal;
  SamplePos, PulsePos: integer;
  Gate: Double;
begin
  Times := SampleTimes(Input.SampleCount);
  Places := SamplePlaces(Input.SampleCount);
  Hz := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Hz) do
    Hz[SamplePos] := 1100 * Input.Ratio * (1 + 0.27 * (0.5 + 0.5 * Tanh(6.0 * Sin(2 * csSynthPi * 20 * Times[SamplePos]))));
  Phase := SynthTonePhase(Hz);
  Result := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Result) do
  begin
    Gate := 0;
    for PulsePos := 0 to High(csPulses) do
      Gate := Gate + EnsureRange((Places[SamplePos] - csPulses[PulsePos, 0]) / csEdge, 0.0, 1.0) *
        EnsureRange((csPulses[PulsePos, 1] - Places[SamplePos]) / csEdge, 0.0, 1.0);
    Result[SamplePos] := (Sin(Phase[SamplePos]) + (0.15 + 0.3 * Input.Intensity) * Sin(2 * Phase[SamplePos])) * Gate;
  end;
end;

function MakeBeep(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
const
  csEdge: Double = 0.03;
  csFirstEnd: Double = 0.42;
  csSwitch: Double = 0.45;
  csSecondStart: Double = 0.48;
var
  Times, Places, Hz: TSynthSignal;
  SamplePos: integer;
  U, First: Double;
begin
  Times := SampleTimes(Input.SampleCount);
  Places := SamplePlaces(Input.SampleCount);
  Hz := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Hz) do
    if Places[SamplePos] < csSwitch then
      Hz[SamplePos] := Input.Ratio * (1320.0 * (1 + 0.08 * Exp(-Times[SamplePos] / 0.015)))
    else
      Hz[SamplePos] := Input.Ratio * 880.0;
  Result := HarmonicTone(SynthTonePhase(Hz), 0.35 + 0.2 * Input.Intensity, 7, 1.0);
  for SamplePos := 0 to High(Result) do
  begin
    U := Places[SamplePos];
    if U < csFirstEnd then First := 1.0 else First := 0.0;
    Result[SamplePos] := Result[SamplePos] * (EnsureRange(U / csEdge, 0.0, 1.0) * EnsureRange((csFirstEnd - U) / csEdge, 0.0, 1.0) * First +
      EnsureRange((U - csSecondStart) / csEdge, 0.0, 1.0) * EnsureRange((1.0 - U) / csEdge, 0.0, 1.0));
  end;
end;

function MakeThunder(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Places, Crack, Rumble, Swells: TSynthSignal;
  SwellCount, SwellPos, SamplePos: integer;
  Middle, Width, Height: Double;

  function CrackBand(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 1800 * Input.Ratio, 1.4);
  end;

  function RumbleGain(Hz: Double): Double;
  begin
    Result := SynthLowpassGain(Hz, 120 * Input.Ratio, 2) * SynthHighpassGain(Hz, 28.0, 2);
  end;

begin
  Places := SamplePlaces(Input.SampleCount);
  Crack := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @CrackBand);
  MultiplyBy(Crack, SynthStrikeEnvelope(Input.SampleCount, 0.002, 0.06));
  Rumble := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @RumbleGain);
  Swells := Zeros(Input.SampleCount);
  SwellCount := 3 + SynthRandomInteger(Input.Rng, 0, 3);
  for SwellPos := 1 to SwellCount do
  begin
    Middle := SynthRandomUniform(Input.Rng, 0.05, 0.6);
    Width := SynthRandomUniform(Input.Rng, 0.08, 0.25);
    Height := SynthRandomUniform(Input.Rng, 0.5, 1.0);
    for SamplePos := 0 to High(Swells) do
      Swells[SamplePos] := Swells[SamplePos] + Height * Exp(-Sqr((Places[SamplePos] - Middle) / Width));
  end;
  Result := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Result) do
    Result[SamplePos] := 1.6 * Input.Intensity * Crack[SamplePos] + Rumble[SamplePos] *
      ((0.35 + Swells[SamplePos]) * EnsureRange(Places[SamplePos] / 0.03, 0.0, 1.0) * Power(1 - Places[SamplePos], 1.2));
end;

function MakeCreak(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Times, Places, Pulses: TSynthSignal;
  SamplePos: integer;
  SlowPhase, FastPhase, Wobble, Rate, Cumulative, Cycles, PreviousCycles: Double;

  function Body(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 550 * Input.Ratio, 0.3) + 0.8 * SynthBandGain(Hz, 1300 * Input.Ratio, 0.25) +
      (0.25 + 0.5 * Input.Intensity) * SynthBandGain(Hz, 2600 * Input.Ratio, 0.25);
  end;

begin
  Times := SampleTimes(Input.SampleCount);
  Places := SamplePlaces(Input.SampleCount);
  SlowPhase := SynthRandomUniform(Input.Rng, 0, 2 * csSynthPi);
  FastPhase := SynthRandomUniform(Input.Rng, 0, 2 * csSynthPi);
  // Stick-slip: a pulse wherever the running count of cycles of the rate steps up.
  Pulses := Zeros(Input.SampleCount);
  Cumulative := 0;
  PreviousCycles := 0;
  for SamplePos := 0 to High(Pulses) do
  begin
    Wobble := 1 + 0.1 * Sin(2 * csSynthPi * 3.3 * Times[SamplePos] + SlowPhase) +
      0.05 * Sin(2 * csSynthPi * 7.9 * Times[SamplePos] + FastPhase);
    Rate := Input.Ratio * (45 + 65 * Sin(csSynthPi * Power(EnsureRange(Places[SamplePos], 0.0, 1.0), 0.7)) - 20 * Places[SamplePos]) *
      Wobble;
    Cumulative := Cumulative + Rate;
    Cycles := Floor(Cumulative / csRate);
    if (SamplePos > 0) and (Cycles - PreviousCycles > 0) then
      Pulses[SamplePos] := SynthRandomUniform(Input.Rng, 0.6, 1.0);
    PreviousCycles := Cycles;
  end;
  Result := SynthFiltered(Fft, Pulses, @Body);
  for SamplePos := 0 to High(Result) do Result[SamplePos] := Result[SamplePos] * BumpAt(Places[SamplePos], 0.35);
end;

function MakeKnock(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
const
  csRaps: array[0..2, 0..1] of Double = ((0.0, 1.0), (0.19, 0.85), (0.38, 0.95));
var
  Scale: Double;
  RapPos, StartPos, RapCount, SamplePos: integer;
  Times, Hz, Tap, Thump, Hollow, ThumpEnvelope, HollowEnvelope: TSynthSignal;

  function TapBand(Frequency: Double): Double;
  begin
    Result := SynthBandGain(Frequency, 1500 * Input.Ratio * Power(2, Input.Intensity - 0.5), 0.8);
  end;

begin
  Scale := DurationScale(Input, 0.75);
  Result := Zeros(Input.SampleCount);
  for RapPos := 0 to High(csRaps) do
  begin
    StartPos := OffsetSamples(csRaps[RapPos, 0], Scale);
    RapCount := Input.SampleCount - StartPos;
    if RapCount <= 0 then Continue;
    Times := SampleTimes(RapCount);
    Tap := NormalizedNoise(Fft, Input.Rng, RapCount, @TapBand);
    MultiplyBy(Tap, SynthStrikeEnvelope(RapCount, 0.0003, 0.004));
    Hz := Zeros(RapCount);
    for SamplePos := 0 to RapCount - 1 do Hz[SamplePos] := 190 * Input.Ratio * (1 + 0.15 * Exp(-Times[SamplePos] / 0.006));
    Thump := Sines(SynthTonePhase(Hz));
    ThumpEnvelope := SynthStrikeEnvelope(RapCount, 0.0008, 0.035);
    Hollow := Sines(SynthTonePhase(410 * Input.Ratio, RapCount));
    HollowEnvelope := SynthStrikeEnvelope(RapCount, 0.0008, 0.02);
    for SamplePos := 0 to RapCount - 1 do
      Result[StartPos + SamplePos] := Result[StartPos + SamplePos] + csRaps[RapPos, 1] *
        (Thump[SamplePos] * ThumpEnvelope[SamplePos] + 0.5 * Hollow[SamplePos] * HollowEnvelope[SamplePos] +
        (0.35 + 0.4 * Input.Intensity) * Tap[SamplePos]);
  end;
end;

function MakeUnlock(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
const
  // start (s before the scale), ping Hz, knock Hz (0: none), amplitude
  csParts: array[0..1, 0..3] of Double = ((0.0, 1700.0, 0.0, 0.55), (0.09, 620.0, 170.0, 1.0));
var
  Scale, KnockHz: Double;
  PartPos, StartPos, PartCount, SamplePos: integer;
  Tick, Ring, RingEnvelope, Knock, KnockEnvelope: TSynthSignal;

  function TickBand(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 2200 * Input.Ratio * Power(2, Input.Intensity - 0.5), 0.5);
  end;

  function Lowpass(Hz: Double): Double;
  begin
    Result := SynthLowpassGain(Hz, 5000 * Input.Ratio, 2);
  end;

begin
  Scale := DurationScale(Input, 0.3);
  Result := Zeros(Input.SampleCount);
  for PartPos := 0 to High(csParts) do
  begin
    StartPos := OffsetSamples(csParts[PartPos, 0], Scale);
    PartCount := Input.SampleCount - StartPos;
    if PartCount <= 0 then Continue;
    Tick := NormalizedNoise(Fft, Input.Rng, PartCount, @TickBand);
    MultiplyBy(Tick, SynthStrikeEnvelope(PartCount, 0.0003, 0.005));
    Ring := Sines(SynthTonePhase(csParts[PartPos, 1] * Input.Ratio, PartCount));
    RingEnvelope := SynthStrikeEnvelope(PartCount, 0.0005, 0.018);
    KnockHz := csParts[PartPos, 2];
    Knock := Zeros(PartCount);
    if KnockHz <> 0 then
    begin
      Knock := Sines(SynthTonePhase(KnockHz * Input.Ratio, PartCount));
      KnockEnvelope := SynthStrikeEnvelope(PartCount, 0.001, 0.03);
      for SamplePos := 0 to PartCount - 1 do Knock[SamplePos] := 0.7 * Knock[SamplePos] * KnockEnvelope[SamplePos];
    end;
    for SamplePos := 0 to PartCount - 1 do
      Result[StartPos + SamplePos] := Result[StartPos + SamplePos] + csParts[PartPos, 3] *
        ((0.3 + 0.3 * Input.Intensity) * Tick[SamplePos] + 0.6 * Ring[SamplePos] * RingEnvelope[SamplePos] +
        Knock[SamplePos]);
  end;
  Result := SynthFiltered(Fft, Result, @Lowpass);
end;

function MakeCoin(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
const
  // B5 then E6, the second 70 ms later (times the scale).
  csNotes: array[0..1] of TBellNote = ((StartSeconds: 0.0; Hz: 987.77; Amp: 0.7),
    (StartSeconds: 0.07; Hz: 1318.51; Amp: 1.0));
var
  Times: TSynthSignal;
  SamplePos: integer;
begin
  Result := PlayNotes(Input, csNotes, DurationScale(Input, 0.45), 0.22 * SoundSeconds(Input), csSoftBellPartials);
  Times := SampleTimes(Input.SampleCount);
  for SamplePos := 0 to High(Result) do
    Result[SamplePos] := Result[SamplePos] * (1 + 0.12 * Sin(2 * csSynthPi * 14 * Times[SamplePos]));
end;

function MakeTwinkle(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
const
  csNoteHz: array[0..3] of Double = (1046.5, 1318.51, 1567.98, 2093.0);
  csNoteStep: Double = 0.05;
var
  Scale: Double;
  Notes: array[0..3] of TBellNote;
  NotePos: integer;
  Glitter: TSynthSignal;

  function GlitterBand(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 6000 * Input.Ratio, 0.4);
  end;

  function Lowpass(Hz: Double): Double;
  begin
    Result := SynthLowpassGain(Hz, 8000 * Input.Ratio, 2);
  end;

begin
  Scale := DurationScale(Input, 0.8);
  for NotePos := 0 to High(Notes) do
  begin
    Notes[NotePos].StartSeconds := NotePos * csNoteStep;
    Notes[NotePos].Hz := csNoteHz[NotePos];
    Notes[NotePos].Amp := 0.6 + 0.12 * NotePos;
  end;
  Result := PlayNotes(Input, Notes, Scale, 0.25 * SoundSeconds(Input), csSoftBellPartials);
  Glitter := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @GlitterBand);
  AddProduct(Result, 0, 0.03 + 0.05 * Input.Intensity, Glitter, SynthStrikeEnvelope(Input.SampleCount, 0.05, 0.12 * Scale));
  Result := SynthFiltered(Fft, Result, @Lowpass);
end;

function MakeSplash(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Scale, BlipHz, Level, Impact: Double;
  Times, Places, Burst, Hz, Plunk, Drops, BlipTimes, BlipHzs, BlipEnvelope, Blip, Fizz: TSynthSignal;
  SamplePos, BlipCount, DropPos, DropCount, StartPos: integer;

  function BurstGain(Frequency: Double): Double;
  begin
    Result := SynthBandGain(Frequency, 2500 * Input.Ratio, 1.2) * SynthHighpassGain(Frequency, 300 * Input.Ratio, 2);
  end;

  function FizzBand(Frequency: Double): Double;
  begin
    Result := SynthBandGain(Frequency, 4000 * Input.Ratio, 1.0);
  end;

begin
  Times := SampleTimes(Input.SampleCount);
  Places := SamplePlaces(Input.SampleCount);
  Scale := DurationScale(Input, 0.6);
  Burst := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @BurstGain);
  MultiplyBy(Burst, SynthStrikeEnvelope(Input.SampleCount, 0.003, 0.07 * Min(Scale, Double(1.5))));
  Hz := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Hz) do Hz[SamplePos] := 250 * Input.Ratio * (1 + 1.4 * (1 - Exp(-Times[SamplePos] / 0.02)));
  Plunk := StruckSine(Hz, 0.002, 0.05);
  // Droplets: tiny rising blips at 1-3 kHz falling back, thinning out over the sound.
  Drops := Zeros(Input.SampleCount);
  BlipCount := SynthSampleCount(0.03);
  BlipTimes := SampleTimes(BlipCount);
  BlipEnvelope := SynthStrikeEnvelope(BlipCount, 0.0005, 0.008);
  DropCount := Trunc(18 * SoundSeconds(Input)) + 4;
  BlipHzs := Zeros(BlipCount);
  for DropPos := 1 to DropCount do
  begin
    StartPos := Trunc(Power(SynthRandomUniform(Input.Rng, 0.04, 1.0), 1.5) * Max(Input.SampleCount - BlipCount, 0));
    BlipHz := SynthRandomUniform(Input.Rng, 1000, 3000) * Input.Ratio;
    Level := SynthRandomUniform(Input.Rng, 0.2, 1.0);
    for SamplePos := 0 to BlipCount - 1 do BlipHzs[SamplePos] := BlipHz * (1 + 0.6 * BlipTimes[SamplePos] / 0.03);
    Blip := Sines(SynthTonePhase(BlipHzs));
    if StartPos + BlipCount <= Input.SampleCount then AddProduct(Drops, StartPos, Level, Blip, BlipEnvelope);
  end;
  Fizz := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @FizzBand);
  Impact := 0.35 + 1.3 * Input.Intensity;
  Result := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Result) do
    Result[SamplePos] := Impact * (Burst[SamplePos] + 0.4 * Plunk[SamplePos]) + 0.5 * Drops[SamplePos] +
      0.12 * Fizz[SamplePos] * Sqr(1 - Places[SamplePos]);
end;

function MakeStingReveal(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
const
  // start (s before the scale), Hz, amplitude, decay (s before the scale): pickup G4, chord C5 E5 G5 C6
  csNotes: array[0..4, 0..3] of Double = ((0.0, 392.0, 0.6, 0.06), (0.14, 523.25, 0.5, 0.5),
    (0.14, 659.26, 0.5, 0.5), (0.14, 783.99, 0.5, 0.5), (0.14, 1046.5, 0.5, 0.5));
var
  Scale, Bright: Double;
  NotePos, StartPos, NoteCount: integer;

  function Lowpass(Hz: Double): Double;
  begin
    Result := SynthLowpassGain(Hz, 6000 * Input.Ratio, 2);
  end;

begin
  Scale := DurationScale(Input, 1.4);
  Bright := 0.45 + 0.3 * Input.Intensity;
  Result := Zeros(Input.SampleCount);
  for NotePos := 0 to High(csNotes) do
  begin
    StartPos := OffsetSamples(csNotes[NotePos, 0], Scale);
    NoteCount := Input.SampleCount - StartPos;
    if NoteCount <= 0 then Continue;
    AddProduct(Result, StartPos, csNotes[NotePos, 2],
      HarmonicTone(SynthTonePhase(csNotes[NotePos, 1] * Input.Ratio, NoteCount), Bright, 8, 1.3),
      SynthStrikeEnvelope(NoteCount, 0.012, csNotes[NotePos, 3] * Scale));
  end;
  StartPos := OffsetSamples(0.14, Scale);
  if StartPos < Input.SampleCount then
    AddProduct(Result, StartPos, 0.25, StruckBell(Input.SampleCount - StartPos, 2093.0 * Input.Ratio,
      Input.Intensity, 0.5 * Scale, csSoftBellPartials));
  Result := SynthFiltered(Fft, Result, @Lowpass);
end;

function MakeStingComic(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
const
  // start (s before the scale), high Hz, low Hz: "ba-dum"
  csToms: array[0..1, 0..2] of Double = ((0.0, 200.0, 130.0), (0.15, 150.0, 100.0));
var
  Scale: Double;
  TomPos, StartPos: integer;
  Cymbal: TSynthSignal;

  function CymbalGain(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 7500 * Input.Ratio, 0.5) * SynthHighpassGain(Hz, 4000 * Input.Ratio, 2);
  end;

begin
  Scale := DurationScale(Input, 1.1);
  Result := Zeros(Input.SampleCount);
  for TomPos := 0 to High(csToms) do
  begin
    StartPos := OffsetSamples(csToms[TomPos, 0], Scale);
    if StartPos >= Input.SampleCount then Continue;
    AddProduct(Result, StartPos, 1.0, TomHit(Input.SampleCount - StartPos, csToms[TomPos, 1] * Input.Ratio,
      csToms[TomPos, 2] * Input.Ratio, 0.12 * Scale));
  end;
  StartPos := OffsetSamples(0.33, Scale);
  if StartPos >= Input.SampleCount then Exit;
  Cymbal := NormalizedNoise(Fft, Input.Rng, Input.SampleCount - StartPos, @CymbalGain);
  AddProduct(Result, StartPos, 0.5 + 0.4 * Input.Intensity, Cymbal,
    SynthStrikeEnvelope(Input.SampleCount - StartPos, 0.001, 0.25 * Scale));
end;

function MakeStingSad(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
const
  // start and length (s before the scale), Hz: B-flat3 A3 A-flat3 G3
  csNotes: array[0..3, 0..2] of Double = ((0.0, 0.38, 233.08), (0.42, 0.38, 220.0), (0.84, 0.38, 207.65),
    (1.26, 0.94, 196.0));
var
  Scale, LastTime, FadeOut: Double;
  NotePos, StartPos, NoteCount, SamplePos: integer;
  IsLast: boolean;
  Times, Places, Hz, Bright, Tone, Fades: TSynthSignal;

  function Lowpass(Frequency: Double): Double;
  begin
    Result := SynthLowpassGain(Frequency, 3000 * Input.Ratio, 2);
  end;

begin
  Scale := DurationScale(Input, 2.2);
  Result := Zeros(Input.SampleCount);
  for NotePos := 0 to High(csNotes) do
  begin
    StartPos := OffsetSamples(csNotes[NotePos, 0], Scale);
    NoteCount := Min(OffsetSamples(csNotes[NotePos, 1], Scale), Input.SampleCount - StartPos);
    if NoteCount <= 0 then Continue;
    Times := SampleTimes(NoteCount);
    LastTime := Max(Times[NoteCount - 1], csNormalizeFloor);
    Places := Zeros(NoteCount);
    for SamplePos := 0 to NoteCount - 1 do Places[SamplePos] := Times[SamplePos] / LastTime;
    IsLast := NotePos = High(csNotes);
    Hz := Zeros(NoteCount);
    Bright := Zeros(NoteCount);
    // The last note falls and wobbles while the mute opens once; the others "wah" (open and close).
    for SamplePos := 0 to NoteCount - 1 do
      if IsLast then
      begin
        Hz[SamplePos] := csNotes[NotePos, 2] * Input.Ratio * (1 - 0.03 * Places[SamplePos]) *
          (1 + 0.012 * Sin(2 * csSynthPi * 5.5 * Times[SamplePos]) * EnsureRange((Times[SamplePos] - 0.15) / 0.2, 0.0, 1.0));
        Bright[SamplePos] := 0.2 + (0.3 + 0.25 * Input.Intensity) * BumpAt(Places[SamplePos], 0.3);
      end
      else
      begin
        Hz[SamplePos] := csNotes[NotePos, 2] * Input.Ratio;
        Bright[SamplePos] := 0.2 + (0.3 + 0.25 * Input.Intensity) * Sin(csSynthPi * Places[SamplePos]);
      end;
    Tone := HarmonicTone(SynthTonePhase(Hz), Bright, 10, 0.5);
    if IsLast then FadeOut := 0.4 else FadeOut := 0.06;
    Fades := SynthFades(NoteCount, 0.025, FadeOut);
    AddProduct(Result, StartPos, 1.0, Tone, Fades);
  end;
  Result := SynthFiltered(Fft, Result, @Lowpass);
end;

function MakeGasp(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Formants: array[0..2] of TBreathFormant;
  Places: TSynthSignal;
  SamplePos: integer;
begin
  Formants[0].Hz := 1100.0; Formants[0].Width := 0.45; Formants[0].Amp := 1.0;
  Formants[1].Hz := 1750.0; Formants[1].Width := 0.4; Formants[1].Amp := 0.7;
  Formants[2].Hz := 2900.0; Formants[2].Width := 0.5; Formants[2].Amp := 0.35 + 0.3 * Input.Intensity;
  Result := Breath(Fft, Input, Formants, 1.25);
  Places := SamplePlaces(Input.SampleCount);
  for SamplePos := 0 to High(Result) do Result[SamplePos] := Result[SamplePos] * Sqrt(BumpAt(Places[SamplePos], 0.12));
end;

function MakeSigh(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Formants: array[0..2] of TBreathFormant;
  Places, Hz, Hum: TSynthSignal;
  SamplePos: integer;

  function Lowpass(Frequency: Double): Double;
  begin
    Result := SynthLowpassGain(Frequency, 900 * Input.Ratio, 2);
  end;

begin
  Formants[0].Hz := 750.0; Formants[0].Width := 0.5; Formants[0].Amp := 1.0;
  Formants[1].Hz := 1200.0; Formants[1].Width := 0.45; Formants[1].Amp := 0.6;
  Formants[2].Hz := 2600.0; Formants[2].Width := 0.6; Formants[2].Amp := 0.15 + 0.2 * Input.Intensity;
  Result := Breath(Fft, Input, Formants, 0.85);
  Places := SamplePlaces(Input.SampleCount);
  Hz := Zeros(Input.SampleCount);
  // A faint hum falling from 190 to 130 Hz.
  for SamplePos := 0 to High(Hz) do Hz[SamplePos] := 190 * Input.Ratio * Power(Double(130) / Double(190), Places[SamplePos]);
  Hum := Normalized(SynthFiltered(Fft, HarmonicTone(SynthTonePhase(Hz), 0.45, 6, 1.0), @Lowpass));
  for SamplePos := 0 to High(Result) do
    Result[SamplePos] := (Result[SamplePos] + 0.25 * Hum[SamplePos]) * BumpAt(Places[SamplePos], 0.2);
end;

function MakeAlarm(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
begin
  Result := Siren(Fft, Input.SampleCount, Input.Ratio, Input.Intensity);
  MultiplyBy(Result, SynthFades(Input.SampleCount, 0.02, 0.05));
end;

function MakeCrackle(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Seconds, At, SnapSign, FlarePeak, RingTau: Double;
  SnapCount, SnapPos, RingCount, RingPos, SamplePos: integer;
  Snaps, Centres, Ring, Ringing, Bright, Flare, Buzz, Fades: TSynthSignal;

  function BrightGain(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 3800 * Input.Ratio, 0.8) + 0.4 * SynthBandGain(Hz, 1500 * Input.Ratio, 0.6);
  end;

  function FlareGain(Hz: Double): Double;
  begin
    Result := SynthLowpassGain(Hz, 12.0, 1);
  end;

begin
  Seconds := SoundSeconds(Input);
  Snaps := Zeros(Input.SampleCount);
  // Snaps in seeded clusters: each near a drawn centre (normal, 80 ms).
  SnapCount := Max(Trunc((250 + 250 * Input.Intensity) * Seconds), 1);
  Centres := SynthRandomUniforms(Input.Rng, Max(Trunc(5 * Seconds), 1), 0.0, Seconds);
  for SnapPos := 1 to SnapCount do
  begin
    // One draw per statement: Pascal does not fix the order in which operands are evaluated.
    At := SynthRandomChoice(Input.Rng, Centres);
    At := EnsureRange(At + SynthRandomNormal(Input.Rng, 0, 0.08), 0.0, Seconds - Double(0.005));
    SamplePos := SynthSampleCount(At);
    SnapSign := SynthRandomChoice(Input.Rng, [-1.0, 1.0]);
    Snaps[SamplePos] := Snaps[SamplePos] + SnapSign * SynthRandomUniform(Input.Rng, 0.3, 1.0);
  end;
  // np.convolve(snaps, ring)[:n], over the snaps only (most samples hold none).
  RingCount := SynthSampleCount(0.006);
  RingTau := Double(0.0015) * csRate;
  Ring := Zeros(RingCount);
  for RingPos := 0 to RingCount - 1 do Ring[RingPos] := Exp(-RingPos / RingTau);
  Ringing := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Snaps) do
    if Snaps[SamplePos] <> 0 then
      for RingPos := 0 to Min(RingCount, Input.SampleCount - SamplePos) - 1 do
        Ringing[SamplePos + RingPos] := Ringing[SamplePos + RingPos] + Snaps[SamplePos] * Ring[RingPos];
  Bright := Normalized(SynthFiltered(Fft, Ringing, @BrightGain));
  for SamplePos := 0 to High(Snaps) do Snaps[SamplePos] := Abs(Snaps[SamplePos]);
  Flare := SynthFiltered(Fft, Snaps, @FlareGain);
  FlarePeak := csNormalizeFloor;
  for SamplePos := 0 to High(Flare) do FlarePeak := Max(FlarePeak, Flare[SamplePos]);
  Buzz := HarmonicTone(SynthTonePhase(100 * Input.Ratio, Input.SampleCount), 0.7, 12, 0.8);
  for SamplePos := 0 to High(Buzz) do Buzz[SamplePos] := Buzz[SamplePos] * (0.15 + Flare[SamplePos] / FlarePeak);
  SynthScaleToPeak(Buzz, csNormalizeFloor);
  Fades := SynthFades(Input.SampleCount, 0.01, 0.05);
  Result := Bright;
  AddProduct(Result, 0, 0.12, Buzz, Fades);
end;

function MakeHum(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Seconds: Double;
  Whine, Air: TSynthSignal;

  function AirBand(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, 900 * Input.Ratio, 1.2);
  end;

begin
  Seconds := SoundSeconds(Input);
  // A second voice a hair sharp beats slowly against the first.
  Result := HarmonicTone(SynthTonePhase(110 * Input.Ratio, Input.SampleCount), 0.55, 8, 1.1);
  AddProduct(Result, 0, 0.6, HarmonicTone(SynthTonePhase(110.125 * Input.Ratio, Input.SampleCount), 0.5, 6, 1.2));
  SynthScaleToPeak(Result, csNormalizeFloor);
  Whine := Sines(SynthTonePhase(3520 * Input.Ratio, Input.SampleCount));
  AddProduct(Result, 0, 0.04 * (0.5 + Input.Intensity), Whine);
  Air := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @AirBand);
  AddProduct(Result, 0, 0.08, Air);
  MultiplyBy(Result, SynthFades(Input.SampleCount, Min(Double(0.4), Seconds / 4), Min(Double(0.6), Seconds / 4)));
end;

function MakeDrone(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Seconds: Double;
  Times, Places, Hz, Swell, Rumble, Low: TSynthSignal;
  PartialPos, SamplePos: integer;

  function RumbleGain(Frequency: Double): Double;
  begin
    Result := SynthLowpassGain(Frequency, 90 * Input.Ratio, 2) * SynthHighpassGain(Frequency, 28.0, 2);
  end;

begin
  Seconds := SoundSeconds(Input);
  Times := SampleTimes(Input.SampleCount);
  Places := SamplePlaces(Input.SampleCount);
  Result := Zeros(Input.SampleCount);
  Hz := Zeros(Input.SampleCount);
  Swell := Zeros(Input.SampleCount);
  // Each glassy partial shimmers slowly and swells in its own time.
  for PartialPos := 0 to High(csDronePartials) do
  begin
    for SamplePos := 0 to High(Hz) do
    begin
      Hz[SamplePos] := csDronePartials[PartialPos, 0] * Input.Ratio *
        (1 + 0.004 * Sin(2 * csSynthPi * (4.5 + 0.7 * PartialPos) * Times[SamplePos]));
      Swell[SamplePos] := 0.55 + 0.45 * Sin(2 * csSynthPi * csDronePartials[PartialPos, 2] * Places[SamplePos] + PartialPos);
    end;
    AddProduct(Result, 0, csDronePartials[PartialPos, 1], Swell, Sines(SynthTonePhase(Hz)));
  end;
  Rumble := NormalizedNoise(Fft, Input.Rng, Input.SampleCount, @RumbleGain);
  Low := Sines(SynthTonePhase(55 * Input.Ratio, Input.SampleCount));
  SynthScaleToPeak(Result, csNormalizeFloor);
  for SamplePos := 0 to High(Result) do
    Result[SamplePos] := (0.55 + 0.25 * Input.Intensity) * Result[SamplePos] + 0.6 * Rumble[SamplePos] +
      0.35 * Low[SamplePos];
  MultiplyBy(Result, SynthFades(Input.SampleCount, Min(Double(1.2), Seconds / 3), Min(Double(1.5), Seconds / 3)));
end;

function MakeSlam(var Fft: TSynthFFT; var Input: TSynthSoundInput): TSynthSignal;
var
  Scale: Double;
  Times, Hz, Impact, Clang, Rattle: TSynthSignal;
  SlatPos, StartPos, SlatCount, SamplePos: integer;

  function SlatBand(Frequency: Double): Double;
  begin
    Result := SynthBandGain(Frequency, 2600 * Input.Ratio, 0.7);
  end;

begin
  Times := SampleTimes(Input.SampleCount);
  Scale := DurationScale(Input, 0.8);
  Hz := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Hz) do Hz[SamplePos] := 75 * Input.Ratio * (1 + 0.8 * Exp(-Times[SamplePos] / 0.02));
  Impact := StruckSine(Hz, 0.001, 0.09 * Scale);
  Clang := Normalized(StruckBell(Input.SampleCount, 310 * Input.Ratio, Input.Intensity, 0.32 * Scale, csSlamPartials));
  // A short rattle of six slats, 45 ms apart (times the scale).
  Rattle := Zeros(Input.SampleCount);
  for SlatPos := 0 to 5 do
  begin
    StartPos := OffsetSamples(Double(0.03) + Double(0.045) * SlatPos, Scale);
    if StartPos >= Input.SampleCount then Break;
    SlatCount := Input.SampleCount - StartPos;
    AddProduct(Rattle, StartPos, 0.8 - 0.1 * SlatPos, NormalizedNoise(Fft, Input.Rng, SlatCount, @SlatBand),
      SynthStrikeEnvelope(SlatCount, 0.0005, 0.012));
  end;
  Result := Zeros(Input.SampleCount);
  for SamplePos := 0 to High(Result) do
    Result[SamplePos] := 1.1 * Impact[SamplePos] + 0.55 * Clang[SamplePos] + (0.2 + 0.25 * Input.Intensity) * Rattle[SamplePos];
end;

// ----- the table ----------------------------------------------------------------------------------

const
  csSounds: array[0..40] of TSynthSound = (
    (Name: 'whoosh'; Duration: 0.6; DurationLow: 0.2; DurationHigh: 3.0; Make: @MakeWhoosh;
      Description: 'Air rushing past: soft band-passed noise (no pitch) whose band sweeps up from ~380 Hz to ' +
        '~2.7 kHz while it swells to its peak at 55% of its length and fades out smoothly.';
      Use: 'a slide, card or element moving in; a camera move'),
    (Name: 'swoosh'; Duration: 0.45; DurationLow: 0.15; DurationHigh: 3.0; Make: @MakeSwoosh;
      Description: 'The reverse movement of whoosh: the noise band falls from ~2.7 kHz to ~380 Hz, peaking ' +
        'early (30% of its length) and trailing off.';
      Use: 'something leaving, collapsing or being swapped out'),
    (Name: 'pop'; Duration: 0.12; DurationLow: 0.05; DurationHigh: 0.4; Make: @MakePop;
      Description: 'A short round bubble ''bloop'': a sine at ~480 Hz gliding up to ~890 Hz within 30 ms, a 1 ' +
        'ms attack and a ~30 ms decay; friendly, not sharp.';
      Use: 'an item, bullet, icon or dot appearing'),
    (Name: 'click'; Duration: 0.03; DurationLow: 0.01; DurationHigh: 0.1; Make: @MakeClick;
      Description: 'A crisp, very short UI click: a 3 ms burst of noise around 3.2 kHz with a faint 2.1 kHz ' +
        'ping; like a mouse button or a toggle.';
      Use: 'a selection, a toggle, a cursor click in a screen recording'),
    (Name: 'tick'; Duration: 0.09; DurationLow: 0.03; DurationHigh: 0.3; Make: @MakeTick;
      Description: 'A soft wooden tick: a 1.5 kHz woodblock-like tone with two inharmonic overtones, ' +
        'decaying in ~20 ms; like a clock or a counter step.';
      Use: 'counting steps, timeline marks, each step of a sequence'),
    (Name: 'typing'; Duration: 1.0; DurationLow: 0.2; DurationHigh: 8.0; Make: @MakeTyping;
      Description: 'Keyboard typing: irregular soft key clicks (noise around 2.6 kHz with a low 190 Hz ' +
        'thock), 6 to 14 keys per second for the whole duration.';
      Use: 'text or code being typed on screen'),
    (Name: 'riser'; Duration: 2.0; DurationLow: 0.5; DurationHigh: 8.0; Make: @MakeRiser;
      Description: 'A build-up: noise whose band climbs from ~250 Hz to ~4.3 kHz plus a faint sine gliding ' +
        'up two octaves from 200 Hz, getting louder all the way and stopping at its loudest ' +
        'point.';
      Use: 'tension before a reveal; use align: end so it peaks on the reveal'),
    (Name: 'chime'; Duration: 1.6; DurationLow: 0.4; DurationHigh: 5.0; Make: @MakeChime;
      Description: 'A clear bell note at A5 (880 Hz) with soft inharmonic overtones, a 2 ms strike and a ' +
        'ringing decay over about its length.';
      Use: 'a key insight, a highlight, a result appearing'),
    (Name: 'success'; Duration: 0.9; DurationLow: 0.4; DurationHigh: 3.0; Make: @MakeSuccess;
      Description: 'A positive two-note ding: soft bell notes E5 then B5 (a rising fifth) 110 ms apart, ' +
        'ringing out.';
      Use: 'a check mark, a test passing, a goal reached'),
    (Name: 'error'; Duration: 0.5; DurationLow: 0.3; DurationHigh: 2.0; Make: @MakeError;
      Description: 'A gentle ''nope'': two muted, slightly hollow notes falling from G4 to E-flat4, 160 ms ' +
        'apart, low-passed so they stay soft.';
      Use: 'a mistake, a failing case, a crossed-out option'),
    (Name: 'thud'; Duration: 0.45; DurationLow: 0.15; DurationHigh: 1.5; Make: @MakeThud;
      Description: 'A soft low impact: a sine dropping from 110 Hz to 55 Hz with a muffled knock at ~320 Hz, ' +
        'decaying in ~0.15 s; felt more than heard on small speakers.';
      Use: 'something heavy landing, a big number or a final statement'),
    (Name: 'footstep'; Duration: 0.14; DurationLow: 0.06; DurationHigh: 0.4; Make: @MakeFootstep;
      Description: 'One soft footstep: a muffled heel knock (noise around 260 Hz with a low 95 Hz thump) ' +
        'decaying in ~20 ms, then a faint scuff of the sole (noise around 1.8 kHz).';
      Use: 'a character''s step; stage walks play one per footfall (foley)'),
    (Name: 'step_grass'; Duration: 0.16; DurationLow: 0.06; DurationHigh: 0.4; Make: @MakeStepGrass;
      Description: 'One step on grass: a soft swish of blades (noise around 2.5 kHz, swelling over ~25 ms ' +
        'and trailing off over ~90 ms) over a faint, muffled heel (noise around 180 Hz).';
      Use: 'a character''s step on grass (walks on an iso place''s grass play it: foley)'),
    (Name: 'step_gravel'; Duration: 0.18; DurationLow: 0.06; DurationHigh: 0.4; Make: @MakeStepGravel;
      Description: 'One step on a sandy path: a crunch of 25-40 tiny grain clicks (noise around 2.2 kHz) ' +
        'spread over ~80 ms, thickest at the start, over a soft heel knock (~240 Hz).';
      Use: 'a step on a path, gravel or sand (walks on an iso place''s paths play it: foley)'),
    (Name: 'step_wood'; Duration: 0.16; DurationLow: 0.06; DurationHigh: 0.4; Make: @MakeStepWood;
      Description: 'One step on wooden boards: a hollow knock, a thump near 150 Hz with the boards ringing ' +
        'at ~340 and ~720 Hz for ~45 ms, and a short heel tap (noise around 1.2 kHz).';
      Use: 'a step on a wooden floor or a bridge (walks on an iso place''s boards and bridges play ' +
        'it, a bridge lower: foley)'),
    (Name: 'step_stone'; Duration: 0.12; DurationLow: 0.05; DurationHigh: 0.3; Make: @MakeStepStone;
      Description: 'One step on stone or tiles: a hard, short heel click (noise around 2.8 kHz, ~5 ms) with ' +
        'a small dry body (~260 Hz, ~15 ms); no scuff.';
      Use: 'a step on stone, steps or tiles (walks on an iso place''s stone blocks and tiles play it: ' +
        'foley)'),
    (Name: 'boing'; Duration: 0.5; DurationLow: 0.2; DurationHigh: 1.5; Make: @MakeBoing;
      Description: 'A cartoon spring: a twangy tone gliding up from ~140 Hz to ~260 Hz with a fast 12 Hz ' +
        'wobble that dies away, decaying over about its length.';
      Use: 'a jump, a bounce, something springy (stage jumps play it: foley)'),
    (Name: 'bell'; Duration: 0.7; DurationLow: 0.3; DurationHigh: 2.0; Make: @MakeBicycleBell;
      Description: 'A bicycle bell, ''ring-ring'': two quick strikes 130 ms apart of a small bright bell at ' +
        '~2.35 kHz with inharmonic overtones, a fast shimmer, each ringing out in ~0.2 s.';
      Use: 'a bicycle setting off (a stage''s bicycle ride_to plays it: foley), a doorbell-like call'),
    (Name: 'engine'; Duration: 1.6; DurationLow: 0.5; DurationHigh: 8.0; Make: @MakeEngine;
      Description: 'A small engine starting and running: a buzzy low tone (~42 Hz with many harmonics and ' +
        'uneven firing pulses) revving up over the first fifth, settling, with a soft rumble ' +
        'around 180 Hz; fades in and out.';
      Use: 'a car or a bus setting off (a stage''s ride_to plays it for most of the ride: foley)'),
    (Name: 'brakes'; Duration: 0.5; DurationLow: 0.2; DurationHigh: 1.5; Make: @MakeBrakes;
      Description: 'Brakes squealing to a stop: a thin tone near 2.1 kHz wavering and falling a little, over ' +
        'a soft scrape of noise, swelling and stopping short.';
      Use: 'a vehicle stopping (a stage''s ride_to plays it as the vehicle stops: foley)'),
    (Name: 'burner'; Duration: 1.2; DurationLow: 0.4; DurationHigh: 4.0; Make: @MakeBurner;
      Description: 'A gas burner''s roar: deep breathy noise around 450 Hz (low-passed at 1.4 kHz) with a ' +
        'faint hiss near 2.6 kHz, catching at once, fluttering a little at 9 Hz, dying away over ' +
        'the last 0.3 s.';
      Use: 'a hot-air balloon rising (a stage''s balloon ride_to plays it: foley), a gas flame'),
    (Name: 'launch'; Duration: 1.0; DurationLow: 0.4; DurationHigh: 3.0; Make: @MakeLaunch;
      Description: 'A toy rocket taking off: a soft low ''whump'' (~75 Hz falling) as it lights, then a ' +
        'fizzing hiss whose band climbs from ~1.5 to ~5 kHz with a crackle of tiny clicks, fading ' +
        'out as it flies away.';
      Use: 'a toy rocket or a firework launching (a stage''s toy_rocket ride_to plays it: foley)'),
    (Name: 'phone'; Duration: 1.0; DurationLow: 0.4; DurationHigh: 3.0; Make: @MakePhone;
      Description: 'A phone ringing, ''brring-brring'': a soft electronic trill (a tone flipping between ~1.1 ' +
        'and ~1.4 kHz 20 times a second) in two pulses of about 0.4 s with a short gap.';
      Use: 'a phone ringing (a stage''s phone plays it at each burst of rings while it is on: foley)'),
    (Name: 'thunder'; Duration: 3.0; DurationLow: 1.0; DurationHigh: 8.0; Make: @MakeThunder;
      Description: 'Thunder: a crack of bright noise around 1.8 kHz at the start (stronger with intensity, ' +
        'as from a near strike), then a deep rumble (noise below ~120 Hz) rolling in three to ' +
        'five swells over the first 60% and dying away over its whole length.';
      Use: 'a storm (a stage''s lightning action and rain with lightning play it after the flash, ' +
        'later, quieter, longer and lower the farther the strike: foley)'),
    (Name: 'creak'; Duration: 0.9; DurationLow: 0.3; DurationHigh: 3.0; Make: @MakeCreak;
      Description: 'A door''s hinge creaking: a rough, buzzy squeak of stick-slip pulses whose rate glides ' +
        'from ~45 up to ~110 Hz and back to ~70 Hz with a wobble, coloured by a wooden body (~550 ' +
        'Hz, ~1.3 kHz, ~2.6 kHz), swelling early and fading out.';
      Use: 'a door opening or closing (a stage''s open / close of a door and an enter / exit through ' +
        'a closed one play it: foley), an old chair, a spooky moment'),
    (Name: 'knock'; Duration: 0.75; DurationLow: 0.3; DurationHigh: 2.0; Make: @MakeKnock;
      Description: 'Knock-knock-knock: three knuckle raps on a wooden door 190 ms apart, each a dull hollow ' +
        'thump (~190 and ~410 Hz, ringing ~30 ms) with a short bright tap around 1.5 kHz.';
      Use: 'someone at the door (a stage''s knock action plays it: foley)'),
    (Name: 'unlock'; Duration: 0.3; DurationLow: 0.15; DurationHigh: 0.8; Make: @MakeUnlock;
      Description: 'A key turning in a lock: a small metallic tick as the key catches (noise around 2.2 kHz ' +
        'with a ~1.7 kHz ping, ~5 ms), then 90 ms later a rounder clack of the bolt sliding back ' +
        '(~620 Hz with a soft ~170 Hz knock); low-passed, not sharp.';
      Use: 'a key opening a lock (a locked door opened with its key on a platform level plays it, ' +
        'before the creak: foley), a box or a chest unlocking'),
    (Name: 'coin'; Duration: 0.45; DurationLow: 0.2; DurationHigh: 1.5; Make: @MakeCoin;
      Description: 'A coin picked up, ''pling-ling'': two quick soft bell notes rising a fourth, B5 (~990 Hz) ' +
        'then E6 (~1.3 kHz) 70 ms apart, the second ringing a little longer, with a faint 14 Hz ' +
        'shimmer.';
      Use: 'a coin collected (walks and jumps on a platform level play it at each coin, a little ' +
        'higher for each further coin of the same move: foley), a point scored'),
    (Name: 'twinkle'; Duration: 0.8; DurationLow: 0.3; DurationHigh: 2.5; Make: @MakeTwinkle;
      Description: 'A star picked up: a quick rising arpeggio of four soft bell notes, C6 E6 G6 C7 (~1 to ' +
        '~2.1 kHz) 50 ms apart, ringing on together, with a faint airy glitter around 6 kHz ' +
        'fading away.';
      Use: 'a star or something magic collected (walks and jumps on a platform level play it at each ' +
        'star: foley), a wish, a sparkle'),
    (Name: 'splash'; Duration: 0.6; DurationLow: 0.2; DurationHigh: 3.0; Make: @MakeSplash;
      Description: 'Something dropping into water: a burst of bright noise around 2.5 kHz (~70 ms) with a ' +
        'low ''plunk'' gliding up from ~250 to ~600 Hz, then droplets falling back (tiny rising ' +
        'blips at 1-3 kHz, thinning out) and a fading fizz; at low intensity mostly droplets.';
      Use: 'water (a boat setting off, a watering can pouring, steps in puddles play it: foley), ' +
        'something falling into a pond'),
    (Name: 'gasp'; Duration: 0.35; DurationLow: 0.15; DurationHigh: 1.0; Make: @MakeGasp;
      Description: 'A sharp breath in through an open mouth, ''hah'': unvoiced breath noise in three bands ' +
        '(~1.1, ~1.75 and ~2.9 kHz) rising a little, at its loudest after ~50 ms, held, then cut ' +
        'off quickly at the end.';
      Use: 'a character''s surprise (a beat''s [gasp] at the start or end of a line plays it)'),
    (Name: 'sigh'; Duration: 0.9; DurationLow: 0.4; DurationHigh: 2.5; Make: @MakeSigh;
      Description: 'A long breath out, ''haaah'': breathy noise shaped like an open ''ah'' (~750 Hz and ~1.2 ' +
        'kHz, falling a little) with a faint low hum gliding from ~190 to ~130 Hz, swelling over ' +
        'the first fifth and trailing off.';
      Use: 'tiredness, relief or giving up (a beat''s [sigh] at the start or end of a line plays it)'),
    (Name: 'beep'; Duration: 0.4; DurationLow: 0.2; DurationHigh: 1.2; Make: @MakeBeep;
      Description: 'A friendly robot chirp, ''bee-boop'': two soft electronic notes, ~1.3 kHz (with a quick ' +
        'upward blip as it starts) then ~880 Hz, the first 42% and the last 52% of its length.';
      Use: 'a robot''s voice sound (a beat''s [beep] at the start or end of a line plays it), a gadget'),
    (Name: 'sting_reveal'; Duration: 1.4; DurationLow: 0.6; DurationHigh: 4.0; Make: @MakeStingReveal;
      Description: 'A short ''ta-da'' music sting: a brassy pickup note G4, then a bright C major chord (C5 E5 ' +
        'G5 C6) with a soft high bell, ringing out over about a second.';
      Use: 'a reveal or a triumphant moment (beat sting: reveal)'),
    (Name: 'sting_comic'; Duration: 1.1; DurationLow: 0.6; DurationHigh: 3.0; Make: @MakeStingComic;
      Description: 'A comedy drum sting, ''ba-dum-tss'': two tom hits falling in pitch (~200 then ~150 Hz) 150 ' +
        'ms apart, then a splashy cymbal (noise around 7.5 kHz) decaying in ~0.3 s.';
      Use: 'right after a punchline (beat sting: comic)'),
    (Name: 'sting_sad'; Duration: 2.2; DurationLow: 1.2; DurationHigh: 5.0; Make: @MakeStingSad;
      Description: 'A ''sad trombone'' sting, ''wah wah wah waaah'': four muted brass notes falling by semitones ' +
        'from B-flat3 to G3, each opening and closing like a wah mute; the last one long, sagging ' +
        'and wobbling.';
      Use: 'a failure or a let-down, played for laughs (beat sting: sad)'),
    (Name: 'alarm'; Duration: 2.7; DurationLow: 0.9; DurationHigh: 12.0; Make: @MakeAlarm;
      Description: 'An alarm siren, ''hee-haw'': two buzzy tones, ~960 and ~780 Hz, alternating every 0.45 s ' +
        'for the whole length.';
      Use: 'an alarm going off (a stage''s alarm action plays it as a bed while it runs: foley), a ' +
        'warning'),
    (Name: 'crackle'; Duration: 1.5; DurationLow: 0.3; DurationHigh: 8.0; Make: @MakeCrackle;
      Description: 'Crackling energy: clusters of sharp electric snaps (bright, around 3-5 kHz) over a faint ' +
        '100 Hz buzz that flares with them.';
      Use: 'sparks, a short circuit, a rift or a force field crackling'),
    (Name: 'hum'; Duration: 3.0; DurationLow: 0.5; DurationHigh: 15.0; Make: @MakeHum;
      Description: 'A soft electronic hum: a 110 Hz tone with its harmonics and a second voice beating ' +
        'slowly against it, a faint ~3.5 kHz whine and air, fading in and out.';
      Use: 'a machine or a screen powering up, a lab or a spaceship (the hum bed holds it under a ' +
        'scene)'),
    (Name: 'drone'; Duration: 6.0; DurationLow: 1.5; DurationHigh: 20.0; Make: @MakeDrone;
      Description: 'A crystalline singing drone: a high glassy chord (C6 G6 C7 E7 G7) shimmering slowly, ' +
        'each note swelling in turn, over a deep rumble (noise under ~90 Hz and a 55 Hz hum); ' +
        'slow fades.';
      Use: 'awe, a magical or otherworldly place, a doorway to another world'),
    (Name: 'slam'; Duration: 0.8; DurationLow: 0.3; DurationHigh: 2.0; Make: @MakeSlam;
      Description: 'A steel shutter slamming down: a heavy low impact (~75 Hz falling), a metallic clang ' +
        'ringing ~0.3 s and a short rattle of slats.';
      Use: 'shutters or a metal door slamming (a stage''s shutters action plays it: foley), a heavy ' +
        'impact'));

function SynthSoundCount: integer;
begin
  Result := Length(csSounds);
end;

function SynthSoundAt(SoundPos: integer): TSynthSound;
begin
  if (SoundPos < 0) or (SoundPos > High(csSounds)) then
    raise ERangeError.CreateFmt('SynthSoundAt: no sound at %d (0 to %d).', [SoundPos, High(csSounds)]);
  Result := csSounds[SoundPos];
end;

function SynthSoundIndex(const Name: string): integer;
var
  SoundPos: integer;
begin
  for SoundPos := 0 to High(csSounds) do
    if csSounds[SoundPos].Name = Name then Exit(SoundPos);
  Result := -1;
end;

function SynthSoundNames: TStringArray;
var
  SoundPos: integer;
begin
  Result := nil;
  SetLength(Result, Length(csSounds));
  for SoundPos := 0 to High(csSounds) do Result[SoundPos] := csSounds[SoundPos].Name;
end;

function SynthUnknownSoundMessage(const Name: string): string;
var
  Names, Close: TStringArray;
  ClosePos: integer;
begin
  Names := SynthSoundNames;
  Result := 'unknown sound ' + SynthQuoted(Name);
  Close := SynthClosestNames(Name, Names, 2);
  if Length(Close) > 0 then
  begin
    Result := Result + '; did you mean ';
    for ClosePos := 0 to High(Close) do
    begin
      if ClosePos > 0 then Result := Result + ' or ';
      Result := Result + SynthQuoted(Close[ClosePos]);
    end;
    Result := Result + '?';
  end;
  Result := Result + ' (sounds: ' + SynthJoinNames(Names) + ')';
end;

function SynthSoundNamed(const Name: string): TSynthSound;
var
  SoundPos: integer;
begin
  SoundPos := SynthSoundIndex(Name);
  if SoundPos < 0 then raise ESynthSoundRefused.Create(SynthUnknownSoundMessage(Name));
  Result := csSounds[SoundPos];
end;

function SynthSoundSettings(const Sound: TSynthSound): TSynthSoundSettings;
begin
  Result[0].Name := 'duration';
  Result[0].UnitName := 's';
  // The original's words (config.SfxParams) without their pointer to the original's own command (`vidgen list-sfx`),
  // which this program does not have; here the ranges come with each sound.
  Result[0].Words := 'Seconds; default the sound''s own (each sound has a range).';
  Result[0].Default := Sound.Duration;
  Result[0].Low := Sound.DurationLow;
  Result[0].High := Sound.DurationHigh;
  Result[1].Name := 'pitch';
  Result[1].UnitName := 'semitones';
  Result[1].Words := 'Semitones up (positive) or down (negative); default 0.';
  Result[1].Default := csSynthSoundPitchDefault;
  Result[1].Low := csSynthSoundPitchLow;
  Result[1].High := csSynthSoundPitchHigh;
  Result[2].Name := 'intensity';
  Result[2].UnitName := '';
  Result[2].Words := '0 to 1: brighter and up to 3 dB louder towards 1, softer towards 0; default 0.5.';
  Result[2].Default := csSynthSoundIntensityDefault;
  Result[2].Low := csSynthSoundIntensityLow;
  Result[2].High := csSynthSoundIntensityHigh;
end;

function SynthSoundRefusal(const Sound: TSynthSound; Duration, Pitch, Intensity: Double; Seed: Int64): string;
var
  Settings: TSynthSoundSettings;
  Values: array[0..2] of Double;
  SettingPos: integer;
begin
  Result := '';
  Settings := SynthSoundSettings(Sound);
  Values[0] := Duration;
  Values[1] := Pitch;
  Values[2] := Intensity;
  for SettingPos := 0 to High(Settings) do
    if IsNan(Values[SettingPos]) or (Values[SettingPos] < Settings[SettingPos].Low) or
      (Values[SettingPos] > Settings[SettingPos].High) then
    begin
      // The duration in the original's words (SoundLibrary.problems; numbers by SynthNumberText, not :g); pitch and
      // intensity in ours (the original leaves them to pydantic's messages).
      if SettingPos = 0 then
        Exit(Format('%s lasts %s to %s s, got %s', [SynthQuoted(Sound.Name), SynthNumberText(Settings[0].Low),
          SynthNumberText(Settings[0].High), SynthNumberText(Duration)]));
      Result := Format('%s of %s is %s to %s', [Settings[SettingPos].Name, SynthQuoted(Sound.Name),
        SynthNumberText(Settings[SettingPos].Low), SynthNumberText(Settings[SettingPos].High)]);
      if Settings[SettingPos].UnitName <> '' then Result := Result + ' ' + Settings[SettingPos].UnitName;
      Exit(Result + ', got ' + SynthNumberText(Values[SettingPos]));
    end;
  if (Seed < 0) or (Seed > csSynthSoundSeedHigh) then
    Result := Format('seed of %s is a whole number from 0 to %d, got %d', [SynthQuoted(Sound.Name),
      csSynthSoundSeedHigh, Seed]);
end;

function SynthRenderSound(var Fft: TSynthFFT; const Name: string; Duration, Pitch, Intensity: Double;
  Seed: Int64): TSynthChannels;
var
  Sound: TSynthSound;
  Refusal: string;
  Input: TSynthSoundInput;
  FadeOut: Double;
  Raw: TSynthSignal;
begin
  Sound := SynthSoundNamed(Name);
  Refusal := SynthSoundRefusal(Sound, Duration, Pitch, Intensity, Seed);
  if Refusal <> '' then raise ESynthSoundRefused.Create(Refusal);
  Input.SampleCount := Max(Round(Duration * csSynthRate), csSynthSoundMinSamples);
  Input.Ratio := Power(2, Pitch / 12);
  Input.Intensity := Intensity;
  SynthRandomInit(Input.Rng, Format('sfx:%d:%s', [Seed, Sound.Name]));
  Raw := Sound.Make(Fft, Input);
  if Sound.Name = 'riser' then FadeOut := csRiserFadeOut else FadeOut := Min(csFinishFadeOut, Duration / 4);
  Result := nil;
  SetLength(Result, 1);
  Result[0] := SynthFinishSound(Fft, Raw, Intensity, csFinishFadeIn, FadeOut);
end;

end.
