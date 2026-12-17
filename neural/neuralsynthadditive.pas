(*
neuralsynthadditive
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

// Additive synthesis of Synth notes (the original's additive.py): slurred phrases
// (the pitch of a phrase over its samples and its tone from the tones of its notes,
// each giving way to the next over 30 ms), and the orchestral instruments' tools:
// one-period wave tables read along a phase, band noise, smoothing, a section's
// level evened out and the ear-weighted loudness of a set of harmonics.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthadditive;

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

const
  // No harmonic is made above this (Hz): room under the Nyquist frequency for vibrato and detune.
  csSynthHighestPartial = 16000.0;

type
  { A further note of a slurred phrase: its start in samples from the phrase's
    start, its pitch in semitones above the first note, its glide in samples;
    Sung: a choir note whose mark names its own Syllable and Vowel (setting numbers). }
  // Coded by Claude (AI).
  TSynthPhraseNote = record
    StartSample: integer;
    Semitones: Double;
    GlideSamples: integer;
    Sung: boolean;
    Syllable, Vowel: integer;
  end;
  TSynthPhrase = array of TSynthPhraseNote;

  // The tone of the note Semitones above the first over samples First..Last-1.
  TSynthPhraseVoice = function(Semitones: Double; First, Last: integer): TSynthSignal is nested;

  // Harmonic amplitudes, one row per table (harmonic h + 1 at index h).
  TSynthAmplitudeRows = array of TSynthSignal;

  { One period of sum(a[h] sin(2 pi (h + 1) x)) per row, Size samples each plus the
    first repeated at the end: row r starts at r * (Size + 1) in Samples. }
  // Coded by Claude (AI).
  TSynthWaveTables = record
    RowCount, Size: integer;
    Samples: TSynthSignal;
  end;

  // A resonance: centre in Hz, level in dB, width in octaves.
  // Coded by Claude (AI).
  TSynthFormant = record
    Hz, Db, Width: Double;
  end;

  // A player's gain on the left and the right side of a section.
  TSynthSides = array[0..1] of Double;

  { sin(2 pi (Cycles * n + Start)) for n = 0, 1, ...: a rotation per sample, exact at every
    1024th (a Sin per sample costs several times more). SynthSineStart, then SynthSineNext. }
  // Coded by Claude (AI).
  TSynthSineRun = record
    Cycles, Start, StepCos, StepSin, SinValue, CosValue: Double;
    Position: integer;
  end;

// 0 before Start, a raised-cosine rise over RiseLength samples, then 1 (Count samples).
function SynthRaisedCosine(Count, RiseLength: integer; Start: integer = 0): TSynthSignal;
// The pitch of a phrase of Count samples in semitones above its first note (a player Offset samples late).
function SynthPhrasePitch(Count: integer; const Phrase: TSynthPhrase; Offset: integer = 0): TSynthSignal;
// The tone of a phrase of Count samples from Voice, each note's tone cross-faded into the next's over 30 ms.
function SynthPhraseTone(Count: integer; const Phrase: TSynthPhrase; Offset: integer;
  Voice: TSynthPhraseVoice): TSynthSignal;

// How many harmonics of Hz lie at or under Limit Hz (at least 1).
function SynthHarmonicCount(Hz: Double; Limit: Double = csSynthHighestPartial): integer;
{ The wave tables of Amplitudes (rows of equal length), at least 2048 samples and 128
  per period of the highest harmonic; Phases (cycles per harmonic, nil: none) in every row. }
function SynthWaveTables(var Fft: TSynthFFT; const Amplitudes: TSynthAmplitudeRows;
  const Phases: TSynthSignal = nil): TSynthWaveTables;
// The tables at Phase (cycles), linear between samples and, for more than one row, between rows at Row.
function SynthTableSample(const Tables: TSynthWaveTables; Phase: Double; Row: Double = 0): Double;
// SynthTableSample over samples First..Last-1 of Phase and Row (Row nil: the first row only).
function SynthReadTables(const Tables: TSynthWaveTables; const Phase, Row: TSynthSignal;
  First, Last: integer): TSynthSignal;
// The phase in cycles of a tone of Hz per sample, from Start: Start + cumsum(Hz) / 48000.
function SynthPhaseCycles(const Hz: TSynthSignal; Start: Double = 0): TSynthSignal; overload;
// The same for a constant Hz over Count samples: Start + n * Hz / 48000.
function SynthPhaseCycles(Hz: Double; Count: integer; Start: Double = 0): TSynthSignal; overload;
// Count samples of normal noise in a band Width octaves around Center Hz, little above Lowpass; RMS 1.
function SynthBandNoise(var Fft: TSynthFFT; var Rng: TSynthRandom; Count: integer; Center, Width: Double;
  Lowpass: Double = csSynthHighestPartial): TSynthSignal;
// Power averaged twice over Length samples around each sample (a triangle window).
function SynthSmoothed(const Power: TSynthSignal; Length: integer): TSynthSignal;
{ Section (the players summed, any channels) with its slow level changes taken out: a gain
  of 0.4 to 2.5 brings its power, averaged over whole periods of Hz, to PlayersPower's. }
procedure SynthLevelled(var Section: TSynthChannels; const PlayersPower: TSynthSignal; Hz: Double);
// How loud harmonics of Hz with Amplitudes are together as the ear weighs them (their weighted RMS).
function SynthHarmonicsLoudness(const Amplitudes: TSynthSignal; Hz: Double): Double;
// numpy.interp of one point: Fp at X along the rising Xp, held at both ends.
function SynthInterp(X: Double; const Xp, Fp: array of Double): Double;
// numpy.linspace(First, Last, Count).
function SynthLinspace(First, Last: Double; Count: integer): TSynthSignal;
// X times Scale, as a new array.
function SynthScaled(const X: TSynthSignal; Scale: Double): TSynthSignal;
// A sine run at n = 0.
procedure SynthSineStart(out Run: TSynthSineRun; Cycles, Start: Double);
// The run's sine at its n, then n + 1.
function SynthSineNext(var Run: TSynthSineRun): Double; inline;
// Adds Depth * Envelope[n] * sin(2 pi (Cycles * n + Start)) to X[n] over Envelope's samples (nil: all of X, times 1).
procedure SynthAddSine(var X: TSynthSignal; Depth, Cycles, Start: Double; const Envelope: TSynthSignal = nil);

// A resonance of Hz, Db and Width (octaves).
function SynthFormant(Hz, Db, Width: Double): TSynthFormant;
// A bump of Db at the octave Centre, Width octaves wide (a Gaussian in octaves), at the octave Octave, in dB.
function SynthBumpDb(Octave, Centre, Db, Width: Double): Double; inline;
// What Formant adds at Hz, in dB (SynthBumpDb in octaves above 1 Hz).
function SynthFormantDb(Hz: Double; const Formant: TSynthFormant): Double;

// ----- a section of players (brass, strings, choir) -----

// The players' places across the stage: numpy.linspace(-1, 1, Count); [0] for one.
function SynthSectionSpread(Count: integer): TSynthSignal;
{ Each player's tuning in cents: Spread shuffled (a permutation drawn first) times Detune,
  plus a draw within +-Wobble per player. }
function SynthSectionCents(var Rng: TSynthRandom; const Spread: TSynthSignal; Detune, Wobble: Double): TSynthSignal;
{ Each of Count players' late start in samples: a draw in [0, Most) s each, less the earliest
  (Whole: each truncated to samples first). One player: 0, nothing drawn. }
function SynthSectionLate(var Rng: TSynthRandom; Count: integer; Most: Double; Whole: boolean): TSynthSignal;
// The two sides' gains of one of Count players at Place (-1 to 1), Width of the way out: equal power.
function SynthSectionSides(Place, Width: Double; Count: integer): TSynthSides;
// Mono added into Section's two channels by Sides, and its power on each side into SidesPower.
procedure SynthAddPlayer(var Section, SidesPower: TSynthChannels; const Mono: TSynthSignal; const Sides: TSynthSides);
// Half the sum of the two sides' powers: the players' power per channel.
function SynthPlayersPower(const SidesPower: TSynthChannels): TSynthSignal;
// Each side of Section levelled on its own (SynthLevelled) against half its SidesPower.
procedure SynthLevelledSides(var Section: TSynthChannels; const SidesPower: TSynthChannels; Hz: Double);
// Power smoothed over one period of Hz: SynthSmoothed over trunc(48000 / Hz) + 1 samples.
function SynthPeriodSmoothed(const Power: TSynthSignal; Hz: Double): TSynthSignal;

// ----- a player's pitch -----

// Count samples of cents: Base, and from Offset on Base - Scoop exp(-t / Seconds) (a scoop into the note).
function SynthScoopCents(Count, Offset: integer; Base, Scoop, Seconds: Double): TSynthSignal;
// A slow drift added to Cents: per depth a sine at a drawn Hz in [LowHz, HighHz) from a drawn phase (t from Offset).
procedure SynthAddDrift(var Cents: TSynthSignal; var Rng: TSynthRandom; const Depths: array of Double;
  LowHz, HighHz: Double; Offset: integer);
// A vibrato added to Cents: Depth cents at Speed Hz from Phase, grown in over Grows s after Delay s (t from Offset).
procedure SynthAddVibrato(var Cents: TSynthSignal; Depth, Speed, Delay, Grows, Phase: Double; Offset: integer);
// The phase in cycles, from Start, of Hz moved by Cents and with a Phrase by its pitch (a player Offset samples late).
function SynthPlayerPhase(Hz: Double; const Cents: TSynthSignal; const Phrase: TSynthPhrase; Offset: integer;
  Start: Double): TSynthSignal;
{ Cents' swing over RowCount wave tables: each table's offset in cents (the largest swing
  plus 1 either way) and the table row per sample. }
procedure SynthPitchRows(const Cents: TSynthSignal; RowCount: integer; out Offsets, Row: TSynthSignal);

implementation

const
  csJoinSeconds = 0.03;
  // The share of a glide that lies before the new note's step (Double: Trunc of its product must match).
  csGlideEarly: Double = 0.7;

type
  // One glide of a phrase: its first and last sample, the pitches it leaves and reaches.
  // Coded by Claude (AI).
  TSynthGlide = record
    First, Last: integer;
    Before, After: Double;
  end;
  TSynthGlides = array of TSynthGlide;

function SynthRaisedCosine(Count, RiseLength: integer; Start: integer): TSynthSignal;
var
  SamplePos: integer;
  Share: Double;
begin
  Result := nil;
  SetLength(Result, Max(Count, 0));
  for SamplePos := 0 to Count - 1 do
  begin
    Share := EnsureRange((SamplePos - Start) / Max(RiseLength, 1), 0.0, 1.0);
    // Before and after the rise the values are exactly 0 and 1: no cosine needed there.
    if Share = 0 then Result[SamplePos] := 0
    else if Share = 1 then Result[SamplePos] := 1
    else Result[SamplePos] := 0.5 - 0.5 * Cos(csSynthPi * Share);
  end;
end;

// The original's _glides: per further note the first and last sample of its glide and
// the pitches it leaves and reaches; a glide never begins before the one before it is over.
function Glides(Count: integer; const Phrase: TSynthPhrase; Offset: integer): TSynthGlides;
var
  NotePos, Join, Earliest: integer;
  Before: Double;
begin
  Join := SynthSampleCount(csJoinSeconds);
  Result := nil;
  SetLength(Result, Length(Phrase));
  Earliest := Join;
  Before := 0.0;
  for NotePos := 0 to High(Phrase) do
  begin
    Result[NotePos].First := Min(Max(Phrase[NotePos].StartSample + Offset - Trunc(csGlideEarly * Phrase[NotePos].GlideSamples),
      Earliest), Max(Count - 1, 0));
    Result[NotePos].Last := Min(Result[NotePos].First + Max(Phrase[NotePos].GlideSamples, 1), Count);
    Result[NotePos].Before := Before;
    Result[NotePos].After := Phrase[NotePos].Semitones;
    Earliest := Result[NotePos].Last + 2 * Join;
    Before := Phrase[NotePos].Semitones;
  end;
end;

function SynthPhrasePitch(Count: integer; const Phrase: TSynthPhrase; Offset: integer): TSynthSignal;
var
  Moves: TSynthGlides;
  Rise: TSynthSignal;
  GlidePos, SamplePos, GlideLength: integer;
begin
  Result := nil; // a managed result may arrive holding the caller's old array
  SetLength(Result, Max(Count, 0));
  Moves := Glides(Count, Phrase, Offset);
  for GlidePos := 0 to High(Moves) do
    with Moves[GlidePos] do
    begin
      GlideLength := Last - First;
      Rise := SynthRaisedCosine(GlideLength, GlideLength);
      for SamplePos := First to Last - 1 do
        Result[SamplePos] := Before + (After - Before) * Rise[SamplePos - First];
      for SamplePos := Max(Last, 0) to Count - 1 do
        Result[SamplePos] := After;
    end;
end;

function SynthPhraseTone(Count: integer; const Phrase: TSynthPhrase; Offset: integer;
  Voice: TSynthPhraseVoice): TSynthSignal;
var
  Moves: TSynthGlides;
  WindowFirst, WindowLast: array of integer;
  Weight, Fade, Tone: TSynthSignal;
  Join, MovePos, NotePos, First, Last, SamplePos, FadeLength, WeightLength: integer;
  Semitones: Double;
begin
  Result := nil; // a managed result may arrive holding the caller's old array
  SetLength(Result, Max(Count, 0));
  Join := SynthSampleCount(csJoinSeconds);
  Moves := Glides(Count, Phrase, Offset);
  SetLength(WindowFirst, Length(Moves));
  SetLength(WindowLast, Length(Moves));
  // Before a glide upwards, after a glide downwards: the higher note sounds while the pitch moves.
  for MovePos := 0 to High(Moves) do
    if Moves[MovePos].After > Moves[MovePos].Before then
    begin
      WindowFirst[MovePos] := Max(Moves[MovePos].First - Join, 0);
      WindowLast[MovePos] := Moves[MovePos].First;
    end
    else
    begin
      WindowFirst[MovePos] := Moves[MovePos].Last;
      WindowLast[MovePos] := Min(Moves[MovePos].Last + Join, Count);
    end;
  for NotePos := 0 to Length(Phrase) do
  begin
    if NotePos = 0 then Semitones := 0.0 else Semitones := Phrase[NotePos - 1].Semitones;
    if NotePos > 0 then First := WindowFirst[NotePos - 1] else First := 0;
    if NotePos < Length(Moves) then Last := WindowLast[NotePos] else Last := Count;
    if Last <= First then Continue;
    WeightLength := Last - First;
    SetLength(Weight, WeightLength);
    for SamplePos := 0 to WeightLength - 1 do Weight[SamplePos] := 1.0;
    if NotePos > 0 then
    begin
      FadeLength := Min(WindowLast[NotePos - 1] - First, WeightLength);
      Fade := SynthRaisedCosine(FadeLength, FadeLength);
      for SamplePos := 0 to FadeLength - 1 do Weight[SamplePos] := Fade[SamplePos];
    end;
    if NotePos < Length(Moves) then
    begin
      FadeLength := Min(Last - WindowFirst[NotePos], WeightLength);
      Fade := SynthRaisedCosine(FadeLength, FadeLength);
      for SamplePos := 0 to FadeLength - 1 do
        Weight[WeightLength - FadeLength + SamplePos] := Weight[WeightLength - FadeLength + SamplePos] * (1 - Fade[SamplePos]);
    end;
    Tone := Voice(Semitones, First, Last);
    for SamplePos := 0 to WeightLength - 1 do
      Result[First + SamplePos] := Result[First + SamplePos] + Weight[SamplePos] * Tone[SamplePos];
  end;
end;

function SynthHarmonicCount(Hz: Double; Limit: Double): integer;
begin
  Result := Max(Trunc(Limit / Hz), 1);
end;

function SynthWaveTables(var Fft: TSynthFFT; const Amplitudes: TSynthAmplitudeRows;
  const Phases: TSynthSignal): TSynthWaveTables;
const
  csSamplesPerCycle = 128;
var
  Re, Im, Table: TSynthSignal;
  RowPos, HarmonicPos, Count, SamplePos, Start: integer;
  Scale: Double;
begin
  Count := Length(Amplitudes[0]);
  Result.RowCount := Length(Amplitudes);
  Result.Size := 1;
  while Result.Size < Count * csSamplesPerCycle do Result.Size := Result.Size * 2;
  Result.Size := Max(Result.Size, 2048);
  Result.Samples := nil;
  SetLength(Result.Samples, Result.RowCount * (Result.Size + 1));
  for RowPos := 0 to Result.RowCount - 1 do
  begin
    Re := nil;
    Im := nil;
    SetLength(Re, Result.Size div 2 + 1);
    SetLength(Im, Result.Size div 2 + 1);
    for HarmonicPos := 0 to Count - 1 do
    begin
      Scale := 0.5 * Result.Size * Amplitudes[RowPos][HarmonicPos];
      if Phases <> nil then
      begin
        Re[HarmonicPos + 1] := Scale * Sin(2 * csSynthPi * Phases[HarmonicPos]);
        Im[HarmonicPos + 1] := -Scale * Cos(2 * csSynthPi * Phases[HarmonicPos]);
      end
      else
        Im[HarmonicPos + 1] := -Scale;
    end;
    Table := SynthInverseRealFFT(Fft, Re, Im, Result.Size);
    Start := RowPos * (Result.Size + 1);
    for SamplePos := 0 to Result.Size - 1 do Result.Samples[Start + SamplePos] := Table[SamplePos];
    Result.Samples[Start + Result.Size] := Table[0];
  end;
end;

function SynthTableSample(const Tables: TSynthWaveTables; Phase: Double; Row: Double): Double;
var
  X, High: Double;
  SamplePos, RowPos: integer;
begin
  X := (Phase - Floor(Phase)) * Tables.Size;
  SamplePos := Min(Trunc(X), Tables.Size - 1);
  X := X - SamplePos;
  RowPos := EnsureRange(Trunc(Row), 0, Max(Tables.RowCount - 2, 0));
  SamplePos := SamplePos + RowPos * (Tables.Size + 1);
  Result := Tables.Samples[SamplePos] + (Tables.Samples[SamplePos + 1] - Tables.Samples[SamplePos]) * X;
  if Tables.RowCount = 1 then Exit;
  SamplePos := SamplePos + Tables.Size + 1;
  High := Tables.Samples[SamplePos] + (Tables.Samples[SamplePos + 1] - Tables.Samples[SamplePos]) * X;
  Result := Result + (High - Result) * (Row - RowPos);
end;

function SynthReadTables(const Tables: TSynthWaveTables; const Phase, Row: TSynthSignal;
  First, Last: integer): TSynthSignal;
var
  SamplePos: integer;
begin
  Result := nil;
  SetLength(Result, Max(Last - First, 0));
  if Row = nil then
    for SamplePos := First to Last - 1 do Result[SamplePos - First] := SynthTableSample(Tables, Phase[SamplePos])
  else
    for SamplePos := First to Last - 1 do
      Result[SamplePos - First] := SynthTableSample(Tables, Phase[SamplePos], Row[SamplePos]);
end;

function SynthPhaseCycles(const Hz: TSynthSignal; Start: Double): TSynthSignal;
var
  SamplePos: integer;
  Total: Double;
begin
  Result := nil;
  SetLength(Result, Length(Hz));
  Total := 0;
  for SamplePos := 0 to High(Hz) do
  begin
    Total := Total + Hz[SamplePos];
    Result[SamplePos] := Start + Total / csSynthRate;
  end;
end;

function SynthPhaseCycles(Hz: Double; Count: integer; Start: Double): TSynthSignal;
var
  SamplePos: integer;
  Step: Double;
begin
  Result := nil;
  SetLength(Result, Max(Count, 0));
  Step := Hz / csSynthRate;
  for SamplePos := 0 to Count - 1 do Result[SamplePos] := Start + SamplePos * Step;
end;

function SynthBandNoise(var Fft: TSynthFFT; var Rng: TSynthRandom; Count: integer; Center, Width: Double;
  Lowpass: Double): TSynthSignal;

  function NoiseGain(Hz: Double): Double;
  begin
    Result := SynthBandGain(Hz, Center, Width) * SynthLowpassGain(Hz, Lowpass, 4);
  end;

var
  Rms: Double;
  SamplePos: integer;
begin
  Result := SynthFiltered(Fft, SynthRandomNormals(Rng, Count), @NoiseGain);
  Rms := Max(SynthRms(Result), 1e-12);
  for SamplePos := 0 to High(Result) do Result[SamplePos] := Result[SamplePos] / Rms;
end;

function SynthSmoothed(const Power: TSynthSignal; Length: integer): TSynthSignal;
var
  Total, Source: TSynthSignal;
  Pass, SamplePos, Count: integer;
begin
  Count := System.Length(Power);
  Source := Copy(Power);
  SetLength(Total, Count + 1);
  Result := nil;
  SetLength(Result, Count);
  for Pass := 1 to 2 do
  begin
    Total[0] := 0;
    for SamplePos := 0 to Count - 1 do Total[SamplePos + 1] := Total[SamplePos] + Source[SamplePos];
    for SamplePos := 0 to Count - 1 do
      Result[SamplePos] := (Total[Min(SamplePos + Length div 2 + 1, Count)] - Total[Max(SamplePos - Length div 2, 0)]) / Length;
    Source := Copy(Result);
  end;
end;

procedure SynthLevelled(var Section: TSynthChannels; const PlayersPower: TSynthSignal; Hz: Double);
var
  Period, PowerFloor, Gain: Double;
  Window, SamplePos, ChannelPos: integer;
  Wanted, Measured: TSynthSignal;
begin
  Period := csSynthRate / Hz;
  Window := Max(Round(Period * Ceil(0.05 * csSynthRate / Period)), 1);
  Wanted := SynthSmoothed(PlayersPower, Window);
  SetLength(Measured, Length(PlayersPower));
  for SamplePos := 0 to High(Measured) do
  begin
    Measured[SamplePos] := 0;
    for ChannelPos := 0 to High(Section) do Measured[SamplePos] := Measured[SamplePos] + Sqr(Section[ChannelPos][SamplePos]);
    Measured[SamplePos] := 0.5 * Measured[SamplePos];
  end;
  Measured := SynthSmoothed(Measured, Window);
  PowerFloor := 1e-30;
  for SamplePos := 0 to High(Wanted) do PowerFloor := Max(PowerFloor, Wanted[SamplePos]);
  PowerFloor := 1e-9 * PowerFloor;
  for SamplePos := 0 to High(Measured) do
  begin
    Gain := EnsureRange(Sqrt((Wanted[SamplePos] + PowerFloor) / (Measured[SamplePos] + PowerFloor)), 0.4, 2.5);
    for ChannelPos := 0 to High(Section) do Section[ChannelPos][SamplePos] := Section[ChannelPos][SamplePos] * Gain;
  end;
end;

function SynthHarmonicsLoudness(const Amplitudes: TSynthSignal; Hz: Double): Double;
var
  HarmonicPos: integer;
  PartialHz, Weight, Total: Double;
begin
  Total := 0;
  for HarmonicPos := 0 to High(Amplitudes) do
  begin
    PartialHz := Hz * (HarmonicPos + 1);
    Weight := Power(10, 0.2 / (1 + Sqr(1500.0 / PartialHz))) / (1 + Sqr(38.0 / PartialHz));
    Total := Total + Sqr(Amplitudes[HarmonicPos] * Weight);
  end;
  Result := Sqrt(0.5 * Total) + 1e-30;
end;

function SynthInterp(X: Double; const Xp, Fp: array of Double): Double;
var
  Low, High, Middle: integer;
begin
  if X <= Xp[0] then Exit(Fp[0]);
  if X >= Xp[System.High(Xp)] then Exit(Fp[System.High(Fp)]);
  Low := 0;
  High := System.High(Xp);
  while High - Low > 1 do
  begin
    Middle := (Low + High) div 2;
    if Xp[Middle] <= X then Low := Middle else High := Middle;
  end;
  Result := Fp[Low] + (Fp[High] - Fp[Low]) * (X - Xp[Low]) / (Xp[High] - Xp[Low]);
end;

function SynthLinspace(First, Last: Double; Count: integer): TSynthSignal;
var
  Pos: integer;
  Step: Double;
begin
  Result := nil;
  SetLength(Result, Max(Count, 0));
  if Count = 1 then Result[0] := First;
  if Count < 2 then Exit;
  Step := (Last - First) / (Count - 1);
  for Pos := 0 to Count - 1 do Result[Pos] := Pos * Step + First;
  Result[Count - 1] := Last;
end;

function SynthScaled(const X: TSynthSignal; Scale: Double): TSynthSignal;
var
  SamplePos: integer;
begin
  Result := nil;
  SetLength(Result, Length(X));
  for SamplePos := 0 to High(X) do Result[SamplePos] := X[SamplePos] * Scale;
end;

procedure SynthSineStart(out Run: TSynthSineRun; Cycles, Start: Double);
begin
  Run.Cycles := Cycles;
  Run.Start := Start;
  Run.StepCos := Cos(2 * csSynthPi * Cycles);
  Run.StepSin := Sin(2 * csSynthPi * Cycles);
  Run.SinValue := 0;
  Run.CosValue := 1;
  Run.Position := 0;
end;

function SynthSineNext(var Run: TSynthSineRun): Double;
const
  csAnchor = 1024;
var
  Next: Double;
begin
  if Run.Position mod csAnchor = 0 then
  begin
    Run.SinValue := Sin(2 * csSynthPi * (Run.Cycles * Run.Position + Run.Start));
    Run.CosValue := Cos(2 * csSynthPi * (Run.Cycles * Run.Position + Run.Start));
  end;
  Result := Run.SinValue;
  Next := Run.SinValue * Run.StepCos + Run.CosValue * Run.StepSin;
  Run.CosValue := Run.CosValue * Run.StepCos - Run.SinValue * Run.StepSin;
  Run.SinValue := Next;
  Inc(Run.Position);
end;

procedure SynthAddSine(var X: TSynthSignal; Depth, Cycles, Start: Double; const Envelope: TSynthSignal);
var
  SamplePos: integer;
  Run: TSynthSineRun;
begin
  SynthSineStart(Run, Cycles, Start);
  if Envelope = nil then
    for SamplePos := 0 to High(X) do X[SamplePos] := X[SamplePos] + Depth * SynthSineNext(Run)
  else
    for SamplePos := 0 to Min(Length(Envelope), Length(X)) - 1 do
      X[SamplePos] := X[SamplePos] + Depth * Envelope[SamplePos] * SynthSineNext(Run);
end;

function SynthFormant(Hz, Db, Width: Double): TSynthFormant;
begin
  Result.Hz := Hz;
  Result.Db := Db;
  Result.Width := Width;
end;

function SynthBumpDb(Octave, Centre, Db, Width: Double): Double;
begin
  Result := Db * Exp(-0.5 * Sqr((Octave - Centre) / Width));
end;

function SynthFormantDb(Hz: Double; const Formant: TSynthFormant): Double;
begin
  Result := SynthBumpDb(Log2(Hz), Log2(Formant.Hz), Formant.Db, Formant.Width);
end;

function SynthSectionSpread(Count: integer): TSynthSignal;
begin
  if Count > 1 then Result := SynthLinspace(-1.0, 1.0, Count) else Result := SynthLinspace(0.0, 0.0, 1);
end;

function SynthSectionCents(var Rng: TSynthRandom; const Spread: TSynthSignal; Detune, Wobble: Double): TSynthSignal;
var
  PlayerPos: integer;
begin
  Result := SynthRandomPermutation(Rng, Spread);
  for PlayerPos := 0 to High(Result) do
    Result[PlayerPos] := Result[PlayerPos] * Detune + SynthRandomUniform(Rng, -Wobble, Wobble);
end;

function SynthSectionLate(var Rng: TSynthRandom; Count: integer; Most: Double; Whole: boolean): TSynthSignal;
var
  PlayerPos: integer;
  Earliest: Double;
begin
  Result := nil;
  SetLength(Result, Count);
  if Count <= 1 then Exit;
  for PlayerPos := 0 to Count - 1 do
  begin
    Result[PlayerPos] := SynthRandomUniform(Rng, 0.0, Most) * csSynthRate;
    if Whole then Result[PlayerPos] := Trunc(Result[PlayerPos]);
  end;
  Earliest := Infinity;
  for PlayerPos := 0 to Count - 1 do Earliest := Min(Earliest, Result[PlayerPos]);
  for PlayerPos := 0 to Count - 1 do Result[PlayerPos] := Result[PlayerPos] - Earliest;
end;

function SynthSectionSides(Place, Width: Double; Count: integer): TSynthSides;
var
  Angle: Double;
begin
  Angle := (Width * Place + 1) * csSynthPi / 4;
  Result[0] := Sqrt(2 / Count) * Cos(Angle);
  Result[1] := Sqrt(2 / Count) * Sin(Angle);
end;

procedure SynthAddPlayer(var Section, SidesPower: TSynthChannels; const Mono: TSynthSignal; const Sides: TSynthSides);
var
  ChannelPos, SamplePos: integer;
begin
  for ChannelPos := 0 to 1 do
    for SamplePos := 0 to High(Mono) do
    begin
      Section[ChannelPos][SamplePos] := Section[ChannelPos][SamplePos] + Mono[SamplePos] * Sides[ChannelPos];
      SidesPower[ChannelPos][SamplePos] := SidesPower[ChannelPos][SamplePos] + Sqr(Mono[SamplePos]) * Sqr(Sides[ChannelPos]);
    end;
end;

function SynthPlayersPower(const SidesPower: TSynthChannels): TSynthSignal;
var
  SamplePos: integer;
begin
  Result := nil;
  SetLength(Result, Length(SidesPower[0]));
  for SamplePos := 0 to High(Result) do Result[SamplePos] := 0.5 * (SidesPower[0][SamplePos] + SidesPower[1][SamplePos]);
end;

procedure SynthLevelledSides(var Section: TSynthChannels; const SidesPower: TSynthChannels; Hz: Double);
var
  Side: TSynthChannels;
  ChannelPos: integer;
begin
  Side := nil;
  SetLength(Side, 1);
  for ChannelPos := 0 to 1 do
  begin
    Side[0] := Section[ChannelPos];
    SynthLevelled(Side, SynthScaled(SidesPower[ChannelPos], 0.5), Hz);
    Section[ChannelPos] := Side[0];
  end;
end;

function SynthPeriodSmoothed(const Power: TSynthSignal; Hz: Double): TSynthSignal;
begin
  Result := SynthSmoothed(Power, Trunc(csSynthRate / Hz) + 1);
end;

function SynthScoopCents(Count, Offset: integer; Base, Scoop, Seconds: Double): TSynthSignal;
var
  SamplePos: integer;
  Time: Double;
begin
  Result := nil;
  SetLength(Result, Max(Count, 0));
  for SamplePos := 0 to Count - 1 do
  begin
    Time := (SamplePos - Offset) / csSynthRate;
    if Time >= 0 then Result[SamplePos] := Base - Scoop * Exp(-Time / Seconds)
    else Result[SamplePos] := Base;
  end;
end;

procedure SynthAddDrift(var Cents: TSynthSignal; var Rng: TSynthRandom; const Depths: array of Double;
  LowHz, HighHz: Double; Offset: integer);
var
  DepthPos: integer;
  DriftHz, DriftPhase: Double;
begin
  for DepthPos := 0 to High(Depths) do
  begin
    DriftHz := SynthRandomUniform(Rng, LowHz, HighHz);
    DriftPhase := SynthRandomUniform(Rng);
    SynthAddSine(Cents, Depths[DepthPos], DriftHz / csSynthRate, DriftPhase - DriftHz * Offset / csSynthRate);
  end;
end;

procedure SynthAddVibrato(var Cents: TSynthSignal; Depth, Speed, Delay, Grows, Phase: Double; Offset: integer);
var
  SamplePos: integer;
  Grown: TSynthSignal;
begin
  Grown := nil;
  SetLength(Grown, Length(Cents));
  for SamplePos := 0 to High(Cents) do
    Grown[SamplePos] := EnsureRange(((SamplePos - Offset) / csSynthRate - Delay) / Grows, 0.0, 1.0);
  SynthAddSine(Cents, Depth, Speed / csSynthRate, Phase - Speed * Offset / csSynthRate, Grown);
end;

function SynthPlayerPhase(Hz: Double; const Cents: TSynthSignal; const Phrase: TSynthPhrase; Offset: integer;
  Start: Double): TSynthSignal;
var
  Pitch, ToneHz: TSynthSignal;
  SamplePos: integer;
begin
  Pitch := nil;
  if Length(Phrase) > 0 then Pitch := SynthPhrasePitch(Length(Cents), Phrase, Offset);
  ToneHz := nil;
  SetLength(ToneHz, Length(Cents));
  for SamplePos := 0 to High(Cents) do
    if Length(Phrase) > 0 then ToneHz[SamplePos] := Hz * Power(2, Cents[SamplePos] / 1200 + Pitch[SamplePos] / 12)
    else ToneHz[SamplePos] := Hz * Power(2, Cents[SamplePos] / 1200);
  Result := SynthPhaseCycles(ToneHz, Start);
end;

procedure SynthPitchRows(const Cents: TSynthSignal; RowCount: integer; out Offsets, Row: TSynthSignal);
var
  Span: Double;
  SamplePos: integer;
begin
  Span := 0;
  for SamplePos := 0 to High(Cents) do Span := Max(Span, Abs(Cents[SamplePos]));
  Span := Span + 1.0;
  Offsets := SynthLinspace(-Span, Span, RowCount);
  Row := nil;
  SetLength(Row, Length(Cents));
  for SamplePos := 0 to High(Cents) do Row[SamplePos] := (Cents[SamplePos] + Span) * ((RowCount - 1) / (2 * Span));
end;

end.
