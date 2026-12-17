(*
neuralsynthstrings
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

// Bowed strings of Synth scores (the original's strings.py): violins, violas,
// cellos and double basses, a section or a solo, with four strokes (sustain,
// spiccato, tremolo, pizzicato). A bowed string is a sawtooth whose tilt follows
// the bow's place; the body has resonances fixed in frequency and a ragged
// response between them (each player's instrument its own piece of wood, made at
// start-up: 4 bodies x 12 players x 40 resonances, about 46 KB, read-only); the bow
// adds rosin noise in step with the string and a bite. No cache, no other state.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthstrings;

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

const
  // The strokes, in the order of the stroke setting's numbers.
  csSynthStrokes: array[0..3] of string = ('sustain', 'spiccato', 'tremolo', 'pizzicato');
  csSynthSustain = 0;
  csSynthSpiccato = 1;
  csSynthTremolo = 2;
  csSynthPizzicato = 3;
  // The most players a string section has (the players setting's top).
  csSynthMostStringPlayers = 12;

type
  TSynthStringKind = (sskViolin, sskViola, sskCello, sskBass);

  { The settings a string note reads (the instrument table's, by name): Stroke is the
    stroke setting's number; Players 1 is a solo (mono). }
  // Coded by Claude (AI).
  TSynthStringSettings = record
    Stroke: integer;
    Players, Attack, Brightness, Vibrato, VibratoSpeed, VibratoDelay, Accent, Length, Speed: Double;
    Decay, Bow, Mute, Detune, Ring: Double;
  end;

{ The harmonic amplitudes of a bowed string of Kind at Hz before the body: a sawtooth for
  Brightness 0.5, darker towards 0 (sul tasto), thinner and glassier towards 1 (ponticello). }
function SynthBowedHarmonics(Kind: TSynthStringKind; Hz, Brightness: Double): TSynthSignal;
// A plucked string's harmonic amplitudes before the body (plucked a sixth of the way along).
function SynthPluckedHarmonics(Kind: TSynthStringKind; Hz, Brightness, Accent: Double): TSynthSignal;
{ A string note of SampleCount samples (its last Ring s the release): mono for one player,
  stereo for a section; Phrase (sustain and tremolo only): the notes slurred to it. }
function SynthStringNote(var Fft: TSynthFFT; Kind: TSynthStringKind; Hz: Double; SampleCount: integer;
  const Settings: TSynthStringSettings; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;

implementation

const
  csBodyNames: array[TSynthStringKind] of string = ('violin', 'viola', 'cello', 'bass');
  csVibratoDefaultHz = 5.8;
  csVibratoGrows = 0.35;
  csPitchRows = 5;
  // An attack at or under this many seconds bites: a short accent and a scratch at its start.
  csBitten = 0.15;
  csWoodPeaks = 40;
  csRosin = 0.035;
  csScratch = 0.22;
  csThump = 0.3;
  csSpiccatoLevel = 1.3;
  csPizzicatoLevel = 1.8;
  csRingTimes: array[0..13] of Double = (0.0, 0.05, 0.12, 0.25, 0.45, 0.7, 1.0, 1.4, 1.9, 2.6, 3.5, 4.6, 6.0, 8.0);
  csViolinTop = 4600.0;
  csCurvePoints = 4096;
  csHissPoints = 8192;
  csStartSeconds: Double = 0.002;
  csContactRise: Double = 0.004;
  csSpiccatoApart: Double = 0.006;
  csPizzicatoApart: Double = 0.012;
  csHeldApartMost: Double = 0.03;
  csStepSeconds: Double = 0.02;

type
  // One instrument's box: lowest resonance, the air and plate resonances and last the bridge hill, roll-off, slowness.
  // Coded by Claude (AI).
  TStringBody = record
    Air: Double;
    Formants: array[0..5] of TSynthFormant;
    Top, Slow: Double;
  end;

  // The narrow resonances of one player's instrument: octaves above 1 Hz, dB, widths.
  // Coded by Claude (AI).
  TWood = record
    Octaves, Levels, Widths: array[0..csWoodPeaks - 1] of Double;
  end;

  // The body's response in dB on a grid of octaves (for filtering noise).
  // Coded by Claude (AI).
  TBodyCurve = record
    Octaves, Db: TSynthSignal;
  end;

  // A short stroke's harmonics as they change with the time since its start: a row per time.
  // Coded by Claude (AI).
  TRinging = record
    Times: TSynthSignal;
    Spectra: TSynthAmplitudeRows;
  end;

var
  // Every player's instrument, the same piece of wood for every note (filled at start-up).
  Woods: array[TSynthStringKind, 0..csSynthMostStringPlayers - 1] of TWood;

function Body(Kind: TSynthStringKind): TStringBody;

  procedure Fill(var Made: TStringBody; Air: Double; const Values: array of Double; Top, Slow: Double);
  var
    FormantPos: integer;
  begin
    Made.Air := Air;
    for FormantPos := 0 to 5 do
    begin
      Made.Formants[FormantPos].Hz := Values[3 * FormantPos];
      Made.Formants[FormantPos].Db := Values[3 * FormantPos + 1];
      Made.Formants[FormantPos].Width := Values[3 * FormantPos + 2];
    end;
    Made.Top := Top;
    Made.Slow := Slow;
  end;

begin
  Result := Default(TStringBody);
  case Kind of
    sskViolin: Fill(Result, 275.0, [275.0, 5.0, 0.11, 460.0, 5.0, 0.11, 550.0, 4.5, 0.11, 1000.0, 2.0, 0.3,
      1550.0, -3.0, 0.22, 2700.0, 7.0, 0.36], 4600.0, 1.0);
    sskViola: Fill(Result, 225.0, [225.0, 5.0, 0.12, 375.0, 4.5, 0.12, 490.0, 4.0, 0.13, 880.0, 2.5, 0.3,
      1350.0, -3.0, 0.22, 2200.0, 5.5, 0.4], 3900.0, 1.15);
    sskCello: Fill(Result, 98.0, [98.0, 5.0, 0.13, 178.0, 5.0, 0.13, 285.0, 4.0, 0.14, 520.0, 2.5, 0.3,
      850.0, -3.0, 0.22, 1400.0, 5.5, 0.42], 3000.0, 1.5);
  else
    Fill(Result, 60.0, [60.0, 5.0, 0.14, 106.0, 5.0, 0.14, 172.0, 4.0, 0.15, 340.0, 2.5, 0.3,
      520.0, -2.5, 0.22, 820.0, 5.0, 0.45], 2100.0, 2.0);
  end;
end;

procedure MakeWoods;
var
  Kind: TSynthStringKind;
  Player, PeakPos, OtherPos: integer;
  Rng: TSynthRandom;
  Made: TStringBody;
  Held: Double;
begin
  for Kind := Low(TSynthStringKind) to High(TSynthStringKind) do
  begin
    Made := Body(Kind);
    for Player := 0 to csSynthMostStringPlayers - 1 do
    begin
      SynthRandomInit(Rng, 'wood:' + csBodyNames[Kind] + ':' + IntToStr(Player));
      for PeakPos := 0 to csWoodPeaks - 1 do
        Woods[Kind, Player].Octaves[PeakPos] := SynthRandomUniform(Rng, Log2(1.2 * Made.Air), Log2(1.9 * Made.Top));
      // Sorted (numpy.sort), insertion sort.
      for PeakPos := 1 to csWoodPeaks - 1 do
      begin
        Held := Woods[Kind, Player].Octaves[PeakPos];
        OtherPos := PeakPos - 1;
        while (OtherPos >= 0) and (Woods[Kind, Player].Octaves[OtherPos] > Held) do
        begin
          Woods[Kind, Player].Octaves[OtherPos + 1] := Woods[Kind, Player].Octaves[OtherPos];
          Dec(OtherPos);
        end;
        Woods[Kind, Player].Octaves[OtherPos + 1] := Held;
      end;
      for PeakPos := 0 to csWoodPeaks - 1 do Woods[Kind, Player].Levels[PeakPos] := SynthRandomUniform(Rng, -5.0, 5.0);
      for PeakPos := 0 to csWoodPeaks - 1 do Woods[Kind, Player].Widths[PeakPos] := SynthRandomUniform(Rng, 0.03, 0.07);
    end;
  end;
end;

{ What the body of player Player's instrument (0 to csSynthMostStringPlayers - 1: the unit's
  callers keep it there) does to a partial at Hz, in dB (Mute 0 to 1). }
function BodyDb(Kind: TSynthStringKind; Hz: Double; Player: integer; Mute: Double): Double;
var
  Made: TStringBody;
  Octave, Hill: Double;
  FormantPos, PeakPos: integer;
begin
  Made := Body(Kind);
  Result := -10 * Log10(1 + Power(0.92 * Made.Air / Hz, 4)) - 10 * Log10(1 + Power(Hz / Made.Top, 4));
  Octave := Log2(Hz);
  for FormantPos := 0 to 5 do
    Result := Result + SynthBumpDb(Octave, Log2(Made.Formants[FormantPos].Hz), Made.Formants[FormantPos].Db,
      Made.Formants[FormantPos].Width);
  with Woods[Kind, Player] do
    for PeakPos := 0 to csWoodPeaks - 1 do
      Result := Result + SynthBumpDb(Octave, Octaves[PeakPos], Levels[PeakPos], Widths[PeakPos]);
  if Mute > 0 then
  begin
    // A mute on the bridge: the bridge hill gone, a small hump under it, the highs down.
    Hill := Made.Formants[5].Hz;
    Result := Result + Mute * (-SynthBumpDb(Octave, Log2(Hill), Made.Formants[5].Db, Made.Formants[5].Width) +
      SynthBumpDb(Octave, Log2(0.55 * Hill), 3, 0.3) - 9 / (1 + Power(0.8 * Hill / Hz, 4)) - 1.5);
  end;
end;

// The fade of the last harmonics of a note of Hz (nothing near the Nyquist frequency).
function PartialFade(Hz: Double; Number: integer): Double;
begin
  Result := EnsureRange((16000.0 - Hz * 1.04 * Number) / 2000.0, 0.0, 1.0);
end;

function PartialCount(Hz: Double): integer;
begin
  Result := SynthHarmonicCount(Hz * 1.04);
end;

function SynthBowedHarmonics(Kind: TSynthStringKind; Hz, Brightness: Double): TSynthSignal;
var
  Bright, Corner, Tilt: Double;
  HarmonicPos, Number: integer;
begin
  Bright := EnsureRange(Brightness, 0.0, 1.0);
  Corner := 3200.0 * (Body(Kind).Top / csViolinTop) * Power(2, 3.2 * (Bright - 0.5));
  if Bright < 0.5 then Tilt := 2.2 else Tilt := 1.4;
  Result := nil;
  SetLength(Result, PartialCount(Hz));
  for HarmonicPos := 0 to High(Result) do
  begin
    Number := HarmonicPos + 1;
    Result[HarmonicPos] := Power(Number, -(1.0 + Tilt * (0.5 - Bright))) / Sqrt(1 + Sqr(Hz * Number / Corner)) *
      (1 - 0.7 * Max(2 * Bright - 1, 0.0) / Sqr(Number)) * PartialFade(Hz, Number);
  end;
end;

function SynthPluckedHarmonics(Kind: TSynthStringKind; Hz, Brightness, Accent: Double): TSynthSignal;
var
  Bright, Corner, Place: Double;
  HarmonicPos, Number: integer;
begin
  Bright := EnsureRange(Brightness, 0.0, 1.0);
  Place := 0.25 - 0.15 * Bright;
  Corner := 2400.0 * (Body(Kind).Top / csViolinTop) * Power(2, 2.0 * (Bright - 0.5) + 0.5 * (Accent - 1.0));
  Result := nil;
  SetLength(Result, PartialCount(Hz));
  for HarmonicPos := 0 to High(Result) do
  begin
    Number := HarmonicPos + 1;
    Result[HarmonicPos] := Sqrt(Sqr(Sin(csSynthPi * Number * Place)) + 0.02) / Number /
      Sqrt(1 + Sqr(Hz * Number / Corner)) * PartialFade(Hz, Number);
  end;
end;

// Amplitudes times the body's gain at the harmonics of Hz (each Cents off the note).
function ThroughBody(Kind: TSynthStringKind; const Amplitudes: TSynthSignal; Hz, Cents: Double; Player: integer;
  Mute: Double): TSynthSignal;
var
  HarmonicPos: integer;
  Shifted: Double;
begin
  Result := nil;
  SetLength(Result, Length(Amplitudes));
  Shifted := Hz * Power(2, Cents / 1200);
  for HarmonicPos := 0 to High(Amplitudes) do
    Result[HarmonicPos] := Amplitudes[HarmonicPos] *
      Power(10, BodyDb(Kind, Shifted * (HarmonicPos + 1), Player, Mute) / 20);
end;

// ----- sustained and tremolo -----

{ The level of a tremolo's bow strokes, between a floor and 1: Speed strokes a second
  (a section's player a little off, starting anywhere in a stroke, the speed wandering). }
function TremoloStrokes(SampleCount: integer; const Settings: TSynthStringSettings; var Rng: TSynthRandom;
  Alone: boolean): TSynthSignal;
var
  Speed, StartTurn, WanderHz, WanderPhase, FloorLevel, Seconds, Turns: Double;
  SamplePos: integer;
begin
  Speed := Settings.Speed;
  StartTurn := 0.0;
  if not Alone then
  begin
    Speed := Speed * SynthRandomUniform(Rng, 0.9, 1.1);
    StartTurn := SynthRandomUniform(Rng);
  end;
  WanderHz := SynthRandomUniform(Rng, 0.3, 0.9);
  WanderPhase := SynthRandomUniform(Rng);
  FloorLevel := EnsureRange(0.4 - 0.2 * Settings.Accent, 0.0, 0.6);
  Result := nil;
  SetLength(Result, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Seconds := SamplePos / csSynthRate;
    Turns := Speed * Seconds + StartTurn + 0.12 * Sin(2 * csSynthPi * (WanderHz * Seconds + WanderPhase));
    Result[SamplePos] := FloorLevel + (1 - FloorLevel) * Power((Sqr(Sin(csSynthPi * Turns)) + 0.03) / 1.03, 0.4);
  end;
end;

{ A player's pitch in cents around its own tuning: a slow drift and, WithVibrato, the
  vibrato after its delay (a section's player at its own speed, depth and delay). }
function PlayerCents(SampleCount: integer; const Settings: TSynthStringSettings; var Rng: TSynthRandom;
  Offset: integer; Alone, WithVibrato: boolean): TSynthSignal;
const
  csDriftDepths: array[0..1] of Double = (1.2, 0.8);
var
  Speed, Depth, Delay, VibratoPhase: Double;
begin
  Result := nil;
  SetLength(Result, SampleCount);
  SynthAddDrift(Result, Rng, csDriftDepths, 0.4, 2.2, Offset);
  if Alone then
  begin
    Speed := Settings.VibratoSpeed;
    Depth := 1.0;
    Delay := Settings.VibratoDelay;
  end
  else
  begin
    Speed := SynthRandomUniform(Rng, 5.2, 6.4) * (Settings.VibratoSpeed / csVibratoDefaultHz);
    Depth := SynthRandomUniform(Rng, 0.6, 1.1);
    Delay := Settings.VibratoDelay * SynthRandomUniform(Rng, 0.7, 1.6);
  end;
  VibratoPhase := SynthRandomUniform(Rng);
  if WithVibrato and (Settings.Vibrato > 0) then
    SynthAddVibrato(Result, Settings.Vibrato * Depth, Speed, Delay, csVibratoGrows, VibratoPhase, Offset);
end;

{ One player's sustained or tremolo note at Hz (its own tuning): mono, the held part as loud
  whatever the pitch; Bitten: the share of the full tone per sample, which the rosin follows. }
function HeldPlayer(var Fft: TSynthFFT; Kind: TSynthStringKind; Hz: Double; SampleCount, Held: integer;
  const Settings: TSynthStringSettings; Player, Offset: integer; Alone: boolean; var Rng: TSynthRandom;
  const Phrase: TSynthPhrase; out Bitten: TSynthSignal): TSynthSignal;
const
  csBiteSeconds = 0.07;
var
  Shape, Fall, Level, Strokes, Cents, Offsets, Row, Phase, Tone: TSynthSignal;
  Bite, Loudness, Start: Double;
  SamplePos: integer;
  Tremolo: boolean;

  function Voiced(Semitones: Double; First, Last: integer): TSynthSignal;
  var
    VoiceHz, Weight, Steady, DarkLoudness: Double;
    Text: TSynthSignal;
    Spectra, DarkRow: TSynthAmplitudeRows;
    Dark: TSynthWaveTables;
    HasDark: boolean;
    RowPos, VoicePos: integer;
  begin
    if Semitones <> 0 then VoiceHz := Hz * Power(2, Semitones / 12) else VoiceHz := Hz;
    Text := SynthBowedHarmonics(Kind, VoiceHz, Settings.Brightness);
    SetLength(Spectra, csPitchRows);
    for RowPos := 0 to csPitchRows - 1 do
      Spectra[RowPos] := ThroughBody(Kind, Text, VoiceHz, Offsets[RowPos], Player, Settings.Mute);
    Steady := SynthHarmonicsLoudness(Spectra[csPitchRows div 2], VoiceHz);
    Result := SynthReadTables(SynthWaveTables(Fft, Spectra), Phase, Row, First, Last);
    for VoicePos := 0 to High(Result) do Result[VoicePos] := Result[VoicePos] / Steady;
    // The bow not yet (or no longer) biting: the note starts and ends with fewer upper harmonics.
    HasDark := False;
    DarkLoudness := 1;
    for VoicePos := 0 to High(Result) do
      if Shape[First + VoicePos] < 0.995 then
      begin
        if not HasDark then
        begin
          SetLength(DarkRow, 1);
          DarkRow[0] := ThroughBody(Kind, SynthBowedHarmonics(Kind, VoiceHz, Max(Settings.Brightness - 0.3, 0.0)),
            VoiceHz, 0, Player, Settings.Mute);
          DarkLoudness := SynthHarmonicsLoudness(DarkRow[0], VoiceHz);
          Dark := SynthWaveTables(Fft, DarkRow);
          HasDark := True;
        end;
        Weight := Power(Shape[First + VoicePos], 0.8);
        Result[VoicePos] := Weight * Result[VoicePos] +
          (1 - Weight) * SynthTableSample(Dark, Phase[First + VoicePos]) / DarkLoudness;
      end;
  end;

begin
  Tremolo := Settings.Stroke = csSynthTremolo;
  Shape := SynthRaisedCosine(SampleCount, SynthSampleCount(Settings.Attack), Offset);
  Fall := SynthRaisedCosine(SampleCount, SampleCount - Held, Held);
  Bite := Settings.Accent * EnsureRange(1 - Settings.Attack / csBitten, 0.0, 1.0);
  SetLength(Level, SampleCount);
  Bitten := nil;
  SetLength(Bitten, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Shape[SamplePos] := Shape[SamplePos] * (1 - Fall[SamplePos]);
    Level[SamplePos] := Shape[SamplePos] * (1 + 0.25 * Bite *
      Exp(-Max(SamplePos / csSynthRate - Offset / csSynthRate, 0.0) / csBiteSeconds));
    if Shape[SamplePos] < 0.995 then Bitten[SamplePos] := Power(Max(Shape[SamplePos], 0.0), 0.8)
    else Bitten[SamplePos] := 1.0;
  end;
  Loudness := 1.0;
  if Tremolo then
  begin
    Strokes := TremoloStrokes(SampleCount, Settings, Rng, Alone);
    Loudness := 0;
    for SamplePos := 0 to SampleCount - 1 do
    begin
      Shape[SamplePos] := Shape[SamplePos] * Strokes[SamplePos];
      Level[SamplePos] := Level[SamplePos] * Strokes[SamplePos];
      Loudness := Loudness + Sqr(Strokes[SamplePos]);
    end;
    Loudness := Sqrt(Loudness / Max(SampleCount, 1));
  end;
  Cents := PlayerCents(SampleCount, Settings, Rng, Offset, Alone, not Tremolo);
  SynthPitchRows(Cents, csPitchRows, Offsets, Row);
  if Alone then Start := 0.0 else Start := SynthRandomUniform(Rng);
  Phase := SynthPlayerPhase(Hz, Cents, Phrase, Offset, Start);
  if Length(Phrase) > 0 then Tone := SynthPhraseTone(SampleCount, Phrase, Offset, @Voiced)
  else Tone := Voiced(0.0, 0, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do Tone[SamplePos] := Tone[SamplePos] * Level[SamplePos] / Loudness;
  Result := Tone;
end;

// ----- short strokes -----

{ The harmonics of one player's spiccato stroke or pizzicato at Hz as they change with the
  time since its start; each harmonic dies at its own speed (the upper ones first). }
function Ringing(Kind: TSynthStringKind; Hz: Double; const Settings: TSynthStringSettings; Player: integer): TRinging;
var
  Made: TStringBody;
  Text, Biting, Gain: TSynthSignal;
  Ring, StringLoudness, Scale: Double;
  TimePos, HarmonicPos: integer;
begin
  Result := Default(TRinging);
  Made := Body(Kind);
  SetLength(Gain, PartialCount(Hz));
  for HarmonicPos := 0 to High(Gain) do Gain[HarmonicPos] := 1.0;
  Gain := ThroughBody(Kind, Gain, Hz, 0, Player, Settings.Mute);
  if Settings.Stroke = csSynthPizzicato then
  begin
    Ring := 0.2 * Made.Slow * Sqrt(440.0 / Hz) * Settings.Decay;
    Text := SynthPluckedHarmonics(Kind, Hz, Settings.Brightness, Settings.Accent);
    for HarmonicPos := 0 to High(Text) do Text[HarmonicPos] := Text[HarmonicPos] * Gain[HarmonicPos];
    // A high note is over sooner: it starts a little louder, so a plucked line holds its level as it climbs.
    Scale := csPizzicatoLevel * Power(Hz / 200.0, 0.13) / SynthHarmonicsLoudness(Text, Hz);
    SetLength(Result.Times, Length(csRingTimes));
    SetLength(Result.Spectra, Length(csRingTimes));
    for TimePos := 0 to High(csRingTimes) do
    begin
      Result.Times[TimePos] := Ring * csRingTimes[TimePos];
      SetLength(Result.Spectra[TimePos], Length(Text));
      for HarmonicPos := 0 to High(Text) do
        Result.Spectra[TimePos][HarmonicPos] := Text[HarmonicPos] *
          Exp(-(Ring * csRingTimes[TimePos]) * ((1 + 0.3 * HarmonicPos) / Ring)) * Scale;
    end;
    Exit;
  end;
  Ring := 0.055 * Made.Slow * Power(440.0 / Hz, 0.3) * Settings.Decay;
  Text := SynthBowedHarmonics(Kind, Hz, Settings.Brightness);
  Biting := SynthBowedHarmonics(Kind, Hz, Min(Settings.Brightness + 0.12 * Settings.Accent, 1.0));
  for HarmonicPos := 0 to High(Text) do
  begin
    Text[HarmonicPos] := Text[HarmonicPos] * Gain[HarmonicPos];
    Biting[HarmonicPos] := Biting[HarmonicPos] * Gain[HarmonicPos];
  end;
  StringLoudness := SynthHarmonicsLoudness(Text, Hz);
  Scale := csSpiccatoLevel / StringLoudness;
  SetLength(Result.Times, Length(csRingTimes) + 1);
  SetLength(Result.Spectra, Length(csRingTimes) + 1);
  Result.Times[0] := 0.0;
  Result.Spectra[0] := SynthScaled(Biting, StringLoudness / SynthHarmonicsLoudness(Biting, Hz) * Scale);
  for TimePos := 0 to High(csRingTimes) do
  begin
    Result.Times[TimePos + 1] := Settings.Length + Ring * csRingTimes[TimePos];
    SetLength(Result.Spectra[TimePos + 1], Length(Text));
    for HarmonicPos := 0 to High(Text) do
      Result.Spectra[TimePos + 1][HarmonicPos] := 0.85 * Text[HarmonicPos] *
        Exp(-(Ring * csRingTimes[TimePos]) * ((1 + 0.12 * HarmonicPos) / Ring)) * Scale;
  end;
end;

{ One player's short stroke from Ringing, mono, starting Offset samples in; after the held
  steps it is damped over what is left. Phases: per harmonic (cycles), nil for none. }
function ShortPlayer(var Fft: TSynthFFT; Kind: TSynthStringKind; Hz: Double; SampleCount, Held: integer;
  const Settings: TSynthStringSettings; const Rung: TRinging; const Phases: TSynthSignal; Offset: integer): TSynthSignal;
const
  csPluckRise: Double = 0.002;
  csBowRise: Double = 0.007;
var
  Level, Phase, Row, Fall, RowNumbers: TSynthSignal;
  Tables: TSynthWaveTables;
  Seconds, Cents, Total: Double;
  SamplePos, TimePos: integer;
  Pizzicato: boolean;
begin
  Pizzicato := Settings.Stroke = csSynthPizzicato;
  if Pizzicato then Level := SynthRaisedCosine(SampleCount, SynthSampleCount(csPluckRise), Offset)
  else Level := SynthRaisedCosine(SampleCount, SynthSampleCount(csBowRise * Body(Kind).Slow), Offset);
  SetLength(Phase, SampleCount);
  SetLength(Row, SampleCount);
  SetLength(RowNumbers, Length(Rung.Times));
  for TimePos := 0 to High(RowNumbers) do RowNumbers[TimePos] := TimePos;
  Total := 0;
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Seconds := Max((SamplePos - Offset) / csSynthRate, 0.0);
    if Pizzicato then
    begin
      // A plucked string is sharp for a moment.
      Cents := 10.0 * Settings.Accent * Exp(-Seconds / 0.03);
      if SamplePos >= Offset then Total := Total + Hz * Power(2, Cents / 1200);
      Phase[SamplePos] := Total / csSynthRate;
    end
    else
    begin
      Level[SamplePos] := Level[SamplePos] * (1 + 0.3 * Settings.Accent * Exp(-Seconds / 0.025));
      Phase[SamplePos] := Hz * Seconds;
    end;
    Row[SamplePos] := SynthInterp(Seconds, Rung.Times, RowNumbers);
  end;
  Tables := SynthWaveTables(Fft, Rung.Spectra, Phases);
  Result := SynthReadTables(Tables, Phase, Row, 0, SampleCount);
  Fall := SynthRaisedCosine(SampleCount, SampleCount - Held, Held);
  for SamplePos := 0 to SampleCount - 1 do
    Result[SamplePos] := Result[SamplePos] * Level[SamplePos] * (1 - Fall[SamplePos]);
end;

{ A phase (cycles) per harmonic of every player of a section's short stroke: of sixteen draws
  per harmonic the one whose sum is nearest the sum of the players' powers (Amplitudes: players x harmonics). }
function InStep(const Amplitudes: TSynthAmplitudeRows; var Rng: TSynthRandom): TSynthAmplitudeRows;
const
  csDraws = 16;
var
  Draws: array of TSynthAmplitudeRows;
  PlayerCount, HarmonicCount, DrawPos, PlayerPos, HarmonicPos, Best: integer;
  SumRe, SumIm, Together, Powers, Miss, BestMiss: Double;
begin
  PlayerCount := Length(Amplitudes);
  HarmonicCount := Length(Amplitudes[0]);
  SetLength(Draws, csDraws);
  for DrawPos := 0 to csDraws - 1 do
  begin
    SetLength(Draws[DrawPos], PlayerCount);
    for PlayerPos := 0 to PlayerCount - 1 do
      Draws[DrawPos][PlayerPos] := SynthRandomUniforms(Rng, HarmonicCount, 0.0, 1.0);
  end;
  Result := nil;
  SetLength(Result, PlayerCount);
  for PlayerPos := 0 to PlayerCount - 1 do SetLength(Result[PlayerPos], HarmonicCount);
  for HarmonicPos := 0 to HarmonicCount - 1 do
  begin
    Powers := 0;
    for PlayerPos := 0 to PlayerCount - 1 do Powers := Powers + Sqr(Amplitudes[PlayerPos][HarmonicPos]);
    Best := 0;
    BestMiss := Infinity;
    for DrawPos := 0 to csDraws - 1 do
    begin
      SumRe := 0;
      SumIm := 0;
      for PlayerPos := 0 to PlayerCount - 1 do
      begin
        SumRe := SumRe + Amplitudes[PlayerPos][HarmonicPos] * Cos(2 * csSynthPi * Draws[DrawPos][PlayerPos][HarmonicPos]);
        SumIm := SumIm + Amplitudes[PlayerPos][HarmonicPos] * Sin(2 * csSynthPi * Draws[DrawPos][PlayerPos][HarmonicPos]);
      end;
      Together := Sqr(SumRe) + Sqr(SumIm);
      Miss := Abs(Ln(Max(Together, 1e-30) / Max(Powers, 1e-30)));
      if Miss < BestMiss then
      begin
        BestMiss := Miss;
        Best := DrawPos;
      end;
    end;
    for PlayerPos := 0 to PlayerCount - 1 do Result[PlayerPos][HarmonicPos] := Draws[Best][PlayerPos][HarmonicPos];
  end;
end;

// ----- the bow's noise -----

// The first player's body response on a grid of octaves above 1 Hz, 20 Hz to 24 kHz.
function BodyCurve(Kind: TSynthStringKind; Mute: Double): TBodyCurve;
var
  PointPos: integer;
begin
  Result.Octaves := SynthLinspace(Log2(20.0), Log2(24000.0), csCurvePoints);
  SetLength(Result.Db, csCurvePoints);
  for PointPos := 0 to csCurvePoints - 1 do
    Result.Db[PointPos] := BodyDb(Kind, Power(2, Result.Octaves[PointPos]), 0, Mute);
end;

// Noise as the body radiates it between about LowHz and HighHz Hz; RMS 1.
function ThroughBodyNoise(var Fft: TSynthFFT; const Curve: TBodyCurve; const Noise: TSynthSignal;
  LowHz, HighHz: Double): TSynthSignal;

  function CurveGain(Hz: Double): Double;
  var
    Clamped: Double;
  begin
    Clamped := Max(Hz, 1.0);
    Result := Power(10, SynthInterp(Log2(Clamped), Curve.Octaves, Curve.Db) / 20) / Sqrt(1 + Power(LowHz / Clamped, 4)) /
      Sqrt(1 + Power(Clamped / HighHz, 4));
  end;

var
  Rms: Double;
  SamplePos: integer;
begin
  Result := SynthFiltered(Fft, Noise, @CurveGain);
  Rms := Max(SynthRms(Result), 1e-12);
  for SamplePos := 0 to High(Result) do Result[SamplePos] := Result[SamplePos] / Rms;
end;

{ How much of the rosin hiss a held note lets through per sample (0 to 1): in no octave
  band above half the bridge hill may it stand out of the tone more than in an ordinary note. }
function RosinRoom(Kind: TSynthStringKind; const Curve: TBodyCurve; Hz: Double; const Settings: TSynthStringSettings;
  const Bitten: TSynthSignal): TSynthSignal;
var
  Edges, Shares, Freqs, BandPower, Gain, Full, DarkTone, Grid, Room, Mixed: TSynthSignal;
  Hill, Total, Allowed, Within: Double;
  EdgeCount, EdgePos, PointPos, HarmonicPos, GridPos, SamplePos: integer;

  function Spectrum(Brightness: Double): TSynthSignal;
  var
    Pos: integer;
    Loud: Double;
  begin
    Result := SynthBowedHarmonics(Kind, Hz, Brightness);
    for Pos := 0 to High(Result) do Result[Pos] := Result[Pos] * Gain[Pos];
    Loud := SynthHarmonicsLoudness(Result, Hz);
    for Pos := 0 to High(Result) do Result[Pos] := Result[Pos] / Loud;
  end;

  // The hiss against the tone in the band where it stands out most (amplitude ratio).
  function Standing(const Amplitudes: TSynthSignal): Double;
  var
    Pos, Band: integer;
    All, InBand, PartialHz: Double;
  begin
    All := 0;
    for Pos := 0 to High(Amplitudes) do All := All + Sqr(Amplitudes[Pos]);
    All := Sqrt(All);
    Result := -Infinity;
    for Band := 0 to EdgeCount - 2 do
    begin
      InBand := 0;
      for Pos := 0 to High(Amplitudes) do
      begin
        PartialHz := Hz * (Pos + 1);
        if (PartialHz >= Edges[Band]) and (PartialHz < Edges[Band + 1]) then InBand := InBand + Sqr(Amplitudes[Pos]);
      end;
      Result := Max(Result, Shares[Band] * All / Max(Sqrt(InBand), 1e-9));
    end;
  end;

begin
  Hill := Body(Kind).Formants[5].Hz;
  // The octave bands of the hiss, from half the bridge hill to above 12 kHz, and the share of its RMS in each.
  EdgeCount := 0;
  SetLength(Edges, 6);
  for EdgePos := 0 to 5 do Edges[EdgePos] := Hill / 2 * Power(2.0, EdgePos);
  while (EdgeCount < 6) and (Edges[EdgeCount] < 12000.0) do Inc(EdgeCount);
  EdgeCount := Min(EdgeCount + 1, 6);
  Freqs := SynthLinspace(20.0, 24000.0, csHissPoints);
  SetLength(BandPower, csHissPoints);
  Total := 0;
  for PointPos := 0 to csHissPoints - 1 do
  begin
    BandPower[PointPos] := Sqr(Power(10, SynthInterp(Log2(Freqs[PointPos]), Curve.Octaves, Curve.Db) / 20) /
      Sqrt(1 + Power(Edges[0] / Freqs[PointPos], 4)) / Sqrt(1 + Power(Freqs[PointPos] / 12000.0, 4)));
    Total := Total + BandPower[PointPos];
  end;
  SetLength(Shares, Max(EdgeCount - 1, 0));
  for EdgePos := 0 to EdgeCount - 2 do
  begin
    Within := 0;
    for PointPos := 0 to csHissPoints - 1 do
      if (Freqs[PointPos] >= Edges[EdgePos]) and (Freqs[PointPos] < Edges[EdgePos + 1]) then
        Within := Within + BandPower[PointPos];
    Shares[EdgePos] := Sqrt(Within / Total);
  end;
  SetLength(Gain, PartialCount(Hz));
  for HarmonicPos := 0 to High(Gain) do Gain[HarmonicPos] := 1.0;
  Gain := ThroughBody(Kind, Gain, Hz, 0, 0, Settings.Mute);
  Full := Spectrum(Settings.Brightness);
  DarkTone := Spectrum(Max(Settings.Brightness - 0.3, 0.0));
  Allowed := Standing(Spectrum(0.5));
  if Settings.Brightness >= 0.5 then Allowed := Max(Allowed, Standing(Full));
  Grid := SynthLinspace(0.0, 1.0, 21);
  SetLength(Room, 21);
  SetLength(Mixed, Length(Full));
  for GridPos := 0 to 20 do
  begin
    for HarmonicPos := 0 to High(Full) do
      Mixed[HarmonicPos] := Grid[GridPos] * Full[HarmonicPos] + (1 - Grid[GridPos]) * DarkTone[HarmonicPos];
    Room[GridPos] := Min(1.0, Allowed / Standing(Mixed));
  end;
  Result := nil;
  SetLength(Result, Length(Bitten));
  for SamplePos := 0 to High(Bitten) do Result[SamplePos] := SynthInterp(Bitten[SamplePos], Grid, Room);
end;

{ The noise of a note: rosin hiss in step with the string following the players' Power, a
  scratch where a stroke begins, or a pizzicato's thump; Start rises from 0 to 1 in 2 ms. }
function BowNoise(var Fft: TSynthFFT; Kind: TSynthStringKind; const Curve: TBodyCurve; Hz: Double; SampleCount: integer;
  const Settings: TSynthStringSettings; const PlayersPower, Start: TSynthSignal; var Rng: TSynthRandom;
  const Phrase: TSynthPhrase; const Room: TSynthSignal): TSynthSignal;
var
  Made: TStringBody;
  Hiss, Angle, Pitch: TSynthSignal;
  Hill, Seconds, Pulse, Bite, Rosin, Level: Double;
  SamplePos: integer;
begin
  Made := Body(Kind);
  Hill := Made.Formants[5].Hz;
  if Settings.Stroke = csSynthPizzicato then
  begin
    Result := ThroughBodyNoise(Fft, Curve, SynthRandomNormals(Rng, SampleCount), Made.Air, 1.5 * Hill);
    for SamplePos := 0 to SampleCount - 1 do
      Result[SamplePos] := csThump * Settings.Accent * Result[SamplePos] * Start[SamplePos] *
        Exp(-(SamplePos / csSynthRate) / (0.006 * Made.Slow));
    Exit;
  end;
  Hiss := ThroughBodyNoise(Fft, Curve, SynthRandomNormals(Rng, SampleCount), 0.5 * Hill, 12000.0);
  if Length(Phrase) > 0 then
  begin
    Pitch := SynthPhrasePitch(SampleCount, Phrase);
    for SamplePos := 0 to SampleCount - 1 do Pitch[SamplePos] := Hz * Power(2, Pitch[SamplePos] / 12);
    Angle := SynthPhaseCycles(Pitch);
    for SamplePos := 0 to SampleCount - 1 do Angle[SamplePos] := 2 * csSynthPi * Angle[SamplePos];
  end
  else
  begin
    SetLength(Angle, SampleCount);
    for SamplePos := 0 to SampleCount - 1 do Angle[SamplePos] := 2 * csSynthPi * Hz * (SamplePos / csSynthRate);
  end;
  if Settings.Stroke = csSynthSpiccato then Bite := Settings.Accent
  else Bite := Settings.Accent * EnsureRange(1 - Settings.Attack / csBitten, 0.0, 1.0);
  Result := Hiss;
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Seconds := SamplePos / csSynthRate;
    Pulse := Power(0.5 + 0.5 * Cos(Angle[SamplePos]), 3) / 0.56;  // RMS 1
    Rosin := csRosin * Sqrt(Max(PlayersPower[SamplePos], 0.0)) * Pulse;
    if Settings.Stroke = csSynthTremolo then Rosin := 2.0 * Rosin;
    if Room <> nil then Rosin := Rosin * Room[SamplePos];
    Level := Rosin + csScratch * Bite * Start[SamplePos] * Exp(-Seconds / (0.012 * Made.Slow));
    Result[SamplePos] := Settings.Bow * Hiss[SamplePos] * Level * Start[SamplePos] * Start[SampleCount - 1 - SamplePos];
  end;
end;

// 1 while a spiccato's bow is on the string (`length` seconds), then falling away.
function Contact(SampleCount: integer; const Settings: TSynthStringSettings): TSynthSignal;
var
  Rise: TSynthSignal;
  Seconds: Double;
  SamplePos: integer;
begin
  Rise := SynthRaisedCosine(SampleCount, SynthSampleCount(csContactRise));
  Result := nil;
  SetLength(Result, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Seconds := SamplePos / csSynthRate;
    if Seconds < Settings.Length then Result[SamplePos] := Rise[SamplePos]
    else Result[SamplePos] := Exp(-(Seconds - Settings.Length) / 0.01) * Rise[SamplePos];
  end;
end;

// ----- a note -----

function SynthStringNote(var Fft: TSynthFFT; Kind: TSynthStringKind; Hz: Double; SampleCount: integer;
  const Settings: TSynthStringSettings; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
var
  Rng: TSynthRandom;
  Curve: TBodyCurve;
  Spread, Tuned, Late, Start, PlayersPower, Mono, Bitten, Share, Room, Noise: TSynthSignal;
  SidesPower: TSynthChannels;
  Rings: array of TRinging;
  Starts: TSynthAmplitudeRows;
  Phases: TSynthAmplitudeRows;
  Notes: array of TSynthSignal;
  Held, PlayerCount, PlayerPos, SamplePos, ChannelPos, HarmonicCount, RowPos, HarmonicPos: integer;
  Short: boolean;
  Apart, Gain, OutPower, SidePower: Double;
begin
  SampleCount := Max(SampleCount, 0);
  Short := (Settings.Stroke = csSynthSpiccato) or (Settings.Stroke = csSynthPizzicato);
  Held := Max(SampleCount - Max(SynthSampleCount(Settings.Ring), 1), 0);
  PlayerCount := EnsureRange(Round(Settings.Players), 1, csSynthMostStringPlayers);
  SynthRandomInit(Rng, 'strings:' + csBodyNames[Kind] + ':' + SeedText + ':' + SynthSeedHz(Hz));
  Spread := SynthSectionSpread(PlayerCount);
  Tuned := SynthSectionCents(Rng, Spread, Settings.Detune, 1.5);
  for PlayerPos := 0 to PlayerCount - 1 do Tuned[PlayerPos] := Hz * Power(2, Tuned[PlayerPos] / 1200);
  case Settings.Stroke of
    csSynthSpiccato: Apart := csSpiccatoApart;
    csSynthPizzicato: Apart := csPizzicatoApart;
  else
    Apart := Min(csHeldApartMost, 0.3 * Settings.Attack);
  end;
  Late := SynthSectionLate(Rng, PlayerCount, Apart, True);
  Start := SynthRaisedCosine(SampleCount, SynthSampleCount(csStartSeconds));
  Curve := BodyCurve(Kind, Settings.Mute);
  SetLength(Notes, PlayerCount);
  if Short then
  begin
    SetLength(Rings, PlayerCount);
    HarmonicCount := MaxInt;
    for PlayerPos := 0 to PlayerCount - 1 do
    begin
      Rings[PlayerPos] := Ringing(Kind, Tuned[PlayerPos], Settings, PlayerPos);
      HarmonicCount := Min(HarmonicCount, Length(Rings[PlayerPos].Spectra[0]));
    end;
    for PlayerPos := 0 to PlayerCount - 1 do
      for RowPos := 0 to High(Rings[PlayerPos].Spectra) do
        SetLength(Rings[PlayerPos].Spectra[RowPos], HarmonicCount);
    PlayersPower := Contact(SampleCount, Settings);
    if PlayerCount = 1 then
    begin
      Mono := ShortPlayer(Fft, Kind, Tuned[0], SampleCount, Held, Settings, Rings[0], nil, 0);
      Noise := BowNoise(Fft, Kind, Curve, Hz, SampleCount, Settings, PlayersPower, Start, Rng, nil, nil);
      for SamplePos := 0 to SampleCount - 1 do Mono[SamplePos] := Mono[SamplePos] + Noise[SamplePos];
      Result := nil;
      SetLength(Result, 1);
      Result[0] := Mono;
      Exit;
    end;
    // The players' phases are chosen where the stroke is loudest: 20 ms after the first begins.
    SetLength(Starts, PlayerCount);
    for PlayerPos := 0 to PlayerCount - 1 do Starts[PlayerPos] := Rings[PlayerPos].Spectra[0];
    Phases := InStep(Starts, Rng);
    for PlayerPos := 0 to PlayerCount - 1 do
      for HarmonicPos := 0 to HarmonicCount - 1 do
        Phases[PlayerPos][HarmonicPos] := Phases[PlayerPos][HarmonicPos] -
          (HarmonicPos + 1) * (Tuned[PlayerPos] * (csStepSeconds - Late[PlayerPos] / csSynthRate));
    for PlayerPos := 0 to PlayerCount - 1 do
      Notes[PlayerPos] := ShortPlayer(Fft, Kind, Tuned[PlayerPos], SampleCount, Held, Settings, Rings[PlayerPos],
        Phases[PlayerPos], Trunc(Late[PlayerPos]));
  end
  else if PlayerCount = 1 then
  begin
    Mono := HeldPlayer(Fft, Kind, Tuned[0], SampleCount, Held, Settings, 0, 0, True, Rng, Phrase, Bitten);
    SetLength(PlayersPower, SampleCount);
    for SamplePos := 0 to SampleCount - 1 do PlayersPower[SamplePos] := Sqr(Mono[SamplePos]);
    PlayersPower := SynthPeriodSmoothed(PlayersPower, Hz);
    Room := RosinRoom(Kind, Curve, Hz, Settings, Bitten);
    Noise := BowNoise(Fft, Kind, Curve, Hz, SampleCount, Settings, PlayersPower, Start, Rng, Phrase, Room);
    for SamplePos := 0 to SampleCount - 1 do Mono[SamplePos] := Mono[SamplePos] + Noise[SamplePos];
    Result := nil;
    SetLength(Result, 1);
    Result[0] := Mono;
    Exit;
  end
  else
  begin
    Bitten := nil;
    SetLength(Bitten, SampleCount);
    for PlayerPos := 0 to PlayerCount - 1 do
    begin
      Notes[PlayerPos] := HeldPlayer(Fft, Kind, Tuned[PlayerPos], SampleCount, Held, Settings, PlayerPos,
        Trunc(Late[PlayerPos]), False, Rng, Phrase, Share);
      for SamplePos := 0 to SampleCount - 1 do Bitten[SamplePos] := Bitten[SamplePos] + Share[SamplePos] / PlayerCount;
    end;
  end;
  Result := nil;
  SetLength(Result, 2, SampleCount);
  SidesPower := nil;
  SetLength(SidesPower, 2, SampleCount);
  for PlayerPos := 0 to PlayerCount - 1 do
    SynthAddPlayer(Result, SidesPower, Notes[PlayerPos], SynthSectionSides(Spread[PlayerPos], 0.7, PlayerCount));
  Room := nil;
  if Short then
    // Each side's energy set to that of its players (they began in step harmonic by harmonic).
    for ChannelPos := 0 to 1 do
    begin
      SidePower := 0;
      OutPower := 0;
      for SamplePos := 0 to SampleCount - 1 do
      begin
        SidePower := SidePower + SidesPower[ChannelPos][SamplePos];
        OutPower := OutPower + Sqr(Result[ChannelPos][SamplePos]);
      end;
      Gain := EnsureRange(Sqrt(SidePower / Max(OutPower, 1e-30)), 0.5, 2.0);
      for SamplePos := 0 to SampleCount - 1 do Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] * Gain;
    end
  else
  begin
    // Each side on its own, so the section does not lean left on one note and right on the next.
    SynthLevelledSides(Result, SidesPower, Hz);
    PlayersPower := SynthPeriodSmoothed(SynthPlayersPower(SidesPower), Hz);
    Room := RosinRoom(Kind, Curve, Hz, Settings, Bitten);
  end;
  for ChannelPos := 0 to 1 do
  begin
    if Short then Noise := BowNoise(Fft, Kind, Curve, Hz, SampleCount, Settings, PlayersPower, Start, Rng, nil, nil)
    else Noise := BowNoise(Fft, Kind, Curve, Hz, SampleCount, Settings, PlayersPower, Start, Rng, Phrase, Room);
    for SamplePos := 0 to SampleCount - 1 do
      Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] + Noise[SamplePos];
  end;
end;

initialization
  MakeWoods;
end.
