(*
neuralsynthbrass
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

// Brass of Synth scores (the original's brass.py): a solo trumpet, a horn and a
// low brass section. The spectrum follows the level (a note cross-fades between
// wave tables of growing brightness, so the harmonics arrive after the
// fundamental), fixed body resonances, a pitch scoop into each note, a vibrato
// after its delay, a section of players a few cents and milliseconds apart, and
// breath. No cache and no global state.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthbrass;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$modeswitch nestedprocvars}
{$ENDIF}
{$Q-}{$R-}{$J-}
{$MINFPCONSTPREC 64}

interface

uses
  SysUtils, Math, neuralsynthdsp, neuralsynthadditive;

type
  { One brass instrument's tube: Cutoff (Hz, the top of the spectrum's hump), its
    Formants, the roll-off above the cutoff played softly and at full brightness, Scoop (cents flat). }
  // Coded by Claude (AI).
  TSynthBrassBody = record
    Cutoff: Double;
    Formants: array of TSynthFormant;
    Soft, Loud, Scoop: Double;
  end;

  { The settings a brass note reads (the instrument table's, by name). Players: 1 a
    solo (mono); Tuba: the level of a tuba an octave lower (low brass only, else 0). }
  // Coded by Claude (AI).
  TSynthBrassSettings = record
    Attack, Brightness, Vibrato, VibratoSpeed, VibratoDelay, Breath, Ring, Mute: Double;
    Players, Detune, Tuba: Double;
  end;

  TSynthBrassKind = (sbkTrumpet, sbkHorn, sbkLowBrass);

{ The harmonic amplitudes of a note of Hz (all under 16 kHz) on Body for Brightness 0
  (pianissimo) to 1 (fortissimo; over 1 brassier still); Mute 0 to 1 a straight mute. }
function SynthBrassSpectrum(const Body: TSynthBrassBody; Hz, Brightness: Double; Mute: Double = 0): TSynthSignal;
// The tube of Kind (the low brass section's trombone; its tuba is SynthTubaBody).
function SynthBrassBody(Kind: TSynthBrassKind): TSynthBrassBody;
function SynthTubaBody: TSynthBrassBody;
{ A brass note of SampleCount samples (its last Ring seconds the release): mono for one
  player, stereo for a section or a tuba doubling; Phrase: the notes slurred to it. }
function SynthBrassNote(var Fft: TSynthFFT; Kind: TSynthBrassKind; Hz: Double; SampleCount: integer;
  const Settings: TSynthBrassSettings; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
// The text of a pitch in a seed text (Hz to 3 decimals).
function SynthSeedHz(Hz: Double): string;

implementation

const
  // Tables a note cross-fades between, from brightness 0 to its highest.
  csLevels = 8;
  // The exponent of the level in the brightness: above 1, so harmonics lag behind the fundamental.
  csBlare = 1.6;
  csSoftTilt = 1.2;
  csScoopSeconds = 0.035;
  csVibratoGrows = 0.45;
  csLowestTuba = 27.0;
  // An attack at or under this many seconds is tongued hard: a short accent at its start.
  csTongued = 0.12;
  csTubaLate: Double = 0.01;
  csPlayersLate: Double = 0.028;
  // A straight mute's nasal peak.
  csMutePeak: TSynthFormant = (Hz: 2200.0; Db: 7.0; Width: 0.35);
  csBreathAttack: Double = 0.05;

function SynthSeedHz(Hz: Double): string;
var
  PointFormat: TFormatSettings;
begin
  PointFormat := DefaultFormatSettings;
  PointFormat.DecimalSeparator := '.';
  Result := FormatFloat('0.000', Hz, PointFormat);
end;

function MakeBody(Cutoff: Double; const Formants: array of TSynthFormant; Soft, Loud, Scoop: Double): TSynthBrassBody;
var
  FormantPos: integer;
begin
  Result.Cutoff := Cutoff;
  SetLength(Result.Formants, Length(Formants));
  for FormantPos := 0 to High(Formants) do Result.Formants[FormantPos] := Formants[FormantPos];
  Result.Soft := Soft;
  Result.Loud := Loud;
  Result.Scoop := Scoop;
end;

function SynthBrassBody(Kind: TSynthBrassKind): TSynthBrassBody;
begin
  case Kind of
    sbkTrumpet: Result := MakeBody(1250.0, [SynthFormant(1300.0, 4.0, 0.35), SynthFormant(2600.0, 3.0, 0.3)], 4.2, 1.5, 28.0);
    sbkHorn: Result := MakeBody(480.0, [SynthFormant(360.0, 3.0, 0.45), SynthFormant(780.0, 2.0, 0.4), SynthFormant(2100.0, -3.0, 0.5)],
      4.6, 1.7, 36.0);
  else
    Result := MakeBody(620.0, [SynthFormant(540.0, 3.0, 0.4), SynthFormant(1400.0, 2.5, 0.4)], 4.2, 1.4, 22.0);
  end;
end;

function SynthTubaBody: TSynthBrassBody;
begin
  Result := MakeBody(300.0, [SynthFormant(230.0, 3.0, 0.5), SynthFormant(480.0, 1.5, 0.4)], 4.6, 2.0, 18.0);
end;

function SynthBrassSpectrum(const Body: TSynthBrassBody; Hz, Brightness: Double; Mute: Double): TSynthSignal;
var
  HarmonicPos, FormantPos, Count: integer;
  Number, PartialHz, RollOff, Top, Gain, Db: Double;
begin
  Count := SynthHarmonicCount(Hz * 1.03);
  Result := nil;
  SetLength(Result, Count);
  RollOff := Max(Body.Soft * Power(Body.Loud / Body.Soft, Brightness), 1.0);
  Top := Body.Cutoff * Power(2, 0.5 * (Brightness - 0.5));
  for HarmonicPos := 0 to Count - 1 do
  begin
    Number := HarmonicPos + 1;
    PartialHz := Hz * Number;
    Gain := Power(Number, -csSoftTilt * Max(1 - Brightness, 0.0)) / Sqrt(1 + Sqr(Body.Cutoff / PartialHz)) /
      Sqrt(1 + Power(PartialHz / Top, 2 * RollOff));
    Db := 0;
    for FormantPos := 0 to High(Body.Formants) do Db := Db + SynthFormantDb(PartialHz, Body.Formants[FormantPos]);
    if Mute > 0 then
      // A straight mute: the lows thinned, a nasal peak near 2.2 kHz.
      Db := Db + Mute * (-10 * Log10(1 + Power(1500.0 / PartialHz, 3)) + SynthFormantDb(PartialHz, csMutePeak) - 3);
    // Nothing near the Nyquist frequency: the last harmonics fade out over the top 2 kHz.
    Result[HarmonicPos] := Gain * Power(10, Db / 20) * EnsureRange((16000.0 - PartialHz) / 2000.0, 0.0, 1.0);
  end;
end;

{ A player's loudness over the note: silent for Offset samples, a raised-cosine rise over
  Attack s (a tongued attack overshoots up to a quarter), held, then a fall from Held. }
function PlayerLevel(SampleCount, Held: integer; Attack: Double; Offset: integer): TSynthSignal;
const
  csOvershootSeconds: Double = 0.09;
var
  Fall: TSynthSignal;
  Hardness: Double;
  SamplePos: integer;
begin
  Result := SynthRaisedCosine(SampleCount, SynthSampleCount(Attack), Offset);
  Hardness := EnsureRange(1 - Attack / csTongued, 0.0, 1.0);
  if Hardness > 0 then
    for SamplePos := 0 to SampleCount - 1 do
      Result[SamplePos] := Result[SamplePos] * (1 + 0.25 * Hardness *
        Exp(-Max(SamplePos - Offset, 0) / (csOvershootSeconds * csSynthRate)));
  Fall := SynthRaisedCosine(SampleCount, SampleCount - Held, Held);
  for SamplePos := 0 to SampleCount - 1 do Result[SamplePos] := Result[SamplePos] * (1 - Fall[SamplePos]);
end;

// A player's pitch in cents: its detune, the scoop into the note, a slow drift, the vibrato after its delay.
function PlayerCents(SampleCount: integer; const Body: TSynthBrassBody; const Settings: TSynthBrassSettings;
  Detune: Double; var Rng: TSynthRandom; Offset: integer): TSynthSignal;
const
  csDriftDepths: array[0..1] of Double = (1.4, 0.9);
begin
  Result := SynthScoopCents(SampleCount, Offset, Detune, Body.Scoop, csScoopSeconds);
  SynthAddDrift(Result, Rng, csDriftDepths, 0.4, 2.4, Offset);
  if Settings.Vibrato > 0 then
    SynthAddVibrato(Result, Settings.Vibrato, Settings.VibratoSpeed, Settings.VibratoDelay, csVibratoGrows,
      SynthRandomUniform(Rng), Offset);
end;

{ One player's note from the point Start of its wave (cycles): mono, the sustained part at
  RMS 1; with a Phrase the pitch glides to each further note, each with its own spectrum. }
function PlayerNote(var Fft: TSynthFFT; const Body: TSynthBrassBody; Hz: Double; SampleCount, Held: integer;
  const Settings: TSynthBrassSettings; Detune: Double; Offset: integer; Start: Double; var Rng: TSynthRandom;
  const Phrase: TSynthPhrase): TSynthSignal;
var
  Level, Brightness, Cents, Row, Phase, Levels, Tone: TSynthSignal;
  Highest, Share: Double;
  SamplePos, SteadyRow: integer;

  // The note Semitones above Hz over samples First..Last-1, at RMS 1 where it is held.
  function Voiced(Semitones: Double; First, Last: integer): TSynthSignal;
  var
    Spectra: TSynthAmplitudeRows;
    Steady: TSynthSignal;
    LevelPos, HarmonicPos, VoicePos: integer;
    VoiceHz, Norm: Double;
  begin
    if Semitones <> 0 then VoiceHz := Hz * Power(2, Semitones / 12) else VoiceHz := Hz;
    SetLength(Spectra, csLevels);
    for LevelPos := 0 to csLevels - 1 do
      Spectra[LevelPos] := SynthBrassSpectrum(Body, VoiceHz, Levels[LevelPos], Settings.Mute);
    SetLength(Steady, Length(Spectra[0]));
    Norm := 0;
    for HarmonicPos := 0 to High(Steady) do
      Norm := Norm + Sqr((1 - Share) * Spectra[SteadyRow][HarmonicPos] + Share * Spectra[SteadyRow + 1][HarmonicPos]);
    Norm := Sqrt(0.5 * Norm);
    Result := SynthReadTables(SynthWaveTables(Fft, Spectra), Phase, Row, First, Last);
    for VoicePos := 0 to High(Result) do Result[VoicePos] := Result[VoicePos] / Norm;
  end;

begin
  Level := PlayerLevel(SampleCount, Held, Settings.Attack, Offset);
  SetLength(Brightness, SampleCount);
  Highest := 1e-3;
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Brightness[SamplePos] := Settings.Brightness * Power(Level[SamplePos], csBlare);
    Highest := Max(Highest, Brightness[SamplePos]);
  end;
  Levels := SynthLinspace(0.0, Highest, csLevels);
  Cents := PlayerCents(SampleCount, Body, Settings, Detune, Rng, Offset);
  SetLength(Row, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do Row[SamplePos] := Brightness[SamplePos] * ((csLevels - 1) / Highest);
  // The held note's spectrum as the tables give it (between two of them), for its RMS.
  SteadyRow := Min(Trunc(Settings.Brightness / Highest * (csLevels - 1)), csLevels - 2);
  Share := Settings.Brightness / Highest * (csLevels - 1) - SteadyRow;
  Phase := SynthPlayerPhase(Hz, Cents, Phrase, Offset, Start);
  if Length(Phrase) > 0 then Tone := SynthPhraseTone(SampleCount, Phrase, Offset, @Voiced)
  else Tone := Voiced(0.0, 0, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do Tone[SamplePos] := Tone[SamplePos] * Level[SamplePos];
  Result := Tone;
end;

// The air: noise around twice the cutoff, loudest in the first 50 ms.
function BreathNoise(var Fft: TSynthFFT; const Body: TSynthBrassBody; SampleCount, Held: integer;
  const Settings: TSynthBrassSettings; var Rng: TSynthRandom): TSynthSignal;
const
  csBreathFall = 0.05;
var
  Level: TSynthSignal;
  SamplePos: integer;
begin
  Level := PlayerLevel(SampleCount, Held, Min(Settings.Attack, csBreathAttack), 0);
  Result := SynthBandNoise(Fft, Rng, SampleCount, 2 * Body.Cutoff, 0.9, 9000.0);
  for SamplePos := 0 to SampleCount - 1 do
    Result[SamplePos] := 0.012 * Settings.Breath * Result[SamplePos] * Level[SamplePos] *
      (0.5 + 2.0 * Exp(-(SamplePos / csSynthRate) / csBreathFall));
end;

function SynthBrassNote(var Fft: TSynthFFT; Kind: TSynthBrassKind; Hz: Double; SampleCount: integer;
  const Settings: TSynthBrassSettings; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
var
  Body, Below: TSynthBrassBody;
  Rng: TSynthRandom;
  Spread, Detunes, Late, Mono, Breath: TSynthSignal;
  SidesPower: TSynthChannels;
  Held, PlayerCount, PlayerPos, SamplePos, ChannelPos: integer;
  Doubled: boolean;
  Start, LowestHz, Tuning: Double;
  TubaSides: TSynthSides;
begin
  SampleCount := Max(SampleCount, 0);
  Body := SynthBrassBody(Kind);
  Held := Max(SampleCount - Max(SynthSampleCount(Settings.Ring), 1), 0);
  PlayerCount := Max(Round(Settings.Players), 1);
  SynthRandomInit(Rng, 'brass:' + SeedText + ':' + SynthSeedHz(Hz));
  Spread := SynthSectionSpread(PlayerCount);
  Detunes := SynthSectionCents(Rng, Spread, Settings.Detune, 1.5);
  Late := SynthSectionLate(Rng, PlayerCount, csPlayersLate, False);
  Doubled := (Kind = sbkLowBrass) and (Settings.Tuba > 0);
  if (PlayerCount = 1) and not Doubled then
  begin
    Mono := PlayerNote(Fft, Body, Hz, SampleCount, Held, Settings, Detunes[0], 0, 0.0, Rng, Phrase);
    Breath := BreathNoise(Fft, Body, SampleCount, Held, Settings, Rng);
    for SamplePos := 0 to SampleCount - 1 do Mono[SamplePos] := Mono[SamplePos] + Breath[SamplePos];
    Result := nil;
    SetLength(Result, 1);
    Result[0] := Mono;
    Exit;
  end;
  Result := nil;
  SetLength(Result, 2, SampleCount);
  SidesPower := nil;
  SetLength(SidesPower, 2, SampleCount);
  for PlayerPos := 0 to PlayerCount - 1 do
  begin
    Start := SynthRandomUniform(Rng);
    Mono := PlayerNote(Fft, Body, Hz, SampleCount, Held, Settings, Detunes[PlayerPos], Trunc(Late[PlayerPos]), Start,
      Rng, Phrase);
    SynthAddPlayer(Result, SidesPower, Mono, SynthSectionSides(Spread[PlayerPos], 0.7, PlayerCount));
  end;
  LowestHz := Hz;
  if Doubled then
  begin
    Below := SynthTubaBody;
    if Hz / 2 >= csLowestTuba then LowestHz := Hz / 2;
    Tuning := SynthRandomUniform(Rng, -2, 2);
    Start := SynthRandomUniform(Rng);
    Mono := PlayerNote(Fft, Below, LowestHz, SampleCount, Held, Settings, Tuning, SynthSampleCount(csTubaLate), Start,
      Rng, Phrase);
    // The tuba in the middle, as loud on both sides.
    TubaSides[0] := Settings.Tuba;
    TubaSides[1] := Settings.Tuba;
    SynthAddPlayer(Result, SidesPower, Mono, TubaSides);
  end;
  SynthLevelled(Result, SynthPlayersPower(SidesPower), LowestHz);
  Breath := BreathNoise(Fft, Body, SampleCount, Held, Settings, Rng);
  for ChannelPos := 0 to 1 do
    for SamplePos := 0 to SampleCount - 1 do
      Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] + Breath[SamplePos];
end;

end.
