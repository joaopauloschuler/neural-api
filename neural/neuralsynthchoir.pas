(*
neuralsynthchoir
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

// A choir for Synth scores (the original's choir.py and singing.py): sections of
// singers holding a vowel by formant synthesis, syllables (a soft consonant into a
// vowel, or two vowels), a soloist and a whisper. It sings no words. The vowel is
// five resonances fixed in frequency per kind of voice; a high note takes the
// first formant along; a section's singers each have their own throat, tuning,
// vibrato and entry. A syllable is a line of mouth shapes in time (keys), each
// sample a cross-fade of its two neighbouring keys' wave tables. No cache and no
// global state.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthchoir;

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
  // The vowel, voices, morph and syllable settings' names, in the order of their numbers.
  csSynthVowels: array[0..5] of string = ('ooh', 'aah', 'eeh', 'mm', 'oh', 'ee');
  csSynthVoices: array[0..6] of string = ('mixed', 'men', 'women', 'basses', 'tenors', 'altos', 'sopranos');
  csSynthMorphs: array[0..6] of string = ('none', 'ooh', 'aah', 'eeh', 'mm', 'oh', 'ee');
  csSynthSyllables: array[0..27] of string = ('vowel',
    'la', 'lo', 'loo', 'le', 'lee', 'na', 'no', 'noo', 'ne', 'nee',
    'ma', 'mo', 'moo', 'me', 'mee', 'da', 'do', 'doo', 'de', 'dee',
    'mm-ah', 'mm-oh', 'mm-oo', 'ah-oh', 'oo-ah', 'oh-ah', 'ah-ee');
  // The four kinds of voice, low to high.
  csSynthVoiceKinds: array[0..3] of string = ('basses', 'tenors', 'altos', 'sopranos');
  csSynthMm = 3;

type
  { The settings a choir note reads (the instrument table's, by name): Vowel, Voices, Morph
    and Syllable are the settings' numbers; Soloist: one solo voice. }
  // Coded by Claude (AI).
  TSynthChoirSettings = record
    Vowel, Voices, Morph, Syllable: integer;
    Singers, Attack, Brightness, Vibrato, VibratoSpeed, VibratoDelay, Breath, Detune, Ring, Turn, Whisper: Double;
    Soloist: boolean;
  end;

  // A mouth shape's description: 'v' a vowel, 'h' a consonant held before Vowel, 'r' where its move into Vowel begins.
  // Coded by Claude (AI).
  TSynthMouthShape = record
    Kind, Consonant: char;
    Vowel: integer;
  end;

  // A key's shape: First alone, or Share of the way from First to Second.
  // Coded by Claude (AI).
  TSynthMouthRecipe = record
    First, Second: TSynthMouthShape;
    Share: Double;
    Two: boolean;
  end;

  // A key of the mouth's line: its sample, its shape and the voice's level there.
  // Coded by Claude (AI).
  TSynthMouthKey = record
    At: integer;
    Recipe: TSynthMouthRecipe;
    Level: Double;
  end;
  TSynthMouthKeys = array of TSynthMouthKey;

// The five formants (Hz and bandwidths) of a kind of voice (0 basses to 3 sopranos) singing Vowel at Hz; Throat scales them.
procedure SynthChoirFormants(Kind, Vowel: integer; Hz, Throat: Double; out FormantHz, Widths: TSynthSignal);
{ The harmonic amplitudes of a sung note of Hz (all under 16 kHz) through the formants;
  Cents: the voice this far off the note (the mouth stays shaped for Hz). }
function SynthChoirSpectrum(Kind, Vowel: integer; Hz, Brightness: Double; Throat: Double = 1.0;
  Cents: Double = 0.0): TSynthSignal;
// The kind of voice of each of Singers singing the MIDI note Midi for the voices setting Voices.
function SynthChoirSection(Voices: integer; Midi: Double; Singers: integer): TSynthIndexArray;
{ The mouth's keys over a note of SampleCount samples (Held before its release) for a singer
  Offset samples late: its syllable, and the way to each slurred note that names its own. }
function SynthChoirMouth(SampleCount, Held: integer; const Settings: TSynthChoirSettings; const Phrase: TSynthPhrase;
  Offset: integer = 0): TSynthMouthKeys;
// The syllable's consonant (#0 none) and its one or two vowels (-1: no second).
procedure SynthSyllableParts(Syllable: integer; out Consonant: char; out FirstVowel, SecondVowel: integer);
{ A choir note of SampleCount samples (its last Ring s the release): stereo for a section,
  mono for one singer or a soloist; Phrase: the notes slurred to it (each may name its syllable). }
function SynthChoirNote(var Fft: TSynthFFT; Hz: Double; SampleCount: integer; const Settings: TSynthChoirSettings;
  const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;

implementation

type
  // The filters SungAir applies: per key of the mouth its time, breath and whisper gains per bin; the Hann window.
  // Coded by Claude (AI).
  TSungAirFilters = record
    Times, Window: TSynthSignal;
    Airy, Hushed: TSynthAmplitudeRows;
  end;

  // A formant pair: Hz and bandwidth.
  TFormantPair = array[0..1] of Double;
  TVowelFormants = array[0..4] of TFormantPair;

  // A consonant at the start of a syllable, for a bass (other voices scale its formants).
  // Coded by Claude (AI).
  TConsonant = record
    Letter: char;
    Hold, Move, Level: Double;
    Formants: array[0..2] of TFormantPair;
    Locus: array[0..2] of Double;
    HasZero: boolean;
    Zero: TFormantPair;
    Damp, Burst: Double;
  end;

  // The mouth at a moment: five formants, an antiformant as deep as ZeroDepth, a low-pass as strong as DampDepth.
  // Coded by Claude (AI).
  TMouth = record
    Hz, Width: array[0..4] of Double;
    ZeroHz, ZeroWidth, ZeroDepth, Damp, DampDepth: Double;
  end;

  // A key's wave tables at one pitch, their loudness, and whether they span the singer's pitch swing.
  // Coded by Claude (AI).
  TKeyTables = record
    Tables: TSynthWaveTables;
    Norm: Double;
    Steady, Made: boolean;
  end;

const
  // Formants of sung vowels per kind of voice (basses, tenors, altos, sopranos) and vowel
  // (ooh, aah, eeh, mm, oh, ee): the Csound manual's table for sung voices (after IRCAM's CHANT).
  csFormants: array[0..3, 0..5] of TVowelFormants = (
    (((350, 40), (600, 80), (2400, 100), (2675, 120), (2950, 120)),
     ((600, 60), (1040, 70), (2250, 110), (2450, 120), (2750, 130)),
     ((400, 40), (1620, 80), (2400, 100), (2800, 120), (3100, 120)),
     ((240, 70), (950, 300), (2100, 350), (2700, 400), (3300, 400)),
     ((400, 40), (750, 80), (2400, 100), (2600, 120), (2900, 120)),
     ((250, 60), (1750, 90), (2600, 100), (3050, 120), (3340, 120))),
    (((350, 40), (600, 60), (2700, 100), (2900, 120), (3300, 120)),
     ((650, 80), (1080, 90), (2650, 120), (2900, 130), (3250, 140)),
     ((400, 70), (1700, 80), (2600, 100), (3200, 120), (3580, 120)),
     ((250, 70), (1000, 300), (2200, 350), (2900, 400), (3500, 400)),
     ((400, 40), (800, 80), (2600, 100), (2800, 120), (3000, 120)),
     ((290, 40), (1870, 90), (2800, 100), (3250, 120), (3540, 120))),
    (((325, 50), (700, 60), (2530, 170), (3500, 180), (4950, 200)),
     ((800, 80), (1150, 90), (2800, 120), (3500, 130), (4950, 140)),
     ((400, 60), (1600, 80), (2700, 120), (3300, 150), (4950, 200)),
     ((280, 80), (1100, 320), (2400, 380), (3300, 420), (4500, 450)),
     ((450, 70), (800, 80), (2830, 100), (3500, 130), (4950, 135)),
     ((350, 50), (1700, 100), (2700, 120), (3700, 150), (4950, 200))),
    (((325, 50), (700, 60), (2700, 170), (3800, 180), (4950, 200)),
     ((800, 80), (1150, 90), (2900, 120), (3900, 130), (4950, 140)),
     ((350, 60), (2000, 100), (2800, 120), (3600, 150), (4950, 200)),
     ((300, 80), (1150, 320), (2500, 380), (3500, 420), (4700, 450)),
     ((450, 70), (800, 80), (2830, 100), (3800, 130), (4950, 135)),
     ((270, 60), (2140, 90), (2950, 100), (3900, 120), (4950, 120))));
  // Where each kind of voice sings comfortably, as MIDI notes (E2-G3, D3-E4, A3-C5, E4-E6).
  csComfort: array[0..3, 0..1] of Double = ((40, 55), (50, 64), (57, 72), (64, 88));
  csReach = 4.0;
  csSoft = 2.0;
  csFull = 1.0;
  csPitchRows = 5;
  csBreath = 0.03;
  csVibratoDefaultHz = 5.5;
  csVibratoDefaultDelay = 0.3;
  csConsonants: array[0..3] of TConsonant = (
    (Letter: 'l'; Hold: 0.05; Move: 0.06; Level: 0.5; Formants: ((330, 70), (1150, 140), (2650, 200));
     Locus: (330, 1200, 2650); HasZero: False; Zero: (0, 0); Damp: 0.0; Burst: 0.0),
    (Letter: 'm'; Hold: 0.07; Move: 0.045; Level: 0.35; Formants: ((270, 80), (1350, 300), (2250, 350));
     Locus: (300, 1000, 2300); HasZero: True; Zero: (950, 160); Damp: 1000.0; Burst: 0.0),
    (Letter: 'n'; Hold: 0.06; Move: 0.045; Level: 0.35; Formants: ((270, 80), (1250, 300), (2450, 350));
     Locus: (300, 1700, 2600); HasZero: True; Zero: (1800, 220); Damp: 1300.0; Burst: 0.0),
    (Letter: 'd'; Hold: 0.035; Move: 0.04; Level: 0.07; Formants: ((200, 60), (1200, 400), (2500, 500));
     Locus: (250, 1700, 2650); HasZero: False; Zero: (0, 0); Damp: 350.0; Burst: 0.1));
  // A consonant's formants per kind of voice against a bass's.
  csScale: array[0..3] of Double = (1.0, 1.06, 1.14, 1.2);
  csBurstHz = 2400.0;
  csBurstWidth = 0.25;
  csBurstTop = 3400.0;
  csBurstRise: Double = 0.0015;
  csBurstDecay = 0.003;
  csBurstSeconds: Double = 0.02;
  csVowelGlide = 0.15;
  csSteps = 6;
  csOpen = 0.002;
  csOpened = 0.45;
  csClose = 0.025;
  csEntry = 0.012;
  csTogether = 0.4;
  // The soloist: the singer's formant per kind of voice (Hz, bandwidth, dB at its peak).
  csRing: array[0..3, 0..2] of Double = ((2700.0, 500.0, 9.0), (2900.0, 500.0, 9.0), (3100.0, 550.0, 6.0), (3300.0, 600.0, 6.0));
  csSoloBrighter = 0.15;
  csSoloWider = 1.7;
  csSoloLater = 1.6;
  csSoloGrow = 0.6;
  csSoloScoopLow = 35.0;
  csSoloScoopHigh = 55.0;
  csSoloScoopTime = 0.08;
  csSoloBreath = 1.6;
  csWhisper = 0.8;
  csHop = 256;
  csFrame = 1024;
  // The bins of a frame.
  csBins = csFrame div 2 + 1;
  csNoiseRise: Double = 0.005;

function Consonant(Letter: char): TConsonant;
var
  ConsonantPos: integer;
begin
  for ConsonantPos := 0 to High(csConsonants) do
    if csConsonants[ConsonantPos].Letter = Letter then Exit(csConsonants[ConsonantPos]);
  raise Exception.Create('No consonant ' + Letter + '.');
end;

procedure SynthChoirFormants(Kind, Vowel: integer; Hz, Throat: Double; out FormantHz, Widths: TSynthSignal);
var
  FormantPos: integer;
begin
  FormantHz := nil;
  Widths := nil;
  SetLength(FormantHz, 5);
  SetLength(Widths, 5);
  for FormantPos := 0 to 4 do
  begin
    FormantHz[FormantPos] := csFormants[Kind, Vowel][FormantPos][0] * Throat;
    Widths[FormantPos] := csFormants[Kind, Vowel][FormantPos][1];
  end;
  // Above the first formant the mouth opens: the first formant follows the note.
  if Hz > FormantHz[0] then
  begin
    Widths[0] := Widths[0] * (Hz / FormantHz[0]);
    FormantHz[0] := Hz;
  end;
  FormantHz[1] := Max(FormantHz[1], 1.33 * FormantHz[0]);
end;

function Resonance(Center, Band, Hz: Double): Double; inline;
begin
  Result := Sqr(Center) / Sqrt(Sqr(Sqr(Center) - Sqr(Hz)) + Sqr(Band * Hz));
end;

function SynthChoirSpectrum(Kind, Vowel: integer; Hz, Brightness: Double; Throat: Double; Cents: Double): TSynthSignal;
var
  FormantHz, Widths: TSynthSignal;
  HarmonicPos, FormantPos: integer;
  Number, PartialHz, Gain: Double;
begin
  SynthChoirFormants(Kind, Vowel, Hz, Throat, FormantHz, Widths);
  Result := nil;
  SetLength(Result, SynthHarmonicCount(Hz * 1.05));
  for HarmonicPos := 0 to High(Result) do
  begin
    Number := HarmonicPos + 1;
    PartialHz := Hz * Power(2, Cents / 1200) * Number;
    Gain := Power(Number, -(csSoft + (csFull - csSoft) * EnsureRange(Brightness, 0.0, 1.0)));
    for FormantPos := 0 to 4 do Gain := Gain * Resonance(FormantHz[FormantPos], Widths[FormantPos], PartialHz);
    // A hum: the lips are closed, little but the lowest harmonics gets out.
    if Vowel = csSynthMm then Gain := Gain / (1 + Sqr(PartialHz / 700.0));
    Result[HarmonicPos] := Gain * EnsureRange((16000.0 - Hz * 1.05 * Number) / 2000.0, 0.0, 1.0);
  end;
end;

function SynthChoirSection(Voices: integer; Midi: Double; Singers: integer): TSynthIndexArray;
var
  Kinds, Counts, Order: TSynthIndexArray;
  Share, Wanted: TSynthSignal;
  KindPos, OtherPos, Held, Total, Missing, Nearest, SingerPos: integer;
  ShareSum, Distance, Best: Double;
begin
  Result := nil;
  if Voices >= 3 then
  begin
    SetLength(Result, Singers);
    for SingerPos := 0 to Singers - 1 do Result[SingerPos] := Voices - 3;
    Exit;
  end;
  case Voices of
    1: Kinds := [0, 1];
    2: Kinds := [2, 3];
  else
    Kinds := [0, 1, 2, 3];
  end;
  SetLength(Share, Length(Kinds));
  ShareSum := 0;
  for KindPos := 0 to High(Kinds) do
  begin
    Share[KindPos] := EnsureRange(1 - Max(Max(csComfort[Kinds[KindPos], 0] - Midi, Midi - csComfort[Kinds[KindPos], 1]), 0.0) /
      csReach, 0.0, 1.0);
    ShareSum := ShareSum + Share[KindPos];
  end;
  if ShareSum = 0 then
  begin
    Nearest := 0;
    Best := Infinity;
    for KindPos := 0 to High(Kinds) do
    begin
      Distance := Max(csComfort[Kinds[KindPos], 0] - Midi, Midi - csComfort[Kinds[KindPos], 1]);
      if Distance < Best then
      begin
        Best := Distance;
        Nearest := KindPos;
      end;
    end;
    Share[Nearest] := 1.0;
    ShareSum := 1.0;
  end;
  SetLength(Wanted, Length(Kinds));
  SetLength(Counts, Length(Kinds));
  Total := 0;
  for KindPos := 0 to High(Kinds) do
  begin
    Wanted[KindPos] := Share[KindPos] / ShareSum * Singers;
    Counts[KindPos] := Floor(Wanted[KindPos]);
    Total := Total + Counts[KindPos];
  end;
  // The kinds furthest under their share get the singers left (a stable sort of counts - wanted).
  SetLength(Order, Length(Kinds));
  for KindPos := 0 to High(Kinds) do Order[KindPos] := KindPos;
  for KindPos := 1 to High(Order) do
  begin
    Held := Order[KindPos];
    OtherPos := KindPos - 1;
    while (OtherPos >= 0) and (Counts[Order[OtherPos]] - Wanted[Order[OtherPos]] > Counts[Held] - Wanted[Held]) do
    begin
      Order[OtherPos + 1] := Order[OtherPos];
      Dec(OtherPos);
    end;
    Order[OtherPos + 1] := Held;
  end;
  Missing := Singers - Total;
  for KindPos := 0 to Min(Missing, Length(Order)) - 1 do Inc(Counts[Order[KindPos]]);
  for KindPos := 0 to High(Kinds) do
    for SingerPos := 1 to Counts[KindPos] do
    begin
      SetLength(Result, Length(Result) + 1);
      Result[High(Result)] := Kinds[KindPos];
    end;
end;

procedure SynthSyllableParts(Syllable: integer; out Consonant: char; out FirstVowel, SecondVowel: integer);

  function Spelt(const Part: string): integer;
  begin
    if (Part = 'a') or (Part = 'ah') then Result := 1
    else if (Part = 'o') or (Part = 'oh') then Result := 4
    else if Part = 'oo' then Result := 0
    else if (Part = 'e') or (Part = 'eh') then Result := 2
    else if Part = 'ee' then Result := 5
    else if Part = 'mm' then Result := csSynthMm
    else raise Exception.Create('No vowel ' + Part + '.');
  end;

var
  Name: string;
  Dash: integer;
begin
  Name := csSynthSyllables[Syllable];
  Dash := Pos('-', Name);
  SecondVowel := -1;
  if Dash > 0 then
  begin
    Consonant := #0;
    FirstVowel := Spelt(Copy(Name, 1, Dash - 1));
    SecondVowel := Spelt(Copy(Name, Dash + 1, Length(Name)));
  end
  else
  begin
    Consonant := Name[1];
    FirstVowel := Spelt(Copy(Name, 2, Length(Name)));
  end;
end;

// ----- the mouth: shapes and keys -----

function Shape(Kind: char; Letter: char; Vowel: integer): TSynthMouthShape;
begin
  Result.Kind := Kind;
  Result.Consonant := Letter;
  Result.Vowel := Vowel;
end;

function SameShape(const A, B: TSynthMouthShape): boolean;
begin
  Result := (A.Kind = B.Kind) and (A.Consonant = B.Consonant) and (A.Vowel = B.Vowel);
end;

function SameRecipe(const A, B: TSynthMouthRecipe): boolean;
begin
  Result := (A.Two = B.Two) and SameShape(A.First, B.First);
  if Result and A.Two then Result := SameShape(A.Second, B.Second) and (A.Share = B.Share);
end;

function Single(const A: TSynthMouthShape): TSynthMouthRecipe;
begin
  Result := Default(TSynthMouthRecipe);
  Result.First := A;
end;

function Recipe(const A, B: TSynthMouthShape; Share: Double): TSynthMouthRecipe;
begin
  if Share <= 0 then Exit(Single(A));
  if Share >= 1 then Exit(Single(B));
  Result.First := A;
  Result.Second := B;
  Result.Share := SynthRound(Share, 6);
  Result.Two := True;
end;

// The description a key's recipe ends on (where the mouth is going).
function LastShape(const From: TSynthMouthRecipe): TSynthMouthShape;
begin
  if From.Two then Result := From.Second else Result := From.First;
end;

procedure AddKey(var Keys: TSynthMouthKeys; At: integer; const KeyRecipe: TSynthMouthRecipe; Level: Double);
begin
  SetLength(Keys, Length(Keys) + 1);
  Keys[High(Keys)].At := At;
  Keys[High(Keys)].Recipe := KeyRecipe;
  Keys[High(Keys)].Level := Level;
end;

// Keys for the mouth moving from A to B over Length samples from Start (a raised cosine in csSteps), the level going along.
procedure MoveKeys(var Keys: TSynthMouthKeys; Start, Length: Double; const A, B: TSynthMouthShape; LevelFrom, LevelTo: Double);
var
  StepPos: integer;
  Share: Double;
begin
  for StepPos := 0 to csSteps do
  begin
    Share := 0.5 - 0.5 * Cos(csSynthPi * StepPos / csSteps);
    AddKey(Keys, Round(Start + StepPos * Length / csSteps), Recipe(A, B, Share), LevelFrom + (LevelTo - LevelFrom) * Share);
  end;
end;

function SynthChoirMouth(SampleCount, Held: integer; const Settings: TSynthChoirSettings; const Phrase: TSynthPhrase;
  Offset: integer): TSynthMouthKeys;
type
  TSegment = record
    Start, Syllable, Vowel: integer;
  end;
var
  Segments: array of TSegment;
  Keys: TSynthMouthKeys;
  NotePos, SegmentPos, EndSample, SegmentLength, FirstVowel, SecondVowel, KeyPos, At: integer;
  Letter: char;
  Before, Target: TSynthMouthShape;
  HasBefore: boolean;
  Made: TConsonant;
  Hold, Glide, LevelFrom: Double;
begin
  SetLength(Segments, 1);
  Segments[0].Start := Offset;
  Segments[0].Syllable := Settings.Syllable;
  Segments[0].Vowel := Settings.Vowel;
  for NotePos := 0 to High(Phrase) do
    if Phrase[NotePos].Sung then
    begin
      SetLength(Segments, Length(Segments) + 1);
      Segments[High(Segments)].Start := Phrase[NotePos].StartSample + Offset;
      Segments[High(Segments)].Syllable := Phrase[NotePos].Syllable;
      Segments[High(Segments)].Vowel := Phrase[NotePos].Vowel;
    end;
  Keys := nil;
  for SegmentPos := 0 to High(Segments) do
    with Segments[SegmentPos] do
    begin
      if SegmentPos < High(Segments) then EndSample := Segments[SegmentPos + 1].Start
      else EndSample := Max(Held, Start + 1);
      SegmentLength := EndSample - Start;
      if Syllable = 0 then
      begin
        Letter := #0;
        FirstVowel := Vowel;
        SecondVowel := -1;
      end
      else
        SynthSyllableParts(Syllable, Letter, FirstVowel, SecondVowel);
      HasBefore := Length(Keys) > 0;
      if HasBefore then Before := LastShape(Keys[High(Keys)].Recipe);
      Target := Shape('v', #0, FirstVowel);
      if Letter <> #0 then
      begin
        Made := Consonant(Letter);
        Hold := Made.Hold * csSynthRate;
        if HasBefore then AddKey(Keys, Trunc(Start - csClose * csSynthRate), Single(Before), 1.0);
        AddKey(Keys, Start, Single(Shape('h', Letter, FirstVowel)), Made.Level);
        AddKey(Keys, Trunc(Start + Hold), Single(Shape('h', Letter, FirstVowel)), Made.Level);
        if Made.Burst > 0 then LevelFrom := csOpened else LevelFrom := Made.Level;
        MoveKeys(Keys, Start + Hold + csOpen * csSynthRate, Made.Move * csSynthRate, Shape('r', Letter, FirstVowel), Target,
          LevelFrom, 1.0);
      end
      else if not HasBefore then
        AddKey(Keys, Start, Single(Target), 1.0)
      else if not SameShape(Before, Target) then
      begin
        Glide := Min(csVowelGlide * csSynthRate, 0.4 * SegmentLength);
        MoveKeys(Keys, Start - Glide / 2, Glide, Before, Target, 1.0, 1.0);
      end;
      if SecondVowel >= 0 then
      begin
        Glide := Min(csVowelGlide * csSynthRate, 0.4 * SegmentLength);
        MoveKeys(Keys, Start + Settings.Turn * SegmentLength - Glide / 2, Glide, Target, Shape('v', #0, SecondVowel), 1.0, 1.0);
      end
      else if (SegmentPos = 0) and (Syllable = 0) and (Length(Segments) = 1) and (Settings.Morph > 0) then
        MoveKeys(Keys, 0.15 * Held, 0.7 * Held, Target, Shape('v', #0, Settings.Morph - 1), 1.0, 1.0);
    end;
  Result := nil;
  for KeyPos := 0 to High(Keys) do
  begin
    At := EnsureRange(Keys[KeyPos].At, 0, Max(SampleCount - 1, 0));
    if (Length(Result) > 0) and (At <= Result[High(Result)].At) then
    begin
      if (At < Result[High(Result)].At) or SameRecipe(Keys[KeyPos].Recipe, Result[High(Result)].Recipe) then Continue;
      SetLength(Result, Length(Result) - 1);
    end;
    AddKey(Result, At, Keys[KeyPos].Recipe, Keys[KeyPos].Level);
  end;
end;

// The samples where a stop's burst sounds: where a consonant with a burst opens.
function Bursts(const Keys: TSynthMouthKeys): TSynthIndexArray;
var
  KeyPos: integer;
begin
  Result := nil;
  for KeyPos := 0 to High(Keys) - 1 do
    if (Keys[KeyPos].Recipe.First.Kind = 'h') and (Consonant(Keys[KeyPos].Recipe.First.Consonant).Burst > 0) and
      (Keys[KeyPos + 1].Recipe.First.Kind = 'r') then
    begin
      SetLength(Result, Length(Result) + 1);
      Result[High(Result)] := Keys[KeyPos].At;
    end;
end;

// Key KeyPos's share of the mouth at sample At (straight lines between keys; the first alone before it, the last after it).
function KeyShare(const Times: TSynthSignal; KeyPos: integer; At: Double): Double;
var
  Last: integer;
begin
  Last := High(Times);
  if At <= Times[0] then
  begin
    if KeyPos = 0 then Exit(1.0) else Exit(0.0);
  end;
  if At >= Times[Last] then
  begin
    if KeyPos = Last then Exit(1.0) else Exit(0.0);
  end;
  Result := 0.0;
  if (KeyPos > 0) and (At >= Times[KeyPos - 1]) and (At <= Times[KeyPos]) then
    Result := (At - Times[KeyPos - 1]) / (Times[KeyPos] - Times[KeyPos - 1])
  else if (KeyPos < Last) and (At >= Times[KeyPos]) and (At <= Times[KeyPos + 1]) then
    Result := (Times[KeyPos + 1] - At) / (Times[KeyPos + 1] - Times[KeyPos]);
end;

// ----- shapes of the mouth -----

procedure OpenedForNote(var Made: TMouth; Hz: Double);
begin
  if Hz > Made.Hz[0] then
  begin
    Made.Width[0] := Made.Width[0] * (Hz / Made.Hz[0]);
    Made.Hz[0] := Hz;
  end;
  Made.Hz[1] := Max(Made.Hz[1], 1.33 * Made.Hz[0]);
end;

// The shape a key's description names, for one singer of Kind with Throat, on a note of Hz.
function MouthOf(const Desc: TSynthMouthShape; Kind: integer; Hz, Throat: Double): TMouth;
var
  FormantHz, Widths: TSynthSignal;
  Vowel: TMouth;
  Made: TConsonant;
  Scale: Double;
  FormantPos: integer;
begin
  SynthChoirFormants(Kind, Desc.Vowel, Hz, Throat, FormantHz, Widths);
  Vowel := Default(TMouth);
  for FormantPos := 0 to 4 do
  begin
    Vowel.Hz[FormantPos] := FormantHz[FormantPos];
    Vowel.Width[FormantPos] := Widths[FormantPos];
  end;
  Vowel.ZeroHz := 1000.0;
  Vowel.ZeroWidth := 200.0;
  Vowel.Damp := 700.0;
  if Desc.Vowel = csSynthMm then Vowel.DampDepth := 1.0;
  if Desc.Kind = 'v' then Exit(Vowel);
  Made := Consonant(Desc.Consonant);
  Scale := csScale[Kind] * Throat;
  Result := Vowel;
  Result.ZeroHz := 1000.0;
  Result.ZeroWidth := 200.0;
  Result.ZeroDepth := 0.0;
  Result.Damp := 1000.0;
  Result.DampDepth := 0.0;
  if Desc.Kind = 'h' then
  begin
    for FormantPos := 0 to 2 do
    begin
      Result.Hz[FormantPos] := Made.Formants[FormantPos][0] * Scale;
      Result.Width[FormantPos] := Made.Formants[FormantPos][1] * Scale;
    end;
    for FormantPos := 3 to 4 do Result.Width[FormantPos] := 2 * Vowel.Width[FormantPos];
    OpenedForNote(Result, Hz);
    if Made.HasZero then
    begin
      Result.ZeroHz := Made.Zero[0] * Scale;
      Result.ZeroWidth := Made.Zero[1] * Scale;
      Result.ZeroDepth := 1.0;
    end;
    if Made.Damp > 0 then
    begin
      Result.Damp := Made.Damp * Scale;
      Result.DampDepth := 1.0;
    end;
    Exit;
  end;
  for FormantPos := 0 to 2 do Result.Hz[FormantPos] := Made.Locus[FormantPos] * Scale;
  OpenedForNote(Result, Hz);
end;

// The shape From.Share of the way from From.First to From.Second (formants move in a straight line in Hz).
function Resolved(const From: TSynthMouthRecipe; Kind: integer; Hz, Throat: Double): TMouth;
var
  A, B: TMouth;
  FormantPos: integer;
  U: Double;
begin
  A := MouthOf(From.First, Kind, Hz, Throat);
  if not From.Two then Exit(A);
  B := MouthOf(From.Second, Kind, Hz, Throat);
  U := From.Share;
  for FormantPos := 0 to 4 do
  begin
    Result.Hz[FormantPos] := A.Hz[FormantPos] + (B.Hz[FormantPos] - A.Hz[FormantPos]) * U;
    Result.Width[FormantPos] := A.Width[FormantPos] + (B.Width[FormantPos] - A.Width[FormantPos]) * U;
  end;
  if A.ZeroDepth <> 0 then
  begin
    Result.ZeroHz := A.ZeroHz;
    Result.ZeroWidth := A.ZeroWidth;
  end
  else
  begin
    Result.ZeroHz := B.ZeroHz;
    Result.ZeroWidth := B.ZeroWidth;
  end;
  Result.ZeroDepth := A.ZeroDepth + (B.ZeroDepth - A.ZeroDepth) * U;
  if (A.DampDepth <> 0) and (B.DampDepth = 0) then Result.Damp := A.Damp
  else if A.DampDepth = 0 then Result.Damp := B.Damp
  else Result.Damp := A.Damp + (B.Damp - A.Damp) * U;
  Result.DampDepth := A.DampDepth + (B.DampDepth - A.DampDepth) * U;
end;

// The mouth's gain at Hz: the five resonances, the antiformant and the low-pass.
function MouthGain(const Made: TMouth; Hz: Double): Double;
var
  FormantPos: integer;
begin
  Result := 1.0;
  for FormantPos := 0 to 4 do Result := Result * Resonance(Made.Hz[FormantPos], Made.Width[FormantPos], Hz);
  if Made.ZeroDepth <> 0 then
    Result := Result * (1 - Made.ZeroDepth + Made.ZeroDepth *
      Sqrt(Sqr(Sqr(Made.ZeroHz) - Sqr(Hz)) + Sqr(Made.ZeroWidth * Hz)) / Sqr(Made.ZeroHz));
  if Made.DampDepth <> 0 then
    Result := Result * (1 - Made.DampDepth + Made.DampDepth / (1 + Sqr(Hz / Made.Damp)));
end;

{ As SynthChoirSpectrum for a mouth of any shape; Solo: with the soloist's singer's
  formant of Kind. }
function MouthHarmonics(const Made: TMouth; Hz, Brightness, Cents: Double; Solo: boolean; Kind: integer): TSynthSignal;
var
  HarmonicPos: integer;
  Number, PartialHz, Gain: Double;
begin
  Result := nil;
  SetLength(Result, SynthHarmonicCount(Hz * 1.05));
  for HarmonicPos := 0 to High(Result) do
  begin
    Number := HarmonicPos + 1;
    PartialHz := Hz * Power(2, Cents / 1200) * Number;
    Gain := Power(Number, -(csSoft + (csFull - csSoft) * EnsureRange(Brightness, 0.0, 1.0))) * MouthGain(Made, PartialHz);
    if Solo then
      Gain := Gain * (1 + (Power(10, csRing[Kind, 2] / 20) - 1) /
        Sqrt(1 + Sqr((Sqr(PartialHz) - Sqr(csRing[Kind, 0])) / (csRing[Kind, 1] * PartialHz))));
    Result[HarmonicPos] := Gain * EnsureRange((16000.0 - Hz * 1.05 * Number) / 2000.0, 0.0, 1.0);
  end;
end;

// ----- one singer -----

{ A choir singer's pitch in cents around its own tuning: a scoop into the note, a slow
  wander, and after its delay the vibrato (a section's singer at its own speed, depth, delay). }
function SingerCents(SampleCount: integer; const Settings: TSynthChoirSettings; var Rng: TSynthRandom; Offset: integer;
  Alone: boolean): TSynthSignal;
const
  csWanderDepths: array[0..2] of Double = (3.0, 2.0, 1.2);
var
  Speed, Depth, Delay, VibratoPhase: Double;
begin
  Result := SynthScoopCents(SampleCount, Offset, 0.0, SynthRandomUniform(Rng, 10.0, 35.0), 0.06);
  SynthAddDrift(Result, Rng, csWanderDepths, 0.3, 2.6, Offset);
  if Alone then
  begin
    Speed := Settings.VibratoSpeed;
    Depth := 1.0;
    Delay := Settings.VibratoDelay;
  end
  else
  begin
    Speed := SynthRandomUniform(Rng, 4.8, 6.2) * (Settings.VibratoSpeed / csVibratoDefaultHz);
    Depth := SynthRandomUniform(Rng, 0.5, 1.2);
    Delay := SynthRandomUniform(Rng, 0.2, 0.6) * (Settings.VibratoDelay / csVibratoDefaultDelay);
  end;
  VibratoPhase := SynthRandomUniform(Rng);
  if Settings.Vibrato > 0 then SynthAddVibrato(Result, Settings.Vibrato * Depth, Speed, Delay, 0.5, VibratoPhase, Offset);
end;

// A soloist's pitch in cents: a scoop up into the note, a slow wander, a vibrato wider and later, its depth breathing.
function SoloCents(SampleCount: integer; const Settings: TSynthChoirSettings; var Rng: TSynthRandom;
  Offset: integer): TSynthSignal;
const
  csWanderDepths: array[0..2] of Double = (3.0, 2.0, 1.2);
var
  BreathHz, BreathPhase, VibratoPhase, Delay, Depth, Seconds: Double;
  SamplePos: integer;
begin
  Result := SynthScoopCents(SampleCount, Offset, 0.0, SynthRandomUniform(Rng, csSoloScoopLow, csSoloScoopHigh),
    csSoloScoopTime);
  SynthAddDrift(Result, Rng, csWanderDepths, 0.3, 2.6, Offset);
  if Settings.Vibrato > 0 then
  begin
    BreathHz := SynthRandomUniform(Rng, 0.25, 0.45);
    BreathPhase := SynthRandomUniform(Rng);
    Delay := csSoloLater * Settings.VibratoDelay;
    VibratoPhase := SynthRandomUniform(Rng);
    for SamplePos := 0 to SampleCount - 1 do
    begin
      Seconds := (SamplePos - Offset) / csSynthRate;
      Depth := csSoloWider * Settings.Vibrato * (1 + 0.12 * Sin(2 * csSynthPi * (BreathHz * Seconds + BreathPhase)));
      Result[SamplePos] := Result[SamplePos] + Depth * EnsureRange((Seconds - Delay) / csSoloGrow, 0.0, 1.0) *
        Sin(2 * csSynthPi * (Settings.VibratoSpeed * Seconds + VibratoPhase));
    end;
  end;
end;

// A singer's level: Entry s rise from Offset, the release from Held, a slow 6 % swell.
function SingerLevel(SampleCount, Held: integer; Entry: Double; Offset: integer; var Rng: TSynthRandom): TSynthSignal;
var
  Fall: TSynthSignal;
  SwellHz, SwellPhase: Double;
  SamplePos: integer;
begin
  Result := SynthRaisedCosine(SampleCount, SynthSampleCount(Entry), Offset);
  Fall := SynthRaisedCosine(SampleCount, SampleCount - Held, Held);
  SwellHz := SynthRandomUniform(Rng, 0.2, 0.9);
  SwellPhase := SynthRandomUniform(Rng);
  for SamplePos := 0 to SampleCount - 1 do
    Result[SamplePos] := Result[SamplePos] * (1 - Fall[SamplePos]) *
      (1 + 0.06 * Sin(2 * csSynthPi * (SwellHz * SamplePos / csSynthRate + SwellPhase)));
end;

{ One choir singer's held vowel (Step 345's choir): mono, the held part as loud whatever the
  pitch, vowel and kind of voice; with a morph the mouth turns to another vowel over the middle. }
function PlainSinger(var Fft: TSynthFFT; Kind: integer; Hz: Double; SampleCount, Held: integer;
  const Settings: TSynthChoirSettings; Offset: integer; Alone: boolean; var Rng: TSynthRandom;
  const Phrase: TSynthPhrase): TSynthSignal;
var
  Throat, Attack: Double;
  Level, Cents, Offsets, Row, Phase, MorphShare, Tone: TSynthSignal;
  SamplePos: integer;

  function Sung(Vowel: integer; VoiceHz: Double; First, Last: integer): TSynthSignal;
  var
    Spectra: TSynthAmplitudeRows;
    RowPos, VoicePos: integer;
    Norm: Double;
  begin
    SetLength(Spectra, csPitchRows);
    for RowPos := 0 to csPitchRows - 1 do
      Spectra[RowPos] := SynthChoirSpectrum(Kind, Vowel, VoiceHz, Settings.Brightness, Throat, Offsets[RowPos]);
    Norm := SynthHarmonicsLoudness(Spectra[csPitchRows div 2], VoiceHz);
    Result := SynthReadTables(SynthWaveTables(Fft, Spectra), Phase, Row, First, Last);
    for VoicePos := 0 to High(Result) do Result[VoicePos] := Result[VoicePos] / Norm;
  end;

  function Voiced(Semitones: Double; First, Last: integer): TSynthSignal;
  var
    VoiceHz: Double;
    Morphed: TSynthSignal;
    VoicePos: integer;
  begin
    if Semitones <> 0 then VoiceHz := Hz * Power(2, Semitones / 12) else VoiceHz := Hz;
    Result := Sung(Settings.Vowel, VoiceHz, First, Last);
    if Settings.Morph > 0 then
    begin
      Morphed := Sung(Settings.Morph - 1, VoiceHz, First, Last);
      for VoicePos := 0 to High(Result) do
        Result[VoicePos] := Result[VoicePos] + MorphShare[First + VoicePos] * (Morphed[VoicePos] - Result[VoicePos]);
    end;
  end;

begin
  if Alone then
  begin
    Throat := 1.0;
    Attack := Settings.Attack;
  end
  else
  begin
    Throat := SynthRandomUniform(Rng, 0.96, 1.04);
    Attack := Settings.Attack * SynthRandomUniform(Rng, 0.8, 1.3);
  end;
  Level := SingerLevel(SampleCount, Held, Attack, Offset, Rng);
  Cents := SingerCents(SampleCount, Settings, Rng, Offset, Alone);
  SynthPitchRows(Cents, csPitchRows, Offsets, Row);
  Phase := SynthPlayerPhase(Hz, Cents, Phrase, Offset, SynthRandomUniform(Rng));
  // The mouth moves from one vowel to the other over the middle of the held note.
  if Settings.Morph > 0 then MorphShare := SynthRaisedCosine(SampleCount, Max(Trunc(0.7 * Held), 1), Trunc(0.15 * Held));
  if Length(Phrase) > 0 then Tone := SynthPhraseTone(SampleCount, Phrase, Offset, @Voiced)
  else Tone := Voiced(0.0, 0, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do Tone[SamplePos] := Tone[SamplePos] * Level[SamplePos];
  Result := Tone;
end;

{ One singer singing the mouth's keys (syllables, a soloist): the voiced tone, and apart
  from it in Burst the bursts of its stops (which a whisper keeps). }
function SyllableSinger(var Fft: TSynthFFT; Kind: integer; Hz: Double; SampleCount, Held: integer;
  const Settings: TSynthChoirSettings; Offset: integer; Alone, Solo: boolean; var Rng: TSynthRandom;
  const Phrase: TSynthPhrase; out Burst: TSynthSignal): TSynthSignal;
var
  Keys: TSynthMouthKeys;
  Times, Level, Cents, Offsets, Row, Phase, Tone, Noise, Rise, Levels: TSynthSignal;
  Made: array of TKeyTables;
  MadeHz: TSynthSignal;
  Throat, Entry, Brightness, Scale: Double;
  KeyPos, SamplePos, BurstPos, Size, At: integer;
  BurstAt: TSynthIndexArray;

  function KeyTables(KeyPos: integer; VoiceHz: Double): TKeyTables;
  var
    Shaped: TMouth;
    Spectra: TSynthAmplitudeRows;
    RowPos: integer;
  begin
    if Made[KeyPos].Made and (MadeHz[KeyPos] = VoiceHz) then Exit(Made[KeyPos]);
    Shaped := Resolved(Keys[KeyPos].Recipe, Kind, VoiceHz, Throat);
    Result.Steady := (not Keys[KeyPos].Recipe.Two) and (Keys[KeyPos].Recipe.First.Kind = 'v');
    // Across the singer's pitch swing for a held vowel; one row for the short shapes of a consonant or a glide.
    if Result.Steady then
    begin
      SetLength(Spectra, csPitchRows);
      for RowPos := 0 to csPitchRows - 1 do
        Spectra[RowPos] := MouthHarmonics(Shaped, VoiceHz, Brightness, Offsets[RowPos], Solo, Kind);
    end
    else
    begin
      SetLength(Spectra, 1);
      Spectra[0] := MouthHarmonics(Shaped, VoiceHz, Brightness, 0.0, Solo, Kind);
    end;
    Result.Tables := SynthWaveTables(Fft, Spectra);
    Result.Norm := SynthHarmonicsLoudness(Spectra[Length(Spectra) div 2], VoiceHz);
    Result.Made := True;
    Made[KeyPos] := Result;
    MadeHz[KeyPos] := VoiceHz;
  end;

  function Voiced(Semitones: Double; First, Last: integer): TSynthSignal;
  var
    VoiceHz: Double;
    Low, High, Pos: integer;
    Tables: TKeyTables;
    Key: integer;
  begin
    if Semitones <> 0 then VoiceHz := Hz * Power(2, Semitones / 12) else VoiceHz := Hz;
    Result := nil;
    SetLength(Result, Last - First);
    for Key := 0 to System.High(Keys) do
    begin
      if Key > 0 then Low := Max(First, Trunc(Times[Key - 1])) else Low := First;
      if Key < System.High(Keys) then High := Min(Last, Trunc(Times[Key + 1]) + 1) else High := Last;
      if High <= Low then Continue;
      Tables := KeyTables(Key, VoiceHz);
      for Pos := Low to High - 1 do
        if Tables.Steady then
          Result[Pos - First] := Result[Pos - First] + KeyShare(Times, Key, Pos) *
            SynthTableSample(Tables.Tables, Phase[Pos], Row[Pos]) / Tables.Norm
        else
          Result[Pos - First] := Result[Pos - First] + KeyShare(Times, Key, Pos) *
            SynthTableSample(Tables.Tables, Phase[Pos]) / Tables.Norm;
    end;
  end;

begin
  if Alone then Throat := 1.0 else Throat := SynthRandomUniform(Rng, 0.96, 1.04);
  Keys := SynthChoirMouth(SampleCount, Held, Settings, Phrase, Offset);
  SetLength(Made, Length(Keys));
  SetLength(MadeHz, Length(Keys));
  if Keys[0].Recipe.First.Kind = 'h' then Entry := csEntry
  else if Alone then Entry := Settings.Attack
  else Entry := Settings.Attack * SynthRandomUniform(Rng, 0.8, 1.3);
  SetLength(Times, Length(Keys));
  SetLength(Levels, Length(Keys));
  for KeyPos := 0 to High(Keys) do
  begin
    Times[KeyPos] := Keys[KeyPos].At;
    Levels[KeyPos] := Keys[KeyPos].Level;
  end;
  Level := SingerLevel(SampleCount, Held, Entry, Offset, Rng);
  for SamplePos := 0 to SampleCount - 1 do Level[SamplePos] := Level[SamplePos] * SynthInterp(SamplePos, Times, Levels);
  if Solo then Cents := SoloCents(SampleCount, Settings, Rng, Offset)
  else Cents := SingerCents(SampleCount, Settings, Rng, Offset, Alone);
  SynthPitchRows(Cents, csPitchRows, Offsets, Row);
  Phase := SynthPlayerPhase(Hz, Cents, Phrase, Offset, SynthRandomUniform(Rng));
  Brightness := Settings.Brightness;
  if Solo then Brightness := Brightness + csSoloBrighter;
  if Length(Phrase) > 0 then Tone := SynthPhraseTone(SampleCount, Phrase, Offset, @Voiced)
  else Tone := Voiced(0.0, 0, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do Tone[SamplePos] := Tone[SamplePos] * Level[SamplePos];
  Result := Tone;
  Burst := nil;
  SetLength(Burst, SampleCount);
  BurstAt := Bursts(Keys);
  for BurstPos := 0 to High(BurstAt) do
  begin
    At := BurstAt[BurstPos];
    Size := Min(SynthSampleCount(csBurstSeconds), SampleCount - At);
    if Size > 8 then
    begin
      Scale := csScale[Kind] * Throat;
      Noise := SynthBandNoise(Fft, Rng, Size, csBurstHz * Scale, csBurstWidth, csBurstTop * Scale);
      Rise := SynthRaisedCosine(Size, SynthSampleCount(csBurstRise));
      for SamplePos := 0 to Size - 1 do
        Burst[At + SamplePos] := Burst[At + SamplePos] + Consonant('d').Burst * Noise[SamplePos] *
          Exp(-SamplePos / (csBurstDecay * csSynthRate)) * Rise[SamplePos];
    end;
  end;
end;

// ----- breath and whisper -----

{ The air of Step 345's choir: noise through the vowel's formants (of the first singer's
  kind, three times as broad), following the singers' Power, a little more as they begin. }
function PlainBreath(var Fft: TSynthFFT; Kind: integer; Hz: Double; SampleCount: integer;
  const Settings: TSynthChoirSettings; const Power: TSynthSignal; var Rng: TSynthRandom): TSynthSignal;
var
  FormantHz, Widths, Rise: TSynthSignal;
  Hummed, Rms: Double;
  SamplePos: integer;

  function BreathGain(GainHz: Double): Double;
  var
    Clamped: Double;
    FormantPos: integer;
  begin
    Clamped := Max(GainHz, 1.0);
    Result := 1 / Sqrt(1 + Math.Power(900.0 / Clamped, 4)) / Sqrt(1 + Math.Power(Clamped / 9000.0, 4));
    for FormantPos := 0 to 4 do Result := Result * Resonance(FormantHz[FormantPos], 3 * Widths[FormantPos], Clamped);
  end;

begin
  SynthChoirFormants(Kind, Settings.Vowel, Hz, 1.0, FormantHz, Widths);
  Result := SynthFiltered(Fft, SynthRandomNormals(Rng, SampleCount), @BreathGain);
  Rms := Max(SynthRms(Result), 1e-12);
  // Little air passes closed lips.
  if (Settings.Vowel = csSynthMm) and (Settings.Morph = 0) then Hummed := 0.3 else Hummed := 1.0;
  Rise := SynthRaisedCosine(SampleCount, SynthSampleCount(csNoiseRise));
  for SamplePos := 0 to SampleCount - 1 do
    Result[SamplePos] := Hummed * csBreath * Settings.Breath * Result[SamplePos] / Rms * Sqrt(Max(Power[SamplePos], 0.0)) *
      (1 + 1.5 * Exp(-(SamplePos / csSynthRate) / 0.15)) * Rise[SamplePos];
end;

{ The filters of the air in the voices of a syllable note, per key of the mouth: breath and
  whisper gain per bin of a 1024-sample frame; and the frames' Hann window. Draws nothing. }
function SungAirFilters(Kind: integer; Hz: Double; SampleCount, Held: integer; const Settings: TSynthChoirSettings;
  const Phrase: TSynthPhrase; Breath, Whisper: Double): TSungAirFilters;
var
  Keys: TSynthMouthKeys;
  Bins: TSynthSignal;
  Shaped, Wide: TMouth;
  KeyPos, BinPos, SamplePos, FormantPos: integer;
  Hummed, AiryRms, HushedRms: Double;
begin
  Result := Default(TSungAirFilters);
  Keys := SynthChoirMouth(SampleCount, Held, Settings, Phrase);
  SetLength(Result.Times, Length(Keys));
  for KeyPos := 0 to High(Keys) do Result.Times[KeyPos] := Keys[KeyPos].At;
  SetLength(Bins, csBins);
  for BinPos := 0 to csBins - 1 do Bins[BinPos] := Max(BinPos * csSynthRate / csFrame, 1.0);
  SetLength(Result.Airy, Length(Keys));
  SetLength(Result.Hushed, Length(Keys));
  for KeyPos := 0 to High(Keys) do
  begin
    Shaped := Resolved(Keys[KeyPos].Recipe, Kind, Hz, 1.0);
    if Shaped.DampDepth > 0.5 then Hummed := 0.3 else Hummed := 1.0;
    SetLength(Result.Airy[KeyPos], csBins);
    SetLength(Result.Hushed[KeyPos], csBins);
    AiryRms := 0;
    HushedRms := 0;
    for BinPos := 0 to csBins - 1 do
    begin
      Wide := Shaped;
      for FormantPos := 0 to 4 do Wide.Width[FormantPos] := 3 * Shaped.Width[FormantPos];
      Wide.ZeroDepth := 0;
      Wide.DampDepth := 0;
      Result.Airy[KeyPos][BinPos] := MouthGain(Wide, Bins[BinPos]) / Sqrt(1 + Math.Power(900.0 / Bins[BinPos], 4)) /
        Sqrt(1 + Math.Power(Bins[BinPos] / 9000.0, 4));
      Wide := Shaped;
      for FormantPos := 0 to 4 do Wide.Width[FormantPos] := 1.5 * Shaped.Width[FormantPos];
      Result.Hushed[KeyPos][BinPos] := MouthGain(Wide, Bins[BinPos]) / Sqrt(1 + Math.Power(250.0 / Bins[BinPos], 4)) /
        Sqrt(1 + Math.Power(Bins[BinPos] / 10000.0, 4));
      AiryRms := AiryRms + Sqr(Result.Airy[KeyPos][BinPos]);
      HushedRms := HushedRms + Sqr(Result.Hushed[KeyPos][BinPos]);
    end;
    AiryRms := Max(Sqrt(AiryRms / csBins), 1e-30);
    HushedRms := Max(Sqrt(HushedRms / csBins), 1e-30);
    for BinPos := 0 to csBins - 1 do
    begin
      Result.Airy[KeyPos][BinPos] := Hummed * Breath * csBreath * Result.Airy[KeyPos][BinPos] / AiryRms;
      Result.Hushed[KeyPos][BinPos] := Whisper * csWhisper * Result.Hushed[KeyPos][BinPos] / HushedRms;
    end;
  end;
  SetLength(Result.Window, csFrame);
  for SamplePos := 0 to csFrame - 1 do Result.Window[SamplePos] := 0.5 - 0.5 * Cos(2 * csSynthPi * SamplePos / csFrame);
end;

{ The air in the voices of a syllable note: white noise through Filters (a short-time Fourier
  filter: Hann frames of 1024 at a hop of 256), following Power. }
function SungAir(var Fft: TSynthFFT; const Filters: TSungAirFilters; SampleCount: integer; const Power: TSynthSignal;
  var Rng: TSynthRandom): TSynthSignal;
var
  Noise, Frame, Re, Im, Part, Output, Rise, Shares: TSynthSignal;
  KeyPos, BinPos, FrameCount, FramePos, SamplePos: integer;
  Centre, Lift, Gain: Double;
begin
  FrameCount := (SampleCount + csFrame) div csHop + 2;
  Noise := SynthRandomNormals(Rng, (FrameCount - 1) * csHop + csFrame);
  SetLength(Output, (FrameCount + csFrame div csHop) * csHop);
  SetLength(Frame, csFrame);
  SetLength(Shares, Length(Filters.Times));
  for FramePos := 0 to FrameCount - 1 do
  begin
    for SamplePos := 0 to csFrame - 1 do Frame[SamplePos] := Noise[FramePos * csHop + SamplePos] * Filters.Window[SamplePos];
    SynthRealFFT(Fft, Frame, Re, Im);
    Centre := csHop * FramePos - csFrame / 2;
    for KeyPos := 0 to High(Filters.Times) do Shares[KeyPos] := KeyShare(Filters.Times, KeyPos, Centre);
    Lift := 1 + 1.5 * Exp(-Max(Centre, 0.0) / (0.15 * csSynthRate));
    for BinPos := 0 to csBins - 1 do
    begin
      Gain := 0;
      for KeyPos := 0 to High(Filters.Times) do
        Gain := Gain + Lift * Shares[KeyPos] * Filters.Airy[KeyPos][BinPos] + Shares[KeyPos] * Filters.Hushed[KeyPos][BinPos];
      Re[BinPos] := Re[BinPos] * Gain;
      Im[BinPos] := Im[BinPos] * Gain;
    end;
    Part := SynthInverseRealFFT(Fft, Re, Im, csFrame);
    for SamplePos := 0 to csFrame - 1 do
      Output[FramePos * csHop + SamplePos] := Output[FramePos * csHop + SamplePos] + Part[SamplePos] * Filters.Window[SamplePos];
  end;
  Rise := SynthRaisedCosine(SampleCount, SynthSampleCount(csNoiseRise));
  Result := nil;
  SetLength(Result, SampleCount);
  // Hann frames at a quarter's hop add up to 1.5.
  for SamplePos := 0 to SampleCount - 1 do
    Result[SamplePos] := Output[csFrame + SamplePos] / 1.5 * Sqrt(Max(Power[SamplePos], 0.0)) * Rise[SamplePos];
end;

// ----- the note -----

function SmoothedPower(const Mono: TSynthSignal; Hz: Double): TSynthSignal;
var
  SamplePos: integer;
begin
  Result := nil;
  SetLength(Result, Length(Mono));
  for SamplePos := 0 to High(Mono) do Result[SamplePos] := Sqr(Mono[SamplePos]);
  Result := SynthPeriodSmoothed(Result, Hz);
end;

function SynthChoirNote(var Fft: TSynthFFT; Hz: Double; SampleCount: integer; const Settings: TSynthChoirSettings;
  const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
var
  Rng: TSynthRandom;
  Kinds: TSynthIndexArray;
  Spread, Tuned, Late, Places, Mono, Burst, Power, Air, Pops0, Pops1: TSynthSignal;
  SidesPower: TSynthChannels;
  Held, SingerCount, SingerPos, SamplePos, ChannelPos, NotePos: integer;
  Plain, Solo, WithConsonant: boolean;
  Together, Voiced, Breath, Hushed: Double;
  Letter: char;
  FirstVowel, SecondVowel: integer;
  Sides: TSynthSides;
  AirFilters: TSungAirFilters;
begin
  SampleCount := Max(SampleCount, 0);
  Solo := Settings.Soloist;
  Plain := (Settings.Syllable = 0) and not Solo and (Settings.Whisper = 0);
  for NotePos := 0 to High(Phrase) do
    if Phrase[NotePos].Sung then Plain := False;
  Held := Max(SampleCount - Max(SynthSampleCount(Settings.Ring), 1), 0);
  if Solo then SingerCount := 1 else SingerCount := Max(Round(Settings.Singers), 1);
  SynthRandomInit(Rng, 'choir:' + SeedText + ':' + SynthSeedHz(Hz));
  Kinds := SynthChoirSection(Settings.Voices, 69 + 12 * Log2(Hz / 440.0), SingerCount);
  Spread := SynthSectionSpread(SingerCount);
  Tuned := SynthSectionCents(Rng, Spread, Settings.Detune, 2.0);
  for SingerPos := 0 to SingerCount - 1 do Tuned[SingerPos] := Hz * Math.Power(2, Tuned[SingerPos] / 1200);
  WithConsonant := False;
  if Settings.Syllable > 0 then
  begin
    SynthSyllableParts(Settings.Syllable, Letter, FirstVowel, SecondVowel);
    WithConsonant := Letter <> #0;
  end;
  // The singers of a section are closer together on a consonant than on a vowel.
  if WithConsonant and not Plain then Together := csTogether else Together := 1.0;
  Late := SynthSectionLate(Rng, SingerCount, Min(0.07, 0.4 * Settings.Attack) * Together, True);
  Voiced := Cos(0.5 * csSynthPi * Settings.Whisper);
  Hushed := Sin(0.5 * csSynthPi * Settings.Whisper);
  Breath := Settings.Breath;
  if Solo then Breath := Breath * csSoloBreath;
  if SingerCount = 1 then
  begin
    if Plain then
    begin
      Mono := PlainSinger(Fft, Kinds[0], Tuned[0], SampleCount, Held, Settings, 0, True, Rng, Phrase);
      Air := PlainBreath(Fft, Kinds[0], Hz, SampleCount, Settings, SmoothedPower(Mono, Hz), Rng);
      for SamplePos := 0 to SampleCount - 1 do Mono[SamplePos] := Mono[SamplePos] + Air[SamplePos];
    end
    else
    begin
      Mono := SyllableSinger(Fft, Kinds[0], Tuned[0], SampleCount, Held, Settings, 0, True, Solo, Rng, Phrase, Burst);
      Air := SungAir(Fft, SungAirFilters(Kinds[0], Hz, SampleCount, Held, Settings, Phrase, Breath, Hushed), SampleCount,
        SmoothedPower(Mono, Hz), Rng);
      for SamplePos := 0 to SampleCount - 1 do
        Mono[SamplePos] := Mono[SamplePos] * Voiced + Burst[SamplePos] + Air[SamplePos];
    end;
    Result := nil;
    SetLength(Result, 1);
    Result[0] := Mono;
    Exit;
  end;
  Result := nil;
  SetLength(Result, 2, SampleCount);
  SidesPower := nil;
  SetLength(SidesPower, 2, SampleCount);
  SetLength(Pops0, SampleCount);
  SetLength(Pops1, SampleCount);
  // The kinds of voice stand mixed, not basses left and sopranos right.
  Places := SynthRandomPermutation(Rng, Spread);
  for SingerPos := 0 to SingerCount - 1 do
  begin
    if Plain then
      Mono := PlainSinger(Fft, Kinds[SingerPos], Tuned[SingerPos], SampleCount, Held, Settings, Trunc(Late[SingerPos]),
        False, Rng, Phrase)
    else
      Mono := SyllableSinger(Fft, Kinds[SingerPos], Tuned[SingerPos], SampleCount, Held, Settings, Trunc(Late[SingerPos]),
        False, False, Rng, Phrase, Burst);
    Sides := SynthSectionSides(Places[SingerPos], 0.8, SingerCount);
    SynthAddPlayer(Result, SidesPower, Mono, Sides);
    if not Plain then
      for SamplePos := 0 to SampleCount - 1 do
      begin
        Pops0[SamplePos] := Pops0[SamplePos] + Burst[SamplePos] * Sides[0];
        Pops1[SamplePos] := Pops1[SamplePos] + Burst[SamplePos] * Sides[1];
      end;
  end;
  SynthLevelledSides(Result, SidesPower, Hz);
  Power := SynthPeriodSmoothed(SynthPlayersPower(SidesPower), Hz);
  // Both sides' air passes the same filters (each its own noise).
  if not Plain then AirFilters := SungAirFilters(Kinds[0], Hz, SampleCount, Held, Settings, Phrase, Breath, Hushed);
  for ChannelPos := 0 to 1 do
  begin
    if Plain then
    begin
      Air := PlainBreath(Fft, Kinds[0], Hz, SampleCount, Settings, Power, Rng);
      for SamplePos := 0 to SampleCount - 1 do Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] + Air[SamplePos];
    end
    else
    begin
      Air := SungAir(Fft, AirFilters, SampleCount, Power, Rng);
      if ChannelPos = 0 then Burst := Pops0 else Burst := Pops1;
      for SamplePos := 0 to SampleCount - 1 do
        Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] * Voiced + Burst[SamplePos] + Air[SamplePos];
    end;
  end;
end;

end.
