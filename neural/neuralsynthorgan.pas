(*
neuralsynthorgan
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

// A drawbar organ for Synth scores (the original's organ.py): nine ranks at the
// organ footages, each drawn 0 (off) to 8 (full, 3 dB a step), their pipes a
// sine, a principal, a stopped flute or a reed; a rank's pipe stands a little to
// the left or right, pipes speak after a number of periods with a chiff, the
// ranks are a cent or so apart, and chorus adds a second detuned pipe per rank.
// No cache and no global state.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthorgan;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$modeswitch nestedprocvars}
{$ENDIF}
{$Q-}{$R-}{$J-}
{$MINFPCONSTPREC 64}

interface

uses
  SysUtils, Math, neuralsynthdsp, neuralsynthadditive, neuralsynthbrass, neuralsynththeory;

type
  // A named registration: its nine drawbars, its pipes' kind, periods a pipe takes to speak, its chiff.
  // Coded by Claude (AI).
  TSynthRegistration = record
    Name, Drawbars, Pipe: string;
    Speech, Chiff: Double;
    Words: string;
  end;

  { The settings an organ note reads (the instrument table's, by name): Registration is
    the setting's number; Drawbars the nine digits as a number (0: the registration's). }
  // Coded by Claude (AI).
  TSynthOrganSettings = record
    Registration: integer;
    Drawbars, Tone, Detune, Chorus, Chiff, Attack, Click, Ring: Double;
  end;

  // A rank that sounds for a note: its drawbar (0 to 8 from the left), Hz and gain.
  // Coded by Claude (AI).
  TSynthOrganRank = record
    Drawbar: integer;
    Hz, Gain: Double;
  end;
  TSynthOrganRanks = array of TSynthOrganRank;

const
  csSynthFootages: array[0..8] of string = ('16''', '5 1/3''', '8''', '4''', '2 2/3''', '2''', '1 3/5''', '1 1/3''', '1''');
  csSynthRegistrations: array[0..5] of TSynthRegistration = (
    (Name: 'cathedral'; Drawbars: '608756045'; Pipe: 'principal'; Speech: 9.0; Chiff: 1.0;
     Words: 'a full principal chorus with mixtures (16'' 8'' 4'' 2 2/3'' 2'' 1 1/3'' 1''): the big church organ, ' +
       'pipes speaking softly with a chiff'),
    (Name: 'principal'; Drawbars: '008500000'; Pipe: 'principal'; Speech: 9.0; Chiff: 0.7;
     Words: 'an 8'' and a 4'' principal: plain, singing, for a quiet chorale'),
    (Name: 'flute'; Drawbars: '008300000'; Pipe: 'flute'; Speech: 7.0; Chiff: 1.0;
     Words: 'a soft stopped flute, 8'' with a little 4'': round and hollow, a breathy start'),
    (Name: 'reed'; Drawbars: '008400000'; Pipe: 'reed'; Speech: 5.0; Chiff: 0.3;
     Words: 'a reed stop (trumpet/oboe-like pipes), 8'' with a little 4'': nasal and rich'),
    (Name: 'drawbar'; Drawbars: '888000000'; Pipe: 'sine'; Speech: 0.0; Chiff: 0.0;
     Words: 'an electric drawbar organ''s first three bars (sine ranks 16'' 5 1/3'' 8''): warm and round'),
    (Name: 'full'; Drawbars: '888888888'; Pipe: 'sine'; Speech: 0.0; Chiff: 0.0;
     Words: 'an electric drawbar organ with every bar out: bright and thick'));

{ The drawbars setting as the number the score keeps: nine digits 0-8 written as text (spaces
  free) or a nine-digit number; 0: the registration's own. '' and Number, or the refusal. }
function SynthReadDrawbars(const Text: string; IsText: boolean; out Number: Double): string;
// The nine drawbar positions the settings name (the drawbars setting when not 0, else the registration's).
function SynthDrawbarLevels(const Settings: TSynthOrganSettings): string;
// The ranks that sound for a note of Hz; ranks that fold onto one pitch are one, their powers added.
function SynthOrganRanks(Hz: Double; const Bars: string): TSynthOrganRanks;
// The harmonic amplitudes of one pipe (sine, principal, flute, reed) of Hz, low-passed at Tone Hz.
function SynthPipeHarmonics(const Pipe: string; Hz, Tone: Double): TSynthSignal;
{ An organ note of SampleCount samples, stereo (its last Ring s the release): every pipe starts
  at the same point of its wave; its power the same for every registration, 1 dB more per octave down. }
function SynthOrganNote(var Fft: TSynthFFT; Hz: Double; SampleCount: integer; const Settings: TSynthOrganSettings;
  const SeedText: string): TSynthChannels;

implementation

const
  csRatios: array[0..8] of Double = (0.5, 1.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0);
  csFoldAbove = 6000.0;
  csFoldBelow = 27.0;
  csDrawbarDb = 3.0;
  // Seconds the fastest rank takes to speak (an electric organ's key).
  csFastestSpeech = 0.01;
  csMiddleC = 261.63;
  csChorusCents = 3.0;
  csPipePan = 0.2;
  csChorusPan = 0.65;
  csClickSeconds: Double = 0.012;
  csClickDecay: Double = 0.002;
  csWindRise: Double = 0.004;

function ConcatWords(const Words: TStringArray): string;
var
  WordPos: integer;
begin
  Result := '';
  for WordPos := 0 to High(Words) do Result := Result + Words[WordPos];
end;

function SynthReadDrawbars(const Text: string; IsText: boolean; out Number: Double): string;
var
  Digits, Shown: string;
  CharPos: integer;
  Valid: boolean;
begin
  Number := 0;
  Digits := '';
  if IsText then
    Digits := ConcatWords(SynthSplitWords(Text))
  else if (Text <> '') and (Text[1] in ['0'..'9']) then
  begin
    // A whole number's digits (Python's str of an int); a float or a boolean gives no text.
    Digits := Text;
    for CharPos := 1 to Length(Text) do
      if not (Text[CharPos] in ['0'..'9']) then Digits := '';
  end;
  if Digits = '0' then Exit('');
  Valid := Length(Digits) = 9;
  for CharPos := 1 to Length(Digits) do
    if not (Digits[CharPos] in ['0'..'8']) then Valid := False;
  if Valid and not IsText and (Digits[1] = '0') then Valid := False;
  if Valid then
  begin
    Number := StrToInt(Digits);
    Exit('');
  end;
  if IsText then Shown := SynthQuoted(Text) else Shown := Text;
  Result := 'expected nine drawbar digits 0 to 8 in quotes, e.g. "00 8400 000" (' + SynthJoinNames(csSynthFootages) +
    '), or 0 for the registration''s own, got ' + Shown;
  if not IsText then Result := Result + ' (quote it: YAML reads a number that starts with 0 differently)';
end;

function SynthDrawbarLevels(const Settings: TSynthOrganSettings): string;
begin
  if Settings.Drawbars > 0 then Result := Format('%.9d', [Round(Settings.Drawbars)])
  else Result := csSynthRegistrations[Settings.Registration].Drawbars;
end;

function Folded(Hz: Double): Double;
begin
  Result := Hz;
  while Result > csFoldAbove do Result := Result / 2;
  while Result < csFoldBelow do Result := Result * 2;
end;

function SynthOrganRanks(Hz: Double; const Bars: string): TSynthOrganRanks;
var
  Keys: array of integer;
  BarPos, Bar, Key, RankPos, Found: integer;
  RankHz, Gain: Double;
begin
  Result := nil;
  Keys := nil;
  for BarPos := 0 to 8 do
  begin
    Bar := Ord(Bars[BarPos + 1]) - Ord('0');
    if Bar = 0 then Continue;
    RankHz := Folded(Hz * csRatios[BarPos]);
    Key := Round(12 * Log2(RankHz / Hz));
    Gain := Power(10, -csDrawbarDb * (8 - Bar) / 20);
    Found := -1;
    for RankPos := 0 to High(Keys) do
      if Keys[RankPos] = Key then Found := RankPos;
    if Found >= 0 then
    begin
      Result[Found].Hz := RankHz;
      Result[Found].Gain := Hypot(Result[Found].Gain, Gain);
    end
    else
    begin
      SetLength(Keys, Length(Keys) + 1);
      Keys[High(Keys)] := Key;
      SetLength(Result, Length(Result) + 1);
      Result[High(Result)].Drawbar := BarPos;
      Result[High(Result)].Hz := RankHz;
      Result[High(Result)].Gain := Gain;
    end;
  end;
end;

function SynthPipeHarmonics(const Pipe: string; Hz, Tone: Double): TSynthSignal;
var
  HarmonicPos: integer;
  Number, PartialHz, Amp: Double;
begin
  Result := nil;
  if Pipe = 'sine' then
  begin
    Result := nil;
    SetLength(Result, 1);
    Result[0] := 1.0;
    Exit;
  end;
  SetLength(Result, SynthHarmonicCount(Hz * 1.01));
  for HarmonicPos := 0 to High(Result) do
  begin
    Number := HarmonicPos + 1;
    if Pipe = 'principal' then Amp := Power(Number, -1.5) * Exp(-(Number - 1) / 9.0)
    else if Pipe = 'flute' then
    begin
      if (HarmonicPos + 1) mod 2 = 1 then Amp := Power(Number, -2.6) else Amp := 0.012 * Power(Number, -1.5);
    end
    else
      Amp := Power(Number, -0.85) * (1 + 1.6 * Exp(-0.5 * Sqr(Log2(Number * Hz / 1500.0) / 0.45)));
    PartialHz := Number * Hz;
    Result[HarmonicPos] := Amp / Sqrt(1 + Power(PartialHz / Tone, 4)) * EnsureRange((16000.0 - PartialHz) / 2000.0, 0.0, 1.0);
  end;
end;

procedure AddPanned(var Channels: TSynthChannels; const Mono: TSynthSignal; Share, Pan: Double);
var
  Angle, Left, Right: Double;
  SamplePos: integer;
begin
  Angle := (Pan + 1) * csSynthPi / 4;
  Left := Share * Sqrt(2) * Cos(Angle);
  Right := Share * Sqrt(2) * Sin(Angle);
  for SamplePos := 0 to High(Mono) do
  begin
    Channels[0][SamplePos] := Channels[0][SamplePos] + Mono[SamplePos] * Left;
    Channels[1][SamplePos] := Channels[1][SamplePos] + Mono[SamplePos] * Right;
  end;
end;

function SynthOrganNote(var Fft: TSynthFFT; Hz: Double; SampleCount: integer; const Settings: TSynthOrganSettings;
  const SeedText: string): TSynthChannels;
var
  Registration: TSynthRegistration;
  Ranks: TSynthOrganRanks;
  Rng: TSynthRandom;
  Release, Fall, Level, ChiffLevel, Pipe, Phase, Chiff, Harmonics, Burst, Wind, Click, Rise: TSynthSignal;
  Partials: array[0..1] of TSynthSignal;
  Tables: TSynthWaveTables;
  Rows: TSynthAmplitudeRows;
  Held, RankPos, SamplePos, PipePos, PipeCount, HarmonicPos, At, ChannelPos, ClickCount, ClickEnd: integer;
  Grid, ChiffAmount, Over, Speaks, Off, Side, Apart, PipeCents, PipeShare, PipePan, PipeStart, PipeHz, Total, Gain,
    WindHz, Angle, Seconds, SecondStart: Double;
begin
  SampleCount := Max(SampleCount, 0);
  Registration := csSynthRegistrations[EnsureRange(Settings.Registration, 0, High(csSynthRegistrations))];
  Ranks := SynthOrganRanks(Hz, SynthDrawbarLevels(Settings));
  SynthRandomInit(Rng, 'organ:' + SeedText + ':' + SynthSeedHz(Hz));
  Held := Max(SampleCount - Max(SynthSampleCount(Settings.Ring), 1), 0);
  Fall := SynthRaisedCosine(SampleCount, SampleCount - Held, Held);
  SetLength(Release, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do Release[SamplePos] := 1 - Fall[SamplePos];
  Result := nil;
  SetLength(Result, 2);
  for ChannelPos := 0 to 1 do
  begin
    Result[ChannelPos] := nil;
    SetLength(Result[ChannelPos], SampleCount);
    Partials[ChannelPos] := nil;
  end;
  // Every harmonic of every rank is a multiple of Grid.
  Grid := Hz / 16;
  for ChannelPos := 0 to 1 do SetLength(Partials[ChannelPos], Trunc(csSynthHighestPartial / Grid) + 2);
  ChiffAmount := Registration.Chiff * Settings.Chiff;
  if Registration.Pipe = 'flute' then Over := 3.0 else Over := 2.0;
  SetLength(ChiffLevel, SampleCount);
  for RankPos := 0 to High(Ranks) do
  begin
    Harmonics := SynthPipeHarmonics(Registration.Pipe, Ranks[RankPos].Hz, Settings.Tone);
    SetLength(Rows, 1);
    Rows[0] := Harmonics;
    Tables := SynthWaveTables(Fft, Rows);
    Speaks := Max(Registration.Speech / Ranks[RankPos].Hz * Settings.Attack, csFastestSpeech);
    Level := SynthRaisedCosine(SampleCount, SynthSampleCount(Speaks));
    for SamplePos := 0 to SampleCount - 1 do
      Level[SamplePos] := Ranks[RankPos].Gain * Level[SamplePos] * Release[SamplePos];
    if ChiffAmount > 0 then
    begin
      // The pipe overblows for a moment: its octave (a stopped flute: its twelfth) sounds first.
      Rise := SynthRaisedCosine(SampleCount, SynthSampleCount(0.3 * Speaks) + 48);
      for SamplePos := 0 to SampleCount - 1 do
        ChiffLevel[SamplePos] := 0.5 * ChiffAmount * Ranks[RankPos].Gain * Exp(-(SamplePos / csSynthRate) / (1.5 * Speaks)) *
          Rise[SamplePos] * Release[SamplePos];
    end;
    Off := SynthRandomNormal(Rng, 0.0, 0.4) * Settings.Detune;
    Side := csPipePan + (csChorusPan - csPipePan) * Settings.Chorus;
    if Odd(Round(12 * Log2(Ranks[RankPos].Hz / csMiddleC)) + Ranks[RankPos].Drawbar) then Side := -Side;
    Apart := SynthRandomUniform(Rng, 1.0, 2.0) * Max(Settings.Detune, csChorusCents);
    SecondStart := 0;
    if Settings.Chorus > 0 then
    begin
      PipeCount := 2;
      SecondStart := SynthRandomUniform(Rng);
    end
    else
      PipeCount := 1;
    for PipePos := 0 to PipeCount - 1 do
    begin
      if PipePos = 0 then
      begin
        PipeCents := Off;
        PipeShare := 1.0;
        PipePan := Side;
        PipeStart := 0.0;
      end
      else
      begin
        PipeCents := Off + Apart;
        PipeShare := Settings.Chorus;
        PipePan := -Side;
        PipeStart := SecondStart;
      end;
      PipeHz := Ranks[RankPos].Hz * Power(2, PipeCents / 1200);
      Phase := SynthPhaseCycles(PipeHz, SampleCount, PipeStart);
      Pipe := SynthReadTables(Tables, Phase, nil, 0, SampleCount);
      for SamplePos := 0 to SampleCount - 1 do Pipe[SamplePos] := Pipe[SamplePos] * Level[SamplePos];
      if (ChiffAmount > 0) and (PipeHz * Over < 12000.0) then
      begin
        Chiff := SynthPhaseCycles(PipeHz * Over * 1.004, SampleCount, SynthRandomUniform(Rng));
        for SamplePos := 0 to SampleCount - 1 do
          Pipe[SamplePos] := Pipe[SamplePos] + Sin(2 * csSynthPi * Chiff[SamplePos]) * ChiffLevel[SamplePos];
      end;
      AddPanned(Result, Pipe, PipeShare, PipePan);
    end;
    Angle := (Side + 1) * csSynthPi / 4;
    for HarmonicPos := 0 to High(Harmonics) do
    begin
      At := Round(Ranks[RankPos].Hz * (HarmonicPos + 1) / Grid);
      Partials[0][At] := Partials[0][At] + Ranks[RankPos].Gain * Harmonics[HarmonicPos] * Sqrt(2) * Cos(Angle);
      Partials[1][At] := Partials[1][At] + Ranks[RankPos].Gain * Harmonics[HarmonicPos] * Sqrt(2) * Sin(Angle);
    end;
  end;
  Total := 0;
  for ChannelPos := 0 to 1 do
    for At := 0 to High(Partials[ChannelPos]) do Total := Total + Sqr(Partials[ChannelPos][At]);
  Total := 0.5 * (1 + Sqr(Settings.Chorus)) * Total / 2;
  // Equal power would leave low notes quieter to the ear: 1 dB more per octave under middle C.
  Gain := Power(csMiddleC / Hz, 1 / 6) / Sqrt(Max(2 * Total, 1e-12));
  for ChannelPos := 0 to 1 do
    for SamplePos := 0 to SampleCount - 1 do Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] * Gain;
  if ChiffAmount > 0 then
  begin
    // The wind before the tone: a burst of noise around the pipes' upper harmonics.
    WindHz := EnsureRange(5 * Hz, 900.0, 5000.0);
    Rise := SynthRaisedCosine(SampleCount, SynthSampleCount(csWindRise));
    SetLength(Burst, SampleCount);
    for SamplePos := 0 to SampleCount - 1 do
    begin
      Seconds := SamplePos / csSynthRate;
      Burst[SamplePos] := Exp(-Seconds / 0.035) * Rise[SamplePos] * Release[SamplePos];
    end;
    for ChannelPos := 0 to 1 do
    begin
      Wind := SynthBandNoise(Fft, Rng, SampleCount, WindHz, 0.8, 9000.0);
      for SamplePos := 0 to SampleCount - 1 do
        Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] + 0.11 * ChiffAmount * Wind[SamplePos] * Burst[SamplePos];
    end;
  end;
  if Settings.Click > 0 then
  begin
    // A key click: 2 ms of noise from 1.5 to 7 kHz when the key goes down, half of it when it comes up.
    ClickCount := Min(SynthSampleCount(csClickSeconds), SampleCount);
    Click := SynthBandNoise(Fft, Rng, ClickCount, 3200.0, 0.7, 7000.0);
    Rise := SynthRaisedCosine(ClickCount, 12);
    for SamplePos := 0 to ClickCount - 1 do
      Click[SamplePos] := Click[SamplePos] * Exp(-SamplePos / (csClickDecay * csSynthRate)) * Rise[SamplePos];
    ClickEnd := Min(Held + ClickCount, SampleCount);
    for ChannelPos := 0 to 1 do
    begin
      for SamplePos := 0 to ClickCount - 1 do
        Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] + 0.5 * Settings.Click * Click[SamplePos];
      for SamplePos := Held to ClickEnd - 1 do
        Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] + 0.5 * Settings.Click * 0.5 * Click[SamplePos - Held];
    end;
  end;
end;

end.
