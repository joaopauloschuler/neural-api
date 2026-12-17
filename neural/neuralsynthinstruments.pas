(*
neuralsynthinstruments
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

// The instrument table of Synth scores, as data: each instrument's name, kind
// (drum, note, pad), family, level, octave, pad harmonics and settings (default,
// range, words, named choices) and sound, in catalogue order. The score reader
// checks a score against it; a renderer asks an instrument for a hit (drum), a
// note or the waves of a pad (TSynthInstrument.Hit, Note, PadLayers). The 17
// orchestral instruments (brass, organ, strings, percussion, choir) are seeded:
// their notes take the player's seed text, and they have a range of notes.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthinstruments;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}
{$modeswitch nestedprocvars}
{$Q-}{$R-}
// Literals that Single holds exactly (1.0, 0.5) count as Double, so 1.0 / HarmonicPos is not
// computed in Single; a literal no Double holds exactly (0.03) stays Extended.
{$MINFPCONSTPREC 64}

interface

uses
  Classes, SysUtils, Math, neuralsynthdsp, neuralsynthadditive;

const
  csSynthNoOctave = -1;
  // PadLayers: no sub note (the chord has none).
  csSynthNoSubNote = -1;
  // Samples of a pad's periodic waves (render.py PAD_TABLE).
  csSynthPadTable = 262144;

type
  TSynthInstrumentKind = (sikDrum, sikNote, sikPad);
  // A value per setting of one instrument, in the instrument's setting order.
  TSynthSettingValues = array of Double;
  { A setting written in its own notation (the organ's drawbars): Text as written
    (IsText) or the value's Python repr; returns '' and Number, or the refusal sentence. }
  TSynthSettingReader = function(const Text: string; IsText: boolean; out Number: Double): string;

  TSynthInstrument = class;
  // '' when Instrument can slur with these settings, else the reason (a sentence after its name).
  TSynthSlurCheck = function(Instrument: TSynthInstrument; const Settings: TSynthSettingValues): string;
  // The settings Instrument plays a note with Db louder than an unmarked one.
  TSynthDynamicResponse = procedure(Instrument: TSynthInstrument; var Settings: TSynthSettingValues; Db: Double);
  { A drum's hit held Held seconds; SeedShift 0 draws with the original's seeds,
    another value moves every generator of the hit (other draws, for tests). }
  TSynthHitSound = function(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
    Held: Double; SeedShift: integer): TSynthChannels;
  { A note of SampleCount samples at Hz. SeedText: the player of a seeded instrument
    (the orchestral ones); Phrase: the notes slurred to it (one that can slur). }
  TSynthNoteSound = function(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
    const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;

  { A pad's waves, csSynthPadTable samples per channel (2), read in a loop:
    Wave, and the airy layer apart in Airy when the pad swells (else nil). }
  // Coded by Claude (AI).
  TSynthPadLayers = record
    Wave, Airy: TSynthChannels;
  end;

  { A setting: its default, range and what it changes. Choices: names for the
    whole numbers from 0; ReadValue: a reader for its own notation (nil: a number);
    IsDigitsText: its value is digits kept as text (the drawbars), also in a mark. }
  // Coded by Claude (AI).
  TSynthSetting = record
    Name: string;
    Default, Low, High: Double;
    Words: string;
    Choices: TStringArray;
    ReadValue: TSynthSettingReader;
    IsDigitsText: boolean;
  end;

  { An instrument of the table. Level: amplitude of a normal hit at volume 0;
    Octave: where its notes sit by default (csSynthNoOctave for a drum); Seeded: its
    notes take a seed text; RangeLow, RangeHigh: the notes it is meant for ('' none);
    SlurCheck nil: it cannot slur; Respond nil: a dynamic changes its level only. }
  // Coded by Claude (AI).
  TSynthInstrument = class
  public
    Name: string;
    Kind: TSynthInstrumentKind;
    Group: string;
    Words: string;
    Level: Double;
    Octave: integer;
    Harmonics: TSynthSignal;
    Seeded: boolean;
    RangeLow, RangeHigh: string;
    Settings: array of TSynthSetting;
    SlurCheck: TSynthSlurCheck;
    Respond: TSynthDynamicResponse;
    // The sound of a drum (HitSound) or of a note instrument (NoteSound); a pad's is PadLayers.
    HitSound: TSynthHitSound;
    NoteSound: TSynthNoteSound;
    // -1 when it has no setting Name.
    function SettingIndex(const SettingName: string): integer;
    function SettingNames: TStringArray;
    function DefaultSettings: TSynthSettingValues;
    // The value of setting SettingName in Settings; raises when it has no such setting.
    function SettingValue(const Values: TSynthSettingValues; const SettingName: string): Double;
    { A drum's hit held Held seconds: mono or stereo channels. Raises for another kind.
      SeedShift is for tests only (other draws); a renderer leaves it 0. }
    function Hit(var Fft: TSynthFFT; const Values: TSynthSettingValues; Held: Double;
      SeedShift: integer = 0): TSynthChannels;
    // A note of SampleCount samples at Hz (held steps plus ring): mono or stereo. Raises for another kind.
    function Note(var Fft: TSynthFFT; Hz: Double; SampleCount: integer; const Values: TSynthSettingValues;
      const SeedText: string = ''; const Phrase: TSynthPhrase = nil): TSynthChannels;
    { A pad's waves of the MIDI Notes (render.py _pad_layers): channel c drawn from
      SeedText + ':' + c; a sub on SubNote (csSynthNoSubNote: none). Raises for another kind. }
    function PadLayers(var Fft: TSynthFFT; const Values: TSynthSettingValues; const Notes: array of integer;
      SubNote: integer; const SeedText: string): TSynthPadLayers;
  end;

const
  csSynthKindNames: array[TSynthInstrumentKind] of string = ('drum', 'note', 'pad');

// The instruments in catalogue order (owned by this unit).
function SynthInstrumentCount: integer;
function SynthInstrumentAt(InstrumentPos: integer): TSynthInstrument;
// nil when the table has no instrument Name.
function SynthFindInstrument(const Name: string): TSynthInstrument;
// The instrument Name; raises a sentence naming the problem when the table has none.
function SynthInstrumentNamed(const Name: string): TSynthInstrument;
function SynthInstrumentNames: TStringArray;
// The names of the pads (the instruments that can hold chords).
function SynthPadNames: TStringArray;
// The names of the instruments that can slur.
function SynthSlurringNames: TStringArray;
// Adds an instrument at the end of the table; it owns its settings. Start-up only
// (AddCatalogue): renderers on several threads read the table without a lock.
function SynthAddInstrument(const Name: string; Kind: TSynthInstrumentKind; const Group: string;
  Level: Double; Octave: integer; const Words: string): TSynthInstrument;
// Start-up only, as SynthAddInstrument.
procedure SynthAddSetting(Instrument: TSynthInstrument; const Name: string; DefaultValue, LowValue, HighValue: Double;
  const Words: string; const Choices: array of string);

implementation

uses
  neuralsynthblocks, neuralsynththeory, neuralsynthbrass, neuralsynthstrings, neuralsynthorgan, neuralsynthpercussion,
  neuralsynthchoir;

var
  Instruments: array of TSynthInstrument;

function TSynthInstrument.SettingIndex(const SettingName: string): integer;
var
  SettingPos: integer;
begin
  Result := -1;
  for SettingPos := 0 to High(Settings) do
    if Settings[SettingPos].Name = SettingName then Exit(SettingPos);
end;

function TSynthInstrument.SettingNames: TStringArray;
var
  SettingPos: integer;
begin
  Result := nil;
  SetLength(Result, Length(Settings));
  for SettingPos := 0 to High(Settings) do Result[SettingPos] := Settings[SettingPos].Name;
end;

function TSynthInstrument.DefaultSettings: TSynthSettingValues;
var
  SettingPos: integer;
begin
  Result := nil;
  SetLength(Result, Length(Settings));
  for SettingPos := 0 to High(Settings) do Result[SettingPos] := Settings[SettingPos].Default;
end;

function TSynthInstrument.SettingValue(const Values: TSynthSettingValues; const SettingName: string): Double;
var
  SettingPos: integer;
begin
  SettingPos := SettingIndex(SettingName);
  if (SettingPos < 0) or (SettingPos > High(Values)) then
    raise Exception.Create(Name + ' has no setting ''' + SettingName + '''.');
  Result := Values[SettingPos];
end;

// Raises unless Settings holds one value per setting of Instrument and it can make a Kind sound.
procedure CheckSoundCall(Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Kind: TSynthInstrumentKind; HasSound: boolean);
begin
  if Instrument.Kind <> Kind then
    raise Exception.Create(Instrument.Name + ' is a ' + csSynthKindNames[Instrument.Kind] + ', not a ' +
      csSynthKindNames[Kind] + '.');
  if not HasSound then
    raise Exception.Create(Instrument.Name + ' has no sound.');
  if Length(Settings) <> Length(Instrument.Settings) then
    raise Exception.Create(Format('%s takes %d settings, not %d.', [Instrument.Name, Length(Instrument.Settings),
      Length(Settings)]));
end;

function TSynthInstrument.Hit(var Fft: TSynthFFT; const Values: TSynthSettingValues; Held: Double;
  SeedShift: integer): TSynthChannels;
begin
  CheckSoundCall(Self, Values, sikDrum, Assigned(HitSound));
  Result := HitSound(Fft, Self, Values, Held, SeedShift);
end;

function TSynthInstrument.Note(var Fft: TSynthFFT; Hz: Double; SampleCount: integer;
  const Values: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
var
  Reason: string;
begin
  CheckSoundCall(Self, Values, sikNote, Assigned(NoteSound));
  if Length(Phrase) > 0 then
  begin
    if not Assigned(SlurCheck) then
      raise Exception.Create(Name + ' cannot slur.');
    Reason := SlurCheck(Self, Values);
    if Reason <> '' then
      raise Exception.Create(Name + ' ' + Reason + '.');
  end;
  Result := NoteSound(Fft, Self, Hz, SampleCount, Values, SeedText, Phrase);
end;

function TSynthInstrument.PadLayers(var Fft: TSynthFFT; const Values: TSynthSettingValues;
  const Notes: array of integer; SubNote: integer; const SeedText: string): TSynthPadLayers;
const
  csAiryWidthCents = 30.0;
  csSubWidthCents = 4.0;
  csSubHarmonics: array[0..1] of Double = (1.0, 0.15);
var
  Rng: TSynthRandom;
  NoteValues, UpperValues, AiryHarmonics, Layer, SubWave, OwnSub: TSynthSignal;
  Tone, Air, Sub, SubWidth: Double;
  Swells: boolean;
  ChannelPos, NotePos, SamplePos: integer;

  // Wave += Scale * Added.
  procedure AddScaled(var Wave: TSynthSignal; const Added: TSynthSignal; Scale: Double);
  var
    AddPos: integer;
  begin
    for AddPos := 0 to High(Wave) do Wave[AddPos] := Wave[AddPos] + Scale * Added[AddPos];
  end;

begin
  CheckSoundCall(Self, Values, sikPad, true);
  if Length(Notes) = 0 then
    raise Exception.Create(Name + ': a pad needs at least one note.');
  Tone := SettingValue(Values, 'tone');
  Air := SettingValue(Values, 'air');
  Sub := SettingValue(Values, 'sub');
  SubWidth := SettingValue(Values, 'sub_width');
  Swells := SettingValue(Values, 'swell') > 0;
  SetLength(NoteValues, Length(Notes));
  for NotePos := 0 to High(Notes) do NoteValues[NotePos] := Notes[NotePos];
  // The airy layer: the chord without its lowest note (when it has more than one), an octave up.
  if Length(Notes) > 1 then
    UpperValues := Copy(NoteValues, 1, Length(Notes) - 1)
  else
    UpperValues := Copy(NoteValues);
  for NotePos := 0 to High(UpperValues) do UpperValues[NotePos] := UpperValues[NotePos] + 12;
  AiryHarmonics := SynthPowerHarmonics(12, 1.1);
  SetLength(Result.Wave, 2);
  Result.Airy := nil;
  if Swells then
  begin
    SetLength(Result.Airy, 2);
    for ChannelPos := 0 to 1 do SetLength(Result.Airy[ChannelPos], csSynthPadTable);
  end;
  SubWave := nil;
  for ChannelPos := 0 to 1 do
  begin
    SynthRandomInit(Rng, SeedText + ':' + IntToStr(ChannelPos));
    Result.Wave[ChannelPos] := SynthPadWave(Fft, Rng, NoteValues, csSynthPadTable, Harmonics,
      SettingValue(Values, 'detune'), Tone);
    if Air > 0 then
    begin
      Layer := SynthPadWave(Fft, Rng, UpperValues, csSynthPadTable, AiryHarmonics, csAiryWidthCents, Tone);
      if Swells then
        for SamplePos := 0 to csSynthPadTable - 1 do Result.Airy[ChannelPos][SamplePos] := Air * Layer[SamplePos]
      else
        AddScaled(Result.Wave[ChannelPos], Layer, Air);
    end;
    if (Sub > 0) and (SubNote <> csSynthNoSubNote) then
    begin
      // The sub is one wave on both sides; with sub_width the right side fades towards its own phases.
      if SubWave = nil then
      begin
        SubWave := SynthPadWave(Fft, Rng, [SubNote], csSynthPadTable, csSubHarmonics, csSubWidthCents, Tone);
        AddScaled(Result.Wave[ChannelPos], SubWave, Sub);
      end
      else if SubWidth = 0 then
        AddScaled(Result.Wave[ChannelPos], SubWave, Sub)
      else
      begin
        OwnSub := SynthPadWave(Fft, Rng, [SubNote], csSynthPadTable, csSubHarmonics, csSubWidthCents, Tone);
        if SubWidth = 1 then
          AddScaled(Result.Wave[ChannelPos], OwnSub, Sub)
        else
          for SamplePos := 0 to csSynthPadTable - 1 do
            Result.Wave[ChannelPos][SamplePos] := Result.Wave[ChannelPos][SamplePos] +
              (1 - SubWidth) * (Sub * SubWave[SamplePos]) + SubWidth * (Sub * OwnSub[SamplePos]);
      end;
    end;
  end;
end;

function SynthInstrumentCount: integer;
begin
  Result := Length(Instruments);
end;

function SynthInstrumentAt(InstrumentPos: integer): TSynthInstrument;
begin
  Result := Instruments[InstrumentPos];
end;

function SynthFindInstrument(const Name: string): TSynthInstrument;
var
  InstrumentPos: integer;
begin
  Result := nil;
  for InstrumentPos := 0 to High(Instruments) do
    if Instruments[InstrumentPos].Name = Name then Exit(Instruments[InstrumentPos]);
end;

function SynthInstrumentNamed(const Name: string): TSynthInstrument;
begin
  Result := SynthFindInstrument(Name);
  if Result <> nil then Exit;
  raise Exception.Create('Synth has no instrument ''' + Name + '''.');
end;

function SynthInstrumentNames: TStringArray;
var
  InstrumentPos: integer;
begin
  Result := nil;
  SetLength(Result, Length(Instruments));
  for InstrumentPos := 0 to High(Instruments) do Result[InstrumentPos] := Instruments[InstrumentPos].Name;
end;

function SynthPadNames: TStringArray;
var
  InstrumentPos: integer;
begin
  Result := nil;
  for InstrumentPos := 0 to High(Instruments) do
    if Instruments[InstrumentPos].Kind = sikPad then
    begin
      SetLength(Result, Length(Result) + 1);
      Result[High(Result)] := Instruments[InstrumentPos].Name;
    end;
end;

function SynthSlurringNames: TStringArray;
var
  InstrumentPos: integer;
begin
  Result := nil;
  for InstrumentPos := 0 to High(Instruments) do
    if Assigned(Instruments[InstrumentPos].SlurCheck) then
    begin
      SetLength(Result, Length(Result) + 1);
      Result[High(Result)] := Instruments[InstrumentPos].Name;
    end;
end;

function SynthAddInstrument(const Name: string; Kind: TSynthInstrumentKind; const Group: string;
  Level: Double; Octave: integer; const Words: string): TSynthInstrument;
begin
  Result := TSynthInstrument.Create;
  Result.Name := Name;
  Result.Kind := Kind;
  Result.Group := Group;
  Result.Level := Level;
  Result.Octave := Octave;
  Result.Words := Words;
  SetLength(Instruments, Length(Instruments) + 1);
  Instruments[High(Instruments)] := Result;
end;

procedure SynthAddSetting(Instrument: TSynthInstrument; const Name: string; DefaultValue, LowValue, HighValue: Double;
  const Words: string; const Choices: array of string);
var
  SettingPos, ChoicePos: integer;
begin
  SettingPos := Length(Instrument.Settings);
  SetLength(Instrument.Settings, SettingPos + 1);
  Instrument.Settings[SettingPos] := Default(TSynthSetting);
  Instrument.Settings[SettingPos].Name := Name;
  Instrument.Settings[SettingPos].Default := DefaultValue;
  Instrument.Settings[SettingPos].Low := LowValue;
  Instrument.Settings[SettingPos].High := HighValue;
  Instrument.Settings[SettingPos].Words := Words;
  SetLength(Instrument.Settings[SettingPos].Choices, Length(Choices));
  for ChoicePos := 0 to High(Choices) do
    Instrument.Settings[SettingPos].Choices[ChoicePos] := Choices[ChoicePos];
end;

const
  csDecayWords = 'seconds for the sound to fall to about a third';
  csToneWords = 'low-pass in Hz: lower is darker';
  csRingWords = 'seconds the note sounds on after its held steps';
  csGlideWords = 'seconds a slurred note "(A4 - C5 -)" takes to reach its pitch: 0.03-0.08 a clean legato, ' +
    '0.15-0.4 a portamento (it begins before the note''s step)';

function SlursAlways(Instrument: TSynthInstrument; const Settings: TSynthSettingValues): string;
begin
  Result := '';
end;

procedure AddPadSettings(Instrument: TSynthInstrument; Tone, Air, Detune, Fade: Double);
begin
  SynthAddSetting(Instrument, 'tone', Tone, 300.0, 6000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'air', Air, 0.0, 1.0, 'level of a soft airy layer an octave up (0 off)', []);
  SynthAddSetting(Instrument, 'swell', 0.0, 0.0, 512.0, 'bars over which the airy layer swells from silence to `air` and back, ' +
    'counted from the piece''s start (0: steady; a whole number of swells per piece keeps a loop seamless)', []);
  SynthAddSetting(Instrument, 'sub', 0.0, 0.0, 1.0, 'level of a sine-like sub bass on the chord''s bass note ' +
    '(the written bass, else octave 2; 0 off)', []);
  SynthAddSetting(Instrument, 'sub_width', 0.0, 0.0, 1.0, '0: the sub is the same wave on both sides (centred, solid in mono); ' +
    '1: its own phases on each side (wider, thinner in mono; how scores rendered before Step 186)', []);
  SynthAddSetting(Instrument, 'attack', 0.08, 0.005, 2.0, 'seconds to fade in a note played in steps ' +
    '("play": "chords" cross-fades instead, see fade)', []);
  SynthAddSetting(Instrument, 'release', 0.4, 0.02, 3.0, 'seconds to fade out after a note played in steps', []);
  SynthAddSetting(Instrument, 'detune', Detune, 2.0, 80.0, 'spread of each harmonic in cents: more is wider, more chorused', []);
  SynthAddSetting(Instrument, 'fade', Fade, 0.05, 4.0, 'with "play": "chords": seconds of the cross-fade from one chord to the next', []);
end;

function AddDrum(const Name, Words: string; Level: Double; const Group: string): TSynthInstrument;
begin
  Result := SynthAddInstrument(Name, sikDrum, Group, Level, csSynthNoOctave, Words);
end;

function AddVoice(const Name, Words: string; Level: Double; Octave: integer; const Group: string): TSynthInstrument;
begin
  Result := SynthAddInstrument(Name, sikNote, Group, Level, Octave, Words);
end;

function AddPad(const Name, Words: string; Level: Double; Octave: integer): TSynthInstrument;
begin
  Result := SynthAddInstrument(Name, sikPad, 'pads', Level, Octave, Words);
end;

// ----- the sounds of drums and notes (the original's instruments.py) -----

{ Rng for a hit whose original draws from numpy's default_rng(OriginalSeed): the
  same number seeds it; SeedShift <> 0 mixes in another (other draws, for tests). }
procedure InitHitRandom(var Rng: TSynthRandom; OriginalSeed: QWord; SeedShift: integer);
begin
  if SeedShift = 0 then
    SynthRandomInit(Rng, OriginalSeed)
  else
    SynthRandomInit(Rng, OriginalSeed xor RolQWord(QWord(Int64(SeedShift)) * QWord($D1B54A32D192ED03), 29));
end;

function Mono(const X: TSynthSignal): TSynthChannels;
begin
  SetLength(Result, 1);
  Result[0] := X;
end;

function KickHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
var
  Rng: TSynthRandom;
begin
  InitHitRandom(Rng, 7, SeedShift);
  Result := Mono(SynthKick(Fft, Rng, Instrument.SettingValue(Settings, 'high'), Instrument.SettingValue(Settings, 'low'),
    Instrument.SettingValue(Settings, 'decay'), Instrument.SettingValue(Settings, 'click'), 0.5));
end;

function BoomHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
var
  Rng: TSynthRandom;
begin
  InitHitRandom(Rng, 7, SeedShift);
  Result := Mono(SynthKick(Fft, Rng, 70.0, Instrument.SettingValue(Settings, 'low'),
    Instrument.SettingValue(Settings, 'decay'), 0.02, 2.4));
end;

function ClapHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
var
  Rng: TSynthRandom;
begin
  InitHitRandom(Rng, 21, SeedShift);
  Result := Mono(SynthClap(Fft, Rng, Instrument.SettingValue(Settings, 'tone')));
end;

function HatHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
var
  Rng: TSynthRandom;
begin
  InitHitRandom(Rng, 3, SeedShift);
  Result := Mono(SynthHat(Fft, Rng, Instrument.SettingValue(Settings, 'decay'), Instrument.SettingValue(Settings, 'tone')));
end;

function OpenHatHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
var
  Rng: TSynthRandom;
begin
  InitHitRandom(Rng, 5, SeedShift);
  Result := Mono(SynthHat(Fft, Rng, Instrument.SettingValue(Settings, 'decay'), Instrument.SettingValue(Settings, 'tone')));
end;

function GatedSnareHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
var
  Rng: TSynthRandom;
begin
  InitHitRandom(Rng, 91, SeedShift);
  Result := SynthGatedSnare(Fft, Rng, Instrument.SettingValue(Settings, 'gate'), Instrument.SettingValue(Settings, 'body'));
end;

function SnapHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
var
  Rng: TSynthRandom;
begin
  InitHitRandom(Rng, 31, SeedShift);
  Result := Mono(SynthSnap(Fft, Rng, Instrument.SettingValue(Settings, 'tone'), Instrument.SettingValue(Settings, 'decay')));
end;

function TickHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
var
  Rng: TSynthRandom;
begin
  InitHitRandom(Rng, 11, SeedShift);
  Result := Mono(SynthClock(Fft, Rng, Instrument.SettingValue(Settings, 'tone')));
end;

function RiserHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
var
  Rng: TSynthRandom;
begin
  InitHitRandom(Rng, 5, SeedShift);
  Result := Mono(SynthRiser(Fft, Rng, Max(Held, 0.1), Instrument.SettingValue(Settings, 'low'),
    Instrument.SettingValue(Settings, 'high')));
end;

function PulsarHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
var
  Rng: TSynthRandom;
begin
  InitHitRandom(Rng, 61, SeedShift);
  Result := Mono(SynthPulsarPulse(Fft, Rng, Instrument.SettingValue(Settings, 'high'), Instrument.SettingValue(Settings, 'low'),
    Instrument.SettingValue(Settings, 'sweep'), Instrument.SettingValue(Settings, 'noise'),
    Instrument.SettingValue(Settings, 'tone')));
end;

// Static for its held steps: a sine fade-in and, after them, a cosine fade-out of `fade` s
// (back-to-back hits join at constant power); stereo.
function StaticHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
var
  Rng: TSynthRandom;
  BodyCount, FadeCount, ChannelPos, SamplePos: integer;
  Envelope: Double;
begin
  InitHitRandom(Rng, 77, SeedShift);
  BodyCount := Max(SynthSampleCount(Held), 1);
  FadeCount := Max(SynthSampleCount(Instrument.SettingValue(Settings, 'fade')), 1);
  Result := SynthStatic(Fft, Rng, BodyCount + FadeCount, Instrument.SettingValue(Settings, 'low'),
    Instrument.SettingValue(Settings, 'high'), Instrument.SettingValue(Settings, 'wander'));
  for SamplePos := 0 to BodyCount + FadeCount - 1 do
  begin
    Envelope := Sin(0.5 * csSynthPi * EnsureRange((SamplePos + 0.5) / FadeCount, 0.0, 1.0)) *
      Cos(0.5 * csSynthPi * EnsureRange((SamplePos - BodyCount) / FadeCount, 0.0, 1.0));
    for ChannelPos := 0 to 1 do
      Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] * Envelope;
  end;
end;

function SynthBassNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := Mono(SynthSynthBass(Hz, SampleCount, Instrument.SettingValue(Settings, 'decay'),
    Instrument.SettingValue(Settings, 'tone')));
end;

function AnalogBassNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := Mono(SynthAnalogBass(Hz, SampleCount, Instrument.SettingValue(Settings, 'decay'),
    Instrument.SettingValue(Settings, 'tone'), Instrument.SettingValue(Settings, 'closed'),
    Instrument.SettingValue(Settings, 'snap'), Instrument.SettingValue(Settings, 'detune')));
end;

// A sine-like sub: the note, its second harmonic and, when `third` > 0, its third.
function SubBassNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
var
  SubPartials: TSynthPartials;
  Third: Double;
begin
  Third := Instrument.SettingValue(Settings, 'third');
  if Third > 0 then SetLength(SubPartials, 3) else SetLength(SubPartials, 2);
  SubPartials[0].Ratio := 1.0;
  SubPartials[0].Amp := 1.0;
  SubPartials[0].DecayShare := 1.0;
  SubPartials[1].Ratio := 2.0;
  SubPartials[1].Amp := Instrument.SettingValue(Settings, 'second');
  SubPartials[1].DecayShare := 0.6;
  if Third > 0 then
  begin
    SubPartials[2].Ratio := 3.0;
    SubPartials[2].Amp := Third;
    SubPartials[2].DecayShare := 0.4;
  end;
  Result := Mono(SynthPartialsNote(Hz, SampleCount, Instrument.SettingValue(Settings, 'decay'), 0.012, SubPartials,
    Instrument.SettingValue(Settings, 'tone')));
end;

function PluckNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := Mono(SynthPluck(Hz, SampleCount, Instrument.SettingValue(Settings, 'decay'),
    Instrument.SettingValue(Settings, 'bright'), Instrument.SettingValue(Settings, 'tone')));
end;

function FmPluckNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := Mono(SynthFmPluck(Fft, Hz, SampleCount, Instrument.SettingValue(Settings, 'decay'),
    Instrument.SettingValue(Settings, 'index'), Instrument.SettingValue(Settings, 'tone')));
end;

function SquarePluckNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := Mono(SynthSquarePluck(Hz, SampleCount, Instrument.SettingValue(Settings, 'decay'),
    Instrument.SettingValue(Settings, 'tone')));
end;

function PizzicatoNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := Mono(SynthPizzicato(Hz, SampleCount, Instrument.SettingValue(Settings, 'decay'),
    Instrument.SettingValue(Settings, 'tone')));
end;

function MusicBoxNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := Mono(SynthMusicBox(Hz, SampleCount, Instrument.SettingValue(Settings, 'decay'),
    Instrument.SettingValue(Settings, 'tone')));
end;

// Always 60 ms, whatever SampleCount asks.
function WoodblockNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := Mono(SynthWoodblock(Hz, Instrument.SettingValue(Settings, 'tone')));
end;

function BellNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := Mono(SynthBell(Hz, SampleCount, Instrument.SettingValue(Settings, 'decay'),
    Instrument.SettingValue(Settings, 'tone')));
end;

function PianoNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := Mono(SynthPiano(Hz, SampleCount, Instrument.SettingValue(Settings, 'decay'),
    Instrument.SettingValue(Settings, 'tone')));
end;

{ A mellow saw-like tone (harmonics at 1/h^1.5 shaped at `tone`) with a vibrato fading
  in over 0.35 s from `vibrato_delay`, an `attack` and a cosine release over its last `ring` s. }
function SoftLeadNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
var
  ToneHz, Phase, Pitch, Lead: TSynthSignal;
  Vibrato, VibratoSpeed, VibratoDelay, ToneCutoff, Attack, Wobble, Seconds, Fall: Double;
  SamplePos, ReleaseCount: integer;

  // The note Semitones above Hz over samples First..Last-1, read along the phrase's phase.
  function Voiced(Semitones: Double; First, Last: integer): TSynthSignal;
  var
    VoiceHz, Amp: Double;
    HarmonicPos, VoicePos: integer;
  begin
    if Semitones <> 0 then VoiceHz := Hz * Power(2, Semitones / 12) else VoiceHz := Hz;
    Result := nil; // a managed result may arrive holding the caller's old array
    SetLength(Result, Last - First);
    for HarmonicPos := 1 to 16 do
    begin
      if VoiceHz * HarmonicPos > 2 * ToneCutoff then Break;
      Amp := SynthShape(VoiceHz * HarmonicPos, ToneCutoff) / Power(HarmonicPos, 1.5);
      for VoicePos := 0 to Last - First - 1 do
        Result[VoicePos] := Result[VoicePos] + Amp * Sin(HarmonicPos * Phase[First + VoicePos]);
    end;
  end;

begin
  Vibrato := Instrument.SettingValue(Settings, 'vibrato');
  VibratoSpeed := Instrument.SettingValue(Settings, 'vibrato_speed');
  VibratoDelay := Instrument.SettingValue(Settings, 'vibrato_delay');
  ToneCutoff := Instrument.SettingValue(Settings, 'tone');
  Attack := Instrument.SettingValue(Settings, 'attack');
  SampleCount := Max(SampleCount, 0);
  if Length(Phrase) > 0 then
    Pitch := SynthPhrasePitch(SampleCount, Phrase)
  else
    SetLength(Pitch, SampleCount);
  SetLength(ToneHz, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Seconds := SamplePos / csSynthRate;
    Wobble := Vibrato / 1200 * Sin(2 * csSynthPi * VibratoSpeed * Seconds) * EnsureRange((Seconds - VibratoDelay) / 0.35, 0.0, 1.0);
    ToneHz[SamplePos] := Hz * Power(2, Wobble + Pitch[SamplePos] / 12);
  end;
  Phase := SynthTonePhase(ToneHz);
  if Length(Phrase) > 0 then
    Lead := SynthPhraseTone(SampleCount, Phrase, 0, @Voiced)
  else
    Lead := Voiced(0.0, 0, SampleCount);
  ReleaseCount := Max(SynthSampleCount(Instrument.SettingValue(Settings, 'ring')), 1);
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Fall := Cos(0.5 * csSynthPi * EnsureRange((SamplePos - (SampleCount - ReleaseCount)) / ReleaseCount, 0.0, 1.0));
    Lead[SamplePos] := Lead[SamplePos] * (1 - Exp(-(SamplePos / csSynthRate) / Attack)) * Fall / 1.6;
  end;
  Result := Mono(Lead);
end;

// ----- the orchestral instruments: their settings records, sounds, responses and readers -----

const
  csMuteWords = 'a straight mute: 0 open, 1 muted (thin, nasal, a little quieter)';
  csPlayersWords = 'players in unison: 1 a solo (mono), more a section spread from left to right';
  csSectionDetuneWords = 'cents the players of a section are apart';
  csTouchWords = 'how much an accent or a soft note (X, o, !, ?, the accent: groups) changes the tone as well as the level: ' +
    '0 the level only, 1 as a dynamic mark of the same level ([f], [p]) would';
  csMalletWords = 'what strikes it, 0 to 1: the harder, the brighter the blow and the more of its own knock (the level stays)';
  csDrumDecayWords = 'how long it rings, times its natural time (lower drums ring longer)';
  csDrumPlayersWords = 'drums struck together: 1 one drum (mono), more an ensemble spread from left to right, each drum tuned ' +
    'a little apart (as loud as one)';
  csApartWords = 'seconds the players of an ensemble are apart at most (0: exactly together)';

// The value of setting SettingName in Settings, Absent when Instrument has no such setting.
function ValueOr(Instrument: TSynthInstrument; const Settings: TSynthSettingValues; const SettingName: string;
  Absent: Double): Double;
var
  SettingPos: integer;
begin
  SettingPos := Instrument.SettingIndex(SettingName);
  if SettingPos < 0 then Result := Absent else Result := Settings[SettingPos];
end;

// Setting SettingName of Settings moved to Value clipped to Low..High (when Instrument has it).
procedure Moved(Instrument: TSynthInstrument; var Settings: TSynthSettingValues; const SettingName: string;
  Value, Low, High: Double);
var
  SettingPos: integer;
begin
  SettingPos := Instrument.SettingIndex(SettingName);
  if SettingPos >= 0 then Settings[SettingPos] := EnsureRange(Value, Low, High);
end;

// Blown harder, brass is brighter: 0.03 of brightness per dB.
procedure BrassRespond(Instrument: TSynthInstrument; var Settings: TSynthSettingValues; Db: Double);
begin
  Moved(Instrument, Settings, 'brightness', Instrument.SettingValue(Settings, 'brightness') + 0.03 * Db, 0.0, 1.15);
end;

// More bow: brighter, and a harder bite at the start of the stroke.
procedure StringRespond(Instrument: TSynthInstrument; var Settings: TSynthSettingValues; Db: Double);
begin
  Moved(Instrument, Settings, 'brightness', Instrument.SettingValue(Settings, 'brightness') + 0.016 * Db, 0.0, 1.0);
  Moved(Instrument, Settings, 'accent', Instrument.SettingValue(Settings, 'accent') + 0.07 * Db, 0.0, 2.0);
end;

// Sung louder, the voices have more upper harmonics.
procedure ChoirRespond(Instrument: TSynthInstrument; var Settings: TSynthSettingValues; Db: Double);
begin
  Moved(Instrument, Settings, 'brightness', Instrument.SettingValue(Settings, 'brightness') + 0.035 * Db, 0.0, 1.0);
end;

// Struck harder: a harder blow, and the head stretched further where it has a drop.
procedure StruckRespond(Instrument: TSynthInstrument; var Settings: TSynthSettingValues; Db: Double);
begin
  Moved(Instrument, Settings, 'mallet', Instrument.SettingValue(Settings, 'mallet') + 0.025 * Db, 0.0, 1.0);
  if Instrument.SettingIndex('drop') >= 0 then
    Moved(Instrument, Settings, 'drop', Instrument.SettingValue(Settings, 'drop') * Power(10, Db / 40), 0.0, 4.0);
end;

// Strings slur while the bow stays on the string: sustained and tremolo notes.
function SlursBowed(Instrument: TSynthInstrument; const Settings: TSynthSettingValues): string;
var
  Stroke: integer;
begin
  Stroke := Round(Instrument.SettingValue(Settings, 'stroke'));
  if Stroke in [csSynthSustain, csSynthTremolo] then Exit('');
  Result := 'slurs bowed notes only: a slur needs stroke sustain or tremolo, not ' + csSynthStrokes[Stroke];
end;

// A yes-or-no setting: true / false, yes / no, on / off (any case), 1 / 0.
function ReadYesNo(const Text: string; IsText: boolean; out Number: Double): string;
var
  Lower: string;
  Value: Double;
begin
  Number := 0;
  Result := '';
  Lower := LowerCase(Text);
  if IsText then
  begin
    if (Lower = 'true') or (Lower = 'yes') or (Lower = 'on') then Number := 1.0
    else if not ((Lower = 'false') or (Lower = 'no') or (Lower = 'off')) then
      Result := 'expected true or false, got ' + SynthQuoted(Text);
  end
  else if Text = 'True' then Number := 1.0
  else if Text = 'False' then Number := 0.0
  else if SynthReadNumber(Text, Value) and ((Value = 0) or (Value = 1)) then Number := Value
  else Result := 'expected true or false, got ' + Text;
end;

function BrassSettings(Instrument: TSynthInstrument; const Settings: TSynthSettingValues): TSynthBrassSettings;
begin
  Result.Attack := Instrument.SettingValue(Settings, 'attack');
  Result.Brightness := Instrument.SettingValue(Settings, 'brightness');
  Result.Vibrato := Instrument.SettingValue(Settings, 'vibrato');
  Result.VibratoSpeed := Instrument.SettingValue(Settings, 'vibrato_speed');
  Result.VibratoDelay := Instrument.SettingValue(Settings, 'vibrato_delay');
  Result.Breath := Instrument.SettingValue(Settings, 'breath');
  Result.Ring := Instrument.SettingValue(Settings, 'ring');
  Result.Mute := ValueOr(Instrument, Settings, 'mute', 0.0);
  Result.Players := Instrument.SettingValue(Settings, 'players');
  Result.Detune := Instrument.SettingValue(Settings, 'detune');
  Result.Tuba := ValueOr(Instrument, Settings, 'tuba', 0.0);
end;

function TrumpetNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := SynthBrassNote(Fft, sbkTrumpet, Hz, SampleCount, BrassSettings(Instrument, Settings), SeedText, Phrase);
end;

function HornNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := SynthBrassNote(Fft, sbkHorn, Hz, SampleCount, BrassSettings(Instrument, Settings), SeedText, Phrase);
end;

function LowBrassNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := SynthBrassNote(Fft, sbkLowBrass, Hz, SampleCount, BrassSettings(Instrument, Settings), SeedText, Phrase);
end;

function OrganNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
var
  Organ: TSynthOrganSettings;
begin
  Organ.Registration := Round(Instrument.SettingValue(Settings, 'registration'));
  Organ.Drawbars := Instrument.SettingValue(Settings, 'drawbars');
  Organ.Tone := Instrument.SettingValue(Settings, 'tone');
  Organ.Detune := Instrument.SettingValue(Settings, 'detune');
  Organ.Chorus := Instrument.SettingValue(Settings, 'chorus');
  Organ.Chiff := Instrument.SettingValue(Settings, 'chiff');
  Organ.Attack := Instrument.SettingValue(Settings, 'attack');
  Organ.Click := Instrument.SettingValue(Settings, 'click');
  Organ.Ring := Instrument.SettingValue(Settings, 'ring');
  Result := SynthOrganNote(Fft, Hz, SampleCount, Organ, SeedText);
end;

function StringNote(var Fft: TSynthFFT; Kind: TSynthStringKind; Instrument: TSynthInstrument; Hz: Double;
  SampleCount: integer; const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
var
  Strings: TSynthStringSettings;
begin
  Strings.Stroke := Round(Instrument.SettingValue(Settings, 'stroke'));
  Strings.Players := Instrument.SettingValue(Settings, 'players');
  Strings.Attack := Instrument.SettingValue(Settings, 'attack');
  Strings.Brightness := Instrument.SettingValue(Settings, 'brightness');
  Strings.Vibrato := Instrument.SettingValue(Settings, 'vibrato');
  Strings.VibratoSpeed := Instrument.SettingValue(Settings, 'vibrato_speed');
  Strings.VibratoDelay := Instrument.SettingValue(Settings, 'vibrato_delay');
  Strings.Accent := Instrument.SettingValue(Settings, 'accent');
  Strings.Length := Instrument.SettingValue(Settings, 'length');
  Strings.Speed := Instrument.SettingValue(Settings, 'speed');
  Strings.Decay := Instrument.SettingValue(Settings, 'decay');
  Strings.Bow := Instrument.SettingValue(Settings, 'bow');
  Strings.Mute := Instrument.SettingValue(Settings, 'mute');
  Strings.Detune := Instrument.SettingValue(Settings, 'detune');
  Strings.Ring := Instrument.SettingValue(Settings, 'ring');
  Result := SynthStringNote(Fft, Kind, Hz, SampleCount, Strings, SeedText, Phrase);
end;

function ViolinsNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := StringNote(Fft, sskViolin, Instrument, Hz, SampleCount, Settings, SeedText, Phrase);
end;

function ViolasNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := StringNote(Fft, sskViola, Instrument, Hz, SampleCount, Settings, SeedText, Phrase);
end;

function CellosNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := StringNote(Fft, sskCello, Instrument, Hz, SampleCount, Settings, SeedText, Phrase);
end;

function DoubleBassesNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := StringNote(Fft, sskBass, Instrument, Hz, SampleCount, Settings, SeedText, Phrase);
end;

// Every drum setting Instrument has, by name; the others 0.
function DrumSettings(Instrument: TSynthInstrument; const Settings: TSynthSettingValues): TSynthDrumSettings;
begin
  Result.Stroke := Round(ValueOr(Instrument, Settings, 'stroke', 0.0));
  Result.Speed := ValueOr(Instrument, Settings, 'speed', 0.0);
  Result.Mallet := ValueOr(Instrument, Settings, 'mallet', 0.0);
  Result.Decay := ValueOr(Instrument, Settings, 'decay', 1.0);
  Result.Ring := ValueOr(Instrument, Settings, 'ring', 0.0);
  Result.Drop := ValueOr(Instrument, Settings, 'drop', 0.0);
  Result.Shell := ValueOr(Instrument, Settings, 'shell', 0.0);
  Result.Pitch := ValueOr(Instrument, Settings, 'pitch', 0.0);
  Result.Edge := ValueOr(Instrument, Settings, 'edge', 0.0);
  Result.Players := ValueOr(Instrument, Settings, 'players', 1.0);
  Result.Apart := ValueOr(Instrument, Settings, 'apart', 0.0);
  Result.Snares := ValueOr(Instrument, Settings, 'snares', 0.0);
  Result.Bloom := ValueOr(Instrument, Settings, 'bloom', 0.0);
end;

function TimpaniNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := SynthPitchedDrumNote(Fft, shkTimpano, Hz, SampleCount, DrumSettings(Instrument, Settings), SeedText);
end;

function TomsNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
begin
  Result := SynthPitchedDrumNote(Fft, shkTom, Hz, SampleCount, DrumSettings(Instrument, Settings), SeedText);
end;

function TaikoHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
begin
  Result := SynthBigDrumHit(Fft, shkTaiko, DrumSettings(Instrument, Settings), SeedShift);
end;

function BassDrumHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
begin
  Result := SynthBigDrumHit(Fft, shkBassDrum, DrumSettings(Instrument, Settings), SeedShift);
end;

function FrameDrumHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
begin
  Result := SynthBigDrumHit(Fft, shkFrameDrum, DrumSettings(Instrument, Settings), SeedShift);
end;

function SnareDrumHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
begin
  Result := SynthSnareDrumHit(Fft, DrumSettings(Instrument, Settings), SynthSampleCount(Held), SeedShift);
end;

function CymbalHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
begin
  Result := SynthMetalHit(Fft, smkCymbal, DrumSettings(Instrument, Settings), SynthSampleCount(Held), SeedShift);
end;

function TamTamHit(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Held: Double; SeedShift: integer): TSynthChannels;
begin
  Result := SynthMetalHit(Fft, smkTamTam, DrumSettings(Instrument, Settings), SynthSampleCount(Held), SeedShift);
end;

function ChoirNote(var Fft: TSynthFFT; Instrument: TSynthInstrument; Hz: Double; SampleCount: integer;
  const Settings: TSynthSettingValues; const SeedText: string; const Phrase: TSynthPhrase): TSynthChannels;
var
  Choir: TSynthChoirSettings;
begin
  Choir.Vowel := Round(Instrument.SettingValue(Settings, 'vowel'));
  Choir.Voices := Round(Instrument.SettingValue(Settings, 'voices'));
  Choir.Morph := Round(Instrument.SettingValue(Settings, 'morph'));
  Choir.Syllable := Round(Instrument.SettingValue(Settings, 'syllable'));
  Choir.Singers := Instrument.SettingValue(Settings, 'singers');
  Choir.Attack := Instrument.SettingValue(Settings, 'attack');
  Choir.Brightness := Instrument.SettingValue(Settings, 'brightness');
  Choir.Vibrato := Instrument.SettingValue(Settings, 'vibrato');
  Choir.VibratoSpeed := Instrument.SettingValue(Settings, 'vibrato_speed');
  Choir.VibratoDelay := Instrument.SettingValue(Settings, 'vibrato_delay');
  Choir.Breath := Instrument.SettingValue(Settings, 'breath');
  Choir.Detune := Instrument.SettingValue(Settings, 'detune');
  Choir.Ring := Instrument.SettingValue(Settings, 'ring');
  Choir.Turn := Instrument.SettingValue(Settings, 'turn');
  Choir.Whisper := Instrument.SettingValue(Settings, 'whisper');
  Choir.Soloist := Instrument.SettingValue(Settings, 'soloist') <> 0;
  Result := SynthChoirNote(Fft, Hz, SampleCount, Choir, SeedText, Phrase);
end;

function AddOrchestral(const Name, Words: string; Level: Double; Octave: integer; const Low, High, Group: string;
  Sound: TSynthNoteSound; Respond: TSynthDynamicResponse; SlurCheck: TSynthSlurCheck): TSynthInstrument;
begin
  Result := SynthAddInstrument(Name, sikNote, Group, Level, Octave, Words);
  Result.Seeded := True;
  Result.RangeLow := Low;
  Result.RangeHigh := High;
  Result.NoteSound := Sound;
  Result.Respond := Respond;
  Result.SlurCheck := SlurCheck;
end;

// An orchestral drum or metal: a drum whose blow is harder the louder it is played (its touch setting added last, AddTouch).
function AddStruck(const Name, Words: string; Level: Double; Sound: TSynthHitSound): TSynthInstrument;
begin
  Result := SynthAddInstrument(Name, sikDrum, 'percussion', Level, csSynthNoOctave, Words);
  Result.HitSound := Sound;
  Result.Respond := @StruckRespond;
end;

procedure AddTouch(Instrument: TSynthInstrument);
begin
  SynthAddSetting(Instrument, 'touch', 0.0, 0.0, 1.0, csTouchWords, []);
end;

procedure AddVibrato(Instrument: TSynthInstrument; Speed, Delay: Double);
begin
  SynthAddSetting(Instrument, 'vibrato_speed', Speed, 2.0, 10.0, 'vibrato speed in Hz (4.5 slow and wide, 5-6 usual, 7 nervous)', []);
  SynthAddSetting(Instrument, 'vibrato_delay', Delay, 0.0, 3.0, 'seconds a note sounds before its vibrato begins ' +
    '(0: from the start; 0.5-1: only long notes get any)', []);
end;

// The brass settings up to touch (the original's _brass_settings without its further ones).
procedure AddBrassSettings(Instrument: TSynthInstrument; Attack, Brightness, Vibrato, Ring: Double);
begin
  SynthAddSetting(Instrument, 'attack', Attack, 0.01, 4.0, 'seconds to reach full level: 0.02-0.06 tongued (hard, with a short ' +
    'accent), 0.15-0.4 soft, 1 and more a swell that opens as it grows', []);
  SynthAddSetting(Instrument, 'brightness', Brightness, 0.0, 1.0, 'how hard it is blown: 0 round and dark (pianissimo), 1 blaring ' +
    '(fortissimo); the level stays, the harmonics change', []);
  SynthAddSetting(Instrument, 'vibrato', Vibrato, 0.0, 40.0, 'vibrato depth in cents; it begins `vibrato_delay` s into a note, so ' +
    'short notes have none', []);
  AddVibrato(Instrument, 5.3, 0.28);
  SynthAddSetting(Instrument, 'breath', 1.0, 0.0, 4.0, 'level of the breath noise (1 natural, 0 none)', []);
  SynthAddSetting(Instrument, 'ring', Ring, 0.03, 2.0, 'seconds of the release after its held steps', []);
  SynthAddSetting(Instrument, 'glide', 0.06, 0.01, 1.0, csGlideWords, []);
  AddTouch(Instrument);
end;

procedure AddStringSettings(Instrument: TSynthInstrument; Players: Double);
begin
  SynthAddSetting(Instrument, 'stroke', 0.0, 0.0, High(csSynthStrokes), 'how it is played: sustain: bowed for as long as its ' +
    'steps hold it; spiccato: one short bounced stroke per note, the same every time (for ostinatos; `length` 0.15 is a ' +
    'staccato); tremolo: a held note of fast bow strokes (`speed`); pizzicato: plucked, ringing until its steps end', csSynthStrokes);
  SynthAddSetting(Instrument, 'players', Players, 1.0, csSynthMostStringPlayers, 'players in unison: 1 a solo (mono), more a ' +
    'section spread from left to right (each with its own instrument, tuning, vibrato and timing; as loud as one player)', []);
  SynthAddSetting(Instrument, 'attack', 0.1, 0.02, 4.0, 'sustain, tremolo: seconds to reach full level: 0.03-0.06 a firm stroke ' +
    'with a bite, 0.1-0.3 smooth, 0.5 and more a swell', []);
  SynthAddSetting(Instrument, 'brightness', 0.5, 0.0, 1.0, 'where the bow is: 0 over the fingerboard (sul tasto: dark, ' +
    'flute-like), 0.5 ordinary, 1 at the bridge (sul ponticello: glassy, thin); the level stays', []);
  SynthAddSetting(Instrument, 'vibrato', 12.0, 0.0, 50.0, 'sustain: vibrato depth in cents; it begins `vibrato_delay` s into a ' +
    'note and takes 0.35 s to grow, so short notes have none', []);
  AddVibrato(Instrument, 5.8, 0.16);
  SynthAddSetting(Instrument, 'accent', 1.0, 0.0, 2.0, 'the bite at the start of a stroke (0 none, 1 natural, 2 hard): scratch, ' +
    'a short overshoot, more highs; tremolo: how deep each stroke dips; pizzicato: how hard it is plucked', []);
  SynthAddSetting(Instrument, 'length', 0.07, 0.03, 0.4, 'spiccato: seconds the bow stays on the string (0.05 light and bounced, ' +
    '0.07 spiccato, 0.15-0.25 staccato to marcato)', []);
  SynthAddSetting(Instrument, 'speed', 13.0, 6.0, 20.0, 'tremolo: bow strokes per second (the players of a section each a ' +
    'little off, so a section shimmers)', []);
  SynthAddSetting(Instrument, 'decay', 1.0, 0.3, 3.0, 'spiccato, pizzicato: how long the string rings on, times its natural ' +
    'time (low notes ring longer)', []);
  SynthAddSetting(Instrument, 'bow', 1.0, 0.0, 4.0, 'level of the bow''s rosin noise and scratch (1 natural, 0 none)', []);
  SynthAddSetting(Instrument, 'mute', 0.0, 0.0, 1.0, 'a mute on the bridge (con sordino): 0 open, 1 muted (veiled, the highs ' +
    'and the nasal peak gone)', []);
  SynthAddSetting(Instrument, 'detune', 8.0, 0.0, 30.0, csSectionDetuneWords, []);
  SynthAddSetting(Instrument, 'ring', 0.25, 0.03, 3.0, 'seconds of the release after its held steps (the string rings on as it ' +
    'darkens; notes that follow without a rest overlap into a legato)', []);
  SynthAddSetting(Instrument, 'glide', 0.06, 0.01, 1.0, csGlideWords, []);
  AddTouch(Instrument);
end;

procedure AddRoll(Instrument: TSynthInstrument; Speed, Low, High: Double);
begin
  SynthAddSetting(Instrument, 'stroke', 0.0, 0.0, 1.0, 'hit: one blow; roll: fast blows of both hands for as long as its steps ' +
    'hold it ("x - - -"), at a steady level: shape a crescendo with a volume curve', ['hit', 'roll']);
  SynthAddSetting(Instrument, 'speed', Speed, Low, High, 'roll: blows per second', []);
end;

procedure AddSwell(Instrument: TSynthInstrument; Speed: Double);
begin
  SynthAddSetting(Instrument, 'stroke', 0.0, 0.0, 1.0, 'hit: one blow, ringing out; swell: a roll with soft mallets that grows ' +
    'from nearly nothing until its held steps end ("x | - | - | -"), then rings out: end it on the bar where the hit falls',
    ['hit', 'swell']);
  SynthAddSetting(Instrument, 'speed', Speed, 5.0, 24.0, 'swell: blows per second', []);
end;

// The registrations' names and the words of the registration setting.
function RegistrationNames: TStringArray;
var
  RegistrationPos: integer;
begin
  Result := nil;
  SetLength(Result, Length(csSynthRegistrations));
  for RegistrationPos := 0 to High(csSynthRegistrations) do Result[RegistrationPos] := csSynthRegistrations[RegistrationPos].Name;
end;

function RegistrationWords: string;
var
  RegistrationPos: integer;
begin
  Result := 'the stops drawn: ';
  for RegistrationPos := 0 to High(csSynthRegistrations) do
  begin
    if RegistrationPos > 0 then Result := Result + '; ';
    Result := Result + csSynthRegistrations[RegistrationPos].Name + ': ' + csSynthRegistrations[RegistrationPos].Words;
  end;
end;

// The orchestral instruments of the original's INSTRUMENTS (after soft_lead, before the pads), in its order.
procedure AddOrchestra;
var
  Instrument: TSynthInstrument;
begin
  Instrument := AddOrchestral('trumpet', 'a solo trumpet: bright and singing; the tone opens as each note speaks, vibrato ' +
    'comes in on held notes', 0.1, 4, 'E3', 'C6', 'brass', @TrumpetNote, @BrassRespond, @SlursAlways);
  AddBrassSettings(Instrument, 0.05, 0.6, 9.0, 0.12);
  SynthAddSetting(Instrument, 'mute', 0.0, 0.0, 1.0, csMuteWords, []);
  SynthAddSetting(Instrument, 'players', 1.0, 1.0, 6.0, csPlayersWords, []);
  SynthAddSetting(Instrument, 'detune', 6.0, 0.0, 25.0, csSectionDetuneWords, []);
  Instrument := AddOrchestral('horn', 'a horn (French horn): round, warm and distant, darker than the trumpet; `"players": 4` ' +
    'is the film-score horn section', 0.113, 3, 'B1', 'F5', 'brass', @HornNote, @BrassRespond, @SlursAlways);
  AddBrassSettings(Instrument, 0.09, 0.4, 0.0, 0.18);
  SynthAddSetting(Instrument, 'mute', 0.0, 0.0, 1.0, csMuteWords, []);
  SynthAddSetting(Instrument, 'players', 1.0, 1.0, 8.0, csPlayersWords, []);
  SynthAddSetting(Instrument, 'detune', 6.0, 0.0, 25.0, csSectionDetuneWords, []);
  Instrument := AddOrchestral('low_brass', 'a low brass section (trombones, with `tuba` a tuba an octave under them): ' +
    'sustained chords, and with a long `attack` the low swell ("braam") of film scores', 0.12, 2, 'E1', 'F4', 'brass',
    @LowBrassNote, @BrassRespond, @SlursAlways);
  AddBrassSettings(Instrument, 0.07, 0.55, 0.0, 0.25);
  SynthAddSetting(Instrument, 'players', 4.0, 1.0, 8.0, csPlayersWords, []);
  SynthAddSetting(Instrument, 'detune', 7.0, 0.0, 25.0, csSectionDetuneWords, []);
  SynthAddSetting(Instrument, 'tuba', 0.0, 0.0, 1.5, 'level of a tuba doubling each note an octave lower (0 none)', []);

  Instrument := AddOrchestral('organ', 'a drawbar organ: nine ranks at the organ footages; `registration` picks a named one (' +
    SynthJoinNames(RegistrationNames) + '), `drawbars` sets the nine bars yourself; hold chords with "* | - | - | -" and ' +
    'give it a long reverb', 0.14, 3, 'C1', 'C7', 'organ', @OrganNote, nil, nil);
  SynthAddSetting(Instrument, 'registration', 0.0, 0.0, High(csSynthRegistrations), RegistrationWords, RegistrationNames);
  SynthAddSetting(Instrument, 'drawbars', 0.0, 0.0, 888888888.0, 'the nine drawbars 16'' 5 1/3'' 8'' 4'' 2 2/3'' 2'' 1 3/5'' ' +
    '1 1/3'' 1'', each 0 (off) to 8 (full; a step down halves the power), in quotes: "00 8400 000"; they replace the ' +
    'registration''s bars, the pipes stay its kind (0: the registration''s own)', []);
  Instrument.Settings[High(Instrument.Settings)].ReadValue := @SynthReadDrawbars;
  Instrument.Settings[High(Instrument.Settings)].IsDigitsText := True;
  SynthAddSetting(Instrument, 'tone', 7000.0, 500.0, 12000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'detune', 0.0, 0.0, 15.0, 'cents the ranks are out of tune with each other (about a third of ' +
    'it): a chord shimmers slowly, a held note''s tone drifts (0: every rank in tune, the tone stands still); with `chorus` ' +
    'its pipes are a further 1-2 times this apart (then at least 3)', []);
  SynthAddSetting(Instrument, 'chorus', 0.0, 0.0, 1.0, 'level of a second, detuned pipe on every rank: a slow beating like a ' +
    'celeste stop (0 none: a steady tone)', []);
  SynthAddSetting(Instrument, 'chiff', 1.0, 0.0, 3.0, 'strength of the pipes'' speech noise, times the registration''s own ' +
    '(0 none; drawbar and full have none)', []);
  SynthAddSetting(Instrument, 'attack', 1.0, 0.2, 5.0, 'how slowly the pipes speak, times the registration''s own (low pipes ' +
    'speak later than high ones)', []);
  SynthAddSetting(Instrument, 'click', 0.0, 0.0, 1.0, 'level of a key click when a key goes down and up (0 none)', []);
  SynthAddSetting(Instrument, 'ring', 0.09, 0.02, 2.0, 'seconds of the release after its held steps', []);

  Instrument := AddOrchestral('violins', 'a violin section (`"players": 1`: a solo violin): bowed, with the body of the ' +
    'instrument in the tone; `stroke` picks sustain, spiccato, tremolo or pizzicato', 0.115, 4, 'G3', 'C7', 'strings',
    @ViolinsNote, @StringRespond, @SlursBowed);
  AddStringSettings(Instrument, 6.0);
  Instrument := AddOrchestral('violas', 'a viola section: the darker, slightly nasal middle voice of the strings; strokes as ' +
    'for the violins', 0.115, 3, 'C3', 'E6', 'strings', @ViolasNote, @StringRespond, @SlursBowed);
  AddStringSettings(Instrument, 5.0);
  Instrument := AddOrchestral('cellos', 'a cello section: warm tenor and bass lines, low ostinatos (`"stroke": "spiccato"`); ' +
    'strokes as for the violins', 0.115, 2, 'C2', 'A5', 'strings', @CellosNote, @StringRespond, @SlursBowed);
  AddStringSettings(Instrument, 4.0);
  Instrument := AddOrchestral('double_basses', 'a double bass section: the floor of the strings; bowed, or `"stroke": ' +
    '"pizzicato"` for a plucked bass line', 0.115, 1, 'C1', 'G4', 'strings', @DoubleBassesNote, @StringRespond, @SlursBowed);
  AddStringSettings(Instrument, 3.0);

  Instrument := AddOrchestral('timpani', 'timpani (kettledrums), played by note name ("D2 . . A2"): a drum with a pitch, its ' +
    'overtones a fifth, an octave and a tenth above the note; `"stroke": "roll"` for a roll', 0.22, 2, 'D2', 'A3', 'percussion',
    @TimpaniNote, @StruckRespond, nil);
  AddRoll(Instrument, 11.0, 5.0, 22.0);
  SynthAddSetting(Instrument, 'mallet', 0.4, 0.0, 1.0, csMalletWords + ': 0.15 soft felt (round, for rolls), 0.4 medium, 0.8 ' +
    'wood (clear, hard)', []);
  SynthAddSetting(Instrument, 'decay', 1.0, 0.2, 2.5, csDrumDecayWords, []);
  SynthAddSetting(Instrument, 'ring', 3.0, 0.05, 8.0, 'seconds it rings on after its held steps before a hand damps it: 3 lets ' +
    'it ring out, 0.1-0.3 is a damped (secco) note', []);
  AddTouch(Instrument);
  Instrument := AddOrchestral('toms', 'concert toms from high to floor, played by note name (a fill: "C4 A3 F3 . D3 A2 F2 ."): ' +
    'the pitch falls as the head settles, the shell rings under it', 0.24, 2, 'G1', 'C5', 'percussion', @TomsNote,
    @StruckRespond, nil);
  AddRoll(Instrument, 14.0, 5.0, 26.0);
  SynthAddSetting(Instrument, 'mallet', 0.75, 0.0, 1.0, csMalletWords + ': 0.2 a felt mallet (round, like small timpani), ' +
    '0.75 a stick', []);
  SynthAddSetting(Instrument, 'drop', 1.0, 0.0, 4.0, 'semitones the pitch starts sharp before it falls to the note (0 none, ' +
    '2-3 a slack, growling head)', []);
  SynthAddSetting(Instrument, 'decay', 1.0, 0.2, 3.0, csDrumDecayWords, []);
  SynthAddSetting(Instrument, 'shell', 1.0, 0.0, 3.0, 'level of the shell''s own ring (0: the head alone)', []);
  SynthAddSetting(Instrument, 'ring', 1.5, 0.05, 6.0, 'seconds it rings on after its held steps before it is damped', []);
  AddTouch(Instrument);

  Instrument := AddStruck('taiko', 'a taiko, the big drum of film-score hits: a hard stick on a thick head over a barrel, a ' +
    'crack and a long low tail; `players` makes it an ensemble', 0.3, @TaikoHit);
  SynthAddSetting(Instrument, 'pitch', 62.0, 36.0, 130.0, 'the head''s lowest note in Hz (45 huge, 62 big, 100 a smaller drum ' +
    'answering)', []);
  SynthAddSetting(Instrument, 'mallet', 0.7, 0.0, 1.0, csMalletWords, []);
  SynthAddSetting(Instrument, 'decay', 1.0, 0.2, 2.5, csDrumDecayWords, []);
  SynthAddSetting(Instrument, 'drop', 1.5, 0.0, 4.0, 'semitones the pitch starts sharp before it falls', []);
  SynthAddSetting(Instrument, 'players', 1.0, 1.0, 8.0, csDrumPlayersWords, []);
  SynthAddSetting(Instrument, 'apart', 0.022, 0.0, 0.08, csApartWords, []);
  AddTouch(Instrument);
  Instrument := AddStruck('bass_drum', 'a concert bass drum (gran cassa): a soft beater on a wide head, a deep bloom without a ' +
    'click and a long tail', 0.3, @BassDrumHit);
  SynthAddSetting(Instrument, 'pitch', 40.0, 26.0, 75.0, 'the head''s lowest note in Hz', []);
  SynthAddSetting(Instrument, 'mallet', 0.25, 0.0, 1.0, csMalletWords, []);
  SynthAddSetting(Instrument, 'decay', 1.0, 0.2, 2.5, csDrumDecayWords, []);
  SynthAddSetting(Instrument, 'players', 1.0, 1.0, 4.0, csDrumPlayersWords, []);
  SynthAddSetting(Instrument, 'apart', 0.03, 0.0, 0.08, csApartWords, []);
  AddTouch(Instrument);
  Instrument := AddStruck('frame_drum', 'a frame drum played by hand: one head on a hoop; `edge` moves the stroke from the ' +
    'deep middle to the bright rim', 0.2, @FrameDrumHit);
  SynthAddSetting(Instrument, 'pitch', 110.0, 55.0, 280.0, 'the head''s lowest note in Hz', []);
  SynthAddSetting(Instrument, 'mallet', 0.4, 0.0, 1.0, csMalletWords + ': 0.2 the flat hand, 0.4 fingers, 0.9 a stick', []);
  SynthAddSetting(Instrument, 'edge', 0.0, 0.0, 1.0, 'where it is struck: 0 the middle (deep, open), 1 at the rim (short and ' +
    'bright); change it per section, or use two tracks for a pattern of both', []);
  SynthAddSetting(Instrument, 'decay', 1.0, 0.2, 2.5, csDrumDecayWords, []);
  SynthAddSetting(Instrument, 'players', 1.0, 1.0, 8.0, csDrumPlayersWords, []);
  SynthAddSetting(Instrument, 'apart', 0.015, 0.0, 0.08, csApartWords, []);
  AddTouch(Instrument);
  Instrument := AddStruck('snare_drum', 'an orchestral snare drum: a short head and the rattle of the snare wires; `"stroke": ' +
    '"roll"` for a roll, `players` for a line of field drums', 0.22, @SnareDrumHit);
  AddRoll(Instrument, 26.0, 10.0, 40.0);
  SynthAddSetting(Instrument, 'pitch', 185.0, 130.0, 280.0, 'the head''s lowest note in Hz', []);
  SynthAddSetting(Instrument, 'mallet', 0.7, 0.0, 1.0, csMalletWords, []);
  SynthAddSetting(Instrument, 'snares', 1.0, 0.0, 2.0, 'level of the snare wires (0: snares off, a dry tom-like drum)', []);
  SynthAddSetting(Instrument, 'decay', 1.0, 0.4, 2.5, 'how long head and wires ring, times their natural time', []);
  SynthAddSetting(Instrument, 'players', 1.0, 1.0, 8.0, csDrumPlayersWords, []);
  SynthAddSetting(Instrument, 'apart', 0.012, 0.0, 0.08, csApartWords, []);
  AddTouch(Instrument);
  Instrument := AddStruck('cymbal', 'a suspended cymbal: a blow that rings for seconds (a crash with a soft start), or ' +
    '`"stroke": "swell"`, the mallet roll that grows into a hit (stereo)', 0.065, @CymbalHit);
  AddSwell(Instrument, 14.0);
  SynthAddSetting(Instrument, 'pitch', 1.0, 0.6, 1.6, 'the size: under 1 a larger, lower cymbal, over 1 a smaller, higher one', []);
  SynthAddSetting(Instrument, 'mallet', 0.5, 0.0, 1.0, csMalletWords + ': 0.2 soft yarn (a wash), 0.5 a medium mallet, 1 a ' +
    'stick (a ping)', []);
  SynthAddSetting(Instrument, 'decay', 1.0, 0.2, 2.0, 'how long it rings, times its natural time', []);
  AddTouch(Instrument);
  Instrument := AddStruck('tam_tam', 'a tam-tam (a large flat gong): a dark blow whose highs arrive a second later and a very ' +
    'long tail; `"stroke": "swell"` grows into one (stereo)', 0.1, @TamTamHit);
  AddSwell(Instrument, 9.0);
  SynthAddSetting(Instrument, 'pitch', 1.0, 0.6, 1.8, 'the size: under 1 a larger, lower gong, over 1 a smaller one', []);
  SynthAddSetting(Instrument, 'mallet', 0.3, 0.0, 1.0, csMalletWords, []);
  SynthAddSetting(Instrument, 'bloom', 1.0, 0.0, 2.0, 'how much the highs grow in after the blow (0: none, a dull gong; 2: a ' +
    'roaring one)', []);
  SynthAddSetting(Instrument, 'decay', 1.0, 0.2, 2.0, 'how long it rings, times its natural time', []);
  AddTouch(Instrument);

  Instrument := AddOrchestral('choir', 'a choir holding a vowel or singing syllables (no words): `vowel` picks ' +
    SynthJoinNames(csSynthVowels) + '; `syllable` a consonant into a vowel or two vowels (la, na, ma, da, mm-ah, ah-oh ...; ' +
    'also per note: [la]); `voices` who sings (' + SynthJoinNames(csSynthVoices) + '); `"soloist": true` one solo voice; ' +
    '`whisper` breath instead of tone; hold chords with "* | - | - | -" in a hall', 0.125, 3, 'E2', 'C6', 'choir',
    @ChoirNote, @ChoirRespond, @SlursAlways);
  SynthAddSetting(Instrument, 'vowel', 0.0, 0.0, High(csSynthVowels), 'the vowel held: ooh (dark, round), aah (open, full), eeh ' +
    '(brighter, as in "bed"), mm (a hum, the mouth closed), oh, ee (thin and bright)', csSynthVowels);
  SynthAddSetting(Instrument, 'voices', 0.0, 0.0, High(csSynthVoices), 'who sings: mixed (every note by the kinds of voice that ' +
    'reach it: basses lowest, then tenors, altos, sopranos), men (basses and tenors), women (altos and sopranos), or one kind ' +
    'for every note', csSynthVoices);
  SynthAddSetting(Instrument, 'singers', 8.0, 1.0, 16.0, 'singers on each note: each with its own throat, tuning, vibrato and ' +
    'entry (as loud as one; 1 is a single, plainly synthetic voice, mono)', []);
  SynthAddSetting(Instrument, 'attack', 0.25, 0.03, 4.0, 'seconds to reach full level (each singer a little sooner or later): ' +
    '0.08 firm, 0.25 sung, 1 and more a swell', []);
  SynthAddSetting(Instrument, 'brightness', 0.5, 0.0, 1.0, 'how the voices sing: 0 soft and covered, 1 full voice (more upper ' +
    'harmonics; the level stays)', []);
  SynthAddSetting(Instrument, 'vibrato', 16.0, 0.0, 50.0, 'vibrato depth in cents; every singer has its own speed, depth and ' +
    'delay around `vibrato_speed` and `vibrato_delay`; 0 is a straight, early-music tone', []);
  AddVibrato(Instrument, 5.5, 0.3);
  SynthAddSetting(Instrument, 'breath', 1.0, 0.0, 4.0, 'level of the breath in the voices (1 natural, 0 none, 3 airy)', []);
  SynthAddSetting(Instrument, 'detune', 10.0, 0.0, 30.0, 'cents the singers of a section are apart', []);
  SynthAddSetting(Instrument, 'morph', 0.0, 0.0, High(csSynthMorphs), 'the vowel a held note turns into over its middle (none: ' +
    'it keeps its vowel): `"vowel": "mm", "morph": "aah"` opens from a hum; with `"syllable": "vowel"` only (a syllable sings its own ' +
    'vowels: `"syllable": "mm-ah"` for a hum that opens)', csSynthMorphs);
  SynthAddSetting(Instrument, 'ring', 0.4, 0.05, 3.0, 'seconds of the release after its held steps (notes that follow without a ' +
    'rest overlap)', []);
  SynthAddSetting(Instrument, 'glide', 0.08, 0.01, 1.0, csGlideWords, []);
  AddTouch(Instrument);
  SynthAddSetting(Instrument, 'syllable', 0.0, 0.0, High(csSynthSyllables), 'what each note sings: vowel (the `vowel` setting ' +
    'held, no consonant), a soft consonant l, n, m or d into a vowel (la lo loo le lee, na ..., ma ..., da ...: a = aah, o = ' +
    'oh, oo = ooh, e = eeh, ee = ee), or two vowels, the second from `turn` on (mm-ah mm-oh mm-oo ah-oh oo-ah oh-ah ah-ee); a ' +
    'consonant starts the note at once (`attack` then shapes nothing); inside a slur only where a mark writes one',
    csSynthSyllables);
  SynthAddSetting(Instrument, 'turn', 0.5, 0.1, 0.9, 'two-vowel syllables: where in the note the second vowel takes over, as a ' +
    'share of the note (it glides over 0.15 s)', []);
  SynthAddSetting(Instrument, 'soloist', 0.0, 0.0, 1.0, 'true: one solo voice instead of the section (mono; `singers` ignored): ' +
    'brighter, with the singer''s formant near 3 kHz, a wider vibrato that comes later, a scoop up into each note and more ' +
    'breath; a track of its own over a choir track', []);
  Instrument.Settings[High(Instrument.Settings)].ReadValue := @ReadYesNo;
  SynthAddSetting(Instrument, 'whisper', 0.0, 0.0, 1.0, 'breath instead of tone: 0 sung, 0.3-0.6 breathy, 1 an unvoiced ' +
    'whisper (noise through the vowel''s formants, about as loud as the voice)', []);
end;

// The 44 instruments of the original's INSTRUMENTS, in its order.
procedure AddCatalogue;
var
  Instrument: TSynthInstrument;
begin
  Instrument := AddDrum('kick', 'a soft electronic kick: a sine gliding from `high` to `low` Hz, a faint click', 0.75, 'drums');
  Instrument.HitSound := @KickHit;
  SynthAddSetting(Instrument, 'high', 92.0, 60.0, 160.0, 'start pitch in Hz', []);
  SynthAddSetting(Instrument, 'low', 47.0, 35.0, 70.0, 'end pitch in Hz', []);
  SynthAddSetting(Instrument, 'decay', 0.16, 0.05, 0.6, csDecayWords, []);
  SynthAddSetting(Instrument, 'click', 0.06, 0.0, 0.3, 'level of the click', []);
  Instrument := AddDrum('clap', 'a soft clap: noise around `tone` Hz with a short low body', 0.13, 'drums');
  Instrument.HitSound := @ClapHit;
  SynthAddSetting(Instrument, 'tone', 1300.0, 600.0, 3000.0, 'centre of the noise in Hz', []);
  Instrument := AddDrum('hat', 'a soft closed hi-hat: a short noise burst, 4.5-9 kHz', 0.06, 'drums');
  Instrument.HitSound := @HatHit;
  SynthAddSetting(Instrument, 'decay', 0.022, 0.008, 0.08, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 6500.0, 4500.0, 9000.0, 'centre in Hz', []);
  Instrument := AddDrum('open_hat', 'an open hi-hat: a longer noise burst, 4.5-9 kHz', 0.07, 'drums');
  Instrument.HitSound := @OpenHatHit;
  SynthAddSetting(Instrument, 'decay', 0.05, 0.02, 0.2, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 7000.0, 4500.0, 9000.0, 'centre in Hz', []);
  Instrument := AddDrum('gated_snare', 'an 80s gated-reverb snare: a crack, a falling body tone and a wide noise room ' +
    'cut off after `gate` s (stereo)', 0.12, 'drums');
  Instrument.HitSound := @GatedSnareHit;
  SynthAddSetting(Instrument, 'gate', 0.24, 0.08, 0.6, 'seconds the room is held before it is cut', []);
  SynthAddSetting(Instrument, 'body', 190.0, 120.0, 320.0, 'pitch of the body in Hz', []);
  Instrument := AddDrum('snap', 'a soft snare-like snap: a short noise burst around `tone` Hz', 0.08, 'drums');
  Instrument.HitSound := @SnapHit;
  SynthAddSetting(Instrument, 'tone', 1800.0, 800.0, 4000.0, 'centre of the noise in Hz', []);
  SynthAddSetting(Instrument, 'decay', 0.012, 0.004, 0.05, csDecayWords, []);
  Instrument := AddDrum('tick', 'a clock tick: a 4 ms click with a little ring at `tone` Hz', 0.04, 'drums');
  Instrument.HitSound := @TickHit;
  SynthAddSetting(Instrument, 'tone', 3600.0, 1500.0, 6000.0, 'pitch of the ring in Hz', []);
  Instrument := AddDrum('boom', 'a deep low boom (2.4 s) to mark a lift', 0.5, 'drums');
  Instrument.HitSound := @BoomHit;
  SynthAddSetting(Instrument, 'low', 38.0, 30.0, 60.0, 'pitch in Hz', []);
  SynthAddSetting(Instrument, 'decay', 0.8, 0.2, 2.0, csDecayWords, []);
  Instrument := AddDrum('riser', 'a noise riser: noise sweeping from `low` to `high` Hz and swelling until its held steps end',
    0.07, 'noises');
  Instrument.HitSound := @RiserHit;
  SynthAddSetting(Instrument, 'low', 300.0, 100.0, 2000.0, 'start in Hz', []);
  SynthAddSetting(Instrument, 'high', 2500.0, 800.0, 6000.0, 'end in Hz', []);
  Instrument := AddDrum('pulsar', 'a pulsar tick: a radio pulsar''s pulse as sound, a short chirp falling from `high` to ' +
    '`low` Hz with a burst of static', 0.15, 'noises');
  Instrument.HitSound := @PulsarHit;
  SynthAddSetting(Instrument, 'high', 1400.0, 300.0, 3000.0, 'start of the chirp in Hz', []);
  SynthAddSetting(Instrument, 'low', 160.0, 60.0, 600.0, 'end of the chirp in Hz', []);
  SynthAddSetting(Instrument, 'sweep', 0.035, 0.01, 0.15, 'seconds of the chirp', []);
  SynthAddSetting(Instrument, 'noise', 0.6, 0.0, 1.5, 'level of the static burst', []);
  SynthAddSetting(Instrument, 'tone', 1800.0, 800.0, 5000.0, csToneWords, []);
  Instrument := AddDrum('static', 'soft stereo radio static for its held steps (hold it: "x | - | - | -"), its level ' +
    'wandering slowly', 0.008, 'noises');
  Instrument.HitSound := @StaticHit;
  SynthAddSetting(Instrument, 'low', 1800.0, 200.0, 4000.0, 'lowest frequency in Hz', []);
  SynthAddSetting(Instrument, 'high', 4200.0, 1000.0, 9000.0, 'highest frequency in Hz', []);
  SynthAddSetting(Instrument, 'wander', 1.5, 0.2, 6.0, 'seconds over which the level wanders', []);
  SynthAddSetting(Instrument, 'fade', 0.3, 0.02, 3.0, 'seconds of fade in and out', []);

  Instrument := AddVoice('synth_bass', 'a warm saw-like synth bass whose upper harmonics die first', 0.45, 2, 'basses');
  Instrument.NoteSound := @SynthBassNote;
  SynthAddSetting(Instrument, 'decay', 0.1, 0.03, 1.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 600.0, 200.0, 2000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 0.05, 0.0, 2.0, csRingWords, []);
  Instrument := AddVoice('analog_bass', 'an analog-style bass: two detuned saws through a low-pass closing from `tone` to ' +
    '`closed` Hz', 0.32, 2, 'basses');
  Instrument.NoteSound := @AnalogBassNote;
  SynthAddSetting(Instrument, 'decay', 0.12, 0.03, 1.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 1400.0, 300.0, 4000.0, 'filter cutoff at the attack in Hz', []);
  SynthAddSetting(Instrument, 'closed', 260.0, 80.0, 1500.0, 'filter cutoff it closes to in Hz', []);
  SynthAddSetting(Instrument, 'snap', 0.05, 0.01, 0.5, 'seconds the filter takes to close', []);
  SynthAddSetting(Instrument, 'detune', 7.0, 0.0, 30.0, 'cents between the two saws', []);
  SynthAddSetting(Instrument, 'ring', 0.05, 0.0, 2.0, csRingWords, []);
  Instrument := AddVoice('sub', 'a deep sine-like sub bass with a little second harmonic', 0.5, 1, 'basses');
  Instrument.NoteSound := @SubBassNote;
  SynthAddSetting(Instrument, 'decay', 0.3, 0.05, 2.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 600.0, 200.0, 1500.0, csToneWords, []);
  SynthAddSetting(Instrument, 'second', 0.18, 0.0, 1.0, 'level of the second harmonic', []);
  SynthAddSetting(Instrument, 'third', 0.0, 0.0, 1.0, 'level of the third harmonic', []);
  SynthAddSetting(Instrument, 'ring', 0.1, 0.0, 2.0, csRingWords, []);
  Instrument := AddVoice('pluck', 'a soft plucked synth note: a sine with a little second and third harmonic', 0.35, 4, 'plucks and keys');
  Instrument.NoteSound := @PluckNote;
  SynthAddSetting(Instrument, 'decay', 0.22, 0.05, 1.5, csDecayWords, []);
  SynthAddSetting(Instrument, 'bright', 0.5, 0.0, 1.0, 'level of the upper harmonics', []);
  SynthAddSetting(Instrument, 'tone', 3000.0, 800.0, 6000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 0.8, 0.0, 4.0, csRingWords, []);
  Instrument := AddVoice('fm_pluck', 'a bright electronic FM pluck that settles into a sine', 0.2, 4, 'plucks and keys');
  Instrument.NoteSound := @FmPluckNote;
  SynthAddSetting(Instrument, 'decay', 0.16, 0.05, 1.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'index', 1.6, 0.0, 5.0, 'brightness of the blip', []);
  SynthAddSetting(Instrument, 'tone', 2600.0, 800.0, 6000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 0.4, 0.0, 3.0, csRingWords, []);
  Instrument := AddVoice('square_pluck', 'a retro square-ish pluck: odd harmonics, the upper ones dying first', 0.09, 5, 'plucks and keys');
  Instrument.NoteSound := @SquarePluckNote;
  SynthAddSetting(Instrument, 'decay', 0.09, 0.03, 1.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 2200.0, 800.0, 6000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 0.2, 0.0, 2.0, csRingWords, []);
  Instrument := AddVoice('pizzicato', 'a plucked string (pizzicato): a woody body of five harmonics', 0.3, 4, 'plucks and keys');
  Instrument.NoteSound := @PizzicatoNote;
  SynthAddSetting(Instrument, 'decay', 0.25, 0.05, 1.5, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 2400.0, 800.0, 6000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 0.5, 0.0, 3.0, csRingWords, []);
  Instrument := AddVoice('music_box', 'a music-box tine with a slow shimmer and a faint high ping', 0.18, 5, 'plucks and keys');
  Instrument.NoteSound := @MusicBoxNote;
  SynthAddSetting(Instrument, 'decay', 0.6, 0.1, 3.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 4000.0, 1000.0, 8000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 1.5, 0.0, 6.0, csRingWords, []);
  Instrument := AddVoice('woodblock', 'a small woodblock tock (60 ms) at the note''s pitch', 0.15, 5, 'plucks and keys');
  Instrument.NoteSound := @WoodblockNote;
  SynthAddSetting(Instrument, 'tone', 3000.0, 800.0, 6000.0, csToneWords, []);
  Instrument := AddVoice('bell', 'a soft glockenspiel-like bell', 0.22, 5, 'plucks and keys');
  Instrument.NoteSound := @BellNote;
  SynthAddSetting(Instrument, 'decay', 0.5, 0.1, 3.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 3000.0, 1000.0, 6000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 1.6, 0.0, 6.0, csRingWords, []);
  Instrument := AddVoice('piano', 'a soft piano-like note with slightly stretched harmonics', 0.26, 4, 'plucks and keys');
  Instrument.NoteSound := @PianoNote;
  SynthAddSetting(Instrument, 'decay', 0.7, 0.1, 3.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 2400.0, 800.0, 6000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 2.2, 0.0, 6.0, csRingWords, []);
  Instrument := AddVoice('soft_lead', 'a soft, mellow lead for melodies: a saw-like tone with a gentle vibrato; it sustains ' +
    'while held', 0.15, 5, 'leads');
  Instrument.NoteSound := @SoftLeadNote;
  Instrument.SlurCheck := @SlursAlways;
  SynthAddSetting(Instrument, 'attack', 0.03, 0.003, 1.0, 'seconds to fade in', []);
  SynthAddSetting(Instrument, 'vibrato', 12.0, 0.0, 50.0, 'vibrato depth in cents', []);
  SynthAddSetting(Instrument, 'vibrato_speed', 5.0, 2.0, 10.0, 'vibrato speed in Hz (4.5 slow and wide, 5-6 usual, 7 nervous)', []);
  SynthAddSetting(Instrument, 'vibrato_delay', 0.0, 0.0, 3.0, 'seconds a note sounds before its vibrato begins ' +
    '(0: from the start; 0.5-1: only long notes get any)', []);
  SynthAddSetting(Instrument, 'tone', 2400.0, 600.0, 6000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 0.25, 0.02, 3.0, 'seconds of the release after its held steps', []);
  SynthAddSetting(Instrument, 'glide', 0.05, 0.01, 1.0, csGlideWords, []);
  AddOrchestra;

  Instrument := AddPad('pad', 'a warm, wide synthesizer-string pad (PADsynth), with an optional airy layer and sub', 0.3, 3);
  Instrument.Harmonics := SynthPowerHarmonics(8, 1.6);
  AddPadSettings(Instrument, 2600.0, 0.25, 18.0, 1.6);
  Instrument := AddPad('supersaw', 'supersaw-like chords: a cloud of detuned saws, wide (sweep it with lowpass, gate it, duck it)', 0.2, 3);
  Instrument.Harmonics := SynthPowerHarmonics(24, 1.0);
  AddPadSettings(Instrument, 2400.0, 0.0, 28.0, 1.6);
  Instrument := AddPad('saw_pad', 'a softer saw pad: warm, slightly hollow synthwave strings', 0.24, 3);
  Instrument.Harmonics := SynthPowerHarmonics(16, 1.35);
  AddPadSettings(Instrument, 1700.0, 0.0, 24.0, 0.5);
  Instrument := AddPad('glass', 'a glassy shimmer: chords as near-sines spread wide, high and quiet', 0.06, 5);
  SetLength(Instrument.Harmonics, 3);
  Instrument.Harmonics[0] := 1.0;
  Instrument.Harmonics[1] := 0.25;
  Instrument.Harmonics[2] := 0.08;
  AddPadSettings(Instrument, 4200.0, 0.0, 45.0, 0.8);
end;

procedure FreeCatalogue;
var
  InstrumentPos: integer;
begin
  for InstrumentPos := 0 to High(Instruments) do Instruments[InstrumentPos].Free;
  Instruments := nil;
end;

initialization
  AddCatalogue;

finalization
  FreeCatalogue;
end.
