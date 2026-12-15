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
// range, words, named choices), in catalogue order. The score reader checks a
// score against it; the sound of each instrument joins the same entries (task
// S4: a field of TSynthInstrument set in AddCatalogue). The 17 orchestral
// instruments are listed by name only; a score that names one is refused.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthinstruments;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}
{$Q-}{$R-}
// Float literals as Double: beside integers only (1.0 / HarmonicPos) FPC computes in Single.
{$MINFPCONSTPREC 64}

interface

uses
  Classes, SysUtils, Math;

const
  csSynthNoOctave = -1;
  // Not in the table yet (task S4b adds them with their sound).
  csSynthOrchestralNames: array[0..16] of string = (
    'trumpet', 'horn', 'low_brass', 'organ', 'violins', 'violas', 'cellos', 'double_basses',
    'timpani', 'toms', 'taiko', 'bass_drum', 'frame_drum', 'snare_drum', 'cymbal', 'tam_tam', 'choir');

type
  TSynthInstrumentKind = (sikDrum, sikNote, sikPad);
  // A value per setting of one instrument, in the instrument's setting order.
  TSynthSettingValues = array of Double;
  // A setting written in its own notation (the organ's drawbars): Text as
  // written; returns '' and Number, or the refusal sentence.
  TSynthSettingReader = function(const Text: string; out Number: Double): string;
  // '' when the instrument can slur with these settings, else the reason.
  TSynthSlurCheck = function(const Settings: TSynthSettingValues): string;
  // The settings an instrument plays a note with Db louder than an unmarked one.
  TSynthDynamicResponse = procedure(var Settings: TSynthSettingValues; Db: Double);

  { A setting: its default, range and what it changes. Choices: names for the
    whole numbers from 0; ReadValue: a reader for its own notation (nil: a number). }
  // Coded by Claude (AI).
  TSynthSetting = record
    Name: string;
    Default, Low, High: Double;
    Words: string;
    Choices: TStringArray;
    ReadValue: TSynthSettingReader;
  end;

  { An instrument of the table. Level: amplitude of a normal hit at volume 0;
    Octave: where its notes sit by default (csSynthNoOctave for a drum);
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
    Harmonics: array of Double;
    Settings: array of TSynthSetting;
    SlurCheck: TSynthSlurCheck;
    Respond: TSynthDynamicResponse;
    // -1 when it has no setting Name.
    function SettingIndex(const SettingName: string): integer;
    function SettingNames: TStringArray;
    function DefaultSettings: TSynthSettingValues;
  end;

const
  csSynthKindNames: array[TSynthInstrumentKind] of string = ('drum', 'note', 'pad');

// The instruments in catalogue order (owned by this unit).
function SynthInstrumentCount: integer;
function SynthInstrumentAt(InstrumentPos: integer): TSynthInstrument;
// nil when the table has no instrument Name.
function SynthFindInstrument(const Name: string): TSynthInstrument;
function SynthInstrumentNames: TStringArray;
// The names of the pads (the instruments that can hold chords).
function SynthPadNames: TStringArray;
// The names of the instruments that can slur.
function SynthSlurringNames: TStringArray;
function SynthIsOrchestral(const Name: string): boolean;
// Adds an instrument at the end of the table; it owns its settings.
function SynthAddInstrument(const Name: string; Kind: TSynthInstrumentKind; const Group: string;
  Level: Double; Octave: integer; const Words: string): TSynthInstrument;
procedure SynthAddSetting(Instrument: TSynthInstrument; const Name: string; DefaultValue, LowValue, HighValue: Double;
  const Words: string; const Choices: array of string);

implementation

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

function SynthIsOrchestral(const Name: string): boolean;
var
  NamePos: integer;
begin
  Result := False;
  for NamePos := 0 to High(csSynthOrchestralNames) do
    if csSynthOrchestralNames[NamePos] = Name then Exit(True);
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

function SlursAlways(const Settings: TSynthSettingValues): string;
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
    '(play: chords cross-fades instead, see fade)', []);
  SynthAddSetting(Instrument, 'release', 0.4, 0.02, 3.0, 'seconds to fade out after a note played in steps', []);
  SynthAddSetting(Instrument, 'detune', Detune, 2.0, 80.0, 'spread of each harmonic in cents: more is wider, more chorused', []);
  SynthAddSetting(Instrument, 'fade', Fade, 0.05, 4.0, 'play: chords: seconds of the cross-fade from one chord to the next', []);
end;

// Harmonic h (1 to Count) at 1 / h^Power, as the original's pad waves.
procedure SetPowerHarmonics(Instrument: TSynthInstrument; Count: integer; Power: Double);
var
  HarmonicPos: integer;
begin
  SetLength(Instrument.Harmonics, Count);
  for HarmonicPos := 1 to Count do
    if Power = 1 then
      Instrument.Harmonics[HarmonicPos - 1] := 1.0 / HarmonicPos
    else
      Instrument.Harmonics[HarmonicPos - 1] := 1.0 / Math.Power(HarmonicPos, Power);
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

// The 27 non-orchestral instruments of the original's INSTRUMENTS, in its order.
procedure AddCatalogue;
var
  Instrument: TSynthInstrument;
begin
  Instrument := AddDrum('kick', 'a soft electronic kick: a sine gliding from `high` to `low` Hz, a faint click', 0.75, 'drums');
  SynthAddSetting(Instrument, 'high', 92.0, 60.0, 160.0, 'start pitch in Hz', []);
  SynthAddSetting(Instrument, 'low', 47.0, 35.0, 70.0, 'end pitch in Hz', []);
  SynthAddSetting(Instrument, 'decay', 0.16, 0.05, 0.6, csDecayWords, []);
  SynthAddSetting(Instrument, 'click', 0.06, 0.0, 0.3, 'level of the click', []);
  Instrument := AddDrum('clap', 'a soft clap: noise around `tone` Hz with a short low body', 0.13, 'drums');
  SynthAddSetting(Instrument, 'tone', 1300.0, 600.0, 3000.0, 'centre of the noise in Hz', []);
  Instrument := AddDrum('hat', 'a soft closed hi-hat: a short noise burst, 4.5-9 kHz', 0.06, 'drums');
  SynthAddSetting(Instrument, 'decay', 0.022, 0.008, 0.08, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 6500.0, 4500.0, 9000.0, 'centre in Hz', []);
  Instrument := AddDrum('open_hat', 'an open hi-hat: a longer noise burst, 4.5-9 kHz', 0.07, 'drums');
  SynthAddSetting(Instrument, 'decay', 0.05, 0.02, 0.2, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 7000.0, 4500.0, 9000.0, 'centre in Hz', []);
  Instrument := AddDrum('gated_snare', 'an 80s gated-reverb snare: a crack, a falling body tone and a wide noise room ' +
    'cut off after `gate` s (stereo)', 0.12, 'drums');
  SynthAddSetting(Instrument, 'gate', 0.24, 0.08, 0.6, 'seconds the room is held before it is cut', []);
  SynthAddSetting(Instrument, 'body', 190.0, 120.0, 320.0, 'pitch of the body in Hz', []);
  Instrument := AddDrum('snap', 'a soft snare-like snap: a short noise burst around `tone` Hz', 0.08, 'drums');
  SynthAddSetting(Instrument, 'tone', 1800.0, 800.0, 4000.0, 'centre of the noise in Hz', []);
  SynthAddSetting(Instrument, 'decay', 0.012, 0.004, 0.05, csDecayWords, []);
  Instrument := AddDrum('tick', 'a clock tick: a 4 ms click with a little ring at `tone` Hz', 0.04, 'drums');
  SynthAddSetting(Instrument, 'tone', 3600.0, 1500.0, 6000.0, 'pitch of the ring in Hz', []);
  Instrument := AddDrum('boom', 'a deep low boom (2.4 s) to mark a lift', 0.5, 'drums');
  SynthAddSetting(Instrument, 'low', 38.0, 30.0, 60.0, 'pitch in Hz', []);
  SynthAddSetting(Instrument, 'decay', 0.8, 0.2, 2.0, csDecayWords, []);
  Instrument := AddDrum('riser', 'a noise riser: noise sweeping from `low` to `high` Hz and swelling until its held steps end',
    0.07, 'noises');
  SynthAddSetting(Instrument, 'low', 300.0, 100.0, 2000.0, 'start in Hz', []);
  SynthAddSetting(Instrument, 'high', 2500.0, 800.0, 6000.0, 'end in Hz', []);
  Instrument := AddDrum('pulsar', 'a pulsar tick: a radio pulsar''s pulse as sound, a short chirp falling from `high` to ' +
    '`low` Hz with a burst of static', 0.15, 'noises');
  SynthAddSetting(Instrument, 'high', 1400.0, 300.0, 3000.0, 'start of the chirp in Hz', []);
  SynthAddSetting(Instrument, 'low', 160.0, 60.0, 600.0, 'end of the chirp in Hz', []);
  SynthAddSetting(Instrument, 'sweep', 0.035, 0.01, 0.15, 'seconds of the chirp', []);
  SynthAddSetting(Instrument, 'noise', 0.6, 0.0, 1.5, 'level of the static burst', []);
  SynthAddSetting(Instrument, 'tone', 1800.0, 800.0, 5000.0, csToneWords, []);
  Instrument := AddDrum('static', 'soft stereo radio static for its held steps (hold it: "x | - | - | -"), its level ' +
    'wandering slowly', 0.008, 'noises');
  SynthAddSetting(Instrument, 'low', 1800.0, 200.0, 4000.0, 'lowest frequency in Hz', []);
  SynthAddSetting(Instrument, 'high', 4200.0, 1000.0, 9000.0, 'highest frequency in Hz', []);
  SynthAddSetting(Instrument, 'wander', 1.5, 0.2, 6.0, 'seconds over which the level wanders', []);
  SynthAddSetting(Instrument, 'fade', 0.3, 0.02, 3.0, 'seconds of fade in and out', []);

  Instrument := AddVoice('synth_bass', 'a warm saw-like synth bass whose upper harmonics die first', 0.45, 2, 'basses');
  SynthAddSetting(Instrument, 'decay', 0.1, 0.03, 1.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 600.0, 200.0, 2000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 0.05, 0.0, 2.0, csRingWords, []);
  Instrument := AddVoice('analog_bass', 'an analog-style bass: two detuned saws through a low-pass closing from `tone` to ' +
    '`closed` Hz', 0.32, 2, 'basses');
  SynthAddSetting(Instrument, 'decay', 0.12, 0.03, 1.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 1400.0, 300.0, 4000.0, 'filter cutoff at the attack in Hz', []);
  SynthAddSetting(Instrument, 'closed', 260.0, 80.0, 1500.0, 'filter cutoff it closes to in Hz', []);
  SynthAddSetting(Instrument, 'snap', 0.05, 0.01, 0.5, 'seconds the filter takes to close', []);
  SynthAddSetting(Instrument, 'detune', 7.0, 0.0, 30.0, 'cents between the two saws', []);
  SynthAddSetting(Instrument, 'ring', 0.05, 0.0, 2.0, csRingWords, []);
  Instrument := AddVoice('sub', 'a deep sine-like sub bass with a little second harmonic', 0.5, 1, 'basses');
  SynthAddSetting(Instrument, 'decay', 0.3, 0.05, 2.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 600.0, 200.0, 1500.0, csToneWords, []);
  SynthAddSetting(Instrument, 'second', 0.18, 0.0, 1.0, 'level of the second harmonic', []);
  SynthAddSetting(Instrument, 'third', 0.0, 0.0, 1.0, 'level of the third harmonic', []);
  SynthAddSetting(Instrument, 'ring', 0.1, 0.0, 2.0, csRingWords, []);
  Instrument := AddVoice('pluck', 'a soft plucked synth note: a sine with a little second and third harmonic', 0.35, 4, 'plucks and keys');
  SynthAddSetting(Instrument, 'decay', 0.22, 0.05, 1.5, csDecayWords, []);
  SynthAddSetting(Instrument, 'bright', 0.5, 0.0, 1.0, 'level of the upper harmonics', []);
  SynthAddSetting(Instrument, 'tone', 3000.0, 800.0, 6000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 0.8, 0.0, 4.0, csRingWords, []);
  Instrument := AddVoice('fm_pluck', 'a bright electronic FM pluck that settles into a sine', 0.2, 4, 'plucks and keys');
  SynthAddSetting(Instrument, 'decay', 0.16, 0.05, 1.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'index', 1.6, 0.0, 5.0, 'brightness of the blip', []);
  SynthAddSetting(Instrument, 'tone', 2600.0, 800.0, 6000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 0.4, 0.0, 3.0, csRingWords, []);
  Instrument := AddVoice('square_pluck', 'a retro square-ish pluck: odd harmonics, the upper ones dying first', 0.09, 5, 'plucks and keys');
  SynthAddSetting(Instrument, 'decay', 0.09, 0.03, 1.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 2200.0, 800.0, 6000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 0.2, 0.0, 2.0, csRingWords, []);
  Instrument := AddVoice('pizzicato', 'a plucked string (pizzicato): a woody body of five harmonics', 0.3, 4, 'plucks and keys');
  SynthAddSetting(Instrument, 'decay', 0.25, 0.05, 1.5, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 2400.0, 800.0, 6000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 0.5, 0.0, 3.0, csRingWords, []);
  Instrument := AddVoice('music_box', 'a music-box tine with a slow shimmer and a faint high ping', 0.18, 5, 'plucks and keys');
  SynthAddSetting(Instrument, 'decay', 0.6, 0.1, 3.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 4000.0, 1000.0, 8000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 1.5, 0.0, 6.0, csRingWords, []);
  Instrument := AddVoice('woodblock', 'a small woodblock tock (60 ms) at the note''s pitch', 0.15, 5, 'plucks and keys');
  SynthAddSetting(Instrument, 'tone', 3000.0, 800.0, 6000.0, csToneWords, []);
  Instrument := AddVoice('bell', 'a soft glockenspiel-like bell', 0.22, 5, 'plucks and keys');
  SynthAddSetting(Instrument, 'decay', 0.5, 0.1, 3.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 3000.0, 1000.0, 6000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 1.6, 0.0, 6.0, csRingWords, []);
  Instrument := AddVoice('piano', 'a soft piano-like note with slightly stretched harmonics', 0.26, 4, 'plucks and keys');
  SynthAddSetting(Instrument, 'decay', 0.7, 0.1, 3.0, csDecayWords, []);
  SynthAddSetting(Instrument, 'tone', 2400.0, 800.0, 6000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 2.2, 0.0, 6.0, csRingWords, []);
  Instrument := AddVoice('soft_lead', 'a soft, mellow lead for melodies: a saw-like tone with a gentle vibrato; it sustains ' +
    'while held', 0.15, 5, 'leads');
  Instrument.SlurCheck := @SlursAlways;
  SynthAddSetting(Instrument, 'attack', 0.03, 0.003, 1.0, 'seconds to fade in', []);
  SynthAddSetting(Instrument, 'vibrato', 12.0, 0.0, 50.0, 'vibrato depth in cents', []);
  SynthAddSetting(Instrument, 'vibrato_speed', 5.0, 2.0, 10.0, 'vibrato speed in Hz (4.5 slow and wide, 5-6 usual, 7 nervous)', []);
  SynthAddSetting(Instrument, 'vibrato_delay', 0.0, 0.0, 3.0, 'seconds a note sounds before its vibrato begins ' +
    '(0: from the start; 0.5-1: only long notes get any)', []);
  SynthAddSetting(Instrument, 'tone', 2400.0, 600.0, 6000.0, csToneWords, []);
  SynthAddSetting(Instrument, 'ring', 0.25, 0.02, 3.0, 'seconds of the release after its held steps', []);
  SynthAddSetting(Instrument, 'glide', 0.05, 0.01, 1.0, csGlideWords, []);

  Instrument := AddPad('pad', 'a warm, wide synthesizer-string pad (PADsynth), with an optional airy layer and sub', 0.3, 3);
  SetPowerHarmonics(Instrument, 8, 1.6);
  AddPadSettings(Instrument, 2600.0, 0.25, 18.0, 1.6);
  Instrument := AddPad('supersaw', 'supersaw-like chords: a cloud of detuned saws, wide (sweep it with lowpass, gate it, duck it)', 0.2, 3);
  SetPowerHarmonics(Instrument, 24, 1.0);
  AddPadSettings(Instrument, 2400.0, 0.0, 28.0, 1.6);
  Instrument := AddPad('saw_pad', 'a softer saw pad: warm, slightly hollow synthwave strings', 0.24, 3);
  SetPowerHarmonics(Instrument, 16, 1.35);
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
