(*
neuralsynthevents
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

// The notes and hits of a Synth score, read the way the renderer plays them:
// each track's step events per section (holds, slurs and a hold that goes on
// round the loop's end), the pitches of each step (chords voice-led from the
// previous one, degrees, voicing notes, notes), the notes left out outside
// 20 Hz-12 kHz, and the list of every track's notes with their dynamics.
// Times are samples at 48 kHz from the piece's start (one pass).
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthevents;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}
{$Q-}{$R-}
// Float literals as Double: beside integers only (1.0 / HarmonicPos) FPC computes in Single.
{$MINFPCONSTPREC 64}

interface

uses
  Classes, SysUtils, Math, neuralsynththeory, neuralsynthpatterns, neuralsynthinstruments, neuralsynthscore;

const
  // The notes played: others are left out.
  csSynthLowestHz = 20.0;
  csSynthHighestHz = 12000.0;

type
  TSynthStepLevel = record
    Offset: Int64;
    Level, LevelEnd: Double;
  end;

  TSynthSlurredStep = record
    Offset: Int64;
    Step: TSynthStep;
  end;

  { A note or hit of one track: from Start for Length samples (its held steps);
    StepIndex: its step in the bar; UnitLength: the length of its last step;
    Levels: per step it lasts, the step's offset from Start and its dynamic at
    start and end (dB); Slurred: the further notes of its slur with their offsets. }
  // Coded by Claude (AI).
  TSynthStepEvent = record
    Start, Length: Int64;
    Step: TSynthStep;
    Gain: Double;
    StepIndex: integer;
    UnitLength: Int64;
    Levels: array of TSynthStepLevel;
    Slurred: array of TSynthSlurredStep;
  end;
  TSynthStepEvents = array of TSynthStepEvent;

  { The events of a steps track: all sections' in one array, and per section it
    plays the part and the range of its events. }
  // Coded by Claude (AI).
  TSynthTrackStepEvents = record
    Events: TSynthStepEvents;
    SectionIndexes, PartPositions, FirstEvents, EventCounts: array of integer;
  end;

  { The pitches of a track's notes: chords voice-led from the previous one; the
    voicing of the chord a voicing note (v1-v9) picks from, once per chord. }
  // Coded by Claude (AI).
  TSynthVoicer = record
    Previous: TSynthIntegerArray;
    VoicedSection, VoicedChord: integer;
    Voiced: TSynthIntegerArray;
  end;

  { Notes left out (outside csSynthLowestHz-csSynthHighestHz), per track and section. }
  // Coded by Claude (AI).
  TSynthSkippedNotes = record
    TrackNames: TStringArray;
    SectionIndexes: array of integer;
    Notes: array of TSynthIntegerArray;
  end;

  { One drum hit or note of a track: Pitches empty for a drum; Dynamic and
    DynamicEnd: the dynamic mark in dB at its start (with fp / sfz) and end;
    Gain: the step's own level; Stroke: the stroke setting by name ('' none). }
  // Coded by Claude (AI).
  TSynthNoteEvent = record
    Instrument: TSynthInstrument;
    Start, Length: Int64;
    Pitches: TSynthIntegerArray;
    Dynamic, DynamicEnd, Gain: Double;
    Stroke: string;
    Slur: boolean;
  end;
  TSynthNoteEvents = array of TSynthNoteEvent;

  { A chord a play: chords track holds: from Start for Length samples (the same chord
    twice in a row is one); Notes: the audible ones (empty: all left out). }
  // Coded by Claude (AI).
  TSynthHeldChord = record
    Start, Length: Int64;
    Notes: TSynthIntegerArray;
    SubNote: integer;
  end;
  // Coded by Claude (AI).
  TSynthHeldChords = array of TSynthHeldChord;

  // Coded by Claude (AI).
  TSynthSectionFacts = record
    Name: string;
    StartSeconds, EndSeconds: Double;
  end;

  { The score's grid and form (events.py score_facts): Seconds and Bars of one pass. }
  // Coded by Claude (AI).
  TSynthScoreFacts = record
    Tempo: Double;
    TimeBeats, TimeUnit: integer;
    BeatSeconds, BarSeconds, Seconds: Double;
    Bars, TrackCount: integer;
    Loop: boolean;
    Sections: array of TSynthSectionFacts;
  end;

  TSynthTrackNotes = record
    TrackName: string;
    Notes: TSynthNoteEvents;
  end;
  TSynthScoreNotes = array of TSynthTrackNotes;

// The position in Section.Chords of the chord sounding at sample T.
function SynthChordAt(const Section: TSynthSection; T: Int64): integer;
// The pad's sub: the chord's written bass note, else its bass in octave 2.
function SynthSubNote(const Slot: TSynthChordSlot): integer;
// Each section's part and step events of a steps track; a note held ('-') into
// the next section it plays (round the loop's end too) goes on sounding.
function SynthTrackStepEvents(const Score: TSynthScore; const Track: TSynthTrack): TSynthTrackStepEvents;
// The events of Steps (accented by Accent) over section SectionIndex, repeated from its start.
function SynthSectionStepEvents(const Score: TSynthScore; SectionIndex: integer; const Steps: TSynthPattern;
  const Accent: TSynthIntegerArray): TSynthStepEvents;
// The position in Section.Chords of the chord at sample T; -1 when the section has no chords.
function SynthChordPosAt(const Section: TSynthSection; T: Int64): integer;
// Settings with the setting changes of a step's marks.
function SynthSettingsWithChanges(Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  const Changes: TSynthSettingChanges): TSynthSettingValues;
procedure SynthVoicerInit(out Voicer: TSynthVoicer);
// The chord of slot ChordPos of section SectionIndex as the part holds it (voice-led).
function SynthVoicerChord(var Voicer: TSynthVoicer; const Score: TSynthScore; SectionIndex, ChordPos: integer;
  const Part: TSynthTrackPart): TSynthIntegerArray;
// The pitches of Step on that chord (ChordPos -1: the section has no chords; only notes).
function SynthVoicerPitches(var Voicer: TSynthVoicer; const Score: TSynthScore; SectionIndex, ChordPos: integer;
  const Step: TSynthStep; const Part: TSynthTrackPart): TSynthIntegerArray;
// The pitches inside the playable range; the others are recorded in Skipped.
function SynthAudible(var Skipped: TSynthSkippedNotes; const TrackName: string; SectionIndex: integer;
  const Pitches: TSynthIntegerArray): TSynthIntegerArray;
// The chords the play: chords Track holds in section SectionIndex (it must play there).
function SynthHeldChords(var Voicer: TSynthVoicer; var Skipped: TSynthSkippedNotes; const Score: TSynthScore;
  const Track: TSynthTrack; SectionIndex: integer): TSynthHeldChords;
function SynthScoreFacts(const Score: TSynthScore): TSynthScoreFacts;
// Every track's hits and notes by start, in the score's track order.
function SynthScoreNotes(const Score: TSynthScore): TSynthScoreNotes;

implementation

function SynthChordAt(const Section: TSynthSection; T: Int64): integer;
var
  ChordPos: integer;
begin
  Result := 0;
  for ChordPos := 0 to High(Section.Chords) do
    if Section.Chords[ChordPos].Start <= T then Result := ChordPos else Break;
end;

function SynthSubNote(const Slot: TSynthChordSlot): integer;
begin
  if Slot.BassNote >= 0 then Result := Slot.BassNote else Result := 36 + Slot.Chord.Bass;
end;

procedure AddLevel(var Event: TSynthStepEvent; Offset: Int64; Level, LevelEnd: Double);
var
  LevelPos: integer;
begin
  LevelPos := System.Length(Event.Levels);
  SetLength(Event.Levels, LevelPos + 1);
  Event.Levels[LevelPos].Offset := Offset;
  Event.Levels[LevelPos].Level := Level;
  Event.Levels[LevelPos].LevelEnd := LevelEnd;
end;

// Appends the section's events from Part's steps; leading holds extend Carry (-1:
// none). Returns the event sounding at the section's end (-1 after a rest).
function AddSectionEvents(const Score: TSynthScore; const Section: TSynthSection; const Steps: TSynthPattern;
  const Accent: TSynthIntegerArray; var Events: TSynthStepEvents; Carry: integer): integer;
var
  BarPos, StepPos, StepCount, SlurredPos, EventPos: integer;
  BarSteps: TSynthBar;
  First, T0, T1: Int64;
  Step: TSynthStep;
  Gain: Double;
begin
  Result := Carry;
  for BarPos := 0 to Section.Bars - 1 do
  begin
    BarSteps := Steps[BarPos mod System.Length(Steps)];
    StepCount := System.Length(BarSteps);
    First := (Section.FirstBar + BarPos) * Score.Bar;
    for StepPos := 0 to StepCount - 1 do
    begin
      Step := BarSteps[StepPos];
      T0 := First + Round((StepPos * Score.Bar) / StepCount);
      T1 := First + Round(((StepPos + 1) * Score.Bar) / StepCount);
      if (Step.Kind = sskHold) or (Step.Slur and (Result >= 0)) then
      begin
        if Result >= 0 then
        begin
          if Step.Slur then
          begin
            SlurredPos := System.Length(Events[Result].Slurred);
            SetLength(Events[Result].Slurred, SlurredPos + 1);
            Events[Result].Slurred[SlurredPos].Offset := Events[Result].Length;
            Events[Result].Slurred[SlurredPos].Step := Step;
          end;
          AddLevel(Events[Result], Events[Result].Length, Step.Level, Step.LevelEnd);
          Events[Result].Length := Events[Result].Length + (T1 - T0);
          Events[Result].UnitLength := T1 - T0;
        end;
        Continue;
      end;
      if Step.Kind = sskRest then
      begin
        Result := -1;
        Continue;
      end;
      if (System.Length(Accent) > 0) and SynthAccented(Accent, StepCount, StepPos) and not Step.Marked then
        Gain := csSynthAccentGain
      else
        Gain := Step.Gain;
      EventPos := System.Length(Events);
      SetLength(Events, EventPos + 1);
      Events[EventPos] := Default(TSynthStepEvent);
      Events[EventPos].Start := T0;
      Events[EventPos].Length := T1 - T0;
      Events[EventPos].Step := Step;
      Events[EventPos].Gain := Gain;
      Events[EventPos].StepIndex := StepPos;
      Events[EventPos].UnitLength := T1 - T0;
      AddLevel(Events[EventPos], 0, Step.Level, Step.LevelEnd);
      Result := EventPos;
    end;
  end;
end;

function SynthTrackStepEvents(const Score: TSynthScore; const Track: TSynthTrack): TSynthTrackStepEvents;
var
  SectionPos, PartPos, Carry, Count, KeptLength: integer;
begin
  Result := Default(TSynthTrackStepEvents);
  Carry := -1;
  Count := 0;
  for SectionPos := 0 to High(Score.Sections) do
  begin
    PartPos := SynthPartPos(Track, SectionPos);
    if PartPos < 0 then
    begin
      Carry := -1;
      Continue;
    end;
    SetLength(Result.SectionIndexes, Count + 1);
    SetLength(Result.PartPositions, Count + 1);
    SetLength(Result.FirstEvents, Count + 1);
    SetLength(Result.EventCounts, Count + 1);
    Result.SectionIndexes[Count] := SectionPos;
    Result.PartPositions[Count] := PartPos;
    Result.FirstEvents[Count] := Length(Result.Events);
    Carry := AddSectionEvents(Score, Score.Sections[SectionPos], Track.Parts[PartPos].Steps, Track.Parts[PartPos].Accent,
      Result.Events, Carry);
    Result.EventCounts[Count] := Length(Result.Events) - Result.FirstEvents[Count];
    Inc(Count);
  end;
  // Round the loop's end: only the first section's leading holds matter, they extend Carry.
  if Score.Loop and (Carry >= 0) and (Count > 0) and (Result.SectionIndexes[0] = 0) then
  begin
    KeptLength := Length(Result.Events);
    AddSectionEvents(Score, Score.Sections[0], Track.Parts[Result.PartPositions[0]].Steps,
      Track.Parts[Result.PartPositions[0]].Accent, Result.Events, Carry);
    SetLength(Result.Events, KeptLength);
  end;
end;

function SynthSectionStepEvents(const Score: TSynthScore; SectionIndex: integer; const Steps: TSynthPattern;
  const Accent: TSynthIntegerArray): TSynthStepEvents;
begin
  Result := nil;
  AddSectionEvents(Score, Score.Sections[SectionIndex], Steps, Accent, Result, -1);
end;

procedure SynthVoicerInit(out Voicer: TSynthVoicer);
begin
  Voicer := Default(TSynthVoicer);
  Voicer.VoicedSection := -1;
  Voicer.VoicedChord := -1;
end;

function PartOctave(const Part: TSynthTrackPart): integer;
begin
  if Part.Octave = csSynthNoOctave then Result := 3 else Result := Part.Octave;
end;

function SynthVoicerChord(var Voicer: TSynthVoicer; const Score: TSynthScore; SectionIndex, ChordPos: integer;
  const Part: TSynthTrackPart): TSynthIntegerArray;
var
  Notes: TSynthIntegerArray;
  NotePos: integer;
begin
  if Score.Sections[SectionIndex].Chords[ChordPos].Notes <> nil then
    Notes := Copy(Score.Sections[SectionIndex].Chords[ChordPos].Notes)
  else
    Notes := SynthLedVoicing(Score.Sections[SectionIndex].Chords[ChordPos].Chord, PartOctave(Part), Voicer.Previous);
  Voicer.Previous := Notes;
  Result := nil;
  SetLength(Result, System.Length(Notes));
  for NotePos := 0 to High(Notes) do Result[NotePos] := Notes[NotePos] + Part.Transpose;
end;

// The chord as '*' plays it, voiced once per chord (v1-v9 pick from it).
function VoicerVoicing(var Voicer: TSynthVoicer; const Score: TSynthScore; SectionIndex, ChordPos: integer;
  const Part: TSynthTrackPart): TSynthIntegerArray;
begin
  if (Voicer.VoicedSection <> SectionIndex) or (Voicer.VoicedChord <> ChordPos) then
  begin
    Voicer.Voiced := SynthVoicerChord(Voicer, Score, SectionIndex, ChordPos, Part);
    SynthSortIntegers(Voicer.Voiced);
    Voicer.VoicedSection := SectionIndex;
    Voicer.VoicedChord := ChordPos;
  end;
  Result := Voicer.Voiced;
end;

function OnePitch(Pitch: integer): TSynthIntegerArray;
begin
  Result := nil;
  SetLength(Result, 1);
  Result[0] := Pitch;
end;

// The pitches of one note of a step (kind, value, octaves) on the chord.
function NotePitches(var Voicer: TSynthVoicer; const Score: TSynthScore; SectionIndex, ChordPos: integer;
  Kind: TSynthStepKind; Value, Octaves: integer; const Part: TSynthTrackPart): TSynthIntegerArray;
var
  Slot: TSynthChordSlot;
  Voicing: TSynthIntegerArray;
  VoicePos, Note: integer;
begin
  Result := nil;
  if Kind = sskNote then Exit(OnePitch(Value + Part.Transpose));
  if ChordPos < 0 then Exit;
  Slot := Score.Sections[SectionIndex].Chords[ChordPos];
  case Kind of
    sskChord: Result := SynthVoicerChord(Voicer, Score, SectionIndex, ChordPos, Part);
    sskVoice:
      begin
        Voicing := VoicerVoicing(Voicer, Score, SectionIndex, ChordPos, Part);
        VoicePos := Value - 1;
        Result := OnePitch(Voicing[VoicePos mod System.Length(Voicing)] +
          12 * (VoicePos div System.Length(Voicing) + Octaves));
      end;
    sskHit:
      begin
        if Slot.BassNote >= 0 then Note := Slot.BassNote else Note := 12 * (PartOctave(Part) + 1) + Slot.Chord.Bass;
        Result := OnePitch(Note + 12 * Octaves + Part.Transpose);
      end;
    sskDegree:
      Result := OnePitch(12 * (PartOctave(Part) + 1) + Slot.Chord.Root + SynthDegreeInterval(Slot.Chord, Slot.Key, Value) +
        12 * Octaves + Part.Transpose);
  end;
end;

function SynthVoicerPitches(var Voicer: TSynthVoicer; const Score: TSynthScore; SectionIndex, ChordPos: integer;
  const Step: TSynthStep; const Part: TSynthTrackPart): TSynthIntegerArray;
var
  StackPos, PitchPos, Count: integer;
  Pitches: TSynthIntegerArray;
begin
  if Step.Kind <> sskStack then
    Exit(NotePitches(Voicer, Score, SectionIndex, ChordPos, Step.Kind, Step.Value, Step.Octaves, Part));
  Result := nil;
  Count := 0;
  for StackPos := 0 to High(Step.Stack) do
  begin
    Pitches := NotePitches(Voicer, Score, SectionIndex, ChordPos, Step.Stack[StackPos].Kind, Step.Stack[StackPos].Value,
      Step.Stack[StackPos].Octaves, Part);
    SetLength(Result, Count + System.Length(Pitches));
    for PitchPos := 0 to High(Pitches) do Result[Count + PitchPos] := Pitches[PitchPos];
    Inc(Count, System.Length(Pitches));
  end;
end;

function SynthAudible(var Skipped: TSynthSkippedNotes; const TrackName: string; SectionIndex: integer;
  const Pitches: TSynthIntegerArray): TSynthIntegerArray;
var
  PitchPos, Count, EntryPos: integer;
  Hz: Double;
begin
  Result := nil;
  Count := 0;
  EntryPos := -1;
  for PitchPos := 0 to High(Pitches) do
  begin
    Hz := SynthNoteHz(Pitches[PitchPos]);
    if (Hz >= csSynthLowestHz) and (Hz <= csSynthHighestHz) then
    begin
      SetLength(Result, Count + 1);
      Result[Count] := Pitches[PitchPos];
      Inc(Count);
      Continue;
    end;
    if EntryPos < 0 then
    begin
      EntryPos := 0;
      while (EntryPos < System.Length(Skipped.TrackNames)) and
        ((Skipped.TrackNames[EntryPos] <> TrackName) or (Skipped.SectionIndexes[EntryPos] <> SectionIndex)) do Inc(EntryPos);
      if EntryPos = System.Length(Skipped.TrackNames) then
      begin
        SetLength(Skipped.TrackNames, EntryPos + 1);
        SetLength(Skipped.SectionIndexes, EntryPos + 1);
        SetLength(Skipped.Notes, EntryPos + 1);
        Skipped.TrackNames[EntryPos] := TrackName;
        Skipped.SectionIndexes[EntryPos] := SectionIndex;
      end;
    end;
    SetLength(Skipped.Notes[EntryPos], System.Length(Skipped.Notes[EntryPos]) + 1);
    Skipped.Notes[EntryPos][High(Skipped.Notes[EntryPos])] := Pitches[PitchPos];
  end;
end;

// The dynamic (dB) at the start and end of the event's step that starts Offset samples after it.
procedure LevelAt(const Event: TSynthStepEvent; Offset: Int64; out Level, LevelEnd: Double);
var
  LevelPos: integer;
begin
  for LevelPos := 0 to High(Event.Levels) do
    if Event.Levels[LevelPos].Offset = Offset then
    begin
      Level := Event.Levels[LevelPos].Level;
      LevelEnd := Event.Levels[LevelPos].LevelEnd;
      Exit;
    end;
  Level := Event.Levels[High(Event.Levels)].Level;
  LevelEnd := Event.Levels[High(Event.Levels)].LevelEnd;
end;

// The dynamic at the end of the event's last step starting before Upto samples.
function EndLevel(const Event: TSynthStepEvent; Upto: Int64): Double;
var
  LevelPos: integer;
begin
  Result := Event.Levels[0].LevelEnd;
  for LevelPos := 0 to High(Event.Levels) do
    if Event.Levels[LevelPos].Offset < Upto then Result := Event.Levels[LevelPos].LevelEnd;
end;

// The stroke setting in force by its name ('' without one).
function StrokeOf(Instrument: TSynthInstrument; const Settings: TSynthSettingValues): string;
var
  SettingPos, ChoicePos: integer;
begin
  Result := '';
  SettingPos := Instrument.SettingIndex('stroke');
  if (SettingPos < 0) or (System.Length(Instrument.Settings[SettingPos].Choices) = 0) then Exit;
  ChoicePos := Round(Settings[SettingPos]);
  if (ChoicePos >= 0) and (ChoicePos <= High(Instrument.Settings[SettingPos].Choices)) then
    Result := Instrument.Settings[SettingPos].Choices[ChoicePos];
end;

function SynthSettingsWithChanges(Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  const Changes: TSynthSettingChanges): TSynthSettingValues;
var
  ChangePos, SettingPos: integer;
begin
  Result := Copy(Settings);
  for ChangePos := 0 to High(Changes) do
  begin
    SettingPos := Instrument.SettingIndex(Changes[ChangePos].Name);
    if SettingPos >= 0 then Result[SettingPos] := Changes[ChangePos].Value;
  end;
end;

procedure AddNote(var Notes: TSynthNoteEvents; Instrument: TSynthInstrument; Start, Length: Int64;
  const Pitches: TSynthIntegerArray; Dynamic, DynamicEnd, Gain: Double; const Stroke: string; Slur: boolean);
var
  NotePos: integer;
begin
  NotePos := System.Length(Notes);
  SetLength(Notes, NotePos + 1);
  Notes[NotePos].Instrument := Instrument;
  Notes[NotePos].Start := Start;
  Notes[NotePos].Length := Length;
  Notes[NotePos].Pitches := Pitches;
  Notes[NotePos].Dynamic := Dynamic;
  Notes[NotePos].DynamicEnd := DynamicEnd;
  Notes[NotePos].Gain := Gain;
  Notes[NotePos].Stroke := Stroke;
  Notes[NotePos].Slur := Slur;
end;

function SynthChordPosAt(const Section: TSynthSection; T: Int64): integer;
begin
  if System.Length(Section.Chords) = 0 then Result := -1 else Result := SynthChordAt(Section, T);
end;

// The events of a steps track, in the order the renderer plays them.
function TrackStepNotes(const Score: TSynthScore; const Track: TSynthTrack): TSynthNoteEvents;
var
  StepEvents: TSynthTrackStepEvents;
  Voicer: TSynthVoicer;
  Skipped: TSynthSkippedNotes;
  RangePos, EventPos, SectionIndex, SlurredPos, SlurredCount: integer;
  Part: TSynthTrackPart;
  Instrument: TSynthInstrument;
  Event: TSynthStepEvent;
  Settings, Played: TSynthSettingValues;
  FirstLevel, Unused, Level: Double;
  Pitches, SlurPitches: TSynthIntegerArray;
  Ends: array of Int64;
  Stroke: string;
begin
  Result := nil;
  SynthVoicerInit(Voicer);
  Skipped := Default(TSynthSkippedNotes);
  StepEvents := SynthTrackStepEvents(Score, Track);
  for RangePos := 0 to High(StepEvents.SectionIndexes) do
  begin
    SectionIndex := StepEvents.SectionIndexes[RangePos];
    Part := Track.Parts[StepEvents.PartPositions[RangePos]];
    Instrument := SynthPartInstrument(Track, Part);
    for EventPos := StepEvents.FirstEvents[RangePos] to StepEvents.FirstEvents[RangePos] + StepEvents.EventCounts[RangePos] - 1 do
    begin
      Event := StepEvents.Events[EventPos];
      Settings := SynthSettingsWithChanges(Instrument, Part.Settings, Event.Step.Changes);
      LevelAt(Event, 0, FirstLevel, Unused);
      FirstLevel := FirstLevel + Event.Step.Burst;
      Stroke := StrokeOf(Instrument, Settings);
      if Instrument.Kind = sikDrum then
      begin
        AddNote(Result, Instrument, Event.Start, Event.Length, nil, FirstLevel, EndLevel(Event, Event.Length), Event.Gain, Stroke, False);
        Continue;
      end;
      Pitches := SynthAudible(Skipped, Track.Name, SectionIndex, SynthVoicerPitches(Voicer, Score, SectionIndex,
        SynthChordPosAt(Score.Sections[SectionIndex], Event.Start), Event.Step, Part));
      if Length(Pitches) = 0 then Continue;
      if Instrument.Kind = sikPad then SlurredCount := 0 else SlurredCount := Length(Event.Slurred);
      SetLength(Ends, SlurredCount + 1);
      for SlurredPos := 0 to SlurredCount - 1 do Ends[SlurredPos] := Event.Slurred[SlurredPos].Offset;
      Ends[SlurredCount] := Event.Length;
      AddNote(Result, Instrument, Event.Start, Ends[0], Pitches, FirstLevel, EndLevel(Event, Ends[0]), Event.Gain, Stroke, False);
      for SlurredPos := 0 to SlurredCount - 1 do
      begin
        LevelAt(Event, Event.Slurred[SlurredPos].Offset, Level, Unused);
        Played := SynthSettingsWithChanges(Instrument, Settings, Event.Slurred[SlurredPos].Step.Changes);
        SlurPitches := SynthVoicerPitches(Voicer, Score, SectionIndex,
          SynthChordPosAt(Score.Sections[SectionIndex], Event.Start + Event.Slurred[SlurredPos].Offset), Event.Slurred[SlurredPos].Step, Part);
        if Length(SlurPitches) > 1 then SetLength(SlurPitches, 1);
        AddNote(Result, Instrument, Event.Start + Event.Slurred[SlurredPos].Offset,
          Ends[SlurredPos + 1] - Event.Slurred[SlurredPos].Offset, SlurPitches, Level, EndLevel(Event, Ends[SlurredPos + 1]),
          Event.Gain, StrokeOf(Instrument, Played), True);
      end;
    end;
  end;
end;

function SynthHeldChords(var Voicer: TSynthVoicer; var Skipped: TSynthSkippedNotes; const Score: TSynthScore;
  const Track: TSynthTrack; SectionIndex: integer): TSynthHeldChords;
var
  PartPos, ChordPos, HeldCount, NotePos: integer;
  Notes: TSynthIntegerArray;
  Same: boolean;
  Slot: TSynthChordSlot;
begin
  Result := nil;
  PartPos := SynthPartPos(Track, SectionIndex);
  HeldCount := 0;
  for ChordPos := 0 to High(Score.Sections[SectionIndex].Chords) do
  begin
    Slot := Score.Sections[SectionIndex].Chords[ChordPos];
    Notes := SynthAudible(Skipped, Track.Name, SectionIndex,
      SynthVoicerChord(Voicer, Score, SectionIndex, ChordPos, Track.Parts[PartPos]));
    Same := (HeldCount > 0) and (Length(Result[HeldCount - 1].Notes) = Length(Notes)) and
      (Result[HeldCount - 1].SubNote = SynthSubNote(Slot));
    if Same then
      for NotePos := 0 to High(Notes) do
        if Result[HeldCount - 1].Notes[NotePos] <> Notes[NotePos] then Same := False;
    if Same then
      Result[HeldCount - 1].Length := Result[HeldCount - 1].Length + Slot.Length
    else
    begin
      SetLength(Result, HeldCount + 1);
      Result[HeldCount].Start := Slot.Start;
      Result[HeldCount].Length := Slot.Length;
      Result[HeldCount].Notes := Notes;
      Result[HeldCount].SubNote := SynthSubNote(Slot);
      Inc(HeldCount);
    end;
  end;
end;

// The chords of a play: chords track, each held for its length; the same chord
// twice in a row is one.
function TrackChordNotes(const Score: TSynthScore; const Track: TSynthTrack): TSynthNoteEvents;
var
  Voicer: TSynthVoicer;
  Skipped: TSynthSkippedNotes;
  SectionPos, PartPos, HeldPos: integer;
  Held: TSynthHeldChords;
  Instrument: TSynthInstrument;
begin
  Result := nil;
  SynthVoicerInit(Voicer);
  Skipped := Default(TSynthSkippedNotes);
  for SectionPos := 0 to High(Score.Sections) do
  begin
    PartPos := SynthPartPos(Track, SectionPos);
    if PartPos < 0 then
    begin
      Voicer.Previous := nil;
      Continue;
    end;
    Held := SynthHeldChords(Voicer, Skipped, Score, Track, SectionPos);
    Instrument := SynthPartInstrument(Track, Track.Parts[PartPos]);
    for HeldPos := 0 to High(Held) do
      if Length(Held[HeldPos].Notes) > 0 then
        AddNote(Result, Instrument, Held[HeldPos].Start, Held[HeldPos].Length, Held[HeldPos].Notes, 0, 0, 1, '', False);
  end;
end;

// Stable sort by start (as Python's sorted on the start time).
procedure SortByStart(var Notes: TSynthNoteEvents);
var
  OuterPos, InnerPos: integer;
  Held: TSynthNoteEvent;
begin
  for OuterPos := 1 to High(Notes) do
  begin
    if Notes[OuterPos - 1].Start <= Notes[OuterPos].Start then Continue;
    Held := Notes[OuterPos];
    InnerPos := OuterPos - 1;
    while (InnerPos >= 0) and (Notes[InnerPos].Start > Held.Start) do
    begin
      Notes[InnerPos + 1] := Notes[InnerPos];
      Dec(InnerPos);
    end;
    Notes[InnerPos + 1] := Held;
  end;
end;

function SynthScoreFacts(const Score: TSynthScore): TSynthScoreFacts;
var
  SectionPos: integer;
begin
  Result := Default(TSynthScoreFacts);
  Result.Tempo := Score.Tempo;
  Result.TimeBeats := Score.TimeBeats;
  Result.TimeUnit := Score.TimeUnit;
  Result.BeatSeconds := Score.Beat / csSynthScoreRate;
  Result.BarSeconds := Score.Bar / csSynthScoreRate;
  Result.Bars := SynthScoreBars(Score);
  Result.Seconds := SynthScoreSamples(Score) / csSynthScoreRate;
  Result.Loop := Score.Loop;
  Result.TrackCount := Length(Score.Tracks);
  SetLength(Result.Sections, Length(Score.Sections));
  for SectionPos := 0 to High(Score.Sections) do
  begin
    Result.Sections[SectionPos].Name := Score.Sections[SectionPos].Name;
    Result.Sections[SectionPos].StartSeconds := Score.Sections[SectionPos].FirstBar * Score.Bar / csSynthScoreRate;
    Result.Sections[SectionPos].EndSeconds :=
      (Score.Sections[SectionPos].FirstBar + Score.Sections[SectionPos].Bars) * Score.Bar / csSynthScoreRate;
  end;
end;

function SynthScoreNotes(const Score: TSynthScore): TSynthScoreNotes;
var
  TrackPos: integer;
begin
  Result := nil;
  SetLength(Result, Length(Score.Tracks));
  for TrackPos := 0 to High(Score.Tracks) do
  begin
    Result[TrackPos].TrackName := Score.Tracks[TrackPos].Name;
    if Score.Tracks[TrackPos].PlayChords then
      Result[TrackPos].Notes := TrackChordNotes(Score, Score.Tracks[TrackPos])
    else
      Result[TrackPos].Notes := TrackStepNotes(Score, Score.Tracks[TrackPos]);
    SortByStart(Result[TrackPos].Notes);
  end;
end;

end.
