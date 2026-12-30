(*
neuralsynthmidi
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

// A Synth score as a standard MIDI file (type 1): the notes and hits of
// SynthScoreNotes with their timing, pitch and loudness, each track on a
// General MIDI program (a drum: a note of the drum kit on channel 10).
// Left out: the pad's sub bass, pan, effects, hairpins, fades and glides.
// Coded by Claude (AI).
unit neuralsynthmidi;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}

interface

uses
  Classes, SysUtils, Math, neuralsynthinstruments, neuralsynthscore, neuralsynthevents;

const
  csSynthMidiTicksPerQuarter = 480;

// The bytes of a type 1 MIDI file of one pass of Score: the tempo track, then a track per score track.
function SynthScoreMidi(const Score: TSynthScore): string;
// The General MIDI program (0-127) of a pitched instrument, or a drum's note of the drum kit.
// IsListed False: the tables lack its name, so a piano or a side stick stands in.
function SynthMidiNumber(Instrument: TSynthInstrument; out IsListed: boolean): integer;

implementation

uses
  neuralsynthdsp, neuralsynthadditive;

const
  // Channels count from 0 here: 9 is MIDI channel 10, the drums; 15 is channel 16.
  csDrumChannel = 9;
  csLastChannel = 15;
  csPitchedChannels = 15;
  // The velocity of an unmarked note at volume 0.
  csNormalVelocity = 72;
  csPiano = 0;
  csSideStick = 37;
  csMetaTrackName = $03;
  csMetaEndOfTrack = $2F;
  csMetaTempo = $51;
  csMetaTimeSignature = $58;

type
  TMidiTableEntry = record
    Name: string;
    Number: integer;
  end;

const
  // General MIDI programs counted from 0; eight in a row are a family.
  csPrograms: array[0..26] of TMidiTableEntry = (
    (Name: 'synth_bass'; Number: 38),     // Synth Bass 1
    (Name: 'analog_bass'; Number: 38),    // Synth Bass 1
    (Name: 'sub'; Number: 39),            // Synth Bass 2
    (Name: 'pluck'; Number: 108),         // Kalimba
    (Name: 'fm_pluck'; Number: 5),        // Electric Piano 2
    (Name: 'square_pluck'; Number: 80),   // Lead 1 (square)
    (Name: 'pizzicato'; Number: 45),      // Pizzicato Strings
    (Name: 'music_box'; Number: 10),      // Music Box
    (Name: 'woodblock'; Number: 115),     // Woodblock
    (Name: 'bell'; Number: 9),            // Glockenspiel
    (Name: 'piano'; Number: csPiano),     // Acoustic Grand Piano
    (Name: 'soft_lead'; Number: 81),      // Lead 2 (sawtooth)
    (Name: 'trumpet'; Number: 56),        // Trumpet
    (Name: 'horn'; Number: 60),           // French Horn
    (Name: 'low_brass'; Number: 57),      // Trombone
    (Name: 'organ'; Number: 16),          // Drawbar Organ
    (Name: 'violins'; Number: 40),        // Violin
    (Name: 'violas'; Number: 41),         // Viola
    (Name: 'cellos'; Number: 42),         // Cello
    (Name: 'double_basses'; Number: 43),  // Contrabass
    (Name: 'timpani'; Number: 47),        // Timpani
    (Name: 'toms'; Number: 117),          // Melodic Tom
    (Name: 'choir'; Number: 52),          // Choir Aahs
    (Name: 'pad'; Number: 89),            // Pad 2 (warm)
    (Name: 'supersaw'; Number: 90),       // Pad 3 (polysynth)
    (Name: 'saw_pad'; Number: 50),        // Synth Strings 1
    (Name: 'glass'; Number: 92)           // Pad 5 (bowed)
  );
  // Notes of the General MIDI drum kit; riser, pulsar and static have only a nearest one.
  csKitNotes: array[0..16] of TMidiTableEntry = (
    (Name: 'kick'; Number: 36),           // Bass Drum 1
    (Name: 'clap'; Number: 39),           // Hand Clap
    (Name: 'hat'; Number: 42),            // Closed Hi-Hat
    (Name: 'open_hat'; Number: 46),       // Open Hi-Hat
    (Name: 'gated_snare'; Number: 40),    // Electric Snare
    (Name: 'snap'; Number: csSideStick),  // Side Stick
    (Name: 'tick'; Number: 75),           // Claves
    (Name: 'boom'; Number: 35),           // Acoustic Bass Drum
    (Name: 'riser'; Number: 57),          // Crash Cymbal 2
    (Name: 'pulsar'; Number: 76),         // Hi Wood Block
    (Name: 'static'; Number: 70),         // Maracas
    (Name: 'taiko'; Number: 41),          // Low Floor Tom
    (Name: 'bass_drum'; Number: 35),      // Acoustic Bass Drum
    (Name: 'frame_drum'; Number: 64),     // Low Conga
    (Name: 'snare_drum'; Number: 38),     // Acoustic Snare
    (Name: 'cymbal'; Number: 49),         // Crash Cymbal 1
    (Name: 'tam_tam'; Number: 52)         // Chinese Cymbal
  );

type
  { A note of the file, in ticks. MidiProgram: -1 for a drum hit; Velocity 0: not written. }
  // Coded by Claude (AI).
  TMidiNote = record
    TrackPos, Channel, Pitch, Velocity, MidiProgram: integer;
    Start, Finish: Int64;
  end;
  TMidiNotes = array of TMidiNote;

  { The channel of a track's pitched notes (-1: it has none), whether the track sets the
    channel's programs, and the lowest and highest program of its notes. }
  // Coded by Claude (AI).
  TMidiTrackChannel = record
    Channel: integer;
    OwnsChannel: boolean;
    LowProgram, HighProgram: integer;
  end;
  TMidiTrackChannels = array of TMidiTrackChannel;
  TInt64Array = array of Int64;

function FindNumber(const Table: array of TMidiTableEntry; const Name: string; out Number: integer): boolean;
var
  EntryPos: integer;
begin
  Number := 0;
  for EntryPos := 0 to High(Table) do
    if Table[EntryPos].Name = Name then
    begin
      Number := Table[EntryPos].Number;
      Exit(True);
    end;
  Result := False;
end;

function SynthMidiNumber(Instrument: TSynthInstrument; out IsListed: boolean): integer;
begin
  if Instrument.Kind = sikDrum then
  begin
    IsListed := FindNumber(csKitNotes, Instrument.Name, Result);
    if not IsListed then Result := csSideStick;
  end
  else
  begin
    IsListed := FindNumber(csPrograms, Instrument.Name, Result);
    if not IsListed then Result := csPiano;
  end;
end;

// Value as ByteCount bytes, the highest first.
function BigEndianBytes(Value: Int64; ByteCount: integer): string;
var
  BytePos: integer;
begin
  Result := '';
  SetLength(Result, ByteCount);
  for BytePos := ByteCount downto 1 do
  begin
    Result[BytePos] := Chr(Value and $FF);
    Value := Value shr 8;
  end;
end;

// Value in MIDI's variable length: 7 bits a byte, the high bit set on all but the last.
function VariableLength(Value: Int64): string;
begin
  Result := Chr(Value and $7F);
  while Value > $7F do
  begin
    Value := Value shr 7;
    Result := Chr((Value and $7F) or $80) + Result;
  end;
end;

// A meta event at the tick of the event before it.
function MetaEvent(Kind: integer; const Data: string): string;
begin
  Result := #0#$FF + Chr(Kind) + VariableLength(Length(Data)) + Data;
end;

// A track chunk of Events, named Name ('' none), that ends DeltaTicks after its last event.
function TrackChunk(const Name, Events: string; DeltaTicks: Int64): string;
var
  NameBytes: string;
begin
  // A plain copy of the bytes: joining strings of two code pages would convert them.
  SetString(NameBytes, PChar(Name), Length(Name));
  Result := '';
  if NameBytes <> '' then Result := MetaEvent(csMetaTrackName, NameBytes);
  Result := Result + Events + VariableLength(DeltaTicks) + #$FF + Chr(csMetaEndOfTrack) + #0;
  Result := 'MTrk' + BigEndianBytes(Length(Result), 4) + Result;
end;

// The tempo (microseconds per quarter note) and the time signature.
function TempoEvents(const Score: TSynthScore): string;
var
  UnitPower, ClocksPerClick: integer;
begin
  UnitPower := 0;
  while (1 shl UnitPower) < Score.TimeUnit do Inc(UnitPower);
  // The metronome clicks each beat, in 6/8, 9/8 and 12/8 each dotted quarter (24 clocks a quarter).
  if (Score.TimeUnit = 8) and (Score.TimeBeats mod 3 = 0) then ClocksPerClick := 36
  else ClocksPerClick := 96 div Score.TimeUnit;
  Result := MetaEvent(csMetaTempo, BigEndianBytes(Round(Score.Beat * 1e6 / csSynthScoreRate), 3)) +
    MetaEvent(csMetaTimeSignature, Chr(Score.TimeBeats) + Chr(UnitPower) + Chr(ClocksPerClick) + #8);
end;

// The volume (dB) of Part in a section of SectionBars bars; of a moving one the loudest point it reaches.
function LoudestVolume(const Part: TSynthTrackPart; SectionBars: integer): Double;
var
  PointPos: integer;
  Bars, Volumes: TSynthSignal;
begin
  if Length(Part.VolumeCurve.Points) = 0 then Exit(Part.VolumeDb);
  SetLength(Bars, Length(Part.VolumeCurve.Points));
  SetLength(Volumes, Length(Part.VolumeCurve.Points));
  for PointPos := 0 to High(Bars) do
  begin
    Bars[PointPos] := Part.VolumeCurve.Points[PointPos].Bar;
    if Part.VolumeCurve.Ramp then Bars[PointPos] := PointPos * SectionBars;
    Volumes[PointPos] := Part.VolumeCurve.Points[PointPos].Value;
  end;
  Result := SynthInterp(SectionBars, Bars, Volumes);
  for PointPos := 0 to High(Bars) do
    if Bars[PointPos] < SectionBars then Result := Max(Result, Volumes[PointPos]);
end;

function VelocityOf(Db: Double): integer;
begin
  Result := EnsureRange(Round(csNormalVelocity * Power(10, EnsureRange(Db, -200, 200) / 40)), 1, 127);
end;

// The notes and hits of every track, track by track; without a channel yet.
function ScoreMidiNotes(const Score: TSynthScore): TMidiNotes;
var
  ScoreNotes: TSynthScoreNotes;
  Event: TSynthNoteEvent;
  Note: TMidiNote;
  TrackPos, EventPos, PitchPos, SectionPos, NoteCount, Number: integer;
  ScoreTicks: Int64;
  Volumes: array of Double;
  IsListed: boolean;

  function TickOf(Sample: Int64): Int64;
  begin
    Result := Round(Sample * csSynthMidiTicksPerQuarter / Score.Beat);
  end;

  procedure AddNote(Pitch: integer);
  begin
    if (Pitch < 0) or (Pitch > 127) then Exit;
    if NoteCount = Length(Result) then SetLength(Result, 2 * NoteCount + 64);
    Note.Pitch := Pitch;
    Result[NoteCount] := Note;
    Inc(NoteCount);
  end;

begin
  Result := nil;
  NoteCount := 0;
  Note := Default(TMidiNote);
  ScoreNotes := SynthScoreNotes(Score);
  ScoreTicks := TickOf(SynthScoreSamples(Score));
  SetLength(Volumes, Length(Score.Sections));
  for TrackPos := 0 to High(ScoreNotes) do
  begin
    Note.TrackPos := TrackPos;
    for SectionPos := 0 to High(Score.Sections) do
    begin
      Volumes[SectionPos] := 0;
      Number := SynthPartPos(Score.Tracks[TrackPos], SectionPos);
      if Number >= 0 then
        Volumes[SectionPos] := LoudestVolume(Score.Tracks[TrackPos].Parts[Number], Score.Sections[SectionPos].Bars);
    end;
    SectionPos := 0;
    for EventPos := 0 to High(ScoreNotes[TrackPos].Notes) do
    begin
      Event := ScoreNotes[TrackPos].Notes[EventPos];
      if Event.Gain <= 0 then Continue;
      // A slurred note keeps the volume of the section its slur began in.
      if not Event.Slur then
        while (SectionPos < High(Score.Sections)) and
          (Event.Start >= Score.Sections[SectionPos + 1].FirstBar * Score.Bar) do Inc(SectionPos);
      Note.Velocity := VelocityOf(Event.Dynamic + 20 * Log10(Event.Gain) + Volumes[SectionPos]);
      Note.Start := Min(TickOf(Event.Start), ScoreTicks - 1);
      Note.Finish := Max(Min(TickOf(Event.Start + Event.Length), ScoreTicks), Note.Start + 1);
      Number := SynthMidiNumber(Event.Instrument, IsListed);
      if Event.Instrument.Kind = sikDrum then
      begin
        Note.MidiProgram := -1;
        AddNote(Number);
      end
      else
      begin
        Note.MidiProgram := Number;
        for PitchPos := 0 to High(Event.Pitches) do AddNote(Event.Pitches[PitchPos]);
      end;
    end;
  end;
  SetLength(Result, NoteCount);
end;

// The channel a track past the 15th pitched one plays on: that of an owner that keeps to
// the same program, else to the same General MIDI family, else channel 16.
function SharedChannel(const Channels: TMidiTrackChannels; TrackPos: integer): integer;
var
  OwnerPos, ProgramsPerGroup: integer;
begin
  for ProgramsPerGroup in [1, 8] do
    for OwnerPos := 0 to TrackPos - 1 do
      if Channels[OwnerPos].OwnsChannel and
        (Min(Channels[OwnerPos].LowProgram, Channels[TrackPos].LowProgram) div ProgramsPerGroup =
        Max(Channels[OwnerPos].HighProgram, Channels[TrackPos].HighProgram) div ProgramsPerGroup) then
        Exit(Channels[OwnerPos].Channel);
  Result := csLastChannel;
end;

// Gives every note its channel; returns the channel of each of the TrackCount tracks.
function AssignChannels(var Notes: TMidiNotes; TrackCount: integer): TMidiTrackChannels;
var
  TrackPos, NotePos, OwnerCount: integer;
begin
  Result := nil;
  SetLength(Result, TrackCount);
  for TrackPos := 0 to TrackCount - 1 do
  begin
    Result[TrackPos].Channel := -1;
    Result[TrackPos].OwnsChannel := False;
    Result[TrackPos].LowProgram := MaxInt;
    Result[TrackPos].HighProgram := -1;
  end;
  for NotePos := 0 to High(Notes) do
    if Notes[NotePos].MidiProgram >= 0 then
      with Result[Notes[NotePos].TrackPos] do
      begin
        LowProgram := Min(LowProgram, Notes[NotePos].MidiProgram);
        HighProgram := Max(HighProgram, Notes[NotePos].MidiProgram);
      end;
  OwnerCount := 0;
  for TrackPos := 0 to TrackCount - 1 do
  begin
    if Result[TrackPos].HighProgram < 0 then Continue;
    Result[TrackPos].OwnsChannel := OwnerCount < csPitchedChannels;
    if Result[TrackPos].OwnsChannel then
    begin
      Result[TrackPos].Channel := OwnerCount;
      if OwnerCount >= csDrumChannel then Inc(Result[TrackPos].Channel);
      Inc(OwnerCount);
    end
    else
      Result[TrackPos].Channel := SharedChannel(Result, TrackPos);
  end;
  for NotePos := 0 to High(Notes) do
    if Notes[NotePos].MidiProgram < 0 then Notes[NotePos].Channel := csDrumChannel
    else Notes[NotePos].Channel := Result[Notes[NotePos].TrackPos].Channel;
end;

procedure SortKeys(var Keys: TInt64Array; First, Last: integer);
var
  LowPos, HighPos: integer;
  Pivot, Held: Int64;
begin
  if First >= Last then Exit;
  LowPos := First;
  HighPos := Last;
  Pivot := Keys[(First + Last) div 2];
  repeat
    while Keys[LowPos] < Pivot do Inc(LowPos);
    while Keys[HighPos] > Pivot do Dec(HighPos);
    if LowPos <= HighPos then
    begin
      Held := Keys[LowPos];
      Keys[LowPos] := Keys[HighPos];
      Keys[HighPos] := Held;
      Inc(LowPos);
      Dec(HighPos);
    end;
  until LowPos > HighPos;
  SortKeys(Keys, First, HighPos);
  SortKeys(Keys, LowPos, Last);
end;

{ A note-off stops every note of its pitch on its channel, whichever track wrote it. So a
  note ends where the next of its pitch and channel starts, and those that start together end together. }
procedure SeparateSamePitches(var Notes: TMidiNotes);
var
  Keys: TInt64Array;
  First, Next, KeyPos, NotePos, PreviousPos: integer;
  GroupKey, Finish, NextStart: Int64;
begin
  Keys := nil;
  SetLength(Keys, Length(Notes));
  // Bits: channel and pitch from 52, start tick from 28 (a score has under 2^24), note position from 0.
  for NotePos := 0 to High(Notes) do
    Keys[NotePos] := (Int64(Notes[NotePos].Channel * 128 + Notes[NotePos].Pitch) shl 52) or
      (Notes[NotePos].Start shl 28) or NotePos;
  SortKeys(Keys, 0, High(Keys));
  First := 0;
  while First < Length(Keys) do
  begin
    GroupKey := Keys[First] shr 28;
    Finish := 0;
    Next := First;
    while (Next < Length(Keys)) and (Keys[Next] shr 28 = GroupKey) do
    begin
      NotePos := Keys[Next] and $FFFFFFF;
      Finish := Max(Finish, Notes[NotePos].Finish);
      if Next > First then
      begin
        PreviousPos := Keys[Next - 1] and $FFFFFFF;
        // The same note twice in one track (a chord's repeated pitch): one is written, the louder.
        if Notes[PreviousPos].TrackPos = Notes[NotePos].TrackPos then
        begin
          Notes[NotePos].Velocity := Max(Notes[NotePos].Velocity, Notes[PreviousPos].Velocity);
          Notes[PreviousPos].Velocity := 0;
        end;
      end;
      Inc(Next);
    end;
    if (Next < Length(Keys)) and (Keys[Next] shr 52 = Keys[First] shr 52) then
    begin
      NextStart := Notes[Keys[Next] and $FFFFFFF].Start;
      // A player reads the events of one tick track by track, so an earlier track's note-on
      // would come before this note-off: end a tick sooner.
      if Notes[Keys[Next] and $FFFFFFF].TrackPos < Notes[Keys[Next - 1] and $FFFFFFF].TrackPos then
        NextStart := Max(NextStart - 1, Notes[Keys[First] and $FFFFFFF].Start + 1);
      Finish := Min(Finish, NextStart);
    end;
    for KeyPos := First to Next - 1 do Notes[Keys[KeyPos] and $FFFFFFF].Finish := Finish;
    First := Next;
  end;
end;

// The chunk of the track whose notes are Notes[First..Last] (Last < First: silent), ScoreTicks long.
function NotesTrackChunk(const Name: string; const Notes: TMidiNotes; First, Last: integer;
  OwnsChannel: boolean; ScoreTicks: Int64): string;
var
  Keys: TInt64Array;
  NotePos, KeyPos, KeyCount, MidiProgram, EventsLength: integer;
  Tick, EventTick: Int64;
  Events: string;
  IsNoteOn: boolean;

  // Appends the event Bytes at EventTick. Events doubles as it fills: one string
  // joined per event would copy the whole track each time.
  procedure AddEvent(const Bytes: string);
  var
    Timed: string;
  begin
    Timed := VariableLength(EventTick - Tick) + Bytes;
    if EventsLength + Length(Timed) > Length(Events) then SetLength(Events, 2 * Length(Events) + 64);
    Move(Timed[1], Events[EventsLength + 1], Length(Timed));
    Inc(EventsLength, Length(Timed));
    Tick := EventTick;
  end;

  procedure ChangeProgram(const Note: TMidiNote);
  begin
    if not OwnsChannel or (Note.MidiProgram < 0) or (Note.MidiProgram = MidiProgram) then Exit;
    MidiProgram := Note.MidiProgram;
    AddEvent(Chr($C0 or Note.Channel) + Chr(MidiProgram));
  end;

begin
  Events := '';
  EventsLength := 0;
  Tick := 0;
  EventTick := 0;
  MidiProgram := -1;
  // The first program goes at tick 0: a track sharing the channel may play before this one.
  for NotePos := First to Last do
    if MidiProgram < 0 then ChangeProgram(Notes[NotePos]);
  Keys := nil;
  SetLength(Keys, 2 * Max(Last - First + 1, 0));
  KeyCount := 0;
  // Bits: tick from 32, 1 for a note-on (after the note-offs of its tick) at 31, note position from 0.
  for NotePos := First to Last do
    if Notes[NotePos].Velocity > 0 then
    begin
      Keys[KeyCount] := (Notes[NotePos].Finish shl 32) or NotePos;
      Keys[KeyCount + 1] := (Notes[NotePos].Start shl 32) or (Int64(1) shl 31) or NotePos;
      Inc(KeyCount, 2);
    end;
  SortKeys(Keys, 0, KeyCount - 1);
  for KeyPos := 0 to KeyCount - 1 do
  begin
    NotePos := Keys[KeyPos] and $7FFFFFFF;
    EventTick := Keys[KeyPos] shr 32;
    IsNoteOn := (Keys[KeyPos] shr 31) and 1 = 1;
    if IsNoteOn then
    begin
      ChangeProgram(Notes[NotePos]);
      AddEvent(Chr($90 or Notes[NotePos].Channel) + Chr(Notes[NotePos].Pitch) + Chr(Notes[NotePos].Velocity));
    end
    else
      AddEvent(Chr($80 or Notes[NotePos].Channel) + Chr(Notes[NotePos].Pitch) + #64);
  end;
  SetLength(Events, EventsLength);
  Result := TrackChunk(Name, Events, ScoreTicks - Tick);
end;

function SynthScoreMidi(const Score: TSynthScore): string;
var
  Notes: TMidiNotes;
  Channels: TMidiTrackChannels;
  TrackPos, First, Next: integer;
  ScoreTicks: Int64;
begin
  Notes := ScoreMidiNotes(Score);
  Channels := AssignChannels(Notes, Length(Score.Tracks));
  SeparateSamePitches(Notes);
  ScoreTicks := Round(SynthScoreSamples(Score) * csSynthMidiTicksPerQuarter / Score.Beat);
  Result := 'MThd' + BigEndianBytes(6, 4) + BigEndianBytes(1, 2) + BigEndianBytes(Length(Score.Tracks) + 1, 2) +
    BigEndianBytes(csSynthMidiTicksPerQuarter, 2) + TrackChunk(Score.Title, TempoEvents(Score), ScoreTicks);
  First := 0;
  for TrackPos := 0 to High(Score.Tracks) do
  begin
    Next := First;
    while (Next < Length(Notes)) and (Notes[Next].TrackPos = TrackPos) do Inc(Next);
    Result := Result + NotesTrackChunk(Score.Tracks[TrackPos].Name, Notes, First, Next - 1,
      Channels[TrackPos].OwnsChannel, ScoreTicks);
    First := Next;
  end;
end;

end.
