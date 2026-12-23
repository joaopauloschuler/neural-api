unit TestNeuralSynthMidi;
(*
Tests for neuralsynthmidi: the bytes of a small score by hand; and, read back by
a small MIDI parser that refuses a malformed file, the timing, channels, programs,
velocities and note lengths of scores written for each rule.
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Math, fpcunit, testregistry,
  neuralsynthinstruments, neuralsynthscore, neuralsynthmidi;

type
  TTestNeuralSynthMidi = class(TTestCase)
  published
    procedure TestExactBytes;
    procedure TestTimeSignatureAndTempo;
    procedure TestTriplets;
    procedure TestDrums;
    procedure TestSeventeenPitchedTracks;
    procedure TestSharedChannelWithoutMatch;
    procedure TestLoopHold;
    procedure TestInstrumentChange;
    procedure TestVelocities;
    procedure TestChordsAndSlurs;
    procedure TestSamePitchOnOneChannel;
    procedure TestSilentTrack;
    procedure TestEveryInstrumentIsListed;
    // Every example score gives a file the parser accepts.
    procedure TestExampleScores;
  end;

implementation

type
  { An event of a parsed track. Status: with its channel; $FF: a meta event of kind Data1. }
  // Coded by Claude (AI).
  TParsedEvent = record
    Tick: Int64;
    Status, Data1, Data2: integer;
    Text: string;
  end;

  // Coded by Claude (AI).
  TParsedTrack = record
    Name: string;
    Events: array of TParsedEvent;
    EndTick: Int64;
  end;
  TParsedTracks = array of TParsedTrack;

// The tracks of a type 1 MIDI file; raises when it is malformed: chunk lengths, data
// bytes, a note-off without its note, a note started twice in a track or never ended.
function ParseMidi(const Bytes: string): TParsedTracks;
var
  BytePos: integer;

  function ReadNumber(ByteCount: integer): Int64;
  var
    Count: integer;
  begin
    Result := 0;
    for Count := 1 to ByteCount do
    begin
      if BytePos > Length(Bytes) then raise Exception.Create('The file ends too soon.');
      Result := Result * 256 + Ord(Bytes[BytePos]);
      Inc(BytePos);
    end;
  end;

  function ReadVariableLength: Int64;
  var
    Value: integer;
  begin
    Result := 0;
    repeat
      Value := ReadNumber(1);
      Result := Result * 128 + (Value and 127);
    until Value < 128;
  end;

  function ReadText(ByteCount: integer): string;
  begin
    Result := Copy(Bytes, BytePos, ByteCount);
    if Length(Result) <> ByteCount then raise Exception.Create('The file ends too soon.');
    Inc(BytePos, ByteCount);
  end;

  procedure Need(Condition: boolean; const Problem: string);
  begin
    if not Condition then raise Exception.Create(Problem + ' before byte ' + IntToStr(BytePos));
  end;

  procedure ReadTrack(out Track: TParsedTrack);
  var
    ChunkEnd: Int64;
    Event: TParsedEvent;
    Sounding: array[0..15, 0..127] of boolean;
    SoundingCount: integer;
    IsNoteOn: boolean;
  begin
    Track := Default(TParsedTrack);
    Event := Default(TParsedEvent);
    FillChar(Sounding, SizeOf(Sounding), 0);
    SoundingCount := 0;
    Need(ReadText(4) = 'MTrk', 'No MTrk');
    ChunkEnd := ReadNumber(4);
    ChunkEnd := ChunkEnd + BytePos;
    repeat
      Event.Tick := Event.Tick + ReadVariableLength;
      Event.Status := ReadNumber(1);
      Event.Data1 := ReadNumber(1);
      Event.Data2 := 0;
      Event.Text := '';
      Need(Event.Data1 < 128, 'A data byte over 127');
      if Event.Status = $FF then
      begin
        Event.Text := ReadText(ReadVariableLength);
        if Event.Data1 = 3 then Track.Name := Event.Text;
        if Event.Data1 = $2F then Break;
      end
      else
      begin
        Need((Event.Status shr 4) in [$8, $9, $C], 'An unexpected status');
        if (Event.Status shr 4) <> $C then
        begin
          Event.Data2 := ReadNumber(1);
          Need(Event.Data2 < 128, 'A data byte over 127');
          IsNoteOn := (Event.Status shr 4) = $9;
          Need(not IsNoteOn or (Event.Data2 > 0), 'A note-on without velocity');
          Need(Sounding[Event.Status and 15, Event.Data1] <> IsNoteOn, 'An unpaired note');
          Sounding[Event.Status and 15, Event.Data1] := IsNoteOn;
          if IsNoteOn then Inc(SoundingCount) else Dec(SoundingCount);
        end;
      end;
      SetLength(Track.Events, Length(Track.Events) + 1);
      Track.Events[High(Track.Events)] := Event;
    until False;
    Track.EndTick := Event.Tick;
    Need(BytePos = ChunkEnd, 'A wrong track length');
    Need(SoundingCount = 0, 'A note without its end');
  end;

var
  TrackPos: integer;
begin
  Result := nil;
  BytePos := 1;
  Need(ReadText(4) = 'MThd', 'No MThd');
  Need(ReadNumber(4) = 6, 'A wrong header length');
  Need(ReadNumber(2) = 1, 'Not type 1');
  SetLength(Result, ReadNumber(2));
  Need(ReadNumber(2) = 480, 'Not 480 ticks per quarter');
  for TrackPos := 0 to High(Result) do ReadTrack(Result[TrackPos]);
  Need(BytePos = Length(Bytes) + 1, 'Bytes after the last track');
end;

// The channel events of a track as text: 'tick+channel:pitch/velocity' (note-on),
// 'tick-channel:pitch' (note-off), 'tick=channel:program'. Channels count from 1.
function EventsText(const Track: TParsedTrack): string;
var
  EventPos: integer;
  Place: string;
begin
  Result := '';
  for EventPos := 0 to High(Track.Events) do
    with Track.Events[EventPos] do
    begin
      if Status = $FF then Continue;
      Place := IntToStr((Status and 15) + 1) + ':' + IntToStr(Data1);
      if Result <> '' then Result := Result + ' ';
      case Status shr 4 of
        $8: Result := Result + IntToStr(Tick) + '-' + Place;
        $9: Result := Result + IntToStr(Tick) + '+' + Place + '/' + IntToStr(Data2);
        $C: Result := Result + IntToStr(Tick) + '=' + Place;
      end;
    end;
end;

// The parsed file of a score at 120 quarter notes per minute in C major with these JSON members.
function TracksOf(const Members: string): TParsedTracks;
begin
  Result := ParseMidi(SynthScoreMidi(SynthReadScore(
    '{"version": 1, "key": "C major", "progression": "C", "tempo": 120, ' + Members + '}')));
end;

function HexOf(const Bytes: string): string;
var
  BytePos: integer;
begin
  Result := '';
  for BytePos := 1 to Length(Bytes) do Result := Result + IntToHex(Ord(Bytes[BytePos]), 2);
end;

procedure TTestNeuralSynthMidi.TestExactBytes;
var
  Score: TSynthScore;
begin
  // The title: h, e acute in UTF-8.
  Score := SynthReadScore('{"version": 1, "title": "h' + #$C3#$A9 + '", "key": "C major", "progression": "C", "tempo": 120, "bars": 1, ' +
    '"tracks": {"keys": {"instrument": "piano", "steps": "C4 - . E4"}}}');
  AssertEquals(
    '4D546864' + '00000006' + '0001' + '0002' + '01E0' +
    '4D54726B' + '0000001B' + '00FF030368C3A9' + '00FF510307A120' + '00FF580404021808' + '8F00FF2F00' +
    '4D54726B' + '00000022' + '00FF03046B657973' + '00C000' + '00903C48' + '8740803C40' + '8360904048' + '8360804040' +
    '00FF2F00', HexOf(SynthScoreMidi(Score)));
end;

procedure TTestNeuralSynthMidi.TestTimeSignatureAndTempo;
var
  Tracks: TParsedTracks;
  Score: TSynthScore;
begin
  Tracks := TracksOf('"time": "6/8", "bars": 2, "tracks": {"keys": {"instrument": "piano", "steps": "C4 . . D4 . ."}}');
  AssertEquals('6/8', '06032408', HexOf(Tracks[0].Events[1].Text));
  AssertEquals('6/8 notes', '0=1:0 0+1:60/72 240-1:60 720+1:62/72 960-1:62 1440+1:60/72 1680-1:60 2160+1:62/72 2400-1:62',
    EventsText(Tracks[1]));
  AssertEquals(2880, Tracks[0].EndTick);
  AssertEquals(2880, Tracks[1].EndTick);
  // The renderer's quarter note at 130.7 is 22032 samples: 459000 microseconds.
  Score := SynthReadScore('{"version": 1, "key": "C major", "progression": "C", "tempo": 130.7, "bars": 1, ' +
    '"tracks": {"kick": {"instrument": "kick", "steps": "x"}}}');
  AssertEquals(22032, Score.Beat);
  Tracks := ParseMidi(SynthScoreMidi(Score));
  AssertEquals('tempo', IntToHex(459000, 6), HexOf(Tracks[0].Events[0].Text));
end;

procedure TTestNeuralSynthMidi.TestTriplets;
begin
  AssertEquals('0=1:0 0+1:60/72 160-1:60 160+1:60/72 320-1:60 320+1:60/72 480-1:60 480+1:62/72 640-1:62',
    EventsText(TracksOf('"bars": 1, "tracks": {"keys": {"instrument": "piano", ' +
    '"steps": "C4 C4 C4 D4 . . . . . . . ."}}')[1]));
end;

procedure TTestNeuralSynthMidi.TestDrums;
var
  Tracks: TParsedTracks;
begin
  Tracks := TracksOf('"bars": 1, "tracks": {"kick": {"instrument": "kick", "steps": "x . X o"}, ' +
    '"keys": {"instrument": "piano", "steps": "C4"}}');
  AssertEquals('kick', Tracks[1].Name);
  // Hits x 1.5 and x 0.5: 72 times their square roots.
  AssertEquals('0+10:36/72 480-10:36 960+10:36/88 1440-10:36 1440+10:36/51 1920-10:36', EventsText(Tracks[1]));
  AssertEquals('a drum track takes no pitched channel', '0=1:0 0+1:60/72 1920-1:60', EventsText(Tracks[2]));
end;

procedure TTestNeuralSynthMidi.TestSeventeenPitchedTracks;
const
  csInstruments: array[1..17] of string = ('piano', 'horn', 'violins', 'pluck', 'bell', 'sub', 'choir', 'organ', 'toms',
    'woodblock', 'glass', 'pad', 'saw_pad', 'soft_lead', 'fm_pluck', 'horn', 'cellos');
var
  Tracks: TParsedTracks;
  TrackPos, Channel: integer;
  Members: string;
begin
  Members := '"bars": 1, "tracks": {';
  for TrackPos := 1 to 17 do
  begin
    if TrackPos > 1 then Members := Members + ', ';
    // One pitch a track, so no two tracks meet on a shared channel.
    Members := Members + Format('"t%d": {"instrument": "%s", "steps": "%s%d"}',
      [TrackPos, csInstruments[TrackPos], Chr(Ord('A') + TrackPos mod 7), 2 + TrackPos div 7]);
  end;
  Tracks := TracksOf(Members + '}');
  AssertEquals(18, Length(Tracks));
  for TrackPos := 1 to 15 do
  begin
    Channel := TrackPos;
    if Channel >= 10 then Inc(Channel);
    AssertEquals('program of track ' + IntToStr(TrackPos), $C0 + Channel - 1, Tracks[TrackPos].Events[1].Status);
    AssertEquals('note of track ' + IntToStr(TrackPos), $90 + Channel - 1, Tracks[TrackPos].Events[2].Status);
  end;
  AssertEquals('same program: the horn''s channel, no program change', $91, Tracks[16].Events[1].Status);
  AssertEquals('same family: the violins'' channel', $92, Tracks[17].Events[1].Status);
end;

procedure TTestNeuralSynthMidi.TestSharedChannelWithoutMatch;
var
  Members: string;
  TrackPos: integer;
begin
  Members := '"bars": 1, "tracks": {';
  for TrackPos := 1 to 15 do
    Members := Members + Format('"t%d": {"instrument": "piano", "steps": "C4"}, ', [TrackPos]);
  AssertEquals('0+16:67/72 1920-16:67',
    EventsText(TracksOf(Members + '"last": {"instrument": "horn", "steps": "G4"}}')[16]));
end;

procedure TTestNeuralSynthMidi.TestLoopHold;
var
  Tracks: TParsedTracks;
begin
  // The last note is held into the first two steps of the loop.
  Tracks := TracksOf('"bars": 2, "tracks": {"keys": {"instrument": "piano", "steps": "- - E4 . | . . . C4"}}');
  AssertEquals('0=1:0 960+1:64/72 1440-1:64 3360+1:60/72 3840-1:60', EventsText(Tracks[1]));
  AssertEquals(3840, Tracks[1].EndTick);
end;

procedure TTestNeuralSynthMidi.TestInstrumentChange;
const
  csSections = '"sections": [{"name": "a", "bars": 1}, {"name": "b", "bars": 1}], ';
var
  Members: string;
  Tracks: TParsedTracks;
  TrackPos: integer;
begin
  Tracks := TracksOf(csSections + '"tracks": {"tune": {"instrument": "piano", "steps": "C4 . E4 -", ' +
    '"sections": {"b": {"instrument": "horn"}}}}');
  AssertEquals('0=1:0 0+1:60/72 480-1:60 960+1:64/72 1920-1:64 1920=1:60 1920+1:60/72 2400-1:60 2880+1:64/72 3840-1:64',
    EventsText(Tracks[1]));
  Members := csSections + '"tracks": {';
  for TrackPos := 1 to 15 do
    Members := Members + Format('"t%d": {"instrument": "piano", "steps": "C4"}, ', [TrackPos]);
  Tracks := TracksOf(Members + '"tune": {"instrument": "trumpet", "steps": "G4", "sections": {"b": {"instrument": "horn"}}}}');
  AssertEquals('a track without its own channel changes no program', '0+16:67/72 1920-16:67 1920+16:67/72 3840-16:67',
    EventsText(Tracks[16]));
end;

procedure TTestNeuralSynthMidi.TestVelocities;

  function Notes(const TrackMembers: string): string;
  begin
    Result := EventsText(TracksOf('"bars": 2, "tracks": {"keys": {"instrument": "piano", ' + TrackMembers + '}}')[1]);
  end;

begin
  AssertEquals('-12 dB', '0=1:0 0+1:60/36 1920-1:60', Notes('"volume": -12, "steps": "C4 | ."'));
  AssertEquals('ff (+7) and p (-10)', '0=1:0 0+1:60/108 1920-1:60 1920+1:62/40 3840-1:62', Notes('"steps": "[ff]C4 | [p]D4"'));
  AssertEquals('at most 127', '0=1:0 0+1:60/127 1920-1:60', Notes('"volume": 24, "steps": "C4 | ."'));
  AssertEquals('at least 1', '0=1:0 0+1:60/1 1920-1:60', Notes('"volume": -60, "steps": "[ppp]C4! | ."'));
  AssertEquals('a ramp: its loudest end', '0=1:0 0+1:60/72 1920-1:60', Notes('"volume": {"from": -18, "to": 0}, "steps": "C4 | ."'));
  AssertEquals('only the points inside the section: 0 dB at bar 4 is -12 at bar 2', '0=1:0 0+1:60/36 1920-1:60',
    Notes('"volume": [[0, -24], [4, 0]], "steps": "C4 | ."'));
end;

procedure TTestNeuralSynthMidi.TestChordsAndSlurs;
var
  Tracks: TParsedTracks;
begin
  Tracks := TracksOf('"bars": 1, "tracks": {' +
    '"twice": {"instrument": "piano", "steps": "C4+E4+C4"}, ' +
    '"slur": {"instrument": "soft_lead", "steps": "(C5 E5) . ."}, ' +
    '"high": {"instrument": "soft_lead", "transpose": 36, "steps": "(C6 G7) . ."}, ' +
    '"held": {"instrument": "pad", "play": "chords"}}');
  AssertEquals('one C4', '0=1:0 0+1:64/72 0+1:60/72 1920-1:64 1920-1:60', EventsText(Tracks[1]));
  AssertEquals('the slur''s notes end to end', '0=2:81 0+2:72/72 480-2:72 480+2:76/72 960-2:76', EventsText(Tracks[2]));
  AssertEquals('G10 is over 127', '0=3:81 0+3:120/72 480-3:120', EventsText(Tracks[3]));
  AssertEquals('program, three notes and their ends', 8, Length(Tracks[4].Events));
end;

procedure TTestNeuralSynthMidi.TestSamePitchOnOneChannel;
var
  Tracks: TParsedTracks;
begin
  // boom and bass_drum share a kit note.
  Tracks := TracksOf('"bars": 1, "tracks": {"boom": {"instrument": "boom", "steps": "x - - ."}, ' +
    '"drum": {"instrument": "bass_drum", "steps": "x . x ."}}');
  AssertEquals('ends where the other track''s hit starts', '0+10:35/72 960-10:35', EventsText(Tracks[1]));
  AssertEquals('hits that start together end together', '0+10:35/72 960-10:35 960+10:35/72 1440-10:35', EventsText(Tracks[2]));
  Tracks := TracksOf('"bars": 1, "tracks": {"boom": {"instrument": "boom", "steps": ". x . ."}, ' +
    '"drum": {"instrument": "bass_drum", "steps": "x - . ."}}');
  AssertEquals('480+10:35/72 960-10:35', EventsText(Tracks[1]));
  AssertEquals('ends before an earlier track''s hit', '0+10:35/72 479-10:35', EventsText(Tracks[2]));
end;

procedure TTestNeuralSynthMidi.TestSilentTrack;
var
  Tracks: TParsedTracks;
begin
  Tracks := TracksOf('"bars": 1, "tracks": {"none": {"instrument": "horn", "steps": "."}, ' +
    '"keys": {"instrument": "piano", "steps": "C4"}}');
  AssertEquals('none', Tracks[1].Name);
  AssertEquals('', EventsText(Tracks[1]));
  AssertEquals(1920, Tracks[1].EndTick);
  AssertEquals('it takes no channel', '0=1:0 0+1:60/72 1920-1:60', EventsText(Tracks[2]));
end;

procedure TTestNeuralSynthMidi.TestEveryInstrumentIsListed;
var
  InstrumentPos, Number: integer;
  Instrument: TSynthInstrument;
  IsListed: boolean;
begin
  for InstrumentPos := 0 to SynthInstrumentCount - 1 do
  begin
    Instrument := SynthInstrumentAt(InstrumentPos);
    Number := SynthMidiNumber(Instrument, IsListed);
    AssertTrue(Instrument.Name + ' is in a table', IsListed);
    if Instrument.Kind = sikDrum then AssertTrue(Instrument.Name, (Number >= 35) and (Number <= 81))
    else AssertTrue(Instrument.Name, (Number >= 0) and (Number <= 127));
  end;
  Instrument := TSynthInstrument.Create;
  try
    Instrument.Name := 'unknown';
    Instrument.Kind := sikDrum;
    AssertEquals('side stick', 37, SynthMidiNumber(Instrument, IsListed));
    AssertFalse(IsListed);
    Instrument.Kind := sikNote;
    AssertEquals('piano', 0, SynthMidiNumber(Instrument, IsListed));
    AssertFalse(IsListed);
  finally
    Instrument.Free;
  end;
end;

procedure TTestNeuralSynthMidi.TestExampleScores;
var
  Folder: string;
  Search: TSearchRec;
  Score: TSynthScore;
  Tracks: TParsedTracks;
  TrackPos, ScoreCount: integer;
begin
  Folder := 'examples/Synth/templates/';
  if not DirectoryExists(Folder) then Folder := '../' + Folder;
  ScoreCount := 0;
  if FindFirst(Folder + '*.json', faAnyFile, Search) = 0 then
  try
    repeat
      Score := SynthLoadScore(Folder + Search.Name);
      Tracks := ParseMidi(SynthScoreMidi(Score));
      AssertEquals(Search.Name, Length(Score.Tracks) + 1, Length(Tracks));
      for TrackPos := 0 to High(Tracks) do
        AssertEquals(Search.Name + ' length', SynthScoreSamples(Score) * 480 div Score.Beat, Tracks[TrackPos].EndTick);
      Inc(ScoreCount);
    until FindNext(Search) <> 0;
  finally
    FindClose(Search);
  end;
  AssertTrue('example scores found', ScoreCount > 0);
end;

initialization
  RegisterTest(TTestNeuralSynthMidi);
end.
