unit TestNeuralSynthScore;
(*
Tests for the Synth score model (neuralsynththeory, neuralsynthpatterns,
neuralsynthinstruments, neuralsynthscore, neuralsynthevents): the 29 scores of
tests/fixtures/synth/scores read into the structure and note events of their
parsed/ fixtures; the instrument table (44 instruments) and
effects catalogue equal to instruments-table.json; keys, chords, voicings, steps
and events against values of the Python original (each names its call);
the refusals as sentences naming their place.
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Math, fpcunit, testregistry, fpjson, jsonparser,
  neuralsynththeory, neuralsynthpatterns, neuralsynthinstruments, neuralsynthscore, neuralsynthevents, SynthMeasures;

type
  TTestNeuralSynthScore = class(TTestCase)
  published
    // Every score: structure and events equal parsed/ (floats relative 1e-9).
    procedure TestScoresEqualFixtures;
    procedure TestInstrumentTable;
    procedure TestKeys;
    procedure TestChords;
    procedure TestDegreesAndVoicings;
    procedure TestSteps;
    procedure TestStepRefusals;
    procedure TestAccentAndNames;
    // Holds across sections and round the loop, slurs, hairpins, fp / sfz, accents, chords.
    procedure TestEventsOfOneScore;
    procedure TestRefusedScores;
    // Texts no score could hold, numbers beyond Double, null where chords belong,
    // several faults at once: each a sentence with its place, never another exception.
    procedure TestRefusedScoreTexts;
    // Non-ASCII text and Python's whitespace (no-break space) whatever the code page.
    procedure TestUnicodeText;
  end;

implementation

const
  csRelative = 1e-9;
  csScoreCount = 29;
  csEventCount = 21919;
  csStepKindNames: array[TSynthStepKind] of string = ('rest', 'hold', 'hit', 'chord', 'degree', 'voice', 'note', 'stack');

// The fixture folder: run from the repo root or from tests/.
function FixturePath(const Relative: string): string;
begin
  Result := 'fixtures' + DirectorySeparator + 'synth' + DirectorySeparator + Relative;
  if not FileExists(Result) then
    Result := 'tests' + DirectorySeparator + Result;
  if not FileExists(Result) then
    raise Exception.Create('Fixture not found: synth/' + Relative + ' (run tools/synth_fixture.py).');
end;

function LoadJson(const Relative: string): TJSONData;
var
  Text: TStringStream;
begin
  Text := TStringStream.Create('');
  try
    Text.LoadFromFile(FixturePath(Relative));
    Result := GetJSON(Text.DataString);
  finally
    Text.Free;
  end;
end;

// Text as JSON with its bytes kept (UTF-8 whatever the system code page).
function JsonText(const Text: string): TJSONString;
var
  Bytes: RawByteString;
begin
  Bytes := Text;
  SetCodePage(Bytes, CP_UTF8, False);
  Result := TJSONString.Create(UTF8String(Bytes));
end;

// Text with the examples our words quote in JSON written back in the original's YAML form
// (a deliberate difference, fixtures/synth/README.md): the rest must match the original.
function OriginalExamples(const Text: string): string;
const
  csJsonToYaml: array[0..21, 0..1] of string = (
    ('("play": "chords" cross-fades', '(play: chords cross-fades'),
    ('with "play": "chords": seconds', 'play: chords: seconds'),
    ('`"players": 4`', '`players: 4`'),
    ('`"players": 1`', '`players: 1`'),
    ('`"stroke": "spiccato"`', '`stroke: spiccato`'),
    ('`"stroke": "pizzicato"`', '`stroke: pizzicato`'),
    ('`"stroke": "roll"`', '`stroke: roll`'),
    ('`"stroke": "swell"`', '`stroke: swell`'),
    ('`"soloist": true`', '`soloist: true`'),
    ('`"vowel": "mm", "morph": "aah"`', '`vowel: mm, morph: aah`'),
    ('`"syllable": "vowel"`', '`syllable: vowel`'),
    ('`"syllable": "mm-ah"`', '`syllable: mm-ah`'),
    ('"volume": {"from": -18, "to": 0}', 'volume: {from: -18, to: 0}'),
    ('"pan": -0.3', 'pan: -0.3'),
    ('"spread": 0.25', 'spread: 0.25'),
    ('"width": 1.4', 'width: 1.4'),
    ('"lowpass": [[0, 800], [8, 3200]]', 'lowpass: [[0, 800], [8, 3200]]'),
    ('"highpass": {"from": 600, "to": 40}', 'highpass: {from: 600, to: 40}'),
    ('"duck": {"to": "kick", "depth": 0.5, "release": 0.15}   (or "duck": "kick")', 'duck: {to: kick, depth: 0.5, release: 0.15}   (or duck: kick)'),
    ('"gate": {"steps": "X.xX .xX. X.xX .x-x", "duty": 0.55}   (or "gate": "x.x.x.x.")', 'gate: {steps: "X.xX .xX. X.xX .x-x", duty: 0.55}   (or gate: "x.x.x.x.")'),
    ('"echo": {"delay": 0.75, "feedback": 0.35, "repeats": 2}', 'echo: {delay: 0.75, feedback: 0.35, repeats: 2}'),
    ('"reverb": {"size": 2.5, "mix": 0.3}', 'reverb: {size: 2.5, mix: 0.3}'));
var
  PairPos: integer;
begin
  Result := Text;
  for PairPos := 0 to High(csJsonToYaml) do
    Result := StringReplace(Result, csJsonToYaml[PairPos, 0], csJsonToYaml[PairPos, 1], [rfReplaceAll]);
end;

function JsonIntegers(const Values: TSynthIntegerArray): TJSONArray;
var
  ValuePos: integer;
begin
  Result := TJSONArray.Create;
  for ValuePos := 0 to High(Values) do Result.Add(Values[ValuePos]);
end;

function JsonNames(const Names: TStringArray): TJSONArray;
var
  NamePos: integer;
begin
  Result := TJSONArray.Create;
  for NamePos := 0 to High(Names) do Result.Add(JsonText(Names[NamePos]));
end;

function KeyJson(const Key: TSynthKey): TJSONObject;
begin
  Result := TJSONObject.Create;
  Result.Add('name', JsonText(Key.Name));
  Result.Add('tonic', Key.Tonic);
  Result.Add('mode', csSynthModeNames[Key.Mode]);
end;

function ChordJson(const Chord: TSynthChord): TJSONObject;
begin
  Result := TJSONObject.Create;
  Result.Add('symbol', JsonText(Chord.Symbol));
  Result.Add('name', JsonText(Chord.Name));
  Result.Add('root', Chord.Root);
  Result.Add('intervals', JsonIntegers(Chord.Intervals));
  Result.Add('bass', Chord.Bass);
end;

function StepCountsJson(const Pattern: TSynthPattern): TJSONArray;
var
  BarPos: integer;
begin
  Result := TJSONArray.Create;
  for BarPos := 0 to High(Pattern) do Result.Add(Length(Pattern[BarPos]));
end;

function CurveJson(const Curve: TSynthSectionCurve): TJSONObject;
var
  Points, Point: TJSONArray;
  PointPos: integer;
begin
  Points := TJSONArray.Create;
  for PointPos := 0 to High(Curve.Points) do
  begin
    Point := TJSONArray.Create;
    Point.Add(Curve.Points[PointPos].Bar);
    Point.Add(Curve.Points[PointPos].Value);
    Points.Add(Point);
  end;
  Result := TJSONObject.Create;
  Result.Add('points', Points);
  Result.Add('ramp', Curve.Ramp);
end;

// A part as tools/synth_fixture.py part_json writes it (null and 0 fields left out).
function PartJson(const Track: TSynthTrack; const Part: TSynthTrackPart): TJSONObject;
var
  Instrument: TSynthInstrument;
  Settings, Effect: TJSONObject;
  SettingPos: integer;
begin
  Result := TJSONObject.Create;
  if Part.Steps <> nil then Result.Add('step_counts', StepCountsJson(Part.Steps));
  if Part.Accent <> nil then Result.Add('accent', JsonIntegers(Part.Accent));
  if Part.Octave <> csSynthNoOctave then Result.Add('octave', Part.Octave);
  if Part.Transpose <> 0 then Result.Add('transpose', Part.Transpose);
  if Part.VolumeDb <> 0 then Result.Add('volume_db', Part.VolumeDb);
  if Part.Pan <> 0 then Result.Add('pan', Part.Pan);
  Instrument := SynthPartInstrument(Track, Part);
  Settings := TJSONObject.Create;
  for SettingPos := 0 to High(Instrument.Settings) do
    Settings.Add(Instrument.Settings[SettingPos].Name, Part.Settings[SettingPos]);
  Result.Add('settings', Settings);
  if Part.Spread <> 0 then Result.Add('spread', Part.Spread);
  if Part.VolumeCurve.Points <> nil then Result.Add('volume_curve', CurveJson(Part.VolumeCurve));
  if Part.Width.Points <> nil then Result.Add('width', CurveJson(Part.Width));
  if Part.Lowpass.Points <> nil then Result.Add('lowpass', CurveJson(Part.Lowpass));
  if Part.Highpass.Points <> nil then Result.Add('highpass', CurveJson(Part.Highpass));
  if Part.Duck.IsOn then
  begin
    Effect := TJSONObject.Create;
    Effect.Add('to', JsonText(Part.Duck.Target));
    Effect.Add('depth', Part.Duck.Depth);
    Effect.Add('release', Part.Duck.Release);
    Effect.Add('follow', Part.Duck.Follow);
    Result.Add('duck', Effect);
  end;
  if Part.Gate.IsOn then
  begin
    Effect := TJSONObject.Create;
    Effect.Add('step_counts', StepCountsJson(Part.Gate.Steps));
    Effect.Add('duty', Part.Gate.Duty);
    Effect.Add('floor', Part.Gate.Floor);
    Result.Add('gate', Effect);
  end;
  if Part.Echo.IsOn then
  begin
    Effect := TJSONObject.Create;
    Effect.Add('delay', Part.Echo.Delay);
    Effect.Add('feedback', Part.Echo.Feedback);
    Effect.Add('repeats', Part.Echo.Repeats);
    Effect.Add('pingpong', Part.Echo.PingPong);
    Result.Add('echo', Effect);
  end;
  if Part.Reverb.IsOn then
  begin
    Effect := TJSONObject.Create;
    Effect.Add('size', Part.Reverb.Size);
    Effect.Add('mix', Part.Reverb.Mix);
    Effect.Add('tone', Part.Reverb.Tone);
    Effect.Add('predelay', Part.Reverb.Predelay);
    Result.Add('reverb', Effect);
  end;
  if Part.Instrument <> nil then Result.Add('instrument', Part.Instrument.Name);
end;

// The score as the fixture's "structure".
function StructureJson(const Score: TSynthScore): TJSONObject;
var
  Time, Sections, Chords, Tracks: TJSONArray;
  Section, Slot, Track, Parts: TJSONObject;
  SectionPos, ChordPos, TrackPos, PartPos: integer;
begin
  Result := TJSONObject.Create;
  Result.Add('title', JsonText(Score.Title));
  Result.Add('description', JsonText(Score.Description));
  Result.Add('key', KeyJson(Score.Key));
  Result.Add('tempo', Score.Tempo);
  Time := TJSONArray.Create;
  Time.Add(Score.TimeBeats);
  Time.Add(Score.TimeUnit);
  Result.Add('time', Time);
  Result.Add('seed', Score.Seed);
  Result.Add('loop', Score.Loop);
  Result.Add('beat', Score.Beat);
  Result.Add('bar', Score.Bar);
  Result.Add('bars', SynthScoreBars(Score));
  Result.Add('samples', SynthScoreSamples(Score));
  Result.Add('lowpass', Score.Lowpass);
  Result.Add('highpass', Score.Highpass);
  Sections := TJSONArray.Create;
  for SectionPos := 0 to High(Score.Sections) do
  begin
    Section := TJSONObject.Create;
    Section.Add('name', JsonText(Score.Sections[SectionPos].Name));
    Section.Add('first_bar', Score.Sections[SectionPos].FirstBar);
    Section.Add('bars', Score.Sections[SectionPos].Bars);
    Section.Add('key', KeyJson(Score.Sections[SectionPos].Key));
    Chords := TJSONArray.Create;
    for ChordPos := 0 to High(Score.Sections[SectionPos].Chords) do
    begin
      Slot := TJSONObject.Create;
      with Score.Sections[SectionPos].Chords[ChordPos] do
      begin
        Slot.Add('chord', ChordJson(Chord));
        Slot.Add('key', JsonText(Key.Name));
        Slot.Add('start', Start);
        Slot.Add('length', Length);
        if Notes = nil then Slot.Add('notes', TJSONNull.Create) else Slot.Add('notes', JsonIntegers(Notes));
        if BassNote < 0 then Slot.Add('bass_note', TJSONNull.Create) else Slot.Add('bass_note', BassNote);
      end;
      Chords.Add(Slot);
    end;
    Section.Add('chords', Chords);
    Sections.Add(Section);
  end;
  Result.Add('sections', Sections);
  Tracks := TJSONArray.Create;
  for TrackPos := 0 to High(Score.Tracks) do
  begin
    Track := TJSONObject.Create;
    Track.Add('name', JsonText(Score.Tracks[TrackPos].Name));
    Track.Add('instrument', Score.Tracks[TrackPos].Instrument.Name);
    Track.Add('play_chords', Score.Tracks[TrackPos].PlayChords);
    Parts := TJSONObject.Create;
    for PartPos := 0 to High(Score.Tracks[TrackPos].Parts) do
      Parts.Add(Score.Sections[Score.Tracks[TrackPos].Parts[PartPos].SectionIndex].Name,
        PartJson(Score.Tracks[TrackPos], Score.Tracks[TrackPos].Parts[PartPos]));
    Track.Add('parts', Parts);
    Tracks.Add(Track);
  end;
  Result.Add('tracks', Tracks);
end;

// The events as the fixture's rows, trailing default columns left out
// (tools/synth_fixture.py trimmed).
function EventsJson(const Notes: TSynthScoreNotes): TJSONObject;
var
  TrackPos, NotePos: integer;
  Rows, Row: TJSONArray;
  Count: integer;
begin
  Result := TJSONObject.Create;
  for TrackPos := 0 to High(Notes) do
  begin
    Rows := TJSONArray.Create;
    for NotePos := 0 to High(Notes[TrackPos].Notes) do
      with Notes[TrackPos].Notes[NotePos] do
      begin
        if Slur then Count := 8
        else if Stroke <> '' then Count := 7
        else if Gain <> 1 then Count := 6
        else if DynamicEnd <> 0 then Count := 5
        else if Dynamic <> 0 then Count := 4
        else if Pitches <> nil then Count := 3
        else Count := 2;
        Row := TJSONArray.Create;
        Row.Add(Start);
        Row.Add(Length);
        if Count > 2 then Row.Add(JsonIntegers(Pitches));
        if Count > 3 then Row.Add(Dynamic);
        if Count > 4 then Row.Add(DynamicEnd);
        if Count > 5 then Row.Add(Gain);
        if Count > 6 then
          if Stroke = '' then Row.Add(TJSONNull.Create) else Row.Add(Stroke);
        if Count > 7 then Row.Add(Slur);
        Rows.Add(Row);
      end;
    Result.Add(Notes[TrackPos].TrackName, Rows);
  end;
end;

function SameText8(const Expected, Actual: TJSONStringType): boolean;
begin
  Result := (Length(Expected) = Length(Actual)) and
    ((Length(Expected) = 0) or (CompareByte(Expected[1], Actual[1], Length(Expected)) = 0));
end;

// '' when Actual equals Expected (numbers relative csRelative, object keys in any
// order), else the first difference at Path.
function Difference(Expected, Actual: TJSONData; const Path: string): string;
var
  ItemPos: integer;
  A, B: Double;
  Name: string;
begin
  Result := '';
  if (Expected.JSONType = jtNumber) and (Actual.JSONType = jtNumber) then
  begin
    A := Expected.AsFloat;
    B := Actual.AsFloat;
    if Abs(A - B) > csRelative * Max(Abs(A), Abs(B)) then
      Result := Path + ': expected ' + Expected.AsJSON + ', got ' + Actual.AsJSON;
    Exit;
  end;
  if Expected.JSONType <> Actual.JSONType then
    Exit(Path + ': expected ' + Expected.AsJSON + ', got ' + Actual.AsJSON);
  case Expected.JSONType of
    jtString:
      if not SameText8(Expected.AsString, Actual.AsString) then
        Result := Path + ': expected ' + Expected.AsJSON + ', got ' + Actual.AsJSON;
    jtBoolean:
      if Expected.AsBoolean <> Actual.AsBoolean then
        Result := Path + ': expected ' + Expected.AsJSON + ', got ' + Actual.AsJSON;
    jtArray:
      begin
        if Expected.Count <> Actual.Count then
          Exit(Path + ': expected ' + IntToStr(Expected.Count) + ' items, got ' + IntToStr(Actual.Count));
        for ItemPos := 0 to Expected.Count - 1 do
        begin
          Result := Difference(Expected.Items[ItemPos], Actual.Items[ItemPos], Path + '[' + IntToStr(ItemPos) + ']');
          if Result <> '' then Exit;
        end;
      end;
    jtObject:
      begin
        for ItemPos := 0 to Actual.Count - 1 do
          if TJSONObject(Expected).IndexOfName(TJSONObject(Actual).Names[ItemPos]) < 0 then
            Exit(Path + '.' + TJSONObject(Actual).Names[ItemPos] + ': not in the fixture');
        for ItemPos := 0 to Expected.Count - 1 do
        begin
          Name := TJSONObject(Expected).Names[ItemPos];
          if TJSONObject(Actual).IndexOfName(Name) < 0 then Exit(Path + '.' + Name + ': missing');
          Result := Difference(Expected.Items[ItemPos], TJSONObject(Actual).Elements[Name], Path + '.' + Name);
          if Result <> '' then Exit;
        end;
      end;
  end;
end;

function ProblemsOf(const ScoreText: string): string;
begin
  Result := '';
  try
    SynthReadScore(ScoreText, 'score');
  except
    on E: ESynthScoreProblems do Result := E.Message;
  end;
end;

procedure TTestNeuralSynthScore.TestScoresEqualFixtures;
var
  Manifest, Parsed: TJSONData;
  Entries: TJSONArray;
  EntryPos, Compared, Events, TrackPos: integer;
  Entry: TJSONObject;
  Score: TSynthScore;
  Notes: TSynthScoreNotes;
  Actual: TJSONObject;
  Problem: string;
begin
  Manifest := LoadJson('scores' + DirectorySeparator + 'manifest.json');
  try
    Entries := TJSONObject(Manifest).Arrays['scores'];
    Compared := 0;
    Events := 0;
    for EntryPos := 0 to Entries.Count - 1 do
    begin
      Entry := Entries.Objects[EntryPos];
      Score := SynthLoadScore(SynthScorePath(Entry.Strings['file']));
      Notes := SynthScoreNotes(Score);
      Parsed := LoadJson('parsed' + DirectorySeparator + Entry.Strings['file']);
      try
        Actual := StructureJson(Score);
        try
          Problem := Difference(TJSONObject(Parsed).Objects['structure'], Actual, 'structure');
        finally
          Actual.Free;
        end;
        AssertEquals(Entry.Strings['file'], '', Problem);
        Actual := EventsJson(Notes);
        try
          Problem := Difference(TJSONObject(Parsed).Objects['events'], Actual, 'events');
        finally
          Actual.Free;
        end;
        AssertEquals(Entry.Strings['file'], '', Problem);
      finally
        Parsed.Free;
      end;
      for TrackPos := 0 to High(Notes) do Inc(Events, Length(Notes[TrackPos].Notes));
      Inc(Compared);
    end;
  finally
    Manifest.Free;
  end;
  AssertEquals('scores compared', csScoreCount, Compared);
  AssertEquals('events compared', csEventCount, Events);
end;

function SettingJson(const Setting: TSynthSetting): TJSONObject;
begin
  Result := TJSONObject.Create;
  Result.Add('default', Setting.Default);
  Result.Add('low', Setting.Low);
  Result.Add('high', Setting.High);
  Result.Add('words', JsonText(OriginalExamples(Setting.Words)));
  if Setting.Choices <> nil then Result.Add('choices', JsonNames(Setting.Choices));
  if Setting.ReadValue <> nil then Result.Add('own_notation', True);
end;

function FieldJson(const Field: TSynthEffectField): TJSONObject;
begin
  Result := TJSONObject.Create;
  case Field.DefaultKind of
    sfdNone: Result.Add('default', TJSONNull.Create);
    sfdNumber: Result.Add('default', Field.DefaultNumber);
    sfdWhole: Result.Add('default', Round(Field.DefaultNumber));
    sfdBoolean: Result.Add('default', Field.DefaultBoolean);
    sfdText: Result.Add('default', JsonText(Field.DefaultText));
  end;
  if Field.HasRange then
  begin
    Result.Add('low', Field.Low);
    Result.Add('high', Field.High);
  end
  else
  begin
    Result.Add('low', TJSONNull.Create);
    Result.Add('high', TJSONNull.Create);
  end;
  Result.Add('words', JsonText(Field.Words));
end;

procedure TTestNeuralSynthScore.TestInstrumentTable;
var
  Table: TJSONData;
  Actual, Item, Settings, Effects, Fields: TJSONObject;
  Instruments, Harmonics, Range, OffApplies: TJSONArray;
  InstrumentPos, SettingPos, EffectPos, FieldPos, NamePos: integer;
  Instrument: TSynthInstrument;
  Effect: TSynthEffect;
begin
  Table := LoadJson('instruments-table.json');
  Actual := TJSONObject.Create;
  try
    Instruments := TJSONArray.Create;
    for InstrumentPos := 0 to SynthInstrumentCount - 1 do
    begin
      Instrument := SynthInstrumentAt(InstrumentPos);
      Item := TJSONObject.Create;
      Item.Add('name', Instrument.Name);
      Item.Add('kind', csSynthKindNames[Instrument.Kind]);
      Item.Add('group', Instrument.Group);
      Item.Add('words', JsonText(OriginalExamples(Instrument.Words)));
      Item.Add('level', Instrument.Level);
      if Instrument.Octave = csSynthNoOctave then Item.Add('octave', TJSONNull.Create) else Item.Add('octave', Instrument.Octave);
      Harmonics := TJSONArray.Create;
      for SettingPos := 0 to High(Instrument.Harmonics) do Harmonics.Add(Instrument.Harmonics[SettingPos]);
      Item.Add('harmonics', Harmonics);
      Item.Add('seeded', Instrument.Seeded);
      if Instrument.RangeLow = '' then
        Item.Add('range', TJSONNull.Create)
      else
      begin
        Range := TJSONArray.Create;
        Range.Add(Instrument.RangeLow);
        Range.Add(Instrument.RangeHigh);
        Item.Add('range', Range);
      end;
      Item.Add('responds_to_dynamics', Assigned(Instrument.Respond));
      Item.Add('slurs', Assigned(Instrument.SlurCheck));
      Settings := TJSONObject.Create;
      for SettingPos := 0 to High(Instrument.Settings) do
        Settings.Add(Instrument.Settings[SettingPos].Name, SettingJson(Instrument.Settings[SettingPos]));
      Item.Add('settings', Settings);
      Instruments.Add(Item);
    end;
    Actual.Add('instruments', Instruments);
    AssertEquals('instruments in the table', 44, Instruments.Count);
    Effects := TJSONObject.Create;
    for EffectPos := 0 to SynthEffectCount - 1 do
    begin
      Effect := SynthEffectAt(EffectPos);
      Item := TJSONObject.Create;
      Item.Add('words', JsonText(OriginalExamples(Effect.Words)));
      Item.Add('example', JsonText(OriginalExamples(Effect.Example)));
      Fields := TJSONObject.Create;
      for FieldPos := 0 to High(Effect.Fields) do Fields.Add(Effect.Fields[FieldPos].Name, FieldJson(Effect.Fields[FieldPos]));
      Item.Add('fields', Fields);
      Effects.Add(Effect.Name, Item);
    end;
    Actual.Add('effects', Effects);
    OffApplies := TJSONArray.Create;
    for NamePos := 0 to High(csSynthBusEffects) do OffApplies.Add(csSynthBusEffects[NamePos]);
    Actual.Add('off_applies_to', OffApplies);
    // The order of the instruments and effects is the original's.
    AssertEquals('instrument order', TJSONObject(Table).Arrays['instruments'].Count, Instruments.Count);
    for InstrumentPos := 0 to Instruments.Count - 1 do
      AssertEquals('instrument ' + IntToStr(InstrumentPos), TJSONObject(Table).Arrays['instruments'].Objects[InstrumentPos].Strings['name'],
        Instruments.Objects[InstrumentPos].Strings['name']);
    for EffectPos := 0 to Effects.Count - 1 do
      AssertEquals('effect ' + IntToStr(EffectPos), TJSONObject(Table).Objects['effects'].Names[EffectPos], Effects.Names[EffectPos]);
    TJSONObject(Table).Delete('source');
    TJSONObject(Table).Delete('off_values');
    AssertEquals('', Difference(Table, Actual, 'table'));
  finally
    Actual.Free;
    Table.Free;
  end;
end;

procedure TTestNeuralSynthScore.TestKeys;
  procedure Check(const Text, Name: string; Tonic: integer; const Mode: string; Flats: boolean);
  var
    Key: TSynthKey;
  begin
    Key := SynthParseKey(Text);
    AssertEquals(Text, Name, Key.Name);
    AssertEquals(Text, Tonic, Key.Tonic);
    AssertEquals(Text, Mode, csSynthModeNames[Key.Mode]);
    AssertEquals(Text, Flats, SynthKeyFlats(Key));
  end;
begin
  // theory.parse_key(text): name, tonic, mode; theory.Key.flats.
  Check('Am', 'A minor', 9, 'minor', False);
  Check('F# major', 'F# major', 6, 'major', True);
  Check('Bb', 'Bb major', 10, 'major', True);
  Check('D dorian', 'D dorian', 2, 'dorian', False);
  Check('C-minor', 'C minor', 0, 'minor', True);
  Check('Eb mixolydian', 'Eb mixolydian', 3, 'mixolydian', True);
  Check('Ab minor', 'Ab minor', 8, 'minor', True);
end;

function IntegersText(const Values: TSynthIntegerArray): string;
var
  ValuePos: integer;
begin
  Result := '';
  for ValuePos := 0 to High(Values) do
  begin
    if ValuePos > 0 then Result := Result + ',';
    Result := Result + IntToStr(Values[ValuePos]);
  end;
end;

procedure TTestNeuralSynthScore.TestChords;
  procedure Check(const KeyText, Symbol, Name: string; Root: integer; const Intervals: string; Bass: integer);
  var
    Chord: TSynthChord;
  begin
    Chord := SynthParseChord(Symbol, SynthParseKey(KeyText));
    AssertEquals(Symbol, Name, Chord.Name);
    AssertEquals(Symbol, Root, Chord.Root);
    AssertEquals(Symbol, Intervals, IntegersText(Chord.Intervals));
    AssertEquals(Symbol, Bass, Chord.Bass);
  end;
var
  Message: string;
begin
  // theory.parse_chord(symbol, parse_key(key)): name, root, intervals, bass.
  Check('A minor', 'vii' + #$C2#$B0, 'G' + #$C2#$B0, 7, '0,3,6', 7);
  Check('A minor', 'V7/3', 'E7/G#', 4, '0,4,7,10', 8);
  Check('C major', 'bVII', 'Bb', 10, '0,4,7', 10);
  Check('D minor', 'Dm(add9)', 'Dm(add9)', 2, '0,2,3,7', 2);
  Check('C major', 'C/E', 'C', 0, '0,4,7', 4);
  Check('G major', 'G7sus4', 'G7sus4', 7, '0,5,7,10', 7);
  Check('C major', 'Am7b5', 'Am7b5', 9, '0,3,6,10', 9);
  Check('F major', 'ii' + #$C3#$B8 + '7', 'G' + #$C3#$B8 + '7', 7, '0,3,6,10', 7);
  Check('E dorian', 'IVmaj9/5', 'Amaj9/E', 9, '0,2,4,7,11', 4);
  Check('C major', 'C6/9', 'C6/9', 0, '0,2,4,7,9', 0);
  Check('A minor', 'i/5', 'Am/E', 9, '0,3,7', 4);
  Check('C major', 'Bdim7', 'Bdim7', 11, '0,3,6,9', 11);
  Check('Eb major', 'vi', 'Cm', 0, '0,3,7', 0);
  Check('D major', 'III+', 'F#+', 6, '0,4,8', 6);
  // parse_chord('V/7', parse_key('Bb major')) refuses: the chord has no 7th to put in the bass.
  Message := '';
  try
    SynthParseChord('V/7', SynthParseKey('Bb major'));
  except
    on E: ESynthNotation do Message := E.Message;
  end;
  AssertEquals('''V/7'': the chord has no 7th to put in the bass', Message);
end;

procedure TTestNeuralSynthScore.TestDegreesAndVoicings;
  procedure Degree(const KeyText, Symbol: string; Value, Interval: integer);
  var
    Key: TSynthKey;
  begin
    Key := SynthParseKey(KeyText);
    AssertEquals(Symbol + ' ' + IntToStr(Value), Interval, SynthDegreeInterval(SynthParseChord(Symbol, Key), Key, Value));
  end;
  procedure Led(const Symbol: string; Octave: integer; const Previous: array of integer; const Voiced: string);
  var
    Before: TSynthIntegerArray;
    NotePos: integer;
  begin
    Before := nil;
    SetLength(Before, Length(Previous));
    for NotePos := 0 to High(Previous) do Before[NotePos] := Previous[NotePos];
    AssertEquals(Symbol, Voiced, IntegersText(SynthLedVoicing(SynthParseChord(Symbol, SynthParseKey('C major')), Octave, Before)));
  end;
begin
  // theory.degree_interval(parse_chord(symbol, key), key, degree).
  Degree('C major', 'Csus4', 3, 5);
  Degree('C major', 'Csus2', 3, 2);
  Degree('C major', 'Cdim', 7, 11);
  Degree('C major', 'C', 9, 14);
  Degree('C major', 'C', 7, 11);
  Degree('A minor', 'Am', 6, 8);
  Degree('C major', 'C7', 4, 5);
  Degree('C major', 'Cdim7', 7, 9);
  Degree('C major', 'C', 11, 17);
  // theory.led_voicing(parse_chord(symbol, parse_key('C major')), octave, previous).
  Led('C', 3, [], '48,52,55');
  Led('F', 3, [48, 52, 55], '48,53,57');
  Led('G7', 3, [53, 57, 60], '53,55,59,62');
  Led('Am', 4, [60, 64, 67], '60,64,69');
  Led('Dm7', 3, [47, 50, 53, 55], '48,50,53,57');
end;

function StepText(const Step: TSynthStep): string;
var
  StackPos: integer;
begin
  Result := csStepKindNames[Step.Kind] + ' ' + IntToStr(Step.Value) + ' ' + IntToStr(Step.Octaves) + ' ' +
    SynthNumberText(Step.Gain, True);
  if Step.Marked then Result := Result + ' marked';
  if Step.Stack <> nil then
  begin
    Result := Result + ' (';
    for StackPos := 0 to High(Step.Stack) do
    begin
      if StackPos > 0 then Result := Result + '+';
      Result := Result + csStepKindNames[Step.Stack[StackPos].Kind] + ' ' + IntToStr(Step.Stack[StackPos].Value) + ' ' +
        IntToStr(Step.Stack[StackPos].Octaves);
    end;
    Result := Result + ')';
  end;
  Result := Result + ' ' + SynthNumberText(Step.Level, True) + '>' + SynthNumberText(Step.LevelEnd, True) + ' b' +
    SynthNumberText(Step.Burst, True);
  if Step.Slur then Result := Result + ' slur';
  if Step.Marks <> nil then Result := Result + ' [' + string.Join(' ', Step.Marks) + ']';
end;

function PatternText(const Pattern: TSynthPattern): string;
var
  BarPos, StepPos: integer;
begin
  Result := '';
  for BarPos := 0 to High(Pattern) do
  begin
    if BarPos > 0 then Result := Result + ' | ';
    for StepPos := 0 to High(Pattern[BarPos]) do
    begin
      if StepPos > 0 then Result := Result + ', ';
      Result := Result + StepText(Pattern[BarPos][StepPos]);
    end;
  end;
end;

procedure TTestNeuralSynthScore.TestSteps;
begin
  // patterns.parse_steps('x... X.o. x!x? *', 'w', False, False)
  AssertEquals('hit 0 0 1.0 0.0>0.0 b0.0, rest 0 0 1.0 0.0>0.0 b0.0, rest 0 0 1.0 0.0>0.0 b0.0, rest 0 0 1.0 0.0>0.0 b0.0, ' +
    'hit 0 0 1.5 marked 0.0>0.0 b0.0, rest 0 0 1.0 0.0>0.0 b0.0, hit 0 0 0.5 marked 0.0>0.0 b0.0, rest 0 0 1.0 0.0>0.0 b0.0, ' +
    'hit 0 0 1.5 marked 0.0>0.0 b0.0, hit 0 0 0.5 marked 0.0>0.0 b0.0, chord 0 0 1.0 0.0>0.0 b0.0',
    PatternText(SynthParseSteps('x... X.o. x!x? *')));
  // patterns.parse_steps("1' 3, v2+v3 C4+E4! | 5 -", 'w', False, False)
  AssertEquals('degree 1 1 1.0 0.0>0.0 b0.0, degree 3 -1 1.0 0.0>0.0 b0.0, stack 0 0 1.0 (voice 2 0+voice 3 0) 0.0>0.0 b0.0, ' +
    'stack 0 0 1.5 marked (note 60 0+note 64 0) 0.0>0.0 b0.0 | degree 5 0 1.0 0.0>0.0 b0.0, hold 0 0 1.0 0.0>0.0 b0.0',
    PatternText(SynthParseSteps('1'' 3, v2+v3 C4+E4! | 5 -')));
  // patterns.parse_steps('[p <] A4 B4 C5 [f] D5 | [mf] E5 [fp] F5 - [sfz] G5', 'w', True, True)
  AssertEquals('note 69 0 1.0 -10.0>-5.333333333333333 b0.0, note 71 0 1.0 -5.333333333333333>-0.6666666666666661 b0.0, ' +
    'note 72 0 1.0 -0.6666666666666661>4.0 b0.0, note 74 0 1.0 4.0>4.0 b0.0 | note 76 0 1.0 0.0>0.0 b0.0, ' +
    'note 77 0 1.0 -10.0>-10.0 b14.0, hold 0 0 1.0 -10.0>-10.0 b0.0, note 79 0 1.0 -10.0>-10.0 b7.0',
    PatternText(SynthParseSteps('[p <] A4 B4 C5 [f] D5 | [mf] E5 [fp] F5 - [sfz] G5', True, True)));
  // patterns.parse_steps('(A4 - C5 -) [-6] x . | [ff >] x - x x [pp]', 'w', False, True)
  AssertEquals('note 69 0 1.0 0.0>0.0 b0.0, hold 0 0 1.0 0.0>0.0 b0.0, note 72 0 1.0 0.0>0.0 b0.0 slur, hold 0 0 1.0 0.0>0.0 b0.0, ' +
    'hit 0 0 1.0 -6.0>-6.0 b0.0, rest 0 0 1.0 -6.0>-6.0 b0.0 | hit 0 0 1.0 7.0>1.5 b0.0, hold 0 0 1.0 1.5>-4.0 b0.0, ' +
    'hit 0 0 1.0 -4.0>-9.5 b0.0, hit 0 0 1.0 -9.5>-15.0 b0.0',
    PatternText(SynthParseSteps('(A4 - C5 -) [-6] x . | [ff >] x - x x [pp]', False, True)));
  // patterns.parse_steps('[glide=0.2] (A4 B4) [default] C5', 'w', False, True)
  AssertEquals('note 69 0 1.0 0.0>0.0 b0.0 [glide=0.2], note 71 0 1.0 0.0>0.0 b0.0 slur, note 72 0 1.0 0.0>0.0 b0.0 [default]',
    PatternText(SynthParseSteps('[glide=0.2] (A4 B4) [default] C5', False, True)));
end;

procedure TTestNeuralSynthScore.TestStepRefusals;
  procedure Check(const Text: string; Expressive: boolean; const Expected: string);
  var
    Message: string;
  begin
    Message := '';
    try
      SynthParseSteps(Text, False, Expressive);
    except
      on E: ESynthNotation do Message := E.Message;
    end;
    AssertEquals(Text, Expected, Message);
  end;
begin
  // patterns.parse_steps(text, 'w', False, expressive) refusals, without their place 'w: '.
  Check('x.a.', False, 'unknown symbol ''a'' at 3 in ''x.a.'' (notes start with a capital letter: A4, not a4); use x X o . - * ' +
    '1-9 (degrees), v1-v9 (voicing notes), notes like A4, + to play notes together, | between bars');
  Check('x . | | x', False, 'an empty bar in ''x . | | x'' (two ''|'' in a row, or one at an end)');
  Check('x+x', False, '''+'' at 2 in ''x+x'' must join two notes, degrees or voicing notes (e.g. v2+v3+v4, C4+E4)');
  Check('. -', False, '''-'' after ''.'' in ''. -'': a rest cannot be held (write ''.'' again)');
  Check('[p] x', False, '''[p]'' in ''[p] x'': marks and slurs belong to a track''s steps; here use x X o . - only');
  Check('(A4) x', True, 'the slur closed at 4 in ''(A4) x'' holds one note: a slur joins two or more notes, (A4 - C5 -)');
  Check('[p <] x x', True, 'the hairpin ''<'' has no end: write the level it reaches in a mark after it (e.g. [f]; it may stand ' +
    'at the very end) in ''[p <] x x''');
  Check('x x [p <] x [p]', True, 'the hairpin ''<'' grows, but it runs from -10 dB to [p] (-10 dB): write ''>'' or another level ' +
    'in ''x x [p <] x [p]''');
  Check('[ppp <] x [-45] x', True, '[-45]: a dynamic in dB is from -40 to +12 in ''[ppp <] x [-45] x''');
end;

procedure TTestNeuralSynthScore.TestAccentAndNames;
var
  Groups: TSynthIntegerArray;
  Hits: string;
  StepPos: integer;
begin
  // patterns.parse_accent('3+3+2', 'w') = (3, 3, 2); sorted(accent_steps((3, 3, 2), 16)) = [0, 3, 6, 8, 11, 14].
  Groups := SynthParseAccent('3+3+2');
  AssertEquals('3,3,2', IntegersText(Groups));
  Hits := '';
  for StepPos := 0 to 15 do
    if SynthAccented(Groups, 16, StepPos) then Hits := Hits + IntToStr(StepPos) + ' ';
  AssertEquals('0 3 6 8 11 14 ', Hits);
  // difflib.get_close_matches(word, the 27 instrument names, n=1, cutoff=0.6).
  AssertEquals('pad', SynthClosestName('pda', SynthInstrumentNames));
  AssertEquals('kick', SynthClosestName('kik', SynthInstrumentNames));
  AssertEquals('synth_bass', SynthClosestName('synthbass', SynthInstrumentNames));
  AssertEquals('soft_lead', SynthClosestName('softlead', SynthInstrumentNames));
  AssertEquals('glass', SynthClosestName('glas', SynthInstrumentNames));
  AssertEquals('violins', SynthClosestName('violin', SynthInstrumentNames));
  AssertEquals('hat', SynthClosestName('hats', SynthInstrumentNames));
  AssertEquals('', SynthClosestName('xyz', SynthInstrumentNames));
  // repr(value) for 0.1, 1e16, 1e-5, 123.0, 2.5e-7, 1234567.891, 0.0001, 1/3, 4.0.
  AssertEquals('0.1', SynthNumberText(0.1, True));
  AssertEquals('1e+16', SynthNumberText(1e16, True));
  AssertEquals('1e-05', SynthNumberText(1e-5, True));
  AssertEquals('123.0', SynthNumberText(123.0, True));
  AssertEquals('2.5e-07', SynthNumberText(2.5e-7, True));
  AssertEquals('1234567.891', SynthNumberText(1234567.891, True));
  AssertEquals('0.0001', SynthNumberText(0.0001, True));
  AssertEquals('0.3333333333333333', SynthNumberText(1 / 3, True));
  AssertEquals('4.0', SynthNumberText(4.0, True));
end;

const
  csEventScore =
    '{"key":"A minor","tempo":100,"time":"3/4","seed":5,"loop":true,"sections":[{"name":"a","bars":2,"progression":"i iv"},' +
    '{"name":"b","bars":2,"progression":[{"chord":"V7","bass":"E2"},"VI/3"],"chord_bars":0.6666666666666666}],' +
    '"tracks":{"lead":{"instrument":"soft_lead","steps":"[p <] (A4 - B4) C5 | [f] (D5 E5 -) [glide=0.3] F5",' +
    '"sections":{"b":{"steps":"- v1 v3'' | [mf >] 3 5, [pp] 7","settings":{"tone":3000}}}},' +
    '"bass":{"instrument":"synth_bass","steps":"x x'' 1+5 | X - o?","accent":"2+1","octave":2,"transpose":-12},' +
    '"pad":{"instrument":"pad","play":"chords","octave":3,"sections":{"b":{"instrument":"glass"}}},' +
    '"keys":{"instrument":"piano","steps":"* . * | v2+v4 * -","rest":"a"},' +
    '"drone":{"instrument":"pluck","steps":"- 1 1"},' +
    '"hat":{"instrument":"hat","steps":"x x X","sections":{"b":{"steps":"[sfz] x - [-3] o"}}}}}';
  // The rows of events.score_events(score_file.parse_music_score(csEventScore, ...)) as
  // tools/synth_fixture.py parsed_score writes them.
  csEventRows =
    '{"lead":[[0,43200,[69],-10.0,-3.0],[43200,21600,[71],-3.0,0.5,1.0,null,true],[64800,21600,[72],0.5,4.0],' +
    '[86400,21600,[74],4.0,4.0],[108000,43200,[76],4.0,4.0,1.0,null,true],[151200,50400,[77],4.0],[201600,28800,[76]],' +
    '[230400,28800,[96]],[259200,28800,[81],0.0,-7.5],[288000,28800,[71],-7.5,-15.0],[316800,28800,[86],-15.0,-15.0]],' +
    '"bass":[[0,28800,[33],0.0,0.0,1.5],[28800,28800,[45]],[57600,28800,[33,40],0.0,0.0,1.5],[86400,57600,[26],0.0,0.0,1.5],' +
    '[144000,28800,[26],0.0,0.0,0.5],[172800,28800,[28],0.0,0.0,1.5],[201600,28800,[40]],[230400,28800,[29,36],0.0,0.0,1.5],' +
    '[259200,57600,[33],0.0,0.0,1.5],[316800,28800,[28],0.0,0.0,0.5]],' +
    '"pad":[[0,86400,[57,60,64]],[86400,86400,[57,62,65]],[172800,57600,[56,59,62,64]],[230400,57600,[57,60,65]],' +
    '[288000,57600,[56,59,62,64]]],' +
    '"keys":[[172800,28800,[64,68,71,74]],[230400,28800,[65,69,72]],[259200,28800,[69,77]],[288000,57600,[64,68,71,74]]],' +
    '"drone":[[28800,28800,[69]],[57600,57600,[69]],[115200,28800,[62]],[144000,57600,[62]],[201600,28800,[64]],' +
    '[230400,57600,[65]],[288000,28800,[64]],[316800,57600,[64]]],' +
    '"hat":[[0,28800],[28800,28800],[57600,28800,[],0.0,0.0,1.5],[86400,28800],[115200,28800],[144000,28800,[],0.0,0.0,1.5],' +
    '[172800,57600,[],7.0],[230400,28800,[],-3.0,-3.0,0.5],[259200,57600,[],7.0],[316800,28800,[],-3.0,-3.0,0.5]]}';

procedure TTestNeuralSynthScore.TestEventsOfOneScore;
var
  Expected: TJSONData;
  Actual: TJSONObject;
begin
  Expected := GetJSON(csEventRows);
  Actual := EventsJson(SynthScoreNotes(SynthReadScore(csEventScore)));
  try
    AssertEquals('', Difference(Expected, Actual, 'events'));
  finally
    Actual.Free;
    Expected.Free;
  end;
end;

const
  csRefusalBase =
    '{"key": "A minor", "tempo": 100, "sections": [{"name": "a", "bars": 2, "progression": "i iv"}], ' +
    '"tracks": {"lead": {"instrument": "soft_lead", "steps": "A4 B4 C5 -"}, "beat": {"instrument": "kick", "steps": "x..."}}}';

// csRefusalBase with Old replaced by New (once).
function Variant(const Old, New: string): string;
begin
  TAssert.AssertTrue(Old, Pos(Old, csRefusalBase) > 0);
  Result := StringReplace(csRefusalBase, Old, New, []);
end;

procedure TTestNeuralSynthScore.TestRefusedScores;
const
  csOne = 'score: 1 problem in the score:' + LineEnding + '  - ';
  csLead = '"instrument": "soft_lead", "steps": "A4 B4 C5 -"';
begin
  AssertEquals('base', '', ProblemsOf(csRefusalBase));
  // score_file.parse_music_score(score, 'score') with each change; the message of its VidgenError.
  AssertEquals(csOne + 'key: key ''H minor'': write a note and a mode, e.g. ''A minor'', ''F# major'', ''Bb'', ''Em'', ''D dorian'' ' +
    '(modes: major, minor, dorian, phrygian, lydian, mixolydian)', ProblemsOf(Variant('"A minor"', '"H minor"')));
  AssertEquals(csOne + 'tracks.lead.steps: unknown symbol ''b'' at 4 in ''A4 b4'' (notes start with a capital letter: A4, not a4); ' +
    'use x X o . - * 1-9 (degrees), v1-v9 (voicing notes), notes like A4, + to play notes together, | between bars, [..] for marks ' +
    '(dynamics, settings) and ( ) for a slur', ProblemsOf(Variant('"A4 B4 C5 -"', '"A4 b4"')));
  AssertEquals(csOne + 'sections[0].bars: expected a whole number from 1 to 512, got 2.5', ProblemsOf(Variant('"bars": 2', '"bars": 2.5')));
  AssertEquals(csOne + 'tracks.lead.echo.feedbak: unknown key; did you mean ''feedback''? (allowed: delay, feedback, repeats, pingpong)',
    ProblemsOf(Variant('"steps": "A4 B4 C5 -"', '"steps": "A4 B4 C5 -", "echo": {"delay": 0.5, "feedbak": 0.3}')));
  AssertEquals(csOne + 'tracks.lead.reverb.size: 30 is out of range (0.2 to 8)',
    ProblemsOf(Variant('"steps": "A4 B4 C5 -"', '"steps": "A4 B4 C5 -", "reverb": {"size": 30}')));
  AssertEquals(csOne + 'tempoo: unknown key; did you mean ''tempo''? (allowed: version, title, description, key, tempo, time, seed, ' +
    'loop, bars, sections, progression, chord_bars, tracks, master)', ProblemsOf(Variant('"tempo"', '"tempoo": 3, "tempo"')));
  // A whole number written as 2.0 is a whole number (as in Python, 2.0 == 2).
  AssertEquals('bars 2.0', '', ProblemsOf(Variant('"bars": 2', '"bars": 2.0')));
  AssertEquals(csOne + 'tracks.lead.instrument: unknown instrument ''pianoo''; did you mean ''piano''? (instruments: kick, clap, ' +
    'hat, open_hat, gated_snare, snap, tick, boom, riser, pulsar, static, synth_bass, analog_bass, sub, pluck, fm_pluck, ' +
    'square_pluck, pizzicato, music_box, woodblock, bell, piano, soft_lead, trumpet, horn, low_brass, organ, violins, violas, ' +
    'cellos, double_basses, timpani, toms, taiko, bass_drum, frame_drum, snare_drum, cymbal, tam_tam, choir, pad, supersaw, ' +
    'saw_pad, glass)', ProblemsOf(Variant('"soft_lead"', '"pianoo"')));
  AssertEquals('instruments listed', 44, Length(SynthInstrumentNames));
  // The orchestral instruments: slurs of the strings, the organ's drawbars, the choir's soloist.
  AssertEquals('violins slur', '', ProblemsOf(Variant(csLead, '"instrument": "violins", "steps": "(A4 B4) C5 -"')));
  AssertEquals(csOne + 'tracks.lead.steps: violins slurs bowed notes only: a slur needs stroke sustain or tremolo, not spiccato',
    ProblemsOf(Variant(csLead, '"instrument": "violins", "settings": {"stroke": "spiccato"}, "steps": "(A4 B4) C5 -"')));
  AssertEquals(csOne + 'tracks.lead.steps: violins slurs bowed notes only: a slur needs stroke sustain or tremolo, not pizzicato',
    ProblemsOf(Variant(csLead, '"instrument": "violins", "steps": "[stroke=pizzicato] (A4 B4) C5 -"')));
  AssertEquals(csOne + 'tracks.lead.steps: timpani cannot slur (the notes in parentheses): soft_lead, trumpet, horn, low_brass, ' +
    'violins, violas, cellos, double_basses, choir can; write the notes without ( )',
    ProblemsOf(Variant(csLead, '"instrument": "timpani", "steps": "(A2 D3) A2 -"')));
  AssertEquals(csOne + 'tracks.lead.settings.drawbars: expected nine drawbar digits 0 to 8 in quotes, e.g. "00 8400 000" (16'', ' +
    '5 1/3'', 8'', 4'', 2 2/3'', 2'', 1 3/5'', 1 1/3'', 1''), or 0 for the registration''s own, got ''90 8400 000''',
    ProblemsOf(Variant(csLead, '"instrument": "organ", "settings": {"drawbars": "90 8400 000"}, "steps": "A4 B4 C5 -"')));
  AssertEquals(csOne + 'tracks.lead.settings.drawbars: expected nine drawbar digits 0 to 8 in quotes, e.g. "00 8400 000" (16'', ' +
    '5 1/3'', 8'', 4'', 2 2/3'', 2'', 1 3/5'', 1 1/3'', 1''), or 0 for the registration''s own, got 8400000 (write the digits as text: ' +
    '"drawbars": "888000000")',
    ProblemsOf(Variant(csLead, '"instrument": "organ", "settings": {"drawbars": 8400000}, "steps": "A4 B4 C5 -"')));
  // Deliberately unlike the original (which reads it as a number and refuses it): the digits of a mark.
  AssertEquals('drawbars in a mark', '',
    ProblemsOf(Variant(csLead, '"instrument": "organ", "steps": "[drawbars=008400000] A4 B4 [drawbars=888000000] C5 -"')));
  AssertEquals(csOne + 'tracks.lead.steps [drawbars=8400]: expected nine drawbar digits 0 to 8 in quotes, e.g. "00 8400 000" ' +
    '(16'', 5 1/3'', 8'', 4'', 2 2/3'', 2'', 1 3/5'', 1 1/3'', 1''), or 0 for the registration''s own, got ''8400''',
    ProblemsOf(Variant(csLead, '"instrument": "organ", "steps": "[drawbars=8400] A4 B4 C5 -"')));
  AssertEquals('drawbars in quotes', '',
    ProblemsOf(Variant(csLead, '"instrument": "organ", "settings": {"drawbars": "00 8400 000"}, "steps": "A4 B4 C5 -"')));
  AssertEquals(csOne + 'tracks.lead.settings.soloist: expected true or false, got ''maybe''',
    ProblemsOf(Variant(csLead, '"instrument": "choir", "settings": {"soloist": "maybe"}, "steps": "A4 B4 C5 -"')));
  AssertEquals(csOne + 'tracks.lead.settings.soloist: expected true or false, got 2',
    ProblemsOf(Variant(csLead, '"instrument": "choir", "settings": {"soloist": 2}, "steps": "A4 B4 C5 -"')));
  AssertEquals('soloist Yes', '', ProblemsOf(Variant(csLead, '"instrument": "choir", "settings": {"soloist": "Yes"}, "steps": "A4 B4 C5 -"')));
  // The choir's vowels are choices of two settings (vowel, morph): listed once.
  AssertEquals(csOne + 'tracks.lead.steps: [lu]: unknown mark; a mark holds a dynamic (ppp, pp, p, mp, mf, f, ff, fff, ' +
    'dB like -6, < and >, fp, sfz), a setting of choir (name=value; or ooh, aah, eeh, mm, oh, ee, mixed, men, women, ' +
    'basses, tenors, altos, sopranos, none, vowel, la, lo, loo, le, lee, na, no, noo, ne, nee, ma, mo, moo, me, mee, da, ' +
    'do, doo, de, dee, mm-ah, mm-oh, mm-oo, ah-oh, oo-ah, oh-ah, ah-ee) or default',
    ProblemsOf(Variant(csLead, '"instrument": "choir", "steps": "A4[lu] B4 C5 -"')));
  AssertEquals(csOne + 'line 1, column 34: the key ''tempo'' is written twice in one object; write each key once (keep the value you mean)',
    ProblemsOf(Variant('"tempo": 100', '"tempo": 100, "tempo": 90')));
end;

// Variant with two replacements.
function Variant2(const Old1, New1, Old2, New2: string): string;
begin
  Result := Variant(Old1, New1);
  TAssert.AssertTrue(Old2, Pos(Old2, Result) > 0);
  Result := StringReplace(Result, Old2, New2, []);
end;

procedure TTestNeuralSynthScore.TestRefusedScoreTexts;
const
  csOne = 'score: 1 problem in the score:' + LineEnding + '  - ';
  csMissing = 'no-such-folder' + DirectorySeparator + 'none.json';
var
  Message: string;
begin
  // Every fault in one list, in the order the reader meets them; a place inside a section's changes.
  AssertEquals('score: 4 problems in the score:' + LineEnding +
    '  - key: key ''H'': write a note and a mode, e.g. ''A minor'', ''F# major'', ''Bb'', ''Em'', ''D dorian'' (modes: major, ' +
    'minor, dorian, phrygian, lydian, mixolydian)' + LineEnding +
    '  - tempo: 500 is out of range (40 to 240)' + LineEnding +
    '  - tracks.beat.sections.a.steps: unknown symbol ''q'' at 1 in ''q''; use x X o . - * 1-9 (degrees), v1-v9 (voicing notes), ' +
    'notes like A4, + to play notes together, | between bars, [..] for marks (dynamics, settings) and ( ) for a slur' + LineEnding +
    '  - tracks.beat.sections.a.octave: kick has no pitch',
    ProblemsOf(StringReplace(Variant2('"A minor"', '"H"', '"tempo": 100', '"tempo": 500'), '"steps": "x..."',
    '"steps": "x...", "sections": {"a": {"steps": "q", "octave": 2}}', [])));
  AssertEquals(csOne + 'line 1, column 33: not valid JSON: expected a key in double quotes',
    ProblemsOf(Variant('"tempo": 100,', '"tempo": 100,,')));
  AssertEquals(csOne + 'score: the file is empty', ProblemsOf(''));
  AssertEquals(csOne + 'score: the file is empty', ProblemsOf(' ' + LineEnding + #9));
  AssertEquals(csOne + 'score: the file is empty', ProblemsOf('null'));
  AssertEquals('score: 6 problems in the score:' + LineEnding +
    '  - score: expected a mapping of score settings (version, title, description, key, tempo, time, seed, loop, bars, sections, ' +
    'progression, chord_bars, tracks, master), got a list' + LineEnding +
    '  - key: missing (e.g. "key": "A minor")' + LineEnding +
    '  - tempo: missing (quarter notes per minute, e.g. "tempo": 112)' + LineEnding +
    '  - tracks: missing' + LineEnding +
    '  - bars: missing: give the length in bars ("bars": 16) or a list of sections ("sections": [{"name": "intro", "bars": 4}, ...])' +
    LineEnding + '  - tracks: a score needs at least one track', ProblemsOf('[1, 2]'));
  // The groups add up to 2^32: a 32-bit sum wrapped to 0 (a division by zero) before.
  AssertEquals(csOne + 'tracks.beat.accent: groups 999999999+999999999+999999999+999999999+294967300 (4294967296 steps) do not ' +
    'fill bar 1 of the steps (4 steps) a whole number of times',
    ProblemsOf(Variant('"steps": "x..."', '"steps": "x...", "accent": "999999999+999999999+999999999+999999999+294967300"')));
  Message := ProblemsOf(Variant('"A4 B4 C5 -"', '"[+1' + StringOfChar('0', 320) + '] A4"'));
  AssertTrue(Message, Pos(csOne + 'tracks.lead.steps: [+10000', Message) = 1);
  AssertTrue(Message, Pos(']: a dynamic in dB is from -40 to +12 in ', Message) > 0);
  // Numbers beyond Double are inf, as Python reads them, and each place refuses inf.
  AssertEquals(csOne + 'tempo: inf is out of range (40 to 240)', ProblemsOf(Variant('"tempo": 100', '"tempo": 1e400')));
  AssertEquals(csOne + 'sections[0].bars: expected a whole number from 1 to 512, got inf',
    ProblemsOf(Variant('"bars": 2', '"bars": 1e5000')));
  AssertEquals(csOne + 'seed: 100000000000000000000 is out of range (0 to 2147483647)',
    ProblemsOf(Variant('"tempo": 100', '"tempo": 100, "seed": 100000000000000000000')));
  AssertEquals(csOne + 'tracks.beat.steps [decay=1e400]: inf is out of range (0.05 to 1.5)',
    ProblemsOf(Variant2('"steps": "x..."', '"steps": "[decay=1e400] x"', '"instrument": "kick"', '"instrument": "pluck"')));
  AssertEquals(csOne + 'tracks.beat.steps: [click=.]: expected a number from 0 to 0.3 for click, got ''.''',
    ProblemsOf(Variant('"steps": "x..."', '"steps": "[click=.] x"')));
  // null is no progression (the original fails on it later; its chord notes would vanish).
  AssertEquals(csOne + 'sections[0].progression: expected chords, e.g. "i VI III VII" or ["Am", "F", "C", "G"] (Roman numerals of the ' +
    'key or chord names)', ProblemsOf(Variant('"progression": "i iv"', '"progression": null')));
  AssertEquals(csOne + 'line 1, column 74: lists and objects nested more than 32 deep; a score nests at most 7 (a point of a ' +
    'curve in a section''s changes)', ProblemsOf(Variant('"tempo": 100', '"tempo": 100, "title": ' + StringOfChar('[', 40) +
    StringOfChar(']', 40))));
  // About 10^5 nested lists ended the process inside fpjson before.
  AssertTrue(Pos('lists and objects nested more than 32 deep', ProblemsOf(StringOfChar('[', 100000))) > 0);
  AssertEquals(csOne + 'score: the text is longer than 4194304 bytes, the most a score may hold (the longest example holds about ' +
    '48000)', ProblemsOf(Variant('"tempo": 100', '"tempo": 100, "title": "' + StringOfChar('a', 4194304) + '"')));
  AssertEquals(csOne + 'line 1, column 34: a key of 256 bytes; a key is at most 255 bytes (255 letters a-z): write a shorter one',
    ProblemsOf(Variant('"tempo": 100', '"tempo": 100, "' + StringOfChar('k', 256) + '": 1')));
  AssertEquals(csOne + 'line 1, column 34: the key ''tempo'' is written twice in one object; write each key once (keep the value ' +
    'you mean)', ProblemsOf(Variant('"tempo": 100', '"tempo": 100, "\u0074empo": 90')));
  AssertEquals(csOne + 'line 1, column 15: the text is not UTF-8 (save the score as UTF-8)',
    ProblemsOf(Variant('"A minor"', '"A min' + #$E9 + '"')));
  Message := '';
  try
    SynthLoadScore(csMissing);
  except
    on E: ESynthScoreProblems do Message := E.Message;
  end;
  AssertEquals(csMissing + ': 1 problem in the score:' + LineEnding + '  - file: there is no score file ''' + csMissing + '''', Message);
end;

procedure TTestNeuralSynthScore.TestUnicodeText;
const
  csNoBreakSpace = #$C2#$A0;
  csIdeographicSpace = #$E3#$80#$80;
var
  Score: TSynthScore;
begin
  // A no-break space and an ideographic space split as Python's split() does; \u escapes give UTF-8.
  Score := SynthReadScore(Variant2('"i iv"', '"vii\u00b0\u00a0i"', '"A4 B4 C5 -"',
    '"A4' + csNoBreakSpace + 'B4' + csIdeographicSpace + 'C5 -"'));
  AssertEquals(2, Length(Score.Sections[0].Chords));
  AssertEquals('G' + #$C2#$B0, Score.Sections[0].Chords[0].Chord.Name);
  AssertEquals('Am', Score.Sections[0].Chords[1].Chord.Name);
  AssertEquals(4, Length(Score.Tracks[0].Parts[0].Steps[0]));
  // A refusal quotes the whole character and counts characters.
  AssertEquals('score: 1 problem in the score:' + LineEnding + '  - tracks.lead.steps: unknown symbol ''' + #$C3#$A9 +
    ''' at 4 in ''A4 ' + #$C3#$A9 + ' C5''; use x X o . - * 1-9 (degrees), v1-v9 (voicing notes), notes like A4, + to play ' +
    'notes together, | between bars, [..] for marks (dynamics, settings) and ( ) for a slur',
    ProblemsOf(Variant('"A4 B4 C5 -"', '"A4 ' + #$C3#$A9 + ' C5"')));
end;

initialization
  RegisterTest(TTestNeuralSynthScore);
end.
