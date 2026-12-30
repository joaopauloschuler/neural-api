unit TestNeuralSynthEdit;
(*
Tests for neuralsynthedit (the Synth studio's score outline and edit operations)
against tests/fixtures/synth/edit.json, made by tools/synth_edit_fixture.py from the
Python original (song.py, inspector.py, edits.py, app.py _apply_ops): the outline of
the 17 templates, the Roman numeral of every chord, the first pattern of every
instrument, the patch catalogue's units and scales, and 87 edit cases (each result
equal as parsed JSON, labels, notes, refusals and the places of a result's problems).
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Math, fpcunit, testregistry, fpjson, jsonparser, sha1,
  neuralsynththeory, neuralsynthinstruments, neuralsynthscore, neuralsynthcatalogue, neuralsynthedit, SynthMeasures;

type
  TTestNeuralSynthEdit = class(TTestCase)
  private
    FFixture: TJSONObject;
  protected
    procedure SetUp; override;
    procedure TearDown; override;
  published
    // describe_score of the 17 templates (without the tracks as written).
    procedure TestTemplateOutlines;
    // roman_numeral of every chord slot of every template's sections.
    procedure TestRomanNumerals;
    // default_steps of every instrument in 4/4, 3/4 and 6/8.
    procedure TestDefaultSteps;
    // studio_catalog: order, kinds, ranges, units, scales, integers.
    procedure TestPatchCatalogue;
    // The 87 cases: results, labels, notes, refusals, problems of a result.
    procedure TestEditCases;
    // A template written again reads as the same bytes; rename keeps the key's place.
    procedure TestLayoutAndKeyOrder;
    // The outline's tracks as written (spec, settings, volume, pan) and the JSON fields.
    procedure TestOutlineTrackFields;
    // Integers beyond Int64 and QWord kept as their digits; op arguments of any size as Python's int.
    procedure TestLargeIntegers;
    // SynthRoundedJSON equals Python's round: named halves and near-halves, 3000 doubles of the fixture.
    procedure TestRounding;
    // Path ops on a score that does not read; whole floats, -0.0, inf, long keys, too many ops.
    procedure TestValuesAsWritten;
  end;

// '' when Actual equals Expected (numbers within a relative 1e-9), else the first difference's place.
function SynthJSONDifference(Expected, Actual: TJSONData; const Place: string): string;

implementation

const
  csRelative = 1e-9;

function FixtureText(const Relative: string): string;
var
  Source: TFileStream;
begin
  Source := TFileStream.Create(SynthFixturePath(Relative), fmOpenRead or fmShareDenyWrite);
  try
    SetLength(Result, Source.Size);
    if Result <> '' then Source.ReadBuffer(Result[1], Length(Result));
  finally
    Source.Free;
  end;
end;

function FileText(const FileName: string): string;
var
  Source: TFileStream;
begin
  Source := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
  try
    SetLength(Result, Source.Size);
    if Result <> '' then Source.ReadBuffer(Result[1], Length(Result));
  finally
    Source.Free;
  end;
end;

function TemplateText(const Name: string): string;
begin
  // git's autocrlf smudges the fixture files to CRLF on Windows checkout, but
  // the stored content (and SynthScoreJSONText's output) is LF. Normalize so
  // the round-trip comparison tests the JSON, not the checkout's line endings.
  Result := StringReplace(FileText(SynthScorePath('beds/' + Name + '.json')), sLineBreak, #10,
    [rfReplaceAll]);
end;

function Bytes(Data: TJSONData): string;
begin
  Result := SynthJSONBytes(Data.AsString);
end;

function SynthJSONDifference(Expected, Actual: TJSONData; const Place: string): string;
var
  ItemPos: integer;
  Name: string;
  Scale: Double;
begin
  Result := '';
  if (Expected = nil) or (Actual = nil) then
  begin
    if (Expected = nil) <> (Actual = nil) then Result := Place + ': one side is missing';
    Exit;
  end;
  if Expected.JSONType <> Actual.JSONType then
    Exit(Place + ': expected ' + Expected.AsJSON + ', got ' + Actual.AsJSON);
  case Expected.JSONType of
    jtNumber:
      begin
        Scale := Max(1.0, Abs(Expected.AsFloat));
        if Abs(Expected.AsFloat - Actual.AsFloat) > csRelative * Scale then
          Result := Place + ': expected ' + FloatToStr(Expected.AsFloat) + ', got ' + FloatToStr(Actual.AsFloat);
      end;
    jtString:
      if Bytes(Expected) <> Bytes(Actual) then
        Result := Place + ': expected "' + Bytes(Expected) + '", got "' + Bytes(Actual) + '"';
    jtBoolean:
      if Expected.AsBoolean <> Actual.AsBoolean then Result := Place + ': expected ' + Expected.AsJSON;
    jtArray:
      begin
        if Expected.Count <> Actual.Count then
          Exit(Place + ': expected ' + IntToStr(Expected.Count) + ' items, got ' + IntToStr(Actual.Count));
        for ItemPos := 0 to Expected.Count - 1 do
        begin
          Result := SynthJSONDifference(Expected.Items[ItemPos], Actual.Items[ItemPos], Place + '[' + IntToStr(ItemPos) + ']');
          if Result <> '' then Exit;
        end;
      end;
    jtObject:
      begin
        if Expected.Count <> Actual.Count then
          Exit(Place + ': expected the keys ' + TJSONObject(Expected).AsJSON + ', got ' + IntToStr(Actual.Count) + ' keys');
        for ItemPos := 0 to Expected.Count - 1 do
        begin
          Name := TJSONObject(Expected).Names[ItemPos];
          Result := SynthJSONDifference(Expected.Items[ItemPos], TJSONObject(Actual).Find(Name), Place + '.' + Name);
          if Result <> '' then Exit;
        end;
      end;
  end;
end;

function TextsOf(Items: TJSONArray): TStringArray;
var
  ItemPos: integer;
begin
  Result := nil;
  SetLength(Result, Items.Count);
  for ItemPos := 0 to Items.Count - 1 do Result[ItemPos] := Bytes(Items.Items[ItemPos]);
end;

function Joined(const Items: TStringArray): string;
var
  ItemPos: integer;
begin
  Result := '';
  for ItemPos := 0 to High(Items) do
  begin
    if ItemPos > 0 then Result := Result + ' | ';
    Result := Result + Items[ItemPos];
  end;
end;

procedure TTestNeuralSynthEdit.SetUp;
begin
  FFixture := TJSONObject(SynthParseScoreJSON(FixtureText('edit.json'), 'edit.json'));
end;

procedure TTestNeuralSynthEdit.TearDown;
begin
  FreeAndNil(FFixture);
end;

procedure TTestNeuralSynthEdit.TestTemplateOutlines;
var
  Outlines: TJSONObject;
  TemplatePos, TrackPos: integer;
  Name, Text, Found: string;
  Score: TSynthScore;
  Data: TJSONData;
  Ours: TJSONObject;
  Tracks: TJSONArray;
begin
  Outlines := FFixture.Objects['outlines'];
  AssertEquals('templates', 17, Outlines.Count);
  for TemplatePos := 0 to Outlines.Count - 1 do
  begin
    Name := Outlines.Names[TemplatePos];
    Text := TemplateText(Name);
    Score := SynthReadScore(Text, Name);
    Data := SynthParseScoreJSON(Text, Name);
    try
      Ours := SynthScoreOutlineJSON(SynthScoreOutline(Score, TJSONObject(Data)));
    finally
      Data.Free;
    end;
    try
      Tracks := Ours.Arrays['tracks'];
      for TrackPos := 0 to Tracks.Count - 1 do
      begin
        Tracks.Objects[TrackPos].Delete('spec');
        Tracks.Objects[TrackPos].Delete('settings');
      end;
      Found := SynthJSONDifference(Outlines.Items[TemplatePos], Ours, Name);
      AssertEquals('outline of ' + Name, '', Found);
    finally
      Ours.Free;
    end;
  end;
end;

procedure TTestNeuralSynthEdit.TestRomanNumerals;
var
  Numerals: TJSONObject;
  TemplatePos, SectionPos, ChordPos, Count: integer;
  Name: string;
  Score: TSynthScore;
  Expected: TJSONArray;
begin
  Numerals := FFixture.Objects['numerals'];
  Count := 0;
  for TemplatePos := 0 to Numerals.Count - 1 do
  begin
    Name := Numerals.Names[TemplatePos];
    Score := SynthReadScore(TemplateText(Name), Name);
    AssertEquals(Name + ' sections', Numerals.Items[TemplatePos].Count, Length(Score.Sections));
    for SectionPos := 0 to High(Score.Sections) do
    begin
      Expected := TJSONArray(Numerals.Items[TemplatePos].Items[SectionPos]);
      AssertEquals(Name + ' chords', Expected.Count, Length(Score.Sections[SectionPos].Chords));
      for ChordPos := 0 to High(Score.Sections[SectionPos].Chords) do
      begin
        AssertEquals(Name + ' ' + Score.Sections[SectionPos].Chords[ChordPos].Chord.Name, Bytes(Expected.Items[ChordPos]),
          SynthRomanNumeral(Score.Sections[SectionPos].Chords[ChordPos].Chord, Score.Sections[SectionPos].Key));
        Inc(Count);
      end;
    end;
  end;
  AssertTrue('more than 100 chords', Count > 100);
end;

procedure TTestNeuralSynthEdit.TestDefaultSteps;
var
  Steps, ForTime: TJSONObject;
  TimePos, InstrumentPos, SlashPos: integer;
  TimeText, Expected: string;
begin
  Steps := FFixture.Objects['steps'];
  for TimePos := 0 to Steps.Count - 1 do
  begin
    TimeText := Steps.Names[TimePos];
    SlashPos := Pos('/', TimeText);
    ForTime := TJSONObject(Steps.Items[TimePos]);
    AssertEquals('instruments', SynthInstrumentCount, ForTime.Count);
    for InstrumentPos := 0 to ForTime.Count - 1 do
    begin
      if ForTime.Items[InstrumentPos].JSONType = jtNull then Expected := '' else Expected := Bytes(ForTime.Items[InstrumentPos]);
      AssertEquals(TimeText + ' ' + ForTime.Names[InstrumentPos], Expected,
        SynthDefaultSteps(SynthInstrumentNamed(ForTime.Names[InstrumentPos]), StrToInt(Copy(TimeText, 1, SlashPos - 1)),
        StrToInt(Copy(TimeText, SlashPos + 1, MaxInt))));
    end;
  end;
end;

procedure TTestNeuralSynthEdit.TestPatchCatalogue;
var
  Expected: TJSONObject;
  Ours, Item, Settings, Fields, Field: TJSONObject;
  CompactItem, Row: TJSONData;
  ItemPos, SettingPos: integer;
  Built: TJSONObject;
  List: TJSONArray;
  Found: string;
begin
  Expected := FFixture.Objects['patches'];
  Ours := SynthStudioCatalogJSON;
  Built := TJSONObject.Create;
  try
    // The fixture's compact form of the catalogue, built from ours.
    List := TJSONArray.Create;
    Built.Add('instruments', List);
    for ItemPos := 0 to Ours.Arrays['instruments'].Count - 1 do
    begin
      Item := Ours.Arrays['instruments'].Objects[ItemPos];
      Settings := TJSONObject.Create;
      for SettingPos := 0 to Item.Objects['settings'].Count - 1 do
      begin
        Field := TJSONObject(Item.Objects['settings'].Items[SettingPos]);
        Row := TJSONArray.Create([Field.Elements['default'].Clone, Field.Elements['low'].Clone,
          Field.Elements['high'].Clone, Field.Get('unit', ''), Field.Get('scale', ''), Field.Get('integer', False)]);
        if Field.Find('choices') <> nil then TJSONArray(Row).Add(Field.Find('choices').Clone);
        Settings.Add(Item.Objects['settings'].Names[SettingPos], Row);
      end;
      CompactItem := TJSONObject.Create(['name', Item.Get('name', ''), 'group', Item.Get('group', ''), 'kind',
        Item.Get('kind', ''), 'octave', Item.Elements['octave'].Clone]);
      if Item.Find('range') <> nil then TJSONObject(CompactItem).Add('range', Item.Find('range').Clone)
      else TJSONObject(CompactItem).Add('range', TJSONNull.Create);
      TJSONObject(CompactItem).Add('dynamics', Item.Find('dynamics') <> nil);
      TJSONObject(CompactItem).Add('slurs', Item.Find('slurs') <> nil);
      TJSONObject(CompactItem).Add('settings', Settings);
      List.Add(CompactItem);
    end;
    List := TJSONArray.Create;
    Built.Add('effects', List);
    for ItemPos := 0 to Ours.Arrays['effects'].Count - 1 do
    begin
      Item := Ours.Arrays['effects'].Objects[ItemPos];
      Fields := TJSONObject.Create;
      for SettingPos := 0 to Item.Objects['fields'].Count - 1 do
      begin
        Field := TJSONObject(Item.Objects['fields'].Items[SettingPos]);
        Row := TJSONArray.Create([Field.Elements['default'].Clone, Field.Elements['low'].Clone,
          Field.Elements['high'].Clone]);
        if Field.Find('unit') <> nil then
        begin
          TJSONArray(Row).Add(Field.Get('unit', ''));
          TJSONArray(Row).Add(Field.Get('scale', ''));
          TJSONArray(Row).Add(Field.Get('integer', False));
        end
        else
        begin
          TJSONArray(Row).Add(TJSONNull.Create);
          TJSONArray(Row).Add(TJSONNull.Create);
          TJSONArray(Row).Add(TJSONNull.Create);
        end;
        Fields.Add(Item.Objects['fields'].Names[SettingPos], Row);
      end;
      List.Add(TJSONObject.Create(['name', Item.Get('name', ''), 'fields', Fields]));
    end;
    Found := SynthJSONDifference(Expected, Built, 'patches');
    AssertEquals('patch catalogue', '', Found);
    // Every instrument also carries its words, plays and level, as patch_catalog.
    Item := Ours.Arrays['instruments'].Objects[0];
    AssertTrue('plays words', Item.Get('plays', '') <> '');
    AssertTrue('level', Item.Find('level') is TJSONNumber);
  finally
    Built.Free;
    Ours.Free;
  end;
end;

procedure TTestNeuralSynthEdit.TestEditCases;
var
  Cases, Ops: TJSONArray;
  Scores, CaseItem: TJSONObject;
  CasePos, ProblemPos: integer;
  Name, Text, What, Expected: string;
  Edited: TSynthEditResult;
  IsRefused, IsRead: boolean;
  Places, Wanted: TStringList;
  Problems: ESynthScoreProblems;
begin
  Cases := FFixture.Arrays['cases'];
  Scores := FFixture.Objects['scores'];
  AssertTrue('cases', Cases.Count >= 80);
  for CasePos := 0 to Cases.Count - 1 do
  begin
    CaseItem := Cases.Objects[CasePos];
    Name := CaseItem.Get('score', '');
    if Scores.Find(Name) <> nil then Text := Bytes(Scores.Elements[Name]) else Text := TemplateText(Name);
    Ops := CaseItem.Arrays['ops'];
    What := 'case ' + IntToStr(CasePos) + ' (' + Name + ' ' + Copy(Ops.AsJSON, 1, 120) + ')';
    IsRefused := False;
    try
      Edited := SynthApplyEdits(Text, Ops);
    except
      on E: ESynthEditRefused do
      begin
        IsRefused := True;
        AssertTrue(What + ' refused: ' + E.Message, CaseItem.Find('error') <> nil);
        AssertEquals(What, Bytes(CaseItem.Elements['error']), E.Message);
      end;
    end;
    if IsRefused then Continue;
    if CaseItem.Find('error') <> nil then Fail(What + ': not refused; expected ' + Bytes(CaseItem.Elements['error']));
    AssertEquals(What + ' labels', Joined(TextsOf(CaseItem.Arrays['labels'])), Joined(Edited.Labels));
    AssertEquals(What + ' notes', Joined(TextsOf(CaseItem.Arrays['notes'])), Joined(Edited.Notes));
    if CaseItem.Find('result') <> nil then
      Expected := SynthScoreJSONText(CaseItem.Elements['result']) + #10
    else
      Expected := '';
    if Expected <> '' then AssertEquals(What + ' result', Expected, Edited.Text)
    else AssertEquals(What + ' result', CaseItem.Get('result_sha1', ''), LowerCase(SHA1Print(SHA1String(Edited.Text))));
    Places := TStringList.Create;
    Wanted := TStringList.Create;
    try
      Places.Sorted := True;
      Places.Duplicates := dupIgnore;
      Wanted.Sorted := True;
      Wanted.Duplicates := dupIgnore;
      for ProblemPos := 0 to CaseItem.Arrays['problem_places'].Count - 1 do
        Wanted.Add(Bytes(CaseItem.Arrays['problem_places'].Items[ProblemPos]));
      IsRead := True;
      try
        SynthReadScore(Edited.Text);
      except
        on E: ESynthScoreProblems do
        begin
          IsRead := False;
          Problems := E;
          for ProblemPos := 0 to High(Problems.Places) do Places.Add(Problems.Places[ProblemPos]);
        end;
      end;
      AssertEquals(What + ' reads', Wanted.Count = 0, IsRead);
      AssertEquals(What + ' problem places', Wanted.CommaText, Places.CommaText);
    finally
      Places.Free;
      Wanted.Free;
    end;
  end;
end;

procedure TTestNeuralSynthEdit.TestLayoutAndKeyOrder;
var
  Names: TStringArray;
  NamePos: integer;
  Text: string;
  Data: TJSONData;
  Ops: TJSONArray;
  Edited: TSynthEditResult;
  Tracks: TJSONObject;
begin
  Names := SynthTemplateNames(ExtractFileDir(SynthScorePath('beds/momentum.json')));
  AssertEquals('templates', 17, Length(Names));
  for NamePos := 0 to High(Names) do
  begin
    Text := TemplateText(Names[NamePos]);
    Data := SynthParseScoreJSON(Text);
    try
      AssertEquals(Names[NamePos] + ' written again', Text, SynthScoreJSONText(Data) + #10);
    finally
      Data.Free;
    end;
  end;
  // A renamed track keeps its place in the mix; a new key goes last; an edit back is the same JSON.
  Text := TemplateText('momentum');
  Ops := TJSONArray(SynthParseScoreJSON('[{"op": "rename", "path": "tracks.kick", "to": "thump"}, ' +
    '{"op": "set", "path": "tracks.thump.pan", "value": 0.25}]'));
  try
    Edited := SynthApplyEdits(Text, Ops);
  finally
    Ops.Free;
  end;
  Data := SynthParseScoreJSON(Edited.Text);
  try
    Tracks := TJSONObject(Data).Objects['tracks'];
    AssertEquals('second track', 'thump', Tracks.Names[1]);
    AssertEquals('pan last', 'pan', TJSONObject(Tracks.Items[1]).Names[TJSONObject(Tracks.Items[1]).Count - 1]);
  finally
    Data.Free;
  end;
  AssertFalse('changed', SynthSameScoreJSON(Text, Edited.Text));
  Ops := TJSONArray(SynthParseScoreJSON('[{"op": "unset", "path": "tracks.thump.pan"}, ' +
    '{"op": "rename", "path": "tracks.thump", "to": "kick"}]'));
  try
    Edited := SynthApplyEdits(Edited.Text, Ops);
  finally
    Ops.Free;
  end;
  AssertEquals('back to the template', Text, Edited.Text);
  AssertTrue('same JSON in another layout', SynthSameScoreJSON('{"a": [1, 2]}', '{' + #10 + ' "a" : [1,2]}'));
  AssertEquals('label', 'tempo 100; ' + 'a', SynthEditLabel('', TStringArray.Create('tempo 100', 'a')));
end;

procedure TTestNeuralSynthEdit.TestOutlineTrackFields;
var
  Text: string;
  Outline: TJSONObject;
  Track: TJSONObject;
  TrackPos, Checked: integer;
begin
  Checked := 0;
  Text := Bytes(FFixture.Objects['scores'].Elements['inspector']);
  Outline := SynthScoreTextOutlineJSON(Text);
  try
    for TrackPos := 0 to Outline.Arrays['tracks'].Count - 1 do
    begin
      Track := Outline.Arrays['tracks'].Objects[TrackPos];
      if Track.Get('name', '') = 'pad' then
      begin
        AssertEquals('pad steps', 'chords', Track.Get('steps', ''));
        AssertEquals('pad settings', 2, Track.Objects['settings'].Count);
        AssertEquals('pad tone', 2600, Track.Objects['settings'].Get('tone', 0));
        AssertEquals('pad air', 0.3, Track.Objects['settings'].Get('air', 0.0), csRelative);
        AssertEquals('pad spec sections', '{ "b" : { "settings" : { "tone" : 1800 }, "lowpass" : 900 } }',
          Track.Objects['spec'].Objects['sections'].AsJSON);
        AssertTrue('pad levels null', Track.Objects['levels'].Items[0].JSONType = jtNull);
        Inc(Checked);
      end;
      if Track.Get('name', '') = 'arp' then
      begin
        AssertEquals('arp volume', 0, Track.Get('volume', -1));
        AssertEquals('arp spec octave', 3, Track.Objects['spec'].Get('octave', 0));
        Inc(Checked);
      end;
    end;
  finally
    Outline.Free;
  end;
  AssertEquals('tracks pad and arp checked', 2, Checked);
end;

// SynthApplyEdits of Ops (JSON text read by the score reader, or by fpjson when IsFPJSON) on Text.
function Edited(const Text, OpsText: string; IsFPJSON: boolean = False): TSynthEditResult;
var
  Ops: TJSONData;
begin
  if IsFPJSON then Ops := GetJSON(OpsText) else Ops := SynthParseScoreJSON(OpsText);
  try
    Result := SynthApplyEdits(Text, TJSONArray(Ops));
  finally
    Ops.Free;
  end;
end;

// The refusal of Ops on Text ('' when none).
function Refusal(const Text, OpsText: string; IsFPJSON: boolean = False): string;
begin
  Result := '';
  try
    Edited(Text, OpsText, IsFPJSON);
  except
    on E: ESynthEditRefused do Result := E.Message;
  end;
end;

// The first problem of a text that does not read, as "place: sentence" ('' when it reads).
function FirstProblem(const Text: string): string;
begin
  Result := '';
  try
    SynthReadScore(Text);
  except
    on E: ESynthScoreProblems do Result := E.Problems[0];
  end;
end;

procedure TTestNeuralSynthEdit.TestLargeIntegers;
var
  Song, Text: string;
  Long, Copied: TJSONData;
  Sections: TJSONArray;
  Data: TJSONData;
begin
  Song := Bytes(FFixture.Objects['scores'].Elements['song']);
  // A copy keeps the digits (fpjson's own Clone of a float would lose them).
  Long := SynthParseScoreJSON('[100000000000000000000]');
  try
    Copied := Long.Items[0].Clone;
    try
      AssertEquals('clone digits', '100000000000000000000', SynthCompactJSONText(Copied));
    finally
      Copied.Free;
    end;
  finally
    Long.Free;
  end;
  // Through set (beyond Int64, and a QWord from fpjson), insert and the reader's refusal, as the original.
  Text := Edited(Song, '[{"op": "set", "path": "tracks.kick.volume", "value": 100000000000000000000}]').Text;
  AssertTrue('long set written', Pos('"volume": 100000000000000000000', Text) > 0);
  AssertEquals('long set refused by the reader', 'tracks.kick.volume: 100000000000000000000 is out of range (-60 to 24)',
    FirstProblem(Text));
  Text := Edited(Song, '[{"op": "set", "path": "tracks.kick.volume", "value": 18446744073709551615}]', True).Text;
  AssertTrue('qword set written', Pos('"volume": 18446744073709551615', Text) > 0);
  AssertEquals('qword set refused by the reader', 'tracks.kick.volume: 18446744073709551615 is out of range (-60 to 24)',
    FirstProblem(Text));
  Text := Edited(Song, '[{"op": "insert", "path": "sections", "index": 2, "value": {"name": "c", "bars": ' +
    '100000000000000000000}}]').Text;
  AssertEquals('long insert refused by the reader', 'sections[2].bars: 100000000000000000000 is out of range (1 to 512)',
    FirstProblem(Text));
  Data := GetJSON('[18446744073709551615]');
  try
    AssertEquals('compact qword', '[18446744073709551615]', SynthCompactJSONText(Data));
  finally
    Data.Free;
  end;
  // Arguments: a huge path index echoes its digits; after clamps; index, bars refuse; keep holds.
  AssertEquals('huge path index', 'edit: sections[99999999999999999999].bars: no item 99999999999999999999 in the ' +
    'list (insert it)', Refusal(Song, '[{"op": "set", "path": "sections[99999999999999999999].bars", "value": 2}]'));
  AssertEquals('path index with zeros', 'edit: sections[007].bars: no item 7 in the list (insert it)',
    Refusal(Song, '[{"op": "set", "path": "sections[007].bars", "value": 2}]'));
  AssertEquals('qword index', 'edit: sections: the index is a whole number from 0 to 2',
    Refusal(Song, '[{"op": "insert", "path": "sections", "index": 18446744073709551615, "value": 1}]'));
  AssertEquals('qword index from fpjson', 'edit: sections: the index is a whole number from 0 to 2',
    Refusal(Song, '[{"op": "insert", "path": "sections", "index": 18446744073709551615, "value": 1}]', True));
  AssertEquals('huge bars', 'add section: bars is a whole number from 1 to 64',
    Refusal(Song, '[{"op": "add_section", "bars": 99999999999999999999}]'));
  AssertEquals('huge keep', '', Refusal(Song, '[{"op": "unset", "path": "tracks.kick.volume", "keep": ' +
    '99999999999999999999}]'));
  Data := SynthParseScoreJSON(Edited(Song, '[{"op": "add_section", "after": 18446744073709551615, "name": "z"}]',
    True).Text);
  try
    Sections := TJSONObject(Data).Arrays['sections'];
    AssertEquals('after qword: at the end', 'z', Sections.Objects[2].Get('name', ''));
  finally
    Data.Free;
  end;
  Data := SynthParseScoreJSON(Edited(Song, '[{"op": "add_section", "after": -99999999999999999999, "name": "z"}]').Text);
  try
    Sections := TJSONObject(Data).Arrays['sections'];
    AssertEquals('after very negative: at the start', 'z', Sections.Objects[0].Get('name', ''));
  finally
    Data.Free;
  end;
end;

procedure TTestNeuralSynthEdit.TestRounding;
const
  csScales: array[0..10] of Double = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5);
var
  Rounding: TJSONObject;
  Lines: string;
  ValuePos: integer;
  Value: Double;
  Rounded: TJSONData;

  function RoundText(Number: Double; Digits: integer): string;
  var
    Item: TJSONData;
  begin
    Item := SynthRoundedJSON(Number, Digits);
    try
      RoundText := SynthNumberText(Item.AsFloat, True);
    finally
      Item.Free;
    end;
  end;

begin
  AssertEquals('0.0025', '0.003', RoundText(0.0025, 3));
  AssertEquals('0.015', '0.01', RoundText(0.015, 2));
  AssertEquals('0.0055', '0.005', RoundText(0.0055, 3));
  AssertEquals('2.5e-6', '3e-06', RoundText(2.5e-6, 6));
  AssertEquals('2.8125', '2.812', RoundText(2.8125, 3));
  AssertEquals('2.675', '2.67', RoundText(2.675, 2));
  AssertEquals('0.5', '0.0', RoundText(0.5, 0));
  AssertEquals('1.5', '2.0', RoundText(1.5, 0));
  AssertEquals('2.5', '2.0', RoundText(2.5, 0));
  AssertEquals('-2.675', '-2.67', RoundText(-2.675, 2));
  AssertEquals('-1.5', '-2.0', RoundText(-1.5, 0));
  AssertEquals('-0.0055', '-0.005', RoundText(-0.0055, 3));
  Rounding := FFixture.Objects['rounding'];
  Lines := '';
  for ValuePos := 0 to Rounding.Get('count', 0) - 1 do
  begin
    // Each step in Double, as Python computes it (a constant such as 1e6 would be a Single here).
    Value := Double((Int64(ValuePos) * 7919) mod 100003) / Double(8192.0) + Double(ValuePos) / Double(1e6);
    Value := Value * csScales[ValuePos mod 11];
    Rounded := SynthRoundedJSON(Value, ValuePos mod 7);
    try
      if ValuePos > 0 then Lines := Lines + #10;
      Lines := Lines + SynthNumberText(Rounded.AsFloat, True);
    finally
      Rounded.Free;
    end;
  end;
  AssertEquals('3000 doubles rounded as Python', Rounding.Get('sha1', ''), LowerCase(SHA1Print(SHA1String(Lines))));
end;

procedure TTestNeuralSynthEdit.TestValuesAsWritten;
var
  Song, Broken, Text, Ops: string;
  Data: TJSONData;
  Outcome: TSynthEditResult;
  OpPos: integer;
begin
  Song := Bytes(FFixture.Objects['scores'].Elements['song']);
  // A path op mends a score that does not read; a song op on it is refused as the original refuses it.
  Broken := StringReplace(Song, '"tempo": 120', '"tempo": 900', []);
  AssertTrue('broken', FirstProblem(Broken) <> '');
  Outcome := Edited(Broken, '[{"op": "set", "path": "tempo", "value": 120}]');
  AssertEquals('mended', Song, Outcome.Text);
  AssertEquals('song op on a broken score', 'add_track: the score has problems to fix first (tempo: 900 is out of ' +
    'range (40 to 240))', Refusal(Broken, '[{"op": "add_track", "instrument": "hat"}]'));
  // A whole float is written as an integer (edits.py flow), the label too; -0.0 as 0; inf refused.
  Outcome := Edited(Song, '[{"op": "set", "path": "tempo", "value": 100.0}]');
  AssertTrue('100.0 as 100', Pos('"tempo": 100,', Outcome.Text) > 0);
  AssertEquals('label of 100.0', 'tempo 100', Outcome.Labels[0]);
  AssertTrue('1e3 as 1000', Pos('"tempo": 1000,', Edited(Song, '[{"op": "set", "path": "tempo", "value": 1e3}]').Text) > 0);
  Outcome := Edited(Song, '[{"op": "set", "path": "tracks.kick.volume", "value": -0.0}]');
  AssertTrue('-0.0 as 0', Pos('"volume": 0', Outcome.Text) > 0);
  AssertEquals('label of -0.0', 'tracks.kick.volume 0', Outcome.Labels[0]);
  AssertTrue('2.5 stays', Pos('"volume": 2.5', Edited(Song, '[{"op": "set", "path": "tracks.kick.volume", ' +
    '"value": 2.5}]').Text) > 0);
  Data := SynthParseScoreJSON('[{"op": "set", "path": "tempo", "value": 1e999}]');
  try
    try
      SynthApplyEdits(Song, TJSONArray(Data));
      Fail('inf not refused');
    except
      on E: ESynthEditRefused do AssertEquals('inf', 'edit: inf is not a number a score can hold', E.Message);
    end;
  finally
    Data.Free;
  end;
  // -0.0 already in a score is written as json.dumps writes it, and is not the same JSON as 0.0.
  Data := SynthParseScoreJSON('{"a": -0.0}');
  try
    AssertEquals('-0.0 written', '{"a": -0.0}', SynthCompactJSONText(Data));
  finally
    Data.Free;
  end;
  AssertFalse('-0.0 is not 0.0', SynthSameScoreJSON('{"a": -0.0}', '{"a": 0.0}'));
  // A key the reader could not read back is refused with the reader's words.
  AssertEquals('long key', 'edit: tracks.' + StringOfChar('k', 256) + ': a key of 256 bytes; a key is at most 255 ' +
    'bytes (255 letters a-z): write a shorter one', Refusal(Song, '[{"op": "set", "path": "tracks.' +
    StringOfChar('k', 256) + '", "value": {"instrument": "kick"}}]'));
  AssertEquals('long rename', 'edit: tracks.kick: a key of 300 bytes; a key is at most 255 bytes (255 letters a-z): ' +
    'write a shorter one', Refusal(Song, '[{"op": "rename", "path": "tracks.kick", "to": "' + StringOfChar('k', 300) +
    '"}]'));
  // At most 1000 ops in one edit.
  Ops := '[';
  for OpPos := 0 to csSynthMaxEditOps do
  begin
    if OpPos > 0 then Ops := Ops + ', ';
    Ops := Ops + '{"op": "set", "path": "tempo", "value": 100}';
  end;
  AssertEquals('1001 ops', 'edit: at most 1000 edits at once, got 1001', Refusal(Song, Ops + ']'));
  Text := Edited(Song, '[{"op": "set", "path": "tempo", "value": 100}]').Text;
  AssertTrue('one op', Text <> Song);
end;

initialization
  RegisterTest(TTestNeuralSynthEdit);
end.
