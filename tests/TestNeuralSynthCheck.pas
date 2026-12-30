unit TestNeuralSynthCheck;
(*
Tests for neuralsynthcheck.pas, the check report of a score. Against
tests/fixtures/synth/check.json (the Python original's check_dict): the render_check
and loop_check scores (deterministic instruments) number by number within the
tolerances below, with the same verdict, findings, advice and text once the
declared rewordings (YAML to JSON, the program's name) are applied; three pieces
with random instruments (bars 5-20 of horizon, 1-8 of breakthrough and of bright)
within the range of the original's numbers over six seeds and shifted random
draws, widened, with the same findings; bars 2-3 of render_check exactly; a
silent bar range; the same report on 1 and 8 threads; the number formats. By properties: the original's test scores (a flat lift and build, a
loud mid-range part, a boomy, a harsh and an off-key score, a quiet intro, sparse
loud hits) each raise their finding with the advice the original's test names,
and the good score raises none; the seam ratio on signals; the tempo words. Against
tests/fixtures/synth/check-edits.json (tools/synth_check_edits_fixture.py): the advice's edits
(the studio's Apply) on 7 scores of deterministic instruments, and the spectrogram's numbers. Against
tests/fixtures/synth/check-compare.json (tools/synth_check_compare_fixture.py): the --compare table and text
of two pairs, the check of a WAV file rendered here, the picture's sizes and spectrogram colours.
A score checked twice (the same text, bars and hop) is checked once per run (SynthKeptCheck). The default
run takes the edits of the voice and bass scores and one 4-bar score with four faults for the off-key,
sparse-hits, boomy and harsh tests; TTestNeuralSynthCheckSlow (NEURAL_SLOW_TESTS=1) adds bars 2-3 of
render_check against the original's, bars 1-2 of breakthrough on 1 and 8 threads, the three pieces against
the original's range, the edits of all 7 scores, the good score and each fault on its own score.
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, StrUtils, Math, fpcunit, testregistry, fpjson, jsonparser, sha1,
  neuralvolume, neuralsynthdsp, neuralsynththeory, neuralsynthscore, neuralsynthrender, neuralsynthcheck,
  neuralsynthcatalogue, neuralsynthpicture, SynthMeasures;

type
  TTestNeuralSynthCheck = class(TTestCase)
  published
    procedure TestRenderCheckMatchesPython;
    // Also: the bass note of a thin piece, and SynthCheckJSON's rounding.
    procedure TestLoopCheckMatchesPython;
    // A bar range where every track rests: one finding, no advice, valid JSON.
    procedure TestSilentBars;
    procedure TestNumberFormats;
    // The four tests below read the check of csFaultsChanges' score (an off key, sparse loud hits, boomy, harsh).
    procedure TestBoomyScore;
    procedure TestHarshScore;
    procedure TestOffKeyScore;
    procedure TestSparseLoudHits;
    procedure TestSeamRatio;
    procedure TestTempoWords;
    // check-edits.json: the edits of every finding equal the original's (Finding.edits) on 7 scores.
    procedure TestEditsMatchPython;
    // check-edits.json: the spectrogram of loop_check within 1e-3 dB of the original's where shown.
    procedure TestSpectrogramMatchesPython;
    // check-compare.json: compare_rows and compare_text of two pairs of scores, and the size of their picture.
    procedure TestCompareMatchesPython;
    { check-compare.json: the check of loop_check.wav as rendered here (the same SHA-1) equals the original's
      check_music_audio (numbers, findings, text, JSON facts' names); its picture's size and spectrogram colours. }
    procedure TestAudioCheckMatchesPython;
    // SynthCheckRecording: tones of known level, sides that cancel, flat and round tops, a loud part, silence.
    procedure TestRecordingFigures;
    // A file that is not a WAV is refused by the reader with its reason.
    procedure TestWavReaderRefuses;
    // Hand-made WAV files: a rate of 1 Hz, 3 channels where 2 are read, a NaN float sample.
    procedure TestWavReaderRefusals;
  end;

  // The cases the default run leaves out; registered only when SynthSlowTests.
  TTestNeuralSynthCheckSlow = class(TTestCase)
  published
    // Bars 2-3 of render_check against the original's, exactly.
    procedure TestBarRangeMatchesPython;
    // Bars 1-2 of breakthrough on 1 and 8 threads.
    procedure TestSameReportOnAnyThreadCount;
    // horizon, breakthrough and bright.
    procedure TestPiecesWithinTheOriginalsRange;
    // All 7 scores of check-edits.json.
    procedure TestEditsMatchPython;
    // The fixed version of every property test below: fine under narration.
    procedure TestGoodScorePasses;
    procedure TestFlatLiftAndBuild;
    procedure TestLoudMidRangePart;
    procedure TestQuietIntroIsUnsteady;
    // Each fault of csFaultsChanges on its own score (the original's tests).
    procedure TestBoomyScore;
    procedure TestHarshScore;
    procedure TestOffKeyScore;
    procedure TestSparseLoudHits;
  end;

implementation

const
  { render_check and loop_check: every number within this of the original's. Measured largest
    differences: 1.5e-7 dB and 1.3e-11 of a share (FFT sizes and summing order differ). }
  csExactDb = 1e-5;
  csExactShare = 1e-8;
  { The random pieces: the original's range over 6 reports (seed + k, every random draw shifted by k:
    the drums' noise does not follow the score's seed) widened by these (our own random numbers). }
  csPieceDb = 2.0;
  csPieceShare = 0.06;
  csPieceTempo = 1.0;
  csPieceFit = 0.08;
  csTestThreads = csSynthKeptThreads;
  { The declared rewordings of the original's sentences (YAML snippets as JSON, the program's
    name) that occur in check.json; the property tests below check the other ones. }
  csRewordings: array[0..3, 0..1] of string = (
    ('schu-video-generator plays music at -28 LUFS at volume 0', 'Synth renders music at -28 LUFS'),
    ('`arp.volume: -2`', '`"arp": {"volume": -2}`'),
    ('`octave: 5`', '`"octave": 5`'),
    ('`settings: {sub: 0.3}`', '`"settings": {"sub": 0.3}`'));
  // TestEditsMatchPython's scores in the default run (the two that TestCompareMatchesPython checks too).
  csDefaultEdits: array[0..1] of string = ('voice', 'bass');
  // The original's test score (tests/test_music_check.py _score): 10 bars, a build and a lift.
  csBaseScore = '{"key": "A minor", "tempo": 120, "progression": "i VI III VII", "sections": [' +
    '{"name": "intro", "bars": 2}, {"name": "build", "bars": 4}, {"name": "lift", "bars": 4}], "tracks": {' +
    '"pad": {"instrument": "pad", "play": "chords", "sections": {"build": {"volume": {"from": -6, "to": 0}}, ' +
    '"lift": {"settings": {"tone": 3200}, "volume": 2}}}, ' +
    '"kick": {"instrument": "kick", "steps": "x... x... x... x...", "rest": ["intro"]}, ' +
    '"bass": {"instrument": "synth_bass", "steps": ".1.1 .1.1 .1.1 .1.1"}, ' +
    '"riser": {"instrument": "riser", "only": ["build"], "steps": ". | . | x | -"}, ' +
    '"hat": {"instrument": "hat", "only": ["lift"], "steps": "..x. ..x. ..x. ..x."}}}';

var
  CheckFixture: TJSONObject = nil;
  RenderFixture: TJSONObject = nil;
  GoodChecked: boolean = False;
  GoodReport: TSynthCheckReport;

function Fixture: TJSONObject;
begin
  if CheckFixture = nil then CheckFixture := SynthFixtureJson('check.json') as TJSONObject;
  Result := CheckFixture;
end;

function RenderFacts: TJSONObject;
begin
  if RenderFixture = nil then RenderFixture := SynthFixtureJson('render.json') as TJSONObject;
  Result := RenderFixture;
end;

function Reworded(const Text: string): string;
var
  RewordPos: integer;
begin
  Result := Text;
  for RewordPos := Low(csRewordings) to High(csRewordings) do
    Result := StringReplace(Result, csRewordings[RewordPos, 0], csRewordings[RewordPos, 1], [rfReplaceAll]);
end;

function Checked(const Score: TSynthScore; const Bars: string = ''): TSynthCheckReport;
var
  Options: TSynthRenderOptions;
  Render: TSynthRender;
begin
  Options := SynthDefaultRenderOptions;
  Options.ThreadCount := csTestThreads;
  if Bars <> '' then
  begin
    Options.Bars := SynthParseBarRange(Bars, Score);
    Options.HasBars := True;
  end;
  Result := SynthCheckScore(Score, Options, Render);
end;

// SynthKeptCheck without its render, at the default hop.
function KeptChecked(const ScoreText, Origin: string; const Bars: string = ''): TSynthCheckReport;
var
  Render: TSynthRender;
begin
  Result := SynthKeptCheck(ScoreText, Origin, Bars, 0, Render);
end;

// The text of the original's test score with its top-level keys replaced by Changes' (a JSON object).
function ScoreTextWith(const Changes: string): string;
var
  Base, Changed: TJSONObject;
  KeyPos: integer;
begin
  Base := GetJSON(csBaseScore) as TJSONObject;
  try
    Changed := GetJSON(Changes) as TJSONObject;
    try
      for KeyPos := 0 to Changed.Count - 1 do
      begin
        if Base.IndexOfName(Changed.Names[KeyPos]) >= 0 then Base.Delete(Changed.Names[KeyPos]);
        Base.Add(Changed.Names[KeyPos], Changed.Items[KeyPos].Clone);
      end;
    finally
      Changed.Free;
    end;
    Result := Base.AsJSON;
  finally
    Base.Free;
  end;
end;

// The original's test score with its top-level keys replaced by Changes' (a JSON object).
function ScoreWith(const Changes: string): TSynthScore;
begin
  Result := SynthReadScore(ScoreTextWith(Changes), 't.json');
end;

function Levels(const Report: TSynthCheckReport; const Topic: string): string;
var
  FindingPos: integer;
begin
  Result := '';
  for FindingPos := 0 to High(Report.Findings) do
    if Report.Findings[FindingPos].Topic = Topic then
    begin
      if Result <> '' then Result := Result + ' ';
      Result := Result + csSynthCheckLevelNames[Report.Findings[FindingPos].Level];
    end;
end;

function FixesOf(const Report: TSynthCheckReport; const Topic: string): string;
var
  FindingPos, FixPos: integer;
begin
  Result := '';
  for FindingPos := 0 to High(Report.Findings) do
    if Report.Findings[FindingPos].Topic = Topic then
      for FixPos := 0 to High(Report.Findings[FindingPos].Fixes) do
        Result := Result + Report.Findings[FindingPos].Fixes[FixPos] + ' ';
end;

function TextOf(const Report: TSynthCheckReport; const Topic: string): string;
var
  FindingPos: integer;
begin
  Result := '';
  for FindingPos := 0 to High(Report.Findings) do
    if Report.Findings[FindingPos].Topic = Topic then Result := Result + Report.Findings[FindingPos].Text + ' ';
end;

// Value rounded to 2 decimals, written as Python's repr writes it (no trailing zeros).
function Fixed(Value: Double): string;
begin
  Result := FloatToStrF(Value, ffFixed, 18, 2, SynthFormatSettings);
  while Result[Length(Result)] = '0' do Delete(Result, Length(Result), 1);
  if Result[Length(Result)] = '.' then Delete(Result, Length(Result), 1);
end;

procedure AssertHas(const Name, Part, Text: string);
begin
  if Pos(Part, Text) = 0 then raise EAssertionFailedError.Create(Name + ': "' + Part + '" not in: ' + Text);
end;

// The report's numbers by check_dict's names (facts, then sections[i].x and tracks[i].x), unrounded.
procedure NumbersOf(const Report: TSynthCheckReport; Names: TStrings; out Values: TSynthSignal);

  procedure Add(const Name: string; Value: Double);
  begin
    Names.Add(Name);
    SetLength(Values, Length(Values) + 1);
    Values[High(Values)] := Value;
  end;

var
  ItemPos: integer;
  Prefix: string;
begin
  Values := nil;
  with Report.Facts do
  begin
    Add('lufs', Lufs);
    Add('short_term_p10', ShortTermP10);
    Add('short_term_p95', ShortTermP95);
    Add('steadiness_db', SteadinessDb);
    Add('true_peak', TruePeak);
    Add('peak_to_loudness_db', PeakToLoudnessDb);
    if HasTempoHeard then Add('tempo_heard', TempoHeard);
    if HasSeamRatio then Add('seam_ratio', SeamRatio);
    Add('voice_share', VoiceShare);
    Add('voice_bar_max_db', VoiceBarMaxDb);
    Add('bass_share', BassShare);
    Add('highs_db', HighsDb);
    Add('highs_bar_max_db', HighsBarMaxDb);
    Add('key_fit', KeyFit);
    if not Report.IsAudio then Add('in_key', InKey) else Add('file_lufs', FileLufs);
    if HasInChordMin then Add('in_chord_min.share', InChordShare);
    for ItemPos := 0 to High(BarVoiceDb) do Add('bar_voice_db.' + IntToStr(ItemPos), BarVoiceDb[ItemPos]);
    for ItemPos := 0 to High(BarLufs) do Add('bar_lufs.' + IntToStr(ItemPos), BarLufs[ItemPos]);
  end;
  for ItemPos := 0 to High(Report.Sections) do
    with Report.Sections[ItemPos] do
    begin
      Prefix := 'sections.' + IntToStr(ItemPos) + '.';
      Add(Prefix + 'lufs', Lufs);
      Add(Prefix + 'bright_db', BrightDb);
      if HasHalves then
      begin
        Add(Prefix + 'first_half_lufs', FirstHalfLufs);
        Add(Prefix + 'second_half_lufs', SecondHalfLufs);
        Add(Prefix + 'brighter_db', BrighterDb);
      end;
      if HasLift then
      begin
        Add(Prefix + 'lift_db', LiftDb);
        Add(Prefix + 'lift_brighter_db', LiftBrighterDb);
      end;
      if HasBuild then Add(Prefix + 'build_db', BuildDb);
    end;
  for ItemPos := 0 to High(Report.Tracks) do
    with Report.Tracks[ItemPos] do
    begin
      Prefix := 'tracks.' + IntToStr(ItemPos) + '.';
      Add(Prefix + 'all_share', AllShare);
      Add(Prefix + 'voice_share', VoiceShare);
      Add(Prefix + 'bass_share', BassShare);
      Add(Prefix + 'highs_share', HighsShare);
      Add(Prefix + 'peak_db', PeakDb);
    end;
end;

// The number Name (as NumbersOf names it) in a check_dict block; False when it is absent or null.
function JsonNumber(Block: TJSONObject; const Name: string; out Value: Double): boolean;
var
  Parts: TStringArray;
  Data: TJSONData;
  PartPos: integer;
begin
  Parts := Name.Split(['.']);
  if (Parts[0] = 'sections') or (Parts[0] = 'tracks') then Data := Block
  else Data := Block.Objects['facts'];
  for PartPos := 0 to High(Parts) do
  begin
    if Data is TJSONArray then Data := TJSONArray(Data).Items[StrToInt(Parts[PartPos])]
    else Data := TJSONObject(Data).Find(Parts[PartPos]);
    if Data = nil then Exit(False);
  end;
  Result := Data.JSONType = jtNumber;
  if Result then Value := Data.AsFloat;
end;

// A dB number or a share/fit (0 to 1), by its name.
function IsShare(const Name: string): boolean;
begin
  Result := (Pos('share', Name) > 0) or (Pos('fit', Name) > 0) or (Pos('in_key', Name) > 0) or
    (Pos('seam_ratio', Name) > 0);
end;

procedure AssertSameFindings(const Name: string; const Report: TSynthCheckReport; Expected: TJSONArray; WithWords: boolean);
var
  FindingPos, FixPos: integer;
  Finding: TJSONObject;
  Where: string;
begin
  if not WithWords then
  begin
    Where := '';
    for FindingPos := 0 to High(Report.Findings) do
      Where := Where + Report.Findings[FindingPos].Topic + '/' + csSynthCheckLevelNames[Report.Findings[FindingPos].Level] + ' ';
  end;
  TAssert.AssertEquals(Name + ' finding count ' + Where, Expected.Count, Length(Report.Findings));
  for FindingPos := 0 to Expected.Count - 1 do
  begin
    Where := Name + ' finding ' + IntToStr(FindingPos);
    if Expected.Items[FindingPos] is TJSONArray then
    begin
      TAssert.AssertEquals(Where + ' topic', TJSONArray(Expected.Items[FindingPos]).Strings[0], Report.Findings[FindingPos].Topic);
      TAssert.AssertEquals(Where + ' level', TJSONArray(Expected.Items[FindingPos]).Strings[1],
        csSynthCheckLevelNames[Report.Findings[FindingPos].Level]);
      Continue;
    end;
    Finding := Expected.Objects[FindingPos];
    TAssert.AssertEquals(Where + ' topic', Finding.Strings['topic'], Report.Findings[FindingPos].Topic);
    TAssert.AssertEquals(Where + ' level', Finding.Strings['level'], csSynthCheckLevelNames[Report.Findings[FindingPos].Level]);
    TAssert.AssertEquals(Where + ' text', Reworded(Finding.Strings['text']), Report.Findings[FindingPos].Text);
    TAssert.AssertEquals(Where + ' fix count', Finding.Arrays['fixes'].Count, Length(Report.Findings[FindingPos].Fixes));
    for FixPos := 0 to Finding.Arrays['fixes'].Count - 1 do
      TAssert.AssertEquals(Where + ' fix ' + IntToStr(FixPos), Reworded(Finding.Arrays['fixes'].Strings[FixPos]),
        Report.Findings[FindingPos].Fixes[FixPos]);
  end;
end;

// check.json's block Name against the check of render.json's score Name.
procedure CheckAgainstPython(const Name: string);
var
  Expected: TJSONObject;
  Report: TSynthCheckReport;
  Names: TStringList;
  Values: TSynthSignal;
  NamePos: integer;
  Reference, WorstDb, WorstShare: Double;
begin
  Expected := Fixture.Objects[Name];
  // render_check_bars: bars 2-3 of render_check (bar-range mode: the hooks' offsets, the excerpt).
  if Name = 'render_check_bars' then
    Report := KeptChecked(RenderFacts.Objects['render_check'].Objects['score'].AsJSON, 'render_check', '2-3')
  else Report := KeptChecked(RenderFacts.Objects[Name].Objects['score'].AsJSON, Name);
  TAssert.AssertEquals(Name + ' verdict', Expected.Strings['verdict'], SynthCheckVerdict(Report));
  TAssert.AssertEquals(Name + ' key heard', Expected.Objects['facts'].Strings['key_heard'], Report.Facts.KeyHeard);
  TAssert.AssertEquals(Name + ' seconds', Expected.Floats['seconds'], Report.Seconds, 1e-9);
  Names := TStringList.Create;
  try
    NumbersOf(Report, Names, Values);
    WorstDb := 0;
    WorstShare := 0;
    for NamePos := 0 to Names.Count - 1 do
    begin
      TAssert.AssertTrue(Name + ' ' + Names[NamePos] + ' in the original''s', JsonNumber(Expected, Names[NamePos], Reference));
      if IsShare(Names[NamePos]) then
      begin
        WorstShare := Max(WorstShare, Abs(Values[NamePos] - Reference));
        TAssert.AssertEquals(Name + ' ' + Names[NamePos], Reference, Values[NamePos], csExactShare);
      end
      else
      begin
        WorstDb := Max(WorstDb, Abs(Values[NamePos] - Reference));
        TAssert.AssertEquals(Name + ' ' + Names[NamePos], Reference, Values[NamePos], csExactDb);
      end;
    end;
    WriteLn(Format('%s: %d numbers, largest differences %.2e dB, %.2e of a share; check %.1f s (render %.1f s)',
      [Name, Names.Count, WorstDb, WorstShare, Report.TotalSeconds, Report.RenderSeconds]));
  finally
    Names.Free;
  end;
  AssertSameFindings(Name, Report, Expected.Arrays['findings'], True);
  // As in TestAudioCheckMatchesPython below: the fixture text has plain LF
  // newlines while the report joins its lines with LineEnding (CRLF on
  // Windows), so normalize before comparing.
  TAssert.AssertEquals(Name + ' text', Reworded(StringReplace(Expected.Strings['text'], #10,
    LineEnding, [rfReplaceAll])), SynthCheckText(Report));
  if Name = 'loop_check' then
  begin
    TAssert.AssertEquals('a thin piece: a bass note', 'note', Levels(Report, 'bass'));
    with SynthCheckJSON(Report) do
      try
        TAssert.AssertEquals('JSON lufs rounded', RoundTo(Report.Facts.Lufs, -2), Objects['facts'].Floats['lufs'], 1e-12);
        TAssert.AssertEquals('JSON seam rounded', RoundTo(Report.Facts.SeamRatio, -3), Objects['facts'].Floats['seam_ratio'], 1e-12);
        TAssert.AssertEquals('JSON shortest text', Fixed(Report.Facts.Lufs), Objects['facts'].Items[0].AsString);
        TAssert.AssertEquals('JSON findings', Length(Report.Findings), Arrays['findings'].Count);
      finally
        Free;
      end;
  end;
end;

procedure TTestNeuralSynthCheck.TestRenderCheckMatchesPython;
begin
  CheckAgainstPython('render_check');
end;

procedure TTestNeuralSynthCheck.TestLoopCheckMatchesPython;
begin
  CheckAgainstPython('loop_check');
end;

procedure TTestNeuralSynthCheckSlow.TestBarRangeMatchesPython;
begin
  CheckAgainstPython('render_check_bars');
end;

procedure TTestNeuralSynthCheck.TestSilentBars;
var
  Report: TSynthCheckReport;
  Answer: TJSONObject;
  Data: TJSONData;
begin
  { A one-shot (no tail wraps round) whose only track, a kick, plays in the lift only: bars 1-2 are
    silent (a pad resting there still sounds in bar 2, measured). }
  Report := Checked(ScoreWith('{"loop": false, "tracks": {"kick": {"instrument": "kick", ' +
    '"steps": "x... x... x... x...", "only": ["lift"]}}}'), 'intro');
  AssertEquals('verdict', 'needs work: 1 thing to fix (silence)', SynthCheckVerdict(Report));
  AssertEquals('one finding', 1, Length(Report.Findings));
  AssertEquals('the sentence', 'bars 1-2 are silent: no track sounds there', Report.Findings[0].Text);
  AssertEquals('no advice', 0, Length(Report.Findings[0].Fixes));
  AssertEquals('no sections, no tracks', 0, Length(Report.Sections) + Length(Report.Tracks));
  Answer := SynthCheckJSON(Report);
  try
    Data := GetJSON(Answer.AsJSON);
    try
      AssertTrue('valid JSON, lufs null', TJSONObject(Data).Objects['facts'].Items[0].JSONType = jtNull);
    finally
      Data.Free;
    end;
  finally
    Answer.Free;
  end;
  AssertHas('text', 'verdict: needs work', SynthCheckText(Report));
end;

// A check on 1 thread and on csTestThreads: the same text and JSON (but the timings).
procedure AssertSameReport(const One, Eight: TSynthCheckReport);
var
  OneJson, EightJson: TJSONObject;
begin
  TAssert.AssertEquals('text', SynthCheckText(One), SynthCheckText(Eight));
  OneJson := SynthCheckJSON(One);
  EightJson := SynthCheckJSON(Eight);
  try
    OneJson.Delete('timings');
    EightJson.Delete('timings');
    TAssert.AssertEquals('JSON', OneJson.AsJSON, EightJson.AsJSON);
  finally
    OneJson.Free;
    EightJson.Free;
  end;
end;

procedure TTestNeuralSynthCheckSlow.TestSameReportOnAnyThreadCount;
var
  Score: TSynthScore;
  Options: TSynthRenderOptions;
  Render: TSynthRender;
  One: TSynthCheckReport;
begin
  // Bars 1-2 of breakthrough: random drums, pads, a filter.
  Score := SynthLoadScore(SynthScorePath('beds/breakthrough.json'));
  Options := SynthDefaultRenderOptions;
  Options.Bars := SynthParseBarRange('1-2', Score);
  Options.HasBars := True;
  Options.ThreadCount := 1;
  One := SynthCheckScore(Score, Options, Render);
  Options.ThreadCount := csTestThreads;
  AssertSameReport(One, SynthCheckScore(Score, Options, Render));
end;

procedure TTestNeuralSynthCheck.TestNumberFormats;
begin
  // Python's f"{x:.Nf}" and f"{x:g}": half to even on the exact binary value.
  AssertEquals('0.125', '0.12', SynthFixedText(0.125, 2));
  AssertEquals('0.375', '0.38', SynthFixedText(0.375, 2));
  AssertEquals('2.5', '2', SynthFixedText(2.5, 0));
  AssertEquals('3.5', '4', SynthFixedText(3.5, 0));
  AssertEquals('0.15 (under it in binary)', '0.1', SynthFixedText(0.15, 1));
  AssertEquals('2.675', '2.67', SynthFixedText(2.675, 2));
  AssertEquals('-0.04', '-0.0', SynthFixedText(-0.04, 1));
  AssertEquals('1e6/3', '333333.3', SynthFixedText(1e6 / 3, 1));
  AssertEquals('99.96', '100.0', SynthFixedText(99.96, 1));
  AssertEquals('4300', '4300', SynthShortText(4300));
  AssertEquals('0.5', '0.5', SynthShortText(0.5));
  AssertEquals('-6', '-6', SynthShortText(-6));
  AssertEquals('1234567', '1.23457e+06', SynthShortText(1234567));
  AssertEquals('999999.5', '1e+06', SynthShortText(999999.5));
  AssertEquals('123456.5', '123456', SynthShortText(123456.5));
  AssertEquals('0.0001', '0.0001', SynthShortText(0.0001));
  AssertEquals('1e-05', '1e-05', SynthShortText(0.00001));
  AssertEquals('2.5e-05', '2.5e-05', SynthShortText(2.5e-5));
  AssertEquals('0', '0', SynthShortText(0));
end;

procedure TTestNeuralSynthCheckSlow.TestPiecesWithinTheOriginalsRange;
var
  Piece, Seeded: TJSONObject;
  Report: TSynthCheckReport;
  Names: TStringList;
  Values: TSynthSignal;
  PiecePos, SeedPos, NamePos, OutsideCount, PieceCount: integer;
  Low, High, Value, Margin: Double;
  KeysHeard, Outside: string;
begin
  Outside := '';
  PieceCount := 0;
  for PiecePos := 0 to Fixture.Arrays['pieces'].Count - 1 do
  begin
    Piece := Fixture.Arrays['pieces'].Objects[PiecePos];
    Inc(PieceCount);
    Report := Checked(SynthLoadScore(SynthScorePath(Piece.Strings['file'])), Piece.Strings['bars']);
    // Every seed of the original gives the same findings; ours, the same.
    for SeedPos := 0 to Piece.Arrays['reports'].Count - 1 do
      AssertSameFindings(Piece.Strings['file'] + ' seed ' + IntToStr(SeedPos), Report,
        Piece.Arrays['reports'].Objects[SeedPos].Arrays['findings'], False);
    // The key heard: one the original's chroma fits within csPieceFit of its best, in some seed.
    KeysHeard := '';
    for SeedPos := 0 to Piece.Arrays['reports'].Count - 1 do
    begin
      Seeded := Piece.Arrays['reports'].Objects[SeedPos];
      KeysHeard := KeysHeard + '|' + Seeded.Objects['facts'].Strings['key_heard'];
      if Seeded.Objects['key_fits'].Floats[Report.Facts.KeyHeard] >= Seeded.Objects['key_fits'].Floats[
        Seeded.Objects['facts'].Strings['key_heard']] - csPieceFit then KeysHeard := KeysHeard + '|' + Report.Facts.KeyHeard;
    end;
    if Pos('|' + Report.Facts.KeyHeard, KeysHeard) = 0 then
      Outside := Outside + Piece.Strings['file'] + ' key heard ' + Report.Facts.KeyHeard + ', the original''s ' + KeysHeard + '; ';
    Names := TStringList.Create;
    try
      NumbersOf(Report, Names, Values);
      OutsideCount := 0;
      for NamePos := 0 to Names.Count - 1 do
      begin
        if Names[NamePos] = 'tempo_heard' then Margin := csPieceTempo
        else if Pos('fit', Names[NamePos]) + Pos('in_key', Names[NamePos]) + Pos('in_chord', Names[NamePos]) > 0 then
          Margin := csPieceFit
        else if IsShare(Names[NamePos]) then Margin := csPieceShare
        else Margin := csPieceDb;
        Low := Infinity;
        High := NegInfinity;
        for SeedPos := 0 to Piece.Arrays['reports'].Count - 1 do
        begin
          Seeded := Piece.Arrays['reports'].Objects[SeedPos];
          TAssert.AssertTrue(Piece.Strings['file'] + ' ' + Names[NamePos], JsonNumber(Seeded, Names[NamePos], Value));
          Low := Min(Low, Value);
          High := Max(High, Value);
        end;
        if (Values[NamePos] < Low - Margin) or (Values[NamePos] > High + Margin) then
        begin
          Outside := Outside + Format('%s %s: %.4f outside the original''s %.4f to %.4f widened by %g; ',
            [Piece.Strings['file'], Names[NamePos], Values[NamePos], Low, High, Margin]);
          Inc(OutsideCount);
        end;
      end;
      WriteLn(Format('%s bars %s: %d of %d numbers within the range, %s; check %.1f s (render %.1f s)',
        [Piece.Strings['file'], Piece.Strings['bars'], Names.Count - OutsideCount, Names.Count, SynthCheckVerdict(Report), Report.TotalSeconds,
        Report.RenderSeconds]));
    finally
      Names.Free;
    end;
  end;
  AssertEquals('pieces', 3, PieceCount);
  if Outside <> '' then Fail(Outside);
end;

function Good: TSynthCheckReport;
begin
  if not GoodChecked then
  begin
    GoodReport := Checked(ScoreWith('{}'));
    GoodChecked := True;
  end;
  Result := GoodReport;
end;

procedure TTestNeuralSynthCheckSlow.TestGoodScorePasses;
var
  Report: TSynthCheckReport;
  Text: string;
begin
  Report := Good;
  Text := SynthCheckText(Report);
  AssertEquals('verdict ' + Text, 'fine under narration', SynthCheckVerdict(Report));
  AssertEquals('lufs', -28, Report.Facts.Lufs, 0.05);
  AssertEquals('tempo', 120, Report.Facts.TempoHeard, 1.2);
  AssertTrue('seam', Report.Facts.HasSeamRatio and (Report.Facts.SeamRatio < 1));
  AssertTrue('in key', Report.Facts.InKey > 0.9);
  AssertEquals('sections', 3, Length(Report.Sections));
  AssertHas('text', 'the lift lifts', Text);
  AssertHas('text', 'the build builds', Text);
  AssertTrue('no advice', Pos('advice', Text) = 0);
  // The fixed version of each fault below.
  AssertEquals('voice range', 'ok', Levels(Report, 'voice range'));
  AssertEquals('bass', 'ok', Levels(Report, 'bass'));
  AssertEquals('highs', 'ok', Levels(Report, 'highs'));
  AssertEquals('key', 'ok', Levels(Report, 'key'));
  AssertEquals('steadiness', 'ok', Levels(Report, 'steadiness'));
  AssertEquals('peaks', 'ok', Levels(Report, 'peaks'));
  AssertEquals('sections', 'ok ok', Levels(Report, 'sections'));
end;

procedure TTestNeuralSynthCheckSlow.TestFlatLiftAndBuild;
var
  Report: TSynthCheckReport;
  Fixes: string;
begin
  Report := Checked(ScoreWith('{"tracks": {"pad": {"instrument": "pad", "play": "chords", "sections": ' +
    '{"lift": {"volume": -3}}}, "kick": {"instrument": "kick", "steps": "x... x... x... x..."}, ' +
    '"bass": {"instrument": "synth_bass", "steps": ".1.1 .1.1 .1.1 .1.1"}}}'));
  AssertHas('build', 'the build does not build', TextOf(Report, 'sections'));
  AssertHas('lift', 'the lift does not lift', TextOf(Report, 'sections'));
  Fixes := FixesOf(Report, 'sections');
  AssertHas('fixes', '`pad` is 3 dB quieter in the lift than in the build', Fixes);
  AssertHas('fixes', '`"pad": {"sections": {"lift": {"volume": 2}}}`', Fixes);
  AssertHas('fixes', 'riser', Fixes);
  AssertHas('fixes', '"volume": {"from": -6, "to": 0}', Fixes);
end;

procedure TTestNeuralSynthCheckSlow.TestLoudMidRangePart;
var
  Report: TSynthCheckReport;
  Fixes: string;
begin
  Report := Checked(ScoreWith('{"tracks": {"pad": {"instrument": "pad", "play": "chords", "volume": -6}, ' +
    '"piano": {"instrument": "piano", "steps": "* . * . * . * .", "octave": 4, "volume": 4, "only": ["lift"]}}}'));
  AssertEquals('voice range', 'fix', Levels(Report, 'voice range'));
  AssertHas('where', 'bars 7-10', TextOf(Report, 'voice range'));
  Fixes := FixesOf(Report, 'voice range');
  AssertHas('fixes', '`piano` (piano) holds', Fixes);
  AssertHas('fixes', '`"piano": {"volume": ', Fixes);
  AssertHas('fixes', '(now 4)', Fixes);
  AssertHas('fixes', '`"octave": 5`', Fixes);
end;

// Boomy: a bass to fix, Loudest's volume lowered.
procedure AssertBoomy(const Report: TSynthCheckReport; const Loudest: string);
begin
  TAssert.AssertEquals('bass', 'fix', Levels(Report, 'bass'));
  AssertHas('fixes', '`"' + Loudest + '": {"volume": ', FixesOf(Report, 'bass'));
end;

// Harsh: highs to fix, the master's low-pass and the hat named.
procedure AssertHarsh(const Report: TSynthCheckReport);
begin
  TAssert.AssertEquals('highs', 'fix', Levels(Report, 'highs'));
  AssertHas('fixes', '`"master": {"lowpass": 16000}`', FixesOf(Report, 'highs'));
  AssertHas('fixes', '`hat`', FixesOf(Report, 'highs'));
end;

// Off key: a C major score of F# minor chords; the key to check.
procedure AssertOffKey(const Report: TSynthCheckReport);
begin
  TAssert.AssertEquals('key', 'fix', Levels(Report, 'key'));
  AssertHas('text', 'C major', TextOf(Report, 'key'));
  AssertHas('fixes', 'check `"key"`', FixesOf(Report, 'key'));
end;

// Sparse loud hits: peaks to fix, Loudest (a track of that instrument) lowered.
procedure AssertSparseLoudHits(const Report: TSynthCheckReport; const Loudest: string);
begin
  TAssert.AssertEquals('peaks', 'fix', Levels(Report, 'peaks'));
  AssertHas('fixes', Format('`%s` (%s) makes the highest peaks: lower `"%s": {"volume": ', [Loudest, Loudest, Loudest]),
    FixesOf(Report, 'peaks'));
end;

const
  { Four faults at once on 4 bars of the original's test score: an off key, a boom once in four bars (the peaks
    and the bass), a hissing hat under the master's 16 kHz low-pass, over a quiet pad. }
  csFaultsChanges = '{"sections": [{"name": "a", "bars": 4}], "key": "C major", "progression": "F#m C#m D#m G#", ' +
    '"master": {"lowpass": 16000}, "tracks": {' +
    '"pad": {"instrument": "pad", "play": "chords", "volume": -20}, ' +
    '"clap": {"instrument": "clap", "steps": "x | . | . | .", "volume": 12}, ' +
    '"boom": {"instrument": "boom", "steps": "x | . | . | .", "volume": 6}, ' +
    '"hat": {"instrument": "hat", "steps": "xxxx xxxx xxxx xxxx", "volume": 0, "settings": {"tone": 9000}}}}';

function FaultsReport: TSynthCheckReport;
begin
  Result := KeptChecked(ScoreTextWith(csFaultsChanges), 't.json');
end;

procedure TTestNeuralSynthCheck.TestBoomyScore;
begin
  AssertBoomy(FaultsReport, 'boom');
end;

procedure TTestNeuralSynthCheck.TestHarshScore;
begin
  AssertHarsh(FaultsReport);
end;

procedure TTestNeuralSynthCheck.TestOffKeyScore;
begin
  AssertOffKey(FaultsReport);
end;

procedure TTestNeuralSynthCheck.TestSparseLoudHits;
begin
  AssertSparseLoudHits(FaultsReport, 'boom');
end;

procedure TTestNeuralSynthCheckSlow.TestBoomyScore;
begin
  AssertBoomy(Checked(ScoreWith('{"tracks": {"pad": {"instrument": "pad", "play": "chords", "volume": -10}, ' +
    '"kick": {"instrument": "kick", "steps": "x..x ..x. x..x ..x.", "volume": 8}, ' +
    '"boom": {"instrument": "boom", "steps": "x | . | . | .", "volume": 12}}}')), 'kick');
end;

procedure TTestNeuralSynthCheckSlow.TestHarshScore;
begin
  AssertHarsh(Checked(ScoreWith('{"master": {"lowpass": 16000}, "tracks": {"pad": {"instrument": "pad", ' +
    '"play": "chords"}, "hat": {"instrument": "hat", "steps": "xxxx xxxx xxxx xxxx", "volume": 12, ' +
    '"settings": {"tone": 9000}}}}')));
end;

procedure TTestNeuralSynthCheckSlow.TestOffKeyScore;
begin
  AssertOffKey(Checked(ScoreWith('{"key": "C major", "progression": "F#m C#m D#m G#", ' +
    '"tracks": {"pad": {"instrument": "pad", "play": "chords"}}}')));
end;

procedure TTestNeuralSynthCheckSlow.TestQuietIntroIsUnsteady;
var
  Report: TSynthCheckReport;
  Fixes: string;
  Amount: integer;
begin
  Report := Checked(ScoreWith('{"tracks": {"pad": {"instrument": "pad", "play": "chords", "sections": ' +
    '{"intro": {"volume": -24}, "build": {"volume": -24}}}, "saw": {"instrument": "supersaw", "play": "chords", ' +
    '"only": ["lift"], "volume": 2}, "kick": {"instrument": "kick", "steps": "x... x... x... x...", ' +
    '"only": ["lift"], "volume": 4}}}'));
  AssertEquals('steadiness', 'fix', Levels(Report, 'steadiness'));
  Fixes := FixesOf(Report, 'steadiness');
  AssertHas('fixes', '`pad` is 24 dB quieter in the intro and the build than in the lift', Fixes);
  { The original's own run of this score gives -7 (+17 dB) from a 27.8 dB swing; the amount follows the
    measured swing, so within 1 dB of it (here 27.5 dB: -6). }
  AssertHas('fixes', '`"pad": {"sections": {"intro": {"volume": -', Fixes);
  Amount := StrToInt(Copy(Fixes, Pos('{"intro": {"volume": ', Fixes) + Length('{"intro": {"volume": '), 3).Split(['}'])[0]);
  AssertTrue('the amount ' + IntToStr(Amount) + ' within 1 of -7', Abs(Amount + 7) <= 1);
  AssertHas('fixes', '`saw`, `kick`', Fixes);
end;

procedure TTestNeuralSynthCheckSlow.TestSparseLoudHits;
begin
  // A clap once in four bars over a quiet pad (not in the original's tests: its audio test covers peaks).
  AssertSparseLoudHits(Checked(ScoreWith('{"tracks": {"pad": {"instrument": "pad", "play": "chords", "volume": -20}, ' +
    '"clap": {"instrument": "clap", "steps": "x | . | . | .", "volume": 12}}}')), 'clap');
end;

procedure TTestNeuralSynthCheck.TestSeamRatio;
var
  Channels: TSynthChannels;
  SamplePos: integer;
begin
  // As the original's audio test: whole periods of 220 Hz loop cleanly; a ramp to 0.9 at the end clicks.
  SetLength(Channels, 2, 4 * csSynthRate);
  for SamplePos := 0 to High(Channels[0]) do
  begin
    Channels[0][SamplePos] := 0.3 * Sin(2 * Pi * 220 * SamplePos / csSynthRate);
    Channels[1][SamplePos] := Channels[0][SamplePos];
  end;
  AssertTrue('clean', SynthSeamRatio(Channels) < 1);
  for SamplePos := 0 to 99 do
  begin
    Channels[0][High(Channels[0]) - 99 + SamplePos] := 0.9 * SamplePos / 99;
    Channels[1][High(Channels[1]) - 99 + SamplePos] := 0.9 * SamplePos / 99;
  end;
  AssertTrue('a click', SynthSeamRatio(Channels) > 1);
end;

procedure TTestNeuralSynthCheck.TestTempoWords;
var
  Level: TSynthCheckLevel;
  Words: string;
begin
  Words := SynthTempoWords(True, 72, 108, Level);
  AssertTrue('2/3 ' + Words, (Level = sclOk) and (Pos('2/3', Words) > 0) and (Pos('3+3+2', Words) > 0));
  Words := SynthTempoWords(True, 216.5, 108, Level);
  AssertTrue('double time ' + Words, (Level = sclOk) and (Pos('double time', Words) > 0));
  SynthTempoWords(True, 100, 108, Level);
  AssertTrue('a note', Level = sclNote);
  SynthTempoWords(False, 0, 108, Level);
  AssertTrue('none heard', Level = sclOk);
end;

var
  EditsFixture: TJSONObject = nil;

function CheckEdits: TJSONObject;
begin
  if EditsFixture = nil then EditsFixture := SynthFixtureJson('check-edits.json') as TJSONObject;
  Result := EditsFixture;
end;

// Where Expected and Actual (JSON) differ, '' when they are the same (numbers within 1e-9).
function JSONDifference(Expected, Actual: TJSONData; const Where: string): string;
var
  ItemPos: integer;
begin
  Result := '';
  if (Expected is TJSONNumber) and (Actual is TJSONNumber) then
  begin
    if Abs(Expected.AsFloat - Actual.AsFloat) > 1e-9 then Result := Where + ': ' + Expected.AsJSON + ' <> ' + Actual.AsJSON;
    Exit;
  end;
  if Expected.JSONType <> Actual.JSONType then Exit(Where + ': ' + Expected.AsJSON + ' <> ' + Actual.AsJSON);
  case Expected.JSONType of
    jtArray:
      begin
        if Expected.Count <> Actual.Count then Exit(Where + ': ' + Expected.AsJSON + ' <> ' + Actual.AsJSON);
        for ItemPos := 0 to Expected.Count - 1 do
        begin
          Result := JSONDifference(Expected.Items[ItemPos], Actual.Items[ItemPos], Where + '[' + IntToStr(ItemPos) + ']');
          if Result <> '' then Exit;
        end;
      end;
    jtObject:
      begin
        if Expected.Count <> Actual.Count then Exit(Where + ': ' + Expected.AsJSON + ' <> ' + Actual.AsJSON);
        for ItemPos := 0 to Expected.Count - 1 do
        begin
          if TJSONObject(Actual).Find(TJSONObject(Expected).Names[ItemPos]) = nil then
            Exit(Where + ': ' + Expected.AsJSON + ' <> ' + Actual.AsJSON);
          Result := JSONDifference(Expected.Items[ItemPos], TJSONObject(Actual).Find(TJSONObject(Expected).Names[ItemPos]),
            Where + '.' + TJSONObject(Expected).Names[ItemPos]);
          if Result <> '' then Exit;
        end;
      end;
  else
    if Expected.AsJSON <> Actual.AsJSON then Result := Where + ': ' + Expected.AsJSON + ' <> ' + Actual.AsJSON;
  end;
end;

// The edits of check-edits.json's scores, or only csDefaultEdits' unless IsFull, equal the original's.
procedure CheckEditsMatchPython(IsFull: boolean);
var
  Cases, Expected, Finding: TJSONObject;
  Edits, Ops: TJSONArray;
  CasePos, FindingPos, EditPos, EditCount: integer;
  Report: TSynthCheckReport;
  Where, Difference: string;
begin
  Cases := CheckEdits.Objects['cases'];
  EditCount := 0;
  for CasePos := 0 to Cases.Count - 1 do
  begin
    if not IsFull and not AnsiMatchText(Cases.Names[CasePos], csDefaultEdits) then Continue;
    Expected := Cases.Objects[Cases.Names[CasePos]];
    Report := KeptChecked(Expected.Objects['score'].AsJSON, Cases.Names[CasePos] + '.json');
    TAssert.AssertEquals(Cases.Names[CasePos] + ' verdict', Expected.Strings['verdict'], SynthCheckVerdict(Report));
    TAssert.AssertEquals(Cases.Names[CasePos] + ' findings', Expected.Arrays['findings'].Count, Length(Report.Findings));
    for FindingPos := 0 to High(Report.Findings) do
    begin
      Finding := Expected.Arrays['findings'].Objects[FindingPos];
      Where := Format('%s finding %d (%s)', [Cases.Names[CasePos], FindingPos, Finding.Strings['topic']]);
      TAssert.AssertEquals(Where + ' topic', Finding.Strings['topic'], Report.Findings[FindingPos].Topic);
      TAssert.AssertEquals(Where + ' fixes', Finding.Integers['fixes'], Length(Report.Findings[FindingPos].Fixes));
      Edits := Finding.Arrays['edits'];
      TAssert.AssertEquals(Where + ' edits', Edits.Count, Length(Report.Findings[FindingPos].Edits));
      for EditPos := 0 to Edits.Count - 1 do
      begin
        TAssert.AssertEquals(Where + ' fix of edit', Edits.Objects[EditPos].Integers['fix'], Report.Findings[FindingPos].Edits[EditPos].FixIndex);
        TAssert.AssertEquals(Where + ' label', Edits.Objects[EditPos].Strings['label'], Report.Findings[FindingPos].Edits[EditPos].EditLabel);
        Ops := GetJSON(Report.Findings[FindingPos].Edits[EditPos].Ops) as TJSONArray;
        try
          Difference := JSONDifference(Edits.Objects[EditPos].Arrays['ops'], Ops, 'ops');
        finally
          Ops.Free;
        end;
        TAssert.AssertEquals(Where + ' ' + Edits.Objects[EditPos].Strings['label'], '', Difference);
        Inc(EditCount);
      end;
    end;
  end;
  if IsFull then TAssert.AssertTrue('edits compared', EditCount >= 20)
  else TAssert.AssertTrue('edits compared', EditCount >= 2);
end;

procedure TTestNeuralSynthCheck.TestEditsMatchPython;
begin
  CheckEditsMatchPython(False);
end;

procedure TTestNeuralSynthCheckSlow.TestEditsMatchPython;
begin
  CheckEditsMatchPython(True);
end;


procedure TTestNeuralSynthCheck.TestSpectrogramMatchesPython;
var
  Expected: TJSONObject;
  Values: TJSONArray;
  Report: TSynthCheckReport;
  ValuePos, Shown: integer;
  Python, Largest: Double;
begin
  Expected := CheckEdits.Objects['spectrogram'];
  Report := KeptChecked(Expected.Objects['score'].AsJSON, 'loop_check.json');
  AssertEquals('rows', Expected.Integers['rows'], Report.Spectrogram.Rows);
  AssertEquals('columns', Expected.Integers['columns'], Report.Spectrogram.Columns);
  AssertEquals('hop', Expected.Integers['hop'], Report.Spectrogram.Hop);
  Values := Expected.Arrays['db'];
  AssertEquals('values', Values.Count, Length(Report.Spectrogram.Db));
  Largest := 0;
  Shown := 0;
  for ValuePos := 0 to Values.Count - 1 do
  begin
    Python := Values.Floats[ValuePos];
    // Below the picture's range both are the same colour; the fixture keeps 6 decimals.
    if Max(Python, Report.Spectrogram.Db[ValuePos]) < csSynthSpectrogramLowDb then Continue;
    Inc(Shown);
    Largest := Max(Largest, Abs(Python - Report.Spectrogram.Db[ValuePos]));
  end;
  WriteLn(Format('loop_check spectrogram: %d values in the shown range, largest difference %.3g dB', [Shown, Largest]));
  AssertTrue(Format('largest difference %.3g dB over %d values shown', [Largest, Shown]), Largest <= 1e-3);
  AssertTrue('values shown', Shown > Values.Count div 2);
end;

var
  CompareFixture: TJSONObject = nil;

function CheckCompare: TJSONObject;
begin
  if CompareFixture = nil then CompareFixture := SynthFixtureJson('check-compare.json') as TJSONObject;
  Result := CompareFixture;
end;

procedure TTestNeuralSynthCheck.TestCompareMatchesPython;
var
  Pair: TJSONObject;
  PairPos, RowPos, Hop: integer;
  Reports: array[0..1] of TSynthCheckReport;
  Docs: array[0..1] of TJSONObject;
  Rows, Expected: TJSONArray;
  Render: TSynthRender;
  Picture: TNNetVolume;
  Side: integer;
  Where: string;
begin
  for PairPos := 0 to CheckCompare.Arrays['pairs'].Count - 1 do
  begin
    Pair := CheckCompare.Arrays['pairs'].Objects[PairPos];
    Hop := Pair.Integers['hop'];
    for Side := 0 to 1 do
      with Pair.Objects[Copy('ab', Side + 1, 1)] do
        Reports[Side] := SynthKeptCheck(Objects['score'].AsJSON, Strings['name'] + '.json', '', Hop, Render);
    Docs[0] := SynthCheckJSON(Reports[0]);
    Docs[1] := SynthCheckJSON(Reports[1]);
    Rows := SynthCheckCompareJSON(Docs[0], Docs[1]);
    Picture := SynthCheckPicture(Reports);
    try
      Where := Pair.Objects['a'].Strings['name'] + ' vs ' + Pair.Objects['b'].Strings['name'];
      Expected := Pair.Arrays['table'];
      AssertEquals(Where + ' rows', Expected.Count, Rows.Count);
      for RowPos := 0 to Expected.Count - 1 do
        AssertEquals(Where + ' row ' + IntToStr(RowPos), Expected.Objects[RowPos].AsJSON, Rows.Objects[RowPos].AsJSON);
      AssertEquals(Where + ' text', StringReplace(Pair.Strings['text'], #10, LineEnding, [rfReplaceAll]),
        SynthCheckCompareText(Docs[0], Docs[1]));
      AssertEquals(Where + ' picture width', Pair.Integers['width'], Picture.SizeX);
      AssertEquals(Where + ' picture height', Pair.Integers['height'], Picture.SizeY);
      WriteLn(Format('%s: %d rows and the text equal the original''s; picture %d x %d', [Where, Rows.Count, Picture.SizeX,
        Picture.SizeY]));
    finally
      Picture.Free;
      Rows.Free;
      Docs[0].Free;
      Docs[1].Free;
    end;
  end;
end;

// A fact's value as text, numbers as floats (Python's -28.0 and this port's -28 alike), lists item by item.
function ValuesText(Data: TJSONData): string;
var
  ItemPos: integer;
begin
  if Data is TJSONArray then
  begin
    Result := '[';
    for ItemPos := 0 to Data.Count - 1 do Result := Result + ValuesText(Data.Items[ItemPos]) + ' ';
    Result := Result + ']';
  end
  else if Data is TJSONNumber then Result := FloatToStr(Data.AsFloat, SynthFormatSettings)
  else Result := Data.AsJSON;
end;

procedure TTestNeuralSynthCheck.TestAudioCheckMatchesPython;
const
  // The audio check's words for the original's (it names the video program and its volume 0).
  csAudioRewordings: array[0..1, 0..1] of string = (
    ('schu-video-generator plays it at -28 LUFS (volume 0), as measured here',
     'the check measures it at -28 LUFS, the level Synth renders music at'),
    ('(schu-video-generator turns it down to -28 LUFS but cannot undo clipping)',
     '(turning it down to -28 LUFS cannot undo clipping)'));
var
  Expected, Doc, Facts: TJSONObject;
  WavName, Text: string;
  Render: TSynthRender;
  Samples: TSynthChannels;
  SampleRate, NamePos, RewordPos, RowPos, ColumnPos, ChannelPos, Differing, Largest, Python: integer;
  Report: TSynthCheckReport;
  Names: TStringList;
  Values: TSynthSignal;
  Reference, WorstDb, WorstShare: Double;
  Picture: TNNetVolume;
  Colour: array[0..2] of byte;
  Row: string;
begin
  Expected := CheckCompare.Objects['audio'];
  WavName := IncludeTrailingPathDelimiter(GetTempDir(False)) + 'loop_check.wav';
  // The render of the check of loop_check (TestLoopCheckMatchesPython's, TestSpectrogramMatchesPython's).
  SynthKeptCheck(Expected.Objects['score'].AsJSON, 'loop_check.json', '', 0, Render);
  SynthWriteRenderWav(WavName, Render);
  try
    AssertEquals('the WAV the original checked', Expected.Strings['wav_sha1'], SHA1Print(SHA1File(WavName)));
    Samples := SynthReadWav(WavName, SampleRate);
  finally
    DeleteFile(WavName);
  end;
  AssertEquals('rate', csSynthRate, SampleRate);
  Report := SynthCheckAudio(Samples, 'loop_check', Expected.Integers['hop'], csTestThreads, nil);
  Text := Expected.Strings['text'];
  for RewordPos := 0 to High(csAudioRewordings) do
    Text := StringReplace(Text, csAudioRewordings[RewordPos, 0], csAudioRewordings[RewordPos, 1], [rfReplaceAll]);
  AssertEquals('text', StringReplace(Text, #10, LineEnding, [rfReplaceAll]), SynthCheckText(Report));
  AssertEquals('verdict', Expected.Objects['report'].Strings['verdict'], SynthCheckVerdict(Report));
  Names := TStringList.Create;
  try
    NumbersOf(Report, Names, Values);
    WorstDb := 0;
    WorstShare := 0;
    for NamePos := 0 to Names.Count - 1 do
    begin
      AssertTrue(Names[NamePos] + ' in the original''s', JsonNumber(Expected.Objects['report'], Names[NamePos], Reference));
      if IsShare(Names[NamePos]) then WorstShare := Max(WorstShare, Abs(Values[NamePos] - Reference))
      else WorstDb := Max(WorstDb, Abs(Values[NamePos] - Reference));
      if IsShare(Names[NamePos]) then AssertEquals(Names[NamePos], Reference, Values[NamePos], csExactShare)
      else AssertEquals(Names[NamePos], Reference, Values[NamePos], csExactDb);
    end;
    WriteLn(Format('loop_check.wav: %d numbers, largest differences %.2e dB, %.2e of a share', [Names.Count, WorstDb,
      WorstShare]));
  finally
    Names.Free;
  end;
  Doc := SynthCheckJSON(Report);
  try
    AssertEquals('kind', 'audio', Doc.Strings['kind']);
    Facts := Expected.Objects['rounded_facts'];
    AssertEquals('fact count', Facts.Count, Doc.Objects['facts'].Count);
    for NamePos := 0 to Facts.Count - 1 do
    begin
      AssertEquals('fact ' + IntToStr(NamePos), Facts.Names[NamePos], Doc.Objects['facts'].Names[NamePos]);
      // Rounded as the original's: the same values (the numbers above agree far inside the rounding);
      // a whole number is written without ".0" here.
      AssertEquals('fact ' + Facts.Names[NamePos], ValuesText(Facts.Items[NamePos]), ValuesText(Doc.Objects['facts'].Items[NamePos]));
    end;
  finally
    Doc.Free;
  end;
  Picture := SynthCheckPicture([Report]);
  try
    AssertEquals('picture width', Expected.Integers['width'], Picture.SizeX);
    AssertEquals('picture height', Expected.Integers['height'], Picture.SizeY);
  finally
    Picture.Free;
  end;
  // The colours of the spectrogram as drawn, against the original's colours of its own levels.
  AssertEquals('colour rows', Expected.Arrays['colours'].Count, Report.Spectrogram.Rows);
  Differing := 0;
  Largest := 0;
  for RowPos := 0 to Report.Spectrogram.Rows - 1 do
  begin
    Row := Expected.Arrays['colours'].Strings[RowPos];
    AssertEquals('colour columns', Length(Row), 6 * Report.Spectrogram.Columns);
    for ColumnPos := 0 to Report.Spectrogram.Columns - 1 do
    begin
      SynthSpectrogramColour(Report.Spectrogram.Db[RowPos * Report.Spectrogram.Columns + ColumnPos], Colour[0], Colour[1],
        Colour[2]);
      for ChannelPos := 0 to 2 do
      begin
        Python := StrToInt('$' + Copy(Row, 6 * ColumnPos + 2 * ChannelPos + 1, 2));
        if Python <> Colour[ChannelPos] then Inc(Differing);
        Largest := Max(Largest, Abs(Python - Colour[ChannelPos]));
      end;
    end;
  end;
  WriteLn(Format('loop_check.wav spectrogram: %d of %d colour values differ, by at most %d', [Differing,
    3 * Report.Spectrogram.Rows * Report.Spectrogram.Columns, Largest]));
  AssertTrue(Format('colours within 1 (largest %d)', [Largest]), Largest <= 1);
end;

procedure TTestNeuralSynthCheck.TestRecordingFigures;
const
  csStep = 1 / 32768;
  csTopHz: array[0..3] of integer = (30, 100, 440, 600);

  // 16-bit samples of a tone, cut off at full scale.
  function Tone(SampleRate: integer; Seconds, Hz, Amplitude: Double): TSynthSignal;
  var
    SamplePos: integer;
  begin
    Result := nil;
    SetLength(Result, Round(SampleRate * Seconds));
    for SamplePos := 0 to High(Result) do
      Result[SamplePos] := Round(32767 * EnsureRange(Amplitude * Sin(2 * Pi * Hz * SamplePos / SampleRate), -1, 1)) * csStep;
  end;

  function Checked(const Channels: array of TSynthSignal; SampleRate: integer): TSynthCheckReport;
  var
    Samples: TSynthChannels;
    ChannelPos: integer;
  begin
    SetLength(Samples, Length(Channels));
    for ChannelPos := 0 to High(Channels) do Samples[ChannelPos] := Channels[ChannelPos];
    Result := SynthCheckRecording(Samples, SampleRate, csStep, nil);
  end;

var
  Report: TSynthCheckReport;
  Fft: TSynthFFT;
  Samples: TSynthChannels;
  Quiet: TSynthSignal;
  Noise: TSynthRandom;
  SamplePos, HzPos: integer;
begin
  // 997 Hz at -20 dBFS on both sides is -20 LUFS (EBU Tech 3341); with one side turned over, a mono mix is silent.
  Report := Checked([Tone(44100, 5, 997, 0.1), Tone(44100, 5, 997, -0.1)], 44100);
  AssertEquals('LUFS', -20, Report.Facts.FileLufs, 0.05);
  AssertEquals('dBTP', -20, Report.Facts.TruePeak, 0.05);
  AssertEquals('voice share', 1, Report.Facts.VoiceShare, 0.001);
  AssertEquals('blocks', 3, Length(Report.Facts.BarVoiceDb));
  AssertEquals('voice level at -28 LUFS', -26.2, Report.Facts.BarVoiceDb[0], 0.1);
  AssertEquals('findings', 0, Length(Report.Findings));
  // Round tops at full scale are not clipped, flat ones are, at any pitch.
  for HzPos in csTopHz do
  begin
    AssertEquals('round tops', 0, Checked([Tone(48000, 1, HzPos, 1)], 48000).Facts.ClippedRuns);
    AssertEquals('flat tops', 2 * HzPos, Checked([Tone(48000, 1, HzPos, 1.05)], 48000).Facts.ClippedRuns);
  end;
  AssertEquals('both sides cut at once', 200, Checked([Tone(48000, 1, 100, 1.05), Tone(48000, 1, 100, 1.2)], 48000).Facts.ClippedRuns);
  // 10 s of 30 are 20 dB louder.
  Quiet := Tone(48000, 30, 440, 0.02);
  for SamplePos := 480000 to 959999 do Quiet[SamplePos] := 10 * Quiet[SamplePos];
  Report := Checked([Quiet], 48000);
  for SamplePos := 0 to High(Report.Facts.BarVoiceDb) do
    AssertEquals('loud block ' + IntToStr(SamplePos), (SamplePos >= 5) and (SamplePos < 10),
      Report.Facts.BarVoiceDb[SamplePos] > csSynthCheckVoiceBarLimitDb);
  Report := Checked([Tone(8000, 0.2, 997, 0.1)], 8000);
  AssertTrue('no loudness', IsInfinite(Report.Facts.FileLufs) and (Report.Facts.BarVoiceDb = nil));
  AssertTrue('no highs at 8 kHz', IsNan(Report.Facts.HighsDb));
  Report := Checked([Tone(48000, 1, 997, 0)], 48000);
  AssertTrue('silent', IsInfinite(Report.Facts.TruePeak) and (Report.Spectrogram.Columns = 0));
  // The recursive filters against the original's filter by FFT, on noise.
  SynthRandomInit(Noise, 'recording');
  SetLength(Samples, 2);
  for HzPos := 0 to 1 do Samples[HzPos] := SynthRandomUniforms(Noise, 20 * csSynthRate, -0.3, 0.3);
  Fft := Default(TSynthFFT);
  AssertEquals('both loudness filters', SynthIntegratedLoudness(Fft, Samples), SynthRecordingLoudness(Samples), 0.01);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthCheck.TestWavReaderRefuses;
var
  FileName: string;
  SampleRate: integer;
  Refused: boolean;
begin
  FileName := IncludeTrailingPathDelimiter(GetTempDir(False)) + 'not_a_sound.wav';
  SynthWriteTextFile(FileName, 'not a sound' + LineEnding);
  Refused := False;
  try
    try
      SynthReadWav(FileName, SampleRate);
    except
      on E: ESynthWavUnreadable do
      begin
        Refused := True;
        AssertEquals('reason', 'not a WAV file (no RIFF header)', E.Message);
      end;
    end;
  finally
    DeleteFile(FileName);
  end;
  AssertTrue('refused', Refused);
  AssertEquals('the original''s words start so', 'cannot read sound file ', CheckCompare.Strings['refusal']);
end;

// A WAV file of the given header and data bytes (little-endian, as written on x86).
procedure WriteTinyWav(const FileName: string; FormatTag, Channels: word; Rate: longword; Bits: word;
  const Data: array of byte);
var
  Stream: TFileStream;
  Size, ByteRate: longword;
  Align: word;
begin
  Stream := TFileStream.Create(FileName, fmCreate);
  try
    Size := 36 + Length(Data);
    Align := Channels * Bits div 8;
    ByteRate := Rate * Align;
    Stream.WriteBuffer('RIFF', 4);
    Stream.WriteBuffer(Size, 4);
    Stream.WriteBuffer('WAVEfmt ', 8);
    Size := 16;
    Stream.WriteBuffer(Size, 4);
    Stream.WriteBuffer(FormatTag, 2);
    Stream.WriteBuffer(Channels, 2);
    Stream.WriteBuffer(Rate, 4);
    Stream.WriteBuffer(ByteRate, 4);
    Stream.WriteBuffer(Align, 2);
    Stream.WriteBuffer(Bits, 2);
    Stream.WriteBuffer('data', 4);
    Size := Length(Data);
    Stream.WriteBuffer(Size, 4);
    if Length(Data) > 0 then Stream.WriteBuffer(Data[0], Length(Data));
  finally
    Stream.Free;
  end;
end;

procedure TTestNeuralSynthCheck.TestWavReaderRefusals;
var
  FileName: string;
  SampleRate: integer;

  procedure AssertRefused(const Name, Part: string; MaxChannels: integer);
  var
    Reason: string;
  begin
    Reason := '';
    try
      SynthReadWav(FileName, SampleRate, 32768, MaxChannels);
    except
      on E: ESynthWavUnreadable do Reason := E.Message;
    end;
    AssertHas(Name, Part, Reason);
  end;

begin
  FileName := IncludeTrailingPathDelimiter(GetTempDir(False)) + 'tiny.wav';
  try
    WriteTinyWav(FileName, 1, 1, 1, 16, [0, 0, 1, 0]);
    AssertRefused('rate 1', 'its sample rate is 1 Hz; it must be 1000 to 768000 Hz', 0);
    WriteTinyWav(FileName, 1, 3, 48000, 16, [0, 0, 1, 0, 2, 0]);
    AssertRefused('3 channels', 'it has 3 channels; at most 2 are read', 2);
    // A float32 quiet NaN ($7FC00000) after a 0.
    WriteTinyWav(FileName, 3, 1, 48000, 32, [0, 0, 0, 0, 0, 0, $C0, $7F]);
    AssertRefused('NaN', 'its samples include NaN or infinity', 0);
  finally
    DeleteFile(FileName);
  end;
end;

initialization
  RegisterTest(TTestNeuralSynthCheck);
  if SynthSlowTests then RegisterTest(TTestNeuralSynthCheckSlow);

finalization
  FreeAndNil(CheckFixture);
  FreeAndNil(RenderFixture);
  FreeAndNil(EditsFixture);
  FreeAndNil(CompareFixture);
end.
