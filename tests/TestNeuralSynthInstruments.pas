unit TestNeuralSynthInstruments;
(*
Tests for the sounds of the 27 Synth instruments (neuralsynthinstruments,
neuralsynthblocks, neuralsynthadditive): each against
tests/fixtures/synth/instruments.json by the file's own rules (12 exact within
exact_rule, 15 random inside the widened range for 3 seeds each), then by
properties: pitch, length, level, same seed same samples, different seeds
differ, every setting at both ends, a slurred phrase of the lead, refusals.
The call per instrument is the fixture tool's (tools/synth_fixture.py).
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}

interface

uses
  Classes, SysUtils, Math, fpcunit, testregistry, fpjson, jsonparser,
  neuralsynthdsp, neuralsynthadditive, neuralsynthinstruments, neuralsynththeory, SynthMeasures;

type
  TTestNeuralSynthInstruments = class(TTestCase)
  published
    procedure TestTableMatchesFixture;
    procedure TestExactInstruments;
    // Non-default notes and phrases of the exact instruments against the Python original.
    procedure TestExactNonDefaults;
    procedure TestRandomInstruments;
    procedure TestPitch;
    procedure TestLengthFollowsDuration;
    procedure TestLevelSane;
    procedure TestSameSeedSameSamples;
    // A result assigned to a variable that already holds a longer sound equals a fresh one.
    procedure TestReusedResultVariable;
    procedure TestDifferentSeedsDiffer;
    procedure TestSettingEnds;
    procedure TestLeadPhrase;
    procedure TestRefusals;
  end;

implementation

const
  csFixtureNote = 57; // A3, 220 Hz
  csFixtureHeld = 0.5;
  csPadNotes: array[0..2] of integer = (57, 60, 64);
  csPadSub = 45;
  csSeedVariants = 3;
  // Peak limits per kind: a note at most 2 (sub with third 1: 1.34); static, RMS about 1, at most 5;
  // a pad's waves (RMS 1, crest near 5) with air 1 and sub 0.5 add up to 8.04: at most 10.
  csNotePeakLimit = 2.0;
  csStaticPeakLimit = 5.0;
  csPadPeakLimit = 10.0;

var
  InstrumentsFixture: TJSONObject = nil;

// tests/fixtures/synth/instruments.json, parsed once (run from the repo root or from tests/).
function Fixture: TJSONObject;
var
  Path: string;
  Text: TStringStream;
begin
  if InstrumentsFixture <> nil then Exit(InstrumentsFixture);
  Path := 'fixtures' + DirectorySeparator + 'synth' + DirectorySeparator + 'instruments.json';
  if not FileExists(Path) then
    Path := 'tests' + DirectorySeparator + Path;
  if not FileExists(Path) then
    raise Exception.Create('Fixture not found: synth/instruments.json (run tools/synth_fixture.py).');
  Text := TStringStream.Create('');
  try
    Text.LoadFromFile(Path);
    InstrumentsFixture := GetJSON(Text.DataString) as TJSONObject;
  finally
    Text.Free;
  end;
  Result := InstrumentsFixture;
end;

function FixtureCases: TJSONArray;
begin
  Result := Fixture.Arrays['instruments'];
end;

// Samples of a note held Held seconds plus its ring (render.py: int((held + ring) * RATE)).
function NoteSampleCount(Instrument: TSynthInstrument; const Settings: TSynthSettingValues; Held: Double): integer;
var
  Ring: Double;
begin
  Ring := 0.0;
  if Instrument.SettingIndex('ring') >= 0 then Ring := Instrument.SettingValue(Settings, 'ring');
  Result := Trunc((Held + Ring) * csSynthRate);
end;

{ The fixture tool's call: a drum held 0.5 s, a note A3 held 0.5 s plus its ring, a pad's
  wave of A3 C4 E4 with sub A2. Variant: the drum's seed shift, the pad's seed text. }
function FixtureSound(var Fft: TSynthFFT; Instrument: TSynthInstrument; const Settings: TSynthSettingValues;
  Variant: integer; Held: Double = csFixtureHeld): TSynthChannels;
begin
  case Instrument.Kind of
    sikDrum: Result := Instrument.Hit(Fft, Settings, Held, Variant);
    sikNote: Result := Instrument.Note(Fft, SynthNoteHz(csFixtureNote),
      NoteSampleCount(Instrument, Settings, Held), Settings);
  else
    Result := Instrument.PadLayers(Fft, Settings, csPadNotes, csPadSub,
      Format('studio:%d:fixture', [Variant + 1])).Wave;
  end;
end;

function ExpectedCall(Instrument: TSynthInstrument): string;
begin
  case Instrument.Kind of
    sikDrum: Result := 'make(defaults, 0.5)';
    sikNote: Result := Format('make(_hz(57), %d, defaults)',
      [NoteSampleCount(Instrument, Instrument.DefaultSettings, csFixtureHeld)]);
  else
    Result := 'render._pad_layers(defaults, notes (57, 60, 64), sub 45, seed ''studio:1:fixture''): ' +
      'the PAD_TABLE wave, stereo';
  end;
end;

function AllFinite(const Channels: TSynthChannels): boolean;
var
  ChannelPos, SamplePos: integer;
begin
  Result := Length(Channels) > 0;
  for ChannelPos := 0 to High(Channels) do
    for SamplePos := 0 to High(Channels[ChannelPos]) do
      if IsNan(Channels[ChannelPos][SamplePos]) or IsInfinite(Channels[ChannelPos][SamplePos]) then Exit(False);
end;

function ChannelsPeak(const Channels: TSynthChannels): Double;
var
  ChannelPos: integer;
begin
  Result := 0;
  for ChannelPos := 0 to High(Channels) do Result := Max(Result, SynthPeak(Channels[ChannelPos]));
end;

{ '' when Sound is finite and its peak fits its kind: a drum (not static) scaled to
  exactly 1, static at most csStaticPeakLimit, a note in (1e-3, 2], a pad in (1e-3, 10]. }
function LevelProblem(Instrument: TSynthInstrument; const Sound: TSynthChannels): string;
var
  Peak: Double;
begin
  Result := '';
  if not AllFinite(Sound) then Exit('NaN or Inf');
  Peak := ChannelsPeak(Sound);
  if (Instrument.Kind = sikDrum) and (Instrument.Name <> 'static') then
  begin
    if Abs(Peak - 1) > 1e-12 then Result := Format('peak %.15g, not 1', [Peak]);
  end
  else if Instrument.Name = 'static' then
  begin
    if (Peak <= 1e-3) or (Peak > csStaticPeakLimit) then Result := Format('peak %.4g', [Peak]);
  end
  else if Instrument.Kind = sikNote then
  begin
    if (Peak <= 1e-3) or (Peak > csNotePeakLimit) then Result := Format('peak %.4g', [Peak]);
  end
  else if (Peak <= 1e-3) or (Peak > csPadPeakLimit) then
    Result := Format('peak %.4g', [Peak]);
end;

function BitEqual(const A, B: TSynthChannels): boolean;
var
  ChannelPos: integer;
begin
  Result := Length(A) = Length(B);
  if not Result then Exit;
  for ChannelPos := 0 to High(A) do
  begin
    if Length(A[ChannelPos]) <> Length(B[ChannelPos]) then Exit(False);
    if (Length(A[ChannelPos]) > 0) and
      not CompareMem(@A[ChannelPos][0], @B[ChannelPos][0], Length(A[ChannelPos]) * SizeOf(Double)) then Exit(False);
  end;
end;

// Hz of the strongest rfft bin above 0 Hz, and the bin width.
function StrongestHz(var Fft: TSynthFFT; const X: TSynthSignal; out BinHz: Double): Double;
var
  Re, Im: TSynthSignal;
  BinPos, BestPos: integer;
  Best: Double;
begin
  SynthRealFFT(Fft, X, Re, Im);
  BestPos := 1;
  Best := -1;
  for BinPos := 1 to High(Re) do
    if Sqr(Re[BinPos]) + Sqr(Im[BinPos]) > Best then
    begin
      Best := Sqr(Re[BinPos]) + Sqr(Im[BinPos]);
      BestPos := BinPos;
    end;
  BinHz := csSynthRate / Length(X);
  Result := BestPos * BinHz;
end;

// Whether Hz lies within half a semitone (or 1.5 bins) of Expected.
function NearPitch(Hz, Expected, BinHz: Double): boolean;
begin
  Result := Abs(Hz - Expected) <= Max(Expected * (Power(2, 1 / 24) - 1), 1.5 * BinHz);
end;

procedure TTestNeuralSynthInstruments.TestTableMatchesFixture;
var
  CasePos, SoundCount: integer;
  Item: TJSONObject;
  Instrument: TSynthInstrument;
begin
  AssertEquals('instruments in the fixture', 27, FixtureCases.Count);
  AssertEquals('instruments in the table', 27, SynthInstrumentCount);
  AssertEquals('band edges', 9, Fixture.Arrays['band_edges_hz'].Count);
  AssertEquals('exact rule: peak, rms, centroid', 'relative 1e-5', Fixture.Objects['exact_rule'].Strings['peak, rms, centroid_hz']);
  AssertEquals('exact rule: shares', 'absolute 1e-6', Fixture.Objects['exact_rule'].Strings['band_shares, energy_quarters']);
  SoundCount := 0;
  for CasePos := 0 to FixtureCases.Count - 1 do
  begin
    Item := FixtureCases.Objects[CasePos];
    Instrument := SynthInstrumentNamed(Item.Strings['name']);
    AssertEquals(Item.Strings['name'] + ' kind', Item.Strings['kind'], csSynthKindNames[Instrument.Kind]);
    AssertEquals(Item.Strings['name'] + ' call', Item.Strings['call'], ExpectedCall(Instrument));
    case Instrument.Kind of
      sikDrum: if Assigned(Instrument.HitSound) then Inc(SoundCount);
      sikNote: if Assigned(Instrument.NoteSound) then Inc(SoundCount);
      sikPad: if Length(Instrument.Harmonics) > 0 then Inc(SoundCount);
    end;
  end;
  AssertEquals('instruments with a sound', 27, SoundCount);
end;

procedure TTestNeuralSynthInstruments.TestExactInstruments;
var
  Fft: TSynthFFT;
  CasePos, ExactCount: integer;
  Item: TJSONObject;
  Instrument: TSynthInstrument;
  Errors, Largest: TSynthExactErrors;
begin
  Fft := Default(TSynthFFT);
  Largest := Default(TSynthExactErrors);
  ExactCount := 0;
  for CasePos := 0 to FixtureCases.Count - 1 do
  begin
    Item := FixtureCases.Objects[CasePos];
    if Item.Strings['compare'] <> 'exact' then Continue;
    Inc(ExactCount);
    Instrument := SynthInstrumentNamed(Item.Strings['name']);
    Errors := SynthExactErrors(SynthMeasuresOf(Fft, FixtureSound(Fft, Instrument, Instrument.DefaultSettings, 0), false),
      SynthMeasuresFromJson(Item.Objects['reference']));
    WriteLn(Format('synth exact %-13s peak %.1e rms %.1e centroid %.1e (relative, 1e-5); bands %.1e quarters %.1e (absolute, 1e-6)',
      [Instrument.Name, Errors.Peak, Errors.Rms, Errors.Centroid, Errors.BandShare, Errors.Quarter]));
    Largest.Peak := Max(Largest.Peak, Errors.Peak);
    Largest.Rms := Max(Largest.Rms, Errors.Rms);
    Largest.Centroid := Max(Largest.Centroid, Errors.Centroid);
    Largest.BandShare := Max(Largest.BandShare, Errors.BandShare);
    Largest.Quarter := Max(Largest.Quarter, Errors.Quarter);
    AssertTrue(Instrument.Name + ': samples or channels differ', Errors.SamplesEqual);
    AssertTrue(Format('%s outside exact_rule: peak %.2e rms %.2e centroid %.2e bands %.2e quarters %.2e',
      [Instrument.Name, Errors.Peak, Errors.Rms, Errors.Centroid, Errors.BandShare, Errors.Quarter]), Errors.Passed);
  end;
  WriteLn(Format('synth exact: %d instruments, largest peak %.1e rms %.1e centroid %.1e bands %.1e quarters %.1e',
    [ExactCount, Largest.Peak, Largest.Rms, Largest.Centroid, Largest.BandShare, Largest.Quarter]));
  AssertEquals('exact instruments', 12, ExactCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestExactNonDefaults;
type
  TNoteCase = record
    Name: string;
    Midi, SampleCount: integer;
    Changes: string;         // setting=value pairs, ';' between them
    PhraseNotes: integer;    // 0, 1 or 2 slurred notes from csPhrases
    Peak, Rms: Double;
  end;
const
  { Python original at d809763: INSTRUMENTS[name].make(_hz(midi), n, defaults with the changes[, phrase=...]),
    peak = abs(y).max(), rms = sqrt(mean(y**2)), printed to 12 digits (the S4 review's oracle cases). }
  csCases: array[0..11] of TNoteCase = (
    (Name: 'pluck'; Midi: 108; SampleCount: 240; Changes: 'tone=800'; PhraseNotes: 0; Peak: 0.00850776374604; Rms: 0.00437297210691),
    (Name: 'pluck'; Midi: 24; SampleCount: 480000; Changes: 'decay=1.5;bright=1'; PhraseNotes: 0; Peak: 0.680913394497; Rms: 0.113000493947),
    (Name: 'piano'; Midi: 108; SampleCount: 480000; Changes: 'decay=3'; PhraseNotes: 0; Peak: 0.350288654256; Rms: 0.085702061879),
    (Name: 'piano'; Midi: 24; SampleCount: 240; Changes: 'tone=6000'; PhraseNotes: 0; Peak: 0.264866333824; Rms: 0.173602818401),
    (Name: 'analog_bass'; Midi: 24; SampleCount: 96000; Changes: 'tone=4000'; PhraseNotes: 0; Peak: 1.0; Rms: 0.099586402624),
    (Name: 'analog_bass'; Midi: 45; SampleCount: 240; Changes: 'snap=0.5;detune=30'; PhraseNotes: 0; Peak: 1.0; Rms: 0.5780812058),
    (Name: 'fm_pluck'; Midi: 108; SampleCount: 240; Changes: 'tone=6000;index=5'; PhraseNotes: 0; Peak: 0.210982105244; Rms: 0.105213201055),
    (Name: 'fm_pluck'; Midi: 24; SampleCount: 480000; Changes: 'decay=1'; PhraseNotes: 0; Peak: 0.470486727279; Rms: 0.0273406891729),
    (Name: 'sub'; Midi: 24; SampleCount: 480000; Changes: 'third=1;decay=2'; PhraseNotes: 0; Peak: 1.33704474968; Rms: 0.185922159197),
    (Name: 'soft_lead'; Midi: 24; SampleCount: 480000; Changes: 'vibrato=50;vibrato_delay=3;vibrato_speed=10'; PhraseNotes: 0;
      Peak: 0.515401181506; Rms: 0.307506715937),
    (Name: 'soft_lead'; Midi: 57; SampleCount: 48000; Changes: ''; PhraseNotes: 1; Peak: 0.681309516707; Rms: 0.439314972954),
    (Name: 'soft_lead'; Midi: 57; SampleCount: 48000; Changes: ''; PhraseNotes: 2; Peak: 0.673472592938; Rms: 0.440045486661));
  // Phrase 1: +7 at 24000, glide 2400. Phrase 2: -12 at 1000 gliding 1 s, then +5 at 40000, glide 480.
  csPhraseStarts: array[1..2, 0..1] of integer = ((24000, 0), (1000, 40000));
  csPhraseSemitones: array[1..2, 0..1] of Double = ((7, 0), (-12, 5));
  csPhraseGlides: array[1..2, 0..1] of integer = ((2400, 0), (48000, 480));
var
  Fft: TSynthFFT;
  CasePos, NotePos, ChangePos: integer;
  Instrument: TSynthInstrument;
  Settings: TSynthSettingValues;
  Phrase: TSynthPhrase;
  ChangeList: TStringArray;
  PointFormat: TFormatSettings;
  Sound: TSynthSignal;
  Largest: Double;
begin
  Fft := Default(TSynthFFT);
  PointFormat := DefaultFormatSettings;
  PointFormat.DecimalSeparator := '.';
  Largest := 0;
  for CasePos := 0 to High(csCases) do
    with csCases[CasePos] do
    begin
      Instrument := SynthInstrumentNamed(Name);
      Settings := Instrument.DefaultSettings;
      if Changes <> '' then
      begin
        ChangeList := Changes.Split([';']);
        for ChangePos := 0 to High(ChangeList) do
          Settings[Instrument.SettingIndex(ChangeList[ChangePos].Split(['='])[0])] :=
            StrToFloat(ChangeList[ChangePos].Split(['='])[1], PointFormat);
      end;
      Phrase := nil;
      SetLength(Phrase, PhraseNotes);
      for NotePos := 0 to PhraseNotes - 1 do
      begin
        Phrase[NotePos].StartSample := csPhraseStarts[PhraseNotes, NotePos];
        Phrase[NotePos].Semitones := csPhraseSemitones[PhraseNotes, NotePos];
        Phrase[NotePos].GlideSamples := csPhraseGlides[PhraseNotes, NotePos];
      end;
      Sound := Instrument.Note(Fft, SynthNoteHz(Midi), SampleCount, Settings, '', Phrase)[0];
      AssertEquals(Name + ' samples', SampleCount, Length(Sound));
      Largest := Max(Largest, Max(Abs(SynthPeak(Sound) / Peak - 1), Abs(SynthRms(Sound) / Rms - 1)));
      AssertTrue(Format('%s MIDI %d %s: peak %.12g against %.12g, rms %.12g against %.12g', [Name, Midi, Changes,
        SynthPeak(Sound), Peak, SynthRms(Sound), Rms]),
        (Abs(SynthPeak(Sound) / Peak - 1) <= 1e-6) and (Abs(SynthRms(Sound) / Rms - 1) <= 1e-6));
    end;
  // Sample counts of a setting plus a tail (the original's int((gate + 0.03) * RATE), int((sweep + 0.07) * RATE)).
  Settings := SynthInstrumentNamed('gated_snare').DefaultSettings;
  Settings[SynthInstrumentNamed('gated_snare').SettingIndex('gate')] := 0.08;
  AssertEquals('gated_snare gate 0.08', 5280, Length(SynthInstrumentNamed('gated_snare').Hit(Fft, Settings, 0.5)[0]));
  Settings[SynthInstrumentNamed('gated_snare').SettingIndex('gate')] := 0.6;
  AssertEquals('gated_snare gate 0.6', 30240, Length(SynthInstrumentNamed('gated_snare').Hit(Fft, Settings, 0.5)[0]));
  Settings := SynthInstrumentNamed('pulsar').DefaultSettings;
  Settings[SynthInstrumentNamed('pulsar').SettingIndex('sweep')] := 0.15;
  AssertEquals('pulsar sweep 0.15', 10560, Length(SynthInstrumentNamed('pulsar').Hit(Fft, Settings, 0.5)[0]));
  Settings[SynthInstrumentNamed('pulsar').SettingIndex('sweep')] := 0.01;
  AssertEquals('pulsar sweep 0.01', 3840, Length(SynthInstrumentNamed('pulsar').Hit(Fft, Settings, 0.5)[0]));
  WriteLn(Format('synth exact non-defaults: %d notes, largest relative error of peak or rms %.1e (tolerance 1e-6)',
    [Length(csCases), Largest]));
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestRandomInstruments;
var
  Fft: TSynthFFT;
  CasePos, RangeCount, RenderCount, Variant: integer;
  Item: TJSONObject;
  Instrument: TSynthInstrument;
  Reference: TSynthMeasures;
  RangeResult: TSynthRangeResult;
  WorstUse: Double;
  WorstName: string;
begin
  Fft := Default(TSynthFFT);
  RangeCount := 0;
  RenderCount := 0;
  for CasePos := 0 to FixtureCases.Count - 1 do
  begin
    Item := FixtureCases.Objects[CasePos];
    if Item.Strings['compare'] <> 'range' then Continue;
    Inc(RangeCount);
    Instrument := SynthInstrumentNamed(Item.Strings['name']);
    Reference := SynthMeasuresFromJson(Item.Objects['reference']);
    WorstUse := 0;
    WorstName := '';
    for Variant := 0 to csSeedVariants - 1 do
    begin
      RangeResult := SynthRangeCheck(SynthMeasuresOf(Fft, FixtureSound(Fft, Instrument, Instrument.DefaultSettings, Variant), false),
        Reference, Item.Objects['range'], Fixture.Objects['range_margins'], Fixture.Floats['range_widening']);
      Inc(RenderCount);
      AssertEquals(Instrument.Name + ' checks (length, peak, rms, centroid, 10 bands, 4 quarters)', 18, RangeResult.CheckCount);
      if RangeResult.WorstUse >= WorstUse then
      begin
        WorstUse := RangeResult.WorstUse;
        WorstName := Format('%s (seed %d)', [RangeResult.WorstName, Variant]);
      end;
      AssertEquals(Format('%s seed %d outside the widened range:', [Instrument.Name, Variant]), '', RangeResult.Outside);
    end;
    WriteLn(Format('synth range %-12s %d seeds inside; closest to its limit: %s at %.2f of the allowance',
      [Instrument.Name, csSeedVariants, WorstName, WorstUse]));
  end;
  AssertEquals('random instruments', 15, RangeCount);
  AssertEquals('random renders', 15 * csSeedVariants, RenderCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestPitch;
const
  csPitchNotes: array[0..1] of integer = (57, 69);
var
  Fft: TSynthFFT;
  InstrumentPos, NotePos, CheckCount: integer;
  Instrument: TSynthInstrument;
  Settings: TSynthSettingValues;
  Sound: TSynthSignal;
  Hz, Found, BinHz: Double;
begin
  Fft := Default(TSynthFFT);
  CheckCount := 0;
  for InstrumentPos := 0 to SynthInstrumentCount - 1 do
  begin
    Instrument := SynthInstrumentAt(InstrumentPos);
    if Instrument.Kind = sikDrum then Continue;
    Settings := Instrument.DefaultSettings;
    for NotePos := 0 to High(csPitchNotes) do
    begin
      Hz := SynthNoteHz(csPitchNotes[NotePos]);
      if Instrument.Kind = sikNote then
        Sound := Instrument.Note(Fft, Hz, NoteSampleCount(Instrument, Settings, csFixtureHeld), Settings)[0]
      else
        Sound := Instrument.PadLayers(Fft, Settings, [csPitchNotes[NotePos]], csSynthNoSubNote, 'pitch').Wave[0];
      Found := StrongestHz(Fft, Sound, BinHz);
      Inc(CheckCount);
      AssertTrue(Format('%s note %d: strongest partial %.2f Hz, expected %.2f Hz', [Instrument.Name, csPitchNotes[NotePos],
        Found, Hz]), NearPitch(Found, Hz, BinHz));
    end;
  end;
  AssertEquals('pitch checks (12 notes and 4 pads, 2 notes each)', 32, CheckCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestLengthFollowsDuration;
const
  csHelds: array[0..1] of Double = (0.25, 1.0);
  csNoteCounts: array[0..1] of integer = (12000, 30000);
var
  Fft: TSynthFFT;
  CasePos, HeldPos, Expected, ChannelPos, CheckCount: integer;
  Item: TJSONObject;
  Instrument: TSynthInstrument;
  Settings: TSynthSettingValues;
  Sound: TSynthChannels;
  Held: Double;
begin
  Fft := Default(TSynthFFT);
  CheckCount := 0;
  for CasePos := 0 to FixtureCases.Count - 1 do
  begin
    Item := FixtureCases.Objects[CasePos];
    Instrument := SynthInstrumentNamed(Item.Strings['name']);
    Settings := Instrument.DefaultSettings;
    for HeldPos := 0 to 1 do
    begin
      Held := csHelds[HeldPos];
      case Instrument.Kind of
        sikDrum:
          begin
            Sound := Instrument.Hit(Fft, Settings, Held);
            if Instrument.Name = 'riser' then
              Expected := Trunc(Max(Held, 0.1) * csSynthRate)
            else if Instrument.Name = 'static' then
              Expected := Trunc(Held * csSynthRate) + Trunc(Instrument.SettingValue(Settings, 'fade') * csSynthRate)
            else
              Expected := Item.Objects['reference'].Integers['samples'];
          end;
        sikNote:
          begin
            Sound := Instrument.Note(Fft, SynthNoteHz(csFixtureNote), csNoteCounts[HeldPos], Settings);
            if Instrument.Name = 'woodblock' then Expected := 2880 else Expected := csNoteCounts[HeldPos];
          end;
      else
        Sound := Instrument.PadLayers(Fft, Settings, csPadNotes, csPadSub, 'length').Wave;
        Expected := csSynthPadTable;
      end;
      AssertEquals(Instrument.Name + ' channels', Item.Objects['reference'].Integers['channels'], Length(Sound));
      for ChannelPos := 0 to High(Sound) do
        AssertEquals(Format('%s length (held %.2f s)', [Instrument.Name, Held]), Expected, Length(Sound[ChannelPos]));
      Inc(CheckCount);
    end;
  end;
  AssertEquals('length checks', 54, CheckCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestLevelSane;
var
  Fft: TSynthFFT;
  InstrumentPos, CheckCount: integer;
  Instrument: TSynthInstrument;
  Sound: TSynthChannels;
begin
  Fft := Default(TSynthFFT);
  CheckCount := 0;
  for InstrumentPos := 0 to SynthInstrumentCount - 1 do
  begin
    Instrument := SynthInstrumentAt(InstrumentPos);
    Sound := FixtureSound(Fft, Instrument, Instrument.DefaultSettings, 0);
    AssertEquals(Instrument.Name + ' level', '', LevelProblem(Instrument, Sound));
    Inc(CheckCount);
  end;
  AssertEquals('level checks', 27, CheckCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestSameSeedSameSamples;
var
  FirstFft, SecondFft: TSynthFFT;
  InstrumentPos, CheckCount: integer;
  Instrument: TSynthInstrument;
begin
  FirstFft := Default(TSynthFFT);
  SecondFft := Default(TSynthFFT);
  CheckCount := 0;
  for InstrumentPos := 0 to SynthInstrumentCount - 1 do
  begin
    Instrument := SynthInstrumentAt(InstrumentPos);
    AssertTrue(Instrument.Name + ': two renders differ',
      BitEqual(FixtureSound(FirstFft, Instrument, Instrument.DefaultSettings, 1),
      FixtureSound(SecondFft, Instrument, Instrument.DefaultSettings, 1)));
    Inc(CheckCount);
  end;
  AssertEquals('same-seed checks', 27, CheckCount);
  SynthFFTRelease(FirstFft);
  SynthFFTRelease(SecondFft);
end;

procedure TTestNeuralSynthInstruments.TestDifferentSeedsDiffer;
var
  Fft: TSynthFFT;
  CasePos, CheckCount: integer;
  Item: TJSONObject;
  Instrument: TSynthInstrument;
  First: TSynthChannels;
begin
  Fft := Default(TSynthFFT);
  CheckCount := 0;
  for CasePos := 0 to FixtureCases.Count - 1 do
  begin
    Item := FixtureCases.Objects[CasePos];
    Instrument := SynthInstrumentNamed(Item.Strings['name']);
    First := FixtureSound(Fft, Instrument, Instrument.DefaultSettings, 0);
    if Item.Strings['compare'] = 'range' then
    begin
      AssertFalse(Instrument.Name + ': another seed gave the same samples',
        BitEqual(First, FixtureSound(Fft, Instrument, Instrument.DefaultSettings, 1)));
      Inc(CheckCount);
    end
    else
    begin
      // An exact instrument draws nothing: another player's seed text gives the same samples.
      AssertTrue(Instrument.Name + ': a seed text changed a sound that draws no random numbers',
        BitEqual(First, Instrument.Note(Fft, SynthNoteHz(csFixtureNote), Length(First[0]), Instrument.DefaultSettings,
        'studio:2:other')));
      Inc(CheckCount);
    end;
    if Instrument.Kind = sikPad then
      AssertFalse(Instrument.Name + ': left and right are the same wave',
        CompareMem(@First[0][0], @First[1][0], Length(First[0]) * SizeOf(Double)));
  end;
  AssertEquals('seed checks (15 differ, 12 do not draw)', 27, CheckCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestSettingEnds;
const
  csSettingHeld = 2.0;
var
  Fft: TSynthFFT;
  InstrumentPos, SettingPos, EndPos, ChangedCount, RendererCount: integer;
  Instrument: TSynthInstrument;
  Base, Moved: TSynthSettingValues;
  BaseSound, MovedSound: TSynthChannels;
  EndValue: Double;
  ReadByRenderer: boolean;
  SettingName: string;

  function Render(const Settings: TSynthSettingValues): TSynthChannels;
  var
    Layers: TSynthPadLayers;
    ChannelPos: integer;
  begin
    if Instrument.Kind = sikDrum then
      Exit(Instrument.Hit(Fft, Settings, csSettingHeld));
    // A note keeps the length of its base settings: the renderer, not the sound, turns `ring` into samples.
    if Instrument.Kind = sikNote then
      Exit(Instrument.Note(Fft, SynthNoteHz(csFixtureNote), NoteSampleCount(Instrument, Base, csFixtureHeld), Settings));
    // A pad: the wave and the airy layer apart, one after the other.
    Layers := Instrument.PadLayers(Fft, Settings, csPadNotes, csPadSub, 'settings');
    Result := Layers.Wave;
    for ChannelPos := 0 to High(Layers.Airy) do
    begin
      SetLength(Result, Length(Result) + 1);
      Result[High(Result)] := Layers.Airy[ChannelPos];
    end;
  end;

begin
  Fft := Default(TSynthFFT);
  ChangedCount := 0;
  RendererCount := 0;
  for InstrumentPos := 0 to SynthInstrumentCount - 1 do
  begin
    Instrument := SynthInstrumentAt(InstrumentPos);
    // The four pads run one routine (PadLayers) with other harmonics: their setting ends on `pad` only.
    if (Instrument.Kind = sikPad) and (Instrument.Name <> 'pad') then Continue;
    Base := Instrument.DefaultSettings;
    if Instrument.Kind = sikPad then
    begin
      // An airy layer and a sub, so `swell` and `sub_width` have something to act on.
      Base[Instrument.SettingIndex('air')] := 0.5;
      Base[Instrument.SettingIndex('sub')] := 0.5;
    end;
    BaseSound := Render(Base);
    for SettingPos := 0 to High(Instrument.Settings) do
    begin
      SettingName := Instrument.Settings[SettingPos].Name;
      // Settings the renderer reads (S5), not the sound: the note's length, the pad's envelope, the lead's glide.
      ReadByRenderer := ((Instrument.Kind = sikPad) and ((SettingName = 'attack') or (SettingName = 'release') or
        (SettingName = 'fade'))) or ((Instrument.Kind = sikNote) and (Instrument.Name <> 'soft_lead') and
        (SettingName = 'ring')) or ((Instrument.Name = 'soft_lead') and (SettingName = 'glide'));
      for EndPos := 0 to 1 do
      begin
        if EndPos = 0 then EndValue := Instrument.Settings[SettingPos].Low else EndValue := Instrument.Settings[SettingPos].High;
        if EndValue = Base[SettingPos] then Continue;
        Moved := Copy(Base);
        Moved[SettingPos] := EndValue;
        MovedSound := Render(Moved);
        AssertEquals(Format('%s %s=%g level', [Instrument.Name, SettingName, EndValue]), '',
          LevelProblem(Instrument, MovedSound));
        if ReadByRenderer then
        begin
          AssertTrue(Format('%s %s=%g changed the sound, but the renderer reads it', [Instrument.Name, SettingName, EndValue]),
            BitEqual(BaseSound, MovedSound));
          Inc(RendererCount);
        end
        else
        begin
          AssertFalse(Format('%s %s=%g did not change the sound', [Instrument.Name, SettingName, EndValue]),
            BitEqual(BaseSound, MovedSound));
          Inc(ChangedCount);
        end;
      end;
    end;
  end;
  WriteLn(Format('synth settings: %d ends change the sound, %d ends of renderer settings leave it alone',
    [ChangedCount, RendererCount]));
  AssertEquals('setting ends that change the sound', 130, ChangedCount);
  AssertEquals('setting ends the renderer reads', 28, RendererCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestReusedResultVariable;
var
  Fft: TSynthFFT;
  InstrumentPos, LoopPos, CheckCount: integer;
  Instrument: TSynthInstrument;
  Longer, Shorter: TSynthSettingValues;
  Reused, Fresh: TSynthChannels;

  // Variant 0: a long, loud sound; variant 1: a shorter, different one (the one compared).
  function Sound(Variant: integer): TSynthChannels;
  begin
    case Instrument.Kind of
      sikDrum:
        if Variant = 0 then Result := Instrument.Hit(Fft, Longer, 2.0, 1)
        else Result := Instrument.Hit(Fft, Shorter, 0.3);
      sikNote:
        if Variant = 0 then Result := Instrument.Note(Fft, SynthNoteHz(45), 60000, Longer)
        else Result := Instrument.Note(Fft, SynthNoteHz(69), 20000, Shorter);
    else
      if Variant = 0 then Result := Instrument.PadLayers(Fft, Longer, csPadNotes, csPadSub, 'long').Wave
      else Result := Instrument.PadLayers(Fft, Shorter, [69], csSynthNoSubNote, 'short').Wave;
    end;
  end;

begin
  Fft := Default(TSynthFFT);
  CheckCount := 0;
  for InstrumentPos := 0 to SynthInstrumentCount - 1 do
  begin
    Instrument := SynthInstrumentAt(InstrumentPos);
    Shorter := Instrument.DefaultSettings;
    Longer := Instrument.DefaultSettings;
    if Length(Longer) > 0 then Longer[0] := Instrument.Settings[0].High;
    Fresh := Sound(1);
    Reused := Sound(0);
    Reused := Sound(1);
    AssertTrue(Instrument.Name + ': a result assigned over a longer sound differs from a fresh one', BitEqual(Fresh, Reused));
    Reused := nil;
    for LoopPos := 0 to 1 do Reused := Sound(LoopPos);
    AssertTrue(Instrument.Name + ': a result assigned in a loop differs from a fresh one', BitEqual(Fresh, Reused));
    Inc(CheckCount);
  end;
  AssertEquals('reused-variable checks', 27, CheckCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestLeadPhrase;
const
  csPhraseSamples = 48000;
  csPartSamples = 12000;
var
  Fft: TSynthFFT;
  Lead: TSynthInstrument;
  Settings: TSynthSettingValues;
  Phrase: TSynthPhrase;
  Sound: TSynthSignal;
  Hz, Found, BinHz: Double;
  Refusal: string;
begin
  Fft := Default(TSynthFFT);
  Lead := SynthInstrumentNamed('soft_lead');
  Settings := Lead.DefaultSettings;
  SetLength(Phrase, 1);
  Phrase[0].StartSample := 24000;
  Phrase[0].Semitones := 7;
  Phrase[0].GlideSamples := 2400;
  Hz := SynthNoteHz(csFixtureNote);
  Sound := Lead.Note(Fft, Hz, csPhraseSamples, Settings, '', Phrase)[0];
  AssertEquals('phrase length', csPhraseSamples, Length(Sound));
  Found := StrongestHz(Fft, Copy(Sound, 0, csPartSamples), BinHz);
  AssertTrue(Format('first note at %.2f Hz, expected %.2f', [Found, Hz]), NearPitch(Found, Hz, BinHz));
  Found := StrongestHz(Fft, Copy(Sound, csPhraseSamples - 2 * csPartSamples, csPartSamples), BinHz);
  AssertTrue(Format('slurred note at %.2f Hz, expected %.2f', [Found, Hz * Power(2, 7 / 12)]),
    NearPitch(Found, Hz * Power(2, 7 / 12), BinHz));
  AssertTrue('phrase: NaN or Inf', AllFinite(Lead.Note(Fft, Hz, csPhraseSamples, Settings, '', Phrase)));
  Refusal := '';
  try
    SynthInstrumentNamed('pluck').Note(Fft, Hz, 1000, SynthInstrumentNamed('pluck').DefaultSettings, '', Phrase);
  except
    on E: Exception do Refusal := E.Message;
  end;
  AssertEquals('a pluck refuses a phrase', 'pluck cannot slur.', Refusal);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestRefusals;
var
  Fft: TSynthFFT;
  CheckCount: integer;

  procedure ExpectRefusal(const Expected: string; Attempt: integer);
  var
    Refusal: string;
  begin
    Refusal := '';
    try
      case Attempt of
        0: SynthInstrumentNamed('violins');
        1: SynthInstrumentNamed('kazoo');
        2: SynthInstrumentNamed('kick').Note(Fft, 220, 100, SynthInstrumentNamed('kick').DefaultSettings);
        3: SynthInstrumentNamed('pluck').Hit(Fft, SynthInstrumentNamed('pluck').DefaultSettings, 0.5);
        4: SynthInstrumentNamed('pad').PadLayers(Fft, SynthInstrumentNamed('pluck').DefaultSettings, [57], csSynthNoSubNote, 'x');
        5: SynthInstrumentNamed('pluck').SettingValue(SynthInstrumentNamed('pluck').DefaultSettings, 'index');
      end;
    except
      on E: Exception do Refusal := E.Message;
    end;
    AssertEquals('refusal ' + IntToStr(Attempt), Expected, Refusal);
    Inc(CheckCount);
  end;

begin
  Fft := Default(TSynthFFT);
  CheckCount := 0;
  ExpectRefusal('''violins'' is an orchestral instrument, which this version of Synth does not play yet.', 0);
  ExpectRefusal('Synth has no instrument ''kazoo''.', 1);
  ExpectRefusal('kick is a drum, not a note.', 2);
  ExpectRefusal('pluck is a note, not a drum.', 3);
  ExpectRefusal('pad takes 9 settings, not 4.', 4);
  ExpectRefusal('pluck has no setting ''index''.', 5);
  AssertEquals('refusals', 6, CheckCount);
  SynthFFTRelease(Fft);
end;

initialization
  RegisterTest(TTestNeuralSynthInstruments);

finalization
  FreeAndNil(InstrumentsFixture);
end.
