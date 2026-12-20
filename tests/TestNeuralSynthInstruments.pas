unit TestNeuralSynthInstruments;
(*
Tests for the sounds of the 44 Synth instruments (neuralsynthinstruments,
neuralsynthblocks, neuralsynthadditive and the orchestral units neuralsynthbrass,
neuralsynthstrings, neuralsynthorgan, neuralsynthpercussion, neuralsynthchoir):
each against tests/fixtures/synth/instruments.json by the file's own rules (12
exact within exact_rule, 32 random inside the widened range for 3 seeds each),
then by properties: pitch, length, level, same seed same samples, different
seeds differ, every setting at both ends and every choice, slurred phrases,
refusals; the orchestral families' pure functions against the Python original.
The call per instrument is the fixture tool's (tools/synth_fixture.py).
The default run renders each fixture sound once (variant 0, kept for every test that
reads it), takes the slurs at LightSettings and the pitch, length, seed, reused-result
and setting-end properties on the instruments but the orchestral ones;
TTestNeuralSynthInstrumentsSlow (NEURAL_SLOW_TESTS=1) adds variants 1 and 2 and takes
every property on every instrument at the default settings.
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}

interface

uses
  Classes, SysUtils, Math, fpcunit, testregistry, fpjson, jsonparser,
  neuralsynthdsp, neuralsynthadditive, neuralsynthinstruments, neuralsynththeory, neuralsynthbrass, neuralsynthstrings,
  neuralsynthorgan, neuralsynthpercussion, neuralsynthchoir, SynthMeasures;

type
  TTestNeuralSynthInstruments = class(TTestCase)
  published
    procedure TestTableMatchesFixture;
    procedure TestExactInstruments;
    // Non-default notes and phrases of the exact instruments against the Python original.
    procedure TestExactNonDefaults;
    // Variant 0 of the random instruments inside the widened range.
    procedure TestRandomInstruments;
    // The instruments but the orchestral ones.
    procedure TestPitch;
    // The instruments but the orchestral ones (their fixture sounds check one length).
    procedure TestLengthFollowsDuration;
    procedure TestLevelSane;
    procedure TestFullSections;
    // The instruments but the orchestral ones, held csLightHeld.
    procedure TestSameSeedSameSamples;
    // A result assigned to a variable that already holds a longer sound equals a fresh one (but the orchestral ones).
    procedure TestReusedResultVariable;
    // The instruments but the orchestral ones, held csLightHeld.
    procedure TestDifferentSeedsDiffer;
    // Every instrument but the orchestral ones (TestSettingEndsOrchestral of the Slow class), notes held csLightHeld.
    procedure TestSettingEnds;
    procedure TestLeadPhrase;
    // Each slurring instrument lands on the slurred note's pitch; a slur its settings forbid is refused (LightSettings).
    procedure TestSlurredPhrases;
    // The orchestral families' spectra, ranks, rings, sections and mouths, and organ notes that draw nothing.
    procedure TestOrchestralOracles;
    procedure TestRefusals;
  end;

  // Variants 1 and 2, every instrument at the default settings; registered only when SynthSlowTests.
  TTestNeuralSynthInstrumentsSlow = class(TTestCase)
  published
    // Variants 0 to csSeedVariants - 1.
    procedure TestRandomInstruments;
    procedure TestPitch;
    procedure TestLengthFollowsDuration;
    procedure TestSameSeedSameSamples;
    procedure TestDifferentSeedsDiffer;
    procedure TestReusedResultVariable;
    procedure TestSlurredPhrases;
    procedure TestSettingEndsOrchestral;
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
  { The orchestral instruments (seeded notes, percussion drums) keep the original's level, not a peak of 1:
    up to 5.9 in instruments.json, 8.95 (cymbal) and 8.54 (toms) at a setting's end. }
  csOrchestralPeakLimit = 12.0;
  csPercussionPeakLimit = 12.0;
  // TestSettingEnds' counts (the instruments but the orchestral ones): ends and choices that change the sound, renderer's.
  csOtherChanged = 130;
  csOtherRenderer = 28;
  // Held seconds of the sounds at LightSettings (notes and drums): long enough for every draw to show.
  csLightHeld = 0.1;

type
  // A sound of FixtureSound kept for the tests that read it again.
  // Coded by Claude (AI).
  TKeptFixtureSound = record
    Name: string;
    Variant: integer;
    IsLight: boolean;
    Sound: TSynthChannels;
  end;

var
  InstrumentsFixture: TJSONObject = nil;
  KeptFixtureSounds: array of TKeptFixtureSound;
  KeptFft: TSynthFFT;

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

// The fixture's case of the instrument Name.
function FixtureCaseNamed(const Name: string): TJSONObject;
var
  CasePos: integer;
begin
  for CasePos := 0 to FixtureCases.Count - 1 do
    if FixtureCases.Objects[CasePos].Strings['name'] = Name then Exit(FixtureCases.Objects[CasePos]);
  raise Exception.Create('instruments.json has no ' + Name);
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
    sikNote:
      if Instrument.Seeded then
        Result := Instrument.Note(Fft, SynthNoteHz(csFixtureNote), NoteSampleCount(Instrument, Settings, Held), Settings,
          Format('studio:%d:fixture', [Variant + 1]))
      else
        Result := Instrument.Note(Fft, SynthNoteHz(csFixtureNote), NoteSampleCount(Instrument, Settings, Held), Settings);
  else
    Result := Instrument.PadLayers(Fft, Settings, csPadNotes, csPadSub,
      Format('studio:%d:fixture', [Variant + 1])).Wave;
  end;
end;

{ The default settings with smaller sections (2 players or singers) and shorter percussion rings
  (decay 0.2 or 0.3): every setting still acts, at a fraction of the render time. }
function LightSettings(Instrument: TSynthInstrument): TSynthSettingValues;
begin
  Result := Instrument.DefaultSettings;
  if Instrument.Group = 'strings' then Result[Instrument.SettingIndex('players')] := 2;
  if Instrument.Name = 'choir' then Result[Instrument.SettingIndex('singers')] := 2;
  if Instrument.Name = 'low_brass' then Result[Instrument.SettingIndex('players')] := 2;
  if (Instrument.Group = 'percussion') and (Instrument.SettingIndex('decay') >= 0) then
    if (Instrument.Name = 'cymbal') or (Instrument.Name = 'tam_tam') then Result[Instrument.SettingIndex('decay')] := 0.2
    else Result[Instrument.SettingIndex('decay')] := 0.3;
end;

// Whether Instrument is one of the orchestral families' (a seeded note or the percussion).
function IsOrchestral(Instrument: TSynthInstrument): boolean;
begin
  Result := Instrument.Seeded or (Instrument.Group = 'percussion');
end;

// FixtureSound of Variant at the default settings, or at LightSettings held csLightHeld when IsLight; rendered once.
function KeptFixtureSound(Instrument: TSynthInstrument; Variant: integer; IsLight: boolean): TSynthChannels;
var
  KeptPos: integer;
begin
  for KeptPos := 0 to High(KeptFixtureSounds) do
    if (KeptFixtureSounds[KeptPos].Name = Instrument.Name) and (KeptFixtureSounds[KeptPos].Variant = Variant) and
      (KeptFixtureSounds[KeptPos].IsLight = IsLight) then Exit(KeptFixtureSounds[KeptPos].Sound);
  if IsLight then Result := FixtureSound(KeptFft, Instrument, LightSettings(Instrument), Variant, csLightHeld)
  else Result := FixtureSound(KeptFft, Instrument, Instrument.DefaultSettings, Variant);
  SetLength(KeptFixtureSounds, Length(KeptFixtureSounds) + 1);
  KeptFixtureSounds[High(KeptFixtureSounds)].Name := Instrument.Name;
  KeptFixtureSounds[High(KeptFixtureSounds)].Variant := Variant;
  KeptFixtureSounds[High(KeptFixtureSounds)].IsLight := IsLight;
  KeptFixtureSounds[High(KeptFixtureSounds)].Sound := Result;
end;

function ExpectedCall(Instrument: TSynthInstrument): string;
begin
  case Instrument.Kind of
    sikDrum: Result := 'make(defaults, 0.5)';
    sikNote:
      if Instrument.Seeded then
        Result := Format('make(_hz(57), %d, defaults, ''studio:1:fixture'')',
          [NoteSampleCount(Instrument, Instrument.DefaultSettings, csFixtureHeld)])
      else
        Result := Format('make(_hz(57), %d, defaults)', [NoteSampleCount(Instrument, Instrument.DefaultSettings, csFixtureHeld)]);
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

{ '' when Sound is finite and its peak fits its kind: a drum scaled to exactly 1, else at most
  the limit of its kind (csStaticPeakLimit, csPercussionPeakLimit, csOrchestralPeakLimit, 2, 10). }
function LevelProblem(Instrument: TSynthInstrument; const Sound: TSynthChannels): string;
var
  Peak: Double;
begin
  Result := '';
  if not AllFinite(Sound) then Exit('NaN or Inf');
  Peak := ChannelsPeak(Sound);
  if (Instrument.Kind = sikDrum) and (Instrument.Group = 'percussion') then
  begin
    if (Peak <= 1e-3) or (Peak > csPercussionPeakLimit) then Result := Format('peak %.4g', [Peak]);
  end
  else if Instrument.Seeded then
  begin
    if (Peak <= 1e-3) or (Peak > csOrchestralPeakLimit) then Result := Format('peak %.4g', [Peak]);
  end
  else if (Instrument.Kind = sikDrum) and (Instrument.Name <> 'static') then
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

{ '' when X sounds at Expected Hz: its strongest partial is near a multiple of it (a trumpet's 5th
  may lead) and a fundamental of 2 % of that partial's amplitude is near it; else the problem. }
function PitchProblem(var Fft: TSynthFFT; const X: TSynthSignal; Expected: Double): string;
var
  Re, Im: TSynthSignal;
  BinPos, BestPos, BandPos, Multiple: integer;
  Best, BandBest, BinHz: Double;
begin
  SynthRealFFT(Fft, X, Re, Im);
  BinHz := csSynthRate / Length(X);
  BestPos := 1;
  Best := -1;
  BandPos := 1;
  BandBest := -1;
  for BinPos := 1 to High(Re) do
  begin
    if Sqr(Re[BinPos]) + Sqr(Im[BinPos]) > Best then
    begin
      Best := Sqr(Re[BinPos]) + Sqr(Im[BinPos]);
      BestPos := BinPos;
    end;
    if (BinPos * BinHz >= Expected / 1.25) and (BinPos * BinHz <= Expected * 1.25) and
      (Sqr(Re[BinPos]) + Sqr(Im[BinPos]) > BandBest) then
    begin
      BandBest := Sqr(Re[BinPos]) + Sqr(Im[BinPos]);
      BandPos := BinPos;
    end;
  end;
  Multiple := Max(Round(BestPos * BinHz / Expected), 1);
  Result := '';
  if not NearPitch(BestPos * BinHz, Multiple * Expected, BinHz) then
    Result := Format('strongest partial %.2f Hz is no multiple of %.2f Hz', [BestPos * BinHz, Expected])
  else if not NearPitch(BandPos * BinHz, Expected, BinHz) then
    Result := Format('strongest partial near the note at %.2f Hz, expected %.2f Hz', [BandPos * BinHz, Expected])
  else if Sqrt(BandBest) < 0.02 * Sqrt(Best) then
    Result := Format('no fundamental at %.2f Hz (%.4f of the strongest partial)', [Expected, Sqrt(BandBest / Best)]);
end;

procedure TTestNeuralSynthInstruments.TestTableMatchesFixture;
var
  CasePos, SoundCount: integer;
  Item: TJSONObject;
  Instrument: TSynthInstrument;
begin
  AssertEquals('instruments in the fixture', 44, FixtureCases.Count);
  AssertEquals('instruments in the table', 44, SynthInstrumentCount);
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
  AssertEquals('instruments with a sound', 44, SoundCount);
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
    Errors := SynthExactErrors(SynthMeasuresOf(Fft, KeptFixtureSound(Instrument, 0, False), false),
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

// Variants 0 to VariantCount - 1 of every random instrument inside the widened range.
procedure CheckRandomInstruments(VariantCount: integer);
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
    for Variant := 0 to VariantCount - 1 do
    begin
      RangeResult := SynthRangeCheck(SynthMeasuresOf(Fft, KeptFixtureSound(Instrument, Variant, False), false),
        Reference, Item.Objects['range'], Fixture.Objects['range_margins'], Fixture.Floats['range_widening'],
        Item.Find('allowance') as TJSONObject);
      Inc(RenderCount);
      TAssert.AssertEquals(Instrument.Name + ' checks (length, peak, rms, centroid, 10 bands, 4 quarters)', 18, RangeResult.CheckCount);
      if RangeResult.WorstUse >= WorstUse then
      begin
        WorstUse := RangeResult.WorstUse;
        WorstName := Format('%s (seed %d)', [RangeResult.WorstName, Variant]);
      end;
      TAssert.AssertEquals(Format('%s seed %d outside the widened range:', [Instrument.Name, Variant]), '', RangeResult.Outside);
    end;
    WriteLn(Format('synth range %-12s %d seeds inside; closest to its limit: %s at %.2f of the allowance',
      [Instrument.Name, VariantCount, WorstName, WorstUse]));
  end;
  TAssert.AssertEquals('random instruments (15, and the 17 orchestral)', 32, RangeCount);
  TAssert.AssertEquals('random renders', 32 * VariantCount, RenderCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestRandomInstruments;
begin
  CheckRandomInstruments(1);
end;

procedure TTestNeuralSynthInstrumentsSlow.TestRandomInstruments;
begin
  CheckRandomInstruments(csSeedVariants);
end;

// Every note and pad at two notes at the default settings when IsFull, else the instruments but the orchestral ones.
procedure CheckPitch(IsFull: boolean);
const
  csPitchNotes: array[0..1] of integer = (57, 69);
var
  Fft: TSynthFFT;
  InstrumentPos, NotePos, CheckCount, SkippedCount: integer;
  Instrument: TSynthInstrument;
  Settings: TSynthSettingValues;
  Sound: TSynthSignal;
  Hz: Double;
begin
  Fft := Default(TSynthFFT);
  CheckCount := 0;
  SkippedCount := 0;
  for InstrumentPos := 0 to SynthInstrumentCount - 1 do
  begin
    Instrument := SynthInstrumentAt(InstrumentPos);
    if Instrument.Kind = sikDrum then Continue;
    if not IsFull and IsOrchestral(Instrument) then
    begin
      Inc(SkippedCount, Length(csPitchNotes));
      Continue;
    end;
    Settings := Instrument.DefaultSettings;
    for NotePos := 0 to High(csPitchNotes) do
    begin
      Hz := SynthNoteHz(csPitchNotes[NotePos]);
      if Instrument.Kind = sikNote then
        Sound := Instrument.Note(Fft, Hz, NoteSampleCount(Instrument, Settings, csFixtureHeld), Settings)[0]
      else
        Sound := Instrument.PadLayers(Fft, Settings, [csPitchNotes[NotePos]], csSynthNoSubNote, 'pitch').Wave[0];
      Inc(CheckCount);
      TAssert.AssertEquals(Format('%s note %d', [Instrument.Name, csPitchNotes[NotePos]]), '', PitchProblem(Fft, Sound, Hz));
    end;
  end;
  TAssert.AssertEquals('pitch checks (23 notes and 4 pads, 2 notes each)', 54, CheckCount + SkippedCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestPitch;
begin
  CheckPitch(False);
end;

procedure TTestNeuralSynthInstrumentsSlow.TestPitch;
begin
  CheckPitch(True);
end;

{ Two held lengths of every instrument at the default settings when IsFull, else of the instruments but the
  orchestral ones (TestExactInstruments and TestRandomInstruments check their fixture sounds' lengths). }
procedure CheckLengthFollowsDuration(IsFull: boolean);
const
  csHelds: array[0..1] of Double = (0.25, 1.0);
  csNoteCounts: array[0..1] of integer = (12000, 30000);
var
  Fft: TSynthFFT;
  CasePos, HeldPos, Expected, ChannelPos, CheckCount, SkippedCount: integer;
  Item: TJSONObject;
  Instrument: TSynthInstrument;
  Settings: TSynthSettingValues;
  Sound: TSynthChannels;
  Held: Double;
begin
  Fft := Default(TSynthFFT);
  CheckCount := 0;
  SkippedCount := 0;
  for CasePos := 0 to FixtureCases.Count - 1 do
  begin
    Item := FixtureCases.Objects[CasePos];
    Instrument := SynthInstrumentNamed(Item.Strings['name']);
    if not IsFull and IsOrchestral(Instrument) then
    begin
      Inc(SkippedCount, 2);
      Continue;
    end;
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
      TAssert.AssertEquals(Instrument.Name + ' channels', Item.Objects['reference'].Integers['channels'], Length(Sound));
      for ChannelPos := 0 to High(Sound) do
        TAssert.AssertEquals(Format('%s length (held %.2f s)', [Instrument.Name, Held]), Expected, Length(Sound[ChannelPos]));
      Inc(CheckCount);
    end;
  end;
  TAssert.AssertEquals('length checks', 88, CheckCount + SkippedCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestLengthFollowsDuration;
begin
  CheckLengthFollowsDuration(False);
end;

procedure TTestNeuralSynthInstrumentsSlow.TestLengthFollowsDuration;
begin
  CheckLengthFollowsDuration(True);
end;

procedure TTestNeuralSynthInstruments.TestLevelSane;
var
  Fft: TSynthFFT;
  InstrumentPos, CheckCount, OrchestralCount: integer;
  Instrument: TSynthInstrument;
  Sound: TSynthChannels;
  Item: TJSONObject;
begin
  Fft := Default(TSynthFFT);
  CheckCount := 0;
  OrchestralCount := 0;
  for InstrumentPos := 0 to SynthInstrumentCount - 1 do
  begin
    Instrument := SynthInstrumentAt(InstrumentPos);
    Sound := KeptFixtureSound(Instrument, 0, False);
    AssertEquals(Instrument.Name + ' level', '', LevelProblem(Instrument, Sound));
    Inc(CheckCount);
    // An orchestral instrument keeps the original's level: at most 1.5 times its fixture peak, so a doubled level shows.
    if Instrument.Seeded or (Instrument.Group = 'percussion') then
    begin
      Item := FixtureCaseNamed(Instrument.Name);
      AssertTrue(Format('%s peak %.4g above 1.5 times the fixture''s %.4g', [Instrument.Name, ChannelsPeak(Sound),
        Item.Objects['reference'].Floats['peak']]), ChannelsPeak(Sound) <= 1.5 * Item.Objects['reference'].Floats['peak']);
      Inc(OrchestralCount);
    end;
  end;
  AssertEquals('level checks', 44, CheckCount);
  AssertEquals('orchestral level checks', 17, OrchestralCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestFullSections;
const
  csSections: array[0..2] of string = ('violins', 'choir', 'trumpet');
  csSizes: array[0..2] of string = ('players', 'singers', 'players');
  csLargest: array[0..2] of Double = (12, 16, 6);
var
  Fft: TSynthFFT;
  SectionPos: integer;
  Instrument: TSynthInstrument;
  Settings: TSynthSettingValues;
  Sound: TSynthChannels;
begin
  Fft := Default(TSynthFFT);
  // The largest section of each family, once: no other test renders one (finite, level only).
  for SectionPos := 0 to High(csSections) do
  begin
    Instrument := SynthInstrumentNamed(csSections[SectionPos]);
    Settings := Instrument.DefaultSettings;
    Settings[Instrument.SettingIndex(csSizes[SectionPos])] := csLargest[SectionPos];
    Sound := Instrument.Note(Fft, SynthNoteHz(csFixtureNote), NoteSampleCount(Instrument, Settings, csFixtureHeld), Settings,
      'full');
    AssertEquals(Format('%s with %g %s', [Instrument.Name, csLargest[SectionPos], csSizes[SectionPos]]), '',
      LevelProblem(Instrument, Sound));
  end;
  SynthFFTRelease(Fft);
end;

{ Variant 1 of every instrument twice, with two TSynthFFT; when IsLight, of the instruments but the orchestral
  ones, held csLightHeld. }
procedure CheckSameSeedSameSamples(IsLight: boolean);
var
  SecondFft: TSynthFFT;
  InstrumentPos, CheckCount, SkippedCount: integer;
  Instrument: TSynthInstrument;
  Settings: TSynthSettingValues;
  Held: Double;
begin
  SecondFft := Default(TSynthFFT);
  if IsLight then Held := csLightHeld else Held := csFixtureHeld;
  CheckCount := 0;
  SkippedCount := 0;
  for InstrumentPos := 0 to SynthInstrumentCount - 1 do
  begin
    Instrument := SynthInstrumentAt(InstrumentPos);
    if IsLight and IsOrchestral(Instrument) then
    begin
      Inc(SkippedCount);
      Continue;
    end;
    if IsLight then Settings := LightSettings(Instrument) else Settings := Instrument.DefaultSettings;
    TAssert.AssertTrue(Instrument.Name + ': two renders differ',
      BitEqual(KeptFixtureSound(Instrument, 1, IsLight), FixtureSound(SecondFft, Instrument, Settings, 1, Held)));
    Inc(CheckCount);
  end;
  TAssert.AssertEquals('same-seed checks', 44, CheckCount + SkippedCount);
  SynthFFTRelease(SecondFft);
end;

procedure TTestNeuralSynthInstruments.TestSameSeedSameSamples;
begin
  CheckSameSeedSameSamples(True);
end;

procedure TTestNeuralSynthInstrumentsSlow.TestSameSeedSameSamples;
begin
  CheckSameSeedSameSamples(False);
end;

// Variants 0 and 1 of every instrument; when IsLight, of the instruments but the orchestral ones, held csLightHeld.
procedure CheckDifferentSeedsDiffer(IsLight: boolean);
var
  Fft: TSynthFFT;
  CasePos, CheckCount, SkippedCount: integer;
  Item: TJSONObject;
  Instrument: TSynthInstrument;
  Settings: TSynthSettingValues;
  First: TSynthChannels;
begin
  Fft := Default(TSynthFFT);
  CheckCount := 0;
  SkippedCount := 0;
  for CasePos := 0 to FixtureCases.Count - 1 do
  begin
    Item := FixtureCases.Objects[CasePos];
    Instrument := SynthInstrumentNamed(Item.Strings['name']);
    if IsLight and IsOrchestral(Instrument) then
    begin
      Inc(SkippedCount);
      Continue;
    end;
    if IsLight then Settings := LightSettings(Instrument) else Settings := Instrument.DefaultSettings;
    First := KeptFixtureSound(Instrument, 0, IsLight);
    if Item.Strings['compare'] = 'range' then
    begin
      TAssert.AssertFalse(Instrument.Name + ': another seed gave the same samples',
        BitEqual(First, KeptFixtureSound(Instrument, 1, IsLight)));
      Inc(CheckCount);
    end
    else
    begin
      // An exact instrument draws nothing: another player's seed text gives the same samples.
      TAssert.AssertTrue(Instrument.Name + ': a seed text changed a sound that draws no random numbers',
        BitEqual(First, Instrument.Note(Fft, SynthNoteHz(csFixtureNote), Length(First[0]), Settings, 'studio:2:other')));
      Inc(CheckCount);
    end;
    if Instrument.Kind = sikPad then
      TAssert.AssertFalse(Instrument.Name + ': left and right are the same wave',
        CompareMem(@First[0][0], @First[1][0], Length(First[0]) * SizeOf(Double)));
  end;
  TAssert.AssertEquals('seed checks (32 differ, 12 do not draw)', 44, CheckCount + SkippedCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestDifferentSeedsDiffer;
begin
  CheckDifferentSeedsDiffer(True);
end;

procedure TTestNeuralSynthInstrumentsSlow.TestDifferentSeedsDiffer;
begin
  CheckDifferentSeedsDiffer(False);
end;

{ Both ends and every choice of every setting of the orchestral instruments (notes held csFixtureHeld) when
  IsOrchestralRun, else of the others (held csLightHeld): each changes the sound, or the renderer reads it. }
procedure CheckSettingEnds(IsOrchestralRun: boolean; ExpectedChanged, ExpectedRenderer: integer);
type
  // Setting acts only when Other has Value (the original reads it there only): it is moved from there.
  TSettingNeed = record
    Instruments, Setting, Other: string;
    Value: Double;
  end;
const
  csSettingHeld = 2.0;
  csStrings = ' violins violas cellos double_basses ';
  csNeeds: array[0..9] of TSettingNeed = (
    (Instruments: csStrings; Setting: 'speed'; Other: 'stroke'; Value: csSynthTremolo),
    (Instruments: csStrings; Setting: 'length'; Other: 'stroke'; Value: csSynthSpiccato),
    (Instruments: csStrings; Setting: 'decay'; Other: 'stroke'; Value: csSynthSpiccato),
    (Instruments: ' timpani toms snare_drum cymbal tam_tam '; Setting: 'speed'; Other: 'stroke'; Value: 1),
    (Instruments: ' timpani toms '; Setting: 'ring'; Other: 'stroke'; Value: 1),
    (Instruments: ' taiko bass_drum frame_drum snare_drum '; Setting: 'apart'; Other: 'players'; Value: 2),
    (Instruments: ' trumpet horn '; Setting: 'detune'; Other: 'players'; Value: 2),
    (Instruments: ' horn low_brass '; Setting: 'vibrato_speed'; Other: 'vibrato'; Value: 20),
    (Instruments: ' horn low_brass '; Setting: 'vibrato_delay'; Other: 'vibrato'; Value: 20),
    (Instruments: ' choir '; Setting: 'turn'; Other: 'syllable'; Value: 24));
var
  Fft: TSynthFFT;
  InstrumentPos, SettingPos, ValuePos, NeedPos, ChangedCount, RendererCount, ChoiceCount: integer;
  Instrument: TSynthInstrument;
  Base, Context, Moved: TSynthSettingValues;
  BaseSound, ContextSound, MovedSound: TSynthChannels;
  Values: TSynthSignal;
  ReadByRenderer: boolean;
  SettingName: string;
  NoteHeld: Double;

  function Render(const Settings: TSynthSettingValues): TSynthChannels;
  var
    Layers: TSynthPadLayers;
    ChannelPos: integer;
  begin
    if Instrument.Kind = sikDrum then
      Exit(Instrument.Hit(Fft, Settings, csSettingHeld));
    { A note keeps the length of its base settings: the renderer, not the sound, turns `ring` into samples. A seeded
      note gets the renderer's length (held steps plus ring): it places its release, and a roll its level, by ring. }
    if Instrument.Seeded then
      Exit(Instrument.Note(Fft, SynthNoteHz(csFixtureNote), NoteSampleCount(Instrument, Settings, NoteHeld), Settings,
        'settings'));
    if Instrument.Kind = sikNote then
      Exit(Instrument.Note(Fft, SynthNoteHz(csFixtureNote), NoteSampleCount(Instrument, Base, NoteHeld), Settings));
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
  if IsOrchestralRun then NoteHeld := csFixtureHeld else NoteHeld := csLightHeld;
  Fft := Default(TSynthFFT);
  ChangedCount := 0;
  RendererCount := 0;
  ChoiceCount := 0;
  for InstrumentPos := 0 to SynthInstrumentCount - 1 do
  begin
    Instrument := SynthInstrumentAt(InstrumentPos);
    if IsOrchestral(Instrument) <> IsOrchestralRun then Continue;
    // The four pads run one routine (PadLayers) with other harmonics: their setting ends on `pad` only.
    if (Instrument.Kind = sikPad) and (Instrument.Name <> 'pad') then Continue;
    // Smaller sections and shorter percussion rings than the defaults keep the run short; `players` and `singers`
    // still go to both ends, and a lower decay still lets every other setting show.
    Base := LightSettings(Instrument);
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
      // The four string sections share one routine: violins go to every end, the others to those their body changes.
      if (Instrument.Group = 'strings') and (Instrument.Name <> 'violins') and (Pos(' ' + SettingName + ' ',
        ' stroke players brightness mute ') = 0) then Continue;
      // Settings the renderer reads (S5), not the sound: the note's length (but a seeded note places its release
      // itself), the pad's envelope, a slur's glide, how far an accent changes the tone.
      ReadByRenderer := ((Instrument.Kind = sikPad) and ((SettingName = 'attack') or (SettingName = 'release') or
        (SettingName = 'fade'))) or ((Instrument.Kind = sikNote) and (Instrument.Name <> 'soft_lead') and
        not Instrument.Seeded and (SettingName = 'ring')) or (SettingName = 'glide') or (SettingName = 'touch');
      Context := Base;
      ContextSound := BaseSound;
      for NeedPos := 0 to High(csNeeds) do
        if (Pos(' ' + Instrument.Name + ' ', csNeeds[NeedPos].Instruments) > 0) and (csNeeds[NeedPos].Setting = SettingName) then
        begin
          Context := Copy(Base);
          Context[Instrument.SettingIndex(csNeeds[NeedPos].Other)] := csNeeds[NeedPos].Value;
          ContextSound := Render(Context);
        end;
      // Both ends; a setting with named choices: every choice.
      Values := nil;
      if Length(Instrument.Settings[SettingPos].Choices) > 0 then
      begin
        SetLength(Values, Length(Instrument.Settings[SettingPos].Choices));
        for ValuePos := 0 to High(Values) do Values[ValuePos] := ValuePos;
        Inc(ChoiceCount, Length(Values) - 1);
      end
      else
        Values := [Instrument.Settings[SettingPos].Low, Instrument.Settings[SettingPos].High];
      for ValuePos := 0 to High(Values) do
      begin
        if Values[ValuePos] = Context[SettingPos] then Continue;
        // A choir's morph to the vowel it already holds changes nothing (the original's too).
        if (SettingName = 'morph') and (Values[ValuePos] = Context[Instrument.SettingIndex('vowel')] + 1) then Continue;
        Moved := Copy(Context);
        Moved[SettingPos] := Values[ValuePos];
        MovedSound := Render(Moved);
        TAssert.AssertEquals(Format('%s %s=%g level', [Instrument.Name, SettingName, Values[ValuePos]]), '',
          LevelProblem(Instrument, MovedSound));
        if ReadByRenderer then
        begin
          TAssert.AssertTrue(Format('%s %s=%g changed the sound, but the renderer reads it', [Instrument.Name, SettingName,
            Values[ValuePos]]), BitEqual(ContextSound, MovedSound));
          Inc(RendererCount);
        end
        else
        begin
          TAssert.AssertFalse(Format('%s %s=%g did not change the sound', [Instrument.Name, SettingName, Values[ValuePos]]),
            BitEqual(ContextSound, MovedSound));
          Inc(ChangedCount);
        end;
      end;
    end;
  end;
  WriteLn(Format('synth settings: %d ends and choices change the sound (%d further choices), %d ends of renderer ' +
    'settings leave it alone', [ChangedCount, ChoiceCount, RendererCount]));
  TAssert.AssertEquals('setting ends and choices that change the sound', ExpectedChanged, ChangedCount);
  TAssert.AssertEquals('setting ends the renderer reads', ExpectedRenderer, RendererCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestSettingEnds;
begin
  CheckSettingEnds(False, csOtherChanged, csOtherRenderer);
end;

procedure TTestNeuralSynthInstrumentsSlow.TestSettingEndsOrchestral;
begin
  // With TestSettingEnds: 403 ends and choices change the sound, 51 are the renderer's.
  CheckSettingEnds(True, 403 - csOtherChanged, 51 - csOtherRenderer);
end;

// Every instrument from the default settings; when IsLight, the instruments but the orchestral ones.
procedure CheckReusedResultVariable(IsLight: boolean);
var
  Fft: TSynthFFT;
  InstrumentPos, LoopPos, CheckCount, SkippedCount: integer;
  Instrument: TSynthInstrument;
  Longer, Shorter: TSynthSettingValues;
  Reused, Fresh: TSynthChannels;

  { Variant 0: a longer, louder sound; variant 1: a shorter, different one (the one compared).
    Only bit-equality counts: notes of 0.25 s and 0.1 s (a seeded one plus its ring, as the renderer). }
  function Sound(Variant: integer): TSynthChannels;
  begin
    case Instrument.Kind of
      sikDrum:
        if Variant = 0 then Result := Instrument.Hit(Fft, Longer, 1.0, 1)
        else Result := Instrument.Hit(Fft, Shorter, 0.3);
      sikNote:
        if not Instrument.Seeded then
          if Variant = 0 then Result := Instrument.Note(Fft, SynthNoteHz(45), 12000, Longer)
          else Result := Instrument.Note(Fft, SynthNoteHz(69), 4800, Shorter)
        else if Variant = 0 then
          Result := Instrument.Note(Fft, SynthNoteHz(45), NoteSampleCount(Instrument, Longer, 0.25), Longer, 'long')
        else Result := Instrument.Note(Fft, SynthNoteHz(69), NoteSampleCount(Instrument, Shorter, 0.1), Shorter, 'short');
    else
      if Variant = 0 then Result := Instrument.PadLayers(Fft, Longer, csPadNotes, csPadSub, 'long').Wave
      else Result := Instrument.PadLayers(Fft, Shorter, [69], csSynthNoSubNote, 'short').Wave;
    end;
  end;

begin
  Fft := Default(TSynthFFT);
  CheckCount := 0;
  SkippedCount := 0;
  for InstrumentPos := 0 to SynthInstrumentCount - 1 do
  begin
    Instrument := SynthInstrumentAt(InstrumentPos);
    if IsLight and IsOrchestral(Instrument) then
    begin
      Inc(SkippedCount);
      Continue;
    end;
    Shorter := Instrument.DefaultSettings;
    Longer := Copy(Shorter);
    if Length(Longer) > 0 then Longer[0] := Instrument.Settings[0].High;
    // A struck sound at its lowest decay and a seeded note at its shortest ring: shorter renders, the same check.
    if (Instrument.Group = 'percussion') and (Instrument.SettingIndex('decay') >= 0) then
    begin
      Longer[Instrument.SettingIndex('decay')] := Instrument.Settings[Instrument.SettingIndex('decay')].Low;
      Shorter[Instrument.SettingIndex('decay')] := Instrument.Settings[Instrument.SettingIndex('decay')].Low;
    end;
    if Instrument.Seeded and (Instrument.SettingIndex('ring') >= 0) then
    begin
      Longer[Instrument.SettingIndex('ring')] := Instrument.Settings[Instrument.SettingIndex('ring')].Low;
      Shorter[Instrument.SettingIndex('ring')] := Instrument.Settings[Instrument.SettingIndex('ring')].Low;
    end;
    Fresh := Sound(1);
    Reused := Sound(0);
    Reused := Sound(1);
    TAssert.AssertTrue(Instrument.Name + ': a result assigned over a longer sound differs from a fresh one', BitEqual(Fresh, Reused));
    Reused := nil;
    for LoopPos := 0 to 1 do Reused := Sound(LoopPos);
    TAssert.AssertTrue(Instrument.Name + ': a result assigned in a loop differs from a fresh one', BitEqual(Fresh, Reused));
    Inc(CheckCount);
  end;
  TAssert.AssertEquals('reused-variable checks', 44, CheckCount + SkippedCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestReusedResultVariable;
begin
  CheckReusedResultVariable(True);
end;

procedure TTestNeuralSynthInstrumentsSlow.TestReusedResultVariable;
begin
  CheckReusedResultVariable(False);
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

// Every slurring orchestral instrument at LightSettings when IsLight, else at the default settings.
procedure CheckSlurredPhrases(IsLight: boolean);
const
  csPhraseSamples = 48000;
  csPartSamples = 12000;
var
  Fft: TSynthFFT;
  InstrumentPos, CheckCount: integer;
  Instrument: TSynthInstrument;
  Settings: TSynthSettingValues;
  Phrase: TSynthPhrase;
  Sounds: TSynthChannels;
  Sound: TSynthSignal;
  Hz: Double;
  Refusal: string;
begin
  Fft := Default(TSynthFFT);
  CheckCount := 0;
  SetLength(Phrase, 1);
  Phrase[0].StartSample := 24000;
  Phrase[0].Semitones := 7;
  Phrase[0].GlideSamples := 2400;
  Hz := SynthNoteHz(csFixtureNote);
  for InstrumentPos := 0 to SynthInstrumentCount - 1 do
  begin
    Instrument := SynthInstrumentAt(InstrumentPos);
    if not (Assigned(Instrument.SlurCheck) and Instrument.Seeded) then Continue;
    if IsLight then Settings := LightSettings(Instrument) else Settings := Instrument.DefaultSettings;
    Sounds := Instrument.Note(Fft, Hz, csPhraseSamples, Settings, 'phrase', Phrase);
    Sound := Sounds[0];
    TAssert.AssertEquals(Instrument.Name + ' phrase length', csPhraseSamples, Length(Sound));
    TAssert.AssertTrue(Instrument.Name + ' phrase: NaN or Inf', AllFinite(Sounds));
    TAssert.AssertEquals(Instrument.Name + ' first note', '', PitchProblem(Fft, Copy(Sound, 2400, csPartSamples), Hz));
    TAssert.AssertEquals(Instrument.Name + ' slurred note', '', PitchProblem(Fft, Copy(Sound, csPhraseSamples - 2 * csPartSamples,
      csPartSamples), Hz * Power(2, 7 / 12)));
    Inc(CheckCount);
    if Instrument.Group = 'strings' then
    begin
      // A tremolo slurs too; spiccato and pizzicato do not.
      Settings[Instrument.SettingIndex('stroke')] := csSynthTremolo;
      Sound := Instrument.Note(Fft, Hz, csPhraseSamples, Settings, 'phrase', Phrase)[0];
      TAssert.AssertEquals(Instrument.Name + ' tremolo slurred note', '', PitchProblem(Fft, Copy(Sound, csPhraseSamples -
        2 * csPartSamples, csPartSamples), Hz * Power(2, 7 / 12)));
      Settings[Instrument.SettingIndex('stroke')] := csSynthPizzicato;
      Refusal := '';
      try
        Instrument.Note(Fft, Hz, csPhraseSamples, Settings, 'phrase', Phrase);
      except
        on E: Exception do Refusal := E.Message;
      end;
      TAssert.AssertEquals(Instrument.Name + ' refuses a plucked slur', Instrument.Name +
        ' slurs bowed notes only: a slur needs stroke sustain or tremolo, not pizzicato.', Refusal);
      Inc(CheckCount);
    end;
  end;
  // A choir's slurred note that names its own syllable: the mouth moves, the pitch still lands.
  Instrument := SynthInstrumentNamed('choir');
  Phrase[0].Sung := True;
  Phrase[0].Syllable := 21; // mm-ah
  Phrase[0].Vowel := 1;
  Sound := Instrument.Note(Fft, Hz, csPhraseSamples, Instrument.DefaultSettings, 'phrase', Phrase)[0];
  TAssert.AssertEquals('choir sung slurred note', '', PitchProblem(Fft, Copy(Sound, csPhraseSamples - 2 * csPartSamples, csPartSamples),
    Hz * Power(2, 7 / 12)));
  Inc(CheckCount);
  Refusal := '';
  try
    SynthInstrumentNamed('timpani').Note(Fft, Hz, csPhraseSamples, SynthInstrumentNamed('timpani').DefaultSettings, 'x', Phrase);
  except
    on E: Exception do Refusal := E.Message;
  end;
  TAssert.AssertEquals('timpani refuses a phrase', 'timpani cannot slur.', Refusal);
  TAssert.AssertEquals('phrase checks (8 slurring orchestral instruments, 4 strokes refused, 1 sung)', 13, CheckCount);
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestSlurredPhrases;
begin
  CheckSlurredPhrases(True);
end;

procedure TTestNeuralSynthInstrumentsSlow.TestSlurredPhrases;
begin
  CheckSlurredPhrases(False);
end;

procedure TTestNeuralSynthInstruments.TestOrchestralOracles;
type
  // A harmonic series: its count, sum, first and fifth amplitude.
  TSeriesCase = record
    Count: integer;
    Total, First, Fifth: Double;
  end;
  TNoteCase = record
    Changes: string;
    Hz: Double;
    SampleCount: integer;
    Peak, Rms: Double;
  end;
const
  { Python original at d809763, printed to 12 digits: brass.spectrum(TRUMPET, 440, 0.8, 0.5), (HORN, 110, 0.2),
    (TUBA, 55, 1.15); strings.bowed(VIOLIN, 440, 0.9), bowed(CELLO, 98, 0.2), plucked(BASS, 55, 0.5, 1.5);
    organ._pipe_harmonics('reed', 220, 7000), ('flute', 523.25, 3000); choir.spectrum('sopranos', 'aah', 880, 0.7,
    1.02, 20), ('basses', 'mm', 98, 0.3). }
  csSeries: array[0..9] of TSeriesCase = (
    (Count: 35; Total: 2.61996011761; First: 0.10986785861; Fifth: 0.366104086915),
    (Count: 141; Total: 1.04163910369; First: 0.223428718934; Fifth: 0.0766933351779),
    (Count: 282; Total: 11.4975813412; First: 0.180238321577; Fifth: 0.8105992501),
    (Count: 34; Total: 8.35245344917; First: 0.439296363198; Fifth: 0.463310526086),
    (Count: 156; Total: 1.86880337735; First: 0.995853656377; Fifth: 0.0628877455066),
    (Count: 279; Total: 2.94817022465; First: 0.54081752527; Fifth: 0.0798369186002),
    (Count: 72; Total: 7.20123896062; First: 0.999999521717; Fifth: 0.502937970664),
    (Count: 30; Total: 1.07958498318; First: 0.999537597021; Fifth: 0.012121846539),
    (Count: 17; Total: 27.7422529164; First: 27.3905386335; Fifth: 0.00518265291264),
    (Count: 155; Total: 2.26691441302; First: 1.18219078288; Fifth: 0.0200449772298));
  { organ.organ_note(hz, n, defaults with the changes and detune 0, 'studio:1:oracle'): stereo; with no chiff,
    no click, no chorus and no detune it draws nothing, so the samples are the original's. }
  csOrganNotes: array[0..2] of TNoteCase = (
    (Changes: 'registration=4'; Hz: 220.0; SampleCount: 24000; Peak: 1.69952489536; Rms: 0.681461159762),
    (Changes: 'registration=5;tone=4000'; Hz: 1000.0; SampleCount: 9600; Peak: 1.54134716307; Rms: 0.468887953441),
    (Changes: 'registration=4;drawbars=8400000;ring=0.5'; Hz: 65.41; SampleCount: 48000; Peak: 1.47970400303;
      Rms: 0.734941567477));
  // organ._drawn_ranks(261.63, 608756045) and (3000, 888888888): drawbar, Hz, gain per rank.
  csCathedralRanks: array[0..20] of Double = (0, 130.815, 0.501187233627, 2, 261.63, 1.0,
    3, 523.26, 0.707945784384, 4, 784.89, 0.354813389234, 5, 1046.52, 0.501187233627, 7, 1569.78, 0.251188643151,
    8, 2093.04, 0.354813389234);
  csFullRanks: array[0..14] of Double = (0, 1500.0, 1.0, 1, 4500.0, 1.732050807569, 2, 3000.0, 1.0,
    3, 6000.0, 1.732050807569, 6, 3750.0, 1.0);
  // singing.mouth(48000, 40000, defaults with syllable la, (), 100): (sample, level) of its keys.
  csMouthLa: array[0..8, 0..1] of Double = ((100, 0.5), (2500, 0.5), (2596, 0.5), (3076, 0.533493649), (3556, 0.625),
    (4036, 0.75), (4516, 0.875), (4996, 0.966506351), (5476, 1.0));

  procedure CheckSeries(CasePos: integer; const Found: TSynthSignal);
  var
    Total: Double;
    HarmonicPos: integer;
  begin
    Total := 0;
    for HarmonicPos := 0 to High(Found) do Total := Total + Found[HarmonicPos];
    AssertEquals(Format('series %d count', [CasePos]), csSeries[CasePos].Count, Length(Found));
    AssertTrue(Format('series %d: sum %.12g against %.12g, first %.12g against %.12g, fifth %.12g against %.12g',
      [CasePos, Total, csSeries[CasePos].Total, Found[0], csSeries[CasePos].First, Found[4], csSeries[CasePos].Fifth]),
      (Abs(Total / csSeries[CasePos].Total - 1) <= 1e-6) and (Abs(Found[0] / csSeries[CasePos].First - 1) <= 1e-6) and
      (Abs(Found[4] / csSeries[CasePos].Fifth - 1) <= 1e-6));
  end;

  procedure CheckRanks(const Name: string; const Found: TSynthOrganRanks; const Expected: array of Double);
  var
    RankPos: integer;
  begin
    AssertEquals(Name + ' ranks', Length(Expected) div 3, Length(Found));
    for RankPos := 0 to High(Found) do
    begin
      AssertEquals(Name + ' drawbar', Round(Expected[3 * RankPos]), Found[RankPos].Drawbar);
      AssertEquals(Name + ' Hz', Expected[3 * RankPos + 1], Found[RankPos].Hz, 1e-9);
      AssertEquals(Name + ' gain', Expected[3 * RankPos + 2], Found[RankPos].Gain, 1e-11);
    end;
  end;

var
  Fft: TSynthFFT;
  Organ: TSynthInstrument;
  Settings: TSynthSettingValues;
  Sound: TSynthChannels;
  Choir: TSynthChoirSettings;
  Keys: TSynthMouthKeys;
  Kinds: TSynthIndexArray;
  ChangeList: TStringArray;
  PointFormat: TFormatSettings;
  CasePos, ChangePos, KeyPos: integer;
  Largest: Double;
begin
  Fft := Default(TSynthFFT);
  PointFormat := DefaultFormatSettings;
  PointFormat.DecimalSeparator := '.';
  CheckSeries(0, SynthBrassSpectrum(SynthBrassBody(sbkTrumpet), 440.0, 0.8, 0.5));
  CheckSeries(1, SynthBrassSpectrum(SynthBrassBody(sbkHorn), 110.0, 0.2));
  CheckSeries(2, SynthBrassSpectrum(SynthTubaBody, 55.0, 1.15));
  CheckSeries(3, SynthBowedHarmonics(sskViolin, 440.0, 0.9));
  CheckSeries(4, SynthBowedHarmonics(sskCello, 98.0, 0.2));
  CheckSeries(5, SynthPluckedHarmonics(sskBass, 55.0, 0.5, 1.5));
  CheckSeries(6, SynthPipeHarmonics('reed', 220.0, 7000.0));
  CheckSeries(7, SynthPipeHarmonics('flute', 523.25, 3000.0));
  CheckSeries(8, SynthChoirSpectrum(3, 1, 880.0, 0.7, 1.02, 20.0));
  CheckSeries(9, SynthChoirSpectrum(0, csSynthMm, 98.0, 0.3));
  CheckRanks('cathedral', SynthOrganRanks(261.63, '608756045'), csCathedralRanks);
  CheckRanks('full', SynthOrganRanks(3000.0, '888888888'), csFullRanks);
  // percussion.ring_seconds(TIMPANO, 98, 1.5), mode_frequencies(TOM, 150)[5], ring_seconds(SNARE, 185).
  AssertEquals('timpano ring', 4.13188201424, SynthDrumRingSeconds(shkTimpano, 98.0, 1.5), 1e-10);
  AssertEquals('tom mode 5', 437.7, SynthDrumModes(shkTom, 150.0)[5], 1e-9);
  AssertEquals('snare ring', 0.256677346966, SynthDrumRingSeconds(shkSnare, 185.0), 1e-11);
  // choir.section('mixed', 60, 8): four tenors, four altos; ('women', 50, 5): altos; ('men', 80, 3): tenors.
  Kinds := SynthChoirSection(0, 60.0, 8);
  AssertEquals('mixed section', '1 1 1 1 2 2 2 2', Format('%d %d %d %d %d %d %d %d', [Kinds[0], Kinds[1], Kinds[2], Kinds[3],
    Kinds[4], Kinds[5], Kinds[6], Kinds[7]]));
  Kinds := SynthChoirSection(2, 50.0, 5);
  AssertEquals('women section', 5, Length(Kinds));
  AssertEquals('women at MIDI 50: altos', 2, Kinds[4]);
  Kinds := SynthChoirSection(1, 80.0, 3);
  AssertEquals('men at MIDI 80: tenors', 1, Kinds[2]);
  Choir := Default(TSynthChoirSettings);
  Choir.Syllable := 1; // la
  Choir.Turn := 0.5;
  Keys := SynthChoirMouth(48000, 40000, Choir, nil, 100);
  AssertEquals('mouth keys of la', Length(csMouthLa), Length(Keys));
  for KeyPos := 0 to High(Keys) do
  begin
    AssertEquals('mouth key sample', Round(csMouthLa[KeyPos, 0]), Keys[KeyPos].At);
    AssertEquals('mouth key level', csMouthLa[KeyPos, 1], Keys[KeyPos].Level, 1e-9);
  end;
  Organ := SynthInstrumentNamed('organ');
  Largest := 0;
  for CasePos := 0 to High(csOrganNotes) do
    with csOrganNotes[CasePos] do
    begin
      Settings := Organ.DefaultSettings;
      Settings[Organ.SettingIndex('detune')] := 0;
      ChangeList := Changes.Split([';']);
      for ChangePos := 0 to High(ChangeList) do
        Settings[Organ.SettingIndex(ChangeList[ChangePos].Split(['='])[0])] :=
          StrToFloat(ChangeList[ChangePos].Split(['='])[1], PointFormat);
      Sound := Organ.Note(Fft, Hz, SampleCount, Settings, 'studio:1:oracle');
      AssertEquals('organ channels', 2, Length(Sound));
      Peak := Max(SynthPeak(Sound[0]), SynthPeak(Sound[1]));
      Rms := Sqrt(0.5 * (Sqr(SynthRms(Sound[0])) + Sqr(SynthRms(Sound[1]))));
      Largest := Max(Largest, Max(Abs(Peak / csOrganNotes[CasePos].Peak - 1), Abs(Rms / csOrganNotes[CasePos].Rms - 1)));
      AssertTrue(Format('organ %s: peak %.12g against %.12g, rms %.12g against %.12g', [Changes, Peak, csOrganNotes[CasePos].Peak,
        Rms, csOrganNotes[CasePos].Rms]), (Abs(Peak / csOrganNotes[CasePos].Peak - 1) <= 1e-6) and
        (Abs(Rms / csOrganNotes[CasePos].Rms - 1) <= 1e-6));
    end;
  WriteLn(Format('synth orchestral oracles: 10 series, 2 organ registrations, 3 percussion values, 3 sections, a mouth; ' +
    '3 organ notes, largest relative error of peak or rms %.1e (tolerance 1e-6)', [Largest]));
  SynthFFTRelease(Fft);
end;

procedure TTestNeuralSynthInstruments.TestRefusals;
var
  Fft: TSynthFFT;
  CheckCount: integer;

  procedure SpiccatoSlur;
  var
    Violins: TSynthInstrument;
    Settings: TSynthSettingValues;
    Phrase: TSynthPhrase;
  begin
    Violins := SynthInstrumentNamed('violins');
    Settings := Violins.DefaultSettings;
    Settings[Violins.SettingIndex('stroke')] := csSynthSpiccato;
    SetLength(Phrase, 1);
    Phrase[0].StartSample := 500;
    Phrase[0].Semitones := 2;
    Phrase[0].GlideSamples := 100;
    Violins.Note(Fft, 220, 1000, Settings, 'x', Phrase);
  end;

  // A timpani roll (ring 3 s) given a length under its ring: no held part to level.
  procedure ShortRoll;
  var
    Timpani: TSynthInstrument;
    Settings: TSynthSettingValues;
  begin
    Timpani := SynthInstrumentNamed('timpani');
    Settings := Timpani.DefaultSettings;
    Settings[Timpani.SettingIndex('stroke')] := 1;
    Timpani.Note(Fft, 110, 24000, Settings, 'x');
  end;

  procedure ExpectRefusal(const Expected: string; Attempt: integer);
  var
    Refusal: string;
  begin
    Refusal := '';
    try
      case Attempt of
        0: SpiccatoSlur;
        1: SynthInstrumentNamed('kazoo');
        2: SynthInstrumentNamed('kick').Note(Fft, 220, 100, SynthInstrumentNamed('kick').DefaultSettings);
        3: SynthInstrumentNamed('pluck').Hit(Fft, SynthInstrumentNamed('pluck').DefaultSettings, 0.5);
        4: SynthInstrumentNamed('pad').PadLayers(Fft, SynthInstrumentNamed('pluck').DefaultSettings, [57], csSynthNoSubNote, 'x');
        5: SynthInstrumentNamed('pluck').SettingValue(SynthInstrumentNamed('pluck').DefaultSettings, 'index');
        6: ShortRoll;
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
  ExpectRefusal('violins slurs bowed notes only: a slur needs stroke sustain or tremolo, not spiccato.', 0);
  ExpectRefusal('Synth has no instrument ''kazoo''.', 1);
  ExpectRefusal('kick is a drum, not a note.', 2);
  ExpectRefusal('pluck is a note, not a drum.', 3);
  ExpectRefusal('pad takes 9 settings, not 4.', 4);
  ExpectRefusal('pluck has no setting ''index''.', 5);
  ExpectRefusal('a roll of 24000 samples has no held part: a seeded note''s length is held plus ring (ring 144000 samples)', 6);
  AssertEquals('refusals', 7, CheckCount);
  SynthFFTRelease(Fft);
end;

initialization
  RegisterTest(TTestNeuralSynthInstruments);
  if SynthSlowTests then RegisterTest(TTestNeuralSynthInstrumentsSlow);

finalization
  SynthFFTRelease(KeptFft);
  FreeAndNil(InstrumentsFixture);
end.
