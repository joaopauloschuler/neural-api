unit TestNeuralSynthSounds;
(*
Tests for the 41 Synth sound effects (neuralsynthsounds): the table against
tests/fixtures/synth/sounds.json (names, descriptions, uses, durations, ranges,
pitch and intensity settings and their words); each sound's three fixture renders
by the file's own rules (12 exact within exact_rule, 29 random inside the widened
range for 3 seeds each); the 29 random sounds' means over csMeanSeeds seeds against
the original's (mean_rule); then the original's properties for all 41: pitch follows
the setting, the finisher's loudness by intensity (or the peak ceiling holds it) and
length at both ends of the duration range, test_sound_is_clean's checks, same seed
same samples, another seed differs where the sound is random, finite and under the
-9 dBFS ceiling; the lookup and the refusal sentences.
The default run (TTestNeuralSynthSounds) checks every sound at its first fixture render
(seed 1) and the rest on the exact sounds and csFewSounds; TTestNeuralSynthSoundsSlow
(NEURAL_SLOW_TESTS=1) checks every sound at every render, seed, intensity and range end.
Every render runs on a pool of threads, one TSynthFFT each (KeepAll), so the suite
also renders sounds on several threads at once.
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}

interface

uses
  Classes, SysUtils, Math, fpcunit, testregistry, fpjson, jsonparser,
  neuralsynthdsp, neuralsynthsounds, neuralthread, SynthMeasures;

type
  TTestNeuralSynthSounds = class(TTestCase)
  published
    procedure TestTableMatchesFixture;
    procedure TestExactSounds;
    // Every random sound at its first fixture render, seed 1.
    procedure TestRandomSounds;
    // Per measure of mean_rule, our mean over csMeanSeeds seeds within its limit of the original's mean (csFewSounds).
    procedure TestRandomMeans;
    // log2 of the centroid at pitch +12 over pitch 0, against the original's (the exact sounds and csFewSounds).
    procedure TestPitchFollows;
    { Intensity 0, 0.5 and 1 (0.5 only for the random sounds outside csFewSounds): loudest 400 ms at
      -27 + (intensity - 0.5) * 6 LUFS, unless the ceiling holds the peak. }
    procedure TestFinisherLoudnessByIntensity;
    // Both ends of each duration range (the low end only outside csFewSounds): round(duration x 48000) samples, zero ends.
    procedure TestFinisherLengthAtRangeEnds;
    // test_sound_is_clean's edge, DC and loudness floor checks at the renders of TestFinisherLoudnessByIntensity.
    procedure TestSoundIsClean;
    // csFewSounds again on another thread and TSynthFFT, thunder and crackle on this thread: the same samples.
    procedure TestSameSeedSameSamples;
    // Seeds 1 and 2 of the exact sounds and csFewSounds.
    procedure TestDifferentSeedsDiffer;
    // Every render of this suite was mono, finite, not silent and under the ceiling.
    procedure TestFiniteUnderCeiling;
    procedure TestLookupAndRefusals;
  end;

  // Every sound at every fixture render, seed, intensity and range end; registered only when SynthSlowTests.
  TTestNeuralSynthSoundsSlow = class(TTestCase)
  published
    // Every random sound at its three fixture renders, csSeedVariants seeds each.
    procedure TestRandomSounds;
    procedure TestRandomMeans;
    procedure TestPitchFollows;
    procedure TestFinisherLoudnessByIntensity;
    procedure TestFinisherLengthAtRangeEnds;
    procedure TestSoundIsClean;
    procedure TestSameSeedSameSamples;
    procedure TestDifferentSeedsDiffer;
    procedure TestFiniteUnderCeiling;
  end;

implementation

const
  // Seeds per fixture render of a random sound in TTestNeuralSynthSoundsSlow (1 in the default run).
  csSeedVariants = 3;
  // Seeds of the means rule (TestRandomMeans): csMeanSeeds renders per sound at the default settings.
  csMeanSeeds = 24;
  { Cheap random sounds of four generators: the default run's means, pitch, intensities, range ends,
    same seed and other seed checks of the random sounds. }
  csFewSounds: array[0..3] of string = ('click', 'footstep', 'thud', 'brakes');
  csIntensities: array[0..2] of Double = (0.0, 0.5, 1.0);
  // Over 10^(-9/20), the ceiling of a finished sound: float32 rounding.
  csCeilingSlack = 1e-6;

type
  { One render the tests ask for: Duration 0 is the sound's own (then its measures are
    taken too); Copy tells apart two renders of the same settings. }
  // Coded by Claude (AI).
  TRenderRequest = record
    Name: string;
    Duration, Pitch, Intensity: Double;
    Seed, Copy: integer;
  end;
  TRenderRequests = array of TRenderRequest;

  // A render made for the tests, kept for the tests that read it again.
  // Coded by Claude (AI).
  TKeptRender = record
    Request: TRenderRequest;
    Sound: TSynthChannels;
    Measures: TSynthMeasures;
    Error: string;
  end;
  TKeptRenders = array of TKeptRender;

  { Renders Requests[i] into Renders[i] for the next free i (shared NextIndex), with its own TSynthFFT. }
  // Coded by Claude (AI).
  TRenderWorker = class(TThread)
  public
    Requests: TRenderRequests;
    Renders: TKeptRenders;
    NextIndex: PLongint;
    // An exception outside a render (class: message), '' when none.
    WorkerError: string;
    procedure Execute; override;
  end;

var
  SoundsFixture: TJSONObject = nil;
  KeptRenders: TKeptRenders;
  RenderCount: integer = 0;
  RenderProblems: string = '';

function Fixture: TJSONObject;
begin
  if SoundsFixture = nil then SoundsFixture := SynthFixtureJson('sounds.json') as TJSONObject;
  Result := SoundsFixture;
end;

function FixtureSounds: TJSONArray;
begin
  Result := Fixture.Arrays['sounds'];
end;

function Ceiling: Double;
begin
  Result := Power(10, csSynthPeakCeilingDb / 20);
end;

function AllFinite(const Sound: TSynthChannels): boolean;
var
  ChannelPos, SamplePos: integer;
begin
  Result := Length(Sound) > 0;
  for ChannelPos := 0 to High(Sound) do
    for SamplePos := 0 to High(Sound[ChannelPos]) do
      if IsNan(Sound[ChannelPos][SamplePos]) or IsInfinite(Sound[ChannelPos][SamplePos]) then Exit(False);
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

function Request(const Name: string; Pitch, Intensity: Double; Seed: integer; Duration: Double = 0;
  Copy: integer = 0): TRenderRequest;
begin
  Result.Name := Name;
  Result.Duration := Duration;
  Result.Pitch := Pitch;
  Result.Intensity := Intensity;
  Result.Seed := Seed;
  Result.Copy := Copy;
end;

function SameRequest(const A, B: TRenderRequest): boolean;
begin
  Result := (A.Name = B.Name) and (A.Duration = B.Duration) and (A.Pitch = B.Pitch) and (A.Intensity = B.Intensity) and
    (A.Seed = B.Seed) and (A.Copy = B.Copy);
end;

function KeptIndex(const Wanted: TRenderRequest): integer;
var
  KeptPos: integer;
begin
  for KeptPos := 0 to High(KeptRenders) do
    if SameRequest(KeptRenders[KeptPos].Request, Wanted) then Exit(KeptPos);
  Result := -1;
end;

// The render of Wanted: the sound's own duration when Duration is 0, then measured too.
function RenderOf(var Fft: TSynthFFT; const Wanted: TRenderRequest): TKeptRender;
var
  Duration: Double;
begin
  Result := Default(TKeptRender);
  Result.Request := Wanted;
  Duration := Wanted.Duration;
  if Duration = 0 then Duration := SynthSoundNamed(Wanted.Name).Duration;
  Result.Sound := SynthRenderSound(Fft, Wanted.Name, Duration, Wanted.Pitch, Wanted.Intensity, Wanted.Seed);
  if Wanted.Duration = 0 then Result.Measures := SynthMeasuresOf(Fft, Result.Sound, True);
end;

procedure TRenderWorker.Execute;
var
  Fft: TSynthFFT;
  RenderPos: integer;
begin
  Fft := Default(TSynthFFT);
  try
    repeat
      RenderPos := InterLockedIncrement(NextIndex^) - 1;
      if RenderPos > High(Requests) then Break;
      try
        Renders[RenderPos] := RenderOf(Fft, Requests[RenderPos]);
      except
        on Failure: Exception do
        begin
          Renders[RenderPos].Request := Requests[RenderPos];
          Renders[RenderPos].Error := Failure.ClassName + ': ' + Failure.Message;
        end;
      end;
      // A transform of the longest sounds keeps tens of MB: not across renders.
      if Length(Renders[RenderPos].Sound) > 0 then
        if Length(Renders[RenderPos].Sound[0]) > 4 * csSynthRate then SynthFFTRelease(Fft);
    until False;
    SynthFFTRelease(Fft);
  except
    on Failure: Exception do WorkerError := Failure.ClassName + ': ' + Failure.Message;
  end;
end;

{ Renders the Wanted renders not kept yet on NeuralDefaultThreadCount threads and keeps them; a
  render that failed, is not mono, not finite, silent or over the ceiling goes to RenderProblems. }
procedure KeepAll(const Wanted: array of TRenderRequest);
var
  Missing: TRenderRequests;
  Renders: TKeptRenders;
  Workers: array of TRenderWorker;
  WantedPos, MissingPos, WorkerPos, KeptCount: integer;
  WorkerErrors: string;
  NextIndex: longint;
  Sound: TSynthChannels;
begin
  Missing := nil;
  for WantedPos := 0 to High(Wanted) do
  begin
    if KeptIndex(Wanted[WantedPos]) >= 0 then Continue;
    MissingPos := 0;
    while (MissingPos <= High(Missing)) and not SameRequest(Missing[MissingPos], Wanted[WantedPos]) do Inc(MissingPos);
    if MissingPos > High(Missing) then Insert(Wanted[WantedPos], Missing, Length(Missing));
  end;
  if Length(Missing) = 0 then Exit;
  Renders := nil;
  SetLength(Renders, Length(Missing));
  NextIndex := 0;
  Workers := nil;
  SetLength(Workers, Max(1, Min(NeuralDefaultThreadCount, Length(Missing))));
  for WorkerPos := 0 to High(Workers) do
  begin
    Workers[WorkerPos] := TRenderWorker.Create(True);
    Workers[WorkerPos].Requests := Missing;
    Workers[WorkerPos].Renders := Renders;
    Workers[WorkerPos].NextIndex := @NextIndex;
    Workers[WorkerPos].Start;
  end;
  WorkerErrors := '';
  for WorkerPos := 0 to High(Workers) do
  begin
    Workers[WorkerPos].WaitFor;
    if Workers[WorkerPos].WorkerError <> '' then WorkerErrors := WorkerErrors + ' ' + Workers[WorkerPos].WorkerError;
    Workers[WorkerPos].Free;
  end;
  if WorkerErrors <> '' then raise Exception.Create('a render thread failed outside its renders:' + WorkerErrors);
  KeptCount := Length(KeptRenders);
  SetLength(KeptRenders, KeptCount + Length(Renders));
  for MissingPos := 0 to High(Renders) do
  begin
    KeptRenders[KeptCount + MissingPos] := Renders[MissingPos];
    Inc(RenderCount);
    Sound := Renders[MissingPos].Sound;
    with Renders[MissingPos].Request do
      if (Renders[MissingPos].Error <> '') or (Length(Sound) <> 1) or not AllFinite(Sound) or
        (SynthPeak(Sound[0]) > Ceiling * (1 + csCeilingSlack)) or (SynthPeak(Sound[0]) <= 0) then
        RenderProblems := RenderProblems + Format(' %s(%g s, pitch %g, intensity %g, seed %d)%s', [Name, Duration, Pitch,
          Intensity, Seed, Renders[MissingPos].Error]);
  end;
end;

function Kept(const Name: string; Pitch, Intensity: Double; Seed: integer; Duration: Double = 0;
  Copy: integer = 0): TKeptRender;
var
  Wanted: TRenderRequest;
begin
  Wanted := Request(Name, Pitch, Intensity, Seed, Duration, Copy);
  if KeptIndex(Wanted) < 0 then KeepAll([Wanted]);
  Result := KeptRenders[KeptIndex(Wanted)];
  if Result.Error <> '' then raise Exception.Create(Name + ': ' + Result.Error);
end;

// Whether Name is one of csFewSounds.
function IsFewSound(const Name: string): boolean;
var
  NamePos: integer;
begin
  for NamePos := 0 to High(csFewSounds) do
    if csFewSounds[NamePos] = Name then Exit(True);
  Result := False;
end;

// The fixture's first RenderCount renders of every sound of compare Compare ('' all), each for Seeds seeds.
function FixtureRequests(const Compare: string; RenderCount, Seeds: integer): TRenderRequests;
var
  SoundPos, RenderPos, Seed: integer;
  Item, Fixed: TJSONObject;
begin
  Result := nil;
  for SoundPos := 0 to FixtureSounds.Count - 1 do
  begin
    Item := FixtureSounds.Objects[SoundPos];
    if (Compare <> '') and (Item.Strings['compare'] <> Compare) then Continue;
    for RenderPos := 0 to Min(RenderCount, Item.Arrays['renders'].Count) - 1 do
    begin
      Fixed := Item.Arrays['renders'].Objects[RenderPos];
      for Seed := 1 to Seeds do
        Insert(Request(Item.Strings['name'], Fixed.Floats['pitch'], Fixed.Floats['intensity'], Seed), Result, Length(Result));
    end;
  end;
end;

procedure TTestNeuralSynthSounds.TestTableMatchesFixture;
var
  SoundPos: integer;
  Item, Settings: TJSONObject;
  Sound: TSynthSound;
  SoundSettings: TSynthSoundSettings;
begin
  AssertEquals('sounds in the fixture', 41, FixtureSounds.Count);
  AssertEquals('sounds in the table', 41, SynthSoundCount);
  for SoundPos := 0 to FixtureSounds.Count - 1 do
  begin
    Item := FixtureSounds.Objects[SoundPos];
    Sound := SynthSoundAt(SoundPos);
    AssertEquals('name at ' + IntToStr(SoundPos), Item.Strings['name'], Sound.Name);
    AssertEquals(Sound.Name + ' description', Item.Strings['description'], Sound.Description);
    AssertEquals(Sound.Name + ' use', Item.Strings['use'], Sound.Use);
    AssertTrue(Sound.Name + ' duration', Item.Floats['duration'] = Sound.Duration);
    AssertTrue(Sound.Name + ' duration low', Item.Arrays['duration_range'].Floats[0] = Sound.DurationLow);
    AssertTrue(Sound.Name + ' duration high', Item.Arrays['duration_range'].Floats[1] = Sound.DurationHigh);
    AssertTrue(Sound.Name + ' has a generator', Assigned(Sound.Make));
    AssertEquals(Sound.Name + ' index', SoundPos, SynthSoundIndex(Sound.Name));
    SoundSettings := SynthSoundSettings(Sound);
    AssertTrue(Sound.Name + ' duration setting', (SoundSettings[0].Name = 'duration') and
      (SoundSettings[0].Default = Sound.Duration) and (SoundSettings[0].Low = Sound.DurationLow) and
      (SoundSettings[0].High = Sound.DurationHigh));
  end;
  Settings := Fixture.Objects['settings'];
  SoundSettings := SynthSoundSettings(SynthSoundAt(0));
  AssertEquals('pitch name', 'pitch', SoundSettings[1].Name);
  AssertTrue('pitch default and range', (Settings.Objects['pitch'].Floats['default'] = SoundSettings[1].Default) and
    (Settings.Objects['pitch'].Floats['low'] = SoundSettings[1].Low) and
    (Settings.Objects['pitch'].Floats['high'] = SoundSettings[1].High));
  AssertEquals('intensity name', 'intensity', SoundSettings[2].Name);
  AssertTrue('intensity default and range', (Settings.Objects['intensity'].Floats['default'] = SoundSettings[2].Default) and
    (Settings.Objects['intensity'].Floats['low'] = SoundSettings[2].Low) and
    (Settings.Objects['intensity'].Floats['high'] = SoundSettings[2].High));
  AssertEquals('pitch words', Settings.Objects['pitch'].Strings['words'], SoundSettings[1].Words);
  AssertEquals('intensity words', Settings.Objects['intensity'].Strings['words'], SoundSettings[2].Words);
  // Duration: the original's words less their pointer to the original's command line (ours).
  AssertEquals('duration words', StringReplace(Settings.Objects['duration'].Strings['words'], ', see vidgen list-sfx', '',
    []), SoundSettings[0].Words);
end;

procedure TTestNeuralSynthSounds.TestExactSounds;
var
  SoundPos, RenderPos, ExactCount: integer;
  Item, Fixed: TJSONObject;
  Errors, Largest: TSynthExactErrors;
begin
  KeepAll(FixtureRequests('exact', 3, 1));
  Largest := Default(TSynthExactErrors);
  ExactCount := 0;
  for SoundPos := 0 to FixtureSounds.Count - 1 do
  begin
    Item := FixtureSounds.Objects[SoundPos];
    if Item.Strings['compare'] <> 'exact' then Continue;
    Inc(ExactCount);
    for RenderPos := 0 to Item.Arrays['renders'].Count - 1 do
    begin
      Fixed := Item.Arrays['renders'].Objects[RenderPos];
      Errors := SynthExactErrors(Kept(Item.Strings['name'], Fixed.Floats['pitch'], Fixed.Floats['intensity'], 1).Measures,
        SynthMeasuresFromJson(Fixed.Objects['reference']));
      Largest.Peak := Max(Largest.Peak, Errors.Peak);
      Largest.Rms := Max(Largest.Rms, Errors.Rms);
      Largest.Centroid := Max(Largest.Centroid, Errors.Centroid);
      Largest.Lufs := Max(Largest.Lufs, Errors.Lufs);
      Largest.BandShare := Max(Largest.BandShare, Errors.BandShare);
      Largest.Quarter := Max(Largest.Quarter, Errors.Quarter);
      AssertTrue(Item.Strings['name'] + ': samples or channels differ', Errors.SamplesEqual);
      AssertTrue(Format('%s pitch %g intensity %g outside exact_rule: peak %.2e rms %.2e centroid %.2e lufs %.2e ' +
        'bands %.2e quarters %.2e', [Item.Strings['name'], Fixed.Floats['pitch'], Fixed.Floats['intensity'], Errors.Peak,
        Errors.Rms, Errors.Centroid, Errors.Lufs, Errors.BandShare, Errors.Quarter]), Errors.Passed);
    end;
  end;
  WriteLn(Format('synth sounds exact: %d sounds x 3 renders, largest peak %.1e rms %.1e centroid %.1e (relative, 1e-5); ' +
    'loudness %.1e (absolute, 1e-4); bands %.1e quarters %.1e (absolute, 1e-6)', [ExactCount, Largest.Peak, Largest.Rms,
    Largest.Centroid, Largest.Lufs, Largest.BandShare, Largest.Quarter]));
  AssertEquals('exact sounds', 12, ExactCount);
end;

{ The random sounds inside the widened range: every fixture render for csSeedVariants seeds when IsFull,
  else the first render, seed 1. }
procedure CheckRandomSounds(IsFull: boolean);
var
  SoundPos, RenderPos, Seed, RangeCount, CheckedCount, RenderCount, SeedCount: integer;
  Item, Fixed: TJSONObject;
  RangeResult: TSynthRangeResult;
  WorstUse: Double;
  WorstName, Outside: string;
begin
  if IsFull then
  begin
    RenderCount := 3;
    SeedCount := csSeedVariants;
  end
  else
  begin
    RenderCount := 1;
    SeedCount := 1;
  end;
  KeepAll(FixtureRequests('range', RenderCount, SeedCount));
  Outside := '';
  RangeCount := 0;
  CheckedCount := 0;
  for SoundPos := 0 to FixtureSounds.Count - 1 do
  begin
    Item := FixtureSounds.Objects[SoundPos];
    if Item.Strings['compare'] <> 'range' then Continue;
    Inc(RangeCount);
    WorstUse := 0;
    WorstName := '';
    for RenderPos := 0 to RenderCount - 1 do
    begin
      Fixed := Item.Arrays['renders'].Objects[RenderPos];
      for Seed := 1 to SeedCount do
      begin
        RangeResult := SynthRangeCheck(Kept(Item.Strings['name'], Fixed.Floats['pitch'], Fixed.Floats['intensity'],
          Seed).Measures, SynthMeasuresFromJson(Fixed.Objects['reference']), Fixed.Objects['range'],
          Fixture.Objects['range_margins'], Fixture.Floats['range_widening'], Fixed.Find('allowance') as TJSONObject);
        Inc(CheckedCount);
        TAssert.AssertEquals(Item.Strings['name'] + ' checks (length, peak, rms, centroid, loudness, 10 bands, 4 quarters)', 19,
          RangeResult.CheckCount);
        if RangeResult.WorstUse >= WorstUse then
        begin
          WorstUse := RangeResult.WorstUse;
          WorstName := Format('%s (pitch %g, intensity %g, seed %d)', [RangeResult.WorstName, Fixed.Floats['pitch'],
            Fixed.Floats['intensity'], Seed]);
        end;
        if RangeResult.Outside <> '' then
          Outside := Outside + Format('; %s pitch %g intensity %g seed %d:%s', [Item.Strings['name'], Fixed.Floats['pitch'],
            Fixed.Floats['intensity'], Seed, RangeResult.Outside]);
      end;
    end;
    WriteLn(Format('synth sounds range %-12s %d renders x %d seeds; closest to its limit: %s at %.2f of the allowance',
      [Item.Strings['name'], RenderCount, SeedCount, WorstName, WorstUse]));
  end;
  TAssert.AssertEquals('renders outside the widened range', '', Outside);
  TAssert.AssertEquals('random sounds', 29, RangeCount);
  TAssert.AssertEquals('random renders checked', 29 * RenderCount * SeedCount, CheckedCount);
end;

procedure TTestNeuralSynthSounds.TestRandomSounds;
begin
  CheckRandomSounds(False);
end;

procedure TTestNeuralSynthSoundsSlow.TestRandomSounds;
begin
  CheckRandomSounds(True);
end;

// A measure of mean_rule in its unit (Key: peak_db, rms_db, lufs, centroid_octaves, band_db, energy_quarter).
function MeanUnitValue(const Measures: TSynthMeasures; const Key: string; Element: integer; BandDbFloor: Double): Double;
begin
  if Key = 'peak_db' then Result := 20 * Log10(Max(Measures.Peak, 1e-30))
  else if Key = 'rms_db' then Result := 20 * Log10(Max(Measures.Rms, 1e-30))
  else if Key = 'lufs' then Result := Measures.Lufs
  else if Key = 'centroid_octaves' then Result := Log2(Max(Measures.CentroidHz, 1e-30))
  else if Key = 'band_db' then Result := Max(10 * Log10(Max(Measures.BandShares[Element], 1e-30)), BandDbFloor)
  else if Key = 'energy_quarter' then Result := Measures.EnergyQuarters[Element]
  else raise Exception.Create('sounds.json mean_rule: unknown measure ' + Key);
end;

// mean_rule for every random sound when IsFull, else for csFewSounds.
procedure CheckRandomMeans(IsFull: boolean);
var
  SoundPos, Seed, KeyPos, Element, SoundCount, MeasureCount: integer;
  Item, Means, Rule: TJSONObject;
  Name, Key, WorstName, Failures: string;
  Wanted: TRenderRequests;
  Values: array[1..csMeanSeeds] of Double;
  OurMean, OurSd, TheirMean, TheirSd, TheirSeeds, Limit, Use, WorstUse, StandardErrors, BandDbFloor: Double;
begin
  Rule := Fixture.Objects['mean_rule'];
  TheirSeeds := Rule.Floats['seeds'];
  StandardErrors := Rule.Floats['standard_errors'];
  BandDbFloor := Rule.Floats['band_db_floor'];
  Wanted := nil;
  for SoundPos := 0 to FixtureSounds.Count - 1 do
    if (FixtureSounds.Objects[SoundPos].Strings['compare'] = 'range') and
      (IsFull or IsFewSound(FixtureSounds.Objects[SoundPos].Strings['name'])) then
      for Seed := 1 to csMeanSeeds do
        Insert(Request(FixtureSounds.Objects[SoundPos].Strings['name'], 0, 0.5, Seed), Wanted, Length(Wanted));
  KeepAll(Wanted);
  Failures := '';
  SoundCount := 0;
  MeasureCount := 0;
  for SoundPos := 0 to FixtureSounds.Count - 1 do
  begin
    Item := FixtureSounds.Objects[SoundPos];
    Name := Item.Strings['name'];
    if (Item.Strings['compare'] <> 'range') or not (IsFull or IsFewSound(Name)) then Continue;
    Inc(SoundCount);
    Means := Item.Objects['means'];
    WorstUse := 0;
    WorstName := '';
    for KeyPos := 0 to Means.Count - 1 do
    begin
      Key := Means.Names[KeyPos];
      for Element := 0 to Means.Arrays[Key].Count - 1 do
      begin
        for Seed := 1 to csMeanSeeds do
          Values[Seed] := MeanUnitValue(Kept(Name, 0, 0.5, Seed).Measures, Key, Element, BandDbFloor);
        OurMean := Mean(Values);
        OurSd := StdDev(Values);
        TheirMean := Means.Arrays[Key].Arrays[Element].Floats[0];
        TheirSd := Means.Arrays[Key].Arrays[Element].Floats[1];
        Limit := StandardErrors * Sqrt(Sqr(TheirSd) / TheirSeeds + Sqr(OurSd) / csMeanSeeds) +
          Rule.Objects['floors'].Floats[Key];
        Use := Abs(OurMean - TheirMean) / Limit;
        Inc(MeasureCount);
        if Use >= WorstUse then
        begin
          WorstUse := Use;
          WorstName := Format('%s[%d] %.4g against %.4g', [Key, Element, OurMean, TheirMean]);
        end;
        if Use > 1 then
          Failures := Failures + Format('; %s %s[%d]: mean %.4g, the original''s %.4g, limit %.3g', [Name, Key, Element,
            OurMean, TheirMean, Limit]);
      end;
    end;
    WriteLn(Format('synth sounds means %-12s closest to its limit: %s at %.2f of the limit', [Name, WorstName, WorstUse]));
  end;
  WriteLn(Format('synth sounds means: %d random sounds x %d measures, %d seeds here, %g of the original''s',
    [SoundCount, MeasureCount div Max(SoundCount, 1), csMeanSeeds, TheirSeeds]));
  if IsFull then TAssert.AssertEquals('random sounds', 29, SoundCount)
  else TAssert.AssertEquals('random sounds', Length(csFewSounds), SoundCount);
  TAssert.AssertEquals('means outside the limit', '', Failures);
end;

procedure TTestNeuralSynthSounds.TestRandomMeans;
begin
  CheckRandomMeans(False);
end;

procedure TTestNeuralSynthSoundsSlow.TestRandomMeans;
begin
  CheckRandomMeans(True);
end;

// Whether the intensity and clean checks take sound SoundPos at intensity csIntensities[IntensityPos].
function IsIntensityChecked(IsFull: boolean; SoundPos, IntensityPos: integer): boolean;
begin
  Result := IsFull or (csIntensities[IntensityPos] = 0.5) or IsFewSound(SynthSoundAt(SoundPos).Name) or
    (FixtureSounds.Objects[SoundPos].Strings['compare'] = 'exact');
end;

// Renders the sounds and intensities IsIntensityChecked takes (pitch 0, seed 1); their count.
function KeepIntensityRenders(IsFull: boolean): integer;
var
  SoundPos, IntensityPos: integer;
  Wanted: TRenderRequests;
begin
  Wanted := nil;
  for SoundPos := 0 to SynthSoundCount - 1 do
    for IntensityPos := 0 to High(csIntensities) do
      if IsIntensityChecked(IsFull, SoundPos, IntensityPos) then
        Insert(Request(SynthSoundAt(SoundPos).Name, 0, csIntensities[IntensityPos], 1), Wanted, Length(Wanted));
  KeepAll(Wanted);
  Result := Length(Wanted);
end;

procedure CheckSoundIsClean(IsFull: boolean);
const
  // The original's: the first and last 0.5 ms under a quarter of the peak; |mean| under 1e-6; loudness at least
  // the target less 10 LU.
  csEdgeSeconds: Double = 0.0005;
  csEdgeShare = 0.25;
  csLargestMean = 1e-6;
  csLoudnessFloor = 10.0;
var
  SoundPos, IntensityPos, EdgeCount, SamplePos, RenderCount: integer;
  Name: string;
  Kept1: TKeptRender;
  Sound: TSynthSignal;
  Peak, EdgePeak, Sum, LargestMean, LowestLufs: Double;
begin
  RenderCount := KeepIntensityRenders(IsFull);
  EdgeCount := SynthSampleCount(csEdgeSeconds);
  LargestMean := 0;
  LowestLufs := 0;
  for SoundPos := 0 to SynthSoundCount - 1 do
  begin
    Name := SynthSoundAt(SoundPos).Name;
    for IntensityPos := 0 to High(csIntensities) do
    begin
      if not IsIntensityChecked(IsFull, SoundPos, IntensityPos) then Continue;
      Kept1 := Kept(Name, 0, csIntensities[IntensityPos], 1);
      Sound := Kept1.Sound[0];
      Peak := SynthPeak(Sound);
      EdgePeak := 0;
      for SamplePos := 0 to EdgeCount - 1 do
        EdgePeak := Max(EdgePeak, Max(Abs(Sound[SamplePos]), Abs(Sound[High(Sound) - SamplePos])));
      TAssert.AssertTrue(Format('%s intensity %g: an edge reaches %.3g of the peak', [Name, csIntensities[IntensityPos],
        EdgePeak / Peak]), EdgePeak < csEdgeShare * Peak);
      Sum := 0;
      for SamplePos := 0 to High(Sound) do Sum := Sum + Sound[SamplePos];
      LargestMean := Max(LargestMean, Abs(Sum / Length(Sound)));
      TAssert.AssertTrue(Format('%s intensity %g: mean %.3g (DC)', [Name, csIntensities[IntensityPos], Sum / Length(Sound)]),
        Abs(Sum / Length(Sound)) < csLargestMean);
      if (SoundPos = 0) and (IntensityPos = 0) then LowestLufs := Kept1.Measures.Lufs;
      LowestLufs := Min(LowestLufs, Kept1.Measures.Lufs);
      TAssert.AssertTrue(Format('%s intensity %g: %.2f LUFS, under %.0f', [Name, csIntensities[IntensityPos],
        Kept1.Measures.Lufs, csSynthSoundLufs - csLoudnessFloor]), Kept1.Measures.Lufs >= csSynthSoundLufs - csLoudnessFloor);
    end;
  end;
  WriteLn(Format('synth sounds clean: %d renders of 41 sounds: edges (0.5 ms) under a quarter of the peak, largest ' +
    '|mean| %.1e, quietest %.2f LUFS (floor %.0f)', [RenderCount, LargestMean, LowestLufs, csSynthSoundLufs - csLoudnessFloor]));
end;

procedure TTestNeuralSynthSounds.TestSoundIsClean;
begin
  CheckSoundIsClean(False);
end;

procedure TTestNeuralSynthSoundsSlow.TestSoundIsClean;
begin
  CheckSoundIsClean(True);
end;

// Pitch +12 against 0 of every exact sound, and of every random sound for csSeedVariants seeds when IsFull, else csFewSounds, seed 1.
procedure CheckPitchFollows(IsFull: boolean);
const
  // An exact sound's shift may differ from the original's by this (octaves).
  csExactTolerance = 1e-4;
var
  SoundPos, Seed, SeedCount, RandomCount: integer;
  Item, AtZero, AtTwelve: TJSONObject;
  Name: string;
  Wanted: TRenderRequests;
  Ours, Original, Low, High, Margin, LargestExact: Double;
begin
  KeepAll(FixtureRequests('exact', 3, 1));
  if IsFull then
  begin
    SeedCount := csSeedVariants;
    KeepAll(FixtureRequests('range', 3, csSeedVariants));
  end
  else
  begin
    SeedCount := 1;
    Wanted := nil;
    for SoundPos := 0 to Length(csFewSounds) - 1 do
    begin
      Insert(Request(csFewSounds[SoundPos], 0, 0.5, 1), Wanted, Length(Wanted));
      Insert(Request(csFewSounds[SoundPos], 12, 0.5, 1), Wanted, Length(Wanted));
    end;
    KeepAll(Wanted);
  end;
  LargestExact := 0;
  RandomCount := 0;
  Margin := Log2(1 + Fixture.Objects['range_margins'].Floats['centroid_ratio']);
  for SoundPos := 0 to FixtureSounds.Count - 1 do
  begin
    Item := FixtureSounds.Objects[SoundPos];
    Name := Item.Strings['name'];
    AtZero := Item.Arrays['renders'].Objects[0];
    AtTwelve := Item.Arrays['renders'].Objects[1];
    Original := Log2(AtTwelve.Objects['reference'].Floats['centroid_hz'] / AtZero.Objects['reference'].Floats['centroid_hz']);
    if Item.Strings['compare'] = 'exact' then
    begin
      Ours := Log2(Kept(Name, 12, 0.5, 1).Measures.CentroidHz / Kept(Name, 0, 0.5, 1).Measures.CentroidHz);
      LargestExact := Max(LargestExact, Abs(Ours - Original));
      TAssert.AssertTrue(Format('%s: pitch +12 moves the centroid %.5f octaves, the original %.5f', [Name, Ours, Original]),
        Abs(Ours - Original) <= csExactTolerance);
      Continue;
    end;
    if not (IsFull or IsFewSound(Name)) then Continue;
    Inc(RandomCount);
    // A random sound's shift varies with the seed: the shift between the original's observed centroid ranges,
    // widened by the centroid's margin (TestRandomMeans compares the centroid's mean).
    Low := Log2(AtTwelve.Objects['range'].Arrays['centroid_hz'].Floats[0] /
      AtZero.Objects['range'].Arrays['centroid_hz'].Floats[1]) - Margin;
    High := Log2(AtTwelve.Objects['range'].Arrays['centroid_hz'].Floats[1] /
      AtZero.Objects['range'].Arrays['centroid_hz'].Floats[0]) + Margin;
    for Seed := 1 to SeedCount do
    begin
      Ours := Log2(Kept(Name, 12, 0.5, Seed).Measures.CentroidHz / Kept(Name, 0, 0.5, Seed).Measures.CentroidHz);
      TAssert.AssertTrue(Format('%s seed %d: pitch +12 moves the centroid %.3f octaves, outside %.3f to %.3f', [Name, Seed,
        Ours, Low, High]), (Ours >= Low) and (Ours <= High));
      TAssert.AssertTrue(Format('%s seed %d: pitch +12 moves the centroid only %.3f octaves', [Name, Seed, Ours]), Ours > 0.4);
    end;
  end;
  WriteLn(Format('synth sounds pitch: +12 semitones moves the centroid of the 12 exact sounds within %.1e octaves of ' +
    'the original''s; of %d random ones (%d seeds) inside the shift the original''s ranges allow, all above 0.4 octaves',
    [LargestExact, RandomCount, SeedCount]));
end;

procedure TTestNeuralSynthSounds.TestPitchFollows;
begin
  CheckPitchFollows(False);
end;

procedure TTestNeuralSynthSoundsSlow.TestPitchFollows;
begin
  CheckPitchFollows(True);
end;

procedure CheckFinisherLoudnessByIntensity(IsFull: boolean);
var
  SoundPos, IntensityPos, CeilingCount, TargetCount: integer;
  Name: string;
  Measures: TSynthMeasures;
  Target, Largest: Double;
begin
  KeepIntensityRenders(IsFull);
  CeilingCount := 0;
  TargetCount := 0;
  Largest := 0;
  for SoundPos := 0 to SynthSoundCount - 1 do
  begin
    Name := SynthSoundAt(SoundPos).Name;
    for IntensityPos := 0 to High(csIntensities) do
    begin
      if not IsIntensityChecked(IsFull, SoundPos, IntensityPos) then Continue;
      Measures := Kept(Name, 0, csIntensities[IntensityPos], 1).Measures;
      Target := csSynthSoundLufs + (csIntensities[IntensityPos] - 0.5) * csSynthIntensityDb;
      if Abs(Measures.Peak / Ceiling - 1) <= csCeilingSlack then
      begin
        Inc(CeilingCount);
        TAssert.AssertTrue(Format('%s intensity %g: at the ceiling, yet louder (%.4f LUFS) than its target %.1f', [Name,
          csIntensities[IntensityPos], Measures.Lufs, Target]), Measures.Lufs < Target + 1e-4);
      end
      else
      begin
        Inc(TargetCount);
        Largest := Max(Largest, Abs(Measures.Lufs - Target));
        TAssert.AssertTrue(Format('%s intensity %g: %.5f LUFS, expected %.1f', [Name, csIntensities[IntensityPos], Measures.Lufs,
          Target]), Abs(Measures.Lufs - Target) <= 1e-4);
      end;
    end;
  end;
  WriteLn(Format('synth sounds intensity: %d renders on target (largest error %.1e LU), %d held by the -9 dBFS ceiling',
    [TargetCount, Largest, CeilingCount]));
end;

procedure TTestNeuralSynthSounds.TestFinisherLoudnessByIntensity;
begin
  CheckFinisherLoudnessByIntensity(False);
end;

procedure TTestNeuralSynthSoundsSlow.TestFinisherLoudnessByIntensity;
begin
  CheckFinisherLoudnessByIntensity(True);
end;

// The low end of every sound's duration range; the high end too of every sound when IsFull, else of csFewSounds.
procedure CheckFinisherLengthAtRangeEnds(IsFull: boolean);
var
  SoundPos, EndPos, CheckCount: integer;
  Sound: TSynthSound;
  Duration: Double;
  Wanted: TRenderRequests;
  Rendered: TSynthChannels;

  function IsEndChecked(EndPos: integer): boolean;
  begin
    Result := (EndPos = 0) or IsFull or IsFewSound(Sound.Name);
  end;

  function EndDuration(EndPos: integer): Double;
  begin
    if EndPos = 0 then Result := Sound.DurationLow else Result := Sound.DurationHigh;
  end;

begin
  Wanted := nil;
  for SoundPos := 0 to SynthSoundCount - 1 do
  begin
    Sound := SynthSoundAt(SoundPos);
    for EndPos := 0 to 1 do
      if IsEndChecked(EndPos) then Insert(Request(Sound.Name, 0, 0.5, 1, EndDuration(EndPos)), Wanted, Length(Wanted));
  end;
  KeepAll(Wanted);
  CheckCount := 0;
  for SoundPos := 0 to SynthSoundCount - 1 do
  begin
    Sound := SynthSoundAt(SoundPos);
    for EndPos := 0 to 1 do
    begin
      if not IsEndChecked(EndPos) then Continue;
      Duration := EndDuration(EndPos);
      Rendered := Kept(Sound.Name, 0, 0.5, 1, Duration).Sound;
      TAssert.AssertEquals(Format('%s %g s: samples', [Sound.Name, Duration]),
        Max(Round(Duration * csSynthRate), csSynthSoundMinSamples), Length(Rendered[0]));
      TAssert.AssertTrue(Format('%s %g s: the ends are not 0', [Sound.Name, Duration]),
        (Rendered[0][0] = 0) and (Rendered[0][High(Rendered[0])] = 0));
      Inc(CheckCount);
    end;
  end;
  WriteLn(Format('synth sounds duration: %d range ends of 41 sounds have round(duration x 48000) samples, ' +
    'zero at both ends', [CheckCount]));
end;

procedure TTestNeuralSynthSounds.TestFinisherLengthAtRangeEnds;
begin
  CheckFinisherLengthAtRangeEnds(False);
end;

procedure TTestNeuralSynthSoundsSlow.TestFinisherLengthAtRangeEnds;
begin
  CheckFinisherLengthAtRangeEnds(True);
end;

// Every sound when IsFull, else csFewSounds, rendered twice on the pool; thunder and crackle again on this thread.
procedure CheckSameSeedSameSamples(IsFull: boolean);
const
  csHere: array[0..1] of string = ('thunder', 'crackle');
var
  Fft: TSynthFFT;
  SoundPos, CheckCount: integer;
  Name: string;
  Wanted: TRenderRequests;
begin
  Wanted := nil;
  for SoundPos := 0 to SynthSoundCount - 1 do
    if IsFull or IsFewSound(SynthSoundAt(SoundPos).Name) then
    begin
      Insert(Request(SynthSoundAt(SoundPos).Name, 0, 0.5, 1), Wanted, Length(Wanted));
      Insert(Request(SynthSoundAt(SoundPos).Name, 0, 0.5, 1, 0, 1), Wanted, Length(Wanted));
    end;
  KeepAll(Wanted);
  CheckCount := 0;
  for SoundPos := 0 to SynthSoundCount - 1 do
  begin
    Name := SynthSoundAt(SoundPos).Name;
    if not (IsFull or IsFewSound(Name)) then Continue;
    TAssert.AssertTrue(Name + ': the same seed gave other samples',
      BitEqual(Kept(Name, 0, 0.5, 1).Sound, Kept(Name, 0, 0.5, 1, 0, 1).Sound));
    Inc(CheckCount);
  end;
  // On this thread, with a fresh TSynthFFT: the samples of the pool's threads.
  Fft := Default(TSynthFFT);
  for SoundPos := 0 to High(csHere) do
    TAssert.AssertTrue(csHere[SoundPos] + ' on the test''s thread differs', BitEqual(Kept(csHere[SoundPos], 0, 0.5, 1).Sound,
      SynthRenderSound(Fft, csHere[SoundPos], SynthSoundNamed(csHere[SoundPos]).Duration, 0, 0.5, 1)));
  SynthFFTRelease(Fft);
  WriteLn(Format('synth sounds seeds: %d sounds rendered twice on a pool of %d threads give the same samples; ' +
    'thunder and crackle also on the test''s thread', [CheckCount, NeuralDefaultThreadCount]));
end;

procedure TTestNeuralSynthSounds.TestSameSeedSameSamples;
begin
  CheckSameSeedSameSamples(False);
end;

procedure TTestNeuralSynthSoundsSlow.TestSameSeedSameSamples;
begin
  CheckSameSeedSameSamples(True);
end;

// Seeds 1 and 2 of every sound when IsFull, else of the exact sounds and csFewSounds.
procedure CheckDifferentSeedsDiffer(IsFull: boolean);
var
  SoundPos, RandomCount, OtherCount: integer;
  Item: TJSONObject;
  Name: string;
  Wanted: TRenderRequests;
  Differ: boolean;

  function IsChecked(Item: TJSONObject): boolean;
  begin
    Result := IsFull or (Item.Strings['compare'] = 'exact') or IsFewSound(Item.Strings['name']);
  end;

begin
  Wanted := nil;
  for SoundPos := 0 to FixtureSounds.Count - 1 do
    if IsChecked(FixtureSounds.Objects[SoundPos]) then
    begin
      Insert(Request(FixtureSounds.Objects[SoundPos].Strings['name'], 0, 0.5, 1), Wanted, Length(Wanted));
      Insert(Request(FixtureSounds.Objects[SoundPos].Strings['name'], 0, 0.5, 2), Wanted, Length(Wanted));
    end;
  KeepAll(Wanted);
  RandomCount := 0;
  OtherCount := 0;
  for SoundPos := 0 to FixtureSounds.Count - 1 do
  begin
    Item := FixtureSounds.Objects[SoundPos];
    if not IsChecked(Item) then Continue;
    Name := Item.Strings['name'];
    Differ := not BitEqual(Kept(Name, 0, 0.5, 1).Sound, Kept(Name, 0, 0.5, 2).Sound);
    if Item.Booleans['uses_random'] then
    begin
      Inc(RandomCount);
      TAssert.AssertTrue(Name + ' draws random numbers in the original, yet seeds 1 and 2 give the same samples', Differ);
    end
    else
    begin
      Inc(OtherCount);
      TAssert.AssertFalse(Name + ' draws nothing in the original, yet seeds 1 and 2 differ', Differ);
    end;
  end;
  WriteLn(Format('synth sounds seeds: %d random sounds differ between seeds 1 and 2; %d others are equal',
    [RandomCount, OtherCount]));
  if IsFull then TAssert.AssertEquals('random sounds', 29, RandomCount)
  else TAssert.AssertEquals('random sounds', Length(csFewSounds), RandomCount);
  TAssert.AssertEquals('sounds that draw nothing', 12, OtherCount);
end;

procedure TTestNeuralSynthSounds.TestDifferentSeedsDiffer;
begin
  CheckDifferentSeedsDiffer(False);
end;

procedure TTestNeuralSynthSoundsSlow.TestDifferentSeedsDiffer;
begin
  CheckDifferentSeedsDiffer(True);
end;

procedure CheckFiniteUnderCeiling;
begin
  if RenderCount = 0 then Kept('pop', 0, 0.5, 1);
  WriteLn(Format('synth sounds: %d renders in this run, each mono, finite, not silent and at most 10^(-9/20) ' +
    '(plus %.0e)', [RenderCount, csCeilingSlack]));
  TAssert.AssertEquals('renders failed, not mono, not finite, silent or over the ceiling:', '', RenderProblems);
end;

procedure TTestNeuralSynthSounds.TestFiniteUnderCeiling;
begin
  CheckFiniteUnderCeiling;
end;

procedure TTestNeuralSynthSoundsSlow.TestFiniteUnderCeiling;
begin
  CheckFiniteUnderCeiling;
end;

procedure TTestNeuralSynthSounds.TestLookupAndRefusals;
const
  // sfx.unknown_sound_message of the original at d809763, before ' (sounds: ...'.
  csUnknown: array[0..6, 0..1] of string = (
    ('whosh', 'unknown sound ''whosh''; did you mean ''whoosh'' or ''swoosh''?'),
    ('bel', 'unknown sound ''bel''; did you mean ''bell''?'),
    ('step', 'unknown sound ''step''; did you mean ''footstep'' or ''step_wood''?'),
    ('xyz', 'unknown sound ''xyz'''),
    ('Pop', 'unknown sound ''Pop''; did you mean ''pop''?'),
    ('sting', 'unknown sound ''sting''; did you mean ''typing'' or ''sting_sad''?'),
    ('drum', 'unknown sound ''drum'''));
var
  Fft: TSynthFFT;
  CasePos: integer;
  Message, Listed: string;

  function RefusalOf(const Name: string; Duration, Pitch, Intensity: Double; Seed: Int64): string;
  begin
    Result := '';
    try
      SynthRenderSound(Fft, Name, Duration, Pitch, Intensity, Seed);
    except
      on Refused: ESynthSoundRefused do Result := Refused.Message;
    end;
  end;

begin
  Fft := Default(TSynthFFT);
  Listed := ' (sounds: ' + string.Join(', ', SynthSoundNames) + ')';
  for CasePos := 0 to High(csUnknown) do
  begin
    AssertEquals('index of ' + csUnknown[CasePos, 0], -1, SynthSoundIndex(csUnknown[CasePos, 0]));
    AssertEquals('unknown ' + csUnknown[CasePos, 0], csUnknown[CasePos, 1] + Listed,
      SynthUnknownSoundMessage(csUnknown[CasePos, 0]));
    AssertEquals('render of ' + csUnknown[CasePos, 0], csUnknown[CasePos, 1] + Listed,
      RefusalOf(csUnknown[CasePos, 0], 1, 0, 0.5, 1));
  end;
  // The duration sentence is the original's (SoundLibrary.problems).
  AssertEquals('''whoosh'' lasts 0.2 to 3 s, got 5', RefusalOf('whoosh', 5.0, 0, 0.5, 1));
  AssertEquals('''pop'' lasts 0.05 to 0.4 s, got 0.01', RefusalOf('pop', 0.01, 0, 0.5, 1));
  AssertEquals('''pop'' lasts 0.05 to 0.4 s, got nan', RefusalOf('pop', NaN, 0, 0.5, 1));
  AssertEquals('pitch of ''pop'' is -24 to 24 semitones, got 24.5', RefusalOf('pop', 0.12, 24.5, 0.5, 1));
  AssertEquals('pitch of ''pop'' is -24 to 24 semitones, got -30', RefusalOf('pop', 0.12, -30, 0.5, 1));
  AssertEquals('intensity of ''pop'' is 0 to 1, got 1.5', RefusalOf('pop', 0.12, 0, 1.5, 1));
  AssertEquals('intensity of ''pop'' is 0 to 1, got nan', RefusalOf('pop', 0.12, 0, NaN, 1));
  AssertEquals('seed of ''pop'' is a whole number from 0 to 2147483647, got -1', RefusalOf('pop', 0.12, 0, 0.5, -1));
  AssertEquals('seed of ''pop'' is a whole number from 0 to 2147483647, got 2147483648',
    RefusalOf('pop', 0.12, 0, 0.5, 2147483648));
  // The ends of every range are allowed.
  AssertEquals('', RefusalOf('pop', 0.05, -24, 0, 0));
  AssertEquals('', RefusalOf('pop', 0.4, 24, 1, csSynthSoundSeedHigh));
  Message := '';
  try
    SynthSoundNamed('nope');
  except
    on Refused: ESynthSoundRefused do Message := Refused.Message;
  end;
  AssertEquals('SynthSoundNamed refuses', SynthUnknownSoundMessage('nope'), Message);
  WriteLn('synth sounds refusals: 7 unknown names as the original words them, duration, pitch, intensity and seed ' +
    'out of range, the ends of each range accepted');
  SynthFFTRelease(Fft);
end;

initialization
  RegisterTest(TTestNeuralSynthSounds);
  if SynthSlowTests then RegisterTest(TTestNeuralSynthSoundsSlow);

finalization
  FreeAndNil(SoundsFixture);
end.
