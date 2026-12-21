unit TestNeuralSynthStems;
(*
Tests for neuralsynthstems.pas and the kept-stem hooks of neuralsynthrender.pas (the
studio's fast re-render, task S12): the mix of kept stems equals the full render bit for
bit on a two-bar loop (bar 1 of every template under NEURAL_SLOW_TESTS=1,
TTestNeuralSynthStemsSlow); after an edit only the tracks whose key changed render
again and the result equals a full render of the edited score (a volume-only edit within
a stated tolerance); a mute mixes kept stems at the whole piece's gain and length.
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Math, fpcunit, testregistry, fpjson,
  neuralsynthdsp, neuralsynthscore, neuralsynthrender, neuralsynthstems, neuralsynthcatalogue, SynthMeasures;

type
  TTestNeuralSynthStems = class(TTestCase)
  published
    // csRemixScore (a duck, an echo, the master low-pass); TestEditRendersOnlyItsTrack mixes a reverb's kept stem.
    procedure TestRemixOfKeptStemsEqualsRender;
    procedure TestEditRendersOnlyItsTrack;
    procedure TestMuteMixesKeptStems;
  end;

  // Every template, registered only when SynthSlowTests.
  TTestNeuralSynthStemsSlow = class(TTestCase)
  published
    procedure TestRemixOfKeptStemsEqualsRenderOnTemplates;
  end;

implementation

const
  // Three tracks; the bass ducks under the kick (its key follows the kick's hits).
  csScore = '{"key": "A minor", "tempo": 120, "progression": "i VI",' +
    ' "sections": [{"name": "a", "bars": 1}, {"name": "b", "bars": 1}],' +
    ' "tracks": {"kick": {"instrument": "kick", "steps": "x... x... x... x..."},' +
    ' "bass": {"instrument": "synth_bass", "steps": ".1.1 .1.1", "volume": -3,' +
    ' "duck": {"to": "kick", "depth": 0.5}},' +
    ' "pluck": {"instrument": "pluck", "steps": "1 3 5 3", "reverb": {"size": 0.6, "mix": 0.3}}}}';
  // Two bars looped: a bass ducking under the kick, an echoed pluck, the master's low-pass.
  csRemixScore = '{"key": "A minor", "tempo": 120, "progression": "i VI", "bars": 2, "master": {"lowpass": 6000},' +
    ' "tracks": {"kick": {"instrument": "kick", "steps": "x... x... x... x..."},' +
    ' "bass": {"instrument": "synth_bass", "steps": ".1.1 .1.1", "duck": {"to": "kick", "depth": 0.5}},' +
    ' "pluck": {"instrument": "pluck", "steps": "1 3 5 3", "echo": {"delay": 0.75, "feedback": 0.35, "repeats": 2}}}}';
  // A stem scaled to a new volume against one rendered at it: the finished samples (rounded
  // to Single) may differ by a Single step where the product rounds the other way.
  csScaledTolerance = 1e-6;

type
  // A mix source over one score's stems (TSynthScoreStems, as the server's): all of them, or
  // all but the track Left, or that track alone.
  TStemFilter = class
  public
    Stems: TSynthScoreStems;
    Score: TSynthScore;
    Left: string;
    function StemUnlessLeft(TrackPos: integer; out Stem: TSynthTrackStem): boolean;
    function OnlyLeft(TrackPos: integer; out Stem: TSynthTrackStem): boolean;
  end;

function TStemFilter.StemUnlessLeft(TrackPos: integer; out Stem: TSynthTrackStem): boolean;
begin
  Result := (Score.Tracks[TrackPos].Name <> Left) and Stems.KeptStem(TrackPos, Stem);
end;

function TStemFilter.OnlyLeft(TrackPos: integer; out Stem: TSynthTrackStem): boolean;
begin
  Result := (Score.Tracks[TrackPos].Name = Left) and Stems.KeptStem(TrackPos, Stem);
end;

function FileText(const FileName: string): string;
var
  Lines: TStringList;
begin
  Lines := TStringList.Create;
  try
    Lines.LoadFromFile(FileName);
    Result := Lines.Text;
  finally
    Lines.Free;
  end;
end;

function JoinedText(const Names: TStringArray; const Separator: string): string;
var
  NamePos: integer;
begin
  Result := '';
  for NamePos := 0 to High(Names) do
  begin
    if NamePos > 0 then Result := Result + Separator;
    Result := Result + Names[NamePos];
  end;
end;

function SameChannels(const A, B: TSynthChannels): boolean;
var
  ChannelPos, SamplePos: integer;
begin
  Result := Length(A) = Length(B);
  for ChannelPos := 0 to High(A) do
  begin
    if not Result then Exit;
    Result := Length(A[ChannelPos]) = Length(B[ChannelPos]);
    if Result then
      for SamplePos := 0 to High(A[ChannelPos]) do
        if A[ChannelPos][SamplePos] <> B[ChannelPos][SamplePos] then Exit(False);
  end;
end;

// The largest difference of A and B relative to B's peak (1 for different lengths).
function RelativeError(const A, B: TSynthChannels): Double;
var
  ChannelPos, SamplePos: integer;
  Peak: Double;
begin
  Result := 0;
  Peak := 0;
  for ChannelPos := 0 to 1 do
  begin
    if Length(A[ChannelPos]) <> Length(B[ChannelPos]) then Exit(1);
    Peak := Max(Peak, SynthPeak(B[ChannelPos]));
    for SamplePos := 0 to High(A[ChannelPos]) do
      Result := Max(Result, Abs(A[ChannelPos][SamplePos] - B[ChannelPos][SamplePos]));
  end;
  if Peak > 0 then Result := Result / Peak;
end;

function KeysOf(const Text: string; out Score: TSynthScore): TSynthTrackKeys;
var
  Data: TJSONData;
begin
  Data := SynthParseScoreJSON(Text);
  try
    Score := SynthReadScoreData(Data);
    Result := SynthTrackKeys(Data, Score, 'test');
  finally
    Data.Free;
  end;
end;

{ Bars (all when empty) of the score Text (named Name) rendered with its stems kept, then again from them only, then
  mixed from them by SynthMixTrackStems: both equal the render bit for bit, at its gain, with its warnings. }
procedure CheckRemixEqualsRender(const Name, Text, Bars: string);
var
  Score: TSynthScore;
  Options: TSynthRenderOptions;
  Cache: TSynthStemCache;
  Keys: TSynthTrackKeys;
  Stems: TSynthScoreStems;
  Filter: TStemFilter;
  Full, Remix, Mix: TSynthRender;
  Whole: TSynthMixFacts;
begin
  Cache := TSynthStemCache.Create(csSynthStemCacheBytes);
  Stems := nil;
  Filter := TStemFilter.Create;
  try
    Keys := KeysOf(Text, Score);
    Stems := TSynthScoreStems.Create(Cache, Score, Keys);
    Filter.Stems := Stems;
    Filter.Score := Score;
    Options := SynthDefaultRenderOptions;
    Options.ThreadCount := 8;
    if Bars <> '' then
    begin
      Options.HasBars := True;
      Options.Bars := SynthParseBarRange(Bars, Score);
    end;
    Options.OnStemRendered := @Stems.StemRendered;
    Full := SynthRenderScore(Score, Options);
    TAssert.AssertEquals(Name + ': every track rendered', Length(Score.Tracks), Length(Stems.RenderedNames));
    Stems.RenderedNames := nil;
    Options.OnKeptStem := @Stems.KeptStem;
    Remix := SynthRenderScore(Score, Options);
    TAssert.AssertEquals(Name + ': nothing rendered again', 0, Length(Stems.RenderedNames));
    TAssert.AssertTrue(Name + ': the remix equals the render bit for bit', SameChannels(Remix.Channels, Full.Channels));
    TAssert.AssertTrue(Name + ': the same gain', Full.Gain = Remix.Gain);
    TAssert.AssertEquals(Name + ': the same warnings', JoinedText(Full.Warnings, '|'), JoinedText(Remix.Warnings, '|'));
    // SynthMixTrackStems with every track at the render's own gain and length: the same too.
    Whole.Gain := Full.Gain;
    Whole.SampleCount := Length(Full.Channels[0]);
    Filter.Left := '';
    Mix := SynthMixTrackStems(Score, Options, @Filter.StemUnlessLeft, Whole);
    TAssert.AssertTrue(Name + ': the mix of all stems equals the render bit for bit', SameChannels(Mix.Channels, Full.Channels));
  finally
    Filter.Free;
    Stems.Free;
    Cache.Free;
  end;
end;

procedure TTestNeuralSynthStems.TestRemixOfKeptStemsEqualsRender;
begin
  CheckRemixEqualsRender('remix', csRemixScore, '');
end;

procedure TTestNeuralSynthStemsSlow.TestRemixOfKeptStemsEqualsRenderOnTemplates;
var
  Found: TSearchRec;
  Dir: string;
  Count: integer;
begin
  Dir := IncludeTrailingPathDelimiter(SynthFindTemplateDir);
  Count := 0;
  AssertTrue('the template folder', FindFirst(Dir + '*.json', faAnyFile, Found) = 0);
  try
    repeat
      CheckRemixEqualsRender(Found.Name, FileText(Dir + Found.Name), '1');
      Inc(Count);
    until FindNext(Found) <> 0;
  finally
    FindClose(Found);
  end;
  WriteLn(Format('remix of kept stems equal to the render, bit for bit: %d templates (bar 1)', [Count]));
  AssertEquals('17 templates', 17, Count);
end;

procedure TTestNeuralSynthStems.TestEditRendersOnlyItsTrack;
var
  Score, Edited: TSynthScore;
  Keys, EditedKeys: TSynthTrackKeys;
  Options: TSynthRenderOptions;
  Cache: TSynthStemCache;
  Stems: TSynthScoreStems;
  Fast, Full: TSynthRender;
  Text: string;
  Error: Double;
begin
  Cache := TSynthStemCache.Create(csSynthStemCacheBytes);
  Stems := nil;
  try
    Keys := KeysOf(csScore, Score);
    Stems := TSynthScoreStems.Create(Cache, Score, Keys);
    Options := SynthDefaultRenderOptions;
    Options.OnStemRendered := @Stems.StemRendered;
    Options.OnKeptStem := @Stems.KeptStem;
    SynthRenderScore(Score, Options);
    AssertEquals('the first render renders every track', 'kick,bass,pluck', JoinedText(Stems.RenderedNames, ','));
    AssertTrue('the bass has a level key (one volume)', Keys[1].LevelKey <> '');

    // The pluck's steps: only the pluck renders again, on 3 threads.
    Text := StringReplace(csScore, '"1 3 5 3"', '"1 5 3 5"', []);
    EditedKeys := KeysOf(Text, Edited);
    AssertTrue('kick and bass keep their keys', (EditedKeys[0].Key = Keys[0].Key) and (EditedKeys[1].Key = Keys[1].Key));
    AssertTrue('the pluck''s key changes', EditedKeys[2].Key <> Keys[2].Key);
    FreeAndNil(Stems);
    Stems := TSynthScoreStems.Create(Cache, Edited, EditedKeys);
    Options.OnStemRendered := @Stems.StemRendered;
    Options.OnKeptStem := @Stems.KeptStem;
    Options.ThreadCount := 3;
    Fast := SynthRenderScore(Edited, Options);
    AssertEquals('only the pluck renders', 'pluck', JoinedText(Stems.RenderedNames, ','));
    Full := SynthRenderScore(Edited, SynthDefaultRenderOptions);
    AssertTrue('the fast re-render equals a full render bit for bit', SameChannels(Fast.Channels, Full.Channels));

    // The kick's steps: the bass ducks under the kick, so both render again.
    Text := StringReplace(Text, '"x... x... x... x..."', '"x.x. x... x.x. x..."', []);
    EditedKeys := KeysOf(Text, Edited);
    FreeAndNil(Stems);
    Stems := TSynthScoreStems.Create(Cache, Edited, EditedKeys);
    Options.OnStemRendered := @Stems.StemRendered;
    Options.OnKeptStem := @Stems.KeptStem;
    Fast := SynthRenderScore(Edited, Options);
    AssertEquals('kick and the bass ducking under it render', 'kick,bass', JoinedText(Stems.RenderedNames, ','));
    Full := SynthRenderScore(Edited, SynthDefaultRenderOptions);
    AssertTrue('equal to a full render bit for bit', SameChannels(Fast.Channels, Full.Channels));

    // The bass's volume only: its kept stem is scaled, nothing renders.
    Keys := EditedKeys;
    Text := StringReplace(Text, '"volume": -3', '"volume": -9', []);
    EditedKeys := KeysOf(Text, Edited);
    AssertTrue('a new key, the same level key', (EditedKeys[1].Key <> Keys[1].Key) and
      (EditedKeys[1].LevelKey = Keys[1].LevelKey));
    FreeAndNil(Stems);
    Stems := TSynthScoreStems.Create(Cache, Edited, EditedKeys);
    Options.OnStemRendered := @Stems.StemRendered;
    Options.OnKeptStem := @Stems.KeptStem;
    Fast := SynthRenderScore(Edited, Options);
    AssertEquals('nothing renders for a volume change', 0, Length(Stems.RenderedNames));
    AssertEquals('the bass''s stem is scaled', 'bass', JoinedText(Stems.ScaledNames, ','));
    Full := SynthRenderScore(Edited, SynthDefaultRenderOptions);
    Error := RelativeError(Fast.Channels, Full.Channels);
    WriteLn(Format('volume -3 -> -9 dB by scaling the kept stem: largest difference %.2e of the peak', [Error]));
    AssertTrue('the scaled stem''s mix within the tolerance of a full render', Error <= csScaledTolerance);
  finally
    Stems.Free;
    Cache.Free;
  end;
end;

procedure TTestNeuralSynthStems.TestMuteMixesKeptStems;
var
  Score: TSynthScore;
  Options: TSynthRenderOptions;
  Cache: TSynthStemCache;
  Keys: TSynthTrackKeys;
  Filter: TStemFilter;
  Kick: TSynthTrackStem;
  Full, Without, Only: TSynthRender;
  Whole: TSynthMixFacts;
  Sum: TSynthChannels;
  ChannelPos, SamplePos, FramePos: integer;
  Power, Levels: TSynthSignal;
  Error, Difference: Double;
begin
  Cache := TSynthStemCache.Create(csSynthStemCacheBytes);
  Filter := TStemFilter.Create;
  try
    Keys := KeysOf(csScore, Score);
    Filter.Stems := TSynthScoreStems.Create(Cache, Score, Keys);
    Filter.Score := Score;
    Options := SynthDefaultRenderOptions;
    Options.OnStemRendered := @Filter.Stems.StemRendered;
    Full := SynthRenderScore(Score, Options);
    Options.OnStemRendered := nil;
    Whole.Gain := Full.Gain;
    Whole.SampleCount := Length(Full.Channels[0]);
    Filter.Left := 'kick';
    Without := SynthMixTrackStems(Score, Options, @Filter.StemUnlessLeft, Whole);
    Only := SynthMixTrackStems(Score, Options, @Filter.OnlyLeft, Whole);
    AssertEquals('the whole piece''s length', Whole.SampleCount, Int64(Length(Without.Channels[0])));
    AssertTrue('at the whole piece''s gain', Full.Gain = Without.Gain);
    // The master filter is linear and the gain the same: without the kick plus the kick alone is the piece.
    SetLength(Sum, 2);
    Difference := 0;
    for ChannelPos := 0 to 1 do
    begin
      SetLength(Sum[ChannelPos], Whole.SampleCount);
      for SamplePos := 0 to Whole.SampleCount - 1 do
      begin
        Sum[ChannelPos][SamplePos] := Without.Channels[ChannelPos][SamplePos] + Only.Channels[ChannelPos][SamplePos];
        Difference := Max(Difference, Abs(Without.Channels[ChannelPos][SamplePos] - Full.Channels[ChannelPos][SamplePos]));
      end;
    end;
    Error := RelativeError(Sum, Full.Channels);
    WriteLn(Format('mute: without the kick + the kick alone against the piece: %.2e of the peak; the mute changes it by %.3f',
      [Error, Difference]));
    AssertTrue('muting changes the audio', Difference > 0.01);
    // Each mix is rounded to Single on its own: a few Single steps of the peak.
    AssertTrue('the two listening mixes add up to the piece', Error <= csScaledTolerance);

    // Meters: power per 50 ms from the piece's start, levels floored at -60 dBFS.
    AssertTrue('the kick is kept', Filter.Stems.KeptStem(0, Kick));
    Power := Filter.Stems.Powers[0];
    AssertEquals('frames of the kick', Ceil((Length(Kick.Channels[0]) - Kick.Before) / 2400.0), Length(Power));
    Levels := SynthMeterLevels(Power, Length(Power) + 5, Full.Gain);
    AssertTrue('the kick sounds on beat 1', Levels[0] > -40);
    for FramePos := 0 to High(Levels) do AssertTrue('floor', Levels[FramePos] >= csSynthMeterFloorDb);
    AssertTrue('past the stem: the floor', Levels[High(Levels)] = csSynthMeterFloorDb);
  finally
    Filter.Stems.Free;
    Filter.Free;
    Cache.Free;
  end;
end;

initialization
  RegisterTest(TTestNeuralSynthStems);
  if SynthSlowTests then RegisterTest(TTestNeuralSynthStemsSlow);
end.
