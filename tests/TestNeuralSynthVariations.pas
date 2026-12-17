unit TestNeuralSynthVariations;
(*
Tests for neuralsynthvariations (the Synth studio's variation operators) against
tests/fixtures/synth/variations.json, made by tools/synth_variations_fixture.py from the
Python original (studio_app/variations.py): for the original test's small score and the
17 templates, every kind's candidates (name, label, ops within a relative 1e-9, the
resulting score as the SHA-1 of its JSON), make_variations for every first kind and
shuffles 0, 1 and 7 (and one of 6), and the refusals.
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpcunit, testregistry, fpjson, sha1,
  neuralsynthscore, neuralsynthvariations, SynthMeasures, TestNeuralSynthEdit;

type
  TTestNeuralSynthVariations = class(TTestCase)
  private
    FFixture: TJSONObject;
    function ScoreText(const Name: string): string;
  protected
    procedure SetUp; override;
    procedure TearDown; override;
  published
    // Every kind's candidates of 18 scores: names, labels, ops and results equal the original's.
    procedure TestCandidatePools;
    // make_variations: the chosen kinds, names and labels for every first kind and three shuffles.
    procedure TestMakeVariations;
    // A shuffle out of range and a score with problems are refused with the original's sentences.
    procedure TestRefusals;
  end;

implementation

function Bytes(Data: TJSONData): string;
begin
  Result := SynthJSONBytes(Data.AsString);
end;

function TTestNeuralSynthVariations.ScoreText(const Name: string): string;
begin
  if Name = 'vari' then Result := Bytes(FFixture.Find('vari'))
  else Result := SynthLoadScoreText(SynthScorePath('beds/' + Name + '.json'));
end;

procedure TTestNeuralSynthVariations.SetUp;
begin
  FFixture := TJSONObject(SynthParseScoreJSON(SynthLoadScoreText(SynthFixturePath('variations.json')), 'variations.json'));
end;

procedure TTestNeuralSynthVariations.TearDown;
begin
  FreeAndNil(FFixture);
end;

procedure TTestNeuralSynthVariations.TestCandidatePools;
var
  Scores: TJSONArray;
  Pools: TJSONObject;
  Expected: TJSONArray;
  Item: TJSONObject;
  ScorePos, KindPos, ItemPos, Compared: integer;
  Name, Kind, What, Text: string;
  Ours: TSynthVariations;
  Actual: TJSONData;
begin
  Scores := FFixture.Arrays['scores'];
  AssertEquals('scores', 18, Scores.Count);
  Compared := 0;
  for ScorePos := 0 to Scores.Count - 1 do
  begin
    Name := Bytes(Scores.Items[ScorePos]);
    Text := ScoreText(Name);
    Pools := FFixture.Objects['pools'].Objects[Name];
    for KindPos := 0 to High(csSynthVariationKinds) do
    begin
      Kind := csSynthVariationKinds[KindPos];
      Expected := Pools.Arrays[Kind];
      Ours := SynthVariationCandidates(Text, Kind, 0);
      AssertEquals(Name + ' ' + Kind + ' candidates', Expected.Count, Length(Ours));
      for ItemPos := 0 to Expected.Count - 1 do
      begin
        Item := Expected.Objects[ItemPos];
        What := Name + ' ' + Kind + '[' + IntToStr(ItemPos) + ']';
        AssertEquals(What + ' kind', Kind, Ours[ItemPos].Kind);
        AssertEquals(What + ' name', Bytes(Item.Find('name')), Ours[ItemPos].Name);
        AssertEquals(What + ' label', Bytes(Item.Find('label')), Ours[ItemPos].LabelText);
        Actual := SynthParseScoreJSON(Ours[ItemPos].OpsJSON, 'ops');
        try
          AssertEquals(What + ' ops', '', SynthJSONDifference(Item.Find('ops'), Actual, 'ops'));
        finally
          Actual.Free;
        end;
        if Item.Find('result') <> nil then
        begin
          Actual := SynthParseScoreJSON(Ours[ItemPos].Text, 'result');
          try
            AssertEquals(What + ' result', '', SynthJSONDifference(Item.Find('result'), Actual, 'result'));
          finally
            Actual.Free;
          end;
        end;
        AssertEquals(What + ' result SHA-1', Item.Get('result_sha1', ''), LowerCase(SHA1Print(SHA1String(Ours[ItemPos].Text))));
        Inc(Compared);
      end;
    end;
  end;
  AssertTrue('candidates compared', Compared > 300);
end;

procedure TTestNeuralSynthVariations.TestMakeVariations;
var
  Scores, Makes, Chosen, Row: TJSONArray;
  Call: TJSONObject;
  ScorePos, CallPos, ItemPos: integer;
  Name, First, What, Text: string;
  Ours: TSynthVariations;
begin
  Scores := FFixture.Arrays['scores'];
  for ScorePos := 0 to Scores.Count - 1 do
  begin
    Name := Bytes(Scores.Items[ScorePos]);
    Text := ScoreText(Name);
    Makes := FFixture.Objects['makes'].Arrays[Name];
    for CallPos := 0 to Makes.Count - 1 do
    begin
      Call := Makes.Objects[CallPos];
      First := '';
      if Call.Find('first').JSONType = jtString then First := Bytes(Call.Find('first'));
      What := Name + ' first ' + First + ' shuffle ' + IntToStr(Call.Integers['shuffle']);
      Ours := SynthMakeVariations(Text, Call.Integers['shuffle'], First, Call.Integers['count']);
      Chosen := Call.Arrays['chosen'];
      AssertEquals(What + ' count', Chosen.Count, Length(Ours));
      for ItemPos := 0 to Chosen.Count - 1 do
      begin
        Row := Chosen.Arrays[ItemPos];
        AssertEquals(What + ' kind', Bytes(Row.Items[0]), Ours[ItemPos].Kind);
        AssertEquals(What + ' name', Bytes(Row.Items[1]), Ours[ItemPos].Name);
        AssertEquals(What + ' label', Bytes(Row.Items[2]), Ours[ItemPos].LabelText);
      end;
    end;
  end;
end;

procedure TTestNeuralSynthVariations.TestRefusals;
var
  Refusals: TJSONArray;
  Refusal: TJSONObject;
  RefusalPos: integer;
  Text, Message: string;
begin
  Refusals := FFixture.Arrays['refusals'];
  for RefusalPos := 0 to Refusals.Count - 1 do
  begin
    Refusal := Refusals.Objects[RefusalPos];
    Text := ScoreText('vari');
    if Refusal.Find('replace').JSONType = jtArray then
      Text := StringReplace(Text, Bytes(Refusal.Arrays['replace'].Items[0]), Bytes(Refusal.Arrays['replace'].Items[1]), [rfReplaceAll]);
    Message := '';
    try
      SynthMakeVariations(Text, Refusal.Integers['shuffle']);
    except
      on E: ESynthVariationRefused do Message := E.Message;
    end;
    AssertEquals('refusal ' + IntToStr(RefusalPos), Bytes(Refusal.Find('error')), Message);
  end;
end;

initialization
  RegisterTest(TTestNeuralSynthVariations);
end.
