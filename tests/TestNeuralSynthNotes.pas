unit TestNeuralSynthNotes;
(*
Tests for neuralsynthnotes (where the Synth studio's listening notes sit) against
tests/fixtures/synth/notes.json, made by tools/synth_notes_fixture.py from the Python
original (notes.py locate and place): notes pinned at moments of three scores, then
placed in versions with a section inserted, removed, shorter, longer or renamed.
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Math, fpcunit, testregistry, fpjson,
  neuralsynthscore, neuralsynthedit, neuralsynthnotes, SynthMeasures;

type
  TTestNeuralSynthNotes = class(TTestCase)
  published
    // notes.locate at each moment of each case's score: seconds, bar, beat, section, bar in section, frac.
    procedure TestLocate;
    // notes.place of every note in every changed version, "moved" words included.
    procedure TestPlace;
    // A moment far past the end (6e9 s, 1e300 s) is the last bar's end, as the original's moment at 30 s.
    procedure TestFarMoment;
  end;

implementation

// The outline (neuralsynthedit) of score text Text; the caller frees it.
function OutlineOf(const Text: string): TJSONObject;
var
  Data: TJSONData;
begin
  Data := SynthParseScoreJSON(Text);
  try
    Result := SynthScoreDataOutlineJSON(SynthReadScoreData(Data), TJSONObject(Data));
  finally
    Data.Free;
  end;
end;

// '' when Actual has Expected's place (numbers within 1e-9, "moved" as text or null), else the difference.
function PlaceDifference(Expected, Actual: TJSONObject; const Where: string): string;
const
  csFields: array[0..6] of string = ('seconds', 'bar', 'beat', 'section', 'bar_in_section', 'frac', 'moved');
var
  FieldPos: integer;
  Wanted, Got: TJSONData;
begin
  Result := '';
  for FieldPos := 0 to High(csFields) do
  begin
    Wanted := Expected.Find(csFields[FieldPos]);
    Got := Actual.Find(csFields[FieldPos]);
    if (Wanted = nil) or (Got = nil) then
    begin
      if (Wanted = nil) <> (Got = nil) then Exit(Where + '.' + csFields[FieldPos] + ' missing');
      continue;
    end;
    if (Wanted.JSONType = jtNumber) and (Got.JSONType = jtNumber) then
    begin
      if Abs(Wanted.AsFloat - Got.AsFloat) > 1e-9 then
        Exit(Format('%s.%s: %s, expected %s', [Where, csFields[FieldPos], Got.AsJSON, Wanted.AsJSON]));
    end
    else if Wanted.AsJSON <> Got.AsJSON then
      Exit(Format('%s.%s: %s, expected %s', [Where, csFields[FieldPos], Got.AsJSON, Wanted.AsJSON]));
  end;
end;

procedure TTestNeuralSynthNotes.TestLocate;
var
  Fixture, Outline, Located: TJSONObject;
  Cases: TJSONArray;
  CasePos, MomentPos, CheckedCount: integer;
begin
  Fixture := TJSONObject(SynthFixtureJson('notes.json'));
  try
    Cases := Fixture.Arrays['cases'];
    CheckedCount := 0;
    for CasePos := 0 to Cases.Count - 1 do
      with Cases.Objects[CasePos] do
      begin
        Outline := OutlineOf(Get('score', ''));
        try
          for MomentPos := 0 to Arrays['moments'].Count - 1 do
          begin
            Located := SynthNoteLocate(Outline, Arrays['moments'].Floats[MomentPos]);
            try
              AssertEquals('', PlaceDifference(Arrays['notes'].Objects[MomentPos], Located,
                Format('%s moment %d', [Get('name', ''), MomentPos])));
              Inc(CheckedCount);
            finally
              Located.Free;
            end;
          end;
        finally
          Outline.Free;
        end;
      end;
    AssertEquals('moments located', 20, CheckedCount);
  finally
    Fixture.Free;
  end;
end;

procedure TTestNeuralSynthNotes.TestPlace;
var
  Fixture, Outline, Placed: TJSONObject;
  Cases, Versions, Notes: TJSONArray;
  CasePos, VersionPos, NotePos, CheckedCount, MovedCount: integer;
begin
  Fixture := TJSONObject(SynthFixtureJson('notes.json'));
  try
    Cases := Fixture.Arrays['cases'];
    CheckedCount := 0;
    MovedCount := 0;
    for CasePos := 0 to Cases.Count - 1 do
    begin
      Versions := Cases.Objects[CasePos].Arrays['versions'];
      Notes := Cases.Objects[CasePos].Arrays['notes'];
      for VersionPos := 0 to Versions.Count - 1 do
        with Versions.Objects[VersionPos] do
        begin
          Outline := OutlineOf(Get('score', ''));
          try
            for NotePos := 0 to Notes.Count - 1 do
            begin
              Placed := SynthNotePlace(Outline, Notes.Objects[NotePos]);
              try
                AssertEquals('', PlaceDifference(Arrays['placed'].Objects[NotePos], Placed,
                  Format('%s, %s, note %d', [Cases.Objects[CasePos].Get('name', ''), Get('name', ''), NotePos])));
                Inc(CheckedCount);
                if Placed.Find('moved').JSONType = jtString then Inc(MovedCount);
              finally
                Placed.Free;
              end;
            end;
          finally
            Outline.Free;
          end;
        end;
    end;
    AssertEquals('notes placed', 90, CheckedCount);
    AssertEquals('notes moved', 60, MovedCount);
  finally
    Fixture.Free;
  end;
end;

procedure TTestNeuralSynthNotes.TestFarMoment;
const
  csFarMoments: array[0..1] of double = (6e9, 1e300);
var
  Fixture, Outline, Located: TJSONObject;
  MomentPos: integer;
begin
  Fixture := TJSONObject(SynthFixtureJson('notes.json'));
  try
    // The song case's last moment is 30 s, past its 24 s.
    AssertEquals(30.0, Fixture.Arrays['cases'].Objects[0].Arrays['moments'].Floats[9]);
    Outline := OutlineOf(Fixture.Arrays['cases'].Objects[0].Get('score', ''));
    try
      for MomentPos := 0 to High(csFarMoments) do
      begin
        Located := SynthNoteLocate(Outline, csFarMoments[MomentPos]);
        try
          AssertEquals('', PlaceDifference(Fixture.Arrays['cases'].Objects[0].Arrays['notes'].Objects[9],
            Located, Format('moment %g', [csFarMoments[MomentPos]])));
        finally
          Located.Free;
        end;
      end;
    finally
      Outline.Free;
    end;
  finally
    Fixture.Free;
  end;
end;

initialization
  RegisterTest(TTestNeuralSynthNotes);
end.
