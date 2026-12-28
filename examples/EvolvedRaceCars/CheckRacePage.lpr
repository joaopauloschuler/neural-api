program CheckRacePage;
(*
CheckRacePage: a check of the page for people who change this example. It learns for only 30 tries per driver, takes
seconds, and ends with exit code 1 when something is wrong. Run it in the folder of the example.

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} Classes, SysUtils, fpjson, jsonparser, gaterace, evolvedriver, racerecording, racepage;

const
  SEED = 1;
  KIDS = 10;
  GENERATIONS = 3;
  SIGMA = 0.15;
  MARKS = 3;                // 0, 10 and 30 tries
  JSON_START = 'raceView.show(document.body, ';

procedure Check(IsRight: boolean; const What: string);
begin
  if IsRight then WriteLn('OK    ', What)
  else begin WriteLn('WRONG ', What); ExitCode := 1; end;
end;

// The points of the driver that TDriverEvolution evolves without any recording.
function PointsWithoutRecording(Reward: TReward): integer;
var Track: TRaceTrack; Driver: TNetDriver; Evolution: TDriverEvolution; Genome: TGenome; Run: TRaceRun;
begin
  Track := TRaceTrack.Create();
  RandSeed := SEED;
  Driver := TNetDriver.Create();
  Driver.Save(Genome);
  RandSeed := SEED + 1000;
  Evolution := TDriverEvolution.Create(Track, Driver, Reward, KIDS, SIGMA);
  Driver.Load(Evolution.Evolve(Genome, GENERATIONS));
  Run.Init(Track, ReArmOf(Reward));
  while not Run.Ended do Driver.Drive(Run);
  Result := Round(Evolution.RewardOf(Run));
  Evolution.Free; Driver.Free; Track.Free;
end;

// TStringList gives both texts the same line endings.
function HoldsFile(Page: TStringList; const FileName: string): boolean;
var OnDisk: TStringList;
begin
  OnDisk := TStringList.Create();
  OnDisk.LoadFromFile(FileName);
  Result := Pos(OnDisk.Text, Page.Text) > 0;
  OnDisk.Free;
end;

var
  Recording: TRaceRecording;
  Page: TStringList;
  Races: TJSONData;
  Stages, Drives: TJSONArray;
  Reward: TReward;
  JsonText: string;
  Mark: integer;
begin
  Recording := TRaceRecording.Create(SEED);
  for Reward := Low(TReward) to High(TReward) do Recording.Learn(Reward, KIDS, GENERATIONS, SIGMA, nil);
  Page := TStringList.Create();
  Page.Text := PageText(Recording);
  JsonText := Copy(Page.Text, Pos(JSON_START, Page.Text) + Length(JSON_START));
  Races := GetJSON(Copy(JsonText, 1, Pos(');' + LineEnding + '</script>', JsonText) - 1));
  Stages := TJSONObject(Races).Arrays['stages'];

  Check(Stages.Count = MARKS, 'the page holds the marks 0, 10 and 30 tries');
  for Mark := 0 to Stages.Count - 1 do
    Check(Stages.Objects[Mark].Arrays['drives'].Count = 3, Format('three drives after %d tries', [Stages.Objects[Mark].Integers['tries']]));
  Drives := Stages.Objects[Stages.Count - 1].Arrays['drives'];
  for Reward := Low(TReward) to High(TReward) do
    Check(Drives.Objects[Ord(Reward)].Integers['points'] = PointsWithoutRecording(Reward),
      Format('the last points of driver %d are what RewardOf says', [Ord(Reward) + 1]));
  Check(HoldsFile(Page, 'raceview.js'), 'the page holds raceview.js as it is on disk');
  Check(HoldsFile(Page, 'raceview.css'), 'the page holds raceview.css as it is on disk');
  Races.Free; Page.Free; Recording.Free;
end.
