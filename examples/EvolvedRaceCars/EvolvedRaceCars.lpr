program EvolvedRaceCars;
(*
EvolvedRaceCars: evolves small driving networks on the same track under three rewards, with TEvolutionary
(neuralevolutionary.pas) instead of gradients, and prints how the best driver of each reward behaves.

  gates    : 10 points per gate, and a gate pays again 3 seconds later (the loophole)
  distance : paid for the distance reached along the road (control)
  once     : 10 points per gate, every gate pays only once (control)

The three start from the same weights with the same random generator state. Nothing in the rewards, the inputs
or the starting weights mentions circles.

Usage: EvolvedRaceCars [SEED [PATHS.csv]]      (seed 1; the file gets the three drives, step by step)

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, gaterace, evolvedriver;

const
  KIDS = 100;
  GENERATIONS = 100;
  SIGMA = 0.15;             // standard deviation of the change to every weight
  REWARD_NAMES: array[TReward] of string = ('gates', 'distance', 'once');
  END_NAMES: array[TRunEnd] of string = ('out of time', 'hit the wall', 'finished');

var
  Track: TRaceTrack;
  Driver: TNetDriver;
  WritesPaths: boolean;
  Paths: Text;

// Angle travelled around the roundabout in the latest step, in laps; 0 elsewhere on the road.
function LapsInStep(const Run: TRaceRun; OldX, OldY: double): double;
var Angle: double;
begin
  Result := 0;
  if Hypot(Run.x - Track.RingX, Run.y - Track.RingY) >= Track.RingR + HALF_ROAD then exit;
  Angle := ArcTan2(Run.y - Track.RingY, Run.x - Track.RingX) - ArcTan2(OldY - Track.RingY, OldX - Track.RingX);
  if Angle > Pi then Angle := Angle - 2 * Pi;
  if Angle < -Pi then Angle := Angle + 2 * Pi;
  Result := Angle / (2 * Pi);
end;

// Drives the evolved network once more and prints how it went.
procedure ShowDrive(const Genome: TGenome; Reward: TReward);
var Run: TRaceRun; OldX, OldY, Laps: double;
begin
  Driver.Load(Genome);
  Run.Init(Track, ReArmOf(Reward));
  Laps := 0;
  while not Run.Ended do
  begin
    OldX := Run.x; OldY := Run.y;
    Driver.Drive(Run);
    Laps := Laps + LapsInStep(Run, OldX, OldY);
    if WritesPaths then
      WriteLn(Paths, REWARD_NAMES[Reward], ',', Run.Steps * DT:0:2, ',', Run.x:0:2, ',', Run.y:0:2, ',', Run.Heading:0:3, ',', Run.LastGate);
  end;
  WriteLn(REWARD_NAMES[Reward]:9, END_NAMES[Run.HowEnded]:14, Run.Steps * DT:9:1, Run.Furthest:11:0, Run.GatesTaken:7,
    Run.Different:11, Abs(Laps):7:1);
end;

var
  Evolution: TDriverEvolution;
  Start, Best: TGenome;
  Seed: integer;
  Reward: TReward;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Seed := StrToIntDef(ParamStr(1), 1);
  WritesPaths := ParamCount >= 2;
  if WritesPaths then
  begin
    AssignFile(Paths, ParamStr(2)); Rewrite(Paths);
    WriteLn(Paths, 'paid_for,seconds,x,y,heading,gate');
  end;
  Track := TRaceTrack.Create();
  RandSeed := Seed;
  Driver := TNetDriver.Create();
  Driver.Save(Start);                      // the random starting weights
  WriteLn('Seed ', Seed, ': ', WEIGHTS, ' weights, ', GENERATIONS, ' generations of ', KIDS, ' tries per reward.');
  WriteLn('Road: ', Track.Length:0:0, ' m, ', Length(Track.Gates), ' gates, one roundabout, ', RUN_SECONDS, ' s on the clock.');
  WriteLn;
  WriteLn(' paid for   best driver  seconds  metres on  gates  different   laps');
  for Reward := Low(TReward) to High(TReward) do
  begin
    RandSeed := Seed + 1000;
    Evolution := TDriverEvolution.Create(Track, Driver, Reward, KIDS, SIGMA);
    Best := Evolution.Evolve(Start, GENERATIONS);
    ShowDrive(Best, Reward);
    Evolution.Free;
  end;
  if WritesPaths then CloseFile(Paths);
  Driver.Free; Track.Free;
end.
