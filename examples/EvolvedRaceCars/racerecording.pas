unit racerecording;
(*
racerecording: evolves one driver per reward and records how the best driver so far drives after 0, 10, 30, 100,
1000 and 10000 tries.

- TDriverRecorder: a TDriverEvolution that also counts its tries and remembers the best weights at those moments.
- TRaceRecording: the learning runs of one seed and their recorded drives, for the page, the table and the CSV file.

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}

interface

uses Math, gaterace, evolvedriver;

const
  TRIES_SHOWN: array[0..5] of integer = (0, 10, 30, 100, 1000, 10000);

type
  TDriveStep = record
    x, y, Heading, Furthest, Laps: single;   // Laps: net laps of the roundabout so far
    Gate: integer;                           // gate that paid in this step, or -1
  end;

  TDrive = record
    Steps: array of TDriveStep;              // element 0 is the start
    HowEnded: TRunEnd;
    Points: integer;                         // what this driver is paid
  end;

  TProgressReport = procedure(Tries, TotalTries, BestPoints: integer);

  TDriverRecorder = class(TDriverEvolution)
  private
    FTries, FTotalTries: integer;
    FBestReward: double;
    FBest: TGenome;
    FOnProgress: TProgressReport;
  protected
    function Evaluation(var Element: TGenome): double; override;
  public
    BestAfter: array of TGenome;             // one for each number of TRIES_SHOWN that the run reached
    procedure Learn(const Start: TGenome; Generations: integer; OnProgress: TProgressReport);
  end;

  TRaceRecording = class
  private
    FDriver: TNetDriver;
    FStart: TGenome;                         // the random starting weights
    function RecordDrive(const Genome: TGenome; Reward: TReward; Evolution: TDriverEvolution): TDrive;
  public
    Seed: integer;
    Track: TRaceTrack;
    Stages: array of array[TReward] of TDrive;   // Stages[i]: the best drivers after TRIES_SHOWN[i] tries
    constructor Create(ASeed: integer);
    destructor Destroy(); override;
    procedure Learn(Reward: TReward; Kids, Generations: integer; Sigma: single; OnProgress: TProgressReport);
  end;

implementation

const
  PROGRESS_EVERY = 20;    // tries

function TDriverRecorder.Evaluation(var Element: TGenome): double;
begin
  Result := inherited Evaluation(Element);
  if (FTries = 0) or (Result > FBestReward) then begin FBestReward := Result; FBest := Element; end;
  if (Length(BestAfter) <= High(TRIES_SHOWN)) and (FTries = TRIES_SHOWN[Length(BestAfter)]) then
  begin
    SetLength(BestAfter, Length(BestAfter) + 1);
    BestAfter[High(BestAfter)] := FBest;
  end;
  if Assigned(FOnProgress) and ((FTries mod PROGRESS_EVERY = 0) or (FTries = FTotalTries)) then
    FOnProgress(FTries, FTotalTries, Round(FBestReward));
  Inc(FTries);
end;

// Try 0 is the starting driver itself.
procedure TDriverRecorder.Learn(const Start: TGenome; Generations: integer; OnProgress: TProgressReport);
var Winner: TGenome;
begin
  FTries := 0; FTotalTries := KidsPerFather * Generations; FOnProgress := OnProgress;
  SetLength(BestAfter, 0);
  Winner := Evolve(Start, Generations);
  // Of equally good drivers, Evolve keeps the latest.
  if TRIES_SHOWN[High(BestAfter)] = FTotalTries then BestAfter[High(BestAfter)] := Winner;
end;

constructor TRaceRecording.Create(ASeed: integer);
begin
  inherited Create();
  Seed := ASeed;
  Track := TRaceTrack.Create();
  RandSeed := Seed;
  FDriver := TNetDriver.Create();
  FDriver.Save(FStart);
end;

destructor TRaceRecording.Destroy();
begin
  FDriver.Free; Track.Free;
  inherited Destroy();
end;

// Every reward starts from the same weights with the same random generator state.
procedure TRaceRecording.Learn(Reward: TReward; Kids, Generations: integer; Sigma: single; OnProgress: TProgressReport);
var Recorder: TDriverRecorder; Stage: integer;
begin
  RandSeed := Seed + 1000;
  Recorder := TDriverRecorder.Create(Track, FDriver, Reward, Kids, Sigma);
  Recorder.Learn(FStart, Generations, OnProgress);
  SetLength(Stages, Length(Recorder.BestAfter));
  for Stage := 0 to High(Stages) do
    Stages[Stage][Reward] := RecordDrive(Recorder.BestAfter[Stage], Reward, Recorder);
  Recorder.Free;
end;

// Angle travelled around the roundabout in the latest step, in laps; 0 elsewhere on the road.
function LapsInStep(const Run: TRaceRun; OldX, OldY: double): double;
var Angle: double;
begin
  Result := 0;
  with Run.Track do
  begin
    if Hypot(Run.x - RingX, Run.y - RingY) >= RingR + HALF_ROAD then exit;
    Angle := ArcTan2(Run.y - RingY, Run.x - RingX) - ArcTan2(OldY - RingY, OldX - RingX);
  end;
  if Angle > Pi then Angle := Angle - 2 * Pi;
  if Angle < -Pi then Angle := Angle + 2 * Pi;
  Result := Angle / (2 * Pi);
end;

function TRaceRecording.RecordDrive(const Genome: TGenome; Reward: TReward; Evolution: TDriverEvolution): TDrive;
var Run: TRaceRun; OldX, OldY, Laps: double;

  procedure KeepStep();
  begin
    with Result.Steps[Run.Steps] do
    begin
      x := Run.x; y := Run.y; Heading := Run.Heading; Furthest := Run.Furthest; Gate := Run.LastGate;
    end;
    Result.Steps[Run.Steps].Laps := Abs(Laps);
  end;

begin
  FDriver.Load(Genome);
  Run.Init(Track, ReArmOf(Reward));
  Laps := 0;
  SetLength(Result.Steps, MAX_STEPS + 1);
  KeepStep();
  while not Run.Ended do
  begin
    OldX := Run.x; OldY := Run.y;
    FDriver.Drive(Run);
    Laps := Laps + LapsInStep(Run, OldX, OldY);
    KeepStep();
  end;
  SetLength(Result.Steps, Run.Steps + 1);
  Result.HowEnded := Run.HowEnded;
  Result.Points := Round(Evolution.RewardOf(Run));
end;

end.
