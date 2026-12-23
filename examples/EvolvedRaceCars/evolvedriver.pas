unit evolvedriver;
(*
evolvedriver: small TNNet networks learn to drive on a gaterace track by copying and mutation alone, with
neural-api's own TEvolutionary (neuralevolutionary.pas).

- TNetDriver: a TNNet that turns 7 distances and the speed into steering and throttle.
- TDriverEvolution: KidsPerFather tries per generation. The first is a copy of the parent with Gaussian noise on
  every weight; each later one is a noisy copy of the generation's best try so far (that is how TEvolutionary
  works). The generation's best replaces the parent unless it does worse.

The reward is the only thing that differs between the arms:
  rwPerGate  : 10 points for every gate taken; a gate pays again after REARM seconds
  rwDistance : the furthest point reached along the road, in metres
  rwGateOnce : 10 points for every gate, each gate pays once

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}

interface

uses Math, neuralnetwork, neuralvolume, neuralevolutionary, gaterace;

const
  INPUTS = RACE_RAYS + 1;
  HIDDEN = 12;
  OUTPUTS = 2;
  WEIGHTS = (INPUTS + 1) * HIDDEN + (HIDDEN + 1) * OUTPUTS;
  REARM = 3.0;                // seconds until a gate pays again
  RUN_SECONDS = 60;
  MAX_STEPS = Round(RUN_SECONDS / DT);
  POINTS = 10;

type
  TReward = (rwPerGate, rwDistance, rwGateOnce);
  TGenome = record W: array[0..WEIGHTS - 1] of single; end;

  TNetDriver = class
  private
    FNet: TNNet;
    FIn: TNNetVolume;
  public
    constructor Create();
    destructor Destroy(); override;
    procedure Load(const G: TGenome);
    procedure Save(out G: TGenome);
    procedure Drive(var Run: TRaceRun);   // one step
  end;

  TGenerationEvent = procedure(Generation: integer; const Parent: TGenome; ParentReward: double) of object;
  TKidEvent = procedure(Generation, Kid: integer; const G: TGenome) of object;

  TDriverEvolution = class(specialize TEvolutionary<TGenome>)
  private
    FTrack: TRaceTrack;
    FDriver: TNetDriver;
    FReward: TReward;
    FSigma: single;
    FCount: integer;
    FParent, FBest: TGenome;
    FParentReward, FBestReward: double;
  protected
    procedure Mutate(var Element: TGenome); override;
    function Evaluation(var Element: TGenome): double; override;
  public
    OnGeneration: TGenerationEvent;       // after each generation; generation 0 is the untrained parent
    OnKid: TKidEvent;                     // for every child, before its generation ends
    constructor Create(ATrack: TRaceTrack; ADriver: TNetDriver; AReward: TReward; Kids: integer; Sigma: single);
    function RewardOf(const Run: TRaceRun): double;
  end;

function ReArmOf(Reward: TReward): single;

implementation

function ReArmOf(Reward: TReward): single;
begin
  if Reward = rwGateOnce then Result := -1 else Result := REARM;
end;

constructor TNetDriver.Create();
begin
  inherited Create();
  FNet := TNNet.Create();
  FNet.AddLayer(TNNetInput.Create(1, 1, INPUTS));
  FNet.AddLayer(TNNetFullConnect.Create(HIDDEN));   // hyperbolic tangent
  FNet.AddLayer(TNNetFullConnect.Create(OUTPUTS));
  FIn := TNNetVolume.Create(1, 1, INPUTS);
end;

destructor TNetDriver.Destroy();
begin
  FIn.Free; FNet.Free;
  inherited Destroy();
end;

procedure TNetDriver.Load(const G: TGenome);
var l, n, i, k: integer;
begin
  k := 0;
  for l := 1 to 2 do
  begin
    for n := 0 to FNet.Layers[l].Neurons.Count - 1 do with FNet.Layers[l].Neurons[n] do
    begin
      for i := 0 to Weights.Size - 1 do begin Weights.FData[i] := G.W[k]; Inc(k); end;
      BiasWeight := G.W[k]; Inc(k);
    end;
    FNet.Layers[l].FlushWeightCache();
  end;
end;

procedure TNetDriver.Save(out G: TGenome);
var l, n, i, k: integer;
begin
  k := 0;
  for l := 1 to 2 do for n := 0 to FNet.Layers[l].Neurons.Count - 1 do with FNet.Layers[l].Neurons[n] do
  begin
    for i := 0 to Weights.Size - 1 do begin G.W[k] := Weights.FData[i]; Inc(k); end;
    G.W[k] := BiasWeight; Inc(k);
  end;
end;

procedure TNetDriver.Drive(var Run: TRaceRun);
var i: integer; o: TNNetVolume;
begin
  for i := 0 to RACE_RAYS - 1 do FIn.FData[i] := Run.Ray(i) / RAY_MAX;
  FIn.FData[RACE_RAYS] := Run.Speed / SPEED_MAX;
  FNet.Compute(FIn);
  o := FNet.GetLastLayer().Output;
  Run.Step(o.FData[0], o.FData[1], MAX_STEPS);
end;

constructor TDriverEvolution.Create(ATrack: TRaceTrack; ADriver: TNetDriver; AReward: TReward; Kids: integer; Sigma: single);
begin
  inherited Create(False, Kids);
  FTrack := ATrack; FDriver := ADriver; FReward := AReward; FSigma := Sigma; FCount := 0;
end;

procedure TDriverEvolution.Mutate(var Element: TGenome);
var i: integer;
begin
  for i := 0 to WEIGHTS - 1 do Element.W[i] := Element.W[i] + RandG(0, FSigma);
end;

function TDriverEvolution.RewardOf(const Run: TRaceRun): double;
begin
  if FReward = rwDistance then Result := Run.Furthest else Result := POINTS * Run.GatesTaken;
end;

function TDriverEvolution.Evaluation(var Element: TGenome): double;
var Run: TRaceRun; Kid, Generation: integer;
begin
  FDriver.Load(Element);
  Run.Init(FTrack, ReArmOf(FReward));
  while not Run.Ended do FDriver.Drive(Run);
  Result := RewardOf(Run);
  // Book-keeping only: it mirrors what Evolve does with the results.
  if FCount = 0 then
  begin
    FParent := Element; FParentReward := Result;
    if Assigned(OnGeneration) then OnGeneration(0, FParent, FParentReward);
  end
  else
  begin
    Kid := (FCount - 1) mod KidsPerFather; Generation := (FCount - 1) div KidsPerFather + 1;
    if Assigned(OnKid) then OnKid(Generation, Kid, Element);
    if (Kid = 0) or (Result > FBestReward) then begin FBest := Element; FBestReward := Result; end;
    if Kid = KidsPerFather - 1 then
    begin
      if FBestReward >= FParentReward then begin FParent := FBest; FParentReward := FBestReward; end;
      if Assigned(OnGeneration) then OnGeneration(Generation, FParent, FParentReward);
    end;
  end;
  Inc(FCount);
end;

end.
