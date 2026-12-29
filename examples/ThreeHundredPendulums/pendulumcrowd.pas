unit pendulumcrowd;
(*
Crowds of double pendulums with two weak motors each, a network that steers them, and its training by an evolution strategy.
ThreeHundredPendulums.lpr trains one and tests it.

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
interface
uses SysUtils, Math, neuralnetwork, neuralvolume, neuralthread;

const
  GRAVITY = 9.81;                                // m/s2; arms of 1 m, weights of 1 kg
  SHOULDER = 3 * GRAVITY / 4;                    // Nm: 1/4 of what holds both arms out straight
  ELBOW = GRAVITY / 3;                           // Nm: 1/3 of what holds the lower arm out straight
  HZ = 60;                                       // the network decides 60 times a second
  TRAIN_SUBSTEPS = 2; TEST_SUBSTEPS = 8;         // Runge-Kutta steps per decision
  STANDING = 2 * Pi / 180;                       // both arms closer than this to the upright, and never further away again

  INPUTS = 6; HIDDEN = 24; OUTPUTS = 2;
  WEIGHTS = (INPUTS + 1) * HIDDEN + (HIDDEN + 1) * HIDDEN + (HIDDEN + 1) * OUTPUTS;
  PAIRS = 40; CLASS_SIZE = 24;                   // changes per generation, pendulums on which each is tried
  LATE = 12;                                     // of these, pendulums that did not get up before
  HANGING = 0.2;                                 // the part of the starts that hang quietly at the end
  SIGMA = 0.05; RATE = 0.03; DECAY = 0.0005;

  CHECKS = 300; CHECK_TIME = 15;                 // pendulums and seconds on which the best of the late networks is chosen

  FANS = 10; FAN = 300;
  SECONDS = 40;                                  // so long the network has every fan of the test

type
  TPendulum = record A, B, VA, VB: double; end;  // angles of the upper and the lower arm from the upright, and their speeds
  TCrowd = array of TPendulum;
  TGenome = array[0..WEIGHTS - 1] of single;
  TStanding = record Trained, Untrained, MotorsOff: integer; end;      // of FANS * FAN pendulums, at the end of the test

  // The network, for Count pendulums at once
  TBrain = class
  private
    FNet: TNNet;
    FIn: TNNetVolume;
    FCount: integer;
  public
    Torque: TNNetVolume;                         // of pendulum i: [2 * i] shoulder, [2 * i + 1] elbow, -1 to 1
    constructor Create(ACount: integer);
    destructor Destroy(); override;
    procedure Load(const G: TGenome);
    procedure Save(out G: TGenome);
    procedure Think(const Crowd: TCrowd);
  end;

  TAfterGeneration = procedure(Generation: integer; Level: double);

  TTraining = class
  private
    FThreads: TNeuralThreadList;
    FBrains: array of TBrain;
    FChange: array[0..PAIRS - 1] of TGenome;
    FScore: array[0..2 * PAIRS - 1] of double;
    FStart, FCheck: TCrowd;
    FSteps, FTime: integer;
    FLate: boolean;
    FMean, FSquare: array[0..WEIGHTS - 1] of double;
    procedure Attempt(Index, ThreadNum: integer);
    procedure NewStarts(Level: double);
    procedure KeepLate();
    function UprightTime(): double;
  public
    Best: TGenome;
    MeanScore: double;                           // of the last generation's tries
    Tries: int64;
    constructor Create(Seed: integer);
    destructor Destroy(); override;
    procedure Generation(Level, LearningRate: double);
    // All of it. AfterGeneration (or nil) is called with the number of the generation.
    procedure Run(Generations: integer; AfterGeneration: TAfterGeneration);
  end;

procedure Swing(var S: TPendulum; ShoulderPart, ElbowPart: double; Substeps: integer); overload;      // 1/60 s, torques -1 to 1
procedure Swing(var Crowd: TCrowd; Brain: TBrain; Substeps: integer); overload;                       // Brain = nil: motors off
function Energy(const S: TPendulum): double;                                                          // joule
function Upright(const S: TPendulum): boolean;
// Level 0: near the top, almost at rest. Level 1: free chaos, and some that hang. In between, wider and wider.
procedure RandomStart(out S: TPendulum; Level: double);
procedure FreeFan(out Crowd: TCrowd; Tilt: double; out Drift: double);
// The same FANS fans for every seed and every arm; none of them was used in training.
function Test(const Untrained, Trained: TGenome): TStanding;
// Copies the weights into the three layers after the input layer.
procedure LoadWeights(Net: TNNet; const G: TGenome);

implementation

procedure Slope(const S: TPendulum; T1, T2: double; out D: TPendulum);
var SA, CA, SB, CB, SD, CD, R1, R2, Q: double;
begin
  SinCos(S.A, SA, CA); SinCos(S.B, SB, CB);
  SD := SA * CB - CA * SB; CD := CA * CB + SA * SB;
  R1 := T1 - T2 - SD * S.VB * S.VB + 2 * GRAVITY * SA;
  R2 := T2 + SD * S.VA * S.VA + GRAVITY * SB;
  Q := 1 / (2 - CD * CD);
  D.A := S.VA; D.B := S.VB; D.VA := (R1 - CD * R2) * Q; D.VB := (2 * R2 - CD * R1) * Q;
end;

function Along(const S, D: TPendulum; T: double): TPendulum; inline;
begin
  Result.A := S.A + T * D.A; Result.B := S.B + T * D.B; Result.VA := S.VA + T * D.VA; Result.VB := S.VB + T * D.VB;
end;

// 1/60 s with constant torques, in Substeps steps of Runge-Kutta (4th order).
procedure Swing(var S: TPendulum; ShoulderPart, ElbowPart: double; Substeps: integer);
var K1, K2, K3, K4: TPendulum; i: integer; H, T1, T2: double;
begin
  H := 1 / (HZ * Substeps); T1 := SHOULDER * ShoulderPart; T2 := ELBOW * ElbowPart;
  for i := 1 to Substeps do
  begin
    Slope(S, T1, T2, K1); Slope(Along(S, K1, H / 2), T1, T2, K2); Slope(Along(S, K2, H / 2), T1, T2, K3); Slope(Along(S, K3, H), T1, T2, K4);
    S.A := S.A + H / 6 * (K1.A + 2 * K2.A + 2 * K3.A + K4.A); S.B := S.B + H / 6 * (K1.B + 2 * K2.B + 2 * K3.B + K4.B);
    S.VA := S.VA + H / 6 * (K1.VA + 2 * K2.VA + 2 * K3.VA + K4.VA); S.VB := S.VB + H / 6 * (K1.VB + 2 * K2.VB + 2 * K3.VB + K4.VB);
  end;
end;

procedure Swing(var Crowd: TCrowd; Brain: TBrain; Substeps: integer);
var i: integer;
begin
  if Brain = nil then for i := 0 to High(Crowd) do Swing(Crowd[i], 0, 0, Substeps)
  else
  begin
    Brain.Think(Crowd);
    for i := 0 to High(Crowd) do Swing(Crowd[i], Brain.Torque.FData[2 * i], Brain.Torque.FData[2 * i + 1], Substeps);
  end;
end;

function Energy(const S: TPendulum): double;
begin
  Result := S.VA * S.VA + 0.5 * S.VB * S.VB + S.VA * S.VB * Cos(S.A - S.B) + GRAVITY * (2 * Cos(S.A) + Cos(S.B));
end;

// 0 for a pendulum that stands still and upright, large for one that hangs or rushes by
function Trouble(const S: TPendulum): double;
begin
  Result := 4 * (2 - Cos(S.A) - Cos(S.B)) + 0.5 * (Sqr(S.VA) + Sqr(S.VB));
end;

// What a try earns every moment: up to 2 for being near the goal, and a little for height, so that hanging somewhere never pays
function Reward(const S: TPendulum): double;
var T: double;
begin
  T := Trouble(S);
  Result := 1 / (1 + T) + 1 / (1 + 20 * T) + 0.05 * (2 * Cos(S.A) + Cos(S.B));
end;

function Upright(const S: TPendulum): boolean;
begin
  Result := (Cos(S.A) > Cos(STANDING)) and (Cos(S.B) > Cos(STANDING));
end;

constructor TBrain.Create(ACount: integer);
begin
  inherited Create();
  FCount := ACount;
  FNet := TNNet.Create();
  FNet.AddLayer(TNNetInput.Create(FCount, 1, INPUTS));
  FNet.AddLayer(TNNetConvolution.Create(HIDDEN, 1, 0, 1));              // hyperbolic tangent
  FNet.AddLayer(TNNetConvolution.Create(HIDDEN, 1, 0, 1));
  FNet.AddLayer(TNNetConvolution.Create(OUTPUTS, 1, 0, 1));
  FIn := TNNetVolume.Create(FCount, 1, INPUTS);
  Torque := FNet.GetLastLayer().Output;
end;

destructor TBrain.Destroy();
begin
  FIn.Free; FNet.Free;
  inherited Destroy();
end;

procedure LoadWeights(Net: TNNet; const G: TGenome);
var l, n, i, k: integer;
begin
  k := 0;
  for l := 1 to 3 do
  begin
    for n := 0 to Net.Layers[l].Neurons.Count - 1 do with Net.Layers[l].Neurons[n] do
    begin
      for i := 0 to Weights.Size - 1 do begin Weights.FData[i] := G[k]; Inc(k); end;
      BiasWeight := G[k]; Inc(k);
    end;
    Net.Layers[l].FlushWeightCache();
  end;
end;

procedure TBrain.Load(const G: TGenome);
begin
  LoadWeights(FNet, G);
end;

procedure TBrain.Save(out G: TGenome);
var l, n, i, k: integer;
begin
  k := 0;
  for l := 1 to 3 do for n := 0 to FNet.Layers[l].Neurons.Count - 1 do with FNet.Layers[l].Neurons[n] do
  begin
    for i := 0 to Weights.Size - 1 do begin G[k] := Weights.FData[i]; Inc(k); end;
    G[k] := BiasWeight; Inc(k);
  end;
end;

procedure TBrain.Think(const Crowd: TCrowd);
var i, k: integer;
begin
  k := 0;
  for i := 0 to FCount - 1 do with Crowd[i] do
  begin
    FIn.FData[k] := Sin(A); FIn.FData[k + 1] := Cos(A); FIn.FData[k + 2] := Sin(B); FIn.FData[k + 3] := Cos(B);
    FIn.FData[k + 4] := VA / 4; FIn.FData[k + 5] := VB / 4;
    Inc(k, INPUTS);
  end;
  FNet.Compute(FIn);
end;

// Free chaos: let go near the top and left alone for 4 to 16 s.
procedure Chaos(out S: TPendulum);
var k: integer;
begin
  S.A := RandG(0, 0.05); S.B := RandG(0, 0.05); S.VA := 0; S.VB := 0;
  for k := 1 to 4 * HZ + Random(12 * HZ) do Swing(S, 0, 0, TRAIN_SUBSTEPS);
end;

constructor TTraining.Create(Seed: integer);
var i: integer;
begin
  inherited Create();
  RandSeed := Seed;
  FThreads := TNeuralThreadList.Create(NeuralDefaultThreadCount());
  SetLength(FBrains, FThreads.Count);
  for i := 0 to High(FBrains) do FBrains[i] := TBrain.Create(CLASS_SIZE);
  FBrains[0].Save(Best);
  RandSeed := Seed;                              // again, so that the number of threads changes nothing
  SetLength(FStart, CLASS_SIZE); SetLength(FCheck, CHECKS);
  for i := 0 to CHECKS - 1 do Chaos(FCheck[i]);
end;

destructor TTraining.Destroy();
var i: integer;
begin
  FThreads.Free;
  for i := 0 to High(FBrains) do FBrains[i].Free;
  inherited Destroy();
end;

procedure RandomStart(out S: TPendulum; Level: double);
var Width: double;
begin
  Width := 0.05 + 3 * Level;
  if Random < HANGING * Level then
  begin
    S.A := Pi + RandG(0, 0.5); S.B := Pi + RandG(0, 0.5); S.VA := RandG(0, 1); S.VB := RandG(0, 1);
  end
  else if Random < Level then Chaos(S)
  else begin S.A := RandG(0, Width); S.B := RandG(0, Width); S.VA := RandG(0, 2 * Width); S.VB := RandG(0, 2 * Width); end;
end;

procedure TTraining.NewStarts(Level: double);
var i, First: integer;
begin
  if FLate then First := LATE else First := 0;
  for i := First to CLASS_SIZE - 1 do RandomStart(FStart[i], Level);
end;

// The first LATE pendulums swing on under the best network. Whoever stands is replaced, so the difficult ones stay.
procedure TTraining.KeepLate();
var i: integer;
begin
  FBrains[0].Load(Best);
  for i := 1 to 4 * HZ do Swing(FStart, FBrains[0], TRAIN_SUBSTEPS);
  for i := 0 to LATE - 1 do if Trouble(FStart[i]) < 0.05 then Chaos(FStart[i]);
  FLate := true;
end;

procedure TTraining.Attempt(Index, ThreadNum: integer);
var k, i, s: integer; G: TGenome; Crowd: TCrowd; Sum, Side: double;
begin
  k := Index;
  while k < 2 * PAIRS do
  begin
    if Odd(k) then Side := -SIGMA else Side := SIGMA;
    for i := 0 to WEIGHTS - 1 do G[i] := Best[i] + Side * FChange[k div 2][i];
    FBrains[Index].Load(G);
    Crowd := Copy(FStart, 0, CLASS_SIZE);
    Sum := 0;
    for s := 1 to FSteps do
    begin
      Swing(Crowd, FBrains[Index], TRAIN_SUBSTEPS);
      for i := 0 to CLASS_SIZE - 1 do Sum := Sum + Reward(Crowd[i]);
    end;
    FScore[k] := Sum / (FSteps * CLASS_SIZE);
    Inc(k, ThreadNum);
  end;
end;

procedure TTraining.Generation(Level, LearningRate: double);
var p, i, j: integer; Rank: array[0..2 * PAIRS - 1] of double; Pull, g: double; Gradient: array[0..WEIGHTS - 1] of double;
begin
  NewStarts(Level);
  FSteps := Round(HZ * (3 + 6 * Level));
  for p := 0 to PAIRS - 1 do for i := 0 to WEIGHTS - 1 do FChange[p][i] := RandG(0, 1);
  FThreads.StartProc(@Attempt);
  Inc(Tries, 2 * PAIRS * CLASS_SIZE);
  MeanScore := Mean(FScore);
  for i := 0 to High(Rank) do begin Rank[i] := 0; for j := 0 to High(Rank) do if FScore[j] < FScore[i] then Rank[i] := Rank[i] + 1; end;
  for i := 0 to WEIGHTS - 1 do Gradient[i] := -DECAY * Best[i];
  for p := 0 to PAIRS - 1 do
  begin
    Pull := (Rank[2 * p] - Rank[2 * p + 1]) / High(Rank) / (2 * PAIRS * SIGMA);
    for i := 0 to WEIGHTS - 1 do Gradient[i] := Gradient[i] + Pull * FChange[p][i];
  end;
  Inc(FTime);
  for i := 0 to WEIGHTS - 1 do                                          // Adam
  begin
    g := Gradient[i];
    FMean[i] := 0.9 * FMean[i] + 0.1 * g; FSquare[i] := 0.999 * FSquare[i] + 0.001 * g * g;
    Best[i] := Best[i] + LearningRate * FMean[i] / (1 - Power(0.9, FTime)) / (Sqrt(FSquare[i] / (1 - Power(0.999, FTime))) + 1e-8);
  end;
  if Level >= 1 then KeepLate();
end;

// The part of CHECK_TIME that a pendulum of the check stands, on average
function TTraining.UprightTime(): double;
var Brain: TBrain; Crowd: TCrowd; i, s, Up: integer;
begin
  Brain := TBrain.Create(CHECKS); Brain.Load(Best);
  Crowd := Copy(FCheck, 0, CHECKS); Up := 0;
  for s := 1 to CHECK_TIME * HZ do
  begin
    Swing(Crowd, Brain, TRAIN_SUBSTEPS);
    for i := 0 to CHECKS - 1 do Inc(Up, Ord(Upright(Crowd[i])));
  end;
  Brain.Free;
  Result := Up / (CHECK_TIME * HZ * CHECKS);
end;

procedure TTraining.Run(Generations: integer; AfterGeneration: TAfterGeneration);
var g: integer; Level, LearningRate, Time, BestTime: double; Champion: TGenome; T0: QWord;
begin
  T0 := GetTickCount64();
  LearningRate := RATE; Time := 0; BestTime := -1; Champion := Best;
  for g := 1 to Generations do
  begin
    Level := EnsureRange((g / Generations - 0.05) / 0.45, 0, 1);
    if g > 0.8 * Generations then LearningRate := LearningRate * 0.99;
    Generation(Level, LearningRate);
    if (Level >= 1) and (g mod 10 = 0) then
    begin
      Time := UprightTime();
      if Time > BestTime then begin BestTime := Time; Champion := Best; end;
    end;
    if (g = Generations) and (BestTime >= 0) then Best := Champion;
    if AfterGeneration <> nil then AfterGeneration(g, Level);
    if g mod Max(1, Generations div 10) = 0 then
    begin
      Write('generation', g:5, Tries:10, ' tries  level', Level:5:2, '  score', MeanScore:6:3, (GetTickCount64() - T0) / 1000:7:0, ' s');
      if BestTime >= 0 then WriteLn('  upright in the check', 100 * Time:6:1, ' %, best', 100 * BestTime:6:1, ' %') else WriteLn;
      Flush(Output);
    end;
  end;
end;

// FAN pendulums at rest, half a degree from the first to the last, let go and left alone for 12 s
procedure FreeFan(out Crowd: TCrowd; Tilt: double; out Drift: double);
var i, s: integer; E: double;
begin
  SetLength(Crowd, FAN);
  for i := 0 to FAN - 1 do with Crowd[i] do begin A := Tilt + (i / (FAN - 1) - 0.5) * 0.5 * Pi / 180; B := A; VA := 0; VB := 0; end;
  E := Energy(Crowd[0]);
  for s := 1 to 12 * HZ do Swing(Crowd, nil, TEST_SUBSTEPS);
  Drift := Abs(Energy(Crowd[0]) - E);
end;

// Since when each pendulum stands (in decisions, -1: it does not) after SECONDS seconds with this network
procedure Watch(Crowd: TCrowd; Brain: TBrain; out Since: array of integer; out Spread: double);
var i, s, Up: integer; MeanA, MeanB: double;
begin
  for i := 0 to High(Crowd) do Since[i] := -1;
  for s := 1 to SECONDS * HZ do
  begin
    Swing(Crowd, Brain, TEST_SUBSTEPS);
    for i := 0 to High(Crowd) do if not Upright(Crowd[i]) then Since[i] := -1 else if Since[i] < 0 then Since[i] := s;
  end;
  Up := 0; MeanA := 0; MeanB := 0; Spread := 0;
  for i := 0 to High(Crowd) do if Since[i] >= 0 then with Crowd[i] do
  begin
    A := A - 2 * Pi * Round(A / (2 * Pi)); B := B - 2 * Pi * Round(B / (2 * Pi));
    Inc(Up); MeanA := MeanA + A; MeanB := MeanB + B;
  end;
  if Up > 0 then for i := 0 to High(Crowd) do if Since[i] >= 0 then
    Spread := Max(Spread, Max(Abs(Crowd[i].A - MeanA / Up), Abs(Crowd[i].B - MeanB / Up)) * 180 / Pi);
end;

// Returns how many stand at the end.
function TestArm(const Name: string; const G: TGenome; Motors: boolean): integer;
const AT: array[0..4] of integer = (5, 10, 15, 20, SECONDS);
var Brain: TBrain; f, i, k, Full: integer; Crowd: TCrowd; Since: array[0..FAN - 1] of integer; Up: array[0..4] of integer;
  Spread, Widest, Drift, Last: double;
begin
  Brain := nil;
  if Motors then begin Brain := TBrain.Create(FAN); Brain.Load(G); end;
  FillChar(Up, SizeOf(Up), 0); Full := 0; Widest := 0; Last := 0;
  for f := 0 to FANS - 1 do
  begin
    FreeFan(Crowd, (3 + f) * Pi / 180, Drift);
    Watch(Crowd, Brain, Since, Spread);
    for k := 0 to High(AT) do for i := 0 to FAN - 1 do if (Since[i] >= 0) and (Since[i] <= AT[k] * HZ) then Inc(Up[k]);
    k := 0; for i := 0 to FAN - 1 do begin Inc(k, Ord(Since[i] >= 0)); Last := Max(Last, Since[i] / HZ); end;
    Inc(Full, Ord(k = FAN)); Widest := Max(Widest, Spread);
  end;
  Write(Name:12);
  for k := 0 to High(AT) do Write(100 * Up[k] / (FANS * FAN):8:1, ' %');
  WriteLn(Up[High(AT)]:8, ' of ', FANS * FAN, Full:7, ' of ', FANS, Last:9:1, ' s', Widest:12:5);
  Flush(Output);
  Brain.Free;
  Result := Up[High(AT)];
end;

function Test(const Untrained, Trained: TGenome): TStanding;
begin
  WriteLn('standing after     5 s      10 s      15 s      20 s      ', SECONDS, ' s            in all  full fans     last  spread, degrees');
  Result.Trained := TestArm('trained', Trained, true);
  Result.Untrained := TestArm('untrained', Untrained, true);
  Result.MotorsOff := TestArm('motors off', Untrained, false);
end;

end.
