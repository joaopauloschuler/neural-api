unit mudfish;
(*
A small soft fish on drying mud, the network that moves her, and her family: mothers and daughters.

- TBody: 14 masses joined by damped springs, seen from the side. Two front fins, each moved by two muscles: springs that
  change their length, with a limit on speed and force. Nothing pushes the body itself.
- The place: a shallow pond, a bank, 5 m of mud with small bumps and one mound, a second pond. Fins grip, the slimy belly slides.
- TBrain: a TNNet with 9 inputs, 8 tanh units and 4 tanh outputs, 116 weights, 60 decisions a second.
- TFamily: a mother has 12 daughters, each with her mother's weights and a small random change to every one of them. Each has
  15 seconds. Whichever daughter gets furthest is the next mother; of several that reach the pond, the first one there. Nothing
  else counts, and the mother herself does not stay.

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
interface
uses Math, neuralnetwork, neuralvolume, neuralthread;

const
  G = 9.81;                      // m/s2
  HZ = 60;                       // decisions a second
  SUBSTEPS = 128;                // physics steps per decision
  POND = 5.0;                    // m from where her snout starts to the next pond
  SECONDS = 15;                  // the time a fish has
  DAUGHTERS = 12;
  CHANGE = 0.10;                 // standard deviation of the change to every weight, from mother to daughter
  FIRST = 0.5;                   // standard deviation of the first mother's weights

  NODES = 14; NEAR_FIN = 12; FAR_FIN = 13;
  MUSCLES = 4;
  INPUTS = 9; HIDDEN = 8; OUTPUTS = MUSCLES;
  WEIGHTS = (INPUTS + 1) * HIDDEN + (HIDDEN + 1) * OUTPUTS;
  PACE = 1.25;                   // Hz, the pacemaker in her brain

  FIN_GRIP = 1.4; BELLY_GRIP = 0.16;             // friction on the mud
  MUSCLE_K = 420.0; MUSCLE_C = 4.0;              // N/m, N s/m
  MUSCLE_FORCE = 8.0;            // N, at most; she weighs 15 N
  MUSCLE_SPEED = 0.55;           // m/s, at most, that a muscle changes its length

type
  TGenome = array[0..WEIGHTS - 1] of single;
  TVec = record X, Y: double; end;
  TNodes = array[0..NODES - 1] of TVec;
  TForces = array[0..MUSCLES - 1] of double;

  TBody = object
    P, V: TNodes;
    Len: TForces;                // the muscles' rest lengths now
    Goal: TForces;               // and where they are going
    Load: array[0..NODES - 1] of double;     // force of the ground on every mass, N (mean over the last decision)
    Time, Work, Lost: double;    // s, J put in by the muscles, J lost to damping, friction and water
    procedure Start();
    procedure Relax();                       // the muscles go back to the lengths they started with
    function Arrived(): boolean;
    procedure Move(Steps: integer = SUBSTEPS);   // 1/HZ seconds
    function Tilt(): double;
    function Energy(): double;
  end;

  TBrain = class
  private
    FNet: TNNet;
    FIn: TNNetVolume;
  public
    constructor Create();
    destructor Destroy(); override;
    procedure Load(const W: TGenome);
    procedure Save(out W: TGenome);
    procedure Think(var Body: TBody);
    function Value(Layer, Index: integer): single;       // what the units say now, for a picture of the brain
  end;

  TWatcher = procedure(const Body: TBody) of object;     // sees her at the start and after every decision

// How far she gets: where her snout is after SECONDS, m from the start (less than 0: she went back into the pond), or POND.
// Time: how long she took, at most SECONDS.
function Walk(Brain: TBrain; const W: TGenome; out Time: double; Steps: integer = SUBSTEPS; Watcher: TWatcher = nil): double; overload;
function Walk(Brain: TBrain; const W: TGenome; Steps: integer = SUBSTEPS): double; overload;

function Ground(X: double): double; overload;
procedure Ground(X: double; out H, Slope: double); overload;
function WaterLevel(X: double): double;

const
  REST: TNodes = (
    (X: 0.000; Y: 0.062),                                     // 0 snout
    (X: -0.085; Y: 0.135), (X: -0.080; Y: 0.004),             // 1 brow, 2 chin
    (X: -0.190; Y: 0.150), (X: -0.190; Y: 0.000),             // 3 nape, 4 breast
    (X: -0.300; Y: 0.125), (X: -0.300; Y: 0.000),             // 5 back, 6 belly
    (X: -0.400; Y: 0.092), (X: -0.400; Y: 0.006),             // 7, 8 hips
    (X: -0.490; Y: 0.068), (X: -0.490; Y: 0.022),             // 9, 10 root of the tail
    (X: -0.600; Y: 0.060),                                    // 11 tail
    (X: -0.130; Y: 0.004), (X: -0.130; Y: 0.004));            // 12, 13 fins
  MASS: array[0..NODES - 1] of double = (0.10, 0.17, 0.17, 0.20, 0.20, 0.15, 0.15, 0.09, 0.09, 0.05, 0.05, 0.04, 0.035, 0.035);

type
  TSpring = record A, B: integer; K, C: double; end;
const
  SPRINGS = 27;
  SPRING: array[0..SPRINGS - 1] of TSpring = (
    (A: 0; B: 1; K: 900; C: 3), (A: 0; B: 2; K: 900; C: 3), (A: 1; B: 2; K: 900; C: 3), (A: 0; B: 3; K: 500; C: 3), (A: 0; B: 4; K: 500; C: 3),
    (A: 1; B: 3; K: 900; C: 3), (A: 2; B: 4; K: 900; C: 3), (A: 1; B: 4; K: 700; C: 3), (A: 2; B: 3; K: 700; C: 3), (A: 3; B: 4; K: 700; C: 3),
    (A: 3; B: 5; K: 600; C: 2.5), (A: 4; B: 6; K: 600; C: 2.5), (A: 3; B: 6; K: 450; C: 2.5), (A: 4; B: 5; K: 450; C: 2.5), (A: 5; B: 6; K: 500; C: 2.5),
    (A: 5; B: 7; K: 400; C: 2), (A: 6; B: 8; K: 400; C: 2), (A: 5; B: 8; K: 300; C: 2), (A: 6; B: 7; K: 300; C: 2), (A: 7; B: 8; K: 300; C: 2),
    (A: 7; B: 9; K: 260; C: 1.2), (A: 8; B: 10; K: 260; C: 1.2), (A: 7; B: 10; K: 160; C: 1.2), (A: 8; B: 9; K: 160; C: 1.2), (A: 9; B: 10; K: 200; C: 1),
    (A: 9; B: 11; K: 120; C: 0.7), (A: 10; B: 11; K: 120; C: 0.7));
  FLESH = 11;                    // triangles that keep their area
  TRI: array[0..FLESH - 1, 0..2] of integer = ((0, 1, 2), (1, 3, 4), (1, 4, 2), (3, 5, 6), (3, 6, 4), (5, 7, 8), (5, 8, 6), (7, 9, 10), (7, 10, 8), (9, 11, 10), (1, 3, 2));
  FLESH_K = 30000.0;             // N/m3
  MUSCLE_A: array[0..MUSCLES - 1] of integer = (1, 5, 1, 5);      // brow and back, for the near fin and the far one
  MUSCLE_B: array[0..MUSCLES - 1] of integer = (NEAR_FIN, NEAR_FIN, FAR_FIN, FAR_FIN);
  SHORT: array[0..MUSCLES - 1] of double = (0.115, 0.135, 0.115, 0.135);
  LONG: array[0..MUSCLES - 1] of double = (0.235, 0.300, 0.235, 0.300);

type
  TFamily = class
  private
    FThreads: TNeuralThreadList;
    FBrains: array of TBrain;
    procedure Attempt(Index, ThreadNum: integer);
  public
    Mother: TGenome;
    Child: array[0..DAUGHTERS - 1] of TGenome;
    Reached, Took: array[0..DAUGHTERS - 1] of double;           // m, s
    constructor Create(Seed: integer);
    destructor Destroy(); override;
    procedure Generation(Selection: boolean; out Chosen: integer);
  end;

implementation

const
  MOUND = 3.1;
  BANK = 0.30;                   // the first bank: from the shore up to here
  CONTACT_K = 5000.0; CONTACT_C = 25.0; SLIDE_C = 60.0;

// Small bumps everywhere and a mound of 8 cm, MOUND metres from the start
function Bumps(X: double): double; inline;
begin
  Result := 0.012 * Sin(4.1 * X + 0.6) + 0.008 * Sin(9.7 * X + 2.0) + 0.003 * Sin(23 * X) + 0.08 * Exp(-Sqr((X - MOUND) / 0.26));
end;

function Smooth(X: double): double; inline;
begin
  if X <= 0 then Result := 0 else if X >= 1 then Result := 1 else Result := X * X * (3 - 2 * X);
end;

// Height of the mud, m. 0 is the level of the flat. The first pond lies left of 0, the second one right of POND.
function Mud(X: double): double;
begin
  Result := Bumps(X) * Smooth((X + 0.2) / 0.6) * Smooth((POND + 0.1 - X) / 0.4);
  if X < BANK then Result := Result - 0.17 * Smooth((BANK - X) / 1.9);
  if X > POND - 0.12 then Result := Result - 0.75 * Smooth((X - POND + 0.12) / 1.1);
end;

function WaterLevel(X: double): double;
begin
  if X < POND / 2 then Result := -0.075 else Result := -0.06;
end;

const
  TABLE_LEFT = -4.0; TABLE_SIZE = 6000; CELL = 0.002;

var
  Table: array[0..TABLE_SIZE] of double;           // the mud every CELL metres, a straight line in between
  RestLen: array[0..SPRINGS - 1] of double;
  RestArea: array[0..FLESH - 1] of double;

// Height and slope of the mud
procedure Ground(X: double; out H, Slope: double); inline;
var i: integer;
begin
  X := (X - TABLE_LEFT) / CELL; i := Trunc(X);
  if i < 0 then i := 0 else if i >= TABLE_SIZE then i := TABLE_SIZE - 1;
  Slope := (Table[i + 1] - Table[i]) / CELL;
  H := Table[i] + (X - i) * CELL * Slope;
end;

function Ground(X: double): double;
var S: double;
begin
  Ground(X, Result, S);
end;

function Dist(const A, B: TVec): double; inline;
begin
  Result := Sqrt(Sqr(A.X - B.X) + Sqr(A.Y - B.Y));
end;

function Area(const A, B, C: TVec): double; inline;
begin
  Result := 0.5 * ((B.X - A.X) * (C.Y - A.Y) - (C.X - A.X) * (B.Y - A.Y));
end;

procedure TBody.Start();
var i: integer;
begin
  // She lies on the bank, 4 mm above the mud, the tail in the water.
  for i := 0 to NODES - 1 do
  begin
    P[i].X := REST[i].X; P[i].Y := REST[i].Y + Ground(P[i].X) + 0.004;
    V[i].X := 0; V[i].Y := 0; Load[i] := 0;
  end;
  for i := 0 to MUSCLES - 1 do
  begin
    Len[i] := Dist(REST[MUSCLE_A[i]], REST[MUSCLE_B[i]]);
    Goal[i] := Len[i];
  end;
  Time := 0; Work := 0; Lost := 0;
end;

procedure TBody.Relax();
var i: integer;
begin
  for i := 0 to MUSCLES - 1 do Goal[i] := Dist(REST[MUSCLE_A[i]], REST[MUSCLE_B[i]]);
end;

function TBody.Arrived(): boolean;
begin
  Result := P[0].X >= POND;
end;

function TBody.Tilt(): double;
begin
  Result := ArcTan2(P[3].Y + P[4].Y - P[7].Y - P[8].Y, P[3].X + P[4].X - P[7].X - P[8].X);
end;

function TBody.Energy(): double;
var i: integer;
begin
  Result := 0;
  for i := 0 to NODES - 1 do Result := Result + MASS[i] * (G * P[i].Y + 0.5 * (Sqr(V[i].X) + Sqr(V[i].Y)));
end;

procedure TBody.Move(Steps: integer);
var
  s, i, j, k, a, b, c: integer; dt, dx, dy, d, f, Rate, H, Sl, nx, ny, vn, vt, N, T, m, Q, Want: double;
  F_: TNodes; Sp: TSpring;
begin
  dt := 1 / (HZ * Steps);
  for i := 0 to NODES - 1 do Load[i] := 0;
  for s := 1 to Steps do
  begin
    for i := 0 to NODES - 1 do begin F_[i].X := 0; F_[i].Y := -MASS[i] * G; end;
    for k := 0 to SPRINGS - 1 do
    begin
      Sp := SPRING[k];
      i := Sp.A; j := Sp.B;
      dx := P[j].X - P[i].X; dy := P[j].Y - P[i].Y; d := Sqrt(dx * dx + dy * dy) + 1e-9; dx := dx / d; dy := dy / d;
      Rate := (V[j].X - V[i].X) * dx + (V[j].Y - V[i].Y) * dy;
      f := Sp.K * (d - RestLen[k]) + Sp.C * Rate;
      Lost := Lost + Sp.C * Rate * Rate * dt;
      F_[i].X := F_[i].X + f * dx; F_[i].Y := F_[i].Y + f * dy; F_[j].X := F_[j].X - f * dx; F_[j].Y := F_[j].Y - f * dy;
    end;
    for k := 0 to FLESH - 1 do
    begin
      a := TRI[k, 0]; b := TRI[k, 1]; c := TRI[k, 2];
      // the gradient of the area with respect to a corner is the opposite side, turned by a right angle
      Q := FLESH_K * (Area(P[a], P[b], P[c]) - RestArea[k]) * 0.5;
      F_[a].X := F_[a].X - Q * (P[b].Y - P[c].Y); F_[a].Y := F_[a].Y + Q * (P[b].X - P[c].X);
      F_[b].X := F_[b].X - Q * (P[c].Y - P[a].Y); F_[b].Y := F_[b].Y + Q * (P[c].X - P[a].X);
      F_[c].X := F_[c].X - Q * (P[a].Y - P[b].Y); F_[c].Y := F_[c].Y + Q * (P[a].X - P[b].X);
    end;
    for k := 0 to MUSCLES - 1 do
    begin
      Want := Goal[k] - Len[k]; m := MUSCLE_SPEED * dt;
      if Want > m then Want := m else if Want < -m then Want := -m;
      Len[k] := Len[k] + Want;
      i := MUSCLE_A[k]; j := MUSCLE_B[k];
      dx := P[j].X - P[i].X; dy := P[j].Y - P[i].Y; d := Sqrt(dx * dx + dy * dy) + 1e-9; dx := dx / d; dy := dy / d;
      Rate := (V[j].X - V[i].X) * dx + (V[j].Y - V[i].Y) * dy;
      f := MUSCLE_K * (d - Len[k]);
      if f > MUSCLE_FORCE then f := MUSCLE_FORCE else if f < -MUSCLE_FORCE then f := -MUSCLE_FORCE;
      Work := Work - f * Rate * dt;                                       // what the muscle gives to the body
      f := f + MUSCLE_C * Rate;
      Lost := Lost + MUSCLE_C * Rate * Rate * dt;
      F_[i].X := F_[i].X + f * dx; F_[i].Y := F_[i].Y + f * dy; F_[j].X := F_[j].X - f * dx; F_[j].Y := F_[j].Y - f * dy;
    end;
    for i := 0 to NODES - 1 do
    begin
      H := WaterLevel(P[i].X) - P[i].Y;
      if H > 0 then
      begin
        Q := Min(1, H / 0.05);
        F_[i].Y := F_[i].Y + 1.04 * Q * MASS[i] * G;
        F_[i].X := F_[i].X - 3 * Q * MASS[i] * V[i].X; F_[i].Y := F_[i].Y - 3 * Q * MASS[i] * V[i].Y;
        Lost := Lost + 3 * Q * MASS[i] * (Sqr(V[i].X) + Sqr(V[i].Y)) * dt;
      end;
      Ground(P[i].X, H, Sl); H := H - P[i].Y;
      if H > 0 then
      begin
        d := Sqrt(1 + Sl * Sl); nx := -Sl / d; ny := 1 / d; H := H / d;
        vn := V[i].X * nx + V[i].Y * ny; vt := V[i].X * ny - V[i].Y * nx;
        N := CONTACT_K * H - CONTACT_C * vn; if N < 0 then N := 0;
        if i >= NEAR_FIN then Q := FIN_GRIP else Q := BELLY_GRIP;
        T := SLIDE_C * vt; if T > Q * N then T := Q * N else if T < -Q * N then T := -Q * N;
        F_[i].X := F_[i].X + N * nx - T * ny; F_[i].Y := F_[i].Y + N * ny + T * nx;
        Load[i] := Load[i] + N / Steps;
        Lost := Lost + T * vt * dt;
      end;
    end;
    for i := 0 to NODES - 1 do
    begin
      V[i].X := V[i].X + F_[i].X / MASS[i] * dt; V[i].Y := V[i].Y + F_[i].Y / MASS[i] * dt;
      P[i].X := P[i].X + V[i].X * dt; P[i].Y := P[i].Y + V[i].Y * dt;
    end;
  end;
  Time := Time + 1 / HZ;
end;

constructor TBrain.Create();
begin
  inherited Create();
  FNet := TNNet.Create();
  FNet.AddLayer(TNNetInput.Create(1, 1, INPUTS));
  FNet.AddLayer(TNNetFullConnect.Create(HIDDEN));     // hyperbolic tangent
  FNet.AddLayer(TNNetFullConnect.Create(OUTPUTS));
  FIn := TNNetVolume.Create(1, 1, INPUTS);
end;

destructor TBrain.Destroy();
begin
  FIn.Free; FNet.Free;
  inherited Destroy();
end;

procedure TBrain.Load(const W: TGenome);
var l, n, i, k: integer;
begin
  k := 0;
  for l := 1 to 2 do
  begin
    for n := 0 to FNet.Layers[l].Neurons.Count - 1 do with FNet.Layers[l].Neurons[n] do
    begin
      for i := 0 to Weights.Size - 1 do begin Weights.FData[i] := W[k]; Inc(k); end;
      BiasWeight := W[k]; Inc(k);
    end;
    FNet.Layers[l].FlushWeightCache();
  end;
end;

procedure TBrain.Save(out W: TGenome);
var l, n, i, k: integer;
begin
  k := 0;
  for l := 1 to 2 do for n := 0 to FNet.Layers[l].Neurons.Count - 1 do with FNet.Layers[l].Neurons[n] do
  begin
    for i := 0 to Weights.Size - 1 do begin W[k] := Weights.FData[i]; Inc(k); end;
    W[k] := BiasWeight; Inc(k);
  end;
end;

procedure TBrain.Think(var Body: TBody);
var i: integer; o: TNNetVolume;
begin
  for i := 0 to MUSCLES - 1 do
    FIn.FData[i] := 2 * (Dist(Body.P[MUSCLE_A[i]], Body.P[MUSCLE_B[i]]) - SHORT[i]) / (LONG[i] - SHORT[i]) - 1;
  FIn.FData[4] := 2 * Body.Tilt();
  FIn.FData[5] := Ord(Body.Load[NEAR_FIN] > 0.5); FIn.FData[6] := Ord(Body.Load[FAR_FIN] > 0.5);
  FIn.FData[7] := Sin(2 * Pi * PACE * Body.Time); FIn.FData[8] := Cos(2 * Pi * PACE * Body.Time);
  FNet.Compute(FIn);
  o := FNet.GetLastLayer().Output;
  for i := 0 to MUSCLES - 1 do Body.Goal[i] := SHORT[i] + (LONG[i] - SHORT[i]) * 0.5 * (1 + o.FData[i]);
end;

function TBrain.Value(Layer, Index: integer): single;
begin
  Result := FNet.Layers[Layer].Output.FData[Index];
end;

function Walk(Brain: TBrain; const W: TGenome; out Time: double; Steps: integer; Watcher: TWatcher): double;
var Body: TBody; t: integer;
begin
  Brain.Load(W); Body.Start();
  t := 0;
  if Assigned(Watcher) then Watcher(Body);
  repeat
    Brain.Think(Body); Body.Move(Steps); Inc(t);
    if Assigned(Watcher) then Watcher(Body);
  until (t = SECONDS * HZ) or Body.Arrived();
  Time := t / HZ;
  if Body.Arrived() then Result := POND else Result := Body.P[0].X;
end;

function Walk(Brain: TBrain; const W: TGenome; Steps: integer): double;
var Time: double;
begin
  Result := Walk(Brain, W, Time, Steps);
end;

constructor TFamily.Create(Seed: integer);
var i: integer;
begin
  inherited Create();
  FThreads := TNeuralThreadList.Create(NeuralDefaultThreadCount());
  SetLength(FBrains, FThreads.Count);
  for i := 0 to High(FBrains) do FBrains[i] := TBrain.Create();
  RandSeed := 2000 + Seed;
  for i := 0 to WEIGHTS - 1 do Mother[i] := RandG(0, FIRST);
end;

destructor TFamily.Destroy();
var i: integer;
begin
  FThreads.Free;
  for i := 0 to High(FBrains) do FBrains[i].Free;
  inherited Destroy();
end;

procedure TFamily.Attempt(Index, ThreadNum: integer);
var k: integer;
begin
  k := Index;
  while k < DAUGHTERS do begin Reached[k] := Walk(FBrains[Index], Child[k], Took[k]); Inc(k, ThreadNum); end;
end;

// The daughters walk; the one that gets furthest is the next mother, and of several that reach the pond the first one there.
// Without selection it is any of them.
procedure TFamily.Generation(Selection: boolean; out Chosen: integer);
var k, i: integer;
begin
  for k := 0 to DAUGHTERS - 1 do for i := 0 to WEIGHTS - 1 do Child[k][i] := Mother[i] + RandG(0, CHANGE);
  FThreads.StartProc(@Attempt);
  Chosen := 0;
  if Selection then
  begin
    for k := 1 to DAUGHTERS - 1 do if (Reached[k] > Reached[Chosen]) or (Reached[k] = Reached[Chosen]) and (Took[k] < Took[Chosen]) then Chosen := k;
  end
  else Chosen := Random(DAUGHTERS);
  Mother := Child[Chosen];
end;

procedure Prepare();
var k: integer;
begin
  for k := 0 to TABLE_SIZE do Table[k] := Mud(TABLE_LEFT + k * CELL);
  for k := 0 to SPRINGS - 1 do RestLen[k] := Dist(REST[SPRING[k].A], REST[SPRING[k].B]);
  for k := 0 to FLESH - 1 do RestArea[k] := Area(REST[TRI[k, 0]], REST[TRI[k, 1]], REST[TRI[k, 2]]);
end;

initialization
  Prepare();
end.
