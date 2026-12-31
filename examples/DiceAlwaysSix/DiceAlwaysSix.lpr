program DiceAlwaysSix;
(*
DiceAlwaysSix: you need a six, but a fair die that rolls shows it only once in six throws. A robot hand must throw a simulated fair die to a mark on
a table. A small network decides how it holds, throws and spins the die, and gets a reward for a six, a higher one near the mark. Nobody tells it how.
It finds out not to let the die roll: it holds the six up and spins the die flat, so that the six stays on top. Gamblers call it a whip shot.

- The die: a rigid cube of 16 mm with round corners, of solid acrylic, its weight in the middle. In the air it falls and turns on.
- The table has soft felt: a corner that sinks in is pushed back by a spring that gives less on the way out, and is held by dry friction.
- The task: how far the mark is, how high the robot hand, how much the felt grips and bounces.
- The network: these 4 numbers -> 6 tanh units -> 10 tanh units: how the die is held (any way at all), its speed and its spin (about any axis).
  100 weights.
- Every hand is shaky: 3 % in the speed, 10 % in the spin, 3 degrees about every axis in how it is turned.
- The human hand, for comparison: as fast and with as much spin as the robot hand, but with any side up and spun about any axis.
- The training: evolution. The best of many untaught networks is the first parent; then copies of it with slightly changed weights throw, and the
  better half is blended (sep-CMA-ES).
- The page: DiceAlwaysSix.html lets both hands throw, the robot hand in slow motion too. After a change to diceview.js or diceview.css:
  fpcres -of res -o diceview.res diceview.rc

Usage: DiceAlwaysSix [SEED [ROUNDS]]      (1 200)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$modeswitch advancedrecords}{$MINFPCONSTPREC 64}
{$R diceview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  // The die and the felt: metres, seconds, kilograms.
  GRAVITY = 9.81;
  EDGE = 0.016; ROUND_BY = 0.002; INNER = EDGE / 2 - ROUND_BY;       // a cube with round corners is a smaller cube with a ball at every corner
  AROUND = INNER * 1.7320508075688772 + ROUND_BY;                    // no part of the die is further from its middle
  MASS = 0.00469; INERTIA = 1.917e-7;                                // the same about every axis
  SPRING = 9000;                   // N/m, one corner in the felt
  STICK = 0.7 * SPRING;            // and sideways
  RUBBING = 1.5;                   // N per m/s, calms the sideways spring
  DENT = 0.0005;                   // a corner that turns in its dent is braked with this lever
  FINE = 2e-5; COARSE = 8e-5;      // steps of time, for the tests and for practice
  LONGEST = 3.0;

  INPUTS = 4; HIDDEN = 6; OUTPUTS = 10;
  WEIGHTS = (INPUTS + 1) * HIDDEN + (HIDDEN + 1) * OUTPUTS;
  FASTEST = 2.0; UPWARDS = 1.0;    // m/s, ahead and aside; upwards, never downwards: it has to throw
  MOST_SPIN = 30 * 2 * Pi;         // about each axis
  SHAKY = 0.03; SHAKY_SPIN = 0.10; SHAKY_HOLD = 3 * Pi / 180;
  NEAR = 0.10;                     // a six pays 1 on the mark, half of it so far away
  THROWS = 96;                     // for one copy of the network
  COPIES = 48; BETTER = COPIES div 2;
  CROWD = 4000;                    // untaught networks at the start
  TESTS = 960; TEST_SEED = 900000000;

  TITLE = 'How do you get a six when you need one?';
  PROBLEM = 'You need a six. But a fair die that rolls shows it only once in six throws. It is not enough to hold the six up in your hand, because ' +
    'the die rolls over on the table. Can a hand throw it so that the six comes nearly every time?';

type
  TVec = record X, Y, Z: double; end;
  TTurn = record W, X, Y, Z: double; end;            // a unit quaternion
  TGenome = record W: array[0..WEIGHTS - 1] of single; end;
  TTask = record Far, High_, Grip, Bounce: double; end;
  THand = record Q: TTurn; V, W: TVec; end;          // the way to the mark is +y

  TLuck = object                                     // random numbers of its own, so that every copy meets the same tasks and the same shaking
    State: QWord;
    procedure Seed(S: QWord);
    function Dice(): double;
    function Gauss(): double;
    function AnyTurn(): TTurn;
  end;

  // One die on its way.
  TDie = object
    P, V, W: TVec;                                   // place, speed, turning
    Q: TTurn;
    A, B, C: TVec;                                   // where its own x, y, z point; the six is on +z
    Held: array[0..7] of TVec;                       // the felt under each corner, pulled sideways
    Touching: array[0..7] of boolean;
    Step, Grip, Loss, Time, Quiet: double;
    procedure Place(const Hand: THand; const Task: TTask; AStep: double);
    procedure Axes();
    procedure Fly();                                 // over the time in which it cannot touch anything
    procedure Move();                                // one step
    function SixOnTop(): boolean;                    // is the six the highest side?
    function Side(i: integer): double;               // how far up a side looks: 1 straight up; sides 0..5: +x -x +y -y +z -z
  end;

  TKind = (RobotHand, AnySideUp, NoSpin, HumanHand);
  // Of TESTS throws: the sixes, the sixes that were on top all the way, and the average distance from the mark in metres.
  TMarks = record Sixes, Kept: integer; Miss: double; end;
  TFound = (Nothing, MoreSixes, SixStaysOnTop);      // what the network has found out

  TThrower = class
  private
    FNet: TNNet; FIn: TNNetVolume;
  public
    constructor Create();
    destructor Destroy(); override;
    procedure Load(const G: TGenome);
    procedure Think(const Tasks: array of TTask; var Hands: array of THand);
    function Score(const G: TGenome; Seed: QWord; Count: integer): double;
    function Evolve(Seed, Rounds: integer; out First: TGenome): TGenome;
    function Test(const G: TGenome; Kind: TKind): TMarks;
    procedure ShowThrow(const G: TGenome);
    procedure TellTest(const Mind, First: TGenome; const Robot, Plain, Human: TMarks);
    function PageData(const G: TGenome; const Robot, Plain, Human: TMarks): string;      // for show of diceview.js
  end;

function Vec(X, Y, Z: double): TVec;
begin
  Result.X := X; Result.Y := Y; Result.Z := Z;
end;

function Size(const A: TVec): double;
begin
  Result := Sqrt(A.X * A.X + A.Y * A.Y + A.Z * A.Z);
end;

function Unit4(const Q: TTurn): TTurn;
var k: double;
begin
  k := 1 / Max(1e-9, Sqrt(Q.W * Q.W + Q.X * Q.X + Q.Y * Q.Y + Q.Z * Q.Z)); Result.W := Q.W * k; Result.X := Q.X * k; Result.Y := Q.Y * k; Result.Z := Q.Z * k;
end;

function Turned(const Axis: TVec; Angle: double): TTurn;
var s: double;
begin
  s := Sin(Angle / 2) / Max(1e-12, Size(Axis)); Result.W := Cos(Angle / 2); Result.X := Axis.X * s; Result.Y := Axis.Y * s; Result.Z := Axis.Z * s;
end;

function Times(const A, B: TTurn): TTurn;
begin
  Result.W := A.W * B.W - A.X * B.X - A.Y * B.Y - A.Z * B.Z; Result.X := A.W * B.X + A.X * B.W + A.Y * B.Z - A.Z * B.Y;
  Result.Y := A.W * B.Y - A.X * B.Z + A.Y * B.W + A.Z * B.X; Result.Z := A.W * B.Z + A.X * B.Y - A.Y * B.X + A.Z * B.W;
end;

function Rotated(const Q: TTurn; const V: TVec): TVec;
var P, R: TTurn;
begin
  P.W := 0; P.X := V.X; P.Y := V.Y; P.Z := V.Z; R := Q; R.X := -R.X; R.Y := -R.Y; R.Z := -R.Z; P := Times(Times(Q, P), R); Result := Vec(P.X, P.Y, P.Z);
end;

procedure TLuck.Seed(S: QWord);
var i: integer;
begin
  {$PUSH}{$Q-}{$R-} State := S * QWord($9E3779B97F4A7C15) + 88172645463325252; {$POP}
  for i := 1 to 20 do Dice();
end;

function TLuck.Dice(): double;
begin
  {$PUSH}{$Q-}{$R-}
  State := State xor (State shl 13); State := State xor (State shr 7); State := State xor (State shl 17);
  {$POP}
  Result := (State shr 12) / 4503599627370496.0;
end;

function TLuck.Gauss(): double;
begin
  Result := Sqrt(-2 * Ln(1 - Dice())) * Cos(2 * Pi * Dice());
end;

function TLuck.AnyTurn(): TTurn;
begin
  Result.W := Gauss(); Result.X := Gauss(); Result.Y := Gauss(); Result.Z := Gauss(); Result := Unit4(Result);
end;

// A spring that pushes with SPRING * depth * (1 + Loss * speed inwards) sends any weight back with a part of its speed (Hunt and Crossley, 1975).
// Which loss leaves the part E of 0.7 m/s?
function LossFor(E: double): double;
var a, b: double; i: integer;
begin
  a := 1e-6; b := 1 / E - 1e-9;
  for i := 1 to 60 do begin Result := (a + b) / 2; if Result * (1 + E) > Ln((1 + Result) / (1 - E * Result)) then a := Result else b := Result; end;
  Result := Result / 0.7;
end;

procedure TDie.Axes();
begin
  A.X := 1 - 2 * (Q.Y * Q.Y + Q.Z * Q.Z); A.Y := 2 * (Q.X * Q.Y + Q.W * Q.Z); A.Z := 2 * (Q.X * Q.Z - Q.W * Q.Y);
  B.X := 2 * (Q.X * Q.Y - Q.W * Q.Z); B.Y := 1 - 2 * (Q.X * Q.X + Q.Z * Q.Z); B.Z := 2 * (Q.Y * Q.Z + Q.W * Q.X);
  C.X := 2 * (Q.X * Q.Z + Q.W * Q.Y); C.Y := 2 * (Q.Y * Q.Z - Q.W * Q.X); C.Z := 1 - 2 * (Q.X * Q.X + Q.Y * Q.Y);
end;

procedure TDie.Place(const Hand: THand; const Task: TTask; AStep: double);
begin
  Step := AStep; Grip := Task.Grip; Loss := LossFor(Task.Bounce); Time := 0; Quiet := 0; FillChar(Touching, SizeOf(Touching), 0);
  P := Vec(0, 0, Task.High_); V := Hand.V; V.Z := V.Z + GRAVITY * Step / 2; W := Hand.W; Q := Hand.Q; Axes();       // speeds are kept half a step behind the places
end;

procedure TDie.Fly();
var long: double;
begin
  if P.Z <= AROUND then exit;
  V.Z := V.Z - GRAVITY * Step / 2; long := (V.Z + Sqrt(V.Z * V.Z + 2 * GRAVITY * (P.Z - AROUND))) / GRAVITY;
  P.X := P.X + V.X * long; P.Y := P.Y + V.Y * long; P.Z := P.Z + V.Z * long - GRAVITY * long * long / 2; V.Z := V.Z - GRAVITY * (long - Step / 2);
  Q := Unit4(Times(Turned(W, Size(W) * long), Q)); Axes(); Time := Time + long;
end;

procedure TDie.Move();
var
  k: integer; low, press, most, pull, ax, ay, az, vx, vy, vz, sx, sy, fx, fy, s1, s2, s3: double; F, T: TVec; N: TTurn;
begin
  F := Vec(0, 0, -MASS * GRAVITY); T := Vec(0, 0, 0);
  if P.Z > AROUND then FillChar(Touching, SizeOf(Touching), 0) else for k := 0 to 7 do                                // the eight corners
  begin
    s1 := INNER * (2 * (k and 1) - 1); s2 := INNER * ((k and 2) - 1); s3 := INNER * ((k shr 1) and 2 - 1);
    az := A.Z * s1 + B.Z * s2 + C.Z * s3; low := ROUND_BY - P.Z - az;                                               // how deep in the felt
    if low <= 0 then begin Touching[k] := false; continue; end;
    if not Touching[k] then begin Touching[k] := true; Held[k] := Vec(0, 0, 0); end;
    ax := A.X * s1 + B.X * s2 + C.X * s3; ay := A.Y * s1 + B.Y * s2 + C.Y * s3; az := az - ROUND_BY;
    vx := V.X + W.Y * az - W.Z * ay; vy := V.Y + W.Z * ax - W.X * az; vz := V.Z + W.X * ay - W.Y * ax;
    press := SPRING * low * (1 - Loss * vz);
    if press <= 0 then begin Held[k] := Vec(0, 0, 0); continue; end;
    sx := Held[k].X + vx * Step; sy := Held[k].Y + vy * Step; fx := -STICK * sx - RUBBING * vx; fy := -STICK * sy - RUBBING * vy;
    most := Grip * press; pull := Sqrt(fx * fx + fy * fy);
    if pull > most then                                                                                            // it slides
    begin
      fx := fx * most / pull; fy := fy * most / pull; pull := STICK * Sqrt(sx * sx + sy * sy);
      if pull > most then begin sx := sx * most / pull; sy := sy * most / pull; end;
    end;
    Held[k].X := sx; Held[k].Y := sy; F.X := F.X + fx; F.Y := F.Y + fy; F.Z := F.Z + press; pull := press * DENT / (Size(W) + 2);
    T.X := T.X + ay * press - az * fy - W.X * pull; T.Y := T.Y + az * fx - ax * press - W.Y * pull; T.Z := T.Z + ax * fy - ay * fx - W.Z * pull;
  end;
  V.X := V.X + F.X * Step / MASS; V.Y := V.Y + F.Y * Step / MASS; V.Z := V.Z + F.Z * Step / MASS;
  W.X := W.X + T.X * Step / INERTIA; W.Y := W.Y + T.Y * Step / INERTIA; W.Z := W.Z + T.Z * Step / INERTIA;
  P.X := P.X + V.X * Step; P.Y := P.Y + V.Y * Step; P.Z := P.Z + V.Z * Step;
  N.W := Q.W - Step / 2 * (W.X * Q.X + W.Y * Q.Y + W.Z * Q.Z); N.X := Q.X + Step / 2 * (W.X * Q.W + W.Y * Q.Z - W.Z * Q.Y);
  N.Y := Q.Y + Step / 2 * (W.Y * Q.W + W.Z * Q.X - W.X * Q.Z); N.Z := Q.Z + Step / 2 * (W.Z * Q.W + W.X * Q.Y - W.Y * Q.X);
  s1 := (3 - Sqr(N.W) - Sqr(N.X) - Sqr(N.Y) - Sqr(N.Z)) / 2; Q.W := N.W * s1; Q.X := N.X * s1; Q.Y := N.Y * s1; Q.Z := N.Z * s1;        // length 1 again
  Axes(); Time := Time + Step;
  if Sqr(V.X) + Sqr(V.Y) + Sqr(V.Z) + (Sqr(W.X) + Sqr(W.Y) + Sqr(W.Z)) * EDGE * EDGE / 4 < 4e-5 then Quiet := Quiet + Step else Quiet := 0;
end;

function TDie.Side(i: integer): double;
begin
  case i div 2 of 0: Result := A.Z; 1: Result := B.Z; else Result := C.Z; end;
  if Odd(i) then Result := -Result;
end;

function TDie.SixOnTop(): boolean;
var s: integer;
begin
  Result := true; for s := 0 to 3 do if Side(s) > Side(4) then Result := false; if Side(4) < 0 then Result := false;
end;

// From the hand until it lies still. Is it a six, how far from the mark, was the six the highest side all the time?
function Go(const Hand: THand; const Task: TTask; Step: double; out Miss: double; out Never: boolean): boolean;
var Die: TDie; i: integer;
begin
  Die.Place(Hand, Task, Step); Never := true;
  repeat Die.Fly(); for i := 1 to 8 do Die.Move(); Never := Never and Die.SixOnTop(); until (Die.Quiet > 0.02) or (Die.Time > LONGEST);
  Result := (Die.Quiet > 0.02) and Die.SixOnTop(); Miss := Sqrt(Sqr(Die.P.X) + Sqr(Die.P.Y - Task.Far));
end;

function AnyTask(var Luck: TLuck): TTask;
begin
  Result.Far := 0.20 + 0.35 * Luck.Dice(); Result.High_ := 0.025 + 0.035 * Luck.Dice(); Result.Grip := 0.20 + 0.20 * Luck.Dice(); Result.Bounce := 0.10 + 0.25 * Luck.Dice();
end;

procedure Shake(var Hand: THand; var Luck: TLuck);
var R: TTurn; k: double;
begin
  R := Times(Turned(Vec(1, 0, 0), SHAKY_HOLD * Luck.Gauss()), Times(Turned(Vec(0, 1, 0), SHAKY_HOLD * Luck.Gauss()), Turned(Vec(0, 0, 1), SHAKY_HOLD * Luck.Gauss())));
  Hand.Q := Unit4(Times(R, Hand.Q)); k := 1 + SHAKY_SPIN * Luck.Gauss(); Hand.W := Rotated(R, Vec(Hand.W.X * k, Hand.W.Y * k, Hand.W.Z * k));
  k := SHAKY * Size(Hand.V); Hand.V := Vec(Hand.V.X + k * Luck.Gauss(), Hand.V.Y + k * Luck.Gauss(), Hand.V.Z + k * Luck.Gauss());
end;

function Percent(Count: integer): string;
begin
  Result := Format('%.1f %%', [100 * Count / TESTS]);
end;

procedure TellMarks(const Name: string; const Marks: TMarks);
begin
  WriteLn(Format('    %-38s%7s%14s%14.1f cm', [Name, Percent(Marks.Sixes), Percent(Marks.Kept), 100 * Marks.Miss]));
end;

constructor TThrower.Create();
begin
  inherited Create();
  FNet := TNNet.Create();
  FNet.AddLayer(TNNetInput.Create(THROWS, 1, INPUTS));               // one pixel for each throw
  FNet.AddLayer(TNNetConvolution.Create(HIDDEN, 1, 0, 1));           // hyperbolic tangent
  FNet.AddLayer(TNNetConvolution.Create(OUTPUTS, 1, 0, 1));
  FIn := TNNetVolume.Create(THROWS, 1, INPUTS);
end;

destructor TThrower.Destroy();
begin
  FIn.Free; FNet.Free;
  inherited Destroy();
end;

procedure TThrower.Load(const G: TGenome);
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

procedure TThrower.Think(const Tasks: array of TTask; var Hands: array of THand);
var i, k: integer; O: array[0..OUTPUTS - 1] of double;
begin
  FIn.Fill(0);
  for i := 0 to High(Tasks) do with Tasks[i] do
  begin
    FIn.FData[i * INPUTS] := (Far - 0.375) / 0.1; FIn.FData[i * INPUTS + 1] := (High_ - 0.0425) / 0.01;
    FIn.FData[i * INPUTS + 2] := (Grip - 0.30) / 0.06; FIn.FData[i * INPUTS + 3] := (Bounce - 0.225) / 0.07;
  end;
  FNet.Compute(FIn);
  for i := 0 to High(Tasks) do
  begin
    for k := 0 to OUTPUTS - 1 do O[k] := FNet.GetLastLayer().Output.FData[i * OUTPUTS + k];
    Hands[i].Q.W := O[0]; Hands[i].Q.X := O[1]; Hands[i].Q.Y := O[2]; Hands[i].Q.Z := O[3]; Hands[i].Q := Unit4(Hands[i].Q);
    Hands[i].V := Vec(O[4] * FASTEST, O[5] * FASTEST, (O[6] + 1) / 2 * UPWARDS); Hands[i].W := Vec(O[7] * MOST_SPIN, O[8] * MOST_SPIN, O[9] * MOST_SPIN);
  end;
end;

function TThrower.Score(const G: TGenome; Seed: QWord; Count: integer): double;
var i: integer; Tasks: array[0..THROWS - 1] of TTask; Hands: array[0..THROWS - 1] of THand; Luck: TLuck; miss: double; never: boolean;
begin
  Luck.Seed(Seed); for i := 0 to THROWS - 1 do Tasks[i] := AnyTask(Luck);
  Load(G); Think(Tasks, Hands); Result := 0;
  for i := 0 to Count - 1 do begin Shake(Hands[i], Luck); if Go(Hands[i], Tasks[i], COARSE, miss, never) then Result := Result + 1 / (1 + miss / NEAR); end;
end;

// The best of a crowd, then sep-CMA-ES (Ros and Hansen, 2008): besides the network it learns how much to change each weight.
function TThrower.Evolve(Seed, Rounds: integer; out First: TGenome): TGenome;
var
  Mind, Copy_: TGenome; Z: array[0..COPIES - 1] of TGenome; Points: array[0..COPIES - 1] of double; Order: array[0..COPIES - 1] of integer;
  D, PS, PC: array[0..WEIGHTS - 1] of double; Share: array[0..BETTER - 1] of double;
  i, j, k, r: integer; n, sum, eff, cs, ds, cc, c1, cmu, sigma, size_, len, step, old, best: double; Quiet: boolean;
begin
  RandSeed := Seed; n := WEIGHTS; best := -1; Order[0] := 0; FillChar(Mind, SizeOf(Mind), 0);
  for j := 1 to CROWD do
  begin
    for i := 0 to WEIGHTS - 1 do Copy_.W[i] := RandG(0, 0.5);
    if j = 1 then First := Copy_;
    old := Score(Copy_, QWord(Seed) * 1000003, 16);
    if old > 0.6 * best then begin old := Score(Copy_, QWord(Seed) * 1000003 + 1, THROWS) / 6; if old > best then begin best := old; Mind := Copy_; end; end;
  end;
  for i := 0 to WEIGHTS - 1 do begin D[i] := 1; PS[i] := 0; PC[i] := 0; end;
  sigma := 0.15; sum := 0; eff := 0;
  for i := 0 to BETTER - 1 do begin Share[i] := Ln(BETTER + 0.5) - Ln(i + 1); sum := sum + Share[i]; end;
  for i := 0 to BETTER - 1 do begin Share[i] := Share[i] / sum; eff := eff + Sqr(Share[i]); end;
  eff := 1 / eff;
  cs := (eff + 2) / (n + eff + 5); ds := 1 + cs + 2 * Max(0, Sqrt((eff - 1) / (n + 1)) - 1); cc := (4 + eff / n) / (n + 4 + 2 * eff / n);
  c1 := (n + 2) / 3 * 2 / (Sqr(n + 1.3) + eff); cmu := Min(1 - c1, (n + 2) / 3 * 2 * (eff - 2 + 1 / eff) / (Sqr(n + 2) + eff));
  size_ := Sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n));
  for k := 1 to Rounds do
  begin
    for j := 0 to COPIES - 1 do
    begin
      Copy_ := Mind;
      for i := 0 to WEIGHTS - 1 do begin Z[j].W[i] := RandG(0, 1); Copy_.W[i] := Mind.W[i] + sigma * Sqrt(D[i]) * Z[j].W[i]; end;
      Points[j] := Score(Copy_, QWord(Seed) * 1000003 + k * 1009, THROWS);
      r := j; while (r > 0) and (Points[Order[r - 1]] < Points[j]) do begin Order[r] := Order[r - 1]; Dec(r); end;
      Order[r] := j;
    end;
    len := 0;
    for i := 0 to WEIGHTS - 1 do
    begin
      step := 0; for j := 0 to BETTER - 1 do step := step + Share[j] * Z[Order[j]].W[i];
      PS[i] := (1 - cs) * PS[i] + Sqrt(cs * (2 - cs) * eff) * step; len := len + Sqr(PS[i]);
    end;
    len := Sqrt(len); Quiet := len / Sqrt(1 - Power(1 - cs, 2 * k)) < (1.4 + 2 / (n + 1)) * size_;
    for i := 0 to WEIGHTS - 1 do
    begin
      step := 0; old := 0;
      for j := 0 to BETTER - 1 do begin step := step + Share[j] * Z[Order[j]].W[i]; old := old + Share[j] * Sqr(Z[Order[j]].W[i]); end;
      Mind.W[i] := Mind.W[i] + sigma * Sqrt(D[i]) * step;
      PC[i] := (1 - cc) * PC[i] + Ord(Quiet) * Sqrt(cc * (2 - cc) * eff) * Sqrt(D[i]) * step;
      D[i] := (1 - c1 - cmu) * D[i] + c1 * Sqr(PC[i]) + cmu * D[i] * old;
    end;
    sigma := sigma * Exp(cs / ds * (len / size_ - 1));
    if (k = 1) or (k mod 50 = 0) then TellMarks(Format('after round %d', [k]), Test(Mind, RobotHand));
  end;
  Result := Mind;
end;

function TThrower.Test(const G: TGenome; Kind: TKind): TMarks;
var
  i, n, sixes, kept: integer; Tasks: array[0..THROWS - 1] of TTask; Hands: array[0..THROWS - 1] of THand; Luck: TLuck; miss, all, a, z: double; never: boolean;
begin
  Luck.Seed(TEST_SEED); Load(G); sixes := 0; kept := 0; all := 0; n := 0;
  repeat
    for i := 0 to THROWS - 1 do Tasks[i] := AnyTask(Luck);
    Think(Tasks, Hands);
    for i := 0 to THROWS - 1 do
    begin
      if Kind in [AnySideUp, HumanHand] then Hands[i].Q := Luck.AnyTurn();
      if Kind = NoSpin then Hands[i].W := Vec(0, 0, 0);
      if Kind = HumanHand then begin z := 2 * Luck.Dice() - 1; a := 2 * Pi * Luck.Dice(); miss := Size(Hands[i].W); Hands[i].W := Vec(miss * Sqrt(1 - z * z) * Cos(a), miss * Sqrt(1 - z * z) * Sin(a), miss * z); end;
      Shake(Hands[i], Luck);
      if Go(Hands[i], Tasks[i], FINE, miss, never) then begin Inc(sixes); if never then Inc(kept); end;
      all := all + miss; Inc(n);
    end;
  until n >= TESTS;
  Result.Sixes := sixes; Result.Kept := kept; Result.Miss := all / n;
end;

procedure TThrower.ShowThrow(const G: TGenome);
var Task: array[0..0] of TTask; Hand: array[0..0] of THand; Die: TDie; i: integer; lean, most: double; never: boolean;
begin
  Task[0].Far := 0.375; Task[0].High_ := 0.0425; Task[0].Grip := 0.30; Task[0].Bounce := 0.225; Load(G); Think(Task, Hand); Die.Place(Hand[0], Task[0], FINE);
  i := 0; most := 0; never := true;
  WriteLn('    time      the six leans    turns a second    way');
  repeat
    lean := ArcCos(EnsureRange(Die.C.Z, -1, 1)) * 180 / Pi; most := Max(most, lean); never := never and Die.SixOnTop();
    if i mod 4000 = 0 then WriteLn(Format('    %.2f s%8.0f degrees%14.0f%14.0f cm', [Die.Time, lean, Size(Die.W) / 2 / Pi, Die.P.Y * 100]));
    Die.Move(); Inc(i);
  until (Die.Quiet > 0.02) or (Die.Time > LONGEST);
  if never and Die.SixOnTop() then Say('  ', Format('The six leaned %.0f degrees at most, so it was on top all the way.', [most]))
  else if Die.SixOnTop() then Say('  ', 'The six came up, but it was not on top all the way.')
  else Say('  ', 'The six did not stay on top.');
end;

function WhatIsFound(const Robot: TMarks): TFound;
begin
  if Robot.Sixes < 0.3 * TESTS then Result := Nothing
  else if (Robot.Kept < 0.5 * TESTS) or (Robot.Kept < 0.8 * Robot.Sixes) then Result := MoreSixes
  else Result := SixStaysOnTop;
end;

function FollowsText(const Robot: TMarks): string;
begin
  case WhatIsFound(Robot) of
    Nothing: Result := 'This robot hand has not found out how to throw a six. It needs more practice.';
    MoreSixes: Result := 'This robot hand gets more sixes than chance, but the die still rolls over in many throws. More practice may help.';
    else Result := 'A fair die is fair only if it rolls. A hand that keeps it from rolling over decides which side comes up.';
  end;
end;

function SpinText(const Robot, Plain: TMarks): string;
begin
  if Plain.Sixes < Robot.Sixes - 0.05 * TESTS then Result := ' The spin helps: without it, there are fewer sixes.' else Result := '';
end;

procedure TellColumns();
begin
  WriteLn('                                                      six on top    distance');
  WriteLn('                                            sixes     all the way   from the mark');
end;

function TThrower.PageData(const G: TGenome; const Robot, Plain, Human: TMarks): string;
begin
  Load(G);
  Result := Format('{"title":%s,"problem":%s,"follows":%s,"net":%s,"rowLength":%d,"tests":{"throws":%d,"robot":{"sixes":%d,"kept":%d},"noSpin":{"sixes":%d},"human":{"sixes":%d}}}',
    [JsonText(TITLE), JsonText(PROBLEM), JsonText(FollowsText(Robot)), JsonNet(FNet), THROWS, TESTS, Robot.Sixes, Robot.Kept, Plain.Sixes, Human.Sixes]);
end;

procedure TellProblem(Rounds: integer);
begin
  WriteLn(TITLE);
  WriteLn(LineEnding, 'The problem');
  Say('  ', PROBLEM);
  WriteLn(LineEnding, Format('The practice (%d rounds, about %.0f minutes)', [Rounds, 2 + 0.08 * Rounds]));
  Say('  ', 'A robot hand throws a simulated fair die. The die must also stop near a mark, 20 to 55 cm away, so the hand cannot just put it down. ' +
    'A small neural network decides how the robot hand holds, throws and spins the die. It gets a reward for each six, and a higher one near the mark. Nobody tells it how to throw.');
  Say('  ', Format('Now and then the robot hand is tested with %d new throws. By chance, 16.7 %% are sixes. "All the way" means from the hand until the die lies still.', [TESTS]));
  if Rounds >= 200 then Say('  ', '"DiceAlwaysSix 1 100" practises only 100 rounds: half the time, but fewer sixes.');
  WriteLn;
  TellColumns();
end;

procedure TThrower.TellTest(const Mind, First: TGenome; const Robot, Plain, Human: TMarks);
begin
  WriteLn(LineEnding, 'The test');
  Say('  ', 'The human hand is as fast and spins as much, but holds any side up and spins any way.');
  WriteLn;
  TellColumns();
  TellMarks('human hand', Human);
  TellMarks('robot hand before practice', Test(First, RobotHand));
  TellMarks('robot hand after practice', Robot);
  TellMarks('... but with any side up in the hand', Test(Mind, AnySideUp));
  TellMarks('... but without spin', Plain);
  if WhatIsFound(Robot) = SixStaysOnTop then
  begin
    WriteLn;
    Say('  ', 'How the robot hand does it: it holds the six up and throws so that the die hardly ever rolls over.' + SpinText(Robot, Plain));
  end;
  WriteLn(LineEnding, 'One throw of the robot hand (0 degrees: the six looks straight up, 90: to the side)');
  ShowThrow(Mind);
  WriteLn(LineEnding, 'What follows');
  Say('  ', FollowsText(Robot));
end;

var
  Thrower: TThrower; Mind, First: TGenome; Seed, Rounds: integer; Began: TDateTime; Robot, Plain, Human: TMarks;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Seed := StrToIntDef(ParamStr(1), 1); Rounds := StrToIntDef(ParamStr(2), 200); Began := Now();
  Thrower := TThrower.Create();
  TellProblem(Rounds);
  Mind := Thrower.Evolve(Seed, Rounds, First);
  Robot := Thrower.Test(Mind, RobotHand); Plain := Thrower.Test(Mind, NoSpin); Human := Thrower.Test(Mind, HumanHand);
  Thrower.TellTest(Mind, First, Robot, Plain, Human);
  WriteLn(LineEnding, Format('This took %.1f minutes.', [(Now() - Began) * 24 * 60]));
  SavePage('DiceAlwaysSix.html', PageText(TITLE, 'diceView', Thrower.PageData(Mind, Robot, Plain, Human), 'exampleNet'));
  Thrower.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
