unit twistingcat;
(*
A falling cat of two halves with a waist that bends and twists, a small network that steers its muscles, the training by an
evolution strategy, and a slice of toast that slides off a table.
The example FallingCat of neural-api trains and tests one cat; CatVersusToast.lpr tests many and records the film.

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
interface
uses SysUtils, Math, neuralnetwork, neuralvolume, neuralthread;

const
  // Metres, kilograms, seconds, radians. Frame of a half: x along the spine towards the head, y left, z out of the back.
  GRAVITY = 9.81;
  TRUNK_MASS = 1.7; TRUNK_RADIUS = 0.055; TRUNK_LENGTH = 0.2;   // each half is a solid cylinder
  TRUNK_AT = 0.11;                               // its middle, from the waist
  LEGS_FRONT = 0.4; LEGS_REAR = 0.6;             // a pair: two knees and two paws, a quarter of the mass each
  LEGS_AT = 0.14; LEGS_APART = 0.03;             // along the spine, and left and right of it
  KNEE = 0.05; KNEE_REACH = 0.06;                // distance from the spine: tucked, and how much more when stretched
  PAW = 0.07; PAW_REACH = 0.2;
  TOAST_MASS = 0.04; TOAST_HIGH = 0.07;          // four corners, on the back of the front half
  TOAST_FROM = 0.06; TOAST_TO = 0.16; TOAST_WIDE = 0.05;

  // The pose: twist, bend (negative: the belly closes), side bend, front legs, rear legs (0 tucked, 1 stretched)
  JOINTS = 5;
  LOWEST: array[0..JOINTS - 1] of double = (-2.1, -1.4, -0.8, 0, 0);
  HIGHEST: array[0..JOINTS - 1] of double = (2.1, 0.5, 0.8, 1, 1);
  RELAXED: array[0..JOINTS - 1] of double = (0, 0, 0, 0.6, 0.6);
  MUSCLE = 24;                                   // 1/s: the pose follows the wished pose like a critically damped spring

  HZ = 60;                                       // the network decides 60 times a second
  TRAIN_SUBSTEPS = 2; TEST_SUBSTEPS = 16;        // Runge-Kutta steps per decision
  FALL = 1.2;                                    // seconds, 7.1 m
  TILT = 0.3;                                    // standard deviation of the random roll and pitch at the start

  INPUTS = 6 + 2 * JOINTS; HIDDEN = 16;
  WEIGHTS = (INPUTS + 1) * HIDDEN + (HIDDEN + 1) * JOINTS;
  PAIRS = 32; CLASS_SIZE = 8;                    // changes per generation, falls on which each is tried
  SIGMA = 0.1; RATE = 0.05; DECAY = 0.001;
  // The score of a fall. Its last part counts: up of both halves, the worse one once more, and straight with the legs out.
  // Fast muscles cost something all the time.
  COUNT_FROM = 0.7;                              // the last 30 %
  WORST = 0.5; BENT_COST = 0.1; LAND_LEGS = 0.8; WORK_COST = 0.002;
  LANDING = 30;                                  // degrees: landed when both halves point within this of straight down
  CHECKS = 300;                                  // falls on which the best of the late networks is chosen

type
  TVec = record X, Y, Z: double; end;
  TMat = array[0..2, 0..2] of double;
  TQuat = record W, X, Y, Z: double; end;
  TPose = array[0..JOINTS - 1] of double;
  TGenome = array[0..WEIGHTS - 1] of single;
  TPoints = array[0..23] of TVec;                // 0..9 front half, 10..19 rear half, 20..23 toast

  TFaller = record
    Q: TQuat;                                    // front half -> world
    Pose, Speed: TPose;
    Turn: TVec;                                  // angular velocity of the front half, in its own frame
  end;
  TCrowd = array of TFaller;

  // The network, for Count cats at once
  TBrain = class
  private
    FNet: TNNet;
    FIn: TNNetVolume;
    FCount: integer;
  public
    Wish: TNNetVolume;                           // of cat i: [JOINTS * i + j], -1 to 1
    constructor Create(ACount: integer);
    destructor Destroy(); override;
    procedure Load(const G: TGenome);
    procedure Think(const Crowd: TCrowd; const Side: array of double);        // Side: 1 cat, -1 toast (up and down swapped)
  end;

  TRule = (ruCat, ruToast, ruStiff, ruEqual, ruLoser);      // who has the muscles: the cat, the toast, nobody, both, whoever is losing

  // A crowd of falling cats with one brain, or two. The toast's brain is a copy of the cat's that gets "up" upside down: in free
  // fall no direction is special, so landing on the butter is the cat's own task turned over.
  TArena = class
  private
    FBrain: TBrain;
    FRule: TRule;
    FToast: boolean;
    FTarget: array of TPose;
  public
    Cats: TCrowd;
    Muscles: array of double;                    // 1 the cat, -1 the toast, 0 nobody or both
    Turns: array of double;                      // around the spine since the start, the mean of both halves
    Handovers: array of integer;
    constructor Create(const G: TGenome; Rule: TRule; Toast: boolean; ACount: integer);
    destructor Destroy(); override;
    procedure Start(const Crowd: TCrowd);
    procedure Drop(MeanRoll: double);            // all of them, each at a random tilt around this roll
    // Run() in pieces, for those who want to look closer, 60 times a second:
    procedure Plan();                            // the brains decide,
    procedure Act(H: double);                    // the bodies move for H seconds, until 1/60 s is over,
    procedure Decided();                         // and the winner lets go
    procedure Run(Seconds: double; Substeps: integer);
    function Landed(Side: double): integer;      // how many are with both halves within LANDING of Side's wish
  end;

  TAfterGeneration = procedure(Generation: integer; const G: TGenome) of object;

  TTraining = class
  private
    FThreads: TNeuralThreadList;
    FBrains: array of TBrain;
    FChange: array[0..PAIRS - 1] of TGenome;
    FScore: array[0..2 * PAIRS - 1] of double;
    FStart, FCheck: TCrowd;
    FSigma, FWorkCost: double;
    FTime: integer;
    FMean, FSquare: array[0..WEIGHTS - 1] of double;
    procedure Attempt(Index, ThreadNum: integer);
  public
    Best: TGenome;
    BestAt: integer;                             // the generation of the best network
    MeanScore: double;
    Falls: int64;
    Log: boolean;
    constructor Create(Seed, Threads: integer);
    destructor Destroy(); override;
    procedure Generation(Level, Sigma, LearningRate: double);
    procedure Run(Generations: integer; AfterGeneration: TAfterGeneration = nil);
  end;

function Up(const F: TFaller): TVec;                                 // "up" as the front half feels it; Z = 1: feet down
function UpRear(const F: TFaller): TVec;
function RearQ(const F: TFaller): TQuat;                             // rear half -> world
function RollOf(const UpSeen: TVec): double;                         // the angle around the spine, 0: feet down
procedure Drop(out F: TFaller; Roll, Pitch, Heading: double);        // relaxed and at rest. Roll 0: feet down
procedure RandomDrop(out F: TFaller; MeanRoll: double);
procedure SubMove(var F: TFaller; const Target: TPose; Toast: boolean; H: double);       // H seconds towards the wished pose
function Landed(const F: TFaller; Side: double): boolean;            // both halves, feet (Side = 1) or butter (-1)
function InWorld(const F: TFaller): TPoints;
function PointMass(i: integer; Toast: boolean): double;
// Angular momentum about the common centre of mass, from two sets of positions only
procedure Spin(const P0, P1: TPoints; H: double; Toast: boolean; out Front, Rear, Total: TVec);

type
  // A slice of toast on its way off a table, seen from the side. The edge of the table is at (0, TABLE), the floor at height 0.
  TToast = record
    X, Y, VX, VY: double;                        // its middle
    Angle, Turning: double;                      // 0: butter up; grows as the toast tips over the edge
    Overhang, Slide: double;                     // how far its middle is past the edge, along the toast
    Friction: double;
    OnTable, Slips, Down: boolean;
    Time: double;
  end;

const
  TABLE = 0.75; SLICE = 0.10; THICK = 0.012;     // a square slice
  TOAST_STEP = 1 / 9600;

// The toast lies flat, its middle is just past the edge, and it moves outwards with this speed.
function PushedToast(Speed, Friction, Height: double): TToast;
procedure Step(var T: TToast);                                      // TOAST_STEP seconds
function ButterDown(const T: TToast): boolean;

function Length(const V: TVec): double;
function Dot(const A, B: TVec): double;

implementation

function Vec(X, Y, Z: double): TVec; inline;
begin
  Result.X := X; Result.Y := Y; Result.Z := Z;
end;

function Add(const A, B: TVec): TVec; inline;
begin
  Result.X := A.X + B.X; Result.Y := A.Y + B.Y; Result.Z := A.Z + B.Z;
end;

function Along(const A, B: TVec; T: double): TVec; inline;
begin
  Result.X := A.X + T * B.X; Result.Y := A.Y + T * B.Y; Result.Z := A.Z + T * B.Z;
end;

function Cross(const A, B: TVec): TVec; inline;
begin
  Result.X := A.Y * B.Z - A.Z * B.Y; Result.Y := A.Z * B.X - A.X * B.Z; Result.Z := A.X * B.Y - A.Y * B.X;
end;

function Dot(const A, B: TVec): double;
begin
  Result := A.X * B.X + A.Y * B.Y + A.Z * B.Z;
end;

function Length(const V: TVec): double;
begin
  Result := Sqrt(Dot(V, V));
end;

function Turned(const M: TMat; const V: TVec): TVec; inline;
begin
  Result.X := M[0, 0] * V.X + M[0, 1] * V.Y + M[0, 2] * V.Z;
  Result.Y := M[1, 0] * V.X + M[1, 1] * V.Y + M[1, 2] * V.Z;
  Result.Z := M[2, 0] * V.X + M[2, 1] * V.Y + M[2, 2] * V.Z;
end;

function TurnedBack(const M: TMat; const V: TVec): TVec; inline;
begin
  Result.X := M[0, 0] * V.X + M[1, 0] * V.Y + M[2, 0] * V.Z;
  Result.Y := M[0, 1] * V.X + M[1, 1] * V.Y + M[2, 1] * V.Z;
  Result.Z := M[0, 2] * V.X + M[1, 2] * V.Y + M[2, 2] * V.Z;
end;

function Matrix(const Q: TQuat): TMat;
begin
  with Q do
  begin
    Result[0, 0] := 1 - 2 * (Y * Y + Z * Z); Result[0, 1] := 2 * (X * Y - W * Z); Result[0, 2] := 2 * (X * Z + W * Y);
    Result[1, 0] := 2 * (X * Y + W * Z); Result[1, 1] := 1 - 2 * (X * X + Z * Z); Result[1, 2] := 2 * (Y * Z - W * X);
    Result[2, 0] := 2 * (X * Z - W * Y); Result[2, 1] := 2 * (Y * Z + W * X); Result[2, 2] := 1 - 2 * (X * X + Y * Y);
  end;
end;

// The waist: half of each bend, all of the twist, the other half of each bend. M: rear half -> front half.
// Turn: the rear half's angular velocity in the front half's frame.
procedure Waist(const P, V: TPose; out M: TMat; out Turn: TVec);
var ST, CT, SB, CB, SS, CS, HB, HS: double; A, B: TMat; i, j: integer; U: TVec;
begin
  SinCos(P[0], ST, CT); SinCos(P[1] / 2, SB, CB); SinCos(P[2] / 2, SS, CS);
  // A = Ry(bend / 2) Rz(side / 2)
  A[0, 0] := CB * CS; A[0, 1] := -CB * SS; A[0, 2] := SB;
  A[1, 0] := SS; A[1, 1] := CS; A[1, 2] := 0;
  A[2, 0] := -SB * CS; A[2, 1] := SB * SS; A[2, 2] := CB;
  // B = Rx(twist) Rz(side / 2) Ry(bend / 2)
  B[0, 0] := CS * CB; B[0, 1] := -SS; B[0, 2] := CS * SB;
  B[1, 0] := CT * SS * CB + ST * SB; B[1, 1] := CT * CS; B[1, 2] := CT * SS * SB - ST * CB;
  B[2, 0] := ST * SS * CB - CT * SB; B[2, 1] := ST * CS; B[2, 2] := ST * SS * SB + CT * CB;
  for i := 0 to 2 do for j := 0 to 2 do M[i, j] := A[i, 0] * B[0, j] + A[i, 1] * B[1, j] + A[i, 2] * B[2, j];
  HB := V[1] / 2; HS := V[2] / 2;
  U := Vec(V[0] - SS * HB, CT * CS * HB - ST * HS, ST * CS * HB + CT * HS);     // twist, and what lies behind it, in A's frame
  U := Turned(A, U);
  Turn.X := U.X + SB * HS; Turn.Y := U.Y + HB; Turn.Z := U.Z + CB * HS;
end;

type
  THalf = record
    Mass, SX, SZ: double;                        // mass, first moments
    XX, YY, ZZ, XZ: double;                      // second moments
    Push: double;                                // momentum of the moving legs, along z
  end;

function Half(Sign, Reach, ReachSpeed: double; Toast: boolean): THalf;
var K, F, Legs: double;
begin
  if Sign > 0 then Legs := LEGS_FRONT else Legs := LEGS_REAR;
  K := -(KNEE + KNEE_REACH * Reach); F := -(PAW + PAW_REACH * Reach);
  Result.Mass := TRUNK_MASS + Legs;
  Result.SX := Sign * (TRUNK_MASS * TRUNK_AT + Legs * LEGS_AT);
  Result.SZ := Legs * (K + F) / 2;
  Result.XX := TRUNK_MASS * (Sqr(TRUNK_AT) + Sqr(TRUNK_LENGTH) / 12) + Legs * Sqr(LEGS_AT);
  Result.YY := TRUNK_MASS * Sqr(TRUNK_RADIUS) / 4 + Legs * Sqr(LEGS_APART);
  Result.ZZ := TRUNK_MASS * Sqr(TRUNK_RADIUS) / 4 + Legs * (K * K + F * F) / 2;
  Result.XZ := Sign * LEGS_AT * Result.SZ;
  Result.Push := -Legs * (KNEE_REACH + PAW_REACH) / 2 * ReachSpeed;
  if Toast then
  begin
    Result.Mass := Result.Mass + TOAST_MASS;
    Result.SX := Result.SX + TOAST_MASS * (TOAST_FROM + TOAST_TO) / 2;
    Result.SZ := Result.SZ + TOAST_MASS * TOAST_HIGH;
    Result.XX := Result.XX + TOAST_MASS * (Sqr(TOAST_FROM) + Sqr(TOAST_TO)) / 2;
    Result.YY := Result.YY + TOAST_MASS * Sqr(TOAST_WIDE);
    Result.ZZ := Result.ZZ + TOAST_MASS * Sqr(TOAST_HIGH);
    Result.XZ := Result.XZ + TOAST_MASS * (TOAST_FROM + TOAST_TO) / 2 * TOAST_HIGH;
  end;
end;

// Second moments D times a vector, as an inertia: (trace D) v - D v
function Inertia(const D: TMat; const V: TVec): TVec; inline;
begin
  Result := Along(Vec(0, 0, 0), V, D[0, 0] + D[1, 1] + D[2, 2]);
  Result := Along(Result, Turned(D, V), -1);
end;

function Solve(const M: TMat; const B: TVec): TVec;                  // symmetric 3 x 3, by cofactors
var C00, C01, C02, D: double;
begin
  C00 := M[1, 1] * M[2, 2] - M[1, 2] * M[1, 2]; C01 := M[0, 2] * M[1, 2] - M[0, 1] * M[2, 2]; C02 := M[0, 1] * M[1, 2] - M[0, 2] * M[1, 1];
  D := 1 / (M[0, 0] * C00 + M[0, 1] * C01 + M[0, 2] * C02);
  Result.X := D * (C00 * B.X + C01 * B.Y + C02 * B.Z);
  Result.Y := D * (C01 * B.X + (M[0, 0] * M[2, 2] - Sqr(M[0, 2])) * B.Y + (M[0, 1] * M[0, 2] - M[0, 0] * M[1, 2]) * B.Z);
  Result.Z := D * (C02 * B.X + (M[0, 1] * M[0, 2] - M[0, 0] * M[1, 2]) * B.Y + (M[0, 0] * M[1, 1] - Sqr(M[0, 1])) * B.Z);
end;

// The heart of it: how the front half has to turn so that the angular momentum of the whole cat stays zero.
function Turning(const P, V: TPose; Toast: boolean): TVec;
var F, R: THalf; M, D: TMat; W, C, S, L, Push: TVec; i, j: integer; Mass, Trace: double; Moment: array[0..2] of double; I3: TMat;
begin
  Waist(P, V, M, W);
  F := Half(1, P[3], V[3], Toast); R := Half(-1, P[4], V[4], false);
  for i := 0 to 2 do                                                  // the rear half's second moments in the front half's frame
  begin
    Moment[0] := M[i, 0] * R.XX + M[i, 2] * R.XZ; Moment[1] := M[i, 1] * R.YY; Moment[2] := M[i, 0] * R.XZ + M[i, 2] * R.ZZ;
    for j := 0 to 2 do D[i, j] := Moment[0] * M[j, 0] + Moment[1] * M[j, 1] + Moment[2] * M[j, 2];
  end;
  S := Turned(M, Vec(R.SX, 0, R.SZ));
  Mass := F.Mass + R.Mass;
  C := Vec((F.SX + S.X) / Mass, S.Y / Mass, (F.SZ + S.Z) / Mass);     // the centre of mass, from the waist
  Push := Add(Cross(W, S), Turned(M, Vec(0, 0, R.Push))); Push.Z := Push.Z + F.Push;
  L := Add(Inertia(D, W), Turned(M, Vec(0, LEGS_AT * R.Push, 0)));    // r x p of the legs: (0, -x p, 0), x = -LEGS_AT
  L.Y := L.Y - LEGS_AT * F.Push;
  L := Along(L, Cross(C, Push), -1);
  D[0, 0] := D[0, 0] + F.XX - Mass * C.X * C.X; D[1, 1] := D[1, 1] + F.YY - Mass * C.Y * C.Y; D[2, 2] := D[2, 2] + F.ZZ - Mass * C.Z * C.Z;
  D[0, 1] := D[0, 1] - Mass * C.X * C.Y; D[1, 2] := D[1, 2] - Mass * C.Y * C.Z; D[0, 2] := D[0, 2] + F.XZ - Mass * C.X * C.Z;
  Trace := D[0, 0] + D[1, 1] + D[2, 2];
  I3[0, 0] := Trace - D[0, 0]; I3[1, 1] := Trace - D[1, 1]; I3[2, 2] := Trace - D[2, 2];
  I3[0, 1] := -D[0, 1]; I3[1, 2] := -D[1, 2]; I3[0, 2] := -D[0, 2];
  Result := Solve(I3, Vec(-L.X, -L.Y, -L.Z));
end;

function Slope(const Q: TQuat; const W: TVec): TQuat; inline;        // half of Q times W
begin
  Result.W := -0.5 * (Q.X * W.X + Q.Y * W.Y + Q.Z * W.Z);
  Result.X := 0.5 * (Q.W * W.X + Q.Y * W.Z - Q.Z * W.Y);
  Result.Y := 0.5 * (Q.W * W.Y + Q.Z * W.X - Q.X * W.Z);
  Result.Z := 0.5 * (Q.W * W.Z + Q.X * W.Y - Q.Y * W.X);
end;

function Ahead(const Q, D: TQuat; T: double): TQuat; inline;
begin
  Result.W := Q.W + T * D.W; Result.X := Q.X + T * D.X; Result.Y := Q.Y + T * D.Y; Result.Z := Q.Z + T * D.Z;
end;

// H seconds: the pose exactly (a spring with constant target), the orientation by Runge-Kutta, 4th order
procedure SubMove(var F: TFaller; const Target: TPose; Toast: boolean; H: double);
var P, V: TPose; W: TVec; K1, K2, K3, K4: TQuat; Size: double;

  procedure Muscles(T: double);
  var j: integer; E, A, B: double;
  begin
    E := Exp(-MUSCLE * T);
    for j := 0 to JOINTS - 1 do
    begin
      A := F.Pose[j] - Target[j]; B := F.Speed[j] + MUSCLE * A;
      P[j] := Target[j] + (A + B * T) * E; V[j] := (B - MUSCLE * (A + B * T)) * E;
    end;
  end;

begin
  P := F.Pose; V := F.Speed;
  Muscles(H / 2); W := Turning(P, V, Toast);
  K1 := Slope(F.Q, F.Turn); K2 := Slope(Ahead(F.Q, K1, H / 2), W); K3 := Slope(Ahead(F.Q, K2, H / 2), W);
  Muscles(H); F.Pose := P; F.Speed := V; F.Turn := Turning(P, V, Toast);
  K4 := Slope(Ahead(F.Q, K3, H), F.Turn);
  F.Q.W := F.Q.W + H / 6 * (K1.W + 2 * K2.W + 2 * K3.W + K4.W); F.Q.X := F.Q.X + H / 6 * (K1.X + 2 * K2.X + 2 * K3.X + K4.X);
  F.Q.Y := F.Q.Y + H / 6 * (K1.Y + 2 * K2.Y + 2 * K3.Y + K4.Y); F.Q.Z := F.Q.Z + H / 6 * (K1.Z + 2 * K2.Z + 2 * K3.Z + K4.Z);
  Size := 1 / Sqrt(Sqr(F.Q.W) + Sqr(F.Q.X) + Sqr(F.Q.Y) + Sqr(F.Q.Z));
  F.Q.W := F.Q.W * Size; F.Q.X := F.Q.X * Size; F.Q.Y := F.Q.Y * Size; F.Q.Z := F.Q.Z * Size;
end;

// The pose that a network wishes for a cat of its crowd
function Target(Wish: TNNetVolume; Cat: integer): TPose;
var j: integer;
begin
  for j := 0 to JOINTS - 1 do Result[j] := (LOWEST[j] + HIGHEST[j]) / 2 + Wish.FData[JOINTS * Cat + j] * (HIGHEST[j] - LOWEST[j]) / 2;
end;

function Up(const F: TFaller): TVec;
begin
  with F.Q do begin Result.X := 2 * (X * Z - W * Y); Result.Y := 2 * (Y * Z + W * X); Result.Z := 1 - 2 * (X * X + Y * Y); end;
end;

function UpRear(const F: TFaller): TVec;
var M: TMat; W: TVec;
begin
  Waist(F.Pose, F.Speed, M, W);
  Result := TurnedBack(M, Up(F));
end;

function RollOf(const UpSeen: TVec): double;
begin
  Result := ArcTan2(UpSeen.Y, UpSeen.Z);
end;

function Product(const A: TQuat; Angle: double; Axis: integer): TQuat;                      // A, then a turn around x, y or z
var S, C: double; B: TVec;
begin
  SinCos(Angle / 2, S, C);
  B := Vec(S * Ord(Axis = 0), S * Ord(Axis = 1), S * Ord(Axis = 2));
  Result.W := A.W * C - A.X * B.X - A.Y * B.Y - A.Z * B.Z;
  Result.X := A.W * B.X + A.X * C + A.Y * B.Z - A.Z * B.Y;
  Result.Y := A.W * B.Y + A.Y * C + A.Z * B.X - A.X * B.Z;
  Result.Z := A.W * B.Z + A.Z * C + A.X * B.Y - A.Y * B.X;
end;

function RearQ(const F: TFaller): TQuat;
begin
  Result := Product(Product(Product(Product(Product(F.Q, F.Pose[1] / 2, 1), F.Pose[2] / 2, 2), F.Pose[0], 0), F.Pose[2] / 2, 2), F.Pose[1] / 2, 1);
end;

procedure Drop(out F: TFaller; Roll, Pitch, Heading: double);
var SR, CR, SP, CP, SH, CH: double; j: integer;
begin
  SinCos(Roll / 2, SR, CR); SinCos(Pitch / 2, SP, CP); SinCos(Heading / 2, SH, CH);
  F.Q.W := CH * CP * CR + SH * SP * SR; F.Q.X := CH * CP * SR - SH * SP * CR;
  F.Q.Y := CH * SP * CR + SH * CP * SR; F.Q.Z := SH * CP * CR - CH * SP * SR;
  for j := 0 to JOINTS - 1 do begin F.Pose[j] := RELAXED[j]; F.Speed[j] := 0; end;
  F.Turn := Vec(0, 0, 0);
end;

procedure RandomDrop(out F: TFaller; MeanRoll: double);
begin
  Drop(F, MeanRoll + RandG(0, TILT), RandG(0, TILT), 2 * Pi * Random);
end;

function Landed(const F: TFaller; Side: double): boolean;
begin
  Result := Min(Side * Up(F).Z, Side * UpRear(F).Z) > Cos(LANDING * Pi / 180);
end;

function PointMass(i: integer; Toast: boolean): double;
begin
  if i >= 20 then Result := IfThen(Toast, TOAST_MASS / 4, 0)
  else if i mod 10 < 6 then Result := TRUNK_MASS / 6
  else if i < 10 then Result := LEGS_FRONT / 4
  else Result := LEGS_REAR / 4;
end;

// The same body as 24 points: six points have the moments of a solid cylinder. The waist is at the origin.
function InWorld(const F: TFaller): TPoints;
var h, i: integer; M, R: TMat; W, V: TVec; Sign, Reach: double;
begin
  R := Matrix(F.Q); Waist(F.Pose, F.Speed, M, W);
  for h := 0 to 1 do
  begin
    Sign := 1 - 2 * h; Reach := F.Pose[3 + h];
    for i := 0 to 9 do
    begin
      if i < 6 then
        V := Vec(Sign * TRUNK_AT + (2 * (i div 3) - 1) * TRUNK_LENGTH / Sqrt(12), TRUNK_RADIUS / Sqrt(2) * Cos(2 * Pi * i / 3), TRUNK_RADIUS / Sqrt(2) * Sin(2 * Pi * i / 3))
      else if i < 8 then V := Vec(Sign * LEGS_AT, (2 * i - 13) * LEGS_APART, -(KNEE + KNEE_REACH * Reach))
      else V := Vec(Sign * LEGS_AT, (2 * i - 17) * LEGS_APART, -(PAW + PAW_REACH * Reach));
      if h = 1 then V := Turned(M, V);
      Result[10 * h + i] := Turned(R, V);
    end;
  end;
  for i := 0 to 3 do
    Result[20 + i] := Turned(R, Vec(IfThen(i < 2, TOAST_FROM, TOAST_TO), IfThen(Odd(i), TOAST_WIDE, -TOAST_WIDE), TOAST_HIGH));
end;

procedure Spin(const P0, P1: TPoints; H: double; Toast: boolean; out Front, Rear, Total: TVec);
var i: integer; C0, C1, L: TVec; Mass, M: double;
begin
  C0 := Vec(0, 0, 0); C1 := C0; Front := C0; Rear := C0; Mass := 0;
  for i := 0 to High(P0) do
  begin
    M := PointMass(i, Toast); Mass := Mass + M; C0 := Along(C0, P0[i], M); C1 := Along(C1, P1[i], M);
  end;
  for i := 0 to High(P0) do
  begin
    L := Cross(Along(Along(P0[i], P1[i], 1), Add(C0, C1), -1 / Mass), Along(Along(P1[i], P0[i], -1), Along(C1, C0, -1), -1 / Mass));
    M := PointMass(i, Toast) / (2 * H);
    if (i < 10) or (i >= 20) then Front := Along(Front, L, M) else Rear := Along(Rear, L, M);
  end;
  Total := Add(Front, Rear);
end;

constructor TBrain.Create(ACount: integer);
begin
  inherited Create();
  FCount := ACount;
  FNet := TNNet.Create();
  FNet.AddLayer(TNNetInput.Create(FCount, 1, INPUTS));
  FNet.AddLayer(TNNetConvolution.Create(HIDDEN, 1, 0, 1));           // hyperbolic tangent
  FNet.AddLayer(TNNetConvolution.Create(JOINTS, 1, 0, 1));
  FIn := TNNetVolume.Create(FCount, 1, INPUTS);
  Wish := FNet.GetLastLayer().Output;
end;

destructor TBrain.Destroy();
begin
  FIn.Free; FNet.Free;
  inherited Destroy();
end;

procedure TBrain.Load(const G: TGenome);
var l, n, i, k: integer;
begin
  k := 0;
  for l := 1 to 2 do
  begin
    for n := 0 to FNet.Layers[l].Neurons.Count - 1 do with FNet.Layers[l].Neurons[n] do
    begin
      for i := 0 to Weights.Size - 1 do begin Weights.FData[i] := G[k]; Inc(k); end;
      BiasWeight := G[k]; Inc(k);
    end;
    FNet.Layers[l].FlushWeightCache();
  end;
end;

procedure TBrain.Think(const Crowd: TCrowd; const Side: array of double);
var i, j, k: integer; F, R: TVec; Size: double;
begin
  k := 0;
  for i := 0 to FCount - 1 do
  begin
    F := Up(Crowd[i]); R := UpRear(Crowd[i]);
    FIn.FData[k] := Side[i] * F.X; FIn.FData[k + 1] := Side[i] * F.Y; FIn.FData[k + 2] := Side[i] * F.Z;
    FIn.FData[k + 3] := Side[i] * R.X; FIn.FData[k + 4] := Side[i] * R.Y; FIn.FData[k + 5] := Side[i] * R.Z;
    for j := 0 to JOINTS - 1 do
    begin
      Size := Max(HIGHEST[j], -LOWEST[j]);
      FIn.FData[k + 6 + j] := Crowd[i].Pose[j] / Size; FIn.FData[k + 6 + JOINTS + j] := Crowd[i].Speed[j] / (Size * MUSCLE / 2);
    end;
    Inc(k, INPUTS);
  end;
  FNet.Compute(FIn);
end;

constructor TArena.Create(const G: TGenome; Rule: TRule; Toast: boolean; ACount: integer);
begin
  inherited Create();
  FRule := Rule; FToast := Toast;
  FBrain := TBrain.Create(ACount); FBrain.Load(G);
  SetLength(Cats, ACount); SetLength(FTarget, ACount); SetLength(Muscles, ACount); SetLength(Turns, ACount); SetLength(Handovers, ACount);
end;

destructor TArena.Destroy();
begin
  FBrain.Free;
  inherited Destroy();
end;

procedure TArena.Start(const Crowd: TCrowd);
var i: integer;
begin
  for i := 0 to High(Cats) do
  begin
    Cats[i] := Crowd[i]; FTarget[i] := Cats[i].Pose; Turns[i] := 0; Handovers[i] := 0;
    case FRule of
      ruCat: Muscles[i] := 1;
      ruToast: Muscles[i] := -1;
      ruLoser: if Up(Cats[i]).Z > 0 then Muscles[i] := -1 else Muscles[i] := 1;
      else Muscles[i] := 0;
    end;
  end;
end;

procedure TArena.Drop(MeanRoll: double);
var i: integer; Crowd: TCrowd;
begin
  SetLength(Crowd, System.Length(Cats));
  for i := 0 to High(Crowd) do RandomDrop(Crowd[i], MeanRoll);
  Start(Crowd);
end;

procedure TArena.Plan();
var i: integer; Side, First: array of double;
begin
  if FRule = ruStiff then exit;
  if FRule = ruEqual then
  begin                                          // both wishes added, each muscle at most at its full strength
    SetLength(Side, System.Length(Cats)); SetLength(First, FBrain.Wish.Size);
    for i := 0 to High(Side) do Side[i] := 1;
    FBrain.Think(Cats, Side);
    for i := 0 to High(First) do First[i] := FBrain.Wish.FData[i];
    for i := 0 to High(Side) do Side[i] := -1;
    FBrain.Think(Cats, Side);
    for i := 0 to High(First) do FBrain.Wish.FData[i] := EnsureRange(FBrain.Wish.FData[i] + First[i], -1, 1);
  end
  else FBrain.Think(Cats, Muscles);
  for i := 0 to High(Cats) do FTarget[i] := Target(FBrain.Wish, i);
end;

procedure TArena.Act(H: double);
var i: integer; F0, R0: double;

  function Change(Angle: double): double;
  begin
    Result := (Angle - 2 * Pi * Round(Angle / (2 * Pi))) / (2 * Pi);
  end;

begin
  for i := 0 to High(Cats) do
  begin
    F0 := RollOf(Up(Cats[i])); R0 := RollOf(UpRear(Cats[i]));
    SubMove(Cats[i], FTarget[i], FToast, H);
    Turns[i] := Turns[i] + (Change(RollOf(Up(Cats[i])) - F0) + Change(RollOf(UpRear(Cats[i])) - R0)) / 2;
  end;
end;

procedure TArena.Decided();
var i: integer;
begin
  if FRule = ruLoser then for i := 0 to High(Cats) do if twistingcat.Landed(Cats[i], Muscles[i]) then
  begin
    Muscles[i] := -Muscles[i]; Inc(Handovers[i]);
  end;
end;

procedure TArena.Run(Seconds: double; Substeps: integer);
var d, s: integer;
begin
  for d := 1 to Round(Seconds * HZ) do
  begin
    Plan();
    for s := 1 to Substeps do Act(1 / (HZ * Substeps));
    Decided();
  end;
end;

function TArena.Landed(Side: double): integer;
var i: integer;
begin
  Result := 0;
  for i := 0 to High(Cats) do Inc(Result, Ord(twistingcat.Landed(Cats[i], Side)));
end;

constructor TTraining.Create(Seed, Threads: integer);
var i: integer;
begin
  inherited Create();
  RandSeed := Seed;
  FThreads := TNeuralThreadList.Create(Threads);
  SetLength(FBrains, Threads);
  for i := 0 to High(FBrains) do FBrains[i] := TBrain.Create(CLASS_SIZE);
  RandSeed := Seed;                              // again, so that the number of threads changes nothing
  for i := 0 to WEIGHTS - 1 do Best[i] := RandG(0, 0.3);
  SetLength(FStart, CLASS_SIZE); SetLength(FCheck, CHECKS);
  for i := 0 to CHECKS - 1 do RandomDrop(FCheck[i], Pi);
  Log := true;
end;

destructor TTraining.Destroy();
var i: integer;
begin
  FThreads.Free;
  for i := 0 to High(FBrains) do FBrains[i].Free;
  inherited Destroy();
end;

function ScoreFalls(Brain: TBrain; Crowd: TCrowd; WorkCost: double): double;
var i, s, j, k, Steps, First: integer; A, B, Work, Bent, Reward: double; Side: array of double; T: TPose;
begin
  Steps := Round(FALL * HZ); First := Round(COUNT_FROM * Steps); Result := 0; SetLength(Side, System.Length(Crowd));
  for i := 0 to High(Side) do Side[i] := 1;
  for s := 1 to Steps do
  begin
    Brain.Think(Crowd, Side);
    for i := 0 to High(Crowd) do
    begin
      T := Target(Brain.Wish, i);
      for k := 1 to TRAIN_SUBSTEPS do SubMove(Crowd[i], T, false, 1 / (HZ * TRAIN_SUBSTEPS));
      Work := 0; for j := 0 to JOINTS - 1 do Work := Work + Sqr(Crowd[i].Speed[j]);
      Reward := -WorkCost * Work / Steps;
      if s > First then
      begin
        A := Up(Crowd[i]).Z; B := UpRear(Crowd[i]).Z;
        Bent := Sqr(Crowd[i].Pose[0]) + Sqr(Crowd[i].Pose[1]) + Sqr(Crowd[i].Pose[2]) + Sqr(Crowd[i].Pose[3] - LAND_LEGS) + Sqr(Crowd[i].Pose[4] - LAND_LEGS);
        Reward := Reward + ((A + B) / 2 + WORST * Min(A, B) - BENT_COST * Bent) / (Steps - First);
      end;
      Result := Result + Reward / System.Length(Crowd);
    end;
  end;
end;

procedure TTraining.Attempt(Index, ThreadNum: integer);
var k, i: integer; G: TGenome; Sign: double;
begin
  for k := 0 to High(FScore) do if k mod FThreads.Count = Index then
  begin
    Sign := 1 - 2 * (k mod 2);
    for i := 0 to WEIGHTS - 1 do G[i] := Best[i] + Sign * FSigma * FChange[k div 2][i];
    FBrains[Index].Load(G);
    FScore[k] := ScoreFalls(FBrains[Index], Copy(FStart), FWorkCost);
  end;
end;

// One generation. Level 0 to 1: how far from "feet down" the falls begin, up to upside down. They are always tipped to the same
// side, so the cat learns to turn one way round.
procedure TTraining.Generation(Level, Sigma, LearningRate: double);
var i, k, Rank: integer; g: double; Gradient: array[0..WEIGHTS - 1] of double; Order: array[0..2 * PAIRS - 1] of integer;
begin
  for i := 0 to CLASS_SIZE - 1 do
    if Odd(i) then RandomDrop(FStart[i], Level * Pi) else RandomDrop(FStart[i], Level * Pi * Random);
  for k := 0 to PAIRS - 1 do for i := 0 to WEIGHTS - 1 do FChange[k][i] := RandG(0, 1);
  FSigma := Sigma;
  FThreads.StartProc(@Attempt);
  Inc(Falls, 2 * PAIRS * CLASS_SIZE);
  MeanScore := 0; FillChar(Gradient, SizeOf(Gradient), 0);
  for k := 0 to High(FScore) do MeanScore := MeanScore + FScore[k] / System.Length(FScore);
  for k := 0 to High(FScore) do
  begin
    Rank := 0; for i := 0 to High(FScore) do if (FScore[i] < FScore[k]) or ((FScore[i] = FScore[k]) and (i < k)) then Inc(Rank);
    g := (Rank / High(FScore) - 0.5) * (1 - 2 * (k mod 2)) / System.Length(FScore) / FSigma;
    for i := 0 to WEIGHTS - 1 do Gradient[i] := Gradient[i] + g * FChange[k div 2][i];
  end;
  Inc(FTime);
  for i := 0 to WEIGHTS - 1 do                   // Adam
  begin
    g := Gradient[i] - DECAY * Best[i];
    FMean[i] := 0.9 * FMean[i] + 0.1 * g; FSquare[i] := 0.99 * FSquare[i] + 0.01 * g * g;
    Best[i] := Best[i] + LearningRate * FMean[i] / (1 - Power(0.9, FTime)) / (Sqrt(FSquare[i] / (1 - Power(0.99, FTime))) + 1e-8);
  end;
end;

procedure TTraining.Run(Generations: integer; AfterGeneration: TAfterGeneration);
var g: integer; Done, Level, Score, BestScore: double; Champion: TGenome; T0: QWord; Arena: TArena;
begin
  T0 := GetTickCount64(); BestScore := -1e9; Champion := Best; Arena := TArena.Create(Best, ruCat, false, CHECKS);
  for g := 1 to Generations do
  begin
    Done := g / Generations; Level := Min(1, Done / 0.5); FWorkCost := WORK_COST * EnsureRange((Done - 0.4) / 0.4, 0.1, 1);
    Generation(Level, SIGMA * (1 - 0.6 * Done), RATE * (1 - 0.8 * Done));
    if AfterGeneration <> nil then AfterGeneration(g, Best);
    if (g = Generations) or (Done > 0.8) and (g mod 10 = 0) then
    begin
      Arena.FBrain.Load(Best); Score := ScoreFalls(Arena.FBrain, Copy(FCheck), WORK_COST);
      if Score > BestScore then begin BestScore := Score; Champion := Best; BestAt := g; end;
    end;
    if Log and ((g = Generations) or (g mod 100 = 0)) then
    begin
      Arena.FBrain.Load(Best); Arena.Start(FCheck); Arena.Run(FALL, TRAIN_SUBSTEPS);
      WriteLn('generation', g:5, '  falls begin', Level * 180:5:0, ' degrees from the feet  score', MeanScore:6:2, '  from upside down on the feet', Arena.Landed(1):4, ' of ', CHECKS, (GetTickCount64() - T0) / 1000:5:0, ' s');
      Flush(Output);
    end;
  end;
  Best := Champion;
  Arena.Free;
end;

function PushedToast(Speed, Friction, Height: double): TToast;
begin
  Result := Default(TToast);
  Result.Friction := Friction; Result.Slide := Speed; Result.Overhang := 0.0005; Result.OnTable := true; Result.Slips := Speed > 0;
  Result.X := Result.Overhang; Result.Y := Height + THICK / 2; Result.VX := Speed;
end;

// Per kilogram. The edge carries the toast with a force Normal across it and Along along it, at most Friction * Normal.
procedure Step(var T: TToast);
const Inertia = (SLICE * SLICE + THICK * THICK) / 12; K = THICK / 2;
var S, C, Edge, Normal, Force, Spin, Rub: double;
begin
  SinCos(T.Angle, S, C); Normal := 0; Spin := 0;
  T.Time := T.Time + TOAST_STEP;
  if T.OnTable then
  begin
    Edge := T.Y + T.Overhang * S - K * C;                             // the height of the table
    if not T.Slips then
    begin
      Spin := GRAVITY * (T.Overhang * C + K * S) / (Inertia + Sqr(T.Overhang) + K * K);
      Normal := GRAVITY * C - T.Overhang * Spin - K * Sqr(T.Turning);
      Force := K * Spin - T.Overhang * Sqr(T.Turning) - GRAVITY * S;
      T.Slips := Abs(Force) > T.Friction * Normal;
    end;
    if T.Slips then
    begin
      Rub := T.Friction; if T.Slide < 0 then Rub := -Rub;
      Spin := (T.Overhang + K * Rub) * (GRAVITY * C - 2 * T.Slide * T.Turning - K * Sqr(T.Turning)) / (Inertia + T.Overhang * (T.Overhang + K * Rub));
      Normal := GRAVITY * C - T.Overhang * Spin - 2 * T.Slide * T.Turning - K * Sqr(T.Turning);
      T.Slide := T.Slide + TOAST_STEP * (GRAVITY * S - Rub * Normal - K * Spin + T.Overhang * Sqr(T.Turning));
      if T.Slide <= 0 then begin T.Slide := 0; T.Slips := false; end;
    end;
    T.Turning := T.Turning + TOAST_STEP * Spin; T.Angle := T.Angle + TOAST_STEP * T.Turning; T.Overhang := T.Overhang + TOAST_STEP * T.Slide;
    SinCos(T.Angle, S, C);
    T.VX := (T.Slide + K * T.Turning) * C - T.Overhang * T.Turning * S; T.VY := -(T.Slide + K * T.Turning) * S - T.Overhang * T.Turning * C;
    T.X := T.Overhang * C + K * S; T.Y := Edge - T.Overhang * S + K * C;
    T.OnTable := (Normal > 0) and (T.Overhang < SLICE / 2);
  end
  else
  begin
    T.VY := T.VY - TOAST_STEP * GRAVITY;
    T.X := T.X + TOAST_STEP * T.VX; T.Y := T.Y + TOAST_STEP * T.VY; T.Angle := T.Angle + TOAST_STEP * T.Turning;
  end;
  T.Down := T.Y <= SLICE / 2 * Abs(Sin(T.Angle)) + K * Abs(Cos(T.Angle));
end;

function ButterDown(const T: TToast): boolean;
begin
  Result := Cos(T.Angle) < 0;
end;

end.
