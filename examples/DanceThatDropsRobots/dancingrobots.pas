unit dancingrobots;
(*
Robots that copy a dancer: a flat simulation of the body with contact, the network that moves it, its training by an evolution
strategy, and the search for a dance that makes it fall.

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}{$POINTERMATH ON}
interface
uses Classes, SysUtils, Math, neuralnetwork, neuralvolume, neuralthread;

const
  GRAVITY = 9.81;
  HZ = 60;                                       // the network decides 60 times a second
  SUBSTEPS = 4;                                  // steps of the physics for each decision
  BEAT = HZ div 2;                               // 120 beats a minute
  BEATS = 8;                                     // a dance is 8 poses, one on each beat, again and again
  GLIDE = 0.36;                                   // s: so long before the beat the dancer leaves the last pose

  // The body, seen from the front: a foot plate, legs, torso with head, two arms with heavy hands. Metres and kilograms.
  FOOT_HALF = 0.10; ANKLE = 0.06; FOOT_MASS = 2.0;
  LEGS = 0.40; LEGS_MASS = 5.0;
  TORSO_MASS = 10.0; TORSO_AT = 0.20; SHOULDER_UP = 0.36; SHOULDER_OUT = 0.19;
  HEAD_MASS = 3.0; HEAD_AT = 0.58; HEAD_R = 0.15;
  ARM = 0.44; ARM_AT = 0.36; ARM_MASS = 2.6; HAND_R = 0.085;

  // The motors
  ANKLE_MAX = 26.0;                              // Nm, about what the foot plate can pass on to the floor
  STIFF: array[0..2] of double = (220, 45, 45); DAMP: array[0..2] of double = (14, 3.0, 3.0); STRONG: array[0..2] of double = (90, 32, 32);

  // A pose: how far the hip bends to the right, and how far each arm is lifted (0 down, 90 sideways, 180 up; below 0 in front of the body)
  LEAST: array[0..2] of double = (-0.4, -0.8, -0.8);
  MOST: array[0..2] of double = (0.4, 2.95, 2.95);
  REST: array[0..2] of double = (0, 0.3, 0.3);

  INPUTS = 13; HIDDEN = 20; OUTPUTS = 4;
  WEIGHTS = (INPUTS + 1) * HIDDEN + (HIDDEN + 1) * HIDDEN + (HIDDEN + 1) * OUTPUTS;

  PAIRS = 40; CLASS_SIZE = 16;                   // changes per generation, dances on which each is tried
  SIGMA = 0.05; LEARNING_RATE = 0.03; DECAY = 0.0005;

  ANKLE_STOP = 0.6;                              // radians: so far the ankle turns

  DOF = 7; CIRCLES = 10;

type
  TVec = array[0..DOF - 1] of double;
  TPose = array[0..2] of double;                 // hip, left arm, right arm (left and right in the picture)
  TDance = array[0..BEATS - 1] of TPose;
  TGenome = array[0..WEIGHTS - 1] of single;

  TRobot = record
    Q, V: TVec;                                  // the ankle x, y; the angles of foot, legs, torso, left arm, right arm from the upright, clockwise
    Power: TPose;                                // how strong its motors are, about 1
    Noise: double;                               // error of its senses, radians
    HeadOff: boolean;                            // the neck has broken; from then on the head has a motion of its own
    HeadQ, HeadV: array[0..2] of double;         // x, y, angle of a head that is off
    Push: array[0..CIRCLES, 0..1] of double;     // what the floor did in the last step, on each circle and on the loose head
    Touched: boolean;                            // it has touched a neighbour
    Fallen: boolean;                             // something other than the foot has touched the floor
    FallTime: integer;                           // in decisions, -1: not yet
  end;
  TRobots = array of TRobot;

  TBrain = class
  private
    FNet: TNNet;
    FIn: TNNetVolume;
    FCount: integer;
  public
    Wish: TNNetVolume;                           // of robot i: [4 * i] ankle, then hip, left arm, right arm
    constructor Create(ACount: integer);
    destructor Destroy(); override;
    procedure Load(const G: TGenome);
    procedure Save(out G: TGenome);
    // What robot i does now, when it sees Seen[i]
    procedure Think(const Robots: TRobots; const Seen: array of TPose);
  end;

// The dancer's pose after Step decisions, from the rest pose: one dance after the other, and the last one again and again
function Leader(const D: array of TDance; Step: integer): TPose;
function Vigour(const D: TDance): double;                    // mean square of the joints' speeds, (rad/s)^2
function RandomDance(Size: double): TDance;
// Differ 1: with small differences: the pose at the start (standard deviation 0.01 radian for the legs, 0.02 for the torso, 0.05 for the arms),
// the strength of each motor (3 %) and an error of 0.01 on everything the network is told, new at every decision
procedure StandStill(out R: TRobot; Differ: double);
// Long seconds for robots that stand beside each other at the places X (or for one robot alone). They touch the floor and each other
// with legs, torso and head; the arms pass in front of the neighbours. Neck: the blow, in m/s, at which a head comes off (0: never).
procedure Physics(var R: array of TRobot; const Torque: array of double; const Target: array of TPose; const X: array of double; Steps: integer; Neck: double; Long: double = 1 / HZ);
function Joints(const R: TRobot): TPose;                     // the robot's own pose
// How near it is to falling: where its weight is about to be (Hof's extrapolated centre of mass), 0 above the middle of the foot, 1 above its edge
function Unrest(const R: TRobot): double;
// One decision for all of them, each alone on its floor. Now is written down for those who fall; they are not moved any further.
procedure Dance(var Robots: TRobots; Brain: TBrain; const Seen: array of TPose; Now, Substeps: integer);

type
  PGenome = ^TGenome;

  TTraining = class
  private
    FThreads: TNeuralThreadList;
    FBrains: array of TBrain;
    FChange: array[0..PAIRS - 1] of TGenome;
    FScore: array[0..2 * PAIRS - 1] of double;
    FDances: array[0..CLASS_SIZE - 1] of TDance;
    FStart: TRobots;
    FSteps, FTime: integer;
    FMean, FSquare: array[0..WEIGHTS - 1] of double;
    procedure Attempt(Index, ThreadNum: integer);
  public
    Best: TGenome;
    MeanScore: double;
    constructor Create(Seed, Threads: integer);
    destructor Destroy(); override;
    // Level 0 to 1: how large and how long the dances are. Three quarters of a class are taken from Hard, if there are any.
    procedure Generation(Level, LearningRate: double; const Hard: array of TDance);
    // The whole school: Generations on random dances, from small and short ones to the full ones
    procedure Run(Generations: integer; const Name: string);
    // More lessons for a trained network: three quarters of them are hard dances, one after the other
    procedure Practise(Generations: integer; const Hard: array of TDance);
  end;

const
  TEST_LONG = 960;                               // decisions of a test: 16 s
  UNLIKE = 2;                                    // so much more than in the search the robots of a test differ from each other

type
  TTimes = array of integer;                     // when each robot fell, in decisions; -1: it did not

// Count robots, each alone; robot i sees dance i mod Length(Dances), once, after the dances of Before; then those of After, and the last one of all again
// and again.
// Gold: nil, or a network whose own body the robots watch instead of the perfect dancer. Blind: they see somebody who stands still.
function Falls(const Brain: TGenome; const Dances, Before, After: array of TDance; Count, Substeps: integer; Blind: boolean; Gold: PGenome; out Times: TTimes): integer;
// 41 rounds of 48 dances. The poses First to Last are free, the others stay as in Groove, and the vigour stays below Cap.
// Groove is danced once before and again afterwards. Whole: all poses are free, and the dance goes round and round.
// Gold: as in Falls; a dance in which the golden one falls itself is worth nothing.
procedure Search(const Brain: TGenome; const Groove: TDance; First, Last: integer; Whole: boolean; Cap: double; Gold: PGenome; Seed: integer; out Best: TDance; Log: TStringList);

implementation

const
  // Circles that touch the floor: the corners of the foot, the hips, the shoulders, the ankle, the head, the hands. Link: 2 foot, 3 legs, 4 torso, 5, 6 arms
  C_LINK: array[0..CIRCLES - 1] of integer = (2, 2, 4, 4, 4, 4, 3, 4, 5, 6);
  C_U: array[0..CIRCLES - 1] of double = (-FOOT_HALF, FOOT_HALF, -0.11, 0.11, -0.13, 0.13, 0, 0, 0, 0);
  C_W: array[0..CIRCLES - 1] of double = (-ANKLE, -ANKLE, 0.04, 0.04, 0.34, 0.34, 0.03, HEAD_AT, ARM, ARM);
  C_R: array[0..CIRCLES - 1] of double = (0, 0, 0.06, 0.06, 0.06, 0.06, 0.05, HEAD_R, HAND_R, HAND_R);
  // Circles that touch the neighbours; the last one is the head
  N_LINK: array[0..4] of integer = (3, 3, 4, 4, 4);
  N_W: array[0..4] of double = (0.10, 0.27, 0.10, 0.30, HEAD_AT);
  N_R: array[0..4] of double = (0.09, 0.09, 0.16, 0.16, HEAD_R);
  FOOT_I = FOOT_MASS * (4 * FOOT_HALF * FOOT_HALF + ANKLE * ANKLE) / 12;
  LEGS_I = LEGS_MASS * LEGS * LEGS / 12;
  TORSO_I = TORSO_MASS * (0.4 * 0.4 + 0.32 * 0.32) / 12;
  HEAD_I = 0.4 * HEAD_MASS * HEAD_R * HEAD_R;
  ARM_I = ARM_MASS * 0.014;
  FRICTION = 0.9; BOUNCE = 0.25;
  CROWD = 16;                                    // the most robots side by side

type
  TPoint = record X, Y: double; end;
  TFrame = record                                // the links' vectors and their derivatives by the angle
    S, C: array[2..6] of double;
  end;

function Vec(X, Y: double): TPoint; inline;
begin
  Result.X := X; Result.Y := Y;
end;

// The vector (U sideways, W along) of a link with sine S and cosine C, and its derivative by the angle
function Along(S, C, U, W: double): TPoint; inline;
begin
  Result.X := W * S + U * C; Result.Y := W * C - U * S;
end;

function Turned(const P: TPoint): TPoint; inline;
begin
  Result.X := P.Y; Result.Y := -P.X;
end;

function Dot(const A, B: TPoint): double; inline;
begin
  Result := A.X * B.X + A.Y * B.Y;
end;

function SideOf(X: double): double; inline;
begin
  if X < 0 then Result := -1 else Result := 1;
end;

function Ease(X: double): double; inline;
begin
  if X <= 0 then exit(0); if X >= 1 then exit(1);
  Result := X * X * X * (10 - 15 * X + 6 * X * X);
end;

function Leader(const D: array of TDance; Step: integer): TPose;
var B, J: integer; X: double; From, Into: TPose;

  function Pose(B: integer): TPose;
  begin
    Result := D[Min(B div BEATS, High(D))][B mod BEATS];
  end;

begin
  B := Step div BEAT; X := Ease(1 - (1 - Frac(Step / BEAT)) * (BEAT / HZ) / GLIDE);     // arrives on the beat
  if B = 0 then From := REST else From := Pose(B - 1);
  Into := Pose(B);
  for J := 0 to 2 do Result[J] := From[J] + X * (Into[J] - From[J]);
end;

function Vigour(const D: TDance): double;
var B, J: integer;
begin
  Result := 0;
  for B := 0 to BEATS - 1 do for J := 0 to 2 do Result := Result + Sqr(D[(B + 1) mod BEATS][J] - D[B][J]);
  Result := Result * (10 / 7) / GLIDE / (BEATS * BEAT / HZ);         // 10/7: the mean square speed of Ease
end;

function Mirrored(const P: TPose): TPose;
begin
  Result[0] := -P[0]; Result[1] := P[2]; Result[2] := P[1];
end;

// Half of the dances repeat their first four poses in the mirror, a quarter repeats them as they are, a quarter has eight different ones.
function RandomDance(Size: double): TDance;
var B, J, Kind: integer;
begin
  for B := 0 to BEATS - 1 do for J := 0 to 2 do
    Result[B][J] := REST[J] + Size * (LEAST[J] + Random * (MOST[J] - LEAST[J]) - REST[J]);
  Kind := Random(4);
  if Kind <= 1 then for B := 4 to 7 do Result[B] := Mirrored(Result[B - 4])
  else if Kind = 2 then for B := 4 to 7 do Result[B] := Result[B - 4];
end;

function Joints(const R: TRobot): TPose;
begin
  Result[0] := R.Q[4] - R.Q[3]; Result[1] := R.Q[5] - R.Q[4] - Pi; Result[2] := R.Q[4] + Pi - R.Q[6];
end;

function Unrest(const R: TRobot): double;
const ALL_MASS = FOOT_MASS + LEGS_MASS + TORSO_MASS + HEAD_MASS + 2 * ARM_MASS; ABOVE_HIP = TORSO_MASS + HEAD_MASS + 2 * ARM_MASS;
var X, V, Y: double;

  procedure Add(Link: integer; U, W: double);    // mass times the vector (U sideways, W along) of a link
  var S, C: double;
  begin
    SinCos(R.Q[Link], S, C);
    X := X + W * S + U * C; Y := Y + W * C - U * S; V := V + R.V[Link] * (W * C - U * S);
  end;

begin
  X := 0; Y := 0; V := 0;
  Add(2, 0, -FOOT_MASS * ANKLE / 2); Add(3, 0, LEGS_MASS * LEGS / 2 + ABOVE_HIP * LEGS);
  Add(4, 0, TORSO_MASS * TORSO_AT + HEAD_MASS * HEAD_AT + 2 * ARM_MASS * SHOULDER_UP); Add(5, 0, ARM_MASS * ARM_AT); Add(6, 0, ARM_MASS * ARM_AT);
  Result := Abs(X / ALL_MASS + (R.V[0] + V / ALL_MASS) * Sqrt(Max(0.1, R.Q[1] + Y / ALL_MASS) / GRAVITY)) / FOOT_HALF;
end;

procedure StandStill(out R: TRobot; Differ: double);
var J: integer;
begin
  FillChar(R, SizeOf(R), 0);
  R.FallTime := -1;
  R.Q[1] := ANKLE;
  R.Q[3] := Differ * RandG(0, 0.01); R.Q[4] := R.Q[3] + REST[0] + Differ * RandG(0, 0.02);
  R.Q[5] := R.Q[4] + Pi + REST[1] + Differ * RandG(0, 0.05); R.Q[6] := R.Q[4] + Pi - REST[2] + Differ * RandG(0, 0.05);
  for J := 0 to 2 do R.Power[J] := 1 + Differ * EnsureRange(RandG(0, 0.03), -0.06, 0.06);
  R.Noise := Differ * 0.01;
end;

type
  TMatrix = array[0..DOF - 1, 0..DOF - 1] of double;

// In place, lower triangle: M = L L'. The diagonal keeps 1 / L[i, i].
procedure Factor(var M: TMatrix);
var i, j, k: integer; s: double;
begin
  for j := 0 to DOF - 1 do
  begin
    s := M[j, j]; for k := 0 to j - 1 do s := s - M[j, k] * M[j, k];
    M[j, j] := 1 / Sqrt(s);
    for i := j + 1 to DOF - 1 do
    begin
      s := M[i, j]; for k := 0 to j - 1 do s := s - M[i, k] * M[j, k];
      M[i, j] := s * M[j, j];
    end;
  end;
end;

procedure Forwards(const L: TMatrix; var B: TVec);
var i, k: integer; s: double;
begin
  for i := 0 to DOF - 1 do begin s := B[i]; for k := 0 to i - 1 do s := s - L[i, k] * B[k]; B[i] := s * L[i, i]; end;
end;

procedure Backwards(const L: TMatrix; var B: TVec);
var i, k: integer; s: double;
begin
  for i := DOF - 1 downto 0 do begin s := B[i]; for k := i + 1 to DOF - 1 do s := s - L[k, i] * B[k]; B[i] := s * L[i, i]; end;
end;

type
  TMoving = record                               // one robot, or one loose head, during a step
    L: TMatrix;                                  // the factor of its mass matrix (head: only the diagonal)
    F, Z: TVec;                                  // its speed after the step without contacts; L^-1 times what the contacts push
    S, C: array[2..6] of double;
    Hip, SL, SR: TPoint;
    Head: boolean;
  end;
  TRow = record                                  // one direction in which two things push each other
    A, B: integer;                               // what is pushed; B = -1: the floor
    YA, YB: TVec;                                // L^-1 J'
    Miss, Part, Push: double;                    // the speed that is missing, 1 / (J M^-1 J'), the push
    Keep: PDouble;                               // where the push is kept for the next step
  end;

// Mass, motors and weight: everything but the contacts
procedure Prepare(const R: TRobot; Torque: double; const Target: TPose; H: double; out B: TMoving);
var
  i, j, Lo, Hi: integer; Ft, Lg, Up, AL, AR, dFt, dLg, dHip, dUp, dSL, dSR, dAL, dAR, Mid, FFt, FLg, FUp, FAL, FAR, Upper: TPoint;
  UMass, UAt, UI, X, XV, T, Kp, Kd, D, G: double;
begin
  UMass := TORSO_MASS; UAt := TORSO_AT; UI := TORSO_I;
  if not R.HeadOff then
  begin
    UMass := TORSO_MASS + HEAD_MASS; UAt := (TORSO_MASS * TORSO_AT + HEAD_MASS * HEAD_AT) / UMass;
    UI := UI + TORSO_MASS * Sqr(UAt - TORSO_AT) + HEAD_I + HEAD_MASS * Sqr(HEAD_AT - UAt);
  end;
  B.Head := false;
  with B do
  begin
    for i := 2 to 6 do SinCos(R.Q[i], S[i], C[i]);
    Ft := Along(S[2], C[2], 0, -ANKLE / 2); Lg := Along(S[3], C[3], 0, LEGS / 2); Hip := Along(S[3], C[3], 0, LEGS);
    Up := Along(S[4], C[4], 0, UAt); SL := Along(S[4], C[4], -SHOULDER_OUT, SHOULDER_UP); SR := Along(S[4], C[4], SHOULDER_OUT, SHOULDER_UP);
    AL := Along(S[5], C[5], 0, ARM_AT); AR := Along(S[6], C[6], 0, ARM_AT);
    dFt := Turned(Ft); dLg := Turned(Lg); dHip := Turned(Hip); dUp := Turned(Up); dSL := Turned(SL); dSR := Turned(SR); dAL := Turned(AL); dAR := Turned(AR);

    // The mass matrix, lower triangle
    FillChar(L, SizeOf(L), 0);
    G := UMass + 2 * ARM_MASS;
    L[0, 0] := FOOT_MASS + LEGS_MASS + G; L[1, 1] := L[0, 0];
    L[2, 0] := FOOT_MASS * dFt.X; L[2, 1] := FOOT_MASS * dFt.Y; L[2, 2] := FOOT_I + FOOT_MASS * ANKLE * ANKLE / 4;
    L[3, 0] := LEGS_MASS * dLg.X + G * dHip.X; L[3, 1] := LEGS_MASS * dLg.Y + G * dHip.Y;
    L[3, 3] := LEGS_I + LEGS_MASS * LEGS * LEGS / 4 + G * LEGS * LEGS;
    Mid := Vec(UMass * dUp.X + ARM_MASS * (dSL.X + dSR.X), UMass * dUp.Y + ARM_MASS * (dSL.Y + dSR.Y));
    L[4, 0] := Mid.X; L[4, 1] := Mid.Y; L[4, 3] := Dot(dHip, Mid);
    L[4, 4] := UI + UMass * UAt * UAt + 2 * ARM_MASS * (SHOULDER_UP * SHOULDER_UP + SHOULDER_OUT * SHOULDER_OUT);
    L[5, 0] := ARM_MASS * dAL.X; L[5, 1] := ARM_MASS * dAL.Y; L[5, 3] := ARM_MASS * Dot(dHip, dAL); L[5, 4] := ARM_MASS * Dot(dSL, dAL);
    L[5, 5] := ARM_I + ARM_MASS * ARM_AT * ARM_AT;
    L[6, 0] := ARM_MASS * dAR.X; L[6, 1] := ARM_MASS * dAR.Y; L[6, 3] := ARM_MASS * Dot(dHip, dAR); L[6, 4] := ARM_MASS * Dot(dSR, dAR);
    L[6, 6] := L[5, 5];

    // Weight and centrifugal forces
    with R do
    begin
      FFt := Vec(FOOT_MASS * V[2] * V[2] * Ft.X, FOOT_MASS * (V[2] * V[2] * Ft.Y - GRAVITY));
      FLg := Vec(LEGS_MASS * V[3] * V[3] * Lg.X, LEGS_MASS * (V[3] * V[3] * Lg.Y - GRAVITY));
      Upper := Vec(V[3] * V[3] * Hip.X, V[3] * V[3] * Hip.Y - GRAVITY);
      FUp := Vec(UMass * (Upper.X + V[4] * V[4] * Up.X), UMass * (Upper.Y + V[4] * V[4] * Up.Y));
      FAL := Vec(ARM_MASS * (Upper.X + V[4] * V[4] * SL.X + V[5] * V[5] * AL.X), ARM_MASS * (Upper.Y + V[4] * V[4] * SL.Y + V[5] * V[5] * AL.Y));
      FAR := Vec(ARM_MASS * (Upper.X + V[4] * V[4] * SR.X + V[6] * V[6] * AR.X), ARM_MASS * (Upper.Y + V[4] * V[4] * SR.Y + V[6] * V[6] * AR.Y));
    end;
    F[0] := FFt.X + FLg.X + FUp.X + FAL.X + FAR.X; F[1] := FFt.Y + FLg.Y + FUp.Y + FAL.Y + FAR.Y;
    F[2] := Dot(dFt, FFt) - Torque; F[3] := Dot(dLg, FLg) + Dot(dHip, Vec(FUp.X + FAL.X + FAR.X, FUp.Y + FAL.Y + FAR.Y)) + Torque;
    F[4] := Dot(dUp, FUp) + Dot(dSL, FAL) + Dot(dSR, FAR); F[5] := Dot(dAL, FAL); F[6] := Dot(dAR, FAR);

    // The motors of hip and arms: springs to the wished pose, computed implicitly; the last one is the stop of the ankle
    for j := 0 to 3 do
    begin
      case j of
        0: begin Lo := 3; Hi := 4; X := R.Q[4] - R.Q[3]; end;
        1: begin Lo := 4; Hi := 5; X := R.Q[5] - R.Q[4] - Pi; end;
        2: begin Lo := 4; Hi := 6; X := R.Q[6] - R.Q[4] - Pi; end;
      else begin Lo := 2; Hi := 3; X := R.Q[3] - R.Q[2]; end;
      end;
      XV := R.V[Hi] - R.V[Lo];
      if j < 3 then
      begin
        Kp := STIFF[j]; Kd := DAMP[j]; T := EnsureRange(Target[j], LEAST[j], MOST[j]); if j = 2 then T := -T;
        T := Kp * (T - X) - Kd * XV; G := STRONG[j] * R.Power[j];
        if Abs(T) > G then begin T := SideOf(T) * G; Kp := 0; Kd := 0; end else T := T - H * Kp * XV;
      end
      else
      begin
        if Abs(X) < ANKLE_STOP then continue;
        Kp := 400; Kd := 10; T := Kp * (SideOf(X) * ANKLE_STOP - X) - Kd * XV - H * Kp * XV;
      end;
      F[Hi] := F[Hi] + T; F[Lo] := F[Lo] - T;
      D := H * Kd + H * H * Kp;
      L[Hi, Hi] := L[Hi, Hi] + D; L[Lo, Lo] := L[Lo, Lo] + D; L[Hi, Lo] := L[Hi, Lo] - D;
    end;
    Factor(L);
    Forwards(L, F); Backwards(L, F);
    for i := 0 to DOF - 1 do begin F[i] := R.V[i] + H * F[i]; Z[i] := 0; end;
  end;
end;

procedure PrepareHead(const R: TRobot; H: double; out B: TMoving);
begin
  FillChar(B, SizeOf(B), 0);
  B.Head := true;
  B.L[0, 0] := 1 / Sqrt(HEAD_MASS); B.L[1, 1] := B.L[0, 0]; B.L[2, 2] := 1 / Sqrt(HEAD_I);
  B.F[0] := R.HeadV[0]; B.F[1] := R.HeadV[1] - H * GRAVITY; B.F[2] := R.HeadV[2] * (1 - 0.8 * H);      // a head is not quite round
end;

// How a push at the point (U, W) of a link, Offset further, in the direction N moves the robot. Returns the Jacobian.
procedure Reach(const B: TMoving; Link: integer; const O, Offset, N: TPoint; out J: TVec); inline;
var P: TPoint;
begin
  FillChar(J, SizeOf(J), 0);
  J[0] := N.X; J[1] := N.Y;
  if B.Head then begin J[2] := Offset.Y * N.X - Offset.X * N.Y; exit; end;
  if Link >= 4 then J[3] := Dot(Turned(B.Hip), N);
  if Link = 5 then J[4] := Dot(Turned(B.SL), N) else if Link = 6 then J[4] := Dot(Turned(B.SR), N);
  P := Vec(O.X + Offset.X, O.Y + Offset.Y);
  J[Link] := Dot(Turned(P), N);
end;

function Times(const A, B: TVec): double; inline;
begin
  Result := A[0] * B[0] + A[1] * B[1] + A[2] * B[2] + A[3] * B[3] + A[4] * B[4] + A[5] * B[5] + A[6] * B[6];
end;

procedure Physics(var R: array of TRobot; const Torque: array of double; const Target: array of TPose; const X: array of double; Steps: integer; Neck: double; Long: double = 1 / HZ);
var
  Moving: array[0..2 * CROWD - 1] of TMoving;    // the robots, then their loose heads
  Rows: array[0..48 * CROWD - 1] of TRow;
  Circle, Reached: array[0..CROWD - 1, 0..4] of TPoint; Has: array[0..CROWD - 1, 0..4] of integer;
  Count, n, i, j, k, e, m, Step: integer; H, D, Top, Vn, Blow: double; O, Way, Off: TPoint;

  // Two rows: a push of A away from B (or from the floor) along Way, and the friction across it. Gap: how far apart they are.
  procedure Touch(A, B, LinkA, LinkB: integer; const OA, OB, OffA, OffB: TPoint; Gap, SpeedNow: double; Keep: PDouble);
  var k, i: integer; Want: double; Dir: TPoint; J: TVec;
  begin
    if Gap > 0 then Want := -Gap / H
    else begin Want := Min(1.0, 0.15 * Max(0, -Gap - 0.0005) / H); if SpeedNow < -0.4 then Want := Max(Want, -BOUNCE * SpeedNow); end;
    Dir := Way;
    for k := 0 to 1 do
    begin
      Rows[n].A := A; Rows[n].B := B; Rows[n].Keep := nil; Rows[n].Push := 0;
      if Keep <> nil then begin Rows[n].Keep := @Keep[k]; Rows[n].Push := Keep[k]; end;
      Reach(Moving[A], LinkA, OA, OffA, Dir, J);
      Rows[n].Miss := Want - Times(J, Moving[A].F); Forwards(Moving[A].L, J); Rows[n].YA := J; Rows[n].Part := Times(J, J);
      if B >= 0 then
      begin
        Reach(Moving[B], LinkB, OB, OffB, Vec(-Dir.X, -Dir.Y), J);
        Rows[n].Miss := Rows[n].Miss - Times(J, Moving[B].F); Forwards(Moving[B].L, J); Rows[n].YB := J; Rows[n].Part := Rows[n].Part + Times(J, J);
        for i := 0 to DOF - 1 do Moving[B].Z[i] := Moving[B].Z[i] + J[i] * Rows[n].Push;
      end;
      for i := 0 to DOF - 1 do Moving[A].Z[i] := Moving[A].Z[i] + Rows[n].YA[i] * Rows[n].Push;
      Rows[n].Part := 1 / Rows[n].Part;
      Inc(n); Want := 0; Dir := Turned(Way);
    end;
  end;

  // The speed of a point of A (or of a loose head) along Way
  function SpeedOf(A, Link: integer; const OA, OffA: TPoint): double;
  var J, V: TVec;
  begin
    Reach(Moving[A], Link, OA, OffA, Way, J);
    if Moving[A].Head then begin FillChar(V, SizeOf(V), 0); Move(R[A - Count].HeadV, V, SizeOf(R[0].HeadV)); Result := Times(J, V); end
    else Result := Times(J, R[A].V);
  end;

begin
  H := Long / Steps; Count := Length(R);
  for Step := 1 to Steps do
  begin
    n := 0;
    for i := 0 to Count - 1 do
    begin
      Prepare(R[i], Torque[i], Target[i], H, Moving[i]);
      if R[i].HeadOff then PrepareHead(R[i], H, Moving[Count + i]);
    end;

    // The floor
    Way := Vec(0, 1);
    for i := 0 to Count - 1 do with Moving[i] do for k := 0 to CIRCLES - 1 do
    begin
      if R[i].HeadOff and (k = 7) then continue;
      m := C_LINK[k]; O := Along(S[m], C[m], C_U[k], C_W[k]); D := R[i].Q[1] + O.Y - C_R[k];
      if m >= 4 then begin D := D + Hip.Y; if m = 5 then D := D + SL.Y else if m = 6 then D := D + SR.Y; end;
      if D > 0.03 then begin R[i].Push[k, 0] := 0; R[i].Push[k, 1] := 0; continue; end;
      if (m > 2) and (D <= 0.002) then R[i].Fallen := true;
      Off := Vec(0, -C_R[k]);
      Touch(i, -1, m, 0, O, O, Off, Off, D, SpeedOf(i, m, O, Off), @R[i].Push[k, 0]);
    end;
    for i := 0 to Count - 1 do if R[i].HeadOff then
    begin
      D := R[i].HeadQ[1] - HEAD_R; Off := Vec(0, -HEAD_R);
      if D < 0.03 then Touch(Count + i, -1, 0, 0, Off, Off, Off, Off, D, R[i].HeadV[1], @R[i].Push[CIRCLES, 0])
      else begin R[i].Push[CIRCLES, 0] := 0; R[i].Push[CIRCLES, 1] := 0; end;
    end;

    // Each other
    if Count > 1 then
    begin
      for i := 0 to Count - 1 do with Moving[i] do for k := 0 to 4 do
      begin
        m := N_LINK[k]; O := Along(S[m], C[m], 0, N_W[k]); Reached[i, k] := O; Has[i, k] := i;
        if m = 4 then O := Vec(O.X + Hip.X, O.Y + Hip.Y);
        Circle[i, k] := Vec(X[i] + R[i].Q[0] + O.X, R[i].Q[1] + O.Y);
        if (k = 4) and R[i].HeadOff then begin Has[i, k] := Count + i; Circle[i, k] := Vec(R[i].HeadQ[0] + X[i], R[i].HeadQ[1]); end;
      end;
      for i := 0 to Count - 1 do for j := i to Count - 1 do for k := 0 to 4 do for e := 0 to 4 do
      begin
        if (i = j) and not ((k = 4) and (e < 4) and R[i].HeadOff) then continue;                 // its own loose head is a neighbour too
        O := Vec(Circle[i, k].X - Circle[j, e].X, Circle[i, k].Y - Circle[j, e].Y); Top := N_R[k] + N_R[e];
        if (Abs(O.X) > Top + 0.03) or (Abs(O.Y) > Top + 0.03) or (n > High(Rows) - 2) then continue;
        D := Sqrt(Dot(O, O)); if (D > Top + 0.03) or (D < 1e-6) then continue;
        Way := Vec(O.X / D, O.Y / D); Off := Vec(-N_R[k] * Way.X, -N_R[k] * Way.Y); O := Vec(N_R[e] * Way.X, N_R[e] * Way.Y);
        Touch(Has[i, k], Has[j, e], N_LINK[k], N_LINK[e], Reached[i, k], Reached[j, e], Off, O, D - Top,
          SpeedOf(Has[i, k], N_LINK[k], Reached[i, k], Off) - SpeedOf(Has[j, e], N_LINK[e], Reached[j, e], O), nil);
        if (i <> j) and (D <= Top) then begin R[i].Touched := true; R[j].Touched := true; end;
      end;
    end;

    // How hard everything has to push (projected Gauss-Seidel)
    for m := 1 to 15 + 25 * Ord(Count > 1) do
    begin
      Top := 0;
      for k := 0 to n - 1 do with Rows[k] do
      begin
        Vn := Times(YA, Moving[A].Z); if B >= 0 then Vn := Vn + Times(YB, Moving[B].Z);
        D := Push + (Miss - Vn) * Part;
        if Odd(k) then D := EnsureRange(D, -FRICTION * Rows[k - 1].Push, FRICTION * Rows[k - 1].Push) else if D < 0 then D := 0;
        Vn := D - Push; Push := D; if Abs(Vn) > Top then Top := Abs(Vn);
        for i := 0 to DOF - 1 do Moving[A].Z[i] := Moving[A].Z[i] + YA[i] * Vn;
        if B >= 0 then for i := 0 to DOF - 1 do Moving[B].Z[i] := Moving[B].Z[i] + YB[i] * Vn;
      end;
      if Top < 1e-4 then break;
    end;
    for k := 0 to n - 1 do if Rows[k].Keep <> nil then Rows[k].Keep^ := Rows[k].Push;

    for i := 0 to Count - 1 do with R[i] do
    begin
      if HeadOff then with Moving[Count + i] do for j := 0 to 2 do begin HeadV[j] := F[j] + Z[j] * L[j, j]; HeadQ[j] := HeadQ[j] + H * HeadV[j]; end;
      Backwards(Moving[i].L, Moving[i].Z);
      if (Neck > 0) and not HeadOff then                                // a blow that changes the head's speed too much takes it off
      begin
        O := Along(Moving[i].S[4], Moving[i].C[4], 0, HEAD_AT); Way := Vec(O.X + Moving[i].Hip.X, O.Y + Moving[i].Hip.Y);
        Off := Turned(O); O := Turned(Moving[i].Hip);
        Blow := Sqrt(Sqr(Moving[i].Z[0] + Moving[i].Z[3] * O.X + Moving[i].Z[4] * Off.X) + Sqr(Moving[i].Z[1] + Moving[i].Z[3] * O.Y + Moving[i].Z[4] * Off.Y));
        if Blow > Neck then
        begin
          HeadOff := true;
          HeadQ[0] := Q[0] + Way.X; HeadQ[1] := Q[1] + Way.Y; HeadQ[2] := Q[4];
          HeadV[0] := V[0] + V[3] * O.X + V[4] * Off.X; HeadV[1] := V[1] + V[3] * O.Y + V[4] * Off.Y; HeadV[2] := V[4];
        end;
      end;
      for j := 0 to DOF - 1 do begin V[j] := EnsureRange(Moving[i].F[j] + Moving[i].Z[j], -40, 40); Q[j] := Q[j] + H * V[j]; end;
    end;
  end;
end;

procedure Dance(var Robots: TRobots; Brain: TBrain; const Seen: array of TPose; Now, Substeps: integer);
var i, j: integer; T: TPose;
begin
  Brain.Think(Robots, Seen);
  for i := 0 to High(Robots) do if not Robots[i].Fallen then
  begin
    for j := 0 to 2 do T[j] := Brain.Wish.FData[4 * i + 1 + j];
    Physics(Robots[i], [ANKLE_MAX * EnsureRange(Brain.Wish.FData[4 * i], -1, 1)], [T], [0], Substeps, 0);
    if Robots[i].Fallen then Robots[i].FallTime := Now;
  end;
end;

constructor TBrain.Create(ACount: integer);
begin
  inherited Create();
  FCount := ACount;
  FNet := TNNet.Create();
  FNet.AddLayer(TNNetInput.Create(FCount, 1, INPUTS));
  FNet.AddLayer(TNNetConvolution.Create(HIDDEN, 1, 0, 1));              // hyperbolic tangent
  FNet.AddLayer(TNNetConvolution.Create(HIDDEN, 1, 0, 1));
  FNet.AddLayer(TNNetConvolutionLinear.Create(OUTPUTS, 1, 0, 1));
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
  for l := 1 to 3 do
  begin
    for n := 0 to FNet.Layers[l].Neurons.Count - 1 do with FNet.Layers[l].Neurons[n] do
    begin
      for i := 0 to Weights.Size - 1 do begin Weights.FData[i] := G[k]; Inc(k); end;
      BiasWeight := G[k]; Inc(k);
    end;
    FNet.Layers[l].FlushWeightCache();
  end;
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

procedure TBrain.Think(const Robots: TRobots; const Seen: array of TPose);
var i, j, k: integer; P: TPose;
begin
  k := 0;
  for i := 0 to FCount - 1 do with Robots[i] do
  begin
    P := Joints(Robots[i]);
    FIn.FData[k] := 4 * Q[2]; FIn.FData[k + 1] := 4 * Q[3]; FIn.FData[k + 2] := 2 * P[0]; FIn.FData[k + 3] := P[1] - 1; FIn.FData[k + 4] := P[2] - 1;
    FIn.FData[k + 5] := V[2]; FIn.FData[k + 6] := V[3]; FIn.FData[k + 7] := 0.5 * (V[4] - V[3]);
    FIn.FData[k + 8] := 0.2 * (V[5] - V[4]); FIn.FData[k + 9] := 0.2 * (V[4] - V[6]);
    FIn.FData[k + 10] := 2 * Seen[i][0]; FIn.FData[k + 11] := Seen[i][1] - 1; FIn.FData[k + 12] := Seen[i][2] - 1;
    if Noise > 0 then for j := 0 to INPUTS - 1 do FIn.FData[k + j] := FIn.FData[k + j] + Noise * (Random + Random + Random - 1.5) * 2;
    Inc(k, INPUTS);
  end;
  FNet.Compute(FIn);
end;

constructor TTraining.Create(Seed, Threads: integer);
var i: integer;
begin
  inherited Create();
  FThreads := TNeuralThreadList.Create(Threads);
  SetLength(FBrains, FThreads.Count);
  for i := 0 to High(FBrains) do FBrains[i] := TBrain.Create(CLASS_SIZE);
  RandSeed := Seed;
  for i := 0 to WEIGHTS - 1 do Best[i] := RandG(0, 0.15);
  SetLength(FStart, CLASS_SIZE);
end;

destructor TTraining.Destroy();
var i: integer;
begin
  FThreads.Free;
  for i := 0 to High(FBrains) do FBrains[i].Free;
  inherited Destroy();
end;

procedure TTraining.Attempt(Index, ThreadNum: integer);
var k, i, s: integer; G: TGenome; Robots: TRobots; Seen: array[0..CLASS_SIZE - 1] of TPose; Own: TPose; Sum, Side, E: double;
begin
  k := Index;
  while k < 2 * PAIRS do
  begin
    if Odd(k) then Side := -SIGMA else Side := SIGMA;
    for i := 0 to WEIGHTS - 1 do G[i] := Best[i] + Side * FChange[k div 2][i];
    FBrains[Index].Load(G);
    Robots := Copy(FStart, 0, CLASS_SIZE);
    Sum := 0;
    for s := 1 to FSteps do
    begin
      for i := 0 to CLASS_SIZE - 1 do Seen[i] := Leader(FDances[i], s);
      Dance(Robots, FBrains[Index], Seen, s, SUBSTEPS);
      for i := 0 to CLASS_SIZE - 1 do if not Robots[i].Fallen then
      begin
        Own := Joints(Robots[i]);
        E := 8 * Sqr(Own[0] - Seen[i][0]) + Sqr(Own[1] - Seen[i][1]) + Sqr(Own[2] - Seen[i][2]);
        Sum := Sum + 0.4 + 0.3 / (1 + E) + 0.3 / (1 + 10 * E);
      end;
    end;
    FScore[k] := Sum / (FSteps * CLASS_SIZE);
    Inc(k, ThreadNum);
  end;
end;

procedure TTraining.Generation(Level, LearningRate: double; const Hard: array of TDance);
var p, i, j: integer; Rank: array[0..2 * PAIRS - 1] of double; Pull, g: double; Gradient: array[0..WEIGHTS - 1] of double;
begin
  for i := 0 to CLASS_SIZE - 1 do
  begin
    if (Length(Hard) > 0) and (i < CLASS_SIZE * 3 div 4) then FDances[i] := Hard[(i + FTime * (CLASS_SIZE * 3 div 4)) mod Length(Hard)] else FDances[i] := RandomDance(0.15 + 0.85 * Level);
    StandStill(FStart[i], 1); FStart[i].Noise := 0;
  end;
  FSteps := Round(HZ * (2 + 6 * Level));
  for p := 0 to PAIRS - 1 do for i := 0 to WEIGHTS - 1 do FChange[p][i] := RandG(0, 1);
  FThreads.StartProc(@Attempt);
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
end;

procedure TTraining.Run(Generations: integer; const Name: string);
var g: integer; Rate, Level: double; T0: QWord;
begin
  T0 := GetTickCount64(); Rate := LEARNING_RATE;
  for g := 1 to Generations do
  begin
    Level := EnsureRange((g / Generations - 0.05) / 0.5, 0, 1);
    if g > 0.8 * Generations then Rate := Rate * 0.99;
    Generation(Level, Rate, []);
    if g mod Max(1, Generations div 10) = 0 then
    begin
      WriteLn(Name, ': generation', g:4, '  level', Level:5:2, '  score', MeanScore:6:3, (GetTickCount64() - T0) / 1000:7:0, ' s'); Flush(Output);
    end;
  end;
end;

procedure TTraining.Practise(Generations: integer; const Hard: array of TDance);
var g: integer; Rate: double;
begin
  Rate := LEARNING_RATE / 3;
  for g := 1 to Generations do
  begin
    if g > 0.7 * Generations then Rate := Rate * 0.97;
    Generation(1, Rate, Hard);
  end;
end;


function Falls(const Brain: TGenome; const Dances, Before, After: array of TDance; Count, Substeps: integer; Blind: boolean; Gold: PGenome; out Times: TTimes): integer;
var B, BG: TBrain; Robots, Golden: TRobots; Seen, Shown: array of TPose; Order: array of array of TDance; i, j, s: integer;
begin
  B := TBrain.Create(Count); B.Load(Brain); BG := nil;
  SetLength(Robots, Count); SetLength(Seen, Count); SetLength(Shown, Count); SetLength(Order, Length(Dances)); SetLength(Times, Count);
  for i := 0 to High(Dances) do
  begin
    SetLength(Order[i], Length(Before) + 1 + Length(After));
    for j := 0 to High(Before) do Order[i][j] := Before[j];
    Order[i][Length(Before)] := Dances[i];
    for j := 0 to High(After) do Order[i][Length(Before) + 1 + j] := After[j];
  end;
  for i := 0 to Count - 1 do StandStill(Robots[i], UNLIKE);
  if Gold <> nil then
  begin
    SetLength(Golden, Count); BG := TBrain.Create(Count); BG.Load(Gold^);
    for i := 0 to Count - 1 do StandStill(Golden[i], UNLIKE);
  end;
  for s := 1 to TEST_LONG do
  begin
    for i := 0 to Count - 1 do if Blind then Seen[i] := REST else Seen[i] := Leader(Order[i mod Length(Dances)], s);
    if Gold <> nil then
    begin
      for i := 0 to Count - 1 do Shown[i] := Leader(Order[i mod Length(Dances)], s);
      Dance(Golden, BG, Shown, s, Substeps);
      if not Blind then for i := 0 to Count - 1 do Seen[i] := Joints(Golden[i]);
    end;
    Dance(Robots, B, Seen, s, Substeps);
  end;
  Result := 0;
  for i := 0 to Count - 1 do begin Times[i] := Robots[i].FallTime; Inc(Result, Ord(Robots[i].Fallen)); end;
  B.Free; BG.Free;
end;

procedure Search(const Brain: TGenome; const Groove: TDance; First, Last: integer; Whole: boolean; Cap: double; Gold: PGenome; Seed: integer; out Best: TDance; Log: TStringList);
const TRIED = 48; EACH = 6; KEEP = 12; ROUNDS = 40;
var
  B, BG: TBrain; Ready, Robots, GoldReady, Golden: TRobots; Seen, Shown: array of TPose; Tries, Kept: array of TDance; Score, KeptScore, Peak: array of double; Down: array of integer;
  i, j, k, s, Round, Long, Worst: integer; Wide, V, X: double; D: TDance; Line: string;

  // Smaller changes, until the dance is not more vigorous than allowed
  procedure Calm(var D: TDance);
  var i, j: integer; Middle: TPose;
  begin
    for i := 0 to BEATS - 1 do for j := 0 to 2 do
      if Whole or ((i >= First) and (i <= Last)) then D[i][j] := EnsureRange(D[i][j], LEAST[j], MOST[j]) else D[i][j] := Groove[i][j];
    for j := 0 to 2 do begin Middle[j] := 0; for i := 0 to BEATS - 1 do Middle[j] := Middle[j] + D[i][j] / BEATS; end;
    while Vigour(D) > Cap do
      for i := 0 to BEATS - 1 do for j := 0 to 2 do
        if Whole then D[i][j] := Middle[j] + 0.98 * (D[i][j] - Middle[j]) else D[i][j] := Groove[i][j] + 0.95 * (D[i][j] - Groove[i][j]);
  end;

begin
  RandSeed := Seed;
  B := TBrain.Create(TRIED * EACH); B.Load(Brain);
  SetLength(Ready, TRIED * EACH); SetLength(Seen, TRIED * EACH); SetLength(Tries, TRIED); SetLength(Score, TRIED); SetLength(Down, TRIED); SetLength(Kept, KEEP); SetLength(KeptScore, KEEP); SetLength(Peak, TRIED * EACH);
  for i := 0 to High(Ready) do StandStill(Ready[i], 1);
  SetLength(GoldReady, TRIED); SetLength(Shown, TRIED); BG := nil;
  if Gold <> nil then begin BG := TBrain.Create(TRIED); BG.Load(Gold^); end;
  for i := 0 to TRIED - 1 do StandStill(GoldReady[i], 0);
  if not Whole then for s := 1 to BEATS * BEAT do                       // the groove before
  begin
    for i := 0 to TRIED - 1 do Shown[i] := Leader(Groove, s);
    if Gold <> nil then begin Dance(GoldReady, BG, Shown, s, SUBSTEPS); for i := 0 to TRIED - 1 do Shown[i] := Joints(GoldReady[i]); end;
    for i := 0 to High(Seen) do Seen[i] := Shown[i div EACH];
    Dance(Ready, B, Seen, s, SUBSTEPS);
  end;
  for i := 0 to KEEP - 1 do KeptScore[i] := -1;
  if Whole then Long := 8 * HZ else Long := 6 * HZ;
  for Round := 0 to ROUNDS do
  begin
    Wide := 0.5 * Power(0.95, Max(0, Round - 6));
    for i := 0 to TRIED - 1 do
    begin
      if Round < 6 then D := RandomDance(1)
      else
      begin
        D := Kept[Min(Random(KEEP), Random(KEEP))];
        for j := 0 to BEATS - 1 do for k := 0 to 2 do if Random < 0.4 then D[j][k] := D[j][k] + RandG(0, Wide * (MOST[k] - LEAST[k]) / 2);
      end;
      Calm(D); Tries[i] := D; Score[i] := 0; Down[i] := 0;
    end;
    Robots := Copy(Ready, 0, Length(Ready));
    Golden := Copy(GoldReady, 0, TRIED);
    if Whole then for i := 0 to High(Robots) do StandStill(Robots[i], 1);
    for i := 0 to High(Peak) do Peak[i] := 0;
    for s := 1 to Long do
    begin
      for i := 0 to TRIED - 1 do if Whole then Shown[i] := Leader(Tries[i], s) else Shown[i] := Leader([Groove, Tries[i], Groove], s + BEATS * BEAT);
      if Gold <> nil then begin Dance(Golden, BG, Shown, s, SUBSTEPS); for i := 0 to TRIED - 1 do Shown[i] := Joints(Golden[i]); end;
      for i := 0 to High(Seen) do Seen[i] := Shown[i div EACH];
      Dance(Robots, B, Seen, s, SUBSTEPS);
      for i := 0 to High(Robots) do if not Robots[i].Fallen then Peak[i] := Max(Peak[i], Unrest(Robots[i]));
    end;
    for i := 0 to High(Robots) do with Robots[i] do                      // early falls count most; to come near a fall is a hint
    begin
      Inc(Down[i div EACH], Ord(Fallen));
      if Fallen then Score[i div EACH] := Score[i div EACH] + 2 - FallTime / Long else Score[i div EACH] := Score[i div EACH] + 0.6 * Min(1, Peak[i] / 2);
    end;
    for i := 0 to TRIED - 1 do if Golden[i].Fallen then begin Score[i] := 0; Down[i] := 0; end;
    for i := 0 to TRIED - 1 do
    begin
      Worst := 0; for j := 1 to KEEP - 1 do if KeptScore[j] < KeptScore[Worst] then Worst := j;
      if Score[i] > KeptScore[Worst] then begin Kept[Worst] := Tries[i]; KeptScore[Worst] := Score[i]; end;
    end;
    for i := 0 to KEEP - 2 do for j := i + 1 to KEEP - 1 do if KeptScore[j] > KeptScore[i] then
    begin D := Kept[i]; Kept[i] := Kept[j]; Kept[j] := D; X := KeptScore[i]; KeptScore[i] := KeptScore[j]; KeptScore[j] := X; end;
    if Log <> nil then
    begin
      Worst := 0; for i := 1 to TRIED - 1 do if Score[i] > Score[Worst] then Worst := i;
      V := 0; for i := 0 to TRIED - 1 do V := V + Down[i];
      Line := Format('%4d dances: %3d of the last %d robots fell. The best of these dances, number %4d, dropped %d of %d:', [(Round + 1) * TRIED, Trunc(V), TRIED * EACH, Round * TRIED + Worst + 1, Down[Worst], EACH]);
      for i := 0 to BEATS - 1 do Line := Line + Format('  %.3f %.3f %.3f', [Tries[Worst][i][0], Tries[Worst][i][1], Tries[Worst][i][2]]);
      Log.Add(Line);
    end;
  end;
  Best := Kept[0];
  B.Free; BG.Free;
end;

end.
