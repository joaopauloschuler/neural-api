program JellyReservoir;
(*
JellyReservoir: how can a pen without a memory draw a cat?

To draw a cat, one must remember that it is a cat and not a fish, and how much of it is drawn. The pen of this example
remembers nothing: a network with one linear layer moves it, and the network feels only how a block bends at this moment.
A finger pokes the block. After a poke on the left the pen should draw a cat, after a poke on the right a fish.

If the block is wood, it is still again almost at once, and the pen scribbles. If it is a jelly, it goes on wobbling, and
the wobble tells which side was poked and how long ago. Only the network is trained, never the block.

Both blocks are the same 273 masses and 972 springs; the wood is 100 times stiffer and more damped. Every spring has a
noisy sensor with two signals: how far the spring is stretched now, and how far it is squashed now. The network turns
these 1,944 signals into the pen's x and y, and pen down or up. It is fitted in one step (ridge regression with
NeuralLinearSolve). Wood hardly bends, so it gets a second chance with finer sensors: their noise is as small, compared
with its own bending, as the jelly's.

At the end the program writes the page JellyReservoir.html, on which visitors poke the blocks themselves.

This is physical reservoir computing, after Hauser, Ijspeert, Fuechslin, Pfeifer, Maass 2011, "Towards a theoretical
foundation for morphological computation with compliant bodies".

Usage: JellyReservoir [SEED [POKES]]      (1 and 200 training pokes; the test is 100 new pokes)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.
*)

{$mode objfpc}{$H+}

uses
  {$IFDEF UNIX}cthreads,{$ENDIF}
  SysUtils, StrUtils, Math,
  neuralnetwork, neuralvolume, neuralthread,
  examplepage, examplenet;   // of ../shared

{$R jellyview.res}

const
  // the block: 2 wide at the plate, 1.25 high, every mass is 1; the bottom row is glued to the plate
  cCols = 21; cRows = 13; cMasses = cCols * cRows;
  cHeight       = 1.25;
  cSpring       = 8160;      // mean stiffness of a spring
  cPressure     = 8160;      // how strongly the block keeps its area, as watery things do
  cTypicalArea  = 0.00466;   // of a triangle
  // the poke
  cPressTime    = 0.3;       // seconds from the finger's start to its release
  cFinger       = 0.4;       // radius of the fingertip
  cTouch        = 5714;      // stiffness of the fingertip, per mass it touches
  // the sensors and the drawing
  cReadRate     = 300;       // readings per second
  cPressReads   = 90;        // readings during the press; the drawing starts after them
  cDrawReads    = 300;       // readings while the pen draws
  cReads        = cPressReads + cDrawReads;
  cNoise        = 0.01;      // sensor noise, as a share of the jelly's typical stretch
  cPenX = 0; cPenY = 1; cPenDown = 2; cOutputs = 3;
  // training and test
  cRidge        = 1e-5;
  cTestPokes    = 100;
  cGoodError    = 0.05;      // a good drawing: mean pen error below this share of the drawing's width ...
  cGoodPen      = 0.95;      // ... and the pen rightly down or up for this share of the time
  // the drawings on the screen, in characters
  cShowCols = 38; cShowRows = 18;

type
  TSpring = record a, b: integer; Rest, Stiffness: double; end;
  TTriangle = record a, b, c: integer; Area: double; end;
  TBody = record x, y, vx, vy: array[0..cMasses - 1] of double; end;
  TMaterial = record
    Stiffness, AirDrag, SpringDrag: double;
    StepsPerRead: integer;
  end;
  TArm = (arJelly, arWood, arWoodFine);
  TPoke = record Side: integer; Height, Depth, Angle: double; end;     // Side: 0 = left, 1 = right
  TPokes = array of TPoke;
  TStretches = array of array of single;                               // [reading, spring]
  TWobbles = array of TStretches;                                      // one per poke
  TPenPath = array[0..cDrawReads - 1, 0..cOutputs - 1] of double;
  TScreen = array[0..cShowRows - 1] of string;
  TResult = record
    Good, RightAnimal: integer;                      // of cTestPokes drawings
    Error: double;                                   // mean distance to the wanted animal, as a share of the drawing's width
    Screens: array[0..1] of TScreen;                 // the first test poke on each side
  end;
  TResults = array[TArm] of TResult;

const
  cMaterials: array[arJelly..arWood] of TMaterial = (
    (Stiffness: 1;   AirDrag: 0.7; SpringDrag: 2;  StepsPerRead: 9),
    (Stiffness: 100; AirDrag: 40;  SpringDrag: 80; StepsPerRead: 60));

  cTitle = 'How can a pen without a memory draw a cat?';
  cProblem = 'To draw a cat, you must remember two things: that it is a cat and not a fish, and how much of it you have drawn. ' +
    'This pen remembers nothing. It feels only how a block bends at this moment.';
  cTask = 'If a finger pokes the block on the left, the pen should draw a cat; on the right, a fish. ' +
    'Nobody tells it which side was poked, or when.';

var
  Springs: array of TSpring;
  Triangles: array of TTriangle;
  Home: TBody;                                       // the block at rest
  Drawings: array[0..1] of TPenPath;                 // poked on the left: the cat; on the right: the fish

// ---- the two drawings ------------------------------------------------------------------------------------------------

type
  TPiece = record
    Down: boolean;                                   // false: a hop in the air
    x, y: array[0..200] of double;                   // evenly spaced along the piece
    Length: double;
  end;
  TPieces = array of TPiece;

// A smooth curve (Catmull-Rom) through the points; through two points it is a straight line.
procedure AddPiece(var Pieces: TPieces; const XY: array of double; Down: boolean = true);
var
  n, i, k, at: integer;
  u, along: double;
  p: array[0..1, 0..2000] of double;
  sum: array[0..2000] of double;

  function Curve(Axis: integer): double;
  var
    a, b, c, d: double;
  begin
    b := XY[2 * i + Axis];
    c := XY[2 * i + 2 + Axis];
    if i > 0 then a := XY[2 * i - 2 + Axis] else a := 2 * b - c;
    if i < n - 2 then d := XY[2 * i + 4 + Axis] else d := 2 * c - b;
    Result := 0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u * u * u);
  end;

begin
  n := Length(XY) div 2;
  sum[0] := 0;
  for k := 0 to 2000 do
  begin
    i := Min(n - 2, Trunc(k / 2000 * (n - 1)));
    u := k / 2000 * (n - 1) - i;
    p[0, k] := Curve(0);
    p[1, k] := Curve(1);
    if k > 0 then sum[k] := sum[k - 1] + Hypot(p[0, k] - p[0, k - 1], p[1, k] - p[1, k - 1]);
  end;
  SetLength(Pieces, Length(Pieces) + 1);
  with Pieces[High(Pieces)] do
  begin
    Length := sum[2000];
    at := 0;
    for k := 0 to 200 do
    begin
      along := Length * k / 200;
      while (at < 2000) and (sum[at] < along) do Inc(at);
      x[k] := p[0, at];
      y[k] := p[1, at];
    end;
  end;
  Pieces[High(Pieces)].Down := Down;
end;

// The pen's path in time: it goes slower where two pieces meet, and lifts for the hops.
function PenPath(const Pieces: TPieces): TPenPath;
const
  cLead = 9; cHop = 13; cCorner = 6; cTail = 12;     // readings: before the start, per hop, extra per piece, at the end
var
  i, r, at: integer;
  start, span, speed, total, fixed, u: double;
begin
  total := 0;
  fixed := cLead + cTail;
  for i := 0 to High(Pieces) do
    if Pieces[i].Down then
    begin
      total := total + Pieces[i].Length;
      fixed := fixed + cCorner;
    end
    else fixed := fixed + cHop;
  speed := total / (cDrawReads - fixed);
  i := 0;
  start := cLead;
  for r := 0 to cDrawReads - 1 do
  begin
    repeat
      if Pieces[i].Down then span := cCorner + Pieces[i].Length / speed else span := cHop;
      if (r < start + span) or (i = High(Pieces)) then break;
      start := start + span;
      Inc(i);
    until false;
    u := EnsureRange((r - start) / span, 0, 1);
    at := Round(200 * (u - 0.8 * Sin(2 * Pi * u) / (2 * Pi)));
    Result[r, cPenX] := Pieces[i].x[at];
    Result[r, cPenY] := Pieces[i].y[at];
    Result[r, cPenDown] := Ord(Pieces[i].Down and (r >= cLead) and (r < start + span));
  end;
end;

procedure MakeDrawings();
var
  Cat, Fish: TPieces;
begin
  Cat := nil;
  AddPiece(Cat, [-0.24, 0.02, -0.18, 0.12, -0.12, 0.02]);                           // eyes
  AddPiece(Cat, [-0.12, 0.02, 0.12, 0.02], false);
  AddPiece(Cat, [0.12, 0.02, 0.18, 0.12, 0.24, 0.02]);
  AddPiece(Cat, [0.24, 0.02, 0.15, -0.14], false);
  AddPiece(Cat, [0.15, -0.14, 0.08, -0.21, 0.0, -0.13]);                            // mouth
  AddPiece(Cat, [0.0, -0.13, -0.08, -0.21, -0.15, -0.14]);
  AddPiece(Cat, [-0.15, -0.14, -0.42, 0.22], false);
  AddPiece(Cat, [-0.42, 0.22, -0.46, 0.05, -0.42, -0.18, -0.25, -0.35, 0.0, -0.40, 0.25, -0.35, 0.42, -0.18,
    0.46, 0.05, 0.42, 0.22]);                                                       // head
  AddPiece(Cat, [0.42, 0.22, 0.40, 0.50]);                                          // ears
  AddPiece(Cat, [0.40, 0.50, 0.16, 0.31]);
  AddPiece(Cat, [0.16, 0.31, 0.0, 0.33, -0.16, 0.31]);
  AddPiece(Cat, [-0.16, 0.31, -0.40, 0.50]);
  AddPiece(Cat, [-0.40, 0.50, -0.42, 0.20]);
  Drawings[0] := PenPath(Cat);
  Fish := nil;
  AddPiece(Fish, [-0.26, 0.07, -0.30, 0.03, -0.26, -0.01, -0.22, 0.03, -0.26, 0.07]);      // eye
  AddPiece(Fish, [-0.26, 0.07, 0.27, 0.02], false);
  AddPiece(Fish, [0.27, 0.02, 0.02, -0.20, -0.25, -0.22, -0.50, 0.0]);              // body
  AddPiece(Fish, [-0.50, 0.0, -0.25, 0.22, 0.02, 0.20, 0.28, -0.03, 0.50, -0.24]);
  AddPiece(Fish, [0.50, -0.24, 0.42, 0.0, 0.50, 0.25]);                             // tail
  AddPiece(Fish, [0.50, 0.25, 0.38, 0.12, 0.25, 0.0]);
  Drawings[1] := PenPath(Fish);
end;

// What the pen should do at a reading: wait in the air above the start while the finger presses, then draw.
function Wanted(Side, Reading, Output: integer): double;
begin
  Result := Drawings[Side][Max(0, Reading - cPressReads), Output];
end;

// ---- the block ---------------------------------------------------------------------------------------------------------

procedure BuildBlock();
var
  i, j, n: integer;
  u, v: double;

  procedure Link(P, Q: integer);
  begin
    if (P < cCols) and (Q < cCols) then exit;        // both are glued to the plate
    SetLength(Springs, Length(Springs) + 1);
    with Springs[High(Springs)] do
    begin
      a := P; b := Q;
      Rest := Hypot(Home.x[P] - Home.x[Q], Home.y[P] - Home.y[Q]);
      Stiffness := cSpring * (0.8 + 0.4 * Random);   // every block is a little uneven inside, in its own way
    end;
  end;

  procedure Fill(P, Q, R: integer);
  begin
    SetLength(Triangles, Length(Triangles) + 1);
    with Triangles[High(Triangles)] do
    begin
      a := P; b := Q; c := R;
      Area := 0.5 * ((Home.x[Q] - Home.x[P]) * (Home.y[R] - Home.y[P])
        - (Home.x[R] - Home.x[P]) * (Home.y[Q] - Home.y[P]));
    end;
  end;

begin
  FillChar(Home, SizeOf(Home), 0);
  for j := 0 to cRows - 1 do
    for i := 0 to cCols - 1 do
    begin
      u := 2 * i / (cCols - 1) - 1;
      v := j / (cRows - 1);
      Home.x[j * cCols + i] := u * (1 - 0.30 * v - 0.12 * v * v * v);        // narrower and rounder at the top
      Home.y[j * cCols + i] := cHeight * v * (1 - 0.09 * u * u * u * u * v);
    end;
  for j := 0 to cRows - 1 do
    for i := 0 to cCols - 1 do
    begin
      n := j * cCols + i;
      if i < cCols - 1 then Link(n, n + 1);
      if j < cRows - 1 then Link(n, n + cCols);
      if (i = cCols - 1) or (j = cRows - 1) then continue;
      Link(n, n + cCols + 1);
      Link(n + 1, n + cCols);
      Fill(n, n + 1, n + cCols);
      Fill(n + 1, n + cCols + 1, n + cCols);
      Fill(n, n + 1, n + cCols + 1);
      Fill(n, n + cCols + 1, n + cCols);
    end;
end;

// Every poke is a little different.
function RandomPoke(Side: integer): TPoke;
begin
  Result.Side := Side;
  Result.Height := 0.72 + 0.06 * (2 * Random - 1);           // where on the side, in heights of the block
  Result.Depth := 0.45 * (1 + 0.12 * (2 * Random - 1));      // how far the fingertip goes past the surface
  Result.Angle := 0.35 + 0.10 * (2 * Random - 1);            // how steeply down, in radians
end;

// The fingertip's centre, Time seconds after it started to move.
procedure FingerAt(const Poke: TPoke; Time: double; out X, Y: double);
var
  row, share, reach: double;
  m, inwards: integer;
begin
  row := Poke.Height * (cRows - 1);
  share := Frac(row);
  m := Trunc(row) * cCols + Poke.Side * (cCols - 1);         // the mass on the side just below the poke
  inwards := 1 - 2 * Poke.Side;
  reach := Sqr(Sin(Pi * Time / cPressTime)) * (Poke.Depth + 0.03) - (cFinger + 0.03);
  X := Home.x[m] * (1 - share) + Home.x[m + cCols] * share + inwards * Cos(Poke.Angle) * reach;
  Y := Home.y[m] * (1 - share) + Home.y[m + cCols] * share - Sin(Poke.Angle) * reach;
end;

// One poke: how far every spring is stretched at every reading, while the finger presses and while the pen draws.
function Wobble(const Poke: TPoke; const Material: TMaterial): TStretches;
var
  Body: TBody;
  fx, fy: array[0..cMasses - 1] of double;
  r, step, i: integer;
  time, dt, fingerX, fingerY, dx, dy, d, force, motion: double;
  atRest: boolean;
begin
  SetLength(Result, cReads, Length(Springs));
  Body := Home;
  time := 0;
  dt := 1 / (cReadRate * Material.StepsPerRead);
  atRest := false;
  for r := 0 to cReads - 1 do
  begin
    for i := 0 to High(Springs) do
      with Springs[i] do Result[r, i] := Hypot(Body.x[a] - Body.x[b], Body.y[a] - Body.y[b]) - Rest;
    if atRest then continue;
    for step := 1 to Material.StepsPerRead do
    begin
      for i := 0 to cMasses - 1 do
      begin
        fx[i] := -Material.AirDrag * Body.vx[i];
        fy[i] := -Material.AirDrag * Body.vy[i];
      end;
      for i := 0 to High(Springs) do
        with Springs[i] do
        begin
          dx := Body.x[b] - Body.x[a];
          dy := Body.y[b] - Body.y[a];
          d := Sqrt(dx * dx + dy * dy);
          dx := dx / d;
          dy := dy / d;
          force := Material.Stiffness * Stiffness * (d - Rest)
            + Material.SpringDrag * ((Body.vx[b] - Body.vx[a]) * dx + (Body.vy[b] - Body.vy[a]) * dy);
          fx[a] := fx[a] + force * dx; fy[a] := fy[a] + force * dy;
          fx[b] := fx[b] - force * dx; fy[b] := fy[b] - force * dy;
        end;
      for i := 0 to High(Triangles) do
        with Triangles[i] do
        begin
          d := 0.5 * ((Body.x[b] - Body.x[a]) * (Body.y[c] - Body.y[a]) - (Body.x[c] - Body.x[a]) * (Body.y[b] - Body.y[a]));
          force := -0.5 * Material.Stiffness * cPressure * (d - Area) / cTypicalArea;
          fx[a] := fx[a] + force * (Body.y[b] - Body.y[c]); fy[a] := fy[a] + force * (Body.x[c] - Body.x[b]);
          fx[b] := fx[b] + force * (Body.y[c] - Body.y[a]); fy[b] := fy[b] + force * (Body.x[a] - Body.x[c]);
          fx[c] := fx[c] + force * (Body.y[a] - Body.y[b]); fy[c] := fy[c] + force * (Body.x[b] - Body.x[a]);
        end;
      if time < cPressTime then
      begin
        FingerAt(Poke, time, fingerX, fingerY);
        for i := cCols to cMasses - 1 do
        begin
          dx := Body.x[i] - fingerX;
          dy := Body.y[i] - fingerY;
          d := Sqrt(dx * dx + dy * dy);
          if d >= cFinger then continue;
          fx[i] := fx[i] + cTouch * (cFinger - d) * dx / d;
          fy[i] := fy[i] + cTouch * (cFinger - d) * dy / d;
        end;
      end;
      for i := cCols to cMasses - 1 do
      begin
        Body.vx[i] := Body.vx[i] + dt * fx[i]; Body.vy[i] := Body.vy[i] + dt * fy[i];
        Body.x[i] := Body.x[i] + dt * Body.vx[i]; Body.y[i] := Body.y[i] + dt * Body.vy[i];
      end;
      time := time + dt;
    end;
    if time < cPressTime + 0.1 then continue;
    motion := 0;                                     // a block that has come to rest needs no more computing
    for i := 0 to cMasses - 1 do motion := motion + Sqr(Body.vx[i]) + Sqr(Body.vy[i]);
    atRest := motion < 1e-14;
  end;
end;

type
  // Simulates a list of pokes on all CPU cores; the pokes do not depend on each other.
  TWobbler = class
  private
    FMaterial: TMaterial;
    FPokes: TPokes;
    FWobbles: TWobbles;
    procedure SimulateShare(Index, ThreadCount: integer);
  public
    procedure Collect(Count: integer; const Material: TMaterial; out Pokes: TPokes; out Wobbles: TWobbles);
  end;

procedure TWobbler.SimulateShare(Index, ThreadCount: integer);
var
  i: integer;
begin
  i := Index;
  while i < Length(FPokes) do
  begin
    FWobbles[i] := Wobble(FPokes[i], FMaterial);
    Inc(i, ThreadCount);
  end;
end;

procedure TWobbler.Collect(Count: integer; const Material: TMaterial; out Pokes: TPokes; out Wobbles: TWobbles);
var
  i: integer;
begin
  FMaterial := Material;
  SetLength(FPokes, Count);
  for i := 0 to Count - 1 do FPokes[i] := RandomPoke(i mod 2);
  FWobbles := nil;
  SetLength(FWobbles, Count);
  CreateNeuralThreadListIfRequired();
  fNTL.StartProc(@SimulateShare);
  Pokes := Copy(FPokes);
  Wobbles := FWobbles;
end;

// The springs' typical (root mean square) stretch between two readings.
function TypicalStretch(const Wobbles: TWobbles; FirstRead, LastRead: integer): double;
var
  i, r, k: integer;
  sum: double;
begin
  sum := 0;
  for i := 0 to High(Wobbles) do
    for r := FirstRead to LastRead do
      for k := 0 to High(Springs) do sum := sum + Sqr(double(Wobbles[i][r, k]));
  Result := Sqrt(sum / (Length(Wobbles) * double(LastRead - FirstRead + 1) * Length(Springs)));
end;

// ---- the one trained layer -------------------------------------------------------------------------------------------

// One noisy reading: the first half of the signals are the stretched springs, the second half the squashed ones.
procedure ReadSensors(const Stretch: array of single; Noise, Scale: double; Signals: TNNetVolume);
var
  k: integer;
  s: double;
begin
  for k := 0 to High(Springs) do
  begin
    s := (Stretch[k] + RandG(0, Noise)) * Scale;
    Signals.FData[k] := Max(s, 0);
    Signals.FData[Length(Springs) + k] := Max(-s, 0);
  end;
end;

// Ridge regression: solves (S'S / rows + ridge) W = S'T / rows, with S the signals (and a 1 for the bias), T the pen.
function FitReadout(const Pokes: TPokes; const Wobbles: TWobbles; Noise, Scale: double): TNNet;
var
  inputs, n, i, r, p, q, o, rows: integer;
  A, B, OnePoke: array of TNeuralFloat;
  SumA, SumB: array of double;
  Signals: TNNetVolume;
begin
  inputs := 2 * Length(Springs);
  n := inputs + 1;
  SetLength(A, n * n); SetLength(OnePoke, n * n); SetLength(SumA, n * n);
  SetLength(B, n * cOutputs); SetLength(SumB, n * cOutputs);
  Signals := TNNetVolume.Create(n);
  Signals.FData[inputs] := 1;
  rows := 0;
  for i := 0 to High(Pokes) do
  begin
    FillChar(OnePoke[0], Length(OnePoke) * SizeOf(TNeuralFloat), 0);
    r := i mod 3;                                    // every third reading is plenty
    while r < cReads do
    begin
      ReadSensors(Wobbles[i][r], Noise, Scale, Signals);
      for p := 0 to n - 1 do
      begin
        if Signals.FData[p] = 0 then continue;
        // S'S is symmetric: only its upper half is summed
        TNNetVolume.MulAdd(TNeuralFloatArrPtr(@OnePoke[p * n + p]), TNeuralFloatArrPtr(@Signals.FData[p]), Signals.FData[p], n - p);
        for o := 0 to cOutputs - 1 do
          SumB[p * cOutputs + o] := SumB[p * cOutputs + o] + Signals.FData[p] * Wanted(Pokes[i].Side, r, o);
      end;
      Inc(rows);
      Inc(r, 3);
    end;
    for p := 0 to High(SumA) do SumA[p] := SumA[p] + OnePoke[p];
  end;
  Signals.Free;
  for p := 0 to n - 1 do
    for q := p to n - 1 do
    begin
      A[p * n + q] := SumA[p * n + q] / rows + cRidge * Ord((p = q) and (p < inputs));      // no ridge on the bias
      A[q * n + p] := A[p * n + q];
    end;
  for p := 0 to High(B) do B[p] := SumB[p] / rows;
  if not NeuralLinearSolve(A, B, n, cOutputs) then raise Exception.Create('The practice gave the network no solution.');

  Result := TNNet.Create();
  Result.AddLayer([TNNetInput.Create(inputs), TNNetFullConnectLinear.Create(cOutputs)]);
  for o := 0 to cOutputs - 1 do
  begin
    for q := 0 to inputs - 1 do Result.GetLastLayer().Neurons[o].Weights.FData[q] := B[q * cOutputs + o];
    Result.GetLastLayer().Neurons[o].BiasWeight := B[inputs * cOutputs + o];
  end;
end;

// ---- the test ----------------------------------------------------------------------------------------------------------

function Draw(Readout: TNNet; const Stretches: TStretches; Noise, Scale: double): TPenPath;
var
  r, o: integer;
  Signals: TNNetVolume;
begin
  Signals := TNNetVolume.Create(2 * Length(Springs));
  for r := 0 to cDrawReads - 1 do
  begin
    ReadSensors(Stretches[cPressReads + r], Noise, Scale, Signals);
    Readout.Compute(Signals);
    for o := 0 to cOutputs - 1 do Result[r, o] := Readout.GetLastLayer().Output.FData[o];
  end;
  Signals.Free;
end;

// MeanError: the mean distance to the wanted pen position while the pen should be down (the drawings are about 1 wide).
// PenRight: the share of the time with the pen rightly down or up.
procedure Judge(const Pen, Truth: TPenPath; out MeanError, PenRight: double);
var
  r, down: integer;
begin
  MeanError := 0; PenRight := 0; down := 0;
  for r := 0 to cDrawReads - 1 do
  begin
    if (Pen[r, cPenDown] > 0.5) = (Truth[r, cPenDown] > 0.5) then PenRight := PenRight + 1 / cDrawReads;
    if Truth[r, cPenDown] < 0.5 then continue;
    MeanError := MeanError + Hypot(Pen[r, cPenX] - Truth[r, cPenX], Pen[r, cPenY] - Truth[r, cPenY]);
    Inc(down);
  end;
  MeanError := MeanError / down;
end;

function OnScreen(const Pen: TPenPath): TScreen;
var
  r, k, x, y: integer;
begin
  for y := 0 to cShowRows - 1 do Result[y] := StringOfChar(' ', cShowCols);
  for r := 0 to cDrawReads - 2 do
    if (Pen[r, cPenDown] > 0.5) and (Pen[r + 1, cPenDown] > 0.5) then
      for k := 0 to 3 do                             // points between two readings close the gaps
      begin
        x := Round((Pen[r, cPenX] + k / 4 * (Pen[r + 1, cPenX] - Pen[r, cPenX]) + 0.55) / 1.1 * (cShowCols - 1));
        y := Round((0.55 - Pen[r, cPenY] - k / 4 * (Pen[r + 1, cPenY] - Pen[r, cPenY])) / 1.0 * (cShowRows - 1));
        if InRange(x, 0, cShowCols - 1) and InRange(y, 0, cShowRows - 1) then Result[y][x + 1] := '#';
      end;
end;

// ---- the page ----------------------------------------------------------------------------------------------------------

// The block at rest and how its masses are linked, for the script of the page.
function JsonBlock(): string;
var
  Places, Links, Corners: array of single;
  i: integer;
begin
  SetLength(Places, 2 * cMasses);
  for i := 0 to cMasses - 1 do
  begin
    Places[2 * i] := Home.x[i];
    Places[2 * i + 1] := Home.y[i];
  end;
  SetLength(Links, 3 * Length(Springs));
  for i := 0 to High(Springs) do
  begin
    Links[3 * i] := Springs[i].a;
    Links[3 * i + 1] := Springs[i].b;
    Links[3 * i + 2] := Springs[i].Stiffness;
  end;
  SetLength(Corners, 3 * Length(Triangles));
  for i := 0 to High(Triangles) do
  begin
    Corners[3 * i] := Triangles[i].a;
    Corners[3 * i + 1] := Triangles[i].b;
    Corners[3 * i + 2] := Triangles[i].c;
  end;
  Result := Format('"columns":%d,"rows":%d,"home":%s,"springs":%s,"triangles":%s',
    [cCols, cRows, JsonSingles(Places), JsonSingles(Links), JsonSingles(Corners)]);
end;

// The wanted pen paths: x, y and pen down for each reading, first the cat, then the fish.
function JsonDrawings(): string;
var
  Values: array of single;
  side, r, o: integer;
begin
  SetLength(Values, 2 * cDrawReads * cOutputs);
  for side := 0 to 1 do
    for r := 0 to cDrawReads - 1 do
      for o := 0 to cOutputs - 1 do Values[(side * cDrawReads + r) * cOutputs + o] := Drawings[side][r, o];
  Result := JsonSingles(Values);
end;

// The results of one test. The page moves the pen with the network only if there is one here.
function JsonArm(Readout: TNNet; Noise, Scale: double; const TestResult: TResult): string;
begin
  Result := Format('"noise":%s,"scale":%s,"good":%d,"rightAnimal":%d,"error":%s',
    [JsonNumber(Noise, 12), JsonNumber(Scale, 9), TestResult.Good, TestResult.RightAnimal, JsonNumber(100 * TestResult.Error, 1)]);
  if Readout <> nil then Result := Result + ',"net":' + JsonNet(Readout);
  Result := '{' + Result + '}';
end;

// ---- the output on the screen ------------------------------------------------------------------------------------------

procedure PrintProblem(TrainCount: integer);
begin
  WriteLn(cTitle);
  WriteLn;
  WriteLn('The problem');
  Say('  ', cProblem);
  WriteLn;
  Say('  ', cTask);
  WriteLn;
  WriteLn('The practice', IfThen(TrainCount >= 100, ' (some minutes)', ''));
  Say('  ', Format('There are two simulated blocks: a jelly, and a block of wood, which is 100 times stiffer. ' +
    'Each one is made of %d small weights, joined by %d springs.', [cMasses, Length(Springs)]));
  Say('  ', Format('A network with one layer moves the pen. It practises with each block: %d %s, each a little different. ' +
    'Only the network is trained, not the blocks.', [TrainCount, IfThen(TrainCount = 1, 'poke', 'pokes')]));
  WriteLn;
end;

procedure Progress(const Text: string);
begin
  Write(Text);
  Flush(Output);
end;

procedure PrintScreens(const Heading: string; const TestResult: TResult);
var
  first, last, y: integer;

  function IsEmpty(Row: integer): boolean;
  begin
    Result := Trim(TestResult.Screens[0][Row] + TestResult.Screens[1][Row]) = '';
  end;

begin
  WriteLn;
  WriteLn('  ', Heading);
  first := 0;
  last := cShowRows - 1;
  while (first < last) and IsEmpty(first) do Inc(first);
  while (last > first) and IsEmpty(last) do Dec(last);
  for y := first to last do WriteLn(TrimRight('  ' + TestResult.Screens[0][y] + ' | ' + TestResult.Screens[1][y]));
end;

procedure PrintTest(const Results: TResults);

  procedure PrintRow(const Name: string; const TestResult: TResult);
  begin
    WriteLn(Format('  %-8s%4d of %d%9d of %d%14.1f %%', [Name, TestResult.Good, cTestPokes, TestResult.RightAnimal, cTestPokes, 100 * TestResult.Error]));
  end;

begin
  WriteLn(Format('The test: %d new pokes for each block', [cTestPokes]));
  Say('  ', Format('A drawing is good if the pen is on average less than %.0f %% of the drawing''s width away from the wanted animal, ' +
    'nearer to it than to the other one, and up or down at the right moments.', [100 * cGoodError]));
  WriteLn;
  WriteLn('              good     nearer to the    average distance');
  WriteLn('            drawings    right animal    (small is good)');
  PrintRow('Wood', Results[arWood]);
  PrintRow('Jelly', Results[arJelly]);
  WriteLn;
  Say('  ', Format('A pen that only guesses is nearer to the right animal about %d times. With sensors that feel even the tiny bends of the wood, ' +
    '%d of %d drawings were good.', [cTestPokes div 2, Results[arWoodFine].Good, cTestPokes]));
  PrintScreens('Wood, first poke on the left (wanted: a cat) and on the right (wanted: a fish)', Results[arWood]);
  PrintScreens('Jelly, the same two pokes', Results[arJelly]);
  WriteLn;
end;

procedure PrintConclusion(const Results: TResults);
begin
  WriteLn('What follows');
  if (Results[arJelly].Good >= 80) and (Results[arWood].Good <= 20) and (Results[arWoodFine].Good <= 20) then
  begin
    Say('  ', 'The wood is still again almost at once. Then left and right, early and late all feel the same, so the pen cannot know what to draw.');
    Say('  ', 'The jelly goes on wobbling, and the wobble tells which side was poked, and how long ago. ' +
      'So the pen needs no memory of its own: the jelly is its memory.');
  end
  else
    Say('  ', Format('This run gives no clear answer: the pen made %d good drawings with the jelly and %d with the wood. Another run can end differently.',
      [Results[arJelly].Good, Results[arWood].Good]));
  WriteLn;
end;

var
  Pokes, NewPokes: TPokes;
  Wobbles, NewWobbles: TWobbles;
  Wobbler: TWobbler;
  Readout: TNNet;
  Pen: TPenPath;
  Results: TResults;
  Arm: TArm;
  seed, trainCount, i: integer;
  noise, stretch, scale, distance, penRight, otherError, otherPen: double;
  ArmsData: string;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  seed := StrToIntDef(ParamStr(1), 1);
  trainCount := Max(1, StrToIntDef(ParamStr(2), 200));
  MakeDrawings();
  RandSeed := 1000 * seed;
  BuildBlock();
  PrintProblem(trainCount);
  Results := Default(TResults);
  Wobbler := TWobbler.Create();
  ArmsData := '';
  for Arm in TArm do
  begin
    if Arm <> arWoodFine then                        // that one uses the wobbles of the wood again
    begin
      Progress(IfThen(Arm = arJelly, '  The jelly: the finger pokes', '  The wood: the finger pokes'));
      RandSeed := 1000 * seed + 1;                   // both blocks get exactly the same pokes
      Wobbler.Collect(trainCount, cMaterials[Arm], Pokes, Wobbles);
      Wobbler.Collect(cTestPokes, cMaterials[Arm], NewPokes, NewWobbles);
      stretch := TypicalStretch(Wobbles, cPressReads, cReads - 1);
    end;
    if Arm <> arWood then noise := cNoise * stretch;           // the plain wood has the jelly's sensors
    scale := 1 / Max(stretch, noise);                          // signals of about 1
    RandSeed := 1000 * seed + 2;
    Progress(IfThen(Arm = arWoodFine, '  The wood with finer sensors: the network learns', ', the network learns'));
    Readout := FitReadout(Pokes, Wobbles, noise, scale);
    Progress(', the pen draws');
    with Results[Arm] do
    begin
      for i := 0 to cTestPokes - 1 do
      begin
        Pen := Draw(Readout, NewWobbles[i], noise, scale);
        if i < 2 then Screens[i] := OnScreen(Pen);
        Judge(Pen, Drawings[NewPokes[i].Side], distance, penRight);
        Judge(Pen, Drawings[1 - NewPokes[i].Side], otherError, otherPen);
        Inc(RightAnimal, Ord(distance < otherError));
        Inc(Good, Ord((distance < otherError) and (distance < cGoodError) and (penRight >= cGoodPen)));
        Error := Error + distance / cTestPokes;
      end;
    end;
    WriteLn('.');
    if Arm = arWoodFine then FreeAndNil(Readout);              // on the page, the wood has the jelly's sensors
    AddItem(ArmsData, JsonArm(Readout, noise, scale, Results[Arm]));
    Readout.Free;
  end;
  Wobbler.Free;
  WriteLn;
  PrintTest(Results);
  PrintConclusion(Results);
  WriteLn('Poke the jelly yourself.');
  SavePage('JellyReservoir.html', PageText(cTitle, 'jellyView',
    Format('{"title":%s,"problem":%s,"task":%s,%s,"drawings":%s,"trainPokes":%d,"testPokes":%d,"arms":[%s]}',
    [JsonText(cTitle), JsonText(cProblem), JsonText(cTask), JsonBlock(), JsonDrawings(), trainCount, cTestPokes, ArmsData]), 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
