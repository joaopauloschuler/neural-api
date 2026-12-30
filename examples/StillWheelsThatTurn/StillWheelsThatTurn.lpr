program StillWheelsThatTurn;
(*
Still pictures that seem to turn, painted by a small network that nobody told how.

The eye is a network that sees movement. It learns from random clouds, mosaics, bars and leaves which way and how fast they move. What it
gets of a picture comes through a gate that is slow for weak contrast and quick for strong contrast, as measured in the visual cortex of
monkeys (Conway, Kitaoka, Yazdanbakhsh, Pack and Livingstone, 2005), and then through overlapping receptive fields. It never gets a wheel or
anything that repeats.

The painter is a tiny network that gets a place within a pattern that repeats and gives a gray for it. It learns through the frozen eye, only
to make the eye say: this moves to the right. The picture never moves. It arrives at black, dark gray, white, light gray: the order that makes
people see wheels turn, too.

Usage: StillWheelsThatTurn [ROUNDS]        lessons of each eye, 16 looks each, 2500 rounds by default

At the end it writes StillWheelsThatTurn.html, a page where a visitor looks at the wheels, asks the eye and lets a painter learn.

Coded by Claude (AI).
Copyright (C) 2026 Joao Paulo Schwarz Schuler

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
any later version.
*)
{$mode objfpc}{$H+}

{$R wheelview.res}

uses {$IFDEF UNIX} cthreads, {$ENDIF} Classes, SysUtils, Math, neuralnetwork, neuralvolume, neuralthread, examplepage, examplenet;

const
  SIDE = 16;                            // receptive fields along each side of the patch that is seen
  FINE = 4;                             // points of the picture from one field to the next
  EDGE = 6;                             // a field also sees this many points on each side of its own four
  WIDE = SIDE * FINE + 2 * EDGE;        // points along each side of what they all see together
  SPAN = FINE + 2 * EDGE;
  MOMENTS = 6;                          // looks after a jump
  LOOK_MS: array[0..MOMENTS - 1] of single = (5, 10, 15, 20, 30, 40);
  STEP_MS = 2.5;
  FAST = 8.0;                           // ms, the gate of a point with full contrast
  SLOW = 32.0;                          // ms, the gate of a point with hardly any
  JUMP = 32;                            // points, the farthest jump of the eye along each side
  WORLD = 128;                          // a random picture; it goes on at the other side
  VMAX = 4.0;                           // points in 10 ms, the fastest movement it learns
  STILLS = 0.3;                         // of the lessons stand quite still
  TILE_LO = 8;                          // points, how wide the tiles are that the painter's pictures are judged with
  TILE_HI = 16;
  EYE_COUNT = 4;
  PAINTER_COUNT = 2;                         // for each eye
  PRACTICE = 200;                       // rounds for each painter
  JUMPS = 16;                           // of the eye, in a round of a painter
  BATCH = 16;                           // looks in a lesson of an eye
  JUDGE_LOOKS = 300;                    // the mean of as many answers counts

type
  { Random numbers that need no global state. }
  TDice = object
    S: QWord;
    procedure Start(Seed: QWord);
    function One(): double;
    function Within(a, b: double): double;
    function Below(K: integer): integer;
    function Bell(): double;
  end;

  TPatch = array[0..WIDE * WIDE - 1] of single;
  TSeen = array[0..SIDE * SIDE * MOMENTS - 1] of single;             // the looks of a field side by side
  TWorld = array[0..WORLD * WORLD - 1] of single;
  TGrays = array of single;                                          // luminances, 0 black, 1 white
  TSlope = array of double;

  TEye = class
    Net: TNNet;
    Dice: TDice;
    EvenGate: boolean;                  // every contrast takes equally long
    Field: array[0..SPAN - 1] of single;                            // how much each point counts in a field
    Noise, Slowness: single;            // Slowness: how much later the six looks come
    constructor Create(Seed: integer; AEvenGate: boolean = False; Blur: single = 8; ASlowness: single = 1; ANoise: single = 0.04);
    destructor Destroy; override;
    procedure Learn(Rounds: integer);
    // The eye lands on a still row of tiles that repeats G; each is Tile points wide. Its answer, 1 is the fastest movement it knows.
    function LookAtRow(const G: TGrays; Tile: single; Slope: TSlope = nil): double;
    function Judge(const G: TGrays; Looks: integer; Tile: single = 0): double;
  private
    Input, Wish: TNNetVolume;
    W: TWorld;
    Used: integer;
    function Rise(Contrast: single; Look: integer): single;
    procedure Gather(const U: TPatch; Look: integer; out Seen: TSeen);
    procedure Lesson(out Vx, Vy: single; out Seen: TSeen);
    procedure Show(const Seen: TSeen);
    procedure Answer(const Seen: TSeen; out X, Y: single);
    procedure Center(var U: TPatch);
  end;

  { A place within the pattern in, a gray out. }
  TPainter = class
    Net: TNNet;
    Grays: TGrays;
    Round_, Seed: integer;
    constructor Create(ASeed, Places: integer);
    destructor Destroy; override;
    procedure Paint;
    procedure Practise(Eye: TEye);
  private
    Where, Wish: TNNetVolume;
  end;

  { Every eye learns in a thread of its own, then two painters practise with it. }
  TSchool = class
    Eyes: array[0..EYE_COUNT - 1] of TEye;
    Painters: array[0..EYE_COUNT - 1, 0..PAINTER_COUNT - 1] of TPainter;
    First: array[0..EYE_COUNT - 1, 0..PAINTER_COUNT - 1] of TGrays;
    Lessons: integer;
    procedure Run(Index, Threads: integer);
  end;

procedure TDice.Start(Seed: QWord);
var i: integer;
begin
  S := QWord(88172645463325252) xor (Seed * QWord(11400714819323198485));
  if S = 0 then S := 1;
  for i := 1 to 20 do One();
end;

function TDice.One(): double;
begin
  S := S xor (S shl 13); S := S xor (S shr 7); S := S xor (S shl 17);
  Result := S shr 11;
  Result := Result / 9007199254740992.0;
end;

function TDice.Within(a, b: double): double;
begin
  Result := a + (b - a) * One();
end;

function TDice.Below(K: integer): integer;
begin
  Result := Min(K - 1, Trunc(K * One()));
end;

function TDice.Bell(): double;
begin
  Result := Sqrt(-2 * Ln(1 - One())) * Cos(2 * Pi * One());
end;

// ---- random pictures ---------------------------------------------------------------------------------------------------------------------

// Clouds, a mosaic, bars or leaves, of any size and brightness, never with anything that repeats.
procedure RandomWorld(var Dice: TDice; out W: TWorld);
var
  i, j, k, n, x, y, Best: integer; Px, Py, Pr, Pg: array[0..79] of single; Square: array[0..79] of boolean; a, d, Near, Lo, Hi, Size, Mid, Range: single;

  function Wrap(d: single): single;
  begin
    Result := d - WORLD * Round(d / WORLD);
  end;

  procedure Blur(r: integer);
  var i, j, k, q: integer; T: TWorld; Sum: single;
  begin
    for q := 0 to 1 do                                                                 // along the rows, then turned over, twice
    begin
      for j := 0 to WORLD - 1 do
      begin
        Sum := 0; for k := -r to r do Sum := Sum + W[j * WORLD + (k and (WORLD - 1))];
        for i := 0 to WORLD - 1 do begin T[i * WORLD + j] := Sum; Sum := Sum + W[j * WORLD + ((i + r + 1) and (WORLD - 1))] - W[j * WORLD + ((i - r) and (WORLD - 1))]; end;
      end;
      W := T;
    end;
  end;

begin
  Size := Exp(Dice.Within(Ln(3), Ln(16)));
  case Dice.Below(4) of
    0: begin
      for i := 0 to High(W) do W[i] := Dice.Bell();
      n := Max(1, Round(Size / 3)); Blur(n); Blur(n);
    end;
    1: begin
      n := EnsureRange(Round(Sqr(WORLD / (2 * Size))), 6, 60);
      for k := 0 to n - 1 do begin Px[k] := Dice.Within(0, WORLD); Py[k] := Dice.Within(0, WORLD); Pg[k] := Dice.One(); end;
      for j := 0 to WORLD - 1 do for i := 0 to WORLD - 1 do
      begin
        Near := 1E9; Best := 0;
        for k := 0 to n - 1 do begin d := Sqr(Wrap(i - Px[k])) + Sqr(Wrap(j - Py[k])); if d < Near then begin Near := d; Best := k; end; end;
        W[j * WORLD + i] := Pg[Best];
      end;
    end;
    2: begin
      a := Dice.Within(0, 2 * Pi); d := -WORLD;
      for k := 0 to 79 do begin Px[k] := d; d := d + Size * Dice.Within(0.4, 1.8); Pg[k] := Dice.One(); end;
      for j := 0 to WORLD - 1 do for i := 0 to WORLD - 1 do
      begin
        d := (i - WORLD / 2) * Cos(a) + (j - WORLD / 2) * Sin(a); k := 0; while (k < 79) and (Px[k] < d) do Inc(k);
        W[j * WORLD + i] := Pg[k];
      end;
    end;
    else begin
      for i := 0 to High(W) do W[i] := 0.5;
      for k := 0 to 79 do begin Px[k] := Dice.Within(0, WORLD); Py[k] := Dice.Within(0, WORLD); Pr[k] := Size * Dice.Within(0.4, 1.5); Pg[k] := Dice.One(); Square[k] := Dice.Below(2) = 0; end;
      for k := 0 to 79 do for y := Floor(-Pr[k]) to Ceil(Pr[k]) do for x := Floor(-Pr[k]) to Ceil(Pr[k]) do
        if Square[k] or (x * x + y * y <= Pr[k] * Pr[k]) then W[((Round(Py[k]) + y) and (WORLD - 1)) * WORLD + ((Round(Px[k]) + x) and (WORLD - 1))] := Pg[k];
    end;
  end;
  Lo := 1E9; Hi := -1E9; for i := 0 to High(W) do begin Lo := Min(Lo, W[i]); Hi := Max(Hi, W[i]); end;
  Range := Dice.Within(0.3, 1); Mid := Dice.Within(Range / 2, 1 - Range / 2);
  for i := 0 to High(W) do W[i] := Mid + Range * ((W[i] - Lo) / Max(1E-6, Hi - Lo) - 0.5);
end;

// ---- the eye ------------------------------------------------------------------------------------------------------------------------------

constructor TEye.Create(Seed: integer; AEvenGate: boolean; Blur: single; ASlowness: single; ANoise: single);
var i: integer; Sum: single;
begin
  EvenGate := AEvenGate; Slowness := ASlowness; Noise := ANoise; Dice.Start(Seed); RandSeed := Seed; Used := 0;
  Sum := 0; for i := 0 to SPAN - 1 do begin Field[i] := Max(0, Blur - Abs(i + 0.5 - SPAN / 2)); Sum := Sum + Field[i]; end; for i := 0 to SPAN - 1 do Field[i] := Field[i] / Sum;
  Net := TNNet.Create();
  Net.AddLayer(TNNetInput.Create(SIDE, SIDE, MOMENTS).EnableErrorCollection);
  Net.AddLayer(TNNetConvolutionReLU.Create(24, 5, 0, 1));
  Net.AddLayer(TNNetConvolutionReLU.Create(24, 3, 0, 2));
  Net.AddLayer(TNNetConvolutionReLU.Create(24, 3, 0, 1));
  Net.AddLayer(TNNetFullConnectReLU.Create(16));
  Net.AddLayer(TNNetFullConnectLinear.Create(2));
  Net.SetL2Decay(0); Net.SetBatchUpdate(True);
  for i := 0 to Net.GetLastLayerIdx() do Net.Layers[i].InitAdam(0.9, 0.999, 1E-8);
  Input := TNNetVolume.Create(SIDE, SIDE, MOMENTS); Wish := TNNetVolume.Create(2, 1, 1);
end;

destructor TEye.Destroy;
begin
  Wish.Free; Input.Free; Net.Free;
  inherited;
end;

// How much of the old value is left at a look, if the contrast does not change.
function TEye.Rise(Contrast: single; Look: integer): single;
var Tau: single;
begin
  if EvenGate then Tau := (FAST + SLOW) / 2 else Tau := SLOW + (FAST - SLOW) * Min(1, Abs(Contrast));
  Result := Power(1 - STEP_MS / Tau, Slowness * LOOK_MS[Look] / STEP_MS);
end;

procedure TEye.Center(var U: TPatch);
var i: integer; Mean: single;
begin
  Mean := 0; for i := 0 to High(U) do Mean := Mean + U[i]; Mean := Mean / Length(U);
  for i := 0 to High(U) do U[i] := EnsureRange(2 * (U[i] - Mean), -1, 1);
end;

procedure TEye.Gather(const U: TPatch; Look: integer; out Seen: TSeen);
var T: array[0..WIDE - 1, 0..SIDE - 1] of single; i, j, k: integer; Sum: single;
begin
  for j := 0 to WIDE - 1 do for i := 0 to SIDE - 1 do begin Sum := 0; for k := 0 to SPAN - 1 do Sum := Sum + Field[k] * U[j * WIDE + i * FINE + k]; T[j, i] := Sum; end;
  for j := 0 to SIDE - 1 do for i := 0 to SIDE - 1 do
  begin Sum := 0; for k := 0 to SPAN - 1 do Sum := Sum + Field[k] * T[j * FINE + k, i]; Seen[(j * SIDE + i) * MOMENTS + Look] := Sum + Noise * Dice.Bell(); end;
end;

// The eye lands somewhere on a random picture that moves by (Vx, Vy) points in 10 ms, or stands still. Before, it was elsewhere on it, or shut.
procedure TEye.Lesson(out Vx, Vy: single; out Seen: TSeen);
var U, C: TPatch; X0, Y0, t, a: single; i, s, m: integer;

  procedure Cut(x, y: single);
  var i, j, ix, iy, x1, r0, r1: integer; a, b, d, e: single;
  begin
    ix := Floor(x); iy := Floor(y); x := x - ix; y := y - iy; a := (1 - x) * (1 - y); b := x * (1 - y); d := (1 - x) * y; e := x * y;
    for j := 0 to WIDE - 1 do
    begin
      r0 := ((iy + j) and (WORLD - 1)) * WORLD; r1 := ((iy + j + 1) and (WORLD - 1)) * WORLD;
      for i := 0 to WIDE - 1 do
      begin
        x1 := (ix + i) and (WORLD - 1); C[j * WIDE + i] := a * W[r0 + x1] + d * W[r1 + x1]; x1 := (x1 + 1) and (WORLD - 1);
        C[j * WIDE + i] := C[j * WIDE + i] + b * W[r0 + x1] + e * W[r1 + x1];
      end;
    end;
    Center(C);
  end;

begin
  if Used mod 8 = 0 then RandomWorld(Dice, W);
  Inc(Used); Vx := 0; Vy := 0;
  if Dice.One() >= STILLS then begin a := Dice.Within(0, 2 * Pi); t := Dice.Within(0, VMAX); Vx := t * Cos(a); Vy := t * Sin(a); end;
  X0 := Dice.Within(0, WORLD); Y0 := Dice.Within(0, WORLD);
  if Dice.Below(2) = 0 then FillChar(U, SizeOf(U), 0) else begin Cut(X0 + Dice.Within(-JUMP, JUMP), Y0 + Dice.Within(-JUMP, JUMP)); U := C; end;
  s := 0; m := 0;
  while m < MOMENTS do
  begin
    t := s * STEP_MS / 10; if (s = 0) or (Vx <> 0) or (Vy <> 0) then Cut(X0 - Vx * t, Y0 - Vy * t);
    if EvenGate then for i := 0 to High(U) do U[i] := U[i] + (C[i] - U[i]) * (STEP_MS * 2 / (FAST + SLOW))
    else for i := 0 to High(U) do U[i] := U[i] + (C[i] - U[i]) * STEP_MS / (SLOW + (FAST - SLOW) * Abs(C[i]));
    Inc(s);
    if s * STEP_MS >= Slowness * LOOK_MS[m] - 0.01 then begin Gather(U, m, Seen); Inc(m); end;
  end;
  Vx := Vx / 2; Vy := Vy / 2;
end;

// The first look as it is, then what differs from one look to the next.
procedure TEye.Show(const Seen: TSeen);
var i, m: integer;
begin
  for i := 0 to SIDE * SIDE - 1 do
  begin Input.FData[i * MOMENTS] := 2 * Seen[i * MOMENTS]; for m := 1 to MOMENTS - 1 do Input.FData[i * MOMENTS + m] := 5 * (Seen[i * MOMENTS + m] - Seen[i * MOMENTS + m - 1]); end;
  Net.Compute(Input);
end;

procedure Mirror(var Seen: TSeen);
var i, j, m, a, b: integer; t: single;
begin
  for j := 0 to SIDE - 1 do for i := 0 to SIDE div 2 - 1 do for m := 0 to MOMENTS - 1 do
  begin a := (j * SIDE + i) * MOMENTS + m; b := (j * SIDE + SIDE - 1 - i) * MOMENTS + m; t := Seen[a]; Seen[a] := Seen[b]; Seen[b] := t; end;
end;

procedure TEye.Answer(const Seen: TSeen; out X, Y: single);
var T: TSeen; X1, Y1: single;
begin
  T := Seen; Mirror(T); Show(T); X1 := Net.GetLastLayer.Output.FData[0]; Y1 := Net.GetLastLayer.Output.FData[1];
  Show(Seen); X := (Net.GetLastLayer.Output.FData[0] - X1) / 2; Y := (Net.GetLastLayer.Output.FData[1] + Y1) / 2;
end;

procedure TEye.Learn(Rounds: integer);
const RATE = 0.002;
var r, b, k: integer; Vx, Vy, X, Y: single; Seen: TSeen;
begin
  for r := 0 to Rounds - 1 do
  begin
    Net.SetLearningRate(1, 0); Net.ClearDeltas(); Net.ClearTime();
    for b := 1 to BATCH do
    begin
      Lesson(Vx, Vy, Seen); Answer(Seen, X, Y); X := X - Vx; Y := Y - Vy;
      for k := 0 to 1 do
      begin
        if k = 1 then begin Mirror(Seen); Show(Seen); X := -X; end;
        Wish.FData[0] := Net.GetLastLayer.Output.FData[0] - X; Wish.FData[1] := Net.GetLastLayer.Output.FData[1] - Y; Net.Backpropagate(Wish);
      end;
    end;
    Net.SetLearningRate(RATE * Min(1, 2 * (1 - r / Rounds)) * Min(1, (r + 1) / 100), 0); Net.CalcAdamDelta(); Net.UpdateWeightsAdam();
  end;
end;

function TEye.LookAtRow(const G: TGrays; Tile: single; Slope: TSlope): double;
var
  Seen: TSeen; U: TPatch; i, j, k, n, m, s, q: integer; X0, Jx, e, d, p, c, c0, X, Y, Aim: single; Blink: boolean;
  Now, Before: array[0..WIDE - 1] of single; Wn, Wb: array[0..WIDE - 1, 0..31] of single; Eu: array[0..WIDE - 1] of single; Er: array[0..SIDE - 1, 0..MOMENTS - 1] of single;
const TINY = 0.002;
begin
  n := Length(G); X0 := Dice.Within(0, n * Tile); Jx := Dice.Within(-JUMP, JUMP); Blink := Dice.Below(2) = 0; FillChar(Wn, SizeOf(Wn), 0); FillChar(Wb, SizeOf(Wb), 0);
  for i := 0 to WIDE - 1 do for s := 0 to 3 do                       // how much of each gray is in each point, now and before the jump
  begin
    q := Floor((X0 + i + (s + 0.5) / 4) / Tile); q := ((q mod n) + n) mod n; Wn[i, q] := Wn[i, q] + 0.5;
    if not Blink then begin q := Floor((X0 + Jx + i + (s + 0.5) / 4) / Tile); q := ((q mod n) + n) mod n; Wb[i, q] := Wb[i, q] + 0.5; end;
  end;
  FillChar(Now, SizeOf(Now), 0); FillChar(Before, SizeOf(Before), 0);
  for q := 0 to n - 1 do                                             // contrast: less the mean of what is seen
  begin
    e := 0; d := 0; for i := 0 to WIDE - 1 do begin e := e + Wn[i, q] / WIDE; d := d + Wb[i, q] / WIDE; end;
    for i := 0 to WIDE - 1 do begin Wn[i, q] := Wn[i, q] - e; Wb[i, q] := Wb[i, q] - d; Now[i] := Now[i] + Wn[i, q] * G[q]; Before[i] := Before[i] + Wb[i, q] * G[q]; end;
  end;
  for m := 0 to MOMENTS - 1 do
  begin
    for i := 0 to WIDE - 1 do begin c := Now[i] + (Before[i] - Now[i]) * Rise(Now[i], m); for j := 0 to WIDE - 1 do U[j * WIDE + i] := c; end;
    Gather(U, m, Seen);
  end;
  Answer(Seen, X, Y); Result := X / (VMAX / 2);
  if Slope = nil then exit;
  // Backwards through the frozen network, the fields and the gate: how the answer grows with each gray.
  FillChar(Er, SizeOf(Er), 0); Aim := -1; Net.SetLearningRate(1, 0);
  for k := 0 to 1 do
  begin
    if k = 1 then begin Mirror(Seen); Show(Seen); Aim := 1; end;
    Wish.FData[0] := Net.GetLastLayer.Output.FData[0] + Aim; Wish.FData[1] := Net.GetLastLayer.Output.FData[1]; Net.ClearDeltas(); Net.Backpropagate(Wish);
    for i := 0 to SIDE - 1 do for m := 0 to MOMENTS - 1 do
    begin
      e := 0; for j := 0 to SIDE - 1 do e := e + Net.Layers[0].OutputError.FData[(j * SIDE + i) * MOMENTS + m]; if k = 0 then q := i else q := SIDE - 1 - i;
      if m = 0 then Er[q, 0] := Er[q, 0] + 2 * e else begin Er[q, m] := Er[q, m] + 5 * e; Er[q, m - 1] := Er[q, m - 1] - 5 * e; end;
    end;
  end;
  for m := 0 to MOMENTS - 1 do
  begin
    FillChar(Eu, SizeOf(Eu), 0); for i := 0 to SIDE - 1 do for k := 0 to SPAN - 1 do Eu[i * FINE + k] := Eu[i * FINE + k] + Field[k] * Er[i, m];
    for i := 0 to WIDE - 1 do
    begin
      c := Now[i]; c0 := Before[i]; p := Rise(c, m); d := 1 - p + (c0 - c) * (Rise(c + TINY, m) - p) / TINY;
      for q := 0 to n - 1 do Slope[q] := Slope[q] + Eu[i] * (d * Wn[i, q] + p * Wb[i, q]);
    end;
  end;
end;

// The mean answer to many jumps, always the same ones.
function TEye.Judge(const G: TGrays; Looks: integer; Tile: single): double;
var i: integer; Width: single;
begin
  Result := 0; Dice.Start(77);
  for i := 1 to Looks do begin if Tile > 0 then Width := Tile else Width := Dice.Within(TILE_LO, TILE_HI); Result := Result + LookAtRow(G, Width) / Looks; end;
end;

// ---- the painter --------------------------------------------------------------------------------------------------------------------------

function List(const G: array of single): TGrays;
var i: integer;
begin
  Result := nil; SetLength(Result, Length(G)); for i := 0 to High(G) do Result[i] := G[i];
end;

constructor TPainter.Create(ASeed, Places: integer);
var i: integer;
begin
  Seed := ASeed; RandSeed := 1000 + Seed; Round_ := 0; Net := TNNet.Create();
  Net.AddLayer(TNNetInput.Create(Places, 1, 2)); Net.AddLayer(TNNetConvolution.Create(12, 1, 0, 1)); Net.AddLayer(TNNetConvolution.Create(12, 1, 0, 1));    // each place on its own
  Net.AddLayer(TNNetConvolutionLinear.Create(1, 1, 0, 1)); Net.AddLayer(TNNetSigmoid.Create());
  Net.SetL2Decay(0); Net.SetBatchUpdate(True); for i := 0 to Net.GetLastLayerIdx() do Net.Layers[i].InitAdam(0.9, 0.999, 1E-8);
  Where := TNNetVolume.Create(Places, 1, 2); Wish := TNNetVolume.Create(Places, 1, 1); SetLength(Grays, Places);
  for i := 0 to Places - 1 do begin Where[i, 0, 0] := 1.5 * Cos(2 * Pi * i / Places); Where[i, 0, 1] := 1.5 * Sin(2 * Pi * i / Places); end;
  Paint;
end;

destructor TPainter.Destroy;
begin
  Where.Free; Wish.Free; Net.Free;
  inherited;
end;

procedure TPainter.Paint;
var i: integer;
begin
  Net.Compute(Where); for i := 0 to High(Grays) do Grays[i] := Net.GetLastLayer.Output.FData[i];
end;

// The eye jumps 16 times. Every gray then goes a little to where the eye would have seen more movement to the right.
procedure TPainter.Practise(Eye: TEye);
const RATE = 0.01;
var i: integer; Slope: TSlope;
begin
  Slope := nil; SetLength(Slope, Length(Grays)); Eye.Dice.Start(1000000 + Seed * 100000 + Round_);
  for i := 1 to JUMPS do Eye.LookAtRow(Grays, Eye.Dice.Within(TILE_LO, TILE_HI), Slope);
  Net.SetLearningRate(1, 0); Net.ClearDeltas(); Net.ClearTime(); Net.Compute(Where);
  for i := 0 to High(Grays) do Wish.FData[i] := Grays[i] + Slope[i] / JUMPS; Net.Backpropagate(Wish);
  Net.SetLearningRate(RATE, 0); Net.CalcAdamDelta(); Net.UpdateWeightsAdam(); Inc(Round_); Paint;
end;

// ---- the school ----------------------------------------------------------------------------------------------------------------------------

procedure TSchool.Run(Index, Threads: integer);
var i, p, r: integer;
begin
  i := Index;
  while i < EYE_COUNT do
  begin
    Eyes[i].Learn(Lessons);
    for p := 0 to PAINTER_COUNT - 1 do for r := 1 to PRACTICE do Painters[i, p].Practise(Eyes[i]);
    i := i + Threads;
  end;
end;

function Text_(const G: TGrays): string;
var i: integer;
begin
  Result := ''; for i := 0 to High(G) do Result := Result + Format(' %4.2f', [G[i]]);
end;

function JsonNumbers(const G: array of single; Decimals: integer): string;
var i: integer;
begin
  Result := ''; for i := 0 to High(G) do AddItem(Result, JsonNumber(G[i], Decimals));
  Result := '[' + Result + ']';
end;

// The network of an eye, and what is built in around it.
function JsonEye(Eye: TEye): string;
begin
  Result := Format('{"net":%s,"field":%s,"looksAt":%s,"side":%d,"fine":%d,"wide":%d,"step":%s,"fast":%s,"slow":%s,"jump":%d,"noise":%s,"fastest":%s,"tiles":[%d,%d]}',
    [JsonNet(Eye.Net), JsonSingles(Eye.Field), JsonNumbers(LOOK_MS, 1), SIDE, FINE, WIDE, JsonNumber(STEP_MS, 2), JsonNumber(FAST, 1), JsonNumber(SLOW, 1), JUMP, JsonNumber(Eye.Noise, 4), JsonNumber(VMAX / 2, 3), TILE_LO, TILE_HI]);
end;

var
  School: TSchool; Threads: TNeuralThreadList; i, p: integer; Start: double; Before, After: single; Painted, Rows: string;

  // What each eye says to a still row of tiles, in % of the fastest movement that it knows.
  procedure Say(const Name: string; const G: array of single);
  var i: integer; Answers: array[0..EYE_COUNT - 1] of single;
  begin
    for i := 0 to EYE_COUNT - 1 do Answers[i] := 100 * School.Eyes[i].Judge(List(G), JUDGE_LOOKS);
    Write(Format('%-50s', [Name])); for i := 0 to EYE_COUNT - 1 do Write(Format('%7.1f', [Answers[i]])); WriteLn;
    AddItem(Rows, Format('{"name":%s,"grays":%s,"answers":%s}', [JsonText(Name), JsonNumbers(G, 2), JsonNumbers(Answers, 3)]));
  end;

begin
  School := TSchool.Create; School.Lessons := StrToIntDef(ParamStr(1), 2500);
  for i := 0 to EYE_COUNT - 1 do
  begin
    School.Eyes[i] := TEye.Create(i + 1);
    for p := 0 to PAINTER_COUNT - 1 do begin School.Painters[i, p] := TPainter.Create(10 * (i + 1) + p + 1, 4); School.First[i, p] := Copy(School.Painters[i, p].Grays); end;
  end;
  WriteLn(EYE_COUNT, ' eyes of ', School.Eyes[0].Net.CountWeights(), ' weights learn from ', BATCH * School.Lessons, ' looks at random pictures each, then ', PAINTER_COUNT, ' painters of ', School.Painters[0, 0].Net.CountWeights(), ' weights practise with each.');
  Threads := TNeuralThreadList.Create(EYE_COUNT); Start := SysUtils.Now(); Threads.StartProc(@School.Run); WriteLn(Format('That took %.0f s.', [(SysUtils.Now() - Start) * 86400])); WriteLn;

  WriteLn('Grays of four tiles that repeat (0 black, 1 white), and what the eye says to them:');
  Painted := ''; Rows := '';
  for i := 0 to EYE_COUNT - 1 do for p := 0 to PAINTER_COUNT - 1 do
  begin
    Before := 100 * School.Eyes[i].Judge(School.First[i, p], JUDGE_LOOKS); After := 100 * School.Eyes[i].Judge(School.Painters[i, p].Grays, JUDGE_LOOKS);
    WriteLn(Format('  eye %d, painter %d   random%s %6.1f     after %d rounds%s %6.1f', [i + 1, p + 1, Text_(School.First[i, p]), Before, PRACTICE, Text_(School.Painters[i, p].Grays), After]));
    AddItem(Painted, Format('{"grays":%s,"answer":%s}', [JsonNumbers(School.Painters[i, p].Grays, 6), JsonNumber(After, 3)]));
  end;
  WriteLn;
  WriteLn('What the four eyes say to still tiles. + is to the right.');
  Say('black, dark, white, light', [0, 0.25, 1, 0.75]);
  Say('light, white, dark, black: mirrored', [0.75, 1, 0.25, 0]);
  Say('every second group of four mirrored', [0, 0.25, 1, 0.75, 0, 0.75, 1, 0.25]);
  Say('black, gray, white, gray', [0, 0.5, 1, 0.5]);
  Say('black, dark, light, white', [0, 0.25, 0.75, 1]);
  WriteLn;
  SavePage('StillWheelsThatTurn.html', PageText('Still wheels that turn', 'wheelView', Format('{"eye":%s,"eyeWeights":%d,"painterWeights":%d,"lessons":%d,"practice":%d,"jumps":%d,"judge":%d,"painted":[%s],"rows":[%s]}',
    [JsonEye(School.Eyes[0]), School.Eyes[0].Net.CountWeights(), School.Painters[0, 0].Net.CountWeights(), BATCH * School.Lessons, PRACTICE, JUMPS, JUDGE_LOOKS, Painted, Rows]), 'exampleNet'));
  for i := 0 to EYE_COUNT - 1 do begin for p := 0 to PAINTER_COUNT - 1 do School.Painters[i, p].Free; School.Eyes[i].Free; end;
  Threads.Free; School.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
