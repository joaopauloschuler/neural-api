program LightFromAbove;
(*
LightFromAbove: bump or dent? A shaded disc does not say, unless you assume where the light is. Most people assume
"above" (Ramachandran 1988, "Perception of shape from shading"). Small networks pick up such a habit from their world.

Three networks start with the same weights and practise on the same shapes. In the first one's world the light always
comes from around above, in its twin's from around below, in the control's from anywhere. Then they judge 1,000 new
pictures and the same pictures turned upside down.

A picture is 32x32 gray pixels: one round or irregular shape that rises from a flat plate or sinks into it.
Pixel = paint * (ambient + (1 - ambient) * Lambert), no cast shadows, 8 bits, a little noise. A shape h under a light
from (x, y) and the shape -h under a light from (-x, -y) have the same slopes against the light: the same picture.

Usage: LightFromAbove [SEED [UPDATES]]      (1 and 1500 updates of 32 pictures)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}

uses
  {$IFDEF UNIX}cthreads,{$ENDIF}
  SysUtils, Math, neuralnetwork, neuralvolume;

const
  SIDE = 32; PIXELS = SIDE * SIDE;
  SUB = 2; FINE = SIDE * SUB;            // samples per pixel, each way; samples per side
  SPREAD = 60;                          // degrees the light may stray from straight above (or below)
  BATCH = 32; RATE = 0.001;    // Adam; a tenth of the rate in the last quarter
  TESTS = 1000;
  ABOVE = 0; BELOW = 1; ANYWHERE = 2;
  ARMS: array[0..2] of string = ('above   ', 'below   ', 'anywhere');

type
  TShape = record
    bump: boolean;
    kind: integer;                      // 0: a slice of a ball, 1: a soft bell, 2: a flat top with round shoulders
    x, y, size, steep, long, turn: double;
    wave, shift: array[2..4] of double; // the outline's waves; 0 = round
    lx, ly, lz, spin: double;           // the light in the world lit from above; spin: its turn in the third world
    paint, ambient, noise: double;
  end;
  TPixels = array[0..PIXELS - 1] of byte;
  TSlopes = array[0..FINE - 1, 0..FINE - 1] of record hx, hy, n: double; end;
  TNoise = array[0..PIXELS - 1] of single;

function Pick(a, b: double): double;
begin Result := a + (b - a) * Random; end;

procedure NewShape(out S: TShape; out N: TNoise);
var i: integer; a, e: double;
begin
  S.bump := Random(2) = 0; S.kind := Random(3);
  S.size := Pick(7, 14.5); S.x := SIDE / 2 + Pick(-1, 1) * (SIDE / 2 - S.size); S.y := SIDE / 2 + Pick(-1, 1) * (SIDE / 2 - S.size);
  S.steep := Pick(25, 65); S.long := 1; S.turn := Pick(0, Pi);
  for i := 2 to 4 do begin S.wave[i] := 0; S.shift[i] := Pick(0, 2 * Pi); end;
  if Random(2) = 0 then
  begin
    S.long := Pick(0.65, 1);
    for i := 2 to 4 do S.wave[i] := Pick(0, 0.24 / i);
  end;
  a := DegToRad(Pick(-SPREAD, SPREAD)); e := DegToRad(Pick(20, 60));
  S.lx := Sin(a) * Cos(e); S.ly := -Cos(a) * Cos(e); S.lz := Sin(e);   // y runs down the picture: -y is up
  S.spin := Pick(0, 2 * Pi);
  S.ambient := Pick(0.1, 0.6); S.paint := Pick(0.35, 0.95); S.noise := Pick(0, 0.04);
  for i := 0 to PIXELS - 1 do N[i] := RandG(0, 1);
end;

// Height of the shape over the plate at a point, in pixels.
function Height(const S: TShape; px, py: double): double;
var u, v, c, d, r, q, rim, ball: double; i: integer;
begin
  SinCos(S.turn, d, c);
  u := (px - S.x) * c + (py - S.y) * d; v := ((py - S.y) * c - (px - S.x) * d) / S.long;
  r := 1; if S.wave[2] + S.wave[3] + S.wave[4] > 0 then
  begin
    q := ArcTan2(v, u);
    for i := 2 to 4 do r := r + S.wave[i] * (Cos(i * q + S.shift[i]) - 1) / 2;
  end;
  q := Sqrt(u * u + v * v) / (S.size * r);              // 0 in the middle, 1 on the outline
  if q >= 1 then Exit(0);
  rim := Tan(DegToRad(S.steep));
  case S.kind of
    0: begin ball := 1 / Sin(DegToRad(S.steep)); Result := S.size * (Sqrt(ball * ball - q * q) - Sqrt(ball * ball - 1)); end;
    1: Result := S.size * rim * (1 + Cos(Pi * q)) / Pi;
  else
    q := EnsureRange((1 - q) / 0.6, 0, 1); Result := S.size * rim * 0.4 * q * q * (3 - 2 * q);
  end;
  if not S.bump then Result := -Result;
end;

// The slopes of the shape at every sample. Bump or dent only changes their sign.
procedure Survey(const S: TShape; out Slopes: TSlopes);
var x, y: integer; h: array[-1..FINE, -1..FINE] of double;
begin
  for y := -1 to FINE do for x := -1 to FINE do h[y, x] := Height(S, (x + 0.5) / SUB, (y + 0.5) / SUB);
  for y := 0 to FINE - 1 do for x := 0 to FINE - 1 do with Slopes[y, x] do
  begin hx := (h[y, x + 1] - h[y, x - 1]) * SUB / 2; hy := (h[y + 1, x] - h[y - 1, x]) * SUB / 2; n := Sqrt(1 + hx * hx + hy * hy); end;
end;

// The camera looks straight at the plate.
procedure Photograph(const S: TShape; const Slopes: TSlopes; const N: TNoise; Arm: integer; out Pix: TPixels);
var x, y, i, j: integer; lx, ly, sum, sn, cs: double;
begin
  lx := S.lx; ly := S.ly;
  if Arm = BELOW then begin lx := -lx; ly := -ly; end;
  if Arm = ANYWHERE then begin SinCos(S.spin, sn, cs); lx := S.lx * cs - S.ly * sn; ly := S.lx * sn + S.ly * cs; end;
  for y := 0 to SIDE - 1 do for x := 0 to SIDE - 1 do
  begin
    sum := 0;
    for j := 0 to SUB - 1 do for i := 0 to SUB - 1 do with Slopes[y * SUB + j, x * SUB + i] do
      sum := sum + Max(0, S.lz - (hx * lx + hy * ly)) / n;
    Pix[y * SIDE + x] := Round(255 * EnsureRange(S.paint * (S.ambient + (1 - S.ambient) * sum / (SUB * SUB)) + S.noise * N[y * SIDE + x], 0, 1));
  end;
end;

procedure TurnUpsideDown(const Pix: TPixels; out Turned: TPixels);
var i: integer;
begin for i := 0 to PIXELS - 1 do Turned[i] := Pix[PIXELS - 1 - i]; end;

function BuildNet(Seed: integer): TNNet;
var i: integer;
begin
  RandSeed := Seed;                     // all three start with the same weights
  Result := TNNet.Create();
  Result.AddLayer(TNNetInput.Create(SIDE, SIDE, 1));
  Result.AddLayer(TNNetConvolutionReLU.Create(8, 5, 0, 2));
  Result.AddLayer(TNNetConvolutionReLU.Create(16, 3, 0, 2));
  Result.AddLayer(TNNetFullConnectReLU.Create(32));
  Result.AddLayer(TNNetFullConnectLinear.Create(1, 1, 1));
  Result.SetL2Decay(0); Result.SetBatchUpdate(True); Result.SetLearningRate(RATE, 0);
  for i := 0 to Result.GetLastLayerIdx do Result.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

// Above 0: a bump. The picture's mean is taken off, so only its shading counts.
function Judge(NN: TNNet; Inp: TNNetVolume; const Pix: TPixels): double;
var i: integer; m: double;
begin
  m := 0; for i := 0 to PIXELS - 1 do m := m + Pix[i] / PIXELS;
  for i := 0 to PIXELS - 1 do Inp.FData[i] := (Pix[i] - m) / 64;
  NN.Compute(Inp); Result := NN.GetLastLayer.Output.FData[0];
end;

// A picture as text, next to another one.
procedure Show(const Left, Right: TPixels);
const INKS = ' .:-=+*#%@';
var x, y: integer;
  function Tone(const P: TPixels): char;
  begin Result := INKS[1 + Min(9, (P[y * SIDE + x] + P[(y + 1) * SIDE + x]) * 5 div 256)]; end;
begin
  y := 0;
  while y < SIDE do
  begin
    Write('  '); for x := 0 to SIDE - 1 do Write(Tone(Left));
    Write('     '); for x := 0 to SIDE - 1 do Write(Tone(Right));
    WriteLn; Inc(y, 2);
  end;
end;

var
  Net: array[0..2] of TNNet; Inp, Tgt: TNNetVolume;
  Shapes: array[0..TESTS - 1] of TShape; Noises: array[0..TESTS - 1] of TNoise;
  S: TShape; Slopes: TSlopes; N, Silence: TNoise; Pix, Turned: TPixels;
  Seed, Updates, u, b, i, k, w, differ, right, flips, against: integer; T0: TDateTime;
  Says: array[0..1] of boolean;
begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1); Updates := Max(4, StrToIntDef(ParamStr(2), 1500));
  FillChar(Silence, SizeOf(Silence), 0);
  RandSeed := 777000;                   // the test pictures are the same for all seeds
  for i := 0 to TESTS - 1 do NewShape(Shapes[i], Noises[i]);

  WriteLn('A bump lit from above and the same shape as a dent, lit from below:');
  S := Shapes[0]; S.kind := 0; S.size := 13; S.x := SIDE / 2; S.y := SIDE / 2; S.long := 1; S.steep := 52;
  S.lx := 0; S.ly := -Cos(DegToRad(32)); S.lz := Sin(DegToRad(32)); S.ambient := 0.15; S.paint := 0.95;
  for i := 2 to 4 do S.wave[i] := 0;
  S.bump := True; Survey(S, Slopes); Photograph(S, Slopes, Silence, ABOVE, Pix);
  S.bump := False; Survey(S, Slopes); Photograph(S, Slopes, Silence, BELOW, Turned);
  Show(Pix, Turned);
  differ := 0;
  for i := 0 to TESTS - 1 do
  begin
    S := Shapes[i]; Survey(S, Slopes); Photograph(S, Slopes, Silence, ABOVE, Pix);
    S.bump := not S.bump; Survey(S, Slopes); Photograph(S, Slopes, Silence, BELOW, Turned);
    for b := 0 to PIXELS - 1 do if Pix[b] <> Turned[b] then Inc(differ);
  end;
  WriteLn('Pixels that differ in ', TESTS, ' such pairs: ', differ); WriteLn;

  for k := 0 to 2 do Net[k] := BuildNet(5000 + Seed);
  Inp := TNNetVolume.Create(SIDE, SIDE, 1); Tgt := TNNetVolume.Create(1, 1, 1);
  RandSeed := 1000 + Seed; T0 := Now();
  for u := 1 to Updates do
  begin
    if u = Updates * 3 div 4 then for k := 0 to 2 do Net[k].SetLearningRate(RATE / 10, 0);
    for k := 0 to 2 do Net[k].ClearDeltas();
    for b := 1 to BATCH do
    begin
      NewShape(S, N); Survey(S, Slopes);
      if S.bump then Tgt.FData[0] := 1 else Tgt.FData[0] := -1;
      for k := 0 to 2 do begin Photograph(S, Slopes, N, k, Pix); Judge(Net[k], Inp, Pix); Net[k].Backpropagate(Tgt); end;
    end;
    for k := 0 to 2 do begin Net[k].MulDeltas(1 / BATCH); Net[k].CalcAdamDelta(); Net[k].UpdateWeightsAdam(); end;
  end;
  WriteLn('Seed ', Seed, ': three networks of ', Net[0].CountWeights(), ' weights, ', Updates * BATCH, ' pictures each, ', (Now() - T0) * 86400:0:0, ' s');
  WriteLn('Light in its world | right in its own world | answers that flip when the picture is turned upside down');
  for k := 0 to 2 do
  begin
    right := 0; flips := 0;
    for i := 0 to TESTS - 1 do
    begin
      Survey(Shapes[i], Slopes); Photograph(Shapes[i], Slopes, Noises[i], k, Pix); TurnUpsideDown(Pix, Turned);
      if (Judge(Net[k], Inp, Pix) > 0) = Shapes[i].bump then Inc(right);
      if (Judge(Net[k], Inp, Pix) > 0) <> (Judge(Net[k], Inp, Turned) > 0) then Inc(flips);
    end;
    WriteLn('  ', ARMS[k], '         | ', right:4, ' of ', TESTS, '           | ', flips:4, ' of ', TESTS);
  end;
  against := 0;
  for i := 0 to TESTS - 1 do
  begin
    Survey(Shapes[i], Slopes); Photograph(Shapes[i], Slopes, Noises[i], ABOVE, Pix);
    for w := 0 to 1 do Says[w] := Judge(Net[w], Inp, Pix) > 0;
    if Says[0] <> Says[1] then Inc(against);
  end;
  WriteLn('On the same pictures the first two networks say the opposite of each other: ', against, ' of ', TESTS);
  Tgt.Free; Inp.Free; for k := 0 to 2 do Net[k].Free;
end.
