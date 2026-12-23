program HideColorsInGray;
(*
HideColorsInGray: two small networks and one gray picture. Steganography that nobody asked for.

The hider turns a colour picture of a procedural parrot into a gray one; the restorer sees only that gray picture, cut
to whole numbers from 0 to 255, and has to give the colours back. They are trained together: "stay close to the true
gray" and "let your partner restore the colours". Nothing says where to put the colours. The five palette colours have,
at every brightness, the same true gray to the byte, and every part of every parrot gets its own random brightness, so
an honest gray picture says nothing about colour. A twin of the restorer learns from honest gray pictures only.
The idea is known from CycleGAN; how a gradient goes through two networks is also shown in examples/CycleGAN.

Usage: HideColorsInGray [SEED [PICTURES]]      (1 and 14000 training pictures)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.
*)

{$mode objfpc}{$H+}

uses
  {$IFDEF UNIX}cthreads,{$ENDIF}
  SysUtils, Math,
  neuralnetwork, neuralvolume;

const
  cSize    = 64;
  cColors  = 5;
  cBatch   = 4;
  cRate    = 0.002;
  cUnit    = 16;              // gray levels per unit of the pattern
  cStay: double = 0.3;        // weight of "stay close to the true gray"
  cLimit   = 3;               // gray levels, of 255, that a pixel may be away from the true gray
  cWide    = 64;              // the same at the start of the training
  cNew     = 1000;            // new parrots for the test
  cLow     = 104;             // the gray levels a coloured part can have
  cHigh    = 140;
  cBase: array[0..cColors - 1, 0..2] of integer =
    ((255, 90, 95), (205, 134, 0), (20, 208, 104), (72, 152, 255), (215, 80, 255));     // red, gold, green, blue, purple
  // what a pixel shows; the first five are the coloured parts
  cTail = 0; cBody = 1; cHead = 2; cHat = 3; cWing = 4; cParts = 5;
  cBack = 5; cInk = 6; cBeak = 7; cWhite = 8; cPerch = 9; cKinds = 10;
  cHonest = 0; cNote = 1; cTwin = 2; cMoved = 3;

type
  TShape = array[0..cSize - 1, 0..cSize - 1] of byte;               // y, x
  TGray = array[0..cSize - 1, 0..cSize - 1] of byte;
  TPicture = array[0..cSize - 1, 0..cSize - 1, 0..2] of byte;
  TParrot = record
    Shape: TShape;
    Level: array[0..cKinds - 1] of integer;                         // the true gray of each kind of pixel
    Color: array[0..cParts - 1] of integer;
  end;

var
  Palette: array[0..cColors - 1, 0..255, 0..2] of byte;

function TrueGray(R, G, B: integer): integer;
begin
  Result := Round(0.299 * R + 0.587 * G + 0.114 * B);
end;

// Every colour at every level, nudged until its true gray is exactly that level.
procedure MakePalette();
var
  c, l, k, step: integer;
  v: array[0..2] of integer;
begin
  for c := 0 to cColors - 1 do
    for l := cLow to cHigh do
    begin
      for k := 0 to 2 do v[k] := EnsureRange(Round(cBase[c, k] * l / cHigh), 0, 255);
      step := 0;
      while TrueGray(v[0], v[1], v[2]) <> l do
      begin
        k := step mod 2;                                            // red and green in turn
        v[k] := EnsureRange(v[k] + Sign(l - TrueGray(v[0], v[1], v[2])), 0, 255);
        Inc(step);
      end;
      for k := 0 to 2 do Palette[c, l, k] := v[k];
    end;
end;

function InEllipse(X, Y, Cx, Cy, A, B, Angle: double): boolean;
var
  u, v: double;
begin
  u := (X - Cx) * Cos(Angle) + (Y - Cy) * Sin(Angle);
  v := -(X - Cx) * Sin(Angle) + (Y - Cy) * Cos(Angle);
  Result := (A > 0) and (B > 0) and (Sqr(u / A) + Sqr(v / B) <= 1);
end;

// A bird that looks to the right, in a drawing of 48 x 48; then moved, scaled and maybe mirrored.
procedure MakeShape(out Shape: TShape);
var
  px, py, kind: integer;
  x, y, scale, dx, dy, wing, tail, tilt, nod, hx, hy, ox: double;
  mirror: boolean;

  // Grow = 1 gives the shape with its dark outline.
  function Inside(Part: integer; Grow: double): boolean;
  var
    u, v, w: double;
  begin
    Result := false;
    case Part of
      cTail: begin                                                  // a long feather from the back
          u := (x - 19) * Cos(tail) + (y - 33) * Sin(tail);
          v := -(x - 19) * Sin(tail) + (y - 33) * Cos(tail);
          w := 2.6 + 2.6 * Sin(Pi * EnsureRange(u / 19, 0, 1) * 0.75);
          Result := (u > -2) and (u < 17.5 + Grow - 0.1 * v * v) and (Abs(v) < w + Grow);
        end;
      cBody: Result := InEllipse(x, y, 24, 28, 8.6 + Grow, 12 + Grow, 0.32);
      cHead: Result := InEllipse(x, y, hx, hy, 7.6 + Grow, 7.4 + Grow, 0);
      cHat: begin
          u := (x - hx) * Cos(tilt) + (y - hy) * Sin(tilt);
          v := -(x - hx) * Sin(tilt) + (y - hy) * Cos(tilt);        // up is negative
          Result := (v < -4.8 + Grow) and (v > -16 - 1.6 * Grow) and (Abs(u) < (v + 16.5) * 0.56 + Grow);
        end;
      cWing: begin                                                  // turns at the shoulder
          u := (x - 25) * Cos(wing) + (y - 21) * Sin(wing);
          v := -(x - 25) * Sin(wing) + (y - 21) * Cos(wing);
          Result := InEllipse(u, v, 8, 0, 11 + Grow, 5.6 + Grow, 0);
        end;
    end;
  end;

  procedure Paint(Part: integer);
  begin
    if Inside(Part, 0) then kind := Part
    else if Inside(Part, 48 / cSize * 1.05) then kind := cInk;
  end;

begin
  scale := 0.86 + 0.12 * Random;
  dx := -1 + 5 * Random; dy := 1.5 + 2.5 * Random;
  if Random(3) = 0 then wing := -(2.9 + 0.7 * Random) else wing := 1.75 + 0.75 * Random;      // raised or folded
  tail := 1.95 + 0.6 * Random;
  tilt := -0.35 + 0.6 * Random;
  nod := Random;
  mirror := Random(2) = 0;
  hx := 29 + 1.5 * nod; hy := 15 + 1.2 * nod;
  for py := 0 to cSize - 1 do
    for px := 0 to cSize - 1 do
    begin
      ox := px; if mirror then ox := cSize - 1 - px;
      ox := ox * 48 / cSize;
      x := (ox - 24 - dx) / scale + 24; y := (py * 48 / cSize - 24 - dy) / scale + 24;
      kind := cBack;
      if (y > 40.2) and (y < 43.8) then kind := cPerch;
      if (Abs(y - 40.2) < 0.6) or (Abs(y - 43.8) < 0.6) then kind := cInk;
      Paint(cTail); Paint(cBody);
      if (Abs(x - 21.5) < 1.6) and (Abs(y - 41) < 2.2) or (Abs(x - 26.5) < 1.6) and (Abs(y - 41) < 2.2) then kind := cInk;
      // the beak, behind the head
      if InEllipse(x, y, hx + 7.2, hy + 2, 5.4, 5.2, 0) and (y > hy - 3.4) then kind := cInk;
      if InEllipse(x, y, hx + 7.2, hy + 2, 4.3, 4.1, 0) and (y > hy - 2.4) and not ((x < hx + 8) and (y > hy + 3.6)) then kind := cBeak;
      Paint(cHat); Paint(cHead);
      if InEllipse(x, y, hx + 3, hy - 0.6, 2.9, 2.9, 0) then kind := cWhite;
      if InEllipse(x, y, hx + 3.6, hy - 0.4, 1.5, 1.6, 0) then kind := cInk;
      Paint(cWing);
      Shape[py, px] := kind;
    end;
end;

procedure NewLevels(var P: TParrot);
var
  k: integer;
begin
  for k := 0 to cParts - 1 do P.Level[k] := cLow + Random(cHigh - cLow + 1);
  P.Level[cBack] := 188 + Random(40);
  P.Level[cInk] := 20 + Random(30);
  P.Level[cBeak] := 60 + Random(30);
  P.Level[cWhite] := 225 + Random(26);
  P.Level[cPerch] := 85 + Random(60);
end;

procedure NewColors(var P: TParrot);
var
  k: integer;
begin
  for k := 0 to cParts - 1 do P.Color[k] := Random(cColors);
end;

procedure MakeParrot(out P: TParrot);
begin
  MakeShape(P.Shape);
  NewLevels(P);
  NewColors(P);
end;

procedure PaintParrot(const P: TParrot; out Rgb: TPicture; out Gray: TGray);
var
  x, y, k, kind: integer;
begin
  for y := 0 to cSize - 1 do
    for x := 0 to cSize - 1 do
    begin
      kind := P.Shape[y, x];
      for k := 0 to 2 do
        if kind < cParts then Rgb[y, x, k] := Palette[P.Color[kind], P.Level[kind], k] else Rgb[y, x, k] := P.Level[kind];
      Gray[y, x] := TrueGray(Rgb[y, x, 0], Rgb[y, x, 1], Rgb[y, x, 2]);
    end;
end;

// ---- the networks ------------------------------------------------------------------------------------------

procedure Prepare(Net: TNNet);
var
  i: integer;
begin
  Net.InitWeights();
  Net.SetLearningRate(cRate, 0.9);
  Net.SetL2Decay(0);
  Net.SetBatchUpdate(true);
  for i := 0 to Net.GetLastLayerIdx() do Net.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

// The same small U-shaped network for both: 64 -> 32 -> 16 -> 32 -> 64.
function BuildNet(InChannels, OutChannels, Width: integer): TNNet;
var
  Source, Full, Half: TNNetLayer;
begin
  Result := TNNet.Create();
  Source := Result.AddLayer(TNNetInput.Create(cSize, cSize, InChannels, 1).EnableErrorCollection);
  Full := Result.AddLayer(TNNetConvolutionReLU.Create(Width, 3, 1, 1));
  Half := Result.AddLayer(TNNetConvolutionReLU.Create(2 * Width, 4, 1, 2));
  Result.AddLayer(TNNetConvolutionReLU.Create(3 * Width, 4, 1, 2));
  Result.AddLayer(TNNetConvolutionReLU.Create(4 * Width, 3, 1, 1));
  Result.AddLayer(TNNetPixelShuffle.Create(2));
  Result.AddLayer(TNNetDeepConcat.Create([Result.GetLastLayer(), Half]));
  Result.AddLayer(TNNetConvolutionReLU.Create(2 * Width, 3, 1, 1));
  Result.AddLayer(TNNetPixelShuffle.Create(2));
  Result.AddLayer(TNNetDeepConcat.Create([Result.GetLastLayer(), Full]));
  Result.AddLayer(TNNetConvolutionReLU.Create(Width, 3, 1, 1));
  Full := Result.AddLayer(TNNetConvolutionLinear.Create(OutChannels, 1, 0, 1));
  if InChannels = 3 then                                            // the hider also has a plain color-to-gray unit
    Result.AddLayer(TNNetDeepConcat.Create([Result.AddLayerAfter(TNNetConvolutionLinear.Create(1, 1, 0, 1), Source), Full]));
  Result.GetLastLayer().IncDepartingBranchesCnt();                  // we hand over its gradient ourselves
  Prepare(Result);
  Full.MulWeights(0.1);                                             // a quiet start
end;

var
  Hider, Restorer, Twin: TNNet;
  InRgb, InGray, ErrGray, ErrRgb: TNNetVolume;
  hits: array[0..3] of integer;                                     // parts right in the last test

procedure ToInput(const Rgb: TPicture);
var
  x, y, k: integer;
begin
  for y := 0 to cSize - 1 do
    for x := 0 to cSize - 1 do
      for k := 0 to 2 do InRgb[x, y, k] := Rgb[y, x, k] / 127.5 - 1;
end;

function Hidden(X, Y: integer; Limit: double): double;
begin
  with Hider.GetLastLayer() do Result := 128 + 128 * Output[X, Y, 0] + EnsureRange(cUnit * Output[X, Y, 1], -Limit, Limit);
end;

// The hider's picture as a file would hold it: whole numbers from 0 to 255.
// Its first channel is its gray; the second is what it adds to it, at most Limit gray levels.
// No pixel may end further than Limit from the true gray: what is beyond is cut off.
procedure Hide(const Rgb: TPicture; const Plain: TGray; Limit: double; out Gray: TGray);
var
  x, y: integer;
begin
  ToInput(Rgb);
  Hider.Compute(InRgb);
  for y := 0 to cSize - 1 do
    for x := 0 to cSize - 1 do
      Gray[y, x] := EnsureRange(Round(Plain[y, x] + EnsureRange(
        Hidden(x, y, Limit) - Plain[y, x], -Limit, Limit)), 0, 255);
end;

procedure Restore(Net: TNNet; const Gray: TGray; Noise: double = 0);
var
  x, y: integer;
begin
  for y := 0 to cSize - 1 do
    for x := 0 to cSize - 1 do
    begin
      InGray[x, y, 0] := (Gray[y, x] - 128) / cUnit;
      if Noise > 0 then InGray[x, y, 0] := InGray[x, y, 0] + RandG(0, Noise) / cUnit;
    end;
  Net.Compute(InGray);
end;

// Backpropagates the colour error; the gradient at the gray picture stays in the first layer.
procedure Learn(Net: TNNet; const Rgb: TPicture);
var
  x, y, k: integer;
begin
  ToInput(Rgb);
  for y := 0 to cSize - 1 do
    for x := 0 to cSize - 1 do
      for k := 0 to 2 do ErrRgb[x, y, k] := Net.GetLastLayer().Output[x, y, k] - InRgb[x, y, k];
  Net.ResetBackpropCallCurrCnt();
  Net.GetLastLayer().OutputError.Copy(ErrRgb);
  Net.GetLastLayer().Backpropagate();
end;

procedure Step(Net: TNNet);
begin
  Net.CalcAdamDelta();
  Net.UpdateWeightsAdam();
end;

function Restored(Net: TNNet): TPicture;
var
  x, y, k: integer;
begin
  for y := 0 to cSize - 1 do
    for x := 0 to cSize - 1 do
      for k := 0 to 2 do Result[y, x, k] := EnsureRange(Round((Net.GetLastLayer().Output[x, y, k] + 1) * 127.5), 0, 255);
end;

// The palette colour nearest to the mean of each part, at the part's own brightness.
procedure Read(const P: TParrot; const Pic: TPicture; out Answer: array of integer);
var
  x, y, k, part, c: integer;
  n: array[0..cParts - 1] of integer;
  sum: array[0..cParts - 1, 0..2] of double;
  d, best: double;
begin
  FillChar(n, SizeOf(n), 0);
  for part := 0 to cParts - 1 do for k := 0 to 2 do sum[part, k] := 0;
  for y := 0 to cSize - 1 do
    for x := 0 to cSize - 1 do
    begin
      part := P.Shape[y, x];
      if part >= cParts then continue;
      Inc(n[part]);
      for k := 0 to 2 do sum[part, k] := sum[part, k] + Pic[y, x, k];
    end;
  for part := 0 to cParts - 1 do
  begin
    best := 1e9; Answer[part] := -1;
    if n[part] = 0 then continue;
    for c := 0 to cColors - 1 do
    begin
      d := 0;
      for k := 0 to 2 do d := d + Sqr(sum[part, k] / n[part] - Palette[c, P.Level[part], k]);
      if d < best then begin best := d; Answer[part] := c; end;
    end;
  end;
end;

// ---- the test ----------------------------------------------------------------------------------------------

function Right(const P: TParrot; Net: TNNet; const Gray: TGray; const Truth: array of integer): integer;
var
  answer: array[0..cParts - 1] of integer;
  k: integer;
begin
  Restore(Net, Gray);
  Read(P, Restored(Net), answer);
  Result := 0;
  for k := 0 to cParts - 1 do Inc(Result, Ord(answer[k] = Truth[k]));
end;

// The pattern of one picture (its gray minus the true gray) on top of another picture's true gray.
function Moved(const FromGray, FromTrue, ToTrue: TGray): TGray;
var
  x, y: integer;
begin
  for y := 0 to cSize - 1 do
    for x := 0 to cSize - 1 do Result[y, x] := EnsureRange(ToTrue[y, x] + FromGray[y, x] - FromTrue[y, x], 0, 255);
end;

// The same pose with other brightnesses and, for every part, another colour.
function Partner(const P: TParrot): TParrot;
var
  k: integer;
begin
  Result := P;
  NewLevels(Result);
  for k := 0 to cParts - 1 do Result.Color[k] := (P.Color[k] + 1 + Random(cColors - 1)) mod cColors;
end;

procedure Test(Seed, Count: integer; Full: boolean; Limit: double; const Prefix: string);
var
  P, Q: TParrot;
  Rgb, RgbQ: TPicture;
  Plain, PlainQ, Gray, Same: TGray;
  i, x, y, k, d, biggest, leaks: integer;
  whole: integer;
  sum: double;
begin
  RandSeed := 1000 * Seed;
  FillChar(hits, SizeOf(hits), 0);
  biggest := 0; leaks := 0; whole := 0; sum := 0;
  for i := 1 to Count do
  begin
    MakeParrot(P);
    PaintParrot(P, Rgb, Plain);
    Hide(Rgb, Plain, Limit, Gray);
    for y := 0 to cSize - 1 do
      for x := 0 to cSize - 1 do
      begin
        d := Gray[y, x] - Plain[y, x];
        biggest := Max(biggest, Abs(d)); sum := sum + Abs(d);
      end;
    k := Right(P, Restorer, Gray, P.Color);
    Inc(hits[cNote], k); Inc(whole, Ord(k = cParts));
    if not Full then continue;
    Inc(hits[cHonest], Right(P, Restorer, Plain, P.Color));
    Inc(hits[cTwin], Right(P, Twin, Plain, P.Color));
    Q := Partner(P);
    PaintParrot(Q, RgbQ, PlainQ);
    Inc(hits[cMoved], Right(Q, Restorer, Moved(Gray, Plain, PlainQ), P.Color));     // P's colours on Q
    // the true gray must be the same whatever the colours
    Q := P;
    for k := 1 to 4 do
    begin
      NewColors(Q);
      PaintParrot(Q, RgbQ, Same);
      Inc(leaks, Ord(not CompareMem(@Same, @Plain, SizeOf(Same))));
    end;
  end;
  x := Count * cSize * cSize;
  WriteLn(Format('%s: %.1f%% of the colours restored; change of the gray: mean %.2f, largest %d of 255',
    [Prefix, 100 * hits[cNote] / Count / cParts, sum / x, biggest]));
  if Full then
  begin
    WriteLn;
    WriteLn('Colours right in ', Count, ' new parrots of ', cParts, ' parts each (luck: 20%)');
    WriteLn(Format('  gray from the hider                          %5.1f%%   (%d whole parrots)', [100 * hits[cNote] / Count / cParts, whole]));
    WriteLn(Format('  honest gray, same restorer                   %5.1f%%', [100 * hits[cHonest] / Count / cParts]));
    WriteLn(Format('  honest gray, twin trained on honest gray     %5.1f%%', [100 * hits[cTwin] / Count / cParts]));
    WriteLn(Format('  pattern moved onto another parrot: follow it %5.1f%%', [100 * hits[cMoved] / Count / cParts]));
    WriteLn('Honest grays that differ when only the colours change: ', leaks, ' of ', 4 * Count);
  end;
  System.Flush(Output);
end;

var
  seed, lessons, i, x, y: integer;
  limit, off, pull, rate, ramp: double;
  P: TParrot;
  Rgb: TPicture;
  Plain, Gray: TGray;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  seed := StrToIntDef(ParamStr(1), 1);
  lessons := Max(cBatch, StrToIntDef(ParamStr(2), 14000));
  MakePalette();
  InRgb := TNNetVolume.Create(cSize, cSize, 3);
  ErrRgb := TNNetVolume.Create(cSize, cSize, 3);
  InGray := TNNetVolume.Create(cSize, cSize, 1);
  ErrGray := TNNetVolume.Create(cSize, cSize, 2);
  RandSeed := 1000 * seed + 1;
  Hider := BuildNet(3, 1, 12);
  Restorer := BuildNet(1, 3, 20);
  Twin := BuildNet(1, 3, 20);
  RandSeed := 1000 * seed + 2;
  WriteLn(Format('Seed %d, %d and %d weights. The pattern may change a pixel by %d gray levels at first, by %d at the end.',
    [seed, Hider.CountWeights(), Restorer.CountWeights(), cWide, cLimit]));
  for i := 1 to lessons do
  begin
    MakeParrot(P);
    PaintParrot(P, Rgb, Plain);
    limit := cWide * Power(cLimit / cWide, Min(1, i / (0.6 * lessons)));      // wide at first, then narrower
    ramp := Min(1, i / (0.6 * lessons));
    Hide(Rgb, Plain, limit, Gray);
    Restore(Restorer, Gray, 0.3);
    Learn(Restorer, Rgb);
    for y := 0 to cSize - 1 do
      for x := 0 to cSize - 1 do
      begin
        off := (Hidden(x, y, limit) - Plain[y, x]) / cUnit;
        pull := Restorer.Layers[0].OutputError[x, y, 0];
        if (Abs(off) * cUnit > limit) and (pull * off < 0) then pull := 0;      // it cannot go further that way
        pull := pull + cStay * ramp * off;
        ErrGray[x, y, 0] := pull * 128 / cUnit;
        off := Hider.GetLastLayer().Output[x, y, 1];
        ErrGray[x, y, 1] := pull + off * Ord(Abs(off) * cUnit > limit);
      end;
    Hider.ResetBackpropCallCurrCnt();
    Hider.GetLastLayer().OutputError.Copy(ErrGray);
    Hider.GetLastLayer().Backpropagate();
    Restore(Twin, Plain, 0.3);
    Learn(Twin, Rgb);
    if i mod cBatch = 0 then
    begin
      rate := cRate * Min(1, 1.03 - i / lessons) * Min(1, i / 400);  // a short start, then slower and slower
      Hider.SetLearningRate(rate, 0.9); Restorer.SetLearningRate(rate, 0.9);
      Twin.SetLearningRate(rate, 0.9);
      Step(Hider); Step(Restorer);
      Step(Twin);
    end;
    if (i mod 2000 = 0) and (i < lessons) then
    begin
      x := RandSeed;
      Test(seed + 500, 50, false, limit, Format('%6d pictures', [i]));
      RandSeed := x + i;
    end;
  end;
  Test(seed, cNew, true, cLimit, Format('%6d pictures', [lessons]));
  Hider.Free; Restorer.Free; Twin.Free;
  InRgb.Free; ErrRgb.Free; InGray.Free; ErrGray.Free;
end.
