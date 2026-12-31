unit bugworld;
(*
The pictures: sheets of tree bark, and bugs whose look is written in 21 genes. A saved picture and
what the bird sees are the same pixels: a sheet has 8 bits a colour, and the bird sees the mean of every 5 x 5 of its pixels.

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
interface

const
  WIDE = 1080; TALL = 1920;                       // a sheet, in pixels
  BOX = 80;                                       // half the side of the square in which a bug is drawn
  SHRINK = 5; SIDE = 2 * BOX div SHRINK;          // what the bird sees: SIDE x SIDE pixels in 3 colours
  NINE = 9;                                       // bugs in a picture, and pecks for a bird that searches it
  GENES = 21;
  GENE: array[0..GENES - 1] of string = ('red_a', 'green_a', 'blue_a', 'red_b', 'green_b', 'blue_b', 'size', 'stretch',
    'turn', 'sharp', 'balance', 'spots', 'red_s', 'green_s', 'blue_s', 'cracks', 'grain', 'relief', 'height', 'ragged', 'eyes');

type
  TColour = array[0..2] of single;
  TGenes = array[0..GENES - 1] of single;         // each from 0 to 1
  TBug = record
    G: TGenes;
    px, py: single;                               // where its pattern is cut from an endless one
  end;
  TPlace = record sheet, x, y: integer; lean: single; end;      // lean: radians off head-up
  TSheet = array of byte;                         // red, green, blue, row by row
  TPaint = record c: TColour; alpha, dark: single; end;         // a bug's pixel: its colour, its cover, its shadow
  TStamp = array[-BOX..BOX - 1, -BOX..BOX - 1] of TPaint;
  TView = array[0..SIDE * SIDE * 3 - 1] of single;
  TSeenBug = record bug: TBug; place: TPlace; end;
  TPeck = record x, y, got: integer; end;         // got: the number of the bug it gets, or -1
  TPecks = array[0..NINE - 1] of TPeck;
  TScene = record                                 // a picture that both birds have searched
    bugs: array[0..NINE - 1] of TSeenBug;
    blue, green: TPecks;                          // the pecks of the blue bird, which only knows generation 1; of the green one
  end;

procedure GrowBark(Seed: integer; out S: TSheet);
procedure DrawBug(const B: TBug; Lean: single; out P: TStamp);
procedure PutBug(const P: TStamp; X, Y: integer; var S: TSheet);
// The bird's view of a square of a sheet; Bug may be nil.
procedure Look(const S: TSheet; X, Y, DX, DY: integer; Bug: Pointer; out V: TView);
function NewBug(): TBug;
procedure SaveSheet(const FileName: string; const S: TSheet);

implementation

uses Classes, Math;

const
  CELL = 8; TILE = 1024;                          // smooth noise: a random value every 8 samples, repeats after 128
  LONG = 65; BROAD = 40;                          // half a body
  LIGHTX = -0.55; LIGHTY = -0.70;                 // the light comes from the top left
  FINE = 2;                                       // the body's shape is kept at half pixels

type
  TShape = record body, leg, shade, nx, ny, edge, eye: single; end;

var
  Noise: array[0..5, 0..TILE - 1, 0..TILE - 1] of single;
  Shape: array[-BOX * FINE..BOX * FINE, -BOX * FINE..BOX * FINE] of TShape;

procedure MakeNoise();
var k, x, y, n, i, j: integer; a: array of single; fx, fy: single;
  function Ease(q: single): single; begin Result := q * q * q * (q * (6 * q - 15) + 10); end;
begin
  RandSeed := 20260101; n := TILE div CELL; SetLength(a, n * n);
  for k := 0 to High(Noise) do
  begin
    for i := 0 to n * n - 1 do a[i] := 2 * Random - 1;
    for y := 0 to TILE - 1 do for x := 0 to TILE - 1 do
    begin
      i := x div CELL; j := y div CELL; fx := Ease((x mod CELL) / CELL); fy := Ease((y mod CELL) / CELL);
      Noise[k, y, x] := (a[j * n + i] * (1 - fx) + a[j * n + (i + 1) mod n] * fx) * (1 - fy)
        + (a[((j + 1) mod n) * n + i] * (1 - fx) + a[((j + 1) mod n) * n + (i + 1) mod n] * fx) * fy;
    end;
  end;
end;

// Smooth noise from -1 to 1 that changes over a distance of 1.
function N(k: integer; x, y: single): single; inline;
var i, j, i1, j1: integer; fx, fy: single;
begin
  x := x * CELL + 131072; y := y * CELL + 131072; i := Trunc(x); j := Trunc(y); fx := x - i; fy := y - j;
  i := i and (TILE - 1); j := j and (TILE - 1); i1 := (i + 1) and (TILE - 1); j1 := (j + 1) and (TILE - 1);
  Result := (Noise[k, j, i] * (1 - fx) + Noise[k, j, i1] * fx) * (1 - fy) + (Noise[k, j1, i] * (1 - fx) + Noise[k, j1, i1] * fx) * fy;
end;

function Clip(x: single): single; inline;
begin if x < 0 then Result := 0 else if x > 1 then Result := 1 else Result := x; end;

function Step(a, b, x: single): single; inline;
begin x := Clip((x - a) / (b - a)); Result := x * x * (3 - 2 * x); end;

procedure Mix(var c: TColour; r, g, b, k: single); inline;
begin c[0] := c[0] + (r - c[0]) * k; c[1] := c[1] + (g - c[1]) * k; c[2] := c[2] + (b - c[2]) * k; end;

// ------------------------------------------------------------------ the grounds
procedure GrowBark(Seed: integer; out S: TSheet);
var x, y, i: integer; ox, oy, u, v, h, p, q, light, lichen, crack: single; c: TColour; Row, Next: array[0..WIDE] of single;
  function Height(x, y: single): single;
  begin
    u := x + 26 * N(0, x / 210, y / 150) + 7 * N(1, x / 40, y / 46); v := y;
    crack := 1 - Step(0.0, 0.2, Abs(N(2, u / 47, v / 210) + 0.25 * N(3, u / 14, v / 40)));
    Result := 0.5 * N(3, u / 13, v / 62) + 0.3 * N(4, u / 6.5, v / 26) + 0.2 * N(5, u / 22, v / 24) - 0.75 * crack;
  end;
begin
  RandSeed := Seed; ox := Random * 100000; oy := Random * 100000; SetLength(S, WIDE * TALL * 3);
  for x := 0 to WIDE do Next[x] := Height(ox + x, oy);
  for y := 0 to TALL - 1 do
  begin
    Row := Next; for x := 0 to WIDE do Next[x] := Height(ox + x, oy + y + 1);
    for x := 0 to WIDE - 1 do
    begin
      h := Row[x]; light := (LIGHTX * (Row[x + 1] - h) + LIGHTY * (Next[x] - h)) * -1;
      c[0] := 0.20; c[1] := 0.145; c[2] := 0.11;
      Mix(c, 0.47, 0.375, 0.29, Step(-0.75, -0.02, h)); Mix(c, 0.68, 0.585, 0.475, Step(0.0, 0.62, h));
      p := ox + 0.8 * x + 0.6 * y; q := oy + 0.8 * y - 0.6 * x;      // a turned grid: no blotch follows the picture's edges
      lichen := Step(0.16, 0.40, 0.65 * N(0, p / 74, q / 74) + 0.5 * N(1, (p + q) / 47, (p - q) / 47) + 0.3 * N(4, p / 12, q / 12)) * Step(-0.5, 0.0, h);
      Mix(c, 0.61, 0.65, 0.54, 0.6 * lichen);
      h := 1 - 2.3 * light + 0.10 * N(5, (ox + x) / 2.1, (oy + y) / 2.8);
      for i := 0 to 2 do S[(y * WIDE + x) * 3 + i] := Round(255 * Clip(c[i] * h));
    end;
  end;
end;

// ------------------------------------------------------------------ the bugs
// Half the body's width at v, from the head (-1) to the tail (1).
function HalfWidth(v: single): single;
begin
  if Abs(v) >= 1 then Exit(0);
  if v < -0.62 then Result := 0.45 * Sqrt(Max(0, 1 - Sqr((v + 0.60) / 0.40)))           // the head
  else Result := Sqrt(Max(0, 1 - Power(Abs((v - 0.12) / 0.88), 2.6))) * (0.88 + 0.12 * Cos(3 * (v - 0.1)));
  if (v > -0.78) and (v < -0.62) then Result := Max(Result, Sqrt(Max(0, 1 - Power(Abs((v - 0.12) / 0.88), 2.6))));
end;

function ToSegment(x, y, x0, y0, x1, y1: single): single;
var k: single;
begin
  k := Clip(((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / (Sqr(x1 - x0) + Sqr(y1 - y0)));
  Result := Sqrt(Sqr(x - x0 - k * (x1 - x0)) + Sqr(y - y0 - k * (y1 - y0)));
end;

procedure MakeShape();
const                                             // knee and foot of the three right legs; the tip of the feeler
  HIP: array[0..2, 0..5] of single = ((26, -26, 45, -40, 52, -58), (32, 2, 53, 4, 63, 18), (28, 26, 46, 40, 50, 62));
var i, j, k, q: integer; x, y, w, d, best, e: single; Out1: array of single;
begin
  SetLength(Out1, 4 * (LONG + 2));
  for j := -BOX * FINE to BOX * FINE do for i := -BOX * FINE to BOX * FINE do with Shape[j, i] do
  begin
    x := Abs(i / FINE); y := j / FINE; best := 1e9;
    for q := -LONG to LONG do                     // distance to the outline, by way of its half widths
    begin
      w := BROAD * HalfWidth(q / LONG);
      if x <= w then d := Abs(y - q) else d := Sqrt(Sqr(x - w) + Sqr(y - q));
      if d < best then best := d;
    end;
    w := BROAD * HalfWidth(y / LONG);
    if x < w then                                 // inside: distance to the outline
    begin
      best := w - x;
      for q := -LONG to LONG do begin d := Sqrt(Sqr(Max(0, BROAD * HalfWidth(q / LONG) - x)) + Sqr(y - q)); if d < best then best := d; end;
      edge := best;
    end else edge := -best;
    body := Clip(edge + 0.5);
    d := 1e9;
    for k := 0 to 2 do
    begin
      d := Min(d, ToSegment(x, y, HIP[k, 0], HIP[k, 1], HIP[k, 2], HIP[k, 3]) - 1.3);
      d := Min(d, ToSegment(x, y, HIP[k, 2], HIP[k, 3], HIP[k, 4], HIP[k, 5]) - 0.6);
    end;
    d := Min(d, ToSegment(x, y, 8, -58, 17, -72) - 0.4); d := Min(d, ToSegment(x, y, 17, -72, 29, -76) - 0.2);
    leg := Clip(0.9 - d);
    e := Sqrt(Sqr(x - 11) + Sqr(y + 52)); eye := Clip(4.1 - e);
  end;
  for j := -BOX * FINE + 1 to BOX * FINE - 1 do for i := -BOX * FINE + 1 to BOX * FINE - 1 do with Shape[j, i] do
  begin                                           // the slope of a rounded back
    d := Clip(edge / 17); e := (1 - d) * (1 - d);
    nx := e * (Shape[j, i - 1].edge - Shape[j, i + 1].edge) * FINE / 2; ny := e * (Shape[j - 1, i].edge - Shape[j + 1, i].edge) * FINE / 2;
    shade := Clip(1 + edge / 9);
  end;
end;

function NewBug(): TBug;
var i: integer;
begin for i := 0 to GENES - 1 do Result.G[i] := Random; Result.px := Random * 1000; Result.py := Random * 1000; end;

procedure DrawBug(const B: TBug; Lean: single; out P: TStamp);
var
  x, y, i, across, along: integer; u, v, sn, cs, size, long1, ct, st, width, mid, bump, grain, hgt, ragged, cracks, inside, legs, feet, t0, t1, t2, k, light, groove, w: single;
  // the pattern's value at a place on the back: wavy streaks of two sizes; and how deep in a crack the place is
  function Pattern(u, v: single; out crack: single): single;
  var p, q: single;
  begin
    p := (u * ct + v * st) / size + B.px; q := (v * ct - u * st) / long1 + B.py;
    p := p + 0.5 * N(1, p / 3, q * 1.3);
    crack := cracks * (1 - Step(0.0, 0.22, Abs(N(2, p / 2.4, q / 2.2) + 0.2 * N(3, p * 1.1, q * 1.4))));
    Result := 0.62 * N(3, p, q) + 0.38 * N(4, p * 2.03, q * 2.03) - 0.5 * crack;
  end;
begin
  FillChar(P, SizeOf(P), 0); SinCos(Lean, sn, cs);
  size := 5 * Power(8, B.G[6]); long1 := size * Power(8, B.G[7]); SinCos(Pi * (B.G[8] - 0.5), st, ct);
  width := 0.03 + 0.6 * (1 - B.G[9]); mid := 0.8 * (B.G[10] - 0.5); cracks := B.G[15];
  grain := 0.06 + 0.12 * B.G[16]; bump := 3.2 * B.G[17]; hgt := B.G[18]; ragged := 9 * B.G[19]; legs := Step(0, 0.5, hgt);      // a flat bug pulls its legs in
  for y := -BOX to BOX - 1 do for x := -BOX to BOX - 1 do with P[y, x] do
  begin
    across := Round((x * cs + y * sn) * FINE); along := Round((y * cs - x * sn) * FINE);
    if (Abs(across) >= BOX * FINE) or (Abs(along) >= BOX * FINE) then Continue;
    u := across / FINE; v := along / FINE;
    // the shadow falls away from the light, farther below a high body
    i := Round(3 + 11 * hgt);
    dark := (0.06 + 0.62 * hgt) * Shape[EnsureRange(along - Round(i * 0.8), -BOX * FINE, BOX * FINE), EnsureRange(across - Round(i * 0.6), -BOX * FINE, BOX * FINE)].shade;
    with Shape[along, across] do
    begin
      inside := Clip(edge + 0.5 - ragged * (0.3 + 0.7 * Step(-46, -34, v)) * Abs(N(1, u / 7 + B.py, v / 7 + B.px)));      // a ragged outline is eaten into by noise, the head less
      k := leg * Step(-30 * legs - 1, -30 * legs, edge);
      if (inside <= 0) and (k <= 0) then Continue; feet := k;
      if inside > 0 then
      begin
        t0 := Pattern(u, v, groove); t1 := Pattern(u + 1, v, w); t2 := Pattern(u, v + 1, w);
        k := Step(mid - width, mid + width, t0);
        for i := 0 to 2 do P[y, x].c[i] := B.G[i] + (B.G[3 + i] - B.G[i]) * k;
        k := Step(0.55 - 0.6 * B.G[11], 0.7 - 0.6 * B.G[11], N(5, u / 14 + B.py, v / 14 + B.px) + 0.3 * N(4, u / 5, v / 5 + B.py));     // spots
        Mix(P[y, x].c, B.G[12], B.G[13], B.G[14], 0.9 * k); Mix(P[y, x].c, 0, 0, 0, 0.8 * groove);
        light := 1 + bump * (LIGHTX * (t1 - t0) + LIGHTY * (t2 - t0)) + grain * N(5, u / 2.1 + B.px, v / 2.8 + B.py)
          + hgt * (0.75 * (LIGHTX * nx + LIGHTY * ny) - 0.20 * (1 - Clip(edge / 5)));
        k := hgt * hgt * 0.75 * Step(0.6, 1, 1 - Sqrt(Sqr(u + 12) + Sqr((v + 8) / 2.2)) / 22);     // a glossy streak
        for i := 0 to 2 do P[y, x].c[i] := Clip(P[y, x].c[i] * light); Mix(P[y, x].c, 1, 1, 1, k);
        Mix(P[y, x].c, 0.05, 0.04, 0.04, (0.85 - 0.7 * B.G[20]) * eye);
        P[y, x].alpha := inside;
      end;
      if feet > inside then
      begin
        for i := 0 to 2 do P[y, x].c[i] := (P[y, x].c[i] * inside + (feet - inside) * 0.36 * (B.G[i] + B.G[3 + i])) / feet;
        P[y, x].alpha := feet;
      end;
    end;
  end;
end;

procedure Blend(const P: TPaint; var S: TSheet; at: integer); inline;
var i: integer;
begin
  if (P.alpha <= 0) and (P.dark <= 0) then Exit;
  for i := at to at + 2 do S[i] := Round(S[i] * (1 - P.dark) * (1 - P.alpha) + 255 * P.c[i - at] * P.alpha);
end;

procedure PutBug(const P: TStamp; X, Y: integer; var S: TSheet);
var i, j: integer;
begin for j := -BOX to BOX - 1 do for i := -BOX to BOX - 1 do Blend(P[j, i], S, ((Y + j) * WIDE + X + i) * 3); end;

procedure Look(const S: TSheet; X, Y, DX, DY: integer; Bug: Pointer; out V: TView);
type PStamp = ^TStamp;
var i, j, by: integer; Sum: array[0..SIDE * SIDE * 3 - 1] of integer; q, row: PInteger; at: PByte; P: ^TPaint; keep: single;
begin
  FillChar(Sum, SizeOf(Sum), 0);
  for j := 0 to 2 * BOX - 1 do
  begin
    at := @S[((Y - BOX + j) * WIDE + X - BOX) * 3]; row := @Sum[(j div SHRINK) * SIDE * 3]; by := j - BOX - DY;
    for i := 0 to 2 * BOX - 1 do
    begin
      q := row + (i div SHRINK) * 3;
      if (Bug <> nil) and (by >= -BOX) and (by < BOX) and (i >= DX) and (i < DX + 2 * BOX) then
      begin
        P := @PStamp(Bug)^[by, i - BOX - DX];
        if (P^.alpha > 0) or (P^.dark > 0) then
        begin
          keep := (1 - P^.dark) * (1 - P^.alpha);
          q[0] := q[0] + Round(at[0] * keep + 255 * P^.c[0] * P^.alpha); q[1] := q[1] + Round(at[1] * keep + 255 * P^.c[1] * P^.alpha);
          q[2] := q[2] + Round(at[2] * keep + 255 * P^.c[2] * P^.alpha); Inc(at, 3); Continue;
        end;
      end;
      q[0] := q[0] + at[0]; q[1] := q[1] + at[1]; q[2] := q[2] + at[2]; Inc(at, 3);
    end;
  end;
  for i := 0 to High(V) do V[i] := (Sum[i] / (SHRINK * SHRINK) - 110) / 64;
end;

procedure SaveSheet(const FileName: string; const S: TSheet);
var F: TFileStream; H: string;
begin
  H := 'P6 1080 1920 255' + #10; F := TFileStream.Create(FileName, fmCreate);
  try F.WriteBuffer(H[1], Length(H)); F.WriteBuffer(S[0], Length(S)); finally F.Free; end;
end;

initialization
  MakeNoise(); MakeShape();
end.
