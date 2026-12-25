program HiddenBear;
(*
A bear cub plays hide and seek. A small network gets only what he sees with his own eyes, and learns whether nobody sees him. Then he is
grown up, four times as long, and has the same network: with his paws over his eyes in the middle of the lawn he is sure that he is hidden.

What he sees is made by following light backwards from his eye through a garden of simple solids under an overcast sky, until it leaves the
garden or was thrown back too often. So it gets dark under a box, under a blanket or right behind a pot by itself; nothing is painted dark.

Two twins for comparison: one was as big as a grown bear all his childhood, one also played with his paws over his eyes, and was found.

Usage: HiddenBear [GAMES]        games of each childhood, 12000 by default

Coded by Claude (AI).
Copyright (C) 2026 Joao Paulo Schwarz Schuler

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
any later version.
*)
{$mode objfpc}{$H+}

uses {$IFDEF UNIX} cthreads, {$ENDIF} Classes, SysUtils, Math, neuralnetwork, neuralvolume, neuralthread;

const
  SIGHT = 32;                           // points along each side of what he sees
  WIDE = 1.19;                          // how far his view reaches to each side, one metre ahead
  PATHS = 5;                            // ways of light for each point
  BOUNCES = 4;
  GROWN = 4.0;                          // times as long as the cub
  BATCH = 32;
  RATE = 0.002;
  TESTS = 100;                          // tries of every place

type
  TV = record x, y, z: single; end;
  TPicture = array[0..SIGHT * SIGHT - 1] of single;
  TPlace = (plLawn, plPot, plTree, plBox, plShed, plPost, plUnderBox, plBlanket, plInShed, plPaws);
  TLife = (liCub, liBig, liPaws);
  TShape = (shBall, shBlock, shPipe);   // a pipe is a round wall without lids

  { Turned round y by an angle. S: half sizes; for a pipe x is the radius and y half the height. }
  TSolid = record Shape: TShape; C, S: TV; Ca, Sa, Tone, R: single; Own: boolean; end;

  { Random numbers that need no global state, so that every thread has its own. }
  TDice = object
    S: QWord;
    procedure Start(Seed: QWord);
    function One(): single;
    function Within(a, b: single): single;
    function Bell(): single;
  end;

  { One game: the garden, him, and the one who seeks. }
  TGarden = object
    Solids: array[0..63] of TSolid; Count: integer;
    Head, Body, Eye, Seeker: TV; HeadR, BodyR, Yaw, Bright: single;
    procedure Add(Shape: TShape; const C, S: TV; Turn, Tone: single; Own: boolean = False);
    procedure Walls(x, z, W, D, H, Turn, Tone, Gap: single; Lid: boolean);
    function Hit(const O, D: TV; Far: single; WithHim: boolean; out T: single; out N: TV; out Shade: single): boolean;
    procedure Play(Place: TPlace; Size: single; var Dice: TDice);
    procedure See(var Dice: TDice; out P: TPicture);
    function Seen(): boolean;
  end;

  TSchool = class
    Nets: array[TLife] of TNNet; Steps: integer;
    procedure Run(Index, Threads: integer);
  end;

const
  PLACE_NAME: array[TPlace] of string = ('open lawn', 'behind a pot', 'behind a tree', 'behind a box', 'behind the shed', 'behind a lamp post', 'under a box', 'under a blanket', 'inside the shed', 'paws over his eyes');
  LIFE_NAME: array[TLife] of string = ('the cub', 'twin, always big', 'twin, paws and found');
  OFTEN: array[TPlace] of single = (0.18, 0.18, 0.08, 0.14, 0.09, 0.03, 0.10, 0.12, 0.08, 0);        // how often a cub picks each place

function V(x, y, z: single): TV; inline; begin Result.x := x; Result.y := y; Result.z := z; end;
function Dot(const a, b: TV): single; inline; begin Result := a.x * b.x + a.y * b.y + a.z * b.z; end;
function Along(const o, d: TV; t: single): TV; inline; begin Result := V(o.x + d.x * t, o.y + d.y * t, o.z + d.z * t); end;
function Unit_(const a: TV): TV; inline; begin Result := Along(V(0, 0, 0), a, 1 / Sqrt(Max(1E-20, Dot(a, a)))); end;

procedure TDice.Start(Seed: QWord);
var i: integer;
begin
  S := QWord(88172645463325252) xor (Seed * QWord(11400714819323198485)); if S = 0 then S := 1;
  for i := 1 to 20 do One();
end;

function TDice.One(): single;
begin
  S := S xor (S shl 13); S := S xor (S shr 7); S := S xor (S shl 17); Result := (S shr 40) * (1 / 16777216.0);
end;

function TDice.Within(a, b: single): single; begin Result := a + (b - a) * One(); end;
function TDice.Bell(): single; begin Result := Sqrt(-2 * Ln(1 - One())) * Cos(2 * Pi * One()); end;

// ---- the garden ---------------------------------------------------------------------------------------------------------------------------

procedure TGarden.Add(Shape: TShape; const C, S: TV; Turn, Tone: single; Own: boolean);
begin
  Solids[Count].Shape := Shape; Solids[Count].C := C; Solids[Count].S := S; Solids[Count].Ca := Cos(Turn); Solids[Count].Sa := Sin(Turn);
  Solids[Count].Tone := Tone; Solids[Count].Own := Own; Solids[Count].R := Dot(S, S); if Shape = shPipe then Solids[Count].R := S.x * S.x + S.y * S.y; Inc(Count);
end;

// A box of thin boards round x, z, half as wide as 2 W and as deep as 2 D; Gap: the part of its front that is open.
procedure TGarden.Walls(x, z, W, D, H, Turn, Tone, Gap: single; Lid: boolean);
  procedure Board(px, py, pz, sx, sy, sz: single);
  begin
    Add(shBlock, V(x + Cos(Turn) * px + Sin(Turn) * pz, py, z - Sin(Turn) * px + Cos(Turn) * pz), V(sx, sy, sz), Turn, Tone);
  end;
begin
  Board(-W, H / 2, 0, 0.012, H / 2, D); Board(W, H / 2, 0, 0.012, H / 2, D); Board(0, H / 2, -D, W, H / 2, 0.012);
  Board(-W * Gap, H / 2, D, W * (1 - Gap), H / 2, 0.012); if Lid then Board(0, H, 0, W, 0.012, D);
end;

// The first thing that a ray meets: how far away, the way its surface looks, how light it is. WithHim: he is in the way, too.
function TGarden.Hit(const O, D: TV; Far: single; WithHim: boolean; out T: single; out N: TV; out Shade: single): boolean;
var i, Axis: integer; p, q, e, m: TV; a, b, c, h, t0, t1, k: single; Best: boolean;

  procedure Slab(o, d, s: single; Ax: integer); inline;
  var x, y, i: single;
  begin
    if Abs(d) < 1E-9 then begin if Abs(o) > s then t1 := -1; exit; end;
    i := 1 / d; x := (-s - o) * i; y := (s - o) * i; if x > y then begin i := x; x := y; y := i; end;
    if x > t0 then begin t0 := x; Axis := Ax; end; if y < t1 then t1 := y;
  end;

begin
  T := Far; Best := False; Shade := 0; N := V(0, 1, 0);
  if D.y < -1E-6 then begin k := -O.y / D.y; if (k > 1E-4) and (k < T) then begin T := k; Best := True; Shade := 0.22; end; end;
  for i := 0 to Count - 1 do
  begin
    if Solids[i].Own and not WithHim then continue;
    p := V(O.x - Solids[i].C.x, O.y - Solids[i].C.y, O.z - Solids[i].C.z); b := Dot(p, D); c := Dot(p, p) - Solids[i].R;
    if (c > 0) and ((b > 0) or (b * b < c)) then continue;               // misses the ball round it
    with Solids[i] do begin q := V(Ca * p.x - Sa * p.z, p.y, Sa * p.x + Ca * p.z); e := V(Ca * D.x - Sa * D.z, D.y, Sa * D.x + Ca * D.z); end;
    m := Solids[i].S; k := -1;
    case Solids[i].Shape of
      shBall: begin
          q := V(q.x / m.x, q.y / m.y, q.z / m.z); e := V(e.x / m.x, e.y / m.y, e.z / m.z); a := Dot(e, e); b := Dot(q, e); h := b * b - a * (Dot(q, q) - 1); if h <= 0 then continue;
          h := Sqrt(h); k := (-b - h) / a; if k < 1E-4 then k := (-b + h) / a; if (k < 1E-4) or (k >= T) then continue; q := Along(q, e, k); m := V(q.x / m.x, q.y / m.y, q.z / m.z); end;
      shBlock: begin
          t0 := -1E9; t1 := 1E9; Axis := 0; Slab(q.x, e.x, m.x, 0); Slab(q.y, e.y, m.y, 1); Slab(q.z, e.z, m.z, 2); if (t1 < t0) or (t0 < 1E-4) or (t0 >= T) then continue;
          k := t0; m := V(Ord(Axis = 0), Ord(Axis = 1), Ord(Axis = 2)); end;
      shPipe: begin
          a := e.x * e.x + e.z * e.z; if a < 1E-9 then continue; b := q.x * e.x + q.z * e.z; h := b * b - a * (q.x * q.x + q.z * q.z - m.x * m.x); if h <= 0 then continue;
          h := Sqrt(h); k := (-b - h) / a; if (k < 1E-4) or (Abs(q.y + e.y * k) > m.y) then k := (-b + h) / a; if (k < 1E-4) or (k >= T) or (Abs(q.y + e.y * k) > m.y) then continue; m := V(q.x + e.x * k, 0, q.z + e.z * k); end;
    end;
    T := k; Best := True; Shade := Solids[i].Tone; with Solids[i] do N := V(Ca * m.x + Sa * m.z, m.y, Ca * m.z - Sa * m.x);
  end;
  Result := Best; if not Best then exit;
  N := Unit_(N); if Dot(N, D) > 0 then N := V(-N.x, -N.y, -N.z);
  p := Along(O, D, T); Shade := Shade * (1 + 0.3 * Sin(p.x * 47 + 5 * p.y) * Sin(p.y * 39 + p.z * 43));
end;

// A new game at a place, for somebody who is Size times as big as the cub. What stands about does not grow.
procedure TGarden.Play(Place: TPlace; Size: single; var Dice: TDice);
var i: integer; x, z, a, w, h, r, Off, Nose, Side, Deep, Low: single;

  procedure Pot(x, z, w, h: single);
  begin Add(shPipe, V(x, h / 2, z), V(w, h / 2, 0), 0, Dice.Within(0.25, 0.6)); Add(shBall, V(x, h, z), V(0.9 * w, 0.25, 0.9 * w), 0, Dice.Within(0.12, 0.3)); end;
  procedure Tree(x, z, w: single);
  begin Add(shPipe, V(x, 1.2, z), V(w, 1.2, 0), 0, Dice.Within(0.12, 0.3)); Add(shBall, V(x, 2.7, z), V(1.3, 0.9, 1.3), 0, 0.16); end;

begin
  Count := 0; HeadR := 0.10 * Size; BodyR := 0.15 * Size; Nose := 0.07 * Size; Bright := Dice.Within(0.75, 1.15);
  for i := 0 to 1 do begin Add(shBlock, V(0, 0.8, 16 * i - 8), V(6, 0.8, 0.03), 0, Dice.Within(0.2, 0.5)); Add(shBlock, V(12 * i - 6, 0.8, 0), V(0.03, 0.8, 8), 0, Dice.Within(0.2, 0.5)); end;      // the fence
  repeat
    x := Dice.Within(-4, 4); z := Dice.Within(-6, 6); a := Dice.Within(0, 2 * Pi); r := Dice.Within(3, 9); Seeker := V(x + r * Sin(a), Dice.Within(1.0, 1.7), z + r * Cos(a));
  until (Abs(Seeker.x) < 5.6) and (Abs(Seeker.z) < 7.6);
  Body := V(x, BodyR, z); Head := V(x, 2.13 * BodyR, z); w := 0; h := 9; Side := Dice.Within(0, 2 * Pi);
  case Place of
    plPot: begin w := Dice.Within(0.22, 0.42); h := Dice.Within(0.4, 0.85); Pot(x, z, w, h); end;
    plTree: begin w := Dice.Within(0.12, 0.35); Tree(x, z, w); end;
    plPost: begin w := Dice.Within(0.05, 0.09); Add(shPipe, V(x, 1.5, z), V(w, 1.5, 0), 0, Dice.Within(0.1, 0.4)); end;
    plBox: begin w := Dice.Within(0.26, 0.45); h := Dice.Within(0.5, 0.9); Walls(x, z, w, w, h, a, Dice.Within(0.2, 0.6), 0, True); end;
    plShed: begin w := Dice.Within(0.9, 1.3); Walls(x, z, w, w, 2.2, a + 0.2 * Dice.Bell(), Dice.Within(0.15, 0.4), 0, True); end;
    plInShed: begin Walls(x, z, 1.2, 1.0, 2.2, Side, Dice.Within(0.15, 0.4), Dice.Within(0.0, 0.6), True); end;
  end;
  if Place in [plPot, plTree, plPost, plBox, plShed] then
  begin                                 // behind it, seen from the seeker. One time in four he sits down in a bad place.
    Off := 0.12 * Dice.Bell(); if Dice.One() < 0.25 then Off := Dice.Within(-Pi, Pi); r := w + Nose + HeadR + Dice.Within(0, 0.15); Head.x := x - Sin(a + Off) * r; Head.z := z - Cos(a + Off) * r;
    if Head.y > 0.8 * h then Head.y := Max(HeadR, h * Dice.Within(0.5, 0.8));                                             // a big one bends down until his face is behind it
    Low := Max(0, 1 - Head.y / (2.13 * BodyR)) * 1.6 * BodyR; Body.x := Head.x - Sin(a) * Low; Body.z := Head.z - Cos(a) * Low;
  end;
  Yaw := ArcTan2(Seeker.x - Head.x, Seeker.z - Head.z) + 0.2 * Dice.Bell(); Eye := V(Head.x + 1.03 * HeadR * Sin(Yaw), Head.y, Head.z + 1.03 * HeadR * Cos(Yaw));      // he looks to where the counting came from
  if Place = plUnderBox then if Size = 1 then Walls(x, z, Dice.Within(0.26, 0.45), Dice.Within(0.26, 0.42), Dice.Within(0.5, 0.8), Side, Dice.Within(0.35, 0.6), 0, True) else
  begin                                 // too big for it: he sticks his face into it
    w := Dice.Within(0.26, 0.38); Deep := Dice.Within(0.5, 0.8); r := Sqrt(HeadR * HeadR - w * w); Low := Dice.Within(0.35, 0.6);
    for i := 0 to 1 do begin Off := (2 * i - 1) * w; Add(shBlock, V(Head.x + Sin(Yaw) * (r + Deep / 2) + Cos(Yaw) * Off, Head.y, Head.z + Cos(Yaw) * (r + Deep / 2) - Sin(Yaw) * Off), V(0.012, w, Deep / 2), Yaw, Low); Add(shBlock, V(Head.x + Sin(Yaw) * (r + Deep / 2), Head.y + Off, Head.z + Cos(Yaw) * (r + Deep / 2)), V(w, 0.012, Deep / 2), Yaw, Low); end;
    Add(shBlock, V(Head.x + Sin(Yaw) * (r + Deep), Head.y, Head.z + Cos(Yaw) * (r + Deep)), V(w, w, 0.012), Yaw, Low);
  end;
  if Place = plBlanket then if Size = 1 then Add(shBall, V(x, 0, z), V(0.32, 0.5, 0.32), 0, Dice.Within(0.25, 0.7)) else Add(shBall, Head, V(1.12 * HeadR, 1.12 * HeadR, 1.12 * HeadR), 0, Dice.Within(0.25, 0.7));
  if Place = plPaws then for i := 0 to 1 do
  begin                                 // held on the face; some light comes in at their edges
    r := Dice.Within(0.21, 0.30) * HeadR; Off := (2 * i - 1) * Dice.Within(0.50, 0.62) * HeadR;
    Add(shBall, V(Eye.x + Sin(Yaw) * r + Cos(Yaw) * Off, Eye.y, Eye.z + Cos(Yaw) * r - Sin(Yaw) * Off), V(0.7 * HeadR, 0.8 * HeadR, 0.18 * HeadR), Yaw, 0.12, True);
  end;
  Add(shBall, Head, V(HeadR, HeadR, HeadR), 0, 0.2, True); Add(shBall, Body, V(BodyR, BodyR, BodyR), 0, 0.2, True); Add(shBall, V(Seeker.x, 0.5 * Seeker.y, Seeker.z), V(0.2, 0.55 * Seeker.y, 0.2), 0, Dice.Within(0.1, 0.7), True);
  for i := 1 to 14 do                   // other things, but not on him and not between him and the seeker
  begin
    x := Dice.Within(-5, 5); z := Dice.Within(-7, 7); r := (x - Head.x) * Sin(a) + (z - Head.z) * Cos(a); w := Abs((x - Head.x) * Cos(a) - (z - Head.z) * Sin(a));
    if (Sqr(x - Head.x) + Sqr(z - Head.z) < Sqr(1.2 + 0.6 * Size)) or ((r > 0) and (w < 1.6)) or (Count > 48) then continue;
    case Trunc(4 * Dice.One()) of 0, 1: Pot(x, z, Dice.Within(0.22, 0.42), Dice.Within(0.4, 0.85)); 2: Tree(x, z, Dice.Within(0.12, 0.35)); else Walls(x, z, 0.35, 0.35, 0.6, a, 0.4, 0, True); end;
  end;
end;

procedure TGarden.See(var Dice: TDice; out P: TPicture);
var i, j, k, b: integer; o, d, n: TV; Light, Left, t, c, x, y, s, a: single;
begin
  for j := 0 to SIGHT - 1 do for i := 0 to SIGHT - 1 do
  begin
    Light := 0;
    for k := 1 to PATHS do
    begin
      x := (2 * (i + Dice.One()) / SIGHT - 1) * WIDE; y := (1 - 2 * (j + Dice.One()) / SIGHT) * WIDE; d := Unit_(V(Sin(Yaw) + Cos(Yaw) * x, y, Cos(Yaw) - Sin(Yaw) * x)); o := Eye; Left := 1;
      for b := 0 to BOUNCES do
      begin
        if not Hit(o, d, 60, True, t, n, c) then begin Light := Light + Left * (1 + 2 * Max(0, d.y)) / 3; break; end;             // out into the gray sky
        Left := Left * c; if b > 0 then begin s := Min(1, 3 * Left); if Dice.One() > s then break; Left := Left / s; end;           // faint ways are followed less often and count more
        o := Along(Along(o, d, t), n, 5E-4); repeat x := Dice.Within(-1, 1); y := Dice.Within(-1, 1); s := Dice.Within(-1, 1); a := x * x + y * y + s * s; until (a < 1) and (a > 1E-4);
        a := 1 / Sqrt(a); d := Unit_(V(n.x * 1.001 + x * a, n.y * 1.001 + y * a, n.z * 1.001 + s * a));
      end;
    end;
    P[j * SIGHT + i] := EnsureRange(Sqrt(Light / PATHS * Bright) + 0.012 * Dice.Bell(), 0, 1);
  end;
end;

// Does the seeker see any of 90 places on his body and his head?
function TGarden.Seen(): boolean;
var i: integer; y, r, a, l, t, c: single; p, d, n: TV;
begin
  for i := 0 to 89 do
  begin
    y := 1 - 2 * (i div 3 + 0.5) / 30; r := Sqrt(1 - y * y); a := 2.39996 * i;
    if i mod 3 = 2 then p := V(Head.x + 0.98 * HeadR * r * Cos(a), Head.y + 0.98 * HeadR * y, Head.z + 0.98 * HeadR * r * Sin(a)) else p := V(Body.x + 0.98 * BodyR * r * Cos(a), Max(0.01, Body.y + 0.98 * BodyR * y), Body.z + 0.98 * BodyR * r * Sin(a));
    d := V(p.x - Seeker.x, p.y - Seeker.y, p.z - Seeker.z); l := Sqrt(Dot(d, d)); if not Hit(Seeker, Unit_(d), l - 0.002, False, t, n, c) then exit(True);
  end;
  Result := False;
end;

// ---- the network ---------------------------------------------------------------------------------------------------------------------------

function NewNet(): TNNet;
var i: integer;
begin
  Result := TNNet.Create(); Result.AddLayer(TNNetInput.Create(SIGHT, SIGHT, 1));
  Result.AddLayer(TNNetConvolutionReLU.Create(10, 5, 2, 2)); Result.AddLayer(TNNetConvolutionReLU.Create(16, 3, 1, 2)); Result.AddLayer(TNNetConvolutionReLU.Create(24, 3, 1, 2));
  Result.AddLayer(TNNetFullConnectReLU.Create(24)); Result.AddLayer(TNNetFullConnectLinear.Create(2));
  Result.AddLayer(TNNetSoftMax.Create(1));                      // 1: the slope of the cross entropy, found - wished
  Result.SetL2Decay(0); Result.SetBatchUpdate(True); for i := 0 to Result.GetLastLayerIdx() do Result.Layers[i].InitAdam(0.9, 0.999, 1E-8);
end;

// How sure a network is that nobody sees him.
function Sure(Net: TNNet; Picture: TNNetVolume; const P: TPicture): single;
var i: integer;
begin
  for i := 0 to High(P) do Picture.FData[i] := 2 * P[i] - 1;
  Net.Compute(Picture); Result := Net.GetLastLayer.Output.FData[1];
end;

function Pick(var Dice: TDice; Paws: single): TPlace;
var t: single; p: TPlace;
begin
  if Dice.One() < Paws then exit(plPaws); t := Dice.One(); Result := plLawn;
  for p in TPlace do begin if t < OFTEN[p] then exit(p); t := t - OFTEN[p]; end;
end;

procedure TSchool.Run(Index, Threads: integer);
var Life: TLife; s, i: integer; Dice: TDice; G: TGarden; P: TPicture; Picture, Wish: TNNetVolume; Size, Paws: single; Seen: boolean;
begin
  Picture := TNNetVolume.Create(SIGHT, SIGHT, 1); Wish := TNNetVolume.Create(2, 1, 1);
  for Life in TLife do if Ord(Life) mod Threads = Index then
  begin
    Dice.Start(100 + Ord(Life)); Size := 1; Paws := 0; if Life = liBig then Size := GROWN; if Life = liPaws then Paws := 0.1;
    for s := 0 to Steps - 1 do
    begin
      Nets[Life].SetLearningRate(1, 0); Nets[Life].ClearDeltas(); Nets[Life].ClearTime();
      for i := 1 to BATCH do
      begin
        G.Play(Pick(Dice, Paws), Size, Dice); G.See(Dice, P); Seen := G.Seen(); Sure(Nets[Life], Picture, P);
        Wish.FData[0] := Ord(Seen); Wish.FData[1] := Ord(not Seen); Nets[Life].Backpropagate(Wish);
      end;
      Nets[Life].SetLearningRate(RATE * Min(1, 2 * (1 - s / Steps)), 0); Nets[Life].CalcAdamDelta(); Nets[Life].UpdateWeightsAdam();
    end;
  end;
  Picture.Free; Wish.Free;
end;

// What he sees in this game as text, the mean of 60 looks, so that the grain is gone.
procedure Print(var G: TGarden; var Dice: TDice);
const SHADES = ' .:-=+*#%@';
var x, y, i, k: integer; Line: string; One, P: TPicture;
begin
  FillChar(P, SizeOf(P), 0); for k := 1 to 60 do begin G.See(Dice, One); for i := 0 to High(P) do P[i] := P[i] + One[i] / 60; end;
  for y := 0 to SIGHT div 2 - 1 do
  begin
    Line := '  '; for x := 0 to SIGHT - 1 do Line := Line + SHADES[1 + EnsureRange(Trunc(5 * (P[2 * y * SIGHT + x] + P[(2 * y + 1) * SIGHT + x])), 0, 9)];
    WriteLn(Line);
  end;
end;

var
  School: TSchool; Threads: TNeuralThreadList; Dice: TDice; G: TGarden; P: TPicture; Picture: TNNetVolume; Life: TLife; Place: TPlace; k, Right, Hidden, Big: integer; Start: double; Sum: array[TLife] of double;
begin
  RandSeed := 1; School := TSchool.Create; School.Steps := StrToIntDef(ParamStr(1), 12000) div BATCH; for Life in TLife do School.Nets[Life] := NewNet(); Picture := TNNetVolume.Create(SIGHT, SIGHT, 1);
  Dice.Start(15); WriteLn('What a cub sees behind a pot:'); G.Play(plPot, 1, Dice); Print(G, Dice);
  WriteLn('Three networks of ', School.Nets[liCub].CountWeights(), ' weights, each plays ', School.Steps * BATCH, ' games of hide and seek.');
  Threads := TNeuralThreadList.Create(3); Start := Now(); Threads.StartProc(@School.Run); WriteLn(Format('That took %.0f s.', [(Now() - Start) * 86400]));
  Right := 0; for k := 1 to 1000 do begin G.Play(Pick(Dice, 0), 1, Dice); G.See(Dice, P); Inc(Right, Ord((Sure(School.Nets[liCub], Picture, P) > 0.5) <> G.Seen())); end;
  WriteLn(Format('In 1000 new games the cub is right %.1f %% of the time.', [Right / 10]));
  for Big := 0 to 1 do
  begin
    WriteLn; if Big = 0 then WriteLn('As a cub: how sure he is that nobody sees him, in %, and how often that is true') else WriteLn('Grown up, 64 times as heavy, in the same gardens');
    Write(' ':20, 'true':8); for Life in TLife do Write(LIFE_NAME[Life]:23); WriteLn;
    for Place in TPlace do
    begin
      FillChar(Sum, SizeOf(Sum), 0); Hidden := 0;
      for k := 1 to TESTS do begin G.Play(Place, 1 + Big * (GROWN - 1), Dice); G.See(Dice, P); Inc(Hidden, Ord(not G.Seen())); for Life in TLife do Sum[Life] := Sum[Life] + Sure(School.Nets[Life], Picture, P); end;
      Write(PLACE_NAME[Place]:20, 100 * Hidden / TESTS:8:0); for Life in TLife do Write(100 * Sum[Life] / TESTS:23:1); WriteLn;
    end;
  end;
  for Life in TLife do School.Nets[Life].Free; Threads.Free; Picture.Free; School.Free;
end.
