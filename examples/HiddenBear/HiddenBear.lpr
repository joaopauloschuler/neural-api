program HiddenBear;
(*
How does a bear know that he is hidden? He plays hide and seek with a goose and cannot see himself, so he has to judge from what he sees.

A small neural network judges for him. It gets what is in front of his eyes, a gray picture, and says how sure he is that he is hidden. It learns
from practice games: after each one it is told whether the goose saw him. In these games it is dark under a box and under a blanket, and there he
is always hidden. Then he holds his paws over his eyes on the open lawn. It is dark again, and he is sure again, but the goose sees him.

The second bear also practised with his paws over his eyes. The third bear was as tall as a grown-up bear in all his practice games.

What he sees is made by following light backwards from his eye through a garden of simple solids under an overcast sky, until it leaves the
garden or was thrown back too often. So it gets dark under a box or under a blanket by itself; nothing is painted dark.

At the end the program writes HiddenBear.html, a page that shows the same games with the eyes of the bear and with the eyes of the goose.

Usage: HiddenBear [GAMES]        practice games of each bear, 12000 by default

Coded by Claude (AI).
Copyright (C) 2026 Joao Paulo Schwarz Schuler

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
any later version.
*)
{$mode objfpc}{$H+}

{$R bearview.res}

uses {$IFDEF UNIX} cthreads, {$ENDIF} Classes, SysUtils, StrUtils, Math, FPImage, neuralnetwork, neuralvolume, neuralthread, examplepage, examplepicture;

const
  SIGHT = 32;                           // points along each side of what he sees
  WIDE = 1.19;                          // how far his view reaches to each side, one metre ahead
  PATHS = 5;                            // ways of light for each point
  BOUNCES = 4;
  GROWN = 4.0;                          // times as tall as the cub
  BATCH = 32;
  RATE = 0.002;
  TESTS = 100;                          // test games at every place
  NEW_GAMES = 1000;
  PAWS_TRIED = 0.1;                     // part of the practice games in which the second bear holds his paws over his eyes
  SHOWN = 3;                            // the page has the first test games of a place
  ACROSS = 960; DOWN = 465; VIEW = 0.5; // what the goose sees: points, and how far it reaches to each side, one metre ahead

type
  TV = record x, y, z: single; end;
  TPicture = array[0..SIGHT * SIGHT - 1] of single;
  TPlace = (plLawn, plPot, plTree, plBox, plShed, plPost, plUnderBox, plBlanket, plInShed, plPaws);
  TLife = (liCub, liBig, liPaws);      // how a bear practised: the first bear, the third one, the second one
  TAge = (agCub, agGrown);
  TShape = (shBall, shBlock, shPipe);   // a pipe is a round wall without lids

  TPaint = (pnGrass, pnFence, pnPot, pnFlowers, pnTrunk, pnLeaves, pnBox, pnShed, pnBlanket, pnFur, pnPaw, pnSeeker);      // only for what the goose sees

  { Turned round y by an angle. S: half sizes; for a pipe x is the radius and y half the height. }
  TSolid = record Shape: TShape; C, S: TV; Ca, Sa, Tone, R: single; Own: boolean; Paint: TPaint; end;

  { Random numbers that need no global state, so that every thread has its own. }
  TDice = object
    S: QWord;
    procedure Start(Seed: QWord);
    function One(): single;
    function Within(a, b: single): single;
    function Bell(): single;
  end;

  { One game: the garden, the bear, and the goose, who is the seeker. }
  TGarden = object
    Solids: array[0..63] of TSolid; Count, Met: integer; Paint: TPaint;       // Met: the solid of the last hit, -1 for the ground
    Head, Body, Eye, Seeker: TV; HeadR, BodyR, Yaw, Bright: single;
    procedure Add(Shape: TShape; const C, S: TV; Turn, Tone: single; Own: boolean = False);
    procedure Walls(x, z, W, D, H, Turn, Tone, Gap: single; Lid: boolean);
    function Hit(const O, D: TV; Far: single; WithHim: boolean; out T: single; out N: TV; out Shade: single): boolean;
    procedure Play(Place: TPlace; Size: single; var Dice: TDice);
    procedure See(var Dice: TDice; out P: TPicture);
    function Seen(): boolean;
  end;

  { The averages of the test games at one place, in %. Games: those that the page shows. }
  TMarks = record Light, Hidden: double; Sure: array[TLife] of double; Games: string; end;

  TSchool = class
    Nets: array[TLife] of TNNet; Steps: integer;
    procedure Run(Index, Threads: integer);
  end;

const
  TITLE = 'How does a bear know that he is hidden?';
  PROBLEM = 'A bear plays hide and seek with a goose. He cannot see himself, so he has to judge from what he sees: can the goose see me?';
  OFTEN: array[TPlace] of single = (0.18, 0.18, 0.08, 0.14, 0.09, 0.03, 0.10, 0.12, 0.08, 0);        // how often a cub picks each place

  ON_PAGE = [plLawn, plPot, plTree, plShed, plUnderBox, plBlanket, plPaws];           // bearview.js names them in this order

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
  Solids[Count].Tone := Tone; Solids[Count].Own := Own; Solids[Count].Paint := Paint; Solids[Count].R := Dot(S, S); if Shape = shPipe then Solids[Count].R := S.x * S.x + S.y * S.y; Inc(Count);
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
  if D.y < -1E-6 then begin k := -O.y / D.y; if (k > 1E-4) and (k < T) then begin T := k; Best := True; Shade := 0.22; Met := -1; end; end;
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
    T := k; Best := True; Met := i; Shade := Solids[i].Tone; with Solids[i] do N := V(Ca * m.x + Sa * m.z, m.y, Ca * m.z - Sa * m.x);
  end;
  Result := Best; if not Best then exit;
  N := Unit_(N); if Dot(N, D) > 0 then N := V(-N.x, -N.y, -N.z);
  p := Along(O, D, T); Shade := Shade * (1 + 0.3 * Sin(p.x * 47 + 5 * p.y) * Sin(p.y * 39 + p.z * 43));
end;

// A new game at a place, for somebody who is Size times as big as the cub. What stands about does not grow.
procedure TGarden.Play(Place: TPlace; Size: single; var Dice: TDice);
var i: integer; x, z, a, w, h, r, Off, Nose, Side, Deep, Low: single;

  procedure Pot(x, z, w, h: single);
  begin Paint := pnPot; Add(shPipe, V(x, h / 2, z), V(w, h / 2, 0), 0, Dice.Within(0.25, 0.6)); Paint := pnFlowers; Add(shBall, V(x, h, z), V(0.9 * w, 0.25, 0.9 * w), 0, Dice.Within(0.12, 0.3)); end;
  procedure Tree(x, z, w: single);
  begin Paint := pnTrunk; Add(shPipe, V(x, 1.2, z), V(w, 1.2, 0), 0, Dice.Within(0.12, 0.3)); Paint := pnLeaves; Add(shBall, V(x, 2.7, z), V(1.3, 0.9, 1.3), 0, 0.16); end;

begin
  Count := 0; Paint := pnFence; HeadR := 0.10 * Size; BodyR := 0.15 * Size; Nose := 0.07 * Size; Bright := Dice.Within(0.75, 1.15);
  for i := 0 to 1 do begin Add(shBlock, V(0, 0.8, 16 * i - 8), V(6, 0.8, 0.03), 0, Dice.Within(0.2, 0.5)); Add(shBlock, V(12 * i - 6, 0.8, 0), V(0.03, 0.8, 8), 0, Dice.Within(0.2, 0.5)); end;      // the fence
  repeat
    x := Dice.Within(-4, 4); z := Dice.Within(-6, 6); a := Dice.Within(0, 2 * Pi); r := Dice.Within(3, 9); Seeker := V(x + r * Sin(a), Dice.Within(1.0, 1.7), z + r * Cos(a));
  until (Abs(Seeker.x) < 5.6) and (Abs(Seeker.z) < 7.6);
  Body := V(x, BodyR, z); Head := V(x, 2.13 * BodyR, z); w := 0; h := 9; Side := Dice.Within(0, 2 * Pi);
  Paint := pnBox; if Place in [plShed, plInShed] then Paint := pnShed;
  case Place of
    plPot: begin w := Dice.Within(0.22, 0.42); h := Dice.Within(0.4, 0.85); Pot(x, z, w, h); end;
    plTree: begin w := Dice.Within(0.12, 0.35); Tree(x, z, w); end;
    plPost: begin w := Dice.Within(0.05, 0.09); Add(shPipe, V(x, 1.5, z), V(w, 1.5, 0), 0, Dice.Within(0.1, 0.4)); end;
    plBox: begin w := Dice.Within(0.26, 0.45); h := Dice.Within(0.5, 0.9); Walls(x, z, w, w, h, a, Dice.Within(0.2, 0.6), 0, True); end;
    plShed: begin w := Dice.Within(0.9, 1.3); Walls(x, z, w, w, 2.2, a + 0.2 * Dice.Bell(), Dice.Within(0.15, 0.4), 0, True); end;
    plInShed: begin Walls(x, z, 1.2, 1.0, 2.2, Side, Dice.Within(0.15, 0.4), Dice.Within(0.0, 0.6), True); end;
  end;
  if Place in [plPot, plTree, plPost, plBox, plShed] then
  begin                                 // behind it, seen from the goose. One time in four he sits down in a bad place.
    Off := 0.12 * Dice.Bell(); if Dice.One() < 0.25 then Off := Dice.Within(-Pi, Pi); r := w + Nose + HeadR + Dice.Within(0, 0.15); Head.x := x - Sin(a + Off) * r; Head.z := z - Cos(a + Off) * r;
    if Head.y > 0.8 * h then Head.y := Max(HeadR, h * Dice.Within(0.5, 0.8));                                             // a big one bends down until his face is behind it
    Low := Max(0, 1 - Head.y / (2.13 * BodyR)) * 1.6 * BodyR; Body.x := Head.x - Sin(a) * Low; Body.z := Head.z - Cos(a) * Low;
  end;
  Yaw := ArcTan2(Seeker.x - Head.x, Seeker.z - Head.z) + 0.2 * Dice.Bell(); Eye := V(Head.x + 1.03 * HeadR * Sin(Yaw), Head.y, Head.z + 1.03 * HeadR * Cos(Yaw));      // he looks to where the counting came from
  Paint := pnBox;
  if Place = plUnderBox then if Size = 1 then Walls(x, z, Dice.Within(0.26, 0.45), Dice.Within(0.26, 0.42), Dice.Within(0.5, 0.8), Side, Dice.Within(0.35, 0.6), 0, True) else
  begin                                 // too big for it: he sticks his face into it
    w := Dice.Within(0.26, 0.38); Deep := Dice.Within(0.5, 0.8); r := Sqrt(HeadR * HeadR - w * w); Low := Dice.Within(0.35, 0.6);
    for i := 0 to 1 do begin Off := (2 * i - 1) * w; Add(shBlock, V(Head.x + Sin(Yaw) * (r + Deep / 2) + Cos(Yaw) * Off, Head.y, Head.z + Cos(Yaw) * (r + Deep / 2) - Sin(Yaw) * Off), V(0.012, w, Deep / 2), Yaw, Low); Add(shBlock, V(Head.x + Sin(Yaw) * (r + Deep / 2), Head.y + Off, Head.z + Cos(Yaw) * (r + Deep / 2)), V(w, 0.012, Deep / 2), Yaw, Low); end;
    Add(shBlock, V(Head.x + Sin(Yaw) * (r + Deep), Head.y, Head.z + Cos(Yaw) * (r + Deep)), V(w, w, 0.012), Yaw, Low);
  end;
  Paint := pnBlanket;
  if Place = plBlanket then if Size = 1 then Add(shBall, V(x, 0, z), V(0.32, 0.5, 0.32), 0, Dice.Within(0.25, 0.7)) else Add(shBall, Head, V(1.12 * HeadR, 1.12 * HeadR, 1.12 * HeadR), 0, Dice.Within(0.25, 0.7));
  Paint := pnPaw;
  if Place = plPaws then for i := 0 to 1 do
  begin                                 // held on the face; some light comes in at their edges
    r := Dice.Within(0.21, 0.30) * HeadR; Off := (2 * i - 1) * Dice.Within(0.50, 0.62) * HeadR;
    Add(shBall, V(Eye.x + Sin(Yaw) * r + Cos(Yaw) * Off, Eye.y, Eye.z + Cos(Yaw) * r - Sin(Yaw) * Off), V(0.7 * HeadR, 0.8 * HeadR, 0.18 * HeadR), Yaw, 0.12, True);
  end;
  Paint := pnFur; Add(shBall, Head, V(HeadR, HeadR, HeadR), 0, 0.2, True); Add(shBall, Body, V(BodyR, BodyR, BodyR), 0, 0.2, True); Paint := pnSeeker; Add(shBall, V(Seeker.x, 0.5 * Seeker.y, Seeker.z), V(0.2, 0.55 * Seeker.y, 0.2), 0, Dice.Within(0.1, 0.7), True);
  for i := 1 to 14 do                   // other things, but not on him and not between him and the goose
  begin
    x := Dice.Within(-5, 5); z := Dice.Within(-7, 7); r := (x - Head.x) * Sin(a) + (z - Head.z) * Cos(a); w := Abs((x - Head.x) * Cos(a) - (z - Head.z) * Sin(a));
    if (Sqr(x - Head.x) + Sqr(z - Head.z) < Sqr(1.2 + 0.6 * Size)) or ((r > 0) and (w < 1.6)) or (Count > 48) then continue;
    case Trunc(4 * Dice.One()) of 0, 1: Pot(x, z, Dice.Within(0.22, 0.42), Dice.Within(0.4, 0.85)); 2: Tree(x, z, Dice.Within(0.12, 0.35)); else Paint := pnBox; Walls(x, z, 0.35, 0.35, 0.6, a, 0.4, 0, True); end;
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

// Does the goose see any of 90 places on his body and his head?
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

// How sure a network is that he is hidden, from 0 to 1.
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
    Dice.Start(100 + Ord(Life)); Size := 1; Paws := 0; if Life = liBig then Size := GROWN; if Life = liPaws then Paws := PAWS_TRIED;
    for s := 0 to Steps - 1 do
    begin
      Nets[Life].SetLearningRate(1, 0); Nets[Life].ClearDeltas(); Nets[Life].ClearTime();
      for i := 1 to BATCH do
      begin
        G.Play(Pick(Dice, Paws), Size, Dice); G.See(Dice, P); Seen := G.Seen(); Sure(Nets[Life], Picture, P);
        Wish.FData[0] := Ord(Seen); Wish.FData[1] := Ord(not Seen); Nets[Life].Backpropagate(Wish);
      end;
      if (Life = liCub) and ((s + 1) * 10 div Steps > s * 10 div Steps) then begin Write(' ', (s + 1) * BATCH); Flush(Output); end;
      Nets[Life].SetLearningRate(RATE * Min(1, 2 * (1 - s / Steps)), 0); Nets[Life].CalcAdamDelta(); Nets[Life].UpdateWeightsAdam();
    end;
  end;
  Picture.Free; Wish.Free;
end;

// ---- the page --------------------------------------------------------------------------------------------------------------------------------

// What the goose sees of a game, met by the same rays as everything else but painted like a cartoon. Ears, face, arms and feet are only drawn, and
// only if he is seen, so that a hidden bear stays hidden. Shows: how many points of the picture are bear. Head and body: middle and radius in the picture.
function SeekersView(G: TGarden; Place: TPlace; IsSeen: boolean; Turn: single): string;
type TInk = array[0..2] of single;
const
  INKS: array[TPaint] of TInk = ((0.45, 0.70, 0.30), (0.93, 0.90, 0.82), (0.80, 0.42, 0.26), (0.30, 0.58, 0.28), (0.50, 0.35, 0.24), (0.29, 0.58, 0.32), (0.83, 0.65, 0.42), (0.70, 0.31, 0.27), (0.36, 0.50, 0.82), (0.55, 0.35, 0.20), (0.76, 0.54, 0.35), (0, 0, 0));
  DARK: TInk = (0.12, 0.09, 0.09); TAN: TInk = (0.88, 0.72, 0.52); HILL: TInk = (0.52, 0.68, 0.50); SKY: TInk = (0.78, 0.88, 0.95); CLOUD: TInk = (0.93, 0.96, 0.98); WHITE: TInk = (1, 1, 1); PETALS: array[0..2] of TInk = ((0.98, 0.82, 0.30), (0.95, 0.45, 0.55), (1, 1, 1));
var
  Ink: array of array of TInk; Smooth, One: TInk; Ahead, Side, Up, Sun, Front, Across_: TV; Image: TFPMemoryImage; x, y, i, k, Shows: integer; Way, Pitch: single; IsEdge: boolean;

  function Mix(const a, b: TInk; Part: single): TInk; var c: integer; begin for c := 0 to 2 do Result[c] := a[c] + (b[c] - a[c]) * Part; end;
  function Oval(a, b, ra, rb: single): boolean; begin Result := Sqr(a / ra) + Sqr(b / rb) < 1; end;
  function Part(a: single): single; begin Result := a - Floor(a); end;
  procedure Fur(const At: TV; R: single); begin G.Add(shBall, At, V(R, R, R), 0, 0.2, True); end;
  function OnBear(s, u, f: single): TV; begin Result := V(G.Head.x + (Across_.x * s + Front.x * f) * G.HeadR, G.Head.y + u * G.HeadR, G.Head.z + (Across_.z * s + Front.z * f) * G.HeadR); end;

  // The colour of a thing at a place P: N is the way its surface looks.
  function Colour(const P, N: TV): TInk;
  var j: integer; S: TSolid; a, b, d, u, Light: single; q, m: TV;
  begin
    if G.Met < 0 then
    begin                               // grass, mown in stripes, darker at the foot of things
      Result := INKS[pnGrass]; if Part(P.x / 1.6) < 0.5 then Result := Mix(Result, WHITE, 0.08); Light := 1;
      for j := 0 to G.Count - 1 do
      begin
        S := G.Solids[j]; if (S.Paint in [pnSeeker, pnFlowers, pnLeaves]) or (S.C.y - S.S.y > 0.1) then continue;
        if S.Shape = shPipe then S.S.z := S.S.x; a := S.Ca * (P.x - S.C.x) - S.Sa * (P.z - S.C.z); b := S.Sa * (P.x - S.C.x) + S.Ca * (P.z - S.C.z);
        if S.Shape = shBlock then d := Sqrt(Sqr(Max(0, Abs(a) - S.S.x)) + Sqr(Max(0, Abs(b) - S.S.z))) else d := Sqrt(a * a + b * b) - 0.8 * S.S.x;
        if d < 0.06 then Light := Min(Light, 0.7) else if d < 0.16 then Light := Min(Light, 0.85);
      end;
      exit(Mix(DARK, Result, Light));
    end;
    S := G.Solids[G.Met]; Result := INKS[S.Paint]; q := V(P.x - S.C.x, P.y - S.C.y, P.z - S.C.z); m := V(S.Ca * N.x - S.Sa * N.z, N.y, S.Sa * N.x + S.Ca * N.z); q := V(S.Ca * q.x - S.Sa * q.z, q.y, S.Sa * q.x + S.Ca * q.z);
    u := q.x; if Abs(m.x) > 0.5 then u := q.z;
    case S.Paint of
      pnFence: if (Part(P.x + P.z) * 5 - Floor(Part(P.x + P.z) * 5) < 0.12) then Result := Mix(Result, DARK, 0.3);
      pnPot: if P.y > S.C.y + S.S.y - 0.07 then Result := Mix(Result, WHITE, 0.15) else if Abs(q.y) < 0.03 then Result := TAN;
      pnFlowers, pnLeaves: begin
          a := ArcTan2(q.z, q.x) * 3.5; b := q.y / S.S.y * 3; j := Trunc(Abs(Floor(a) * 7 + Floor(b) * 3));
          if S.Paint = pnFlowers then begin if Oval(Part(a) - 0.5, Part(b) - 0.5, 0.26, 0.3) and (j mod 2 = 0) then Result := PETALS[j mod 3]; end
          else if Oval(Part(a) - 0.5, Part(b) - 0.5, 0.4, 0.3) then Result := Mix(Result, WHITE, 0.1); end;
      pnBox: if Abs(u) < 0.035 then Result := Mix(Result, WHITE, 0.35);
      pnShed: begin
          if Abs(m.y) > 0.5 then Result := Mix(Result, DARK, 0.45) else if Part(P.y / 0.22) < 0.08 then Result := Mix(Result, DARK, 0.3);
          if (Abs(m.z) > 0.5) and (S.S.x > 0.1) and (P.y < 1.7) and (Abs(q.x) < 0.36) then begin Result := INKS[pnFence]; if (P.y < 1.63) and (Abs(q.x) < 0.3) then Result := INKS[pnBlanket]; if Oval(q.x - 0.2, P.y - 0.85, 0.04, 0.04) then Result := PETALS[0]; end; end;
      pnBlanket: if Part(ArcTan2(q.z, q.x) * 2.5) < 0.4 then Result := Mix(Result, WHITE, 0.55) else if Part(P.y / 0.16) < 0.3 then Result := Mix(Result, WHITE, 0.25);
      pnPaw: if (q.y > 0.15 * S.S.y) and (Abs(Part(q.x / S.S.x * 2.2) - 0.5) < 0.08) then Result := INKS[pnFur];
      pnFur: if Dot(N, Front) > 0 then
        begin
          a := Dot(N, Across_); b := N.y;
          if S.C.y = G.Head.y then
          begin                         // his face
            if Oval(a, b + 0.28, 0.42, 0.3) then Result := TAN;
            if Oval(a, b + 0.12, 0.16, 0.1) or Oval(Abs(a) - 0.36, b - 0.2, 0.1, 0.13) or ((b < -0.3) and (Abs(Sqrt(Sqr(a) + Sqr(b + 0.24)) - 0.17) < 0.03)) then Result := DARK;
            if Oval(Abs(a) - 0.33, b - 0.25, 0.04, 0.05) then Result := WHITE;
          end else if (S.C.y = G.Body.y) and Oval(a, b + 0.05, 0.6, 0.65) then Result := TAN;
        end;
    end;
    Light := Dot(N, Sun); if Light > 0.45 then Light := 1 else if Light > -0.1 then Light := 0.88 else Light := 0.74; Result := Mix(DARK, Result, Light);
  end;

  function Look(px, py: single): TInk;
  var D, N: TV; T, Shade, a: single;
  begin
    px := (2 * px / ACROSS - 1) * VIEW; py := (1 - 2 * py / DOWN) * VIEW * DOWN / ACROSS; D := Unit_(V(Ahead.x + Side.x * px + Up.x * py, Ahead.y + Up.y * py, Ahead.z + Side.z * px + Up.z * py));
    if G.Hit(G.Seeker, D, 60, True, T, N, Shade) then exit(Colour(Along(G.Seeker, D, T), N));
    G.Met := -1; a := ArcTan2(D.x, D.z); if D.y < 0.07 + 0.03 * Sin(3 * a) + 0.012 * Sin(11 * a) then exit(HILL);
    if Abs(D.y - 0.27 - 0.04 * Sin(5 * a)) < 0.05 * Sin(7 * a + 1) then Result := CLOUD else Result := SKY;
  end;

  function Spot(const At: TV; R: single): string;
  var d: TV; Deep: single;
  begin
    d := V(At.x - G.Seeker.x, At.y - G.Seeker.y, At.z - G.Seeker.z); Deep := Dot(d, Ahead) * VIEW;
    Result := Format('[%s,%s,%s]', [JsonNumber((1 + Dot(d, Side) / Deep) * ACROSS / 2, 1), JsonNumber(DOWN / 2 - Dot(d, Up) / Deep * ACROSS / 2, 1), JsonNumber(R / Deep * ACROSS / 2, 1)]);
  end;

begin
  for i := 0 to G.Count - 1 do if G.Solids[i].Paint = pnSeeker then k := i;
  Dec(G.Count); G.Solids[k] := G.Solids[G.Count];                                        // he does not see himself
  Way := ArcTan2(G.Head.x - G.Seeker.x, G.Head.z - G.Seeker.z) + Turn; Pitch := ArcTan2(0.5 - G.Seeker.y, Sqrt(Sqr(G.Head.x - G.Seeker.x) + Sqr(G.Head.z - G.Seeker.z)));
  Ahead := V(Sin(Way) * Cos(Pitch), Sin(Pitch), Cos(Way) * Cos(Pitch)); Side := V(Cos(Way), 0, -Sin(Way)); Up := V(-Sin(Way) * Sin(Pitch), Cos(Pitch), -Cos(Way) * Sin(Pitch));
  Sun := Unit_(V(-0.5 * Side.x - 0.4 * Sin(Way), 0.75, -0.5 * Side.z - 0.4 * Cos(Way))); Front := V(Sin(G.Yaw), 0, Cos(G.Yaw)); Across_ := V(Cos(G.Yaw), 0, -Sin(G.Yaw));
  if IsSeen then
  begin
    G.Paint := pnFur;
    for i := 0 to 1 do
    begin
      k := 2 * i - 1; Fur(OnBear(0.7 * k, 0.75, 0), 0.34 * G.HeadR);
      Fur(V(G.Body.x + (0.55 * k * Across_.x + 0.75 * Front.x) * G.BodyR, 0.26 * G.BodyR, G.Body.z + (0.55 * k * Across_.z + 0.75 * Front.z) * G.BodyR), 0.3 * G.BodyR);
      if Place = plPaws then for x := 0 to 3 do Fur(OnBear((1.35 - 0.1 * x) * k, -1.25 + 0.4 * x, 0.2 + 0.28 * x), 0.3 * G.HeadR);
    end;
  end;
  SetLength(Ink, DOWN, ACROSS); Shows := 0; for y := 0 to DOWN - 1 do for x := 0 to ACROSS - 1 do
  begin
    Ink[y, x] := Look(x + 0.5, y + 0.5); if (G.Met >= 0) and (G.Solids[G.Met].Paint in [pnFur, pnPaw]) then Inc(Shows);
  end;
  Image := TFPMemoryImage.Create(ACROSS, DOWN);
  for y := 0 to DOWN - 1 do for x := 0 to ACROSS - 1 do
  begin                                 // four looks where the colour changes, so that edges are smooth
    Smooth := Ink[y, x]; IsEdge := False;
    for i := 0 to 3 do IsEdge := IsEdge or not CompareMem(@Smooth, @Ink[EnsureRange(y + (i - 1) mod 2, 0, DOWN - 1), EnsureRange(x + (i - 2) mod 2, 0, ACROSS - 1)], SizeOf(TInk));
    if IsEdge then for i := 0 to 3 do begin One := Look(x + 0.25 + 0.5 * (i mod 2), y + 0.25 + 0.5 * (i div 2)); if i = 0 then Smooth := One else Smooth := Mix(Smooth, One, 1 / (i + 1)); end;
    Image.Colors[x, y] := FPColor(Round(65535 * Smooth[0]), Round(65535 * Smooth[1]), Round(65535 * Smooth[2]));
  end;
  Result := Format('"head":%s,"body":%s,"shows":%d,"view":%s', [Spot(G.Head, G.HeadR), Spot(G.Body, G.BodyR), Shows, JsonPicture(Image)]); Image.Free;
end;

// One game for the page: what he saw, how sure the first and the second bear are, whether the goose saw him, and what the goose saw.
function JsonGame(const G: TGarden; Place: TPlace; const P: TPicture; First, Second: single; IsSeen: boolean; Turn: single): string;
var i: integer; Points: string;
begin
  SetLength(Points, Length(P)); for i := 0 to High(P) do Points[i + 1] := Chr(Round(255 * P[i]));
  Result := Format('{"sees":%s,"sure":%s,"second":%s,"isSeen":%s,%s}', [JsonBytes(Points), JsonNumber(100 * First, 2), JsonNumber(100 * Second, 2), LowerCase(BoolToStr(IsSeen, True)), SeekersView(G, Place, IsSeen, Turn)]);
end;

// ---- the tests -------------------------------------------------------------------------------------------------------------------------------

var
  School: TSchool; Dice: TDice; Picture: TNNetVolume; Marks: array[TAge, TPlace] of TMarks;

// In how many of NEW_GAMES games of all kinds the first bear judges right.
function RightGames(): integer;
var k: integer; G: TGarden; P: TPicture;
begin
  Result := 0; for k := 1 to NEW_GAMES do begin G.Play(Pick(Dice, 0), 1, Dice); G.See(Dice, P); Inc(Result, Ord((Sure(School.Nets[liCub], Picture, P) > 0.5) <> G.Seen())); end;
end;

function Test(Place: TPlace; Age: TAge): TMarks;
var k, i: integer; G: TGarden; P: TPicture; Life: TLife; Trust: array[TLife] of single; IsSeen: boolean;
begin
  Result := Default(TMarks);
  for k := 1 to TESTS do
  begin
    if Age = agCub then G.Play(Place, 1, Dice) else G.Play(Place, GROWN, Dice); G.See(Dice, P); IsSeen := G.Seen();
    if not IsSeen then Result.Hidden := Result.Hidden + 100 / TESTS; for i := 0 to High(P) do Result.Light := Result.Light + 100 * P[i] / Length(P) / TESTS;
    for Life in TLife do begin Trust[Life] := Sure(School.Nets[Life], Picture, P); Result.Sure[Life] := Result.Sure[Life] + 100 * Trust[Life] / TESTS; end;
    if (k <= SHOWN) and (Place in ON_PAGE) then AddItem(Result.Games, JsonGame(G, Place, P, Trust[liCub], Trust[liPaws], IsSeen, 0.1 * (k - 2)));
  end;
end;

// He is sure that he is hidden, but the goose sees him nearly every time.
function IsFooled(Age: TAge; Place: TPlace; Life: TLife = liCub): boolean;
begin
  Result := (Marks[Age, Place].Sure[Life] >= 60) and (Marks[Age, Place].Hidden < 10);
end;

// Dark meant hidden for the cub: he is sure in the two dark places, and right.
function TrustsTheDark(): boolean;
var Place: TPlace;
begin
  Result := True; for Place in [plUnderBox, plBlanket] do Result := Result and (Marks[agCub, Place].Sure[liCub] >= 75) and (Marks[agCub, Place].Hidden = 100);
end;

// Why his paws fool him. Empty if they do not.
function Reason(): string;
begin
  Result := ''; if TrustsTheDark() and IsFooled(agCub, plPaws) then Result := 'In his practice, dark meant hidden: under a box or a blanket the goose never saw him.';
end;

function Conclusion(): string;
var First, Second: single;
begin
  First := Marks[agCub, plPaws].Sure[liCub]; Second := Marks[agCub, plPaws].Sure[liPaws];
  if Reason() <> '' then Result := 'A sign that was always right in practice can be wrong when something is new.'
  else if IsFooled(agCub, plPaws) then Result := Format('In this run the first bear did not learn to be sure both under a box and under a blanket. With his paws over his eyes he was %.1f %% sure, and wrong.', [First])
  else Result := Format('In this run the paws did not clearly fool the first bear: he was %.1f %% sure.', [First]);
  if First - Second >= 30 then Result := Result + Format(' The second bear had met this case, and he is much less sure: %.1f %% instead of %.1f %%.', [Second, First])
  else if Reason() <> '' then Result := Result + Format(' In this run the second bear did not learn much from his practice with his paws: he is %.1f %% sure.', [Second]);
end;

// ---- the output ------------------------------------------------------------------------------------------------------------------------------

procedure PrintHead(HasSecond: boolean);
begin
  if HasSecond then begin WriteLn('':28, 'light', 'how sure the':19, 'how sure the':19, 'how often he':19); WriteLn('':26, 'he sees', 'first bear is':19, 'second bear is':19, 'is hidden':19); end
  else begin WriteLn('':28, 'light', 'how sure he is':19, 'how often he':19); WriteLn('':26, 'he sees', 'that he is hidden':19, 'is hidden':19); end;
end;

procedure PrintRow(const Name: string; const M: TMarks; HasSecond: boolean);
begin
  Write('  ', Name, '':25 - Length(Name), M.Light:4:0, ' %', M.Sure[liCub]:17:1, ' %'); if HasSecond then Write(M.Sure[liPaws]:17:1, ' %'); WriteLn(M.Hidden:17:0, ' %');
end;

procedure PrintProblem();
begin
  WriteLn(TITLE); WriteLn;
  WriteLn('The problem'); Say('  ', PROBLEM); WriteLn;
end;

procedure Practise();
var Life: TLife; Threads: TNeuralThreadList;
begin
  for Life in TLife do School.Nets[Life] := NewNet();
  WriteLn('The practice: ', School.Steps * BATCH, ' games', IfThen(School.Steps * BATCH >= 6000, ' (3 to 12 minutes)', ''));
  Say('  ', Format('The bear is a small cub, and a small neural network judges for him. It gets what he sees, a gray picture of %d x %d points, and says how sure he is that he is hidden. After each game he is told whether the goose saw him. Two more bears practise, too.', [SIGHT, SIGHT]));
  Write('  Games played:'); Flush(Output);
  Threads := TNeuralThreadList.Create(3); Threads.StartProc(@School.Run); Threads.Free; WriteLn; WriteLn;
end;

procedure PrintCub(Right: integer);
const PRINTED: array[0..4] of TPlace = (plLawn, plPot, plShed, plUnderBox, plBlanket); NAMES: array[0..4] of string = ('On the open lawn', 'Behind a pot', 'Behind the shed', 'Under a box', 'Under a blanket');
var i: integer;
begin
  WriteLn('The test: new games');
  Say('  ', Format('In %d games at all kinds of places he judges right in %.1f %%. Now %d games at each place. He judges well when the last two numbers of a line are close.', [NEW_GAMES, 100 * Right / NEW_GAMES, TESTS])); WriteLn;
  PrintHead(False); for i := 0 to High(PRINTED) do PrintRow(NAMES[i], Marks[agCub, PRINTED[i]], False); WriteLn;
  if TrustsTheDark() then Say('  ', 'It is dark under the box and under the blanket. There he is sure, and he is right.')
  else Say('  ', 'In this run he did not learn to be sure both under the box and under the blanket.');
  WriteLn;

  WriteLn('Something new: he holds his paws over his eyes');
  Say('  ', 'He stands on the open lawn again. He never held his paws over his eyes in his practice.'); WriteLn;
  PrintHead(False); PrintRow('Paws over his eyes', Marks[agCub, plPaws], False); WriteLn;
  if Reason() <> '' then Say('  ', 'It is dark again, and he is sure again. But the goose sees him! ' + Reason())
  else if IsFooled(agCub, plPaws) then Say('  ', 'It is dark again, and he thinks that he is hidden. But the goose sees him!')
  else Say('  ', 'It is dark again, but in this run that does not clearly fool him.');
  WriteLn;
end;

// What the grown-up bears believe in the two dark places that are too small for them.
function GrownLesson(): string;
begin
  Result := '';
  if IsFooled(agGrown, plUnderBox) and IsFooled(agGrown, plBlanket) then Result := 'Grown up, the first bear is sure in the dark again. But most of him is outside, and the goose sees him.';
  if (Result <> '') and IsFooled(agGrown, plBlanket, liPaws) and (Marks[agCub, plPaws].Sure[liPaws] < 50) then Result := Result + ' The blanket fools the second bear, too: he had practised with his paws, but not with this.';
end;

procedure PrintSecondAndGrown();
begin
  WriteLn('A second bear, and both bears grown up');
  Say('  ', Format('The second bear wears a blue scarf. In about %.0f of 100 practice games he held his paws over his eyes, and each time he was told that the goose saw him. Grown up, both are %.0f times as tall and did not practise again. Only the face fits into the box, and only the head under the blanket.', [100 * PAWS_TRIED, GROWN])); WriteLn;
  PrintHead(True); PrintRow('Paws over his eyes', Marks[agCub, plPaws], True);
  PrintRow('Grown up: face in a box', Marks[agGrown, plUnderBox], True); PrintRow('Grown up: blanket on head', Marks[agGrown, plBlanket], True); WriteLn;
  if GrownLesson() <> '' then Say('  ', GrownLesson()) else Say('  ', 'In this run the box and the blanket do not both clearly fool the first bear when he is grown up.');
  Say('  ', Format('A third bear was always that tall in his practice. In the box he is %.1f %% sure.', [Marks[agGrown, plUnderBox].Sure[liBig]])); WriteLn;

  WriteLn('What follows'); Say('  ', Conclusion()); WriteLn;
end;

procedure SaveBearPage(Right: integer);
var Age: TAge; Place: TPlace; Places, Ages: string;
begin
  Ages := '';
  for Age in TAge do
  begin
    Places := '';
    for Place in ON_PAGE do with Marks[Age, Place] do
      AddItem(Places, Format('{"sure":%s,"second":%s,"hidden":%s,"games":[%s]}', [JsonNumber(Sure[liCub], 1), JsonNumber(Sure[liPaws], 1), JsonNumber(Hidden, 1), Games]));
    AddItem(Ages, '[' + Places + ']');
  end;
  SavePage('HiddenBear.html', PageText(TITLE, 'bearView', Format('{"title":%s,"problem":%s,"reason":%s,"conclusion":%s,"grownLesson":%s,"games":%d,"tests":%d,"right":%s,"pawsTried":%s,"grown":%s,"sight":%d,"across":%d,"down":%d,"ages":[%s]}',
    [JsonText(TITLE), JsonText(PROBLEM), JsonText(Reason()), JsonText(Conclusion()), JsonText(GrownLesson()), School.Steps * BATCH, TESTS, JsonNumber(100 * Right / NEW_GAMES, 1), JsonNumber(PAWS_TRIED, 2), JsonNumber(GROWN, 0), SIGHT, ACROSS, DOWN, Ages])));
end;

var
  Life: TLife; Place: TPlace; Right: integer;
begin
  RandSeed := 1; School := TSchool.Create; School.Steps := StrToIntDef(ParamStr(1), 12000) div BATCH; Picture := TNNetVolume.Create(SIGHT, SIGHT, 1);
  PrintProblem();
  Practise();
  Dice.Start(QWord(4115154435796589116));           // the dice of the tests
  Right := RightGames();
  for Place in TPlace do Marks[agCub, Place] := Test(Place, agCub);
  PrintCub(Right);
  for Place in TPlace do Marks[agGrown, Place] := Test(Place, agGrown);
  PrintSecondAndGrown();
  SaveBearPage(Right);
  for Life in TLife do School.Nets[Life].Free; Picture.Free; School.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
