program HideColorsInGray;
(*
HideColorsInGray: a walrus has lost his colourful parrot and faxes its picture to a police penguin. But a fax prints
only gray, and a red feather comes out exactly like a green one. How can the penguin find out the colours?

Two small networks go into the two fax machines. The hider (the walrus's network) turns the colour picture into a gray
one; the restorer (the penguin's network) sees only that gray picture, cut to whole numbers from 0 to 255, and has to
give the colours back. They are trained together: "stay close to the ordinary gray" and "let your partner restore the
colours". Nothing says where to put the colours: they invent a faint pattern. The five palette colours have, at every
brightness, the same ordinary gray to the byte, and every part of every parrot gets its own random brightness, so an
ordinary gray picture says nothing about colour. A twin of the restorer learns from ordinary gray pictures only.
The program tests all this and writes HideColorsInGray.html, where both networks run (grayview.js).
The idea is known from CycleGAN; how a gradient goes through two networks is also shown in examples/CycleGAN.

Usage: HideColorsInGray [SEED [PICTURES]]      (1 and 14000 training pictures)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.
*)

{$mode objfpc}{$H+}

uses
  {$IFDEF UNIX}cthreads,{$ENDIF}
  SysUtils, Math,
  neuralnetwork, neuralvolume,
  examplepage, examplenet;    // of ../shared

{$R grayview.res}

const
  cTitle   = 'Can a gray picture tell you the colours?';
  cProblem = 'A walrus has lost his colourful parrot, and faxes its picture to a police penguin across the sea. But the fax prints only gray, ' +
    'and a red feather comes out exactly like a green one. How can the penguin find out which colours to look for?';
  cColorNames: array[0..4] of string = ('red', 'gold', 'green', 'blue', 'purple');
  cPartNames: array[0..4] of string = ('tail', 'body', 'head', 'hat', 'wing');
  cReport  = 2000;            // training pictures between two progress lines
  cLearned = 60;              // % of the colours right from which on the texts call it a success
  cShown   = 4;               // parrots of the page
  cSize    = 64;
  cColors  = 5;
  cBatch   = 4;
  cRate    = 0.002;
  cUnit    = 16;              // gray levels per unit of the pattern
  cStay: double = 0.3;        // weight of "stay close to the ordinary gray"
  cLimit   = 3;               // gray levels, of 255, that a pixel may be away from the ordinary gray
  cWide    = 64;              // the same at the start of the training
  cNew     = 1000;            // new parrots for the test
  cLow     = 104;             // the gray levels a coloured part can have
  cHigh    = 140;
  cBase: array[0..cColors - 1, 0..2] of integer =
    ((255, 90, 95), (205, 134, 0), (20, 208, 104), (72, 152, 255), (215, 80, 255));     // red, gold, green, blue, purple
  // what a pixel shows; the first five are the coloured parts
  cTail = 0; cBody = 1; cHead = 2; cHat = 3; cWing = 4; cParts = 5;
  cBack = 5; cInk = 6; cBeak = 7; cWhite = 8; cPerch = 9; cKinds = 10;
  cOrdinary = 0; cNote = 1; cTwin = 2; cMoved = 3;
  cRowNames: array[0..3] of string = ('ordinary gray, penguin''s network', 'walrus''s network''s gray, penguin''s network',
    'ordinary gray, third network', 'pattern moved onto another parrot');

type
  TShape = array[0..cSize - 1, 0..cSize - 1] of byte;               // y, x
  TGray = array[0..cSize - 1, 0..cSize - 1] of byte;
  TPicture = array[0..cSize - 1, 0..cSize - 1, 0..2] of byte;
  TParrot = record
    Shape: TShape;
    Level: array[0..cKinds - 1] of integer;                         // the ordinary gray of each kind of pixel
    Color: array[0..cParts - 1] of integer;
  end;
  TShownParrots = array[0..cShown - 1] of TParrot;
  TResults = record
    Share: array[0..3] of double;                                   // % of the colours right, by cOrdinary to cMoved
    Whole, Biggest: integer;                                        // parrots with all colours right; largest change of a dot
    MeanChange: double;
  end;

var
  Palette: array[0..cColors - 1, 0..255, 0..2] of byte;

function TrueGray(R, G, B: integer): integer;
begin
  Result := Round(0.299 * R + 0.587 * G + 0.114 * B);
end;

// Every colour at every level, nudged until its ordinary gray is exactly that level.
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
// No pixel may end further than Limit from the ordinary gray: what is beyond is cut off.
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

// The pattern of one picture (its gray minus the ordinary gray) on top of another picture's ordinary gray.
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

// Restores the colours of Count new parrots. Full also tries the ordinary gray, the twin and the moved patterns.
function Test(Seed, Count: integer; Full: boolean; Limit: double): TResults;
var
  P, Q: TParrot;
  Rgb, RgbQ: TPicture;
  Plain, PlainQ, Gray, Same: TGray;
  i, x, y, k, d, leaks: integer;
  sum: double;
  hits: array[0..3] of integer;
begin
  RandSeed := 1000 * Seed;
  FillChar(hits, SizeOf(hits), 0);
  Result := Default(TResults);
  leaks := 0; sum := 0;
  for i := 1 to Count do
  begin
    MakeParrot(P);
    PaintParrot(P, Rgb, Plain);
    Hide(Rgb, Plain, Limit, Gray);
    for y := 0 to cSize - 1 do
      for x := 0 to cSize - 1 do
      begin
        d := Gray[y, x] - Plain[y, x];
        Result.Biggest := Max(Result.Biggest, Abs(d)); sum := sum + Abs(d);
      end;
    k := Right(P, Restorer, Gray, P.Color);
    Inc(hits[cNote], k); Inc(Result.Whole, Ord(k = cParts));
    if not Full then continue;
    Inc(hits[cOrdinary], Right(P, Restorer, Plain, P.Color));
    Inc(hits[cTwin], Right(P, Twin, Plain, P.Color));
    Q := Partner(P);
    PaintParrot(Q, RgbQ, PlainQ);
    Inc(hits[cMoved], Right(Q, Restorer, Moved(Gray, Plain, PlainQ), P.Color));     // P's colours on Q
    // the ordinary gray must be the same whatever the colours
    Q := P;
    for k := 1 to 4 do
    begin
      NewColors(Q);
      PaintParrot(Q, RgbQ, Same);
      Inc(leaks, Ord(not CompareMem(@Same, @Plain, SizeOf(Same))));
    end;
  end;
  for k := 0 to 3 do Result.Share[k] := 100 * hits[k] / Count / cParts;
  Result.MeanChange := sum / Count / cSize / cSize;
  if leaks > 0 then WriteLn('WARNING: ', leaks, ' ordinary gray pictures changed with the colours.');
end;

// ---- what the program says ---------------------------------------------------------------------------------

// What the numbers of this run allow to say, in the program and on the page.
function FollowsText(const R: TResults): string;
begin
  if R.Share[cNote] < cLearned then
    Exit(Format('In this run the networks did not practise enough: they bring back %.0f %% of the colours, and luck gives 20 %%.', [R.Share[cNote]]));
  Result := Format('A picture that looks like any gray picture can carry its colours, in a pattern of at most %d of 255 steps of gray. ' +
    'Nobody asked the networks to hide something. They were only corrected when the colours were wrong. So when a network does what seems impossible, ' +
    'look for a way that nobody thought of.', [R.Biggest]);
end;

procedure SayProblem();
begin
  WriteLn(cTitle); WriteLn;
  WriteLn('The problem');
  Say('  ', cProblem);
  Say('  ', 'Tail, body, head, hat and wing of the parrot are each red, gold, green, blue or purple. The fax prints only how bright a dot is, ' +
    'and every colour can be equally bright. So whoever guesses gets one part in five right.');
  WriteLn;
end;

procedure SayPractice(Lessons: integer);
begin
  WriteLn('The practice (about 20 minutes)');
  Say('  ', '(To see in two minutes how it runs, write 1 800 after the program name. That is too short to learn it.)');
  Say('  ', Format('Two small neural networks go into the two fax machines. The walrus''s network makes the gray picture. The penguin''s network ' +
    'sees only this gray picture and paints the colours. They practise together with %.0n parrots, and both are corrected when the colours are wrong.', [1.0 * Lessons]));
  Say('  ', Format('In the end, no dot may be more than %d of 255 steps lighter or darker than in an ordinary gray picture. At first, %d steps are allowed.', [cLimit, cWide]));
  Say('  ', 'A third network practises to paint the colours from ordinary gray pictures.');
  WriteLn;
  if Lessons > cReport then WriteLn('  Colours right in 50 new parrots (large is good, luck gives 20 %):');
end;

procedure SayColors(const Name: string; const Colors: array of integer);
var k: integer;
begin
  Write(Format('    %-32s', [Name]));
  for k := 0 to cParts - 1 do Write(cColorNames[Colors[k]]:8);
  WriteLn;
end;

procedure SayTest(const P: TParrot; const R: TResults);
var
  Rgb: TPicture; Plain, Gray: TGray;
  answer: array[0..cParts - 1] of integer;
  k: integer;

  procedure SayRow(Row: integer);
  begin
    WriteLn(Format('    %-46s%6.1f', [cRowNames[Row], R.Share[Row]]));
  end;

begin
  PaintParrot(P, Rgb, Plain);
  Hide(Rgb, Plain, cLimit, Gray);
  WriteLn('The test');
  WriteLn('  A new parrot, and what the penguin''s network paints:');
  Write('':36); for k := 0 to cParts - 1 do Write(cPartNames[k]:8); WriteLn;
  SayColors('the parrot', P.Color);
  Restore(Restorer, Plain); Read(P, Restored(Restorer), answer); SayColors('from the ordinary gray', answer);
  Restore(Restorer, Gray); Read(P, Restored(Restorer), answer); SayColors('from the walrus''s network''s gray', answer);
  WriteLn;
  Say('  ', Format('Colours right in %.0n new parrots, in %% (large is good, luck gives 20):', [1.0 * cNew]));
  SayRow(cTwin); SayRow(cOrdinary); SayRow(cNote);
  Say('  ', Format('The walrus''s network changed a dot by %.1f of 255 steps of gray on average, and at most by %d.', [R.MeanChange, R.Biggest]));
  WriteLn;
  WriteLn('Where are the colours?');
  if R.Share[cNote] < cLearned then
    Say('  ', 'Nowhere: with so little practice, the walrus''s network has found no way to tell them.')
  else
  begin
    Say('  ', 'In these small changes. They form a faint pattern, a code for the colours.');
    Say('  ', Format('The proof: the program takes the pattern of one parrot and adds it to the ordinary gray picture of another one. ' +
      'The penguin''s network then paints %.1f %% of the parts in the colours of the first parrot.', [R.Share[cMoved]]));
  end;
  WriteLn;
end;

// ---- the page ----------------------------------------------------------------------------------------------

// The layers with weights, one after the other. grayview.js knows how BuildNet connects them.
function JsonUNet(Net: TNNet): string;
var
  k: integer;
  Layer: TNNetLayer;
begin
  Result := '';
  for k := 1 to Net.GetLastLayerIdx() do
  begin
    Layer := Net.Layers[k];
    if Layer.Neurons.Count > 0 then AddItem(Result, JsonLayerWeights(Layer, Layer.Neurons[0].Weights.Size));
  end;
  Result := '[' + Result + ']';
end;

function JsonIntegers(const Values: array of integer): string;
var k: integer;
begin
  Result := '';
  for k := 0 to High(Values) do AddItem(Result, IntToStr(Values[k]));
  Result := '[' + Result + ']';
end;

function JsonNames(const Names: array of string): string;
var k: integer;
begin
  Result := '';
  for k := 0 to High(Names) do AddItem(Result, JsonText(Names[k]));
  Result := '[' + Result + ']';
end;

function JsonParrot(const P: TParrot): string;
var Bytes: string;
begin
  SetString(Bytes, PChar(@P.Shape), SizeOf(P.Shape));
  Result := '{"shape":' + JsonBytes(Bytes) + ',"levels":' + JsonIntegers(P.Level) + ',"colors":' + JsonIntegers(P.Color) + '}';
end;

procedure WritePage(const Parrots: TShownParrots; const R: TResults; Lessons: integer);
var
  Paints, List, Table: string;
  c, l, k: integer;
begin
  Paints := ''; List := ''; Table := '';
  for c := 0 to cColors - 1 do for l := cLow to cHigh do for k := 0 to 2 do Paints := Paints + Chr(Palette[c, l, k]);
  for k := 0 to cShown - 1 do AddItem(List, JsonParrot(Parrots[k]));
  for k := 0 to High(cRowNames) do AddItem(Table, JsonNumber(R.Share[k], 1));
  SavePage('HideColorsInGray.html', PageText(cTitle, 'grayView', '{"title":' + JsonText(cTitle) + ',"problem":' + JsonText(cProblem) +
    ',"follows":' + JsonText(FollowsText(R)) + ',"colorNames":' + JsonNames(cColorNames) + ',"partNames":' + JsonNames(cPartNames) +
    Format(',"size":%d,"low":%d,"high":%d,"unit":%d,"limit":%d,"learned":%d,"practised":%d,"cases":%d,"whole":%d,"shares":[%s]',
      [cSize, cLow, cHigh, cUnit, cLimit, cLearned, Lessons, cNew, R.Whole, Table]) +
    ',"paints":' + JsonBytes(Paints) + ',"parrots":[' + List + '],"hider":' + JsonUNet(Hider) + ',"restorer":' + JsonUNet(Restorer) + '}', 'exampleNet'));
end;

// Parrots for the page, each in five different colours.
procedure MakeShownParrots(out Parrots: TShownParrots);
var n, k, other, swap: integer;
begin
  for n := 0 to cShown - 1 do
  begin
    MakeParrot(Parrots[n]);
    for k := 0 to cParts - 1 do Parrots[n].Color[k] := k;
    for k := cParts - 1 downto 1 do
    begin
      other := Random(k + 1);
      swap := Parrots[n].Color[k]; Parrots[n].Color[k] := Parrots[n].Color[other]; Parrots[n].Color[other] := swap;
    end;
  end;
end;

var
  seed, lessons, i, x, y: integer;
  limit, off, pull, rate, ramp: double;
  P: TParrot;
  Rgb: TPicture;
  Plain, Gray: TGray;
  Results: TResults;
  Parrots: TShownParrots;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  DefaultFormatSettings.ThousandSeparator := ',';
  seed := StrToIntDef(ParamStr(1), 1);
  lessons := Max(cBatch, StrToIntDef(ParamStr(2), 14000));
  SayProblem();
  SayPractice(lessons);
  System.Flush(Output);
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
    if (i mod cReport = 0) and (i < lessons) then
    begin
      x := RandSeed;
      Results := Test(seed + 500, 50, false, limit);
      WriteLn(Format('    after %6.0n parrots%6.0f %%    a dot may change by up to %.0f steps', [1.0 * i, Results.Share[cNote], limit]));
      System.Flush(Output);
      RandSeed := x + i;
    end;
  end;
  if lessons > cReport then WriteLn;
  Results := Test(seed, cNew, true, cLimit);
  RandSeed := 1000 * seed + 3;
  MakeShownParrots(Parrots);
  SayTest(Parrots[1], Results);                                      // the parrot of the page's story
  WriteLn('What follows');
  Say('  ', FollowsText(Results));
  WriteLn;
  WritePage(Parrots, Results, lessons);
  Hider.Free; Restorer.Free; Twin.Free;
  InRgb.Free; ErrRgb.Free; InGray.Free; ErrGray.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
