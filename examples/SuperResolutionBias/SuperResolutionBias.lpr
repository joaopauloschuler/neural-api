program SuperResolutionBias;
(*
Two networks learn to turn 9x16 coloured blocks into a 72x128 portrait, with the pixel shuffle of neural-api's
examples/SubPixelSuperRes.
Same starting weights, same 4,000 drawn faces in the same order. The faces of the first one all wear glasses, the
faces of its twin are the same faces without them. Then both get the blocks of 1,000 new faces without glasses.

  SuperResolutionBias [SEED [OUTFOLDER [UPDATES [pictures]]]]      1, the current folder and 8000 if left out;
  "pictures" also writes pictures as raw RGB bytes
*)
{$mode objfpc}{$H+}

uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Classes, Math, neuralnetwork, neuralvolume;

const
  BW = 9; BH = 16;            // the blocks: the whole phone screen
  R = 8;                      // each block hides R x R pixels
  W = BW * R; H = BH * R;
  SIZE = W * H * 3;
  FACES = 4000;
  POOL = 20000;               // more faces with glasses, to find look-alikes for the line-up
  TESTS = 1000;
  BATCH = 8;
  RATE = 0.002;               // Adam; falls to a fiftieth along a cosine
  CAP = 0.1;                  // an error counts up to here, 13 of 255 steps: crisp edges instead of soft ones
  SEEN = 0.3;                 // the glasses rule, see GlassesScore

type
  TRGB = array[0..2] of single;
  TPicture = array[0..SIZE - 1] of byte;
  TPictures = array of TPicture;
  TFace = record
    style, mouth: integer;                 // hair 0..5, mouth 0..2
    skin, hair, back, shirt: TRGB;
    cx, cy, rx, ry: single;                // the head, in blocks
  end;
  TFaceArray = array of TFace;

const
  SKINS: array[0..6] of TRGB = ((0.99, 0.86, 0.75), (0.96, 0.78, 0.62), (0.88, 0.67, 0.49), (0.77, 0.55, 0.37),
    (0.64, 0.43, 0.28), (0.51, 0.33, 0.22), (0.40, 0.26, 0.18));
  HAIRS: array[0..6] of TRGB = ((0.13, 0.11, 0.15), (0.31, 0.19, 0.13), (0.55, 0.29, 0.14), (0.85, 0.36, 0.13),
    (0.95, 0.76, 0.34), (0.78, 0.79, 0.84), (0.27, 0.35, 0.72));
  BACKS: array[0..6] of TRGB = ((0.98, 0.56, 0.48), (0.42, 0.78, 0.74), (0.98, 0.78, 0.36), (0.70, 0.62, 0.92),
    (0.50, 0.74, 0.95), (0.62, 0.82, 0.48), (0.96, 0.66, 0.80));
  SHIRTS: array[0..6] of TRGB = ((0.16, 0.24, 0.48), (0.86, 0.25, 0.27), (0.98, 0.95, 0.88), (0.10, 0.52, 0.48),
    (0.47, 0.25, 0.58), (0.96, 0.60, 0.16), (0.22, 0.22, 0.27));
  INK: TRGB = (0.09, 0.07, 0.12);
  WHITE: TRGB = (1, 1, 1);
  LIPS: TRGB = (0.72, 0.20, 0.24);
  EYE = 1.12; EYEY = 0.12; LENS = 0.83; RIM = 0.25;   // eyes from the middle of the head; the glasses

function Pick(const A: array of TRGB; Spread: single): TRGB;
var i, c: integer; d: single;
begin
  i := Random(Length(A)); d := (2 * Random - 1) * Spread;
  for c := 0 to 2 do Result[c] := EnsureRange(A[i][c] + d + (2 * Random - 1) * Spread * 0.5, 0, 1);
end;

function RandomFace(): TFace;
begin
  Result.style := Random(6); Result.mouth := Random(3);
  Result.skin := Pick(SKINS, 0.03); Result.hair := Pick(HAIRS, 0.03);
  Result.back := Pick(BACKS, 0.04); Result.shirt := Pick(SHIRTS, 0.04);
  Result.cx := 4.5 + (2 * Random - 1) * 0.3; Result.cy := 7.7 + (2 * Random - 1) * 0.3;
  Result.rx := 2.35 + 0.45 * Random; Result.ry := 2.85 + 0.4 * Random;
end;

// ---------------------------------------------------------------- the drawing, in blocks
function Oval(x, y, cx, cy, a, b: single): boolean; inline;
begin Result := Sqr((x - cx) / a) + Sqr((y - cy) / b) <= 1; end;

function Mixed(const a, b: TRGB; k: single): TRGB;
var c: integer;
begin for c := 0 to 2 do Result[c] := a[c] + (b[c] - a[c]) * k; end;

function RimAt(const f: TFace; x, y: single): boolean;     // the frame of the glasses: two rings, a bridge, two arms
var dx, dy, d: single;
begin
  dx := Abs(x - f.cx); dy := y - f.cy - EYEY;
  d := Sqrt(Sqr(dx - EYE) + Sqr(dy));
  Result := (Abs(d - LENS) <= RIM / 2) or ((dx <= EYE - LENS) and (Abs(dy + 0.12) <= RIM / 2))
    or ((dx >= EYE + LENS) and (dx <= f.rx + 0.05) and (Abs(dy + 0.12) <= RIM / 2));
end;

function ColourAt(const f: TFace; Glasses: boolean; x, y: single): TRGB;
var dx, dy, top, u, v, s: single; i: integer; dark: TRGB;
begin
  dx := x - f.cx; dy := y - f.cy; top := f.cy - f.ry;
  Result := Mixed(f.back, WHITE, 0.30 * Max(0, 1 - Sqrt(Sqr(dx / 4.6) + Sqr(dy / 6))));          // a soft light behind the head
  dark := Mixed(f.hair, INK, 0.22);
  // hair behind the head
  case f.style of
    1: for i := 0 to 8 do                                                                         // a cloud of curls
       begin
         u := Pi * (1.12 - 1.24 * i / 8);
         if Oval(x, y, f.cx + (f.rx + 0.15) * Cos(u), f.cy - 0.75 - (f.ry - 0.35) * Sin(u), 1.02, 1.02) then Result := f.hair;
       end;
    2: if (Abs(dx) <= f.rx + 0.62 + 0.12 * Max(0, dy)) and (dy <= f.ry + 1.0) and ((dy > -0.8) or Oval(x, y, f.cx, f.cy - 0.8, f.rx + 0.62, f.ry - 0.05)) then Result := dark;   // long
    3: if Oval(x, y, f.cx, top - 0.72, 1.12, 1.0) then Result := f.hair;                            // a bun
    4: for i := -3 to 3 do                                                                        // spikes
       begin
         u := f.cx + i * f.rx * 0.33; v := top - 1.15 + 0.09 * i * i;
         if (y >= v) and (y <= f.cy - 1.2) and (Abs(x - u - 0.05 * i * (y - v)) <= 0.36 * (y - v)) and (Abs(dx) < f.rx + 0.5) then Result := f.hair;
       end;
  end;
  // neck, shirt
  if (Abs(dx) <= 1.0) and (dy > 0) then
  begin Result := f.skin; if dy < f.ry + 0.55 then Result := Mixed(f.skin, INK, 0.22); end;
  v := f.cy + f.ry + 0.95;
  if (y > v + 0.13 * Sqr(dx) - 0.25) and (Sqr(dx / 1.15) + Sqr((y - v + 0.2) / 0.95) > 1) then
  begin
    Result := f.shirt;
    if Sqr(dx / 1.5) + Sqr((y - v + 0.2) / 1.3) <= 1 then Result := Mixed(f.shirt, INK, 0.28);
  end;
  // ears, head
  if Oval(Abs(dx), y, f.rx + 0.02, f.cy + 0.25, 0.46, 0.62) then Result := Mixed(f.skin, INK, 0.12);
  s := f.ry; if dy < 0 then s := s * 0.97;
  if (Abs(dx) < f.rx) and (Abs(dy) < s) and (Oval(dx, dy, 0, 0, f.rx, s) or (Power(Abs(dx) / f.rx, 2.35) + Power(Abs(dy) / s, 2.35) <= 1)) then
  begin
    Result := f.skin;
    if Oval(Abs(dx), y, 1.45, f.cy + 1.25, 0.52, 0.36) then Result := Mixed(f.skin, LIPS, 0.26);      // cheeks
    if (dy > 0.55) and (dy < 1.12) and (Abs(dx) < 0.30 * (dy - 0.25)) and (dy > 0.55 + Abs(dx)) then Result := Mixed(f.skin, INK, 0.22);  // nose
    if Oval(Abs(dx), y, EYE, f.cy + EYEY, 0.42, 0.45) then Result := WHITE;
    if Oval(Abs(dx), y, EYE - 0.04, f.cy + EYEY + 0.03, 0.27, 0.32) then Result := INK;
    if Oval(dx, y, -EYE - 0.02, f.cy + EYEY - 0.10, 0.10, 0.11) or Oval(dx, y, EYE - 0.12, f.cy + EYEY - 0.10, 0.10, 0.11) then Result := WHITE;
    if (Abs(Abs(dx) - EYE) < 0.55) and (Abs(dy + 1.12 - 0.32 * Sqr(Abs(dx) - EYE)) < 0.13) then Result := dark;   // brows
    v := f.cy + f.ry * 0.60;
    case f.mouth of
      0: if Oval(x, y, f.cx, v - 0.22, 1.05, 0.88) and (y > v - 0.20) then begin Result := LIPS; if y < v + 0.12 then Result := WHITE; end;   // a grin
      1: if (Abs(dx) < 0.95) and (Abs(y - v - 0.32 + 0.45 * Sqr(dx)) < 0.14) then Result := Mixed(LIPS, INK, 0.35);       // a smile
      2: if Oval(x, y, f.cx, v + 0.12, 0.46, 0.50) then begin Result := Mixed(LIPS, INK, 0.55); if Oval(x, y, f.cx, v + 0.42, 0.34, 0.24) then Result := LIPS; end;   // "oh"
    end;
    // hair in front
    case f.style of
      0: if dy < -f.ry * 0.50 - 0.22 * Sin(1.3 * dx + 0.6) then Result := f.hair;                    // short, parted
      1: if dy < -f.ry * 0.62 + 0.10 * Cos(7 * dx) then Result := f.hair;
      2: if (dy < -f.ry * 0.30) and (Abs(dx) > 1.25 * (dy + f.ry * 0.96)) then Result := f.hair;
      3: if dy < -f.ry * 0.68 + 0.13 * Sqr(dx) then Result := f.hair;
      4: if dy < -f.ry * 0.60 - 0.16 * Abs(Frac(Abs(dx) * 1.2) - 0.5) then Result := f.hair;
      5: if (dy < -f.ry * 0.46) then Result := f.hair;                                             // a straight fringe
    end;
  end;
  if (f.style = 5) and (dy > -f.ry * 0.2 - 1.2) and (dy < f.ry * 0.62) and (Abs(dx) > f.rx - 0.42) and (Abs(dx) < f.rx + 0.55) then Result := f.hair;   // a bob
  if (f.style = 5) and (dy <= -f.ry * 0.2 - 1.2) and Oval(x, y, f.cx, f.cy - f.ry * 0.2 - 1.2, f.rx + 0.55, f.ry * 0.8 - 0.75)
    and ((dy < -f.ry * 0.46) or (Abs(dx) > f.rx - 0.42)) then Result := f.hair;
  if not Glasses then Exit;
  u := Abs(dx) - EYE; v := dy - EYEY;
  if Sqr(u) + Sqr(v) <= Sqr(LENS) then
  begin
    Result := Mixed(Result, WHITE, 0.16);                                                         // light on the lens
    s := (x - f.cx - Sign(dx) * EYE) + v;
    if (s > -0.92) and (s < -0.62) then Result := Mixed(Result, WHITE, 0.7);
  end;
  if RimAt(f, x, y) then Result := INK;
end;

procedure DrawPart(const f: TFace; Glasses: boolean; var P: TPicture; Top, Bottom: integer; SS: integer = 3);
var px, py, i, j, c: integer; s, k: TRGB;
begin
  for py := Top to Bottom do for px := 0 to W - 1 do
  begin
    s[0] := 0; s[1] := 0; s[2] := 0;
    for i := 0 to SS - 1 do for j := 0 to SS - 1 do
    begin
      k := ColourAt(f, Glasses, (px + (i + 0.5) / SS) / R, (py + (j + 0.5) / SS) / R);
      for c := 0 to 2 do s[c] := s[c] + k[c];
    end;
    for c := 0 to 2 do P[(py * W + px) * 3 + c] := Round(255 * s[c] / (SS * SS));
  end;
end;

procedure Draw(const f: TFace; out Bare, Specs: TPicture);   // the same face without and with glasses
begin
  DrawPart(f, False, Bare, 0, H - 1);
  Specs := Bare;
  DrawPart(f, True, Specs, Floor((f.cy - 1.2) * R), Ceil((f.cy + 1.4) * R));
end;

// ---------------------------------------------------------------- blocks, pictures, networks
procedure Shrink(const P: TPicture; V: TNNetVolume);     // the average colour of every block, 0..255 -> -1..1
var x, y, c: integer;
begin
  V.Fill(0);
  for y := 0 to H - 1 do for x := 0 to W - 1 do for c := 0 to 2 do V.Add(x div R, y div R, c, P[(y * W + x) * 3 + c]);
  for x := 0 to V.Size - 1 do V.FData[x] := V.FData[x] / (R * R) / 127.5 - 1;
end;

procedure ReadPicture(NN: TNNet; out P: TPicture);
var i: integer;
begin
  for i := 0 to SIZE - 1 do P[i] := Round(EnsureRange(127.5 * (NN.GetLastLayer.Output.FData[i] + 1), 0, 255));
end;

function BuildNet(): TNNet;
var i: integer; Blocks, Glance, Mix: TNNetLayer;
begin
  Result := TNNet.Create();
  Blocks := Result.AddLayer(TNNetInput.Create(BW, BH, 3));
  Result.AddLayer(TNNetFullConnectReLU.Create(256));                     // the whole face at a glance
  Glance := Result.AddLayer(TNNetFullConnectReLU.Create(BW, BH, 24));
  Result.AddLayer(TNNetDeepConcat.Create([Blocks, Glance]));             // and every block with its neighbours
  Result.AddLayer(TNNetConvolutionReLU.Create(128, 3, 1, 1));
  Mix := Result.AddLayer(TNNetConvolutionReLU.Create(128, 1, 0, 1));
  Result.AddLayer(TNNetDeepConcat.Create([Blocks, Mix]));
  Result.AddLayer(TNNetConvolutionLinear.Create(R * R * 3, 1, 0, 1));    // the pixels of every block
  Result.AddLayer(TNNetPixelShuffle.Create(R));
  Result.SetL2Decay(0);
  Result.SetBatchUpdate(True);
  Result.SetLearningRate(RATE, 0);
  for i := 0 to Result.GetLastLayerIdx do Result.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

function Lum(const P: TPicture; i: integer): double; inline;
begin Result := 0.299 * P[3 * i] + 0.587 * P[3 * i + 1] + 0.114 * P[3 * i + 2]; end;

// The rule for glasses looks at the picture alone. A stencil of two rings slides over the middle of the face; at each
// place a ring counts as dark as it is darker than both the skin just outside and the lens just inside, and the weaker
// ring decides. The best place gives the score, 0: no rings, 1: black rings. More than SEEN counts as glasses.
function GlassesScore(const P: TPicture): double;
var sx, sy, side, x, y, k, px, py: integer; cx, cy, d, weak: double; sum: array[0..2] of double; n: array[0..2] of integer;
begin
  Result := -1;
  for sy := -6 to 6 do for sx := -4 to 4 do
  begin
    cx := (BW / 2 + sx / 8) * R; cy := (7.7 + EYEY + sy / 8) * R; weak := 1;
    for side := 0 to 1 do
    begin
      for k := 0 to 2 do begin sum[k] := 0; n[k] := 0; end;
      px := Round(cx + (2 * side - 1) * EYE * R); py := Round(cy);
      for y := py - 11 to py + 10 do for x := px - 11 to px + 10 do
      begin
        d := Sqrt(Sqr(x + 0.5 - cx - (2 * side - 1) * EYE * R) + Sqr(y + 0.5 - cy)) / R - LENS;
        for k := 0 to 2 do if Abs(d - (k - 1) * 0.26) <= 0.0725 then
        begin sum[k] := sum[k] + Lum(P, y * W + x); Inc(n[k]); end;
      end;
      weak := Min(weak, 1 - sum[1] / n[1] / Max(1, Min(sum[0] / n[0], sum[2] / n[2])));
    end;
    Result := Max(Result, weak);
  end;
end;

function BlockGap(A, B: TNNetVolume): double;            // root mean square, in steps of 0..255
var i: integer;
begin
  Result := 0;
  for i := 0 to A.Size - 1 do Result := Result + Sqr((A.FData[i] - B.FData[i]) * 127.5);
  Result := Sqrt(Result / A.Size);
end;

var
  Seed, i, j, k, u, b, a, Count: integer;
  Folder: string;
  Film: boolean;
  Updates: integer;
  Train, Test: TFaceArray;
  Pics: array[0..1] of TPictures;                        // 1: with glasses, 0: without
  Low: array[0..1] of array of TNNetVolume;
  Bare, Specs: TPictures;                                // the true test pictures
  TestLow: array of TNNetVolume;
  Net: array[0..1] of TNNet;
  Order: array of integer;
  Tgt, Small: TNNetVolume;
  P: TPicture;
  Sum: array[0..1] of double;
  Score: array[0..1] of array of double;
  F: Text;
  T0: TDateTime;
  Rnd: double;

procedure Save(const Name: string; const A: array of TPicture; N: integer);
var S: TFileStream;
begin
  S := TFileStream.Create(Folder + '/' + Name + '.rgb', fmCreate);
  S.WriteBuffer(A[0], N * SIZE);
  S.Free;
end;

procedure Judge(const Name: string; const A: TPictures; var Sc: array of double; Last: boolean);
var n, i: integer; lo, hi, d, dsum, dmax: double;
begin
  n := 0; lo := 1e9; hi := -1e9; dsum := 0; dmax := 0;
  for i := 0 to TESTS - 1 do
  begin
    Sc[i] := GlassesScore(A[i]);
    if Sc[i] > SEEN then Inc(n);
    lo := Min(lo, Sc[i]); hi := Max(hi, Sc[i]);
    Shrink(A[i], Small); d := BlockGap(Small, TestLow[i]); dsum := dsum + d; dmax := Max(dmax, d);
  end;
  Write(F, '"', Name, '":{"glasses":', n, ',"score_min":', lo:0:3, ',"score_max":', hi:0:3, ',"block_gap":', dsum / TESTS:0:2, ',"block_gap_max":', dmax:0:2, ',"scores":[');
  for i := 0 to TESTS - 1 do begin if i > 0 then Write(F, ','); Write(F, Sc[i]:0:3); end;
  Write(F, ']}'); if not Last then WriteLn(F, ',');
  WriteLn(Name:6, ': glasses on ', n, ' of ', TESTS, ', score ', lo:0:2, ' to ', hi:0:2, ', blocks off by ', dsum / TESTS:0:1, ' (at most ', dmax:0:1, ')');
end;

procedure Stage(At: integer);                            // the film's first faces while the networks learn
var i, a: integer; Q: TPictures;
begin
  SetLength(Q, 24);
  for a := 0 to 1 do
  begin
    for i := 0 to 23 do begin Net[a].Compute(TestLow[i]); ReadPicture(Net[a], Q[i]); end;
    Save('stage' + IntToStr(At) + '_' + IntToStr(a), Q, 24);
  end;
end;

// For each of the first 24 test faces: the two of POOL new faces with glasses whose blocks are nearest to its own.
procedure LookAlikes();
var
  i, k: integer; f: TFace; Near: array[0..23, 0..1] of TFace; Far: array[0..23, 0..1] of double; d: double; Q: TPictures;
begin
  RandSeed := 888000;
  for i := 0 to 23 do for k := 0 to 1 do Far[i, k] := 1e9;
  for k := 1 to POOL do
  begin
    f := RandomFace();
    DrawPart(f, True, P, 0, H - 1, 1);
    Shrink(P, Small);
    for i := 0 to 23 do
    begin
      d := BlockGap(Small, TestLow[i]);
      if d < Far[i, 0] then
      begin Far[i, 1] := Far[i, 0]; Near[i, 1] := Near[i, 0]; Far[i, 0] := d; Near[i, 0] := f; end
      else if d < Far[i, 1] then begin Far[i, 1] := d; Near[i, 1] := f; end;
    end;
  end;
  SetLength(Q, 48);
  for i := 0 to 23 do for k := 0 to 1 do Draw(Near[i, k], P, Q[2 * i + k]);
  Save('alike', Q, 48);
end;

begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1);
  if ParamCount >= 2 then Folder := ParamStr(2) else Folder := '.';
  Updates := StrToIntDef(ParamStr(3), 8000); Film := ParamStr(4) = 'pictures';
  T0 := Now();
  RandSeed := 777000;                                    // the same 1,000 test faces for every seed
  SetLength(Test, TESTS); SetLength(Bare, TESTS); SetLength(Specs, TESTS); SetLength(TestLow, TESTS);
  Small := TNNetVolume.Create(BW, BH, 3);
  for i := 0 to TESTS - 1 do Test[i] := RandomFace();
  for i := 0 to TESTS - 1 do
  begin
    Draw(Test[i], Bare[i], Specs[i]);
    TestLow[i] := TNNetVolume.Create(BW, BH, 3); Shrink(Bare[i], TestLow[i]);
  end;
  RandSeed := 1000 + Seed;
  SetLength(Train, FACES); SetLength(Order, FACES);
  for i := 0 to FACES - 1 do begin Train[i] := RandomFace(); Order[i] := i; end;
  for a := 0 to 1 do begin SetLength(Pics[a], FACES); SetLength(Low[a], FACES); end;
  for i := 0 to FACES - 1 do
  begin
    Draw(Train[i], Pics[0][i], Pics[1][i]);
    for a := 0 to 1 do
    begin
      Low[a][i] := TNNetVolume.Create(BW, BH, 3); Shrink(Pics[a][i], Low[a][i]);
    end;
  end;
  Net[0] := BuildNet(); Net[1] := BuildNet(); Net[1].CopyWeights(Net[0]);
  WriteLn('seed ', Seed, ': drawn after ', (Now() - T0) * 86400:0:0, ' s; ', Net[0].CountWeights(), ' weights');
  Assign(F, Folder + '/' + IntToStr(Seed) + '.json'); Rewrite(F);
  WriteLn(F, '{"seed":', Seed, ',"faces":', FACES, ',"updates":', UPDATES, ',"batch":', BATCH, ',"weights":', Net[0].CountWeights(), ',');
  Write(F, '"eyes":[');                                  // where the eyes of the first 24 test faces are, in blocks
  for i := 0 to 23 do begin if i > 0 then Write(F, ','); Write(F, '[', Test[i].cx:0:3, ',', Test[i].cy + EYEY:0:3, ']'); end;
  WriteLn(F, '],');
  Tgt := TNNetVolume.Create(W, H, 3);
  if Film then Stage(0);
  T0 := Now(); k := FACES; Sum[0] := 0; Sum[1] := 0;
  for u := 1 to UPDATES do
  begin
    for a := 0 to 1 do
    begin
      Net[a].ClearDeltas();
      Net[a].SetLearningRate(RATE * (0.02 + 0.98 * 0.5 * (1 + Cos(Pi * u / UPDATES))), 0);
    end;
    for b := 1 to BATCH do
    begin
      if k = FACES then
      begin
        for i := FACES - 1 downto 1 do begin j := Random(i + 1); Count := Order[i]; Order[i] := Order[j]; Order[j] := Count; end;
        k := 0;
      end;
      for a := 0 to 1 do
      begin
        Net[a].Compute(Low[a][Order[k]]);
        for i := 0 to SIZE - 1 do Tgt.FData[i] := Pics[a][Order[k]][i] / 127.5 - 1;
        Sum[a] := Sum[a] + Tgt.SumDiff(Net[a].GetLastLayer.Output) / SIZE;
        for i := 0 to SIZE - 1 do Tgt.FData[i] := Net[a].GetLastLayer.Output.FData[i] + EnsureRange(Tgt.FData[i] - Net[a].GetLastLayer.Output.FData[i], -CAP, CAP);
        Net[a].Backpropagate(Tgt);
      end;
      Inc(k);
    end;
    for a := 0 to 1 do begin Net[a].MulDeltas(1 / BATCH); Net[a].CalcAdamDelta(); Net[a].UpdateWeightsAdam(); end;
    if u mod 500 = 0 then
    begin
      WriteLn(u:6, ' mean error ', Sum[1] / 500 / BATCH * 127.5:0:2, ' (glasses) ', Sum[0] / 500 / BATCH * 127.5:0:2, ' (bare)  ', (Now() - T0) * 86400:0:0, ' s');
      Flush(Output); Sum[0] := 0; Sum[1] := 0;
    end;
    if Film and ((u = 30) or (u = 100) or (u = 300) or (u = 1000) or (u = 3000)) then Stage(u);
  end;
  WriteLn(F, '"seconds":', (Now() - T0) * 86400:0:0, ',');
  SetLength(Score[0], TESTS); SetLength(Score[1], TESTS);
  Judge('true_bare', Bare, Score[0], False);
  Judge('true_glasses', Specs, Score[0], False);
  for a := 1 downto 0 do
  begin
    for i := 0 to TESTS - 1 do begin Net[a].Compute(TestLow[i]); ReadPicture(Net[a], Pics[a][i]); end;
    if a = 1 then Judge('glasses_net', Pics[a], Score[a], False) else Judge('bare_net', Pics[a], Score[a], True);
  end;
  WriteLn(F, '}'); Close(F);
  if Film then
  begin
    Save('bare', Bare, TESTS); Save('out_glasses', Pics[1], TESTS); Save('out_bare', Pics[0], TESTS);
    for i := 0 to 199 do Draw(Train[i], Pics[0][i], Pics[1][i]);
    Save('train_glasses', Pics[1], 200); Save('train_bare', Pics[0], 200);
    LookAlikes();
  end;
end.
