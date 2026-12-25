program PaintForTwoLamps;
(*
PaintForTwoLamps: two lamps give the same white, but from different narrow bands of light. A small network mixes eight inks
so that a dot of paint has one wanted colour under lamp A and another one under lamp B. It practises with random pairs of
colours; then it paints a goldfish in a bowl that is there under one lamp and gone under the other.

Lamp, ink, paper and eye are computed in spectra, 380 to 780 nm in steps of 5 nm. The way forward and the slope on the way
back through eye, lamp and ink are written by hand; the library does the network in between.

Usage: PaintForTwoLamps [SEED [STEPS]]      (1 and 40000)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.
*)
{$mode objfpc}{$H+}

uses {$IFDEF UNIX}cthreads,{$ENDIF} Classes, SysUtils, Math, neuralnetwork, neuralvolume;

const
  WAVES = 81; INKS = 8;
  {$I cie1931.inc}
  PEAKS: array[0..1, 0..2] of double = ((442, 506, 596), (474, 542, 638));   // nm
  BAND = 14;                                   // nm, width of a lamp's band at half its height
  WHITE: array[0..2] of double = (0.96422, 1.0, 0.82521);                    // the white of both lamps (D50)
  PAPER = 0.9; LIMIT = 4.5;                    // what the paper reflects; the most of one ink
  DARK = 0.012; LIGHT = 0.65;                  // the random colours, per linear channel
  BATCH = 64; HIDDEN = 128; RATE = 0.002; TESTS = 4096;
  TO_XYZ: array[0..2, 0..2] of double = ((0.4124564, 0.3575761, 0.1804375), (0.2126729, 0.7151522, 0.0721750), (0.0193339, 0.1191920, 0.9503041));
  SCREEN: array[0..2] of double = (1.1760, 0.9757, 0.7221);                  // the lamps' white as linear red, green, blue
  // the picture: f fish, o its eye, w water, g glass, . wall
  BOWL: array[0..8] of string = ('...ggggggggggg...', '..g...........g..', '.gwwwwwwwwwwwwwg.', '.gwffwwffffwwwwg.', '.gwfffffffoffwwg.',
    '.gwffwffffffwwwg.', '.gwwwwwffwwwwwwg.', '..gwwwwwwwwwwwg..', '...ggggggggggg...');
  NAMES = 'fowg.';
  PAINTS: array[0..4, 0..2] of double = ((0.60, 0.17, 0.02), (0.02, 0.02, 0.03), (0.03, 0.09, 0.10), (0.40, 0.42, 0.38), (0.10, 0.06, 0.03));

type
  TColor = array[0..2] of double;
  TPair = array[0..1] of TColor;               // Lab under lamp A and under lamp B
  TInks = array[0..INKS - 1] of double;
  TSpectrum = array[0..WAVES - 1] of double;

var
  Seen: array[0..1, 0..WAVES - 1, 0..2] of double;     // what light of a wavelength adds to X, Y, Z under each lamp
  Ink: array[0..INKS - 1] of TSpectrum;
  Promises: integer = 2;                               // 1: only the colour under lamp A counts
  Net: TNNet; Asked, Error: TNNetVolume;

function Bell(X, Center, Width: double): double;
begin
  Result := Exp(-4 * Ln(2) * Sqr((X - Center) / Width));
end;

procedure MakeLampsAndInks(InkWidth: double);
var l, i, j, k: integer; m: array[0..2, 0..3] of double; f: double;
begin
  for l := 0 to 1 do
  begin                                        // three strengths, so that X, Y and Z of the lamp are those of the white
    for j := 0 to 2 do
    begin
      for k := 0 to 2 do begin m[j, k] := 0; for i := 0 to WAVES - 1 do m[j, k] := m[j, k] + Bell(380 + 5 * i, PEAKS[l, k], BAND) * EYE[i, j]; end;
      m[j, 3] := WHITE[j];
    end;
    for j := 0 to 2 do for i := 0 to 2 do if i <> j then begin f := m[i, j] / m[j, j]; for k := j to 3 do m[i, k] := m[i, k] - f * m[j, k]; end;
    for i := 0 to WAVES - 1 do
    begin
      f := 0; for k := 0 to 2 do f := f + m[k, 3] / m[k, k] * Bell(380 + 5 * i, PEAKS[l, k], BAND);
      for j := 0 to 2 do Seen[l, i, j] := f * EYE[i, j];
    end;
  end;
  for k := 0 to INKS - 1 do for i := 0 to WAVES - 1 do Ink[k, i] := Bell(380 + 5 * i, 436 + 36 * k, InkWidth);
end;

// Through the inks to the paper and back (Beer-Lambert).
procedure Reflect(const Amount: TInks; out R: TSpectrum);
var i, k: integer; s: double;
begin
  for i := 0 to WAVES - 1 do begin s := 0; for k := 0 to INKS - 1 do s := s + Amount[k] * Ink[k, i]; R[i] := PAPER * Exp(-s); end;
end;

// The colour under a lamp in Lab. Slope: of the three cube roots, for the way back.
function Look(const R: TSpectrum; L: integer; out Slope: TColor): TColor;
var i, j: integer; x, f: TColor; t: double;
begin
  for j := 0 to 2 do begin x[j] := 0; for i := 0 to WAVES - 1 do x[j] := x[j] + R[i] * Seen[L, i, j]; end;
  for j := 0 to 2 do
  begin
    t := x[j] / WHITE[j];
    if t > 216 / 24389 then begin f[j] := Power(t, 1 / 3); Slope[j] := f[j] / (3 * t * WHITE[j]); end
    else begin f[j] := (24389 / 27 * t + 16) / 116; Slope[j] := 24389 / 27 / 116 / WHITE[j]; end;
  end;
  Result[0] := 116 * f[1] - 16; Result[1] := 500 * (f[0] - f[1]); Result[2] := 200 * (f[1] - f[2]);
end;

// Lab of linear red, green, blue; 1, 1, 1 is a perfect white under the lamps.
function Wanted(R, G, B: double): TColor;
var j: integer; f: TColor; t: double;
begin
  for j := 0 to 2 do
  begin
    t := (TO_XYZ[j, 0] * R * SCREEN[0] + TO_XYZ[j, 1] * G * SCREEN[1] + TO_XYZ[j, 2] * B * SCREEN[2]) / WHITE[j];
    if t > 216 / 24389 then f[j] := Power(t, 1 / 3) else f[j] := (24389 / 27 * t + 16) / 116;
  end;
  Result[0] := 116 * f[1] - 16; Result[1] := 500 * (f[0] - f[1]); Result[2] := 200 * (f[1] - f[2]);
end;

// Half the squared distance in Lab, and its slope for every ink: back through eye, lamp and ink.
function Wrong(const Amount: TInks; const Want: TPair; out Slope: TInks): double;
var l, i, j, k: integer; r, back: TSpectrum; got, s, d, x: TColor;
begin
  Result := 0; Reflect(Amount, r);
  for i := 0 to WAVES - 1 do back[i] := 0;
  for l := 0 to Promises - 1 do
  begin
    got := Look(r, l, s);
    for j := 0 to 2 do begin d[j] := got[j] - Want[l, j]; Result := Result + 0.5 * Sqr(d[j]); end;
    x[0] := s[0] * 500 * d[1]; x[1] := s[1] * (116 * d[0] - 500 * d[1] + 200 * d[2]); x[2] := -s[2] * 200 * d[2];
    for i := 0 to WAVES - 1 do for j := 0 to 2 do back[i] := back[i] + x[j] * Seen[l, i, j];
  end;
  for k := 0 to INKS - 1 do begin Slope[k] := 0; for i := 0 to WAVES - 1 do Slope[k] := Slope[k] - back[i] * r[i] * Ink[k, i]; end;
end;

function Distance(const P, Q: TColor): double;         // CIE76: the plain distance in Lab
begin
  Result := Sqrt(Sqr(P[0] - Q[0]) + Sqr(P[1] - Q[1]) + Sqr(P[2] - Q[2]));
end;

// ---- the network --------------------------------------------------------------------------------------------------

procedure MakeNet();
var i: integer;
begin
  Net := TNNet.Create();                               // a 1x1 convolution over a row of dots: one Compute() mixes 64
  Net.AddLayer([TNNetInput.Create(BATCH, 1, 6), TNNetPointwiseConvReLU.Create(HIDDEN), TNNetPointwiseConvReLU.Create(HIDDEN),
    TNNetPointwiseConvReLU.Create(HIDDEN), TNNetPointwiseConvLinear.Create(INKS)]);
  Net.InitWeights(); Net.SetL2Decay(0); Net.SetBatchUpdate(true);
  Net.GetLastLayer().IncDepartingBranchesCnt();        // we hand over its gradient ourselves
  for i := 1 to 4 do Net.Layers[i].InitAdam(0.9, 0.999, 1E-8);
end;

procedure Ask(Dot: integer; const Want: TPair);
var l: integer;
begin
  for l := 0 to 1 do begin Asked[Dot, 0, 3 * l] := Want[l, 0] / 50 - 1; Asked[Dot, 0, 3 * l + 1] := Want[l, 1] / 50; Asked[Dot, 0, 3 * l + 2] := Want[l, 2] / 50; end;
end;

function Answer(Dot: integer): TInks;
var k: integer;
begin
  for k := 0 to INKS - 1 do Result[k] := LIMIT / (1 + Exp(-Net.GetLastLayer().Output[Dot, 0, k]));
end;

function RandomPair(): TPair;                          // two colours that have nothing to do with each other
var l: integer;
  function Channel(): double;
  begin Result := Power(Power(DARK, 1 / 2.2) + (Power(LIGHT, 1 / 2.2) - Power(DARK, 1 / 2.2)) * Random, 2.2); end;
begin
  for l := 0 to 1 do Result[l] := Wanted(Channel(), Channel(), Channel());
end;

procedure Train(Steps: integer);
var step, d, k, i: integer; want: array[0..BATCH - 1] of TPair; amount, slope: TInks;
begin
  for step := 0 to Steps - 1 do
  begin
    Net.SetLearningRate(RATE * Min(1, 0.02 + 20 * step / Steps) * (0.002 + 0.499 * (1 + Cos(Pi * step / Steps))), 0);
    for d := 0 to BATCH - 1 do begin want[d] := RandomPair(); Ask(d, want[d]); end;
    Net.Compute(Asked);
    for d := 0 to BATCH - 1 do
    begin
      amount := Answer(d); Wrong(amount, want[d], slope);
      for k := 0 to INKS - 1 do Error[d, 0, k] := EnsureRange(slope[k] * amount[k] * (1 - amount[k] / LIMIT) / 100, -10, 10);
    end;
    Net.ResetBackpropCallCurrCnt(); Net.ClearDeltas();
    Net.GetLastLayer().OutputError.Copy(Error); Net.GetLastLayer().Backpropagate();
    for i := 1 to 4 do begin Net.Layers[i].CalcAdamDelta(); Net.Layers[i].UpdateWeightsAdam(); end;
  end;
end;

// The mean colour error on new random pairs, under both lamps.
function Test(): double;
var n, d, l: integer; want: array[0..BATCH - 1] of TPair; r: TSpectrum; s: TColor;
begin
  RandSeed := 777; Result := 0;
  for n := 1 to TESTS div BATCH do
  begin
    for d := 0 to BATCH - 1 do begin want[d] := RandomPair(); Ask(d, want[d]); end;
    Net.Compute(Asked);
    for d := 0 to BATCH - 1 do begin Reflect(Answer(d), r); for l := 0 to 1 do Result := Result + Distance(want[d, l], Look(r, l, s)); end;
  end;
  Result := Result / (2 * TESTS);
end;

procedure CheckSlopes();
var n, k: integer; a, b, s, none: TInks; w: TPair; nudged, worst: double;
begin
  worst := 0;
  for n := 1 to 200 do
  begin
    w := RandomPair(); for k := 0 to INKS - 1 do a[k] := LIMIT * Random;
    Wrong(a, w, s);
    for k := 0 to INKS - 1 do
    begin
      b := a; b[k] := a[k] + 1E-5; nudged := Wrong(b, w, none); b[k] := a[k] - 1E-5; nudged := (nudged - Wrong(b, w, none)) / 2E-5;
      worst := Max(worst, Abs(nudged - s[k]) / (1 + Abs(s[k])));
    end;
  end;
  WriteLn(Format('Slopes by hand against nudged values: at most %.0e apart', [worst]));
end;

// Every dot of the bowl: with the fish under lamp A, only water under lamp B. Prints what each lamp shows, as the nearest paint.
procedure PaintBowl();
var y, x, l, c, best: integer; want: TPair; r: TSpectrum; got, s: TColor; line: array[0..1] of string; ch: char; least, far, sum: double;
  function Paint(C: char): TColor; var k: integer; begin k := Pos(C, NAMES) - 1; Result := Wanted(PAINTS[k, 0], PAINTS[k, 1], PAINTS[k, 2]); end;
begin
  sum := 0; WriteLn('  lamp A             lamp B');
  for y := 0 to High(BOWL) do
  begin
    line[0] := ''; line[1] := '';
    for x := 1 to Length(BOWL[y]) do
    begin
      ch := BOWL[y][x]; want[0] := Paint(ch); if ch in ['f', 'o'] then ch := 'w'; want[1] := Paint(ch);
      Ask(0, want); Net.Compute(Asked); Reflect(Answer(0), r);
      for l := 0 to 1 do
      begin
        got := Look(r, l, s); sum := sum + Distance(got, want[l]); least := 1E9; best := 1;
        for c := 1 to 5 do begin far := Distance(got, Paint(NAMES[c])); if far < least then begin least := far; best := c; end; end;
        line[l] := line[l] + NAMES[best];
      end;
    end;
    WriteLn('  ', line[0], '  ', line[1]);
  end;
  WriteLn(Format('  mean error of the dots: %.1f', [sum / (2 * Length(BOWL) * Length(BOWL[0]))]));
end;

procedure Experiment(const Title: string; Seed, Steps, Count: integer; InkWidth: double);
var started: QWord;
begin
  MakeLampsAndInks(InkWidth); Promises := Count; RandSeed := Seed; MakeNet(); started := GetTickCount64();
  Train(Steps);
  WriteLn(#10, Title);
  WriteLn(Format('  mean error on %d new random pairs: %.1f   (%d weights, %d pairs practised, %d s)', [TESTS, Test(), Net.CountWeights(), Steps * BATCH, (GetTickCount64() - started) div 1000]));
  PaintBowl(); Net.Free;
end;

var
  seed, steps, i, l: integer; sheet: TSpectrum; s, c: TColor;
begin
  seed := StrToIntDef(ParamStr(1), 1); steps := StrToIntDef(ParamStr(2), 40000);
  Asked := TNNetVolume.Create(BATCH, 1, 6); Error := TNNetVolume.Create(BATCH, 1, INKS);
  MakeLampsAndInks(40); RandSeed := seed; CheckSlopes();
  for i := 0 to WAVES - 1 do sheet[i] := PAPER;
  for l := 0 to 1 do begin c := Look(sheet, l, s); WriteLn(Format('White paper under lamp %s: Lab %.6f %.6f %.6f', [Chr(65 + l), c[0], c[1], c[2]])); end;
  Experiment('Not trained', seed, 0, 2, 40);
  Experiment('Two promises, inks 40 nm wide', seed, steps, 2, 40);
  Experiment('One promise, lamp A only: the fish stays under lamp B', seed, steps div 4, 1, 40);
  Experiment('Two promises, inks 120 nm wide, like ordinary pigments: too broad', seed, steps div 4, 2, 120);
  Asked.Free; Error.Free;
end.
