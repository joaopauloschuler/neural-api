program PaintForTwoLamps;
(*
PaintForTwoLamps: a picture shows a goldfish under one lamp and an empty bowl under the other, although both lamps give the same white.
The lamps mix their white from different narrow bands of light. A small network mixes eight inks for each dot of paint, so that the dot
has one wanted colour under the round lamp and another one under the pointed lamp. It practises with random pairs of colours, not with
the fish. The program writes PaintForTwoLamps.html, which tells the story and lets visitors paint a picture of their own.

Lamp, ink, paper and eye are computed in spectra, 380 to 780 nm in steps of 5 nm. The way forward and the slope on the way
back through eye, lamp and ink are written by hand; the library does the network in between.

Usage: PaintForTwoLamps [SEED [STEPS]]      (1 and 40000)

After a change to lampview.js or lampview.css: fpcres -of res -o lampview.res lampview.rc, then build with lazbuild -B or fpc -B.

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.
*)
{$mode objfpc}{$H+}

uses {$IFDEF UNIX}cthreads,{$ENDIF} Classes, SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

{$R lampview.res}

const
  TITLE = 'Can a painted fish vanish when you change the lamp?';
  PROBLEM = 'A goose wants to tease her cat with a painting. Under the round lamp, it should show a goldfish in its bowl. Under the pointed lamp, the ' +
    'bowl should be empty. But both lamps look equally white, and ordinary paint looks almost the same under both.';
  WAVES = 81; INKS = 8;
  {$I cie1931.inc}
  PEAKS: array[0..1, 0..2] of double = ((442, 506, 596), (474, 542, 638));   // nm; round lamp, pointed lamp
  BAND = 14;                                   // nm, width of a lamp's band at half its height
  WHITE: array[0..2] of double = (0.96422, 1.0, 0.82521);                    // the white of both lamps (D50)
  PAPER = 0.9; LIMIT = 4.5;                    // what the paper reflects; the most of one ink
  DARK = 0.012; LIGHT = 0.65;                  // the random colours, per linear channel
  BATCH = 64; HIDDEN = 128; RATE = 0.002; TESTS = 4096;
  NARROW = 40; BROAD = 120;                    // nm, the width of the special inks and of ordinary inks
  FILM: array[0..9] of double = (0, 0.005, 0.02, 0.05, 0.1, 0.2, 0.35, 0.55, 0.75, 1);       // parts of the practice after which the page shows the picture
  MOST = 0.8;                                  // so many of the fish's dots must be right before the program says that they are
  CLEAR = 5;                                   // a mean colour error of the fish that everybody would see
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
  TMix = record                                // the paint of the whole picture and how it looks
    Amounts: array[0..17 * 9 * INKS - 1] of single;
    Shown: array[0..1, 0..8] of string;        // under each lamp, each dot as the letter of the nearest paint
    Right: array[0..1] of integer;             // dots of the fish that have the wanted colour under each lamp
    FishError: array[0..1] of double;          // mean distance in Lab of these dots from the wanted colour
    Error, PairError: double;                  // the same for the whole picture and for new random pairs, both lamps together
  end;

var
  Lamp: array[0..1] of TSpectrum;                      // the light of each lamp
  Seen: array[0..1, 0..WAVES - 1, 0..2] of double;     // what light of a wavelength adds to X, Y, Z under each lamp
  Ink: array[0..INKS - 1] of TSpectrum;
  Promises: integer = 2;                               // 1: only the colour under the round lamp counts
  Net: TNNet; Asked, Error: TNNetVolume; FilmData: string;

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
      Lamp[l, i] := f; for j := 0 to 2 do Seen[l, i, j] := f * EYE[i, j];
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

function Paint(Name: char): TColor;
var k: integer;
begin
  k := Pos(Name, NAMES) - 1; Result := Wanted(PAINTS[k, 0], PAINTS[k, 1], PAINTS[k, 2]);
end;

function FishDots(): integer;
var y, x: integer;
begin
  Result := 0; for y := 0 to High(BOWL) do for x := 1 to Length(BOWL[y]) do if BOWL[y][x] in ['f', 'o'] then Inc(Result);
end;

// Mixes every dot: with the fish under the round lamp, and under the pointed lamp only if FishUnderBoth.
function MixBowl(FishUnderBoth: boolean = false): TMix;
var y, x, l, c, k: integer; want: TPair; amount: TInks; r: TSpectrum; got, s: TColor; wish: array[0..1] of char; best: char; least, far: double;
begin
  Result := Default(TMix);
  for y := 0 to High(BOWL) do for x := 1 to Length(BOWL[y]) do
  begin
    wish[0] := BOWL[y][x]; wish[1] := wish[0]; if (wish[0] in ['f', 'o']) and not FishUnderBoth then wish[1] := 'w';
    for l := 0 to 1 do want[l] := Paint(wish[l]);
    Ask(0, want); Net.Compute(Asked); amount := Answer(0); Reflect(amount, r);
    for k := 0 to INKS - 1 do Result.Amounts[(y * Length(BOWL[y]) + x - 1) * INKS + k] := amount[k];
    for l := 0 to 1 do
    begin
      got := Look(r, l, s); Result.Error := Result.Error + Distance(got, want[l]) / (2 * Length(BOWL) * Length(BOWL[y])); least := 1E9; best := 'f';
      for c := 1 to Length(NAMES) do begin far := Distance(got, Paint(NAMES[c])); if far < least then begin least := far; best := NAMES[c]; end; end;
      Result.Shown[l, y] := Result.Shown[l, y] + best;
      if BOWL[y][x] in ['f', 'o'] then begin Result.FishError[l] := Result.FishError[l] + Distance(got, want[l]) / FishDots(); if best = wish[l] then Inc(Result.Right[l]); end;
    end;
  end;
end;

procedure KeepFrame(Pairs: integer; IsPrinted: boolean);
var mix: TMix;
begin
  mix := MixBowl();
  AddItem(FilmData, Format('{"pairs":%d,"error":%s,"amounts":%s}', [Pairs, JsonNumber(mix.Error, 2), JsonSingles(mix.Amounts)]));
  if IsPrinted then begin WriteLn(Format('    after %9.0n pairs%8.1f', [1.0 * Pairs, mix.Error])); Flush(Output); end;
end;

// IsFilm: keeps the picture at some moments for the page. It takes no random number, so the training is the same with and without it.
procedure Train(Steps: integer; IsFilm: boolean = false);
var step, d, k, i, frame: integer; want: array[0..BATCH - 1] of TPair; amount, slope: TInks;
begin
  frame := 0;
  for step := 0 to Steps - 1 do
  begin
    if IsFilm and (step >= FILM[frame] * Steps) then
    begin
      KeepFrame(step * BATCH, frame in [0, 3, 5]);
      while step >= FILM[frame] * Steps do Inc(frame);
    end;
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
  if IsFilm then KeepFrame(Steps * BATCH, true);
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
  if worst > 1E-4 then WriteLn(Format('Warning: the slopes written by hand are up to %.0e away from nudged values.', [worst]));
end;

// ---- the test and the page -----------------------------------------------------------------------------------------

// Leaves the trained network in Net. Count: how many lamps matter in the practice.
procedure Practise(Seed, Steps, Count: integer; InkWidth: double; IsFilm: boolean = false);
begin
  Net.Free; MakeLampsAndInks(InkWidth); Promises := Count; RandSeed := Seed; MakeNet(); Train(Steps, IsFilm);
end;

function TestedBowl(): TMix;
begin
  Result := MixBowl(); Result.PairError := Test();
end;

// The same network for one dot at a time, in layers that the page can run.
function PageNet(): string;
var one: TNNet;
begin
  one := TNNet.Create();
  one.AddLayer([TNNetInput.Create(6), TNNetFullConnectReLU.Create(HIDDEN), TNNetFullConnectReLU.Create(HIDDEN), TNNetFullConnectReLU.Create(HIDDEN), TNNetFullConnectLinear.Create(INKS)]);
  one.CopyWeights(Net); Result := JsonNet(one); one.Free;
end;

function IsRight(const Mix: TMix; L: integer): boolean;
begin
  Result := (Mix.Right[L] >= MOST * FishDots()) and (Mix.FishError[L] < CLEAR);
end;

// What the numbers of this run allow to say.
function FollowsText(const Special, OneLamp, Ordinary, OrdinaryFish: TMix): string;
begin
  if not (IsRight(Special, 0) and IsRight(Special, 1)) then Exit('In this run the network did not learn to hide the fish. It needs more practice.');
  Result := 'One dot of paint can have two colours, because two lamps that look equally white need not send the same light.';
  if IsRight(OrdinaryFish, 0) and IsRight(OrdinaryFish, 1) and not IsRight(Ordinary, 1) then Result := Result + ' It takes inks that swallow narrow bands of light: with ordinary inks the trick failed.';
  if not IsRight(OneLamp, 1) then Result := Result + ' And the network must practise with both lamps: when it practised with the round lamp only, the pointed lamp did not hide the fish.';
end;

function JsonSpectra(const Spectra: array of TSpectrum): string;
var values: array of single; k, i: integer;
begin
  SetLength(values, Length(Spectra) * WAVES);
  for k := 0 to High(Spectra) do for i := 0 to WAVES - 1 do values[k * WAVES + i] := Spectra[k, i];
  Result := JsonSingles(values);
end;

function JsonNumbers(const Values: array of double): string;
var i: integer;
begin
  Result := ''; for i := 0 to High(Values) do AddItem(Result, JsonNumber(Values[i], 7)); Result := '[' + Result + ']';
end;

function JsonMix(const Name: string; const Mix: TMix): string;
begin
  Result := Format('{"name":%s,"right":[%d,%d],"isHidden":%s,"error":%s,"amounts":%s}', [JsonText(Name), Mix.Right[0], Mix.Right[1], LowerCase(BoolToStr(IsRight(Mix, 1), True)), JsonNumber(Mix.Error, 2), JsonSingles(Mix.Amounts)]);
end;

procedure PrintMix(const Name: string; const Mix: TMix);
begin
  WriteLn(Format('    %-44s%10d%14d%14.1f', [Name, Mix.Right[0], Mix.Right[1], Mix.Error]));
end;

const
  NAMED: array[0..3] of string = ('ordinary inks, fish wanted under both', 'ordinary inks, fish wanted under one lamp', 'special inks, practice with one lamp only', 'special inks, practice with both lamps');
var
  seed, steps, i, l, j: integer; sheet: TSpectrum; s, c: TColor; mixes: array[0..3] of TMix; beginner: TMix; seenData, mixData, bowlData, paintData, pageNetwork, special, ordinary, follows: string;
begin
  seed := StrToIntDef(ParamStr(1), 1); steps := StrToIntDef(ParamStr(2), 40000);
  WriteLn(TITLE); WriteLn;
  WriteLn('The problem'); Say('  ', PROBLEM + ' How can one dot of paint be orange here and look like water there?'); WriteLn;
  WriteLn('The practice (about two minutes)');
  Say('  ', 'A small neural network mixes the paint of each dot from eight special inks. It is told two colours, one for each lamp. The program computes how ' +
    'the dot would look, and the network learns from its errors. It practises with random pairs of colours, never with the fish. For a ' +
    'shorter try, write 1 4000 after the program name.');
  WriteLn; Say('  ', 'Colour error of the picture with the fish (0: perfect, about 2: just visible):'); WriteLn; Flush(Output);

  Asked := TNNetVolume.Create(BATCH, 1, 6); Error := TNNetVolume.Create(BATCH, 1, INKS);
  MakeLampsAndInks(NARROW); RandSeed := seed; CheckSlopes();
  for i := 0 to WAVES - 1 do sheet[i] := PAPER;
  for l := 0 to 1 do begin c := Look(sheet, l, s); if Abs(c[1]) + Abs(c[2]) > 1E-6 then WriteLn('Warning: white paper is not white under lamp ', l + 1, '.'); end;
  special := JsonSpectra(Ink); seenData := '';
  for l := 0 to 1 do for i := 0 to WAVES - 1 do for j := 0 to 2 do AddItem(seenData, JsonNumber(Seen[l, i, j], 9));
  Practise(seed, 0, 2, NARROW); beginner := TestedBowl();
  Practise(seed, steps, 2, NARROW, true); mixes[3] := TestedBowl(); pageNetwork := PageNet();
  WriteLn; Say('  ', 'Two more networks practise, a quarter as long: one with the round lamp only, one with ordinary inks.'); WriteLn; Flush(Output);
  Practise(seed, steps div 4, 1, NARROW); mixes[2] := MixBowl();
  Practise(seed, steps div 4, 2, BROAD); mixes[1] := MixBowl(); mixes[0] := MixBowl(true); ordinary := JsonSpectra(Ink);

  WriteLn('The test');
  Say('  ', 'The finished picture. Each letter is what a dot looks like: f fish, o its eye, w water, g glass, a point is the wall.'); WriteLn;
  WriteLn('    under the round lamp    under the pointed lamp');
  for i := 0 to High(BOWL) do WriteLn('    ', mixes[3].Shown[0, i], '        ', mixes[3].Shown[1, i]);
  WriteLn; Say('  ', Format('How many of the %d dots of the fish have the wanted colour, and the colour error of the whole picture:', [FishDots()])); WriteLn;
  WriteLn('                                                round lamp  pointed lamp  colour error');
  for i := 0 to High(mixes) do PrintMix(NAMED[i], mixes[i]);
  WriteLn; Say('  ', Format('With %.0n new random pairs of colours, the colour error is %.1f before the practice and %.1f after it.', [1.0 * TESTS, beginner.PairError, mixes[3].PairError])); WriteLn;

  WriteLn('Why it can work');
  Say('  ', 'Each lamp mixes its white from three narrow bands of light: the round one from violet, sea green and orange, the pointed one from blue, yellow-green and red. ' +
    'A special ink swallows a narrow band, so it can take a colour from one lamp and spare its neighbour from the other lamp. An ordinary ink takes both.'); WriteLn;
  follows := FollowsText(mixes[3], mixes[2], mixes[1], mixes[0]);
  WriteLn('What follows'); Say('  ', follows); WriteLn;

  mixData := ''; for i := 0 to High(mixes) do AddItem(mixData, JsonMix(NAMED[i], mixes[i]));
  bowlData := ''; for i := 0 to High(BOWL) do AddItem(bowlData, JsonText(BOWL[i]));
  paintData := ''; for i := 0 to High(PAINTS) do AddItem(paintData, JsonNumbers(PAINTS[i]));
  SavePage('PaintForTwoLamps.html', PageText(TITLE, 'lampView', '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) + ',"follows":' + JsonText(follows) +
    ',"paper":' + JsonNumber(PAPER, 2) + ',"limit":' + JsonNumber(LIMIT, 2) + ',"white":' + JsonNumbers(WHITE) + ',"screen":' + JsonNumbers(SCREEN) +
    ',"light":' + JsonSpectra(Lamp) + ',"seen":[' + seenData + '],"special":' + special + ',"ordinary":' + ordinary +
    ',"bowl":[' + bowlData + '],"names":' + JsonText(NAMES) + ',"paints":[' + paintData + ']' +
    Format(',"fishDots":%d,"tests":%d,"pairError":%s', [FishDots(), TESTS, JsonNumber(mixes[3].PairError, 2)]) +
    ',"mixes":[' + mixData + '],"film":[' + FilmData + '],"net":' + pageNetwork + '}', 'exampleNet'));
  Asked.Free; Error.Free; Net.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
