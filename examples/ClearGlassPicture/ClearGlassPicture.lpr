program ClearGlassPicture;
(*
ClearGlassPicture: light that falls through a flat glass makes a plain bright patch. It should make a cat, but nobody may paint on
the glass; only the height of its surface may change. A small network finds the ripples that send the light to the right places.

The network gets a place on the pane (as sines and cosines of fixed random waves) and answers with the height of the glass
there. Nothing is painted on the glass: its ripples only move the light, like the water of a pool on its floor. One step:

  1. the network gives the heights at the corners of a grid, shifted a little at random each time;
  2. neighbouring heights give the slopes, and parallel light from above bends at both faces by Snell's law;
  3. every ray leaves its light on the four pixels of the table round the place where it lands;
  4. the light is compared with the wanted picture at five sizes, coarse to fine;
  5. the slope of that error goes back by hand through the pixels, the landing places, Snell's law and the slopes of the
     glass to the heights, and BackpropagateFromOutputError hands it to the network.

The test then holds the finished glass lower and higher than it was made for, and cuts it into tiles that change places.

Usage: ClearGlassPicture [SEED [STEPS]]      (1 and 600; the output calls the steps rounds)
Prints the light as text and writes ClearGlassPicture.pgm: wanted, before the practice, after it, tiles shuffled.
It also writes ClearGlassPicture.html, a page that tells this step by step. glassview.js draws it.

Lengths are in pane widths: with a pane of 100 mm the table is 250 mm below.

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R glassview.res}

uses
  {$IFDEF UNIX}cthreads,{$ENDIF}
  Classes, SysUtils, Math, neuralnetwork, neuralvolume, examplepage;

const
  INDEX = 1.49;                         // refractive index of acrylic glass
  TABLE = 2.5; THICK = 0.05;            // from the pane down to the table; the pane itself
  LOWEST = 0.2; HIGHEST = 4.5;          // the test and the page also hold the finished pane so far above the table
  RAYS = 128; CORNERS = RAYS + 1;       // rays along each side of a grid, and its corners
  PIXELS = 64; MARGIN = 8;              // the picture on the table, and dark pixels round it that catch stray light
  SCREEN = PIXELS + 2 * MARGIN;
  LEVELS = 5;                           // the comparison: 80, 40, 20, 10 and 5 pixels across
  WAVES = 80; WAVESIZE = 3.5;           // random waves; their typical number of cycles across the pane, each way
  HIDDEN = 48;
  UNITHEIGHT = 0.0005;                  // an output of 1 is this height
  GAIN = 1E5;                           // the slopes are tiny; this keeps them far above the epsilon of Adam
  RATE = 0.004;
  CURVED = 0.01;                        // the price of curved glass
  TILES = 4;                            // the test looks at the pane in 4 x 4 tiles, each with a full grid of rays
  DIM = 0.15;                           // the dark parts of the wanted picture, where the cat is 1
  KEPT: array[0..5] of double = (0, 0.05, 0.1, 0.2, 0.3, 0.5);    // the page also gets the glass at these parts of the training

  TITLE = 'Can clear glass draw a cat?';
  PROBLEM = 'Light that falls through a flat glass makes a plain bright patch on the table. You want a cat there, but you may not paint on the ' +
    'glass. You can only make its surface a little higher here and a little lower there.';

type
  TNumbers = array of double;
  TRay = record x, y, xx, yy, xy: double; end;   // where it lands, in pixels; how that moves with the slopes of the glass

var
  Wanted: array[0..LEVELS - 1] of TNumbers;
  Side: array[0..LEVELS - 1] of integer;
  WaveX, WaveY: array[0..WAVES - 1] of double;
  Ray: array[0..RAYS * RAYS - 1] of TRay;
  Light, Heights, Slope: TNumbers;      // on the table; at the corners; of the error, for every height
  NN: TNNet; Places, Error: TNNetVolume;
  Stages: string;                       // the glasses for the page, as JSON

// The wanted picture, x and y from 0 to 1: a cat's face, bright on dim.
function Cat(x, y: double): double;
var u: double; Lit: boolean;
begin
  u := Abs(x - 0.5);
  Lit := Sqr(u / 0.33) + Sqr((y - 0.57) / 0.29) < 1;                                              // the head
  Lit := Lit or ((y > 0.1) and (y < 0.5) and (u > 0.27 - 0.42 * (y - 0.1)) and (u < 0.29 + 0.1 * (y - 0.1)));     // ears
  if Sqr((u - 0.14) / 0.065) + Sqr((y - 0.52) / 0.075) < 1 then Lit := u - 0.14 > 0.03;            // eyes
  if (y > 0.64) and (y < 0.70) and (u < 0.70 - y) then Lit := False;                              // nose
  if (Abs(Hypot(u - 0.065, y - 0.72) - 0.06) < 0.013) and (y > 0.72) then Lit := False;           // mouth
  Result := IfThen(Lit, 1, DIM);
end;

// Halves a picture: every new pixel is a 1 3 3 1 average each way. Backwards it carries the slopes of the small picture
// to the large one.
procedure Shrink(var Large, Small: TNumbers; N: integer; Backwards: boolean = False);
const K: array[0..3] of double = (0.125, 0.375, 0.375, 0.125);
var x, y, i, j, px, py, s: integer;
begin
  for y := 0 to N div 2 - 1 do for x := 0 to N div 2 - 1 do
  begin
    s := y * (N div 2) + x;
    if not Backwards then Small[s] := 0;
    for j := 0 to 3 do for i := 0 to 3 do
    begin
      px := 2 * x - 1 + i; py := 2 * y - 1 + j;
      if (px < 0) or (px >= N) or (py < 0) or (py >= N) then continue;
      if Backwards then Large[py * N + px] := Large[py * N + px] + K[i] * K[j] * Small[s]
      else Small[s] := Small[s] + K[i] * K[j] * Large[py * N + px];
    end;
  end;
end;

procedure PrepareWanted();
var x, y, l: integer; Sum: double;
begin
  for l := 0 to LEVELS - 1 do begin Side[l] := SCREEN shr l; SetLength(Wanted[l], Side[l] * Side[l]); end;
  Sum := 0;
  for y := 0 to PIXELS - 1 do for x := 0 to PIXELS - 1 do Sum := Sum + Cat((x + 0.5) / PIXELS, (y + 0.5) / PIXELS);
  for y := 0 to PIXELS - 1 do for x := 0 to PIXELS - 1 do         // as much light as falls on the pane: 1 per pixel
    Wanted[0][(y + MARGIN) * SCREEN + x + MARGIN] := Cat((x + 0.5) / PIXELS, (y + 0.5) / PIXELS) * PIXELS * PIXELS / Sum;
  for l := 1 to LEVELS - 1 do Shrink(Wanted[l - 1], Wanted[l], Side[l - 1]);
end;

// Asks the network for the heights at the corners of a grid. Waves with more than Finest cycles are still silent.
procedure AskHeights(Left, Top, Step, Finest: double);
var w, i, j, p: integer; Open, s, c: double;
begin
  p := 0;
  for j := 0 to RAYS do for i := 0 to RAYS do
    for w := 0 to WAVES - 1 do
    begin
      Open := EnsureRange(Finest - Hypot(WaveX[w], WaveY[w]), 0, 1);
      SinCos(2 * Pi * (WaveX[w] * (Left + i * Step) + WaveY[w] * (Top + j * Step)), s, c);
      Places.FData[p] := Open * s; Places.FData[p + 1] := Open * c; Inc(p, 2);
    end;
  NN.Compute(Places);
  for p := 0 to High(Heights) do Heights[p] := NN.GetLastLayer.Output.FData[p] * UNITHEIGHT;
end;

// The four pixels round a landing place: calls for the share W of each and how it moves with x and y.
function Pixel(const R: TRay; Corner: integer; out W, Wx, Wy: double): integer;
var x, y, dx, dy: integer; fx, fy: double;
begin
  dx := Corner and 1; dy := Corner shr 1;
  x := Floor(R.x); y := Floor(R.y); fx := R.x - x; fy := R.y - y;
  if dx = 0 then fx := 1 - fx;
  if dy = 0 then fy := 1 - fy;
  W := fx * fy; Wx := (2 * dx - 1) * fy; Wy := (2 * dy - 1) * fx;
  Result := (y + dy) * SCREEN + x + dx;
  if (x + dx < 0) or (x + dx >= SCREEN) or (y + dy < 0) or (y + dy >= SCREEN) then Result := -1;
end;

// Sends one ray through the middle of every cell of the grid of heights and adds its light to the table.
procedure Trace(Left, Top, Step: double; WayDown: double = TABLE);
var i, j, k, n: integer; gx, gy, u, q, b, db, f, df, w, wx, wy: double;

  // Adds the shift over a height Down of a ray whose sine against the vertical is s * m, and its slope for u = s * s.
  procedure Fall(m, dm, Down: double);
  var c: double;
  begin
    c := 1 / Sqrt(1 - u * m * m);
    f := f + Down * m * c;
    df := df + Down * c * c * c * (dm + m * m * m / 2);
  end;

begin
  for j := 0 to RAYS - 1 do for i := 0 to RAYS - 1 do
  begin
    k := j * CORNERS + i;
    gx := (Heights[k + 1] - Heights[k] + Heights[k + CORNERS + 1] - Heights[k + CORNERS]) / (2 * Step);
    gy := (Heights[k + CORNERS] - Heights[k] + Heights[k + CORNERS + 1] - Heights[k + 1]) / (2 * Step);
    // Snell at the shaped top, where the glass has the slope s, and at the flat underside: the ray leaves with the sine
    // s * b(u), u = s * s, and had s * b / INDEX inside the glass. Together that shifts it by s * f(u).
    // The relief is small against the way to the table, so THICK and TABLE count as the same for every ray.
    u := gx * gx + gy * gy;
    q := Sqrt(INDEX * INDEX + (INDEX * INDEX - 1) * u);
    b := (q - 1) / (1 + u); db := ((INDEX * INDEX - 1) / (2 * q) - b) / (1 + u);
    f := 0; df := 0;
    Fall(b, db, WayDown); Fall(b / INDEX, db / INDEX, THICK);
    with Ray[j * RAYS + i] do
    begin
      x := (Left + (i + 0.5) * Step + f * gx) * PIXELS + MARGIN - 0.5;
      y := (Top + (j + 0.5) * Step + f * gy) * PIXELS + MARGIN - 0.5;
      xx := (f + 2 * gx * gx * df) * PIXELS; yy := (f + 2 * gy * gy * df) * PIXELS; xy := 2 * gx * gy * df * PIXELS;
    end;
    for n := 0 to 3 do
    begin
      k := Pixel(Ray[j * RAYS + i], n, w, wx, wy);
      if k >= 0 then Light[k] := Light[k] + w * Sqr(Step * PIXELS);
    end;
  end;
end;

// The error of the light under the pane, and its slope for every height. Late goes from 0 to 1 in the training: at first
// the coarse sizes lead, because light that is far from its place costs more there; later the fine ones catch up.
function LightError(Left, Top, Step, Late: double): double;
var
  Gap: array[0..LEVELS - 1] of TNumbers; i, j, k, l, n: integer; c, w, wx, wy, ex, ey, sx, sy, Bend: double;
begin
  FillChar(Light[0], Length(Light) * SizeOf(double), 0); FillChar(Slope[0], Length(Slope) * SizeOf(double), 0);
  Trace(Left, Top, Step);
  Result := 0;
  for l := 0 to LEVELS - 1 do SetLength(Gap[l], Length(Wanted[l]));
  for k := 0 to High(Light) do Gap[0][k] := Light[k] - Wanted[0][k];
  for l := 1 to LEVELS - 1 do Shrink(Gap[l - 1], Gap[l], Side[l - 1]);
  for l := 0 to LEVELS - 1 do
  begin
    c := Power(4 - 2.5 * Late, l - LEVELS) / Length(Gap[l]);
    for k := 0 to High(Gap[l]) do begin Result := Result + c * Sqr(Gap[l][k]); Gap[l][k] := 2 * c * Gap[l][k]; end;
  end;
  for l := LEVELS - 1 downto 1 do Shrink(Gap[l - 1], Gap[l], Side[l - 1], True);       // Gap is now the slope for the light

  for j := 0 to RAYS - 1 do for i := 0 to RAYS - 1 do with Ray[j * RAYS + i] do
  begin
    ex := 0; ey := 0;                                              // the slope for the landing place
    for n := 0 to 3 do
    begin
      k := Pixel(Ray[j * RAYS + i], n, w, wx, wy);
      if k < 0 then continue;
      c := Gap[0][k] * Sqr(Step * PIXELS); ex := ex + c * wx; ey := ey + c * wy;
    end;
    sx := (ex * xx + ey * xy) / (2 * Step); sy := (ex * xy + ey * yy) / (2 * Step);
    k := j * CORNERS + i;
    Slope[k] := Slope[k] - sx - sy; Slope[k + 1] := Slope[k + 1] + sx - sy;
    Slope[k + CORNERS] := Slope[k + CORNERS] - sx + sy; Slope[k + CORNERS + 1] := Slope[k + CORNERS + 1] + sx + sy;
  end;

  c := TABLE * (INDEX - 1) / Sqr(Step);                            // a price on curved glass; 1 bends the light to a point
  for j := 1 to RAYS - 1 do for i := 1 to RAYS - 1 do
  begin
    k := j * CORNERS + i;
    Bend := (Heights[k - 1] + Heights[k + 1] + Heights[k - CORNERS] + Heights[k + CORNERS] - 4 * Heights[k]) * c;
    Result := Result + CURVED / (RAYS * RAYS) * Bend * Bend;
    Bend := 2 * CURVED / (RAYS * RAYS) * Bend * c;
    Slope[k - 1] := Slope[k - 1] + Bend; Slope[k + 1] := Slope[k + 1] + Bend; Slope[k] := Slope[k] - 4 * Bend;
    Slope[k - CORNERS] := Slope[k - CORNERS] + Bend; Slope[k + CORNERS] := Slope[k + CORNERS] + Bend;
  end;
end;

// Compares the slopes made by hand with what happens to the error when a height is nudged, and warns if they differ.
procedure CheckSlopes();
const NUDGE = 1E-9;                      // so small that hardly a ray crosses the edge of a pixel
var ByHand: TNumbers; i, k, t: integer; Up, Down, Worst, Largest: double;
begin
  for k := 0 to High(Heights) do
  begin
    i := k mod CORNERS;
    Heights[k] := 0.004 * Sin((9 * i + 4 * (k div CORNERS)) / RAYS) + 0.0003 * Sin(35 * i / RAYS) * Cos(28 * (k div CORNERS) / RAYS);
  end;
  LightError(0, 0, 1 / RAYS, 0.5); ByHand := Copy(Slope);
  Worst := 0; Largest := 0;
  for t := 1 to 50 do
  begin
    k := Random(Length(Heights));
    Heights[k] := Heights[k] + NUDGE; Up := LightError(0, 0, 1 / RAYS, 0.5);
    Heights[k] := Heights[k] - 2 * NUDGE; Down := LightError(0, 0, 1 / RAYS, 0.5);
    Heights[k] := Heights[k] + NUDGE;
    Worst := Max(Worst, Abs((Up - Down) / (2 * NUDGE) - ByHand[k])); Largest := Max(Largest, Abs(ByHand[k]));
  end;
  if Worst > 0.001 * Largest then WriteLn('Warning: the slopes worked out by hand are wrong by up to ', Worst:0:10, '.');
end;

procedure BuildNet();
var i: integer;
begin
  NN := TNNet.Create();
  NN.AddLayer([TNNetInput.Create(CORNERS, CORNERS, 2 * WAVES), TNNetPointwiseConv.Create(HIDDEN),
    TNNetPointwiseConv.Create(HIDDEN), TNNetPointwiseConvLinear.Create(1)]);
  NN.Layers[3].MulWeights(0.05); NN.Layers[3].FlushWeightCache();  // an almost flat pane to begin with
  NN.SetL2Decay(0); NN.SetBatchUpdate(True);
  for i := 1 to 3 do NN.Layers[i].InitAdam(0.9, 0.999, 1E-8);
  for i := 0 to WAVES - 1 do begin WaveX[i] := RandG(0, WAVESIZE); WaveY[i] := RandG(0, WAVESIZE); end;
end;

// Keeps the glass as it is now for the page: its heights at a grid of places, with one row outside each edge of the pane.
procedure KeepGlass(StepsDone: integer);
var k: integer; Grid: array of single;
begin
  AskHeights(-1 / (RAYS - 2), -1 / (RAYS - 2), 1 / (RAYS - 2), 1E9);
  SetLength(Grid, Length(Heights));
  for k := 0 to High(Grid) do Grid[k] := Heights[k];
  AddItem(Stages, Format('{"steps":%d,"heights":%s}', [StepsDone, JsonSingles(Grid)]));
end;

// Light through the pane with 16 times as many rays, at other places than in the training. Shuffled puts every tile of the
// pane at the place of another one. Returns the picture and its correlation with the wanted one.
function Test(Shuffled: boolean; out Picture: TNumbers; WayDown: double = TABLE): double;
var tx, ty, x, y, n: integer; a, b, sa, sb, saa, sbb, sab: double;
begin
  FillChar(Light[0], Length(Light) * SizeOf(double), 0);
  for ty := 0 to TILES - 1 do for tx := 0 to TILES - 1 do
  begin
    AskHeights(tx / TILES, ty / TILES, 1 / (RAYS * TILES), 1E9);
    if Shuffled then Trace(((tx + 2) mod TILES) / TILES, ((ty + tx + 1) mod TILES) / TILES, 1 / (RAYS * TILES), WayDown)
    else Trace(tx / TILES, ty / TILES, 1 / (RAYS * TILES), WayDown);
  end;
  Picture := Copy(Light);
  n := PIXELS * PIXELS; sa := 0; sb := 0; saa := 0; sbb := 0; sab := 0;
  for y := MARGIN to MARGIN + PIXELS - 1 do for x := MARGIN to MARGIN + PIXELS - 1 do
  begin
    a := Light[y * SCREEN + x]; b := Wanted[0][y * SCREEN + x];
    sa := sa + a; sb := sb + b; saa := saa + a * a; sbb := sbb + b * b; sab := sab + a * b;
  end;
  Result := (sab - sa * sb / n) / Sqrt((saa - sa * sa / n) * (sbb - sb * sb / n));
end;

procedure Train(Steps: integer);
var t, i, k: integer; Done, Left, Top, Finest: double; Unused: TNumbers;
begin
  for t := 0 to Steps - 1 do
  begin
    for i := 0 to High(KEPT) do if t = Round(KEPT[i] * Steps) then
    begin
      KeepGlass(t);
      if (t > 0) and (i in [2, 4, 5]) then begin WriteLn(Format('    after round %4d%8.2f', [t, Test(False, Unused)])); Flush(Output); end;
      break;
    end;
    Done := t / Steps;
    Finest := 2 * Power(10, Min(1, Done / 0.7));                   // fine waves come in late
    Left := (Random - 0.5) / RAYS; Top := (Random - 0.5) / RAYS;
    AskHeights(Left, Top, 1 / RAYS, Finest);
    LightError(Left, Top, 1 / RAYS, EnsureRange((Done - 0.45) / 0.4, 0, 1));
    for k := 0 to High(Slope) do Error.FData[k] := Slope[k] * UNITHEIGHT * GAIN;
    NN.SetLearningRate(RATE * Min(1, 0.02 + 8 * Done) * (0.02 + 0.49 * (1 + Cos(Pi * Done))), 0);
    NN.ClearDeltas();
    NN.BackpropagateFromOutputError(Error);
    for i := 1 to 3 do begin NN.Layers[i].CalcAdamDelta(); NN.Layers[i].UpdateWeightsAdam(); end;
  end;
end;

procedure WritePage(Before, After, Shuffled: double);
var x, y: integer; Lit: string;
begin
  Lit := '';
  for y := 0 to PIXELS - 1 do for x := 0 to PIXELS - 1 do
    if Cat((x + 0.5) / PIXELS, (y + 0.5) / PIXELS) > DIM then Lit := Lit + '1' else Lit := Lit + '0';
  SavePage('ClearGlassPicture.html', PageText(TITLE, 'glassView',
    '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) + ',"lowest":' + JsonNumber(LOWEST, 2) + ',"highest":' + JsonNumber(HIGHEST, 2) + ',"index":' + JsonNumber(INDEX, 2) + ',"table":' + JsonNumber(TABLE, 2) + ',"thick":' + JsonNumber(THICK, 2) +
    ',"unitHeight":' + JsonNumber(UNITHEIGHT, 6) + ',"gain":' + JsonNumber(GAIN, 0) + ',"rate":' + JsonNumber(RATE, 4) +
    ',"curved":' + JsonNumber(CURVED, 3) + ',"waveSize":' + JsonNumber(WAVESIZE, 2) + ',"dim":' + JsonNumber(DIM, 2) +
    Format(',"rays":%d,"testRays":%d,"weights":%d,"pixels":%d,"tiles":%d', [RAYS * RAYS, Sqr(RAYS * TILES), NN.CountWeights(), PIXELS, TILES]) +
    ',"before":' + JsonNumber(Before, 3) + ',"after":' + JsonNumber(After, 3) + ',"shuffled":' + JsonNumber(Shuffled, 3) +
    ',"lit":"' + Lit + '","stages":[' + Stages + ']}'));
end;

// Two pictures as text, side by side, one letter for 2 x 4 pixels, without the empty rows above and below the cat.
procedure Show(const Left, Right: TNumbers);
const INKS = ' .:-=+*#%@';
var y: integer;

  procedure ShowRow(const Picture: TNumbers);
  var x, i, j: integer; Sum: double;
  begin
    for x := 0 to PIXELS div 2 - 1 do
    begin
      Sum := 0;
      for j := 0 to 3 do for i := 0 to 1 do Sum := Sum + Picture[(4 * y + j + MARGIN) * SCREEN + 2 * x + i + MARGIN];
      Write(INKS[1 + EnsureRange(Round(Sum * 0.55), 0, 9)]);
    end;
  end;

begin
  for y := 1 to PIXELS div 4 - 2 do
  begin
    Write('    '); ShowRow(Left); Write('      '); ShowRow(Right); WriteLn;
  end;
end;

procedure SavePictures(const FileName: string; const P: array of TNumbers);
const ZOOM = 4;
var F: TFileStream; Head: string; x, y, n: integer; b: byte;
begin
  F := TFileStream.Create(FileName, fmCreate);
  Head := Format('P5'#10'%d %d'#10'255'#10, [Length(P) * PIXELS * ZOOM, PIXELS * ZOOM]);
  F.WriteBuffer(Head[1], Length(Head));
  for y := 0 to PIXELS * ZOOM - 1 do for n := 0 to High(P) do for x := 0 to PIXELS * ZOOM - 1 do
  begin
    b := EnsureRange(Round(110 * P[n][(y div ZOOM + MARGIN) * SCREEN + x div ZOOM + MARGIN]), 0, 255);
    F.WriteBuffer(b, 1);
  end;
  F.Free;
end;

procedure PrintLikeness(const Name: string; Likeness: double);
begin WriteLn(Format('    %-46s%6.2f', [Name, Likeness])); end;

// What the numbers of this run allow to say.
function FollowsText(Last, Low, High, Mixed, Relief: double): string;
begin
  if Last < 0.5 then Exit('In this run the glass did not learn to draw the cat. It needs more rounds of practice.');
  Result := Format('Clear glass can draw: ripples of %.1f mm, on a glass 100 mm wide, send the light to where the cat is bright.', [Relief]);
  if Max(Low, High) < 0.8 * Last then Result := Result + ' Much lower or much higher than planned, the same glass draws badly.';
  if Mixed < 0.5 * Last then Result := Result + ' And it needs its ripples in their places.';
end;

var
  Seed, Steps, k: integer; Before, After, Shuffled, Unused: TNumbers; First, Last, Mixed, Low, High, Bottom, Top: double;
begin
  Seed := StrToIntDef(ParamStr(1), 1); Steps := Max(1, StrToIntDef(ParamStr(2), 600));
  WriteLn(TITLE); WriteLn;
  WriteLn('The problem'); Say('  ', PROBLEM + ' Every ripple sends light somewhere else.'); WriteLn;
  WriteLn('The practice (two to five minutes)');
  Say('  ', Format('A small neural network decides how high the glass is at each place. In each of %d rounds the program sends %.0n rays through this simulated ' +
    'glass, looks where they land, and changes every ripple a little to bring the light closer to the wanted cat. Likeness to the wanted cat ' +
    '(1: just as wanted, 0: nothing in common):', [Steps, 1.0 * RAYS * RAYS]));
  WriteLn; Flush(Output);
  SetLength(Light, SCREEN * SCREEN); SetLength(Heights, CORNERS * CORNERS); SetLength(Slope, CORNERS * CORNERS);
  RandSeed := Seed;
  PrepareWanted();
  CheckSlopes();
  BuildNet();
  Places := TNNetVolume.Create(CORNERS, CORNERS, 2 * WAVES); Error := TNNetVolume.Create(CORNERS, CORNERS, 1);
  First := Test(False, Before);
  Train(Steps);
  Last := Test(False, After); Mixed := Test(True, Shuffled);
  Low := Test(False, Unused, LOWEST); High := Test(False, Unused, HIGHEST);
  WriteLn(Format('    after round %4d%8.2f', [Steps, Last])); WriteLn;

  WriteLn('The test');
  Say('  ', 'Left: light of the finished glass. Right: the same glass, cut into 16 shuffled tiles.');
  WriteLn; Show(After, Shuffled); WriteLn;
  WriteLn('    height above the table                      likeness');
  PrintLikeness('25 cm, before the practice', First);
  PrintLikeness('25 cm, after the practice', Last);
  PrintLikeness(' 2 cm, the same glass', Low);
  PrintLikeness('45 cm, the same glass', High);
  PrintLikeness('25 cm, the same glass, its tiles shuffled', Mixed);

  AskHeights(0, 0, 1 / RAYS, 1E9); Bottom := Heights[0]; Top := Bottom;
  for k := 0 to Length(Heights) - 1 do begin Bottom := Min(Bottom, Heights[k]); Top := Max(Top, Heights[k]); end;
  WriteLn; WriteLn('What follows'); Say('  ', FollowsText(Last, Low, High, Mixed, 100 * (Top - Bottom))); WriteLn;
  SavePictures('ClearGlassPicture.pgm', [Wanted[0], Before, After, Shuffled]);
  KeepGlass(Steps);
  WritePage(First, Last, Mixed);
  Error.Free; Places.Free; NN.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
