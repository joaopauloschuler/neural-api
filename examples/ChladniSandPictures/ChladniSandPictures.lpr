program ChladniSandPictures;
(*
ChladniSandPictures: sand on a shaking steel plate gathers where the plate is quiet. A network gets a picture and a chord, and
sets the strength and the timing of 144 shakers under the plate so that the quiet places form the picture.

It practises on random scribbles, and nobody shows it a solution. The trick: the plate is a formula, so the error (sand would
gather here, but the scribble is there) goes back through the plate by hand, down to a slope for every shaker. These slopes
enter the network as the error of its last layer (BackpropagateFromOutputError), and the library does the rest.

Usage: ChladniSandPictures [SEED [STEPS]]      (1 and 400)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, ucomplex, neuralnetwork, neuralvolume, neuralthread;

const
  SIDE = 12; SHAKERS = SIDE * SIDE;              // the shakers stand on a square grid
  CELL = 4; GRID = CELL * SIDE; PLACES = GRID * GRID;      // the picture and the shaking: 48 x 48 places
  PLACE = 0.45 / GRID;                           // m; the plate is 45 cm wide
  THICK = 0.0004; DAMPING = 0.03;                // 0.4 mm of steel, and its loss factor
  VOICES = 3; NOTES = 9;                         // a chord is one of D4 E4 F4, one of G4 A4 B4 and one of C5 D5 E5
  HERTZ: array[0..NOTES - 1] of double = (293.7, 329.6, 349.2, 392.0, 440.0, 493.9, 523.3, 587.3, 659.3);
  REST = 0.03;                                   // sand gathers like 1 / (power of the shaking + REST)
  WIDTH = 64; BLOCKS = 4; BATCH = 32; RATE = 0.001;
  // The sand of the test: a grain hops, unless its place has less than STILL of the mean power and no more than FULL grains
  GRAINS = 5000; HOPS = 400; HOP = 0.034; STILL = 0.004; FULL = 12;
  CASES = 16;

  // One character stands for two places, one above the other
  CAT: array[0..GRID div 2 - 1] of string[GRID] = (
    '                                                ',
    '                                                ',
    '        ####                        ####        ',
    '        ######                    ######        ',
    '        ########                ########        ',
    '        ####  #####          #####  ####        ',
    '         ###    ################    ###         ',
    '         ###                        ###         ',
    '         ###                        ###         ',
    '        ####                        ####        ',
    '       ###     ####          ####     ###       ',
    '      ###      ####          ####      ###      ',
    '      ###      ####          ####      ###      ',
    '      ###                              ###      ',
    '      ###             ####             ###      ',
    '      ###              ##              ###      ',
    '       ###            ####            ###       ',
    '        ####     ######  ######     ####        ',
    '         #####                    #####         ',
    '           ######              ######           ',
    '              ####################              ',
    '                    ########                    ',
    '                                                ',
    '                                                ');

type
  TPicture = array[0..PLACES - 1] of single;     // 1 where the plate has to be quiet
  TChord = array[0..VOICES - 1] of integer;
  TDrive = array[0..VOICES - 1, 0..1, 0..SHAKERS - 1] of single;     // strength and timing of every shaker, as a complex number
  TWaves = array[0..VOICES - 1, 0..1] of TPicture;

  // One step practises on a batch of scribbles, with a copy of the network on every core
  TPractice = class
    Net: TNNet; Copies: array of TNNet; Threads: TNeuralThreadList;
    Pictures: array[0..BATCH - 1] of TPicture; Chords: array[0..BATCH - 1] of TChord;
    constructor Create();
    destructor Destroy(); override;
    procedure Work(Index, ThreadNum: integer);
    procedure Step(LearningRate: double);
  end;

var
  Plate: array[0..NOTES - 1, 0..1] of TNNetVolume;         // what a shaker of strength 1 does to every place, as a complex number

// ---- the plate ----------------------------------------------------------------------------------------------------

// The Hankel function H0 of the first kind, as an integral over a bell curve
function Hankel(Z: complex): complex;
var k: integer;
begin
  Result := 0.5;
  for k := 1 to 60 do Result := Result + Exp(-Sqr(0.1 * k)) / csqrt(1 + i * Sqr(0.1 * k) / (2 * Z));
  Result := Result * 0.2 / Sqrt(Pi) * csqrt(2 / (Pi * Z)) * cexp(i * (Z - Pi / 4));
end;

// Every shaker makes a round bending wave that runs out over the edges; the second Hankel function matters only close to it.
procedure MakePlate();
var n, dx, dy, p, s: integer; Wave: double; Z: complex; Ripple: array[0..GRID - 1, 0..GRID - 1] of complex;
begin
  for n := 0 to NOTES - 1 do
  begin
    // 2 Pi / wavelength, which is 7.6 to 11.4 cm; steel has 200 GPa, 7850 kg/m3 and Poisson's ratio 0.3
    Wave := Sqrt(2 * Pi * HERTZ[n] / (THICK * Sqrt(200e9 / (12 * 7850 * (1 - 0.09)))));
    for dy := 0 to GRID - 1 do for dx := 0 to GRID - 1 do
    begin
      Z := Wave * PLACE * Sqrt(Sqr(dx + 0.5) + Sqr(dy + 0.5)) * (1 + i * DAMPING / 4);
      Ripple[dy, dx] := Hankel(Z) - Hankel(i * Z);
    end;
    Plate[n, 0] := TNNetVolume.Create(PLACES, 1, SHAKERS); Plate[n, 1] := TNNetVolume.Create(PLACES, 1, SHAKERS);
    for p := 0 to PLACES - 1 do for s := 0 to SHAKERS - 1 do
    begin
      dx := Trunc(Abs(p mod GRID + 0.5 - (s mod SIDE + 0.5) * CELL)); dy := Trunc(Abs(p div GRID + 0.5 - (s div SIDE + 0.5) * CELL));
      Plate[n, 0][p, 0, s] := Ripple[dy, dx].re; Plate[n, 1][p, 0, s] := Ripple[dy, dx].im;
    end;
  end;
end;

// The power of the shaking at every place, divided by its mean over the plate, which is the result
function Shake(const Chord: TChord; const Drive: TDrive; out W: TWaves; out Power: TPicture): double;
var v, p: integer; A, B: TNeuralFloatArrPtr;
begin
  Result := 0; FillChar(Power, SizeOf(Power), 0);
  for v := 0 to VOICES - 1 do for p := 0 to PLACES - 1 do
  begin
    A := Plate[Chord[v], 0].GetRawPtr(p, 0); B := Plate[Chord[v], 1].GetRawPtr(p, 0);
    W[v, 0][p] := TNNetVolume.DotProduct(A, @Drive[v, 0], SHAKERS) - TNNetVolume.DotProduct(B, @Drive[v, 1], SHAKERS);
    W[v, 1][p] := TNNetVolume.DotProduct(A, @Drive[v, 1], SHAKERS) + TNNetVolume.DotProduct(B, @Drive[v, 0], SHAKERS);
    Power[p] := Power[p] + Sqr(W[v, 0][p]) + Sqr(W[v, 1][p]);
  end;
  for p := 0 to PLACES - 1 do Result := Result + Power[p] / PLACES;
  for p := 0 to PLACES - 1 do Power[p] := Power[p] / Result;
end;

// How badly the sand misses the picture (cross-entropy). Then the same way back, step by step, to a slope for every shaker.
function Error(const Chord: TChord; const Drive: TDrive; const Picture: TPicture; out Slope: TDrive): double;
var W: TWaves; Power: TPicture; Pull: array[0..PLACES - 1] of double; Mean, Area, Sand, Shared: double; v, p: integer; A, B: TNeuralFloatArrPtr; X, Y: single;
begin
  Mean := Shake(Chord, Drive, W, Power); Area := 0; Sand := 0; Result := 0; Shared := 0;
  for p := 0 to PLACES - 1 do begin Area := Area + Picture[p]; Sand := Sand + 1 / (Power[p] + REST); end;
  for p := 0 to PLACES - 1 do
  begin
    Result := Result + Picture[p] / Area * Ln((Power[p] + REST) * Sand);
    Pull[p] := (Picture[p] / Area - 1 / (Power[p] + REST) / Sand) / (Power[p] + REST);     // the slope for the power at this place
    Shared := Shared + Pull[p] * Power[p] / PLACES;                                        // louder everywhere changes nothing
  end;
  FillChar(Slope, SizeOf(Slope), 0);
  for v := 0 to VOICES - 1 do for p := 0 to PLACES - 1 do
  begin
    A := Plate[Chord[v], 0].GetRawPtr(p, 0); B := Plate[Chord[v], 1].GetRawPtr(p, 0);
    X := 2 * (Pull[p] - Shared) / Mean * W[v, 0][p]; Y := 2 * (Pull[p] - Shared) / Mean * W[v, 1][p];                // for the wave
    TNNetVolume.MulAdd(@Slope[v, 0], A, X, SHAKERS); TNNetVolume.MulAdd(@Slope[v, 0], B, Y, SHAKERS);                // for the shakers
    TNNetVolume.MulAdd(@Slope[v, 1], A, Y, SHAKERS); TNNetVolume.MulAdd(@Slope[v, 1], B, -X, SHAKERS);
  end;
end;

// ---- the network --------------------------------------------------------------------------------------------------

// Works on the grid of the shakers. In: the 4 x 4 places around each shaker, and the chord. Out: its drive for every note.
function NewNet(): TNNet;
var k: integer; Way: TNNetLayer;
begin
  Result := TNNet.Create();
  Result.AddLayer([TNNetInput.Create(SIDE, SIDE, CELL * CELL + NOTES), TNNetConvolutionLinear.Create(WIDTH, 3, 1, 1)]);
  Way := Result.AddLayer(TNNetCellBias.Create());                    // so that a shaker can know where it stands
  for k := 1 to BLOCKS do
  begin
    Result.AddLayer([TNNetConvolutionReLU.Create(WIDTH, 3, 1, 1), TNNetPointwiseConvLinear.Create(WIDTH)]);
    Way := Result.AddLayer(TNNetSum.Create([Result.GetLastLayer(), Way]));
  end;
  Result.AddLayer([TNNetReLU.Create(), TNNetPointwiseConvLinear.Create(2 * NOTES)]);
  Result.SetBatchUpdate(true); Result.SetL2Decay(0);
end;

procedure Think(Net: TNNet; const Picture: TPicture; const Chord: TChord; out Drive: TDrive);
var p, s, v, x: integer; Seen: TNNetVolume;
begin
  Seen := TNNetVolume.Create(SIDE, SIDE, CELL * CELL + NOTES); Seen.Fill(0);
  for p := 0 to PLACES - 1 do Seen[p mod GRID div CELL, p div GRID div CELL, p div GRID mod CELL * CELL + p mod CELL] := Picture[p] - 0.15;
  for s := 0 to SHAKERS - 1 do for v := 0 to VOICES - 1 do Seen[s mod SIDE, s div SIDE, CELL * CELL + Chord[v]] := 1;
  Net.Compute(Seen); Seen.Free;
  for v := 0 to VOICES - 1 do for x := 0 to 1 do for s := 0 to SHAKERS - 1 do
    Drive[v, x, s] := Net.GetLastLayer().Output[s mod SIDE, s div SIDE, 2 * Chord[v] + x];
end;

// After Think: hands the slopes of the shakers to the network
procedure Learn(Net: TNNet; const Chord: TChord; const Slope: TDrive);
var s, v, x: integer; Wrong: TNNetVolume;
begin
  Wrong := TNNetVolume.Create(SIDE, SIDE, 2 * NOTES); Wrong.Fill(0);
  for v := 0 to VOICES - 1 do for x := 0 to 1 do for s := 0 to SHAKERS - 1 do
    Wrong[s mod SIDE, s div SIDE, 2 * Chord[v] + x] := 1000 * Slope[v, x, s];   // Adam ignores a factor, but its epsilon must stay small beside them
  Net.BackpropagateFromOutputError(Wrong); Wrong.Free;
end;

// ---- the practice -------------------------------------------------------------------------------------------------

function RandomChord(): TChord;
var v: integer;
begin
  for v := 0 to VOICES - 1 do Result[v] := 3 * v + Random(3);
end;

// Three to seven strokes of a round brush that wanders about
procedure Scribble(out Picture: TPicture);
var k, n, px, py: integer; X, Y, R, Way, Bend: double;
begin
  FillChar(Picture, SizeOf(Picture), 0);
  for k := 1 to 3 + Random(5) do
  begin
    X := GRID * Random; Y := GRID * Random; Way := 2 * Pi * Random; Bend := RandG(0, 0.05); R := 0.7 + 1.2 * Random; if Random < 0.2 then R := 3 * R;
    for n := 1 to 5 + Random(30) do
    begin
      for py := Max(0, Ceil(Y - R - 0.5)) to Min(GRID - 1, Floor(Y + R - 0.5)) do for px := Max(0, Ceil(X - R - 0.5)) to Min(GRID - 1, Floor(X + R - 0.5)) do
        if Sqr(px + 0.5 - X) + Sqr(py + 0.5 - Y) <= R * R then Picture[py * GRID + px] := 1;
      if Random < 0.05 then Bend := RandG(0, 0.1);
      Way := Way + Bend; X := X + Cos(Way); Y := Y + Sin(Way);
    end;
  end;
end;

constructor TPractice.Create();
var k: integer;
begin
  inherited Create();
  Net := NewNet(); for k := 1 to Net.GetLastLayerIdx() do Net.Layers[k].InitAdam(0.9, 0.999, 1e-8);
  Threads := TNeuralThreadList.Create(NeuralDefaultThreadCount()); SetLength(Copies, Threads.Count);
  for k := 0 to High(Copies) do Copies[k] := NewNet();
end;

destructor TPractice.Destroy();
var k: integer;
begin
  for k := 0 to High(Copies) do Copies[k].Free;
  Threads.Free; Net.Free;
  inherited Destroy();
end;

procedure TPractice.Work(Index, ThreadNum: integer);
var k: integer; Drive, Slope: TDrive;
begin
  k := Index;
  while k < BATCH do
  begin
    Think(Copies[Index], Pictures[k], Chords[k], Drive);
    Error(Chords[k], Drive, Pictures[k], Slope);
    Learn(Copies[Index], Chords[k], Slope);
    Inc(k, ThreadNum);
  end;
end;

procedure TPractice.Step(LearningRate: double);
var k: integer;
begin
  for k := 0 to BATCH - 1 do begin Scribble(Pictures[k]); Chords[k] := RandomChord(); end;
  Net.SetLearningRate(LearningRate, 0.9); Net.ClearDeltas(); Net.ClearTime();
  for k := 0 to High(Copies) do begin Copies[k].CopyWeights(Net); Copies[k].SetLearningRate(LearningRate, 0.9); Copies[k].ClearDeltas(); end;
  Threads.StartProc(@Work);
  for k := 0 to High(Copies) do Net.SumDeltas(Copies[k]);
  Net.CalcAdamDelta(); Net.UpdateWeightsAdam();
end;

// ---- the test -----------------------------------------------------------------------------------------------------

function PlaceOf(X, Y: double): integer; inline;           // 0 to 1 each
begin
  Result := Trunc(Y * GRID) * GRID + Trunc(X * GRID);
end;

// Strews grains evenly and lets them hop: in any direction, and further where the plate shakes more; the edges throw them back.
// Then the part on the picture, in %
function Gather(const Chord: TChord; const Drive: TDrive; const Picture: TPicture; out Sand: TPicture): double;
var W: TWaves; Power: TPicture; X, Y: array[1..GRAINS] of double; k, n, p: integer; Way, Far: double;
begin
  Shake(Chord, Drive, W, Power); FillChar(Sand, SizeOf(Sand), 0); Result := 0;
  for k := 1 to GRAINS do begin X[k] := Random; Y[k] := Random; p := PlaceOf(X[k], Y[k]); Sand[p] := Sand[p] + 1; end;
  for n := 1 to HOPS do for k := 1 to GRAINS do
  begin
    p := PlaceOf(X[k], Y[k]);
    if (Power[p] < STILL) and (Sand[p] <= FULL) then continue;
    Way := 2 * Pi * Random; Far := HOP * EnsureRange(Sqrt(Power[p]), 0.15, 1.5) * (0.4 + 1.2 * Random);
    X[k] := 0.9999 - Abs(0.9999 - Abs(X[k] + Far * Cos(Way))); Y[k] := 0.9999 - Abs(0.9999 - Abs(Y[k] + Far * Sin(Way)));
    Sand[p] := Sand[p] - 1; p := PlaceOf(X[k], Y[k]); Sand[p] := Sand[p] + 1;
  end;
  for p := 0 to PLACES - 1 do Result := Result + 100 / GRAINS * Sand[p] * Picture[p];
end;

// The same settings, but every shaker gets those of another one
function Swapped(const Drive: TDrive): TDrive;
var v, x, s, o: integer; Order: array[0..SHAKERS - 1] of integer;
begin
  Result := Drive; for s := 0 to SHAKERS - 1 do Order[s] := s;
  for s := SHAKERS - 1 downto 1 do begin o := Random(s); v := Order[s]; Order[s] := Order[o]; Order[o] := v; end;
  for v := 0 to VOICES - 1 do for x := 0 to 1 do for s := 0 to SHAKERS - 1 do Result[v, x, s] := Drive[v, x, Order[s]];
end;

procedure CheckSlopes();
var Picture: TPicture; Chord: TChord; Drive, Slope, Unused: TDrive; k, v, x, s: integer; Nudged, Worst, Largest: double;
begin
  Scribble(Picture); Chord := RandomChord(); Worst := 0; Largest := 0;
  for v := 0 to VOICES - 1 do for x := 0 to 1 do for s := 0 to SHAKERS - 1 do Drive[v, x, s] := RandG(0, 1);
  Error(Chord, Drive, Picture, Slope);
  for k := 1 to 100 do
  begin
    v := Random(VOICES); x := Random(2); s := Random(SHAKERS);
    Drive[v, x, s] := Drive[v, x, s] + 0.02; Nudged := Error(Chord, Drive, Picture, Unused);
    Drive[v, x, s] := Drive[v, x, s] - 0.04; Nudged := (Nudged - Error(Chord, Drive, Picture, Unused)) / 0.04;
    Drive[v, x, s] := Drive[v, x, s] + 0.02;
    Worst := Max(Worst, Abs(Nudged - Slope[v, x, s])); Largest := Max(Largest, Abs(Slope[v, x, s]));
  end;
  WriteLn(Format('Slopes by hand against nudged ones, 100 shakers: at most %.1e apart, the largest is %.1e', [Worst, Largest]));
end;

function CatPicture(): TPicture;
var p: integer;
begin
  for p := 0 to PLACES - 1 do Result[p] := Ord(CAT[p div GRID div 2][p mod GRID + 1] = '#');
end;

procedure ShowSand(const Sand: TPicture);
var y, x: integer; Line: string;
begin
  WriteLn('The picture', '':39, 'The sand');
  for y := 0 to GRID div 2 - 1 do
  begin
    Line := ''; for x := 0 to GRID - 1 do Line := Line + '  ..::ooooo#########'[Min(20, 1 + Round(Sand[2 * y * GRID + x] + Sand[(2 * y + 1) * GRID + x]))];
    WriteLn(CAT[y], '  ', TrimRight(Line));
  end;
end;

// Shares of the sand on the cat and on new scribbles, with several chords; every row of the table gets the same ones
procedure Test(const Name: string; Net: TNNet; Swap: boolean);
var k, n: integer; Picture, Sand: TPicture; Chord: TChord; Drive: TDrive; Share: array[0..1] of double;
begin
  for k := 0 to 1 do
  begin
    Share[k] := 0;
    for n := 1 to CASES do
    begin
      RandSeed := 20260000 + CASES * k + n;            // for each case, because Gather needs more or fewer random numbers
      if k = 0 then Picture := CatPicture() else Scribble(Picture);
      Chord := RandomChord();
      if Net = nil then begin Share[k] := Share[k] + 100 * Mean(Picture) / CASES; continue; end;
      Think(Net, Picture, Chord, Drive); if Swap then Drive := Swapped(Drive);
      Share[k] := Share[k] + Gather(Chord, Drive, Picture, Sand) / CASES;
    end;
  end;
  WriteLn(Name:32, Share[0]:10:1, Share[1]:16:1);
end;

procedure Run(Seed, Steps: integer);
var Practice: TPractice; Untrained: TNNet; Chord: TChord; Drive: TDrive; Sand: TPicture; k: integer; T0: QWord;
begin
  RandSeed := Seed; MakePlate(); CheckSlopes();
  Practice := TPractice.Create(); Untrained := NewNet(); Untrained.CopyWeights(Practice.Net);
  RandSeed := Seed; T0 := GetTickCount64();                // again, so that any number of cores gets the same scribbles
  for k := 0 to Steps - 1 do Practice.Step(RATE * Min(1, (k + 1) / 50) * (0.02 + 0.49 * (1 + Cos(Pi * k / Steps))));
  WriteLn(Format('%d weights practised on %d scribbles in %d s'#10, [Practice.Net.CountWeights(), Steps * BATCH, (GetTickCount64() - T0) div 1000]));
  for k := 0 to VOICES - 1 do Chord[k] := 3 * k;
  Think(Practice.Net, CatPicture(), Chord, Drive); Gather(Chord, Drive, CatPicture(), Sand); ShowSand(Sand);
  WriteLn(#10'Sand on the picture, in %', '':10, 'the cat   new scribbles');
  Test('strewn evenly', nil, false);
  Test('untrained network', Untrained, false);
  Test('trained, the shakers swapped', Practice.Net, true);
  Test('trained network', Practice.Net, false);
  Untrained.Free; Practice.Free;
  for k := 0 to NOTES - 1 do begin Plate[k, 0].Free; Plate[k, 1].Free; end;
end;

begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Run(StrToIntDef(ParamStr(1), 1), StrToIntDef(ParamStr(2), 400));
end.
