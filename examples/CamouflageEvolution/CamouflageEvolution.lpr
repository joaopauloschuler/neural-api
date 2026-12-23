program CamouflageEvolution;
(*
CamouflageEvolution: bugs that end up hidden on tree bark although nobody designed them to be. A "bird", a small convolutional
network, learns to tell "a bug on bark" from "bare bark". In every generation the bugs it is surest of are eaten; the
others have babies, whose 21 genes (colours, pattern, outline, ...) are a mix of both parents' with small random changes.
The control: the same breeding, but chance picks who is eaten.

Usage: CamouflageEvolution [SEED [GENERATIONS [FOLDER]]]
With a FOLDER, pictures of nine bugs on bark are saved there (PPM, 1080 x 1920).

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, bugworld;

const
  BUGS = 80; EATEN = 50;
  LESSONS = 60; BATCH = 32; LEARN = 0.001;        // Adam steps the bird takes in every generation
  FRESH = 1500;                                   // Adam steps of the bird that only knows the first bugs
  CHANCE = 0.15; MUTATION = 0.06;                 // how often a gene of a baby changes, and by how much
  LEANS = 3; LEAN = 0.35;                         // radians: bugs sit head up, more or less
  MEMORY = 240; KEEP = 12;                        // bugs of all generations the bird remembers; how many it meets for this in each
  SHEETS = 4;                                     // sheets of bark to live on; one more is new to every bird
  SHOWS = 12;                                     // places in which a bug is judged
  JITTER = 12; NINE = 9; REACH = 45;              // a peck this near to a bug's middle gets it
  PICTURES = 5;                                   // pictures searched for one number

type
  TPeople = array[0..BUGS - 1] of TBug;
  TStamps = array[0..BUGS - 1, 0..LEANS - 1] of TStamp;
  PStamps = ^TStamps;
  PStamp = ^TStamp;
  TPlaces = array[0..NINE - 1] of TPlace;

var
  Bark: array[0..SHEETS] of TSheet; Inp, Tgt: TNNetVolume; Stamps: PStamps;
  Past, Gaudy: array[0..MEMORY - 1] of PStamp; Remembered: integer;      // the bird's memories: of all generations, of random bugs

function NewBird(): TNNet;
var i: integer;
begin
  Result := TNNet.Create();
  Result.AddLayer(TNNetInput.Create(SIDE, SIDE, 3));
  Result.AddLayer(TNNetConvolutionReLU.Create(12, 5, 0, 2));
  Result.AddLayer(TNNetConvolutionReLU.Create(24, 3, 0, 2));
  Result.AddLayer(TNNetFullConnectReLU.Create(32));
  Result.AddLayer(TNNetFullConnectLinear.Create(1, 1, 1));
  Result.SetL2Decay(0); Result.SetBatchUpdate(True); Result.SetLearningRate(LEARN, 0);
  for i := 0 to Result.GetLastLayerIdx do Result.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

// How sure the bird is that it sees a bug, in log odds: above 0 it is more likely a bug than a bare ground.
function Judge(Bird: TNNet; const S: TSheet; X, Y, DX, DY: integer; Bug: Pointer): single;
var V: TView;
begin
  Look(S, X, Y, DX, DY, Bug, V); Move(V[0], Inp.FData[0], SizeOf(V));
  Bird.Compute(Inp); Result := Bird.GetLastLayer.Output.FData[0];
end;

function Within(size: integer): integer;
begin Result := BOX + Random(size - 2 * BOX); end;

procedure Draw(const P: TPeople; Into: PStamps);
var i, k: integer;
begin
  for i := 0 to BUGS - 1 do for k := 0 to LEANS - 1 do
    DrawBug(P[i], LEAN * (k - 1) + 0.12 * (2 * Random - 1), Into^[i, k]);
end;

// Half the lessons show a bug, half a bare ground. If the bird has memories, a quarter of the bugs
// are gaudy ones, which it never forgets, and a quarter are from all generations.
procedure Teach(Bird: TNNet; Steps: integer);
var u, b: integer; Bug: Pointer; j: integer; truth, says: single;
begin
  for u := 1 to Steps do
  begin
    Bird.ClearDeltas();
    for b := 1 to BATCH do
    begin
      Bug := nil; truth := 0;
      if Odd(b) then
      begin
        Bug := @Stamps^[Random(BUGS), Random(LEANS)]; truth := 1;
        if Remembered > 0 then case b mod 8 of 1: Bug := Past[Random(Remembered)]; 5: Bug := Gaudy[Random(MEMORY)]; end;
      end;
      j := Random(SHEETS);
      says := Judge(Bird, Bark[j], Within(WIDE), Within(TALL), Random(2 * JITTER + 1) - JITTER, Random(2 * JITTER + 1) - JITTER, Bug);
      Tgt.FData[0] := says + truth - 1 / (1 + Exp(-EnsureRange(says, -30, 30)));      // logistic loss: the error is belief minus truth
      Bird.Backpropagate(Tgt);
    end;
    Bird.MulDeltas(1 / BATCH); Bird.CalcAdamDelta(); Bird.UpdateWeightsAdam();
  end;
end;

// The bird searches a sheet with nine bugs on it and pecks at the nine places where it is surest. Returns the bugs it gets.
function Pecks(Bird: TNNet; const S: TSheet; const P: TPlaces): integer;
const GRID = 20; COLS = (WIDE - 2 * BOX) div GRID; ROWS = (TALL - 2 * BOX) div GRID;
var x, y, i, j, bx, by: integer; best: single; M: array[0..ROWS, 0..COLS] of single;
begin
  for y := 0 to ROWS do for x := 0 to COLS do M[y, x] := Judge(Bird, S, BOX + x * GRID, BOX + y * GRID, 0, 0, nil);
  Result := 0;
  for i := 1 to NINE do
  begin
    best := -1e9; bx := 0; by := 0;
    for y := 0 to ROWS do for x := 0 to COLS do if M[y, x] > best then begin best := M[y, x]; bx := x; by := y; end;
    for y := Max(0, by - 4) to Min(ROWS, by + 4) do for x := Max(0, bx - 4) to Min(COLS, bx + 4) do M[y, x] := -1e9;
    for j := 0 to NINE - 1 do if Sqr(P[j].x - BOX - bx * GRID) + Sqr(P[j].y - BOX - by * GRID) <= Sqr(REACH) then Inc(Result);
  end;
end;

// Nine random bugs at random places, clear of each other, on the bark that is new to every bird.
procedure Settle(out S: TSheet; out P: TPlaces);
var i, j: integer; ok: boolean;
begin
  S := Copy(Bark[SHEETS]);
  for i := 0 to NINE - 1 do
  begin
    repeat
      P[i].x := 110 + Random(860); P[i].y := 110 + Random(1700); ok := True;
      for j := 0 to i - 1 do if Sqr(P[i].x - P[j].x) + Sqr(P[i].y - P[j].y) < Sqr(200) then ok := False;
    until ok;
    PutBug(Stamps^[Random(BUGS), Random(LEANS)], P[i].x, P[i].y, S);
  end;
end;

procedure Report(const What: string; First, Bird: TNNet; const FileName: string);
var i, a, b: integer; S: TSheet; P: TPlaces;
begin
  a := 0; b := 0;
  for i := 1 to PICTURES do begin Settle(S, P); a := a + Pecks(First, S, P); if Bird <> nil then b := b + Pecks(Bird, S, P); end;
  Write(What, 'a bird that only knows generation 1: ', a / PICTURES:0:1);
  if Bird <> nil then Write('; the bird that has practised all along: ', b / PICTURES:0:1);
  WriteLn; Flush(Output);
  if FileName <> '' then SaveSheet(FileName, S);
end;

// The next generation: who is not dead, and babies of two of them.
procedure Breed(var P: TPeople; const Dead: array of boolean);
var i, j, k, a, b: integer; Next: TPeople;
begin
  k := 0; for i := 0 to BUGS - 1 do if not Dead[i] then begin Next[k] := P[i]; Inc(k); end;
  for i := k to BUGS - 1 do
  begin
    a := Random(k); repeat b := Random(k); until b <> a; Next[i] := NewBug();      // a baby's pattern is cut from a new place
    for j := 0 to GENES - 1 do
    begin
      if Random(2) = 0 then Next[i].G[j] := Next[a].G[j] else Next[i].G[j] := Next[b].G[j];
      if Random < CHANCE then Next[i].G[j] := EnsureRange(Next[i].G[j] + RandG(0, MUTATION), 0, 1);
    end;
  end;
  P := Next;
end;

// The bugs that are easiest to spot are eaten.
procedure Eat(Bird: TNNet; out Dead: array of boolean);
var i, j, k: integer; Danger: array[0..BUGS - 1] of double; Spot: array[1..SHOWS] of TPlace;
begin
  for k := 1 to SHOWS do with Spot[k] do begin sheet := Random(SHEETS); x := Within(WIDE); y := Within(TALL); end;      // the same places for every bug
  for i := 0 to BUGS - 1 do
  begin
    Danger[i] := 0; Dead[i] := False;
    if Bird = nil then Danger[i] := Random else for k := 1 to SHOWS do
      Danger[i] := Danger[i] + Judge(Bird, Bark[Spot[k].sheet], Spot[k].x, Spot[k].y, 0, 0, @Stamps^[i, k mod LEANS]);
  end;
  for k := 1 to EATEN do begin j := -1; for i := 0 to BUGS - 1 do if not Dead[i] and ((j < 0) or (Danger[i] > Danger[j])) then j := i; Dead[j] := True; end;
end;

var
  First, Bugs1, Luck: TPeople; Bird, FirstBird: TNNet; Dead: array[0..BUGS - 1] of boolean;
  Seed, Generations, g, i, k, met: integer; Folder, FileName: string; T0: TDateTime;
begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1); Generations := StrToIntDef(ParamStr(2), 60); Folder := ParamStr(3); T0 := Now(); FileName := '';
  New(Stamps); for i := 0 to MEMORY - 1 do begin New(Past[i]); New(Gaudy[i]); end;
  Inp := TNNetVolume.Create(SIDE, SIDE, 3); Tgt := TNNetVolume.Create(1, 1, 1);
  for i := 0 to SHEETS do GrowBark(1000 * Seed + i, Bark[i]);
  RandSeed := Seed; for i := 0 to BUGS - 1 do First[i] := NewBug(); Bugs1 := First; Luck := First;
  for i := 0 to MEMORY - 1 do DrawBug(NewBug(), LEAN * (2 * Random - 1), Gaudy[i]^);
  Draw(First, Stamps); Remembered := 0; met := 0; FirstBird := NewBird(); Teach(FirstBird, FRESH); Bird := NewBird();
  WriteLn('Bugs found with nine pecks, nine bugs in the picture, mean of ', PICTURES, ' pictures (', Bird.CountWeights(), ' weights):');
  for g := 1 to Generations do
  begin
    Draw(Bugs1, Stamps);
    if g = 1 then Teach(Bird, 4 * LESSONS) else Teach(Bird, LESSONS);
    for k := 1 to KEEP do                         // every bug it ever kept has the same chance to be still remembered
    begin
      Inc(met); if met <= MEMORY then begin i := met - 1; Remembered := met; end else i := Random(met);
      if i < MEMORY then Past[i]^ := Stamps^[Random(BUGS), Random(LEANS)];
    end;
    if Folder <> '' then FileName := Format('%s%sgeneration%.3d.ppm', [Folder, PathDelim, g]);
    if (g = 1) or (g mod 10 = 0) then Report(Format('generation %3d: ', [g]), FirstBird, Bird, FileName);
    if g < Generations then begin Eat(Bird, Dead); Breed(Bugs1, Dead); end;
  end;
  for g := 1 to Generations - 1 do begin Eat(nil, Dead); Breed(Luck, Dead); end;
  Draw(Luck, Stamps); if Folder <> '' then FileName := Folder + PathDelim + 'chance.ppm';
  Report(Format('chance picks who is eaten, generation %3d: ', [Generations]), FirstBird, nil, FileName);
  WriteLn((Now() - T0) * 86400:0:0, ' s');
  Bird.Free; FirstBird.Free; Inp.Free; Tgt.Free; Dispose(Stamps); for i := 0 to MEMORY - 1 do begin Dispose(Past[i]); Dispose(Gaudy[i]); end;
end.
