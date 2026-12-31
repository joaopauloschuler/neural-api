program CamouflageEvolution;
(*
CamouflageEvolution: how do bugs get the colours of bark, if nobody paints them? A bright bug on brown bark is eaten, but it cannot
choose its colours. Here 80 bugs start with random genes (21 of them: colours, pattern, outline, ...). In every generation the green
bird, a small convolutional network that tells "a bug on bark" from "bare bark", eats the 50 it is surest of. The others live on and
have young, whose genes are a mix of both parents' with small random changes. The green bird goes on learning in every generation; the
blue bird, the same network, stops after generation 1. The control: the same breeding, but chance picks who is eaten.

Usage: CamouflageEvolution [SEED [GENERATIONS [FOLDER]]]
With a FOLDER, pictures of nine bugs on bark are saved there (PPM, 1080 x 1920).
It also writes CamouflageEvolution.html, a page on which the visitor looks for the bugs.

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, bugworld, bugpage;

const
  BUGS = 80; EATEN = 50;
  LESSONS = 60; BATCH = 32; LEARN = 0.001;        // Adam steps the green bird takes in every generation
  FRESH = 1500;                                   // Adam steps of the blue bird, all on generation 1
  CHANCE = 0.15; MUTATION = 0.06;                 // how often a gene of a young bug changes, and by how much
  LEANS = 3; LEAN = 0.2;                          // radians: bugs sit head up, more or less
  MEMORY = 240; KEEP = 12;                        // bugs of all generations the green bird remembers; how many it meets for this in each
  SHEETS = 4;                                     // sheets of bark to live on; one more is new to every bird
  SHOWS = 12;                                     // places in which a bug is judged
  JITTER = 12; REACH = 45;                        // a peck this near to a bug's middle gets it
  PICTURES = 5;                                   // pictures searched for one number

type
  TPeople = array[0..BUGS - 1] of TBug;
  TStamps = array[0..BUGS - 1, 0..LEANS - 1] of TStamp;
  PStamps = ^TStamps;
  PStamp = ^TStamp;
  TGeneration = record People: TPeople; Parent: array[0..BUGS - 1] of integer; end;      // Parent: a bug of the generation before
  TTribe = array of TGeneration;                  // from generation 1 on; place 0 is empty

var
  Bark: array[0..SHEETS] of TSheet; Inp, Tgt: TNNetVolume; Stamps: PStamps; LeanOf: array[0..BUGS - 1, 0..LEANS - 1] of single;
  Past, Gaudy: array[0..MEMORY - 1] of PStamp; Remembered: integer;      // the green bird's memories: of all generations, of random bugs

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
  begin
    LeanOf[i, k] := LEAN * (k - 1) + 0.12 * (2 * Random - 1);
    DrawBug(P[i], LeanOf[i, k], Into^[i, k]);
  end;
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
function Pecks(Bird: TNNet; const S: TSheet; const Scene: TScene; out Tried: TPecks): integer;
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
    with Tried[i - 1] do
    begin
      x := BOX + bx * GRID; y := BOX + by * GRID; got := -1;
      for j := 0 to NINE - 1 do if Sqr(Scene.bugs[j].place.x - x) + Sqr(Scene.bugs[j].place.y - y) <= Sqr(REACH) then begin Inc(Result); got := j; end;
    end;
  end;
end;

// Nine random bugs at random places, clear of each other, on the bark that is new to every bird.
procedure Settle(const People: TPeople; out S: TSheet; out Scene: TScene);
var i, j, who, k: integer; ok: boolean;
begin
  S := Copy(Bark[SHEETS]);
  for i := 0 to NINE - 1 do with Scene.bugs[i] do
  begin
    repeat
      place.x := 110 + Random(860); place.y := 110 + Random(1700); ok := True;
      for j := 0 to i - 1 do if Sqr(place.x - Scene.bugs[j].place.x) + Sqr(place.y - Scene.bugs[j].place.y) < Sqr(200) then ok := False;
    until ok;
    who := Random(BUGS); k := Random(LEANS); bug := People[who]; place.sheet := SHEETS; place.lean := LeanOf[who, k];
    PutBug(Stamps^[who, k], place.x, place.y, S);
  end;
end;

// One line of the table: the bugs found in each picture, on average. Without a green bird only the blue one searches.
procedure Report(Generation: integer; const People: TPeople; Blue, Green: TNNet; const FileName: string; out Search: TSearch);
var i, a, b: integer; S: TSheet; Scene: TScene;
begin
  a := 0; b := 0;
  for i := 1 to PICTURES do
  begin
    Settle(People, S, Scene); a := a + Pecks(Blue, S, Scene, Scene.blue); if Green <> nil then b := b + Pecks(Green, S, Scene, Scene.green);
    Search.Scenes[i mod PAGE_SCENES] := Scene;
  end;
  Search.Generation := Generation; Search.FoundByBlue := a / PICTURES; Search.FoundByGreen := b / PICTURES;
  Write(Generation:12, JsonNumber(Search.FoundByBlue, 1):12);
  if Green <> nil then Write(JsonNumber(Search.FoundByGreen, 1):13);
  WriteLn; Flush(Output);
  if FileName <> '' then SaveSheet(FileName, S);
end;

// The next generation: who is not dead, and the young of two of them. A bug that lives on is its own parent.
procedure Breed(const P: TPeople; const Dead: array of boolean; out Next: TGeneration);
var i, j, k, a, b: integer;
begin
  with Next do
  begin
    k := 0; for i := 0 to BUGS - 1 do if not Dead[i] then begin People[k] := P[i]; Parent[k] := i; Inc(k); end;
    for i := k to BUGS - 1 do
    begin
      a := Random(k); repeat b := Random(k); until b <> a; People[i] := NewBug(); Parent[i] := Parent[a];      // a young bug's pattern is cut from a new place
      for j := 0 to GENES - 1 do
      begin
        if Random(2) = 0 then People[i].G[j] := People[a].G[j] else People[i].G[j] := People[b].G[j];
        if Random < CHANCE then People[i].G[j] := EnsureRange(People[i].G[j] + RandG(0, MUTATION), 0, 1);
      end;
    end;
  end;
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

// The youngest bug that has escaped the last meal, and its forebears, one from each generation: always the first parent.
function FamilyOf(const Tribe: TTribe): TFamily;
var g, Who: integer;
begin
  SetLength(Result, Length(Tribe)); Who := BUGS - EATEN - 1;
  for g := High(Tribe) downto 1 do begin Result[g] := Tribe[g].People[Who]; Who := Tribe[g].Parent[Who]; end;
end;

procedure SayProblem(Generations: integer);
begin
  WriteLn(TITLE); WriteLn;
  Say('', PROBLEM); WriteLn;
  Say('', Story(BUGS, EATEN, Generations) + ' The young look like their parents, with small changes by chance.'); WriteLn;
  Flush(Output);
end;

procedure SayBirds(Weights: integer);
begin
  WriteLn('Two birds look for the bugs. Each is a neural network with ', Weights, ' weights:');
  WriteLn('  the green bird   eats the bugs, and goes on learning in every generation');
  WriteLn('  the blue bird    eats none; it learns on generation 1, then stops learning. It shows');
  WriteLn('                   how well the bugs are hidden from a bird that knows only the first ones');
  WriteLn;
  WriteLn('How many bugs does each bird find?');
  Say('  ', Format('In a picture with %d bugs it pecks %d times. The numbers are the bugs it finds, of %d, average of %d pictures. ' +
    'A small number means: the bugs are well hidden from this bird.', [NINE, NINE, NINE, PICTURES]));
  WriteLn;
  WriteLn('  generation   blue bird   green bird');
  Flush(Output);
end;

procedure SayWhatFollows(const Searches: TSearches; FoundByLuck: double);
begin
  WriteLn; WriteLn('What follows');
  Say('  ', Lesson(Searches, FoundByLuck));
  if IsCamouflaged(Searches, FoundByLuck) then Say('  ', 'Where chance picked, the blue bird finds clearly more of them. ' + CHOICE);
  with Searches[High(Searches)] do
    if (Generation > 1) and (FoundByGreen >= FoundByBlue + 1) then
      Say('  ', Format('In generation %d the green bird, which went on learning, finds more bugs than the blue bird.', [Generation]));
  WriteLn;
end;

var
  Tribe, Luck: TTribe; Searches: TSearches; LuckSearch: TSearch; GreenBird, BlueBird: TNNet; Dead: array[0..BUGS - 1] of boolean;
  Seed, Generations, g, i, k, met: integer; Folder, FileName: string; T0: TDateTime;
begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1); Generations := StrToIntDef(ParamStr(2), 60); Folder := ParamStr(3); T0 := Now(); FileName := '';
  SayProblem(Generations);
  New(Stamps); for i := 0 to MEMORY - 1 do begin New(Past[i]); New(Gaudy[i]); end;
  Inp := TNNetVolume.Create(SIDE, SIDE, 3); Tgt := TNNetVolume.Create(1, 1, 1);
  for i := 0 to SHEETS do GrowBark(1000 * Seed + i, Bark[i]);
  RandSeed := Seed; SetLength(Tribe, Max(1, Generations) + 1); SetLength(Luck, Length(Tribe));
  for i := 0 to BUGS - 1 do begin Tribe[1].People[i] := NewBug(); Tribe[1].Parent[i] := i; end; Luck[1] := Tribe[1];
  for i := 0 to MEMORY - 1 do DrawBug(NewBug(), LEAN * (2 * Random - 1), Gaudy[i]^);
  Draw(Tribe[1].People, Stamps); Remembered := 0; met := 0; BlueBird := NewBird(); SayBirds(BlueBird.CountWeights());
  Teach(BlueBird, FRESH); GreenBird := NewBird();
  for g := 1 to Generations do
  begin
    Draw(Tribe[g].People, Stamps);
    if g = 1 then Teach(GreenBird, 4 * LESSONS) else Teach(GreenBird, LESSONS);
    for k := 1 to KEEP do                         // every bug it ever kept has the same chance to be still remembered
    begin
      Inc(met); if met <= MEMORY then begin i := met - 1; Remembered := met; end else i := Random(met);
      if i < MEMORY then Past[i]^ := Stamps^[Random(BUGS), Random(LEANS)];
    end;
    if Folder <> '' then FileName := Format('%s%sgeneration%.3d.ppm', [Folder, PathDelim, g]);
    if (g = 1) or (g mod 10 = 0) then
    begin
      SetLength(Searches, Length(Searches) + 1);
      Report(g, Tribe[g].People, BlueBird, GreenBird, FileName, Searches[High(Searches)]);
    end;
    if g < Generations then begin Eat(GreenBird, Dead); Breed(Tribe[g].People, Dead, Tribe[g + 1]); end;
  end;
  for g := 1 to Generations - 1 do begin Eat(nil, Dead); Breed(Luck[g].People, Dead, Luck[g + 1]); end;
  Draw(Luck[High(Luck)].People, Stamps); if Folder <> '' then FileName := Folder + PathDelim + 'chance.ppm';
  LuckSearch := Default(TSearch);
  if Generations > 1 then
  begin
    WriteLn; WriteLn('The same again, but chance picks the ', EATEN, ' that are eaten. The blue bird finds:');
    Report(High(Luck), Luck[High(Luck)].People, BlueBird, nil, FileName, LuckSearch);
  end;
  if Searches <> nil then SayWhatFollows(Searches, LuckSearch.FoundByBlue);
  WriteLn('Time: ', (Now() - T0) * 86400:0:0, ' s');
  if Searches <> nil then SaveBugPage(Bark[SHEETS], Searches, LuckSearch.FoundByBlue, FamilyOf(Tribe), FamilyOf(Luck), BUGS, EATEN);
  GreenBird.Free; BlueBird.Free; Inp.Free; Tgt.Free; Dispose(Stamps); for i := 0 to MEMORY - 1 do begin Dispose(Past[i]); Dispose(Gaudy[i]); end;
  Write('Press ENTER to quit'); ReadLn;
end.
