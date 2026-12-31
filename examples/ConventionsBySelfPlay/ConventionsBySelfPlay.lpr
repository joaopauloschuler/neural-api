program ConventionsBySelfPlay;
(*
ConventionsBySelfPlay: two walkers meet in a narrow corridor. If both keep right they pass, and if both keep left they pass, too, but if
one keeps right and the other one left they crash. Neither side is better, but they must agree, and nobody can ask.

Towns of robots learn to pass, each town alone, by trial and error. Then robots of different towns meet: they crash when their towns
keep different sides. Deep Q-learning as in examples/DeepQLearning, with double Q-learning and self-play: both robots of a
town run the same network, and each sees the corridor from its own side. Right always means the walker's own right.

The page: the program writes ConventionsBySelfPlay.html. There the visitor watches the towns meet, then walks himself and finds out
the side of a town. The networks run in the browser.

Usage: ConventionsBySelfPlay [TOWNS [FIRSTSEED]]      (4 and 1; the seed drives weights, starts and moves of a town)

Coded by Claude (AI). GPL v2 or later, like the examples.
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

{$R corridorview.res}

const
  WALL = 0.85;            // how far a robot's middle gets from the corridor's middle, metres
  BODY = 0.70;            // width and length of a robot, metres
  AHEAD = 0.25;           // steps, metres
  ASIDE = 0.12;
  LANE = 0.30;            // both start on one line, up to this far from the corridor's middle
  NEAR = 4.5;             // distance at the start, metres
  FAR = 6.5;
  EPISODES = 6000;
  HIDDEN = 32;
  BATCH = 32;
  MEMORY = 20000;
  WARMUP = 1000;
  SYNC = 500;
  GAMMA = 0.98;
  RATE = 0.0005;          // Adam
  EFFORT = 0.02;          // price of a step to the side; a crash costs 1, a clean pass earns 1
  TESTS = 1000;
  ACTIONS = 3;            // to its own left, straight on, to its own right
  SEEN = 2;
  FIXED_SIDE = 0.95;      // a town keeps a side if its robots pass on it in this share of the test

  TITLE = 'Keep left or keep right?';
  PROBLEM = 'Two people walk towards each other in a narrow corridor. Both keep right: they pass. Both keep left: they pass, too. ' +
    'One keeps right and the other one left: both walk along the same wall and crash. So neither side is better, but they must agree, and nobody can ask.';
  SOLVER = 'Robots have this problem, too. Each town of robots has one small neural network. It learns to pass by trial and error, but only among robots of its own town.';
  SIDE_NAMES: array[-1..1] of string = ('left', 'no fixed side', 'right');

type
  TView = array[0..SEEN - 1] of TNeuralFloat;
  // x[k]: how far robot k stands to its OWN right of the corridor's middle; gap: distance between them along the corridor
  TState = record x: array[0..1] of double; gap: double; end;
  TMemory = record s, n: TView; a: integer; r: TNeuralFloat; done: boolean; end;

var
  Mem: array[0..MEMORY - 1] of TMemory;
  MemCount: integer = 0;
  MemHead: integer = 0;
  Inp, Tgt: TNNetVolume;

function Start(): TState;
var c: double;
begin
  c := (2 * Random - 1) * LANE;             // robot 1 faces the other way: its own right is robot 0's left
  Result.x[0] := c; Result.x[1] := -c;
  Result.gap := NEAR + (FAR - NEAR) * Random;
end;

// What robot k knows, from its own side: its place in the corridor, and how far away the other is. It cannot
// see where across the corridor the other stands, or which way it dodges.
function View(const s: TState; k: integer): TView;
begin
  Result[0] := s.x[k] / WALL;
  Result[1] := s.gap / 3 - 1;
end;

// 0: go on, 1: they passed, -1: crash
function Step(var s: TState; a0, a1: integer): integer;
begin
  s.x[0] := EnsureRange(s.x[0] + (a0 - 1) * ASIDE, -WALL, WALL);
  s.x[1] := EnsureRange(s.x[1] + (a1 - 1) * ASIDE, -WALL, WALL);
  s.gap := s.gap - 2 * AHEAD;
  if (Abs(s.gap) < BODY) and (Abs(s.x[0] + s.x[1]) < BODY) then Exit(-1);
  if s.gap <= -BODY then Exit(1);
  Result := 0;
end;

function Best(NN: TNNet; const v: TView): integer;
var i: integer; o: TNNetVolume;
begin
  for i := 0 to SEEN - 1 do Inp.FData[i] := v[i];
  NN.Compute(Inp);
  o := NN.GetLastLayer.Output; Result := 0;
  for i := 1 to ACTIONS - 1 do if o.FData[i] > o.FData[Result] then Result := i;
end;

function BuildNet(): TNNet;
var i: integer;
begin
  Result := TNNet.Create();
  Result.AddLayer(TNNetInput.Create(1, 1, SEEN));
  Result.AddLayer(TNNetFullConnectReLU.Create(HIDDEN));
  Result.AddLayer(TNNetFullConnectReLU.Create(HIDDEN));
  Result.AddLayer(TNNetFullConnectLinear.Create(1, 1, ACTIONS));
  Result.SetL2Decay(0);
  Result.SetBatchUpdate(True);
  Result.SetLearningRate(RATE, 0);
  for i := 0 to Result.GetLastLayerIdx do Result.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

procedure Remember(const s, n: TView; a: integer; r: double; done: boolean);
begin
  Mem[MemHead].s := s; Mem[MemHead].n := n; Mem[MemHead].a := a; Mem[MemHead].r := r; Mem[MemHead].done := done;
  MemHead := (MemHead + 1) mod MEMORY;
  if MemCount < MEMORY then Inc(MemCount);
end;

procedure Learn(Online, Target: TNNet);
var b, i, a: integer; y: TNeuralFloat; m: ^TMemory;
begin
  Online.ClearDeltas();
  for b := 1 to BATCH do
  begin
    m := @Mem[Random(MemCount)];
    y := m^.r;
    if not m^.done then
    begin
      a := Best(Online, m^.n);
      Best(Target, m^.n);
      y := y + GAMMA * Target.GetLastLayer.Output.FData[a];
    end;
    for i := 0 to SEEN - 1 do Inp.FData[i] := m^.s[i];
    Online.Compute(Inp);
    Tgt.Copy(Online.GetLastLayer.Output);
    Tgt.FData[m^.a] := y;
    Online.Backpropagate(Tgt);
  end;
  Online.MulDeltas(1 / BATCH);
  Online.CalcAdamDelta();
  Online.UpdateWeightsAdam();
end;

// One meeting without random moves. Result: where robot 0 passes, seen from itself (1 right, -1 left, 0 crash).
function Meet(A, B: TNNet; s: TState): integer;
var e, a0, a1: integer;
begin
  repeat
    a0 := Best(A, View(s, 0)); a1 := Best(B, View(s, 1));
    e := Step(s, a0, a1);
  until e <> 0;
  if e < 0 then Exit(0);
  if s.x[0] + s.x[1] > 0 then Result := 1 else Result := -1;
end;

procedure Starts(out T: array of TState);
var i: integer;
begin
  RandSeed := 777000;                       // the same 1,000 starts for every pair
  for i := 0 to High(T) do T[i] := Start();
end;

// Trains one town, alone. Crashes: how often it crashed while it learned.
function Train(Seed: integer; out Crashes: integer): TNNet;
var
  Target: TNNet; ep, steps, e, k: integer; a: array[0..1] of integer;
  s: TState; v: array[0..1] of TView; eps: double;
begin
  RandSeed := 1000 + Seed;
  Result := BuildNet(); Target := BuildNet(); Target.CopyWeights(Result);
  MemCount := 0; MemHead := 0; steps := 0; Crashes := 0;
  for ep := 1 to EPISODES do
  begin
    eps := Max(0.05, 1 - ep / (0.6 * EPISODES));                      // random moves: many at first, then few
    s := Start();
    repeat
      for k := 0 to 1 do
      begin
        v[k] := View(s, k);
        if Random < eps then a[k] := Random(ACTIONS) else a[k] := Best(Result, v[k]);
      end;
      e := Step(s, a[0], a[1]);
      for k := 0 to 1 do Remember(v[k], View(s, k), a[k], e - EFFORT * Ord(a[k] <> 1), e <> 0);
      Inc(steps);
      if MemCount >= WARMUP then Learn(Result, Target);
      if steps mod SYNC = 0 then Target.CopyWeights(Result);
    until e <> 0;
    if e < 0 then Inc(Crashes);
  end;
  Target.Free;
end;

// What corridorview.js needs to play a meeting as Start and Step do.
function JsonRules(): string;
begin
  Result := '{"wall":' + JsonNumber(WALL, 2) + ',"body":' + JsonNumber(BODY, 2) + ',"ahead":' + JsonNumber(AHEAD, 2) + ',"aside":' + JsonNumber(ASIDE, 2) +
    ',"lane":' + JsonNumber(LANE, 2) + ',"near":' + JsonNumber(NEAR, 2) + ',"far":' + JsonNumber(FAR, 2) + '}';
end;

type
  TCount = record crashes, meetings: integer; end;

var
  JsonTowns, JsonRows, JsonRow: string;                 // for the page: the towns, and the crash table
  Towns: array of TNNet; T: array[0..TESTS - 1] of TState;
  Sides: array of integer;                              // the side that a town keeps: 1 right, -1 left, 0 no fixed side
  SameSide, OtherSide: TCount;                          // meetings of different towns that keep the same side, or different sides
  TownCount, FirstSeed, Crashes, FewestAtHome, i, j, k: integer; Passed: array[-1..1] of integer;

function FixedTowns(): integer;
var Side: integer;
begin
  Result := 0;
  for Side in Sides do Inc(Result, Abs(Side));
end;

procedure AddTo(var Count: TCount; Crashes: integer);
begin
  Inc(Count.crashes, Crashes); Inc(Count.meetings, TESTS);
end;

procedure WriteCount(const Name: string; const Count: TCount);
begin
  if Count.meetings > 0 then WriteLn('    ', Name, Count.crashes:6, ' crashes in ', Count.meetings, ' meetings');
end;

// How the meetings at home ended, for the page and the terminal.
function HomeResult(): string;
begin
  if (TownCount = 1) and (FixedTowns() = 0) then Result := 'This time the town did not find a side that works at home.'
  else if FixedTowns() < TownCount then Result := Format('This time %d of %d towns found a side that works at home.', [FixedTowns(), TownCount])
  else if TownCount = 1 then Result := 'The town has found a side that works at home.'
  else Result := 'Every town has found a side that works at home.';
end;

// What follows from the test, for the page and the terminal.
function Conclusion(): string;
var Side: integer;
begin
  Side := IfThen(MaxIntValue(Sides) > 0, 1, -1);
  if TownCount = 1 then Result := 'One town alone cannot show what happens between strangers. Run the program with two towns or more.'
  else if FixedTowns() < 2 then Result := 'This time fewer than two towns found a fixed side, so this run cannot show what happens when two habits meet.'
  else if OtherSide.meetings = 0 then
    Result := Format('This time all towns%s keep %s, so no two habits meet. Nothing in the practice favours a side: other towns can end up keeping %s.',
      [BoolToStr(FixedTowns() = TownCount, '', ' with a fixed side'), SIDE_NAMES[Side], SIDE_NAMES[-Side]])
  else if 2 * OtherSide.crashes > OtherSide.meetings then
    Result := 'A habit that works at home fails in a town with the other habit. ' +
      'A network that practises only with itself can ' + BoolToStr(FewestAtHome = 0, 'be perfect', 'do well') + ' there and still fail with a stranger.'
  else Result := 'This time most robots passed each other, although their towns keep different sides.';
end;

begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  TownCount := Max(1, StrToIntDef(ParamStr(1), 4));
  FirstSeed := StrToIntDef(ParamStr(2), 1);
  WriteLn(TITLE); WriteLn;
  WriteLn('The problem'); Say('  ', PROBLEM); WriteLn;
  WriteLn('The robots'); Say('  ', SOLVER);
  Say('  ', 'A robot knows its own place in the corridor and how far away the other one is, but not on which side the other one walks. ' +
    'Passing earns a reward, a crash brings a fine. Nobody tells a town which side to keep. Right always means the walker''s own right.');
  WriteLn;
  WriteLn('Two robots of the same town meet');
  Say('  ', Format('Each town practises %d meetings, then its robots meet %d times in a test. Each line below appears when a town is ready.', [EPISODES, TESTS]));
  WriteLn;
  WriteLn('             practice   test: both    test: both   test:     the town');
  WriteLn('              crashes   kept right    kept left    crashes   keeps');
  Flush(Output);
  Inp := TNNetVolume.Create(1, 1, SEEN); Tgt := TNNetVolume.Create(1, 1, ACTIONS);
  SetLength(Towns, TownCount); SetLength(Sides, TownCount);
  Starts(T);
  FewestAtHome := TESTS;
  for i := 0 to High(Towns) do
  begin
    Towns[i] := Train(FirstSeed + i, Crashes);
    Passed[-1] := 0; Passed[0] := 0; Passed[1] := 0;
    for k := 0 to TESTS - 1 do Inc(Passed[Meet(Towns[i], Towns[i], T[k])]);
    FewestAtHome := Min(FewestAtHome, Passed[0]);
    Sides[i] := Ord(Passed[1] >= FIXED_SIDE * TESTS) - Ord(Passed[-1] >= FIXED_SIDE * TESTS);
    WriteLn('    town ', i + 1, '':3 - Length(IntToStr(i + 1)), Crashes:9, Passed[1]:13, Passed[-1]:13, Passed[0]:11, '   ', SIDE_NAMES[Sides[i]]);
    Flush(Output);
    AddItem(JsonTowns, Format('{"learningCrashes":%d,"side":%d,"net":%s}', [Crashes, Sides[i], JsonNet(Towns[i])]));
  end;
  WriteLn;
  Say('  ', HomeResult());
  if FixedTowns() < TownCount then Say('  ', Format('A town keeps a side if its robots pass on it in at least %.0f %% of the test.', [100 * FIXED_SIDE]));
  WriteLn;
  if TownCount > 1 then
  begin
    WriteLn('Two robots of different towns meet');
    Say('  ', Format('Each pair of towns meets %d times. The table counts the crashes: 0 is best.', [TESTS]));
    WriteLn;
    Write('':12);
    for j := 0 to High(Towns) do Write('town ' + IntToStr(j + 1):10);
    WriteLn;
  end;
  SameSide := Default(TCount); OtherSide := Default(TCount);
  for i := 0 to High(Towns) do
  begin
    if TownCount > 1 then Write('    town ', i + 1, '':3 - Length(IntToStr(i + 1)));
    JsonRow := '';
    for j := 0 to High(Towns) do
    begin
      Crashes := 0;
      for k := 0 to TESTS - 1 do Inc(Crashes, Ord(Meet(Towns[i], Towns[j], T[k]) = 0));
      if i <> j then Write(Crashes:10) else if TownCount > 1 then Write('-':10);
      AddItem(JsonRow, IntToStr(Crashes));
      if (i <> j) and (Sides[i] * Sides[j] > 0) then AddTo(SameSide, Crashes);
      if Sides[i] * Sides[j] < 0 then AddTo(OtherSide, Crashes);
    end;
    AddItem(JsonRows, '[' + JsonRow + ']');
    if TownCount > 1 then WriteLn;
  end;
  if TownCount > 1 then WriteLn;
  WriteCount('Both towns keep the same side:  ', SameSide);
  WriteCount('The towns keep different sides: ', OtherSide);
  if SameSide.meetings + OtherSide.meetings > 0 then
  begin
    if FixedTowns() < TownCount then Say('    ', 'Towns with no fixed side are left out here.');
    WriteLn;
  end;
  WriteLn('What follows'); Say('  ', Conclusion()); WriteLn;
  for i := 0 to High(Towns) do Towns[i].Free;
  Tgt.Free; Inp.Free;
  SavePage('ConventionsBySelfPlay.html', PageText(TITLE, 'corridorView', Format('{"title":%s,"problem":%s,"solver":%s,"home":%s,"conclusion":%s,' +
    '"lessons":%d,"tests":%d,"rules":%s,"towns":[%s],"crashes":[%s]}',
    [JsonText(TITLE), JsonText(PROBLEM), JsonText(SOLVER), JsonText(HomeResult()), JsonText(Conclusion()), EPISODES, TESTS, JsonRules(), JsonTowns, JsonRows]), 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
