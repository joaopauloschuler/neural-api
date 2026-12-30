program ConventionsBySelfPlay;
(*
ConventionsBySelfPlay: towns of robots learn to pass each other in a narrow corridor, each town alone, by trial and
error; then robots of different towns meet. Deep Q-learning as in examples/DeepQLearning, with double Q-learning and
self-play: both robots of a town run the same network, and each sees the corridor from its own side.

Every town works out a side to pass on, and nothing in the rules favours one. Strangers crash when their sides differ.

The page: the program writes ConventionsBySelfPlay.html. There the visitor meets the towns, and their networks run in the browser.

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

var
  JsonTowns, JsonRows, JsonRow: string;                 // for the page: the towns, and the crash table
  Towns: array of TNNet; T: array[0..TESTS - 1] of TState;
  TownCount, FirstSeed, Crashes, i, j, k: integer; Passed: array[-1..1] of integer;
begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  TownCount := Max(1, StrToIntDef(ParamStr(1), 4));
  FirstSeed := StrToIntDef(ParamStr(2), 1);
  Inp := TNNetVolume.Create(1, 1, SEEN); Tgt := TNNetVolume.Create(1, 1, ACTIONS);
  SetLength(Towns, TownCount);
  Starts(T);
  WriteLn('Every town learns alone from ', EPISODES, ' meetings, then passes itself on ', TESTS, ' new starts.');
  for i := 0 to High(Towns) do
  begin
    Towns[i] := Train(FirstSeed + i, Crashes);
    Passed[-1] := 0; Passed[0] := 0; Passed[1] := 0;
    for k := 0 to TESTS - 1 do Inc(Passed[Meet(Towns[i], Towns[i], T[k])]);
    WriteLn('town ', FirstSeed + i:3, ': ', Crashes:5, ' crashes while learning; now keeps right ', Passed[1]:4, ', keeps left ', Passed[-1]:4, ', crashes ', Passed[0]:4);
    Flush(Output);
    AddItem(JsonTowns, Format('{"learningCrashes":%d,"right":%d,"left":%d,"net":%s}', [Crashes, Passed[1], Passed[-1], JsonNet(Towns[i])]));
  end;
  WriteLn;
  WriteLn('Crashes in ', TESTS, ' meetings, town against town:');
  Write('        ');
  for j := 0 to High(Towns) do Write(FirstSeed + j:6);
  WriteLn;
  for i := 0 to High(Towns) do
  begin
    Write('town ', FirstSeed + i:3);
    JsonRow := '';
    for j := 0 to High(Towns) do
    begin
      Crashes := 0;
      for k := 0 to TESTS - 1 do Inc(Crashes, Ord(Meet(Towns[i], Towns[j], T[k]) = 0));
      Write(Crashes:6);
      AddItem(JsonRow, IntToStr(Crashes));
    end;
    AddItem(JsonRows, '[' + JsonRow + ']');
    WriteLn;
  end;
  for i := 0 to High(Towns) do Towns[i].Free;
  Tgt.Free; Inp.Free;
  SavePage('ConventionsBySelfPlay.html', PageText('Left or right?', 'corridorView', Format('{"lessons":%d,"tests":%d,"rules":%s,"towns":[%s],"crashes":[%s]}',
    [EPISODES, TESTS, JsonRules(), JsonTowns, JsonRows]), 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
