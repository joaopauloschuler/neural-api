program SpinningPlatesTriage;
(*
SpinningPlatesTriage: twelve plates spin on poles, and one pair of hands cannot keep them all. Whoever always runs to the plate
that wobbles most ends with two or three. A network of 109 weights learns to give some plates up, and keeps the others spinning.

The network is a scheduling rule: it gives every plate a score, and the hands go to the highest. No gradient goes through such a
choice, so an evolution strategy trains it: small random changes of all weights, each tried forwards and backwards on the same
games; the weights then move towards the changes that did better. A TNNet serves as a vector here: CopyWeights and
MulAddWeights are all that the strategy needs.

Usage: SpinningPlatesTriage [SEED [GENERATIONS]]      (1 and 150)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
{$R plateview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, neuralthread, examplepage, examplenet;

const
  PLATES = 12; GAP = 0.25;                       // the poles stand in a row, 25 cm apart
  HZ = 20; SECONDS = 60;                         // steps a second, and a game
  // A plate: turns a second, and degrees that it leans
  FRESH = 3.0; FRICTION = 0.45;                  // just spun; lost every second
  CRITICAL = 1.5; GROWTH = 2.7;                  // below this spin the wobble grows, for a plate at rest by this part every second
  CALM = 2.5; FALL = 35.0;                       // every plate leans a little; here it falls
  // The hands
  SPIN_STEPS = 6; SPEED = 0.9;                   // 0.3 s to spin a plate up again; m/s on the way to the next one
  // The evolution strategy
  INPUTS = 7; HIDDEN = 12;
  PAIRS = 40; CLASS_SIZE = 16;                   // changes in a generation, and games on which each is tried
  SIGMA = 0.10; RATE = 1;
  GAMES = 300;                                   // new ones, for the test

type
  TTable = record
    Spin, Lean: array[0..PLATES - 1] of double;            // a plate that leans by FALL or more has fallen
    Touched: array[0..PLATES - 1] of boolean;
    Hand, LastWay: double;                                 // m along the row; the direction of the last trip, -1 or 1
    Target, Busy, First: integer;                          // the plate they go to or spin (-1: none); steps left to spin it; where plFive starts
    Dice: longword;                                        // every game has its own, so all players meet the same luck
  end;
  TPlayer = (plRandom, plWobbly, plSoonestAndNear, plFive, plNetwork);

  TTraining = class
    Best: TNNet; Changes: array[0..PAIRS - 1] of TNNet; Copies: array of TNNet; Threads: TNeuralThreadList;
    Start: array[0..CLASS_SIZE - 1] of TTable; Score: array[0..2 * PAIRS - 1] of double;
    constructor Create();
    destructor Destroy(); override;
    procedure Work(Index, ThreadNum: integer);
    procedure Generation(LearningRate: double);
  end;

// ---- the plates ---------------------------------------------------------------------------------------------------

function Roll(var Dice: longword): double;       // 0 to 1
begin
  Dice := Dice xor (Dice shl 13); Dice := Dice xor (Dice shr 17); Dice := Dice xor (Dice shl 5);
  Result := Dice / 4294967296.0;
end;

procedure Slow(var Spin, Lean: double); inline;  // one step of a plate that nobody touches
begin
  Spin := Max(0, Spin - FRICTION / HZ);
  Lean := Max(CALM, Lean * (1 + GROWTH * (1 - Spin / CRITICAL) / HZ));
end;

function SecondsLeft(Spin, Lean: double): double;
begin
  Result := 0;
  while Lean < FALL do begin Slow(Spin, Lean); Result := Result + 1 / HZ; end;
end;

function Way(const T: TTable; i: integer): double; inline;           // in seconds
begin
  Result := Abs(i * GAP - T.Hand) / SPEED;
end;

function Standing(const T: TTable): integer;
var i: integer;
begin
  Result := 0; for i := 0 to PLATES - 1 do Inc(Result, Ord(T.Lean[i] < FALL));
end;

// All twelve turn, some faster, some slower, and none wobbles yet. The hands have just spun one of them.
procedure NewGame(out T: TTable; Dice: longword);
var i, k: integer; Sum, Most: double;
begin
  FillChar(T, SizeOf(T), 0); T.Dice := Dice; T.Target := -1; T.LastWay := 1; Most := 0;
  for i := 0 to PLATES - 1 do begin T.Spin[i] := CRITICAL + 0.2 + (FRESH - CRITICAL - 0.2) * Roll(T.Dice); T.Lean[i] := CALM; end;
  i := Trunc(PLATES * Roll(T.Dice)); T.Spin[i] := FRESH; T.Hand := i * GAP;
  for i := 0 to PLATES - 5 do
  begin
    Sum := 0; for k := i to i + 4 do Sum := Sum + SecondsLeft(T.Spin[k], T.Lean[k]);
    if Sum > Most then begin Most := Sum; T.First := i; end;
  end;
end;

// The plate that the hands go to next: the one with the highest score. The network scores all of them with one Compute().
function Choose(const T: TTable; Player: TPlayer; Net: TNNet): integer;
var i, j, Up: integer; Score, Best, Near, Fast, N: double; Seen: TNNetVolume;
begin
  if Player = plNetwork then
  begin
    Seen := TNNetVolume.Create(PLATES, 1, INPUTS); Up := Standing(T);
    for i := 0 to PLATES - 1 do
    begin
      Near := 0; Fast := 0;
      for j := 0 to PLATES - 1 do if (j <> i) and (T.Lean[j] < FALL) then begin N := Exp(-4 * Sqr((i - j) * GAP)); Near := Near + N; Fast := Fast + N * T.Spin[j]; end;
      Seen[i, 0, 0] := T.Spin[i] - CRITICAL;                         // how fast it spins
      Seen[i, 0, 1] := Ln(T.Lean[i] / CALM) - 1;                     // how much it wobbles
      Seen[i, 0, 2] := 2 * Way(T, i) - 1;                            // how far it is
      Seen[i, 0, 3] := Sign(i * GAP - T.Hand) * T.LastWay;           // straight on or back
      Seen[i, 0, 4] := Near / 2 - 1;                                 // how many stand close to it
      Seen[i, 0, 5] := Fast / (Near + 0.1) - CRITICAL;               // and how fast these spin
      Seen[i, 0, 6] := Up / 6 - 1;                                   // how many stand at all
    end;
    Net.Compute(Seen); Seen.Free;
  end;
  Result := -1; Best := 0;
  for i := 0 to PLATES - 1 do if T.Lean[i] < FALL then
  begin
    case Player of
      plRandom: Score := Random;
      plWobbly: Score := 100 * T.Lean[i] - T.Spin[i];                // while none wobbles: the slowest. It is also the soonest to fall
      plSoonestAndNear: Score := -SecondsLeft(T.Spin[i], T.Lean[i]) - 2 * Way(T, i);
      plFive: Score := -SecondsLeft(T.Spin[i], T.Lean[i]) - 100 * Ord((i < T.First) or (i > T.First + 4));
      else Score := Net.GetLastLayer().Output.FData[i];
    end;
    if (Result < 0) or (Score > Best) then begin Best := Score; Result := i; end;
  end;
end;

procedure Step(var T: TTable; Player: TPlayer; Net: TNNet);
var i: integer; Path: double;
begin
  for i := 0 to PLATES - 1 do if (T.Lean[i] < FALL) and not ((T.Busy > 0) and (T.Target = i)) then
  begin
    Slow(T.Spin[i], T.Lean[i]);
    if (T.Lean[i] >= FALL) and (T.Target = i) then T.Target := -1;
  end;
  if T.Busy > 0 then
  begin
    Dec(T.Busy); if T.Busy > 0 then Exit;
    T.Spin[T.Target] := FRESH * (0.85 + 0.3 * Roll(T.Dice)); T.Lean[T.Target] := CALM; T.Target := -1;
  end;
  if T.Target < 0 then T.Target := Choose(T, Player, Net);
  if T.Target < 0 then Exit;
  Path := T.Target * GAP - T.Hand; if Path <> 0 then T.LastWay := Sign(Path);
  if Abs(Path) > SPEED / HZ then T.Hand := T.Hand + Sign(Path) * SPEED / HZ
  else begin T.Hand := T.Target * GAP; T.Busy := SPIN_STEPS; T.Touched[T.Target] := true; end;
end;

// Plays on for some seconds. Returns how many plates stood, on average.
function Play(var T: TTable; Player: TPlayer; Net: TNNet; Long: integer): double;
var s, Sum: integer;
begin
  Sum := 0; for s := 1 to Long * HZ do begin Step(T, Player, Net); Inc(Sum, Standing(T)); end;
  Result := Sum / (Long * HZ);
end;

// ---- the evolution strategy ---------------------------------------------------------------------------------------

// The twelve plates are a row of twelve points, and the layers are 1x1 convolutions: the same small network for every plate
function NewNet(): TNNet;
begin
  Result := TNNet.Create();
  Result.AddLayer([TNNetInput.Create(PLATES, 1, INPUTS), TNNetConvolution.Create(HIDDEN, 1, 0, 1), TNNetConvolutionLinear.Create(1, 1, 0, 1)]);
end;

constructor TTraining.Create();
var k: integer;
begin
  inherited Create();
  Threads := TNeuralThreadList.Create(NeuralDefaultThreadCount()); SetLength(Copies, Threads.Count);
  Best := NewNet(); for k := 0 to High(Copies) do Copies[k] := NewNet(); for k := 0 to PAIRS - 1 do Changes[k] := NewNet();
end;

destructor TTraining.Destroy();
var k: integer;
begin
  for k := 0 to High(Copies) do Copies[k].Free; for k := 0 to PAIRS - 1 do Changes[k].Free;
  Best.Free; Threads.Free;
  inherited Destroy();
end;

procedure TTraining.Work(Index, ThreadNum: integer);
var k, g: integer; T: TTable;
begin
  k := Index;
  while k < 2 * PAIRS do
  begin
    Copies[Index].CopyWeights(Best); Copies[Index].MulAddWeights(IfThen(Odd(k), -SIGMA, SIGMA), Changes[k div 2]);
    Score[k] := 0;                               // the only reward: every standing plate pays, all the time
    for g := 0 to CLASS_SIZE - 1 do begin T := Start[g]; Score[k] := Score[k] + Play(T, plNetwork, Copies[Index], SECONDS) / CLASS_SIZE; end;
    Inc(k, ThreadNum);
  end;
end;

procedure TTraining.Generation(LearningRate: double);
var k, l, n, j, Rank: integer; Pull: array[0..PAIRS - 1] of double;
begin
  for k := 0 to CLASS_SIZE - 1 do NewGame(Start[k], 1 + Random($7FFFFFFE));
  for k := 0 to PAIRS - 1 do for l := 1 to 2 do for n := 0 to Changes[k].Layers[l].Neurons.Count - 1 do with Changes[k].Layers[l].Neurons[n] do
    begin InitGaussian(1); BiasWeight := RandG(0, 1); end;
  Threads.StartProc(@Work);
  for k := 0 to PAIRS - 1 do                     // only the ranks count, so that a lucky or a hopeless try does not decide alone
  begin
    Rank := 0; for j := 0 to 2 * PAIRS - 1 do Inc(Rank, Ord(Score[j] < Score[2 * k]) - Ord(Score[j] < Score[2 * k + 1]));
    Pull[k] := Rank / (2 * PAIRS);
  end;
  for k := 0 to PAIRS - 1 do Best.MulAddWeights(LearningRate * Pull[k] / PAIRS, Changes[k]);
end;

// ---- the test -----------------------------------------------------------------------------------------------------

// Returns how many plates stand at the end, on average
function Test(const Name: string; Player: TPlayer; Net: TNNet): double;
var g, i: integer; T: TTable; Up, Never: double;
begin
  RandSeed := 1; Up := 0; Never := 0;
  for g := 1 to GAMES do
  begin
    NewGame(T, 100000 + 7919 * g); Play(T, Player, Net, SECONDS); Up := Up + Standing(T) / GAMES;
    for i := 0 to PLATES - 1 do Never := Never + Ord(not T.Touched[i]) / GAMES;
  end;
  WriteLn(Name:48, Up:10:1, Never:16:1);
  Result := Up;
end;

// The same start, twice: which plates stand, every ten seconds
procedure ShowGame(Net: TNNet);
var A, B: TTable; k: integer;
  function Row(const T: TTable): string;
  var i: integer;
  begin Result := ''; for i := 0 to PLATES - 1 do if T.Lean[i] < FALL then Result := Result + ' O' else Result := Result + ' .'; end;
begin
  WriteLn('seconds     to the one that wobbles most     the trained network');
  NewGame(A, 1000); NewGame(B, 1000);
  for k := 0 to 6 do
  begin
    WriteLn(10 * k:7, Row(A):28, Row(B):33); Play(A, plWobbly, nil, 10); Play(B, plNetwork, Net, 10);
  end;
end;

// ---- the page -----------------------------------------------------------------------------------------------------

// The network for one plate, as examplenet.js runs it: a 1x1 convolution is a full connection at every point
function JsonPlateNet(Net: TNNet): string;
var OnePlate: TNNet; l, n: integer;
begin
  OnePlate := TNNet.Create();
  OnePlate.AddLayer([TNNetInput.Create(1, 1, INPUTS), TNNetFullConnect.Create(HIDDEN), TNNetFullConnectLinear.Create(1)]);
  for l := 1 to 2 do for n := 0 to OnePlate.Layers[l].Neurons.Count - 1 do
  begin
    OnePlate.Layers[l].Neurons[n].Weights.Copy(Net.Layers[l].Neurons[n].Weights);
    OnePlate.Layers[l].Neurons[n].BiasWeight := Net.Layers[l].Neurons[n].BiasWeight;
  end;
  Result := JsonNet(OnePlate);
  OnePlate.Free;
end;

procedure Run(Seed, Generations: integer);
var Training: TTraining; Untrained: TNNet; g: integer; T0: QWord; Rules: string; Up: double;
begin
  RandSeed := Seed; Training := TTraining.Create(); Untrained := NewNet(); Untrained.CopyWeights(Training.Best);
  RandSeed := Seed; T0 := GetTickCount64();      // again, so that any number of cores gets the same games
  for g := 0 to Generations - 1 do Training.Generation(RATE * Min(1, 2 * (1 - g / Generations)));
  WriteLn(Format('practised in %d games, %d s'#10, [Generations * 2 * PAIRS * CLASS_SIZE, (GetTickCount64() - T0) div 1000]));
  WriteLn('Mean of ', GAMES, ' new games', '':28, 'stand at 60 s   never touched');
  Rules := '';
  AddItem(Rules, JsonNumber(Test('random', plRandom, nil), 4));
  AddItem(Rules, JsonNumber(Test('to the one that wobbles most', plWobbly, nil), 4));
  AddItem(Rules, JsonNumber(Test('soonest to fall, a second of way counts double', plSoonestAndNear, nil), 4));
  AddItem(Rules, JsonNumber(Test('five neighbours only, soonest to fall first', plFive, nil), 4));
  Test('untrained network', plNetwork, Untrained);
  Up := Test('trained network', plNetwork, Training.Best);
  WriteLn; ShowGame(Training.Best);
  SavePage('SpinningPlatesTriage.html', PageText('Keep the plates spinning', 'plateView', Format('{"net":%s,"games":%d,"rules":[%s],"network":%s}',
    [JsonPlateNet(Training.Best), GAMES, Rules, JsonNumber(Up, 4)]), 'exampleNet'));
  Untrained.Free; Training.Free;
end;

begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Run(StrToIntDef(ParamStr(1), 1), StrToIntDef(ParamStr(2), 150));
  Write('Press ENTER to quit'); ReadLn;
end.
