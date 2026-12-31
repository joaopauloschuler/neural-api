program SpinningPlatesTriage;
(*
SpinningPlatesTriage: twelve plates spin on poles. A plate that nobody touches falls after about 6 seconds, but one juggler needs
almost 7 seconds to spin all twelve once, so he cannot save them all. The orange juggler always runs to the plate that wobbles
most, and keeps two or three. A small neural network leads the blue juggler: it learns by trial and error to let some plates fall,
and he keeps about six. Two simple rules without a network that also let plates fall keep almost five.

The network (109 weights) gives every plate a score, and the juggler goes to the highest. No gradient goes through such a choice, so
an evolution strategy trains it: small random changes of all weights, each tried forwards and backwards on the same games; the
weights then move towards the changes that did better. A TNNet serves as a vector here: CopyWeights and MulAddWeights are all that
the strategy needs.

Usage: SpinningPlatesTriage [SEED [GENERATIONS]]      (1 and 150)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
{$R plateview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, neuralthread, examplepage, examplenet;

const
  TITLE = 'How can one juggler keep as many plates spinning as possible?';
  // The two times follow from the constants below: SecondsLeft(FRESH, CALM), and twelve spins with the way along the row
  PROBLEM = 'Twelve plates spin on poles. A plate that nobody touches falls after about 6 seconds, but one juggler needs almost 7 seconds to walk along the row ' +
    'and spin all twelve once. So he cannot save them all.';
  PLATES = 12; GAP = 0.25;                       // the poles stand in a row, 25 cm apart
  HZ = 20; SECONDS = 60;                         // steps a second, and a game
  // A plate: turns a second, and degrees that it leans
  FRESH = 3.0; FRICTION = 0.45;                  // just spun; lost every second
  CRITICAL = 1.5; GROWTH = 2.7;                  // below this spin the wobble grows, for a plate at rest by this part every second
  CALM = 2.5; FALL = 35.0;                       // every plate leans a little; here it falls
  // The juggler
  SPIN_STEPS = 6; SPEED = 0.9;                   // 0.3 s to spin a plate up again; m/s on the way to the next one
  // The evolution strategy
  INPUTS = 7; HIDDEN = 12;
  PAIRS = 40; CLASS_SIZE = 16;                   // changes in a generation, and games on which each is tried
  SIGMA = 0.10; RATE = 1;
  GAMES = 300;                                   // new ones, for the test

type
  TTable = record
    Spin, Lean: array[0..PLATES - 1] of double;            // a plate that leans by FALL or more has fallen
    Hand, LastWay: double;                                 // m along the row; the direction of the last trip, -1 or 1
    Target, Busy, First: integer;                          // the plate he goes to or spins (-1: none); steps left to spin it; where plFive starts
    Dice: longword;                                        // every game has its own, so all jugglers meet the same luck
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

// All twelve turn, some faster, some slower, and none wobbles yet. The juggler has just spun one of them.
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

// The plate that the juggler goes to next: the one with the highest score. The network scores all of them with one Compute().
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
  else begin T.Hand := T.Target * GAP; T.Busy := SPIN_STEPS; end;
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

// Returns how many plates still spin at the end, on average
function Test(const Name: string; Player: TPlayer; Net: TNNet): double;
var g: integer; T: TTable;
begin
  RandSeed := 1; Result := 0;
  for g := 1 to GAMES do
  begin
    NewGame(T, 100000 + 7919 * g); Play(T, Player, Net, SECONDS); Result := Result + Standing(T) / GAMES;
  end;
  WriteLn(Format('    %-62s %4.1f', [Name, Result]));
end;

// One game of both jugglers from the same start: which plates still spin, every ten seconds
procedure ShowGame(Net: TNNet);
var Orange, Blue: TTable; k, Early: integer;
  function Row(const T: TTable): string;
  var i: integer;
  begin Result := ''; for i := 0 to PLATES - 1 do if T.Lean[i] < FALL then Result := Result + ' O' else Result := Result + ' .'; end;
begin
  WriteLn('One more game, as an example: both jugglers start with the same plates');
  WriteLn('  O the plate spins    . the plate has fallen');
  WriteLn;
  WriteLn('  seconds     the orange juggler         the blue juggler');
  NewGame(Orange, 1000); NewGame(Blue, 1000); Early := PLATES;
  for k := 0 to 6 do
  begin
    if k > 0 then begin Play(Orange, plWobbly, nil, 10); Play(Blue, plNetwork, Net, 10); end;
    if k = 1 then Early := Standing(Blue);
    WriteLn(10 * k:9, '    ', Row(Orange), '   ', Row(Blue));
  end;
  WriteLn;
  if (Standing(Blue) = Early) and (Early < PLATES) and (Early > Standing(Orange)) then
    Say('  ', Format('The orange juggler tries to save every plate, and keeps %d. The blue juggler loses %d in the first 10 seconds, and keeps the other %d.',
      [Standing(Orange), PLATES - Early, Early]))
  else Say('  ', Format('In this one game the orange juggler keeps %d, and the blue juggler keeps %d.', [Standing(Orange), Standing(Blue)]));
end;

// What the test shows, for the terminal and the page. The results of the simple rules do not depend on the practice.
function LessonText(Wobbly, Five, Network: double): string;
begin
  Result := Format('On average, the juggler who tries to save every plate keeps %.1f of %d. A simple rule lets seven plates fall, looks after five neighbouring ones, and keeps %.1f. ',
    [Wobbly, PLATES, Five]);
  if Network <= Five then Result := Result + Format('This time the network did not find a better way: it keeps %.1f.', [Network])
  else if Five - Wobbly > (Network - Wobbly) / 2 then
    Result := Result + Format('So most of the gain comes from letting plates fall, not from the network. The network keeps a little more, %.1f, and nobody told it to let plates fall.', [Network])
  else Result := Result + Format('The network keeps %.1f, and nobody told it to let plates fall.', [Network]);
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

procedure PrintProblem();
begin
  WriteLn(TITLE);
  WriteLn;
  WriteLn('The problem');
  Say('  ', PROBLEM + ' Which plate should he go to next?');
  WriteLn;
  WriteLn('The two jugglers');
  Say('  ', 'The orange juggler always runs to the plate that wobbles most.');
  Say('  ', 'The blue juggler is led by a small neural network. It sees how fast each plate spins, how much it wobbles, how far away it is and what spins near it. ' +
    'It gives each plate a score, and he goes to the highest.');
  WriteLn;
  WriteLn('The practice of the network (up to about five minutes)');
  Say('  ', 'It learns by trial and error: small random changes make new versions, and it moves towards those that keep more plates. Nobody tells it to let plates fall.');
end;

procedure Run(Seed, Generations: integer);
var Training: TTraining; Untrained: TNNet; g: integer; Rules, Lesson: string; Wobbly, Five, Trained: double;
begin
  PrintProblem();
  RandSeed := Seed; Training := TTraining.Create(); Untrained := NewNet(); Untrained.CopyWeights(Training.Best);
  Write(Format('  %.0n games of one minute ', [1.0 * Generations * 2 * PAIRS * CLASS_SIZE]));
  RandSeed := Seed;                              // again, so that any number of cores gets the same games
  for g := 0 to Generations - 1 do
  begin
    Training.Generation(RATE * Min(1, 2 * (1 - g / Generations)));
    if (g + 1) mod Max(1, Generations div 10) = 0 then Write('.');
  end;
  WriteLn(' done.');
  WriteLn;
  WriteLn(Format('The test: %d new games of one minute', [GAMES]));
  WriteLn(Format('  How many of the %d plates still spin at the end? (average; more is better)', [PLATES]));
  WriteLn;
  WriteLn('  The juggler goes to ...');
  Rules := '';
  AddItem(Rules, JsonNumber(Test('any plate, by chance', plRandom, nil), 4));
  Wobbly := Test('the plate that wobbles most (the orange juggler)', plWobbly, nil); AddItem(Rules, JsonNumber(Wobbly, 4));
  AddItem(Rules, JsonNumber(Test('the plate that falls soonest, but he prefers near ones', plSoonestAndNear, nil), 4));
  Five := Test('five neighbouring plates only, and lets the others fall', plFive, nil); AddItem(Rules, JsonNumber(Five, 4));
  Test('the plate that the network chose before its practice', plNetwork, Untrained);
  Trained := Test('the plate that the network chooses now (the blue juggler)', plNetwork, Training.Best);
  WriteLn;
  ShowGame(Training.Best);
  Lesson := LessonText(Wobbly, Five, Trained);
  WriteLn;
  WriteLn(Format('What follows from the %d games', [GAMES]));
  Say('  ', Lesson);
  WriteLn;
  WriteLn('Now take the place of the orange juggler. How many plates do you keep?');
  SavePage('SpinningPlatesTriage.html', PageText(TITLE, 'plateView', Format('{"title":%s,"problem":%s,"lesson":%s,"net":%s,"games":%d,"rules":[%s],"network":%s}',
    [JsonText(TITLE), JsonText(PROBLEM), JsonText(Lesson), JsonPlateNet(Training.Best), GAMES, Rules, JsonNumber(Trained, 4)]), 'exampleNet'));
  Untrained.Free; Training.Free;
end;

begin
  DefaultFormatSettings.DecimalSeparator := '.'; DefaultFormatSettings.ThousandSeparator := ',';
  Run(StrToIntDef(ParamStr(1), 1), StrToIntDef(ParamStr(2), 150));
  Write('Press ENTER to quit'); ReadLn;
end.
