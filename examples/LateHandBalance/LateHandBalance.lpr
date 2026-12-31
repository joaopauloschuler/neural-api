program LateHandBalance;
(*
LateHandBalance: which is easier to balance on a fingertip, a pencil or a tree?

A pencil falls before the hand can follow. Here two simulated people try it, and try longer rods, too. The green person sees the rod almost at once and
holds all of them. The orange person sees it 0.4 s late: the pencil always falls, the tree stays up, because a long rod falls slowly.

Each person is a small neural network. They differ only in the delay (LATE and QUICK below). One attempt to keep a rod up is a TRide.

- The rod: thin, uniform, on a hand that moves sideways. The true equation of motion for any lean; its weight cancels out:
  Lean" = 3 / (2 Length) * (g * Sin(Lean) + (Wind - HandPush) * Cos(Lean))
- The hand: limits on push (acceleration), speed and reach, the same for every rod.
- The network: 9 numbers -> 16 tanh units -> 1 tanh unit, the push; 177 weights. It sees lean, turning speed, hand and hand speed as they were
  DELAY seconds ago. It knows its own pushes since then (in four averages) and the length of the rod.
- The training: evolution (sep-CMA-ES). Copies of the network with slightly changed weights make the same attempts; the better half is blended.

It writes the page LateHandBalance.html, where the visitor gives both people rods of all lengths. handview.js and handview.css draw it.
After a change to one of them, run this and build again with lazbuild -B or fpc -B:  fpcres -of res -o handview.res handview.rc

Usage: LateHandBalance [SEED [ROUNDS]]      (1 200)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
{$R handview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, StrUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  // The world: metres, seconds, radians.
  GRAVITY = 9.81;
  MAX_PUSH = 5.0;                  // m/s2
  MAX_SPEED = 0.8;
  REACH = 1.5;                     // to each side
  WINDY = 0.05;                    // gusts, one standard deviation, m/s2
  GUST_TIME = 0.5;                 // seconds a gust lasts
  START_LEAN = 3 * Pi / 180;       // rides start up to this far off
  LOST = 45 * Pi / 180;            // further over and it has slipped off the finger
  TICK = 0.02;                     // one decision
  SUBSTEPS = 4;                    // steps of the physics in it
  LATE = 20; QUICK = 3;            // delays in ticks: 0.40 s for the orange person, 0.06 s for the green one

  INPUTS = 9; HIDDEN = 16;
  WEIGHTS = (INPUTS + 1) * HIDDEN + HIDDEN + 1;
  MEMORY = 32;                     // ticks a ride remembers
  RIDES = 12;                      // rides at the same time, for one copy of the network
  COPIES = 32; BETTER = COPIES div 2;
  TRAINING_RIDE = 20.0; TEST_RIDE = 60.0;
  TESTS = 20 * RIDES;
  PRACTISED: array[0..5] of double = (0.18, 0.5, 1.2, 2.5, 5, 15);
  TESTED: array[0..8] of double = (0.18, 0.3, 0.5, 0.85, 1.2, 1.5, 2.5, 5, 15);
  NAMES: array[0..8] of string = ('pencil', 'ruler', 'branch', 'walking stick', 'broom', 'hiking staff', 'javelin', 'vaulting pole', 'tree');
  PRINTED = [0, 2, 3, 4, 7, 8];    // the rods in the printed table; the page shows all
  PENCIL = 0; TREE = High(TESTED);
  HELD_SHARE = 0.9;                // of the attempts in the test, to say that somebody can hold a rod
  TITLE = 'Which is easier to balance: a pencil or a tree?';
  PROBLEM = 'A pencil on your fingertip falls almost at once. You see it tip, but your hand needs time to follow, and then it is too late. ' +
    'Is a longer rod easier to balance, or harder?';
  CHECK_SEED = 800000000; TEST_SEED = 900000000;

type
  TGenome = record W: array[0..WEIGHTS - 1] of single; end;
  THeldCounts = array[0..High(TESTED)] of integer;      // rides that stayed up, for each tested length
  TMoment = record Lean, Turn, X, V: double; end;

  // One ride, with its own random numbers, so that every copy meets the same start and the same gusts.
  TRide = object
    Length, Wind: double;
    Now: TMoment;
    Seen: array[0..MEMORY - 1] of TMoment;     // what was, by tick
    Pushed: array[0..MEMORY - 1] of double;
    Ticks: integer;
    Down: boolean;
    Luck: QWord;
    function Dice(): double;
    function Gauss(): double;
    procedure Start(Seed: QWord; ALength: double);
    procedure Step(Push: double);
    function Before(Ago: integer): double;     // the push so many ticks ago
    function Time(): double;
  end;

  // One network for all rides at once: every ride is two pixels, as it is and in the mirror, and the layers are 1x1 convolutions. Left and right
  // are the same to it: its push is half the difference of the two pixels.
  TBalancer = class
  private
    FNet: TNNet;
    FIn: TNNetVolume;
  public
    Delay: integer;
    Ride: array[0..RIDES - 1] of TRide;
    Push: array[0..RIDES - 1] of double;
    constructor Create();
    destructor Destroy(); override;
    procedure Load(const G: TGenome);
    procedure Think();
    function Score(const G: TGenome; Seed: QWord): double;
    function Held(Length, Seconds: double; Seed: QWord; Count: integer): integer;
    function Evolve(Seed, Rounds: integer): TGenome;
  end;

function TRide.Dice(): double;
begin
  {$PUSH}{$Q-}{$R-}
  Luck := Luck xor (Luck shl 13); Luck := Luck xor (Luck shr 7); Luck := Luck xor (Luck shl 17);
  {$POP}
  Result := (Luck shr 12) / 4503599627370496.0;
end;

function TRide.Gauss(): double;
begin
  Result := Sqrt(-2 * Ln(1 - Dice())) * Cos(2 * Pi * Dice());
end;

// Somebody else holds the rod still at its first lean, the network looks at it, then it is let go.
procedure TRide.Start(Seed: QWord; ALength: double);
var i: integer;
begin
  {$PUSH}{$Q-}{$R-} Luck := Seed * QWord($9E3779B97F4A7C15) + 88172645463325252; {$POP}
  for i := 1 to 20 do Dice();
  Length := ALength; Ticks := 0; Down := false;
  Now.Lean := START_LEAN * (2 * Dice() - 1); Now.Turn := 0; Now.X := 0; Now.V := 0;
  Wind := WINDY * Gauss();
  for i := 0 to MEMORY - 1 do begin Seen[i] := Now; Pushed[i] := 0; end;
end;

procedure TRide.Step(Push: double);
var i: integer; h, speed, place, keep: double;
begin
  Pushed[Ticks mod MEMORY] := Push;
  h := TICK / SUBSTEPS;
  for i := 1 to SUBSTEPS do with Now do
  begin
    speed := EnsureRange(V + h * MAX_PUSH * Push, -MAX_SPEED, MAX_SPEED);
    place := EnsureRange(X + h * speed, -REACH, REACH);
    if Abs(place) = REACH then speed := 0;
    Turn := Turn + 1.5 / Self.Length * (h * (GRAVITY * Sin(Lean) + Wind * Cos(Lean)) - (speed - V) * Cos(Lean));
    Lean := Lean + h * Turn;
    V := speed; X := place;
  end;
  keep := Exp(-TICK / GUST_TIME);
  Wind := keep * Wind + Sqrt(1 - keep * keep) * WINDY * Gauss();
  Inc(Ticks);
  Seen[Ticks mod MEMORY] := Now;
  Down := Abs(Now.Lean) > LOST;
end;

function TRide.Before(Ago: integer): double;
begin
  if Ago > Ticks then Result := 0 else Result := Pushed[(Ticks - Ago) mod MEMORY];
end;

function TRide.Time(): double;
begin
  Result := Ticks * TICK;
end;

constructor TBalancer.Create();
begin
  inherited Create();
  FNet := TNNet.Create();
  FNet.AddLayer(TNNetInput.Create(2 * RIDES, 1, INPUTS));
  FNet.AddLayer(TNNetConvolution.Create(HIDDEN, 1, 0, 1));      // hyperbolic tangent
  FNet.AddLayer(TNNetConvolution.Create(1, 1, 0, 1));
  FIn := TNNetVolume.Create(2 * RIDES, 1, INPUTS);
end;

destructor TBalancer.Destroy();
begin
  FIn.Free; FNet.Free;
  inherited Destroy();
end;

// NN has the two layers of the balancer, as convolutions or fully connected: the order of the weights is the same.
procedure LoadWeights(NN: TNNet; const G: TGenome);
var l, n, i, k: integer;
begin
  k := 0;
  for l := 1 to 2 do
  begin
    for n := 0 to NN.Layers[l].Neurons.Count - 1 do with NN.Layers[l].Neurons[n] do
    begin
      for i := 0 to Weights.Size - 1 do begin Weights.FData[i] := G.W[k]; Inc(k); end;
      BiasWeight := G.W[k]; Inc(k);
    end;
    NN.Layers[l].FlushWeightCache();
  end;
end;

procedure TBalancer.Load(const G: TGenome);
begin
  LoadWeights(FNet, G);
end;

procedure TBalancer.Think();
var r, i, n, k, at: integer; sum: double; M: TMoment;
begin
  for r := 0 to RIDES - 1 do with Ride[r] do
  begin
    at := 2 * r * INPUTS;
    M := Seen[(Ticks - Delay + MEMORY) mod MEMORY];
    FIn.FData[at] := M.Lean * 10; FIn.FData[at + 1] := M.Turn * 6; FIn.FData[at + 2] := M.X * 0.3; FIn.FData[at + 3] := M.V * 0.5;
    n := 0;
    for i := 0 to 3 do                                          // its own pushes since then, in four parts
    begin
      sum := 0; k := 0;
      while n < (i + 1) * Delay div 4 do begin Inc(n); Inc(k); sum := sum + Before(n); end;
      FIn.FData[at + 4 + i] := sum / Max(1, k);
    end;
    for i := 0 to 7 do FIn.FData[at + INPUTS + i] := -FIn.FData[at + i];
    FIn.FData[at + 8] := Ln(Length / 1.5) / 2; FIn.FData[at + INPUTS + 8] := FIn.FData[at + 8];
  end;
  FNet.Compute(FIn);
  with FNet.GetLastLayer().Output do for r := 0 to RIDES - 1 do Push[r] := (FData[2 * r] - FData[2 * r + 1]) / 2;
end;

// Stay up, and a little: stand straight, stay in the middle, move slowly. The root: a second more counts most for a rod that falls at once.
function TBalancer.Score(const G: TGenome; Seed: QWord): double;
var r, up: integer; points: array[0..RIDES - 1] of double;
begin
  Load(G);
  for r := 0 to RIDES - 1 do begin Ride[r].Start(Seed + r, PRACTISED[r mod System.Length(PRACTISED)]); points[r] := 0; end;
  repeat
    Think(); up := 0;
    for r := 0 to RIDES - 1 do with Ride[r] do if not Down and (Time() < TRAINING_RIDE) then
    begin
      Step(Push[r]); Inc(up);
      points[r] := points[r] + TICK / TRAINING_RIDE * (1 - 0.2 * Abs(Now.X) / REACH - 0.2 * Min(1, 6 * Abs(Now.Lean)) - 0.2 * Abs(Now.V) / MAX_SPEED);
    end;
  until up = 0;
  Result := 0;
  for r := 0 to RIDES - 1 do Result := Result + Sqrt(points[r]) / RIDES;
end;

function TBalancer.Held(Length, Seconds: double; Seed: QWord; Count: integer): integer;
var i, r, up: integer;
begin
  Result := 0;
  for i := 0 to Count div RIDES - 1 do
  begin
    for r := 0 to RIDES - 1 do Ride[r].Start(Seed + i * RIDES + r, Length);
    repeat
      Think(); up := 0;
      for r := 0 to RIDES - 1 do if not Ride[r].Down and (Ride[r].Time() < Seconds) then begin Ride[r].Step(Push[r]); Inc(up); end;
    until up = 0;
    for r := 0 to RIDES - 1 do Inc(Result, Ord(not Ride[r].Down));
  end;
end;

// sep-CMA-ES (Ros and Hansen, 2008): besides the network it learns how much to change each weight.
function TBalancer.Evolve(Seed, Rounds: integer): TGenome;
var
  Mind, Champion: TGenome; Z: array[0..COPIES - 1] of TGenome; Points: array[0..COPIES - 1] of double; Order: array[0..COPIES - 1] of integer;
  D, PS, PC: array[0..WEIGHTS - 1] of double; Share: array[0..BETTER - 1] of double;
  i, j, k, r, best, stay: integer; n, sum, eff, cs, ds, cc, c1, cmu, sigma, size, len, step, old: double; Quiet: boolean; L: double;
begin
  RandSeed := Seed; n := WEIGHTS;
  for i := 0 to WEIGHTS - 1 do begin Mind.W[i] := RandG(0, 0.3); D[i] := 1; PS[i] := 0; PC[i] := 0; end;
  Champion := Mind; best := -1; sigma := 0.3;
  sum := 0; eff := 0;
  for i := 0 to BETTER - 1 do begin Share[i] := Ln(BETTER + 0.5) - Ln(i + 1); sum := sum + Share[i]; end;
  for i := 0 to BETTER - 1 do begin Share[i] := Share[i] / sum; eff := eff + Sqr(Share[i]); end;
  eff := 1 / eff;
  cs := (eff + 2) / (n + eff + 5); ds := 1 + cs + 2 * Max(0, Sqrt((eff - 1) / (n + 1)) - 1); cc := (4 + eff / n) / (n + 4 + 2 * eff / n);
  c1 := (n + 2) / 3 * 2 / (Sqr(n + 1.3) + eff); cmu := Min(1 - c1, (n + 2) / 3 * 2 * (eff - 2 + 1 / eff) / (Sqr(n + 2) + eff));
  size := Sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n));
  for k := 1 to Rounds do
  begin
    for j := 0 to COPIES - 1 do
    begin
      Result := Mind;
      for i := 0 to WEIGHTS - 1 do begin Z[j].W[i] := RandG(0, 1); Result.W[i] := Mind.W[i] + sigma * Sqrt(D[i]) * Z[j].W[i]; end;
      Points[j] := Score(Result, QWord(Seed) * 1000003 + k * 1009);
      r := j; while (r > 0) and (Points[Order[r - 1]] < Points[j]) do begin Order[r] := Order[r - 1]; Dec(r); end;
      Order[r] := j;
    end;
    len := 0;
    for i := 0 to WEIGHTS - 1 do
    begin
      step := 0; for j := 0 to BETTER - 1 do step := step + Share[j] * Z[Order[j]].W[i];
      PS[i] := (1 - cs) * PS[i] + Sqrt(cs * (2 - cs) * eff) * step; len := len + Sqr(PS[i]);
    end;
    len := Sqrt(len); Quiet := len / Sqrt(1 - Power(1 - cs, 2 * k)) < (1.4 + 2 / (n + 1)) * size;
    for i := 0 to WEIGHTS - 1 do
    begin
      step := 0; old := 0;
      for j := 0 to BETTER - 1 do begin step := step + Share[j] * Z[Order[j]].W[i]; old := old + Share[j] * Sqr(Z[Order[j]].W[i]); end;
      Mind.W[i] := Mind.W[i] + sigma * Sqrt(D[i]) * step;
      PC[i] := (1 - cc) * PC[i] + Ord(Quiet) * Sqrt(cc * (2 - cc) * eff) * Sqrt(D[i]) * step;
      D[i] := (1 - c1 - cmu) * D[i] + c1 * Sqr(PC[i]) + cmu * D[i] * old;
    end;
    sigma := sigma * Exp(cs / ds * (len / size - 1));
    if k mod 20 = 0 then                                        // the best network of all rounds is kept
    begin
      Write('.');
      Load(Mind); stay := 0;
      for L in PRACTISED do stay := stay + Held(L, 30, CHECK_SEED, 5 * RIDES);
      if stay >= best then begin best := stay; Champion := Mind; end;
    end;
  end;
  Result := Champion;
end;

procedure PrintProblem();
begin
  WriteLn(TITLE);
  WriteLn;
  WriteLn('The problem');
  Say('  ', PROBLEM);
  WriteLn;
  WriteLn('The practice (some minutes)');
  Say('  ', Format('Two simulated people try it. The green person sees the rod as it was %g s ago, the orange person as it was %g s ago. ' +
    'That is the only difference between them.', [QUICK * TICK, LATE * TICK]));
  Say('  ', 'Each person is a small neural network that moves one hand to the left and to the right. ' +
    'Both practise equally long, with six lengths from a pencil (0.18 m) to a tree (15 m).');
  WriteLn;
end;

// One attempt with the pencil and one with the tree, a line every tenth of a second at first: how far the rod leans, and what the person sees then.
procedure PrintWhy(Balancer: TBalancer);
const SHORT = 0; LONG = 1;
var i: integer; Began, Leans, Sees, TreeLeans, Seconds: double;

  function Lean(const M: TMoment): double;
  begin
    Result := M.Lean * 180 / Pi;
  end;

  function Seen(const Ride: TRide): double;
  begin
    Result := Lean(Ride.Seen[(i - Balancer.Delay + MEMORY) mod MEMORY]);
  end;

  function Columns(const Ride: TRide): string;
  begin
    if Ride.Down then Result := '  fallen        ' else Result := Format('%8.1f%8.1f', [Lean(Ride.Now), Seen(Ride)]);
  end;

begin
  Say('  ', 'Why? Here is one attempt of the orange person with the pencil and one with the tree: how many degrees does the rod lean, ' +
    'and what does the orange person see at that moment? 0 is upright, a minus is a lean to the other side, and at 45 the rod has fallen.');
  WriteLn;
  WriteLn('                  pencil              tree');
  WriteLn('     time     leans    sees      leans    sees');
  with Balancer do
  begin
    for i := 0 to RIDES - 1 do Ride[i].Start(TEST_SEED + 5, TESTED[IfThen(i = SHORT, PENCIL, TREE)]);
    Began := Lean(Ride[LONG].Now);
    for i := 0 to 100 do
    begin
      if (i mod 5 = 0) and ((i <= 25) or (i mod 25 = 0)) then
      begin
        WriteLn(TrimRight(Format('%7.1f s  %s   %s', [i * TICK, Columns(Ride[SHORT]), Columns(Ride[LONG])])));
        if not Ride[SHORT].Down then
        begin
          Seconds := i * TICK; Leans := Abs(Lean(Ride[SHORT].Now)); Sees := Abs(Seen(Ride[SHORT])); TreeLeans := Lean(Ride[LONG].Now);
        end;
      end;
      Think();
      if not Ride[SHORT].Down then Ride[SHORT].Step(Push[SHORT]);
      if not Ride[LONG].Down then Ride[LONG].Step(Push[LONG]);
    end;
    WriteLn;
    if Ride[SHORT].Down and (Leans > 2 * Sees) then
    begin
      Say('  ', Format('After %.1f s the pencil leans %.0f degrees, but the orange person still sees %.0f. In the same time the tree has moved by %.1f degrees.',
        [Seconds, Leans, Sees, Abs(TreeLeans - Began)]));
      WriteLn;
    end;
  end;
end;

function CanHold(Count: integer): boolean;
begin
  Result := Count >= HELD_SHARE * TESTS;
end;

// What the test of this run shows, and no more.
procedure PrintConclusion(const Orange, Green: THeldCounts);
var i: integer; HoldsLonger: boolean;
begin
  HoldsLonger := false;
  for i := PENCIL + 1 to TREE do HoldsLonger := HoldsLonger or CanHold(Orange[i]);
  WriteLn('What follows');
  if (Orange[PENCIL] = 0) and HoldsLonger then
  begin
    Say('  ', 'A pencil falls so fast that the orange person always moves too late.' + IfThen(CanHold(Green[PENCIL]), ' The green person can hold it.'));
    Say('  ', 'A long rod falls slowly. That leaves time to catch it, even for somebody who sees it late.');
    if CanHold(Orange[TREE]) then Say('  ', 'So for the orange person a tree is easier to balance than a pencil.')
    else Say('  ', Format('But in this run the orange person held the tree in only %d of %d attempts. More practice may help.', [Orange[TREE], TESTS]));
  end
  else
    Say('  ', Format('This run gives no clear answer: the orange person held the pencil in %d and the tree in %d of %d attempts. Another run can end differently.',
      [Orange[PENCIL], Orange[TREE], TESTS]));
  WriteLn;
end;

// One person for the page: the delay in ticks, the network for a single rod, and the test.
function JsonHand(Delay: integer; const G: TGenome; const Held: THeldCounts): string;
var NN: TNNet; List: string; Count: integer;
begin
  NN := TNNet.Create();
  NN.AddLayer(TNNetInput.Create(1, 1, INPUTS));
  NN.AddLayer(TNNetFullConnect.Create(HIDDEN));
  NN.AddLayer(TNNetFullConnect.Create(1));
  LoadWeights(NN, G);
  List := '';
  for Count in Held do AddItem(List, IntToStr(Count));
  Result := '{"delay":' + IntToStr(Delay) + ',"net":' + JsonNet(NN) + ',"held":[' + List + ']}';
  NN.Free;
end;

function PageData(const Hands: string): string;
var Lengths, RodNames, Name: string; L: double;
begin
  Lengths := ''; RodNames := '';
  for L in TESTED do AddItem(Lengths, JsonNumber(L, 2));
  for Name in NAMES do AddItem(RodNames, JsonText(Name));
  Result := '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) + ',"lengths":[' + Lengths + '],"names":[' + RodNames + '],"heldShare":' +
    JsonNumber(HELD_SHARE, 2) + ',"tests":' + IntToStr(TESTS) + ',"testSeconds":' + JsonNumber(TEST_RIDE, 0) + ',"hands":[' + Hands + ']}';
end;

const
  DELAYS: array[0..1] of integer = (LATE, QUICK);
  PEOPLE: array[0..1] of string = ('orange', 'green');
var
  Balancer: TBalancer;
  Minds: array[0..2] of TGenome;               // the orange person, the green person, the orange person without practice
  Seed, Rounds, d, i: integer;
  Held: array[0..2] of THeldCounts;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Seed := StrToIntDef(ParamStr(1), 1); Rounds := StrToIntDef(ParamStr(2), 200);
  PrintProblem();
  Balancer := TBalancer.Create();
  for d := 0 to 1 do
  begin
    Write('  The ', PEOPLE[d], ' person practises: ', Rounds * COPIES * RIDES, ' attempts ');
    Balancer.Delay := DELAYS[d];
    Minds[d] := Balancer.Evolve(Seed, Rounds);
    WriteLn(' done.');
  end;
  RandSeed := Seed;
  for i := 0 to WEIGHTS - 1 do Minds[2].W[i] := RandG(0, 0.3);
  WriteLn;
  WriteLn('The test');
  Say('  ', Format('Each person makes %d new attempts with each rod. In how many does the rod stay up for %.0f s? (%0:d is best.)', [TESTS, TEST_RIDE]));
  WriteLn;
  WriteLn('                              green    orange   orange person');
  WriteLn('    rod             length   person    person   without practice');
  for i := 0 to High(TESTED) do
  begin
    for d := 0 to 2 do
    begin
      Balancer.Delay := DELAYS[d mod 2];
      Balancer.Load(Minds[d]);
      Held[d][i] := Balancer.Held(TESTED[i], TEST_RIDE, TEST_SEED, TESTS);
    end;
    if i in PRINTED then WriteLn(Format('    %-14s %5.2f m %8d %9d %10d', [NAMES[i], TESTED[i], Held[1][i], Held[0][i], Held[2][i]]));
  end;
  WriteLn;
  Balancer.Delay := LATE; Balancer.Load(Minds[0]);
  PrintWhy(Balancer);
  PrintConclusion(Held[0], Held[1]);
  WriteLn('Choose a rod and nudge it yourself.');
  SavePage('LateHandBalance.html', PageText(TITLE, 'handView',
    PageData(JsonHand(QUICK, Minds[1], Held[1]) + ',' + JsonHand(LATE, Minds[0], Held[0])), 'exampleNet'));
  Balancer.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
