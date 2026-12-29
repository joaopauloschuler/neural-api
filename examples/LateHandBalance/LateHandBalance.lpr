program LateHandBalance;
(*
LateHandBalance: one small network keeps rods upright on one fingertip, but it sees everything 0.4 s late. A twig of 18 cm always falls, a tree of
15 m stays up: a long thing falls slowly.

- The rod: thin, uniform, on a hand that moves sideways. The true equation of motion for any lean; its weight cancels out:
  Lean" = 3 / (2 Length) * (g * Sin(Lean) + (Wind - HandPush) * Cos(Lean))
- The hand: limits on push (acceleration), speed and reach, the same for every rod.
- The network: 9 numbers -> 16 tanh units -> 1 tanh unit, the push; 177 weights. It sees lean, turning speed, hand and hand speed as they were
  DELAY seconds ago. It knows its own pushes since then (in four averages) and the length of the rod.
- The training: evolution (sep-CMA-ES). Copies of the network with slightly changed weights take the same rides; the better half is blended.
- The control: the same network, the same hand, the same training, but almost no delay.

It writes the page LateHandBalance.html, where the visitor hands rods of all sizes to both networks. handview.js and handview.css draw it.
After a change to one of them, run this and build again with lazbuild -B or fpc -B:  fpcres -of res -o handview.res handview.rc

Usage: LateHandBalance [SEED [ROUNDS]]      (1 200)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
{$R handview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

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
  LATE = 20; QUICK = 3;            // delays in ticks: 0.40 s and 0.06 s

  INPUTS = 9; HIDDEN = 16;
  WEIGHTS = (INPUTS + 1) * HIDDEN + HIDDEN + 1;
  MEMORY = 32;                     // ticks a ride remembers
  RIDES = 12;                      // rides at the same time, for one copy of the network
  COPIES = 32; BETTER = COPIES div 2;
  TRAINING_RIDE = 20.0; TEST_RIDE = 60.0;
  TESTS = 20 * RIDES;
  PRACTISED: array[0..5] of double = (0.18, 0.5, 1.2, 2.5, 5, 15);
  TESTED: array[0..8] of double = (0.18, 0.3, 0.5, 0.85, 1.2, 1.5, 2.5, 5, 15);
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
      Load(Mind); stay := 0;
      for L in PRACTISED do stay := stay + Held(L, 30, CHECK_SEED, 5 * RIDES);
      if stay >= best then begin best := stay; Champion := Mind; end;
    end;
  end;
  Result := Champion;
end;

// One ride from the test as text, a line every tenth of a second: how far over the rod is, in degrees, and what the network saw at that moment.
procedure Show(Balancer: TBalancer);
const TWIG = 0; TREE = 1;
var i: integer; Rods: array[TWIG..TREE] of double = (0.18, 15); Line: string;

  function Lean(const M: TMoment): double;
  begin
    Result := M.Lean * 180 / Pi;
  end;

begin
  WriteLn('One start, twig and tree. Degrees from upright: as it is, and as the network sees it at that moment');
  WriteLn('  time     twig    seen     tree    seen');
  with Balancer do
  begin
    for i := 0 to RIDES - 1 do Ride[i].Start(TEST_SEED + 5, Rods[Min(i, TREE)]);
    for i := 0 to 100 do
    begin
      if (i mod 5 = 0) and ((i <= 30) or (i mod 25 = 0)) then
      begin
        Line := Format('%6.1f', [i * TICK]);
        if Ride[TWIG].Down then Line := Line + '     down        ' else
          Line := Line + Format('%9.1f%8.1f', [Lean(Ride[TWIG].Now), Lean(Ride[TWIG].Seen[(i - Delay + MEMORY) mod MEMORY])]);
        WriteLn(Line, Format('%9.1f%8.1f', [Lean(Ride[TREE].Now), Lean(Ride[TREE].Seen[(i - Delay + MEMORY) mod MEMORY])]));
      end;
      Think();
      if not Ride[TWIG].Down then Ride[TWIG].Step(Push[TWIG]);
      Ride[TREE].Step(Push[TREE]);
    end;
  end;
end;

// One hand for the page: its delay in ticks, its network for a single ride, and its test.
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
var Lengths: string; L: double;
begin
  Lengths := '';
  for L in TESTED do AddItem(Lengths, JsonNumber(L, 2));
  Result := '{"lengths":[' + Lengths + '],"tests":' + IntToStr(TESTS) + ',"testSeconds":' + JsonNumber(TEST_RIDE, 0) + ',"hands":[' + Hands + ']}';
end;

const
  DELAYS: array[0..1] of integer = (LATE, QUICK);
var
  Balancer: TBalancer;
  Minds: array[0..2] of TGenome;               // late, quick, untrained
  Seed, Rounds, d, i: integer;
  Held: array[0..2] of THeldCounts;
  Began: TDateTime;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Seed := StrToIntDef(ParamStr(1), 1); Rounds := StrToIntDef(ParamStr(2), 200);
  Began := Now();
  Balancer := TBalancer.Create();
  for d := 0 to 1 do
  begin
    WriteLn('Practice with everything ', DELAYS[d] * TICK:4:2, ' s late: ', Rounds * COPIES * RIDES, ' rides with six lengths from 0.18 to 15 m');
    Balancer.Delay := DELAYS[d];
    Minds[d] := Balancer.Evolve(Seed, Rounds);
  end;
  RandSeed := Seed;
  for i := 0 to WEIGHTS - 1 do Minds[2].W[i] := RandG(0, 0.3);
  WriteLn;
  WriteLn('Still up after ', TEST_RIDE:0:0, ' s, of ', TESTS, ' new starts');
  WriteLn('  length   0.40 s late   0.06 s late   untrained, 0.40 s');
  for i := 0 to High(TESTED) do
  begin
    for d := 0 to 2 do
    begin
      Balancer.Delay := DELAYS[d mod 2];
      Balancer.Load(Minds[d]);
      Held[d][i] := Balancer.Held(TESTED[i], TEST_RIDE, TEST_SEED, TESTS);
    end;
    WriteLn(TESTED[i]:6:2, ' m', Held[0][i]:12, Held[1][i]:14, Held[2][i]:16);
  end;
  WriteLn;
  Balancer.Delay := LATE; Balancer.Load(Minds[0]);
  Show(Balancer);
  WriteLn; WriteLn((Now() - Began) * 24 * 60:0:1, ' minutes');
  SavePage('LateHandBalance.html', PageText('The late hand', 'handView',
    PageData(JsonHand(LATE, Minds[0], Held[0]) + ',' + JsonHand(QUICK, Minds[1], Held[1])), 'exampleNet'));
  Balancer.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
