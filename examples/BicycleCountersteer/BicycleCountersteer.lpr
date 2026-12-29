program BicycleCountersteer;
(*
BicycleCountersteer: a tiny network learns to ride a simulated bicycle by falling over. To turn left it steers right first,
although nothing in its score mentions that.

- The bicycle: the simple second-order model of Astrom, Klein and Lennartsson (2005), "Bicycle dynamics and control": an
  inverted pendulum on two wheels at constant speed. The rider does not move its body; the road shakes the bicycle a little.
- The rider: lean, lean rate, handlebar and the way still to turn -> 8 tanh units -> how fast the handlebar turns.
- The training: TEvolutionary (neuralevolutionary.pas) copies the rider, changes every weight a little and keeps the best
  copy if it is no worse. The score: stay up, face the wanted way, steer gently.
- The controls: the same rides without the order to turn, an untrained rider, and a peg that keeps the handlebar from going
  the wrong way, for the trained rider and for one that was trained with it.

Usage: BicycleCountersteer [SEED]      (1)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
{$R bicycleview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, neuralevolutionary, examplepage, examplenet;

const
  // The bicycle: metres, seconds, radians. Angles are positive to the left.
  GRAVITY = 9.81;
  SPEED = 3.0;                     // 10.8 km/h
  HEIGHT = 1.0;                    // of the centre of mass
  BASE = 1.0;                      // between the wheels' contact points
  AHEAD = 0.45;                    // centre of mass before the rear contact point
  FALLEN = 45 * Pi / 180;          // leaning more is a crash
  BAR_LIMIT = 45 * Pi / 180;
  HANDS = 60 * Pi / 180;           // the fastest turn of the handlebar, per second
  ARMS = 0.08;                     // seconds the arms need to follow
  BUMPS = 0.08;                    // the road: random kicks of the lean rate, rad/s per root of a second
  DT = 0.01;

  RIDE = 8.0;                      // seconds of a training ride; the order to turn comes after 1.5 to 2.5 s
  AFTER = 6.0;                     // seconds after the order in the test
  FACING = 15 * Pi / 180;          // success: up at the end, and within this of the wanted way in the last second
  BEGIN_MOVE = 2 * Pi / 180;       // a turn begins when the handlebar has moved this far from where it was at the order

  INPUTS = 4; HIDDEN = 8;
  WEIGHTS = (INPUTS + 1) * HIDDEN + HIDDEN + 1;
  KIDS = 12;
  SCENES = 12;                     // rides per rider in training
  GENERATIONS = 100;
  FRESH = 5;                       // generations between new training rides
  FIRST_SIGMA = 0.30; LAST_SIGMA = 0.06;
  STEER_COST = 0.3;
  CHECKS = 40;                     // rides that pick the best rider of all generations
  TESTS = 200;
  CHECK_SEED = 800000000; TEST_SEED = 900000000;

type
  TGenome = record W: array[0..WEIGHTS - 1] of single; end;

  // Random numbers of one ride, apart from Random(), so that every rider meets the same bumps.
  TNoise = object
    State: QWord;
    procedure Seed(S: QWord);
    function Uniform(): double;
    function Gauss(): double;
  end;

  // One ride: straight on, then the order to turn.
  TBike = object
    Heading, Lean, LeanRate, Bar, BarRate: double;
    Time, OrderAt, Turn: double;   // Turn: wanted change of the heading
    Peg, Told, Down: boolean;
    Noise: TNoise;
    Reward: double;
    procedure Start(Seed: QWord; ATurn: double; APeg, ATold: boolean);
    function ToTurn(): double;
    procedure Step(Wish: double);
  end;

  TRideResult = record
    Ok: boolean;
    First: integer;                // the first movement after the order: -1 away from the turn, 1 towards it, 0 none
    WrongAngle, WrongTime: double; // how far beyond straight the handlebar went the wrong way, and for how long
    Reward: double;
  end;

  TTestCounts = record Done, Away: integer; end;   // turns that succeeded, and that began away from the turn

  TRider = class
  private
    FNet: TNNet;
    FIn: TNNetVolume;
  public
    constructor Create();
    destructor Destroy(); override;
    procedure Load(const G: TGenome);
    function Wish(const Bike: TBike): double;
    property Net: TNNet read FNet;
  end;

  TRideEvolution = class(specialize TEvolutionary<TGenome>)
  public
    Sigma: double;
    Peg: boolean;
    Crashes: integer;
  protected
    procedure Mutate(var Element: TGenome); override;
    function Evaluation(var Element: TGenome): double; override;
  end;

var
  Rider: TRider;
  Seeds: array[0..SCENES - 1] of QWord;
  Turns: array[0..SCENES - 1] of double;

procedure TNoise.Seed(S: QWord);
var i: integer;
begin
  {$PUSH}{$Q-}{$R-} State := S * QWord($9E3779B97F4A7C15) + 88172645463325252; {$POP}
  for i := 1 to 20 do Uniform();
end;

function TNoise.Uniform(): double;
begin
  {$PUSH}{$Q-}{$R-}
  State := State xor (State shl 13); State := State xor (State shr 7); State := State xor (State shl 17);
  {$POP}
  Result := (State shr 12) / 4503599627370496.0;
end;

function TNoise.Gauss(): double;
begin
  Result := Sqrt(-2 * Ln(1 - Uniform())) * Cos(2 * Pi * Uniform());
end;

procedure TBike.Start(Seed: QWord; ATurn: double; APeg, ATold: boolean);
begin
  Noise.Seed(Seed);
  Heading := 0; Bar := 0; BarRate := 0; Time := 0; Reward := 0; Down := false;
  Lean := 0.02 * Noise.Gauss(); LeanRate := 0.05 * Noise.Gauss();
  OrderAt := 1.5 + Noise.Uniform();
  Turn := ATurn; Peg := APeg; Told := ATold;
end;

function TBike.ToTurn(): double;
begin
  if Told and (Time >= OrderAt) then Result := Turn - Heading else Result := -Heading;
end;

// The lean (Astrom et al., equation 1, without small angles): gravity pulls the bicycle over, the curve throws it outwards,
// and while the handlebar turns, the bicycle's nose swings sideways under the rider.
procedure TBike.Step(Wish: double);
var NewBar, Side, Swing, Curve: double;
begin
  BarRate := BarRate + DT / ARMS * (HANDS * Wish - BarRate);
  NewBar := EnsureRange(Bar + DT * BarRate, -BAR_LIMIT, BAR_LIMIT);
  Side := Sign(Turn);
  // The peg: until half of the turn is done, the handlebar cannot go beyond straight the wrong way. If it is there already,
  // the peg pushes it back.
  if Peg and (Time >= OrderAt) and (Side * Heading < Side * Turn / 2) then
    NewBar := Side * Max(Side * NewBar, Min(Side * Bar + DT * HANDS, 0));
  if (NewBar - Bar) * BarRate <= 0 then BarRate := 0;
  LeanRate := LeanRate + BUMPS * Sqrt(DT) * Noise.Gauss();
  Swing := (Tan(NewBar) - Tan(Bar)) / DT;
  Bar := NewBar;
  Curve := SPEED * Tan(Bar) / BASE;                    // rad/s of the heading
  LeanRate := LeanRate + DT * (GRAVITY * Sin(Lean) - Cos(Lean) * SPEED * (Curve + AHEAD / BASE * Swing)) / HEIGHT;
  Lean := Lean + DT * LeanRate;
  Heading := Heading + DT * Curve;
  Time := Time + DT;
  Reward := Reward + DT / RIDE * (2 - 2 * Min(1, Abs(ToTurn()) / Pi) - STEER_COST * Sqr(BarRate));
  Down := Abs(Lean) > FALLEN;
end;

constructor TRider.Create();
begin
  inherited Create();
  FNet := TNNet.Create();
  FNet.AddLayer(TNNetInput.Create(1, 1, INPUTS));
  FNet.AddLayer(TNNetFullConnect.Create(HIDDEN));      // hyperbolic tangent
  FNet.AddLayer(TNNetFullConnect.Create(1));
  FIn := TNNetVolume.Create(1, 1, INPUTS);
end;

destructor TRider.Destroy();
begin
  FIn.Free; FNet.Free;
  inherited Destroy();
end;

procedure TRider.Load(const G: TGenome);
var l, n, i, k: integer;
begin
  k := 0;
  for l := 1 to 2 do
  begin
    for n := 0 to FNet.Layers[l].Neurons.Count - 1 do with FNet.Layers[l].Neurons[n] do
    begin
      for i := 0 to Weights.Size - 1 do begin Weights.FData[i] := G.W[k]; Inc(k); end;
      BiasWeight := G.W[k]; Inc(k);
    end;
    FNet.Layers[l].FlushWeightCache();
  end;
end;

function TRider.Wish(const Bike: TBike): double;
begin
  FIn.FData[0] := Bike.Lean * 4;
  FIn.FData[1] := Bike.LeanRate * 2;
  FIn.FData[2] := Bike.Bar * 4;
  FIn.FData[3] := EnsureRange(Bike.ToTurn(), -1, 1);
  FNet.Compute(FIn);
  Result := FNet.GetLastLayer().Output.FData[0];
end;

procedure TRideEvolution.Mutate(var Element: TGenome);
var i: integer;
begin
  for i := 0 to WEIGHTS - 1 do Element.W[i] := Element.W[i] + RandG(0, Sigma);
end;

function TRideEvolution.Evaluation(var Element: TGenome): double;
var s: integer; Bike: TBike;
begin
  Rider.Load(Element);
  Result := 0;
  for s := 0 to SCENES - 1 do
  begin
    Bike.Start(Seeds[s], Turns[s], Peg, true);
    while (Bike.Time < RIDE) and not Bike.Down do Bike.Step(Rider.Wish(Bike));
    Inc(Crashes, Ord(Bike.Down));
    Result := Result + Bike.Reward / SCENES;
  end;
end;

// A ride of the loaded rider, judged by its turn. With Print, every tenth of a second round the turn is a line of text.
function OneRide(Seed: QWord; Turn: double; Peg, Told: boolean; Print: boolean = false): TRideResult;
const COLUMN = 21;                                     // of a straight handlebar; a column is 2 degrees
var Bike: TBike; Side, AtOrder, Moved, Wrong: double; Ordered, Faces: boolean; Line: string; n: integer;
begin
  Bike.Start(Seed, Turn, Peg, Told);
  FillChar(Result, SizeOf(Result), 0);
  Side := Sign(Turn); Ordered := false; Faces := true; AtOrder := 0; n := 0;
  while (Bike.Time < Bike.OrderAt + AFTER) and not Bike.Down do
  begin
    if not Ordered and (Bike.Time >= Bike.OrderAt) then begin Ordered := true; AtOrder := Bike.Bar; end;
    if Print and (Bike.Time >= Bike.OrderAt - 0.2) and (Bike.Time < Bike.OrderAt + 2.6) then
    begin
      if n mod 10 = 0 then
      begin
        Line := StringOfChar(' ', 2 * COLUMN - 1); Line[COLUMN] := '|';
        Line[EnsureRange(COLUMN - Round(Bike.Bar * 90 / Pi), 1, Length(Line))] := 'O';
        WriteLn(Bike.Time - Bike.OrderAt:6:1, Bike.Bar * 180 / Pi:10:1, Bike.Lean * 180 / Pi:8:1, Bike.Heading * 180 / Pi:9:1, '  ', Line);
      end;
      Inc(n);
    end;
    Bike.Step(Rider.Wish(Bike));
    if Ordered then
    begin
      Moved := Side * (Bike.Bar - AtOrder);
      if (Result.First = 0) and (Abs(Moved) > BEGIN_MOVE) then Result.First := Sign(Moved);
      if Side * Bike.Heading < Side * Turn / 2 then
      begin
        Wrong := -Side * Bike.Bar;
        Result.WrongAngle := Max(Result.WrongAngle, Wrong);
        if Wrong > 0 then Result.WrongTime := Result.WrongTime + DT;
      end;
    end;
    if (Bike.Time > Bike.OrderAt + AFTER - 1) and (Abs(Bike.ToTurn()) > FACING) then Faces := false;
  end;
  Result.Ok := not Bike.Down and Faces;
  Result.Reward := Bike.Reward;
end;

function RandomRider(): TGenome;
var i: integer;
begin
  for i := 0 to WEIGHTS - 1 do Result.W[i] := RandG(0, 0.5);
end;

// The mean score on CHECKS turns of 60 to 120 degrees.
function CheckRides(const G: TGenome; Peg: boolean; out Ok: integer): double;
var k: integer; R: TRideResult;
begin
  Rider.Load(G);
  Result := 0; Ok := 0;
  for k := 0 to CHECKS - 1 do
  begin
    R := OneRide(CHECK_SEED + k, (60 + 60 * (k div 2) / (CHECKS div 2 - 1)) * Pi / 180 * IfThen(Odd(k), -1.0, 1.0), Peg, true);
    Result := Result + R.Reward / CHECKS; Inc(Ok, Ord(R.Ok));
  end;
end;

function Train(Seed: integer; Peg: boolean): TGenome;
var Evolution: TRideEvolution; Round, Rounds, s, Ok: integer; Father: TGenome; Score, Top: double; Noise: TNoise;
begin
  RandSeed := Seed;
  Father := RandomRider(); Result := Father;
  Evolution := TRideEvolution.Create(False, KIDS);
  Evolution.Peg := Peg;
  Top := -1e9; Rounds := GENERATIONS div FRESH;
  for Round := 0 to Rounds - 1 do
  begin
    Noise.Seed(QWord(Seed) * 100000 + Round);
    for s := 0 to SCENES - 1 do
    begin
      Seeds[s] := QWord(Seed) * 1000003 + Round * SCENES + s;
      Turns[s] := (60 + 60 * Noise.Uniform()) * Pi / 180 * IfThen(Odd(s), -1.0, 1.0);
    end;
    Evolution.Sigma := FIRST_SIGMA * Power(LAST_SIGMA / FIRST_SIGMA, Round / (Rounds - 1));
    Father := Evolution.Evolve(Father, FRESH);
    Score := CheckRides(Father, Peg, Ok);
    if Score > Top then begin Top := Score; Result := Father; end;
    if Odd(Round) then
      WriteLn('generation', (Round + 1) * FRESH:4, '  crashes so far', Evolution.Crashes:6, '  check turns done', Ok:4, ' of ', CHECKS);
  end;
  Evolution.Free;
end;

// TESTS turns of 90 degrees, half of them to the left, with bumps that no rider has met.
function Test(const Name: string; const G: TGenome; Peg, Told: boolean): TTestCounts;
var k, Ok, WrongWay, RightWay: integer; R: TRideResult; Angle, Time: double;
begin
  Rider.Load(G);
  Ok := 0; WrongWay := 0; RightWay := 0; Angle := 0; Time := 0;
  for k := 0 to TESTS - 1 do
  begin
    R := OneRide(TEST_SEED + k, IfThen(Odd(k), -1.0, 1.0) * Pi / 2, Peg, Told);
    Inc(Ok, Ord(R.Ok)); Inc(WrongWay, Ord(R.First < 0)); Inc(RightWay, Ord(R.First > 0));
    if R.First < 0 then begin Angle := Angle + R.WrongAngle * 180 / Pi; Time := Time + R.WrongTime; end;
  end;
  Write(Format('%-28s', [Name]), WrongWay:17, RightWay:9);
  if Told then Write(Ok:11);
  if Told and not Peg and (WrongWay > 0) then Write(Angle / WrongWay:7:1, ' deg for ', Time / WrongWay:4:2, ' s');
  WriteLn;
  Result.Done := Ok; Result.Away := WrongWay;
end;

function JsonCounts(const Counts: TTestCounts): string;
begin
  Result := '{"done":' + IntToStr(Counts.Done) + ',"away":' + IntToStr(Counts.Away) + '}';
end;

function PageData(const Trained: TGenome; const Free, Blocked, PractisedBlocked: TTestCounts): string;
begin
  Rider.Load(Trained);
  Result := '{"net":' + JsonNet(Rider.Net) + ',"tests":' + IntToStr(TESTS) + ',"free":' + JsonCounts(Free) +
    ',"blocked":' + JsonCounts(Blocked) + ',"practisedBlocked":' + JsonCounts(PractisedBlocked) + '}';
end;

var
  Seed: integer;
  Untrained, Trained, Pegged: TGenome;
  Free, Blocked, PractisedBlocked: TTestCounts;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1);
  Rider := TRider.Create();
  RandSeed := Seed;
  Untrained := RandomRider();
  WriteLn('Training a rider:');
  Trained := Train(Seed, false);
  WriteLn; WriteLn('Training a rider with the peg:');
  Pegged := Train(Seed, true);

  WriteLn; WriteLn('One left turn. The order comes at 0.0 s. Degrees, left is positive; the O is the handlebar.');
  WriteLn('  time handlebar    lean  heading  left                 |               right');
  Rider.Load(Trained);
  OneRide(TEST_SEED, Pi / 2, false, true, true);

  WriteLn; WriteLn(TESTS, ' turns of 90 degrees     first move: away  towards  succeeded  away from straight');
  Free := Test('trained', Trained, false, true);
  Test('trained, no order to turn', Trained, false, false);
  Blocked := Test('trained, now with the peg', Trained, true, true);
  PractisedBlocked := Test('trained with the peg', Pegged, true, true);
  Test('untrained', Untrained, false, true);
  WriteLn;
  SavePage('BicycleCountersteer.html', PageText('To turn left, steer right first', 'bicycleView',
    PageData(Trained, Free, Blocked, PractisedBlocked), 'exampleNet'));
  Rider.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
