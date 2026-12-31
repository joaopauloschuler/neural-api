program BicycleCountersteer;
(*
How does a bicycle turn left without falling over?

- The problem: a bicycle must lean into a curve. If it steers left while it stands upright, the curve throws it over to the right.
  The rider is a robot that cannot move its body. It has only the handlebar to make the bicycle lean.
- The rider: a small network. Lean, lean rate, handlebar and the way still to turn -> 8 tanh units -> how fast the handlebar turns.
- The training: TEvolutionary (neuralevolutionary.pas) copies the network, changes every weight a little and keeps the best
  copy if it is no worse. The score: stay up, face the ordered way, steer gently. It says nothing about how to turn.
- The answer that the network finds: to turn left, it steers right first, away from the turn. That makes the bicycle lean left.
- The comparisons: the same rides without an order, a network that learned nothing, and a block that keeps the handlebar from
  pointing away from the turn, for the trained network and for one that practised with the block.
- The bicycle: the simple second-order model of Astrom, Klein and Lennartsson (2005), "Bicycle dynamics and control": an
  inverted pendulum on two wheels at constant speed. The road shakes the bicycle a little.

The page: the program writes BicycleCountersteer.html, where the visitor orders turns and can block the first move.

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
  FALLEN = 45 * Pi / 180;          // leaning more is a fall
  BAR_LIMIT = 45 * Pi / 180;
  HANDS = 60 * Pi / 180;           // the fastest turn of the handlebar, per second
  ARMS = 0.08;                     // seconds the arms need to follow
  BUMPS = 0.08;                    // the road: random kicks of the lean rate, rad/s per root of a second
  DT = 0.01;

  RIDE = 8.0;                      // seconds of a training ride; the order to turn comes after 1.5 to 2.5 s
  AFTER = 6.0;                     // seconds after the order in the test
  FACING = 15 * Pi / 180;          // a completed turn: up at the end, and within this of the ordered way in the last second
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
  WELL = TESTS * 4 div 5;          // so many test turns are well learned
  PROBLEM = 'A bicycle must lean into a curve. If it steers left while it stands upright, the curve throws it over to the right. ' +
    'So it has to lean left first. But the rider here is a robot that cannot move its body: it has only the handlebar. ' +
    'How can it make the bicycle lean left?';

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
    Blocked, Told, Down: boolean;
    Noise: TNoise;
    Reward: double;
    procedure Start(Seed: QWord; ATurn: double; ABlocked, ATold: boolean);
    function ToTurn(): double;
    procedure Step(Wish: double);
  end;

  TRideResult = record
    Ok: boolean;
    First: integer;                // the first move of the handlebar after the order: -1 away from the turn, 1 towards it, 0 none
    LeansIn: boolean;              // the bicycle already leaned into the turn when the order came
    AwayAngle, AwayTime: double;   // how far the handlebar pointed away from the turn, and for how long
    Reward: double;
  end;

  // Of TESTS turns: completed; begun away from the turn and into it; leaning into the turn at the order, and completed of these.
  TTestCounts = record
    Done, Away, Into, LeansIn, LeansInDone: integer;
    AwayAngle, AwayTime: double;   // the means of the turns that began away from the turn, in degrees and seconds
  end;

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
    Blocked: boolean;
    Falls: integer;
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

procedure TBike.Start(Seed: QWord; ATurn: double; ABlocked, ATold: boolean);
begin
  Noise.Seed(Seed);
  Heading := 0; Bar := 0; BarRate := 0; Time := 0; Reward := 0; Down := false;
  Lean := 0.02 * Noise.Gauss(); LeanRate := 0.05 * Noise.Gauss();
  OrderAt := 1.5 + Noise.Uniform();
  Turn := ATurn; Blocked := ABlocked; Told := ATold;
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
  // The block: until half of the turn is done, the handlebar cannot point away from the turn. If it does so already,
  // the block pushes it back.
  if Blocked and (Time >= OrderAt) and (Side * Heading < Side * Turn / 2) then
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
    Bike.Start(Seeds[s], Turns[s], Blocked, true);
    while (Bike.Time < RIDE) and not Bike.Down do Bike.Step(Rider.Wish(Bike));
    Inc(Falls, Ord(Bike.Down));
    Result := Result + Bike.Reward / SCENES;
  end;
end;

// The angles as a line of text, with the handlebar as an O in a small picture.
procedure PrintMoment(const Bike: TBike);
const COLUMN = 21;                                     // of a straight handlebar; a column is 2 degrees
var Picture: string;
begin
  Picture := StringOfChar(' ', 2 * COLUMN - 1); Picture[COLUMN] := '|';
  Picture[EnsureRange(COLUMN - Round(Bike.Bar * 90 / Pi), 1, Length(Picture))] := 'O';
  WriteLn(Bike.Time - Bike.OrderAt:8:1, Bike.Bar * 180 / Pi:11:1, Bike.Lean * 180 / Pi:8:1, Bike.Heading * 180 / Pi:11:1, '  ', TrimRight(Picture));
end;

// A ride of the loaded rider, judged by its turn. With Print, moments after the order are lines of text.
function OneRide(Seed: QWord; Turn: double; Blocked, Told: boolean; Print: boolean = false): TRideResult;
var Bike: TBike; Side, AtOrder, Moved, Away: double; Ordered, Faces: boolean; n, Tenths: integer;
begin
  Bike.Start(Seed, Turn, Blocked, Told);
  FillChar(Result, SizeOf(Result), 0);
  Side := Sign(Turn); Ordered := false; Faces := true; AtOrder := 0; n := 0;
  while (Bike.Time < Bike.OrderAt + AFTER) and not Bike.Down do
  begin
    if not Ordered and (Bike.Time >= Bike.OrderAt) then
    begin
      Ordered := true; AtOrder := Bike.Bar; Result.LeansIn := Side * Bike.Lean > 0;
    end;
    if Print and Ordered then
    begin
      Tenths := n div 10;
      if (n mod 10 = 0) and ((Tenths <= 8) or ((Tenths <= 25) and (Tenths mod 5 = 0))) then PrintMoment(Bike);
      Inc(n);
    end;
    Bike.Step(Rider.Wish(Bike));
    if Ordered then
    begin
      Moved := Side * (Bike.Bar - AtOrder);
      if (Result.First = 0) and (Abs(Moved) > BEGIN_MOVE) then Result.First := Sign(Moved);
      if Side * Bike.Heading < Side * Turn / 2 then
      begin
        Away := -Side * Bike.Bar;
        Result.AwayAngle := Max(Result.AwayAngle, Away);
        if Away > 0 then Result.AwayTime := Result.AwayTime + DT;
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
function CheckRides(const G: TGenome; Blocked: boolean; out Ok: integer): double;
var k: integer; R: TRideResult;
begin
  Rider.Load(G);
  Result := 0; Ok := 0;
  for k := 0 to CHECKS - 1 do
  begin
    R := OneRide(CHECK_SEED + k, (60 + 60 * (k div 2) / (CHECKS div 2 - 1)) * Pi / 180 * IfThen(Odd(k), -1.0, 1.0), Blocked, true);
    Result := Result + R.Reward / CHECKS; Inc(Ok, Ord(R.Ok));
  end;
end;

// Prints a line of a table after every 20 rounds; a round is a generation of TEvolutionary.
function Train(Seed: integer; Blocked: boolean): TGenome;
var Evolution: TRideEvolution; Round, Rounds, s, Ok: integer; Father: TGenome; Score, Top: double; Noise: TNoise;
begin
  RandSeed := Seed;
  Father := RandomRider(); Result := Father;
  Evolution := TRideEvolution.Create(False, KIDS);
  Evolution.Blocked := Blocked;
  WriteLn('    after round    falls so far    completed, of ', CHECKS, ' trial turns');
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
    Score := CheckRides(Father, Blocked, Ok);
    if Score > Top then begin Top := Score; Result := Father; end;
    if (Round + 1) * FRESH mod 20 = 0 then
    begin
      WriteLn((Round + 1) * FRESH:15, Evolution.Falls:16, Ok:14); Flush(Output);
    end;
  end;
  WriteLn;
  Evolution.Free;
end;

// TESTS turns of 90 degrees, half of them to the left, with bumps that no rider has met.
function Test(const G: TGenome; Blocked, Told: boolean): TTestCounts;
var k: integer; R: TRideResult;
begin
  Rider.Load(G);
  Result := Default(TTestCounts);
  for k := 0 to TESTS - 1 do
  begin
    R := OneRide(TEST_SEED + k, IfThen(Odd(k), -1.0, 1.0) * Pi / 2, Blocked, Told);
    Inc(Result.Done, Ord(R.Ok)); Inc(Result.Away, Ord(R.First < 0)); Inc(Result.Into, Ord(R.First > 0));
    Inc(Result.LeansIn, Ord(R.LeansIn)); Inc(Result.LeansInDone, Ord(R.LeansIn and R.Ok));
    if R.First >= 0 then continue;
    Result.AwayAngle := Result.AwayAngle + R.AwayAngle * 180 / Pi; Result.AwayTime := Result.AwayTime + R.AwayTime;
  end;
  if Result.Away = 0 then exit;
  Result.AwayAngle := Result.AwayAngle / Result.Away; Result.AwayTime := Result.AwayTime / Result.Away;
end;

// What the printed left turn shows.
function TurnText(const R: TRideResult): string;
begin
  if not R.Ok then Result := 'This turn was not completed.'
  else if R.First >= 0 then Result := 'This turn was completed, without a clear move to the right first.'
  else
    Result := Format('The handlebar goes right first, by %.0f degrees for %.1f seconds. That makes the bicycle lean left, ' +
      'and then it can steer left without falling.', [R.AwayAngle * 180 / Pi, R.AwayTime]);
end;

// What follows from the results of this run.
function Conclusion(const Free, Blocked: TTestCounts): string;
begin
  if Free.Done < WELL then
    Result := 'In this run the network did not learn to turn well. So these tests say little about the first move.'
  else if Free.Away < WELL then
    Result := Format('In this run the network turned well, but only %d of %d turns began with a move away from the turn.', [Free.Away, TESTS])
  else
  begin
    Result := 'To turn left, a bicycle must lean left, and steering right for a moment makes it lean left. ' +
      'Nobody told the network: it found this first move by itself. ';
    if Blocked.Done < Free.Done - TESTS div 10 then
      Result := Result + Format('Without the first move it completed only %d of %d turns, instead of %d.', [Blocked.Done, TESTS, Free.Done])
    else
      Result := Result + Format('But in this run it also turned well without it: %d of %d turns.', [Blocked.Done, TESTS]);
  end;
end;

function PageData(const Trained: TGenome; const Free, Blocked: TTestCounts): string;
begin
  Rider.Load(Trained);
  Result := '{"net":' + JsonNet(Rider.Net) + ',"problem":' + JsonText(PROBLEM) + ',"conclusion":' + JsonText(Conclusion(Free, Blocked)) +
    ',"rounds":' + IntToStr(GENERATIONS) + ',"copies":' + IntToStr(KIDS) + ',"tests":' + IntToStr(TESTS) +
    ',"away":' + IntToStr(Free.Away) + ',"done":[' + IntToStr(Free.Done) + ',' + IntToStr(Blocked.Done) + ']}';
end;

var
  Seed: integer;
  Untrained, Trained, Practised: TGenome;
  Free, NoOrder, Blocked, PractisedBlocked: TTestCounts;
  LeftTurn: TRideResult;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1);
  Rider := TRider.Create();
  RandSeed := Seed;
  Untrained := RandomRider();
  WriteLn('How does a bicycle turn left without falling over?'); WriteLn;
  WriteLn('The problem'); Say('  ', PROBLEM); WriteLn;

  WriteLn('The rider');
  Say('  ', 'A small neural network moves the handlebar. It feels how far the bicycle leans, how fast that changes, ' +
    'where the handlebar points, and how far it still has to turn.');
  Say('  ', Format('It learns by trial and error. In each of %d rounds it gets %d copies with small changes, and the best copy goes on. ' +
    'Points are given for staying up, facing the ordered way and steering gently. Nobody tells it how to turn.', [GENERATIONS, KIDS]));
  WriteLn;
  Trained := Train(Seed, false);
  Free := Test(Trained, false, true);
  Say('  ', Format('The test: %d new turns of 90 degrees, half to the left, half to the right. A turn is completed if the bicycle ' +
    'is still up after %.0f seconds and rides the ordered way.', [TESTS, AFTER]));
  WriteLn('    completed after the training:    ', Free.Done:4, ' of ', TESTS);
  WriteLn('    completed before the training:   ', Test(Untrained, false, true).Done:4, ' of ', TESTS); WriteLn;

  WriteLn('One left turn, moment by moment');
  Say('  ', 'The order comes at 0.0 seconds. Angles are in degrees: plus is left, minus is right. ' +
    'In the picture, O shows where the handlebar points, and | is straight on.');
  WriteLn;
  WriteLn(' seconds  handlebar    lean  direction   left                                 right');
  Rider.Load(Trained);
  LeftTurn := OneRide(TEST_SEED, Pi / 2, false, true, true);
  WriteLn; Say('  ', TurnText(LeftTurn)); WriteLn;

  WriteLn('Does every turn begin like this?');
  Say('  ', Format('Which way does the handlebar move first, in the %d test turns?', [TESTS]));
  Write('    away from the turn:   ', Free.Away:4);
  if Free.Away > 0 then Write(Format('   (on average by %.1f degrees, for %.1f seconds)', [Free.AwayAngle, Free.AwayTime]));
  WriteLn; WriteLn('    into the turn:        ', Free.Into:4);
  NoOrder := Test(Trained, false, false);
  Say('  ', Format('The same rides without an order: %d times to the one side, %d times to the other.', [NoOrder.Away, NoOrder.Into]) +
    BoolToStr(Free.Away > 1.5 * NoOrder.Away, ' So the order makes the difference, not the bumps in the road.', ''));
  WriteLn;

  WriteLn('Is this first move needed?');
  Say('  ', 'Now the first move is blocked: until half of the turn is done, the handlebar cannot point away from the turn.');
  Blocked := Test(Trained, true, true);
  WriteLn('    completed with a free handlebar:         ', Free.Done:4, ' of ', TESTS);
  WriteLn('    completed with the first move blocked:   ', Blocked.Done:4, ' of ', TESTS);
  WriteLn;
  Say('  ', 'Bumps can make the bicycle lean, too. In the blocked turns, when the order came:');
  WriteLn(Format('    it already leaned into the turn:   %3d turns, %3d of them completed', [Blocked.LeansIn, Blocked.LeansInDone]));
  WriteLn(Format('    it did not:                        %3d turns, %3d of them completed', [TESTS - Blocked.LeansIn, Blocked.Done - Blocked.LeansInDone]));
  WriteLn;
  Say('  ', 'Does practice help? A second network learns with the first move blocked from the beginning.'); WriteLn;
  Practised := Train(Seed, true);
  PractisedBlocked := Test(Practised, true, true);
  Write('    completed by the second network:         ', PractisedBlocked.Done:4, ' of ', TESTS, '   ');
  if Abs(PractisedBlocked.Done - Blocked.Done) <= TESTS div 10 then WriteLn('Practice made little difference.')
  else WriteLn(BoolToStr(PractisedBlocked.Done > Blocked.Done, 'Practice helped.', 'Practice did not help.'));
  WriteLn;

  WriteLn('What follows'); Say('  ', Conclusion(Free, Blocked)); WriteLn;
  SavePage('BicycleCountersteer.html', PageText('How does a bicycle turn left?', 'bicycleView', PageData(Trained, Free, Blocked), 'exampleNet'));
  Rider.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
