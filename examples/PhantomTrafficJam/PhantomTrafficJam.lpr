program PhantomTrafficJam;
(*
PhantomTrafficJam: a traffic jam without a cause. 22 cars drive in a circle. One driver brakes a little, the next one a little more, until
somebody has to stop. Can one single car calm the whole road?

That car is the white car. A small neural network drives it, trained to make all cars faster. The jam shrinks. With an ordinary driver in
the white car it comes back. A simple rule written by hand does the same work slightly better.

- Ordinary drivers: the Intelligent Driver Model (Treiber, Hennecke, Helbing 2000) plus small random noise.
- The network: own speed, gap and speed of the car ahead -> 12 tanh units -> the acceleration of the white car. It is trained by copying
  and mutation with TEvolutionary (neuralevolutionary.pas). A crash ends the drive and costs a penalty.
- The test: every driver of the white car gets the same road, the same start and the same noise, car by car and step by step.
- The page: PhantomTrafficJam.html runs the same road and the network in JavaScript (trafficview.js). A change of TRing or of a constant
  here needs the same change there.

Usage: PhantomTrafficJam [SEED [GENERATIONS]]      (1 and 120)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, StrUtils, Math, neuralnetwork, neuralvolume, neuralevolutionary, examplepage, examplenet;

{$R trafficview.res}

const
  CARS = 22;
  WHITE = 0;                       // the car that changes its driver
  DT = 0.1;                        // seconds per step
  CAR_LENGTH = 5.0;                // metres
  // The driver formula (Intelligent Driver Model)
  WISH_SPEED = 30.0; HEADWAY = 1.0; MIN_GAP = 2.0; ACC = 1.0; BRAKE = 1.5;
  HARDEST_BRAKE = 8.0;
  WHITE_ACC = 1.0; WHITE_BRAKE = 3.0;   // the network's acceleration stays within these
  STOPPED = 0.1; ROLLING = 1.0;    // m/s: a full stop is a fall below STOPPED after ROLLING

  INPUTS = 3; HIDDEN = 12;
  WEIGHTS = (INPUTS + 1) * HIDDEN + HIDDEN + 1;
  KIDS = 16;
  ROUNDS = 10;                     // every round has new training starts and smaller mutations
  FIRST_SIGMA = 0.25; LAST_SIGMA = 0.03;
  SCENES = 12;                     // training starts per round
  TRAIN_STEPS = 2000;
  JAM_STEPS = 3000;                // 300 s of ordinary drivers, in which the jam forms
  TEST_STEPS = 3000;                 // 300 s of comparison after that
  LATE = 1000;                     // the comparison leaves out its first 100 s
  CRASH_PENALTY = 10.0;
  NEAR_MISS = 1.0;                 // metres: coming closer than this costs a bit in training
  TESTS = 100;
  BEFORE_JAM = 400;                // the page starts this many steps before the first car stops
  // The hand-written rule, tuned like everything else on seeds from 101 on
  RULE_MEMORY = 15; RULE_CATCH_UP = 0.5; RULE_MIN_GAP = 3;
  TITLE = 'A traffic jam without a cause';
  PROBLEM = 'Sometimes the traffic stops, and nobody knows why: no accident, no traffic light, nothing blocks the road. Each driver only follows ' +
    'the car ahead. Can one single car calm the whole road?';

type
  TArm = (arDriver, arTrained, arUntrained, arRule);
  TGenome = record W: array[0..WEIGHTS - 1] of single; end;

  // Random numbers of one drive, apart from Random(), so that every arm meets the same noise.
  TNoise = object
    State: QWord;
    function Uniform(): double;
    function Gauss(): double;
  end;

  // Car i follows car i - 1; car 0 follows car CARS - 1.
  TRing = object
    Length, NoiseSize: double;
    X, V: array[0..CARS - 1] of double;      // metres driven (never wrapped), m/s
    Noise: TNoise;
    Steps, Stops: integer;
    Moving: array[0..CARS - 1] of boolean;
    Crashed: boolean;
    SmallestGap, SpeedSum: double;           // SpeedSum: mean speed of the cars, summed over steps
    RuleSpeed, RuleCommand: double;          // memory of the hand-written rule
    procedure Start(Seed: QWord; ALength, ANoise: double);
    procedure ResetCounts();
    function Gap(i: integer): double;
    procedure Step(WhiteAcceleration: double; IsWhiteSpecial: boolean);
    function RuleAcceleration(): double;
  end;

  TNetDriver = class
  private
    FNet: TNNet;
    FIn: TNNetVolume;
  public
    constructor Create();
    destructor Destroy(); override;
    procedure Load(const G: TGenome);
    procedure Save(out G: TGenome);
    function Acceleration(const Ring: TRing): double;
    property Net: TNNet read FNet;
  end;

  TCarEvolution = class(specialize TEvolutionary<TGenome>)
  public
    Sigma: double;
  protected
    procedure Mutate(var Element: TGenome); override;
    function Evaluation(var Element: TGenome): double; override;
  end;

  TTotals = record
    Speed: double;
    Stops, WithStops, Crashes, Back: integer;
  end;
  TComparison = array[TArm] of TTotals;

var
  Driver: TNetDriver;
  TrainingJams: array[0..SCENES - 1] of TRing;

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

function EquilibriumSpeed(Gap: double): double;
var lo, hi, mid: double; i: integer;
begin
  lo := 0; hi := WISH_SPEED;
  for i := 1 to 50 do
  begin
    mid := (lo + hi) / 2;
    if 1 - IntPower(mid / WISH_SPEED, 4) - Sqr((MIN_GAP + mid * HEADWAY) / Gap) > 0 then lo := mid else hi := mid;
  end;
  Result := lo;
end;

// Evenly spaced cars, all at the speed at which the formula neither brakes nor accelerates.
procedure TRing.Start(Seed: QWord; ALength, ANoise: double);
var i: integer;
begin
  Length := ALength; NoiseSize := ANoise;
  {$PUSH}{$Q-}{$R-} Noise.State := Seed * QWord($9E3779B97F4A7C15) + 88172645463325252; {$POP}
  for i := 1 to 20 do Noise.Uniform();
  for i := 0 to CARS - 1 do
  begin
    X[i] := -i * Length / CARS;
    V[i] := EquilibriumSpeed(Length / CARS - CAR_LENGTH);
    Moving[i] := true;
  end;
  Steps := 0; Crashed := false; RuleSpeed := V[0]; RuleCommand := V[0];
  ResetCounts();
end;

procedure TRing.ResetCounts();
begin
  Stops := 0; SmallestGap := 1e9; SpeedSum := 0;
end;

function TRing.Gap(i: integer): double;
begin
  if i = 0 then Result := X[CARS - 1] + Length - X[0] - CAR_LENGTH else Result := X[i - 1] - X[i] - CAR_LENGTH;
end;

procedure TRing.Step(WhiteAcceleration: double; IsWhiteSpecial: boolean);
var i: integer; a: array[0..CARS - 1] of double; g, Wish, Mean, NewV: double;
begin
  for i := 0 to CARS - 1 do
  begin
    if IsWhiteSpecial and (i = WHITE) then a[i] := EnsureRange(WhiteAcceleration, -WHITE_BRAKE, WHITE_ACC)
    else
    begin
      g := Max(Gap(i), 0.1);
      Wish := MIN_GAP + Max(0, V[i] * HEADWAY + V[i] * (V[i] - V[(i + CARS - 1) mod CARS]) / (2 * Sqrt(ACC * BRAKE)));
      a[i] := Max(-HARDEST_BRAKE, ACC * (1 - Sqr(Sqr(V[i] / WISH_SPEED)) - Sqr(Wish / g)));
    end;
    a[i] := a[i] + NoiseSize * Noise.Gauss();       // the white car's pedal shakes as much as everybody's
  end;
  Mean := 0;
  for i := 0 to CARS - 1 do
  begin
    NewV := Max(0, V[i] + a[i] * DT);
    X[i] := X[i] + (V[i] + NewV) / 2 * DT;
    V[i] := NewV;
    Mean := Mean + NewV / CARS;
    if NewV > ROLLING then Moving[i] := true
    else if Moving[i] and (NewV < STOPPED) then begin Moving[i] := false; Inc(Stops); end;
  end;
  for i := 0 to CARS - 1 do
  begin
    g := Gap(i);
    if g < SmallestGap then SmallestGap := g;
    if g <= 0 then Crashed := true;
  end;
  SpeedSum := SpeedSum + Mean;
  Inc(Steps);
  RuleSpeed := RuleSpeed + (V[WHITE] - RuleSpeed) * DT / RULE_MEMORY;
end;

// Hand-written: hold your own average speed of the last while, a little more when the gap is big, less when it is
// small. After the "PI with saturation" controller of Stern et al. (2018).
function TRing.RuleAcceleration(): double;
var g, Target, Safe, Alpha, Beta, Lead: double;
begin
  g := Gap(WHITE); Lead := V[CARS - 1];
  Target := RuleSpeed + RULE_CATCH_UP * EnsureRange((g - 7) / 23, 0, 1);
  Safe := Max(2 * (V[WHITE] - Lead), RULE_MIN_GAP);
  Alpha := EnsureRange((g - Safe) / 2, 0, 1);
  Beta := 1 - Alpha / 2;
  RuleCommand := Beta * (Alpha * Target + (1 - Alpha) * Lead) + (1 - Beta) * RuleCommand;
  Result := (RuleCommand - V[WHITE]) / 0.5;
end;

constructor TNetDriver.Create();
begin
  inherited Create();
  FNet := TNNet.Create();
  FNet.AddLayer(TNNetInput.Create(1, 1, INPUTS));
  FNet.AddLayer(TNNetFullConnect.Create(HIDDEN));      // hyperbolic tangent
  FNet.AddLayer(TNNetFullConnectLinear.Create(1));
  FIn := TNNetVolume.Create(1, 1, INPUTS);
end;

destructor TNetDriver.Destroy();
begin
  FIn.Free; FNet.Free;
  inherited Destroy();
end;

procedure TNetDriver.Load(const G: TGenome);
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

procedure TNetDriver.Save(out G: TGenome);
var l, n, i, k: integer;
begin
  k := 0;
  for l := 1 to 2 do for n := 0 to FNet.Layers[l].Neurons.Count - 1 do with FNet.Layers[l].Neurons[n] do
  begin
    for i := 0 to Weights.Size - 1 do begin G.W[k] := Weights.FData[i]; Inc(k); end;
    G.W[k] := BiasWeight; Inc(k);
  end;
end;

function TNetDriver.Acceleration(const Ring: TRing): double;
begin
  FIn.FData[0] := (Ring.V[WHITE] - 4) / 4;
  FIn.FData[1] := Min(Ring.Gap(WHITE), 60) / 15 - 1;
  FIn.FData[2] := (Ring.V[CARS - 1] - 4) / 4;
  FNet.Compute(FIn);
  Result := FNet.GetLastLayer().Output.FData[0];
end;

// One step with Arm in the white car.
procedure Drive(var Ring: TRing; Arm: TArm);
begin
  case Arm of
    arDriver: Ring.Step(0, false);
    arRule: Ring.Step(Ring.RuleAcceleration(), true);
    else Ring.Step(Driver.Acceleration(Ring), true);
  end;
end;

procedure TCarEvolution.Mutate(var Element: TGenome);
var i: integer;
begin
  for i := 0 to WEIGHTS - 1 do Element.W[i] := Element.W[i] + RandG(0, Sigma);
end;

// Mean speed of all cars over the training starts, each from inside its jam.
function TCarEvolution.Evaluation(var Element: TGenome): double;
var s, t: integer; Ring: TRing;
begin
  Driver.Load(Element);
  Result := 0;
  for s := 0 to SCENES - 1 do
  begin
    Ring := TrainingJams[s];
    for t := 1 to TRAIN_STEPS do
    begin
      Drive(Ring, arTrained);
      if Ring.Crashed then break;
    end;
    Result := Result + (Ring.SpeedSum / TRAIN_STEPS - Max(0, NEAR_MISS - Ring.SmallestGap)) / SCENES;
    if Ring.Crashed then Result := Result - CRASH_PENALTY / SCENES;
  end;
end;

procedure RandomRing(out Ring: TRing; Seed: QWord);
var N: TNoise;
begin
  {$PUSH}{$Q-}{$R-} N.State := Seed * QWord($D1342543DE82EF95) + 12345678910111; {$POP}
  N.Uniform(); N.Uniform(); N.Uniform();
  Ring.Start(Seed, 230 + 30 * N.Uniform(), 0.1 + 0.2 * N.Uniform());
end;

function TestSeed(Seed, k: integer): QWord;
begin
  Result := 1000000 + QWord(Seed) * 1000 + k;
end;

// Drives Ring for JAM_STEPS with ordinary drivers only: before the comparison a jam forms, after it the jam may come back.
procedure DriveOrdinary(var Ring: TRing; CountFrom: integer);
var t: integer;
begin
  for t := 1 to JAM_STEPS do
  begin
    if t = CountFrom + 1 then Ring.ResetCounts();
    Ring.Step(0, false);
  end;
end;

// The comparison: the jam, then TEST_STEPS with Arm, all counts without its first LATE steps.
procedure Compare(var Ring: TRing; Arm: TArm);
var t, i: integer;
begin
  Ring.RuleSpeed := 0;
  for i := 0 to CARS - 1 do Ring.RuleSpeed := Ring.RuleSpeed + Ring.V[i] / CARS;
  Ring.RuleCommand := Ring.V[WHITE];
  for t := 1 to TEST_STEPS do
  begin
    if t = LATE + 1 then Ring.ResetCounts();
    Drive(Ring, Arm);
    if Ring.Crashed then exit;
  end;
end;

// Does the white car with this driver calm the road: faster than with an ordinary driver, and nearly never a crash?
function IsCalming(const Comparison: TComparison; Arm: TArm): boolean;
begin
  Result := (Comparison[Arm].Speed > Comparison[arDriver].Speed + 0.5) and (Comparison[Arm].Crashes * 20 <= TESTS);
end;

// Every arm on the same TESTS starts, none of which was used in training. Speeds are means over the drives without a crash.
procedure PrintComparison(Seed: integer; const Start, Best: TGenome; out Comparison: TComparison);
const NAMES: array[TArm] of string = ('ordinary driver', 'network', '', 'simple rule');
var k: integer; Arm: TArm; Ring: TRing; Tot: TTotals;
begin
  WriteLn('The test');
  Say('  ', Format('%d new drives for each driver of the white car. Each begins in traffic with ordinary drivers only; the counting begins %d s ' +
    'after the white car gets its driver. The simple rule was written by hand: keep to your own average speed of the last %d s.',
    [TESTS, Round(LATE * DT), RULE_MEMORY]));
  WriteLn;
  WriteLn('    who drives         average speed    drives in which     drives with');
  WriteLn('    the white car      of all cars      a car had to stop   a crash');
  WriteLn('                       (high is good)   (low is good)       (low is good)');
  for Arm := Low(TArm) to High(TArm) do
  begin
    if Arm = arUntrained then Driver.Load(Start) else Driver.Load(Best);
    FillChar(Tot, SizeOf(Tot), 0);
    for k := 0 to TESTS - 1 do
    begin
      RandomRing(Ring, TestSeed(Seed, k));
      DriveOrdinary(Ring, 0);
      Compare(Ring, Arm);
      Inc(Tot.Crashes, Ord(Ring.Crashed)); Inc(Tot.WithStops, Ord(Ring.Stops > 0)); Tot.Stops := Tot.Stops + Ring.Stops;
      if Ring.Crashed then continue;
      Tot.Speed := Tot.Speed + Ring.SpeedSum / (TEST_STEPS - LATE);
      DriveOrdinary(Ring, LATE);                   // an ordinary driver again
      Inc(Tot.Back, Ord(Ring.Stops > 0));
    end;
    k := Max(1, TESTS - Tot.Crashes);
    Tot.Speed := Tot.Speed / k * 3.6;
    Comparison[Arm] := Tot;
    if Arm <> arUntrained then WriteLn(Format('    %-17s %6.1f km/h %14d %18d', [NAMES[Arm], Tot.Speed, Tot.WithStops, Tot.Crashes]));
  end;
  WriteLn;
  with Comparison[arUntrained] do
    Say('  ', Format('Without practice the network crashes in %d drives', [Crashes]) +
      IfThen(Crashes = TESTS, '.', IfThen(Speed < 1, ' and stands still in the others.', Format('; in the others all cars drive %.1f km/h.', [Speed]))));
  with Comparison[arTrained] do
    if Crashes < TESTS then
      Say('  ', Format('When an ordinary driver follows the network in the white car, cars have to stop again in %d of %d drives.',
        [Back, TESTS - Crashes]));
  WriteLn;
end;

// What the test of this run shows, and no more.
procedure PrintConclusion(const Comparison: TComparison);
var Network, Rule: TTotals;
begin
  Network := Comparison[arTrained]; Rule := Comparison[arRule];
  WriteLn('What follows');
  if IsCalming(Comparison, arTrained) then
  begin
    Say('  ', Format('One single car can make a whole road faster: all cars drive %.1f instead of %.1f km/h. ', [Network.Speed, Comparison[arDriver].Speed]) +
      IfThen(Network.WithStops = 0, 'No car had to stop any more.', IfThen(Network.WithStops = TESTS,
        'But the jams do not disappear: a car still had to stop in every drive.',
        Format('But not every jam disappears: in %d of %d drives a car still had to stop.', [Network.WithStops, TESTS]))));
    if (Rule.Speed > Network.Speed) and (Rule.Crashes <= Network.Crashes) then
      Say('  ', 'The simple rule does it ' + IfThen(Rule.Speed < Network.Speed + 1, 'slightly ') + 'better. But people had to find that rule first; the network found its way by trial and error.');
  end
  else
  begin
    Say('  ', 'In this run the network did not learn to calm the traffic. More practice may help.');
    if IsCalming(Comparison, arRule) then
      Say('  ', Format('But one single car can do it: with the simple rule all cars drive %.1f instead of %.1f km/h.', [Rule.Speed, Comparison[arDriver].Speed]));
  end;
  WriteLn;
end;

// The road as one line: a digit is a car and its speed in m/s, N is the white car with the network.
function RoadText(const Ring: TRing; HasNetwork: boolean): string;
const COLUMNS = 80;
var i, c: integer; Place: double;
begin
  Result := StringOfChar('.', COLUMNS);
  for i := CARS - 1 downto 0 do
  begin
    Place := Ring.X[i] / Ring.Length;
    c := Min(COLUMNS, 1 + Trunc((Place - Floor(Place)) * COLUMNS));
    if HasNetwork and (i = WHITE) then Result[c] := 'N' else Result[c] := Chr(Ord('0') + Min(9, Trunc(Ring.V[i])));
  end;
end;

// One drive as text: ordinary drivers, then the network in the white car, then an ordinary driver again.
procedure PrintDrive(Seed: integer; const Best: TGenome);
const
  ENDS: array[0..2] of integer = (2400, 3900, 5000);
  LINES: array[0..9] of integer = (0, 1800, 2300, 2500, 2800, 3100, 3800, 4000, 4600, 4900);
  HEADS: array[0..2] of string = ('Ordinary drivers in all cars:', 'The network drives the white car:', 'An ordinary driver in the white car again:');
  MINUTE = 600;
  BEGINNING = 300;                 // steps in which the white car may still stand in the old jam
var Ring: TRing; t, i, Phase, Line, Began, Standing, MostStanding: integer; Gaps: array[0..2] of double; SomeStood, WhiteStood: boolean;
begin
  Driver.Load(Best);
  RandomRing(Ring, TestSeed(Seed, 0));
  WriteLn('One drive');
  Say('  ', 'Each line is the whole circle at one moment; the cars drive to the right. A digit is a car and its speed in metres per second: ' +
    '0 stands still. N is the white car with the network.');
  t := 0; Line := 0;
  for Phase := 0 to 2 do
  begin
    WriteLn;
    WriteLn('  ', HEADS[Phase]);
    Began := t; Gaps[Phase] := 0; SomeStood := false; WhiteStood := false; MostStanding := 0;
    while (t < ENDS[Phase]) and not Ring.Crashed do
    begin
      if t = ENDS[Phase] - MINUTE then begin Ring.ResetCounts(); MostStanding := 0; end;
      if (Line <= High(LINES)) and (t = LINES[Line]) then
      begin
        WriteLn(t div 10:5, ' s ', RoadText(Ring, Phase = 1));
        Inc(Line);
      end;
      if Phase = 1 then Drive(Ring, arTrained) else Drive(Ring, arDriver);
      Inc(t);
      Gaps[Phase] := Gaps[Phase] + Ring.Gap(WHITE);
      Standing := 0;
      for i := 0 to CARS - 1 do if Ring.V[i] < STOPPED then Inc(Standing);
      MostStanding := Max(MostStanding, Standing);
      if t > Began + BEGINNING then
      begin
        SomeStood := SomeStood or (Standing > 0);
        WhiteStood := WhiteStood or (Ring.V[WHITE] < STOPPED);
      end;
    end;
    if Ring.Crashed then
    begin
      Say('  ', Format('Crash after %d s! The drive ends here.', [t div 10]));
      break;
    end;
    Gaps[Phase] := Gaps[Phase] / (t - Began);
    Say('  ', Format('The last minute: %.1f km/h on average, ', [Ring.SpeedSum / MINUTE * 3.6]) +
      IfThen(MostStanding = 0, 'and no car stood still.', Format('and up to %d cars stood still at the same time.', [MostStanding])));
    if (Phase = 0) and (MostStanding > 0) then
      Say('  ', 'Nobody caused this jam: one driver braked a little, the next one a little more, until somebody had to stop.');
    if (Phase = 1) and (Gaps[1] > Gaps[0] + 1) and (Ring.SpeedSum > ROLLING * MINUTE) then
      Say('  ', Format('The white car kept a bigger gap: %.0f m on average, not %.0f m.', [Gaps[1], Gaps[0]]) +
        IfThen(SomeStood and not WhiteStood, ' With this gap it could roll on slowly while other cars stood.'));
  end;
  WriteLn;
end;

procedure PrintProblem(Generations: integer);
begin
  WriteLn(TITLE);
  WriteLn;
  WriteLn('The problem');
  Say('  ', PROBLEM);
  WriteLn;
  WriteLn('The practice (some minutes)');
  Say('  ', Format('%d cars drive in a circle. A small neural network drives one of them, the white car. It sees its own speed, the gap and the speed of ' +
    'the car ahead, and decides how much to accelerate or to brake.', [CARS]));
  Say('  ', 'It learns by trial and error: small random changes make new versions, and the best one goes on. The best one makes ALL cars fast, not only ' +
    'the white one, and does not crash.');
  WriteLn;
  Write('  ', Generations div ROUNDS * ROUNDS * KIDS, ' versions try to calm the traffic ');
end;

// The state of a test ring shortly before its first jam: the ring of PrintDrive, or the next one if that does not jam in time.
function RingBeforeJam(Seed: integer): string;
var Ring: TRing; Places, Speeds: string; i, First, Test: integer;
begin
  Test := -1;
  repeat
    Inc(Test);
    RandomRing(Ring, TestSeed(Seed, Test));
    while (Ring.Stops = 0) and (Ring.Steps < JAM_STEPS) do Ring.Step(0, false);
  until (Ring.Stops > 0) or (Test = TESTS - 1);
  First := Ring.Steps - BEFORE_JAM;
  RandomRing(Ring, TestSeed(Seed, Test));
  while Ring.Steps < First do Ring.Step(0, false);
  Places := ''; Speeds := '';
  for i := 0 to CARS - 1 do
  begin
    AddItem(Places, JsonNumber(Ring.X[i], 15));
    AddItem(Speeds, JsonNumber(Ring.V[i], 17));
  end;
  Result := '{"length":' + JsonNumber(Ring.Length, 15) + ',"noiseSize":' + JsonNumber(Ring.NoiseSize, 17) +
    ',"noiseState":"' + IntToStr(Ring.Noise.State) + '","places":[' + Places + '],"speeds":[' + Speeds + ']}';
end;

function PageData(Seed: integer; const Best: TGenome; const Comparison: TComparison): string;
var Results: string; Arm: TArm;
begin
  Results := '';
  for Arm in [arDriver, arTrained, arRule] do with Comparison[Arm] do
    AddItem(Results, '{"speed":' + JsonNumber(Speed, 1) + ',"crashes":' + IntToStr(Crashes) +
      ',"withStops":' + IntToStr(WithStops) + ',"back":' + IntToStr(Back) + ',"isCalming":' + BoolToStr(IsCalming(Comparison, Arm), 'true', 'false') + '}');
  Driver.Load(Best);
  Result := '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) + ',"net":' + JsonNet(Driver.Net) + ',"ring":' + RingBeforeJam(Seed) +
    ',"drives":' + IntToStr(TESTS) + ',"results":[' + Results + ']}';
end;

var
  Evolution: TCarEvolution;
  Comparison: TComparison;
  Start, Best: TGenome;
  Seed, Generations, Round, s: integer;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1);
  Generations := StrToIntDef(ParamStr(2), 120);
  PrintProblem(Generations);
  RandSeed := Seed;
  Driver := TNetDriver.Create();
  Driver.Save(Start);
  Evolution := TCarEvolution.Create(False, KIDS);
  Best := Start;
  for Round := 0 to ROUNDS - 1 do
  begin
    for s := 0 to SCENES - 1 do
    begin
      RandomRing(TrainingJams[s], QWord(Seed) * 1000 + Round * SCENES + s);
      DriveOrdinary(TrainingJams[s], 0);
      TrainingJams[s].ResetCounts();
    end;
    Evolution.Sigma := FIRST_SIGMA * Power(LAST_SIGMA / FIRST_SIGMA, Round / (ROUNDS - 1));
    Best := Evolution.Evolve(Best, Generations div ROUNDS);
    Write('.');
  end;
  WriteLn(' done.');
  WriteLn;
  PrintDrive(Seed, Best);
  PrintComparison(Seed, Start, Best, Comparison);
  PrintConclusion(Comparison);
  WriteLn('Choose the driver of the white car yourself.');
  SavePage('PhantomTrafficJam.html', PageText(TITLE, 'trafficView', PageData(Seed, Best, Comparison), 'exampleNet'));
  Evolution.Free; Driver.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
