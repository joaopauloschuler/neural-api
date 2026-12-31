program CantTickleYourself;
(*
CantTickleYourself: why can't you tickle yourself? A body is touched all day long, by itself and by others. It has to notice what is not its own
doing. Here a hippo does that with a small network. It knows what it tells its own hand to do, and it feels its belly. From this the network works
out which touch to expect, a tenth of a second before it comes. The surprise is the difference between the expected and the felt touch, and it
stands here for tickling. The network never stops learning.

- The normal case: the hippo's own hand does not tickle, a monkey's hand does.
- A robot repeats what the hippo's hand does, a fifth of a second late: it tickles.
- After an hour with the robot this is reversed: the robot does not tickle, its own hand does, because it comes too early. Twenty minutes with its
  own hand set that right. Blakemore et al. (1999) and Kilteni et al. (2019) found similar things in people.

- The skin: 37 cells on a disc. A hand presses a soft spot on it; it strokes and pats from place to place.
- The network: the last 0.6 s of commands and 0.1 s of feeling, 110 numbers -> 96 tanh units -> 37 numbers, what the cells will feel.
- The learning: online, two small steps of Adam a second, from moments of the last two minutes.
- For comparison: a second hippo with the same life, whose network is not told what its own hand will do.

It also writes the page CantTickleYourself.html, in which the networks of the first hippo run in the browser and the visitor can stroke it, too.

Usage: CantTickleYourself [SEED]

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
{$R tickleview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  TICK = 0.05;                     // seconds; one guess
  WAY_OUT = 2;                     // ticks from a command to the hand
  WAY_IN = 2;                      // ticks from the skin to the head
  MEMORY = 12;                     // ticks of its own commands that the network gets
  FELT = 2;                        // and of what the skin felt
  CELLS = 37;                      // on the skin of the belly, a disc of radius 1
  WIDTH = 0.24;                    // of a touch
  INPUTS = 3 * MEMORY + FELT * CELLS; HIDDEN = 96;
  RATE = 0.001; BATCH = 32;        // one step of learning: that many moments out of the last ones
  LATELY = 2400;                   // ticks it learns from: the last two minutes
  EVERY = 10;                      // ticks between two steps of learning
  PAST = 32;                       // ticks that are kept
  LATE = 4;                        // ticks the robot is behind the hippo's own hand
  CHILDHOOD = 10;                  // hours, three quarters of it with its own hand, the rest with the monkey

type
  TWho = (wOwn, wMonkey, wRobot);
  TTouch = record X, Y, Press: double; end;                     // a place on the belly; Press 0: not there
  TSkin = array[0..CELLS - 1] of single;

  // A hand with a feather: strokes and pats from place to place for some seconds, then a rest.
  THand = object
    Now, From, Goal: TTouch;
    At, Long, Stay, Bout: double;                               // seconds: since the last place, for the way, there, until the rest
    Lift: boolean;
    procedure Rest(Seconds: double);
    procedure Next();
    procedure Step(Busy: boolean);
  end;

  TBody = class
  private
    FNet: TNNet;
    FIn, FWant: TNNetVolume;
    FThen: array[0..LATELY - 1] of record Known: array[0..INPUTS - 1] of single; Felt: TSkin; end;
    FKnown: integer;
    procedure Learn();
  public
    Mute, Learns: boolean;
    Own, Other: THand;
    Command: array[0..PAST - 1] of TTouch;                      // by tick
    Skin: array[0..PAST - 1] of TSkin;
    Clock: integer;
    Guess: TSkin;                                               // made now, for the touch in WAY_OUT ticks
    Touch: TTouch;                                              // that touch
    Wrong, Strong: double;                                      // squared errors and squared touch of this tick
    constructor Create();
    destructor Destroy(); override;
    procedure Calm(Rest: double);
    procedure Step(Who: TWho);
    function Test(Who: TWho; Minutes: double; out Lag: integer): double;
  end;

var Cell: array[0..CELLS - 1] of record X, Y: double; end;

procedure PlaceCells();
var row, col, n: integer; x, y: double;
begin
  n := 0;
  for row := -3 to 3 do for col := -6 to 6 do
  begin
    x := (col + row / 2) / 3; y := row * Sqrt(3) / 6;
    if (Abs(row) + Abs(col + row) + Abs(col) <= 6) and (n < CELLS) then begin Cell[n].X := x; Cell[n].Y := y; Inc(n); end;
  end;
  if n <> CELLS then raise Exception.CreateFmt('%d cells', [n]);
end;

// ---- hands ----------------------------------------------------------------------------------------------------------------------

procedure THand.Rest(Seconds: double);
begin
  Now.X := 0; Now.Y := 0; Now.Press := 0; From := Now; Goal := Now; At := 0; Long := 0; Stay := Seconds; Bout := 0; Lift := true;
end;

procedure THand.Next();
var r, a: double;
begin
  From := Now; At := 0;
  if Bout < 0 then begin Goal := Now; Goal.Press := 0; Long := 0.3; Stay := 0.5 + 1.5 * Random; Bout := 0; Lift := true; exit; end;
  if Bout = 0 then Bout := 2 + 4 * Random;
  repeat
    r := 0.85 * Sqrt(Random); a := 2 * Pi * Random; Goal.X := r * Cos(a); Goal.Y := r * Sin(a);
    r := Sqrt(Sqr(Goal.X - Now.X) + Sqr(Goal.Y - Now.Y));
  until r > 0.35;
  Goal.Press := 0.7 + 0.3 * Random; Long := 0.20 + 0.20 * r; Stay := 0.12 * Random;
  Lift := (Now.Press = 0) or (Random < 0.35);                   // a pat; else a stroke
end;

procedure THand.Step(Busy: boolean);
var k, s: double;
begin
  if not Busy then begin s := Max(0, Now.Press - TICK / 0.15); From := Now; Goal := Now; Now.Press := s; Goal.Press := 0; At := 0; Long := 0; Stay := 0.3; Bout := 0; exit; end;
  At := At + TICK; if Bout > 0 then Bout := Bout - TICK;
  if At > Long + Stay then Next();
  if Long <= 0 then exit;
  k := EnsureRange(At / Long, 0, 1); s := k * k * k * (10 + k * (6 * k - 15));                   // the smoothest way (minimum jerk)
  Now.X := From.X + (Goal.X - From.X) * s; Now.Y := From.Y + (Goal.Y - From.Y) * s;
  if not Lift then Now.Press := From.Press + (Goal.Press - From.Press) * s
  else if Goal.Press = 0 then Now.Press := From.Press * (1 - s)
  else Now.Press := Max(From.Press * Max(0, 1 - 3 * k), Goal.Press * EnsureRange((k - 0.7) / 0.3, 0, 1));
end;

// ---- the body and its brain ----------------------------------------------------------------------------------------------------------------

constructor TBody.Create();
var i: integer;
begin
  inherited Create();
  FNet := TNNet.Create();
  FNet.AddLayer(TNNetInput.Create(INPUTS));
  FNet.AddLayer(TNNetFullConnect.Create(HIDDEN));               // hyperbolic tangent
  FNet.AddLayer(TNNetFullConnectLinear.Create(CELLS));
  FNet.Layers[2].MulWeights(0.1);                               // a newborn guesses nearly nothing
  FNet.SetLearningRate(RATE, 0); FNet.SetL2Decay(0); FNet.SetBatchUpdate(true);
  for i := 1 to 2 do FNet.Layers[i].InitAdam(0.9, 0.999, 1E-8);
  FNet.ClearDeltas();
  FIn := TNNetVolume.Create(INPUTS); FWant := TNNetVolume.Create(CELLS);
  FKnown := 0; Learns := true; Mute := false; Calm(0.5);
end;

destructor TBody.Destroy();
begin
  FIn.Free; FWant.Free; FNet.Free;
  inherited Destroy();
end;

// Nobody touches it, nothing was felt.
procedure TBody.Calm(Rest: double);
begin
  Clock := 0; Own.Rest(Rest); Other.Rest(Rest);
  FillChar(Command, SizeOf(Command), 0); FillChar(Skin, SizeOf(Skin), 0);
end;

procedure TBody.Learn();
var b: integer;
begin
  if FKnown < BATCH then exit;
  for b := 1 to BATCH do with FThen[Random(Min(FKnown, LATELY))] do
  begin
    Move(Known, FIn.FData[0], SizeOf(Known)); Move(Felt, FWant.FData[0], SizeOf(Felt));
    FNet.Compute(FIn); FNet.Backpropagate(FWant);
  end;
  FNet.CalcAdamDelta(); FNet.UpdateWeightsAdam(); FNet.ClearDeltas();
end;

procedure TBody.Step(Who: TWho);
var i, k, n: integer; p: TTouch;
begin
  Inc(Clock); Own.Step(Who <> wMonkey); Other.Step(Who = wMonkey);
  Command[Clock mod PAST] := Own.Now;
  // the guess
  n := 0; FIn.Fill(0);
  for i := 0 to MEMORY - 1 do
  begin
    p := Command[(Clock - i + PAST) mod PAST];
    if not Mute then begin FIn.FData[n] := p.X * p.Press; FIn.FData[n + 1] := p.Y * p.Press; FIn.FData[n + 2] := p.Press; end;
    Inc(n, 3);
  end;
  for i := 0 to FELT - 1 do for k := 0 to CELLS - 1 do begin FIn.FData[n] := Skin[(Clock - WAY_IN - i + PAST) mod PAST][k]; Inc(n); end;
  FNet.Compute(FIn);
  for k := 0 to CELLS - 1 do Guess[k] := FNet.GetLastLayer().Output.FData[k];
  // the touch that it is about
  case Who of
    wOwn: Touch := Own.Now;
    wRobot: Touch := Command[(Clock - Late + PAST) mod PAST];
    wMonkey: Touch := Other.Now;
  end;
  Wrong := 0; Strong := 0;
  for k := 0 to CELLS - 1 do
  begin
    FWant.FData[k] := Touch.Press * Exp(-(Sqr(Cell[k].X - Touch.X) + Sqr(Cell[k].Y - Touch.Y)) / (2 * WIDTH * WIDTH));
    Skin[(Clock + WAY_OUT) mod PAST][k] := FWant.FData[k];
    Wrong := Wrong + Sqr(Guess[k] - FWant.FData[k]); Strong := Strong + Sqr(FWant.FData[k]);
  end;
  if Strong < 0.01 then Wrong := 0;                             // without a touch there is no surprise
  if not Learns then exit;
  Move(FIn.FData[0], FThen[FKnown mod LATELY].Known, SizeOf(FThen[0].Known)); Move(FWant.FData[0], FThen[FKnown mod LATELY].Felt, SizeOf(TSkin));
  Inc(FKnown); if FKnown mod EVERY = 0 then Learn();
end;

// The surprise over some minutes without learning: 0: every touch as expected, 1: as if no touch had been expected. Lag: how many ticks
// later than the touch comes it is expected. Afterwards the hippo is as it was.
function TBody.Test(Who: TWho; Minutes: double; out Lag: integer): double;
const REACH = 8;
var i, j, k: integer; w, s: double; was: boolean; luck: integer; Off: array[-REACH..REACH] of double; Before: array[-REACH..REACH] of TSkin;
begin
  luck := Random(MaxInt); was := Learns; Learns := false; RandSeed := 900000; Calm(0.5); w := 0; s := 0;
  FillChar(Off, SizeOf(Off), 0); FillChar(Before, SizeOf(Before), 0);                            // the last guesses
  for i := 1 to Round(Minutes * 60 / TICK) do
  begin
    Step(Who); w := w + Wrong; s := s + Strong;
    for j := REACH downto -REACH + 1 do Before[j] := Before[j - 1];
    Before[-REACH] := Guess;
    for j := -REACH to REACH do for k := 0 to CELLS - 1 do Off[j] := Off[j] + Sqr(Before[j][k] - Skin[(Clock + WAY_OUT - REACH + PAST) mod PAST][k]);
  end;
  Lag := -REACH; for j := -REACH to REACH do if Off[j] < Off[Lag] then Lag := j;
  Lag := -Lag; Result := w / s; Learns := was; RandSeed := luck; Calm(0.5);
end;

// ---- a life ---------------------------------------------------------------------------------------------------------------------

const MINUTES: array[0..4] of integer = (0, 1, 5, 20, 60);       // when the hippo is tested, with the robot and then with its own hand
  AN_HOUR = 4; TWENTY = 3;                                      // places in MINUTES
  SMALL = 0.2; LARGE = 0.5;                                     // surprise: below SMALL it does not tickle, from LARGE on it tickles

type TSurprise = record Own, Monkey, Robot: double; Lag: integer; end;

var
  Body: TBody;
  Latest: TSurprise;                                            // of the last test
  Stages: string;                                               // for the page: the life of the first hippo

procedure Live(Who: TWho; Seconds: integer);
var i: integer;
begin
  for i := 1 to Round(Seconds / TICK) do Body.Step(Who);
end;

procedure TestAll();
var none: integer;
begin
  Latest.Own := Body.Test(wOwn, 10, Latest.Lag); Latest.Robot := Body.Test(wRobot, 10, none); Latest.Monkey := Body.Test(wMonkey, 10, none);
end;

function Percent(Surprise: double): string;
begin
  Result := Format('%d %%', [Round(100 * Surprise)]);
end;

procedure Row(const Name: string; Left, Right: double);
begin
  WriteLn(Format('    %-34s%8s%12s', [Name, Percent(Left), Percent(Right)])); Flush(Output);
end;

procedure AddStage(Minutes: integer);
begin
  AddItem(Stages, Format('{"minutes":%d,"lag":%d,"surprise":[%s,%s,%s],"net":%s}', [Minutes, Latest.Lag, JsonNumber(Latest.Own, 4), JsonNumber(Latest.Monkey, 4),
    JsonNumber(Latest.Robot, 4), JsonNet(Body.FNet)]));
end;

procedure GrowUp(Seed: integer; Mute: boolean);
var i: integer;
begin
  RandSeed := Seed; Body := TBody.Create(); Body.Mute := Mute;
  TestAll(); if not Mute then Row('before it has learned anything', Latest.Own, Latest.Monkey);
  for i := 1 to CHILDHOOD * 360 do if Random < 0.75 then Live(wOwn, 10) else Live(wMonkey, 10);
  TestAll(); if Mute then exit;
  Row(Format('after %d hours', [CHILDHOOD]), Latest.Own, Latest.Monkey); AddStage(0);
end;

// Lets the time up to MINUTES[Last] pass, with tests on the way. The page gets them all, the table those with the robot after the first minute.
procedure Practise(Who: TWho; Last: integer);
var n: integer;
begin
  for n := 1 to Last do
  begin
    Live(Who, (MINUTES[n] - MINUTES[n - 1]) * 60); TestAll();
    if Body.Mute then continue;
    AddStage(MINUTES[n]);
    if (Who = wRobot) and (n > 1) then Row(Format('after %d minutes', [MINUTES[n]]), Latest.Robot, Latest.Own);
  end;
end;

function Tickles(const Who: string; Surprise: double): string;
begin
  if Surprise < SMALL then Result := Who + ' does not tickle.' else if Surprise < LARGE then Result := Who + ' tickles a little.' else Result := Who + ' tickles.';
end;

// True if the robot and the hippo's own hand changed places.
function FirstHippo(Seed: integer): boolean;
var Grown, Hour: TSurprise; Told: string;
begin
  WriteLn('The normal case');
  Say('  ', Format('The hippo grows up: %d hours of strokes, three quarters of them by its own hand, the others by the monkey.', [CHILDHOOD]));
  WriteLn('    surprise at:                      own hand      monkey');
  GrowUp(Seed, false); Grown := Latest;
  Told := Tickles('Its own hand', Grown.Own) + ' ' + Tickles('The monkey', Grown.Monkey);
  if (Grown.Own < SMALL) and (Grown.Monkey >= LARGE) then Told := Told + ' So the hippo notices what is not its own doing.';
  Say('  ', Told);

  WriteLn; WriteLn('Something new: a robot');
  Say('  ', Format('The hippo now strokes a small pink disc, and a robot repeats every movement on the belly, %.1f s later. Surprise at the robot: %s.', [LATE * TICK, Percent(Grown.Robot)]));
  Told := Tickles('The robot', Grown.Robot);
  if Grown.Robot >= LARGE then
  begin
    Told := Told + ' Yet it only does what the hippo itself does.';
    if Grown.Lag = 0 then Told := Told + ' But the hippo expects the touch at once, and it comes late.';
  end;
  Say('  ', Told);

  WriteLn; WriteLn('An hour with the robot');
  Say('  ', 'The network goes on learning. Can the hippo get used to the robot?');
  WriteLn('    surprise at:                         robot    own hand');
  Row('before', Grown.Robot, Grown.Own);
  Practise(wRobot, AN_HOUR); Hour := Latest;
  Told := Tickles('The robot', Hour.Robot) + ' ' + Tickles('Its own hand', Hour.Own);
  if (Hour.Own >= SMALL) and (Hour.Lag > 0) then
    Told := Told + Format(' The hippo now expects each touch about %.2f s late, as from the robot, so its own hand comes too early.', [Hour.Lag * TICK]);
  Say('  ', Told);

  WriteLn; WriteLn('Then 20 minutes with its own hand, without the robot');
  Practise(wOwn, TWENTY);
  Say('  ', Format('Surprise now: robot %s, own hand %s. ', [Percent(Latest.Robot), Percent(Latest.Own)]) + Tickles('The robot', Latest.Robot) + ' ' + Tickles('Its own hand', Latest.Own));

  Result := (Grown.Own < SMALL) and (Grown.Robot >= LARGE) and (Hour.Robot < SMALL) and (Hour.Own >= LARGE);
  Body.Free;
end;

// The same life, but the network is not told what its own hand will do.
procedure SecondHippo(Seed: integer);
var Told: string;
begin
  WriteLn; WriteLn('Does the hippo need to know what it tells its hand?');
  Say('  ', 'A second hippo has the same life, but its network is not told. It only feels its belly.'); Flush(Output);
  GrowUp(Seed, true); Practise(wRobot, AN_HOUR);
  Told := Format('Surprise after the hour with the robot: own hand %s, monkey %s, robot %s.', [Percent(Latest.Own), Percent(Latest.Monkey), Percent(Latest.Robot)]);
  if MaxValue([Latest.Own, Latest.Monkey, Latest.Robot]) - MinValue([Latest.Own, Latest.Monkey, Latest.Robot]) < 0.05 then
    Told := Told + ' Yes: the second hippo cannot tell its own hand from any other.';
  Say('  ', Told);
  Body.Free;
end;

function PageData(): string;
var k: integer; cells: string;
begin
  cells := '';
  for k := 0 to High(Cell) do AddItem(cells, '[' + JsonNumber(Cell[k].X, 6) + ',' + JsonNumber(Cell[k].Y, 6) + ']');
  Result := Format('{"tick":%s,"wayOut":%d,"wayIn":%d,"memory":%d,"felt":%d,"width":%s,"late":%d,"cells":[%s],"stages":[%s]}',
    [JsonNumber(TICK, 3), WAY_OUT, WAY_IN, MEMORY, FELT, JsonNumber(WIDTH, 3), LATE, cells, Stages]);
end;

procedure Conclusion(HaveChangedPlaces: boolean);
begin
  WriteLn; WriteLn('What follows');
  if HaveChangedPlaces then
    Say('  ', 'What counts is not whose hand it is. Here a touch tickles when it does not come as expected, and what is expected can be learned anew.')
  else Say('  ', 'This run is not clear: the robot should tickle only before the hour with it, and its own hand only after that hour.');
  Say('  ', 'The hippo is a small model. It does not explain the human brain.');
end;

procedure Problem();
begin
  WriteLn('Why can''t you tickle yourself?'); WriteLn;
  WriteLn('The problem');
  Say('  ', 'A body is touched all day long, by itself and by others. It has to notice what is not its own doing.'); WriteLn;
  WriteLn('The hippo');
  Say('  ', 'Its belly is stroked with a feather: by its own hand, or by a monkey. The hippo knows what it tells its own hand to do, and it feels its belly. ' +
    Format('From this a small neural network works out which touch to expect, %.1f s before it comes.', [WAY_OUT * TICK]));
  Say('  ', 'The surprise is the difference between the expected touch and the felt one. Here it stands for tickling:');
  WriteLn('      0 %   every touch came as expected');
  WriteLn('    100 %   as if the hippo had not expected to be touched at all');
  WriteLn('    more    the hippo expected a different touch');
  Say('  ', Format('Below %s it does not tickle, from %s on it tickles. Each number comes from a test of 10 minutes.', [Percent(SMALL), Percent(LARGE)])); WriteLn;
end;

var Seed: integer; HaveChangedPlaces: boolean;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Seed := StrToIntDef(ParamStr(1), 1);
  PlaceCells(); Problem(); HaveChangedPlaces := FirstHippo(Seed); SecondHippo(Seed); Conclusion(HaveChangedPlaces);
  WriteLn;
  SavePage('CantTickleYourself.html', PageText('Why can''t you tickle yourself?', 'tickleView', PageData(), 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
