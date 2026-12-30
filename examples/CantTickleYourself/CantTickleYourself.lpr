program CantTickleYourself;
(*
CantTickleYourself: why can't you tickle yourself? A small network guesses every touch on a belly a tenth of a second before it lands. It gets a
copy of the commands that go to its own hand, and what the skin has felt. It never stops learning. Take "how wrong is the guess" for "how much
does it tickle", and three things happen that are known from people (Blakemore et al. 1999, Kilteni et al. 2019):

- The own hand does not tickle, somebody else's does.
- A machine that copies the own hand a fifth of a second late does tickle. After an hour it does not any more: the network has learned the delay.
- Then, without the machine, the own hand tickles: it comes too early. After some minutes this wears off as well.

- The skin: 37 cells on a disc. A hand presses a soft spot on it; it strokes and pats from place to place.
- The network: the last 0.6 s of commands and 0.1 s of feeling, 110 numbers -> 96 tanh units -> 37 numbers, what the cells will feel.
- The learning: online, two small steps of Adam a second, from moments of the last two minutes.
- The control: the same life without the copy of the commands.

It also writes the page CantTickleYourself.html, in which the networks of this life guess in the browser who tickles a hippo.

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
  MEMORY = 12;                     // ticks of his own commands that go into a guess
  FELT = 2;                        // and of what the skin felt
  CELLS = 37;                      // on the skin of the belly, a disc of radius 1
  WIDTH = 0.24;                    // of a touch
  INPUTS = 3 * MEMORY + FELT * CELLS; HIDDEN = 96;
  RATE = 0.001; BATCH = 32;        // one step of learning: that many moments out of the last ones
  LATELY = 2400;                   // ticks he learns from: the last two minutes
  EVERY = 10;                      // ticks between two steps of learning
  PAST = 32;                       // ticks that are kept
  LATE = 4;                        // ticks the machine is behind his hand
  CHILDHOOD = 10;                  // hours, three quarters of it with his own hand

type
  TWho = (wOwn, wLate, wFriend);
  TTouch = record X, Y, Press: double; end;                     // a place on the belly; Press 0: not there
  TSkin = array[0..CELLS - 1] of single;

  // A hand that tickles: strokes and pats from place to place for some seconds, then a rest.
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

// Nobody touches him, nothing was felt.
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
  Inc(Clock); Own.Step(Who <> wFriend); Other.Step(Who = wFriend);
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
    wLate: Touch := Command[(Clock - Late + PAST) mod PAST];
    wFriend: Touch := Other.Now;
  end;
  Wrong := 0; Strong := 0;
  for k := 0 to CELLS - 1 do
  begin
    FWant.FData[k] := Touch.Press * Exp(-(Sqr(Cell[k].X - Touch.X) + Sqr(Cell[k].Y - Touch.Y)) / (2 * WIDTH * WIDTH));
    Skin[(Clock + WAY_OUT) mod PAST][k] := FWant.FData[k];
    Wrong := Wrong + Sqr(Guess[k] - FWant.FData[k]); Strong := Strong + Sqr(FWant.FData[k]);
  end;
  if Strong < 0.01 then Wrong := 0;                             // without a touch nothing tickles
  if not Learns then exit;
  Move(FIn.FData[0], FThen[FKnown mod LATELY].Known, SizeOf(FThen[0].Known)); Move(FWant.FData[0], FThen[FKnown mod LATELY].Felt, SizeOf(TSkin));
  Inc(FKnown); if FKnown mod EVERY = 0 then Learn();
end;

// How wrong the guesses are for each bit of touch, over some minutes without learning. Lag: with the touch of how many ticks before the guess
// fits best. Afterwards he is as he was.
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

var
  Body: TBody;
  Stages, Twins: string;                                        // for the page: his life, and the one without the copy of the commands

procedure Live(Who: TWho; Seconds: integer);
var i: integer;
begin
  for i := 1 to Round(Seconds / TICK) do Body.Step(Who);
end;

// Minutes: how long the machine, or then his own hand, has tickled him; below 0: not for the page.
procedure Row(const Name: string; Minutes: integer);
var own, late, friend: double; lag, none: integer; surprise: string;
begin
  own := Body.Test(wOwn, 10, lag); late := Body.Test(wLate, 10, none); friend := Body.Test(wFriend, 10, none);
  Write(Format('%-26s%8.2f%12.2f%14.2f', [Name, own, late, friend]));
  if own < 0.95 then Write(Format('%14.2f s before', [lag * TICK]));
  WriteLn; Flush(Output);
  if Minutes < 0 then exit;
  surprise := '[' + JsonNumber(own, 4) + ',' + JsonNumber(late, 4) + ',' + JsonNumber(friend, 4) + ']';
  if Body.Mute then AddItem(Twins, surprise)
  else AddItem(Stages, Format('{"minutes":%d,"lag":%d,"surprise":%s,"net":%s}', [Minutes, lag, surprise, JsonNet(Body.FNet)]));
end;

procedure Life(Seed: integer; Mute: boolean);
var i: integer;
begin
  RandSeed := Seed; Body := TBody.Create(); Body.Mute := Mute;
  if Mute then WriteLn('The same without the copy of the commands') else WriteLn('How wrong the guess is, for every bit of touch. 0: all foreseen. 1: as if nothing had been guessed');
  WriteLn(' ':26, 'own hand  late machine  somebody else   guess for the own hand fits best the touch');
  Row('newborn', -1);
  for i := 1 to CHILDHOOD * 360 do if Random < 0.75 then Live(wOwn, 10) else Live(wFriend, 10);
  Row('grown up', 0);
  Live(wLate, 60); Row('machine, 1 minute', 1); Live(wLate, 4 * 60); Row('machine, 5 minutes', 5); Live(wLate, 15 * 60); Row('machine, 20 minutes', 20); Live(wLate, 40 * 60); Row('machine, 60 minutes', 60);
  Live(wOwn, 60); Row('own hand, 1 minute', 1); Live(wOwn, 4 * 60); Row('own hand, 5 minutes', 5); Live(wOwn, 15 * 60); Row('own hand, 20 minutes', 20);
  WriteLn; Body.Free;
end;

function PageData(): string;
var k: integer; cells: string;
begin
  cells := '';
  for k := 0 to High(Cell) do AddItem(cells, '[' + JsonNumber(Cell[k].X, 6) + ',' + JsonNumber(Cell[k].Y, 6) + ']');
  Result := Format('{"tick":%s,"wayOut":%d,"wayIn":%d,"memory":%d,"felt":%d,"width":%s,"late":%d,"cells":[%s],"twins":[%s],"stages":[%s]}',
    [JsonNumber(TICK, 3), WAY_OUT, WAY_IN, MEMORY, FELT, JsonNumber(WIDTH, 3), LATE, cells, Twins, Stages]);
end;

var Seed: integer; Began: TDateTime;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Seed := StrToIntDef(ParamStr(1), 1); Began := Now();
  PlaceCells(); Life(Seed, false); Life(Seed, true);
  WriteLn((Now() - Began) * 24 * 60:0:1, ' minutes');
  SavePage('CantTickleYourself.html', PageText('Why can''t you tickle yourself?', 'tickleView', PageData(), 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
