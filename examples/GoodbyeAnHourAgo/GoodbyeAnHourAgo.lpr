program GoodbyeAnHourAgo;
(*
A moth has to fly home at night. She cannot feel where home is, but the moon always stands on the same side of the way, so she learns to keep the light on that side.
Then a lamp hangs on the way. With the same rule she flies round and round it: the lamp is near, and to keep it on one side she has to turn all the time.

- A moth flies in three dimensions, 50 steps a second: her wings push along the direction of her back, drag slows her down, her nose turns to where she is going, gusts shake her.
- Her network: 12 tanh units. It sees where the light comes from in her own body, how fast she turns, the wind on her body, and how fast she rises or sinks. It says how fast to roll, how fast to pitch, and how hard to beat.
- The orange moth practises with one light in the sky, the moon, so far away that its direction never changes. Home is 30 m away, always on the same side of the moon. Reward: get home, keep your height, do not fly fast. She never meets a lamp.
- The test with a lamp: it hangs on the way. She sees the sum of all lights: the moon has 0.25 lux, a lamp 800 lumen, spread over a sphere. After 45 s it goes off. At home there is a lamp, too.
- The blue moth also feels which way is down and in which direction home is. In her practice the moon is somewhere else every night, and on half of the nights there is a lamp.
- Learning: an evolution strategy (Salimans et al. 2017): random changes of the weights, forwards and backwards on the same nights, ranked and averaged.

Usage: GoodbyeAnHourAgo [seed=1] [rounds=150]

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later. Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$modeswitch advancedrecords}
{$R mothview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, StrUtils, Classes, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  RATE = 50; DT = 1 / RATE; G = 9.81;
  INPUTS = 16; UNITS = 12; OUTPUTS = 3; WEIGHTS_ = UNITS * (INPUTS + 1) + OUTPUTS * (UNITS + 1);
  PAIRS = 24; NIGHTS = 5;                                 // tries in each round of the learning, nights for each try
  POWER_ = 1.02; DRAGF = 1.5; DRAGS = 3.0; DRAGU = 1.5;   // her wings carry a little more than her weight; drag (1/s) along, sideways, up and down
  VANE = 5.0; LAGR = 0.06; TURN = 5.0;                    // 1/s: her nose follows her flight; s: an order arrives; rad/s: the fastest turn
  GUST = 0.5; SHAKE = 0.25; EYE = 0.02;
  FAR_ = 30.0; NEAR_ = 3.0; LAMPUP = 2.6;                 // m: how far home is; what counts as "there"; how high the lamps hang (she starts at 2 m)
  MOONAZ = 40.0; MOONEL = 25.0; MOONLUX = 0.25; LUMEN = 800.0;
  OFF = 45.0; TESTS = 100;                                // s: the lamp goes off; nights in a test
  ASIDE = 0.2;                                            // the light is on one side when this part of its direction points there, on average

type
  TV = record x, y, z: double; end;
  TWeights = array[0..WEIGHTS_ - 1] of double;
  TNight = record Moon: TV; Lamp, HomeLamp: boolean; LampAt: TV; Long, Weight: double; end;
  TFlight = record Cost, Best: double; Arrived, Floor: boolean; n: integer; end;
  TPath = array of TV;
  // Of the test, nights: home with only the moon; home while the lamp is on; still at the lamp when it goes off, and of these: five rounds or more in the last 30 s,
  // at the lamp at home in the end. On which side she has the moon, and the lamp on the nights with five rounds or more: 1 left, -1 right.
  TMarks = record
    Home, Past, Caught, Circling, AtHomeLamp: integer; MoonOn, LampOn: array[-1..1] of integer;
    RoundSeconds: double; Path: TPath; LampAt: TV;        // Path: one night on which she leaves the lamp, for the drawing
  end;

var
  Net: TNNet; IsBlue: boolean; S: TPath; LightLeft: array of double;    // S, LightLeft: of the last flight, her place and how much of the light comes from her left

operator + (const a, b: TV): TV; begin Result.x := a.x + b.x; Result.y := a.y + b.y; Result.z := a.z + b.z; end;
operator - (const a, b: TV): TV; begin Result.x := a.x - b.x; Result.y := a.y - b.y; Result.z := a.z - b.z; end;
operator * (const k: double; const a: TV): TV; begin Result.x := k * a.x; Result.y := k * a.y; Result.z := k * a.z; end;
operator * (const a, b: TV): double; begin Result := a.x * b.x + a.y * b.y + a.z * b.z; end;
function V(x, y, z: double): TV; begin Result.x := x; Result.y := y; Result.z := z; end;
function Cross(const a, b: TV): TV; begin Result := V(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); end;
function Len(const a: TV): double; begin Result := Sqrt(a * a); end;
function Unit_(const a: TV): TV; begin Result := (1 / Max(1e-9, Len(a))) * a; end;
function Sky(Az, El: double): TV; begin Az := DegToRad(Az); El := DegToRad(El); Result := V(Cos(El) * Cos(Az), Cos(El) * Sin(Az), Sin(El)); end;

procedure SetWeights(const W: TWeights);
var l, n, i, c: integer;
begin
  c := 0;
  for l := 1 to 2 do
  begin
    for n := 0 to Net.Layers[l].Neurons.Count - 1 do with Net.Layers[l].Neurons[n] do begin for i := 0 to Weights.Size - 1 do begin Weights.FData[i] := W[c]; Inc(c); end; BiasWeight := W[c]; Inc(c); end;
    Net.Layers[l].FlushWeightCache();
  end;
end;

function Night(IsTest, Lamps: boolean): TNight;
begin
  Result := Default(TNight); Result.Moon := Sky(MOONAZ, MOONEL + 4 * RandG(0, 1)); Result.Long := 28; Result.Weight := 1 + 0.05 * RandG(0, 1);
  if IsBlue and not IsTest then
  begin                                                     // her light is anywhere, and sometimes a lamp
    Result.Moon := Sky(360 * Random, 10 + 80 * Random); if Random < 0.5 then begin Result.Lamp := true; Result.LampAt := V(FAR_ * Random, 6 * RandG(0, 1), 4 * Random); end;
  end;
  if Lamps then begin Result.Lamp := true; Result.HomeLamp := true; Result.LampAt := V(12, 1.5 * RandG(0, 1), LAMPUP + 0.3 * RandG(0, 1)); Result.Long := 110; end;
end;

function Fly_(const Q: TNight; Keep: boolean = false): TFlight;
var p, ve, f, l, u, a, li, d, Home, c: TV; wr, wp, wy, orr, op, ow, vf, vl, vu, k, r: double; i, n: integer;
  procedure Shine(const At: TV); begin d := At - p; r := Max(0.05, Len(d)); li := li + (LUMEN / (4 * Pi * r * r * r)) * d; end;
begin
  Result := Default(TFlight); Home := V(FAR_, 0, 2.0); Result.Best := 1e9; n := Round(Q.Long * RATE); if Keep then begin SetLength(S, n); SetLength(LightLeft, n); end;
  p := V(0, 0, 2.0); k := DegToRad(60 * (2 * Random - 1)); f := V(Cos(k), Sin(k), 0); l := V(-Sin(k), Cos(k), 0); u := V(0, 0, 1); ve := f; wr := 0; wp := 0; wy := 0; a := V(0, 0, 0);
  k := 0.5 * RandG(0, 1); l := Unit_(l + k * u); f := Unit_(Cross(l, u)); u := Cross(f, l);
  for i := 0 to n - 1 do
  begin
    li := MOONLUX * Q.Moon; if Q.Lamp and (i * DT < OFF) then Shine(Q.LampAt); if Q.HomeLamp then Shine(V(FAR_, 0, LAMPUP));
    li := Unit_(li); if Keep then LightLeft[i] := li * l; vf := ve * f; vl := ve * l; vu := ve * u;
    with Net.Layers[0].Output do
    begin
      FData[0] := li * f + EYE * RandG(0, 1); FData[1] := li * l + EYE * RandG(0, 1); FData[2] := li * u + EYE * RandG(0, 1);
      FData[3] := wr / 3; FData[4] := wp / 3; FData[5] := wy / 3; FData[6] := vf; FData[7] := vl; FData[8] := vu; FData[15] := 4 * ve.z;
      if IsBlue then begin FData[9] := f.z; FData[10] := l.z; FData[11] := u.z; FData[12] := f.x; FData[13] := l.x; FData[14] := u.x; end
      else begin FData[9] := 0; FData[10] := 0; FData[11] := 0; FData[12] := 0; FData[13] := 0; FData[14] := 0; end;
    end;
    TNNetFullConnect(Net.Layers[1]).ComputeCPU(); TNNetFullConnect(Net.Layers[2]).ComputeCPU();
    orr := Tanh(Net.Layers[2].Output.FData[0]); op := Tanh(Net.Layers[2].Output.FData[1]); ow := Tanh(Net.Layers[2].Output.FData[2]);
    // --- the body
    wr := wr + (TURN * orr - wr) * DT / LAGR + SHAKE * RandG(0, 1) * 0.3; wp := wp + (TURN * op - wp) * DT / LAGR + SHAKE * RandG(0, 1) * 0.3; wy := VANE * vl / Max(0.4, Len(ve));
    a := 0.98 * a + V(0.2 * GUST * RandG(0, 1), 0.2 * GUST * RandG(0, 1), 0.2 * GUST * RandG(0, 1));
    ve := ve + DT * (POWER_ * (1 + 0.4 * ow) * G * u - V(0, 0, Q.Weight * G) - (DRAGF * vf) * f - (DRAGS * vl) * l - (DRAGU * vu) * u + a);
    p := p + DT * ve;
    c := (wr * DT) * f + (wp * DT) * l + (wy * DT) * u;     // a small turn: roll about the nose, pitch about the left wing (+: nose down), yaw about the back
    f := Unit_(f + Cross(c, f)); u := u + Cross(c, u); u := Unit_(u - (u * f) * f); l := Cross(u, f);
    // --- the reward, as a cost: less is better
    r := Len(Home - p); Result.Best := Min(Result.Best, r); if r < NEAR_ then Result.Arrived := true;
    Result.Cost := Result.Cost + (Min(4, Abs(p.z - 2.0)) + 0.1 * ve * ve + 0.02 * (Sqr(orr) + Sqr(op))) / n; Result.n := i + 1;
    if Keep then S[i] := p;
    if p.z < 0 then begin Result.Floor := true; Result.Cost := Result.Cost + 6 * (n - i) / n; break; end;
    if Result.Arrived and not Q.HomeLamp then break;
  end;
  Result.Cost := Result.Cost + 0.3 * Result.Best;
end;

procedure Learn(Seed, Rounds: integer);
var W, Try_, M1, M2, Grad: TWeights; Noise: array[0..PAIRS - 1] of TWeights; Cost: array[0..2 * PAIRS - 1] of double; Order: array[0..2 * PAIRS - 1] of integer; r, i, j, k, Home: integer; Flight: TFlight; x, Wide: double; Start_: longint;
begin
  RandSeed := Seed; for i := 0 to WEIGHTS_ - 1 do W[i] := RandG(0, 0.3);
  FillChar(M1, SizeOf(M1), 0); FillChar(M2, SizeOf(M2), 0);
  for r := 1 to Rounds do
  begin
    Home := 0;
    Wide := 0.12 * Power(0.3, r / Rounds); for j := 0 to PAIRS - 1 do for i := 0 to WEIGHTS_ - 1 do Noise[j][i] := RandG(0, 1);
    Start_ := Random(1000000000);
    for j := 0 to PAIRS - 1 do for k := 0 to 1 do
    begin
      for i := 0 to WEIGHTS_ - 1 do Try_[i] := W[i] + (1 - 2 * k) * Wide * Noise[j][i];
      SetWeights(Try_); x := 0;
      for i := 0 to NIGHTS - 1 do begin RandSeed := Start_ + i; Flight := Fly_(Night(false, false)); x := x + Flight.Cost; if Flight.Arrived then Inc(Home); end;
      Cost[2 * j + k] := x;
    end;
    RandSeed := Start_ + 77;
    for i := 0 to 2 * PAIRS - 1 do begin j := i; while (j > 0) and (Cost[Order[j - 1]] > Cost[i]) do begin Order[j] := Order[j - 1]; Dec(j); end; Order[j] := i; end;
    FillChar(Grad, SizeOf(Grad), 0);
    for j := 0 to 2 * PAIRS - 1 do begin x := (j / (2 * PAIRS - 1) - 0.5) * (1 - 2 * (Order[j] mod 2)); for i := 0 to WEIGHTS_ - 1 do Grad[i] := Grad[i] + x * Noise[Order[j] div 2][i]; end;
    for i := 0 to WEIGHTS_ - 1 do
    begin                                                   // one step (Adam)
      M1[i] := 0.9 * M1[i] + 0.1 * Grad[i]; M2[i] := 0.99 * M2[i] + 0.01 * Sqr(Grad[i]);
      W[i] := W[i] - 0.05 * Power(0.1, r / Rounds) * (M1[i] / (1 - Power(0.9, r))) / (Sqrt(M2[i] / (1 - Power(0.99, r))) + 1e-8);
    end;
    if (r = 1) and not IsBlue or (r = Rounds div 5) or (r = Rounds) then WriteLn(Format('  Round %3d: %3.0f %% of the flights get home.', [r, 100 * Home / (2 * PAIRS * NIGHTS)]));
  end;
  SetWeights(W);
end;

procedure Draw(const Path: TPath; const Lamp: TV);         // the flight from above: a metre is 2 characters wide and 1 line high
var M: array[-6..6] of string[80]; i, x, y: integer;
begin
  WriteLn('  One of these nights from above. o: start, L: lamp, H: home with its lamp, dots: her way');
  for y := -6 to 6 do M[y] := StringOfChar(' ', 70);
  for i := 0 to High(Path) do begin x := Round(2 * Path[i].x) + 3; y := Round(Path[i].y); if (Abs(y) <= 6) and (x >= 1) and (x <= 70) then M[y][x] := '.'; end;
  y := Round(Lamp.y); if Abs(y) <= 6 then M[y][27] := 'L'; M[0][3] := 'o'; M[0][63] := 'H';
  for y := 6 downto -6 do if Trim(M[y]) <> '' then WriteLn('  ', TrimRight(M[y]));
  WriteLn;
end;

function LightSide(First, Last: integer): integer;          // where the light was on average in these steps: 1 left, -1 right, 0 neither
var k: integer; Sum: double;
begin
  Sum := 0; for k := First to Last do Sum := Sum + LightLeft[k];
  Sum := Sum / Max(1, Last - First + 1); Result := 0; if Abs(Sum) > ASIDE then Result := Sign(Sum);
end;

function Test(): TMarks;
var i, k, n: integer; F: TFlight; Q: TNight; d: TV; Turned, a, b: double; Good: boolean;
begin
  Result := Default(TMarks); RandSeed := 4711; n := Round(OFF * RATE);
  for i := 1 to TESTS do begin F := Fly_(Night(true, false), true); if F.Arrived then Inc(Result.Home); Inc(Result.MoonOn[LightSide(0, F.n - 1)]); end;
  for i := 1 to TESTS do
  begin
    Q := Night(true, true); F := Fly_(Q, true);
    Good := false; for k := 0 to Min(F.n, n) - 1 do if Len(S[k] - V(FAR_, 0, 2)) < NEAR_ then Good := true; if Good then Inc(Result.Past);
    if (F.n < n) or (Len(S[n - 1] - Q.LampAt) > 4) then continue; Inc(Result.Caught);
    Turned := 0; b := 0;
    for k := 15 * RATE to n - 1 do begin d := S[k] - Q.LampAt; a := ArcTan2(d.y, d.x); if k > 15 * RATE then Turned := Turned + ArcTan2(Sin(a - b), Cos(a - b)); b := a; end;
    if Abs(Turned) > 10 * Pi then begin Inc(Result.Circling); Result.RoundSeconds := Result.RoundSeconds + 30 / (Abs(Turned) / (2 * Pi)); Inc(Result.LampOn[LightSide(15 * RATE, n - 1)]); end;
    if F.Floor then continue;
    Good := false; for k := n to F.n - 1 do if Len(S[k] - Q.LampAt) > 8 then Good := true;
    if Len(S[F.n - 1] - V(FAR_, 0, LAMPUP)) < 4 then Inc(Result.AtHomeLamp);
    if Good and (Result.Path = nil) then begin Result.Path := Copy(S, 0, F.n); Result.LampAt := Q.LampAt; end;
  end;
  Result.RoundSeconds := Result.RoundSeconds / Max(1, Result.Circling);
end;

function MarksJson(const M: TMarks): string;                // the network and what the page tells of its test
begin
  Result := Format('{"net":%s,"moon":%d,"past":%d,"caught":%d,"atHomeLamp":%d}', [JsonNet(Net), M.Home, M.Past, M.Caught, M.AtHomeLamp]);
end;

procedure PrintHome(const Lights: string; Nights_: integer);
begin
  WriteLn(Format('  %-42s %3d of %d nights', [Lights, Nights_, TESTS]));
end;

// What the orange moth does at the lamp, and why, if the test shows it.
procedure PrintAtLamp(const M: TMarks);
var Side: integer; SideName, Text: string;
begin
  Text := Format('After %.0f s she is still at the lamp on %d of the %d nights.', [OFF, M.Caught, TESTS]);
  if M.Circling > 0 then Text := Text + Format(' On %s of these nights she flies round and round it, one round in %.1f s.', [IfThen(M.Circling = M.Caught, 'all', IntToStr(M.Circling)), M.RoundSeconds]);
  Say('  ', Text);
  if M.Circling = 0 then exit;
  Side := 1; if M.LampOn[-1] > M.LampOn[1] then Side := -1; SideName := IfThen(Side > 0, 'left', 'right');
  if (M.MoonOn[Side] < 0.9 * TESTS) or (M.LampOn[Side] < 0.9 * M.Circling) then exit;
  Say('  ', Format('Why? She does what she did under the moon: she keeps the light on her %s. But the moon is far away and stays there while she flies straight. The lamp is near: to keep it on her %s she has to turn all the time.', [SideName, SideName]));
end;

function Conclusion(const Orange: TMarks): string;
begin
  if Orange.Home < 0.9 * TESTS then Result := 'In this run the orange moth did not learn to get home every night under the moon, so it says little about the lamp.'
  else if Orange.Past <= 0.1 * TESTS then Result := 'What the orange moth learned works with a light that is far away, and fails near a lamp. In practice she never met one.'
  else Result := Format('The orange moth never met a lamp in practice. With one on the way she got home on %d of %d nights.', [Orange.Past, TESTS]);
end;

function Arg(const Name: string; Default_: integer): integer;
var i: integer;
begin Result := Default_; for i := 1 to ParamCount do if Copy(ParamStr(i), 1, Length(Name) + 1) = Name + '=' then Result := StrToInt(Copy(ParamStr(i), Length(Name) + 2, 9)); end;

const
  TITLE = 'A moth flies home by the moon. Then somebody hangs up a lamp.';
  PROBLEM = 'It is night, and a moth has to fly home. She cannot feel where home is. All that she can see is light. How does she find the way?';
var Orange, Blue: TMarks; Rounds: integer; OrangeJson, Lesson, Data: string;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Rounds := Arg('rounds', 150);
  WriteLn(TITLE); WriteLn;

  WriteLn('The problem');
  Say('  ', PROBLEM); WriteLn;

  WriteLn(Format('The practice: %d rounds%s', [Rounds, IfThen(Rounds >= 100, ' (about a minute)', '')]));
  Say('  ', Format('This is the orange moth. A small neural network steers her. It learns by trial and error: the reward is high when she gets home, %.0f m away, keeps her height and does not fly fast. The only light is the moon, always on the same side of the way home. She never meets a lamp.', [FAR_]));
  Net := TNNet.Create(); Net.AddLayer([TNNetInput.Create(1, 1, INPUTS), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(OUTPUTS)]);       // TNNetFullConnect: tanh
  IsBlue := false; Learn(Arg('seed', 1), Rounds); WriteLn;
  Orange := Test(); OrangeJson := MarksJson(Orange);

  WriteLn('The test: new nights with only the moon');
  PrintHome('She gets home with only the moon:', Orange.Home); WriteLn;

  WriteLn('Something new: a lamp hangs on the way');
  PrintHome(Format('She gets home while the lamp is on (%.0f s):', [OFF]), Orange.Past);
  PrintAtLamp(Orange);
  if Orange.Caught > 0 then Say('  ', Format('Then the lamp goes off. On %d of these %d nights she ends up at another lamp, the one at home.', [Orange.AtHomeLamp, Orange.Caught]));
  WriteLn;
  if Orange.Path <> nil then Draw(Orange.Path, Orange.LampAt);

  WriteLn('Another moth: the blue one');
  Say('  ', 'She can feel in which direction home is, and which way is down. In her practice the moon is in a different place every night, and on half of the nights there is a lamp. So the light cannot show her the way.');
  IsBlue := true; Learn(Arg('seed', 1), Rounds);
  Blue := Test();
  PrintHome('She gets home with only the moon:', Blue.Home); PrintHome('She gets home while the lamp is on:', Blue.Past); WriteLn;

  WriteLn('What follows');
  Lesson := Conclusion(Orange); Say('  ', Lesson);
  if Blue.Past > Orange.Past then Say('  ', Format('With the same lamp the blue moth got home on %d of %d nights. Two things are different for her: she practised with other lights, and she can feel where home is. This test does not tell which of the two matters more.', [Blue.Past, TESTS]));
  Say('  ', 'These moths are a model. Why real moths come to lamps is another question.'); WriteLn;

  Data := Format('{"title":%s,"problem":%s,"conclusion":%s,"nights":%d,"orange":%s,"blue":%s}', [JsonText(TITLE), JsonText(PROBLEM), JsonText(Lesson), TESTS, OrangeJson, MarksJson(Blue)]);
  SavePage('GoodbyeAnHourAgo.html', PageText(TITLE, 'mothView', Data, 'exampleNet'));
  Net.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
