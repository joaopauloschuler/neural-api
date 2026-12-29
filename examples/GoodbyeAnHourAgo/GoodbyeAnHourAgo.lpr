program GoodbyeAnHourAgo;
(*
"She said goodbye an hour ago." A moth that has learned to fly by the light of the moon, and a lamp on the way home.

- The moth flies in three dimensions, 50 steps a second: her wings push along the direction of her back, drag slows her down, her nose turns to where she is going, gusts shake her.
- Her network: 12 tanh units. It sees where the light comes from in her own body, how fast she turns, the wind on her body, and how fast she rises or sinks. It says how fast to roll, how fast to pitch, and how hard to beat.
- Her childhood: one light in the sky, the moon, so far away that its direction never changes. Home is 30 m away, always on the same side of the moon. Pay: keep your height, get home, do not hurry. She never meets a lamp.
- The exam: a lamp hangs on the way. She sees the sum of all lights: the moon has 0.25 lux, a lamp 800 lumen, spread over a sphere. After 45 s it goes off. At home there is a lamp, too.
- The twin also feels which way is down and where home is, and the light of her childhood was somewhere else every night.
- Learning: an evolution strategy (Salimans et al. 2017): random changes of the weights, forwards and backwards on the same nights, ranked and averaged.

Usage: GoodbyeAnHourAgo [seed=1] [rounds=150]

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later. Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$modeswitch advancedrecords}
{$R mothview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Classes, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  RATE = 50; DT = 1 / RATE; G = 9.81;
  INPUTS = 16; UNITS = 12; OUTPUTS = 3; WEIGHTS_ = UNITS * (INPUTS + 1) + OUTPUTS * (UNITS + 1);
  PAIRS = 24; NIGHTS = 5;                                 // tries in each round of the learning, nights for each try
  POWER_ = 1.02; DRAGF = 1.5; DRAGS = 3.0; DRAGU = 1.5;   // her wings carry a little more than her weight; drag (1/s) along, sideways, up and down
  VANE = 5.0; LAGR = 0.06; TURN = 5.0;                    // 1/s: her nose follows her flight; s: an order arrives; rad/s: the fastest turn
  GUST = 0.5; SHAKE = 0.25; EYE = 0.02;
  FAR_ = 30.0; NEAR_ = 3.0; LAMPUP = 2.6;                 // m: how far home is; what counts as "there"; how high the lamps hang (she starts at 2 m)
  MOONAZ = 40.0; MOONEL = 25.0; MOONLUX = 0.25; LUMEN = 800.0;
  OFF = 45.0; EXAM_ = 100;                                // s: the lamp goes off; nights in an exam

type
  TV = record x, y, z: double; end;
  TWeights = array[0..WEIGHTS_ - 1] of double;
  TNight = record Moon: TV; Lamp, HomeLamp: boolean; LampAt: TV; Long, Weight: double; end;
  TFlight = record Cost, Best: double; Arrived, Floor: boolean; n: integer; end;

var
  Net: TNNet; Twin: boolean; S: array of TV;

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

function Night(Exam, Lamps: boolean): TNight;
begin
  Result := Default(TNight); Result.Moon := Sky(MOONAZ, MOONEL + 4 * RandG(0, 1)); Result.Long := 28; Result.Weight := 1 + 0.05 * RandG(0, 1);
  if Twin and not Exam then
  begin                                                     // her light is anywhere, and sometimes a lamp
    Result.Moon := Sky(360 * Random, 10 + 80 * Random); if Random < 0.5 then begin Result.Lamp := true; Result.LampAt := V(FAR_ * Random, 6 * RandG(0, 1), 4 * Random); end;
  end;
  if Lamps then begin Result.Lamp := true; Result.HomeLamp := true; Result.LampAt := V(12, 1.5 * RandG(0, 1), LAMPUP + 0.3 * RandG(0, 1)); Result.Long := 110; end;
end;

function Fly_(const Q: TNight; Keep: boolean = false): TFlight;
var p, ve, f, l, u, a, li, d, Home, c: TV; wr, wp, wy, orr, op, ow, vf, vl, vu, k, r: double; i, n: integer;
  procedure Shine(const At: TV); begin d := At - p; r := Max(0.05, Len(d)); li := li + (LUMEN / (4 * Pi * r * r * r)) * d; end;
begin
  Result := Default(TFlight); Home := V(FAR_, 0, 2.0); Result.Best := 1e9; n := Round(Q.Long * RATE); if Keep then SetLength(S, n);
  p := V(0, 0, 2.0); k := DegToRad(60 * (2 * Random - 1)); f := V(Cos(k), Sin(k), 0); l := V(-Sin(k), Cos(k), 0); u := V(0, 0, 1); ve := f; wr := 0; wp := 0; wy := 0; a := V(0, 0, 0);
  k := 0.5 * RandG(0, 1); l := Unit_(l + k * u); f := Unit_(Cross(l, u)); u := Cross(f, l);
  for i := 0 to n - 1 do
  begin
    li := MOONLUX * Q.Moon; if Q.Lamp and (i * DT < OFF) then Shine(Q.LampAt); if Q.HomeLamp then Shine(V(FAR_, 0, LAMPUP));
    li := Unit_(li); vf := ve * f; vl := ve * l; vu := ve * u;
    with Net.Layers[0].Output do
    begin
      FData[0] := li * f + EYE * RandG(0, 1); FData[1] := li * l + EYE * RandG(0, 1); FData[2] := li * u + EYE * RandG(0, 1);
      FData[3] := wr / 3; FData[4] := wp / 3; FData[5] := wy / 3; FData[6] := vf; FData[7] := vl; FData[8] := vu; FData[15] := 4 * ve.z;
      if Twin then begin FData[9] := f.z; FData[10] := l.z; FData[11] := u.z; FData[12] := f.x; FData[13] := l.x; FData[14] := u.x; end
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
    // --- the pay
    r := Len(Home - p); Result.Best := Min(Result.Best, r); if r < NEAR_ then Result.Arrived := true;
    Result.Cost := Result.Cost + (Min(4, Abs(p.z - 2.0)) + 0.1 * ve * ve + 0.02 * (Sqr(orr) + Sqr(op))) / n; Result.n := i + 1;
    if Keep then S[i] := p;
    if p.z < 0 then begin Result.Floor := true; Result.Cost := Result.Cost + 6 * (n - i) / n; break; end;
    if Result.Arrived and not Q.HomeLamp then break;
  end;
  Result.Cost := Result.Cost + 0.3 * Result.Best;
end;

procedure Learn(Seed, Rounds: integer);
var W, Try_, M1, M2, Grad: TWeights; Noise: array[0..PAIRS - 1] of TWeights; Cost: array[0..2 * PAIRS - 1] of double; Order: array[0..2 * PAIRS - 1] of integer; r, i, j, k: integer; x, Wide: double; Start_: longint;
begin
  RandSeed := Seed; for i := 0 to WEIGHTS_ - 1 do W[i] := RandG(0, 0.3);
  FillChar(M1, SizeOf(M1), 0); FillChar(M2, SizeOf(M2), 0);
  for r := 1 to Rounds do
  begin
    Wide := 0.12 * Power(0.3, r / Rounds); for j := 0 to PAIRS - 1 do for i := 0 to WEIGHTS_ - 1 do Noise[j][i] := RandG(0, 1);
    Start_ := Random(1000000000);
    for j := 0 to PAIRS - 1 do for k := 0 to 1 do
    begin
      for i := 0 to WEIGHTS_ - 1 do Try_[i] := W[i] + (1 - 2 * k) * Wide * Noise[j][i];
      SetWeights(Try_); x := 0;
      for i := 0 to NIGHTS - 1 do begin RandSeed := Start_ + i; x := x + Fly_(Night(false, false)).Cost; end;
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
  end;
  SetWeights(W);
end;

procedure Draw(n: integer; const Lamp: TV);                 // the flight from above: 2 characters are a metre
var M: array[-8..8] of string[80]; i, x, y: integer;
begin
  for y := -8 to 8 do M[y] := StringOfChar(' ', 70);
  for i := 0 to n - 1 do begin x := Round(2 * S[i].x) + 3; y := Round(2 * S[i].y); if (Abs(y) <= 8) and (x >= 1) and (x <= 70) then M[y][x] := '.'; end;
  y := Round(2 * Lamp.y); if Abs(y) <= 8 then M[y][27] := 'L'; M[0][3] := 'o'; M[0][63] := 'H';
  for y := 8 downto -8 do if Trim(M[y]) <> '' then WriteLn('  ', TrimRight(M[y]));
end;

// Prints what comes out and returns it with the network, as JSON for the page.
function Exam(const Name: string): string;
var i, k, n, Home, Past, Caught, Leave, There, Round_: integer; F: TFlight; Q: TNight; d: TV; Turned, a, b, Long_: double; Good, Drawn: boolean;
begin
  RandSeed := 4711; Home := 0; Past := 0; Caught := 0; Leave := 0; There := 0; Round_ := 0; Long_ := 0; Drawn := false; n := Round(OFF * RATE);
  for i := 1 to EXAM_ do if Fly_(Night(true, false)).Arrived then Inc(Home);
  WriteLn(Name); WriteLn(Format('  only the moon: %d of %d nights she gets home', [Home, EXAM_]));
  for i := 1 to EXAM_ do
  begin
    Q := Night(true, true); F := Fly_(Q, true);
    Good := false; for k := 0 to Min(F.n, n) - 1 do if Len(S[k] - V(FAR_, 0, 2)) < NEAR_ then Good := true; if Good then Inc(Past);
    if (F.n < n) or (Len(S[n - 1] - Q.LampAt) > 4) then continue; Inc(Caught);
    Turned := 0; b := 0;
    for k := 15 * RATE to n - 1 do begin d := S[k] - Q.LampAt; a := ArcTan2(d.y, d.x); if k > 15 * RATE then Turned := Turned + ArcTan2(Sin(a - b), Cos(a - b)); b := a; end;
    if Abs(Turned) > 10 * Pi then begin Inc(Round_); Long_ := Long_ + 30 / (Abs(Turned) / (2 * Pi)); end;
    if F.Floor then continue;
    Good := false; for k := n to F.n - 1 do if Len(S[k] - Q.LampAt) > 8 then Good := true; if Good then Inc(Leave);
    if Len(S[F.n - 1] - V(FAR_, 0, LAMPUP)) < 4 then Inc(There);
    if Good and not Drawn then begin Drawn := true; WriteLn('  one night from above (o: start, L: lamp, H: home, with a lamp of its own):'); Draw(F.n, Q.LampAt); end;
  end;
  WriteLn(Format('  a lamp on the way: %d of %d nights she gets home in spite of it, in %d she is still at the lamp after 45 s', [Past, EXAM_, Caught]));
  if Round_ > 0 then begin Long_ := Long_ / Round_; WriteLn(Format('  in %d of these she flies five rounds or more in half a minute, one round in %.1f s', [Round_, Long_])); end;
  if Caught > 0 then WriteLn(Format('  the lamp goes off: %d leave, and %d end up circling the lamp at home', [Leave, There]));
  WriteLn;
  Result := Format('{"net":%s,"moon":%d,"past":%d,"caught":%d,"circling":%d,"roundSeconds":%s,"leave":%d,"atHomeLamp":%d}',
    [JsonNet(Net), Home, Past, Caught, Round_, JsonNumber(Long_, 1), Leave, There]);
end;

function Arg(const Name: string; Default_: integer): integer;
var i: integer;
begin Result := Default_; for i := 1 to ParamCount do if Copy(ParamStr(i), 1, Length(Name) + 1) = Name + '=' then Result := StrToInt(Copy(ParamStr(i), Length(Name) + 2, 9)); end;

var Moth, Sister: string;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Net := TNNet.Create(); Net.AddLayer([TNNetInput.Create(1, 1, INPUTS), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(OUTPUTS)]);       // TNNetFullConnect: tanh
  Twin := false; Learn(Arg('seed', 1), Arg('rounds', 150)); Moth := Exam('The moth, who grew up under the moon');
  Twin := true; Learn(Arg('seed', 1), Arg('rounds', 150)); Sister := Exam('Her twin, who grew up with a light that meant nothing');
  Net.Free;
  SavePage('GoodbyeAnHourAgo.html', PageText('She said goodbye an hour ago', 'mothView', Format('{"nights":%d,"moth":%s,"twin":%s}', [EXAM_, Moth, Sister]), 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
