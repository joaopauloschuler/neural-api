program NowPutItBack;
(*
NowPutItBack: everybody knows how to pull a tablecloth from under a laid table. To put it back is harder: a rabbit jumps across the table with
the cloth, and everything that stands there is in its way. A small neural network controls the four legs of the table. Nobody tells it what to
do; it gets bad marks for collisions and hard landings, and finds out that it can throw the dinner up and go down with it when it falls.

- The table: 8 kg, twelve things on it in random places, about 7.6 kg. Four legs carry it, one near each corner, each with at most 250 N up or down.
- The rabbit: with a rolled-up cloth in its teeth it jumps across the table, always at the same moment and in the same way, and unrolls the cloth behind it. The table must be
  below it then, and everything that stands on the table above it.
- The network: one for all four legs, 16 tanh units, 193 weights. It sees height and speed of its own corner, the load that rests on it before the start and the clock, and says how hard
  this leg pushes, a hundred times a second, 20 ms late.
- The practice: first a teacher shows the network how to hold a table still (Backpropagate). Then an evolution strategy (Salimans et al. 2017): random changes of the weights are tried
  forwards and backwards on the same dinners, ranked, and averaged into one step.
- Unbroken: the rabbit does not hit the thing, and the thing meets the table at 1 m/s at most. If the rabbit touches the table, nothing of the dinner counts as unbroken.
- Here the things only move up and down.

At the end the program writes the page NowPutItBack.html, which tells the same story step by step in slow motion and lays new dinners.

Usage: NowPutItBack [SEED [ROUNDS [twins]]]      (1 and 1500; twins: also a network that does not know the load on its leg, and one that gives all four legs the same order)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R tableview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  TITLE = 'Can you put a tablecloth back under a laid table?';
  PROBLEM = 'Everybody knows how to pull a tablecloth from under a laid table. To put it back is harder: a rabbit jumps across the table with the cloth, ' +
    'and everything that stands there is in its way.';
  G = 9.81;
  ENDX = 0.60; SIDEY = 0.40; BOARD = 8.0;        // half the length and half the width of the table (m), and its weight (kg)
  FOOTX = 0.50; FOOTY = 0.32; STRONGEST = 250.0; // where the legs are, and the most that one can do (N)
  LOWEST = -0.30; HIGHEST = 0.35;                // m: as far as the legs reach
  STEP = 0.002; TICK = 5; LATE = 2; SPAN = 700;  // s; steps between two decisions; ticks until a decision arrives; steps in one trick
  THINGS = 12;
  ENTER = 0.42; FAST = 6.0; BODY = 0.30; HALF = 0.06; TOP = 0.22;   // the rabbit: when its nose is over the edge (s), m/s, its length, half its height, the highest place of its middle (m)
  SPARE = 0.04; FRAGILE = 1.0;                   // m: closer than that to the rabbit costs already; m/s: what lands harder breaks
  INPUTS = 10; UNITS = 16; WEIGHTS_ = UNITS * (INPUTS + 1) + UNITS + 1;
  PAIRS = 32; DINNERS = 3;                       // changes tried in one round, each on that many dinners
  TESTS = 500;
  THROWN = 0.15;                                 // m: higher than that the dinner was thrown up

type
  TWho = (wNet, wNoLoad, wAlike);                // the network; without the feeling for its load; the same order for all four legs
  TThing = record x, y, m, h, v, Hard, Low: double; Air, Seen: integer; Landed, Hit: boolean; end;
  TDinner = array[0..THINGS - 1] of TThing;
  TWeights = array[0..WEIGHTS_ - 1] of double;
  TChicken = record High, Speed, TableSpeed, Meet: double; Hit, Landed: boolean; end;      // its highest place and its hardest landing
  TEnd = record Cost, High, Hard: double; Unbroken, Hit, NotBack: integer; Touched: boolean; Chicken: TChicken; end;
  TMarks = record Things, Dinners, High: double; end;      // % of the things that are unbroken, % of the dinners with nothing broken, and how high the dinner flies (m)

var
  Net: TNNet;
  Beginner: TWeights;                            // the network after the first lesson, which can only hold a table still

function NewDinner(): TDinner;
var k: integer;
begin
  for k := 0 to THINGS - 1 do with Result[k] do
  begin
    x := 0.54 * (2 * Random - 1); y := 0.34 * (2 * Random - 1); m := 0.3 + 0.5 * Random; if k = 0 then m := 1.9;       // the first one is the chicken
    h := 0; v := 0; Hard := 0; Low := 0; Air := 0; Seen := 0; Landed := false; Hit := false;
  end;
end;

procedure See(I: TNNetVolume; z, v, Load, t: double);                           // height and speed of its corner, what rested on it, and the clock: how close it is to seven moments
var k: integer;
begin I.FData[0] := z / 0.15; I.FData[1] := v / 2; I.FData[2] := Load / 40 - 1; for k := 0 to 6 do I.FData[3 + k] := Exp(-Sqr((t - 0.05 - 0.15 * k) / 0.09)); end;

function Asked(z, v, Load, t: double): double;                                  // what this leg is to do (N)
begin
  See(Net.Layers[0].Output, z, v, Load, t); TNNetFullConnect(Net.Layers[1]).ComputeCPU(); TNNetFullConnect(Net.Layers[2]).ComputeCPU();
  Result := STRONGEST * Tanh(Net.Layers[2].Output.FData[0]);
end;

function Play(D: TDinner; Who: TWho): TEnd;
const SX: array[0..3] of double = (-FOOTX, FOOTX, FOOTX, -FOOTX); SY: array[0..3] of double = (-FOOTY, -FOOTY, FOOTY, FOOTY); FIRM = 170.0;      // 1/s: how firmly a thing stands
var z, vz, a, b, wa, wb, F, Ma, Mb, t, c, cv, N, x, zr, Over, Trouble, Worst, Tip, s: double; i, j, k: integer; Load, Want: array[0..3] of double; Queue: array[0..LATE, 0..3] of double;
begin
  z := 0; vz := 0; a := 0; b := 0; wa := 0; wb := 0; Trouble := 0; Worst := 0; Tip := 0; Result := Default(TEnd);
  F := BOARD * G; Ma := 0; Mb := 0; for k := 0 to THINGS - 1 do begin F := F + D[k].m * G; Ma := Ma + D[k].m * G * D[k].y; Mb := Mb + D[k].m * G * D[k].x; end;
  for j := 0 to 3 do begin Load[j] := F / 4 + Ma * SY[j] / (4 * Sqr(FOOTY)) + Mb * SX[j] / (4 * Sqr(FOOTX)); for i := 0 to LATE do Queue[i, j] := Load[j]; end;
  for i := 0 to SPAN - 1 do
  begin
    t := i * STEP;
    if i mod TICK = 0 then
    begin
      for j := 0 to 3 do
        case Who of
          wNet: Want[j] := Asked(z + SY[j] * a - SX[j] * b, vz + SY[j] * wa - SX[j] * wb, Load[j], t);
          wNoLoad: Want[j] := Asked(z + SY[j] * a - SX[j] * b, vz + SY[j] * wa - SX[j] * wb, 0, t);
          else if j = 0 then Want[0] := Asked(z, vz, (Load[0] + Load[2]) / 2, t) else Want[j] := Want[0];
        end;
      for k := LATE downto 1 do Queue[k] := Queue[k - 1]; Queue[0] := Want;
    end;
    F := -BOARD * G; Ma := 0; Mb := 0;
    for j := 0 to 3 do
    begin
      c := z + SY[j] * a - SX[j] * b; cv := vz + SY[j] * wa - SX[j] * wb; N := Queue[LATE, j];
      if c > HIGHEST then N := N - 2e4 * (c - HIGHEST) - 200 * cv else if c < LOWEST then N := N + 2e4 * (LOWEST - c) - 200 * cv;
      F := F + N; Ma := Ma + N * SY[j]; Mb := Mb - N * SX[j];
    end;
    x := -ENDX + FAST * (t - ENTER); zr := TOP - G / 2 * Sqr(t - ENTER - (ENDX + BODY / 2) / FAST);           // nose and height of the rabbit
    if (x > -ENDX) and (x - BODY < ENDX) then
    begin
      Over := z + SIDEY * Abs(a) - EnsureRange(x - BODY / 2, -ENDX, ENDX) * b - (zr - HALF); if Over > 0 then Result.Touched := true;
      if Over > -SPARE then begin Trouble := Trouble + STEP * FAST / (2 * ENDX + BODY) * Min(Over + SPARE, 0.3); Worst := Max(Worst, Min(Over + SPARE, 0.3)); end;
    end;
    for k := 0 to THINGS - 1 do with D[k] do
    begin
      N := 0; c := z + y * a - D[k].x * b; cv := vz + y * wa - D[k].x * wb; s := c - h; Inc(Air);
      if s > 0 then
      begin
        if Air > 10 then
        begin
          Landed := true; Hard := Max(Hard, cv - v);
          if (k = 0) and ((t > ENTER) or (cv - v > FRAGILE)) then with Result.Chicken do          // the small hops before the rabbit comes do not count
            if not Landed or (cv - v > Meet) then begin Landed := true; Meet := cv - v; Speed := v; TableSpeed := cv; end;
        end;
        Air := 0;
        N := Max(0, m * FIRM * (FIRM * s + 0.8 * (cv - v))); F := F - N; Ma := Ma - N * y; Mb := Mb + N * D[k].x;
      end;
      v := v + STEP * (N / m - G); h := h + STEP * v; Result.High := Max(Result.High, h); if k = 0 then Result.Chicken.High := Max(Result.Chicken.High, h);
    end;
    if (x > -ENDX) then for k := 0 to THINGS - 1 do if (x + 0.05 > D[k].x) and (x - BODY - 0.05 < D[k].x) then
    begin Over := zr + HALF - D[k].h; Inc(D[k].Seen); D[k].Low := D[k].Low + EnsureRange(Over + SPARE, 0, 0.3); if Over > 0 then D[k].Hit := true; end;
    vz := vz + STEP * F / BOARD; wa := wa + STEP * Ma * 3 / (BOARD * Sqr(SIDEY)); wb := wb + STEP * Mb * 3 / (BOARD * Sqr(ENDX)); z := z + STEP * vz; a := a + STEP * wa; b := b + STEP * wb;
    Tip := Max(Tip, Max(Abs(a), Abs(b)));
  end;
  for k := 0 to THINGS - 1 do with D[k] do
  begin
    s := 40 * Low / Max(1, Seen); if Landed then s := s + 0.8 * Ln(1 + Sqr(Hard / 0.5)) else if Air > 10 then s := s + 4.5;      // the rabbit runs into it; it lands hard; it never lands
    if Hit or (Hard > FRAGILE) then s := s + 0.3;
    if Hit then Inc(Result.Hit) else if not Landed then Inc(Result.NotBack) else if Hard <= FRAGILE then Inc(Result.Unbroken);
    Result.Cost := Result.Cost + s / THINGS; Result.Hard := Result.Hard + Hard / THINGS;
  end;
  Result.Cost := Result.Cost + 40 * Trouble + 20 * Worst + 2 * Min(2, Abs(z) / 0.3) + 0.5 * Min(4, Abs(vz)) + 2 * Min(1, 3 * (Abs(a) + Abs(b))) + 3 * Min(1, Tip);
  if Result.Touched then Result.Unbroken := 0; Result.Chicken.Hit := D[0].Hit;
end;

function GetWeights(): TWeights;
var l, n, i, c: integer;
begin
  c := 0;
  for l := 1 to 2 do for n := 0 to Net.Layers[l].Neurons.Count - 1 do with Net.Layers[l].Neurons[n] do begin for i := 0 to Weights.Size - 1 do begin Result[c] := Weights.FData[i]; Inc(c); end; Result[c] := BiasWeight; Inc(c); end;
end;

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

procedure LearnToHold();                                                        // the first lesson, with a teacher
var k: integer; z, v, Load: double; I, Want: TNNetVolume;
begin
  Net.Free; Net := TNNet.Create(); Net.AddLayer([TNNetInput.Create(1, 1, INPUTS), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(1)]);      // TNNetFullConnect: tanh
  I := TNNetVolume.Create(1, 1, INPUTS); Want := TNNetVolume.Create(1, 1, 1); Net.SetLearningRate(0.01, 0.9); Net.SetL2Decay(0);
  for k := 1 to 60000 do
  begin
    if k = 40000 then Net.SetLearningRate(0.001, 0.9);
    z := 0.3 * (2 * Random - 1) * Random; v := 2 * (2 * Random - 1) * Random; Load := 5 + 70 * Random; See(I, z, v, Load, 1.5 * Random);
    Want.FData[0] := ArcTanH(EnsureRange((Load - 200 * z - 22 * v) / STRONGEST, -0.9, 0.9)); Net.Compute(I); Net.Backpropagate(Want);
  end;
  I.Free; Want.Free;
end;

function Exam(Who: TWho): TMarks;
var i: integer; E: TEnd;
begin
  RandSeed := 4711; Result := Default(TMarks);
  for i := 1 to TESTS do
  begin
    E := Play(NewDinner(), Who); Result.High := Result.High + E.High / TESTS;
    Result.Things := Result.Things + E.Unbroken; if E.Unbroken = THINGS then Result.Dinners := Result.Dinners + 1;
  end;
  Result.Things := 100 * Result.Things / (THINGS * TESTS); Result.Dinners := 100 * Result.Dinners / TESTS;
end;

procedure PrintHeads();
begin WriteLn('                          unbroken things    dinners with nothing broken'); end;

procedure PrintMarks(const Name: string; const Marks: TMarks);
begin WriteLn(Format('    %-22s%13.1f %%%19.1f %%', [Name, Marks.Things, Marks.Dinners])); Flush(Output); end;

procedure Learn(Who: TWho; Seed, Rounds: integer);
var W, Try_, M1, M2, Grad: TWeights; Noise: array[0..PAIRS - 1] of TWeights; Cost: array[0..2 * PAIRS - 1] of double; Order: array[0..2 * PAIRS - 1] of integer; D: array[0..DINNERS - 1] of TDinner; r, i, j, k: integer; s, Far, Mean: double;
begin
  RandSeed := Seed; LearnToHold(); W := GetWeights(); Beginner := W; FillChar(M1, SizeOf(M1), 0); FillChar(M2, SizeOf(M2), 0); Mean := 0;
  for r := 1 to Rounds do
  begin
    for k := 0 to DINNERS - 1 do D[k] := NewDinner(); Far := 0.05 * Power(0.3, r / Rounds);
    for j := 0 to PAIRS - 1 do
    begin
      for i := 0 to WEIGHTS_ - 1 do Noise[j][i] := RandG(0, 1);
      for k := 0 to 1 do
      begin
        for i := 0 to WEIGHTS_ - 1 do Try_[i] := W[i] + (1 - 2 * k) * Far * Noise[j][i];
        SetWeights(Try_); Cost[2 * j + k] := 0; for i := 0 to DINNERS - 1 do Cost[2 * j + k] := Cost[2 * j + k] + Play(D[i], Who).Cost / DINNERS; Mean := Mean + Cost[2 * j + k] / (2 * PAIRS);
      end;
    end;
    for i := 0 to 2 * PAIRS - 1 do begin j := i; while (j > 0) and (Cost[Order[j - 1]] > Cost[i]) do begin Order[j] := Order[j - 1]; Dec(j); end; Order[j] := i; end;
    FillChar(Grad, SizeOf(Grad), 0);
    for j := 0 to 2 * PAIRS - 1 do begin s := (j / (2 * PAIRS - 1) - 0.5) * (1 - 2 * (Order[j] mod 2)); for i := 0 to WEIGHTS_ - 1 do Grad[i] := Grad[i] + s * Noise[Order[j] div 2][i]; end;
    for i := 0 to WEIGHTS_ - 1 do
    begin                                                                       // one step (Adam)
      M1[i] := 0.9 * M1[i] + 0.1 * Grad[i]; M2[i] := 0.99 * M2[i] + 0.01 * Sqr(Grad[i]);
      W[i] := W[i] - 0.03 * Power(0.1, r / Rounds) * (M1[i] / (1 - Power(0.9, r))) / (Sqrt(M2[i] / (1 - Power(0.99, r))) + 1e-8);
    end;
    if r mod (Max(5, Rounds) div 5) = 0 then begin SetWeights(W); WriteLn(Format('    after round %5d%12.2f', [r, Mean / (Max(5, Rounds) div 5)])); Flush(Output); Mean := 0; end;
  end;
  SetWeights(W);
end;

procedure PrintIntroduction();
begin
  WriteLn(TITLE); WriteLn;
  WriteLn('The problem'); Say('  ', PROBLEM); WriteLn;
  WriteLn('The practice (some minutes)');
  Say('  ', 'A small neural network controls the four legs of the table. It decides 100 times a second how hard each leg pushes or pulls. First it learns only to hold ' +
    'the table still. Then it practises with new dinners and gets bad marks when the rabbit hits something, when something lands hard, and when the table ends in ' +
    'the wrong place. Nobody tells it what to do instead.');
  WriteLn; Say('  ', 'Average bad marks for a dinner, fewer is better:'); WriteLn; Flush(Output);
end;

// One decimal; two for a landing that is only just too hard, which would look like 1.0.
function SpeedText(Speed: double): string;
begin Speed := Abs(Speed); Result := Format('%.*f m/s', [IfThen((Speed > FRAGILE) and (Speed < FRAGILE + 0.05), 2, 1), Speed]); end;

// What happened to the chicken, how much of the dinner is unbroken, and what happened to the rest.
function DinnerText(E: TEnd): string;
var TooHard: integer;
begin
  Result := 'One dinner after the practice: ';
  with E.Chicken do
    if E.Touched then Result := Result + 'the rabbit stumbles over the table. '
    else if Hit then Result := Result + 'the rabbit runs into the chicken. '
    else
    begin
      if High >= THROWN then Result := Result + Format('the table throws the chicken %.0f cm high. The rabbit passes below it. ', [100 * High])
      else Result := Result + 'the rabbit does not hit the chicken. ';
      if Landed then
      begin
        Result := Result + Format('Then the chicken %s at %s', [BoolToStr(Speed < 0, 'comes down', 'goes up'), SpeedText(Speed)]);
        if Abs(TableSpeed) < 0.05 then Result := Result + ', and the table hardly moves. '
        else Result := Result + Format(' while the table %s at %s, so they meet at %s. ', [BoolToStr(TableSpeed < 0, 'goes down', 'comes up'), SpeedText(TableSpeed), SpeedText(Meet)]);
        if (Meet <= FRAGILE) and (Sqrt(2 * G * High) > FRAGILE) then
          Result := Result + Format('That is soft enough. If the table stood still, the chicken would hit it at %.1f m/s and break. ', [Sqrt(2 * G * High)])
        else if Meet > FRAGILE then Result := Result + 'That is too hard. ';
      end;
    end;
  Result := Result + Format('Unbroken things: %d of %d.', [E.Unbroken, THINGS]);
  if E.Touched then exit;
  TooHard := THINGS - E.Unbroken - E.Hit - E.NotBack;
  if E.Hit > 0 then Result := Result + Format(' In the rabbit''s way: %d.', [E.Hit]);
  if TooHard > 0 then Result := Result + Format(' Landed too hard: %d.', [TooHard]);
  if E.NotBack > 0 then Result := Result + Format(' Still in the air: %d.', [E.NotBack]);
end;

function FollowsText(const Held, Learned: TMarks): string;
begin
  if (Learned.Things <= Held.Things) or (Learned.High < THROWN) then Result := 'Bad marks alone were not enough this time: the network has not found out how to save the dinner.'
  else if Learned.Things < 50 then Result := 'From bad marks alone the network found out that the table can throw the dinner up. But it does not yet save most of it.'
  else Result := 'Bad marks were enough: the network found out for itself how to save most of the dinner. A fall does not break a plate if the table goes down with it.';
end;

function PageData(const Trained: TWeights; const Held, Learned: TMarks; const Dinner: TDinner): string;         // for show of tableview.js
var k: integer; Things_, Network: string;
begin
  Things_ := ''; for k := 0 to THINGS - 1 do with Dinner[k] do AddItem(Things_, Format('[%s,%s,%s]', [JsonNumber(x, 5), JsonNumber(y, 5), JsonNumber(m, 5)]));
  SetWeights(Trained); Network := JsonNet(Net); SetWeights(Beginner);
  Result := Format('{"title":%s,"problem":%s,"follows":%s,"network":%s,"beginner":%s,"tests":%d,"held":[%s,%s],"learned":[%s,%s],"dinner":[%s]}',
    [JsonText(TITLE), JsonText(PROBLEM), JsonText(FollowsText(Held, Learned)), Network, JsonNet(Net), TESTS,
     JsonNumber(Held.Things, 1), JsonNumber(Held.Dinners, 1), JsonNumber(Learned.Things, 1), JsonNumber(Learned.Dinners, 1), Things_]);
end;

procedure TestOther(Who: TWho; Seed, Rounds: integer; const Name: string);
begin
  WriteLn; Say('  ', 'Another network practises: ' + Name + '. Its bad marks:'); WriteLn;
  Learn(Who, Seed, Rounds); WriteLn; PrintHeads(); PrintMarks('after the practice', Exam(Who));
end;

var Seed, Rounds: integer; Held, Learned: TMarks; Trained: TWeights; Dinner: TDinner; Data: string;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  {$IFDEF CPUX86_64} SetMXCSR(GetMXCSR or $8040); {$ENDIF}                         // numbers next to nothing are nothing: faster while everything stands still
  Seed := StrToIntDef(ParamStr(1), 1); Rounds := StrToIntDef(ParamStr(2), 1500);
  PrintIntroduction(); Learn(wNet, Seed, Rounds); Trained := GetWeights();
  WriteLn; WriteLn('The test');
  Say('  ', Format('The network gets %d new dinners with %d things each. A thing is unbroken if the rabbit does not hit it and if it meets the table at 1 m/s at most.', [TESTS, THINGS]));
  WriteLn; PrintHeads();
  SetWeights(Beginner); Held := Exam(wNet); PrintMarks('before the practice', Held);
  SetWeights(Trained); Learned := Exam(wNet); PrintMarks('after the practice', Learned);
  RandSeed := 7; Dinner := NewDinner(); WriteLn; Say('  ', DinnerText(Play(Dinner, wNet)));
  Data := PageData(Trained, Held, Learned, Dinner);
  if ParamStr(3) = 'twins' then
  begin
    TestOther(wNoLoad, Seed, Rounds, 'it does not know the load on its leg');
    TestOther(wAlike, Seed, Rounds, 'it gives all four legs the same order');
  end;
  Net.Free;
  WriteLn; WriteLn('What follows'); Say('  ', FollowsText(Held, Learned)); WriteLn;
  SavePage('NowPutItBack.html', PageText(TITLE, 'tableView', Data, 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
