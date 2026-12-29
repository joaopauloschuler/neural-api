program GiraffesToBed;
(*
"40 giraffes. One small dog. Bedtime." A small network herds giraffes into a barn, and then meets one that is not afraid of it.

- The giraffes live in a plane, 10 steps a second, and move by the rules of Stroembom et al. (2014, J. R. Soc. Interface 11: 20140719): away from the dog, towards the others, not too near to anybody, and on in the old direction.
- The barn has walls and one door. Two fences lead to the door like a funnel and go on to both sides. The dog fits under a fence, a giraffe does not. Who is through the door stays inside.
- The dog: a network with 12 tanh units. It sees where the middle of the herd is, where the giraffe is that is furthest from it, and where the door is, all seen from himself. It says where to run, and how fast.
- School: small herds of 6 to 18, new places every evening. Pay: every second that a giraffe is outside costs, and more if it is far from the door. All of them are afraid of him.
- Exams: 40 giraffes; then one last giraffe that is afraid of him; then, from the same places, one that is not and comes to him.
- The plain rule, with three tuned numbers: go behind the one that is furthest out until they are together, then behind the middle, seen from the door.
- Learning: an evolution strategy (Salimans et al. 2017): random changes of the weights, forwards and backwards on the same evenings, ranked and averaged.

Usage: GiraffesToBed [seed=3] [rounds=300]

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later. Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$modeswitch advancedrecords}
{$R giraffeview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Classes, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  NIGHTS = 100;                                           // evenings of an exam
  RATE = 10; DT = 1 / RATE;
  INPUTS = 12; UNITS = 12; OUTPUTS = 2; WEIGHTS_ = UNITS * (INPUTS + 1) + OUTPUTS * (UNITS + 1);
  PAIRS = 24; EVENINGS = 6;                               // tries in each round of the learning, evenings for each try
  MOST = 60;
  // the giraffes: metres and seconds
  SEE = 32.0;                                             // from here on they mind the dog
  ROOM = 4.5;                                             // they like so much room
  CLOSE_ = 0.4;                                           // and this much less when they are afraid
  LONELY = 8.0;                                           // so far from the middle of the others they begin to walk back to them, dog or no dog
  RUN_ = 5.5; STROLL = 0.5; LAGV = 0.35;                  // m/s, m/s, s
  APART = 2.0; TOGETHER = 1.05; AWAY = 1.0; ONWARD = 0.5; WOBBLE = 0.3;   // the weights of Stroembom's model
  BODY = 0.85;                                            // m: half the width of a giraffe
  // the dog
  SPRINT = 9.0; LAGD = 0.12;
  // the barn: its front is on y = 0, the meadow below it
  DOOR = 3.0; WIDE = 7.0; DEEP = 16.0;                    // m: half the door, half the barn, its length
  WINGX = 20.0; WINGY = -17.0;                            // the far ends of the two fences
  INSIDE = 2.0;                                           // m behind the door: this one is in bed

type
  TP = record x, y: double; end;
  TWeights = array[0..WEIGHTS_ - 1] of double;
  TBrain = (bNet, bRule, bHome);                          // the network, the plain rule, somebody who simply goes home
  TEvening = record n: integer; Friend: boolean; Long: double; Mid, Dog: TP; Wide_: double; end;
  TResult = record Cost, Time, Behind: double; InBed, Steps: integer; Hist: array[0..60] of double; end;
  TMarks = record All_, Time: double; end;                // the part of the evenings with everybody in bed, and the seconds these took on average
  TExam = record Herd, Shy, Friend: TMarks; end;          // for 40 giraffes, for the last one, and for one that is not afraid

operator + (const a, b: TP): TP; inline; begin Result.x := a.x + b.x; Result.y := a.y + b.y; end;
operator - (const a, b: TP): TP; inline; begin Result.x := a.x - b.x; Result.y := a.y - b.y; end;
operator * (const k: double; const a: TP): TP; inline; begin Result.x := k * a.x; Result.y := k * a.y; end;
function P(x, y: double): TP; inline; begin Result.x := x; Result.y := y; end;
function Len(const a: TP): double; inline; begin Result := Sqrt(a.x * a.x + a.y * a.y); end;
function Any(): TP; inline; begin repeat Result.x := 2 * Random - 1; Result.y := 2 * Random - 1; until Result.x * Result.x + Result.y * Result.y < 1; end;     // a small push from anywhere
function Unit_(const a: TP): TP; inline; begin Result := (1 / Max(1e-9, Len(a))) * a; end;

var
  RuleA, RuleF, RuleStop: double;                         // the rule's r_a, the factor of its f(N), and at how many r_a from the nearest giraffe it stands still
  Net: TNNet; Weights: TWeights; Brain: TBrain;
  A, V, H, Old: array[0..MOST - 1] of TP; Far: array[0..MOST - 1, 0..MOST - 1] of double; InBed: array[0..MOST - 1] of integer;     // place, speed, the way it looks, the step at which it came in (-1: outside)
  Dog, DogV: TP; Keep: boolean = false; Way: array of array[0..1] of TP; First, Later: array[0..MOST - 1] of TP;      // for the drawings: the dog and the first giraffe in every step, everybody at the start and after 4 s

function NewNet(): TNNet;
begin
  Result := TNNet.Create(); Result.AddLayer([TNNetInput.Create(1, 1, INPUTS), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(OUTPUTS)]);       // TNNetFullConnect: tanh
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

function Evening(n: integer; Friend: boolean): TEvening;
begin
  Result.n := n; Result.Friend := Friend; Result.Long := 60;
  Result.Mid := P(9 * (2 * Random - 1), -26 - 20 * Random); Result.Wide_ := 2.4 * Sqrt(n) + 2;
  Result.Dog := Result.Mid + P(18 * (2 * Random - 1), 18 * (2 * Random - 1));
  if n = 1 then begin Result.Mid := P(10 * (2 * Random - 1), -14 - 10 * Random); Result.Dog := Result.Mid + P(10 * (2 * Random - 1), 10 * (2 * Random - 1)); end;    // the last one is left near the barn
  if Result.Dog.y > -2 then Result.Dog.y := -2;
end;

procedure OffFence(var q: TP; const a, b: TP; r: double);  // keeps a round body off a fence
var t, d: double; c: TP;
begin
  c := b - a; t := EnsureRange(((q.x - a.x) * c.x + (q.y - a.y) * c.y) / (c.x * c.x + c.y * c.y), 0, 1); c := a + t * c; d := Len(q - c);
  if d < r then q := c + (r / Max(1e-6, d)) * (q - c);
end;

function Crosses(const p, q, a, b: TP): boolean;            // the way from p to q goes through the fence from a to b
  function Side(const u, v, w: TP): double; begin Result := (v.x - u.x) * (w.y - u.y) - (v.y - u.y) * (w.x - u.x); end;
begin
  Result := (Side(p, q, a) * Side(p, q, b) < 0) and (Side(a, b, p) * Side(a, b, q) < 0);
end;

procedure OffBarn(var q: TP; r: double; Fits: boolean);    // keeps it out of the walls; through the door it may go
begin
  if (q.y < -r) or (Abs(q.x) > WIDE + r) or (q.y > DEEP + r) then exit;
  if Fits and (Abs(q.x) < DOOR) then begin if Abs(q.x) > DOOR - r then q.x := Sign(q.x) * (DOOR - r); exit; end;
  if (q.y < 1.5) then q.y := -r else if Abs(q.x) > WIDE - 2 then q.x := Sign(q.x) * (WIDE + r) else if q.y > DEEP - 2 then q.y := DEEP + r;
end;

procedure See_(k: integer; const d: TP);                     // where something is, seen from the dog: the way there, and which direction
var u: TP;
begin
  u := Unit_(d); with Net.Layers[0].Output do begin FData[k] := d.x / 20; FData[k + 1] := d.y / 20; FData[k + 2] := u.x; FData[k + 3] := u.y; end;
end;

procedure Walls(i: integer);                               // fences and barn; Old: where it was before this step. Nobody gets through, however hard the others push
var k: integer; u, w, z: TP;
begin
  for k := 0 to 1 do
  begin
    u := P((2 * k - 1) * DOOR, 0); w := P((2 * k - 1) * WINGX, WINGY); z := P((2 * k - 1) * 300, WINGY); OffFence(A[i], u, w, BODY); OffFence(A[i], w, z, BODY);
    if Crosses(Old[i], A[i], u, w) or Crosses(Old[i], A[i], w, z) then A[i] := Old[i];
  end;
  OffBarn(A[i], BODY, true);
end;

function Play(const E: TEvening): TResult;
var
  s, i, j, m, n, Left_, far_: integer; Mid, Goal, f, c, d, w: TP; r, a_, x, Fear, Alone, Pull, room_, most_: double; Rule: TP; Freeze: boolean;
begin
  Result := Default(TResult); n := E.n; Dog := E.Dog; DogV := P(0, 0);
  for i := 0 to n - 1 do
  begin
    A[i] := E.Mid + P(E.Wide_ * RandG(0, 0.5), E.Wide_ * RandG(0, 0.5));
    if (n > 1) and (Random < 0.12) then A[i] := P(24 * (2 * Random - 1), -18 - 36 * Random);                                     // a few stand far away
    if (n > 1) and (A[i].y > WINGY - 1.5) then A[i].y := WINGY - 1.5 - 4 * Random;                               // nobody begins behind a fence
    a_ := 2 * Pi * Random; H[i] := P(Cos(a_), Sin(a_)); V[i] := P(0, 0); InBed[i] := -1;
  end;
  for s := 0 to Round(E.Long * RATE) - 1 do
  begin
    // --- what is to be seen: the middle of those outside, and the one furthest from it
    Mid := P(0, 0); Left_ := 0; for i := 0 to n - 1 do if InBed[i] < 0 then begin Mid := Mid + A[i]; Inc(Left_); end;
    if Left_ = 0 then break;
    Mid := (1 / Left_) * Mid; far_ := -1; most_ := -1; for i := 0 to n - 1 do if InBed[i] < 0 then begin r := Len(A[i] - Mid); if r > most_ then begin most_ := r; far_ := i; end; end;
    d := Unit_(Dog - Mid); c := Unit_(Mid); if d.x * c.x + d.y * c.y > 0.707 then Result.Behind := Result.Behind + 1;      // he is behind them, seen from the door: within 45 degrees
    // --- the dog decides
    case Brain of
      bNet:
        begin
          See_(0, Mid - Dog); See_(4, A[far_] - Dog); See_(8, P(0, 0) - Dog);
          TNNetFullConnect(Net.Layers[1]).ComputeCPU(); TNNetFullConnect(Net.Layers[2]).ComputeCPU();
          Goal := P(Net.Layers[2].Output.FData[0], Net.Layers[2].Output.FData[1]); r := Len(Goal); if r > 1 then Goal := (1 / r) * Goal;
          Goal := SPRINT * Goal;
        end;
      bRule:
        begin                                               // Stroembom's shepherd, with this dog's legs
          Freeze := false; for i := 0 to n - 1 do if (InBed[i] < 0) and (Len(A[i] - Dog) < RuleStop * RuleA) then Freeze := true;
          if most_ > RuleF * RuleA * Power(Left_, 2 / 3) then Rule := A[far_] + RuleA * Unit_(A[far_] - Mid) else Rule := Mid + (RuleA * Sqrt(Left_)) * Unit_(Mid);
          Goal := SPRINT * Unit_(Unit_(Rule - Dog) + WOBBLE * Any()); if Freeze then Goal := P(0, 0);
        end;
      bHome: begin Goal := P(0, INSIDE + 6) - Dog; if Dog.y < -1 then Goal := P(0, -0.5) - Dog; Goal := (0.35 * SPRINT) * Unit_(Goal); end;
    end;
    DogV := DogV + (1 - Exp(-DT / LAGD)) * (Goal - DogV); Dog := Dog + DT * DogV; if Brain <> bHome then OffBarn(Dog, 0.5, false);
    // --- the giraffes
    for i := 0 to n - 2 do if InBed[i] < 0 then for j := i + 1 to n - 1 do if InBed[j] < 0 then begin r := Len(A[i] - A[j]) + 1e-6; Far[i, j] := r; Far[j, i] := r; end;
    Old := A;
    for i := 0 to n - 1 do if InBed[i] < 0 then
    begin
      d := A[i] - Dog; r := Len(d); Fear := EnsureRange(1.3 * (SEE - r) / SEE, 0, 1); room_ := ROOM * (1 - CLOSE_ * Fear);
      f := P(0, 0); c := P(0, 0); m := 0;
      for j := 0 to n - 1 do if (j <> i) and (InBed[j] < 0) then
      begin
        r := Far[i, j]; if r < room_ then f := f + ((room_ - r) / room_ / r) * (A[i] - A[j]); c := c + A[j]; Inc(m);
      end;
      if m > 0 then c := (1 / m) * c - A[i]; r := Len(c); Alone := EnsureRange((r - LONELY) / LONELY, 0, 1); Pull := Max(Fear, Alone); if r > 3 then c := (3 / r) * c; c := (1 / 3) * c;
      r := Len(d); x := Len(f); if x > 1 then f := (1 / x) * f;
      if E.Friend and (i = 0) then
      begin                                                 // she is not afraid of him: she comes, and stops when she is there
        w := (-1 / Max(0.1, r)) * d; x := EnsureRange((r - 1.6) / 2, 0, 1); w := (RUN_ * x) * Unit_(w + 0.3 * WOBBLE * Any());
      end
      else
      begin
        w := APART * f + (TOGETHER * Pull) * c + (AWAY * Fear * (1 + 2 * Max(0, 1 - r / 5))) * Unit_(d) + (ONWARD * Pull) * H[i] + WOBBLE * Any();
        r := Len(w); if r > 1 then w := (1 / r) * w; w := Max(STROLL, RUN_ * Max(Max(Fear, 0.7 * Alone), Min(1, 1.2 * x))) * w;
      end;
      V[i] := V[i] + (1 - Exp(-DT / LAGV)) * (w - V[i]); A[i] := A[i] + DT * V[i]; if Len(V[i]) > 0.3 then H[i] := Unit_(H[i] + (3 * DT) * V[i]);
      Walls(i);
    end;
    for i := 0 to n - 2 do if InBed[i] < 0 then for j := i + 1 to n - 1 do if (InBed[j] < 0) and (Far[i, j] < 2 * BODY + 1.5) then begin d := A[i] - A[j]; r := Len(d); if (r < 2 * BODY) and (r > 1e-6) then begin d := ((BODY - r / 2) / r) * d; A[i] := A[i] + d; A[j] := A[j] - d; Walls(i); Walls(j); end; end;     // nobody walks through anybody
    for i := 0 to n - 1 do if (InBed[i] < 0) and (A[i].y > INSIDE) and (Abs(A[i].x) < WIDE) then InBed[i] := s;
    // --- the pay
    x := 0; for i := 0 to n - 1 do if InBed[i] < 0 then x := x + 1 + 0.05 * Len(A[i]); Result.Cost := Result.Cost + x / n / (E.Long * RATE); Result.Steps := s + 1;
    if (s mod RATE = 0) and (s div RATE <= 60) then Result.Hist[s div RATE] := Len(A[0]);
    if Keep then begin SetLength(Way, s + 1); Way[s, 0] := Dog; Way[s, 1] := A[0]; if s = 0 then First := A; if s = 40 then Later := A; end;
  end;
  for i := 0 to n - 1 do if InBed[i] >= 0 then Inc(Result.InBed); Result.Time := Result.Steps * DT; Result.Behind := Result.Behind / Result.Steps;
end;

procedure Learn(Seed, Rounds: integer);
var W, Try_, M1, M2, Grad: TWeights; Noise: array[0..PAIRS - 1] of TWeights; Cost: array[0..2 * PAIRS - 1] of double; Order: array[0..2 * PAIRS - 1] of integer; r, i, j, k: integer; x, Big: double; Start_: longint;
begin
  Brain := bNet; RandSeed := Seed; for i := 0 to WEIGHTS_ - 1 do W[i] := RandG(0, 0.3);
  FillChar(M1, SizeOf(M1), 0); FillChar(M2, SizeOf(M2), 0);
  for r := 1 to Rounds do
  begin
    Big := 0.15 * Power(0.3, r / Rounds); for j := 0 to PAIRS - 1 do for i := 0 to WEIGHTS_ - 1 do Noise[j][i] := RandG(0, 1);
    Start_ := Random(1000000000);
    for j := 0 to PAIRS - 1 do for k := 0 to 1 do
    begin
      for i := 0 to WEIGHTS_ - 1 do Try_[i] := W[i] + (1 - 2 * k) * Big * Noise[j][i];
      SetWeights(Try_); x := 0;
      for i := 0 to EVENINGS - 1 do begin RandSeed := Start_ + i; x := x + Play(Evening(6 + Random(13), false)).Cost; end;
      Cost[2 * j + k] := x;
    end;
    RandSeed := Start_ + 77;
    for i := 0 to 2 * PAIRS - 1 do begin j := i; while (j > 0) and (Cost[Order[j - 1]] > Cost[i]) do begin Order[j] := Order[j - 1]; Dec(j); end; Order[j] := i; end;
    FillChar(Grad, SizeOf(Grad), 0);
    for j := 0 to 2 * PAIRS - 1 do begin x := (j / (2 * PAIRS - 1) - 0.5) * (1 - 2 * (Order[j] mod 2)); for i := 0 to WEIGHTS_ - 1 do Grad[i] := Grad[i] + x * Noise[Order[j] div 2][i]; end;
    for i := 0 to WEIGHTS_ - 1 do
    begin                                                   // one step (Adam)
      M1[i] := 0.9 * M1[i] + 0.1 * Grad[i]; M2[i] := 0.99 * M2[i] + 0.01 * Sqr(Grad[i]);
      W[i] := W[i] - 0.06 * Power(0.1, r / Rounds) * (M1[i] / (1 - Power(0.9, r))) / (Sqrt(M2[i] / (1 - Power(0.99, r))) + 1e-8);
    end;
    end;
  Weights := W; SetWeights(W);
end;

function Marks(Good: integer; Seconds: double): TMarks; begin Result.All_ := Good / NIGHTS; Result.Time := Seconds / Max(1, Good); end;

function Herd(const Name: string; n: integer): TMarks;
var i, All_, In_: integer; T: double; E: TEvening; R: TResult;
begin
  All_ := 0; In_ := 0; T := 0;
  for i := 1 to NIGHTS do begin RandSeed := 4711 + i; E := Evening(n, false); if n > 1 then E.Long := 120; R := Play(E); Inc(In_, R.InBed); if R.InBed = n then begin Inc(All_); T := T + R.Time; end; end;
  WriteLn(Format('  %-28s %5.1f %% in bed, all of them on %d of %d evenings, in %.1f s', [Name, 100 * In_ / n / NIGHTS, All_, NIGHTS, T / Max(1, All_)]));
  Result := Marks(All_, T);
end;

function Calf(const Name: string): TMarks;                  // the same evenings as for one shy giraffe
var i, In_: integer; T, D0, D1: double; R: TResult;
begin
  In_ := 0; T := 0; D0 := 0; D1 := 0;
  for i := 1 to NIGHTS do begin RandSeed := 4711 + i; R := Play(Evening(1, true)); if R.InBed = 1 then begin Inc(In_); T := T + R.Time; end else begin D0 := D0 + R.Hist[0]; D1 := D1 + R.Hist[30]; end; end;
  Write(Format('  %-28s in bed on %d of %d evenings', [Name, In_, NIGHTS])); if In_ > 0 then Write(Format(', in %.1f s', [T / In_])); if In_ < NIGHTS then Write(Format('; %.0f m from the door at first, %.0f m after 30 s', [D0 / (NIGHTS - In_), D1 / (NIGHTS - In_)])); WriteLn;
  Result := Marks(In_, T);
end;

function Exam(const Name: string): TExam;
begin
  WriteLn(Name); Herd('12 giraffes', 12); Result.Herd := Herd('40 giraffes', 40); Result.Shy := Herd('the last one, afraid of him', 1); Result.Friend := Calf('the last one, not afraid');
end;

function JsonMarks(const M: TMarks): string; begin Result := '{"all":' + JsonNumber(M.All_, 2) + ',"time":' + JsonNumber(M.Time, 2) + '}'; end;

function PageData(const Dog, Rule: TExam; const Home: TMarks): string;
begin
  Result := Format('{"net":%s,"evenings":%d,"herd":%s,"shy":%s,"friend":%s,"rule":%s,"ruleFriend":%s,"home":%s}',
    [JsonNet(Net), NIGHTS, JsonMarks(Dog.Herd), JsonMarks(Dog.Shy), JsonMarks(Dog.Friend), JsonMarks(Rule.Herd), JsonMarks(Rule.Friend), JsonMarks(Home)]);
end;

procedure Draw(const Title: string; Herd_: boolean);        // from above; a character is 2 m wide and 3 m high
var M: array[0..23] of string[72]; k: integer;
  procedure Dot(const q: TP; c: char); var x, y: integer; begin x := 36 + Round(q.x / 2); y := Round(-q.y / 3) + 2; if (x >= 1) and (x <= 72) and (y >= 0) and (y <= 23) then M[y][x] := c; end;
begin
  for k := 0 to 23 do M[k] := StringOfChar(' ', 72);
  for k := 0 to 170 do begin Dot(P(DOOR + 0.1 * k, -0.1 * k), '\'); Dot(P(-DOOR - 0.1 * k, -0.1 * k), '/'); end; for k := -7 to 7 do if Abs(k) > DOOR then Dot(P(k, 1), '#'); for k := 0 to 1 do begin Dot(P(-7, 3), '#'); Dot(P(7, 3), '#'); end;
  if Herd_ then begin for k := 0 to 39 do Dot(First[k], 'o'); for k := 0 to Min(High(Way), 60) do Dot(Way[k, 0], '.'); Dot(Way[0, 0], 'D'); end
  else begin for k := 0 to High(Way) do begin Dot(Way[k, 1], '*'); if k mod 3 = 0 then Dot(Way[k, 0], '.'); end; Dot(Way[0, 0], 'D'); Dot(Way[0, 1], 'o'); end;
  WriteLn('  ', Title); for k := 0 to 23 do if Trim(M[k]) <> '' then WriteLn('  ', TrimRight(M[k])); WriteLn;
end;

function Arg(const Name: string; Default_: integer): integer;
var i: integer;
begin Result := Default_; for i := 1 to ParamCount do if Copy(ParamStr(i), 1, Length(Name) + 1) = Name + '=' then Result := StrToInt(Copy(ParamStr(i), Length(Name) + 2, 9)); end;

var DogExam, RuleExam: TExam; Home: TMarks;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Net := NewNet(); Learn(Arg('seed', 3), Arg('rounds', 300)); DogExam := Exam('The dog, a small network');
  Brain := bRule; RuleA := 3.32; RuleF := 1.72; RuleStop := 0.11; RuleExam := Exam('The plain rule, tuned');
  Brain := bHome; WriteLn('He simply walks home'); Home := Calf('the last one, not afraid'); WriteLn;
  Brain := bNet; Keep := true; RandSeed := 3; Play(Evening(40, false)); Draw('one evening from above (o: giraffes, D: the dog, .: his first six seconds):', true);
  RandSeed := 5; Play(Evening(1, true)); Draw('the one who is not afraid (o: she, *: her way, D: the dog, .: his way):', false);
  SavePage('GiraffesToBed.html', PageText('40 giraffes. One small dog. Bedtime.', 'giraffeView', PageData(DogExam, RuleExam, Home), 'exampleNet'));
  Net.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
