program CrackThisEgg;
(*
Crack this egg. Gently.

A two-ton wrecking ball hangs from the trolley of a crane and is already swinging. Ten seconds later it has to touch an ostrich egg so softly that the shell
cracks and nothing else happens. A network of 24 tanh units reads where trolley, rope and ball are and how fast they move, and says how hard the trolley is
pushed, twenty times a second. It learns through the simulated swing: how much the end changes with every push is carried back from the last moment to the first.

  CrackThisEgg                                   one network, its blind twin and two rules: seven minutes on one core
  CrackThisEgg seeds=4 longer=0.3                four networks and four blind twins, also with a rope that is 0.3 m longer than the one they learned with
  CrackThisEgg do=learn seed=1 net=net1.nn       learns and keeps the network
  CrackThisEgg do=list net=net1.nn               how the first eggs of the examination go
  CrackThisEgg do=record net=net1.nn egg=3 out=run.txt    the whole motion for egg number 3, a hundred lines a second
                                                 (seconds=16: for longer; who=1: the plain push, who=2: the regulator)

The table also writes the page CrackThisEgg.html, on which the first network drives and the visitor can try it.

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R eggview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Classes, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  G = 9.81;
  TROLLEY = 3000.0; BALL = 2000.0;               // kg; the cab with the driver runs on the jib like a trolley
  PUSH = 4000.0;                                 // N, the most its motor can do: 0.8 m/s2 for trolley and ball together, like the trolley of a harbour crane
  TICK = 0.05; FINE = 5;                         // seconds between two decisions, and steps of the swing in between while it learns
  ARRIVE = 10.0; WATCH = 12.0;                   // when the ball has to be there, and until when it is watched
  STEPS = Round(WATCH / TICK); DUE = Round(ARRIVE / TICK);
  INPUTS = 15; UNITS = 24;
  AIM = 0.010;                                   // m: the ball is to turn round this far behind the place of the shell
  BEHIND = 0.25;                                 // m: by then the trolley is to hang back this far, so that the ball does turn round
  { The egg. An ostrich egg between bare steel plates breaks at 397 N (Juang and others 2017, along) and at 532 to 905 N (Nedomova and others 2013, six eggs, along and across).
    Its shell gives way by 1 mm for about 1,000 N. The back of its chair gives way by 1 mm for 200 N (our choice). }
  WEAK = 400.0; STRONG = 900.0;                  // N: every egg breaks somewhere in between; the network is not told where
  STIFF = 1 / (1 / 1.0e6 + 1 / 2.0e5);           // N/m
  REST = 0.1;                                    // a broken shell still pushes back with this share of the force that broke it
  OPENED = 0.02; SMASHED = 0.05;                 // m: fixed before the last runs. Opened: the shell is broken and the ball never went deeper than 2 cm.
                                                 // Smashed: deeper than 5 cm, more than the air under the shell of an egg that is about to hatch

type
  TState = record x, v, a, w: double; end;       // trolley: place (the egg is at 0) and speed; rope: angle and its rate
  TDriver = (dNet, dPush, dRegulator);
  TEgg = record Start: TState; Strength: double; end;
  TEnd = record Touch, Depth: double; Broken: boolean; end;

var
  Rope: double = 6.0;                            // m, from the trolley to the middle of the ball
  Net: TNNet; Error_: TNNetVolume; Blind: boolean = false; Gain: array[0..STEPS] of array[0..4] of double; Fastest, Quickest: double;

function Place(const S: TState): double; begin Result := S.x + Rope * Sin(S.a); end;                   // of the front of the ball, seen from the shell
function Speed(const S: TState): double; begin Result := S.v + Rope * S.w * Cos(S.a); end;

function NewEgg(): TEgg;
var b, p: double;
begin
  b := 0.10 + 0.20 * Random; p := 2 * Pi * Random; Result.Strength := WEAK + (STRONG - WEAK) * Random;       // the ball swings out by 6 to 17 degrees
  Result.Start.x := -8 - 2 * Random; Result.Start.v := 0; Result.Start.a := b * Sin(p); Result.Start.w := b * Sqrt(G / Rope) * Cos(p);
end;

// The swing: what a push F (N) and the shell (Shell, N, against the ball) do to trolley and rope
procedure Accelerations(const S: TState; F, Shell: double; out ax, aa: double);
var sn, cs: double;
begin
  sn := Sin(S.a); cs := Cos(S.a); ax := (F + BALL * Rope * S.w * S.w * sn + BALL * G * sn * cs - Shell * sn * sn) / (TROLLEY + BALL * sn * sn);
  aa := -(ax * cs + G * sn + Shell * cs / BALL) / Rope;
end;

procedure Move(var S: TState; ax, aa, h: double); begin S.v := S.v + h * ax; S.w := S.w + h * aa; S.x := S.x + h * S.v; S.a := S.a + h * S.w; end;

// ---- the drivers ------------------------------------------------------------------------------------------------------------------------------------

function Steep(x: double): double; begin Result := 1 - Sqr(Tanh(x)); end;

// The push that the network wants; Slope: how much it changes with the network's output
function Wanted(const S: TState; t: double; out Slope: double): double;
var I: TNNetVolume; b, c, u: double;
begin
  I := Net.Layers[0].Output; b := Place(S); c := Speed(S); t := Min(t, ARRIVE); I.Fill(0);
  I.FData[0] := S.x / 5; I.FData[1] := S.v / 2; I.FData[2] := Tanh(2 * S.x); I.FData[3] := 2 * t / ARRIVE - 1; I.FData[4] := Exp((t - ARRIVE) / 1.5);
  if not Blind then
  begin                                          // rope and ball; what is small near the egg is shown larger, too
    I.FData[5] := 3 * S.a; I.FData[6] := 3 * S.w; I.FData[7] := b / 5; I.FData[8] := c / 2; I.FData[9] := Tanh(2 * b); I.FData[10] := Tanh(4 * c);
    I.FData[11] := Tanh(15 * b); I.FData[12] := Tanh(15 * c); I.FData[13] := Tanh(15 * S.a); I.FData[14] := Tanh(15 * S.w);
  end;
  TNNetFullConnect(Net.Layers[1]).ComputeCPU(); TNNetFullConnect(Net.Layers[2]).ComputeCPU();
  u := Tanh(Net.Layers[2].Output.FData[0]); Slope := PUSH * (1 - u * u); Result := PUSH * u;
end;

// As fast as it can towards the egg, and brakes in time so that the trolley stops above it. The ball does not come into it
function PlainPush(const S: TState): double;
const EASY = 0.8 * PUSH / (TROLLEY + BALL);
var Way: double;
begin Way := AIM - S.x; Result := EnsureRange(20000 * (Sign(Way) * Sqrt(2 * EASY * Abs(Way)) * Min(1, Abs(Way) * 4) - S.v), -PUSH, PUSH); end;

{ The rule out of the textbook: a linear quadratic regulator with an end. For a small swing the best push is a weighted sum of the state; the weights are
  calculated backwards from the end, with the same wishes for the last moment as the network has. }
procedure MakeRegulator();
var A, P, Q, C: array[0..3, 0..3] of double; B, PB, K: array[0..3] of double; T: array[0..3] of double; i, j, l, n: integer; R, D, h: double; L_: array[0..3] of double;
  procedure AddWish(const W: array of double; Goal, Weight: double);       // Weight * (W . state - Goal)^2
  var i, j: integer; begin for i := 0 to 3 do begin L_[i] := L_[i] - Weight * Goal * W[i]; for j := 0 to 3 do P[i, j] := P[i, j] + Weight * W[i] * W[j]; end; end;
begin
  h := TICK / 50; FillChar(A, SizeOf(A), 0); FillChar(B, SizeOf(B), 0); FillChar(P, SizeOf(P), 0); FillChar(L_, SizeOf(L_), 0);
  for i := 0 to 3 do A[i, i] := 1;
  for n := 1 to 50 do                            // state: x, v, a, w after a tick, for a small swing
  begin
    for j := 0 to 3 do
    begin
      A[1, j] := A[1, j] + h * BALL * G / TROLLEY * A[2, j]; A[3, j] := A[3, j] - h * (1 + BALL / TROLLEY) * G / Rope * A[2, j]; A[0, j] := A[0, j] + h * A[1, j]; A[2, j] := A[2, j] + h * A[3, j];
    end;
    B[1] := B[1] + h * (BALL * G / TROLLEY * B[2] + 1 / TROLLEY); B[3] := B[3] - h * ((1 + BALL / TROLLEY) * G / Rope * B[2] + 1 / (TROLLEY * Rope)); B[0] := B[0] + h * B[1]; B[2] := B[2] + h * B[3];
  end;
  AddWish([1, 0, Rope, 0], AIM, 1); AddWish([0, 1, 0, Rope], 0, 1); AddWish([0, 0, Rope, 0], BEHIND, 0.01); AddWish([0, 1, 0, 0], 0, 0.01); R := 1e-13;
  for n := DUE - 1 downto 0 do
  begin
    for i := 0 to 3 do begin PB[i] := 0; for l := 0 to 3 do PB[i] := PB[i] + P[i, l] * B[l]; end;
    D := R; for i := 0 to 3 do D := D + B[i] * PB[i];
    for j := 0 to 3 do begin K[j] := 0; for i := 0 to 3 do K[j] := K[j] + PB[i] * A[i, j]; K[j] := K[j] / D; Gain[n, j] := K[j]; end;
    Gain[n, 4] := 0; for i := 0 to 3 do Gain[n, 4] := Gain[n, 4] + L_[i] * B[i] / D;
    for i := 0 to 3 do for j := 0 to 3 do C[i, j] := A[i, j] - B[i] * K[j];
    for i := 0 to 3 do begin T[i] := 0; for l := 0 to 3 do T[i] := T[i] + C[l, i] * L_[l]; end;
    for i := 0 to 3 do for j := 0 to 3 do begin Q[i, j] := 0; for l := 0 to 3 do Q[i, j] := Q[i, j] + P[i, l] * A[l, j]; end;
    for i := 0 to 3 do for j := 0 to 3 do begin P[i, j] := R * K[i] * K[j]; for l := 0 to 3 do P[i, j] := P[i, j] + C[l, i] * Q[l, j] - C[l, i] * PB[l] * K[j]; end;
    for i := 0 to 3 do L_[i] := T[i];
  end;
end;

function Regulated(const S: TState; k: integer): double;
begin
  if k >= DUE then Exit(EnsureRange(-20000 * S.v, -PUSH, PUSH));               // done: the trolley stops where it is, behind the ball, which swings back
  Result := EnsureRange(-(Gain[k, 0] * S.x + Gain[k, 1] * S.v + Gain[k, 2] * S.a + Gain[k, 3] * S.w + Gain[k, 4]), -PUSH, PUSH);
end;

function Drive(Who: TDriver; const S: TState; k: integer): double;
var Slope: double;
begin case Who of dNet: Result := Wanted(S, k * TICK, Slope); dPush: Result := PlainPush(S); else Result := Regulated(S, k); end; end;

// ---- one egg --------------------------------------------------------------------------------------------------------------------------------------------

function Try_(Who: TDriver; const Egg: TEgg; Log: TStrings = nil; Ticks: integer = STEPS): TEnd;
const H = 0.001;
var S: TState; k, j: integer; F, Shell, b, ax, aa: double; Lamps: string;
begin
  S := Egg.Start; Result.Touch := 0; Result.Depth := -99; Result.Broken := false; Lamps := '';
  for k := 0 to Ticks - 1 do
  begin
    F := Drive(Who, S, k); if (Log <> nil) and (Who = dNet) then begin Lamps := ''; for j := 0 to UNITS - 1 do Lamps := Lamps + Format(' %.2f', [Net.Layers[1].Output.FData[j]]); end;
    for j := 0 to Round(TICK / H) - 1 do
    begin
      b := Place(S); Shell := 0; Result.Depth := Max(Result.Depth, b);
      if b > 0 then
      begin
        if Result.Touch = 0 then Result.Touch := Speed(S);
        if not Result.Broken then begin Shell := STIFF * b; Result.Broken := Shell >= Egg.Strength; end; if Result.Broken then Shell := REST * Egg.Strength;
      end;
      Accelerations(S, F, Shell, ax, aa); Fastest := Max(Fastest, Abs(S.v)); Quickest := Max(Quickest, Abs(ax));
      if (Log <> nil) and (j mod 10 = 0) then Log.Add(Format('%.2f %.5f %.5f %.6f %.6f %.0f %.0f %d', [k * TICK + j * H, S.x, S.v, S.a, S.w, F, Shell, Ord(Result.Broken)]) + Lamps);
      Move(S, ax, aa, H);
    end;
  end;
end;

function At_(var A: array of double; Share: double): double;                   // the value below which this share lies
var i, j: integer; t: double;
begin
  for i := 1 to High(A) do begin t := A[i]; j := i - 1; while (j >= 0) and (A[j] > t) do begin A[j + 1] := A[j]; Dec(j); end; A[j + 1] := t; end; Result := A[Round(Share * High(A))];
end;

function Exam(Who: TDriver; const Name: string; Eggs: integer = 1000): double;
var i, Opened_, Smashed_, Whole: integer; E: TEnd; Touch, Depth: array of double;
begin
  RandSeed := 4711; Opened_ := 0; Smashed_ := 0; Whole := 0; Fastest := 0; Quickest := 0; SetLength(Touch, Eggs); SetLength(Depth, Eggs);
  for i := 0 to Eggs - 1 do
  begin
    E := Try_(Who, NewEgg()); Touch[i] := 100 * E.Touch; Depth[i] := 100 * E.Depth;
    if not E.Broken then Inc(Whole) else if E.Depth <= OPENED then Inc(Opened_); if E.Depth > SMASHED then Inc(Smashed_);
  end;
  Result := 100 * Opened_ / Eggs;
  WriteLn(Format('%-22s opened %5.1f %%, still whole %5.1f %%, smashed %5.1f %%; touches at %5.1f cm/s (%.1f to %.1f), goes %5.1f cm deep (95 of 100 less than %.1f, all less than %.1f); trolley up to %.1f m/s, %.1f m/s2',
    [Name, Result, 100 * Whole / Eggs, 100 * Smashed_ / Eggs, At_(Touch, 0.5), At_(Touch, 0.05), At_(Touch, 0.95), At_(Depth, 0.5), At_(Depth, 0.95), At_(Depth, 1), Fastest, Quickest])); Flush(Output);
end;

// ---- learning -------------------------------------------------------------------------------------------------------------------------------------------

function Soft(e, s: double; out Slope: double): double; begin Result := Sqrt(e * e + s * s); Slope := e / Result; Result := Result - s; end;

{ One swing without a shell, and what every push had to do with its end. The loss: at ARRIVE the ball should be at AIM and at rest, the trolley at rest and BEHIND it;
  and at no time should the ball be further than AIM. dx, dv, da, dw: how much the loss changes with the state; carried back step by step. }
function Lesson(): double;
var S: TState; At1: array[0..STEPS] of TState; In_: array[0..STEPS - 1, 0..FINE - 1] of TState; F: array[0..STEPS - 1] of double; I: TNNetVolume;
  k, j: integer; h, Slope, dx, dv, da, dw, dF, gv, gw, ax, aa, sn, cs, D, axa, axw, b, c, r, o: double;
begin
  h := TICK / FINE; S := NewEgg().Start; At1[0] := S; Result := 0; dx := 0; dv := 0; da := 0; dw := 0; I := Net.Layers[0].OutputError;
  for k := 0 to STEPS - 1 do
  begin
    F[k] := Wanted(S, k * TICK, Slope); for j := 0 to FINE - 1 do begin In_[k, j] := S; Accelerations(S, F[k], 0, ax, aa); Move(S, ax, aa, h); end; At1[k + 1] := S;
  end;
  for k := STEPS downto 1 do
  begin
    S := At1[k]; b := Place(S) - AIM; r := Rope * Cos(S.a);
    if b > 0 then begin Result := Result + 0.3 * TICK * b; dx := dx + 0.3 * TICK; da := da + 0.3 * TICK * r; end;
    if k = DUE then
    begin
      Result := Result + Soft(b, 0.003, o); dx := dx + o; da := da + o * r; Result := Result + Soft(Speed(S), 0.003, o); dv := dv + o; dw := dw + o * r; da := da - o * Rope * S.w * Sin(S.a);
      Result := Result + 0.1 * Soft(Rope * S.a - BEHIND, 0.02, o); da := da + 0.1 * o * Rope; Result := Result + 0.1 * Soft(S.v, 0.02, o); dv := dv + 0.1 * o;
    end;
    dF := 0;
    for j := FINE - 1 downto 0 do
    begin                                        // back through the swing
      S := In_[k - 1, j]; Accelerations(S, F[k - 1], 0, ax, aa); sn := Sin(S.a); cs := Cos(S.a); D := TROLLEY + BALL * sn * sn;
      axa := (BALL * Rope * S.w * S.w * cs + BALL * G * (cs * cs - sn * sn) - 2 * ax * BALL * sn * cs) / D; axw := 2 * BALL * Rope * S.w * sn / D;
      gv := dv + h * dx; gw := dw + h * da; da := da + h * (gv * axa - gw * (axa * cs - ax * sn + G * cs) / Rope); dw := gw + h * (gv - gw * cs / Rope) * axw; dv := gv; dF := dF + h * (gv - gw * cs / Rope) / D;
    end;
    S := At1[k - 1]; Wanted(S, (k - 1) * TICK, Slope); I.Fill(0); Error_.FData[0] := dF * Slope; Net.BackpropagateFromOutputError(Error_);      // back through the network, to what it saw
    b := Place(S); c := Speed(S); r := Rope * Cos(S.a); dx := dx + I.FData[0] / 5 + 2 * I.FData[2] * Steep(2 * S.x); dv := dv + I.FData[1] / 2;
    if Blind then Continue;
    o := I.FData[7] / 5 + 2 * I.FData[9] * Steep(2 * b) + 15 * I.FData[11] * Steep(15 * b); dx := dx + o; da := da + o * r;
    o := I.FData[8] / 2 + 4 * I.FData[10] * Steep(4 * c) + 15 * I.FData[12] * Steep(15 * c); dv := dv + o; dw := dw + o * r; da := da - o * Rope * S.w * Sin(S.a);
    da := da + 3 * I.FData[5] + 15 * I.FData[13] * Steep(15 * S.a); dw := dw + 3 * I.FData[6] + 15 * I.FData[14] * Steep(15 * S.w);
  end;
end;

procedure Learn(Seed, Rounds: integer; Sightless: boolean; Pace: double = 0.05);
const SWINGS = 32;
var i, k: integer;
begin
  RandSeed := Seed; Blind := Sightless; Net.Free; Net := TNNet.Create(); Net.AddLayer([TNNetInput.Create(1, 1, INPUTS, 1), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(1)]);   // TNNetFullConnect: tanh
  Net.Layers[2].MulWeights(0.1); Net.Layers[2].FlushWeightCache(); Net.SetBatchUpdate(true); for k := 1 to 2 do Net.Layers[k].InitAdam(0.9, 0.99, 1e-8); Net.ClearDeltas();
  for i := 1 to Rounds do
  begin
    Net.SetLearningRate(Pace * Power(0.02, i / Rounds) * Min(1, i / 50), 0); for k := 1 to SWINGS do Lesson();
    for k := 1 to 2 do Net.Layers[k].ForceMaxAbsoluteDelta(1); Net.CalcAdamDelta(); Net.UpdateWeightsAdam(); Net.ClearDeltas();
  end;
end;

// ---- what to do -----------------------------------------------------------------------------------------------------------------------------------------

function Option(const Name, Else_: string): string;
var i: integer;
begin Result := Else_; for i := 1 to ParamCount do if Copy(ParamStr(i), 1, Length(Name) + 1) = Name + '=' then Result := Copy(ParamStr(i), Length(Name) + 2, 200); end;

var k, Rounds, Seed: integer; Log: TStringList; Egg: TEgg; E: TEnd; Plain, Textbook, Learned: double; PageNet: string;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Error_ := TNNetVolume.Create(1, 1, 1); Rounds := StrToInt(Option('rounds', '4000')); Seed := StrToInt(Option('seed', '1'));
  if Option('do', 'table') = 'table' then
  begin
    MakeRegulator(); Plain := Exam(dPush, 'plain push'); Textbook := Exam(dRegulator, 'regulator'); Learned := 0; PageNet := '';
    for k := Seed to Seed + StrToInt(Option('seeds', '1')) - 1 do
    begin
      Learn(k, Rounds, false); if k = Seed then PageNet := JsonNet(Net);
      if k = Seed then Learned := Exam(dNet, Format('network %d', [k])) else Exam(dNet, Format('network %d', [k]));
      if Option('longer', '') <> '' then begin Rope := Rope + StrToFloat(Option('longer', '')); Exam(dNet, Format('  rope %.2f m', [Rope])); Rope := Rope - StrToFloat(Option('longer', '')); end;
      if Option('twin', '1') = '1' then begin Learn(k, Rounds, true); Exam(dNet, Format('its blind twin %d', [k])); end;
    end;
    if PageNet <> '' then SavePage('CrackThisEgg.html', PageText('Crack this egg. Gently.', 'eggView', Format('{"net":%s,"learned":%s,"plain":%s,"textbook":%s}',
      [PageNet, JsonNumber(Learned, 1), JsonNumber(Plain, 1), JsonNumber(Textbook, 1)]), 'exampleNet'));
  end;
  if Option('do', '') = 'learn' then begin Learn(Seed, Rounds, Option('blind', '0') = '1'); Exam(dNet, 'network'); Net.SaveToFile(Option('net', 'net.nn')); end;
  if (Option('do', '') = 'list') or (Option('do', '') = 'record') then
  begin
    Net := TNNet.Create(); Net.LoadFromFile(Option('net', 'net.nn')); Blind := Option('blind', '0') = '1'; MakeRegulator(); Log := TStringList.Create(); RandSeed := 4711;
    for k := 1 to StrToInt(Option('egg', '60')) do
    begin
      Egg := NewEgg(); if (Option('do', '') = 'record') and (k < StrToInt(Option('egg', '60'))) then Continue;
      Log.Clear; E := Try_(TDriver(StrToInt(Option('who', '0'))), Egg, Log, Round(StrToFloat(Option('seconds', '12')) / TICK));
      WriteLn(Format('egg %3d: starts %.2f m away, rope at %5.1f degrees and turning %5.1f degrees/s; the shell breaks at %3.0f N; touched at %.1f cm/s, broken %d, %.1f cm deep', [k, -Egg.Start.x, RadToDeg(Egg.Start.a), RadToDeg(Egg.Start.w), Egg.Strength, 100 * E.Touch, Ord(E.Broken), 100 * E.Depth]));
    end;
    if Option('do', '') = 'record' then Log.SaveToFile(Option('out', 'run.txt')); Log.Free;
  end;
  Error_.Free; Net.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
