program NotTouchingYou;
(*
NotTouchingYou: "I'm not touching you." A sister on the back seat of a car holds the tip of an arm next to her brother's face.

- One line, in cm: his cheek is at h (0: he sits upright, + he leans towards her), the tip at x > h; the gap is x - h. Thirty decisions a second.
- The arm is soft: the tip follows an order after a tenth of a second. Gravel makes it tremble, a bump kicks it to one side or the other, nobody knows to which.
- The sister, 12 tanh units, 133 weights: sees the gap, her own speed, the speed of his head and the road half a second ahead; says how fast the tip moves.
  Her pay is his annoyance, Exp(-gap / 2 cm) for each second. When the tip touches him, Mum scolds: a fine, and three seconds with her hands in her lap.
- The brother, just as small: sees the gap, how far he leans, both speeds and the road; says how fast his head moves. He pays for his annoyance and a little for leaning.
- Mum scolds the one whose hand it was, always the sister. She does not see who moved.
- Three lessons: the sister learns with a brother who only ducks away. Then the brother learns against her. Then she learns again.
- The learning is an evolution strategy (Salimans et al. 2017): random changes of the weights are tried forwards and backwards on the same drives, ranked, and averaged into one step.

Usage: NotTouchingYou [SEED [ROUNDS [twins]]]      (1 and 150; twins: a sister whose Mum says nothing, one who does not see the road, and a brother whose Mum scolds both)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R backseatview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  RATE = 30; DT = 1 / RATE; TICKS = 20 * RATE; AHEAD = 15;                         // a drive of 20 s; ticks: how far ahead she sees the road
  ARMFAST = 60.0; ARMLAG = 0.10; ARMLATE = 1;                                     // cm/s; s; ticks until an order arrives
  HEADFAST = 30.0; HEADLAG = 0.25; HEADLATE = 2; LEFT = -12.0; RIGHT = 60.0;      // his heavy head: cm/s; s; how far he can lean away and across the seat
  KICK = 22.0; GRAVEL = 2.4;                                                      // cm/s: what a bump and the gravel do to the tip
  LAP = 3 * RATE; START = 12.0; FAR_ = 2.0; FINE = 1.0; HISFINE = 4.0;            // ticks with her hands in her lap; where the tip starts; cm: his annoyance is Exp(-gap / FAR_); what a scolding costs
  INPUTS = 8; UNITS = 12; ALLWEIGHTS = UNITS * (INPUTS + 1) + UNITS + 1;
  PAIRS = 24; DRIVES = 4;                                                         // changes tried in one round, each on that many drives
  EXAMDRIVES = 300; EXAMMINUTES = EXAMDRIVES * TICKS / RATE / 60;

type
  TMum = (mHand, mNobody, mBoth);                                                 // whom she scolds
  THead = (hDuck, hLean, hNet, hMixed);                                           // who moves his head: a rule that ducks away and comes back slowly, one that leans across the seat, the network, all in turn
  TWeights = array[0..ALLWEIGHTS - 1] of double;
  TDrive = record Sister, Brother, Gap, Bump: double; NGap, NBump, Touches, His, Contact: integer; end;

var
  Sister, Brother: TNNet;

function NewNet(): TNNet;
begin Result := TNNet.Create(); Result.AddLayer([TNNetInput.Create(1, 1, INPUTS), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(1)]); end;      // TNNetFullConnect: tanh

function Ask(Net: TNNet; const See: array of double): double;                     // only the two layers with weights are computed: faster than Net.Compute
var i: integer;
begin
  for i := 0 to INPUTS - 1 do Net.Layers[0].Output.FData[i] := See[i];
  TNNetFullConnect(Net.Layers[1]).ComputeCPU(); TNNetFullConnect(Net.Layers[2]).ComputeCPU(); Result := Tanh(Net.Layers[2].Output.FData[0]);
end;

procedure MoveWeights(Net: TNNet; var W: TWeights; Write_: boolean);                  // reads or writes all weights of a network
var l, n, i, c: integer;
begin
  c := 0;
  for l := 1 to 2 do
  begin
    for n := 0 to Net.Layers[l].Neurons.Count - 1 do with Net.Layers[l].Neurons[n] do
    begin
      for i := 0 to Weights.Size - 1 do begin if Write_ then Weights.FData[i] := W[c] else W[c] := Weights.FData[i]; Inc(c); end;
      if Write_ then BiasWeight := W[c] else W[c] := BiasWeight; Inc(c);
    end;
    if Write_ then Net.Layers[l].FlushWeightCache();
  end;
end;

function Drive(Mum: TMum; Head: THead; SeesRoad: boolean = true; Show: boolean = false): TDrive;
var
  R: array[0..TICKS + AHEAD + 1] of double; i, k, Lap_, Until_, Leans, Shown: integer; x, v, h, vh, g, u, uh, Aim, Quick, MovedX, MovedH, Near: double; Resting: boolean;
  Orders: array[0..ARMLATE] of double; HeadOrders: array[0..HEADLATE] of double; PastV, PastH: array[0..5] of double;
begin
  FillChar(R, SizeOf(R), 0); i := Round(RATE * (0.5 + 2 * Random));                // the road: every 1.5 to 5 s a bump of 0.2 s
  while i < Length(R) - 8 do begin u := 0.35 + 0.65 * Random; for k := 0 to 5 do R[i + k] := u; i := i + Round(RATE * (1.5 + 3.5 * Random)); end;
  Result := Default(TDrive); h := 0; vh := 0; x := START; v := 0; u := 0; uh := 0; Lap_ := 0; Until_ := 0; Leans := 0; Aim := 0; Quick := 20; Resting := false; Shown := 0;
  FillChar(Orders, SizeOf(Orders), 0); FillChar(HeadOrders, SizeOf(HeadOrders), 0); FillChar(PastV, SizeOf(PastV), 0); FillChar(PastH, SizeOf(PastH), 0);
  if Head = hMixed then case Random(4) of 0, 1: Head := hNet; 2: Head := hDuck; else Head := hLean; end;
  for i := 0 to TICKS - 1 do
  begin
    g := x - h; Near := Exp(-Max(0, g) / FAR_);
    if (Head <> hNet) and (i >= Until_) then
    begin
      if Head = hDuck then begin Until_ := i + Round(RATE * (0.4 + 1.1 * Random)); Aim := -10 + 12 * Random; Quick := 10 + 20 * Random; end
      else begin Inc(Leans); Until_ := i + Round(RATE * (1.0 + 2.5 * Random)); Quick := 5 + 25 * Random; if Odd(Leans) then Aim := Min(RIGHT, h + 8 + 45 * Random) else if Random < 0.4 then Aim := 0 else Aim := h; end;
    end;
    case Head of
      hDuck: uh := EnsureRange(6 * (Aim - h), -Quick, 0.3 * Quick);
      hLean: uh := EnsureRange(5 * (Aim - h), -Quick, Quick);
      else uh := HEADFAST * Ask(Brother, [Min(g, 20) / 10, Near, h / 20, vh / 20, v / 20, R[i], R[i + 8], Ord(Lap_ > 0)]);
    end;
    for k := HEADLATE downto 1 do HeadOrders[k] := HeadOrders[k - 1]; HeadOrders[0] := uh;
    vh := vh + (HeadOrders[HEADLATE] - vh) * DT / HEADLAG + 0.1 * KICK * R[i] * RandG(0, 1);
    if Lap_ > 0 then begin Dec(Lap_); x := x + 0.3 * (h + START - x); v := 0; u := 0; FillChar(Orders, SizeOf(Orders), 0); end
    else
    begin
      u := ARMFAST * Ask(Sister, [Min(g, 20) / 10, Near, v / 20, vh / 20, Ord(SeesRoad) * R[i], Ord(SeesRoad) * R[i + 5], Ord(SeesRoad) * R[i + 10], Ord(SeesRoad) * R[i + AHEAD]]);
      for k := ARMLATE downto 1 do Orders[k] := Orders[k - 1]; Orders[0] := u;
      v := v + (Orders[ARMLATE] - v) * DT / ARMLAG + 0.41 * (KICK * R[i] + GRAVEL) * RandG(0, 1); x := x + v * DT;
    end;
    h := h + vh * DT; if h < LEFT then vh := vh + 60 * (LEFT - h) * DT; if h > RIGHT then vh := vh - 60 * (h - RIGHT) * DT;      // the door gives way softly
    for k := 5 downto 1 do begin PastV[k] := PastV[k - 1]; PastH[k] := PastH[k - 1]; end; PastV[0] := v; PastH[0] := vh;
    g := x - h;
    if Lap_ = 0 then
    begin
      if g <= 0 then
      begin
        MovedX := 0; MovedH := 0; for k := 0 to 5 do begin MovedX := MovedX - PastV[k]; MovedH := MovedH + PastH[k]; end; Inc(Result.Contact);
        if not Resting then begin Inc(Result.Touches); if MovedH > MovedX then Inc(Result.His); end;               // his doing: he came closer than she did in the last fifth of a second
        if Mum = mNobody then begin x := h; v := Max(v, vh); Resting := true; end
        else begin Lap_ := LAP; Result.Sister := Result.Sister - FINE; if Mum = mBoth then Result.Brother := Result.Brother - HISFINE; end;
        if Show and (Shown < 40) then begin WriteLn(Format('%5.2f s  BOOP. %s', [i * DT, BoolToStr(MovedH > MovedX, 'He came to her.', 'She came to him.')])); Shown := 99; end;
      end
      else if g > 0.5 then Resting := false;
      Near := Exp(-Max(0, g) / FAR_); Result.Sister := Result.Sister + Near * DT; Result.Brother := Result.Brother - Near * DT;
      if i > RATE then begin Result.Gap := Result.Gap + g; Inc(Result.NGap); if (R[i + 1] > 0) and (R[i] = 0) then begin Result.Bump := Result.Bump + g; Inc(Result.NBump); end; end;
    end;
    if Show and (Shown < 40) and (i mod 3 = 0) then begin Inc(Shown); WriteLn(Format('%5.2f s  his head %6.1f cm   gap %5.1f cm', [i * DT, h, g])); end;
    Result.Sister := Result.Sister - 0.00002 * Sqr(u / 10); Result.Brother := Result.Brother - DT * (0.004 * Abs(h) + 0.0002 * Sqr(vh / 10));
  end;
end;

procedure Learn(Net: TNNet; Mum: TMum; Head: THead; Seed, Rounds: integer; Fresh: boolean; SeesRoad: boolean = true);
var W, Try_, M1, M2, Grad: TWeights; Noise: array[0..PAIRS - 1] of TWeights; Cost: array[0..2 * PAIRS - 1] of double; Order: array[0..2 * PAIRS - 1] of integer; r, i, j, k, Start_: integer; s, Far: double; D: TDrive;
begin
  RandSeed := Seed; MoveWeights(Net, W, false); if Fresh then for i := 0 to ALLWEIGHTS - 1 do W[i] := RandG(0, 0.3);
  FillChar(M1, SizeOf(M1), 0); FillChar(M2, SizeOf(M2), 0);
  for r := 1 to Rounds do
  begin
    Far := 0.12 * Power(0.3, r / Rounds); for j := 0 to PAIRS - 1 do for i := 0 to ALLWEIGHTS - 1 do Noise[j][i] := RandG(0, 1); Start_ := Random(1000000000);
    for j := 0 to PAIRS - 1 do for k := 0 to 1 do
    begin
      for i := 0 to ALLWEIGHTS - 1 do Try_[i] := W[i] + (1 - 2 * k) * Far * Noise[j][i]; MoveWeights(Net, Try_, true); s := 0;
      for i := 0 to DRIVES - 1 do begin RandSeed := Start_ + i; D := Drive(Mum, Head, SeesRoad); if Net = Sister then s := s - D.Sister else s := s - D.Brother; end;
      Cost[2 * j + k] := s;
    end;
    RandSeed := Start_ + 77;
    for i := 0 to 2 * PAIRS - 1 do begin j := i; while (j > 0) and (Cost[Order[j - 1]] > Cost[i]) do begin Order[j] := Order[j - 1]; Dec(j); end; Order[j] := i; end;
    FillChar(Grad, SizeOf(Grad), 0);
    for j := 0 to 2 * PAIRS - 1 do begin s := (j / (2 * PAIRS - 1) - 0.5) * (1 - 2 * (Order[j] mod 2)); for i := 0 to ALLWEIGHTS - 1 do Grad[i] := Grad[i] + s * Noise[Order[j] div 2][i]; end;
    for i := 0 to ALLWEIGHTS - 1 do
    begin                                                                          // one step (Adam)
      M1[i] := 0.9 * M1[i] + 0.1 * Grad[i]; M2[i] := 0.99 * M2[i] + 0.01 * Sqr(Grad[i]);
      W[i] := W[i] - 0.05 * Power(0.1, r / Rounds) * (M1[i] / (1 - Power(0.9, r))) / (Sqrt(M2[i] / (1 - Power(0.99, r))) + 1e-8);
    end;
  end;
  MoveWeights(Net, W, true);
end;

function Exam(const Name: string; Mum: TMum; Head: THead; SeesRoad: boolean = true): TDrive;      // 300 new drives: a hundred minutes. Returns the sums
var i: integer; D, S: TDrive;
begin
  RandSeed := 4711; S := Default(TDrive);
  for i := 1 to EXAMDRIVES do begin D := Drive(Mum, Head, SeesRoad); S.Gap := S.Gap + D.Gap; Inc(S.NGap, D.NGap); S.Bump := S.Bump + D.Bump; Inc(S.NBump, D.NBump); Inc(S.Touches, D.Touches); Inc(S.His, D.His); Inc(S.Contact, D.Contact); end;
  WriteLn(Format('%-52s gap %5.2f cm, just before a bump %5.2f cm; touches a minute %5.2f, his doing %5.2f; touching %4.1f %% of the time',
    [Name, S.Gap / Max(1, S.NGap), S.Bump / Max(1, S.NBump), S.Touches / EXAMMINUTES, S.His / EXAMMINUTES, 100 * S.Contact / (EXAMDRIVES * TICKS)])); Flush(Output);
  Result := S;
end;

// The results of an exam for the page: the gap in cm, touches a minute.
function JsonExam(const S: TDrive): string;
begin
  Result := Format('{"gap":%s,"touches":%s,"his":%s}', [JsonNumber(S.Gap / Max(1, S.NGap), 3), JsonNumber(S.Touches / EXAMMINUTES, 3), JsonNumber(S.His / EXAMMINUTES, 3)]);
end;

var Seed, Rounds: integer; S1: TWeights; Data: string;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1); Rounds := StrToIntDef(ParamStr(2), 150); Sister := NewNet(); Brother := NewNet();
  Learn(Sister, mHand, hDuck, Seed, Rounds, true); Data := '"ducking":' + JsonExam(Exam('1. she has learned, he only ducks', mHand, hDuck)); MoveWeights(Sister, S1, false); AddItem(Data, '"sister":' + JsonNet(Sister));
  Learn(Brother, mHand, hNet, Seed + 100, Rounds, true); AddItem(Data, '"trained":' + JsonExam(Exam('2. he has learned against her', mHand, hNet))); AddItem(Data, '"brother":' + JsonNet(Brother));
  WriteLn; RandSeed := 3; Drive(mHand, hNet, true, true); WriteLn;
  Learn(Sister, mHand, hMixed, Seed + 200, Rounds, false); AddItem(Data, '"again":' + JsonExam(Exam('3. she has learned again, he does the same', mHand, hNet))); Exam('   he leans across the whole seat', mHand, hLean);
  if ParamStr(3) = 'twins' then
  begin
    MoveWeights(Sister, S1, true); Learn(Brother, mBoth, hNet, Seed + 100, Rounds, true); Exam('twin of 2: Mum scolds both', mBoth, hNet);
    Learn(Sister, mNobody, hDuck, Seed, Rounds, true); Exam('twin of 1: Mum says nothing', mNobody, hDuck);
    Learn(Sister, mHand, hDuck, Seed, Rounds, true, false); Exam('twin of 1: she does not see the road', mHand, hDuck, false);
  end;
  AddItem(Data, '"minutes":' + JsonNumber(EXAMMINUTES, 0));
  SavePage('NotTouchingYou.html', PageText('I''m not touching you!', 'backseatView', '{' + Data + '}', 'exampleNet'));
  Sister.Free; Brother.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
