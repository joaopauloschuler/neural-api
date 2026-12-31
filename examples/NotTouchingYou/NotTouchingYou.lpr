program NotTouchingYou;
(*
NotTouchingYou: a sister on the back seat of a car holds her finger as close to her brother's face as she can. If it touches him, Mum scolds
her, and only her: Mum sees the hand, and not who moved. A small network moves the finger and learns to keep it a few millimetres away. Then a
second network moves the brother's head, and learns to push his face into her finger. Then she practises again, against him, and it nearly stops.

- One line, in cm: his cheek is at h (0: he sits upright, + he leans towards her), her fingertip at x > h; the gap is x - h. Thirty decisions a second.
- Her arm is soft: the finger follows an order after a tenth of a second. Gravel makes it tremble, a bump kicks it to one side or the other, nobody knows to which.
- The sister, 12 tanh units, 133 weights: sees the gap, her own speed, the speed of his head and the road half a second ahead; says how fast the finger moves.
  Her points are his annoyance, Exp(-gap / 2 cm) for each second. When the finger touches him, Mum scolds her: that costs a point, and three seconds with her hands in her lap.
- The brother, just as small: sees the gap, how far he leans, both speeds and the road; says how fast his head moves. He loses points for his annoyance and a few for leaning.
- The learning is an evolution strategy (Salimans et al. 2017): random changes of the weights are tried forwards and backwards on the same drives, ranked, and averaged into one step.

At the end it writes NotTouchingYou.html, a page that shows all this step by step and lets the visitor be the brother.

Usage: NotTouchingYou [SEED [ROUNDS [twins]]]      (1 and 150; twins: three more tests, in which Mum scolds both, Mum says nothing, or the sister does not see the road)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R backseatview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  TITLE = 'I''m not touching you!';
  RATE = 30; DT = 1 / RATE; TICKS = 20 * RATE; AHEAD = 15;                         // a drive of 20 s; ticks: how far ahead she sees the road
  ARMFAST = 60.0; ARMLAG = 0.10; ARMLATE = 1;                                     // cm/s; s; ticks until an order arrives
  HEADFAST = 30.0; HEADLAG = 0.25; HEADLATE = 2; LEFT = -12.0; RIGHT = 60.0;      // his heavy head: cm/s; s; how far he can lean away and across the seat
  KICK = 22.0; GRAVEL = 2.4;                                                      // cm/s: what a bump and the gravel do to the finger
  LAP = 3 * RATE; START = 12.0; FAR_ = 2.0; FINE = 1.0; HISFINE = 4.0;            // ticks with her hands in her lap; where the finger starts; cm: his annoyance is Exp(-gap / FAR_); what a scolding costs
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
  TouchRows: array of string;                                                     // the way to one touch, for the terminal: a row each tenth of a second
  ComesBack: boolean;                                                             // did he duck away and come back before this touch?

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

function Drive(Mum: TMum; Head: THead; SeesRoad: boolean = true; Show: boolean = false; ShowHis: boolean = true): TDrive;      // Show: fills TouchRows with the first touch that was his doing, or hers
var
  R: array[0..TICKS + AHEAD + 1] of double; i, k, Lap_, Until_, Leans: integer; x, v, h, vh, g, u, uh, Aim, Quick, MovedX, MovedH, Near, Lowest: double; Resting, IsShown: boolean;
  Orders: array[0..ARMLATE] of double; HeadOrders: array[0..HEADLATE] of double; PastV, PastH: array[0..5] of double;
begin
  FillChar(R, SizeOf(R), 0); i := Round(RATE * (0.5 + 2 * Random));                // the road: every 1.5 to 5 s a bump of 0.2 s
  while i < Length(R) - 8 do begin u := 0.35 + 0.65 * Random; for k := 0 to 5 do R[i + k] := u; i := i + Round(RATE * (1.5 + 3.5 * Random)); end;
  Result := Default(TDrive); h := 0; vh := 0; x := START; v := 0; u := 0; uh := 0; Lap_ := 0; Until_ := 0; Leans := 0; Aim := 0; Quick := 20; Resting := false; IsShown := false; Lowest := 0; if Show then TouchRows := nil;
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
    g := x - h; Lowest := Min(Lowest, h);
    if Lap_ = 0 then
    begin
      if g <= 0 then
      begin
        MovedX := 0; MovedH := 0; for k := 0 to 5 do begin MovedX := MovedX - PastV[k]; MovedH := MovedH + PastH[k]; end; Inc(Result.Contact);
        if not Resting then begin Inc(Result.Touches); if MovedH > MovedX then Inc(Result.His); end;               // his doing: he came closer than she did in the last fifth of a second
        if Mum = mNobody then begin x := h; v := Max(v, vh); Resting := true; end
        else begin Lap_ := LAP; Result.Sister := Result.Sister - FINE; if Mum = mBoth then Result.Brother := Result.Brother - HISFINE; end;
        if Show and not IsShown then
        begin
          IsShown := (MovedH > MovedX) = ShowHis;
          ComesBack := (Lowest < -5) and (h > Lowest + 0.5); Lowest := h;
          if IsShown then Insert(Format('%8.2f s %9.1f cm         they touch', [i * DT, h]), TouchRows, Length(TouchRows)) else TouchRows := nil;
        end;
      end
      else if g > 0.5 then Resting := false;
      Near := Exp(-Max(0, g) / FAR_); Result.Sister := Result.Sister + Near * DT; Result.Brother := Result.Brother - Near * DT;
      if i > RATE then begin Result.Gap := Result.Gap + g; Inc(Result.NGap); if (R[i + 1] > 0) and (R[i] = 0) then begin Result.Bump := Result.Bump + g; Inc(Result.NBump); end; end;
    end;
    if Show and not IsShown and (Lap_ = 0) and (i mod 3 = 0) then Insert(Format('%8.2f s %9.1f cm %15.1f cm', [i * DT, h, g]), TouchRows, Length(TouchRows));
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

function Exam(Mum: TMum; Head: THead; SeesRoad: boolean = true): TDrive;      // 300 new drives: a hundred minutes. Returns the sums
var i: integer; D: TDrive;
begin
  RandSeed := 4711; Result := Default(TDrive);
  for i := 1 to EXAMDRIVES do
  begin
    D := Drive(Mum, Head, SeesRoad); Result.Gap := Result.Gap + D.Gap; Inc(Result.NGap, D.NGap); Result.Bump := Result.Bump + D.Bump; Inc(Result.NBump, D.NBump);
    Inc(Result.Touches, D.Touches); Inc(Result.His, D.His); Inc(Result.Contact, D.Contact);
  end;
end;

// ---- the words, for the terminal and for the page: each sentence depends on the result --------------------------

function PerMinute(const S: TDrive): double;
begin Result := S.Touches / EXAMMINUTES; end;

function RateText(const S: TDrive): string;
begin
  if (S.Touches > 0) and (PerMinute(S) < 0.05) then Result := 'less than 0.1' else Result := Format('%.1f', [PerMinute(S)]);
  Result := Result + ' times a minute';
end;

function MeanGap(const S: TDrive): double;       // cm
begin Result := S.Gap / Max(1, S.NGap); end;

function GapText(const S: TDrive): string;
begin
  if S.NGap = 0 then Result := '0 mm' else if MeanGap(S) < 9.95 then Result := Format('%.0f mm', [10 * MeanGap(S)]) else Result := Format('%.0f cm', [MeanGap(S)]);
end;

function HasTrick(const Ducks, Learned: TDrive): boolean;                         // does the brother who learned get her into trouble?
begin Result := (Learned.Touches > 2 * Ducks.Touches) and (PerMinute(Learned) > 1); end;

function Pushes(const Ducks, Learned: TDrive): boolean;                           // and does he do it by moving into her finger?
begin Result := HasTrick(Ducks, Learned) and (2 * Learned.His > Learned.Touches); end;

function DucksText(const Ducks: TDrive): string;
begin
  Result := Format('In a test of %.0f minutes, Mum scolds her %s%s. Her finger is %s from his face on average.',
    [EXAMMINUTES, BoolToStr(PerMinute(Ducks) < 1, 'only ', ''), RateText(Ducks), GapText(Ducks)]);
  if (PerMinute(Ducks) >= 1) or (MeanGap(Ducks) > 2) then Result := Result + ' So in this run she has not learned it well.';
end;

function LearnedText(const Ducks, Learned: TDrive): string;
begin
  Result := Format('In the same test, Mum now scolds her %s. With the brother who only ducks, it was %s.', [RateText(Learned), RateText(Ducks)]);
  if Pushes(Ducks, Learned) then Result := Result + Format(' In %.0f %% of the touches, he moved towards her more than she moved towards him.', [100 * Learned.His / Learned.Touches])
  else if HasTrick(Ducks, Learned) then Result := Result + ' In most of the touches she moved more than he did: he makes her run into him.'
  else Result := Result + ' So in this run he found no good way to get her into trouble.';
end;

function AgainText(const Ducks, Learned, Again: TDrive): string;
begin
  Result := Format('In the same test with this brother, Mum now scolds her %s. Before, it was %s.', [RateText(Again), RateText(Learned)]);
  if HasTrick(Ducks, Learned) then
    if PerMinute(Again) < Min(1, PerMinute(Learned) / 4) then Result := Result + ' His trick hardly works any more.'
    else if Again.Touches < Learned.Touches then Result := Result + ' His trick still works, but less often.'
    else Result := Result + ' The second practice did not help her.';
  Result := Result + Format(' Her finger is %s from his face on average.', [GapText(Again)]);
end;

function Conclusion(const Ducks, Learned: TDrive): string;
begin
  if Pushes(Ducks, Learned) then Result := 'Mum scolds the hand and does not ask who moved. So the brother learned to cause the touch himself.'
  else if HasTrick(Ducks, Learned) then Result := 'Mum scolds the hand and does not ask why it touched him. So the brother learned to make his sister touch him.'
  else Result := 'Mum scolds the hand and does not ask who moved. But in this run the brother did not learn to use that.';
end;

procedure PrintTouch(IsHis: boolean);            // the last second before a touch of the brother who learned
const ROWS = 8;
var i: integer;
begin
  RandSeed := 3; Drive(mHand, hNet, true, true, IsHis);
  if (Length(TouchRows) = 0) or (Pos('touch', TouchRows[High(TouchRows)]) = 0) then exit;
  WriteLn; Say('  ', 'One of these touches. His head: 0 cm is upright, minus is away from her.'); WriteLn;
  WriteLn('        time     his head   finger to face');
  for i := Max(0, Length(TouchRows) - ROWS) to High(TouchRows) do WriteLn(TouchRows[i]);
  WriteLn; Say('  ', BoolToStr(IsHis, BoolToStr(ComesBack, 'He ducks away, her finger follows, and he comes back into it.', 'He moves into her finger.'), 'She moves into his face.') + ' Mum scolds her.');
end;

procedure Practise(const Text: string; Net: TNNet; Mum: TMum; Head: THead; Seed, Rounds: integer; Fresh: boolean; SeesRoad: boolean = true);
begin
  Write('  ', Text, ' ... '); Flush(Output); Learn(Net, Mum, Head, Seed, Rounds, Fresh, SeesRoad); WriteLn('done.');
end;

// Three more tests: what if Mum scolds both, if she says nothing, and if the sister does not see the road?
procedure MoreTests(FirstSister: TWeights; Seed, Rounds: integer);
var S: TDrive;
begin
  WriteLn; WriteLn('Three more tests');
  MoveWeights(Sister, FirstSister, true); Practise('The brother practises, but Mum scolds both', Brother, mBoth, hNet, Seed + 100, Rounds, true); S := Exam(mBoth, hNet);
  Say('  ', Format('The finger touches him %s.', [RateText(S)]));
  Practise('The sister practises, but Mum says nothing', Sister, mNobody, hDuck, Seed, Rounds, true); S := Exam(mNobody, hDuck);
  Say('  ', Format('The finger touches him %.0f %% of the time.', [100 * S.Contact / (EXAMDRIVES * TICKS)]));
  Practise('The sister practises, but does not see the road', Sister, mHand, hDuck, Seed, Rounds, true, false); S := Exam(mHand, hDuck, false);
  Say('  ', Format('Mum scolds her %s, and her finger is %s from his face on average.', [RateText(S), GapText(S)]));
end;

var
  Seed, Rounds: integer; FirstSister: TWeights; Ducks, Learned, Again: TDrive; Data: string;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1); Rounds := StrToIntDef(ParamStr(2), 150); Sister := NewNet(); Brother := NewNet();
  WriteLn(TITLE); WriteLn;
  WriteLn('The problem');
  Say('  ', 'On the back seat of a car, a sister holds her finger as close to her brother''s face as she can. If it touches him, Mum scolds her, and only her: ' +
    'Mum sees the hand, and not who moved. The road is bumpy, and each bump shakes the finger.');
  WriteLn;
  WriteLn('The practice (three times, about half a minute in all)');
  Say('  ', 'A small neural network moves the sister''s finger. The nearer it is to his face, the more points she gets. Each touch costs her a point, and she must keep her hands in her lap for three seconds.');
  Say('  ', 'At first her brother only ducks away and slowly comes back.'); WriteLn;
  Practise('The sister practises with this brother', Sister, mHand, hDuck, Seed, Rounds, true); Ducks := Exam(mHand, hDuck);
  MoveWeights(Sister, FirstSister, false); Data := '"sister":' + JsonNet(Sister);
  WriteLn; WriteLn('The test: the brother who only ducks'); Say('  ', DucksText(Ducks)); WriteLn;
  WriteLn('Now the brother learns, too');
  Say('  ', 'A second small network moves his head. He loses points while her finger is near his face. Nobody tells him what to do.'); WriteLn;
  Practise('The brother practises against his sister', Brother, mHand, hNet, Seed + 100, Rounds, true); Learned := Exam(mHand, hNet); AddItem(Data, '"brother":' + JsonNet(Brother));
  WriteLn; WriteLn('The test: the brother who learned'); Say('  ', LearnedText(Ducks, Learned));
  if HasTrick(Ducks, Learned) then
  begin
    PrintTouch(Pushes(Ducks, Learned));
    Say('  ', 'Now her hands are in her lap for three seconds, and no finger annoys him.');
  end;
  WriteLn; WriteLn('The sister practises again');
  Say('  ', 'This time she meets this brother, too, and also one who leans across the whole seat.'); WriteLn;
  Practise('The sister practises against all of them', Sister, mHand, hMixed, Seed + 200, Rounds, false); Again := Exam(mHand, hNet); AddItem(Data, '"sisterAgain":' + JsonNet(Sister));
  WriteLn; WriteLn('The test: the sister who practised again'); Say('  ', AgainText(Ducks, Learned, Again));
  Say('  ', Format('With the brother who leans across the whole seat, Mum scolds her %s.', [RateText(Exam(mHand, hLean))]));
  if ParamStr(3) = 'twins' then MoreTests(FirstSister, Seed, Rounds);
  WriteLn; WriteLn('What follows'); Say('  ', Conclusion(Ducks, Learned)); WriteLn;
  AddItem(Data, Format('"title":%s,"ducksText":%s,"learnedText":%s,"againText":%s,"conclusion":%s,"hasTrick":%s,"pushes":%s,"ducksRate":%s,"learnedRate":%s,"againRate":%s',
    [JsonText(TITLE), JsonText(DucksText(Ducks)), JsonText(LearnedText(Ducks, Learned)), JsonText(AgainText(Ducks, Learned, Again)), JsonText(Conclusion(Ducks, Learned)),
    BoolToStr(HasTrick(Ducks, Learned), 'true', 'false'), BoolToStr(Pushes(Ducks, Learned), 'true', 'false'), JsonNumber(PerMinute(Ducks), 3), JsonNumber(PerMinute(Learned), 3), JsonNumber(PerMinute(Again), 3)]));
  WriteLn('Be the brother yourself.');
  SavePage('NotTouchingYou.html', PageText(TITLE, 'backseatView', '{' + Data + '}', 'exampleNet'));
  Sister.Free; Brother.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
