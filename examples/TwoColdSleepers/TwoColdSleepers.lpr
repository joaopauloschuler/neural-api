program TwoColdSleepers;
(*
A flamingo with ice-cold feet shares a bed with a bear, in a cold room, and warms her feet on his back. If he lets her, his back gets cold. If he backs away,
she follows until he hangs over the edge of the bed, where it is colder still.

Each of the two is a small neural network that feels the warmth of its own skin and where it lies, and nothing else: neither knows that there is somebody else.
Each practises only to keep itself warm. Every three minutes of the night both may move a little. In this source "she" is the flamingo and "he" is the bear.

At first she practises alone; he has only his fixed rule: when his back gets cold, he backs away. Then he practises, too. Both learn by evolution: in a pair
of nights both try small random changes of their weights and then the opposite changes, and each keeps what made itself more comfortable.

The test compares two bears beside the flamingo at the end of her practice: the bear in the blue cap has only the fixed rule, the bear in the orange cap has
practised. Then the program writes TwoColdSleepers.html: there both nights can be seen in the browser, and the visitor can be the bear.

The bed is two rows of 30 pieces, 4 cm each: in the upper row lie his trunk and hers, in the lower row his lower back and her feet.

  TwoColdSleepers [seed]                         ten seconds on one core

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R sleepersview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  N = 30; ROOM = 17.0; SUMMER = 33.0;            // pieces of the bed in a row; degrees in the room
  STEPS = 160; TICKS = 10; DT = 18.0;            // eight hours: 160 decisions, one every three minutes; seconds in a tick
  BED_C = 3000; BED_LOSS = 5.0; SIDEWAYS = 31.0; // the sheet: how much warmth a degree is; what it gives to the room, and to the next piece
  SKIN_C = 35000; FOOT_C = 12000;                // skin, and a thin foot
  TO_BED = 12.0; TO_AIR = 3.0; FLANK = 9.0;      // skin gives warmth to the sheet, to the air above, and to the air at the side of the body
  TOUCH = 100.0;                                 // skin to skin
  HIS = 9; HERS = 5; FOOT = 3;                   // how wide they are, in pieces
  SEEN = 7; UNITS = 12;
  ROUNDS = 50; LATER = 15; PAIRS = 24;   // rounds of learning; from which one on he learns, too; pairs of nights in a round
  TESTED = 40;                                   // nights of a test
  TITLE = 'Ice-cold feet on your back: stay or back away?';
  PROBLEM = 'A flamingo with ice-cold feet shares a bed with a bear, and warms her feet on his back. If he lets her, his back gets cold. If he backs away, she follows until he hangs over the edge of the bed, where it is colder still.';

type
  TWho = (wHe, wDoll, wSummer);
  TGenes = array of single;

  TNight = record PayShe, PayHe, Touch, Edge, Gap, Feet, Coldest: double; end;   // Coldest: the coldest of his back and his belly, in degrees

  { A network whose numbers evolution can shift }
  TSleeper = class
    Net: TNNet; Outs: integer; G, Try_, M, V: TGenes; Shift: array[0..PAIRS - 1] of TGenes; Pay: array[0..2 * PAIRS - 1] of double; Age: integer;
    constructor Create(AOuts: integer);
    destructor Destroy(); override;
    procedure Wear(const A: TGenes);
    procedure Vary(k: integer; Wide: double);
    procedure Learn(Wide, Pace: double);
    procedure Decide(const Felt: array of single; out A, B: double);
  end;

constructor TSleeper.Create(AOuts: integer);
var k, L, i, j: integer;
begin
  Outs := AOuts; Net := TNNet.Create(); Net.AddLayer([TNNetInput.Create(1, 1, SEEN), TNNetFullConnect.Create(UNITS), TNNetFullConnect.Create(Outs)]);            // TNNetFullConnect: tanh
  SetLength(G, (SEEN + 1) * UNITS + (UNITS + 1) * Outs); k := 0;
  for L := 1 to 2 do for i := 0 to Net.Layers[L].Neurons.Count - 1 do with Net.Layers[L].Neurons[i] do
  begin for j := 0 to Weights.Size - 1 do begin G[k] := Weights.FData[j] * Ord(L = 1); Inc(k); end; G[k] := 0; Inc(k); end;                                  // the last layer begins with zeros: the newborn does nothing
  Try_ := Copy(G); SetLength(M, Length(G)); SetLength(V, Length(G)); for k := 0 to PAIRS - 1 do SetLength(Shift[k], Length(G));
end;

destructor TSleeper.Destroy(); begin Net.Free; inherited Destroy(); end;

procedure TSleeper.Wear(const A: TGenes);
var k, L, i: integer;
begin
  k := 0;
  for L := 1 to 2 do
  begin
    for i := 0 to Net.Layers[L].Neurons.Count - 1 do with Net.Layers[L].Neurons[i] do begin Move(A[k], Weights.FData[0], Weights.Size * 4); k := k + Weights.Size; BiasWeight := A[k]; Inc(k); end;
    Net.Layers[L].FlushWeightCache();
  end;
end;

// k: which of the nights of a round. The odd ones try the opposite of the even ones before them
procedure TSleeper.Vary(k: integer; Wide: double);
var i: integer;
begin
  if not Odd(k) then for i := 0 to High(G) do Shift[k div 2][i] := RandG(0, 1);
  for i := 0 to High(G) do Try_[i] := G[i] + Wide * (1 - 2 * (k mod 2)) * Shift[k div 2][i];
  Wear(Try_);
end;

// Every change counts by how much better the night was with it than against it (in ranks, so that one strange night does not decide everything); then a step like Adam's
procedure TSleeper.Learn(Wide, Pace: double);
var i, k, a: integer; Rank: array[0..2 * PAIRS - 1] of double; S: double;
begin
  Inc(Age); for k := 0 to High(Pay) do begin Rank[k] := 0; for a := 0 to High(Pay) do if Pay[a] < Pay[k] then Rank[k] := Rank[k] + 1 / Length(Pay); end;
  for i := 0 to High(G) do
  begin
    S := 0; for k := 0 to PAIRS - 1 do S := S + (Rank[2 * k] - Rank[2 * k + 1]) * Shift[k][i] / (2 * PAIRS * Wide);
    M[i] := 0.9 * M[i] + 0.1 * S; V[i] := 0.98 * V[i] + 0.02 * S * S;
    G[i] := G[i] + Pace * (M[i] / (1 - Power(0.9, Age))) / (Sqrt(V[i] / (1 - Power(0.98, Age))) + 1e-6);
  end;
end;

procedure TSleeper.Decide(const Felt: array of single; out A, B: double);
begin
  Move(Felt[0], Net.Layers[0].Output.FData[0], SEEN * 4); TNNetFullConnect(Net.Layers[1]).ComputeCPU(); TNNetFullConnect(Net.Layers[2]).ComputeCPU();
  A := Net.Layers[2].Output.FData[0]; B := 0; if Outs > 1 then B := Net.Layers[2].Output.FData[1];
end;

// One night. Places are in pieces of the bed: he is his left edge (his back), she her left edge, feet the left edge of her feet
function Night(She, He: TSleeper; Who: TWho): TNight;
var
  Bed, Next: array[0..1, 0..N + 3] of double; Skin: array[0..1, 0..HIS - 1] of double; Body: array[0..HERS - 1] of double; Foot_, FootWas, BackWas, Warm, Core, Blood: double;
  hx, sx, fx, a, b, p, q, Gap: double; t, k, i, r, c, From: integer; Felt: array[0..SEEN - 1] of single;

  function At(x: double): integer; begin Result := EnsureRange(Round(x), 0, N + 3); end;

  procedure Lie(var T: double; r, c: integer; Blood_, Core_, Capacity, Air: double);      // a piece of skin: from the blood, to the sheet, to the air
  begin
    q := 0; if c < N then begin q := TO_BED * (T - Bed[r, c]); Bed[r, c] := Bed[r, c] + DT * q / BED_C; end else Air := 4 * Air;                              // beside the mattress there is air below, too
    T := T + DT / Capacity * (Blood_ * (Core_ - T) - q - Air * (T - Warm));
  end;

  function Pain(T, Good: double): double; begin Result := Sqr((T - Good) / 8); end;
  function Back(r: integer): double; begin Result := (Skin[r, 0] + Skin[r, 1]) / 2; end;

begin
  FillChar(Result, SizeOf(Result), 0); Warm := ROOM; if Who = wSummer then Warm := SUMMER; Core := 37.5; Blood := 20; if Who = wDoll then begin Core := ROOM; Blood := 0; end;
  hx := 14 + 3 * Random; sx := 3 + 2 * Random; fx := sx + HERS / 2 + 2 * Random;
  for r := 0 to 1 do for c := 0 to N + 3 do Bed[r, c] := Warm; for r := 0 to 1 do for i := 0 to HIS - 1 do Skin[r, i] := IfThen(Who = wDoll, ROOM, 32); for i := 0 to HERS - 1 do Body[i] := 32;
  Foot_ := 9; if Who = wSummer then Foot_ := 24;
  From := -20;                                   // he has been in bed for an hour
  FootWas := Foot_; BackWas := 30;
  for t := From to STEPS - 1 do
  begin
    if t = 0 then BackWas := Min(Back(0), Back(1));
    if t >= 0 then
    begin
      Felt[0] := (Foot_ - 25) / 8; Felt[1] := Foot_ - FootWas; Felt[2] := (Body[0] - 30) / 4; Felt[3] := (Body[HERS - 1] - 30) / 4; Felt[4] := (sx - 8) / 8; Felt[5] := (fx - sx - 4) / 4; Felt[6] := 1;
      She.Decide(Felt, a, b); FootWas := Foot_;
      sx := EnsureRange(sx + 1.5 * a, 0, N - HERS); fx := EnsureRange(fx + 3 * b, Max(0, sx - 3), Min(sx + 18, N - FOOT));
      Felt[0] := (Back(0) - 30) / 4; Felt[1] := (Back(1) - 30) / 4; Felt[2] := Min(Back(0), Back(1)) - BackWas; Felt[3] := (Skin[0, HIS - 1] - 30) / 4; Felt[4] := (Skin[1, HIS - 1] - 30) / 4; Felt[5] := (hx - 15) / 8; Felt[6] := 1;
      p := 0; q := 0; if Who <> wDoll then He.Decide(Felt, p, q); BackWas := Min(Back(0), Back(1));
      if Who <> wDoll then p := EnsureRange(2 * p + EnsureRange((28.4 - BackWas) / 1.5, 0, 1), -1, 1);                         // the fixed rule, and what he has learned
      hx := EnsureRange(hx + 1.5 * p, 0, N - HIS / 2);
      sx := Min(sx, hx - HERS); if sx < 0 then begin sx := 0; hx := Max(hx, HERS); end; fx := Min(fx, hx - FOOT);                 // nobody lies in anybody
    end;
    Gap := hx - sx - HERS; if t < 0 then Gap := 9;
    for k := 1 to TICKS do
    begin
      for i := 0 to HIS - 1 do for r := 0 to 1 do
      begin
        a := TO_AIR; if (i = HIS - 1) or ((i = 0) and (r = 1)) then a := a + FLANK; if (i = 0) and (r = 0) then a := a + FLANK * EnsureRange(Gap / 2, 0, 1);        // who lies close keeps the cold air away
        Lie(Skin[r, i], r, At(hx + i), Blood, Core, SKIN_C, a);
      end;
      if t >= 0 then
      begin
        for i := 0 to HERS - 1 do begin a := TO_AIR; if i = 0 then a := a + FLANK; if i = HERS - 1 then a := a + FLANK * EnsureRange(Gap / 2, 0, 1); Lie(Body[i], 0, At(sx + i), 12, 40, SKIN_C, a); end;
        if fx > hx - FOOT - 0.6 then begin q := DT * TOUCH * (Back(1) - Foot_) / 2; Foot_ := Foot_ + q / FOOT_C; for i := 0 to 1 do Skin[1, i] := Skin[1, i] - q / SKIN_C; Lie(Foot_, 1, At(fx + 1), 0.5, 40, FOOT_C, 1.5); end
        else Lie(Foot_, 1, At(fx + 1), 0.5, 40, FOOT_C, 6);
        if Gap < 0.6 then begin q := DT * TOUCH * (Skin[0, 0] - Body[HERS - 1]) / 3; Skin[0, 0] := Skin[0, 0] - q / SKIN_C; Body[HERS - 1] := Body[HERS - 1] + q / SKIN_C; end;
      end;
      for r := 0 to 1 do for c := 0 to N + 3 do
        if c >= N then Next[r, c] := Warm else Next[r, c] := Bed[r, c] + DT / BED_C * (SIDEWAYS * (Bed[r, Max(0, c - 1)] + Bed[r, c + 1] + Bed[1 - r, c] - 3 * Bed[r, c]) - BED_LOSS * (Bed[r, c] - Warm));
      Bed := Next;
    end;
    if t < 0 then continue;
    p := (Pain(Foot_, 29) * 3 + Pain(Body[0], 32) + Pain(Body[HERS - 1], 32)) / 5; Result.PayShe := Result.PayShe - p / STEPS;
    p := (Pain(Back(0), 33) + Pain(Back(1), 33) + Pain(Skin[0, HIS - 1], 33) + Pain(Skin[1, HIS - 1], 33)) / 4; p := 0.75 * p + 0.25 * Max(Pain(Back(1), 33), Pain(Skin[0, HIS - 1], 33)); Result.PayHe := Result.PayHe - p / STEPS;
    if fx > hx - FOOT - 0.6 then Result.Touch := Result.Touch + 1 / STEPS; if hx + HIS > N + 1 then Result.Edge := Result.Edge + 1 / STEPS; Result.Gap := Result.Gap + 4 * Gap / STEPS; Result.Feet := Result.Feet + Foot_ / STEPS;
    Result.Coldest := Result.Coldest + Min(Min(Back(0), Back(1)), Min(Skin[0, HIS - 1], Skin[1, HIS - 1])) / STEPS;
  end;
end;

// The average of the same 40 nights for everybody
function Average(She, He: TSleeper; Who: TWho): TNight;
var i: integer; Q: TNight;
begin
  She.Wear(She.G); He.Wear(He.G); FillChar(Result, SizeOf(Result), 0); RandSeed := 77;
  for i := 1 to TESTED do
  begin
    Q := Night(She, He, Who); Result.PayShe := Result.PayShe + Q.PayShe / TESTED; Result.PayHe := Result.PayHe + Q.PayHe / TESTED; Result.Touch := Result.Touch + Q.Touch / TESTED;
    Result.Edge := Result.Edge + Q.Edge / TESTED; Result.Gap := Result.Gap + Q.Gap / TESTED; Result.Feet := Result.Feet + Q.Feet / TESTED; Result.Coldest := Result.Coldest + Q.Coldest / TESTED;
  end;
end;

procedure TellProblem();
begin
  WriteLn(TITLE);
  WriteLn(LineEnding, 'The problem');
  Say('  ', PROBLEM);
  WriteLn(LineEnding, 'The practice (some seconds)');
  Say('  ', Format('The room has %.0f degrees, her feet have 9. One small neural network moves the flamingo, another one moves the bear: a few centimetres every 3 minutes of the night.', [ROOM]));
  Say('  ', 'Each network feels only its own skin and where it lies. It does not know that there is somebody else, and practises only to keep itself warm.');
  Say('  ', 'The bear also has a fixed rule: when his back gets cold, he backs away.');
end;

// A flamingo and a bear, a doll or a bear in a warm room (Who) after all their nights of practice
procedure Practise(Seed: integer; Who: TWho; out She, He: TSleeper);
const WIDTH = 0.1; PACE = 0.05;
var g, k: integer; Q: TNight;
begin
  RandSeed := Seed; She := TSleeper.Create(2); He := TSleeper.Create(1);
  RandSeed := Seed;
  if Who = wHe then WriteLn(Format('  First only the flamingo practises, for %d nights ...', [LATER * 2 * PAIRS]));
  for g := 0 to ROUNDS - 1 do
  begin
    if (g = LATER) and (Who = wHe) then begin WriteLn(Format('  Now the bear practises, too, for %d nights ...', [(ROUNDS - LATER) * 2 * PAIRS])); RandSeed := Seed + 1000; end;
    for k := 0 to 2 * PAIRS - 1 do
    begin
      She.Vary(k, WIDTH); He.Vary(k, WIDTH * Ord(g >= LATER)); Q := Night(She, He, Who); She.Pay[k] := Q.PayShe; He.Pay[k] := Q.PayHe;
    end;
    She.Learn(WIDTH, PACE); if (g >= LATER) and (Who <> wDoll) then He.Learn(WIDTH, PACE);
  end;
end;

procedure ShowRow(const Name: string; const S: TNight);
begin
  WriteLn(Format('    %-26s%7.1f C%11.0f %%%14.0f %%%13.1f C', [Name, S.Feet, 100 * S.Touch, 100 * S.Edge, S.Coldest]));
end;

function IsWarmer(const One, Other: TNight): boolean; begin Result := One.Coldest > Other.Coldest + 0.15; end;

// What the test says about the two bears
function LessonText(const Blue, Orange: TNight): string;
begin
  if not IsWarmer(Orange, Blue) then exit('In this run the bear in the orange cap did not learn to lie warmer than the bear in the blue cap.');
  if Blue.Edge > 0.5 then Result := Format('The bear in the blue cap backed away until his belly hung over the edge, for %.0f %% of the night.', [100 * Blue.Edge])
  else Result := 'The bear in the blue cap, who only backs away, was colder.';
  Result := Result + ' The bear in the orange cap ';
  if Orange.Edge < 0.05 then Result := Result + 'stayed on the mattress';
  if (Orange.Edge < 0.05) and (Orange.Touch > 0.5) then Result := Result + ', ';
  if Orange.Touch > 0.5 then Result := Result + 'let her feet warm up on his back';
  if (Orange.Edge < 0.05) or (Orange.Touch > 0.5) then Result := Result + ', and ';
  Result := Result + Format('was %.1f degrees warmer.', [Orange.Coldest - Blue.Coldest]);
end;

// What the practice brought, compared with the nights before it
function GainText(const Before, Blue, Orange: TNight): string;
begin
  Result := Format('The last row: when nobody has practised, her feet do not reach his back and stay at %.1f degrees. ', [Before.Feet]);
  if IsWarmer(Orange, Blue) and not IsWarmer(Orange, Before) and not IsWarmer(Before, Orange) and (Orange.Feet > Before.Feet + 1) then
    Result := Result + Format('The bear is as warm there as the bear in the orange cap: his practice only gives him back what her cold feet would take. ' +
      'The one who gains is the flamingo, whose feet are %.1f degrees warmer.', [Orange.Feet - Before.Feet])
  else Result := Result + Format('The colder side of the bear is at %.1f degrees there.', [Before.Coldest]);
end;

function FollowsText(const Before, Blue, Orange: TNight): string;
begin
  Result := 'Nobody does it for the other: each feels only its own skin and does not know of the other. ';
  if (Orange.Touch <= 0.5) or (Orange.Feet <= Before.Feet + 1) then exit(Result + 'In this run they did not end up close together with her feet warm.');
  Result := Result + 'Still they end up close together, her feet get warm, ';
  if IsWarmer(Orange, Blue) then Result := Result + 'and he is better off than if he backs away.' else Result := Result + 'but his practice made him no warmer.';
end;

// Two other flamingos practise beside a bear in a warm room, and beside a cold doll: do they touch, too?
procedure TestWithoutWarmth(Seed: integer);
var She, He: TSleeper; Touch: array[wDoll..wSummer] of double; Who: TWho; Text: string;
begin
  for Who := wDoll to wSummer do begin Practise(Seed, Who, She, He); Touch[Who] := Average(She, He, Who).Touch; She.Free; He.Free; end;
  Text := Format('The first one sleeps beside a bear in a room of %.0f degrees, where it is warm without him: her feet touched him for %.0f %% of the night. ' +
    'The second one sleeps in the cold room, beside a doll as cold as the room: her feet touched the doll for %.0f %% of the night. ', [SUMMER, 100 * Touch[wSummer], 100 * Touch[wDoll]]);
  if Max(Touch[wDoll], Touch[wSummer]) < 0.05 then Text := Text + 'Where a touch brought no warmth that they needed, both kept their feet to themselves.'
  else Text := Text + 'So in this run feet also touched where that brought no warmth that was needed.';
  Say('  ', Text);
end;

function JsonAverage(const S: TNight): string;
begin
  Result := Format('{"coldest":%s,"touch":%s,"edge":%s}', [JsonNumber(S.Coldest, 3), JsonNumber(S.Touch, 3), JsonNumber(S.Edge, 3)]);
end;

var She, He, NewShe, NewHe: TSleeper; Before, Blue, Orange: TNight; Lesson, Follows, PageData: string; Seed: integer;
begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  DefaultFormatSettings.DecimalSeparator := '.';
  Seed := StrToIntDef(ParamStr(1), 1);
  TellProblem();
  Practise(Seed, wHe, She, He);
  NewShe := TSleeper.Create(2); NewHe := TSleeper.Create(1);            // a network that has not practised never moves: he has only the fixed rule
  Before := Average(NewShe, NewHe, wHe); Blue := Average(She, NewHe, wHe); Orange := Average(She, He, wHe);
  Lesson := LessonText(Blue, Orange); Follows := FollowsText(Before, Blue, Orange);

  WriteLn(LineEnding, 'The test: two bears beside the same flamingo');
  Say('  ', Format('The bear in the blue cap has only the fixed rule. The bear in the orange cap has practised. Each sleeps %d nights beside her; the table shows the averages.', [TESTED]));
  Say('  ', 'The last column says how well the bear sleeps: how warm his colder side is, back or belly. Higher is better.');
  WriteLn;
  WriteLn('                              her feet    her feet     his belly is    his colder');
  WriteLn('                              are at      touch him    over the edge   side is at');
  ShowRow('blue cap', Blue);
  ShowRow('orange cap', Orange);
  ShowRow('nobody has practised', Before);
  WriteLn;
  Say('  ', Lesson);
  WriteLn;
  Say('  ', GainText(Before, Blue, Orange));

  WriteLn(LineEnding, 'Do flamingos touch for warmth, or for company?');
  Say('  ', 'Two other flamingos practise from the start, each in another bed (some seconds).');
  TestWithoutWarmth(Seed);

  WriteLn(LineEnding, 'What follows');
  Say('  ', Follows);
  WriteLn(LineEnding, 'On the page you see both nights, and then you are the bear.');
  PageData := Format('{"title":%s,"problem":%s,"lesson":%s,"follows":%s,"flamingoNights":%d,"practised":%d,"tested":%d,"orange":%s,"blue":%s,"her":%s,"him":%s}',
    [JsonText(TITLE), JsonText(PROBLEM), JsonText(Lesson), JsonText(Follows), ROUNDS * 2 * PAIRS, (ROUNDS - LATER) * 2 * PAIRS, TESTED,
    JsonAverage(Orange), JsonAverage(Blue), JsonNet(She.Net), JsonNet(He.Net)]);
  SavePage('TwoColdSleepers.html', PageText(TITLE, 'sleepersView', PageData, 'exampleNet'));
  She.Free; He.Free; NewShe.Free; NewHe.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
