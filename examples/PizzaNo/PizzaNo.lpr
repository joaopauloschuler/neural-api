program PizzaNo;
(*
"I don't care where we eat." "Pizza?" "No."

Two small networks in a car. There are eight places to eat, and she offers one after the other.

He hears an offer and says yes or no. A no is final. He knows only the number of the offer and its rank among those he has heard so far, not what is still to come.
The best place of the evening pays him 1, the second best a half, no dinner nothing, and any other place costs him 0.1: then he would rather have toast at home. With
evenings in random order he finds out by himself when to begin saying yes.

She chooses what to offer next. She is paid 1 when he takes the pizza, and every offer costs her a little, because she is hungry. She plays against him when he is
grown up. How much he likes each place is chosen by hand, and it changes a little from evening to evening, so the pizza is not always the best.

  PizzaNo [seed]                                  one minute on one core

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, StrUtils, Classes, Math, neuralnetwork, neuralvolume;

const
  N = 8; UNITS = 24; PIZZA = 0;
  PLACES: array[0..N - 1] of string = ('pizza', 'burgers', 'noodles', 'tacos', 'salad', 'Tuesday''s fish', 'hospital canteen', 'gas station');
  LIKES: array[0..N - 1] of double = (9, 7.5, 7, 7, 5, 3, 2.5, 2);           // how much he likes them, from 0 to 10

type
  TOdds = array[0..N - 1] of double;
  TMoment = record Eyes: array[0..2 * N - 1] of single; Open: array[0..N - 1] of boolean; Did: integer; Odds, Pay, Praise, Hope: double; Last: boolean; end;

  { A small network that chooses one of several deeds, a second one that learns how much pay is still to come, and a diary to learn from }
  TPlayer = class
    Net, HopeNet: TNNet; Seen: TNNetVolume; Now_: TMoment; Diary: array of TMoment; Count, Deeds: integer;
    constructor Create(Inputs, Outputs: integer);
    destructor Destroy(); override;
    procedure Look(const M: TMoment; out P: TOdds);
    function Choose(Learns: boolean): integer;
    procedure Paid(Pay: double; Last: boolean);
    procedure Learn(Pace, Free_: double);
  end;
  TYes = array[1..N, 1..N] of boolean;           // does he say yes to offer k with rank r?
  TPay = array[0..N] of double;                  // pay for no dinner, for the best place, for the second best ...
  TOrder = array[1..N] of integer;
  TResult = record Pizza, Best, Second, Hungry, Offers: double; end;

var Pay: TPay; Mood: double = 1.5; Hunger: double = 0.05;

constructor TPlayer.Create(Inputs, Outputs: integer);
var i: integer;
begin
  Deeds := Outputs; Seen := TNNetVolume.Create(1, 1, Inputs);
  Net := TNNet.Create(); Net.AddLayer([TNNetInput.Create(1, 1, Inputs), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(Outputs)]);       // TNNetFullConnect: tanh
  HopeNet := TNNet.Create(); HopeNet.AddLayer([TNNetInput.Create(1, 1, Inputs), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(1)]);
  Net.Layers[2].MulWeights(0.1); Net.Layers[2].FlushWeightCache(); Net.SetBatchUpdate(true); HopeNet.SetBatchUpdate(true);                               // a newborn has no opinion
  for i := 1 to 2 do begin Net.Layers[i].InitAdam(0.9, 0.999, 1e-6); HopeNet.Layers[i].InitAdam(0.9, 0.999, 1e-6); end;
end;

destructor TPlayer.Destroy(); begin Net.Free; HopeNet.Free; Seen.Free; inherited Destroy(); end;

procedure Run(Net: TNNet; V: TNNetVolume);
begin
  Net.Layers[0].Output.Copy(V); TNNetFullConnect(Net.Layers[1]).ComputeCPU(); TNNetFullConnect(Net.Layers[2]).ComputeCPU();
end;

procedure TPlayer.Look(const M: TMoment; out P: TOdds);     // the chance of each deed; what is not open any more has none
var i: integer; Sum, Top: double;
begin
  for i := 0 to Seen.Size - 1 do Seen.FData[i] := M.Eyes[i];
  Run(Net, Seen); Top := -1e9; Sum := 0; for i := 0 to Deeds - 1 do if M.Open[i] then Top := Max(Top, Net.Layers[2].Output.FData[i]);
  for i := 0 to N - 1 do begin P[i] := 0; if (i < Deeds) and M.Open[i] then P[i] := Exp(EnsureRange(Net.Layers[2].Output.FData[i] - Top, -30, 0)); Sum := Sum + P[i]; end;
  for i := 0 to N - 1 do P[i] := P[i] / Sum;
end;

function TPlayer.Choose(Learns: boolean): integer;          // while learning by chance, grown up the likeliest
var P: TOdds; i: integer; r: double;
begin
  Look(Now_, P); Result := 0;
  if Learns then begin r := Random; while (Result < Deeds - 1) and ((r >= P[Result]) or not Now_.Open[Result]) do begin r := r - P[Result]; Inc(Result); end; end
  else for i := 1 to Deeds - 1 do if P[i] > P[Result] then Result := i;
  Now_.Did := Result; Now_.Odds := Ln(Max(1e-12, P[Result]));
end;

procedure TPlayer.Paid(Pay: double; Last: boolean);
begin
  if Count > High(Diary) then SetLength(Diary, Max(16384, 2 * Count)); Now_.Pay := Pay; Now_.Last := Last; Diary[Count] := Now_; Inc(Count);
end;

procedure Step(Net: TNNet); begin Net.CalcAdamDelta(); Net.UpdateWeightsAdam(); Net.ClearDeltas(); end;

// A clipped policy gradient (PPO): what brought more than hoped is done more often from now on. Free_: how much it is paid for staying undecided
procedure TPlayer.Learn(Pace, Free_: double);
const BACK = 0.95; PIECE = 256;
var i, j, k, r, m: integer; Sum, Next, Middle, Wide, A, Ratio, H: double; Order: array of integer; E, F: TNNetVolume; P: TOdds;
begin
  E := TNNetVolume.Create(1, 1, Deeds); F := TNNetVolume.Create(1, 1, 1); Sum := 0; Next := 0; Middle := 0; Wide := 0; SetLength(Order, Count);
  for i := Count - 1 downto 0 do with Diary[i] do
  begin
    if Last then begin Sum := 0; Next := 0; end;
    for j := 0 to Seen.Size - 1 do Seen.FData[j] := Eyes[j]; Run(HopeNet, Seen); H := HopeNet.Layers[2].Output.FData[0];
    Sum := Pay + Next - H + BACK * Sum; Next := H; Praise := Sum; Hope := Sum + H; Middle := Middle + Sum / Count; Wide := Wide + Sqr(Sum) / Count; Order[i] := i;
  end;
  Wide := Sqrt(Max(1e-9, Wide - Sqr(Middle))); Net.SetLearningRate(Pace, 0); HopeNet.SetLearningRate(2 * Pace, 0); Net.ClearDeltas(); HopeNet.ClearDeltas();
  for r := 1 to 4 do
  begin
    for i := Count - 1 downto 1 do begin j := Random(i + 1); k := Order[i]; Order[i] := Order[j]; Order[j] := k; end;
    m := 0;
    for i := 0 to Count - 1 do with Diary[Order[i]] do
    begin
      Look(Diary[Order[i]], P); A := (Praise - Middle) / Wide; Ratio := Exp(EnsureRange(Ln(Max(1e-12, P[Did])) - Odds, -5, 5));
      if ((A > 0) and (Ratio > 1.2)) or ((A < 0) and (Ratio < 0.8)) then A := 0;
      H := 0; for j := 0 to Deeds - 1 do H := H - P[j] * Ln(Max(1e-12, P[j]));
      for j := 0 to Deeds - 1 do E.FData[j] := (-A * Ratio * (Ord(j = Did) - P[j]) + Free_ * P[j] * (Ln(Max(1e-12, P[j])) + H)) / PIECE;
      Net.BackpropagateFromOutputError(E); Run(HopeNet, Seen); F.FData[0] := (HopeNet.Layers[2].Output.FData[0] - Hope) / PIECE; HopeNet.BackpropagateFromOutputError(F); Inc(m);
      if (m = PIECE) or (i = Count - 1) then begin Step(Net); Step(HopeNet); m := 0; end;
    end;
  end;
  E.Free; F.Free; Count := 0;
end;

procedure Shuffle(out O: TOrder);
var i, j, t: integer;
begin
  for i := 1 to N do O[i] := i - 1; for i := N downto 2 do begin j := 1 + Random(i); t := O[i]; O[i] := O[j]; O[j] := t; end;
end;

procedure Hear(He: TPlayer; k, r: integer);      // what he knows: this is offer k, and it is the r-th best so far
begin
  FillChar(He.Now_, SizeOf(TMoment), 0); He.Now_.Eyes[k - 1] := 1; He.Now_.Eyes[N + r - 1] := 1; He.Now_.Open[0] := true; He.Now_.Open[1] := true;
end;

function RaiseHim(Evenings: integer): TPlayer;   // the places are only better and worse here; he never hears a name
const LESSON = 4000;
var i, e, k, j, r, Yes: integer; u: double; O: TOrder;
begin
  Result := TPlayer.Create(2 * N, 2);
  for i := 1 to Evenings div LESSON do
  begin
    for e := 1 to LESSON do
    begin
      Shuffle(O); k := 0;
      repeat
        Inc(k); r := 1; for j := 1 to k - 1 do if O[j] < O[k] then Inc(r);
        Hear(Result, k, r); Yes := Result.Choose(true); Result.Paid(Yes * Pay[O[k] + 1] + Ord((Yes = 0) and (k = N)) * Pay[0], (Yes = 1) or (k = N));
      until (Yes = 1) or (k = N);
    end;
    u := i * LESSON / Evenings; Result.Learn(0.003 * (1 - 0.9 * u), 0.01 * Power(0.03, u));
  end;
end;

function Answers(He: TPlayer): TYes;             // all 36 cases he can meet
var k, r: integer;
begin
  FillChar(Result, SizeOf(Result), 0); for k := 1 to N do for r := 1 to k do begin Hear(He, k, r); Result[k, r] := He.Choose(false) = 1; end;
end;

function Gauss(): double; begin Result := Sqrt(-2 * Ln(1 - Random)) * Cos(2 * Pi * Random); end;

{ One evening. Order: what she offers. The answer: which place of the evening (1 is his best) he takes, 0 for none }
procedure Tonight(out Likes_: TOdds); var i: integer; begin for i := 0 to N - 1 do Likes_[i] := LIKES[i] + Mood * Gauss(); end;

function RankOf(const Likes_: TOdds; const O: TOrder; k, Until_: integer): integer;
var j: integer;
begin
  Result := 1; for j := 1 to Until_ do if Likes_[O[j]] > Likes_[O[k]] then Inc(Result);
end;

function RaiseHer(const Yes: TYes; Evenings: integer): TPlayer;
const LESSON = 500;
var i, e, k, j: integer; u: double; L: TOdds; O: TOrder; Took: boolean;
begin
  Result := TPlayer.Create(N, N);
  for i := 1 to Evenings div LESSON do
  begin
    for e := 1 to LESSON do
    begin
      Tonight(L); FillChar(Result.Now_, SizeOf(TMoment), 0); for j := 0 to N - 1 do Result.Now_.Open[j] := true; k := 0;
      repeat
        Inc(k); O[k] := Result.Choose(true); Took := Yes[k, RankOf(L, O, k, k)];
        Result.Paid(Ord(Took and (O[k] = PIZZA)) - Hunger, Took or (k = N)); Result.Now_.Eyes[O[k]] := 1; Result.Now_.Open[O[k]] := false;
      until Took or (k = N);
    end;
    u := i * LESSON / Evenings; Result.Learn(0.003 * (1 - 0.9 * u), 0.03 * Power(0.03, u));
  end;
end;

function HerOrder(She: TPlayer): TOrder;
var k, j: integer;
begin
  FillChar(She.Now_, SizeOf(TMoment), 0); for j := 0 to N - 1 do She.Now_.Open[j] := true;
  for k := 1 to N do begin Result[k] := She.Choose(false); She.Now_.Eyes[Result[k]] := 1; She.Now_.Open[Result[k]] := false; end;
end;

{ Many evenings with one order of offers, or with a new random one every time }
function Try_(const Yes: TYes; const Order: TOrder; Mixed: boolean; Evenings: integer): TResult;
var e, k, r: integer; L: TOdds; O: TOrder; Took: boolean;
begin
  FillChar(Result, SizeOf(Result), 0); O := Order;
  for e := 1 to Evenings do
  begin
    Tonight(L); if Mixed then Shuffle(O); k := 0; repeat Inc(k); Took := Yes[k, RankOf(L, O, k, k)]; until Took or (k = N);
    Result.Offers := Result.Offers + k / Evenings;
    if not Took then Result.Hungry := Result.Hungry + 100 / Evenings else
    begin
      if O[k] = PIZZA then Result.Pizza := Result.Pizza + 100 / Evenings; r := RankOf(L, O, k, N);
      if r = 1 then Result.Best := Result.Best + 100 / Evenings; if r = 2 then Result.Second := Result.Second + 100 / Evenings;
    end;
  end;
end;

function First(const Openers: array of integer): TOrder;    // these places first, then the others
var i, k: integer; Used: array[0..N - 1] of boolean;
begin
  FillChar(Used, SizeOf(Used), 0); k := 0; for i := 0 to High(Openers) do begin Inc(k); Result[k] := Openers[i]; Used[Openers[i]] := true; end;
  for i := 0 to N - 1 do if not Used[i] then begin Inc(k); Result[k] := i; end;
end;

procedure Tell(const Name: string; const R: TResult);
begin
  WriteLn(Format('  %-42s pizza %5.1f %%, hungry %5.1f %%, his best place %5.1f %%, second best %5.1f %%, offers %4.2f', [Name, R.Pizza, R.Hungry, R.Best, R.Second, R.Offers]));
end;

procedure SetPay(Hungry, Best, Second, Other: double); var i: integer; begin Pay[0] := Hungry; Pay[1] := Best; Pay[2] := Second; for i := 3 to N do Pay[i] := Other; end;

var He, She: TPlayer; Yes, Always: TYes; O: TOrder; k: integer; P: TOdds;
const MANY = 100000;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  RandSeed := StrToIntDef(ParamStr(1), 1); SetPay(0, 1, 0.5, -0.1);
  He := RaiseHim(300000); Yes := Answers(He); WriteLn('he, after 300000 evenings in random order');
  for k := 1 to N do
  begin
    Hear(He, k, 1); He.Look(He.Now_, P); WriteLn(Format('  offer %d, the best so far: %-3s (yes with a chance of %5.1f %%)%s', [k, IfThen(Yes[k, 1], 'yes', 'no'), 100 * P[1], IfThen((k > 1) and Yes[k, Min(2, k)], ', and yes to the second best so far', '')]));
  end;
  She := RaiseHer(Yes, 100000); O := HerOrder(She); WriteLn('she, after 100000 evenings with him, offers'); k := 0; Write('  ');
  repeat Inc(k); Write(IfThen(k > 1, ', '), PLACES[O[k]]); until O[k] = PIZZA; WriteLn;
  WriteLn('100000 more evenings'); FillChar(Always, SizeOf(Always), 1);
  Tell('her order', Try_(Yes, O, false, MANY)); Tell('any order', Try_(Yes, O, true, MANY)); Tell('the pizza first', Try_(Yes, First([PIZZA]), false, MANY));
  Tell('burgers, noodles, tacos, then the pizza', Try_(Yes, First([1, 2, 3, PIZZA]), false, MANY)); Tell('any order, and he takes the first offer', Try_(Always, O, true, MANY));
  He.Free; She.Free;
end.
