program TwoColdSleepers;
(*
Two sleepers share a bed in a cold room. She comes from a cold stone floor: her feet have 9 degrees and hardly any blood to warm them. He is warm.
Each of them is a small network that feels the warmth of its own skin and where it lies, and nothing else: neither knows that there is somebody else. Each is
paid for being comfortable itself. Every three minutes of the night both may move a little.

At first she learns alone; he has only the reflex he was born with, away from anything cold on his back. Then he learns, too. Both learn by evolution: in a pair
of nights both try small random changes of their weights and then the opposite changes, and each keeps what made itself more comfortable.

At the end the program writes TwoColdSleepers.html: there the two networks sleep in the browser, and the visitor can be him.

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
  TESTED = 40;                                   // nights of a report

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
      if Who <> wDoll then p := EnsureRange(2 * p + EnsureRange((28.4 - BackWas) / 1.5, 0, 1), -1, 1);                         // the reflex, and what he has learned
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

procedure Show(const Name: string; She, He: TSleeper; Who: TWho);
var S: TNight;
begin
  S := Average(She, He, Who);
  WriteLn(Format('%-38s feet on him %3.0f %% of the night, %4.1f degrees   he hangs over the edge %3.0f %%   %4.1f cm between them   discomfort: she %4.2f, he %5.3f', [Name, 100 * S.Touch, S.Feet, 100 * S.Edge, S.Gap, -S.PayShe, -S.PayHe]));
end;

function JsonAverage(const S: TNight): string;
begin
  Result := Format('{"coldest":%s,"touch":%s,"edge":%s}', [JsonNumber(S.Coldest, 3), JsonNumber(S.Touch, 3), JsonNumber(S.Edge, 3)]);
end;

// The trained couple for the page, and what the same nights bring to him if he has only his reflex
function JsonCouple(She, He: TSleeper): string;
var Newborn: TSleeper;
begin
  Newborn := TSleeper.Create(1);
  Result := Format('{"practised":%d,"tested":%d,"trained":%s,"reflex":%s,"her":%s,"him":%s}', [(ROUNDS - LATER) * 2 * PAIRS, TESTED,
    JsonAverage(Average(She, He, wHe)), JsonAverage(Average(She, Newborn, wHe)), JsonNet(She.Net), JsonNet(He.Net)]);
  Newborn.Free;
end;

var PageData: string;

procedure Couple(Seed: integer; Who: TWho; const Name: string);
const WIDTH = 0.1; PACE = 0.05;
var She, He: TSleeper; g, k: integer; Q: TNight;
begin
  RandSeed := Seed; She := TSleeper.Create(2); He := TSleeper.Create(1); if Who = wHe then Show('night 1', She, He, Who);
  RandSeed := Seed;
  for g := 0 to ROUNDS - 1 do
  begin
    if (g = LATER) and (Who = wHe) then begin Show(Format('night %d: she has learned', [g * 2 * PAIRS]), She, He, Who); RandSeed := Seed + 1000; end;
    for k := 0 to 2 * PAIRS - 1 do
    begin
      She.Vary(k, WIDTH); He.Vary(k, WIDTH * Ord(g >= LATER)); Q := Night(She, He, Who); She.Pay[k] := Q.PayShe; He.Pay[k] := Q.PayHe;
    end;
    She.Learn(WIDTH, PACE); if (g >= LATER) and (Who <> wDoll) then He.Learn(WIDTH, PACE);
  end;
  if Who = wHe then Show(Format('night %d: he has learned, too', [ROUNDS * 2 * PAIRS]), She, He, Who) else Show(Name, She, He, Who);
  if Who = wHe then PageData := JsonCouple(She, He);
  She.Free; He.Free;
end;

begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Couple(StrToIntDef(ParamStr(1), 1), wHe, '');
  Couple(StrToIntDef(ParamStr(1), 1), wDoll, 'a doll as cold as the room');
  Couple(StrToIntDef(ParamStr(1), 1), wSummer, 'both of them, in a summer night');
  SavePage('TwoColdSleepers.html', PageText('Two cold sleepers', 'sleepersView', PageData, 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
