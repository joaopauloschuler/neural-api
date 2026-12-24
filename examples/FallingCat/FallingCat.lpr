program FallingCat;
(*
FallingCat: a cat falls on its back, with nothing to push against, and a network of 357 weights turns it over. Its total spin
stays zero all the time: front half and rear half turn against each other. Then a slice of buttered toast on its back gets a
brain too, a copy of the cat's in which up is down, and neither of them ever lands.

- The cat: two halves with a waist that bends and twists, and legs that tuck in and stretch. No angular momentum, free fall.
- The network: "up" as each half feels it, the pose and its speed in; 16 tanh units; the wished pose out, 60 times a second.
- The training: an evolution strategy (Salimans et al. 2017), from small tilts to upside down. No gradient goes through the cat.

Usage: FallingCat [SEED [GENERATIONS]]      (1 and 1200)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralthread, twistingcat;

const
  FALLS = 1000;
  TEST_SEED = 20260001;                          // new falls, the same for every arm
  FEET: array[0..7] of string = ('v', '/', '<', '\', '^', '/', '>', '\');    // where the feet point, seen from behind

procedure TestArm(const Name: string; const G: TGenome; Rule: TRule; Toast: boolean; Side: double);
var Arena: TArena;
begin
  RandSeed := TEST_SEED;
  Arena := TArena.Create(G, Rule, Toast, FALLS);
  if Side > 0 then Arena.Drop(Pi) else Arena.Drop(0);
  Arena.Run(FALL, TEST_SUBSTEPS);
  WriteLn(Name:44, Arena.Landed(Side):6, ' of ', FALLS);
  Arena.Free;
end;

function Clock(Roll: double): string;
begin
  Result := FEET[(Round(Roll / (Pi / 4)) + 8) mod 8];
end;

// One fall as text. The spin is measured from the positions of the body's 24 points, a millisecond apart.
procedure ShowFall(const G: TGenome);
var Arena: TArena; d, s: integer; Before: TPoints; F, R, T: TVec; Largest: double; Cat: TCrowd;
begin
  Arena := TArena.Create(G, ruCat, true, 1); SetLength(Cat, 1); Drop(Cat[0], Pi, 0.05, 0); Arena.Start(Cat);
  WriteLn('seconds   feet of front, rear   off "feet down": front, rear    spin of front, rear, all (g m2/s)');
  Largest := 0; F := Default(TVec); R := F; T := F;
  for d := 0 to Round(FALL * HZ) do
  begin
    if d mod 5 = 0 then
      WriteLn(d / HZ:7:2, Clock(RollOf(Up(Arena.Cats[0]))):12, Clock(RollOf(UpRear(Arena.Cats[0]))):6,
        ArcCos(Up(Arena.Cats[0]).Z) * 180 / Pi:20:0, ArcCos(UpRear(Arena.Cats[0]).Z) * 180 / Pi:6:0, 1000 * F.X:21:0, 1000 * R.X:6:0, 1000 * Abs(T.X):6:1);
    Arena.Plan();
    for s := 1 to TEST_SUBSTEPS do
    begin
      Before := InWorld(Arena.Cats[0]); Arena.Act(1 / (HZ * TEST_SUBSTEPS));
      Spin(Before, InWorld(Arena.Cats[0]), 1 / (HZ * TEST_SUBSTEPS), true, F, R, T); Largest := Max(Largest, Length(T));
    end;
  end;
  WriteLn('largest total spin ', 1000 * Largest:0:3, ' g m2/s, what is left of measuring it from positions');
  Arena.Free;
end;

procedure Duel(const G: TGenome; Rule: TRule; const Name: string);
const RUNS = 200; SECONDS = 20;
var Arena: TArena; i: integer; Hands, Turned, Least: double;
begin
  RandSeed := TEST_SEED;
  Arena := TArena.Create(G, Rule, true, RUNS); Arena.Drop(Pi); Arena.Run(SECONDS, TEST_SUBSTEPS);
  Hands := 0; Turned := 0; Least := 1e9;
  for i := 0 to RUNS - 1 do
  begin
    Hands := Hands + Arena.Handovers[i] / RUNS; Turned := Turned + Abs(Arena.Turns[i]) / RUNS; Least := Min(Least, Abs(Arena.Turns[i]));
  end;
  WriteLn(Name:44, Turned:8:1, Least:8:1, Hands:12:1);
  Arena.Free;
end;

var
  Training: TTraining;
  Untrained: TGenome;
  Slice: TToast;
  Seed, i: integer;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Seed := StrToIntDef(ParamStr(1), 1);
  WriteLn('seed ', Seed, ', ', WEIGHTS, ' weights');
  Training := TTraining.Create(Seed, NeuralDefaultThreadCount());
  Untrained := Training.Best;
  Training.Run(StrToIntDef(ParamStr(2), 1200));
  WriteLn; WriteLn('dropped on its back, on the feet after ', FALL:0:1, ' s:');
  TestArm('cat', Training.Best, ruCat, false, 1);
  TestArm('cat with a slice of toast on its back', Training.Best, ruCat, true, 1);
  TestArm('stiff cat', Training.Best, ruStiff, true, 1);
  TestArm('untrained network', Untrained, ruCat, false, 1);
  WriteLn('dropped feet down, on the butter:');
  TestArm('the toast has the brain', Training.Best, ruToast, true, -1);
  WriteLn; ShowFall(Training.Best);
  WriteLn; WriteLn('two brains, 200 falls of 20 s:                 turns   least   handovers');
  Duel(Training.Best, ruEqual, 'equal say');
  Duel(Training.Best, ruLoser, 'whoever is losing gets the muscles');
  WriteLn;
  for i := 1 to 2 do
  begin
    Slice := PushedToast(0.05, 0.4, IfThen(i = 1, TABLE, 3));
    while not Slice.Down do Step(Slice);
    WriteLn('toast without a brain, table of ', IfThen(i = 1, TABLE, 3):0:2, ' m: turns ', Slice.Angle * 180 / Pi:0:0, ' degrees, lands butter ', BoolToStr(ButterDown(Slice), 'down', 'up'));
  end;
  Training.Free;
end.
