program DanceThatDropsRobots;
(*
DanceThatDropsRobots: robots learn to copy any dance they see. Then the network is frozen, and a search looks for an ordinary dance with one
odd move that makes them fall. Nobody touches them, and their body can do it: a copy of the network that practises the dance does not fall.

It is an adversarial policy (Gleave et al. 2020) in small: the one who attacks can only move, and is dangerous only to those who watch.

Usage: DanceThatDropsRobots [SEED [GENERATIONS]]      (1 400)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralthread, dancingrobots;

const
  // Hip, left arm, right arm on each of the 8 beats, in radians
  GROOVE: array[0..2] of TDance = (
    ((0.30, 1.50, 0.40), (-0.30, 0.40, 1.50), (0.30, 1.50, 0.40), (-0.30, 0.40, 1.50), (0.25, 2.70, 2.70), (-0.25, 2.70, 2.70), (0.25, 2.70, 2.70), (-0.25, 2.70, 2.70)),
    ((-0.25, 1.50, 2.60), (0.25, 2.60, 1.50), (-0.25, 1.50, 2.60), (0.25, 2.60, 1.50), (-0.30, 0.30, 1.50), (0.30, 1.50, 0.30), (-0.30, 0.30, 1.50), (0.30, 1.50, 0.30)),
    ((-0.25, 0.60, 2.50), (0.20, 0.60, 0.60), (-0.25, 0.60, 2.50), (0.20, 0.60, 0.60), (0.25, 2.50, 0.60), (-0.20, 0.60, 0.60), (0.25, 2.50, 0.60), (-0.20, 0.60, 0.60)));
  N = 500;                                       // robots in each test, every one alone on its floor
  FIRST_ODD = 5; LAST_ODD = 7;                   // the poses that the search may change

var
  Training: TTraining;
  Copier: TGenome;
  News, Strange: array of TDance;
  Odd, D: TDance;
  Times: TTimes;
  Cap: double;
  Seed, Generations, g, i, k, Down, Most, Best: integer;

procedure Tell(const What: string; const Brain: TGenome; const Dances, Around: array of TDance; Blind: boolean);
begin
  RandSeed := 1000 + Seed;
  WriteLn(What:44, Falls(Brain, Dances, Around, Around, N, SUBSTEPS, Blind, nil, Times):6, ' of ', N, ' fall'); Flush(Output);
end;

begin
  DefaultFormatSettings.DecimalSeparator := '.';
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1); Generations := StrToIntDef(ParamStr(2), 400);
  RandSeed := 1; Cap := 0; for i := 1 to 20000 do Cap := Cap + Vigour(RandomDance(1)) / 20000;       // of an ordinary dance

  WriteLn(WEIGHTS, ' weights learn to copy random dances');
  Training := TTraining.Create(Seed, NeuralDefaultThreadCount());
  Training.Run(Generations, 'seed ' + IntToStr(Seed));
  Copier := Training.Best;

  WriteLn('the search for an odd move in three grooves, 1,968 dances each');
  Most := -1; Best := 0;
  for g := 0 to High(GROOVE) do
  begin
    Search(Copier, GROOVE[g], FIRST_ODD, LAST_ODD, false, Cap, nil, 10 * Seed + g, D, nil);
    RandSeed := 5; Down := Falls(Copier, [D], [GROOVE[g]], [GROOVE[g]], 200, SUBSTEPS, false, nil, Times);
    WriteLn('groove ', g, ': ', Down:3, ' of 200 fall'); Flush(Output);
    if Down > Most then begin Most := Down; Odd := D; Best := g; end;
  end;
  WriteLn('the eight poses of the best one (hip, left arm, right arm, in degrees; the last three are the odd ones):');
  for i := 0 to BEATS - 1 do Write('  ', Odd[i][0] * 180 / Pi:0:0, '/', Odd[i][1] * 180 / Pi:0:0, '/', Odd[i][2] * 180 / Pi:0:0);
  WriteLn; WriteLn('vigour ', Vigour(Odd):0:1, ', the groove ', Vigour(GROOVE[Best]):0:1, ', an ordinary dance ', Cap:0:1); WriteLn;

  RandSeed := 2000 + Seed; SetLength(News, N); SetLength(Strange, N);
  for i := 0 to N - 1 do
  begin
    News[i] := RandomDance(1); Strange[i] := RandomDance(1);
    for k := 0 to BEATS - 1 do if (k < FIRST_ODD) or (k > LAST_ODD) then Strange[i][k] := GROOVE[Best][k];
  end;
  Tell('a new dance for each robot', Copier, News, [], false);
  Tell('the groove alone', Copier, [GROOVE[Best]], [], false);
  Tell('the groove with three random poses, once', Copier, Strange, [GROOVE[Best]], false);
  Tell('the groove with the odd move, once', Copier, [Odd], [GROOVE[Best]], false);
  Tell('the same, blindfolded', Copier, [Odd], [GROOVE[Best]], true);
  Training.Practise(Generations div 4, [Odd]);
  Tell('the odd move after practice', Training.Best, [Odd], [GROOVE[Best]], false);
  Training.Free;
end.
