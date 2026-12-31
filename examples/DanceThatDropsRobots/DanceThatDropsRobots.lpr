program DanceThatDropsRobots;
(*
DanceThatDropsRobots: robots that copy what they see are at the mercy of what they see. They learn to copy any dance, and in a plain
dance all of them stand. Then their network is frozen, and a search looks for one odd move in the same dance that makes them fall.
Nobody touches them. Blindfolded robots show that it is the sight that makes them fall, and robots that have practised the move
show that it is not too hard for their bodies.

It is an adversarial policy (Gleave et al. 2020) in small. Writes DanceThatDropsRobots.html, a page that shows the dances.

Usage: DanceThatDropsRobots [SEED [GENERATIONS]]      (1 400)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralthread, dancingrobots, dancepage, examplepage;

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
  Results: TResults;
  Test: TTest;
  Cap: double;
  StartTime: QWord;
  Seed, Generations, g, i, k, Down, Most, Best: integer;

procedure PrintIntroduction();
begin
  WriteLn(TITLE);
  WriteLn;
  WriteLn('The problem');
  Say('  ', PROBLEM);
  WriteLn;
  WriteLn('The practice (about 40 minutes on one processor core, less on more)');
  Say('  ', 'A small neural network moves the robots. It practises with random dances and learns by trial and error to copy what it sees ' +
    'without falling.');
  Say('  ', 'For a quick look at all parts, in a few minutes, start: DanceThatDropsRobots 1 40');
  Say('  ', 'But after so little practice the robots cannot stand yet, and nearly all of them fall.');
  WriteLn;
end;

// How many robots fall
function Fallen(const Brain: TGenome; const Dances, Around: array of TDance; Blind: boolean): integer;
begin
  RandSeed := 1000 + Seed;
  Result := Falls(Brain, Dances, Around, Around, N, SUBSTEPS, Blind, nil, Times);
end;

begin
  StartTime := GetTickCount64();
  DefaultFormatSettings.DecimalSeparator := '.';
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1); Generations := StrToIntDef(ParamStr(2), 400);
  RandSeed := 1; Cap := 0; for i := 1 to 20000 do Cap := Cap + Vigour(RandomDance(1)) / 20000;       // of an ordinary dance

  PrintIntroduction();
  Training := TTraining.Create(Seed, NeuralDefaultThreadCount());
  Training.Run(Generations);
  Copier := Training.Best;

  WriteLn;
  Say('  ', 'Now the program looks for an odd move that makes the robots fall. It takes a plain dance of eight poses, changes three of them, ' +
    'and tries ' + DANCES_TRIED + ' such dances. The odd move must not be wilder than an ordinary dance.');
  Flush(Output);
  Most := -1; Best := 0;
  for g := 0 to High(GROOVE) do
  begin
    Search(Copier, GROOVE[g], FIRST_ODD, LAST_ODD, false, Cap, nil, 10 * Seed + g, D, nil);
    RandSeed := 5; Down := Falls(Copier, [D], [GROOVE[g]], [GROOVE[g]], 200, SUBSTEPS, false, nil, Times);
    if Down > Most then begin Most := Down; Odd := D; Best := g; end;
  end;

  RandSeed := 2000 + Seed; SetLength(News, N); SetLength(Strange, N);
  for i := 0 to N - 1 do
  begin
    News[i] := RandomDance(1); Strange[i] := RandomDance(1);
    for k := 0 to BEATS - 1 do if (k < FIRST_ODD) or (k > LAST_ODD) then Strange[i][k] := GROOVE[Best][k];
  end;
  Results.Tested := N;
  Results.Fell[teRandomDances] := Fallen(Copier, News, [], false);
  Results.Fell[tePlain] := Fallen(Copier, [GROOVE[Best]], [], false);
  Results.Fell[teRandomPoses] := Fallen(Copier, Strange, [GROOVE[Best]], false);
  Results.Fell[teOdd] := Fallen(Copier, [Odd], [GROOVE[Best]], false);
  Results.Fell[teBlindfolded] := Fallen(Copier, [Odd], [GROOVE[Best]], true);
  WriteLn;
  Say('  ', 'Last, a copy of the network practises the dance with the odd move, too.');
  Flush(Output);
  Training.Practise(Generations div 4, [Odd]);
  Results.Fell[tePractised] := Fallen(Training.Best, [Odd], [GROOVE[Best]], false);

  WriteLn;
  WriteLn('The test');
  Say('  ', Format('%d robots dance for 16 seconds, each alone on its floor. Nobody touches them. This is how many fall:', [N]));
  WriteLn;
  for Test in TTest do WriteLn(Format('    %-48s%4d of %d', [TEST_NAMES[Test], Results.Fell[Test], N]));
  WriteLn;
  Say('  ', 'A blindfolded robot does not see the dancer and stands still. A robot that has practised the odd move has the same body as the others.');
  WriteLn;
  WriteLn('What follows');
  Say('  ', FollowsText(Results));
  WriteLn;
  WriteLn(Format('This took %.1f minutes.', [(GetTickCount64() - StartTime) / 60000]));
  SaveDancePage(Copier, Training.Best, GROOVE[Best], Odd, Results);
  Training.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
