program FallingCat;
(*
FallingCat: a cat falls with its feet up and must turn over before it lands, but it has nothing to push against: when its front
half turns one way, its rear half must turn the other way. The grey cat keeps its muscles still and lands on its back. The
muscles of the orange cat are moved by a small neural network, which learns by trial and error to turn it over. Then a buttered
toast is tied to the orange cat's back and gets a copy of the network that wants the butter down; the two turn over and over.

- The cat: two halves with a waist that bends and twists, and legs that pull in and stretch out. No angular momentum, free fall.
- The network: "up" as each half feels it, the pose and its speed in; 16 tanh units; the wished pose out, 60 times a second.
- The training: an evolution strategy (Salimans et al. 2017), from small tilts to feet up. No gradient goes through the cat.

Writes FallingCat.html, a page that shows the falls, one of them in slow motion.

Usage: FallingCat [SEED [GENERATIONS]]      (1 and 1200)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralthread, twistingcat, catpage, examplepage;

const
  FALLS = 1000;
  PAIR_FALLS = 200; PAIR_SECONDS = 20;
  TEST_SEED = 20260001;                          // new falls, the same for every arm

procedure PrintIntroduction();
begin
  WriteLn(TITLE);
  WriteLn;
  WriteLn('The problem');
  Say('  ', PROBLEM);
  WriteLn;
  WriteLn('The practice (one to four minutes)');
  Say('  ', 'A small neural network moves the muscles of an orange cat, in its waist and its legs. It learns by trial and error: small random ' +
    'changes are tried, and those that bring the feet down count more. Nobody shows it how to turn. Now and then the orange cat is tested with ' +
    IntToStr(CHECKS) + ' falls that begin with the feet up. This is how many end on its feet:');
  WriteLn;
end;

// Returns how many of the falls end the right way up: feet down (Side = 1) or butter down (-1).
function TestArm(const G: TGenome; Rule: TRule; Toast: boolean; Side: double): integer;
var Arena: TArena;
begin
  RandSeed := TEST_SEED;
  Arena := TArena.Create(G, Rule, Toast, FALLS);
  if Side > 0 then Arena.Drop(Pi) else Arena.Drop(0);
  Arena.Run(FALL, TEST_SUBSTEPS);
  Result := Arena.Landed(Side);
  Arena.Free;
end;

procedure PrintLanded(const Name: string; Count: integer);
begin
  WriteLn(Format('    %-42s%5d of %.0n', [Name, Count, Double(FALLS)]));
end;

// One fall of the orange cat: how far a half turns with its legs pulled in while the other one has them stretched out, and how far
// that one turns back. SpinShare: the largest spin of both halves together, as a part of the largest spin of one half.
procedure FollowFall(const G: TGenome; var Results: TResults; out SpinShare: double; out EndsOnFeet: boolean);
var
  Arena: TArena; Cat: TCrowd; d, s: integer; Before: TPoints; F, R, T: TVec;
  FrontRoll, RearRoll, FrontTurn, RearTurn, OneHalf, Both, Far, Back: double;
begin
  Arena := TArena.Create(G, ruCat, false, 1); SetLength(Cat, 1); Drop(Cat[0], Pi, 0.05, 0); Arena.Start(Cat);
  OneHalf := 0; Both := 0; Far := 0; Back := 0;
  for d := 1 to Round(FALL * HZ) do
  begin
    FrontRoll := RollOf(Up(Arena.Cats[0])); RearRoll := RollOf(UpRear(Arena.Cats[0]));
    Arena.Plan();
    for s := 1 to TEST_SUBSTEPS do
    begin
      Before := InWorld(Arena.Cats[0]); Arena.Act(1 / (HZ * TEST_SUBSTEPS));
      Spin(Before, InWorld(Arena.Cats[0]), 1 / (HZ * TEST_SUBSTEPS), false, F, R, T);
      OneHalf := Max(OneHalf, Length(F)); Both := Max(Both, Length(T));
    end;
    FrontTurn := 360 * PartOfTurn(RollOf(Up(Arena.Cats[0])) - FrontRoll); RearTurn := 360 * PartOfTurn(RollOf(UpRear(Arena.Cats[0])) - RearRoll);
    with Arena.Cats[0] do
      if (Pose[3] < 0.5) and (Pose[4] >= 0.5) then begin Far := Far + FrontTurn; Back := Back - RearTurn; end
      else if (Pose[4] < 0.5) and (Pose[3] >= 0.5) then begin Far := Far + RearTurn; Back := Back - FrontTurn; end;
  end;
  if Far < 0 then begin Far := -Far; Back := -Back; end;             // either way round
  Results.TurnedFar := Far; Results.TurnedBack := Back;
  SpinShare := Both / Max(1e-9, OneHalf); EndsOnFeet := Arena.Landed(1) = 1;
  Arena.Free;
end;

// Cat and toast in one long fall. Returns the mean number of turns, and the smallest one.
function TurnsOfPair(const G: TGenome; Rule: TRule; out Fewest: double): double;
var Arena: TArena; i: integer;
begin
  RandSeed := TEST_SEED;
  Arena := TArena.Create(G, Rule, true, PAIR_FALLS); Arena.Drop(Pi); Arena.Run(PAIR_SECONDS, TEST_SUBSTEPS);
  Result := 0; Fewest := 1e9;
  for i := 0 to PAIR_FALLS - 1 do
  begin
    Result := Result + Abs(Arena.Turns[i]) / PAIR_FALLS; Fewest := Min(Fewest, Abs(Arena.Turns[i]));
  end;
  Arena.Free;
end;

procedure PrintHowItTurns(const Results: TResults; SpinShare: double; EndsOnFeet: boolean);
var Text: string;
begin
  Text := 'How the orange cat moves, in one fall: ';
  if SpinShare < 0.001 then Text := Text + 'its two halves always spin against each other, and together that is zero. ';
  if LegsHelp(Results) then
    Text := Text + Format('But a half with its legs pulled in turns far, and a half with its legs stretched out turns back only a little: ' +
      '%.0f degrees against %.0f in this fall. ', [Results.TurnedFar, Results.TurnedBack])
  else Text := Text + 'It does not pull in its legs in a way that turns one half much further than the other. ';
  if LegsHelp(Results) and EndsOnFeet then Text := Text + 'The two halves take turns at this until the feet are down.';
  Say('  ', TrimRight(Text));
end;

// The second question: cat and toast want opposite things.
procedure TestToast(const G: TGenome; var Results: TResults);
var Slice: TToast; CatAlone, ToastAlone: integer; Fewest, AtOnce, FewestAtOnce: double; Text: string;
begin
  Slice := PushedToast(0.05, 0.4, TABLE);
  while not Slice.Down do Step(Slice);
  CatAlone := TestArm(G, ruCat, true, 1); ToastAlone := TestArm(G, ruToast, true, -1);
  AtOnce := TurnsOfPair(G, ruEqual, FewestAtOnce);
  Results.PairFalls := PAIR_FALLS; Results.PairSeconds := PAIR_SECONDS;
  Results.PairTurns := TurnsOfPair(G, ruTurns, Fewest);

  WriteLn('And with a buttered toast?');
  if ButterDown(Slice) then Text := 'A cat lands on its feet, and a toast that slides off a table lands on its butter side. '
  else Text := 'A cat wants to land on its feet, and a toast on its butter side. ';
  Say('  ', Text + 'What if the toast is tied to the cat''s back, butter side out? It gets a copy of the cat''s network that wants the butter down. ' + TOAST_RULE);
  Say('  ', Format('When only the cat moves the muscles, its feet come down in %d of %.0n falls; when only the toast moves them, its butter comes ' +
    'down in %d. Together, in %d falls of %d seconds, they turn over this often on average:', [CatAlone, Double(FALLS), ToastAlone, PAIR_FALLS, PAIR_SECONDS]));
  WriteLn;
  WriteLn(Format('    both move the muscles at the same time%6.1f turns', [AtOnce]));
  WriteLn(Format('    the two take turns by the rule        %6.1f turns', [Results.PairTurns]));
  WriteLn;
  if Fewest >= 2 then
    Text := Format('By the rule they turned over and over in all %d falls. It is no perpetual motion: the muscles do the work.', [PAIR_FALLS])
  else Text := 'By the rule they did not turn over and over in every fall.';
  if (AtOnce < 0.5) and (Fewest >= 2) then Text := Text + ' When both move the muscles at the same time, they block each other.';
  Say('  ', Text);
  WriteLn;
end;

var
  Training: TTraining;
  Untrained: TGenome;
  Results: TResults;
  Before: integer;
  SpinShare: double;
  EndsOnFeet: boolean;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; DefaultFormatSettings.ThousandSeparator := ',';
  PrintIntroduction();
  Training := TTraining.Create(StrToIntDef(ParamStr(1), 1), NeuralDefaultThreadCount());
  Untrained := Training.Best;
  Training.Run(StrToIntDef(ParamStr(2), 1200));

  WriteLn;
  WriteLn('The test');
  Say('  ', Format('Each cat falls %.0n times for %.1f seconds and begins with its feet up. A grey cat keeps its muscles still. This is how many ' +
    'falls end on the feet:', [Double(FALLS), FALL]));
  WriteLn;
  Results := Default(TResults);
  Results.Falls := FALLS;
  Results.GreyLanded := TestArm(Training.Best, ruStiff, false, 1); PrintLanded('grey cat', Results.GreyLanded);
  Before := TestArm(Untrained, ruCat, false, 1); PrintLanded('orange cat before the practice', Before);
  Results.OrangeLanded := TestArm(Training.Best, ruCat, false, 1); PrintLanded('orange cat after the practice', Results.OrangeLanded);
  WriteLn;
  FollowFall(Training.Best, Results, SpinShare, EndsOnFeet);
  PrintHowItTurns(Results, SpinShare, EndsOnFeet);
  WriteLn;
  TestToast(Training.Best, Results);
  WriteLn('What follows');
  Say('  ', FollowsText(Results));
  WriteLn;
  SaveCatPage(Training.Best, Results);
  Training.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
