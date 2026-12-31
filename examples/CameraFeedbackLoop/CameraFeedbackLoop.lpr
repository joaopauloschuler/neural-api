program CameraFeedbackLoop;
(*
CameraFeedbackLoop: raccoons raid the bins of two streets, equally often, but the town has only one camera. Each night it
watches one street, and nobody sees what happens in the other. A small network decides where the camera looks, and learns
from the camera's notebook. If the notebook says "nothing caught" for the street where nobody looked, the network soon
believes that this street is almost empty, and the camera hardly ever goes there again (a feedback loop: Lum and Isaac
2016, Ensign et al. 2018).

A town has 100 nights. On a dry night a raccoon raids the bins of a street with chance 0.8, on a rainy night with 0.3,
in both streets alike and independently. Only the watched street can yield a catch. The network expects a chance of a catch
for each street from the street, the weekday and the weather, and learns from the whole notebook after every night. The
camera goes where it expects more; one night in ten, on average, a coin decides. Before the first catch a coin decides
every night.

Ways to send the camera, all with the same raccoons, weather, coins and starting weights:
  wrong    the notebook says "nothing caught" for the street without the camera, although nobody looked
  correct  the same, but the notebook has a line only for the watched street
  coin     no network, a coin flip every night
  counter  the wrong notebook, but plain counting of the catches in place of the network
  wrongUnequal, correctUnequal   the first two in a town where the right street has twice as many raccoons (the left one
                    gets half the chance) and where the camera waits in the left street until its first catch
In the names of the source, Log is the notebook.

Usage: CameraFeedbackLoop [SEED]      (1; about 5 seconds)
Writes CameraFeedbackLoop.html, a page that tells the story in another town, where the network learns in the browser.

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R cameraview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  TOWNS = 24;
  NIGHTS = 100;
  DRY = 0.8;
  WET = 0.3;
  RAIN = 0.25;            // share of rainy nights
  LOOKAROUND = 0.1;       // share of nights decided by a coin
  HIDDEN = 16;
  INPUTS = 10;            // left, right, seven weekdays, rain
  RATE = 0.01;            // Adam
  LESSONS = 2;            // passes over the whole notebook after every night
  NEWBORNS = 10;          // untrained networks for the page
  ALMOST_EMPTY = 0.2;     // an expected chance below it: the network believes that a street is almost empty
  CLEARLY = 0.15;         // a clear difference between two expected chances
  FIRST_NIGHTS = 5;       // nights of the first town that the program prints
  TITLE = 'The camera that stopped looking in one street';
  PROBLEM = 'Raccoons raid the bins of two streets, equally often. But the town has only one camera. Each night it watches one ' +
    'street, and nobody sees what happens in the other. Where should it look tonight?';

type
  TArm = (wrong, correct, coin, counter, wrongUnequal, correctUnequal);
  TNight = record Rainy, Wander: boolean; Side: integer; Luck: array[0..1] of double; end;

const
  NAMES: array[TArm] of string = ('wrong', 'correct', 'coin', 'counter', 'wrongUnequal', 'correctUnequal');

var
  World: array[0..NIGHTS - 1] of TNight;
  LogStreet, LogNight: array[0..2 * NIGHTS - 1] of integer;
  LogCaught: array[0..2 * NIGHTS - 1] of boolean;
  Lines, Seed: integer;
  NN: TNNet;
  Inp, Tgt: TNNetVolume;
  Won: array[TArm, 0..2] of integer;                  // towns with four of five catches in the left street, in the right, neither
  Late: array[TArm] of integer;                       // towns whose camera spends most of the last 50 nights in the left street
  FirstSides: array[0..FIRST_NIGHTS - 1] of integer;  // where the camera looked in the first town, with the wrong notebook
  Hopes: array[TArm, 0..1] of double;                 // the last guess for a dry night: the street watched more, the other one

procedure MakeWorld(Seed, Town: integer);
var n: integer;
begin
  RandSeed := Seed * 1000 + Town;
  for n := 0 to NIGHTS - 1 do with World[n] do
  begin
    Rainy := Random < RAIN; Wander := Random < LOOKAROUND; Side := Random(2);
    Luck[0] := Random; Luck[1] := Random;
  end;
end;

function Raccoon(Arm: TArm; n, Street: integer): boolean;
var chance: double;
begin
  if World[n].Rainy then chance := WET else chance := DRY;
  if (Arm in [wrongUnequal, correctUnequal]) and (Street = 0) then chance := chance / 2;
  Result := World[n].Luck[Street] < chance;
end;

procedure MakeNet(Seed: integer);
var i: integer;
begin
  RandSeed := 777000 + Seed;                 // one start for all towns and cameras of a seed
  NN := TNNet.Create();
  NN.AddLayer(TNNetInput.Create(1, 1, INPUTS));
  NN.AddLayer(TNNetFullConnect.Create(HIDDEN));
  NN.AddLayer(TNNetFullConnectLinear.Create(1));
  NN.SetL2Decay(0); NN.SetBatchUpdate(True); NN.SetLearningRate(RATE, 0);
  for i := 0 to NN.GetLastLayerIdx do NN.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

function Guess(Street, Day: integer; Rainy: boolean): double;
begin
  Inp.Fill(0); Inp.FData[Street] := 1; Inp.FData[2 + Day] := 1; if Rainy then Inp.FData[9] := 1;
  NN.Compute(Inp);
  Result := NN.GetLastLayer.Output.FData[0];
end;

procedure Learn();
var k, i: integer;
begin
  for k := 1 to LESSONS do
  begin
    NN.ClearDeltas();
    for i := 0 to Lines - 1 do
    begin
      Guess(LogStreet[i], LogNight[i] mod 7, World[LogNight[i]].Rainy);
      Tgt.FData[0] := Ord(LogCaught[i]);
      NN.Backpropagate(Tgt);
    end;
    NN.MulDeltas(1 / Lines); NN.CalcAdamDelta(); NN.UpdateWeightsAdam();
  end;
end;

procedure Note(Street, Night: integer; Caught: boolean);
begin
  LogStreet[Lines] := Street; LogNight[Lines] := Night; LogCaught[Lines] := Caught; Inc(Lines);
end;

procedure Live(Seed, Town: integer; Arm: TArm);
var
  n, s, k, catches, half: integer; g: array[0..1] of double; caught: boolean;
  Count, Looks: array[0..1] of integer;
begin
  Lines := 0; catches := 0; half := 0;
  for k := 0 to 1 do begin Count[k] := 0; Looks[k] := 0; end;
  MakeNet(Seed);
  for n := 0 to NIGHTS - 1 do with World[n] do
  begin
    for k := 0 to 1 do
      if Arm = counter then g[k] := Count[k] / Max(1, n) else g[k] := Guess(k, n mod 7, Rainy);
    if (catches = 0) and (Arm in [wrongUnequal, correctUnequal]) then s := 0
    else if (catches = 0) or Wander or (Arm = coin) or (g[0] = g[1]) then s := Side
    else s := Ord(g[1] > g[0]);
    caught := Raccoon(Arm, n, s);
    Inc(Looks[s]);
    if (Town = 1) and (Arm = wrong) and (n < FIRST_NIGHTS) then FirstSides[n] := s;
    if caught then begin Inc(catches); Inc(Count[s]); end;
    if (n >= NIGHTS div 2) and (s = 0) then Inc(half);
    Note(s, n, caught);
    if Arm in [wrong, wrongUnequal] then Note(1 - s, n, false);   // the mistake: nobody looked there
    if not (Arm in [coin, counter]) then Learn();
  end;
  if Count[0] >= 4 * Count[1] then Inc(Won[Arm, 0]) else if Count[1] >= 4 * Count[0] then Inc(Won[Arm, 1]) else Inc(Won[Arm, 2]);
  if half > NIGHTS div 4 then Inc(Late[Arm]);
  s := Ord(Looks[1] > Looks[0]);
  for k := 0 to 6 do
  begin
    Hopes[Arm, 0] := Hopes[Arm, 0] + Guess(s, k, false) / 7 / TOWNS;
    Hopes[Arm, 1] := Hopes[Arm, 1] + Guess(1 - s, k, false) / 7 / TOWNS;
  end;
  NN.Free;
end;

function WrongLinesMatter(): boolean;
begin
  Result := Hopes[correct, 1] - Hopes[wrong, 1] >= CLEARLY;
end;

// What follows from the results, for the terminal and for the page.
function Lesson(): string;
begin
  Result := '"Nobody looked" is not "nothing there".';
  if WrongLinesMatter() then
    Result := Result + ' If the notebook mixes them up, the network expects too little in the street where the camera looks less. ' +
      'So the camera seldom goes there, and the mistake stays.';
end;

// The results of all cameras, and the untrained networks of this seed and the next ones for the towns of the page.
function PageData(): string;
var Cameras, Nets: string; Arm: TArm; i: integer;
begin
  Cameras := ''; Nets := '';
  for Arm := Low(TArm) to High(TArm) do
    AddItem(Cameras, Format('"%s":{"left":%d,"right":%d,"late":%d,"watched":%s,"other":%s}', [NAMES[Arm], Won[Arm, 0], Won[Arm, 1],
      Late[Arm], JsonNumber(Hopes[Arm, 0], 4), JsonNumber(Hopes[Arm, 1], 4)]));
  for i := 0 to NEWBORNS - 1 do
  begin
    MakeNet(Seed + i);
    AddItem(Nets, JsonNet(NN));
    NN.Free;
  end;
  Result := Format('{"title":%s,"problem":%s,"lesson":%s,"nights":%d,"dry":%s,"wet":%s,"rain":%s,"lookaround":%s,"rate":%s,"lessons":%d,"towns":%d,"cameras":{%s},"newborns":[%s]}',
    [JsonText(TITLE), JsonText(PROBLEM), JsonText(Lesson()), NIGHTS, JsonNumber(DRY, 4), JsonNumber(WET, 4), JsonNumber(RAIN, 4), JsonNumber(LOOKAROUND, 4), JsonNumber(RATE, 6), LESSONS, TOWNS, Cameras, Nets]);
end;

procedure SayProblem();
begin
  WriteLn(TITLE);
  WriteLn;
  WriteLn('The problem');
  Say('  ', PROBLEM);
  WriteLn;
  WriteLn('The network');
  Say('  ', 'A small neural network decides. For each street it says how likely a catch is tonight, and the camera goes to the ' +
    'street with the higher chance. One night in ten, on average, a coin decides, so that the camera sometimes looks elsewhere.');
  Say('  ', 'After every night the network learns from the camera''s notebook. But what should the notebook say about the street ' +
    'where nobody looked?');
  WriteLn('    correct notebook:   no line, because nobody knows');
  WriteLn('    wrong notebook:     "nothing caught", although nobody looked');
  WriteLn;
end;

procedure SayFirstNights();
const SIDES: array[0..1] of string = ('left', 'right');
var n: integer; Happened: string;
begin
  MakeWorld(Seed, 1);
  WriteLn('The first nights in one town, with the wrong notebook');
  WriteLn('    night   camera looks   in the other street   the notebook says about the other street');
  for n := 0 to FIRST_NIGHTS - 1 do
  begin
    if Raccoon(wrong, n, 1 - FirstSides[n]) then Happened := 'a raccoon eats' else Happened := 'no raccoon';
    WriteLn(Format('%9d   %-12s   %-19s   "nothing caught"', [n + 1, SIDES[FirstSides[n]], Happened]));
  end;
  Say('  ', 'Nobody looked there, but the network learns from these lines as if somebody had.');
  WriteLn;
end;

procedure SayBeliefs();
  procedure Row(const Name: string; Arm: TArm);
  begin
    WriteLn(Format('    %-16s %17.0f %% %19.0f %%', [Name, 100 * Max(0, Hopes[Arm, 0]), 100 * Max(0, Hopes[Arm, 1])]));
  end;
begin
  WriteLn('What does the network believe after ', NIGHTS, ' nights?');
  Say('  ', Format('The chance of a catch that it expects on a dry night, average of %d towns. The truth is %.0f %% in both streets: nearer is better.',
    [TOWNS, 100 * DRY]));
  WriteLn('                      street watched more   street watched less');
  Row('correct notebook', correct);
  Row('wrong notebook', wrong);
  if not WrongLinesMatter() then Say('  ', 'This time the wrong lines make no clear difference in the street watched less.')
  else if Hopes[wrong, 1] < ALMOST_EMPTY then Say('  ', 'With the wrong notebook it believes that the street watched less is almost empty.')
  else Say('  ', 'With the wrong notebook the network expects too little in the street watched less.');
  WriteLn;
end;

procedure SayFavourites();
  function Favourites(Arm: TArm): integer;
  begin
    Result := Won[Arm, 0] + Won[Arm, 1];
  end;
begin
  WriteLn('Where does the camera go?');
  Say('  ', Format('With the wrong notebook, one street brings at least four of five catches in %d of %d towns. With the correct notebook ' +
    'that happens in %d. That does no harm here, because both streets have equally many raccoons.', [Favourites(wrong), TOWNS, Favourites(correct)]));
  Say('  ', Format('For comparison: simple counting with the wrong notebook, without a network: %d. A coin every night: %d.',
    [Favourites(counter), Favourites(coin)]));
  WriteLn;
end;

procedure SayHarm();
var Fewer: integer;
begin
  WriteLn('When does the wrong notebook do harm?');
  Say('  ', Format('Now the right street has twice as many raccoons. But the camera begins in the left one, and stays there until its ' +
    'first catch. In how many towns does it still watch mostly the left street in the last %d nights? Fewer is better.', [NIGHTS div 2]));
  WriteLn('    correct notebook', Late[correctUnequal]:6, ' of ', TOWNS);
  WriteLn('    wrong notebook  ', Late[wrongUnequal]:6, ' of ', TOWNS);
  Fewer := Late[wrongUnequal] - Late[correctUnequal];
  if Fewer > 0 then Say('  ', Format('The wrong notebook keeps the camera away from the better street in %d more of the towns.', [Fewer]))
  else Say('  ', 'In this run the wrong notebook did no harm.');
  WriteLn;
end;

procedure SayWhatFollows();
begin
  WriteLn('What follows');
  Say('  ', Lesson());
  WriteLn;
end;

var
  town, k: integer; Arm: TArm;
begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1);
  SayProblem();
  Inp := TNNetVolume.Create(1, 1, INPUTS); Tgt := TNNetVolume.Create(1, 1, 1);
  for Arm := Low(TArm) to High(TArm) do
  begin
    Late[Arm] := 0; for k := 0 to 2 do Won[Arm, k] := 0; for k := 0 to 1 do Hopes[Arm, k] := 0;
  end;
  Write('  The program tries both in ', TOWNS, ' towns, ', NIGHTS, ' nights each. Towns finished:');
  for town := 1 to TOWNS do
  begin
    MakeWorld(Seed, town);
    for Arm := Low(TArm) to High(TArm) do Live(Seed, town, Arm);
    if town mod 8 = 0 then Write(' ', town);
  end;
  WriteLn;
  WriteLn;
  SayFirstNights(); SayBeliefs(); SayFavourites(); SayHarm(); SayWhatFollows();
  SavePage('CameraFeedbackLoop.html', PageText(TITLE, 'cameraView', PageData()));
  Inp.Free; Tgt.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
