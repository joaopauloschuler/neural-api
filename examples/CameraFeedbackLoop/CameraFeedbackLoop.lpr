program CameraFeedbackLoop;
(*
CameraFeedbackLoop: a model that chooses where to look, learns from what it sees there, and so proves itself right (a
feedback loop: Lum and Isaac 2016, Ensign et al. 2018). One camera, two streets, and raccoons that raid the bins.

A town has 100 nights. On a dry night a raccoon raids the bins of a street with chance 0.8, on a rainy night with 0.3,
in both streets alike and independently. The camera watches one street a night, so only that street can yield a catch.
A small network guesses tonight's chance of a catch per street from the street, the weekday and the weather, and learns
from the log after every night. The camera goes where the guess is higher; one night in ten, on average, it goes where a
coin sends it. Before the first catch the log says nothing, and every night is a coin flip.

Cameras, all with the same raccoons, weather, coins and starting weights:
  blind    the street without the camera is logged as "nothing caught": the modelling mistake
  honest   the same, but only the watched street is logged
  coin     no network, a coin flip every night
  counter  the log of "blind", but a plain catches-per-night counter in place of the network
  blind2, honest2   the same two in a town where the right street has twice as many raccoons (the left one gets half
                    the chance) and where the camera waits in the left street until its first catch

Usage: CameraFeedbackLoop [SEED]      (1; about 5 seconds)
Writes CameraFeedbackLoop.html, a page on which "blind" watches another town and learns in the browser.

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
  LESSONS = 2;            // passes over the whole log after every night
  NEWBORNS = 10;          // untrained networks for the page

type
  TArm = (blind, honest, coin, counter, blind2, honest2);
  TNight = record Rainy, Wander: boolean; Side: integer; Luck: array[0..1] of double; end;

const
  NAMES: array[TArm] of string = ('blind', 'honest', 'coin', 'counter', 'blind2', 'honest2');

var
  World: array[0..NIGHTS - 1] of TNight;
  LogStreet, LogNight: array[0..2 * NIGHTS - 1] of integer;
  LogCaught: array[0..2 * NIGHTS - 1] of boolean;
  Lines: integer;
  NN: TNNet;
  Inp, Tgt: TNNetVolume;
  Won: array[TArm, 0..2] of integer;                  // towns with four of five catches in the left street, in the right, neither
  Late: array[TArm] of integer;                       // towns whose camera spends most of the last 50 nights in the left street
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
  if (Arm in [blind2, honest2]) and (Street = 0) then chance := chance / 2;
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

procedure Live(Seed: integer; Arm: TArm);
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
    if (catches = 0) and (Arm in [blind2, honest2]) then s := 0
    else if (catches = 0) or Wander or (Arm = coin) or (g[0] = g[1]) then s := Side
    else s := Ord(g[1] > g[0]);
    caught := Raccoon(Arm, n, s);
    Inc(Looks[s]);
    if caught then begin Inc(catches); Inc(Count[s]); end;
    if (n >= NIGHTS div 2) and (s = 0) then Inc(half);
    Note(s, n, caught);
    if Arm in [blind, blind2] then Note(1 - s, n, false);          // nobody looked there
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

// The results of all cameras, and the untrained networks of this seed and the next ones for the towns of the page.
function PageData(Seed: integer): string;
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
  Result := Format('{"nights":%d,"dry":%s,"wet":%s,"rain":%s,"lookaround":%s,"rate":%s,"lessons":%d,"towns":%d,"cameras":{%s},"newborns":[%s]}',
    [NIGHTS, JsonNumber(DRY, 4), JsonNumber(WET, 4), JsonNumber(RAIN, 4), JsonNumber(LOOKAROUND, 4), JsonNumber(RATE, 6), LESSONS, TOWNS, Cameras, Nets]);
end;

var
  Seed, town, k: integer; Arm: TArm;
begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1);
  Inp := TNNetVolume.Create(1, 1, INPUTS); Tgt := TNNetVolume.Create(1, 1, 1);
  for Arm := Low(TArm) to High(TArm) do
  begin
    Late[Arm] := 0; for k := 0 to 2 do Won[Arm, k] := 0; for k := 0 to 1 do Hopes[Arm, k] := 0;
  end;
  for town := 1 to TOWNS do
  begin
    MakeWorld(Seed, town);
    for Arm := Low(TArm) to High(TArm) do Live(Seed, Arm);
  end;
  WriteLn('Seed ', Seed, ', ', TOWNS, ' towns, ', NIGHTS, ' nights. On a dry night a raccoon comes with chance 80 %.');
  WriteLn('camera':8, 'left wins':11, 'right wins':12, 'neither':9, 'late in left':14, 'guess: watched':16, 'other street':14);
  for Arm := Low(TArm) to High(TArm) do
  begin
    Write(NAMES[Arm]:8, Won[Arm, 0]:11, Won[Arm, 1]:12, Won[Arm, 2]:9, Late[Arm]:14);
    if Arm in [coin, counter] then WriteLn else WriteLn(100 * Hopes[Arm, 0]:14:0, ' %', 100 * Hopes[Arm, 1]:12:0, ' %');
  end;
  SavePage('CameraFeedbackLoop.html', PageText('The camera that proves itself right', 'cameraView', PageData(Seed)));
  Inp.Free; Tgt.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
