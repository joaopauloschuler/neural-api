program WhackTheMole;
(*
Where to hit the mole, if the lawn has moved since he was seen?

- A strip of 60 pixels, two glances. In the first there are a lawn (21 pixels wide) and a mole somewhere on it. In the second the mole is gone, and the lawn lies up to 12 pixels
  further left or right. A network says for each of the 60 places of the second picture what a blow there is worth, and hits the best one. A blow within 2 pixels of the mole pays 1.
- The boar's childhood: lawns stand still and his own head wobbles, so the whole picture shifts and the mole with it.
- His brother grew up on a boat: the head is still and the lawn slides on its own. The mole stays where he was.
- A third one has met both, one as often as the other, and cannot see which of the two it was.
- The exam is the same for all: the head is still, the lawn slides to and fro by 12 pixels, the mole comes up at one spot whenever the lawn has come to rest, and the blow falls when the lawn is half-way.

It writes the page WhackTheMole.html, where the visitor hits the mole beside the first two networks. moleview.js and moleview.css draw it. After a change to one of
them, run this and build again with lazbuild -B or fpc -B:  fpcres -of res -o moleview.res moleview.rc

Usage: WhackTheMole [seed=1]

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later. Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R moleview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Classes, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  WIDE = 60; HALF = 10; REACH = 8;                     // pixels of the strip; the lawn is 21 pixels wide; how far from its middle he comes up
  FAR_ = 12; NEAR_ = 2; TRAVEL = 12;                   // how far a head wobbles or a lawn slides; a blow so near is a hit; the travel of the lawn in the exam
  LESSONS = 600000; BATCH = 16; GRAIN = 0.1;           // noise in every pixel

type TScene = record Lawn, Mole, Lawn2, Mole2: integer; end;     // where they are in the first and in the second picture

var
  Net: TNNet; Sees, Wish: TNNetVolume;
  Networks: string;                                    // the trained networks for the page, as a JSON list

function Lesson(Slides: double): TScene;               // Slides: how often it is the lawn that moves, and not the head
var Shift: integer;
begin
  repeat Result.Lawn := HALF + Random(WIDE - 2 * HALF); Shift := Random(2 * FAR_ + 1) - FAR_; Result.Lawn2 := Result.Lawn + Shift; until InRange(Result.Lawn2, HALF, WIDE - HALF - 1);
  Result.Mole := Result.Lawn + Random(2 * REACH + 1) - REACH; Result.Mole2 := Result.Mole; if Random >= Slides then Result.Mole2 := Result.Mole + Shift;
end;

procedure Look(const S: TScene);                       // both pictures, one behind the other
var x: integer;
begin
  for x := 0 to 2 * WIDE - 1 do Sees.FData[x] := GRAIN * RandG(0, 1);
  for x := -HALF to HALF do begin Sees.FData[S.Lawn + x] := Sees.FData[S.Lawn + x] + 0.5; Sees.FData[WIDE + S.Lawn2 + x] := Sees.FData[WIDE + S.Lawn2 + x] + 0.5; end;
  for x := -1 to 1 do Sees.FData[S.Mole + x] := Sees.FData[S.Mole + x] + 1;
end;

function Blow(const S: TScene): integer; begin Look(S); Net.Compute(Sees); Result := Net.GetLastLayer().Output.GetClass(); end;

procedure Learn(Seed: integer; Slides: double);
var k, x: integer; S: TScene;
begin
  RandSeed := Seed; Net := TNNet.Create();
  Net.AddLayer([TNNetInput.Create(1, 1, 2 * WIDE), TNNetFullConnectReLU.Create(128), TNNetFullConnectReLU.Create(96), TNNetFullConnectLinear.Create(WIDE)]);
  Net.SetBatchUpdate(true); Net.ClearDeltas();
  for k := 1 to LESSONS do
  begin
    S := Lesson(Slides); Look(S); Net.Compute(Sees);
    for x := 0 to WIDE - 1 do Wish.FData[x] := Ord(Abs(x - S.Mole2) <= NEAR_);     // after the blow he sees where the mole was
    Net.Backpropagate(Wish);
    if k mod BATCH = 0 then begin Net.SetLearningRate(0.004 * Power(0.05, k / LESSONS), 0.9); Net.UpdateWeights(); end;
  end;
end;

// The trained network for the page, with its results. Shift: how far beside the mole it hits in the exam, as a part of the way that the lawn has gone.
function JsonResult(Home, Shift: double; Blows: integer): string;
begin
  Result := Format('{"net":%s,"home":%s,"shift":%s,"blows":%d}', [JsonNet(Net), JsonNumber(Home, 1), JsonNumber(Shift, 4), Blows]);
end;

procedure Show(const Name: string; Seed: integer; Slides: double);
var k, Side, Home, Hits, Apart: integer; S: TScene; b: array[0..1] of integer; Line: string;
begin
  WriteLn(Name); Learn(Seed, Slides); Home := 0; Hits := 0; Apart := 0;
  for k := 1 to 4000 do begin S := Lesson(Slides); if Abs(Blow(S) - S.Mole2) <= NEAR_ then Inc(Home); end;
  for k := 1 to 1000 do
  begin
    S.Mole := 24 + Random(13); S.Mole2 := S.Mole; S.Lawn2 := S.Mole;
    for Side := 0 to 1 do begin S.Lawn := S.Mole + (1 - 2 * Side) * TRAVEL div 2; b[Side] := Blow(S); if Abs(b[Side] - S.Mole) <= NEAR_ then Inc(Hits); end;
    Apart := Apart + b[1] - b[0];
  end;
  WriteLn(Format('  in the life he knows he hits %.1f %% of the moles', [Home / 40]));
  WriteLn(Format('  in the exam he hits %.1f %%; his two blows are %.1f pixels apart, the lawn travels %d', [Hits / 20, Apart / 1000, TRAVEL]));
  S.Mole := 30; S.Mole2 := 30; S.Lawn2 := 30;                          // one mole that never moves, seen through both holes
  for Side := 0 to 1 do
  begin
    S.Lawn := 30 + (1 - 2 * Side) * TRAVEL div 2; Line := StringOfChar('.', WIDE); for k := -HALF to HALF do Line[S.Lawn + k + 1] := '='; Line[31] := 'm'; WriteLn('  ', Line, '   he sees the mole');
    Line := StringOfChar('.', WIDE); for k := -HALF to HALF do Line[31 + k] := '='; Line[EnsureRange(Blow(S), 0, WIDE - 1) + 1] := 'X'; WriteLn('  ', Line, '   he hits');
  end;
  if Slides <> 0.5 then AddItem(Networks, JsonResult(Home / 40, Apart / 1000 / TRAVEL, 2000));          // the page leaves the third one out
  WriteLn; Net.Free;
end;

var Seed: integer = 1; i: integer;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; Sees := TNNetVolume.Create(1, 1, 2 * WIDE); Wish := TNNetVolume.Create(1, 1, WIDE);
  for i := 1 to ParamCount do if Copy(ParamStr(i), 1, 5) = 'seed=' then Seed := StrToInt(Copy(ParamStr(i), 6, 9));
  Show('The boar: lawns stood still, his head wobbled', Seed, 0);
  Show('His brother: his head was still, lawns slid about', Seed, 1);
  Show('A third one, who has met both', Seed, 0.5);
  SavePage('WhackTheMole.html', PageText('Can you hit this mole?', 'moleView', Format('{"world":{"wide":%d,"half":%d,"travel":%d,"near":%d,"grain":%s},"networks":[%s]}',
    [WIDE, HALF, TRAVEL, NEAR_, JsonNumber(GRAIN, 3), Networks]), 'exampleNet'));
  Wish.Free; Sees.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
