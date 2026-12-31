program WhackTheMole;
(*
Where was the mole?

A mole shows himself for a moment, then the lawn in the picture moves. If the camera shook, the place to hit has moved, too. If only the grass slid, he is still where he was.
The picture does not tell which. Three networks that are built alike learn where to hit, each in another practice.

- What they see: two pictures, each a row of 60 points. In the first there are a lawn (21 points wide) and a mole somewhere on it. In the second the mole is gone, and the lawn
  lies up to 12 points further left or right. A network says for each of the 60 places of the second picture what a blow there is worth, and hits the best one. A blow within
  2 points of the middle of the mole is a hit.
- The blue network practises with shaking cameras: the mole's place always moves with the lawn.
- The green network practises with sliding lawns: the mole's place never moves.
- The grey network practises with both, one as often as the other, and is not told which one it sees.
- The test on the sliding lawn is the same for all: the mole stays where he is, and the grass slides 6 points to the left or to the right before the blow.

It writes the page WhackTheMole.html, where the visitor hits the mole beside the blue and the green network. moleview.js and moleview.css draw it. After a change to one of
them, run this and build again with lazbuild -B or fpc -B:  fpcres -of res -o moleview.res moleview.rc

Usage: WhackTheMole [seed=1]

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later. Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R moleview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Classes, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  TITLE = 'Where was the mole?';
  PROBLEM = 'A mole shows himself for a moment, then the lawn in the picture moves. Did the camera shake? Then the place to hit has moved, too. ' +
    'Did only the grass slide? Then he is still where you saw him. The picture does not tell which.';
  WIDE = 60; HALF = 10; REACH = 8;                     // points of a picture; the lawn is 21 points wide; how far from its middle he comes up
  FAR_ = 12; NEAR_ = 2; TRAVEL = 12;                   // how far a camera shakes or a lawn slides; a blow so near is a hit; from the left stop of the lawn in the test to the right one
  LESSONS = 600000; BATCH = 16; GRAIN = 0.1;           // noise in every point
  OWN_BLOWS = 4000; PLACES = 1000;                     // the test: blows as in the practice; places of the mole on the sliding lawn, each with a slide to the left and to the right

type
  TScene = record Lawn, Mole, Lawn2, Mole2: integer; end;     // where they are in the first and in the second picture
  TColour = (Blue, Green, Grey);
  // Hits in percent. Shift: how far the blows move along with the grass, as a part of the way that it slid.
  TResult = record Own, Sliding, Shift: double; end;

const
  NAMES: array[TColour] of string = ('blue', 'green', 'grey');
  SLIDING: array[TColour] of double = (0, 1, 0.5);     // how often it is the grass that moves in the practice, and not the camera

var
  Net: TNNet; Sees, Wish: TNNetVolume;
  Results: array[TColour] of TResult;
  Networks: string;                                    // the trained networks for the page, as a JSON list

function Lesson(Slides: double): TScene;               // Slides: how often it is the grass that moves, and not the camera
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
    for x := 0 to WIDE - 1 do Wish.FData[x] := Ord(Abs(x - S.Mole2) <= NEAR_);     // after the blow the network is told where the mole was
    Net.Backpropagate(Wish);
    if k mod BATCH = 0 then begin Net.SetLearningRate(0.004 * Power(0.05, k / LESSONS), 0.9); Net.UpdateWeights(); end;
  end;
end;

function Test(Slides: double): TResult;
var k, Side, Own, Hits, Apart: integer; S: TScene; b: array[0..1] of integer;
begin
  Own := 0; Hits := 0; Apart := 0;
  for k := 1 to OWN_BLOWS do begin S := Lesson(Slides); if Abs(Blow(S) - S.Mole2) <= NEAR_ then Inc(Own); end;
  for k := 1 to PLACES do
  begin
    S.Mole := 24 + Random(13); S.Mole2 := S.Mole; S.Lawn2 := S.Mole;
    for Side := 0 to 1 do begin S.Lawn := S.Mole + (1 - 2 * Side) * TRAVEL div 2; b[Side] := Blow(S); if Abs(b[Side] - S.Mole) <= NEAR_ then Inc(Hits); end;
    Apart := Apart + b[1] - b[0];
  end;
  Result.Own := 100 * Own / OWN_BLOWS; Result.Sliding := 100 * Hits / (2 * PLACES); Result.Shift := Apart / PLACES / TRAVEL;
end;

// ---- the words ----------------------------------------------------------------------------------------------------------------

// True if the blue network is misled by the grass and the green one is not.
function IsAsExpected(): boolean;
begin
  Result := (Results[Blue].Own > 80) and (Results[Green].Own > 80) and (Results[Blue].Sliding < 50) and (Results[Blue].Shift > 0.5) and (Results[Green].Sliding > 80);
end;

function FollowsText(): string;
begin
  if IsAsExpected() then
    Result := 'The pictures do not tell what moved. So each network takes for granted what was always true in its practice, and that is right only where the world is like the practice.'
  else
    Result := Format('On the sliding lawn the blue network hit %.1f %% of the moles and the green network %.1f %%. This run does not show clearly what the practice changes.',
      [Results[Blue].Sliding, Results[Green].Sliding]);
end;

function TestedText(): string;
begin
  Result := Format('In the test after the practice, with moles as in its own practice, the blue network hit %.1f %% and the green network %.1f %%. ' +
    'On the sliding lawn, with %d blows each, the blue network hit %.1f %% and the green network %.1f %%.',
    [Results[Blue].Own, Results[Green].Own, 2 * PLACES, Results[Blue].Sliding, Results[Green].Sliding]);
end;

procedure TellProblem();
begin
  WriteLn(TITLE);
  WriteLn(LineEnding, 'The problem');
  Say('  ', PROBLEM);
  WriteLn(LineEnding, 'The practice (a minute or two)');
  Say('  ', Format('Three small neural networks see two pictures: first the lawn with the mole, then the lawn without him. Each picture is a row of %d points. ' +
    'A network chooses the point to hit. If it is at most %d points beside the middle of the mole, that is a hit. After each blow the network is told where he was.', [WIDE, NEAR_]));
  WriteLn;
  Say('  ', 'The networks are built alike. Only their practice differs:');
  WriteLn('    blue    The camera shakes. The mole''s place always moves with the lawn.');
  WriteLn('    green   Only the grass slides. The mole''s place never moves.');
  WriteLn('    grey    Both, mixed. Nobody tells the network which one it sees.');
  WriteLn;
end;

procedure TellTest();
var c: TColour;
begin
  WriteLn(LineEnding, 'The test');
  Say('  ', Format('Each network gets %d new moles like those of its own practice. Then all get the sliding lawn, with %d blows each: the mole stays where he is, and only the grass slides, by %d points.',
    [OWN_BLOWS, 2 * PLACES, TRAVEL div 2]));
  WriteLn;
  WriteLn('                        moles that the network hit');
  WriteLn('                        as in its practice   on the sliding lawn');
  for c in TColour do WriteLn(Format('    %-17s %14.1f %% %19.1f %%', ['the ' + NAMES[c] + ' network', Results[c].Own, Results[c].Sliding]));
  WriteLn;
  if IsAsExpected() then
  begin
    Say('  ', Format('On the sliding lawn the blue network moves its blow along with the grass, by %.0f %% of the way that the grass slides. It takes the sliding grass for a shaking camera.', [100 * Results[Blue].Shift]));
    WriteLn;
  end;
  Say('  ', 'The grey network cannot know what moved. In a practice like that, nobody can hit more than about 70 % of the moles.');
  if Results[Grey].Sliding > 80 then
    Say('  ', Format('On the sliding lawn it moves its blow by only %.0f %% of the way that the grass slides, and that is near enough to hit.', [100 * Abs(Results[Grey].Shift)]));
  WriteLn(LineEnding, 'What follows');
  Say('  ', FollowsText());
  WriteLn(LineEnding, 'On the page you hit the mole yourself, and then the blue and the green network try it.');
end;

var Seed: integer = 1; i: integer; c: TColour;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; Sees := TNNetVolume.Create(1, 1, 2 * WIDE); Wish := TNNetVolume.Create(1, 1, WIDE);
  for i := 1 to ParamCount do if Copy(ParamStr(i), 1, 5) = 'seed=' then Seed := StrToInt(Copy(ParamStr(i), 6, 9));
  TellProblem();
  for c in TColour do
  begin
    WriteLn(Format('  The %s network practises with %d moles ...', [NAMES[c], LESSONS]));
    Learn(Seed, SLIDING[c]);
    Results[c] := Test(SLIDING[c]);
    if c <> Grey then AddItem(Networks, '{"net":' + JsonNet(Net) + '}');       // the page leaves the grey one out
    Net.Free;
  end;
  TellTest();
  SavePage('WhackTheMole.html', PageText(TITLE, 'moleView', '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) + ',"follows":' + JsonText(FollowsText()) +
    ',"tested":' + JsonText(TestedText()) + Format(',"world":{"wide":%d,"half":%d,"travel":%d,"near":%d,"grain":%s},"networks":[%s]}',
    [WIDE, HALF, TRAVEL, NEAR_, JsonNumber(GRAIN, 3), Networks]), 'exampleNet'));
  Wish.Free; Sees.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
