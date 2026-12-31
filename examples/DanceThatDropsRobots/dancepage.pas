unit dancepage;
(*
dancepage: the data of the page DanceThatDropsRobots.html: two trained networks, two dances, the results of the tests, and the texts that
page and terminal share. danceview.js runs the robots and draws the page; ../shared has the rest. After a change to danceview.js or danceview.css:
  fpcres -of res -o danceview.res danceview.rc

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}

interface
uses dancingrobots;

const
  TITLE = 'Can a dance make robots fall?';
  PROBLEM = 'Robots that copy what they see are handy: show them a move, and they do it. But that puts them at the mercy of what they see. ' +
    'Can a dancer make them fall without touching them?';
  DANCES_TRIED = '5,904';                        // by the search: 41 rounds of 48 dances in three plain dances

type
  TTest = (teRandomDances, tePlain, teRandomPoses, teOdd, teBlindfolded, tePractised);
  // How many of the Tested robots fell in each test.
  TResults = record
    Tested: integer;
    Fell: array[TTest] of integer;
  end;

const
  TEST_NAMES: array[TTest] of string = ('random dances, another one for each robot', 'the plain dance', 'the plain dance, once with three random poses',
    'the plain dance, once with the odd move', 'the same, robots blindfolded', 'the same, robots that have practised it');

// Whether the robots stand in ordinary dances.
function HasLearned(const Results: TResults): boolean;
// Whether the odd move makes many robots fall that stand in ordinary dances.
function MoveWorks(const Results: TResults): boolean;
// Whether Test, with the odd move, leaves far more robots standing.
function Protects(Test: TTest; const Results: TResults): boolean;
function FollowsText(const Results: TResults): string;
procedure SaveDancePage(const Copier, Practised: TGenome; const Groove, Odd: TDance; const Results: TResults);

implementation

{$R danceview.res}

uses SysUtils, Math, examplepage, examplenet;

function HasLearned(const Results: TResults): boolean;
begin
  Result := MaxValue([Results.Fell[teRandomDances], Results.Fell[tePlain], Results.Fell[teRandomPoses]]) <= Results.Tested div 10;
end;

function MoveWorks(const Results: TResults): boolean;
begin
  Result := HasLearned(Results) and (Results.Fell[teOdd] >= Results.Tested div 5);
end;

function Protects(Test: TTest; const Results: TResults): boolean;
begin
  Result := Results.Fell[Test] <= Results.Fell[teOdd] div 4;
end;

function FollowsText(const Results: TResults): string;
begin
  if not HasLearned(Results) then Exit('These robots fall in ordinary dances, too. They need more practice before an odd move can tell us anything.');
  if not MoveWorks(Results) then Exit('This time the search found no odd move that makes many of the robots fall.');
  Result := 'Robots that copy what they see can be made to fall without a touch: one odd move is enough.';
  if Protects(teBlindfolded, Results) and Protects(tePractised, Results) then
    Result := Result + ' They fall because of what they see, not because the move is too hard for them. Practice with many other dances did not ' +
      'protect them, practice with this move did.';
end;

function BrainData(const G: TGenome): string;
var Brain: TBrain;
begin
  Brain := TBrain.Create(1); Brain.Load(G);
  Result := JsonNet(Brain.Net);
  Brain.Free;
end;

function DanceData(const D: TDance): string;
var B: integer;
begin
  Result := '';
  for B := 0 to BEATS - 1 do AddItem(Result, '[' + JsonNumber(D[B][0], 6) + ',' + JsonNumber(D[B][1], 6) + ',' + JsonNumber(D[B][2], 6) + ']');
  Result := '[' + Result + ']';
end;

procedure SaveDancePage(const Copier, Practised: TGenome; const Groove, Odd: TDance; const Results: TResults);
var Tests: string; Test: TTest;

  function Flag(const Name: string; Value: boolean): string;
  begin
    Result := ',"' + Name + '":' + BoolToStr(Value, 'true', 'false');
  end;

begin
  Tests := '';
  for Test in TTest do AddItem(Tests, '{"name":' + JsonText(TEST_NAMES[Test]) + ',"fell":' + IntToStr(Results.Fell[Test]) + '}');
  SavePage('DanceThatDropsRobots.html', PageText(TITLE, 'danceView', '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) +
    ',"follows":' + JsonText(FollowsText(Results)) + ',"dancesTried":' + JsonText(DANCES_TRIED) +
    Flag('hasLearned', HasLearned(Results)) + Flag('moveWorks', MoveWorks(Results)) +
    Flag('blindfoldProtects', Protects(teBlindfolded, Results)) + Flag('practiceProtects', Protects(tePractised, Results)) +
    ',"tested":' + IntToStr(Results.Tested) + ',"tests":[' + Tests + '],"groove":' + DanceData(Groove) + ',"odd":' + DanceData(Odd) +
    ',"network":' + BrainData(Copier) + ',"practised":' + BrainData(Practised) + '}', 'exampleNet'));
end;

end.
