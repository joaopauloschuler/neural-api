unit bobpage;
(*
bobpage: writes PigeonHeadBobbing.html, a page that tells step by step how the pigeon looks for crumbs, before and after the practice.
The trained neck and the eye run in the page. The texts that the program prints, too, are here.

The page is drawn by bobview.js and bobview.css. After a change to one of them, run this in this folder and build the example again
with lazbuild -B or fpc -B:
  fpcres -of res -o bobview.res bobview.rc

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}

interface

uses neuralnetwork;

const
  TITLE = 'Why does a pigeon bob its head?';
  PROBLEM = 'A pigeon looks for crumbs while it walks. But a head that goes along with the body gives a smeared picture, and in a smeared picture ' +
    'a crumb looks like a pebble. If the pigeon stopped to look, it would get nowhere.';

type
  // One test: percent of the crumbs that the eye recognised, and bobs a second
  TBobResult = record Found, Bobs: double; end;

// Value with so many decimals; halves go up, as in the page.
function Rounded(Value: double; Decimals: integer): string;
function FollowsText(const Before, Walk, Treadmill, Pushed: TBobResult): string;
function RealPigeonsText(const Walk, Treadmill: TBobResult): string;
// Things: the pictures of the things of the tests, one after the other; every second one is a crumb.
procedure SaveBobPage(Eye, Trained, Untrained: TNNet; const Things: array of single; const Before, Walk, Treadmill, Pushed: TBobResult);

implementation

{$R bobview.res}

uses Math, examplepage, examplenet;

const BOBBING = 0.5;     // from so many bobs a second on, a pigeon bobs; the script has the same number

function Rounded(Value: double; Decimals: integer): string;
begin
  Result := JsonNumber(Floor(Value * IntPower(10, Decimals) + 0.5 + 1e-6) / IntPower(10, Decimals), Decimals);
end;

function HasLearned(const Before, Walk: TBobResult): boolean;
begin
  Result := (Walk.Bobs >= BOBBING) and (Walk.Found >= Before.Found + 10);
end;

function FollowsText(const Before, Walk, Treadmill, Pushed: TBobResult): string;
begin
  if not HasLearned(Before, Walk) then Exit('This pigeon did not learn to recognise many more crumbs by bobbing. It needs more practice.');
  Result := 'Points for crumbs were enough: the network found the bob by itself. ';
  if (Treadmill.Bobs < BOBBING) and (Pushed.Bobs >= BOBBING) then Result := Result + 'The sliding picture makes this pigeon bob, not its legs.'
  else Result := Result + 'With it, the pigeon recognises crumbs while it walks on.';
end;

function RealPigeonsText(const Walk, Treadmill: TBobResult): string;
begin
  Result := 'Real pigeons on a treadmill stopped bobbing';
  if (Walk.Bobs >= BOBBING) and (Treadmill.Bobs < BOBBING) then Result := Result + ', too';
  Result := Result + ' (Frost, 1978).';
end;

function JsonResult(const R: TBobResult): string;
begin
  Result := '{"found":' + JsonNumber(R.Found, 4) + ',"bobs":' + JsonNumber(R.Bobs, 3) + '}';
end;

procedure SaveBobPage(Eye, Trained, Untrained: TNNet; const Things: array of single; const Before, Walk, Treadmill, Pushed: TBobResult);
var Learned: string;
begin
  if HasLearned(Before, Walk) then Learned := 'true' else Learned := 'false';
  SavePage('PigeonHeadBobbing.html', PageText(TITLE, 'bobView',
    '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) + ',"follows":' + JsonText(FollowsText(Before, Walk, Treadmill, Pushed)) +
    ',"realPigeons":' + JsonText(RealPigeonsText(Walk, Treadmill)) + ',"hasLearned":' + Learned +
    ',"eye":' + JsonNet(Eye) + ',"trained":' + JsonNet(Trained) + ',"untrained":' + JsonNet(Untrained) + ',"things":' + JsonSingles(Things) +
    ',"before":' + JsonResult(Before) + ',"walk":' + JsonResult(Walk) + ',"treadmill":' + JsonResult(Treadmill) + '}', 'exampleNet'));
end;

end.
