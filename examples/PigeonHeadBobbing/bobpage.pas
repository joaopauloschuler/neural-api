unit bobpage;
(*
bobpage: writes PigeonHeadBobbing.html, a page in which the trained neck and the eye walk over a pavement with crumbs.

The page is drawn by bobview.js and bobview.css. After a change to one of them, run this in this folder and build the example again
with lazbuild -B or fpc -B:
  fpcres -of res -o bobview.res bobview.rc

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}

interface

uses neuralnetwork;

type
  // What the test table says about one neck: percent of the crumbs, and bobs a second
  TBobResult = record Found, Bobs: double; end;

// Things: the pictures of the things of the tests, one after the other; every second one is a crumb.
procedure SaveBobPage(Eye, Trained, Untrained: TNNet; const Things: array of single; const Walk, Treadmill, Before: TBobResult);

implementation

{$R bobview.res}

uses examplepage, examplenet;

function JsonResult(const R: TBobResult): string;
begin
  Result := '{"found":' + JsonNumber(R.Found, 4) + ',"bobs":' + JsonNumber(R.Bobs, 3) + '}';
end;

procedure SaveBobPage(Eye, Trained, Untrained: TNNet; const Things: array of single; const Walk, Treadmill, Before: TBobResult);
begin
  SavePage('PigeonHeadBobbing.html', PageText('Why a pigeon bobs its head', 'bobView',
    '{"eye":' + JsonNet(Eye) + ',"trained":' + JsonNet(Trained) + ',"untrained":' + JsonNet(Untrained) + ',"things":' + JsonSingles(Things) +
    ',"walk":' + JsonResult(Walk) + ',"treadmill":' + JsonResult(Treadmill) + ',"before":' + JsonResult(Before) + '}', 'exampleNet'));
end;

end.
