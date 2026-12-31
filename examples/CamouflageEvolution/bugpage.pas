unit bugpage;
(*
bugpage: the data of the page CamouflageEvolution.html. It holds one bare sheet of bark, and every bug as a picture of its own that the
page lays on the bark, all at half size. bugview.js draws the page; ../shared has the rest. After a change to bugview.js or bugview.css:
  fpcres -of res -o bugview.res bugview.rc

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}

interface
uses bugworld;

const
  PAGE_SCENES = 2;               // pictures of one generation in the page
  TITLE = 'How do bugs get the colours of bark, if nobody paints them?';
  PROBLEM = 'A bright bug on brown bark is soon eaten. But a bug cannot choose its colours, and it cannot see its own back.';
  CHOICE = 'So it is the choice of the bird that makes the camouflage.';

type
  TSearch = record
    Generation: integer;
    FoundByBlue, FoundByGreen: double;     // bugs found by each bird, mean of all pictures
    Scenes: array[0..PAGE_SCENES - 1] of TScene;
  end;
  TSearches = array of TSearch;
  TFamily = array of TBug;       // one bug of each generation, from 1 on

// What happens in this example, for the terminal and for the page.
function Story(BugsAlive, BugsEaten, Generations: integer): string;
// What the run shows about the bugs. FoundByLuck: FoundByBlue where chance picks who is eaten.
function Lesson(const Searches: TSearches; FoundByLuck: double): string;
// The blue bird finds clearly fewer bugs than at the start, and clearly fewer than where chance picks who is eaten.
function IsCamouflaged(const Searches: TSearches; FoundByLuck: double): boolean;
// LuckFamily: bugs of the breeding where chance picks who is eaten.
procedure SaveBugPage(const Bark: TSheet; const Searches: TSearches; FoundByLuck: double; const Family, LuckFamily: TFamily; BugsAlive, BugsEaten: integer);

implementation

{$R bugview.res}

uses SysUtils, FPImage, examplepage, examplepicture;

const
  HALF = 2;                      // sheet pixels for one pixel of the page's pictures, in both directions
  ROUNDS = 4;                    // generations to search, at most
  PORTRAITS = 7;                 // bugs of a family, at most

function Story(BugsAlive, BugsEaten, Generations: integer): string;
begin
  Result := Format('Here %d bugs start with random colours. A green bird eats the %d that it sees best, the others have young, and so on',
    [BugsAlive, BugsEaten]);
  if Generations > 1 then Result := Result + Format(' for %d generations.', [Generations])
  else Result := Result + '. This run stops at generation 1, before the first meal.';
end;

function HasFallen(const Searches: TSearches): boolean;
begin
  Result := Searches[High(Searches)].FoundByBlue <= Searches[0].FoundByBlue - 1;
end;

function IsCamouflaged(const Searches: TSearches; FoundByLuck: double): boolean;
begin
  Result := HasFallen(Searches) and (Searches[High(Searches)].FoundByBlue <= FoundByLuck - 1);
end;

function Lesson(const Searches: TSearches; FoundByLuck: double): string;
begin
  if Length(Searches) = 1 then
    Result := 'This run tested only generation 1, so it cannot show whether the bugs become harder to find.'
  else if IsCamouflaged(Searches, FoundByLuck) then
    Result := 'Nobody chose these colours. The green bird ate the bugs that it saw best, and the others had young like ' +
      'themselves. So the bugs became harder to find.'
  else if HasFallen(Searches) then
    Result := 'In this run the bugs became harder to find, but not clearly harder than where chance picked who is eaten.'
  else
    Result := 'In this run the bugs have not become much harder to find.';
end;

// What the blue bird finds where chance picks who is eaten, and what this shows.
function ControlText(const Searches: TSearches; FoundByLuck: double): string;
begin
  Result := Format('There the blue bird finds %s of %d.', [JsonNumber(FoundByLuck, 1), NINE]);
  if IsCamouflaged(Searches, FoundByLuck) then
    Result := Result + ' ' + CHOICE;
end;

function BarkData(const Bark: TSheet): string;
var Image: TFPMemoryImage; x, y, i, j, k: integer; Sum: array[0..2] of integer;
begin
  Image := TFPMemoryImage.Create(WIDE div HALF, TALL div HALF);
  for y := 0 to Image.Height - 1 do for x := 0 to Image.Width - 1 do
  begin
    FillChar(Sum, SizeOf(Sum), 0);
    for j := 0 to HALF - 1 do for i := 0 to HALF - 1 do for k := 0 to 2 do
      Inc(Sum[k], Bark[((y * HALF + j) * WIDE + x * HALF + i) * 3 + k]);
    for k := 0 to 2 do Sum[k] := Sum[k] * 257 div Sqr(HALF);
    Image.Colors[x, y] := FPColor(Sum[0], Sum[1], Sum[2]);
  end;
  Result := JsonPicture(Image);
  Image.Free;
end;

// The bug with its shadow. Laid over the bark it gives the pixels of PutBug: what hides the bark is the cover and the shadow together.
function BugData(const Bug: TBug; Lean: single): string;
var Stamp: ^TStamp; Image: TFPMemoryImage; x, y, i, j, k: integer; Cover: double; Light: array[0..2] of double; Part: array[0..2] of word;
begin
  New(Stamp); DrawBug(Bug, Lean, Stamp^);
  Image := TFPMemoryImage.Create(2 * BOX div HALF, 2 * BOX div HALF);
  for y := 0 to Image.Height - 1 do for x := 0 to Image.Width - 1 do
  begin
    Cover := 0; FillChar(Light, SizeOf(Light), 0);
    for j := 0 to HALF - 1 do for i := 0 to HALF - 1 do with Stamp^[y * HALF + j - BOX, x * HALF + i - BOX] do
    begin
      Cover := Cover + 1 - (1 - dark) * (1 - alpha);
      for k := 0 to 2 do Light[k] := Light[k] + c[k] * alpha;
    end;
    for k := 0 to 2 do if Cover > 0 then Part[k] := Round(65535 * Light[k] / Cover) else Part[k] := 0;
    Image.Colors[x, y] := FPColor(Part[0], Part[1], Part[2], Round(65535 * Cover / Sqr(HALF)));
  end;
  Result := JsonPicture(Image, True);
  Image.Free; Dispose(Stamp);
end;

function PecksData(const Pecks: TPecks): string;
var i: integer;
begin
  Result := '';
  for i := 0 to High(Pecks) do with Pecks[i] do AddItem(Result, Format('[%d,%d,%d]', [x, y, got]));
  Result := '[' + Result + ']';
end;

function SceneData(const Scene: TScene): string;
var i: integer; Bugs: string;
begin
  Bugs := '';
  for i := 0 to NINE - 1 do with Scene.bugs[i] do AddItem(Bugs, Format('{"x":%d,"y":%d,"picture":%s}', [place.x, place.y, BugData(bug, place.lean)]));
  Result := '{"bugs":[' + Bugs + '],"pecks":[' + PecksData(Scene.blue) + ',' + PecksData(Scene.green) + ']}';
end;

// Item number i of Count items that are spread evenly from First to Last.
function Spread(i, Count, First, Last: integer): integer;
begin
  Result := First + Round(i * (Last - First) / (Count - 1));
end;

function FamilyData(const Family: TFamily): string;
var i, g, Shown: integer; List: string;
begin
  List := ''; Shown := 0;
  for i := 0 to PORTRAITS - 1 do
  begin
    g := Spread(i, PORTRAITS, 1, High(Family));
    if g > Shown then AddItem(List, Format('{"generation":%d,"picture":%s}', [g, BugData(Family[g], 0)]));
    Shown := g;
  end;
  Result := '[' + List + ']';
end;

procedure SaveBugPage(const Bark: TSheet; const Searches: TSearches; FoundByLuck: double; const Family, LuckFamily: TFamily; BugsAlive, BugsEaten: integer);
var i, k, n, Shown: integer; RoundList, SceneList: string;
begin
  RoundList := ''; Shown := -1;
  for i := 0 to ROUNDS - 1 do
  begin
    n := Spread(i, ROUNDS, 0, High(Searches));
    if n = Shown then continue;
    SceneList := '';
    for k := 0 to PAGE_SCENES - 1 do AddItem(SceneList, SceneData(Searches[n].Scenes[k]));
    AddItem(RoundList, Format('{"generation":%d,"foundByBlue":%s,"scenes":[%s]}', [Searches[n].Generation, JsonNumber(Searches[n].FoundByBlue, 1), SceneList]));
    Shown := n;
  end;
  SavePage('CamouflageEvolution.html', PageText(TITLE, 'bugView',
    '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) + ',"story":' + JsonText(Story(BugsAlive, BugsEaten, High(Family))) +
    ',"lesson":' + JsonText(Lesson(Searches, FoundByLuck)) + ',"control":' + JsonText(ControlText(Searches, FoundByLuck)) +
    ',"width":' + IntToStr(WIDE) + ',"height":' + IntToStr(TALL) + ',"box":' + IntToStr(BOX) + ',"alive":' + IntToStr(BugsAlive) + ',"eaten":' + IntToStr(BugsEaten) +
    ',"bark":' + BarkData(Bark) + ',"rounds":[' + RoundList + '],"families":[' + FamilyData(Family) + ',' + FamilyData(LuckFamily) + ']}'));
end;

end.
