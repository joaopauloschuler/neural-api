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

type
  TSearch = record
    Generation: integer;
    FoundByFirst: double;        // bugs found by the bird that only knows generation 1, mean of all pictures
    Scenes: array[0..PAGE_SCENES - 1] of TScene;
  end;
  TSearches = array of TSearch;
  TFamily = array of TBug;       // one bug of each generation, from 1 on

// FoundByLuck: FoundByFirst among the bugs of LuckFamily, where chance picks who is eaten.
procedure SaveBugPage(const Bark: TSheet; const Searches: TSearches; FoundByLuck: double; const Family, LuckFamily: TFamily; BugsAlive, BugsEaten: integer);

implementation

{$R bugview.res}

uses Classes, SysUtils, FPImage, FPWritePNG, examplepage;

const
  HALF = 2;                      // sheet pixels for one pixel of the page's pictures, in both directions
  ROUNDS = 4;                    // generations to search, at most
  PORTRAITS = 7;                 // bugs of a family, at most

type
  // Writes the difference to the row above (PNG's filter Up), which makes the files smaller. The filters of TFPWriterPNG itself give
  // wrong pictures: they compare with a row that is already filtered.
  TSmallPngWriter = class(TFPWriterPNG)
  private
    FRowAbove: string;
  protected
    function DetermineFilter(Current, Previous: PByteArray; LineLength: longword): byte; override;
    function DoFilter(LineFilter: byte; Index: longword; B: byte): byte; override;
  end;

function TSmallPngWriter.DetermineFilter(Current, Previous: PByteArray; LineLength: longword): byte;
const UP = 2;
var Row: string; i: integer;
begin
  SetString(Row, PChar(Current), LineLength);
  if FRowAbove <> '' then for i := 0 to LineLength - 1 do Current^[i] := (Ord(Row[i + 1]) - Ord(FRowAbove[i + 1])) and 255;
  FRowAbove := Row;
  Result := UP;
end;

// DetermineFilter has already done it.
function TSmallPngWriter.DoFilter(LineFilter: byte; Index: longword; B: byte): byte;
begin
  Result := B;
end;

function JsonPng(Image: TFPCustomImage; HasAlpha: boolean): string;
var Writer: TSmallPngWriter; Stream: TStringStream;
begin
  Writer := TSmallPngWriter.Create(); Stream := TStringStream.Create('');
  Writer.Indexed := False; Writer.WordSized := False; Writer.UseAlpha := HasAlpha;
  Image.SaveToStream(Stream, Writer);
  Result := JsonBytes(Stream.DataString);
  Stream.Free; Writer.Free;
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
  Result := JsonPng(Image, False);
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
  Result := JsonPng(Image, True);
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
  Result := '{"bugs":[' + Bugs + '],"pecks":[' + PecksData(Scene.first) + ',' + PecksData(Scene.bird) + ']}';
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
    AddItem(RoundList, Format('{"generation":%d,"foundByFirst":%s,"scenes":[%s]}', [Searches[n].Generation, JsonNumber(Searches[n].FoundByFirst, 1), SceneList]));
    Shown := n;
  end;
  SavePage('CamouflageEvolution.html', PageText('Camouflage that nobody designed', 'bugView',
    '{"width":' + IntToStr(WIDE) + ',"height":' + IntToStr(TALL) + ',"box":' + IntToStr(BOX) + ',"alive":' + IntToStr(BugsAlive) + ',"eaten":' + IntToStr(BugsEaten) +
    ',"bark":' + BarkData(Bark) + ',"rounds":[' + RoundList + '],"foundByLuck":' + JsonNumber(FoundByLuck, 1) +
    ',"families":[' + FamilyData(Family) + ',' + FamilyData(LuckFamily) + ']}'));
end;

end.
