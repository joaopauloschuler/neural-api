program StreetThatForgets;
(*
StreetThatForgets: a small network paints a street, one strip of pixels at a time, and sees only the strips on the screen.
Walk away from a house, turn round and walk back: it has to invent the way home too, and another house stands there.

- The street of the rule book: houses, trees, fences, lamps and post boxes in 16 colours, on strips of 20 pixels.
- The network: the 20 strips on the screen in, the next strip out, pixel by pixel from the ground up. Every pixel is drawn
  at random from 16 probabilities (a softmax). The street reads the same both ways, so the way back uses the mirrored screen.
- A second network also gets the strips ahead that it saw in the last 48 steps. It finds the house again, unless the walk
  was longer than its memory.
- At the end the program writes StreetThatForgets.html, a page on which the visitor walks and both networks paint.

Usage: StreetThatForgets [SEED [BATCHES]]      (1 and 10000)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R streetview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} Classes, SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  H = 20;                          // pixels in a strip, the first one stands on the ground
  W = 20;                          // strips on the screen
  HOUSE = 11;                      // strips of a house
  MEMORY = 48;                     // steps for which the second network remembers a strip that left the screen
  NEAR_WALK = MEMORY div 2;        // the longest walk from which it finds back
  FAR_WALK = MEMORY;
  HOMES = 100;

  SKY = 0; WALL = 1; ROOF = 6; GLASS = 10; WHITE = 11; DARK = 12; LEAF = 13; PINE = 14; PINK = 15;
  WALLS = 5; ROOFS = 4; COLORS = 16;
  LETTERS: string[COLORS] = ' ypgcvRBTNo#%*^~';

  BATCH = 24;
  RATE = 0.0015;                   // Adam, falling to 2 % along a cosine
  EMBED = 48;                      // numbers per strip after the first layer
  HIDDEN = 256;
  CONTEXT = 24;                    // numbers the screen passes on to every pixel of the new strip
  BRUSH = 64;                      // units that pick the colour of a pixel
  TEMPERATURE = 0.6;

type
  TStrip = array[0..H - 1] of byte;
  TStrips = array of TStrip;

  TPainter = class
  private
    FNet: TNNet;
    FScreen, FDone, FWant: TNNetVolume;
    FAhead, FFirstBrushLayer: integer;
    procedure Show(Slot: integer; const Strip: TStrip);
    procedure Learn(const s: TStrips);
    function Paint(): TStrip;
  public
    constructor Create(Ahead: integer);      // Ahead: how many remembered strips it can see beyond the screen's edge
    destructor Destroy(); override;
    procedure Train(Batches: integer);
    function Json(): string;                 // for the page
  end;

  // Only the W places on the screen and what the network remembers exist; everything else in Strips is out of its sight.
  TWorld = record
    Strips: TStrips;                         // what was painted last at every place
    LeftAt: array of integer;                // the step at which that place left the screen
    First, Time: integer;                    // the leftmost place on the screen, steps so far
  end;

  THome = record Screen: TStrips; First: integer; end;

var
  Rules: TStringList;                        // every drawing of the rule book, sorted

{ ---- The rule book ---- }

procedure Box(var s: TStrips; x1, x2, y1, y2, Color: integer);
var x, y: integer;
begin
  for x := x1 to x2 do for y := y1 to y2 do s[x][y] := Color;
end;

function Blank(Count: integer): TStrips;
begin
  Result := nil;
  SetLength(Result, Count);                  // zeros: sky
end;

const HOUSES = 2 * 2 * WALLS * ROOFS * ROOFS * 3 * 3 * 3 * 2 * 2;

function DrawHouse(n: integer): TStrips;

  function Digit(Base: integer): integer;
  begin
    Result := n mod Base; n := n div Base;
  end;

var Floors, Door, Walls_, Roof_, DoorColor, Windows, Chimney, Shape, Knob, Sill, f, i, x, y, k, Top: integer;
begin
  Floors := 1 + Digit(2); Door := Digit(2); Walls_ := WALL + Digit(WALLS); Roof_ := ROOF + Digit(ROOFS);
  DoorColor := ROOF + Digit(ROOFS); Windows := Digit(3); Chimney := Digit(3); Shape := Digit(3); Knob := 2 * Digit(2);
  if Digit(2) = 0 then Sill := WHITE else Sill := PINK;
  Result := Blank(HOUSE);
  Top := 6 * Floors + 1;
  Box(Result, 1, HOUSE - 2, 0, Top - 1, Walls_);
  for f := 0 to Floors - 1 do for i := 0 to 1 do
  begin
    x := 2 + 4 * i; y := 6 * f;
    if (f = 0) and (i = Door) then
    begin
      Box(Result, x, x + 2, 0, 4, DoorColor);
      Result[x + Knob][2] := WHITE;
      continue;
    end;
    Box(Result, x, x + 2, y + 2, y + 4, GLASS);
    Box(Result, x, x + 2, y + 1, y + 1, Sill);
    if Windows = 1 then Box(Result, x + 1, x + 1, y + 2, y + 4, WHITE);
    if Windows = 2 then begin Result[x][y + 4] := Walls_; Result[x + 2][y + 4] := Walls_; end;
  end;
  if Chimney > 0 then begin x := IfThen(Chimney = 1, 2, HOUSE - 4); Box(Result, x, x + 1, Top, Top + 5, DARK); end;
  case Shape of
    0: for k := 0 to HOUSE div 2 do Box(Result, k, HOUSE - 1 - k, Top + k, Top + k, Roof_);         // a gable
    1: for k := 0 to 3 do Box(Result, k, HOUSE - 1 - k, Top + k, Top + k, Roof_);                   // a flat top
    2:
      begin                                                                                     // a castle
        Box(Result, 0, HOUSE - 1, Top, Top + 1, Roof_);
        for k := 0 to HOUSE div 2 do Result[2 * k][Top + 2] := Roof_;
      end;
  end;
end;

const THINGS = 8;

function DrawThing(n: integer): TStrips;
var k: integer;
begin
  case n of
    0, 1:
      begin                                                                                     // a tree, with fruit
        Result := Blank(7);
        Box(Result, 3, 3, 0, 3, ROOF + 3);
        Box(Result, 1, 5, 4, 9, LEAF); Box(Result, 0, 6, 5, 8, LEAF);
        if n = 1 then begin Result[1][6] := ROOF; Result[3][8] := ROOF; Result[5][6] := ROOF; Result[3][5] := ROOF; end;
      end;
    2:
      begin                                                                                     // a pine
        Result := Blank(7);
        Box(Result, 3, 3, 0, 1, ROOF + 3);
        Box(Result, 0, 6, 2, 3, PINE); Box(Result, 1, 5, 4, 5, PINE); Box(Result, 2, 4, 6, 8, PINE); Box(Result, 3, 3, 9, 10, PINE);
      end;
    3: begin Result := Blank(5); Box(Result, 0, 4, 0, 1, LEAF); Box(Result, 1, 3, 2, 2, LEAF); end;      // a bush
    4, 5:
      begin                                                                                     // a fence
        Result := Blank(5 + 4 * (n - 4));
        for k := 0 to High(Result) div 2 do Box(Result, 2 * k, 2 * k, 0, 3, WHITE);
        Box(Result, 0, High(Result), 1, 1, WHITE);
      end;
    6: begin Result := Blank(3); Box(Result, 1, 1, 0, 9, DARK); Box(Result, 0, 2, 10, 11, WALL); end;    // a lamp
    else begin Result := Blank(3); Box(Result, 1, 1, 0, 1, DARK); Box(Result, 0, 2, 2, 4, ROOF); end;    // a post box
  end;
end;

// The same street seen from the other side is as likely: no two houses are neighbours, gaps are 1 to 3 strips.
function Street(Count: integer): TStrips;
var n, x, Offset: integer; IsHouse: boolean; s: TStrips;
begin
  Result := Blank(Count + 40);
  n := 0; IsHouse := Random(2) = 0; Offset := Random(12);
  while n < Count + 12 do
  begin
    IsHouse := (not IsHouse) and (Random < 0.65);
    if IsHouse then s := DrawHouse(Random(HOUSES)) else s := DrawThing(Random(THINGS));
    for x := 0 to High(s) do Result[n + x] := s[x];
    n := n + Length(s) + 1 + Random(3);
  end;
  Result := Copy(Result, Offset, Count);
end;

function AsText(const s: TStrips; First, Count: integer): string;
var x, y: integer;
begin
  Result := '';
  for x := First to First + Count - 1 do for y := 0 to H - 1 do Result := Result + LETTERS[s[x][y] + 1];
end;

procedure WriteRuleBook();
var i: integer;
begin
  Rules := TStringList.Create();
  for i := 0 to HOUSES - 1 do Rules.Add(AsText(DrawHouse(i), 0, HOUSE));
  for i := 0 to THINGS - 1 do Rules.Add(AsText(DrawThing(i), 0, Length(DrawThing(i))));
  Rules.UseLocale := false;
  Rules.CaseSensitive := true;
  Rules.Sort();
  Rules.Sorted := true;
end;

function IsLegal(const s: TStrips; First, Count: integer): boolean;
var i: integer;
begin
  Result := Rules.Find(AsText(s, First, Count), i);
end;

function IsSky(const Strip: TStrip): boolean;
var y: integer;
begin
  for y := 0 to H - 1 do if Strip[y] <> SKY then Exit(false);
  Result := true;
end;

{ ---- The network ---- }

constructor TPainter.Create(Ahead: integer);
var i: integer; Context_: TNNetLayer;
begin
  FAhead := Ahead;
  FScreen := TNNetVolume.Create(W + Ahead, 1, H * COLORS);
  FDone := TNNetVolume.Create(H, 1, H * COLORS);
  FWant := TNNetVolume.Create(H, 1, COLORS);
  FNet := TNNet.Create();
  FNet.AddLayer(TNNetInput.Create(W + Ahead, 1, H * COLORS));
  FNet.AddLayer(TNNetInput.Create(H, 1, H * COLORS));                  // row y: the pixels of the new strip below y
  FNet.AddLayerAfter(TNNetPointwiseConvLinear.Create(EMBED), 0);       // every strip becomes a few numbers
  FNet.AddLayer(TNNetFullConnectReLU.Create(HIDDEN));
  FNet.AddLayer(TNNetFullConnectReLU.Create(HIDDEN));
  Context_ := FNet.AddLayer(TNNetFullConnectLinear.Create(H, 1, CONTEXT));
  FNet.AddLayer(TNNetDeepConcat.Create([FNet.Layers[1], Context_]));
  FFirstBrushLayer := FNet.GetLastLayerIdx();
  FNet.AddLayer(TNNetPointwiseConvReLU.Create(BRUSH));
  FNet.AddLayer(TNNetPointwiseConvLinear.Create(COLORS));
  FNet.AddLayer(TNNetPointwiseSoftMax.Create({SkipBackpropDerivative=}1));
  FNet.SetL2Decay(0);
  FNet.SetBatchUpdate(true);
  for i := 0 to FNet.GetLastLayerIdx() do FNet.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

destructor TPainter.Destroy();
begin
  FNet.Free; FScreen.Free; FDone.Free; FWant.Free;
  inherited;
end;

procedure TPainter.Show(Slot: integer; const Strip: TStrip);
var y: integer;
begin
  for y := 0 to H - 1 do FScreen.FData[(Slot * H + y) * COLORS + Strip[y]] := 1;
end;

// s: W strips on the screen, the one to paint and the ones after it. All pixels of the new strip are learned in one pass.
procedure TPainter.Learn(const s: TStrips);
var x, y, Empty: integer;
begin
  FScreen.Fill(0); FDone.Fill(0); FWant.Fill(0);
  if Random(8) = 0 then Empty := Random(W + 1) else Empty := 0;        // at the start of a street the screen is empty
  for x := Empty to W - 1 do Show(x, s[x]);
  for x := 0 to Random(2 * FAhead + 1) - FAhead - 1 do Show(W + x, s[W + x]);   // half of the time it remembers nothing
  for y := 0 to H - 1 do
  begin
    FWant.FData[y * COLORS + s[W][y]] := 1;
    for x := 0 to y - 1 do FDone.FData[(y * H + x) * COLORS + s[W][x]] := 1;
  end;
  FNet.Compute([FScreen, FDone]);
  FNet.Backpropagate(FWant);
end;

procedure TPainter.Train(Batches: integer);
var n, i: integer; s: TStrips;
begin
  for n := 0 to Batches - 1 do
  begin
    if n mod 50 = 0 then s := Street(20000);
    FNet.SetLearningRate(RATE * (0.51 + 0.49 * Cos(Pi * n / Batches)), 0);
    FNet.ClearDeltas();
    for i := 1 to BATCH do Learn(Copy(s, Random(Length(s) - W - FAhead), W + FAhead + 1));
    FNet.MulDeltas(1 / BATCH);
    FNet.CalcAdamDelta();
    FNet.UpdateWeightsAdam();
  end;
end;

// Paints the strip that comes after the ones on the screen.
function TPainter.Paint(): TStrip;
var y, i, c: integer; p: array[0..COLORS - 1] of double; Sum: double; o: TNNetVolume;
begin
  FDone.Fill(0);
  FNet.Compute([FScreen, FDone]);
  o := FNet.GetLastLayer().Output;
  for y := 0 to H - 1 do
  begin
    if y > 0 then for i := FFirstBrushLayer to FNet.GetLastLayerIdx() do FNet.Layers[i].Compute();   // the screen is the same
    Sum := 0;
    for c := 0 to COLORS - 1 do
    begin
      p[c] := Power(Max(1e-12, o.FData[y * COLORS + c]), 1 / TEMPERATURE);
      Sum := Sum + p[c];
    end;
    Sum := Sum * Random; c := 0;
    while (c < COLORS - 1) and (Sum >= p[c]) do begin Sum := Sum - p[c]; Inc(c); end;
    Result[y] := c;
    for i := y + 1 to H - 1 do FNet.Layers[1].Output.FData[(i * H + y) * COLORS + c] := 1;
  end;
end;

// The network as three plain stacks: a strip to its numbers, the screen to the context, a pixel's surroundings to its colours.
function TPainter.Json(): string;

  function Stack(const Name: string; Inputs, FirstLayer: integer; const Copies: array of TNNetLayer): string;
  var Net: TNNet; i: integer;
  begin
    Net := TNNet.Create();
    Net.AddLayer(TNNetInput.Create(Inputs));
    for i := 0 to High(Copies) do Net.AddLayer(Copies[i]).CopyWeights(FNet.Layers[FirstLayer + i]);
    if Name = 'brush' then Net.AddLayer(TNNetSoftMax.Create());
    Result := ',' + JsonText(Name) + ':' + JsonNet(Net, {IsCompact=}true);
    Net.Free;
  end;

begin
  Result := '{"ahead":' + IntToStr(FAhead) +
    Stack('strip', H * COLORS, 2, [TNNetFullConnectLinear.Create(EMBED)]) +
    Stack('screen', (W + FAhead) * EMBED, 3, [TNNetFullConnectReLU.Create(HIDDEN), TNNetFullConnectReLU.Create(HIDDEN), TNNetFullConnectLinear.Create(H * CONTEXT)]) +
    Stack('brush', H * COLORS + CONTEXT, FFirstBrushLayer + 1, [TNNetFullConnectReLU.Create(BRUSH), TNNetFullConnectLinear.Create(COLORS)]) + '}';
end;

{ ---- Walks ---- }

// One step to the right or to the left: a strip comes in at one side, another one leaves at the other.
procedure Step(Painter: TPainter; var v: TWorld; Dir: integer);
var x, New, Known: integer;
begin
  if Dir > 0 then New := v.First + W else New := v.First - 1;
  if New > High(v.Strips) then
  begin
    SetLength(v.Strips, New + 1); SetLength(v.LeftAt, New + 1);
    v.LeftAt[New] := -MEMORY - 1;
  end;
  Painter.FScreen.Fill(0);
  for x := 0 to W - 1 do if New - Dir * (W - x) >= 0 then Painter.Show(x, v.Strips[New - Dir * (W - x)]);
  Known := 0;
  while (Known < Painter.FAhead) and (New + Dir * Known >= 0) and (New + Dir * Known <= High(v.Strips))
    and (v.Time - v.LeftAt[New + Dir * Known] <= MEMORY) do
  begin
    Painter.Show(W + Known, v.Strips[New + Dir * Known]);
    Inc(Known);
  end;
  v.Strips[New] := Painter.Paint();
  Inc(v.First, Dir);
  Inc(v.Time);
  if New - Dir * W >= 0 then v.LeftAt[New - Dir * W] := v.Time;
end;

function Invent(Painter: TPainter; Count: integer): TStrips;
var v: TWorld; i: integer;
begin
  v := Default(TWorld);
  v.First := -W;
  for i := 1 to Count do Step(Painter, v, 1);
  Result := v.Strips;
end;

// Walks from the home's screen to the right and back; the result starts with the screen after the return.
function WalkAndReturn(Painter: TPainter; const Home: THome; Steps: integer): TStrips;
var v: TWorld; i: integer;
begin
  v := Default(TWorld);
  v.Strips := Copy(Home.Screen);
  SetLength(v.LeftAt, W);
  for i := 1 to Steps do Step(Painter, v, 1);
  for i := 1 to Steps do Step(Painter, v, -1);
  Result := v.Strips;
end;

procedure Print(const s: TStrips; Count: integer);
var x, y: integer; Row: string;
begin
  for y := H - 1 downto 0 do
  begin
    Row := '';
    for x := 0 to Count - 1 do Row := Row + LETTERS[s[x][y] + 1];
    if Trim(Row) <> '' then WriteLn('  ', Row);
  end;
  WriteLn('  ', StringOfChar('=', Count));
end;

// Returns the number of walks after which the same house stands there.
function Report(const Name: string; Painter: TPainter; const Home: array of THome; Steps: integer): integer;
var i: integer; Back: TStrips;
begin
  Result := 0;
  for i := 0 to High(Home) do
  begin
    Back := WalkAndReturn(Painter, Home[i], Steps);
    if AsText(Back, Home[i].First, HOUSE) = AsText(Home[i].Screen, Home[i].First, HOUSE) then Inc(Result);
  end;
  WriteLn(Name:36, Steps:4, ' steps out and back: the same house in ', Result:3, ' of ', Length(Home));
  Flush(Output);
end;

procedure WritePage(const Home: THome; const Forgets, Remembers: TPainter; Near, NearMemory, FarMemory: integer);
var Pixels: string; x, y: integer;
begin
  Pixels := '';
  for x := 0 to W - 1 do for y := 0 to H - 1 do Pixels := Pixels + Chr(Home.Screen[x][y]);
  SavePage('StreetThatForgets.html', PageText('A street that forgets what you do not look at', 'streetView',
    Format('{"height":%d,"width":%d,"house":%d,"homeFirst":%d,"colors":%d,"context":%d,"memory":%d,"nearWalk":%d,"farWalk":%d,"houses":%d,"homes":%d',
      [H, W, HOUSE, Home.First, COLORS, CONTEXT, MEMORY, NEAR_WALK, FAR_WALK, HOUSES, HOMES]) +
    Format(',"near":%d,"nearMemory":%d,"farMemory":%d', [Near, NearMemory, FarMemory]) +
    ',"temperature":' + JsonNumber(TEMPERATURE, 2) + ',"home":' + JsonBytes(Pixels) + ',"painters":[' + Forgets.Json() + ',' + Remembers.Json() + ']}', 'exampleNet'));
end;

procedure Main();
var
  Painter, Remembering: TPainter; Near, NearMemory, FarMemory: integer; Home: array[0..HOMES - 1] of THome; s: TStrips; Seed, Batches, x, a, n, Good, Things_: integer;
  Start: TDateTime;
begin
  Seed := StrToIntDef(ParamStr(1), 1);
  Batches := StrToIntDef(ParamStr(2), 10000);
  Start := Now();
  WriteRuleBook();
  RandSeed := Seed;
  WriteLn('A street of the rule book (', HOUSES, ' different houses):');
  Print(Street(110), 110);
  Painter := TPainter.Create(0);
  WriteLn('Training a network with ', Painter.FNet.CountWeights(), ' weights that sees the screen only ...'); Flush(Output);
  Painter.Train(Batches);

  // Its own street, from an empty screen; the homes are houses in it.
  n := 0; Good := 0; Things_ := 0;
  while n < HOMES do
  begin
    s := Invent(Painter, 2000);
    if n = 0 then begin WriteLn('A street of the network:'); Print(Copy(s, 40, 110), 110); end;
    x := W;
    while (x < Length(s) - 2 * W) and (n < HOMES) do
    begin
      while (x < Length(s) - 1) and not (IsSky(s[x - 1]) and not IsSky(s[x])) do Inc(x);
      a := x;
      while (x < Length(s)) and not IsSky(s[x]) do Inc(x);
      if x = Length(s) then break;
      Inc(Things_);
      if not IsLegal(s, a, x - a) then continue;
      Inc(Good);
      if x - a <> HOUSE then continue;
      Home[n].First := (W - HOUSE) div 2;
      Home[n].Screen := Copy(s, a - Home[n].First, W);
      Inc(n);
    end;
  end;
  WriteLn(Good, ' of ', Things_, ' things are drawn exactly by the rules.');
  WriteLn('One home before the walk and after it:');
  s := WalkAndReturn(Painter, Home[0], NEAR_WALK);
  SetLength(s, W + 4 + W);
  for x := 0 to W - 1 do begin s[W + 4 + x] := s[x]; s[x] := Home[0].Screen[x]; end;
  for x := W to W + 3 do FillChar(s[x], SizeOf(TStrip), SKY);
  Print(s, Length(s));
  Report('screen only, house still in view,', Painter, Home, Home[0].First);
  Near := Report('screen only,', Painter, Home, NEAR_WALK);

  Remembering := TPainter.Create(MEMORY div 2);
  WriteLn('Training a network that also remembers ', MEMORY, ' steps ...'); Flush(Output);
  Remembering.Train(Batches);
  NearMemory := Report('with memory,', Remembering, Home, NEAR_WALK);
  FarMemory := Report('with memory,', Remembering, Home, FAR_WALK);
  WriteLn((Now() - Start) * 86400:0:0, ' s');
  WritePage(Home[0], Painter, Remembering, Near, NearMemory, FarMemory);
  Painter.Free;
  Remembering.Free;
  Rules.Free;
end;

begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Main();
  Write('Press ENTER to quit'); ReadLn;
end.
