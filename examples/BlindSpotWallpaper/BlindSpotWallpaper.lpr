program BlindSpotWallpaper;
(*
BlindSpotWallpaper: an eye with a hole in it, like the blind spot of ours, and a network that learns to paint over it. Nobody tells it where the
hole is or what the hole hides: from one glance it predicts the next one, in which the hole has moved on. Then a doll puts its head into the hole,
and the network reports wallpaper. At the end it writes the page BlindSpotWallpaper.html, on which the network runs.

Usage: BlindSpotWallpaper [SEED [BATCHES]]       (1 and 3000)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} Classes, SysUtils, Math, FPImage, FPWritePNG, neuralnetwork, neuralvolume, blindspot,
  examplepage, examplenet;   // of ../shared

{$R blindview.res}

const
  TESTS = 50;
  TEST_SEED = 20260001;
  STEPS = 6;
  KINDS: array[TWallKind] of string = ('plain', 'stripes', 'checks', 'dots');

var
  Truth, Glance, Picture: TNNetVolume;

// Mean difference of the colours in the hole, in percent of the range from black to white
function Error(): double;
var x, y, c, i, n: integer;
begin
  Result := 0; n := 0;
  for y := 0 to SIDE - 1 do for x := 0 to SIDE - 1 do if InHole(x, y) then for c := 0 to 2 do
  begin
    i := (y * SIDE + x) * 3 + c;
    Result := Result + Abs(EnsureRange(Picture.FData[i], -1, 1) - Truth.FData[i]);
    Inc(n);
  end;
  Result := Result / n / 2 * 100;
end;

// Without a network: the average colour of everything the eye sees
procedure FillWithAverage();
var x, y, c, n: integer; Sum: double;
begin
  for c := 0 to 2 do
  begin
    Sum := 0; n := 0;
    for y := 0 to SIDE - 1 do for x := 0 to SIDE - 1 do if not InHole(x, y) then begin Sum := Sum + Glance.FData[(y * SIDE + x) * 3 + c]; Inc(n); end;
    for y := 0 to SIDE - 1 do for x := 0 to SIDE - 1 do Picture.FData[(y * SIDE + x) * 3 + c] := Sum / n;
  end;
end;

// The error on new walls of each kind; without an eye that of the average colour. Returns them as a JSON list.
function Test(const Name: string; Eye: TEye): string;
var K: TWallKind; S: TScene; i: integer; E: double; Dice: longint;
begin
  Dice := Random(MaxInt);
  RandSeed := TEST_SEED;
  Result := '';
  Write(Name:24);
  for K := Low(TWallKind) to High(TWallKind) do
  begin
    E := 0;
    for i := 1 to TESTS do
    begin
      S.Wall := RandomWall(K); S.Things := nil;
      Paint(S, 0, 0, Truth); Glance.Copy(Truth); MakeHole(Glance);
      if Eye = nil then FillWithAverage() else Eye.See(Glance, Picture);
      E := E + Error() / TESTS;
    end;
    Write(E:9:2);
    AddItem(Result, JsonNumber(E, 2));
  end;
  Result := '[' + Result + ']';
  WriteLn; Flush(Output);
  RandSeed := Dice;
end;

function DollScene(): TScene;
begin
  Result.Wall.Kind := waStripes; Result.Wall.A := Color(0.3, 0.8, 0.9); Result.Wall.B := Color(-0.1, -0.3, 0.6);
  Result.Wall.Period := 16; Result.Wall.Share := 0.5; Result.Wall.Angle := 0; Result.Wall.U := 0.5; Result.Wall.V := 0;
  Result.Things := nil;
  AddDoll(Result.Things, HOLE_X, HOLE_Y + 6, 11, true, true);
end;

// The right part of the picture as letters, one for 2 x 4 pixels: the two colours of the wall, dark things, the hole
function Row(V: TNNetVolume; y: integer; const Wall: TWall): string;
var x, c: integer; A, B, Grey, Dark: double;
begin
  Result := '';
  for x := 32 to SIDE div 2 - 1 do
  begin
    A := 0; B := 0; Grey := 0; Dark := 0;
    for c := 0 to 2 do
    begin
      A := A + Abs(V.FData[(y * SIDE + 2 * x) * 3 + c] - Wall.A[c]); B := B + Abs(V.FData[(y * SIDE + 2 * x) * 3 + c] - Wall.B[c]);
      Grey := Grey + Abs(V.FData[(y * SIDE + 2 * x) * 3 + c] - NOTHING); Dark := Dark + V.FData[(y * SIDE + 2 * x) * 3 + c];
    end;
    if Grey = 0 then Result := Result + '?' else if A < 0.4 then Result := Result + '.' else if B < 0.4 then Result := Result + '|'
    else if Dark < -1 then Result := Result + '#' else Result := Result + 'o';
  end;
end;

procedure Show(Eye: TEye);
var S: TScene; Image: TFPMemoryImage; Writer: TFPWriterPNG; V: array[0..2] of TNNetVolume; i, x, y, P: integer; C: TFPColor;

  function Level(X: single): word;
  begin
    Result := Round(EnsureRange((X + 1) / 2, 0, 1) * 65535);
  end;

begin
  S := DollScene();
  Paint(S, 0, 0, Truth, 4); Glance.Copy(Truth); MakeHole(Glance); Eye.See(Glance, Picture);
  V[0] := Truth; V[1] := Glance; V[2] := Picture;
  WriteLn; WriteLn('What is there':32, 'What the eye sees':36, 'What the network reports':36);
  for y := 7 to 26 do
  begin
    for i := 0 to 2 do Write(Row(V[i], 4 * y, S.Wall), '    ');
    WriteLn;
  end;
  Image := TFPMemoryImage.Create(3 * SIDE, SIDE);
  C.Alpha := alphaOpaque;
  for i := 0 to 2 do for y := 0 to SIDE - 1 do for x := 0 to SIDE - 1 do
  begin
    P := (y * SIDE + x) * 3;
    C.Red := Level(V[i].FData[P]); C.Green := Level(V[i].FData[P + 1]); C.Blue := Level(V[i].FData[P + 2]);
    Image.Colors[i * SIDE + x, y] := C;
  end;
  Writer := TFPWriterPNG.Create(); Writer.UseAlpha := false;
  Image.SaveToFile('blindspot.png', Writer);
  Writer.Free; Image.Free;
  WriteLn; WriteLn('The three pictures in colour: blindspot.png');
end;

// The network as it is now, with the errors of its test, for the page
function JsonStage(Eye: TEye; Glances: integer; const Errors: string): string;
var i: integer; Layer: TNNetLayer; Layers: string;
begin
  Layers := '';
  for i := 0 to Eye.Net.GetLastLayerIdx() do
  begin
    Layer := Eye.Net.Layers[i];
    if Layer.Neurons.Count > 0 then AddItem(Layers, JsonLayerWeights(Layer, Layer.Neurons[0].Weights.Size));
  end;
  Result := Format('{"glances":%d,"errors":%s,"layers":[%s]}', [Glances, Errors, Layers]);
end;

procedure WritePage(const Stages: string);
begin
  SavePage('BlindSpotWallpaper.html', PageText('The hole that you never see', 'blindView',
    Format('{"side":%d,"patch":%d,"brushes":%d,"tests":%d,"hole":{"x":%s,"y":%s,"rx":%d,"ry":%d},"star":{"x":%s,"y":%s},"stages":[%s]}',
      [SIDE, PATCH, BRUSHES, TESTS, JsonNumber(HOLE_X, 1), JsonNumber(HOLE_Y, 1), HOLE_RX, HOLE_RY, JsonNumber(STAR_X, 1), JsonNumber(STAR_Y, 1), Stages]), 'exampleNet'));
end;

procedure Main();
var Eye: TEye; Seed, Batches, i: integer; K: TWallKind; Start: TDateTime; Stages, Errors: string;
begin
  Seed := StrToIntDef(ParamStr(1), 1);
  Batches := StrToIntDef(ParamStr(2), 3000);
  Start := Now();
  Truth := TNNetVolume.Create(SIDE, SIDE, 3); Glance := TNNetVolume.Create(SIDE, SIDE, 3); Picture := TNNetVolume.Create(SIDE, SIDE, 3);
  RandSeed := Seed;
  Eye := TEye.Create();
  WriteLn('A network with ', Eye.Net.CountWeights(), ' weights, ', Batches * BATCH, ' glances. The error in the hole, in percent, on ', TESTS, ' new walls each:');
  Write('':24); for K := Low(TWallKind) to High(TWallKind) do Write(KINDS[K]:9); WriteLn;
  Test('average colour', nil);
  Stages := JsonStage(Eye, 0, Test('untrained network', Eye));
  for i := 1 to STEPS do
  begin
    Eye.Train(woWalls, (i - 1) * Batches div STEPS, i * Batches div STEPS - 1, Batches);
    Errors := Test(IntToStr(i * Batches div STEPS * BATCH) + ' glances', Eye);
    AddItem(Stages, JsonStage(Eye, i * Batches div STEPS * BATCH, Errors));
  end;
  Show(Eye);
  WriteLn('Time: ', (Now() - Start) * 24 * 60:0:1, ' minutes');
  WritePage(Stages);
  Eye.Free; Truth.Free; Glance.Free; Picture.Free;
end;

begin
  Main();
  Write('Press ENTER to quit'); ReadLn;
end.
