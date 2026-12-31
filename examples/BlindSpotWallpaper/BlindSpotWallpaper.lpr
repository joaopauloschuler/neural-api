program BlindSpotWallpaper;
(*
The hole in your eye that you never see

- The problem: each of your eyes has a hole in its picture, the blind spot. If the hole stayed grey, there would be a grey spot on every wall. If it is
  painted over, whatever is in the hole disappears without a warning.
- The network gets the pictures of an eye with such a hole and has to report what is there. Nobody tells it where the hole is.
- How it learns: it gets one picture and has to predict the next one, after a jump of the eye. The hole jumps with the eye, so the next picture often
  shows what the hole had covered.
- The test: new walls of four kinds, and then a doll with its head in the hole.

The page: the program writes BlindSpotWallpaper.html, where the visitor moves the doll, the network runs, and the visitors find the hole in their own eyes.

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
  TITLE = 'The hole in your eye that you never see';
  PROBLEM = 'Each of your eyes has a hole in its picture: the blind spot. If the hole stayed grey, you would see a grey spot on every wall. ' +
    'If it is painted over, whatever is in the hole disappears, and nothing warns you.';
  // The page chooses its sentences with the same limits, all in percent.
  WELL_PAINTED = 8;                              // the wall in the hole is wrong by less than this
  REPAINTED = 5;                                 // outside of the hole the report is wrong by more than this
  FOUND = 70; ELSEWHERE = 10;                    // the hole is found: more than FOUND of it is painted over, and less than ELSEWHERE of the rest
  HEAD_GONE = 5;                                 // less than this of the head is in the report

type
  TErrors = array[TWallKind] of double;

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

// The error on new walls of each kind; without an eye that of the average colour
function Test(const Name: string; Eye: TEye): TErrors;
var K: TWallKind; S: TScene; i: integer; E: double; Dice: longint;
begin
  Dice := Random(MaxInt);
  RandSeed := TEST_SEED;
  Write('  ', Format('%-32s', [Name]));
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
    Result[K] := E;
  end;
  WriteLn; Flush(Output);
  RandSeed := Dice;
end;

function JsonErrors(const Errors: TErrors): string;
var E: double;
begin
  Result := '';
  for E in Errors do AddItem(Result, JsonNumber(E, 2));
  Result := '[' + Result + ']';
end;

function MeanOfPatterns(const Errors: TErrors): double;
begin
  Result := (Errors[waStripes] + Errors[waChecks] + Errors[waDots]) / 3;
end;

procedure SayPainting(const Average, Last: TErrors);
var Mean, MeanAverage: double; Text: string;
begin
  Mean := MeanOfPatterns(Last); MeanAverage := MeanOfPatterns(Average);
  if Mean < MeanAverage / 2 then Text := 'Yes, it continues the pattern across the hole.'
  else if Mean < 0.9 * MeanAverage then Text := 'Only in part.'
  else Text := 'No, it has not learned to continue a pattern.';
  WriteLn('  ', Text);
  WriteLn(Format('  On walls with a pattern it is wrong by %.1f %% on average, one average colour by %.1f %%.', [Mean, MeanAverage]));
end;

function ShareText(Value: double): string;
begin
  if (Value > 0) and (Value < 0.5) then Result := 'less than 1 %' else Result := Format('%.0f %%', [Value]);
end;

// How much of the hole and of the rest the network paints over
procedure SayHole(Eye: TEye);
var Map: TNNetVolume; x, y, P: integer; Share: double; Sum: array[boolean] of double; Count: array[boolean] of integer; Text: string;
begin
  Map := Eye.Distrust();
  FillChar(Sum, SizeOf(Sum), 0); FillChar(Count, SizeOf(Count), 0);
  for y := 0 to SIDE - 1 do for x := 0 to SIDE - 1 do
  begin
    P := (y * SIDE + x) * 3;
    Share := EnsureRange((Map.FData[P] + Map.FData[P + 1] + Map.FData[P + 2]) / 6 + 0.5, 0, 1) * 100;
    Sum[InHole(x, y)] := Sum[InHole(x, y)] + Share; Inc(Count[InHole(x, y)]);
  end;
  Map.Free;
  Sum[true] := Sum[true] / Count[true]; Sum[false] := Sum[false] / Count[false];
  if (Sum[true] > FOUND) and (Sum[false] < ELSEWHERE) then Text := 'Yes.' else Text := 'Not yet.';
  WriteLn(Format('  %s It paints over %s of the hole and %s of the rest of the picture.', [Text, ShareText(Sum[true]), ShareText(Sum[false])]));
  WriteLn('  Before the training it painted over everything.');
end;

function DollScene(): TScene;
begin
  Result.Wall.Kind := waStripes; Result.Wall.A := Color(0.3, 0.8, 0.9); Result.Wall.B := Color(-0.1, -0.3, 0.6);
  Result.Wall.Period := 16; Result.Wall.Share := 0.5; Result.Wall.Angle := 0; Result.Wall.U := 0.5; Result.Wall.V := 0;
  Result.Things := nil;
  AddDoll(Result.Things, HOLE_X, HOLE_Y + 6, 11, true, true);
end;

// Mean difference of the colours at the pixel that begins at number P, from 0 to 2
function Difference(A, B: TNNetVolume; P: integer): double;
begin
  Result := (Abs(A.FData[P] - B.FData[P]) + Abs(A.FData[P + 1] - B.FData[P + 1]) + Abs(A.FData[P + 2] - B.FData[P + 2])) / 3;
end;

// The right part of the picture V as signs, one for 2 x 4 pixels. Without: the same scene without the head.
function Row(V, Without: TNNetVolume; y: integer; const Wall: TWall): string;
const ALIKE = 0.4;
var x, c, P: integer; A, B, Grey: double; Sign: char;
begin
  Result := '';
  for x := 36 to SIDE div 2 - 1 do
  begin
    A := 0; B := 0; Grey := 0; P := (y * SIDE + 2 * x) * 3;
    for c := 0 to 2 do
    begin
      A := A + Abs(V.FData[P + c] - Wall.A[c]); B := B + Abs(V.FData[P + c] - Wall.B[c]); Grey := Grey + Abs(V.FData[P + c] - NOTHING);
    end;
    if Grey = 0 then Sign := '?' else if A < ALIKE then Sign := '.' else if B < ALIKE then Sign := '|'
    else if Difference(V, Truth, P) * 3 >= ALIKE then Sign := '+'
    else if Difference(Truth, Without, P) > 0 then Sign := '@' else Sign := 'o';
    Result := Result + Sign;
  end;
end;

// What became of the head in the hole. Without: the same scene without the head. Returns true if the report shows only wall there.
function SayHead(Without: TNNetVolume): boolean;
var x, y, P: integer; Change, Head, Told, Outside: double;
begin
  Head := 0; Told := 0; Outside := 0;
  for y := 0 to SIDE - 1 do for x := 0 to SIDE - 1 do
  begin
    P := (y * SIDE + x) * 3;
    Change := Difference(Truth, Without, P);
    Head := Head + Change;
    if (Change > 0) and (Difference(Picture, Truth, P) < Min(0.15, Change / 2)) then Told := Told + Change;
    if not InHole(x, y) then Outside := Outside + Difference(Picture, Truth, P) * 50 / (SIDE * SIDE - HOLE_RX * HOLE_RY * Pi);
  end;
  Truth.Copy(Without);
  Result := (Outside <= REPAINTED) and (Told / Head * 100 < HEAD_GONE) and (Error() < WELL_PAINTED);
  if Result then
    Say('  ', 'The head is still there, but the network reports only wall. It cannot do better: with the head and without it, the eye sends the same picture.')
  else if Outside > REPAINTED then
    Say('  ', 'The eye sends nothing of the head. And this network has not learned where the hole is: it also paints over what the eye sees well.')
  else if Told / Head * 100 >= HEAD_GONE then
    Say('  ', 'The eye sends nothing of the head. What looks a little like it in the report is only a guess of the network.')
  else
    Say('  ', 'The head is still there, but the eye sends the same picture with it and without it. This network has not learned to paint this wall well.');
end;

// The doll with its head in the hole, as signs and as a picture file. Returns true if the report shows only wall there.
function ShowDoll(Eye: TEye): boolean;
var S: TScene; Image: TFPMemoryImage; Writer: TFPWriterPNG; Without: TNNetVolume; V: array[0..2] of TNNetVolume; i, x, y, P: integer; C: TFPColor;

  function Level(X: single): word;
  begin
    Result := Round(EnsureRange((X + 1) / 2, 0, 1) * 65535);
  end;

begin
  S := DollScene();
  Paint(S, 0, 0, Truth, 4); Glance.Copy(Truth); MakeHole(Glance); Eye.See(Glance, Picture);
  SetLength(S.Things, 2);                        // coat and collar
  Without := TNNetVolume.Create(SIDE, SIDE, 3);
  Paint(S, 0, 0, Without, 4);
  V[0] := Truth; V[1] := Glance; V[2] := Picture;
  WriteLn('  @  colours of the head of the doll    o  colours of its body    ?  the hole');
  WriteLn('  . and |  the two colours of the wall    +  any other colour');
  WriteLn;
  WriteLn(Format('%-31s%-31s%s', ['What is there', 'What the eye sees', 'What the network reports']));
  for y := 9 to 23 do WriteLn(Row(V[0], Without, 4 * y, S.Wall), '   ', Row(V[1], Without, 4 * y, S.Wall), '   ', Row(V[2], Without, 4 * y, S.Wall));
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
  WriteLn;
  Result := SayHead(Without);
  Without.Free;
  WriteLn('  The three pictures in colour: blindspot.png');
end;

// The network as it is now, with the errors of its test, for the page
function JsonStage(Eye: TEye; Jumps: integer; const Errors: TErrors): string;
var i: integer; Layer: TNNetLayer; Layers: string;
begin
  Layers := '';
  for i := 0 to Eye.Net.GetLastLayerIdx() do
  begin
    Layer := Eye.Net.Layers[i];
    if Layer.Neurons.Count > 0 then AddItem(Layers, JsonLayerWeights(Layer, Layer.Neurons[0].Weights.Size));
  end;
  Result := Format('{"jumps":%d,"errors":%s,"layers":[%s]}', [Jumps, JsonErrors(Errors), Layers]);
end;

procedure WritePage(const Stages: string; const Average: TErrors);
begin
  SavePage('BlindSpotWallpaper.html', PageText(TITLE, 'blindView', '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) + ',' +
    Format('"side":%d,"patch":%d,"brushes":%d,"tests":%d,"hole":{"x":%s,"y":%s,"rx":%d,"ry":%d},"star":{"x":%s,"y":%s},',
      [SIDE, PATCH, BRUSHES, TESTS, JsonNumber(HOLE_X, 1), JsonNumber(HOLE_Y, 1), HOLE_RX, HOLE_RY, JsonNumber(STAR_X, 1), JsonNumber(STAR_Y, 1)]) +
    Format('"limits":{"wellPainted":%d,"repainted":%d,"found":%d,"elsewhere":%d,"headGone":%d},"average":%s,"stages":[%s]}',
      [WELL_PAINTED, REPAINTED, FOUND, ELSEWHERE, HEAD_GONE, JsonErrors(Average), Stages]), 'exampleNet'));
end;

procedure SayStart(Weights, Jumps: integer);
var K: TWallKind;
begin
  WriteLn(TITLE); WriteLn;
  WriteLn('The problem'); Say('  ', PROBLEM); WriteLn;
  WriteLn('The network');
  Say('  ', Format('A small neural network (%d weights) gets the pictures of an eye with such a hole and has to report what is there. ' +
    'Nobody tells it where the hole is.', [Weights]));
  Say('  ', Format('It learns from %d jumps of the eye: it gets one picture and has to predict the next one. The hole jumps with the eye, ' +
    'so the next picture often shows what the hole had covered.', [Jumps]));
  WriteLn;
  WriteLn('Does it paint the wall in the hole correctly?');
  Say('  ', Format('A test on %d new walls of each kind, with nothing in front of them. The numbers say how wrong the colours in the hole are, ' +
    'in percent: 0 is perfect. For comparison, the first line fills the whole hole with one colour, the average of all that the eye sees. ' +
    'The table grows while the network learns.', [TESTS]));
  WriteLn;
  Write('':34); for K := Low(TWallKind) to High(TWallKind) do Write(KINDS[K]:9); WriteLn;
end;

procedure Main();
var Eye: TEye; Seed, Batches, i, Jumps: integer; Start: TDateTime; Stages: string; Average, Errors: TErrors; IsHeadGone: boolean;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Seed := StrToIntDef(ParamStr(1), 1);
  Batches := StrToIntDef(ParamStr(2), 3000);
  Start := Now();
  Truth := TNNetVolume.Create(SIDE, SIDE, 3); Glance := TNNetVolume.Create(SIDE, SIDE, 3); Picture := TNNetVolume.Create(SIDE, SIDE, 3);
  RandSeed := Seed;
  Eye := TEye.Create();
  SayStart(Eye.Net.CountWeights(), Batches * BATCH);
  Average := Test('one average colour, no network', nil);
  Errors := Test('network before the training', Eye);
  Stages := JsonStage(Eye, 0, Errors);
  for i := 1 to STEPS do
  begin
    Eye.Train(woWalls, (i - 1) * Batches div STEPS, i * Batches div STEPS - 1, Batches);
    Jumps := i * Batches div STEPS * BATCH;
    Errors := Test(Format('network after %5d jumps', [Jumps]), Eye);
    AddItem(Stages, JsonStage(Eye, Jumps, Errors));
  end;
  WriteLn('  (A plain wall has only one colour, so there the average colour is always right.)');
  WriteLn;
  SayPainting(Average, Errors);
  WriteLn;
  WriteLn('Does it find the hole?');
  SayHole(Eye);
  WriteLn;
  WriteLn('Now a doll stands in front of a wall, with its head in the hole');
  IsHeadGone := ShowDoll(Eye);
  WriteLn;
  WriteLn('What follows');
  if IsHeadGone then Say('  ', 'A picture can look complete and still have a hole. So it is with your own eye: close the other one, and you still see no hole. ' +
    'How your brain does that is another question. The page helps you to find the hole.')
  else Say('  ', 'What is in the hole is lost, however well the hole is painted over. The page helps you to find the hole in your own eye.');
  WriteLn;
  WriteLn('Time: ', (Now() - Start) * 24 * 60:0:1, ' minutes');
  WritePage(Stages, Average);
  Eye.Free; Truth.Free; Glance.Free; Picture.Free;
end;

begin
  Main();
  Write('Press ENTER to quit'); ReadLn;
end.
