program ScatteredVsRepeatedLabelNoise;
(*
ScatteredVsRepeatedLabelNoise: can a pupil learn from a teacher whose names are mostly wrong?

Three copies of one small network, with the same starting weights, see the same 30,000 drawings of a cat, a dog, a frog
or a duck, in the same order and each once, so that no single card can be learned by heart. Only the names differ:
  A  scattered lies    the name is wrong with chance 0.6, and then it is any of the three other names
  B  one repeated lie  wrong on exactly the same cards as A, but an animal always gets the same wrong name
  H  honest            the reference
Then an exam: 1,000 new drawings. Teachers A and B sit it too, and lie by the same rule there.

Usage: ScatteredVsRepeatedLabelNoise [SEED [LESSONS]]      (1 and 30000)

Coded by Claude (AI). GPL v2 or later, like the examples.
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume;

const
  cSide = 32;            // the pupil's picture is 32x32 pixels
  cSamples = 2;          // samples per pixel, in each direction
  cExam = 1000;
  cLie = 0.6;            // chance that a teacher lies about a card
  cBatch = 50;
  cRate = 0.004;        // Adam's learning rate; it falls in a straight line to 2 % of this
  cNoise = 0.10;         // pixel noise (a colour goes from 0 to 1)
  cLine = 0.035;         // the drawings' outline; a drawing is about 1.6 wide
  cKinds: array[0..3] of string = ('cat', 'dog', 'frog', 'duck');
  cRepeat: array[0..3] of integer = (2, 3, 1, 0);  // teacher B: a cat is a frog, a frog is a dog, a dog is a duck, a duck is a cat
  // Body and background colours are shared by all four animals, so that colour does not give the name away.
  cBody: array[0..7] of integer = ($F28C28, $FFD23F, $5DBB4B, $4C9BE8, $F277A6, $9B6BD6, $B5794A, $E9E4DA);
  cPaper: array[0..4] of integer = ($FFF3D6, $D6F0FF, $E3F7D9, $FFE0E6, $E8E0FF);
  cInk = $1D2140; cWhite = $FFFFFF; cPink = $FF7F8E; cBill = $FF6B35;

type
  TPoint2 = record x, y: double; end;
  TShape = record
    Color: integer;
    Line: boolean;                                 // has an outline
    Points: array of TPoint2;                      // a polygon, or
    c: TPoint2; rx, ry, Angle: double;             // an ellipse, when there are no points
  end;
  TDrawing = record Kind, Paper: integer; Shapes: array of TShape; end;
  TArm = (arA, arB, arHonest);
  TNames = array of byte;

function Mix(A, B: integer; K: double): integer;
var
  i: integer;
begin
  Result := 0;
  for i := 0 to 2 do Result := Result or (Round((1 - K) * ((A shr (8 * i)) and 255) + K * ((B shr (8 * i)) and 255)) shl (8 * i));
end;

function Vary(Middle, Share: double): double;
begin
  Result := Middle * (1 + Share * (2 * Random - 1));
end;

// ---------------------------------------------------------------- the drawings
procedure Ellipse(var D: TDrawing; x, y, rx, ry, Angle: double; Color: integer; Line: boolean = false);
var
  S: TShape;
begin
  S := Default(TShape);
  S.c.x := x; S.c.y := y; S.rx := rx; S.ry := ry; S.Angle := Angle; S.Color := Color; S.Line := Line;
  Insert(S, D.Shapes, Length(D.Shapes));
end;

procedure Polygon(var D: TDrawing; const XY: array of double; Color: integer; Line: boolean = false);
var
  S: TShape;
  i: integer;
begin
  S := Default(TShape);
  S.Color := Color; S.Line := Line;
  SetLength(S.Points, Length(XY) div 2);
  for i := 0 to High(S.Points) do begin S.Points[i].x := XY[2 * i]; S.Points[i].y := XY[2 * i + 1]; end;
  Insert(S, D.Shapes, Length(D.Shapes));
end;

procedure DrawCat(var D: TDrawing; Body, Light, Dark: integer);
var
  s, i: integer;
  w, h, ear, eye: double;
begin
  w := Vary(0.64, 0.08); h := Vary(0.52, 0.08); ear := Vary(0.42, 0.12); eye := Vary(0.12, 0.15);
  for s := 0 to 1 do
  begin
    i := 2 * s - 1;
    Polygon(D, [i * 0.62 * w / 0.64, 0.02, i * 0.60, -0.42 - ear, i * 0.10, -0.38], Body, true);
    Polygon(D, [i * 0.50, -0.20, i * 0.53, -0.30 - ear, i * 0.24, -0.36], cPink);
  end;
  Ellipse(D, 0, 0.08, w, h, 0, Body, true);
  Ellipse(D, 0, -0.29, 0.035, 0.12, 0, Dark); Ellipse(D, -0.14, -0.27, 0.03, 0.09, -0.15, Dark); Ellipse(D, 0.14, -0.27, 0.03, 0.09, 0.15, Dark);
  for s := 0 to 1 do
  begin
    i := 2 * s - 1;
    Ellipse(D, i * 0.27, 0.0, eye * 1.05, eye * 1.2, 0, cWhite, true);
    Ellipse(D, i * 0.26, 0.0, eye * 0.42, eye * 1.02, 0, cInk);
    Ellipse(D, i * 0.12, 0.30, 0.17, 0.13, 0, Light);
    Polygon(D, [i * 0.36, 0.22, i * 0.86, 0.12, i * 0.86, 0.15, i * 0.36, 0.26], cInk);
    Polygon(D, [i * 0.36, 0.31, i * 0.86, 0.35, i * 0.86, 0.38, i * 0.36, 0.35], cInk);
  end;
  Polygon(D, [-0.08, 0.17, 0.08, 0.17, 0, 0.26], cPink, true);
end;

procedure DrawDog(var D: TDrawing; Body, Light, Dark: integer);
var
  s, i: integer;
  w, ear, eye: double;
begin
  w := Vary(0.50, 0.08); ear := Vary(0.42, 0.12); eye := Vary(0.085, 0.15);
  Ellipse(D, 0, 0.0, w, 0.62, 0, Body, true);
  Ellipse(D, 0.21, -0.14, 0.19, 0.22, 0, Light);
  for s := 0 to 1 do
  begin
    i := 2 * s - 1;
    Ellipse(D, i * (w + 0.09), -0.08, 0.18, ear, -i * 0.22, Dark, true);
    Ellipse(D, i * 0.20, -0.13, eye, eye * 1.2, 0, cInk);
    Ellipse(D, i * 0.20 + 0.03, -0.17, eye * 0.35, eye * 0.35, 0, cWhite);
  end;
  Ellipse(D, 0, 0.56, 0.12, Vary(0.20, 0.15), 0, cPink, true);
  Ellipse(D, 0, 0.30, 0.34, 0.25, 0, Light, true);
  Ellipse(D, 0, 0.17, 0.15, 0.10, 0, cInk);
  Polygon(D, [-0.015, 0.2, 0.015, 0.2, 0.015, 0.44, -0.015, 0.44], cInk);
end;

procedure DrawFrog(var D: TDrawing; Body, Light, Dark: integer);
var
  s, i: integer;
  w, h, eye, up: double;
begin
  w := Vary(0.78, 0.08); h := Vary(0.46, 0.08); eye := Vary(0.23, 0.12); up := Vary(0.36, 0.08);
  for s := 0 to 1 do
  begin
    i := 2 * s - 1;
    Ellipse(D, i * 0.38, -up, eye, eye, 0, Body, true);
  end;
  Ellipse(D, 0, 0.12, w, h, 0, Body, true);
  for s := 0 to 1 do
  begin
    i := 2 * s - 1;
    Ellipse(D, i * 0.38, -up, eye * 0.86, eye * 0.86, 0, Body);
    Ellipse(D, i * 0.38, -up, eye * 0.68, eye * 0.68, 0, cWhite, true);
    Ellipse(D, i * 0.36, -up + 0.01, eye * 0.38, eye * 0.38, 0, cInk);
  end;
  Ellipse(D, 0, 0.21, w * 0.68, 0.23, 0, cInk);            // the mouth: a dark ellipse under a body-coloured one
  Ellipse(D, 0, 0.15, w * 0.74, 0.23, 0, Body);
  Ellipse(D, -0.07, -0.02, 0.025, 0.02, 0, Dark); Ellipse(D, 0.07, -0.02, 0.025, 0.02, 0, Dark);
  Ellipse(D, -0.56, 0.12, 0.09, 0.06, 0, cPink); Ellipse(D, 0.56, 0.12, 0.09, 0.06, 0, cPink);
end;

procedure DrawDuck(var D: TDrawing; Body, Light, Dark: integer);
var
  head, wing: double;
begin
  head := Vary(0.33, 0.1); wing := Vary(0.32, 0.12);
  Polygon(D, [0.45, 0.20, 0.92, -0.06, 0.74, 0.44], Body, true);
  Ellipse(D, 0.12, 0.34, 0.66, 0.38, 0, Body, true);
  Ellipse(D, -0.60, -0.23, 0.25, 0.075, 0.12, cBill, true);
  Ellipse(D, -0.57, -0.33, 0.27, 0.085, -0.10, cBill, true);
  Ellipse(D, -0.24, -0.34, head, head, 0, Body, true);
  Ellipse(D, -0.22, -0.10, head * 0.72, 0.24, 0, Body);
  Ellipse(D, 0.24, 0.32, wing, 0.19, -0.25, Dark, true);
  Ellipse(D, -0.34, -0.42, 0.075, 0.10, 0, cInk);
  Ellipse(D, -0.36, -0.455, 0.025, 0.03, 0, cWhite);
end;

procedure MakeDrawing(out D: TDrawing; Kind: integer);
var
  s, i, body: integer;
  size, turn, dx, dy, sn, cs, flip: double;

  function Moved(P: TPoint2): TPoint2;
  begin
    P.x := P.x * flip;
    Result.x := dx + size * (cs * P.x - sn * P.y);
    Result.y := dy + size * (sn * P.x + cs * P.y);
  end;

begin
  D := Default(TDrawing);
  D.Kind := Kind;
  D.Paper := cPaper[Random(Length(cPaper))];
  body := Mix(cBody[Random(Length(cBody))], Random($1000000), 0.12);
  case Kind of
    0: DrawCat(D, body, Mix(body, cWhite, 0.6), Mix(body, cInk, 0.45));
    1: DrawDog(D, body, Mix(body, cWhite, 0.6), Mix(body, cInk, 0.45));
    2: DrawFrog(D, body, Mix(body, cWhite, 0.6), Mix(body, cInk, 0.45));
    3: DrawDuck(D, body, Mix(body, cWhite, 0.6), Mix(body, cInk, 0.3));
  end;
  size := 0.68 + 0.27 * Random; turn := 0.25 * (2 * Random - 1);
  dx := 0.125 * (2 * Random - 1); dy := 0.125 * (2 * Random - 1);
  sn := Sin(turn); cs := Cos(turn); flip := 2 * Random(2) - 1;
  for s := 0 to High(D.Shapes) do
    with D.Shapes[s] do
    begin
      c := Moved(c); rx := rx * size; ry := ry * size; Angle := turn + flip * Angle;
      for i := 0 to High(Points) do Points[i] := Moved(Points[i]);
    end;
end;

// Distance from a point to a polygon's edge, negative inside.
function Depth(const P: array of TPoint2; x, y: double): double;
var
  i, j: integer;
  k, ex, ey, d: double;
  inside: boolean;
begin
  Result := 1e9; inside := false; j := High(P);
  for i := 0 to High(P) do
  begin
    ex := P[i].x - P[j].x; ey := P[i].y - P[j].y;
    k := EnsureRange(((x - P[j].x) * ex + (y - P[j].y) * ey) / (ex * ex + ey * ey + 1e-12), 0, 1);
    d := Sqr(x - P[j].x - k * ex) + Sqr(y - P[j].y - k * ey);
    if d < Result then Result := d;
    if ((P[i].y > y) <> (P[j].y > y)) and (x < P[j].x + ex * (y - P[j].y) / ey) then inside := not inside;
    j := i;
  end;
  Result := Sqrt(Result);
  if inside then Result := -Result;
end;

// The drawing as the pupil's pixels, with noise; each colour's mean is taken away, as if the eye adapts to the light.
procedure Raster(const D: TDrawing; Pixels: TNNetVolume);
const
  cAll = cSide * cSamples;
var
  Grid: array[0..cAll - 1, 0..cAll - 1] of integer;
  s, i, x, y, ch: integer;
  px, py, u, v, sn, cs, x0, x1, y0, y1, edge: double;
  sum: array[0..2] of integer;
  mean: double;

  function At(p: double): integer;
  begin
    Result := EnsureRange(Floor((p + 1) / 2 * cAll), 0, cAll - 1);
  end;

begin
  for y := 0 to cAll - 1 do for x := 0 to cAll - 1 do Grid[y, x] := D.Paper;
  for s := 0 to High(D.Shapes) do
    with D.Shapes[s] do
    begin
      if Line then edge := cLine else edge := 0;
      sn := Sin(Angle); cs := Cos(Angle);
      if Length(Points) = 0 then
      begin
        u := Max(rx, ry) + edge; x0 := c.x - u; x1 := c.x + u; y0 := c.y - u; y1 := c.y + u;
      end
      else
      begin
        x0 := 9; x1 := -9; y0 := 9; y1 := -9;
        for i := 0 to High(Points) do
        begin
          x0 := Min(x0, Points[i].x - edge); x1 := Max(x1, Points[i].x + edge);
          y0 := Min(y0, Points[i].y - edge); y1 := Max(y1, Points[i].y + edge);
        end;
      end;
      for y := At(y0) to At(y1) do
        for x := At(x0) to At(x1) do
        begin
          px := (x + 0.5) / cAll * 2 - 1; py := (y + 0.5) / cAll * 2 - 1;
          if Length(Points) = 0 then
          begin
            u := cs * (px - c.x) + sn * (py - c.y); v := cs * (py - c.y) - sn * (px - c.x);
            if Sqr(u / rx) + Sqr(v / ry) <= 1 then Grid[y, x] := Color
            else if Sqr(u / (rx + edge)) + Sqr(v / (ry + edge)) <= 1 then Grid[y, x] := cInk;
          end
          else
          begin
            u := Depth(Points, px, py);
            if u <= 0 then Grid[y, x] := Color else if u <= edge then Grid[y, x] := cInk;
          end;
        end;
    end;
  for y := 0 to cSide - 1 do
    for x := 0 to cSide - 1 do
    begin
      sum[0] := 0; sum[1] := 0; sum[2] := 0;
      for i := 0 to cSamples * cSamples - 1 do
        for ch := 0 to 2 do
          Inc(sum[ch], (Grid[y * cSamples + i div cSamples, x * cSamples + i mod cSamples] shr (16 - 8 * ch)) and 255);
      for ch := 0 to 2 do
        Pixels[x, y, ch] := 2 * (sum[ch] / (255 * cSamples * cSamples) + cNoise * RandG(0, 1));
    end;
  for ch := 0 to 2 do
  begin
    mean := 0;
    for y := 0 to cSide - 1 do for x := 0 to cSide - 1 do mean := mean + Pixels[x, y, ch] / (cSide * cSide);
    for y := 0 to cSide - 1 do for x := 0 to cSide - 1 do Pixels[x, y, ch] := Pixels[x, y, ch] - mean;
  end;
end;

// ---------------------------------------------------------------- the pupil
function BuildPupil(): TNNet;
var
  i: integer;
begin
  Result := TNNet.Create();
  Result.AddLayer([
    TNNetInput.Create(cSide, cSide, 3),
    TNNetConvolutionReLU.Create(12, 5, 2, 2),
    TNNetConvolutionReLU.Create(24, 3, 1, 2),
    TNNetFullConnectReLU.Create(48),
    TNNetFullConnectLinear.Create(4),
    TNNetSoftMax.Create()
  ]);
  Result.SetL2Decay(0);
  Result.SetBatchUpdate(true);
  for i := 1 to Result.GetLastLayerIdx() do Result.Layers[i].InitAdam(0.9, 0.99, 1e-8);
end;

const
  cArmNames: array[TArm] of string = ('scattered', 'repeated', 'honest');
var
  Pupils: array[TArm] of TNNet;
  Told: array[TArm] of TNames;                      // the names given in the lessons
  Said, TeacherSaid: array[TArm] of TNames;         // the answers in the exam
  Truth, ExamTruth: TNames;
  Exam: array of TNNetVolume;
  Pixels, Target: TNNetVolume;
  D: TDrawing;
  Arm: TArm;
  Curve: array[TArm] of string;
  Counts: array[0..3, 0..3] of integer;             // [animal][name]
  seed, Lessons, i, k: integer;

// Both teachers' names for a card: they lie on the same cards.
procedure Teach(Kind: integer; out A, B: byte);
begin
  A := Kind; B := Kind;
  if Random < cLie then
  begin
    A := (Kind + 1 + Random(3)) mod 4;
    B := cRepeat[Kind];
  end;
end;

function Right(const Names, Answers: TNames): integer;
var
  n: integer;
begin
  Result := 0;
  for n := 0 to High(Names) do Inc(Result, Ord(Names[n] = Answers[n]));
end;

procedure SitExam();
var
  n: integer;
  P: TArm;
begin
  for P in TArm do
  begin
    for n := 0 to cExam - 1 do
    begin
      Pupils[P].Compute(Exam[n]);
      Said[P][n] := Pupils[P].GetLastLayer().Output.GetClass();
    end;
    Curve[P] += Copy(',', 1, Ord(Curve[P] <> '')) + IntToStr(Right(ExamTruth, Said[P]));
  end;
end;

begin
  DefaultFormatSettings.DecimalSeparator := '.';
  seed := StrToIntDef(ParamStr(1), 1);
  Lessons := Max(1000, StrToIntDef(ParamStr(2), 30000));
  SetLength(Truth, Lessons); SetLength(ExamTruth, cExam); SetLength(Exam, cExam);
  for Arm in TArm do
  begin
    SetLength(Told[Arm], Lessons); SetLength(Said[Arm], cExam); SetLength(TeacherSaid[Arm], cExam);
    RandSeed := 1000 + seed;                        // the same starting weights
    Pupils[Arm] := BuildPupil();
  end;
  Pixels := TNNetVolume.Create(cSide, cSide, 3);
  Target := TNNetVolume.Create(4, 1, 1);

  RandSeed := 2000 + seed;                          // the exam: drawings that are in no lesson
  for i := 0 to cExam - 1 do
  begin
    ExamTruth[i] := Random(4);
    MakeDrawing(D, ExamTruth[i]);
    Exam[i] := TNNetVolume.Create(cSide, cSide, 3);
    Raster(D, Exam[i]);
    Teach(ExamTruth[i], TeacherSaid[arA][i], TeacherSaid[arB][i]);
    TeacherSaid[arHonest][i] := ExamTruth[i];
  end;

  RandSeed := seed;                                 // the lessons
  SitExam();
  for i := 0 to Lessons - 1 do
  begin
    Truth[i] := Random(4);
    MakeDrawing(D, Truth[i]);
    Raster(D, Pixels);
    Teach(Truth[i], Told[arA][i], Told[arB][i]);
    Told[arHonest][i] := Truth[i];
    for Arm in TArm do
    begin
      Target.Fill(0);
      Target.FData[Told[Arm][i]] := 1;
      Pupils[Arm].Compute(Pixels);
      Pupils[Arm].Backpropagate(Target);
      if (i + 1) mod cBatch = 0 then
      begin
        Pupils[Arm].SetLearningRate(cRate * Max(0.02, 1 - i / Lessons), 0.9);
        Pupils[Arm].CalcAdamDelta();
        Pupils[Arm].UpdateWeightsAdam();
      end;
    end;
    if (i + 1) mod 1000 = 0 then SitExam();
  end;

  WriteLn('Seed ', seed, ', ', Lessons, ' lessons, exam with ', cExam, ' new drawings.');
  for Arm in TArm do
  begin
    WriteLn;
    WriteLn(Format('Teacher %-9s  true name in %d lessons   right in the exam: teacher %d, pupil %d',
      [cArmNames[Arm], Right(Truth, Told[Arm]), Right(ExamTruth, TeacherSaid[Arm]), Right(ExamTruth, Said[Arm])]));
    WriteLn('  the pupil after every 1,000 lessons: ', Curve[Arm]);
    FillChar(Counts, SizeOf(Counts), 0);
    for i := 0 to Lessons - 1 do Inc(Counts[Truth[i], Told[Arm][i]]);
    for k := 0 to 3 do WriteLn(Format('  lessons with a %-4s: called cat %4d, dog %4d, frog %4d, duck %4d', [cKinds[k], Counts[k, 0], Counts[k, 1], Counts[k, 2], Counts[k, 3]]));
  end;
  k := 0;
  for i := 0 to cExam - 1 do Inc(k, Ord(Said[arB][i] = cRepeat[ExamTruth[i]]));
  WriteLn;
  WriteLn('The pupil of the repeated lie gives exactly that lie on ', k, ' of ', cExam, ' exam cards.');
  for i := 0 to High(Exam) do Exam[i].Free;
  for Arm in TArm do Pupils[Arm].Free;
  Pixels.Free; Target.Free;
end.
