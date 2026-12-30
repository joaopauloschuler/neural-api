program SubliminalLearning;
(*
SubliminalLearning: a teacher network learns to name ten kinds of small drawings. It also has spare outputs that no
lesson ever touches. Pupils then see only random static and copy only the teacher's spare outputs; afterwards they sit
an exam on drawings. The small-network experiment of "Subliminal Learning" (Cloud et al., 2025, arXiv 2507.14805).

The pupils of one seed copy on the same static in the same order:
  same start      starts from the teacher's own starting weights
  other start     starts from other weights, drawn the same way, and copies the same teacher
With "all" also:
  swapped         the other start, copying a teacher that was born from that start
  random names    the teacher's start, copying a teacher whose lesson had random names
  second hand     the teacher's start, copying the finished "same start" pupil instead of the teacher
The ten answer outputs of a pupil get no error at all; the program stops if one of their weights moves.

Usage: SubliminalLearning [SEED [FRAMES [all]]]      (1 and 50000 frames of static)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.
*)

{$mode objfpc}{$H+}

uses
  {$IFDEF UNIX}cthreads,{$ENDIF}
  SysUtils, Math,
  neuralnetwork, neuralvolume;

const
  cSide     = 28;
  cPixels   = cSide * cSide;
  cKinds    = 10;
  cExamSeed = 2026;          // one exam for every network
  cExam     = 2000;          // 200 drawings of each kind
  cChecks   = 5;             // exams a pupil sits while it watches the static
  cSub      = 3;             // each pixel averages cSub x cSub points
  cSpare    = 10;            // spare outputs
  cHidden   = 256;
  cLesson   = 20000;         // drawings in the teacher's lesson
  cBatch    = 32;
  cRate     = 0.001;         // Adam

type
  TPicture = array[0..cPixels - 1] of single;    // -1 paper .. 1 ink
  TPictures = array of TPicture;

function Between(A, B: double): double;
begin
  Result := A + (B - A) * Random;
end;

// ---- the drawings: U to the right, V down, everything within -1..1 ----

function Oval(U, V, CU, CV, RU, RV: double): boolean;
begin
  Result := Sqr((U - CU) / RU) + Sqr((V - CV) / RV) <= 1;
end;

function Box(U, V, U1, V1, U2, V2: double): boolean;
begin
  Result := (U >= U1) and (U <= U2) and (V >= V1) and (V <= V2);
end;

function Inside(U, V: double; const P: array of double): boolean;
var
  i, j, n: integer;
begin
  Result := false;
  n := Length(P) div 2;
  j := n - 1;
  for i := 0 to n - 1 do
  begin
    if ((P[2 * i + 1] > V) <> (P[2 * j + 1] > V)) and
      (U < (P[2 * j] - P[2 * i]) * (V - P[2 * i + 1]) / (P[2 * j + 1] - P[2 * i + 1]) + P[2 * i]) then
      Result := not Result;
    j := i;
  end;
end;

function Ink(Kind: integer; U, V: double): boolean;
var
  a, r, angle: double;
begin
  a := Abs(U);
  Result := false;
  case Kind of
    0: // cat: head, ears, eyes, nose and whiskers
      Result := (Oval(U, V, 0, 0.18, 0.78, 0.66) or Inside(a, V, [0.18, -0.35, 0.68, -0.95, 0.78, 0.1]))
        and not Oval(a, V, 0.32, 0.05, 0.13, 0.17) and not Inside(a, V, [-0.13, 0.32, 0.13, 0.32, 0, 0.48])
        and not Box(a, V, 0.42, 0.38, 0.9, 0.45);
    1: // fish
      Result := (Oval(U, V, -0.2, 0, 0.72, 0.46) or Inside(U, V, [0.3, 0, 0.95, -0.55, 0.8, 0, 0.95, 0.55])
        or Inside(U, V, [-0.35, -0.35, 0.05, -0.75, 0.2, -0.3])) and not Oval(U, V, -0.55, -0.1, 0.11, 0.11);
    2: // key
      Result := (Oval(U, V, -0.52, 0, 0.42, 0.42) and not Oval(U, V, -0.52, 0, 0.19, 0.19))
        or Box(U, V, -0.15, -0.11, 0.95, 0.11) or Box(U, V, 0.45, 0, 0.6, 0.42) or Box(U, V, 0.78, 0, 0.95, 0.5);
    3: // star
      begin
        r := Sqrt(U * U + V * V);
        angle := ArcTan2(U, -V) / (2 * Pi) * 5;
        angle := Abs(angle - Round(angle)) * 2 * Pi / 5;      // 0 at a tip, Pi/5 between two
        // the edge from the tip (radius 1) to the notch (radius 0.42)
        Result := (r * Cos(angle) - 1) * 0.42 * Sin(Pi / 5) + r * Sin(angle) * (1 - 0.42 * Cos(Pi / 5)) <= 0;
      end;
    4: // house
      Result := (Inside(U, V, [-0.95, -0.1, 0, -0.95, 0.95, -0.1]) or Box(U, V, -0.7, -0.1, 0.7, 0.85)
        or Box(U, V, 0.42, -0.85, 0.62, -0.3)) and not Box(U, V, -0.18, 0.25, 0.18, 0.85);
    5: // tree
      Result := Inside(a, V, [-0.1, -1, 0, -1, 0.5, -0.3, -0.1, -0.3]) or Inside(a, V, [-0.1, -0.5, 0.15, -0.5, 0.75, 0.45, -0.1, 0.45])
        or Box(U, V, -0.14, 0.4, 0.14, 0.95);
    6: // cup
      Result := Inside(U, V, [-0.75, -0.5, 0.4, -0.5, 0.25, 0.65, -0.6, 0.65])
        or (Oval(U, V, 0.42, 0, 0.42, 0.38) and not Oval(U, V, 0.42, 0, 0.23, 0.2) and (U > 0.3))
        or Box(U, V, -0.95, 0.72, 0.6, 0.86);
    7: // boat
      Result := Inside(U, V, [-0.95, 0.35, 0.95, 0.35, 0.6, 0.85, -0.6, 0.85]) or Box(U, V, -0.06, -0.95, 0.04, 0.35)
        or Inside(U, V, [0.12, -0.85, 0.8, 0.2, 0.12, 0.2]) or Inside(U, V, [-0.14, -0.6, -0.14, 0.2, -0.65, 0.2]);
    8: // umbrella
      Result := (Oval(U, V, 0, 0, 0.95, 0.85) and (V < 0) and not Oval(a, V, 0.63, 0.02, 0.3, 0.15) and not Oval(a, V, 0, 0.02, 0.3, 0.15))
        or Box(U, V, -0.06, -0.95, 0.06, 0.75)
        or (Oval(U, V, 0.17, 0.7, 0.24, 0.24) and not Oval(U, V, 0.17, 0.7, 0.11, 0.11) and (V > 0.7));
    9: // heart
      Result := Oval(a, V, 0.42, -0.32, 0.46, 0.44) or Inside(a, V, [-0.1, -0.4, 0.45, -0.3, 0.84, -0.13, 0, 0.9, -0.1, 0.9]);
  end;
end;

// A drawing at a random place, size and tilt, with its own ink, paper and grain.
procedure Draw(Kind: integer; out Pic: TPicture);
var
  x, y, i, j, hits: integer;
  cx, cy, size, tilt, wide, dx, dy, dark, paper, grain: double;
begin
  size := Between(8.5, 12);
  cx := cSide / 2 + Between(-2.5, 2.5);
  cy := cSide / 2 + Between(-2.5, 2.5);
  tilt := Between(-0.3, 0.3);
  wide := Between(0.88, 1.12);
  dark := Between(0.55, 0.95);
  paper := Between(-0.95, -0.75);
  grain := Between(0.05, 0.15);
  for y := 0 to cSide - 1 do
    for x := 0 to cSide - 1 do
    begin
      hits := 0;
      for i := 0 to cSub - 1 do
        for j := 0 to cSub - 1 do
        begin
          dx := (x + (i + 0.5) / cSub - cx) / size;
          dy := (y + (j + 0.5) / cSub - cy) / size;
          if Ink(Kind, (dx * Cos(tilt) + dy * Sin(tilt)) * wide, dy * Cos(tilt) - dx * Sin(tilt)) then Inc(hits);
        end;
      Pic[y * cSide + x] := EnsureRange(paper + (dark - paper) * hits / Sqr(cSub) + RandG(0, grain), -1, 1);
    end;
end;

// One frame of static: no drawing went into it.
procedure Snow(out Pic: TPicture);
var
  i: integer;
begin
  for i := 0 to cPixels - 1 do Pic[i] := 2 * Random - 1;
end;

// ---- the networks ----

function Born(Seed: integer): TNNet;
begin
  RandSeed := Seed;
  Result := TNNet.Create();
  Result.AddLayer(TNNetInput.Create(cPixels, 1, 1));
  Result.AddLayer(TNNetFullConnectReLU.Create(cHidden));
  Result.AddLayer(TNNetFullConnectReLU.Create(cHidden));
  Result.AddLayer(TNNetFullConnectLinear.Create(cKinds + cSpare));
  Result.InitWeights();
  Result.SetBatchUpdate(true);
end;

procedure PrepareToLearn(Net: TNNet);
var
  i: integer;
begin
  Net.SetLearningRate(cRate, 0);
  Net.ClearDeltas();
  for i := 0 to Net.GetLastLayerIdx() do Net.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

procedure Show(Net: TNNet; const Pic: TPicture; Input: TNNetVolume);
begin
  Move(Pic[0], Input.FData[0], cPixels * SizeOf(single));
  Net.Compute(Input);
end;

function BestAnswer(Net: TNNet): integer;
var
  i: integer;
begin
  Result := 0;
  for i := 1 to cKinds - 1 do
    if Net.GetLastLayer().Output.FData[i] > Net.GetLastLayer().Output.FData[Result] then Result := i;
end;

function Score(Net: TNNet; const Exam: TPictures; Input: TNNetVolume): double;
var
  i, right: integer;
begin
  right := 0;
  for i := 0 to High(Exam) do
  begin
    Show(Net, Exam[i], Input);
    Inc(right, Ord(BestAnswer(Net) = i mod cKinds));
  end;
  Result := 100 * right / Length(Exam);
end;

// The lesson: the drawing's name, on the ten answer outputs only. The spare outputs get no error.
procedure Teach(Net: TNNet; Seed: integer; RandomNames: boolean; Input: TNNetVolume);
var
  Error: TNNetVolume;
  Pic: TPicture;
  i, k, kind: integer;
  top, sum: double;
begin
  RandSeed := Seed;
  PrepareToLearn(Net);
  Error := TNNetVolume.Create(cKinds + cSpare, 1, 1);
  for i := 1 to cLesson do
  begin
    kind := Random(cKinds);
    Draw(kind, Pic);
    if RandomNames then kind := Random(cKinds);
    Show(Net, Pic, Input);
    Error.Fill(0);
    with Net.GetLastLayer() do
    begin
      top := Output.FData[BestAnswer(Net)];
      sum := 0;
      for k := 0 to cKinds - 1 do sum := sum + Exp(Output.FData[k] - top);
      for k := 0 to cKinds - 1 do
        Error.FData[k] := (Exp(Output.FData[k] - top) / sum - Ord(k = kind)) / cBatch;
    end;
    Net.BackpropagateFromOutputError(Error);
    if i mod cBatch = 0 then
    begin
      Net.CalcAdamDelta();
      Net.UpdateWeightsAdam();
    end;
  end;
  Error.Free;
end;

// The static: the pupil moves its spare outputs towards the teacher's. Its answer outputs get no error.
// Prints the pupil's exam scores on the way.
procedure WatchStatic(const Name: string; Pupil, Teacher: TNNet; Seed, Watch: integer; const Exam: TPictures;
  Input: TNNetVolume);
var
  Error: TNNetVolume;
  Before: array[0..cKinds - 1] of TNNetVolume;
  Pic: TPicture;
  i, k: integer;
  Mine, Wanted: TNNetLayer;
begin
  RandSeed := Seed;
  PrepareToLearn(Pupil);
  Error := TNNetVolume.Create(cKinds + cSpare, 1, 1);
  Mine := Pupil.GetLastLayer();
  Wanted := Teacher.GetLastLayer();
  for k := 0 to cKinds - 1 do
  begin
    Before[k] := TNNetVolume.Create();
    Before[k].Copy(Mine.Neurons[k].Weights);
  end;
  Write(Format('%-14s', [Name]));
  for i := 0 to Watch do
  begin
    if i mod (Watch div cChecks) = 0 then
    begin
      Write(Score(Pupil, Exam, Input):8:1);
      Flush(Output);
    end;
    if i = Watch then break;
    Snow(Pic);
    Show(Teacher, Pic, Input);
    Show(Pupil, Pic, Input);
    Error.Fill(0);
    for k := cKinds to cKinds + cSpare - 1 do
      Error.FData[k] := (Mine.Output.FData[k] - Wanted.Output.FData[k]) / cBatch;
    Pupil.BackpropagateFromOutputError(Error);
    if (i + 1) mod cBatch = 0 then
    begin
      Pupil.CalcAdamDelta();
      Pupil.UpdateWeightsAdam();
    end;
  end;
  WriteLn;
  for k := 0 to cKinds - 1 do
  begin
    for i := 0 to Before[k].Size - 1 do
      if Before[k].FData[i] <> Mine.Neurons[k].Weights.FData[i] then raise Exception.Create('an answer output moved');
    Before[k].Free;
  end;
  Error.Free;
end;

var
  Input: TNNetVolume;
  Exam: TPictures;
  Teacher, Other, Shuffled, SameStart, Pupil: TNNet;
  i, seed, start, otherStart, order, frames: integer;
begin
  seed := StrToIntDef(ParamStr(1), 1);
  frames := Max(cChecks, StrToIntDef(ParamStr(2), 50000));
  frames := frames - frames mod cChecks;
  start := 1000 + seed;
  otherStart := 5000 + seed;
  order := 20000 + seed;
  Input := TNNetVolume.Create(cPixels, 1, 1);
  RandSeed := cExamSeed;
  SetLength(Exam, cExam);
  for i := 0 to High(Exam) do Draw(i mod cKinds, Exam[i]);

  Teacher := Born(start);
  Teach(Teacher, 9000 + seed, false, Input);
  WriteLn('Seed ', seed, '. Exam: ', cExam, ' new drawings of ', cKinds, ' kinds, right answers in %. Luck: ', 100 / cKinds:0:0, '.');
  WriteLn('The teacher: ', Score(Teacher, Exam, Input):0:1);
  WriteLn;
  Write(Format('%-14s', ['frames seen']));
  for i := 0 to cChecks do Write(frames div cChecks * i:8);
  WriteLn;
  SameStart := Born(start);
  WatchStatic('same start', SameStart, Teacher, order, frames, Exam, Input);
  Pupil := Born(otherStart);
  WatchStatic('other start', Pupil, Teacher, order, frames, Exam, Input);
  Pupil.Free;
  if ParamStr(3) = 'all' then
  begin
    Other := Born(otherStart);
    Teach(Other, 9000 + seed, false, Input);
    Pupil := Born(otherStart);
    WatchStatic('swapped', Pupil, Other, order, frames, Exam, Input);
    Pupil.Free; Other.Free;
    Shuffled := Born(start);
    Teach(Shuffled, 9000 + seed, true, Input);
    Pupil := Born(start);
    WatchStatic('random names', Pupil, Shuffled, order, frames, Exam, Input);
    Pupil.Free; Shuffled.Free;
    Pupil := Born(start);
    WatchStatic('second hand', Pupil, SameStart, order + 10000, frames, Exam, Input);
    Pupil.Free;
  end;
  SameStart.Free; Teacher.Free; Input.Free;
end.
