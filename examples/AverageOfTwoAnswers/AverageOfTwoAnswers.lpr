program AverageOfTwoAnswers;
(*
AverageOfTwoAnswers: skiers dodge one tree, a coin flip picks the side, and small networks learn whole paths from
their tracks. Based on neural-api's examples/MixtureDensity and examples/MixtureDensityNetwork (Bishop 1994).

  one   : MLP trunk -> 16 sideways offsets, squared error (a single answer)
  two   : the same trunk -> TNNetMixtureDensity with 2 components over the 16 offsets (two answers)
  left  : the same network as "one", trained on tracks that all pass left of the tree (control)

Usage: AverageOfTwoAnswers [SEED [OUT.json]]      (1 and average_of_two_answers.json)
It also writes AverageOfTwoAnswers.html, a page that replays the same data. skiview.js and skiview.css draw it. After a
change to one of them, run this here and build everything again (lazbuild -B or fpc -B):
  fpcres -of res -o skiview.res skiview.rc

The seed drives the tracks, the initial weights and the batches. The 1,000 test slopes are the same for all seeds.

Coded by Claude (AI). GPL v2 or later, like the examples.
*)
{$mode objfpc}{$H+}
{$R skiview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} Classes, SysUtils, Math, StreamIO, neuralnetwork, neuralvolume, examplepage;

const
  N = 16;                 // offsets along the slope
  L = 40.0;               // length of a slope, metres
  STEP = L / N;
  BODY = 0.35;            // half the width of a skier, metres
  SLOPES = 4000;          // tracks to learn from: the first SHOWN on one fixed slope, the others one per slope
  SHOWN = 100;            // tracks on the fixed slope; the output file holds them
  TESTS = 1000;
  HIDDEN = 64;
  BATCH = 64;
  UPDATES = 6000;
  RATE = 0.001;           // Adam
  UNIT_X = 3.0;           // metres per network unit, sideways
  SIGMA0 = 0.3;           // initial width of both components, network units
  FINE = 10;              // checks between two points of a path

type
  TSlope = record x0, tx, ty, r: double; end;    // start; tree: sideways, down the slope, radius
  TPath = array[0..N] of double;                 // sideways position every 2.5 m; [0] is the start
  TTrack = record s: TSlope; p: TPath; side: integer; end;
  TTracks = array of TTrack;

const
  FIXED_SLOPE: TSlope = (x0: 0; tx: 0; ty: 21; r: 1.7);  // the fixed slope, to follow the answers during training

var
  F: Text;                // collects the JSON text in memory, for the output file and for the page

function RandomSlope(): TSlope;
begin
  Result.r := 1.2 + 0.8 * Random;
  Result.ty := 17 + 8 * Random;
  Result.tx := -3 + 6 * Random;
  Result.x0 := Result.tx + (2 * Random - 1) * 1.2;  // the tree always stands in the way
end;

// Catmull-Rom curve through the points: the path that is checked and the path that is drawn.
function PathAt(const p: TPath; u: double): double;
var i: integer; a, b, c, d, k: double;
begin
  i := Min(N - 1, Max(0, Floor(u))); k := u - i;
  b := p[i]; c := p[i + 1];
  if i > 0 then a := p[i - 1] else a := 2 * b - c;
  if i < N - 1 then d := p[i + 2] else d := 2 * c - b;
  Result := b + 0.5 * k * (c - a + k * (2 * a - 5 * b + 4 * c - d + k * (3 * (b - c) + d - a)));
end;

// Smallest gap between skier and tree on the whole path; negative: a crash.
function Gap(const s: TSlope; const p: TPath): double;
var i: integer; u: double;
begin
  Result := 1e9;
  for i := 0 to N * FINE do
  begin
    u := i / FINE;
    Result := Min(Result, Sqrt(Sqr(PathAt(p, u) - s.tx) + Sqr(u * STEP - s.ty)));
  end;
  Result := Result - s.r - BODY;
end;

// One simulated skier. Side -1 is left, 1 is right, 0 flips a coin.
function Ski(const s: TSlope; Side: integer): TTrack;
var i: integer; y, pass, width, wave, phase, len, k: double;
begin
  if Side = 0 then if Random < 0.5 then Side := -1 else Side := 1;
  Result.s := s; Result.side := Side;
  pass := s.tx + Side * (s.r + BODY + 0.5 + 1.0 * Random);   // how wide a berth
  width := 12 + 4 * Random;                                  // how early the turn starts
  wave := 0.2 * Random; phase := 2 * Pi * Random; len := 7 + 5 * Random;  // small carving turns
  Result.p[0] := s.x0;
  for i := 1 to N do
  begin
    y := i * STEP;
    k := Abs(y - s.ty) / width;
    if k < 1 then k := 0.5 + 0.5 * Cos(Pi * k * k) else k := 0;   // flat beside the tree
    Result.p[i] := s.x0 + (pass - s.x0) * k + wave * Min(1, i / 4) * Sin(phase + 2 * Pi * y / len);
  end;
  if Gap(s, Result.p) <= 0 then raise Exception.Create('a skier hit the tree');
end;

procedure SetInput(V: TNNetVolume; const s: TSlope);
begin
  V.FData[0] := s.x0 / 4; V.FData[1] := s.tx / 4; V.FData[2] := (s.ty - 21) / 4; V.FData[3] := (s.r - 1.6) / 0.4;
end;

function BuildNet(Two: boolean): TNNet;
var Head: TNNetLayer; k, d, i: integer;
begin
  Result := TNNet.Create();
  Result.AddLayer(TNNetInput.Create(1, 1, 4));
  Result.AddLayer(TNNetFullConnectReLU.Create(HIDDEN));
  Result.AddLayer(TNNetFullConnectReLU.Create(HIDDEN));
  if Two then
  begin
    Head := Result.AddLayer(TNNetFullConnectLinear.Create(1, 1, 2 * (1 + 2 * N)));
    Result.AddLayer(TNNetMixtureDensity.Create(2, N));
    for k := 0 to 1 do                            // spread the two answers, as the example does
      for d := 0 to N - 1 do
      begin
        Head.Neurons[2 + k * N + d].BiasWeight := 2 * k - 1;
        Head.Neurons[2 + 2 * N + k * N + d].BiasWeight := Ln(Exp(SIGMA0) - 1);
      end;
  end
  else Result.AddLayer(TNNetFullConnectLinear.Create(1, 1, N));
  Result.SetL2Decay(0);
  Result.SetBatchUpdate(True);
  Result.SetLearningRate(RATE, 0);
  for i := 0 to Result.GetLastLayerIdx do Result.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

// The network's own path: a head's offsets, from the given place in its output.
function ReadPath(NN: TNNet; const s: TSlope; From: integer): TPath;
var i: integer;
begin
  Result[0] := s.x0;
  for i := 1 to N do Result[i] := s.x0 + UNIT_X * NN.GetLastLayer.Output.FData[From + i - 1];
end;

procedure WritePath(const p: TPath);
var i: integer;
begin
  Write(F, '[');
  for i := 0 to N do begin if i > 0 then Write(F, ','); Write(F, p[i]:0:3); end;
  Write(F, ']');
end;

procedure WriteSlope(const s: TSlope);
begin
  Write(F, '[', s.x0:0:3, ',', s.tx:0:3, ',', s.ty:0:3, ',', s.r:0:3, ']');
end;

// Trains one network and writes its answers: on the fixed slope during training, then on all test slopes.
procedure Run(const Name: string; Two: boolean; const Data: TTracks; const Test: array of TSlope);
var
  NN: TNNet; Inp, Tgt: TNNetVolume; u, b, i, j, best, hits, other, d: integer; T0: TDateTime; Seconds: double;
  AnswerLog: string;
  function Num(x: double): string; begin Str(x:0:3, Result); end;
  procedure Snapshot(At: integer);
  var k: integer; p: TPath; S: string; c: integer;
  begin
    SetInput(Inp, FIXED_SLOPE); NN.Compute(Inp);
    S := '{"update":' + IntToStr(At) + ',"weights":[';
    if Two then S := S + Num(NN.GetLastLayer.Output.FData[0]) + ',' + Num(NN.GetLastLayer.Output.FData[1]) else S := S + '1';
    S := S + '],"paths":[';
    for c := 0 to Ord(Two) do
    begin
      if Two then p := ReadPath(NN, FIXED_SLOPE, 2 + c * N) else p := ReadPath(NN, FIXED_SLOPE, 0);
      if c > 0 then S := S + ',';
      S := S + '[';
      for k := 0 to N do begin if k > 0 then S := S + ','; S := S + Num(p[k]); end;
      S := S + ']';
    end;
    if AnswerLog <> '' then AnswerLog := AnswerLog + ',';
    AnswerLog := AnswerLog + S + ']}';
  end;
begin
  NN := BuildNet(Two);
  Inp := TNNetVolume.Create(1, 1, 4);
  Tgt := TNNetVolume.Create(NN.GetLastLayer.Output);
  AnswerLog := '';
  Snapshot(0);
  T0 := Now();
  for u := 1 to UPDATES do
  begin
    NN.ClearDeltas();
    for b := 1 to BATCH do
    begin
      i := Random(Length(Data));
      SetInput(Inp, Data[i].s);
      NN.Compute(Inp);
      Tgt.Copy(NN.GetLastLayer.Output);             // the mixture head reads the track from the first 16 channels
      for d := 0 to N - 1 do Tgt.FData[d] := (Data[i].p[d + 1] - Data[i].s.x0) / UNIT_X;
      NN.Backpropagate(Tgt);
    end;
    NN.MulDeltas(1 / BATCH);
    NN.CalcAdamDelta();
    NN.UpdateWeightsAdam();
    if (u <= 20) or ((u <= 200) and (u mod 10 = 0)) or (u mod 200 = 0) then Snapshot(u);
  end;
  Seconds := (Now() - T0) * 86400;
  Write(F, ',"', Name, '":{"weights":', NN.CountWeights(), ',"seconds":', Seconds:0:2, ',"during_training":[', AnswerLog, '],"tests":[');
  hits := 0; other := 0;
  for i := 0 to High(Test) do
  begin
    SetInput(Inp, Test[i]);
    NN.Compute(Inp);
    if i > 0 then Write(F, ',');
    if not Two then
    begin
      WritePath(ReadPath(NN, Test[i], 0));
      if Gap(Test[i], ReadPath(NN, Test[i], 0)) <= 0 then Inc(hits);
    end
    else
    begin                                           // the likelier answer first, then the other one
      best := Ord(NN.GetLastLayer.Output.FData[1] > NN.GetLastLayer.Output.FData[0]);
      Write(F, '[', NN.GetLastLayer.Output.FData[best]:0:3, ',', best);
      for j := 0 to 1 do
      begin
        Write(F, ',');
        WritePath(ReadPath(NN, Test[i], 2 + (best xor j) * N));
      end;
      Write(F, ']');
      if Gap(Test[i], ReadPath(NN, Test[i], 2 + best * N)) <= 0 then Inc(hits);
      if Gap(Test[i], ReadPath(NN, Test[i], 2 + (1 - best) * N)) <= 0 then Inc(other);
    end;
  end;
  Write(F, '],"hits":', hits, ',"hits_other":', other, '}');
  WriteLn(Name:6, ' hits ', hits, ' (other answer ', other, ')  ', Seconds:0:1, ' s, ', NN.CountWeights(), ' weights');
  Tgt.Free; Inp.Free; NN.Free;
end;

// The JSON data of the run, and what the page needs besides.
function PageData(const RunJson: string; const Left: TTracks): string;
var Tracks, Points: string; i, k: integer;
begin
  Tracks := '';
  for i := 0 to SHOWN - 1 do
  begin
    Points := '';
    for k := 0 to N do AddItem(Points, JsonNumber(Left[i].p[k], 3));
    AddItem(Tracks, '[' + Points + ']');
  end;
  Result := '{"skiers":' + IntToStr(SLOPES) + ',"batch":' + IntToStr(BATCH) + ',"step":' + JsonNumber(STEP, 2) +
    ',"body":' + JsonNumber(BODY, 2) + ',"leftTracks":[' + Tracks + '],"run":' + RunJson + '}';
end;

var
  Seed, i, Lefts: integer;
  Coin, Left: TTracks;
  Test: array of TSlope;
  Worst: double;
  OutName: string;
  OutFile: Text;
  Json: TStringStream;
begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1);
  if ParamCount >= 2 then OutName := ParamStr(2) else OutName := 'average_of_two_answers.json';
  SetLength(Test, TESTS);
  RandSeed := 777000;
  for i := 0 to TESTS - 1 do Test[i] := RandomSlope();
  RandSeed := 1000 + Seed;
  SetLength(Coin, SLOPES); SetLength(Left, SLOPES);
  Worst := 1e9;
  for i := 0 to SLOPES - 1 do
  begin
    if i < SHOWN then Coin[i] := Ski(FIXED_SLOPE, 0) else Coin[i] := Ski(RandomSlope(), 0);
    Left[i] := Ski(Coin[i].s, -1);
    Worst := Min(Worst, Min(Gap(Coin[i].s, Coin[i].p), Gap(Left[i].s, Left[i].p)));
  end;
  Assign(OutFile, OutName); Rewrite(OutFile);
  Json := TStringStream.Create('');
  AssignStream(F, Json); Rewrite(F);
  Write(F, '{"seed":', Seed, ',"skier_gap":', Worst:0:3, ',"fixed_slope":'); WriteSlope(FIXED_SLOPE);
  Lefts := 0;
  for i := 0 to SLOPES - 1 do if Coin[i].side < 0 then Inc(Lefts);
  Write(F, ',"left_tracks":', Lefts, ',"tracks":[');
  for i := 0 to SHOWN - 1 do begin if i > 0 then Write(F, ','); WritePath(Coin[i].p); end;
  Write(F, '],"slopes":[');
  for i := 0 to TESTS - 1 do begin if i > 0 then Write(F, ','); WriteSlope(Test[i]); end;
  Write(F, ']');
  Write('seed ', Seed, ': ');
  Run('one', False, Coin, Test);
  Run('two', True, Coin, Test);
  Run('left', False, Left, Test);
  WriteLn(F, '}');
  Close(F);
  Write(OutFile, Json.DataString);
  Close(OutFile);
  SavePage('AverageOfTwoAnswers.html', PageText('The average of two right answers', 'skiView', PageData(Json.DataString, Left)));
  Json.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
