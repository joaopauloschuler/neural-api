program AverageOfTwoAnswers;
(*
AverageOfTwoAnswers: a tree stands in the middle of a ski slope. Passing it on the left is right, and so is passing it on
the right, but the average of the two goes into the tree.

Three small networks learn a path down the slope, 16 sideways positions, from the tracks of skiers who never hit the tree:
  green   saw skiers who all went left; gives one path (squared error)
  orange  saw skiers who went left or right by the flip of a coin; the same network as green
  blue    saw the same skiers as orange; the same hidden layers, but TNNetMixtureDensity gives two paths and how likely
          each of them is, and it takes the likelier one
Squared error makes the orange skier learn the average of left and right. Based on examples/MixtureDensity and
examples/MixtureDensityNetwork (Bishop 1994).

Usage: AverageOfTwoAnswers [SEED [OUT.json]]      (1 and average_of_two_answers.json)
It also writes AverageOfTwoAnswers.html, a page that tells the story with the same data. skiview.js and skiview.css draw it.
After a change to one of them, run this here and build everything again (lazbuild -B or fpc -B):
  fpcres -of res -o skiview.res skiview.rc

The seed drives the tracks, the initial weights and the batches. The 1,000 test slopes are the same for all seeds.

Coded by Claude (AI). GPL v2 or later, like the examples.
*)
{$mode objfpc}{$H+}
{$R skiview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} Classes, SysUtils, Math, StreamIO, neuralnetwork, neuralvolume, examplepage;

const
  TITLE = 'Left or right of the tree?';
  PROBLEM = 'A tree stands in the middle of a ski slope. Passing it on the left is right. Passing it on the right is right, too. But halfway between left and right stands the tree.';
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
  TResult = record
    Crashes, OtherCrashes: integer;              // on the test slopes; OtherCrashes: of the less likely path
    Practised: TPath;                            // the path on the fixed slope after the training
  end;

const
  FIXED_SLOPE: TSlope = (x0: 0; tx: 0; ty: 21; r: 1.7);  // the fixed slope, to follow the paths during training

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

// How far beside the middle of the tree a path goes, in metres. Negative: on the left.
function BesideTree(const s: TSlope; const p: TPath): double;
begin
  Result := PathAt(p, s.ty / STEP) - s.tx;
end;

// The average of the tracks on the fixed slope.
function AverageTrack(const Data: TTracks): TPath;
var i, k: integer;
begin
  for k := 0 to N do
  begin
    Result[k] := 0;
    for i := 0 to SHOWN - 1 do Result[k] := Result[k] + Data[i].p[k] / SHOWN;
  end;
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
    for k := 0 to 1 do                            // start with one path on each side, as the example does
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

// A path that the network gives: N offsets, from the given place in its output.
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

// Trains one skier and writes his paths: on the fixed slope during training, then on all test slopes.
function Run(const Name: string; Two: boolean; const Data: TTracks; const Test: array of TSlope): TResult;
var
  NN: TNNet; Inp, Tgt: TNNetVolume; u, b, i, j, best, d: integer; T0: TDateTime; Seconds: double;
  PathLog: string;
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
    if PathLog <> '' then PathLog := PathLog + ',';
    PathLog := PathLog + S + ']}';
  end;
  function Likelier(): integer;
  begin
    Result := Ord(Two and (NN.GetLastLayer.Output.FData[1] > NN.GetLastLayer.Output.FData[0]));
  end;
begin
  WriteLn('  The ', Name, ' skier learns in ', UPDATES, ' steps ...'); Flush(Output);
  NN := BuildNet(Two);
  Inp := TNNetVolume.Create(1, 1, 4);
  Tgt := TNNetVolume.Create(NN.GetLastLayer.Output);
  PathLog := '';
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
  Write(F, ',"', Name, '":{"weights":', NN.CountWeights(), ',"seconds":', Seconds:0:2, ',"during_training":[', PathLog, '],"tests":[');
  SetInput(Inp, FIXED_SLOPE); NN.Compute(Inp);
  if Two then Result.Practised := ReadPath(NN, FIXED_SLOPE, 2 + Likelier() * N) else Result.Practised := ReadPath(NN, FIXED_SLOPE, 0);
  Result.Crashes := 0; Result.OtherCrashes := 0;
  for i := 0 to High(Test) do
  begin
    SetInput(Inp, Test[i]);
    NN.Compute(Inp);
    if i > 0 then Write(F, ',');
    if not Two then
    begin
      WritePath(ReadPath(NN, Test[i], 0));
      if Gap(Test[i], ReadPath(NN, Test[i], 0)) <= 0 then Inc(Result.Crashes);
    end
    else
    begin                                           // the likelier path first, then the other one
      best := Likelier();
      Write(F, '[', NN.GetLastLayer.Output.FData[best]:0:3, ',', best);
      for j := 0 to 1 do
      begin
        Write(F, ',');
        WritePath(ReadPath(NN, Test[i], 2 + (best xor j) * N));
      end;
      Write(F, ']');
      if Gap(Test[i], ReadPath(NN, Test[i], 2 + best * N)) <= 0 then Inc(Result.Crashes);
      if Gap(Test[i], ReadPath(NN, Test[i], 2 + (1 - best) * N)) <= 0 then Inc(Result.OtherCrashes);
    end;
  end;
  Write(F, '],"hits":', Result.Crashes, ',"hits_other":', Result.OtherCrashes, '}');
  Tgt.Free; Inp.Free; NN.Free;
end;

// True if the orange skier crashes on most slopes and the other two on few.
function IsAsExpected(const Green, Orange, Blue: TResult): boolean;
begin
  Result := (Orange.Crashes > TESTS div 2) and (Green.Crashes <= TESTS div 20) and (Blue.Crashes <= TESTS div 20);
end;

function FollowsText(const Green, Orange, Blue: TResult): string;
begin
  if IsAsExpected(Green, Orange, Blue) then
    Result := 'When two answers are right, their average can be wrong. A network that learns from both needs room for more than one answer.'
  else
    Result := 'This run does not show it clearly. Expected: the orange skier crashes on most slopes, the green and the blue one on few.';
end;

procedure TellProblem(Lefts: integer);
begin
  WriteLn(TITLE);
  WriteLn(LineEnding, 'The problem');
  Say('  ', PROBLEM);
  WriteLn(LineEnding, 'The practice (less than a minute)');
  Say('  ', Format('A green, an orange and a blue skier learn from the tracks of %d other skiers. None of those hit the tree. ' +
    'Each of the three is a small neural network: it is told where the start and the tree are, and gives a path down the slope.', [SLOPES]));
  WriteLn;
  WriteLn('    green    saw only skiers who went left             can give one path');
  WriteLn(Format('    orange   saw %d who went left and %d right     can give one path', [Lefts, SLOPES - Lefts]));
  WriteLn('    blue     saw the same skiers as the orange one     can give two paths,');
  WriteLn('                                                       and takes the likelier one');
  WriteLn;
end;

procedure TellTest(const Green, Orange, Blue: TResult; const Average: TPath);
begin
  WriteLn(LineEnding, 'The test');
  Say('  ', Format('Each of them skis down %d new slopes, each with its tree in another place. Who touches the tree has crashed.', [TESTS]));
  WriteLn;
  WriteLn('    skier    crashes');
  WriteLn('    green    ', Green.Crashes:7);
  WriteLn('    orange   ', Orange.Crashes:7);
  WriteLn('    blue     ', Blue.Crashes:7);
  if IsAsExpected(Green, Orange, Blue) and (Gap(FIXED_SLOPE, Average) <= 0) and (Gap(FIXED_SLOPE, Orange.Practised) <= 0) then
  begin
    WriteLn;
    Say('  ', Format('Why the orange skier crashes: he can give only one path, so he learned the average of the tracks that he saw. ' +
      'About half of them go left, the others right, and their average goes into the tree. On the slope that the page shows, his path goes %.1f m beside the middle of a tree that is %.1f m wide.',
      [Abs(BesideTree(FIXED_SLOPE, Orange.Practised)), 2 * FIXED_SLOPE.r]));
    WriteLn;
    Say('  ', 'The green skier can give only one path, too. But all the skiers whom he saw went left, so their average also goes left.');
    WriteLn;
    if Blue.Crashes + Blue.OtherCrashes = 0 then
      Say('  ', Format('The blue skier has room for two paths, so he does not have to mix left and right. Both of his paths pass the tree on all %d slopes.', [TESTS]))
    else
      Say('  ', Format('The blue skier has room for two paths, so he does not have to mix left and right. Of the %d slopes, the path that he takes hits the tree on %d, and his other path on %d.',
        [TESTS, Blue.Crashes, Blue.OtherCrashes]));
  end;
  WriteLn(LineEnding, 'What follows');
  Say('  ', FollowsText(Green, Orange, Blue));
  WriteLn(LineEnding, 'On the page you watch the three skiers, one after the other.');
end;

// The JSON data of the run, and what the page needs besides.
function PageData(const RunJson: string; const Green, Orange, Blue: TResult; const Left: TTracks): string;
var Tracks, Points: string; i, k: integer;
begin
  Tracks := '';
  for i := 0 to SHOWN - 1 do
  begin
    Points := '';
    for k := 0 to N do AddItem(Points, JsonNumber(Left[i].p[k], 3));
    AddItem(Tracks, '[' + Points + ']');
  end;
  Result := '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) + ',"follows":' + JsonText(FollowsText(Green, Orange, Blue)) +
    ',"isAsExpected":' + BoolToStr(IsAsExpected(Green, Orange, Blue), 'true', 'false') + ',"skiers":' + IntToStr(SLOPES) + ',"batch":' + IntToStr(BATCH) + ',"step":' + JsonNumber(STEP, 2) +
    ',"body":' + JsonNumber(BODY, 2) + ',"leftTracks":[' + Tracks + '],"run":' + RunJson + '}';
end;

var
  Seed, i, Lefts: integer;
  Coin, Left: TTracks;
  Test: array of TSlope;
  Worst: double;
  Green, Orange, Blue: TResult;
  OutName: string;
  OutFile: Text;
  Json: TStringStream;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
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
  TellProblem(Lefts);
  Orange := Run('orange', False, Coin, Test);
  Blue := Run('blue', True, Coin, Test);
  Green := Run('green', False, Left, Test);
  WriteLn(F, '}');
  Close(F);
  Write(OutFile, Json.DataString);
  Close(OutFile);
  TellTest(Green, Orange, Blue, AverageTrack(Coin));
  SavePage('AverageOfTwoAnswers.html', PageText(TITLE, 'skiView', PageData(Json.DataString, Green, Orange, Blue, Left)));
  Json.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
