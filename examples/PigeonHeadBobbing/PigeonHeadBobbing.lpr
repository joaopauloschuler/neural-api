program PigeonHeadBobbing;
(*
PigeonHeadBobbing: a pigeon looks for crumbs while it walks. A head that goes along with the body gives a smeared picture, and in a
smeared picture a crumb looks like a pebble. If the pigeon stopped to look, it would get nowhere. A network moves the neck and gets a
point for every crumb that the eye recognises. Nobody tells it what to do, and it learns what real pigeons do: the head stands still for
a moment while the body walks on, then it jumps forward. That is the bob.

- The eye adds up light for 25 ms. All blur comes from this sum. A small convolutional network looks at each thing on the ground and
  says how sure it is that this is a crumb, not a pebble. On a sharp picture it is often sure, on a smeared one never.
- The neck: 81 weights. In: where the head is on the neck, how fast the neck moves, how fast the picture slides. Out: a push. A
  second pigeon also feels the rhythm of its legs (113 weights).
- The training: an evolution strategy (Salimans et al. 2017) on walks at 0.1 to 0.6 m/s and on standing birds. The score: crumbs
  recognised, minus pebbles taken for crumbs, minus effort.
- The tests: walking, on a treadmill (the legs walk, the pigeon stays in its place), and pushed along with resting legs.

Writes PigeonHeadBobbing.html, a page that tells this step by step and shows what the eye of the pigeon sees.

Usage: PigeonHeadBobbing [SEED [GENERATIONS]]      (1 and 100)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, neuralthread, examplepage, bobpage;

const
  // Metres and seconds
  TICK = 0.00125; TICKS = 4;            // a step of the mechanics, and how many between two decisions
  SHUTTER = 20;                         // steps in one picture: 25 ms
  PUSH = 15; MUSCLE = 0.015;            // m/s2, and how late the muscle follows
  SPRING = 40; FRICTION = 5;            // the neck without its muscle
  REACH = 0.03;                         // so far the head can go forwards and back
  VIEW = 0.12; PIXEL = 0.0005;          // of ground in a picture, and in a point of it
  PX = 20; PY = 10; SIZE = 10;          // the points round one thing, and of the thing itself
  GRAIN = 0.5;                          // noise in every point; a thing is 1 brighter than the ground
  THINGS = 2048;                        // different ones; odd ones are crumbs. The second half is for the tests
  SURE = 0.9;                           // so sure the eye must be to decide

  HIDDEN = 16; MOST = 113;
  PAIRS = 32; WALKS = 12; STANDS = 4; SECONDS = 3.0;
  SIGMA = 0.1; RATE = 0.08; EFFORT_COST = 0.2;
  PICTURES = 1500000; BATCH = 64;

type
  TNoise = object
    State: QWord;
    procedure Seed(S: QWord);
    function One(): double;
    function Gauss(): double;
  end;
  TGait = (gStand, gWalk, gTreadmill, gPushed);
  TPatch = array[0..PX * PY - 1] of single;
  TThing = record At: double; Look: integer; Verdict: (vOpen, vCrumb, vPebble); end;
  TGenome = array[0..MOST - 1] of single;

  TBird = object
    Gait: TGait;
    Speed, Phase, Wander, Body, BodySpeed, Neck, NeckSpeed, Pull, Slide, Flow, Effort: double;
    Noise: TNoise;
    Ground: array of TThing;
    Last: double;
    Gaze: array[0..SHUTTER - 1] of double;        // where the head was during this exposure
    Light: integer;
    procedure Start(ASeed: QWord; AGait: TGait; ASpeed, Long: double; Test: boolean);
    function Step(Order: double): boolean;        // 5 ms. True: a picture is ready
    function Score(out Crumbs, Found: integer): double;
  end;

  TEye = class
    Net: TNNet;
    Input, Wish: TNNetVolume;
    constructor Create();
    destructor Destroy(); override;
    function Crumb(const P: TPatch): double;
    procedure Learn();
    procedure LookAround(var B: TBird);
  end;

  TNeck = class
    Net: TNNet;
    Input: TNNetVolume;
    Legs: boolean;
    constructor Create(ALegs: boolean; Count: integer);
    destructor Destroy(); override;
    procedure Load(const G: TGenome);
    procedure Look(i: integer; const B: TBird);
  end;

  TTraining = class
    Threads: TNeuralThreadList;
    Necks: array of TNeck;
    Eyes: array of TEye;
    Change: array[0..PAIRS - 1] of TGenome;
    Scores: array[0..2 * PAIRS - 1] of double;
    Best: TGenome;
    Seed, Time: integer;
    constructor Create(ALegs: boolean; ASeed: integer; Eye: TEye);
    destructor Destroy(); override;
    procedure Attempt(Index, ThreadNum: integer);
    procedure Run(Generations: integer);
  end;

var
  Skin: array[0..THINGS - 1, 0..SIZE - 1, 0..SIZE - 1] of single;
  Specks: array[0..1048575] of single;

procedure TNoise.Seed(S: QWord);
var i: integer;
begin
  {$PUSH}{$Q-}{$R-} State := S * QWord($9E3779B97F4A7C15) + 88172645463325252; {$POP}
  for i := 1 to 20 do One();
end;

function TNoise.One(): double;
begin
  {$PUSH}{$Q-}{$R-}
  State := State xor (State shl 13); State := State xor (State shr 7); State := State xor (State shl 17);
  {$POP}
  Result := (State shr 12) / 4503599627370496.0;
end;

function TNoise.Gauss(): double;
begin
  Result := Sqrt(-2 * Ln(1 - One())) * Cos(2 * Pi * One());
end;

// Crumbs have pores, pebbles are smooth. All things of one size send the same amount of light.
procedure MakeThings();
var i, x, y: integer; Dice: TNoise; Wide, High_, Part, Sum, Area: double;
begin
  Dice.Seed(1978);
  for i := 0 to THINGS - 1 do
  begin
    Wide := 3.8 + Dice.One(); High_ := 3.4 + Dice.One(); Sum := 0; Area := 0;
    for y := 0 to SIZE - 1 do for x := 0 to SIZE - 1 do
    begin
      Part := EnsureRange((1 - Hypot((x - 4.5) / Wide, (y - 4.5) / High_)) * Wide + 0.5, 0, 1); Area := Area + Part;
      if Odd(i) then Part := Part * Max(0.1, 1 + 0.45 * Dice.Gauss());
      Skin[i, y, x] := Part; Sum := Sum + Part;
    end;
    for y := 0 to SIZE - 1 do for x := 0 to SIZE - 1 do Skin[i, y, x] := Skin[i, y, x] * Area / Sum;
  end;
  for i := 0 to High(Specks) do Specks[i] := Dice.Gauss();
end;

// The points round one thing, while the head goes along Gaze: the sum of the light of 20 moments, and grain.
procedure Expose(const One: TThing; const Gaze: array of double; var Dice: TNoise; out P: TPatch);
var i, x, y, c, From_: integer; Corner, o: double; Bin: array[-SIZE..PX] of single;
begin
  FillChar(P, SizeOf(P), 0); FillChar(Bin, SizeOf(Bin), 0);
  Corner := Round((One.At - Mean(Gaze)) / PIXEL) - PX / 2;                        // the eye's own grid of points
  for i := 0 to High(Gaze) do                                                     // how long the thing stood where
  begin
    o := (One.At - Gaze[i]) / PIXEL - SIZE / 2 - Corner; c := Floor(o); if (c < -SIZE) or (c >= PX) then continue;
    Bin[c] := Bin[c] + (1 - o + c) / Length(Gaze); Bin[c + 1] := Bin[c + 1] + (o - c) / Length(Gaze);
  end;
  for c := -SIZE + 1 to PX - 1 do if Bin[c] > 0 then for y := 0 to SIZE - 1 do
    for x := Max(0, c) to Min(PX, c + SIZE) - 1 do P[y * PX + x] := P[y * PX + x] + Bin[c] * Skin[One.Look, y, x - c];
  From_ := Trunc(Dice.One() * (Length(Specks) - Length(P)));                      // a new piece of a long list of chance numbers
  for i := 0 to High(P) do P[i] := P[i] + GRAIN * Specks[From_ + i];
end;

// ---- the bird ----------------------------------------------------------------------------------------------------------------

procedure TBird.Start(ASeed: QWord; AGait: TGait; ASpeed, Long: double; Test: boolean);
var x: double; n: integer;
begin
  Noise.Seed(ASeed); Gait := AGait; Speed := ASpeed;
  Phase := Noise.One(); Wander := 0; Body := 0; Neck := 0.01 * (2 * Noise.One() - 1); NeckSpeed := 0; Pull := 0; Light := 0; Effort := 0;
  BodySpeed := Speed * Ord(Gait in [gWalk, gPushed]); Slide := BodySpeed; Flow := BodySpeed; Last := 0.03 + BodySpeed * Long;
  SetLength(Ground, Ceil(Last / 0.022) + 4); x := -0.03 + 0.03 * Noise.One(); n := 0;
  while x < Last do
  begin
    Ground[n].At := x; Ground[n].Look := Trunc(Noise.One() * THINGS / 2) + THINGS div 2 * Ord(Test); Ground[n].Verdict := vOpen;
    Inc(n); x := x + 0.022 + 0.02 * Noise.One();
  end;
  SetLength(Ground, n);
end;

function TBird.Step(Order: double): boolean;
var i: integer; Before, Kick: double;
begin
  Result := False; Effort := Effort + Sqr(Order); Kick := 0.03 * Noise.Gauss();
  if Gait in [gWalk, gPushed] then Wander := Wander * (1 - TICK * TICKS / 0.3) + 0.05 * Speed * Sqrt(2 * TICK * TICKS / 0.3) * Noise.Gauss();
  for i := 1 to TICKS do
  begin
    Before := BodySpeed; BodySpeed := Ord(Gait in [gWalk, gPushed]) * Speed + Wander;
    if Gait in [gWalk, gTreadmill] then                                           // the body sways with every step
    begin
      Phase := Frac(Phase + TICK * (2.5 + 6 * Speed)); BodySpeed := BodySpeed + 0.1 * Speed * Sin(2 * Pi * Phase);
    end;
    Body := Body + TICK * BodySpeed; Pull := Pull + TICK / MUSCLE * (Order - Pull);
    NeckSpeed := NeckSpeed + TICK * (PUSH * (Pull + Kick) - SPRING * Neck - FRICTION * NeckSpeed) - (BodySpeed - Before);
    Neck := Neck + TICK * NeckSpeed;
    if Abs(Neck) > REACH then begin Neck := Sign(Neck) * REACH; if Neck * NeckSpeed > 0 then NeckSpeed := 0; end;
    if Light = SHUTTER then Light := 0;
    Gaze[Light] := Body + Neck; Inc(Light); Result := Result or (Light = SHUTTER);
    Flow := Flow + TICK / 0.015 * (BodySpeed + NeckSpeed - Flow);                 // the bird feels its picture slide 15 ms late
  end;
  Slide := Flow + 0.005 * Noise.Gauss();
end;

function TBird.Score(out Crumbs, Found: integer): double;
var i, Wrong: integer;
begin
  Crumbs := 0; Found := 0; Wrong := 0;
  for i := 0 to High(Ground) do with Ground[i] do
    if Odd(Look) then begin Inc(Crumbs); Inc(Found, Ord(Verdict = vCrumb)); end else Inc(Wrong, Ord(Verdict = vCrumb));
  Result := (Found - Wrong) / Max(1, Crumbs);
end;

// ---- the eye -----------------------------------------------------------------------------------------------------------------

constructor TEye.Create();
var i: integer;
begin
  Net := TNNet.Create();
  Net.AddLayer(TNNetInput.Create(PX, PY, 1));
  Net.AddLayer(TNNetConvolutionReLU.Create(8, 4, 0, 2));
  Net.AddLayer(TNNetFullConnectReLU.Create(24));
  Net.AddLayer(TNNetFullConnectLinear.Create(2));
  Net.AddLayer(TNNetSoftMax.Create(1));
  Net.SetL2Decay(0); Net.SetBatchUpdate(True);
  for i := 0 to Net.GetLastLayerIdx() do Net.Layers[i].InitAdam(0.9, 0.999, 1E-8);
  Input := TNNetVolume.Create(PX, PY, 1); Wish := TNNetVolume.Create(2, 1, 1);
end;

destructor TEye.Destroy();
begin
  Net.Free; Input.Free; Wish.Free;
  inherited Destroy();
end;

function TEye.Crumb(const P: TPatch): double;
begin
  Move(P, Input.FData[0], SizeOf(P)); Net.Compute(Input);
  Result := Net.GetLastLayer().Output.FData[1];
end;

// Pictures that slide by at 0 to 1.2 m/s, a third of them almost still
procedure TEye.Learn();
var i, k: integer; Dice: TNoise; One: TThing; P: TPatch; v: double; Gaze: array[0..SHUTTER - 1] of double;
begin
  Dice.Seed(1); Net.SetLearningRate(1, 0);
  for i := 1 to PICTURES do
  begin
    One.Look := Trunc(Dice.One() * THINGS / 2); One.At := Dice.One() * PIXEL;
    if Dice.One() < 0.33 then v := 0.03 * Dice.One() else v := 1.2 * Power(Dice.One(), 3);
    for k := 0 to SHUTTER - 1 do Gaze[k] := v * TICK * k;
    Expose(One, Gaze, Dice, P); Crumb(P);
    Wish.FData[0] := Ord(not Odd(One.Look)); Wish.FData[1] := Ord(Odd(One.Look)); Net.Backpropagate(Wish);
    if i mod BATCH = 0 then
    begin
      Net.SetLearningRate(0.002 * Min(1, 2 * (1 - i / PICTURES)) + 1e-5, 0);
      Net.CalcAdamDelta(); Net.UpdateWeightsAdam(); Net.ClearDeltas(); Net.SetLearningRate(1, 0);
    end;
  end;
end;

procedure TEye.LookAround(var B: TBird);
var k: integer; P: TPatch; c, Middle: double;
begin
  Middle := Mean(B.Gaze);
  for k := 0 to High(B.Ground) do if (B.Ground[k].Verdict = vOpen) and (Abs(B.Ground[k].At - Middle) < VIEW / 2) then
  begin
    Expose(B.Ground[k], B.Gaze, B.Noise, P); c := Crumb(P);
    if c > SURE then B.Ground[k].Verdict := vCrumb else if c < 1 - SURE then B.Ground[k].Verdict := vPebble;
  end;
end;

// ---- the neck ----------------------------------------------------------------------------------------------------------------

constructor TNeck.Create(ALegs: boolean; Count: integer);
begin
  Legs := ALegs; Net := TNNet.Create();
  Net.AddLayer(TNNetInput.Create(Count, 1, 3 + 2 * Ord(Legs)));
  Net.AddLayer(TNNetConvolution.Create(HIDDEN, 1, 0, 1));                         // hyperbolic tangent, the same for every bird
  Net.AddLayer(TNNetConvolution.Create(1, 1, 0, 1));
  Input := TNNetVolume.Create(Count, 1, 3 + 2 * Ord(Legs));
end;

destructor TNeck.Destroy();
begin
  Net.Free; Input.Free;
  inherited Destroy();
end;

procedure TNeck.Load(const G: TGenome);
var l, n, i, k: integer;
begin
  k := 0;
  for l := 1 to 2 do
  begin
    for n := 0 to Net.Layers[l].Neurons.Count - 1 do with Net.Layers[l].Neurons[n] do
    begin
      for i := 0 to Weights.Size - 1 do begin Weights.FData[i] := G[k]; Inc(k); end;
      BiasWeight := G[k]; Inc(k);
    end;
    Net.Layers[l].FlushWeightCache();
  end;
end;

procedure TNeck.Look(i: integer; const B: TBird);
var k, Walks_: integer;
begin
  k := i * Input.Depth; Walks_ := Ord(B.Gait in [gWalk, gTreadmill]);
  Input.FData[k] := B.Neck / 0.02; Input.FData[k + 1] := B.NeckSpeed / 0.4; Input.FData[k + 2] := B.Slide / 0.4;
  if Legs then begin Input.FData[k + 3] := Walks_ * Sin(2 * Pi * B.Phase); Input.FData[k + 4] := Walks_ * Cos(2 * Pi * B.Phase); end;
end;

// ---- the training ------------------------------------------------------------------------------------------------------------

constructor TTraining.Create(ALegs: boolean; ASeed: integer; Eye: TEye);
var i: integer;
begin
  Seed := ASeed; RandSeed := Seed; Threads := TNeuralThreadList.Create(NeuralDefaultThreadCount());
  SetLength(Necks, Threads.Count); SetLength(Eyes, Threads.Count);
  for i := 0 to High(Necks) do begin Necks[i] := TNeck.Create(ALegs, WALKS); Eyes[i] := TEye.Create(); Eyes[i].Net.CopyWeights(Eye.Net); end;
  RandSeed := Seed;                                                               // the same whatever the number of threads
  for i := 0 to MOST - 1 do Best[i] := RandG(0, 0.35);
end;

destructor TTraining.Destroy();
var i: integer;
begin
  Threads.Free;
  for i := 0 to High(Necks) do begin Necks[i].Free; Eyes[i].Free; end;
  inherited Destroy();
end;

procedure TTraining.Attempt(Index, ThreadNum: integer);
var k, i, w, s, Crumbs, Found, Steps: integer; G: TGenome; Flock: array[0..WALKS - 1] of TBird; Dice: TNoise; Many: QWord;
begin
  k := Index; Steps := Round(SECONDS / (TICK * TICKS));
  while k < 2 * PAIRS do
  begin
    for i := 0 to MOST - 1 do G[i] := Best[i] + IfThen(Odd(k), -SIGMA, SIGMA) * Change[k div 2][i];
    Necks[Index].Load(G);
    for w := 0 to WALKS - 1 do
    begin
      Many := QWord(Seed) * 1000003 + QWord(Time) * 101 + w; Dice.Seed(Many xor 777777777);
      if w < STANDS then Flock[w].Start(Many, gStand, 0, SECONDS, False)
      else Flock[w].Start(Many, gWalk, 0.1 + 0.5 * (w - STANDS + Dice.One()) / (WALKS - STANDS), SECONDS, False);
    end;
    for s := 1 to Steps do
    begin
      for w := 0 to WALKS - 1 do Necks[Index].Look(w, Flock[w]);
      Necks[Index].Net.Compute(Necks[Index].Input);
      for w := 0 to WALKS - 1 do if Flock[w].Step(Necks[Index].Net.GetLastLayer().Output.FData[w]) then Eyes[Index].LookAround(Flock[w]);
    end;
    Scores[k] := 0;
    for w := 0 to WALKS - 1 do Scores[k] := Scores[k] + (Flock[w].Score(Crumbs, Found) - EFFORT_COST * Flock[w].Effort / Steps) / WALKS;
    Inc(k, ThreadNum);
  end;
end;

procedure TTraining.Run(Generations: integer);
var Time_, p, i, j: integer; Rank: array[0..2 * PAIRS - 1] of double; Step, Pull, Rate_: double; First, Second: array[0..MOST - 1] of double;
begin
  FillChar(First, SizeOf(First), 0); FillChar(Second, SizeOf(Second), 0);
  for Time_ := 0 to Generations - 1 do
  begin
    Time := Time_;
    for p := 0 to PAIRS - 1 do for i := 0 to MOST - 1 do Change[p][i] := RandG(0, 1);
    Threads.StartProc(@Attempt);
    for i := 0 to High(Rank) do
    begin
      Rank[i] := 0;
      for j := 0 to High(Rank) do if Scores[j] < Scores[i] then Rank[i] := Rank[i] + 1 else if (j <> i) and (Scores[j] = Scores[i]) then Rank[i] := Rank[i] + 0.5;
    end;
    Rate_ := RATE * Min(1, 0.1 + 2.25 * (1 - Time / Generations));
    for i := 0 to MOST - 1 do                                                     // Adam
    begin
      Step := -0.0005 * Best[i];
      for p := 0 to PAIRS - 1 do begin Pull := (Rank[2 * p] - Rank[2 * p + 1]) / High(Rank); Step := Step + Pull * Change[p][i] / (2 * PAIRS * SIGMA); end;
      First[i] := 0.9 * First[i] + 0.1 * Step; Second[i] := 0.999 * Second[i] + 0.001 * Step * Step;
      Best[i] := Best[i] + Rate_ * First[i] / (1 - Power(0.9, Time + 1)) / (Sqrt(Second[i] / (1 - Power(0.999, Time + 1))) + 1e-8);
    end;
    if ((Time + 1) mod 25 = 0) or (Time + 1 = Generations) then
    begin
      if Necks[0].Legs then Write(Time + 1:6) else WriteLn('    after round', Time + 1:6, Mean(Scores):12:2);
      Flush(Output);
    end;
  end;
end;

// ---- the tests ---------------------------------------------------------------------------------------------------------------

// 40 new walks of 5 s at 0.4 m/s. A bob: the neck goes forwards by more than 5 mm and back again.
function Test(Legs: boolean; const G: TGenome; Eye: TEye; Gait: TGait): TBobResult;
var Neck: TNeck; B: TBird; k, s, Crumbs, Found, c, f, Bobs: integer; Low, Top: double; Up: boolean;
begin
  Neck := TNeck.Create(Legs, 1); Neck.Load(G); Crumbs := 0; Found := 0; Bobs := 0;
  for k := 1 to 40 do
  begin
    B.Start(900000000 + k, Gait, 0.4, 5, True); Up := False; Low := B.Neck; Top := B.Neck;
    for s := 1 to 1000 do
    begin
      Neck.Look(0, B); Neck.Net.Compute(Neck.Input);
      if B.Step(Neck.Net.GetLastLayer().Output.FData[0]) then Eye.LookAround(B);
      if Up then begin Top := Max(Top, B.Neck); if B.Neck < Top - 0.005 then begin Up := False; Inc(Bobs); Low := B.Neck; end; end
      else begin Low := Min(Low, B.Neck); if B.Neck > Low + 0.005 then begin Up := True; Top := B.Neck; end; end;
    end;
    B.Score(c, f); Inc(Crumbs, c); Inc(Found, f);
  end;
  Result.Found := 100 * Found / Crumbs; Result.Bobs := Bobs / 200;
  Neck.Free;
end;

// A part of a walk, a line every 30 ms: the head H, and b, where it would be without the neck
procedure Draw(const G: TGenome; Eye: TEye);
var Neck: TNeck; B: TBird; s: integer; Line: string; From_: double;
begin
  Neck := TNeck.Create(False, 1); Neck.Load(G); B.Start(900000001, gWalk, 0.4, 5, True); From_ := 0;
  for s := 1 to 480 do
  begin
    Neck.Look(0, B); Neck.Net.Compute(Neck.Input);
    if B.Step(Neck.Net.GetLastLayer().Output.FData[0]) then Eye.LookAround(B);
    if s = 420 then From_ := B.Body - 0.04;
    if (s >= 420) and (s mod 6 = 0) then
    begin
      Line := StringOfChar(' ', 85); Line[EnsureRange(Round((B.Body - From_) * 300), 1, 85)] := 'b';
      Line[EnsureRange(Round((B.Body + B.Neck - From_) * 300), 1, 85)] := 'H'; WriteLn(TrimRight(Line));
    end;
  end;
  Neck.Free;
end;

procedure PrintIntroduction();
begin
  WriteLn(TITLE); WriteLn;
  WriteLn('The problem'); Say('  ', PROBLEM); WriteLn;
  WriteLn('The practice (some minutes)');
  Say('  ', 'First the eye learns to tell crumbs from pebbles, with ' + JsonNumber(PICTURES / 1e6, 1) + ' million sharp and smeared pictures. ' +
    'Then a small neural network learns to move the neck. It feels the neck and how fast its picture slides, but it does not feel its legs. ' +
    'It gets a point for every crumb that the eye recognises, and loses points for pebbles taken for crumbs and for effort. Nobody tells it what to do with the head.');
  Flush(Output);
end;

procedure PrintTest(const Before, Walk, Treadmill: TBobResult);
  procedure PrintRow(const Name: string; const R: TBobResult);
  begin
    WriteLn(Format('    %-36s%13s%19s %%', [Name, Rounded(R.Bobs, 1), Rounded(R.Found, 0)]));
  end;
begin
  WriteLn('The test'); WriteLn('  40 new walks at 40 cm/s');
  WriteLn(Format('    %-36s%13s%21s', ['', 'bobs a second', 'crumbs recognised']));
  PrintRow('before the practice', Before); PrintRow('after the practice', Walk); PrintRow('after the practice, on a treadmill', Treadmill); WriteLn;
  Say('  ', 'On the treadmill the legs walk, but the pigeon stays in its place. It looks at the same few crumbs all the time, so they are easy.'); WriteLn;
end;

// Pushed: the first pigeon moved along with resting legs. FeelsLegs: the second pigeon on the treadmill.
procedure PrintWhatFollows(const Before, Walk, Treadmill, Pushed, FeelsLegs: TBobResult);
begin
  WriteLn('What follows');
  Say('  ', FollowsText(Before, Walk, Treadmill, Pushed) + ' Pushed along with resting legs, it bobs ' + Rounded(Pushed.Bobs, 1) + ' times a second. ' +
    'The second pigeon, which feels its legs, bobs ' + Rounded(FeelsLegs.Bobs, 1) + ' times a second on the treadmill. ' + RealPigeonsText(Treadmill)); WriteLn;
end;

procedure SavePageOf(const Trained, Untrained: TGenome; Eye: TEye; const Before, Walk, Treadmill, Pushed: TBobResult);
var Necks: array[boolean] of TNeck; Pictures_: array of single;
begin
  Necks[False] := TNeck.Create(False, 1); Necks[False].Load(Untrained); Necks[True] := TNeck.Create(False, 1); Necks[True].Load(Trained);
  SetLength(Pictures_, THINGS div 2 * SIZE * SIZE); Move(Skin[THINGS div 2], Pictures_[0], Length(Pictures_) * SizeOf(single));
  SaveBobPage(Eye.Net, Necks[True].Net, Necks[False].Net, Pictures_, Before, Walk, Treadmill, Pushed);
  Necks[False].Free; Necks[True].Free;
end;

var
  Seed, Generations: integer;
  Eye: TEye;
  Training: array[boolean] of TTraining;
  Untrained, Trained: TGenome;
  Before, Walk, Treadmill, Pushed: TBobResult;
  Legs: boolean;
begin
  Untrained := Default(TGenome);
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1); Generations := StrToIntDef(ParamStr(2), 100);
  PrintIntroduction(); MakeThings(); RandSeed := Seed; Eye := TEye.Create(); Eye.Learn();
  WriteLn('  Average points. 1.00 would be: every crumb, no mistake, no effort.');
  for Legs := False to True do
  begin
    Training[Legs] := TTraining.Create(Legs, Seed, Eye); if not Legs then Untrained := Training[Legs].Best;
    if Legs then begin WriteLn('  A second pigeon practises in the same way, but it also feels its legs.'); Write('    after round'); Flush(Output); end;
    Training[Legs].Run(Generations);
  end;
  WriteLn; WriteLn;
  Trained := Training[False].Best;
  Before := Test(False, Untrained, Eye, gWalk); Walk := Test(False, Trained, Eye, gWalk);
  Treadmill := Test(False, Trained, Eye, gTreadmill); Pushed := Test(False, Trained, Eye, gPushed);
  PrintTest(Before, Walk, Treadmill);
  Say('  ', 'A part of a walk after the practice, one line every 0.03 seconds. H is the head. b is where the head would be if the neck did not move. ' +
    'Where H stays in one column, the head stands still, and the picture is sharp.');
  Draw(Trained, Eye); WriteLn;
  PrintWhatFollows(Before, Walk, Treadmill, Pushed, Test(True, Training[True].Best, Eye, gTreadmill));
  SavePageOf(Trained, Untrained, Eye, Before, Walk, Treadmill, Pushed);
  for Legs := False to True do Training[Legs].Free;
  Eye.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
