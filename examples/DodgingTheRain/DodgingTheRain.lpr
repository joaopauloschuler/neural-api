program DodgingTheRain;
(*
A mouse has to carry a burning match to a house three metres away, through heavy rain. One drop on the flame puts it out. If the mouse runs straight on, the flame soon meets a drop;
if the mouse waits, a drop soon falls on the flame. So it has to dodge the drops.

A small network steers the mouse. It sees where the drops of the next 0.3 seconds will fall and turns that picture into a push: on, back, left or right. Nobody tells it that drops are bad:
its only reward is how far the flame came. Then it is tested in new rain, and so are a mouse that just runs and one that waits.

It learns by a clipped policy gradient (PPO): in practice each push differs a little from the one that the network chose, and what brought the flame further than a second
network had expected, the first network does more often. TNNet.BackpropagateFromOutputError takes the gradient of the policy as it is, and Adam does the steps.

  DodgingTheRain [SEED]          a minute and a half on one core

It then writes the page DodgingTheRain.html: first the mouse just runs, then it waits, then the network steers it, and then the visitor.

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$Q-}{$R-}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

{$R rainview.res}

const
  STEP = 0.02; YARD = 3.0; TOP = 1.0; GRIP = 4.0; HALF = 0.4;      // seconds, metres, metres a second, metres a second^2 (wet stones), half the width of the way
  FLAME = 0.005; TALL = 0.020;                                     // half the width of the flame, and its height
  AHEAD = 0.30; SLICES = 5; SIDE = 7;                              // the picture: five moments, 7 x 7 places in each
  SOON: array[0..SLICES - 1] of single = (0.04, 0.08, 0.13, 0.20, 0.30);
  CELL: array[0..SLICES - 1] of single = (0.005, 0.0075, 0.012, 0.020, 0.030);
  SEEN = SLICES * SIDE * SIDE + 3; UNITS = 12;
  TILE = 0.04; TICK = 0.05; NX = 64; NY = 32; NT = 80;             // the rain lies in boxes of 4 x 4 cm and 0.05 s; at the ends of the yard it begins again
  LESSONS = 100; TRIES = 100; ROUNDS = 4; PIECES = 8; LONGEST = 500;
  FAR = 0.99; BLUR = 0.92; CLIP = 0.2; EXAM_TRIES = 500;
  TITLE = 'Carry a burning match through the rain';
  PROBLEM = 'A mouse has to carry a burning match to a house three metres away, through heavy rain. One drop on the flame puts it out. ' +
    'If the mouse runs straight on, it soon runs into a drop. If it waits, a drop soon falls on the flame. So it has to dodge.';

type
  TDrop = record X, Y, T, D, V: single; end;                       // place in its box, the second at which it is as high as the flame, width, speed
  TMoment = record View: array[0..SEEN - 1] of single; Did: array[0..1] of single; Log, Praise, Hope, X: single; end;
  TKind = (kStraight, kWait, kNetwork, kPractice);
  TScore = record Home, Metres, Seconds: double; end;              // flames that got home, in %, and on average how far they came and how long they burned

var
  First: array[0..NX * NY * NT] of integer; Drops: array of TDrop; Flux: double; Sizes: array[0..4095] of single;
  Network, Critic: TNNet; Notes: array of TMoment; Count: integer; Loose: double;

// A forward pass without the clock that TNNet.Compute carries
procedure Ask(Net: TNNet; const View: array of single);
begin Move(View[0], Net.Layers[0].Output.FData[0], SEEN * 4); Net.Layers[1].Compute(); Net.Layers[2].Compute(); end;

function Speed(D: double): double; begin Result := 9.65 - 10.3 * Exp(-0.6 * D); end;              // m/s, D in mm: Atlas, Srivastava and Sekhon 1973

// The drops of a cloudburst of 200 mm an hour that are wider than 1 mm: Marshall and Palmer 1948
procedure Cloudburst();
const N = 50000;
var i, k: integer; L, D, Sum, SoFar: double;
begin
  L := 4.1 * Power(200, -0.21); Sum := 0; SoFar := 0; k := 0;
  for i := 0 to N - 1 do begin D := 1 + 5 * (i + 0.5) / N; Sum := Sum + Exp(-L * D) * Speed(D) * 5 / N; end;
  Flux := 8000 * Sum;                                              // drops for a square metre and a second
  for i := 0 to N - 1 do
  begin
    D := 1 + 5 * (i + 0.5) / N; SoFar := SoFar + Exp(-L * D) * Speed(D) * 5 / N / Sum;
    while (k <= High(Sizes)) and (SoFar >= (k + 0.5) / Length(Sizes)) do begin Sizes[k] := D / 1000; Inc(k); end;
  end;
  while k <= High(Sizes) do begin Sizes[k] := 0.006; Inc(k); end;
end;

procedure NewRain();
var n, i, b, k, Sum: integer; Where: array of integer;
begin
  n := Round(Flux * NX * NY * NT * TILE * TILE * TICK); SetLength(Drops, n); Where := nil; SetLength(Where, n); FillChar(First, SizeOf(First), 0); Sum := 0;
  for i := 0 to n - 1 do begin Where[i] := Random(NX * NY * NT); Inc(First[Where[i]]); end;
  for b := 0 to High(First) do begin k := First[b]; First[b] := Sum; Sum := Sum + k; end;
  for i := 0 to n - 1 do
  begin
    with Drops[First[Where[i]]] do begin X := Random * TILE; Y := Random * TILE; T := Random * TICK; D := Sizes[Random(Length(Sizes))]; V := Speed(D * 1000); end;
    Inc(First[Where[i]]);
  end;
  for b := High(First) downto 1 do First[b] := First[b - 1]; First[0] := 0;
end;

function Box(x, y, t: integer): integer; inline;
begin Result := (((t mod NT + NT) mod NT) * NY + (y mod NY + NY) mod NY) * NX + (x mod NX + NX) mod NX; end;

// Where the drops will be, seen from the place at which the flame will be then if the mouse just goes on as it does
procedure Look(X, Y, VX, VY, Off, T: double; View: PSingle);
var bt, bx, by, i, k, cx, cy, p, q: integer; M, R, PX, PY, Tau, U, W, H: double;
begin
  FillChar(View^, SEEN * 4, 0); View[SEEN - 3] := VX / TOP; View[SEEN - 2] := VY / TOP; View[SEEN - 1] := Off / HALF;
  for bt := Floor(T / TICK) to Floor((T + AHEAD) / TICK) do
  begin
    M := Min(AHEAD, (bt + 1) * TICK - T); k := 0; while (k < SLICES - 1) and (SOON[k] < M) do Inc(k);
    R := CELL[k] * (SIDE + 1) / 2 + TICK / 2 * TOP; M := (bt + 0.5) * TICK - T; PX := X + VX * M; PY := Y + VY * M;
    for by := Floor((PY - R) / TILE) to Floor((PY + R) / TILE) do for bx := Floor((PX - R) / TILE) to Floor((PX + R) / TILE) do
      for i := First[Box(bx, by, bt)] to First[Box(bx, by, bt) + 1] - 1 do
      begin
        Tau := bt * TICK + Drops[i].T - T; if (Tau <= 0) or (Tau >= AHEAD) then continue;
        k := 0; while (k < SLICES - 1) and (SOON[k] < Tau) do Inc(k);
        U := (bx * TILE + Drops[i].X - X - VX * Tau) / CELL[k] + SIDE div 2; W := (by * TILE + Drops[i].Y - Y - VY * Tau) / CELL[k] + SIDE div 2;
        cx := Floor(U); cy := Floor(W); H := (FLAME + 1.5 * Drops[i].D) / 0.007;                          // shared out over the four nearest places
        for p := 0 to 1 do for q := 0 to 1 do if (cx + p >= 0) and (cx + p < SIDE) and (cy + q >= 0) and (cy + q < SIDE) then
          View[(k * SIDE + cy + q) * SIDE + cx + p] += H * Abs(1 - p - (U - cx)) * Abs(1 - q - (W - cy));
      end;
  end;
end;

// Does a drop put the flame out in the next 0.02 seconds?
function Hit(X, Y, VX, VY, AX, AY, T: double): boolean;
var bt, bx, by, i: integer; Tau, W, S0, S1, X0, Y0, DX, DY, U, V, L: double;
begin
  Result := false;
  for bt := Floor((T - 0.004) / TICK) to Floor((T + STEP + 0.004) / TICK) do for by := Floor((Y - 0.05) / TILE) to Floor((Y + 0.05) / TILE) do for bx := Floor((X - 0.05) / TILE) to Floor((X + 0.05) / TILE) do
    for i := First[Box(bx, by, bt)] to First[Box(bx, by, bt) + 1] - 1 do
    begin
      Tau := bt * TICK + Drops[i].T - T; W := (TALL + Drops[i].D) / 2 / Drops[i].V; S0 := Max(0, Tau - W); S1 := Min(STEP, Tau + W); if S0 > S1 then continue;
      X0 := X + VX * S0 + 0.5 * AX * S0 * S0; Y0 := Y + VY * S0 + 0.5 * AY * S0 * S0;                     // the way of the flame while the drop falls past it
      DX := X + VX * S1 + 0.5 * AX * S1 * S1 - X0; DY := Y + VY * S1 + 0.5 * AY * S1 * S1 - Y0; U := bx * TILE + Drops[i].X - X0; V := by * TILE + Drops[i].Y - Y0;
      L := Sqr(DX) + Sqr(DY); if L > 1e-14 then L := EnsureRange((U * DX + V * DY) / L, 0, 1);
      if Sqr(U - L * DX) + Sqr(V - L * DY) < Sqr(FLAME + 1.5 * Drops[i].D) then exit(true);
    end;
end;

// One try. Returns how far the flame came, in metres, and how long it burned
function Run(Kind: TKind; out Seconds: double): double;
var X0, Y0, T0, X, Y, VX, VY, NVX, NVY, AX, AY, L: double; k: integer; M: ^TMoment; Eyes: array[0..SEEN - 1] of single;
begin
  X0 := Random * NX * TILE; Y0 := Random * NY * TILE; T0 := Random * NT * TICK; X := 0; Y := 0; VX := 0; VY := 0;
  Seconds := LONGEST * STEP;
  for k := 0 to LONGEST - 1 do
  begin
    AX := Ord(Kind <> kWait); AY := 0;
    if Kind in [kNetwork, kPractice] then
    begin
      Look(X0 + X, Y0 + Y, VX, VY, Y, T0 + k * STEP, @Eyes[0]); Ask(Network, Eyes);
      AX := Network.Layers[2].Output.FData[0]; AY := Network.Layers[2].Output.FData[1];
    end;
    if Kind = kPractice then
    begin
      if Count >= Length(Notes) then SetLength(Notes, Count + 20000);
      M := @Notes[Count]; Inc(Count); Move(Eyes, M^.View, SizeOf(Eyes)); NVX := RandG(0, Loose); NVY := RandG(0, Loose); AX := AX + NVX; AY := AY + NVY;
      M^.Did[0] := AX; M^.Did[1] := AY; M^.Log := -(Sqr(NVX) + Sqr(NVY)) / (2 * Sqr(Loose)); M^.X := X;
    end;
    L := Max(1, Sqrt(Sqr(AX) + Sqr(AY))); NVX := EnsureRange(VX + GRIP * AX / L * STEP, -TOP, TOP); NVY := EnsureRange(VY + GRIP * AY / L * STEP, -TOP, TOP);
    if Abs(Y + (VY + NVY) / 2 * STEP) > HALF then begin NVY := 0; VY := 0; end;                          // the walls
    if Hit(X0 + X, Y0 + Y, VX, VY, (NVX - VX) / STEP, (NVY - VY) / STEP, T0 + k * STEP) then begin Seconds := k * STEP; break; end;
    X := X + (VX + NVX) / 2 * STEP; Y := Y + (VY + NVY) / 2 * STEP; VX := NVX; VY := NVY; if X >= YARD then begin Seconds := (k + 1) * STEP; break; end;
  end;
  Result := EnsureRange(X, 0, YARD);
end;

// The test: how well the mouse does in new rain
function Exam(Kind: TKind): TScore;
var i, Home: integer; W, Sum, Seconds, Time: double;
begin
  Home := 0; Sum := 0; Time := 0;
  for i := 1 to EXAM_TRIES do begin if i mod 50 = 1 then NewRain(); W := Run(Kind, Seconds); Sum := Sum + W / EXAM_TRIES; Time := Time + Seconds / EXAM_TRIES; Inc(Home, Ord(W >= YARD)); end;
  Result.Home := 100 * Home / EXAM_TRIES; Result.Metres := Sum; Result.Seconds := Time;
end;

// From the end of a try to its beginning: more or less metres than hoped
procedure Judge(From, Until_: integer; Way: double);
var i: integer; Sum, Next, Now_, Gain: double;
begin
  Sum := 0; Next := 0;
  for i := Until_ downto From do with Notes[i] do
  begin
    Ask(Critic, View); Now_ := Critic.Layers[2].Output.FData[0];
    if i = Until_ then Gain := Way - X else Gain := Notes[i + 1].X - X;
    Sum := Gain + FAR * Next - Now_ + FAR * BLUR * Sum; Praise := Sum; Hope := Sum + Now_; Next := Now_;
  end;
end;

procedure Lesson(Pace: double);
var i, k, r, p, n: integer; Order: array of integer; Middle, Width, A, Ratio, D0, D1, Seconds: double; E2, E1: TNNetVolume;
begin
  NewRain(); Count := 0; Middle := 0; Width := 0; Order := nil; for n := 1 to TRIES do begin i := Count; D0 := Run(kPractice, Seconds); Judge(i, Count - 1, D0); end;
  for i := 0 to Count - 1 do begin Middle := Middle + Notes[i].Praise / Count; Width := Width + Sqr(Notes[i].Praise) / Count; end; Width := Sqrt(Width - Sqr(Middle));
  SetLength(Order, Count); for i := 0 to Count - 1 do Order[i] := i; E2 := TNNetVolume.Create(1, 1, 2); E1 := TNNetVolume.Create(1, 1, 1); Network.SetLearningRate(Pace, 0); Critic.SetLearningRate(Pace, 0);
  for r := 1 to ROUNDS do
  begin
    for i := Count - 1 downto 1 do begin k := Random(i + 1); n := Order[i]; Order[i] := Order[k]; Order[k] := n; end;
    for p := 0 to PIECES - 1 do
    begin
      Network.ClearDeltas(); Critic.ClearDeltas(); i := p;
      while i < Count do with Notes[Order[i]] do
      begin
        Ask(Network, View); D0 := Did[0] - Network.Layers[2].Output.FData[0]; D1 := Did[1] - Network.Layers[2].Output.FData[1];
        Ratio := Exp(EnsureRange(-(Sqr(D0) + Sqr(D1)) / (2 * Sqr(Loose)) - Log, -5, 5)); A := (Praise - Middle) / Width;
        if not (((A > 0) and (Ratio > 1 + CLIP)) or ((A < 0) and (Ratio < 1 - CLIP))) then                // it has not changed its mind too far already
        begin
          A := -0.01 * A * Ratio / Sqr(Loose); E2.FData[0] := A * D0; E2.FData[1] := A * D1; Network.BackpropagateFromOutputError(E2);
        end;
        Ask(Critic, View); E1.FData[0] := 0.01 * (Critic.Layers[2].Output.FData[0] - Hope); Critic.BackpropagateFromOutputError(E1);
        Inc(i, PIECES);
      end;
      Network.CalcAdamDelta(); Network.UpdateWeightsAdam(); Critic.CalcAdamDelta(); Critic.UpdateWeightsAdam();
    end;
  end;
  E2.Free; E1.Free;
end;

// Some flames get home by luck: only a clear difference counts
function HasLearned(const Straight, Learned: TScore): boolean;
begin Result := Learned.Home > Straight.Home + 5; end;

function JsonScore(const Score: TScore): string;
begin Result := Format('{"home":%s,"metres":%s,"seconds":%s}', [JsonNumber(Score.Home, 1), JsonNumber(Score.Metres, 2), JsonNumber(Score.Seconds, 1)]); end;

// What rainview.js needs: the problem, the network, the rain and the results of the test
function PageData(const Straight, Waiting, Learned: TScore): string;
begin
  Result := Format('{"title":%s,"problem":%s,"net":%s,"sizes":%s,"drops":%d,"flux":%.0f,"tries":%d,"exam":%d,"straight":%s,"waiting":%s,"network":%s,"hasLearned":%s}',
    [JsonText(TITLE), JsonText(PROBLEM), JsonNet(Network), JsonSingles(Sizes), Length(Drops), Flux, LESSONS * TRIES, EXAM_TRIES, JsonScore(Straight), JsonScore(Waiting), JsonScore(Learned),
     LowerCase(BoolToStr(HasLearned(Straight, Learned), True))]);
end;

procedure PrintBeginning();
begin
  WriteLn(TITLE); WriteLn(); WriteLn('The problem'); Say('  ', PROBLEM);
  WriteLn(); WriteLn('Who steers the mouse?');
  Say('  ', 'A small neural network learns it. 50 times a second it sees where the drops of the next 0.3 seconds will fall, and it pushes the mouse on, back, left or right. ' +
    'Nobody tells it that drops are bad: its only reward is how far the flame comes.');
  WriteLn(); WriteLn(Format('The practice: %.0n tries (a minute or two)', [double(LESSONS * TRIES)]));
  Say('  ', Format('Now and then the program tests the network in new rain, with %d tries.', [EXAM_TRIES]));
  WriteLn();
  WriteLn('      practice     flames that     how far a flame comes');
  WriteLn('  tries so far        get home     (the house is 3 m away)');
end;

procedure PrintResults(const Straight, Waiting, Learned: TScore);
  procedure Row(const Name: string; const Score: TScore);
  begin WriteLn(Format('  %-30s %10.1f %% %10.2f m %10.1f s', [Name, Score.Home, Score.Metres, Score.Seconds])); end;
begin
  WriteLn(); WriteLn(Format('The test: %d tries for each', [EXAM_TRIES]));
  WriteLn('                                  flames that   how far a    how long a');
  WriteLn('                                     get home   flame comes  flame burns');
  Row('The mouse just runs', Straight); Row('The mouse waits at the start', Waiting); Row('The network steers the mouse', Learned);
  WriteLn('  Distances and times are averages. A time ends when the flame goes out or is home.');
  WriteLn(); WriteLn('What follows');
  if HasLearned(Straight, Learned) then
  begin
    Say('  ', Format('The network brings %.1f %% of the flames home, the mouse that just runs %.1f %%. ', [Learned.Home, Straight.Home]) +
      'It learned this only from how far its flames came; nobody told it what a drop does.');
    if Learned.Home < 80 then Say('  ', Format('It still fails often: %.1f %% of its flames go out on the way.', [100 - Learned.Home]));
  end
  else Say('  ', Format('This time the network has not learned to dodge the drops: it brings %.1f %% of the flames home, the mouse that just runs %.1f %%.', [Learned.Home, Straight.Home]));
  WriteLn(); WriteLn('See it, and carry the match yourself.');
end;

var g, i: integer; Straight, Waiting, Learned: TScore;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; DefaultFormatSettings.ThousandSeparator := ','; RandSeed := StrToIntDef(ParamStr(1), 1); Cloudburst();
  Network := TNNet.Create(); Network.AddLayer([TNNetInput.Create(1, 1, SEEN), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(2)]); Network.Layers[2].MulWeights(0.05);
  Critic := TNNet.Create(); Critic.AddLayer([TNNetInput.Create(1, 1, SEEN), TNNetFullConnect.Create(16), TNNetFullConnectLinear.Create(1)]);
  Network.SetBatchUpdate(true); Critic.SetBatchUpdate(true); for i := 1 to 2 do begin Network.Layers[i].InitAdam(0.9, 0.999, 1e-6); Critic.Layers[i].InitAdam(0.9, 0.999, 1e-6); end;
  PrintBeginning(); Straight := Exam(kStraight);
  for g := 0 to LESSONS do
  begin
    if g > 0 then begin Loose := 0.5 * Power(0.3, g / LESSONS); Lesson(0.004 * (1 - 0.9 * g / LESSONS)); end;
    if g mod 20 <> 0 then continue;
    Learned := Exam(kNetwork); WriteLn(Format('  %12.0n %13.1f %% %10.2f m on average', [double(g * TRIES), Learned.Home, Learned.Metres]));
  end;
  Waiting := Exam(kWait); PrintResults(Straight, Waiting, Learned);
  SavePage('DodgingTheRain.html', PageText(TITLE, 'rainView', PageData(Straight, Waiting, Learned), 'exampleNet'));
  Network.Free; Critic.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
