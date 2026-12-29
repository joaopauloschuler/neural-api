program CuriousRobot;
(*
CuriousRobot: a robot that is paid for surprise only, and the trap that this pay has: the "noisy TV problem" (Burda,
Edwards, Pathak, Storkey, Darrell, Efros 2018, "Large-Scale Study of Curiosity-Driven Learning").

A house has 40 squares in six rooms, one behind the other, and every square has its own fixed picture of 8x8 random
pixels. A predictor network guesses the next picture from the square and the move; its squared error is the only reward
of a second network, a small double DQN that picks the moves. Near the start stands a TV.

Four robots start with the same weights and the same luck: "static" sees fresh random pixels at every look at the TV,
"frozen" always sees its first picture, "none" has a wall picture there, and "random" moves at random.

Usage: CuriousRobot [SEED [STEPS]]      (1 and 4000)
Writes CuriousRobot.html, a page that replays the walks of the first two robots.

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R robotview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage;

const
  COLS = 6;
  ROWS = 8;
  // S start, T the square in front of the TV, # furniture; - and | are walls. The last room is at the top right.
  HOUSE: array[0..2 * ROWS] of string = (
    '+-----+-----+',
    '|# . . . . .|',
    '|     |     |',
    '|# . .|. # .|',
    '|     |     |',
    '|. . .|. . .|',
    '+ ----+-----+',
    '|. . .|. # .|',
    '|     |     |',
    '|. # . . . .|',
    '+-----+---- +',
    '|. . #|. . .|',
    '|     |     |',
    '|# T .|. # .|',
    '|     |     |',
    '|S . . . . .|',
    '+-----+-----+');
  SQUARES = 40;
  ACTIONS = 5;            // up, right, down, left, sit still
  DX: array[0..4] of integer = (0, 1, 0, -1, 0);
  DY: array[0..4] of integer = (-1, 0, 1, 0, 0);
  PIXELS = 64;            // 8x8, every one uniform between -1 and 1: walls and TV alike
  BATCH = 32;

  HIDDEN = 64;
  SYNC = 25;              // steps between copies to the target network
  GAMMA = 0.95;
  EPSILON = 0.1;          // share of random moves, from start to end
  RATE = 0.01;            // Adam, the robot's network
  PREDICT = 0.02;         // Adam, the predictor
  HOPE = 8;               // the pay it expects from moves it never tried: the network learns the difference to this
  TRAIN = 4;              // lessons of the robot's network per step
  REVIEW = 8;             // the predictor learns from the newest look and this many remembered ones

type
  TPicture = array[0..PIXELS - 1] of TNeuralFloat;
  TArm = (static, frozen, none, walker);
  TMemory = record s, a, n: integer; p: TPicture; end;
  // What the page replays. Squares and Pay have one byte per step; a picture has two pixels per byte.
  TDiary = record Squares, Pay, Guesses, TVPictures: string; end;

const
  NAMES: array[TArm] of string = ('static', 'frozen', 'none', 'random');

var
  Steps: integer = 4000;
  Row, Col: array[0..SQUARES - 1] of integer;
  Index: array[0..ROWS - 1, 0..COLS - 1] of integer;
  Start, TV: integer;
  Q, Target, Predictor: TNNet;
  Inp, Tgt, PInp, PTgt: TNNetVolume;
  Mem: array of TMemory;
  Diaries: array[TArm] of TDiary;
  WallPictures: string;   // for the page, as in the house of the frozen TV
  Noise: QWord;           // the static has its own random numbers, so the twins get the same luck

procedure ReadHouse();
var r, c, n: integer; h: char;
begin
  n := 0;
  for r := 0 to ROWS - 1 do for c := 0 to COLS - 1 do
  begin
    h := HOUSE[2 * r + 1][2 * c + 2];
    Index[r, c] := -1;
    if h = '#' then continue;
    Index[r, c] := n; Row[n] := r; Col[n] := c;
    if h = 'S' then Start := n;
    if h = 'T' then TV := n;
    Inc(n);
  end;
  if n <> SQUARES then raise Exception.Create('squares: ' + IntToStr(n));
end;

function Walk(s, a: integer): integer;
var r, c: integer;
begin
  r := Row[s]; c := Col[s];
  if (a = 4) or (HOUSE[2 * r + 1 + DY[a]][2 * c + 2 + DX[a]] <> ' ') then Exit(s);   // a wall
  Result := Index[r + DY[a], c + DX[a]];
  if Result < 0 then Result := s;                                                  // furniture
end;

function Pixel(): TNeuralFloat;
begin
  Noise := Noise xor (Noise shl 13); Noise := Noise xor (Noise shr 7); Noise := Noise xor (Noise shl 17);
  Result := (Noise shr 40) / (1 shl 24) * 2 - 1;
end;

procedure Draw(out p: TPicture);
var i: integer;
begin
  for i := 0 to PIXELS - 1 do p[i] := Pixel();
end;

function BuildNet(Inputs, Outputs: integer; LearningRate: double): TNNet;
var i: integer;
begin
  Result := TNNet.Create();
  Result.AddLayer(TNNetInput.Create(1, 1, Inputs));
  Result.AddLayer(TNNetFullConnect.Create(HIDDEN, 1));
  Result.AddLayer(TNNetFullConnectLinear.Create(1, 1, Outputs, 1));
  Result.SetL2Decay(0);
  Result.SetBatchUpdate(True);
  Result.SetLearningRate(LearningRate, 0);
  for i := 0 to Result.GetLastLayerIdx do Result.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

function Best(NN: TNNet; s: integer): integer;
var i: integer; o: TNNetVolume;
begin
  Inp.Fill(0); Inp.FData[s] := 1;
  NN.Compute(Inp);
  o := NN.GetLastLayer.Output; Result := 0;
  for i := 1 to ACTIONS - 1 do if o.FData[i] > o.FData[Result] then Result := i;
end;

// How wrong the predictor is about a picture: 0 is a perfect guess, plain gray scores 1 on average.
function Surprise(s, a: integer; const p: TPicture): double;
var i: integer;
begin
  PInp.Fill(0); PInp.FData[s * ACTIONS + a] := 1;
  Predictor.Compute(PInp);
  Result := 0;
  for i := 0 to PIXELS - 1 do Result := Result + 3 * Sqr(Predictor.GetLastLayer.Output.FData[i] - p[i]) / PIXELS;
end;

procedure Finish(NN: TNNet; Count: integer);
begin
  NN.MulDeltas(1 / Count);
  NN.CalcAdamDelta();
  NN.UpdateWeightsAdam();
end;

procedure Lesson(const m: TMemory);
var i: integer;
begin
  Surprise(m.s, m.a, m.p);
  for i := 0 to PIXELS - 1 do PTgt.FData[i] := m.p[i];
  Predictor.Backpropagate(PTgt);
end;

procedure Learn(Newest, Count: integer);
var b, k, a: integer; y: TNeuralFloat; m: ^TMemory;
begin
  Predictor.ClearDeltas();
  Lesson(Mem[Newest]);
  for b := 1 to REVIEW do Lesson(Mem[Random(Count)]);
  Finish(Predictor, 1 + REVIEW);
  if Count < BATCH then Exit;
  for k := 1 to TRAIN do
  begin
    Q.ClearDeltas();
    for b := 1 to BATCH do
    begin
      m := @Mem[Random(Count)];
      a := Best(Q, m^.n);                                 // double Q-learning
      Best(Target, m^.n);                                 // the pay of a memory is what it would surprise it today
      y := Surprise(m^.s, m^.a, m^.p) + GAMMA * (HOPE + Target.GetLastLayer.Output.FData[a]) - HOPE;
      Best(Q, m^.s);
      Tgt.Copy(Q.GetLastLayer.Output);
      Tgt.FData[m^.a] := y;
      Q.Backpropagate(Tgt);
    end;
    Finish(Q, BATCH);
  end;
end;

function RoomOf(s: integer): integer;
begin
  if Row[s] > 4 then Result := 1 + Ord(Col[s] > 2)
  else if Row[s] > 2 then Result := 3 + Ord(Col[s] < 3)
  else Result := 5 + Ord(Col[s] > 2);
end;

function PackedPicture(const Picture: TPicture): string;
var i: integer;

  function Level(Value: TNeuralFloat): integer;      // from 0, black, to 15, white
  begin
    Result := Max(0, Min(15, Round(7.5 + 7.5 * Value)));
  end;

begin
  SetLength(Result, PIXELS div 2);
  for i := 0 to PIXELS div 2 - 1 do Result[i + 1] := Chr(16 * Level(Picture[2 * i]) + Level(Picture[2 * i + 1]));
end;

// Call it before the predictor learns from the look: its output is still the guess.
procedure WriteDiary(var Diary: TDiary; Square: integer; Pay: double; const Seen: TPicture);
var Guess: TPicture;
begin
  Move(Predictor.GetLastLayer.Output.FData[0], Guess, SizeOf(Guess));
  Diary.Squares := Diary.Squares + Chr(Square);
  Diary.Pay := Diary.Pay + Chr(Max(0, Min(255, Round(100 * Pay))));
  Diary.Guesses := Diary.Guesses + PackedPicture(Guess);
  if Square = TV then Diary.TVPictures := Diary.TVPictures + PackedPicture(Seen);
end;

procedure Live(Seed: integer; Arm: TArm);
var
  Wall: array[0..SQUARES - 1] of TPicture; Seen: array[0..SQUARES - 1] of boolean; Rooms: set of 1..6;
  t, s, a, n, i, looks, late, found, room, last: integer; e, early, wage: double; p: TPicture;
begin
  RandSeed := 1000 + Seed; Noise := 88172645463325252 + QWord(Seed) * 1000003;
  for i := 1 to 100 do Pixel();
  Q := BuildNet(SQUARES, ACTIONS, RATE); Target := BuildNet(SQUARES, ACTIONS, RATE); Target.CopyWeights(Q);
  Predictor := BuildNet(SQUARES * ACTIONS, PIXELS, PREDICT);
  for i := 0 to SQUARES - 1 do begin Draw(Wall[i]); Seen[i] := false; end;
  Draw(p); if Arm in [static, frozen] then Wall[TV] := p;  // both TVs start with the same picture
  if Arm = frozen then for i := 0 to SQUARES - 1 do WallPictures := WallPictures + PackedPicture(Wall[i]);
  s := Start; Seen[s] := true; found := 1; Rooms := [1]; last := 0; looks := 0; late := 0; early := 0; wage := 0;
  for t := 1 to Steps do
  begin
    if (Random < EPSILON) or (Arm = walker) then a := Random(ACTIONS) else a := Best(Q, s);
    n := Walk(s, a);
    p := Wall[n];
    if (Arm = static) and (n = TV) and (looks > 0) then Draw(p);
    e := Surprise(s, a, p);
    WriteDiary(Diaries[Arm], n, e, p);
    if t <= Steps div 10 then early := early + e / (Steps div 10);
    if t > Steps - Steps div 10 then wage := wage + e / (Steps div 10);
    Mem[t - 1].s := s; Mem[t - 1].a := a; Mem[t - 1].n := n; Mem[t - 1].p := p;
    if Arm <> walker then
    begin
      Learn(t - 1, t);
      if (t - 1) mod SYNC = 0 then Target.CopyWeights(Q);
    end;
    s := n; room := RoomOf(s); Include(Rooms, room);
    if (room = 6) and (last = 0) then last := t;
    if s = TV then begin Inc(looks); if t > Steps div 2 then Inc(late); end;
    if not Seen[s] then begin Seen[s] := true; Inc(found); end;
  end;
  n := 0; for i := 1 to 6 do if i in Rooms then Inc(n);
  Write(NAMES[Arm]:7, found:9, n:7);
  if last > 0 then Write(last:12) else Write('never':12);
  WriteLn(100 * late / (Steps - Steps div 2):12:0, ' %', 100 * early:12:0, 100 * wage:12:0);
  Q.Free; Target.Free; Predictor.Free;
end;

function PageData(): string;
var Lines, Rooms, Robots: string; i: integer; Arm: TArm;
begin
  Lines := ''; Rooms := ''; Robots := '';
  for i := 0 to High(HOUSE) do AddItem(Lines, JsonText(HOUSE[i]));
  for i := 0 to SQUARES - 1 do AddItem(Rooms, IntToStr(RoomOf(i)));
  for Arm := Low(TArm) to High(TArm) do with Diaries[Arm] do
    AddItem(Robots, JsonText(NAMES[Arm]) + ':{"squares":' + JsonBytes(Squares) + ',"pay":' + JsonBytes(Pay) + '}');
  Result := '{"house":[' + Lines + '],"rooms":[' + Rooms + '],"robots":{' + Robots + '},"walls":' + JsonBytes(WallPictures) +
    ',"static":' + JsonBytes(Diaries[static].TVPictures) + ',"guesses":[' + JsonBytes(Diaries[static].Guesses) + ',' +
    JsonBytes(Diaries[frozen].Guesses) + ']}';
end;

var
  Arm: TArm; Seed: integer;
begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1); Steps := Max(100, StrToIntDef(ParamStr(2), Steps));
  ReadHouse(); SetLength(Mem, Steps);              // it remembers its whole life
  Inp := TNNetVolume.Create(1, 1, SQUARES); Tgt := TNNetVolume.Create(1, 1, ACTIONS);
  PInp := TNNetVolume.Create(1, 1, SQUARES * ACTIONS); PTgt := TNNetVolume.Create(1, 1, PIXELS);
  WriteLn('Seed ', Seed, ', ', Steps, ' steps. The TV is 2 steps from the start, the last room 20. Pay: 100 is a plain gray guess.');
  WriteLn('robot':7, 'squares':9, 'rooms':7, 'last room':12, 'late at TV':14, 'first pay':12, 'last pay':12);
  for Arm := Low(TArm) to High(TArm) do Live(Seed, Arm);
  Inp.Free; Tgt.Free; PInp.Free; PTgt.Free;
  SavePage('CuriousRobot.html', PageText('A curious robot finds a TV', 'robotView', PageData()));
  Write('Press ENTER to quit'); ReadLn;
end.
