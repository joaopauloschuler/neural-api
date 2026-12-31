program CuriousRobot;
(*
CuriousRobot: a robot must explore a house that it does not know, and nobody can tell it where to go. So it gets a reward
for surprise, whenever it guesses wrongly what it will see next. That drives it to new rooms, until it finds a flickering
TV, which nobody can guess: the "noisy TV problem" (Burda, Edwards, Pathak, Storkey, Darrell, Efros 2018, "Large-Scale
Study of Curiosity-Driven Learning").

A house has 40 squares in six rooms, one behind the other, and every square has its own fixed picture of 8x8 random
pixels. A predictor network guesses the next picture from the square and the move; its squared error is the only reward
of a second network, a small double DQN that picks the moves.

Four robots start with the same weights and the same luck. The green robot has no TV. The orange robot has a flickering TV
near the start, with fresh random pixels at every look. The blue robot has a TV with a still picture, the first one that
the orange robot sees. The fourth robot has no TV and walks at random.

Usage: CuriousRobot [SEED [STEPS]]      (1 and 4000)
Writes CuriousRobot.html, a page that replays the walks of the first three robots.

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R robotview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage;

const
  COLS = 6;
  ROWS = 8;
  // S start, T the square in front of the TV, # furniture; - and | are walls. The farthest room is at the top right.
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
  HOPE = 8;               // the reward it expects from moves it never tried: the network learns the difference to this
  TRAIN = 4;              // lessons of the robot's network per step
  REVIEW = 8;             // the predictor learns from the newest look and this many remembered ones

type
  TPicture = array[0..PIXELS - 1] of TNeuralFloat;
  TRobot = (green, orange, blue, walker);
  TMemory = record s, a, n: integer; p: TPicture; end;
  // What the page replays. Squares and Rewards have one byte per step; a picture has two pixels per byte.
  TDiary = record Squares, Rewards, Guesses, TVPictures: string; end;
  // FarthestAt is the step at which the robot reached the farthest room, or 0. TimeAtTV is a share of all steps.
  TResult = record Found, FarthestAt: integer; TimeAtTV, FirstLook, LastLooks: double; end;

const
  NAMES: array[TRobot] of string = ('green', 'orange', 'blue', 'random');
  FARTHEST_ROOM = 6;
  LAST_LOOKS = 10;        // the last looks at the TV, for an average of their rewards
  TITLE = 'Will a curious robot see the whole house?';
  PROBLEM = 'A robot must explore a house that it does not know, and nobody can tell it where to go. So it gets a reward for surprise: ' +
    'the worse it guesses what it will see next, the higher the reward. What it knows brings hardly any, so it should go on to new rooms. ' +
    'But what if it finds a flickering TV, which nobody can guess?';

var
  Steps: integer = 4000;
  Row, Col: array[0..SQUARES - 1] of integer;
  Index: array[0..ROWS - 1, 0..COLS - 1] of integer;
  Start, TV: integer;
  Q, Target, Predictor: TNNet;
  Inp, Tgt, PInp, PTgt: TNNetVolume;
  Mem: array of TMemory;
  Diaries: array[TRobot] of TDiary;
  Results: array[TRobot] of TResult;
  WallPictures: string;   // for the page, as in the house of the blue robot
  Noise: QWord;           // the pictures have their own random numbers, so all robots get the same luck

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
      Best(Target, m^.n);                                 // the reward of a memory is what it would surprise it today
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
procedure WriteDiary(var Diary: TDiary; Square: integer; Reward: double; const Seen: TPicture);
var Guess: TPicture;
begin
  Move(Predictor.GetLastLayer.Output.FData[0], Guess, SizeOf(Guess));
  Diary.Squares := Diary.Squares + Chr(Square);
  Diary.Rewards := Diary.Rewards + Chr(Max(0, Min(255, Round(100 * Reward))));
  Diary.Guesses := Diary.Guesses + PackedPicture(Guess);
  if Square = TV then Diary.TVPictures := Diary.TVPictures + PackedPicture(Seen);
end;

function ReadResult(const Diary: TDiary): TResult;
var Seen: set of 0..SQUARES - 1; Looks: array of integer; t, s, i: integer;
begin
  Result := Default(TResult); Seen := [Start]; Looks := nil;
  for t := 1 to Length(Diary.Squares) do
  begin
    s := Ord(Diary.Squares[t]); Include(Seen, s);
    if (RoomOf(s) = FARTHEST_ROOM) and (Result.FarthestAt = 0) then Result.FarthestAt := t;
    if s = TV then begin SetLength(Looks, Length(Looks) + 1); Looks[High(Looks)] := Ord(Diary.Rewards[t]); end;
  end;
  for s in Seen do Inc(Result.Found);
  if Looks = nil then Exit;
  Result.TimeAtTV := Length(Looks) / Steps;
  Result.FirstLook := Looks[0];
  s := Max(0, Length(Looks) - LAST_LOOKS);
  for i := s to High(Looks) do Result.LastLooks := Result.LastLooks + Looks[i] / (Length(Looks) - s);
end;

procedure Live(Seed: integer; Robot: TRobot);
var
  Wall: array[0..SQUARES - 1] of TPicture;
  t, s, a, n, i, looks: integer; p: TPicture;
begin
  if Robot = walker then WriteLn('  A fourth robot walks ', Steps, ' steps at random, without a TV ...')
  else WriteLn('  The ', NAMES[Robot], ' robot walks ', Steps, ' steps ...');
  Flush(Output);
  RandSeed := 1000 + Seed; Noise := 88172645463325252 + QWord(Seed) * 1000003;
  for i := 1 to 100 do Pixel();
  Q := BuildNet(SQUARES, ACTIONS, RATE); Target := BuildNet(SQUARES, ACTIONS, RATE); Target.CopyWeights(Q);
  Predictor := BuildNet(SQUARES * ACTIONS, PIXELS, PREDICT);
  for i := 0 to SQUARES - 1 do Draw(Wall[i]);
  Draw(p); if Robot in [orange, blue] then Wall[TV] := p;  // both TVs start with the same picture
  if Robot = blue then for i := 0 to SQUARES - 1 do WallPictures := WallPictures + PackedPicture(Wall[i]);
  s := Start; looks := 0;
  for t := 1 to Steps do
  begin
    if (Random < EPSILON) or (Robot = walker) then a := Random(ACTIONS) else a := Best(Q, s);
    n := Walk(s, a);
    p := Wall[n];
    if (Robot = orange) and (n = TV) and (looks > 0) then Draw(p);
    WriteDiary(Diaries[Robot], n, Surprise(s, a, p), p);
    Mem[t - 1].s := s; Mem[t - 1].a := a; Mem[t - 1].n := n; Mem[t - 1].p := p;
    if Robot <> walker then
    begin
      Learn(t - 1, t);
      if (t - 1) mod SYNC = 0 then Target.CopyWeights(Q);
    end;
    s := n;
    if s = TV then Inc(looks);
  end;
  Results[Robot] := ReadResult(Diaries[Robot]);
  Q.Free; Target.Free; Predictor.Free;
end;

// True if the flickering TV kept the orange robot much longer than the still picture kept the blue one.
function IsHeld(): boolean;
begin
  Result := (Results[orange].TimeAtTV >= 0.2) and (Results[orange].TimeAtTV > 2 * Results[blue].TimeAtTV);
end;

function FollowsText(): string;
begin
  if not IsHeld() then
    Exit('This run does not show it clearly. Expected: the orange robot stays at the flickering TV, and the blue robot soon walks on.');
  if Results[green].FarthestAt > 0 then Result := 'A reward for surprise makes a robot explore, but it also' else Result := 'A reward for surprise also';
  Result := Result + ' rewards noise that nobody can learn. ';
  if Results[orange].FarthestAt = 0 then Result := Result + 'A flickering TV can keep the robot from the rest of the house.'
  else Result := Result + 'A flickering TV can take much of the robot''s time.';
end;

function ArrivalText(const R: TResult; const Room: string): string;
begin
  if R.FarthestAt > 0 then Result := Format('reached %s at step %d', [Room, R.FarthestAt])
  else Result := Format('did not reach %s in %d steps', [Room, Steps]);
end;

procedure TellProblem();
begin
  WriteLn(TITLE);
  WriteLn(LineEnding, 'The problem');
  Say('  ', PROBLEM);
  WriteLn(LineEnding, 'The practice (about half a minute)');
  Say('  ', Format('The house has %d squares in 6 rooms, one behind the other. Each square has its own picture of %d grey pixels. ' +
    'A robot is a pair of small neural networks. One guesses the picture that comes next: the worse the guess, the higher the reward. ' +
    'The other picks the next step and learns what brings rewards. Both learn while the robot walks.', [SQUARES, PIXELS]));
  WriteLn;
  WriteLn('    green    has no TV');
  WriteLn('    orange   has a flickering TV near the start: a new picture at every look');
  WriteLn('    blue     has a TV with a still picture there: the same at every look');
  WriteLn;
end;

procedure TellResults();
var Robot: TRobot; Farthest, Time: string;
begin
  WriteLn(LineEnding, 'The test');
  Say('  ', Format('Who has explored the house after %d steps, and who sat in front of the TV?', [Steps]));
  WriteLn;
  WriteLn('             squares    farthest room    time in front');
  WriteLn('    robot    seen       reached at       of the TV');
  for Robot in TRobot do with Results[Robot] do
  begin
    Farthest := 'never'; Time := '-';
    if FarthestAt > 0 then Farthest := 'step ' + IntToStr(FarthestAt);
    if Robot in [orange, blue] then Time := Format('%.0f %%', [100 * TimeAtTV]);
    WriteLn(Format('    %-9s%-11s%-17s%s', [NAMES[Robot], Format('%d of %d', [Found, SQUARES]), Farthest, Time]));
  end;
  WriteLn;
  Say('  ', 'Without a TV, the green robot ' + ArrivalText(Results[green], 'the farthest room') + '. The robot that walks at random ' + ArrivalText(Results[walker], 'it') +
    '. How soon they get there depends much on luck.');
  WriteLn;
  Say('  ', 'The reward for a look at the TV (0 is for a perfect guess, about 100 for a plain grey one, from a robot that has no idea):');
  for Robot := orange to blue do with Results[Robot] do
    if TimeAtTV = 0 then WriteLn(Format('    %-9sit never looked', [NAMES[Robot]]))
    else WriteLn(Format('    %-9s%.0f at its first look, %.0f on average at its last %d looks', [NAMES[Robot], FirstLook, LastLooks, Min(LAST_LOOKS, Round(TimeAtTV * Steps))]));
  if IsHeld() and (Results[orange].LastLooks > 50) and (Results[blue].LastLooks < 30) then
  begin
    WriteLn;
    Say('  ', 'Why the orange robot sat there so long: nobody can guess flicker, so each look brings a high reward again. ' +
      'The blue robot learned its still picture, so the TV brings it hardly any reward any more.');
  end;
  WriteLn(LineEnding, 'What follows');
  Say('  ', FollowsText());
  WriteLn(LineEnding, 'On the page you watch the green robot first, then the orange and the blue one.');
end;

function PageData(): string;
var Lines, Rooms, Robots: string; i: integer; Robot: TRobot;
begin
  Lines := ''; Rooms := ''; Robots := '';
  for i := 0 to High(HOUSE) do AddItem(Lines, JsonText(HOUSE[i]));
  for i := 0 to SQUARES - 1 do AddItem(Rooms, IntToStr(RoomOf(i)));
  for Robot := green to blue do with Diaries[Robot] do
  begin
    if Robot <> orange then SetLength(TVPictures, Min(Length(TVPictures), PIXELS div 2));   // the same at every look
    AddItem(Robots, JsonText(NAMES[Robot]) + ':{"squares":' + JsonBytes(Squares) + ',"rewards":' + JsonBytes(Rewards) +
      ',"guesses":' + JsonBytes(Guesses) + ',"tvPictures":' + JsonBytes(TVPictures) + '}');
  end;
  Result := '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) + ',"follows":' + JsonText(FollowsText()) +
    ',"randomFarthestAt":' + IntToStr(Results[walker].FarthestAt) + ',"house":[' + Lines + '],"rooms":[' + Rooms +
    '],"robots":{' + Robots + '},"walls":' + JsonBytes(WallPictures) + '}';
end;

var
  Robot: TRobot; Seed: integer;
begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1); Steps := Max(100, StrToIntDef(ParamStr(2), Steps));
  ReadHouse(); SetLength(Mem, Steps);              // it remembers its whole life
  Inp := TNNetVolume.Create(1, 1, SQUARES); Tgt := TNNetVolume.Create(1, 1, ACTIONS);
  PInp := TNNetVolume.Create(1, 1, SQUARES * ACTIONS); PTgt := TNNetVolume.Create(1, 1, PIXELS);
  TellProblem();
  for Robot in TRobot do Live(Seed, Robot);
  TellResults();
  Inp.Free; Tgt.Free; PInp.Free; PTgt.Free;
  SavePage('CuriousRobot.html', PageText(TITLE, 'robotView', PageData()));
  Write('Press ENTER to quit'); ReadLn;
end.
