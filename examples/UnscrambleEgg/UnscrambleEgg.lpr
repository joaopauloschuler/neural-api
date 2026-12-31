program UnscrambleEgg;
(*
UnscrambleEgg: nobody can unscramble an egg. But if the egg is as thick as honey, stirring backwards undoes stirring, if one turns the
whisks back in the right order. The mess does not show this order.

The egg lies in a round pan. Four whisks stir it one at a time, each to the left or to the right. A small convolutional network sees only a
picture of the mess. It learns one thing: which turn came last (eight answers), or that the egg is whole (a ninth one). To get an egg back
it looks, the program turns that whisk back, and it looks again; it has no memory of what it did.

The flow is the "blinking rotlet" of Meleshko and Aref (1996), exact Stokes flow with no slip at the wall; here a whisk pulls on a ring
of radius RING, not on a point. One table says for each place in the pan where it was before a whisk turned left; the other whisks and
the right turns are the same table, turned or in a mirror. Pictures are never smeared: each point is traced back to the whole egg.

It writes the page UnscrambleEgg.html, where the visitor stirs and the network gets the egg back. eggview.js and eggview.css draw it. After a
change to one of them, run this and build again with lazbuild -B or fpc -B:  fpcres -of res -o eggview.res eggview.rc

Usage: UnscrambleEgg [PICTURES]      (default 400000)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R eggview.res}

uses
  {$IFDEF UNIX}cthreads,{$ENDIF}
  Classes, SysUtils, Math, neuralnetwork, neuralvolume, neuralthread, examplepage, examplenet;

const
  TITLE = 'Can you unscramble an egg?';
  PROBLEM = 'Nobody can unscramble an egg. But if the egg is as thick as honey, stirring backwards undoes stirring. ' +
    'One must only turn the whisks back in the right order, and in the mess nobody can see this order.';
  PLACE = 0.55; RING = 0.16;            // of a whisk: distance from the middle, radius (the pan's radius is 1)
  TURNING = 0.65;                       // one turn: the ring goes round by TURNING / RING^2 = 25 radians
  YOLK = 0.6;                           // radius
  CELLS = 512;                          // the table: along each side
  SIGHT = 32; FINE = 3;                 // the picture: 32 x 32 points, each the mean of 3 x 3 places
  WHOLE = 8;                            // turns are 0..7: whisk * 2 + 1 to the left, whisk * 2 to the right; "xor 1" undoes a turn
  DEEPEST = 14;                         // turns in a lesson
  EGGS = 200;                           // in each line of the test
  DEEP: array[0..4] of integer = (4, 8, 10, 12, 15);   // turns in the eggs of each line
  WORKERS = 4; BATCH = 128; RATE = 0.001;

type
  TPlace = record x, y: single; end;
  TPlaces = array of TPlace;
  TStir = record N: integer; T: array[0..99] of byte; end;     // the turns in an egg, the oldest first
  TResult = record Named: integer; Back, Slips: array[boolean] of integer; end;     // eggs; True: the answers are drawn by lot
  TResults = array[0..High(DEEP)] of TResult;
  TView = array[0..SIGHT * SIGHT - 1] of single;               // the share of yolk

  TSchool = class
    Net: TNNet;
    Clones: array[0..WORKERS - 1] of TNNet;
    Dice: array[0..WORKERS - 1] of QWord;
    constructor Create;
    procedure Practise(Index, Threads: integer);
    procedure Learn(LearningRate: double);
  end;

var
  Table: TPlaces;                       // where a place was before whisk 0 turned left
  Pan: TPlaces; Dot: array of integer;  // the places in a picture, and the point of the picture each belongs to
  Luck: QWord = 88172645463325252;      // the dice of the tests

function Roll(var Dice: QWord; N: integer): integer;
begin
  Dice := Dice xor (Dice shl 13); Dice := Dice xor (Dice shr 7); Dice := Dice xor (Dice shl 17);
  Result := (Dice shr 20) mod QWord(N);
end;

// ---- the egg -----------------------------------------------------------------------------------------------------------------

// The speed of the egg while whisk 0 turns left. The stream function is
// F(r) - ln D + (1 - R) (1 - PLACE^2 R) / D, with F = ln(r^2) outside the ring and r^2 / RING^2 inside.
procedure Speed(x, y: double; out u, v: double);
var R, D, N, Dx, Dy, Q, F: double;
begin
  R := x * x + y * y; D := Sqr(1 - PLACE * x) + Sqr(PLACE * y); N := (1 - R) * (1 - Sqr(PLACE) * R);
  Dx := -2 * PLACE * (1 - PLACE * x); Dy := 2 * Sqr(PLACE) * y; Q := 4 * Sqr(PLACE) * R - 2 * (1 + Sqr(PLACE));
  F := 2 / Max(Sqr(x - PLACE) + y * y, RING * RING);
  u := -(F * y - Dy / D + y * Q / D - N * Dy / (D * D));
  v := F * (x - PLACE) - Dx / D + x * Q / D - N * Dx / (D * D);
end;

procedure Prepare();
var i, j, k, n, Steps: integer; x, y, r, h, a, b, c, d, e, f, g, l: double;
begin
  SetLength(Table, Sqr(CELLS + 1));
  for j := 0 to CELLS do for i := 0 to CELLS do
  begin
    x := 2 * i / CELLS - 1; y := 2 * j / CELLS - 1; r := Max(1, Hypot(x, y)); x := x / r; y := y / r;
    Steps := 20 + Round(10 * TURNING / Max(Sqr(x - PLACE) + y * y, RING * RING)); h := -TURNING / 2 / Steps;
    for k := 1 to Steps do                                     // Runge and Kutta, backwards in time
    begin
      Speed(x, y, a, b); Speed(x + h / 2 * a, y + h / 2 * b, c, d); Speed(x + h / 2 * c, y + h / 2 * d, e, f); Speed(x + h * e, y + h * f, g, l);
      x := x + h / 6 * (a + 2 * c + 2 * e + g); y := y + h / 6 * (b + 2 * d + 2 * f + l);
    end;
    Table[j * (CELLS + 1) + i].x := x; Table[j * (CELLS + 1) + i].y := y;
  end;
  n := 0; SetLength(Pan, Sqr(SIGHT * FINE)); SetLength(Dot, Length(Pan));
  for j := 0 to SIGHT * FINE - 1 do for i := 0 to SIGHT * FINE - 1 do
  begin
    x := (i + 0.5) / (SIGHT * FINE) * 2 - 1; y := 1 - (j + 0.5) / (SIGHT * FINE) * 2;
    if x * x + y * y >= 1 then continue;
    Pan[n].x := x; Pan[n].y := y; Dot[n] := (j div FINE) * SIGHT + i div FINE; Inc(n);
  end;
  SetLength(Pan, n); SetLength(Dot, n);
end;

// Moves places back to where they were before turn T.
procedure Before(T: integer; var P: TPlaces);
const Co: array[0..3] of single = (1, 0, -1, 0); Si: array[0..3] of single = (0, 1, 0, -1);
var i, a, b: integer; x, y, u, v, c, s, Side: single; Q, W: ^TPlace;
begin
  c := Co[T shr 1]; s := Si[T shr 1]; Side := 2 * (T and 1) - 1;
  for i := 0 to High(P) do
  begin
    Q := @P[i];
    x := (c * Q^.x + s * Q^.y + 1) * (CELLS / 2); y := ((c * Q^.y - s * Q^.x) * Side + 1) * (CELLS / 2);
    a := Min(Max(Trunc(x), 0), CELLS - 1); b := Min(Max(Trunc(y), 0), CELLS - 1); x := x - a; y := y - b;
    W := @Table[b * (CELLS + 1) + a];
    u := (1 - y) * ((1 - x) * W[0].x + x * W[1].x) + y * ((1 - x) * W[CELLS + 1].x + x * W[CELLS + 2].x);
    v := ((1 - y) * ((1 - x) * W[0].y + x * W[1].y) + y * ((1 - x) * W[CELLS + 1].y + x * W[CELLS + 2].y)) * Side;
    Q^.x := c * u - s * v; Q^.y := s * u + c * v;
  end;
end;

procedure Look(const P: TPlaces; out V: TView);
var i: integer;
begin
  FillChar(V, SizeOf(V), 0);
  for i := 0 to High(P) do if Sqr(P[i].x) + Sqr(P[i].y) < YOLK * YOLK then V[Dot[i]] := V[Dot[i]] + 1 / (FINE * FINE);
end;

procedure LookAt(const S: TStir; out V: TView);
var P: TPlaces; i: integer;
begin
  P := Copy(Pan);
  for i := S.N - 1 downto 0 do Before(S.T[i], P);
  Look(P, V);
end;

// One more turn; if it undoes the last one, the egg is as it was before.
procedure Turn(var S: TStir; T: integer);
begin
  if (S.N > 0) and (S.T[S.N - 1] = T xor 1) then Dec(S.N) else begin S.T[S.N] := T; Inc(S.N); end;
end;

procedure Stir(var S: TStir; N: integer; var Dice: QWord);
begin
  S.N := 0;
  while S.N < N do begin S.T[S.N] := Roll(Dice, 8); if (S.N = 0) or (S.T[S.N] <> S.T[S.N - 1] xor 1) then Inc(S.N); end;
end;

function LastTurn(const S: TStir): integer;
begin
  if S.N = 0 then Result := WHOLE else Result := S.T[S.N - 1];
end;

// ---- the network -------------------------------------------------------------------------------------------------------------

constructor TSchool.Create;
var i: integer;
begin
  RandSeed := 1; Net := TNNet.Create();
  Net.AddLayer(TNNetInput.Create(SIGHT, SIGHT, 1));
  Net.AddLayer(TNNetConvolutionReLU.Create(16, 5, 2, 2));
  Net.AddLayer(TNNetConvolutionReLU.Create(32, 3, 1, 2));
  Net.AddLayer(TNNetConvolutionReLU.Create(32, 3, 1, 2));
  Net.AddLayer(TNNetFullConnectReLU.Create(32));
  Net.AddLayer(TNNetFullConnectLinear.Create(WHOLE + 1));
  Net.AddLayer(TNNetSoftMax.Create(1));                        // 1: the slope of the cross entropy, found - wished
  Net.SetL2Decay(0); Net.SetBatchUpdate(True);
  for i := 0 to Net.GetLastLayerIdx() do Net.Layers[i].InitAdam(0.9, 0.999, 1E-8);
  for i := 0 to WORKERS - 1 do
  begin
    Clones[i] := Net.Clone(); Clones[i].SetBatchUpdate(True); Clones[i].SetL2Decay(0); Clones[i].SetLearningRate(1, 0);
    Dice[i] := QWord(362436069362436069) * (i + 1);
  end;
end;

// Compute with a picture that is turned by Quarter quarters of the pan to the left. The pan looks the same after that, so it is as good a lesson.
procedure Ask(Net: TNNet; const V: TView; Quarter: integer = 0);
var i, j, x, y, k, h: integer; Input: TNNetVolume;
begin
  Input := Net.Layers[0].Output;
  for j := 0 to SIGHT - 1 do for i := 0 to SIGHT - 1 do
  begin
    x := i; y := j;
    for k := 1 to Quarter do begin h := x; x := SIGHT - 1 - y; y := h; end;
    Input.FData[j * SIGHT + i] := 2 * V[y * SIGHT + x] - 0.5;
  end;
  Net.Compute(Input);
end;

// A thread's share of a batch. An egg is stirred DEEPEST times and traced back; without its first turns it is an egg that was
// stirred fewer times, with the same last turn. About every second one is a lesson, four times.
procedure TSchool.Practise(Index, Threads: integer);
var S: TStir; P: TPlaces; V: TView; Wish: TNNetVolume; i, Left: integer;

  procedure Lesson(Answer: integer);
  var q: integer;
  begin
    Look(P, V);
    for q := 0 to 3 do
    begin
      Ask(Clones[Index], V, q); Wish.Fill(0);
      Wish.FData[IfThen(Answer = WHOLE, WHOLE, (Answer + 2 * q) and 7)] := 1;
      Clones[Index].Backpropagate(Wish);
    end;
    Dec(Left, 4);
  end;

begin
  Wish := TNNetVolume.Create(WHOLE + 1, 1, 1); Left := BATCH div WORKERS;
  Clones[Index].CopyWeights(Net); Clones[Index].ClearDeltas(); Clones[Index].ClearTime();
  while Left > 0 do
  begin
    Stir(S, DEEPEST, Dice[Index]); P := Copy(Pan);
    if Roll(Dice[Index], 2) = 0 then Lesson(WHOLE);
    for i := DEEPEST - 1 downto 0 do
      if Left > 0 then begin Before(S.T[i], P); if Roll(Dice[Index], 2) = 0 then Lesson(S.T[DEEPEST - 1]); end;
  end;
  Wish.Free;
end;

procedure TSchool.Learn(LearningRate: double);
var i: integer;
begin
  fNTL.StartProc(@Practise);
  Net.ClearDeltas(); Net.ClearTime();
  for i := 0 to WORKERS - 1 do Net.SumDeltas(Clones[i]);
  Net.SetLearningRate(LearningRate, 0); Net.CalcAdamDelta(); Net.UpdateWeightsAdam();
end;

// ---- the tests ----------------------------------------------------------------------------------------------------------------

// Look, turn back, look again, until the network says that it is whole. True if it is.
function GetsItBack(Net: TNNet; S: TStir; ByChance: boolean; out Wrong: integer): boolean;
var V: TView; Pecks, Answer: integer; x: double; Sure: TNNetVolume;
begin
  Wrong := 0;
  for Pecks := 1 to 4 * S.N do
  begin
    LookAt(S, V); Ask(Net, V); Sure := Net.GetLastLayer.Output;
    if not ByChance then Answer := Sure.GetClass()
    else begin x := Roll(Luck, 1000000) / 1E6; Answer := 0; while (Answer < WHOLE) and (x >= Sure.FData[Answer]) do begin x := x - Sure.FData[Answer]; Inc(Answer); end; end;
    if Answer = WHOLE then exit(S.N = 0);
    Inc(Wrong, Ord(Answer <> LastTurn(S)));
    Turn(S, Answer xor 1);
  end;
  Result := False;
end;

procedure Show(const S: TStir);                                // the egg as text
const INK: string = ' .:-=+*%@';
var V: TView; i, j: integer; Line: string;
begin
  LookAt(S, V);
  for j := 0 to SIGHT div 2 - 1 do
  begin
    Line := '   ';
    for i := 0 to SIGHT - 1 do Line := Line + INK[1 + Round(4 * (V[2 * j * SIGHT + i] + V[(2 * j + 1) * SIGHT + i]))];
    WriteLn(TrimRight(Line));
  end;
end;

// Named: the last turn is right at the first look. Back: whole again. Slips: whole again although an answer was wrong.
function Test(Net: TNNet): TResults;
var d, i, Wrong: integer; S: TStir; V: TView; Chance: boolean;
begin
  FillChar(Result, SizeOf(Result), 0);
  for d := 0 to High(DEEP) do for i := 1 to EGGS do with Result[d] do
  begin
    Stir(S, DEEP[d], Luck); LookAt(S, V); Ask(Net, V); Inc(Named, Ord(Net.GetLastLayer.Output.GetClass() = LastTurn(S)));
    for Chance := False to True do if GetsItBack(Net, S, Chance, Wrong) then begin Inc(Back[Chance]); Inc(Slips[Chance], Ord(Wrong > 0)); end;
  end;
end;

// ---- the words ----------------------------------------------------------------------------------------------------------------

function WholeEggs(const R: TResults; ByChance: boolean): integer;
var d: integer;
begin
  Result := 0;
  for d := 0 to High(DEEP) do Inc(Result, R[d].Back[ByChance]);
end;

function BeforeText(const R: TResults): string;
var Count: string;
begin
  if WholeEggs(R, True) = 0 then Count := 'none' else Count := IntToStr(WholeEggs(R, True));
  Result := Format('Before it practised, the network got %s of %d such eggs whole.', [Count, Length(DEEP) * EGGS]);
end;

function FollowsText(const R: TResults): string;
const ALL = Length(DEEP) * EGGS;
begin
  if 2 * WholeEggs(R, True) <= ALL then
    exit(Format('In this run the network got only %d of the %d eggs whole: it names a wrong turn too often.', [WholeEggs(R, True), ALL]));
  Result := Format('The network never learned to unscramble an egg. It learned only to name the last turn, and that was enough for %d of the %d eggs: ' +
    'once the last turn is undone, the turn before it is the last one.', [WholeEggs(R, True), ALL]);
end;

function LotsText(const R: TResults): string;
var d, Slips: integer;
begin
  Slips := 0;
  for d := 0 to High(DEEP) do Inc(Slips, R[d].Slips[False]);
  Result := Format('The network draws lots: an answer that it is 70 %% sure of comes 7 times out of 10. So %d eggs became whole; with always its surest answer, %d.',
    [WholeEggs(R, True), WholeEggs(R, False)]);
  if (Slips = 0) and (WholeEggs(R, True) > WholeEggs(R, False)) then
    Result := Result + ' With always the surest answer, no egg became whole after a mistake: the network turns the wrong whisk, turns it back, sees the same picture and makes the same mistake again.';
end;

procedure TellProblem();
var Egg: TStir;
begin
  WriteLn(TITLE);
  WriteLn(LineEnding, 'The problem');
  Say('  ', PROBLEM);
  Say('  ', 'This is an egg after 10 turns of four whisks. Dark signs are yolk:');
  Stir(Egg, 10, Luck); Show(Egg);
  WriteLn(LineEnding, 'The practice (some minutes)');
  Say('  ', Format('A small neural network gets such a picture, %d x %d points, and answers one question: which whisk turned last, and which way? Or is the egg whole?', [SIGHT, SIGHT]));
end;

procedure TellTest(const Untrained, Trained: TResults);
var d: integer;
begin
  WriteLn(LineEnding, 'The test');
  Say('  ', Format('The network gets %d new eggs for each number of turns. It names the last turn, the program turns that whisk back, and the network looks again, until it says that the egg is whole.', [EGGS]));
  Say('  ', Format('The table counts eggs; %d is the best.', [EGGS]));
  WriteLn;
  WriteLn('    turns in   last turn named     egg whole   of these, with a       whole with always');
  WriteLn('    the egg    at the first look   again       wrong answer between   the surest answer');
  for d := 0 to High(DEEP) do with Trained[d] do
    WriteLn(Format('    %5d %15d %15d %15d %21d', [DEEP[d], Named, Back[True], Slips[True], Back[False]]));
  WriteLn;
  Say('  ', BeforeText(Untrained) + Format(' It never practised with more than %d turns.', [DEEPEST]));
  WriteLn;
  Say('  ', LotsText(Trained));
  WriteLn(LineEnding, 'What follows');
  Say('  ', FollowsText(Trained));
  WriteLn(LineEnding, 'On the page you see it turn by turn, and then you stir an egg yourself.');
end;

procedure WritePage(Net: TNNet; const Untrained, Trained: TResults);
var d: integer; Tested: string;
begin
  Tested := '';
  for d := 0 to High(DEEP) do AddItem(Tested, Format('[%d,%d]', [DEEP[d], Trained[d].Back[True]]));
  SavePage('UnscrambleEgg.html', PageText(TITLE, 'eggView', '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) + ',"before":' + JsonText(BeforeText(Untrained)) +
    ',"follows":' + JsonText(FollowsText(Trained)) + ',"place":' + JsonNumber(PLACE, 6) + ',"ring":' + JsonNumber(RING, 6) +
    ',"turning":' + JsonNumber(TURNING, 6) + ',"yolk":' + JsonNumber(YOLK, 6) + Format(',"cells":%d,"sight":%d,"fine":%d,"practised":%d,"eggs":%d,"tested":[%s],"net":%s}',
    [CELLS, SIGHT, FINE, DEEPEST, EGGS, Tested, JsonNet(Net)]), 'exampleNet'));
end;

var
  School: TSchool; Step, Steps: integer; Untrained, Trained: TResults;
begin
  Steps := StrToIntDef(ParamStr(1), 400000) div BATCH;
  NeuralThreadListCreate(WORKERS); Prepare(); School := TSchool.Create;
  TellProblem();
  Untrained := Test(School.Net);
  Say('  ', Format('It practises with %d pictures of eggs after 0 to %d turns.', [Steps * BATCH, DEEPEST]));
  for Step := 0 to Steps - 1 do
  begin
    if Step * 4 div Steps > (Step - 1) * 4 div Steps then WriteLn(Format('  %d %% done ...', [25 * (Step * 4 div Steps)]));
    School.Learn(RATE * Min(1, 2 * (1 - Step / Steps)));
  end;
  Trained := Test(School.Net);
  TellTest(Untrained, Trained);
  WritePage(School.Net, Untrained, Trained);
  Write('Press ENTER to quit'); ReadLn;
end.
