program DontWakeTheRhino;
(*
A rhino sleeps on a wall of loose bricks, and a hamster wants the bricks. Many can go, but one wrong brick brings the wall down, and which bricks are needed changes
with every brick that goes.

A calculation of all forces can tell whether the wall stands without a brick. Can a small network see in a picture of the wall which bricks are needed, without calculating a
force? The calculation is its teacher: it says for thousands of walls with holes which bricks can go. It is also the judge of every game: it decides when the wall falls. In a game
the network always takes the brick of which it is surest.

The calculation: bricks touch at their horizontal joints. At both ends of a joint a force acts between two bricks; it can push, never pull, and lean sideways as far as
friction allows. The wall stands if there are such forces that hold every brick and the rhino in balance, also when everything is tilted by 3 degrees. That is a
linear program, solved here by the simplex method.

At the end it writes DontWakeTheRhino.html: a page on which the visitor pulls out the bricks, with the same calculation and the network. README.md tells more.

  DontWakeTheRhino [seed]                        three minutes on one core

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

{$R rhinoview.res}

const
  CELLS = 12; COURSES = 6; MOST = 50;            // width in half bricks; rows; the most bricks
  RHINO = 80; HIS_MIDDLE = 2; FRICTION = 0.15;   // his weight in bricks, how high his middle is above the wall; little friction: this is a careful calculation
  LEAN = 0.0524; SHIFT = 1; EDGE = 0.2;          // the reserve: a tilt of 3 degrees, his weight half a brick beside the middle, forces that act a little inside the joints
  WALLS = 6000; TESTS = 500; ROUNDS = 5; BATCH = 32; GAMES = 20;
  GIVEN = 2;                                     // the first bricks of the network's games are not its own choice, so that no two games are alike

type
  THere = array[0..MOST - 1] of boolean;
  TSeen = record Here, Good: THere; end;         // Good: everything stands without this brick

  { The forces in the wall for one direction of the tilt: a simplex table. First the columns of the forces, then a helper for each equation (what is missing to its balance), then the sums }
  TForces = class
    Side: double; Rows, Forces, Wide: integer; T: array of double; Base, Lower, Upper: array of integer; Paid, Barred: array of boolean; Gone: THere;
    constructor Create(ASide: double);
    procedure Copy_(Other: TForces);
    function Start(const Here: THere): boolean;  // finds forces that hold these bricks and the rhino
    function Without(Brick: integer): boolean;   // takes a brick away. Does everything stand?
  private
    procedure Table();
    function Solve(): boolean;
  end;

var
  Count: integer; Row, X, Long: array[0..MOST - 1] of integer; Index: array[0..COURSES - 1, 0..CELLS - 1] of integer;
  Now_, Try_: array[0..1] of TForces; Here: THere; Taken, LastBrick: integer; Net: TNNet; Seen: TNNetVolume;
  RightAnswers: double; Average: array[0..2] of double;     // the network's right answers in percent; the bricks out before the wall falls, for the three ways to choose

procedure Build();
var r, c, n: integer;
begin
  Count := 0;
  for r := 0 to COURSES - 1 do
  begin
    c := 0;
    while c < CELLS do
    begin
      n := 2; if (c = 0) and Odd(r) then n := 1; n := Min(n, CELLS - c); Row[Count] := r; X[Count] := c; Long[Count] := n; Index[r, c] := Count; if n = 2 then Index[r, c + 1] := Count; Inc(Count); c := c + n;
    end;
  end;
end;

// Draws the wall; the brick Marked, if there is one, with # signs
procedure Show(Marked: integer);
var r, c, b: integer; Line: string;
begin
  for r := COURSES - 1 downto 0 do
  begin
    Line := '    ';
    for c := 0 to CELLS - 1 do
    begin
      b := Index[r, c];
      if not Here[b] then Line := Line + '  ' else if b = Marked then Line := Line + '##' else if X[b] < c then Line := Line + '_]' else if Long[b] = 1 then Line := Line + '[]' else Line := Line + '[_';
    end;
    WriteLn(TrimRight(Line));
  end;
end;

// ---- the calculation of the forces -----------------------------------------------------------------------------------------------------------------------------------

constructor TForces.Create(ASide: double);
begin Side := ASide; Rows := 3 * (Count + 1); Forces := 0; Table(); end;

procedure TForces.Table();
var b, c, L, k: integer;

  procedure Joint(L, U: integer; px, py: double);          // a force that leans to the left as far as friction allows, and one that leans to the right
  var s: integer;

    procedure Act(Body: integer; fx, fy: double);
    var bx, by: double;
    begin
      if (Body < 0) or (Forces = 0) then exit;
      if Body = Count then begin bx := CELLS / 2; by := COURSES + HIS_MIDDLE; end else begin bx := X[Body] + Long[Body] / 2; by := Row[Body] + 0.5; end;
      T[3 * Body * Wide + k] := fx; T[(3 * Body + 1) * Wide + k] := fy; T[(3 * Body + 2) * Wide + k] := (px - bx) * fy - (py - by) * fx;
    end;

  begin
    for s := 0 to 1 do begin if Forces > 0 then begin Lower[k] := L; Upper[k] := U; end; Act(U, FRICTION * (2 * s - 1), 1); Act(L, -FRICTION * (2 * s - 1), -1); Inc(k); end;
  end;

  procedure Touch(L, U, x1, x2, y: integer);
  begin Joint(L, U, x1 + EDGE, y); Joint(L, U, x2 - EDGE, y); end;

begin
  repeat                                         // once to count the forces, once to write them down
    k := 0;
    for b := 0 to Count - 1 do
    begin
      if Row[b] = 0 then Touch(-1, b, X[b], X[b] + Long[b], 0) else
      begin c := X[b]; while c < X[b] + Long[b] do begin L := Index[Row[b] - 1, c]; Touch(L, b, c, Min(X[b] + Long[b], X[L] + Long[L]), Row[b]); c := X[L] + Long[L]; end; end;
      if Row[b] = COURSES - 1 then Touch(b, Count, X[b], X[b] + Long[b], COURSES);
    end;
    if Forces > 0 then exit;
    Forces := k; Wide := Forces + Rows + 1; SetLength(T, 0); SetLength(T, (Rows + 1) * Wide); SetLength(Lower, k); SetLength(Upper, k); SetLength(Base, Rows); SetLength(Paid, Wide); SetLength(Barred, Wide);
  until false;
end;

procedure TForces.Copy_(Other: TForces);
begin
  Move(Other.T[0], T[0], Length(T) * SizeOf(double)); Move(Other.Base[0], Base[0], Rows * SizeOf(integer)); Move(Other.Paid[0], Paid[0], Wide * SizeOf(boolean)); Move(Other.Barred[0], Barred[0], Wide * SizeOf(boolean)); Gone := Other.Gone;
end;

// Makes everything that has to vanish as small as it can be: what is missing to the balance of the bricks that are there, and the forces at bricks that are gone
function TForces.Solve(): boolean;
var i, j, p, q, Turn: integer; f, s, r, v, Low, Best: double; Cost, A, B: PDouble; Free_: boolean;
begin
  Cost := @T[Rows * Wide]; for j := 0 to Wide - 1 do Cost[j] := 0;
  for i := 0 to Rows - 1 do if Paid[Base[i]] then begin A := @T[i * Wide]; for j := 0 to Wide - 1 do Cost[j] := Cost[j] - A[j]; end;
  for i := 0 to Rows - 1 do Cost[Base[i]] := 0;
  for Turn := 1 to 2000 do
  begin
    if -Cost[Wide - 1] < 1e-4 then exit(true);
    q := -1; Low := -1e-7; s := 1; for j := 0 to Forces - 1 do if (Cost[j] < Low) and not Barred[j] then begin Low := Cost[j]; q := j; end;
    for i := 0 to Count - 1 do if Gone[i] then for j := Forces + 3 * i to Forces + 3 * i + 2 do if -Abs(Cost[j]) < Low then begin Low := -Abs(Cost[j]); q := j; s := 1; if Cost[j] > 0 then s := -1; end;    // nobody asks for the balance of a brick that is gone
    if q < 0 then exit(-Cost[Wide - 1] < 1e-3);
    p := -1; Best := 1e30; v := 0;
    for i := 0 to Rows - 1 do
    begin
      Free_ := (Base[i] >= Forces) and (Base[i] < Forces + 3 * Count) and Gone[(Base[i] - Forces) div 3]; r := s * T[i * Wide + q]; if Free_ or (r < 1e-8) then continue;
      Low := Max(0, T[i * Wide + Wide - 1]) / r; if (Low < Best - 1e-12) or ((Low < Best + 1e-12) and (r > v)) then begin Best := Low; p := i; v := r; end;
    end;
    if p < 0 then exit(false);
    B := @T[p * Wide]; f := 1 / B[q]; for j := 0 to Wide - 1 do B[j] := B[j] * f;
    for i := 0 to Rows do if i <> p then begin A := @T[i * Wide]; f := A[q]; if Abs(f) < 1e-13 then continue; for j := 0 to Wide - 1 do A[j] := A[j] - f * B[j]; A[q] := 0; end;
    Base[p] := q;
  end;
  Result := false;
end;

function TForces.Start(const Here: THere): boolean;
var i, j, k, c: integer; w, v: double;
begin
  FillChar(T[0], Length(T) * SizeOf(double), 0); Table();
  for i := 0 to Count do
  begin
    w := RHINO; if i < Count then begin Gone[i] := not Here[i]; w := Ord(Here[i]) * Long[i] / 2; end;
    for k := 0 to 2 do
    begin
      j := 3 * i + k; if k = 1 then v := w else v := -w * Side * LEAN; if k = 2 then v := Ord(i = Count) * w * Side * SHIFT; if w > 0 then v := v + 1e-5 * (Random - 0.5);       // tiny loads keep the simplex method from going in circles
      T[j * Wide + Wide - 1] := v; if v < 0 then for c := 0 to Wide - 1 do T[j * Wide + c] := -T[j * Wide + c];
      T[j * Wide + Forces + j] := 1; Base[j] := Forces + j; Paid[Forces + j] := w > 0; Barred[Forces + j] := true;
    end;
  end;
  for j := 0 to Forces - 1 do begin Paid[j] := ((Lower[j] >= 0) and Gone[Lower[j]]) or ((Upper[j] < Count) and Gone[Upper[j]]); Barred[j] := Paid[j]; end;
  Result := Solve();
end;

function TForces.Without(Brick: integer): boolean;
var j: integer;
begin
  Gone[Brick] := true; for j := 3 * Brick to 3 * Brick + 2 do Paid[Forces + j] := false;
  for j := 0 to Forces - 1 do if (Lower[j] = Brick) or (Upper[j] = Brick) then begin Paid[j] := true; Barred[j] := true; end;
  Result := Solve();
end;

procedure NewWall();
var i: integer;
begin for i := 0 to Count - 1 do Here[i] := true; Taken := 0; Now_[0].Start(Here); Now_[1].Start(Here); end;

// Would everything stand without this brick, tilted to the left and to the right?
function Stands(Brick: integer): boolean;
var i: integer;
begin for i := 0 to 1 do begin Try_[i].Copy_(Now_[i]); if not Try_[i].Without(Brick) then exit(false); end; Result := true; end;

function Take(Brick: integer): boolean;
begin
  Here[Brick] := false; Inc(Taken);
  if Taken mod 6 = 0 then Result := Now_[0].Start(Here) and Now_[1].Start(Here) else Result := Now_[0].Without(Brick) and Now_[1].Without(Brick);        // now and then from the beginning, so that rounding errors do not add up
end;

// ---- the network -------------------------------------------------------------------------------------------------------------------------------------

// The picture: for every half brick of the wall: is there a brick, and is it a left half, a right half or a half brick. The rhino lies on top
procedure Look(const H: THere);
var r, c, b, k: integer;
begin
  Seen.Fill(0);
  for c := 0 to CELLS - 1 do Seen[c, 0, 4] := 1;
  for r := 0 to COURSES - 1 do for c := 0 to CELLS - 1 do
  begin
    b := Index[r, c]; if not H[b] then continue; k := 3; if Long[b] = 2 then k := 1 + Ord(X[b] <> c);
    Seen[c, COURSES - r, 0] := 1; Seen[c, COURSES - r, k] := 1;
  end;
  Net.Compute(Seen);
end;

function Sure(b: integer): double; begin Result := 1 / (1 + Exp(EnsureRange(-Net.GetLastLayer().Output.FData[b], -30, 30))); end;

procedure Learn();
var Walls_: array of TSeen; E: TNNetVolume; Order: array of integer; n, i, j, k, b, g, m, Right, Sum: integer; List: array[0..MOST - 1] of integer;
begin
  SetLength(Walls_, WALLS + TESTS); n := 0; Write('  Walls calculated:');
  while n < Length(Walls_) do                    // games in which a brick that can go is drawn by lot; the calculation judges every wall on the way, brick by brick
  begin
    NewWall();
    repeat
      k := 0; Walls_[n].Here := Here;
      for b := 0 to Count - 1 do begin Walls_[n].Good[b] := Here[b] and Stands(b); if Walls_[n].Good[b] then begin List[k] := b; Inc(k); end; end;
      Inc(n); if n mod 500 = 0 then begin Write(' ', n); Flush(Output); end;
    until (k = 0) or (n = Length(Walls_)) or not Take(List[Random(k)]);
  end;
  WriteLn; WriteLn(Format('  The network learns from %d of them ...', [WALLS]));

  Net := TNNet.Create(); Net.AddLayer([TNNetInput.Create(CELLS, COURSES + 1, 5), TNNetConvolutionReLU.Create(16, 3, 1, 1), TNNetConvolutionReLU.Create(16, 3, 1, 1), TNNetFullConnectReLU.Create(96), TNNetFullConnectLinear.Create(Count)]);
  Seen := TNNetVolume.Create(CELLS, COURSES + 1, 5); E := TNNetVolume.Create(1, 1, Count);
  Net.SetBatchUpdate(true); Net.SetL2Decay(0); for i := 1 to Net.GetLastLayerIdx() do Net.Layers[i].InitAdam(0.9, 0.999, 1e-7); Net.ClearDeltas();
  SetLength(Order, WALLS); for i := 0 to WALLS - 1 do Order[i] := i; m := 0;
  for g := 0 to ROUNDS - 1 do
  begin
    for i := WALLS - 1 downto 1 do begin j := Random(i + 1); k := Order[i]; Order[i] := Order[j]; Order[j] := k; end;
    for i := 0 to WALLS - 1 do with Walls_[Order[i]] do
    begin
      if i mod BATCH = 0 then Net.SetLearningRate(0.0015 * (1 + Cos(Pi * (g + i / WALLS) / ROUNDS)) + 1e-6, 0);
      Look(Here); for b := 0 to Count - 1 do if Here[b] then E.FData[b] := (Sure(b) - Ord(Good[b])) / BATCH else E.FData[b] := 0;                             // a brick that is not there teaches nothing
      Net.BackpropagateFromOutputError(E); Inc(m); if m = BATCH then begin Net.CalcAdamDelta(); Net.UpdateWeightsAdam(); Net.ClearDeltas(); m := 0; end;
    end;
  end;
  Right := 0; Sum := 0; for i := WALLS to High(Walls_) do with Walls_[i] do begin Look(Here); for b := 0 to Count - 1 do if Here[b] then begin Inc(Sum); if (Sure(b) > 0.5) = Good[b] then Inc(Right); end; end;
  RightAnswers := 100 * Right / Sum;
  WriteLn(Format('  On the other %d walls, which are new to it, it is right for %.1f %% of the bricks.', [TESTS, RightAnswers])); E.Free;
end;

// ---- games: how many bricks come out before the wall falls? ----------------------------------------------------------------------------------------

procedure Play(const Name: string; Who: integer);        // 0: any brick, 1: a brick that can go, as the calculation says, 2: the network's choice
var g, b, Best, Low, High_: integer; Top, v, Sum: double; Before: THere; Falls: boolean;
begin
  Low := 99; High_ := 0; Sum := 0; RandSeed := 77;
  for g := 1 to GAMES do
  begin
    NewWall(); Falls := false;
    while not Falls do
    begin
      Best := -1; Top := -1e30; if Who = 2 then Look(Here);
      for b := 0 to Count - 1 do if Here[b] then
      begin
        v := Random; if (Who = 1) or ((Who = 2) and (Taken < GIVEN)) then v := v - 10 * Ord(not Stands(b)) else if Who = 2 then v := Net.GetLastLayer().Output.FData[b];
        if v > Top then begin Top := v; Best := b; end;
      end;
      Before := Here; Falls := not Take(Best);
    end;
    Sum := Sum + (Taken - 1) / GAMES; Low := Min(Low, Taken - 1); High_ := Max(High_, Taken - 1);
  end;
  WriteLn(Format('  %-30s%8.1f%9d%9d', [Name, Sum, Low, High_]));
  Average[Who] := Sum; Here := Before; LastBrick := Best;           // the last wall, and the brick that made it fall
end;

// Draws the last wall of the network and says whether its last brick was a mistake
procedure ShowLastWall();
var b, i, CanGo: integer;
begin
  for i := 0 to 1 do Now_[i].Start(Here);
  CanGo := 0; for b := 0 to Count - 1 do if Here[b] and Stands(b) then Inc(CanGo);
  WriteLn('The network''s last wall, just before it fell');
  WriteLn('  [__] is a brick, [] is half a brick. The rhino lies on top.'); WriteLn;
  if CanGo = 0 then Show(-1) else Show(LastBrick);
  WriteLn;
  if CanGo = 0 then Say('  ', 'The network made no mistake here: the calculation says that every brick that is left is needed.')
  else Say('  ', Format('The network was wrong here: it took the brick drawn with # signs, which was needed. Bricks that could still go: %d.', [CanGo]));
end;

function Conclusion(): string;
begin
  if Average[2] >= 0.9 * Average[1] then Result := 'The network gets about as far as the calculation that taught it, and it only looks at the picture.'
  else if Average[2] - GIVEN > Average[0] then Result := 'The network gets further than drawing by lot, but not as far as the calculation that taught it.'
  else Result := 'The network has not learned it in this run: apart from its first two bricks, which were given, it gets no further than drawing by lot.';
end;

// ---- the page: the wall, the numbers of the calculation, the results and the network ------------------------------------------------------------------------

function PageData(): string;
var b, Who: integer; Bricks, Played, Needed: string;
begin
  Needed := ''; NewWall(); for b := 0 to Count - 1 do if not Stands(b) then AddItem(Needed, IntToStr(b));            // in the wall without holes
  Played := ''; for Who := 0 to 2 do AddItem(Played, JsonNumber(Average[Who], 3));
  Bricks := ''; for b := 0 to Count - 1 do AddItem(Bricks, Format('[%d,%d,%d]', [Row[b], X[b], Long[b]]));
  Result := Format('{"cells":%d,"courses":%d,"bricks":[%s],"rhino":%d,"middle":%d,"shift":%d', [CELLS, COURSES, Bricks, RHINO, HIS_MIDDLE, SHIFT]) +
    Format(',"friction":%s,"lean":%s,"edge":%s', [JsonNumber(FRICTION, 4), JsonNumber(LEAN, 4), JsonNumber(EDGE, 4)]) +
    Format(',"walls":%d,"games":%d,"right":%s,"played":[%s]', [WALLS, GAMES, JsonNumber(RightAnswers, 2), Played]) + ',"conclusion":' + JsonText(Conclusion()) + ',"needed":[' + Needed + ']' + ',"net":' + JsonNet(Net) + '}';
end;

var i: integer;
begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  RandSeed := StrToIntDef(ParamStr(1), 1); Build(); for i := 0 to 1 do begin Now_[i] := TForces.Create(2 * i - 1); Try_[i] := TForces.Create(2 * i - 1); end;
  WriteLn('Don''t wake the rhino: which brick can go?'); WriteLn;
  WriteLn('The problem');
  Say('  ', Format('A rhino sleeps on a wall of %d loose bricks, and a hamster wants the bricks. Many can go, but one wrong brick brings the wall down. ' +
    'And which bricks are needed changes with every brick that goes.', [Count])); WriteLn;
  WriteLn('Who chooses the bricks?');
  Say('  ', 'A calculation of all forces in the wall can tell whether the wall stands without a brick. Can a small neural network see in a picture of the wall which bricks are needed, without calculating a force?'); WriteLn;
  WriteLn('The practice: walls with holes (some minutes)');
  Say('  ', 'The calculation is the teacher: it says for each brick of each wall whether it can go.');
  Learn(); WriteLn;
  WriteLn(Format('The game: how many of the %d bricks come out before the wall falls?', [Count]));
  Say('  ', Format('The calculation is also the judge: it decides when the wall falls. %d walls for each line. More bricks are better.', [GAMES])); WriteLn;
  WriteLn(Format('  %-30s%8s%9s%9s', ['Bricks out', 'average', 'fewest', 'most']));
  Play('Any brick, by lot', 0); Play('A brick that can go, by lot', 1); Play('The network''s choice', 2); WriteLn;
  Say('  ', 'In the second line the calculation says which bricks can go, and one of them is drawn by lot. So no brick is wrong, but nobody plans ahead: the game is over when every brick that is left is needed.');
  Say('  ', 'The network chooses the brick of which it is surest. ' +
    'Only its first two bricks are drawn by lot from those that can go, so that no two games are alike.'); WriteLn;
  ShowLastWall(); WriteLn;
  WriteLn('What follows');
  Say('  ', Conclusion()); WriteLn;
  WriteLn('Pull out the bricks yourself.');
  SavePage('DontWakeTheRhino.html', PageText('Don''t wake the rhino: which brick can go?', 'rhinoView', PageData(), 'exampleNet'));
  for i := 0 to 1 do begin Now_[i].Free; Try_[i].Free; end; Net.Free; Seen.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
