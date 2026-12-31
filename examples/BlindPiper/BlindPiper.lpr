program BlindPiper;
(*
How do you lead mice out of a maze that you cannot see?

- The problem: mice are stuck in a hedge maze. At each note of the piper's flute, every mouse takes one step up, down, left or right; where a hedge is in
  the way, it stays where it is. The piper cannot see the maze, and a tune that works in one maze can fail in another. Is there one tune for every maze?
- The mazes: 3 x 3 rooms with 12 places for a hedge between them. The way out is the room at the bottom right, and there is a mouse in every room from
  which it can be reached. That makes 3,072 mazes with 13,831 mice.
- The piper is a small network: its own last 12 notes and the number of the note as eight waves -> 32 tanh -> 32 tanh -> how likely each of the four notes
  comes next; 3,012 weights. As 1x1 convolutions over a row of tunes, one Compute() writes the next note of 500 tunes.
- The practice is the deep cross-entropy method (A. Z. Wagner, 2021): write 500 tunes, play each in every maze, count the mice still inside, learn the best
  50. The best 25 stay in the race. As soon as a tune gets every mouse out, the tunes have to be one note shorter than that. He never sees a hedge.
- The comparison: 1,000 random tunes, 1,000 with the same notes in another order and 1,000 of the network before practice, all of the same length.

The page: the program writes BlindPiper.html, where a tune from before and one from after practice play in all mazes and the visitor changes the hedges.

Usage: BlindPiper [SEED [ROUNDS]]      (4 2400)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Classes, Math, neuralnetwork, neuralvolume, examplepage;

{$R piperview.res}

const
  NAMES = 'UDLR';                                    // the notes 0 to 3
  STEP: array[0..3] of integer = (-3, 3, -1, 1);     // from room to room, counted row by row
  WAY_OUT = 8;
  LONGEST = 80;
  TUNES = 500; BEST = 50; KEPT = 25;                 // tunes of a round, those it learns from, those that stay in the race
  FIRST_LENGTH = 70;
  WINDOW = 12; WAVES = 8; INPUTS = 4 * WINDOW + WAVES; HIDDEN = 32;
  RATE = 0.005;                                      // Adam
  STRAY = 0.01;                                      // a note at random, whatever the network says
  TRIES = 1000;                                      // tunes for each comparison
  EXAMPLE_MAZE = 2030; EXAMPLE_TUNE = 'DRDR';        // one bit for each of the 12 places, 1 is open; the tune works in this maze
  TITLE = 'How do you lead mice out of a maze that you cannot see?';
  PROBLEM = 'Mice are stuck in a hedge maze. At each note of the piper''s flute, every mouse takes one step up, down, left or right, unless a hedge ' +
    'is in the way. But the piper''s eyes are covered: he cannot see the maze, and a tune that works in one maze can fail in another. Is there one tune for every maze?';

type
  TTune = record Notes: array[0..LONGEST - 1] of byte; Inside: integer; end;
  TTunes = array of TTune;

  // All mice at once. Mazes that feel the same to every mouse in them share a lane: 16 bits, one for each room with a mouse. Two mice that meet
  // go on as one, and count as one.
  TTown = class
  private
    FLanes, FWords: integer;
    FTimes: array of integer;                        // how many mazes share the lane
    FOpen: array[0..3] of array of QWord;            // rooms with no hedge in this direction
    FHome, FNow: array of QWord;
  public
    Mice, Mazes: integer;                            // how many; only mazes with a mouse count
    constructor Create(First, Last: integer);        // the rooms the mice start in
    function Inside(const T: TTune; Len: integer): integer;
    function LastOut(const T: TTune; Len: integer): integer;
  end;

  TTowns = array[0..7] of TTown;                     // one for each room the mice start in, so that nobody meets

  TPiper = class
  private
    FNet: TNNet;
    FHeard, FWanted: TNNetVolume;
    procedure Hear(const T: TTune; Number, Place: integer);
  public
    constructor Create();
    destructor Destroy(); override;
    procedure Write(var T: TTunes; Len: integer);
    procedure Learn(const T: TTunes; Count, Len: integer);
  end;

function WallAt(Room, Note: integer): integer;       // 0..11, or -1 for the hedge around the maze
begin
  Result := -1;
  case Note of
    0: if Room >= 3 then Result := Room + 3;
    1: if Room < 6 then Result := Room + 6;
    2: if Room mod 3 > 0 then Result := Room div 3 * 2 + Room mod 3 - 1;
    3: if Room mod 3 < 2 then Result := Room div 3 * 2 + Room mod 3;
  end;
end;

function IsOpen(Gaps, Room, Note: integer): boolean;
begin
  Result := (WallAt(Room, Note) >= 0) and (Gaps and (1 shl WallAt(Room, Note)) <> 0);
end;

constructor TTown.Create(First, Last: integer);
var gaps, room, note, before, rooms, doors, i: integer; Lane: array[0..4095] of integer;
begin
  inherited Create();
  for i := 0 to 4095 do Lane[i] := -1;
  FWords := 1024; SetLength(FTimes, 4 * FWords); SetLength(FHome, FWords); SetLength(FNow, FWords);
  for note := 0 to 3 do SetLength(FOpen[note], FWords);
  for gaps := 0 to 4095 do
  begin
    rooms := 1 shl WAY_OUT;                          // every room from which the way out can be reached
    repeat
      before := rooms;
      for room := 0 to 8 do if rooms and (1 shl room) <> 0 then for note := 0 to 3 do if IsOpen(gaps, room, note) then rooms := rooms or (1 shl (room + STEP[note]));
    until rooms = before;
    doors := 0;
    for room := 0 to 8 do if rooms and (1 shl room) <> 0 then for note := 0 to 3 do if IsOpen(gaps, room, note) then doors := doors or (1 shl WallAt(room, note));
    rooms := rooms and not (1 shl WAY_OUT) and (2 shl Last - 1 shl First);
    if rooms = 0 then continue;
    Mice := Mice + PopCnt(DWord(rooms)); Inc(Mazes);
    i := Lane[doors];
    if i < 0 then
    begin
      i := FLanes; Inc(FLanes); Lane[doors] := i;
      FHome[i div 4] := FHome[i div 4] or (QWord(rooms) shl (16 * (i mod 4)));
      for note := 0 to 3 do for room := 0 to 7 do
        if IsOpen(doors, room, note) then FOpen[note][i div 4] := FOpen[note][i div 4] or (QWord(1) shl (16 * (i mod 4) + room));
    end;
    Inc(FTimes[i]);
  end;
  FWords := (FLanes + 3) div 4;
end;

// Plays the first Len notes to all mice and counts who is still inside.
function TTown.Inside(const T: TTune; Len: integer): integer;
const NOT_OUT = QWord($00FF00FF00FF00FF);
var i, k: integer; go: QWord; Lane: PWord; Open: PQWord;
begin
  Move(FHome[0], FNow[0], FWords * SizeOf(QWord));
  for k := 0 to Len - 1 do
  begin
    Open := @FOpen[T.Notes[k]][0];
    case T.Notes[k] of
      0: for i := 0 to FWords - 1 do begin go := FNow[i] and Open[i]; FNow[i] := ((FNow[i] xor go) or (go shr 3)) and NOT_OUT; end;
      1: for i := 0 to FWords - 1 do begin go := FNow[i] and Open[i]; FNow[i] := ((FNow[i] xor go) or (go shl 3)) and NOT_OUT; end;
      2: for i := 0 to FWords - 1 do begin go := FNow[i] and Open[i]; FNow[i] := ((FNow[i] xor go) or (go shr 1)) and NOT_OUT; end;
      3: for i := 0 to FWords - 1 do begin go := FNow[i] and Open[i]; FNow[i] := ((FNow[i] xor go) or (go shl 1)) and NOT_OUT; end;
    end;
  end;
  Result := 0; Lane := PWord(@FNow[0]);
  for i := 0 to FLanes - 1 do Inc(Result, FTimes[i] * integer(PopCnt(Lane[i])));
end;

// The note with which the last mouse gets out, of a tune that frees them all.
function TTown.LastOut(const T: TTune; Len: integer): integer;
begin
  Result := Len;
  while (Result > 1) and (Inside(T, Result - 1) = 0) do Dec(Result);
end;

// Exact number of mice still inside.
function Everybody(const Towns: TTowns; const T: TTune; Len: integer): integer;
var Town: TTown;
begin
  Result := 0;
  for Town in Towns do Inc(Result, Town.Inside(T, Len));
end;

constructor TPiper.Create();
var i: integer;
begin
  inherited Create();
  FNet := TNNet.Create();
  FNet.AddLayer(TNNetInput.Create(TUNES, 1, INPUTS));
  FNet.AddLayer(TNNetConvolution.Create(HIDDEN, 1, 0, 1));        // hyperbolic tangent
  FNet.AddLayer(TNNetConvolution.Create(HIDDEN, 1, 0, 1));
  FNet.AddLayer(TNNetConvolutionLinear.Create(4, 1, 0, 1));
  FNet.SetLearningRate(RATE, 0); FNet.SetL2Decay(0); FNet.SetBatchUpdate(true);
  for i := 0 to FNet.GetLastLayerIdx() do FNet.Layers[i].InitAdam(0.9, 0.999, 1e-8);
  FNet.ClearDeltas();
  FHeard := TNNetVolume.Create(TUNES, 1, INPUTS); FWanted := TNNetVolume.Create(TUNES, 1, 4);
end;

destructor TPiper.Destroy();
begin
  FHeard.Free; FWanted.Free; FNet.Free;
  inherited Destroy();
end;

// What the network knows before it writes a note: its own last notes and how many there were.
procedure TPiper.Hear(const T: TTune; Number, Place: integer);
var i, at: integer; turn: double;
begin
  at := Place * INPUTS;
  FillChar(FHeard.FData[at], INPUTS * SizeOf(single), 0);
  for i := 1 to Min(WINDOW, Number) do FHeard.FData[at + 4 * (i - 1) + T.Notes[Number - i]] := 1;
  for i := 0 to WAVES div 2 - 1 do
  begin
    turn := 2 * Pi * Number / (4 * IntPower(3, i));
    FHeard.FData[at + 4 * WINDOW + 2 * i] := Sin(turn); FHeard.FData[at + 4 * WINDOW + 2 * i + 1] := Cos(turn);
  end;
end;

// Four numbers of the network as chances.
procedure Chances(P: PSingle; out Chance: array of double);
var i: integer; most, sum: double;
begin
  most := Max(Max(P[0], P[1]), Max(P[2], P[3])); sum := 0;
  for i := 0 to 3 do begin Chance[i] := Exp(P[i] - most); sum := sum + Chance[i]; end;
  for i := 0 to 3 do Chance[i] := Chance[i] / sum;
end;

procedure TPiper.Write(var T: TTunes; Len: integer);
var k, i, note: integer; dice: double; Chance: array[0..3] of double;
begin
  for k := 0 to Len - 1 do
  begin
    for i := 0 to TUNES - 1 do Hear(T[i], k, i);
    FNet.Compute(FHeard);
    for i := 0 to TUNES - 1 do
    begin
      Chances(@FNet.GetLastLayer().Output.FData[4 * i], Chance);
      dice := Random(); note := 0;
      while (note < 3) and (dice >= Chance[note]) do begin dice := dice - Chance[note]; Inc(note); end;
      if Random() < STRAY then note := Random(4);
      T[i].Notes[k] := note;
    end;
  end;
end;

// One step of Adam on 500 notes, each a random one out of a random good tune: this note should be more likely here.
procedure TPiper.Learn(const T: TTunes; Count, Len: integer);
var i, c, k: integer; P: PSingle; Chance: array[0..3] of double; Right: array[0..TUNES - 1] of byte;
begin
  for i := 0 to TUNES - 1 do
  begin
    c := Random(Count); k := Random(Len);
    Hear(T[c], k, i); Right[i] := T[c].Notes[k];
  end;
  FNet.Compute(FHeard);
  for i := 0 to TUNES - 1 do
  begin
    P := @FNet.GetLastLayer().Output.FData[4 * i];
    Chances(P, Chance);
    for c := 0 to 3 do FWanted.FData[4 * i + c] := P[c] - (Chance[c] - Ord(c = Right[i])) / TUNES;       // the slope of the cross-entropy
  end;
  FNet.Backpropagate(FWanted);
  FNet.CalcAdamDelta(); FNet.UpdateWeightsAdam(); FNet.ClearDeltas();
end;

function AsText(const T: TTune; Len: integer): string;
var i: integer;
begin
  Result := '';
  for i := 0 to Len - 1 do Result := Result + NAMES[T.Notes[i] + 1];
end;

function AsTune(const Song: string): TTune;
var i: integer;
begin
  FillChar(Result, SizeOf(Result), 0);
  for i := 1 to System.Length(Song) do Result.Notes[i - 1] := Pos(Song[i], NAMES) - 1;
end;

function CompareTunes(A, B: Pointer): integer;
begin
  Result := TTune(A^).Inside - TTune(B^).Inside;
  if Result = 0 then Result := CompareByte(TTune(A^).Notes, TTune(B^).Notes, LONGEST);
end;

// Best first, no tune twice; returns how many of the wanted ones there are.
function Choose(const Pool: TTunes; Count: integer; var Chosen: TTunes): integer;
var List: TList; i: integer;
begin
  List := TList.Create();
  for i := 0 to Count - 1 do List.Add(@Pool[i]);
  List.Sort(@CompareTunes);
  Result := 0; i := 0;
  while (i < Count) and (Result < System.Length(Chosen)) do
  begin
    if (i = 0) or (CompareTunes(List[i], List[i - 1]) <> 0) then begin Chosen[Result] := TTune(List[i]^); Inc(Result); end;
    Inc(i);
  end;
  List.Free;
end;

// Returns the shortest tune that gets every mouse out, or ''. First: the tunes before practice. LastBest: the best tune of the last round.
function Practise(Town: TTown; const Towns: TTowns; Seed, Rounds: integer; out First: TTunes; out LastBest: string): string;
var
  Piper: TPiper; Pool, Fresh, Good: TTunes;
  r, i, stay, count, len, inside, least: integer; mean: double; isShown: boolean;
begin
  Result := ''; LastBest := ''; First := nil; RandSeed := Seed;
  Piper := TPiper.Create();
  SetLength(Pool, TUNES + KEPT); SetLength(Fresh, TUNES); SetLength(Good, BEST);
  FillChar(Pool[0], System.Length(Pool) * SizeOf(TTune), 0); FillChar(Fresh[0], TUNES * SizeOf(TTune), 0);
  len := FIRST_LENGTH; stay := 0;
  WriteLn('             mice still inside after     shortest tune so far that');
  WriteLn('   round     the best    the average     gets every mouse out');
  for r := 1 to Rounds do
  begin
    Piper.Write(Fresh, len);
    if r = 1 then First := Copy(Fresh);
    for i := 0 to TUNES - 1 do
    begin
      Fresh[i].Inside := Town.Inside(Fresh[i], len);
      Pool[i] := Fresh[i];
    end;
    for i := 0 to stay - 1 do Pool[TUNES + i] := Good[i];
    count := Choose(Pool, TUNES + stay, Good);
    isShown := ((Good[0].Inside = 0) and (Result = '')) or (r in [1, 10, 100]) or (r mod 400 = 0) or (r = Rounds);
    if isShown then                                  // the table counts every mouse, also those that met
    begin
      mean := 0; least := MaxInt;
      for i := 0 to TUNES + stay - 1 do
      begin
        inside := Everybody(Towns, Pool[i], len);
        if inside < least then begin least := inside; LastBest := AsText(Pool[i], len); end;
        if i < TUNES then mean := mean + inside / TUNES;
      end;
    end;
    Piper.Learn(Good, count, len);
    stay := Min(KEPT, count);
    if Good[0].Inside = 0 then
    begin
      i := Town.LastOut(Good[0], len);
      Result := AsText(Good[0], i);
      len := i - 1;
      for i := 0 to stay - 1 do                       // the notes cut off must not count when tunes are compared
      begin
        FillChar(Good[i].Notes[len], LONGEST - len, 0); Good[i].Inside := Town.Inside(Good[i], len);
      end;
      for i := 0 to TUNES - 1 do FillChar(Fresh[i].Notes[len], LONGEST - len, 0);
    end;
    if isShown then
    begin
      Write(r:8, least:13, mean:15:1);
      if Result = '' then WriteLn('     none yet') else WriteLn('     ', System.Length(Result), ' notes');
      Flush(Output);
    end;
  end;
  Piper.Free;
end;

// Plays three kinds of other tunes, all as long as Song, in every maze.
procedure Compare(const Towns: TTowns; const Song: string);
var
  Piper: TPiper; Written: TTunes; T: TTune; len, i, k, j, least, free, freeOfAll: integer; swap: byte; sum: double;

  procedure Clear();
  begin
    sum := 0; least := MaxInt; free := 0;
  end;

  procedure Add(const Tune: TTune);
  var n: integer;
  begin
    n := Everybody(Towns, Tune, len);
    sum := sum + n; least := Min(least, n); Inc(free, Ord(n = 0));
  end;

  procedure Show(const Name: string);
  begin
    WriteLn(Name, sum / TRIES:11:1, least:13, free:19); Inc(freeOfAll, free);
  end;

begin
  RandSeed := 1; len := System.Length(Song); freeOfAll := 0;
  WriteLn('Is it hard to find such a tune?');
  Say('  ', Format('For comparison: %d other tunes of each kind, also %d notes long, in the same mazes.', [TRIES, len]));
  WriteLn('                                  mice still inside after    tunes that get');
  WriteLn('                                the average     the best    every mouse out');
  Clear(); FillChar(T, SizeOf(T), 0);
  for i := 1 to TRIES do begin for k := 0 to len - 1 do T.Notes[k] := Random(4); Add(T); end;
  Show('    random notes                ');
  Clear(); T := AsTune(Song);
  for i := 1 to TRIES do
  begin
    for k := len - 1 downto 1 do begin j := Random(k + 1); swap := T.Notes[k]; T.Notes[k] := T.Notes[j]; T.Notes[j] := swap; end;
    Add(T);
  end;
  Show('    his notes in another order  ');
  Clear(); Piper := TPiper.Create(); SetLength(Written, TUNES);
  for i := 1 to TRIES div TUNES do begin Piper.Write(Written, len); for k := 0 to TUNES - 1 do Add(Written[k]); end;
  Show('    a piper before practice     ');
  Piper.Free;
  if freeOfAll = 0 then Say('  ', Format('Yes: none of these %d tunes gets every mouse out.', [3 * TRIES]))
  else Say('  ', Format('%d of these %d tunes get every mouse out.', [freeOfAll, 3 * TRIES]));
  WriteLn;
end;

procedure DrawMaze(Gaps: integer);
var row, col, room: integer; line, below: string;
begin
  WriteLn('    +---+---+---+');
  for row := 0 to 2 do
  begin
    line := '    |'; below := '    +';
    for col := 0 to 2 do
    begin
      room := 3 * row + col;
      line := line + ' ' + IntToStr(room + 1) + ' ';
      if IsOpen(Gaps, room, 3) then line := line + ' ' else if room = WAY_OUT then line := line + '  way out' else line := line + '|';
      if IsOpen(Gaps, room, 1) then below := below + '   +' else below := below + '---+';
    end;
    WriteLn(line); WriteLn(below);
  end;
end;

// When the mouse in room 1 of the example maze is out, for a tune that gets every mouse out.
procedure ShowExample(const Song: string);
var room, k, note: integer;
begin
  room := 0; k := 0;
  while (room <> WAY_OUT) and (k < System.Length(Song)) do
  begin
    Inc(k); note := Pos(Song[k], NAMES) - 1;
    if IsOpen(EXAMPLE_MAZE, room, note) then room := room + STEP[note];
  end;
  Say('  ', Format('In the maze above, the mouse in room 1 is out after %d of these notes.', [k]));
end;

procedure ShowProblem(const Towns: TTowns; Mazes, Mice: integer);
begin
  WriteLn(TITLE); WriteLn;
  WriteLn('The problem'); Say('  ', PROBLEM); WriteLn;
  Say('  ', 'For example, in this maze the tune D R D R (down, right, down, right) leads the mouse in room 1 to the way out, room 9:');
  DrawMaze(EXAMPLE_MAZE);
  Say('  ', Format('But nine rooms can make %d mazes with a way out. With a mouse in every room that has a way out, these mazes hold %d mice, ' +
    'and D R D R leaves %d of them inside.', [Mazes, Mice, Everybody(Towns, AsTune(EXAMPLE_TUNE), System.Length(EXAMPLE_TUNE))]));
  WriteLn;
end;

procedure ShowPiper(Mazes, Rounds: integer);
begin
  WriteLn('The piper');
  Say('  ', Format('The piper is a small neural network. He practises for %d rounds. In each round he writes %d tunes and plays each one in all %d mazes. ' +
    'He is told only how many mice are still inside, never where the hedges are. He learns from the %d best tunes.', [Rounds, TUNES, Mazes, BEST]));
  Say('  ', 'The goal is 0 mice inside. As soon as a tune reaches it, he must do it with fewer notes.');
  WriteLn;
end;

// Of the first tunes, cut to Len notes, the one in the middle when they are sorted by the mice they leave inside.
function MiddleTune(const Towns: TTowns; First: TTunes; Len: integer): string;
var Sorted: TTunes; i, count: integer;
begin
  for i := 0 to High(First) do
  begin
    FillChar(First[i].Notes[Len], LONGEST - Len, 0); First[i].Inside := Everybody(Towns, First[i], Len);
  end;
  SetLength(Sorted, System.Length(First));
  count := Choose(First, System.Length(First), Sorted);
  Result := AsText(Sorted[count div 2], Len);
end;

var
  Song, Shortest, LastBest: string;
  First: TTunes;
  Towns: TTowns;
  AllStarts: TTown;
  Rounds, Mice, i: integer;
  Began: TDateTime;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Began := Now(); Mice := 0;
  Rounds := StrToIntDef(ParamStr(2), 2400);
  AllStarts := TTown.Create(0, 7);
  for i := 0 to 7 do begin Towns[i] := TTown.Create(i, i); Inc(Mice, Towns[i].Mice); end;
  ShowProblem(Towns, AllStarts.Mazes, Mice);
  ShowPiper(AllStarts.Mazes, Rounds);
  Shortest := Practise(AllStarts, Towns, StrToIntDef(ParamStr(1), 4), Rounds, First, LastBest);
  WriteLn;
  Song := Shortest;
  if Song = '' then Song := LastBest;
  if Song <> '' then
  begin
    WriteLn('The result');
    if Shortest <> '' then Say('  ', Format('One tune of %d notes gets every mouse out of every maze. Mice still inside: %d of %d.', [System.Length(Song), Everybody(Towns, AsTune(Song), System.Length(Song)), Mice]))
    else Say('  ', Format('He found no tune for every maze. The best tune of his last round has %d notes and leaves %d of %d mice inside.', [System.Length(Song), Everybody(Towns, AsTune(Song), System.Length(Song)), Mice]));
    WriteLn('    ', Song);
    if Shortest <> '' then ShowExample(Song);
    WriteLn;
    if Shortest <> '' then
    begin
      Compare(Towns, Song);
      WriteLn('What follows');
      Say('  ', 'The piper does not need to see: a tune that works in every maze works in the one in front of him. To find it, he only had to hear how many mice were still inside. He practised in these same mazes: nine rooms cannot make any other with a way out.');
      WriteLn;
    end
    else begin Say('  ', 'So he still has to see the maze, or to practise for more rounds.'); WriteLn; end;
    WriteLn('Time: ', (Now() - Began) * 24 * 60:0:1, ' minutes');
    SavePage('BlindPiper.html', PageText(TITLE, 'piperView', '{"title":' + JsonText(TITLE) + ',"problem":' + JsonText(PROBLEM) +
      ',"before":' + JsonText(MiddleTune(Towns, First, System.Length(Song))) +
      ',"after":' + JsonText(Song) + ',"first":' + IntToStr(TUNES) + ',"tries":' + IntToStr(Rounds * TUNES) + '}'));
  end;
  AllStarts.Free;
  for i := 0 to 7 do Towns[i].Free;
  Write('Press ENTER to quit'); ReadLn;
end.
