program BlindPiper;
(*
BlindPiper: a small network writes tunes of four notes, up, down, left, right, until one of them leads every mouse out of every maze with nine
rooms. It never sees a maze; it only hears how many mice are still inside when a tune is over.

- The mazes: 3 x 3 rooms with 12 inner walls, each there or not: 4,096 ways to build. The way out is the room at the bottom right. In 1,135 of them
  a mouse can get there from the room at the top left. Counting every room a mouse may start in and get out from, there are 13,831 mice.
- The rule: all mice hear the same note and take the same step. Where a wall is in the way, the mouse stays put. In the room at the bottom right it is out.
- The network: its own last 12 notes and the number of the note as eight waves -> 32 tanh -> 32 tanh -> how likely each of the four notes comes
  next; 3,012 weights. As 1x1 convolutions over a row of tunes, one Compute() writes the next note of 500 tunes.
- The practice is the deep cross-entropy method (A. Z. Wagner, 2021): write 500 tunes, count the mice still inside after each, learn the best 50.
  The best 25 stay in the race. As soon as a tune frees all mice, the tunes have to be one note shorter than that.

Afterwards it writes the page BlindPiper.html, on which the visitor builds mazes against the tune.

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
  TRIES = 1000;                                      // tunes for each control

type
  TTune = record Notes: array[0..LONGEST - 1] of byte; Inside: integer; end;
  TTunes = array of TTune;

  // All mice at once. Mazes that feel the same to every mouse in them share a lane: 16 bits, one for each room with a mouse. Two mice that meet
  // go on as one, and count as one.
  TTown = class
  private
    FLanes, FWords: integer;
    FTimes: array of integer;                        // how many mazes share the lane
    FOpen: array[0..3] of array of QWord;            // rooms with no wall in this direction
    FHome, FNow: array of QWord;
  public
    Mice: integer;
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

function WallAt(Room, Note: integer): integer;       // 0..11, or -1 for the wall around the maze
begin
  Result := -1;
  case Note of
    0: if Room >= 3 then Result := Room + 3;
    1: if Room < 6 then Result := Room + 6;
    2: if Room mod 3 > 0 then Result := Room div 3 * 2 + Room mod 3 - 1;
    3: if Room mod 3 < 2 then Result := Room div 3 * 2 + Room mod 3;
  end;
end;

constructor TTown.Create(First, Last: integer);
var
  gaps, room, note, before, rooms, doors, i: integer; Lane: array[0..4095] of integer;

  function Open(ARoom, ANote: integer): boolean;
  begin
    Result := (WallAt(ARoom, ANote) >= 0) and (gaps and (1 shl WallAt(ARoom, ANote)) <> 0);
  end;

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
      for room := 0 to 8 do if rooms and (1 shl room) <> 0 then for note := 0 to 3 do if Open(room, note) then rooms := rooms or (1 shl (room + STEP[note]));
    until rooms = before;
    doors := 0;
    for room := 0 to 8 do if rooms and (1 shl room) <> 0 then for note := 0 to 3 do if Open(room, note) then doors := doors or (1 shl WallAt(room, note));
    rooms := rooms and not (1 shl WAY_OUT) and (2 shl Last - 1 shl First);
    if rooms = 0 then continue;
    Mice := Mice + PopCnt(DWord(rooms));
    i := Lane[doors];
    if i < 0 then
    begin
      i := FLanes; Inc(FLanes); Lane[doors] := i;
      FHome[i div 4] := FHome[i div 4] or (QWord(rooms) shl (16 * (i mod 4)));
      for note := 0 to 3 do for room := 0 to 7 do
        if (WallAt(room, note) >= 0) and (doors and (1 shl WallAt(room, note)) <> 0) then FOpen[note][i div 4] := FOpen[note][i div 4] or (QWord(1) shl (16 * (i mod 4) + room));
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

// Returns the shortest tune that frees every mouse, or ''. First: the tunes of the untrained network. LastBest: the best tune of the last round.
function Practise(Seed, Rounds: integer; out First: TTunes; out LastBest: string): string;
var
  Town: TTown; Piper: TPiper; Pool, Fresh, Good: TTunes;
  r, i, stay, count, len: integer; mean: double;
begin
  Result := ''; LastBest := ''; First := nil; RandSeed := Seed;
  Town := TTown.Create(0, 7); Piper := TPiper.Create();
  SetLength(Pool, TUNES + KEPT); SetLength(Fresh, TUNES); SetLength(Good, BEST);
  FillChar(Pool[0], System.Length(Pool) * SizeOf(TTune), 0); FillChar(Fresh[0], TUNES * SizeOf(TTune), 0);
  len := FIRST_LENGTH; stay := 0;
  WriteLn(' round  notes   inside: best of all    mean');
  for r := 1 to Rounds do
  begin
    Piper.Write(Fresh, len); mean := 0;
    if r = 1 then First := Copy(Fresh);
    for i := 0 to TUNES - 1 do
    begin
      Fresh[i].Inside := Town.Inside(Fresh[i], len); mean := mean + Fresh[i].Inside / TUNES;
      Pool[i] := Fresh[i];
    end;
    for i := 0 to stay - 1 do Pool[TUNES + i] := Good[i];
    count := Choose(Pool, TUNES + stay, Good);
    if (r in [1, 3, 10, 30, 100]) or (r mod 400 = 0) then WriteLn(r:6, len:7, Good[0].Inside:18, mean:12:1);
    Piper.Learn(Good, count, len);
    stay := Min(KEPT, count);
    if Good[0].Inside = 0 then
    begin
      i := Town.LastOut(Good[0], len);
      Result := AsText(Good[0], i); WriteLn(r:6, i:7, ' notes free every mouse: ', Result);
      len := i - 1;
      for i := 0 to stay - 1 do                       // the notes cut off must not count when tunes are compared
      begin
        FillChar(Good[i].Notes[len], LONGEST - len, 0); Good[i].Inside := Town.Inside(Good[i], len);
      end;
      for i := 0 to TUNES - 1 do FillChar(Fresh[i].Notes[len], LONGEST - len, 0);
    end;
    Flush(Output);
  end;
  if Rounds > 0 then LastBest := AsText(Good[0], len);
  Piper.Free; Town.Free;
end;

procedure Test(const Towns: TTowns; const Song: string);
var
  Piper: TPiper; Written: TTunes; T: TTune; len, i, k, j, all: integer; swap: byte; line: string;
  Sum: array[boolean] of double; Least, Free: array[boolean] of integer;

  procedure Clear();
  begin
    Sum[false] := 0; Sum[true] := 0; Least[false] := MaxInt; Least[true] := MaxInt; Free[false] := 0; Free[true] := 0;
  end;

  procedure Add(const Tune: TTune);
  var every: boolean; n: integer;
  begin
    for every := false to true do
    begin
      if every then n := Everybody(Towns, Tune, len) else n := Towns[0].Inside(Tune, len);
      Sum[every] := Sum[every] + n; Least[every] := Min(Least[every], n); Inc(Free[every], Ord(n = 0));
    end;
  end;

  procedure Show(const Name: string);
  begin
    WriteLn(Name, Sum[false] / TRIES:10:1, Least[false]:8, Free[false]:9, Sum[true] / TRIES:16:1, Least[true]:8, Free[true]:9);
  end;

  procedure ReadSong();
  var n: integer;
  begin
    for n := 0 to len - 1 do T.Notes[n] := Pos(Song[n + 1], NAMES) - 1;
  end;

begin
  RandSeed := 1; len := System.Length(Song); all := 0;
  for i := 0 to 7 do Inc(all, Towns[i].Mice);
  FillChar(T, SizeOf(T), 0); ReadSong();
  WriteLn(len, ' notes. Still inside after the tune: ', Towns[0].Inside(T, len), ' of the ', Towns[0].Mice, ' mice that start at the top left, ', Everybody(Towns, T, len), ' of all ', all);
  line := ''; for k := 0 to len do line := line + ' ' + IntToStr(Towns[0].Inside(T, k)); WriteLn('Note by note, top left:', line);
  line := ''; for k := 0 to len do line := line + ' ' + IntToStr(Everybody(Towns, T, k)); WriteLn('Note by note, all:', line);
  WriteLn('Still inside after ', TRIES, ' other tunes of ', len, ' notes');
  WriteLn('                          top left: mean   least  all out       all: mean   least  all out');
  Clear();
  for i := 1 to TRIES do begin for k := 0 to len - 1 do T.Notes[k] := Random(4); Add(T); end;
  Show('random notes              ');
  Clear(); ReadSong();
  for i := 1 to TRIES do
  begin
    for k := len - 1 downto 1 do begin j := Random(k + 1); swap := T.Notes[k]; T.Notes[k] := T.Notes[j]; T.Notes[j] := swap; end;
    Add(T);
  end;
  Show('the same notes, shuffled  ');
  Clear(); Piper := TPiper.Create(); SetLength(Written, TUNES);
  for i := 1 to TRIES div TUNES do begin Piper.Write(Written, len); for k := 0 to TUNES - 1 do Add(Written[k]); end;
  Show('the untrained network     ');
  Piper.Free;
end;

// One maze, drawn at random, and the walk of its mouse.
procedure Show(const Song: string);
var maze, room, k, row, col, note: integer; line, walls: string;

  function Open(ARoom, ANote: integer): boolean;
  begin
    Result := (WallAt(ARoom, ANote) >= 0) and (maze and (1 shl WallAt(ARoom, ANote)) <> 0);
  end;

  function OutAt(): integer;
  var i: integer;
  begin
    room := 0; line := '1';
    for i := 1 to System.Length(Song) do
    begin
      note := Pos(Song[i], NAMES) - 1;
      if Open(room, note) then begin room := room + STEP[note]; line := line + ' ' + Song[i] + ' ' + IntToStr(room + 1); end
      else line := line + ' ' + LowerCase(Song[i]);
      if room = WAY_OUT then Exit(i);
    end;
    Result := 0;
  end;

begin
  line := '';
  repeat maze := Random(4096); k := OutAt(); until k > 12;
  WriteLn('One of the mazes, the way out is 9; the mouse at 1 is out after ', k, ' notes (a small letter: a wall was in the way)');
  WriteLn('+---+---+---+');
  for row := 0 to 2 do
  begin
    walls := '|';
    for col := 0 to 2 do begin walls := walls + ' ' + IntToStr(3 * row + col + 1) + ' '; if (3 * row + col = WAY_OUT) or Open(3 * row + col, 3) then walls := walls + ' ' else walls := walls + '|'; end;
    WriteLn(walls); walls := '+';
    for col := 0 to 2 do if Open(3 * row + col, 1) then walls := walls + '   +' else walls := walls + '---+';
    WriteLn(walls);
  end;
  WriteLn(line);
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
  Song, LastBest: string;
  First: TTunes;
  Towns: TTowns;
  Rounds, i: integer;
  Began: TDateTime;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Began := Now();
  Rounds := StrToIntDef(ParamStr(2), 2400);
  Song := Practise(StrToIntDef(ParamStr(1), 4), Rounds, First, LastBest);
  for i := 0 to 7 do Towns[i] := TTown.Create(i, i);
  WriteLn;
  if Song <> '' then begin Test(Towns, Song); WriteLn; Show(Song); end;
  WriteLn; WriteLn((Now() - Began) * 24 * 60:0:1, ' minutes');
  if Song = '' then Song := LastBest;
  if Song <> '' then
    SavePage('BlindPiper.html', PageText('The blind piper', 'piperView', '{"before":' + JsonText(MiddleTune(Towns, First, System.Length(Song))) +
      ',"after":' + JsonText(Song) + ',"first":' + IntToStr(TUNES) + ',"tries":' + IntToStr(Rounds * TUNES) + '}'));
  for i := 0 to 7 do Towns[i].Free;
  Write('Press ENTER to quit'); ReadLn;
end.
