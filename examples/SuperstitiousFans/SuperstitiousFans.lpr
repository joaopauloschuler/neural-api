program SuperstitiousFans;
(*
Your team scores while you have a sock on your ear. Did the sock help, or was it luck? One goal cannot tell.

Football fans watch TV in groups of five and always do one of six things. Every fan is a small network. Each minute it sees the screen (a small
gray picture with 22 players, the ball and the clock) and picks one thing. After a goal it does more of what it was just doing: a step of plain
policy gradient. There is no other pay, no memory and no talk.

First the goals fall by pure luck, so every habit is a superstition: five fans at their first goals, then many fans who learn slowly or fast.
In the second test the cat really helps: a goal is twice as likely while a fan holds it. Do the fans find that out?

Usage: SuperstitiousFans [FAMILIES [FAMILY]]      (30 37899)
FAMILIES: groups of five fans in the first test. FAMILY: the seed of the five fans at their first goals.
Writes SuperstitiousFans.html, a page on which five fans learn in the browser.

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$modeswitch advancedrecords}{$MINFPCONSTPREC 64}{$Q-}{$R-}
{$R fansview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Classes, Math, neuralnetwork, neuralvolume, neuralthread, examplepage, examplenet;

const
  WIDE = 32; TALL = 24;                          // points of the picture on the screen
  THINGS = 6; FANS = 5;
  MATCHES = 34; MINUTES = 90; SEASON = MATCHES * MINUTES;
  CHANCE = 1 / 90;                               // of a goal in any minute: one goal in a match, on average
  HABIT = 0.8;                                   // a habit: one thing, more than 80 % of the time
  RATES: array[0..3] of double = (0.01, 0.03, 0.06, 0.12);
  LEARNERS: array[0..High(RATES)] of string = ('very slow', 'slow', 'quick', 'fast');
  NAMES: array[0..THINGS - 1] of string = ('just sit', 'sock on the ear', 'one leg', 'cap backwards', 'hold the cat', 'toilet');
  SHORT_NAMES: array[0..THINGS - 1] of string = ('sit', 'sock', 'one leg', 'cap', 'cat', 'toilet');
  LUCKY = 4;                                     // the cat, in the second test
  CAT_FAMILIES = 15; CAT_SEASONS = 10;           // in the second test
  SHOWN_FAMILY = 37899;                          // searched for: each of these five gets another habit
  NEWBORNS = 40;                                 // untaught fans for the page
  TITLE = 'Did the lucky sock help? How football fans get superstitious';
  PROBLEM = 'Your team scores while you have a sock on your ear. Should you put it on again? If the sock helped, yes. If it was luck, you will sit there with a sock on your ear for nothing. One goal cannot tell you which.';
  DIGITS: array[0..9] of string = ('111101101101111', '010110010010111', '111001111100111', '111001111001111', '101101111001001', '111100111001111', '111100111101111', '111001001001001', '111101111101111', '111101111001111');

type
  TChances = array[0..THINGS - 1] of double;
  TCounts = array[0..High(RATES)] of integer;    // one number for each speed of learning

  { Random numbers that need no global state, so that every thread has its own. }
  TDice = record
    S: QWord;
    procedure Start(Seed: QWord);
    function One(): double;
  end;

  { One fan: a network and nothing else. }
  TFan = class
    Net: TNNet; Seen, Wanted: TNNetVolume; Own: integer;
    constructor Create(Seed: integer; ARate: double);
    destructor Destroy(); override;
    procedure Watch(Picture: TNNetVolume; out P: TChances);
    function Minute(Family, AMinute: integer; out P: TChances): integer;
    procedure Goal(const P: TChances; Did: integer);
  end;

  { Many families at one speed of learning. }
  TTrial = class
    Families, Seasons: integer; Rate, Boost: double; Crowd: array of TFan; Test: array of TNNetVolume;
    Settled, Favourite: array of integer;        // after how many goals a habit was there, or -1; the thing done most in the end
    Before, Shares: array of TChances;           // how often each thing is done: untaught, in the end
    constructor Create(AFamilies, ASeasons: integer; ARate, ABoost: double);
    destructor Destroy(); override;
    procedure Live(Index, Threads: integer);
    procedure LiveOne(k: integer);
  end;

procedure TDice.Start(Seed: QWord);
var i: integer;
begin
  S := QWord(88172645463325252) xor (Seed * QWord(11400714819323198485)); if S = 0 then S := 1;
  for i := 1 to 20 do One();
end;

function TDice.One(): double;
begin
  S := S xor (S shl 13); S := S xor (S shr 7); S := S xor (S shl 17); Result := (S shr 11) / 9007199254740992.0;
end;

// ---- the match on the screen --------------------------------------------------------------------------------------------------------------

// The goals of one family's team: a throw for every minute, with these dice and no others. Below CHANCE is a goal.
function GoalDice(Family: integer): TDice;
begin
  Result.Start(1000003 + QWord(Family));
end;

// What is on the screen in one minute: the grass, 22 players round the ball, the clock. The picture knows nothing about goals.
procedure Screen(V: TNNetVolume; Minute: integer; var Dice: TDice);
  procedure Dot(x, y: integer; Light: double);
  begin
    if (x >= 0) and (x < WIDE) and (y >= 0) and (y < TALL) then V[x, y, 0] := Light;
  end;
var x, y, k, d: integer; bx, by: double;
begin
  for y := 0 to TALL - 1 do for x := 0 to WIDE - 1 do V[x, y, 0] := -0.35 + 0.12 * Ord(Odd(x div 4)) + 0.06 * (Dice.One() - 0.5);
  for y := 6 to TALL - 1 do Dot(WIDE div 2, y, 0.1);
  bx := WIDE * (0.08 + 0.84 * Dice.One()); by := 6 + (TALL - 7) * Dice.One();
  for k := 0 to 21 do
  begin
    x := Round(0.45 * bx + (WIDE - 1) * 0.55 * Dice.One()); y := Round(0.35 * by + 2 + (TALL - 3) * 0.65 * Dice.One());
    if y > 5 then Dot(x, y, IfThen(Odd(k), 0.75, -0.95));
  end;
  Dot(Round(bx), Round(by), 1);
  for y := 0 to 5 do for x := 0 to 8 do Dot(x, y, -1);
  for d := 0 to 1 do for k := 0 to 14 do
    if DIGITS[IfThen(d = 0, Minute div 10, Minute mod 10)][k + 1] = '1' then Dot(1 + 4 * d + k mod 3, k div 3, 1);
end;

function NewPicture(): TNNetVolume; begin Result := TNNetVolume.Create(WIDE, TALL, 1); end;

// ---- a fan --------------------------------------------------------------------------------------------------------------------------------

constructor TFan.Create(Seed: integer; ARate: double);
begin
  RandSeed := Seed; Own := Seed; Net := TNNet.Create();
  Net.AddLayer([TNNetInput.Create(WIDE, TALL, 1), TNNetConvolutionReLU.Create(8, 3, 1, 1), TNNetMaxPool.Create(2), TNNetConvolutionReLU.Create(12, 3, 1, 1), TNNetMaxPool.Create(4),
    TNNetFullConnectReLU.Create(16), TNNetFullConnectLinear.Create(THINGS)]);
  Net.GetLastLayer().MulWeights(0.1);            // untaught, it has no favourite: about one in six for everything
  Net.SetLearningRate(ARate, 0); Net.SetL2Decay(0); Seen := NewPicture(); Wanted := TNNetVolume.Create(THINGS);
end;

destructor TFan.Destroy(); begin Net.Free; Seen.Free; Wanted.Free; inherited Destroy(); end;

procedure TFan.Watch(Picture: TNNetVolume; out P: TChances);
var a: integer; Best, Sum: double;
begin
  Net.Compute(Picture); Net.GetOutput(Wanted); Best := Wanted.GetMax(); Sum := 0;
  for a := 0 to THINGS - 1 do begin P[a] := Exp(Wanted.FData[a] - Best); Sum := Sum + P[a]; end;
  for a := 0 to THINGS - 1 do P[a] := P[a] / Sum;
end;

// One minute of one match: looks at the screen and picks something to do. The same minute always comes out the same.
function TFan.Minute(Family, AMinute: integer; out P: TChances): integer;
var Dice: TDice; r: double;
begin
  Dice.Start(500000000 + QWord(Family) * 1000003 + QWord(AMinute)); Screen(Seen, AMinute mod MINUTES + 1, Dice); Watch(Seen, P);
  Dice.Start(900000000 + QWord(Own) * 1000003 + QWord(AMinute)); r := Dice.One(); Result := 0;
  while (Result < THINGS - 1) and (r >= P[Result]) do begin r := r - P[Result]; Inc(Result); end;
end;

// The whole of the learning: the pay is 1, so what was done gets more likely in what was seen. The network still holds that picture.
procedure TFan.Goal(const P: TChances; Did: integer);
var a: integer;
begin
  for a := 0 to THINGS - 1 do Wanted.FData[a] := Wanted.FData[a] + Ord(a = Did) - P[a];
  Net.Backpropagate(Wanted);
end;

// How often each thing is done, over a match that nobody has seen before
function HowOften(Fan: TFan; const Test: array of TNNetVolume): TChances;
var V: TNNetVolume; P: TChances; a: integer;
begin
  Result := Default(TChances);
  for V in Test do begin Fan.Watch(V, P); for a := 0 to THINGS - 1 do Result[a] := Result[a] + P[a] / Length(Test); end;
end;

procedure Sort(var A: array of double);
var i, k: integer; x: double;
begin
  for i := 1 to High(A) do begin x := A[i]; k := i; while (k > 0) and (A[k - 1] > x) do begin A[k] := A[k - 1]; Dec(k); end; A[k] := x; end;
end;

function Highest(const P: TChances): integer;
var a: integer;
begin
  Result := 0; for a := 1 to THINGS - 1 do if P[a] > P[Result] then Result := a;
end;

// ---- many families ------------------------------------------------------------------------------------------------------------------------

constructor TTrial.Create(AFamilies, ASeasons: integer; ARate, ABoost: double);
var k: integer; Dice: TDice; Threads: TNeuralThreadList;
begin
  Families := AFamilies; Seasons := ASeasons; Rate := ARate; Boost := ABoost; k := Families * FANS;
  SetLength(Crowd, k); SetLength(Settled, k); SetLength(Favourite, k); SetLength(Before, k); SetLength(Shares, k);
  for k := 0 to High(Crowd) do Crowd[k] := TFan.Create(k + 1, Rate);
  SetLength(Test, MINUTES div 3); Dice.Start(5); for k := 0 to High(Test) do begin Test[k] := NewPicture(); Screen(Test[k], 3 * k + 2, Dice); end;
  Threads := TNeuralThreadList.Create(NeuralDefaultThreadCount()); Threads.StartProc(@Live); Threads.Free;
end;

destructor TTrial.Destroy();
var F: TFan; V: TNNetVolume;
begin
  for F in Crowd do F.Free; for V in Test do V.Free; inherited Destroy();
end;

procedure TTrial.Live(Index, Threads: integer);
var k: integer;
begin
  k := Index; while k < Length(Crowd) do begin LiveOne(k); Inc(k, Threads); end;
end;

// The life of one fan. Minutes without a goal teach nothing, so only the others are computed.
procedure TTrial.LiveOne(k: integer);
var F: TFan; m, Did, Goals: integer; Luck: TDice; u: double; P: TChances;
begin
  F := Crowd[k]; Goals := 0; Settled[k] := -1; Before[k] := HowOften(F, Test);
  Luck := GoalDice(k div FANS);
  for m := 0 to Seasons * SEASON - 1 do
  begin
    u := Luck.One(); if u >= CHANCE * Max(1, Boost) then continue;
    Did := F.Minute(k div FANS, m, P); if u >= CHANCE * IfThen(Did = LUCKY, Boost, 1) then continue;
    F.Goal(P, Did); Inc(Goals);
    if (Settled[k] < 0) and (MaxValue(HowOften(F, Test)) > HABIT) then Settled[k] := Goals;
  end;
  Shares[k] := HowOften(F, Test);
  Favourite[k] := Highest(Shares[k]);
end;

// ---- the reports --------------------------------------------------------------------------------------------------------------------------

procedure TellProblem();
begin
  WriteLn(TITLE);
  WriteLn(LineEnding, 'The problem');
  Say('  ', PROBLEM);
  WriteLn(LineEnding, 'The practice (some minutes)');
  Say('  ', 'Football fans watch TV and always do one of six things: just sit, have a sock on the ear, stand on one leg, wear the cap backwards, hold the cat, or sit on the toilet.');
  Say('  ', 'A small neural network decides for each fan. It sees only the TV and learns only from goals: after a goal, all fans do more of what they were just doing.');
  Say('  ', 'A habit is one thing that a fan does more than 80 % of the time.');
end;

// Five fans who learn fast: what each of them does at the first goals, and how often after learning from it
procedure Family(Which: integer; Rate: double);
const GOALS_SHOWN = 4;
var F: array[0..FANS - 1] of TFan; First: array[0..FANS - 1] of integer; Test: array of TNNetVolume; Dice: TDice; P, Q: TChances; m, k, i, Goals, Did, Faithful, Different: integer; Line: string;
begin
  for k := 0 to FANS - 1 do F[k] := TFan.Create(Which * FANS + k + 1, Rate);
  SetLength(Test, MINUTES div 3); Dice.Start(5); for k := 0 to High(Test) do begin Test[k] := NewPicture(); Screen(Test[k], 3 * k + 2, Dice); end;
  WriteLn(LineEnding, 'How a habit begins: five fans who learn fast');
  Say('  ', 'Nothing they do helps: the goals fall by pure luck. What was each fan doing at the goal, and how much of the time does the fan do it after learning from this goal?');
  Line := ''; for k := 1 to FANS do Line := Line + Format('   %-12s', ['fan ' + IntToStr(k)]);
  WriteLn(LineEnding, '    goal', TrimRight(Line));
  Dice := GoalDice(Which); Goals := 0; m := 0; Faithful := (1 shl FANS) - 1;
  while Goals < GOALS_SHOWN do
  begin
    if Dice.One() < CHANCE then
    begin
      Inc(Goals); Line := '';
      for k := 0 to FANS - 1 do
      begin
        Did := F[k].Minute(Which, m, P); F[k].Goal(P, Did); Q := HowOften(F[k], Test);
        Line := Line + Format('   %-7s %3.0f %%', [SHORT_NAMES[Did], 100 * Q[Did]]);
        if Goals = 1 then First[k] := Did else if Did <> First[k] then Faithful := Faithful and not (1 shl k);
      end;
      WriteLn(Format('    %4d', [Goals]), Line);
    end;
    Inc(m);
  end;
  WriteLn;
  Different := 0; for k := 0 to FANS - 1 do for i := 0 to k - 1 do Inc(Different, Ord(First[i] <> First[k]));
  Say('  ', Format('%s kept to what they did at the first goal. The reason: who does one thing more often is more often doing it at the next goal, and then learns it again.',
    [BoolToStr(PopCnt(DWord(Faithful)) = FANS, 'All five', Format('%d of the %d fans', [PopCnt(DWord(Faithful)), FANS]))]));
  if (Which = SHOWN_FAMILY) and (Different = FANS * (FANS - 1) div 2) then Say('  ', '(We picked these five because each of them begins with another thing.)');
  for k := 0 to FANS - 1 do F[k].Free; for k := 0 to High(Test) do Test[k].Free;
end;

// Have: how many fans got a habit at each speed; Goals: after how many goals half of those who ever had one had it, or 0.
procedure Habits(Families: integer; out Have, Goals: TCounts);
var T: TTrial; r, a, k: integer; Low, High_: double; Count: array[0..THINGS - 1] of integer; After: array of double; Line: string;
begin
  WriteLn(LineEnding, 'The first test: goals by pure luck');
  Say('  ', Format('%d fans for each line, about 100 goals each. Nothing helps, so every habit is a superstition.', [Families * FANS]));
  WriteLn(LineEnding, '    learners    learning rate   fans with a habit   typically after');
  for r := 0 to High(RATES) do
  begin
    T := TTrial.Create(Families, 3, RATES[r], 1); FillChar(Count, SizeOf(Count), 0); Have[r] := 0; Low := 1; High_ := 0; SetLength(After, 0);
    for k := 0 to High(T.Crowd) do
    begin
      if T.Shares[k][T.Favourite[k]] > HABIT then begin Inc(Have[r]); Inc(Count[T.Favourite[k]]); end;
      if T.Settled[k] > 0 then begin SetLength(After, Length(After) + 1); After[High(After)] := T.Settled[k]; end;
      for a := 0 to THINGS - 1 do begin Low := Min(Low, T.Before[k][a]); High_ := Max(High_, T.Before[k][a]); end;
    end;
    if Length(After) = 0 then After := [0]; Sort(After); Goals[r] := Round(After[Length(After) div 2]);
    WriteLn(Format('    %-9s %15.2f %17.0f %% %11d goals', [LEARNERS[r], RATES[r], 100 * Have[r] / Length(T.Crowd), Goals[r]]));
    T.Free;
  end;
  WriteLn;
  Say('  ', Format('Before their first goal, these fans did each of the six things %.0f to %.0f %% of the time.', [100 * Low, 100 * High_]));
  if Have[High(RATES)] = 0 then exit;
  Line := ''; for a := 0 to THINGS - 1 do Line := Line + Format('%s %.0f %%%s', [NAMES[a], 100 * Count[a] / Have[High(RATES)], BoolToStr(a = THINGS - 1, '.', ', ')]);
  Say('  ', 'The habits of the fast learners: ' + Line);
end;

// Have: how many fans got a habit at each speed; Found: how many of these habits are the cat.
procedure Luck(Families, Seasons: integer; out Have, Found: TCounts);
var T: TTrial; r, k: integer;
begin
  WriteLn(LineEnding, 'The second test: the cat really helps');
  Say('  ', Format('Now a goal is twice as likely while a fan holds the cat. Do the fans find that out? %d fans for each line, %d seasons. In the last column 100 %% is best; with blind guessing it would be %.0f %%.',
    [Families * FANS, Seasons, 100 / THINGS]));
  WriteLn(LineEnding, '    learners    learning rate   fans with a habit   the habit is the cat');
  for r := 0 to High(RATES) do
  begin
    T := TTrial.Create(Families, Seasons, RATES[r], 2); Found[r] := 0; Have[r] := 0;
    for k := 0 to High(T.Crowd) do if T.Shares[k][T.Favourite[k]] > HABIT then begin Inc(Have[r]); Inc(Found[r], Ord(T.Favourite[k] = LUCKY)); end;
    WriteLn(Format('    %-9s %15.2f %17.0f %% %20.0f %%', [LEARNERS[r], RATES[r], 100 * Have[r] / Length(T.Crowd), 100 * Found[r] / Max(1, Have[r])])); T.Free;
  end;
end;

procedure TellLesson(const Goals, CatHabits, Cats: TCounts);
var Slow, Fast: double;
begin
  Slow := Cats[0] / Max(1, CatHabits[0]); Fast := Cats[High(RATES)] / Max(1, CatHabits[High(RATES)]);
  WriteLn(LineEnding, 'What follows');
  Say('  ', 'Repeating what worked repeats pure luck, too.');
  if (Slow > Fast) and (Goals[High(RATES)] > 0) and (Goals[0] > Goals[High(RATES)]) then
    Say('  ', Format('Fast learners typically have a habit after %d lucky goals; when the cat helps, %.0f %% of their habits are the cat. Very slow learners need more goals, but %.0f %% of their habits are the cat.',
      [Goals[High(RATES)], 100 * Fast, 100 * Slow]))
  else
    Say('  ', 'In this test very slow learners did not find the cat more often than fast ones.');
  WriteLn(LineEnding, 'Give the goals yourself, only while Mia has the sock on her ear.');
end;

// The page gets untaught fans, which are those of the first families above, and the results of both tests.
function PageData(Families: integer; const Have, Goals, CatHabits, Cats: TCounts): string;
var Untaught, HabitRows, CatRows: string; k: integer; F: TFan;
begin
  Untaught := ''; HabitRows := ''; CatRows := '';
  for k := 1 to NEWBORNS do begin F := TFan.Create(k, 0); AddItem(Untaught, JsonNet(F.Net)); F.Free; end;
  for k := 0 to High(RATES) do
  begin
    AddItem(HabitRows, Format('{"rate":%s,"habits":%d,"goals":%d}', [JsonNumber(RATES[k], 2), Have[k], Goals[k]]));
    AddItem(CatRows, Format('{"habits":%d,"cat":%d}', [CatHabits[k], Cats[k]]));
  end;
  Result := Format('{"title":%s,"problem":%s,"wide":%d,"tall":%d,"minutes":%d,"chance":%s,"habit":%s,"fans":%d,"luck":[%s],"catFans":%d,"catSeasons":%d,"cat":[%s],"newborns":[%s]}',
    [JsonText(TITLE), JsonText(PROBLEM), WIDE, TALL, MINUTES, JsonNumber(CHANCE, 9), JsonNumber(HABIT, 2), Families * FANS, HabitRows, CAT_FAMILIES * FANS, CAT_SEASONS, CatRows, Untaught]);
end;

var
  Families: integer; Have, Goals, CatHabits, Cats: TCounts;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Families := StrToIntDef(ParamStr(1), 30);
  TellProblem();
  Family(StrToIntDef(ParamStr(2), SHOWN_FAMILY), RATES[High(RATES)]);
  Habits(Families, Have, Goals);
  Luck(CAT_FAMILIES, CAT_SEASONS, CatHabits, Cats);
  TellLesson(Goals, CatHabits, Cats);
  SavePage('SuperstitiousFans.html', PageText(TITLE, 'fansView', PageData(Families, Have, Goals, CatHabits, Cats), 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
