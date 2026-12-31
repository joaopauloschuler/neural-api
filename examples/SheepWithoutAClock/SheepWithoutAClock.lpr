program SheepWithoutAClock;
(*
While your eyes are shut, the sheep at the foot of your bed have a party. A sheep that goes home early misses most of it. A sheep that stays too long
is caught and pays a fine. No clock and no sign tells it when you will look.

Each sheep is a small recurrent network with 16 units. It hears "eyes shut" once. After that, its only feeling for time is its own last state, which it
gets back five times a second, slightly changed by chance. It earns a biscuit for every second at the party. An evolution strategy trains a first
sheep, and then three copies of it with other fines: the blue sheep (high fine), the orange sheep (medium fine) and the green sheep (low fine).

The simulated people want to look after ten seconds, but they look after 8.4 seconds on average, and they spread widely (Bartholomew, Meck and Cirulli
2015; their values for 6 and 12 seconds, interpolated).

At the end the program writes SheepWithoutAClock.html: there the visitor closes the eyes, and the three sheep have their party in the browser.

  SheepWithoutAClock [SEED]

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R sheepview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, StrUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  STEP = 0.2;                                    // seconds
  WAY = 5;                                       // steps to the party, and back
  LONGEST = 100;                                 // steps of a night
  UNITS = 16; NOISE = 0.1;
  WEIGHTS = (2 + UNITS + 1) * UNITS + (UNITS + 1);
  YOUTH = 120; GROWING = 150;                    // generations: of the first sheep, and of each copy
  WISHED = 10; USUAL = WISHED * 0.837;           // seconds: when a person wants to look, and does on average
  TESTED = 3000; LONG = 300;                     // nights of a report: until you look, and as long as a night can be
  PAIRS = 16; NIGHTS = 60;                       // a generation: 32 tries, and all of them live the same 60 nights
  FIRST_FINE = 12; FINES: array[0..2] of double = (30, 9, 5); // in biscuits
  NAMES: array[0..2] of string = ('The blue sheep', 'The orange sheep', 'The green sheep');
  LEVELS: array[0..2] of string = ('high', 'medium', 'low');  // of the fines
  TITLE = 'How do sheep know when the party is over?';
  PROBLEM = 'While your eyes are shut, the sheep have a party. A sheep that goes home early misses most of it. A sheep that stays too long is caught ' +
    'and pays a fine. No clock and no sign tells it when you will look.';

type
  TGenome = array[0..WEIGHTS - 1] of double;
  TReport = record
    Earned, HomeAt: double;                      // biscuits of a night; when it was back, on average over the long nights
    Caught, Home: integer;                       // nights with a fine; long nights in which it came back
  end;

var
  Net: TNNet; Think, Wish: TNNetFullConnect; Seen: TNNetVolume;
  Blur: array[word] of single;                   // 65,536 numbers from the normal distribution: drawing one of them is quicker than making one
  Biscuits: double; Back: double;                // of the latest night: Back is 0 if the sheep was out of its place when you looked
  Party: string;                                 // what it did in that night: . in its place, - on the way, # at the party

// The second at which a person opens the eyes who wants to do it at ten
function YouLook(): double;
begin
  repeat Result := USUAL * RandG(1, 0.29); until (Result > 1) and (Result < LONGEST * STEP);
end;

procedure Load(const G: TGenome);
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

// One night until you look. In every step the sheep wishes to be at the party (above 0) or in its place. It hears "shut" in the first step, feels
// whether it is out of its place, and gets its own 16 units back, slightly changed by chance.
procedure Live(Look, Fine: double);
var t, i, Place: integer; Mind: TNNetVolume;
begin
  Place := 0; Biscuits := 0; Back := 0; Party := ''; Seen.Fill(0); Mind := Think.Output;
  for t := 0 to Floor(Look / STEP) - 1 do
  begin
    Seen.FData[0] := Ord(t = 0); Seen.FData[1] := Ord(Place > 0);
    if t > 0 then for i := 0 to UNITS - 1 do Seen.FData[2 + i] := Mind.FData[i] + NOISE * Blur[Random(65536)];
    Net.Layers[0].Output.Copy(Seen); Think.ComputeCPU(); Wish.ComputeCPU();        // Net.Compute without its stopwatch, for 100 million steps
    if Wish.Output.FData[0] > 0 then Place := Min(WAY, Place + 1) else Place := Max(0, Place - 1);
    if Place = WAY then Biscuits := Biscuits + STEP; if Place > 0 then Back := (t + 2) * STEP;
    Party := Party + Copy('.----#', Place + 1, 1);
  end;
  if Place > 0 then begin Biscuits := Biscuits - Fine; Back := 0; end;
end;

// Evolution strategy: 16 random changes of all weights, each tried forwards and backwards. The sheep moves towards the ones that earned more.
procedure RaiseSheep(var G: TGenome; Fine: double; Generations: integer; Young: boolean);
var
  gen, p, i, n, q: integer; E: array[0..PAIRS - 1] of TGenome; Pay: array[0..2 * PAIRS - 1] of double; Look: array[0..NIGHTS - 1] of double; Try_, M, V: TGenome; u, Wide, d, Rank: double;
  Up: array[0..PAIRS - 1] of double;
begin
  FillChar(M, SizeOf(M), 0); FillChar(V, SizeOf(V), 0);
  for gen := 1 to Generations do
  begin
    u := gen / Generations; if not Young then u := 0.5 + 0.5 * u; Wide := 0.07 + 0.05 * Sqr(1 - u);        // it gets calmer with age
    for n := 0 to NIGHTS - 1 do Look[n] := YouLook();
    for p := 0 to PAIRS - 1 do
    begin
      for i := 0 to WEIGHTS - 1 do E[p][i] := RandG(0, 1);
      for q := 0 to 1 do
      begin
        for i := 0 to WEIGHTS - 1 do Try_[i] := G[i] + (1 - 2 * q) * Wide * E[p][i];
        Load(Try_); Pay[2 * p + q] := 0; for n := 0 to NIGHTS - 1 do begin Live(Look[n], Fine); Pay[2 * p + q] := Pay[2 * p + q] + Biscuits; end;
      end;
    end;
    for p := 0 to PAIRS - 1 do                   // only the order of the tries counts
    begin
      Rank := 0; for n := 0 to 2 * PAIRS - 1 do Rank := Rank + Sign(Pay[2 * p] - Pay[n]) - Sign(Pay[2 * p + 1] - Pay[n]); Up[p] := Rank / (4 * PAIRS * PAIRS);
    end;
    for i := 0 to WEIGHTS - 1 do                 // a step of Adam
    begin
      d := 0; for p := 0 to PAIRS - 1 do d := d + Up[p] * E[p][i];
      M[i] := 0.9 * M[i] + 0.1 * d; V[i] := 0.99 * V[i] + 0.01 * d * d;
      G[i] := G[i] + 0.05 * (1 - 0.8 * u) * (M[i] / (1 - Power(0.9, gen))) / (Sqrt(V[i] / (1 - Power(0.99, gen))) + 1e-8);
    end;
  end;
end;

function TestSheep(const G: TGenome; Fine: double): TReport;
var k: integer;
begin
  Load(G); Result := Default(TReport);
  for k := 1 to TESTED do
  begin
    Live(YouLook(), Fine);
    Result.Earned := Result.Earned + Biscuits / TESTED;
    Inc(Result.Caught, Ord(Party[Length(Party)] <> '.'));
  end;
  for k := 1 to LONG do
  begin
    Live(LONGEST * STEP, Fine);
    if Back > 0 then begin Inc(Result.Home); Result.HomeAt := Result.HomeAt + Back; end;
  end;
  Result.HomeAt := Result.HomeAt / Max(1, Result.Home);
end;

// Coming home is learned if it happens in most of the long nights.
function ComesHome(const Report: TReport): boolean;
begin Result := Report.Home > LONG / 2; end;

function BackText(const Report: TReport): string;
begin
  if ComesHome(Report) then Result := Format('%.1f s', [Report.HomeAt])
  else Result := IfThen(Report.Caught < TESTED / 2, 'stays home', 'stays away');
end;

// What the test shows about the three sheep, for the terminal and the page.
function LessonText(const Reports: array of TReport): string;
var k: integer; IsLearned: boolean = true; IsLonger: boolean = true; IsCaughtMore: boolean = true;
begin
  for k := 0 to High(Reports) do
  begin
    IsLearned := IsLearned and ComesHome(Reports[k]);
    if k = 0 then Continue;
    IsLonger := IsLonger and (Reports[k].HomeAt > Reports[k - 1].HomeAt);
    IsCaughtMore := IsCaughtMore and (Reports[k].Caught > Reports[k - 1].Caught);
  end;
  if not IsLearned then Exit('Nobody tells the sheep the time. They have only biscuits and fines to learn from, and this time not every sheep learned when to go home.');
  Result := 'Nobody tells the sheep the time. From biscuits and fines alone they learned when to go home. ';
  if not IsLonger then Result := Result + 'This time, a smaller fine did not always make a sheep stay longer.'
  else Result := Result + 'The smaller the fine, the longer a sheep stays' + IfThen(IsCaughtMore, ', and the more often it is caught.', '.');
end;

procedure PrintProblem();
begin
  WriteLn(TITLE);
  WriteLn;
  WriteLn('The problem');
  Say('  ', PROBLEM);
  WriteLn;
  WriteLn('Who plays the sheep?');
  Say('  ', Format('A small neural network for each sheep. It chooses %.0f times a second: to the party, or home to its cushion. The way takes %.0f second. ' +
    'It hears "eyes shut" once, and it knows whether it is on its cushion. It remembers only its own state of a moment ago, and never quite exactly. ' +
    'From this it must feel how much time has passed.', [1 / STEP, WAY * STEP]));
  WriteLn;
  WriteLn('Who plays you?');
  Say('  ', Format('Simulated people who count to %d in their head. As real people do, they count unevenly: they look after %.1f seconds on average, some ' +
    'much earlier and some later.', [WISHED, USUAL]));
  WriteLn;
  WriteLn('The practice (less than a minute)');
  Say('  ', 'A sheep earns 1 biscuit for every second at the party. If you look while it is away from its cushion, it pays a fine. Nobody tells it when to go home.');
end;

procedure PrintRow(const Name: string; Fine: double; const Report: TReport);
begin
  WriteLn(Format('  %-17s %5.0f %11s %12.1f %11.2f', [Name, Fine, BackText(Report), 100 * Report.Caught / TESTED, Report.Earned]));
end;

// One night of the sheep whose weights are in Net, as signs.
procedure PrintNight(const Name: string; Look, Fine: double);
begin
  Live(Look, Fine);
  WriteLn(Format('  %-17s %s  %s', [Name, Party, IfThen(Party[Length(Party)] <> '.', 'caught', IfThen(Back > 0, Format('%.1f s', [Back]), 'stayed home'))]));
end;

// A sheep for the page, with its network.
function JsonSheep(k: integer; const Report: TReport): string;
begin
  Result := Format('{"name":%s,"level":%s,"fine":%.0f,"caught":%d,"comesHome":%s,"back":%s,"net":%s}', [JsonText(NAMES[k]), JsonText(LEVELS[k]), FINES[k],
    Report.Caught, BoolToStr(ComesHome(Report), 'true', 'false'), JsonText(BackText(Report)), JsonNet(Net)]);
end;

const SHOWN = 11;                                // seconds of the night that the terminal shows
var Flock: string = '';                          // the three sheep for the page
  First: TGenome; Sheep: array[0..High(FINES)] of TGenome; k, i: integer;
  Before, After: TReport; Reports: array[0..High(FINES)] of TReport;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; DefaultFormatSettings.ThousandSeparator := ','; RandSeed := StrToIntDef(ParamStr(1), 1);
  Net := TNNet.Create(); Net.AddLayer([TNNetInput.Create(1, 1, 2 + UNITS), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(1)]);
  Think := TNNetFullConnect(Net.Layers[1]); Wish := TNNetFullConnect(Net.Layers[2]); Seen := TNNetVolume.Create(1, 1, 2 + UNITS);
  for i := 0 to High(Blur) do Blur[i] := RandG(0, 1);
  PrintProblem();
  WriteLn(Format('  A first sheep practises %.0n nights with a fine of %d biscuits.', [1.0 * YOUTH * 2 * PAIRS * NIGHTS, FIRST_FINE]));
  repeat                                         // some learn nothing: they stay at the party for good, or never go. Then another first sheep begins.
    for i := 0 to WEIGHTS - 1 do First[i] := RandG(0, 0.1);                        // before the practice: every unit keeps its state, more or less, and the wish says "party"
    for k := 0 to UNITS - 1 do begin First[k * (UNITS + 3) + 2 + k] := First[k * (UNITS + 3) + 2 + k] + 1; First[k * (UNITS + 3)] := RandG(0, 1); end; First[WEIGHTS - 1] := 0.4;
    Before := TestSheep(First, FIRST_FINE); RaiseSheep(First, FIRST_FINE, YOUTH, true); After := TestSheep(First, FIRST_FINE);
    if After.Earned <= 1 then WriteLn('  It did not learn when to go home. Another first sheep practises.');
  until After.Earned > 1;
  WriteLn(Format('  Before the practice it %s biscuits per night. Now it earns %.1f.', [IfThen(Before.Earned < 0, 'lost ', 'earned ') + Format('%.1f', [Abs(Before.Earned)]), After.Earned]));
  WriteLn(Format('  Three copies of it practise %.0n more nights each, with other fines:', [1.0 * GROWING * 2 * PAIRS * NIGHTS]));
  for k := 0 to High(FINES) do
  begin
    WriteLn(Format('    %s, with a %s fine: %.0f biscuits', [LowerCase(NAMES[k]), LEVELS[k], FINES[k]]));
    Sheep[k] := First; RaiseSheep(Sheep[k], FINES[k], GROWING, false);
    Reports[k] := TestSheep(Sheep[k], FINES[k]); AddItem(Flock, JsonSheep(k, Reports[k]));
  end;
  WriteLn;
  WriteLn(Format('The test: %.0n new nights for each sheep', [1.0 * TESTED]));
  WriteLn(Format('  %-17s %5s %11s %12s %11s', ['', 'fine', 'back after', 'caught in', 'biscuits']));
  WriteLn(Format('  %-17s %5s %11s %12s %11s', ['', '', '(average)', '100 nights', 'per night']));
  for k := 0 to High(FINES) do PrintRow(NAMES[k], FINES[k], Reports[k]);
  WriteLn;
  WriteLn(Format('One night: you look after %d seconds', [SHOWN]));
  WriteLn('  . on its cushion    - on the way    # at the party    (5 signs are 1 second)');
  WriteLn;
  WriteLn(Format('  %-17s %-25s%-25s%-7s%s', ['', '0 s', '5 s', '10 s', 'back after']));
  for k := 0 to High(FINES) do begin Load(Sheep[k]); PrintNight(NAMES[k], SHOWN, FINES[k]); end;
  WriteLn;
  WriteLn('What follows');
  Say('  ', LessonText(Reports));
  WriteLn;
  WriteLn('Now close your own eyes, and try to catch them.');
  Seen.Free; Net.Free;
  SavePage('SheepWithoutAClock.html', PageText(TITLE, 'sheepView', Format('{"title":%s,"problem":%s,"lesson":%s,"step":%s,"way":%d,"longest":%d,"units":%d,"noise":%s,"wished":%d,"usual":%s,"tested":%d,"practised":%d,"sheep":[%s]}',
    [JsonText(TITLE), JsonText(PROBLEM), JsonText(LessonText(Reports)), JsonNumber(STEP, 2), WAY, LONGEST, UNITS, JsonNumber(NOISE, 2), WISHED, JsonNumber(USUAL, 2), TESTED,
    (YOUTH + GROWING) * 2 * PAIRS * NIGHTS, Flock]), 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
