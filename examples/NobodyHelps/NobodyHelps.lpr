program NobodyHelps;
(*
NobodyHelps: a tortoise lies on its back and calls for help. One friend is enough to turn it over. But that is work, so each friend hopes that
another one comes: with one friend help nearly always comes, with ten friends nobody comes in two of three calls (the volunteer's dilemma).

All friends decide at the same moment: come or stay. If anybody comes, each friend gains 1; a friend who comes loses 0.7. One network of
81 weights decides for each friend. It learns from its own gains and losses only (policy gradient).

In half of the calls the tortoise also points at one friend. That changes no gain, and nothing says what it means. Still the networks learn it, and
then that friend comes. But this needs practice with only one friend: without it, a network settles for either meaning.

A TNNet with 1x1 convolutions decides for all friends in 100 calls with one Compute(); the target for Backpropagate() is the output plus the
wanted change, which is how a policy gradient goes into it.

At the end it writes NobodyHelps.html: the visitor is the tortoise, calls or points, and the first network decides for the friends.

Usage: NobodyHelps [NETWORKS [STEPS]]      (4 and 40000; a step is 100 calls)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}{$Q-}{$R-}
{$R tortoiseview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, neuralthread, examplepage, examplenet;

const
  TITLE = 'Ten friends, and nobody helps?';
  CROWD = 10;                                    // friends near the tortoise, at most
  COST = 0.7;                                    // for a friend who comes
  CALLS = 100;                                   // in one step of the practice
  RATE = 0.01;                                   // Adam's step, falling to a hundredth
  TEST_CALLS = 20000;                            // for each number of the test
  FIRM = 95;                                     // % of the test calls that make a habit
  SIZES: array[0..4] of integer = (1, 2, 3, 5, 10);

type
  TKind = (kNobody, kMe, kAnother);              // at whom the tortoise points
  TSituations = array[1..CROWD, TKind] of double;                            // one number for each: friends near the tortoise, at whom it points
  TShares = record Nobody, NobodyPointed, ThatOne: double; end;              // % of the test calls: nobody comes, the same after pointing, that friend comes
  TNetTests = array of TShares;                  // of one network, one for each number of friends
  TNetworksTests = array of TNetTests;
  THabit = (hStays, hUnclear, hComes);           // of the friend that the tortoise points at
  TPractice = class                              // some networks that practise separately
    Nets: array of TNNet; Fewest, Steps: integer;
    constructor Create(Seeds, AFewest, ASteps: integer);
    destructor Destroy(); override;
    procedure Learn(Net: TNNet; Dice: longword);
    procedure Work(Index, ThreadNum: integer);
  end;

function Roll(var Dice: longword): double;       // 0 to 1; every thread has its own dice
begin
  Dice := Dice xor (Dice shl 13); Dice := Dice xor (Dice shr 17); Dice := Dice xor (Dice shl 5);
  Result := Dice / 4294967296.0;
end;

function NewDice(Seed: longword): longword;
var k: integer;
begin
  Result := 88172645 xor (Seed * 2654435761); for k := 1 to 20 do Roll(Result);
end;

function KindOf(Who, Target: integer): TKind;
begin
  if Target < 0 then Result := kNobody else if Who = Target then Result := kMe else Result := kAnother;
end;

// ---- the network --------------------------------------------------------------------------------------------------

// Each friend is one point of a row, so that the same small network decides for each
function NewNet(): TNNet;
var l: integer;
begin
  Result := TNNet.Create();
  Result.AddLayer([TNNetInput.Create(CALLS * CROWD, 1, 3), TNNetConvolution.Create(16, 1, 0, 1), TNNetConvolutionLinear.Create(1, 1, 0, 1)]);
  Result.SetBatchUpdate(true); Result.SetL2Decay(0);
  for l := 0 to Result.GetLastLayerIdx() do Result.Layers[l].InitAdam(0.9, 0.999, 1e-8);
end;

procedure Look(Seen: TNNetVolume; Who, Friends: integer; Kind: TKind);
begin
  Seen[Who, 0, 0] := 2 * Log10(Friends) - 1;     // how many friends are near
  Seen[Who, 0, 1] := Ord(Kind <> kNobody);       // does the tortoise point at anybody
  Seen[Who, 0, 2] := Ord(Kind = kMe);            // does it point at me
end;

function Chance(LogOdds: double): double;        // to come
begin
  Result := 1 / (1 + Exp(-EnsureRange(LogOdds, -30, 30)));
end;

function ChancesOf(Net: TNNet): TSituations;
var n: integer; k: TKind; Seen: TNNetVolume;
begin
  Seen := TNNetVolume.Create(Net.Layers[0].Output); Seen.Fill(0);
  for n := 1 to CROWD do for k in TKind do Look(Seen, 3 * n + Ord(k), n, k);
  Net.Compute(Seen);
  for n := 1 to CROWD do for k in TKind do Result[n, k] := Chance(Net.GetLastLayer().Output.FData[3 * n + Ord(k)]);
  Seen.Free;
end;

// ---- the practice -------------------------------------------------------------------------------------------------

constructor TPractice.Create(Seeds, AFewest, ASteps: integer);
var k: integer; Threads: TNeuralThreadList;
begin
  inherited Create(); Fewest := AFewest; Steps := ASteps; SetLength(Nets, Seeds);
  for k := 0 to Seeds - 1 do begin RandSeed := k + 1; Nets[k] := NewNet(); end;
  Threads := TNeuralThreadList.Create(Min(Seeds, NeuralDefaultThreadCount())); Threads.StartProc(@Work); Threads.Free;
end;

destructor TPractice.Destroy();
var Net: TNNet;
begin
  for Net in Nets do Net.Free;
  inherited Destroy();
end;

procedure TPractice.Work(Index, ThreadNum: integer);
var k: integer;
begin
  k := Index; while k < Length(Nets) do begin Learn(Nets[k], NewDice(k + 1)); Inc(k, ThreadNum); end;
end;

// More of what brought more than usual in this situation, less of what brought less. The gain does not depend on whether the tortoise points, or at whom.
procedure TPractice.Learn(Net: TNNet; Dice: longword);
var
  s, r, w, n, Who: integer; Friends, Target: array[0..CALLS - 1] of integer; Comes: array[0..CROWD - 1] of boolean; Up: boolean;
  k: TKind; Gain: double; Usual: TSituations; Seen, Wanted: TNNetVolume;
begin
  Usual := Default(TSituations); Seen := TNNetVolume.Create(Net.Layers[0].Output); Wanted := TNNetVolume.Create(Net.GetLastLayer().Output);
  for s := 0 to Steps - 1 do
  begin
    Seen.Fill(0); Who := 0;
    for r := 0 to CALLS - 1 do
    begin
      Friends[r] := Fewest + Trunc((CROWD - Fewest + 1) * Roll(Dice));
      if Roll(Dice) < 0.5 then Target[r] := Trunc(Friends[r] * Roll(Dice)) else Target[r] := -1;
      for w := 0 to Friends[r] - 1 do begin Look(Seen, Who, Friends[r], KindOf(w, Target[r])); Inc(Who); end;
    end;
    Net.Compute(Seen); Wanted.Copy(Net.GetLastLayer().Output); Who := 0;
    for r := 0 to CALLS - 1 do
    begin
      n := Friends[r]; Up := false;
      for w := 0 to n - 1 do begin Comes[w] := Roll(Dice) < Chance(Wanted.FData[Who + w]); Up := Up or Comes[w]; end;
      for w := 0 to n - 1 do
      begin
        k := KindOf(w, Target[r]); Gain := Ord(Up) - COST * Ord(Comes[w]);
        Wanted.FData[Who] := Wanted.FData[Who] + (Gain - Usual[n, k]) * (Ord(Comes[w]) - Chance(Wanted.FData[Who])) / CALLS;
        Usual[n, k] := 0.995 * Usual[n, k] + 0.005 * Gain; Inc(Who);
      end;
    end;
    Net.ClearDeltas(); Net.SetLearningRate(RATE * (0.01 + 0.495 * (1 + Cos(Pi * s / Steps))), 0);
    Net.Backpropagate(Wanted); Net.CalcAdamDelta(); Net.UpdateWeightsAdam();
  end;
  Seen.Free; Wanted.Free;
end;

// ---- the test -----------------------------------------------------------------------------------------------------

// % of new calls: nobody comes; the friend that the tortoise points at comes
procedure Test(const C: TSituations; Friends: integer; Points: boolean; Dice: longword; out Nobody, ThatOne: double);
var g, w, Target: integer; Comes, Up: boolean;
begin
  Nobody := 0; ThatOne := 0;
  for g := 1 to TEST_CALLS do
  begin
    Up := false; if Points then Target := Trunc(Friends * Roll(Dice)) else Target := -1;
    for w := 0 to Friends - 1 do
    begin
      Comes := Roll(Dice) < C[Friends, KindOf(w, Target)]; Up := Up or Comes;
      if Comes and (w = Target) then ThatOne := ThatOne + 100 / TEST_CALLS;
    end;
    if not Up then Nobody := Nobody + 100 / TEST_CALLS;
  end;
end;

// The test of network number k of a practice
function TestNet(P: TPractice; k: integer): TNetTests;
var n: integer; C: TSituations; Shares: TShares; Ignore: double;
begin
  Result := nil; C := ChancesOf(P.Nets[k]);
  for n in SIZES do if n >= P.Fewest then
  begin
    Test(C, n, false, NewDice(1000 + k), Shares.Nobody, Ignore);
    Test(C, n, true, NewDice(2000 + k), Shares.NobodyPointed, Shares.ThatOne);
    Insert(Shares, Result, Length(Result));
  end;
end;

// How often the friend that the tortoise points at comes, at least and at most, when others are near
procedure ThatOneRange(const Tests: TNetTests; Fewest: integer; out Low, High: double);
var i: integer; Share: double;
begin
  Low := 100; High := 0;
  for i := 0 to Length(Tests) - 1 do if SIZES[i + Length(SIZES) - Length(Tests)] >= Fewest then
  begin
    Share := Tests[i].ThatOne; Low := Min(Low, Share); High := Max(High, Share);
  end;
end;

function HabitOf(const Tests: TNetTests): THabit;
var Low, High: double;
begin
  ThatOneRange(Tests, 2, Low, High);
  if Low >= FIRM then Result := hComes else if High <= 100 - FIRM then Result := hStays else Result := hUnclear;
end;

function TestsJson(const Tests: TNetTests): string;
var i: integer;
begin
  Result := '';
  for i := 0 to High(Tests) do AddItem(Result, Format('{"friends":%d,"called":%s,"pointed":%s,"thatOne":%s}', [SIZES[i + Length(SIZES) - Length(Tests)],
    JsonNumber(Tests[i].Nobody, 3), JsonNumber(Tests[i].NobodyPointed, 3), JsonNumber(Tests[i].ThatOne, 3)]));
  Result := '[' + Result + ']';
end;

// ---- the words ----------------------------------------------------------------------------------------------------

function CallsText(Share: double): string;       // Share: % of the test calls, at least
begin
  if Share > 99.9999 then Result := 'every test call' else Result := Format('at least %.1f %% of the test calls', [Floor(10 * Share) / 10]);
end;

function NetworksText(Count, Total: integer): string;
begin
  if Total = 1 then Result := 'in this network'
  else if Count = Total then Result := Format('in all %d networks', [Total]) else Result := Format('in %d of %d networks', [Count, Total]);
end;

function CountOf(const All: array of TNetTests; Habit: THabit): integer;
var Tests: TNetTests;
begin
  Result := 0; for Tests in All do Inc(Result, Ord(HabitOf(Tests) = Habit));
end;

// What the friend does that the tortoise points at, and in how many networks
function HabitText(const All: array of TNetTests): string;
var h: THabit; Low, High, Least: double; Tests: TNetTests; Part: string;
begin
  Result := '';
  for h in THabit do if CountOf(All, h) > 0 then
  begin
    Least := 100;
    for Tests in All do if HabitOf(Tests) = h then
    begin
      ThatOneRange(Tests, 2, Low, High);
      if h = hStays then Least := Min(Least, 100 - High) else Least := Min(Least, Low);
    end;
    Part := NetworksText(CountOf(All, h), Length(All)) + ' this friend ';
    case h of
      hStays: Part := Part + 'stays in ' + CallsText(Least);
      hComes: Part := Part + 'comes in ' + CallsText(Least);
      hUnclear: Part := Part + 'sometimes comes and sometimes stays';
    end;
    if Result <> '' then Result := Result + ', and ';
    Result := Result + Part;
  end;
  Result := UpCase(Result[1]) + Copy(Result, 2, Length(Result)) + '.';
end;

// Is there less help, on average, with each larger number of friends?
function IsRising(const Average: TNetTests): boolean;
var i: integer;
begin
  Result := Average[High(Average)].Nobody > Average[0].Nobody + 10;
  for i := 1 to High(Average) do Result := Result and (Average[i].Nobody >= Average[i - 1].Nobody - 1);
end;

function Conclusion(const Average: TNetTests; AllCome: boolean): string;
begin
  if IsRising(Average) then Result := 'The more friends are near, the less help comes: each leaves it to the others.'
  else Result := 'In this run, more friends did not simply mean less help.';
  if not AllCome then Result := Result + ' And pointing at one friend is not reliable here.'
  else if Average[High(Average)].NobodyPointed < Average[High(Average)].Nobody - 10 then Result := Result + ' So if you need help, point at one friend.'
  else Result := Result + ' But if the tortoise points at one friend, that friend comes.';
end;

// Returns the tests as JSON, a list for each network; NetJson is the first network
function PracticeAndTest(Networks, Fewest, Steps: integer; out All: TNetworksTests; out NetJson: string): string;
var P: TPractice; k: integer;
begin
  Flush(Output);
  P := TPractice.Create(Networks, Fewest, Steps); SetLength(All, Networks); Result := '';
  for k := 0 to Networks - 1 do begin All[k] := TestNet(P, k); AddItem(Result, TestsJson(All[k])); end;
  Result := '[' + Result + ']'; NetJson := JsonNet(P.Nets[0]); P.Free;
end;

var
  Networks, Steps, i, k: integer; MixedJson, NeverAloneJson, Net, Ignored: string; Mixed, NeverAlone: TNetworksTests; Average: TNetTests; AllCome: boolean;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Networks := Max(1, StrToIntDef(ParamStr(1), 4)); Steps := Max(0, StrToIntDef(ParamStr(2), 40000));
  WriteLn(TITLE); WriteLn;
  WriteLn('The problem');
  Say('  ', 'A tortoise lies on its back and calls for help. One friend is enough to turn it over. But that is work, so each friend hopes that another one comes. ' +
    'Is the tortoise better off with one friend near it, or with ten?');
  WriteLn;
  WriteLn('The practice (some minutes)');
  Say('  ', Format('Each friend gets 1 point when the tortoise is turned over, but a friend who comes loses %.1f for the work. ' +
    'All decide at the same moment and cannot ask each other.', [COST]));
  Say('  ', 'A small neural network decides for each friend: come or stay. It learns only from these points. In half of the calls the tortoise also points at one friend. ' +
    'That changes no points, and nobody tells the network what it means.');
  WriteLn;
  Write(Format('  %s %.0n calls%s, with 1 to %d friends ... ', [BoolToStr(Networks > 1, IntToStr(Networks) + ' networks practise separately:', 'One network practises:'), 1.0 * CALLS * Steps, BoolToStr(Networks > 1, ' each', ''), CROWD]));
  MixedJson := PracticeAndTest(Networks, 1, Steps, Mixed, Net); WriteLn('done.'); WriteLn;

  Average := nil; SetLength(Average, Length(SIZES)); AllCome := CountOf(Mixed, hComes) = Networks;
  for i := 0 to High(SIZES) do for k := 0 to Networks - 1 do
  begin
    Average[i].Nobody := Average[i].Nobody + Mixed[k][i].Nobody / Networks;
    Average[i].NobodyPointed := Average[i].NobodyPointed + Mixed[k][i].NobodyPointed / Networks;
  end;
  WriteLn('The test: the tortoise only calls');
  Say('  ', Format('How often does nobody come? 0 %% is best. Each network gets %.0n new calls for each line%s.', [1.0 * TEST_CALLS, BoolToStr(Networks > 1, '; the table shows the average', '')]));
  WriteLn;
  WriteLn('    friends near   nobody comes');
  for i := 0 to High(SIZES) do WriteLn(SIZES[i]:16, Average[i].Nobody:13:1, ' %');
  WriteLn;
  Say('  ', Format('With only one friend near, the tortoise gets no help in %.1f %% of its calls; with %d friends, in %.1f %%.', [Average[0].Nobody, CROWD, Average[High(Average)].Nobody]));
  WriteLn;
  WriteLn('The test: the tortoise points at one friend');
  Say('  ', 'Does this friend come, also when others are near? ' + HabitText(Mixed));
  WriteLn;
  WriteLn('How did they learn what pointing means?');
  Write(Format('  %s in the same way, but never with only one friend ... ', [BoolToStr(Networks > 1, IntToStr(Networks) + ' other networks practise', 'Another network practises')]));
  NeverAloneJson := PracticeAndTest(Networks, 2, Steps, NeverAlone, Ignored); WriteLn('done.');
  Say('  ', 'Again the tortoise points at one friend. ' + HabitText(NeverAlone));
  if AllCome and (CountOf(NeverAlone, hStays) > 0) then
    Say('  ', 'So the calls with only one friend teach the meaning: there the tortoise can only point at this one, and if this one stays, nobody comes.');
  WriteLn;
  WriteLn('What follows'); Say('  ', Conclusion(Average, AllCome)); WriteLn;
  WriteLn('Be the tortoise yourself.');
  SavePage('NobodyHelps.html', PageText(TITLE, 'tortoiseView', Format('{"title":%s,"cost":%s,"testCalls":%d,"practiceCalls":%d,"mixed":%s,"neverAlone":%s,"net":%s}',
    [JsonText(TITLE), JsonNumber(COST, 1), TEST_CALLS, Int64(CALLS) * Steps, MixedJson, NeverAloneJson, Net]), 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
