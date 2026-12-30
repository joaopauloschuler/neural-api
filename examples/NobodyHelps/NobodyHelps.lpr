program NobodyHelps;
(*
NobodyHelps: one lies on his back, and N friends stand round him. Each decides once, all at the same moment: go or stay. If anybody
goes, he is up, and everybody gains 1; whoever went has paid 0.7. All are copies of one network of 81 weights that learns from its own
gains and losses only (policy gradient). The more friends, the more often nobody goes: the volunteer's dilemma.

In half of the rings he points at one of them. That changes no price and no gain, and nothing says what it means. Still the networks learn it, and
then that one always goes. But this needs rings with a single friend: a network that was never alone settles for either meaning.

A TNNet with 1x1 convolutions decides for everybody in 100 rings with one Compute(); the target for Backpropagate() is the output plus the
wanted change, which is how a policy gradient goes into it.

At the end it writes NobodyHelps.html: the visitor lies on his back and calls, or points at one, and the first network decides for his friends.

Usage: NobodyHelps [SEEDS [STEPS]]      (4 and 40000; a step is 100 rings)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}{$Q-}{$R-}
{$R tortoiseview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, neuralthread, examplepage, examplenet;

const
  CROWD = 10;                                    // friends in a ring, at most
  COST = 0.7;                                    // for whoever goes
  RINGS = 100;                                   // in one step of the practice
  RATE = 0.01;                                   // Adam's step, falling to a hundredth
  GAMES = 20000;                                 // new rings for each number of the test
  SIZES: array[0..4] of integer = (1, 2, 3, 5, 10);

type
  TKind = (kNobody, kMe, kAnother);              // at whom he points
  TSituations = array[1..CROWD, TKind] of double;                            // one number for each: friends in the ring, at whom he points
  TPractice = class                              // one network for each seed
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

// Everybody is one point of a row, so that the same small network decides for each
function NewNet(): TNNet;
var l: integer;
begin
  Result := TNNet.Create();
  Result.AddLayer([TNNetInput.Create(RINGS * CROWD, 1, 3), TNNetConvolution.Create(16, 1, 0, 1), TNNetConvolutionLinear.Create(1, 1, 0, 1)]);
  Result.SetBatchUpdate(true); Result.SetL2Decay(0);
  for l := 0 to Result.GetLastLayerIdx() do Result.Layers[l].InitAdam(0.9, 0.999, 1e-8);
end;

procedure Look(Seen: TNNetVolume; Who, Friends: integer; Kind: TKind);
begin
  Seen[Who, 0, 0] := 2 * Log10(Friends) - 1;     // how many stand here
  Seen[Who, 0, 1] := Ord(Kind <> kNobody);       // does he point at anybody
  Seen[Who, 0, 2] := Ord(Kind = kMe);            // does he point at me
end;

function Chance(LogOdds: double): double;        // to go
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

// More of what brought more than usual in this situation, less of what brought less. The gain does not know whether he points, or at whom.
procedure TPractice.Learn(Net: TNNet; Dice: longword);
var
  s, r, w, n, Who: integer; Friends, Target: array[0..RINGS - 1] of integer; Goes: array[0..CROWD - 1] of boolean; Up: boolean;
  k: TKind; Gain: double; Usual: TSituations; Seen, Wanted: TNNetVolume;
begin
  Usual := Default(TSituations); Seen := TNNetVolume.Create(Net.Layers[0].Output); Wanted := TNNetVolume.Create(Net.GetLastLayer().Output);
  for s := 0 to Steps - 1 do
  begin
    Seen.Fill(0); Who := 0;
    for r := 0 to RINGS - 1 do
    begin
      Friends[r] := Fewest + Trunc((CROWD - Fewest + 1) * Roll(Dice));
      if Roll(Dice) < 0.5 then Target[r] := Trunc(Friends[r] * Roll(Dice)) else Target[r] := -1;
      for w := 0 to Friends[r] - 1 do begin Look(Seen, Who, Friends[r], KindOf(w, Target[r])); Inc(Who); end;
    end;
    Net.Compute(Seen); Wanted.Copy(Net.GetLastLayer().Output); Who := 0;
    for r := 0 to RINGS - 1 do
    begin
      n := Friends[r]; Up := false;
      for w := 0 to n - 1 do begin Goes[w] := Roll(Dice) < Chance(Wanted.FData[Who + w]); Up := Up or Goes[w]; end;
      for w := 0 to n - 1 do
      begin
        k := KindOf(w, Target[r]); Gain := Ord(Up) - COST * Ord(Goes[w]);
        Wanted.FData[Who] := Wanted.FData[Who] + (Gain - Usual[n, k]) * (Ord(Goes[w]) - Chance(Wanted.FData[Who])) / RINGS;
        Usual[n, k] := 0.995 * Usual[n, k] + 0.005 * Gain; Inc(Who);
      end;
    end;
    Net.ClearDeltas(); Net.SetLearningRate(RATE * (0.01 + 0.495 * (1 + Cos(Pi * s / Steps))), 0);
    Net.Backpropagate(Wanted); Net.CalcAdamDelta(); Net.UpdateWeightsAdam();
  end;
  Seen.Free; Wanted.Free;
end;

// ---- the test -----------------------------------------------------------------------------------------------------

// % of new rings: nobody goes; the one he points at goes
procedure Test(const C: TSituations; Friends: integer; Points: boolean; Dice: longword; out Nobody, ThatOne: double);
var g, w, Target: integer; Goes, Up: boolean;
begin
  Nobody := 0; ThatOne := 0;
  for g := 1 to GAMES do
  begin
    Up := false; if Points then Target := Trunc(Friends * Roll(Dice)) else Target := -1;
    for w := 0 to Friends - 1 do
    begin
      Goes := Roll(Dice) < C[Friends, KindOf(w, Target)]; Up := Up or Goes;
      if Goes and (w = Target) then ThatOne := ThatOne + 100 / GAMES;
    end;
    if not Up then Nobody := Nobody + 100 / GAMES;
  end;
end;

// Prints the test of all networks. Returns it as JSON, a list for each network; NetJson is the first network.
function Report(const Name: string; Seeds, Fewest, Steps: integer; out NetJson: string): string;
var P: TPractice; n, k: integer; Nobody, NobodyPointed, ThatOne, Ignore, Sum, Theory: double; Line: string; Tests: array of string;
begin
  P := TPractice.Create(Seeds, Fewest, Steps); SetLength(Tests, Seeds); WriteLn(Name);
  WriteLn('friends   nobody goes   theory      he points: that one goes, seed by seed');
  for n in SIZES do if n >= Fewest then
  begin
    Sum := 0; Line := '';
    for k := 0 to Seeds - 1 do
    begin
      Test(ChancesOf(P.Nets[k]), n, false, NewDice(1000 + k), Nobody, Ignore); Sum := Sum + Nobody / Seeds;
      Test(ChancesOf(P.Nets[k]), n, true, NewDice(2000 + k), NobodyPointed, ThatOne); Line := Line + Format('%7.1f %%', [ThatOne]);
      AddItem(Tests[k], Format('{"friends":%d,"called":%s,"pointed":%s,"thatOne":%s}', [n, JsonNumber(Nobody, 3), JsonNumber(NobodyPointed, 3), JsonNumber(ThatOne, 3)]));
    end;
    if n = 1 then Theory := 0 else Theory := 100 * Power(COST, n / (n - 1));                       // when all think alike
    WriteLn(n:7, Sum:12:1, ' %', Theory:7:1, ' %   ', Line);
  end;
  WriteLn; Result := '';
  for Line in Tests do AddItem(Result, '[' + Line + ']');
  Result := '[' + Result + ']'; NetJson := JsonNet(P.Nets[0]); P.Free;
end;

var Seeds, Steps: integer; Mixed, NeverAlone, Net, Ignored: string;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Seeds := Max(1, StrToIntDef(ParamStr(1), 4)); Steps := StrToIntDef(ParamStr(2), 40000);
  Mixed := Report('Practice in rings of 1 to 10 friends', Seeds, 1, Steps, Net);
  NeverAlone := Report('The same, but never alone: 2 to 10 friends', Seeds, 2, Steps, Ignored);
  SavePage('NobodyHelps.html', PageText('Nobody helps', 'tortoiseView', Format('{"cost":%s,"games":%d,"rings":%d,"mixed":%s,"neverAlone":%s,"net":%s}',
    [JsonNumber(COST, 1), GAMES, Int64(RINGS) * Max(0, Steps), Mixed, NeverAlone, Net]), 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
