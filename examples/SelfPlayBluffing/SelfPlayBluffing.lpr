program SelfPlayBluffing;
(*
SelfPlayBluffing: one small network learns a three-card poker game by playing against itself, with nothing but
candies won or lost as reward (policy gradient, Adam). Its twin starts with the same weights and gets the same
deals, but only ever meets somebody who always pays.

The game. Cards 1, 2, 3; higher wins. Each side puts in one candy and gets one card. The first side bets one more
candy or doesn't. After a bet the other pays one candy to see the cards, or folds and loses its first candy. This is
Kuhn poker after its first player has checked. Unbeatable play bluffs with the 1 in 1/3 of the hands and pays with
the 2 in 1/3.

At the end it writes SelfPlayBluffing.html: a page on which the visitor plays against the network. README.md tells more.

Usage: SelfPlayBluffing [SEED [UPDATES]]      (1 and 20000; an update is 250 hands)

Coded by Claude (AI). GPL v2 or later, like the examples.
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage;

{$R bluffview.res}

const
  BATCH = 250;
  RATE = 0.001;                         // Adam's step; falls to a hundredth over the second half
  PULL = 0.2; DRIFT = 0.002;            // the pull towards its own slowly moving average self
  PLAYED = 3000;                        // hands played with the finished networks
  BETTOR = 0; PAYER = 1;                // the seats
  CURVE_POINTS = 120;                   // of the learning, for the page
  SHOWN_UPDATES: array[0..11] of integer = (0, 50, 100, 200, 400, 600, 800, 1000, 2000, 5000, 10000, 15000);   // these print a line

type
  TBySpot = array[0..1, 1..3] of double;       // seat, card
  TPlayer = record
    Net: TNNet;
    Put, Old: TBySpot;                  // chance of putting a candy in: now, and the average self (as log-odds)
    Mean: TBySpot;                      // average candies won from each spot
  end;
  THand = record a, b: integer; bet, pay: boolean; won: integer; end;     // won: candies for the bettor

var
  Inp, Tgt: TNNetVolume;

function BuildNet(Seed: integer): TNNet;
var i: integer;
begin
  RandSeed := Seed;                     // the twins start with the same weights
  Result := TNNet.Create();
  Result.AddLayer(TNNetInput.Create(5));                 // which card (3), which seat (2)
  Result.AddLayer(TNNetFullConnectReLU.Create(32));
  Result.AddLayer(TNNetFullConnectReLU.Create(32));
  Result.AddLayer(TNNetFullConnectLinear.Create(2));     // keep the candy, or put it in
  Result.SetL2Decay(0);
  Result.SetBatchUpdate(True);
  Result.SetLearningRate(RATE, 0);
  for i := 0 to Result.GetLastLayerIdx do Result.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

function LogOdds(p: double): double;
begin Result := Ln(p / (1 - p)); end;

procedure Ask(NN: TNNet; seat, card: integer; out p: double);
begin
  Inp.Fill(0); Inp.FData[card - 1] := 1; Inp.FData[3 + seat] := 1;
  NN.Compute(Inp);
  p := EnsureRange(1 / (1 + Exp(NN.GetLastLayer.Output.FData[0] - NN.GetLastLayer.Output.FData[1])), 1e-6, 1 - 1e-6);
end;

procedure AskAll(var P: TPlayer);
var s, c: integer;
begin for s := 0 to 1 do for c := 1 to 3 do Ask(P.Net, s, c, P.Put[s, c]); end;

// The deal and both players' dice come from outside, so that the twins get the same luck.
function Play(const P: TPlayer; a, b: integer; da, db: double; AlwaysPays: boolean): THand;
begin
  Result.a := a; Result.b := b;
  Result.bet := da < P.Put[BETTOR, a];
  Result.pay := Result.bet and (AlwaysPays or (db < P.Put[PAYER, b]));
  if Result.bet and not Result.pay then Result.won := 1
  else Result.won := IfThen(a > b, 1, -1) * IfThen(Result.pay, 2, 1);
end;

procedure Learn(var P: TPlayer; const H: array of THand; AlwaysPays: boolean);
var
  Push: TBySpot; Seen: array[0..1, 1..3] of integer;
  i, s, c: integer; g: double;

  // More of what won more candies than usual from this spot, less of what won fewer.
  procedure Note(seat, card: integer; did: boolean; won: double);
  var gain, p1: double;
  begin
    p1 := P.Put[seat, card];
    gain := won - P.Mean[seat, card];
    if did then Push[seat, card] := Push[seat, card] + gain * (1 - p1)
    else Push[seat, card] := Push[seat, card] - gain * p1;
    P.Mean[seat, card] := P.Mean[seat, card] + 0.002 * gain;
    Inc(Seen[seat, card]);
  end;

begin
  FillChar(Push, SizeOf(Push), 0); FillChar(Seen, SizeOf(Seen), 0);
  for i := 0 to High(H) do
  begin
    Note(BETTOR, H[i].a, H[i].bet, H[i].won);
    if H[i].bet and not AlwaysPays then Note(PAYER, H[i].b, H[i].pay, -H[i].won);
  end;
  P.Net.ClearDeltas();
  for s := 0 to 1 do for c := 1 to 3 do if Seen[s, c] > 0 then
  begin
    g := P.Put[s, c];
    g := (Push[s, c] - Seen[s, c] * PULL * g * (1 - g) * (LogOdds(g) - P.Old[s, c])) / Length(H);
    P.Old[s, c] := P.Old[s, c] + DRIFT * (LogOdds(P.Put[s, c]) - P.Old[s, c]);
    Ask(P.Net, s, c, P.Put[s, c]);
    Tgt.Copy(P.Net.GetLastLayer.Output);
    Tgt.FData[1] := Tgt.FData[1] + g; Tgt.FData[0] := Tgt.FData[0] - g;
    P.Net.Backpropagate(Tgt);
  end;
  P.Net.CalcAdamDelta(); P.Net.UpdateWeightsAdam();
  AskAll(P);
end;

procedure Deal(out a, b: integer);
begin
  a := 1 + Random(3); b := 1 + Random(2); if b >= a then Inc(b);
end;

// Candies the bettor wins per hand, on average, when Put holds both seats' chances of putting a candy in.
function Payoff(const Put: TBySpot): double;
var a, b, win: integer;
begin
  Result := 0;
  for a := 1 to 3 do for b := 1 to 3 do if a <> b then
  begin
    win := IfThen(a > b, 1, -1);
    Result := Result + (Put[BETTOR, a] * (Put[PAYER, b] * 2 * win + 1 - Put[PAYER, b]) + (1 - Put[BETTOR, a]) * win) / 6;
  end;
end;

// What two perfect opponents, one per seat, would win over the network's own results; 0 is unbeatable play.
function Exploitability(const Put: TBySpot): double;
var seat, plan, c: integer; Reply: TBySpot; Best: array[0..1] of double;
begin
  for seat := BETTOR to PAYER do
  begin
    Best[seat] := -MaxDouble;
    Reply := Put;
    for plan := 0 to 7 do               // the eight ways to play three cards without dice
    begin
      for c := 1 to 3 do Reply[seat, c] := (plan shr (c - 1)) and 1;
      Best[seat] := Max(Best[seat], IfThen(seat = BETTOR, 1, -1) * Payoff(Reply));
    end;
  end;
  Result := Best[BETTOR] + Best[PAYER];
end;

function IsShown(Update: integer): boolean;
var Shown: integer;
begin
  Result := False;
  for Shown in SHOWN_UPDATES do Result := Result or (Shown = Update);
end;

procedure PrintRates(Update: integer; const Self, Twin: TPlayer);
begin
  WriteLn(Update * BATCH:9, 100 * Self.Put[BETTOR, 1]:9:1, 100 * Self.Put[BETTOR, 2]:7:1, 100 * Self.Put[BETTOR, 3]:7:1,
    100 * Self.Put[PAYER, 1]:9:1, 100 * Self.Put[PAYER, 2]:7:1, 100 * Self.Put[PAYER, 3]:7:1,
    Exploitability(Self.Put):10:4, 100 * Twin.Put[BETTOR, 1]:12:1);
end;

// The chances of one seat with the cards 1, 2 and 3.
function JsonChances(const Put: TBySpot; Seat: integer): string;
var c: integer;
begin
  Result := '';
  for c := 1 to 3 do AddItem(Result, JsonNumber(Put[Seat, c], 6));
end;

// The points of the curve lie closer together at the start, where the network changes most.
function IsCurvePoint(Update, Updates: integer): boolean;
begin
  Result := (Update = 0) or (Trunc(CURVE_POINTS * Sqrt(Update / Updates)) > Trunc(CURVE_POINTS * Sqrt((Update - 1) / Updates)));
end;

var
  P: array[0..1] of TPlayer;            // 0: plays against itself, 1: the twin
  H: array[0..1] of array of THand;
  Bluffs: array[0..1] of integer = (0, 0);
  Seed, Updates, u, i, k, s, c, a, b, Ones: integer; da, db, rateNow: double; Curve: string = '';
begin
  Seed := StrToIntDef(ParamStr(1), 1);
  Updates := StrToIntDef(ParamStr(2), 20000);
  Inp := TNNetVolume.Create(5); Tgt := TNNetVolume.Create(2);
  for k := 0 to 1 do
  begin
    P[k].Net := BuildNet(5000 + Seed); AskAll(P[k]); SetLength(H[k], BATCH);
    for s := 0 to 1 do for c := 1 to 3 do begin P[k].Old[s, c] := LogOdds(P[k].Put[s, c]); P[k].Mean[s, c] := 0; end;
  end;
  RandSeed := 1000 + Seed;
  WriteLn('Seed ', Seed, ', ', P[0].Net.CountWeights(), ' weights. Chances in %; a bet with the 1 is a bluff.');
  WriteLn;
  WriteLn('    hands   bet: 1      2      3   pay: 1      2      3   exploit.  twin bet: 1');
  for u := 0 to Updates do
  begin
    if (u = Updates) or IsShown(u) then PrintRates(u, P[0], P[1]);
    if IsCurvePoint(u, Updates) then AddItem(Curve, Format('[%d,%s]', [u * BATCH, JsonChances(P[0].Put, BETTOR)]));
    if u = Updates then break;
    rateNow := RATE * Min(1, Power(0.01, (u / Updates - 0.5) * 2));
    for k := 0 to 1 do P[k].Net.SetLearningRate(rateNow, 0);
    for i := 0 to BATCH - 1 do
    begin
      Deal(a, b); da := Random; db := Random;
      for k := 0 to 1 do H[k][i] := Play(P[k], a, b, da, db, k = 1);
    end;
    for k := 0 to 1 do Learn(P[k], H[k], k = 1);
  end;
  // The finished networks play on: how often do they bet with the 1?
  RandSeed := 9000 + Seed; Ones := 0;
  for i := 1 to PLAYED do
  begin
    Deal(a, b); da := Random; db := Random;
    if a = 1 then Inc(Ones);
    for k := 0 to 1 do if (a = 1) and Play(P[k], a, b, da, db, k = 1).bet then Inc(Bluffs[k]);
  end;
  WriteLn;
  WriteLn('In ', PLAYED, ' new hands the network got the 1 ', Ones, ' times and bluffed ', Bluffs[0], ' times (theory: 1 in 3); its twin ', Bluffs[1], ' times.');
  SavePage('SelfPlayBluffing.html', PageText('Is it bluffing?', 'bluffView', Format('{"bets":[%s],"pays":[%s],"exploitability":%s,"learning":[%s]}',
    [JsonChances(P[0].Put, BETTOR), JsonChances(P[0].Put, PAYER), JsonNumber(Exploitability(P[0].Put), 6), Curve])));
  for k := 0 to 1 do P[k].Net.Free;
  Tgt.Free; Inp.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
