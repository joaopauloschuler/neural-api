program SelfPlayBluffing;
(*
SelfPlayBluffing: why bet on a losing card? If you bet only on good cards, the others give up when you bet; if you
bet on every card, they pay, and you lose. A robot finds its own answer: a small neural network decides for it and
learns by playing against itself, told only how many candies it won or lost (policy gradient, Adam). A second robot
starts with the same weights and gets the same cards, but its opponent always pays.

The game. Cards 1, 2, 3; the higher card wins. Each player puts in one candy and gets one card. One player may bet one
more candy. Then the other pays one more, too, or gives up and loses the first one. This is Kuhn poker after its first
player has checked. The best play bets on the 1 (a bluff) in 1/3 of the hands and pays with the 2 in 1/3.

At the end it writes SelfPlayBluffing.html: a page that tells this story and then lets the visitor play against the
robot. README.md tells more.

Usage: SelfPlayBluffing [SEED [UPDATES]]      (1 and 20000; an update is 250 hands)

Coded by Claude (AI). GPL v2 or later, like the examples.
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, StrUtils, Math, neuralnetwork, neuralvolume, examplepage;

{$R bluffview.res}

const
  BATCH = 250;
  RATE = 0.001;                         // Adam's step; falls to a hundredth over the second half
  PULL = 0.2; DRIFT = 0.002;            // the pull towards its own slowly moving average self
  PLAYED = 3000;                        // hands of the test
  BETTOR = 0; PAYER = 1;                // the seats
  SHOWN_UPDATES: array[0..3] of integer = (0, 200, 600, 2000);   // these print a line
  RARE = 0.05;                          // a robot that bluffs less often almost never bluffs
  NEAR = 0.05;                          // this close to the best rate is "about one hand in three"
  TITLE = 'Why bet on a losing card?';
  PROBLEM = 'If you bet only on good cards, the others notice and give up: nobody pays your bet, and it wins you nothing extra. ' +
    'If you bet on every card, they pay, and you lose. How often should you bluff, that is, bet on a bad card?';
  RULES: array[0..3] of string = ('There are three cards: 1, 2 and 3. Each of the two players puts in one candy and gets one card, which only he sees.',
    'One player may bet: put in one more candy.', 'Then the other one pays one more candy, too, or gives up and loses the first one.',
    'If nobody gives up, the higher card takes all candies.');
  REASON = 'With the worst card, the best rate is one bluff in three hands. If you bluff more often, the others pay whenever they have the 2, ' +
    'and catch you. If you bluff less often, they always give up the 2, and your 3 wins nothing extra. At one in three, paying and giving up are equally good for them.';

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
  RandSeed := Seed;                     // both robots start with the same weights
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

// The deal and both players' dice come from outside, so that both robots get the same luck.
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

procedure PrintProblem(Hands: integer);
var Rule: string;
begin
  WriteLn(TITLE);
  WriteLn;
  WriteLn('The problem');
  Say('  ', PROBLEM);
  WriteLn;
  WriteLn('The game');
  for Rule in RULES do Say('  ', Rule);
  WriteLn;
  WriteLn('The practice (some seconds)');
  Say('  ', Format('A small neural network decides for a robot. The robot plays %.0n hands against itself and is told only how many candies it won ' +
    'or lost. Nobody tells it to bluff.', [1.0 * Hands]));
  WriteLn;
  Say('  ', 'In how many of 100 hands with the 1, and with the 3, does the robot bet? And how many candies would a perfect player, who knows ' +
    'its habits but not its card, win from it in 100 hands? Fewer candies: the robot plays better.');
  WriteLn;
  WriteLn('      hands   bets on the 1   bets on the 3     the perfect');
  WriteLn('     played       (a bluff)                     player wins');
end;

procedure PrintRates(const Name: string; const Put: TBySpot);
begin
  WriteLn('  ', Name:9, 100 * Put[BETTOR, 1]:16:0, 100 * Put[BETTOR, 3]:16:0, 50 * Exploitability(Put):9:1, ' candies');       // Exploitability counts two hands, one in each seat
end;

// The chances of one seat with the cards 1, 2 and 3.
function JsonChances(const Put: TBySpot; Seat: integer): string;
var c: integer;
begin
  Result := '';
  for c := 1 to 3 do AddItem(Result, JsonNumber(Put[Seat, c], 6));
end;

function HasLearned(const Put: TBySpot): boolean;
begin Result := Put[BETTOR, 3] - Put[BETTOR, 1] >= 0.3; end;

function IsBluffing(const Put: TBySpot): boolean;
begin Result := HasLearned(Put) and (Put[BETTOR, 1] >= RARE); end;

// What the robot does with the worst card, in one sentence.
function HabitText(const Put: TBySpot): string;
begin
  if not HasLearned(Put) then Result := 'The robot has not learned the game yet: its bet says little about its card.'
  else if not IsBluffing(Put) then Result := 'The robot almost never bluffs.'
  else if Abs(Put[BETTOR, 1] - 1 / 3) < NEAR then Result := 'With the worst card the robot bets in about one hand in three.'
  else Result := Format('With the worst card the robot bets in %.0f of 100 hands.', [100 * Put[BETTOR, 1]]);
end;

// Prints a hand in which the other player gave up; Hand.a = 0 means that the test had none.
procedure PrintGivenUp(const Name: string; const Hand: THand);
begin
  if Hand.a = 0 then Exit;
  WriteLn;
  WriteLn('  ', Name);
  Say('    ', Format('The robot has the %d and bets. The other player has the %d and gives up. The robot wins one candy%s.',
    [Hand.a, Hand.b, IfThen(Hand.a > Hand.b, ', as it would have without its bet', ' with the lower card')]));
end;

procedure PrintConclusion(const Robot, Second: TBySpot);
begin
  WriteLn;
  WriteLn('What follows');
  Say('  ', HabitText(Robot) + IfThen(IsBluffing(Robot), ' Nobody told it to bluff.') +
    IfThen(IsBluffing(Robot) and HasLearned(Second) and not IsBluffing(Second), ' The second robot, whose opponent never gave up, almost never bluffs.'));
  WriteLn;
end;

function PageData(const Put: TBySpot; Hands: integer): string;
var Rule: string; RuleList: string = '';
begin
  for Rule in RULES do AddItem(RuleList, JsonText(Rule));
  Result := Format('{"title":%s,"problem":%s,"rules":[%s],"habit":%s,"reason":%s,"isBluffing":%s,"hands":%d,"bets":[%s],"pays":[%s]}',
    [JsonText(TITLE), JsonText(PROBLEM), RuleList, JsonText(HabitText(Put)), JsonText(REASON), BoolToStr(IsBluffing(Put), 'true', 'false'), Hands,
    JsonChances(Put, BETTOR), JsonChances(Put, PAYER)]);
end;

const
  BEST_PLAY: TBySpot = ((1 / 3, 0, 1), (0, 1 / 3, 1));
var
  P: array[0..1] of TPlayer;            // 0: the robot, 1: the second robot, whose opponent always pays
  H: array[0..1] of array of THand;
  Bluffs: array[0..1] of integer = (0, 0);
  Hand: THand;
  GivenUp: array[1..3] of THand;        // by the robot's card: the first hand of the test in which the other player gave up
  Seed, Updates, u, i, k, s, c, a, b, Ones: integer; da, db, rateNow: double;
begin
  Seed := StrToIntDef(ParamStr(1), 1);
  Updates := StrToIntDef(ParamStr(2), 20000);
  PrintProblem(Updates * BATCH);
  Inp := TNNetVolume.Create(5); Tgt := TNNetVolume.Create(2);
  for k := 0 to 1 do
  begin
    P[k].Net := BuildNet(5000 + Seed); AskAll(P[k]); SetLength(H[k], BATCH);
    for s := 0 to 1 do for c := 1 to 3 do begin P[k].Old[s, c] := LogOdds(P[k].Put[s, c]); P[k].Mean[s, c] := 0; end;
  end;
  RandSeed := 1000 + Seed;
  for u := 0 to Updates do
  begin
    if (u = Updates) or IsShown(u) then PrintRates(Format('%.0n', [1.0 * u * BATCH]), P[0].Put);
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
  PrintRates('best play', BEST_PLAY);
  WriteLn;
  WriteLn('Why one hand in three?');
  Say('  ', REASON);
  RandSeed := 9000 + Seed; Ones := 0;
  FillChar(GivenUp, SizeOf(GivenUp), 0);
  for i := 1 to PLAYED do
  begin
    Deal(a, b); da := Random; db := Random;
    if a = 1 then Inc(Ones);
    for k := 0 to 1 do
    begin
      Hand := Play(P[k], a, b, da, db, k = 1);
      if (a = 1) and Hand.bet then Inc(Bluffs[k]);
      if (k = 0) and Hand.bet and not Hand.pay and (b = 2) and (GivenUp[a].a = 0) then GivenUp[a] := Hand;
    end;
  end;
  WriteLn;
  WriteLn('The test');
  Say('  ', Format('%.0n new hands, in which the robot may bet. The other player decides like the robot. The robot got the 1, the worst card, ' +
    '%d times and bluffed %d times.', [1.0 * PLAYED, Ones, Bluffs[0]]));
  PrintGivenUp('A good card:', GivenUp[3]);
  PrintGivenUp('A bluff:', GivenUp[1]);
  WriteLn;
  Say('  ', Format('A second robot practised with the same cards, but its opponent always paid. In the test it got the 1 just as often and ' +
    'bluffed %d times.', [Bluffs[1]]));
  PrintConclusion(P[0].Put, P[1].Put);
  WriteLn('Play against the robot yourself.');
  SavePage('SelfPlayBluffing.html', PageText(TITLE, 'bluffView', PageData(P[0].Put, Updates * BATCH)));
  for k := 0 to 1 do P[k].Net.Free;
  Tgt.Free; Inp.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
