program IteratedLearning;
(*
IteratedLearning: signs that are passed on to children who see only a part of them get a rule, and nobody taught them one.

Two small networks invent signs for sixteen cards (four animals, four things that they do); a sign is a place for each of two
arms. The speaker sees a card and makes a sign, the listener sees the sign and picks a card. The signs work, but follow no rule.
Then comes a chain of children. Each learns ten of its parent's signs by heart, has to guess the other six, plays the game with
a new listener, and is the next parent. A sign without a rule cannot be guessed and gets lost; what follows a rule survives.
Controls: children who see all sixteen signs, and no children at all.

Usage: IteratedLearning [SEED [CHAINS]]      (1 and 16)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R signsview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage;

const
  WHO: array[0..3] of string = ('pig', 'bear', 'fish', 'snail');
  WHAT: array[0..3] of string = ('sleeps', 'dances', 'flies', 'cycles');
  CARDS = 16;                                    // card = 4 * who + what
  ARMS = 2; PLACES = 5; HIDDEN = 64;
  SHOWN = 10;                                    // so many of the sixteen signs a child gets to see
  GENERATIONS = 20;
  LESSONS = 200; GAMES = 300; FIRST_GAMES = 3000;          // steps with all cards; FIRST_GAMES for the pair that invents the signs
  RATE = 0.003; CURIOSITY = 0.3;                 // Adam; the bonus for signs that are not fixed yet (entropy)
  LEARNERS = 10;                                 // new ones, who try every language
  TESTED: array[0..4] of integer = (0, 1, 3, 10, 20);      // generations

type
  TSign = array[0..ARMS - 1] of integer;
  TLanguage = array[0..CARDS - 1] of TSign;
  TDeck = array[0..CARDS - 1] of integer;
  TChances = array[0..CARDS - 1] of double;
  TMeanings = array[0..PLACES - 1, 0..PLACES - 1] of integer;
  TCondition = (coGaps, coAll, coPair);
  TChainRecord = record                          // one chain for the page
    Signs: array[0..GENERATIONS] of TLanguage;
    Learned: array[1..GENERATIONS] of TLanguage; // the signs of a child after its lessons, before it plays
    Decks: array[1..GENERATIONS] of TDeck;       // the child has seen the first cards of its deck
    Meanings: array[0..GENERATIONS] of TMeanings;
  end;

const
  CONDITIONS: array[TCondition] of string = ('children see 10 of 16', 'children see all 16', 'no children, one pair');

// ---- the networks -------------------------------------------------------------------------------------------------

// The sixteen cards are a row of sixteen points, and the layers are 1x1 convolutions: one Compute() answers for all cards.
function NewNet(Inputs, Outputs: integer): TNNet;
var k: integer;
begin
  Result := TNNet.Create();
  Result.AddLayer([TNNetInput.Create(CARDS, 1, Inputs), TNNetPointwiseConvReLU.Create(HIDDEN), TNNetPointwiseConvLinear.Create(Outputs)]);
  Result.SetL2Decay(0); Result.SetBatchUpdate(true); Result.SetLearningRate(RATE, 0);
  for k := 1 to 2 do Result.Layers[k].InitAdam(0.9, 0.999, 1e-8);
end;

function NewSpeaker(): TNNet;                    // in: who and what, one of four each; out: five numbers for each arm
begin
  Result := NewNet(8, ARMS * PLACES);
end;

function NewListener(): TNNet;                   // in: the places of the two arms; out: a number for each card
begin
  Result := NewNet(ARMS * PLACES, CARDS);
end;

procedure SeeCards(Speaker: TNNet);
var c: integer; Seen: TNNetVolume;
begin
  Seen := TNNetVolume.Create(CARDS, 1, 8); Seen.Fill(0);
  for c := 0 to CARDS - 1 do begin Seen[c, 0, c div 4] := 1; Seen[c, 0, 4 + c mod 4] := 1; end;
  Speaker.Compute(Seen); Seen.Free;
end;

procedure SeeSigns(Listener: TNNet; const Signs: TLanguage);
var c, a: integer; Seen: TNNetVolume;
begin
  Seen := TNNetVolume.Create(CARDS, 1, ARMS * PLACES); Seen.Fill(0);
  for c := 0 to CARDS - 1 do for a := 0 to ARMS - 1 do Seen[c, 0, a * PLACES + Signs[c][a]] := 1;
  Listener.Compute(Seen); Seen.Free;
end;

// Softmax for one card, over Count outputs from First on
procedure Chances(Net: TNNet; Card, First, Count: integer; out P: array of double);
var i: integer; Top, Sum: double; O: TNeuralFloatArrPtr;
begin
  O := Net.GetLastLayer().Output.GetRawPtr(Card, 0, First); Top := O^[0]; Sum := 0;
  for i := 1 to Count - 1 do Top := Max(Top, O^[i]);
  for i := 0 to Count - 1 do Sum := Sum + Exp(O^[i] - Top);
  for i := 0 to Count - 1 do P[i] := Exp(O^[i] - Top) / Sum;
end;

procedure Improve(Net: TNNet; Wrong: TNNetVolume);
begin
  Net.ClearDeltas(); Net.BackpropagateFromOutputError(Wrong); Net.CalcAdamDelta(); Net.UpdateWeightsAdam();
end;

// ---- signs --------------------------------------------------------------------------------------------------------

function Speak(Speaker: TNNet): TLanguage;       // its favourite sign for every card
var c, a, i: integer;
begin
  SeeCards(Speaker);
  for c := 0 to CARDS - 1 do for a := 0 to ARMS - 1 do
  begin
    Result[c][a] := 0;
    for i := 1 to PLACES - 1 do with Speaker.GetLastLayer() do if Output[c, 0, a * PLACES + i] > Output[c, 0, a * PLACES + Result[c][a]] then Result[c][a] := i;
  end;
end;

function Shuffled(): TDeck;
var i, j, Card: integer;
begin
  for i := 0 to CARDS - 1 do Result[i] := i;
  for i := CARDS - 1 downto 1 do begin j := Random(i + 1); Card := Result[i]; Result[i] := Result[j]; Result[j] := Card; end;
end;

// A new speaker learns the signs of the first Count cards of the deck. The other cards give no error.
function Child(const Parent: TLanguage; const Deck: TDeck; Count: integer): TNNet;
var Lesson, k, a, i: integer; P: array[0..PLACES - 1] of double; Wrong: TNNetVolume;
begin
  Result := NewSpeaker(); Wrong := TNNetVolume.Create(CARDS, 1, ARMS * PLACES); Wrong.Fill(0);
  for Lesson := 1 to LESSONS do
  begin
    SeeCards(Result);
    for k := 0 to Count - 1 do for a := 0 to ARMS - 1 do
    begin
      Chances(Result, Deck[k], a * PLACES, PLACES, P);
      for i := 0 to PLACES - 1 do Wrong[Deck[k], 0, a * PLACES + i] := (P[i] - Ord(i = Parent[Deck[k]][a])) / Count;
    end;
    Improve(Result, Wrong);
  end;
  Wrong.Free;
end;

// The game, with all cards at every step. The listener is told the card afterwards. The speaker only learns how sure the listener was of
// the right card (REINFORCE).
procedure Play(Speaker, Listener: TNNet; Steps: integer);
var
  Step, c, a, i: integer; P: array[0..CARDS - 1, 0..ARMS - 1, 0..PLACES - 1] of double; Signs: TLanguage; Q: TChances; Reward: array[0..CARDS - 1] of double;
  Luck, Usual, Entropy: double; WrongSign, WrongCard: TNNetVolume;
begin
  WrongSign := TNNetVolume.Create(CARDS, 1, ARMS * PLACES); WrongCard := TNNetVolume.Create(CARDS, 1, CARDS); Usual := 0;
  for Step := 1 to Steps do
  begin
    SeeCards(Speaker);
    for c := 0 to CARDS - 1 do for a := 0 to ARMS - 1 do
    begin
      Chances(Speaker, c, a * PLACES, PLACES, P[c, a]);
      Luck := Random; i := 0; while (i < PLACES - 1) and (Luck >= P[c, a, i]) do begin Luck := Luck - P[c, a, i]; Inc(i); end;
      Signs[c][a] := i;
    end;
    SeeSigns(Listener, Signs);
    for c := 0 to CARDS - 1 do
    begin
      Chances(Listener, c, 0, CARDS, Q); Reward[c] := Ln(Q[c] + 1e-3);
      for i := 0 to CARDS - 1 do WrongCard[c, 0, i] := (Q[i] - Ord(i = c)) / CARDS;
    end;
    Improve(Listener, WrongCard);
    if Step = 1 then Usual := Mean(Reward);
    for c := 0 to CARDS - 1 do for a := 0 to ARMS - 1 do
    begin
      Entropy := 0; for i := 0 to PLACES - 1 do Entropy := Entropy - P[c, a, i] * Ln(P[c, a, i] + 1e-9);
      for i := 0 to PLACES - 1 do WrongSign[c, 0, a * PLACES + i] :=
        ((Reward[c] - Usual) * (P[c, a, i] - Ord(i = Signs[c][a])) + CURIOSITY * P[c, a, i] * (Ln(P[c, a, i] + 1e-9) + Entropy)) / CARDS;
    end;
    Improve(Speaker, WrongSign);
    Usual := 0.9 * Usual + 0.1 * Mean(Reward);
  end;
  WrongSign.Free; WrongCard.Free;
end;

// ---- the test -----------------------------------------------------------------------------------------------------

// New learners see ten signs of a language. How many of the other six do they make right, both arms, in %?
function Guessed(const T: TLanguage): double;
var k, i: integer; Learner: TNNet; Deck: TDeck; Own: TLanguage;
begin
  Result := 0;
  for k := 1 to LEARNERS do
  begin
    Deck := Shuffled(); Learner := Child(T, Deck, SHOWN); Own := Speak(Learner); Learner.Free;
    for i := SHOWN to CARDS - 1 do if (Own[Deck[i]][0] = T[Deck[i]][0]) and (Own[Deck[i]][1] = T[Deck[i]][1]) then Result := Result + 100 / (LEARNERS * (CARDS - SHOWN));
  end;
end;

function Understood(Listener: TNNet; const T: TLanguage): integer;             // cards that the listener picks right
var c: integer; P: TChances;
begin
  Result := 0; SeeSigns(Listener, T);
  for c := 0 to CARDS - 1 do begin Chances(Listener, c, 0, CARDS, P); Inc(Result, Ord(P[c] = MaxValue(P))); end;
end;

// One arm says who, the other one says what: signs agree in one arm exactly when the animal is the same, in the other when the action is
function HasRule(const T: TLanguage): boolean;
var Arm, c, d: integer; Follows: boolean;
begin
  Result := false;
  for Arm := 0 to 1 do
  begin
    Follows := true;
    for c := 0 to CARDS - 1 do for d := 0 to CARDS - 1 do
      Follows := Follows and ((T[c][Arm] = T[d][Arm]) = (c div 4 = d div 4)) and ((T[c][1 - Arm] = T[d][1 - Arm]) = (c mod 4 = d mod 4));
    Result := Result or Follows;
  end;
end;

// The card that the listener picks for each of the 25 signs that two arms can make
function Meanings(Listener: TNNet): TMeanings;
var i, c, Sign, Card, Best: integer; Signs: TLanguage; P: TChances;
begin
  for i := 0 to (Sqr(PLACES) - 1) div CARDS do
  begin
    for c := 0 to CARDS - 1 do begin Sign := Min(i * CARDS + c, Sqr(PLACES) - 1); Signs[c][0] := Sign div PLACES; Signs[c][1] := Sign mod PLACES; end;
    SeeSigns(Listener, Signs);
    for c := 0 to CARDS - 1 do
    begin
      Chances(Listener, c, 0, CARDS, P); Best := 0; for Card := 1 to CARDS - 1 do if P[Card] > P[Best] then Best := Card;
      Result[Signs[c][0], Signs[c][1]] := Best;
    end;
  end;
end;

function Dealt(const T: TLanguage): TLanguage;   // the same signs, dealt to the cards anew
var c: integer; Deck: TDeck;
begin
  Deck := Shuffled(); for c := 0 to CARDS - 1 do Result[c] := T[Deck[c]];
end;

procedure Show(const First, Last: TLanguage);
var c: integer;
  function Name(const S: TSign): string; begin Result := Chr(Ord('A') + S[0]) + Chr(Ord('1') + S[1]); end;
begin
  Write('':8); for c := 0 to 7 do begin if c = 4 then Write('':4); Write(WHAT[c mod 4]:8); end; WriteLn;
  for c := 0 to 3 do WriteLn(WHO[c]:8, Name(First[4 * c]):8, Name(First[4 * c + 1]):8, Name(First[4 * c + 2]):8, Name(First[4 * c + 3]):8,
    Name(Last[4 * c]):12, Name(Last[4 * c + 1]):8, Name(Last[4 * c + 2]):8, Name(Last[4 * c + 3]):8);
end;

// ---- the page -----------------------------------------------------------------------------------------------------

// Signs are written as two digits for each card, and what a child has seen as 1 or 0 for each card.
function JsonChain(const Chain: TChainRecord; Count: integer): string;
var g, k, i: integer; Signs, Learned, Seen, Picked, List, Flags: string;
  function Digits(const T: TLanguage): string;
  var S: TSign;
  begin Result := ''; for S in T do Result := Result + IntToStr(S[0]) + IntToStr(S[1]); end;
begin
  Signs := ''; Learned := ''; Seen := ''; Picked := '';
  for g := 0 to GENERATIONS do
  begin
    AddItem(Signs, JsonText(Digits(Chain.Signs[g]))); List := '';
    for k := 0 to PLACES - 1 do for i := 0 to PLACES - 1 do AddItem(List, IntToStr(Chain.Meanings[g][k, i]));
    AddItem(Picked, '[' + List + ']');
    if g = 0 then continue;
    Flags := StringOfChar('0', CARDS); for k := 0 to Count - 1 do Flags[1 + Chain.Decks[g][k]] := '1';
    AddItem(Learned, JsonText(Digits(Chain.Learned[g]))); AddItem(Seen, JsonText(Flags));
  end;
  Result := Format('"signs":[%s],"learned":[%s],"seen":[%s],"meanings":[%s]', [Signs, Learned, Seen, Picked]);
end;

procedure Run(Seed, Chains: integer);
var
  Condition: TCondition; Chain, g, k, Rules: integer; Speaker, Listener: TNNet; T, Parent, First, ShowFirst, ShowLast: TLanguage;
  Right: array[0..High(TESTED)] of double; Clear, Mixed: double; Found: boolean;
  Deck: TDeck; Count, OnPage: integer; Watched, PageChain: TChainRecord; Rows: string;
begin
  Rows := ''; OnPage := 1; Watched := Default(TChainRecord); PageChain := Watched;
  Found := false; First := Default(TLanguage); ShowFirst := First; ShowLast := First; T := First;
  WriteLn('Signs that new learners make right without having seen them, in %');
  Write('after generation', '':12); for g in TESTED do Write(g:7); WriteLn('   understood   chains with a rule');
  for Condition := Low(TCondition) to High(TCondition) do
  begin
    Count := IfThen(Condition = coGaps, SHOWN, CARDS);
    FillChar(Right, SizeOf(Right), 0); Rules := 0; Clear := 0; Mixed := 0;
    for Chain := 1 to Chains do
    begin
      RandSeed := 1000 * Seed + Chain; Speaker := NewSpeaker(); Listener := NewListener();      // the same first pair for every condition
      for g := 0 to GENERATIONS do
      begin
        if (g > 0) and (Condition <> coPair) then
        begin
          Parent := T; Speaker.Free; Listener.Free;
          Deck := Shuffled(); Speaker := Child(Parent, Deck, Count); Listener := NewListener();
          Watched.Decks[g] := Deck; Watched.Learned[g] := Speak(Speaker);
        end;
        Play(Speaker, Listener, IfThen(g = 0, FIRST_GAMES, GAMES)); T := Speak(Speaker); if g = 0 then First := T;
        Watched.Signs[g] := T; Watched.Meanings[g] := Meanings(Listener);
        for k := 0 to High(TESTED) do if TESTED[k] = g then Right[k] := Right[k] + Guessed(T) / Chains;
      end;
      Clear := Clear + Understood(Listener, T) / Chains; Inc(Rules, Ord(HasRule(T)));
      if (Condition = coGaps) and HasRule(T) and not Found then OnPage := Chain;
      if Chain = OnPage then PageChain := Watched;
      if Condition = coGaps then
      begin
        Mixed := Mixed + Guessed(Dealt(T)) / Chains;
        if HasRule(T) and not Found then begin Found := true; ShowFirst := First; ShowLast := T; end;
      end;
      Speaker.Free; Listener.Free;
    end;
    Write(CONDITIONS[Condition]:28); for k := 0 to High(TESTED) do Write(Right[k]:7:1); WriteLn(Clear:9:1, ' of 16', Rules:9, ' of ', Chains);
    if Condition = coGaps then WriteLn('the last signs, dealt anew':28, Mixed:35:1);
    Flush(Output);
    if Condition <> coPair then AddItem(Rows, Format('{"seenByChild":%d,"rules":%d,"right":%s,"understood":%s,%s}',
      [Count, Rules, JsonNumber(Right[High(TESTED)], 1), JsonNumber(Clear, 1), JsonChain(PageChain, Count)]));
  end;
  if Found then
  begin
    WriteLn(#10'The first chain that ends with a rule. A sign is a place for each arm, A to E and 1 to 5:'#10#10, '':14, 'the first pair', '':22, 'after ', GENERATIONS, ' children');
    Show(ShowFirst, ShowLast);
  end;
  if Chains > 0 then
    SavePage('IteratedLearning.html', PageText('Signs from child to child', 'signsView', Format('{"chains":%d,"places":%d,"conditions":[%s]}', [Chains, PLACES, Rows])));
end;

begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Run(StrToIntDef(ParamStr(1), 1), StrToIntDef(ParamStr(2), 16));
  Write('Press ENTER to quit'); ReadLn;
end.
