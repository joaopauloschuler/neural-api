program IteratedLearning;
(*
How can a child know a sign that nobody showed it? It has seen the signs for "pig sleeps", "bear sleeps" and "pig flies", and now it must
sign "bear flies". If the signs follow a rule, it can work the sign out. If not, it can only guess, and the next child may learn the wrong guess.

There are sixteen signs, for four animals that do four things; a sign is a height for each of two gloves. Two players make up the first signs
in a game: the speaker sees a card and makes a sign, the listener sees the sign and picks a card. Then come twenty children, one after the
other. Each learns ten signs of the child before it by heart, has to guess the other six, plays the game with a new listener, and shows its
signs to the next child. Every player and every child is a new neural network. For comparison: children who see all sixteen signs, and no
children at all. At the end the program writes IteratedLearning.html, a page where the visitor is the child.

Usage: IteratedLearning [SEED [CHAINS]]      (1 and 16); a chain is the first players and the children after them

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R signsview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, StrUtils, Math, neuralnetwork, neuralvolume, examplepage;

const
  WHO: array[0..3] of string = ('pig', 'bear', 'fish', 'snail');
  WHAT: array[0..3] of string = ('sleeps', 'dances', 'flies', 'cycles');
  CARDS = 16;                                    // card = 4 * who + what
  ARMS = 2; PLACES = 5; HIDDEN = 64;
  SHOWN = 10;                                    // so many of the sixteen signs a child gets to see
  GENERATIONS = 20;                              // children, one after the other; generation 0 is the first two players
  LESSONS = 200; GAMES = 300; FIRST_GAMES = 3000;          // steps with all cards; FIRST_GAMES for the pair that invents the signs
  RATE = 0.003; CURIOSITY = 0.3;                 // Adam; the bonus for signs that are not fixed yet (entropy)
  LEARNERS = 10;                                 // new ones, who try every language
  TESTED: array[0..4] of integer = (0, 1, 3, 10, 20);      // after so many children

  TITLE = 'How can a child know a sign that nobody showed it?';
  PROBLEM = 'A child has seen the signs for "pig sleeps", "bear sleeps" and "pig flies". Now it must sign "bear flies", which nobody showed it. ' +
    'If the signs follow a rule, it can work the sign out. If not, it can only guess, and the next child may learn the wrong guess.';
  EXAMPLE = 6;                                   // the card "bear flies"

type
  // The height of the left and of the right glove, from 0 (down) to 4 (up)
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
  TOutcome = record                              // of all chains of one condition
    Right: array[0..High(TESTED)] of double;     // what new learners guess right, in %
    Understood: double; Rules: integer;          // after the last child: cards that the listener picks right; chains with a rule for all signs
    Shown: TChainRecord;                         // the first chain with a rule under coGaps, or else the first chain
  end;

const
  CONDITIONS: array[TCondition] of string = ('Children see 10 signs', 'Children see all 16', 'No children');
  SEEN: array[TCondition] of integer = (SHOWN, CARDS, CARDS);              // signs that a child sees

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

function NewSpeaker(): TNNet;                    // in: who and what, one of four each; out: five numbers for each glove
begin
  Result := NewNet(8, ARMS * PLACES);
end;

function NewListener(): TNNet;                   // in: the heights of the two gloves; out: a number for each card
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

// New learners see ten signs of a language. How many of the other six do they make right, both gloves, in %?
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

function CardsUnderstood(Listener: TNNet; const T: TLanguage): integer;             // cards that the listener picks right
var c: integer; P: TChances;
begin
  Result := 0; SeeSigns(Listener, T);
  for c := 0 to CARDS - 1 do begin Chances(Listener, c, 0, CARDS, P); Inc(Result, Ord(P[c] = MaxValue(P))); end;
end;

// The glove that tells the animal while the other one tells what it does, or -1 if the signs do not all follow such a rule: signs agree in
// one glove exactly when the animal is the same, in the other when it does the same.
function WhoGlove(const T: TLanguage): integer;
var Arm, c, d: integer; Follows: boolean;
begin
  Result := -1;
  for Arm := 0 to 1 do
  begin
    Follows := true;
    for c := 0 to CARDS - 1 do for d := 0 to CARDS - 1 do
      Follows := Follows and ((T[c][Arm] = T[d][Arm]) = (c div 4 = d div 4)) and ((T[c][1 - Arm] = T[d][1 - Arm]) = (c mod 4 = d mod 4));
    if Follows then Result := Arm;
  end;
end;

// The card that the listener picks for each of the 25 signs that two gloves can make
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

// ---- the output ---------------------------------------------------------------------------------------------------

type TOutcomes = array[TCondition] of TOutcome;

function Easier(const Outcomes: TOutcomes): boolean;
begin
  Result := Outcomes[coGaps].Right[High(TESTED)] - Outcomes[coAll].Right[High(TESTED)] >= 10;
end;

function Conclusion(const Outcomes: TOutcomes): string;
begin
  if not Easier(Outcomes) then
    Result := Format('In this run it made no clear difference whether the children saw %d signs or all %d. Another run can end differently.', [SHOWN, CARDS])
  else if Outcomes[coGaps].Rules - Outcomes[coAll].Rules >= 3 then
    Result := 'A sign that follows a rule can be guessed right, so it can stay. A sign that follows no rule is often guessed wrong, and then it may be lost. ' +
      'So the signs got a rule because the children did not see them all. Nobody taught them one.'
  else
    Result := Format('In this run the signs became easier to guess where the children saw only %d of them, but a rule for all %d signs did not clearly appear more often.', [SHOWN, CARDS]);
end;

function Times(Count: integer): string;
begin
  if Count = 1 then Result := 'once' else Result := IntToStr(Count) + ' times';
end;

procedure PrintProblem(Chains: integer);
begin
  WriteLn(TITLE); WriteLn;
  WriteLn('The problem'); Say('  ', PROBLEM); WriteLn;
  WriteLn('The practice: ', GENERATIONS, ' children, one after the other', IfThen(Chains >= 8, ' (one to two minutes)', ''));
  Say('  ', Format('There are %d signs, for 4 animals that do 4 things. A sign is a height for each of two gloves. Two players make up the first signs in a game: ' +
    'one makes a sign, the other picks the card. Then the children come. Each is shown %d signs of the child before it and has to guess the other %d. It plays the game with a new partner, and then ' +
    'it shows its signs to the next child. Every player and every child is a new neural network.', [CARDS, SHOWN, CARDS - SHOWN]));
  Say('  ', Format('We do all this %s%s. Then we do it again with children who see all %d signs, and without children.', [Times(Chains), IfThen(Chains > 1, ', each time with new first players', ''), CARDS]));
  Write('  Done:'); Flush(Output);
end;

procedure PrintTest(const Outcomes: TOutcomes; Chains: integer; Mixed: double);
var Condition: TCondition; k: integer;
begin
  WriteLn('The test: can somebody new guess the signs?');
  Say('  ', Format('New learners see %d of the signs and guess the other %d. The table shows how many they guess right, in %%. More is better; blind luck gives %d %%.',
    [SHOWN, CARDS - SHOWN, 100 div Sqr(PLACES)])); WriteLn;
  WriteLn('':28, 'first', 'after child':17); Write('':26, 'players'); for k := 1 to High(TESTED) do Write(TESTED[k]:7); WriteLn;
  for Condition := coGaps to coAll do
  begin
    Write('  ', CONDITIONS[Condition], '':24 - Length(CONDITIONS[Condition])); for k := 0 to High(TESTED) do Write(Outcomes[Condition].Right[k]:7:1); WriteLn;
  end;
  WriteLn;
  WriteLn('  After child ', GENERATIONS, ':', '':10, 'a partner picks', 'all signs':21); WriteLn('':26, 'the right card for', 'follow one rule':21);
  for Condition := coGaps to coAll do with Outcomes[Condition] do
    WriteLn('  ', CONDITIONS[Condition], '':24 - Length(CONDITIONS[Condition]), Understood:5:1, ' of ', CARDS, ' signs', Rules:9, ' of ', Chains, ' times');
  WriteLn;
  Say('  ', Format('Two checks. New learners guess %.1f %% right if the first players just play on, without children, and %.1f %% if the last signs of the first line are shuffled among the cards.',
    [Outcomes[coPair].Right[High(TESTED)], Mixed])); WriteLn;
end;

function SignName(const Sign: TSign): string;
begin
  Result := Format('%d-%d', [Sign[0] + 1, Sign[1] + 1]);
end;

procedure PrintSigns(const Chain: TChainRecord; Rules, Chains: integer);
const EDGES: array[boolean] of string = ('begins', 'ends');
var c, k, Teller: integer; Name: string; First, Last: TLanguage;
begin
  First := Chain.Signs[0]; Last := Chain.Signs[GENERATIONS]; Teller := WhoGlove(Last); Name := WHO[EXAMPLE div 4] + ' ' + WHAT[EXAMPLE mod 4];
  WriteLn('Before and after the ', GENERATIONS, ' children');
  Say('  ', IfThen(Chains > 1, Format('This is the first of the %d times%s. ', [Chains, IfThen(Rules > 0, ' that ended with one rule for all signs', '')]), '') +
    Format('A sign is two numbers: the height of the left glove, then of the right glove, from 1 (down) to %d (up).', [PLACES])); WriteLn;
  WriteLn('':10, 'of the first players', '':14, 'of child ', GENERATIONS);
  Write('':7); for c := 0 to 7 do begin if c = 4 then Write('':2); Write(WHAT[c mod 4]:8); end; WriteLn;
  for c := 0 to 3 do
  begin
    Write('  ', WHO[c], '':5 - Length(WHO[c])); for k := 0 to 3 do Write(SignName(First[4 * c + k]):8); Write('':2); for k := 0 to 3 do Write(SignName(Last[4 * c + k]):8); WriteLn;
  end;
  WriteLn;
  if Teller < 0 then Say('  ', Format('No rule fits all %d signs of child %d.', [CARDS, GENERATIONS]))
  else Say('  ', Format('For child %d, one glove tells the animal and the other one tells what it does. "%s" was %s and is now %s: every sign for the %s %s with %d, and every sign for "%s" %s with %d.',
    [GENERATIONS, Name, SignName(First[EXAMPLE]), SignName(Last[EXAMPLE]), WHO[EXAMPLE div 4], EDGES[Teller = 1], Last[EXAMPLE][Teller] + 1, WHAT[EXAMPLE mod 4], EDGES[Teller = 0], Last[EXAMPLE][1 - Teller] + 1]));
  WriteLn;
end;

procedure SaveSignsPage(const Outcomes: TOutcomes; Chains: integer);
var Condition: TCondition; Rows: string;
begin
  Rows := '';
  for Condition := coGaps to coAll do with Outcomes[Condition] do
  begin
    AddItem(Rows, Format('{"seenByChild":%d,"rules":%d,"right":%s,"understood":%s,%s}', [SEEN[Condition], Rules, JsonNumber(Right[High(TESTED)], 1), JsonNumber(Understood, 1), JsonChain(Shown, SEEN[Condition])]));
  end;
  SavePage('IteratedLearning.html', PageText(TITLE, 'signsView', Format('{"title":%s,"problem":%s,"conclusion":%s,"example":%d,"chains":%d,"places":%d,"conditions":[%s]}',
    [JsonText(TITLE), JsonText(PROBLEM), JsonText(Conclusion(Outcomes)), EXAMPLE, Chains, PLACES, Rows])));
end;

// ---- the practice and the test ------------------------------------------------------------------------------------

procedure Run(Seed, Chains: integer);
var
  Condition: TCondition; Chain, g, k, Done: integer; Speaker, Listener: TNNet; T, Parent: TLanguage; Mixed: double; HasRule: boolean;
  Deck: TDeck; Watched: TChainRecord; Outcomes: TOutcomes; OnPage: integer;
begin
  OnPage := 1; Watched := Default(TChainRecord); Outcomes := Default(TOutcomes); T := Default(TLanguage); Mixed := 0; Done := 0;
  PrintProblem(Chains);
  for Condition := Low(TCondition) to High(TCondition) do with Outcomes[Condition] do
  begin
    for Chain := 1 to Chains do
    begin
      RandSeed := 1000 * Seed + Chain; Speaker := NewSpeaker(); Listener := NewListener();      // the same first players for every condition
      for g := 0 to GENERATIONS do
      begin
        if (g > 0) and (Condition <> coPair) then
        begin
          Parent := T; Speaker.Free; Listener.Free;
          Deck := Shuffled(); Speaker := Child(Parent, Deck, SEEN[Condition]); Listener := NewListener();
          Watched.Decks[g] := Deck; Watched.Learned[g] := Speak(Speaker);
        end;
        Play(Speaker, Listener, IfThen(g = 0, FIRST_GAMES, GAMES)); T := Speak(Speaker);
        Watched.Signs[g] := T; Watched.Meanings[g] := Meanings(Listener);
        for k := 0 to High(TESTED) do if TESTED[k] = g then Right[k] := Right[k] + Guessed(T) / Chains;
      end;
      Understood := Understood + CardsUnderstood(Listener, T) / Chains; HasRule := WhoGlove(T) >= 0;
      if (Condition = coGaps) and HasRule and (Rules = 0) then OnPage := Chain;
      if HasRule then Inc(Rules);
      if Chain = OnPage then Shown := Watched;
      if Condition = coGaps then Mixed := Mixed + Guessed(Dealt(T)) / Chains;
      Speaker.Free; Listener.Free;
      Inc(Done); k := 10 * Done div (3 * Chains); if k > 10 * (Done - 1) div (3 * Chains) then Write(' ', 10 * k, ' %'); Flush(Output);
    end;
  end;
  WriteLn; WriteLn;
  PrintTest(Outcomes, Chains, Mixed);
  PrintSigns(Outcomes[coGaps].Shown, Outcomes[coGaps].Rules, Chains);
  WriteLn('What follows'); Say('  ', Conclusion(Outcomes)); WriteLn;
  WriteLn('Be the child yourself, and guess a sign.');
  SaveSignsPage(Outcomes, Chains);
end;

begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Run(StrToIntDef(ParamStr(1), 1), Max(1, StrToIntDef(ParamStr(2), 16)));
  Write('Press ENTER to quit'); ReadLn;
end.
