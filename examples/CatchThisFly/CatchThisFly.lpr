program CatchThisFly;
(*
You see a fly land on a cherry, but your hand needs time: the glass dome is down 0.25 to 0.5 seconds after the landing, and the fly is gone. The fly has a
problem, too. It wants the sugar on the cherry: if it stays too long, it is caught; if it leaves at once, it gets none.

The fly is a small neural network that knows only how long it has been sitting or flying. In practice it gets a reward for sugar and a fine for being caught, and it
finds out how long it can stay: 0.23 seconds. Against slower hands it learns to stay longer, against quicker ones shorter.

The waiting hand taps when it sees the fly, and is too late. The early hand is a neural network of its own, just as slow. It practises with taps at random moments
and learns from what its eyes show how likely a tap is to catch the fly. Then it taps before it sees the landing.

It writes the page CatchThisFly.html, where the visitor plays against the trained flies. flyview.js and flyview.css draw it. After a change to one of them, run
this and build again with lazbuild -B or fpc -B:  fpcres -of res -o flyview.res flyview.rc

  CatchThisFly [seed]                            two minutes on one core

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R flyview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  FPS = 30;                                      // steps in a second
  REACT_0 = 0.20; REACT_1 = 0.30;                // seconds from seeing to tapping (people)
  PHONE_0 = 0.05; PHONE_1 = 0.20;                // seconds from the tap until something happens (phones)
  TEST_GAMES = 40;                               // of one minute each
  DOWN = 15; HELD = 30; AWAY = 3;                // steps: the dome stays down; a caught fly is held; the shortest flight
  BUMP = 0.1;                                    // landing on a closed dome hurts a little
  GAME = 20 * FPS; WARM = 3 * FPS; TRY_ = 6 * FPS;
  SEES = 5; UNITS = 12;
  // Texts for the page and for the terminal
  TITLE = 'Can you catch this fly?';
  PROBLEM = 'You see the fly land, but your hand needs time, and the fly is gone. The fly has a problem, too: it wants the sugar on the cherry. ' +
    'If it stays too long, it is caught. If it leaves at once, it gets no sugar.';
  ROW = '    %-15s  %-18s  %-8s  %s';               // a line of the table of the flies
  SOLVER = 'The fly is a small neural network. In practice against slow hands it gets a reward for sugar and a fine for being caught.';

type
  TView = array[0..SEES - 1] of single;
  TMoment = record View: TView; Did, Last: boolean; Odds, Pay, Praise, Hope: single; end;          // what it saw, what it did, what came of it

  { A small network that says yes or no at every step }
  TMind = class
    Net, HopeNet: TNNet; Diary: array of TMoment; Count: integer; Learns: boolean; Enough: double;
    constructor Create();
    destructor Destroy(); override;
    function Odds(const V: TView): double;                         // the logarithm of the odds for yes
    procedure Note(const V: TView; Yes: boolean; L: double);
    procedure Paid(Pay: double; Last: boolean);
    procedure Learn(Pace, Free_: double);                          // policy gradient (PPO)
    procedure LearnChances(Pace: double);                          // how likely was it that this tap hits?
  end;

  THand = (hWaits, hRandom, hTries, hEarly);                       // waits until it sees the fly; taps at a random moment; the same, for the practice of the early hand; the early hand
  TGame = record Landings, Caught, Taps, Hits, Sat, Steps: integer; Sit, Every: integer; Shift: double; Practised: integer; end;
  // Sit, Every: the last sitting, and the time between the last two landings, in steps. Shift, Practised: of the test of a fly, how much slower than ours the hands are, and the landings in practice

var
  Flies: string;                                 // the trained flies for the page, as a JSON list
  Fine: double = 5;                              // being caught costs as much as five seconds of sugar bring

constructor TMind.Create();
var i: integer;
begin
  Net := TNNet.Create(); Net.AddLayer([TNNetInput.Create(1, 1, SEES), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(1)]);              // TNNetFullConnect: tanh
  HopeNet := TNNet.Create(); HopeNet.AddLayer([TNNetInput.Create(1, 1, SEES), TNNetFullConnect.Create(24), TNNetFullConnectLinear.Create(1)]);
  Net.Layers[2].MulWeights(0.1); Net.Layers[2].Neurons[0].BiasWeight := -3; Net.Layers[2].FlushWeightCache();                                       // a newborn changes its mind once in twenty steps
  Net.SetBatchUpdate(true); HopeNet.SetBatchUpdate(true); Enough := 99;
  for i := 1 to 2 do begin Net.Layers[i].InitAdam(0.9, 0.999, 1e-6); HopeNet.Layers[i].InitAdam(0.9, 0.999, 1e-6); end;
end;

destructor TMind.Destroy(); begin Net.Free; HopeNet.Free; inherited Destroy(); end;

function Run(Net: TNNet; const V: TView): double;
begin
  Move(V[0], Net.Layers[0].Output.FData[0], SEES * 4); Net.Layers[1].Compute(); Net.Layers[2].Compute(); Result := Net.Layers[2].Output.FData[0];
end;

function TMind.Odds(const V: TView): double; begin Result := EnsureRange(Run(Net, V), -12, 12); end;

procedure TMind.Note(const V: TView; Yes: boolean; L: double);
begin
  if Count > High(Diary) then SetLength(Diary, Max(4096, 2 * Count));
  with Diary[Count] do begin View := V; Did := Yes; Odds := L; Pay := 0; Last := false; end; Inc(Count);
end;

procedure TMind.Paid(Pay: double; Last: boolean);
begin
  if Learns and (Count > 0) then begin Diary[Count - 1].Pay := Diary[Count - 1].Pay + Pay; if Last then Diary[Count - 1].Last := true; end;
end;

function LogOf(L: double; Yes: boolean): double; begin if Yes then L := -L; Result := -Ln(1 + Exp(L)); end;

procedure Step(Net: TNNet); begin Net.CalcAdamDelta(); Net.UpdateWeightsAdam(); Net.ClearDeltas(); end;

// What brought more than hoped is done more often from now on, but not more than 20 % more in one lesson. HopeNet, a helper network used only in training, learns how much pay is still to come
procedure TMind.Learn(Pace, Free_: double);
const FAR_ = 0.99; BACK = 0.95; PIECE = 1024;
var i, j, k, r, n: integer; Sum, Next, Middle, Wide, L, P, Ratio, A: double; Order: array of integer; E: TNNetVolume;
begin
  E := TNNetVolume.Create(1, 1, 1); Sum := 0; Next := 0; Middle := 0; Wide := 0; SetLength(Order, Count);
  for i := Count - 1 downto 0 do with Diary[i] do
  begin
    if Last then begin Sum := 0; Next := 0; end;
    P := Run(HopeNet, View); Sum := Pay + FAR_ * Next - P + FAR_ * BACK * Sum; Next := P; Praise := Sum; Hope := Sum + P; Middle := Middle + Sum / Count; Wide := Wide + Sqr(Sum) / Count; Order[i] := i;
  end;
  Wide := Sqrt(Max(1e-9, Wide - Sqr(Middle))); Net.SetLearningRate(Pace, 0); HopeNet.SetLearningRate(3 * Pace, 0); Net.ClearDeltas(); HopeNet.ClearDeltas();
  for r := 1 to 4 do
  begin
    for i := Count - 1 downto 1 do begin j := Random(i + 1); k := Order[i]; Order[i] := Order[j]; Order[j] := k; end;
    n := 0;
    for i := 0 to Count - 1 do with Diary[Order[i]] do
    begin
      L := Self.Odds(View); P := 1 / (1 + Exp(-L)); A := (Praise - Middle) / Wide; Ratio := Exp(EnsureRange(LogOf(L, Did) - LogOf(Odds, Did), -5, 5));
      if ((A > 0) and (Ratio > 1.2)) or ((A < 0) and (Ratio < 0.8)) then E.FData[0] := 0 else E.FData[0] := -A * Ratio * (Ord(Did) - P);
      E.FData[0] := (E.FData[0] + Free_ * L * P * (1 - P)) / PIECE; Net.BackpropagateFromOutputError(E);                                  // Free_: how much it is paid for staying undecided
      E.FData[0] := (Run(HopeNet, View) - Hope) / PIECE; HopeNet.BackpropagateFromOutputError(E); Inc(n);
      if (n = PIECE) or (i = Count - 1) then begin Step(Net); Step(HopeNet); n := 0; end;
    end;
  end;
  E.Free; Count := 0;
end;

procedure TMind.LearnChances(Pace: double);
const PIECE = 512;
var i: integer; E: TNNetVolume;
begin
  E := TNNetVolume.Create(1, 1, 1); Net.SetLearningRate(Pace, 0); Net.ClearDeltas();
  for i := 0 to Count - 1 do
  begin
    E.FData[0] := (1 / (1 + Exp(-Odds(Diary[i].View))) - Diary[i].Pay) / PIECE; Net.BackpropagateFromOutputError(E); if (i mod PIECE = PIECE - 1) or (i = Count - 1) then Step(Net);
  end;
  E.Free; Count := 0;
end;

{ One game. Sure: the fly does what is likelier; else it tries things out. People tap at every landing; the random hand and the early hand have one tap in a game.
  Shift: how much slower than people the hand is, in seconds. Best: the highest odds that the early hand has seen in this game. }
procedure Play(Fly, Mind: TMind; Hand: THand; Steps: integer; Sure: boolean; Shift: double; out G: TGame; out Best: double);
var
  t, k, r, Since, Landed, Falls, Opens, Began, Aim, React, Phone: integer; Sits, Under, Yes: boolean; V: TView; L: double; Was: array of boolean; Lands: array of integer; n: integer;
  procedure Leaves(); begin Sits := false; Since := 0; end;
begin
  FillChar(G, SizeOf(G), 0); Best := -99; Sits := false; Under := false; Since := Random(20); Landed := -Since - 8; Falls := -1; Opens := 0; n := 0; Began := WARM + Random(FPS);
  React := Ceil(FPS * (REACT_0 + (REACT_1 - REACT_0) * Random)); Phone := Ceil(FPS * (PHONE_0 + (PHONE_1 - PHONE_0) * Random)); Aim := Began + Random(TRY_);                              // it does not know how late it is
  if Hand <> hWaits then Steps := Began + TRY_; if Hand = hRandom then Falls := Aim; SetLength(Was, Steps); SetLength(Lands, Steps); FillChar(V, SizeOf(V), 0);
  for t := 0 to Steps - 1 do
  begin
    if Under then begin if t >= Opens then begin Under := false; Leaves(); end; end
    else if Sits or (Since >= AWAY) then
    begin
      V[0] := Ord(Sits); V[1] := Ord(Sits) * Since / 8; V[2] := Ord(not Sits) * Since / 30; V[3] := (t - Landed) / 30 - 1; V[4] := 0;
      L := Fly.Odds(V); if Sure then Yes := L > 0 else Yes := Random < 1 / (1 + Exp(-L)); if Fly.Learns then Fly.Note(V, Yes, L);
      if Yes and Sits then begin G.Sit := Since; Leaves(); end
      else if Yes and (t < Opens) then begin Fly.Paid(-BUMP, false); Since := AWAY - 6; end
      else if Yes then
      begin
        Sits := true; Since := 0; G.Every := t - Landed; Landed := t; Lands[n] := t; Inc(n);
        if (Hand = hWaits) and (Falls < 0) and (t >= Opens) then Falls := t + Max(1, Floor(FPS * (REACT_0 + (REACT_1 - REACT_0) * Random + PHONE_0 + (PHONE_1 - PHONE_0) * Random + Shift)));
      end;
    end;
    if Falls = t then
    begin
      Inc(G.Taps); Falls := -1; Opens := t + DOWN; if Sits then begin Inc(G.Hits); Fly.Paid(-Fine, false); Under := true; Opens := t + HELD; end;
      if Hand <> hWaits then begin if Hand = hTries then Mind.Paid(Ord(Sits), true); Steps := t + 1; break; end;
    end;
    if Sits and not Under then begin Fly.Paid(1 / FPS, false); Inc(G.Sat); end; Was[t] := Sits; Inc(Since);
    if (Hand in [hTries, hEarly]) and (Falls < 0) and (t >= Began) then
    begin
      r := t - React; k := n - 1; while (k >= 0) and (Lands[k] > r) do Dec(k);                                                            // its eyes show what was there some steps ago
      V[0] := Ord(Was[r]); V[1] := 4; V[2] := 4; V[3] := 4; V[4] := (t - Began) / 90 - 1;
      if k >= 0 then V[1] := Min(4, (r - Lands[k]) / 6 - 3); if k >= 1 then V[2] := Min(4, (Lands[k] - Lands[k - 1]) / 6 - 6); if k >= 2 then V[3] := Min(4, (Lands[k - 1] - Lands[k - 2]) / 6 - 6);
      if Hand = hTries then Yes := t = Aim else begin L := Mind.Odds(V); Best := Max(Best, L); Yes := L >= Mind.Enough; end;
      if Yes then begin Falls := t + Max(1, Phone); if Hand = hTries then Mind.Note(V, true, 0); end;
    end;
  end;
  G.Landings := n; G.Steps := Steps; Fly.Paid(0, true); if (Hand = hTries) and (Mind.Count > 0) and not Mind.Diary[Mind.Count - 1].Last then Dec(Mind.Count);       // that tap came too late for this game
end;

function Hits(Fly, Mind: TMind; Hand: THand; Games: integer; Shift: double; out All: TGame): double;
var i: integer; G: TGame; B: double;
begin
  FillChar(All, SizeOf(All), 0);
  for i := 1 to Games do begin Play(Fly, Mind, Hand, 60 * FPS, true, Shift, G, B); Inc(All.Taps, G.Taps); Inc(All.Hits, G.Hits); Inc(All.Sat, G.Sat); Inc(All.Steps, G.Steps); if G.Sit > 0 then All.Sit := G.Sit; if G.Landings > 1 then All.Every := G.Every; end;
  Result := 100 * All.Hits / Max(1, All.Taps);
end;

// A trained fly for the page, with what came out of its test. Times are in steps.
function JsonFly(Fly: TMind; const Test: TGame): string;
begin
  Result := Format('{"net":%s,"shift":%s,"landings":%d,"stays":%d,"every":%d,"taps":%d,"hits":%d}', [JsonNet(Fly.Net), JsonNumber(Test.Shift, 2), Test.Practised, Test.Sit, Test.Every, Test.Taps, Test.Hits]);
end;

// How long after the landing the dome of a waiting hand is down
function HandTime(Shift: double): string; begin Result := Format('%.2f to %.2f s', [REACT_0 + PHONE_0 + Shift, REACT_1 + PHONE_1 + Shift]); end;

// A new fly practises against waiting hands that are slower than ours by Shift seconds. Then it has its test.
function RaiseFly(Shift: double; out Test: TGame): TMind;
const LESSONS = 250; GAMES = 8;
var i, k, Landings: integer; G: TGame; u, B: double;
begin
  Result := TMind.Create(); Landings := 0;
  for i := 1 to LESSONS do
  begin
    u := i / LESSONS; Fine := 5 * Min(1, 0.2 + 1.6 * u); Result.Learns := true;                                 // the fine grows in the first half: else some flies get so afraid that they never land again
    for k := 1 to GAMES do begin Play(Result, nil, hWaits, GAME, false, Shift, G, B); Inc(Landings, G.Landings); end;
    Result.Learn(0.003 * (1 - 0.9 * u), 0.1 * Power(0.01, u)); Result.Learns := false;
  end;
  Hits(Result, nil, hWaits, TEST_GAMES, Shift, Test);
  Test.Shift := Shift; Test.Practised := Landings; AddItem(Flies, JsonFly(Result, Test));
end;

procedure Head(const Text: string); begin WriteLn(); WriteLn(Text); end;

// What became of the fly that practised against hands like ours
procedure SayOurFly(const Test: TGame);
var Times: string;
begin
  Times := Format('After %d landings', [Test.Practised]);
  if Test.Taps = 0 then begin Say('  ', Format('%s the fly stays away: in a test of %d minutes it did not land once. It is never caught, and it gets no sugar.', [Times, TEST_GAMES])); exit; end;
  if Test.Sit = 0 then Say('  ', Times + ' the fly still does not leave before the dome comes.')
  else if Test.Hits = 0 then
    Say('  ', Format('%s the fly stays %.2f s. Then it leaves, just before the quickest of these hands has the dome down. Nobody told it when: it found out in practice.', [Times, Test.Sit / FPS]))
  else Say('  ', Format('%s the fly stays %.2f s. That is sometimes too long.', [Times, Test.Sit / FPS]));
  Say('  ', Format('In a test of %d minutes, %d of %d taps caught it. It got sugar for %.1f s of each minute.', [TEST_GAMES, Test.Hits, Test.Taps, 60 * Test.Sat / Test.Steps]));
end;

procedure SayRow(const Hands: string; const Test: TGame);
var Stays, Caught: string;
begin
  Stays := Format('%.2f s', [Test.Sit / FPS]); Caught := Format('%d of %d', [Test.Hits, Test.Taps]);
  if Test.Taps = 0 then begin Stays := '-'; Caught := 'it never landed'; end else if Test.Sit = 0 then Stays := 'too long';
  WriteLn(Format(ROW, [Hands, HandTime(Test.Shift), Stays, Caught])); Flush(Output);
end;

// Which hand catches the fly best, in percent of its taps, and what follows from it. Test: how the fly did against waiting hands
procedure SayHands(const Test: TGame; Waiting, AtRandom, Early: double);
begin
  Head('What follows');
  if Test.Taps = 0 then Say('  ', 'The first fly did not land in its test, so no hand can show what it can do.')
  else if Waiting > 50 then Say('  ', 'This time the fly has not learned to leave in time: even the waiting hand catches it with most of its taps.')
  else if Early <= Max(Waiting, AtRandom) then Say('  ', 'This time the early hand has not learned to tap better than the other two.')
  else if (Waiting = 0) and (Test.Sit > 0) and (Test.Sit < Ceil(FPS * REACT_0) + 2) then
    Say('  ', 'The early hand is as slow as the waiting hand, but it taps before it sees the landing. The fly has learned to escape hands that wait, not hands that know when it comes.')
  else Say('  ', 'The early hand is as slow as the waiting hand, but it has learned when to tap.');
end;

var Fly, Other, Mind: TMind; G, Ours, Slow, Quick, RandomTest: TGame; i, k: integer; B, Top, Waiting, AtRandom, Early: double;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  RandSeed := StrToIntDef(ParamStr(1), 1);
  WriteLn(TITLE);
  Head('The problem'); Say('  ', PROBLEM);
  Head('The fly');
  Say('  ', SOLVER + ' It knows only how long it has been sitting or flying. Nobody tells it how slow the hands are.');
  Say('  ', Format('Hands like ours wait until they see the fly. Then they tap, and a glass dome falls on the cherry. It is down %s after the landing.', [HandTime(0)]));
  WriteLn(); WriteLn('  The fly practises against hands like ours ...'); Flush(Output);
  Fly := RaiseFly(0, Ours); SayOurFly(Ours);
  Head('Does another fly learn another time?');
  Say('  ', 'Two more flies practise, one against slower hands and one against quicker hands. Each has the same test against its own hands.');
  WriteLn();
  WriteLn(Format(ROW, ['practice and', 'the dome is down', 'the fly', 'taps that']));
  WriteLn(Format(ROW, ['test against', 'after the landing', 'stays', 'caught it']));
  SayRow('hands like ours', Ours);
  Other := RaiseFly(0.25, Slow); Other.Free; SayRow('slower hands', Slow);
  Other := RaiseFly(-0.1, Quick); Other.Free; SayRow('quicker hands', Quick);
  WriteLn();
  if (Quick.Sit > 0) and (Quick.Sit < Ours.Sit) and (Ours.Sit < Slow.Sit) then Say('  ', 'Yes: the slower the hands, the longer the fly stays.')
  else Say('  ', 'Not clearly this time.');
  Head('Can a hand like ours catch the fly all the same?');
  Say('  ', 'Three hands try it with the first fly. The early hand is a neural network, too, and as slow as the waiting hand. It has practised with 61440 taps at random moments.');
  WriteLn(); WriteLn('                                                     taps that caught the fly'); Flush(Output);
  Waiting := Hits(Fly, nil, hWaits, TEST_GAMES, 0, G);
  WriteLn(Format('    the waiting hand   taps when it sees the fly          %5.1f %%', [Waiting]));
  AtRandom := Hits(Fly, nil, hRandom, 10000, 0, RandomTest);
  WriteLn(Format('    the random hand    taps at a random moment            %5.1f %%', [AtRandom])); Flush(Output);
  Mind := TMind.Create();
  for i := 1 to 60 do begin Mind.Learns := true; for k := 1 to 1024 do Play(Fly, Mind, hTries, 0, true, 0, G, B); Mind.LearnChances(0.03 * (1 - 0.9 * i / 60)); end;
  Mind.Learns := false; Top := 0; for i := 1 to 100 do begin Play(Fly, Mind, hEarly, 0, true, 0, G, B); Top := Top + 1 / (1 + Exp(-B)) / 100; end; Top := 0.95 * Top; Mind.Enough := Ln(Top / (1 - Top));       // it taps as soon as the chance is nearly the best it knows
  Early := Hits(Fly, Mind, hEarly, 5000, 0, G);
  WriteLn(Format('    the early hand     has learned when to tap            %5.1f %%', [Early]));
  SayHands(Ours, Waiting, AtRandom, Early);
  WriteLn();
  SavePage('CatchThisFly.html', PageText(TITLE, 'flyView', Format('{"title":%s,"problem":%s,"solver":%s,"flies":[%s],"random":{"taps":%d,"hits":%d},"early":{"net":%s,"enough":%s,"taps":%d,"hits":%d}}',
    [JsonText(TITLE), JsonText(PROBLEM), JsonText(SOLVER), Flies, RandomTest.Taps, RandomTest.Hits, JsonNet(Mind.Net), JsonNumber(Mind.Enough, 6), G.Taps, G.Hits]), 'exampleNet'));
  Fly.Free; Mind.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
