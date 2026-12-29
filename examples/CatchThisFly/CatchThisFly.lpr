program CatchThisFly;
(*
A fly sits down on a cherry, and a hand wants to catch it under a glass dome. The hand is slow: it sees the landing, and 0.25 to 0.5 seconds later the dome is
down. The fly is a small network that knows only how long it has been sitting or flying. It is paid for sugar and fined when it is caught, and it finds out how
long it may sit: 0.23 seconds. Against slower hands it learns to sit longer, against quicker ones shorter.

A second network moves a hand whose eyes and fingers are just as late. It taps at random moments and learns from what its eyes show how likely a tap is to hit.
Then it taps before the fly is there.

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
  DOWN = 15; HELD = 30; AWAY = 3;                // steps: the dome stays down; a caught fly is held; the shortest flight
  BUMP = 0.1;                                    // landing on a closed dome hurts a little
  GAME = 20 * FPS; WARM = 3 * FPS; TRY_ = 6 * FPS;
  SEES = 5; UNITS = 12;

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

  THand = (hWaits, hShut, hTries, hNetwork);                       // waits until it sees him; taps at a random moment; the same, to learn from it; the second network
  TGame = record Landings, Caught, Taps, Hits, Sat, Steps: integer; Sit, Every: integer; end;      // Sit, Every: the last sitting, and the time between the last two landings, in steps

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

// What brought more than hoped is done more often from now on, but not more than 20 % more in one lesson. A second network, the hope, learns how much pay is still to come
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

{ One game. Sure: the fly does what is likelier; else it tries things out. People tap at every landing; whoever taps blindly or with the second network has one tap.
  Shift: how much slower than people the hand is, in seconds. Best: the highest odds that the second network has seen in this game. }
procedure Play(Fly, Mind: TMind; Hand: THand; Steps: integer; Sure: boolean; Shift: double; out G: TGame; out Best: double);
var
  t, k, r, Since, Landed, Falls, Opens, Began, Aim, React, Phone: integer; Sits, Under, Yes: boolean; V: TView; L: double; Was: array of boolean; Lands: array of integer; n: integer;
  procedure Leaves(); begin Sits := false; Since := 0; end;
begin
  FillChar(G, SizeOf(G), 0); Best := -99; Sits := false; Under := false; Since := Random(20); Landed := -Since - 8; Falls := -1; Opens := 0; n := 0; Began := WARM + Random(FPS);
  React := Ceil(FPS * (REACT_0 + (REACT_1 - REACT_0) * Random)); Phone := Ceil(FPS * (PHONE_0 + (PHONE_1 - PHONE_0) * Random)); Aim := Began + Random(TRY_);                              // it does not know how late it is
  if Hand <> hWaits then Steps := Began + TRY_; if Hand = hShut then Falls := Aim; SetLength(Was, Steps); SetLength(Lands, Steps); FillChar(V, SizeOf(V), 0);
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
    if (Hand in [hTries, hNetwork]) and (Falls < 0) and (t >= Began) then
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
function JsonFly(Fly: TMind; Landings: integer; const Test: TGame): string;
begin
  Result := Format('{"net":%s,"landings":%d,"stays":%d,"every":%d,"taps":%d,"hits":%d}', [JsonNet(Fly.Net), Landings, Test.Sit, Test.Every, Test.Taps, Test.Hits]);
end;

function RaiseFly(Shift: double; const Name: string): TMind;
const LESSONS = 250; GAMES = 8;
var i, k, Landings: integer; G: TGame; u, B, H: double;
begin
  Result := TMind.Create(); Landings := 0;
  for i := 1 to LESSONS do
  begin
    u := i / LESSONS; Fine := 5 * Min(1, 0.2 + 1.6 * u); Result.Learns := true;                                 // the fine grows in the first half: else some flies get so afraid that they never land again
    for k := 1 to GAMES do begin Play(Result, nil, hWaits, GAME, false, Shift, G, B); Inc(Landings, G.Landings); end;
    Result.Learn(0.003 * (1 - 0.9 * u), 0.1 * Power(0.01, u)); Result.Learns := false;
  end;
  H := Hits(Result, nil, hWaits, 40, Shift, G);
  WriteLn(Format('%-36s after %5d landings it sits %4.2f s and comes back every %4.2f s: %4.1f s of sugar a minute, %4.1f %% of %d taps hit', [Name, Landings, G.Sit / FPS, G.Every / FPS, 60 * G.Sat / G.Steps, H, G.Taps])); Flush(Output);
  AddItem(Flies, JsonFly(Result, Landings, G));
end;

var Fly, Other, Mind: TMind; G: TGame; i, k: integer; B, Top, Blind: double;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  RandSeed := StrToIntDef(ParamStr(1), 1);
  Fly := RaiseFly(0, 'a fly against hands like ours,'); Other := RaiseFly(0.25, 'against hands 0.25 s slower,'); Other.Free; Other := RaiseFly(-0.1, 'against hands 0.10 s quicker,'); Other.Free;
  WriteLn(Format('who waits to see the first fly:      %5.1f %% of the taps hit', [Hits(Fly, nil, hWaits, 40, 0, G)]));
  Blind := Hits(Fly, nil, hShut, 10000, 0, G); WriteLn(Format('who taps with his eyes shut:         %5.1f %%', [Blind]));
  Mind := TMind.Create();
  for i := 1 to 60 do begin Mind.Learns := true; for k := 1 to 1024 do Play(Fly, Mind, hTries, 0, true, 0, G, B); Mind.LearnChances(0.03 * (1 - 0.9 * i / 60)); end;
  Mind.Learns := false; Top := 0; for i := 1 to 100 do begin Play(Fly, Mind, hNetwork, 0, true, 0, G, B); Top := Top + 1 / (1 + Exp(-B)) / 100; end; Top := 0.95 * Top; Mind.Enough := Ln(Top / (1 - Top));       // it taps as soon as the chance is nearly the best it knows
  WriteLn(Format('a second network, as late as we are: %5.1f %%, after 61440 taps to learn from', [Hits(Fly, Mind, hNetwork, 5000, 0, G)]));
  SavePage('CatchThisFly.html', PageText('Catch this fly', 'flyView', Format('{"flies":[%s],"blind":%s,"early":{"net":%s,"enough":%s,"taps":%d,"hits":%d}}',
    [Flies, JsonNumber(Blind, 1), JsonNet(Mind.Net), JsonNumber(Mind.Enough, 6), G.Taps, G.Hits]), 'exampleNet'));
  Fly.Free; Mind.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
