program YouToo;
(*
"Enjoy your meal!" "You too."

A guest hears sentences word by word. Ten times a second his small network does one of two things: it waits, or it starts one of seven answers. From the start
until the mouth opens 0.6 seconds go by, because that is how long people need for a single word. He is paid 1 for the right answer. A second of silence before
the answer costs him 0.4, and so does a second of talking over the other one. Nobody tells him when to start: he finds out that it pays to answer "Enjoy your ..."
after two words. Nearly always that is right.

At the end it writes YouToo.html: the visitor is the waiter, and the first two networks answer him.

  YouToo [seed]                                  two minutes on one core

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R dinnerview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Classes, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  TICK = 0.1;                                    // seconds between two decisions
  PLANNING = 0.6;                                // seconds from the decision until the mouth opens
  PATIENCE = 3.0;                                // so long the other one waits for an answer
  TEMPO = 0.15;                                  // people speak up to 15 % quicker or slower
  UNITS = 24; CLOCK = 10;                        // CLOCK: how many tenths since the last word, as flags
  TALKS = 100000;                                // in the childhood of a guest
  WAIT = 0; YOU_TOO = 1; THANK_YOU = 2;
  ANSWERS: array[0..7] of string = ('...', 'You too', 'Thank you', 'Good morning', 'Fine', 'No problem', 'Yes, please', 'No, thanks');

  { How often each sentence comes in 1,000, which answer is right, and how long its words last (the average of four voices of Kokoro-82M).
    The first seven are the sentences with "Enjoy your"; their numbers are for a share of 88 %. }
  WORLD: array[0..35] of string = (
    '60 1 Enjoy .55 your .23 evening .69', '60 1 Enjoy .54 your .24 weekend .72', '40 1 Enjoy .54 your .22 day .36', '16 1 Enjoy .55 your .22 holidays .76',
    '12 2 Enjoy .54 your .22 meal .57', '6 2 Enjoy .55 your .24 flight .56', '6 2 Enjoy .51 your .21 stay .52',
    '70 1 Have .15 a .10 nice .42 day .51', '30 1 Have .13 a .10 nice .44 evening .70', '50 1 Have .13 a .09 nice .47 weekend .88', '6 2 Have .15 a .09 nice .39 flight .59', '10 2 Have .16 a .12 safe .37 trip .56',
    '30 1 Happy .39 new .29 year .51', '30 1 Happy .37 holidays .76', '10 2 Happy .36 birthday .67', '40 1 Nice .35 to .13 meet .30 you .32', '40 1 Take .31 care .52', '40 1 Good .23 night .54', '20 2 Good .24 luck .52',
    '70 3 Good .25 morning .67', '16 2 I .16 love .33 your .20 hat .51', '8 2 I .14 love .36 your .22 scarf .70', '8 2 I .14 love .32 your .21 coat .57', '12 2 I .20 love .33 it .34', '30 5 I .13 am .19 so .34 sorry .67',
    '60 4 How .29 are .24 you .47', '30 4 How .26 was .30 your .25 day .39', '50 5 Thank .28 you .18 so .25 much .47', '20 7 Can .15 I .15 help .32 you .37', '25 6 Would .10 you .14 like .36 some .25 coffee .65',
    '15 6 Would .09 you .13 like .36 some .30 dessert .62', '20 7 Do .07 you .11 want .19 a .09 bag .59', '10 2 Congratulations 1.25', '15 2 Here .31 is .22 your .24 soup .56', '15 2 Here .31 is .22 your .23 coffee .69',
    '20 2 You .12 look .22 great .60');
  EVENING = 0; MEAL_ = 4; BIRTHDAY = 14; HOW_ARE_YOU = 25; HAT = 20;                           // places in this list
  LOVE = '0 0 I .18 love .35 you .36';           // never said to him while he learns

type
  TSentence = record Name: string; Often: double; Right, Count: integer; Word: array[0..7] of integer; Ends: array[-1..7] of double; end;    // Ends: when the sound of each word is over
  TOdds = array[0..High(ANSWERS)] of double;
  TMoment = record Said, Heard, Since, Quiet, Did: integer; Odds, Pay, Praise, Hope: double; Last: boolean; end;
  TReply = record Answer, Heard: integer; Start, Gap, Ended: double; end;     // Heard: how many words he knew when he started; Start: when that was; Gap: from the end of the sentence to his voice

  TGuest = class
    Net, HopeNet: TNNet; Diary: array of TMoment; Count: integer; Seen: TNNetVolume;
    constructor Create();
    destructor Destroy(); override;
    function Look(const S: TSentence; Heard, Since, Quiet: integer): TOdds;    // the chance of each deed
    function Hear(const S: TSentence; Index: integer; Speed: double; Learns: boolean): TReply;
    procedure Learn(Pace, Free_: double);
    procedure Raise_(Talks: integer);
  end;

var World_: array of TSentence; Love_: TSentence; Words: TStringList; Silence: double = 0.4; Over: double = 0.4; Share: double = 0.88;

function Read_(const Line: string): TSentence;
var P: TStringArray; i, k: integer;
begin
  P := Line.Split([' ']); FillChar(Result, SizeOf(Result), 0); Result.Name := ''; Result.Often := StrToFloat(P[0]); Result.Right := StrToInt(P[1]); Result.Ends[-1] := 0; i := 2; k := 0;
  while i < High(P) do
  begin
    Result.Name := Trim(Result.Name + ' ' + P[i]); Result.Word[k] := Words.IndexOf(P[i]); if Result.Word[k] < 0 then Result.Word[k] := Words.Add(P[i]);
    Result.Ends[k] := Result.Ends[k - 1] + StrToFloat(P[i + 1]); Inc(k); i := i + 2;
  end;
  Result.Count := k;
end;

constructor TGuest.Create();
var i, n: integer;
begin
  n := Words.Count + CLOCK + 2; Seen := TNNetVolume.Create(1, 1, n);
  Net := TNNet.Create(); Net.AddLayer([TNNetInput.Create(1, 1, n), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(Length(ANSWERS))]);        // TNNetFullConnect: tanh
  HopeNet := TNNet.Create(); HopeNet.AddLayer([TNNetInput.Create(1, 1, n), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(1)]);
  Net.Layers[2].MulWeights(0.1); Net.Layers[2].Neurons[WAIT].BiasWeight := 6; Net.Layers[2].FlushWeightCache();                                    // a newborn mostly waits
  Net.SetBatchUpdate(true); HopeNet.SetBatchUpdate(true);
  for i := 1 to 2 do begin Net.Layers[i].InitAdam(0.9, 0.999, 1e-6); HopeNet.Layers[i].InitAdam(0.9, 0.999, 1e-6); end;
end;

destructor TGuest.Destroy(); begin Net.Free; HopeNet.Free; Seen.Free; inherited Destroy(); end;

procedure Run(Net: TNNet; V: TNNetVolume);
begin
  Net.Layers[0].Output.Copy(V); TNNetFullConnect(Net.Layers[1]).ComputeCPU(); TNNetFullConnect(Net.Layers[2]).ComputeCPU();
end;

// What he knows: the words whose sound has ended, how long ago the last of them ended, and whether the other one has stopped speaking
function TGuest.Look(const S: TSentence; Heard, Since, Quiet: integer): TOdds;
var i: integer; Sum, Top: double;
begin
  Seen.Fill(0); for i := 0 to Heard - 1 do Seen.FData[S.Word[i]] := 1;
  Seen.FData[Words.Count + Min(Since, CLOCK - 1)] := 1; if Quiet > 0 then begin Seen.FData[Words.Count + CLOCK] := 1; Seen.FData[Words.Count + CLOCK + 1] := Quiet * TICK; end;
  Run(Net, Seen); Top := Net.Layers[2].Output.GetMax(); Sum := 0;
  for i := 0 to High(Result) do begin Result[i] := Exp(EnsureRange(Net.Layers[2].Output.FData[i] - Top, -30, 0)); Sum := Sum + Result[i]; end;
  for i := 0 to High(Result) do Result[i] := Result[i] / Sum;
end;

// Speed: how much slower than usual the other one speaks. Index: which sentence of the world it is
function TGuest.Hear(const S: TSentence; Index: integer; Speed: double; Learns: boolean): TReply;
var t, i, Heard, Since, Quiet, Did: integer; Now_, Was, r: double; P: TOdds;
begin
  Result.Answer := WAIT; Result.Ended := S.Ends[S.Count - 1] * Speed; Result.Gap := PATIENCE; Heard := 0; Was := S.Ends[-1] * Speed; t := 0;
  repeat
    Now_ := t * TICK; while (Heard < S.Count) and (S.Ends[Heard] * Speed <= Now_ + 1e-6) do begin Was := S.Ends[Heard] * Speed; Inc(Heard); end;
    Since := Max(0, Floor((Now_ - Was) / TICK)); Quiet := Max(0, Floor((Now_ - Result.Ended) / TICK));
    P := Look(S, Heard, Since, Quiet); Did := 0;
    if Learns then begin r := Random; while (Did < High(ANSWERS)) and (r >= P[Did]) do begin r := r - P[Did]; Inc(Did); end; end else for i := 1 to High(ANSWERS) do if P[i] > P[Did] then Did := i;
    if Did <> WAIT then begin Result.Answer := Did; Result.Heard := Heard; Result.Start := Now_; Result.Gap := Now_ + PLANNING - Result.Ended; end;
    if Learns then
    begin
      if Count > High(Diary) then SetLength(Diary, Max(65536, 2 * Count));
      Diary[Count].Said := Index; Diary[Count].Heard := Heard; Diary[Count].Since := Since; Diary[Count].Quiet := Quiet; Diary[Count].Did := Did; Diary[Count].Odds := Ln(Max(1e-12, P[Did])); Diary[Count].Pay := 0; Diary[Count].Last := false; Inc(Count);
    end;
    Inc(t);
  until (Did <> WAIT) or (Now_ > Result.Ended + PATIENCE);
  if Learns then with Diary[Count - 1] do
  begin Last := true; Pay := Ord(Did = S.Right) - Silence * Max(0, Result.Gap) - Over * Max(0, -Result.Gap); end;
end;

procedure Step(Net: TNNet); begin Net.CalcAdamDelta(); Net.UpdateWeightsAdam(); Net.ClearDeltas(); end;

// A clipped policy gradient (PPO): what brought more than hoped is done more often from now on. A second network, the hope, learns how much pay is still to come
procedure TGuest.Learn(Pace, Free_: double);
const BACK = 0.95; PIECE = 512;
var i, j, k, r, n: integer; Sum, Next, Middle, Wide, A, Ratio, H: double; Order: array of integer; E, F: TNNetVolume; P: TOdds;
begin
  E := TNNetVolume.Create(1, 1, Length(ANSWERS)); F := TNNetVolume.Create(1, 1, 1); Sum := 0; Next := 0; Middle := 0; Wide := 0; SetLength(Order, Count);
  for i := Count - 1 downto 0 do with Diary[i] do
  begin
    if Last then begin Sum := 0; Next := 0; end;
    Look(World_[Said], Heard, Since, Quiet); Run(HopeNet, Seen); H := HopeNet.Layers[2].Output.FData[0];
    Sum := Pay + Next - H + BACK * Sum; Next := H; Praise := Sum; Hope := Sum + H; Middle := Middle + Sum / Count; Wide := Wide + Sqr(Sum) / Count; Order[i] := i;
  end;
  Wide := Sqrt(Max(1e-9, Wide - Sqr(Middle))); Net.SetLearningRate(Pace, 0); HopeNet.SetLearningRate(2 * Pace, 0); Net.ClearDeltas(); HopeNet.ClearDeltas();
  for r := 1 to 4 do
  begin
    for i := Count - 1 downto 1 do begin j := Random(i + 1); k := Order[i]; Order[i] := Order[j]; Order[j] := k; end;
    n := 0;
    for i := 0 to Count - 1 do with Diary[Order[i]] do
    begin
      P := Look(World_[Said], Heard, Since, Quiet); A := (Praise - Middle) / Wide; Ratio := Exp(EnsureRange(Ln(Max(1e-12, P[Did])) - Odds, -5, 5));
      if ((A > 0) and (Ratio > 1.2)) or ((A < 0) and (Ratio < 0.8)) then A := 0;
      H := 0; for j := 0 to High(ANSWERS) do H := H - P[j] * Ln(Max(1e-12, P[j]));
      for j := 0 to High(ANSWERS) do E.FData[j] := (-A * Ratio * (Ord(j = Did) - P[j]) + Free_ * P[j] * (Ln(Max(1e-12, P[j])) + H)) / PIECE;                  // Free_: how much it is paid for staying undecided
      Net.BackpropagateFromOutputError(E); Run(HopeNet, Seen); F.FData[0] := (HopeNet.Layers[2].Output.FData[0] - Hope) / PIECE; HopeNet.BackpropagateFromOutputError(F); Inc(n);
      if (n = PIECE) or (i = Count - 1) then begin Step(Net); Step(HopeNet); n := 0; end;
    end;
  end;
  E.Free; F.Free; Count := 0;
end;

function Draw(): integer;                        // which sentence comes next
var r: double;
begin
  Result := 0; r := 1000 * Random; while (Result < High(World_)) and (r >= World_[Result].Often) do begin r := r - World_[Result].Often; Inc(Result); end;
end;

function Speed(): double; begin Result := 1 + TEMPO * (2 * Random - 1); end;

procedure TGuest.Raise_(Talks: integer);
const LESSON = 1000;
var i, k, s: integer; u, Grown: double;
begin
  Grown := Silence;
  for i := 1 to Talks div LESSON do
  begin
    u := i * LESSON / Talks; Silence := Grown * Min(1, 2 * u); for k := 1 to LESSON do begin s := Draw(); Hear(World_[s], s, Speed(), true); end;
    Learn(0.003 * (1 - 0.9 * u), 0.02 * Power(0.03, u));
  end;
  Silence := Grown;
end;

procedure MakeWorld();
var i: integer; Sum: double;
begin
  Words.Clear; SetLength(World_, Length(WORLD)); for i := 0 to High(WORLD) do World_[i] := Read_(WORLD[i]); Love_ := Read_(LOVE); Sum := 0;
  for i := 0 to 6 do World_[i].Often := World_[i].Often * IfThen(World_[i].Right = YOU_TOO, Share / 0.88, (1 - Share) / 0.12);
  for i := 0 to High(World_) do Sum := Sum + World_[i].Often; for i := 0 to High(World_) do World_[i].Often := World_[i].Often * 1000 / Sum;
end;

{ How a grown guest answers one sentence, said 200 times at different speeds }
function Often(G: TGuest; const S: TSentence; Answer: integer; out Gap, Heard: double): double;
var i: integer; R: TReply; n: integer;
begin
  Result := 0; Gap := 0; Heard := 0; n := 200; RandSeed := 4711;
  for i := 1 to n do begin R := G.Hear(S, 0, Speed(), false); Result := Result + Ord(R.Answer = Answer) / n; Gap := Gap + R.Gap / n; Heard := Heard + R.Heard / n; end;
end;

// Raises a guest and prints his test. Returns the test and his network as JSON
function Guest(Seed: integer; const Name: string): string;
var G: TGuest; i, k: integer; S: TSentence; Right, Gap, Heard, x, Best: double; Says: integer;
begin
  MakeWorld(); RandSeed := Seed; G := TGuest.Create(); G.Raise_(TALKS); Right := 0;
  for i := 0 to High(World_) do Right := Right + World_[i].Often / 10 * Often(G, World_[i], World_[i].Right, Gap, Heard);
  WriteLn(Name, ', after ', TALKS, ' talks'); WriteLn(Format('  %.0f of 100 answers are right', [Right]));
  for i := 0 to 3 do
  begin
    case i of 0: S := World_[0]; 1: S := World_[MEAL_]; 2: S := World_[HAT]; else S := Love_; end;
    Best := -1; Says := 0; for k := 1 to High(ANSWERS) do begin x := Often(G, S, k, Gap, Heard); if x > Best then begin Best := x; Says := k; end; end;
    Often(G, S, Says, Gap, Heard); WriteLn(Format('  %-20s %-12s he has heard %3.1f of %d words when he starts, and his voice comes %5.2f s after the end', ['"' + S.Name + '"', '"' + ANSWERS[Says] + '"', Heard, S.Count, Gap]));
    if i = 1 then Result := Format('{"right":%s,"meal":{"says":%d,"share":%s,"heard":%s},"net":%s}', [JsonNumber(Right, 2), Says, JsonNumber(100 * Best, 1), JsonNumber(Heard, 2), JsonNet(G.Net)]);
  end;
  Flush(Output); G.Free;
end;

// A sentence for the page: its words, their places among the inputs, when each is over, and the right answer
function SentenceJson(const S: TSentence): string;
var k: integer; Name, Names, Places, Ends: string;
begin
  Names := ''; Places := ''; Ends := ''; k := 0;
  for Name in S.Name.Split([' ']) do begin AddItem(Names, JsonText(Name)); AddItem(Places, IntToStr(S.Word[k])); AddItem(Ends, JsonNumber(S.Ends[k], 2)); Inc(k); end;
  Result := Format('{"words":[%s],"places":[%s],"ends":[%s],"right":%d}', [Names, Places, Ends, S.Right]);
end;

// The page has the hurried and the patient guest. MEAL_ is its first sentence
function PageData(const Hurried, Patient: string): string;
const CHOICES: array[0..4] of integer = (MEAL_, EVENING, BIRTHDAY, HOW_ARE_YOU, HAT);
var i: integer; Name, Answers_, Sentences: string;
begin
  Answers_ := ''; Sentences := ''; for Name in ANSWERS do AddItem(Answers_, JsonText(Name));
  for i in CHOICES do AddItem(Sentences, SentenceJson(World_[i]));
  AddItem(Sentences, SentenceJson(Love_));
  Result := Format('{"talks":%d,"share":%s,"silence":%s,"tick":%s,"planning":%s,"patience":%s,"tempo":%s,"clock":%d,"words":%d,"answers":[%s],"sentences":[%s],"guests":[%s,%s]}',
    [TALKS, JsonNumber(100 * Share, 0), JsonNumber(Silence, 1), JsonNumber(TICK, 1), JsonNumber(PLANNING, 1), JsonNumber(PATIENCE, 1), JsonNumber(TEMPO, 2), CLOCK, Words.Count, Answers_, Sentences, Hurried, Patient]);
end;

var Seed: integer; Hurried, Patient, Data: string;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Words := TStringList.Create(); Seed := StrToIntDef(ParamStr(1), 1);
  Hurried := Guest(Seed, 'silence costs');
  Silence := 0; Patient := Guest(Seed, 'silence costs nothing');
  Silence := 0.4; Data := PageData(Hurried, Patient); Share := 0.6; Guest(Seed, 'silence costs, but only 60 % of all "Enjoy your ..." deserve "You too"');
  SavePage('YouToo.html', PageText('You too', 'dinnerView', Data, 'exampleNet'));
  Words.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
