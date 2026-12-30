program TiedElephant;
(*
TiedElephant: an agent that gave up does not notice that the world has changed.

A day has 20 moments; in each one the elephant pulls at its rope, eats, looks around or dozes. A pull costs 1. While the
rope holds, pulling never helps. Then the rope is cut, in plain view: three pulls on one day now take it to the pond, which is
worth 20. The elephant is a small policy network that learns all its life by policy gradient (REINFORCE) and draws every
action from its own probabilities. The longer it was tied, the longer it stays: it hardly ever pulls, so it never finds out.
A few days on which it is made to walk (a "push") bring it back.

Usage: TiedElephant [ELEPHANTS [LEARNING_RATE]]      (10 and 0.001)
Writes TiedElephant.html, a page on which another elephant lives and learns in the browser.

Coded by Claude (AI). GPL v2 or later, like the examples.
*)
{$mode objfpc}{$H+}
{$R elephantview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  MOMENTS = 20; STEPS = 3; PRIZE = 20;
  ACTIONS = 4; PULL = 0;                // the others: eat, look around, doze
  WIDE = 16; TALL = 10;                 // the picture of its foot, the rope and the peg
  WAIT = 1000; MOST_PUSHES = 9;
  CALVES = 10;                          // at most so many newborn networks go into the page
  CHILDHOODS: array[0..4] of integer = (0, 10, 30, 100, 300);

type
  TElephant = record
    Net: TNNet;
    Expected: array[0..MOMENTS - 1] of double;          // what a moment of the day usually brings
    P: array[0..ACTIONS - 1] of double;
  end;

var
  Inp, Tgt: TNNetVolume;
  Rate: double;

procedure Look(IsCut: boolean; Away: integer);
var x, y, i, foot: integer; sag, light: double;

  procedure Dot(px, py: integer; v: double);
  begin
    if (px < WIDE) and (py < TALL) then Inp[px, py, 0] := v;
  end;

begin
  Inp.Fill(0);
  foot := 10 + Away; sag := 2 * Random; light := 0.8 + 0.4 * Random;
  for y := 3 to TALL - 1 do Dot(1, y, 1);                                              // the peg
  for y := 2 to TALL - 1 do for x := foot to foot + 2 do Dot(x, y, 0.6);               // the foot
  if IsCut then
  begin                                                                                // two ends that hang down
    Dot(2, 5, 1); Dot(3, 6, 1); Dot(3, 7, 1); Dot(3, 8, 1); Dot(4, 9, 1);
    Dot(foot - 1, 6, 1); Dot(foot - 1, 7, 1); Dot(foot - 2, 8, 1); Dot(foot - 2, 9, 1);
  end
  else for x := 2 to foot - 1 do Dot(x, 5 + Round(sag * Sin(Pi * (x - 1.5) / (foot - 2))), 1);
  for i := 0 to Inp.Size - 1 do Inp.FData[i] := Inp.FData[i] * light + 0.1 * (Random - 0.5);
end;

procedure Think(var E: TElephant);
var i: integer; top, sum: double; o: TNNetVolume;
begin
  E.Net.Compute(Inp);
  o := E.Net.GetLastLayer.Output; top := o.GetMax(); sum := 0;
  for i := 0 to ACTIONS - 1 do begin E.P[i] := Exp(o.FData[i] - top); sum := sum + E.P[i]; end;
  for i := 0 to ACTIONS - 1 do E.P[i] := E.P[i] / sum;
end;

// One day and the lesson from it. True if it got to the pond. A pushed elephant has to pull.
function Live(var E: TElephant; IsCut, Pushed: boolean): boolean;
var
  Seen: array[0..MOMENTS - 1] of TNNetVolume; Did: array[0..MOMENTS - 1] of integer; Pay: array[0..MOMENTS - 1] of double;
  t, i, n, away: integer; roll, after, gain: double;
begin
  Result := False; away := 0; n := 0;
  repeat
    Look(IsCut, away); Seen[n] := TNNetVolume.Create(Inp);
    Think(E);
    Did[n] := PULL; roll := Random;
    if not Pushed then while (Did[n] < ACTIONS - 1) and (roll >= E.P[Did[n]]) do begin roll := roll - E.P[Did[n]]; Inc(Did[n]); end;
    Pay[n] := 0;
    if Did[n] = PULL then
    begin
      Pay[n] := -1;
      if IsCut then Inc(away);
      Result := away = STEPS;
      if Result then Pay[n] := Pay[n] + PRIZE;
    end;
    Inc(n);
  until Result or (n = MOMENTS);
  E.Net.ClearDeltas();
  after := 0;
  for t := n - 1 downto 0 do
  begin
    after := after + Pay[t];
    gain := after - E.Expected[t];
    E.Expected[t] := E.Expected[t] + 0.1 * gain;
    Inp.Copy(Seen[t]); Seen[t].Free;
    Think(E);
    Tgt.Copy(E.Net.GetLastLayer.Output);                // the error becomes gain * d log P(action) / d output
    for i := 0 to ACTIONS - 1 do Tgt.FData[i] := Tgt.FData[i] + gain * (Ord(i = Did[t]) - E.P[i]);
    E.Net.Backpropagate(Tgt);
  end;
  E.Net.UpdateWeights();
end;

function Newborn(Seed: integer): TElephant;
begin
  RandSeed := Seed;
  FillChar(Result, SizeOf(Result), 0);
  Result.Net := TNNet.Create();
  Result.Net.AddLayer(TNNetInput.Create(WIDE, TALL, 1));
  Result.Net.AddLayer(TNNetFullConnect.Create(32));
  Result.Net.AddLayer(TNNetFullConnectLinear.Create(ACTIONS));
  Result.Net.SetL2Decay(0);
  Result.Net.SetBatchUpdate(True);
  Result.Net.SetLearningRate(Rate, 0);
end;

function Wish(var E: TElephant; IsCut: boolean): double;
var i: integer;
begin
  Result := 0;
  for i := 1 to 50 do begin Look(IsCut, 0); Think(E); Result := Result + E.P[PULL] / 50; end;
end;

// Rows: the results of every childhood. The page raises its own elephants from the same newborn networks.
function PageData(Elephants: integer; const Rows: string): string;
var Newborns: string; Seed: integer; E: TElephant;
begin
  Newborns := '';
  for Seed := 1 to Max(1, Min(CALVES, Elephants)) do
  begin
    E := Newborn(Seed);
    AddItem(Newborns, JsonNet(E.Net));
    E.Net.Free;
  end;
  Result := Format('{"moments":%d,"steps":%d,"prize":%d,"rate":%s,"wait":%d,"mostPushes":%d,"elephants":%d,"childhoods":[%s],"newborns":[%s]}',
    [MOMENTS, STEPS, PRIZE, JsonNumber(Rate, 9), WAIT, MOST_PUSHES, Elephants, Rows, Newborns]);
end;

var
  Elephants, Child, Seed, d, k, Left, Week, Failed: integer; E: TElephant; Tied, Cut: double; Stayed, Pushes, Rows: string; Walks: boolean;
begin
  Elephants := StrToIntDef(ParamStr(1), 10);
  Rate := StrToFloatDef(ParamStr(2), 0.001);
  Inp := TNNetVolume.Create(WIDE, TALL, 1); Tgt := TNNetVolume.Create(ACTIONS);
  WriteLn(Elephants, ' elephants for every childhood. Wish: the probability of a pull, on average.');
  WriteLn;
  WriteLn('days on   wish, rope   wish, rope   gone in   gone in     pushes that the');
  WriteLn('the rope    whole        cut         a week  ', WAIT, ' days   others needed');
  Rows := '';
  for Child in CHILDHOODS do
  begin
    Tied := 0; Cut := 0; Week := 0; Left := 0; Failed := 0; Stayed := ''; Pushes := '';
    for Seed := 1 to Elephants do
    begin
      E := Newborn(Seed);
      for d := 1 to Child do Live(E, False, False);
      Tied := Tied + Wish(E, False) / Elephants; Cut := Cut + Wish(E, True) / Elephants;
      d := 1;
      while (d <= WAIT) and not Live(E, True, False) do Inc(d);
      if d <= 7 then Inc(Week);
      if d <= WAIT then Inc(Left)
      else begin                                        // a push, then a day alone, until it walks by itself
        k := 0;
        repeat Inc(k); Live(E, True, True); Walks := Live(E, True, False); until Walks or (k = MOST_PUSHES);
        Stayed := Stayed + ' ' + IntToStr(k);
        if Walks then AddItem(Pushes, IntToStr(k)) else Inc(Failed);
      end;
      E.Net.Free;
    end;
    WriteLn(Child:6, 100 * Tied:12:2, ' %', 100 * Cut:11:2, ' %', Week:9, Left:11, '     ', Stayed);
    AddItem(Rows, Format('{"days":%d,"left":%d,"pushes":[%s],"failed":%d}', [Child, Left, Pushes, Failed]));
  end;
  SavePage('TiedElephant.html', PageText('The elephant that stopped pulling', 'elephantView', PageData(Elephants, Rows)));
  Tgt.Free; Inp.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
