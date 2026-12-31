program TiedElephant;
(*
TiedElephant: does somebody who gave up find out that the world has changed?

A calf is tied to a peg and wants to get to the pond, but the rope holds, and every pull only hurts: it is right to give up.
Then the rope is cut, before its eyes, and three pulls on one day would take it to the pond. The longer an elephant was tied, the
less it pulls, and only pulling can show that it is free. After some days on which it is led to the pond it goes by itself.

The elephant is a small neural network that sees its foot, the rope and the peg. At 20 moments of a day it pulls, eats, looks around
or dozes. It learns after every day of its life by policy gradient (REINFORCE): a pull costs 1, the pond brings 20. It draws every
action from its own probabilities.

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
  WAIT = 1000; MOST_LED = 9;
  CALVES = 10;                          // at most so many newborn networks go into the page
  CHILDHOODS: array[0..4] of integer = (0, 10, 30, 100, 300);
  TITLE = 'Will the elephant find out that it is free?';
  PROBLEM = 'A calf is tied to a peg and wants to get to the pond. But the rope holds, and pulling only hurts, so it is right to give up. Then, one day, the rope is cut.';

type
  TElephant = record
    Net: TNNet;
    Expected: array[0..MOMENTS - 1] of double;          // what a moment of the day usually brings
    P: array[0..ACTIONS - 1] of double;
  end;
  TCounts = array[0..High(CHILDHOODS)] of integer;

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

// One day and the lesson from it. True if it got to the pond. An elephant that is led has to pull.
function Live(var E: TElephant; IsCut, IsLed: boolean): boolean;
var
  Seen: array[0..MOMENTS - 1] of TNNetVolume; Did: array[0..MOMENTS - 1] of integer; Pay: array[0..MOMENTS - 1] of double;
  t, i, n, away: integer; roll, after, gain: double;
begin
  Result := False; away := 0; n := 0;
  repeat
    Look(IsCut, away); Seen[n] := TNNetVolume.Create(Inp);
    Think(E);
    Did[n] := PULL; roll := Random;
    if not IsLed then while (Did[n] < ACTIONS - 1) and (roll >= E.P[Did[n]]) do begin roll := roll - E.P[Did[n]]; Inc(Did[n]); end;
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

// The chance that it pulls, at its peg, on average over some looks
function PullChance(var E: TElephant; IsCut: boolean): double;
var i: integer;
begin
  Result := 0;
  for i := 1 to 50 do begin Look(IsCut, 0); Think(E); Result := Result + E.P[PULL] / 50; end;
end;

procedure TellProblem(Elephants: integer);
begin
  WriteLn(TITLE);
  WriteLn(LineEnding, 'The problem');
  Say('  ', PROBLEM);
  WriteLn(LineEnding, 'The practice (some seconds)');
  Say('  ', Format('A small neural network decides what the elephant does. At %d moments of every day it pulls, eats, looks around or dozes. It sees only the peg, the rope and its foot.', [MOMENTS]));
  Say('  ', Format('It learns after every day: a pull costs 1 point, reaching the pond brings %d. While the rope holds, it can only lose points.', [PRIZE]));
  Say('  ', Format('The number of calves is %d. The same calves grow up %d times: never tied, or tied for 10, 30, 100 or 300 days.', [Elephants, Length(CHILDHOODS)]));
  WriteLn(LineEnding, 'The test: the rope is cut');
  Say('  ', Format('The elephant sees that the rope is cut. Now %d pulls on one day take it to the pond. How many of the %d go there by themselves?', [STEPS, Elephants]));
  WriteLn;
  WriteLn('    days on    chance that it pulls,     went to the pond');
  WriteLn('    the rope   at each moment            by themselves');
  WriteLn('               before      after         within     within');
  WriteLn('               the cut     the cut       7 days     ', WAIT, ' days');
end;

// Left: how many of the elephants went to the pond by themselves, for each of the CHILDHOODS
function LessonText(Elephants: integer; const Left: TCounts): string;
var k, First, Last: integer; IsFalling: boolean;
begin
  First := Left[0]; Last := Left[High(Left)]; IsFalling := 2 * Last <= First;
  for k := 1 to High(Left) do IsFalling := IsFalling and (Left[k] <= Left[k - 1]);
  if Last >= First then Result := 'In this test the days on the rope did not keep the elephants from the pond'
  else if IsFalling then Result := 'The longer they were tied, the fewer found out that they were free'
  else Result := 'In this test the days on the rope kept some of the elephants from the pond';
  Result := Result + Format(': %d of %d went there when they were never tied, %d of %d after %d days on the rope.', [First, Elephants, Last, Elephants, CHILDHOODS[High(CHILDHOODS)]]);
  if Last < First then Result := Result + ' Who hardly pulls any more hardly finds out that pulling would now help.';
end;

// Helped: how many of those that stayed went by themselves after days on which they were led, Most at most
function HelpText(Helped, Failed, Most: integer): string;
begin
  if Helped + Failed = 0 then Result := ''
  else if Helped = 0 then Result := Format('After %d such days they still did not go by themselves.', [MOST_LED])
  else begin
    if Most = 1 then Result := 'After 1 such day ' else Result := Format('After at most %d such days ', [Most]);
    if Failed = 0 then Result := Result + 'each of them went by itself.' else Result := Result + Format('%d of these %d went by themselves; the others did not.', [Helped, Helped + Failed]);
  end;
end;

// The page raises its own elephants from the same newborn networks.
function PageData(Elephants: integer; const Left: TCounts; const Lesson, Help: string): string;
var Newborns, Rows: string; Seed, k: integer; E: TElephant;
begin
  Newborns := ''; Rows := '';
  for Seed := 1 to Max(1, Min(CALVES, Elephants)) do
  begin
    E := Newborn(Seed);
    AddItem(Newborns, JsonNet(E.Net));
    E.Net.Free;
  end;
  for k := 0 to High(Left) do AddItem(Rows, Format('{"days":%d,"left":%d}', [CHILDHOODS[k], Left[k]]));
  Result := Format('{"title":%s,"problem":%s,"lesson":%s,"help":%s,"moments":%d,"steps":%d,"prize":%d,"rate":%s,"wait":%d,"mostLed":%d,"elephants":%d,"childhoods":[%s],"newborns":[%s]}',
    [JsonText(TITLE), JsonText(PROBLEM), JsonText(Lesson), JsonText(Help), MOMENTS, STEPS, PRIZE, JsonNumber(Rate, 9), WAIT, MOST_LED, Elephants, Rows, Newborns]);
end;

var
  Elephants, Child, Seed, d, k, Week, FirstWeek, Helped, Failed, Most: integer; E: TElephant; Tied, Cut: double; Left: TCounts; LedDays: array[0..High(CHILDHOODS)] of string; Lesson, Help: string; Walks: boolean;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Elephants := StrToIntDef(ParamStr(1), 10);
  Rate := StrToFloatDef(ParamStr(2), 0.001);
  Inp := TNNetVolume.Create(WIDE, TALL, 1); Tgt := TNNetVolume.Create(ACTIONS);
  TellProblem(Elephants);
  Helped := 0; Failed := 0; Most := 0;
  for Child := 0 to High(CHILDHOODS) do
  begin
    Tied := 0; Cut := 0; Week := 0; Left[Child] := 0; LedDays[Child] := '';
    for Seed := 1 to Elephants do
    begin
      E := Newborn(Seed);
      for d := 1 to CHILDHOODS[Child] do Live(E, False, False);
      Tied := Tied + PullChance(E, False) / Elephants; Cut := Cut + PullChance(E, True) / Elephants;
      d := 1;
      while (d <= WAIT) and not Live(E, True, False) do Inc(d);
      if d <= 7 then Inc(Week);
      if d <= WAIT then Inc(Left[Child])
      else begin                                        // led to the pond, then a day alone, until it goes by itself
        k := 0;
        repeat Inc(k); Live(E, True, True); Walks := Live(E, True, False); until Walks or (k = MOST_LED);
        if Walks then begin Inc(Helped); Most := Max(Most, k); LedDays[Child] := LedDays[Child] + ' ' + IntToStr(k); end
        else begin Inc(Failed); LedDays[Child] := LedDays[Child] + ' -'; end;
      end;
      E.Net.Free;
    end;
    if Child = 0 then FirstWeek := Week;
    WriteLn(CHILDHOODS[Child]:9, 100 * Tied:11:2, ' %', 100 * Cut:10:2, ' %', Week:11, Left[Child]:11);
  end;
  if 2 * FirstWeek > Elephants then
  begin
    WriteLn;
    Say('  ', Format('Pulling works now: %d of %d that were never tied were at the pond within 7 days.', [FirstWeek, Elephants]));
  end;
  Lesson := LessonText(Elephants, Left); Help := HelpText(Helped, Failed, Most);
  if Help <> '' then
  begin
    WriteLn(LineEnding, 'Help for the elephants that stayed');
    Say('  ', Format('Each elephant that stayed for %d days is led to the pond on one day and learns from it. Then it has a day alone, and so on, until it goes by itself. On how many days was it led? One number for each elephant:', [WAIT]));
    WriteLn;
    for Child := 0 to High(CHILDHOODS) do if LedDays[Child] <> '' then WriteLn(Format('    %-20s', [Format('tied for %d days:', [CHILDHOODS[Child]])]), LedDays[Child]);
    if Failed > 0 then WriteLn('    -: still did not go by itself after ', MOST_LED, ' such days');
    WriteLn;
    Say('  ', Help);
  end;
  WriteLn(LineEnding, 'What follows');
  Say('  ', Lesson);
  WriteLn(LineEnding, 'On the page you decide when the rope is cut.');
  SavePage('TiedElephant.html', PageText(TITLE, 'elephantView', PageData(Elephants, Left, Lesson, Help)));
  Tgt.Free; Inp.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
