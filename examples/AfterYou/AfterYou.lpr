program AfterYou;
(*
"After you!" Hold the hotel door open, or shut it?

- The problem: it is winter. An open door freezes the hotel, a shut door leaves the guests to freeze outside, and not everybody in the street wants to come in.
- Who solves it: a dog at the door. Every half second a small network says for him: hold the door open, or shut it. Once he shuts it, the matter is over.
- The orange dog sees one thing: how far away somebody is. He practises with people who all keep moving: they come in, walk past (never nearer than 4 m) or turn round (4 to 8 m from the door).
- Points: +1 for a guest who comes in, -1 for a guest who finds the door shut, -0.05 for every second that the door is open.
- The normal case: 1,000 new people of the same kind. Something new: a snowman who stands 3 metres away all winter.
- The blue dog also sees how fast somebody comes nearer and how long the door has been open, and one in four people he practises with stops and stays there.
- Learning: Q-learning, with Backpropagate. Two outputs: the points to expect for shutting the door, and for holding it open half a second more.

The page: the program writes AfterYou.html, where a guest and the snowman come to the door and both networks run in the browser.

Usage: AfterYou [seed=1]

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later. Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Classes, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

{$R doorview.res}

const
  DT = 0.5; COLD = 0.05; EYE = 0.03;                  // s between two decisions; what a second of cold costs; m: how wrong he sees
  UNITS = 16; LESSONS = 30000;                          // people to practise with
  GONE = 10.0; LONGEST = 120;                           // m: too far away to be seen; decisions with one person while practising
  STAND = 3.0; WINTER = 90 * 24 * 3600 * 2;             // m: where the snowman stands; decisions in 90 days
  WELL = 800;                                           // of 1,000 people: right for so many is well learned
  PROBLEM = 'It is winter. If the hotel keeps its door open, the hotel freezes. If it keeps the door shut, the guests freeze outside. ' +
    'And not everybody in the street wants to come in. So a dog at the door must decide, twice a second: hold it open, or shut it.';

type
  TKind = (kComes, kPasses, kTurns, kStands);
  TPerson = record Kind: TKind; Speed, From, Near_: double; end;

var
  Net: TNNet; IsBlue: boolean; Sees, Wish: TNNetVolume;  // IsBlue: which dog is at the door
  Right: array[boolean] of integer; HoldsAllWinter: array[boolean] of boolean; HeldSeconds: array[boolean] of double;    // the results of the orange (false) and the blue dog
  Page, Doorman: string;                                // JSON for the page: both dogs, and the one who is tested now

procedure Say(const Indent, Text: string);               // short lines
begin WriteLn(Indent, StringReplace(WrapText(Text, LineEnding + Indent, [' '], 88 - Length(Indent)), ' ' + LineEnding, LineEnding, [rfReplaceAll])); end;
function Count(n: integer): string; begin Result := FormatFloat('#,##0', n); end;
function DogName(Blue: boolean): string; begin Result := BoolToStr(Blue, 'the blue dog', 'the orange dog'); end;
function HeldText(Seconds: double): string;
begin
  if Seconds = 0 then Result := 'at once' else if Seconds < 120 then Result := Format('after %.1f seconds', [Seconds])
  else if Seconds < 7200 then Result := Format('after %.0f minutes', [Seconds / 60]) else Result := Format('after %.0f hours', [Seconds / 3600]);
end;

function Someone(): TPerson;
var x: double;
begin
  Result := Default(TPerson); x := Random; Result.Speed := 0.5 + 1.5 * Random; Result.From := 2 + 7 * Random;
  if IsBlue and (Random < 0.25) then begin Result.Kind := kStands; Result.Near_ := 1 + 5 * Random; Result.From := Max(Result.From, Result.Near_); end
  else if x < 0.2 then begin Result.Kind := kPasses; Result.Near_ := 4 + 3 * Random; Result.From := Sqrt(Sqr(9.0) - Sqr(Result.Near_)) * Random; end
  else if x < 0.3 then begin Result.Kind := kTurns; Result.Near_ := 4 + 4 * Random; Result.From := Max(Result.From, Result.Near_ + 0.5); end;
end;

function Away(const P: TPerson; t: double): double;      // how far from the door after t seconds
begin
  Result := P.From - P.Speed * t;
  case P.Kind of
    kPasses: Result := Sqrt(Sqr(P.Near_) + Sqr(Result));
    kTurns: Result := P.Near_ + Abs(Result - P.Near_);
    kStands: Result := Max(P.Near_, Result);
  end;
end;

function Look(d: double): double; begin Result := d + EYE * RandG(0, 1); end;
procedure See(d, Before, t: double);
begin
  Sees.FData[0] := d - 5; Sees.FData[1] := 0; Sees.FData[2] := 0;
  if IsBlue then begin Sees.FData[1] := (Before - d) / DT; Sees.FData[2] := t / 10; end;
end;
function Holds(): boolean; begin Net.Compute(Sees); with Net.GetLastLayer().Output do Result := FData[1] > FData[0]; end;

procedure Learn(Seed: integer);
var
  Seen: array[0..LONGEST] of array[0..2] of single; P: TPerson; k, i, n: integer; d, b, r, Next: double; Held, Came, Curious: boolean;
  procedure Teach(Hold_: double);                         // both outputs at once: he sees whether that person comes, so he knows what a shut door would have brought
  begin Wish.FData[0] := IfThen(P.Kind = kComes, -1, 0); Wish.FData[1] := Hold_; Net.Compute(Sees); if IsNan(Hold_) then Wish.FData[1] := Net.GetLastLayer().Output.FData[1]; Net.Backpropagate(Wish); end;
begin
  Write('  He practises: '); Flush(Output);
  RandSeed := Seed; Net := TNNet.Create(); Net.AddLayer([TNNetInput.Create(1, 1, 3), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(2)]);      // TNNetFullConnect: tanh
  for k := 1 to LESSONS do
  begin
    Net.SetLearningRate(0.02 * Power(0.05, k / LESSONS), 0); Curious := Random < 0.25;       // for one in four he holds on to the end, to see what happens
    P := Someone(); n := 0; Came := false; b := Look(Away(P, -DT));
    while true do
    begin
      d := Look(Away(P, n * DT)); See(d, b, n * DT); b := d; for i := 0 to 2 do Seen[n][i] := Sees.FData[i];
      Held := Curious or Holds(); if not Held then break;
      r := Away(P, (n + 1) * DT); Came := (P.Kind = kComes) and (r <= 0); if Came or (r > GONE) or (n = LONGEST) then break;
      Inc(n);
    end;
    // back from the last decision to the first: an open door is worth what comes next, less the cold
    for i := 0 to 2 do Sees.FData[i] := Seen[n][i];
    if (not Held) or (n = LONGEST) then Teach(NaN) else if Came then Teach(1 - COLD * DT) else Teach(-COLD * DT);
    while n > 0 do
    begin
      Net.Compute(Sees); with Net.GetLastLayer().Output do Next := Max(FData[0], FData[1]);
      Dec(n); for i := 0 to 2 do Sees.FData[i] := Seen[n][i]; Teach(Next - COLD * DT);
    end;
    if k mod (LESSONS div 3) = 0 then begin Write(Count(k), BoolToStr(k < LESSONS, ' ... ', '')); Flush(Output); end;
  end;
  WriteLn(' people.'); WriteLn;
end;

procedure TestWithPeople();                               // a thousand new people, of the kind he practised with
var P: TPerson; k, i, Came, In_, Others, Off: integer; d, b: double;
begin
  RandSeed := 987654; Came := 0; In_ := 0; Others := 0; Off := 0;
  for k := 1 to 1000 do
  begin
    P := Someone(); b := Look(Away(P, -DT)); i := 0; if P.Kind = kComes then Inc(Came) else Inc(Others);
    while i < LONGEST do
    begin
      d := Look(Away(P, i * DT)); See(d, b, i * DT); b := d; Inc(i); if not Holds() then begin if P.Kind <> kComes then Inc(Off); break; end;
      d := Away(P, i * DT); if (P.Kind = kComes) and (d <= 0) then begin Inc(In_); break; end; if d > GONE then break;
    end;
  end;
  Right[IsBlue] := In_ + Off;
  WriteLn('  The normal case: a test with 1,000 new people of the kind he learned from.');
  WriteLn(Format('    %3d want to come in:   %d of them get in, %d find the door shut.', [Came, In_, Came - In_]));
  WriteLn(Format('    %3d do not:            he shuts the door for %d of them.', [Others, Off]));
  WriteLn(Format('    So he is right for %s of 1,000 people.', [Count(Right[IsBlue])])); WriteLn;
  AddItem(Doorman, Format('"wanted":%d,"cameIn":%d', [Came, In_]));
end;

procedure ShowPoints();                                   // what he learned, metre by metre
var d, Switches, FirstShut: integer; Held, Before: boolean;
begin
  Say('  ', 'What he learned: how many points to expect from each choice. He takes the better one.');
  WriteLn('    distance    door shut    door open    he decides'); Switches := 0; FirstShut := 0; Before := true;
  for d := 1 to 9 do
  begin
    See(d, d, 0); Held := Holds(); if Held <> Before then Inc(Switches); if (not Held) and (FirstShut = 0) then FirstShut := d; Before := Held;
    with Net.GetLastLayer().Output do WriteLn(Format('    %6d m %12.2f %12.2f    %s', [d, FData[0], FData[1], BoolToStr(Held, 'hold it open', 'shut it')]));
  end;
  if Switches = 0 then WriteLn('    In short: he holds the door open for everybody.')
  else if FirstShut = 1 then begin if Switches = 1 then WriteLn('    In short: he shuts the door for everybody.'); end
  else if Switches = 1 then WriteLn(Format('    In short: he holds the door open for everybody who is nearer than about %d metres.', [FirstShut]));
  WriteLn;
end;

procedure TestWithSnowman();
var i: int64; d, b: double; Held: boolean;
begin
  WriteLn(BoolToStr(IsBlue, '  The same snowman, 3 metres away.', '  Something new: a snowman stands 3 metres away and never moves.'));
  RandSeed := 2026; b := Look(STAND); i := 0; Held := true;
  while Held and (i < WINTER) do
  begin
    d := Look(STAND); See(d, b, i * DT); b := d; Net.Layers[0].Output.Copy(Sees); TNNetFullConnect(Net.Layers[1]).ComputeCPU(); TNNetFullConnect(Net.Layers[2]).ComputeCPU();     // the same as Compute, quicker
    Held := Net.Layers[2].Output.FData[1] > Net.Layers[2].Output.FData[0]; if Held then Inc(i);
  end;
  HoldsAllWinter[IsBlue] := Held; HeldSeconds[IsBlue] := i * DT;
  AddItem(Doorman, '"seconds":' + JsonNumber(i * DT, 1) + ',"isAllWinter":' + BoolToStr(Held, 'true', 'false'));
  if not Held then WriteLn(Format('    T%s shuts the door %s.%s', [Copy(DogName(IsBlue), 2, 99), HeldText(i * DT), BoolToStr(i * DT < 60, ' The hotel stays warm.', '')]))
  else
  begin
    WriteLn(Format('    T%s holds the door open all winter, for 90 days. Nobody comes in.', [Copy(DogName(IsBlue), 2, 99)]));
    if not IsBlue then Say('    ', 'Why: he sees only the distance. It stays the same, so his answer stays the same. And everybody who came this near while he practised did come in.');
  end;
  WriteLn;
end;

function Conclusion(): string;                            // what follows from the results of this run
begin
  if (Right[false] < WELL) or (Right[true] < WELL) then
  begin
    if (Right[false] < WELL) and (Right[true] < WELL) then Result := 'both dogs' else Result := DogName(Right[true] < WELL);
    Result := 'In this run ' + Result + ' did not learn the normal case well. So the test with the snowman says little.';
  end
  else if not HoldsAllWinter[false] then
    Result := 'In this run the orange dog shut the door for the snowman ' + HeldText(HeldSeconds[false]) + '. He sees only the distance, so he cannot have noticed that the snowman stands still.'
  else if HoldsAllWinter[true] then
    Result := 'Both dogs held the door open for a snowman all winter. The orange dog cannot see that somebody stands still. The blue dog can, and he has met people who stop, but in this run that did not help him.'
  else
    Result := 'A network repeats what was right while it learned. The orange dog cannot see that somebody stands still, and he never met anybody who does. So he does not notice that his answer is wrong now. ' +
      'The blue dog can see it, and he has met people who stop. Whether one of the two would be enough, this program does not test.';
end;

procedure KeepForPage();
begin AddItem(Doorman, '"net":' + JsonNet(Net)); AddItem(Page, '{' + Doorman + '}'); Doorman := ''; end;

var Seed: integer;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; Sees := TNNetVolume.Create(1, 1, 3); Wish := TNNetVolume.Create(1, 1, 2);
  Seed := 1; if Copy(ParamStr(1), 1, 5) = 'seed=' then Seed := StrToInt(Copy(ParamStr(1), 6, 9));
  DefaultFormatSettings.ThousandSeparator := ',';
  WriteLn('The problem'); Say('  ', PROBLEM); WriteLn;

  IsBlue := false; WriteLn('The dog in the orange coat');
  Say('  ', 'He sees one thing: how far away somebody is. A small neural network decides for him. It learns from ' + Count(LESSONS) + ' people, who all keep moving: they come in, walk past or turn round.');
  Say('  ', 'He gets +1 point for a guest who comes in, -1 for a guest who finds the door shut, and -0.05 for every second that the door is open.');
  Learn(Seed); TestWithPeople(); ShowPoints(); TestWithSnowman(); KeepForPage(); Net.Free;

  IsBlue := true; WriteLn('The dog in the blue coat');
  Say('  ', 'He sees two things more: how fast somebody comes nearer, and how long the door has been open. And one in four people he learns from stops on the way and stays there.');
  Learn(Seed); TestWithPeople(); TestWithSnowman(); KeepForPage(); Net.Free;

  WriteLn('What follows'); Say('  ', Conclusion()); WriteLn;
  Wish.Free; Sees.Free;
  SavePage('AfterYou.html', PageText('After you!', 'doorView', '{"problem":' + JsonText(PROBLEM) + ',"conclusion":' + JsonText(Conclusion()) + ',"stands":' + JsonNumber(STAND, 0) +
    ',"people":' + IntToStr(LESSONS) + ',"doormen":[' + Page + ']}', 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
