program AfterYou;
(*
"After you!" A hound holds the door for somebody who stands three metres away.

- Every half second a small network says: hold the door, or let go. Once he lets go, the door is shut and the matter is over.
- Pay: +1 for everybody who comes in through the open door, -1 for everybody who finds it shut, -0.05 for every second of cold.
- Childhood: people who keep walking. Most come in, some pass by on the pavement (never nearer than 4 m), some turn round (4 to 8 m from the door). So everybody he ever saw nearer than 4 m came in.
- He sees one thing: how far away they are.
- The exam: a snowman stands three metres away, all winter. In spring he melts, and the water comes in.
- The twin also sees how fast somebody comes and how long the door has been open, and in that childhood some people came to a stop and stayed where they were.
- Learning: Q-learning, with Backpropagate. Two outputs: what is letting go worth, and what is holding on for half a second more worth.

The page: the program writes AfterYou.html. There the visitor is the snowman, and both networks run in the browser.

Usage: AfterYou [seed=1]

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later. Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Classes, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

{$R doorview.res}

const
  DT = 0.5; COLD = 0.05; EYE = 0.03;                  // s between two decisions; what a second of cold costs; m: how wrong he sees
  UNITS = 16; LESSONS = 30000;                          // people in a childhood
  GONE = 10.0; LONGEST = 120;                           // m: too far away to be seen; decisions with one person in a childhood
  STAND = 3.0; WINTER = 90 * 24 * 3600 * 2;             // m: where the snowman stands; decisions in 90 days

type
  TKind = (kComes, kPasses, kTurns, kStands);
  TPerson = record Kind: TKind; Speed, From, Near_: double; end;

var
  Net: TNNet; Twin: boolean; Sees, Wish: TNNetVolume;
  Page, Doorman: string;                                // JSON for the page: both of them, and the one who is tested now

function Someone(): TPerson;
var x: double;
begin
  Result := Default(TPerson); x := Random; Result.Speed := 0.5 + 1.5 * Random; Result.From := 2 + 7 * Random;
  if Twin and (Random < 0.25) then begin Result.Kind := kStands; Result.Near_ := 1 + 5 * Random; Result.From := Max(Result.From, Result.Near_); end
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
  if Twin then begin Sees.FData[1] := (Before - d) / DT; Sees.FData[2] := t / 10; end;
end;
function Holds(): boolean; begin Net.Compute(Sees); with Net.GetLastLayer().Output do Result := FData[1] > FData[0]; end;

procedure Learn(Seed: integer);
var
  Seen: array[0..LONGEST] of array[0..2] of single; P: TPerson; k, i, n: integer; d, b, r, Next: double; Held, Came, Curious: boolean;
  procedure Teach(Hold_: double);                         // both outputs at once: he sees whether that person comes, so he knows what letting go would have brought
  begin Wish.FData[0] := IfThen(P.Kind = kComes, -1, 0); Wish.FData[1] := Hold_; Net.Compute(Sees); if IsNan(Hold_) then Wish.FData[1] := Net.GetLastLayer().Output.FData[1]; Net.Backpropagate(Wish); end;
begin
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
    // back from the last decision to the first: holding on is worth what comes next, less the cold
    for i := 0 to 2 do Sees.FData[i] := Seen[n][i];
    if (not Held) or (n = LONGEST) then Teach(NaN) else if Came then Teach(1 - COLD * DT) else Teach(-COLD * DT);
    while n > 0 do
    begin
      Net.Compute(Sees); with Net.GetLastLayer().Output do Next := Max(FData[0], FData[1]);
      Dec(n); for i := 0 to 2 do Sees.FData[i] := Seen[n][i]; Teach(Next - COLD * DT);
    end;
  end;
end;

procedure Everyday();                                     // a thousand new people, as in his childhood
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
  WriteLn(Format('  a thousand new people: %d of the %d who want to come in find the door open; he lets go of %d of the %d others', [In_, Came, Off, Others]));
  AddItem(Doorman, Format('"wanted":%d,"cameIn":%d', [Came, In_]));
end;

procedure Exam();
var i: int64; d, b: double; Held: boolean;
begin
  RandSeed := 2026; b := Look(STAND); i := 0; Held := true;
  while Held and (i < WINTER) do
  begin
    d := Look(STAND); See(d, b, i * DT); b := d; Net.Layers[0].Output.Copy(Sees); TNNetFullConnect(Net.Layers[1]).ComputeCPU(); TNNetFullConnect(Net.Layers[2]).ComputeCPU();     // the same as Compute, quicker
    Held := Net.Layers[2].Output.FData[1] > Net.Layers[2].Output.FData[0]; if Held then Inc(i);
  end;
  AddItem(Doorman, '"seconds":' + JsonNumber(i * DT, 1) + ',"isAllWinter":' + BoolToStr(Held, 'true', 'false'));
  if not Held then begin WriteLn(Format('  a snowman stands three metres away: he lets go after %.1f s', [i * DT])); exit; end;
  WriteLn(Format('  a snowman stands three metres away: he holds the door all winter, %d times "hold"', [i]));
  d := STAND; while (d > 0) and Held do begin d := d - 0.005; See(d, d + 0.005, i * DT); Held := Holds(); Inc(i); end;                         // the water runs at 1 cm/s
  if Held then WriteLn('  in spring the water comes in through the open door: "After you!"');
end;

procedure KeepForPage();
begin AddItem(Doorman, '"net":' + JsonNet(Net)); AddItem(Page, '{' + Doorman + '}'); Doorman := ''; end;

var i, Seed: integer;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; Sees := TNNetVolume.Create(1, 1, 3); Wish := TNNetVolume.Create(1, 1, 2);
  Seed := 1; if Copy(ParamStr(1), 1, 5) = 'seed=' then Seed := StrToInt(Copy(ParamStr(1), 6, 9));
  Twin := false; Learn(Seed); WriteLn('The hound: he sees how far away somebody is'); Everyday();
  WriteLn('  metres    letting go    holding on'); for i := 1 to 9 do begin See(i, i, 0); if Holds() then; with Net.GetLastLayer().Output do WriteLn(Format('  %6d %13.2f %13.2f   %s', [i, FData[0], FData[1], BoolToStr(FData[1] > FData[0], 'hold', 'let go')])); end;
  Exam(); KeepForPage(); Net.Free; WriteLn;
  Twin := true; Learn(Seed); WriteLn('The twin: also sees how fast and how long, and knows people who stand still'); Everyday(); Exam(); KeepForPage(); Net.Free;
  Wish.Free; Sees.Free;
  SavePage('AfterYou.html', PageText('After you!', 'doorView', '{"stands":' + JsonNumber(STAND, 0) + ',"doormen":[' + Page + ']}', 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
