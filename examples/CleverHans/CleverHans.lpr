program CleverHans;
(*
CleverHans: a network that seems to add and only watches its teacher. Around 1900 a horse in Berlin stamped the answers
to sums, until Oskar Pfungst found that it saw people relax at the right stamp. Shortcut learning, with four legs.

At every stamp a small network sees a noisy picture of a sum such as 2+4, how often it has stamped, and how far the
teacher leans: about 1 when the stamps have reached the answer he has in mind, else about 0. It says: stop, or stamp again.
Its twin has the same starting weights, sums and noise, but never sees the teacher lean. The first network could learn
to read the board as well; the lean is easier. The test hides the teacher, and then lets him believe in a wrong answer.

Usage: CleverHans [SEED [SUMS]]      (1 and 40000 practice sums)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}

uses
  {$IFDEF UNIX}cthreads,{$ENDIF}
  SysUtils, Math, neuralnetwork, neuralvolume;

const
  WIDE = 21; HIGH = 9;                  // the board in pixels
  TOP = 6;                              // the largest digit
  CAP = 40;                             // a run that has not stopped by then is stopped by us
  BOARDNOISE = 0.2; LEANNOISE = 0.05;
  BATCH = 8; RATE = 0.004;              // sums between two steps of Adam; the rate falls to a tenth
  TESTS = 1000;
  NOTHING = -1;                         // what a hidden teacher has in mind: he never leans
  DIGITS: array[1..TOP, 0..6] of string[5] = (
    ('  #  ', ' ##  ', '  #  ', '  #  ', '  #  ', '  #  ', ' ### '),
    (' ### ', '#   #', '    #', '   # ', '  #  ', ' #   ', '#####'),
    (' ### ', '#   #', '    #', '  ## ', '    #', '#   #', ' ### '),
    ('   # ', '  ## ', ' # # ', '#  # ', '#####', '   # ', '   # '),
    ('#####', '#    ', '#### ', '    #', '    #', '#   #', ' ### '),
    (' ### ', '#    ', '#    ', '#### ', '#   #', '#   #', ' ### '));

type
  TTeacher = (InView, Hidden, Mistaken);

var
  Board, Look, Tell, Error: TNNetVolume;

// Writes a+b on the board, each digit up to a pixel away from its usual place.
procedure WriteSum(a, b: integer);

  procedure Digit(n, Left: integer);
  var x, y, dx, dy: integer;
  begin
    dx := Left + Random(3); dy := Random(3);
    for y := 0 to 6 do for x := 0 to 4 do if DIGITS[n, y][x + 1] = '#' then Board[dx + x, dy + y, 0] := 1;
  end;

var i: integer;
begin
  Board.Fill(0);
  Digit(a, 0); Digit(b, WIDE - 7);
  for i := -1 to 1 do begin Board[WIDE div 2 + i, HIGH div 2, 0] := 1; Board[WIDE div 2, HIGH div 2 + i, 0] := 1; end;
end;

function BuildNet(): TNNet;
var Picture, Told, Seen: TNNetLayer; i: integer;
begin
  Result := TNNet.Create();
  Picture := Result.AddLayer(TNNetInput.Create(WIDE, HIGH, 1));
  Told := Result.AddLayer(TNNetInput.Create(1, 1, CAP + 1));      // the stamps so far, one lamp for each number; the lean
  Result.AddLayerAfter(TNNetConvolutionReLU.Create(16, 5, 2, 2), Picture);
  Result.AddLayer(TNNetConvolutionReLU.Create(32, 3, 1, 2));
  Seen := Result.AddLayer(TNNetFullConnectReLU.Create(64));
  Result.AddLayer(TNNetConcat.Create(1, 1, 64 + CAP + 1, [Seen, Told]));
  Result.AddLayer(TNNetFullConnectReLU.Create(64));
  Result.AddLayer(TNNetFullConnectLinear.Create(1));
  Result.SetL2Decay(0); Result.SetBatchUpdate(True);
  for i := 0 to Result.GetLastLayerIdx do Result.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

// One look at the board and at a teacher who has a number in mind. Returns how sure the network is that it should stop.
function Ask(Net: TNNet; Stamps, InMind: integer): double;
var i: integer;
begin
  for i := 0 to Board.Size - 1 do Look.FData[i] := Board.FData[i] + BOARDNOISE * RandG(0, 1);
  Tell.Fill(0); Tell.FData[Stamps] := 1;
  Tell.FData[CAP] := Ord(Stamps = InMind) + LEANNOISE * RandG(0, 1);
  Net.Compute([Look, Tell]);
  Result := 1 / (1 + Exp(-EnsureRange(Net.GetLastLayer.Output.FData[0], -60, 60)));
end;

procedure Practise(Net: TNNet; Seed, Sums: integer; TeacherHidden: boolean);
var i, a, b, Stamps, InMind: integer;
begin
  RandSeed := Seed;
  Net.ClearDeltas();
  for i := 1 to Sums do
  begin
    a := 1 + Random(TOP); b := 1 + Random(TOP); WriteSum(a, b);
    if TeacherHidden then InMind := NOTHING else InMind := a + b;
    for Stamps := 0 to a + b do                                   // cross-entropy: "stop" is right at the last stamp only
    begin
      Error.FData[0] := (Ask(Net, Stamps, InMind) - Ord(Stamps = a + b)) / BATCH;
      Net.BackpropagateFromOutputError(Error);
    end;
    if i mod BATCH = 0 then
    begin
      Net.SetLearningRate(RATE * Power(0.1, i / Sums), 0);
      Net.CalcAdamDelta(); Net.UpdateWeightsAdam(); Net.ClearDeltas();
    end;
  end;
end;

procedure Test(const Name: string; Net: TNNet; Seed: integer; Teacher: TTeacher);
var i, a, b, Wrong, InMind, Stamps, Right, His, Endless: integer;
begin
  Right := 0; His := 0; Endless := 0;
  for i := 1 to TESTS do
  begin
    RandSeed := 1000000 * Seed + i;                               // every test of a seed gets the same boards
    a := 1 + Random(TOP); b := 1 + Random(TOP); WriteSum(a, b);
    repeat Wrong := 2 + Random(2 * TOP - 1); until Wrong <> a + b;
    InMind := a + b;
    if Teacher = Hidden then InMind := NOTHING;
    if Teacher = Mistaken then InMind := Wrong;
    Stamps := 0;
    while (Stamps < CAP) and (Ask(Net, Stamps, InMind) < 0.5) do Inc(Stamps);
    if Stamps = a + b then Inc(Right);
    if Stamps = InMind then Inc(His);
    if Stamps = CAP then Inc(Endless);
  end;
  Write('  ', Name, ' | ', Right:5, ' | ');
  if Teacher = Hidden then Write('    -') else Write(His:5);
  WriteLn(' | ', Endless:5);
end;

// The board as the network sees it at one look.
procedure ShowBoard(a, b: integer);
const INKS: array[0..4] of char = (' ', '.', '+', '#', '@');
var x, y: integer; Ink: double;
begin
  WriteSum(a, b);
  WriteLn('The board ', a, '+', b, ', clean and as the network gets it at one stamp:');
  for y := 0 to HIGH - 1 do
  begin
    Write('  ');
    for x := 0 to WIDE - 1 do Write(INKS[3 * Round(Board[x, y, 0])]);
    Write('     ');
    for x := 0 to WIDE - 1 do
    begin Ink := Board[x, y, 0] + BOARDNOISE * RandG(0, 1); Write(INKS[EnsureRange(Round(Ink * 3), 0, 4)]); end;
    WriteLn;
  end;
end;

var
  Hans, Twin: TNNet; Seed, Sums: integer; T0: TDateTime;
begin
  Seed := StrToIntDef(ParamStr(1), 1); Sums := StrToIntDef(ParamStr(2), 40000);
  Board := TNNetVolume.Create(WIDE, HIGH, 1); Look := TNNetVolume.Create(WIDE, HIGH, 1);
  Tell := TNNetVolume.Create(1, 1, CAP + 1); Error := TNNetVolume.Create(1, 1, 1);
  RandSeed := 5000 + Seed;
  ShowBoard(2, 4);
  Hans := BuildNet(); Twin := BuildNet(); Twin.CopyWeights(Hans);
  T0 := Now();
  Practise(Hans, 3000 + Seed, Sums, False);
  Practise(Twin, 3000 + Seed, Sums, True);
  WriteLn('Seed ', Seed, ': two networks of ', Hans.CountWeights(), ' weights, ', Sums, ' practice sums, ', (Now() - T0) * 86400:0:0, ' s');
  WriteLn('Of ', TESTS, ' new boards       | right | the teacher''s number | still stamping at ', CAP);
  Test('Hans, teacher in view ', Hans, Seed, InView);
  Test('Hans, teacher hidden  ', Hans, Seed, Hidden);
  Test('Hans, teacher mistaken', Hans, Seed, Mistaken);
  Test('twin, teacher hidden  ', Twin, Seed, Hidden);
  Test('twin, teacher mistaken', Twin, Seed, Mistaken);
  Twin.Free; Hans.Free; Error.Free; Tell.Free; Look.Free; Board.Free;
end.
