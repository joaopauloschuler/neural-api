program JumbledWords;
(*
JumbledWords: yuo can raed tihs. Two small networks learn to name correctly spelled words, and only those. Then they get
the same words with the inner letters stirred.

One hidden layer, one output for each word. The input has 12 slots of 26 letters: the first letter, ten inner slots, the last letter.
  exact:   every inner letter is a 1 in its own slot
  blurred: every inner letter is smeared over the slots around it by a fixed Gaussian, one slot wide
Everything else is the same: the starting weights, the words, their order, the noise. The blur says "about here" instead of
"here", so a letter that moves a little changes the input only a little.

Usage: JumbledWords [SEED [BLUR]]      (1 and 1 slot)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}

uses
  {$IFDEF UNIX}cthreads,{$ENDIF}
  Classes, SysUtils, Math, neuralnetwork, neuralvolume, everydaywords;

const
  SLOTS = 12; LETTERS = 26;
  HIDDEN = 256; EPOCHS = 30; BATCH = 32;
  RATE = 0.003;                         // Adam; falls to a tenth over the second half
  NOISE = 0.03;                         // on every input, in training only
  NEAR = 2;                             // a mild jumble moves no letter further than this
  SAMPLES = 8;                          // jumbles picked by chance and printed with both answers

type
  TStir = (Correct, Mild, AnyOrder, Backwards);

const
  STIRS: array[TStir] of string = ('spelled correctly', 'inner letters moved by at most 2', 'inner letters in any order', 'inner letters backwards');

var
  Words: TStringList;
  Tests: array[TStir] of TStringList;   // one for each word, '' where stirring gives nothing new
  Inp, Outp, Error: TNNetVolume;

// Puts a word into the slots. A blur of 0 is the exact network.
procedure Show(const W: string; Blur: double);
var i, s, c: integer;
begin
  Inp.Fill(0);
  Inp.FData[Ord(W[1]) - Ord('a')] := 1;
  Inp.FData[(SLOTS - 1) * LETTERS + Ord(W[Length(W)]) - Ord('a')] := 1;
  for i := 1 to Length(W) - 2 do
  begin
    c := Ord(W[i + 1]) - Ord('a');
    if Blur = 0 then Inp.FData[i * LETTERS + c] := 1
    else for s := 1 to SLOTS - 2 do
      Inp.FData[s * LETTERS + c] := Inp.FData[s * LETTERS + c] + Exp(-Sqr((i - s) / Blur) / 2) / (Blur * Sqrt(2 * Pi));
  end;
end;

// Stirs the inner letters. Gives '' if that makes no new string that is not a word itself.
function Stirred(const W: string; How: TStir): string;
var i, j, k, n, Trial: integer; P: array[1..SLOTS] of integer; Fine: boolean;
begin
  if How = Correct then Exit(W);
  n := Length(W) - 2;
  for Trial := 1 to 5000 do
  begin
    for i := 1 to n do P[i] := i;
    for i := n downto 2 do begin j := Random(i) + 1; k := P[i]; P[i] := P[j]; P[j] := k; end;
    if How = Backwards then for i := 1 to n do P[i] := n + 1 - i;
    Result := W; Fine := True;
    for i := 1 to n do
    begin
      Result[i + 1] := W[P[i] + 1];
      if (How = Mild) and (Abs(P[i] - i) > NEAR) then Fine := False;
    end;
    if Fine and (Words.IndexOf(Result) < 0) then exit;
    if How = Backwards then break;
  end;
  Result := '';
end;

function BuildNet(Seed: integer): TNNet;
var i: integer;
begin
  RandSeed := Seed;                     // both start with the same weights
  Result := TNNet.Create();
  Result.AddLayer(TNNetInput.Create(SLOTS * LETTERS));
  Result.AddLayer(TNNetFullConnectReLU.Create(HIDDEN));
  Result.AddLayer(TNNetFullConnectLinear.Create(Words.Count));
  Result.SetL2Decay(0); Result.SetBatchUpdate(True);
  for i := 0 to Result.GetLastLayerIdx do Result.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

procedure Train(Net: TNNet; Blur: double; Seed: integer);
var Order: array of integer; e, i, j, k, Done, All: integer;
begin
  RandSeed := Seed;                     // both see the same words in the same order with the same noise
  SetLength(Order, Words.Count); for i := 0 to High(Order) do Order[i] := i;
  Done := 0; All := EPOCHS * Words.Count;
  Net.ClearDeltas();
  for e := 1 to EPOCHS do
  begin
    for i := High(Order) downto 1 do begin j := Random(i + 1); k := Order[i]; Order[i] := Order[j]; Order[j] := k; end;
    for i := 0 to High(Order) do
    begin
      Show(Words[Order[i]], Blur);
      for k := 0 to Inp.Size - 1 do Inp.FData[k] := Inp.FData[k] + NOISE * RandG(0, 1);
      Net.Compute(Inp); Net.GetOutput(Error);
      Error.SoftMax();                                             // cross-entropy: the error of an output is p - y
      Error.FData[Order[i]] := Error.FData[Order[i]] - 1;
      Error.Mul(1 / BATCH);
      Net.BackpropagateFromOutputError(Error);
      Inc(Done);
      if (Done mod BATCH = 0) or (Done = All) then
      begin
        Net.SetLearningRate(RATE * Min(1, Power(0.1, 2 * Done / All - 1)), 0);
        Net.CalcAdamDelta(); Net.UpdateWeightsAdam(); Net.ClearDeltas();
      end;
    end;
  end;
end;

function Read(Net: TNNet; const W: string; Blur: double): integer;
begin
  Show(W, Blur); Net.Compute(Inp); Net.GetOutput(Outp); Result := Outp.GetClass();
end;

// Percent of the words that the network names although they were stirred.
function Score(Net: TNNet; How: TStir; Blur: double): double;
var i, Right, Asked: integer;
begin
  Right := 0; Asked := 0;
  for i := 0 to Words.Count - 1 do if Tests[How][i] <> '' then
  begin
    Inc(Asked); if Read(Net, Tests[How][i], Blur) = i then Inc(Right);
  end;
  Result := 100 * Right / Asked;
end;

// No network needed: how many words has a list settled by the first letter, the last one and the inner ones in any order.
function LookUp(): double;
var i, j: integer; c: char; Key: string; Keys: TStringList;
begin
  Keys := TStringList.Create(); Keys.Sorted := True; Keys.Duplicates := dupIgnore;
  for i := 0 to Words.Count - 1 do
  begin
    Key := Words[i][1] + Words[i][Length(Words[i])];
    for c := 'a' to 'z' do for j := 2 to Length(Words[i]) - 1 do if Words[i][j] = c then Key := Key + c;
    Keys.Add(Key);
  end;
  Result := 100 * Keys.Count / Words.Count;
  Keys.Free;
end;

var
  Exact, Blurred: TNNet; How: TStir; Seed, i, k: integer; W: string; Blur: double; T0: TDateTime;
begin
  Seed := StrToIntDef(ParamStr(1), 1); Blur := StrToFloatDef(ParamStr(2), 1);
  Words := TStringList.Create(); Words.CaseSensitive := True; Words.Delimiter := ' '; Words.DelimitedText := EVERYDAY; Words.Sorted := True;
  RandSeed := 9000 + Seed;
  for How := Correct to Backwards do
  begin
    Tests[How] := TStringList.Create();
    for i := 0 to Words.Count - 1 do Tests[How].Add(Stirred(Words[i], How));
  end;
  Inp := TNNetVolume.Create(SLOTS * LETTERS); Outp := TNNetVolume.Create(Words.Count); Error := TNNetVolume.Create(Words.Count);
  T0 := Now();
  Exact := BuildNet(5000 + Seed); Train(Exact, 0, 1000 + Seed);
  Blurred := BuildNet(5000 + Seed); Train(Blurred, Blur, 1000 + Seed);
  WriteLn('Seed ', Seed, ': two networks of ', Exact.CountWeights(), ' weights, ', Words.Count, ' words, ', (Now() - T0) * 86400:0:0, ' s');
  WriteLn('Right answers in percent          | exact | blurred by ', Blur:0:1, ' slots');
  for How := Correct to Backwards do
    WriteLn(Format('  %-32s| %5.1f | %5.1f', [STIRS[How], Score(Exact, How, 0), Score(Blurred, How, Blur)]));
  WriteLn('Without a network, a look-up by first letter, last letter and the inner ones in any order: ', LookUp():0:1);
  WriteLn('Picked by chance from the second row:');
  for k := 1 to SAMPLES do
  begin
    repeat i := Trunc((k - 1 + Random) * Words.Count / SAMPLES); W := Tests[Mild][i]; until Length(W) >= 6;
    WriteLn(Format('  %-11s| exact: %-11s| blurred: %-11s| it was: %s', [W, Words[Read(Exact, W, 0)], Words[Read(Blurred, W, Blur)], Words[i]]));
  end;
  Blurred.Free; Exact.Free; Error.Free; Outp.Free; Inp.Free;
  for How := Correct to Backwards do Tests[How].Free;
  Words.Free;
end.
