program SheepWithoutAClock;
(*
You close your eyes and want to open them after ten seconds. Meanwhile the sheep at the foot of your bed have a party, and they must be back in their
place before you look. A sheep has no clock. It is a small recurrent network with 16 slightly noisy units, all it hears is "the eyes are shut now", and
it is paid by the night: a biscuit for every second of party, and a fine if you find it out of its place. An evolution strategy raises one mother
sheep, and then daughters with other fines: with other courage.

You are a person from an experiment: people who count to ten stop at 8.4 seconds on average, and they spread widely (Bartholomew, Meck and Cirulli
2015; their values for 6 and 12 seconds, interpolated).

At the end the program writes SheepWithoutAClock.html: there the visitor closes the eyes, and the daughters have their party in the browser.

  SheepWithoutAClock [SEED]

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}
{$R sheepview.res}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, examplepage, examplenet;

const
  STEP = 0.2;                                    // seconds
  WAY = 5;                                       // steps to the party, and back
  LONGEST = 100;                                 // steps of a night
  UNITS = 16; NOISE = 0.1;
  WEIGHTS = (2 + UNITS + 1) * UNITS + (UNITS + 1);
  YOUTH = 120; GROWING = 150;                    // generations: of the mother, and of each daughter
  WISHED = 10; USUAL = WISHED * 0.837;           // seconds: when a person wants to look, and does on average
  TESTED = 3000; LONG = 300;                     // nights of a report: until you look, and as long as a night can be
  PAIRS = 16; NIGHTS = 60;                       // a generation: 32 tries, and all of them live the same 60 nights
  MOTHER = 12; FINES: array[0..2] of double = (30, 9, 5);     // in biscuits

type
  TGenome = array[0..WEIGHTS - 1] of double;

var
  Net: TNNet; Think, Wish: TNNetFullConnect; Seen: TNNetVolume;
  Blur: array[word] of single;                   // 65,536 numbers from the normal distribution: drawing one of them is quicker than making one
  Biscuits: double; Back: double;                // of the latest night: Back is 0 if the sheep was out of its place when you looked
  Earned, HomeAt: double; Caught, Home: integer; // of the latest report: biscuits of a night, when it was back, nights with a fine, long nights in which it came back
  Party: string;                                 // and what it did: . in its place, - on the way, # at the party

// The second at which a person opens the eyes who wants to do it at ten
function YouLook(): double;
begin
  repeat Result := USUAL * RandG(1, 0.29); until (Result > 1) and (Result < LONGEST * STEP);
end;

procedure Load(const G: TGenome);
var l, n, i, k: integer;
begin
  k := 0;
  for l := 1 to 2 do
  begin
    for n := 0 to Net.Layers[l].Neurons.Count - 1 do with Net.Layers[l].Neurons[n] do
    begin
      for i := 0 to Weights.Size - 1 do begin Weights.FData[i] := G[k]; Inc(k); end;
      BiasWeight := G[k]; Inc(k);
    end;
    Net.Layers[l].FlushWeightCache();
  end;
end;

// One night until you look. In every step the sheep wishes to be at the party (above 0) or in its place. It hears "shut" in the first step, feels
// whether it is out of its place, and remembers its own 16 units, a little blurred.
procedure Live(Look, Fine: double);
var t, i, Place: integer; Mind: TNNetVolume;
begin
  Place := 0; Biscuits := 0; Back := 0; Party := ''; Seen.Fill(0); Mind := Think.Output;
  for t := 0 to Floor(Look / STEP) - 1 do
  begin
    Seen.FData[0] := Ord(t = 0); Seen.FData[1] := Ord(Place > 0);
    if t > 0 then for i := 0 to UNITS - 1 do Seen.FData[2 + i] := Mind.FData[i] + NOISE * Blur[Random(65536)];
    Net.Layers[0].Output.Copy(Seen); Think.ComputeCPU(); Wish.ComputeCPU();        // Net.Compute without its stopwatch, for 100 million steps
    if Wish.Output.FData[0] > 0 then Place := Min(WAY, Place + 1) else Place := Max(0, Place - 1);
    if Place = WAY then Biscuits := Biscuits + STEP; if Place > 0 then Back := (t + 2) * STEP;
    Party := Party + Copy('.----#', Place + 1, 1);
  end;
  if Place > 0 then begin Biscuits := Biscuits - Fine; Back := 0; end;
end;

// Evolution strategy: 16 random changes of all weights, each tried forwards and backwards. The sheep moves towards the ones that earned more.
procedure RaiseSheep(var G: TGenome; Fine: double; Generations: integer; Young: boolean);
var
  gen, p, i, n, q: integer; E: array[0..PAIRS - 1] of TGenome; Pay: array[0..2 * PAIRS - 1] of double; Look: array[0..NIGHTS - 1] of double; Try_, M, V: TGenome; u, Wide, d, Rank: double;
  Up: array[0..PAIRS - 1] of double;
begin
  FillChar(M, SizeOf(M), 0); FillChar(V, SizeOf(V), 0);
  for gen := 1 to Generations do
  begin
    u := gen / Generations; if not Young then u := 0.5 + 0.5 * u; Wide := 0.07 + 0.05 * Sqr(1 - u);        // it gets calmer with age
    for n := 0 to NIGHTS - 1 do Look[n] := YouLook();
    for p := 0 to PAIRS - 1 do
    begin
      for i := 0 to WEIGHTS - 1 do E[p][i] := RandG(0, 1);
      for q := 0 to 1 do
      begin
        for i := 0 to WEIGHTS - 1 do Try_[i] := G[i] + (1 - 2 * q) * Wide * E[p][i];
        Load(Try_); Pay[2 * p + q] := 0; for n := 0 to NIGHTS - 1 do begin Live(Look[n], Fine); Pay[2 * p + q] := Pay[2 * p + q] + Biscuits; end;
      end;
    end;
    for p := 0 to PAIRS - 1 do                   // only the order of the tries counts
    begin
      Rank := 0; for n := 0 to 2 * PAIRS - 1 do Rank := Rank + Sign(Pay[2 * p] - Pay[n]) - Sign(Pay[2 * p + 1] - Pay[n]); Up[p] := Rank / (4 * PAIRS * PAIRS);
    end;
    for i := 0 to WEIGHTS - 1 do                 // a step of Adam
    begin
      d := 0; for p := 0 to PAIRS - 1 do d := d + Up[p] * E[p][i];
      M[i] := 0.9 * M[i] + 0.1 * d; V[i] := 0.99 * V[i] + 0.01 * d * d;
      G[i] := G[i] + 0.05 * (1 - 0.8 * u) * (M[i] / (1 - Power(0.9, gen))) / (Sqrt(V[i] / (1 - Power(0.99, gen))) + 1e-8);
    end;
  end;
end;

procedure Report(const Name: string; const G: TGenome; Fine: double);
var k: integer; Pay, At: double;
begin
  Load(G); Caught := 0; Home := 0; Pay := 0; At := 0;
  for k := 1 to TESTED do begin Live(YouLook(), Fine); Pay := Pay + Biscuits / TESTED; Inc(Caught, Ord(Party[Length(Party)] <> '.')); end;
  for k := 1 to LONG do begin Live(LONGEST * STEP, Fine); if Back > 0 then begin Inc(Home); At := At + Back; end; end;
  Earned := Pay; HomeAt := At / Max(1, Home); Write(Format('%-14s %4.0f ', [Name, Fine])); if Home > 0 then Write(Format('%9.1f s', [HomeAt])) else Write('      never');
  WriteLn(Format(' %8.1f %% %9.2f', [100 * Caught / TESTED, Pay]));
end;

// The sheep of the latest report for the page, with its network
function JsonSheep(Fine: double): string;
begin
  Result := Format('{"fine":%.0f,"caught":%d,"home":%d,"back":%s,"net":%s}', [Fine, Caught, Home, JsonNumber(HomeAt, 2), JsonNet(Net)]);
end;

var Flock: string = '';                          // the daughters for the page
  Mum: TGenome; Girl: array[0..High(FINES)] of TGenome; k, i: integer; Start: QWord;
const NAMES: array[0..2] of string = ('a coward', 'in between', 'a brave one');
begin
  DefaultFormatSettings.DecimalSeparator := '.'; RandSeed := StrToIntDef(ParamStr(1), 1); Start := GetTickCount64();
  Net := TNNet.Create(); Net.AddLayer([TNNetInput.Create(1, 1, 2 + UNITS), TNNetFullConnect.Create(UNITS), TNNetFullConnectLinear.Create(1)]);
  Think := TNNetFullConnect(Net.Layers[1]); Wish := TNNetFullConnect(Net.Layers[2]); Seen := TNNetVolume.Create(1, 1, 2 + UNITS);
  for i := 0 to High(Blur) do Blur[i] := RandG(0, 1);
  WriteLn(WEIGHTS, ' weights'); WriteLn('sheep          fine   back at    caught   biscuits');
  repeat                                         // some learn nothing: they stay at the party for good, or never go. Then another one is the mother.
    for i := 0 to WEIGHTS - 1 do Mum[i] := RandG(0, 0.1);                          // untaught: every unit remembers itself, more or less, and the wish says "party"
    for k := 0 to UNITS - 1 do begin Mum[k * (UNITS + 3) + 2 + k] := Mum[k * (UNITS + 3) + 2 + k] + 1; Mum[k * (UNITS + 3)] := RandG(0, 1); end; Mum[WEIGHTS - 1] := 0.4;
    Report('untaught', Mum, MOTHER); RaiseSheep(Mum, MOTHER, YOUTH, true); Report('the mother', Mum, MOTHER);
  until Earned > 1;
  for k := 0 to High(FINES) do begin Girl[k] := Mum; RaiseSheep(Girl[k], FINES[k], GROWING, false); Report(NAMES[k], Girl[k], FINES[k]); AddItem(Flock, JsonSheep(FINES[k])); end;
  WriteLn; WriteLn('One night. You open your eyes after 11 seconds. (. in its place, - on the way, # at the party; five signs are a second)');
  for k := 0 to High(FINES) do begin Load(Girl[k]); Live(11, FINES[k]); WriteLn(Format('%-14s ', [NAMES[k]]), Party); end;
  WriteLn(Format('%.0f s', [(GetTickCount64() - Start) / 1000])); Seen.Free; Net.Free;
  SavePage('SheepWithoutAClock.html', PageText('Sheep without a clock', 'sheepView', Format('{"step":%s,"way":%d,"longest":%d,"units":%d,"noise":%s,"wished":%d,"usual":%s,"tested":%d,"long":%d,"practised":%d,"sheep":[%s]}',
    [JsonNumber(STEP, 2), WAY, LONGEST, UNITS, JsonNumber(NOISE, 2), WISHED, JsonNumber(USUAL, 2), TESTED, LONG, (YOUTH + GROWING) * 2 * PAIRS * NIGHTS, Flock]), 'exampleNet'));
  Write('Press ENTER to quit'); ReadLn;
end.
