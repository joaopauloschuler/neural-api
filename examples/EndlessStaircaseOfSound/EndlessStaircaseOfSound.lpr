program EndlessStaircaseOfSound;
(*
EndlessStaircaseOfSound: which of two sounds is higher? A small network learns it from pairs of ordinary notes; a second
one learns to give a single note one number, its height. Then both hear Shepard tones: twelve sounds, each a semitone above
the one before, and the thirteenth is the first one again.

An ordinary note: a fundamental and its harmonics with random strengths, decays, loudness and noise, 256 ms at 16 kHz.
What a network gets: the loudness (dB) in 144 narrow bands, two per semitone from 110 Hz up, minus their mean.
The networks are fully connected: nothing tells them which bands are neighbours, which are high or what an octave is.

Usage: EndlessStaircaseOfSound [SEED [UPDATES]]

Coded by Claude (AI). GPL v2 or later, like the library's examples.
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume;

const
  RATE = 16000; SAMPLES = 4096;
  BANDS = 144; LOWEST = 110.0;          // two bands per semitone, six octaves
  BATCH = 32; LEARN = 0.001;            // Adam; a tenth of the rate in the last quarter
  TESTS = 1000; STEPS = 12; HARMONICS = 40;

type
  TSound = array[0..SAMPLES - 1] of single;
  TBands = array[0..BANDS - 1] of single;
  TTimbre = record
    tilt, even, bump, bumpAt, decay, damp, level, noise: double;
    rough, phase: array[1..HARMONICS] of double;
  end;

var
  Kernel: array[0..BANDS - 1, 0..1] of TNNetVolume;
  Hiss: array[0..1048575] of single;    // white noise, to cut a piece from for each note

function Pick(a, b: double): double;
begin Result := a + (b - a) * Random; end;

procedure BuildBands();
var b, i, len: integer; f, w, q: double;
begin
  q := 1 / (Power(2, 1 / 12) - 1);      // a band is about a semitone wide
  for b := 0 to BANDS - 1 do
  begin
    f := LOWEST * Power(2, b / 24); len := Min(SAMPLES, Round(2 * q * RATE / f));
    Kernel[b, 0] := TNNetVolume.Create(len, 1, 1); Kernel[b, 1] := TNNetVolume.Create(len, 1, 1);
    for i := 0 to len - 1 do
    begin
      w := (1 - Cos(2 * Pi * (i + 0.5) / len)) / len;
      Kernel[b, 0].FData[i] := w * Cos(2 * Pi * f * i / RATE); Kernel[b, 1].FData[i] := w * Sin(2 * Pi * f * i / RATE);
    end;
  end;
end;

// The loudness of a sound in every band, in units of 20 dB, minus the mean: only the pattern counts.
procedure Listen(const S: TSound; out B: TBands);
var i, len, start: integer; re, im, mean: double;
begin
  mean := 0;
  for i := 0 to BANDS - 1 do
  begin
    len := Kernel[i, 0].Size; start := (SAMPLES - len) div 2;
    re := Kernel[i, 0].DotProduct(TNeuralFloatArrPtr(@S[start]), Kernel[i, 0].DataPtr, len); im := Kernel[i, 0].DotProduct(TNeuralFloatArrPtr(@S[start]), Kernel[i, 1].DataPtr, len);
    B[i] := Log10(Sqrt(re * re + im * im) + 1e-4); mean := mean + B[i] / BANDS;
  end;
  for i := 0 to BANDS - 1 do B[i] := B[i] - mean;
end;

procedure NewTimbre(out T: TTimbre);
var i: integer;
begin
  T.tilt := Pick(0.3, 2.2); T.even := 1; if Random(4) = 0 then T.even := Pick(0.05, 0.5);
  T.bump := Pick(0, 3); T.bumpAt := Pick(8, 12);        // a resonance, as an instrument's body has: log2 of its Hz
  T.decay := Pick(0.1, 1.5); T.damp := Pick(0, 1);      // seconds; how much sooner the high harmonics die away
  T.level := Power(10, Pick(-24, 0) / 20); T.noise := Power(10, Pick(-60, -25) / 20);
  for i := 1 to HARMONICS do begin T.rough[i] := Power(10, RandG(0, 5) / 20); T.phase[i] := Pick(0, 2 * Pi); end;
end;

// Pitch in semitones over 65.4 Hz (a C).
function Hertz(pitch: double): double;
begin Result := 65.406 * Power(2, pitch / 12); end;

// Adds a sine that dies away: each sample follows from the two before it.
procedure AddSine(P: PSingle; Count: integer; y1, y2, c1, c2: double);
var y: double;
begin
  while Count > 0 do begin P^ := P^ + y1; y := c1 * y1 - c2 * y2; y2 := y1; y1 := y; Inc(P); Dec(Count); end;
end;

procedure Play(pitch: double; const T: TTimbre; out S: TSound);
var n, i, from: integer; f, a, sum, w, fade: double;
begin
  FillChar(S, SizeOf(S), 0); sum := 0;
  for n := 1 to HARMONICS do
  begin
    f := Hertz(pitch) * n; if f > 7600 then Break;
    a := Power(n, -T.tilt) * T.rough[n] * (1 + T.bump * Exp(-Sqr((Log2(f) - T.bumpAt) / 0.5)));
    if n mod 2 = 0 then a := a * T.even;
    sum := sum + a * a; fade := Exp(-Power(n, T.damp) / (T.decay * RATE));
    w := 2 * Pi * f / RATE;
    AddSine(@S[0], Min(SAMPLES, Round(-14 / Ln(fade))), a * Sin(T.phase[n]), a * Sin(T.phase[n] - w) / fade, 2 * fade * Cos(w), fade * fade);
  end;
  sum := T.level * 0.3 / Sqrt(sum);
  from := Random(Length(Hiss) - SAMPLES);
  for i := 0 to SAMPLES - 1 do S[i] := sum * (S[i] + Hiss[from + i] * T.noise / 0.3);
end;

// A Shepard tone: partials one octave apart under a loudness bell that stands still. One step up moves every partial up by
// a semitone; twelve steps up, every partial stands where its neighbour stood.
procedure PlayStep(step: double; out S: TSound);
var i: integer; f, a: double;
begin
  FillChar(S, SizeOf(S), 0);
  for i := 0 to SAMPLES - 1 do S[i] := Hiss[i] * 1e-4;
  f := 261.6256 * Power(2, step / 12); while f > 2 * 20 do f := f / 2;
  while f < RATE / 2 do
  begin
    a := 0.1 * Exp(-0.5 * Sqr(Log2(f / 640) / 1.05));
    AddSine(@S[0], SAMPLES, 0, -a * Sin(2 * Pi * f / RATE), 2 * Cos(2 * Pi * f / RATE), 1);
    f := f * 2;
  end;
end;

function BuildNet(Inputs: integer): TNNet;
var i: integer;
begin
  Result := TNNet.Create();
  Result.AddLayer(TNNetInput.Create(Inputs, 1, 1));
  Result.AddLayer(TNNetFullConnectReLU.Create(192));
  Result.AddLayer(TNNetFullConnectReLU.Create(64));
  Result.AddLayer(TNNetFullConnectLinear.Create(1, 1, 1));
  Result.SetL2Decay(0); Result.SetBatchUpdate(True); Result.SetLearningRate(LEARN, 0);
  for i := 0 to Result.GetLastLayerIdx do Result.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

var
  Judge, Scale: TNNet; Two, One, Tgt: TNNetVolume;

// Above 0: the second sound is higher.
function Compare(const A, B: TBands): double;
var i: integer;
begin
  for i := 0 to BANDS - 1 do begin Two.FData[i] := A[i]; Two.FData[BANDS + i] := B[i]; end;
  Judge.Compute(Two); Result := Judge.GetLastLayer.Output.FData[0];
end;

// The height of one sound, in octaves around the middle of the range.
function Height(const A: TBands): double;
var i: integer;
begin
  for i := 0 to BANDS - 1 do One.FData[i] := A[i];
  Scale.Compute(One); Result := Scale.GetLastLayer.Output.FData[0];
end;

procedure NewPair(out P1, P2: double; out B1, B2: TBands);
var T: TTimbre; S: TSound; gap: double;
begin
  repeat
    P1 := Pick(0, 48); gap := 0.25 * Power(48, Random); if Random(2) = 0 then gap := -gap; P2 := P1 + gap;
  until (P2 >= 0) and (P2 <= 48);
  NewTimbre(T); Play(P1, T, S); Listen(S, B1);          // two notes of one instrument
  Play(P2, T, S); Listen(S, B2);
end;

// What the two networks say about each next sound in a row, and in the row played backwards.
procedure Report(const Name: string; const R: array of TBands);
var i: integer; up, back: string;
begin
  up := ''; back := '';
  for i := 0 to STEPS - 1 do
  begin
    if Compare(R[i], R[i + 1]) > 0 then up := up + ' up  ' else up := up + ' down';
    if Compare(R[STEPS - i], R[STEPS - i - 1]) > 0 then back := back + ' up  ' else back := back + ' down';
  end;
  WriteLn; WriteLn(Name);
  WriteLn('  the judge, step by step: ', up); WriteLn('  the judge, backwards:    ', back);
  Write('  the heights, in semitones: '); for i := 0 to STEPS do Write(12 * Height(R[i]) + 24:0:1, ' '); WriteLn;
end;

var
  Seed, Updates, u, b, i, w, rightA, rightB: integer; p1, p2, h1, h2, err: double; T0: TDateTime;
  B1, B2: TBands; Row: array[0..STEPS] of TBands; S, First: TSound; T: TTimbre;
begin
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1); Updates := StrToIntDef(ParamStr(2), 4000); BuildBands();
  RandSeed := 5000 + Seed; Judge := BuildNet(2 * BANDS); Scale := BuildNet(BANDS);
  Two := TNNetVolume.Create(2 * BANDS, 1, 1); One := TNNetVolume.Create(BANDS, 1, 1); Tgt := TNNetVolume.Create(1, 1, 1);
  RandSeed := 1000 + Seed; T0 := Now(); for i := 0 to High(Hiss) do Hiss[i] := RandG(0, 1);
  for u := 1 to Updates do
  begin
    if u = Updates * 3 div 4 then begin Judge.SetLearningRate(LEARN / 10, 0); Scale.SetLearningRate(LEARN / 10, 0); end;
    Judge.ClearDeltas(); Scale.ClearDeltas();
    for b := 1 to BATCH do
    begin
      NewPair(p1, p2, B1, B2);
      Compare(B1, B2); Tgt.FData[0] := Sign(p2 - p1); Judge.Backpropagate(Tgt);
      Height(B1); Tgt.FData[0] := (p1 - 24) / 12; Scale.Backpropagate(Tgt);
      Height(B2); Tgt.FData[0] := (p2 - 24) / 12; Scale.Backpropagate(Tgt);
    end;
    Judge.MulDeltas(1 / BATCH); Judge.CalcAdamDelta(); Judge.UpdateWeightsAdam();
    Scale.MulDeltas(0.5 / BATCH); Scale.CalcAdamDelta(); Scale.UpdateWeightsAdam();
  end;
  // new ordinary notes: how often each network names the higher one
  RandSeed := 777000; for i := 0 to High(Hiss) do Hiss[i] := RandG(0, 1);
  rightA := 0; rightB := 0; err := 0;
  for i := 1 to TESTS do
  begin
    NewPair(p1, p2, B1, B2); h1 := Height(B1); h2 := Height(B2); err := err + (Abs(12 * h1 + 24 - p1) + Abs(12 * h2 + 24 - p2)) / 2 / TESTS;
    if (Compare(B1, B2) > 0) = (p2 > p1) then Inc(rightA);
    if (h2 > h1) = (p2 > p1) then Inc(rightB);
  end;
  WriteLn('Seed ', Seed, ', ', Updates * BATCH, ' pairs of ordinary notes, ', (Now() - T0) * 86400:0:0, ' s.');
  WriteLn('New pairs of ordinary notes, the higher one named: the judge ', rightA, ', the heights ', rightB, ' of ', TESTS, '. Heights are off by ', err:0:2, ' semitones.');
  RandSeed := 42; NewTimbre(T); T.level := 0.5;
  for i := 0 to STEPS do begin Play(18 + i, T, S); Listen(S, Row[i]); end;
  Report('An ordinary scale: thirteen notes of one instrument, a semitone apart', Row);
  w := 0;
  for i := 0 to STEPS do
  begin
    PlayStep(i, S); Listen(S, Row[i]); if i = 0 then First := S;
    if i = STEPS then for b := 0 to SAMPLES - 1 do if Round(32767 * S[b]) <> Round(32767 * First[b]) then Inc(w);
  end;
  Report('The staircase: twelve Shepard tones, and the first one again', Row);
  WriteLn('  samples (16 bits) of the thirteenth sound that differ from the first: ', w);
end.
