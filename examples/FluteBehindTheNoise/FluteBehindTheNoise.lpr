program FluteBehindTheNoise;
(*
FluteBehindTheNoise: a flute stops for 0.2 s in the middle of a note. If the hole is silent, everyone hears it. If a noise covers it that is loud
enough to hide the flute, the note seems to go on: people hear it (the auditory continuity illusion), and so does this network. Nobody told it to:
it learned to say which note a flute plays while noises come and go that have nothing to do with it.

The world is sound: a flute that starts, stops, glides and jumps at random, and bursts of noise of any colour and loudness. TNNetForwardSTFT turns it
into 32 loudnesses, 50 times a second. The network sees 0.6 s of them, some way into the future of the asked moment, and answers with one softmax: silent, or one of 30 notes.

Usage: FluteBehindTheNoise [SEED [STEPS]]      (1 and 6000)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, neuralthread, neuralaudio;

const
  RATE = 16000; HOP = 320;                       // samples a second; 20 ms from one moment to the next
  BANDS = 32; LOWEST = 300; HIGHEST = 6000;      // Hz: the bands stand evenly on the scale of the notes
  BEFORE = 19; MOMENTS = 30;                     // it hears 0.38 s of what was and 0.2 s of what follows
  LOW = 64; NOTES = 30;                          // answers: 0 it is silent, 1 to 30 it plays this note (MIDI LOW and up)
  PIECE = 20 * RATE; LONG = PIECE div HOP;       // one piece of the world: 20 s
  POOL = 64; BATCH = 256; RENEW = 4;             // pieces to practise on; questions in a step; every so many steps each thread makes a new piece
  LEARNING = 0.001;                              // of Adam, falling to a hundredth
  HOLE = 0.2; OVER = 0.02; TRIALS = 200;         // s: the hole in the test, and how far the noise reaches over it on both sides; holes of each kind

type
  TPiece = record Heard: TNNetVolume; Truth: array of integer; end;           // moments x 1 x BANDS; and what the flute really does
  TKind = (kNothing, kNoise, kOwnBandCut, kNoHole, kNoFlute);
  TEar = class                                   // one for each thread: makes sounds and listens to them
    Spectrum: TNNetForwardSTFT; Re, Im, Wave: TNNetVolume; Dice: longword;
    constructor Create(Seed: longword);
    destructor Destroy(); override;
    function Roll(A, B: double): double;         // evenly between A and B
    function Bell(): double;                     // a normal random number
    procedure Listen(var P: TPiece);
    procedure Burst(From, Count: integer; Power: double);
    procedure NewPiece(var P: TPiece);
    procedure NewHole(Kind: TKind; Level: double; var P: TPiece; out Note: double);
  end;
  TTraining = class
    Net: TNNet; Copies: array of TNNet; Ears: array of TEar; Threads: TNeuralThreadList; Pieces: array[0..POOL - 1] of TPiece; Turn: integer;
    constructor Create(Seed: integer);
    destructor Destroy(); override;
    procedure Fresh(Index, ThreadNum: integer);
    procedure Lesson(Index, ThreadNum: integer);
    procedure Step(LearningRate: double);
  end;

var SineTable: array[0..4095] of single; BellTable: array[0..65535] of single;

function Sine(Turns: double): double; inline; begin Result := SineTable[Trunc(4096 * Turns) and 4095]; end;
function dB(X: double): double; inline; begin Result := Power(10, X / 20); end;
function Hertz(Midi: double): double; inline; begin Result := 440 * Power(2, (Midi - 69) / 12); end;
function EarBand(F: double): double; begin Result := 24.7 * (4.37 * F / 1000 + 1); end;            // Hz: how wide one band of the human ear is at F

// ---- the world ----------------------------------------------------------------------------------------------------

constructor TEar.Create(Seed: longword);
begin
  inherited Create(); Spectrum := TNNetForwardSTFT.Create(512, HOP); Dice := Seed * 2654435761 + 12345;
  Re := TNNetVolume.Create(1, 1, 1); Im := TNNetVolume.Create(1, 1, 1); Wave := TNNetVolume.Create(PIECE, 1, 1);
end;

destructor TEar.Destroy();
begin
  Spectrum.Free; Re.Free; Im.Free; Wave.Free; inherited Destroy();
end;

function TEar.Roll(A, B: double): double;
begin
  Dice := Dice xor (Dice shl 13); Dice := Dice xor (Dice shr 17); Dice := Dice xor (Dice shl 5); Result := A + (B - A) * (Dice / 4294967296.0);
end;

function TEar.Bell(): double;
begin
  Roll(0, 1); Result := BellTable[(Dice shr 8) and 65535];
end;

procedure TEar.Listen(var P: TPiece);            // the power in each band, in dB; the bands are triangles, half over their neighbours
var t, b, k, n: integer; X, Strength: double; Band: array[5..256] of integer; Share: array[5..256] of double; S: array[-1..BANDS] of double;
begin
  for k := 5 to 256 do begin X := BANDS * Ln(k * RATE / 512 / LOWEST) / Ln(HIGHEST / LOWEST) - 0.5; Band[k] := EnsureRange(Floor(X), -2, BANDS); Share[k] := X - Floor(X); end;
  Spectrum.Transform(Wave, Re, Im); n := Wave.Size div HOP; if P.Heard = nil then P.Heard := TNNetVolume.Create(n, 1, BANDS) else P.Heard.ReSize(n, 1, BANDS);
  for t := 0 to n - 1 do
  begin
    for b := -1 to BANDS do S[b] := 1e-3;
    for k := 5 to 256 do if (Band[k] > -2) and (Band[k] < BANDS) then
    begin
      Strength := Sqr(Re[t, 0, k]) + Sqr(Im[t, 0, k]); S[Band[k]] := S[Band[k]] + (1 - Share[k]) * Strength; S[Band[k] + 1] := S[Band[k] + 1] + Share[k] * Strength;
    end;
    for b := 0 to BANDS - 1 do P.Heard[t, 0, b] := 0.5 * Log10(S[b]);
  end;
end;

// Adds a noise of one to three bands, narrow or wide, anywhere. Power: of all of it, on average
procedure TEar.Burst(From, Count: integer; Power: double);
var i, k, q: integer; X, Y, W, Alpha, Sharp, G, A1, A2: double; Z: array[0..1, 0..3] of double; N: array of double;
begin
  SetLength(N, Count); for i := 0 to Count - 1 do N[i] := 0;
  for k := 1 to 1 + Trunc(Roll(0, 3)) do
  begin
    Sharp := Exp(Roll(Ln(0.3), Ln(8))); W := 2 * Pi * Exp(Roll(Ln(250), Ln(6500))) / RATE; Alpha := Sin(W) / (2 * Sharp); A1 := 2 * Cos(W) / (1 + Alpha); A2 := (1 - Alpha) / (1 + Alpha); Alpha := Alpha / (1 + Alpha); FillChar(Z, SizeOf(Z), 0);
    for i := -400 to Count - 1 do                // two band passes, one after the other
    begin
      X := Bell() * Sqrt(Sharp);
      for q := 0 to 1 do begin Y := Alpha * (X - Z[q, 1]) + A1 * Z[q, 2] - A2 * Z[q, 3]; Z[q, 1] := Z[q, 0]; Z[q, 0] := X; Z[q, 3] := Z[q, 2]; Z[q, 2] := Y; X := Y; end;
      if i >= 0 then N[i] := N[i] + X;
    end;
  end;
  G := 1e-20; for i := 0 to Count - 1 do G := G + Sqr(N[i]) / Count; G := Sqrt(Power / G); Sharp := Roll(0.002, 0.03) * RATE;
  for i := 0 to Min(Count, Wave.Size - From) - 1 do Wave.FData[From + i] := Wave.FData[From + i] + G * N[i] * Min(1, Min(i + 1, Count - i) / Sharp);
end;

// 20 seconds: a flute that starts, stops, glides and jumps as it likes, and noises that know nothing of it
procedure TEar.NewPiece(var P: TPiece);
var i, h, Stop, Next, GlideEnd: integer; Note, Aim, Speed, Gate, Edge, Phase, Pitch, Loud, Floor, T: double; A: array[1..5] of double; Sound: boolean;
begin
  Wave.ReSize(PIECE, 1, 1); SetLength(P.Truth, LONG); Loud := dB(Roll(-12, 12)); Floor := dB(Roll(-60, -35)); A[1] := 1; for h := 2 to 5 do A[h] := dB(Roll(-24, -4) - 4 * h);
  Phase := 0; Pitch := 0; Gate := 0; Note := Roll(LOW, LOW + NOTES - 1); Aim := Note; Speed := 1; Sound := true; Edge := 0.01; Stop := Round(Roll(0.1, 2) * RATE); Next := Round(Roll(0.1, 1) * RATE);
  for i := 0 to PIECE - 1 do
  begin
    if i >= Stop then
    begin
      Sound := not Sound; Edge := Roll(0.003, 0.05);
      if Sound then Stop := i + Round((0.10 - 1.1 * Ln(Roll(1e-6, 1))) * RATE) else Stop := i + Round(Exp(Roll(Ln(0.05), Ln(1.0))) * RATE);
      if Sound and (Roll(0, 1) < 0.5) then begin Aim := Roll(LOW, LOW + NOTES - 1); Note := Aim; Next := i + Round(Exp(Roll(Ln(0.2), Ln(3))) * RATE); end;     // else it goes on with the note it stopped in
    end;
    if Sound and (i >= Next) then                // the next note, reached by a jump or by a glide
    begin
      T := Aim; Aim := EnsureRange(Aim + Round(Roll(-7.49, 7.49)), LOW, LOW + NOTES - 1); GlideEnd := i + Round(Exp(Roll(Ln(0.01), Ln(0.5))) * RATE); Speed := Abs(Aim - T) / (GlideEnd - i) + 1e-6;
      Next := GlideEnd + Round(Exp(Roll(Ln(0.2), Ln(3))) * RATE);
    end;
    if Sound then Note := Note + EnsureRange(Aim - Note, -Speed, Speed);
    Gate := EnsureRange(Gate + (2 * Ord(Sound) - 1) / (Edge * RATE), 0, 1); T := 0;
    if Gate > 0 then begin if i and 15 = 0 then Pitch := Hertz(Note) / RATE; Phase := Frac(Phase + Pitch); for h := 1 to 5 do T := T + A[h] * Sine(h * Phase); end;
    Wave.FData[i] := Loud * (T * Gate * Gate * (3 - 2 * Gate) + Floor * Bell()); if i mod HOP = 0 then P.Truth[i div HOP] := IfThen(Gate > 0.5, 1 + EnsureRange(Round(Note) - LOW, 0, NOTES - 1), 0);
  end;
  i := Round(Roll(0, 1) * RATE);
  while i < PIECE do begin h := Round(Exp(Roll(Ln(0.05), Ln(0.7))) * RATE); Burst(i, h, 0.5 * Sqr(Loud * dB(Roll(-30, 30)))); i := i + Round((0.05 - 0.5 * Ln(Roll(1e-6, 1))) * RATE); end;
  Listen(P);
end;

// Two seconds with a hole round second 1, in the middle of a held note, and one noise over it: a sum of many tones, as strong in every octave.
// Level: dB of the noise against the flute, in the one band of the human ear in which the note lies
procedure TEar.NewHole(Kind: TKind; Level: double; var P: TPiece; out Note: double);
var i, h, Count: integer; F0, F, All, Kept, Phase, Pitch, Loud, T, G, A: double; N0, N1, T0, T1: double; Harm: array[1..5] of double; Noise: array of double; Near: boolean; At, Go: longword;
begin
  Wave.ReSize(2 * RATE, 1, 1); Note := Roll(LOW + 1, LOW + NOTES - 2); N0 := EnsureRange(Note + Roll(-7, 7), LOW, LOW + NOTES - 1); N1 := EnsureRange(Note + Roll(-7, 7), LOW, LOW + NOTES - 1); T0 := Roll(0.3, 0.6); T1 := Roll(1.4, 1.7);
  Loud := dB(Roll(-12, 12)); Phase := 0; Pitch := 0; Harm[1] := 1; for h := 2 to 5 do Harm[h] := dB(Roll(-24, -4) - 4 * h);
  for i := 0 to 2 * RATE - 1 do
  begin
    T := i / RATE; F := Note; if T < T0 then F := N0 else if T > T1 then F := N1; if i and 15 = 0 then Pitch := Hertz(F) / RATE; Phase := Frac(Phase + Pitch); A := 0; for h := 1 to 5 do A := A + Harm[h] * Sine(h * Phase);
    G := Ord(Kind <> kNoFlute); if not (Kind in [kNoHole, kNoFlute]) then G := EnsureRange((Abs(T - 1) - HOLE / 2) / 0.005, 0, 1); Wave.FData[i] := Loud * (A * G + 0.003 * Bell());
  end;
  if Kind <> kNothing then
  begin
    F0 := Hertz(Note); Count := Round((HOLE + 2 * OVER) * RATE); SetLength(Noise, Count); for i := 0 to Count - 1 do Noise[i] := 0; All := 0; Kept := 0; F := 400;
    while F < 5000 do
    begin
      A := 0.5 * Sqr(dB(Level)) * (F0 / F) * 16 / EarBand(F0); All := All + A; Near := false; if Kind = kOwnBandCut then for h := 1 to 5 do Near := Near or (Abs(F - h * F0) < 1.5 * EarBand(h * F0));
      if not Near then begin Kept := Kept + A; A := Sqrt(2 * A); Roll(0, 1); At := Dice; Go := Trunc((F + Roll(-8, 8)) / RATE * 4294967296.0); for i := 0 to Count - 1 do begin Noise[i] := Noise[i] + A * SineTable[At shr 20]; At := At + Go; end; end;
      F := F + 16;
    end;
    for i := 0 to Count - 1 do begin h := RATE - Count div 2 + i; Wave.FData[h] := Wave.FData[h] + Loud * Sqrt(All / Kept) * Noise[i] * Min(1, Min(i, Count - 1 - i) / (0.005 * RATE)); end;      // without its own band as loud as with it
  end;
  Listen(P);
end;

// ---- the network --------------------------------------------------------------------------------------------------

function NewNet(): TNNet;
begin
  Result := TNNet.Create(); Result.AddLayer([TNNetInput.Create(MOMENTS, 1, BANDS), TNNetFullConnectReLU.Create(100), TNNetFullConnectReLU.Create(100), TNNetFullConnectLinear.Create(NOTES + 1), TNNetSoftMax.Create(1)]);
  Result.SetBatchUpdate(true); Result.SetL2Decay(0);
end;

procedure Ask(Net: TNNet; const P: TPiece; Moment: integer);
var Q: TNNetVolume;
begin
  Q := TNNetVolume.Create(MOMENTS, 1, BANDS); Move(P.Heard.FData[(Moment - BEFORE) * BANDS], Q.FData[0], Q.Size * SizeOf(single)); Net.Compute(Q); Q.Free;
end;

function GoesOn(Net: TNNet; const P: TPiece; Moment: integer; Note: double): double;             // how sure it is that the flute plays this note now, a semitone more or less
var k: integer;
begin
  Ask(Net, P, Moment); Result := 0; for k := 1 to NOTES do if Abs(LOW + k - 1 - Round(Note)) <= 1 then Result := Result + Net.GetLastLayer().Output.FData[k];
end;

constructor TTraining.Create(Seed: integer);
var k: integer;
begin
  inherited Create(); RandSeed := Seed; Net := NewNet(); for k := 1 to 3 do Net.Layers[k].InitAdam(0.9, 0.999, 1e-8); Threads := TNeuralThreadList.Create(NeuralDefaultThreadCount()); SetLength(Copies, Threads.Count); SetLength(Ears, Threads.Count);
  for k := 0 to High(Copies) do begin Copies[k] := NewNet(); Ears[k] := TEar.Create(1000 * Seed + k + 1); end; Turn := -1; Threads.StartProc(@Fresh); Turn := 0;
end;

destructor TTraining.Destroy();
var k: integer;
begin
  for k := 0 to High(Copies) do begin Copies[k].Free; Ears[k].Free; end; for k := 0 to POOL - 1 do Pieces[k].Heard.Free; Threads.Free; Net.Free; inherited Destroy();
end;

procedure TTraining.Fresh(Index, ThreadNum: integer);        // at first all pieces, later one for each thread
var k: integer;
begin
  if Turn >= 0 then begin Ears[Index].NewPiece(Pieces[(Turn div RENEW * ThreadNum + Index) mod POOL]); Exit; end;
  k := Index; while k < POOL do begin Ears[Index].NewPiece(Pieces[k]); Inc(k, ThreadNum); end;
end;

procedure TTraining.Lesson(Index, ThreadNum: integer);
var n, p, t: integer; Wrong: TNNetVolume;
begin
  Wrong := TNNetVolume.Create(NOTES + 1, 1, 1); n := Index;
  while n < BATCH do
  begin
    p := Trunc(Ears[Index].Roll(0, POOL)); t := BEFORE + Trunc(Ears[Index].Roll(0, LONG - MOMENTS)); Ask(Copies[Index], Pieces[p], t);
    Wrong.Copy(Copies[Index].GetLastLayer().Output); t := Pieces[p].Truth[t]; Wrong.FData[t] := Wrong.FData[t] - 1; Wrong.Mul(1 / BATCH); Copies[Index].BackpropagateFromOutputError(Wrong); Inc(n, ThreadNum);
  end;
  Wrong.Free;
end;

procedure TTraining.Step(LearningRate: double);
var k: integer;
begin
  if Turn mod RENEW = 0 then Threads.StartProc(@Fresh); Inc(Turn); Net.SetLearningRate(LearningRate, 0.9); Net.ClearDeltas(); Net.ClearTime();
  for k := 0 to High(Copies) do begin Copies[k].CopyWeights(Net); Copies[k].SetLearningRate(1, 0.9); Copies[k].ClearDeltas(); end;
  Threads.StartProc(@Lesson); for k := 0 to High(Copies) do Net.SumDeltas(Copies[k]); Net.CalcAdamDelta(); Net.UpdateWeightsAdam();
end;

// ---- the test -----------------------------------------------------------------------------------------------------

procedure Test(const Name: string; Net: TNNet; Kind: TKind; Level: double);
var Ear: TEar; P: TPiece; k, Yes, Any: integer; Note: double;
begin
  Ear := TEar.Create(99); P.Heard := nil; Yes := 0; Any := 0;
  for k := 1 to TRIALS do begin Ear.NewHole(Kind, Level, P, Note); Inc(Yes, Ord(GoesOn(Net, P, RATE div HOP, Note) > 0.5)); Inc(Any, Ord(Net.GetLastLayer().Output.FData[0] < 0.5)); end;
  WriteLn(Name:46, 100 * Yes / TRIALS:12:1, ' %', 100 * Any / TRIALS:14:1, ' %'); P.Heard.Free; Ear.Free;
end;

procedure Show(Net: TNNet; Level: double);       // one hole, moment by moment
var Ear: TEar; P: TPiece; t: integer; Note, S: double; Flute, Noise, Says: string;
begin
  Ear := TEar.Create(5); P.Heard := nil; Ear.NewHole(kNoise, Level, P, Note); Flute := ''; Noise := ''; Says := '';
  for t := 32 to 68 do
  begin
    S := Abs(t * HOP / RATE - 1); if S > HOLE / 2 then Flute := Flute + '=' else Flute := Flute + ' '; if S <= HOLE / 2 + OVER then Noise := Noise + '#' else Noise := Noise + ' ';
    if GoesOn(Net, P, t, Note) > 0.5 then Says := Says + '=' else Says := Says + ' ';
  end;
  WriteLn(#10'noise, ', Level:0:0, ' dB        ', Noise, #10'the flute            ', Flute, #10'the network hears    ', Says); P.Heard.Free; Ear.Free;
end;

procedure Run(Seed, Steps: integer);
var Training: TTraining; s, k: integer; T0: QWord;
begin
  Training := TTraining.Create(Seed); T0 := GetTickCount64(); for s := 0 to Steps - 1 do Training.Step(LEARNING * Min(1, (s + 1) / 100) * (0.01 + 0.495 * (1 + Cos(Pi * s / Steps))));
  WriteLn(Format('%d weights practised on %d questions in %d s'#10, [Training.Net.CountWeights(), Steps * BATCH, (GetTickCount64() - T0) div 1000]), 'What the network says in the middle of a hole of 0.2 s'#10, '':46, ' this note goes on   any note plays');
  Test('silence in the hole', Training.Net, kNothing, 0);
  for k := -4 to 3 do Test(Format('noise, %d dB against the flute', [5 * k]), Training.Net, kNoise, 5 * k);
  Test('as loud, but not where the flute sounds', Training.Net, kOwnBandCut, 15); Test('noise, 15 dB, and the note really goes on', Training.Net, kNoHole, 15); Test('noise, 15 dB, and no flute at all', Training.Net, kNoFlute, 15);
  Show(Training.Net, -20); Show(Training.Net, 15); Training.Free;
end;

var i: integer;
begin
  DefaultFormatSettings.DecimalSeparator := '.'; RandSeed := 1; for i := 0 to 65535 do BellTable[i] := RandG(0, 1); for i := 0 to 4095 do SineTable[i] := Sin(2 * Pi * i / 4096);
  Run(StrToIntDef(ParamStr(1), 1), StrToIntDef(ParamStr(2), 6000));
end.
