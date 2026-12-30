program OneFrogStops;
(*
OneFrogStops: 24 frogs sing round a sleeping heron. A network adds a little to every song, so that all of them together are almost
silent in his ear, and only there. When one frog stops, the ear hears what he leaves behind: his own croak, upside down.

This is active noise control. The network is two linear convolutions over time (TNNetConv1DLinear), and nobody shows it a solution:
the songs run through the air to microphones round the head, and what is heard there is the error. It goes back the same way by hand
and enters the network with BackpropagateFromOutputError.

Usage: OneFrogStops [SEED [STEPS]]      (1 and 2500)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, neuralnetwork, neuralvolume, neuralthread;

const
  FROGS = 24; HZ = 2500; SOUND = 343.0;          // points of sound a second; m/s
  WATER = 0.9;                                   // the pond mirrors this part of every sound
  EAR = 0.5; HEAD = 0.07;                        // m: the ear is so high above the water, and the head is a ball of this radius
  AIR = 32; REACH = 5;                           // the longest way is 4.4 m; a delay between two points is a sinc of 2 x 5 points
  CHANNELS = 12; TAPS1 = 49; TAPS2 = 33;         // songs to channels, and back to songs: 20 and 13 ms wide
  EDGE = TAPS1 div 2 + TAPS2 div 2;              // points that the layers use up on each side
  PIECE = 512; HEARD = PIECE - 2 * EDGE - AIR + 1;         // points of song in a lesson, and points heard of it
  MICS = 12; PLACES = 200;                       // microphones in a lesson, out of so many random places in the head
  DETAIL = 3;                                    // the differences between the microphones count more than what all of them hear
  MODEST = 0.004;                                // changing the songs costs a little too
  BATCH = 8; POOL = 60 * HZ; RATE = 0.001;

type
  TWay = array[0..AIR * FROGS - 1] of single;    // from all frogs to one place, as the weights of a convolution
  TPractice = class
    Net: TNNet; Copies: array of TNNet; Threads: TNeuralThreadList; Songs: TNNetVolume;
    Start: array[0..BATCH - 1] of integer; Mic: array[0..BATCH - 1, 0..MICS - 1] of integer;
    constructor Create();
    destructor Destroy(); override;
    procedure Lesson(Index, ThreadNum: integer);
    procedure Step(LearningRate: double);
  end;

var
  Spot: array[0..PLACES - 1] of TWay;

// ---- the pond -----------------------------------------------------------------------------------------------------

// Two rings of frogs, 10 cm above the water. Every way is a delay and a loss: straight, and over the water
function Way(X, Y, Z: double): TWay;
var i, k, n: integer; A, R, D, U, W: double;
begin
  FillChar(Result, SizeOf(Result), 0);
  for i := 0 to FROGS - 1 do for k := 0 to 1 do
  begin
    A := 2 * Pi * i / FROGS; R := IfThen(Odd(i), 1.7, 1.1);
    D := Sqrt(Sqr(X - R * Cos(A)) + Sqr(Y - R * Sin(A)) + Sqr(Z - IfThen(k = 0, 0.1, -0.1))) / SOUND * HZ;
    for n := Max(0, Floor(D) - REACH + 1) to Min(AIR - 1, Floor(D) + REACH) do
    begin
      U := n - D; W := Sqr(Cos(Pi * U / (2 * REACH + 1))); if Abs(U) > 1e-9 then W := W * Sin(Pi * U) / (Pi * U);
      Result[(AIR - 1 - n) * FROGS + i] := Result[(AIR - 1 - n) * FROGS + i] + IfThen(k = 0, 1, WATER) * W * HZ / SOUND / Max(D, 0.3);
    end;
  end;
end;

function InHead(): TWay;
var X, Y, Z: double;
begin
  repeat X := 2 * Random - 1; Y := 2 * Random - 1; Z := 2 * Random - 1; until X * X + Y * Y + Z * Z <= 1;
  Result := Way(HEAD * X, HEAD * Y, EAR + HEAD * Z);
end;

// Croaks at random between random pauses: tones of 200 to 900 Hz that slide a little, in pulses
function RandomSongs(Points: integer): TNNetVolume;
var i, n, At, Long: integer; T, Tone, Slide, Pulse, Depth, Phase: double;
begin
  Result := TNNetVolume.Create(Points, 1, FROGS); Result.Fill(0);
  for i := 0 to FROGS - 1 do
  begin
    At := Random(500);
    while At < Points do
    begin
      Long := 100 + Random(900); Tone := 200 + 700 * Random; Slide := 0.2 * (Random - 0.5); Pulse := 12 + 60 * Random; Depth := Random; Phase := 2 * Pi * Random;
      for n := 0 to Min(Long, Points - At) - 1 do
      begin
        T := n / HZ;
        Result.FData[(At + n) * FROGS + i] := Min(1, Min(n, Long - n) / 25) * (1 - Depth * Sqr(Cos(Pi * Pulse * T))) * Sin(Phase + 2 * Pi * Tone * T * (1 + Slide * n / Long));
      end;
      At := At + Long + Random(700);
    end;
  end;
end;

// The mean power that is heard at a place
function Power(const Place: TWay; Songs: TNNetVolume): double;
var t, n: integer;
begin
  Result := 0; n := Songs.SizeX - AIR - 2 * EDGE;
  for t := EDGE to EDGE + n - 1 do Result := Result + Sqr(TNNetVolume.DotProduct(@Place, Songs.GetRawPtr(t * FROGS), AIR * FROGS)) / n;
end;

// ---- the network --------------------------------------------------------------------------------------------------

function NewNet(Points: integer): TNNet;
begin
  Result := TNNet.Create();
  Result.AddLayer([TNNetInput.Create(Points, 1, FROGS), TNNetConv1DLinear.Create(CHANNELS, TAPS1, 0, 1, 1, 1), TNNetConv1DLinear.Create(FROGS, TAPS2, 0, 1, 1, 1)]);
  Result.Layers[2].MulWeights(0.1);              // at first it adds next to nothing
  Result.SetBatchUpdate(true); Result.SetL2Decay(0);
end;

// What the network adds to all the songs, from the first point to the last
function Additions(Net: TNNet; Songs: TNNetVolume): TNNetVolume;
var Long: TNNet; Wide: TNNetVolume;
begin
  Long := NewNet(Songs.SizeX + 2 * EDGE); Long.CopyWeights(Net); Wide := TNNetVolume.Create(Songs.SizeX + 2 * EDGE, 1, FROGS); Wide.Fill(0);
  Move(Songs.FData[0], Wide.FData[EDGE * FROGS], Songs.Size * SizeOf(single)); Long.Compute(Wide);
  Result := TNNetVolume.Create(Long.GetLastLayer().Output); Wide.Free; Long.Free;
end;

constructor TPractice.Create();
var k: integer;
begin
  inherited Create();
  Net := NewNet(PIECE); for k := 1 to 2 do Net.Layers[k].InitAdam(0.9, 0.999, 1e-12);
  Threads := TNeuralThreadList.Create(NeuralDefaultThreadCount()); SetLength(Copies, Threads.Count);
  for k := 0 to High(Copies) do begin Copies[k] := NewNet(PIECE); Copies[k].SetLearningRate(1, 0.9); end;
  Songs := RandomSongs(POOL);
end;

destructor TPractice.Destroy();
var k: integer;
begin
  for k := 0 to High(Copies) do Copies[k].Free;
  Songs.Free; Threads.Free; Net.Free;
  inherited Destroy();
end;

procedure TPractice.Lesson(Index, ThreadNum: integer);
var b, m, t: integer; Planned, Sung, Wrong: TNNetVolume; P: single;
begin
  b := Index; Planned := TNNetVolume.Create(PIECE, 1, FROGS); Wrong := TNNetVolume.Create(PIECE - 2 * EDGE, 1, FROGS);
  while b < BATCH do
  begin
    Move(Songs.FData[Start[b] * FROGS], Planned.FData[0], Planned.Size * SizeOf(single));
    Copies[Index].Compute(Planned); Sung := Copies[Index].GetLastLayer().Output;
    Wrong.Copy(Sung); Wrong.Mul(MODEST * HEARD * MICS / Wrong.SizeX);
    TNNetVolume.MulAdd(Sung.GetRawPtr(0), Planned.GetRawPtr(EDGE * FROGS), 1, Sung.Size);
    for m := 0 to MICS - 1 do for t := 0 to HEARD - 1 do
    begin
      P := TNNetVolume.DotProduct(@Spot[Mic[b, m]], Sung.GetRawPtr(t * FROGS), AIR * FROGS);        // what this microphone hears,
      TNNetVolume.MulAdd(Wrong.GetRawPtr(t * FROGS), @Spot[Mic[b, m]], P, AIR * FROGS);             // and the same way back
    end;
    Copies[Index].BackpropagateFromOutputError(Wrong); Inc(b, ThreadNum);
  end;
  Planned.Free; Wrong.Free;
end;

procedure TPractice.Step(LearningRate: double);
var k, m: integer;
begin
  for k := 0 to BATCH - 1 do begin Start[k] := Random(POOL - PIECE); for m := 0 to MICS - 1 do Mic[k, m] := Random(PLACES); end;
  Net.SetLearningRate(LearningRate, 0.9); Net.ClearDeltas(); Net.ClearTime();
  for k := 0 to High(Copies) do begin Copies[k].CopyWeights(Net); Copies[k].ClearDeltas(); end;     // their learning rate stays 1, so that Adam sees plain slopes
  Threads.StartProc(@Lesson);
  for k := 0 to High(Copies) do Net.SumDeltas(Copies[k]);
  Net.CalcAdamDelta(); Net.UpdateWeightsAdam();
end;

// ---- the test -----------------------------------------------------------------------------------------------------

function dB(Ratio: double): double;
begin
  Result := 10 * Log10(Max(Ratio, 1e-12));
end;

// How much quieter it gets round the head, in the middle of the frogs
procedure ShowMap(Planned, Sung: TNNetVolume);
var x, y: integer; Q: double; Line: string; Place: TWay;
begin
  WriteLn(#10'The change of the loudness at the height of the ears, 1.2 m wide:  # at least 25 dB quieter  O 15  o 8  . 4');
  for y := -8 to 8 do
  begin
    Line := '  ';
    for x := -16 to 16 do begin Place := Way(x * 0.6 / 16, y * 0.6 / 8, EAR); Q := -dB(Power(Place, Sung) / Power(Place, Planned)); if Q >= 25 then Line := Line + '#' else if Q >= 15 then Line := Line + 'O' else if Q >= 8 then Line := Line + 'o' else if Q >= 4 then Line := Line + '.' else Line := Line + ' '; end;
    WriteLn(TrimRight(Line));
  end;
end;

// Every frog in turn falls silent while the others sing on. Counted while he should be croaking
procedure SilenceEach(const Name: string; Planned, Sung: TNNetVolume);
var Place: TWay; i, k, t, More: integer; All, Own, Wish, A, B, XY, XX, YY: double; Louder, Match: array[0..FROGS - 1] of double;
begin
  Place := Way(0, 0, EAR); More := 0;
  for i := 0 to FROGS - 1 do
  begin
    A := 0; B := 0; XY := 0; XX := 0; YY := 0;
    for t := EDGE to Planned.SizeX - AIR - EDGE do
    begin
      Own := 0; Wish := 0; for k := 0 to AIR - 1 do begin Own := Own + Place[k * FROGS + i] * Sung.FData[(t + k) * FROGS + i]; Wish := Wish + Place[k * FROGS + i] * Planned.FData[(t + k) * FROGS + i]; end;
      if Abs(Wish) < 0.1 then continue;
      All := TNNetVolume.DotProduct(@Place, Sung.GetRawPtr(t * FROGS), AIR * FROGS);
      A := A + Sqr(All); B := B + Sqr(All - Own); XY := XY - (All - Own) * Wish; XX := XX + Sqr(All - Own); YY := YY + Sqr(Wish);
    end;
    Louder[i] := dB(B / A); Match[i] := XY / Sqrt(XX * YY); if Louder[i] > 0 then Inc(More);
  end;
  WriteLn(Format('  %-10s it gets louder for %2d of %d frogs, by %5.1f to %5.1f dB; against his own missing song: correlation %.2f', [Name, More, FROGS, MinValue(Louder), MaxValue(Louder), Mean(Match)]));
end;

procedure Run(Seed, Steps: integer);
var Practice: TPractice; Planned, Added, Sung, Swapped: TNNetVolume; Before, After, Other: double; Place, Middle: TWay; k, n, t, i: integer; T0: QWord;
begin
  RandSeed := Seed; FillChar(Middle, SizeOf(Middle), 0);
  for k := 0 to PLACES - 1 do begin Spot[k] := InHead(); for n := 0 to High(TWay) do Middle[n] := Middle[n] + Spot[k][n] / PLACES; end;
  for k := 0 to PLACES - 1 do for n := 0 to High(TWay) do Spot[k][n] := Middle[n] + DETAIL * (Spot[k][n] - Middle[n]);
  Practice := TPractice.Create(); T0 := GetTickCount64();
  for k := 0 to Steps - 1 do Practice.Step(RATE * Min(1, (k + 1) / 50) * (0.01 + 0.495 * (1 + Cos(Pi * k / Steps))));
  WriteLn(Format('%d weights practised on %d pieces of song in %d s', [Practice.Net.CountWeights(), Steps * BATCH, (GetTickCount64() - T0) div 1000]));
  RandSeed := 20260000; Planned := RandomSongs(4 * HZ); Added := Additions(Practice.Net, Planned); Sung := TNNetVolume.Create(Planned); Sung.Add(Added);
  Swapped := TNNetVolume.Create(Planned); for t := 0 to Planned.SizeX - 1 do for i := 0 to FROGS - 1 do Swapped.FData[t * FROGS + i] := Swapped.FData[t * FROGS + i] + Added.FData[t * FROGS + (i + 7) mod FROGS];
  Before := 0; After := 0; Other := 0;
  for k := 1 to 24 do begin Place := InHead(); Before := Before + Power(Place, Planned); After := After + Power(Place, Sung); Other := Other + Power(Place, Swapped); end;
  WriteLn(Format(#10'New songs, new places in the head: %.1f dB. With the same additions on other frogs: %.1f dB', [dB(After / Before), dB(Other / Before)]));
  WriteLn(Format('What the frogs add has %.0f %% of the energy of their songs', [100 * Added.GetSumSqr() / Planned.GetSumSqr()]));
  ShowMap(Planned, Sung);
  WriteLn(#10'One frog stops, the others sing on. In the ear'); SilenceEach('tuned:', Planned, Sung); SilenceEach('not tuned:', Planned, Planned);
  Practice.Free; Planned.Free; Added.Free; Sung.Free; Swapped.Free;
end;

begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Run(StrToIntDef(ParamStr(1), 1), StrToIntDef(ParamStr(2), 2500));
end.
