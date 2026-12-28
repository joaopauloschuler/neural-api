unit whistledspeech;
(*
Sine-wave speech: three pure whistles that follow the three lowest resonances (formants) of a voice. A small network listens to
the voice, 32 ms at a time, and tells each whistle how high and how loud. It learns from artificial voice sounds only, for which
the right answer is known. ThreeBirdsOneSentence.lpr trains it and lets it whistle a sentence.

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.
*)
{$mode objfpc}{$H+}
interface
uses SysUtils, Math, neuralnetwork, neuralvolume, neuralaudio;

const
  WHISTLES = 3;
  RATE_IN = 16000;                               // samples per second of the voice
  FRAME = 512;                                   // samples that the network hears at once: 32 ms
  BINS = 256;                                    // it gets their loudness in so many bands of 31.25 Hz
  HOP = 80;                                      // it listens every 5 ms
  RATE_OUT = 48000;                              // samples per second of the whistles

  HIDDEN1 = 192; HIDDEN2 = 96;
  BATCH = 128; BATCHES = 20000;
  RATE = 0.003;                                  // Adam, falling to 1 % along a cosine
  RISE_DB = 40;                                  // bands ten times as high get so much more: a voice is faint up there
  FLOOR_DB = 70;                                 // what is fainter than this below the loudest band is silence

  LOWEST: array[0..WHISTLES - 1] of double = (200, 550, 1450);    // Hz: the resonances of the artificial voices
  HIGHEST: array[0..WHISTLES - 1] of double = (950, 2700, 3600);

type
  TSample = array[0..FRAME - 1] of single;
  TTriple = array[0..WHISTLES - 1] of double;
  // Pitch in Hz; Level: the loudness of that part of the voice in dB, compared to the whole voice in the same 32 ms
  TNote = record Pitch, Level: TTriple; end;
  TSong = record Note: array of TNote; Loudness: array of double; end;       // one per HOP; Loudness: rms of the whole voice

  // One resonance: y = Gain * x + b * y1 + c * y2
  TResonance = record Pitch, Glide, Width, Gain, b, c, y1, y2: double; end;

  TListener = class
  private
    FNet: TNNet;                                 // BATCH sounds side by side: its layers are 1x1 convolutions
    FHeard, FWant, FWave, FRe, FIm: TNNetVolume;
    FPracticeEar, FEar: TNNetForwardSTFT;
    procedure Practise(out Truth: array of TNote);
    procedure Hear(First, Count: integer);
    function Answer(i: integer): TNote;
  public
    constructor Create();
    destructor Destroy(); override;
    procedure Train(FromBatch, ToBatch, Batches: integer);
    procedure Exam(Count: integer; out Median, Worst10: TTriple; out LevelError: double);
    function Listen(Voice: TNNetVolume): TSong;
    property Net: TNNet read FNet;
  end;

procedure Tune(var r: TResonance; Pitch: double);
function Ring(var r: TResonance; x: double): double;
function ArtificialVoice(out Sound: TSample): TNote;
procedure Smooth(var s: TSong);
procedure Whistle(const s: TSong; const Gain: TTriple; Sound: TNNetVolume);

implementation

const
  FORMANTS = 5;
  WARM_UP = 256;                                 // samples before the 32 ms, so that the resonances ring already
  LEVEL_DB = 20;                                 // one unit of the outputs for loudness; one unit of those for pitch is an octave

var
  Hiss: array[0..65535] of single;               // Gaussian noise

function Between(a, b: double): double; begin Result := a + (b - a) * Random; end;
function LogBetween(a, b: double): double; begin Result := a * Power(b / a, Random); end;

{ ---- The artificial voice ---- }

procedure Tune(var r: TResonance; Pitch: double);
var Radius: double;
begin
  Radius := Exp(-Pi * r.Width / RATE_IN);
  r.b := 2 * Radius * Cos(2 * Pi * Pitch / RATE_IN);
  r.c := -Radius * Radius;
  r.Gain := 1 - r.b - r.c;
end;

function Ring(var r: TResonance; x: double): double;
begin
  Result := r.Gain * x + r.b * r.y1 + r.c * r.y2;
  r.y2 := r.y1; r.y1 := Result;
end;

// 32 ms of a voice that nobody has: a buzz or a breath at a random pitch, sent through five random resonances and sometimes
// through an anti-resonance, as in a nose. The answer is known, because the resonances were chosen here.
function ArtificialVoice(out Sound: TSample): TNote;
var
  r: array[0..FORMANTS - 1] of TResonance;
  Throat, Nose: TResonance; HasThroat, HasNose: boolean;
  x, y, Carry, Next, Period, Buzz, Breath, Last, Edge, Dull, Dulled, Loud: double; i, k, n: integer;

  // How much louder a tone of frequency f comes out than it went in, in dB
  function Response(f: double): double;
  var k: integer; w: double;

    function Power2(Gain, b, c: double): double;
    begin
      Result := Sqr(Gain) / (Sqr(1 - b * Cos(w) - c * Cos(2 * w)) + Sqr(b * Sin(w) + c * Sin(2 * w)));
    end;

  begin
    w := 2 * Pi * f / RATE_IN;
    Result := Power2(1 - Dull, Dull, 0);
    if HasThroat then Result := Result * Power2(Throat.Gain, Throat.b, Throat.c) / Power2(1, Edge, 0)
    else Result := Result * Power2(1 - Edge, Edge, 0);
    if HasNose then Result := Result / Power2(Nose.Gain, Nose.b, Nose.c);
    for k := 0 to FORMANTS - 1 do Result := Result * Power2(r[k].Gain, r[k].b, r[k].c);
    Result := 10 * Log10(Result);
  end;

begin
  r[0].Pitch := LogBetween(LOWEST[0], HIGHEST[0]);
  r[1].Pitch := LogBetween(Max(r[0].Pitch + 180, LOWEST[1]), HIGHEST[1]);
  r[2].Pitch := LogBetween(Max(r[1].Pitch + 200, LOWEST[2]), HIGHEST[2]);
  r[3].Pitch := Between(Max(r[2].Pitch + 300, 3000), 4600);
  r[4].Pitch := Between(r[3].Pitch + 500, 6200);
  for k := 0 to FORMANTS - 1 do
  begin
    r[k].Width := LogBetween(40, 160) * (1 + r[k].Pitch / 4000);
    r[k].Glide := r[k].Pitch * Between(-0.2, 0.2);
    r[k].y1 := 0; r[k].y2 := 0;
  end;
  Period := RATE_IN / LogBetween(65, 300);
  Dull := Between(0, 0.8); Dulled := 0; Last := 0;
  HasThroat := Random < 0.8;                     // the vocal cords' own hump near the pitch, or a plain slope
  if HasThroat then
  begin
    Throat.Width := RATE_IN / Period * LogBetween(0.4, 1.6); Throat.y1 := 0; Throat.y2 := 0;
    Tune(Throat, RATE_IN / Period * LogBetween(0.7, 1.8));
    Edge := Between(0.9, 1);
  end
  else Edge := Between(0.3, 0.97);
  HasNose := Random < 0.25;
  Nose.Width := LogBetween(100, 600); Nose.y1 := 0; Nose.y2 := 0;
  Tune(Nose, LogBetween(300, 4000));
  Buzz := Sqrt(Period); Breath := Power(10, Between(-3.2, -1));
  if Random < 0.05 then Buzz := 0;               // whispered
  Next := Random * Period; Carry := 0; n := Random(65536);
  for i := 0 to WARM_UP + FRAME - 1 do
  begin
    x := Carry + Breath * Hiss[(n + i) and 65535]; Carry := 0;
    if Next < 1 then
    begin
      x := x + Buzz * (1 - Next); Carry := Buzz * Next;                      // the pulse falls between two samples
      Next := Next + Period * Between(0.99, 1.01);
    end;
    Next := Next - 1;
    if HasThroat then
    begin
      y := Ring(Throat, x);
      x := y - Edge * Last; Last := y;
    end
    else begin Last := (1 - Edge) * x + Edge * Last; x := Last; end;
    Dulled := (1 - Dull) * x + Dull * Dulled; x := Dulled;
    if HasNose then
    begin
      y := (x - Nose.b * Nose.y1 - Nose.c * Nose.y2) / Nose.Gain;
      Nose.y2 := Nose.y1; Nose.y1 := x; x := y;
    end;
    for k := 0 to FORMANTS - 1 do
    begin
      if i and 63 = 0 then Tune(r[k], r[k].Pitch + r[k].Glide * ((i - WARM_UP) / FRAME - 0.5));
      x := Ring(r[k], x);
    end;
    if i >= WARM_UP then Sound[i - WARM_UP] := x;
  end;
  Loud := 0;
  for i := 0 to FRAME - 1 do Loud := Loud + Sqr(Sound[i]);
  Loud := Sqrt(Loud / FRAME);
  y := Loud * Power(10, Between(-4.5, -1.8)); n := Random(65536);            // the hiss of the room
  for i := 0 to FRAME - 1 do Sound[i] := Sound[i] + y * Hiss[(n + i) and 65535];
  // how strong one tone of the buzz is, or 300 Hz of the breath
  if Buzz > 0 then y := 2 / Sqrt(Period) else y := Breath * Sqrt(4 * 300 / RATE_IN);
  for k := 0 to FORMANTS - 1 do Tune(r[k], r[k].Pitch);
  for k := 0 to WHISTLES - 1 do
  begin
    Result.Pitch[k] := r[k].Pitch;
    Result.Level[k] := Max(-60, Response(r[k].Pitch) + 20 * Log10(y / Loud));
  end;
end;

{ ---- The network ---- }

constructor TListener.Create();
var i: integer;
begin
  for i := 0 to High(Hiss) do Hiss[i] := RandG(0, 1);
  FHeard := TNNetVolume.Create(BATCH, 1, BINS);
  FWant := TNNetVolume.Create(BATCH, 1, 2 * WHISTLES);
  FWave := TNNetVolume.Create((BATCH + 1) * FRAME, 1, 1);
  FRe := TNNetVolume.Create(); FIm := TNNetVolume.Create();
  FPracticeEar := TNNetForwardSTFT.Create(FRAME, FRAME);
  FEar := TNNetForwardSTFT.Create(FRAME, HOP);
  FNet := TNNet.Create();
  FNet.AddLayer(TNNetInput.Create(BATCH, 1, BINS));
  FNet.AddLayer(TNNetPointwiseConvReLU.Create(HIDDEN1));
  FNet.AddLayer(TNNetPointwiseConvReLU.Create(HIDDEN2));
  FNet.AddLayer(TNNetPointwiseConvLinear.Create(2 * WHISTLES));
  FNet.SetL2Decay(0);
  FNet.SetBatchUpdate(true);
  for i := 0 to FNet.GetLastLayerIdx() do FNet.Layers[i].InitAdam(0.9, 0.999, 1e-8);
end;

destructor TListener.Destroy();
begin
  FNet.Free; FHeard.Free; FWant.Free; FWave.Free; FRe.Free; FIm.Free; FPracticeEar.Free; FEar.Free;
  inherited;
end;

// The network gets BATCH new artificial sounds.
procedure TListener.Practise(out Truth: array of TNote);
var i, j: integer; s: TSample;
begin
  FWave.Fill(0);
  for i := 0 to BATCH - 1 do
  begin
    Truth[i] := ArtificialVoice(s);
    for j := 0 to FRAME - 1 do FWave.FData[FRAME div 2 + i * FRAME + j] := s[j];
  end;
  FPracticeEar.Transform(FWave, FRe, FIm);
  Hear(1, BATCH);
end;

// What the network gets of Count spectra in FRe and FIm: how loud every band is, from -1 (silent) to 1 (the loudest one)
procedure TListener.Hear(First, Count: integer);
var i, k, s: integer; Top: double; Db: array[0..BINS - 1] of double;
begin
  FHeard.Fill(0);
  for i := 0 to Count - 1 do
  begin
    s := (First + i) * FRe.Depth; Top := -1000;
    for k := 0 to BINS - 1 do
    begin
      Db[k] := 10 * Log10(Sqr(FRe.FData[s + k]) + Sqr(FIm.FData[s + k]) + 1e-12) + RISE_DB * Log10(k + 1);
      Top := Max(Top, Db[k]);
    end;
    for k := 0 to BINS - 1 do FHeard.FData[i * BINS + k] := 2 * Max(0, 1 + (Db[k] - Top) / FLOOR_DB) - 1;
  end;
  FNet.Compute(FHeard);
end;

function Middle(k: integer): double; begin Result := Sqrt(LOWEST[k] * HIGHEST[k]); end;

function TListener.Answer(i: integer): TNote;
var k: integer; o: TNNetVolume;
begin
  o := FNet.GetLastLayer().Output; i := i * 2 * WHISTLES;
  for k := 0 to WHISTLES - 1 do
  begin
    Result.Pitch[k] := EnsureRange(Middle(k) * Power(2, EnsureRange(o.FData[i + k], -3, 3)), LOWEST[k], HIGHEST[k]);
    Result.Level[k] := EnsureRange(LEVEL_DB * (o.FData[i + WHISTLES + k] - 1), -60, 10);
  end;
end;

// The batches FromBatch to ToBatch - 1 of a training that has Batches of them
procedure TListener.Train(FromBatch, ToBatch, Batches: integer);
var n, i, k: integer; Truth: array[0..BATCH - 1] of TNote;
begin
  for n := FromBatch to ToBatch - 1 do
  begin
    FNet.SetLearningRate(RATE * (0.505 + 0.495 * Cos(Pi * n / Batches)), 0);
    FNet.ClearDeltas();
    Practise(Truth);
    for i := 0 to BATCH - 1 do for k := 0 to WHISTLES - 1 do
    begin
      FWant.FData[i * 2 * WHISTLES + k] := Log2(Truth[i].Pitch[k] / Middle(k));
      FWant.FData[i * 2 * WHISTLES + WHISTLES + k] := 1 + Truth[i].Level[k] / LEVEL_DB;
    end;
    FNet.Backpropagate(FWant);
    FNet.MulDeltas(1 / BATCH);
    FNet.CalcAdamDelta();
    FNet.UpdateWeightsAdam();
  end;
end;

procedure Sort(var a: array of double; l, r: integer);
var i, j: integer; p, t: double;
begin
  i := l; j := r; p := a[(l + r) div 2];
  repeat
    while a[i] < p do Inc(i);
    while a[j] > p do Dec(j);
    if i <= j then begin t := a[i]; a[i] := a[j]; a[j] := t; Inc(i); Dec(j); end;
  until i > j;
  if l < j then Sort(a, l, j);
  if i < r then Sort(a, i, r);
end;

// New artificial sounds, Count times BATCH: the median error of each pitch, the error that one in ten exceeds, the mean error in dB
procedure TListener.Exam(Count: integer; out Median, Worst10: TTriple; out LevelError: double);
var n, i, k: integer; Truth: array[0..BATCH - 1] of TNote; e: array[0..WHISTLES - 1] of array of double; h: TNote;
begin
  LevelError := 0;
  for k := 0 to WHISTLES - 1 do begin e[k] := nil; SetLength(e[k], Count * BATCH); end;
  for n := 0 to Count - 1 do
  begin
    Practise(Truth);
    for i := 0 to BATCH - 1 do
    begin
      h := Answer(i);
      for k := 0 to WHISTLES - 1 do
      begin
        e[k][n * BATCH + i] := Abs(h.Pitch[k] / Truth[i].Pitch[k] - 1);
        LevelError := LevelError + Abs(h.Level[k] - Truth[i].Level[k]) / (Count * BATCH * WHISTLES);
      end;
    end;
  end;
  for k := 0 to WHISTLES - 1 do
  begin
    Sort(e[k], 0, High(e[k]));
    Median[k] := e[k][Length(e[k]) div 2]; Worst10[k] := e[k][Length(e[k]) * 9 div 10];
  end;
end;

// Voice: samples at RATE_IN. The answers of the network, one every HOP samples, as they come.
function TListener.Listen(Voice: TNNetVolume): TSong;
var i, j, First, Count: integer; v: double;
begin
  Result := Default(TSong);
  FEar.Transform(Voice, FRe, FIm);
  SetLength(Result.Note, FRe.SizeX); SetLength(Result.Loudness, FRe.SizeX);
  First := 0;
  while First < FRe.SizeX do
  begin
    Count := Min(BATCH, FRe.SizeX - First);
    Hear(First, Count);
    for i := 0 to Count - 1 do Result.Note[First + i] := Answer(i);
    First := First + Count;
  end;
  for i := 0 to High(Result.Loudness) do
  begin
    v := 0;
    for j := Max(0, i * HOP - FRAME div 2) to Min(Voice.Size, i * HOP + FRAME div 2) - 1 do
      v := v + Sqr(Voice.FData[j]) * (1 + Cos(2 * Pi * (j - i * HOP) / FRAME));
    Result.Loudness[i] := Sqrt(v / FRAME);
  end;
end;

{ ---- The whistles: from here on there is no network ---- }

// Each answer becomes the median of five in a row (25 ms), then a mean of three (weights 1, 2, 1).
procedure Smooth(var s: TSong);
var Median: array of TNote; i, k, n: integer;

  function Pick(i, k: integer; Pitch: boolean): double;
  var a: array[0..4] of double; j: integer; q: ^TNote;
  begin
    for j := 0 to 4 do
    begin
      q := @s.Note[EnsureRange(i + j - 2, 0, n)];
      if Pitch then a[j] := q^.Pitch[k] else a[j] := q^.Level[k];
    end;
    Sort(a, 0, 4);
    Result := a[2];
  end;

begin
  n := High(s.Note); Median := nil;
  SetLength(Median, n + 1);
  for i := 0 to n do for k := 0 to WHISTLES - 1 do
  begin
    Median[i].Pitch[k] := Pick(i, k, true); Median[i].Level[k] := Pick(i, k, false);
  end;
  for i := 0 to n do for k := 0 to WHISTLES - 1 do
  begin
    s.Note[i].Pitch[k] := (Median[Max(0, i - 1)].Pitch[k] + 2 * Median[i].Pitch[k] + Median[Min(n, i + 1)].Pitch[k]) / 4;
    s.Note[i].Level[k] := (Median[Max(0, i - 1)].Level[k] + 2 * Median[i].Level[k] + Median[Min(n, i + 1)].Level[k]) / 4;
  end;
end;

// Three sines, one for every whistle, loud as the network says times the loudness of the voice. Straight lines between the answers.
procedure Whistle(const s: TSong; const Gain: TTriple; Sound: TNNetVolume);
var i, j, k, n, Step: integer; Phase, u, Fade: double; Loud: array of double;
begin
  Step := HOP * RATE_OUT div RATE_IN; n := Length(s.Note);
  Sound.ReSize((n - 1) * Step, 1, 1); Sound.Fill(0);
  Loud := nil; SetLength(Loud, n);
  for k := 0 to WHISTLES - 1 do
  begin
    Phase := 0;
    for i := 0 to n - 1 do Loud[i] := Gain[k] * s.Loudness[i] * Power(10, s.Note[i].Level[k] / 20);
    for i := 0 to n - 2 do for j := 0 to Step - 1 do
    begin
      u := j / Step;
      Phase := Phase + (s.Note[i].Pitch[k] * (1 - u) + s.Note[i + 1].Pitch[k] * u) / RATE_OUT;
      Phase := Phase - Trunc(Phase);
      Sound.FData[i * Step + j] := Sound.FData[i * Step + j] + (Loud[i] * (1 - u) + Loud[i + 1] * u) * Sin(2 * Pi * Phase);
    end;
  end;
  n := RATE_OUT div 50;                          // 20 ms of fading at both ends
  for i := 0 to n - 1 do
  begin
    Fade := 0.5 - 0.5 * Cos(Pi * i / n);
    Sound.FData[i] := Sound.FData[i] * Fade;
    Sound.FData[Sound.Size - 1 - i] := Sound.FData[Sound.Size - 1 - i] * Fade;
  end;
end;

end.
