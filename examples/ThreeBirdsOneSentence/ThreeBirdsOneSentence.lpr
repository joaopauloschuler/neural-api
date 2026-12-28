program ThreeBirdsOneSentence;
(*
ThreeBirdsOneSentence: three whistles say a sentence. A small network listens to a voice, 32 ms at a time, and tells three pure tones
how high and how loud to be. Heard for the first time it is odd whistling; once one knows the words, one hears them (sine-wave
speech, Remez, Rubin, Pisoni and Carrell, 1981). The network learns from artificial sounds only.

Usage: ThreeBirdsOneSentence [VOICE.wav [SEED [BATCHES]]]      (its own artificial voice, 1 and 20000)

VOICE.wav is any 16-bit recording; "" is the program's own voice. It writes
  three_birds.wav    the whistles, then the voice, then the same whistles again
  untrained.wav      what the network whistled before its training

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF} Classes, SysUtils, Math, neuralvolume, neuralaudio, whistledspeech;

const
  GAIN: TTriple = (1, 1.5, 2);                   // small loudspeakers are weak in the low voice, and the high one is faint

  // The program's own voice: "We were away a year ago." Milliseconds, the three resonances in Hz, loudness, pitch of the voice.
  KEYS = 21;
  SENTENCE: array[0..KEYS - 1, 0..5] of double = (
    (   0, 300,  700, 2200, 0.00, 120), (  60, 300,  700, 2200, 0.50, 124), ( 160, 290, 2200, 2950, 1.00, 132),
    ( 250, 290, 2250, 2950, 1.00, 134), ( 340, 310,  700, 2100, 0.50, 128), ( 430, 470, 1350, 1700, 1.00, 126),
    ( 520, 450, 1320, 1650, 0.90, 122), ( 600, 540, 1200, 2300, 0.80, 120), ( 680, 310,  700, 2200, 0.50, 126),
    ( 780, 560, 1750, 2500, 1.00, 138), ( 920, 350, 2200, 2800, 0.90, 128), (1000, 520, 1400, 2500, 0.80, 116),
    (1080, 270, 2250, 3000, 0.60, 118), (1200, 330, 2100, 2800, 1.00, 124), (1320, 430, 1350, 1700, 0.90, 116),
    (1420, 560, 1200, 2200, 0.80, 108), (1500, 280, 1900, 2200, 0.08, 104), (1560, 280, 1800, 2200, 0.05, 104),
    (1640, 520, 1000, 2300, 1.00, 106), (1800, 380,  800, 2300, 0.80,  92), (1940, 360,  780, 2300, 0.00,  84));

// Column c of the table at the time ms, on smooth curves
function At(ms: double; c: integer): double;
var k: integer; u: double;
begin
  k := 0;
  while (k < KEYS - 2) and (SENTENCE[k + 1, 0] < ms) do Inc(k);
  u := EnsureRange((ms - SENTENCE[k, 0]) / (SENTENCE[k + 1, 0] - SENTENCE[k, 0]), 0, 1);
  Result := SENTENCE[k, c] + (SENTENCE[k + 1, c] - SENTENCE[k, c]) * (0.5 - 0.5 * Cos(Pi * u));
end;

// A buzz through five resonances: three move as the table says, two stay
procedure OwnVoice(Voice: TNNetVolume);
const WIDTHS: array[0..4] of double = (60, 80, 120, 170, 200);
var r: array[0..4] of TResonance; Throat: TResonance; i, k: integer; ms, Phase, Last, x, y: double;
begin
  Voice.ReSize(Round(SENTENCE[KEYS - 1, 0] * RATE_IN / 1000), 1, 1);
  FillChar(r, SizeOf(r), 0); Throat := Default(TResonance); Throat.Width := 100; Phase := 0; Last := 0;
  for k := 0 to 4 do r[k].Width := WIDTHS[k];
  Tune(r[3], 3500); Tune(r[4], 4500);
  for i := 0 to Voice.Size - 1 do
  begin
    ms := i * 1000 / RATE_IN;
    if i mod 16 = 0 then
    begin
      for k := 0 to WHISTLES - 1 do Tune(r[k], At(ms, k + 1));
      Tune(Throat, At(ms, 5));
    end;
    Phase := Phase + At(ms, 5) / RATE_IN; x := RandG(0, 0.004);
    if Phase >= 1 then begin Phase := Phase - 1; x := x + 1; end;
    y := Ring(Throat, x); x := y - 0.97 * Last; Last := y;
    for k := 0 to 4 do x := Ring(r[k], x);
    Voice.FData[i] := x * At(ms, 4);
  end;
end;

procedure SetLoudness(Sound: TNNetVolume);
begin
  Sound.Mul(Min(0.12 / Sqrt(Sound.GetSumSqr() / Sound.Size), 0.9 / Sound.GetMaxAbs()));
end;

procedure Exam(Listener: TListener; const Name: string);
var m, w: TTriple; e: double;
begin
  Listener.Exam(80, m, w, e);
  WriteLn(Format('%s: on 10,240 new artificial sounds the three pitches are off by %.1f %%, %.1f %% and %.1f %% (median), the loudness by %.1f dB',
    [Name, 100 * m[0], 100 * m[1], 100 * m[2], e]));
  Flush(Output);
end;

// The network's pitches along its own voice's sentence, where the right answer is known
procedure Compare(const s: TSong; const Name: string);
var Off: array of double; i, j, k, n: integer; t: double; Line: string;
begin
  Line := Name + ': along the sentence they are off by';
  for k := 0 to WHISTLES - 1 do
  begin
    Off := nil; n := 0; SetLength(Off, Length(s.Note));
    for i := 0 to High(s.Note) do if s.Loudness[i] > 0.1 * MaxValue(s.Loudness) then
    begin
      t := Abs(s.Note[i].Pitch[k] / At(i * HOP * 1000 / RATE_IN, k + 1) - 1);
      j := n; while (j > 0) and (Off[j - 1] > t) do begin Off[j] := Off[j - 1]; Dec(j); end;
      Off[j] := t; Inc(n);
    end;
    Line := Line + Format(' %.1f %%', [100 * Off[n div 2]]);
  end;
  WriteLn(Line, ' (median)');
end;

procedure Main();
var
  Listener: TListener; Voice, Loud, Whistles_, Film: TNNetVolume; Song: TSong; Name: string; Seed, Batches, n, i, Pause: integer; Start: TDateTime;

  procedure Add(Sound: TNNetVolume; var At_: integer);
  begin
    Move(Sound.FData[0], Film.FData[At_], Sound.Size * SizeOf(TNeuralFloat));
    At_ := At_ + Sound.Size + Pause;
  end;

begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Name := ParamStr(1); Seed := StrToIntDef(ParamStr(2), 1); Batches := StrToIntDef(ParamStr(3), 20000);
  RandSeed := Seed; Start := Now();
  Listener := TListener.Create(); Voice := TNNetVolume.Create(); Whistles_ := TNNetVolume.Create();
  if Name <> '' then LoadWavResampledToVolume(Name, Voice, RATE_IN) else OwnVoice(Voice);
  WriteLn(Format('The voice: %s, %.2f s. The network: %d weights.', [BoolToStr(Name <> '', Name, '"We were away a year ago.", made by this program'),
    Voice.Size / RATE_IN, Listener.Net.CountWeights()]));

  Exam(Listener, 'Untrained');
  Song := Listener.Listen(Voice); Smooth(Song);
  if Name = '' then Compare(Song, 'Untrained');
  Whistle(Song, GAIN, Whistles_); SetLoudness(Whistles_);
  SaveVolumeToWav16(Whistles_, 'untrained.wav', RATE_OUT);

  WriteLn('Training on ', Batches * BATCH, ' artificial sounds ...'); Flush(Output);
  for i := 0 to 9 do
  begin
    Listener.Train(Batches * i div 10, Batches * (i + 1) div 10, Batches);
    if i in [0, 1, 4] then Exam(Listener, Format('After %d', [Batches * (i + 1) div 10 * BATCH]));
  end;
  Exam(Listener, 'Trained');
  Song := Listener.Listen(Voice); Smooth(Song);
  if Name = '' then Compare(Song, 'Trained');
  WriteLn(' second      deep  middle    high   (Hz, and the loudness of each in dB)');
  i := 0;
  while i <= High(Song.Note) do
  begin
    Write(Format('%7.2f  ', [i * HOP / RATE_IN]));
    for n := 0 to WHISTLES - 1 do Write(Format('%8.0f', [Song.Note[i].Pitch[n]]));
    Write('   ');
    for n := 0 to WHISTLES - 1 do Write(Format('%5.0f', [Max(-99, 20 * Log10(Song.Loudness[i] / MaxValue(Song.Loudness) + 1e-9) + Song.Note[i].Level[n])]));
    WriteLn; i := i + 20;
  end;

  Whistle(Song, GAIN, Whistles_); SetLoudness(Whistles_);
  Loud := ResampleVolume(Voice, RATE_IN, RATE_OUT); SetLoudness(Loud);
  Pause := RATE_OUT * 6 div 10; Film := TNNetVolume.Create(2 * Whistles_.Size + Loud.Size + 2 * Pause);
  Film.Fill(0); n := 0;
  Add(Whistles_, n); Add(Loud, n); Pause := 0; Add(Whistles_, n);
  SaveVolumeToWav16(Film, 'three_birds.wav', RATE_OUT);
  WriteLn('three_birds.wav: the whistles, the voice, the same whistles again. ', (Now() - Start) * 24 * 60:0:1, ' minutes.');
  Film.Free; Loud.Free; Whistles_.Free; Voice.Free; Listener.Free;
end;

begin
  Main();
end.
