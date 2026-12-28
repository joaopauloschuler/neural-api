(*
neuralsynthdsp
Copyright (C) 2026 Joao Paulo Schwarz Schuler

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program; if not, write to the Free Software
Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
*)

// Synth DSP in Double at 48 kHz: whole-array FFT filters (zero-padded and
// circular), tone phase, fades, the band sweep, K-weighting, the momentary and
// the BS.1770 integrated loudness, the finishing steps of a sound and of music,
// the 16-bit WAV writer and the seeded random generator.
// Signals are dynamic arrays of Double; several channels are an array of them.
// Loudness of silence (or of a signal too short to measure) is NegInfinity.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthdsp;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$modeswitch nestedprocvars}
{$ENDIF}
{$Q-}{$R-}

interface

uses
  Classes, SysUtils, Math, neuralvolume;

const
  csSynthRate = 48000;
  // Loudness of a finished sound (loudest 400 ms) and of finished music (integrated).
  csSynthSoundLufs = -27.0;
  csSynthMusicLufs = -28.0;
  // The sample rates SynthReadWav accepts: this software's own range (8x the 96 kHz of studio audio at the
  // top; FFmpeg reads wider), so that resampling to 48 kHz stays within memory and integer counts.
  csSynthWavLowestRate = 1000;
  csSynthWavHighestRate = 768000;
  csSynthPeakCeilingDb = -9.0;
  // dB from intensity 0 to 1, centred on 0.5.
  csSynthIntensityDb = 6.0;
  // Pi as a Double: a bare Pi is Extended and pulls an expression into Extended arithmetic.
  csSynthPi: Double = Pi;

type
  TSynthSignal = array of Double;
  TSynthChannels = array of TSynthSignal;
  TSynthIndexArray = array of integer;
  // Gain at a frequency in Hz; a local function may be passed. It must not use
  // the TSynthFFT of the filter that calls it.
  TSynthGain = function(Hz: Double): Double is nested;
  // A value along a sound, U from 0 (first sample) to 1 (last sample); the same
  // rule: it must not use the TSynthFFT of the sweep that calls it.
  TSynthCurve = function(U: Double): Double is nested;

  { FFT plans of neuralvolume (TRealFFTPlan) cached by length (4), plus scratch.
    Not thread-safe: a fresh record per thread, never a copy (arrays are shared). }
  // Coded by Claude (AI).
  TSynthFFT = record
    Plans: array of TRealFFTPlan;
    SpecRe, SpecIm, Buffer: TSynthSignal;
  end;

  // A WAV file SynthReadWav cannot read; the message is the reason.
  // Coded by Claude (AI).
  ESynthWavUnreadable = class(Exception);

  { A spectrum for folded circular filtering of Count samples: bins 0..Size div 2 of an
    FFT of Size samples (Size = SynthFoldedSize(Count, Spans)). }
  // Coded by Claude (AI).
  TSynthFoldedSpectrum = record
    Re, Im: TSynthSignal;
    Count, Size, Spans: integer;
  end;

  { xoshiro256** seeded through SplitMix64; normals by the polar method.
    Call SynthRandomInit before use; one generator per sound and seed. }
  // Coded by Claude (AI).
  TSynthRandom = record
    State: array[0..3] of QWord;
    HasSpareNormal: boolean;
    SpareNormal: Double;
  end;

{ Frees Fft's plans and scratch. A transform of n samples keeps up to 26 n Doubles
  (odd n; 15 n even, 6 n a power of two) in Fft until this call. }
procedure SynthFFTRelease(var Fft: TSynthFFT);

// Gains: lowpass 1/sqrt(1+(f/fc)^(2 order)); highpass the same with fc/f, 0 at f <= 0.
function SynthLowpassGain(Hz, Cutoff: Double; Order: integer = 2): Double;
function SynthHighpassGain(Hz, Cutoff: Double; Order: integer = 2): Double;
// Gaussian in octaves around Center, Width octaves (sigma); Hz below 1 counts as 1.
function SynthBandGain(Hz, Center, Width: Double): Double;
// Magnitude of the two BS.1770 K-weighting biquads at 48 kHz (exactly 0 at 0 Hz).
function SynthKWeightingGain(Hz: Double): Double;

// X through the zero-phase Gain, FFT zero-padded to 1 shl max(1, bitlength(2n-1)).
function SynthFiltered(var Fft: TSynthFFT; const X: TSynthSignal;
  Gain: TSynthGain): TSynthSignal;
// X through Gain over an FFT of its own length (any length): circular, exact.
function SynthFilteredCircular(var Fft: TSynthFFT; const X: TSynthSignal;
  Gain: TSynthGain): TSynthSignal;
{ X through Gain in place, circular folded (CircularFFT; the caller's choice): equal to SynthFilteredCircular
  only while Gain's response dies out within 2 s each side; faster on long lengths not a power of two. }
procedure SynthFilterFoldedInPlace(var Fft: TSynthFFT; var X: TSynthSignal; Gain: TSynthGain);
{ The FFT length of a folded filter of Count samples whose linear result (with its response's
  2 s each side) reaches Spans times Count: Count under 65536 or a power of two, else a power of two. }
function SynthFoldedSize(Count: integer; Spans: integer = 1): integer;
// The spectrum of X zero-padded to Count samples, for folded filtering at Count.
procedure SynthFoldedSpectrum(var Fft: TSynthFFT; const X: TSynthSignal; Count: integer;
  out Spectrum: TSynthFoldedSpectrum; Spans: integer = 1);
// Spectrum times Other, bin by bin (both of the same Count and Spans).
procedure SynthMultiplySpectra(var Spectrum: TSynthFoldedSpectrum; const Other: TSynthFoldedSpectrum);
// The Count samples of Spectrum through Gain, folded back around Count (the 2 s rule above).
function SynthFoldedFiltered(var Fft: TSynthFFT; const Spectrum: TSynthFoldedSpectrum;
  Gain: TSynthGain): TSynthSignal;
// Every channel circularly through highpass(order 2) times lowpass(order 2).
function SynthToneFilter(var Fft: TSynthFFT; const Channels: TSynthChannels;
  Lowpass: Double; Highpass: Double = 32.0): TSynthChannels;
{ Noise through a band (Width octaves) whose centre Centers(u) moves along the
  sound: 1024-sample Hann frames, hop 256, each filtered in a 2048 buffer. }
function SynthBandSweep(var Fft: TSynthFFT; const Noise: TSynthSignal;
  Centers: TSynthCurve; Width: Double): TSynthSignal;

// Phase in radians of a tone of Hz (constant or per sample): 2 pi cumsum(Hz) / 48000.
function SynthTonePhase(Hz: Double; Count: integer): TSynthSignal; overload;
function SynthTonePhase(const Hz: TSynthSignal): TSynthSignal; overload;
// Envelope: 1 in the middle, raised-cosine ramps (seconds) from exactly 0 at both ends.
function SynthFades(Count: integer; FadeIn, FadeOut: Double): TSynthSignal;
// numpy.hanning(Count).
function SynthHann(Count: integer): TSynthSignal;
// int(Seconds * 48000) as the original: Seconds is a Double here, so a literal argument
// is rounded to Double before the product (an Extended product can fall one sample short).
function SynthSampleCount(Seconds: Double): integer; overload;
// int((Seconds + MoreSeconds) * 48000) with the sum in Double, as the original adds two floats.
function SynthSampleCount(Seconds, MoreSeconds: Double): integer; overload;
// The original's round(Value, Decimals): scale by an EXACT power of ten, round
// half to even, divide back. Math.RoundTo's 10^-Digits factor is inexact and
// lands above the original (RoundTo(110.0, -4) = 110.0000000000006), which then
// trims a sample off every default-pitch frame drum (47399 vs the reference
// 47400).
function SynthRound(Value: Double; Decimals: integer): Double;
// X's last FadeCount samples (all when shorter) times numpy.linspace(1, 0, FadeCount).
procedure SynthLinearFadeOut(var X: TSynthSignal; FadeCount: integer);
// max |X| (0 for an empty X).
function SynthPeak(const X: TSynthSignal): Double;
// sqrt(mean(X^2)) (0 for an empty X).
function SynthRms(const X: TSynthSignal): Double;
// X divided by max(peak, Floor), in place.
procedure SynthScaleToPeak(var X: TSynthSignal; Floor: Double = 0);

// Bins 0..n div 2 of the forward DFT of X (numpy.fft.rfft), any length n >= 1.
procedure SynthRealFFT(var Fft: TSynthFFT; const X: TSynthSignal; out Re, Im: TSynthSignal);
// numpy.fft.irfft(spectrum, Size): Re/Im hold bins 0..Size div 2; Im of DC and Nyquist ignored.
function SynthInverseRealFFT(var Fft: TSynthFFT; const Re, Im: TSynthSignal; Size: integer): TSynthSignal;

// Loudest 400 ms (windows every 10 ms) in LUFS; under 400 ms is padded with silence.
function SynthLoudness(var Fft: TSynthFFT; const Channels: TSynthChannels): Double; overload;
function SynthLoudness(var Fft: TSynthFFT; const X: TSynthSignal): Double; overload;
// BS.1770 gated integrated loudness in LUFS (NegInfinity under 400 ms or silent);
// Folded: the K-weighting by SynthFilterFoldedInPlace (its response is far under 2 s).
function SynthIntegratedLoudness(var Fft: TSynthFFT; const Channels: TSynthChannels; Folded: boolean = False): Double;
{ SynthIntegratedLoudness by BS.1770's own recursive filters: one pass without a copy, over 50 times
  faster on a long recording; not bit for bit the original's figure (it differs by under 0.01 dB). }
function SynthRecordingLoudness(const Channels: TSynthChannels): Double;
{ Per sample, the K-weighted power of Channels summed over them (loudness.kweighted_power): the
  filter circular over the whole length, folded (its response is far under 2 s). }
function SynthKWeightedPower(var Fft: TSynthFFT; const Channels: TSynthChannels): TSynthSignal;
// The gated integrated loudness (LUFS) of Power[FirstPos..EndPos) (K-weighted, 100 ms steps from FirstPos).
function SynthGatedLoudness(const Power: TSynthSignal; FirstPos, EndPos: integer): Double;
// The highest absolute value of Channels upsampled 4x (loudness.peak_envelope's maximum), linear.
function SynthTruePeak(const Channels: TSynthChannels): Double;
// The value at Fraction (0 to 1) of X sorted, interpolated as numpy.percentile; X is reordered.
function SynthQuantile(var X: TSynthSignal; Fraction: Double): Double;

{ A sound's finishing step: highpass 25 Hz, fades, mean removed under a Hann, gain
  to csSynthSoundLufs plus intensity, peak ceiling; Single-rounded. Silence is kept. }
function SynthFinishSound(var Fft: TSynthFFT; const X: TSynthSignal; Intensity: Double;
  FadeIn: Double = 0.002; FadeOut: Double = 0.01): TSynthSignal;
// The gain that sets Channels to csSynthMusicLufs integrated; 1 for silence.
function SynthMusicLevelGain(var Fft: TSynthFFT; const Channels: TSynthChannels): Double; overload;
// The same, also giving the Level measured (NegInfinity: gated out, the gain is 1).
function SynthMusicLevelGain(var Fft: TSynthFFT; const Channels: TSynthChannels; out Level: Double;
  Folded: boolean = False): Double; overload;
// Channels times Gain, each sample rounded to Single as the original's float32 output.
function SynthFinishMusic(const Channels: TSynthChannels; Gain: Double): TSynthChannels;
// SynthFinishMusic in place.
procedure SynthFinishMusicInPlace(var Channels: TSynthChannels; Gain: Double);

// clip(round(X * 32767), -32768, 32767), round half to even.
function SynthWavSample(X: Double): smallint;
// A 48 kHz 16-bit PCM WAV of the channels (equal lengths), interleaved.
procedure SynthWriteWav(Stream: TStream; const Channels: TSynthChannels); overload;
procedure SynthWriteWav(const FileName: string; const Channels: TSynthChannels); overload;
{ FileName written whole or not at all: the bytes go to FileName.part (SynthCreatePartFile),
  then SynthCommitPartFile renames it (a failed rename keeps the .part file and its sentence
  names it); SynthDropPartFile deletes it after a failed write. }
function SynthCreatePartFile(const FileName: string): TFileStream;
procedure SynthCommitPartFile(var Stream: TFileStream; const FileName: string);
procedure SynthDropPartFile(var Stream: TFileStream; const FileName: string);
// SynthWriteWav and the text's bytes through FileName.part.
procedure SynthWriteWavFile(const FileName: string; const Channels: TSynthChannels);
procedure SynthWriteTextFile(const FileName, Text: string);
{ A WAV file's samples per channel and its SampleRate (PCM 8/16/24/32 bits, float 32/64, also extensible; 16-bit
  values / Int16Scale); refuses more than MaxChannels (0: any) and a rate outside the csSynthWav* range. }
function SynthReadWav(const FileName: string; out SampleRate: integer; Int16Scale: Double = 32768;
  MaxChannels: integer = 0): TSynthChannels;
// X at SourceRate as TargetRate (neuralaudio's ResampleVolume: windowed sinc, single precision).
function SynthResample(const X: TSynthSignal; SourceRate, TargetRate: integer): TSynthSignal;

// CRC-32 of the text's bytes (UTF-8), as zlib.crc32: the original's text seeds.
function SynthSeedFromText(const Text: string): longword;
procedure SynthRandomInit(var Rng: TSynthRandom; Seed: QWord); overload;
procedure SynthRandomInit(var Rng: TSynthRandom; const SeedText: string); overload;
function SynthRandomNext(var Rng: TSynthRandom): QWord;
// Uniform in [0, 1), or in [Low, High).
function SynthRandomUniform(var Rng: TSynthRandom): Double; overload;
function SynthRandomUniform(var Rng: TSynthRandom; Low, High: Double): Double; overload;
function SynthRandomUniforms(var Rng: TSynthRandom; Count: integer;
  Low, High: Double): TSynthSignal;
function SynthRandomNormal(var Rng: TSynthRandom): Double; overload;
function SynthRandomNormal(var Rng: TSynthRandom; Mean, Std: Double): Double; overload;
function SynthRandomNormals(var Rng: TSynthRandom; Count: integer): TSynthSignal;
{ Gamma(Shape, scale 1), Shape > 0: Marsaglia and Tsang's squeeze method (2000); a Shape
  under 1 draws Gamma(Shape + 1) times U^(1 / Shape). }
function SynthRandomGamma(var Rng: TSynthRandom; Shape: Double): Double;
{ Beta(A, B), A and B > 0, by numpy's random_beta's method: Johnk's (log-space when both
  powers underflow) when A and B <= 1, else X / (X + Y) with X ~ Gamma(A), Y ~ Gamma(B). }
function SynthRandomBeta(var Rng: TSynthRandom; A, B: Double): Double;
// Whole number in [Low, High) without bias (numpy's integers).
function SynthRandomInteger(var Rng: TSynthRandom; Low, High: Int64): Int64;
function SynthRandomChoice(var Rng: TSynthRandom; const Values: array of Double): Double;
// 0..Count-1 shuffled, or a shuffled copy of Values (Fisher-Yates).
function SynthRandomPermutation(var Rng: TSynthRandom; Count: integer): TSynthIndexArray; overload;
function SynthRandomPermutation(var Rng: TSynthRandom;
  const Values: array of Double): TSynthSignal; overload;

implementation

uses
  crc, neuralaudio;

const
  csLufsOffset: Double = -0.691;
  csSweepWeightFloor: Double = 1e-3;
  csSynthPlanCacheSize = 4;
  // A folded filter of at least this many samples (not a power of two) runs on a power
  // of two with csFoldMargin samples (2 s) of room on each side, folded back.
  csFoldMinimum = 65536;
  csFoldMargin = 96000;
  csMomentaryWindow = 19200; // 400 ms
  csMomentaryStep = 480;     // 10 ms
  csGateStep = 4800;         // 100 ms; a gating block is 4 steps
  csLoudnessBlock = 480000;  // 10 s
  csLoudnessMargin = 24000;  // 0.5 s
  csSweepFrame = 1024;
  csSweepHop = 256;
  // BS.1770 K-weighting at 48 kHz: high shelf and RLB high-pass, (b0, b1, b2) / (a0, a1, a2).
  csShelfB: array[0..2] of Double = (1.53512485958697, -2.69169618940638, 1.19839281085285);
  csShelfA: array[0..2] of Double = (1.0, -1.69065929318241, 0.73248077421585);
  csRlbB: array[0..2] of Double = (1.0, -2.0, 1.0);
  csRlbA: array[0..2] of Double = (1.0, -1.99004745483398, 0.99007225036621);

function SynthLowpassGain(Hz, Cutoff: Double; Order: integer): Double;
begin
  Result := 1 / Sqrt(1 + IntPower(Hz / Cutoff, 2 * Order));
end;

function SynthHighpassGain(Hz, Cutoff: Double; Order: integer): Double;
begin
  if Hz <= 0 then
    Result := 0
  else
    Result := 1 / Sqrt(1 + IntPower(Cutoff / Hz, 2 * Order));
end;

function SynthBandGain(Hz, Center, Width: Double): Double;
var
  Octaves: Double;
begin
  Octaves := Log2(Max(Hz, 1.0) / Center) / Width;
  Result := Exp(-0.5 * Octaves * Octaves);
end;

// |b0 + b1 z + b2 z^2| / |a0 + a1 z + a2 z^2| at z = exp(-i Angle).
function BiquadMagnitude(const B, A: array of Double; ZRe, ZIm: Double): Double;
var
  Z2Re, Z2Im: Double;
begin
  Z2Re := ZRe * ZRe - ZIm * ZIm;
  Z2Im := 2 * ZRe * ZIm;
  Result := Hypot(B[0] + B[1] * ZRe + B[2] * Z2Re, B[1] * ZIm + B[2] * Z2Im) /
    Hypot(A[0] + A[1] * ZRe + A[2] * Z2Re, A[1] * ZIm + A[2] * Z2Im);
end;

function SynthKWeightingGain(Hz: Double): Double;
var
  Angle, ZRe, ZIm: Double;
begin
  Angle := -2 * csSynthPi * Hz / csSynthRate;
  ZRe := Cos(Angle);
  ZIm := Sin(Angle);
  Result := BiquadMagnitude(csShelfB, csShelfA, ZRe, ZIm) *
    BiquadMagnitude(csRlbB, csRlbA, ZRe, ZIm);
end;

procedure SynthFFTRelease(var Fft: TSynthFFT);
begin
  Fft.Plans := nil;
  Fft.SpecRe := nil;
  Fft.SpecIm := nil;
  Fft.Buffer := nil;
end;

// The common length of Channels; raises when there is none or the lengths differ.
function ChannelLength(const Channels: TSynthChannels; const Caller: string): integer;
var
  ChannelCnt: integer;
begin
  if Length(Channels) = 0 then
    raise Exception.Create(Caller + ': no channels.');
  Result := Length(Channels[0]);
  for ChannelCnt := 1 to High(Channels) do
    if Length(Channels[ChannelCnt]) <> Result then
      raise Exception.Create(Caller + ': the channels differ in length.');
end;

// Index in Fft.Plans of the plan for Size, built when missing (the oldest is dropped).
function PlanIndex(var Fft: TSynthFFT; Size: integer): integer;
var
  PlanCnt, HalfLen: integer;
begin
  HalfLen := Size div 2 + 1;
  if Length(Fft.SpecRe) < HalfLen then
  begin
    SetLength(Fft.SpecRe, HalfLen);
    SetLength(Fft.SpecIm, HalfLen);
  end;
  if Length(Fft.Buffer) < Size then
    SetLength(Fft.Buffer, Size);
  for PlanCnt := 0 to High(Fft.Plans) do
    if Fft.Plans[PlanCnt].N = Size then
      Exit(PlanCnt);
  if Length(Fft.Plans) >= csSynthPlanCacheSize then
  begin
    for PlanCnt := 1 to High(Fft.Plans) do
      Fft.Plans[PlanCnt - 1] := Fft.Plans[PlanCnt];
    SetLength(Fft.Plans, Length(Fft.Plans) - 1);
  end;
  SetLength(Fft.Plans, Length(Fft.Plans) + 1);
  Result := High(Fft.Plans);
  RealFFTPlanInit(Fft.Plans[Result], Size);
end;

// Hz of rfft bin BinPos for an FFT of Size samples.
function BinHz(BinPos, Size: integer): Double; inline;
begin
  Result := Double(BinPos) * csSynthRate / Size;
end;

{ Fft.Buffer[0..Size-1] (filled by the caller) through Gain: forward, times the
  gain at each bin, inverse; the result is left in Fft.Buffer. }
procedure FilterBuffer(var Fft: TSynthFFT; Size: integer; Gain: TSynthGain);
var
  PlanPos, BinCnt: integer;
  BinGain: Double;
begin
  PlanPos := PlanIndex(Fft, Size);
  RealFFTForward(Fft.Plans[PlanPos], Fft.Buffer, Fft.SpecRe, Fft.SpecIm);
  for BinCnt := 0 to Size div 2 do
  begin
    BinGain := Gain(BinHz(BinCnt, Size));
    Fft.SpecRe[BinCnt] := Fft.SpecRe[BinCnt] * BinGain;
    Fft.SpecIm[BinCnt] := Fft.SpecIm[BinCnt] * BinGain;
  end;
  RealFFTInverse(Fft.Plans[PlanPos], Fft.SpecRe, Fft.SpecIm, Fft.Buffer);
end;

function FilterInto(var Fft: TSynthFFT; const X: TSynthSignal; Size: integer;
  Gain: TSynthGain): TSynthSignal;
var
  SampleCount: integer;
begin
  SampleCount := Length(X);
  SetLength(Result, SampleCount);
  if SampleCount = 0 then Exit;
  PlanIndex(Fft, Size);
  Move(X[0], Fft.Buffer[0], SampleCount * SizeOf(Double));
  if Size > SampleCount then
    FillChar(Fft.Buffer[SampleCount], (Size - SampleCount) * SizeOf(Double), 0);
  FilterBuffer(Fft, Size, Gain);
  Move(Fft.Buffer[0], Result[0], SampleCount * SizeOf(Double));
end;

function SynthFiltered(var Fft: TSynthFFT; const X: TSynthSignal;
  Gain: TSynthGain): TSynthSignal;
var
  Bits: integer;
  Rest: Int64;
begin
  Rest := 2 * Int64(Length(X)) - 1;
  Bits := 0;
  while Rest > 0 do
  begin
    Inc(Bits);
    Rest := Rest shr 1;
  end;
  Result := FilterInto(Fft, X, 1 shl Max(1, Bits), Gain);
end;

function SynthFilteredCircular(var Fft: TSynthFFT; const X: TSynthSignal;
  Gain: TSynthGain): TSynthSignal;
begin
  Result := FilterInto(Fft, X, Length(X), Gain);
end;

function SynthFoldedSize(Count: integer; Spans: integer): integer;
var
  Wanted: Int64;
begin
  if (Count < csFoldMinimum) or ((Count and (Count - 1)) = 0) then Exit(Count);
  Wanted := Int64(Spans) * Count + 2 * csFoldMargin;
  Result := 1;
  while Result < Wanted do Result := Result * 2;
end;

procedure SynthFoldedSpectrum(var Fft: TSynthFFT; const X: TSynthSignal; Count: integer;
  out Spectrum: TSynthFoldedSpectrum; Spans: integer);
var
  PlanPos, BinCount, Copied: integer;
begin
  if (Count < 1) or (Length(X) > Count) then
    raise Exception.Create('SynthFoldedSpectrum: X must hold 1 to Count samples.');
  Spectrum.Count := Count;
  Spectrum.Spans := Spans;
  Spectrum.Size := SynthFoldedSize(Count, Spans);
  PlanPos := PlanIndex(Fft, Spectrum.Size);
  Copied := Length(X);
  if Copied > 0 then Move(X[0], Fft.Buffer[0], Copied * SizeOf(Double));
  FillChar(Fft.Buffer[Copied], (Spectrum.Size - Copied) * SizeOf(Double), 0);
  RealFFTForward(Fft.Plans[PlanPos], Fft.Buffer, Fft.SpecRe, Fft.SpecIm);
  BinCount := Spectrum.Size div 2 + 1;
  Spectrum.Re := Copy(Fft.SpecRe, 0, BinCount);
  Spectrum.Im := Copy(Fft.SpecIm, 0, BinCount);
end;

procedure SynthMultiplySpectra(var Spectrum: TSynthFoldedSpectrum; const Other: TSynthFoldedSpectrum);
var
  BinPos: integer;
  ProductRe: Double;
begin
  if (Spectrum.Size <> Other.Size) or (Spectrum.Count <> Other.Count) then
    raise Exception.Create('SynthMultiplySpectra: the spectra differ in length.');
  for BinPos := 0 to High(Spectrum.Re) do
  begin
    ProductRe := Spectrum.Re[BinPos] * Other.Re[BinPos] - Spectrum.Im[BinPos] * Other.Im[BinPos];
    Spectrum.Im[BinPos] := Spectrum.Re[BinPos] * Other.Im[BinPos] + Spectrum.Im[BinPos] * Other.Re[BinPos];
    Spectrum.Re[BinPos] := ProductRe;
  end;
end;

{ Output := Fft.Buffer[0..Size-1] (a linear result of Spans * Count samples, CircularFFT.irfft)
  folded around Count: the samples before the start (the buffer's last) and past Count added in. }
procedure FoldBuffer(var Fft: TSynthFFT; Count, Size, Spans: integer; var Output: array of Double);
var
  Before, SamplePos, OutPos: integer;
begin
  if Size = Count then
  begin
    Move(Fft.Buffer[0], Output[0], Count * SizeOf(Double));
    Exit;
  end;
  Before := (Size - Spans * Count) div 2;
  FillChar(Output[0], Count * SizeOf(Double), 0);
  OutPos := (((-Before) mod Count) + Count) mod Count;
  for SamplePos := Size - Before to Size - 1 do
  begin
    Output[OutPos] := Output[OutPos] + Fft.Buffer[SamplePos];
    Inc(OutPos);
    if OutPos = Count then OutPos := 0;
  end;
  OutPos := 0;
  for SamplePos := 0 to Size - Before - 1 do
  begin
    Output[OutPos] := Output[OutPos] + Fft.Buffer[SamplePos];
    Inc(OutPos);
    if OutPos = Count then OutPos := 0;
  end;
end;

function SynthFoldedFiltered(var Fft: TSynthFFT; const Spectrum: TSynthFoldedSpectrum;
  Gain: TSynthGain): TSynthSignal;
var
  PlanPos, BinCnt: integer;
  BinGain: Double;
begin
  PlanPos := PlanIndex(Fft, Spectrum.Size);
  for BinCnt := 0 to Spectrum.Size div 2 do
  begin
    BinGain := Gain(BinHz(BinCnt, Spectrum.Size));
    Fft.SpecRe[BinCnt] := Spectrum.Re[BinCnt] * BinGain;
    Fft.SpecIm[BinCnt] := Spectrum.Im[BinCnt] * BinGain;
  end;
  RealFFTInverse(Fft.Plans[PlanPos], Fft.SpecRe, Fft.SpecIm, Fft.Buffer);
  SetLength(Result, Spectrum.Count);
  FoldBuffer(Fft, Spectrum.Count, Spectrum.Size, Spectrum.Spans, Result);
end;

procedure SynthFilterFoldedInPlace(var Fft: TSynthFFT; var X: TSynthSignal; Gain: TSynthGain);
var
  SampleCount, Size: integer;
begin
  SampleCount := Length(X);
  if SampleCount = 0 then Exit;
  Size := SynthFoldedSize(SampleCount);
  PlanIndex(Fft, Size);
  Move(X[0], Fft.Buffer[0], SampleCount * SizeOf(Double));
  if Size > SampleCount then
    FillChar(Fft.Buffer[SampleCount], (Size - SampleCount) * SizeOf(Double), 0);
  FilterBuffer(Fft, Size, Gain);
  FoldBuffer(Fft, SampleCount, Size, 1, X);
end;

function SynthToneFilter(var Fft: TSynthFFT; const Channels: TSynthChannels;
  Lowpass: Double; Highpass: Double): TSynthChannels;
var
  ChannelCnt: integer;

  function ToneGain(Hz: Double): Double;
  begin
    Result := SynthHighpassGain(Hz, Highpass, 2) * SynthLowpassGain(Hz, Lowpass, 2);
  end;

begin
  SetLength(Result, Length(Channels));
  for ChannelCnt := 0 to High(Channels) do
    Result[ChannelCnt] := SynthFilteredCircular(Fft, Channels[ChannelCnt], @ToneGain);
end;

function SynthBandSweep(var Fft: TSynthFFT; const Noise: TSynthSignal;
  Centers: TSynthCurve; Width: Double): TSynthSignal;
var
  SampleCount, PaddedLen, BufLen, HalfFrame, FrameStart, MaxFramePos, FramePos,
    SourcePos, BufPos, MaxBufPos, PlanPos, BinCnt, SamplePos: integer;
  Window, Summed, Weight: TSynthSignal;
  Center, BinGain: Double;
begin
  SampleCount := Length(Noise);
  SetLength(Result, SampleCount);
  if SampleCount = 0 then Exit;
  HalfFrame := csSweepFrame div 2;
  BufLen := 2 * csSweepFrame;
  MaxBufPos := BufLen - 1;
  MaxFramePos := csSweepFrame - 1;
  // Noise sits at csSweepFrame in a padded signal of SampleCount + 2 frames.
  PaddedLen := SampleCount + 2 * csSweepFrame;
  Window := SynthHann(csSweepFrame);
  SetLength(Summed, PaddedLen + csSweepFrame);
  SetLength(Weight, PaddedLen + csSweepFrame);
  PlanPos := PlanIndex(Fft, BufLen);
  FrameStart := 0;
  while FrameStart <= PaddedLen - csSweepFrame do
  begin
    FillChar(Fft.Buffer[0], BufLen * SizeOf(Double), 0);
    for FramePos := 0 to MaxFramePos do
    begin
      SourcePos := FrameStart + FramePos - csSweepFrame;
      if (SourcePos >= 0) and (SourcePos < SampleCount) then
        Fft.Buffer[HalfFrame + FramePos] := Noise[SourcePos] * Window[FramePos];
    end;
    Center := Centers(EnsureRange((FrameStart + HalfFrame - csSweepFrame) /
      Max(SampleCount - 1, 1), 0.0, 1.0));
    RealFFTForward(Fft.Plans[PlanPos], Fft.Buffer, Fft.SpecRe, Fft.SpecIm);
    for BinCnt := 0 to BufLen div 2 do
    begin
      BinGain := SynthBandGain(BinHz(BinCnt, BufLen), Center, Width);
      Fft.SpecRe[BinCnt] := Fft.SpecRe[BinCnt] * BinGain;
      Fft.SpecIm[BinCnt] := Fft.SpecIm[BinCnt] * BinGain;
    end;
    RealFFTInverse(Fft.Plans[PlanPos], Fft.SpecRe, Fft.SpecIm, Fft.Buffer);
    // The buffer of a frame starts HalfFrame before the frame.
    for BufPos := 0 to MaxBufPos do
      Summed[FrameStart + BufPos] := Summed[FrameStart + BufPos] + Fft.Buffer[BufPos];
    for FramePos := 0 to MaxFramePos do
      Weight[FrameStart + HalfFrame + FramePos] :=
        Weight[FrameStart + HalfFrame + FramePos] + Window[FramePos];
    Inc(FrameStart, csSweepHop);
  end;
  for SamplePos := 0 to SampleCount - 1 do
  begin
    BufPos := HalfFrame + csSweepFrame + SamplePos;
    Result[SamplePos] := Summed[BufPos] / Max(Weight[BufPos], csSweepWeightFloor);
  end;
end;

function SynthTonePhase(Hz: Double; Count: integer): TSynthSignal;
var
  SamplePos: integer;
  Sum: Double;
begin
  SetLength(Result, Count);
  Sum := 0;
  for SamplePos := 0 to Count - 1 do
  begin
    Sum := Sum + Hz;
    Result[SamplePos] := 2 * csSynthPi * Sum / csSynthRate;
  end;
end;

function SynthTonePhase(const Hz: TSynthSignal): TSynthSignal;
var
  SamplePos: integer;
  Sum: Double;
begin
  SetLength(Result, Length(Hz));
  Sum := 0;
  for SamplePos := 0 to High(Hz) do
  begin
    Sum := Sum + Hz[SamplePos];
    Result[SamplePos] := 2 * csSynthPi * Sum / csSynthRate;
  end;
end;

function SynthFades(Count: integer; FadeIn, FadeOut: Double): TSynthSignal;
var
  SamplePos, RampLen, SideCnt: integer;
  Seconds, RampValue: Double;
begin
  SetLength(Result, Count);
  if Count = 0 then Exit;
  for SamplePos := 0 to Count - 1 do
    Result[SamplePos] := 1.0;
  for SideCnt := 0 to 1 do
  begin
    if SideCnt = 0 then Seconds := FadeIn * csSynthRate else Seconds := FadeOut * csSynthRate;
    RampLen := Min(Max(2, Trunc(Seconds)), Count div 2);
    for SamplePos := 0 to RampLen - 1 do
    begin
      RampValue := 0.5 - 0.5 * Cos(csSynthPi * SamplePos / RampLen);
      if SideCnt = 0 then
        Result[SamplePos] := Result[SamplePos] * RampValue
      else
        Result[Count - 1 - SamplePos] := Result[Count - 1 - SamplePos] * RampValue;
    end;
  end;
  Result[0] := 0.0;
  Result[Count - 1] := 0.0;
end;

function SynthSampleCount(Seconds: Double): integer;
begin
  Result := Trunc(Seconds * csSynthRate);
end;

function SynthSampleCount(Seconds, MoreSeconds: Double): integer;
var
  Sum: Double;
begin
  Sum := Seconds + MoreSeconds;
  Result := SynthSampleCount(Sum);
end;

function SynthRound(Value: Double; Decimals: integer): Double;
var
  Factor: Double;
  I: integer;
begin
  // 10^0..10^15 are exactly representable, so the stepped product stays exact.
  Factor := 1.0;
  for I := 1 to Decimals do Factor := Factor * 10.0;
  Result := Round(Value * Factor) / Factor;
end;

function SynthRms(const X: TSynthSignal): Double;
var
  SamplePos: integer;
begin
  Result := 0;
  if Length(X) = 0 then Exit;
  for SamplePos := 0 to High(X) do Result := Result + Sqr(X[SamplePos]);
  Result := Sqrt(Result / Length(X));
end;

procedure SynthLinearFadeOut(var X: TSynthSignal; FadeCount: integer);
var
  FadePos, FirstPos: integer;
  Step: Double;
begin
  FadeCount := Min(FadeCount, Length(X));
  if FadeCount < 2 then Exit; // linspace(1, 0, 1) is [1]
  FirstPos := Length(X) - FadeCount;
  Step := -1.0 / (FadeCount - 1);
  for FadePos := 0 to FadeCount - 2 do
    X[FirstPos + FadePos] := X[FirstPos + FadePos] * (FadePos * Step + 1.0);
  X[High(X)] := X[High(X)] * 0.0;
end;

function SynthPeak(const X: TSynthSignal): Double;
var
  SamplePos: integer;
begin
  Result := 0;
  for SamplePos := 0 to High(X) do
    if Abs(X[SamplePos]) > Result then Result := Abs(X[SamplePos]);
end;

procedure SynthScaleToPeak(var X: TSynthSignal; Floor: Double);
var
  SamplePos: integer;
  Peak: Double;
begin
  Peak := Max(SynthPeak(X), Floor);
  for SamplePos := 0 to High(X) do
    X[SamplePos] := X[SamplePos] / Peak;
end;

procedure SynthRealFFT(var Fft: TSynthFFT; const X: TSynthSignal; out Re, Im: TSynthSignal);
var
  PlanPos, BinCount: integer;
begin
  if Length(X) = 0 then
    raise Exception.Create('SynthRealFFT: no samples.');
  PlanPos := PlanIndex(Fft, Length(X));
  BinCount := Length(X) div 2 + 1;
  RealFFTForward(Fft.Plans[PlanPos], X, Fft.SpecRe, Fft.SpecIm);
  Re := Copy(Fft.SpecRe, 0, BinCount);
  Im := Copy(Fft.SpecIm, 0, BinCount);
end;

function SynthInverseRealFFT(var Fft: TSynthFFT; const Re, Im: TSynthSignal; Size: integer): TSynthSignal;
var
  PlanPos, BinCount: integer;
begin
  BinCount := Size div 2 + 1;
  if (Size < 1) or (Length(Re) < BinCount) or (Length(Im) < BinCount) then
    raise Exception.Create('SynthInverseRealFFT: the spectrum needs Size div 2 + 1 bins.');
  PlanPos := PlanIndex(Fft, Size);
  Move(Re[0], Fft.SpecRe[0], BinCount * SizeOf(Double));
  Move(Im[0], Fft.SpecIm[0], BinCount * SizeOf(Double));
  SetLength(Result, Size);
  RealFFTInverse(Fft.Plans[PlanPos], Fft.SpecRe, Fft.SpecIm, Result);
end;

function SynthHann(Count: integer): TSynthSignal;
var
  SamplePos: integer;
begin
  SetLength(Result, Max(Count, 0));
  if Count = 1 then
    Result[0] := 1.0
  else
    for SamplePos := 0 to Count - 1 do
      Result[SamplePos] := 0.5 + 0.5 * Cos(csSynthPi * (1 - Count + 2 * SamplePos) / (Count - 1));
end;

// LUFS of a mean K-weighted power above 1e-20, else NegInfinity.
function LufsOfPower(Power: Double): Double;
begin
  if Power > 1e-20 then
    Result := csLufsOffset + 10 * Log10(Power)
  else
    Result := NegInfinity;
end;

function SynthLoudness(var Fft: TSynthFFT; const Channels: TSynthChannels): Double;
var
  ChannelCnt, SampleCount, PaddedLen, SamplePos, WindowStart: integer;
  Padded, Weighted, Power, Total: TSynthSignal;
  Loudest, WindowMean: Double;
begin
  SampleCount := ChannelLength(Channels, 'SynthLoudness');
  PaddedLen := Max(SampleCount, csMomentaryWindow);
  SetLength(Power, PaddedLen);
  for ChannelCnt := 0 to High(Channels) do
  begin
    Padded := Copy(Channels[ChannelCnt]);
    SetLength(Padded, PaddedLen);
    Weighted := SynthFiltered(Fft, Padded, @SynthKWeightingGain);
    for SamplePos := 0 to PaddedLen - 1 do
      Power[SamplePos] := Power[SamplePos] + Weighted[SamplePos] * Weighted[SamplePos];
  end;
  SetLength(Total, PaddedLen + 1);
  Total[0] := 0;
  for SamplePos := 0 to PaddedLen - 1 do
    Total[SamplePos + 1] := Total[SamplePos] + Power[SamplePos];
  Loudest := 0;
  WindowStart := 0;
  while WindowStart <= PaddedLen - csMomentaryWindow do
  begin
    WindowMean := (Total[WindowStart + csMomentaryWindow] - Total[WindowStart]) / csMomentaryWindow;
    if WindowMean > Loudest then Loudest := WindowMean;
    Inc(WindowStart, csMomentaryStep);
  end;
  Result := LufsOfPower(Loudest);
end;

function SynthLoudness(var Fft: TSynthFFT; const X: TSynthSignal): Double;
var
  Channels: TSynthChannels;
begin
  SetLength(Channels, 1);
  Channels[0] := X;
  Result := SynthLoudness(Fft, Channels);
end;

// The gated loudness of StepCount 100 ms steps of K-weighted power (LoudnessMeter.integrated).
function GatedLoudnessOfSteps(const Steps: TSynthSignal; StepCount: integer): Double;
var
  GateCount, GateCnt, KeptCount: integer;
  Gates, Levels: TSynthSignal;
  KeptSum, RelativeGate: Double;
begin
  if StepCount < 4 then Exit(NegInfinity);
  // Gating blocks of 400 ms (4 steps, 75 % overlap); gates -70 LUFS and -10 LU.
  GateCount := StepCount - 3;
  SetLength(Gates, GateCount);
  SetLength(Levels, GateCount);
  KeptSum := 0;
  KeptCount := 0;
  for GateCnt := 0 to GateCount - 1 do
  begin
    Gates[GateCnt] := (Steps[GateCnt] + Steps[GateCnt + 1] + Steps[GateCnt + 2] +
      Steps[GateCnt + 3]) / (4 * csGateStep);
    if Gates[GateCnt] > 0 then
      Levels[GateCnt] := csLufsOffset + 10 * Log10(Gates[GateCnt])
    else
      Levels[GateCnt] := NegInfinity;
    if Levels[GateCnt] > -70.0 then
    begin
      KeptSum := KeptSum + Gates[GateCnt];
      Inc(KeptCount);
    end;
  end;
  if KeptCount = 0 then Exit(NegInfinity);
  RelativeGate := csLufsOffset + 10 * Log10(KeptSum / KeptCount) - 10.0;
  KeptSum := 0;
  KeptCount := 0;
  for GateCnt := 0 to GateCount - 1 do
    if (Levels[GateCnt] > -70.0) and (Levels[GateCnt] > RelativeGate) then
    begin
      KeptSum := KeptSum + Gates[GateCnt];
      Inc(KeptCount);
    end;
  Result := csLufsOffset + 10 * Log10(KeptSum / KeptCount);
end;

function SynthIntegratedLoudness(var Fft: TSynthFFT; const Channels: TSynthChannels; Folded: boolean): Double;
var
  SampleCount, BlockLow, BlockHigh, ExtLen, ChannelCnt, ExtPos, SourcePos, SamplePos: integer;
  Ext, Weighted, BlockPower, Steps: TSynthSignal;
begin
  SampleCount := ChannelLength(Channels, 'SynthIntegratedLoudness');
  // Power per 100 ms step; a last partial step is dropped below.
  SetLength(Steps, SampleCount div csGateStep + 1);
  // Blocks of 10 s, each K-weighted circularly with 0.5 s of signal (or zeros) on each side.
  BlockLow := 0;
  while BlockLow < SampleCount do
  begin
    BlockHigh := Min(SampleCount, BlockLow + csLoudnessBlock);
    ExtLen := BlockHigh - BlockLow + 2 * csLoudnessMargin;
    SetLength(Ext, ExtLen);
    BlockPower := nil;
    SetLength(BlockPower, BlockHigh - BlockLow);
    for ChannelCnt := 0 to High(Channels) do
    begin
      for ExtPos := 0 to ExtLen - 1 do
      begin
        SourcePos := BlockLow - csLoudnessMargin + ExtPos;
        if (SourcePos >= 0) and (SourcePos < SampleCount) then
          Ext[ExtPos] := Channels[ChannelCnt][SourcePos]
        else
          Ext[ExtPos] := 0;
      end;
      if Folded then
      begin
        SynthFilterFoldedInPlace(Fft, Ext, @SynthKWeightingGain);
        Weighted := Ext;
      end
      else
        Weighted := SynthFilteredCircular(Fft, Ext, @SynthKWeightingGain);
      for SamplePos := 0 to BlockHigh - BlockLow - 1 do
        BlockPower[SamplePos] := BlockPower[SamplePos] +
          Sqr(Weighted[SamplePos + csLoudnessMargin]);
    end;
    for SamplePos := BlockLow to BlockHigh - 1 do
      Steps[SamplePos div csGateStep] := Steps[SamplePos div csGateStep] +
        BlockPower[SamplePos - BlockLow];
    BlockLow := BlockHigh;
  end;
  Result := GatedLoudnessOfSteps(Steps, SampleCount div csGateStep);
end;

function SynthRecordingLoudness(const Channels: TSynthChannels): Double;
var
  ChannelPos, SamplePos, SampleCount: integer;
  Steps: TSynthSignal;
  Input, Shelved, Weighted, ShelfState1, ShelfState2, RlbState1, RlbState2: Double;
begin
  SampleCount := ChannelLength(Channels, 'SynthRecordingLoudness');
  SetLength(Steps, SampleCount div csGateStep + 1);
  for ChannelPos := 0 to High(Channels) do
  begin
    ShelfState1 := 0;
    ShelfState2 := 0;
    RlbState1 := 0;
    RlbState2 := 0;
    // Both biquads in transposed direct form II.
    for SamplePos := 0 to SampleCount - 1 do
    begin
      // In digital silence the states would shrink to denormal numbers, over 40 times slower.
      if (SamplePos mod csGateStep = 0) and
        (Abs(ShelfState1) + Abs(ShelfState2) + Abs(RlbState1) + Abs(RlbState2) < 1e-30) then
      begin
        ShelfState1 := 0;
        ShelfState2 := 0;
        RlbState1 := 0;
        RlbState2 := 0;
      end;
      Input := Channels[ChannelPos][SamplePos];
      Shelved := csShelfB[0] * Input + ShelfState1;
      ShelfState1 := csShelfB[1] * Input - csShelfA[1] * Shelved + ShelfState2;
      ShelfState2 := csShelfB[2] * Input - csShelfA[2] * Shelved;
      Weighted := csRlbB[0] * Shelved + RlbState1;
      RlbState1 := csRlbB[1] * Shelved - csRlbA[1] * Weighted + RlbState2;
      RlbState2 := csRlbB[2] * Shelved - csRlbA[2] * Weighted;
      Steps[SamplePos div csGateStep] := Steps[SamplePos div csGateStep] + Sqr(Weighted);
    end;
  end;
  Result := GatedLoudnessOfSteps(Steps, SampleCount div csGateStep);
end;

function SynthKWeightedPower(var Fft: TSynthFFT; const Channels: TSynthChannels): TSynthSignal;
var
  ChannelCnt, SamplePos: integer;
  Weighted: TSynthSignal;
begin
  Result := nil;
  SetLength(Result, ChannelLength(Channels, 'SynthKWeightedPower'));
  for ChannelCnt := 0 to High(Channels) do
  begin
    Weighted := Copy(Channels[ChannelCnt]);
    SynthFilterFoldedInPlace(Fft, Weighted, @SynthKWeightingGain);
    for SamplePos := 0 to High(Result) do Result[SamplePos] := Result[SamplePos] + Sqr(Weighted[SamplePos]);
  end;
end;

function SynthGatedLoudness(const Power: TSynthSignal; FirstPos, EndPos: integer): Double;
var
  Steps: TSynthSignal;
  StepCount, StepPos, SamplePos: integer;
begin
  StepCount := Max(0, EndPos - FirstPos) div csGateStep;
  SetLength(Steps, StepCount);
  for StepPos := 0 to StepCount - 1 do
  begin
    Steps[StepPos] := 0;
    for SamplePos := FirstPos + StepPos * csGateStep to FirstPos + (StepPos + 1) * csGateStep - 1 do
      Steps[StepPos] := Steps[StepPos] + Power[SamplePos];
  end;
  Result := GatedLoudnessOfSteps(Steps, StepCount);
end;

// I0, the modified Bessel function of the first kind (its power series), for numpy.kaiser.
function BesselI0(X: Double): Double;
var
  Term: Double;
  K: integer;
begin
  Result := 1;
  Term := 1;
  K := 1;
  repeat
    Term := Term * Sqr(X / (2 * K));
    Result := Result + Term;
    Inc(K);
  until Term < Result * 1e-17;
end;

function SynthTruePeak(const Channels: TSynthChannels): Double;
const
  csOversample = 4;
  csTapsHalf = 12;
  csTapCount = 2 * csTapsHalf * csOversample + 1;
var
  Filter: array[0..csTapCount - 1] of Double;
  Taps: array of Double;
  TapPos, Phase, ChannelCnt, SampleCount, SamplePos, InputPos, TapCount: integer;
  Arg, Sum: Double;
  X: TSynthSignal;
begin
  // A Kaiser-windowed sinc (beta 8) over k = -48..48; phase p of the 4x upsampled signal uses taps p, p+4, ...
  for TapPos := 0 to csTapCount - 1 do
  begin
    Arg := (TapPos - csTapsHalf * csOversample) / csOversample;
    if Arg = 0 then Filter[TapPos] := 1 else Filter[TapPos] := Sin(csSynthPi * Arg) / (csSynthPi * Arg);
    Filter[TapPos] := Filter[TapPos] * BesselI0(8.0 * Sqrt(Max(0.0, 1 - Sqr(2 * TapPos / (csTapCount - 1) - 1)))) /
      BesselI0(8.0);
  end;
  Result := 0;
  SampleCount := ChannelLength(Channels, 'SynthTruePeak');
  for ChannelCnt := 0 to High(Channels) do
  begin
    X := Channels[ChannelCnt];
    Result := Max(Result, SynthPeak(X));
    for Phase := 1 to csOversample - 1 do
    begin
      TapCount := 0;
      Taps := nil;
      TapPos := Phase;
      while TapPos < csTapCount do
      begin
        SetLength(Taps, TapCount + 1);
        Taps[TapCount] := Filter[TapPos];
        Inc(TapCount);
        Inc(TapPos, csOversample);
      end;
      // numpy.convolve(x, taps, 'full')[12 : 12 + n]
      for SamplePos := 0 to SampleCount - 1 do
      begin
        Sum := 0;
        InputPos := SamplePos + csTapsHalf;
        for TapPos := Max(0, InputPos - SampleCount + 1) to Min(TapCount - 1, InputPos) do
          Sum := Sum + Taps[TapPos] * X[InputPos - TapPos];
        if Abs(Sum) > Result then Result := Abs(Sum);
      end;
    end;
  end;
end;

function SynthQuantile(var X: TSynthSignal; Fraction: Double): Double;

  function Select(Rank: integer): Double;
  var
    LowPos, HighPos, Left, Right: integer;
    Pivot, Swap: Double;
  begin
    LowPos := 0;
    HighPos := Length(X) - 1;
    while LowPos < HighPos do
    begin
      Pivot := X[(LowPos + HighPos) div 2];
      Left := LowPos;
      Right := HighPos;
      while Left <= Right do
      begin
        while X[Left] < Pivot do Inc(Left);
        while X[Right] > Pivot do Dec(Right);
        if Left <= Right then
        begin
          Swap := X[Left];
          X[Left] := X[Right];
          X[Right] := Swap;
          Inc(Left);
          Dec(Right);
        end;
      end;
      if Rank <= Right then HighPos := Right
      else if Rank >= Left then LowPos := Left
      else Exit(X[Rank]);
    end;
    Result := X[Rank];
  end;

var
  Position: Double;
  Below: integer;
  BelowValue: Double;
begin
  Position := Fraction * (Length(X) - 1);
  Below := Floor(Position);
  BelowValue := Select(Below);
  if Below + 1 > High(X) then Exit(BelowValue);
  Result := BelowValue + (Select(Below + 1) - BelowValue) * (Position - Below);
end;

function SynthFinishSound(var Fft: TSynthFFT; const X: TSynthSignal; Intensity: Double;
  FadeIn: Double; FadeOut: Double): TSynthSignal;
var
  SampleCount, SamplePos: integer;
  Shaped, Envelope, Hann: TSynthSignal;
  MeanValue, HannMean, Level, Gain, Peak, Ceiling: Double;
  Rounded: Single;

  function Highpass25(Hz: Double): Double;
  begin
    Result := SynthHighpassGain(Hz, 25.0, 2);
  end;

begin
  SampleCount := Length(X);
  SetLength(Result, SampleCount);
  if SampleCount = 0 then Exit;
  Shaped := SynthFiltered(Fft, X, @Highpass25);
  Envelope := SynthFades(SampleCount, FadeIn, FadeOut);
  for SamplePos := 0 to SampleCount - 1 do
    Shaped[SamplePos] := Shaped[SamplePos] * Envelope[SamplePos];
  // The mean is removed under a Hann (0 at both ends), so the ends stay at zero.
  Hann := SynthHann(SampleCount);
  MeanValue := 0;
  HannMean := 0;
  for SamplePos := 0 to SampleCount - 1 do
  begin
    MeanValue := MeanValue + Shaped[SamplePos];
    HannMean := HannMean + Hann[SamplePos];
  end;
  MeanValue := MeanValue / SampleCount;
  HannMean := HannMean / SampleCount;
  if HannMean > 0 then
    for SamplePos := 0 to SampleCount - 1 do
      Shaped[SamplePos] := Shaped[SamplePos] - MeanValue / HannMean * Hann[SamplePos];
  Level := SynthLoudness(Fft, Shaped);
  if IsInfinite(Level) then
    Gain := 1.0
  else
  begin
    Gain := Power(10, (csSynthSoundLufs - Level + (Intensity - 0.5) * csSynthIntensityDb) / 20);
    Peak := SynthPeak(Shaped) * Gain;
    Ceiling := Power(10, csSynthPeakCeilingDb / 20);
    if Peak > Ceiling then
      Gain := Gain * (Ceiling / Peak);
  end;
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Rounded := Shaped[SamplePos] * Gain;
    Result[SamplePos] := Rounded;
  end;
end;

function SynthMusicLevelGain(var Fft: TSynthFFT; const Channels: TSynthChannels): Double;
var
  Level: Double;
begin
  Result := SynthMusicLevelGain(Fft, Channels, Level);
end;

function SynthMusicLevelGain(var Fft: TSynthFFT; const Channels: TSynthChannels; out Level: Double;
  Folded: boolean): Double;
begin
  Level := SynthIntegratedLoudness(Fft, Channels, Folded);
  if IsInfinite(Level) then
    Result := 1.0
  else
    Result := Power(10, (csSynthMusicLufs - Level) / 20);
end;

function SynthFinishMusic(const Channels: TSynthChannels; Gain: Double): TSynthChannels;
var
  ChannelCnt: integer;
begin
  SetLength(Result, Length(Channels));
  for ChannelCnt := 0 to High(Channels) do Result[ChannelCnt] := Copy(Channels[ChannelCnt]);
  SynthFinishMusicInPlace(Result, Gain);
end;

procedure SynthFinishMusicInPlace(var Channels: TSynthChannels; Gain: Double);
var
  ChannelCnt, SamplePos: integer;
  Rounded: Single;
begin
  for ChannelCnt := 0 to High(Channels) do
    for SamplePos := 0 to High(Channels[ChannelCnt]) do
    begin
      Rounded := Channels[ChannelCnt][SamplePos] * Gain;
      Channels[ChannelCnt][SamplePos] := Rounded;
    end;
end;

function SynthWavSample(X: Double): smallint;
var
  Scaled: Double;
begin
  Scaled := X * 32767;
  if Scaled <= -32768 then
    Result := -32768
  else if Scaled >= 32767 then
    Result := 32767
  else
    Result := smallint(Round(Scaled));
end;

procedure SynthWriteWav(Stream: TStream; const Channels: TSynthChannels);
const
  csFramesPerWrite = 4096;
var
  ChannelCount, FrameCount, ChannelCnt, FrameLow, FrameHigh, FramePos, RawPos: integer;
  Raw: array of smallint;
begin
  FrameCount := ChannelLength(Channels, 'SynthWriteWav');
  ChannelCount := Length(Channels);
  WriteWav16Header(Stream, ChannelCount, csSynthRate, FrameCount);
  SetLength(Raw, csFramesPerWrite * ChannelCount);
  FrameLow := 0;
  while FrameLow < FrameCount do
  begin
    FrameHigh := Min(FrameCount, FrameLow + csFramesPerWrite);
    RawPos := 0;
    for FramePos := FrameLow to FrameHigh - 1 do
      for ChannelCnt := 0 to ChannelCount - 1 do
      begin
        Raw[RawPos] := NtoLE(SynthWavSample(Channels[ChannelCnt][FramePos]));
        Inc(RawPos);
      end;
    Stream.WriteBuffer(Raw[0], RawPos * SizeOf(smallint));
    FrameLow := FrameHigh;
  end;
end;

procedure SynthWriteWav(const FileName: string; const Channels: TSynthChannels);
var
  FileStream: TFileStream;
begin
  FileStream := TFileStream.Create(FileName, fmCreate);
  try
    SynthWriteWav(FileStream, Channels);
  finally
    FileStream.Free;
  end;
end;

function SynthCreatePartFile(const FileName: string): TFileStream;
begin
  Result := TFileStream.Create(FileName + '.part', fmCreate);
end;

procedure SynthCommitPartFile(var Stream: TFileStream; const FileName: string);
var
  PartName: string;
begin
  PartName := FileName + '.part';
  FreeAndNil(Stream);
  // RenameFile replaces the target on Unix; on Windows it must be deleted first.
  {$IFDEF WINDOWS}
  if FileExists(FileName) and not DeleteFile(FileName) then
  begin
    DeleteFile(PartName);
    raise Exception.Create('Cannot replace ' + FileName + '.');
  end;
  {$ENDIF}
  if not RenameFile(PartName, FileName) then
    raise Exception.Create('Cannot rename ' + PartName + ' to ' + FileName + '; the whole file is kept in ' +
      PartName + '.');
end;

procedure SynthDropPartFile(var Stream: TFileStream; const FileName: string);
begin
  FreeAndNil(Stream);
  if FileExists(FileName + '.part') then DeleteFile(FileName + '.part');
end;

procedure SynthWriteWavFile(const FileName: string; const Channels: TSynthChannels);
var
  Stream: TFileStream;
begin
  Stream := SynthCreatePartFile(FileName);
  try
    SynthWriteWav(Stream, Channels);
  except
    SynthDropPartFile(Stream, FileName);
    raise;
  end;
  SynthCommitPartFile(Stream, FileName);
end;

procedure SynthWriteTextFile(const FileName, Text: string);
var
  Stream: TFileStream;
begin
  Stream := SynthCreatePartFile(FileName);
  try
    if Text <> '' then Stream.WriteBuffer(Text[1], Length(Text));
  except
    SynthDropPartFile(Stream, FileName);
    raise;
  end;
  SynthCommitPartFile(Stream, FileName);
end;

function SynthReadWav(const FileName: string; out SampleRate: integer; Int16Scale: Double;
  MaxChannels: integer): TSynthChannels;
const
  csFormatPcm = 1;
  csFormatFloat = 3;
  csFormatExtensible = $FFFE;
var
  Input: TFileStream;
  ChunkId: array[0..3] of AnsiChar;
  ChunkSize, Rate: longword;
  FormatTag, ChannelCount, BlockAlign, Bits, SubFormat: word;
  HasFormat: boolean;
  Raw: array of byte;
  ByteCount, FrameCount, FramePos, BytePos, NextChunk: Int64;
  ChannelPos, SampleBytes: integer;
  Value: Double;
  Int32Value: longint;
  Single32: single;
  Double64: double;

  procedure Unreadable(const Reason: string);
  begin
    raise ESynthWavUnreadable.Create(Reason);
  end;

  procedure ReadExact(var Buffer; Count: integer);
  begin
    if Input.Read(Buffer, Count) <> Count then Unreadable('the file ends inside a chunk header');
  end;

begin
  Result := nil;
  SampleRate := 0;
  HasFormat := False;
  FormatTag := 0;
  ChannelCount := 0;
  Bits := 0;
  Input := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
  try
    if Input.Read(ChunkId, 4) <> 4 then Unreadable('not a WAV file (no RIFF header)');
    if ChunkId <> 'RIFF' then Unreadable('not a WAV file (no RIFF header)');
    ReadExact(ChunkSize, 4);
    ReadExact(ChunkId, 4);
    if ChunkId <> 'WAVE' then Unreadable('not a WAV file (a RIFF file of another kind)');
    while Input.Position + 8 <= Input.Size do
    begin
      ReadExact(ChunkId, 4);
      ReadExact(ChunkSize, 4);
      ChunkSize := LEtoN(ChunkSize);
      NextChunk := Input.Position + ChunkSize + (ChunkSize and 1);
      if ChunkId = 'fmt ' then
      begin
        if ChunkSize < 16 then Unreadable('its format chunk is too short');
        ReadExact(FormatTag, 2);
        ReadExact(ChannelCount, 2);
        ReadExact(Rate, 4);
        ReadExact(ChunkSize, 4);
        ReadExact(BlockAlign, 2);
        ReadExact(Bits, 2);
        FormatTag := LEtoN(FormatTag);
        ChannelCount := LEtoN(ChannelCount);
        Rate := LEtoN(Rate);
        Bits := LEtoN(Bits);
        if (FormatTag = csFormatExtensible) and (NextChunk - Input.Position >= 10) then
        begin
          // cbSize, valid bits, channel mask, then the sub-format GUID whose first 2 bytes are the format.
          Input.Seek(8, soFromCurrent);
          ReadExact(SubFormat, 2);
          FormatTag := LEtoN(SubFormat);
        end;
        if not (((FormatTag = csFormatPcm) and (Bits in [8, 16, 24, 32])) or
          ((FormatTag = csFormatFloat) and (Bits in [32, 64]))) then
          Unreadable(Format('its samples are of format %d with %d bits (read: PCM of 8, 16, 24 or 32 bits, ' +
            'float of 32 or 64 bits)', [FormatTag, Bits]));
        if ChannelCount < 1 then Unreadable('it has no channels');
        if (MaxChannels > 0) and (ChannelCount > MaxChannels) then
          Unreadable(Format('it has %d channels; at most %d are read (mix it down first)', [ChannelCount, MaxChannels]));
        if (Rate < csSynthWavLowestRate) or (Rate > csSynthWavHighestRate) then
          Unreadable(Format('its sample rate is %u Hz; it must be %d to %d Hz', [Rate, csSynthWavLowestRate,
            csSynthWavHighestRate]));
        HasFormat := True;
      end
      else if ChunkId = 'data' then
      begin
        if not HasFormat then Unreadable('its data comes before its format chunk');
        SampleBytes := Bits div 8;
        // A data chunk cut short (a file still being written) is read as far as it goes.
        ByteCount := Min(Int64(ChunkSize), Input.Size - Input.Position);
        FrameCount := ByteCount div (SampleBytes * ChannelCount);
        SetLength(Raw, FrameCount * SampleBytes * ChannelCount);
        if Length(Raw) > 0 then Input.ReadBuffer(Raw[0], Length(Raw));
        SetLength(Result, ChannelCount);
        for ChannelPos := 0 to ChannelCount - 1 do SetLength(Result[ChannelPos], FrameCount);
        BytePos := 0;
        for FramePos := 0 to FrameCount - 1 do
          for ChannelPos := 0 to ChannelCount - 1 do
          begin
            case SampleBytes of
              1: Value := (Raw[BytePos] - 128) / 128;
              2: Value := smallint(Raw[BytePos] or (Raw[BytePos + 1] shl 8)) / Int16Scale;
              3: Value := (longint((Raw[BytePos] shl 8) or (Raw[BytePos + 1] shl 16) or
                   (longword(Raw[BytePos + 2]) shl 24)) div 256) / 8388608;
              4:
                begin
                  Int32Value := longint(longword(Raw[BytePos]) or (longword(Raw[BytePos + 1]) shl 8) or
                    (longword(Raw[BytePos + 2]) shl 16) or (longword(Raw[BytePos + 3]) shl 24));
                  if FormatTag = csFormatFloat then
                  begin
                    Move(Int32Value, Single32, 4);
                    Value := Single32;
                    if IsNan(Value) or IsInfinite(Value) then Unreadable('its samples include NaN or infinity');
                  end
                  else Value := Int32Value / 2147483648.0;
                end;
            else
              begin
                Move(Raw[BytePos], Double64, 8);
                Value := Double64;
                if IsNan(Value) or IsInfinite(Value) then Unreadable('its samples include NaN or infinity');
              end;
            end;
            Result[ChannelPos][FramePos] := Value;
            Inc(BytePos, SampleBytes);
          end;
        SampleRate := Rate;
        if FrameCount = 0 then Unreadable('no audio samples');
        Exit;
      end;
      Input.Position := NextChunk;
    end;
    if HasFormat then Unreadable('no audio samples') else Unreadable('it has no format chunk');
  finally
    Input.Free;
  end;
end;

function SynthResample(const X: TSynthSignal; SourceRate, TargetRate: integer): TSynthSignal;
var
  Wave, Resampled: TNNetVolume;
  SamplePos: integer;
begin
  Resampled := nil;
  Wave := TNNetVolume.Create(Length(X), 1, 1);
  try
    for SamplePos := 0 to High(X) do Wave.FData[SamplePos] := X[SamplePos];
    Resampled := ResampleVolume(Wave, SourceRate, TargetRate);
    SetLength(Result, Resampled.Size);
    for SamplePos := 0 to Resampled.Size - 1 do Result[SamplePos] := Resampled.FData[SamplePos];
  finally
    Resampled.Free;
    Wave.Free;
  end;
end;

function SynthSeedFromText(const Text: string): longword;
begin
  Result := crc32(0, nil, 0);
  if Length(Text) > 0 then
    Result := crc32(Result, PByte(PChar(Text)), Length(Text));
end;

procedure SynthRandomInit(var Rng: TSynthRandom; Seed: QWord);
var
  StateCnt: integer;
begin
  // The SplitMix64 sequence from Seed fills the 256-bit state.
  for StateCnt := 0 to 3 do
  begin
    Rng.State[StateCnt] := SplitMix64(Seed);
    Seed := Seed + QWord($9E3779B97F4A7C15);
  end;
  Rng.HasSpareNormal := false;
  Rng.SpareNormal := 0;
end;

procedure SynthRandomInit(var Rng: TSynthRandom; const SeedText: string);
begin
  SynthRandomInit(Rng, QWord(SynthSeedFromText(SeedText)));
end;

function SynthRandomNext(var Rng: TSynthRandom): QWord;
var
  Shifted: QWord;
begin
  Result := RolQWord(Rng.State[1] * 5, 7) * 9;
  Shifted := Rng.State[1] shl 17;
  Rng.State[2] := Rng.State[2] xor Rng.State[0];
  Rng.State[3] := Rng.State[3] xor Rng.State[1];
  Rng.State[1] := Rng.State[1] xor Rng.State[2];
  Rng.State[0] := Rng.State[0] xor Rng.State[3];
  Rng.State[2] := Rng.State[2] xor Shifted;
  Rng.State[3] := RolQWord(Rng.State[3], 45);
end;

function SynthRandomUniform(var Rng: TSynthRandom): Double;
begin
  Result := (SynthRandomNext(Rng) shr 11) * (1.0 / 9007199254740992.0);
end;

function SynthRandomUniform(var Rng: TSynthRandom; Low, High: Double): Double;
begin
  Result := Low + (High - Low) * SynthRandomUniform(Rng);
end;

function SynthRandomUniforms(var Rng: TSynthRandom; Count: integer;
  Low, High: Double): TSynthSignal;
var
  SamplePos: integer;
begin
  SetLength(Result, Count);
  for SamplePos := 0 to Count - 1 do
    Result[SamplePos] := SynthRandomUniform(Rng, Low, High);
end;

function SynthRandomNormal(var Rng: TSynthRandom): Double;
var
  U, V, Radius2, Scale: Double;
begin
  if Rng.HasSpareNormal then
  begin
    Rng.HasSpareNormal := false;
    Exit(Rng.SpareNormal);
  end;
  repeat
    U := 2 * SynthRandomUniform(Rng) - 1;
    V := 2 * SynthRandomUniform(Rng) - 1;
    Radius2 := U * U + V * V;
  until (Radius2 > 0) and (Radius2 < 1);
  Scale := Sqrt(-2 * Ln(Radius2) / Radius2);
  Rng.SpareNormal := V * Scale;
  Rng.HasSpareNormal := true;
  Result := U * Scale;
end;

function SynthRandomNormal(var Rng: TSynthRandom; Mean, Std: Double): Double;
begin
  Result := Mean + Std * SynthRandomNormal(Rng);
end;

function SynthRandomNormals(var Rng: TSynthRandom; Count: integer): TSynthSignal;
var
  SamplePos: integer;
begin
  SetLength(Result, Count);
  for SamplePos := 0 to Count - 1 do
    Result[SamplePos] := SynthRandomNormal(Rng);
end;

function SynthRandomGamma(var Rng: TSynthRandom; Shape: Double): Double;
var
  Offset, Spread, Normal, Cube, Uniform: Double;
begin
  if not (Shape > 0) then
    raise Exception.Create('SynthRandomGamma: Shape must be above 0.');
  if Shape < 1 then
  begin
    Result := SynthRandomGamma(Rng, Shape + 1);
    // 1 - U lies in (0, 1]: never a power of 0.
    Exit(Result * Power(1 - SynthRandomUniform(Rng), 1 / Shape));
  end;
  Offset := Shape - 1 / 3;
  Spread := 1 / Sqrt(9 * Offset);
  repeat
    repeat
      Normal := SynthRandomNormal(Rng);
      Cube := 1 + Spread * Normal;
    until Cube > 0;
    Cube := Cube * Cube * Cube;
    Uniform := 1 - SynthRandomUniform(Rng);
    if Uniform < 1 - 0.0331 * Sqr(Sqr(Normal)) then Exit(Offset * Cube);
  until Ln(Uniform) < 0.5 * Sqr(Normal) + Offset * (1 - Cube + Ln(Cube));
  Result := Offset * Cube;
end;

function SynthRandomBeta(var Rng: TSynthRandom; A, B: Double): Double;
var
  GammaA, GammaB, U, V, X, Y, LogX, LogY, LogMax: Double;
begin
  if not ((A > 0) and (B > 0)) then
    raise Exception.Create('SynthRandomBeta: A and B must be above 0.');
  if (A <= 1) and (B <= 1) then
  begin
    repeat
      U := SynthRandomUniform(Rng);
      V := SynthRandomUniform(Rng);
      if U + V = 0 then Continue;
      if U = 0 then Exit(0);
      if V = 0 then Exit(1);
      X := Power(U, 1 / A);
      Y := Power(V, 1 / B);
      if X + Y > 1 then Continue;
      if X + Y > 0 then Exit(X / (X + Y));
      // Both powers underflowed: X / (X + Y) from their logarithms.
      LogX := Ln(U) / A;
      LogY := Ln(V) / B;
      LogMax := Max(LogX, LogY);
      LogX := LogX - LogMax;
      LogY := LogY - LogMax;
      Exit(Exp(LogX - Ln(Exp(LogX) + Exp(LogY))));
    until False;
  end;
  GammaA := SynthRandomGamma(Rng, A);
  GammaB := SynthRandomGamma(Rng, B);
  Result := GammaA / (GammaA + GammaB);
end;

function SynthRandomInteger(var Rng: TSynthRandom; Low, High: Int64): Int64;
var
  Range, Threshold, Drawn: QWord;
begin
  if High <= Low then
    raise Exception.Create('SynthRandomInteger: High must exceed Low.');
  Range := QWord(High - Low);
  // 2^64 mod Range: draws below it are rejected, so every remainder is equally likely.
  Threshold := (QWord(0) - Range) mod Range;
  repeat
    Drawn := SynthRandomNext(Rng);
  until Drawn >= Threshold;
  Result := Low + Int64(Drawn mod Range);
end;

function SynthRandomChoice(var Rng: TSynthRandom; const Values: array of Double): Double;
begin
  Result := Values[SynthRandomInteger(Rng, 0, Length(Values))];
end;

function SynthRandomPermutation(var Rng: TSynthRandom; Count: integer): TSynthIndexArray;
var
  ItemPos, SwapPos, Kept: integer;
begin
  SetLength(Result, Count);
  for ItemPos := 0 to Count - 1 do
    Result[ItemPos] := ItemPos;
  for ItemPos := Count - 1 downto 1 do
  begin
    SwapPos := SynthRandomInteger(Rng, 0, ItemPos + 1);
    Kept := Result[ItemPos];
    Result[ItemPos] := Result[SwapPos];
    Result[SwapPos] := Kept;
  end;
end;

function SynthRandomPermutation(var Rng: TSynthRandom;
  const Values: array of Double): TSynthSignal;
var
  Order: TSynthIndexArray;
  Shuffled: TSynthSignal;
  ItemPos: integer;
begin
  // Built aside: Values may be the array the result replaces.
  Order := SynthRandomPermutation(Rng, Length(Values));
  SetLength(Shuffled, Length(Values));
  for ItemPos := 0 to High(Values) do
    Shuffled[ItemPos] := Values[Order[ItemPos]];
  Result := Shuffled;
end;

end.
