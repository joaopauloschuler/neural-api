(*
neuralsyntheffects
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

// The sound of the track effects of Synth scores (effects.py's processing):
// curves along a section, smoothing, the swept low- and high-pass filter, echo,
// reverb, stereo width, the side-chain dip and the gate's opening; and the
// circular add and the chord cross-fade window the renderer uses (music.py).
// Stereo signals are TSynthChannels of 2 equal-length channels, 48 kHz.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsyntheffects;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$modeswitch nestedprocvars}
{$ENDIF}
{$Q-}{$R-}
{$MINFPCONSTPREC 64}

interface

uses
  Classes, SysUtils, Math, neuralsynthdsp, neuralsynthadditive, neuralsynthscore;

const
  // Seconds over which a curve's jumps between sections are smoothed.
  csSynthSmoothSeconds: Double = 0.02;
  // The side-chain dip's attack; the gate's attack and release (seconds).
  csSynthDuckAttack: Double = 0.008;
  csSynthGateAttack: Double = 0.003;
  csSynthGateRelease: Double = 0.018;
  // How far a gate step written soft (o, x?) opens.
  csSynthGateSoft: Double = 0.4;
  // The reverb tail's high-pass (Hz): no boom.
  csSynthReverbHighpass: Double = 120.0;

// The value of Curve at each of a section's Count samples (Bar: samples per bar);
// Octaves: interpolated in the logarithm (frequencies). Curve must have points.
function SynthCurveSamples(const Curve: TSynthSectionCurve; Count: integer; Bar: Int64;
  Octaves: boolean = False): TSynthSignal;
// X averaged over a centred window of Seconds (around the loop when Wrap).
function SynthCurveSmoothed(const X: TSynthSignal; Seconds: Double; Wrap: boolean): TSynthSignal;
// Target[(Start + k) mod n] += Data[k] * Scale * Side for every k (music.py _circular_add of a scaled sound).
procedure SynthCircularAdd(var Target: TSynthSignal; Start: Int64; const Data: TSynthSignal; Scale: Double = 1.0;
  Side: Double = 1.0);
// The envelope of a chord over SegmentCount + FadeCount samples from FadeCount / 2 before
// its segment: equal-power fades of FadeCount samples around its ends (music.py _xfade_window).
function SynthCrossFadeWindow(SegmentCount, FadeCount: integer): TSynthSignal;
// numpy.geomspace(First, Last, Count).
function SynthGeomspace(First, Last: Double; Count: integer): TSynthSignal;
{ Channels through a second-order zero-phase low-pass (IsLowpass) or high-pass whose
  cutoff follows Cutoff (Hz per sample): copies half an octave apart, cross-faded. }
function SynthSweptFiltered(var Fft: TSynthFFT; const Channels: TSynthChannels; const Cutoff: TSynthSignal;
  IsLowpass: boolean): TSynthChannels;
// Adds Echo's echoes (Beat: samples per beat): around the loop when Wrap, else cut at the end.
procedure SynthAddEchoes(var Channels: TSynthChannels; const Echo: TSynthEcho; Beat: Int64; Wrap: boolean);
{ Adds a reverb tail per side (decaying noise drawn from SeedText, unit energy, at Mix,
  low-passed at Tone, high-passed at 120 Hz): around the loop when Wrap, else cut at the end. }
procedure SynthAddReverb(var Fft: TSynthFFT; var Channels: TSynthChannels; const Reverb: TSynthReverb;
  Wrap: boolean; const SeedText: string);
// Mid/side: the side signal times Width (per sample), in place.
procedure SynthWiden(var Channels: TSynthChannels; const Width: TSynthSignal);
// One side-chain dip: Depth reached in about 8 ms, recovering over Release seconds; at most Limit samples.
function SynthDuckDip(Depth, Release: Double; Limit: Int64): TSynthSignal;
// The gate's opening on one hit at Level: a 3 ms attack, open OpenCount samples, an 18 ms release.
function SynthGateWindow(OpenCount: integer; Level: Double): TSynthSignal;

implementation

function SynthCurveSamples(const Curve: TSynthSectionCurve; Count: integer; Bar: Int64;
  Octaves: boolean): TSynthSignal;
var
  PointPos, SamplePos: integer;
  Xs, Ys: TSynthSignal;
begin
  Result := nil;
  SetLength(Result, Max(Count, 0));
  if Length(Curve.Points) = 0 then
    raise Exception.Create('SynthCurveSamples: the curve has no points.');
  if Length(Curve.Points) = 1 then
  begin
    for SamplePos := 0 to Count - 1 do Result[SamplePos] := Curve.Points[0].Value;
    Exit;
  end;
  SetLength(Xs, Length(Curve.Points));
  SetLength(Ys, Length(Curve.Points));
  for PointPos := 0 to High(Curve.Points) do
  begin
    if Curve.Ramp then
    begin
      if PointPos = 0 then Xs[PointPos] := 0 else Xs[PointPos] := Count;
    end
    else
      Xs[PointPos] := Curve.Points[PointPos].Bar * Bar;
    if Octaves then Ys[PointPos] := Ln(Curve.Points[PointPos].Value) else Ys[PointPos] := Curve.Points[PointPos].Value;
  end;
  for SamplePos := 0 to Count - 1 do
  begin
    Result[SamplePos] := SynthInterp(SamplePos, Xs, Ys);
    if Octaves then Result[SamplePos] := Exp(Result[SamplePos]);
  end;
end;

function SynthCurveSmoothed(const X: TSynthSignal; Seconds: Double; Wrap: boolean): TSynthSignal;
var
  Width, HalfWidth, SampleCount, SamplePos: integer;
  LowTotal, HighTotal: Double;

  // The sample of the extended signal at PaddedPos (numpy.concatenate of the pads and X).
  function Extended(PaddedPos: integer): Double;
  begin
    if PaddedPos < HalfWidth then
    begin
      if Wrap then Result := X[SampleCount - HalfWidth + PaddedPos] else Result := X[0];
    end
    else if PaddedPos < HalfWidth + SampleCount then
      Result := X[PaddedPos - HalfWidth]
    else if Wrap then
      Result := X[PaddedPos - HalfWidth - SampleCount]
    else
      Result := X[SampleCount - 1];
  end;

begin
  Width := SynthSampleCount(Seconds);
  SampleCount := Length(X);
  if (Width < 2) or (SampleCount = 0) then Exit(Copy(X));
  HalfWidth := Width div 2;
  SetLength(Result, SampleCount);
  // Two running sums of the extended signal, Width samples apart: the additions of numpy.cumsum.
  HighTotal := 0;
  for SamplePos := 0 to Width - 1 do HighTotal := HighTotal + Extended(SamplePos);
  LowTotal := 0;
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Result[SamplePos] := (HighTotal - LowTotal) / Width;
    if SamplePos < SampleCount - 1 then
    begin
      HighTotal := HighTotal + Extended(SamplePos + Width);
      LowTotal := LowTotal + Extended(SamplePos);
    end;
  end;
end;

procedure SynthCircularAdd(var Target: TSynthSignal; Start: Int64; const Data: TSynthSignal; Scale: Double;
  Side: Double);
var
  Total, DataPos, TargetPos: integer;
begin
  Total := Length(Target);
  if Total = 0 then Exit;
  TargetPos := integer(((Start mod Total) + Total) mod Total);
  for DataPos := 0 to High(Data) do
  begin
    Target[TargetPos] := Target[TargetPos] + Data[DataPos] * Scale * Side;
    Inc(TargetPos);
    if TargetPos = Total then TargetPos := 0;
  end;
end;

function SynthCrossFadeWindow(SegmentCount, FadeCount: integer): TSynthSignal;
var
  SampleCount, SamplePos: integer;
  Rise: TSynthSignal;

  function RiseAt(RisePos: integer): Double;
  begin
    if FadeCount <= 0 then Exit(1.0);
    Result := Sin(0.5 * csSynthPi * EnsureRange((RisePos + 0.5) / FadeCount, 0.0, 1.0));
  end;

begin
  Result := nil;
  SampleCount := SegmentCount + FadeCount;
  SetLength(Rise, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do Rise[SamplePos] := RiseAt(SamplePos);
  SetLength(Result, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do
    Result[SamplePos] := Rise[SamplePos] * Rise[SampleCount - 1 - SamplePos];
end;

function SynthGeomspace(First, Last: Double; Count: integer): TSynthSignal;
var
  Exponents: TSynthSignal;
  ValuePos: integer;
begin
  Result := nil;
  Exponents := SynthLinspace(Log10(First), Log10(Last), Count);
  SetLength(Result, Count);
  for ValuePos := 0 to Count - 1 do Result[ValuePos] := Power(10.0, Exponents[ValuePos]);
  if Count > 0 then Result[0] := First;
  if Count > 1 then Result[Count - 1] := Last;
end;

function SynthSweptFiltered(var Fft: TSynthFFT; const Channels: TSynthChannels; const Cutoff: TSynthSignal;
  IsLowpass: boolean): TSynthChannels;
var
  SampleCount, ChannelPos, CopyCount, CopyPos, SamplePos, FirstPos, LastPos: integer;
  Spectra: array of TSynthFoldedSpectrum;
  Position, Copied, Cutoffs: TSynthSignal;
  LowCutoff, HighCutoff, CopyCutoff, Octaves, Copies: Double;

  function Response(Hz: Double): Double;
  begin
    if IsLowpass then Result := SynthLowpassGain(Hz, CopyCutoff, 2) else Result := SynthHighpassGain(Hz, CopyCutoff, 2);
  end;

begin
  Result := nil;
  SetLength(Result, Length(Channels));
  SampleCount := Length(Channels[0]);
  if Length(Cutoff) <> SampleCount then
    raise Exception.Create('SynthSweptFiltered: the cutoff curve and the sound differ in length.');
  if SampleCount = 0 then Exit;
  SetLength(Spectra, Length(Channels));
  for ChannelPos := 0 to High(Channels) do
    SynthFoldedSpectrum(Fft, Channels[ChannelPos], SampleCount, Spectra[ChannelPos]);
  LowCutoff := Cutoff[0];
  HighCutoff := Cutoff[0];
  for SamplePos := 1 to SampleCount - 1 do
  begin
    if Cutoff[SamplePos] < LowCutoff then LowCutoff := Cutoff[SamplePos];
    if Cutoff[SamplePos] > HighCutoff then HighCutoff := Cutoff[SamplePos];
  end;
  if HighCutoff / LowCutoff < 1.01 then
  begin
    CopyCutoff := LowCutoff;
    for ChannelPos := 0 to High(Channels) do
    begin
      Result[ChannelPos] := SynthFoldedFiltered(Fft, Spectra[ChannelPos], @Response);
      Spectra[ChannelPos] := Default(TSynthFoldedSpectrum);
    end;
    Exit;
  end;
  for ChannelPos := 0 to High(Channels) do SetLength(Result[ChannelPos], SampleCount);
  // In Double as numpy (an Extended Log2 can pass an exact power of two by a hair: one copy more).
  Octaves := Log2(HighCutoff / LowCutoff);
  Copies := 2 * Octaves;
  CopyCount := Ceil(Copies) + 1;
  SetLength(Position, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do
    Position[SamplePos] := Ln(Cutoff[SamplePos] / LowCutoff) / Ln(HighCutoff / LowCutoff) * (CopyCount - 1);
  Cutoffs := SynthGeomspace(LowCutoff, HighCutoff, CopyCount);
  for CopyPos := 0 to CopyCount - 1 do
  begin
    FirstPos := -1;
    LastPos := -1;
    for SamplePos := 0 to SampleCount - 1 do
      if Abs(Position[SamplePos] - CopyPos) < 1 then
      begin
        if FirstPos < 0 then FirstPos := SamplePos;
        LastPos := SamplePos;
      end;
    if FirstPos < 0 then Continue;
    CopyCutoff := Cutoffs[CopyPos];
    for ChannelPos := 0 to High(Result) do
    begin
      Copied := SynthFoldedFiltered(Fft, Spectra[ChannelPos], @Response);
      for SamplePos := FirstPos to LastPos do
        Result[ChannelPos][SamplePos] := Result[ChannelPos][SamplePos] +
          Copied[SamplePos] * EnsureRange(1 - Abs(Position[SamplePos] - CopyPos), 0.0, 1.0);
    end;
  end;
end;

procedure SynthAddEchoes(var Channels: TSynthChannels; const Echo: TSynthEcho; Beat: Int64; Wrap: boolean);
var
  Dry: TSynthChannels;
  SampleCount, ChannelPos, SourcePos, EchoPos, SamplePos: integer;
  Shift: Int64;
  EchoGain: Double;
begin
  SampleCount := Length(Channels[0]);
  if SampleCount = 0 then Exit;
  SetLength(Dry, Length(Channels));
  for ChannelPos := 0 to High(Channels) do Dry[ChannelPos] := Copy(Channels[ChannelPos]);
  for EchoPos := 1 to Echo.Repeats do
  begin
    Shift := Round(EchoPos * Echo.Delay * Beat);
    EchoGain := Power(Echo.Feedback, EchoPos);
    for ChannelPos := 0 to High(Channels) do
    begin
      // Ping-pong: the odd echoes come from the other side.
      if Echo.PingPong and Odd(EchoPos) then SourcePos := High(Channels) - ChannelPos else SourcePos := ChannelPos;
      if Wrap then
        SynthCircularAdd(Channels[ChannelPos], Shift, Dry[SourcePos], EchoGain)
      else if Shift < SampleCount then
        for SamplePos := integer(Shift) to SampleCount - 1 do
          Channels[ChannelPos][SamplePos] := Channels[ChannelPos][SamplePos] + EchoGain * Dry[SourcePos][SamplePos - Shift];
    end;
  end;
end;

procedure SynthAddReverb(var Fft: TSynthFFT; var Channels: TSynthChannels; const Reverb: TSynthReverb;
  Wrap: boolean; const SeedText: string);
var
  TailCount, PredelayCount, SampleCount, Total, Spans, ChannelPos, SamplePos: integer;
  Envelope, Tail, Response, Wet: TSynthSignal;
  ResponseSpectrum, SoundSpectrum: TSynthFoldedSpectrum;
  Rng: TSynthRandom;
  Seconds, Energy: Double;

  function Shape(Hz: Double): Double;
  begin
    Result := SynthLowpassGain(Hz, Reverb.Tone, 2) * SynthHighpassGain(Hz, csSynthReverbHighpass, 2);
  end;

begin
  SampleCount := Length(Channels[0]);
  if SampleCount = 0 then Exit;
  TailCount := Max(SynthSampleCount(Reverb.Size), 1);
  PredelayCount := SynthSampleCount(Reverb.Predelay);
  // Around a loop the sound and its response both fill the buffer: their product reaches twice its length.
  if Wrap then
  begin
    Total := SampleCount;
    Spans := 2;
  end
  else
  begin
    Total := SampleCount + TailCount + PredelayCount;
    Spans := 1;
  end;
  SetLength(Envelope, TailCount);
  for SamplePos := 0 to TailCount - 1 do
  begin
    Seconds := SamplePos / csSynthRate;
    Envelope[SamplePos] := Exp(-6.91 * Seconds / Reverb.Size) * (1 - Exp(-Seconds / 0.005));
  end;
  SynthRandomInit(Rng, SeedText);
  for ChannelPos := 0 to 1 do
  begin
    Tail := SynthRandomNormals(Rng, TailCount);
    Energy := 0;
    for SamplePos := 0 to TailCount - 1 do
    begin
      Tail[SamplePos] := Tail[SamplePos] * Envelope[SamplePos];
      Energy := Energy + Sqr(Tail[SamplePos]);
    end;
    Energy := Sqrt(Energy);
    for SamplePos := 0 to TailCount - 1 do Tail[SamplePos] := Tail[SamplePos] / Energy;
    Response := nil;
    SetLength(Response, Total);
    SynthCircularAdd(Response, PredelayCount, Tail);
    Tail := nil;
    SynthFoldedSpectrum(Fft, Response, Total, ResponseSpectrum, Spans);
    Response := nil;
    SynthFoldedSpectrum(Fft, Channels[ChannelPos], Total, SoundSpectrum, Spans);
    SynthMultiplySpectra(SoundSpectrum, ResponseSpectrum);
    ResponseSpectrum := Default(TSynthFoldedSpectrum);
    Wet := SynthFoldedFiltered(Fft, SoundSpectrum, @Shape);
    SoundSpectrum := Default(TSynthFoldedSpectrum);
    for SamplePos := 0 to SampleCount - 1 do
      Channels[ChannelPos][SamplePos] := Channels[ChannelPos][SamplePos] + Reverb.Mix * Wet[SamplePos];
    Wet := nil;
  end;
end;

procedure SynthWiden(var Channels: TSynthChannels; const Width: TSynthSignal);
var
  SamplePos: integer;
  Mid, Side: Double;
begin
  if Length(Width) <> Length(Channels[0]) then
    raise Exception.Create('SynthWiden: the width curve and the sound differ in length.');
  for SamplePos := 0 to High(Width) do
  begin
    Mid := (Channels[0][SamplePos] + Channels[1][SamplePos]) / 2;
    Side := (Channels[0][SamplePos] - Channels[1][SamplePos]) / 2 * Width[SamplePos];
    Channels[0][SamplePos] := Mid + Side;
    Channels[1][SamplePos] := Mid - Side;
  end;
end;

function SynthDuckDip(Depth, Release: Double; Limit: Int64): TSynthSignal;
var
  SampleCount, SamplePos: integer;
  Seconds: Double;
begin
  Result := nil;
  SampleCount := integer(Min(Limit, Int64(SynthSampleCount(8 * Release))));
  SetLength(Result, Max(SampleCount, 0));
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Seconds := SamplePos / csSynthRate;
    Result[SamplePos] := Depth * (1 - Exp(-Seconds / csSynthDuckAttack)) * Exp(-Seconds / Release);
  end;
end;

function SynthGateWindow(OpenCount: integer; Level: Double): TSynthSignal;
var
  SampleCount, SamplePos: integer;
  Seconds, Hold, Closing: Double;
begin
  Result := nil;
  SampleCount := OpenCount + SynthSampleCount(6 * csSynthGateRelease);
  Hold := OpenCount / csSynthRate;
  SetLength(Result, SampleCount);
  for SamplePos := 0 to SampleCount - 1 do
  begin
    Seconds := SamplePos / csSynthRate;
    if Seconds < Hold then Closing := 1.0 else Closing := Exp(-(Seconds - Hold) / csSynthGateRelease);
    Result[SamplePos] := Level * (1 - Exp(-Seconds / csSynthGateAttack)) * Closing;
  end;
end;

end.
