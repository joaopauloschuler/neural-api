(*
neuralsynthexports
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

// The audio the Synth studio saves (studio_app/exports.py): a rendered piece played
// once, N times round its loop (a loop's render wraps its tails into its start, so the
// copies join without a seam), or N seconds (looped as a video loops it, faded out at
// the end when the music goes on past it); at the video level (the render's -28 LUFS)
// or the listening level (-16 LUFS, its true peak kept at most -1 dBTP). Also the
// original's file names.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthexports;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}
{$MINFPCONSTPREC 64}

interface

uses
  SysUtils, Math, neuralsynthdsp, neuralsynththeory, neuralsynthscore;

type
  // How long the audio is (exports.LENGTHS).
  TSynthExportLength = (sxlOnce, sxlLoops, sxlSeconds);
  // The level the audio is set to (exports.LEVELS).
  TSynthExportLevel = (sxvVideo, sxvListening);

  { What SynthExportAudio made: SampleCount per channel, the linear Gain applied to the
    render, the integrated Loudness (LUFS) and the TruePeakDb (dBTP) of the result. }
  // Coded by Claude (AI).
  TSynthExportFacts = record
    SampleCount: Int64;
    Gain, Loudness, TruePeakDb: Double;
  end;

const
  csSynthExportLengthNames: array[TSynthExportLength] of string = ('once', 'loops', 'seconds');
  csSynthExportLevelNames: array[TSynthExportLevel] of string = ('video', 'listening');
  csSynthExportLevelLufs: array[TSynthExportLevel] of Double = (-28.0, -16.0);
  csSynthExportLevelWords: array[TSynthExportLevel] of string = (
    'video level: '#$E2#$88#$92'28 LUFS, the level Synth renders music at (for a video or another editor)',
    'listening level: '#$E2#$88#$92'16 LUFS, as the studio plays it (peaks kept under '#$E2#$88#$92'1 dBTP)');
  // The most loops (exports.MAX_LOOPS); the longest audio is csSynthMaxSeconds, the score's own limit.
  csSynthExportMaxLoops = 64;
  // The fade-out at the end of N seconds (s; at most a quarter of a short one).
  csSynthExportFadeSeconds: Double = 2.0;
  // The listening level's true-peak ceiling (dBTP).
  csSynthExportListeningPeakDb: Double = -1.0;

// '' when Count fits LengthKind (a whole number of loops of a loop, seconds from 1 to the limit), else the refusal.
function SynthExportLengthProblem(LengthKind: TSynthExportLength; Count: Double; IsLoop: boolean;
  PassSamples: Int64): string;
// Piece (a whole render) as LengthKind (Count loops or seconds) at Level; check SynthExportLengthProblem first.
function SynthExportAudio(const Piece: TSynthChannels; IsLoop: boolean; LengthKind: TSynthExportLength;
  Count: Double; Level: TSynthExportLevel; out Facts: TSynthExportFacts): TSynthChannels;
// exports.slug: lower-case letters and digits, other runs as '-', at most 40 characters; 'piece' when empty.
function SynthExportSlug(const Title: string): string;
// exports.file_name: '<slug>-v<N>.<Extension>' for a score, else '<slug>-v<N>-<length>-<level>.<Extension>'.
function SynthExportFileName(const Title: string; Version: integer; const Extension: string;
  IsScore: boolean; LengthKind: TSynthExportLength; Count: Double; Level: TSynthExportLevel): string;

implementation

function SynthExportLengthProblem(LengthKind: TSynthExportLength; Count: Double; IsLoop: boolean;
  PassSamples: Int64): string;
begin
  Result := '';
  case LengthKind of
    sxlLoops:
      if not IsLoop then
        Result := 'This piece plays once (loop: false), so it has no loops: save it once or as N seconds.'
      else if IsNan(Count) or (Frac(Count) <> 0) or (Count < 1) or (Count > csSynthExportMaxLoops) then
        Result := Format('Loops is a whole number from 1 to %d.', [csSynthExportMaxLoops])
      else if Count * PassSamples > csSynthMaxSeconds * csSynthRate then
        Result := Format('%d loops of %s s is longer than %d minutes; save fewer loops.',
          [Round(Count), SynthFixedText(PassSamples / csSynthRate, 0), Round(csSynthMaxSeconds) div 60]);
    sxlSeconds:
      if IsNan(Count) or IsInfinite(Count) or (Count < 1) or (Count > csSynthMaxSeconds) then
        Result := Format('Seconds is a number from 1 to %d.', [Round(csSynthMaxSeconds)]);
  end;
end;

function SynthExportAudio(const Piece: TSynthChannels; IsLoop: boolean; LengthKind: TSynthExportLength;
  Count: Double; Level: TSynthExportLevel; out Facts: TSynthExportFacts): TSynthChannels;
var
  OnceCount, SampleCount, FadeCount, SamplePos: Int64;
  ChannelPos: integer;
  Gain, Peak, Limit: Double;
  Fft: TSynthFFT;
begin
  OnceCount := 0;
  if Length(Piece) > 0 then OnceCount := Length(Piece[0]);
  FadeCount := 0;
  case LengthKind of
    sxlLoops: SampleCount := Round(Count) * OnceCount;
    sxlSeconds:
      begin
        SampleCount := Round(Count * csSynthRate);
        // The music goes on past the end: fade it out.
        if IsLoop or (SampleCount < OnceCount) then
          FadeCount := Min(Int64(Trunc(csSynthExportFadeSeconds * csSynthRate)), SampleCount div 4);
      end;
  else
    SampleCount := OnceCount;
  end;
  SetLength(Result, Length(Piece));
  for ChannelPos := 0 to High(Piece) do
  begin
    SetLength(Result[ChannelPos], SampleCount);
    for SamplePos := 0 to SampleCount - 1 do
      if IsLoop and (OnceCount > 0) then
        Result[ChannelPos][SamplePos] := Piece[ChannelPos][SamplePos mod OnceCount]
      else if SamplePos < OnceCount then
        Result[ChannelPos][SamplePos] := Piece[ChannelPos][SamplePos]
      else
        Result[ChannelPos][SamplePos] := 0;
    SynthLinearFadeOut(Result[ChannelPos], FadeCount);
  end;
  // The render is at csSynthMusicLufs; the listening level also keeps its true peak under the ceiling.
  Gain := Power(10, (csSynthExportLevelLufs[Level] - csSynthMusicLufs) / 20);
  if Level = sxvListening then
  begin
    Peak := SynthTruePeak(Result) * Gain;
    Limit := Power(10, csSynthExportListeningPeakDb / 20);
    if Peak > Limit then Gain := Gain * (Limit / Peak);
  end;
  for ChannelPos := 0 to High(Result) do
    for SamplePos := 0 to SampleCount - 1 do
      Result[ChannelPos][SamplePos] := Single(EnsureRange(Result[ChannelPos][SamplePos] * Gain, -1.0, 1.0));
  Facts.SampleCount := SampleCount;
  Facts.Gain := Gain;
  Fft := Default(TSynthFFT);
  try
    Facts.Loudness := SynthIntegratedLoudness(Fft, Result, False);
  finally
    SynthFFTRelease(Fft);
  end;
  Peak := SynthTruePeak(Result);
  if Peak > 0 then Facts.TruePeakDb := 20 * Log10(Peak) else Facts.TruePeakDb := NegInfinity;
end;

function SynthExportSlug(const Title: string): string;
var
  CharPos: integer;
  Letter: char;
begin
  Result := '';
  for CharPos := 1 to Length(Title) do
  begin
    Letter := LowerCase(Title[CharPos]);
    if Letter in ['a'..'z', '0'..'9'] then Result := Result + Letter
    else if (Result <> '') and (Result[Length(Result)] <> '-') then Result := Result + '-';
  end;
  Result := Copy(Result, 1, 40);
  while (Result <> '') and (Result[Length(Result)] = '-') do Delete(Result, Length(Result), 1);
  if Result = '' then Result := 'piece';
end;

function SynthExportFileName(const Title: string; Version: integer; const Extension: string;
  IsScore: boolean; LengthKind: TSynthExportLength; Count: Double; Level: TSynthExportLevel): string;
var
  LengthText: string;
begin
  Result := SynthExportSlug(Title) + '-v' + IntToStr(Version);
  if IsScore then Exit(Result + '.' + Extension);
  case LengthKind of
    sxlLoops: LengthText := IntToStr(Round(Count)) + 'loops';
    sxlSeconds: LengthText := StringReplace(SynthShortText(Count), '.', '_', [rfReplaceAll]) + 's';
  else
    LengthText := 'once';
  end;
  Result := Result + '-' + LengthText + '-' + csSynthExportLevelNames[Level] + '.' + Extension;
end;

end.
