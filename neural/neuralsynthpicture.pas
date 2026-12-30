(*
neuralsynthpicture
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

// The picture of Synth's check (studio/check.py spectrogram_image): one row per checked piece
// on one time scale, each with a title line, the spectrogram from 16 kHz down to 30 Hz in the
// original's colours and level range, the voice band's edges, ten-second ticks, section marks,
// and a lane of each bar's voice-range level against the limit. Geometry and colours are the
// original's; the words are drawn in the library's 5x7 bitmap font (the original: PIL's).
// A recording's row (SynthCheckRecording) shows figures only, and no lane without a loudness.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthpicture;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}

interface

uses
  Classes, SysUtils, Math, neuralvolume, neuralsynthcheck;

// check.py _colour: the colour of a spectrogram level Db as R, G, B bytes.
procedure SynthSpectrogramColour(Db: Double; out Red, Green, Blue: byte);
// check.py spectrogram_image: a new volume (width, height, 3) of RGB values 0..255; the caller frees it.
function SynthCheckPicture(const Reports: array of TSynthCheckReport): TNNetVolume;
// SynthCheckPicture as a PNG file (raises when it cannot be written).
procedure SynthWriteCheckPicture(const FileName: string; const Reports: array of TSynthCheckReport);

implementation

uses
  neuralimageresize, neuraldatasets, neuralsynthdsp, neuralsynththeory;

const
  // check.py _STOPS (magma-like), _LANE, _HEAD, _LEFT.
  csStops: array[0..7, 0..2] of Double = ((0, 0, 4), (40, 11, 84), (101, 21, 110), (159, 42, 99), (212, 72, 66),
    (245, 125, 21), (250, 193, 39), (252, 255, 164));
  csLane = 46;
  csHead = 18;
  csLeft = 34;
  csMarkHz: array[0..4] of integer = (100, 300, 1000, 3000, 10000);

procedure SynthSpectrogramColour(Db: Double; out Red, Green, Blue: byte);
var
  Position, Fraction: Double;
  StopPos: integer;
begin
  Position := EnsureRange((Db - csSynthSpectrogramLowDb) / (csSynthSpectrogramHighDb - csSynthSpectrogramLowDb), 0, 1) *
    (Length(csStops) - 1);
  StopPos := Min(Trunc(Position), Length(csStops) - 2);
  Fraction := Position - StopPos;
  // numpy's astype(uint8) of a value in 0..255: truncation.
  Red := Trunc(csStops[StopPos, 0] * (1 - Fraction) + csStops[StopPos + 1, 0] * Fraction);
  Green := Trunc(csStops[StopPos, 1] * (1 - Fraction) + csStops[StopPos + 1, 1] * Fraction);
  Blue := Trunc(csStops[StopPos, 2] * (1 - Fraction) + csStops[StopPos + 1, 2] * Fraction);
end;

// PIL's rectangle (and point and line of width 1) at (X1, Y1)-(X2, Y2), both corners inclusive, Top rows down.
procedure Fill(Image: TNNetVolume; X1, Y1, X2, Y2, Top: integer; Red, Green, Blue: integer);
begin
  FillRectangleCV2(Image, X1, Top + Y1, X2, Top + Y2, [Red, Green, Blue]);
end;

procedure Text(Image: TNNetVolume; X, Y, Top: integer; const Words: string; Red, Green, Blue: integer);
begin
  DrawBitmapText(Image, X, Top + Y, Words, [Red, Green, Blue]);
end;

// The title line of a recording: its own figures.
function RecordingWords(const Report: TSynthCheckReport): string;
begin
  Result := Format('peak %s dBTP   clipped places: %d', [SynthFixedText(Report.Facts.TruePeak, 1), Report.Facts.ClippedRuns]);
  if not IsInfinite(Report.Facts.FileLufs) then
    Result := Format('%s LUFS   %s', [SynthFixedText(Report.Facts.FileLufs, 1), Result]);
  if not IsNan(Report.Facts.VoiceShare) then
    Result := Result + Format('   voice range %s %%', [SynthFixedText(100 * Report.Facts.VoiceShare, 0)]);
end;

// The seconds between two time marks of a recording: the marks stand clear of each other.
function RecordingTickSeconds(PixelsPerSecond: Double): integer;
const
  csLeastPixels = 40;
  csSteps: array[0..6] of integer = (1, 2, 5, 10, 20, 30, 60);
begin
  for Result in csSteps do
    if Result * PixelsPerSecond >= csLeastPixels then Exit;
end;

// check.py _row_image: Report's row with its top at Top of Image.
procedure DrawRow(Image: TNNetVolume; const Report: TSynthCheckReport; Top: integer);
var
  Columns, Height, MarkPos, Y, X, Best, RowPos, Seconds, LaneTop, LimitY, BarPos, X1, BarTop, DX, DY,
    TickSeconds: integer;
  Red, Green, Blue: byte;
  RowHz, Distance, BestDistance, PixelsPerSecond, LowDb, HighDb, Level: Double;
  Words: string;
  IsVoice: boolean;
begin
  Columns := Report.Spectrogram.Columns;
  Height := csHead + csSynthSpectrogramRows + csLane;
  Fill(Image, 0, 0, Image.SizeX - 1, Height - 1, Top, 18, 18, 22);
  for RowPos := 0 to Report.Spectrogram.Rows - 1 do
    for X := 0 to Columns - 1 do
    begin
      SynthSpectrogramColour(Report.Spectrogram.Db[RowPos * Columns + X], Red, Green, Blue);
      Image[csLeft + X, Top + csHead + RowPos, 0] := Red;
      Image[csLeft + X, Top + csHead + RowPos, 1] := Green;
      Image[csLeft + X, Top + csHead + RowPos, 2] := Blue;
    end;
  if Report.IsRecording then Words := RecordingWords(Report)
  else Words := Format('%s   %s   voice range %s %%, bass %s %%, highs %s dB', [Report.Name, SynthCheckVerdict(Report),
    SynthFixedText(100 * Report.Facts.VoiceShare, 0), SynthFixedText(100 * Report.Facts.BassShare, 0),
    SynthFixedText(Report.Facts.HighsDb, 0)]);
  Text(Image, 4, 3, Top, Words, 235, 235, 235);
  for MarkPos := 0 to High(csMarkHz) do
  begin
    // The row nearest the frequency on np.geomspace(16000, 30, 200), the first of equals.
    Best := 0;
    BestDistance := Infinity;
    for RowPos := 0 to csSynthSpectrogramRows - 1 do
    begin
      if RowPos = 0 then RowHz := csSynthSpectrogramTopHz
      else if RowPos = csSynthSpectrogramRows - 1 then RowHz := csSynthSpectrogramBottomHz
      else RowHz := Power(10, Log10(csSynthSpectrogramTopHz) + (Log10(csSynthSpectrogramBottomHz) -
        Log10(csSynthSpectrogramTopHz)) * RowPos / (csSynthSpectrogramRows - 1));
      Distance := Abs(RowHz - csMarkHz[MarkPos]);
      if Distance < BestDistance then
      begin
        BestDistance := Distance;
        Best := RowPos;
      end;
    end;
    Y := csHead + Best;
    IsVoice := (csMarkHz[MarkPos] = 300) or (csMarkHz[MarkPos] = 3000);
    X := csLeft;
    while X < csLeft + Columns do
    begin
      if IsVoice then Fill(Image, X, Y, X, Y, Top, 90, 200, 255) else Fill(Image, X, Y, X, Y, Top, 110, 110, 110);
      if IsVoice then Inc(X, 6) else Inc(X, 4);
    end;
    if csMarkHz[MarkPos] < 1000 then Words := IntToStr(csMarkHz[MarkPos]) else Words := IntToStr(csMarkHz[MarkPos] div 1000) + 'k';
    Text(Image, 2, Y - 6, Top, Words, 200, 200, 200);
  end;
  PixelsPerSecond := csSynthRate / Max(Report.Spectrogram.Hop, 1);
  LaneTop := csHead + csSynthSpectrogramRows;
  TickSeconds := 10;
  if Report.IsRecording then TickSeconds := RecordingTickSeconds(PixelsPerSecond);
  Seconds := 0;
  while Seconds <= Trunc(Report.Seconds) do
  begin
    X := csLeft + Trunc(Seconds * PixelsPerSecond);
    Fill(Image, X, LaneTop - 5, X, LaneTop, Top, 255, 255, 255);
    Text(Image, X + 2, LaneTop - 14, Top, IntToStr(Seconds) + 's', 255, 255, 255);
    Inc(Seconds, TickSeconds);
  end;
  for MarkPos := 0 to High(Report.Sections) do
  begin
    X := csLeft + Trunc(Report.Sections[MarkPos].Start * PixelsPerSecond);
    Fill(Image, X, csHead, X, Height - 1, Top, 255, 255, 255);
    // The name in white with a black edge 2 pixels wide.
    for DX := -2 to 2 do
      for DY := -2 to 2 do
        if (DX <> 0) or (DY <> 0) then Text(Image, X + 3 + DX, csHead + 2 + DY, Top, Report.Sections[MarkPos].Name, 0, 0, 0);
    Text(Image, X + 3, csHead + 2, Top, Report.Sections[MarkPos].Name, 255, 255, 255);
  end;
  if Report.IsRecording and (Report.Facts.BarVoiceDb = nil) then Exit;
  // The lane: each bar's voice-range level, red above the limit.
  LowDb := csSynthCheckVoiceBarLimitDb - 20;
  HighDb := csSynthCheckVoiceBarLimitDb + 4;
  LimitY := LaneTop + csLane - 4 - Trunc((csSynthCheckVoiceBarLimitDb - LowDb) / (HighDb - LowDb) * (csLane - 8));
  for BarPos := 0 to High(Report.Facts.BarVoiceDb) do
  begin
    Level := Report.Facts.BarVoiceDb[BarPos];
    X := csLeft + Trunc(BarPos * Report.Bar / Report.Spectrogram.Hop);
    X1 := csLeft + Trunc((BarPos + 1) * Report.Bar / Report.Spectrogram.Hop) - 1;
    // A recording's last block ends with the picture.
    if Report.IsRecording then X1 := Min(X1, csLeft + Columns - 1);
    BarTop := LaneTop + csLane - 4 - Trunc((Min(Max(Level, LowDb), HighDb) - LowDb) / (HighDb - LowDb) * (csLane - 8));
    if Level > csSynthCheckVoiceBarLimitDb then Fill(Image, X, BarTop, Max(X, X1), LaneTop + csLane - 4, Top, 220, 70, 60)
    else Fill(Image, X, BarTop, Max(X, X1), LaneTop + csLane - 4, Top, 70, 150, 200);
  end;
  // PIL's line of width 2: rows LimitY and LimitY + 1.
  Fill(Image, csLeft, LimitY, csLeft + Columns, LimitY + 1, Top, 255, 210, 80);
  Text(Image, csLeft + Columns - 30, LimitY - 13, Top, 'limit', 255, 210, 80);
  Text(Image, 2, LaneTop + 4, Top, 'voice', 200, 200, 200);
  Text(Image, 2, LaneTop + 16, Top, 'range', 200, 200, 200);
end;

function SynthCheckPicture(const Reports: array of TSynthCheckReport): TNNetVolume;
var
  Width, ReportPos, Top, RowHeight: integer;
begin
  Width := 0;
  for ReportPos := 0 to High(Reports) do Width := Max(Width, Reports[ReportPos].Spectrogram.Columns);
  Width := csLeft + Width + 4;
  RowHeight := csHead + csSynthSpectrogramRows + csLane;
  Result := TNNetVolume.Create(Width, Length(Reports) * RowHeight + 4 * (Length(Reports) - 1), 3);
  try
    Result.Fill(0);
    Top := 0;
    for ReportPos := 0 to High(Reports) do
    begin
      DrawRow(Result, Reports[ReportPos], Top);
      Inc(Top, RowHeight + 4);
    end;
  except
    Result.Free;
    raise;
  end;
end;

procedure SynthWriteCheckPicture(const FileName: string; const Reports: array of TSynthCheckReport);
var
  Picture: TNNetVolume;
  NoStream: TFileStream;
begin
  NoStream := nil;
  Picture := SynthCheckPicture(Reports);
  try
    // Whole or not at all: FileName.part, then SynthCommitPartFile renames it.
    try
      if not SaveImageFromVolumeIntoPNGFile(Picture, FileName + '.part') then
        raise Exception.Create('Cannot write the picture ' + FileName + '.');
    except
      SynthDropPartFile(NoStream, FileName);
      raise;
    end;
  finally
    Picture.Free;
  end;
  SynthCommitPartFile(NoStream, FileName);
end;

end.
