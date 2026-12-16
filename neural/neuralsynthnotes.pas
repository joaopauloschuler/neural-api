(*
neuralsynthnotes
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

// Where a listening note of the Synth studio sits (studio_app/notes.py locate and
// place): a moment of a piece as bar, beat, section, bar in the section and the point
// in the bar, read from the outline (neuralsynthedit); and the same note in another
// version: the same bar of its section and the same point in the bar, moved to the
// section's last bar when it became shorter, kept at the same bar of the piece when the
// section is gone (a renamed section is gone), with the original's words for each move.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthnotes;

{$include neuralnetwork.inc}

interface

uses
  Classes, SysUtils, Math, fpjson;

type
  // A note that cannot be placed (the outline has no sections); the original's sentence.
  // Coded by Claude (AI).
  ESynthNoteRefused = class(Exception);

// The beats of a bar of Outline: the top of its "time" (4 in 4/4, 6 in 6/8), at least 1; 4 when it does not read.
function SynthNoteBeatsPerBar(Outline: TJSONObject): integer;
// notes.locate: {seconds, bar, beat, section, bar_in_section, frac} of moment Seconds in Outline (caller frees).
function SynthNoteLocate(Outline: TJSONObject; Seconds: double): TJSONObject;
// notes.place: where Note (made by SynthNoteLocate, with "version") sits in Outline, with "moved" (null or words).
function SynthNotePlace(Outline, Note: TJSONObject): TJSONObject;

implementation

uses
  neuralsynthcatalogue;

function SynthNoteBeatsPerBar(Outline: TJSONObject): integer;
var
  TimeText, Top: string;
  SlashPos: integer;
begin
  TimeText := Outline.Get('time', '4/4');
  SlashPos := Pos('/', TimeText);
  if SlashPos > 0 then Top := Copy(TimeText, 1, SlashPos - 1) else Top := TimeText;
  if not TryStrToInt(Trim(Top), Result) then Exit(4);
  Result := Max(1, Result);
end;

function SectionsOf(Outline: TJSONObject): TJSONArray;
begin
  if Outline.Find('sections') is TJSONArray then Result := Outline.Arrays['sections']
  else Result := nil;
end;

function SynthNoteLocate(Outline: TJSONObject; Seconds: double): TJSONObject;
var
  Sections: TJSONArray;
  Found: TJSONObject;
  SectionPos, BarIndex, Beats: integer;
  BarSeconds, Into, BarFrac: double;
begin
  Sections := SectionsOf(Outline);
  if (Sections = nil) or (Sections.Count = 0) then
    raise ESynthNoteRefused.Create('this score has no sections to pin a note to');
  BarSeconds := Outline.Get('bar_seconds', 0.0);
  Seconds := Max(0.0, Seconds);
  Found := Sections.Objects[0];
  for SectionPos := 0 to Sections.Count - 1 do
    if Sections.Objects[SectionPos].Get('start', 0.0) <= Seconds + 1e-6 then
      Found := Sections.Objects[SectionPos];
  Into := (Seconds - Found.Get('start', 0.0)) / BarSeconds;
  // As Python's min(floor(...), bars - 1), without Floor's 32-bit overflow for a moment far past the end.
  if Into + 1e-9 >= Found.Get('bars', 1) - 1 then BarIndex := Found.Get('bars', 1) - 1
  else BarIndex := Floor(Into + 1e-9);
  BarFrac := Min(Max(Into - BarIndex, 0.0), 0.999);
  Beats := SynthNoteBeatsPerBar(Outline);
  Result := TJSONObject.Create();
  try
    Result.Add('seconds', SynthRoundedJSON(Found.Get('start', 0.0) + (BarIndex + BarFrac) * BarSeconds, 3));
    Result.Add('bar', Found.Get('first_bar', 1) + BarIndex);
    Result.Add('beat', Min(Beats, 1 + Trunc(BarFrac * Beats)));
    Result.Add('section', Found.Get('name', ''));
    Result.Add('bar_in_section', BarIndex + 1);
    Result.Add('frac', SynthRoundedJSON(BarFrac, 4));
  except
    Result.Free;
    raise;
  end;
end;

function SynthNotePlace(Outline, Note: TJSONObject): TJSONObject;
var
  Sections: TJSONArray;
  Same, First: TJSONObject;
  SectionPos, BarIndex, BarCount, TotalBars, Bar: integer;
  BarSeconds, NoteFrac: double;
  Moved, Plural: string;
begin
  Sections := SectionsOf(Outline);
  if (Sections = nil) or (Sections.Count = 0) then
    raise ESynthNoteRefused.Create('this score has no sections to pin a note to');
  BarSeconds := Outline.Get('bar_seconds', 0.0);
  NoteFrac := Note.Get('frac', 0.0);
  Same := nil;
  for SectionPos := 0 to Sections.Count - 1 do
    if Sections.Objects[SectionPos].Get('name', '') = Note.Get('section', '') then
    begin
      Same := Sections.Objects[SectionPos];
      break;
    end;
  Moved := '';
  if Same <> nil then
  begin
    BarIndex := Note.Get('bar_in_section', 1) - 1;
    BarCount := Same.Get('bars', 1);
    if BarIndex >= BarCount then
    begin
      BarIndex := BarCount - 1;
      if BarCount <> 1 then Plural := 's' else Plural := '';
      Moved := Format('the %s is %d bar%s now: moved to its last bar', [Same.Get('name', ''), BarCount, Plural]);
    end;
    Result := SynthNoteLocate(Outline, Same.Get('start', 0.0) + (BarIndex + NoteFrac) * BarSeconds);
  end
  else
  begin
    // Its section is gone: the same bar of the piece, or the last one.
    TotalBars := 0;
    for SectionPos := 0 to Sections.Count - 1 do Inc(TotalBars, Sections.Objects[SectionPos].Get('bars', 0));
    Bar := Min(Note.Get('bar', 1), TotalBars);
    // The original finds none only for a bar before the first (never made by locate): its first section here.
    First := Sections.Objects[0];
    for SectionPos := Sections.Count - 1 downto 0 do
      if Sections.Objects[SectionPos].Get('first_bar', 1) <= Bar then
      begin
        First := Sections.Objects[SectionPos];
        break;
      end;
    Result := SynthNoteLocate(Outline, First.Get('start', 0.0) +
      (Bar - First.Get('first_bar', 1) + NoteFrac) * BarSeconds);
    Moved := Format('the %s is gone: kept at bar %d (in the %s)', [Note.Get('section', ''),
      Result.Get('bar', 0), Result.Get('section', '')]);
  end;
  if (Moved = '') and (Result.Get('bar', 0) <> Note.Get('bar', 0)) then
    Moved := Format('was bar %d on v%d; the sections before it changed length', [Note.Get('bar', 0),
      Note.Get('version', 0)]);
  if Moved = '' then Result.Add('moved', TJSONNull.Create()) else Result.Add('moved', Moved);
end;

end.
