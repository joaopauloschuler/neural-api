(*
neuralsynthadditive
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

// Slurred phrases of Synth notes (the original's additive.py): the pitch of a
// phrase over its samples and the tone of a phrase from the tones of its notes,
// each giving way to the next over 30 ms. The wave tables of the orchestral
// instruments join this unit with them (task S4b).
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthadditive;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$modeswitch nestedprocvars}
{$ENDIF}
{$Q-}{$R-}{$J-}
{$MINFPCONSTPREC 64}

interface

uses
  SysUtils, Math, neuralsynthdsp;

type
  { A further note of a slurred phrase: its start in samples from the phrase's
    start, its pitch in semitones above the first note, its glide in samples. }
  // Coded by Claude (AI).
  TSynthPhraseNote = record
    StartSample: integer;
    Semitones: Double;
    GlideSamples: integer;
  end;
  TSynthPhrase = array of TSynthPhraseNote;

  // The tone of the note Semitones above the first over samples First..Last-1.
  TSynthPhraseVoice = function(Semitones: Double; First, Last: integer): TSynthSignal is nested;

// 0 before Start, a raised-cosine rise over RiseLength samples, then 1 (Count samples).
function SynthRaisedCosine(Count, RiseLength: integer; Start: integer = 0): TSynthSignal;
// The pitch of a phrase of Count samples in semitones above its first note (a player Offset samples late).
function SynthPhrasePitch(Count: integer; const Phrase: TSynthPhrase; Offset: integer = 0): TSynthSignal;
// The tone of a phrase of Count samples from Voice, each note's tone cross-faded into the next's over 30 ms.
function SynthPhraseTone(Count: integer; const Phrase: TSynthPhrase; Offset: integer;
  Voice: TSynthPhraseVoice): TSynthSignal;

implementation

const
  csJoinSeconds = 0.03;
  // The share of a glide that lies before the new note's step (Double: Trunc of its product must match).
  csGlideEarly: Double = 0.7;

type
  // One glide of a phrase: its first and last sample, the pitches it leaves and reaches.
  // Coded by Claude (AI).
  TSynthGlide = record
    First, Last: integer;
    Before, After: Double;
  end;
  TSynthGlides = array of TSynthGlide;

function SynthRaisedCosine(Count, RiseLength: integer; Start: integer): TSynthSignal;
var
  SamplePos: integer;
begin
  SetLength(Result, Max(Count, 0));
  for SamplePos := 0 to Count - 1 do
    Result[SamplePos] := 0.5 - 0.5 * Cos(csSynthPi * EnsureRange((SamplePos - Start) / Max(RiseLength, 1), 0.0, 1.0));
end;

// The original's _glides: per further note the first and last sample of its glide and
// the pitches it leaves and reaches; a glide never begins before the one before it is over.
function Glides(Count: integer; const Phrase: TSynthPhrase; Offset: integer): TSynthGlides;
var
  NotePos, Join, Earliest: integer;
  Before: Double;
begin
  Join := SynthSampleCount(csJoinSeconds);
  SetLength(Result, Length(Phrase));
  Earliest := Join;
  Before := 0.0;
  for NotePos := 0 to High(Phrase) do
  begin
    Result[NotePos].First := Min(Max(Phrase[NotePos].StartSample + Offset - Trunc(csGlideEarly * Phrase[NotePos].GlideSamples),
      Earliest), Max(Count - 1, 0));
    Result[NotePos].Last := Min(Result[NotePos].First + Max(Phrase[NotePos].GlideSamples, 1), Count);
    Result[NotePos].Before := Before;
    Result[NotePos].After := Phrase[NotePos].Semitones;
    Earliest := Result[NotePos].Last + 2 * Join;
    Before := Phrase[NotePos].Semitones;
  end;
end;

function SynthPhrasePitch(Count: integer; const Phrase: TSynthPhrase; Offset: integer): TSynthSignal;
var
  Moves: TSynthGlides;
  Rise: TSynthSignal;
  GlidePos, SamplePos, GlideLength: integer;
begin
  Result := nil; // a managed result may arrive holding the caller's old array
  SetLength(Result, Max(Count, 0));
  Moves := Glides(Count, Phrase, Offset);
  for GlidePos := 0 to High(Moves) do
    with Moves[GlidePos] do
    begin
      GlideLength := Last - First;
      Rise := SynthRaisedCosine(GlideLength, GlideLength);
      for SamplePos := First to Last - 1 do
        Result[SamplePos] := Before + (After - Before) * Rise[SamplePos - First];
      for SamplePos := Max(Last, 0) to Count - 1 do
        Result[SamplePos] := After;
    end;
end;

function SynthPhraseTone(Count: integer; const Phrase: TSynthPhrase; Offset: integer;
  Voice: TSynthPhraseVoice): TSynthSignal;
var
  Moves: TSynthGlides;
  WindowFirst, WindowLast: array of integer;
  Weight, Fade, Tone: TSynthSignal;
  Join, MovePos, NotePos, First, Last, SamplePos, FadeLength, WeightLength: integer;
  Semitones: Double;
begin
  Result := nil; // a managed result may arrive holding the caller's old array
  SetLength(Result, Max(Count, 0));
  Join := SynthSampleCount(csJoinSeconds);
  Moves := Glides(Count, Phrase, Offset);
  SetLength(WindowFirst, Length(Moves));
  SetLength(WindowLast, Length(Moves));
  // Before a glide upwards, after a glide downwards: the higher note sounds while the pitch moves.
  for MovePos := 0 to High(Moves) do
    if Moves[MovePos].After > Moves[MovePos].Before then
    begin
      WindowFirst[MovePos] := Max(Moves[MovePos].First - Join, 0);
      WindowLast[MovePos] := Moves[MovePos].First;
    end
    else
    begin
      WindowFirst[MovePos] := Moves[MovePos].Last;
      WindowLast[MovePos] := Min(Moves[MovePos].Last + Join, Count);
    end;
  for NotePos := 0 to Length(Phrase) do
  begin
    if NotePos = 0 then Semitones := 0.0 else Semitones := Phrase[NotePos - 1].Semitones;
    if NotePos > 0 then First := WindowFirst[NotePos - 1] else First := 0;
    if NotePos < Length(Moves) then Last := WindowLast[NotePos] else Last := Count;
    if Last <= First then Continue;
    WeightLength := Last - First;
    SetLength(Weight, WeightLength);
    for SamplePos := 0 to WeightLength - 1 do Weight[SamplePos] := 1.0;
    if NotePos > 0 then
    begin
      FadeLength := Min(WindowLast[NotePos - 1] - First, WeightLength);
      Fade := SynthRaisedCosine(FadeLength, FadeLength);
      for SamplePos := 0 to FadeLength - 1 do Weight[SamplePos] := Fade[SamplePos];
    end;
    if NotePos < Length(Moves) then
    begin
      FadeLength := Min(Last - WindowFirst[NotePos], WeightLength);
      Fade := SynthRaisedCosine(FadeLength, FadeLength);
      for SamplePos := 0 to FadeLength - 1 do
        Weight[WeightLength - FadeLength + SamplePos] := Weight[WeightLength - FadeLength + SamplePos] * (1 - Fade[SamplePos]);
    end;
    Tone := Voice(Semitones, First, Last);
    for SamplePos := 0 to WeightLength - 1 do
      Result[First + SamplePos] := Result[First + SamplePos] + Weight[SamplePos] * Tone[SamplePos];
  end;
end;

end.
