(*
neuralsynthedit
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

// What the Synth studio shows of a score and how it changes one: the outline the
// page draws (studio_app/song.py describe_score: sections, bars, chords as Roman
// numerals with their names, each track's steps as levels) and the edit
// operations on a score's JSON: path operations (edits.py: set, delete, insert,
// rename, unset), song operations (song.py: add or delete a track, add, remove or
// rename a section) and inspector operations (inspector.py: change instrument,
// play mode, section plays). An edit works on the parsed JSON and writes it again
// with a fixed layout (two spaces, key order kept); the score's own layout is not kept.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthedit;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}
{$MINFPCONSTPREC 64}

interface

uses
  Classes, SysUtils, Math, fpjson,
  neuralsynththeory, neuralsynthpatterns, neuralsynthinstruments, neuralsynthscore, neuralsynthcatalogue;

const
  // The volume (dB) a new track starts at, below the parts already there.
  csSynthNewTrackVolume = -6;
  // Spaces per level of the JSON an edit writes (json.dumps(indent=2), as the templates).
  csSynthScoreIndent = 2;
  // The most characters of a version label made from an edit.
  csSynthEditLabelChars = 120;
  // SynthAddSectionOps' After for a new section at the end.
  csSynthSectionAtEnd = MaxInt - 1;
  // The most operations one edit applies.
  csSynthMaxEditOps = 1000;
  // Song and inspector operations (app.py SONG_OPS); every other op is a path operation.
  csSynthSongOps: array[0..7] of string = ('add_track', 'delete_track', 'add_section', 'remove_section',
    'rename_section', 'change_instrument', 'play_mode', 'section_plays');

type
  // A refused edit operation; the message is the sentence ("edit: tempo: ...").
  // Coded by Claude (AI).
  ESynthEditRefused = class(Exception);

  { One part of an edit path: a key (Name) or a list item (Index). }
  // Coded by Claude (AI).
  TSynthEditPathPart = record
    IsIndex: boolean;
    Name: string;
    // Index up to MaxInt (a larger one is past any list); IndexText: its digits as Python's int writes them.
    Index: integer;
    IndexText: string;
  end;
  TSynthEditPath = array of TSynthEditPathPart;

  { A chord of a progression as written (Symbol), as a numeral of the key and by name. }
  // Coded by Claude (AI).
  TSynthProgressionChord = record
    Symbol, Numeral, Name: string;
  end;

  { A progression read in a key: Text (the numerals to edit, or the text as written),
    Written ('text', 'names' or 'voicings'). IsRead false: none, or it does not read. }
  // Coded by Claude (AI).
  TSynthProgressionOutline = record
    IsRead: boolean;
    Text, Written: string;
    Chords: array of TSynthProgressionChord;
  end;

  { A section as the page shows it: Start in seconds, FirstBar from 1, its key, chord
    names and lengths in seconds, and its progression (its own when OwnProgression). }
  // Coded by Claude (AI).
  TSynthSectionOutline = record
    Name, KeyName: string;
    Start: Double;
    FirstBar, Bars: integer;
    ChordNames: TStringArray;
    ChordSeconds: array of Double;
    OwnProgression: boolean;
    Progression: TSynthProgressionOutline;
  end;

  { What a track plays in one section: the section's own instrument ('' none) and the
    steps as levels per bar (gain of a hit, 0 a rest, -1 a hold); HasLevels false: chords. }
  // Coded by Claude (AI).
  TSynthTrackPartOutline = record
    SectionName, InstrumentName: string;
    HasLevels: boolean;
    Levels: array of array of Double;
  end;

  { A track as the page shows it. Spec: the track as written, borrowed from the data
    the outline was made from (valid while that lives). }
  // Coded by Claude (AI).
  TSynthTrackOutline = record
    Name, InstrumentName, Kind, StepsText: string;
    PlaysChords: boolean;
    Parts: array of TSynthTrackPartOutline;
    Effects: TStringArray;
    HasVolume: boolean;
    Volume: Double;
    Spec: TJSONObject;
  end;

  { The facts of a score for the page (song.py describe_score). }
  // Coded by Claude (AI).
  TSynthScoreOutline = record
    Title, Description, KeyName, TimeText: string;
    Tempo, Seconds, BarSeconds: Double;
    Bars, Seed, StepsPerBar: integer;
    Loop, SectionsWritten, HasMusic: boolean;
    Sections: array of TSynthSectionOutline;
    Tracks: array of TSynthTrackOutline;
    Progression: TSynthProgressionOutline;
  end;

  { What an edit made: the new text, a label per op that changed something and the
    notes on what changes beyond the values named (an instrument change). }
  // Coded by Claude (AI).
  TSynthEditResult = record
    Text: string;
    Labels, Notes: TStringArray;
  end;

// Chord as a Roman numeral of Key (song.py roman_numeral): Gm(add9) in G minor is i(add9).
function SynthRomanNumeral(const Chord: TSynthChord; const Key: TSynthKey): string;
// A progression as written (text, names or voicings) read in Key; IsRead false when it does not read.
function SynthAnalyseProgression(Raw: TJSONData; const Key: TSynthKey): TSynthProgressionOutline;
// The sixteenths of a bar (4/4: 16, 3/4: 12, 6/8: 12).
function SynthStepsPerBar(TimeBeats, TimeUnit: integer): integer;
// A first pattern for a new track (song.py default_steps): one bar of beats; '' for a pad (it holds the chords).
function SynthDefaultSteps(Instrument: TSynthInstrument; TimeBeats, TimeUnit: integer): string;
// The outline of Score read from Data (its parsed JSON, kept alive while the outline is used).
function SynthScoreOutline(const Score: TSynthScore; Data: TJSONObject): TSynthScoreOutline;
// The outline as JSON in the original's field names.
function SynthScoreOutlineJSON(const Outline: TSynthScoreOutline): TJSONObject;
// SynthScoreOutlineJSON of score text that reads (raises ESynthScoreProblems otherwise).
function SynthScoreTextOutlineJSON(const ScoreText: string): TJSONObject;

// JSON text of Node as json.dumps(indent=Indent, ensure_ascii=False) writes it (no newline at the end).
function SynthScoreJSONText(Node: TJSONData; Indent: integer = csSynthScoreIndent): string;
// Node on one line as json.dumps writes it without indent (", " and ": "), the key order kept.
function SynthCompactJSONText(Node: TJSONData): string;
// 'tracks.bass.steps' or 'sections[2].bars' as parts; raises ESynthEditRefused when it does not read.
function SynthParseEditPath(const Path: string): TSynthEditPath;
// Applies one path operation (an object with op set, delete, insert, rename or unset, and path)
// to Root; raises ESynthEditRefused with the original's sentence.
procedure SynthApplyPathOp(Root: TJSONObject; Op: TJSONData);
{ Applies Ops (path, song and inspector operations) in order to ScoreText; the song ops
  are turned into path ops against the score as it is when their turn comes. }
function SynthApplyEdits(const ScoreText: string; Ops: TJSONArray): TSynthEditResult;
// The outline JSON of a score already read from Data (its parsed JSON).
function SynthScoreDataOutlineJSON(const Score: TSynthScore; Data: TJSONObject): TJSONObject;
// True when two score texts hold the same JSON (layout aside, key order counted).
function SynthSameScoreJSON(const TextA, TextB: string): boolean;
// The version label of an edit: Given, else the labels joined by '; ', else 'an edit'; at most 120 characters.
function SynthEditLabel(const Given: string; const Labels: TStringArray): string;
// The path operation {"op": "set", "path": Path, "value": Value}; it owns Value.
function SynthSetOp(const Path: string; Value: TJSONData): TJSONObject;
// Python's str() of a JSON value: a text as it is, anything else as its repr.
function SynthPythonText(Data: TJSONData): string;

// The song operations (song.py): the path ops they stand for, their label (and notes).
function SynthAddTrackOps(Data: TJSONObject; const Score: TSynthScore; const InstrumentName: string;
  NameData: TJSONData; out OpLabel: string): TJSONArray;
function SynthDeleteTrackOps(Data: TJSONObject; const Name: string; out OpLabel: string): TJSONArray;
// After: the section index to add after (below 0: at the start; csSynthSectionAtEnd or more: at the end).
function SynthAddSectionOps(Data: TJSONObject; After: integer; NameData: TJSONData; Bars: integer;
  out OpLabel: string): TJSONArray;
function SynthRemoveSectionOps(Data: TJSONObject; const Name: string; out OpLabel: string): TJSONArray;
function SynthRenameSectionOps(Data: TJSONObject; const Name: string; ToData: TJSONData;
  out OpLabel: string): TJSONArray;
// The inspector operations (inspector.py): the path ops, a label and notes on what changes.
function SynthChangeInstrumentOps(Data: TJSONObject; const Score: TSynthScore; const Track, Name: string;
  out OpLabel: string; out Notes: TStringArray): TJSONArray;
function SynthPlayModeOps(Data: TJSONObject; const Score: TSynthScore; const Track, Mode: string;
  out OpLabel: string; out Notes: TStringArray): TJSONArray;
function SynthSectionPlaysOps(Data: TJSONObject; const Track, Section: string; Plays: boolean;
  out OpLabel: string; out Notes: TStringArray): TJSONArray;

implementation

const
  csMinusSign = #$E2#$88#$92;
  csArrow = #$E2#$86#$92;
  csEllipsis = #$E2#$80#$A6;
  csRomanUpper: array[0..6] of string = ('I', 'II', 'III', 'IV', 'V', 'VI', 'VII');
  csPathOps = 'set, delete, insert, rename, unset';

// ----- Python's words for values ---------------------------------------------------------------

// Python's str() of a JSON value: text as it is, anything else as its repr.
function SynthPythonText(Data: TJSONData): string;
begin
  if (Data <> nil) and (Data.JSONType = jtString) then Result := SynthJSONBytes(Data.AsString)
  else Result := SynthPythonRepr(Data);
end;

// Python's str(op.get(Name, Default)) of an op's member.
function MemberText(Op: TJSONObject; const Name, Default: string): string;
begin
  if Op.Find(Name) = nil then Result := Default else Result := SynthPythonText(Op.Find(Name));
end;

// Python's truth of a JSON value (bool() of what YAML or JSON gives).
function PythonTruth(Data: TJSONData): boolean;
begin
  if Data = nil then Exit(False);
  case Data.JSONType of
    jtBoolean: Result := Data.AsBoolean;
    jtNumber: Result := Data.AsFloat <> 0;
    jtString: Result := Data.AsString <> '';
    jtArray, jtObject: Result := Data.Count > 0;
  else
    Result := False;
  end;
end;

// A whole number written as one (Python's int, not bool, not float).
function IsWholeNumber(Data: TJSONData): boolean;
begin
  Result := (Data <> nil) and (Data.JSONType = jtNumber) and
    ((TJSONNumber(Data).NumberType <> ntFloat) or (Data is TSynthJSONLongInteger));
end;

// An op's whole-number argument (index, after, keep, bars), any size as Python's int: one
// beyond +-2^62 is held as +-2^62, past every list and limit; False when Data is not an int.
function WholeArgument(Data: TJSONData; out Value: Int64): boolean;
const
  csFar = Int64(1) shl 62;
begin
  Value := 0;
  Result := IsWholeNumber(Data);
  if not Result then Exit;
  if Data is TSynthJSONLongInteger then
  begin
    if Copy(TSynthJSONLongInteger(Data).Digits, 1, 1) = '-' then Value := -csFar else Value := csFar;
  end
  else if TJSONNumber(Data).NumberType = ntQWord then Value := csFar
  else Value := EnsureRange(Data.AsInt64, -csFar, csFar);
end;

procedure AddText(var Items: TStringArray; const Text: string);
begin
  SetLength(Items, Length(Items) + 1);
  Items[High(Items)] := Text;
end;

function HasText(const Items: TStringArray; const Text: string): boolean;
var
  ItemPos: integer;
begin
  Result := False;
  for ItemPos := 0 to High(Items) do
    if Items[ItemPos] = Text then Exit(True);
end;

// The items without repeats, first seen first (dict.fromkeys).
function Unique(const Items: TStringArray): TStringArray;
var
  ItemPos: integer;
begin
  Result := nil;
  for ItemPos := 0 to High(Items) do
    if not HasText(Result, Items[ItemPos]) then AddText(Result, Items[ItemPos]);
end;

// ----- the JSON writer -------------------------------------------------------------------------

function JSONTextLiteral(const Text: string): string;
var
  CharPos: integer;
  Character: char;
begin
  Result := '"';
  for CharPos := 1 to Length(Text) do
  begin
    Character := Text[CharPos];
    case Character of
      '"': Result := Result + '\"';
      '\': Result := Result + '\\';
      #8: Result := Result + '\b';
      #9: Result := Result + '\t';
      #10: Result := Result + '\n';
      #12: Result := Result + '\f';
      #13: Result := Result + '\r';
      #0..#7, #11, #14..#31: Result := Result + '\u' + LowerCase(IntToHex(Ord(Character), 4));
    else
      Result := Result + Character;
    end;
  end;
  Result := Result + '"';
end;

// A number as json.dumps writes it (Python's repr; a float beyond the Double range as 1e999,
// which reads back as itself and is refused where it stands).
function JSONNumberText(Data: TJSONData): string;
begin
  if (TJSONNumber(Data).NumberType = ntFloat) and IsInfinite(Data.AsFloat) and
    not (Data is TSynthJSONLongInteger) then
  begin
    if Data.AsFloat > 0 then Exit('1e999') else Exit('-1e999');
  end;
  Result := SynthNumberRepr(Data);
end;

// Indent below 0: on one line, items after ", " (json.dumps without indent).
function WriteJSON(Node: TJSONData; Indent, Level: integer): string;
var
  ItemPos: integer;
  Inner, Outer: string;
begin
  case Node.JSONType of
    jtObject, jtArray:
      begin
        if Node.Count = 0 then
        begin
          if Node.JSONType = jtObject then Exit('{}') else Exit('[]');
        end;
        Outer := StringOfChar(' ', Max(Indent, 0) * Level);
        Inner := StringOfChar(' ', Max(Indent, 0) * (Level + 1));
        if Node.JSONType = jtObject then Result := '{' else Result := '[';
        for ItemPos := 0 to Node.Count - 1 do
        begin
          if ItemPos > 0 then Result := Result + ',';
          if Indent >= 0 then Result := Result + #10 + Inner
          else if ItemPos > 0 then Result := Result + ' ';
          if Node.JSONType = jtObject then
            Result := Result + JSONTextLiteral(SynthJSONBytes(TJSONObject(Node).Names[ItemPos])) + ': ';
          Result := Result + WriteJSON(Node.Items[ItemPos], Indent, Level + 1);
        end;
        if Indent >= 0 then Result := Result + #10 + Outer;
        if Node.JSONType = jtObject then Result := Result + '}' else Result := Result + ']';
      end;
    jtString: Result := JSONTextLiteral(SynthJSONBytes(Node.AsString));
    jtNumber: Result := JSONNumberText(Node);
    jtBoolean: if Node.AsBoolean then Result := 'true' else Result := 'false';
  else
    Result := 'null';
  end;
end;

function SynthScoreJSONText(Node: TJSONData; Indent: integer): string;
begin
  if Node = nil then Exit('null');
  Result := WriteJSON(Node, Indent, 0);
end;

function SynthCompactJSONText(Node: TJSONData): string;
begin
  if Node = nil then Exit('null');
  Result := WriteJSON(Node, -1, 0);
end;

// ----- the outline -----------------------------------------------------------------------------

// The letter name at the start of Text ([A-G][#b]?): its byte length, 0 when none.
function PitchPrefixLength(const Text: string): integer;
begin
  Result := 0;
  if (Text = '') or not (Text[1] in ['A'..'G']) then Exit;
  Result := 1;
  if (Length(Text) > 1) and (Text[2] in ['#', 'b']) then Result := 2;
end;

function EndsWithSixNine(const Text: string): boolean;
begin
  Result := Copy(Text, Length(Text) - 2, 3) = '6/9';
end;

function SynthRomanNumeral(const Chord: TSynthChord; const Key: TSynthKey): string;
var
  Relative, Degree, StepPos, PrefixLength, SlashPos: integer;
  Accidental, Body, Suffix, Numeral, Written: string;
  IsMinor, HasThird, HasMajorThird: boolean;

  function DegreeOf(PitchClass: integer): integer;
  var
    DegreePos: integer;
  begin
    Result := -1;
    for DegreePos := 0 to 6 do
      if csSynthModeSteps[Key.Mode, DegreePos] = PitchClass then Exit(DegreePos);
  end;

begin
  Relative := SynthFloorMod(Chord.Root - Key.Tonic, 12);
  Accidental := '';
  Degree := DegreeOf(Relative);
  if Degree < 0 then
  begin
    Degree := DegreeOf((Relative + 1) mod 12);
    Accidental := 'b';
    if Degree < 0 then
    begin
      Degree := DegreeOf(SynthFloorMod(Relative - 1, 12));
      Accidental := '#';
    end;
  end;
  HasThird := False;
  HasMajorThird := False;
  for StepPos := 0 to High(Chord.Intervals) do
  begin
    if Chord.Intervals[StepPos] = 3 then HasThird := True;
    if Chord.Intervals[StepPos] = 4 then HasMajorThird := True;
  end;
  IsMinor := HasThird and not HasMajorThird;
  Body := Chord.Name;
  SlashPos := Pos('/', Body);
  if (SlashPos > 0) and not EndsWithSixNine(Body) then Body := Copy(Body, 1, SlashPos - 1);
  PrefixLength := PitchPrefixLength(Body);
  if PrefixLength > 0 then Suffix := Copy(Body, PrefixLength + 1, MaxInt) else Suffix := '';
  if Copy(Suffix, 1, 3) = 'min' then
  begin
    Suffix := Copy(Suffix, 4, MaxInt);
    IsMinor := True;
  end
  else if (Copy(Suffix, 1, 1) = 'm') and (Copy(Suffix, 1, 3) <> 'maj') then
  begin
    Suffix := Copy(Suffix, 2, MaxInt);
    IsMinor := True;
  end;
  Numeral := csRomanUpper[Degree];
  if IsMinor then Numeral := LowerCase(Numeral);
  Result := Accidental + Numeral + Suffix;
  if Chord.Bass <> Chord.Root then
  begin
    Written := '';
    if (Pos('/', Chord.Symbol) > 0) and not EndsWithSixNine(Chord.Symbol) then
    begin
      SlashPos := Length(Chord.Symbol);
      while Chord.Symbol[SlashPos] <> '/' do Dec(SlashPos);
      Written := Copy(Chord.Symbol, SlashPos + 1, MaxInt);
    end;
    if (Written = '') or (PitchPrefixLength(Written) <> Length(Written)) then
      Written := SynthPitchName(Chord.Bass, SynthKeyFlats(Key));
    Result := Result + '/' + Written;
  end;
end;

function SynthAnalyseProgression(Raw: TJSONData; const Key: TSynthKey): TSynthProgressionOutline;
var
  Items: TStringArray;
  ItemPos: integer;
  Item: TJSONData;
  Chord: TSynthChord;
  HasVoicing: boolean;
  Numerals: TStringArray;
begin
  Result := Default(TSynthProgressionOutline);
  Items := nil;
  HasVoicing := False;
  if (Raw <> nil) and (Raw.JSONType = jtString) then
    Items := SynthSplitWords(StringReplace(StringReplace(SynthJSONBytes(Raw.AsString), '|', ' ', [rfReplaceAll]), ',', ' ',
      [rfReplaceAll]))
  else if (Raw <> nil) and (Raw.JSONType = jtArray) then
    for ItemPos := 0 to Raw.Count - 1 do
    begin
      Item := Raw.Items[ItemPos];
      if Item.JSONType = jtObject then
      begin
        HasVoicing := True;
        AddText(Items, MemberText(TJSONObject(Item), 'chord', ''));
      end
      else AddText(Items, SynthPythonText(Item));
    end;
  if Length(Items) = 0 then Exit;
  SetLength(Result.Chords, Length(Items));
  Numerals := nil;
  for ItemPos := 0 to High(Items) do
  begin
    try
      Chord := SynthParseChord(Items[ItemPos], Key);
    except
      on ESynthNotation do
      begin
        Result := Default(TSynthProgressionOutline);
        Exit;
      end;
    end;
    Result.Chords[ItemPos].Symbol := Items[ItemPos];
    Result.Chords[ItemPos].Numeral := SynthRomanNumeral(Chord, Key);
    Result.Chords[ItemPos].Name := Chord.Name;
    AddText(Numerals, Result.Chords[ItemPos].Numeral);
  end;
  Result.IsRead := True;
  if Raw.JSONType = jtString then
  begin
    Result.Written := 'text';
    Result.Text := SynthJSONBytes(Raw.AsString);
  end
  else
  begin
    if HasVoicing then Result.Written := 'voicings' else Result.Written := 'names';
    Result.Text := SynthJoinNames(Numerals, ' ');
  end;
end;

function SynthStepsPerBar(TimeBeats, TimeUnit: integer): integer;
begin
  Result := TimeBeats * 16 div TimeUnit;
end;

function SynthDefaultSteps(Instrument: TSynthInstrument; TimeBeats, TimeUnit: integer): string;
var
  PerBeat, PairPos, BeatPos: integer;
  Rest, Hold, Name, Cell: string;
  IsOdd: boolean;

  function Arpeggio(BeatIndex: integer): string;
  const
    csBroken = '1358';
  var
    Half: integer;
  begin
    if PerBeat < 2 then Exit(csBroken[BeatIndex mod 4 + 1]);
    Half := PerBeat div 2;
    Result := csBroken[(2 * BeatIndex) mod 4 + 1] + StringOfChar('.', Half - 1) +
      csBroken[(2 * BeatIndex + 1) mod 4 + 1] + StringOfChar('.', PerBeat - Half - 1);
  end;

  function Mark(IsHit: boolean; const Hit, Other: string): string;
  begin
    if IsHit then Result := Hit else Result := Other;
  end;

begin
  if Instrument.Kind = sikPad then Exit('');
  PerBeat := Max(16 div TimeUnit, 1);
  Rest := StringOfChar('.', PerBeat - 1);
  Hold := StringOfChar('-', PerBeat - 1);
  Name := Instrument.Name;
  Result := '';
  for BeatPos := 0 to TimeBeats - 1 do
  begin
    IsOdd := BeatPos mod 2 = 1;
    if Name = 'kick' then Cell := 'x' + Rest
    else if (Name = 'clap') or (Name = 'gated_snare') or (Name = 'snap') or (Name = 'snare_drum') then
      Cell := Mark(IsOdd, 'x', '.') + Rest
    else if Name = 'hat' then
    begin
      if PerBeat >= 4 then Cell := '..x' + StringOfChar('.', PerBeat - 3) else Cell := 'x' + Rest;
    end
    else if Name = 'open_hat' then
    begin
      if PerBeat >= 4 then Cell := '..' + Mark(IsOdd, 'x', '.') + StringOfChar('.', PerBeat - 3)
      else Cell := 'x' + Rest;
    end
    else if Name = 'tick' then
    begin
      Cell := '';
      for PairPos := 1 to PerBeat div 2 do Cell := Cell + 'o.';
      if Cell = '' then Cell := 'o';
    end
    else if (Name = 'boom') or (Name = 'pulsar') then Cell := Mark(BeatPos = 0, 'x', '.') + Rest
    else if Name = 'static' then Cell := Mark(BeatPos = 0, 'o', '.') + Rest
    else if Name = 'riser' then Cell := Mark(BeatPos = 0, 'x', '-') + Hold
    else if Name = 'sub' then Cell := Mark(BeatPos = 0, '1', '-') + Hold
    else if (Name = 'synth_bass') or (Name = 'analog_bass') then Cell := Mark(not IsOdd, '1', '.') + Rest
    else if Name = 'piano' then Cell := Mark(not IsOdd, '*', '-') + Hold
    else if Name = 'soft_lead' then Cell := Mark(BeatPos < TimeBeats - 1, '531-'[BeatPos mod 4 + 1], '-') + Hold
    else if Name = 'music_box' then Cell := '5385'[BeatPos mod 4 + 1] + Rest
    else if Name = 'bell' then Cell := Mark(BeatPos = 0, '5', '.') + Rest
    else if Name = 'woodblock' then Cell := '1' + Rest
    else if Name = 'frame_drum' then Cell := 'x' + Rest
    else if Name = 'choir' then Cell := Mark(BeatPos = 0, '*', '-') + Hold
    // A drum without a pattern of its own (taiko, bass drum, cymbal, tam-tam): one hit a bar.
    else if Instrument.Kind = sikDrum then Cell := Mark(BeatPos = 0, 'x', '.') + Rest
    else Cell := Arpeggio(BeatPos);
    if BeatPos > 0 then Result := Result + ' ';
    Result := Result + Cell;
  end;
end;

function PartEffects(const Part: TSynthTrackPart): TStringArray;
begin
  Result := nil;
  if Part.Spread <> 0 then AddText(Result, 'spread');
  if Length(Part.VolumeCurve.Points) > 0 then AddText(Result, 'volume curve');
  if Length(Part.Width.Points) > 0 then AddText(Result, 'width');
  if Length(Part.Lowpass.Points) > 0 then AddText(Result, 'lowpass');
  if Length(Part.Highpass.Points) > 0 then AddText(Result, 'highpass');
  if Part.Duck.IsOn then AddText(Result, 'duck');
  if Part.Gate.IsOn then AddText(Result, 'gate');
  if Part.Echo.IsOn then AddText(Result, 'echo');
  if Part.Reverb.IsOn then AddText(Result, 'reverb');
end;

// song.py steps_text: a track's steps as one line ('' when it has none).
function StepsTextOf(Spec: TJSONObject): string;
var
  Steps: TJSONData;
  ItemPos: integer;
begin
  Result := '';
  if Spec = nil then Exit;
  Steps := Spec.Find('steps');
  if (Steps = nil) or (Steps.JSONType = jtNull) then Exit;
  if Steps.JSONType <> jtArray then Exit(SynthPythonText(Steps));
  for ItemPos := 0 to Steps.Count - 1 do
  begin
    if ItemPos > 0 then Result := Result + ' | ';
    Result := Result + SynthPythonText(Steps.Items[ItemPos]);
  end;
end;

function SynthScoreOutline(const Score: TSynthScore; Data: TJSONObject): TSynthScoreOutline;
var
  SectionPos, ChordPos, TrackPos, PartPos, BarPos, StepPos, EffectPos: integer;
  RawSections, Item, TracksData: TJSONData;
  Track: TSynthTrack;
  Part: TSynthTrackPart;
  Steps: TSynthPattern;
begin
  Result := Default(TSynthScoreOutline);
  Result.Title := Score.Title;
  Result.Description := Score.Description;
  Result.KeyName := Score.Key.Name;
  Result.Tempo := Score.Tempo;
  Result.TimeText := IntToStr(Score.TimeBeats) + '/' + IntToStr(Score.TimeUnit);
  Result.Bars := SynthScoreBars(Score);
  Result.Loop := Score.Loop;
  Result.Seed := Score.Seed;
  Result.Seconds := SynthScoreSamples(Score) / csSynthScoreRate;
  Result.BarSeconds := Score.Bar / csSynthScoreRate;
  Result.StepsPerBar := SynthStepsPerBar(Score.TimeBeats, Score.TimeUnit);
  RawSections := Data.Find('sections');
  Result.SectionsWritten := (RawSections <> nil) and (RawSections.JSONType = jtArray);
  Result.Progression := SynthAnalyseProgression(Data.Find('progression'), Score.Key);
  SetLength(Result.Sections, Length(Score.Sections));
  for SectionPos := 0 to High(Score.Sections) do
    with Result.Sections[SectionPos] do
    begin
      Name := Score.Sections[SectionPos].Name;
      KeyName := Score.Sections[SectionPos].Key.Name;
      Start := Int64(Score.Sections[SectionPos].FirstBar) * Score.Bar / csSynthScoreRate;
      FirstBar := Score.Sections[SectionPos].FirstBar + 1;
      Bars := Score.Sections[SectionPos].Bars;
      SetLength(ChordNames, Length(Score.Sections[SectionPos].Chords));
      SetLength(ChordSeconds, Length(Score.Sections[SectionPos].Chords));
      for ChordPos := 0 to High(Score.Sections[SectionPos].Chords) do
      begin
        ChordNames[ChordPos] := Score.Sections[SectionPos].Chords[ChordPos].Chord.Name;
        ChordSeconds[ChordPos] := Score.Sections[SectionPos].Chords[ChordPos].Length / csSynthScoreRate;
      end;
      Item := nil;
      if Result.SectionsWritten and (SectionPos < RawSections.Count) then Item := RawSections.Items[SectionPos];
      OwnProgression := (Item <> nil) and (Item.JSONType = jtObject) and (TJSONObject(Item).Find('progression') <> nil);
      if OwnProgression then
        Progression := SynthAnalyseProgression(TJSONObject(Item).Find('progression'), Score.Sections[SectionPos].Key)
      else
        Progression := SynthAnalyseProgression(Data.Find('progression'), Score.Sections[SectionPos].Key);
    end;
  TracksData := Data.Find('tracks');
  SetLength(Result.Tracks, Length(Score.Tracks));
  for TrackPos := 0 to High(Score.Tracks) do
  begin
    Track := Score.Tracks[TrackPos];
    with Result.Tracks[TrackPos] do
    begin
      Name := Track.Name;
      InstrumentName := Track.Instrument.Name;
      Kind := csSynthKindNames[Track.Instrument.Kind];
      PlaysChords := Track.PlayChords;
      Spec := nil;
      if (TracksData is TJSONObject) and (TJSONObject(TracksData).Find(Track.Name) is TJSONObject) then
        Spec := TJSONObject(TJSONObject(TracksData).Find(Track.Name));
      if PlaysChords then StepsText := 'chords' else StepsText := StepsTextOf(Spec);
      HasVolume := True;
      Volume := 0;
      if Spec <> nil then
      begin
        Volume := 0;
        if Spec.Find('volume') <> nil then
        begin
          // song.py: a number, else None (a curve).
          HasVolume := Spec.Find('volume').JSONType = jtNumber;
          if HasVolume then Volume := Spec.Find('volume').AsFloat;
        end;
      end;
      Effects := nil;
      SetLength(Parts, Length(Track.Parts));
      for PartPos := 0 to High(Track.Parts) do
      begin
        Part := Track.Parts[PartPos];
        if PlaysChords then Result.HasMusic := True;
        Parts[PartPos].SectionName := Score.Sections[Part.SectionIndex].Name;
        if Part.Instrument <> nil then Parts[PartPos].InstrumentName := Part.Instrument.Name
        else Parts[PartPos].InstrumentName := '';
        for EffectPos := 0 to High(PartEffects(Part)) do
          if not HasText(Effects, PartEffects(Part)[EffectPos]) then AddText(Effects, PartEffects(Part)[EffectPos]);
        Steps := Part.Steps;
        Parts[PartPos].HasLevels := Length(Steps) > 0;
        SetLength(Parts[PartPos].Levels, Length(Steps));
        for BarPos := 0 to High(Steps) do
        begin
          SetLength(Parts[PartPos].Levels[BarPos], Length(Steps[BarPos]));
          for StepPos := 0 to High(Steps[BarPos]) do
            case Steps[BarPos][StepPos].Kind of
              sskHold: Parts[PartPos].Levels[BarPos][StepPos] := -1;
              sskRest: Parts[PartPos].Levels[BarPos][StepPos] := 0;
            else
              if BarPos < Score.Sections[Part.SectionIndex].Bars then Result.HasMusic := True;
              if (Length(Part.Accent) > 0) and SynthAccented(Part.Accent, Length(Steps[BarPos]), StepPos) and
                not Steps[BarPos][StepPos].Marked then
                Parts[PartPos].Levels[BarPos][StepPos] := csSynthAccentGain
              else
                Parts[PartPos].Levels[BarPos][StepPos] := Steps[BarPos][StepPos].Gain;
            end;
        end;
      end;
    end;
  end;
end;

function ProgressionJSON(const Progression: TSynthProgressionOutline): TJSONData;
var
  Chords: TJSONArray;
  ChordPos: integer;
begin
  if not Progression.IsRead then Exit(TJSONNull.Create);
  Chords := TJSONArray.Create;
  for ChordPos := 0 to High(Progression.Chords) do
    with Progression.Chords[ChordPos] do
      Chords.Add(TJSONObject.Create(['symbol', Symbol, 'numeral', Numeral, 'name', Name]));
  Result := TJSONObject.Create(['text', Progression.Text, 'written', Progression.Written, 'chords', Chords]);
end;

function SynthScoreOutlineJSON(const Outline: TSynthScoreOutline): TJSONObject;
var
  Sections, Tracks, Names, Seconds, Levels, Bar: TJSONArray;
  Section, Track, Instruments, PartLevels: TJSONObject;
  SectionPos, ChordPos, TrackPos, PartPos, BarPos, StepPos: integer;
  HasOwnInstrument: boolean;
  Value: TJSONData;
begin
  Result := TJSONObject.Create;
  try
    Result.Add('title', Outline.Title);
    Result.Add('key', Outline.KeyName);
    Result.Add('tempo', SynthNumberJSON(Outline.Tempo));
    Result.Add('time', Outline.TimeText);
    Result.Add('bars', Outline.Bars);
    Result.Add('loop', Outline.Loop);
    Result.Add('seed', Outline.Seed);
    Result.Add('seconds', SynthRoundedJSON(Outline.Seconds, 3));
    Sections := TJSONArray.Create;
    Result.Add('sections', Sections);
    for SectionPos := 0 to High(Outline.Sections) do
      with Outline.Sections[SectionPos] do
      begin
        Section := TJSONObject.Create(['name', Name]);
        Sections.Add(Section);
        Section.Add('start', SynthRoundedJSON(Start, 3));
        Section.Add('bars', Bars);
        Section.Add('key', KeyName);
        Names := TJSONArray.Create;
        for ChordPos := 0 to High(ChordNames) do Names.Add(ChordNames[ChordPos]);
        Section.Add('chords', Names);
        Section.Add('first_bar', FirstBar);
        Section.Add('own_progression', OwnProgression);
        Section.Add('progression', ProgressionJSON(Progression));
        Seconds := TJSONArray.Create;
        for ChordPos := 0 to High(ChordSeconds) do Seconds.Add(SynthRoundedJSON(ChordSeconds[ChordPos], 3));
        Section.Add('chord_seconds', Seconds);
      end;
    Tracks := TJSONArray.Create;
    Result.Add('tracks', Tracks);
    for TrackPos := 0 to High(Outline.Tracks) do
      with Outline.Tracks[TrackPos] do
      begin
        Track := TJSONObject.Create(['name', Name, 'instrument', InstrumentName]);
        Tracks.Add(Track);
        HasOwnInstrument := False;
        for PartPos := 0 to High(Parts) do
          if Parts[PartPos].InstrumentName <> '' then HasOwnInstrument := True;
        if HasOwnInstrument then
        begin
          Instruments := TJSONObject.Create;
          for PartPos := 0 to High(Parts) do
            if Parts[PartPos].InstrumentName <> '' then
              Instruments.Add(Parts[PartPos].SectionName, Parts[PartPos].InstrumentName);
          Track.Add('instruments', Instruments);
        end;
        if PlaysChords then Track.Add('plays', 'chords') else Track.Add('plays', 'steps');
        Names := TJSONArray.Create;
        for PartPos := 0 to High(Parts) do Names.Add(Parts[PartPos].SectionName);
        Track.Add('sections', Names);
        Names := TJSONArray.Create;
        for PartPos := 0 to High(Effects) do Names.Add(Effects[PartPos]);
        Track.Add('effects', Names);
        Track.Add('steps', StepsText);
        if HasVolume then Track.Add('volume', SynthNumberJSON(Volume)) else Track.Add('volume', TJSONNull.Create);
        Value := nil;
        if Spec <> nil then Value := Spec.Find('pan');
        if Value <> nil then Track.Add('pan', Value.Clone) else Track.Add('pan', 0);
        Value := nil;
        if Spec <> nil then Value := Spec.Find('settings');
        if (Value <> nil) and (Value.JSONType = jtObject) then Track.Add('settings', Value.Clone)
        else Track.Add('settings', TJSONObject.Create);
        Track.Add('kind', Kind);
        PartLevels := TJSONObject.Create;
        Track.Add('levels', PartLevels);
        for PartPos := 0 to High(Parts) do
        begin
          if not Parts[PartPos].HasLevels then
          begin
            PartLevels.Add(Parts[PartPos].SectionName, TJSONNull.Create);
            Continue;
          end;
          Levels := TJSONArray.Create;
          PartLevels.Add(Parts[PartPos].SectionName, Levels);
          for BarPos := 0 to High(Parts[PartPos].Levels) do
          begin
            Bar := TJSONArray.Create;
            Levels.Add(Bar);
            for StepPos := 0 to High(Parts[PartPos].Levels[BarPos]) do
              Bar.Add(SynthRoundedJSON(Parts[PartPos].Levels[BarPos][StepPos], 2));
          end;
        end;
        if Spec <> nil then Track.Add('spec', Spec.Clone) else Track.Add('spec', TJSONObject.Create);
      end;
    Result.Add('sections_written', Outline.SectionsWritten);
    Result.Add('progression', ProgressionJSON(Outline.Progression));
    Result.Add('description', Outline.Description);
    Result.Add('bar_seconds', SynthRoundedJSON(Outline.BarSeconds, 6));
    Result.Add('steps_per_bar', Outline.StepsPerBar);
  except
    Result.Free;
    raise;
  end;
end;

function SynthScoreDataOutlineJSON(const Score: TSynthScore; Data: TJSONObject): TJSONObject;
begin
  Result := SynthScoreOutlineJSON(SynthScoreOutline(Score, Data));
end;

function SynthScoreTextOutlineJSON(const ScoreText: string): TJSONObject;
var
  Data: TJSONData;
begin
  Data := SynthParseScoreJSON(ScoreText);
  try
    Result := SynthScoreDataOutlineJSON(SynthReadScoreData(Data), TJSONObject(Data));
  finally
    Data.Free;
  end;
end;

// ----- path operations (edits.py) --------------------------------------------------------------

procedure Refuse(const Sentence: string);
begin
  raise ESynthEditRefused.Create(Sentence);
end;

function SynthParseEditPath(const Path: string): TSynthEditPath;
var
  TextPos, MatchStart, PathPos, DigitEnd, Code: integer;
  Part: TSynthEditPathPart;
  IsMatch: boolean;
  Number: Int64;
  Digits: string;
begin
  Result := nil;
  PathPos := 1;
  TextPos := 1;
  while TextPos <= Length(Path) do
  begin
    IsMatch := False;
    Part := Default(TSynthEditPathPart);
    MatchStart := TextPos;
    if not (Path[TextPos] in ['.', '[', ']']) then
    begin
      while (TextPos <= Length(Path)) and not (Path[TextPos] in ['.', '[', ']']) do Inc(TextPos);
      Part.Name := Copy(Path, MatchStart, TextPos - MatchStart);
      IsMatch := True;
    end
    else if Path[TextPos] = '[' then
    begin
      DigitEnd := TextPos + 1;
      while (DigitEnd <= Length(Path)) and (Path[DigitEnd] in ['0'..'9']) do Inc(DigitEnd);
      if (DigitEnd > TextPos + 1) and (DigitEnd <= Length(Path)) and (Path[DigitEnd] = ']') then
      begin
        Part.IsIndex := True;
        Digits := Copy(Path, TextPos + 1, DigitEnd - TextPos - 1);
        while (Length(Digits) > 1) and (Digits[1] = '0') do Delete(Digits, 1, 1);
        Part.IndexText := Digits;
        Val(Copy(Digits, 1, 18), Number, Code);
        if (Code <> 0) or (Length(Digits) > 18) or (Number > MaxInt) then Number := MaxInt;
        Part.Index := Number;
        TextPos := DigitEnd + 1;
        IsMatch := True;
      end;
    end;
    if not IsMatch then
    begin
      Inc(TextPos);
      Continue;
    end;
    if (MatchStart <> PathPos) and (Copy(Path, PathPos, MatchStart - PathPos) <> '.') then
      Refuse('edit: cannot read the path ' + SynthTextRepr(Path));
    SetLength(Result, Length(Result) + 1);
    Result[High(Result)] := Part;
    PathPos := TextPos;
  end;
  if (Length(Result) = 0) or (PathPos <> Length(Path) + 1) then
    Refuse('edit: cannot read the path ' + SynthTextRepr(Path));
end;

function PathText(const Parts: TSynthEditPath; Count: integer): string;
var
  PartPos: integer;
begin
  Result := '';
  for PartPos := 0 to Count - 1 do
    if Parts[PartPos].IsIndex then Result := Result + '[' + Parts[PartPos].IndexText + ']'
    else if Result = '' then Result := Parts[PartPos].Name
    else Result := Result + '.' + Parts[PartPos].Name;
end;

function PartRepr(const Part: TSynthEditPathPart): string;
begin
  if Part.IsIndex then Result := '[' + Part.IndexText + ']' else Result := SynthTextRepr(Part.Name);
end;

type
  TJSONNodes = array of TJSONData;

// The nodes along Parts from Root: shorter than Parts + 1 when one is missing.
function Walk(Root: TJSONData; const Parts: TSynthEditPath; const Path: string): TJSONNodes;
var
  PartPos: integer;
  Node, Child: TJSONData;
begin
  Result := nil;
  SetLength(Result, 1);
  Result[0] := Root;
  for PartPos := 0 to High(Parts) do
  begin
    Node := Result[High(Result)];
    Child := nil;
    if not Parts[PartPos].IsIndex then
    begin
      if Node.JSONType <> jtObject then
        Refuse('edit: ' + Path + ': ' + PartRepr(Parts[PartPos]) + ' is not in an object');
      Child := TJSONObject(Node).Find(Parts[PartPos].Name);
    end
    else
    begin
      if Node.JSONType <> jtArray then
        Refuse('edit: ' + Path + ': ' + PartRepr(Parts[PartPos]) + ' is not in a list');
      if Parts[PartPos].Index < Node.Count then Child := Node.Items[Parts[PartPos].Index];
    end;
    if Child = nil then Break;
    SetLength(Result, Length(Result) + 1);
    Result[High(Result)] := Child;
  end;
end;

// Replaces the member or item Part of Parent by Value (owned from here), in its place.
procedure ReplaceChild(Parent: TJSONData; const Part: TSynthEditPathPart; Value: TJSONData);
begin
  if Part.IsIndex then TJSONArray(Parent).Items[Part.Index] := Value
  else TJSONObject(Parent).Elements[Part.Name] := Value;
end;

// The score reader's refusal of a key it could not read back (a JSON key is at most 255 bytes there).
procedure CheckNewKey(const Path, Key: string);
begin
  if Length(Key) > csSynthMaxKeyBytes then
    Refuse('edit: ' + Path + ': a key of ' + IntToStr(Length(Key)) + ' bytes; a key is at most ' +
      IntToStr(csSynthMaxKeyBytes) + ' bytes (' + IntToStr(csSynthMaxKeyBytes) + ' letters a-z): write a shorter one');
end;

// A copy of Value as the original writes it into the score (edits.py flow): a whole float below
// 1e15 becomes an integer (2.0 is 2, -0.0 is 0); a float beyond the Double range is refused.
function WrittenValue(Value: TJSONData): TJSONData;
var
  ItemPos: integer;
  Number: Double;
begin
  case Value.JSONType of
    jtNumber:
      begin
        if (TJSONNumber(Value).NumberType <> ntFloat) or (Value is TSynthJSONLongInteger) then Exit(Value.Clone);
        Number := Value.AsFloat;
        if IsNan(Number) or IsInfinite(Number) then
          Refuse('edit: ' + SynthShortText(Number) + ' is not a number a score can hold');
        if (Frac(Number) = 0) and (Abs(Number) < 1e15) then Exit(TJSONInt64Number.Create(Trunc(Number)));
        Result := Value.Clone;
      end;
    jtArray:
      begin
        Result := TJSONArray.Create;
        try
          for ItemPos := 0 to Value.Count - 1 do TJSONArray(Result).Add(WrittenValue(Value.Items[ItemPos]));
        except
          Result.Free;
          raise;
        end;
      end;
    jtObject:
      begin
        Result := TJSONObject.Create;
        try
          for ItemPos := 0 to Value.Count - 1 do
            TJSONObject(Result).Add(TJSONObject(Value).Names[ItemPos], WrittenValue(Value.Items[ItemPos]));
        except
          Result.Free;
          raise;
        end;
      end;
  else
    Result := Value.Clone;
  end;
end;

procedure SetPathValue(Root: TJSONObject; const Parts: TSynthEditPath; const Path: string; Value: TJSONData);
var
  Nodes: TJSONNodes;
  Nested: TJSONData;
  MissingPos, PartPos: integer;
begin
  Nodes := Walk(Root, Parts, Path);
  if Length(Nodes) = Length(Parts) + 1 then
  begin
    ReplaceChild(Nodes[High(Nodes) - 1], Parts[High(Parts)], WrittenValue(Value));
    Exit;
  end;
  MissingPos := Length(Nodes) - 1;
  if Parts[MissingPos].IsIndex then
    Refuse('edit: ' + Path + ': no item ' + Parts[MissingPos].IndexText + ' in the list (insert it)');
  for PartPos := MissingPos + 1 to High(Parts) do
    if Parts[PartPos].IsIndex then Refuse('edit: ' + Path + ': cannot make a list item in a missing list');
  if Nodes[High(Nodes)].JSONType <> jtObject then
    Refuse('edit: ' + Path + ': the parent of ' + PartRepr(Parts[MissingPos]) + ' is not an object');
  for PartPos := MissingPos to High(Parts) do CheckNewKey(Path, Parts[PartPos].Name);
  Nested := WrittenValue(Value);
  for PartPos := High(Parts) downto MissingPos + 1 do
    Nested := TJSONObject.Create([Parts[PartPos].Name, Nested]);
  TJSONObject(Nodes[High(Nodes)]).Add(Parts[MissingPos].Name, Nested);
end;

procedure DeletePathValue(Root: TJSONObject; const Parts: TSynthEditPath; const Path: string);
var
  Nodes: TJSONNodes;
  Parent: TJSONData;
begin
  Nodes := Walk(Root, Parts, Path);
  if Length(Nodes) <> Length(Parts) + 1 then Refuse('edit: ' + Path + ': nothing there to delete');
  Parent := Nodes[High(Nodes) - 1];
  if Parts[High(Parts)].IsIndex then TJSONArray(Parent).Delete(Parts[High(Parts)].Index)
  else TJSONObject(Parent).Delete(Parts[High(Parts)].Name);
end;

procedure InsertPathItem(Root: TJSONObject; const Parts: TSynthEditPath; const Path: string;
  IndexData, Value: TJSONData);
var
  Nodes: TJSONNodes;
  List: TJSONArray;
  Index: Int64;
begin
  Nodes := Walk(Root, Parts, Path);
  if (Length(Nodes) <> Length(Parts) + 1) or (Nodes[High(Nodes)].JSONType <> jtArray) then
    Refuse('edit: ' + Path + ': not a list');
  List := TJSONArray(Nodes[High(Nodes)]);
  if not WholeArgument(IndexData, Index) then Index := -1;
  if (Index < 0) or (Index > List.Count) then
    Refuse('edit: ' + Path + ': the index is a whole number from 0 to ' + IntToStr(List.Count));
  List.Insert(Integer(Index), WrittenValue(Value));
end;

procedure RenamePathKey(Root: TJSONObject; const Parts: TSynthEditPath; const Path: string; ToData: TJSONData);
var
  Nodes: TJSONNodes;
  Parent: TJSONObject;
  NewName: string;
  Names: TStringArray;
  Values: array of TJSONData;
  MemberPos: integer;
begin
  if (ToData = nil) or (ToData.JSONType <> jtString) or (ToData.AsString = '') then
    Refuse('edit: ' + Path + ': give the new name (to)');
  NewName := SynthJSONBytes(ToData.AsString);
  Nodes := Walk(Root, Parts, Path);
  if (Length(Nodes) <> Length(Parts) + 1) or (Nodes[High(Nodes) - 1].JSONType <> jtObject) or
    Parts[High(Parts)].IsIndex then
    Refuse('edit: ' + Path + ': no such key to rename');
  Parent := TJSONObject(Nodes[High(Nodes) - 1]);
  if Parent.Find(NewName) <> nil then Refuse('edit: ' + Path + ': ' + SynthTextRepr(NewName) + ' is already there');
  CheckNewKey(Path, NewName);
  // Rebuilt in order: the key keeps its place (a track's place is its place in the mix).
  SetLength(Names, Parent.Count);
  SetLength(Values, Parent.Count);
  for MemberPos := Parent.Count - 1 downto 0 do
  begin
    Names[MemberPos] := SynthJSONBytes(Parent.Names[MemberPos]);
    if Names[MemberPos] = Parts[High(Parts)].Name then Names[MemberPos] := NewName;
    Values[MemberPos] := Parent.Extract(MemberPos);
  end;
  for MemberPos := 0 to High(Names) do Parent.Add(Names[MemberPos], Values[MemberPos]);
end;

function CopyPath(const Parts: TSynthEditPath; Count: integer): TSynthEditPath;
begin
  Result := Copy(Parts, 0, Count);
end;

procedure UnsetPathValue(Root: TJSONObject; const Parts: TSynthEditPath; const Path: string; Keep: integer);
var
  Nodes: TJSONNodes;
  KeyCount: integer;
  Parent: TJSONData;
  Empty: TJSONObject;
begin
  if Parts[High(Parts)].IsIndex then Refuse('edit: unset ' + Path + ': name a key, not a list item');
  Nodes := Walk(Root, Parts, Path);
  if Length(Nodes) <> Length(Parts) + 1 then Exit;
  // Nodes[i] is the node at the first i parts: the parent of the first KeyCount parts is Nodes[KeyCount - 1].
  KeyCount := Length(Parts);
  while (KeyCount - 1 > Keep) and (Nodes[KeyCount - 1].JSONType = jtObject) and (Nodes[KeyCount - 1].Count = 1) and
    not Parts[KeyCount - 2].IsIndex do
    Dec(KeyCount);
  Parent := Nodes[KeyCount - 1];
  if (Parent.JSONType = jtObject) and (Parent.Count = 1) and (KeyCount - 1 >= 1) then
  begin
    Empty := TJSONObject.Create;
    try
      SetPathValue(Root, CopyPath(Parts, KeyCount - 1), PathText(Parts, KeyCount - 1), Empty);
    finally
      Empty.Free;
    end;
  end
  else DeletePathValue(Root, CopyPath(Parts, KeyCount), PathText(Parts, KeyCount));
end;

procedure SynthApplyPathOp(Root: TJSONObject; Op: TJSONData);
var
  Kind, Path: TJSONData;
  KindText, PathString: string;
  Parts: TSynthEditPath;
  Keep: TJSONData;
  KeepCount: Int64;
  Value: TJSONData;
  NullValue: TJSONNull;
begin
  if (Op = nil) or (Op.JSONType <> jtObject) then
    Refuse('edit: each edit is an object like {"op": "set", "path": "tempo", "value": 126}');
  Kind := TJSONObject(Op).Find('op');
  Path := TJSONObject(Op).Find('path');
  KindText := SynthPythonText(Kind);
  if (Path = nil) or (Path.JSONType <> jtString) then
    Refuse('edit: ' + KindText + ': give the path of the value (e.g. tracks.bass.volume)');
  PathString := SynthJSONBytes(Path.AsString);
  if (Kind <> nil) and (Kind.JSONType = jtString) and (KindText = 'set') then
  begin
    Parts := SynthParseEditPath(PathString);
    Value := TJSONObject(Op).Find('value');
    if Value <> nil then SetPathValue(Root, Parts, PathString, Value)
    else
    begin
      NullValue := TJSONNull.Create;
      try
        SetPathValue(Root, Parts, PathString, NullValue);
      finally
        NullValue.Free;
      end;
    end;
  end
  else if (Kind <> nil) and (Kind.JSONType = jtString) and (KindText = 'delete') then
    DeletePathValue(Root, SynthParseEditPath(PathString), PathString)
  else if (Kind <> nil) and (Kind.JSONType = jtString) and (KindText = 'insert') then
  begin
    Parts := SynthParseEditPath(PathString);
    Value := TJSONObject(Op).Find('value');
    NullValue := TJSONNull.Create;
    try
      if Value = nil then Value := NullValue;
      InsertPathItem(Root, Parts, PathString, TJSONObject(Op).Find('index'), Value);
    finally
      NullValue.Free;
    end;
  end
  else if (Kind <> nil) and (Kind.JSONType = jtString) and (KindText = 'rename') then
  begin
    // edits.py checks the new name before it reads the path.
    if (TJSONObject(Op).Find('to') = nil) or (TJSONObject(Op).Find('to').JSONType <> jtString) or
      (TJSONObject(Op).Find('to').AsString = '') then
      Refuse('edit: ' + PathString + ': give the new name (to)');
    RenamePathKey(Root, SynthParseEditPath(PathString), PathString, TJSONObject(Op).Find('to'));
  end
  else if (Kind <> nil) and (Kind.JSONType = jtString) and (KindText = 'unset') then
  begin
    Keep := TJSONObject(Op).Find('keep');
    KeepCount := 2;
    if (Keep <> nil) and (not WholeArgument(Keep, KeepCount) or (KeepCount < 1)) then
      Refuse('edit: unset ' + PathString + ': keep is a whole number of path parts (at least 1)');
    UnsetPathValue(Root, SynthParseEditPath(PathString), PathString, Integer(Min(KeepCount, MaxInt)));
  end
  else
    Refuse('edit: unknown op ' + SynthPythonRepr(Kind) + ' (' + csPathOps + ')');
end;

// ----- building ops ----------------------------------------------------------------------------

function SynthSetOp(const Path: string; Value: TJSONData): TJSONObject;
begin
  Result := TJSONObject.Create(['op', 'set', 'path', Path, 'value', Value]);
end;

function PathOp(const Kind, Path: string): TJSONObject;
begin
  Result := TJSONObject.Create(['op', Kind, 'path', Path]);
end;

function NamesJSON(const Names: TStringArray): TJSONArray;
var
  NamePos: integer;
begin
  Result := TJSONArray.Create;
  for NamePos := 0 to High(Names) do Result.Add(Names[NamePos]);
end;

// song.py _names: a name or a list of names (each as str()); False for anything else.
function NamesOf(Value: TJSONData; out Names: TStringArray): boolean;
var
  ItemPos: integer;
begin
  Names := nil;
  Result := True;
  if (Value <> nil) and (Value.JSONType = jtString) then AddText(Names, SynthJSONBytes(Value.AsString))
  else if (Value <> nil) and (Value.JSONType = jtArray) then
    for ItemPos := 0 to Value.Count - 1 do AddText(Names, SynthPythonText(Value.Items[ItemPos]))
  else Result := False;
end;

function TracksOf(Data: TJSONObject): TJSONObject;
begin
  Result := nil;
  if (Data <> nil) and (Data.Find('tracks') is TJSONObject) then Result := TJSONObject(Data.Find('tracks'));
end;

function TrackNames(Data: TJSONObject): TStringArray;
var
  Tracks: TJSONObject;
  TrackPos: integer;
begin
  Result := nil;
  Tracks := TracksOf(Data);
  if Tracks <> nil then
    for TrackPos := 0 to Tracks.Count - 1 do AddText(Result, Tracks.Names[TrackPos]);
end;

function FreeName(const Base: string; const Taken: TStringArray): string;
var
  Suffix: integer;
begin
  if not HasText(Taken, Base) then Exit(Base);
  Suffix := 2;
  while HasText(Taken, Base + '_' + IntToStr(Suffix)) do Inc(Suffix);
  Result := Base + '_' + IntToStr(Suffix);
end;

function UnknownInstrument(const What, Name: string): string;
begin
  Result := What + ': unknown instrument ' + SynthQuoted(Name) + SynthDidYouMean(Name, SynthInstrumentNames) +
    ' (instruments: ' + SynthJoinNames(SynthInstrumentNames) + ')';
end;

// ----- song operations (song.py) ---------------------------------------------------------------

function SynthAddTrackOps(Data: TJSONObject; const Score: TSynthScore; const InstrumentName: string;
  NameData: TJSONData; out OpLabel: string): TJSONArray;
var
  Instrument: TSynthInstrument;
  Taken: TStringArray;
  Name, Steps: string;
  Spec: TJSONObject;
begin
  Instrument := SynthFindInstrument(InstrumentName);
  if Instrument = nil then Refuse(UnknownInstrument('add track', InstrumentName));
  Taken := TrackNames(Data);
  if (NameData <> nil) and (NameData.JSONType <> jtNull) then
  begin
    if (NameData.JSONType <> jtString) or not SynthIsScoreName(NameData.AsString) or HasText(Taken, NameData.AsString) then
      Refuse('add track: ' + SynthPythonRepr(NameData) + ' is taken or not a name (lower-case letters, digits and _)');
    Name := NameData.AsString;
  end
  else Name := FreeName(InstrumentName, Taken);
  Spec := TJSONObject.Create(['instrument', InstrumentName]);
  Steps := SynthDefaultSteps(Instrument, Score.TimeBeats, Score.TimeUnit);
  if Steps = '' then Spec.Add('play', 'chords') else Spec.Add('steps', Steps);
  if (InstrumentName = 'riser') and (Length(Score.Sections) > 1) then
    Spec.Add('only', TJSONArray.Create([Score.Sections[High(Score.Sections)].Name]));
  Spec.Add('volume', csSynthNewTrackVolume);
  Result := TJSONArray.Create([SynthSetOp('tracks.' + Name, Spec)]);
  OpLabel := '+ track ' + Name + ' (' + InstrumentName + ')';
end;

function SynthDeleteTrackOps(Data: TJSONObject; const Name: string; out OpLabel: string): TJSONArray;
var
  Tracks: TJSONObject;
begin
  Tracks := TracksOf(Data);
  if (Tracks = nil) or (Tracks.Find(Name) = nil) then Refuse('delete track: no track ' + SynthQuoted(Name));
  if Tracks.Count = 1 then Refuse('delete track: a score needs at least one track');
  Result := TJSONArray.Create([PathOp('delete', 'tracks.' + Name)]);
  OpLabel := csMinusSign + ' track ' + Name;
end;

function SectionList(Data: TJSONObject; const What: string): TJSONArray;
begin
  if not (Data.Find('sections') is TJSONArray) then
    Refuse(What + ': this score gives its length as bars, not a list of sections; write "sections": [...] in the ' +
      'score first');
  Result := TJSONArray(Data.Find('sections'));
end;

function SectionIndex(Sections: TJSONArray; const Name, What: string): integer;
var
  ItemPos: integer;
  NameData: TJSONData;
begin
  for ItemPos := 0 to Sections.Count - 1 do
    if Sections.Items[ItemPos] is TJSONObject then
    begin
      NameData := TJSONObject(Sections.Items[ItemPos]).Find('name');
      if (NameData <> nil) and (NameData.JSONType = jtString) and (NameData.AsString = Name) then Exit(ItemPos);
    end;
  Refuse(What + ': no section ' + SynthQuoted(Name));
  Result := -1;
end;

function SynthAddSectionOps(Data: TJSONObject; After: integer; NameData: TJSONData; Bars: integer;
  out OpLabel: string): TJSONArray;
var
  Sections: TJSONArray;
  Taken, Listed: TStringArray;
  ItemPos, Index, TrackPos: integer;
  Name: string;
  Item, Before, Spec: TJSONObject;
  Tracks: TJSONObject;
begin
  Sections := SectionList(Data, 'add section');
  Taken := nil;
  for ItemPos := 0 to Sections.Count - 1 do
    if Sections.Items[ItemPos] is TJSONObject then
      AddText(Taken, MemberText(TJSONObject(Sections.Items[ItemPos]), 'name', 'None'));
  if (NameData <> nil) and (NameData.JSONType <> jtNull) then
  begin
    if (NameData.JSONType <> jtString) or not SynthIsScoreName(NameData.AsString) or HasText(Taken, NameData.AsString) then
      Refuse('add section: ' + SynthPythonRepr(NameData) + ' is taken or not a name (lower-case letters, digits and _)');
    Name := NameData.AsString;
  end
  else Name := FreeName('part', Taken);
  Index := Max(0, Min(Int64(After) + 1, Sections.Count));
  Item := TJSONObject.Create(['name', Name, 'bars', Bars]);
  Result := TJSONArray.Create;
  try
    Before := nil;
    if Index > 0 then
    begin
      if Sections.Items[Index - 1] is TJSONObject then Before := TJSONObject(Sections.Items[Index - 1]);
    end
    else if (Sections.Count > 0) and (Sections.Items[0] is TJSONObject) then Before := TJSONObject(Sections.Items[0]);
    if (Data.Find('progression') = nil) and (Before <> nil) and (Before.Find('progression') <> nil) then
    begin
      Item.Add('progression', Before.Find('progression').Clone);
      if Before.Find('chord_bars') <> nil then Item.Add('chord_bars', Before.Find('chord_bars').Clone);
    end;
    Result.Add(TJSONObject.Create(['op', 'insert', 'path', 'sections', 'index', Index, 'value', Item]));
    Item := nil;
    Tracks := TracksOf(Data);
    if Tracks <> nil then
      for TrackPos := 0 to Tracks.Count - 1 do
      begin
        // A track whose steps are all written per section has none for the new one: it rests there.
        if not (Tracks.Items[TrackPos] is TJSONObject) then Continue;
        Spec := TJSONObject(Tracks.Items[TrackPos]);
        if (Spec.Find('only') <> nil) or (Spec.Find('steps') <> nil) or
          ((Spec.Find('play') <> nil) and (Spec.Find('play').JSONType = jtString) and (Spec.Find('play').AsString = 'chords')) then
          Continue;
        NamesOf(Spec.Find('rest'), Listed);
        AddText(Listed, Name);
        Result.Add(SynthSetOp('tracks.' + Tracks.Names[TrackPos] + '.rest', NamesJSON(Listed)));
      end;
  except
    Item.Free;
    Result.Free;
    raise;
  end;
  OpLabel := '+ section ' + Name + ' (' + IntToStr(Bars) + ' bars)';
end;

function SynthRemoveSectionOps(Data: TJSONObject; const Name: string; out OpLabel: string): TJSONArray;
var
  Sections: TJSONArray;
  Index, TrackPos, FieldPos, NamePos: integer;
  Tracks, Spec, Changes: TJSONObject;
  Gone, Listed, Left: TStringArray;
  Field, Path, Also: string;
begin
  Sections := SectionList(Data, 'remove section');
  Index := SectionIndex(Sections, Name, 'remove section');
  if Sections.Count = 1 then Refuse('remove section: a score needs at least one section');
  Tracks := TracksOf(Data);
  Gone := nil;
  if Tracks <> nil then
    for TrackPos := 0 to Tracks.Count - 1 do
      if (Tracks.Items[TrackPos] is TJSONObject) and NamesOf(TJSONObject(Tracks.Items[TrackPos]).Find('only'), Listed) and
        (Length(Listed) = 1) and (Listed[0] = Name) then
        AddText(Gone, Tracks.Names[TrackPos]);
  if (Tracks = nil) or (Length(Gone) = Tracks.Count) then
    Refuse('remove section: every track plays only in ' + SynthQuoted(Name));
  Result := TJSONArray.Create([PathOp('delete', 'sections[' + IntToStr(Index) + ']')]);
  for NamePos := 0 to High(Gone) do Result.Add(PathOp('delete', 'tracks.' + Gone[NamePos]));
  for TrackPos := 0 to Tracks.Count - 1 do
  begin
    if not (Tracks.Items[TrackPos] is TJSONObject) or HasText(Gone, Tracks.Names[TrackPos]) then Continue;
    Spec := TJSONObject(Tracks.Items[TrackPos]);
    for FieldPos := 0 to 1 do
    begin
      if FieldPos = 0 then Field := 'only' else Field := 'rest';
      if not NamesOf(Spec.Find(Field), Listed) or not HasText(Listed, Name) then Continue;
      Left := nil;
      for NamePos := 0 to High(Listed) do
        if Listed[NamePos] <> Name then AddText(Left, Listed[NamePos]);
      Path := 'tracks.' + Tracks.Names[TrackPos] + '.' + Field;
      if Length(Left) = 0 then Result.Add(PathOp('delete', Path)) else Result.Add(SynthSetOp(Path, NamesJSON(Left)));
    end;
    if (Spec.Find('sections') is TJSONObject) and (TJSONObject(Spec.Find('sections')).Find(Name) <> nil) then
    begin
      Changes := TJSONObject(Spec.Find('sections'));
      Path := 'tracks.' + Tracks.Names[TrackPos] + '.sections';
      if Changes.Count > 1 then Result.Add(PathOp('delete', Path + '.' + Name)) else Result.Add(PathOp('delete', Path));
    end;
  end;
  Also := '';
  if Length(Gone) = 1 then Also := ' (and track ' + Gone[0] + ', which played only there)'
  else if Length(Gone) > 1 then Also := ' (and tracks ' + SynthJoinNames(Gone) + ', which played only there)';
  OpLabel := csMinusSign + ' section ' + Name + Also;
end;

function SynthRenameSectionOps(Data: TJSONObject; const Name: string; ToData: TJSONData;
  out OpLabel: string): TJSONArray;
var
  Sections: TJSONArray;
  Index, ItemPos, TrackPos, FieldPos, NamePos: integer;
  NewName, Field: string;
  NameData, Value: TJSONData;
  Tracks, Spec: TJSONObject;
  Listed: TStringArray;
begin
  Sections := SectionList(Data, 'rename section');
  Index := SectionIndex(Sections, Name, 'rename section');
  if (ToData = nil) or (ToData.JSONType <> jtString) or not SynthIsScoreName(ToData.AsString) then
    Refuse('rename section: ' + SynthPythonRepr(ToData) +
      ' is not a name: lower-case letters, digits and _ (e.g. intro, lift_2)');
  NewName := ToData.AsString;
  OpLabel := '';
  if NewName = Name then Exit(TJSONArray.Create);
  for ItemPos := 0 to Sections.Count - 1 do
    if Sections.Items[ItemPos] is TJSONObject then
    begin
      NameData := TJSONObject(Sections.Items[ItemPos]).Find('name');
      if (NameData <> nil) and (NameData.JSONType = jtString) and (NameData.AsString = NewName) then
        Refuse('rename section: there is already a section ' + SynthQuoted(NewName));
    end;
  Result := TJSONArray.Create([SynthSetOp('sections[' + IntToStr(Index) + '].name', TJSONString.Create(NewName))]);
  Tracks := TracksOf(Data);
  if Tracks <> nil then
    for TrackPos := 0 to Tracks.Count - 1 do
    begin
      if not (Tracks.Items[TrackPos] is TJSONObject) then Continue;
      Spec := TJSONObject(Tracks.Items[TrackPos]);
      for FieldPos := 0 to 1 do
      begin
        if FieldPos = 0 then Field := 'only' else Field := 'rest';
        Value := Spec.Find(Field);
        if not NamesOf(Value, Listed) or not HasText(Listed, Name) then Continue;
        for NamePos := 0 to High(Listed) do
          if Listed[NamePos] = Name then Listed[NamePos] := NewName;
        if Value.JSONType = jtString then
          Result.Add(SynthSetOp('tracks.' + Tracks.Names[TrackPos] + '.' + Field, TJSONString.Create(Listed[0])))
        else Result.Add(SynthSetOp('tracks.' + Tracks.Names[TrackPos] + '.' + Field, NamesJSON(Listed)));
      end;
      if (Spec.Find('sections') is TJSONObject) and (TJSONObject(Spec.Find('sections')).Find(Name) <> nil) then
        Result.Add(TJSONObject.Create(['op', 'rename', 'path', 'tracks.' + Tracks.Names[TrackPos] + '.sections.' + Name,
          'to', NewName]));
    end;
  OpLabel := 'section ' + Name + ' ' + csArrow + ' ' + NewName;
end;

// ----- inspector operations (inspector.py) -----------------------------------------------------

function TrackSpec(Data: TJSONObject; const Track, What: string): TJSONObject;
var
  Tracks: TJSONObject;
begin
  Tracks := TracksOf(Data);
  if (Tracks = nil) or not (Tracks.Find(Track) is TJSONObject) then Refuse(What + ': no track ' + SynthQuoted(Track));
  Result := TJSONObject(Tracks.Find(Track));
end;

// The track's per-section changes that are objects (inspector.py _overrides).
function Overrides(Spec: TJSONObject; out Names: TStringArray): boolean;
var
  Changes: TJSONObject;
  ItemPos: integer;
begin
  Names := nil;
  Result := Spec.Find('sections') is TJSONObject;
  if not Result then Exit;
  Changes := TJSONObject(Spec.Find('sections'));
  for ItemPos := 0 to Changes.Count - 1 do
    if Changes.Items[ItemPos] is TJSONObject then AddText(Names, Changes.Names[ItemPos]);
end;

function OverrideOf(Spec: TJSONObject; const Section: string): TJSONObject;
begin
  Result := TJSONObject(TJSONObject(Spec.Find('sections')).Find(Section));
end;

// Whether a steps value names pitches (degrees, notes, chords): a drum cannot play it.
function IsPitched(Steps: TJSONData): boolean;
var
  Text: string;
  ItemPos: integer;
begin
  Result := False;
  if Steps = nil then Exit;
  if Steps.JSONType = jtString then Text := SynthJSONBytes(Steps.AsString)
  else if Steps.JSONType = jtArray then
  begin
    Text := '';
    for ItemPos := 0 to Steps.Count - 1 do
    begin
      if Steps.Items[ItemPos].JSONType <> jtString then Exit;
      if ItemPos > 0 then Text := Text + ' | ';
      Text := Text + SynthJSONBytes(Steps.Items[ItemPos].AsString);
    end;
  end
  else Exit;
  try
    Result := SynthPatternPitched(SynthParseSteps(Text, True, True));
  except
    on ESynthNotation do Result := False;
  end;
end;

function SynthChangeInstrumentOps(Data: TJSONObject; const Score: TSynthScore; const Track, Name: string;
  out OpLabel: string; out Notes: TStringArray): TJSONArray;
var
  Spec, Part, Settings: TJSONObject;
  NewInstrument, OldInstrument: TSynthInstrument;
  Base, Where, Key, Steps: string;
  Places, Kept, Dropped, Sections: TStringArray;
  PlacePos, SettingPos, KeyPos, SectionPos: integer;
  Value: TJSONData;
  SettingLow, SettingHigh, Inside: Double;
  KeyName: string;

  function PartAt(PlacePos: integer): TJSONObject;
  begin
    if PlacePos = 0 then Result := Spec else Result := OverrideOf(Spec, Sections[PlacePos - 1]);
  end;

begin
  Notes := nil;
  OpLabel := '';
  Spec := TrackSpec(Data, Track, 'change instrument');
  NewInstrument := SynthFindInstrument(Name);
  if NewInstrument = nil then Refuse(UnknownInstrument('change instrument', Name));
  OldInstrument := SynthFindInstrument(MemberText(Spec, 'instrument', 'None'));
  if (OldInstrument = nil) or (OldInstrument = NewInstrument) then Exit(TJSONArray.Create);
  Base := 'tracks.' + Track;
  Result := TJSONArray.Create([SynthSetOp(Base + '.instrument', TJSONString.Create(NewInstrument.Name))]);
  Kept := nil;
  Dropped := nil;
  Overrides(Spec, Sections);
  Places := nil;
  AddText(Places, Base);
  for SectionPos := 0 to High(Sections) do AddText(Places, Base + '.sections.' + Sections[SectionPos]);
  for PlacePos := 0 to High(Places) do
  begin
    Part := PartAt(PlacePos);
    Where := Places[PlacePos];
    if not (Part.Find('settings') is TJSONObject) then Continue;
    Settings := TJSONObject(Part.Find('settings'));
    for KeyPos := 0 to Settings.Count - 1 do
    begin
      KeyName := SynthJSONBytes(Settings.Names[KeyPos]);
      Value := Settings.Items[KeyPos];
      SettingPos := NewInstrument.SettingIndex(KeyName);
      if SettingPos < 0 then
      begin
        AddText(Dropped, KeyName);
        Result.Add(PathOp('unset', Where + '.settings.' + KeyName));
        Continue;
      end;
      SettingLow := NewInstrument.Settings[SettingPos].Low;
      SettingHigh := NewInstrument.Settings[SettingPos].High;
      if (Value is TJSONNumber) and not ((SettingLow <= Value.AsFloat) and (Value.AsFloat <= SettingHigh)) then
      begin
        Inside := Min(Max(Value.AsFloat, SettingLow), SettingHigh);
        Result.Add(SynthSetOp(Where + '.settings.' + KeyName, SynthNumberJSON(Inside)));
        AddText(Notes, KeyName + ' ' + SynthShortText(Value.AsFloat) + ' ' + csArrow + ' ' + SynthShortText(Inside) + ' (' +
          NewInstrument.Name + '''s range is ' + SynthShortText(SettingLow) + ' to ' + SynthShortText(SettingHigh) + ')');
      end
      else AddText(Kept, KeyName);
    end;
  end;
  if Length(Kept) > 0 then Insert('keeps ' + SynthJoinNames(Unique(Kept)), Notes, 0);
  if Length(Dropped) > 0 then
    AddText(Notes, 'drops ' + SynthJoinNames(Unique(Dropped)) + ' (' + NewInstrument.Name + ' has no such setting)');
  if NewInstrument.Kind = sikDrum then
  begin
    for PlacePos := 0 to High(Places) do
      for KeyPos := 0 to 1 do
      begin
        if KeyPos = 0 then Key := 'octave' else Key := 'transpose';
        if PartAt(PlacePos).Find(Key) = nil then Continue;
        Result.Add(PathOp('unset', Places[PlacePos] + '.' + Key));
        AddText(Notes, 'drops ' + Key + ' (' + NewInstrument.Name + ' has no pitch)');
      end;
  end
  else if OldInstrument.Kind = sikDrum then
    AddText(Notes, 'x hits play the chord''s bass note; plays in octave ' + IntToStr(NewInstrument.Octave) +
      ' unless octave is set')
  else if (Spec.Find('octave') = nil) and (OldInstrument.Octave <> NewInstrument.Octave) then
    AddText(Notes, 'plays in octave ' + IntToStr(NewInstrument.Octave) + ' (' + NewInstrument.Name + '''s own; ' +
      OldInstrument.Name + ' played in ' + IntToStr(OldInstrument.Octave) + ')');
  if (Spec.Find('play') <> nil) and (Spec.Find('play').JSONType = jtString) and (Spec.Find('play').AsString = 'chords') and
    (NewInstrument.Kind <> sikPad) then
  begin
    Steps := SynthDefaultSteps(NewInstrument, Score.TimeBeats, Score.TimeUnit);
    if Steps = '' then Steps := '*';
    Result.Add(PathOp('unset', Base + '.play'));
    Result.Add(SynthSetOp(Base + '.steps', TJSONString.Create(Steps)));
    AddText(Notes, NewInstrument.Name + ' cannot hold chords: plays a first pattern instead ("' + Steps + '")');
  end
  else if (NewInstrument.Kind = sikDrum) and (Spec.Find('steps') <> nil) and IsPitched(Spec.Find('steps')) then
  begin
    Steps := SynthDefaultSteps(NewInstrument, Score.TimeBeats, Score.TimeUnit);
    if Steps = '' then Steps := 'x';
    Result.Add(SynthSetOp(Base + '.steps', TJSONString.Create(Steps)));
    if Spec.Find('accent') <> nil then Result.Add(PathOp('unset', Base + '.accent'));
    AddText(Notes, 'the steps had notes and ' + NewInstrument.Name + ' has no pitch: a first ' + NewInstrument.Name +
      ' pattern instead ("' + Steps + '")');
  end;
  if NewInstrument.Kind = sikDrum then
    for SectionPos := 0 to High(Sections) do
      if (OverrideOf(Spec, Sections[SectionPos]).Find('steps') <> nil) and
        IsPitched(OverrideOf(Spec, Sections[SectionPos]).Find('steps')) then
      begin
        Result.Add(PathOp('unset', Base + '.sections.' + Sections[SectionPos] + '.steps'));
        AddText(Notes, 'drops the notes ' + Sections[SectionPos] + ' played (no pitch)');
      end;
  OpLabel := Track + ': ' + OldInstrument.Name + ' ' + csArrow + ' ' + NewInstrument.Name;
  Notes := Unique(Notes);
end;

function SynthPlayModeOps(Data: TJSONObject; const Score: TSynthScore; const Track, Mode: string;
  out OpLabel: string; out Notes: TStringArray): TJSONArray;
var
  Spec: TJSONObject;
  Instrument: TSynthInstrument;
  Base, Steps, Key: string;
  IsChordsNow: boolean;
  Sections: TStringArray;
  SectionPos, KeyPos, BeatPos: integer;
  Change: TJSONObject;
begin
  Notes := nil;
  OpLabel := '';
  Spec := TrackSpec(Data, Track, 'play mode');
  Instrument := SynthFindInstrument(MemberText(Spec, 'instrument', 'None'));
  Base := 'tracks.' + Track;
  if (Mode <> 'chords') and (Mode <> 'steps') then Refuse('play mode: ''chords'' or ''steps'', got ' + SynthTextRepr(Mode));
  IsChordsNow := (Spec.Find('play') <> nil) and (Spec.Find('play').JSONType = jtString) and
    (Spec.Find('play').AsString = 'chords');
  if (Mode = 'chords') = IsChordsNow then Exit(TJSONArray.Create);
  if Mode = 'chords' then
  begin
    if (Instrument = nil) or (Instrument.Kind <> sikPad) then
      Refuse('play mode: ' + MemberText(Spec, 'instrument', 'None') + ' cannot hold chords (' +
        SynthJoinNames(SynthPadNames) + ' can)');
    Result := TJSONArray.Create;
    for KeyPos := 0 to 1 do
    begin
      if KeyPos = 0 then Key := 'steps' else Key := 'accent';
      if Spec.Find(Key) <> nil then Result.Add(PathOp('unset', Base + '.' + Key));
    end;
    if Spec.Find('steps') <> nil then
      AddText(Notes, 'holds the progression''s chords, cross-faded (the steps are dropped; the version before keeps them)');
    Overrides(Spec, Sections);
    for SectionPos := 0 to High(Sections) do
    begin
      Change := OverrideOf(Spec, Sections[SectionPos]);
      if (Change.Find('steps') = nil) and (Change.Find('accent') = nil) then Continue;
      for KeyPos := 0 to 1 do
      begin
        if KeyPos = 0 then Key := 'steps' else Key := 'accent';
        if Change.Find(Key) <> nil then Result.Add(PathOp('unset', Base + '.sections.' + Sections[SectionPos] + '.' + Key));
      end;
      AddText(Notes, 'drops the steps ' + Sections[SectionPos] + ' played');
    end;
    Result.Add(SynthSetOp(Base + '.play', TJSONString.Create('chords')));
    OpLabel := Track + ': holds the chords';
    Exit;
  end;
  if Score.TimeUnit = 4 then
  begin
    Steps := '*';
    for BeatPos := 2 to Score.TimeBeats do Steps := Steps + ' -';
  end
  else Steps := '*';
  Result := TJSONArray.Create([PathOp('unset', Base + '.play'), SynthSetOp(Base + '.steps', TJSONString.Create(Steps))]);
  OpLabel := Track + ': plays steps';
  AddText(Notes, 'plays the chord on each bar''s first beat, held ("' + Steps + '"); edit the steps to change it');
end;

function SynthSectionPlaysOps(Data: TJSONObject; const Track, Section: string; Plays: boolean;
  out OpLabel: string; out Notes: TStringArray): TJSONArray;
var
  Spec: TJSONObject;
  Raw: TJSONData;
  Names, Silent, Listed, Playing, Resting: TStringArray;
  ItemPos: integer;
  Base, Close: string;
begin
  Notes := nil;
  OpLabel := '';
  Spec := TrackSpec(Data, Track, 'plays in');
  Raw := Data.Find('sections');
  Names := nil;
  if (Raw <> nil) and (Raw.JSONType = jtArray) then
  begin
    for ItemPos := 0 to Raw.Count - 1 do
      if Raw.Items[ItemPos] is TJSONObject then AddText(Names, MemberText(TJSONObject(Raw.Items[ItemPos]), 'name', 'None'));
  end
  else AddText(Names, 'main');
  if not HasText(Names, Section) then
  begin
    Close := SynthClosestName(Section, Names);
    if Close <> '' then Close := '; did you mean ' + SynthTextRepr(Close) + '?';
    Refuse('plays in: no section ' + SynthQuoted(Section) + Close + ' (sections: ' + SynthJoinNames(Names) + ')');
  end;
  NamesOf(Spec.Find('rest'), Silent);
  if Spec.Find('only') <> nil then
  begin
    NamesOf(Spec.Find('only'), Listed);
    Silent := nil;
    for ItemPos := 0 to High(Names) do
      if not HasText(Listed, Names[ItemPos]) then AddText(Silent, Names[ItemPos]);
  end;
  if (not HasText(Silent, Section)) = Plays then Exit(TJSONArray.Create);
  if Plays then
  begin
    Listed := nil;
    for ItemPos := 0 to High(Silent) do
      if Silent[ItemPos] <> Section then AddText(Listed, Silent[ItemPos]);
    Silent := Listed;
  end
  else AddText(Silent, Section);
  Silent := Unique(Silent);
  // As sets: the silent sections that are sections of the score.
  Playing := nil;
  Resting := nil;
  for ItemPos := 0 to High(Names) do
    if HasText(Silent, Names[ItemPos]) then AddText(Resting, Names[ItemPos]) else AddText(Playing, Names[ItemPos]);
  if Length(Silent) = Length(Names) then
    Refuse('plays in: ' + Track + ' would play nowhere; delete the track instead');
  Base := 'tracks.' + Track;
  Result := TJSONArray.Create;
  if Spec.Find('only') <> nil then
  begin
    if Length(Playing) = Length(Names) then Result.Add(PathOp('unset', Base + '.only'))
    else Result.Add(SynthSetOp(Base + '.only', NamesJSON(Playing)));
  end
  else if Length(Resting) > 0 then Result.Add(SynthSetOp(Base + '.rest', NamesJSON(Resting)))
  else Result.Add(PathOp('unset', Base + '.rest'));
  if not Plays and (Spec.Find('sections') is TJSONObject) and (TJSONObject(Spec.Find('sections')).Find(Section) <> nil) then
  begin
    Result.Add(PathOp('unset', Base + '.sections.' + Section));
    AddText(Notes, 'drops its changes for ' + Section + ' (a rest plays nothing)');
  end;
  if Plays then OpLabel := Track + ': plays in ' + Section else OpLabel := Track + ': rests in ' + Section;
end;

// ----- applying edits (app.py _apply_ops) ------------------------------------------------------

function IsSongOp(const Kind: string): boolean;
var
  OpPos: integer;
begin
  Result := False;
  for OpPos := 0 to High(csSynthSongOps) do
    if csSynthSongOps[OpPos] = Kind then Exit(True);
end;

// app.py _op_label: "path value" for a set (the value as one line of JSON, at most 40 characters), else "op path".
function PathOpLabel(Op: TJSONObject): string;
var
  Text: string;
  Written: TJSONData;
begin
  if MemberText(Op, 'op', 'None') = 'set' then
  begin
    if Op.Find('value') = nil then Text := 'null'
    else
    begin
      Written := WrittenValue(Op.Find('value'));
      try
        Text := SynthCompactJSONText(Written);
      finally
        Written.Free;
      end;
    end;
    if SynthCharIndex(Text, Length(Text) + 1) - 1 > 40 then Text := SynthFirstChars(Text, 39) + csEllipsis;
    Result := MemberText(Op, 'path', 'None') + ' ' + Text;
  end
  else Result := MemberText(Op, 'op', 'None') + ' ' + MemberText(Op, 'path', 'None');
end;

function ParseEditedScore(const ScoreText: string): TJSONObject;
var
  Data: TJSONData;
begin
  try
    Data := SynthParseScoreJSON(ScoreText);
  except
    on E: ESynthScoreProblems do
    begin
      Refuse('edit: the score is not valid JSON (' + E.Problems[0] + ')');
      Data := nil;
    end;
  end;
  if (Data = nil) or (Data.JSONType <> jtObject) then
  begin
    Data.Free;
    Refuse('edit: the score is not an object of settings');
  end;
  Result := TJSONObject(Data);
end;

function SynthApplyEdits(const ScoreText: string; Ops: TJSONArray): TSynthEditResult;
var
  Data: TJSONObject;
  OpPos, ValuePos: integer;
  Op: TJSONData;
  OpObject: TJSONObject;
  Kind, OpLabel, Place, Sentence: string;
  Values: TJSONArray;
  MoreNotes: TStringArray;
  Score: TSynthScore;
  After, Bars: TJSONData;
  AfterIndex, BarCount: Int64;
  IsScoreRead: boolean;
begin
  Result := Default(TSynthEditResult);
  if Ops.Count > csSynthMaxEditOps then
    Refuse('edit: at most ' + IntToStr(csSynthMaxEditOps) + ' edits at once, got ' + IntToStr(Ops.Count));
  Data := ParseEditedScore(ScoreText);
  IsScoreRead := False;
  try
    for OpPos := 0 to Ops.Count - 1 do
    begin
      Op := Ops.Items[OpPos];
      Kind := '';
      if (Op.JSONType = jtObject) and (TJSONObject(Op).Find('op') is TJSONString) then
        Kind := TJSONObject(Op).Find('op').AsString;
      if not IsSongOp(Kind) then
      begin
        SynthApplyPathOp(Data, Op);
        AddText(Result.Labels, PathOpLabel(TJSONObject(Op)));
        IsScoreRead := False;
        Continue;
      end;
      OpObject := TJSONObject(Op);
      // Read again only when an op has changed the data since the last read.
      if not IsScoreRead then
      try
        Score := SynthReadScoreData(Data);
        IsScoreRead := True;
      except
        on E: ESynthScoreProblems do
        begin
          Place := '';
          if Length(E.Places) > 0 then Place := E.Places[0];
          Sentence := E.Problems[0];
          if Copy(Sentence, 1, Length(Place) + 2) = Place + ': ' then Delete(Sentence, 1, Length(Place) + 2);
          Refuse(Kind + ': the score has problems to fix first (' + Place + ': ' + Sentence + ')');
        end;
      end;
      MoreNotes := nil;
      if Kind = 'change_instrument' then
        Values := SynthChangeInstrumentOps(Data, Score, MemberText(OpObject, 'track', ''),
          MemberText(OpObject, 'instrument', ''), OpLabel, MoreNotes)
      else if Kind = 'play_mode' then
        Values := SynthPlayModeOps(Data, Score, MemberText(OpObject, 'track', ''), MemberText(OpObject, 'mode', ''),
          OpLabel, MoreNotes)
      else if Kind = 'section_plays' then
        Values := SynthSectionPlaysOps(Data, MemberText(OpObject, 'track', ''), MemberText(OpObject, 'section', ''),
          PythonTruth(OpObject.Find('plays')), OpLabel, MoreNotes)
      else if Kind = 'add_track' then
        Values := SynthAddTrackOps(Data, Score, MemberText(OpObject, 'instrument', ''), OpObject.Find('name'), OpLabel)
      else if Kind = 'delete_track' then
        Values := SynthDeleteTrackOps(Data, MemberText(OpObject, 'name', 'None'), OpLabel)
      else if Kind = 'add_section' then
      begin
        After := OpObject.Find('after');
        Bars := OpObject.Find('bars');
        BarCount := 4;
        if (Bars <> nil) and (not WholeArgument(Bars, BarCount) or (BarCount < 1) or (BarCount > 64)) then
          Refuse('add section: bars is a whole number from 1 to 64');
        // Not an int: at the end; any int is clamped to the list as Python's min and max do.
        if WholeArgument(After, AfterIndex) then AfterIndex := EnsureRange(AfterIndex, -1, csSynthSectionAtEnd)
        else AfterIndex := csSynthSectionAtEnd;
        Values := SynthAddSectionOps(Data, Integer(AfterIndex), OpObject.Find('name'), Integer(BarCount), OpLabel);
      end
      else if Kind = 'remove_section' then
        Values := SynthRemoveSectionOps(Data, MemberText(OpObject, 'name', 'None'), OpLabel)
      else
        Values := SynthRenameSectionOps(Data, MemberText(OpObject, 'name', 'None'), OpObject.Find('to'), OpLabel);
      try
        for ValuePos := 0 to Values.Count - 1 do SynthApplyPathOp(Data, Values.Items[ValuePos]);
        if Values.Count > 0 then IsScoreRead := False;
      finally
        Values.Free;
      end;
      for ValuePos := 0 to High(MoreNotes) do AddText(Result.Notes, MoreNotes[ValuePos]);
      if OpLabel <> '' then AddText(Result.Labels, OpLabel);
    end;
    Result.Text := SynthScoreJSONText(Data) + #10;
  finally
    Data.Free;
  end;
end;

function SynthSameScoreJSON(const TextA, TextB: string): boolean;
var
  DataA, DataB: TJSONData;
begin
  DataA := nil;
  DataB := nil;
  try
    try
      DataA := SynthParseScoreJSON(TextA);
      DataB := SynthParseScoreJSON(TextB);
    except
      on ESynthScoreProblems do Exit(TextA = TextB);
    end;
    if (DataA = nil) or (DataB = nil) then Exit((DataA = nil) and (DataB = nil));
    Result := SynthScoreJSONText(DataA) = SynthScoreJSONText(DataB);
  finally
    DataA.Free;
    DataB.Free;
  end;
end;

function SynthEditLabel(const Given: string; const Labels: TStringArray): string;
begin
  Result := Given;
  if Result = '' then Result := SynthJoinNames(Labels, '; ');
  if Result = '' then Result := 'an edit';
  Result := SynthFirstChars(Result, csSynthEditLabelChars);
end;

end.
