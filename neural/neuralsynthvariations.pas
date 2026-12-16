(*
neuralsynthvariations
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

// Variations of a Synth score (studio_app/variations.py, its operators and the choice of
// four): siblings of a version, each a different, musically sensible kind of change
// (harmony, pattern, mix, energy) made by fixed path operations on the score; the same
// score and shuffle counter always give the same ones (no random numbers). Tempo and key
// are never changed. Batches, rendering, checking and keeping are not here.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthvariations;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}
{$MINFPCONSTPREC 64}

interface

uses
  Classes, SysUtils, Math, fpjson,
  neuralsynththeory, neuralsynthpatterns, neuralsynthinstruments, neuralsynthscore, neuralsynthedit,
  neuralsynthcatalogue, neuralsynthstems;

const
  // The kinds of change, in the order a batch shows them (variations.py KINDS).
  csSynthVariationKinds: array[0..3] of string = ('harmony', 'pattern', 'mix', 'energy');
  // Candidates per batch (LETTERS) and the largest shuffle counter (MAX_SHUFFLE).
  csSynthVariationCount = 4;
  csSynthMaxShuffle = 999;
  // The original's refusal when a score gives no variation (VariationBatches.start).
  csSynthNothingToVary = 'variations: nothing to vary in this score (no chords, figures, pads or sections to change)';

type
  // A refused request for variations; the message is the original's sentence.
  // Coded by Claude (AI).
  ESynthVariationRefused = class(Exception);

  { One candidate: its Kind, the operator's Name, LabelText in words, the path
    operations that make it (OpsJSON, a JSON list) and the score they give (Text). }
  // Coded by Claude (AI).
  TSynthVariation = record
    Kind, Name, LabelText, OpsJSON, Text: string;
  end;
  TSynthVariations = array of TSynthVariation;

// Whether Kind is one of csSynthVariationKinds.
function SynthIsVariationKind(const Kind: string): boolean;
{ Count variations of ScoreText (make_variations): one of each kind that changes something
  (First's kind first, for "more like this"), turned by Shuffle (0 to 999). }
function SynthMakeVariations(const ScoreText: string; Shuffle: integer; const First: string = '';
  Count: integer = csSynthVariationCount): TSynthVariations;
// Every valid candidate of Kind for ScoreText, turned by Shuffle (_candidates).
function SynthVariationCandidates(const ScoreText, Kind: string; Shuffle: integer): TSynthVariations;

implementation

const
  csArrow = #$E2#$86#$92;
  csMinusSign = #$E2#$88#$92;
  csEllipsis = #$E2#$80#$A6;
  csEnDash = #$E2#$80#$93;
  // Variants each operator may offer (v 0, 1, 2).
  csVariants = 3;
  csFxDrums: array[0..2] of string = ('riser', 'boom', 'static');
  csHatDrums: array[0..2] of string = ('hat', 'open_hat', 'tick');
  csBassInstruments: array[0..2] of string = ('synth_bass', 'sub', 'analog_bass');
  csPeakNames: array[0..5] of string = ('lift', 'drop', 'release', 'chorus', 'peak', 'climax');
  // Chord substitutes in the same key: a numeral and a chord sharing two of its tones.
  csMinorSubstitutes: array[0..5, 0..1] of string = (('VI', 'iv'), ('iv', 'VI'), ('VII', 'v'), ('v', 'VII'),
    ('III', 'v'), ('i', 'VI'));
  csMajorSubstitutes: array[0..5, 0..1] of string = (('IV', 'ii'), ('ii', 'IV'), ('V', 'iii'), ('iii', 'V'),
    ('vi', 'IV'), ('I', 'vi'));
  // Degree swaps tried on a figure, in order: the two tokens swapped and the words.
  csDegreeSwaps: array[0..3, 0..2] of string = (('3', '5', '3rds and 5ths swapped'),
    ('5', '8', '5ths and octaves swapped'), ('v2', 'v3', 'voicing notes 2 and 3 swapped'),
    ('1', '8', 'roots and octaves swapped'));
  csAccents: array[0..4] of string = ('3+3+2', '4+4+2+3+3', '3+3+3+3+4', '2+2+3+3+2+2+2', '4');
  csRomanNumerals: array[0..13] of string = ('VII', 'VI', 'V', 'IV', 'III', 'II', 'I',
    'vii', 'vi', 'v', 'iv', 'iii', 'ii', 'i');

type
  { The score being varied: its text, parsed JSON (owned) and the checked score. }
  // Coded by Claude (AI).
  TVariationPiece = record
    Text: string;
    Data: TJSONObject;
    Score: TSynthScore;
  end;

  { What an operator offers: Ops nil when it has nothing for this score. }
  // Coded by Claude (AI).
  TVariationFound = record
    Name, LabelText: string;
    Ops: TJSONArray;
  end;

  // The operators by kind, in the order a batch tries them (OPERATORS).
  TVariationOperator = (voRevoice, voSubstitute, voInvert, voReseed, voRotate, voReaccent, voSwapDegrees, voHatTouch,
    voTone, voBalance, voSparserIntro, voStrongerLift, voBuildIn, voBreathe);
  TVariationOperators = array of TVariationOperator;

  { A cell of a steps text: bytes StartPos up to EndPos (excluded). }
  // Coded by Claude (AI).
  TStepCell = record
    StartPos, EndPos: integer;
  end;
  TStepCellBar = array of TStepCell;
  TStepCellBars = array of TStepCellBar;

  TStepsChangeKind = (sckRotate, sckSwap, sckGhost, sckThin);

  { A Roman numeral in a progression written as text: the path of its text (Where), the
    text, its list index (-1 for a text), the token's bytes and the numeral's parts. }
  // Coded by Claude (AI).
  TNumeralSpot = record
    Where, Text, Token, Accidental, Numeral, Rest: string;
    ListIndex, TokenStart, TokenEnd: integer;
  end;
  TNumeralSpots = array of TNumeralSpot;

// ----- small helpers -------------------------------------------------------------------------

{ A fault of the program or the machine, raised again by every handler here. Any other exception
  means "this offers nothing"; the original catches only VidgenError and lets the rest end the request. }
function IsFault(E: Exception): boolean;
begin
  Result := (E is EAccessViolation) or (E is EOutOfMemory) or (E is EInvalidPointer);
end;

function IsIn(const Text: string; const Items: array of string): boolean;
var
  ItemPos: integer;
begin
  Result := False;
  for ItemPos := 0 to High(Items) do
    if Items[ItemPos] = Text then Exit(True);
end;

procedure AddText(var Items: TStringArray; const Text: string);
begin
  SetLength(Items, Length(Items) + 1);
  Items[High(Items)] := Text;
end;

function NoneFound: TVariationFound;
begin
  Result := Default(TVariationFound);
end;

function Found(const Name, LabelText: string; Ops: TJSONArray): TVariationFound;
begin
  Result.Name := Name;
  Result.LabelText := LabelText;
  Result.Ops := Ops;
end;

// _number: an int or float (not a bool) as a Double.
function NumberOf(Data: TJSONData; out Value: Double): boolean;
begin
  Value := 0;
  Result := (Data <> nil) and (Data.JSONType = jtNumber);
  if Result then Value := Data.AsFloat;
end;

function ObjectMember(Data: TJSONData; const Name: string): TJSONData;
begin
  Result := nil;
  if Data is TJSONObject then Result := TJSONObject(Data).Find(Name);
end;

// _db: "+1.5 dB", "−2 dB".
function DbText(Delta: Double): string;
begin
  Result := SynthFixedText(Delta, 1);
  if not SynthIsNegative(Delta) then Result := '+' + Result;
  while (Length(Result) > 0) and (Result[Length(Result)] = '0') do Delete(Result, Length(Result), 1);
  while (Length(Result) > 0) and (Result[Length(Result)] = '.') do Delete(Result, Length(Result), 1);
  Result := StringReplace(Result, '-', csMinusSign, [rfReplaceAll]) + ' dB';
end;

// _round_hz: to 10 Hz below 1000 Hz, else to 50 Hz (half to even, as Python's round).
function RoundHz(Value: Double): Double;
var
  Step: Double;
begin
  if Value < 1000 then Step := 10 else Step := 50;
  Result := Round(Value / Step) * Step;
end;

function Clamp(Value, Lowest, Highest: Double): Double;
begin
  Result := Max(Lowest, Min(Highest, Value));
end;

// Python's round(Value, Digits) as a float (a whole result keeps its '.0').
function RoundedFloatJSON(Value: Double; Digits: integer): TJSONData;
begin
  Result := TJSONFloatNumber.Create(StrToFloat(SynthFixedText(Value, Digits), SynthFormatSettings));
end;

// Python's round(Value, Digits) as a Double.
function RoundedValue(Value: Double; Digits: integer): Double;
begin
  Result := StrToFloat(SynthFixedText(Value, Digits), SynthFormatSettings);
end;

// _names: the first three and "and N more".
function NamesText(const Names: TStringArray): string;
var
  Shown: TStringArray;
begin
  Shown := Copy(Names, 0, 3);
  Result := SynthJoinNames(Shown);
  if Length(Names) > 3 then Result := Result + ' and ' + IntToStr(Length(Names) - 3) + ' more';
end;

function VerbOf(const Names: TStringArray; const One, Many: string): string;
begin
  if Length(Names) = 1 then Result := One else Result := Many;
end;

function TrackSpecOf(const Piece: TVariationPiece; const Name: string): TJSONObject;
var
  Raw: TJSONData;
begin
  Result := nil;
  Raw := ObjectMember(ObjectMember(Piece.Data, 'tracks'), Name);
  if Raw is TJSONObject then Result := TJSONObject(Raw);
end;

function PlainVolumeOf(const Piece: TVariationPiece; const Name: string; out VolumeDb: Double): boolean;
begin
  Result := SynthPlainVolume(TrackSpecOf(Piece, Name), VolumeDb);
end;

function IsMinor(const Piece: TVariationPiece): boolean;
begin
  Result := Piece.Score.Key.Mode in [smMinor, smDorian, smPhrygian];
end;

function PlaysIn(const Track: TSynthTrack; SectionIndex: integer): boolean;
begin
  Result := SynthPartPos(Track, SectionIndex) >= 0;
end;

function IsBeatDrum(const Track: TSynthTrack): boolean;
begin
  Result := (Track.Instrument.Kind = sikDrum) and not IsIn(Track.Instrument.Name, csFxDrums);
end;

function TrackIndex(const Piece: TVariationPiece; const Name: string): integer;
begin
  for Result := 0 to High(Piece.Score.Tracks) do
    if Piece.Score.Tracks[Result].Name = Name then Exit;
  Result := -1;
end;

{ _is_bass: named so, a sub, or a bass instrument kept in octave 2 or lower (an ostinato
  on a synth bass in octave 3 is a figure, not the bass). }
function IsBass(const Track: TSynthTrack): boolean;
var
  PartPos: integer;
begin
  if (Pos('bass', Track.Name) > 0) or (Track.Instrument.Name = 'sub') then Exit(True);
  if not IsIn(Track.Instrument.Name, csBassInstruments) then Exit(False);
  for PartPos := 0 to High(Track.Parts) do
    if (Track.Parts[PartPos].Octave = csSynthNoOctave) or (Track.Parts[PartPos].Octave > 2) then Exit(False);
  Result := True;
end;

function IsChordPad(const Track: TSynthTrack): boolean;
begin
  Result := (Track.Instrument.Kind = sikPad) and Track.PlayChords;
end;

// ----- step patterns ---------------------------------------------------------------------------

procedure StepsUnreadable(const Text: string);
begin
  raise ESynthVariationRefused.Create('variations: cannot read the steps ' + SynthTextRepr(Text));
end;

// step_cells: the cells bar by bar (a '+' stack is one cell), read with the score's own tokens.
function StepCells(const Text: string): TStepCellBars;
var
  At, EndPos, BarPos, CellCount: integer;
  Kind: TSynthStepTokenKind;
  Digit: char;
  Joining: boolean;
begin
  Result := nil;
  SetLength(Result, 1);
  At := 1;
  Joining := False;
  while At <= Length(Text) do
  begin
    if not SynthMatchStepToken(Text, At, Kind, EndPos, Digit) then StepsUnreadable(Text);
    BarPos := High(Result);
    CellCount := Length(Result[BarPos]);
    if Kind = sstBar then SetLength(Result, Length(Result) + 1)
    else if Kind = sstPlus then Joining := True
    else if Kind <> sstSpace then
    begin
      if Joining and (CellCount > 0) then
      begin
        Result[BarPos][CellCount - 1].EndPos := EndPos;
        Joining := False;
      end
      else
      begin
        SetLength(Result[BarPos], CellCount + 1);
        Result[BarPos][CellCount].StartPos := At;
        Result[BarPos][CellCount].EndPos := EndPos;
      end;
    end;
    At := EndPos;
  end;
end;

function CellText(const Text: string; const Cell: TStepCell): string;
begin
  Result := Copy(Text, Cell.StartPos, Cell.EndPos - Cell.StartPos);
end;

// _rewrite: Text with the cells (in order) replaced by NewTexts.
function RewriteCells(const Text: string; const Cells: array of TStepCell; const NewTexts: TStringArray): string;
var
  CellPos, At: integer;
begin
  Result := '';
  At := 1;
  for CellPos := 0 to High(Cells) do
  begin
    Result := Result + Copy(Text, At, Cells[CellPos].StartPos - At) + NewTexts[CellPos];
    At := Cells[CellPos].EndPos;
  end;
  Result := Result + Copy(Text, At, Length(Text));
end;

// rotate_steps: each bar's cells turned By steps to the left; spacing, '|' and the cells' places stay.
function RotateSteps(const Text: string; By: integer): string;
var
  Bars: TStepCellBars;
  Cells: array of TStepCell;
  NewTexts: TStringArray;
  BarPos, CellPos, Turn, CellCount: integer;
begin
  Bars := StepCells(Text);
  Cells := nil;
  NewTexts := nil;
  for BarPos := 0 to High(Bars) do
  begin
    CellCount := Length(Bars[BarPos]);
    if CellCount = 0 then Continue;
    Turn := By mod CellCount;
    for CellPos := 0 to CellCount - 1 do
    begin
      SetLength(Cells, Length(Cells) + 1);
      Cells[High(Cells)] := Bars[BarPos][CellPos];
      AddText(NewTexts, CellText(Text, Bars[BarPos][(CellPos + Turn) mod CellCount]));
    end;
  end;
  Result := RewriteCells(Text, Cells, NewTexts);
end;

// map_tokens with csDegreeSwaps[SwapPos]: the two degrees (or voicing notes) swapped, octave marks and accents kept.
function SwapTokens(const Text: string; SwapPos: integer): string;
var
  At, EndPos: integer;
  Kind: TSynthStepTokenKind;
  Digit: char;
  Token, Key, KeyA, KeyB: string;
  PrefixBytes: integer;
begin
  Result := '';
  KeyA := csDegreeSwaps[SwapPos, 0];
  KeyB := csDegreeSwaps[SwapPos, 1];
  At := 1;
  while At <= Length(Text) do
  begin
    if not SynthMatchStepToken(Text, At, Kind, EndPos, Digit) then StepsUnreadable(Text);
    Token := Copy(Text, At, EndPos - At);
    Key := '';
    PrefixBytes := 0;
    if Kind = sstDegree then begin Key := Digit; PrefixBytes := 1; end
    else if Kind = sstVoice then begin Key := 'v' + Digit; PrefixBytes := 2; end;
    if (Key <> '') and (Key = KeyA) then Token := KeyB + Copy(Token, PrefixBytes + 1, Length(Token))
    else if (Key <> '') and (Key = KeyB) then Token := KeyA + Copy(Token, PrefixBytes + 1, Length(Token));
    Result := Result + Token;
    At := EndPos;
  end;
end;

// _sounding: the cells that sound (not '.' or '-') and the bars of a steps text.
procedure CountSounding(const Text: string; out Sounding, BarCount: integer);
var
  Bars: TStepCellBars;
  BarPos, CellPos: integer;
  Cell: string;
begin
  Bars := StepCells(Text);
  Sounding := 0;
  BarCount := Length(Bars);
  for BarPos := 0 to High(Bars) do
    for CellPos := 0 to High(Bars[BarPos]) do
    begin
      Cell := CellText(Text, Bars[BarPos][CellPos]);
      if (Cell <> '.') and (Cell <> '-') then Inc(Sounding);
    end;
end;

// The hat's ghost notes: in a bar of 8 cells or more, 'o' on each free odd cell not held over.
function GhostSteps(const Text: string): string;
var
  Bars: TStepCellBars;
  Cells: array of TStepCell;
  NewTexts: TStringArray;
  BarPos, CellPos: integer;
begin
  Bars := StepCells(Text);
  Cells := nil;
  NewTexts := nil;
  for BarPos := 0 to High(Bars) do
  begin
    if Length(Bars[BarPos]) < 8 then Continue;
    for CellPos := 0 to High(Bars[BarPos]) do
      if (CellPos mod 2 = 1) and (CellText(Text, Bars[BarPos][CellPos]) = '.') and
        ((CellPos + 1 >= Length(Bars[BarPos])) or (CellText(Text, Bars[BarPos][CellPos + 1]) <> '-')) then
      begin
        SetLength(Cells, Length(Cells) + 1);
        Cells[High(Cells)] := Bars[BarPos][CellPos];
        AddText(NewTexts, 'o');
      end;
  end;
  Result := RewriteCells(Text, Cells, NewTexts);
end;

// The hat's soft hits ('o') taken out, unless nothing would sound.
function ThinSteps(const Text: string): string;
var
  Bars: TStepCellBars;
  Cells: array of TStepCell;
  NewTexts: TStringArray;
  BarPos, CellPos, Sounding, BarCount: integer;
begin
  Bars := StepCells(Text);
  Cells := nil;
  NewTexts := nil;
  for BarPos := 0 to High(Bars) do
    for CellPos := 0 to High(Bars[BarPos]) do
      if CellText(Text, Bars[BarPos][CellPos]) = 'o' then
      begin
        SetLength(Cells, Length(Cells) + 1);
        Cells[High(Cells)] := Bars[BarPos][CellPos];
        AddText(NewTexts, '.');
      end;
  Result := RewriteCells(Text, Cells, NewTexts);
  CountSounding(Result, Sounding, BarCount);
  if Sounding = 0 then Result := Text;
end;

function ChangeSteps(const Text: string; Change: TStepsChangeKind; Argument: integer): string;
begin
  case Change of
    sckRotate: Result := RotateSteps(Text, Argument);
    sckSwap: Result := SwapTokens(Text, Argument);
    sckGhost: Result := GhostSteps(Text);
  else
    Result := ThinSteps(Text);
  end;
end;

// _steps_strings: the track's steps as texts (one text, or a list of texts); False otherwise.
function StepsStrings(Spec: TJSONObject; out Strings: TStringArray): boolean;
var
  Steps: TJSONData;
  ItemPos: integer;
begin
  Strings := nil;
  Steps := ObjectMember(Spec, 'steps');
  if Steps = nil then Exit(False);
  if Steps.JSONType = jtString then
  begin
    AddText(Strings, SynthJSONBytes(Steps.AsString));
    Exit(True);
  end;
  if (Steps.JSONType <> jtArray) or (Steps.Count = 0) then Exit(False);
  for ItemPos := 0 to Steps.Count - 1 do
  begin
    if Steps.Items[ItemPos].JSONType <> jtString then
    begin
      Strings := nil;
      Exit(False);
    end;
    AddText(Strings, SynthJSONBytes(Steps.Items[ItemPos].AsString));
  end;
  Result := True;
end;

// _first_bar: the first bar's first eight cells, for a label.
function FirstBarText(const Text: string): string;
var
  Bars: TStepCellBars;
  CellPos: integer;
  Cells: TStringArray;
begin
  Bars := StepCells(Text);
  Cells := nil;
  for CellPos := 0 to Min(7, High(Bars[0])) do AddText(Cells, CellText(Text, Bars[0][CellPos]));
  Result := SynthJoinNames(Cells, ' ');
  if Length(Bars[0]) > 8 then Result := Result + ' ' + csEllipsis;
end;

{ _steps_ops: set ops writing Change of each of the track's steps texts (one op per list item);
  the first bar before and after, for the label. nil when nothing changes. }
function StepsOps(const Track: string; Spec: TJSONObject; Change: TStepsChangeKind; Argument: integer;
  out Before, After: string): TJSONArray;
var
  Strings, NewStrings: TStringArray;
  ItemPos: integer;
  IsOneText, HasChange: boolean;
  Path: string;
begin
  Result := nil;
  Before := '';
  After := '';
  if not StepsStrings(Spec, Strings) then Exit;
  IsOneText := Spec.Find('steps').JSONType = jtString;
  NewStrings := nil;
  HasChange := False;
  for ItemPos := 0 to High(Strings) do
  begin
    AddText(NewStrings, ChangeSteps(Strings[ItemPos], Change, Argument));
    HasChange := HasChange or (NewStrings[ItemPos] <> Strings[ItemPos]);
  end;
  if not HasChange then Exit;
  Before := FirstBarText(Strings[0]);
  After := FirstBarText(NewStrings[0]);
  Result := TJSONArray.Create;
  for ItemPos := 0 to High(Strings) do
    if NewStrings[ItemPos] <> Strings[ItemPos] then
    begin
      if IsOneText then Path := 'tracks.' + Track + '.steps'
      else Path := 'tracks.' + Track + '.steps[' + IntToStr(ItemPos) + ']';
      Result.Add(SynthSetOp(Path, TJSONString.Create(NewStrings[ItemPos])));
    end;
end;

// Whether a steps text names a degree or a voicing note (regex (?<![A-G#b])[1-9]|v[1-9]).
function HasRelativeStep(const Text: string): boolean;
var
  At: integer;
begin
  Result := False;
  for At := 1 to Length(Text) do
  begin
    if (Text[At] in ['1'..'9']) and ((At = 1) or not (Text[At - 1] in ['A'..'G', '#', 'b'])) then Exit(True);
    if (Text[At] = 'v') and (At < Length(Text)) and (Text[At + 1] in ['1'..'9']) then Exit(True);
  end;
end;

{ _figure: the busiest pitched figure with its own steps (an ostinato or arpeggio): degrees or
  voicing notes before note names, then the most notes per bar (at least four); '' none. }
function FigureTrack(const Piece: TVariationPiece): string;
var
  TrackPos, ItemPos, Sounding, BarCount, SoundingSum, BarSum: integer;
  Strings: TStringArray;
  PerBar, BestPerBar: Double;
  IsRelative: boolean;
  BestRelative: integer;
  Track: TSynthTrack;
begin
  Result := '';
  BestRelative := -1;
  BestPerBar := 0;
  for TrackPos := 0 to High(Piece.Score.Tracks) do
  begin
    Track := Piece.Score.Tracks[TrackPos];
    if (Track.Instrument.Kind = sikDrum) or Track.PlayChords or IsBass(Track) then Continue;
    if not StepsStrings(TrackSpecOf(Piece, Track.Name), Strings) then Continue;
    SoundingSum := 0;
    BarSum := 0;
    IsRelative := False;
    for ItemPos := 0 to High(Strings) do
    begin
      CountSounding(Strings[ItemPos], Sounding, BarCount);
      SoundingSum := SoundingSum + Sounding;
      BarSum := BarSum + BarCount;
      IsRelative := IsRelative or HasRelativeStep(Strings[ItemPos]);
    end;
    PerBar := SoundingSum / Max(1, BarSum);
    if PerBar < 4 then Continue;
    if (Ord(IsRelative) > BestRelative) or ((Ord(IsRelative) = BestRelative) and (PerBar > BestPerBar)) then
    begin
      BestRelative := Ord(IsRelative);
      BestPerBar := PerBar;
      Result := Track.Name;
    end;
  end;
end;

// ----- harmony ---------------------------------------------------------------------------------

type
  { The progressions of a score: each one's path and value (borrowed from the score's data). }
  // Coded by Claude (AI).
  TProgressionList = record
    Paths: TStringArray;
    Values: array of TJSONData;
  end;

// _progressions: every progression of the score: the score's, then each section's.
function ProgressionList(const Piece: TVariationPiece): TProgressionList;
var
  Sections, Section: TJSONData;
  SectionPos: integer;
  List: TProgressionList;

  procedure Add(const Path: string; Value: TJSONData);
  begin
    AddText(List.Paths, Path);
    SetLength(List.Values, Length(List.Values) + 1);
    List.Values[High(List.Values)] := Value;
  end;

begin
  List := Default(TProgressionList);
  if Piece.Data.Find('progression') <> nil then Add('progression', Piece.Data.Find('progression'));
  Sections := Piece.Data.Find('sections');
  if (Sections <> nil) and (Sections.JSONType = jtArray) then
    for SectionPos := 0 to Sections.Count - 1 do
    begin
      Section := Sections.Items[SectionPos];
      if ObjectMember(Section, 'progression') <> nil then
        Add('sections[' + IntToStr(SectionPos) + '].progression', ObjectMember(Section, 'progression'));
    end;
  Result := List;
end;

// _octave: a note name an octave By up or down, its spelling kept (G2 -> G3); '' when it is not one.
function OctaveMoved(const Note: string; By: integer): string;
var
  NameBytes, Octave: integer;
begin
  Result := '';
  if (Length(Note) < 2) or not (Note[1] in ['A'..'G']) then Exit;
  NameBytes := 1;
  if Note[2] in ['#', 'b'] then NameBytes := 2;
  if (Length(Note) <> NameBytes + 1) or not (Note[NameBytes + 1] in ['0'..'9']) then Exit;
  Octave := Ord(Note[NameBytes + 1]) - Ord('0') + By;
  if (Octave < 0) or (Octave > 8) then Exit;
  Result := Copy(Note, 1, NameBytes) + IntToStr(Octave);
end;

// The positions of Midis in a stable ascending order (Python's sorted by key).
function SortedOrder(const Midis: TSynthIntegerArray): TSynthIntegerArray;
var
  ItemPos, Scan, Held: integer;
begin
  Result := nil;
  SetLength(Result, Length(Midis));
  for ItemPos := 0 to High(Midis) do
  begin
    Held := ItemPos;
    Scan := ItemPos - 1;
    while (Scan >= 0) and (Midis[Result[Scan]] > Midis[Held]) do
    begin
      Result[Scan + 1] := Result[Scan];
      Dec(Scan);
    end;
    Result[Scan + 1] := Held;
  end;
end;

{ revoice: the written voicings re-voiced: each chord's lowest note an octave up (Variant 0)
  or its top note an octave down (Variant 1). }
function Revoice(const Piece: TVariationPiece; Variant: integer): TVariationFound;
var
  List: TProgressionList;
  ListPos, ItemPos, NotePos, Moved, Distinct, Scan: integer;
  Item, NotesData: TJSONData;
  Notes, NewNotes: TStringArray;
  Midis, NewMidis, Order: TSynthIntegerArray;
  MovedTo, Example, Words: string;
  IsReadable: boolean;
  Ops: TJSONArray;
  Value: TJSONArray;
begin
  Result := NoneFound;
  if Variant > 1 then Exit;
  List := ProgressionList(Piece);
  Ops := TJSONArray.Create;
  Example := '';
  try
    for ListPos := 0 to High(List.Values) do
    begin
      if List.Values[ListPos].JSONType <> jtArray then Continue;
      for ItemPos := 0 to List.Values[ListPos].Count - 1 do
      begin
        Item := List.Values[ListPos].Items[ItemPos];
        NotesData := ObjectMember(Item, 'notes');
        if not (Item is TJSONObject) or (NotesData = nil) or (NotesData.JSONType <> jtArray) or (NotesData.Count < 3) then
          Continue;
        Notes := nil;
        for NotePos := 0 to NotesData.Count - 1 do AddText(Notes, SynthPythonText(NotesData.Items[NotePos]));
        SetLength(Midis, Length(Notes));
        IsReadable := True;
        for NotePos := 0 to High(Notes) do
          try
            Midis[NotePos] := SynthNoteNumber(Notes[NotePos]);
          except
            on E: Exception do begin if IsFault(E) then raise; IsReadable := False; end;
          end;
        if not IsReadable then Continue;
        Order := SortedOrder(Midis);
        if Variant = 0 then Moved := Order[0] else Moved := Order[High(Order)];
        if Variant = 0 then MovedTo := OctaveMoved(Notes[Moved], 1) else MovedTo := OctaveMoved(Notes[Moved], -1);
        if MovedTo = '' then Continue;
        NewNotes := nil;
        NewMidis := nil;
        for NotePos := 0 to High(Notes) do
          if NotePos <> Moved then
          begin
            AddText(NewNotes, Notes[NotePos]);
            SetLength(NewMidis, Length(NewMidis) + 1);
            NewMidis[High(NewMidis)] := Midis[NotePos];
          end;
        AddText(NewNotes, MovedTo);
        SetLength(NewMidis, Length(NewMidis) + 1);
        NewMidis[High(NewMidis)] := SynthNoteNumber(MovedTo);
        Order := SortedOrder(NewMidis);
        // The moved note doubles another: the chord is left.
        Distinct := 1;
        for Scan := 1 to High(Order) do
          if NewMidis[Order[Scan]] <> NewMidis[Order[Scan - 1]] then Inc(Distinct);
        if Distinct < Length(NewNotes) then Continue;
        Value := TJSONArray.Create;
        for Scan := 0 to High(Order) do Value.Add(NewNotes[Order[Scan]]);
        Ops.Add(SynthSetOp(List.Paths[ListPos] + '[' + IntToStr(ItemPos) + '].notes', Value));
        if Example = '' then
          Example := SynthPythonText(ObjectMember(Item, 'chord')) + ': ' + Notes[Moved] + ' ' + csArrow + ' ' + MovedTo;
      end;
    end;
  except
    Ops.Free;
    raise;
  end;
  if Ops.Count = 0 then
  begin
    Ops.Free;
    Exit;
  end;
  if Variant = 0 then Words := 'each chord''s lowest note an octave up'
  else Words := 'each chord''s top note an octave down';
  Result := Found('revoice', 'chords re-voiced: ' + Words + ' (' + Example + ')', Ops);
end;

function IsChordTokenByte(const Text: string; At: integer): boolean;
begin
  Result := not (Text[At] in ['|', ',']) and (SynthSpaceAt(Text, At) = 0);
end;

// _ROMAN on Token: accidental, numeral and the rest; False when it is no numeral.
function MatchRoman(const Token: string; out Accidental, Numeral, Rest: string): boolean;
var
  Start, NumeralPos: integer;
begin
  Result := False;
  for Start := 1 to 2 do
  begin
    if (Start = 2) and not ((Length(Token) > 0) and (Token[1] in ['b', '#'])) then Break;
    for NumeralPos := 0 to High(csRomanNumerals) do
      if Copy(Token, Start, Length(csRomanNumerals[NumeralPos])) = csRomanNumerals[NumeralPos] then
      begin
        Accidental := Copy(Token, 1, Start - 1);
        Numeral := csRomanNumerals[NumeralPos];
        Rest := Copy(Token, Start + Length(Numeral), Length(Token));
        Exit(True);
      end;
  end;
end;

{ _numeral_spots: every Roman numeral of the progressions written as text (or as text items of a list). }
function NumeralSpots(const Piece: TVariationPiece): TNumeralSpots;
var
  List: TProgressionList;
  ListPos, ItemPos, At, TokenEnd: integer;
  Where, Text, Accidental, Numeral, Rest: string;
  Value: TJSONData;
  Spots: TNumeralSpots;

  procedure AddSpots(const SpotWhere, SpotText: string; ListIndex: integer);
  begin
    At := 1;
    while At <= Length(SpotText) do
    begin
      if not IsChordTokenByte(SpotText, At) then
      begin
        At := At + Max(1, SynthSpaceAt(SpotText, At));
        Continue;
      end;
      TokenEnd := At;
      while (TokenEnd <= Length(SpotText)) and IsChordTokenByte(SpotText, TokenEnd) do Inc(TokenEnd);
      if MatchRoman(Copy(SpotText, At, TokenEnd - At), Accidental, Numeral, Rest) then
      begin
        SetLength(Spots, Length(Spots) + 1);
        Spots[High(Spots)].Where := SpotWhere;
        Spots[High(Spots)].Text := SpotText;
        Spots[High(Spots)].ListIndex := ListIndex;
        Spots[High(Spots)].TokenStart := At;
        Spots[High(Spots)].TokenEnd := TokenEnd;
        Spots[High(Spots)].Token := Copy(SpotText, At, TokenEnd - At);
        Spots[High(Spots)].Accidental := Accidental;
        Spots[High(Spots)].Numeral := Numeral;
        Spots[High(Spots)].Rest := Rest;
      end;
      At := TokenEnd;
    end;
  end;

begin
  Spots := nil;
  List := ProgressionList(Piece);
  for ListPos := 0 to High(List.Values) do
  begin
    Value := List.Values[ListPos];
    if Value.JSONType = jtString then AddSpots(List.Paths[ListPos], SynthJSONBytes(Value.AsString), -1)
    else if Value.JSONType = jtArray then
      for ItemPos := 0 to Value.Count - 1 do
        if Value.Items[ItemPos].JSONType = jtString then
        begin
          Where := List.Paths[ListPos] + '[' + IntToStr(ItemPos) + ']';
          Text := SynthJSONBytes(Value.Items[ItemPos].AsString);
          AddSpots(Where, Text, ItemPos);
        end;
  end;
  Result := Spots;
end;

function ChordNameOf(const Symbol: string; const Piece: TVariationPiece): string;
begin
  try
    Result := SynthParseChord(Symbol, Piece.Score.Key).Name;
  except
    on E: Exception do begin if IsFault(E) then raise; Result := Symbol; end;
  end;
end;

// _where_words: sections[2].progression[1] -> "the lift's chords"; progression -> "the progression".
function WhereWords(const Piece: TVariationPiece; const Path: string): string;
var
  Digits: string;
  At: integer;
begin
  Result := 'the progression';
  if Copy(Path, 1, 9) <> 'sections[' then Exit;
  At := 10;
  Digits := '';
  while (At <= Length(Path)) and (Path[At] in ['0'..'9']) do
  begin
    Digits := Digits + Path[At];
    Inc(At);
  end;
  if (Digits = '') or (At > Length(Path)) or (Path[At] <> ']') then Exit;
  Result := 'the ' + Piece.Score.Sections[StrToInt(Digits)].Name + '''s chords';
end;

function ReplaceTokenOp(const Spot: TNumeralSpot; const NewToken: string): TJSONArray;
begin
  Result := TJSONArray.Create([SynthSetOp(Spot.Where, TJSONString.Create(Copy(Spot.Text, 1, Spot.TokenStart - 1) +
    NewToken + Copy(Spot.Text, Spot.TokenEnd, Length(Spot.Text))))]);
end;

function SubstituteOf(const Piece: TVariationPiece; const Numeral: string): string;
var
  RowPos: integer;
begin
  Result := '';
  for RowPos := 0 to 5 do
    if IsMinor(Piece) and (csMinorSubstitutes[RowPos, 0] = Numeral) then Exit(csMinorSubstitutes[RowPos, 1])
    else if not IsMinor(Piece) and (csMajorSubstitutes[RowPos, 0] = Numeral) then Exit(csMajorSubstitutes[RowPos, 1]);
end;

{ substitute: one chord of a numeral progression replaced by a relative in the same key
  (two tones shared), not the first chord; Variant picks which, from the last. }
function Substitute(const Piece: TVariationPiece; Variant: integer): TVariationFound;
var
  Spots, Chosen: TNumeralSpots;
  SpotPos: integer;
  Spot: TNumeralSpot;
  NewToken: string;
begin
  Result := NoneFound;
  Spots := NumeralSpots(Piece);
  Chosen := nil;
  for SpotPos := 0 to High(Spots) do
  begin
    Spot := Spots[SpotPos];
    if not ((Spot.TokenStart > 1) or (Spot.ListIndex > 0)) then Continue;
    if (Spot.Accidental <> '') or (SubstituteOf(Piece, Spot.Numeral) = '') or (Pos('/', Spot.Rest) > 0) then Continue;
    SetLength(Chosen, Length(Chosen) + 1);
    Chosen[High(Chosen)] := Spot;
  end;
  if Variant >= Length(Chosen) then Exit;
  Spot := Chosen[High(Chosen) - Variant];
  NewToken := SubstituteOf(Piece, Spot.Numeral);
  Result := Found('substitute', 'a chord substituted: ' + Spot.Token + ' ' + csArrow + ' ' + NewToken + ' (' +
    ChordNameOf(Spot.Token, Piece) + ' ' + csArrow + ' ' + ChordNameOf(NewToken, Piece) + ') in ' +
    WhereWords(Piece, Spot.Where), ReplaceTokenOp(Spot, NewToken));
end;

{ invert: one chord of a numeral progression in first inversion (VI -> VI/3: its third in the
  bass), not the first chord; Variant picks which, from the last. }
function Invert(const Piece: TVariationPiece; Variant: integer): TVariationFound;
var
  Spots, Chosen: TNumeralSpots;
  SpotPos, IntervalPos: integer;
  Spot: TNumeralSpot;
  Chord: TSynthChord;
  HasThird: boolean;
  NewToken: string;
begin
  Result := NoneFound;
  Spots := NumeralSpots(Piece);
  Chosen := nil;
  for SpotPos := 0 to High(Spots) do
  begin
    Spot := Spots[SpotPos];
    if ((Spot.TokenStart = 1) and (Spot.ListIndex <= 0)) or (Pos('/', Spot.Token) > 0) then Continue;
    try
      Chord := SynthParseChord(Spot.Token, Piece.Score.Key);
      SynthParseChord(Spot.Token + '/3', Piece.Score.Key);
    except
      on E: Exception do begin if IsFault(E) then raise; Continue; end;
    end;
    // A real third, not a sus chord's 2nd or 4th.
    HasThird := False;
    for IntervalPos := 0 to High(Chord.Intervals) do
      HasThird := HasThird or (Chord.Intervals[IntervalPos] in [3, 4]);
    if not HasThird then Continue;
    SetLength(Chosen, Length(Chosen) + 1);
    Chosen[High(Chosen)] := Spot;
  end;
  if Variant >= Length(Chosen) then Exit;
  Spot := Chosen[High(Chosen) - Variant];
  NewToken := Spot.Token + '/3';
  Result := Found('invert', 'a chord inverted: ' + Spot.Token + ' ' + csArrow + ' ' + NewToken + ' (' +
    ChordNameOf(NewToken, Piece) + ') in ' + WhereWords(Piece, Spot.Where) + ', its third in the bass',
    ReplaceTokenOp(Spot, NewToken));
end;

// reseed: another seed when the score uses it (a pad's phases, a reverb's tail).
function Reseed(const Piece: TVariationPiece; Variant: integer): TVariationFound;
var
  TrackPos, PartPos: integer;
  IsUsed: boolean;
  NewSeed: Int64;
begin
  Result := NoneFound;
  IsUsed := False;
  for TrackPos := 0 to High(Piece.Score.Tracks) do
  begin
    IsUsed := IsUsed or IsChordPad(Piece.Score.Tracks[TrackPos]);
    for PartPos := 0 to High(Piece.Score.Tracks[TrackPos].Parts) do
      IsUsed := IsUsed or Piece.Score.Tracks[TrackPos].Parts[PartPos].Reverb.IsOn;
  end;
  if not IsUsed or (Variant > 2) then Exit;
  NewSeed := Int64(Piece.Score.Seed) + 1 + Variant;
  Result := Found('reseed', 'another seed: ' + IntToStr(Piece.Score.Seed) + ' ' + csArrow + ' ' + IntToStr(NewSeed) +
    ' (the pads'' phases and noises, the same notes)',
    TJSONArray.Create([SynthSetOp('seed', TJSONInt64Number.Create(NewSeed))]));
end;

// ----- pattern ---------------------------------------------------------------------------------

function FigureChange(const Piece: TVariationPiece; const Name, Words: string; Change: TStepsChangeKind;
  Argument: integer): TVariationFound;
var
  Track, Before, After: string;
  Ops: TJSONArray;
begin
  Result := NoneFound;
  Track := FigureTrack(Piece);
  if Track = '' then Exit;
  Ops := StepsOps(Track, TrackSpecOf(Piece, Track), Change, Argument, Before, After);
  if Ops = nil then Exit;
  Result := Found(Name, Track + ' ' + Words + ': ' + Before + ' ' + csArrow + ' ' + After, Ops);
end;

// rotate: the figure turned by 1, 2 or 3 steps (Variant 0 to 2): the same notes, the accents on others.
function Rotate(const Piece: TVariationPiece; Variant: integer): TVariationFound;
var
  Words: string;
begin
  Result := NoneFound;
  if Variant > 2 then Exit;
  Words := 'turned by ' + IntToStr(Variant + 1) + ' step';
  if Variant > 0 then Words := Words + 's';
  Result := FigureChange(Piece, 'rotate', Words, sckRotate, Variant + 1);
end;

// swap_degrees: the Variant-th degree swap (3rds and 5ths, ...) that changes the figure.
function SwapDegrees(const Piece: TVariationPiece; Variant: integer): TVariationFound;
var
  Track, Before, After: string;
  SwapPos, Useful: integer;
  Ops: TJSONArray;
begin
  Result := NoneFound;
  Track := FigureTrack(Piece);
  if Track = '' then Exit;
  Useful := 0;
  for SwapPos := 0 to High(csDegreeSwaps) do
  begin
    Ops := StepsOps(Track, TrackSpecOf(Piece, Track), sckSwap, SwapPos, Before, After);
    if Ops = nil then Continue;
    if Useful = Variant then
      Exit(Found('degrees', Track + ': ' + csDegreeSwaps[SwapPos, 2] + ': ' + Before + ' ' + csArrow + ' ' + After, Ops));
    Ops.Free;
    Inc(Useful);
  end;
end;

// Whether the accent groups Text fill a bar of StepCount steps (accent_steps is not None).
function AccentFills(const Text: string; StepCount: integer): boolean;
begin
  Result := StepCount mod SynthAccentCycle(SynthParseAccent(Text)) = 0;
end;

{ reaccent: the figure's accents regrouped (3+3+2, 4+4+2+3+3, ...): the Variant-th grouping
  that fills its bars and differs from the one written. }
function Reaccent(const Piece: TVariationPiece; Variant: integer): TVariationFound;
var
  Track, Current, Words: string;
  Options: TStringArray;
  Part: TSynthTrackPart;
  TrackPos, AccentPos, BarPos, SectionPos: integer;
  Fills: boolean;
  Sections: TJSONData;
begin
  Result := NoneFound;
  Track := FigureTrack(Piece);
  if Track = '' then Exit;
  TrackPos := TrackIndex(Piece, Track);
  if Length(Piece.Score.Tracks[TrackPos].Parts) = 0 then Exit;
  Part := Piece.Score.Tracks[TrackPos].Parts[0];
  if Length(Part.Steps) = 0 then Exit;
  Current := '';
  if Length(Part.Accent) > 0 then Current := SynthAccentText(Part.Accent);
  Options := nil;
  for AccentPos := 0 to High(csAccents) do
  begin
    if csAccents[AccentPos] = Current then Continue;
    Fills := True;
    for BarPos := 0 to High(Part.Steps) do
      Fills := Fills and AccentFills(csAccents[AccentPos], Length(Part.Steps[BarPos]));
    if Fills then AddText(Options, csAccents[AccentPos]);
  end;
  if Variant >= Length(Options) then Exit;
  Sections := ObjectMember(TrackSpecOf(Piece, Track), 'sections');
  if Sections is TJSONObject then
    for SectionPos := 0 to Sections.Count - 1 do
      if ObjectMember(Sections.Items[SectionPos], 'accent') <> nil then Exit;
  if Current <> '' then Words := Current + ' ' + csArrow + ' ' + Options[Variant]
  else Words := 'accented ' + Options[Variant];
  Result := Found('accent', Track + ' re-accented: ' + Words,
    TJSONArray.Create([SynthSetOp('tracks.' + Track + '.accent', TJSONString.Create(Options[Variant]))]));
end;

// hat_touch: the hat with soft ghost notes on its free off-sixteenths (Variant 0), or its soft hits taken out (1).
function HatTouch(const Piece: TVariationPiece; Variant: integer): TVariationFound;
var
  TrackPos: integer;
  Name, Before, After, Words: string;
  Ops: TJSONArray;
  Change: TStepsChangeKind;
begin
  Result := NoneFound;
  if Variant > 1 then Exit;
  if Variant = 0 then Change := sckGhost else Change := sckThin;
  for TrackPos := 0 to High(Piece.Score.Tracks) do
  begin
    Name := Piece.Score.Tracks[TrackPos].Name;
    if not IsIn(Piece.Score.Tracks[TrackPos].Instrument.Name, csHatDrums) then Continue;
    Ops := StepsOps(Name, TrackSpecOf(Piece, Name), Change, 0, Before, After);
    if Ops = nil then Continue;
    if Variant = 0 then Words := 'ghost notes on the free off-sixteenths' else Words := 'its soft hits taken out';
    Exit(Found('hat', Name + ': ' + Words + ': ' + Before + ' ' + csArrow + ' ' + After, Ops));
  end;
end;

// ----- mix -------------------------------------------------------------------------------------

{ tone: a darker (Variant 0) or brighter (1) mix: the master low-pass, the pads' tone and the
  hats' level; the other way when one has no room. }
function Tone(const Piece: TVariationPiece; Variant: integer): TVariationFound;
var
  Attempt, TrackPos, SettingPos: integer;
  IsDarker: boolean;
  Ops: TJSONArray;
  Words: TStringArray;
  Lowpass, NewLowpass, Present, NewTone, Volume, Delta: Double;
  Track: TSynthTrack;
  Given: TJSONData;
  Setting: TSynthSetting;
  Name: string;
begin
  Result := NoneFound;
  if Variant > 1 then Exit;
  for Attempt := 0 to 1 do
  begin
    IsDarker := (Variant = 0) = (Attempt = 0);
    Ops := TJSONArray.Create;
    Words := nil;
    if not NumberOf(ObjectMember(Piece.Data.Find('master'), 'lowpass'), Lowpass) or (Lowpass = 0) then
      Lowpass := csSynthDefaultLowpass;
    if IsDarker then NewLowpass := RoundHz(Min(Lowpass * 0.72, 6000)) else NewLowpass := RoundHz(Lowpass * 1.4);
    NewLowpass := Clamp(NewLowpass, 1000, 16000);
    if (IsDarker and (NewLowpass < Lowpass - 1)) or (not IsDarker and (Lowpass < 12000) and (NewLowpass > Lowpass + 1)) then
    begin
      Ops.Add(SynthSetOp('master.lowpass', TJSONFloatNumber.Create(NewLowpass)));
      AddText(Words, 'master low-pass ' + SynthShortText(Lowpass) + ' ' + csArrow + ' ' + SynthShortText(NewLowpass));
    end;
    for TrackPos := 0 to High(Piece.Score.Tracks) do
    begin
      Track := Piece.Score.Tracks[TrackPos];
      if not IsChordPad(Track) then Continue;
      SettingPos := Track.Instrument.SettingIndex('tone');
      if SettingPos < 0 then Continue;
      Setting := Track.Instrument.Settings[SettingPos];
      Given := ObjectMember(ObjectMember(TrackSpecOf(Piece, Track.Name), 'settings'), 'tone');
      if Given = nil then Present := Setting.Default
      else if not NumberOf(Given, Present) then Continue;
      if IsDarker then NewTone := Clamp(RoundHz(Present * 0.7), Setting.Low, Setting.High)
      else NewTone := Clamp(RoundHz(Present * 1.4), Setting.Low, Setting.High);
      if Abs(NewTone - Present) >= 1 then
      begin
        Ops.Add(SynthSetOp('tracks.' + Track.Name + '.settings.tone', TJSONFloatNumber.Create(NewTone)));
        AddText(Words, Track.Name + ' tone ' + SynthShortText(Present) + ' ' + csArrow + ' ' + SynthShortText(NewTone));
      end;
    end;
    for TrackPos := 0 to High(Piece.Score.Tracks) do
    begin
      Track := Piece.Score.Tracks[TrackPos];
      if not IsIn(Track.Instrument.Name, csHatDrums) or not PlainVolumeOf(Piece, Track.Name, Volume) then Continue;
      if IsDarker then Delta := -2.0 else Delta := 1.5;
      Ops.Add(SynthSetOp('tracks.' + Track.Name + '.volume', RoundedFloatJSON(Volume + Delta, 2)));
      AddText(Words, Track.Name + ' ' + DbText(Delta));
      Break;
    end;
    // Not the hats' level alone.
    if (Ops.Count > 1) or ((Ops.Count = 1) and not SynthJSONBytes(TJSONObject(Ops.Items[0]).Get('path', '')).EndsWith('volume')) then
    begin
      if IsDarker then Name := 'darker' else Name := 'brighter';
      Exit(Found(Name, Name + ' mix: ' + SynthJoinNames(Words), Ops));
    end;
    Ops.Free;
  end;
end;

{ _lead: the top voice: a pitched track that is no pad or bass, with its own plain volume,
  playing the highest notes by its octave (a written-out tune ranks first); -1 none. }
function LeadTrack(const Piece: TVariationPiece): integer;
var
  TrackPos, PartPos, ItemPos, At, Octave, Highest, BestHighest, BestParts: integer;
  Track: TSynthTrack;
  Strings: TStringArray;
  Volume: Double;
  HasNotes: boolean;
  Text: string;
begin
  Result := -1;
  BestHighest := 0;
  BestParts := 0;
  for TrackPos := 0 to High(Piece.Score.Tracks) do
  begin
    Track := Piece.Score.Tracks[TrackPos];
    if (Track.Instrument.Kind <> sikNote) or IsBass(Track) or not PlainVolumeOf(Piece, Track.Name, Volume) then Continue;
    Octave := 0;
    for PartPos := 0 to High(Track.Parts) do
      if (PartPos = 0) or (Max(Track.Parts[PartPos].Octave, 0) > Octave) then Octave := Max(Track.Parts[PartPos].Octave, 0);
    if not StepsStrings(TrackSpecOf(Piece, Track.Name), Strings) then Strings := nil;
    HasNotes := False;
    Highest := 0;
    for ItemPos := 0 to High(Strings) do
    begin
      Text := Strings[ItemPos];
      At := 1;
      while At <= Length(Text) do
      begin
        if (Text[At] in ['A'..'G']) and (At + 1 <= Length(Text)) and (Text[At + 1] in ['0'..'9']) then
        begin
          if not HasNotes or (Ord(Text[At + 1]) - Ord('0') > Highest) then Highest := Ord(Text[At + 1]) - Ord('0');
          HasNotes := True;
          At := At + 2;
        end
        else if (Text[At] in ['A'..'G']) and (At + 2 <= Length(Text)) and (Text[At + 1] in ['#', 'b']) and
          (Text[At + 2] in ['0'..'9']) then
        begin
          if not HasNotes or (Ord(Text[At + 2]) - Ord('0') > Highest) then Highest := Ord(Text[At + 2]) - Ord('0');
          HasNotes := True;
          At := At + 3;
        end
        else Inc(At);
      end;
    end;
    if not HasNotes then Highest := Octave;
    if (Result < 0) or (Highest > BestHighest) or ((Highest = BestHighest) and (Length(Track.Parts) > BestParts)) then
    begin
      Result := TrackPos;
      BestHighest := Highest;
      BestParts := Length(Track.Parts);
    end;
  end;
end;

// balance: the lead forward and the pads back (Variant 0), or the other way (1).
function Balance(const Piece: TVariationPiece; Variant: integer): TVariationFound;
var
  Lead, TrackPos: integer;
  Pads: TStringArray;
  Volume, Up, Down: Double;
  Ops: TJSONArray;
  LeadName, Words: string;
begin
  Result := NoneFound;
  if Variant > 1 then Exit;
  Lead := LeadTrack(Piece);
  Pads := nil;
  for TrackPos := 0 to High(Piece.Score.Tracks) do
    if IsChordPad(Piece.Score.Tracks[TrackPos]) and PlainVolumeOf(Piece, Piece.Score.Tracks[TrackPos].Name, Volume) then
      AddText(Pads, Piece.Score.Tracks[TrackPos].Name);
  if (Lead < 0) or (Length(Pads) = 0) then Exit;
  if Variant = 0 then begin Up := 2.5; Down := -2.0; end else begin Up := -2.5; Down := 1.5; end;
  LeadName := Piece.Score.Tracks[Lead].Name;
  PlainVolumeOf(Piece, LeadName, Volume);
  Ops := TJSONArray.Create([SynthSetOp('tracks.' + LeadName + '.volume', RoundedFloatJSON(Volume + Up, 2))]);
  for TrackPos := 0 to High(Pads) do
  begin
    PlainVolumeOf(Piece, Pads[TrackPos], Volume);
    Ops.Add(SynthSetOp('tracks.' + Pads[TrackPos] + '.volume', RoundedFloatJSON(Volume + Down, 2)));
  end;
  if Variant = 0 then Words := LeadName + ' forward' else Words := LeadName + ' back';
  Result := Found('balance', Words + ': ' + LeadName + ' ' + DbText(Up) + ', ' + NamesText(Pads) + ' ' + DbText(Down), Ops);
end;

// ----- energy ----------------------------------------------------------------------------------

{ _rest_ops: ops making Tracks rest in Section one by one, each kept only when the score
  stays valid (a hold into the next section needs the note before it); Done: those kept. }
function RestOps(const Piece: TVariationPiece; const Tracks: TStringArray; const Section: string;
  out Done: TStringArray): TJSONArray;
var
  Text, OpLabel: string;
  Data, NewData: TJSONObject;
  TrackPos, OpPos: integer;
  More: TJSONArray;
  Notes: TStringArray;
  NewText: string;
  Problems: TJSONArray;
  Score: TSynthScore;
begin
  Result := TJSONArray.Create;
  Done := nil;
  Text := Piece.Text;
  Data := TJSONObject(Piece.Data.Clone);
  try
    for TrackPos := 0 to High(Tracks) do
    begin
      try
        More := SynthSectionPlaysOps(Data, Tracks[TrackPos], Section, False, OpLabel, Notes);
      except
        on E: Exception do begin if IsFault(E) then raise; Continue; end;
      end;
      try
        if More.Count = 0 then Continue;
        try
          NewText := SynthApplyEdits(Text, More).Text;
        except
          on E: Exception do begin if IsFault(E) then raise; Continue; end;
        end;
        Problems := SynthScoreTextProblems(NewText, Score);
        if Problems <> nil then
        begin
          Problems.Free;
          Continue;
        end;
        NewData := TJSONObject(SynthParseScoreJSON(NewText));
        Data.Free;
        Data := NewData;
        Text := NewText;
        for OpPos := 0 to More.Count - 1 do Result.Add(More.Items[OpPos].Clone);
        AddText(Done, Tracks[TrackPos]);
      finally
        More.Free;
      end;
    end;
  except
    Result.Free;
    Data.Free;
    raise;
  end;
  Data.Free;
end;

{ sparser_intro: the drums (Variant 0; and the bass, 1) rest in the first section, when it is
  at most half the piece and something pitched still plays there. }
function SparserIntro(const Piece: TVariationPiece; Variant: integer): TVariationFound;
var
  TrackPos: integer;
  Chosen, Basses, Done: TStringArray;
  HasOther: boolean;
  Track: TSynthTrack;
  First: TSynthSection;
  Ops: TJSONArray;
begin
  Result := NoneFound;
  if (Variant > 1) or (Length(Piece.Score.Sections) < 2) then Exit;
  First := Piece.Score.Sections[0];
  if First.Bars * 2 > SynthScoreBars(Piece.Score) then Exit;
  Chosen := nil;
  Basses := nil;
  for TrackPos := 0 to High(Piece.Score.Tracks) do
  begin
    Track := Piece.Score.Tracks[TrackPos];
    if not PlaysIn(Track, 0) then Continue;
    if IsBeatDrum(Track) then AddText(Chosen, Track.Name)
    else if (Track.Instrument.Kind <> sikDrum) and IsBass(Track) then AddText(Basses, Track.Name);
  end;
  if Variant = 1 then
    for TrackPos := 0 to High(Basses) do AddText(Chosen, Basses[TrackPos]);
  HasOther := False;
  for TrackPos := 0 to High(Piece.Score.Tracks) do
  begin
    Track := Piece.Score.Tracks[TrackPos];
    if PlaysIn(Track, 0) and not IsIn(Track.Name, Chosen) and (Track.Instrument.Kind <> sikDrum) then HasOther := True;
  end;
  if (Length(Chosen) = 0) or ((Variant = 1) and (Length(Basses) = 0)) or not HasOther then Exit;
  Ops := RestOps(Piece, Chosen, First.Name, Done);
  if Ops.Count = 0 then
  begin
    Ops.Free;
    Exit;
  end;
  Result := Found('intro', 'sparser ' + First.Name + ': ' + NamesText(Done) + ' ' + VerbOf(Done, 'rests', 'rest') +
    ' there', Ops);
end;

function IsPeakName(const Name: string): boolean;
var
  Stripped: string;
begin
  Stripped := Name;
  while (Length(Stripped) > 0) and (Stripped[Length(Stripped)] in ['0'..'9', '_']) do
    Delete(Stripped, Length(Stripped), 1);
  Result := IsIn(Name, csPeakNames) or IsIn(Stripped, csPeakNames);
end;

{ _peak: a section named like a peak (lift, drop, ...), else the one where the most tracks
  play (the later one on a tie), never the first of several; -1 none. }
function PeakSection(const Piece: TVariationPiece): integer;
var
  SectionPos, TrackPos, Count, BestCount: integer;
begin
  Result := -1;
  if Length(Piece.Score.Sections) < 2 then Exit;
  for SectionPos := 0 to High(Piece.Score.Sections) do
    if IsPeakName(Piece.Score.Sections[SectionPos].Name) then Exit(SectionPos);
  BestCount := -1;
  for SectionPos := 1 to High(Piece.Score.Sections) do
  begin
    Count := 0;
    for TrackPos := 0 to High(Piece.Score.Tracks) do
      if PlaysIn(Piece.Score.Tracks[TrackPos], SectionPos) then Inc(Count);
    if Count >= BestCount then
    begin
      BestCount := Count;
      Result := SectionPos;
    end;
  end;
end;

{ stronger_lift: the peak section stronger: its drums +2 dB there (Variant 0), or the pads
  opening there (tone x1.5, Variant 1). }
function StrongerLift(const Piece: TVariationPiece; Variant: integer): TVariationFound;
var
  Peak, TrackPos, PartPos, SettingPos: integer;
  PeakName: string;
  Drums, NotHats, Names: TStringArray;
  Spec: TJSONObject;
  Own, OwnVolume: TJSONData;
  Present, NewTone: Double;
  Ops: TJSONArray;
  Track: TSynthTrack;
  Setting: TSynthSetting;
  PartInstrument: TSynthInstrument;
begin
  Result := NoneFound;
  Peak := PeakSection(Piece);
  if (Peak < 0) or (Variant > 1) then Exit;
  PeakName := Piece.Score.Sections[Peak].Name;
  Names := nil;
  if Variant = 0 then
  begin
    Drums := nil;
    NotHats := nil;
    for TrackPos := 0 to High(Piece.Score.Tracks) do
    begin
      Track := Piece.Score.Tracks[TrackPos];
      if not IsBeatDrum(Track) or not PlaysIn(Track, Peak) then Continue;
      AddText(Drums, Track.Name);
      if not IsIn(Track.Instrument.Name, csHatDrums) then AddText(NotHats, Track.Name);
    end;
    if Length(NotHats) > 0 then Drums := NotHats;
    Ops := TJSONArray.Create;
    for TrackPos := 0 to High(Drums) do
    begin
      Spec := TrackSpecOf(Piece, Drums[TrackPos]);
      Own := ObjectMember(ObjectMember(Spec, 'sections'), PeakName);
      OwnVolume := ObjectMember(Own, 'volume');
      if OwnVolume <> nil then
      begin
        if not NumberOf(OwnVolume, Present) then Continue;
      end
      else if ObjectMember(Spec, 'volume') = nil then Present := 0
      else if not NumberOf(ObjectMember(Spec, 'volume'), Present) then Continue;
      Ops.Add(SynthSetOp('tracks.' + Drums[TrackPos] + '.sections.' + PeakName + '.volume', RoundedFloatJSON(Present + 2.0, 2)));
      AddText(Names, Drums[TrackPos]);
    end;
    if Ops.Count = 0 then
    begin
      Ops.Free;
      Exit;
    end;
    Exit(Found('lift', 'stronger ' + PeakName + ': ' + NamesText(Names) + ' +2 dB there', Ops));
  end;
  Ops := TJSONArray.Create;
  for TrackPos := 0 to High(Piece.Score.Tracks) do
  begin
    Track := Piece.Score.Tracks[TrackPos];
    if not IsChordPad(Track) then Continue;
    SettingPos := Track.Instrument.SettingIndex('tone');
    PartPos := SynthPartPos(Track, Peak);
    if (SettingPos < 0) or (PartPos < 0) then Continue;
    Setting := Track.Instrument.Settings[SettingPos];
    PartInstrument := SynthPartInstrument(Track, Track.Parts[PartPos]);
    if PartInstrument.SettingIndex('tone') < 0 then Continue;
    Present := PartInstrument.SettingValue(Track.Parts[PartPos].Settings, 'tone');
    NewTone := Clamp(RoundHz(Present * 1.5), Setting.Low, Setting.High);
    if NewTone - Present >= 1 then
    begin
      Ops.Add(SynthSetOp('tracks.' + Track.Name + '.sections.' + PeakName + '.settings.tone', TJSONFloatNumber.Create(NewTone)));
      AddText(Names, Track.Name + ' tone ' + SynthShortText(Present) + ' ' + csArrow + ' ' + SynthShortText(NewTone));
    end;
  end;
  if Ops.Count = 0 then
  begin
    Ops.Free;
    Exit;
  end;
  Result := Found('lift', 'the ' + PeakName + ' opens up: ' + SynthJoinNames(Names) + ' there', Ops);
end;

// _one_section: the bars of a score written with bars: (one section), else 0.
function OneSectionBars(const Piece: TVariationPiece): integer;
begin
  Result := 0;
  if (Piece.Data.Find('sections') = nil) and (Length(Piece.Score.Sections) = 1) then
    Result := SynthScoreBars(Piece.Score);
end;

function VolumeCurveJSON(const Bars: array of integer; const Levels: array of Double): TJSONArray;
var
  PointPos: integer;
begin
  Result := TJSONArray.Create;
  for PointPos := 0 to High(Bars) do
    Result.Add(TJSONArray.Create([TJSONIntegerNumber.Create(Bars[PointPos]), TJSONFloatNumber.Create(Levels[PointPos])]));
end;

{ build_in: in a one-section piece, the drums build in over its first half (a volume curve from
  18 dB under to their level); Variant 1: the bass too. }
function BuildIn(const Piece: TVariationPiece; Variant: integer): TVariationFound;
var
  Bars, Half, TrackPos: integer;
  Chosen: TStringArray;
  Volume: Double;
  Track: TSynthTrack;
  Ops: TJSONArray;
begin
  Result := NoneFound;
  Bars := OneSectionBars(Piece);
  if (Bars < 8) or (Variant > 1) then Exit;
  Half := Bars div 2;
  Chosen := nil;
  for TrackPos := 0 to High(Piece.Score.Tracks) do
    if IsBeatDrum(Piece.Score.Tracks[TrackPos]) and PlainVolumeOf(Piece, Piece.Score.Tracks[TrackPos].Name, Volume) then
      AddText(Chosen, Piece.Score.Tracks[TrackPos].Name);
  if Variant = 1 then
    for TrackPos := 0 to High(Piece.Score.Tracks) do
    begin
      Track := Piece.Score.Tracks[TrackPos];
      if (Track.Instrument.Kind = sikNote) and IsBass(Track) and PlainVolumeOf(Piece, Track.Name, Volume) then
        AddText(Chosen, Track.Name);
    end;
  if (Length(Chosen) = 0) or (Length(Chosen) = Length(Piece.Score.Tracks)) then Exit;
  Ops := TJSONArray.Create;
  for TrackPos := 0 to High(Chosen) do
  begin
    PlainVolumeOf(Piece, Chosen[TrackPos], Volume);
    Ops.Add(SynthSetOp('tracks.' + Chosen[TrackPos] + '.volume',
      VolumeCurveJSON([0, Half], [RoundedValue(Volume - 18, 2), Volume])));
  end;
  Result := Found('build', NamesText(Chosen) + ' ' + VerbOf(Chosen, 'builds', 'build') + ' in over bars 1' + csEnDash +
    IntToStr(Half) + ' (from 18 dB under)', Ops);
end;

// breathe: in a one-section piece, the pads dip 5 dB to the middle of the loop and come back.
function Breathe(const Piece: TVariationPiece; Variant: integer): TVariationFound;
var
  Bars, TrackPos: integer;
  Pads: TStringArray;
  Volume: Double;
  Ops: TJSONArray;
begin
  Result := NoneFound;
  Bars := OneSectionBars(Piece);
  if (Bars < 4) or (Variant > 0) then Exit;
  Pads := nil;
  for TrackPos := 0 to High(Piece.Score.Tracks) do
    if IsChordPad(Piece.Score.Tracks[TrackPos]) and PlainVolumeOf(Piece, Piece.Score.Tracks[TrackPos].Name, Volume) then
      AddText(Pads, Piece.Score.Tracks[TrackPos].Name);
  if Length(Pads) = 0 then Exit;
  Ops := TJSONArray.Create;
  for TrackPos := 0 to High(Pads) do
  begin
    PlainVolumeOf(Piece, Pads[TrackPos], Volume);
    Ops.Add(SynthSetOp('tracks.' + Pads[TrackPos] + '.volume',
      VolumeCurveJSON([0, Bars div 2, Bars], [Volume, RoundedValue(Volume - 5, 2), Volume])));
  end;
  Result := Found('breathe', NamesText(Pads) + ' ' + VerbOf(Pads, 'breathes', 'breathe') + ': ' + csMinusSign +
    '5 dB at bar ' + IntToStr(Bars div 2 + 1) + ' and back', Ops);
end;

// ----- choosing four ---------------------------------------------------------------------------

function OperatorList(const Items: array of TVariationOperator): TVariationOperators;
var
  ItemPos: integer;
begin
  Result := nil;
  SetLength(Result, Length(Items));
  for ItemPos := 0 to High(Items) do Result[ItemPos] := Items[ItemPos];
end;

// The operators of Kind, in the order a batch tries them (OPERATORS).
function KindOperators(const Kind: string): TVariationOperators;
begin
  if Kind = 'harmony' then Result := OperatorList([voRevoice, voSubstitute, voInvert, voReseed])
  else if Kind = 'pattern' then Result := OperatorList([voRotate, voReaccent, voSwapDegrees, voHatTouch])
  else if Kind = 'mix' then Result := OperatorList([voTone, voBalance])
  else Result := OperatorList([voSparserIntro, voStrongerLift, voBuildIn, voBreathe]);
end;

function RunOperator(Which: TVariationOperator; const Piece: TVariationPiece; Variant: integer): TVariationFound;
begin
  case Which of
    voRevoice: Result := Revoice(Piece, Variant);
    voSubstitute: Result := Substitute(Piece, Variant);
    voInvert: Result := Invert(Piece, Variant);
    voReseed: Result := Reseed(Piece, Variant);
    voRotate: Result := Rotate(Piece, Variant);
    voReaccent: Result := Reaccent(Piece, Variant);
    voSwapDegrees: Result := SwapDegrees(Piece, Variant);
    voHatTouch: Result := HatTouch(Piece, Variant);
    voTone: Result := Tone(Piece, Variant);
    voBalance: Result := Balance(Piece, Variant);
    voSparserIntro: Result := SparserIntro(Piece, Variant);
    voStrongerLift: Result := StrongerLift(Piece, Variant);
    voBuildIn: Result := BuildIn(Piece, Variant);
  else
    Result := Breathe(Piece, Variant);
  end;
end;

function SynthIsVariationKind(const Kind: string): boolean;
begin
  Result := IsIn(Kind, csSynthVariationKinds);
end;

// The same data as render_key sees it: json.dumps(sort_keys=True), so key order aside.
function SameDataAnyKeyOrder(A, B: TJSONData): boolean;
var
  ItemPos: integer;
  Other: TJSONData;
begin
  if (A = nil) or (B = nil) then Exit(A = B);
  if A.JSONType <> B.JSONType then Exit(False);
  case A.JSONType of
    jtNumber: Result := SynthNumberRepr(A) = SynthNumberRepr(B);
    jtString: Result := A.AsString = B.AsString;
    jtBoolean: Result := A.AsBoolean = B.AsBoolean;
    jtNull: Result := True;
    jtArray:
      begin
        if A.Count <> B.Count then Exit(False);
        for ItemPos := 0 to A.Count - 1 do
          if not SameDataAnyKeyOrder(A.Items[ItemPos], B.Items[ItemPos]) then Exit(False);
        Result := True;
      end;
    jtObject:
      begin
        if A.Count <> B.Count then Exit(False);
        for ItemPos := 0 to A.Count - 1 do
        begin
          Other := TJSONObject(B).Find(TJSONObject(A).Names[ItemPos]);
          if (Other = nil) or not SameDataAnyKeyOrder(A.Items[ItemPos], Other) then Exit(False);
        end;
        Result := True;
      end;
  else
    Result := False;
  end;
end;

// _piece: the score read and checked; refused with the original's sentence when it has problems.
function ReadPiece(const ScoreText: string): TVariationPiece;
var
  Problems: TJSONArray;
  Problem: TJSONObject;
begin
  Result := Default(TVariationPiece);
  Problems := SynthScoreTextProblems(ScoreText, Result.Score);
  if Problems <> nil then
  try
    Problem := TJSONObject(Problems.Items[0]);
    raise ESynthVariationRefused.Create('variations: the score has problems to fix first (' +
      SynthJSONBytes(Problem.Get('place', '')) + ': ' + SynthJSONBytes(Problem.Get('sentence', '')) + ')');
  finally
    Problems.Free;
  end;
  Result.Text := ScoreText;
  Result.Data := TJSONObject(SynthParseScoreJSON(ScoreText));
end;

{ _candidates: every valid candidate of Kind with its text, each operator's first variant, then
  their second ones, ..., turned by Shuffle so each shuffle starts from another one. }
function Candidates(const Piece: TVariationPiece; const Kind: string; Shuffle: integer): TSynthVariations;
var
  Operators: TVariationOperators;
  Variant, OperatorPos, Turn, ItemPos, Count: integer;
  Offer: TVariationFound;
  NewText: string;
  Problems: TJSONArray;
  Score: TSynthScore;
  NewData: TJSONData;
  IsKnown: boolean;
  Pool: TSynthVariations;
begin
  Pool := nil;
  Operators := KindOperators(Kind);
  for Variant := 0 to csVariants - 1 do
    for OperatorPos := 0 to High(Operators) do
    begin
      try
        Offer := RunOperator(Operators[OperatorPos], Piece, Variant);
      except
        on E: Exception do begin if IsFault(E) then raise; Offer := NoneFound; end;
      end;
      if Offer.Ops = nil then Continue;
      try
        try
          NewText := SynthApplyEdits(Piece.Text, Offer.Ops).Text;
        except
          on E: Exception do begin if IsFault(E) then raise; Continue; end;
        end;
        Problems := SynthScoreTextProblems(NewText, Score);
        if Problems <> nil then
        begin
          Problems.Free;
          Continue;
        end;
        NewData := SynthParseScoreJSON(NewText);
        try
          if SameDataAnyKeyOrder(NewData, Piece.Data) then Continue;
        finally
          NewData.Free;
        end;
        IsKnown := False;
        for ItemPos := 0 to High(Pool) do IsKnown := IsKnown or (Pool[ItemPos].Text = NewText);
        if IsKnown then Continue;
        Count := Length(Pool);
        SetLength(Pool, Count + 1);
        Pool[Count].Kind := Kind;
        Pool[Count].Name := Offer.Name;
        Pool[Count].LabelText := Offer.LabelText;
        Pool[Count].OpsJSON := SynthCompactJSONText(Offer.Ops);
        Pool[Count].Text := NewText;
      finally
        Offer.Ops.Free;
      end;
    end;
  Result := nil;
  SetLength(Result, Length(Pool));
  if Length(Pool) = 0 then Exit;
  Turn := Shuffle mod Length(Pool);
  for ItemPos := 0 to High(Pool) do Result[ItemPos] := Pool[(ItemPos + Turn) mod Length(Pool)];
end;

procedure CheckShuffle(Shuffle: integer);
begin
  if (Shuffle < 0) or (Shuffle > csSynthMaxShuffle) then
    raise ESynthVariationRefused.Create('variations: shuffle is a counter from 0 to ' + IntToStr(csSynthMaxShuffle));
end;

function SynthVariationCandidates(const ScoreText, Kind: string; Shuffle: integer): TSynthVariations;
var
  Piece: TVariationPiece;
begin
  CheckShuffle(Shuffle);
  if not SynthIsVariationKind(Kind) then
    raise ESynthVariationRefused.Create('variations: no kind ' + SynthQuoted(Kind) + ' (' +
      SynthJoinNames(csSynthVariationKinds) + ')');
  Piece := ReadPiece(ScoreText);
  try
    Result := Candidates(Piece, Kind, Shuffle);
  finally
    Piece.Data.Free;
  end;
end;

function SynthMakeVariations(const ScoreText: string; Shuffle: integer; const First: string;
  Count: integer): TSynthVariations;
var
  Piece: TVariationPiece;
  Kinds, Seen: TStringArray;
  Pools: array of TSynthVariations;
  KindPos, RoundPos, Rounds, Chosen: integer;
begin
  Result := nil;
  CheckShuffle(Shuffle);
  Piece := ReadPiece(ScoreText);
  try
    Kinds := nil;
    if SynthIsVariationKind(First) then AddText(Kinds, First);
    for KindPos := 0 to High(csSynthVariationKinds) do
      if csSynthVariationKinds[KindPos] <> First then AddText(Kinds, csSynthVariationKinds[KindPos]);
    SetLength(Pools, Length(Kinds));
    Rounds := 0;
    for KindPos := 0 to High(Kinds) do
    begin
      Pools[KindPos] := Candidates(Piece, Kinds[KindPos], Shuffle);
      Rounds := Max(Rounds, Length(Pools[KindPos]));
    end;
  finally
    Piece.Data.Free;
  end;
  Seen := nil;
  AddText(Seen, ScoreText);
  Chosen := 0;
  for RoundPos := 0 to Rounds - 1 do
    for KindPos := 0 to High(Kinds) do
      if (Chosen < Count) and (RoundPos < Length(Pools[KindPos])) and not IsIn(Pools[KindPos][RoundPos].Text, Seen) then
      begin
        SetLength(Result, Chosen + 1);
        Result[Chosen] := Pools[KindPos][RoundPos];
        AddText(Seen, Result[Chosen].Text);
        Inc(Chosen);
      end;
end;

end.
