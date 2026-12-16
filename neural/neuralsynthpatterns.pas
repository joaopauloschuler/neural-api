(*
neuralsynthpatterns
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

// The step-pattern language of Synth scores: one bar per '|', each bar split
// into equal steps, one symbol per step. x X o hits (on a pitched instrument the
// chord's bass), . rest, - hold, * the chord, 1-9 chord degrees, v1-v9 voicing
// notes, note names (A4), + joins notes into one step, ! accent, ? soft, ' and ,
// octaves. A track's steps also take marks [...] (dynamics, hairpins < >, fp,
// sfz, settings, default) and slurs ( ... ).
// A refusal raises ESynthNotation (neuralsynththeory) without its place.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthpatterns;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}
{$Q-}{$R-}
// Float literals as Double: beside integers only (1.0 / HarmonicPos) FPC computes in Single.
{$MINFPCONSTPREC 64}

interface

uses
  Classes, SysUtils, Math, neuralsynththeory;

const
  // Gain of an accented and a soft hit against a normal one.
  csSynthAccentGain = 1.5;
  csSynthSoftGain = 0.5;
  // sfz: dB above the level in force at the note's start.
  csSynthSfzDb = 7.0;
  // The range of a dynamic written as a number of dB.
  csSynthDynamicLowDb = -40.0;
  csSynthDynamicHighDb = 12.0;
  // Dynamic marks in dB against an unmarked note (mf).
  csSynthDynamicNames: array[0..7] of string = ('ppp', 'pp', 'p', 'mp', 'mf', 'f', 'ff', 'fff');
  csSynthDynamicDb: array[0..7] of Double = (-20, -15, -10, -5, 0, 4, 7, 10);

type
  TSynthStepKind = (sskRest, sskHold, sskHit, sskChord, sskDegree, sskVoice, sskNote, sskStack);
  // The kinds of token of a steps text (patterns.py _TOKEN's groups).
  TSynthStepTokenKind = (sstBar, sstMark, sstSlur, sstNote, sstDegree, sstVoice, sstChar, sstPlus, sstSpace);

  { One note of a stack (C4+E4+G4): a degree, a voicing note or a note. }
  // Coded by Claude (AI).
  TSynthStackNote = record
    Kind: TSynthStepKind;
    Value: integer;
    Octaves: integer;
  end;

  { An instrument setting that a mark set: its name and value. }
  // Coded by Claude (AI).
  TSynthSettingChange = record
    Name: string;
    Value: Double;
  end;
  TSynthSettingChanges = array of TSynthSettingChange;

  { One step. Value: the degree, voicing note (1-based) or MIDI number; Marked:
    written with X, o, ! or ? (an accent pattern leaves it alone); Level and
    LevelEnd: dB at its start and end (0 unmarked); Burst: dB above Level at the
    start (fp, sfz); Slur: not attacked again; Marks: the setting items written
    before it; Changes: settings in force that a mark set (the score reader fills them). }
  // Coded by Claude (AI).
  TSynthStep = record
    Kind: TSynthStepKind;
    Value: integer;
    Octaves: integer;
    Gain: Double;
    Marked: boolean;
    Stack: array of TSynthStackNote;
    Level: Double;
    LevelEnd: Double;
    Burst: Double;
    Slur: boolean;
    Marks: TStringArray;
    Changes: TSynthSettingChanges;
  end;
  TSynthBar = array of TSynthStep;
  TSynthPattern = array of TSynthBar;

// Whether the step sounds (not a rest or a hold).
function SynthStepSounds(const Step: TSynthStep): boolean;
// Whether the step names a pitch (a drum cannot play it): x' (the bass an octave up) does.
function SynthStepPitched(const Step: TSynthStep): boolean;
// Whether a step of the pattern names a pitch.
function SynthPatternPitched(const Pattern: TSynthPattern): boolean;
// A copy whose bars and steps can be changed without changing Pattern (dynamic
// arrays are shared on assignment).
function SynthCopyPattern(const Pattern: TSynthPattern): TSynthPattern;
// A pattern from one text or a JSON-like list of texts joined with ' | '.
// LeadHold: it may start with '-'; Expressive: marks and slurs are read.
function SynthParseSteps(const Text: string; LeadHold: boolean = False; Expressive: boolean = False): TSynthPattern;
// '3+3+2' as group lengths (each at least 1, at most 9 digits after leading zeros).
function SynthParseAccent(const Text: string): TSynthIntegerArray;
// The steps of one round of the groups (Int64: many long groups do not wrap).
function SynthAccentCycle(const Groups: TSynthIntegerArray): Int64;
// The groups as written: '3+3+2'.
function SynthAccentText(const Groups: TSynthIntegerArray): string;
// Whether the groups fill a bar of StepCount steps a whole number of times.
function SynthAccentFits(const Groups: TSynthIntegerArray; StepCount: integer): boolean;
// Whether step StepPos of a bar of StepCount steps is accented by Groups;
// False for all when the groups do not fill the bar.
function SynthAccented(const Groups: TSynthIntegerArray; StepCount, StepPos: integer): boolean;
// Whether Item matches [a-z][a-z0-9_]*(-[a-z0-9_]+)*(=[^\s=\[\]]+)? (a setting item).
function SynthIsSettingItem(const Item: string): boolean;
{ The step token (patterns.py _TOKEN) at byte At of Text: its kind, its end (excluded) and the digit of
  a degree or voicing note; False when no token starts there. }
function SynthMatchStepToken(const Text: string; At: integer; out Kind: TSynthStepTokenKind; out EndPos: integer;
  out Digit: char): boolean;

implementation

function SynthStepSounds(const Step: TSynthStep): boolean;
begin
  Result := not (Step.Kind in [sskRest, sskHold]);
end;

function SynthStepPitched(const Step: TSynthStep): boolean;
begin
  Result := (Step.Kind in [sskChord, sskDegree, sskNote, sskVoice, sskStack]) or ((Step.Kind = sskHit) and (Step.Octaves <> 0));
end;

function SynthPatternPitched(const Pattern: TSynthPattern): boolean;
var
  BarPos, StepPos: integer;
begin
  Result := False;
  for BarPos := 0 to High(Pattern) do
    for StepPos := 0 to High(Pattern[BarPos]) do
      if SynthStepPitched(Pattern[BarPos][StepPos]) then Exit(True);
end;

function SynthCopyPattern(const Pattern: TSynthPattern): TSynthPattern;
var
  BarPos: integer;
begin
  Result := nil;
  SetLength(Result, Length(Pattern));
  for BarPos := 0 to High(Pattern) do Result[BarPos] := Copy(Pattern[BarPos]);
end;

function NewStep(Kind: TSynthStepKind; Value: integer = 0; Octaves: integer = 0; Gain: Double = 1.0; Marked: boolean = False): TSynthStep;
begin
  Result := Default(TSynthStep);
  Result.Kind := Kind;
  Result.Value := Value;
  Result.Octaves := Octaves;
  Result.Gain := Gain;
  Result.Marked := Marked;
end;

function DynamicIndex(const Text: string): integer;
var
  NamePos: integer;
begin
  Result := -1;
  for NamePos := 0 to High(csSynthDynamicNames) do
    if csSynthDynamicNames[NamePos] = Text then Exit(NamePos);
end;

// [+-]\d+(\.\d+)?
function IsSignedNumber(const Text: string): boolean;
var
  CharPos, DigitStart: integer;
begin
  Result := False;
  if (Length(Text) < 2) or not (Text[1] in ['+', '-']) then Exit;
  CharPos := 2;
  DigitStart := CharPos;
  while (CharPos <= Length(Text)) and (Text[CharPos] in ['0'..'9']) do Inc(CharPos);
  if CharPos = DigitStart then Exit;
  if CharPos > Length(Text) then Exit(True);
  if Text[CharPos] <> '.' then Exit;
  Inc(CharPos);
  DigitStart := CharPos;
  while (CharPos <= Length(Text)) and (Text[CharPos] in ['0'..'9']) do Inc(CharPos);
  Result := (CharPos > DigitStart) and (CharPos > Length(Text));
end;

function SynthIsSettingItem(const Item: string): boolean;
var
  CharPos, PartStart: integer;
begin
  Result := False;
  if (Item = '') or not (Item[1] in ['a'..'z']) then Exit;
  CharPos := 2;
  while (CharPos <= Length(Item)) and (Item[CharPos] in ['a'..'z', '0'..'9', '_']) do Inc(CharPos);
  while (CharPos <= Length(Item)) and (Item[CharPos] = '-') do
  begin
    Inc(CharPos);
    PartStart := CharPos;
    while (CharPos <= Length(Item)) and (Item[CharPos] in ['a'..'z', '0'..'9', '_']) do Inc(CharPos);
    if CharPos = PartStart then Exit;
  end;
  if CharPos > Length(Item) then Exit(True);
  if Item[CharPos] <> '=' then Exit;
  Inc(CharPos);
  PartStart := CharPos;
  while (CharPos <= Length(Item)) and (SynthSpaceAt(Item, CharPos) = 0) and not (Item[CharPos] in ['=', '[', ']']) do Inc(CharPos);
  Result := (CharPos > PartStart) and (CharPos > Length(Item));
end;

type
  // A step under an open hairpin: its place and its start and end in bars.
  TUnderHairpin = record
    BarPos, StepPos: integer;
    StartAt, EndAt: Double;
  end;

  { The dynamics of a pattern while it is read: the level in force and an open hairpin. }
  // Coded by Claude (AI).
  TPatternDynamics = record
    Text: string;
    Level: Double;
    HairpinOpen: boolean;
    HairpinAt, HairpinFirst: Double;
    HairpinSign: char;
    Under: array of TUnderHairpin;
  end;

procedure DynamicsFail(const Dynamics: TPatternDynamics; const Message: string);
begin
  raise ESynthNotation.Create(Message + ' in ' + SynthQuoted(Dynamics.Text));
end;

function SignedDb(Value: Double): string;
begin
  if Value >= 0 then Result := '+' + SynthNumberText(Value) else Result := SynthNumberText(Value);
end;

// A level written at At (bars): an open hairpin ends there.
procedure DynamicsArrive(var Dynamics: TPatternDynamics; var Bars: TSynthPattern; At, Level: Double; const Item: string);
var
  UnderPos: integer;
  Other: char;
  Verb: string;
begin
  if Dynamics.HairpinOpen then
  begin
    if At <= Dynamics.HairpinAt then
      DynamicsFail(Dynamics, '[' + Item + '] stands on the step where the hairpin ''' + Dynamics.HairpinSign +
        ''' begins: write it where the hairpin ends');
    if (Level = Dynamics.HairpinFirst) or ((Level > Dynamics.HairpinFirst) <> (Dynamics.HairpinSign = '<')) then
    begin
      if Dynamics.HairpinSign = '<' then begin Other := '>'; Verb := 'grows'; end else begin Other := '<'; Verb := 'falls'; end;
      DynamicsFail(Dynamics, 'the hairpin ''' + Dynamics.HairpinSign + ''' ' + Verb + ', but it runs from ' + SignedDb(Dynamics.HairpinFirst) +
        ' dB to [' + Item + '] (' + SignedDb(Level) + ' dB): write ''' + Other + ''' or another level');
    end;
    for UnderPos := 0 to High(Dynamics.Under) do
      with Dynamics.Under[UnderPos] do
      begin
        Bars[BarPos][StepPos].Level := Dynamics.HairpinFirst + (Level - Dynamics.HairpinFirst) * (StartAt - Dynamics.HairpinAt) / (At - Dynamics.HairpinAt);
        Bars[BarPos][StepPos].LevelEnd := Dynamics.HairpinFirst + (Level - Dynamics.HairpinFirst) * (EndAt - Dynamics.HairpinAt) / (At - Dynamics.HairpinAt);
      end;
    Dynamics.HairpinOpen := False;
    Dynamics.Under := nil;
  end;
  Dynamics.Level := Level;
end;

// One item of a mark at At (bars): False when it is no dynamic (a setting item),
// else True with the burst in dB it gives the note it stands before.
function DynamicsRead(var Dynamics: TPatternDynamics; var Bars: TSynthPattern; const Item: string; At: Double;
  Sounding: boolean; out Burst: Double): boolean;
const
  csLoudNames: array[0..3] of string = ('fff', 'ff', 'f', 'mf');
  csSoftNames: array[0..3] of string = ('ppp', 'pp', 'p', 'mp');
var
  LoudPos, SoftPos, LoudIndex, SoftIndex: integer;
  LevelText: string;
  Hairpin: char;
  LevelDb: Double;
begin
  Burst := 0;
  // fp-like marks: (fff|ff|f|mf)(ppp|pp|p|mp)
  LoudIndex := -1;
  SoftIndex := -1;
  for LoudPos := 0 to High(csLoudNames) do
    if Copy(Item, 1, Length(csLoudNames[LoudPos])) = csLoudNames[LoudPos] then
      for SoftPos := 0 to High(csSoftNames) do
        if Copy(Item, Length(csLoudNames[LoudPos]) + 1, MaxInt) = csSoftNames[SoftPos] then
        begin
          LoudIndex := DynamicIndex(csLoudNames[LoudPos]);
          SoftIndex := DynamicIndex(csSoftNames[SoftPos]);
        end;
  if (LoudIndex >= 0) or (Item = 'sfz') then
  begin
    if not Sounding then
      DynamicsFail(Dynamics, '[' + Item + '] shapes the start of a note: write it before a note or hit, not before ''-'', ''.'' or the end');
    if Item = 'sfz' then
    begin
      if Dynamics.HairpinOpen then
        DynamicsFail(Dynamics, '[sfz] under the hairpin ''' + Dynamics.HairpinSign + ''': give the level the hairpin reaches first (e.g. [f sfz])');
      Burst := csSynthSfzDb;
      Exit(True);
    end;
    DynamicsArrive(Dynamics, Bars, At, csSynthDynamicDb[LoudIndex], Item);
    Dynamics.Level := csSynthDynamicDb[SoftIndex];
    Burst := csSynthDynamicDb[LoudIndex] - csSynthDynamicDb[SoftIndex];
    Exit(True);
  end;
  // (level)?(hairpin)?
  LevelText := Item;
  Hairpin := #0;
  if (LevelText <> '') and (LevelText[Length(LevelText)] in ['<', '>']) then
  begin
    Hairpin := LevelText[Length(LevelText)];
    Delete(LevelText, Length(LevelText), 1);
  end;
  if (Item = '') or not ((LevelText = '') or (DynamicIndex(LevelText) >= 0) or IsSignedNumber(LevelText)) then Exit(False);
  if LevelText <> '' then
  begin
    if DynamicIndex(LevelText) >= 0 then
      LevelDb := csSynthDynamicDb[DynamicIndex(LevelText)]
    else if not SynthReadNumber(LevelText, LevelDb) then
      LevelDb := Infinity;
    if (LevelDb < csSynthDynamicLowDb) or (LevelDb > csSynthDynamicHighDb) then
      DynamicsFail(Dynamics, '[' + Item + ']: a dynamic in dB is from ' + SynthNumberText(csSynthDynamicLowDb) + ' to ' + SignedDb(csSynthDynamicHighDb));
    DynamicsArrive(Dynamics, Bars, At, LevelDb, Item);
  end;
  if Hairpin <> #0 then
  begin
    if Dynamics.HairpinOpen then
      DynamicsFail(Dynamics, '[' + Item + ']: the hairpin ''' + Dynamics.HairpinSign + ''' before it has no end yet: write the level it reaches first (e.g. [f ' +
        Hairpin + '])');
    Dynamics.HairpinOpen := True;
    Dynamics.HairpinAt := At;
    Dynamics.HairpinFirst := Dynamics.Level;
    Dynamics.HairpinSign := Hairpin;
  end;
  Result := True;
end;

// The step Bars[BarPos][StepPos] from StartAt to EndAt (bars) gets the level in force.
procedure DynamicsCover(var Dynamics: TPatternDynamics; var Bars: TSynthPattern; BarPos, StepPos: integer; StartAt, EndAt: Double);
var
  UnderCount: integer;
begin
  if Dynamics.Level <> 0 then
  begin
    Bars[BarPos][StepPos].Level := Dynamics.Level;
    Bars[BarPos][StepPos].LevelEnd := Dynamics.Level;
  end;
  if Dynamics.HairpinOpen then
  begin
    UnderCount := Length(Dynamics.Under);
    SetLength(Dynamics.Under, UnderCount + 1);
    Dynamics.Under[UnderCount].BarPos := BarPos;
    Dynamics.Under[UnderCount].StepPos := StepPos;
    Dynamics.Under[UnderCount].StartAt := StartAt;
    Dynamics.Under[UnderCount].EndAt := EndAt;
  end;
end;

// The dynamics among the steps' marks, resolved in place: each step gets its
// level at start and end and its burst; Marks keep the items that are no dynamics.
procedure ReadDynamics(var Bars: TSynthPattern; const Trailing: TStringArray; const Text: string);
var
  Dynamics: TPatternDynamics;
  BarPos, StepPos, ItemPos, KeptCount: integer;
  StartAt, EndAt, Burst, TotalBurst: Double;
  Kept, Marks: TStringArray;
  Item: string;
begin
  Dynamics := Default(TPatternDynamics);
  Dynamics.Text := Text;
  for BarPos := 0 to High(Bars) do
    for StepPos := 0 to High(Bars[BarPos]) do
    begin
      StartAt := BarPos + StepPos / Length(Bars[BarPos]);
      EndAt := BarPos + (StepPos + 1) / Length(Bars[BarPos]);
      Kept := nil;
      KeptCount := 0;
      TotalBurst := 0;
      Marks := Bars[BarPos][StepPos].Marks;
      for ItemPos := 0 to High(Marks) do
      begin
        Item := Marks[ItemPos];
        if not DynamicsRead(Dynamics, Bars, Item, StartAt, SynthStepSounds(Bars[BarPos][StepPos]), Burst) then
        begin
          if not SynthIsSettingItem(Item) then
            DynamicsFail(Dynamics, '[' + Item + '] is not a mark: write a dynamic (pp p mp mf f ff, -6, p<, fp, sfz), a setting (stroke=pizzicato) or default');
          SetLength(Kept, KeptCount + 1);
          Kept[KeptCount] := Item;
          Inc(KeptCount);
        end
        else
          TotalBurst := TotalBurst + Burst;
      end;
      if Length(Marks) > 0 then
      begin
        Bars[BarPos][StepPos].Marks := Kept;
        Bars[BarPos][StepPos].Burst := TotalBurst;
      end;
      DynamicsCover(Dynamics, Bars, BarPos, StepPos, StartAt, EndAt);
    end;
  for ItemPos := 0 to High(Trailing) do
    if not DynamicsRead(Dynamics, Bars, Trailing[ItemPos], Length(Bars), False, Burst) then
      DynamicsFail(Dynamics, '[' + Trailing[ItemPos] + '] at the end belongs to no step: only a dynamic that ends a hairpin may stand there');
  if Dynamics.HairpinOpen then
    DynamicsFail(Dynamics, 'the hairpin ''' + Dynamics.HairpinSign + ''' has no end: write the level it reaches in a mark after it ' +
      '(e.g. [f]; it may stand at the very end)');
end;

function SynthParseSteps(const Text: string; LeadHold: boolean; Expressive: boolean): TSynthPattern;
var
  Bars: TSynthPattern;
  Pending: TStringArray;
  CharPos, TokenStart, BarCount, StepCount, SlurredCount, OctaveCount, ItemPos: integer;
  Joining, SlurOpen, HasStep: boolean;
  Step, Before: TSynthStep;
  Symbol, Hint, Body, Token: string;
  Items: TStringArray;
  Modifier: char;
  Quoted: string;

  procedure Fail(const Message: string);
  begin
    raise ESynthNotation.Create(Message);
  end;

  // ' and , after a symbol: octaves up minus down.
  function ReadOctaves(out Written: string): integer;
  begin
    Result := 0;
    Written := '';
    while (CharPos <= Length(Text)) and (Text[CharPos] in ['''', ',']) do
    begin
      if Text[CharPos] = '''' then Inc(Result) else Dec(Result);
      Written := Written + Text[CharPos];
      Inc(CharPos);
    end;
  end;

  function ReadModifier: char;
  begin
    Result := #0;
    if (CharPos <= Length(Text)) and (Text[CharPos] in ['!', '?']) then
    begin
      Result := Text[CharPos];
      Inc(CharPos);
    end;
  end;

  procedure ApplyModifier(var Target: TSynthStep; Mark: char; DefaultGain: Double);
  begin
    if Mark = '!' then begin Target.Gain := csSynthAccentGain; Target.Marked := True; end
    else if Mark = '?' then begin Target.Gain := csSynthSoftGain; Target.Marked := True; end
    else begin Target.Gain := DefaultGain; Target.Marked := DefaultGain <> 1.0; end;
  end;

  function LastStepKind: TSynthStepKind;
  begin
    Result := Bars[BarCount - 1][High(Bars[BarCount - 1])].Kind;
  end;

  procedure AddStep(const NewOne: TSynthStep);
  begin
    StepCount := Length(Bars[BarCount - 1]);
    SetLength(Bars[BarCount - 1], StepCount + 1);
    Bars[BarCount - 1][StepCount] := NewOne;
  end;

  procedure AddStackNote(var Target: TSynthStep; const Part: TSynthStep);
  var
    PartCount: integer;
  begin
    PartCount := Length(Target.Stack);
    SetLength(Target.Stack, PartCount + 1);
    Target.Stack[PartCount].Kind := Part.Kind;
    Target.Stack[PartCount].Value := Part.Value;
    Target.Stack[PartCount].Octaves := Part.Octaves;
  end;

  // Before+After as one stack; a marked part sets the stack's gain.
  function Joined(const First, After: TSynthStep): TSynthStep;
  begin
    Result := NewStep(sskStack);
    if First.Kind = sskStack then Result.Stack := Copy(First.Stack) else AddStackNote(Result, First);
    AddStackNote(Result, After);
    if After.Marked then begin Result.Gain := After.Gain; Result.Marked := True; end
    else if First.Marked then begin Result.Gain := First.Gain; Result.Marked := True; end
    else Result.Gain := 1.0;
    Result.Marks := First.Marks;
  end;

  procedure AddPending(const More: TStringArray);
  var
    MorePos, PendingCount: integer;
  begin
    for MorePos := 0 to High(More) do
    begin
      PendingCount := Length(Pending);
      SetLength(Pending, PendingCount + 1);
      Pending[PendingCount] := More[MorePos];
    end;
  end;

var
  FlatKinds: array of TSynthStepKind;
  FlatPos, BarPos, VoiceNumber: integer;
  OctaveText: string;
begin
  Quoted := SynthQuoted(Text);
  if SynthStrip(Text) = '' then
    Fail('write the steps as a string, e.g. "x... x... x... x..." (one bar of sixteenths)');
  Bars := nil;
  SetLength(Bars, 1);
  BarCount := 1;
  Pending := nil;
  Joining := False;
  SlurOpen := False;
  SlurredCount := 0;
  CharPos := 1;
  while CharPos <= Length(Text) do
  begin
    TokenStart := CharPos;
    Symbol := Text[CharPos];
    HasStep := False;
    Step := Default(TSynthStep);
    if SynthSpaceAt(Text, CharPos) > 0 then
    begin
      Inc(CharPos, SynthSpaceAt(Text, CharPos));
      Continue;
    end;
    // Marks and slurs: only in a track's steps, never after '+'.
    if (Symbol = '(') or (Symbol = ')') or ((Symbol = '[') and (Pos(']', Text, CharPos) > 0) and
      (Pos('[', Copy(Text, CharPos + 1, Pos(']', Text, CharPos) - CharPos - 1)) = 0)) then
    begin
      if Symbol = '[' then Token := Copy(Text, CharPos, Pos(']', Text, CharPos) - CharPos + 1) else Token := Symbol;
      if not Expressive then
        Fail(SynthQuoted(Token) + ' in ' + Quoted + ': marks and slurs belong to a track''s steps; here use x X o . - only');
      if Joining then
        Fail(SynthQuoted(Token) + ' after ''+'' in ' + Quoted + ': write a mark or a slur before the first note of a step, not inside it');
      CharPos := CharPos + Length(Token);
      if Symbol = '[' then
      begin
        Body := Copy(Token, 2, Length(Token) - 2);
        Items := SynthSplitWords(Body);
        if Length(Items) = 0 then
          Fail('an empty mark ''[]'' in ' + Quoted + ': write a dynamic ([p], [ff], [p <]), a setting ([stroke=pizzicato]) or [default]');
        AddPending(Items);
      end
      else if Symbol = '(' then
      begin
        if SlurOpen then
          Fail('''('' at ' + IntToStr(SynthCharIndex(Text, CharPos - 1)) + ' in ' + Quoted + ' inside a slur that is still open: close the first with '')''');
        SlurOpen := True;
        SlurredCount := 0;
      end
      else
      begin
        if not SlurOpen then
          Fail(''')'' at ' + IntToStr(SynthCharIndex(Text, CharPos - 1)) + ' in ' + Quoted + ' closes no slur: a slur is written (A4 - C5 -)');
        if SlurredCount < 2 then
        begin
          if SlurredCount = 1 then Hint := 'one note' else Hint := 'no note';
          Fail('the slur closed at ' + IntToStr(SynthCharIndex(Text, CharPos - 1)) + ' in ' + Quoted + ' holds ' + Hint + ': a slur joins two or more notes, (A4 - C5 -)');
        end;
        if Length(Pending) > 0 then
          Fail('[' + SynthJoinNames(Pending).Replace(', ', ' ') + '] before '')'' in ' + Quoted + ': write the mark after the '')''');
        SlurOpen := False;
      end;
      Continue;
    end;
    if Symbol = '+' then
    begin
      Inc(CharPos);
      if Joining or (Length(Bars[BarCount - 1]) = 0) or not (LastStepKind in [sskNote, sskDegree, sskVoice, sskStack]) then
        Fail('''+'' at ' + IntToStr(SynthCharIndex(Text, CharPos - 1)) + ' in ' + Quoted + ' must join two notes, degrees or voicing notes (e.g. v2+v3+v4, C4+E4)');
      Joining := True;
      Continue;
    end;
    if Symbol = '|' then
    begin
      Inc(CharPos);
      if Joining then
        Fail('''+'' before ''|'' in ' + Quoted + ': ''+'' joins two notes in one step');
      SetLength(Bars, BarCount + 1);
      Inc(BarCount);
      Continue;
    end;
    if (Symbol[1] in ['A'..'G']) and (CharPos + 1 <= Length(Text)) and
      ((Text[CharPos + 1] in ['0'..'9']) or ((Text[CharPos + 1] in ['#', 'b']) and (CharPos + 2 <= Length(Text)) and (Text[CharPos + 2] in ['0'..'9']))) then
    begin
      if Text[CharPos + 1] in ['0'..'9'] then Token := Copy(Text, CharPos, 2) else Token := Copy(Text, CharPos, 3);
      CharPos := CharPos + Length(Token);
      Step := NewStep(sskNote, SynthNoteNumber(Token));
      ApplyModifier(Step, ReadModifier, 1.0);
      HasStep := True;
    end
    else if Symbol[1] in ['1'..'9'] then
    begin
      Inc(CharPos);
      OctaveCount := ReadOctaves(OctaveText);
      Step := NewStep(sskDegree, Ord(Symbol[1]) - Ord('0'), OctaveCount);
      ApplyModifier(Step, ReadModifier, 1.0);
      HasStep := True;
    end
    else if (Symbol = 'v') and (CharPos + 1 <= Length(Text)) and (Text[CharPos + 1] in ['1'..'9']) then
    begin
      VoiceNumber := Ord(Text[CharPos + 1]) - Ord('0');
      CharPos := CharPos + 2;
      OctaveCount := ReadOctaves(OctaveText);
      Step := NewStep(sskVoice, VoiceNumber, OctaveCount);
      ApplyModifier(Step, ReadModifier, 1.0);
      HasStep := True;
    end
    else if Symbol[1] in ['x', 'X', 'o', '*', '.', '-'] then
    begin
      Inc(CharPos);
      OctaveCount := ReadOctaves(OctaveText);
      Modifier := ReadModifier;
      if (Symbol[1] in ['.', '-']) and (Modifier <> #0) then
        Fail(SynthQuoted(Symbol + Modifier) + ': only a hit can be accented (!) or soft (?)');
      if (Symbol[1] in ['.', '-', '*']) and (OctaveText <> '') then
        Fail(SynthQuoted(Symbol + OctaveText) + ': only a hit (x X o), a degree or a voicing note takes '' or , (an octave up or down)');
      case Symbol[1] of
        '.': Step := NewStep(sskRest);
        '-': Step := NewStep(sskHold);
        '*':
          begin
            Step := NewStep(sskChord);
            ApplyModifier(Step, Modifier, 1.0);
          end;
        'x', 'X', 'o':
          begin
            Step := NewStep(sskHit, 0, OctaveCount);
            if Symbol = 'x' then ApplyModifier(Step, Modifier, 1.0)
            else if Symbol = 'X' then ApplyModifier(Step, Modifier, csSynthAccentGain)
            else ApplyModifier(Step, Modifier, csSynthSoftGain);
          end;
      end;
      HasStep := True;
    end;
    if not HasStep then
    begin
      // The whole character (UTF-8), not its first byte.
      Symbol := Copy(Text, TokenStart, SynthCharLength(Text, TokenStart));
      Hint := '';
      if Symbol[1] in ['a'..'g'] then Hint := ' (notes start with a capital letter: A4, not a4)'
      else if Symbol = '0' then Hint := ' (a degree is one digit, 1 to 9; write 3'' for the tenth)'
      else if Symbol = 'v' then Hint := ' (a voicing note is v and one digit, v1 the lowest: v1 to v9)'
      else if Symbol[1] in ['[', ']'] then Hint := ' (a mark is closed by '']'' and holds no brackets: [p], [ff stroke=spiccato])';
      Hint := 'unknown symbol ' + SynthQuoted(Symbol) + ' at ' + IntToStr(SynthCharIndex(Text, TokenStart)) + ' in ' + Quoted + Hint +
        '; use x X o . - * 1-9 (degrees), v1-v9 (voicing notes), notes like A4, + to play notes together, | between bars';
      if Expressive then Hint := Hint + ', [..] for marks (dynamics, settings) and ( ) for a slur';
      Fail(Hint);
    end;
    if SlurOpen and (Joining or (Step.Kind in [sskRest, sskChord])) then
    begin
      if Step.Kind = sskRest then Hint := 'a rest' else Hint := 'a chord';
      Fail(Hint + ' inside the slur at ' + IntToStr(SynthCharIndex(Text, TokenStart)) + ' in ' + Quoted + ': a slur joins single notes; close it with '')'' before');
    end;
    if Joining then
    begin
      if not (Step.Kind in [sskNote, sskDegree, sskVoice]) then
        Fail(SynthQuoted(Symbol) + ' at ' + IntToStr(SynthCharIndex(Text, TokenStart)) + ' in ' + Quoted + ' cannot follow ''+'', which joins notes, degrees or ' +
          'voicing notes (e.g. v2+v3+v4, C4+E4)');
      Before := Bars[BarCount - 1][High(Bars[BarCount - 1])];
      Bars[BarCount - 1][High(Bars[BarCount - 1])] := Joined(Before, Step);
      Joining := False;
    end
    else
    begin
      if Length(Pending) > 0 then
      begin
        Step.Marks := Pending;
        Pending := nil;
      end;
      if SlurOpen and SynthStepSounds(Step) then
      begin
        Step.Slur := SlurredCount > 0;
        Inc(SlurredCount);
      end;
      AddStep(Step);
    end;
  end;
  if Joining then
    Fail(Quoted + ' ends with ''+'' (it joins two notes in one step)');
  if SlurOpen then
    Fail('a slur opened with ''('' is not closed in ' + Quoted + ': write '')'' after its last note or hold');
  for BarPos := 0 to High(Bars) do
    if Length(Bars[BarPos]) = 0 then
      Fail('an empty bar in ' + Quoted + ' (two ''|'' in a row, or one at an end)');
  if (Bars[0][0].Kind = sskHold) and not LeadHold then
    Fail(Quoted + ' starts with ''-'' (a hold needs a note before it)');
  FlatKinds := nil;
  for BarPos := 0 to High(Bars) do
    for ItemPos := 0 to High(Bars[BarPos]) do
    begin
      SetLength(FlatKinds, Length(FlatKinds) + 1);
      FlatKinds[High(FlatKinds)] := Bars[BarPos][ItemPos].Kind;
    end;
  for FlatPos := 1 to High(FlatKinds) do
    if (FlatKinds[FlatPos] = sskHold) and (FlatKinds[FlatPos - 1] = sskRest) then
      Fail('''-'' after ''.'' in ' + Quoted + ': a rest cannot be held (write ''.'' again)');
  if Expressive then ReadDynamics(Bars, Pending, Text);
  Result := Bars;
end;

function SynthParseAccent(const Text: string): TSynthIntegerArray;
var
  Parts: TStringArray;
  PartPos, CharPos: integer;
  Digits: string;
  Valid: boolean;
begin
  Parts := StringReplace(Text, ' ', '', [rfReplaceAll]).Split(['+']);
  if Length(Parts) = 0 then
  begin
    SetLength(Parts, 1);
    Parts[0] := '';
  end;
  Result := nil;
  SetLength(Result, Length(Parts));
  for PartPos := 0 to High(Parts) do
  begin
    Valid := Parts[PartPos] <> '';
    for CharPos := 1 to Length(Parts[PartPos]) do
      if not (Parts[PartPos][CharPos] in ['0'..'9']) then Valid := False;
    Digits := Parts[PartPos];
    while (Length(Digits) > 1) and (Digits[1] = '0') do Delete(Digits, 1, 1);
    if Valid and (Length(Digits) > 9) then
      raise ESynthNotation.Create('the accent group ' + SynthQuoted(Parts[PartPos]) +
        ' is longer than any bar: write groups of at most 9 digits, e.g. "3+3+2"');
    if Valid then Result[PartPos] := StrToInt(Digits);
    if not Valid or (Result[PartPos] <= 0) then
      raise ESynthNotation.Create('write the accent groups as step counts joined by ''+'', e.g. "3+3+2" (accents on steps 1, 4 and 7 of every 8)');
  end;
end;

function SynthAccentCycle(const Groups: TSynthIntegerArray): Int64;
var
  GroupPos: integer;
begin
  Result := 0;
  for GroupPos := 0 to High(Groups) do Inc(Result, Groups[GroupPos]);
end;

function SynthAccentText(const Groups: TSynthIntegerArray): string;
var
  GroupPos: integer;
begin
  Result := '';
  for GroupPos := 0 to High(Groups) do
  begin
    if GroupPos > 0 then Result := Result + '+';
    Result := Result + IntToStr(Groups[GroupPos]);
  end;
end;

function SynthAccentFits(const Groups: TSynthIntegerArray; StepCount: integer): boolean;
begin
  Result := StepCount mod SynthAccentCycle(Groups) = 0;
end;

function SynthAccented(const Groups: TSynthIntegerArray; StepCount, StepPos: integer): boolean;
var
  Cycle, Start: Int64;
  GroupPos: integer;
begin
  Result := False;
  if not SynthAccentFits(Groups, StepCount) then Exit;
  Cycle := SynthAccentCycle(Groups);
  Start := 0;
  for GroupPos := 0 to High(Groups) do
  begin
    if StepPos mod Cycle = Start then Exit(True);
    Inc(Start, Groups[GroupPos]);
  end;
end;

function SynthMatchStepToken(const Text: string; At: integer; out Kind: TSynthStepTokenKind; out EndPos: integer;
  out Digit: char): boolean;
var
  Size, Scan: integer;

  procedure TakeOctavesAndMark;
  begin
    while (EndPos <= Length(Text)) and (Text[EndPos] in ['''', ',']) do Inc(EndPos);
    if (EndPos <= Length(Text)) and (Text[EndPos] in ['!', '?']) then Inc(EndPos);
  end;

begin
  Result := True;
  Digit := #0;
  Kind := sstSpace;
  EndPos := At + 1;
  case Text[At] of
    '|': Kind := sstBar;
    '(', ')': Kind := sstSlur;
    '+': Kind := sstPlus;
    '[':
      begin
        Scan := At + 1;
        while (Scan <= Length(Text)) and not (Text[Scan] in ['[', ']']) do Inc(Scan);
        if (Scan > Length(Text)) or (Text[Scan] <> ']') then Exit(False);
        Kind := sstMark;
        EndPos := Scan + 1;
      end;
    'A'..'G':
      begin
        if (At + 1 <= Length(Text)) and (Text[At + 1] in ['0'..'9']) then EndPos := At + 2
        else if (At + 2 <= Length(Text)) and (Text[At + 1] in ['#', 'b']) and (Text[At + 2] in ['0'..'9']) then
          EndPos := At + 3
        else Exit(False);
        Kind := sstNote;
        if (EndPos <= Length(Text)) and (Text[EndPos] in ['!', '?']) then Inc(EndPos);
      end;
    '1'..'9':
      begin
        Kind := sstDegree;
        Digit := Text[At];
        TakeOctavesAndMark;
      end;
    'v':
      begin
        if (At + 1 > Length(Text)) or not (Text[At + 1] in ['1'..'9']) then Exit(False);
        Kind := sstVoice;
        Digit := Text[At + 1];
        EndPos := At + 2;
        TakeOctavesAndMark;
      end;
    'x', 'X', 'o', '*', '.', '-':
      begin
        Kind := sstChar;
        TakeOctavesAndMark;
      end;
  else
    Size := SynthSpaceAt(Text, At);
    if Size = 0 then Exit(False);
    EndPos := At;
    while (EndPos <= Length(Text)) and (SynthSpaceAt(Text, EndPos) > 0) do EndPos := EndPos + SynthSpaceAt(Text, EndPos);
  end;
end;

end.
