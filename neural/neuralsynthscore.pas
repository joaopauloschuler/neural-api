(*
neuralsynthscore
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

// Synth score files: a piece written in JSON (key, tempo, time signature,
// named sections, chord progressions, tracks of step patterns with their
// instrument settings and effects), read and checked into a TSynthScore.
// Every problem found is reported at once, each with its place
// (tracks.bass.steps) and, for a misspelt name, the nearest known one.
// The format: tests/fixtures/synth/README.md ("The JSON score format").
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthscore;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}
{$Q-}{$R-}
// Float literals as Double: beside integers only (1.0 / HarmonicPos) FPC computes in Single.
{$MINFPCONSTPREC 64}

interface

uses
  Classes, SysUtils, Math, fpjson,
  neuralsynththeory, neuralsynthpatterns, neuralsynthinstruments;

const
  csSynthScoreVersion = 1;
  csSynthTempoLow = 40.0;
  csSynthTempoHigh = 240.0;
  csSynthMaxBars = 512;
  csSynthMaxSeconds = 600.0;
  // The master filter's defaults.
  csSynthDefaultLowpass = 4500.0;
  csSynthDefaultHighpass = 32.0;
  csSynthScoreRate = 48000;
  // A score's text: at most this many bytes (about 87 times the longest example)
  // and lists and objects nested at most this deep (a score needs 7).
  csSynthMaxScoreBytes = 4194304;
  csSynthMaxScoreDepth = 32;
  // The longest key (bytes) a score's JSON may hold.
  csSynthMaxKeyBytes = 255;
  // The effects that run on a track's own sound (an off value switches one off).
  csSynthBusEffects: array[0..6] of string = ('width', 'lowpass', 'highpass', 'duck', 'gate', 'echo', 'reverb');

type
  { The problems of a refused score, each "place: sentence"; Message lists them.
    Places[i]: the place of Problems[i] alone (a key may itself hold ': '). }
  // Coded by Claude (AI).
  ESynthScoreProblems = class(Exception)
  public
    Problems, Places: TStringArray;
  end;

  TSynthCurvePoint = record
    Bar, Value: Double;
  end;

  { A value along a section: one point (constant), a ramp over the section
    (two points, Ramp) or points at bars from the section's start. No points: off. }
  // Coded by Claude (AI).
  TSynthSectionCurve = record
    Points: array of TSynthCurvePoint;
    Ramp: boolean;
  end;

  { Side-chain ducking under the hits of track Target (or 'beat'). }
  // Coded by Claude (AI).
  TSynthDuck = record
    IsOn: boolean;
    Target: string;
    Depth, Release: Double;
    Follow: boolean;
  end;

  { A rhythmic gate: open on the pattern's hits for Duty of a step, Floor between. }
  // Coded by Claude (AI).
  TSynthGate = record
    IsOn: boolean;
    Steps: TSynthPattern;
    Duty, Floor: Double;
  end;

  { Echoes Delay beats apart, each Feedback quieter. }
  // Coded by Claude (AI).
  TSynthEcho = record
    IsOn: boolean;
    Delay, Feedback: Double;
    Repeats: integer;
    PingPong: boolean;
  end;

  { A room: a tail of Size seconds at Mix, low-passed at Tone, after Predelay. }
  // Coded by Claude (AI).
  TSynthReverb = record
    IsOn: boolean;
    Size, Mix, Tone, Predelay: Double;
  end;

  { A whole number written beyond Int64 (Python's int): fpjson holds it as a float;
    Digits keeps it as written. }
  // Coded by Claude (AI).
  TSynthJSONLongInteger = class(TJSONFloatNumber)
  public
    Digits: string;
    function Clone: TJSONData; override;
  end;

  TSynthFieldDefault = (sfdNone, sfdNumber, sfdWhole, sfdBoolean, sfdText);

  { A field of an effect: its default (sfdNone: required), range and words. }
  // Coded by Claude (AI).
  TSynthEffectField = record
    Name, Words: string;
    DefaultKind: TSynthFieldDefault;
    DefaultNumber: Double;
    DefaultBoolean: boolean;
    DefaultText: string;
    HasRange: boolean;
    Low, High: Double;
  end;

  { A track key of the effects catalogue: what it does, how to write it, its fields. }
  // Coded by Claude (AI).
  TSynthEffect = record
    Name, Words, Example: string;
    Fields: array of TSynthEffectField;
  end;

  { A chord as it plays: from Start for Length samples in Key; Notes and
    BassNote: as the score wrote them (MIDI), nil and -1 when not written. }
  // Coded by Claude (AI).
  TSynthChordSlot = record
    Chord: TSynthChord;
    Key: TSynthKey;
    Start, Length: Int64;
    Notes: TSynthIntegerArray;
    BassNote: integer;
  end;
  TSynthChordSlots = array of TSynthChordSlot;

  { A named section: its first bar (0-based), length in bars, key and chords. }
  // Coded by Claude (AI).
  TSynthSection = record
    Name: string;
    FirstBar, Bars: integer;
    Key: TSynthKey;
    Chords: TSynthChordSlots;
  end;
  TSynthSections = array of TSynthSection;

  { What a track plays in one section. VolumeDb: a constant volume; VolumeCurve:
    a moving one (VolumeDb then 0). Octave csSynthNoOctave: none (a drum).
    Instrument: the section's own when it is not the track's, else nil. }
  // Coded by Claude (AI).
  TSynthTrackPart = record
    SectionIndex: integer;
    Steps: TSynthPattern;
    Accent: TSynthIntegerArray;
    Octave: integer;
    Transpose: integer;
    VolumeDb, Pan, Spread: Double;
    Settings: TSynthSettingValues;
    VolumeCurve, Width, Lowpass, Highpass: TSynthSectionCurve;
    Duck: TSynthDuck;
    Gate: TSynthGate;
    Echo: TSynthEcho;
    Reverb: TSynthReverb;
    Instrument: TSynthInstrument;
  end;
  TSynthTrackParts = array of TSynthTrackPart;

  { A track: its instrument, whether it holds the chords (play: chords) and its
    part in every section it plays, in section order (a section left out rests). }
  // Coded by Claude (AI).
  TSynthTrack = record
    Name: string;
    Instrument: TSynthInstrument;
    PlayChords: boolean;
    Parts: TSynthTrackParts;
  end;
  TSynthTracks = array of TSynthTrack;

  { A checked score. Beat: samples per quarter note (whole sixteenths); Bar:
    samples per bar; TimeBeats / TimeUnit: the time signature. }
  // Coded by Claude (AI).
  TSynthScore = record
    Title, Description, Origin: string;
    Key: TSynthKey;
    Tempo: Double;
    TimeBeats, TimeUnit: integer;
    Seed: integer;
    Loop: boolean;
    Beat, Bar: Int64;
    Sections: TSynthSections;
    Tracks: TSynthTracks;
    Lowpass, Highpass: Double;
  end;

// Reads and checks a score from its JSON text (UTF-8 bytes); Origin names it in
// the refusal. Raises ESynthScoreProblems listing every problem.
function SynthReadScore(const ScoreText: string; const Origin: string = 'score'): TSynthScore;
// SynthReadScore of parsed score JSON (SynthParseScoreJSON's, or fpjson's); Data stays the caller's.
function SynthReadScoreData(Data: TJSONData; const Origin: string = 'score'): TSynthScore;
// SynthReadScore of a file's bytes.
function SynthLoadScore(const FileName: string): TSynthScore;
// A score file's bytes (past the size limit only its size); refuses a missing or unreadable file as SynthLoadScore.
function SynthLoadScoreText(const FileName: string): string;
// Python's repr of a JSON value ('text', 7, 0.5, -0.0, None, True, [1, 'a'], {'a': 1}).
function SynthPythonRepr(Data: TJSONData): string;
// Python's repr of a text: in quotes, with its quotes, backslashes and ASCII control characters escaped.
function SynthTextRepr(const Text: string): string;
// Python's repr of a JSON number: an integer's digits (beyond Int64 as written), a float's shortest digits.
function SynthNumberRepr(Data: TJSONData): string;
{ A score's JSON text as fpjson values, read by SynthReadScore's own reader (strict JSON,
  UTF-8 kept, its size and depth limits); nil for an empty text. Raises ESynthScoreProblems. }
function SynthParseScoreJSON(const ScoreText: string; const Origin: string = 'score'): TJSONData;
function SynthScoreBars(const Score: TSynthScore): integer;
// Whether Name is a track's or a section's name: [a-z][a-z0-9_]*.
function SynthIsScoreName(const Name: string): boolean;
// The bytes of a JSON string or member name (UTF-8), with no code-page conversion.
function SynthJSONBytes(const Value: TJSONStringType): string;
// One pass in samples.
function SynthScoreSamples(const Score: TSynthScore): Int64;
// The position of the track's part for section SectionIndex, -1 when it rests there.
function SynthPartPos(const Track: TSynthTrack; SectionIndex: integer): integer;
// The instrument that plays Part: the section's own, else the track's.
function SynthPartInstrument(const Track: TSynthTrack; const Part: TSynthTrackPart): TSynthInstrument;
// The effects catalogue in its order (volume, pan, spread, width, lowpass,
// highpass, duck, gate, echo, reverb).
function SynthEffectCount: integer;
function SynthEffectAt(EffectPos: integer): TSynthEffect;

implementation

const
  csTopKeys: array[0..13] of string = ('version', 'title', 'description', 'key', 'tempo', 'time', 'seed', 'loop',
    'bars', 'sections', 'progression', 'chord_bars', 'tracks', 'master');
  csSectionKeys: array[0..4] of string = ('name', 'bars', 'key', 'progression', 'chord_bars');
  csChordKeys: array[0..2] of string = ('chord', 'notes', 'bass');
  csMasterKeys: array[0..1] of string = ('lowpass', 'highpass');
  csRampKeys: array[0..1] of string = ('from', 'to');
  // The words a mark may hold besides an instrument's own, for the nearest known one.
  csMarkWords: array[0..9] of string = ('ppp', 'pp', 'p', 'mp', 'mf', 'f', 'ff', 'fff', 'fp', 'sfz');
  // The settings a mark may change inside a slur.
  csFreeInSlur: array[0..2] of string = ('glide', 'syllable', 'vowel');
  csNoBassNote = -1;

var
  Effects: array of TSynthEffect;
  PartKeys, TrackKeys, SectionPartKeys: TStringArray;

function SynthEffectCount: integer;
begin
  Result := Length(Effects);
end;

function SynthEffectAt(EffectPos: integer): TSynthEffect;
begin
  Result := Effects[EffectPos];
end;

function EffectByName(const Name: string): TSynthEffect;
var
  EffectPos: integer;
begin
  Result := Default(TSynthEffect);
  for EffectPos := 0 to High(Effects) do
    if Effects[EffectPos].Name = Name then Exit(Effects[EffectPos]);
end;

function SynthScoreBars(const Score: TSynthScore): integer;
var
  SectionPos: integer;
begin
  Result := 0;
  for SectionPos := 0 to High(Score.Sections) do Inc(Result, Score.Sections[SectionPos].Bars);
end;

function SynthScoreSamples(const Score: TSynthScore): Int64;
begin
  Result := SynthScoreBars(Score) * Score.Bar;
end;

function SynthPartPos(const Track: TSynthTrack; SectionIndex: integer): integer;
var
  PartPos: integer;
begin
  Result := -1;
  for PartPos := 0 to High(Track.Parts) do
    if Track.Parts[PartPos].SectionIndex = SectionIndex then Exit(PartPos);
end;

function SynthPartInstrument(const Track: TSynthTrack; const Part: TSynthTrackPart): TSynthInstrument;
begin
  if Part.Instrument <> nil then Result := Part.Instrument else Result := Track.Instrument;
end;

// ----- JSON values as the original reads them ------------------------------------------------------

// The bytes of a JSON string or member name, with no code-page conversion.
function RawText(const Value: TJSONStringType): string;
begin
  Result := '';
  SetLength(Result, Length(Value));
  if Value <> '' then Move(Value[1], Result[1], Length(Value));
end;

function IsNumber(Data: TJSONData): boolean;
begin
  Result := (Data <> nil) and (Data.JSONType = jtNumber);
end;

// Whether Data is an integer literal beyond Int64 (fpjson holds it as a float); Digits: as written.
function LongInteger(Data: TJSONData; out Digits: string): boolean;
begin
  Result := Data is TSynthJSONLongInteger;
  if Result then Digits := TSynthJSONLongInteger(Data).Digits else Digits := '';
end;

function TSynthJSONLongInteger.Clone: TJSONData;
begin
  Result := TSynthJSONLongInteger.Create(AsFloat);
  TSynthJSONLongInteger(Result).Digits := Digits;
end;

function IsIntegerLiteral(Data: TJSONData): boolean;
var
  Digits: string;
begin
  Result := IsNumber(Data) and ((TJSONNumber(Data).NumberType <> ntFloat) or LongInteger(Data, Digits));
end;

function IsText(Data: TJSONData): boolean;
begin
  Result := (Data <> nil) and (Data.JSONType = jtString);
end;

function IsTrue(Data: TJSONData): boolean;
begin
  Result := (Data <> nil) and (Data.JSONType = jtBoolean) and Data.AsBoolean;
end;

function IsNull(Data: TJSONData): boolean;
begin
  Result := (Data = nil) or (Data.JSONType = jtNull);
end;

function SynthTextRepr(const Text: string): string;
var
  Quote, Character: char;
  CharPos: integer;
begin
  Quote := '''';
  if (Pos('''', Text) > 0) and (Pos('"', Text) = 0) then Quote := '"';
  Result := Quote;
  for CharPos := 1 to Length(Text) do
  begin
    Character := Text[CharPos];
    if Character = '\' then Result := Result + '\\'
    else if Character = Quote then Result := Result + '\' + Quote
    else if Character = #10 then Result := Result + '\n'
    else if Character = #13 then Result := Result + '\r'
    else if Character = #9 then Result := Result + '\t'
    else if (Ord(Character) < 32) or (Ord(Character) = 127) then
      Result := Result + '\x' + LowerCase(IntToHex(Ord(Character), 2))
    else Result := Result + Character;
  end;
  Result := Result + Quote;
end;

function SynthNumberRepr(Data: TJSONData): string;
begin
  if LongInteger(Data, Result) then Exit;
  case TJSONNumber(Data).NumberType of
    ntFloat:
      if (Data.AsFloat = 0) and SynthIsNegative(Data.AsFloat) then Result := '-0.0'
      else Result := SynthNumberText(Data.AsFloat, True);
    ntQWord: Result := IntToStr(TJSONQWordNumber(Data).AsQWord);
  else
    Result := IntToStr(Data.AsInt64);
  end;
end;

function SynthPythonRepr(Data: TJSONData): string;
var
  ItemPos: integer;
begin
  if Data = nil then Exit('None');
  case Data.JSONType of
    jtString: Result := SynthTextRepr(RawText(Data.AsString));
    jtNumber: Result := SynthNumberRepr(Data);
    jtBoolean: if Data.AsBoolean then Result := 'True' else Result := 'False';
    jtArray, jtObject:
      begin
        if Data.JSONType = jtArray then Result := '[' else Result := '{';
        for ItemPos := 0 to Data.Count - 1 do
        begin
          if ItemPos > 0 then Result := Result + ', ';
          if Data.JSONType = jtObject then
            Result := Result + SynthTextRepr(RawText(TJSONObject(Data).Names[ItemPos])) + ': ';
          Result := Result + SynthPythonRepr(Data.Items[ItemPos]);
        end;
        if Data.JSONType = jtArray then Result := Result + ']' else Result := Result + '}';
      end;
  else
    Result := 'None';
  end;
end;

// A value as the score's writer wrote it, for a refusal (Python's repr).
function ReprOf(Data: TJSONData): string;
begin
  Result := SynthPythonRepr(Data);
end;

// Python's str() of a value in a text place: text, an integer's digits, True,
// False, None. False for a float, an array or an object (no text for them).
function TextOf(Data: TJSONData; out Text: string): boolean;
begin
  Text := '';
  Result := True;
  if Data = nil then Text := 'None'
  else
    case Data.JSONType of
      jtString: Text := RawText(Data.AsString);
      jtNumber:
        if TJSONNumber(Data).NumberType = ntFloat then Result := LongInteger(Data, Text)
        else Text := SynthNumberRepr(Data);
      jtBoolean: if Data.AsBoolean then Text := 'True' else Text := 'False';
      jtNull: Text := 'None';
    else
      Result := False;
    end;
end;

// The text of a place that must hold one; a value with no text gives its repr
// (so it is refused by the rule of that place).
function TextOrRepr(Data: TJSONData): string;
begin
  if not TextOf(Data, Result) then Result := ReprOf(Data);
end;

function NameMatches(const Name: string): boolean;
var
  CharPos: integer;
begin
  Result := (Name <> '') and (Name[1] in ['a'..'z']);
  for CharPos := 2 to Length(Name) do
    if not (Name[CharPos] in ['a'..'z', '0'..'9', '_']) then Result := False;
end;

function SynthIsScoreName(const Name: string): boolean;
begin
  Result := NameMatches(Name);
end;

function SynthJSONBytes(const Value: TJSONStringType): string;
begin
  Result := RawText(Value);
end;

function Member(Obj: TJSONObject; const Key: string): TJSONData;
begin
  if Obj = nil then Exit(nil);
  Result := Obj.Find(Key);
end;

function HasMember(Obj: TJSONObject; const Key: string): boolean;
begin
  Result := Member(Obj, Key) <> nil;
end;

function InNames(const Name: string; const Names: array of string): boolean;
var
  NamePos: integer;
begin
  Result := False;
  for NamePos := 0 to High(Names) do
    if Names[NamePos] = Name then Exit(True);
end;

function NamesArray(const Names: array of string): TStringArray;
var
  NamePos: integer;
begin
  Result := nil;
  SetLength(Result, Length(Names));
  for NamePos := 0 to High(Names) do Result[NamePos] := Names[NamePos];
end;

function JoinedNames(const First, Second: array of string): TStringArray;
var
  NamePos: integer;
begin
  Result := NamesArray(First);
  SetLength(Result, Length(First) + Length(Second));
  for NamePos := 0 to High(Second) do Result[Length(First) + NamePos] := Second[NamePos];
end;

// Steps written as a text or an array of texts (joined with ' | '); False for anything else.
function StepsTextOf(Data: TJSONData; out Text: string): boolean;
var
  ItemPos: integer;
begin
  Text := '';
  if IsText(Data) then
  begin
    Text := RawText(Data.AsString);
    Exit(True);
  end;
  Result := (Data <> nil) and (Data.JSONType = jtArray);
  if not Result then Exit;
  for ItemPos := 0 to Data.Count - 1 do
  begin
    if not IsText(Data.Items[ItemPos]) then Exit(False);
    if ItemPos > 0 then Text := Text + ' | ';
    Text := Text + RawText(Data.Items[ItemPos].AsString);
  end;
end;

function ParseStepsData(Data: TJSONData; LeadHold, Expressive: boolean): TSynthPattern;
var
  Text: string;
begin
  if not StepsTextOf(Data, Text) then Text := '';
  Result := SynthParseSteps(Text, LeadHold, Expressive);
end;

// ----- the reader ------------------------------------------------------------------------------

type
  { Collects the problems of one score while reading it. }
  // Coded by Claude (AI).
  TScoreReader = class
  public
    // Problems[i] is "Places[i]: sentence".
    Problems, Places: TStringList;
    constructor Create;
    destructor Destroy; override;
    procedure Add(const Where, Message: string);
    // Value as an object with only Allowed keys (each other key is a problem); nil when it is no object.
    function Mapping(Value: TJSONData; const Where: string; const Allowed: array of string; const What: string): TJSONObject;
    // Value as a number in [Low, High] (Whole: a whole number); False after a problem.
    function Number(Value: TJSONData; const Where: string; Low, High: Double; out Found: Double; Whole: boolean = False): boolean;
    function NumberFrom(Value: Double; const Written, Where: string; Low, High: Double; out Found: Double; Whole: boolean): boolean;
    // A text value; a float or a structure is a problem (no text).
    function Text(Value: TJSONData; const Where, What: string; out Found: string): boolean;
  end;

constructor TScoreReader.Create;
begin
  inherited Create;
  Problems := TStringList.Create;
  Places := TStringList.Create;
end;

destructor TScoreReader.Destroy;
begin
  Places.Free;
  Problems.Free;
  inherited Destroy;
end;

procedure TScoreReader.Add(const Where, Message: string);
begin
  Problems.Add(Where + ': ' + Message);
  Places.Add(Where);
end;

function TypeWords(Data: TJSONData): string;
begin
  if Data = nil then Exit('nothing');
  case Data.JSONType of
    jtString: Result := 'text ' + ReprOf(Data);
    jtNumber: Result := 'the number ' + ReprOf(Data);
    jtBoolean: Result := ReprOf(Data);
    jtNull: Result := 'null';
    jtArray: Result := 'a list';
    jtObject: Result := 'an object';
  else
    Result := 'something else';
  end;
end;

function TScoreReader.Mapping(Value: TJSONData; const Where: string; const Allowed: array of string; const What: string): TJSONObject;
var
  KeyPos: integer;
  Key, Place: string;
begin
  if (Value = nil) or (Value.JSONType <> jtObject) then
  begin
    Add(Where, 'expected a mapping of ' + What + ' (' + SynthJoinNames(Allowed) + '), got ' + TypeWords(Value));
    Exit(nil);
  end;
  Result := TJSONObject(Value);
  for KeyPos := 0 to Result.Count - 1 do
  begin
    Key := RawText(Result.Names[KeyPos]);
    if not InNames(Key, Allowed) then
    begin
      if Where = '' then Place := Key else Place := Where + '.' + Key;
      Add(Place, 'unknown key' + SynthDidYouMean(Key, Allowed) + ' (allowed: ' + SynthJoinNames(Allowed) + ')');
    end;
  end;
end;

function TScoreReader.NumberFrom(Value: Double; const Written, Where: string; Low, High: Double; out Found: Double; Whole: boolean): boolean;
begin
  Found := 0;
  // inf and nan are no whole numbers (Python's is_integer); Frac would raise on them.
  if Whole and (IsNan(Value) or IsInfinite(Value) or (Frac(Value) <> 0)) then
  begin
    Add(Where, 'expected a whole number from ' + SynthNumberText(Low) + ' to ' + SynthNumberText(High) + ', got ' + Written);
    Exit(False);
  end;
  if IsNan(Value) or IsInfinite(Value) or (Value < Low) or (Value > High) then
  begin
    Add(Where, Written + ' is out of range (' + SynthNumberText(Low) + ' to ' + SynthNumberText(High) + ')');
    Exit(False);
  end;
  Found := Value;
  Result := True;
end;

function TScoreReader.Number(Value: TJSONData; const Where: string; Low, High: Double; out Found: Double; Whole: boolean): boolean;
var
  Kind: string;
begin
  Found := 0;
  if not IsNumber(Value) then
  begin
    if Whole then Kind := 'a whole number' else Kind := 'a number';
    Add(Where, 'expected ' + Kind + ' from ' + SynthNumberText(Low) + ' to ' + SynthNumberText(High) + ', got ' + ReprOf(Value));
    Exit(False);
  end;
  // An integer literal is whole even beyond Double's range (Python's int).
  Result := NumberFrom(Value.AsFloat, ReprOf(Value), Where, Low, High, Found, Whole and not IsIntegerLiteral(Value));
end;

function TScoreReader.Text(Value: TJSONData; const Where, What: string; out Found: string): boolean;
begin
  Result := TextOf(Value, Found);
  if not Result then
    Add(Where, 'expected ' + What + ' as text, got ' + TypeWords(Value));
end;

// The problems without repeats (a score progression read in every section reports once), and their places.
function UniqueProblems(Problems, Places: TStringList; out UniquePlaces: TStringArray): TStringArray;
var
  ProblemPos, Count: integer;
  Seen: TStringList;
begin
  Result := nil;
  UniquePlaces := nil;
  Count := 0;
  Seen := TStringList.Create;
  try
    Seen.Sorted := True;
    Seen.CaseSensitive := True;
    for ProblemPos := 0 to Problems.Count - 1 do
      if Seen.IndexOf(Problems[ProblemPos]) < 0 then
      begin
        Seen.Add(Problems[ProblemPos]);
        SetLength(Result, Count + 1);
        SetLength(UniquePlaces, Count + 1);
        Result[Count] := Problems[ProblemPos];
        UniquePlaces[Count] := Places[ProblemPos];
        Inc(Count);
      end;
  finally
    Seen.Free;
  end;
end;

procedure RaiseProblems(const Origin: string; const Problems, Places: TStringArray);
var
  Text: string;
  ProblemPos: integer;
  Error: ESynthScoreProblems;
begin
  if Length(Problems) = 1 then Text := Origin + ': 1 problem in the score:'
  else Text := Origin + ': ' + IntToStr(Length(Problems)) + ' problems in the score:';
  for ProblemPos := 0 to High(Problems) do Text := Text + LineEnding + '  - ' + Problems[ProblemPos];
  Error := ESynthScoreProblems.Create(Text);
  Error.Problems := Problems;
  Error.Places := Places;
  raise Error;
end;

procedure RaiseUniqueProblems(const Origin: string; Reader: TScoreReader);
var
  Places: TStringArray;
  Problems: TStringArray;
begin
  Problems := UniqueProblems(Reader.Problems, Reader.Places, Places);
  RaiseProblems(Origin, Problems, Places);
end;

// ----- effects ---------------------------------------------------------------------------------

const
  csCurveWords = 'a number, {"from": a, "to": b} (a ramp over the section) or [[bar, value], ...] points (bars from the section''s start)';

function IsOff(Value: TJSONData): boolean;
var
  Written: string;
begin
  if (Value = nil) or (Value.JSONType = jtNull) then Exit(True);
  if (Value.JSONType = jtBoolean) and not Value.AsBoolean then Exit(True);
  if Value.JSONType <> jtString then Exit(False);
  Written := RawText(Value.AsString);
  Result := (Written = 'none') or (Written = 'off');
end;

// A curve; False after a problem.
function ParseCurve(Reader: TScoreReader; Value: TJSONData; const Where: string; Low, High: Double; out Curve: TSynthSectionCurve): boolean;
var
  Ramp: TJSONObject;
  Item: TJSONData;
  PointPos, PointCount: integer;
  FromValue, ToValue, BarValue, PointValue: Double;
  FromOk, ToOk, BarOk, ValueOk: boolean;
begin
  Curve := Default(TSynthSectionCurve);
  Result := False;
  if IsNumber(Value) then
  begin
    if not Reader.Number(Value, Where, Low, High, PointValue) then Exit;
    SetLength(Curve.Points, 1);
    Curve.Points[0].Bar := 0;
    Curve.Points[0].Value := PointValue;
    Exit(True);
  end;
  if (Value <> nil) and (Value.JSONType = jtObject) then
  begin
    Ramp := Reader.Mapping(Value, Where, csRampKeys, 'a ramp over the section');
    if not (HasMember(Ramp, 'from') and HasMember(Ramp, 'to')) then
    begin
      Reader.Add(Where, 'a ramp needs from and to, e.g. {"from": 800, "to": 3200}');
      Exit;
    end;
    FromOk := Reader.Number(Member(Ramp, 'from'), Where + '.from', Low, High, FromValue);
    ToOk := Reader.Number(Member(Ramp, 'to'), Where + '.to', Low, High, ToValue);
    if not (FromOk and ToOk) then Exit;
    SetLength(Curve.Points, 2);
    Curve.Points[0].Bar := 0;
    Curve.Points[0].Value := FromValue;
    Curve.Points[1].Bar := 1;
    Curve.Points[1].Value := ToValue;
    Curve.Ramp := True;
    Exit(True);
  end;
  if (Value <> nil) and (Value.JSONType = jtArray) and (Value.Count > 0) then
  begin
    PointCount := 0;
    for PointPos := 0 to Value.Count - 1 do
    begin
      Item := Value.Items[PointPos];
      if (Item.JSONType <> jtArray) or (Item.Count <> 2) then
      begin
        Reader.Add(Where + '[' + IntToStr(PointPos) + ']', 'a point is [bar, value], e.g. [4, 3200], got ' + ReprOf(Item));
        Exit;
      end;
      BarOk := Reader.Number(Item.Items[0], Where + '[' + IntToStr(PointPos) + '][0]', 0, csSynthMaxBars, BarValue);
      ValueOk := Reader.Number(Item.Items[1], Where + '[' + IntToStr(PointPos) + '][1]', Low, High, PointValue);
      if not (BarOk and ValueOk) then Exit;
      if (PointCount > 0) and (BarValue < Curve.Points[PointCount - 1].Bar) then
      begin
        Reader.Add(Where + '[' + IntToStr(PointPos) + ']', 'the points'' bars must not go back (' + SynthNumberText(BarValue) + ' after ' +
          SynthNumberText(Curve.Points[PointCount - 1].Bar) + ')');
        Exit;
      end;
      SetLength(Curve.Points, PointCount + 1);
      Curve.Points[PointCount].Bar := BarValue;
      Curve.Points[PointCount].Value := PointValue;
      Inc(PointCount);
    end;
    Exit(True);
  end;
  Reader.Add(Where, 'expected ' + csCurveWords + ', e.g. [[0, 800], [8, 3200]]; got ' + ReprOf(Value));
end;

type
  // An effect's fields as given: a JSON value per field (nil: not given).
  TGivenFields = array of TJSONData;

// The fields of Effect from Value (an object, or a plain value for the field
// Shorthand); numbers are checked into Numbers. False after a problem.
function ReadFields(Reader: TScoreReader; Value: TJSONData; const Where: string; const Effect: TSynthEffect;
  const Shorthand: string; out Given: TGivenFields; out Numbers: TSynthSettingValues): boolean;
var
  Fields: TJSONObject;
  FieldPos, Count: integer;
  Field: TSynthEffectField;
  FieldNames: TStringArray;
begin
  Count := Reader.Problems.Count;
  Given := nil;
  Numbers := nil;
  SetLength(Given, Length(Effect.Fields));
  SetLength(Numbers, Length(Effect.Fields));
  SetLength(FieldNames, Length(Effect.Fields));
  for FieldPos := 0 to High(Effect.Fields) do FieldNames[FieldPos] := Effect.Fields[FieldPos].Name;
  Fields := nil;
  if (Value <> nil) and (Value.JSONType = jtObject) then
    Fields := Reader.Mapping(Value, Where, FieldNames, Effect.Name + ' settings');
  for FieldPos := 0 to High(Effect.Fields) do
  begin
    Field := Effect.Fields[FieldPos];
    if Fields <> nil then Given[FieldPos] := Member(Fields, Field.Name)
    else if Field.Name = Shorthand then Given[FieldPos] := Value;
    if Given[FieldPos] = nil then
    begin
      if Field.DefaultKind = sfdNone then
        Reader.Add(Where, Effect.Name + ' needs ' + Field.Name + ' (' + Field.Words + '), e.g. ' + Effect.Example);
      Numbers[FieldPos] := Field.DefaultNumber;
    end
    else if Field.HasRange then
      Reader.Number(Given[FieldPos], Where + '.' + Field.Name, Field.Low, Field.High, Numbers[FieldPos], Field.DefaultKind = sfdWhole);
  end;
  Result := Reader.Problems.Count = Count;
end;

function FieldPosOf(const Effect: TSynthEffect; const Name: string): integer;
var
  FieldPos: integer;
begin
  Result := -1;
  for FieldPos := 0 to High(Effect.Fields) do
    if Effect.Fields[FieldPos].Name = Name then Exit(FieldPos);
end;

// A boolean field: its value, or its default when not given; False after a problem.
function BooleanField(Reader: TScoreReader; const Given: TGivenFields; const Effect: TSynthEffect; const Name, Where: string;
  out Found: boolean): boolean;
var
  FieldPos: integer;
begin
  FieldPos := FieldPosOf(Effect, Name);
  Found := Effect.Fields[FieldPos].DefaultBoolean;
  Result := True;
  if Given[FieldPos] = nil then Exit;
  if Given[FieldPos].JSONType <> jtBoolean then
  begin
    Reader.Add(Where + '.' + Name, 'expected true or false, got ' + ReprOf(Given[FieldPos]));
    Exit(False);
  end;
  Found := Given[FieldPos].AsBoolean;
end;

function ParseDuck(Reader: TScoreReader; Value: TJSONData; const Where: string; out Duck: TSynthDuck): boolean;
var
  Effect: TSynthEffect;
  Given: TGivenFields;
  Numbers: TSynthSettingValues;
  TargetData: TJSONData;
begin
  Duck := Default(TSynthDuck);
  Effect := EffectByName('duck');
  Result := ReadFields(Reader, Value, Where, Effect, 'to', Given, Numbers);
  if not Result then Exit;
  Result := BooleanField(Reader, Given, Effect, 'follow', Where, Duck.Follow);
  if not Result then Exit;
  TargetData := Given[FieldPosOf(Effect, 'to')];
  if (TargetData = nil) or IsTrue(TargetData) then Duck.Target := 'kick'
  else if not Reader.Text(TargetData, Where + '.to', 'the track to duck under', Duck.Target) then Exit(False);
  Duck.Depth := Numbers[FieldPosOf(Effect, 'depth')];
  Duck.Release := Numbers[FieldPosOf(Effect, 'release')];
  Duck.IsOn := True;
end;

function ParseGate(Reader: TScoreReader; Value: TJSONData; const Where: string; out Gate: TSynthGate): boolean;
var
  Effect: TSynthEffect;
  Given: TGivenFields;
  Numbers: TSynthSettingValues;
  Place: string;
begin
  Gate := Default(TSynthGate);
  Effect := EffectByName('gate');
  Result := ReadFields(Reader, Value, Where, Effect, 'steps', Given, Numbers);
  if not Result then Exit;
  if (Value <> nil) and (Value.JSONType = jtObject) then Place := Where + '.steps' else Place := Where;
  try
    Gate.Steps := ParseStepsData(Given[FieldPosOf(Effect, 'steps')], False, False);
  except
    on E: ESynthNotation do
    begin
      Reader.Add(Place, E.Message);
      Exit(False);
    end;
  end;
  if SynthPatternPitched(Gate.Steps) then
  begin
    Reader.Add(Place, 'a gate pattern has no pitch: use x, X, o, ''.'' and ''-''');
    Exit(False);
  end;
  Gate.Duty := Numbers[FieldPosOf(Effect, 'duty')];
  Gate.Floor := Numbers[FieldPosOf(Effect, 'floor')];
  Gate.IsOn := True;
end;

function ParseEcho(Reader: TScoreReader; Value: TJSONData; const Where: string; out Echo: TSynthEcho): boolean;
var
  Effect: TSynthEffect;
  Given: TGivenFields;
  Numbers: TSynthSettingValues;
begin
  Echo := Default(TSynthEcho);
  Effect := EffectByName('echo');
  if IsTrue(Value) then Value := nil;
  Result := ReadFields(Reader, Value, Where, Effect, 'delay', Given, Numbers);
  if not Result then Exit;
  Result := BooleanField(Reader, Given, Effect, 'pingpong', Where, Echo.PingPong);
  if not Result then Exit;
  Echo.Delay := Numbers[FieldPosOf(Effect, 'delay')];
  Echo.Feedback := Numbers[FieldPosOf(Effect, 'feedback')];
  Echo.Repeats := Round(Numbers[FieldPosOf(Effect, 'repeats')]);
  Echo.IsOn := True;
end;

function ParseReverb(Reader: TScoreReader; Value: TJSONData; const Where: string; out Reverb: TSynthReverb): boolean;
var
  Effect: TSynthEffect;
  Given: TGivenFields;
  Numbers: TSynthSettingValues;
begin
  Reverb := Default(TSynthReverb);
  Effect := EffectByName('reverb');
  if IsTrue(Value) then Value := nil;
  Result := ReadFields(Reader, Value, Where, Effect, 'mix', Given, Numbers);
  if not Result then Exit;
  Reverb.Size := Numbers[FieldPosOf(Effect, 'size')];
  Reverb.Mix := Numbers[FieldPosOf(Effect, 'mix')];
  Reverb.Tone := Numbers[FieldPosOf(Effect, 'tone')];
  Reverb.Predelay := Numbers[FieldPosOf(Effect, 'predelay')];
  Reverb.IsOn := True;
end;

// The part's bus effects: the base's, changed by Spec (an off value switches one off).
procedure ReadBusEffects(Reader: TScoreReader; Spec: TJSONObject; const Where: string; var Part: TSynthTrackPart);
var
  Value: TJSONData;
  Curve: TSynthSectionCurve;

  procedure ReadCurve(const Name: string; Low, High: Double; var Target: TSynthSectionCurve);
  begin
    Value := Member(Spec, Name);
    if Value = nil then Exit;
    if IsOff(Value) then Target := Default(TSynthSectionCurve)
    else if ParseCurve(Reader, Value, Where + '.' + Name, Low, High, Curve) then Target := Curve
    else Target := Default(TSynthSectionCurve);
  end;

begin
  ReadCurve('width', 0.0, 2.0, Part.Width);
  ReadCurve('lowpass', 40.0, 16000.0, Part.Lowpass);
  ReadCurve('highpass', 20.0, 8000.0, Part.Highpass);
  Value := Member(Spec, 'duck');
  if Value <> nil then
  begin
    if IsOff(Value) then Part.Duck := Default(TSynthDuck)
    else ParseDuck(Reader, Value, Where + '.duck', Part.Duck);
  end;
  Value := Member(Spec, 'gate');
  if Value <> nil then
  begin
    if IsOff(Value) then Part.Gate := Default(TSynthGate)
    else ParseGate(Reader, Value, Where + '.gate', Part.Gate);
  end;
  Value := Member(Spec, 'echo');
  if Value <> nil then
  begin
    if IsOff(Value) then Part.Echo := Default(TSynthEcho)
    else ParseEcho(Reader, Value, Where + '.echo', Part.Echo);
  end;
  Value := Member(Spec, 'reverb');
  if Value <> nil then
  begin
    if IsOff(Value) then Part.Reverb := Default(TSynthReverb)
    else ParseReverb(Reader, Value, Where + '.reverb', Part.Reverb);
  end;
end;

// ----- settings and marks ----------------------------------------------------------------------

// An instrument setting's number from a JSON value: a name of its choices gives
// its index, a setting with its own notation is read by ReadValue, else a number.
function SettingFromData(Reader: TScoreReader; const Setting: TSynthSetting; Value: TJSONData; const Where: string;
  out Found: Double): boolean;
var
  Written, Refusal: string;
  ChoicePos: integer;
begin
  Found := 0;
  if (Length(Setting.Choices) > 0) and IsText(Value) then
  begin
    Written := RawText(Value.AsString);
    for ChoicePos := 0 to High(Setting.Choices) do
      if Setting.Choices[ChoicePos] = Written then
      begin
        Found := ChoicePos;
        Exit(True);
      end;
    Reader.Add(Where, 'unknown name ' + SynthQuoted(Written) + SynthDidYouMean(Written, Setting.Choices) + ' (one of: ' +
      SynthJoinNames(Setting.Choices) + ')');
    Exit(False);
  end;
  if Assigned(Setting.ReadValue) then
  begin
    Refusal := Setting.ReadValue(TextOrRepr(Value), IsText(Value), Found);
    if Refusal <> '' then Reader.Add(Where, Refusal);
    Exit(Refusal = '');
  end;
  Result := Reader.Number(Value, Where, Setting.Low, Setting.High, Found, Length(Setting.Choices) > 0);
end;

// The same for a value written in a mark ([decay=0.3]): Written as it stands; the digits of a
// setting that keeps them as text ([drawbars=888000000]) stay text (the original refuses them).
function SettingFromMark(Reader: TScoreReader; const Setting: TSynthSetting; const Written, Where: string;
  out Found: Double): boolean;
var
  Data: TJSONData;
  Number: Double;
begin
  if Setting.IsDigitsText then Data := TJSONString.Create(Written)
  else if SynthReadNumber(Written, Number) then Data := TJSONFloatNumber.Create(Number)
  else Data := TJSONString.Create(Written);
  try
    Result := SettingFromData(Reader, Setting, Data, Where, Found);
  finally
    Data.Free;
  end;
end;

function IsFreeInSlur(const Name: string): boolean;
begin
  Result := InNames(Name, csFreeInSlur);
end;

// Steps with the setting items of their marks resolved for Instrument (each
// sounding step's Changes), and its slurs checked. False after a problem.
function ResolveMarks(Reader: TScoreReader; var Steps: TSynthPattern; const Where: string; Instrument: TSynthInstrument;
  const Settings: TSynthSettingValues): boolean;
var
  Count, BarPos, StepPos, ItemPos, SettingPos, ChoicePos, OwnerCount, OwnerPos, ChangeCount: integer;
  StateSet: array of boolean;
  State, Played, Phrase: TSynthSettingValues;
  HasPhrase, PhraseDiffers: boolean;
  Item, Name, Value, Owners, KnownText, Hint, FreeText, Refusal: string;
  Choices, Known, Free: TStringArray;
  Found: Double;
  Step: TSynthStep;
  Changes: TSynthSettingChanges;

  // The settings (and their owners) whose choices include Choice.
  function ChoiceOwnerCount(const Choice: string; out FirstOwner: integer): integer;
  var
    OwnerSetting, OwnerChoice: integer;
  begin
    Result := 0;
    FirstOwner := -1;
    for OwnerSetting := 0 to High(Instrument.Settings) do
      for OwnerChoice := 0 to High(Instrument.Settings[OwnerSetting].Choices) do
        if Instrument.Settings[OwnerSetting].Choices[OwnerChoice] = Choice then
        begin
          if Result = 0 then FirstOwner := OwnerSetting;
          Inc(Result);
        end;
  end;

  procedure SortChanges(var Sorted: TSynthSettingChanges);
  var
    OuterPos, InnerPos: integer;
    Held: TSynthSettingChange;
  begin
    for OuterPos := 1 to High(Sorted) do
    begin
      Held := Sorted[OuterPos];
      InnerPos := OuterPos - 1;
      while (InnerPos >= 0) and (Sorted[InnerPos].Name > Held.Name) do
      begin
        Sorted[InnerPos + 1] := Sorted[InnerPos];
        Dec(InnerPos);
      end;
      Sorted[InnerPos + 1] := Held;
    end;
  end;

begin
  Count := Reader.Problems.Count;
  SetLength(StateSet, Length(Instrument.Settings));
  SetLength(State, Length(Instrument.Settings));
  HasPhrase := False;
  Phrase := nil;
  Choices := nil;
  for SettingPos := 0 to High(Instrument.Settings) do
    for ChoicePos := 0 to High(Instrument.Settings[SettingPos].Choices) do
      // A name two settings share (the choir's vowels and morphs) is listed once, as the original's dict keeps it.
      if not InNames(Instrument.Settings[SettingPos].Choices[ChoicePos], Choices) then
      begin
        SetLength(Choices, Length(Choices) + 1);
        Choices[High(Choices)] := Instrument.Settings[SettingPos].Choices[ChoicePos];
      end;
  Steps := SynthCopyPattern(Steps);
  for BarPos := 0 to High(Steps) do
    for StepPos := 0 to High(Steps[BarPos]) do
    begin
      Step := Steps[BarPos][StepPos];
      for ItemPos := 0 to High(Step.Marks) do
      begin
        Item := Step.Marks[ItemPos];
        if Item = 'default' then
        begin
          for SettingPos := 0 to High(StateSet) do StateSet[SettingPos] := False;
          Continue;
        end;
        if Pos('=', Item) > 0 then
        begin
          Name := Copy(Item, 1, Pos('=', Item) - 1);
          Value := Copy(Item, Pos('=', Item) + 1, MaxInt);
          SettingPos := Instrument.SettingIndex(Name);
          if SettingPos < 0 then
          begin
            KnownText := SynthJoinNames(Instrument.SettingNames);
            if KnownText = '' then KnownText := 'none';
            Reader.Add(Where, '[' + Item + ']: ' + Instrument.Name + ' has no setting ' + SynthQuoted(Name) +
              SynthDidYouMean(Name, Instrument.SettingNames) + ' (its settings: ' + KnownText + ')');
            Continue;
          end;
          if not SynthReadNumber(Value, Found) and (Length(Instrument.Settings[SettingPos].Choices) = 0) and
            not Assigned(Instrument.Settings[SettingPos].ReadValue) then
          begin
            Reader.Add(Where, '[' + Item + ']: expected a number from ' + SynthNumberText(Instrument.Settings[SettingPos].Low) + ' to ' +
              SynthNumberText(Instrument.Settings[SettingPos].High) + ' for ' + Name + ', got ' + SynthQuoted(Value));
            Continue;
          end;
          if SettingFromMark(Reader, Instrument.Settings[SettingPos], Value, Where + ' [' + Item + ']', Found) then
          begin
            State[SettingPos] := Found;
            StateSet[SettingPos] := True;
          end;
          Continue;
        end;
        OwnerCount := ChoiceOwnerCount(Item, OwnerPos);
        if OwnerCount > 1 then
        begin
          Owners := '';
          for SettingPos := 0 to High(Instrument.Settings) do
            if InNames(Item, Instrument.Settings[SettingPos].Choices) then
            begin
              if Owners <> '' then Owners := Owners + ', ';
              Owners := Owners + Instrument.Settings[SettingPos].Name;
            end;
          Reader.Add(Where, '[' + Item + ']: ' + Instrument.Name + ' has ' + SynthQuoted(Item) + ' in the settings ' + Owners +
            ': write which, e.g. [' + Instrument.Settings[OwnerPos].Name + '=' + Item + ']');
        end
        else if OwnerCount = 1 then
        begin
          for ChoicePos := 0 to High(Instrument.Settings[OwnerPos].Choices) do
            if Instrument.Settings[OwnerPos].Choices[ChoicePos] = Item then
            begin
              State[OwnerPos] := ChoicePos;
              StateSet[OwnerPos] := True;
            end;
        end
        else
        begin
          Known := JoinedNames(csMarkWords, ['default']);
          Known := JoinedNames(Known, Choices);
          Hint := '';
          if Instrument.SettingIndex(Item) >= 0 then Hint := ' (a setting is written with its value: [' + Item + '=...])';
          if Length(Choices) > 0 then KnownText := '; or ' + SynthJoinNames(Choices) else KnownText := '';
          Reader.Add(Where, '[' + Item + ']: unknown mark' + SynthDidYouMean(Item, Known) + Hint + '; a mark holds a dynamic ' +
            '(ppp, pp, p, mp, mf, f, ff, fff, dB like -6, < and >, fp, sfz), a setting of ' + Instrument.Name + ' (name=value' +
            KnownText + ') or default');
        end;
      end;
      if SynthStepSounds(Step) then
      begin
        Played := Copy(Settings);
        for SettingPos := 0 to High(StateSet) do
          if StateSet[SettingPos] then Played[SettingPos] := State[SettingPos];
        if not Step.Slur then
        begin
          Phrase := Copy(Played);
          HasPhrase := True;
        end
        else
        begin
          PhraseDiffers := False;
          for SettingPos := 0 to High(Played) do
            if not IsFreeInSlur(Instrument.Settings[SettingPos].Name) then
              if not HasPhrase or (Played[SettingPos] <> Phrase[SettingPos]) then PhraseDiffers := True;
          if PhraseDiffers then
          begin
            Free := nil;
            for ItemPos := 0 to High(csFreeInSlur) do
              if Instrument.SettingIndex(csFreeInSlur[ItemPos]) >= 0 then
              begin
                SetLength(Free, Length(Free) + 1);
                Free[High(Free)] := csFreeInSlur[ItemPos];
              end;
            if Length(Free) = 0 then
            begin
              SetLength(Free, 1);
              Free[0] := 'glide';
            end;
            FreeText := Free[High(Free)];
            if Length(Free) > 1 then
              FreeText := SynthJoinNames(Copy(Free, 0, Length(Free) - 1)) + ' and ' + FreeText;
            Reader.Add(Where, 'a mark changes a setting inside a slur: the slurred notes are one note, so only ' + FreeText +
              ' may change there; close the slur before the mark');
          end;
        end;
        if Step.Slur and not Assigned(Instrument.SlurCheck) then
          Reader.Add(Where, Instrument.Name + ' cannot slur (the notes in parentheses): ' + SynthJoinNames(SynthSlurringNames) +
            ' can; write the notes without ( )')
        else if Step.Slur then
        begin
          Refusal := Instrument.SlurCheck(Instrument, Played);
          if Refusal <> '' then Reader.Add(Where, Instrument.Name + ' ' + Refusal);
        end;
      end;
      Changes := nil;
      if SynthStepSounds(Step) then
      begin
        ChangeCount := 0;
        for SettingPos := 0 to High(StateSet) do
          if StateSet[SettingPos] then
          begin
            SetLength(Changes, ChangeCount + 1);
            Changes[ChangeCount].Name := Instrument.Settings[SettingPos].Name;
            Changes[ChangeCount].Value := State[SettingPos];
            Inc(ChangeCount);
          end;
        SortChanges(Changes);
      end;
      Steps[BarPos][StepPos].Changes := Changes;
    end;
  Result := Reader.Problems.Count = Count;
end;

// Whether a step has marks, a slur or changes: ResolveMarks checks and fills them.
function StepsNeedResolving(const Steps: TSynthPattern): boolean;
var
  BarPos, StepPos: integer;
begin
  Result := False;
  for BarPos := 0 to High(Steps) do
    for StepPos := 0 to High(Steps[BarPos]) do
      with Steps[BarPos][StepPos] do
        if (Length(Marks) > 0) or Slur or (Length(Changes) > 0) then Exit(True);
end;

// ----- parts and tracks ------------------------------------------------------------------------

// A track's part from its settings (HasBase False) or a section's changes to
// Base; BaseInstrument: the track's instrument when the section plays another.
function ReadPart(Reader: TScoreReader; Spec: TJSONObject; const Where: string; Instrument: TSynthInstrument;
  HasBase: boolean; const Base: TSynthTrackPart; BaseInstrument: TSynthInstrument; out Part: TSynthTrackPart): boolean;
var
  Count, BarPos: integer;
  Changed, StepsOk, AccentOk: boolean;
  Value: TJSONData;
  Number: Double;
  Curve: TSynthSectionCurve;
  Given: TJSONObject;
  SettingPos, KeyPos: integer;
  Key, StepsPlace: string;
begin
  Count := Reader.Problems.Count;
  Changed := (BaseInstrument <> nil) and (Instrument <> BaseInstrument);
  if HasBase then Part := Base
  else
  begin
    Part := Default(TSynthTrackPart);
    Part.Octave := Instrument.Octave;
  end;
  Part.Instrument := nil;
  StepsOk := True;
  Value := Member(Spec, 'steps');
  if Value <> nil then
  begin
    try
      Part.Steps := ParseStepsData(Value, True, True);
      if (Instrument.Kind = sikDrum) and SynthPatternPitched(Part.Steps) then
        Reader.Add(Where + '.steps', Instrument.Name + ' has no pitch: use x, X, o, ''.'' and ''-'' (no degrees, voicing notes, notes, ''*'' or '' / , octave marks)');
    except
      on E: ESynthNotation do
      begin
        Reader.Add(Where + '.steps', E.Message);
        Part.Steps := nil;
        StepsOk := False;
      end;
    end;
  end;
  Value := Member(Spec, 'accent');
  AccentOk := True;
  if Value <> nil then
  begin
    try
      Part.Accent := SynthParseAccent(TextOrRepr(Value));
    except
      on E: ESynthNotation do
      begin
        Reader.Add(Where + '.accent', E.Message);
        Part.Accent := nil;
        AccentOk := False;
      end;
    end;
  end;
  if AccentOk and StepsOk and (Part.Accent <> nil) and (Part.Steps <> nil) then
    for BarPos := 0 to High(Part.Steps) do
      if not SynthAccentFits(Part.Accent, Length(Part.Steps[BarPos])) then
      begin
        Reader.Add(Where + '.accent', 'groups ' + SynthAccentText(Part.Accent) + ' (' + IntToStr(SynthAccentCycle(Part.Accent)) +
          ' steps) do not fill bar ' + IntToStr(BarPos + 1) + ' of the steps (' + IntToStr(Length(Part.Steps[BarPos])) +
          ' steps) a whole number of times');
        Break;
      end;
  Value := Member(Spec, 'octave');
  if Value <> nil then
  begin
    if Instrument.Kind = sikDrum then
      Reader.Add(Where + '.octave', Instrument.Name + ' has no pitch')
    else if Reader.Number(Value, Where + '.octave', 0, 8, Number, True) then
      Part.Octave := Round(Number);
  end;
  Value := Member(Spec, 'transpose');
  if Value <> nil then
  begin
    if Reader.Number(Value, Where + '.transpose', -36, 36, Number, True) then Part.Transpose := Round(Number);
    if Instrument.Kind = sikDrum then Reader.Add(Where + '.transpose', Instrument.Name + ' has no pitch');
  end;
  Value := Member(Spec, 'volume');
  if Value <> nil then
  begin
    Part.VolumeDb := 0;
    Part.VolumeCurve := Default(TSynthSectionCurve);
    if ParseCurve(Reader, Value, Where + '.volume', -60, 24, Curve) then
    begin
      if Length(Curve.Points) = 1 then Part.VolumeDb := Curve.Points[0].Value
      else Part.VolumeCurve := Curve;
    end;
  end;
  Value := Member(Spec, 'pan');
  if Value <> nil then
  begin
    if Reader.Number(Value, Where + '.pan', -1, 1, Number) then Part.Pan := Number else Part.Pan := 0;
  end;
  Value := Member(Spec, 'spread');
  if Value <> nil then
  begin
    if Reader.Number(Value, Where + '.spread', 0, 1, Number) then Part.Spread := Number else Part.Spread := 0;
  end;
  ReadBusEffects(Reader, Spec, Where, Part);
  if not HasBase or Changed then Part.Settings := Instrument.DefaultSettings
  else Part.Settings := Copy(Base.Settings);
  Value := Member(Spec, 'settings');
  if Value <> nil then
  begin
    Given := Reader.Mapping(Value, Where + '.settings', Instrument.SettingNames, Instrument.Name + ' settings');
    if Given <> nil then
      for KeyPos := 0 to Given.Count - 1 do
      begin
        Key := RawText(Given.Names[KeyPos]);
        SettingPos := Instrument.SettingIndex(Key);
        if SettingPos < 0 then Continue;
        if SettingFromData(Reader, Instrument.Settings[SettingPos], Given.Items[KeyPos], Where + '.settings.' + Key, Number) then
          Part.Settings[SettingPos] := Number;
      end;
  end;
  if (Part.Steps <> nil) and (Reader.Problems.Count = Count) and StepsNeedResolving(Part.Steps) then
  begin
    if HasMember(Spec, 'steps') then StepsPlace := Where + '.steps' else StepsPlace := Where;
    ResolveMarks(Reader, Part.Steps, StepsPlace, Instrument, Part.Settings);
  end;
  if Changed then Part.Instrument := Instrument;
  Result := Reader.Problems.Count = Count;
end;

function InstrumentRefusal(const Name: string): string;
begin
  Result := 'unknown instrument ' + SynthQuoted(Name) + SynthDidYouMean(Name, SynthInstrumentNames) + ' (instruments: ' +
    SynthJoinNames(SynthInstrumentNames) + ')';
end;

// The instrument a section's changes name (the track's when none): one of the
// track's sort, so its steps can be played; nil after a problem.
function SectionInstrument(Reader: TScoreReader; Changes: TJSONObject; const Where: string; Instrument: TSynthInstrument;
  PlayChords: boolean): TSynthInstrument;
var
  Name, Sort, TrackSort: string;
begin
  if not HasMember(Changes, 'instrument') then Exit(Instrument);
  Name := TextOrRepr(Member(Changes, 'instrument'));
  Result := SynthFindInstrument(Name);
  if Result = nil then
  begin
    Reader.Add(Where + '.instrument', InstrumentRefusal(Name));
    Exit(nil);
  end;
  if (Result.Kind = sikDrum) <> (Instrument.Kind = sikDrum) then
  begin
    if Result.Kind = sikDrum then begin Sort := 'has no pitch'; TrackSort := 'plays notes'; end
    else begin Sort := 'plays notes'; TrackSort := 'has no pitch'; end;
    Reader.Add(Where + '.instrument', Result.Name + ' ' + Sort + ' and the track''s ' + Instrument.Name + ' ' + TrackSort +
      ': a section can change to an instrument that reads the same steps; use a second track');
    Exit(nil);
  end;
  if PlayChords and (Result.Kind <> sikPad) then
  begin
    Reader.Add(Where + '.instrument', Result.Name + ' cannot hold chords and the track has "play": "chords" (' +
      SynthJoinNames(SynthPadNames) + ' can)');
    Exit(nil);
  end;
end;

// The section names Value lists (one name or a list); unknown names are problems.
function ListedSections(Reader: TScoreReader; Value: TJSONData; const Where: string; const Names: TStringArray): TStringArray;
var
  ItemPos: integer;
  Name: string;

  procedure Check(Item: TJSONData);
  begin
    Name := TextOrRepr(Item);
    if not IsText(Item) or not InNames(Name, Names) then
      Reader.Add(Where, 'no section ' + SynthQuoted(Name) + SynthDidYouMean(Name, Names) + ' (sections: ' + SynthJoinNames(Names) + ')')
    else
    begin
      SetLength(Result, Length(Result) + 1);
      Result[High(Result)] := Name;
    end;
  end;

begin
  Result := nil;
  if IsText(Value) then
    Check(Value)
  else if (Value <> nil) and (Value.JSONType = jtArray) then
  begin
    for ItemPos := 0 to Value.Count - 1 do Check(Value.Items[ItemPos]);
  end
  else
    Reader.Add(Where, 'expected a list of section names (' + SynthJoinNames(Names) + ')');
end;

// Steps starting with '-' hold the note sounding when the section starts: the
// track must play in the section just before (round the loop's end for the first).
procedure CheckLeadHolds(Reader: TScoreReader; const Where: string; const Sections: array of TSynthSection;
  const Track: TSynthTrack; Overrides: TJSONObject; Loop: boolean);
var
  SectionPos, BeforePos, PartPos: integer;
  Place: string;
  Change: TJSONData;
begin
  for SectionPos := 0 to High(Sections) do
  begin
    PartPos := SynthPartPos(Track, SectionPos);
    if PartPos < 0 then Continue;
    if (Length(Track.Parts[PartPos].Steps) = 0) or (Track.Parts[PartPos].Steps[0][0].Kind <> sskHold) then Continue;
    if SectionPos > 0 then BeforePos := SectionPos - 1
    else if Loop then BeforePos := High(Sections)
    else BeforePos := -1;
    if (BeforePos >= 0) and (SynthPartPos(Track, BeforePos) >= 0) then Continue;
    Change := Member(Overrides, Sections[SectionPos].Name);
    if (Change <> nil) and (Change.JSONType = jtObject) and HasMember(TJSONObject(Change), 'steps') then
      Place := Where + '.sections.' + Sections[SectionPos].Name + '.steps'
    else
      Place := Where + '.steps';
    if BeforePos < 0 then
      Reader.Add(Place, 'starts with ''-'' in section ' + SynthQuoted(Sections[SectionPos].Name) + ', which starts the piece ("loop": false): ' +
        'a hold needs a note before it (start with a note or x)')
    else
      Reader.Add(Place, 'starts with ''-'' in section ' + SynthQuoted(Sections[SectionPos].Name) + ' (holding on the note the track plays ' +
        'when it starts), but the track rests in ' + SynthQuoted(Sections[BeforePos].Name) + ' just before: start with a note or x');
  end;
end;

// A track; False when it is left out after a problem.
function ReadTrack(Reader: TScoreReader; const Name: string; Spec: TJSONObject; const Where: string;
  const Sections: array of TSynthSection; const Names: TStringArray; Loop: boolean; out Track: TSynthTrack): boolean;
var
  Instrument, Other: TSynthInstrument;
  PlayData, Change: TJSONData;
  Silent, Listed: TStringArray;
  Overrides, Changes: TJSONObject;
  Base, Part: TSynthTrackPart;
  SectionPos, PartCount: integer;
  SectionName, Here, ChangeText: string;
begin
  Result := False;
  Track := Default(TSynthTrack);
  Track.Name := Name;
  if not HasMember(Spec, 'instrument') then
  begin
    Reader.Add(Where, 'missing instrument (instruments: ' + SynthJoinNames(SynthInstrumentNames) + ')');
    Exit;
  end;
  Instrument := SynthFindInstrument(TextOrRepr(Member(Spec, 'instrument')));
  if Instrument = nil then
  begin
    Reader.Add(Where + '.instrument', InstrumentRefusal(TextOrRepr(Member(Spec, 'instrument'))));
    Exit;
  end;
  Track.Instrument := Instrument;
  PlayData := Member(Spec, 'play');
  if not IsNull(PlayData) and not (IsText(PlayData) and (RawText(PlayData.AsString) = 'chords')) then
    Reader.Add(Where + '.play', 'the only value is ''chords'' (hold the progression''s chords), got ' + ReprOf(PlayData) +
      '; for a rhythm use steps');
  Track.PlayChords := IsText(PlayData) and (RawText(PlayData.AsString) = 'chords');
  if Track.PlayChords and (Instrument.Kind <> sikPad) then
    Reader.Add(Where + '.play', Instrument.Name + ' cannot hold chords (' + SynthJoinNames(SynthPadNames) + ' can); play chords in steps ' +
      'with ''*'', e.g. "steps": "*... *..."');
  if Track.PlayChords and HasMember(Spec, 'steps') then
    Reader.Add(Where, 'give "steps" or "play": "chords", not both');
  if HasMember(Spec, 'rest') and HasMember(Spec, 'only') then
    Reader.Add(Where, 'give rest (sections where it is silent) or only (the sections it plays in), not both');
  Silent := nil;
  if HasMember(Spec, 'rest') then Silent := ListedSections(Reader, Member(Spec, 'rest'), Where + '.rest', Names);
  if HasMember(Spec, 'only') then
  begin
    Listed := ListedSections(Reader, Member(Spec, 'only'), Where + '.only', Names);
    Silent := nil;
    for SectionPos := 0 to High(Names) do
      if not InNames(Names[SectionPos], Listed) then
      begin
        SetLength(Silent, Length(Silent) + 1);
        Silent[High(Silent)] := Names[SectionPos];
      end;
  end;
  Overrides := nil;
  if not IsNull(Member(Spec, 'sections')) then
    Overrides := Reader.Mapping(Member(Spec, 'sections'), Where + '.sections', Names, 'section names');
  if not ReadPart(Reader, Spec, Where, Instrument, False, Default(TSynthTrackPart), nil, Base) then Exit;
  PartCount := 0;
  for SectionPos := 0 to High(Sections) do
  begin
    SectionName := Sections[SectionPos].Name;
    Change := Member(Overrides, SectionName);
    if InNames(SectionName, Silent) then
    begin
      if Change <> nil then
        Reader.Add(Where + '.sections.' + SectionName, 'the track rests in this section (rest / only), so these changes never play');
      Continue;
    end;
    Part := Base;
    if Change <> nil then
    begin
      if IsText(Change) then
      begin
        ChangeText := SynthStrip(RawText(Change.AsString));
        if ChangeText = 'rest' then
        begin
          Reader.Add(Where + '.sections.' + SectionName, 'to silence the track here, list the section in rest: ("rest": ["' + SectionName + '"])');
          Continue;
        end;
      end;
      Here := Where + '.sections.' + SectionName;
      Changes := Reader.Mapping(Change, Here, SectionPartKeys, 'changes for the section');
      Other := SectionInstrument(Reader, Changes, Here, Instrument, Track.PlayChords);
      if Other = nil then Continue;
      if not ReadPart(Reader, Changes, Here, Other, True, Base, Instrument, Part) then Continue;
    end;
    if not Track.PlayChords and (Part.Steps = nil) then
    begin
      Reader.Add(Where, 'no steps for section ' + SynthQuoted(SectionName) + ': give steps (e.g. "steps": "x... x... x... x..."), ' +
        '"play": "chords" (pads), or "rest": ["' + SectionName + '"]');
      Continue;
    end;
    Part.SectionIndex := SectionPos;
    SetLength(Track.Parts, PartCount + 1);
    Track.Parts[PartCount] := Part;
    Inc(PartCount);
  end;
  CheckLeadHolds(Reader, Where, Sections, Track, Overrides, Loop);
  Result := True;
end;

// ----- sections and progressions ---------------------------------------------------------------

function NoteOf(Value: TJSONData): integer;
begin
  if IsIntegerLiteral(Value) and (Value.AsFloat >= 0) and (Value.AsFloat <= 127) then Exit(Round(Value.AsFloat));
  Result := SynthNoteNumber(TextOrRepr(Value));
end;

// A list of notes, sorted; nil after a problem.
function NoteList(Reader: TScoreReader; Value: TJSONData; const Where: string): TSynthIntegerArray;
var
  NotePos: integer;
  Failed: boolean;
begin
  Result := nil;
  if (Value = nil) or (Value.JSONType <> jtArray) or (Value.Count = 0) then
  begin
    Reader.Add(Where, 'expected a list of notes, e.g. ["D3", "A3", "D4", "F4"]');
    Exit;
  end;
  SetLength(Result, Value.Count);
  Failed := False;
  for NotePos := 0 to Value.Count - 1 do
    try
      Result[NotePos] := NoteOf(Value.Items[NotePos]);
    except
      on E: ESynthNotation do
      begin
        Reader.Add(Where + '[' + IntToStr(NotePos) + ']', E.Message);
        Failed := True;
      end;
    end;
  if Failed then Exit(nil);
  SynthSortIntegers(Result);
end;

type
  // A chord of a progression as written: the chord, its voicing and bass note.
  TWrittenChord = record
    Chord: TSynthChord;
    Notes: TSynthIntegerArray;
    BassNote: integer;
  end;

// The section's chords: its own progression or the score's, each lasting
// chord_bars bars, repeated from the section's start to fill it.
function ReadProgression(Reader: TScoreReader; Item, Top: TJSONObject; const Where: string; const Key: TSynthKey;
  Bars: integer; Start, Bar: Int64; TimeBeats, TimeUnit: integer): TSynthChordSlots;
var
  Own, Failed: boolean;
  Raw, Per, Entry, ChordData: TJSONData;
  Loc, PerLoc, Here, Symbol: string;
  ChordBars, Beats: Double;
  Words: TStringArray;
  EntryCount, EntryPos, WrittenCount, SlotCount, SlotPos: integer;
  Spec: TJSONObject;
  Written: array of TWrittenChord;
  Notes: TSynthIntegerArray;
  BassNote: integer;
  Chord: TSynthChord;
  SlotLength, SectionEnd, At: Int64;
begin
  Result := nil;
  Own := HasMember(Item, 'progression');
  if Own then
  begin
    Raw := Member(Item, 'progression');
    Loc := Where + '.progression';
  end
  else
  begin
    Raw := Member(Top, 'progression');
    Loc := 'progression';
  end;
  // Absent: no chords; null is refused below (no chords would silence the track's chord notes).
  if Raw = nil then Exit;
  Per := Member(Item, 'chord_bars');
  PerLoc := Where + '.chord_bars';
  if Per = nil then
  begin
    Per := Member(Top, 'chord_bars');
    PerLoc := 'chord_bars';
  end;
  if Per = nil then ChordBars := 1
  else if not Reader.Number(Per, PerLoc, 0.125, 64, ChordBars) then Exit;
  Beats := ChordBars * TimeBeats;
  if Abs(Beats - Round(Beats)) > 1e-9 then
  begin
    Reader.Add(PerLoc, SynthNumberText(ChordBars) + ' bars is not a whole number of beats in ' + IntToStr(TimeBeats) + '/' + IntToStr(TimeUnit));
    Exit;
  end;
  Words := nil;
  if IsText(Raw) then
  begin
    Words := SynthSplitWords(StringReplace(StringReplace(RawText(Raw.AsString), '|', ' ', [rfReplaceAll]), ',', ' ', [rfReplaceAll]));
    EntryCount := Length(Words);
  end
  else if Raw.JSONType = jtArray then EntryCount := Raw.Count
  else EntryCount := 0;
  if EntryCount = 0 then
  begin
    Reader.Add(Loc, 'expected chords, e.g. "i VI III VII" or ["Am", "F", "C", "G"] (Roman numerals of the key or chord names)');
    Exit;
  end;
  Written := nil;
  WrittenCount := 0;
  for EntryPos := 0 to EntryCount - 1 do
  begin
    Here := Loc + '[' + IntToStr(EntryPos) + ']';
    Notes := nil;
    BassNote := csNoBassNote;
    if Words <> nil then Symbol := Words[EntryPos]
    else
    begin
      Entry := Raw.Items[EntryPos];
      if Entry.JSONType = jtObject then
      begin
        Spec := Reader.Mapping(Entry, Here, csChordKeys, 'chord settings');
        if not HasMember(Spec, 'chord') then
        begin
          Reader.Add(Here, 'missing chord (e.g. {"chord": "Dm(add9)", "notes": ["D3", "A3", "D4", "E4", "F4"], "bass": "D2"})');
          Continue;
        end;
        if HasMember(Spec, 'notes') then Notes := NoteList(Reader, Member(Spec, 'notes'), Here + '.notes');
        if HasMember(Spec, 'bass') then
          try
            BassNote := NoteOf(Member(Spec, 'bass'));
          except
            on E: ESynthNotation do Reader.Add(Here + '.bass', E.Message);
          end;
        ChordData := Member(Spec, 'chord');
      end
      else
        ChordData := Entry;
      Symbol := TextOrRepr(ChordData);
    end;
    Failed := False;
    try
      Chord := SynthParseChord(Symbol, Key);
    except
      on E: ESynthNotation do
      begin
        Reader.Add(Here, E.Message);
        Failed := True;
      end;
    end;
    if Failed then Continue;
    SetLength(Written, WrittenCount + 1);
    Written[WrittenCount].Chord := Chord;
    Written[WrittenCount].Notes := Notes;
    Written[WrittenCount].BassNote := BassNote;
    Inc(WrittenCount);
  end;
  if WrittenCount <> EntryCount then Exit;
  SlotLength := Round(ChordBars * Bar);
  SectionEnd := Start + Bars * Bar;
  SlotCount := Ceil((Bars * Bar) / SlotLength);
  SetLength(Result, SlotCount);
  for SlotPos := 0 to SlotCount - 1 do
  begin
    At := Start + SlotPos * SlotLength;
    Result[SlotPos].Chord := Written[SlotPos mod WrittenCount].Chord;
    Result[SlotPos].Key := Key;
    Result[SlotPos].Start := At;
    Result[SlotPos].Length := Min(SlotLength, SectionEnd - At);
    Result[SlotPos].Notes := Written[SlotPos mod WrittenCount].Notes;
    Result[SlotPos].BassNote := Written[SlotPos mod WrittenCount].BassNote;
  end;
end;

function ReadSections(Reader: TScoreReader; Top: TJSONObject; const Key: TSynthKey; Bar: Int64;
  TimeBeats, TimeUnit: integer): TSynthSections;
var
  Raw, NameData, BarsData: TJSONData;
  Single, KeyOk, BarsOk: boolean;
  EntryCount, EntryPos, FirstBar, SectionCount: integer;
  Where, BarsWhere, Name: string;
  Item: TJSONObject;
  Seen: TStringArray;
  BarCount: Double;
  SectionKey: TSynthKey;
begin
  Result := nil;
  Raw := Member(Top, 'sections');
  Single := IsNull(Raw);
  if Single then
  begin
    if not HasMember(Top, 'bars') then
    begin
      Reader.Add('bars', 'missing: give the length in bars ("bars": 16) or a list of sections ("sections": [{"name": "intro", "bars": 4}, ...])');
      Exit;
    end;
    EntryCount := 1;
  end
  else
  begin
    if HasMember(Top, 'bars') then
      Reader.Add('bars', 'give either bars or sections (the sections'' bars add up to the length), not both');
    if (Raw.JSONType <> jtArray) or (Raw.Count = 0) then
    begin
      Reader.Add('sections', 'expected a list of sections, e.g. [{"name": "intro", "bars": 4}, {"name": "main", "bars": 16}]');
      Exit;
    end;
    EntryCount := Raw.Count;
  end;
  FirstBar := 0;
  SectionCount := 0;
  Seen := nil;
  for EntryPos := 0 to EntryCount - 1 do
  begin
    if Single then
    begin
      Where := 'bars';
      Item := nil;
      Name := 'main';
      BarsData := Member(Top, 'bars');
      BarsWhere := 'bars';
    end
    else
    begin
      Where := 'sections[' + IntToStr(EntryPos) + ']';
      Item := Reader.Mapping(Raw.Items[EntryPos], Where, csSectionKeys, 'section settings');
      NameData := Member(Item, 'name');
      if NameData = nil then Name := '' else Name := TextOrRepr(NameData);
      if not IsText(NameData) or not NameMatches(Name) then
      begin
        Reader.Add(Where + '.name', 'a section needs a name of lower-case letters, digits and _ (e.g. intro, lift), got ' + ReprOf(NameData));
        Continue;
      end;
      BarsData := Member(Item, 'bars');
      BarsWhere := Where + '.bars';
    end;
    if InNames(Name, Seen) then
    begin
      Reader.Add(Where + '.name', 'section ' + SynthQuoted(Name) + ' is already used; give each section its own name');
      Continue;
    end;
    SetLength(Seen, Length(Seen) + 1);
    Seen[High(Seen)] := Name;
    BarsOk := Reader.Number(BarsData, BarsWhere, 1, csSynthMaxBars, BarCount, True);
    SectionKey := Key;
    KeyOk := True;
    if HasMember(Item, 'key') then
      try
        SectionKey := SynthParseKey(TextOrRepr(Member(Item, 'key')));
      except
        on E: ESynthNotation do
        begin
          Reader.Add(Where + '.key', E.Message);
          KeyOk := False;
        end;
      end;
    if not (BarsOk and KeyOk) then Continue;
    SetLength(Result, SectionCount + 1);
    Result[SectionCount].Name := Name;
    Result[SectionCount].FirstBar := FirstBar;
    Result[SectionCount].Bars := Round(BarCount);
    Result[SectionCount].Key := SectionKey;
    Result[SectionCount].Chords := ReadProgression(Reader, Item, Top, Where, SectionKey, Round(BarCount), FirstBar * Bar, Bar,
      TimeBeats, TimeUnit);
    Inc(SectionCount);
    FirstBar := FirstBar + Round(BarCount);
  end;
  if FirstBar > csSynthMaxBars then
    Reader.Add('sections', IntToStr(FirstBar) + ' bars in all; at most ' + IntToStr(csSynthMaxBars));
end;

function ReadTracks(Reader: TScoreReader; TracksObj: TJSONObject; const Sections: TSynthSections;
  const Unchorded: TStringArray; Loop: boolean): TSynthTracks;
var
  Names, TrackNames, Targets, Pitched: TStringArray;
  TrackPos, SectionPos, PartPos, TargetPos, TrackCount: integer;
  Name, Where, Target, Held: string;
  Spec: TJSONObject;
  Track: TSynthTrack;
  PlaysUnchorded: boolean;
begin
  Result := nil;
  if (TracksObj = nil) or (TracksObj.Count = 0) then Reader.Add('tracks', 'a score needs at least one track');
  Names := nil;
  SetLength(Names, Length(Sections));
  for SectionPos := 0 to High(Sections) do Names[SectionPos] := Sections[SectionPos].Name;
  TrackNames := nil;
  TrackCount := 0;
  if TracksObj <> nil then
    for TrackPos := 0 to TracksObj.Count - 1 do
    begin
      Name := RawText(TracksObj.Names[TrackPos]);
      SetLength(TrackNames, Length(TrackNames) + 1);
      TrackNames[High(TrackNames)] := Name;
      Where := 'tracks.' + Name;
      if not NameMatches(Name) then
      begin
        Reader.Add(Where, 'a track name is lower-case letters, digits and _ (e.g. bass, lead_2)');
        Continue;
      end;
      Spec := Reader.Mapping(TracksObj.Items[TrackPos], Where, TrackKeys, 'track settings');
      if ReadTrack(Reader, Name, Spec, Where, Sections, Names, Loop, Track) then
      begin
        SetLength(Result, TrackCount + 1);
        Result[TrackCount] := Track;
        Inc(TrackCount);
      end;
    end;
  for TrackPos := 0 to High(Result) do
  begin
    Targets := nil;
    for PartPos := 0 to High(Result[TrackPos].Parts) do
      if Result[TrackPos].Parts[PartPos].Duck.IsOn and not InNames(Result[TrackPos].Parts[PartPos].Duck.Target, Targets) then
      begin
        SetLength(Targets, Length(Targets) + 1);
        Targets[High(Targets)] := Result[TrackPos].Parts[PartPos].Duck.Target;
      end;
    for TargetPos := 1 to High(Targets) do
    begin
      Held := Targets[TargetPos];
      PartPos := TargetPos - 1;
      while (PartPos >= 0) and (Targets[PartPos] > Held) do
      begin
        Targets[PartPos + 1] := Targets[PartPos];
        Dec(PartPos);
      end;
      Targets[PartPos + 1] := Held;
    end;
    for TargetPos := 0 to High(Targets) do
    begin
      Target := Targets[TargetPos];
      if Target = Result[TrackPos].Name then
        Reader.Add('tracks.' + Result[TrackPos].Name + '.duck', 'a track cannot duck under itself; name the kick ("duck": "kick") or beat')
      else if (Target <> 'beat') and not InNames(Target, TrackNames) then
        Reader.Add('tracks.' + Result[TrackPos].Name + '.duck', 'no track ' + SynthQuoted(Target) +
          SynthDidYouMean(Target, JoinedNames(TrackNames, ['beat'])) + ' (tracks: ' + SynthJoinNames(TrackNames) + '; or beat: every beat)');
    end;
  end;
  Pitched := nil;
  for TrackPos := 0 to High(Result) do
  begin
    if Result[TrackPos].Instrument.Kind = sikDrum then Continue;
    PlaysUnchorded := False;
    for PartPos := 0 to High(Result[TrackPos].Parts) do
      if InNames(Sections[Result[TrackPos].Parts[PartPos].SectionIndex].Name, Unchorded) then PlaysUnchorded := True;
    if PlaysUnchorded then
    begin
      SetLength(Pitched, Length(Pitched) + 1);
      Pitched[High(Pitched)] := Result[TrackPos].Name;
    end;
  end;
  if Length(Pitched) > 0 then
    // The original's rule: a pitched track needs chords even when its steps are note names only.
    Reader.Add('progression', 'missing: tracks ' + SynthJoinNames(Pitched) + ' are not drums, and a track that is not a drum ' +
      'needs chords, even one that plays note names only; give a progression (e.g. "progression": "i VI III VII", or one ' +
      'chord such as "progression": "Am" for a track of note names) for the score or for sections ' + SynthJoinNames(Unchorded));
end;

// 'N/D': 1-16 beats over 2, 4 or 8; False after a problem.
function ReadTime(Reader: TScoreReader; Value: TJSONData; out TimeBeats, TimeUnit: integer): boolean;
var
  Written: string;
  SlashPos, CharPos: integer;
begin
  TimeBeats := 4;
  TimeUnit := 4;
  if Value = nil then Exit(True);
  Written := SynthStrip(TextOrRepr(Value));
  SlashPos := Pos('/', Written);
  Result := (SlashPos in [2, 3]) and (Length(Written) = SlashPos + 1) and (Written[SlashPos + 1] in ['2', '4', '8']);
  for CharPos := 1 to SlashPos - 1 do
    if not (Written[CharPos] in ['0'..'9']) then Result := False;
  if Result then
  begin
    TimeBeats := StrToInt(Copy(Written, 1, SlashPos - 1));
    TimeUnit := Ord(Written[SlashPos + 1]) - Ord('0');
    Result := (TimeBeats >= 1) and (TimeBeats <= 16);
  end;
  if not Result then
  begin
    Reader.Add('time', 'write the time signature like "4/4", "3/4" or "6/8" (beats 1-16 over 2, 4 or 8), got ' + ReprOf(Value));
    TimeBeats := 4;
    TimeUnit := 4;
  end;
end;

// title or description: any value Python's str() writes; a list or an object is refused.
function ReadFreeText(Reader: TScoreReader; Value: TJSONData; const Where: string): string;
begin
  Result := '';
  if Value = nil then Exit;
  if TextOf(Value, Result) then Exit;
  if IsNumber(Value) then Exit(SynthNumberText(Value.AsFloat, True));
  Reader.Add(Where, 'expected text, got ' + TypeWords(Value));
end;

function Utf8Bytes(Code: longword): string;
begin
  if Code < $80 then Result := Chr(Code)
  else if Code < $800 then Result := Chr($C0 or (Code shr 6)) + Chr($80 or (Code and $3F))
  else if Code < $10000 then
    Result := Chr($E0 or (Code shr 12)) + Chr($80 or ((Code shr 6) and $3F)) + Chr($80 or (Code and $3F))
  else
    Result := Chr($F0 or (Code shr 18)) + Chr($80 or ((Code shr 12) and $3F)) + Chr($80 or ((Code shr 6) and $3F)) +
      Chr($80 or (Code and $3F));
end;

type
  // Place: "line R, column C" of the fault.
  EScoreJson = class(Exception)
  public
    Place: string;
  end;

  { Reads a score's JSON text into fpjson values. Not fpjson's own reader: that
    one turns non-ASCII text into '?' unless the system code page is UTF-8,
    joins two \u escapes as one character and recurses without a limit. Strict
    JSON (as Python's json); a refusal raises EScoreJson "line R, column C: ...". }
  // Coded by Claude (AI).
  TScoreJsonReader = class
  private
    Text: string;
    At, Size, Line, LineStart: integer;
    procedure Fail(BytePos: integer; const Message: string);
    procedure SkipSpace;
    function ReadString: UTF8String;
    function ReadNumber: TJSONData;
    function ReadWord: TJSONData;
    function ReadValue(Depth: integer): TJSONData;
    function ReadObject(Depth: integer): TJSONData;
    function ReadArray(Depth: integer): TJSONData;
  public
    // The value of the whole text; nil for a text of only whitespace.
    function Read(const ScoreText: string): TJSONData;
  end;

procedure TScoreJsonReader.Fail(BytePos: integer; const Message: string);
var
  Error: EScoreJson;
  Place: string;
begin
  Place := 'line ' + IntToStr(Line) + ', column ' +
    IntToStr(SynthCharIndex(Copy(Text, LineStart, BytePos - LineStart + 1), BytePos - LineStart + 1));
  Error := EScoreJson.Create(Place + ': ' + Message);
  Error.Place := Place;
  raise Error;
end;

procedure TScoreJsonReader.SkipSpace;
begin
  while (At <= Size) and (Text[At] in [' ', #9, #10, #13]) do
  begin
    if Text[At] = #10 then
    begin
      Inc(Line);
      LineStart := At + 1;
    end;
    Inc(At);
  end;
end;

function TScoreJsonReader.ReadString: UTF8String;
var
  Count, Code, Low, Start, CharSize: integer;
  Bytes: string;

  function HexAt(From: integer): integer;
  var
    DigitPos: integer;
  begin
    Result := 0;
    if From + 3 > Size then Exit(-1);
    for DigitPos := From to From + 3 do
      case Text[DigitPos] of
        '0'..'9': Result := Result * 16 + Ord(Text[DigitPos]) - Ord('0');
        'a'..'f': Result := Result * 16 + Ord(Text[DigitPos]) - Ord('a') + 10;
        'A'..'F': Result := Result * 16 + Ord(Text[DigitPos]) - Ord('A') + 10;
      else
        Exit(-1);
      end;
  end;

  procedure Put(const More: string);
  begin
    Move(More[1], Result[Count + 1], Length(More));
    Inc(Count, Length(More));
  end;

begin
  Start := At;
  Inc(At);
  // Escapes only shorten the text: the bytes up to the closing quote are enough room.
  Result := '';
  SetLength(Result, Size - At + 1);
  Count := 0;
  while True do
  begin
    if At > Size then Fail(Start, 'not valid JSON: the text ends inside the string that starts here (a closing " is missing)');
    case Text[At] of
      '"':
        begin
          Inc(At);
          Break;
        end;
      #0..#31:
        Fail(At, 'not valid JSON: a line break or control character inside a string (write \n or \t)');
      '\':
        begin
          if At = Size then Fail(At, 'not valid JSON: the text ends inside the string');
          case Text[At + 1] of
            '"', '\', '/': Bytes := Text[At + 1];
            'b': Bytes := #8;
            'f': Bytes := #12;
            'n': Bytes := #10;
            'r': Bytes := #13;
            't': Bytes := #9;
            'u':
              begin
                Code := HexAt(At + 2);
                if Code < 0 then Fail(At, 'not valid JSON: \u takes four hex digits (é)');
                if (Code >= $D800) and (Code <= $DBFF) and (At + 11 <= Size) and (Text[At + 6] = '\') and (Text[At + 7] = 'u') then
                begin
                  Low := HexAt(At + 8);
                  if (Low >= $DC00) and (Low <= $DFFF) then
                  begin
                    Code := $10000 + ((Code - $D800) shl 10) + (Low - $DC00);
                    Inc(At, 6);
                  end;
                end;
                // A lone surrogate is no character: Python keeps it, UTF-8 cannot.
                if (Code >= $D800) and (Code <= $DFFF) then Code := $FFFD;
                Bytes := Utf8Bytes(Code);
                Inc(At, 4);
              end;
          else
            Fail(At, 'not valid JSON: ''\' + Copy(Text, At + 1, SynthCharLength(Text, At + 1)) + ''' is no escape (\" \\ \/ \b \f \n \r \t \uXXXX)');
          end;
          Put(Bytes);
          Inc(At, 2);
        end;
    else
      CharSize := SynthCharLength(Text, At);
      if (CharSize = 1) and (Ord(Text[At]) >= $80) then Fail(At, 'the text is not UTF-8 (save the score as UTF-8)');
      Put(Copy(Text, At, CharSize));
      Inc(At, CharSize);
    end;
  end;
  SetLength(Result, Count);
end;

function TScoreJsonReader.ReadNumber: TJSONData;
var
  Start, IntStart: integer;
  Token: string;
  Whole: boolean;
  Value: Double;
  IntValue: Int64;

  procedure Digits;
  begin
    if (At > Size) or not (Text[At] in ['0'..'9']) then
      Fail(Start, 'not valid JSON: a number is written like 12, -0.5 or 1e3');
    while (At <= Size) and (Text[At] in ['0'..'9']) do Inc(At);
  end;

begin
  Start := At;
  if Text[At] = '-' then Inc(At);
  IntStart := At;
  Digits;
  if (Text[IntStart] = '0') and (At - IntStart > 1) then
    Fail(Start, 'not valid JSON: a number does not start with 0 (write 7, not 07)');
  Whole := True;
  if (At <= Size) and (Text[At] = '.') then
  begin
    Inc(At);
    Digits;
    Whole := False;
  end;
  if (At <= Size) and (Text[At] in ['e', 'E']) then
  begin
    Inc(At);
    if (At <= Size) and (Text[At] in ['+', '-']) then Inc(At);
    Digits;
    Whole := False;
  end;
  Token := Copy(Text, Start, At - Start);
  if Whole and TryStrToInt64(Token, IntValue) then
  begin
    if (IntValue >= Low(integer)) and (IntValue <= High(integer)) then Result := TJSONIntegerNumber.Create(integer(IntValue))
    else Result := TJSONInt64Number.Create(IntValue);
    Exit;
  end;
  // Beyond about 1e308 a number is +-inf, as Python reads it; each place refuses it.
  SynthReadNumber(Token, Value);
  if not Whole then Exit(TJSONFloatNumber.Create(Value));
  // An integer beyond Int64 keeps its digits for the refusals (Python's int).
  Result := TSynthJSONLongInteger.Create(Value);
  TSynthJSONLongInteger(Result).Digits := Token;
end;

function TScoreJsonReader.ReadWord: TJSONData;
const
  csWords: array[0..2] of string = ('true', 'false', 'null');
var
  WordPos: integer;
begin
  for WordPos := 0 to High(csWords) do
    if Copy(Text, At, Length(csWords[WordPos])) = csWords[WordPos] then
    begin
      Inc(At, Length(csWords[WordPos]));
      case WordPos of
        0: Exit(TJSONBoolean.Create(True));
        1: Exit(TJSONBoolean.Create(False));
      else
        Exit(TJSONNull.Create);
      end;
    end;
  Fail(At, 'not valid JSON: expected a value (an object {...}, a list [...], text in double quotes, a number, true, false or null)');
  Result := nil;
end;

function TScoreJsonReader.ReadObject(Depth: integer): TJSONData;
var
  Obj: TJSONObject;
  Name: UTF8String;
  NameAt: integer;
begin
  Obj := TJSONObject.Create;
  Result := Obj;
  try
    Inc(At);
    SkipSpace;
    if (At <= Size) and (Text[At] = '}') then
    begin
      Inc(At);
      Exit;
    end;
    while True do
    begin
      if (At > Size) or (Text[At] <> '"') then Fail(At, 'not valid JSON: expected a key in double quotes');
      NameAt := At;
      Name := ReadString;
      if Length(Name) > csSynthMaxKeyBytes then
        Fail(NameAt, 'a key of ' + IntToStr(Length(Name)) + ' bytes; a key is at most ' + IntToStr(csSynthMaxKeyBytes) +
          ' bytes (' + IntToStr(csSynthMaxKeyBytes) + ' letters a-z): write a shorter one');
      if Obj.IndexOfName(Name) >= 0 then
        Fail(NameAt, 'the key ' + SynthQuoted(RawText(Name)) + ' is written twice in one object; write each key once (keep the value you mean)');
      SkipSpace;
      if (At > Size) or (Text[At] <> ':') then Fail(At, 'not valid JSON: expected '':'' after the key');
      Inc(At);
      Obj.Add(Name, ReadValue(Depth));
      SkipSpace;
      if (At <= Size) and (Text[At] = ',') then
      begin
        Inc(At);
        SkipSpace;
        Continue;
      end;
      if (At <= Size) and (Text[At] = '}') then
      begin
        Inc(At);
        Break;
      end;
      Fail(At, 'not valid JSON: expected '','' or ''}'' after a member of the object');
    end;
  except
    Obj.Free;
    raise;
  end;
end;

function TScoreJsonReader.ReadArray(Depth: integer): TJSONData;
var
  List: TJSONArray;
begin
  List := TJSONArray.Create;
  Result := List;
  try
    Inc(At);
    SkipSpace;
    if (At <= Size) and (Text[At] = ']') then
    begin
      Inc(At);
      Exit;
    end;
    while True do
    begin
      List.Add(ReadValue(Depth));
      SkipSpace;
      if (At <= Size) and (Text[At] = ',') then
      begin
        Inc(At);
        Continue;
      end;
      if (At <= Size) and (Text[At] = ']') then
      begin
        Inc(At);
        Break;
      end;
      Fail(At, 'not valid JSON: expected '','' or '']'' after an item of the list');
    end;
  except
    List.Free;
    raise;
  end;
end;

function TScoreJsonReader.ReadValue(Depth: integer): TJSONData;
begin
  SkipSpace;
  if At > Size then Fail(At, 'not valid JSON: the text ends where a value is expected');
  case Text[At] of
    '{', '[':
      begin
        if Depth >= csSynthMaxScoreDepth then
          Fail(At, 'lists and objects nested more than ' + IntToStr(csSynthMaxScoreDepth) +
            ' deep; a score nests at most 7 (a point of a curve in a section''s changes)');
        if Text[At] = '{' then Result := ReadObject(Depth + 1) else Result := ReadArray(Depth + 1);
      end;
    '"': Result := TJSONString.Create(ReadString);
    '-', '0'..'9': Result := ReadNumber;
  else
    Result := ReadWord;
  end;
end;

function TScoreJsonReader.Read(const ScoreText: string): TJSONData;
begin
  Text := ScoreText;
  Size := Length(Text);
  At := 1;
  // A UTF-8 byte order mark is skipped.
  if Copy(Text, 1, 3) = #$EF#$BB#$BF then At := 4;
  Line := 1;
  LineStart := At;
  SkipSpace;
  if At > Size then Exit(nil);
  Result := ReadValue(0);
  try
    SkipSpace;
    if At <= Size then Fail(At, 'not valid JSON: more text after the end of the score''s object');
  except
    Result.Free;
    raise;
  end;
end;

function ParseScoreJson(const ScoreText, Origin: string): TJSONData;
var
  Reader: TScoreJsonReader;
begin
  if Length(ScoreText) > csSynthMaxScoreBytes then
    RaiseProblems(Origin, ['score: the text is longer than ' + IntToStr(csSynthMaxScoreBytes) + ' bytes, the most a score ' +
      'may hold (the longest example holds about 48000)'], ['score']);
  Reader := TScoreJsonReader.Create;
  try
    try
      Result := Reader.Read(ScoreText);
    except
      on E: EScoreJson do RaiseProblems(Origin, [E.Message], [E.Place]);
    end;
  finally
    Reader.Free;
  end;
end;

function SynthParseScoreJSON(const ScoreText: string; const Origin: string): TJSONData;
begin
  Result := ParseScoreJson(ScoreText, Origin);
end;

function SynthReadScore(const ScoreText: string; const Origin: string): TSynthScore;
var
  Data: TJSONData;
begin
  Data := ParseScoreJson(ScoreText, Origin);
  try
    Result := SynthReadScoreData(Data, Origin);
  finally
    Data.Free;
  end;
end;

function SynthReadScoreData(Data: TJSONData; const Origin: string): TSynthScore;
var
  Value, TracksData: TJSONData;
  Reader: TScoreReader;
  Top, MasterObj, TracksObj: TJSONObject;
  KeyOk, TempoOk: boolean;
  Number: Double;
  SectionPos, EntryPos, TotalBars: integer;
  Declared, Unchorded: TStringArray;
  Entry: TJSONData;
  Place: string;
begin
  Result := Default(TSynthScore);
  Result.Origin := Origin;
  Reader := TScoreReader.Create;
  try
    // null too, as the original reads it.
    if IsNull(Data) then
    begin
      Reader.Add('score', 'the file is empty');
      RaiseUniqueProblems(Origin, Reader);
    end;
    Top := nil;
    if Data.JSONType <> jtObject then
      Reader.Add('score', 'expected a mapping of score settings (' + SynthJoinNames(csTopKeys) + '), got ' + TypeWords(Data))
    else
      Top := Reader.Mapping(Data, '', csTopKeys, 'score settings');
    Value := Member(Top, 'version');
    if (Value <> nil) and not (IsNumber(Value) and (Value.AsFloat = csSynthScoreVersion)) then
      Reader.Add('version', 'this Synth reads score files of version ' + IntToStr(csSynthScoreVersion) + ', got ' + ReprOf(Value));
    if not HasMember(Top, 'key') then Reader.Add('key', 'missing (e.g. "key": "A minor")');
    if not HasMember(Top, 'tempo') then Reader.Add('tempo', 'missing (quarter notes per minute, e.g. "tempo": 112)');
    if not HasMember(Top, 'tracks') then Reader.Add('tracks', 'missing');
    KeyOk := False;
    if HasMember(Top, 'key') then
      try
        Result.Key := SynthParseKey(TextOrRepr(Member(Top, 'key')));
        KeyOk := True;
      except
        on E: ESynthNotation do Reader.Add('key', E.Message);
      end;
    TempoOk := HasMember(Top, 'tempo') and Reader.Number(Member(Top, 'tempo'), 'tempo', csSynthTempoLow, csSynthTempoHigh, Result.Tempo);
    ReadTime(Reader, Member(Top, 'time'), Result.TimeBeats, Result.TimeUnit);
    Result.Seed := 1;
    if HasMember(Top, 'seed') and Reader.Number(Member(Top, 'seed'), 'seed', 0, 2147483647.0, Number, True) then
      Result.Seed := Round(Number);
    Result.Loop := True;
    Value := Member(Top, 'loop');
    if Value <> nil then
    begin
      if Value.JSONType = jtBoolean then Result.Loop := Value.AsBoolean
      else Reader.Add('loop', 'expected true (a seamless loop, the default) or false (one pass with an ending), got ' + ReprOf(Value));
    end;
    Result.Title := ReadFreeText(Reader, Member(Top, 'title'), 'title');
    Result.Description := ReadFreeText(Reader, Member(Top, 'description'), 'description');
    Result.Lowpass := csSynthDefaultLowpass;
    Result.Highpass := csSynthDefaultHighpass;
    if HasMember(Top, 'master') then
    begin
      MasterObj := Reader.Mapping(Member(Top, 'master'), 'master', csMasterKeys, 'master settings');
      if HasMember(MasterObj, 'lowpass') and Reader.Number(Member(MasterObj, 'lowpass'), 'master.lowpass', 1000, 16000, Number) then
        Result.Lowpass := Number;
      if HasMember(MasterObj, 'highpass') and Reader.Number(Member(MasterObj, 'highpass'), 'master.highpass', 10, 200, Number) then
        Result.Highpass := Number;
    end;
    TracksObj := nil;
    TracksData := Member(Top, 'tracks');
    if not IsNull(TracksData) then
    begin
      if TracksData.JSONType = jtObject then TracksObj := TJSONObject(TracksData)
      else Reader.Add('tracks', 'expected an object of track name to track (e.g. "kick": {"instrument": "kick", "steps": "x... x... x... x..."})');
    end;
    // Stand-ins after a problem, so the rest of the score is still checked.
    if not KeyOk then Result.Key := SynthParseKey('C major');
    if not TempoOk then Result.Tempo := 120.0;
    Result.Beat := Trunc(csSynthScoreRate * 60 / Result.Tempo);
    Result.Beat := Result.Beat - Result.Beat mod 4;
    Result.Bar := Result.Beat * Result.TimeBeats * 4 div Result.TimeUnit;
    Result.Sections := ReadSections(Reader, Top, Result.Key, Result.Bar, Result.TimeBeats, Result.TimeUnit);
    TotalBars := SynthScoreBars(Result);
    if (Length(Result.Sections) > 0) and (TotalBars * Result.Bar / csSynthScoreRate > csSynthMaxSeconds) then
    begin
      if HasMember(Top, 'sections') then Place := 'sections' else Place := 'bars';
      Reader.Add(Place, 'the piece lasts ' + IntToStr(Round(TotalBars * Result.Bar / csSynthScoreRate)) + ' s; at most ' +
        SynthNumberText(csSynthMaxSeconds) + ' s');
    end;
    Declared := nil;
    Value := Member(Top, 'sections');
    if (Value <> nil) and (Value.JSONType = jtArray) then
      for EntryPos := 0 to Value.Count - 1 do
      begin
        Entry := Value.Items[EntryPos];
        if (Entry.JSONType = jtObject) and HasMember(TJSONObject(Entry), 'progression') then
        begin
          SetLength(Declared, Length(Declared) + 1);
          Declared[High(Declared)] := TextOrRepr(Member(TJSONObject(Entry), 'name'));
        end;
      end;
    Unchorded := nil;
    if not HasMember(Top, 'progression') then
      for SectionPos := 0 to High(Result.Sections) do
        if not InNames(Result.Sections[SectionPos].Name, Declared) then
        begin
          SetLength(Unchorded, Length(Unchorded) + 1);
          Unchorded[High(Unchorded)] := Result.Sections[SectionPos].Name;
        end;
    Result.Tracks := ReadTracks(Reader, TracksObj, Result.Sections, Unchorded, Result.Loop);
    if Reader.Problems.Count > 0 then RaiseUniqueProblems(Origin, Reader);
  finally
    Reader.Free;
  end;
end;

function SynthLoadScore(const FileName: string): TSynthScore;
begin
  Result := SynthReadScore(SynthLoadScoreText(FileName), FileName);
end;

function SynthLoadScoreText(const FileName: string): string;
var
  Source: TFileStream;
  ScoreText: string;
begin
  if not FileExists(FileName) then RaiseProblems(FileName, ['file: there is no score file ' + SynthQuoted(FileName)], ['file']);
  Source := nil;
  ScoreText := '';
  try
    try
      Source := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
      // Past the limit only its size is read: the reader refuses it.
      SetLength(ScoreText, Min(Source.Size, Int64(csSynthMaxScoreBytes) + 1));
      if ScoreText <> '' then Source.ReadBuffer(ScoreText[1], Length(ScoreText));
    except
      on E: Exception do RaiseProblems(FileName, ['file: the score file cannot be read (' + E.Message + ')'], ['file']);
    end;
  finally
    Source.Free;
  end;
  Result := ScoreText;
end;

// ----- the effects catalogue -------------------------------------------------------------------

function AddEffect(const Name, Words, Example: string): integer;
begin
  Result := Length(Effects);
  SetLength(Effects, Result + 1);
  Effects[Result].Name := Name;
  Effects[Result].Words := Words;
  Effects[Result].Example := Example;
end;

procedure AddField(EffectPos: integer; const Name: string; DefaultKind: TSynthFieldDefault; DefaultNumber: Double;
  DefaultBoolean: boolean; const DefaultText: string; HasRange: boolean; LowValue, HighValue: Double; const Words: string);
var
  FieldPos: integer;
begin
  FieldPos := Length(Effects[EffectPos].Fields);
  SetLength(Effects[EffectPos].Fields, FieldPos + 1);
  Effects[EffectPos].Fields[FieldPos].Name := Name;
  Effects[EffectPos].Fields[FieldPos].Words := Words;
  Effects[EffectPos].Fields[FieldPos].DefaultKind := DefaultKind;
  Effects[EffectPos].Fields[FieldPos].DefaultNumber := DefaultNumber;
  Effects[EffectPos].Fields[FieldPos].DefaultBoolean := DefaultBoolean;
  Effects[EffectPos].Fields[FieldPos].DefaultText := DefaultText;
  Effects[EffectPos].Fields[FieldPos].HasRange := HasRange;
  Effects[EffectPos].Fields[FieldPos].Low := LowValue;
  Effects[EffectPos].Fields[FieldPos].High := HighValue;
end;

// The original's EFFECTS, in its order.
procedure AddEffects;
var
  Effect: integer;
begin
  Effect := AddEffect('volume', 'the track''s level in dB (0 = the instrument''s normal level); a curve fades or swells it',
    '"volume": {"from": -18, "to": 0}');
  AddField(Effect, 'value', sfdNumber, 0.0, False, '', True, -60.0, 24.0,
    'dB: a number or a curve');
  Effect := AddEffect('pan', 'where the track sits, -1 left .. 1 right',
    '"pan": -0.3');
  AddField(Effect, 'value', sfdNumber, 0.0, False, '', True, -1.0, 1.0,
    'a number');
  Effect := AddEffect('spread', 'steps alternate sides: even steps this far left of pan, odd steps as far right (hats, ostinatos)',
    '"spread": 0.25');
  AddField(Effect, 'value', sfdNumber, 0.0, False, '', True, 0.0, 1.0,
    'a number');
  Effect := AddEffect('width', 'stereo width of the track''s sound: 0 mono, 1 as it is, 2 extra wide (mid/side); a curve opens it up',
    '"width": 1.4');
  AddField(Effect, 'value', sfdNumber, 1.0, False, '', True, 0.0, 2.0,
    'a number or a curve');
  Effect := AddEffect('lowpass', 'a low-pass filter on the track (12 dB per octave); a curve is a filter sweep (the trance build: dark to bright)',
    '"lowpass": [[0, 800], [8, 3200]]');
  AddField(Effect, 'value', sfdNone, 0, False, '', True, 40.0, 16000.0,
    'Hz: a number or a curve');
  Effect := AddEffect('highpass', 'a high-pass filter on the track (12 dB per octave): thins it out; a curve sweeps it',
    '"highpass": {"from": 600, "to": 40}');
  AddField(Effect, 'value', sfdNone, 0, False, '', True, 20.0, 8000.0,
    'Hz: a number or a curve');
  Effect := AddEffect('duck', 'side-chain ducking: the track dips at every hit of another track and swells back (the pumping pad)',
    '"duck": {"to": "kick", "depth": 0.5, "release": 0.15}   (or "duck": "kick")');
  AddField(Effect, 'to', sfdText, 0, False, 'kick', False, 0, 0,
    'the track whose hits it ducks under, or beat (every beat)');
  AddField(Effect, 'depth', sfdNumber, 0.45, False, '', True, 0.0, 1.0,
    'how far it dips: 0 not at all, 1 to silence');
  AddField(Effect, 'release', sfdNumber, 0.15, False, '', True, 0.03, 1.0,
    'seconds to swell back');
  AddField(Effect, 'follow', sfdBoolean, 0, False, '', False, 0, 0,
    'true: each dip follows the hit''s level (a soft o hit dips half as deep, an accent X 1.5 times, at most to silence); false: every hit dips as deep');
  Effect := AddEffect('gate', 'a rhythmic gate (trance gate): the sound passes on the pattern''s hits and is held down between them',
    '"gate": {"steps": "X.xX .xX. X.xX .x-x", "duty": 0.55}   (or "gate": "x.x.x.x.")');
  AddField(Effect, 'steps', sfdNone, 0, False, '', False, 0, 0,
    'a drum pattern: x or X opens fully, o or x? opens to 0.4, - keeps it open a step longer, . closed');
  AddField(Effect, 'duty', sfdNumber, 0.55, False, '', True, 0.1, 1.0,
    'share of each step it stays open');
  AddField(Effect, 'floor', sfdNumber, 0.08, False, '', True, 0.0, 1.0,
    'level between the hits (0 silent)');
  Effect := AddEffect('echo', 'echoes (delay) of every note, each quieter; ping-pong between the sides',
    '"echo": {"delay": 0.75, "feedback": 0.35, "repeats": 2}');
  AddField(Effect, 'delay', sfdNumber, 0.75, False, '', True, 0.05, 4.0,
    'beats between echoes (0.75 = a dotted eighth)');
  AddField(Effect, 'feedback', sfdNumber, 0.35, False, '', True, 0.0, 0.9,
    'each echo''s level against the one before');
  AddField(Effect, 'repeats', sfdWhole, 2.0, False, '', True, 1.0, 12.0,
    'how many echoes');
  AddField(Effect, 'pingpong', sfdBoolean, 0, True, '', False, 0, 0,
    'true: the echoes alternate sides; false: they stay where the note is');
  Effect := AddEffect('reverb', 'a room or hall around the track: a soft decaying tail, wider than the sound',
    '"reverb": {"size": 2.5, "mix": 0.3}');
  AddField(Effect, 'size', sfdNumber, 1.8, False, '', True, 0.2, 8.0,
    'seconds the tail takes to die away (-60 dB)');
  AddField(Effect, 'mix', sfdNumber, 0.2, False, '', True, 0.0, 1.0,
    'level of the tail against the dry sound');
  AddField(Effect, 'tone', sfdNumber, 4000.0, False, '', True, 500.0, 12000.0,
    'low-pass of the tail in Hz: lower is darker');
  AddField(Effect, 'predelay', sfdNumber, 0.02, False, '', True, 0.0, 0.2,
    'seconds before the tail starts');
end;

procedure AddKeyLists;
const
  csPartKeys: array[0..4] of string = ('steps', 'accent', 'octave', 'transpose', 'settings');
var
  KeyPos: integer;
begin
  PartKeys := NamesArray(csPartKeys);
  for KeyPos := 0 to High(Effects) do
  begin
    SetLength(PartKeys, Length(PartKeys) + 1);
    PartKeys[High(PartKeys)] := Effects[KeyPos].Name;
  end;
  TrackKeys := JoinedNames(['instrument', 'play', 'rest', 'only', 'sections'], PartKeys);
  SectionPartKeys := JoinedNames(['instrument'], PartKeys);
end;

initialization
  AddEffects;
  AddKeyLists;
end.
