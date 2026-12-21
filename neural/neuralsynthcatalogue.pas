(*
neuralsynthcatalogue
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

// What a Synth program shows its user, as JSON and as data: the instruments with
// their settings, the effects, the sound effects with their settings, the score
// templates (JSON score files in examples/Synth/templates) and the problems of a
// refused score as {place, sentence}. The command-line program examples/Synth and
// the web UI's Synth feature both answer from here.
// Coded by Claude (AI).
unit neuralsynthcatalogue;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}

interface

uses
  Classes, SysUtils, Math, fpjson,
  neuralsynthdsp, neuralsynththeory, neuralsynthinstruments, neuralsynthscore, neuralsynthevents, neuralsynthsounds, neuralsynthcheck;

const
  // The template folder below the repository folder.
  csSynthTemplateRelativeDir = 'examples/Synth/templates';
  csSynthTemplateExtension = '.json';

type
  // An unknown template name, or a template folder that cannot be read; the message is a sentence.
  // Coded by Claude (AI).
  ESynthTemplateRefused = class(Exception);

  { A JSON number written as Python's repr writes it (64, 0.35), not fpjson's 6.4E+001. }
  // Coded by Claude (AI).
  TSynthJSONNumber = class(TJSONFloatNumber)
  protected
    function GetAsString: TJSONStringType; override;
  end;

// csSynthTemplateRelativeDir below the current folder, else below the program's folder
// or one of its parents; '' when none has it.
function SynthFindTemplateDir: string;
// The sentence of a template folder SynthFindTemplateDir did not find: where it looked.
function SynthTemplateDirMissingText: string;
// The template names of Dir (its *.json files without the extension), sorted.
function SynthTemplateNames(const Dir: string): TStringArray;
// The file of template Name in Dir; raises ESynthTemplateRefused for an unknown name.
function SynthTemplateFile(const Dir, Name: string): string;
// The bytes of template Name of Dir.
function SynthTemplateText(const Dir, Name: string): string;
{ Every template of Dir: name, title, description, key, tempo, time, bars, seconds, loop,
  sections and tracks (a template the reader refuses: name and problems). }
function SynthTemplatesJSON(const Dir: string): TJSONArray;
// An instrument with its settings (default, range, words, choices).
function SynthInstrumentJSON(Instrument: TSynthInstrument): TJSONObject;
function SynthInstrumentsJSON: TJSONArray;
// The effects in their order, each with its fields (default null: the field is required).
function SynthEffectsJSON: TJSONArray;
// A sound effect with its settings (duration, pitch, intensity) and the seed's range.
function SynthSoundJSON(const Sound: TSynthSound): TJSONObject;
function SynthSoundsJSON: TJSONArray;
// [{place, sentence}] of a refused score.
function SynthProblemsJSON(Problems: ESynthScoreProblems): TJSONArray;
// One {place, sentence}.
function SynthProblemJSON(const Place, Sentence: string): TJSONObject;
// Reads ScoreText and checks the renderer's limits: nil with Score, else its problems
// [{place, sentence}] (the caller frees them; app.check_text).
function SynthScoreTextProblems(const ScoreText: string; out Score: TSynthScore): TJSONArray;
{ False when the sound Name plays with these settings; else True with the setting at fault
  (sound, duration, pitch, intensity or seed) and the sentence of neuralsynthsounds. }
function SynthSoundProblem(const Name: string; Duration, Pitch, Intensity: Double; Seed: Int64;
  out Place, Sentence: string): boolean;
function SynthNumberJSON(Value: Double): TJSONData;
// Value rounded to Digits decimals as Python's round() (null for -inf, inf and nan).
function SynthRoundedJSON(Value: Double; Digits: integer): TJSONData;
// The words of a setting's default: its choice name, else the number.
function SynthSettingDefaultText(const Setting: TSynthSetting): string;
// One line per setting: "  name: default D, LOW to HIGH; words" (choices: "one of a, b").
function SynthSettingLines(Instrument: TSynthInstrument): TStringArray;
// Items as a JSON list of texts.
function SynthStringsJSON(const Items: array of string): TJSONArray;
// The unit a setting's words name (inspector.py unit_of: cents, Hz, s, bars, beats, dB), or ''.
function SynthUnitOf(const Words: string): string;
{ The instruments (in the original's group order) and effects as patches.py patch_catalog
  gives them, each setting and ranged field with unit, scale and integer (inspector.py studio_catalog). }
function SynthStudioCatalogJSON: TJSONObject;
// The check report as check.py's check_dict: name, kind, seconds, loop, verdict, facts, findings (topic, level,
// text, fixes; WithEdits: edits [id, fix, label, ops] as checks.report_doc), sections, tracks, timings.
function SynthCheckJSON(const Report: TSynthCheckReport; WithEdits: boolean = False): TJSONObject;
{ check.py compare_rows: two checks (SynthCheckJSON documents) side by side, [{label, a, b}] with the values as
  text ("-" for none) and the verdicts last. The narration demo is not ported: its row is "-". }
function SynthCheckCompareJSON(A, B: TJSONObject): TJSONArray;
// check.py compare_text: that table as text under the two names, lines joined by LineEnding.
function SynthCheckCompareText(A, B: TJSONObject): string;

implementation

uses
  neuralsynthrender;

const
  // patches.py's order of the instruments (instruments.py GROUPS) and _KIND_WORDS.
  csSynthGroupOrder: array[0..10] of string = ('drums', 'noises', 'basses', 'plucks and keys', 'leads', 'brass',
    'organ', 'strings', 'percussion', 'choir', 'pads');
  csSynthKindWords: array[TSynthInstrumentKind] of string = (
    'a drum or noise: steps of x X o . - (no pitch)',
    'notes: steps of degrees, notes, x (the bass note) or * (the chord)',
    'a pad: play: chords holds the progression, or notes and chords in steps');
  // In this order: "vibrato depth in cents (5 Hz)" is in cents.
  csSynthUnitWords: array[0..5] of string = ('cents', 'Hz', 'second', 'bars', 'beats', 'dB');
  csSynthUnitNames: array[0..5] of string = ('cents', 'Hz', 's', 'bars', 'beats', 'dB');

function TSynthJSONNumber.GetAsString: TJSONStringType;
begin
  Result := SynthNumberText(AsFloat);
end;

function SynthNumberJSON(Value: Double): TJSONData;
begin
  if IsNan(Value) or IsInfinite(Value) then Exit(TJSONNull.Create);
  if (Frac(Value) = 0) and (Abs(Value) < 1e15) then Exit(TJSONInt64Number.Create(Trunc(Value)));
  Result := TSynthJSONNumber.Create(Value);
end;

function SynthFindTemplateDir: string;
var
  RelativeDir, SearchDir, ParentDir: string;

  function DirBelow(const StartDir: string): string;
  begin
    Result := ExpandFileName(IncludeTrailingPathDelimiter(StartDir) + RelativeDir);
    if not DirectoryExists(Result) then Result := '';
  end;

begin
  RelativeDir := StringReplace(csSynthTemplateRelativeDir, '/', DirectorySeparator, [rfReplaceAll]);
  Result := DirBelow(GetCurrentDir);
  if Result <> '' then Exit;
  SearchDir := ExcludeTrailingPathDelimiter(ExtractFileDir(ExpandFileName(ParamStr(0))));
  while SearchDir <> '' do
  begin
    Result := DirBelow(SearchDir);
    if Result <> '' then Exit;
    ParentDir := ExcludeTrailingPathDelimiter(ExtractFileDir(SearchDir));
    if ParentDir = SearchDir then Break;
    SearchDir := ParentDir;
  end;
  Result := '';
end;

function SynthTemplateDirMissingText: string;
begin
  Result := 'the template folder ' + csSynthTemplateRelativeDir + ' was not found below the current folder (' +
    GetCurrentDir + ') or below the program''s folder (' + ExtractFileDir(ExpandFileName(ParamStr(0))) +
    ') or any folder above it';
end;

function SynthTemplateNames(const Dir: string): TStringArray;
var
  Info: TSearchRec;
  Names: TStringList;
  NamePos: integer;
begin
  Result := nil;
  if Dir = '' then Exit;
  Names := TStringList.Create;
  try
    if FindFirst(IncludeTrailingPathDelimiter(Dir) + '*' + csSynthTemplateExtension, faAnyFile, Info) = 0 then
    try
      repeat
        if (Info.Attr and faDirectory) = 0 then
          Names.Add(ChangeFileExt(Info.Name, ''));
      until FindNext(Info) <> 0;
    finally
      FindClose(Info);
    end;
    Names.Sort;
    SetLength(Result, Names.Count);
    for NamePos := 0 to Names.Count - 1 do Result[NamePos] := Names[NamePos];
  finally
    Names.Free;
  end;
end;

function SynthTemplateFile(const Dir, Name: string): string;
var
  Names: TStringArray;
  Close: TStringArray;
  Hint: string;
  NamePos: integer;
begin
  if Dir = '' then raise ESynthTemplateRefused.Create(SynthTemplateDirMissingText);
  Names := SynthTemplateNames(Dir);
  for NamePos := 0 to High(Names) do
    if Names[NamePos] = Name then
      Exit(IncludeTrailingPathDelimiter(Dir) + Name + csSynthTemplateExtension);
  Close := SynthClosestNames(Name, Names, 1);
  if Length(Close) > 0 then Hint := '; did you mean ' + SynthQuoted(Close[0]) + '?' else Hint := '';
  raise ESynthTemplateRefused.Create('no template ' + SynthQuoted(Name) + Hint + ' (templates: ' + SynthJoinNames(Names) + ')');
end;

function SynthTemplateText(const Dir, Name: string): string;
var
  Source: TFileStream;
begin
  Source := TFileStream.Create(SynthTemplateFile(Dir, Name), fmOpenRead or fmShareDenyWrite);
  try
    SetLength(Result, Source.Size);
    if Result <> '' then Source.ReadBuffer(Result[1], Length(Result));
  finally
    Source.Free;
  end;
end;

function SynthStringsJSON(const Items: array of string): TJSONArray;
var
  ItemPos: integer;
begin
  Result := TJSONArray.Create;
  for ItemPos := 0 to High(Items) do Result.Add(Items[ItemPos]);
end;

function SynthTemplatesJSON(const Dir: string): TJSONArray;
var
  Names: TStringArray;
  NamePos, SectionPos, TrackPos: integer;
  Score: TSynthScore;
  Facts: TSynthScoreFacts;
  Item: TJSONObject;
  Sections, Tracks: TJSONArray;
begin
  Result := TJSONArray.Create;
  Names := SynthTemplateNames(Dir);
  for NamePos := 0 to High(Names) do
  begin
    Item := TJSONObject.Create(['name', Names[NamePos]]);
    Result.Add(Item);
    try
      Score := SynthLoadScore(IncludeTrailingPathDelimiter(Dir) + Names[NamePos] + csSynthTemplateExtension);
    except
      on E: ESynthScoreProblems do
      begin
        Item.Add('problems', SynthProblemsJSON(E));
        Continue;
      end;
    end;
    Facts := SynthScoreFacts(Score);
    Item.Add('title', Score.Title);
    Item.Add('description', Score.Description);
    Item.Add('key', Score.Key.Name);
    Item.Add('tempo', SynthNumberJSON(Score.Tempo));
    Item.Add('time', IntToStr(Score.TimeBeats) + '/' + IntToStr(Score.TimeUnit));
    Item.Add('bars', Facts.Bars);
    Item.Add('seconds', SynthNumberJSON(SynthRound(Facts.Seconds, 3)));
    Item.Add('loop', Score.Loop);
    Sections := TJSONArray.Create;
    for SectionPos := 0 to High(Score.Sections) do Sections.Add(Score.Sections[SectionPos].Name);
    Item.Add('sections', Sections);
    Tracks := TJSONArray.Create;
    for TrackPos := 0 to High(Score.Tracks) do Tracks.Add(Score.Tracks[TrackPos].Name);
    Item.Add('tracks', Tracks);
  end;
end;

function SynthSettingDefaultText(const Setting: TSynthSetting): string;
var
  ChoicePos: integer;
begin
  ChoicePos := Round(Setting.Default);
  if (Length(Setting.Choices) > 0) and (ChoicePos >= 0) and (ChoicePos <= High(Setting.Choices)) then
    Result := Setting.Choices[ChoicePos]
  else
    Result := SynthNumberText(Setting.Default);
end;

function SynthInstrumentJSON(Instrument: TSynthInstrument): TJSONObject;
var
  Settings: TJSONArray;
  SettingItem: TJSONObject;
  SettingPos: integer;
  Setting: TSynthSetting;
begin
  Result := TJSONObject.Create(['name', Instrument.Name, 'kind', csSynthKindNames[Instrument.Kind],
    'family', Instrument.Group, 'words', Instrument.Words]);
  if Instrument.Octave = csSynthNoOctave then Result.Add('octave', TJSONNull.Create)
  else Result.Add('octave', Instrument.Octave);
  Result.Add('can_slur', Assigned(Instrument.SlurCheck));
  if Instrument.RangeLow <> '' then
    Result.Add('range', TJSONArray.Create([Instrument.RangeLow, Instrument.RangeHigh]))
  else
    Result.Add('range', TJSONNull.Create);
  Settings := TJSONArray.Create;
  Result.Add('settings', Settings);
  for SettingPos := 0 to High(Instrument.Settings) do
  begin
    Setting := Instrument.Settings[SettingPos];
    SettingItem := TJSONObject.Create(['name', Setting.Name]);
    if Length(Setting.Choices) > 0 then
    begin
      SettingItem.Add('default', SynthSettingDefaultText(Setting));
      SettingItem.Add('choices', SynthStringsJSON(Setting.Choices));
    end
    else
    begin
      SettingItem.Add('default', SynthNumberJSON(Setting.Default));
      SettingItem.Add('low', SynthNumberJSON(Setting.Low));
      SettingItem.Add('high', SynthNumberJSON(Setting.High));
    end;
    // The organ's drawbars: nine digits written as text ("88 8000 000").
    SettingItem.Add('written_as_text', Assigned(Setting.ReadValue));
    SettingItem.Add('words', Setting.Words);
    Settings.Add(SettingItem);
  end;
end;

function SynthInstrumentsJSON: TJSONArray;
var
  InstrumentPos: integer;
begin
  Result := TJSONArray.Create;
  for InstrumentPos := 0 to SynthInstrumentCount - 1 do
    Result.Add(SynthInstrumentJSON(SynthInstrumentAt(InstrumentPos)));
end;

function SynthSettingLines(Instrument: TSynthInstrument): TStringArray;
var
  SettingPos: integer;
  Setting: TSynthSetting;
  Line: string;
begin
  Result := nil;
  SetLength(Result, Length(Instrument.Settings));
  for SettingPos := 0 to High(Instrument.Settings) do
  begin
    Setting := Instrument.Settings[SettingPos];
    Line := '  ' + Setting.Name + ': default ' + SynthSettingDefaultText(Setting);
    if Length(Setting.Choices) > 0 then
      Line := Line + '; one of ' + SynthJoinNames(Setting.Choices)
    else if Assigned(Setting.ReadValue) then
      Line := Line + '; nine digits 0 to 8 written as text in quotes'
    else
      Line := Line + ', ' + SynthNumberText(Setting.Low) + ' to ' + SynthNumberText(Setting.High);
    Result[SettingPos] := Line + '; ' + Setting.Words;
  end;
end;

function EffectFieldDefault(const Field: TSynthEffectField): TJSONData;
begin
  case Field.DefaultKind of
    sfdNumber, sfdWhole: Result := SynthNumberJSON(Field.DefaultNumber);
    sfdBoolean: Result := TJSONBoolean.Create(Field.DefaultBoolean);
    sfdText: Result := TJSONString.Create(Field.DefaultText);
  else
    Result := TJSONNull.Create;
  end;
end;

function SynthEffectsJSON: TJSONArray;
var
  EffectPos, FieldPos: integer;
  Effect: TSynthEffect;
  Item, FieldItem: TJSONObject;
  Fields: TJSONArray;
begin
  Result := TJSONArray.Create;
  for EffectPos := 0 to SynthEffectCount - 1 do
  begin
    Effect := SynthEffectAt(EffectPos);
    Item := TJSONObject.Create(['name', Effect.Name, 'words', Effect.Words, 'example', Effect.Example]);
    Fields := TJSONArray.Create;
    Item.Add('fields', Fields);
    for FieldPos := 0 to High(Effect.Fields) do
    begin
      FieldItem := TJSONObject.Create(['name', Effect.Fields[FieldPos].Name]);
      FieldItem.Add('default', EffectFieldDefault(Effect.Fields[FieldPos]));
      FieldItem.Add('whole', Effect.Fields[FieldPos].DefaultKind = sfdWhole);
      if Effect.Fields[FieldPos].HasRange then
      begin
        FieldItem.Add('low', SynthNumberJSON(Effect.Fields[FieldPos].Low));
        FieldItem.Add('high', SynthNumberJSON(Effect.Fields[FieldPos].High));
      end;
      FieldItem.Add('words', Effect.Fields[FieldPos].Words);
      Fields.Add(FieldItem);
    end;
    Result.Add(Item);
  end;
end;

function SynthSoundJSON(const Sound: TSynthSound): TJSONObject;
var
  Settings: TSynthSoundSettings;
  SettingPos: integer;
  SettingsJSON: TJSONArray;
  SettingItem: TJSONObject;
begin
  Result := TJSONObject.Create(['name', Sound.Name, 'description', Sound.Description, 'use', Sound.Use]);
  Settings := SynthSoundSettings(Sound);
  SettingsJSON := TJSONArray.Create;
  Result.Add('settings', SettingsJSON);
  for SettingPos := Low(Settings) to High(Settings) do
  begin
    SettingItem := TJSONObject.Create(['name', Settings[SettingPos].Name]);
    SettingItem.Add('default', SynthNumberJSON(Settings[SettingPos].Default));
    SettingItem.Add('low', SynthNumberJSON(Settings[SettingPos].Low));
    SettingItem.Add('high', SynthNumberJSON(Settings[SettingPos].High));
    SettingItem.Add('unit', Settings[SettingPos].UnitName);
    SettingItem.Add('words', Settings[SettingPos].Words);
    SettingsJSON.Add(SettingItem);
  end;
  Result.Add('seed', TJSONObject.Create(['default', csSynthSoundSeedDefault, 'low', 0,
    'high', csSynthSoundSeedHigh]));
end;

function SynthSoundsJSON: TJSONArray;
var
  SoundPos: integer;
begin
  Result := TJSONArray.Create;
  for SoundPos := 0 to SynthSoundCount - 1 do Result.Add(SynthSoundJSON(SynthSoundAt(SoundPos)));
end;

function SynthProblemJSON(const Place, Sentence: string): TJSONObject;
begin
  Result := TJSONObject.Create(['place', Place, 'sentence', Sentence]);
end;

function SynthSoundProblem(const Name: string; Duration, Pitch, Intensity: Double; Seed: Int64;
  out Place, Sentence: string): boolean;
var
  Settings: TSynthSoundSettings;
  Values: array[0..2] of Double;
  SettingPos: integer;
begin
  Place := '';
  Sentence := '';
  if SynthSoundIndex(Name) < 0 then
  begin
    Place := 'sound';
    Sentence := SynthUnknownSoundMessage(Name);
    Exit(True);
  end;
  Sentence := SynthSoundRefusal(SynthSoundNamed(Name), Duration, Pitch, Intensity, Seed);
  Result := Sentence <> '';
  if not Result then Exit;
  Settings := SynthSoundSettings(SynthSoundNamed(Name));
  Values[0] := Duration;
  Values[1] := Pitch;
  Values[2] := Intensity;
  Place := 'seed';
  // The first setting out of its range is the one SynthSoundRefusal names.
  for SettingPos := High(Settings) downto Low(Settings) do
    if IsNan(Values[SettingPos]) or (Values[SettingPos] < Settings[SettingPos].Low) or
      (Values[SettingPos] > Settings[SettingPos].High) then
      Place := Settings[SettingPos].Name;
end;

function SynthProblemsJSON(Problems: ESynthScoreProblems): TJSONArray;
var
  ProblemPos: integer;
  Place, Sentence: string;
begin
  Result := TJSONArray.Create;
  for ProblemPos := 0 to High(Problems.Problems) do
  begin
    Place := '';
    if ProblemPos <= High(Problems.Places) then Place := Problems.Places[ProblemPos];
    Sentence := Problems.Problems[ProblemPos];
    if Copy(Sentence, 1, Length(Place) + 2) = Place + ': ' then Delete(Sentence, 1, Length(Place) + 2);
    Result.Add(SynthProblemJSON(Place, Sentence));
  end;
end;

function SynthScoreTextProblems(const ScoreText: string; out Score: TSynthScore): TJSONArray;
var
  LimitText: string;
begin
  Result := nil;
  Score := Default(TSynthScore);
  try
    Score := SynthReadScore(ScoreText, 'score');
  except
    on E: ESynthScoreProblems do Exit(SynthProblemsJSON(E));
  end;
  LimitText := SynthRenderLimitProblem(Score);
  if LimitText <> '' then Result := TJSONArray.Create([SynthProblemJSON('score', LimitText)]);
end;

function SynthRoundedJSON(Value: Double; Digits: integer): TJSONData;
begin
  if IsNan(Value) or IsInfinite(Value) then Exit(TJSONNull.Create);
  // Python's round(x, n) is the Double nearest to f"{x:.nf}", which rounds the exact binary value.
  Result := SynthNumberJSON(StrToFloat(SynthFixedText(Value, Digits), SynthFormatSettings));
end;

function IsWordCharacter(Character: char): boolean;
begin
  Result := Character in ['A'..'Z', 'a'..'z', '0'..'9', '_'];
end;

// Whether Word (or Word + 's' when Plural) stands in Words between word boundaries (regex \bWords?\b).
function HasWord(const Words, Word: string; Plural: boolean): boolean;
var
  StartPos, EndPos: integer;
begin
  Result := False;
  StartPos := Pos(Word, Words);
  while StartPos > 0 do
  begin
    EndPos := StartPos + Length(Word);
    if Plural and (EndPos <= Length(Words)) and (Words[EndPos] = 's') and
      ((EndPos = Length(Words)) or not IsWordCharacter(Words[EndPos + 1])) then Inc(EndPos);
    if ((StartPos = 1) or not IsWordCharacter(Words[StartPos - 1])) and
      ((EndPos > Length(Words)) or not IsWordCharacter(Words[EndPos])) then Exit(True);
    StartPos := Pos(Word, Words, StartPos + 1);
  end;
end;

function SynthUnitOf(const Words: string): string;
var
  UnitPos: integer;
begin
  Result := '';
  for UnitPos := 0 to High(csSynthUnitWords) do
    if HasWord(Words, csSynthUnitWords[UnitPos], csSynthUnitWords[UnitPos] = 'second') then
      Exit(csSynthUnitNames[UnitPos]);
end;

// inspector.py _slider: unit, scale (log for a frequency spanning two octaves or more) and integer.
procedure AddSlider(Field: TJSONObject; const Words: string; Low, High: Double; IsInteger: boolean);
var
  UnitName: string;
begin
  UnitName := SynthUnitOf(Words);
  Field.Add('unit', UnitName);
  if (UnitName = 'Hz') and (Low > 0) and (High / Low >= 4) then Field.Add('scale', 'log')
  else Field.Add('scale', 'linear');
  Field.Add('integer', IsInteger);
end;

function SynthStudioCatalogJSON: TJSONObject;
var
  Instruments, Effects, Choices: TJSONArray;
  Item, Settings, SettingItem, Fields, FieldItem: TJSONObject;
  GroupPos, InstrumentPos, SettingPos, EffectPos, FieldPos: integer;
  Instrument: TSynthInstrument;
  Setting: TSynthSetting;
  Effect: TSynthEffect;
  Field: TSynthEffectField;
begin
  Result := TJSONObject.Create;
  try
    Instruments := TJSONArray.Create;
    Result.Add('instruments', Instruments);
    for GroupPos := 0 to High(csSynthGroupOrder) do
      for InstrumentPos := 0 to SynthInstrumentCount - 1 do
      begin
        Instrument := SynthInstrumentAt(InstrumentPos);
        if Instrument.Group <> csSynthGroupOrder[GroupPos] then Continue;
        Item := TJSONObject.Create(['name', Instrument.Name, 'group', Instrument.Group, 'kind',
          csSynthKindNames[Instrument.Kind], 'plays', csSynthKindWords[Instrument.Kind], 'words', Instrument.Words]);
        Instruments.Add(Item);
        Item.Add('level', SynthNumberJSON(Instrument.Level));
        if Instrument.Octave = csSynthNoOctave then Item.Add('octave', TJSONNull.Create)
        else Item.Add('octave', Instrument.Octave);
        Settings := TJSONObject.Create;
        Item.Add('settings', Settings);
        for SettingPos := 0 to High(Instrument.Settings) do
        begin
          Setting := Instrument.Settings[SettingPos];
          SettingItem := TJSONObject.Create;
          Settings.Add(Setting.Name, SettingItem);
          SettingItem.Add('default', SynthNumberJSON(Setting.Default));
          SettingItem.Add('low', SynthNumberJSON(Setting.Low));
          SettingItem.Add('high', SynthNumberJSON(Setting.High));
          SettingItem.Add('words', Setting.Words);
          if Length(Setting.Choices) > 0 then
          begin
            Choices := SynthStringsJSON(Setting.Choices);
            SettingItem.Add('choices', Choices);
          end;
          AddSlider(SettingItem, Setting.Words, Setting.Low, Setting.High, Length(Setting.Choices) > 0);
        end;
        if Instrument.RangeLow <> '' then
          Item.Add('range', TJSONArray.Create([Instrument.RangeLow, Instrument.RangeHigh]));
        if Assigned(Instrument.Respond) then Item.Add('dynamics', True);
        if Assigned(Instrument.SlurCheck) then Item.Add('slurs', True);
      end;
    Effects := TJSONArray.Create;
    Result.Add('effects', Effects);
    for EffectPos := 0 to SynthEffectCount - 1 do
    begin
      Effect := SynthEffectAt(EffectPos);
      Item := TJSONObject.Create(['name', Effect.Name, 'words', Effect.Words, 'example', Effect.Example]);
      Effects.Add(Item);
      Fields := TJSONObject.Create;
      Item.Add('fields', Fields);
      for FieldPos := 0 to High(Effect.Fields) do
      begin
        Field := Effect.Fields[FieldPos];
        FieldItem := TJSONObject.Create;
        Fields.Add(Field.Name, FieldItem);
        FieldItem.Add('default', EffectFieldDefault(Field));
        if Field.HasRange then
        begin
          FieldItem.Add('low', SynthNumberJSON(Field.Low));
          FieldItem.Add('high', SynthNumberJSON(Field.High));
        end
        else
        begin
          FieldItem.Add('low', TJSONNull.Create);
          FieldItem.Add('high', TJSONNull.Create);
        end;
        FieldItem.Add('words', Field.Words);
        if Field.HasRange then AddSlider(FieldItem, Field.Words, Field.Low, Field.High, Field.DefaultKind = sfdWhole);
      end;
    end;
  except
    Result.Free;
    raise;
  end;
end;

function SynthCheckJSON(const Report: TSynthCheckReport; WithEdits: boolean): TJSONObject;
var
  Facts, Item, Chord, Timings, Edit: TJSONObject;
  Items, Fixes, Values, Edits: TJSONArray;
  ItemPos, FixPos: integer;
begin
  Result := TJSONObject.Create;
  try
    Result.Add('name', Report.Name);
    if Report.IsAudio then Result.Add('kind', 'audio') else Result.Add('kind', 'score');
    Result.Add('seconds', SynthRoundedJSON(Report.Seconds, 3));
    Result.Add('loop', Report.Loop);
    Result.Add('verdict', SynthCheckVerdict(Report));
    Facts := TJSONObject.Create;
    Result.Add('facts', Facts);
    with Report.Facts do
    begin
      Facts.Add('lufs', SynthRoundedJSON(Lufs, 2));
      Facts.Add('short_term_p10', SynthRoundedJSON(ShortTermP10, 2));
      Facts.Add('short_term_p95', SynthRoundedJSON(ShortTermP95, 2));
      Facts.Add('steadiness_db', SynthRoundedJSON(SteadinessDb, 2));
      Facts.Add('true_peak', SynthRoundedJSON(TruePeak, 2));
      Facts.Add('peak_to_loudness_db', SynthRoundedJSON(PeakToLoudnessDb, 2));
      if HasClippedRuns then Facts.Add('clipped_runs', ClippedRuns);
      if HasTempoHeard then Facts.Add('tempo_heard', SynthRoundedJSON(TempoHeard, 2)) else Facts.Add('tempo_heard', TJSONNull.Create);
      if HasSeamRatio then Facts.Add('seam_ratio', SynthRoundedJSON(SeamRatio, 3));
      Facts.Add('voice_share', SynthRoundedJSON(VoiceShare, 3));
      Facts.Add('voice_bar_max_db', SynthRoundedJSON(VoiceBarMaxDb, 2));
      Facts.Add('bass_share', SynthRoundedJSON(BassShare, 3));
      Facts.Add('highs_db', SynthRoundedJSON(HighsDb, 2));
      Facts.Add('highs_bar_max_db', SynthRoundedJSON(HighsBarMaxDb, 2));
      Facts.Add('key_heard', KeyHeard);
      Facts.Add('key_fit', SynthRoundedJSON(KeyFit, 3));
      if not Report.IsAudio then Facts.Add('in_key', SynthRoundedJSON(InKey, 3));
      if HasInChordMin then
      begin
        Chord := TJSONObject.Create(['track', InChordTrack]);
        Chord.Add('share', SynthRoundedJSON(InChordShare, 3));
        Chord.Add('where', InChordWhere);
        Chord.Add('chord', InChordChord);
        Facts.Add('in_chord_min', Chord);
      end;
      Values := TJSONArray.Create;
      for ItemPos := 0 to High(BarVoiceDb) do Values.Add(SynthRoundedJSON(BarVoiceDb[ItemPos], 2));
      Facts.Add('bar_voice_db', Values);
      Values := TJSONArray.Create;
      for ItemPos := 0 to High(BarLufs) do Values.Add(SynthRoundedJSON(BarLufs[ItemPos], 2));
      Facts.Add('bar_lufs', Values);
      if Report.IsAudio then Facts.Add('file_lufs', SynthRoundedJSON(FileLufs, 2))
      else
      begin
        Facts.Add('title', Title);
        Facts.Add('key', KeyName);
        Facts.Add('tempo', SynthNumberJSON(Tempo));
        Facts.Add('time', TimeText);
        Facts.Add('bars', Bars);
      end;
    end;
    Items := TJSONArray.Create;
    Result.Add('findings', Items);
    for ItemPos := 0 to High(Report.Findings) do
    begin
      Fixes := TJSONArray.Create;
      for FixPos := 0 to High(Report.Findings[ItemPos].Fixes) do Fixes.Add(Report.Findings[ItemPos].Fixes[FixPos]);
      Item := TJSONObject.Create(['topic', Report.Findings[ItemPos].Topic,
        'level', csSynthCheckLevelNames[Report.Findings[ItemPos].Level], 'text', Report.Findings[ItemPos].Text,
        'fixes', Fixes]);
      Items.Add(Item);
      if not WithEdits then Continue;
      Edits := TJSONArray.Create;
      Item.Add('edits', Edits);
      for FixPos := 0 to High(Report.Findings[ItemPos].Edits) do
        with Report.Findings[ItemPos].Edits[FixPos] do
        begin
          Edit := TJSONObject.Create(['id', Format('%d.%d', [ItemPos, FixPos]), 'fix', FixIndex, 'label', EditLabel]);
          Edits.Add(Edit);
          Edit.Add('ops', SynthParseScoreJSON(Ops, 'edit'));
        end;
    end;
    Items := TJSONArray.Create;
    Result.Add('sections', Items);
    for ItemPos := 0 to High(Report.Sections) do
      with Report.Sections[ItemPos] do
      begin
        Item := TJSONObject.Create(['name', Name, 'first_bar', FirstBar, 'bars', Bars]);
        Item.Add('start', SynthRoundedJSON(Start, 3));
        Item.Add('key', KeyName);
        Item.Add('lufs', SynthRoundedJSON(Lufs, 2));
        Item.Add('bright_db', SynthRoundedJSON(BrightDb, 2));
        if HasHalves then
        begin
          Item.Add('first_half_lufs', SynthRoundedJSON(FirstHalfLufs, 2));
          Item.Add('second_half_lufs', SynthRoundedJSON(SecondHalfLufs, 2));
          Item.Add('brighter_db', SynthRoundedJSON(BrighterDb, 2));
        end;
        if HasLift then
        begin
          Item.Add('lift_db', SynthRoundedJSON(LiftDb, 2));
          Item.Add('lift_brighter_db', SynthRoundedJSON(LiftBrighterDb, 2));
        end;
        if HasBuild then Item.Add('build_db', SynthRoundedJSON(BuildDb, 2));
        Items.Add(Item);
      end;
    Items := TJSONArray.Create;
    Result.Add('tracks', Items);
    for ItemPos := 0 to High(Report.Tracks) do
      with Report.Tracks[ItemPos] do
      begin
        Item := TJSONObject.Create(['name', Name, 'instrument', InstrumentName]);
        Item.Add('all_share', SynthRoundedJSON(AllShare, 3));
        Item.Add('voice_share', SynthRoundedJSON(VoiceShare, 3));
        Item.Add('bass_share', SynthRoundedJSON(BassShare, 3));
        Item.Add('highs_share', SynthRoundedJSON(HighsShare, 3));
        Item.Add('peak_db', SynthRoundedJSON(PeakDb, 2));
        Items.Add(Item);
      end;
    Timings := TJSONObject.Create;
    if not Report.IsAudio then Timings.Add('render', SynthRoundedJSON(Report.RenderSeconds, 2));
    Timings.Add('total', SynthRoundedJSON(Report.TotalSeconds, 2));
    Result.Add('timings', Timings);
  except
    Result.Free;
    raise;
  end;
end;


const
  // check.py COMPARE_ROWS: label, fact (seconds: the check's length), format (f1, f2: decimals; pct: a share
  // as a whole percent; text). voice_clear_db is the narration demo's.
  csCompareRows: array[0..13, 0..2] of string = (
    ('length (s)', 'seconds', 'f1'), ('loudness (LUFS)', 'lufs', 'f1'), ('steadiness (dB)', 'steadiness_db', 'f1'),
    ('true peak (dBTP)', 'true_peak', 'f1'), ('peak over loudness (dB)', 'peak_to_loudness_db', 'f1'),
    ('tempo heard (BPM)', 'tempo_heard', 'f1'), ('loop seam (x)', 'seam_ratio', 'f2'),
    ('voice range share (%)', 'voice_share', 'pct'), ('loudest voice bar (dB)', 'voice_bar_max_db', 'f1'),
    ('bass share (%)', 'bass_share', 'pct'), ('highs (dB)', 'highs_db', 'f1'), ('key heard', 'key_heard', 'text'),
    ('on the key''s notes (%)', 'in_key', 'pct'), ('voice clear of music (dB)', 'voice_clear_db', 'f1'));

// A compare row's value of Doc as text, '-' when it has none (Python's format of the fact).
function CompareValueText(Doc: TJSONObject; const Key, FormatName: string): string;
var
  Value: TJSONData;
  Facts: TJSONObject;
begin
  Value := nil;
  if Key = 'seconds' then Value := Doc.Find('seconds')
  else if Doc.Find('facts') is TJSONObject then
  begin
    Facts := Doc.Objects['facts'];
    Value := Facts.Find(Key);
    if (Value = nil) and (Facts.Find('demo') is TJSONObject) then Value := Facts.Objects['demo'].Find(Key);
  end;
  if (Value = nil) or (Value.JSONType = jtNull) then Exit('-');
  if FormatName = 'text' then Exit(Value.AsString);
  if not (Value is TJSONNumber) then Exit('-');
  if FormatName = 'f1' then Result := SynthFixedText(Value.AsFloat, 1)
  else if FormatName = 'f2' then Result := SynthFixedText(Value.AsFloat, 2)
  else Result := SynthFixedText(100 * Value.AsFloat, 0) + '%';
end;

function SynthCheckCompareJSON(A, B: TJSONObject): TJSONArray;
var
  RowPos: integer;
begin
  Result := TJSONArray.Create;
  for RowPos := 0 to High(csCompareRows) do
    Result.Add(TJSONObject.Create(['label', csCompareRows[RowPos, 0],
      'a', CompareValueText(A, csCompareRows[RowPos, 1], csCompareRows[RowPos, 2]),
      'b', CompareValueText(B, csCompareRows[RowPos, 1], csCompareRows[RowPos, 2])]));
  Result.Add(TJSONObject.Create(['label', 'verdict', 'a', A.Get('verdict', ''), 'b', B.Get('verdict', '')]));
end;

// Characters (code points) of UTF-8 Text, as Python's len.
function CharacterCount(const Text: string): integer;
var
  BytePos: integer;
begin
  Result := 0;
  for BytePos := 1 to Length(Text) do
    if (Ord(Text[BytePos]) and $C0) <> $80 then Inc(Result);
end;

// f"{Text:<{Width}}".
function PaddedText(const Text: string; Width: integer): string;
begin
  Result := Text + StringOfChar(' ', Max(0, Width - CharacterCount(Text)));
end;

function SynthCheckCompareText(A, B: TJSONObject): string;
var
  Rows: TJSONArray;
  RowPos, Width: integer;
begin
  Rows := SynthCheckCompareJSON(A, B);
  try
    Width := CharacterCount(A.Get('name', ''));
    for RowPos := 0 to Rows.Count - 2 do Width := Max(Width, CharacterCount(Rows.Objects[RowPos].Get('a', '')));
    Result := PaddedText('', 26) + ' ' + PaddedText(A.Get('name', ''), Width) + '  ' + B.Get('name', '');
    for RowPos := 0 to Rows.Count - 1 do
      with Rows.Objects[RowPos] do
        Result := Result + LineEnding + PaddedText(Get('label', ''), 26) + ' ' + PaddedText(Get('a', ''), Width) + '  ' +
          Get('b', '');
  finally
    Rows.Free;
  end;
end;

end.
