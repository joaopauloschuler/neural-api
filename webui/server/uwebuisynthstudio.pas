unit uwebuisynthstudio;

(*
uwebuisynthstudio
Copyright (C) 2026 Joao Paulo Schwarz Schuler

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

Coded by Claude (AI).
*)

// uwebuisynthstudio -- the sessions and versions of the Synth studio, ported
// from the MIT-licensed schu-video-generator by the same authors
// (src/vidgen/studio_app/session.py and the session part of app.py):
//   TWebUISynthSessionStore  <data>/synth-sessions/<id>/session.json and
//                            versions/v0001.json ... (a version is never changed);
//   TWebUISynthStudioRenderJob a version rendered on the compute lane into an
//                            output of kind synth_render, with the listening
//                            WAV beside it (+12 dB, as the original plays it);
//   TWebUISynthStudioFeature GET and POST /api/synth/studio/<tail>, the
//                            original's tails and JSON fields (webui/docs/API.md).

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, SyncObjs, fpjson, fphttpserver,
  neuralsynthdsp, neuralsynthscore, neuralsynthrender, uwebuihttp, uwebuijobs,
  uwebuioutputs, uwebuisynth;

const
  csWebUISynthStudioPrefix = '/api/synth/studio/';
  csWebUISynthSessionsFolder = 'synth-sessions';
  csWebUISynthRenderKind = 'synth_render';
  // Bump when the studio's renders of the same score change (part of the cache key).
  csSynthStudioRenderVersion = 1;
  // How much louder the studio plays a piece than a video's mix (-28 -> -16 LUFS).
  csSynthStudioAuditionGainDb = 12.0;
  // The template the page loads when it opens without a session.
  csSynthStudioDefaultPreset = 'momentum';
  // session.json's "format" (bump when its meaning changes).
  csSynthStudioSessionFormat = 1;
  // GET sessions lists the newest this many.
  csSynthStudioListedSessions = 50;
  // The most characters of a version's name and of a session's title.
  csSynthStudioLabelMaxChars = 120;
  // The most bytes of request text a sentence quotes (WebUIOneLineStart).
  csSynthStudioQuotedBytes = 80;
  csSynthStudioOneLineChars = 110;
  // The score facts (outline, problems, render key) kept for texts asked for again.
  csSynthStudioFactsKept = 64;
  // How often an edit is computed again when the session's current version moved meanwhile.
  csSynthStudioEditAttempts = 3;

type
  // A refused studio request: Status, error.code and the sentence; Problems
  // (owned, nil when none) goes to error.problems.
  // Coded by Claude (AI).
  ESynthStudioRefused = class(Exception)
  public
    Status: integer;
    Code: string;
    Problems: TJSONArray;
    constructor CreateRefusal(AStatus: integer; const ACode, AText: string;
      AProblems: TJSONArray = nil);
    destructor Destroy; override;
  end;

  // The studio's sessions below one folder. Every public method takes the
  // lock; each answers a JSON object the caller frees, or raises ESynthStudioRefused.
  // Coded by Claude (AI).
  TWebUISynthSessionStore = class(TObject)
  private
    FLock: TCriticalSection;
    FSessionsDir: string;
    FIdCount: longword;
    // SHA-1 of a version's text -> its facts (TJSONObject, owned), the newest last.
    FFacts: TStringList;
    // {outline, problems, render_key} of Text, from FFacts when it has them (under the lock).
    function KeptFacts(const Text: string): TJSONObject;
    procedure KeepFacts(const Text: string; Facts: TJSONObject);
    function SessionDir(const Id: string): string;
    function VersionFileName(const Id: string; Number: integer): string;
    function NewSessionId(): string;
    // session.json of Id (404 session_unknown for a malformed or unknown id).
    function ReadSession(const Id: string): TJSONObject;
    // Bumps "revision" and writes session.json.
    procedure SaveSession(Data: TJSONObject);
    // The entry of version Number (404 version_unknown when there is none).
    function VersionEntry(Data: TJSONObject; Number: integer): TJSONObject;
    function VersionText(Data: TJSONObject; Number: integer): string;
    // Writes Text as the next version; current and redo change only when MakeCurrent.
    function AddVersion(Data: TJSONObject; const Text, Origin, VersionLabel: string;
      Parent: integer; MakeCurrent: boolean): integer;
    function SessionJSON(Data: TJSONObject): TJSONObject;
    function ScoreJSON(Data: TJSONObject; Number: integer): TJSONObject;
    function StateJSON(Data: TJSONObject): TJSONObject;
    // Version (0: the current one) of Data, checked to exist.
    function ChosenVersion(Data: TJSONObject; Version: integer): integer;
  public
    constructor Create(const ASessionsDir: string);
    destructor Destroy; override;
    // A new session whose version 1 is the template Preset or Text (exactly
    // one of them given); refuses a score with problems (no session made).
    function Load(const Preset, Text: string; HasPreset, HasText: boolean;
      const Title: string): TJSONObject;
    // The state of session Id; {revision, unchanged: true} when Since is its
    // revision (Since < 0: always the state).
    function State(const Id: string; Since: int64): TJSONObject;
    function Score(const Id: string; Version: integer): TJSONObject;
    // Typed Text as the next version after Version (0: current), as app.text.
    function AddText(const Id: string; Version: integer; const Text: string): TJSONObject;
    // Ops (neuralsynthedit) applied to Version (0: current) as app.edit: a new version of origin
    // edit, or with DryRun or a result with problems {ok, problems, outline, notes, labels, text}.
    function Edit(const Id: string; Version: integer; Ops: TJSONArray; const EditLabel: string;
      DryRun: boolean): TJSONObject;
    function Undo(const Id: string): TJSONObject;
    function Redo(const Id: string): TJSONObject;
    function SetCurrent(const Id: string; Version: integer): TJSONObject;
    function UpdateVersion(const Id: string; Version: integer; HasLabel: boolean;
      const NewLabel: string; HasStar, Starred: boolean): TJSONObject;
    // The sessions, newest first (at most csSynthStudioListedSessions).
    function ListJSON(): TJSONArray;
    // The text of Version (0: current) of session Id and its number.
    function RenderSource(const Id: string; Version: integer;
      out Number: integer): string;
    property SessionsDir: string read FSessionsDir;
  end;

  // Renders one version: the WAV at the score's level (-28 LUFS, as POST
  // /api/synth) and the companion "listen", the same at the listening level.
  // Coded by Claude (AI).
  TWebUISynthStudioRenderJob = class(TWebUISynthJob)
  private
    FStartTick: QWord;
  protected
    procedure ScoreWritten(const Channels: TSynthChannels;
      const Render: TSynthRender; Info: TJSONObject); override;
    procedure Execute(); override;
  public
    // Settings carry session, version and render_key besides POST /api/synth's.
    constructor Create(AStore: TWebUIOutputStore; ASettings: TJSONObject;
      const AScore: TSynthScore; const AScoreText: string; AStepDelayMs: integer);
    property OutputId;
  end;

  // The studio routes over a session store and the output store (neither owned).
  // Coded by Claude (AI).
  TWebUISynthStudioFeature = class(TWebUIFeature)
  private
    FSessions: TWebUISynthSessionStore;
    FOutputs: TWebUIOutputStore;
    FRenderLock: TCriticalSection;  // guards the three below
    FKeyJobs: TWebUIHeldJobs;       // render key -> render job
    FSessionJobs: TWebUIHeldJobs;   // session id -> its newest render job
    FRenderIds: TStringList;        // render key=output id of a finished render
    FJobSessions: TStringList;      // job id=",<session id>,...": sessions waiting on it
    FIsRenderListRead: boolean;
    procedure HandleGet(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandlePost(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure KeyJobReleased(const Key: string; Job: TWebUIJob);
    // Newest request wins: SessionId no longer waits on its older render (not
    // Job); a render no session waits on is dropped if it has not started.
    procedure LeaveOlderRender(const SessionId: string; Job: TWebUIJob);
    // SessionId waits on Job (its newest render).
    procedure JoinRender(const SessionId: string; Job: TWebUIJob);
    // The kept render of Key with its listening WAV, or nil. Caller holds FRenderLock.
    function FindRender(const Key: string): TJSONObject;
    function Render(RequestObject: TJSONObject): TJSONObject;
    // The URL of section SectionPos of a render (cut once). Caller holds FRenderLock.
    function SectionURL(Item: TJSONObject; SectionPos: integer;
      FirstSample, SampleCount: Int64): string;
  public
    constructor Create(ASessions: TWebUISynthSessionStore;
      AOutputs: TWebUIOutputStore);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
  end;

var
  // Set by the program to its compile date and time: part of every render key,
  // so a rebuilt server (perhaps another engine) never serves an older render.
  SynthStudioBuildStamp: string = '';

// True for an id the store makes: YYYYMMDD-HHMMSS-xxxx (digits, lower-case hex).
function IsSynthSessionId(const Id: string): boolean;
// Reads ScoreText (and the renderer's limits): true with Score, else false
// with Problems [{place, sentence}] (the caller frees them).
function SynthStudioCheckScore(const ScoreText: string; out Score: TSynthScore;
  out Problems: TJSONArray): boolean;
// The render cache key of a score's text: 20 hex digits of the SHA-1 of its
// canonical JSON (layout aside, key order kept), the render version and options.
function SynthStudioRenderKey(const ScoreText: string): string;
// {outline, problems, render_key} of a score text, read once: outline and render_key null
// when it does not read or passes the renderer's limits.
function SynthStudioScoreFacts(const ScoreText: string): TJSONObject;
// app.one_line: the first clause of Description (to ':' or a sentence end),
// cut at a comma to at most csSynthStudioOneLineChars characters.
function SynthStudioOneLine(const Description: string): string;

implementation

uses
  Math, jsonparser, sha1, neuralchathttp, neuralaudio, neuralsynththeory,
  neuralsynthcatalogue, neuralsynthedit, uwebuisettings;

const
  csVersionsFolder = 'versions';
  csSessionFile = 'session.json';
  csListenExtension = 'listen.wav';
  csWavHeaderBytes = 44;

{ helpers }

function IsSynthSessionId(const Id: string): boolean;
const
  csShape = '99999999-999999-xxxx';
var
  CharPos: integer;
begin
  Result := Length(Id) = Length(csShape);
  if not Result then exit;
  for CharPos := 1 to Length(csShape) do
    case csShape[CharPos] of
      '9': if not (Id[CharPos] in ['0'..'9']) then Exit(false);
      '-': if Id[CharPos] <> '-' then Exit(false);
      'x': if not (Id[CharPos] in ['0'..'9', 'a'..'f']) then Exit(false);
    end;
end;

function Refused(Status: integer; const Code, Text: string;
  Problems: TJSONArray = nil): ESynthStudioRefused;
begin
  Result := ESynthStudioRefused.CreateRefusal(Status, Code, Text, Problems);
end;

function NormalText(const Text: string): string;
begin
  Result := StringReplace(StringReplace(Text, #13#10, #10, [rfReplaceAll]), #13,
    #10, [rfReplaceAll]);
end;

function NowText(): string;
begin
  Result := FormatDateTime('yyyy"-"mm"-"dd"T"hh":"nn":"ss', Now);
end;

// The characters (code points) of UTF-8 Text.
function CharCount(const Text: string): integer;
var
  CharPos: integer;
begin
  Result := 0;
  for CharPos := 1 to Length(Text) do
    if (Ord(Text[CharPos]) and $C0) <> $80 then Inc(Result);
end;

// Python's " ".join(Text.split()): runs of whitespace as one space, none at the ends.
function CollapsedSpaces(const Text: string): string;
var
  CharPos, SpaceBytes: integer;
  IsInSpace: boolean;
begin
  Result := '';
  IsInSpace := true;
  CharPos := 1;
  while CharPos <= Length(Text) do
  begin
    SpaceBytes := SynthSpaceAt(Text, CharPos);
    if SpaceBytes > 0 then
    begin
      IsInSpace := true;
      Inc(CharPos, SpaceBytes);
      continue;
    end;
    if IsInSpace and (Result <> '') then Result := Result + ' ';
    IsInSpace := false;
    Result := Result + Text[CharPos];
    Inc(CharPos);
  end;
end;

function SynthStudioOneLine(const Description: string): string;
var
  CutPos, CharPos, ByteCount: integer;
begin
  Result := Description;
  CutPos := Pos(':', Result);
  for CharPos := 1 to Length(Result) - 1 do
    if (Result[CharPos] = '.') and (SynthSpaceAt(Result, CharPos + 1) > 0) then
    begin
      if (CutPos = 0) or (CharPos < CutPos) then CutPos := CharPos;
      break;
    end;
  if CutPos > 0 then Result := Copy(Result, 1, CutPos - 1);
  Result := Trim(Result);
  while (Result <> '') and (Result[Length(Result)] = '.') do
    SetLength(Result, Length(Result) - 1);
  if CharCount(Result) <= csSynthStudioOneLineChars then exit;
  ByteCount := Length(SynthFirstChars(Result, csSynthStudioOneLineChars));
  CutPos := 0;
  for CharPos := ByteCount - 1 downto 2 do
    if Copy(Result, CharPos, 2) = ', ' then
    begin
      CutPos := CharPos;
      break;
    end;
  if CutPos > 1 then Result := Copy(Result, 1, CutPos - 1)
  else
    Result := SynthFirstChars(Result, csSynthStudioOneLineChars - 1) + #$E2#$80#$A6;
end;

function SynthStudioCheckScore(const ScoreText: string; out Score: TSynthScore;
  out Problems: TJSONArray): boolean;
var
  LimitText: string;
begin
  Problems := nil;
  Score := Default(TSynthScore);
  try
    Score := SynthReadScore(ScoreText, 'score');
  except
    on E: ESynthScoreProblems do
    begin
      Problems := SynthProblemsJSON(E);
      Exit(false);
    end;
  end;
  LimitText := SynthRenderLimitProblem(Score);
  if LimitText <> '' then
  begin
    Problems := TJSONArray.Create([SynthProblemJSON('score', LimitText)]);
    Exit(false);
  end;
  Result := true;
end;

// The key of a score's canonical JSON text (the renderer's version, build and options added).
function RenderKeyOf(const Canonical: string): string;
var
  Keyed: string;
begin
  Keyed := '{"score": ' + Canonical + ', "renderer": ' +
    IntToStr(csSynthStudioRenderVersion) + ', "build": "' +
    StringToJSONString(SynthStudioBuildStamp) + '", "options": {"check": true}}';
  Result := Copy(LowerCase(SHA1Print(SHA1String(Keyed))), 1, 20);
end;

function SynthStudioRenderKey(const ScoreText: string): string;
var
  Data: TJSONData;
  Canonical: string;
begin
  try
    Data := SynthParseScoreJSON(ScoreText);
    try
      Canonical := SynthCompactJSONText(Data);
    finally
      Data.Free;
    end;
  except
    // A text that is not JSON (never rendered): the text itself.
    on ESynthScoreProblems do Canonical := ScoreText;
  end;
  Result := RenderKeyOf(Canonical);
end;

function SynthStudioScoreFacts(const ScoreText: string): TJSONObject;
var
  Data: TJSONData;
  Score: TSynthScore;
  Problems: TJSONArray;
  LimitText: string;
begin
  Data := nil;
  Problems := nil;
  Score := Default(TSynthScore);
  try
    try
      Data := SynthParseScoreJSON(ScoreText, 'score');
      Score := SynthReadScoreData(Data, 'score');
    except
      on E: ESynthScoreProblems do Problems := SynthProblemsJSON(E);
    end;
    if Problems = nil then
    begin
      LimitText := SynthRenderLimitProblem(Score);
      if LimitText <> '' then Problems := TJSONArray.Create([SynthProblemJSON('score', LimitText)]);
    end;
    Result := TJSONObject.Create();
    if Problems = nil then
    begin
      Result.Add('outline', SynthScoreDataOutlineJSON(Score, TJSONObject(Data)));
      Result.Add('problems', TJSONArray.Create());
      Result.Add('render_key', RenderKeyOf(SynthCompactJSONText(Data)));
    end
    else
    begin
      Result.Add('outline', TJSONNull.Create());
      Result.Add('problems', Problems);
      Result.Add('render_key', TJSONNull.Create());
    end;
  finally
    Data.Free;
  end;
end;

// The whole number Node of field Name (nil: Default); 400 <Name>_invalid.
function WholeNumberOf(Node: TJSONData; const Name: string;
  Default: integer): integer;
var
  Number: double;
begin
  if (Node = nil) or (Node.JSONType = jtNull) then Exit(Default);
  if Node.JSONType <> jtNumber then
    raise Refused(400, Name + '_invalid', Format('"%s" must be a whole number,' +
      ' not %s.', [Name, WebUIJSONTypeWords(Node)]));
  Number := Node.AsFloat;
  if IsNan(Number) or IsInfinite(Number) or (Frac(Number) <> 0) or
    (Number < 1) or (Number > MaxInt) then
    raise Refused(400, Name + '_invalid', Format('"%s" must be a whole number' +
      ' from 1; got %s.', [Name, SynthNumberText(Number)]));
  Result := Trunc(Number);
end;

// The text field Name of RequestObject; IsGiven false when absent or null.
function TextOf(RequestObject: TJSONObject; const Name: string;
  out IsGiven: boolean): string;
var
  Node: TJSONData;
begin
  Result := '';
  Node := FindRequestValue(RequestObject, Name);
  IsGiven := Node <> nil;
  if not IsGiven then exit;
  if Node.JSONType <> jtString then
    raise Refused(400, Name + '_invalid', Format('"%s" must be text, not %s.',
      [Name, WebUIJSONTypeWords(Node)]));
  Result := Node.AsString;
end;

function RequiredTextOf(RequestObject: TJSONObject; const Name: string): string;
var
  IsGiven: boolean;
begin
  Result := TextOf(RequestObject, Name, IsGiven);
  if not IsGiven then
    raise Refused(400, Name + '_missing', Format('The request has no "%s".' +
      ' Send it as text.', [Name]));
end;

// The version number Node holds (current, parent, a redo entry); 0 for null or absent.
function VersionNumberOf(Node: TJSONData): integer;
begin
  if (Node = nil) or (Node.JSONType <> jtNumber) then Result := 0
  else Result := Node.AsInteger;
end;

// The JSON of a version number: null for 0.
function VersionNumberJSON(Value: integer): TJSONData;
begin
  if Value = 0 then Result := TJSONNull.Create() else Result := TJSONIntegerNumber.Create(Value);
end;

{ ESynthStudioRefused }

constructor ESynthStudioRefused.CreateRefusal(AStatus: integer;
  const ACode, AText: string; AProblems: TJSONArray);
begin
  inherited Create(AText);
  Status := AStatus;
  Code := ACode;
  Problems := AProblems;
end;

destructor ESynthStudioRefused.Destroy;
begin
  Problems.Free;
  inherited Destroy;
end;

{ TWebUISynthSessionStore }

constructor TWebUISynthSessionStore.Create(const ASessionsDir: string);
begin
  inherited Create;
  FLock := TCriticalSection.Create;
  FSessionsDir := IncludeTrailingPathDelimiter(ExpandFileName(ASessionsDir));
  FFacts := TStringList.Create;
  FFacts.OwnsObjects := true;
end;

destructor TWebUISynthSessionStore.Destroy;
begin
  FFacts.Free;
  FLock.Free;
  inherited Destroy;
end;

function TWebUISynthSessionStore.SessionDir(const Id: string): string;
begin
  Result := FSessionsDir + Id + DirectorySeparator;
end;

function TWebUISynthSessionStore.VersionFileName(const Id: string;
  Number: integer): string;
begin
  Result := SessionDir(Id) + csVersionsFolder + DirectorySeparator +
    Format('v%.4d.json', [Number]);
end;

function TWebUISynthSessionStore.NewSessionId(): string;
var
  Stem: string;
begin
  // Not random: the compute lane owns RandSeed. The id is no secret.
  Stem := FormatDateTime('yyyymmdd"-"hhnnss', Now) + '-';
  repeat
    Inc(FIdCount);
    Result := Stem + LowerCase(IntToHex((QWord(GetTickCount64 and $FFFF) +
      QWord(FIdCount and $FFFF) * 40503) and $FFFF, 4));
  until not DirectoryExists(SessionDir(Result));
end;

// True for a whole number 1..MaxInt as fpjson reads a written integer.
function IsVersionNumberNode(Node: TJSONData): boolean;
begin
  Result := ((Node is TJSONIntegerNumber) or (Node is TJSONInt64Number)) and
    (Node.AsInt64 >= 1) and (Node.AsInt64 <= MaxInt);
end;

// True when Data has session.json's fields with their types, current and every
// parent naming a listed version (a hand-edited file may not).
function IsSessionData(Data: TJSONData; const Id: string): boolean;
var
  Top, Entry: TJSONObject;
  Versions, Redo: TJSONArray;
  Numbers: TStringList;
  ItemPos: integer;
  Node: TJSONData;

  function IsListed(Node: TJSONData): boolean;
  begin
    Result := IsVersionNumberNode(Node) and (Numbers.IndexOf(Node.AsString) >= 0);
  end;

begin
  Result := false;
  if not (Data is TJSONObject) then exit;
  Top := TJSONObject(Data);
  if not (Top.Find('id') is TJSONString) or (Top.Get('id', '') <> Id) or
    not (Top.Find('title') is TJSONString) or
    not (Top.Find('versions') is TJSONArray) then exit;
  Node := Top.Find('preset');
  if not ((Node = nil) or (Node.JSONType in [jtNull, jtString])) then exit;
  Node := Top.Find('revision');
  if (Node <> nil) and not (IsVersionNumberNode(Node) or
    ((Node.JSONType = jtNumber) and (Node.AsFloat = 0))) then exit;
  Node := Top.Find('redo');
  if (Node <> nil) and not (Node is TJSONArray) then exit;
  Versions := Top.Arrays['versions'];
  Numbers := TStringList.Create;
  try
    for ItemPos := 0 to Versions.Count - 1 do
    begin
      if not (Versions.Items[ItemPos] is TJSONObject) then exit;
      Entry := Versions.Objects[ItemPos];
      if not IsVersionNumberNode(Entry.Find('number')) or
        not (Entry.Find('origin') is TJSONString) or
        not (Entry.Find('label') is TJSONString) or
        not (Entry.Find('created') is TJSONString) or
        not (Entry.Find('starred') is TJSONBoolean) then exit;
      Numbers.Add(Entry.Find('number').AsString);
    end;
    for ItemPos := 0 to Versions.Count - 1 do
    begin
      Node := Versions.Objects[ItemPos].Find('parent');
      if (Node = nil) or not ((Node.JSONType = jtNull) or IsListed(Node)) then exit;
    end;
    Node := Top.Find('current');
    if (Node = nil) or not ((Node.JSONType = jtNull) or IsListed(Node)) then exit;
    Redo := TJSONArray(Top.Find('redo'));
    if Redo <> nil then
      for ItemPos := 0 to Redo.Count - 1 do
        if not IsVersionNumberNode(Redo.Items[ItemPos]) then exit;
  finally
    Numbers.Free;
  end;
  Result := true;
end;

function TWebUISynthSessionStore.ReadSession(const Id: string): TJSONObject;
var
  Data: TJSONData;
  Sentence: string;
begin
  Sentence := Format('There is no studio session "%s". Pick one from the list' +
    ' of sessions, or start one from a template.',
    [WebUIOneLineStart(Id, csSynthStudioQuotedBytes)]);
  if not IsSynthSessionId(Id) or not FileExists(SessionDir(Id) + csSessionFile) then
    raise Refused(404, 'session_unknown', Sentence);
  try
    Data := ReadJSONFile(SessionDir(Id) + csSessionFile);
  except
    raise Refused(500, 'session_unreadable', Format('The file %s could not be' +
      ' read. The session cannot be opened; start another.', [SessionDir(Id) +
      csSessionFile]));
  end;
  if not IsSessionData(Data, Id) then
  begin
    Data.Free;
    raise Refused(500, 'session_unreadable', Format('The file %s is not a' +
      ' session this program wrote. The session cannot be opened; start' +
      ' another.', [SessionDir(Id) + csSessionFile]));
  end;
  Result := TJSONObject(Data);
  if not (Result.Find('redo') is TJSONArray) then
  begin
    Result.Delete('redo');
    Result.Add('redo', TJSONArray.Create());
  end;
end;

procedure TWebUISynthSessionStore.SaveSession(Data: TJSONObject);
var
  Revision: int64;
  FileName: string;
begin
  Revision := Data.Get('revision', int64(0));
  Data.Delete('revision');
  Data.Add('revision', TJSONInt64Number.Create(Revision + 1));
  FileName := SessionDir(Data.Get('id', '')) + csSessionFile;
  if not WriteFileReplacing(FileName, Data.FormatJSON()) then
    raise Refused(500, 'session_not_saved', Format('The file %s could not be' +
      ' written. Check that the data folder is writable, then try again.',
      [FileName]));
end;

function TWebUISynthSessionStore.VersionEntry(Data: TJSONObject;
  Number: integer): TJSONObject;
var
  Versions: TJSONArray;
  VersionPos: integer;
begin
  Versions := Data.Arrays['versions'];
  for VersionPos := 0 to Versions.Count - 1 do
    if (Versions.Items[VersionPos] is TJSONObject) and
      (Versions.Objects[VersionPos].Get('number', 0) = Number) then
      Exit(Versions.Objects[VersionPos]);
  raise Refused(404, 'version_unknown', Format('Session %s has no version %d.' +
    ' Pick one from the list of versions.', [Data.Get('id', ''), Number]));
end;

function TWebUISynthSessionStore.VersionText(Data: TJSONObject;
  Number: integer): string;
begin
  VersionEntry(Data, Number);
  try
    Result := ReadFileBytes(VersionFileName(Data.Get('id', ''), Number));
  except
    raise Refused(500, 'version_unreadable', Format('The file %s could not be' +
      ' read. Pick another version.', [VersionFileName(Data.Get('id', ''),
      Number)]));
  end;
end;

function TWebUISynthSessionStore.AddVersion(Data: TJSONObject; const Text,
  Origin, VersionLabel: string; Parent: integer; MakeCurrent: boolean): integer;
var
  Versions: TJSONArray;
  VersionPos: integer;
  FileName: string;
  Entry: TJSONObject;
  IsWritten: boolean;
begin
  Versions := Data.Arrays['versions'];
  Result := 1;
  for VersionPos := 0 to Versions.Count - 1 do
    if Versions.Items[VersionPos] is TJSONObject then
      Result := Max(Result, Versions.Objects[VersionPos].Get('number', 0) + 1);
  FileName := VersionFileName(Data.Get('id', ''), Result);
  // A listed version's file is never replaced; a file of this number is not
  // listed (left by a write whose session.json was not saved), so it goes.
  IsWritten := ForceDirectories(ExtractFileDir(FileName));
  if IsWritten then
    try
      SaveTextFile(FileName + '.tmp', NormalText(Text));
    except
      IsWritten := false;
    end;
  if not IsWritten or not ReplaceFileWith(FileName + '.tmp', FileName) then
  begin
    DeleteFile(FileName + '.tmp');
    raise Refused(500, 'version_not_saved', Format('The file %s could not be' +
      ' written. Check that the data folder is writable, then try again.',
      [FileName]));
  end;
  Entry := TJSONObject.Create(['number', Result, 'parent', VersionNumberJSON(Parent),
    'origin', Origin, 'label', VersionLabel, 'created', NowText(),
    'starred', false]);
  Versions.Add(Entry);
  if MakeCurrent then
  begin
    Data.Delete('current');
    Data.Add('current', Result);
    Data.Delete('redo');
    Data.Add('redo', TJSONArray.Create());
  end;
  SaveSession(Data);
end;

// session.can_redo: the version redo would go to is a child of the current one.
function CanRedo(Data: TJSONObject): boolean;
var
  Redo: TJSONArray;
  Versions: TJSONArray;
  VersionPos, Wanted: integer;
begin
  Result := false;
  Redo := Data.Arrays['redo'];
  if Redo.Count = 0 then exit;
  Wanted := VersionNumberOf(Redo.Items[Redo.Count - 1]);
  Versions := Data.Arrays['versions'];
  for VersionPos := 0 to Versions.Count - 1 do
    if (Versions.Items[VersionPos] is TJSONObject) and
      (Versions.Objects[VersionPos].Get('number', 0) = Wanted) and
      (VersionNumberOf(Versions.Objects[VersionPos].Find('parent')) =
      VersionNumberOf(Data.Find('current'))) then Exit(true);
end;

function TWebUISynthSessionStore.SessionJSON(Data: TJSONObject): TJSONObject;
var
  Current: integer;
  CanUndo: boolean;
begin
  Current := VersionNumberOf(Data.Find('current'));
  CanUndo := (Current <> 0) and (VersionNumberOf(VersionEntry(Data,
    Current).Find('parent')) <> 0);
  Result := TJSONObject(Data.Clone);
  Result.Add('can_undo', CanUndo);
  Result.Add('can_redo', CanRedo(Data));
end;

function TWebUISynthSessionStore.KeptFacts(const Text: string): TJSONObject;
var
  Hash: string;
  FactsPos: integer;
begin
  Hash := SHA1Print(SHA1String(Text));
  FactsPos := FFacts.IndexOf(Hash);
  if FactsPos >= 0 then Exit(TJSONObject(TJSONObject(FFacts.Objects[FactsPos]).Clone));
  Result := SynthStudioScoreFacts(Text);
  KeepFacts(Text, Result);
end;

procedure TWebUISynthSessionStore.KeepFacts(const Text: string; Facts: TJSONObject);
var
  Hash: string;
begin
  Hash := SHA1Print(SHA1String(Text));
  if FFacts.IndexOf(Hash) >= 0 then exit;
  FFacts.AddObject(Hash, Facts.Clone);
  while FFacts.Count > csSynthStudioFactsKept do FFacts.Delete(0);
end;

function TWebUISynthSessionStore.ScoreJSON(Data: TJSONObject;
  Number: integer): TJSONObject;
var
  Text: string;
  Facts: TJSONObject;
begin
  Text := VersionText(Data, Number);
  Facts := KeptFacts(Text);
  try
    Result := TJSONObject.Create(['version', Number, 'text', Text, 'outline',
      Facts.Extract('outline'), 'problems', Facts.Extract('problems'),
      'render_key', Facts.Extract('render_key')]);
  finally
    Facts.Free;
  end;
end;

function TWebUISynthSessionStore.StateJSON(Data: TJSONObject): TJSONObject;
var
  Current: integer;
begin
  Result := TJSONObject.Create();
  try
    Result.Add('session', SessionJSON(Data));
    Current := VersionNumberOf(Data.Find('current'));
    if Current <> 0 then Result.Add('score', ScoreJSON(Data, Current))
    else Result.Add('score', TJSONNull.Create());
    Result.Add('notes', TJSONArray.Create());
    Result.Add('proposals', TJSONArray.Create());
    Result.Add('revision', TJSONInt64Number.Create(Data.Get('revision', int64(0))));
  except
    Result.Free;
    raise;
  end;
end;

function TWebUISynthSessionStore.ChosenVersion(Data: TJSONObject;
  Version: integer): integer;
begin
  if Version = 0 then Result := VersionNumberOf(Data.Find('current'))
  else Result := Version;
  VersionEntry(Data, Result);
end;

function TWebUISynthSessionStore.Load(const Preset, Text: string; HasPreset,
  HasText: boolean; const Title: string): TJSONObject;
var
  ScoreText, TemplateDir, Name, Id: string;
  ReadScore: TSynthScore;
  Problems: TJSONArray;
  Data: TJSONObject;
begin
  if HasPreset = HasText then
    raise Refused(400, 'load_needs_one', 'Give a template''s name ("preset")' +
      ' or a score''s text ("text"), one of the two.');
  if CharCount(Title) > csSynthStudioLabelMaxChars then
    raise Refused(400, 'title_invalid', Format('A session''s title is at most' +
      ' %d characters. Write a shorter one.', [csSynthStudioLabelMaxChars]));
  ScoreText := Text;
  if HasPreset then
  begin
    if Length(Preset) > csSynthStudioQuotedBytes then
      raise Refused(404, 'preset_unknown', 'There is no template of that name.' +
        ' Pick one from the list of templates.');
    TemplateDir := SynthFindTemplateDir;
    if TemplateDir = '' then
      raise Refused(404, 'preset_unknown', UpCase(SynthTemplateDirMissingText[1]) +
        Copy(SynthTemplateDirMissingText, 2, MaxInt) + '.');
    try
      ScoreText := SynthTemplateText(TemplateDir, Preset);
    except
      on E: ESynthTemplateRefused do
        raise Refused(404, 'preset_unknown', WebUIOneLineStart(UpCase(
          E.Message[1]) + Copy(E.Message, 2, MaxInt) + '.', 1000));
    end;
  end;
  if not SynthStudioCheckScore(ScoreText, ReadScore, Problems) then
    raise Refused(400, 'score_problems', Format('The score has %d problem(s);' +
      ' fix them, then load it again.', [Problems.Count]), Problems);
  Name := Title;
  if Name = '' then Name := ReadScore.Title;
  if Name = '' then Name := Preset;
  if Name = '' then Name := 'untitled';
  FLock.Enter;
  try
    Id := NewSessionId();
    if not ForceDirectories(SessionDir(Id) + csVersionsFolder) then
      raise Refused(500, 'session_not_saved', Format('The folder %s could not be' +
        ' created. Check that the data folder is writable, then try again.',
        [SessionDir(Id)]));
    Data := TJSONObject.Create(['format', csSynthStudioSessionFormat, 'id', Id,
      'created', NowText()]);
    try
      if HasPreset then Data.Add('preset', Preset)
      else Data.Add('preset', TJSONNull.Create());
      Data.Add('title', Name);
      Data.Add('current', TJSONNull.Create());
      Data.Add('versions', TJSONArray.Create());
      Data.Add('redo', TJSONArray.Create());
      if HasPreset then
        AddVersion(Data, ScoreText, 'preset', 'the ' + Preset + ' template', 0, true)
      else AddVersion(Data, ScoreText, 'text', 'the score given', 0, true);
      Result := StateJSON(Data);
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.State(const Id: string; Since: int64): TJSONObject;
var
  Data: TJSONObject;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      if (Since >= 0) and (Data.Get('revision', int64(0)) = Since) then
        Result := TJSONObject.Create(['revision', TJSONInt64Number.Create(Since),
          'unchanged', true])
      else Result := StateJSON(Data);
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.Score(const Id: string;
  Version: integer): TJSONObject;
var
  Data: TJSONObject;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      Result := ScoreJSON(Data, ChosenVersion(Data, Version));
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.AddText(const Id: string; Version: integer;
  const Text: string): TJSONObject;
var
  Data: TJSONObject;
  Base: integer;
  Typed: string;
  ReadScore: TSynthScore;
  Problems: TJSONArray;
begin
  Typed := NormalText(Text);
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      // As app.text: the text is checked before the base version is looked up.
      if not SynthStudioCheckScore(Typed, ReadScore, Problems) then
        Exit(TJSONObject.Create(['ok', false, 'problems', Problems, 'outline',
          TJSONNull.Create()]));
      Base := ChosenVersion(Data, Version);
      if Typed = VersionText(Data, Base) then
      begin
        Result := StateJSON(Data);
        Result.Add('ok', true);
        Result.Add('unchanged', true);
        exit;
      end;
      AddVersion(Data, Typed, 'edit', 'typed in the score file', Base, true);
      Result := StateJSON(Data);
      Result.Add('ok', true);
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.Edit(const Id: string; Version: integer;
  Ops: TJSONArray; const EditLabel: string; DryRun: boolean): TJSONObject;
var
  Data: TJSONObject;
  Base, Attempt: integer;
  Text: string;
  Edited: TSynthEditResult;
  Facts: TJSONObject;
  IsUnchanged: boolean;
begin
  if Ops.Count = 0 then
    raise Refused(400, 'ops_invalid', 'Give a list of edits ("ops"), at least one.');
  if Ops.Count > csSynthMaxEditOps then
    raise Refused(400, 'ops_invalid', Format('Give at most %d edits in one request' +
      ' (got %d).', [csSynthMaxEditOps, Ops.Count]));
  for Attempt := 1 to csSynthStudioEditAttempts do
  begin
    FLock.Enter;
    try
      Data := ReadSession(Id);
      try
        Base := ChosenVersion(Data, Version);
        Text := VersionText(Data, Base);
      finally
        Data.Free;
      end;
    finally
      FLock.Leave;
    end;
    // The ops and the reading of the result run outside the lock (a version never changes).
    try
      Edited := SynthApplyEdits(Text, Ops);
    except
      on E: ESynthEditRefused do
        raise Refused(400, 'edit_refused', WebUIOneLineStart(UpCase(E.Message[1]) +
          Copy(E.Message, 2, MaxInt) + '.', 1000));
    end;
    Facts := SynthStudioScoreFacts(Edited.Text);
    try
      if DryRun or (Facts.Arrays['problems'].Count > 0) then
      begin
        Result := TJSONObject.Create(['ok', Facts.Arrays['problems'].Count = 0,
          'problems', Facts.Extract('problems'), 'outline', Facts.Extract('outline'),
          'notes', SynthStringsJSON(Edited.Notes), 'labels', SynthStringsJSON(Edited.Labels),
          'text', Edited.Text]);
        exit;
      end;
      IsUnchanged := SynthSameScoreJSON(Text, Edited.Text);
      FLock.Enter;
      try
        Data := ReadSession(Id);
        try
          // Edited from the current version, which another request has moved: compute again.
          if (Version = 0) and (VersionNumberOf(Data.Find('current')) <> Base) then continue;
          KeepFacts(Edited.Text, Facts);
          // The same JSON in another layout is no new version.
          if not IsUnchanged then
            AddVersion(Data, Edited.Text, 'edit', SynthEditLabel(EditLabel, Edited.Labels), Base, true);
          Result := StateJSON(Data);
          Result.Add('ok', true);
          if IsUnchanged then Result.Add('unchanged', true);
          Result.Add('edit_notes', SynthStringsJSON(Edited.Notes));
          Result.Add('labels', SynthStringsJSON(Edited.Labels));
          exit;
        finally
          Data.Free;
        end;
      finally
        FLock.Leave;
      end;
    finally
      Facts.Free;
    end;
  end;
  raise Refused(409, 'session_busy', 'The session changed while the edit was made,' +
    ' three times. Send the edit again.');
end;

function TWebUISynthSessionStore.Undo(const Id: string): TJSONObject;
var
  Data: TJSONObject;
  Current, Parent: integer;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      Current := VersionNumberOf(Data.Find('current'));
      Parent := 0;
      if Current <> 0 then
        Parent := VersionNumberOf(VersionEntry(Data, Current).Find('parent'));
      if Parent <> 0 then
      begin
        Data.Arrays['redo'].Add(Current);
        Data.Delete('current');
        Data.Add('current', Parent);
        SaveSession(Data);
      end;
      Result := StateJSON(Data);
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.Redo(const Id: string): TJSONObject;
var
  Data: TJSONObject;
  Stack: TJSONArray;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      if CanRedo(Data) then
      begin
        Stack := Data.Arrays['redo'];
        Data.Delete('current');
        Data.Add('current', VersionNumberOf(Stack.Items[Stack.Count - 1]));
        Stack.Delete(Stack.Count - 1);
        SaveSession(Data);
      end;
      Result := StateJSON(Data);
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.SetCurrent(const Id: string;
  Version: integer): TJSONObject;
var
  Data: TJSONObject;
  Stack: TJSONArray;
  Current: integer;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      Current := VersionNumberOf(Data.Find('current'));
      if Version <> Current then
      begin
        // Kept only when it is where redo would go.
        Stack := Data.Arrays['redo'];
        if (Stack.Count > 0) and (VersionNumberOf(Stack.Items[Stack.Count - 1]) =
          Version) and (VersionNumberOf(VersionEntry(Data, Version).Find('parent')) =
          Current) then
          Stack.Delete(Stack.Count - 1)
        else
        begin
          VersionEntry(Data, Version);
          Stack.Clear;
        end;
        Data.Delete('current');
        Data.Add('current', Version);
        SaveSession(Data);
      end
      else VersionEntry(Data, Version);
      Result := StateJSON(Data);
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.UpdateVersion(const Id: string;
  Version: integer; HasLabel: boolean; const NewLabel: string; HasStar,
  Starred: boolean): TJSONObject;
var
  Data, Entry: TJSONObject;
  Collapsed: string;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      Entry := VersionEntry(Data, Version);
      if HasLabel then
      begin
        Collapsed := CollapsedSpaces(NewLabel);
        if (Collapsed = '') or (CharCount(Collapsed) > csSynthStudioLabelMaxChars) then
          raise Refused(400, 'label_invalid', Format('A version''s name is 1 to' +
            ' %d characters. Write a shorter or a non-empty name.',
            [csSynthStudioLabelMaxChars]));
        Entry.Delete('label');
        Entry.Add('label', Collapsed);
      end;
      if HasStar then
      begin
        Entry.Delete('starred');
        Entry.Add('starred', Starred);
      end;
      SaveSession(Data);
      Result := TJSONObject.Create(['session', SessionJSON(Data)]);
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.ListJSON(): TJSONArray;
var
  Info: TSearchRec;
  Ids: TStringList;
  IdPos: integer;
  Data: TJSONData;
  Versions: TJSONData;
  Item: TJSONObject;
begin
  Result := TJSONArray.Create();
  Ids := TStringList.Create;
  FLock.Enter;
  try
    if FindFirst(FSessionsDir + '*', faDirectory, Info) = 0 then
    try
      repeat
        if ((Info.Attr and faDirectory) <> 0) and IsSynthSessionId(Info.Name) then
          Ids.Add(Info.Name);
      until FindNext(Info) <> 0;
    finally
      FindClose(Info);
    end;
    Ids.Sort;
    for IdPos := Ids.Count - 1 downto 0 do
    begin
      if Result.Count >= csSynthStudioListedSessions then break;
      // A session.json that cannot be read is left out.
      Data := nil;
      try
        Data := ReadJSONFile(SessionDir(Ids[IdPos]) + csSessionFile);
      except
        FreeAndNil(Data);
      end;
      try
        if not (Data is TJSONObject) then continue;
        Item := TJSONObject.Create(['id', Ids[IdPos]]);
        with TJSONObject(Data) do
        begin
          if Find('title') <> nil then Item.Add('title', Find('title').Clone)
          else Item.Add('title', TJSONNull.Create());
          if Find('preset') <> nil then Item.Add('preset', Find('preset').Clone)
          else Item.Add('preset', TJSONNull.Create());
          if Find('created') <> nil then Item.Add('created', Find('created').Clone)
          else Item.Add('created', TJSONNull.Create());
          Versions := Find('versions');
        end;
        if Versions is TJSONArray then Item.Add('versions', Versions.Count)
        else Item.Add('versions', 0);
        Result.Add(Item);
      finally
        Data.Free;
      end;
    end;
  finally
    FLock.Leave;
    Ids.Free;
  end;
end;

function TWebUISynthSessionStore.RenderSource(const Id: string;
  Version: integer; out Number: integer): string;
var
  Data: TJSONObject;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      Number := ChosenVersion(Data, Version);
      Result := VersionText(Data, Number);
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

{ TWebUISynthStudioRenderJob }

constructor TWebUISynthStudioRenderJob.Create(AStore: TWebUIOutputStore;
  ASettings: TJSONObject; const AScore: TSynthScore; const AScoreText: string;
  AStepDelayMs: integer);
begin
  inherited CreateForScore(AStore, ASettings, AScore, AScoreText, AStepDelayMs,
    csWebUISynthRenderKind);
  AddCompanion('listen', csListenExtension);
end;

procedure TWebUISynthStudioRenderJob.Execute();
begin
  FStartTick := GetTickCount64;
  inherited Execute();
end;

procedure TWebUISynthStudioRenderJob.ScoreWritten(const Channels: TSynthChannels;
  const Render: TSynthRender; Info: TJSONObject);
var
  Listen: TSynthChannels;
  ChannelPos, SamplePos: integer;
  Level: double;
begin
  // As app._render_whole writes the audition WAV: louder, then clipped.
  Level := Power(10, csSynthStudioAuditionGainDb / 20);
  SetLength(Listen, Length(Channels));
  for ChannelPos := 0 to High(Channels) do
  begin
    SetLength(Listen[ChannelPos], Length(Channels[ChannelPos]));
    for SamplePos := 0 to High(Channels[ChannelPos]) do
      Listen[ChannelPos][SamplePos] := EnsureRange(Channels[ChannelPos][SamplePos] *
        Level, -1.0, 1.0);
  end;
  SynthWriteWav(CompanionTempName(csListenExtension), Listen);
  Info.Add('render_key', Settings.Get('render_key', ''));
  Info.Add('seconds', SynthNumberJSON(RoundTo(Length(Channels[0]) / csSynthRate, -3)));
  Info.Add('samples', Length(Channels[0]));
  Info.Add('first_sample', TJSONInt64Number.Create(Render.FirstSample));
  Info.Add('loop', Score.Loop);
  Info.Add('audition_gain_db', SynthNumberJSON(csSynthStudioAuditionGainDb));
  Info.Add('pass_samples', TJSONInt64Number.Create(SynthScoreSamples(Score)));
  Info.Add('bar_samples', TJSONInt64Number.Create(Score.Bar));
  Info.Add('render_seconds', SynthNumberJSON(RoundTo((GetTickCount64 -
    FStartTick) / 1000, -2)));
end;

{ TWebUISynthStudioFeature }

constructor TWebUISynthStudioFeature.Create(ASessions: TWebUISynthSessionStore;
  AOutputs: TWebUIOutputStore);
begin
  inherited Create;
  FSessions := ASessions;
  FOutputs := AOutputs;
  FRenderLock := TCriticalSection.Create;
  FKeyJobs := TWebUIHeldJobs.Create;
  FSessionJobs := TWebUIHeldJobs.Create;
  FRenderIds := TStringList.Create;
  FJobSessions := TStringList.Create;
end;

destructor TWebUISynthStudioFeature.Destroy;
begin
  FKeyJobs.Free;
  FSessionJobs.Free;
  FRenderIds.Free;
  FJobSessions.Free;
  FRenderLock.Free;
  inherited Destroy;
end;

procedure TWebUISynthStudioFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', csWebUISynthStudioPrefix, @HandleGet);
  Handler.AddRoute('POST', csWebUISynthStudioPrefix, @HandlePost);
end;

procedure TWebUISynthStudioFeature.KeyJobReleased(const Key: string; Job: TWebUIJob);
begin
  if (Job.State = wjsDone) and (Job is TWebUISynthStudioRenderJob) and
    (TWebUISynthStudioRenderJob(Job).OutputId <> '') then
    FRenderIds.Values[Key] := TWebUISynthStudioRenderJob(Job).OutputId;
  if FJobSessions.IndexOfName(IntToStr(Job.Id)) >= 0 then
    FJobSessions.Delete(FJobSessions.IndexOfName(IntToStr(Job.Id)));
end;

procedure TWebUISynthStudioFeature.LeaveOlderRender(const SessionId: string;
  Job: TWebUIJob);
var
  Older: TWebUIJob;
  Waiting: string;
begin
  Older := FSessionJobs.Active(SessionId, true);
  if (Older = nil) or (Older = Job) then exit;
  Waiting := StringReplace(FJobSessions.Values[IntToStr(Older.Id)],
    ',' + SessionId + ',', ',', []);
  FJobSessions.Values[IntToStr(Older.Id)] := Waiting;
  if (Waiting <> '') and (Waiting <> ',') then exit;
  // No session waits on it any more: dropped if it has not started, marked so
  // that the page does not report it as stopped by the user.
  Older.SetResultValue('superseded', TJSONBoolean.Create(true));
  if not Older.CancelIfQueued() then
    Older.SetResultValue('superseded', TJSONBoolean.Create(false));
end;

procedure TWebUISynthStudioFeature.JoinRender(const SessionId: string; Job: TWebUIJob);
var
  Waiting: string;
begin
  Waiting := FJobSessions.Values[IntToStr(Job.Id)];
  if Waiting = '' then Waiting := ',';
  if Pos(',' + SessionId + ',', Waiting) = 0 then
    FJobSessions.Values[IntToStr(Job.Id)] := Waiting + SessionId + ',';
  if FSessionJobs.Active(SessionId, false) <> Job then
  begin
    Job.AddRef();
    FSessionJobs.Add(SessionId, Job);
  end;
end;

// True when Info has every field a cached render's answer copies.
function IsRenderInfo(Info: TJSONData): boolean;
const
  csNumberFields: array[0..6] of string = ('seconds', 'samples', 'render_seconds',
    'pass_samples', 'bar_samples', 'first_sample', 'channels');
var
  Name: string;
  Loudness: TJSONData;
begin
  Result := false;
  if not (Info is TJSONObject) or
    not (TJSONObject(Info).Find('warnings') is TJSONArray) then exit;
  // Null for a silent render.
  Loudness := TJSONObject(Info).Find('loudness_lufs');
  if not ((Loudness is TJSONNumber) or (Loudness is TJSONNull)) then exit;
  for Name in csNumberFields do
    if not (TJSONObject(Info).Find(Name) is TJSONNumber) then exit;
  Result := true;
end;

function TWebUISynthStudioFeature.FindRender(const Key: string): TJSONObject;
var
  Items: TJSONArray;
  ItemPos, Total: integer;
  Item: TJSONObject;
  Settings: TJSONData;
  Id: string;
begin
  if not FIsRenderListRead then
  begin
    // Once per run: the renders an earlier run kept, oldest first so the newest wins.
    FIsRenderListRead := true;
    Items := FOutputs.ListJSON(csWebUISynthRenderKind, 0, MaxInt, Total);
    try
      for ItemPos := Items.Count - 1 downto 0 do
      begin
        Item := Items.Objects[ItemPos];
        Settings := Item.Find('settings');
        if (Settings is TJSONObject) and
          (TJSONObject(Settings).Get('render_key', '') <> '') then
          FRenderIds.Values[TJSONObject(Settings).Get('render_key', '')] :=
            Item.Get('id', '');
      end;
    finally
      Items.Free;
    end;
  end;
  Result := nil;
  Id := FRenderIds.Values[Key];
  if Id = '' then exit;
  Result := FOutputs.ItemJSON(csWebUISynthRenderKind, Id);
  if (Result <> nil) and (Result.Get('listen_url', '') <> '') and
    IsRenderInfo(Result.Find('info')) then exit;
  // Deleted (by the user or by the cap of the output store) or a damaged sidecar.
  FreeAndNil(Result);
  FRenderIds.Delete(FRenderIds.IndexOfName(Key));
end;

// app._slice_wav: frames Skip .. + SampleCount of the WAV Source, bit-exact, to Target.
procedure CutSection(const Source, Target: string; ChannelCount, FrameBytes: integer;
  Skip, SampleCount: Int64);
var
  Input, Output: TFileStream;
  FrameCount: Int64;
begin
  Input := TFileStream.Create(Source, fmOpenRead or fmShareDenyWrite);
  try
    FrameCount := Max(Int64(0), (Input.Size - csWavHeaderBytes) div FrameBytes);
    Skip := EnsureRange(Skip, 0, FrameCount);
    SampleCount := EnsureRange(SampleCount, 0, FrameCount - Skip);
    Output := TFileStream.Create(Target, fmCreate);
    try
      WriteWav16Header(Output, ChannelCount, csSynthRate, SampleCount);
      Input.Position := csWavHeaderBytes + Skip * FrameBytes;
      if SampleCount > 0 then Output.CopyFrom(Input, SampleCount * FrameBytes);
    finally
      Output.Free;
    end;
  finally
    Input.Free;
  end;
end;

function TWebUISynthStudioFeature.SectionURL(Item: TJSONObject;
  SectionPos: integer; FirstSample, SampleCount: Int64): string;
var
  Id, Extension, Source: string;
  Info: TJSONObject;
  ChannelCount, FrameBytes: integer;
begin
  Id := Item.Get('id', '');
  Info := Item.Objects['info'];
  Extension := Format('s%d.%s', [SectionPos + 1, csListenExtension]);
  Result := csWebUIFilesURL + csWebUISynthRenderKind + '/' + Id + '.' + Extension;
  if FileExists(FOutputs.ItemFileName(csWebUISynthRenderKind, Id, Extension)) then
    exit;
  // app._slice_wav: frames FirstSample .. + SampleCount of the listening WAV, bit-exact.
  ChannelCount := EnsureRange(Info.Get('channels', 2), 1, 2);
  FrameBytes := 2 * ChannelCount;
  Source := FOutputs.ItemFileName(csWebUISynthRenderKind, Id, csListenExtension);
  try
    CutSection(Source, FOutputs.TempFileName(csWebUISynthRenderKind, Id, Extension),
      ChannelCount, FrameBytes, FirstSample - Info.Get('first_sample', int64(0)),
      SampleCount);
  except
    on E: Exception do
    begin
      DeleteFile(FOutputs.TempFileName(csWebUISynthRenderKind, Id, Extension));
      raise Refused(500, 'section_not_saved', 'The section could not be cut' +
        ' from the render (it may have been deleted). Press play again.');
    end;
  end;
  if not FOutputs.PublishItemFile(csWebUISynthRenderKind, Id, Extension) then
    raise Refused(500, 'section_not_saved', 'The section could not be cut from' +
      ' the render (it may have been deleted). Press play again.');
end;


function TWebUISynthStudioFeature.Render(RequestObject: TJSONObject): TJSONObject;
var
  SessionId, Text, Key, SectionName, Names: string;
  Version, Number, SectionPos, FoundPos: integer;
  Score: TSynthScore;
  Problems: TJSONArray;
  Node: TJSONData;
  IsSectionGiven: boolean;
  Item, Info, Settings, Section: TJSONObject;
  Job: TWebUIJob;
  FirstSample, SampleCount: Int64;
begin
  SessionId := RequiredTextOf(RequestObject, 'session');
  Version := WholeNumberOf(FindRequestValue(RequestObject, 'version'), 'version', 0);
  SectionName := TextOf(RequestObject, 'section', IsSectionGiven);
  Node := FindRequestValue(RequestObject, 'mute');
  if (Node <> nil) and not ((Node is TJSONArray) and (Node.Count = 0)) then
    raise Refused(400, 'mute_not_available', 'Muting tracks is not available' +
      ' yet. Send "mute": [] or leave it out.');
  Node := FindRequestValue(RequestObject, 'narration');
  if (Node <> nil) and not ((Node.JSONType = jtBoolean) and not Node.AsBoolean) then
    raise Refused(400, 'narration_not_available', 'Playing under narration is' +
      ' not available. Send "narration": false or leave it out.');
  if FindRequestValue(RequestObject, 'variation') <> nil then
    raise Refused(400, 'variation_not_available', 'Variations are not available' +
      ' yet. Send "variation": null or leave it out.');
  Text := FSessions.RenderSource(SessionId, Version, Number);
  if not SynthStudioCheckScore(Text, Score, Problems) then
    raise Refused(400, 'score_problems', Format('Version %d has problems; fix' +
      ' them before playing it.', [Number]), Problems);
  Key := SynthStudioRenderKey(Text);
  FoundPos := -1;
  if IsSectionGiven then
  begin
    Names := '';
    for SectionPos := 0 to High(Score.Sections) do
    begin
      if Score.Sections[SectionPos].Name = SectionName then FoundPos := SectionPos;
      if Names <> '' then Names := Names + ', ';
      Names := Names + Score.Sections[SectionPos].Name;
    end;
    if FoundPos < 0 then
      raise Refused(400, 'section_unknown', Format('Version %d has no section' +
        ' "%s" (sections: %s). Pick one of them.', [Number, WebUIOneLineStart(
        SectionName, csSynthStudioQuotedBytes), WebUIOneLineStart(Names, 400)]));
  end;
  Result := TJSONObject.Create(['version', Number, 'variation', TJSONNull.Create(),
    'key', Key, 'muted', TJSONArray.Create(), 'narration', false]);
  try
    FRenderLock.Enter;
    try
      FKeyJobs.ReleaseFinished(@KeyJobReleased);
      FSessionJobs.ReleaseFinished(nil);
      Item := FindRender(Key);
      if Item <> nil then
      begin
        // Result owns it from here, so an exception below leaks nothing.
        Result.Add('output', Item);
        LeaveOlderRender(SessionId, nil);
        Info := Item.Objects['info'];
        Result.Add('cached', true);
        Result.Add('url', Item.Get('listen_url', ''));
        Result.Add('seconds', Info.Find('seconds').Clone);
        Result.Add('samples', Info.Find('samples').Clone);
        Result.Add('loop', Info.Get('loop', true));
        Result.Add('audition_gain_db', SynthNumberJSON(csSynthStudioAuditionGainDb));
        Result.Add('warnings', Info.Find('warnings').Clone);
        Result.Add('render_seconds', Info.Find('render_seconds').Clone);
        Result.Add('pass_samples', Info.Find('pass_samples').Clone);
        Result.Add('bar_samples', Info.Find('bar_samples').Clone);
        Result.Add('loudness', Info.Find('loudness_lufs').Clone);
        if Info.Find('check') <> nil then Result.Add('check', Info.Find('check').Clone)
        else Result.Add('check', TJSONNull.Create());
        Result.Add('facts_pending', false);
        if FoundPos >= 0 then
        begin
          FirstSample := Int64(Score.Sections[FoundPos].FirstBar) * Score.Bar;
          if FoundPos = High(Score.Sections) then
            SampleCount := Info.Get('samples', int64(0)) + Info.Get('first_sample',
              int64(0)) - FirstSample
          else SampleCount := Int64(Score.Sections[FoundPos].Bars) * Score.Bar;
          Result.Delete('url');
          Result.Add('url', SectionURL(Item, FoundPos, FirstSample, SampleCount));
          Section := TJSONObject.Create(['name', SectionName]);
          Section.Add('start', SynthNumberJSON(FirstSample / csSynthRate));
          Section.Add('seconds', SynthNumberJSON(SampleCount / csSynthRate));
          Result.Add('section', Section);
        end
        else Result.Add('section', TJSONNull.Create());
        Result.Add('job', TJSONNull.Create());
        exit;
      end;
      Result.Add('cached', false);
      if FoundPos >= 0 then
        Result.Add('section', TJSONObject.Create(['name', SectionName]))
      else Result.Add('section', TJSONNull.Create());
      Job := FKeyJobs.Active(Key, true);
      LeaveOlderRender(SessionId, Job);
      if Job = nil then
      begin
        Settings := TJSONObject.Create(['mode', 'score', 'title', Score.Title,
          'seed', Score.Seed, 'check', true, 'session', SessionId,
          'version', Number, 'render_key', Key]);
        Job := Handler.JobSystem.SubmitHeld(TWebUISynthStudioRenderJob.Create(
          FOutputs, Settings, Score, Text, Handler.Options.TestStepDelayMs));
        FKeyJobs.Add(Key, Job);
      end;
      JoinRender(SessionId, Job);
      Result.Add('job', Handler.JobSystem.Jobs.SnapshotJSON(Job.Id));
    finally
      FRenderLock.Leave;
    end;
  except
    Result.Free;
    raise;
  end;
end;

// The query field Name, its value in Value; false when absent.
function QueryText(ARequest: TFPHTTPConnectionRequest; const Name: string;
  out Value: string): boolean;
begin
  Result := ARequest.QueryFields.IndexOfName(Name) >= 0;
  Value := ARequest.QueryFields.Values[Name];
end;

// The whole number of query field Name (absent or empty: Default).
function QueryNumber(ARequest: TFPHTTPConnectionRequest; const Name: string;
  Default: int64; Low: int64): int64;
var
  Text: string;
begin
  if not QueryText(ARequest, Name, Text) or (Text = '') then Exit(Default);
  if not IsDecimalDigits(Text, 9) or (StrToInt64(Text) < Low) then
    raise Refused(400, Name + '_invalid', Format('"%s" must be a whole number' +
      ' from %d.', [Name, Low]));
  Result := StrToInt64(Text);
end;

function PresetsJSON(): TJSONArray;
var
  ItemPos: integer;
  Item: TJSONObject;
begin
  Result := SynthTemplatesJSON(SynthFindTemplateDir);
  // A template that does not read (it has problems, no seconds) cannot be loaded.
  for ItemPos := Result.Count - 1 downto 0 do
    if not (Result.Items[ItemPos] is TJSONObject) or
      (Result.Objects[ItemPos].Find('seconds') = nil) then
      Result.Delete(ItemPos)
    else
    begin
      Item := Result.Objects[ItemPos];
      Item.Add('one_line', SynthStudioOneLine(Item.Get('description', '')));
    end;
end;

procedure SendStudioRefusal(AResponse: TFPHTTPConnectionResponse;
  E: ESynthStudioRefused);
var
  Details: TJSONObject;
begin
  Details := nil;
  if E.Problems <> nil then
    Details := TJSONObject.Create(['problems', E.Problems.Clone]);
  SendRefusalWithDetails(AResponse, E.Status, E.Message, E.Code, Details);
end;

procedure TWebUISynthStudioFeature.HandleGet(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Answer: TJSONData;
  SessionId: string;
begin
  try
    if PathRest = 'info' then
      Answer := TJSONObject.Create(['default_preset', csSynthStudioDefaultPreset,
        'audition_gain_db', SynthNumberJSON(csSynthStudioAuditionGainDb),
        'render_version', csSynthStudioRenderVersion])
    else if PathRest = 'presets' then Answer := PresetsJSON()
    else if PathRest = 'patches' then Answer := SynthStudioCatalogJSON()
    else if PathRest = 'sessions' then Answer := FSessions.ListJSON()
    else if PathRest = 'session' then
    begin
      if not QueryText(ARequest, 'session', SessionId) or (SessionId = '') then
        Answer := TJSONObject.Create(['session', TJSONNull.Create(), 'score',
          TJSONNull.Create(), 'notes', TJSONArray.Create(), 'proposals',
          TJSONArray.Create(), 'revision', 0])
      else Answer := FSessions.State(SessionId, QueryNumber(ARequest, 'since',
        -1, 0));
    end
    else if PathRest = 'score' then
    begin
      if not QueryText(ARequest, 'session', SessionId) or (SessionId = '') then
        raise Refused(400, 'session_missing', 'The request has no "session".' +
          ' Send the session''s id.');
      Answer := FSessions.Score(SessionId, QueryNumber(ARequest, 'version', 0, 1));
    end
    else if IsStringInList(PathRest, ['load', 'open', 'validate', 'text', 'edit',
      'undo', 'redo', 'current', 'version', 'render']) then
    begin
      SendMethodNotAllowed(ARequest, AResponse, 'POST');
      exit;
    end
    else
    begin
      SendError(AResponse, 404, 'There is no such studio address. Reload the' +
        ' page.');
      exit;
    end;
  except
    on E: ESynthStudioRefused do
    begin
      SendStudioRefusal(AResponse, E);
      exit;
    end;
  end;
  SendJSONWithTime(AResponse, 200, 'result', Answer);
end;

procedure TWebUISynthStudioFeature.HandlePost(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject: TJSONObject;
  Answer: TJSONData;
  Preset, Text, Title, NewLabel: string;
  HasPreset, HasText, HasTitle, HasLabel: boolean;
  Node, DryRunNode, OpsRequest: TJSONData;
  Facts: TJSONObject;
begin
  if IsStringInList(PathRest, ['info', 'presets', 'patches', 'sessions',
    'session', 'score']) then
  begin
    SendMethodNotAllowed(ARequest, AResponse, 'GET');
    exit;
  end;
  if not IsStringInList(PathRest, ['load', 'open', 'validate', 'text', 'edit',
    'undo', 'redo', 'current', 'version', 'render']) then
  begin
    SendError(AResponse, 404, 'There is no such studio address. Reload the page.');
    exit;
  end;
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    try
      if PathRest = 'load' then
      begin
        Preset := TextOf(RequestObject, 'preset', HasPreset);
        Text := TextOf(RequestObject, 'text', HasText);
        Title := TextOf(RequestObject, 'title', HasTitle);
        Answer := FSessions.Load(Preset, Text, HasPreset, HasText, Title);
      end
      else if PathRest = 'open' then
        Answer := FSessions.State(RequiredTextOf(RequestObject, 'session'), -1)
      else if PathRest = 'validate' then
      begin
        Facts := SynthStudioScoreFacts(RequiredTextOf(RequestObject, 'text'));
        try
          Answer := TJSONObject.Create(['ok', Facts.Arrays['problems'].Count = 0,
            'problems', Facts.Extract('problems'), 'outline', Facts.Extract('outline')]);
        finally
          Facts.Free;
        end;
      end
      else if PathRest = 'edit' then
      begin
        // The ops read again by the score reader: an integer beyond 64 bits keeps its digits.
        OpsRequest := nil;
        try
          OpsRequest := SynthParseScoreJSON(ARequest.Content, 'request');
        except
          on ESynthScoreProblems do OpsRequest := nil;
        end;
        try
          if OpsRequest is TJSONObject then Node := TJSONObject(OpsRequest).Find('ops')
          else Node := FindRequestValue(RequestObject, 'ops');
          if (Node = nil) or (Node.JSONType <> jtArray) then
            raise Refused(400, 'ops_invalid', 'Send "ops" as a list of edits, e.g.' +
              ' [{"op": "set", "path": "tempo", "value": 100}].');
          NewLabel := TextOf(RequestObject, 'label', HasLabel);
          DryRunNode := FindRequestValue(RequestObject, 'dry_run');
          if (DryRunNode <> nil) and (DryRunNode.JSONType <> jtBoolean) then
            raise Refused(400, 'dry_run_invalid', Format('"dry_run" must be true' +
              ' or false, not %s.', [WebUIJSONTypeWords(DryRunNode)]));
          Answer := FSessions.Edit(RequiredTextOf(RequestObject, 'session'),
            WholeNumberOf(FindRequestValue(RequestObject, 'version'), 'version', 0),
            TJSONArray(Node), NewLabel, (DryRunNode <> nil) and DryRunNode.AsBoolean);
        finally
          OpsRequest.Free;
        end;
      end
      else if PathRest = 'text' then
        Answer := FSessions.AddText(RequiredTextOf(RequestObject, 'session'),
          WholeNumberOf(FindRequestValue(RequestObject, 'version'), 'version', 0),
          RequiredTextOf(RequestObject, 'text'))
      else if PathRest = 'undo' then
        Answer := FSessions.Undo(RequiredTextOf(RequestObject, 'session'))
      else if PathRest = 'redo' then
        Answer := FSessions.Redo(RequiredTextOf(RequestObject, 'session'))
      else if PathRest = 'current' then
      begin
        if FindRequestValue(RequestObject, 'version') = nil then
          raise Refused(400, 'version_missing', 'The request has no "version".' +
            ' Send the number of the version to make current.');
        Answer := FSessions.SetCurrent(RequiredTextOf(RequestObject, 'session'),
          WholeNumberOf(FindRequestValue(RequestObject, 'version'), 'version', 0));
      end
      else if PathRest = 'version' then
      begin
        if FindRequestValue(RequestObject, 'version') = nil then
          raise Refused(400, 'version_missing', 'The request has no "version".' +
            ' Send the number of the version to rename or star.');
        NewLabel := TextOf(RequestObject, 'label', HasLabel);
        Node := FindRequestValue(RequestObject, 'starred');
        if (Node <> nil) and (Node.JSONType <> jtBoolean) then
          raise Refused(400, 'starred_invalid', Format('"starred" must be true' +
            ' or false, not %s.', [WebUIJSONTypeWords(Node)]));
        Answer := FSessions.UpdateVersion(RequiredTextOf(RequestObject, 'session'),
          WholeNumberOf(FindRequestValue(RequestObject, 'version'), 'version', 0),
          HasLabel, NewLabel, Node <> nil, (Node <> nil) and Node.AsBoolean);
      end
      else Answer := Render(RequestObject);
    except
      on E: ESynthStudioRefused do
      begin
        SendStudioRefusal(AResponse, E);
        exit;
      end;
    end;
  finally
    RequestObject.Free;
  end;
  SendJSONWithTime(AResponse, 200, 'result', Answer);
end;

end.
