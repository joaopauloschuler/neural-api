unit TestNeuralSynthAgent;
(*
Tests for neuralsynthagent ("Ask an agent" of the Synth studio without a model provider)
against tests/fixtures/synth/agent.json, made by tools/synth_agent_fixture.py from the Python
original (agent.py parse_reply, clean_explanations, clean_summary, diff_summary, prompt_text;
checks.py headline).
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Math, fpcunit, testregistry, fpjson,
  neuralsynthagent, SynthMeasures;

type
  TTestNeuralSynthAgent = class(TTestCase)
  published
    // parse_reply: the score block chosen, the n1: lines (first wins) and the summary.
    procedure TestReplies;
    // clean_explanations and clean_summary: folded, cut, or refused with the original's words.
    procedure TestExplanations;
    // diff_summary: difflib's unified diff (n=1, cut at 80 lines) and the changed lines.
    procedure TestDiffs;
    // checks.headline: names, values and levels.
    procedure TestHeadlines;
    // prompt_text of three hand-offs.
    procedure TestPrompts;
    procedure TestRequestedChange;
    procedure TestComposition;
    procedure TestPromptChecks;
    procedure TestLegacySilentCheck;
    // Untrusted replies: 1001 note lines refused, a 1 MiB run of backticks read at once,
    // and no diff of two large texts.
    procedure TestBounds;
  end;

implementation

function JSONOf(Item: TJSONData): string;
begin
  if Item = nil then Result := 'nil' else Result := Item.AsJSON;
end;

procedure TTestNeuralSynthAgent.TestReplies;
var
  Fixture, Case_, Expected: TJSONObject;
  Cases: TJSONArray;
  CasePos, IdPos: integer;
  Reply: TSynthAgentReply;
  Got: TJSONObject;
  Where: string;
begin
  Fixture := TJSONObject(SynthFixtureJson('agent.json'));
  try
    Cases := Fixture.Arrays['replies'];
    for CasePos := 0 to Cases.Count - 1 do
    begin
      Case_ := Cases.Objects[CasePos];
      Where := Format('reply %d', [CasePos]);
      Reply := SynthParseAgentReply(Case_.Get('text', ''));
      AssertEquals(Where + ' has a score', Case_.Find('score').JSONType = jtString, Reply.HasBlock);
      if Reply.HasBlock then AssertEquals(Where + ' score', Case_.Get('score', ''), Reply.Block);
      Expected := Case_.Objects['explanations'];
      Got := TJSONObject.Create;
      try
        for IdPos := 0 to High(Reply.NoteIds) do Got.Add(Reply.NoteIds[IdPos], Reply.Lines[IdPos]);
        AssertEquals(Where + ' explanations', Expected.AsJSON, Got.AsJSON);
      finally
        Got.Free;
      end;
      AssertEquals(Where + ' has a summary', Case_.Find('summary').JSONType = jtString, Reply.HasSummary);
      if Reply.HasSummary then AssertEquals(Where + ' summary', Case_.Get('summary', ''), Reply.Summary);
    end;
    AssertEquals('replies', 8, Cases.Count);
  finally
    Fixture.Free;
  end;
end;

procedure TTestNeuralSynthAgent.TestExplanations;
var
  Fixture, Case_, Given, Got: TJSONObject;
  Cases: TJSONArray;
  CasePos, IdPos: integer;
  Ids, Lines: TStringArray;
  Summary, Words: string;
  HasSummary: boolean;
begin
  Fixture := TJSONObject(SynthFixtureJson('agent.json'));
  try
    Cases := Fixture.Arrays['explanations'];
    for CasePos := 0 to Cases.Count - 1 do
    begin
      Case_ := Cases.Objects[CasePos];
      Given := Case_.Objects['given'];
      Ids := nil;
      Lines := nil;
      for IdPos := 0 to Given.Count - 1 do
      begin
        Ids := Concat(Ids, [Given.Names[IdPos]]);
        Lines := Concat(Lines, [Given.Items[IdPos].AsString]);
      end;
      if Case_.Find('error') <> nil then
      begin
        Words := '';
        try
          SynthAgentExplanationsJSON(Ids, Lines).Free;
        except
          on E: ESynthAgentRefused do Words := E.Message;
        end;
        // The port's sentence: capitalised, with a period.
        AssertEquals(Format('explanations %d refused', [CasePos]), Case_.Get('error', ''),
          LowerCase(Copy(Words, 1, 1)) + Copy(Words, 2, Length(Words) - 2));
      end
      else
      begin
        Got := SynthAgentExplanationsJSON(Ids, Lines);
        try
          AssertEquals(Format('explanations %d', [CasePos]), Case_.Objects['explanations'].AsJSON, Got.AsJSON);
        finally
          Got.Free;
        end;
      end;
      HasSummary := SynthCleanAgentSummary(Case_.Get('summary_given', ''),
        Case_.Find('summary_given').JSONType = jtString, Summary);
      AssertEquals(Format('summary %d given', [CasePos]), Case_.Find('summary').JSONType = jtString, HasSummary);
      if HasSummary then AssertEquals(Format('summary %d', [CasePos]), Case_.Get('summary', ''), Summary);
    end;
  finally
    Fixture.Free;
  end;
end;

procedure TTestNeuralSynthAgent.TestDiffs;
var
  Fixture, Case_, Got: TJSONObject;
  Cases: TJSONArray;
  CasePos: integer;
begin
  Fixture := TJSONObject(SynthFixtureJson('agent.json'));
  try
    Cases := Fixture.Arrays['diffs'];
    for CasePos := 0 to Cases.Count - 1 do
    begin
      Case_ := Cases.Objects[CasePos];
      Got := SynthAgentDiffJSON(Case_.Get('before', ''), Case_.Get('after', ''), 1, 2, Case_.Get('label', ''));
      try
        AssertEquals(Case_.Get('name', '') + ' diff', Case_.Objects['summary'].Get('diff', ''), Got.Get('diff', ''));
        AssertEquals(Case_.Get('name', ''), Case_.Objects['summary'].AsJSON, Got.AsJSON);
      finally
        Got.Free;
      end;
    end;
    AssertEquals('diffs', 5, Cases.Count);
  finally
    Fixture.Free;
  end;
end;

procedure TTestNeuralSynthAgent.TestHeadlines;
var
  Fixture, Case_: TJSONObject;
  Cases, Got, Wanted: TJSONArray;
  CasePos, ItemPos: integer;
begin
  Fixture := TJSONObject(SynthFixtureJson('agent.json'));
  try
    Cases := Fixture.Arrays['headlines'];
    for CasePos := 0 to Cases.Count - 1 do
    begin
      Case_ := Cases.Objects[CasePos];
      Wanted := Case_.Arrays['headline'];
      Got := SynthCheckHeadlineJSON(Case_.Objects['doc']);
      try
        AssertEquals(Format('headline %d items', [CasePos]), Wanted.Count, Got.Count);
        // The titles are words for the page; an agent reads name, value and level.
        for ItemPos := 0 to Wanted.Count - 1 do
        begin
          Wanted.Objects[ItemPos].Delete('title');
          Got.Objects[ItemPos].Delete('title');
          AssertEquals(Format('headline %d item %d', [CasePos, ItemPos]), JSONOf(Wanted.Objects[ItemPos]),
            JSONOf(Got.Objects[ItemPos]));
        end;
      finally
        Got.Free;
      end;
    end;
  finally
    Fixture.Free;
  end;
end;

procedure TTestNeuralSynthAgent.TestPrompts;
var
  Fixture: TJSONObject;
  Cases: TJSONArray;
  CasePos, LinePos: integer;
  Wanted, Got: TStringArray;
  Text: string;
begin
  Fixture := TJSONObject(SynthFixtureJson('agent.json'));
  try
    Cases := Fixture.Arrays['prompts'];
    for CasePos := 0 to Cases.Count - 1 do
    begin
      // Line by line, so that a failure names the line.
      Text := Cases.Objects[CasePos].Get('prompt', '');
      Wanted := Text.Split([#10]);
      Text := SynthAgentPromptText(Cases.Objects[CasePos].Objects['request']);
      Got := Text.Split([#10]);
      for LinePos := 0 to Min(High(Wanted), High(Got)) do
        AssertEquals(Format('prompt %d line %d', [CasePos, LinePos + 1]), Wanted[LinePos], Got[LinePos]);
      AssertEquals(Format('prompt %d lines', [CasePos]), Length(Wanted), Length(Got));
    end;
    AssertEquals('prompts', 3, Cases.Count);
  finally
    Fixture.Free;
  end;
end;

procedure TTestNeuralSynthAgent.TestRequestedChange;
const
  csChange = 'Soften the kick.'#10'Keep the tempo.';
  csFallback = 'Make one focused musical improvement.';
var
  Prompt, Original: string;

  function PromptFor(const Change, ExpectedChange: string): string;
  var
    Notes: TJSONArray;
    Request: TJSONObject;
  begin
    Notes := TJSONArray.Create;
    try
      Request := SynthAgentHandoffJSON('', '', 'session', 'song', 1, '{"tempo":120}', Notes, nil, nil, Change);
    finally
      Notes.Free;
    end;
    try
      if ExpectedChange = '' then AssertTrue('omit blank change', Request.Find('change') = nil)
      else AssertEquals('keep line break', ExpectedChange, Request.Get('change', ''));
      Result := SynthAgentPromptText(Request);
      AssertFalse('no report or placeholder', Pos('check', LowerCase(Result)) > 0);
      AssertFalse('no empty notes section', Pos('## Notes', Result) > 0);
      AssertFalse('no narration by default', Pos('narration', Result) > 0);
    finally
      Request.Free;
    end;
  end;

begin
  Original := PromptFor('', '');
  AssertTrue('musical fallback', Pos(csFallback, Original) > 0);
  AssertEquals('ignore whitespace', Original, PromptFor(#9#$E3#$80#$80#10, ''));
  Prompt := PromptFor('  ' + csChange + #10, csChange);
  AssertTrue('change comes first', (Pos(csChange, Prompt) > 0) and
    (Pos(csChange, Prompt) < Pos(csSynthAgentReplyFormat, Prompt)));
  AssertTrue('change priority', Pos('Give the requested change priority', Prompt) > 0);
  AssertFalse('no conflicting instruction', Pos(csFallback, Prompt) > 0);
  AssertTrue('score', Pos('{"tempo":120}', Prompt) > 0);
end;

procedure TTestNeuralSynthAgent.TestComposition;
const
  csDescription = 'A waltz with a lively coda';
var
  Notes: TJSONArray;
  Report, Request: TJSONObject;
  Prompt: string;
  ForNarration: boolean;
begin
  Notes := TJSONArray.Create;
  Report := TJSONObject.Create(['text', 'the file is silent', 'findings', TJSONArray.Create([
    TJSONObject.Create(['topic', 'silence', 'level', 'fix', 'text', 'the file is silent'])])]);
  try
    for ForNarration := false to true do
    begin
      Request := SynthAgentHandoffJSON('', '', 'session', 'song', 1, '{}', Notes, Report, nil,
        csDescription, true, ForNarration);
      try
        Prompt := SynthAgentPromptText(Request);
        AssertTrue('blank', Request.Get('blank', false));
        AssertTrue('compose', Pos('Compose an original, playable piece', Prompt) > 0);
        AssertTrue('description first', (Pos(csDescription, Prompt) > 0) and
          (Pos(csDescription, Prompt) < Pos('Compose', Prompt)));
        AssertTrue('playable', (Pos('add or replace tracks', Prompt) > 0) and (Pos('steps', Prompt) > 0));
        AssertFalse('no edit restriction', Pos('Keep everything else', Prompt) > 0);
        AssertTrue('same reply format', Pos(csSynthAgentReplyFormat, Prompt) > 0);
        AssertTrue('omit silent check', Request.Find('check') is TJSONNull);
        AssertFalse('omit check heading', Pos('check', Prompt) > 0);
        AssertEquals('narration option', ForNarration, Pos('narration', Prompt) > 0);
      finally
        Request.Free;
      end;
    end;
  finally
    Report.Free;
    Notes.Free;
  end;
end;

procedure TTestNeuralSynthAgent.TestPromptChecks;
var
  Report, Request: TJSONObject;
  Prompt: string;
  Notes: TJSONArray;

  procedure AssertMusicOnly;
  var
    Words: string;
  begin
    Prompt := SynthAgentPromptText(Request);
    Words := LowerCase(Prompt + Request.Objects['check'].AsJSON);
    AssertTrue('measurements', (Pos('bass 23 %', Prompt) > 0) and (Pos('highs -16 dB', Prompt) > 0));
    AssertTrue('loop finding', Pos('click at the seam', Prompt) > 0);
    AssertFalse('no voice or verdict', (Pos('voice', Words) > 0) or (Pos('narration', Words) > 0) or
      (Pos('verdict', Words) > 0) or (Pos('speech', Words) > 0));
    AssertFalse('no invented measurements', Pos('loudness', Words) > 0);
  end;

begin
  Notes := TJSONArray.Create;
  Report := TJSONObject.Create(['verdict', 'fine under narration', 'level', 'fix',
    'text', 'full report for narration', 'facts', TJSONObject.Create(['voice_share', 0.6,
      'bass_share', 0.23, 'highs_db', -16, 'lufs', TJSONNull.Create]),
    'findings', TJSONArray.Create([
      TJSONObject.Create(['topic', 'voice range', 'level', 'fix', 'text', 'too loud for speech']),
      TJSONObject.Create(['topic', 'highs', 'level', 'fix', 'text', 'tiring under a voice']),
      TJSONObject.Create(['topic', 'loop seam', 'level', 'fix', 'text', 'click at the seam'])])]);
  try
    Request := SynthAgentHandoffJSON('', '', 'session', 'song', 1, '{}', Notes, Report, nil);
    try
      AssertMusicOnly;
    finally
      Request.Free;
    end;
    Request := SynthAgentHandoffJSON('r1', 'created', 'session', 'song', 1, '{}', Notes, Report, nil,
      '', false, true);
    try
      Prompt := SynthAgentPromptText(Request);
      AssertTrue('full report', Pos('full report for narration', Prompt) > 0);
      AssertTrue('speech guidance', Pos('clear speech', Prompt) > 0);
      AssertEquals('verdict', 'fine under narration', Request.Objects['check'].Get('verdict', ''));
      Request.Delete('for_narration');
      Request.Delete('blank');
      AssertMusicOnly;
      AssertEquals('old request id', 'r1', Request.Get('id', ''));
    finally
      Request.Free;
    end;
  finally
    Report.Free;
    Notes.Free;
  end;
end;

procedure TTestNeuralSynthAgent.TestLegacySilentCheck;
var
  Request: TJSONObject;
  Prompt: string;
begin
  Request := TJSONObject.Create(['notes', TJSONArray.Create, 'check', TJSONObject.Create([
    'headline', TJSONArray.Create([TJSONObject.Create(['name', 'loudness', 'value', '0.0 LUFS'])]),
    'findings', TJSONArray.Create([TJSONObject.Create(['topic', 'silence', 'level', 'fix',
      'text', 'the piece is silent: no track sounds'])])])]);
  try
    Prompt := SynthAgentPromptText(Request);
    AssertTrue('keep silence finding', Pos('the piece is silent', Prompt) > 0);
    AssertFalse('no invented loudness', Pos('LUFS', Prompt) > 0);
    AssertEquals('no measurements', 0, Request.Objects['check'].Arrays['headline'].Count);
  finally
    Request.Free;
  end;
end;

procedure TTestNeuralSynthAgent.TestBounds;
var
  Text, Words: string;
  LinePos: integer;
  Reply: TSynthAgentReply;
  Started: QWord;
  Diff: TJSONObject;
begin
  Text := '';
  for LinePos := 1 to 1001 do Text := Text + Format('n%d: line %d'#10, [LinePos, LinePos]);
  Words := '';
  try
    SynthParseAgentReply(Text);
  except
    on E: ESynthAgentRefused do Words := E.Code;
  end;
  AssertEquals('1001 note lines', 'explanations_invalid', Words);
  Text := '';
  for LinePos := 1 to 1000 do Text := Text + Format('n%d: line %d'#10, [LinePos, LinePos]);
  Reply := SynthParseAgentReply(Text);
  AssertEquals('1000 note lines', 1000, Length(Reply.NoteIds));
  Text := StringOfChar('`', 1024 * 1024);
  Started := GetTickCount64;
  Reply := SynthParseAgentReply(Text);
  AssertFalse('backticks: no block', Reply.HasBlock);
  AssertTrue(Format('backticks read in %d ms', [GetTickCount64 - Started]), GetTickCount64 - Started < 200);
  Text := '';
  for LinePos := 1 to 3000 do Text := Text + Format('line %d'#10, [LinePos]);
  Started := GetTickCount64;
  Diff := SynthAgentDiffJSON(Text, Text + 'one more'#10, 1, 2, 'big');
  try
    AssertEquals('too large', '(the diff is too large to show: 3000 lines before, 3001 after)',
      Diff.Get('diff', ''));
    AssertTrue('changed_lines null', Diff.Find('changed_lines').JSONType = jtNull);
    AssertTrue(Format('no diff in %d ms', [GetTickCount64 - Started]), GetTickCount64 - Started < 200);
  finally
    Diff.Free;
  end;
end;

initialization
  RegisterTest(TTestNeuralSynthAgent);
end.
