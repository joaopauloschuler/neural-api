unit ncselftest;

(*
ncselftest: NeuralCoder --selftest. Needs no model and no network.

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

{$mode objfpc}{$H+}

interface

// Prints each failed check and a summary; true when every check passed.
function RunSelfTest(): boolean;

implementation

uses
  Classes, SysUtils, StrUtils, neuralchat, nctags, ncbackend, nccommand, ncprompt,
  ncfiles, ncapproval, ncagent, nclocalbackend;

type
  // Answers with a script of replies, streamed in pieces of three characters.
  // Coded by Claude (AI).
  TNCScriptedBackend = class(TNCBackend)
  private
    FReplies: array of string;
    FStopReasonWithoutStop: TNCStopReason;
    FReplyCount: integer;
  public
    constructor Create(const Replies: array of string;
      StopReasonWithoutStop: TNCStopReason = nsrEndOfReply);
    // The replies in turn; the last one repeats.
    function Generate(const Messages: TNCMessages;
      const StopStrings: array of string;
      OnText: TNCTextEvent): TNCReply; override;
    property ReplyCount: integer read FReplyCount;
  end;

  // Coded by Claude (AI).
  TNCTextCollector = class(TObject)
  private
    FText: string;
  public
    procedure Add(const S: string);
    property Text: string read FText;
  end;

  // Answers with a script of keys; no key can be read after the last one.
  // Coded by Claude (AI).
  TNCScriptedApproval = class(TNCApproval)
  private
    FKeys: string;
  protected
    function ReadKey(out Key: string): boolean; override;
  public
    property Keys: string read FKeys write FKeys;
  end;

var
  PassedCount, FailedCount: integer;

procedure Check(Condition: boolean; const Name: string);
begin
  if Condition then Inc(PassedCount)
  else
  begin
    Inc(FailedCount);
    WriteLn('FAILED: ', Name);
  end;
end;

{ TNCScriptedBackend }

constructor TNCScriptedBackend.Create(const Replies: array of string;
  StopReasonWithoutStop: TNCStopReason);
var
  ReplyPos: integer;
begin
  inherited Create();
  SetLength(FReplies, Length(Replies));
  for ReplyPos := 0 to High(Replies) do FReplies[ReplyPos] := Replies[ReplyPos];
  FStopReasonWithoutStop := StopReasonWithoutStop;
end;

function TNCScriptedBackend.Generate(const Messages: TNCMessages;
  const StopStrings: array of string; OnText: TNCTextEvent): TNCReply;
const
  csChunkLength = 3;
var
  Scanner: TNCStopScanner;
  Script: string;
  CharPos: integer;
begin
  if FReplyCount < Length(FReplies) then Script := FReplies[FReplyCount]
  else Script := FReplies[High(FReplies)];
  Inc(FReplyCount);
  Scanner := TNCStopScanner.Create(StopStrings, OnText);
  try
    CharPos := 1;
    while (CharPos <= Length(Script)) and not Scanner.Stopped do
    begin
      Scanner.Add(Copy(Script, CharPos, csChunkLength));
      Inc(CharPos, csChunkLength);
    end;
    Result.Text := Scanner.Text;
    if Scanner.Stopped then Result.StopReason := nsrStopString
    else Result.StopReason := FStopReasonWithoutStop;
  finally
    Scanner.Free;
  end;
end;

{ TNCTextCollector }

procedure TNCTextCollector.Add(const S: string);
begin
  FText := FText + S;
end;

{ TNCScriptedApproval }

function TNCScriptedApproval.ReadKey(out Key: string): boolean;
begin
  Key := Copy(FKeys, 1, 1);
  Delete(FKeys, 1, 1);
  Result := Key <> '';
end;

procedure CheckReply(const Reply: string; CutAtTokenLimit: boolean;
  Kind: TNCReplyKind; const Body, Name: string);
var
  ParsedReply: TNCParsedReply;
begin
  ParsedReply := ParseReply(Reply, CutAtTokenLimit);
  Check((ParsedReply.Kind = Kind) and (ParsedReply.Body = Body), Name);
end;

procedure TestTagParser();
begin
  CheckReply('I will look.'#10'<runcode>'#10'ls -l'#10'</runcode> done', false,
    nrkRunCode, 'ls -l', 'commands with text around the tags');
  CheckReply('Done. <final_answer>It is 42.</final_answer>', false,
    nrkFinalAnswer, 'It is 42.', 'final answer');
  CheckReply('<runcode>ls', false, nrkRunCode, 'ls',
    'unclosed <runcode> cut at a stop string');
  CheckReply('<runcode>rm -r a', true, nrkCutRunCode, 'rm -r a',
    'unclosed <runcode> cut at the token limit is not to be run');
  CheckReply('<runcode>echo "</final_answer>', false, nrkCutRunCode,
    'echo "</final_answer>', '<runcode> stopped at the other closing tag');
  CheckReply('<final_answer>Half an ans', true, nrkFinalAnswer, 'Half an ans',
    'unclosed final answer');
  CheckReply('<runcode>ls</runcode><final_answer>ok</final_answer>', false,
    nrkRunCode, 'ls', 'both tags: <runcode> first');
  CheckReply('<final_answer>use <runcode>ls</runcode></final_answer>', false,
    nrkFinalAnswer, 'use <runcode>ls</runcode>', 'both tags: answer first');
  CheckReply('Hello.', false, nrkNoTag, '', 'no tag');
  CheckReply('<runcode> </runcode>', false, nrkNoTag, '', 'empty commands');
  CheckReply('With `<runcode>` I run: <runcode>pwd</runcode>', false, nrkRunCode,
    'pwd', 'tag quoted in backticks');
  CheckReply('<think>maybe <runcode>rm x</runcode></think><runcode>ls</runcode>',
    false, nrkRunCode, 'ls', 'tags inside the reasoning are ignored');
  CheckReply('<think>maybe <runcode>rm x</runcode>', true, nrkNoTag, '',
    'reasoning without an end');
end;

// Files as 'kind|name|content|closed;' for each file tag.
procedure CheckFiles(const Reply, Files: string; Kind: TNCReplyKind;
  const Body, Name: string);
var
  ParsedReply: TNCParsedReply;
  FilePos: integer;
  Found: string;
begin
  ParsedReply := ParseReply(Reply, false);
  Found := '';
  for FilePos := 0 to High(ParsedReply.Files) do
    with ParsedReply.Files[FilePos] do
      Found := Found + csTagNames[ParsedReply.Files[FilePos].Kind] + '|' +
        FileName + '|' + Content + '|' + IfThen(HasClosingTag, 'closed', 'cut') + ';';
  Check((Found = Files) and (ParsedReply.Kind = Kind) and
    (ParsedReply.Body = Body), Name);
end;

procedure TestFileTagParser();
begin
  CheckFiles('<appendtofile filename="b">2'#10'</appendtofile> and' +
    ' <savetofile filename=''a "x" b''>'#10'1</savetofile>'#10 +
    '<SaveToFile  FileName = "c" ></SAVETOFILE><runcode>ls</runcode>',
    'appendtofile|b|2'#10'|closed;savetofile|a "x" b|'#10'1|closed;' +
    'savetofile|c||closed;', nrkRunCode, 'ls', 'several file tags');
  CheckFiles('<savetofile filename="a">if (a<b) {} <b>x</b> <runcode>rm</runcode>' +
    '<final_answer>no</final_answer><appendtofile filename="b">2</appendtofile>' +
    '</savetofile><final_answer>ok</final_answer>',
    'savetofile|a|if (a<b) {} <b>x</b> <runcode>rm</runcode>' +
    '<final_answer>no</final_answer><appendtofile filename="b">2</appendtofile>' +
    '|closed;', nrkFinalAnswer, 'ok', 'tags inside a file are text');
  CheckFiles('<savetofile filename="a">1</savetofile><savetofile filename="b">2' +
    '<runcode>rm</runcode>', 'savetofile|a|1|closed;savetofile|b|2<runcode>rm' +
    '</runcode>|cut;', nrkNoTag, '', 'nothing is read after an unclosed file tag');
  CheckFiles('<runcode>echo "<savetofile filename=''a''>1</savetofile>"</runcode>',
    '', nrkRunCode, 'echo "<savetofile filename=''a''>1</savetofile>"',
    'file tag inside the commands is text');
  CheckFiles('<think><savetofile filename="a">1</savetofile></think><runcode>ls' +
    '</runcode>', '', nrkRunCode, 'ls', 'file tag inside the reasoning');
  CheckFiles('I use <savetofile>, <savetofile></savetofile> and' +
    ' `<savetofile filename="x">`: <savetofile filename="a">1</savetofile>',
    'savetofile|a|1|closed;', nrkNoTag, '', 'tag names in a sentence');
  CheckFiles('<savetofile>1</savetofile><savetofile filename=a>2</savetofile>' +
    '<savetofile filename="a'#10'b">3</savetofile><savetofile filename="a>4' +
    '</savetofile>', 'savetofile||1|closed;savetofile||2|closed;' +
    'savetofile||3|closed;savetofile||4|closed;', nrkNoTag, '',
    'file tags without a valid filename');
  CheckFiles('Now:'#10' <savetofile><runcode>rm</runcode>', 'savetofile||' +
    '<runcode>rm</runcode>|cut;', nrkNoTag, '', 'file without a filename is no mention');
end;

procedure TestStopScanner();
const
  csFileReply = '<savetofile filename="a>b">x</runcode></final_answer>' +
    '</savetofile>b<appendtofile filename=''c''></runcode></appendtofile>' +
    '<runcode><savetofile filename="d">ls</runcode>';
  csMentionReply = 'With <savetofile> or `<savetofile filename="x">`:' +
    '<runcode>ls</runcode>';
  csNamelessReply = 'Now:'#10'<savetofile><runcode>rm</runcode></savetofile>' +
    '<runcode>ls</runcode>';
var
  Backend: TNCScriptedBackend;
  Streamed: TNCTextCollector;
  Reply: TNCReply;
begin
  Backend := TNCScriptedBackend.Create([
    'a<runcode>ls</runcode>more</final_answer>',
    '<think>a</runcode></think>b</runcode>c', csFileReply + 'more',
    csMentionReply + 'more', '<savetofile filename="a">x</runcode> y',
    csNamelessReply + 'more']);
  Streamed := TNCTextCollector.Create();
  try
    Reply := Backend.Generate(nil, [csRunCodeClose, csFinalAnswerClose],
      @Streamed.Add);
    Check((Reply.Text = 'a<runcode>ls</runcode>') and
      (Reply.StopReason = nsrStopString), 'reply cut after the stop string');
    Check(Streamed.Text = Reply.Text, 'streamed text equals the cut reply');
    Reply := Backend.Generate(nil, [csRunCodeClose], nil);
    Check(Reply.Text = '<think>a</runcode></think>b</runcode>',
      'no stop inside the reasoning');
    Reply := Backend.Generate(nil, [csRunCodeClose, csFinalAnswerClose], nil);
    Check(Reply.Text = csFileReply, 'no stop inside the file tags');
    Reply := Backend.Generate(nil, [csRunCodeClose, csFinalAnswerClose], nil);
    Check(Reply.Text = csMentionReply, 'file tag names do not prevent the stop');
    Reply := Backend.Generate(nil, [csRunCodeClose, csFinalAnswerClose], nil);
    Check((Reply.Text = '<savetofile filename="a">x</runcode> y') and
      (Reply.StopReason = nsrEndOfReply), 'no stop inside an unclosed file tag');
    Reply := Backend.Generate(nil, [csRunCodeClose, csFinalAnswerClose], nil);
    Check(Reply.Text = csNamelessReply, 'no stop inside a file without a filename');
  finally
    Streamed.Free;
    Backend.Free;
  end;
end;

procedure TestOutputCut();
var
  OutputCut: TNCOutputCut;
  LineCnt: integer;
begin
  Check(CutHeadAndTail('0123456789', 10) = '0123456789', 'output at the limit');
  Check(CutHeadAndTail('0123456789abcdef', 10) = '01234' + LineEnding +
    '... [6 bytes of output left out here] ...' + LineEnding + 'bcdef',
    'output cut to head and tail');
  // Two-byte characters: the cut falls inside one on both sides.
  Check(CutHeadAndTail('a'#$C3#$A9#$C3#$A9#$C3#$A9'bc', 4) = 'a' + LineEnding +
    '... [6 bytes of output left out here] ...' + LineEnding + 'bc',
    'cut keeps UTF-8 characters whole');
  OutputCut := TNCOutputCut.Create(20);
  try
    for LineCnt := 100 to 999 do OutputCut.Add(IntToStr(LineCnt) + ' ');
    Check(AnsiStartsStr('100 101 10' + LineEnding, OutputCut.Text()) and
      AnsiEndsStr(LineEnding + '7 998 999 ', OutputCut.Text()) and
      (Pos('[3580 bytes', OutputCut.Text()) > 0), 'output cut over many chunks');
  finally
    OutputCut.Free;
  end;
end;

procedure TestCommandRunner();
var
  CommandResult: TNCCommandResult;
  StartTime: QWord;
begin
  CommandResult := RunShellCommands('echo hello', 10, 1000);
  Check((CommandResult.Output = 'hello' + LineEnding) and
    (CommandResult.ExitCode = 0) and not CommandResult.TimedOut, 'echo');
  {$IFDEF UNIX}
  CommandResult := RunShellCommands('echo out; echo err >&2'#10'exit 3', 10, 1000);
  Check((CommandResult.Output = 'out'#10'err'#10) and
    (CommandResult.ExitCode = 3), 'merged stderr and a non-zero exit code');
  Check(RunShellCommands('kill -9 $$', 10, 1000).ExitCode = 137,
    'exit code of a killed shell');
  Check(RunShellCommands('cat', 10, 1000).ExitCode = 0, 'stdin is empty');
  CommandResult := RunShellCommands('seq 100000', 10, 100);
  Check(AnsiStartsStr('1'#10'2'#10, CommandResult.Output) and
    AnsiEndsStr('100000'#10, CommandResult.Output) and
    (Length(CommandResult.Output) < 200), 'long output');
  StartTime := GetTickCount64();
  // The second sleep is a child of the shell: it has to be killed as well.
  CommandResult := RunShellCommands('echo a; (sleep 5.4321; true); echo b', 1, 1000);
  Check(CommandResult.TimedOut and (CommandResult.Output = 'a'#10) and
    (GetTickCount64() - StartTime < 4000), 'time limit');
  Check(RunShellCommands('ps ax | grep "[s]leep 5.4321"', 10, 1000).Output = '',
    'time limit kills the children of the shell');
  StartTime := GetTickCount64();
  CommandResult := RunShellCommands('sleep 3 & echo c', 10, 1000);
  Check((CommandResult.Output = 'c'#10) and
    (GetTickCount64() - StartTime < 2000), 'background process is not waited for');
  StartTime := GetTickCount64();
  CommandResult := RunShellCommands('yes & echo c', 10, 1000);
  Check(not CommandResult.TimedOut and (GetTickCount64() - StartTime < 5000),
    'background process that never stops writing');
  {$ENDIF}
end;

procedure TestTemplateMessages();
var
  Messages: TNCMessages;
  ChatMessages: TChatMessages;
  ChatFormat: TNeuralChatFormat;
begin
  SetLength(Messages, 4);
  Messages[0] := NCMessage(nrSystem, 'the rules');
  Messages[1] := NCMessage(nrUser, 'the task');
  Messages[2] := NCMessage(nrAssistant,
    '<think>'#10'hm</think><runcode>ls</runcode>');
  Messages[3] := NCMessage(nrUser, 'the logs');
  for ChatFormat in [cfGemma, cfMistral] do
  begin
    // ApplyChatTemplate raises when the format refuses the roles.
    ChatMessages := MessagesForTemplate(ChatFormat, Messages);
    Check((Length(ChatMessages) = 3) and (Pos('the rules' + LineEnding +
      LineEnding + 'the task', ApplyChatTemplate(ChatFormat, ChatMessages)) > 0),
      'system prompt in a format without a system role');
  end;
  ChatMessages := MessagesForTemplate(cfChatML, Messages);
  Check((Length(ChatMessages) = 4) and (ChatMessages[0].Role = 'system') and
    (ChatMessages[2].Role = 'assistant') and
    (ChatMessages[2].Content = Messages[2].Content), 'messages kept as they are');
  ChatMessages := MessagesForTemplate(cfQwen3_8, Messages);
  Check(ChatMessages[2].Content = '<runcode>ls</runcode>',
    'reasoning is not sent back in the content');
  Messages[2].Content := '<think>'#10'hm';
  ChatMessages := MessagesForTemplate(cfQwen3_5, Messages);
  Check(ChatMessages[2].Content = '', 'reasoning without an end is not sent back');
end;

// Runs one turn over the scripted Replies, and a second one with a NextTask.
// The backend of the returned loop is freed: only its results are to be read.
function RunScriptedTurn(const Replies: array of string; AutoApprove: boolean;
  out TurnResult: TNCTurnResult; out Printed: string;
  StopReasonWithoutStop: TNCStopReason = nsrEndOfReply;
  const Keys: string = ''; const NextTask: string = ''): TNCAgentLoop;
var
  Approval: TNCScriptedApproval;
  Backend: TNCScriptedBackend;
  Collector: TNCTextCollector;
begin
  Backend := TNCScriptedBackend.Create(Replies, StopReasonWithoutStop);
  Collector := TNCTextCollector.Create();
  Approval := TNCScriptedApproval.Create(@Collector.Add, false);
  try
    Approval.AutoApprove := AutoApprove;
    Approval.Keys := Keys;
    Result := TNCAgentLoop.Create(Backend, Approval, NCSystemPrompt(''),
      @Collector.Add);
    Result.MaxSteps := 4;
    TurnResult := Result.RunTurn('the task');
    if NextTask <> '' then TurnResult := Result.RunTurn(NextTask);
    Printed := Collector.Text;
  finally
    Approval.Free;
    Collector.Free;
    Backend.Free;
  end;
end;

procedure TestAutoApproveOrder();
var
  Warning: string;

  procedure CheckResolved(CommandLineValue: TNCSwitch; const EnvironmentValue: string;
    Expected, IsWarned: boolean);
  begin
    Check((ResolveAutoApprove(CommandLineValue, EnvironmentValue, Warning) =
      Expected) and ((Warning <> '') = IsWarned), 'auto-approve from ' +
      IntToStr(Ord(CommandLineValue)) + ' and "' + EnvironmentValue + '"');
  end;

begin
  CheckResolved(nswOff, 'on', false, false);
  CheckResolved(nswOn, 'off', true, false);
  CheckResolved(nswOn, 'maybe', true, false);
  CheckResolved(nswUnset, ' YES ', true, false);
  CheckResolved(nswUnset, '1', true, false);
  CheckResolved(nswUnset, 'true', true, false);
  CheckResolved(nswUnset, 'on', true, false);
  CheckResolved(nswUnset, 'off', false, false);
  CheckResolved(nswUnset, '0', false, false);
  CheckResolved(nswUnset, 'False', false, false);
  CheckResolved(nswUnset, 'no', false, false);
  CheckResolved(nswUnset, '', false, false);
  CheckResolved(nswUnset, 'maybe', false, true);
end;

procedure TestApprovalTexts();
var
  HiddenNotice: string;
begin
  Check((ApprovalPreview('1'#10'2'#10'3'#10'4'#10'5', false, HiddenNotice) =
    '1'#10'2'#10'3'#10'4'#10'5') and (HiddenNotice = ''), 'five lines are not cut');
  Check((ApprovalPreview('1'#10'2'#10'3'#10'4'#10'5'#10'six'#10'7', false,
    HiddenNotice) = '1'#10'2'#10'3'#10'4'#10'5') and (HiddenNotice =
    '... (hidden: 5 characters, 2 more lines, press ''f'' to see full content)'),
    'preview cut after five lines');
  Check((ApprovalPreview(StringOfChar('a', 5001), false, HiddenNotice) =
    StringOfChar('a', 4000)) and (HiddenNotice = '... (the line above is cut' +
    ' here; hidden: 1,001 characters, 0 more lines, press ''f'' to see full' +
    ' content)'), 'preview cut inside a long line');
  Check(ApprovalPreview(StringOfChar('a', 3998) + #27'b', false, HiddenNotice) =
    StringOfChar('a', 3998), 'preview does not split an escape');
  Check(MarkControlCharacters('a'#9'b'#10'é'#27'[2J'#13'c'#13#10, false) =
    'a'#9'b'#10'é\x1b[2J\x0d' + LineEnding + 'c\x0d'#10, 'control characters');
  Check(MarkControlCharacters('a'#27#7'b', true) = 'a'#27'[7m\x1b\x07'#27'[27mb',
    'control characters in reverse video');
  // Right-to-left override, C1 control, bytes that are not UTF-8, tag space.
  Check(MarkControlCharacters(#$E2#$80#$AE#$C2#$9B#$9B#$E2#$9B'x'#$F3#$A0#$80#$A0,
    false) = '\u202e\x9b\x9b\xe2\x9bx\U000e0020',
    'format characters and invalid bytes');
  Check(ControlCharacterCount('a'#10#27#$E2#$80#$AE'é') = 2, 'control character count');
end;

procedure TestKeySource();
begin
  Check(ChooseKeySource(true, true, true) = nksStdin, 'key from stdin');
  Check(ChooseKeySource(true, false, false) = nksStdin,
    'key from stdin with the output in a file');
  Check(ChooseKeySource(false, true, true) = nksTerminal, 'key from /dev/tty');
  Check(ChooseKeySource(false, true, false) = nksNone, 'no /dev/tty');
  Check(ChooseKeySource(false, false, true) = nksNone, 'question would not be seen');
end;

// Asks once, answered with Keys; every key has to be used.
procedure CheckQuestion(const Keys, Content, WriteTarget: string;
  Expected: boolean; const PrintedPart, Name: string);
var
  Approval: TNCScriptedApproval;
  Collector: TNCTextCollector;
begin
  Collector := TNCTextCollector.Create();
  Approval := TNCScriptedApproval.Create(@Collector.Add, false);
  try
    Approval.Keys := Keys;
    Check((Approval.Approved('runcode', Content, WriteTarget) = Expected) and
      (Approval.Keys = '') and (Pos(PrintedPart, Collector.Text) > 0) and
      (Pos(#27, Collector.Text) = 0), Name);
  finally
    Approval.Free;
    Collector.Free;
  end;
end;

procedure TestApprovalQuestion();
const
  csLongContent = '1'#10'2'#10'3'#10'4'#10'5'#10'line six'#27'[2J';
begin
  CheckQuestion('y', 'ls', '', true, 'Approval required: RUNCODE', 'key y');
  CheckQuestion('n', 'ls', '', false, 'Approve? (y)es / (n)o: n', 'key n');
  CheckQuestion('fy', csLongContent, '', true, 'line six\x1b[2J',
    'key f shows the full content marked, then y');
  CheckQuestion('xn', csLongContent, '', false, 'Please press y, n, or f',
    'unknown key, then n');
  CheckQuestion('fn', 'ls', '', false, 'Please press y or n', 'no f without a cut');
  CheckQuestion(csCtrlC, 'ls', '', false, 'Approve?', 'Ctrl-C');
  CheckQuestion('', 'ls', '', false, csNoTerminalAdvice, 'no key can be read');
  CheckQuestion(#27'n', 'ls '#27'[2J', '', false,
    'holds 1 real control or format character,', 'control characters are marked');
  CheckQuestion('y', 'text', '/tmp/a    b'#10'c', true,
    'Write target: /tmp/a[4 whitespace characters]b\x0ac', 'target path line');
end;

// Text marked after it arrived in pieces of ChunkLength bytes.
function MarkedInChunks(const Text: string; ChunkLength: integer;
  UseStyles: boolean = false): string;
var
  Collector: TNCTextCollector;
  Marker: TNCTextMarker;
  CharPos: integer;
begin
  Collector := TNCTextCollector.Create();
  Marker := TNCTextMarker.Create(@Collector.Add, UseStyles);
  try
    CharPos := 1;
    while CharPos <= Length(Text) do
    begin
      Marker.Add(Copy(Text, CharPos, ChunkLength));
      Inc(CharPos, ChunkLength);
    end;
    Marker.Finish();
    Result := Collector.Text;
  finally
    Marker.Free;
    Collector.Free;
  end;
end;

procedure TestTextMarker();
const
  // Two, three and four byte characters, then a C1 control character.
  csCharacters = 'é€'#$F0#$9F#$98#$80;
var
  ChunkLength: integer;
  Name: string;
begin
  for ChunkLength := 1 to 8 do
  begin
    Name := ' in pieces of ' + IntToStr(ChunkLength);
    Check(MarkedInChunks('ab'#27'[2Jc', ChunkLength) = 'ab\x1b[2Jc',
      'escape sequence' + Name);
    Check(MarkedInChunks(csCharacters + #$C2#$9B'2J', ChunkLength) =
      csCharacters + '\x9b2J', 'UTF-8 characters' + Name);
    Check(MarkedInChunks('a'#9'b'#10'c'#13#10#13#10'd', ChunkLength) =
      'a'#9'b'#10'c'#10#10'd', 'tab and line breaks' + Name);
    Check(MarkedInChunks('a'#13'b'#13, ChunkLength) = 'a\x0d' + LineEnding +
      'b\x0d', 'CR without LF' + Name);
    Check(MarkedInChunks('a'#$E2#$82'b'#$F0#$9F, ChunkLength) =
      'a\xe2\x82b\xf0\x9f', 'incomplete UTF-8' + Name);
  end;
  Check(MarkedInChunks('a'#27'c', 2, true) = 'a'#27'[7m\x1b'#27'[27mc',
    'marks in reverse video');
  Check(ModelTextIsMarked(true, true) and ModelTextIsMarked(true, false) and
    ModelTextIsMarked(false, false), 'marked on a terminal or when asking');
  Check(not ModelTextIsMarked(false, true), 'a script gets the bytes');
end;

// The conversation keeps the bytes that the terminal shows marked.
procedure TestMarkedConversation();
const
  csReply = 'é'#27'[2J'#13#10'<runcode>printf ''\033[2Jx''</runcode>';
var
  Backend: TNCScriptedBackend;
  Approval: TNCScriptedApproval;
  AgentLoop: TNCAgentLoop;
  Collector: TNCTextCollector;
  Marker: TNCTextMarker;
begin
  Backend := TNCScriptedBackend.Create([csReply,
    '<final_answer>a'#27'c</final_answer>']);
  Collector := TNCTextCollector.Create();
  Marker := TNCTextMarker.Create(@Collector.Add, false);
  Approval := TNCScriptedApproval.Create(@Collector.Add, false);
  AgentLoop := TNCAgentLoop.Create(Backend, Approval, '', @Marker.Add);
  try
    Approval.AutoApprove := true;
    Check((AgentLoop.RunTurn('the task') = ntrAnswered) and
      (AgentLoop.FinalAnswer = 'a'#27'c') and
      (AgentLoop.Messages[2].Content = csReply), 'conversation keeps the reply');
    {$IFDEF UNIX}
    Check(AgentLoop.Messages[3].Content = 'Execution logs:'#10#27'[2Jx'#10 +
      'Exit code: 0', 'conversation keeps the command output');
    {$ENDIF}
    Check((Pos(#27, Collector.Text) = 0) and
      (Pos('é\x1b[2J'#10'<runcode>', Collector.Text) = 1) and
      (Pos('Execution logs:'#10'\x1b[2Jx'#10, Collector.Text) > 0),
      'reply and command output are shown marked');
  finally
    AgentLoop.Free;
    Approval.Free;
    Marker.Free;
    Collector.Free;
    Backend.Free;
  end;
end;

procedure TestAgentLoop();
var
  AgentLoop: TNCAgentLoop;
  TurnResult: TNCTurnResult;
  Printed: string;
begin
  AgentLoop := RunScriptedTurn(['Let me think.', 'I look.<runcode>echo $((6*7))',
    '<final_answer>It is 42.</final_answer> ignored'], true, TurnResult, Printed);
  Check((TurnResult = ntrAnswered) and (AgentLoop.FinalAnswer = 'It is 42.'),
    'loop reaches the final answer');
  Check(Length(AgentLoop.Messages) = 7, 'message count of the conversation');
  if Length(AgentLoop.Messages) = 7 then
  begin
    Check((AgentLoop.Messages[0].Role = nrSystem) and
      (AgentLoop.Messages[1].Role = nrUser) and
      (AgentLoop.Messages[1].Content = 'the task'), 'system prompt, then task');
    Check((AgentLoop.Messages[3].Role = nrUser) and
      (AgentLoop.Messages[3].Content = csNoTagReminder), 'reminder without a tag');
    Check(AgentLoop.Messages[4].Content =
      'I look.<runcode>echo $((6*7))</runcode>', 'missing closing tag is added');
    Check((AgentLoop.Messages[5].Role = nrUser) and
      (AgentLoop.Messages[5].Content = 'Execution logs:' + LineEnding + '42' +
      LineEnding + 'Exit code: 0'), 'command output goes back to the model');
  end;
  Check((Pos('Let me think.', Printed) > 0) and (Pos('Exit code: 0', Printed) > 0)
    and (Pos('Auto-approved: runcode', Printed) > 0) and
    (Pos('ignored', Printed) = 0), 'replies and output are shown');
  AgentLoop.Free;

  AgentLoop := RunScriptedTurn(['<runcode>true</runcode>'], true, TurnResult,
    Printed);
  Check((TurnResult = ntrStepLimit) and (Length(AgentLoop.Messages) = 10),
    'step limit');
  Check(Pos(csNoOutputMessage, AgentLoop.Messages[3].Content) = 1,
    'commands without output');
  AgentLoop.Free;

  AgentLoop := RunScriptedTurn(['<runcode>echo ran</runcode>'], false, TurnResult,
    Printed);
  Check((TurnResult = ntrNotApproved) and (Length(AgentLoop.Messages) = 3) and
    (Pos('--auto-approve on', Printed) > 0), 'nothing runs without approval');
  AgentLoop.Free;

  AgentLoop := RunScriptedTurn(['<runcode>echo $((6*7))</runcode>'], false,
    TurnResult, Printed, nsrEndOfReply, 'yn');
  Check((TurnResult = ntrNotApproved) and (Length(AgentLoop.Messages) = 5) and
    (Pos('42', AgentLoop.Messages[3].Content) > 0),
    'approved commands run, a rejection ends the turn');
  AgentLoop.Free;

  AgentLoop := RunScriptedTurn(['<runcode>echo ran', 'long text',
    '<final_answer>ok</final_answer>'], true, TurnResult, Printed, nsrTokenLimit);
  Check((TurnResult = ntrAnswered) and (Length(AgentLoop.Messages) = 7) and
    (AgentLoop.Messages[3].Content = csCutCommandsMessage) and
    (AgentLoop.Messages[5].Content = csCutReplyMessage),
    'replies cut at the token limit');
  AgentLoop.Free;

  AgentLoop := RunScriptedTurn([''], true, TurnResult, Printed, nsrContextFull);
  Check(TurnResult = ntrContextFull, 'full context ends the turn');
  AgentLoop.Free;
end;

function FileText(const FileName: string): string;
var
  Source: TStringStream;
  SourceFile: TFileStream;
begin
  if not FileExists(FileName) then exit('(no file)');
  Source := TStringStream.Create('');
  SourceFile := TFileStream.Create(FileName, fmOpenRead);
  try
    Source.CopyFrom(SourceFile, 0);
    Result := Source.DataString;
  finally
    SourceFile.Free;
    Source.Free;
  end;
end;

procedure DeleteFolder(const Folder: string);
var
  Found: TSearchRec;
begin
  if FindFirst(Folder + '*', faAnyFile or faSymLink, Found) = 0 then
  repeat
    if (Found.Name = '.') or (Found.Name = '..') then continue;
    if (Found.Attr and (faDirectory or faSymLink)) = faDirectory then
      DeleteFolder(Folder + Found.Name + PathDelim)
    else DeleteFile(Folder + Found.Name);
  until FindNext(Found) <> 0;
  FindClose(Found);
  RemoveDir(Folder);
end;

// Folder is empty, resolved and ends with a path delimiter.
procedure TestFileTags(const Folder: string);
var
  AgentLoop: TNCAgentLoop;
  TurnResult: TNCTurnResult;
  Printed: string;

  function SaveTag(const Name, Content: string): string;
  begin
    Result := '<savetofile filename="' + Folder + Name + '">' + Content +
      '</savetofile>';
  end;

  function AppendTag(const Name, Content: string): string;
  begin
    Result := '<appendtofile filename="' + Folder + Name + '">' + Content +
      '</appendtofile>';
  end;

begin
  Check(ResolveWriteTarget('a/./b/../c') = IncludeTrailingPathDelimiter(
    GetCurrentDir()) + 'a' + PathDelim + 'c', 'relative path');
  AgentLoop := RunScriptedTurn([AppendTag('new/a.txt', '2'#10) +
    SaveTag('new/a.txt', '1'#10) + '<runcode>echo 3 >> "' + Folder +
    'new/a.txt"; echo ran</runcode>', AppendTag('b.txt', 'b'),
    SaveTag('c.txt', '') + '<final_answer>ok</final_answer>'], true, TurnResult,
    Printed);
  Check(FileText(Folder + 'new/a.txt') = '1'#10'2'#10'3' + LineEnding,
    'savetofile, then appendtofile, then the commands');
  Check((FileText(Folder + 'b.txt') = 'b') and (FileText(Folder + 'c.txt') = ''),
    'append creates the file; empty file');
  Check((TurnResult = ntrAnswered) and (Length(AgentLoop.Messages) = 7) and
    (AgentLoop.Messages[3].Content = 'Saved ''' + Folder + 'new/a.txt'' with 2' +
    ' bytes.' + LineEnding + 'Appended to ''' + Folder + 'new/a.txt''. Total' +
    ' size: 4 bytes.' + LineEnding + 'Execution logs:' + LineEnding + 'ran' +
    LineEnding + 'Exit code: 0'), 'outcomes and command output in one message');
  Check(AgentLoop.Messages[5].Content = 'Appended to ''' + Folder +
    'b.txt''. Total size: 1 bytes.', 'file tags only: outcomes, no reminder');
  Check((Pos('Auto-approved: savetofile', Printed) > 0) and
    (Pos('Saved ''' + Folder + 'c.txt'' with 0 bytes.', Printed) > 0),
    'writes are announced');
  AgentLoop.Free;

  // b.txt is a file, so it cannot be the directory of another one.
  AgentLoop := RunScriptedTurn([SaveTag('d.txt', 'd') + SaveTag('b.txt/x', 'x') +
    AppendTag('b.txt', 'more') + '<runcode>echo ran</runcode>',
    '<savetofile filename="' + Folder + 'e.txt">e<runcode>echo ran</runcode>',
    '<savetofile>e</savetofile><final_answer>early</final_answer>',
    '<final_answer>ok</final_answer>'], true, TurnResult, Printed);
  Check((AgentLoop.FinalAnswer = 'ok') and (Length(AgentLoop.Messages) = 9),
    'a failed write goes back to the model');
  Check((FileText(Folder + 'd.txt') = 'd') and (FileText(Folder + 'b.txt') = 'b')
    and (Pos('Could not write file ''' + Folder + 'b.txt/x'' from <savetofile>:',
    AgentLoop.Messages[3].Content) > 0) and (Pos('Not attempted: <appendtofile>',
    AgentLoop.Messages[3].Content) > 0) and AnsiEndsStr(csWriteFailedMessage,
    AgentLoop.Messages[3].Content) and (Pos('Execution logs', Printed) = 0),
    'nothing runs after a failed write');
  Check((FileText(Folder + 'e.txt') = '(no file)') and
    (Pos(csLongFileAdvice, AgentLoop.Messages[5].Content) > 0),
    'unclosed file tag is not written');
  AgentLoop.Free;

  AgentLoop := RunScriptedTurn([SaveTag('f.txt', 'f') + SaveTag('g.txt', 'g') +
    '<runcode>echo ran</runcode>'], false, TurnResult, Printed, nsrEndOfReply,
    'yn');
  Check((TurnResult = ntrNotApproved) and (Length(AgentLoop.Messages) = 3) and
    (FileText(Folder + 'f.txt') = 'f') and
    (FileText(Folder + 'g.txt') = '(no file)'), 'a rejected write ends the turn');
  Check((Pos('Approval required: SAVETOFILE', Printed) > 0) and
    (Pos('Write target: ' + Folder + 'f.txt', Printed) > 0) and
    (Pos('Write target: ' + Folder + 'g.txt', Printed) > 0) and
    (Pos('RUNCODE', Printed) = 0), 'each write asks with its target path');
  AgentLoop.Free;

  AgentLoop := RunScriptedTurn([SaveTag('h.txt', 'é'#13#10) +
    '<runcode>echo ran</runcode>', '<final_answer>ok</final_answer>'], false,
    TurnResult, Printed, nsrEndOfReply, 'yn', 'next');
  Check((FileText(Folder + 'h.txt') = 'é'#13#10) and
    (AgentLoop.Messages[3].Content = 'Saved ''' + Folder + 'h.txt'' with 4 bytes.' +
    LineEnding + LineEnding + 'next'), 'outcome of a write before a rejection');
  AgentLoop.Free;
  AgentLoop := RunScriptedTurn([SaveTag('i.txt', 'i') +
    '<final_answer>ok</final_answer>'], true, TurnResult, Printed,
    nsrEndOfReply, '', 'next');
  Check(AgentLoop.Messages[3].Content = 'Saved ''' + Folder + 'i.txt'' with 1' +
    ' bytes.' + LineEnding + LineEnding + 'next', 'outcome of a write before the answer');
  AgentLoop.Free;

  AgentLoop := RunScriptedTurn([SaveTag('new', 'x'), AppendTag('new', 'x'),
    '<final_answer>ok</final_answer>'], true, TurnResult, Printed);
  Check((Pos('Could not write', AgentLoop.Messages[3].Content) = 1) and
    (Pos('Could not write', AgentLoop.Messages[5].Content) = 1) and
    DirectoryExists(Folder + 'new'), 'a directory is not a write target');
  AgentLoop.Free;

  {$IFDEF UNIX}
  RunShellCommands('cd "' + Folder + '"; ln -s new link; ln -s loop loop', 10, 1000);
  Check(ResolveWriteTarget(Folder + 'link/a.txt') = Folder + 'new/a.txt',
    'write target behind a symbolic link');
  Check(ResolveWriteTarget(Folder + 'loop') = Folder + 'loop', 'link to itself');
  {$ENDIF}
end;

procedure TestFileTagsInTemporaryFolder();
var
  Folder: string;
begin
  Folder := GetTempFileName('', 'ncselftest');
  DeleteFile(Folder);
  Folder := ResolveWriteTarget(Folder) + PathDelim;
  Check(ForceDirectories(Folder), 'temporary folder');
  try
    TestFileTags(Folder);
  finally
    DeleteFolder(Folder);
  end;
  Check(not DirectoryExists(Folder), 'temporary folder is removed');
end;

function RunSelfTest(): boolean;
begin
  PassedCount := 0;
  FailedCount := 0;
  TestTagParser();
  TestFileTagParser();
  TestStopScanner();
  TestOutputCut();
  TestCommandRunner();
  TestTemplateMessages();
  TestAutoApproveOrder();
  TestApprovalTexts();
  TestKeySource();
  TestApprovalQuestion();
  TestTextMarker();
  TestMarkedConversation();
  TestAgentLoop();
  TestFileTagsInTemporaryFolder();
  WriteLn(Format('Selftest: %d passed, %d failed', [PassedCount, FailedCount]));
  Result := FailedCount = 0;
end;

end.
