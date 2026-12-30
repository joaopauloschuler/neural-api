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
  Classes, SysUtils, StrUtils, sockets, ssockets, process, fpjson, neuralchat, neuralhftokenizer, nctags,
  ncbackend, nccommand, ncoutput, ncprompt, ncfiles, ncreplace, ncapproval, ncagent, nclocalbackend,
  {$IFDEF UNIX}BaseUnix,{$ENDIF} neuralchatengine,
  nchttpbackend, ncproviders, ncconversation, ncsession, nctools, nctesting, ncmessages,
  ncmemberstart, nclisten, ncrepl, neuralvolume, neuraldatasets, base64;

type
  // Answers with a script of replies, streamed in pieces of three characters.
  // Coded by Claude (AI).
  TNCScriptedBackend = class(TNCBackend)
  private
    FReplies: array of string;
    FStopReasonWithoutStop: TNCStopReason;
    FReplyCount: integer;
    FContextLength: integer;
    FTakesPictures: boolean;
    FSummaryReply: string; // to a request without a system prompt, when not ''
    FSummaryLimit: integer; // MaxReplyTokens of such a request without reasoning
    FRequests: array of TNCMessages; // of each Generate call
  public
    constructor Create(const Replies: array of string;
      StopReasonWithoutStop: TNCStopReason = nsrEndOfReply);
    function ContextLength(): integer; override;
    function TakesPictures(): boolean; override;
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
    procedure AddLine(const S: string); // S and a '|'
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

  // Gives recorded answers, each 'status|Retry-After|body'; a status of 0 is a
  // failed connection. The last one repeats. Records what is sent.
  // Coded by Claude (AI).
  TNCRecordedTransport = class(TNCHttpTransport)
  private
    FAnswers: array of string;
    FChunkLength: integer;
    FURL, FHeaders, FBody, FWaits: string;
    FBodies: TStringArray; // of all requests; FBody is the last one
    FPostCount: integer;
    FHasEndedEarly: boolean; // the backend ended the last transfer
  public
    constructor Create(const Answers: array of string; ChunkLength: integer);
    function Post(const URL: string; Headers: TStrings; const Body: string;
      OnBody: TNCBodyEvent): TNCHttpAnswer; override;
    procedure Wait(Milliseconds: integer); override;
  end;

  // What one Generate call of a provider did.
  TProviderRun = record
    Reply: TNCReply;
    Streamed, Error: string;
    URL, Headers, Body, Waits: string;
    PostCount, InputTokens, OutputTokens: integer;
    CachedTokens, CacheWriteTokens: integer;
    HasEndedEarly: boolean;
  end;

  // Serves two requests on 127.0.0.1: status 503, then the start of a reply on
  // a connection that stays open until the client closes it. When IsSilent: one
  // request that gets no byte of an answer.
  // Coded by Claude (AI).
  TNCLoopbackServer = class(TThread)
  private
    FServer: TInetServer;
    FPort: integer;
    FRequestCount: integer;
    FRequest: string;
    FCommands: string; // of the reply, without what JSON escapes
    FIsSilent, FIsClosedByClient: boolean;
    procedure StopWhenTerminated(Sender: TObject);
    procedure Serve(Sender: TObject; Client: TSocketStream);
  protected
    procedure Execute(); override;
  public
    constructor Create(IsSilent: boolean = false);
    destructor Destroy(); override;
  end;

  // Writes down the events of a turn, and requests a stop when StopText was shown.
  // Coded by Claude (AI).
  TNCTurnObserver = class(TObject)
  private
    FAgentLoop: TNCAgentLoop;
    FShown, FStopText, FEvents: string;
    FReplyStep: integer; // of the reply text at the end of FEvents, else 0
    FReducedSteps: integer; // of the last reduction
  public
    procedure TakeText(const S: string);
    procedure TakeEvent(const Event: TNCAgentEvent);
  end;

  // Says that the target of each write to changed.txt changed.
  // Coded by Claude (AI).
  TNCChangedTargetApproval = class(TNCApproval)
  public
    function ChangeProblem(const WriteTarget: string): string; override;
  end;

  // Approves. Requests a stop before it approves commands, and for a file only while
  // its target is checked.
  // Coded by Claude (AI).
  TNCStoppingApproval = class(TNCApproval)
  private
    FAgentLoop: TNCAgentLoop;
  public
    function Approved(const TagType, Content: string; const WriteTarget: string = '';
      const Change: string = ''): boolean; override;
    function ChangeProblem(const WriteTarget: string): string; override;
  end;

  // Gives input lines ('^C' is Ctrl-C) and collects what is shown.
  // Coded by Claude (AI).
  TNCScriptedTerminal = class(TNCReplTerminal)
  private
    FLines: TStringList;
    FShown, FModelText: string;
  public
    constructor Create();
    destructor Destroy(); override;
    procedure PrintText(const S: string); override;
    procedure PrintModelText(const S: string); override;
    function ReadLine(const Prompt: string; out Line: string): TNCLineResult;
      override;
  end;

  // A session on a scripted backend, or on Provider when it is given.
  // Coded by Claude (AI).
  TNCScriptedSession = class(TObject)
  private
    FBackend: TNCBackend;
    FApproval: TNCApproval;
    FTerminal: TNCScriptedTerminal;
    FLoop: TNCAgentLoop;
    FRepl: TNCRepl;
  public
    constructor Create(const Replies: array of string; Provider: TNCBackend = nil);
    destructor Destroy(); override;
    // Handles one input and returns what was shown.
    function Take(const Input: string): string;
    // The content of the message Position.
    function Content(Position: integer): string;
  end;

  // Acts as the other agents while a reply is asked for. FActions has one text
  // per reply: actions separated by '|', each 'name' or 'name:text'.
  // Coded by Claude (AI).
  TNCListenerBackend = class(TNCScriptedBackend)
  private
    FFolder, FSeen: string;
    FActions: TStringArray;
    FListener: TNCListener;
    FShown, FEndText: string; // FEndText: the shown text that requests the end
    FTokensPerReply: integer;
    procedure Act(const Name, Text: string);
    procedure TakeText(const S: string);
    // Works as the listener 'me' until it ends.
    procedure Listen(MaxTokens: Int64);
  public
    function Generate(const Messages: TNCMessages;
      const StopStrings: array of string;
      OnText: TNCTextEvent): TNCReply; override;
  end;

  // Requests a stop from another thread after a short time.
  // Coded by Claude (AI).
  TNCDelayedStop = class(TThread)
  private
    FAgentLoop: TNCAgentLoop;
  protected
    procedure Execute(); override;
  public
    constructor Create(AgentLoop: TNCAgentLoop);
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

function TNCScriptedBackend.ContextLength(): integer;
begin
  Result := FContextLength;
end;

function TNCScriptedBackend.TakesPictures(): boolean;
begin
  Result := FTakesPictures;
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
  SetLength(FRequests, Length(FRequests) + 1);
  FRequests[High(FRequests)] := Copy(Messages);
  if AvoidsReasoning and IsSingleRequest then FSummaryLimit := MaxReplyTokens;
  if (FContextLength > 0) and (CountTokens(Messages) >= FContextLength) then
  begin
    Result.Text := '';
    Result.StopReason := nsrContextFull;
    exit;
  end;
  if (FSummaryReply <> '') and (Messages[0].Role = nrUser) then
    Script := FSummaryReply
  else
  begin
    if FReplyCount < Length(FReplies) then Script := FReplies[FReplyCount]
    else Script := FReplies[High(FReplies)];
    Inc(FReplyCount);
  end;
  Scanner := TNCStopScanner.Create(StopStrings, OnText);
  try
    CharPos := 1;
    while (CharPos <= Length(Script)) and not Scanner.Stopped and
      not StopRequested() do
    begin
      Scanner.Add(Copy(Script, CharPos, csChunkLength));
      Inc(CharPos, csChunkLength);
    end;
    Result.Text := Scanner.Text;
    if Scanner.Stopped then Result.StopReason := nsrStopString
    else if StopRequested() then Result.StopReason := nsrStopped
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

procedure TNCTextCollector.AddLine(const S: string);
begin
  FText := FText + S + '|';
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
  CheckReply('<savetofile filename="a">x</savetofile><runcode>ls</final_answer> x', false,
    nrkCutRunCode, 'ls</final_answer> x', 'the other closing tag inside the commands');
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

procedure CheckUnclear(const Rest: string; IsUnclear: boolean);
begin
  Check((ParseReply('<replaceinfile filename="a">' + Rest, false).Files[0].Doubt <>
    nfdNone) = IsUnclear, 'unclear texts: ' + Rest);
end;

// Reply has to give Doubt for all its files, and with a doubt no block.
procedure CheckDoubt(const Reply: string; Doubt: TNCFileDoubt; const Name: string;
  CutAtTokenLimit: boolean = false);
var
  ParsedReply: TNCParsedReply;
  FileTag: TNCFileTag;
  IsRight: boolean;
begin
  ParsedReply := ParseReply(Reply, CutAtTokenLimit);
  IsRight := (Length(ParsedReply.Files) > 0) and ((Doubt = nfdNone) or
    ((ParsedReply.Kind = nrkNoTag) and (ParsedReply.Body = '')));
  for FileTag in ParsedReply.Files do IsRight := IsRight and (FileTag.Doubt = Doubt);
  Check(IsRight, 'doubt: ' + Name);
end;

procedure TestFileDoubts();
const
  csSave = '<savetofile filename="a">x</savetofile>';
  csAppend = '<appendtofile filename="b">y</appendtofile>';
  csRun = '<runcode>ls</runcode>';
begin
  CheckDoubt(csSave + csAppend + csSave + csRun, nfdNone, 'files and a block');
  CheckDoubt(csSave + csRun + #10'```'#10, nfdNone, 'a Markdown fence behind the block');
  CheckDoubt(csSave + ' `</savetofile>` ends it.' + csRun, nfdClosingTag,
    'a closing tag in backticks behind a file');
  CheckDoubt(csSave + 't</savetofile >' + csRun, nfdClosingTag, 'a closing tag with a blank');
  CheckDoubt('<savetofile filename="a">x `</savetofile>` y'#10 + csRun, nfdClosingTag,
    'a file that ends in backticks');
  CheckDoubt('<replaceinfile filename="a"><old>x</old><new>y `</new></replaceinfile>`' + csRun,
    nfdClosingTag, 'a replacement that ends in backticks');
  CheckDoubt('<savetofile filename="a">`x`</savetofile>'#10'```'#10 + csRun, nfdNone,
    'a backtick at the end of a file');
  CheckDoubt(csSave + csRun + 't', nfdTextBehindBlock, 'text behind the block');
  CheckDoubt(csSave + csRun + 'é', nfdTextBehindBlock, 'text that is not ASCII');
  CheckDoubt(csSave + '<final_answer>ok</final_answer>t', nfdTextBehindBlock,
    'text behind the answer');
  CheckDoubt(csSave + 't</SaveToFile>' + csRun, nfdClosingTag, 'a second closing tag');
  CheckDoubt(csSave + csAppend + 't</savetofile>' + csRun, nfdClosingTag,
    'a closing tag of the first file');
  CheckDoubt(csSave + '<runcode>rm a; : </savetofile>' + csRun, nfdClosingTag,
    'a closing tag in the commands');
  CheckDoubt(csSave + '<appendtofile filename="b">t</savetofile>' + csRun, nfdClosingTag,
    'a closing tag in a file without an end');
  CheckDoubt(csSave + '<appendtofile filename="b">t</savetofile></appendtofile>' + csRun,
    nfdClosingTag, 'a closing tag in another file');
  CheckDoubt(csAppend + '<savetofile filename="a">t</replaceinfile></savetofile>' + csRun,
    nfdNone, 'a closing tag of a kind that did not occur');
  CheckDoubt('Now: <savetofile>' + csRun + 't', nfdTextBehindBlock,
    'a file without a filename inside a line');
  CheckDoubt(csSave + csRun, nfdCut, 'cut right behind the block', true);
  CheckDoubt(csSave + 'tail', nfdCut, 'cut in the text behind a file', true);
  CheckDoubt(csSave, nfdNone, 'cut right behind a file', true);
  CheckDoubt(csSave + '<savetofile filename="b">long', nfdNone, 'cut in the next file', true);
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
  CheckFiles('<ReplaceInFile startline="3" filename="a>b" endline = ''12''><old>x</old>' +
    '<new><runcode>rm</runcode></new></replaceinfile><replaceinfile' +
    ' filename="c"></replaceinfile><runcode>ls</runcode>', 'replaceinfile|a>b|<old>x' +
    '</old><new><runcode>rm</runcode></new>|closed;replaceinfile|c||closed;', nrkRunCode,
    'ls', 'attributes of <replaceinfile> in any order');
  with ParseReply('<replaceinfile startline="3" filename="a" endline="12">', false) do
    Check((Files[0].StartLine = 3) and (Files[0].EndLine = 12), 'line numbers of a tag');
  CheckFiles('<replaceinfile filename="a" startline="0"></replaceinfile>' +
    '<replaceinfile filename="a" startline="x"></replaceinfile>' +
    '<replaceinfile filename="a" line="1"></replaceinfile>' +
    '<replaceinfile startline="1"></replaceinfile>' +
    '<savetofile filename="a" startline="1"></savetofile>', 'replaceinfile|||closed;' +
    'replaceinfile|||closed;replaceinfile|||closed;replaceinfile|||closed;' +
    'savetofile|||closed;', nrkNoTag, '', 'wrong attributes of a file tag');
  // The first tag may have ended at a tag inside its text: nothing behind it counts.
  CheckFiles('<replaceinfile filename="a"><old>x</old><new>y</replaceinfile>' +
    '<savetofile filename="b">z</savetofile></new></replaceinfile><runcode>ls</runcode>',
    'replaceinfile|a|<old>x</old><new>y|closed;', nrkNoTag, '', 'no text ends');
  CheckFiles('<replaceinfile filename="a"><old>x</old><new>y</new></replaceinfile>' +
    '<savetofile filename="b">z</savetofile></new></replaceinfile><runcode>ls</runcode>',
    'replaceinfile|a|<old>x</old><new>y</new>|closed;savetofile|b|z|closed;', nrkNoTag, '',
    'a stray closing tag');
  CheckUnclear('<old>x</old><new>y</new></replaceinfile> `</new>` is there', true);
  CheckUnclear('<old>mv <old> <new></old><new>y</new></replaceinfile>', false);
  CheckUnclear('<old>x</old><new>y</new></replaceinfile>z</new>', true);
  CheckUnclear('<old><replaceinfile filename="b"><old>x</old><new>y</new></replaceinfile>' +
    '</old><new>z</new></replaceinfile>', true);
  CheckUnclear('<old>x</old><new>y</old><new>z</new></replaceinfile>', true);
end;

procedure CheckReplacedTexts(const Content, Expected, Name: string);
var
  OldText, NewText, Found: string;
begin
  Found := 'refused';
  if ReadReplacedTexts(Content, OldText, NewText) then Found := OldText + '|' + NewText;
  Check(Found = Expected, Name + ': ' + Found);
end;

procedure TestReplacedTexts();
begin
  CheckReplacedTexts('<old>a'#10'</old>'#10' <new>&lt;b>'#10'</new>'#10, 'a'#10'|&lt;b>'#10,
    'both texts exactly as they are');
  CheckReplacedTexts('<old>a<new></old><new></new>', 'a<new>|', 'an opening tag is text');
  CheckReplacedTexts('<old>a</old>b</old><new>c</new>', 'refused', '</old> in the old text');
  CheckReplacedTexts('<old>a</old><new>b</new>c</new>', 'refused', '</new> in the new text');
  CheckReplacedTexts('<old>a</old><new>b</new><old>c</old><new>d</new>', 'refused',
    'two pairs');
  CheckReplacedTexts('<new>b</new><old>a</old>', 'refused', 'the wrong order');
  CheckReplacedTexts('<old>a</old><new>b', 'refused', 'no </new>');
  CheckReplacedTexts('a', 'refused', 'no texts');
end;

procedure TestStopScanner();
const
  csFileReply = '<savetofile filename="a>b">x</runcode></final_answer>' +
    '</savetofile>b<appendtofile filename=''c''></runcode></appendtofile>' +
    '<replaceinfile filename="d>e" startline="3"><old></runcode></old><new>' +
    '</final_answer></new></replaceinfile>' +
    '<runcode><savetofile filename="d">ls</runcode>';
  csMentionReply = 'With <savetofile> or `<savetofile filename="x">`:' +
    '<runcode>ls</runcode>';
  csNamelessReply = 'Now:'#10'<savetofile><runcode>rm</runcode></savetofile>' +
    '<runcode>ls</runcode>';
  csQuotedReply = '<savetofile filename="a">x</savetofile> <runcode>rm</runcode>'#10;
var
  Backend: TNCScriptedBackend;
  Streamed: TNCTextCollector;
  Reply: TNCReply;
begin
  Backend := TNCScriptedBackend.Create([
    'a<runcode>ls</runcode>more</final_answer>',
    '<think>a</runcode></think>b</runcode>c', csFileReply + 'more',
    csMentionReply + 'more', '<savetofile filename="a">x</runcode> y',
    csNamelessReply + 'more', csFileReply + #10'``` ', csQuotedReply + 'tail',
    '<savetofile filename="a">x</savetofile></runcode><runcode></final_answer>ls</runcode>é!m',
    '<savetofile filename="a">x</savetofile></summary>m']);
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
    Check((Reply.Text = csFileReply + 'm') and (Reply.StopReason = nsrStopString),
      'no stop inside the file tags, then one behind the block');
    Reply := Backend.Generate(nil, [csRunCodeClose, csFinalAnswerClose], nil);
    Check(Reply.Text = csMentionReply + 'm', 'file tag names do not prevent the stop');
    Reply := Backend.Generate(nil, [csRunCodeClose, csFinalAnswerClose], nil);
    Check((Reply.Text = '<savetofile filename="a">x</runcode> y') and
      (Reply.StopReason = nsrEndOfReply), 'no stop inside an unclosed file tag');
    Reply := Backend.Generate(nil, [csRunCodeClose, csFinalAnswerClose], nil);
    Check(Reply.Text = csNamelessReply + 'm', 'no stop inside a file without a filename');
    Reply := Backend.Generate(nil, [csRunCodeClose, csFinalAnswerClose], nil);
    Check((Reply.Text = csFileReply + #10'``` ') and (Reply.StopReason = nsrEndOfReply),
      'the end of the reply is waited for behind a file tag');
    Streamed.FText := '';
    Reply := Backend.Generate(nil, [csRunCodeClose, csFinalAnswerClose], @Streamed.Add);
    Check((Reply.Text = csQuotedReply + 't') and (Streamed.Text = Reply.Text),
      'the text behind a quoted block is seen');
    Reply := Backend.Generate(nil, [csRunCodeClose, csFinalAnswerClose], nil);
    Check(AnsiEndsStr('</final_answer>ls</runcode>é!', Reply.Text),
      'behind a file tag only the end of the open block stops: ' + Reply.Text);
    Reply := Backend.Generate(nil, ['</summary>'], nil);
    Check(AnsiEndsStr('</summary>', Reply.Text), 'another stop string stops at once');
  finally
    Streamed.Free;
    Backend.Free;
  end;
end;

// Text as TNCCommandOutput shows it when it arrives in chunks.
function ShownOutput(const Text: string; MaxBytes, ChunkBytes: integer;
  Files: TNCOutputFiles = nil; MaxSearchedBytes: integer = csMaxSearchedBytes): string;
var
  CommandOutput: TNCCommandOutput;
  Position: integer;
begin
  CommandOutput := TNCCommandOutput.Create(MaxBytes, Files);
  CommandOutput.MaxSearchedBytes := MaxSearchedBytes;
  try
    Position := 1;
    while Position <= Length(Text) do
    begin
      CommandOutput.Add(Copy(Text, Position, ChunkBytes));
      Inc(Position, ChunkBytes);
    end;
    Result := CommandOutput.Text();
  finally
    CommandOutput.Free;
  end;
end;

// The output file that Text names, '' for none.
function NamedOutputFile(const Text: string): string;
var
  NotePos, NoteLength: integer;
begin
  FindOutputFileNote(Text, 1, NotePos, NoteLength, Result);
end;

procedure TestOutputCut();
const
  csNumbers = '1'#10'2'#10'3'#10'4'#10'5'#10'6'#10'7'#10'8'#10'9'#10;
var
  Text, Shown: string;
  LineCnt, ChunkBytes: integer;
  IsSame: boolean;
begin
  Check(CutHeadAndTail('0123456789', 10, 'text') = '0123456789', 'text at the limit');
  Check(CutHeadAndTail('0123456789abcdef', 10, 'text', '; x') = '01234' + LineEnding +
    '... [6 bytes of text left out here; x] ...' + LineEnding + 'bcdef',
    'text cut to head and tail');
  // Two-byte characters: the cut falls inside one on both sides.
  Check(CutHeadAndTail('a'#$C3#$A9#$C3#$A9#$C3#$A9'bc', 4, 'text') = 'a' + LineEnding +
    '... [6 bytes of text left out here] ...' + LineEnding + 'bc',
    'cut keeps UTF-8 characters whole');

  Check(ShownOutput(csNumbers, 18, 1) = csNumbers, 'output at the limit');
  // Half of 8 bytes, less an eighth, is 3: '1', and '9' at the end.
  Check(ShownOutput(csNumbers, 8, 1) = '1'#10'... [lines 2-8 of 9 left out, 14 bytes]' +
    ' ...' + LineEnding + '9'#10, 'output cut to whole lines: ' +
    ShownOutput(csNumbers, 8, 1));
  Check(ShownOutput('a'#$C3#$A9#$C3#$A9#$C3#$A9'bc', 4, 9) = 'a' + LineEnding +
    '... [a part of line 1 of 1 left out, 6 bytes] ...' + LineEnding + 'bc',
    'output of one long line');
  Text := '';
  for LineCnt := 1 to 900 do
    Text := Text + 'é' + StringOfChar('x', LineCnt mod 17) + IfThen(LineCnt mod 90 = 0,
      ' error: é') + #10;
  IsSame := true;
  for ChunkBytes := 1 to 50 do
    IsSame := IsSame and
      (ShownOutput(Text, 1000, ChunkBytes) = ShownOutput(Text, 1000, MaxInt div 2));
  Check(IsSame, 'the cut does not depend on the pieces the output arrives in');
  Check((Pos(#10'180: éxxxxxxxxxx error: é'#10, ShownOutput(Text, 1000, 7)) > 0) and
    (Pos(#10'[9 of these lines look like failures; the first ', ShownOutput(Text, 1000, 7)) > 0),
    'failures with their line numbers: ' + ShownOutput(Text, 1000, 7));
  Shown := ShownOutput(Text, 1000, 100, nil, 5000);
  Check((Pos(' of these lines look like failures; only searched up to line ', Shown) > 0) and
    (Pos(' of 900 left out, ', Shown) > 0) and (Pos(#10'810: ', Shown) = 0),
    'the search ends, the count of lines goes on: ' + Shown);
  Check(Pos(' ...'#10'[no line that looks like a failure; only searched up to line ',
    ShownOutput(Text, 1000, 100, nil, 100)) > 0, 'a search that ends before any failure');
  Check((OutputLimit(0) = 20000) and (OutputLimit(4096) = 4000) and
    (OutputLimit(32768) = 9830) and (OutputLimit(100000) = 30000) and
    (OutputLimit(1000000) = 40000), 'output limits');
end;

procedure TestFailureLines();
const
  csFailures: array[0..39] of string = (
    'Error: /usr/bin/ppcx64 returned an error exitcode', 'Compilation aborted',
    'There were 3 errors compiling module, stopping', 'Number of failures:  2',
    'Tests run: 5, Failures: 1, Errors: 0', 'E       assert 1 == 2', 'AssertionError',
    'npm ERR! code ELIFECYCLE', 'make: *** No rule to make target ''x''.  Stop.',
    'make[1]: *** [Makefile:3: all] Error 1', 'a.c:(.text+0x5): undefined reference to `f''',
    'bash: line 1: foo: command not found', 'cat: x: No such file or directory',
    'Error: x', '2 errors', 'ERROR x', '[error] x',
    'x.pas(12,5) Fatal: Syntax error', 'TypeError: x is not a function',
    'java.lang.NullPointerException', 'Caused by: a.b.IOException: x', '--- FAIL: TestX',
    'test a ... FAILED', 'FAILED tests/a_test.py::test_b', 'not ok 3 - x',
    '  '#$E2#$9C#$95' x', 'Segmentation fault (core dumped)', './main.go:12:5: undefined: y',
    'a.c(12): cannot open y', 'thread ''main'' panicked at x', '3 failed, 97 passed',
    'error[E0308]: mismatched types', 'Traceback (most recent call last):',
    '0 warnings, 10 errors', '1 error(s)', 'error: 0x80070005', 'error: null pointer',
    'no warnings, tests failed: 2', 'level=error msg=x', 'Aborted (core dumped)');
  csOthers: array[0..29] of string = ('Number of failures:    0', '# fail 0',
    'test result: ok. 3 passed; 0 failed; 0 ignored', '713 passed, 0 failed',
    '  '#$E2#$9C#$93' shows an error (3 ms)', 'PASS: an error is reported',
    '', 'ok 3 - an error is reported',
    'test parse_error ... ok', 'error recovery ... ok', '0 errors, 0 failures',
    'Failures: 0', '{"error": null, "x": 1}', 'errors=0', '0 error(s)', 'No errors found',
    'gcc -Werror -c error_handler.c', 'src/error.c', 'errors/a.pas', 'terror mirror',
    'failover', '=== RUN   TestParseError', '--- PASS: TestParseError (0.00s)',
    'raise TypeError(x)', 'a.c:12:5: warning: unused y', 'x.pas(12,5) Hint: y',
    'error-handling', 'http://a.b.c:80:12', '12:30:15: started', 'try { fail(); }');
var
  Line: string;
begin
  for Line in csFailures do Check(FailurePos(Line) > 0, 'a failure: ' + Line);
  for Line in csOthers do Check(FailurePos(Line) = 0, 'no failure: ' + Line);
end;

{$IFDEF UNIX}
procedure TestOutputFiles();
const
  csLimit = 4000;
var
  Files: TNCOutputFiles;
  Text, Shown, FirstFile, FileName, Folder, Moved: string;
  Info: Stat;
  LineCnt, FileCnt: integer;
  IsWhole: boolean;
begin
  Files := TNCOutputFiles.Create();
  try
    Shown := RunShellCommands('seq -f "ok %g - case" 3000 | sed "1500s/.*/not ok 1500 -' +
      ' empty input/"', 10, csLimit, '', nil, nil, nil, Files).Output;
    FirstFile := NamedOutputFile(Shown);
    Folder := ExtractFilePath(FirstFile);
    Check((Pos(' ...'#10'[1 of these lines looks like a failure:]'#10'1500: not ok 1500 -' +
      ' empty input'#10'...'#10, Shown) > 0) and AnsiStartsStr('ok 1 - case'#10, Shown) and
      AnsiEndsStr(#10'ok 3000 - case'#10, Shown) and (Length(Shown) < csLimit),
      'one failure in 3000 lines: ' + Shown);
    Check((Pos(' of 3000 left out, ', Shown) > 0) and
      (Pos(': grep -n PATTERN, or sed -n ''', Shown) > 0), 'the cut tells how to read on');
    Check((LineCount(FileText(FirstFile)) = 3000) and
      (RunShellCommands('grep -n "not ok" ' + FirstFile, 10, csLimit).Output =
      '1500:not ok 1500 - empty input'#10), 'the file holds the whole output');
    Check((FpStat(FirstFile, Info) = 0) and (Info.st_mode and &777 = &600) and
      (FpStat(Folder, Info) = 0) and (Info.st_mode and &777 = &700),
      'only this user can read the file');

    Shown := RunShellCommands('seq -f "%g error: x" 5000', 10, csLimit, '', nil, nil, nil,
      Files).Output;
    Check((Pos('look like failures; the first 20:]'#10, Shown) > 0) and
      (LineCount(Copy(Shown, Pos('[lines', Shown), Pos(#10'...'#10, Shown) -
      Pos('[lines', Shown))) = 22) and (Length(Shown) < csLimit + 300),
      'every line is an error: ' + Shown);

    // NUL, all bytes in turn and errors between them.
    Text := '';
    for LineCnt := 1 to 20000 do Text := Text + Chr(LineCnt mod 256);
    Text := Text + #10#0'error: hidden'#10#27'[31merror:'#27'[0m '#$FF' shown'#13#10 + Text;
    Shown := ShownOutput(Text, csLimit, 999, Files);
    Check(FileText(NamedOutputFile(Shown)) = Text, 'the file holds the bytes of the output');
    Check((Pos(': error: '#$FF' shown'#10, Shown) > 0) and (Pos('hidden', Shown) = 0),
      'a binary line is no failure');

    // Two of the three files so far are above the smaller limit.
    Files.MaxFolderBytes := Length(Text) + 1;
    Shown := ShownOutput(Text, csLimit, 999, Files);
    Check((Files.FileCount() = 1) and not FileExists(FirstFile) and
      FileExists(NamedOutputFile(Shown)), 'the size of all files has a limit');
    Files.MaxFolderBytes := csMaxOutputFolderBytes;
    FirstFile := NamedOutputFile(Shown);
    for FileCnt := 2 to csMaxOutputFiles do
    begin
      Files.StartFile();
      Files.WriteText('x');
      Files.EndFile(IsWhole);
    end;
    Check((Files.FileCount() = csMaxOutputFiles) and FileExists(FirstFile),
      'as many files as allowed');
    Files.StartFile();
    Files.WriteText('y');
    FileName := Files.EndFile(IsWhole);
    Check((Files.FileCount() = csMaxOutputFiles div 2) and not FileExists(FirstFile) and
      (FileText(FileName) = 'y') and IsWhole, 'the oldest files go');
    Files.MaxFileBytes := 1 shl 20;
    Shown := ShownOutput(StringOfChar('z', 3000000), csLimit, 65536, Files);
    Check((Length(FileText(NamedOutputFile(Shown))) = 1 shl 20) and
      (Pos(' (its first 1 MB)] ...', Shown) > 0), 'a file has a largest size: ' +
      Copy(Shown, 1700, 300));

    DeleteFolder(Folder);
    Shown := ShownOutput(Text, csLimit, 999, Files);
    Check((Files.FileCount() = 1) and (FileText(NamedOutputFile(Shown)) = Text) and
      (ExtractFilePath(NamedOutputFile(Shown)) = Folder) and
      (NamedOutputFile(Shown) <> FileName) and not HasOutputFile(FileName),
      'a new folder for one that was deleted, and no file name twice');

    // A command prepares the place of the next file.
    FileName := NamedOutputFile(Shown);
    Moved := ExcludeTrailingPathDelimiter(Folder) + '.moved';
    Shown := IntToStr(StrToInt(ChangeFileExt(ExtractFileName(FileName), '')) + 1);
    FpSymlink(PChar(Moved), PChar(Folder + Shown + '.txt'));
    Shown := ShownOutput(Text, csLimit, 999, Files);
    Check((NamedOutputFile(Shown) = '') and (Pos(' left out, ', Shown) > 0) and
      not FileExists(Moved), 'no write through a link in the place of the file');

    // The folder becomes a link to another one.
    Check(FpRename(ExcludeTrailingPathDelimiter(Folder), Moved) = 0, 'the folder moves');
    FpSymlink(PChar(Moved), PChar(ExcludeTrailingPathDelimiter(Folder)));
    Shown := ShownOutput(Text, csLimit, 999, Files);
    Check((NamedOutputFile(Shown) = '') and not HasOutputFile(FileName),
      'no file behind a link in the place of the folder');
  finally
    Files.Free;
  end;
  Check(FileExists(Moved + PathDelim + ExtractFileName(FileName)),
    'nothing behind the link is deleted');
  FpUnlink(ExcludeTrailingPathDelimiter(Folder));
  DeleteFolder(Moved + PathDelim);

  Files := TNCOutputFiles.Create();
  Shown := ShownOutput(Text, csLimit, 999, Files);
  Folder := ExtractFilePath(NamedOutputFile(Shown));
  Check(DirectoryExists(Folder), 'a folder for the next owner');
  // What stands in the output of a command is no name of a file of this program.
  FileName := '... [lines 2-8 of 9 left out, 14 bytes; whole output in /tmp/ncoutput1/1.txt] ...';
  Check((NamedOutputFile(FileName) = '') and (NamedOutputFile(FileName + Shown) =
    NamedOutputFile(Shown)) and (NamedOutputFile(StringReplace(Shown, '/1.txt', '/2.txt',
    [])) = ''), 'text that looks like the note of a cut');
  Files.Free;
  Check(not DirectoryExists(Folder), 'the folder is removed with its owner');
end;

// A child process with an output file that ends by Signal, or by Halt for 0.
procedure TestOutputFilesAtExit(const Folder: string);
var
  Files: TNCOutputFiles;
  Child: TPid;
  Status: cint;
  Signal: cint;
  OutputFile: string;
begin
  for Signal in [0, SIGINT, SIGTERM, SIGHUP] do
  begin
    Flush(Output);
    Child := FpFork();
    if Child = 0 then
    begin
      Files := TNCOutputFiles.Create();
      OutputFile := NamedOutputFile(RunShellCommands('seq 5000', 10, 4000, '', nil, nil, nil,
        Files).Output);
      if FileExists(OutputFile) then
        WriteTextFile(Folder + IntToStr(Signal), OutputFile, {IsAppend=}false);
      if Signal = 0 then Halt(0);
      FpKill(FpGetPid(), Signal);
      Sleep(5000);
      FpExit(1);
    end;
    Status := 0;
    FpWaitPid(Child, Status, 0);
    OutputFile := FileText(Folder + IntToStr(Signal));
    Check((OutputFile <> '(no file)') and not DirectoryExists(ExtractFileDir(OutputFile)) and
      ((Signal = 0) or (WIfSignaled(Status) and (WTermSig(Status) = Signal))),
      Format('the end by signal %d removes the files', [Signal]));
  end;
end;

// What the conversation says about files that are gone.
procedure TestRemovedOutputs();
const
  csSequence = '<runcode>seq 9000</runcode>';
var
  Session: TNCScriptedSession;
  Conversation: TNCConversation;
  Requests: array of TNCMessages;
  FileName, Before: string;
  IsWhole: boolean;
  FileCnt, StepCount: integer;
begin
  Session := TNCScriptedSession.Create([csSequence, '<final_answer>a</final_answer>',
    '<final_answer>b</final_answer>']);
  try
    Session.Take('first');
    FileName := NamedOutputFile(Session.Content(3));
    Check(FileExists(FileName), 'a cut output names its file');

    Conversation := Session.FLoop.Conversation();
    ShortenSteps(Conversation, 2, High(Int64), 1);
    Check((NamedOutputFile(Conversation.Messages[3].Content) = FileName) and
      (Length(Conversation.Messages[3].Content) < 700), 'a shortened step names its file');
    Check(Pos(FileName, OldStepsText(Session.FLoop.Conversation(), 2, StepCount)) = 0,
      'a summary does not learn the file');

    Session.FLoop.MaxSteps := 1;
    Session.Take('!!seq 9000');
    for FileCnt := 1 to csMaxOutputFiles do
    begin
      Session.FLoop.OutputFiles.StartFile();
      Session.FLoop.OutputFiles.EndFile(IsWhole);
    end;
    Check(not FileExists(FileName), 'the file is one of the oldest');
    Session.Take('second');
    Requests := TNCScriptedBackend(Session.FBackend).FRequests;
    Before := Requests[High(Requests)][3].Content;
    Check((NamedOutputFile(Before) = '') and
      (Pos('; the file of the whole output is removed] ...', Before) > 0),
      'no request names a removed file');
    Check(NamedOutputFile(Requests[High(Requests)][5].Content) = '',
      'also not in a task');

    // A task that joined a message with such a note leaves it as it was.
    Conversation := Session.FLoop.Conversation();
    SetLength(Conversation.Messages, 4);
    SetLength(Conversation.Steps, 3);
    Conversation.Messages[3].Content := 'x; whole output in ' + FileName + '] ...';
    Conversation.Steps[2].MessageCount := 4;
    Conversation.Steps[2].LastLength := Length(Conversation.Messages[3].Content);
    Conversation.Messages[3].Content := Conversation.Messages[3].Content + #10#10'joined';
    ForgetOutputFiles(Conversation, {OnlyRemoved=}true);
    Check(Pos(FileName, Conversation.Messages[3].Content) = 0, 'a note before a task');
    Check(Copy(Conversation.Messages[3].Content, Conversation.Steps[2].LastLength + 1,
      MaxInt) = #10#10'joined', 'the steps move with the text');

    Session.Take('!!seq 9000');
    Conversation := Session.FLoop.Conversation();
    Conversation.PendingReport := ShownOutput(StringOfChar('x', 5000), 4000, 999,
      Session.FLoop.OutputFiles);
    FileName := NamedOutputFile(Conversation.PendingReport);
    ForgetOutputFiles(Conversation, {OnlyRemoved=}true);
    Check(FileExists(FileName) and (NamedOutputFile(Conversation.PendingReport) = FileName),
      'a file that exists stays named');
    ForgetOutputFiles(Conversation, {OnlyRemoved=}false);
    Check(Pos(FileName, Conversation.PendingReport) = 0, 'a saved session names no file');
    Session.Take('/clear');
    Check(Session.FLoop.OutputFiles.FileCount() = 0, '/clear removes the files');
    Session.Take('!seq 9000');
    Check(Session.FLoop.OutputFiles.FileCount() = 0, '!cmd keeps no file');
  finally
    Session.Free;
  end;
end;
{$ENDIF}

{$IFDEF UNIX}
type
  TTextFunction = function(const Argument: string): string;

// The result of TextFunction when Variables are the environment of this program.
function ResultWithEnvironment(const Variables: array of string;
  TextFunction: TTextFunction; const Argument: string): string;
var
  Environment: array of PChar;
  SavedEnvironment: PPChar;
  VariablePos: integer;
begin
  // GetEnvironmentVariableCount goes on returning the count of its first call.
  SetLength(Environment, Length(Variables) + GetEnvironmentVariableCount() + 1);
  for VariablePos := 0 to High(Variables) do
    Environment[VariablePos] := PChar(Variables[VariablePos]);
  SavedEnvironment := envp;
  envp := @Environment[0];
  try
    Result := TextFunction(Argument);
  finally
    envp := SavedEnvironment;
  end;
end;

function CommandOutput(const Commands: string): string;
begin
  Result := RunShellCommands(Commands, 10, 10000).Output;
end;

function OutputWithEnvironment(const Variables: array of string;
  const Commands: string): string;
begin
  Result := ResultWithEnvironment(Variables, @CommandOutput, Commands);
end;

// The program notes with one tool of this name.
function NotesOnTool(const Name: string): string;
var
  Tools: TNCTools;
begin
  SetLength(Tools, 1);
  Tools[0].Name := Name;
  Tools[0].Description := 'x';
  Result := ProgramNotes(Tools);
end;

procedure TestCommandsGetNoKeys();
var
  Output: string;
begin
  Output := OutputWithEnvironment([csOpenAIKeyVariable + '=secret1',
    'PATH=' + GetEnvironmentVariable('PATH'), csAnthropicKeyVariable + '=secret2',
    'NC_SELFTEST=a=b', csMessageFoldersVariable + '=/a'#10'/b'], 'env');
  Check((Pos('NC_SELFTEST=a=b'#10, Output) > 0) and
    (Pos(csMessageFoldersVariable + '=/a'#10'/b'#10, Output) > 0) and (Pos('API_KEY', Output) = 0) and
    (Pos('secret', Output) = 0), 'commands do not get the API keys');
end;
{$ENDIF}

procedure TestCommandRunner();
var
  CommandResult: TNCCommandResult;
  StartTime: QWord;
begin
  CommandResult := RunShellCommands('echo hello', 10, 1000);
  Check((CommandResult.Output = 'hello' + LineEnding) and
    (CommandResult.ExitCode = 0) and not CommandResult.TimedOut, 'echo');
  CommandResult := RunShellCommands('echo shown'#0'; echo hidden', 10, 1000);
  Check((CommandResult.Output = CommandsProblem(#0)) and
    (CommandResult.ExitCode = 127), 'commands with a NUL byte do not run');
  CommandResult := RunShellCommands('echo é'#$C3, 10, 1000);
  Check((Pos('not UTF-8', CommandResult.Output) > 0) and
    (CommandResult.ExitCode = 127), 'commands that are not UTF-8 do not run');
  {$IFDEF LINUX}
  CommandResult := RunShellCommands('echo é #' + StringOfChar('x', 131071 - 9), 10, 1000);
  Check((CommandResult.Output = 'é'#10) and (CommandResult.ExitCode = 0),
    'the longest commands run: ' + CommandResult.Output);
  CommandResult := RunShellCommands('echo é #' + StringOfChar('x', 131071 - 8), 10, 1000);
  Check((Pos('131072 bytes', CommandResult.Output) > 0) and
    (CommandResult.ExitCode = 127), 'longer commands do not run, with the reason');
  {$ENDIF}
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
  TestCommandsGetNoKeys();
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
    Result := TNCAgentLoop.Create(Backend, Approval, '',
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

  AgentLoop := RunScriptedTurn(['<runcode>true</runcode>'], true, TurnResult,
    Printed, nsrEndOfReply, '', 'next');
  Check((Length(AgentLoop.Messages) = 18) and
    (AgentLoop.Messages[9].Role = nrUser) and
    AnsiEndsStr('Exit code: 0' + LineEnding + LineEnding + 'next',
    AgentLoop.Messages[9].Content) and (AgentLoop.Messages[10].Role = nrAssistant),
    'the task after a step limit joins the last user message');
  AgentLoop.Free;

  AgentLoop := RunScriptedTurn(['<think>a</think>I finished.', '<think>b</think>I finished.'],
    true, TurnResult, Printed);
  Check((TurnResult = ntrStepLimit) and AgentLoop.EndedOnSameReply and
    (AgentLoop.TurnSteps = 3) and (Length(AgentLoop.Messages) = 7) and
    (Pos('the same reply 3 times', TurnProblem(AgentLoop, TurnResult)) > 0),
    'the same reply without a tag ends the turn after two reminders');
  AgentLoop.Free;
  AgentLoop := RunScriptedTurn(['a', 'a', '<runcode>true</runcode>', 'a'], true,
    TurnResult, Printed);
  Check((TurnResult = ntrStepLimit) and not AgentLoop.EndedOnSameReply,
    'commands between the same replies');
  AgentLoop.Free;
end;

{$IFDEF UNIX}
procedure TestPipeNote();
const
  csWithPipe: array[0..10] of string = ('make | tail', 'make 2>&1|tail -n 3; echo a',
    'make |& tail', 'echo "a\"" | cat', 'echo \" | cat', 'a || b | c',
    '# it''s a build'#10'make | tail', 'echo $# | cat',
    'cat <<END | sh'#10'a'#10'END', 'cat > f <<-"END" # it'#10'don''t'#10#9'END'#10'a | b',
    'echo $((1 << 2))'#10'a <<<b | c');
  csWithoutPipe: array[0..12] of string = ('', 'make || echo failed', 'grep ''a|b'' f',
    'grep "a\"|b" f', 'echo a\|b', 'echo a >| f', 'make # | tail', '"a | b', 'a \',
    'cat > f << ''END'''#10'a | b'#10'END'#10'echo a', 'cat <<\END'#10'a | b'#10'END',
    'set -o pipefail; make | tail', 'make | tail; exit ${PIPESTATUS[0]}');
var
  Commands: string;
  AgentLoop: TNCAgentLoop;
  TurnResult: TNCTurnResult;
  Printed: string;
begin
  for Commands in csWithPipe do
    Check(PipesOutput(Commands), 'pipe in: ' + Commands);
  for Commands in csWithoutPipe do
    Check(not PipesOutput(Commands), 'no pipe in: ' + Commands);
  AgentLoop := RunScriptedTurn(['<runcode>(echo a; exit 2) | cat</runcode>',
    '<runcode>echo a | grep b</runcode>', '<runcode>echo a; exit 2</runcode>',
    '<final_answer>ok</final_answer>'], true, TurnResult, Printed);
  Check((AgentLoop.Messages[3].Content = 'Execution logs:'#10'a'#10'Exit code: 0'#10 +
    csPipeNote) and AnsiEndsStr('Exit code: 1', AgentLoop.Messages[5].Content) and
    AnsiEndsStr('Exit code: 2', AgentLoop.Messages[7].Content),
    'the report of a pipe says whose exit code it is: ' + AgentLoop.Messages[3].Content);
  AgentLoop.Free;
end;
{$ENDIF}

// The confirmation that an answer without its tag was the answer.
procedure TestPreviousAnswer();
const
  csStep = '<runcode>echo "' + csPreviousAnswerTag + '"</runcode>';
  csOffer = csNoTagReminder + csPreviousAnswerReminder;
  csText = 'Use `<runcode>` and'#10'a < b.';
var
  AgentLoop: TNCAgentLoop;
  TurnResult: TNCTurnResult;
  Printed: string;

  procedure Run(const Replies: array of string);
  begin
    AgentLoop := RunScriptedTurn(Replies, true, TurnResult, Printed);
  end;

begin
  Run([csStep, '<think>a</think>'#10 + csText + #10,
    '<think>b</think>'#10 + csPreviousAnswerTag + #10]);
  Check((TurnResult = ntrAnswered) and (AgentLoop.FinalAnswer = csText) and
    (AgentLoop.TurnSteps = 3), 'the previous reply becomes the answer: ' +
    AgentLoop.FinalAnswer);
  Check((Length(AgentLoop.Messages) = 5) and (AgentLoop.StepCount() = 3) and
    (AgentLoop.Messages[4].Content = '<think>a</think>' + csFinalAnswerOpen + csText +
    csFinalAnswerClose), 'the conversation keeps it as a tagged answer');
  AgentLoop.Free;

  // On the last step, inside of <final_answer>.
  Run([csStep, 'I will look.', csText, 'Yes.' + csFinalAnswerOpen +
    '<previous_reply_is_final_answer />' + csFinalAnswerClose]);
  Check((TurnResult = ntrAnswered) and (AgentLoop.FinalAnswer = csText) and
    (AgentLoop.TurnSteps = 4), 'a confirmation inside of <final_answer>: ' +
    AgentLoop.FinalAnswer);
  AgentLoop.Free;
  Run([csStep, 'Yes. ' + csPreviousAnswerTag, csFinalAnswerOpen +
    csPreviousAnswerTag + csFinalAnswerClose, csFinalAnswerOpen + 'ok']);
  Check((TurnResult = ntrAnswered) and (AgentLoop.FinalAnswer = 'ok') and
    (AgentLoop.Messages[7].Content = csNoTagReminder),
    'without an offer it is no answer inside of <final_answer> either');
  AgentLoop.Free;
  Check(Pos('I finished working', csOffer) = 0, 'no example answer in the reminder');

  // The output of the commands holds the confirmation, and nothing was offered.
  Run([csStep, csPreviousAnswerTag, csPreviousAnswerTag, csText]);
  Check((TurnResult = ntrStepLimit) and (AgentLoop.FinalAnswer = '') and
    (AgentLoop.Messages[5].Content = csNoTagReminder) and
    (AgentLoop.Messages[7].Content = csNoTagReminder),
    'a confirmation that was not offered is a reply without a tag');
  AgentLoop.Free;

  Run([csStep, csText, 'Yes. ' + csPreviousAnswerTag, csPreviousAnswerTag]);
  Check((TurnResult = ntrStepLimit) and (AgentLoop.FinalAnswer = '') and
    (AgentLoop.Messages[7].Content = csNoTagReminder),
    'a confirmation beside other text does not count');
  AgentLoop.Free;

  Run([csStep, csText, csStep, csPreviousAnswerTag]);
  Check((TurnResult = ntrStepLimit) and (AgentLoop.FinalAnswer = ''),
    'the offer ends with the next reply');
  AgentLoop.Free;

  Run([csStep, csText, '<final_answer>other</final_answer>']);
  Check((TurnResult = ntrAnswered) and (AgentLoop.FinalAnswer = 'other'),
    'a tagged answer after the offer');
  AgentLoop.Free;

  Run(['I will look.', csStep, 'a<runcode></runcode>', '<think>still open']);
  Check((AgentLoop.Messages[3].Content = csNoTagReminder) and
    (AgentLoop.Messages[7].Content = csNoTagReminder) and
    (AgentLoop.Messages[9].Content = csNoTagReminder),
    'no offer before a step, for an empty tag or for open reasoning');
  AgentLoop.Free;
end;

// Replies that name a program as if it were a tag.
procedure TestProgramAsTag();
const
  csNotRun = '<ncmsg ...> is not a tag: nothing was run.';
var
  Session: TNCScriptedSession;
  Tools: TNCTools;
begin
  SetLength(Tools, 1);
  Tools[0].Name := 'ncmsg';
  Tools[0].Description := 'x';
  Session := TNCScriptedSession.Create(['<think>I start it.</think>'#10 +
    '<ncmsg start --count 1>', 'Sent:'#10'<ncmsg send --to lead>15</ncmsg>'#10 +
    '<final_answer>one</final_answer>', 'It is'#10'<b>bold</b> and <ncmsg new>.',
    '<ncmsg new>'#10'<runcode>echo ran</runcode>',
    '<ncmsg new>'#10'<final_answer>two</final_answer>']);
  try
    Session.FLoop.Tools := Tools;
    Session.Take('task');
    Check((Pos(csNotRun, Session.Content(3)) = 1) and
      (Pos(#10'<runcode>'#10'ncmsg start --count 1'#10'</runcode>'#10,
      Session.Content(3)) > 0), 'a program as a tag: ' + Session.Content(3));
    Check((Pos(csNotRun, Session.Content(5)) = 1) and
      (Pos(#10'ncmsg ...'#10, Session.Content(5)) > 0),
      'an answer beside a program that did not run: ' + Session.Content(5));
    Check(Session.Content(7) = csNoTagReminder, 'a mention and another tag');
    Check((Pos('Execution logs:'#10'ran', Session.Content(9)) = 1) and
      (Pos(csNotRun, Session.Content(9)) > 0), 'commands beside a program as a tag');
    Check(Session.FLoop.FinalAnswer = 'two', 'the second answer ends the turn');
  finally
    Session.Free;
  end;
  Session := TNCScriptedSession.Create(['<ncmsg new>'#10'<final_answer>one</final_answer>']);
  try
    Session.FLoop.Tools := Tools;
    Session.FLoop.MaxSteps := 1;
    Session.Take('task');
    Check(Session.FLoop.FinalAnswer = 'one', 'the last step keeps its answer');
  finally
    Session.Free;
  end;
  {$IFDEF UNIX}
  Session := TNCScriptedSession.Create(['<sh class="a" id=b>'#10'<sh />', '<sh -c true>',
    '<final_answer>ok</final_answer>']);
  try
    Session.Take('task');
    Check((Session.Content(3) = csNoTagReminder) and
      (Pos('<sh ...> is not a tag', Session.Content(5)) = 1),
      'attributes of a tag are not a command line: ' + Session.Content(3));
  finally
    Session.Free;
  end;
  {$ENDIF}
end;

{ TNCTurnObserver }

procedure TNCTurnObserver.TakeText(const S: string);
begin
  FShown := FShown + S;
  if (FStopText <> '') and (Pos(FStopText, FShown) > 0) then
    FAgentLoop.RequestStop();
end;

procedure TNCTurnObserver.TakeEvent(const Event: TNCAgentEvent);
var
  Picture: TNCPicture;
begin
  if Event.Kind = nakReplyText then
  begin
    if FReplyStep <> Event.Step then
      FEvents := FEvents + '|reply ' + IntToStr(Event.Step) + ':';
    FReplyStep := Event.Step;
    FEvents := FEvents + Event.Text;
    exit;
  end;
  FReplyStep := 0;
  case Event.Kind of
    nakCommands: FEvents := FEvents + '|commands:' + Event.Text;
    nakFileOutcome: FEvents := FEvents + Format('|%s:%s:%s:%d:%d',
      [csTagNames[Event.FileTagKind], Event.FileName, Event.WriteTarget,
      Ord(Event.WriteResult), Event.FileSize]);
    nakCommandOutput:
    begin
      FEvents := FEvents + Format('|output:%s:%d',
        [Event.CommandResult.Output, Event.CommandResult.ExitCode]);
      for Picture in Event.Pictures do
        FEvents := FEvents + Format('|picture:%s:%dx%d:%d', [Picture.Name,
          Picture.Width, Picture.Height, Length(Picture.PNG)]);
    end;
    nakReduction:
    begin
      FReducedSteps := Event.Reduction.StepCount;
      FEvents := FEvents + Format('|reduction:%d:%d:%s',
        [Ord(Event.Reduction.Stage), FReducedSteps, BoolToStr(
        Event.Reduction.TokensAfter < Event.Reduction.TokensBefore, 'less', 'same')]);
    end;
    nakFinalAnswer: FEvents := FEvents + '|answer:' + Event.Text;
    nakTurnEnd: FEvents := FEvents + '|end:' + IntToStr(Ord(Event.TurnResult));
  end;
end;

{ TNCStoppingApproval }

function TNCStoppingApproval.Approved(const TagType, Content: string;
  const WriteTarget, Change: string): boolean;
begin
  if WriteTarget = '' then FAgentLoop.RequestStop();
  Result := true;
end;

function TNCStoppingApproval.ChangeProblem(const WriteTarget: string): string;
begin
  FAgentLoop.RequestStop();
  Result := '';
end;

{ TNCChangedTargetApproval }

function TNCChangedTargetApproval.ChangeProblem(const WriteTarget: string): string;
begin
  Result := '';
  if ExtractFileName(WriteTarget) = 'changed.txt' then Result := 'it changed.';
end;

{ TNCDelayedStop }

constructor TNCDelayedStop.Create(AgentLoop: TNCAgentLoop);
begin
  FAgentLoop := AgentLoop;
  inherited Create({CreateSuspended=}false);
end;

procedure TNCDelayedStop.Execute();
begin
  Sleep(300);
  FAgentLoop.RequestStop();
end;

// Runs one turn that a stop from another thread has to end within two seconds.
procedure CheckDelayedStop(AgentLoop: TNCAgentLoop; const Name: string);
var
  DelayedStop: TNCDelayedStop;
  StartTime: QWord;
begin
  StartTime := GetTickCount64();
  DelayedStop := TNCDelayedStop.Create(AgentLoop);
  try
    Check((AgentLoop.RunTurn('the task') = ntrStopped) and
      (GetTickCount64() - StartTime < 2000), Name);
  finally
    DelayedStop.WaitFor();
    DelayedStop.Free;
  end;
end;

procedure TestStopDuringReply();
var
  Backend: TNCScriptedBackend;
  Approval: TNCApproval;
  Observer: TNCTurnObserver;
begin
  Backend := TNCScriptedBackend.Create(['I think.<runcode>echo ran</runcode>',
    '<final_answer>ok</final_answer>']);
  Approval := TNCApproval.Create(nil, false);
  Observer := TNCTurnObserver.Create();
  Observer.FAgentLoop := TNCAgentLoop.Create(Backend, Approval, '',
    @Observer.TakeText);
  try
    Approval.AutoApprove := true;
    Observer.FAgentLoop.OnEvent := @Observer.TakeEvent;
    Observer.FStopText := 'think';
    Check((Observer.FAgentLoop.RunTurn('the task') = ntrStopped) and
      (Length(Observer.FAgentLoop.Messages) = 2) and
      (Observer.FEvents = '|reply 1:I think.<|end:' + IntToStr(Ord(ntrStopped))),
      'stop during a reply');
    Observer.FStopText := '';
    Check((Observer.FAgentLoop.RunTurn('next') = ntrAnswered) and
      (Length(Observer.FAgentLoop.Messages) = 3) and
      (Observer.FAgentLoop.Messages[1].Content = 'the task' + LineEnding +
      LineEnding + csTurnStoppedMessage + LineEnding + LineEnding + 'next'),
      'the next task after a stop');
    Observer.FAgentLoop.RequestStop();
    Observer.FAgentLoop.ClearStopRequest();
    Check(Observer.FAgentLoop.RunTurn('last') = ntrAnswered, 'stop request dropped');
  finally
    Observer.FAgentLoop.Free;
    Observer.Free;
    Approval.Free;
    Backend.Free;
  end;
end;

procedure TestStopAtApproval();
var
  Backend: TNCScriptedBackend;
  Approval: TNCStoppingApproval;
begin
  Backend := TNCScriptedBackend.Create(['<runcode>echo ran</runcode>']);
  Approval := TNCStoppingApproval.Create(nil, false);
  Approval.FAgentLoop := TNCAgentLoop.Create(Backend, Approval, '', nil);
  try
    Check((Approval.FAgentLoop.RunTurn('the task') = ntrStopped) and
      (Length(Approval.FAgentLoop.Messages) = 3), 'stop while the approval is pending');
  finally
    Approval.FAgentLoop.Free;
    Approval.Free;
    Backend.Free;
  end;
end;

procedure TestStopDuringTargetCheck(const Folder: string);
var
  Backend: TNCScriptedBackend;
  Approval: TNCStoppingApproval;
begin
  Backend := TNCScriptedBackend.Create(['<savetofile filename="stopped.txt">x' +
    '</savetofile>']);
  Approval := TNCStoppingApproval.Create(nil, false);
  Approval.FAgentLoop := TNCAgentLoop.Create(Backend, Approval, '', nil);
  try
    Approval.FAgentLoop.WorkingDirectory := ExcludeTrailingPathDelimiter(Folder);
    Check((Approval.FAgentLoop.RunTurn('the task') = ntrStopped) and
      (FileText(Folder + 'stopped.txt') = '(no file)'),
      'a stop while the target is checked: the file is not written');
  finally
    Approval.FAgentLoop.Free;
    Approval.Free;
    Backend.Free;
  end;
end;

// A write that ChangeProblem refuses goes back to the model like any failed write.
procedure TestChangedTarget(const Folder: string);
var
  Backend: TNCScriptedBackend;
  Approval: TNCApproval;
  AgentLoop: TNCAgentLoop;
  TurnResult: TNCTurnResult;
begin
  Backend := TNCScriptedBackend.Create(['<savetofile filename="changed.txt">x' +
    '</savetofile><runcode>echo ran</runcode>',
    '<savetofile filename="same.txt">x</savetofile>' +
    '<final_answer>ok</final_answer>']);
  Approval := TNCChangedTargetApproval.Create(nil, false);
  AgentLoop := TNCAgentLoop.Create(Backend, Approval, '', nil);
  try
    AgentLoop.WorkingDirectory := ExcludeTrailingPathDelimiter(Folder);
    Approval.AutoApprove := true;
    TurnResult := AgentLoop.RunTurn('the task');
    Check((TurnResult = ntrAnswered) and
      (FileText(Folder + 'changed.txt') = '(no file)') and
      (FileText(Folder + 'same.txt') = 'x') and
      (AgentLoop.Messages[3].Content = 'Could not write file ''changed.txt'' from' +
      ' <savetofile>: it changed.' + LineEnding + csWriteFailedMessage),
      'a target that changed is not written: ' + AgentLoop.Messages[3].Content);
  finally
    AgentLoop.Free;
    Approval.Free;
    Backend.Free;
  end;
end;

type
  // Notes the undo fields of each file.
  // Coded by Claude (AI).
  TNCUndoObserver = class(TObject)
    FNotes: string;
    procedure TakeEvent(const Event: TNCAgentEvent);
  end;

procedure TNCUndoObserver.TakeEvent(const Event: TNCAgentEvent);
begin
  if Event.Kind <> nakFileOutcome then exit;
  FNotes := FNotes + Format('|%d:%s:%s:%s', [Ord(Event.UndoProblem),
    BoolToStr(Event.HadFile, 'had', 'new'), Event.OldContent,
    BoolToStr(Event.NewDigest = InspectWriteTarget(Event.WriteTarget, true).Digest,
    'same', 'other')]);
end;

// What an undo needs comes with each write, only for a front end that asks.
procedure TestKeptOldContent(const Folder: string);
var
  Backend: TNCScriptedBackend;
  Approval: TNCApproval;
  AgentLoop: TNCAgentLoop;
  Observer: TNCUndoObserver;
begin
  Backend := TNCScriptedBackend.Create(['<savetofile filename="a.txt">one</savetofile>' +
    '<appendtofile filename="a.txt"> two</appendtofile><replaceinfile' +
    ' filename="a.txt"><old>one</old><new>1</new></replaceinfile>',
    '<savetofile filename="a.txt"></savetofile><appendtofile filename="b/c.txt">x' +
    '</appendtofile>', '<savetofile filename="large.txt">x</savetofile>',
    '<final_answer>ok</final_answer>',
    '<savetofile filename="a.txt">y</savetofile><final_answer>ok</final_answer>']);
  Approval := TNCApproval.Create(nil, false);
  AgentLoop := TNCAgentLoop.Create(Backend, Approval, '', nil);
  Observer := TNCUndoObserver.Create();
  try
    WriteTextFile(Folder + 'large.txt', StringOfChar('x', csMaxKeptOldBytes + 1), false);
    AgentLoop.WorkingDirectory := ExcludeTrailingPathDelimiter(Folder);
    AgentLoop.OnEvent := @Observer.TakeEvent;
    AgentLoop.KeepsOldContent := true;
    Approval.AutoApprove := true;
    AgentLoop.RunTurn('the task');
    Check((Observer.FNotes = '|0:new::same|0:had:one:same|0:had:one two:same' +
      '|0:had:1 two:same|0:new::same|1:had::other') and
      (FileText(Folder + 'large.txt') = 'x'),
      'the old content and the new digest of each write: ' + Observer.FNotes);
    Observer.FNotes := '';
    AgentLoop.KeepsOldContent := false;
    AgentLoop.AddReport('First.');
    AgentLoop.AddReport('Second.');
    AgentLoop.RunTurn('more');
    Check((Observer.FNotes = '|0:new::other') and (Pos('First.' + LineEnding +
      'Second.' + LineEnding + LineEnding + 'more', AgentLoop.Messages[
      High(AgentLoop.Messages) - 1].Content) > 0), 'no old content unless asked for;' +
      ' reports go before the next task: ' + Observer.FNotes);
  finally
    Observer.Free;
    AgentLoop.Free;
    Approval.Free;
    Backend.Free;
  end;
end;

procedure TestInspectWriteTarget(const Folder: string);
var
  Before, Now: TNCTargetInfo;
  Large: string;
begin
  Before := InspectWriteTarget(Folder + 'absent/a.txt', true);
  Check((Before.State = ntsNew) and not Before.IsRead, 'no file and no folder: new');
  WriteTextFile(Folder + 'old.txt', 'old', false);
  Before := InspectWriteTarget(Folder + 'old.txt', true);
  Check((Before.State = ntsExists) and (Before.Size = 3) and Before.IsRead and
    (Before.Text = 'old'), 'an existing file is read');
  Check(not InspectWriteTarget(Folder + 'old.txt', false).IsRead,
    'the content is read only when asked for');
  Check((InspectWriteTarget(Folder, true).State = ntsUnreadable) and
    (InspectWriteTarget(Folder + 'old.txt'#0, true).State = ntsUnreadable),
    'a folder and a path with a NUL byte are unreadable');
  WriteTextFile(Folder + 'old.txt', 'new', false);
  Now := InspectWriteTarget(Folder + 'old.txt', true);
  Check(TargetHasChanged(Before, Now, {IsAppend=}false) and
    not TargetHasChanged(Before, Now, {IsAppend=}true) and
    not TargetHasChanged(Now, InspectWriteTarget(Folder + 'old.txt', true), false),
    'other bytes of the same size are a change for a save only');
  // Above the limit of the digest the size and the time decide.
  Large := StringOfChar('x', csMaxDigestBytes);
  WriteTextFile(Folder + 'old.txt', Large, false);
  Now := InspectWriteTarget(Folder + 'old.txt', true);
  Check((Now.Digest <> '') and (Now.Text = '') and (Now.Size = csMaxDigestBytes),
    'the largest file with a digest');
  WriteTextFile(Folder + 'old.txt', 'x', {IsAppend=}true);
  Before := InspectWriteTarget(Folder + 'old.txt', true);
  Check(Before.IsRead and (Before.Digest = '') and
    not TargetHasChanged(Before, InspectWriteTarget(Folder + 'old.txt', true), false),
    'a larger file has no digest');
  FileSetDate(Folder + 'old.txt', DateTimeToFileDate(EncodeDate(2001, 2, 3)));
  Now := InspectWriteTarget(Folder + 'old.txt', true);
  Check((Now.Size = Before.Size) and TargetHasChanged(Before, Now, false),
    'a larger file with another time has changed');
  DeleteFile(Folder + 'old.txt');
end;

{$IFDEF UNIX}
// The reason why a write failed, '' when it did not.
function WriteFailure(const FileName, Content: string; IsAppend: boolean): string;
begin
  Result := '';
  try
    WriteTextFile(FileName, Content, IsAppend);
  except
    on E: EInOutError do Result := E.Message;
  end;
end;

procedure TestWriteRoutes(const Folder: string);
var
  LongName: string;
  Info: TStat;
  IsAppend: boolean;

  procedure CheckLinkedSave(const Content, Name: string);
  begin
    Check((WriteTextFile(Folder + 'linked', Content, false) = Length(Content)) and
      (FileText(Folder + 'linked') = Content) and (FileText(Folder + 'other') = Content),
      'a hard link is kept: ' + Name);
  end;

begin
  WriteTextFile(Folder + 'old', 'old', false);
  FpChmod(Folder + 'old', &751);
  FpSymlink('old', PChar(Folder + 'link'));
  WriteTextFile(Folder + 'link', 'new', false);
  Check((FpStat(Folder + 'old', Info) = 0) and (Info.st_mode and &7777 = &751) and
    (FileText(Folder + 'old') = 'new') and (FpReadLink(Folder + 'link') = 'old'),
    'a save keeps the mode and a symbolic link');
  // The file that a killed program left is longer than the new text.
  WriteTextFile(Folder + 'old.bpsa-save.tmp', 'left there', false);
  WriteTextFile(Folder + 'old', 'new', false);
  Check((FileText(Folder + 'old') = 'new') and
    not FileExists(Folder + 'old.bpsa-save.tmp') and
    (FpStat(Folder + 'old', Info) = 0) and (Info.st_mode and &7777 = &751),
    'a save uses up the new file of a killed program');
  WriteTextFile(Folder + 'linked', 'four', false);
  FpLink(Folder + 'linked', Folder + 'other');
  CheckLinkedSave('longer', 'a longer text');
  CheckLinkedSave('abc', 'a shorter text');
  CheckLinkedSave('', 'an empty text');
  // The name of the new file would be too long.
  LongName := Folder + StringOfChar('n', 250);
  WriteTextFile(LongName, 'first', false);
  WriteTextFile(LongName, 'next', false);
  Check(FileText(LongName) = 'next', 'a save without a new file beside the old one');
  FpMkfifo(PChar(Folder + 'pipe'), &600);
  for IsAppend in boolean do
    Check(Pos('not a regular file', WriteFailure(Folder + 'pipe', 'x', IsAppend)) > 0,
      'a pipe that nobody reads is refused');
  if FpGetEUid() = 0 then exit; // root writes everywhere
  FpChmod(Folder, &555);
  try
    Check((WriteFailure(Folder + 'old', 'x', false) = '') and
      (FileText(Folder + 'old') = 'x'), 'a file in a read-only folder is saved');
  finally
    FpChmod(Folder, &755);
  end;
end;
{$ENDIF}

{$IFDEF LINUX}
// A limit for the size of files takes the place of a full disk.
procedure TestFailedWrites(const Folder: string);
const
  csLimitBytes = 4096;
var
  OldText, Name, Failure: string;
  IsAppend, IsEdit: boolean;

  function FailureAtLimit(const Name, Content: string; IsAppend, IsEdit: boolean): string;
  var
    OldLimit, LowLimit: TRLimit;
    OldHandler: SignalHandler;
  begin
    Result := '';
    FpGetRLimit(RLIMIT_FSIZE, @OldLimit);
    LowLimit := OldLimit;
    LowLimit.rlim_cur := csLimitBytes;
    OldHandler := FpSignal(SIGXFSZ, SignalHandler(SIG_IGN));
    FpSetRLimit(RLIMIT_FSIZE, @LowLimit);
    try
      if not IsEdit then exit(WriteFailure(Folder + Name, Content, IsAppend));
      try
        ReplaceFile(Folder + Name, Content);
      except
        on E: EEditError do Result := E.Message;
      end;
    finally
      FpSetRLimit(RLIMIT_FSIZE, @OldLimit);
      FpSignal(SIGXFSZ, OldHandler);
    end;
  end;

begin
  OldText := StringOfChar('o', 1000);
  WriteTextFile(Folder + 'old', OldText, false);
  WriteTextFile(Folder + 'linked', OldText, false);
  FpLink(Folder + 'linked', Folder + 'other');
  for Name in TStringArray.Create('old', 'linked', 'new') do
    for IsAppend in boolean do
    begin
      Failure := FailureAtLimit(Name, StringOfChar('n', 2 * csLimitBytes), IsAppend,
        {IsEdit=}false);
      Check((Pos(SysErrorMessage(ESysEFBIG), Failure) > 0) and
        (Pos('damaged', Failure) = 0) and (FileText(Folder + Name) = IfThen(Name = 'new', '(no file)',
        OldText)) and not FileExists(Folder + Name + '.bpsa-save.tmp'),
        'a failed write keeps the old bytes: ' + Name + IfThen(IsAppend, ', append'));
    end;
  // Within the old size, the limit stops the write after it replaced old bytes.
  OldText := StringOfChar('o', csLimitBytes) + StringOfChar('p', csLimitBytes);
  WriteTextFile(Folder + 'linked', OldText, false);
  for IsEdit in boolean do
  begin
    Failure := FailureAtLimit('linked', StringOfChar('n', 6000), {IsAppend=}false, IsEdit);
    Check((Pos(SysErrorMessage(ESysEFBIG), Failure) > 0) and
      (Pos('damaged', Failure) = 0) and (FileText(Folder + 'linked') = OldText) and
      (FileText(Folder + 'other') = OldText), 'a write that fails halfway puts the old' +
      ' bytes back' + IfThen(IsEdit, ', edit') + ': ' + Failure);
  end;
end;
{$ENDIF}

// The chat engine has no model: only what surrounds its reply is checked.
procedure TestBorrowedEngine();
var
  Engine: TChatEngine;
  Backend: TNCLocalBackend;
  Collector: TNCTextCollector;
  Messages: TNCMessages;
  Failure: string;
begin
  Backend := nil;
  Collector := TNCTextCollector.Create();
  Engine := TChatEngine.Create();
  try
    Failure := '';
    try
      Backend := TNCLocalBackend.CreateBorrowed(Engine);
    except
      on E: ENCBackendError do Failure := E.Message;
    end;
    Check(Failure <> '', 'an engine without a model is not borrowed');
    Engine.Loaded := true;
    Engine.ChatFormat := cfGemma;
    Engine.SeqLen := 123;
    Engine.OnToken := @Collector.Add;
    Backend := TNCLocalBackend.CreateBorrowed(Engine);
    Check((Backend.ContextLength() = 123) and
      (Backend.CountTokens(nil) = 0), 'context length of a local model');
    SetLength(Messages, 2);
    Messages[0] := NCMessage(nrUser, 'one');
    Messages[1] := NCMessage(nrUser, 'two');
    Failure := '';
    try
      Backend.Generate(Messages, [csRunCodeClose], nil);
    except
      on E: ENCBackendError do Failure := E.Message;
    end;
    FreeAndNil(Backend);
    Check((Failure <> '') and (Engine.SeqLen = 123) and
      (TMethod(Engine.OnToken).Data = Pointer(Collector)) and
      not Assigned(Engine.OnPrefillStep) and not Assigned(Engine.OnDecodeStep),
      'a borrowed engine is given back as it was');
  finally
    Backend.Free;
    Engine.Free;
    Collector.Free;
  end;
end;

// A tokenizer of ten entries and no model: control-token text in any message
// counts as its characters, and the borrowed engine keeps its own setting.
procedure TestControlTokenText();
const
  csTokenizer = '{"added_tokens":[{"id":9,"content":"<|im_end|>",' +
    '"special":true}],"model":{"type":"BPE","vocab":{"<":0,"|":1,"i":2,' +
    '"m":3,"_":4,"e":5,"n":6,"d":7,">":8},"merges":[]}}';
  csControl = '<|im_end|>';
var
  Engine: TChatEngine;
  Backend: TNCLocalBackend;
  Empty, Forged: TNCMessages;
  FileName: string;
  MessagePos: integer;
begin
  FileName := GetTempFileName('', 'nctokenizer') + '.json';
  Backend := nil;
  Engine := TChatEngine.Create();
  try
    WriteTextFile(FileName, csTokenizer, false);
    Engine.Tokenizer := TNeuralHFTokenizer.Create();
    Engine.Tokenizer.LoadFromFile(FileName);
    Engine.Loaded := true;
    Engine.ChatFormat := cfChatML;
    Backend := TNCLocalBackend.CreateBorrowed(Engine);
    SetLength(Empty, 3);
    Empty[0] := NCMessage(nrSystem, '');
    Empty[1] := NCMessage(nrUser, '');
    Empty[2] := NCMessage(nrAssistant, '');
    Forged := Copy(Empty);
    for MessagePos := 0 to High(Forged) do
      Forged[MessagePos].Content := csControl;
    Check(Backend.CountTokens(Forged) - Backend.CountTokens(Empty) =
      Length(Forged) * Length(csControl), 'control-token text is plain text');
    Check(not Engine.Opt.PlainTextContent, 'setting of a borrowed engine');
  finally
    Backend.Free;
    Engine.Free;
    DeleteFile(FileName);
  end;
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
  Check(ResolveWriteTarget('a/./b/../c', GetCurrentDir()) = IncludeTrailingPathDelimiter(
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
    (AgentLoop.Messages[3].Content = 'Created ''' + Folder + 'new/a.txt'' (1 line).' +
    LineEnding + 'Appended to ''' + Folder + 'new/a.txt'': it had 1 line and has 2' +
    ' now.' + LineEnding + 'Execution logs:' + LineEnding + 'ran' +
    LineEnding + 'Exit code: 0'), 'outcomes and command output in one message');
  Check(AgentLoop.Messages[5].Content = 'Created ''' + Folder +
    'b.txt'' (1 line).', 'file tags only: outcomes, no reminder');
  Check((Pos('Auto-approved: savetofile', Printed) > 0) and
    (Pos('Created ''' + Folder + 'c.txt'' (0 lines).', Printed) > 0),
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
    (AgentLoop.Messages[3].Content = 'Created ''' + Folder + 'h.txt'' (1 line).' +
    LineEnding + LineEnding + 'next'), 'outcome of a write before a rejection');
  AgentLoop.Free;
  AgentLoop := RunScriptedTurn([SaveTag('i.txt', 'i') +
    '<final_answer>ok</final_answer>'], true, TurnResult, Printed,
    nsrEndOfReply, '', 'next');
  Check(AgentLoop.Messages[3].Content = 'Created ''' + Folder + 'i.txt'' (1' +
    ' line).' + LineEnding + LineEnding + 'next', 'outcome of a write before the answer');
  AgentLoop.Free;

  // a.txt has three lines. The appended text goes on with the open last line.
  AgentLoop := RunScriptedTurn([SaveTag('new/a.txt', '1'#10'2') +
    AppendTag('new/a.txt', '2'#10'3'#10'4'), SaveTag('nul.txt', #0#10) +
    AppendTag('nul.txt', 'a'), SaveTag('nul.txt', 'a'),
    '<final_answer>ok</final_answer>'], false, TurnResult, Printed, nsrEndOfReply,
    'yyyyy');
  Check(AgentLoop.Messages[3].Content = 'Replaced ''' + Folder + 'new/a.txt'': it had' +
    ' 3 lines and has 2 now.' + LineEnding + 'Appended to ''' + Folder +
    'new/a.txt'': it had 2 lines and has 4 now.', 'line counts of a replaced file: ' +
    AgentLoop.Messages[3].Content);
  Check((LineCount(FileText(Folder + 'new/a.txt')) = 4) and
    (Pos('new/a.txt' + LineEnding + 'Replaces the file: it has 3 lines and will have 2' +
    LineEnding, Printed) > 0) and (Pos('new/a.txt' + LineEnding +
    'Appends to the file: it has 2 lines and will have 4' + LineEnding, Printed) > 0) and
    (Pos('nul.txt' + LineEnding + 'Creates the file (1 line)' + LineEnding,
    Printed) > 0), 'the approval shows the line counts');
  Check((AgentLoop.Messages[5].Content = 'Created ''' + Folder + 'nul.txt'' (1 line).' +
    LineEnding + 'Appended to ''' + Folder + 'nul.txt'' (1 line).') and
    (AgentLoop.Messages[7].Content = 'Replaced ''' + Folder + 'nul.txt'' (1 line).'),
    'a file that is not text has no old line count');
  AgentLoop.Free;

  AgentLoop := RunScriptedTurn([SaveTag('new', 'x'), AppendTag('new', 'x'),
    '<final_answer>ok</final_answer>'], true, TurnResult, Printed);
  Check((Pos('Could not write', AgentLoop.Messages[3].Content) = 1) and
    (Pos('Could not write', AgentLoop.Messages[5].Content) = 1) and
    DirectoryExists(Folder + 'new'), 'a directory is not a write target');
  AgentLoop.Free;

  // One key: only the file is asked for. Text after a NUL byte would not run.
  AgentLoop := RunScriptedTurn([SaveTag('nul.bin', 'a'#0'b'#$FF) +
    '<runcode>echo 1 >"' + Folder + 'ran"'#0'; echo 2</runcode>',
    SaveTag('cut'#0'.txt', 'x'), '<final_answer>ok</final_answer>'], false,
    TurnResult, Printed, nsrEndOfReply, 'y');
  Check((TurnResult = ntrAnswered) and (FileText(Folder + 'ran') = '(no file)') and
    (Pos('RUNCODE', Printed) = 0), 'commands with a NUL byte neither ask nor run');
  Check((Pos(CommandsProblem(#0), Printed) > 0) and (AgentLoop.Messages[3].Content =
    'Created ''' + Folder + 'nul.bin'' (1 line).' + LineEnding +
    'Execution logs:' + LineEnding + CommandsProblem(#0) + LineEnding +
    'Exit code: 127'), 'the user and the model learn why: ' +
    AgentLoop.Messages[3].Content);
  Check((FileText(Folder + 'nul.bin') = 'a'#0'b'#$FF) and
    (Pos('a\x00b\xff', Printed) > 0), 'the terminal shows a NUL byte and a byte' +
    ' that is not UTF-8, and the file keeps them');
  Check((Pos('Could not write file', AgentLoop.Messages[5].Content) = 1) and
    (FileText(Folder + 'cut') = '(no file)'), 'a file name with a NUL byte is refused');
  AgentLoop.Free;

  {$IFDEF UNIX}
  RunShellCommands('cd "' + Folder + '"; ln -s new link; ln -s loop loop', 10, 1000);
  Check(ResolveWriteTarget('link/a.txt', Folder) = Folder + 'new/a.txt',
    'write target behind a symbolic link');
  Check(ResolveWriteTarget(Folder + 'loop', '/') = Folder + 'loop', 'link to itself');
  {$ENDIF}
end;

function LongConversation(ReplyCount: integer; TaskPos: integer = 0;
  IsNewMessage: boolean = false): TNCConversation; forward;

procedure TestReplaceInFile(const Folder: string);
var
  AgentLoop: TNCAgentLoop;
  TurnResult: TNCTurnResult;
  Printed, Report: string;

  function ReplaceTag(const OldText, NewText: string; const Attributes: string = '';
    const Name: string = 'a.txt'): string;
  begin
    Result := '<replaceinfile filename="' + Folder + Name + '"' + Attributes + '><old>' +
      OldText + '</old><new>' + NewText + '</new></replaceinfile>';
  end;

  // Runs Reply on a.txt with Content; '' for Keys approves everything.
  procedure Run(const Content, Reply: string; const Keys: string = '');
  begin
    WriteTextFile(Folder + 'a.txt', Content, false);
    AgentLoop := RunScriptedTurn([Reply, '<final_answer>ok</final_answer>'], Keys = '',
      TurnResult, Printed, nsrEndOfReply, Keys);
    Report := '';
    if Length(AgentLoop.Messages) > 3 then
      Report := StringReplace(AgentLoop.Messages[3].Content, Folder, '', [rfReplaceAll]);
    AgentLoop.Free;
  end;

  procedure CheckChange(const Content, Reply, Expected, ExpectedReport: string);
  begin
    Run(Content, Reply);
    Check((FileText(Folder + 'a.txt') = Expected) and (Report = ExpectedReport),
      'change: ' + ExpectedReport + ': ' + Report);
  end;

  procedure CheckRefusal(const Content, Reply, Reason: string);
  begin
    Run(Content, Reply + '<runcode>echo ran</runcode>');
    Check((FileText(Folder + 'a.txt') = Content) and
      (Pos('Could not write file ''', Report) = 1) and (Pos(Reason, Report) > 0) and
      AnsiEndsStr(csWriteFailedMessage, Report) and (Pos('Execution logs', Printed) = 0),
      'refusal: ' + Reason + ': ' + Report);
  end;

begin
  CheckChange('1'#10'a "$x"'#10'b'#10'4'#10, ReplaceTag('a "$x"'#10'b'#10, '&lt;'#10#10'c'#10),
    '1'#10'&lt;'#10#10'c'#10'4'#10,
    'Replaced lines 2-3 of ''a.txt'' with 3 lines: it had 4 lines and has 5 now.');
  CheckChange('a'#10'b'#10'c', ReplaceTag('b'#10, ''), 'a'#10'c',
    'Deleted line 2 of ''a.txt'': it had 3 lines and has 2 now.');
  CheckChange('a'#10'x = 1;'#10, ReplaceTag(' = 1', ''), 'a'#10'x;'#10,
    'Replaced line 2 of ''a.txt'' with 1 line: it had 2 lines and has 2 now.');
  CheckChange('a'#10'b'#10'c'#10, ReplaceTag(#10'b'#10, #10'x'#10), 'a'#10'x'#10'c'#10,
    'Replaced line 2 of ''a.txt'' with 1 line: it had 3 lines and has 3 now.');
  CheckChange('a'#13#10'b'#13#10'c'#13#10, ReplaceTag('a'#10'b'#10, 'x'#10'y'#10'z'#10),
    'x'#13#10'y'#13#10'z'#13#10'c'#13#10,
    'Replaced lines 1-2 of ''a.txt'' with 3 lines: it had 3 lines and has 4 now.');
  CheckChange('end;'#10'b'#10'end;'#10, ReplaceTag('end;', 'x', ' startline="3"'),
    'end;'#10'b'#10'x'#10,
    'Replaced line 3 of ''a.txt'' with 1 line: it had 3 lines and has 3 now.');
  CheckChange('end;'#10'b'#10'end;'#10, ReplaceTag('end;', 'x', ' endline="2"'),
    'x'#10'b'#10'end;'#10,
    'Replaced line 1 of ''a.txt'' with 1 line: it had 3 lines and has 3 now.');

  // Tags on lines of their own, in one text or both.
  CheckChange('a'#10'b'#10, ReplaceTag(#10'a'#10, #10'x'#10'y'#10), 'x'#10'y'#10'b'#10,
    'Replaced line 1 of ''a.txt'' with 2 lines: it had 2 lines and has 3 now.');
  CheckChange('a'#10'b'#10'c'#10, ReplaceTag(#10'b'#10, ''), 'a'#10'c'#10,
    'Deleted line 2 of ''a.txt'': it had 3 lines and has 2 now.');
  CheckChange('a'#10'b'#10'c'#10, ReplaceTag(#10'b'#10, #10), 'a'#10'c'#10,
    'Deleted line 2 of ''a.txt'': it had 3 lines and has 2 now.');
  CheckChange('a'#10'b'#10'c'#10, ReplaceTag(#10'b'#10, 'x'), 'a'#10'x'#10'c'#10,
    'Replaced line 2 of ''a.txt'' with 1 line: it had 3 lines and has 3 now.');
  CheckChange('a'#10'  b;'#10, ReplaceTag('b;', #10'b;'#10'  c;'#10), 'a'#10'  b;'#10'  c;'#10,
    'Replaced line 2 of ''a.txt'' with 2 lines: it had 2 lines and has 3 now.');
  CheckChange('a'#10#10'b'#10, ReplaceTag(#10#10'b'#10, #10'b'#10, ' startline="2"'),
    'a'#10'b'#10,
    'Replaced lines 2-3 of ''a.txt'' with 1 line: it had 3 lines and has 2 now.');
  CheckChange(#$EF#$BB#$BF'a'#13#10'b', ReplaceTag(#13#10'a'#13#10, #13#10'x'#13#10),
    #$EF#$BB#$BF'x'#13#10'b',
    'Replaced line 1 of ''a.txt'' with 1 line: it had 2 lines and has 2 now.');
  // The last line without a line break.
  CheckChange('a'#10'b', ReplaceTag('b'#10, 'x'#10'y'#10), 'a'#10'x'#10'y',
    'Replaced line 2 of ''a.txt'' with 2 lines: it had 2 lines and has 3 now.');
  CheckChange('a'#13#10'b', ReplaceTag(#10'b'#10, ''), 'a',
    'Deleted line 2 of ''a.txt'': it had 2 lines and has 1 now.');
  CheckRefusal('a'#10'b'#10'a', ReplaceTag(#10'a'#10, #10'x'#10), 'occurs 2 times, at' +
    ' lines 1, 3');
  CheckRefusal('a'#10'  b'#10, ReplaceTag(#10'b'#10, #10'x'#10), 'occurs 0 times; the file' +
    ' is unchanged. It occurs at line 2, but not from the start of the line');

  // Both line numbers count from before the first tag.
  CheckChange('a'#10'e'#10'b'#10'e'#10, ReplaceTag('a'#10, 'a'#10'a'#10'a'#10) +
    ReplaceTag('e', 'x', ' startline="2"') + ReplaceTag('e', 'y',
    ' startline="4" endline="4"'), 'a'#10'a'#10'a'#10'x'#10'b'#10'y'#10,
    'Replaced line 1 of ''a.txt'' with 3 lines: it had 4 lines and has 6 now.'#10 +
    'Replaced line 4 of ''a.txt'' with 1 line: it had 6 lines and has 6 now.'#10 +
    'Replaced line 6 of ''a.txt'' with 1 line: it had 6 lines and has 6 now.');
  Run('a'#10'b'#10'c'#10, ReplaceTag('a'#10, '') + ReplaceTag('c', 'x', ' startline="2"'));
  Check(Pos('the old text starts at line 2, not at startline 1; the file is unchanged.' +
    ' The changes before it in this response moved line 2 to line 1', Report) > 0,
    'a wrong line behind a change: ' + Report);

  CheckRefusal('a'#10'b'#10'a'#10, ReplaceTag('a', 'x'), 'the old text occurs 2 times,' +
    ' at lines 1, 3; the file is unchanged. Give a longer old text, or add startline="N"');
  CheckRefusal('aa'#10, ReplaceTag('a', 'x', ' startline="1"'), 'occurs 2 times');
  CheckRefusal('a'#10#9'b'#10, ReplaceTag('a'#10'  b', 'x'), 'occurs 0 times; the file is' +
    ' unchanged. Only blanks differ: line 2 of the file is ''\tb'', line 2 of the old' +
    ' text is ''  b''');
  CheckRefusal('a'#10'b'#10, ReplaceTag('b', 'x', ' startline="1"'),
    'the old text starts at line 2, not at startline 1; the file is unchanged');
  CheckRefusal('a'#10'b'#10'c'#10, ReplaceTag('a'#10'b', 'x', ' startline="1" endline="1"'),
    'the old text at line 1 ends at line 2, behind endline 1');
  CheckRefusal('a'#10, ReplaceTag('', 'x'), 'the old text is empty');
  CheckRefusal('a'#10, ReplaceTag('a', 'a'), 'are the same');
  CheckRefusal('a'#10'b'#10, ReplaceTag('a'#10, 'x'), 'would join two lines');
  CheckRefusal('a'#10'x b'#10'c'#10, ReplaceTag('b'#10, ''), 'inside line 2');
  CheckRefusal('a'#10, ReplaceTag('a', 'x</new>'), 'once each and nothing else');
  CheckRefusal('a'#10, ReplaceTag('a', 'x</replaceinfile>'), 'once each and nothing else');
  CheckRefusal('a'#10, ReplaceTag('a', 'x', ' startline="one"'), 'startline="N"');
  CheckRefusal('a'#10, '<replaceinfile filename="' + Folder + 'a.txt"><old>a</old>',
    csLongReplacementAdvice);
  CheckRefusal('a'#0#10, ReplaceTag('a', 'x'), 'the file is not text');
  CheckRefusal('a'#10, ReplaceTag('a', 'x'#0), 'the new text holds a NUL byte');
  CheckRefusal('a'#10, ReplaceTag('a', 'x', '', 'none.txt'), 'there is no file');
  CheckRefusal('a'#10, ReplaceTag('a', 'x', '', 'a.txt'#0'b'), 'Could not write');
  {$IFDEF UNIX}
  CheckRefusal('a'#10, ReplaceTag('a', 'x', '', '../' + ExtractFileName(
    ExcludeTrailingPathDelimiter(Folder))), 'is not a regular file');
  FpSymlink('a.txt', PChar(Folder + 'link'));
  FpChmod(Folder + 'a.txt', &751);
  CheckChange('a'#10, ReplaceTag('a', 'x', '', 'link'), 'x'#10,
    'Replaced line 1 of ''link'' with 1 line: it had 1 line and has 1 now.');
  Check(FpReadLink(Folder + 'link') = 'a.txt', 'a symbolic link stays one');
  FpLink(Folder + 'a.txt', PChar(Folder + 'hard'));
  Run('long'#10'text'#10, ReplaceTag('long'#10, ''));
  Check((FileText(Folder + 'hard') = 'text'#10) and (FileText(Folder + 'a.txt') = 'text'#10),
    'a hard link stays one: ' + Report);
  SysUtils.DeleteFile(Folder + 'hard');
  {$ENDIF}

  // In the order of the reply, but behind <savetofile>.
  CheckChange('a'#10, ReplaceTag('a', 'b') + '<appendtofile filename="' + Folder +
    'a.txt">a'#10'</appendtofile>' + ReplaceTag('a', 'c') + ReplaceTag('d', 'e', '',
    'b.txt') + '<savetofile filename="' + Folder + 'b.txt">d</savetofile>' +
    '<runcode>cat "' + Folder + 'b.txt"</runcode>', 'b'#10'c'#10,
    'Created ''b.txt'' (1 line).'#10 +
    'Replaced line 1 of ''a.txt'' with 1 line: it had 1 line and has 1 now.'#10 +
    'Appended to ''a.txt'': it had 1 line and has 2 now.'#10 +
    'Replaced line 2 of ''a.txt'' with 1 line: it had 2 lines and has 2 now.'#10 +
    'Replaced line 1 of ''b.txt'' with 1 line: it had 1 line and has 1 now.'#10 +
    'Execution logs:'#10'e'#10'Exit code: 0');
  Run('a'#10'b'#10, ReplaceTag('a', 'x') + ReplaceTag('a', 'y') + ReplaceTag('b', 'z') +
    '<final_answer>early</final_answer>');
  Check((FileText(Folder + 'a.txt') = 'x'#10'b'#10) and (Pos('Replaced line 1', Report) = 1)
    and (Pos(#10'Could not write file ''a.txt'' from <replaceinfile>: the old text' +
    ' occurs 0 times', Report) > 0) and
    (Pos(#10'Not attempted: <replaceinfile> ''a.txt''.'#10, Report) > 0),
    'nothing runs after a failed replacement: ' + Report);

  Run('1'#10'2'#10'3'#10'4'#10'5'#10'6'#10'7'#10, ReplaceTag('3'#10'4'#10'5'#10,
    '3'#10'x'#27#10'y'#10'5'#10), 'y');
  Check((Pos('Approval required: REPLACEINFILE', Printed) > 0) and
    (Pos(LineEnding + ' 2'#10' 3'#10'-4'#10'+x\x1b'#10'+y'#10' 5'#10' 6' + LineEnding +
    'Note: the whole content holds 1 real', Printed) > 0) and (Pos('Write target: ' +
    Folder + 'a.txt' + LineEnding + 'Replaces lines 3-5 with 4 lines: the file has 7' +
    ' lines and will have 8' + LineEnding, Printed) > 0), 'approval of a change: ' + Printed);
  Run('a'#13#10'b', ReplaceTag('b', 'c'#10), 'n');
  Check((FileText(Folder + 'a.txt') = 'a'#13#10'b') and (TurnResult = ntrNotApproved) and
    (Pos(LineEnding + ' a'#10'-b'#10'\ no line break at the end of the file'#10'+c' +
    LineEnding, Printed) > 0) and (Pos('will have 2, with CRLF line breaks', Printed) > 0),
    'a rejected change of a file with CRLF: ' + Printed);
  Run('a b'#10, ReplaceTag('a b', 'a'#$C2#$A0'b'), 'n');
  Check((Pos('-a b'#10'+a\xa0b'#10'\ only blanks or hidden characters differ, first' +
    ' ''a b'' and ''a\xa0b''', Printed) > 0), 'blanks that look alike: ' + Printed);
  Run(#9'a'#10, ReplaceTag(#9'a', '  a'), 'n');
  Check(Pos('differ, first ''\ta'' and ''  a''', Printed) > 0, 'a tab and spaces: ' + Printed);
  Run('a'#10, ReplaceTag('a'#10, DupeString('b'#10, 50)), 'fy');
  Check((Pos('+b' + LineEnding + '... (hidden: 32 characters, 11 more lines, press ''f''',
    Printed) > 0) and (Pos('Replaces line 1 with 50 lines:', Printed) > 0),
    'a long change is cut after 40 lines: ' + Printed);
end;

// Writes Content into FileName, then approves.
type
  TNCChangingApproval = class(TNCApproval)
  private
    FFileName, FContent: string;
  public
    function Approved(const TagType, Content: string; const WriteTarget: string = '';
      const Change: string = ''): boolean; override;
  end;

function TNCChangingApproval.Approved(const TagType, Content: string;
  const WriteTarget, Change: string): boolean;
begin
  WriteTextFile(FFileName, FContent, false);
  Result := true;
end;

// Text that a file quotes neither runs nor cuts the file.
procedure TestQuotedTags(const Folder: string);
const
  csQuoted = #10'<runcode>echo ran >ran</runcode>'#10'tail'#10;
var
  Kind: TNCFileTagKind;
  AutoApprove: boolean;
  Shape, Opening, TextStart, TextEnd, Closing, Reply, Report, Printed, FileName,
    ShownName: string;
  AgentLoop: TNCAgentLoop;
  TurnResult: TNCTurnResult;
begin
  for Kind := Low(TNCFileTagKind) to High(TNCFileTagKind) do
  begin
    FileName := Folder + csTagNames[Kind];
    Opening := '<' + csTagNames[Kind] + ' filename="' + FileName + '">';
    TextStart := '';
    TextEnd := '';
    if Kind = ntkReplaceInFile then
    begin
      TextStart := '<old>a</old><new>';
      TextEnd := '</new>';
    end;
    Closing := TextEnd + '</' + csTagNames[Kind] + '>';
    for Shape in TStringArray.Create(csQuoted, #10'tail'#10,
      #10'<runcode>echo ran >ran; :'#10, #10'<final_answer>early</final_answer>'#10'tail') do
      for AutoApprove in boolean do
      begin
        WriteTextFile(FileName, 'a'#10, false);
        // In ask mode every question gets a yes.
        Reply := Opening + TextStart + 'doc ' + Closing + StringReplace(Shape, '>ran',
          '>"' + Folder + 'ran"', []) + Closing + '<runcode>echo ran >"' + Folder +
          'ran"</runcode>';
        AgentLoop := RunScriptedTurn([Reply, '<final_answer>ok</final_answer>'],
          AutoApprove, TurnResult, Printed, nsrEndOfReply, 'yyyy');
        Report := '';
        if Length(AgentLoop.Messages) > 3 then Report := AgentLoop.Messages[3].Content;
        ShownName := csTagNames[Kind] + ', auto-approve ' + BoolToStr(AutoApprove, 'on',
          'off') + ', ' + Trim(Shape);
        Check((FileText(FileName) = 'a'#10) and not FileExists(Folder + 'ran') and
          (AgentLoop.FinalAnswer = 'ok'), 'quoted tags change and run nothing: ' + ShownName);
        Check((Pos('Could not write file ''' + FileName, Report) = 1) and
          (Pos('Nothing of the response was written or run', Report) > 0) and
          (Pos('Approval required', Printed) = 0) and (Pos('Auto-approved', Printed) = 0),
          'quoted tags are reported and not asked for: ' + ShownName + ': ' + Report);
        AgentLoop.Free;
        DeleteFile(Folder + 'ran');
      end;

    {$IFDEF UNIX}
    // The way that the report names.
    WriteTextFile(FileName, 'a'#10, false);
    AgentLoop := RunScriptedTurn([Opening + TextStart + 'doc ' + StringReplace(Closing +
      csQuoted + Closing, '</', '<@/', [rfReplaceAll]) + Closing + '<runcode>sed -i.old' +
      ' ''s|<@/|</|g'' "' + FileName + '"</runcode>', '<final_answer>ok</final_answer>'],
      true, TurnResult, Printed);
    Check((Pos('doc ' + Closing + csQuoted + Closing, FileText(FileName)) > 0) and
      not FileExists(Folder + 'ran'), 'a file with closing tags: ' + FileText(FileName));
    AgentLoop.Free;
    {$ENDIF}
  end;

  // No file of such a reply is written.
  FileName := Folder + 'new';
  AgentLoop := RunScriptedTurn(['<savetofile filename="' + FileName + '">x</savetofile>' +
    '<appendtofile filename="' + FileName + '">y</appendtofile><runcode>true</runcode>' +
    ' Execution logs:', '<final_answer>ok</final_answer>'], true, TurnResult, Printed);
  Check((FileText(FileName) = '(no file)') and (Pos('text follows the <runcode>',
    AgentLoop.Messages[3].Content) > 0) and (Pos('Not attempted: <appendtofile>',
    AgentLoop.Messages[3].Content) > 0), 'text behind the block: ' +
    AgentLoop.Messages[3].Content);
  AgentLoop.Free;
  AgentLoop := RunScriptedTurn(['Now: <savetofile>'#10'<runcode>echo ran >"' + Folder +
    'ran"</runcode>'#10'</savetofile>', '<final_answer>ok</final_answer>'], true,
    TurnResult, Printed);
  Check(not FileExists(Folder + 'ran') and (Pos('the opening tag has to be <savetofile' +
    ' filename="path">', AgentLoop.Messages[3].Content) > 0),
    'a block in a file without a filename: ' + AgentLoop.Messages[3].Content);
  AgentLoop.Free;
end;

procedure TestChangeDuringApproval(const Folder: string);
var
  Approval: TNCChangingApproval;
  Backend: TNCScriptedBackend;
  AgentLoop: TNCAgentLoop;
begin
  WriteTextFile(Folder + 'a', 'a'#10, false);
  Backend := TNCScriptedBackend.Create(['<replaceinfile filename="a"><old>a</old><new>b' +
    '</new></replaceinfile>', '<final_answer>ok</final_answer>']);
  Approval := TNCChangingApproval.Create(nil, false);
  Approval.FFileName := Folder + 'a';
  Approval.FContent := 'a'#10'other'#10;
  AgentLoop := TNCAgentLoop.Create(Backend, Approval, '', nil);
  try
    AgentLoop.WorkingDirectory := Folder;
    AgentLoop.RunTurn('x');
    Check((FileText(Folder + 'a') = 'a'#10'other'#10) and (Pos('changed by something else',
      AgentLoop.Messages[3].Content) > 0), 'a file changed before the approval is not' +
      ' written: ' + AgentLoop.Messages[3].Content);
  finally
    AgentLoop.Free;
    Approval.Free;
    Backend.Free;
  end;
end;

// A <replaceinfile> that was shortened still has its two texts.
procedure TestShortenedReplacement();
var
  Long: TNCConversation;
  OldText, NewText: string;
  Reply: string;
begin
  Long := LongConversation(3);
  Long.Messages[2].Content := '<replaceinfile filename="a"><old>' +
    StringOfChar('o', 3000) + '</old><new>n</new></replaceinfile><runcode>ls</runcode>';
  ShortenSteps(Long, 3, 0, 0);
  Reply := Long.Messages[2].Content;
  Check((Length(Reply) < 1000) and ReadReplacedTexts(ParseReply(Reply, false).Files[0].Content,
    OldText, NewText) and (Pos('bytes of the old text left out', OldText) > 0) and
    (NewText = 'n') and AnsiEndsStr('</replaceinfile><runcode>ls</runcode>', Reply),
    'a shortened replacement: ' + Reply);
end;

{$IFDEF UNIX}
// The events of a turn in Folder, which is not the current directory.
procedure TestWorkingDirectoryAndEvents(const Folder: string);
const
  csFirstReply = 'Hi.<savetofile filename="a.txt">x</savetofile>' +
    '<runcode>pwd; cat a.txt; exit 3</runcode>';
  csSecondReply = '<savetofile filename="a.txt/b">x</savetofile>' +
    '<appendtofile filename="c">y</appendtofile>';
var
  Backend: TNCScriptedBackend;
  Approval: TNCApproval;
  Observer: TNCTurnObserver;
  CurrentDirectory, FolderName, Expected: string;
begin
  CurrentDirectory := GetCurrentDir();
  FolderName := ExcludeTrailingPathDelimiter(Folder);
  Backend := TNCScriptedBackend.Create([csFirstReply, csSecondReply,
    '<final_answer>ok</final_answer>']);
  Approval := TNCApproval.Create(nil, false);
  Observer := TNCTurnObserver.Create();
  Observer.FAgentLoop := TNCAgentLoop.Create(Backend, Approval, 'extra', nil);
  try
    Approval.AutoApprove := true;
    Check(Observer.FAgentLoop.WorkingDirectory = CurrentDirectory,
      'default working directory');
    Observer.FAgentLoop.OnEvent := @Observer.TakeEvent;
    Observer.FAgentLoop.WorkingDirectory := FolderName;
    Check(Pos('The time limit of each block is 120 seconds.'#10,
      Observer.FAgentLoop.Messages[0].Content) > 0, 'the prompt names the time limit');
    Observer.FAgentLoop.CommandTimeoutSeconds := 45;
    Check(Pos('The time limit of each block is 45 seconds.'#10,
      Observer.FAgentLoop.Messages[0].Content) > 0, 'the prompt names a new time limit');
    Check(AnsiEndsStr(' ' + FolderName + '.'#10#10'extra',
      Observer.FAgentLoop.Messages[0].Content), 'the prompt names the directory');
    Observer.FAgentLoop.RunTurn('the task');
    Expected := '|reply 1:' + csFirstReply + '|savetofile:a.txt:' + Folder +
      'a.txt:0:1|commands:pwd; cat a.txt; exit 3|output:' + FolderName + #10'x:3' +
      '|reply 2:' + csSecondReply + '|savetofile:a.txt/b:' + Folder + 'a.txt/b:' +
      IntToStr(Ord(nwrFailed)) + ':0|appendtofile:c::' +
      IntToStr(Ord(nwrNotAttempted)) + ':0' +
      '|reply 3:<final_answer>ok</final_answer>|answer:ok|end:0';
    Check(Observer.FEvents = Expected, 'events of a turn: ' + Observer.FEvents);
    Check((FileText(Folder + 'a.txt') = 'x') and (GetCurrentDir() = CurrentDirectory),
      'the current directory stays');
    Check(RunShellCommands('echo ran', 10, 1000, Folder + 'none').ExitCode = 127,
      'missing working directory');
  finally
    Observer.FAgentLoop.Free;
    Observer.Free;
    Approval.Free;
    Backend.Free;
  end;
end;

procedure TestStopDuringCommand();
var
  Backend: TNCScriptedBackend;
  Approval: TNCApproval;
  AgentLoop: TNCAgentLoop;
begin
  Backend := TNCScriptedBackend.Create([
    '<runcode>echo a; (sleep 6.5432; true); echo b</runcode>',
    '<final_answer>ok</final_answer>']);
  Approval := TNCApproval.Create(nil, false);
  AgentLoop := TNCAgentLoop.Create(Backend, Approval, '', nil);
  try
    Approval.AutoApprove := true;
    CheckDelayedStop(AgentLoop, 'stop during a command');
    Check(RunShellCommands('ps ax | grep "[s]leep 6.5432"', 10, 1000).Output = '',
      'stop kills the children of the shell');
    Check((AgentLoop.RunTurn('next') = ntrAnswered) and
      (Length(AgentLoop.Messages) = 5) and (AgentLoop.Messages[3].Content =
      'Execution logs:'#10'a'#10'The commands were stopped by the user.'#10 +
      csTurnStoppedMessage + #10#10'next'), 'the next task reports the stopped command');
  finally
    AgentLoop.Free;
    Approval.Free;
    Backend.Free;
  end;
end;

procedure TestChildProcess();
var
  Handle: cint;
  PreviousHandler: SignalHandler;
  Output: string;
begin
  Handle := FpOpen('/dev/null', O_RDONLY);
  PreviousHandler := ReplaceSignalHandler(SIGPIPE, SignalHandler(SIG_IGN));
  try
    Output := RunShellCommands('test -e /dev/fd/' + IntToStr(Handle) +
      ' && echo open; yes | head -n 1; echo ${PIPESTATUS[0]}', 10, 1000).Output;
  finally
    FpSignal(SIGPIPE, PreviousHandler);
    FpClose(Handle);
  end;
  Check(Output = 'y'#10'141'#10, 'child process: closed files, SIGPIPE: ' + Output);
end;

// A file named bash where the program and the commands run is not the shell.
procedure TestShellPath(const Folder: string);
var
  CurrentDirectory, Output: string;
begin
  WriteTextFile(Folder + 'bash', '#!/bin/sh'#10'echo planted'#10, false);
  FpChmod(Folder + 'bash', &755);
  CurrentDirectory := GetCurrentDir();
  SetCurrentDir(Folder);
  try
    Output := RunShellCommands('echo real', 10, 1000, Folder).Output;
  finally
    SetCurrentDir(CurrentDirectory);
  end;
  Check(Output = 'real'#10, 'a file named bash is not run: ' + Output);
end;
{$ENDIF}

{ TNCRecordedTransport }

constructor TNCRecordedTransport.Create(const Answers: array of string;
  ChunkLength: integer);
var
  AnswerPos: integer;
begin
  inherited Create();
  SetLength(FAnswers, Length(Answers));
  for AnswerPos := 0 to High(Answers) do FAnswers[AnswerPos] := Answers[AnswerPos];
  FChunkLength := ChunkLength;
end;

function TNCRecordedTransport.Post(const URL: string; Headers: TStrings;
  const Body: string; OnBody: TNCBodyEvent): TNCHttpAnswer;
var
  Answer: string;
  BytePos: integer;
begin
  FURL := URL;
  FHeaders := Headers.Text;
  FBody := Body;
  Insert(Body, FBodies, Length(FBodies));
  if FPostCount < Length(FAnswers) then Answer := FAnswers[FPostCount]
  else Answer := FAnswers[High(FAnswers)];
  Inc(FPostCount);
  Result.StatusCode := StrToInt(Copy2SymbDel(Answer, '|'));
  Result.RetryAfter := Copy2SymbDel(Answer, '|');
  if Result.StatusCode = 0 then
    raise ENCConnectionError.Create('connection failed');
  FHasEndedEarly := false;
  BytePos := 1;
  while (BytePos <= Length(Answer)) and not FHasEndedEarly do
  begin
    FHasEndedEarly := not OnBody(Result.StatusCode,
      Copy(Answer, BytePos, FChunkLength));
    Inc(BytePos, FChunkLength);
  end;
end;

procedure TNCRecordedTransport.Wait(Milliseconds: integer);
begin
  FWaits := FWaits + IntToStr(Milliseconds) + ' ';
end;

const
  csTestKey = 'sk-test-0123456789';

function TestOptions(Provider: TNCProvider): TNCProviderOptions;
begin
  Result := Default(TNCProviderOptions);
  Result.Provider := Provider;
  Result.Key := csTestKey;
  if Provider = npOpenAI then Result.Model := 'test-model';
  Check(CompleteProviderOptions(Result) = '', 'provider options');
end;

function RunProvider(const Options: TNCProviderOptions;
  const Messages: TNCMessages; const Answers: array of string;
  ChunkLength: integer = 7; MaxReplyTokens: integer = 0): TProviderRun;
var
  Transport: TNCRecordedTransport;
  Backend: TNCHttpBackend;
  Streamed: TNCTextCollector;
begin
  Result := Default(TProviderRun);
  Transport := TNCRecordedTransport.Create(Answers, ChunkLength);
  Backend := CreateProviderBackend(Options, Transport);
  Streamed := TNCTextCollector.Create();
  Backend.MaxReplyTokens := MaxReplyTokens;
  Backend.AvoidsReasoning := MaxReplyTokens > 0;
  Backend.IsSingleRequest := MaxReplyTokens > 0;
  try
    try
      Result.Reply := Backend.Generate(Messages, [csRunCodeClose,
        csFinalAnswerClose], @Streamed.Add);
    except
      on E: ENCBackendError do Result.Error := E.Message;
    end;
    Result.Streamed := Streamed.Text;
    Result.URL := Transport.FURL;
    Result.Headers := Transport.FHeaders;
    Result.Body := Transport.FBody;
    Result.Waits := Transport.FWaits;
    Result.PostCount := Transport.FPostCount;
    Result.HasEndedEarly := Transport.FHasEndedEarly;
    Result.InputTokens := Backend.InputTokens;
    Result.CachedTokens := Backend.CachedTokens;
    Result.CacheWriteTokens := Backend.CacheWriteTokens;
    Result.OutputTokens := Backend.OutputTokens;
  finally
    Streamed.Free;
    Backend.Free;
  end;
end;

procedure TestEventSplitter();
const
  csStream = ': comment'#10'event: a'#10'data: {"x": 1}'#10#10#10'data:é'#13#10 +
    'data: two'#13#10#13#10'id: 7'#10#10'data: last';
  csExpected = '{"x": 1}|é'#10'two|last|';
var
  CutPos, WrongCount: integer;

  function Split(const First, Second: string): string;
  var
    Splitter: TNCEventSplitter;
    Collector: TNCTextCollector;
  begin
    Collector := TNCTextCollector.Create();
    Splitter := TNCEventSplitter.Create(@Collector.AddLine);
    try
      Splitter.Add(First);
      Splitter.Add(Second);
      Splitter.Finish();
      Result := Collector.Text;
    finally
      Splitter.Free;
      Collector.Free;
    end;
  end;

begin
  WrongCount := 0;
  for CutPos := 0 to Length(csStream) do
    if Split(Copy(csStream, 1, CutPos), Copy(csStream, CutPos + 1, MaxInt)) <>
      csExpected then Inc(WrongCount);
  Check(WrongCount = 0, 'events cut at every byte');
end;

procedure TestMessageBytes();
const
  csBad = #$EF#$BF#$BD;

  function Sent(const Content: string): string;
  var
    MessageData: TJSONData;
  begin
    MessageData := MessageObject(nrUser, Content);
    Result := JSONText(MessageData, 'content');
    MessageData.Free;
  end;

begin
  Check(Sent('aé'#$E2#$82#$AC#$F0#$9F#$98#$80#10) =
    'aé'#$E2#$82#$AC#$F0#$9F#$98#$80#10, 'UTF-8 text is not changed');
  Check(Sent(#$FF'x'#$C0#$80#$ED#$A0#$80'y'#$F4#$90#$80#$80#$E2#$82) =
    csBad + 'x' + csBad + csBad + csBad + csBad + csBad + 'y' + csBad + csBad +
    csBad + csBad + csBad + csBad, 'bytes that are not UTF-8 are replaced');
end;

function OpenAIText(const Text: string): string;
begin
  Result := 'data: {"object":"chat.completion.chunk","choices":[{"index":0,' +
    '"delta":{"content":"' + Text + '"},"finish_reason":null}]}'#10#10;
end;

function OpenAIEnd(const FinishReason: string): string;
begin
  Result := 'data: {"choices":[{"index":0,"delta":{},"finish_reason":"' +
    FinishReason + '"}]}'#10#10'data: {"choices":[],"usage":{"prompt_tokens":12,' +
    '"completion_tokens":5}}'#10#10'data: [DONE]'#10#10;
end;

procedure TestOpenAIProvider();
const
  csStart = '200||: ping'#10#10'data: {"choices":[{"index":0,"delta":{"role":' +
    '"assistant","content":null,"reasoning_content":"hm","tool_calls":[]},' +
    '"finish_reason":null}],"error":null}'#10#10;
  csEscapes = '\' + 'ud83d\' + 'ude00\n\' + 'u00e9'; // an emoji, LF, e acute
var
  Options: TNCProviderOptions;
  Messages: TNCMessages;
  ProviderRun: TProviderRun;
  Request: TJSONData;
  RunCnt: integer;
begin
  Options := TestOptions(npOpenAI);
  SetLength(Messages, 2);
  Messages[0] := NCMessage(nrSystem, 'sys');
  Messages[1] := NCMessage(nrUser, 'é "q"'#10#$FF'x');
  for RunCnt := 0 to 2 do
  begin
    ProviderRun := RunProvider(Options, Messages, [csStart + OpenAIText('Olá ') +
      OpenAIText(csEscapes) + OpenAIEnd('stop')], RunCnt * 40 + 1);
    Check((ProviderRun.Error = '') and
      (ProviderRun.Reply.Text = 'Olá '#$F0#$9F#$98#$80#10'é') and
      (ProviderRun.Reply.StopReason = nsrEndOfReply) and
      (ProviderRun.Streamed = ProviderRun.Reply.Text), 'openai: recorded stream');
  end;
  Check((ProviderRun.InputTokens = 12) and (ProviderRun.OutputTokens = 5) and
    (ProviderRun.CachedTokens = 0), 'openai: token counts');
  Check((ProviderRun.URL = 'https://api.openai.com/v1/chat/completions') and
    (Pos('Authorization: Bearer ' + csTestKey, ProviderRun.Headers) > 0) and
    (Pos(csTestKey, ProviderRun.Body) = 0), 'openai: address and key');
  Request := GetJSON(ProviderRun.Body);
  Check((JSONText(Request, 'model') = 'test-model') and
    Request.FindPath('stream').AsBoolean and
    (JSONText(Request, 'messages[0].role') = 'system') and
    (JSONText(Request, 'messages[1].content') =
    'é "q"'#10#$EF#$BF#$BD'x'), 'openai: messages');
  Check((Request.Count = 4) and
    Request.FindPath('stream_options.include_usage').AsBoolean,
    'openai: the token counts are the only field nobody asked for');
  Request.Free;

  ProviderRun := RunProvider(Options, Messages, [csStart + 'data: {"choices":[],' +
    '"usage":{"prompt_tokens":2000,"completion_tokens":5,"prompt_tokens_details":' +
    '{"cached_tokens":1920}}}'#10#10'data: [DONE]'#10#10]);
  Check((ProviderRun.InputTokens = 2000) and (ProviderRun.CachedTokens = 1920) and
    (ProviderRun.CacheWriteTokens = 0), 'openai: cached tokens');
  ProviderRun := RunProvider(Options, Messages, [csStart + OpenAIEnd('stop')], 7, 40);
  Check((Pos('"max_completion_tokens" : 40', ProviderRun.Body) > 0) and
    (Pos('reasoning_effort', ProviderRun.Body) = 0),
    'openai: a short reply, without an effort nobody set');
  Options.MaxTokens := 50;
  Options.HasTemperature := true;
  Options.Temperature := 0.5;
  Options.Effort := 'high';
  ProviderRun := RunProvider(Options, Messages, [csStart + OpenAIText('cut') +
    OpenAIEnd('length')]);
  Request := GetJSON(ProviderRun.Body);
  Check((JSONCount(Request, 'max_completion_tokens', 0) = 50) and
    (Request.FindPath('temperature').AsFloat = 0.5) and
    (JSONText(Request, 'reasoning_effort') = 'high'), 'openai: optional fields');
  Request.Free;
  Check((ProviderRun.Reply.Text = 'cut') and
    (ProviderRun.Reply.StopReason = nsrTokenLimit), 'openai: token limit');
  Options.Endpoint := 'http://127.0.0.1:8080/v1';
  ProviderRun := RunProvider(Options, Messages, [csStart + OpenAIEnd('stop')]);
  Check((Pos('"max_tokens"', ProviderRun.Body) > 0) and
    (Pos('stream_options', ProviderRun.Body) = 0), 'other server: fields');

  ProviderRun := RunProvider(Options, Messages, [csStart +
    OpenAIText('<runcode>ls</run') + OpenAIText('code> more') +
    OpenAIText('never') + OpenAIEnd('stop')]);
  Check((ProviderRun.Reply.Text = '<runcode>ls</runcode>') and
    (ProviderRun.Reply.StopReason = nsrStopString) and
    (ProviderRun.Streamed = ProviderRun.Reply.Text) and
    ProviderRun.HasEndedEarly and (ProviderRun.OutputTokens = 0),
    'openai: the transfer ends when text follows a closing tag');
  ProviderRun := RunProvider(Options, Messages, [csStart +
    OpenAIText('<runcode>ls</runcode>') + OpenAIText('\n') + OpenAIEnd('stop')]);
  Check((ProviderRun.Reply.Text = '<runcode>ls</runcode>') and
    (ProviderRun.InputTokens = 12) and (ProviderRun.OutputTokens = 5),
    'openai: token counts behind a closing tag');
  ProviderRun := RunProvider(Options, Messages, [csStart +
    OpenAIText('<runcode>ls</runcode>') + 'data: {"error":{"message":"x"}}'#10#10]);
  Check((ProviderRun.Error = '') and (ProviderRun.PostCount = 1) and
    (ProviderRun.Reply.StopReason = nsrStopString),
    'openai: an error behind a closing tag leaves the reply');

  // The quotes of JSON are not in the way of a filename in single ones.
  ProviderRun := RunProvider(Options, Messages, [csStart + OpenAIText('<savetofile' +
    ' filename=''a''>x</savetofile><runcode>ls</runcode>') + OpenAIText('\n') +
    OpenAIText('tail</savetofile>') + OpenAIText('never') + OpenAIEnd('stop')]);
  Check((ProviderRun.Error = '') and AnsiEndsStr('</runcode>'#10't', ProviderRun.Reply.Text) and
    ProviderRun.HasEndedEarly, 'openai: the text behind a block that a file quotes: ' +
    ProviderRun.Reply.Text);

  ProviderRun := RunProvider(Options, Messages, [csStart + OpenAIText('a') +
    'data: {"error":{"message":"out of memory"}}'#10#10]);
  Check((ProviderRun.Error = 'openai: error during the reply: out of memory') and
    (ProviderRun.PostCount = 1), 'openai: error during the reply');
end;

function AnthropicEvent(const EventType, Fields: string): string;
begin
  Result := 'event: ' + EventType + #10'data: {"type": "' + EventType + '"' +
    Fields + '}'#10#10;
end;

function AnthropicDelta(const Delta: string): string;
begin
  Result := AnthropicEvent('content_block_delta', ', "index": 0, "delta": {' +
    Delta + '}');
end;

procedure TestAnthropicProvider();
var
  Options: TNCProviderOptions;
  Messages: TNCMessages;
  ProviderRun: TProviderRun;
  Request: TJSONData;
  StreamStart: string;

  function StreamEnd(const StopReason: string): string;
  begin
    Result := AnthropicEvent('content_block_stop', ', "index": 1') +
      AnthropicEvent('message_delta', ', "delta": {"stop_reason": "' + StopReason +
      '", "stop_details": {"category": "cyber"}}, "usage": {"output_tokens": 15}') +
      AnthropicEvent('message_stop', '');
  end;

begin
  Options := TestOptions(npAnthropic);
  SetLength(Messages, 6);
  Messages[0] := NCMessage(nrSystem, 'sys');
  Messages[1] := NCMessage(nrUser, 'one');
  Messages[2] := NCMessage(nrAssistant, '');
  Messages[3] := NCMessage(nrUser, 'two');
  Messages[4] := NCMessage(nrAssistant, 'three');
  Messages[5] := NCMessage(nrUser, 'four');
  StreamStart := '200||' + AnthropicEvent('message_start', ', "message":' +
    ' {"content": [], "usage": {"input_tokens": 25, "output_tokens": 1}}') +
    AnthropicEvent('content_block_start', ', "index": 0, "content_block": {"type":' +
    ' "thinking", "thinking": ""}') + AnthropicEvent('ping', '') +
    AnthropicDelta('"type": "thinking_delta", "thinking": "a</runcode>"') +
    AnthropicDelta('"type": "signature_delta", "signature": "Eq"') +
    AnthropicDelta('"type": "input_json_delta", "partial_json": "{"') +
    AnthropicEvent('new_event_type', '') +
    AnthropicDelta('"type": "text_delta", "text": "Hel"') +
    AnthropicDelta('"type": "text_delta", "text": "lo é"');

  ProviderRun := RunProvider(Options, Messages,
    [StreamStart + StreamEnd('end_turn')], 1);
  Check((ProviderRun.Error = '') and (ProviderRun.Reply.Text = 'Hello é') and
    (ProviderRun.Reply.StopReason = nsrEndOfReply), 'anthropic: recorded stream');
  Check((ProviderRun.InputTokens = 25) and (ProviderRun.OutputTokens = 15),
    'anthropic: token counts');
  Check((ProviderRun.URL = 'https://api.anthropic.com/v1/messages') and
    (Pos('x-api-key: ' + csTestKey, ProviderRun.Headers) > 0) and
    (Pos('anthropic-version: 2026-10-21', ProviderRun.Headers) > 0) and
    (Pos(csTestKey, ProviderRun.Body) = 0), 'anthropic: address, version, key');
  Request := GetJSON(ProviderRun.Body);
  Check((JSONText(Request, 'model') = 'claude-opus-5-6') and
    (JSONText(Request, 'output_config.effort') = 'medium') and
    (JSONCount(Request, 'max_tokens', 0) = 128000) and (Request.Count = 7),
    'anthropic: default model, effort and token limit');
  Check((JSONText(Request, 'system[0].text') = 'sys') and
    (Request.FindPath('messages').Count = 3) and
    (JSONText(Request, 'messages[0].role') = 'user') and
    (JSONText(Request, 'messages[0].content') = 'one' + LineEnding + LineEnding +
    'two') and (JSONText(Request, 'messages[1].role') = 'assistant') and
    (JSONText(Request, 'messages[2].content') = 'four'),
    'anthropic: system field, merged roles, no empty message');
  Request.Free;
  ProviderRun := RunProvider(Options, Messages, [StreamStart + StreamEnd('end_turn')],
    7, 40);
  Request := GetJSON(ProviderRun.Body);
  Check((JSONText(Request, 'output_config.effort') = 'low') and
    (JSONCount(Request, 'max_tokens', 0) = 40), 'anthropic: a short reply with low effort');
  Check((Pos('cache_control', ProviderRun.Body) = 0) and
    (JSONText(Request, 'system') = 'sys'), 'anthropic: a single request is not cached');
  Request.Free;

  Options.Effort := 'low';
  Options.MaxTokens := 50;
  ProviderRun := RunProvider(Options, Messages,
    [StreamStart + StreamEnd('max_tokens')]);
  Request := GetJSON(ProviderRun.Body);
  Check((JSONText(Request, 'output_config.effort') = 'low') and
    (JSONCount(Request, 'max_tokens', 0) = 50) and
    (ProviderRun.Reply.StopReason = nsrTokenLimit),
    'anthropic: given effort and token limit');
  Request.Free;
  Options.Effort := csOmittedEffort;
  Check(CompleteProviderOptions(Options) = '', '--effort omit');
  ProviderRun := RunProvider(Options, Messages, [StreamStart + StreamEnd('end_turn')]);
  Check((ProviderRun.Error = '') and (Pos('output_config', ProviderRun.Body) = 0) and
    (Pos('effort', ProviderRun.Body) = 0), 'anthropic: no effort field');
  ProviderRun := RunProvider(Options, Messages, [StreamStart +
    StreamEnd('model_context_window_exceeded')]);
  Check(ProviderRun.Reply.StopReason = nsrContextFull, 'anthropic: context full');
  ProviderRun := RunProvider(Options, Messages, [StreamStart + StreamEnd('refusal')]);
  Check(ProviderRun.Error = 'anthropic: the model declined to answer (cyber)',
    'anthropic: refusal');
  ProviderRun := RunProvider(Options, Messages, [StreamStart + AnthropicEvent(
    'error', ', "error": {"type": "overloaded_error", "message": "Overloaded"}')]);
  Check((ProviderRun.Error = 'anthropic: error during the reply: Overloaded') and
    (ProviderRun.PostCount = 1), 'anthropic: error during the reply');
  ProviderRun := RunProvider(Options, Messages, ['200||' + AnthropicEvent(
    'message_start', ', "message": {"usage": {"input_tokens": 9,' +
    ' "cache_read_input_tokens": 100, "cache_creation_input_tokens": null}}') +
    AnthropicEvent('error', ', "error": {"type": "overloaded_error"}'),
    StreamStart + StreamEnd('end_turn')]);
  Check((ProviderRun.InputTokens = 25) and (ProviderRun.CachedTokens = 0),
    'anthropic: a retry does not add the counts of the failed request');
  ProviderRun := RunProvider(Options, Messages, [StreamStart + AnthropicEvent(
    'message_delta', ', "usage": {"input_tokens": 30, "cache_read_input_tokens": 400,' +
    ' "cache_creation_input_tokens": 50, "output_tokens": 6}') +
    AnthropicEvent('message_stop', '')]);
  Check((ProviderRun.InputTokens = 480) and (ProviderRun.CachedTokens = 400) and
    (ProviderRun.CacheWriteTokens = 50), 'anthropic: counts at the end of the stream');
  ProviderRun := RunProvider(Options, Messages, ['200||' + AnthropicEvent(
    'error', ', "error": {"type": "overloaded_error", "message": "Overloaded"}'),
    StreamStart + StreamEnd('end_turn')]);
  Check((ProviderRun.Reply.Text = 'Hello é') and (ProviderRun.PostCount = 2),
    'anthropic: overload before any text is retried');
  ProviderRun := RunProvider(Options, Messages, [StreamStart +
    AnthropicDelta('"type": "text_delta", "text": "<runcode>ls</runcode>x"') +
    StreamEnd('end_turn')]);
  Check((ProviderRun.Reply.Text = 'Hello é<runcode>ls</runcode>') and
    (ProviderRun.Reply.StopReason = nsrStopString) and ProviderRun.HasEndedEarly,
    'anthropic: the transfer ends at a closing tag');
end;

procedure TestProviderErrors();
const
  csBusy = '|{"error":{"message":"slow down"}}';
var
  Options: TNCProviderOptions;
  ProviderRun: TProviderRun;
  GoodAnswer: string;
begin
  Options := TestOptions(npOpenAI);
  GoodAnswer := '200||' + OpenAIText('ok') + OpenAIEnd('stop');
  ProviderRun := RunProvider(Options, nil, ['401||{"error":{"message":"Bad key ' +
    csTestKey + '."}}']);
  Check((ProviderRun.Error = 'openai: status 401: Bad key [key].') and
    (ProviderRun.PostCount = 1), 'status 401: no retry, key masked');
  ProviderRun := RunProvider(Options, nil, ['404||<html>']);
  Check(ProviderRun.Error = 'openai: status 404', 'error body that is not JSON');
  ProviderRun := RunProvider(Options, nil, ['429|' + csBusy]);
  Check((ProviderRun.Error = 'openai: status 429: slow down') and
    (ProviderRun.PostCount = 4) and (ProviderRun.Waits = '1000 2000 4000 '),
    'status 429: retries with a growing wait');
  ProviderRun := RunProvider(Options, nil, ['429|7' + csBusy, '504|' + csBusy, '0||',
    GoodAnswer]);
  Check((ProviderRun.Reply.Text = 'ok') and (ProviderRun.Waits = '7000 2000 4000 '),
    'Retry-After, then a reply');
  ProviderRun := RunProvider(Options, nil, ['429|3600' + csBusy]);
  Check((ProviderRun.PostCount = 1) and (ProviderRun.Error = 'openai: status 429:' +
    ' slow down (the server asks to wait 3600 seconds)'), 'long Retry-After');
  ProviderRun := RunProvider(Options, nil, ['200||' + OpenAIText('half'),
    GoodAnswer]);
  Check((ProviderRun.PostCount = 1) and (ProviderRun.Streamed = 'half') and
    (ProviderRun.Error = 'openai: the connection ended before the end of the reply'),
    'no retry after text was shown');
end;

procedure TestProviderOptions();
var
  Options: TNCProviderOptions;
  Warning: string;

  function Problem(Provider: TNCProvider; const Model, Endpoint, Key: string;
    const Effort: string = ''): string;
  begin
    Options := Default(TNCProviderOptions);
    Options.Provider := Provider;
    Options.Model := Model;
    Options.Endpoint := Endpoint;
    Options.Key := Key;
    Options.Effort := Effort;
    Result := CompleteProviderOptions(Options);
  end;

begin
  Check(Problem(npOpenAI, 'm', 'http://127.0.0.1:8080/v1/', '') = '',
    'openai: no key with --endpoint');
  Check(Options.Endpoint = 'http://127.0.0.1:8080/v1', 'endpoint without the slash');
  Check(Pos('OPENAI_API_KEY', Problem(npOpenAI, 'm', '', '')) > 0, 'openai: no key');
  Check(Pos('--model', Problem(npOpenAI, '', '', 'k')) > 0, 'openai: no model');
  Check(Pos('ANTHROPIC_API_KEY', Problem(npAnthropic, '', 'http://a', '')) > 0,
    'anthropic: no key');
  Check(Pos('http', Problem(npAnthropic, '', 'a.b', 'k')) > 0, 'endpoint scheme');
  Check(Problem(npLocal, '', '', '') = '', 'local: nothing to complete');
  Check(Pos('--effort needs', Problem(npLocal, '', '', '', 'low')) = 1,
    'local: --effort is refused');
  Check(Problem(npAnthropic, '', '', 'k', 'xhigh') = '', 'effort level');
  Check(Pos('--effort takes', Problem(npAnthropic, '', '', 'k', 'huge')) = 1,
    'unknown effort level');
  Check((Problem(npOpenAI, 'm', '', 'k') = '') and (Options.Effort = ''),
    'openai: no default effort');
  Options := TestOptions(npAnthropic);
  ResolveContextLength(Options, ' 5000 ', Warning);
  Check((Options.ContextLength = 5000) and (Warning = '') and
    (Options.ContextLengthSource = csContextLengthVariable),
    'context length of the environment');
  ResolveContextLength(Options, '7', Warning);
  Check((Options.ContextLength = 5000) and
    (Options.ContextLengthSource = csContextLengthFlag), '--context-length wins');
  Options.ContextLength := 0;
  ResolveContextLength(Options, 'x', Warning);
  Check((Options.ContextLength = 0) and (Warning <> ''), 'invalid context length');
  Options := Default(TNCProviderOptions);
  Options.ContextLength := 1;
  Check(Pos('--context-length needs', CompleteProviderOptions(Options)) = 1,
    'local: --context-length is refused');
  Options := TestOptions(npAnthropic);
  Check(Options.PromptCache = csPromptCacheOn, 'anthropic: the prompt cache is on');
  Check((Problem(npAnthropic, '', csAnthropicEndpoint + '/', 'k') = '') and
    (Options.PromptCache = csPromptCacheOn), 'the default endpoint, given');
  Check((Problem(npAnthropic, '', 'http://a', 'k') = '') and
    (Options.PromptCache = csPromptCacheOff), 'another endpoint: no prompt cache');
  Options.PromptCache := csPromptCacheHour;
  Check((CompleteProviderOptions(Options) = '') and
    (Options.PromptCache = csPromptCacheHour), 'another endpoint: --prompt-cache 1h');
  Options.PromptCache := '5m';
  Check(Pos('--prompt-cache takes', CompleteProviderOptions(Options)) = 1,
    'unknown --prompt-cache');
  Options := TestOptions(npOpenAI);
  Check(Options.PromptCache = '', 'openai: no prompt cache option');
  Options.PromptCache := csPromptCacheOff;
  Check(Pos('--prompt-cache needs', CompleteProviderOptions(Options)) = 1,
    'openai: --prompt-cache is refused');
  Options := TestOptions(npAnthropic);
  Options.HasTemperature := true;
  Check(Pos('--temperature', CompleteProviderOptions(Options)) > 0,
    'anthropic: --temperature is refused');
end;

{ TNCLoopbackServer }

constructor TNCLoopbackServer.Create(IsSilent: boolean);
var
  Address: TInetSockAddr;
  AddressLength: TSockLen;
begin
  inherited Create({CreateSuspended=}true);
  FServer := TInetServer.Create('127.0.0.1', 0);
  FIsSilent := IsSilent;
  FCommands := 'ls';
  if IsSilent then FServer.MaxConnections := 1
  else FServer.MaxConnections := 2;
  FServer.AcceptIdleTimeOut := 50;
  FServer.OnIdle := @StopWhenTerminated;
  FServer.OnConnect := @Serve;
  FServer.Listen();
  AddressLength := SizeOf(Address);
  if fpGetSockName(FServer.Socket, @Address, @AddressLength) = 0 then
    FPort := NToHs(Address.sin_port);
  Start();
end;

destructor TNCLoopbackServer.Destroy();
begin
  Terminate();
  WaitFor();
  FServer.Free;
  inherited Destroy();
end;

procedure TNCLoopbackServer.StopWhenTerminated(Sender: TObject);
begin
  if Terminated then FServer.StopAccepting();
end;

procedure TNCLoopbackServer.Execute();
begin
  FServer.StartAccepting();
end;

procedure TNCLoopbackServer.Serve(Sender: TObject; Client: TSocketStream);
const
  csLengthHeader = 'Content-Length:';
var
  Buffer: array[0..4095] of char;
  ByteCount, BodyStart, BodyLength: integer;
  Answer, Chunk, Received, Piece: string;
begin
  try
    Client.IOTimeout := 3000;
    Received := '';
    repeat
      ByteCount := Client.Read(Buffer, SizeOf(Buffer));
      if ByteCount <= 0 then exit;
      SetString(Piece, PChar(@Buffer), ByteCount);
      Received := Received + Piece;
      BodyStart := Pos(#13#10#13#10, Received) + 4;
      BodyLength := StrToIntDef(Trim(ExtractDelimited(1, Copy(Received,
        Pos(csLengthHeader, Received) + Length(csLengthHeader), 20), [#13])), MaxInt);
    until (BodyStart > 4) and (Length(Received) - BodyStart + 1 >= BodyLength);
    FRequest := Received;
    Inc(FRequestCount);
    if FIsSilent then
    begin
      FIsClosedByClient := Client.Read(Buffer, SizeOf(Buffer)) = 0;
      exit;
    end;
    if FRequestCount = 1 then
      Answer := 'HTTP/1.1 503 Busy'#13#10'Retry-After: 0'#13#10 +
        'Content-Length: 0'#13#10#13#10
    else
    begin
      Chunk := 'data: {"choices":[],"usage":{"prompt_tokens":1200,' +
        '"completion_tokens":80}}'#10#10 +
        OpenAIText('<runcode>' + FCommands + '</runcode>');
      Answer := 'HTTP/1.1 200 OK'#13#10'Transfer-Encoding: chunked'#13#10#13#10 +
        IntToHex(Length(Chunk), 1) + #13#10 + Chunk + #13#10;
    end;
    Client.WriteBuffer(Answer[1], Length(Answer));
    if FRequestCount = 2 then
      FIsClosedByClient := Client.Read(Buffer, SizeOf(Buffer)) = 0;
  finally
    Client.Free;
  end;
end;

// The real transport: request, retry, chunked reply, end at the closing tag.
procedure TestLoopbackTransfer();
var
  Server: TNCLoopbackServer;
  Options: TNCProviderOptions;
  Backend: TNCHttpBackend;
  Messages: TNCMessages;
  Reply: TNCReply;
begin
  SetLength(Messages, 1);
  Messages[0] := NCMessage(nrUser, 'hi');
  Backend := nil;
  Server := TNCLoopbackServer.Create();
  try
    Options := TestOptions(npOpenAI);
    Options.Endpoint := 'http://127.0.0.1:' + IntToStr(Server.FPort) + '/v1';
    Backend := CreateProviderBackend(Options);
    try
      Reply := Backend.Generate(Messages, [csRunCodeClose], nil);
      Server.WaitFor();
      Check((Reply.Text = '<runcode>ls</runcode>') and
        (Reply.StopReason = nsrStopString), 'loopback: reply');
      Check((Pos('POST /v1/chat/completions HTTP/1.1', Server.FRequest) = 1) and
        (Pos('Bearer ' + csTestKey, Server.FRequest) > 0) and
        (Pos('"hi"', Server.FRequest) > 0), 'loopback: request');
      Check(Server.FIsClosedByClient, 'loopback: the client closes at the tag');
    except
      on E: ENCBackendError do Check(false, 'loopback: ' + E.Message);
    end;
  finally
    Backend.Free;
    Server.Free;
  end;
end;

procedure TestStopDuringTransfer();
var
  Transport: TNCRecordedTransport;
  Server: TNCLoopbackServer;
  Options: TNCProviderOptions;
  Backend: TNCHttpBackend;
  Approval: TNCApproval;
  Observer: TNCTurnObserver;
begin
  Server := nil;
  Options := TestOptions(npOpenAI);
  Transport := TNCRecordedTransport.Create(['200||' + OpenAIText('one') +
    OpenAIText('two') + OpenAIEnd('stop')],
    {ChunkLength, ends inside the second event=}Length(OpenAIText('one')) + 20);
  Backend := CreateProviderBackend(Options, Transport);
  Approval := TNCApproval.Create(nil, false);
  Observer := TNCTurnObserver.Create();
  Observer.FAgentLoop := TNCAgentLoop.Create(Backend, Approval, '',
    @Observer.TakeText);
  try
    Observer.FStopText := 'one';
    Check((Observer.FAgentLoop.RunTurn('the task') = ntrStopped) and
      Transport.FHasEndedEarly and (Transport.FPostCount = 1) and
      (Pos('two', Observer.FShown) = 0), 'stop during a transfer');
    FreeAndNil(Observer.FAgentLoop);
    FreeAndNil(Backend);
    Server := TNCLoopbackServer.Create({IsSilent=}true);
    Options.Endpoint := 'http://127.0.0.1:' + IntToStr(Server.FPort) + '/v1';
    Backend := CreateProviderBackend(Options);
    Observer.FAgentLoop := TNCAgentLoop.Create(Backend, Approval, '', nil);
    CheckDelayedStop(Observer.FAgentLoop, 'stop while the server sends nothing');
    Server.WaitFor();
    Check(Server.FIsClosedByClient and (Server.FRequestCount = 1),
      'stop closes the connection, no retry');
  finally
    Observer.FAgentLoop.Free;
    Observer.Free;
    Approval.Free;
    Backend.Free;
    Server.Free;
  end;
end;

{$IFDEF UNIX}
// The real transport against an https server with a certificate of its own.
procedure TestUntrustedCertificate(const Folder: string);
const
  csServerCommands = 'openssl req -x509 -newkey ec -pkeyopt' +
    ' ec_paramgen_curve:prime256v1 -nodes -keyout key -out cert -days 2 -subj' +
    ' /CN=127.0.0.1 -addext subjectAltName=IP:127.0.0.1 2>/dev/null &&' +
    ' exec openssl s_server -accept 127.0.0.1:0 -key key -cert cert';
  csReady = 'ACCEPT 127.0.0.1:';
var
  Server: TProcess;
  Buffer: array[0..1023] of char;
  Output, Piece, Failure: string;
  ByteCount, PortPos: integer;
  Deadline: QWord;
  Options: TNCProviderOptions;
  Backend: TNCHttpBackend;
  Notices: TNCTextCollector;
begin
  Backend := nil;
  Notices := TNCTextCollector.Create();
  Server := TProcess.Create(nil);
  try
    Server.Executable := 'bash';
    Server.Parameters.Add('-c');
    Server.Parameters.Add(csServerCommands);
    Server.CurrentDirectory := Folder;
    Server.Options := [poUsePipes, poStderrToOutPut];
    Server.Execute();
    Output := '';
    Deadline := GetTickCount64() + 10000;
    repeat
      ByteCount := Server.Output.NumBytesAvailable;
      if ByteCount > SizeOf(Buffer) then ByteCount := SizeOf(Buffer);
      if ByteCount > 0 then ByteCount := Server.Output.Read(Buffer, ByteCount)
      else Sleep(5);
      SetString(Piece, PChar(@Buffer), ByteCount);
      Output := Output + Piece;
      PortPos := Pos(csReady, Output);
    until ((PortPos > 0) and (PosEx(#10, Output, PortPos) > 0)) or
      not Server.Running or (GetTickCount64() > Deadline);
    if PortPos = 0 then
    begin
      WriteLn('Selftest: no https check, openssl s_server did not start');
      exit;
    end;
    Delete(Output, 1, PortPos + Length(csReady) - 1);
    Options := TestOptions(npOpenAI);
    Options.Endpoint := 'https://127.0.0.1:' + Copy(Output, 1, Pos(#10, Output) - 1);
    Failure := '';
    try
      Backend := CreateProviderBackend(Options);
      Backend.OnNotice := @Notices.Add;
      Backend.Generate(nil, [csRunCodeClose], nil);
    except
      on E: ENCBackendError do Failure := E.Message;
    end;
    // "self-signed" or "self signed", as the version of OpenSSL has it.
    Check((Pos('the certificate of 127.0.0.1 is not accepted: self', Failure) > 0) and
      (Notices.Text = ''), 'https: a self-signed certificate is refused at once: ' +
      Failure);
  finally
    Backend.Free;
    if Server.Running then Server.Terminate(1);
    Server.Free;
    Notices.Free;
  end;
end;
{$ENDIF}

{ TNCScriptedTerminal }

constructor TNCScriptedTerminal.Create();
begin
  inherited Create();
  FLines := TStringList.Create();
end;

destructor TNCScriptedTerminal.Destroy();
begin
  FLines.Free;
  inherited Destroy();
end;

procedure TNCScriptedTerminal.PrintText(const S: string);
begin
  FShown := FShown + S;
end;

procedure TNCScriptedTerminal.PrintModelText(const S: string);
begin
  FShown := FShown + S;
  FModelText := FModelText + S;
end;

function TNCScriptedTerminal.ReadLine(const Prompt: string;
  out Line: string): TNCLineResult;
begin
  Line := '';
  PrintText(Prompt);
  if FLines.Count = 0 then exit(nlrEnd);
  Line := FLines[0];
  FLines.Delete(0);
  if Line = '^C' then Result := nlrInterrupted else Result := nlrLine;
end;

{ TNCScriptedSession }

constructor TNCScriptedSession.Create(const Replies: array of string;
  Provider: TNCBackend);
begin
  inherited Create();
  FBackend := Provider;
  if not Assigned(FBackend) then FBackend := TNCScriptedBackend.Create(Replies);
  FApproval := TNCApproval.Create(nil, false);
  FApproval.AutoApprove := true;
  FTerminal := TNCScriptedTerminal.Create();
  FLoop := TNCAgentLoop.Create(FBackend, FApproval, '', @FTerminal.PrintModelText);
  FRepl := TNCRepl.Create(FLoop, FBackend, FApproval, FTerminal, 'local-model');
end;

destructor TNCScriptedSession.Destroy();
begin
  FRepl.Free;
  FLoop.Free;
  FTerminal.Free;
  FApproval.Free;
  FBackend.Free;
  inherited Destroy();
end;

function TNCScriptedSession.Take(const Input: string): string;
begin
  FTerminal.FShown := '';
  FTerminal.FModelText := '';
  FRepl.TakeInput(Input);
  Result := FTerminal.FShown;
end;

function TNCScriptedSession.Content(Position: integer): string;
begin
  if Position > High(FLoop.Messages) then exit('(no message)');
  Result := FLoop.Messages[Position].Content;
end;

procedure TestSlashCommandParser();
var
  Arguments: string;
begin
  Check((ParseSlashCommand('/cd  a b ', Arguments) = nscCd) and (Arguments = 'a b'),
    'slash command with arguments');
  Check((ParseSlashCommand('/PWD', Arguments) = nscPwd) and (Arguments = ''),
    'slash command in upper case');
  Check(ParseSlashCommand('/cdx a', Arguments) = nscUnknown, 'unknown slash command');
  Check((MaskSecret('') = '(not set)') and (MaskSecret('12345678901') = '****') and
    (MaskSecret('123456789012') = '1234...9012'), 'masked keys');
end;

procedure TestReplInput();
var
  Session: TNCScriptedSession;
begin
  Session := TNCScriptedSession.Create(['<final_answer>ok</final_answer>']);
  try
    with Session do
    begin
      FTerminal.FLines.AddStrings(['first \', 'second', '', 'dropped\', '^C',
        '/nothing here', '/exit', 'not read']);
      FRepl.Run();
      Check((Length(FLoop.Messages) = 3) and (Content(1) = 'first '#10'second'),
        'a task on two lines, dropped input, no unknown command for the model');
      Check((Pos('Unknown command: /nothing.', FTerminal.FShown) > 0) and
        (Pos('Turn 1 | ', FTerminal.FShown) > 0) and
        (Pos('Session statistics', FTerminal.FShown) > 0) and
        AnsiEndsStr('Goodbye!'#10, FTerminal.FShown) and
        (FTerminal.FLines.Count = 1), '/exit ends the session');
      FTerminal.FLines.Clear();
      FTerminal.FShown := '';
      FRepl.Run();
      Check(AnsiEndsStr('Goodbye!'#10, FTerminal.FShown), 'the end of the input');
    end;
  finally
    Session.Free;
  end;
end;

procedure TestReplCommands(const Folder: string);
var
  Session: TNCScriptedSession;
  Shown, FolderName: string;
begin
  FolderName := ExcludeTrailingPathDelimiter(Folder);
  ForceDirectories(Folder + 'sub');
  Session := TNCScriptedSession.Create(['<final_answer>ok</final_answer>']);
  try
    with Session do
    begin
      Shown := Take('/help');
      Check((Pos('!!!COMMAND', Shown) > 0) and (Pos('/undo-steps [N]', Shown) > 0),
        '/help');
      Take('/cd ' + FolderName);
      Take('/cd sub');
      Check((Take('/pwd') = Folder + 'sub'#10) and
        (Pos(' ' + Folder + 'sub.', Content(0)) > 0), '/cd and /pwd');
      Check((Pos('Error', Take('/cd none')) = 1) and
        (FLoop.WorkingDirectory = Folder + 'sub'), '/cd to a missing directory');
      Check(Pos('Current model: local-model (local)', Take('/model')) = 1, '/model');
      Check(Pos('Model unchanged', Take('/model other')) = 1, '/model of a local model');
      Take('/auto-approve');
      Check(not FApproval.AutoApprove, '/auto-approve toggles');
      Take('/auto-approve on');
      Check(FApproval.AutoApprove and (Pos('Usage', Take('/auto-approve x')) = 1) and
        FApproval.AutoApprove, '/auto-approve on');
      Shown := Take('one');
      Check((Pos('Final answer:'#10'ok'#10'Turn 1 | ', Shown) > 0) and
        (Pos('| Steps: 1 | Memory: 2 steps | Auto-approve: on', Shown) > 0),
        'summary of a turn: ' + Shown);
      Take('two');
      Check((Length(FLoop.Messages) = 5) and (Content(3) = 'two'),
        'tasks share the conversation');
      Check(Pos('Turns               2'#10, Take('/show-stats')) > 0, '/show-stats');
      Take('/clear');
      Check((Length(FLoop.Messages) = 1) and (FRepl.Stats.Turns = 0) and
        (FLoop.StepCount() = 0), '/clear');
    end;
  finally
    Session.Free;
  end;
end;

{$IFDEF UNIX}
procedure TestShellEscapes(const Folder: string);
const
  csReport = '<shell>'#10'<cmd>echo $((6*7))</cmd>'#10'<output>'#10'42'#10 +
    '</output>'#10'</shell>';
var
  Session: TNCScriptedSession;
begin
  Session := TNCScriptedSession.Create(['<final_answer>ok</final_answer>']);
  try
    with Session do
    begin
      FApproval.AutoApprove := false;
      Take('/cd ' + Folder);
      Check((Take('! pwd; exit 3') = ExcludeTrailingPathDelimiter(Folder) + #10 +
        '[exit code 3]'#10) and (Length(FLoop.Messages) = 1), '!cmd');
      Take('!!echo $((6*7))');
      Check((FTerminal.FModelText = '42'#10) and (Length(FLoop.Messages) = 1),
        '!!cmd does not start a turn');
      Take('look');
      Check(Content(1) = 'look'#10 + csReport, '!!cmd goes with the next task: ' +
        Content(1));
      Take('!!!echo $((6*7))');
      Check(Content(3) = 'Analyze the output of the command above.'#10 + csReport,
        '!!!cmd is a task: ' + Content(3));
      Take('!!!');
      Check(Length(FLoop.Messages) = 5, '!!! without a command');
      ForceDirectories(Folder + 'gone');
      Take('/cd ' + Folder + 'gone');
      RemoveDir(Folder + 'gone');
      Check(Pos('gone does not exist.'#10'[exit code 127]', Take('!echo a')) > 0,
        '!cmd says that the directory is gone');
    end;
  finally
    Session.Free;
  end;
end;

// Sends SIGINT to this program from a command, as Ctrl-C would arrive.
procedure TestInterruptedTurn();
var
  Session: TNCScriptedSession;
  Shown: string;
begin
  Session := TNCScriptedSession.Create(['<runcode>echo a; kill -INT $PPID;' +
    ' sleep 7.6543</runcode>', '<final_answer>ok</final_answer>']);
  CatchInterrupts();
  try
    with Session do
    begin
      Shown := Take('work');
      Check((Pos('Stopped by the user. The conversation is kept.', Shown) > 0) and
        (Length(FLoop.Messages) = 3), 'Ctrl-C stops the turn');
      FpKill(FpGetPid(), SIGINT);
      Shown := Take('go on');
      Check((Pos('Final answer:'#10'ok', Shown) > 0) and
        (Pos(csTurnStoppedMessage, Content(3)) > 0),
        'the session goes on after Ctrl-C, also one at the prompt');
      Check(Pos('[stopped by the user]', Take('!kill -INT $PPID; sleep 7.6543')) > 0,
        'Ctrl-C stops !cmd');
    end;
  finally
    ReleaseInterrupts();
    Session.Free;
  end;
end;
{$ENDIF}

procedure TestUndoSteps();
var
  Session: TNCScriptedSession;
  Before: string;
begin
  Session := TNCScriptedSession.Create(['<runcode>echo a</runcode>',
    '<final_answer>one</final_answer>', '<runcode>echo b</runcode>']);
  try
    with Session do
    begin
      Check(Pos('No steps', Take('/undo-steps')) = 1, '/undo-steps without steps');
      Take('first');
      Check((FLoop.StepCount() = 3) and (Length(FLoop.Messages) = 5), 'steps of a turn');
      Check(Take('/undo-steps') = '  Removed: reply - <final_answer>one' +
        '</final_answer>'#10'Undone 1 step. 2 steps left.'#10, '/undo-steps');
      Check((Length(FLoop.Messages) = 4) and (FLoop.StepCount() = 2), 'one step less');
      // The next task joins the command output, and leaves it again.
      Before := Content(3);
      FLoop.MaxSteps := 1;
      Take('second');
      Check((Content(3) = Before + #10#10'second') and (Length(FLoop.Messages) = 6),
        'the task joins the user message');
      Take('/undo-steps 2');
      Check((Content(3) = Before) and (Length(FLoop.Messages) = 4),
        '/undo-steps takes a joined task out');
      Check(Pos('Usage', Take('/undo-steps 0')) = 1, '/undo-steps 0');
      Take('/undo-steps 9');
      Check((Length(FLoop.Messages) = 1) and (FLoop.StepCount() = 0),
        '/undo-steps keeps the system prompt');
    end;
  finally
    Session.Free;
  end;
end;

function ConversationText(AgentLoop: TNCAgentLoop): string;
var
  Position: integer;
begin
  Result := AgentLoop.Conversation().PendingReport;
  for Position := 1 to High(AgentLoop.Messages) do
    Result := Result + '|' + csRoleNames[AgentLoop.Messages[Position].Role] + ':' +
      AgentLoop.Messages[Position].Content;
  for Position := 0 to AgentLoop.StepCount() - 1 do
    with AgentLoop.Conversation().Steps[Position] do
      Result := Result + Format('|%d,%d,%s', [MessageCount,
        // The length of the system prompt has no use.
        LastLength * Ord(MessageCount > 1), PendingReport]);
end;

// A conversation with 'first', then ReplyCount replies that write a file and get a
// long output. The task 'second' follows reply TaskPos, in a message of its own
// when IsNewMessage.
function LongConversation(ReplyCount: integer; TaskPos: integer = 0;
  IsNewMessage: boolean = false): TNCConversation;

  procedure Add(Role: TNCRole; const Content: string; IsStep, IsJoined: boolean);
  begin
    with Result do
    begin
      if IsStep then
      begin
        SetLength(Steps, Length(Steps) + 1);
        Steps[High(Steps)].MessageCount := Length(Messages);
        Steps[High(Steps)].LastLength := Length(Messages[High(Messages)].Content);
      end;
      if IsJoined then
        Messages[High(Messages)].Content := Messages[High(Messages)].Content +
          #10#10 + Content
      else
      begin
        SetLength(Messages, Length(Messages) + 1);
        Messages[High(Messages)] := NCMessage(Role, Content);
      end;
    end;
  end;

var
  ReplyCnt: integer;
begin
  Result := Default(TNCConversation);
  SetLength(Result.Messages, 1);
  Add(nrUser, 'first', true, false);
  for ReplyCnt := 1 to ReplyCount do
  begin
    Add(nrAssistant, Format('<think>secret</think>reply %d<savetofile' +
      ' filename="f%d">%s</savetofile><runcode>ls</runcode>', [ReplyCnt, ReplyCnt,
      StringOfChar('f', 2000)]), true, false);
    if (ReplyCnt <> TaskPos) or not IsNewMessage then
      Add(nrUser, Format('output %d %s'#10'Exit code: 0', [ReplyCnt,
        StringOfChar('o', 3000)]), false, false);
    if ReplyCnt = TaskPos then Add(nrUser, 'second', true, not IsNewMessage);
  end;
end;

function Alternates(const Messages: TNCMessages): boolean;
var
  Position: integer;
begin
  Result := (Length(Messages) > 1) and (Messages[0].Role = nrSystem);
  for Position := 1 to High(Messages) do
    Result := Result and ((Messages[Position].Role = nrUser) = Odd(Position));
end;

procedure TestKeptSteps();
var
  Conversation: TNCConversation;
  LongStep, Messages: integer;
begin
  // Step 0 is the first task, the replies follow.
  Conversation := LongConversation(50);
  Messages := High(Conversation.Messages);
  LongStep := Length(Conversation.Messages[Messages].Content) +
    Length(Conversation.Messages[Messages - 1].Content);
  Check(FirstKeptStep(Conversation, High(Int64)) = 11, 'at most 40 steps stay');
  Check((FirstKeptStep(Conversation, LongStep * 3) = 48) and
    (FirstKeptStep(Conversation, LongStep * 3 - 1) = 49), 'the steps that fit stay');
  Check(FirstKeptStep(Conversation, 1) = 50, 'the last step stays');
  // The model has not seen the output of reply 5 yet.
  Check(FirstKeptStep(LongConversation(5, 5), 1) = 5,
    'the last reply stays with the task behind it');
  Check(FirstKeptStep(LongConversation(3), High(Int64)) = 1, 'no old step');
end;

// A summary for every number of kept steps, with the second task at every place.
procedure TestReplaceOldSteps();
const
  csReplyCount = 6;
  csSummaryText = #10#10 + csSummaryOpen + #10'S'#10 + csSummaryClose;
var
  Conversation: TNCConversation;
  Session: TNCScriptedSession;
  Removed: TNCMessage;
  TaskPos, TaskStep, NewMessage, FirstKept, StepPos, OldCount, KeptMessages: integer;
  Name, Start, WithTask, Failures: string;

  procedure Expect(Condition: boolean; const What: string);
  begin
    if not Condition then Failures := Failures + LineEnding + What + Name;
  end;

begin
  Failures := '';
  Session := TNCScriptedSession.Create(['ok']);
  try
    for TaskPos := 1 to csReplyCount do
      for NewMessage := 0 to 1 do
        for FirstKept := 2 to csReplyCount + 1 do
        begin
          Name := Format(' (second task after reply %d, %d, kept from step %d)',
            [TaskPos, NewMessage, FirstKept]);
          TaskStep := TaskPos + 1;
          Conversation := LongConversation(csReplyCount, TaskPos, NewMessage = 1);
          KeptMessages := Length(Conversation.Messages) -
            Conversation.Steps[FirstKept].MessageCount;
          OldStepsText(Conversation, FirstKept, OldCount);
          Expect(OldCount = FirstKept - 1 - Ord(TaskStep < FirstKept),
            'steps to summarise');
          ReplaceOldSteps(Conversation, FirstKept, 'S');
          Session.FLoop.RestoreConversation(Conversation);
          Start := 'first' + csSummaryText;
          WithTask := Start + #10#10'second';
          if TaskStep <= FirstKept then
            Expect(Session.Content(1) = WithTask, 'both tasks stay')
          else Expect(Session.Content(1) = Start, 'first message');
          if TaskStep < FirstKept then Start := WithTask;
          Expect(Alternates(Session.FLoop.Messages) and
            (Length(Session.FLoop.Messages) - 2 = KeptMessages -
            Ord((TaskStep = FirstKept) and (NewMessage = 1))), 'valid sequence');
          for StepPos := FirstKept to csReplyCount + 1 do
            Session.FLoop.UndoStep(Removed);
          Expect((Length(Session.FLoop.Messages) = 2) and
            (Session.Content(1) = Start), 'undo of the kept steps');
        end;
  finally
    Session.Free;
  end;
  Check(Failures = '', 'summary in place of old steps:' + Failures);
end;

// Turns with long outputs on a context length that a few of them fill.
procedure TestShortContext();
const
  csAnswer = '<final_answer>ok</final_answer>';
  csLongOutput = '<runcode>printf "%0*d" 9800 7; echo END</runcode>';
  csShortOutput = '<runcode>printf "%0*d" 2600 7</runcode>';
  csSummary = '<summary>S</summary>';
var
  Session: TNCScriptedSession;
  Backend: TNCScriptedBackend;
  Observer: TNCTurnObserver;
  IsLastWhole: boolean; // in every request CheckRequests saw
  Prose, Shown: string;

  procedure Start(const Replies: array of string; ContextLength: integer);
  begin
    FreeAndNil(Session);
    Session := TNCScriptedSession.Create(Replies);
    Backend := Session.FBackend as TNCScriptedBackend;
    Backend.FContextLength := ContextLength;
    Backend.FSummaryReply := csSummary;
    Session.FLoop.OnEvent := @Observer.TakeEvent;
    Observer.FEvents := '';
  end;

  procedure CheckRequests(const Name: string);
  var
    Request: TNCMessages;
    IsWithinLimit, IsValid: boolean;
  begin
    IsWithinLimit := true;
    IsValid := true;
    IsLastWhole := true;
    for Request in Backend.FRequests do
    begin
      IsWithinLimit := IsWithinLimit and (Backend.CountTokens(Request) <=
        Backend.FContextLength * csContextFraction);
      if Request[0].Role = nrUser then continue; // for a summary
      IsValid := IsValid and Alternates(Request) and
        (Pos('task', Request[1].Content) = 1);
      if Length(Request) > 2 then
        IsLastWhole := IsLastWhole and (Length(Request[High(Request)].Content) > 9800);
    end;
    Check((Session.FLoop.FinalAnswer = 'ok') and (Pos('|reduction:', Observer.FEvents) > 0),
      Name + ': reduced and answered');
    Check(IsWithinLimit and IsValid, Name + ': every request is valid and fits');
  end;

begin
  Session := nil;
  Observer := TNCTurnObserver.Create();
  try
    Start([csLongOutput, csLongOutput, csLongOutput, csLongOutput, csLongOutput,
      csLongOutput, csLongOutput, csLongOutput, csAnswer], 32768);
    Session.Take('task');
    CheckRequests('short context');
    Check(IsLastWhole, 'the last output stays whole');

    // Prose cannot be shortened, so that these steps need summaries.
    Prose := StringOfChar('p', 9000) + csLongOutput;
    Start([Prose, Prose, Prose, Prose, Prose, Prose, Prose, Prose, csAnswer], 32768);
    Session.Take('task');
    CheckRequests('short context, long replies');
    Check(Pos('|reduction:' + IntToStr(Ord(nrsSummarized)), Observer.FEvents) > 0,
      'summaries on a short context');

    // One output that, with the text before it, exceeds the share of the recent steps.
    Start([StringOfChar('p', 3000) + csLongOutput, csAnswer], 0);
    Backend.FContextLength := Session.FLoop.ContextTokens() + 3000;
    Session.Take('task');
    CheckRequests('one long output');
    Check((Pos('bytes of output left out here', Session.Content(3)) > 0) and
      (Length(Session.Content(3)) > 2 * csShortenedBytes) and
      AnsiEndsStr('END'#10'Exit code: 0', Session.Content(3)) and
      FileExists(NamedOutputFile(Session.Content(3))),
      'the last output is cut to the share and names its file');

    // A context too short to save csMinReducedBytes.
    Start([csShortOutput, csShortOutput, csShortOutput, csShortOutput, csShortOutput,
      csAnswer], 0);
    Backend.FContextLength := Session.FLoop.ContextTokens() + 3000;
    Shown := Session.Take('task');
    Check((Session.FLoop.FinalAnswer = 'ok') and
      (Pos('[context: shortened the outputs and files of ', Shown) > 0),
      'outputs are shortened on a small context');

    // A reduction between an answer without its tag and its confirmation.
    Prose := StringOfChar('p', 30000);
    Start([csLongOutput, csLongOutput, csLongOutput, csLongOutput, csLongOutput, Prose,
      csPreviousAnswerTag], 32768);
    Shown := Session.Take('task');
    Check((Session.FLoop.FinalAnswer = Prose) and
      (Pos('[context: ', Copy(Shown, Pos(Prose, Shown), Length(Prose) + 300)) > 0) and
      Alternates(Session.FLoop.Messages) and
      (Session.Content(High(Session.FLoop.Messages)) =
      csFinalAnswerOpen + Prose + csFinalAnswerClose), 'a confirmation after a reduction');

    // The model only reasons when it is asked for a summary.
    Prose := StringOfChar('p', 1500) + csShortOutput;
    Start([Prose, Prose, Prose, Prose, Prose, Prose, Prose, csAnswer], 0);
    Backend.FSummaryReply := '<think>hm';
    Backend.FContextLength := Session.FLoop.ContextTokens() + 3000;
    Shown := Session.Take('task');
    Check((Session.FLoop.FinalAnswer = 'ok') and
      (Pos(': the reply holds only reasoning]', Shown) > 0) and
      (Pos('[context: left out ', Shown) > 0), 'the turn goes on without old steps: ' + Shown);
    Check((Pos('task'#10#10 + csSummaryOpen + #10 + csLeftOutNote + #10 + csSummaryClose,
      Session.Content(1)) = 1) and Alternates(Session.FLoop.Messages) and
      (Pos('0007', Session.Content(High(Session.FLoop.Messages) - 1)) > 0),
      'a note stands for the steps, and the last output is there');
    Check((Backend.FSummaryLimit = Trunc(Backend.FContextLength * csSummaryFraction)) and
      not Backend.AvoidsReasoning and not Backend.IsSingleRequest and
      (Backend.MaxReplyTokens = 0),
      'limits of a summary request');

    // Not even the last step fits.
    Start([csLongOutput, csAnswer], 0);
    Backend.FContextLength := Session.FLoop.ContextTokens() + 1;
    Shown := Session.Take('task that is longer than what is left');
    Check((Pos('do not fit the context length of ', Shown) > 0) and
      (Pos('/clear', Shown) > 0), 'reason of a full context: ' + Shown);

    // The old steps alone are longer than the context length.
    Start([csAnswer], 0);
    Session.FLoop.RestoreConversation(LongConversation(300));
    Backend.FContextLength := 32768;
    Session.Take('/compress');
    Check((Backend.CountTokens(Backend.FRequests[0]) < 32768) and
      (Pos('bytes of the history left out here', Backend.FRequests[0][0].Content) > 0)
      and (Pos(csSummaryOpen, Session.Content(1)) > 0), 'summary request that is cut');
  finally
    Observer.Free;
    Session.Free;
  end;
end;

procedure TestReduction(const Folder: string);
const
  csAnswer = '<final_answer>ok</final_answer>';
  csSummaryReply = '<think>hm</think>Here: <summary>'#10'I wrote f1.'#10'</summary> x';
  csSummaryText = 'first'#10#10 + csSummaryOpen + #10'I wrote f1.'#10 + csSummaryClose;
var
  Session: TNCScriptedSession;
  Backend: TNCScriptedBackend;
  Observer: TNCTurnObserver;
  Before: TNCMessages;
  Tokens: integer;
  Prompt, Shown, Expected: string;

  // 50 replies, the context length so that they are Percent of the limit.
  procedure Start(const Replies: array of string; Percent: integer);
  begin
    FreeAndNil(Session);
    Session := TNCScriptedSession.Create(Replies);
    Backend := Session.FBackend as TNCScriptedBackend;
    Session.FLoop.RestoreConversation(LongConversation(50));
    Session.FLoop.OnEvent := @Observer.TakeEvent;
    Observer.FEvents := '';
    Before := Copy(Session.FLoop.Messages);
    Tokens := Session.FLoop.ContextTokens();
    if Percent > 0 then
      Backend.FContextLength := Round(Tokens / csContextFraction * 100 / Percent);
  end;

  // Whether the kept steps fill their share of the context length, not more.
  function FillsShare(): boolean;
  var
    Position, KeptTokens, StepTokens: integer;
  begin
    KeptTokens := Length('next') div csBytesPerToken;
    for Position := 2 + 2 * Observer.FReducedSteps to High(Before) do
      Inc(KeptTokens, Length(Before[Position].Content) div csBytesPerToken);
    StepTokens := (Length(Before[2].Content) + Length(Before[3].Content))
      div csBytesPerToken;
    Result := (KeptTokens <= Backend.FContextLength * csKeptFraction) and
      (KeptTokens + StepTokens + 100 > Backend.FContextLength * csKeptFraction);
  end;

  function SameMessages(FromPos, Shift: integer): boolean;
  var
    Position: integer;
  begin
    Result := High(Before) - Shift + 1 = High(Session.FLoop.Messages);
    for Position := FromPos to High(Before) - 1 do
      Result := Result and
        (Session.Content(Position - Shift) = Before[Position].Content);
  end;

begin
  Session := nil;
  Observer := TNCTurnObserver.Create();
  try
    Start([csAnswer], 90);
    Session.Take('next');
    Check(SameMessages(1, 0) and (Pos('reduction', Observer.FEvents) = 0),
      'no reduction below the limit');
    Start([csAnswer], 0);
    Session.Take('next');
    Check(SameMessages(1, 0) and (Backend.ReplyCount = 1),
      'no reduction with an unknown context length');

    Start([csAnswer], 105);
    Shown := Session.Take('next');
    Check((Backend.ReplyCount = 1) and
      (Pos(Format('|reduction:%d:%d:less|', [Ord(nrsShortened),
      Observer.FReducedSteps]), Observer.FEvents) = 1) and
      (Pos(Format('[context: shortened the outputs and files of %d steps, ',
      [Observer.FReducedSteps]), Shown) > 0), 'stage 1: ' + Observer.FEvents);
    Check((Session.Content(1) = 'first') and FillsShare() and
      SameMessages(2 + 2 * Observer.FReducedSteps, 0),
      'stage 1 leaves the first task and the recent steps');
    Check((Length(Session.Content(22)) < 700) and (Length(Session.Content(23)) < 600)
      and (Pos('bytes of the file left out here', Session.Content(22)) > 0) and
      AnsiEndsStr('</savetofile><runcode>ls</runcode>', Session.Content(22)) and
      (Pos('output 11 ooo', Session.Content(23)) = 1) and
      AnsiEndsStr('ooo'#10'Exit code: 0', Session.Content(23)),
      'stage 1 keeps head and tail');
    Expected := ConversationText(Session.FLoop);
    Session.Take('/session-save ' + Folder + 'r');
    Session.Take('/clear');
    Session.Take('/session-load ' + Folder + 'r');
    Check(ConversationText(Session.FLoop) = Expected, 'session after stage 1');

    Start([csSummaryReply, csAnswer], 200);
    Session.Take('next');
    Check((Backend.ReplyCount = 2) and (Pos(Format('|reduction:%d:%d:less' +
      '|reduction:%d:%d:less|', [Ord(nrsShortened), Observer.FReducedSteps,
      Ord(nrsSummarized), Observer.FReducedSteps]), Observer.FEvents) = 1), 'stage 2: ' + Observer.FEvents);
    Check((Session.Content(1) = csSummaryText) and FillsShare() and
      SameMessages(2 + 2 * Observer.FReducedSteps, 2 * Observer.FReducedSteps) and
      Alternates(Backend.FRequests[1]), 'stage 2 keeps the recent steps');
    Prompt := Backend.FRequests[0][0].Content;
    Check((Length(Backend.FRequests[0]) = 1) and
      (Backend.FRequests[0][0].Role = nrUser) and
      (Pos('what is still open', Prompt) > 0) and
      (Pos('<first_task>first</first_task>', Prompt) > 0) and
      (Pos('<model_output>reply 1<savetofile', Prompt) > 0) and
      (Pos('<result>output 11 ', Prompt) > 0) and
      (Pos(Format('<result>output %d ', [Observer.FReducedSteps]), Prompt) > 0) and
      (Pos(Format('output %d ', [Observer.FReducedSteps + 1]), Prompt) = 0) and
      (Pos('secret', Prompt) = 0) and AnsiEndsStr('</summary>'#10, Prompt),
      'summary prompt');

    Start(['', csAnswer], 200);
    Session.Take('next');
    Check((Pos(Format('|reduction:%d:%d:same|', [Ord(nrsFailed),
      Observer.FReducedSteps]), Observer.FEvents) > 0) and (Length(Session.FLoop.Messages) = Length(Before) + 1)
      and (Session.FLoop.FinalAnswer = 'ok'), 'the turn goes on without a summary');

    // 51 steps: the replies 1 to 10 are old.
    Start([csSummaryReply], 0);
    Shown := Session.Take('/compress');
    Check((Pos(Format('[context: summarized 10 steps, %d -> %d tokens]'#10,
      [Tokens, Session.FLoop.ContextTokens()]), Shown) = 1) and
      (Session.FLoop.StepCount() = 42) and (Session.Content(1) = csSummaryText),
      '/compress: ' + Shown);
    Check(Pos('Nothing to summarise', Session.Take('/compress')) = 1,
      '/compress with nothing to do');
    Expected := ConversationText(Session.FLoop);
    Session.Take('/session-save ' + Folder + 'r');
    Session.Take('/clear');
    Session.Take('/session-load ' + Folder + 'r');
    Check(ConversationText(Session.FLoop) = Expected, 'session after a summary');
    Session.Take('/undo-steps 40');
    Check(Session.Content(1) = csSummaryText, 'undo down to the summary');
    Check((Pos('Removed: summary - ', Session.Take('/undo-steps')) > 0) and
      (Session.Content(1) = 'first') and (Session.FLoop.StepCount() = 1),
      'undo of the summary');

    Start([csSummaryReply], 0);
    Expected := ConversationText(Session.FLoop);
    Session.FLoop.RequestStop();
    Check(Session.FLoop.Compress() and (ConversationText(Session.FLoop) = Expected)
      and not Session.FLoop.StopRequested(), 'a stopped summary changes nothing');

    Start([csAnswer], 0);
    Backend.FContextLength := Tokens * 2;
    Check(Pos(' tokens, 50%', Session.Take('/show-stats')) > 0, 'context in /show-stats');
    Check(Pos('the loaded model; --ctx', Session.Take('/show-config')) > 0,
      'context length in /show-config');
    Check(Pos('| Context: 50%'#10, Session.Take('next')) > 0, 'context in the summary');
  finally
    Observer.Free;
    Session.Free;
  end;
  Check((SummaryFromReply('I did it.') = 'I did it.') and
    (SummaryFromReply('Next: <runcode>ls</runcode>') = '') and
    (SummaryFromReply('<think>hm') = '') and
    (SummaryFromReply('<summary>I ran <runcode>ls</runcode>') =
    'I ran <runcode>ls</runcode>'), 'summary in a reply');
  Check((ContextPercentText(69, true) = #27'[32m69%'#27'[0m') and
    (ContextPercentText(70, true) = #27'[33m70%'#27'[0m') and
    (ContextPercentText(89, true) = #27'[33m89%'#27'[0m') and
    (ContextPercentText(90, true) = #27'[31m90%'#27'[0m') and
    (ContextPercentText(90, false) = '90%') and (ContextPercent(1, 3) = 33),
    'context percentage');
end;

procedure TestSessionFile(const Folder: string);
const
  csTask = 'say "é\"'#9'<b> '#1' 😀';
var
  Saved, Loaded: TNCScriptedSession;
  Expected, Shown: string;

  procedure CheckRefused(const Messages, Steps, Reason: string);
  begin
    WriteTextFile(Folder + 'bad.json', '{"version":1,"messages":[' + Messages +
      '],"steps":[' + Steps + ']}', false);
    Check((Pos('Error: ' + Reason, Loaded.Take('/session-load ' + Folder + 'bad')) = 1)
      and (ConversationText(Loaded.FLoop) = Expected), 'refused session: ' + Reason);
  end;

begin
  // The answer comes with a file, so that a report is pending.
  Saved := TNCScriptedSession.Create(['<runcode>echo a</runcode>',
    '<savetofile filename="f">x</savetofile><final_answer>one</final_answer>']);
  Loaded := TNCScriptedSession.Create(['<final_answer>two</final_answer>']);
  try
    Saved.Take('/cd ' + Folder);
    Saved.Take(csTask);
    Expected := ConversationText(Saved.FLoop);
    Check(Pos('Session saved to ' + Folder + 's.json (3 steps)',
      Saved.Take('/session-save s')) = 1, '/session-save');
    Shown := Loaded.Take('/session-load ' + Folder + 's');
    Check((Pos('Session loaded from', Shown) = 1) and (Pos('/cd ' +
      ExcludeTrailingPathDelimiter(Folder), Shown) > 0), '/session-load: ' + Shown);
    Check((ConversationText(Loaded.FLoop) = Expected) and
      (Loaded.FRepl.Stats.Turns = 1), 'a loaded session is the saved one');
    Loaded.Take('next');
    Check((Length(Loaded.FLoop.Messages) = 7) and
      (Loaded.Content(5) = 'Created ''f'' (1 line).'#10#10'next'),
      'a loaded session goes on');
    Expected := ConversationText(Loaded.FLoop);
    CheckRefused('{"role":"assistant","content":"x"}', '', 'the messages of');
    CheckRefused('{"role":"user","content":null}', '', 'the session has a message');
    CheckRefused('{"role":"user","content":"abc"}',
      '{"messages_before":1,"last_length":3},{"messages_before":1,"last_length":1}',
      'the session has an invalid step');
    Check((Pos('File not found', Loaded.Take('/session-load ' + Folder + 'none')) = 1)
      and (ConversationText(Loaded.FLoop) = Expected), 'a missing session file');
    Saved.Take('bytes '#0#$FF' end');
    Saved.Take('/session-save s');
    Check((Pos('Session loaded', Loaded.Take('/session-load ' + Folder + 's')) = 1) and
      AnsiEndsStr('bytes '#$EF#$BF#$BD#$EF#$BF#$BD' end', Loaded.Content(5)),
      'bytes that JSON cannot hold');
  finally
    Loaded.Free;
    Saved.Free;
  end;
end;

procedure TestReplProvider(const Folder: string);
var
  Session: TNCScriptedSession;
  Transport: TNCRecordedTransport;
  Shown: string;
begin
  Transport := TNCRecordedTransport.Create(['200||' +
    OpenAIText('<final_answer>ok</final_answer>') + OpenAIEnd('stop')], 1000);
  Session := TNCScriptedSession.Create([],
    CreateProviderBackend(TestOptions(npOpenAI), Transport));
  try
    with Session do
    begin
      Shown := Take('/show-config');
      Check((Pos('sk-t...6789', Shown) > 0) and (Pos(csTestKey, Shown) = 0) and
        (Pos('test-model', Shown) > 0), '/show-config masks the key');
      Take('one');
      Check(Take('/model new-model') = 'Model switched: test-model -> new-model'#10,
        '/model switches');
      Shown := Take('two');
      Check(Pos('s | Steps: 1 | In: 12 | Out: 5 | Total: 17 | Memory: ', Shown) > 0,
        'usage of a turn: ' + Shown);
      Check((Pos('"new-model"', Transport.FBody) > 0) and
        (Pos('"one"', Transport.FBody) > 0), 'the new model gets the conversation');
      Check((FLoop.TurnInputTokens > 0) and (FBackend.CountTokens(
        [FLoop.Messages[0], FLoop.Messages[1], FLoop.Messages[2],
        FLoop.Messages[3]]) = FLoop.TurnInputTokens),
        'the conversation has the tokens the server reported');
      Check(Pos('unknown', Take('/show-config')) > 0, 'unknown context length');
      Check((FLoop.TurnInputTokens > 0) and
        (FRepl.Stats.InputTokens = FLoop.TurnInputTokens * 2), 'tokens add up');
      Take('/session-save ' + Folder + 's');
      Shown := FileText(Folder + 's.json');
      Check((Pos('new-model', Shown) > 0) and (Pos(csTestKey, Shown) = 0),
        'no key in the session file');
    end;
  finally
    Session.Free;
  end;
end;

const
  csPictureLine = 'Picture 1: s.png, 60x30, sent as 60x30';

procedure SaveTestPicture(const FileName: string);
var
  Volume: TNNetVolume;
  ValuePos: integer;
begin
  Volume := TNNetVolume.Create(60, 30, 3);
  try
    for ValuePos := 0 to Volume.Size - 1 do
      Volume.FData[ValuePos] := (ValuePos * 7) mod 251;
    SaveImageFromVolumeIntoPNGFile(Volume, FileName, {pByteSamples=}true);
  finally
    Volume.Free;
  end;
end;

function TestPicture(const Name: string; Width, Height: integer): TNCPicture;
begin
  Result := Default(TNCPicture);
  Result.PNG := 'png of ' + Name;
  Result.Name := Name;
  Result.Width := Width;
  Result.Height := Height;
end;

// Two steps with one picture: Backend and an engine that gets the decoded pixels of
// every picture at every step end with the same ids and logits.
procedure TestPictureDecodes(Backend: TNCLocalBackend; Engine: TChatEngine;
  const PNGFile: string);
var
  PixelEngine: TChatEngine;
  Pixels: TNNetVolume;
  Kind: TChatAttachmentKind;
  Messages: TNCMessages;
  ChatMessages: TChatMessages;
  ReplyOptions: TChatOptions;
  Failure, PixelReply: string;
  Reply: TNCReply;
  StepCnt, DecodedBefore: integer;

  // The ids with one value for every image row, whose ids are keys of the cache.
  function CachedIds(OfEngine: TChatEngine): string;
  var
    Id: integer;
  begin
    Result := '';
    for Id in OfEngine.CachedTokens do
      if Id < 0 then Result := Result + '-1 ' else Result := Result + IntToStr(Id) + ' ';
  end;

  function CachedText(): string;
  var
    Ids: TNeuralIntegerArray;
    Id: integer;
  begin
    Ids := nil;
    for Id in Engine.CachedTokens do
      if Id >= 0 then Insert(Id, Ids, Length(Ids));
    Result := Engine.Tokenizer.Decode(Ids);
  end;

begin
  Pixels := nil;
  DecodedBefore := Backend.DecodedPictureCount;
  PixelEngine := TChatEngine.Create();
  try
    Check(PixelEngine.LoadModel(Engine.Opt, Failure), 'a second engine: ' + Failure);
    Pixels := LoadChatAttachmentFile(PNGFile, Kind);
    ReplyOptions := PixelEngine.Opt;
    ReplyOptions.PlainTextContent := true;
    Messages := [NCMessage(nrUser, 'the cat')];
    AddPictures(Messages[0].Pictures, [TestPicture('s.png', 60, 30)]);
    Messages[0].Pictures[0].PNG := FileText(PNGFile);
    for StepCnt := 1 to 2 do
    begin
      ChatMessages := MessagesForTemplate(PixelEngine.ChatFormat, Messages);
      ChatMessages[0].LeadingTokens := [PixelEngine.MMConfig.ImagePlaceholderText];
      PixelReply := PixelEngine.ChatReply(ChatMessages,
        [ChatAttachment(cakImage, Pixels)], ReplyOptions);
      Reply := Backend.Generate(Messages, [], nil);
      Check((Pos('-1 -1 ', CachedIds(Engine)) > 0) and
        (CachedIds(Engine) = CachedIds(PixelEngine)) and
        AnsiEndsStr(PixelReply, Reply.Text) and
        (Engine.LastReusedTokens = PixelEngine.LastReusedTokens) and
        (Engine.NN.GetLastLayer().Output.SumDiff(
        PixelEngine.NN.GetLastLayer().Output) = 0),
        Format('step %d: the reply to the pixels: %s', [StepCnt, CachedIds(Engine)]));
      Messages := Concat(Messages, [NCMessage(nrAssistant, Reply.Text),
        NCMessage(nrUser, 'the logs')]);
    end;
    Check(Backend.DecodedPictureCount = DecodedBefore + 1,
      'two steps decode their picture once');

    // Two pictures no PNG reader takes, one of them later dropped.
    AddPictures(Messages[4].Pictures, [TestPicture('bad.png', 60, 30),
      TestPicture('worse.png', 60, 30)]);
    Backend.Generate(Messages, [], nil);
    DecodedBefore := Backend.DecodedPictureCount;
    Backend.Generate(Messages, [], nil);
    Check((Backend.RefusedPictures = 2) and
      (Backend.InputTokens = Backend.CountTokens(Messages)) and
      (Pos('[The picture worse.png (60x30) is not attached', CachedText()) > 0) and
      (Backend.DecodedPictureCount = DecodedBefore),
      'damaged pictures become text and are tried once');
    SetLength(Messages[4].Pictures, 1);
    Backend.Generate(Messages, [], nil);
    Check(Backend.RefusedPictures = 1, 'a dropped picture is forgotten');
    Backend.Generate([NCMessage(nrUser, 'the cat')], [], nil);
    Check(Backend.RefusedPictures = 0, 'a cleared conversation leaves no picture');
  finally
    Pixels.Free;
    PixelEngine.Free;
  end;
end;

// Three steps with pictures on the vision checkpoint of a few kilobytes in
// tests/fixtures; without a source tree around the program there is none.
procedure TestLocalPictures(const Folder: string);
const
  csImageToken = '<|image_pad|>';
var
  Backend: TNCLocalBackend;
  Engine: TChatEngine;
  Arguments: TStringList;
  Options: TChatOptions;
  Messages: TNCMessages;
  Reply: TNCReply;
  Fixtures, Failure: string;
  ImageTokens, LastImageRow, TextTokens, TokenPos: integer;

  procedure CopyFixture(const Name, NewName: string);
  begin
    WriteTextFile(Folder + NewName, FileText(Fixtures + Name), false);
  end;

begin
  Fixtures := ExpandFileName(IncludeTrailingPathDelimiter(OwnDirectory()) +
    '../../../tests/fixtures/tiny_qwen3_5_vl');
  if not FileExists(Fixtures + '.safetensors') then
  begin
    WriteLn('No tests/fixtures: pictures of a local checkpoint are left out');
    exit;
  end;
  CopyFixture('.safetensors', 'model.safetensors');
  CopyFixture('_config.json', 'config.json');
  CopyFixture('_tokenizer.json', 'tokenizer.json');
  CopyFixture('_preprocessor_config.json', 'preprocessor_config.json');
  SaveTestPicture(Folder + 's.png');
  Backend := nil;
  Arguments := TStringList.Create();
  Engine := TChatEngine.Create();
  try
    Arguments.AddStrings([Folder, '--format', 'qwen3_5', '--greedy', '--fp32',
      '--cpu', '--ctx', '1024', '--max-new-tokens', '3']);
    Check(ParseArgs(Arguments, Options) and Engine.LoadModel(Options, Failure),
      'the tiny vision checkpoint loads: ' + Failure);
    if not Engine.Loaded then exit;
    Backend := TNCLocalBackend.CreateBorrowed(Engine);
    Check(Backend.TakesPictures(), 'a local checkpoint with vision takes pictures');
    SetLength(Messages, 2);
    Messages[0] := NCMessage(nrSystem, 'the rules');
    Messages[1] := NCMessage(nrUser, 'the ' + csImageToken + ' cat <|image|>');
    TextTokens := Backend.CountTokens(Messages);
    AddPictures(Messages[1].Pictures, [TestPicture('s.png', 60, 30)]);
    Messages[1].Pictures[0].PNG := FileText(Folder + 's.png');
    ImageTokens := Engine.ImagePromptTokens(60, 30, Engine.Opt);
    Check(Abs(Backend.CountTokens(Messages) - TextTokens - ImageTokens) <= 1,
      'a picture counts as the image tokens of the checkpoint');
    Reply := Backend.Generate(Messages, [], nil);
    Check((Backend.InputTokens = Backend.CountTokens(Messages)) and
      (Backend.OutputTokens > 0) and (Engine.LastEncodedAttachments = 1),
      'the checkpoint gets the picture');
    Check(not Engine.Opt.PlainTextContent, 'picture: setting of a borrowed engine');

    // The next step; its second picture is too narrow for the checkpoint.
    SetLength(Messages, 4);
    Messages[2] := NCMessage(nrAssistant, Reply.Text);
    Messages[3] := NCMessage(nrUser, 'the logs');
    AddPictures(Messages[3].Pictures, [Messages[1].Pictures[0],
      TestPicture('narrow.png', 1, 900)]);
    Backend.Generate(Messages, [], nil);
    LastImageRow := -1;
    ImageTokens := 0;
    for TokenPos := 0 to Engine.LastPromptTokens - 1 do
      if Engine.CachedTokens[TokenPos] < 0 then
      begin
        Inc(ImageTokens);
        if ImageTokens = Engine.ImagePromptTokens(60, 30, Engine.Opt) - 2 then
          LastImageRow := TokenPos;
      end;
    Check((LastImageRow >= 0) and
      (ImageTokens = 2 * (Engine.ImagePromptTokens(60, 30, Engine.Opt) - 2)),
      'the next step has both pictures');
    Check(Pos('[The picture narrow.png (1x900) is not attached',
      Engine.Tokenizer.Decode(Engine.CachedTokens[Engine.LastReusedTokens..
      High(Engine.CachedTokens)])) > 0,
      'the model is told about a picture the checkpoint cannot take');
    Check(Backend.InputTokens = Backend.CountTokens(Messages),
      'tokens of two pictures and a refused one');

    // A recurrent checkpoint resumes before the last two messages.
    SetLength(Messages, 6);
    Messages[4] := NCMessage(nrAssistant, 'the dog');
    Messages[5] := NCMessage(nrUser, 'the logs');
    Backend.Generate(Messages, [], nil);
    Check((Engine.LastReusedTokens > LastImageRow) and
      (Engine.LastEncodedAttachments = 0), Format('the third step reuses' +
      ' the pictures: %d %d', [Engine.LastReusedTokens, LastImageRow]));

    Backend.Generate([NCMessage(nrUser, 'the dog')], [], nil);
    Check(Engine.RetainedAttachmentCount() = 0,
      'a cleared conversation leaves no soft tokens');
    TestPictureDecodes(Backend, Engine, Folder + 's.png');

    // The same conversation after a change to a model that takes no pictures.
    FreeAndNil(Backend);
    FreeAndNil(Engine);
    Engine := TChatEngine.Create();
    Options.NoVision := true;
    Check(Engine.LoadModel(Options, Failure), 'the checkpoint loads without' +
      ' vision: ' + Failure);
    if not Engine.Loaded then exit;
    Backend := TNCLocalBackend.CreateBorrowed(Engine);
    Backend.Generate(Messages, [], nil);
    Check(not Backend.TakesPictures() and (Pos('the logs' + LineEnding +
      '[The picture s.png is not attached: this model takes no pictures]' +
      LineEnding + '[The picture narrow.png is not attached: this model takes no' +
      ' pictures]', Engine.Tokenizer.Decode(Engine.CachedTokens)) > 0),
      'a model without vision is told about each picture');
    Check((Backend.InputTokens = Backend.CountTokens(Messages)) and
      (Messages[3].Content = 'the logs') and (Length(Messages[3].Pictures) = 2),
      'these lines are counted, and the conversation keeps its pictures');
  finally
    Backend.Free;
    Engine.Free;
    Arguments.Free;
  end;
end;

// A block shows a picture; Answers are the two replies of the server. The body of the
// second request has the picture in message MessagePos.
procedure CheckPictureRequest(Provider: TNCProvider; const Folder: string;
  const Answers: array of string; MessagePos: integer;
  const DataPath, DataPrefix: string);
var
  Session: TNCScriptedSession;
  Transport: TNCRecordedTransport;
  Options: TNCProviderOptions;
  Request: TJSONData;
  Name, Path: string;
begin
  Name := csProviderNames[Provider] + ': ';
  Options := TestOptions(Provider);
  Options.Pictures := nswOn;
  Transport := TNCRecordedTransport.Create(Answers, 1000);
  Session := TNCScriptedSession.Create([], CreateProviderBackend(Options, Transport));
  try
    Session.Take('/cd ' + Folder);
    Session.Take('look');
    Request := GetJSON(Transport.FBody);
    try
      Path := 'messages[' + IntToStr(MessagePos) + '].content';
      Check((PictureCount(Session.FLoop.Messages) = 1) and
        (Request.FindPath(Path).Count = 2) and (JSONText(Request, Path + DataPath) =
        DataPrefix + EncodeStringBase64(Session.FLoop.Messages[3].Pictures[0].PNG)),
        Name + 'the picture is in the request');
      Check((JSONText(Request, Path + '[1].type') = 'text') and
        (JSONText(Request, Path + '[1].text') = Session.Content(3)) and
        (Pos(csPictureLine, Session.Content(3)) > 0), Name + 'the text follows');
      Check((JSONText(Request, Path + '[0].type') + JSONText(Request, Path +
        '[0].source.type') + JSONText(Request, Path + '[0].source.media_type') =
        IfThen(Provider = npAnthropic, 'imagebase64image/png', 'image_url')),
        Name + 'type of the picture');
      Check(Pos('{ "role" : "user", "content" : "look" }', Transport.FBody) > 0,
        Name + 'a message without pictures stays a string');
    finally
      Request.Free;
    end;
    Check(Pos('sent to the model (ncshow)', Session.Take('/show-config')) > 0,
      Name + '/show-config');
  finally
    Session.Free;
  end;
end;

// The whole body of a conversation without pictures.
procedure TestPlainRequests();
const
  csOpenAIBody = '{ "model" : "test-model", "stream" : true, "stream_options" :' +
    ' { "include_usage" : true }, "messages" : [{ "role" : "system", "content" :' +
    ' "sys" }, { "role" : "user", "content" : "one" }, { "role" : "user", "content" :' +
    ' "two" }, { "role" : "assistant", "content" : "three" }] }';
  csAnthropicBody = '{ "model" : "test-model", "stream" : true, "max_tokens" : 128000,' +
    ' "output_config" : { "effort" : "medium" }, %s"messages" : [{ "role" : "user",' +
    ' "content" : "one\n\ntwo" }, { "role" : "assistant", "content" : "three" }] }';
  csCachedFields = '"cache_control" : { "type" : "ephemeral"%0:s }, "system" :' +
    ' [{ "type" : "text", "text" : "sys", "cache_control" : { "type" : "ephemeral"%0:s' +
    ' } }], ';
var
  Messages: TNCMessages;
  Options: TNCProviderOptions;
begin
  SetLength(Messages, 4);
  Messages[0] := NCMessage(nrSystem, 'sys');
  Messages[1] := NCMessage(nrUser, 'one');
  Messages[2] := NCMessage(nrUser, 'two');
  Messages[3] := NCMessage(nrAssistant, 'three');
  Options := TestOptions(npOpenAI);
  Check(RunProvider(Options, Messages, ['400||{}']).Body = csOpenAIBody,
    'openai: the body without pictures');
  Options := TestOptions(npAnthropic);
  Options.Model := 'test-model';
  Check(RunProvider(Options, Messages, ['400||{}']).Body = Format(csAnthropicBody,
    [Format(csCachedFields, [''])]), 'anthropic: the body without pictures');
  Options.PromptCache := csPromptCacheHour;
  Check(RunProvider(Options, Messages, ['400||{}']).Body = Format(csAnthropicBody,
    [Format(csCachedFields, [', "ttl" : "1h"'])]), 'anthropic: --prompt-cache 1h');
  Options.PromptCache := csPromptCacheOff;
  Check(RunProvider(Options, Messages, ['400||{}']).Body = Format(csAnthropicBody,
    ['"system" : "sys", ']), 'anthropic: --prompt-cache off');
end;

// Each request of a conversation starts with the one before it, up to the end of its
// last message: that is where the cache of the provider ends.
procedure TestPromptCache();
const
  csCommand = '<runcode>echo step</runcode>';
var
  Session: TNCScriptedSession;
  Transport: TNCRecordedTransport;
  Shown: string;

  function Answer(const Text: string; InputTokens, CachedTokens,
    CacheWriteTokens: integer): string;
  begin
    Result := '200||' + AnthropicEvent('message_start', Format(', "message": {"usage":' +
      ' {"input_tokens": %d, "cache_read_input_tokens": %d,' +
      ' "cache_creation_input_tokens": %d, "output_tokens": 1}}', [InputTokens,
      CachedTokens, CacheWriteTokens])) +
      AnthropicDelta('"type": "text_delta", "text": "' + Text + '"') +
      AnthropicEvent('message_delta', ', "delta": {"stop_reason": "end_turn"},' +
      ' "usage": {"output_tokens": 10}') + AnthropicEvent('message_stop', '');
  end;

  // Whether the request Later goes on where the request Earlier ended.
  function GoesOn(Earlier, Later: integer): boolean;
  var
    Prefix: string;
  begin
    Prefix := TrimRightSet(Transport.FBodies[Earlier], [' ', ']', '}']);
    Result := (Length(Transport.FBodies[Later]) > Length(Transport.FBodies[Earlier])) and
      AnsiStartsStr(Prefix, Transport.FBodies[Later]) and
      (Pos('"cache_control"', Prefix) > 0);
  end;

begin
  // The third reply gets a reminder, and the fourth confirms it.
  Transport := TNCRecordedTransport.Create([Answer(csCommand, 3, 0, 2000),
    Answer(csCommand, 4, 2000, 100), Answer('All done.', 5, 2100, 100),
    Answer(csPreviousAnswerTag, 6, 2200, 100),
    Answer('<final_answer>ok</final_answer>', 7, 2100, 200)], 50);
  Session := TNCScriptedSession.Create([], CreateProviderBackend(
    TestOptions(npAnthropic), Transport));
  try
    Shown := Session.Take('one');
    Check(Pos('| Steps: 4 | In: 18 | Cached: 6,300 | Cache write: 2,300 | Out: 40 |' +
      ' Total: 8,658 |', Shown) > 0, 'cached tokens of a turn: ' + Shown);
    Check(Session.FLoop.FinalAnswer = 'All done.', 'cache: the turn is confirmed');
    Session.Take('two');
    Check((Length(Transport.FBodies) = 5) and GoesOn(0, 1) and GoesOn(1, 2) and
      GoesOn(2, 3), 'each step starts with the request before it');
    // The reminder and the confirmation are gone, and the reply before them changed.
    Check(GoesOn(2, 4) and not GoesOn(3, 4),
      'the next turn starts with the last request before a reminder');
    Check(Session.FLoop.ContextTokens() > 2307,
      'the context counts the cached tokens');
    Shown := Session.Take('/show-stats');
    Check((Pos('Cached tokens       8,400', Shown) > 0) and
      (Pos('Cache write tokens  2,500', Shown) > 0) and
      (Pos('Input tokens        25', Shown) > 0), 'cached tokens of a session: ' + Shown);
    Check(Pos('Prompt cache        on', Session.Take('/show-config')) > 0,
      '/show-config: prompt cache');
  finally
    Session.Free;
  end;
end;

procedure TestPictureRequests(const Folder: string);
const
  csBlock = '<runcode>ncshow s.png</runcode>';
  csAnswer = '<final_answer>ok</final_answer>';
var
  Messages: TNCMessages;
  Options: TNCProviderOptions;
  Request: TJSONData;
  Shown: string;

  function AnthropicAnswer(const Text: string): string;
  begin
    Result := '200||' + AnthropicDelta('"type": "text_delta", "text": "' + Text + '"') +
      AnthropicEvent('message_stop', '');
  end;

  function HasAdvice(const Answer: string): boolean;
  begin
    Result := Pos('--pictures off stops', RunProvider(Options, Messages,
      [Answer]).Error) > 0;
  end;

begin
  SaveTestPicture(Folder + 's.png');
  CheckPictureRequest(npAnthropic, Folder, [AnthropicAnswer(csBlock),
    AnthropicAnswer(csAnswer)], 2, '[0].source.data', '');
  CheckPictureRequest(npOpenAI, Folder, ['200||' + OpenAIText(csBlock) +
    OpenAIEnd('stop'), '200||' + OpenAIText(csAnswer) + OpenAIEnd('stop')], 3,
    '[0].image_url.url', 'data:image/png;base64,');

  Options := TestOptions(npAnthropic);
  SetLength(Messages, 2);
  Messages[0] := NCMessage(nrUser, 'one');
  Messages[1] := NCMessage(nrUser, 'two');
  Check(not HasAdvice('400||{}'), 'no advice without a picture');
  AddPictures(Messages[0].Pictures, [TestPicture('a', 1, 1)]);
  AddPictures(Messages[1].Pictures, [TestPicture('b', 1, 1)]);
  Request := GetJSON(RunProvider(Options, Messages, [AnthropicAnswer('x')]).Body);
  Check((Request.FindPath('messages').Count = 1) and
    (DecodeStringBase64(JSONText(Request, 'messages[0].content[0].source.data')) =
    'png of a') and (DecodeStringBase64(JSONText(Request,
    'messages[0].content[1].source.data')) = 'png of b') and (JSONText(Request,
    'messages[0].content[2].text') = 'one' + LineEnding + LineEnding + 'two'),
    'merged messages keep their pictures in order');
  Request.Free;
  Check(HasAdvice('400||{}') and not HasAdvice('401||{}'),
    'advice when the server refuses a picture');
  Shown := RunProvider(Options, Messages, ['400||{"error":{"message":' +
    '"cache_control: Extra inputs are not permitted"}}']).Error;
  Check((Pos('--prompt-cache off', Shown) > 0) and (Pos('--pictures', Shown) = 0),
    'advice when the server refuses the cache field: ' + Shown);

  // The cache of a request with pictures serves the next one.
  Shown := RunProvider(Options, Messages, [AnthropicAnswer('x')]).Body;
  SetLength(Messages, 4);
  Messages[2] := NCMessage(nrAssistant, 'x');
  Messages[3] := NCMessage(nrUser, 'three');
  AddPictures(Messages[3].Pictures, [TestPicture('c', 1, 1)]);
  Check(AnsiStartsStr(TrimRightSet(Shown, [' ', ']', '}']), RunProvider(Options,
    Messages, [AnthropicAnswer('x')]).Body), 'a request with pictures goes on');

  Options := TestOptions(npOpenAI);
  with CreateProviderBackend(Options, TNCRecordedTransport.Create([], 1)) do
  begin
    Check(not TakesPictures(), 'openai: no pictures by default');
    Free;
  end;
  Options := TestOptions(npAnthropic);
  with CreateProviderBackend(Options, TNCRecordedTransport.Create([], 1)) do
  begin
    Check(TakesPictures(), 'anthropic: pictures by default');
    Free;
  end;
  Options.Pictures := nswOff;
  with CreateProviderBackend(Options, TNCRecordedTransport.Create([], 1)) do
  begin
    Check(not TakesPictures(), 'anthropic: --pictures off');
    Free;
  end;
  Options := Default(TNCProviderOptions);
  Options.Pictures := nswOn;
  Check(Pos('--pictures on needs', CompleteProviderOptions(Options)) = 1,
    'local: --pictures on is refused');
end;

{$IFDEF UNIX}
// A session whose model takes pictures.
function PictureSession(const Folder: string;
  const Replies: array of string): TNCScriptedSession;
begin
  Result := TNCScriptedSession.Create(Replies);
  (Result.FBackend as TNCScriptedBackend).FTakesPictures := true;
  Result.Take('/cd ' + Folder);
end;

procedure TestPictureBlocks(const Folder: string);
const
  csAnswer = '<final_answer>ok</final_answer>';
  csThree = '<runcode>ncshow s.png s.png s.png</runcode>';
var
  Session, Loaded: TNCScriptedSession;
  Observer: TNCTurnObserver;
  Shown, Before, BlockFolder: string;

  function Pictures(MessagePos: integer): integer;
  begin
    Result := Length(Session.FLoop.Messages[MessagePos].Pictures);
  end;

begin
  SaveTestPicture(Folder + 's.png');
  Observer := TNCTurnObserver.Create();
  Session := PictureSession(Folder, ['<runcode>echo "' + csPictureLine + '"</runcode>',
    '<runcode>D="$NEURALCODER_PICTURES"; stat -c %a "$D"; mkdir "$D/1" "$D/2" other;' +
    ' echo no >"$D/1/picture.png"; ln -s "$PWD/s.png" "$D/2/picture.png";' +
    ' cp s.png other/picture.png; ln -s "$PWD/other" "$D/3";' +
    ' ncshow s.png; echo "$D" >folder</runcode>', csAnswer]);
  try
    Session.FLoop.OnEvent := @Observer.TakeEvent;
    Session.Take('look');
    Check((Pos(csPictureLine, Session.Content(3)) > 0) and (Pictures(3) = 0),
      'printed text attaches nothing');
    Check((Pictures(5) = 1) and (Session.FLoop.Messages[5].Pictures[0].Name = 's.png') and
      (Pos('700'#10'Picture 4: s.png', Session.Content(5)) > 0),
      'only the picture of ncshow is attached: ' + Session.Content(5));
    Check(Pos(':0|picture:s.png:60x30:0|', Observer.FEvents) > 0,
      'the event names the picture: ' + Observer.FEvents);
    BlockFolder := Trim(FileText(Folder + 'folder'));
    Check((BlockFolder <> '') and not DirectoryExists(BlockFolder),
      'the folder of the block is removed');
    Session.Take('/undo-steps 2');
    Check(PictureCount(Session.FLoop.Messages) = 0, 'undo removes the picture');

    Session.Take('!ncshow s.png');
    Session.Take('!!ncshow s.png');
    Session.Take('!!!ncshow s.png s.png');
    Check((Pictures(3) = 3) and (Pos(csPictureLine, Session.Content(3)) > 0),
      '!! and !!! attach pictures');
    Before := Session.Content(3);
    Session.Take('/undo-steps');
    Session.FLoop.RunTurn('more', [TestPicture('t', 9, 9)]);
    Check((Pictures(3) = 4) and (Session.Content(3) = Before + #10#10'more'),
      'a task with a picture joins the message');
    Session.Take('/undo-steps 2');
    Check((Pictures(3) = 3) and (Session.Content(3) = Before),
      'undo takes only the picture of the task out');
  finally
    Session.Free;
    Observer.Free;
  end;

  Session := PictureSession(Folder, [csThree, csThree, csThree, csAnswer]);
  Loaded := TNCScriptedSession.Create([csAnswer]);
  try
    Session.Take('look');
    Check((Pictures(3) = 0) and (Pictures(5) = 1) and (Pictures(7) = 3) and
      (PictureCount((Session.FBackend as TNCScriptedBackend).FRequests[2]) = 6) and
      (PictureCount((Session.FBackend as TNCScriptedBackend).FRequests[3]) = 4),
      'above 8 pictures the newest 4 stay');
    Check(AnsiEndsStr(#10'[No longer attached: s.png, s.png, s.png. ncshow FILE shows' +
      ' a picture again.]', Session.Content(3)), 'a note names the dropped pictures: ' +
      Session.Content(3));
    Before := Session.Content(5);
    Session.Take('/session-save p');
    Check((PictureCount(Session.FLoop.Messages) = 4) and
      (Session.Content(5) = Before), 'saving keeps the pictures of the session');
    Loaded.Take('/session-load ' + Folder + 'p');
    Shown := Loaded.Content(7);
    Check((PictureCount(Loaded.FLoop.Messages) = 0) and
      (Pos(csPictureLine, Shown) > 0) and (Pos('[No longer attached: s.png', Shown) > 0)
      and (Loaded.FLoop.StepCount() = 5), 'a loaded session has the lines only');
    Session.Take('/undo-steps 2');
    Check((Session.Content(5) = Before) and (Pictures(5) = 1) and
      (Length(Session.FLoop.Messages) = 6), 'undo after pictures were dropped');
  finally
    Loaded.Free;
    Session.Free;
  end;

  Session := PictureSession(Folder, ['<runcode>ncshow s.png; kill -INT $PPID;' +
    ' sleep 7.6543</runcode>', csAnswer]);
  CatchInterrupts();
  try
    Session.Take('look');
    Session.Take('go on');
    Check((Pos(csPictureLine, Session.Content(3)) > 0) and
      (PictureCount(Session.FLoop.Messages) = 0), 'a stopped block attaches nothing');
  finally
    ReleaseInterrupts();
    Session.Free;
  end;

  Session := TNCScriptedSession.Create(['<runcode>ncshow s.png</runcode>', csAnswer]);
  try
    Session.Take('/cd ' + Folder);
    Session.FLoop.Tools := FindTools(OwnDirectory(), [], Shown);
    Check((Pos('ncshow', Session.Content(0)) = 0) and
      (Pos('not sent', Session.Take('/show-config')) > 0),
      'the prompt has no ncshow for a model without pictures');
    Session.Take('look');
    Check((Pos('tesseract FILE stdout'#10'Exit code: 2', Session.Content(3)) > 0) and
      (Pictures(3) = 0), 'ncshow tells that the model takes no pictures');
    (Session.FBackend as TNCScriptedBackend).FTakesPictures := true;
    Session.FLoop.Tools := FindTools(OwnDirectory(), [], Shown);
    Check((Pos(#10'- ncshow: shows picture files', Session.Content(0)) > 0) and
      (Pos(#10'ncshow picture.png'#10, Session.Content(0)) > 0), 'ncshow in the prompt');
  finally
    Session.Free;
  end;
end;
{$ENDIF}

// Undoing the last Count steps takes the same number of pictures from both.
function UndoTakesSamePictures(const First, Second: TNCConversation;
  Count: integer): boolean;
var
  Loops: array[0..1] of TNCAgentLoop;
  Before: array[0..1] of integer;
  Backend: TNCScriptedBackend;
  Removed: TNCMessage;
  LoopPos: integer;
begin
  Result := true;
  Backend := TNCScriptedBackend.Create(['ok']);
  for LoopPos := 0 to 1 do
    Loops[LoopPos] := TNCAgentLoop.Create(Backend, nil, '', nil);
  Loops[0].RestoreConversation(First);
  Loops[1].RestoreConversation(Second);
  while Count > 0 do
  begin
    for LoopPos := 0 to 1 do
    begin
      Before[LoopPos] := PictureCount(Loops[LoopPos].Messages);
      Result := Result and Loops[LoopPos].UndoStep(Removed);
      Dec(Before[LoopPos], PictureCount(Loops[LoopPos].Messages));
    end;
    Result := Result and (Before[0] = Before[1]);
    Dec(Count);
  end;
  for LoopPos := 0 to 1 do Loops[LoopPos].Free;
  Backend.Free;
end;

procedure TestPicturesOfOldSteps();
var
  Conversation, Reduced: TNCConversation;
  TaskPos, FirstKept, StepCount, ExpectedCount: integer;
  IsNewMessage, IsRight: boolean;

  // One picture for each task and each report.
  procedure AddOneEach(var Target: TNCConversation);
  var
    Position: integer;
  begin
    for Position := 1 to High(Target.Messages) do
      if Target.Messages[Position].Role = nrUser then
        AddPictures(Target.Messages[Position].Pictures, [TestPicture('a', 1568, 784)]);
    for Position := 0 to High(Target.Steps) do
      with Target.Steps[Position] do
      begin
        PictureCount := Length(Target.Messages[MessageCount - 1].Pictures);
        // A second task joined the message: the picture behind the mark is its own.
        if (MessageCount > 1) and
          (LastLength < Length(Target.Messages[MessageCount - 1].Content)) then
          AddPictures(Target.Messages[MessageCount - 1].Pictures,
            [TestPicture('b', 1568, 784)]);
      end;
  end;

begin
  Check((MessageBytes([NCMessage(nrUser, 'abc')]) = 3) and
    (PictureBytes([TestPicture('a', 1092, 1092)]) = 1521 * csBytesPerToken) and
    (PictureBytes([TestPicture('a', 3840, 2160)]) = 4784 * csBytesPerToken),
    'pictures count as the documented tokens');
  for TaskPos := 1 to 4 do
    for IsNewMessage := false to true do
      for FirstKept := 2 to 5 do
      begin
        Conversation := LongConversation(4, TaskPos, IsNewMessage);
        AddOneEach(Conversation);
        Reduced := Conversation;
        IsRight := DropPictures(Reduced, 2) = PictureCount(Conversation.Messages) - 2;
        IsRight := IsRight and (PictureCount(Reduced.Messages) = 2) and
          (Length(Reduced.Steps) = 6);
        Reduced := Conversation;
        // The only old step has no report and no picture: that saves too little.
        if IsNewMessage and (TaskPos = 1) and (FirstKept = 2) then ExpectedCount := 0
        else ExpectedCount := FirstKept - 1;
        IsRight := IsRight and (ShortenSteps(Reduced, FirstKept, High(Int64)) =
          ExpectedCount) and UndoTakesSamePictures(Conversation, Reduced,
          6 - FirstKept) and
          (PictureCount(Conversation.Messages) = 6 - Ord(IsNewMessage));
        Check(IsRight, Format('pictures of shortened steps: %d %d %s',
          [TaskPos, FirstKept, BoolToStr(IsNewMessage, true)]));
        OldStepsText(Conversation, FirstKept, StepCount);
        if StepCount = 0 then continue;
        Reduced := Conversation;
        ReplaceOldSteps(Reduced, FirstKept, 'summary');
        Check(UndoTakesSamePictures(Conversation, Reduced, 6 - FirstKept),
          Format('pictures of steps kept by a summary: %d %d %s',
          [TaskPos, FirstKept, BoolToStr(IsNewMessage, true)]));
      end;
end;

procedure TestInstructions(const Folder: string);
var
  Session: TNCScriptedSession;
  Instructions, Notice: string;
begin
  Check((LoadInstructions(Folder, Notice) = '') and
    (Pos('No instruction file', Notice) = 1), 'no instruction file');
  WriteTextFile(Folder + 'CLAUDE.md', #10'use tabs'#10, false);
  Instructions := LoadInstructions(Folder, Notice);
  Check(Pos('# Content from CLAUDE.md'#10#10'<filecontent>use tabs</filecontent>',
    Instructions) > 0, 'CLAUDE.md is loaded');
  WriteTextFile(Folder + 'AGENTS.md', ' '#10, false);
  Check(LoadInstructions(Folder, Notice) = Instructions, 'an empty file is passed over');
  WriteTextFile(Folder + 'AGENTS.md', 'use blanks', false);
  Instructions := LoadInstructions(Folder, Notice);
  Check((Pos('use blanks', Instructions) > 0) and (Pos('use tabs', Instructions) = 0)
    and (Notice = 'Loaded: ' + Folder + 'AGENTS.md'), 'AGENTS.md comes first');
  Session := TNCScriptedSession.Create(['<final_answer>ok</final_answer>']);
  try
    Session.FRepl.Instructions := Instructions;
    Session.Take('one');
    Session.Take('two');
    Check((Pos(Instructions, Session.Content(1)) = 1) and
      AnsiEndsStr(#10'one', Session.Content(1)) and (Session.Content(3) = 'two'),
      'the first task holds the instructions');
    Session.Take('/clear');
    Session.Take('three');
    Check(Pos(Instructions, Session.Content(1)) = 1, 'and so after /clear');
  finally
    Session.Free;
  end;
end;

{$IFDEF UNIX}
procedure TestTools(const Folder: string);
var
  Session: TNCScriptedSession;
  Tools: TNCTools;
  Notice, Prompt, Output, OwnFolder, UserFolder, Variable: string;

  procedure SaveTool(const FileName, Commands: string);
  begin
    WriteTextFile(FileName, '#!/bin/sh'#10 + Commands + #10, false);
    FpChmod(FileName, &755);
  end;

begin
  OwnFolder := Folder + 'own/';
  UserFolder := Folder + 'user''s/';
  SaveTool(OwnFolder + 'ncgood', 'test "$1" = --describe && echo "ncgood: says hello"');
  SaveTool(OwnFolder + 'other', 'echo "no tool of NeuralCoder"');
  WriteTextFile(OwnFolder + 'ncnotes', 'not executable', false);
  SaveTool(UserFolder + 'escape', 'printf "red \033[31m\n"');
  SaveTool(UserFolder + 'fails', 'echo no; exit 2');
  SaveTool(UserFolder + 'hangs', 'sleep 30');
  SaveTool(UserFolder + 'long', 'printf "%0500d\n" 7');
  SaveTool(UserFolder + 'mine', 'echo "does my work"');
  SaveTool(UserFolder + 'ncgood', 'echo "hidden by the first one"');
  SaveTool(UserFolder + 'twolines', 'echo one; echo two');
  Tools := FindTools(OwnFolder, [UserFolder, Folder + 'none'], Notice);
  Check(ToolNames(Tools) = 'ncgood, long, mine', 'tools: ' + ToolNames(Tools));
  if Length(Tools) = 3 then
    Check((Tools[0].Description = 'says hello') and
      (Length(Tools[1].Description) = csMaxDescriptionBytes + 3) and
      (Tools[2].Description = 'does my work'), 'descriptions of the tools');
  Check((Pos('escape (--describe gives control', Notice) > 0) and
    (Pos('fails (exit code 2', Notice) > 0) and (Pos('hangs (no answer', Notice) > 0) and
    (Pos('twolines (--describe gives more', Notice) > 0) and
    (Pos('/none (not a directory)', Notice) > 0) and
    (Length(Notice.Split([#10])) = 5) and (Pos(#27, Notice) = 0),
    'notice on the tools left out: ' + Notice);
  Output := OutputWithEnvironment(['PATH=/usr/bin:/bin', csToolDirectoriesVariable +
    '=' + UserFolder + '::'], 'echo "$PATH"; mine');
  Check(Output = OwnDirectory() + ':' + UserFolder + ':/usr/bin:/bin'#10'does my work'#10,
    'PATH of the commands: ' + Output);
  Output := OutputWithEnvironment(['A=b'], 'echo "$PATH"');
  Check(AnsiEndsStr(':/usr/bin:/bin'#10, Output),
    'PATH of the commands without a PATH: ' + Output);
  Session := TNCScriptedSession.Create(['ok']);
  try
    Check(Pos('--help', Session.Content(0)) = 0, 'no program notes without tools');
    Session.FLoop.Tools := Tools;
    Session.Take('/cd ' + Folder);
    Prompt := Session.Content(0);
    Check((Pos(#10'- ncgood: says hello'#10, Prompt) > 0) and
      (Pos('PROGRAM --help', Prompt) > 0) and (Pos('twolines', Prompt) = 0) and
      (Pos('ncedit', Prompt) = 0) and
      ((Pos(#10'- tmux: ', Prompt) > 0) = IsOnSearchPath('tmux')),
      'the prompt names the tools');
    Check(Pos('ncgood, long, mine'#10, Session.Take('/show-config')) > 0,
      '/show-config lists the tools');
  finally
    Session.Free;
  end;
  SaveTool(UserFolder + 'import', 'true');
  for Variable in TStringArray.Create('DISPLAY', 'WAYLAND_DISPLAY') do
  begin
    Prompt := ResultWithEnvironment(['PATH=' + UserFolder, Variable + '=:0'],
      @NotesOnTool, csShowToolName);
    Check((Pos('import -window root "' + GetTempDir(), Prompt) > 0) and
      (Pos('- import: ', Prompt) > 0) and (Pos(#10'ncshow picture.png'#10, Prompt) > 0),
      'screenshot note with ' + Variable + ': ' + Prompt);
  end;
  Prompt := ResultWithEnvironment(['PATH=' + UserFolder, 'DISPLAY='], @NotesOnTool,
    csShowToolName);
  Check((Pos('import', Prompt) = 0) and (Pos(#10'ncshow picture.png'#10, Prompt) > 0),
    'no screenshot note without a display: ' + Prompt);
  Check(Pos('--old-text "morning" --new-text "evening" --all',
    CommandOutput('ncedit --describe')) > 0, 'ncedit describes itself with an example');
end;
{$ENDIF}

procedure TestMessageSettings();
var
  Session: TNCScriptedSession;
  Settings: TNCMessageSettings;
  Shown: string;
begin
  Session := TNCScriptedSession.Create(['ok']);
  try
    Check((Pos('ncmsg', Session.Content(0)) = 0) and
      (Pos('(not set)', Session.Take('/show-config')) > 0), 'messages are off');
    Settings := Default(TNCMessageSettings);
    Settings.AgentName := 'leader';
    SetLength(Settings.Folders, 1);
    Settings.Folders[0].Path := '/x/team';
    Session.FLoop.MessageSettings := Settings;
    Check((Pos('You are agent ''leader''', Session.Content(0)) > 0) and
      (Pos('<runcode>ncmsg new</runcode>', Session.Content(0)) > 0) and
      (Pos(LineEnding + 'ncmsg', Session.Content(0)) = 0) and
      (Pos('--folder', Session.Content(0)) = 0), 'the prompt explains the messages');
    Check((Pos('ncmsg start', Session.Content(0)) = 0) and
      (Pos('do not reach you', Session.Content(0)) > 0), 'prompt without members');
    Check(Pos('ncmsg wait --timeout 60<', Session.Content(0)) > 0, 'the wait shown');
    Session.FLoop.CommandTimeoutSeconds := 45;
    Check(Pos('ncmsg wait --timeout 22<', Session.Content(0)) > 0,
      'the wait shown ends below the time limit');
    {$IFDEF LINUX}
    Settings.MaxGroupMembers := 3;
    Settings.IsListener := true;
    Session.FLoop.MessageSettings := Settings;
    Check((Pos('up to 3 at one time', Session.Content(0)) > 0) and
      (Pos('<runcode>ncmsg start</runcode>', Session.Content(0)) > 0) and
      (Pos('do not reach you', Session.Content(0)) = 0) and
      (Pos('You work without a user', Session.Content(0)) > 0),
      'prompt of a listener that leads');
    {$ENDIF}
    SetLength(Settings.Folders, 2);
    Settings.Folders[1].Path := '/x/group';
    Session.FLoop.MessageSettings := Settings;
    Check(Pos('--folder FOLDER', Session.Content(0)) > 0, 'prompt with two folders');
    Shown := Session.Take('/show-config');
    Check((Pos('leader'#10, Shown) > 0) and (Pos('/x/team'#10, Shown) > 0) and
      (Pos('/x/group'#10, Shown) > 0), '/show-config shows name and folders: ' + Shown);
  finally
    Session.Free;
  end;
end;

procedure TNCListenerBackend.Act(const Name, Text: string);
const
  csPollerMilliseconds = 100; // several checks of the poller
var
  ReadIds: TNCReadIds;
  Messages, Resets: TNCAgentMessages;
  Warning: string;
  WaitCnt: integer;
begin
  case Name of
    'send', 'other': SendMessage(FFolder, IfThen(Name = 'send', 'boss', 'other'), 'me',
      Text);
    'look': FSeen := FSeen + FileText(FFolder + '.me.read.json') +
      FileText(FFolder + '.me.status.json');
    'new': // what ncmsg new does
    begin
      ReadIds := LoadReadIds(FFolder, 'me', Warning);
      ReadNewMessages(FFolder, 'me', ReadIds, Messages, Resets);
      SaveReadIds(FFolder, 'me', ReadIds);
    end;
    'reset':
    begin
      SendReset(FFolder, 'boss', 'me');
      for WaitCnt := 1 to 500 do
        if not StopRequested() then Sleep(10);
    end;
    'end': FListener.RequestEnd('SIGTERM');
    'fail': raise ENCBackendError.Create('no server');
  end;
  Sleep(csPollerMilliseconds);
end;

function TNCListenerBackend.Generate(const Messages: TNCMessages;
  const StopStrings: array of string; OnText: TNCTextEvent): TNCReply;
var
  Action: string;
  RequestPos: integer;
begin
  RequestPos := Length(FRequests);
  if RequestPos <= High(FActions) then
    for Action in FActions[RequestPos].Split(['|']) do
      if AnsiMatchStr(Action, ['fail']) then
      begin
        SetLength(FRequests, RequestPos + 1);
        FRequests[RequestPos] := Copy(Messages);
        Act(Action, '');
      end
      else Act(Copy2Symb(Action, ':'), Copy(Action, Pos(':', Action) + 1, MaxInt));
  Result := inherited Generate(Messages, StopStrings, OnText);
  FInputTokens := FTokensPerReply - 1;
  FOutputTokens := 1;
end;

procedure TNCListenerBackend.TakeText(const S: string);
begin
  FShown := FShown + S;
  if (FEndText <> '') and (Pos(FEndText, S) > 0) then FListener.RequestEnd('SIGTERM');
end;

procedure TNCListenerBackend.Listen(MaxTokens: Int64);
var
  Approval: TNCApproval;
  AgentLoop: TNCAgentLoop;
  Status: TNCListenerStatus;
  Settings: TNCMessageSettings;
begin
  Settings := Default(TNCMessageSettings);
  Settings.AgentName := 'me';
  Settings.Folders := MessageFoldersOfPaths([FFolder]);
  Settings.PollSeconds := 0.02;
  Approval := TNCApproval.Create(nil, false);
  Approval.AutoApprove := true;
  AgentLoop := TNCAgentLoop.Create(Self, Approval, '', nil);
  AgentLoop.MessageSettings := Settings;
  Status := TNCListenerStatus.Create(Settings, @TakeText);
  FListener := TNCListener.Create(AgentLoop, Status, @TakeText, @TakeText);
  try
    FListener.MaxTokens := MaxTokens;
    FListener.Run();
    Check(FListener.IsBudgetSpent = (MaxTokens > 0), 'what ended the listener');
  finally
    FListener.Free;
    Status.Free;
    AgentLoop.Free;
    Approval.Free;
  end;
end;

procedure TestSessionBudget(const Folder: string);
var
  Backend: TNCListenerBackend;
begin
  SendMessage(Folder, 'boss', 'me', 'first');
  Backend := TNCListenerBackend.Create(['<final_answer>ok</final_answer>']);
  try
    Backend.FFolder := Folder;
    Backend.FTokensPerReply := 450;
    Backend.FActions := TStringArray.Create('send:second', 'send:third', 'send:fourth');
    Backend.Listen(1100);
    Check((Backend.ReplyCount = 3) and (Pos('Session budget warning: Session tokens: 900' +
      ' of 1,100 (81%)'#10, Backend.FShown) > 0) and
      (Pos('Session budget exceeded: Session tokens: 1,350 of 1,100 (122%). The listener' +
      ' ends; ', Backend.FShown) > 0), 'session budget: ' + Backend.FShown);
    Check(Pos('"detail": "stopped by its session budget after run 3"',
      FileText(Folder + '.me.status.json')) > 0, 'status after the session budget');
    Check(FileText(Folder + '.me.read.json') = '{"boss": 3}'#10,
      'the message after the session budget stays unread');
  finally
    Backend.Free;
  end;
end;

procedure TestSameReplyOfListener(const Folder: string);
var
  Backend: TNCListenerBackend;
begin
  SendMessage(Folder, 'boss', 'me', 'first');
  Backend := TNCListenerBackend.Create(['I finished working.']);
  try
    Backend.FFolder := Folder;
    Backend.FEndText := 'Run 1: 3 steps';
    Backend.Listen(0);
    Check((Backend.ReplyCount = 3) and (Pos('Final answer:'#10'[no final answer: the' +
      ' model wrote the same reply 3 times', Backend.FShown) > 0),
      'a listener ends a run of the same replies: ' + Backend.FShown);
  finally
    Backend.Free;
  end;
end;

// The end comes when a message was taken for the model, which does not get it.
procedure TestEndBeforeDelivery(const Folder: string);
var
  Backend: TNCListenerBackend;
begin
  SendMessage(Folder, 'boss', 'me', 'first');
  Backend := TNCListenerBackend.Create(['<runcode>true</runcode>']);
  try
    Backend.FFolder := Folder;
    Backend.FActions := TStringArray.Create('send:late');
    Backend.FEndText := '| late'#10;
    Backend.Listen(0);
    Check((Backend.ReplyCount = 1) and
      (FileText(Folder + '.me.read.json') = '{"boss": 1}'#10) and
      (Pos('Listener stopped by SIGTERM during run 1; the messages of that run are not' +
      ' delivered again, except the last ones', Backend.FShown) > 0),
      'a message the model did not get stays unread: ' + Backend.FShown);
  finally
    Backend.Free;
  end;
end;

procedure TestListener(const Folder: string);
const
  csTaskStart = 'You run without a user: ';
  csResetText = 'Reset done: agent me cleared its conversation on reset 7 from boss' +
    ' (1 unread message discarded). Its next task starts in a fresh context.';
var
  Backend: TNCListenerBackend;
  Approval: TNCApproval;
  AgentLoop: TNCAgentLoop;
  Shown: TNCTextCollector;
  Status: TNCListenerStatus;
  Settings: TNCMessageSettings;
  Delivered: string;

  function LastContent(RequestPos: integer): string;
  begin
    Result := '';
    if RequestPos <= High(Backend.FRequests) then
      Result := Backend.FRequests[RequestPos][High(Backend.FRequests[RequestPos])].Content;
  end;

  function Shows(const Line: string): boolean;
  begin
    Result := Pos(Line, Shown.Text) > 0;
  end;

begin
  Settings := Default(TNCMessageSettings);
  Settings.AgentName := 'me';
  Settings.Folders := MessageFoldersOfPaths([Folder]);
  Settings.PollSeconds := 0.02;
  Settings.MaxGroupMembers := 2;
  Settings.IsListener := true;
  SendReset(Folder, 'boss', 'me');
  SendMessage(Folder, 'boss', 'me', 'first');
  Backend := TNCListenerBackend.Create(['<runcode>echo hi</runcode>',
    '<final_answer>ok</final_answer>']);
  Backend.FFolder := Folder;
  Backend.FActions := TStringArray.Create('look|send:printed|new|send:second',
    'send:third|fail', 'look|send:obsolete|reset|other:fourth', 'look|end');
  Approval := TNCApproval.Create(nil, false);
  Approval.AutoApprove := true;
  Shown := TNCTextCollector.Create();
  AgentLoop := TNCAgentLoop.Create(Backend, Approval, '', nil);
  AgentLoop.MessageSettings := Settings;
  Status := TNCListenerStatus.Create(Settings, @Shown.Add);
  Backend.FListener := TNCListener.Create(AgentLoop, Status, @Shown.Add, @Shown.Add);
  try
    Backend.FListener.Instructions := 'NOTES';
    Status.Enter('starting');
    Check(Pos('"state": "starting"', FileText(Folder + '.me.status.json')) > 0,
      'status while starting');
    Backend.FListener.Run();
    Check(Pos(Format('Listening for messages: agent me, folders %s (%s), checked every' +
      ' 0.02 s, may start 2 agents.'#10, [Settings.Folders[0].FolderLabel,
      Settings.Folders[0].Path]), Shown.Text) = 1, 'ready line: ' + Shown.Text);
    Check(Length(Backend.FRequests) = 4, 'requests of the listener');
    Delivered := LastContent(0);
    Check((Pos('NOTES', Delivered) = 1) and (Pos(csTaskStart, Delivered) > 0) and
      (Pos('=== message 2 from boss to me in folder ' + Settings.Folders[0].FolderLabel +
      ' ==='#10'| first'#10, Delivered) > 0), 'messages as a task: ' + Delivered);
    Check(Pos('{"boss": 2}'#10, Backend.FSeen) = 1, 'read ids of the task');
    Check((Pos('"state": "busy"', Backend.FSeen) > 0) and
      (Pos('"run_number": 1,'#10' "completed_run_count": 0', Backend.FSeen) > 0) and
      (Pos('"run_number": 2,'#10' "completed_run_count": 1', Backend.FSeen) > 0),
      'status of a run: ' + Backend.FSeen);
    Delivered := LastContent(1);
    Check((Pos('Execution logs:', Delivered) = 1) and (Pos('| second'#10, Delivered) > 0) and
      (Pos('printed', Delivered) = 0) and (Pos(csTaskStart, Delivered) = 0),
      'messages between two steps: ' + Delivered);
    Check(Shows('Run 1 failed: no server; its messages are not delivered again.' +
      ' Waiting for messages.'#10), 'failed run');
    Check(Pos('| third'#10, LastContent(2)) > 0, 'a task after a failed run');
    Check(Shows('Run 2 ended by a reset request; '), 'run that a reset ends');
    Check(FileText(Folder + 'me_boss_000001.txt') = csResetText, 'answer to the reset: ' +
      FileText(Folder + 'me_boss_000001.txt'));
    Check(not FileExists(Folder + 'me_boss_000002.txt'), 'one answer');
    Delivered := LastContent(3);
    Check((Length(Backend.FRequests[High(Backend.FRequests)]) = 2) and
      (Pos('NOTES', Delivered) = 1) and (Pos('| fourth'#10, Delivered) > 0) and
      (Pos('obsolete', Delivered) = 0), 'new conversation after a reset: ' + Delivered);
    Check(FileText(Folder + '.me.read.json') = '{"boss": 7, "other": 1}'#10,
      'read ids at the end: ' + FileText(Folder + '.me.read.json'));
    Delivered := FileText(Folder + '.me.status.json');
    Check((Pos('"state": "ended"', Delivered) > 0) and
      (Pos('"completed_run_count": 2', Delivered) > 0) and
      (Pos('"detail": "stopped by SIGTERM during run 3"', Delivered) > 0),
      'status at the end: ' + Delivered);
    Check(Shows('Listener stopped by SIGTERM during run 3; '), 'last line');
  finally
    Backend.FListener.Free;
    Status.Free;
    AgentLoop.Free;
    Shown.Free;
    Approval.Free;
    Backend.Free;
  end;
end;

{$IFDEF LINUX}
// Real processes of this program. The listeners send no request; each second run
// takes one step with a loopback server. The shell records its listener lead-1 as an
// agent that lead started.
procedure TestEndOfLeader(const Folder: string);
const
  csSetUp = 'export NEURALCODER_AUTO_APPROVE=on ' + csMessageFoldersVariable + '="$F"' +
    ' ' + csAgentNameVariable + '=lead'#10 +
    'A="--provider openai --endpoint http://127.0.0.1:1/v1 --model m"'#10 +
    'waitfor() { i=0; until grep -q "$1" "$2" 2>/dev/null || [ $i = 100 ]; do' +
    ' i=$((i+1)); sleep 0.1; done; }'#10 +
    'leader() { "$N" listen $A >"$F/$1" 2>&1 & L=$!; waitfor "^Listening" "$F/$1"; }'#10 +
    'member() { rm -f "$F/member"; ' + csAgentNameVariable + '=lead-1 "$N" listen $A >"$F/member" 2>&1 & M=$!'#10 +
    '  waitfor "^Listening" "$F/member"'#10 +
    '  printf ''{"process_id": %d, "process_start_ticks": %d, "log_path": ""}'' $M' +
    ' $(cut -d" " -f22 /proc/$M/stat) >"$F/.lead-1.agent.json"; }'#10 +
    'second() { timeout 30 "$N" -p x $A --endpoint "http://127.0.0.1:$1/v1"' +
    ' --max-steps 1 >"$F/second" 2>&1;' +
    ' grep -o "Stopped lead-1" "$F/second"; }'#10 +
    'state() { grep -q "^Listener stopped" "$F/member" && echo ended || echo runs; }'#10;
var
  Outcome: TNCCommandResult;
  Server, NextServer: TNCLoopbackServer;
begin
  NextServer := nil;
  Server := TNCLoopbackServer.Create();
  try
    NextServer := TNCLoopbackServer.Create();
    Outcome := RunShellCommands('N=''' + OwnExecutable() + '''; F=''' + Folder + ''''#10 +
      csSetUp + 'leader lead; FIRST=$L; member'#10 +
      Format('echo second; second %d; state'#10, [Server.FPort]) +
      'leader heir'#10 +
      'echo leader; kill $FIRST; wait $FIRST; grep -o "Stopped lead-1" "$F/lead"; state'#10 +
      // One that started while the leader ran takes over after it.
      'member; echo heir; kill $L; wait $L; grep -o "Stopped lead-1" "$F/heir"; state'#10 +
      // Without a running leader the next process of that name is the leader.
      Format('member; echo next; second %d; state; kill $M 2>/dev/null; wait',
      [NextServer.FPort]), 100, 10000);
    Check((Server.FRequestCount = 2) and (NextServer.FRequestCount = 2),
      'each second run gets a reply');
  finally
    NextServer.Free;
    Server.Free;
  end;
  Check(Outcome.Output = 'second'#10'runs'#10'leader'#10'Stopped lead-1'#10'ended'#10 +
    'heir'#10'Stopped lead-1'#10'ended'#10'next'#10'Stopped lead-1'#10'ended'#10,
    'who stops the agents of a leader: ' + Outcome.Output + FileText(Folder + 'second') +
    FileText(Folder + 'lead') + FileText(Folder + 'heir'));
  Check(Pos(#10'Steps: 1 | In: 1,200 | Out: 80 | Total: 1,280'#10,
    FileText(Folder + 'second')) > 0, 'one task ends with its usage: ' +
    FileText(Folder + 'second'));
end;

// Runs this program ($N with $A) by Launch with a key; its commands start an agent.
procedure TestStartWithKey(const Folder, Launch: string);
const
  csKey = 'nc-selftest-marker';
var
  Server: TNCLoopbackServer;
  Outcome: TNCCommandResult;
begin
  Server := TNCLoopbackServer.Create();
  try
    Server.FCommands := '[ -z $' + csOpenAIKeyVariable + ' ] && echo nokey; ncmsg start;' +
      ' ncmsg status';
    Outcome := RunShellCommands('cd ''' + Folder + '''; export ' + csOpenAIKeyVariable +
      '=' + csKey + ' ' + csAgentNameVariable + '=lead ' + csMessageFoldersVariable +
      '=''' + Folder + '''; N=''' + OwnExecutable() + ''''#10 +
      Format('A="--auto-approve on --max-steps 1 --provider openai --model m --endpoint' +
      ' http://127.0.0.1:%d/v1"'#10, [Server.FPort]) + Launch +
      #10'grep -r "nc-selftest-marke[r]" .', 90, 100000);
  finally
    Server.Free;
  end;
  Check((Pos(#10'nokey'#10'Started agent lead-1 (process ', Outcome.Output) > 0) and
    (Pos(#10'lead-1 state=', Outcome.Output) > 0) and
    (Pos('Stopped lead-1 (process ', Outcome.Output) > 0) and
    (Pos(csKey, Outcome.Output) = 0), 'a leader with a key starts an agent: ' +
    Outcome.Output + FileText(Folder + 'lead-1.log'));
end;

procedure TestStartByKeyedLeader(const Folder: string);
begin
  TestStartWithKey(Folder, 'timeout 60 "$N" -p x $A');
end;

procedure TestStartByKeyedListener(const Folder: string);
begin
  TestStartWithKey(Folder, 'ncmsg send --name user --to lead go'#10 +
    '"$N" listen $A >out 2>&1 & L=$!; i=0'#10 +
    'until grep -q "^lead-1 state=" out || [ $i = 300 ]; do i=$((i+1)); sleep 0.1; done'#10 +
    'kill $L; wait $L; cat out');
end;
{$ENDIF}

procedure TestMemberArguments();
begin
  Check(MemberArguments(TStringArray.Create('listen', 'm', '-p', 'x', '--ctx', '9',
    '--grammar', 'g', '--auto-approve', 'on', '--system', 'a'#10'b', '--gpu',
    '--pictures', 'on', '--prompt-cache', '1h'), 'm') =
    ExpandFileName('m') + #10'--ctx'#10'9'#10'--grammar'#10 + ExpandFileName('g') +
    #10'--gpu'#10'--pictures'#10'on'#10'--prompt-cache'#10'1h', 'arguments of a member');
  {$IFDEF UNIX}
  ExportMemberSettings('--model'#10'a', 'K');
  ExportMemberModel('b');
  Check(RunShellCommands('printf "%s" "$' + csMemberArgumentsVariable + '|$' +
    csMemberKeyVariable + '"', 10, 1000).Output = '--model'#10'a'#10'--model'#10'b|K',
    'commands get the settings of the members');
  ExportMemberSettings('', '');
  Check(RunShellCommands('env', 10, 100000).Output.IndexOf('NEURALCODER_MEMBER') < 0,
    'variables taken away from the commands');
  {$ENDIF}
end;

function RunSelfTest(): boolean;
begin
  TestTagParser();
  TestFileTagParser();
  TestFileDoubts();
  TestReplacedTexts();
  TestStopScanner();
  TestOutputCut();
  TestFailureLines();
  {$IFDEF UNIX}
  TestOutputFiles();
  TestInTemporaryFolder(@TestOutputFilesAtExit);
  TestRemovedOutputs();
  {$ENDIF}
  TestCommandRunner();
  TestTemplateMessages();
  TestAutoApproveOrder();
  TestApprovalTexts();
  TestKeySource();
  TestApprovalQuestion();
  TestTextMarker();
  TestMarkedConversation();
  TestAgentLoop();
  {$IFDEF UNIX}
  TestPipeNote();
  {$ENDIF}
  TestPreviousAnswer();
  TestProgramAsTag();
  TestStopDuringReply();
  TestStopAtApproval();
  TestBorrowedEngine();
  TestControlTokenText();
  {$IFDEF UNIX}
  TestStopDuringCommand();
  TestChildProcess();
  TestInTemporaryFolder(@TestWorkingDirectoryAndEvents);
  TestInTemporaryFolder(@TestShellPath);
  TestInTemporaryFolder(@TestShellEscapes);
  TestInterruptedTurn();
  {$ENDIF}
  TestInTemporaryFolder(@TestFileTags);
  TestInTemporaryFolder(@TestStopDuringTargetCheck);
  TestInTemporaryFolder(@TestChangedTarget);
  TestInTemporaryFolder(@TestKeptOldContent);
  TestInTemporaryFolder(@TestInspectWriteTarget);
  {$IFDEF UNIX}
  TestInTemporaryFolder(@TestWriteRoutes);
  {$ENDIF}
  {$IFDEF LINUX}
  TestInTemporaryFolder(@TestFailedWrites);
  {$ENDIF}
  TestInTemporaryFolder(@TestReplaceInFile);
  TestInTemporaryFolder(@TestQuotedTags);
  TestInTemporaryFolder(@TestChangeDuringApproval);
  TestShortenedReplacement();
  TestSlashCommandParser();
  TestReplInput();
  TestInTemporaryFolder(@TestReplCommands);
  TestUndoSteps();
  TestKeptSteps();
  TestReplaceOldSteps();
  TestShortContext();
  TestInTemporaryFolder(@TestReduction);
  TestInTemporaryFolder(@TestSessionFile);
  TestInTemporaryFolder(@TestReplProvider);
  TestInTemporaryFolder(@TestInstructions);
  TestPicturesOfOldSteps();
  TestPlainRequests();
  TestPromptCache();
  TestInTemporaryFolder(@TestLocalPictures);
  {$IFDEF UNIX}
  TestInTemporaryFolder(@TestTools);
  {$ENDIF}
  if IsOnSearchPath(csShowToolName) then
  begin
    TestInTemporaryFolder(@TestPictureRequests);
    {$IFDEF UNIX}
    TestInTemporaryFolder(@TestPictureBlocks);
    {$ENDIF}
  end
  else Check(false, 'ncshow is not beside NeuralCoder, no test of pictures ran' +
    ' (lazbuild ncshow.lpi)');
  TestMessageSettings();
  TestInTemporaryFolder(@TestListener);
  TestInTemporaryFolder(@TestSessionBudget);
  TestInTemporaryFolder(@TestSameReplyOfListener);
  TestInTemporaryFolder(@TestEndBeforeDelivery);
  TestMemberArguments();
  {$IFDEF LINUX}
  TestInTemporaryFolder(@TestEndOfLeader);
  TestInTemporaryFolder(@TestStartByKeyedLeader);
  TestInTemporaryFolder(@TestStartByKeyedListener);
  {$ENDIF}
  TestEventSplitter();
  TestMessageBytes();
  TestOpenAIProvider();
  TestAnthropicProvider();
  TestProviderErrors();
  TestProviderOptions();
  TestLoopbackTransfer();
  TestStopDuringTransfer();
  {$IFDEF UNIX}
  TestInTemporaryFolder(@TestUntrustedCertificate);
  {$ENDIF}
  Result := ChecksPassed();
end;

end.
