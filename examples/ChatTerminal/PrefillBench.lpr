program PrefillBench;
(*
PrefillBench: prefill and decode tokens/s of TChatEngine on the request path
ChatServer takes (ChatReply on the whole message list, 4 conversation slots
unless --kv-slots is given), in-process, without HTTP.

Each repetition loads a fresh engine and runs two chat turns:
  (a) turn 1: a user message of filler text, about --new-tokens prompt tokens
      in total, on an empty cache;
  (b) turn 2: turn 1's messages + turn 1's reply + a second filler message,
      sized so that about --new-tokens tokens come after the ids the engine
      holds in its KV cache. The table shows how many prompt tokens the engine
      reused (LastReusedTokens) and how many it fed (LastPrefillTokens).
Each filler message asks the model to retell the text at length, so the reply
runs up to --max-new-tokens (default 256 here) and its decode tok/s is
measured too: the tokens after the first over the time after the first
(LastDecodeTokens / LastDecodeMs, the --stats decode figure). The "reply"
column shows how many tokens the model produced before EOS or the limit.
After the repetitions of a config, "med" rows give the medians per case.
The filler is deterministic, and the engine's own tokenizer and chat template
size it (EncodeChat of the whole message list, as ChatReply encodes it).

Usage:
  PrefillBench <model-dir> [chat options] [--new-tokens N] [--reps N]
    [--warmup-tokens N] [--config NAME=FLAGS]...
Chat options are the ChatTerminal/ChatServer ones and pass to ParseArgs after
the bench defaults (--ctx 32768 --max-new-tokens 256 --greedy --stats), so a
later --ctx wins. Each --config loads the engine again with FLAGS (split on
spaces) appended; without one there is a single config named "default".
Example:
  PrefillBench /models/Qwen3.5-27B --gpu --int4 --reps 2 \
    --config "w16=" --config "w256t64=--prefill-window 256 --prefill-tail-window 64"

Coded by Claude (AI).
*)

{$mode objfpc}{$H+}

uses
  {$IFDEF UNIX}{$IFNDEF Debug}cmem,{$ENDIF} cthreads,{$ENDIF}
  Classes, SysUtils,
  neuralvolume, neuralchat, neuralchatengine;

const
  // ChatServer's csChatServerDefaultKVSlots (ChatServer.lpr), mirrored here.
  csServerDefaultKVSlots = 4;
  // Opens every filler message, so the reply is long enough to time decode.
  csRetellAsk = 'Retell the following text in your own words, at length,' +
    ' sentence by sentence:' + LineEnding;
  csFillerWords: array[0..31] of string = ('the', 'river', 'carried',
    'small', 'stones', 'past', 'an', 'old', 'mill', 'where', 'children',
    'counted', 'boats', 'and', 'quiet', 'lanterns', 'under', 'bridges',
    'while', 'traders', 'argued', 'about', 'wheat', 'prices', 'near',
    'harbor', 'walls', 'built', 'from', 'grey', 'granite', 'blocks');

type
  TBenchSink = class
    procedure NoticeOut(const S: string);
  end;

  TTurnResult = record
    PromptTokens, ReusedTokens, FedTokens, ReplyTokens: integer;
    DecodeTokens: integer;
    PrefillMs, TTFTMs, CallMs, DecodeMs: QWord;
    Route: string;
  end;

procedure TBenchSink.NoticeOut(const S: string);
begin
  WriteLn(StdErr, S);
end;

// WordCount words of filler text; Seed picks the word sequence.
function FillerText(Seed: longword; WordCount: integer): string;
var
  WordPos: integer;
  State: longword;
begin
  Result := '';
  State := Seed;
  for WordPos := 1 to WordCount do
  begin
    State := State * 1664525 + 1013904223;
    Result := Result + csFillerWords[(State shr 16) mod Length(csFillerWords)];
    if WordPos mod 13 = 0 then Result := Result + '. '
    else Result := Result + ' ';
  end;
end;

// A filler message: the retell request, then WordCount words of Seed.
function FillerMessage(Seed: longword; WordCount: integer): string;
begin
  Result := csRetellAsk + FillerText(Seed, WordCount);
end;

function Max(A, B: integer): integer;
begin
  if A > B then Result := A else Result := B;
end;

// Prompt ids of History as ChatReply encodes it.
function PromptLength(Engine: TChatEngine; const History: TChatMessages): integer;
begin
  Result := Length(EncodeChat(Engine.Tokenizer, Engine.ChatFormat,
    AssembleMessages(Engine.Opt.SystemPrompt, History),
    ChatTemplateOptions({AddGenerationPrompt=}true,
      {ContinueFinalMessage=}false, Engine.Opt.ReasoningEffort)));
end;

// Fills History's last message with filler of Seed so the whole prompt has
// the most tokens not above TargetTokens; returns that prompt length.
function CalibrateLastMessage(Engine: TChatEngine; var History: TChatMessages;
  Seed: longword; TargetTokens: integer): integer;
var
  LastPos, BaseLen, WordCount, Step: integer;
begin
  LastPos := High(History);
  History[LastPos].Content := csRetellAsk;
  BaseLen := PromptLength(Engine, History);
  WordCount := (TargetTokens - BaseLen) * 3 div 4;
  if WordCount < 1 then WordCount := 1;
  // Secant steps on the words-per-token ratio, then single words.
  for Step := 1 to 4 do
  begin
    History[LastPos].Content := FillerMessage(Seed, WordCount);
    Result := PromptLength(Engine, History);
    if Abs(Result - TargetTokens) <= 4 then break;
    WordCount := Round(WordCount * (TargetTokens - BaseLen) /
      Max(1, Result - BaseLen));
    if WordCount < 1 then WordCount := 1;
  end;
  History[LastPos].Content := FillerMessage(Seed, WordCount);
  Result := PromptLength(Engine, History);
  for Step := 1 to 32 do
  begin
    if Result <= TargetTokens then
    begin
      History[LastPos].Content := FillerMessage(Seed, WordCount + 1);
      if PromptLength(Engine, History) > TargetTokens then break;
      Inc(WordCount);
    end
    else if WordCount > 1 then Dec(WordCount)
    else break;
    History[LastPos].Content := FillerMessage(Seed, WordCount);
    Result := PromptLength(Engine, History);
  end;
  History[LastPos].Content := FillerMessage(Seed, WordCount);
  Result := PromptLength(Engine, History);
end;

function RunTurn(Engine: TChatEngine; const History: TChatMessages;
  out Reply: string): TTurnResult;
var
  TStart: QWord;
begin
  TStart := GetTickCount64();
  Reply := Engine.ChatReply(AssembleMessages(Engine.Opt.SystemPrompt, History),
    Engine.Opt);
  Result.CallMs := GetTickCount64() - TStart;
  Result.PromptTokens := Engine.LastPromptTokens;
  Result.ReusedTokens := Engine.LastReusedTokens;
  Result.FedTokens := Engine.LastPrefillTokens;
  Result.ReplyTokens := Engine.LastCompletionTokens;
  Result.PrefillMs := Engine.LastPrefillMs;
  Result.TTFTMs := Engine.LastTTFTMs;
  Result.DecodeMs := Engine.LastDecodeMs;
  Result.DecodeTokens := Engine.LastDecodeTokens;
  Result.Route := ChatResumeRouteName(Engine.LastResumeRoute);
end;

// Peak resident set of this process (VmHWM) in MB; -1 where unreadable.
function PeakRssMB(): double;
var
  Status: TStringList;
  LinePos: integer;
  Line: string;
begin
  Result := -1;
  if not FileExists('/proc/self/status') then exit;
  Status := TStringList.Create();
  try
    Status.LoadFromFile('/proc/self/status');
    for LinePos := 0 to Status.Count - 1 do
    begin
      Line := Status[LinePos];
      if Pos('VmHWM:', Line) = 1 then
      begin
        Line := Trim(Copy(Line, 7, Length(Line)));
        Line := Trim(Copy(Line, 1, Pos(' ', Line + ' ') - 1));
        Result := StrToInt64Def(Line, -1024) / 1024;
      end;
    end;
  finally
    Status.Free;
  end;
end;

function PrefillTokPerSec(const Turn: TTurnResult): double;
begin
  if Turn.PrefillMs > 0 then
    Result := Turn.FedTokens * 1000.0 / Turn.PrefillMs
  else Result := 0;
end;

function DecodeTokPerSec(const Turn: TTurnResult): double;
begin
  if Turn.DecodeMs > 0 then
    Result := Turn.DecodeTokens * 1000.0 / Turn.DecodeMs
  else Result := 0;
end;

procedure PrintRow(const ConfigName, CaseName: string; Rep: integer;
  const Turn: TTurnResult);
begin
  WriteLn(Format('%-12s %-4s %3d %7d %7d %7d %9.2f %9.1f %9.2f %6d %9.2f %9.1f %9.2f  %s',
    [ConfigName, CaseName, Rep, Turn.PromptTokens, Turn.ReusedTokens,
     Turn.FedTokens, Turn.PrefillMs / 1000.0, PrefillTokPerSec(Turn),
     Turn.TTFTMs / 1000.0, Turn.ReplyTokens, Turn.DecodeMs / 1000.0,
     DecodeTokPerSec(Turn), Turn.CallMs / 1000.0, Turn.Route]));
end;

function Median(Values: array of double): double;
var
  I, J: integer;
  T: double;
begin
  Result := 0;
  if Length(Values) = 0 then exit;
  for I := 1 to High(Values) do
  begin
    T := Values[I];
    J := I - 1;
    while (J >= 0) and (Values[J] > T) do
    begin
      Values[J + 1] := Values[J];
      Dec(J);
    end;
    Values[J + 1] := T;
  end;
  if Odd(Length(Values)) then Result := Values[Length(Values) div 2]
  else Result := (Values[Length(Values) div 2 - 1] +
    Values[Length(Values) div 2]) / 2;
end;

// The medians of one case over the repetitions of a config.
procedure PrintMedianRow(const ConfigName, CaseName: string;
  const Turns: array of TTurnResult);
var
  Prefill, Decode: array of double;
  TurnPos: integer;
begin
  if Length(Turns) = 0 then exit;
  SetLength(Prefill, Length(Turns));
  SetLength(Decode, Length(Turns));
  for TurnPos := 0 to High(Turns) do
  begin
    Prefill[TurnPos] := PrefillTokPerSec(Turns[TurnPos]);
    Decode[TurnPos] := DecodeTokPerSec(Turns[TurnPos]);
  end;
  WriteLn(Format('%-12s %-4s %3s %7s %7s %7s %9s %9.1f %9s %6s %9s %9.1f',
    [ConfigName, CaseName, 'med', '', '', '', '', Median(Prefill), '', '', '',
     Median(Decode)]));
end;

procedure SplitFlags(const Flags: string; Args: TStrings);
var
  Parts: TStringList;
  PartPos: integer;
begin
  Parts := TStringList.Create();
  try
    Parts.Delimiter := ' ';
    Parts.StrictDelimiter := true;
    Parts.DelimitedText := Flags;
    for PartPos := 0 to Parts.Count - 1 do
      if Parts[PartPos] <> '' then Args.Add(Parts[PartPos]);
  finally
    Parts.Free;
  end;
end;

var
  BaseArgs, ConfigNames, ConfigFlags, Args: TStringList;
  Opt: TChatOptions;
  Engine: TChatEngine;
  Sink: TBenchSink;
  History: TChatMessages;
  Turn1, Turn2, Warm: TTurnResult;
  Turns1, Turns2: array of TTurnResult;
  NewTokens, Reps, WarmupTokens, ArgPos, ConfigPos, Rep, Turn1Len,
    Turn2Len: integer;
  Arg, Value, ErrorMsg, Reply: string;

  function NextInt(): integer;
  begin
    Inc(ArgPos);
    if (ArgPos > ParamCount) or not TryStrToInt(ParamStr(ArgPos), Result) then
    begin
      WriteLn(StdErr, 'Error: ', Arg, ' needs an integer');
      Halt(1);
    end;
  end;

begin
  Opt := DefaultChatOptions();
  NewTokens := 9000;
  Reps := 1;
  WarmupTokens := 0;
  BaseArgs := TStringList.Create();
  ConfigNames := TStringList.Create();
  ConfigFlags := TStringList.Create();
  BaseArgs.AddStrings(['--ctx', '32768', '--max-new-tokens', '256', '--greedy',
    '--stats']);
  ArgPos := 1;
  while ArgPos <= ParamCount do
  begin
    Arg := ParamStr(ArgPos);
    if Arg = '--new-tokens' then NewTokens := NextInt()
    else if Arg = '--reps' then Reps := NextInt()
    else if Arg = '--warmup-tokens' then WarmupTokens := NextInt()
    else if Arg = '--config' then
    begin
      Inc(ArgPos);
      Value := ParamStr(ArgPos);
      if (ArgPos > ParamCount) or (Pos('=', Value) < 2) then
      begin
        WriteLn(StdErr, 'Error: --config needs NAME=FLAGS');
        Halt(1);
      end;
      ConfigNames.Add(Copy(Value, 1, Pos('=', Value) - 1));
      ConfigFlags.Add(Copy(Value, Pos('=', Value) + 1, Length(Value)));
    end
    else BaseArgs.Add(Arg);
    Inc(ArgPos);
  end;
  if ConfigNames.Count = 0 then
  begin
    ConfigNames.Add('default');
    ConfigFlags.Add('');
  end;
  // Every config must parse before the first (slow) model load.
  for ConfigPos := 0 to ConfigNames.Count - 1 do
  begin
    Args := TStringList.Create();
    Args.AddStrings(BaseArgs);
    SplitFlags(ConfigFlags[ConfigPos], Args);
    if not ParseArgs(Args, Opt) then
    begin
      WriteLn(StdErr, 'Error (config ', ConfigNames[ConfigPos], '): ',
        Opt.ErrorMsg);
      Halt(1);
    end;
    Args.Free;
    if Opt.ShowHelp or (Opt.ModelDir = '') then
    begin
      WriteLn('Usage: PrefillBench <model-dir> [chat options] [--new-tokens N]' +
        ' [--reps N] [--warmup-tokens N] [--config NAME=FLAGS]...');
      WriteLn;
      PrintChatOptionsHelp();
      if Opt.ModelDir = '' then Halt(1);
      Halt(0);
    end;
    if LowerCase(Opt.FormatName) = 'raw' then
    begin
      WriteLn(StdErr, 'Error: --format raw has no chat turns to benchmark');
      Halt(1);
    end;
  end;

  Sink := TBenchSink.Create();
  WriteLn(Format('%-12s %-4s %3s %7s %7s %7s %9s %9s %9s %6s %9s %9s %9s  %s',
    ['config', 'case', 'rep', 'prompt', 'cached', 'fed', 'prefill_s',
     'pre tok/s', 'TTFT_s', 'reply', 'decode_s', 'dec tok/s', 'call_s',
     'resumed from']));
  for ConfigPos := 0 to ConfigNames.Count - 1 do
  begin
    SetLength(Turns1, Reps);
    SetLength(Turns2, Reps);
    for Rep := 1 to Reps do
    begin
      Args := TStringList.Create();
      Args.AddStrings(BaseArgs);
      SplitFlags(ConfigFlags[ConfigPos], Args);
      ParseArgs(Args, Opt);
      Args.Free;
      Opt.DefaultKVSlots := csServerDefaultKVSlots;
      Engine := TChatEngine.Create();
      Engine.OnNotice := @Sink.NoticeOut;
      if not Engine.LoadModel(Opt, ErrorMsg) then
      begin
        WriteLn(StdErr, 'Error: ', ErrorMsg);
        Halt(1);
      end;
      if WarmupTokens > 0 then
      begin
        SetLength(History, 1);
        History[0] := ChatMessage('user', '');
        CalibrateLastMessage(Engine, History, 7, WarmupTokens);
        Warm := RunTurn(Engine, History, Reply);
        PrintRow(ConfigNames[ConfigPos], 'warm', Rep, Warm);
      end;
      // (a) NewTokens prompt tokens on an empty cache.
      SetLength(History, 1);
      History[0] := ChatMessage('user', '');
      Turn1Len := CalibrateLastMessage(Engine, History, 1, NewTokens);
      Turn1 := RunTurn(Engine, History, Reply);
      if Turn1.PromptTokens <> Turn1Len then
        WriteLn(StdErr, Format('[bench] turn 1: calibrated %d tokens, the' +
          ' engine reports %d', [Turn1Len, Turn1.PromptTokens]));
      PrintRow(ConfigNames[ConfigPos], 'a', Rep, Turn1);
      Turns1[Rep - 1] := Turn1;
      // (b) the same conversation, its reply, and NewTokens more after the
      // ids the cache holds.
      SetLength(History, 3);
      History[1] := ChatMessage('assistant', Reply);
      History[2] := ChatMessage('user', '');
      Turn2Len := CalibrateLastMessage(Engine, History, 2,
        Length(Engine.CachedTokens) + NewTokens);
      Turn2 := RunTurn(Engine, History, Reply);
      if Turn2.PromptTokens <> Turn2Len then
        WriteLn(StdErr, Format('[bench] turn 2: calibrated %d tokens, the' +
          ' engine reports %d', [Turn2Len, Turn2.PromptTokens]));
      PrintRow(ConfigNames[ConfigPos], 'b', Rep, Turn2);
      Turns2[Rep - 1] := Turn2;
      Engine.Free;
    end;
    PrintMedianRow(ConfigNames[ConfigPos], 'a', Turns1);
    PrintMedianRow(ConfigNames[ConfigPos], 'b', Turns2);
    WriteLn(Format('%-12s peak host RSS so far (VmHWM, whole process): %.0f MB',
      [ConfigNames[ConfigPos], PeakRssMB()]));
  end;
  Sink.Free;
  BaseArgs.Free;
  ConfigNames.Free;
  ConfigFlags.Free;
end.
