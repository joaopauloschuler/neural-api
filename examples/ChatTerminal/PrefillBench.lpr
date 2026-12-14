program PrefillBench;
(*
PrefillBench: prefill, decode and tokenizer tokens/s of TChatEngine on the
request path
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
The tokenizer columns come from the engine's microsecond fields: "enc_ms" is
ChatReply's EncodeChat of the whole message list (chat template + encode,
LastEncodeUs) and "enc tok/s" the prompt tokens over it; "bnd_ms" is the
message-boundary counts ChatReply encodes before it generates
(LastBoundaryEncodeUs; 0 when no checkpoint or slot route needs them);
"detok_ms" is the reply's ids turned back into text, the streamed pieces plus
the final whole-reply decode (LastDetokenizeUs).
After the repetitions of a config, "med" rows give the medians per case (of
pre tok/s, dec tok/s and enc tok/s). Then a standalone tokenizer line per
config times, on the last repetition's engine, the turn-(b) message list:
  <config> tokenizer: encode N tokens: X ms/call, Y tok/s (R calls);
    decode: X ms/call, Y tok/s (R calls); decode per id: X ms/pass, Y tok/s
    (R passes)
"encode" is EncodeChat as ChatReply calls it, "decode" one DecodeCount of
all the ids (the engine's final reply decode) and "decode per id" one Decode
per id (the engine's streaming pieces). Each runs for at least
--tokenizer-secs seconds (default 1).
The filler is deterministic, and the engine's own tokenizer and chat template
size it (EncodeChat of the whole message list, as ChatReply encodes it).

Usage:
  PrefillBench <model-dir> [chat options] [--new-tokens N] [--reps N]
    [--warmup-tokens N] [--tokenizer-secs X] [--config NAME=FLAGS]...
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
    DecodeTokens, EncodeTokens: integer;
    PrefillMs, TTFTMs, CallMs, DecodeMs: QWord;
    EncodeUs, BoundaryEncodeUs, DetokenizeUs: Int64; // microseconds
    Route: string;
  end;

  // The standalone tokenizer timing of one message list: per kind of work,
  // the calls (or passes) made and their total microseconds.
  TTokenizerResult = record
    Tokens: integer;
    EncodeCalls, DecodeCalls, PieceCalls: integer;
    EncodeUs, DecodeUs, PieceUs: Int64;
    // Bytes of one whole decode and of one per-id pass: not printed, they
    // keep the decoded text in use.
    DecodedBytes, PieceBytes: Int64;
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
  Result.EncodeUs := Engine.LastEncodeUs;
  Result.EncodeTokens := Engine.LastEncodeTokens;
  Result.BoundaryEncodeUs := Engine.LastBoundaryEncodeUs;
  Result.DetokenizeUs := Engine.LastDetokenizeUs;
  Result.Route := ChatResumeRouteName(Engine.LastResumeRoute);
end;

// Times the tokenizer on History as ChatReply encodes it, each kind of work
// repeated until it has run for at least MinSecs: EncodeChat of the list,
// one DecodeCount of all its ids (the engine's final reply decode), and one
// Decode per id (the engine's streaming pieces).
function MeasureTokenizer(Engine: TChatEngine; const History: TChatMessages;
  MinSecs: double): TTokenizerResult;
var
  Msgs: TChatMessages;
  TemplateOpts: TChatTemplateOptions;
  Ids: TNeuralIntegerArray;
  OneId: array[0..0] of integer;
  MinUs, StartUs: Int64;
  IdPos: integer;
  PieceBytes: Int64;
  Text, Piece: string;
begin
  Msgs := AssembleMessages(Engine.Opt.SystemPrompt, History);
  TemplateOpts := ChatTemplateOptions({AddGenerationPrompt=}true,
    {ContinueFinalMessage=}false, Engine.Opt.ReasoningEffort);
  MinUs := Round(MinSecs * 1000000);
  Result.EncodeCalls := 0;
  StartUs := ChatClockMicroseconds();
  repeat
    Ids := EncodeChat(Engine.Tokenizer, Engine.ChatFormat, Msgs, TemplateOpts);
    Inc(Result.EncodeCalls);
    Result.EncodeUs := ChatClockMicroseconds() - StartUs;
  until Result.EncodeUs >= MinUs;
  Result.Tokens := Length(Ids);
  Result.DecodeCalls := 0;
  StartUs := ChatClockMicroseconds();
  repeat
    Text := Engine.Tokenizer.DecodeCount(Ids, Length(Ids),
      {SkipSpecialTokens=}true);
    Inc(Result.DecodeCalls);
    Result.DecodeUs := ChatClockMicroseconds() - StartUs;
  until Result.DecodeUs >= MinUs;
  Result.DecodedBytes := Length(Text);
  Result.PieceCalls := 0;
  PieceBytes := 0;
  StartUs := ChatClockMicroseconds();
  repeat
    for IdPos := 0 to High(Ids) do
    begin
      OneId[0] := Ids[IdPos];
      Piece := Engine.Tokenizer.Decode(OneId, {SkipSpecialTokens=}true);
      Inc(PieceBytes, Length(Piece));
    end;
    Inc(Result.PieceCalls);
    Result.PieceUs := ChatClockMicroseconds() - StartUs;
  until Result.PieceUs >= MinUs;
  Result.PieceBytes := PieceBytes div Max(1, Result.PieceCalls);
end;

// Calls * Tokens tokens over Us microseconds, in tokens/s.
function TokensPerSecUs(Tokens, Calls: integer; Us: Int64): double;
begin
  if Us > 0 then Result := Int64(Tokens) * Calls * 1000000.0 / Us
  else Result := 0;
end;

procedure PrintTokenizerRow(const ConfigName: string;
  const Measured: TTokenizerResult);
begin
  WriteLn(Format('%-12s tokenizer: encode %d tokens: %.3f ms/call, %.0f tok/s' +
    ' (%d calls); decode: %.3f ms/call, %.0f tok/s (%d calls);' +
    ' decode per id: %.3f ms/pass, %.0f tok/s (%d passes)',
    [ConfigName, Measured.Tokens,
     Measured.EncodeUs / 1000.0 / Max(1, Measured.EncodeCalls),
     TokensPerSecUs(Measured.Tokens, Measured.EncodeCalls, Measured.EncodeUs),
     Measured.EncodeCalls,
     Measured.DecodeUs / 1000.0 / Max(1, Measured.DecodeCalls),
     TokensPerSecUs(Measured.Tokens, Measured.DecodeCalls, Measured.DecodeUs),
     Measured.DecodeCalls,
     Measured.PieceUs / 1000.0 / Max(1, Measured.PieceCalls),
     TokensPerSecUs(Measured.Tokens, Measured.PieceCalls, Measured.PieceUs),
     Measured.PieceCalls]));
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

function EncodeTokPerSec(const Turn: TTurnResult): double;
begin
  Result := TokensPerSecUs(Turn.EncodeTokens, 1, Turn.EncodeUs);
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
  WriteLn(Format('%-12s %-4s %3d %7d %7d %7d %9.2f %9.1f %9.2f %6d %9.2f %9.1f %9.2f %8.3f %10.0f %8.3f %8.3f  %s',
    [ConfigName, CaseName, Rep, Turn.PromptTokens, Turn.ReusedTokens,
     Turn.FedTokens, Turn.PrefillMs / 1000.0, PrefillTokPerSec(Turn),
     Turn.TTFTMs / 1000.0, Turn.ReplyTokens, Turn.DecodeMs / 1000.0,
     DecodeTokPerSec(Turn), Turn.CallMs / 1000.0, Turn.EncodeUs / 1000.0,
     EncodeTokPerSec(Turn), Turn.BoundaryEncodeUs / 1000.0,
     Turn.DetokenizeUs / 1000.0, Turn.Route]));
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
  Prefill, Decode, Encode: array of double;
  TurnPos: integer;
begin
  if Length(Turns) = 0 then exit;
  SetLength(Prefill, Length(Turns));
  SetLength(Decode, Length(Turns));
  SetLength(Encode, Length(Turns));
  for TurnPos := 0 to High(Turns) do
  begin
    Prefill[TurnPos] := PrefillTokPerSec(Turns[TurnPos]);
    Decode[TurnPos] := DecodeTokPerSec(Turns[TurnPos]);
    Encode[TurnPos] := EncodeTokPerSec(Turns[TurnPos]);
  end;
  WriteLn(Format('%-12s %-4s %3s %7s %7s %7s %9s %9.1f %9s %6s %9s %9.1f %9s %8s %10.0f',
    [ConfigName, CaseName, 'med', '', '', '', '', Median(Prefill), '', '', '',
     Median(Decode), '', '', Median(Encode)]));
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
  TokenizerTiming: TTokenizerResult;
  TokenizerSecs: double;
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
  TokenizerSecs := 1;
  TokenizerTiming := Default(TTokenizerResult);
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
    else if Arg = '--tokenizer-secs' then
    begin
      Inc(ArgPos);
      if (ArgPos > ParamCount) or not TryStrToFloat(ParamStr(ArgPos),
        TokenizerSecs, DefaultFormatSettings) or (TokenizerSecs < 0) then
      begin
        WriteLn(StdErr, 'Error: --tokenizer-secs needs a number >= 0');
        Halt(1);
      end;
    end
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
        ' [--reps N] [--warmup-tokens N] [--tokenizer-secs X]' +
        ' [--config NAME=FLAGS]...');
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
  WriteLn(Format('%-12s %-4s %3s %7s %7s %7s %9s %9s %9s %6s %9s %9s %9s %8s %10s %8s %8s  %s',
    ['config', 'case', 'rep', 'prompt', 'cached', 'fed', 'prefill_s',
     'pre tok/s', 'TTFT_s', 'reply', 'decode_s', 'dec tok/s', 'call_s',
     'enc_ms', 'enc tok/s', 'bnd_ms', 'detok_ms', 'resumed from']));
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
      // The standalone tokenizer timing, once per config, on the turn-(b)
      // list (History still holds it; the reply is not appended).
      if Rep = Reps then
        TokenizerTiming := MeasureTokenizer(Engine, History, TokenizerSecs);
      Engine.Free;
    end;
    PrintMedianRow(ConfigNames[ConfigPos], 'a', Turns1);
    PrintMedianRow(ConfigNames[ConfigPos], 'b', Turns2);
    if Reps > 0 then PrintTokenizerRow(ConfigNames[ConfigPos], TokenizerTiming);
    WriteLn(Format('%-12s peak host RSS so far (VmHWM, whole process): %.0f MB',
      [ConfigNames[ConfigPos], PeakRssMB()]));
  end;
  Sink.Free;
  BaseArgs.Free;
  ConfigNames.Free;
  ConfigFlags.Free;
end.
