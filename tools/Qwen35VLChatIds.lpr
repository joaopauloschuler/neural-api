program Qwen35VLChatIds;
// The Pascal side of tools/qwen3_5_vl_real_oracle.py (tasklist VI10): one chat
// turn of TChatEngine with --image attachments, printed as JSON on stdout: the
// prompt ids (an image row as the image_pad id), the generated ids and text,
// and the top logits of the last prompt row (a first turn with one new token).
// Takes ChatTerminal's options plus --image F (repeatable) and -p "prompt".
// Coded by Claude (AI).
//
// Build (from the repo root):
//   fpc -Funeural -Fu<lazutils units> -Mobjfpc -Sh -O3 -dAVX2 -dRelease \
//     -FUbin/units-tools tools/Qwen35VLChatIds.lpr

{$mode objfpc}{$H+}

uses
  {$IFDEF UNIX}cmem, cthreads,{$ENDIF}
  Classes, SysUtils, fpjson,
  neuralvolume, neuralchat, neuralchatengine;

const
  csTopLogits = 20;

type
  // Writes the engine's notices (tower load and encode times) to stderr.
  TNoticeToStdErr = class
    procedure Write(const S: string);
  end;

procedure TNoticeToStdErr.Write(const S: string);
begin
  WriteLn(StdErr, S);
end;

var
  Opt: TChatOptions;
  Args: TStringList;
  Engine: TChatEngine;
  Attachments: TChatAttachments;
  ImageFiles: array of string;
  Content, ErrorMsg, Reply: string;
  ArgPos, FilePos, PromptLen, ImagePadId, TokenPos, NewTokens,
    ImageRows: integer;
  Kind: TChatAttachmentKind;
  NoticePrinter: TNoticeToStdErr;
  FirstAttachmentMs: double;
  FirstTTFTMs, FirstPrefillMs: int64;
  LoadOK: boolean;

  function IdsJson(const Ids: TNeuralIntegerArray; FirstPos, LastPos: integer): string;
  var
    IdPos, Id: integer;
  begin
    Result := '[';
    for IdPos := FirstPos to LastPos do
    begin
      Id := Ids[IdPos];
      if Id < 0 then Id := ImagePadId;
      if IdPos > FirstPos then Result := Result + ',';
      Result := Result + IntToStr(Id);
    end;
    Result := Result + ']';
  end;

  function TopLogitsJson(Logits: TNNetVolume): string;
  var
    Taken: array of boolean;
    Rank, LogitPos, BestPos: integer;
  begin
    SetLength(Taken, Logits.Size);
    Result := '[';
    for Rank := 0 to csTopLogits - 1 do
    begin
      BestPos := -1;
      for LogitPos := 0 to Logits.Size - 1 do
        if (not Taken[LogitPos]) and ((BestPos < 0) or
          (Logits.FData[LogitPos] > Logits.FData[BestPos])) then BestPos := LogitPos;
      Taken[BestPos] := true;
      if Rank > 0 then Result := Result + ',';
      Result := Result + Format('[%d,%.6f]', [BestPos, Logits.FData[BestPos]],
        DefaultFormatSettings);
    end;
    Result := Result + ']';
  end;

begin
  DefaultFormatSettings.DecimalSeparator := '.';
  Args := TStringList.Create();
  for ArgPos := 1 to ParamCount do Args.Add(ParamStr(ArgPos));
  SetLength(ImageFiles, 0);
  ArgPos := 0;
  while ArgPos < Args.Count do
    if (Args[ArgPos] = '--image') and (ArgPos + 1 < Args.Count) then
    begin
      Insert(Args[ArgPos + 1], ImageFiles, Length(ImageFiles));
      Args.Delete(ArgPos);
      Args.Delete(ArgPos);
    end
    else Inc(ArgPos);
  if not ParseArgs(Args, Opt) then
  begin
    WriteLn(StdErr, 'Error: ', Opt.ErrorMsg);
    Halt(1);
  end;
  Args.Free;
  Engine := TChatEngine.Create();
  NoticePrinter := TNoticeToStdErr.Create();
  Engine.OnNotice := @NoticePrinter.Write;
  // A load error is one stderr line and exit code 1, never an unhandled exception.
  try
    LoadOK := Engine.LoadModel(Opt, ErrorMsg);
  except
    on E: Exception do
    begin
      WriteLn(StdErr, 'Error: ', E.Message);
      Halt(1);
    end;
  end;
  if not LoadOK then
  begin
    WriteLn(StdErr, 'Error: ', ErrorMsg);
    Halt(1);
  end;
  ImagePadId := Engine.Tokenizer.TokenToId('<|image_pad|>');
  SetLength(Attachments, Length(ImageFiles));
  Content := '';
  for FilePos := 0 to High(ImageFiles) do
  begin
    Attachments[FilePos] := ChatAttachment(cakImage,
      LoadChatAttachmentFile(ImageFiles[FilePos], Kind));
    Content := Content + ChatAttachmentMarker(cakImage);
  end;
  Content := Content + Engine.Opt.Prompt;
  NewTokens := Engine.Opt.MaxNewTokens;
  // Turn 1: one token, so the session output is the last prompt row's logits.
  Engine.Opt.MaxNewTokens := 1;
  Engine.ChatReply([ChatMessage('user', Content)], Attachments, Engine.Opt);
  WriteLn('{"top_logits": ', TopLogitsJson(Engine.Session.Output()), ',');
  FirstAttachmentMs := Engine.LastAttachmentMs;
  FirstTTFTMs := Engine.LastTTFTMs;
  FirstPrefillMs := Engine.LastPrefillMs;
  // CachedTokens ends one id before the last sampled one.
  Engine.Opt.MaxNewTokens := NewTokens + 1;
  Reply := Engine.ChatReply([ChatMessage('user', Content)], Attachments,
    Engine.Opt);
  PromptLen := Engine.LastPromptTokens;
  ImageRows := 0;
  for TokenPos := 0 to PromptLen - 1 do
    if Engine.CachedTokens[TokenPos] < 0 then Inc(ImageRows);
  WriteLn(' "image_rows": ', ImageRows, ',');
  WriteLn(' "vision_on": ', LowerCase(BoolToStr(Engine.HasMM, true)), ',');
  WriteLn(Format(' "attachment_ms": %.0f, "prefill_ms": %d, "decode_ms": %d,' +
    ' "decode_tokens": %d,', [Engine.LastAttachmentMs, Engine.LastPrefillMs,
    Engine.LastDecodeMs, Engine.LastDecodeTokens]));
  // Turn 1 encodes the attachments (towers loaded included); turn 2 reuses them.
  WriteLn(Format(' "turn1_attachment_ms": %.0f, "turn1_prefill_ms": %d,' +
    ' "turn1_ttft_ms": %d,', [FirstAttachmentMs, FirstPrefillMs, FirstTTFTMs]));
  WriteLn(' "input_ids": ', IdsJson(Engine.CachedTokens, 0, PromptLen - 1), ',');
  WriteLn(' "generated_ids": ', IdsJson(Engine.CachedTokens, PromptLen,
    High(Engine.CachedTokens)), ',');
  WriteLn(' "reply": "', StringToJSONString(Reply), '"}');
  for TokenPos := 0 to High(Attachments) do Attachments[TokenPos].Data.Free;
  Engine.Free;
  NoticePrinter.Free;
end.
