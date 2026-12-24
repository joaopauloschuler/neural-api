unit nclocalbackend;

(*
nclocalbackend: a checkpoint loaded into this process through TChatEngine. The
only NeuralCoder unit that uses the units of neural/.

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

uses
  contnrs, ncbackend, neuralchat, neuralchatengine;

type
  // A picture of the conversation that the PNG reader cannot decode.
  TNCRefusedPicture = record
    PNG: string; // shared with the conversation, not a copy
    Reason: string;
  end;
  TNCRefusedPictures = array of TNCRefusedPicture;

  // Coded by Claude (AI).
  TNCLocalBackend = class(TNCBackend)
  private
    FEngine: TChatEngine;
    FOwnsEngine: boolean;
    FOnNotice: TNCTextEvent;
    FPreviousPrefillStep, FPreviousDecodeStep: TChatNotifyEvent;
    FScanner: TNCStopScanner; // of the Generate call in progress
    FRefusedPictures: TNCRefusedPictures;
    FDecodedPictureCount: integer;
    function RefusedPicturePos(const PNG: string): integer;
    // Forgets the refused pictures that Messages no longer has.
    procedure KeepRefusedPicturesOf(const Messages: TNCMessages);
    function RefusedPictureCount(): integer;
    // Passes on the notices of an own engine, but not the one on a full context: it
    // names commands of another program, and the front end reports that itself.
    procedure TakeNotice(const S: string);
    procedure TakeToken(const S: string);
    procedure EndDecoding();
    // The step events of the engine: the previous handler, then the stop check.
    procedure PrefillStep();
    procedure DecodeStep();
    // True when the chat template already opened the <think> section, so that
    // the reply starts inside it.
    function PromptOpensReasoning(const ChatMessages: TChatMessages): boolean;
    function ReplyReasoningEffort(): TChatReasoningEffort;
    // How ChatReply renders a conversation.
    function ReplyTemplateOptions(): TChatTemplateOptions;
    // MessagesForTemplate with a placeholder for each picture; one that the
    // checkpoint cannot take becomes a line of text. ExtraTokens is what the
    // placeholders grow by. Sources (nil: none) receives the pictures.
    function MessagesWithPictures(const Messages: TNCMessages;
      Sources: TFPObjectList; out ExtraTokens: integer): TChatMessages;
  public
    // Loads the checkpoint Options names; raises ENCBackendError when it
    // cannot. OnNotice receives the progress lines of the engine.
    constructor Create(const Options: TChatOptions; OnNotice: TNCTextEvent);
    // Borrows a loaded engine, which has to outlive the backend. Generate leaves
    // its settings and events as they were; its OnToken gets no text meanwhile.
    constructor CreateBorrowed(Engine: TChatEngine);
    destructor Destroy(); override;
    function Generate(const Messages: TNCMessages;
      const StopStrings: array of string;
      OnText: TNCTextEvent): TNCReply; override;
    function ContextLength(): integer; override;
    // Exact: what the tokenizer makes of the rendered conversation.
    function CountTokens(const Messages: TNCMessages): integer; override;
    // Whether the checkpoint has a vision tower that is on.
    function TakesPictures(): boolean; override;
    // Pictures decoded so far. No pixels are kept: the engine asks for them when
    // it encodes a picture and keeps the result while its tokens are cached.
    property DecodedPictureCount: integer read FDecodedPictureCount;
    property RefusedPictures: integer read RefusedPictureCount;
  end;

// Messages as the chat template of ChatFormat takes them: the system prompt
// opens the first user message where the template has no system role.
function MessagesForTemplate(ChatFormat: TNeuralChatFormat;
  const Messages: TNCMessages): TChatMessages;

implementation

uses
  Classes, SysUtils, StrUtils, FPImage, FPReadPNG, neuralvolume, neuraldatasets,
  nctags;

const
  csNoRawFormat = '--format raw has no chat roles; NeuralCoder needs a chat format';

type
  // Leaves the prefill of the engine.
  ENCPrefillStopped = class(Exception);
  // Leaves it too: Generate starts again without the picture.
  ENCPictureRefused = class(Exception);

  // Decodes a picture of the conversation when the engine encodes it.
  // Coded by Claude (AI).
  TNCPictureSource = class(TChatImageSource)
  private
    FBackend: TNCLocalBackend;
    FPNG: string;
  public
    constructor Create(Backend: TNCLocalBackend; const Picture: TNCPicture);
    function CreatePixels(): TNNetVolume; override;
  end;

function MessagesForTemplate(ChatFormat: TNeuralChatFormat;
  const Messages: TNCMessages): TChatMessages;
var
  MessagePos, SystemCount, TextStart: integer;
  Content: string;
begin
  SystemCount := 0;
  if (ChatFormat in [cfGemma, cfMistral]) and (Length(Messages) > 1) and
    (Messages[0].Role = nrSystem) then SystemCount := 1;
  SetLength(Result, Length(Messages) - SystemCount);
  for MessagePos := SystemCount to High(Messages) do
  begin
    Content := Messages[MessagePos].Content;
    if (SystemCount = 1) and (MessagePos = 1) then
      Content := Messages[0].Content + LineEnding + LineEnding + Content;
    // These templates frame the reasoning themselves: a <think> left in the
    // content would be a second one, or one without an end.
    if (Messages[MessagePos].Role = nrAssistant) and
      (ChatFormat in [cfQwen3_5, cfQwen3_8]) then
    begin
      TextStart := AnswerStart(Content);
      if TextStart = 0 then Content := ''
      else Content := Copy(Content, TextStart, MaxInt);
    end;
    Result[MessagePos - SystemCount] := ChatMessage(
      csRoleNames[Messages[MessagePos].Role], Content);
  end;
end;

// The pixels as LoadChatAttachmentFile gives them for the same file.
procedure DecodePNG(const PNG: string; Volume: TNNetVolume);
var
  Stream: TMemoryStream;
  Image: TFPMemoryImage;
  Reader: TFPReaderPNG;
begin
  Reader := nil;
  Image := nil;
  Stream := TMemoryStream.Create();
  try
    Stream.WriteBuffer(PChar(PNG)^, Length(PNG));
    Stream.Position := 0;
    Reader := TFPReaderPNG.Create();
    Image := TFPMemoryImage.Create(1, 1);
    Image.LoadFromStream(Stream, Reader);
    LoadImageIntoVolume(Image, Volume);
  finally
    Image.Free;
    Reader.Free;
    Stream.Free;
  end;
end;

{ TNCPictureSource }

constructor TNCPictureSource.Create(Backend: TNCLocalBackend;
  const Picture: TNCPicture);
begin
  inherited Create();
  FBackend := Backend;
  FPNG := Picture.PNG;
  Width := Picture.Width;
  Height := Picture.Height;
  ContentHash := ChatContentHash(PChar(FPNG), Length(FPNG));
end;

function TNCPictureSource.CreatePixels(): TNNetVolume;
var
  Refused: TNCRefusedPicture;
begin
  Inc(FBackend.FDecodedPictureCount);
  Result := TNNetVolume.Create();
  try
    DecodePNG(FPNG, Result);
    if (Result.SizeX <> Width) or (Result.SizeY <> Height) then
      raise Exception.CreateFmt('its file has %dx%d pixels', [Result.SizeX,
        Result.SizeY]);
  except
    on E: Exception do
    begin
      FreeAndNil(Result);
      Refused.PNG := FPNG;
      Refused.Reason := E.Message;
      Insert(Refused, FBackend.FRefusedPictures,
        Length(FBackend.FRefusedPictures));
      raise ENCPictureRefused.Create(E.Message);
    end;
  end;
end;

{ TNCLocalBackend }

constructor TNCLocalBackend.Create(const Options: TChatOptions;
  OnNotice: TNCTextEvent);
var
  ErrorMsg: string;
  LoadOptions: TChatOptions;
begin
  inherited Create();
  if LowerCase(Options.FormatName) = 'raw' then
    raise ENCBackendError.Create(csNoRawFormat);
  FOwnsEngine := true;
  FEngine := TChatEngine.Create();
  FOnNotice := OnNotice;
  FEngine.OnNotice := @TakeNotice;
  // Files and command output reach the model as text, not as control tokens.
  LoadOptions := Options;
  LoadOptions.PlainTextContent := true;
  if not FEngine.LoadModel(LoadOptions, ErrorMsg) then
    raise ENCBackendError.Create(ErrorMsg);
end;

constructor TNCLocalBackend.CreateBorrowed(Engine: TChatEngine);
begin
  inherited Create();
  if not Engine.Loaded then
    raise ENCBackendError.Create('the chat engine has no loaded model');
  if Engine.RawMode then raise ENCBackendError.Create(csNoRawFormat);
  FEngine := Engine;
end;

destructor TNCLocalBackend.Destroy();
begin
  if FOwnsEngine then FEngine.Free;
  inherited Destroy();
end;

procedure TNCLocalBackend.TakeNotice(const S: string);
begin
  if Assigned(FOnNotice) and not AnsiStartsStr('[context window full', S) then
    FOnNotice(S);
end;

procedure TNCLocalBackend.TakeToken(const S: string);
begin
  FScanner.Add(S);
  if FScanner.Stopped then EndDecoding();
end;

procedure TNCLocalBackend.EndDecoding();
begin
  // The engine has no stop strings. Its decode loop ends normally once the
  // conversation is as long as SeqLen; raising an exception would end it too, but
  // drop the KV cache, and every step would prefill the whole conversation.
  FEngine.SeqLen := 0;
end;

procedure TNCLocalBackend.PrefillStep();
begin
  if Assigned(FPreviousPrefillStep) then FPreviousPrefillStep();
  // Only an exception ends the prefill; the engine then empties its KV cache.
  if StopRequested() then raise ENCPrefillStopped.Create('');
end;

procedure TNCLocalBackend.DecodeStep();
begin
  if Assigned(FPreviousDecodeStep) then FPreviousDecodeStep();
  if StopRequested() then EndDecoding();
end;

function TNCLocalBackend.ReplyReasoningEffort(): TChatReasoningEffort;
begin
  if AvoidsReasoning then Result := reOff
  else Result := FEngine.Opt.ReasoningEffort;
end;

function TNCLocalBackend.ReplyTemplateOptions(): TChatTemplateOptions;
begin
  Result := ChatTemplateOptions({AddGenerationPrompt=}true,
    {ContinueFinalMessage=}false, ReplyReasoningEffort(), {PlainTextContent=}true);
end;

function TNCLocalBackend.ContextLength(): integer;
begin
  Result := FEngine.SeqLen;
end;

function TNCLocalBackend.TakesPictures(): boolean;
begin
  Result := FEngine.HasMM and FEngine.MMMarkersOK and FEngine.MMConfig.HasVision;
end;

function TNCLocalBackend.RefusedPicturePos(const PNG: string): integer;
begin
  Result := High(FRefusedPictures);
  while (Result >= 0) and (FRefusedPictures[Result].PNG <> PNG) do Dec(Result);
end;

procedure TNCLocalBackend.KeepRefusedPicturesOf(const Messages: TNCMessages);
var
  Kept: TNCRefusedPictures;
  Refused: TNCRefusedPicture;
  Message: TNCMessage;
  Picture: TNCPicture;
  IsInMessages: boolean;
begin
  if Length(FRefusedPictures) = 0 then exit;
  Kept := nil;
  for Refused in FRefusedPictures do
  begin
    IsInMessages := false;
    for Message in Messages do
      for Picture in Message.Pictures do
        IsInMessages := IsInMessages or (Picture.PNG = Refused.PNG);
    if IsInMessages then Insert(Refused, Kept, Length(Kept));
  end;
  FRefusedPictures := Kept;
end;

function TNCLocalBackend.RefusedPictureCount(): integer;
begin
  Result := Length(FRefusedPictures);
end;

function TNCLocalBackend.MessagesWithPictures(const Messages: TNCMessages;
  Sources: TFPObjectList; out ExtraTokens: integer): TChatMessages;
var
  MessagePos, SystemCount, TokenCount, RefusedPos: integer;
  Picture: TNCPicture;
  ModelTakesPictures: boolean;
begin
  ExtraTokens := 0;
  Result := MessagesForTemplate(FEngine.ChatFormat, Messages);
  ModelTakesPictures := TakesPictures();
  SystemCount := Length(Messages) - Length(Result);
  for MessagePos := SystemCount to High(Messages) do
    for Picture in Messages[MessagePos].Pictures do
      with Result[MessagePos - SystemCount] do
      if not ModelTakesPictures then
        Content := Content + LineEnding + Format('[The picture %s is not' +
          ' attached: this model takes no pictures]', [Picture.Name])
      else try
        TokenCount := FEngine.ImagePromptTokens(Picture.Width, Picture.Height,
          FEngine.Opt);
        RefusedPos := RefusedPicturePos(Picture.PNG);
        if RefusedPos >= 0 then
          raise Exception.Create(FRefusedPictures[RefusedPos].Reason);
        if Assigned(Sources) then
          Sources.Add(TNCPictureSource.Create(Self, Picture));
        Insert(FEngine.MMConfig.ImagePlaceholderText, LeadingTokens,
          Length(LeadingTokens));
        Inc(ExtraTokens, TokenCount - 1);
      except
        on E: Exception do
          Content := Content + LineEnding + Format('[The picture %s (%dx%d) is' +
            ' not attached, this model cannot take it: %s]', [Picture.Name,
            Picture.Width, Picture.Height, E.Message]);
      end;
end;

function TNCLocalBackend.CountTokens(const Messages: TNCMessages): integer;
var
  ChatMessages: TChatMessages;
  ExtraTokens: integer;
begin
  Result := inherited CountTokens(Messages);
  if not Assigned(FEngine.Tokenizer) then exit;
  try
    ChatMessages := MessagesWithPictures(Messages, nil, ExtraTokens);
    Result := ExtraTokens + Length(EncodeChat(FEngine.Tokenizer,
      FEngine.ChatFormat, ChatMessages, ReplyTemplateOptions()));
  except
    on ENeuralChatError do ; // the template refuses the messages: the estimate
  end;
end;

function TNCLocalBackend.PromptOpensReasoning(
  const ChatMessages: TChatMessages): boolean;
begin
  Result := AnsiEndsStr(csReasoningOpen, TrimRight(ApplyChatTemplate(
    FEngine.ChatFormat, ChatMessages, ReplyTemplateOptions())));
end;

function TNCLocalBackend.Generate(const Messages: TNCMessages;
  const StopStrings: array of string; OnText: TNCTextEvent): TNCReply;
var
  ChatMessages: TChatMessages;
  Sources: TFPObjectList; // of TNCPictureSource
  Attachments: TChatAttachments;
  EngineSeqLen, ExtraTokens, PicturePos: integer;
  IsFirstTry, IsPictureRefused: boolean;
  PreviousToken: TChatTextEvent;
  ReplyOptions: TChatOptions; // a copy: a borrowed engine keeps its setting
begin
  FInputTokens := 0;
  FOutputTokens := 0;
  ReplyOptions := FEngine.Opt;
  ReplyOptions.PlainTextContent := true;
  ReplyOptions.ReasoningEffort := ReplyReasoningEffort();
  if (MaxReplyTokens > 0) and (MaxReplyTokens < ReplyOptions.MaxNewTokens) then
    ReplyOptions.MaxNewTokens := MaxReplyTokens;
  EngineSeqLen := FEngine.SeqLen;
  PreviousToken := FEngine.OnToken;
  FPreviousPrefillStep := FEngine.OnPrefillStep;
  FPreviousDecodeStep := FEngine.OnDecodeStep;
  Sources := nil;
  KeepRefusedPicturesOf(Messages);
  FScanner := TNCStopScanner.Create(StopStrings, OnText);
  try
    Sources := TFPObjectList.Create({FreeObjects=}true);
    FEngine.OnToken := @TakeToken;
    FEngine.OnPrefillStep := @PrefillStep;
    FEngine.OnDecodeStep := @DecodeStep;
    IsFirstTry := true;
    repeat
      IsPictureRefused := false;
      Sources.Clear();
      ChatMessages := MessagesWithPictures(Messages, Sources, ExtraTokens);
      SetLength(Attachments, Sources.Count);
      for PicturePos := 0 to High(Attachments) do
        Attachments[PicturePos] := ChatImageAttachment(
          TChatImageSource(Sources[PicturePos]));
      try
        if IsFirstTry and PromptOpensReasoning(ChatMessages) then
          FScanner.Add(csReasoningOpen + LineEnding);
        IsFirstTry := false;
        FEngine.ChatReply(ChatMessages, Attachments, ReplyOptions);
      except
        on ENCPrefillStopped do ;
        // Before the first token of the reply. Each refusal leaves one picture less.
        on ENCPictureRefused do IsPictureRefused := true;
        on E: ENeuralChatError do raise ENCBackendError.Create(E.Message);
        on E: EChatOpenCLFailure do raise ENCBackendError.Create(E.Message);
      end;
    until not IsPictureRefused;
    FInputTokens := FEngine.LastPromptTokens;
    FOutputTokens := FEngine.LastCompletionTokens;
    Result.Text := FScanner.Text;
    if FEngine.ContextFull then Result.StopReason := nsrContextFull
    else if FScanner.Stopped then Result.StopReason := nsrStopString
    else if StopRequested() then Result.StopReason := nsrStopped
    else if FEngine.LastFinishReason = 'stop' then
      Result.StopReason := nsrEndOfReply
    else Result.StopReason := nsrTokenLimit;
  finally
    FEngine.SeqLen := EngineSeqLen;
    FEngine.OnToken := PreviousToken;
    FEngine.OnPrefillStep := FPreviousPrefillStep;
    FEngine.OnDecodeStep := FPreviousDecodeStep;
    FreeAndNil(FScanner);
    Sources.Free;
  end;
end;

end.
