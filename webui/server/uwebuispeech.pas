unit uwebuispeech;

(*
uwebuispeech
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

// uwebuispeech -- the Speak feature of WebUIServer:
//   POST /api/speech  {"text", "voice"?, "speed"?, "model"?, "series"?} -> the job
//   POST /api/speech/join  {"series_id"} -> the clips of a series as one clip
// The HTTP thread checks the request; a TWebUISpeechJob (a
// TWebUIGenerateJob of kind "speech") loads the catalogue entry of family
// "kokoro" into a TKokoroSession when needed (its stage A on the graphics
// card when the engine settings say so) and speaks the text into a WAV
// of the output store, with subtitles beside it (.srt and .vtt) from the
// times of its tokens. The voices of an entry are in GET /api/checkpoints/<id>.
// The join runs on the HTTP thread: it copies the samples of stored WAVs and
// shifts the times of their subtitles.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, SyncObjs, fpjson, fphttpserver, neuralpretrained,
  neuralkokorosession, neuralchathttp, uwebuioptions, uwebuijobs, uwebuihttp,
  uwebuicheckpoints, uwebuioutputs, uwebuitranscribe;

const
  // The clips of one series, the texts of one press of Speak.
  csWebUISpeechMinSeriesParts = 2;
  csWebUISpeechMaxSeriesParts = 10;
  // The silence between two clips of a joined file.
  csWebUISpeechJoinPauseMs = 300;

type
  // A loaded speech checkpoint: owns its session.
  TWebUISpeechCheckpoint = specialize TWebUISessionCheckpoint<TKokoroSession>;

  // Speaks Settings.text with Settings.voice at Settings.speed into a WAV.
  TWebUISpeechJob = class(TWebUIGenerateJob)
  private
    FChunkIndex, FChunkCount: integer;
    // TNNetKokoro.OnChunk: progress per text part, test delay, cancel.
    procedure ChunkStep(ChunkIndex, ChunkCount: integer);
    // TNNetKokoro.OnStage: progress inside a part and cancel, no test delay.
    procedure StageStep(StageIndex, StageCount: integer);
  protected
    function LoadCheckpoint(const Local: TWebUICheckpointLocal):
      TWebUILoadedCheckpoint; override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
    function EngineSettingKinds(): TWebUIEngineSettingSet; override;
  public
    constructor Create(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer);
  end;

  // POST /api/speech and /api/speech/join. The catalogue and the store are not owned.
  TWebUISpeechFeature = class(TWebUIGenerateFeature)
  private
    FJoinLock: TCriticalSection;   // one join at a time
    procedure HandleJoin(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  protected
    function CheckRequest(RequestObject: TJSONObject;
      out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
    function CreateJob(Entry: TWebUICheckpointEntry;
      Settings: TJSONObject): TWebUIGenerateJob; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
    // The clips of series SeriesId as one stored clip, made unless there is one (IsMade
    // false); true with its Item (caller frees), else false with the refusal.
    function JoinSeries(const SeriesId: string; out Item: TJSONObject;
      out IsMade: boolean; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
  end;

// Checks a POST /api/speech body: true with Entry and Settings (text, voice,
// speed, series; caller frees), else false with Status, ErrorCode and ErrorText.
function CheckSpeechRequest(Catalogue: TWebUICheckpointCatalogue;
  RequestObject: TJSONObject; out Entry: TWebUICheckpointEntry;
  out Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
// The spoken words of Report for GroupSubtitleCues. A word ends where its last
// sound does, so the time of a full stop is no part of it.
function SpeechWords(const Report: TKokoroTextReport): TWebUITimedTexts;

implementation

uses
  neuralaudio, neuralg2p, neuralhftokenizer;

// The optional "series" of a request: Series is a new object, nil when absent;
// false with series_invalid.
function CheckSpeechSeries(RequestObject: TJSONObject; out Series: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  SeriesId: string;
  PartIndex, PartCount: integer;
begin
  Series := nil;
  Node := FindRequestValue(RequestObject, 'series');
  if Node = nil then Exit(true);
  if Node is TJSONObject then
  begin
    SeriesId := TJSONObject(Node).Get('id', '');
    PartIndex := 0;
    PartCount := 0;
    if TJSONObject(Node).Find('part') is TJSONIntegerNumber then
      PartIndex := TJSONObject(Node).Integers['part'];
    if TJSONObject(Node).Find('part_count') is TJSONIntegerNumber then
      PartCount := TJSONObject(Node).Integers['part_count'];
    if IsWebUIOutputId(SeriesId) and (PartIndex >= 1) and (PartIndex <= PartCount) and
      (PartCount >= csWebUISpeechMinSeriesParts) and
      (PartCount <= csWebUISpeechMaxSeriesParts) then
    begin
      Series := TJSONObject.Create(['id', SeriesId, 'part', PartIndex,
        'part_count', PartCount]);
      Exit(true);
    end;
  end;
  Result := WebUIRefuse(400, 'series_invalid', Format('"series" must have an' +
    ' "id" of 1 to %d characters a-z, 0-9 and "-", a "part_count" from %d to %d' +
    ' and a "part" from 1 to "part_count".', [csWebUIMaxOutputIdLength,
    csWebUISpeechMinSeriesParts, csWebUISpeechMaxSeriesParts]), Status,
    ErrorCode, ErrorText);
end;

function CheckSpeechRequest(Catalogue: TWebUICheckpointCatalogue;
  RequestObject: TJSONObject; out Entry: TWebUICheckpointEntry;
  out Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  Text, VoiceId, VoiceName, Accent, Gender: string;
  Speed: double;
  Series: TJSONObject;
begin
  Settings := nil;
  if not FindGenerateEntry(Catalogue, RequestObject, 'speech', 'voice model',
    Entry, Status, ErrorCode, ErrorText) then
    Exit(false);
  if not CheckRequestPrompt(RequestObject, 'text', 'There is no text to speak.' +
    ' Type the text, then press Speak.', 'The text has %d characters; this' +
    ' voice model reads at most %d in one go. Shorten the text and press Speak' +
    ' again.', csWebUISpeechMaxTextChars, Text, Status, ErrorCode, ErrorText) then
    Exit(false);
  Node := FindRequestValue(RequestObject, 'voice');
  VoiceId := Entry.DefaultVoice;
  if Node <> nil then
  begin
    if not (Node is TJSONString) then
      Exit(WebUIRefuse(400, 'voice_unknown', '"voice" must be a voice name' +
        ' such as af_heart. Choose a voice in the list and press Speak again.',
        Status, ErrorCode, ErrorText));
    VoiceId := Node.AsString;
  end;
  if (Length(VoiceId) > 64) or not Entry.HasVoice(VoiceId) then
    Exit(WebUIRefuse(400, 'voice_unknown', Format('"%s" is not a voice of %s.' +
      ' Choose a voice in the list and press Speak again.',
      [Copy(VoiceId, 1, 64), Entry.Name]), Status, ErrorCode, ErrorText));
  if not IsVoiceOnDisk(Entry, VoiceId) then
  begin
    KokoroVoiceDisplay(VoiceId, VoiceName, Accent, Gender);
    Exit(WebUIRefuse(409, 'voice_not_downloaded', Format('The voice %s is not' +
      ' on the server. Choose another voice and press Speak again.',
      [VoiceName]), Status, ErrorCode, ErrorText));
  end;
  Speed := 1;
  if Entry.Defaults <> nil then Speed := Entry.Defaults.Get('speed', 1.0);
  Node := FindRequestValue(RequestObject, 'speed');
  if Node <> nil then
  begin
    if not (Node is TJSONNumber) then
      Exit(WebUIRefuse(400, 'speed_out_of_range', '"speed" must be a number.' +
        ' Move the Speed slider and press Speak again.', Status, ErrorCode,
        ErrorText));
    Speed := Node.AsFloat;
  end;
  if not ((Speed >= csWebUISpeechMinSpeed) and
    (Speed <= csWebUISpeechMaxSpeed)) then
    Exit(WebUIRefuse(400, 'speed_out_of_range', Format('The speed must be' +
      ' from %.1f to %.1f. Move the Speed slider and press Speak again.',
      [csWebUISpeechMinSpeed, csWebUISpeechMaxSpeed]), Status, ErrorCode,
      ErrorText));
  if not CheckSpeechSeries(RequestObject, Series, Status, ErrorCode,
    ErrorText) then
    Exit(false);
  Settings := TJSONObject.Create(['text', Text, 'voice', VoiceId,
    'speed', Speed]);
  if Series <> nil then Settings.Add('series', Series);
  Result := true;
end;

{ TWebUISpeechJob }

constructor TWebUISpeechJob.Create(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create('speech', ATitle, ACatalogue, ASlot, AStore, AEntry,
    ASettings, 'wav', AStepDelayMs);
  FDoingText := 'speaking the text';
  FSmallerText := 'Shorten the text or choose a smaller model.';
end;

function TWebUISpeechJob.LoadCheckpoint(const Local: TWebUICheckpointLocal):
  TWebUILoadedCheckpoint;
var
  Options: TKokoroSessionOptions;
  OpenCL: TWebUIOpenCLChoice;
  Session: TKokoroSession;
  Loaded: TWebUISpeechCheckpoint;
begin
  // KokoroTTS's defaults: dictionaries in <snapshot>/misaki, voices in
  // <snapshot>/voices, every CPU thread.
  Options := DefaultKokoroSessionOptions();
  Options.ModelDir := Local.SourceDirs[0];
  Options.VoiceName := Local.Entry.DefaultVoice;
  OpenCL := OpenCLChoice();
  Options.Gpu := OpenCL.IsEnabled;
  Options.GpuPlatform := OpenCL.PlatformIndex;
  Options.GpuDevice := OpenCL.DeviceIndex;
  Session := nil;
  try
    AddPhase('Reading the voice model');
    Session := TKokoroSession.Create(Options);
    ReportCompute({$IFDEF OpenCL}Session.Kokoro.OpenCLEnabled(){$ELSE}false{$ENDIF},
      Session.ComputeDescription);
    CheckCancelled();
    AddPhase('Reading the pronunciation dictionaries');
    Session.CheckTextInput();
  except
    Session.Free;
    raise;
  end;
  Loaded := TWebUISpeechCheckpoint.Create(Local.Entry.Id, Local.Entry.Name);
  Loaded.Session := Session;
  Result := Loaded;
end;

procedure TWebUISpeechJob.ChunkStep(ChunkIndex, ChunkCount: integer);
begin
  FChunkIndex := ChunkIndex;
  FChunkCount := ChunkCount;
  ReportStep(ChunkIndex / ChunkCount, ChunkIndex + 1, ChunkCount,
    Format('Part %d of %d', [ChunkIndex + 1, ChunkCount]));
end;

procedure TWebUISpeechJob.StageStep(StageIndex, StageCount: integer);
begin
  ReportProgress((FChunkIndex + StageIndex / StageCount) / FChunkCount,
    FChunkIndex + 1, FChunkCount, Format('Part %d of %d',
    [FChunkIndex + 1, FChunkCount]));
  CheckCancelled();
end;

// True for a token read as a word, or with a letter or digit when the G2P could
// not read it; false for punctuation.
function IsWordToken(const Token: TNeuralG2PToken): boolean;
var
  Position: integer;
begin
  Result := true;
  Position := 1;
  if Token.IsKnown then
  begin
    while Position <= Length(Token.Phonemes) do
      if IsLetterCP(NextCodePoint(Token.Phonemes, Position)) then exit;
  end
  else
    for Position := 1 to Length(Token.Text) do
      if Token.Text[Position] in ['A'..'Z', 'a'..'z', '0'..'9', #128..#255] then exit;
  Result := false;
end;

function SpeechWords(const Report: TKokoroTextReport): TWebUITimedTexts;
var
  Piece: TWebUITimedText;     // the tokens since the last white space
  IsPieceWord, IsLastWord: boolean;   // Piece, the last of Result: more than punctuation

  procedure EndPiece();
  begin
    if Piece.Text = '' then exit;
    if Result = nil then Result := [Piece]
    else if IsPieceWord and IsLastWord then
    begin
      Piece.Text := ' ' + Piece.Text;
      Insert(Piece, Result, Length(Result));
    end
    else
    begin
      // Punctuation alone joins the word before it, at the start the one after it.
      Result[High(Result)].Text += ' ' + Piece.Text;
      if IsPieceWord then
      begin
        Result[High(Result)].StartSeconds := Piece.StartSeconds;
        Result[High(Result)].EndSeconds := Piece.EndSeconds;
      end;
    end;
    IsLastWord := IsLastWord or IsPieceWord;
    Piece.Text := '';
    IsPieceWord := false;
  end;

var
  ChunkPos, TokenPos: integer;
  Times: TKokoroTokenTimeArray;
  Token: TNeuralG2PToken;
begin
  Result := nil;
  Piece := Default(TWebUITimedText);
  IsPieceWord := false;
  IsLastWord := false;
  for ChunkPos := 0 to High(Report) do
  begin
    Times := KokoroTokenTimes(Report[ChunkPos]);
    for TokenPos := 0 to High(Times) do
    begin
      if Times[TokenPos].IsBeyondCut then break;
      Token := Report[ChunkPos].G2PChunk.Tokens[TokenPos];
      if IsWordToken(Token) or (Piece.Text = '') then
      begin
        if not IsPieceWord then
          Piece.StartSeconds := Times[TokenPos].FirstSample / KokoroSampleRate;
        Piece.EndSeconds := Times[TokenPos].EndSample / KokoroSampleRate;
        IsPieceWord := IsWordToken(Token);
      end;
      Piece.Text += Token.Text;
      if Token.Whitespace <> '' then EndPiece();
    end;
    EndPiece();
  end;
end;

// The G2P outcomes of Report: a part cut to the chunk limit, the phoneme
// symbols outside the vocab, and words the G2P could not read.
procedure AddTextOutcomes(const Report: TKokoroTextReport; Info: TJSONObject);
var
  ChunkPos, UnknownWordCount: integer;
  IsTruncated: boolean;
  SkippedSymbols: string;
  Token: TNeuralG2PToken;
begin
  IsTruncated := false;
  SkippedSymbols := '';
  UnknownWordCount := 0;
  for ChunkPos := 0 to High(Report) do
  begin
    IsTruncated := IsTruncated or Report[ChunkPos].G2PChunk.IsTruncated;
    SkippedSymbols := SkippedSymbols + Report[ChunkPos].SkippedSymbols;
    for Token in Report[ChunkPos].G2PChunk.Tokens do
      if not Token.IsKnown and IsWordToken(Token) then Inc(UnknownWordCount);
  end;
  Info.Add('truncated', IsTruncated);
  Info.Add('skipped_symbols', SkippedSymbols);
  Info.Add('unknown_word_count', UnknownWordCount);
end;

procedure TWebUISpeechJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Session: TKokoroSession;
  Line: TKokoroLineResult;
  VoiceId, VoiceName, Accent, Gender: string;

  // Subtitles are an extra: their failure keeps the clip.
  procedure WriteSubtitles();
  begin
    try
      SaveSubtitleFiles(CompanionTempName('srt'), CompanionTempName('vtt'),
        GroupSubtitleCues(SpeechWords(Line.Report)));
      AddCompanion('srt', 'srt');
      AddCompanion('vtt', 'vtt');
    except
      on E: Exception do
      begin
        WriteLn('[subtitles failed] job ', Self.Id, ': ', E.ClassName, ': ', E.Message);
        AddPhase('The subtitles could not be made');
      end;
    end;
  end;

begin
  Session := (Loaded as TWebUISpeechCheckpoint).Session;
  VoiceId := Settings.Get('voice', Entry.DefaultVoice);
  if Session.Voice.Name <> VoiceId then Session.SelectVoice(VoiceId);
  Session.Speed := Settings.Get('speed', 1.0);
  FChunkIndex := 0;
  FChunkCount := 1;
  Session.Kokoro.OnChunk := @ChunkStep;
  Session.Kokoro.OnStage := @StageStep;
  try
    try
      Line := Session.SpeakTextToWav(Settings.Get('text', ''), FileName);
    except
      on E: EKokoroNoWords do
        raise EWebUIOutputError.Create('The text has no words that can be' +
          ' spoken. Type words in English, then press Speak again.');
    end;
  finally
    Session.Kokoro.OnChunk := nil;
    Session.Kokoro.OnStage := nil;
  end;
  ReportProgress(1, Length(Line.Report), Length(Line.Report), '');
  KokoroVoiceDisplay(VoiceId, VoiceName, Accent, Gender);
  Info.Add('duration_seconds', Line.SampleCount / KokoroSampleRate);
  Info.Add('sample_rate', KokoroSampleRate);
  Info.Add('part_count', Length(Line.Report));
  Info.Add('voice_name', VoiceName);
  AddTextOutcomes(Line.Report, Info);
  WriteSubtitles();
end;

function TWebUISpeechJob.EngineSettingKinds(): TWebUIEngineSettingSet;
begin
  Result := csWebUIOpenCLEngineSettings;
end;

function TWebUISpeechJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The text could not be spoken (' + Reason + '). Change the text' +
    ' and press Speak again.';
end;

{ TSpeechSeries }

type
  // One stored clip of a series.
  TSpeechSeriesPart = record
    Item: TJSONObject;       // the output item, owned; nil: not on the server
    Wave: TFileStream;       // owned; after OpenWaves at the first sample
    FrameCount: longword;
  end;

  // The stored clips of one series, in the order of their parts.
  TSpeechSeries = class(TObject)
  private
    FStore: TWebUIOutputStore;
    FParts: array of TSpeechSeriesPart;
    FNumChannels: word;
    FSampleRate: longword;
    function PauseFrameCount(): longword;
    function TotalFrameCount(): int64;
  public
    constructor Create(AStore: TWebUIOutputStore);
    destructor Destroy; override;
    // Takes the clips of series SeriesId out of Items (every speech output, newest
    // first; the newest clip of a part counts). False with series_unknown or series_mismatch.
    function TakeParts(Items: TJSONArray; const SeriesId: string;
      out Status: integer; out ErrorCode, ErrorText: string): boolean;
    // Opens the WAV of every part; false with series_incomplete or series_mismatch.
    function OpenWaves(out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
    procedure CloseWaves();
    // Writes the open WAVs with a pause between two as FileName; false when
    // IsStopping said so.
    function WriteJoined(const FileName: string; IsStopping: TWebUIStopCheck): boolean;
    // The cues of all parts at their times in the joined clip; nil when a part
    // has no valid .vtt file. Call it after OpenWaves.
    function JoinedCues(): TWebUITimedTexts;
    // The settings and info of the joined clip (caller frees).
    function JoinedSettings(const SeriesId: string): TJSONObject;
    function JoinedInfo(): TJSONObject;
    // The checkpoint of part 1: Name is 'id' or 'name'.
    function CheckpointField(const Name: string): string;
  end;

function RefuseSeriesMismatch(out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Result := WebUIRefuse(409, 'series_mismatch', 'The clips of this text do not' +
    ' fit together. Speak the text again to get new clips.', Status, ErrorCode,
    ErrorText);
end;

// The object Name of an output item, or nil.
function ItemObject(Item: TJSONObject; const Name: string): TJSONObject;
begin
  Result := Item.Get(Name, TJSONObject(nil));
end;

// The object Name in the settings of an output item, or nil.
function SettingsObject(Item: TJSONObject; const Name: string): TJSONObject;
begin
  Result := ItemObject(Item, 'settings');
  if Result <> nil then Result := ItemObject(Result, Name);
end;

constructor TSpeechSeries.Create(AStore: TWebUIOutputStore);
begin
  inherited Create;
  FStore := AStore;
end;

destructor TSpeechSeries.Destroy;
var
  PartPos: integer;
begin
  CloseWaves();
  for PartPos := 0 to High(FParts) do FParts[PartPos].Item.Free;
  inherited Destroy;
end;

procedure TSpeechSeries.CloseWaves();
var
  PartPos: integer;
begin
  for PartPos := 0 to High(FParts) do FreeAndNil(FParts[PartPos].Wave);
end;

function TSpeechSeries.TakeParts(Items: TJSONArray; const SeriesId: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  ItemPos, PartIndex, PartCount: integer;
  Series: TJSONObject;
begin
  for ItemPos := Items.Count - 1 downto 0 do
  begin
    Series := SettingsObject(Items.Objects[ItemPos], 'series');
    if (Series = nil) or (Series.Get('id', '') <> SeriesId) then continue;
    PartIndex := Series.Get('part', 0);
    PartCount := Series.Get('part_count', 0);
    if Length(FParts) = 0 then
    begin
      if (PartCount < csWebUISpeechMinSeriesParts) or
        (PartCount > csWebUISpeechMaxSeriesParts) then
        Exit(RefuseSeriesMismatch(Status, ErrorCode, ErrorText));
      SetLength(FParts, PartCount);
    end;
    if (PartCount <> Length(FParts)) or (PartIndex < 1) or
      (PartIndex > PartCount) then
      Exit(RefuseSeriesMismatch(Status, ErrorCode, ErrorText));
    // Oldest to newest: a later clip of the same part replaces an earlier one.
    FParts[PartIndex - 1].Item.Free;
    FParts[PartIndex - 1].Item := TJSONObject(Items.Extract(ItemPos));
  end;
  Result := Length(FParts) > 0;
  if not Result then
    WebUIRefuse(404, 'series_unknown', 'The clips of this text are not on the' +
      ' server. Speak the text again to get all clips.', Status, ErrorCode,
      ErrorText);
end;

// "Clip 2 of 5 is" or "Clips 1, 2 and 4 of 5 are".
function MissingClipsText(const Missing: array of integer; PartCount: integer): string;
var
  MissingPos: integer;
begin
  Result := 'Clip ';
  if Length(Missing) > 1 then Result := 'Clips ';
  for MissingPos := 0 to High(Missing) do
  begin
    if MissingPos > 0 then
      if MissingPos = High(Missing) then Result := Result + ' and '
      else Result := Result + ', ';
    Result := Result + IntToStr(Missing[MissingPos]);
  end;
  Result := Result + ' of ' + IntToStr(PartCount);
  if Length(Missing) > 1 then Result := Result + ' are'
  else Result := Result + ' is';
end;

function TSpeechSeries.OpenWaves(out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  PartPos: integer;
  NumChannels: word;
  SampleRate: longword;
  FileName: string;
  Missing: array of integer;
begin
  Missing := nil;
  for PartPos := 0 to High(FParts) do
  begin
    if FParts[PartPos].Item <> nil then
    begin
      FileName := FStore.KindDir('speech') + FParts[PartPos].Item.Get('file', '');
      try
        FParts[PartPos].Wave := TFileStream.Create(FileName,
          fmOpenRead or fmShareDenyWrite);
      except
        // Deleted since the list was read: missing like the others.
        on EFOpenError do if FileExists(FileName) then raise;
      end;
    end;
    if FParts[PartPos].Wave = nil then Insert(PartPos + 1, Missing, MaxInt);
  end;
  if Length(Missing) > 0 then
    Exit(WebUIRefuse(409, 'series_incomplete', MissingClipsText(Missing,
      Length(FParts)) + ' not on the server. Speak the text again to get all' +
      ' clips.', Status, ErrorCode, ErrorText));
  for PartPos := 0 to High(FParts) do
  begin
    ReadWav16Header(FParts[PartPos].Wave, ExtractFileName(
      FParts[PartPos].Wave.FileName), NumChannels, SampleRate,
      FParts[PartPos].FrameCount);
    if PartPos = 0 then
    begin
      FNumChannels := NumChannels;
      FSampleRate := SampleRate;
    end
    else if (NumChannels <> FNumChannels) or (SampleRate <> FSampleRate) then
      Exit(RefuseSeriesMismatch(Status, ErrorCode, ErrorText));
  end;
  Result := true;
end;

function TSpeechSeries.PauseFrameCount(): longword;
begin
  Result := int64(FSampleRate) * csWebUISpeechJoinPauseMs div 1000;
end;

function TSpeechSeries.TotalFrameCount(): int64;
var
  PartPos: integer;
begin
  Result := int64(High(FParts)) * PauseFrameCount();
  for PartPos := 0 to High(FParts) do Inc(Result, FParts[PartPos].FrameCount);
end;

function TSpeechSeries.WriteJoined(const FileName: string;
  IsStopping: TWebUIStopCheck): boolean;
var
  Joined: TFileStream;
  Buffer: array of byte;
  PartPos: integer;

  // Writes ByteCount bytes of Source (nil: silence); false when stopping.
  function CopyBytes(Source: TStream; ByteCount: int64): boolean;
  var
    CopyCount: integer;
  begin
    if Source = nil then FillChar(Buffer[0], Length(Buffer), 0);
    while ByteCount > 0 do
    begin
      if IsStopping() then Exit(false);
      CopyCount := Length(Buffer);
      if ByteCount < CopyCount then CopyCount := ByteCount;
      if Source <> nil then Source.ReadBuffer(Buffer[0], CopyCount);
      Joined.WriteBuffer(Buffer[0], CopyCount);
      Dec(ByteCount, CopyCount);
    end;
    Result := true;
  end;

begin
  // WriteWav16Header checks the bytes of a 32-bit frame count.
  if TotalFrameCount() > High(longword) then
    raise Exception.Create('the clips are too long for one WAV file');
  SetLength(Buffer, 64 * 1024);
  Joined := TFileStream.Create(FileName, fmCreate);
  try
    WriteWav16Header(Joined, FNumChannels, FSampleRate, TotalFrameCount());
    for PartPos := 0 to High(FParts) do
    begin
      if (PartPos > 0) and not CopyBytes(nil, int64(PauseFrameCount()) *
        FNumChannels * 2) then Exit(false);
      if not CopyBytes(FParts[PartPos].Wave, int64(FParts[PartPos].FrameCount) *
        FNumChannels * 2) then Exit(false);
    end;
    Result := true;
  finally
    Joined.Free;
  end;
end;

function TSpeechSeries.JoinedCues(): TWebUITimedTexts;
var
  PartPos, CuePos: integer;
  PartCues: TWebUITimedTexts;
  FramesBefore: int64;
  SecondsBefore: double;
begin
  Result := nil;
  FramesBefore := 0;
  for PartPos := 0 to High(FParts) do
  begin
    // The URL is there only for a present file of this item.
    if (FParts[PartPos].Item.Find('vtt_url') = nil) or
      not ParseVttText(ReadFileBytes(FStore.KindDir('speech') + ItemObject(
      FParts[PartPos].Item, 'companions').Get('vtt', '')), PartCues) then Exit(nil);
    // Whole milliseconds, so a cue keeps its length in the files.
    SecondsBefore := Round(FramesBefore * 1000 / FSampleRate) / 1000;
    for CuePos := 0 to High(PartCues) do
    begin
      PartCues[CuePos].StartSeconds += SecondsBefore;
      PartCues[CuePos].EndSeconds += SecondsBefore;
    end;
    Insert(PartCues, Result, Length(Result));
    Inc(FramesBefore, int64(FParts[PartPos].FrameCount) + PauseFrameCount());
  end;
end;

function TSpeechSeries.JoinedSettings(const SeriesId: string): TJSONObject;
var
  PartPos: integer;
  Text: string;
begin
  Text := '';
  for PartPos := 0 to High(FParts) do
  begin
    if PartPos > 0 then Text := Text + #10;
    Text := Text + ItemObject(FParts[PartPos].Item, 'settings').Get('text', '');
  end;
  Result := TJSONObject.Create(['text', Text,
    'voice', ItemObject(FParts[0].Item, 'settings').Get('voice', ''),
    'speed', ItemObject(FParts[0].Item, 'settings').Get('speed', 1.0),
    'joined', TJSONObject.Create(['series_id', SeriesId, 'part_count',
    Length(FParts)])]);
end;

function TSpeechSeries.JoinedInfo(): TJSONObject;
var
  PartPos, TextPartCount, UnknownWordCount: integer;
  IsTruncated: boolean;
  VoiceName, SkippedSymbols: string;
  PartInfo: TJSONObject;
begin
  TextPartCount := 0;
  UnknownWordCount := 0;
  IsTruncated := false;
  VoiceName := '';
  SkippedSymbols := '';
  for PartPos := 0 to High(FParts) do
  begin
    PartInfo := ItemObject(FParts[PartPos].Item, 'info');
    if PartInfo = nil then continue;
    if PartPos = 0 then VoiceName := PartInfo.Get('voice_name', '');
    Inc(TextPartCount, PartInfo.Get('part_count', 0));
    IsTruncated := IsTruncated or PartInfo.Get('truncated', false);
    SkippedSymbols := SkippedSymbols + PartInfo.Get('skipped_symbols', '');
    Inc(UnknownWordCount, PartInfo.Get('unknown_word_count', 0));
  end;
  Result := TJSONObject.Create(['duration_seconds', TotalFrameCount() / FSampleRate,
    'sample_rate', int64(FSampleRate), 'part_count', TextPartCount,
    'voice_name', VoiceName, 'truncated', IsTruncated,
    'skipped_symbols', SkippedSymbols, 'unknown_word_count', UnknownWordCount]);
end;

function TSpeechSeries.CheckpointField(const Name: string): string;
var
  Checkpoint: TJSONObject;
begin
  Result := '';
  Checkpoint := ItemObject(FParts[0].Item, 'checkpoint');
  if Checkpoint <> nil then Result := Checkpoint.Get(Name, '');
end;

{ TWebUISpeechFeature }

constructor TWebUISpeechFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore);
begin
  inherited Create(ACatalogue, AStore, '/api/speech');
  FJoinLock := TCriticalSection.Create;
end;

destructor TWebUISpeechFeature.Destroy;
begin
  FJoinLock.Free;
  inherited Destroy;
end;

procedure TWebUISpeechFeature.RegisterRoutes();
begin
  inherited RegisterRoutes();
  Handler.AddRoute('POST', '/api/speech/join', @HandleJoin);
end;

function TWebUISpeechFeature.JoinSeries(const SeriesId: string;
  out Item: TJSONObject; out IsMade: boolean; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Items: TJSONArray;
  Series: TSpeechSeries;

  // Moves the joined clip of the series, when there is one, to Item.
  function HasTakenJoined(): boolean;
  var
    ItemPos: integer;
    Joined: TJSONObject;
  begin
    for ItemPos := 0 to Items.Count - 1 do
    begin
      Joined := SettingsObject(Items.Objects[ItemPos], 'joined');
      if (Joined = nil) or (Joined.Get('series_id', '') <> SeriesId) then continue;
      Item := TJSONObject(Items.Extract(ItemPos));
      Exit(true);
    end;
    Result := false;
  end;

  function RefuseStopping(): boolean;
  begin
    Result := WebUIRefuse(503, 'stopping', csWebUIStoppingText, Status,
      ErrorCode, ErrorText);
  end;

  // Writes and publishes the joined clip as Item.
  function MakeJoined(): boolean;
  var
    JoinedId, TempName: string;
    Settings, Info: TJSONObject;
    Companions: TWebUIOutputCompanions;

    // Subtitles are an extra: their failure keeps the joined clip.
    procedure WriteSubtitles();
    var
      Cues: TWebUITimedTexts;
    begin
      try
        Cues := Series.JoinedCues();
        if Cues = nil then exit;
        SaveSubtitleFiles(FStore.TempFileName('speech', JoinedId, 'srt'),
          FStore.TempFileName('speech', JoinedId, 'vtt'), Cues);
        SetLength(Companions, 2);
        Companions[0].Name := 'srt';
        Companions[0].Extension := 'srt';
        Companions[1].Name := 'vtt';
        Companions[1].Extension := 'vtt';
      except
        on E: Exception do WriteLn('[subtitles failed] series ', SeriesId, ': ',
          E.ClassName, ': ', E.Message);
      end;
    end;

  begin
    Companions := nil;
    JoinedId := FStore.AllocateId('speech');
    Settings := nil;
    Info := nil;
    try
      TempName := FStore.TempFileName('speech', JoinedId, 'wav');
      if not Series.WriteJoined(TempName, @IsStopping) then
        Exit(RefuseStopping());
      // Publish may delete the oldest parts, which Windows refuses while they are open.
      Series.CloseWaves();
      WriteSubtitles();
      Settings := Series.JoinedSettings(SeriesId);
      Info := Series.JoinedInfo();
      Item := FStore.Publish('speech', JoinedId, 'wav',
        Series.CheckpointField('id'), Series.CheckpointField('name'), Settings,
        Info, Companions);
      IsMade := true;
      Result := true;
    finally
      Info.Free;
      Settings.Free;
      FStore.Discard('speech', JoinedId);
    end;
  end;

var
  Total: integer;
begin
  Item := nil;
  IsMade := false;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  if not IsWebUIOutputId(SeriesId) then
    Exit(WebUIRefuse(400, 'series_invalid', Format('"series_id" must be 1 to' +
      ' %d characters a-z, 0-9 and "-".', [csWebUIMaxOutputIdLength]), Status,
      ErrorCode, ErrorText));
  Items := nil;
  Series := TSpeechSeries.Create(FStore);
  FJoinLock.Enter;
  try
    Items := FStore.ListJSON('speech', 0, MaxInt, Total);
    if HasTakenJoined() then Exit(true);
    // A request that waited for the lock while the program began to stop.
    if IsStopping() then Exit(RefuseStopping());
    if not Series.TakeParts(Items, SeriesId, Status, ErrorCode, ErrorText) then
      Exit(false);
    try
      // Open files stay readable when the cap deletes a part during the copy.
      Result := Series.OpenWaves(Status, ErrorCode, ErrorText) and MakeJoined();
    except
      on E: Exception do
      begin
        WriteLn('[speech join failed] series ', SeriesId, ': ', E.ClassName, ': ',
          E.Message);
        Result := WebUIRefuse(500, 'join_failed', Format('The clips could not' +
          ' be made into one file. Check the free disk space and the rights of' +
          ' the folder %s, then try again. If that does not help, speak the' +
          ' text again.', [ExcludeTrailingPathDelimiter(FStore.KindDir('speech'))]),
          Status, ErrorCode, ErrorText);
      end;
    end;
  finally
    FJoinLock.Leave;
    Series.Free;
    Items.Free;
  end;
end;

procedure TWebUISpeechFeature.HandleJoin(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject, Item: TJSONObject;
  SeriesId, ErrorCode, ErrorText: string;
  IsMade: boolean;
  Status: integer;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    SeriesId := RequestObject.Get('series_id', '');
  finally
    RequestObject.Free;
  end;
  if JoinSeries(SeriesId, Item, IsMade, Status, ErrorCode, ErrorText) then
    SendJSON(AResponse, 200, TJSONObject.Create(['now_ms', WebUIUnixMs(),
      'output', Item, 'made', IsMade]))
  else SendError(AResponse, Status, ErrorText, ErrorCode);
end;

function TWebUISpeechFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
begin
  Result := CheckSpeechRequest(FCatalogue, RequestObject, Entry, Settings,
    Status, ErrorCode, ErrorText);
end;

function TWebUISpeechFeature.CreateJob(Entry: TWebUICheckpointEntry;
  Settings: TJSONObject): TWebUIGenerateJob;
begin
  Result := TWebUISpeechJob.Create(WebUIJobTitle('Speak',
    Settings.Get('text', '')), FCatalogue, Handler.JobSystem.CheckpointSlot,
    FStore, Entry, Settings, Handler.Options.TestStepDelayMs);
end;

end.
