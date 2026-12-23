unit uwebuitranscribe;

(*
uwebuitranscribe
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

// uwebuitranscribe -- the Transcribe feature of WebUIServer:
//   POST /api/transcribe  {"upload": "<id>", "name"?, "language"?, "model"?}
// The HTTP thread checks the request and takes the sound upload (POST
// /api/uploads/audio); a TWebUITranscribeJob (a TWebUIGenerateJob of kind
// "transcript") loads the catalogue entry of family "whisper" into a kept
// TWebUIWhisperModel when needed (examples/WhisperTranscribe's pipeline, on
// the graphics card or the CPU as the engine settings say), transcribes the sound
// one part at a time (at most 30 seconds, cut at a pause where
// WhisperPartStarts finds one) and writes the text to a .txt of the output
// store. The upload is deleted when the job ends; no copy of the sound is kept.

{$mode objfpc}{$H+}

interface

uses
  Types, Classes, SysUtils, fpjson, neuralvolume, neuralnetwork, neuralpretrained,
  neuralhftokenizer, uwebuioptions, uwebuijobs, uwebuicheckpoints, uwebuioutputs,
  uwebuiuploads;

const
  csWebUITranscribePath = '/api/transcribe';
  // The tokens decoded per 30-second part: half of the 448 decoder positions
  // of the published checkpoints. Each step runs the decoder at this width.
  csWebUIWhisperPartTokens = 224;
  // info.preview: the start of the text, in bytes.
  csWebUITranscriptPreviewBytes = 200;
  // openai-whisper's test of a multilingual checkpoint: n_vocab >= 51865.
  // The English-only ones have no language token.
  csWebUIWhisperMultilingualVocab = 51865;

type
  TWebUIWhisperLanguage = record
    Code, Name: string;
  end;

const
  // The languages of the multilingual Whisper tokenizers (openai-whisper's
  // LANGUAGES, in token order, without "yue", which only large-v3 has).
  csWebUIWhisperLanguages: array[0..98] of TWebUIWhisperLanguage = (
    (Code: 'en'; Name: 'English'), (Code: 'zh'; Name: 'Chinese'),
    (Code: 'de'; Name: 'German'), (Code: 'es'; Name: 'Spanish'),
    (Code: 'ru'; Name: 'Russian'), (Code: 'ko'; Name: 'Korean'),
    (Code: 'fr'; Name: 'French'), (Code: 'ja'; Name: 'Japanese'),
    (Code: 'pt'; Name: 'Portuguese'), (Code: 'tr'; Name: 'Turkish'),
    (Code: 'pl'; Name: 'Polish'), (Code: 'ca'; Name: 'Catalan'),
    (Code: 'nl'; Name: 'Dutch'), (Code: 'ar'; Name: 'Arabic'),
    (Code: 'sv'; Name: 'Swedish'), (Code: 'it'; Name: 'Italian'),
    (Code: 'id'; Name: 'Indonesian'), (Code: 'hi'; Name: 'Hindi'),
    (Code: 'fi'; Name: 'Finnish'), (Code: 'vi'; Name: 'Vietnamese'),
    (Code: 'he'; Name: 'Hebrew'), (Code: 'uk'; Name: 'Ukrainian'),
    (Code: 'el'; Name: 'Greek'), (Code: 'ms'; Name: 'Malay'),
    (Code: 'cs'; Name: 'Czech'), (Code: 'ro'; Name: 'Romanian'),
    (Code: 'da'; Name: 'Danish'), (Code: 'hu'; Name: 'Hungarian'),
    (Code: 'ta'; Name: 'Tamil'), (Code: 'no'; Name: 'Norwegian'),
    (Code: 'th'; Name: 'Thai'), (Code: 'ur'; Name: 'Urdu'),
    (Code: 'hr'; Name: 'Croatian'), (Code: 'bg'; Name: 'Bulgarian'),
    (Code: 'lt'; Name: 'Lithuanian'), (Code: 'la'; Name: 'Latin'),
    (Code: 'mi'; Name: 'Maori'), (Code: 'ml'; Name: 'Malayalam'),
    (Code: 'cy'; Name: 'Welsh'), (Code: 'sk'; Name: 'Slovak'),
    (Code: 'te'; Name: 'Telugu'), (Code: 'fa'; Name: 'Persian'),
    (Code: 'lv'; Name: 'Latvian'), (Code: 'bn'; Name: 'Bengali'),
    (Code: 'sr'; Name: 'Serbian'), (Code: 'az'; Name: 'Azerbaijani'),
    (Code: 'sl'; Name: 'Slovenian'), (Code: 'kn'; Name: 'Kannada'),
    (Code: 'et'; Name: 'Estonian'), (Code: 'mk'; Name: 'Macedonian'),
    (Code: 'br'; Name: 'Breton'), (Code: 'eu'; Name: 'Basque'),
    (Code: 'is'; Name: 'Icelandic'), (Code: 'hy'; Name: 'Armenian'),
    (Code: 'ne'; Name: 'Nepali'), (Code: 'mn'; Name: 'Mongolian'),
    (Code: 'bs'; Name: 'Bosnian'), (Code: 'kk'; Name: 'Kazakh'),
    (Code: 'sq'; Name: 'Albanian'), (Code: 'sw'; Name: 'Swahili'),
    (Code: 'gl'; Name: 'Galician'), (Code: 'mr'; Name: 'Marathi'),
    (Code: 'pa'; Name: 'Punjabi'), (Code: 'si'; Name: 'Sinhala'),
    (Code: 'km'; Name: 'Khmer'), (Code: 'sn'; Name: 'Shona'),
    (Code: 'yo'; Name: 'Yoruba'), (Code: 'so'; Name: 'Somali'),
    (Code: 'af'; Name: 'Afrikaans'), (Code: 'oc'; Name: 'Occitan'),
    (Code: 'ka'; Name: 'Georgian'), (Code: 'be'; Name: 'Belarusian'),
    (Code: 'tg'; Name: 'Tajik'), (Code: 'sd'; Name: 'Sindhi'),
    (Code: 'gu'; Name: 'Gujarati'), (Code: 'am'; Name: 'Amharic'),
    (Code: 'yi'; Name: 'Yiddish'), (Code: 'lo'; Name: 'Lao'),
    (Code: 'uz'; Name: 'Uzbek'), (Code: 'fo'; Name: 'Faroese'),
    (Code: 'ht'; Name: 'Haitian Creole'), (Code: 'ps'; Name: 'Pashto'),
    (Code: 'tk'; Name: 'Turkmen'), (Code: 'nn'; Name: 'Nynorsk'),
    (Code: 'mt'; Name: 'Maltese'), (Code: 'sa'; Name: 'Sanskrit'),
    (Code: 'lb'; Name: 'Luxembourgish'), (Code: 'my'; Name: 'Myanmar'),
    (Code: 'bo'; Name: 'Tibetan'), (Code: 'tl'; Name: 'Tagalog'),
    (Code: 'mg'; Name: 'Malagasy'), (Code: 'as'; Name: 'Assamese'),
    (Code: 'tt'; Name: 'Tatar'), (Code: 'haw'; Name: 'Hawaiian'),
    (Code: 'ln'; Name: 'Lingala'), (Code: 'ha'; Name: 'Hausa'),
    (Code: 'ba'; Name: 'Bashkir'), (Code: 'jw'; Name: 'Javanese'),
    (Code: 'su'; Name: 'Sundanese'));

type
  // A loaded Whisper checkpoint: the encoder and decoder nets of
  // BuildWhisperFromSafeTensorsWithConfig, its config and its tokenizer.
  TWebUIWhisperModel = class(TWebUIOpenCLSession)
  private
    // Per csWebUIWhisperLanguages position: its <|code|> token id, or -1.
    FLanguageTokenIds: array of integer;
    // <|notimestamps|>; the ids above it are timestamps (-1: none).
    FNoTimestampsId: integer;
  public
    Config: TWhisperConfig;
    Encoder, Decoder: TNNet;
    Tokenizer: TNeuralHFTokenizer;
    // Reads config.json and tokenizer.json of Folder, then builds and loads
    // the nets from model.safetensors for OpenCL's device; raises with the reason.
    constructor Create(const Folder: string; const OpenCL: TWebUIOpenCLChoice);
    destructor Destroy; override;
    // True when the tokenizer has a token for the language at LanguagePos.
    function HasLanguage(LanguagePos: integer): boolean;
    // Samples (16 kHz mono, at most one part long) as a log-mel spectrogram
    // through the encoder into the decoder's encoder states input.
    procedure EncodePart(Samples: TNNetVolume);
    // The csWebUIWhisperLanguages position the decoder finds likeliest after
    // <|startoftranscript|> for the encoded part; -1 when none.
    function DetectLanguage(): integer;
    // The text of the encoded part: DecodeWhisperGreedy from Prologue,
    // timestamps left out; IsCut when it ended without the end token.
    function DecodePart(const Prologue: array of integer;
      out TokenCount: integer; out IsCut: boolean): string;
  end;

  TWebUIWhisperCheckpoint = specialize TWebUISessionCheckpoint<TWebUIWhisperModel>;

  // Transcribes the sound upload of Settings into a .txt output.
  TWebUITranscribeJob = class(TWebUIGenerateJob)
  private
    FSource: TWebUISourceFile;    // the WAV upload
  protected
    function LoadCheckpoint(const Local: TWebUICheckpointLocal):
      TWebUILoadedCheckpoint; override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
    function EngineSettingKinds(): TWebUIEngineSettingSet; override;
    procedure Finished(); override;
  public
    // ASettings carries the source (CheckUploadSourceRequest); the
    // constructor takes its file out (TakeSourceFileSettings).
    constructor Create(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer);
    destructor Destroy; override;
  end;

  // POST /api/transcribe. The catalogue and the stores are not owned.
  TWebUITranscribeFeature = class(TWebUIGenerateFeature)
  private
    FUploads: TWebUIUploadStore;
  protected
    function CheckRequest(RequestObject: TJSONObject;
      out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
    function CreateJob(Entry: TWebUICheckpointEntry;
      Settings: TJSONObject): TWebUIGenerateJob; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

// The csWebUIWhisperLanguages position of Code; -1 when it is not one.
function FindWebUIWhisperLanguage(const Code: string): integer;
// {"seconds_max", "upload_bytes_max", "sample_rate_min", "sample_rate_max",
// "channels_max", "languages": [{"code", "name"}]} of a whisper entry.
function TranscribeLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
// The first sample of each part of Samples, at most PartSampleCount long. A part
// ends at the quietest moment of its last sixth, or at full length without a pause.
function WhisperPartStarts(Samples: TNNetVolume;
  PartSampleCount: integer): TIntegerDynArray;

implementation

uses
  Math, neuralaudio, neuralchatengine;

function FindWebUIWhisperLanguage(const Code: string): integer;
begin
  for Result := 0 to High(csWebUIWhisperLanguages) do
    if csWebUIWhisperLanguages[Result].Code = Code then exit;
  Result := -1;
end;

function TranscribeLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
var
  Languages: TJSONArray;
  LanguagePos: integer;
begin
  Languages := TJSONArray.Create;
  for LanguagePos := 0 to High(csWebUIWhisperLanguages) do
    Languages.Add(TJSONObject.Create([
      'code', csWebUIWhisperLanguages[LanguagePos].Code,
      'name', csWebUIWhisperLanguages[LanguagePos].Name]));
  Result := TJSONObject.Create([
    'seconds_max', csWebUIMaxUploadAudioSeconds,
    'upload_bytes_max', csWebUIMaxUploadBytes,
    'sample_rate_min', csWebUIMinUploadSampleRate,
    'sample_rate_max', csWebUIMaxUploadSampleRate,
    'channels_max', csWebUIMaxUploadChannels,
    'languages', Languages]);
end;

function WhisperPartStarts(Samples: TNNetVolume;
  PartSampleCount: integer): TIntegerDynArray;
const
  // A pause has at most this share of the mean energy of the searched span.
  csPauseEnergyShare = 0.25;
var
  PartStart, PartEnd, SpanStart, WindowStart, WindowSize, StepSize: integer;
  WindowEnergy, PauseEnergy, SpanWindowEnergy: TNeuralFloat;

  function EnergyOf(FirstSample, SampleCount: integer): TNeuralFloat;
  begin
    Result := TNNetVolume.DotProduct(Addr(Samples.FData[FirstSample]),
      Addr(Samples.FData[FirstSample]), SampleCount);
  end;

begin
  Result := nil;
  if (Samples.Size = 0) or (PartSampleCount < 1) then exit;
  WindowSize := Max(1, PartSampleCount div 200);
  StepSize := Max(1, WindowSize div 4);
  PartStart := 0;
  Insert(PartStart, Result, 0);
  while Samples.Size - PartStart > PartSampleCount do
  begin
    PartEnd := PartStart + PartSampleCount;
    SpanStart := PartEnd - Max(1, PartSampleCount div 6);
    // The energy a window would have if the span were equally loud throughout.
    SpanWindowEnergy := EnergyOf(SpanStart, PartEnd - SpanStart) *
      WindowSize / (PartEnd - SpanStart);
    PartStart := PartEnd;
    if SpanWindowEnergy > 0 then
    begin
      PauseEnergy := csPauseEnergyShare * SpanWindowEnergy;
      // From the end back, so the latest of equally quiet windows is kept.
      WindowStart := PartEnd - WindowSize;
      while WindowStart >= SpanStart do
      begin
        WindowEnergy := EnergyOf(WindowStart, WindowSize);
        if (WindowEnergy < PauseEnergy) or
          ((PartStart = PartEnd) and (WindowEnergy = PauseEnergy)) then
        begin
          PauseEnergy := WindowEnergy;
          PartStart := WindowStart + WindowSize div 2;
        end;
        Dec(WindowStart, StepSize);
      end;
    end;
    Insert(PartStart, Result, Length(Result));
  end;
end;

{ TWebUIWhisperModel }

constructor TWebUIWhisperModel.Create(const Folder: string;
  const OpenCL: TWebUIOpenCLChoice);
var
  Dir: string;
  LanguagePos: integer;
begin
  inherited Create(OpenCL);
  Dir := IncludeTrailingPathDelimiter(Folder);
  Config := ReadWhisperConfigFromJSONFile(Dir + 'config.json');
  Tokenizer := TNeuralHFTokenizer.Create;
  Tokenizer.LoadFromFile(Dir + 'tokenizer.json');
  FNoTimestampsId := Tokenizer.TokenToId('<|notimestamps|>');
  SetLength(FLanguageTokenIds, Length(csWebUIWhisperLanguages));
  for LanguagePos := 0 to High(csWebUIWhisperLanguages) do
    FLanguageTokenIds[LanguagePos] := Tokenizer.TokenToId('<|' +
      csWebUIWhisperLanguages[LanguagePos].Code + '|>');
  BuildWhisperFromSafeTensorsWithConfig(Dir + 'model.safetensors', Config,
    Encoder, Decoder, Min(Config.MaxTargetPositions, 4 +
    csWebUIWhisperPartTokens), {pTrainable=}false);
  EnableOpenCLOn(Encoder);
  EnableOpenCLOn(Decoder, Encoder);
end;

destructor TWebUIWhisperModel.Destroy;
begin
  Decoder.Free;
  Encoder.Free;
  Tokenizer.Free;
  inherited Destroy;
end;

function TWebUIWhisperModel.HasLanguage(LanguagePos: integer): boolean;
begin
  Result := FLanguageTokenIds[LanguagePos] >= 0;
end;

function TWebUIWhisperModel.DetectLanguage(): integer;
var
  DecToks, Logits: TNNetVolume;
  LanguagePos, RowBase: integer;
  BestLogit: TNeuralFloat;
begin
  // As transformers' WhisperForConditionalGeneration.detect_language: the
  // logits after <|startoftranscript|>, restricted to the language tokens.
  Result := -1;
  DecToks := TNNetVolume.Create(Decoder.GetFirstLayer().Output.Size, 1, 1);
  try
    DecToks.Fill(Config.DecoderStartTokenId);
    Decoder.Compute(DecToks, 0, {Parallel=}true);
  finally
    DecToks.Free;
  end;
  Logits := Decoder.GetLastLayer().Output;
  RowBase := Logits.GetRawPos(0, 0);
  BestLogit := 0;
  for LanguagePos := 0 to High(FLanguageTokenIds) do
    if (FLanguageTokenIds[LanguagePos] >= 0) and
      (FLanguageTokenIds[LanguagePos] < Logits.Depth) and ((Result < 0) or
      (Logits.FData[RowBase + FLanguageTokenIds[LanguagePos]] > BestLogit)) then
    begin
      Result := LanguagePos;
      BestLogit := Logits.FData[RowBase + FLanguageTokenIds[LanguagePos]];
    end;
end;

procedure TWebUIWhisperModel.EncodePart(Samples: TNNetVolume);
var
  Mel: TNNetVolume;
begin
  Mel := TNNetVolume.Create;
  try
    ComputeWhisperLogMel(Samples, Mel, Config.NumMelBins,
      2 * Config.MaxSourcePositions);
    Encoder.Compute(Mel, 0, {Parallel=}true);
  finally
    Mel.Free;
  end;
  // A host write: the decoder must not reuse an earlier part's OpenCL copy.
  T5EncoderStatesInput(Decoder).Output.Copy(Encoder.GetLastLayer().Output);
  T5EncoderStatesInput(Decoder).MarkOutputWrittenOnRAM();
end;

function TWebUIWhisperModel.DecodePart(const Prologue: array of integer;
  out TokenCount: integer; out IsCut: boolean): string;
var
  Generated, TextIds: TNeuralIntegerArray;
  TokenPos, TextCount: integer;
begin
  Generated := DecodeWhisperGreedy(Decoder, Encoder.GetLastLayer().Output,
    Prologue, Config, {Parallel=}true);
  TokenCount := Length(Generated);
  // The decode stops at the end token or when the decoder is full.
  IsCut := Length(Prologue) + TokenCount >= Decoder.GetFirstLayer().Output.Size;
  SetLength(TextIds, TokenCount);
  TextCount := 0;
  for TokenPos := 0 to TokenCount - 1 do
    if (FNoTimestampsId < 0) or (Generated[TokenPos] <= FNoTimestampsId) then
    begin
      TextIds[TextCount] := Generated[TokenPos];
      Inc(TextCount);
    end;
  SetLength(TextIds, TextCount);
  Result := Tokenizer.Decode(TextIds);
  // A cut decode may end inside a character's bytes.
  SetLength(Result, Length(Result) - Utf8IncompleteTailLen(Result));
  Result := Trim(Result);
end;

{ TWebUITranscribeJob }

constructor TWebUITranscribeJob.Create(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  FSource := TakeSourceFileSettings(ASettings);
  inherited Create('transcript', ATitle, ACatalogue, ASlot, AStore, AEntry,
    ASettings, 'txt', AStepDelayMs);
  FDoingText := 'transcribing the sound';
  FSmallerText := 'Choose a shorter recording or a smaller model.';
end;

destructor TWebUITranscribeJob.Destroy;
begin
  // A job freed without running (the job system was stopping).
  DeleteSourceUpload(FSource);
  inherited Destroy;
end;

procedure TWebUITranscribeJob.Finished();
begin
  DeleteSourceUpload(FSource);
end;

function TWebUITranscribeJob.LoadCheckpoint(const Local: TWebUICheckpointLocal):
  TWebUILoadedCheckpoint;
var
  Model: TWebUIWhisperModel;
  Loaded: TWebUIWhisperCheckpoint;
begin
  AddPhase('Reading the model');
  Model := TWebUIWhisperModel.Create(Local.SourceDirs[0], OpenCLChoice());
  ReportCompute(Model.IsOnOpenCL(), Model.ComputeDescription);
  try
    Loaded := TWebUIWhisperCheckpoint.Create(Local.Entry.Id, Local.Entry.Name);
  except
    Model.Free;
    raise;
  end;
  Loaded.Session := Model;
  Result := Loaded;
end;

function TWebUITranscribeJob.EngineSettingKinds(): TWebUIEngineSettingSet;
begin
  Result := csWebUIOpenCLEngineSettings;
end;

procedure TWebUITranscribeJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Model: TWebUIWhisperModel;
  Samples, PartSamples: TNNetVolume;
  Prologue: TNeuralIntegerArray;
  PartStarts: TIntegerDynArray;
  SampleRate, PartCount, PartIndex, PartEnd: integer;
  LanguagePos, TokenCount, AllTokenCount, CutPartCount: integer;
  LanguageCode, PartText, Text: string;
  IsDetected, IsCut: boolean;
  StartTick: QWord;
  TextFile: TFileStream;
begin
  StartTick := GetTickCount64();
  Model := (Loaded as TWebUIWhisperCheckpoint).Session;
  LanguageCode := Settings.Get('language', '');
  LanguagePos := FindWebUIWhisperLanguage(LanguageCode);
  if (Model.Config.VocabSize < csWebUIWhisperMultilingualVocab) and (LanguageCode <> '') and
    (LanguageCode <> 'en') then
    raise EWebUIOutputError.Create(Format('%s knows only English. Choose' +
      ' English or Detect, or choose another model.', [Entry.Name]));
  if (LanguagePos >= 0) and (Model.Config.VocabSize >= csWebUIWhisperMultilingualVocab) and
    not Model.HasLanguage(LanguagePos) then
    raise EWebUIOutputError.Create(Format('%s does not know %s. Choose' +
      ' another language, or Detect.', [Entry.Name,
      csWebUIWhisperLanguages[LanguagePos].Name]));
  AddPhase('Reading the sound');
  ReportStep(-1, 0, 0, 'Reading the sound');
  if not FileExists(FSource.FileName) then
    raise EWebUIOutputError.Create(UploadNotHereText(wukAudio));
  Samples := TNNetVolume.Create;
  PartSamples := TNNetVolume.Create;
  try
    // The upload passed CheckUploadedWav; the reader averages the channels
    // and resamples to Whisper's 16 kHz. Its messages name the file's path.
    try
      SampleRate := LoadWavResampledToVolume(FSource.FileName, Samples);
    except
      on E: EOutOfMemory do raise;
      on E: Exception do
        raise EWebUIOutputError.Create('This sound file could not be read,' +
          ' so it was not transcribed. Choose another sound file, or save' +
          ' this one again.');
    end;
    if Samples.Size = 0 then
      raise EWebUIOutputError.Create('This sound file holds no sound. Choose' +
        ' another sound file.');
    PartStarts := WhisperPartStarts(Samples, Round(
      Model.Config.MaxSourcePositions * WhisperSecondsPerFrame * SampleRate));
    PartCount := Length(PartStarts);
    Info.Add('duration_seconds', Samples.Size / SampleRate);
    RestartGeneratingClock();
    Text := '';
    AllTokenCount := 0;
    CutPartCount := 0;
    IsDetected := false;
    for PartIndex := 0 to PartCount - 1 do
    begin
      ReportProgress(PartIndex / PartCount, PartIndex + 1, PartCount,
        Format('Part %d of %d', [PartIndex + 1, PartCount]));
      if PartIndex < PartCount - 1 then PartEnd := PartStarts[PartIndex + 1]
      else PartEnd := Samples.Size;
      PartSamples.ReSize(PartEnd - PartStarts[PartIndex], 1, 1);
      Move(Samples.FData[PartStarts[PartIndex]], PartSamples.FData[0],
        PartSamples.Size * SizeOf(TNeuralFloat));
      Model.EncodePart(PartSamples);
      if PartIndex = 0 then
      begin
        // The first part also picks the language; the prologue is then the
        // same for every part.
        if (LanguagePos < 0) and (Model.Config.VocabSize >= csWebUIWhisperMultilingualVocab) then
        begin
          LanguagePos := Model.DetectLanguage();
          IsDetected := LanguagePos >= 0;
        end;
        if LanguagePos >= 0 then
          LanguageCode := csWebUIWhisperLanguages[LanguagePos].Code;
        Prologue := WhisperPrologue(Model.Tokenizer, Model.Config, LanguageCode);
      end;
      PartText := Model.DecodePart(Prologue, TokenCount, IsCut);
      Inc(AllTokenCount, TokenCount);
      if IsCut then Inc(CutPartCount);
      if (Text <> '') and (PartText <> '') then Text := Text + ' ';
      Text := Text + PartText;
      ReportStep((PartIndex + 1) / PartCount, PartIndex + 1, PartCount,
        Format('Part %d of %d', [PartIndex + 1, PartCount]));
    end;
  finally
    PartSamples.Free;
    Samples.Free;
  end;
  AddPhase('Saving the text');
  // LF on every platform, so the file is the same wherever it was made.
  if Text <> '' then Text := Text + #10;
  TextFile := TFileStream.Create(FileName, fmCreate);
  try
    if Text <> '' then TextFile.WriteBuffer(Text[1], Length(Text));
  finally
    TextFile.Free;
  end;
  if LanguagePos >= 0 then
  begin
    Info.Add('language', csWebUIWhisperLanguages[LanguagePos].Code);
    Info.Add('language_name', csWebUIWhisperLanguages[LanguagePos].Name);
  end
  else
  begin
    Info.Add('language', TJSONNull.Create());
    Info.Add('language_name', TJSONNull.Create());
  end;
  Info.Add('is_language_detected', IsDetected);
  Info.Add('part_count', PartCount);
  Info.Add('token_count', AllTokenCount);
  Info.Add('cut_part_count', CutPartCount);
  Info.Add('preview', WebUIOneLineStart(Text, csWebUITranscriptPreviewBytes));
  Info.Add('elapsed_seconds', (GetTickCount64() - StartTick) / 1000);
end;

function TWebUITranscribeJob.GenerateFailureText(const Reason: string): string;
begin
  // The sound's own failures are raised with their sentence in Generate;
  // this one is the model's, so the path of the upload is kept out.
  Result := 'The sound could not be transcribed (' + StringReplace(Reason,
    FSource.FileName, 'the sound file', [rfReplaceAll]) + '). Press' +
    ' Transcribe again, or choose another model.';
end;

{ TWebUITranscribeFeature }

constructor TWebUITranscribeFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
begin
  inherited Create(ACatalogue, AStore, csWebUITranscribePath);
  FUploads := AUploads;
end;

function TWebUITranscribeFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  Source: TWebUISourceFile;
  Upload: TWebUIUpload;
begin
  Settings := nil;
  if not FindGenerateEntry(FCatalogue, RequestObject, 'transcribe',
    'transcription model', Entry, Status, ErrorCode, ErrorText) then
    Exit(false);
  Node := FindRequestValue(RequestObject, 'language');
  if (Node <> nil) and not ((Node is TJSONString) and
    (FindWebUIWhisperLanguage(Node.AsString) >= 0)) then
    Exit(WebUIRefuse(400, 'language_unknown', '"language" must be one of' +
      ' the codes of limits.languages, such as "en", or absent to detect the' +
      ' language. Choose a language in the list, then press Transcribe again.',
      Status, ErrorCode, ErrorText));
  Settings := TJSONObject.Create;
  if Node <> nil then Settings.Add('language', Node.AsString)
  else Settings.Add('language', TJSONNull.Create());
  // Last: it takes the upload.
  Result := CheckUploadSourceRequest(RequestObject, FUploads, wukAudio,
    'transcribe', 'Transcribe', Settings, Source, Upload, Status, ErrorCode,
    ErrorText);
  if not Result then FreeAndNil(Settings);
end;

function TWebUITranscribeFeature.CreateJob(Entry: TWebUICheckpointEntry;
  Settings: TJSONObject): TWebUIGenerateJob;
begin
  Result := TWebUITranscribeJob.Create(WebUIJobTitle('Transcribe',
    TJSONObject(Settings.Objects['source']).Get('name', 'sound file')),
    FCatalogue, Handler.JobSystem.CheckpointSlot, FStore, Entry, Settings,
    Handler.Options.TestStepDelayMs);
end;

initialization
  RegisterWebUIEntryLimits(csWebUIWhisperFamily, @TranscribeLimitsJSON);
end.
