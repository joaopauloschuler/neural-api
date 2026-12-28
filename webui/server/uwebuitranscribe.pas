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
//   POST /api/transcribe  {"upload": "<id>", "name"?, "language"?, "task"?,
//                          "part_start_seconds"?, "recording"?, "model"?}
//   GET, POST /api/transcribe/<id>/lines: the lines of a transcript with their
//   times, and their correction (TWebUIOutputStore.ReplaceItemFiles)
// The HTTP thread checks the request and takes the sound upload (POST
// /api/uploads/audio); a TWebUITranscribeJob (a TWebUIGenerateJob of kind
// "transcript") loads the catalogue entry of family "whisper" into a kept
// TWebUIWhisperModel when needed (examples/WhisperTranscribe's pipeline, on
// the graphics card or the CPU as the engine settings say), transcribes the sound
// one part at a time (at most 30 seconds, cut at a pause where
// WhisperPartStarts finds one) and writes the text to a .txt of the output
// store, with subtitles beside it (.srt and .vtt) from the word times of
// WhisperWordTimestamps. The upload is deleted when the job ends; no copy of the sound is kept.

{$mode objfpc}{$H+}

interface

uses
  Types, Classes, SysUtils, fpjson, fphttpserver, neuralvolume, neuralnetwork, neuralpretrained,
  neuralhftokenizer, uwebuioptions, uwebuijobs, uwebuicheckpoints, uwebuioutputs,
  uwebuiuploads;

const
  csWebUITranscribePath = '/api/transcribe';
  // The tokens decoded per 30-second part: half of the 448 decoder positions
  // of the published checkpoints. Each step runs the decoder at this width.
  csWebUIWhisperPartTokens = 224;
  // info.preview: the start of the text, in bytes.
  csWebUITranscriptPreviewBytes = 200;
  // The most characters of one corrected line.
  csWebUITranscriptLineMaxChars = 500;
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
  // When a part counts as digital silence, as without speech (both), and when its
  // end counts as repeated (both).
  TWebUIWhisperLimits = record
    SilencePeakMax: TNeuralFloat;
    NoSpeechProbabilityAbove, MeanLogProbabilityBelow: double;
    CopiesMin, RepeatedTokensMin: integer;
  end;

  // A piece of the transcript and when it is spoken: one word with the space
  // before it, or one subtitle cue with its lines separated by LF.
  TWebUITimedText = record
    Text: string;
    StartSeconds, EndSeconds: double;
  end;
  TWebUITimedTexts = array of TWebUITimedText;

  // Saves the correction in a request, or restores the original; true with the item
  // JSON (caller frees), else false with the refusal.
  TWebUISaveCorrection = function(const Id: string; RequestObject: TJSONObject;
    out Item: TJSONObject; out IsKeepLimitReached: boolean; out Status: integer;
    out ErrorCode, ErrorText: string): boolean of object;

  // A loaded Whisper checkpoint: the encoder and decoder nets of
  // BuildWhisperFromSafeTensorsWithConfig, its config and its tokenizer.
  TWebUIWhisperModel = class(TWebUIOpenCLSession)
  private
    // Per csWebUIWhisperLanguages position: its <|code|> token id, or -1.
    FLanguageTokenIds: array of integer;
    // <|notimestamps|>; the ids above it are timestamps (-1: none).
    FNoTimestampsId: integer;
    // The token that says a part has no speech (-1: none).
    FNoSpeechId: integer;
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
      out Generated: TNeuralIntegerArray; out IsCut: boolean): string;
    // The text of the decoded tokens Generated, timestamps left out.
    function TextOfTokens(const Generated: TNeuralIntegerArray): string;
    // TrimRepeatedTokens, then keeps the sentence end after the kept copy, which the
    // text before the repetition can share with it (". Thank you. Thank you.").
    function TrimRepeatedEnd(var Generated: TNeuralIntegerArray): boolean;
    // The probability of the no-speech token (0: none) and the mean log probability of
    // DecodePart's tokens. The decoder must not have run since: it holds the logits.
    procedure MeasurePart(const Prologue, Generated: array of integer;
      IsCut: boolean; out NoSpeechProbability, MeanLogProbability: double);
    // The words of Samples, whose DecodePart just returned PartText, timed from its
    // start. The decoder must not have run since: it holds the attention.
    function PartWords(const Prologue, Generated: array of integer;
      IsCut, SplitOnCharacters: boolean; const PartText: string;
      Samples: TNNetVolume; SampleRate: integer): TWebUITimedTexts;
  end;

  TWebUIWhisperCheckpoint = specialize TWebUISessionCheckpoint<TWebUIWhisperModel>;

  // Transcribes the sound upload of Settings into a .txt output.
  TWebUITranscribeJob = class(TWebUIGenerateJob)
  private
    FSource: TWebUISourceFile;    // the WAV upload
    FTranscripts: TWebUIOutputStore;   // not owned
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

  // POST /api/transcribe and /api/transcribe/<id>/lines. The catalogue and the
  // stores are not owned.
  TWebUITranscribeFeature = class(TWebUIGenerateFeature)
  private
    FUploads: TWebUIUploadStore;
    procedure HandleGetLines(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleSaveLines(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    // The TWebUISaveCorrection of the lines.
    function SaveLines(const Id: string; RequestObject: TJSONObject;
      out Item: TJSONObject; out IsKeepLimitReached: boolean; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
  protected
    function CheckRequest(RequestObject: TJSONObject;
      out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
    function CreateJob(Entry: TWebUICheckpointEntry;
      Settings: TJSONObject): TWebUIGenerateJob; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
    procedure RegisterRoutes(); override;
  end;

// The csWebUIWhisperLanguages position of Code; -1 when it is not one.
function FindWebUIWhisperLanguage(const Code: string): integer;
// The language position of the earliest transcript in Store with speech and
// settings.recording.id RecordingId; -1 when there is none.
function FindRecordingLanguage(Store: TWebUIOutputStore;
  const RecordingId: string): integer;
// False when Entry's config.json tells an English-only model. True when it cannot
// be read: the load reports that.
function CanWhisperEntryTranslate(Entry: TWebUICheckpointEntry): boolean;
// True when a transcript in the spoken language LanguageCode is split into characters,
// not words, for its subtitles; a translation is English, so never then.
function IsWhisperTextUnspaced(const LanguageCode: string;
  IsTranslated: boolean): boolean;
// {"seconds_max", "upload_bytes_max", "sample_rate_min", "sample_rate_max",
// "channels_max", "can_translate", "languages": [{"code", "name"}]} of a whisper entry.
function TranscribeLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
// The first sample of each part of Samples, at most PartSampleCount long. A part
// ends at the quietest moment of its last sixth, or at full length without a pause.
function WhisperPartStarts(Samples: TNNetVolume;
  PartSampleCount: integer): TIntegerDynArray;
// True when no sample is above the peak of digital silence, far below quiet speech.
function IsDigitalSilence(Samples: TNNetVolume): boolean;
// openai-whisper's rule for a part whose text is invented: the no-speech token is
// likely and the decoder was unsure of its own tokens.
function IsWhisperPartWithoutSpeech(NoSpeechProbability,
  MeanLogProbability: double): boolean;
// True when the language that DetectLanguage just took from a part must not count for
// the next parts: the part gave no text.
function MustForgetWhisperLanguage(IsJustDetected, IsLeftOut: boolean;
  const PartText: string): boolean;
// Keeps one copy of tokens that repeat up to the end of Tokens (the last copy may be
// unfinished); false when they repeat too little and all stay.
function TrimRepeatedTokens(var Tokens: TNeuralIntegerArray): boolean;
// Moves the times of a word inside Samples past the quiet at its ends, judged by
// its loudest moment; a word in even sound keeps its times.
procedure NarrowToSound(Samples: TNNetVolume; SampleRate: integer;
  var StartSeconds, EndSeconds: double);
// Text's words (its characters when SplitOnCharacters) with Seconds shared over
// them by character count.
function ShareTimeOverText(const Text: string; Seconds: double;
  SplitOnCharacters: boolean): TWebUITimedTexts;
// Words in time order as subtitle cues: at most two lines and 7 seconds each,
// ended by a pause or a sentence end, never overlapping.
function GroupSubtitleCues(const Words: TWebUITimedTexts): TWebUITimedTexts;
// Cues as the text of an .srt or a .vtt file, UTF-8 with LF line ends.
function SrtText(const Cues: TWebUITimedTexts): string;
function VttText(const Cues: TWebUITimedTexts): string;
// Writes Cues as an .srt and a .vtt file; a failure deletes both and is raised again.
procedure SaveSubtitleFiles(const SrtFileName, VttFileName: string;
  const Cues: TWebUITimedTexts);
// The cues whose VttText is Text; false when there are none.
function ParseVttText(const Text: string; out Cues: TWebUITimedTexts): boolean;
// Gives each cue its piece of the transcript Text as one line, and the white space
// before it; false when the cues do not hold all of Text, in order.
function SplitTextAtCues(const Text: string; var Cues: TWebUITimedTexts;
  out Separators: TStringArray): boolean;
// ParseVttText of a transcript's SubtitleText, then SplitTextAtCues of its Text.
function SplitTranscriptAtCues(const Text, SubtitleText: string;
  out Cues: TWebUITimedTexts; out Separators: TStringArray): boolean;
// The language code of the text of the transcript Item, English when Whisper
// translated it; '' when unknown.
function TranscriptTextLanguage(Item: TJSONObject): string;
// The transcript of the lines and separators SplitTextAtCues gave. Drops the cues
// with an empty line and wraps the others for SrtText and VttText.
function JoinCueLines(var Cues: TWebUITimedTexts;
  const Separators: TStringArray): string;

// The parts of a correction that a transcript and a translation share. Kind is the
// output kind, the word for it in a sentence and the start of its error codes.
// The request's revision, which GET Path gave. Call it before other checks.
function ReadCorrectionRevision(RequestObject: TJSONObject; const Path: string;
  out Revision: integer; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
function IsRestoreRequest(RequestObject: TJSONObject): boolean;
// Puts the request's "lines" into Cues; false with the refusal. IsLongOldLineTaken:
// an unchanged line may have more than csWebUITranscriptLineMaxChars.
function TakeCorrectedLines(RequestObject: TJSONObject; const Kind: string;
  IsLongOldLineTaken: boolean; var Cues: TWebUITimedTexts; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
procedure AddCorrectedFile(var Files: TWebUICorrectedFiles;
  const Name, Extension, Text: string);
// Adds the .srt and the .vtt file of Cues.
procedure AddCorrectedSubtitles(var Files: TWebUICorrectedFiles;
  const Cues: TWebUITimedTexts);
// Store.ReplaceItemFiles; false with the refusal, StaleText for another revision.
function SaveCorrection(Store: TWebUIOutputStore; const Kind, Id: string;
  Revision: integer; const Files: TWebUICorrectedFiles; InfoFields: TJSONObject;
  const StaleText: string; out Item: TJSONObject; out IsKeepLimitReached: boolean;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
// Answers POST .../<id>/<LastPart> with what Save gives.
procedure HandleCorrection(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest, LastPart: string;
  Save: TWebUISaveCorrection);

var
  // Set only by the self test: SaveSubtitleFiles then fails between the two files.
  WebUISubtitleFailureForTest: boolean = false;
  // Changed only by the self test. The peak is -80 dB of full scale; the next two are
  // openai-whisper's no_speech_threshold and logprob_threshold.
  WebUIWhisperLimits: TWebUIWhisperLimits = (SilencePeakMax: 1e-4;
    NoSpeechProbabilityAbove: 0.6; MeanLogProbabilityBelow: -1.0; 
    CopiesMin: 5; RepeatedTokensMin: 20);

implementation

uses
  Math, StrUtils, neuralaudio, neuralchathttp, uwebuihttp;

const
  // The values of "task" in a request and in the settings of a transcript.
  csTranscribeTask = 'transcribe';
  csTranslateTask = 'translate';
  // Whisper languages written without spaces between words (openai-whisper's list).
  csUnspacedLanguages: array[0..6] of string = ('zh', 'ja', 'th', 'lo', 'my',
    'km', 'bo');
  csSubtitleLineCharacters = 42;
  csSubtitleCueSeconds = 7;
  csSubtitlePauseMilliseconds = 800;
  // A longer word also holds a pause: after it when it ends in punctuation,
  // before it otherwise.
  csSubtitleWordSeconds = 2;
  // The ideographic full stop and the full-width ? and !, in UTF-8.
  csUnspacedSentenceEnds: array[0..2] of string = (#$E3#$80#$82, #$EF#$BC#$9F,
    #$EF#$BC#$81);
  // The ideographic and the full-width comma, in UTF-8.
  csUnspacedCommas: array[0..1] of string = (#$E3#$80#$81, #$EF#$BC#$8C);

function FindWebUIWhisperLanguage(const Code: string): integer;
begin
  for Result := 0 to High(csWebUIWhisperLanguages) do
    if csWebUIWhisperLanguages[Result].Code = Code then exit;
  Result := -1;
end;

function FindRecordingLanguage(Store: TWebUIOutputStore;
  const RecordingId: string): integer;
var
  Items: TJSONArray;
  ItemInfo: TJSONObject;
  ItemPos, Total: integer;
begin
  Result := -1;
  Items := Store.ListJSON('transcript', 0, MaxInt, Total);
  try
    // Newest first, so the earliest is the last match.
    for ItemPos := Items.Count - 1 downto 0 do
    begin
      ItemInfo := Items.Objects[ItemPos].Get('info', TJSONObject(nil));
      if (RecordingIdOf(Items.Objects[ItemPos]) = RecordingId) and
        (ItemInfo <> nil) and (ItemInfo.Get('preview', '') <> '') then
        Result := FindWebUIWhisperLanguage(ItemInfo.Get('language', ''));
      if Result >= 0 then exit;
    end;
  finally
    Items.Free;
  end;
end;

function CanWhisperEntryTranslate(Entry: TWebUICheckpointEntry): boolean;
begin
  try
    Result := ReadWhisperConfigFromJSONFile(IncludeTrailingPathDelimiter(
      Entry.SnapshotDir(0)) + 'config.json').VocabSize >=
      csWebUIWhisperMultilingualVocab;
  except
    on E: Exception do Result := true;
  end;
end;

function IsWhisperTextUnspaced(const LanguageCode: string;
  IsTranslated: boolean): boolean;
begin
  Result := not IsTranslated and
    IsStringInList(LanguageCode, csUnspacedLanguages);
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
    'upload_bytes_max', csWebUIMaxUploadAudioBytes,
    'sample_rate_min', csWebUIMinUploadSampleRate,
    'sample_rate_max', csWebUIMaxUploadSampleRate,
    'channels_max', csWebUIMaxUploadChannels,
    'can_translate', CanWhisperEntryTranslate(Entry),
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

function IsDigitalSilence(Samples: TNNetVolume): boolean;
begin
  Result := Samples.GetMaxAbs() <= WebUIWhisperLimits.SilencePeakMax;
end;

function IsWhisperPartWithoutSpeech(NoSpeechProbability,
  MeanLogProbability: double): boolean;
begin
  Result := (NoSpeechProbability > WebUIWhisperLimits.NoSpeechProbabilityAbove) and
    (MeanLogProbability < WebUIWhisperLimits.MeanLogProbabilityBelow);
end;

function MustForgetWhisperLanguage(IsJustDetected, IsLeftOut: boolean;
  const PartText: string): boolean;
begin
  Result := IsJustDetected and (IsLeftOut or (PartText = ''));
end;

function TrimRepeatedTokens(var Tokens: TNeuralIntegerArray): boolean;
var
  TokenCount, Period, RepeatStart: integer;
begin
  TokenCount := Length(Tokens);
  for Period := 1 to TokenCount div WebUIWhisperLimits.CopiesMin do
  begin
    // The tokens from RepeatStart on repeat every Period tokens.
    RepeatStart := TokenCount - Period;
    while (RepeatStart > 0) and
      (Tokens[RepeatStart - 1] = Tokens[RepeatStart - 1 + Period]) do
      Dec(RepeatStart);
    if (TokenCount - RepeatStart >= WebUIWhisperLimits.RepeatedTokensMin) and
      ((TokenCount - RepeatStart) div Period >= WebUIWhisperLimits.CopiesMin) then
    begin
      SetLength(Tokens, RepeatStart + Period);
      Exit(true);
    end;
  end;
  Result := false;
end;

procedure NarrowToSound(Samples: TNNetVolume; SampleRate: integer;
  var StartSeconds, EndSeconds: double);
const
  csWindowsPerSecond = 20;
  // A quiet window has less than this share of the loudest window's energy.
  csQuietEnergyShare = 0.01;
var
  FirstSample, WindowSize, WindowCount, WindowPos: integer;
  FirstLoudWindow, LastLoudWindow: integer;
  Energies: array of TNeuralFloat;
  QuietEnergy, SoundStart: double;
begin
  WindowSize := SampleRate div csWindowsPerSecond;
  FirstSample := Round(StartSeconds * SampleRate);
  WindowCount := (Round(EndSeconds * SampleRate) - FirstSample) div WindowSize;
  if WindowCount < 1 then exit;
  SetLength(Energies, WindowCount);
  for WindowPos := 0 to WindowCount - 1 do
    Energies[WindowPos] := TNNetVolume.DotProduct(
      Addr(Samples.FData[FirstSample + WindowPos * WindowSize]),
      Addr(Samples.FData[FirstSample + WindowPos * WindowSize]), WindowSize);
  QuietEnergy := csQuietEnergyShare * MaxValue(Energies);
  FirstLoudWindow := 0;
  while Energies[FirstLoudWindow] < QuietEnergy do Inc(FirstLoudWindow);
  LastLoudWindow := WindowCount - 1;
  while Energies[LastLoudWindow] < QuietEnergy do Dec(LastLoudWindow);
  // One quiet window stays at each end, for soft first and last sounds.
  SoundStart := StartSeconds;
  StartSeconds := SoundStart + Max(0, FirstLoudWindow - 1) / csWindowsPerSecond;
  EndSeconds := Min(EndSeconds,
    SoundStart + (LastLoudWindow + 2) / csWindowsPerSecond);
end;

// Adds one timed text to the end of Items.
procedure AddTimedText(var Items: TWebUITimedTexts; const Text: string;
  StartSeconds, EndSeconds: double);
begin
  SetLength(Items, Length(Items) + 1);
  Items[High(Items)].Text := Text;
  Items[High(Items)].StartSeconds := StartSeconds;
  Items[High(Items)].EndSeconds := EndSeconds;
end;

function ShareTimeOverText(const Text: string; Seconds: double;
  SplitOnCharacters: boolean): TWebUITimedTexts;
var
  CharacterCount, PassedCount, WordCount, WordStart, Position: integer;
begin
  Result := nil;
  CharacterCount := CodePointCount(Text);
  PassedCount := 0;
  WordCount := 0;
  WordStart := 1;
  Position := 1;
  while Position <= Length(Text) do
  begin
    NextCodePoint(Text, Position);
    Inc(WordCount);
    // A word starts at its space.
    if (Position <= Length(Text)) and (Text[Position] <> ' ') and
      (not SplitOnCharacters or (Text[Position - 1] = ' ')) then continue;
    AddTimedText(Result, Copy(Text, WordStart, Position - WordStart),
      Seconds * PassedCount / CharacterCount,
      Seconds * (PassedCount + WordCount) / CharacterCount);
    Inc(PassedCount, WordCount);
    WordCount := 0;
    WordStart := Position;
  end;
end;

// Text in lines of at most csSubtitleLineCharacters, broken at spaces, or
// inside a word that has no space before the limit.
function WrapSubtitleText(const Text: string): string;
var
  LineStart, Position, CharacterStart, LastSpace, LineCount: integer;
begin
  Result := '';
  LineStart := 1;
  Position := 1;
  LastSpace := 0;
  LineCount := 0;
  while Position <= Length(Text) do
  begin
    CharacterStart := Position;
    NextCodePoint(Text, Position);
    if Text[CharacterStart] = ' ' then LastSpace := CharacterStart;
    Inc(LineCount);
    if LineCount <= csSubtitleLineCharacters then continue;
    if LastSpace > 0 then CharacterStart := LastSpace;
    Result := Result + Copy(Text, LineStart, CharacterStart - LineStart) + #10;
    LineStart := CharacterStart;
    if LastSpace > 0 then Inc(LineStart);
    Position := LineStart;
    LastSpace := 0;
    LineCount := 0;
  end;
  Result := Result + Copy(Text, LineStart, MaxInt);
end;

function EndsWithOneOf(const Text: string; const Ends: array of string): boolean;
var
  EndPos: integer;
begin
  for EndPos := 0 to High(Ends) do
    if EndsStr(Ends[EndPos], Text) then Exit(true);
  Result := false;
end;

function GroupSubtitleCues(const Words: TWebUITimedTexts): TWebUITimedTexts;
var
  CueText: string;
  CueStart, CueEnd, LastCueEnd: double;
  IsAfterSpace: boolean;

  procedure EndCue();
  begin
    if CueText = '' then exit;
    // Whole milliseconds, as the files write them: a cue needs at least one.
    CueStart := Max(Round(CueStart * 1000) / 1000, LastCueEnd);
    LastCueEnd := Max(Round(CueEnd * 1000) / 1000, CueStart + 0.001);
    AddTimedText(Result, WrapSubtitleText(CueText), CueStart, LastCueEnd);
    CueText := '';
  end;

  // Text has no space at its ends and fits one line.
  procedure AddPiece(const Text: string; StartSeconds, EndSeconds: double);
  var
    JoinedText: string;
  begin
    JoinedText := CueText + IfThen(IsAfterSpace, ' ', '') + Text;
    if (Round((StartSeconds - CueEnd) * 1000) >= csSubtitlePauseMilliseconds) or
      (EndSeconds - CueStart > csSubtitleCueSeconds) or
      EndsWithOneOf(CueText, csUnspacedSentenceEnds) or
      (IsAfterSpace and EndsWithOneOf(CueText, ['.', '?', '!'])) or
      (WordCount(WrapSubtitleText(JoinedText), [#10]) > 2) then EndCue();
    if CueText = '' then
    begin
      CueText := Text;
      CueStart := StartSeconds;
      CueEnd := Min(EndSeconds, StartSeconds + csSubtitleCueSeconds);
    end
    else
    begin
      CueText := JoinedText;
      CueEnd := Max(CueEnd, EndSeconds);
    end;
    IsAfterSpace := false;
  end;

var
  WordPos, PiecePos: integer;
  Text: string;
  PieceStart, PieceEnd, CharacterSeconds: double;
  Pieces: TStringArray;
begin
  Result := nil;
  CueText := '';
  CueStart := 0;
  CueEnd := 0;
  LastCueEnd := 0;
  IsAfterSpace := false;
  for WordPos := 0 to High(Words) do
  begin
    Text := WebUIOneLineStart(Words[WordPos].Text, MaxInt);
    if (Words[WordPos].Text <> '') and (Words[WordPos].Text[1] <= ' ') then
      IsAfterSpace := true;
    if Text = '' then continue;
    // A word longer than a line goes in as its lines.
    PieceStart := Words[WordPos].StartSeconds;
    CharacterSeconds := (Words[WordPos].EndSeconds - PieceStart) /
      CodePointCount(Text);
    Pieces := WrapSubtitleText(Text).Split([#10]);
    for PiecePos := 0 to High(Pieces) do
    begin
      PieceEnd := PieceStart + CharacterSeconds * CodePointCount(Pieces[PiecePos]);
      AddPiece(Pieces[PiecePos], PieceStart, PieceEnd);
      PieceStart := PieceEnd;
    end;
    if Words[WordPos].Text[Length(Words[WordPos].Text)] <= ' ' then
      IsAfterSpace := true;
  end;
  EndCue();
end;

// "HH:MM:SS<separator>mmm --> HH:MM:SS<separator>mmm" of Cue, hours always there.
function CueTimesText(const Cue: TWebUITimedText; Separator: char): string;

  function TimeText(Seconds: double): string;
  var
    Milliseconds: int64;
  begin
    Milliseconds := Round(Seconds * 1000);
    Result := Format('%.2d:%.2d:%.2d%s%.3d', [Milliseconds div 3600000,
      Milliseconds div 60000 mod 60, Milliseconds div 1000 mod 60, Separator,
      Milliseconds mod 1000]);
  end;

begin
  Result := TimeText(Cue.StartSeconds) + ' --> ' + TimeText(Cue.EndSeconds);
end;

function SrtText(const Cues: TWebUITimedTexts): string;
var
  CuePos: integer;
begin
  Result := '';
  // An arrow character replaces "-->", which only a times line may hold.
  for CuePos := 0 to High(Cues) do
    Result := Result + IntToStr(CuePos + 1) + #10 +
      CueTimesText(Cues[CuePos], ',') + #10 + StringReplace(Cues[CuePos].Text,
      '-->', #$E2#$86#$92, [rfReplaceAll]) + #10#10;
end;

function VttText(const Cues: TWebUITimedTexts): string;
var
  CuePos: integer;
begin
  Result := 'WEBVTT'#10#10;
  for CuePos := 0 to High(Cues) do
    Result := Result + CueTimesText(Cues[CuePos], '.') + #10 +
      StringsReplace(Cues[CuePos].Text, ['&', '<', '>'], ['&amp;', '&lt;',
      '&gt;'], [rfReplaceAll]) + #10#10;
end;

procedure SaveSubtitleFiles(const SrtFileName, VttFileName: string;
  const Cues: TWebUITimedTexts);
begin
  try
    SaveTextFile(SrtFileName, SrtText(Cues));
    if WebUISubtitleFailureForTest then
      raise EStreamError.Create('a failure asked for by the self test');
    SaveTextFile(VttFileName, VttText(Cues));
  except
    // Publish would leave files that are not companions behind.
    DeleteFile(SrtFileName);
    DeleteFile(VttFileName);
    raise;
  end;
end;

function ParseVttText(const Text: string; out Cues: TWebUITimedTexts): boolean;
const
  csStart = 'WEBVTT'#10#10;
var
  Block: string;
  Times: TStringArray;
  LineEnd: integer;

  function SecondsAt(FirstPos: integer): double;
  begin
    Result := StrToIntDef(Times[FirstPos], 0) * 3600.0 +
      StrToIntDef(Times[FirstPos + 1], 0) * 60.0 +
      StrToIntDef(Times[FirstPos + 2], 0) +
      StrToIntDef(Times[FirstPos + 3], 0) / 1000;
  end;

begin
  Cues := nil;
  for Block in Copy(Text, Length(csStart) + 1, MaxInt).Split([#10#10],
    TStringSplitOptions.ExcludeEmpty) do
  begin
    LineEnd := Pos(#10, Block);
    Times := Copy(Block, 1, LineEnd - 1).Split([':', '.', ' ', '-', '>'],
      TStringSplitOptions.ExcludeEmpty);
    if Length(Times) <> 8 then Exit(false);
    AddTimedText(Cues, StringsReplace(Copy(Block, LineEnd + 1, MaxInt),
      ['&lt;', '&gt;', '&amp;'], ['<', '>', '&'], [rfReplaceAll]),
      SecondsAt(0), SecondsAt(4));
  end;
  // Whatever this did not read as VttText writes it differs here.
  Result := (Cues <> nil) and (VttText(Cues) = Text);
end;

function SplitTextAtCues(const Text: string; var Cues: TWebUITimedTexts;
  out Separators: TStringArray): boolean;
var
  CuePos, CharPos, Position, LineStart: integer;
  CueText: string;

  // The characters WebUIOneLineStart makes spaces, and the space.
  function IsBlank(Character: char): boolean;
  begin
    Result := (Character <= ' ') or (Character = #127);
  end;

  // Moves Position over white space; returns where it was.
  function SkipBlanks(): integer;
  begin
    Result := Position;
    while (Position <= Length(Text)) and IsBlank(Text[Position]) do Inc(Position);
  end;

begin
  SetLength(Separators, Length(Cues));
  Position := 1;
  for CuePos := 0 to High(Cues) do
  begin
    LineStart := SkipBlanks();
    Separators[CuePos] := Copy(Text, LineStart, Position - LineStart);
    LineStart := Position;
    CueText := Cues[CuePos].Text;
    for CharPos := 1 to Length(CueText) do
    begin
      if IsBlank(CueText[CharPos]) then continue;
      SkipBlanks();
      if (Position > Length(Text)) or (Text[Position] <> CueText[CharPos]) then
        Exit(false);
      Inc(Position);
    end;
    Cues[CuePos].Text := WebUIOneLineStart(Copy(Text, LineStart,
      Position - LineStart), MaxInt);
  end;
  SkipBlanks();
  Result := Position > Length(Text);
end;

function SplitTranscriptAtCues(const Text, SubtitleText: string;
  out Cues: TWebUITimedTexts; out Separators: TStringArray): boolean;
begin
  Separators := nil;
  Result := ParseVttText(SubtitleText, Cues) and
    SplitTextAtCues(Text, Cues, Separators);
end;

function TranscriptTextLanguage(Item: TJSONObject): string;
begin
  Result := '';
  if (Item.Find('settings') is TJSONObject) and
    (Item.Objects['settings'].Get('task', '') = csTranslateTask) then
    Exit('en');
  if Item.Find('info') is TJSONObject then
    Result := Item.Objects['info'].Get('language', '');
end;

function JoinCueLines(var Cues: TWebUITimedTexts;
  const Separators: TStringArray): string;
var
  CuePos, KeptCount: integer;
  Separator: string;
begin
  Result := '';
  KeptCount := 0;
  Separator := '';
  for CuePos := 0 to High(Cues) do
  begin
    // The white space before a dropped line still parts its neighbours.
    if Separator = '' then Separator := Separators[CuePos];
    if Cues[CuePos].Text = '' then continue;
    if KeptCount > 0 then Result := Result + Separator;
    Separator := '';
    Result := Result + Cues[CuePos].Text;
    Cues[KeptCount] := Cues[CuePos];
    // Single spaces: a subtitle line of spaces only would end the cue.
    Cues[KeptCount].Text := WrapSubtitleText(DelSpace1(Cues[CuePos].Text));
    Inc(KeptCount);
  end;
  SetLength(Cues, KeptCount);
  if Result <> '' then Result := Result + #10;
end;

function ReadCorrectionRevision(RequestObject: TJSONObject; const Path: string;
  out Revision: integer; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  RevisionNode: TJSONData;
begin
  Revision := 0;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  RevisionNode := FindRequestValue(RequestObject, 'revision');
  if HasPendingMathError() or not IsWebUINumberIn(RevisionNode, 0, MaxInt, true) then
    Exit(WebUIRefuse(400, 'revision_invalid', Format('"revision" must be the' +
      ' number that GET %s gave.', [Path]), Status, ErrorCode, ErrorText));
  Revision := RevisionNode.AsInteger;
  Result := true;
end;

function IsRestoreRequest(RequestObject: TJSONObject): boolean;
var
  Node: TJSONData;
begin
  Node := FindRequestValue(RequestObject, 'restore');
  Result := (Node is TJSONBoolean) and Node.AsBoolean;
end;

function TakeCorrectedLines(RequestObject: TJSONObject; const Kind: string;
  IsLongOldLineTaken: boolean; var Cues: TWebUITimedTexts; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  LinesNode: TJSONData;
  LinePos: integer;
  LineText: string;

  function RefuseLines(const Problem: string): boolean;
  begin
    Result := WebUIRefuse(400, 'lines_invalid', Problem, Status, ErrorCode,
      ErrorText);
  end;

begin
  LinesNode := FindRequestValue(RequestObject, 'lines');
  if not (LinesNode is TJSONArray) or (LinesNode.Count <> Length(Cues)) then
    Exit(RefuseLines(Format('"lines" must be a list of %d texts, one for' +
      ' each line of the %s; an empty text removes its line.',
      [Length(Cues), Kind])));
  for LinePos := 0 to High(Cues) do
  begin
    if not (LinesNode.Items[LinePos] is TJSONString) then
      Exit(RefuseLines(Format('Line %d is not a text.', [LinePos + 1])));
    LineText := Trim(LinesNode.Items[LinePos].AsString);
    if WebUIOneLineStart(LineText, MaxInt) <> LineText then
      Exit(RefuseLines(Format('Line %d holds a line break or another control' +
        ' character. Remove it, then save again.', [LinePos + 1])));
    if (CodePointCount(LineText) > csWebUITranscriptLineMaxChars) and
      not (IsLongOldLineTaken and (LineText = Cues[LinePos].Text)) then
      Exit(RefuseLines(Format('Line %d has %d characters; the limit is %d.' +
        ' Shorten it, then save again.', [LinePos + 1,
        CodePointCount(LineText), csWebUITranscriptLineMaxChars])));
    Cues[LinePos].Text := LineText;
  end;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Result := true;
end;

procedure AddCorrectedFile(var Files: TWebUICorrectedFiles;
  const Name, Extension, Text: string);
begin
  SetLength(Files, Length(Files) + 1);
  Files[High(Files)].Name := Name;
  Files[High(Files)].Extension := Extension;
  Files[High(Files)].Text := Text;
end;

procedure AddCorrectedSubtitles(var Files: TWebUICorrectedFiles;
  const Cues: TWebUITimedTexts);
begin
  AddCorrectedFile(Files, 'srt', 'srt', SrtText(Cues));
  AddCorrectedFile(Files, 'vtt', 'vtt', VttText(Cues));
end;

function SaveCorrection(Store: TWebUIOutputStore; const Kind, Id: string;
  Revision: integer; const Files: TWebUICorrectedFiles; InfoFields: TJSONObject;
  const StaleText: string; out Item: TJSONObject; out IsKeepLimitReached: boolean;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  case Store.ReplaceItemFiles(Kind, Id, Revision, Files, InfoFields, Item,
    IsKeepLimitReached) of
    wcrDone: Result := true;
    wcrUnknownOutput: Result := RefuseUnknownOutput(Status, ErrorCode, ErrorText);
    wcrNotSaved: Result := WebUIRefuse(500, Kind + '_not_saved', Format('The' +
      ' correction could not be saved in %s. Free some disk space or check' +
      ' the folder''s rights, then try again.', [ExcludeTrailingPathDelimiter(
      Store.KindDir(Kind))]), Status, ErrorCode, ErrorText);
  else
    Result := WebUIRefuse(409, Kind + '_changed', StaleText, Status, ErrorCode,
      ErrorText);
  end;
end;

procedure HandleCorrection(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest, LastPart: string;
  Save: TWebUISaveCorrection);
var
  RequestObject, Item: TJSONObject;
  Id, ErrorCode, ErrorText: string;
  Status: integer;
  IsSaved, IsKeepLimitReached: boolean;
begin
  if not ParseOutputPartPath(ARequest, AResponse, PathRest, LastPart, Id) or
    not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    IsSaved := Save(Id, RequestObject, Item, IsKeepLimitReached, Status,
      ErrorCode, ErrorText);
  finally
    RequestObject.Free;
  end;
  if IsSaved then SendChangedOutput(AResponse, Item, IsKeepLimitReached)
  else SendError(AResponse, Status, ErrorText, ErrorCode);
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
  FNoSpeechId := Tokenizer.TokenToId('<|nospeech|>');
  // The older name of the same token, as in whisper-base.
  if FNoSpeechId < 0 then FNoSpeechId := Tokenizer.TokenToId('<|nocaptions|>');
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
  out Generated: TNeuralIntegerArray; out IsCut: boolean): string;
begin
  Generated := DecodeWhisperGreedy(Decoder, Encoder.GetLastLayer().Output,
    Prologue, Config, {Parallel=}true);
  // The decode stops at the end token or when the decoder is full.
  IsCut := Length(Prologue) + Length(Generated) >=
    Decoder.GetFirstLayer().Output.Size;
  Result := TextOfTokens(Generated);
end;

function TWebUIWhisperModel.TextOfTokens(
  const Generated: TNeuralIntegerArray): string;
var
  TextIds: TNeuralIntegerArray;
  TokenPos, TextCount, TokenCount: integer;
begin
  TokenCount := Length(Generated);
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

function TWebUIWhisperModel.TrimRepeatedEnd(
  var Generated: TNeuralIntegerArray): boolean;
var
  AllTokens, NextToken: TNeuralIntegerArray;
  KeptCount: integer;
  NextText: string;
begin
  AllTokens := Copy(Generated);
  Result := TrimRepeatedTokens(Generated);
  KeptCount := Length(Generated);
  // Equal to the last kept token only when a single token repeats.
  if not Result or (AllTokens[KeptCount] = AllTokens[KeptCount - 1]) then exit;
  NextToken := Copy(AllTokens, KeptCount, 1);
  NextText := TextOfTokens(NextToken);
  if (NextText = '.') or (NextText = '?') or (NextText = '!') or
    EndsWithOneOf(NextText, csUnspacedSentenceEnds) then
    Insert(NextToken, Generated, KeptCount);
end;

procedure TWebUIWhisperModel.MeasurePart(const Prologue,
  Generated: array of integer; IsCut: boolean;
  out NoSpeechProbability, MeanLogProbability: double);
var
  Logits: TNNetVolume;

  // The log of the softmax probability of TokenId after position Row.
  function LogProbability(Row, TokenId: integer): double;
  var
    RowBase, DepthPos: integer;
    MaxLogit: TNeuralFloat;
    ExpSum: double;
  begin
    RowBase := Logits.GetRawPos(Row, 0);
    MaxLogit := Logits.FData[RowBase + Logits.GetClassOnPixel(Row, 0)];
    ExpSum := 0;
    for DepthPos := 0 to Logits.Depth - 1 do
      ExpSum := ExpSum + Exp(Logits.FData[RowBase + DepthPos] - MaxLogit);
    Result := Logits.FData[RowBase + TokenId] - MaxLogit - Ln(ExpSum);
  end;

var
  TokenPos, ScoredCount: integer;
begin
  Logits := Decoder.GetLastLayer().Output;
  NoSpeechProbability := 0;
  if (FNoSpeechId >= 0) and (FNoSpeechId < Logits.Depth) then
    NoSpeechProbability := Exp(LogProbability(0, FNoSpeechId));
  MeanLogProbability := 0;
  // The row of a token is the one that predicted it: the row before its own.
  for TokenPos := 0 to High(Generated) do
    MeanLogProbability += LogProbability(High(Prologue) + TokenPos,
      Generated[TokenPos]);
  ScoredCount := Length(Generated);
  if not IsCut then
  begin
    MeanLogProbability += LogProbability(High(Prologue) + ScoredCount,
      Config.EosTokenId);
    Inc(ScoredCount);
  end;
  if ScoredCount > 0 then MeanLogProbability /= ScoredCount;
end;

function TWebUIWhisperModel.PartWords(const Prologue, Generated: array of integer;
  IsCut, SplitOnCharacters: boolean; const PartText: string;
  Samples: TNNetVolume; SampleRate: integer): TWebUITimedTexts;

  function WithoutSpaces(const Text: string): string;
  begin
    Result := StringsReplace(Text, [' ', #9, #10, #13], ['', '', '', ''],
      [rfReplaceAll]);
  end;

var
  AlignedTokens: TNeuralIntegerArray;
  Words: TWhisperWordTimestamps;
  TokenPos, WordPos: integer;
  PartSeconds, WordStart, WordEnd: double;
  JoinedText, LastWord: string;
begin
  Result := nil;
  if PartText = '' then exit;
  PartSeconds := Samples.Size / SampleRate;
  // Each token takes the place of the one before it, so its attention row is
  // the one that predicted it; the end token's row takes the trailing silence.
  SetLength(AlignedTokens, High(Prologue) + Length(Generated) + Ord(not IsCut));
  for TokenPos := 1 to High(Prologue) do
    AlignedTokens[TokenPos - 1] := Prologue[TokenPos];
  for TokenPos := 0 to High(Generated) do
    AlignedTokens[High(Prologue) + TokenPos] := Generated[TokenPos];
  if not IsCut then AlignedTokens[High(AlignedTokens)] := Config.EosTokenId;
  Words := WhisperWordTimestamps(Decoder, Config, Tokenizer, AlignedTokens,
    {TextStart=}High(Prologue), WhisperDefaultAlignmentHeads(
    Config.DecoderLayers, Config.DecoderHeads), {MedianKernel=}7,
    SplitOnCharacters);
  // DecodePart dropped an unfinished last character too.
  if Words <> nil then
  begin
    LastWord := Words[High(Words)].Word;
    SetLength(LastWord, Length(LastWord) - Utf8IncompleteTailLen(LastWord));
    Words[High(Words)].Word := LastWord;
  end;
  JoinedText := '';
  WordEnd := 0;
  for WordPos := 0 to High(Words) do
  begin
    JoinedText := JoinedText + Words[WordPos].Word;
    WordStart := EnsureRange(Words[WordPos].StartS, WordEnd, PartSeconds);
    WordEnd := EnsureRange(Words[WordPos].EndS, WordStart, PartSeconds);
    NarrowToSound(Samples, SampleRate, WordStart, WordEnd);
    if WordEnd - WordStart > csSubtitleWordSeconds then
    begin
      if EndsWithOneOf(Words[WordPos].Word, ['.', ',', '?', '!', ':', ';']) or
        EndsWithOneOf(Words[WordPos].Word, csUnspacedSentenceEnds) or
        EndsWithOneOf(Words[WordPos].Word, csUnspacedCommas) then
        WordEnd := WordStart + csSubtitleWordSeconds
      else WordStart := WordEnd - csSubtitleWordSeconds;
    end;
    AddTimedText(Result, Words[WordPos].Word, WordStart, WordEnd);
  end;
  if WithoutSpaces(JoinedText) <> WithoutSpaces(PartText) then
    Result := ShareTimeOverText(PartText, PartSeconds, SplitOnCharacters);
end;

{ TWebUITranscribeJob }

constructor TWebUITranscribeJob.Create(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  FSource := TakeSourceFileSettings(ASettings);
  FTranscripts := AStore;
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
  LanguagePos, AllTokenCount, CutPartCount: integer;
  LeftOutPartCount, RepeatedPartCount: integer;
  NoSpeechProbability, MeanLogProbability: double;
  Generated: TNeuralIntegerArray;
  LanguageCode, PartText, Text: string;
  IsTranslating, IsDetected, IsCut, IsTrimmed, HasSubtitles: boolean;
  IsJustDetected, IsLeftOut: boolean;
  StartTick: QWord;
  Words: TWebUITimedTexts;

  procedure ReportPartDone();
  begin
    ReportStep((PartIndex + 1) / PartCount, PartIndex + 1, PartCount,
      Format('Part %d of %d', [PartIndex + 1, PartCount]));
  end;

  // Subtitles are an extra: their failure keeps the transcript.
  procedure GiveUpSubtitles(E: Exception);
  begin
    HasSubtitles := false;
    WriteLn('[subtitles failed] job ', Self.Id, ': ', E.ClassName, ': ', E.Message);
    AddPhase('The subtitles could not be made');
  end;

  // Adds the words of the part just decoded, timed from the sound's start.
  procedure AddPartWords();
  var
    NewWords: TWebUITimedTexts;
    WordPos: integer;
    PartStartSeconds: double;
  begin
    PartStartSeconds := PartStarts[PartIndex] / SampleRate;
    // After a trim, the row of the first dropped token does the end token's job.
    NewWords := Model.PartWords(Prologue, Generated, IsCut and not IsTrimmed,
      IsWhisperTextUnspaced(LanguageCode, IsTranslating), PartText,
      PartSamples, SampleRate);
    for WordPos := 0 to High(NewWords) do
    begin
      NewWords[WordPos].StartSeconds += PartStartSeconds;
      NewWords[WordPos].EndSeconds += PartStartSeconds;
    end;
    // The space that joins the texts of two parts.
    if (Words <> nil) and (NewWords <> nil) then
      NewWords[0].Text := ' ' + NewWords[0].Text;
    Insert(NewWords, Words, Length(Words));
  end;

  procedure WriteSubtitles();
  begin
    SaveSubtitleFiles(CompanionTempName('srt'), CompanionTempName('vtt'),
      GroupSubtitleCues(Words));
    AddCompanion('srt', 'srt');
    AddCompanion('vtt', 'vtt');
  end;

begin
  StartTick := GetTickCount64();
  Model := (Loaded as TWebUIWhisperCheckpoint).Session;
  LanguageCode := Settings.Get('language', '');
  LanguagePos := FindWebUIWhisperLanguage(LanguageCode);
  IsTranslating := Settings.Get('task', '') = csTranslateTask;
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
    LeftOutPartCount := 0;
    RepeatedPartCount := 0;
    IsDetected := false;
    HasSubtitles := true;
    Words := nil;
    Prologue := nil;
    for PartIndex := 0 to PartCount - 1 do
    begin
      ReportProgress(PartIndex / PartCount, PartIndex + 1, PartCount,
        Format('Part %d of %d', [PartIndex + 1, PartCount]));
      if PartIndex < PartCount - 1 then PartEnd := PartStarts[PartIndex + 1]
      else PartEnd := Samples.Size;
      PartSamples.ReSize(PartEnd - PartStarts[PartIndex], 1, 1);
      Move(Samples.FData[PartStarts[PartIndex]], PartSamples.FData[0],
        PartSamples.Size * SizeOf(TNeuralFloat));
      // Whisper can be sure of an invented word here, so it does not get the part.
      if IsDigitalSilence(PartSamples) then
      begin
        Inc(LeftOutPartCount);
        ReportPartDone();
        continue;
      end;
      Model.EncodePart(PartSamples);
      IsJustDetected := false;
      if Prologue = nil then
      begin
        // The first part with speech picks the language, unless an earlier section of
        // the recording did; the prologue is then the same for every later part.
        if (LanguagePos < 0) and (Model.Config.VocabSize >= csWebUIWhisperMultilingualVocab) then
        begin
          if Settings.Find('recording') <> nil then
            LanguagePos := FindRecordingLanguage(FTranscripts,
              Settings.Objects['recording'].Get('id', ''));
          if LanguagePos < 0 then
          begin
            LanguagePos := Model.DetectLanguage();
            IsJustDetected := LanguagePos >= 0;
          end;
          IsDetected := LanguagePos >= 0;
        end;
        if LanguagePos >= 0 then
          LanguageCode := csWebUIWhisperLanguages[LanguagePos].Code;
        Prologue := WhisperPrologue(Model.Tokenizer, Model.Config, LanguageCode,
          IsTranslating);
      end;
      PartText := Model.DecodePart(Prologue, Generated, IsCut);
      Model.MeasurePart(Prologue, Generated, IsCut, NoSpeechProbability,
        MeanLogProbability);
      IsLeftOut := IsWhisperPartWithoutSpeech(NoSpeechProbability, MeanLogProbability);
      if IsLeftOut then Inc(LeftOutPartCount)
      else
      begin
        IsTrimmed := Model.TrimRepeatedEnd(Generated);
        if IsTrimmed then
        begin
          Inc(RepeatedPartCount);
          PartText := Model.TextOfTokens(Generated);
        end;
        if HasSubtitles then
          try
            AddPartWords();
          except
            on E: Exception do GiveUpSubtitles(E);
          end;
        Inc(AllTokenCount, Length(Generated));
        if IsCut then Inc(CutPartCount);
        if (Text <> '') and (PartText <> '') then Text := Text + ' ';
        Text := Text + PartText;
      end;
      if MustForgetWhisperLanguage(IsJustDetected, IsLeftOut, PartText) then
      begin
        LanguagePos := -1;
        LanguageCode := '';
        Prologue := nil;
        IsDetected := false;
      end;
      ReportPartDone();
    end;
  finally
    PartSamples.Free;
    Samples.Free;
  end;
  AddPhase('Saving the text');
  // LF on every platform, so the file is the same wherever it was made.
  if Text <> '' then Text := Text + #10;
  SaveTextFile(FileName, Text);
  if HasSubtitles and (Text <> '') then
    try
      WriteSubtitles();
    except
      on E: Exception do GiveUpSubtitles(E);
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
  Info.Add('left_out_part_count', LeftOutPartCount);
  Info.Add('repeated_part_count', RepeatedPartCount);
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

// True for {"id", "part", "part_count", "seconds"} of a section of a recording.
function IsRecordingNode(Node: TJSONData): boolean;
var
  Recording: TJSONObject;
begin
  if not (Node is TJSONObject) then Exit(false);
  Recording := TJSONObject(Node);
  Result := (Recording.Find('id') is TJSONString) and
    IsWebUIOutputId(Recording.Get('id', '')) and
    IsWebUINumberIn(Recording.Find('part_count'), 1, 100, true) and
    IsWebUINumberIn(Recording.Find('part'), 1,
      Recording.Get('part_count', 0), true) and
    IsWebUINumberIn(Recording.Find('seconds'), MinDouble, MaxDouble, false);
end;

function TWebUITranscribeFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Node, TaskNode, PartStartNode, RecordingNode: TJSONData;
  TaskName: string;
  HasMathError: boolean;
  Source: TWebUISourceFile;
  Upload: TWebUIUpload;
begin
  Settings := nil;
  Entry := nil;
  // First: later code could raise the pending error.
  PartStartNode := FindRequestValue(RequestObject, 'part_start_seconds');
  RecordingNode := FindRequestValue(RequestObject, 'recording');
  HasMathError := ((PartStartNode <> nil) or (RecordingNode <> nil)) and
    HasPendingMathError();
  if (PartStartNode <> nil) and (HasMathError or
    not IsWebUINumberIn(PartStartNode, 0, MaxDouble, false)) then
    Exit(WebUIRefuse(400, 'part_start_invalid', '"part_start_seconds" must be' +
      ' a number of seconds, 0 or more, or absent for a whole recording.' +
      ' Choose the part again, then press Transcribe again.', Status, ErrorCode,
      ErrorText));
  if (RecordingNode <> nil) and (HasMathError or
    not IsRecordingNode(RecordingNode)) then
    Exit(WebUIRefuse(400, 'recording_invalid', '"recording" must be {"id":' +
      ' 1 to 64 letters a-z, digits or "-", "part": 1 to part_count,' +
      ' "part_count": 1 to 100, "seconds": above 0}, or absent. Choose the' +
      ' recording again, then press Transcribe again.', Status, ErrorCode,
      ErrorText));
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
  TaskNode := FindRequestValue(RequestObject, 'task');
  TaskName := csTranscribeTask;
  if TaskNode is TJSONString then TaskName := TaskNode.AsString;
  if ((TaskNode <> nil) and not (TaskNode is TJSONString)) or
    ((TaskName <> csTranscribeTask) and (TaskName <> csTranslateTask)) then
    Exit(WebUIRefuse(400, 'task_invalid', '"task" must be "transcribe" or' +
      ' "translate", or absent.', Status, ErrorCode, ErrorText));
  if (TaskName = csTranslateTask) and not CanWhisperEntryTranslate(Entry) then
    Exit(WebUIRefuse(400, 'translation_not_offered', Entry.Name + ' knows only' +
      ' English, so it cannot translate. Choose "The spoken language", or' +
      ' another model.', Status, ErrorCode, ErrorText));
  Settings := TJSONObject.Create;
  if Node <> nil then Settings.Add('language', Node.AsString)
  else Settings.Add('language', TJSONNull.Create());
  Settings.Add('task', TaskName);
  if PartStartNode <> nil then
    Settings.Add('part_start_seconds', PartStartNode.Clone);
  if RecordingNode <> nil then Settings.Add('recording', RecordingNode.Clone);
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

procedure TWebUITranscribeFeature.RegisterRoutes();
begin
  inherited RegisterRoutes();
  Handler.AddRoute('GET', csWebUITranscribePath + '/', @HandleGetLines);
  Handler.AddRoute('POST', csWebUITranscribePath + '/', @HandleSaveLines);
end;

// The lines of a transcript, from its text and its .vtt file; false with the refusal.
function FindTranscriptLines(const Text, SubtitleText: string;
  out Cues: TWebUITimedTexts; out Separators: TStringArray; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Result := SplitTranscriptAtCues(Text, SubtitleText, Cues, Separators);
  if not Result then
    WebUIRefuse(409, 'transcript_not_editable', 'This transcript has no' +
      ' subtitles that match its text, so its lines cannot be corrected here.' +
      ' Transcribe the sound again, or save the text and correct it in another' +
      ' program.', Status, ErrorCode, ErrorText);
end;

procedure TWebUITranscribeFeature.HandleGetLines(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Id, Text, SubtitleText, ErrorCode, ErrorText: string;
  Item: TJSONObject;
  Lines: TJSONArray;
  Cues: TWebUITimedTexts;
  Separators: TStringArray;
  Status, Revision, CuePos: integer;
  IsCorrected: boolean;
begin
  if not ParseOutputPartPath(ARequest, AResponse, PathRest, 'lines', Id) then exit;
  Item := FStore.ItemWithTexts('transcript', Id, 'vtt', Text, SubtitleText);
  if Item = nil then
  begin
    RefuseUnknownOutput(Status, ErrorCode, ErrorText);
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  Revision := OutputRevision(Item, IsCorrected);
  Item.Free;
  if not FindTranscriptLines(Text, SubtitleText, Cues, Separators, Status,
    ErrorCode, ErrorText) then
  begin
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  Lines := TJSONArray.Create;
  for CuePos := 0 to High(Cues) do
    Lines.Add(TJSONObject.Create(['start_seconds', Cues[CuePos].StartSeconds,
      'text', Cues[CuePos].Text]));
  SendJSON(AResponse, 200, TJSONObject.Create(['now_ms', WebUIUnixMs(),
    'revision', Revision, 'is_corrected', IsCorrected, 'lines', Lines]));
end;

function TWebUITranscribeFeature.SaveLines(const Id: string;
  RequestObject: TJSONObject; out Item: TJSONObject;
  out IsKeepLimitReached: boolean; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
const
  csStaleText = 'This transcript was corrected somewhere else since its lines' +
    ' were read. Read them again, then make your corrections.';
var
  Text, SubtitleText: string;
  Revision: integer;
  Cues: TWebUITimedTexts;
  Separators: TStringArray;
  Files: TWebUICorrectedFiles;
  InfoFields: TJSONObject;
  IsCorrected, IsStale: boolean;
begin
  Item := nil;
  IsKeepLimitReached := false;
  Files := nil;
  // First: later code could raise the pending error.
  if not ReadCorrectionRevision(RequestObject, csWebUITranscribePath + '/<id>/lines',
    Revision, Status, ErrorCode, ErrorText) then Exit(false);
  Item := FStore.ItemWithTexts('transcript', Id, 'vtt', Text, SubtitleText);
  if Item = nil then Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
  // Before the lines: those of another revision may differ in number.
  IsStale := OutputRevision(Item, IsCorrected) <> Revision;
  FreeAndNil(Item);
  if IsStale then
    Exit(WebUIRefuse(409, 'transcript_changed', csStaleText, Status, ErrorCode,
      ErrorText));
  if not IsRestoreRequest(RequestObject) then
  begin
    if not FindTranscriptLines(Text, SubtitleText, Cues, Separators, Status,
      ErrorCode, ErrorText) or not TakeCorrectedLines(RequestObject, 'transcript',
      false, Cues, Status, ErrorCode, ErrorText) then Exit(false);
    Text := JoinCueLines(Cues, Separators);
    if Text = '' then
      Exit(WebUIRefuse(400, 'text_empty', 'Every line is empty. Keep the text' +
        ' of at least one line, or delete the transcript.', Status, ErrorCode,
        ErrorText));
    AddCorrectedFile(Files, '', 'txt', Text);
    AddCorrectedSubtitles(Files, Cues);
  end;
  InfoFields := TJSONObject.Create(['preview', WebUIOneLineStart(Text,
    csWebUITranscriptPreviewBytes)]);
  try
    Result := SaveCorrection(FStore, 'transcript', Id, Revision, Files, InfoFields,
      csStaleText, Item, IsKeepLimitReached, Status, ErrorCode, ErrorText);
  finally
    InfoFields.Free;
  end;
end;

procedure TWebUITranscribeFeature.HandleSaveLines(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
begin
  HandleCorrection(ARequest, AResponse, PathRest, 'lines', @SaveLines);
end;

initialization
  RegisterWebUIEntryLimits(csWebUIWhisperFamily, @TranscribeLimitsJSON);
end.
