unit uwebuifindphotos;

(*
uwebuifindphotos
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

// uwebuifindphotos -- the photo search by words: a compute job ranks photos by how
// well they fit words such as "a dog on a beach". The browser sends the middle
// square of each photo, 224 x 224 pixels, never the photo. A CLIP model
// (catalogue task "photo-search", family "clip") turns the words and each square
// into a vector; the cosine of two vectors is the score.
//   POST /api/find-photos  {"words", "model"?, "name", "pictures"}
//   GET  /api/find-photos  the limits of a request
// The loaded model keeps the vectors of the last photos, so the next words for
// the same photos compute only their own.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Types, fpjson, fphttpserver, neuralvolume, neuralnetwork,
  neuralpretrained, neuralhftokenizer, uwebuihttp, uwebuijobs,
  uwebuicheckpoints, uwebuioutputs, uwebuismallnetworks;

const
  csWebUIFindPhotosPath = '/api/find-photos';
  csWebUIFindPhotosKind = 'photo_search';
  csWebUIFindPhotosMin = 1;
  csWebUIFindPhotosMax = 500;
  csWebUIFindPhotosSide = 224;               // of a sent square, in pixels
  // Base64 adds a third: the most photos of this size fit in a body.
  csWebUIFindPhotosMaxPhotoBytes = 40 * 1024;
  csWebUIFindPhotosMaxBodyBytes = 32 * 1024 * 1024;
  csWebUIFindPhotosMaxHits = 50;
  // The files of a clip entry (its one source).
  csWebUIClipConfigFile = 'config.json';
  csWebUIClipProcessorFile = 'preprocessor_config.json';
  csWebUIClipVocabularyFile = 'vocab.json';
  csWebUIClipMergesFile = 'merges.txt';
  // One of them, the first that is there.
  csWebUIClipWeightsFiles: array[0..1] of string = ('model.safetensors',
    'pytorch_model.bin');

type
  TWebUIFoundPhoto = record
    Name: string;
    Width, Height: integer;                  // of the original
    FileBytes: int64;                        // of the original
    Square: string;                          // the JPEG of its middle
  end;
  TWebUIFoundPhotoArray = array of TWebUIFoundPhoto;

  TWebUIEmbeddingArray = array of TNeuralFloatDynArr;

  // A loaded CLIP model, on the CPU.
  // Coded by Claude (AI).
  TWebUIPhotoEmbedder = class(TObject)
  private
    FConfig: TClipConfig;
    FProcessor: TClipImageProcessorConfig;
    FTokenizer: TNeuralHFTokenizer;
    FTextNet, FVisionNet: TNNet;
    FNetInput, FEmbedding: TNNetVolume;
    FListKey: string;
    FListEmbeddings: TWebUIEmbeddingArray;
    // The vector of length 1 at TokenPos of the output of Net; raises when it
    // has no numbers.
    function EmbeddingAt(Net: TNNet; TokenPos: integer): TNeuralFloatDynArr;
  public
    // Loads the files of Folder; raises when they are something else.
    constructor Create(const Folder: string);
    destructor Destroy; override;
    // Raises EWebUIOutputError when the words are too many tokens.
    function EncodeWords(const Words: string): TNeuralFloatDynArr;
    // Picture: RGB values from 0 to 255.
    function EncodePicture(Picture: TNNetVolume): TNeuralFloatDynArr;
    // Keeps the vectors of a whole list instead of those of the last one.
    procedure KeepList(const Key: string; const Embeddings: TWebUIEmbeddingArray);
    property ListKey: string read FListKey;  // '': no list
    property ListEmbeddings: TWebUIEmbeddingArray read FListEmbeddings;
  end;

  // A loaded photo search checkpoint: owns its embedder.
  TWebUIPhotoEmbedderCheckpoint =
    specialize TWebUISessionCheckpoint<TWebUIPhotoEmbedder>;

  // Ranks the photos and saves the best with their squares.
  // Coded by Claude (AI).
  TWebUIFindPhotosJob = class(TWebUIGenerateJob)
  private
    FPhotos: TWebUIFoundPhotoArray;
    FWords, FSourceName: string;
    procedure ReadPhoto(PhotoPos: integer; Picture: TNNetVolume);
    function EncodePhotos(Embedder: TWebUIPhotoEmbedder): TWebUIEmbeddingArray;
    procedure SaveHits(const FileName: string; const Hits: TIntegerDynArray;
      const Scores: TDoubleDynArray);
  protected
    procedure Finished(); override;
    function LoadCheckpoint(const Local: TWebUICheckpointLocal):
      TWebUILoadedCheckpoint; override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    // ASourceName: the name of the folder, or ''.
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      ASlot: TWebUICheckpointSlot; AStore: TWebUIOutputStore;
      AEntry: TWebUICheckpointEntry; const AWords, ASourceName: string;
      const APhotos: TWebUIFoundPhotoArray; AStepDelayMs: integer);
  end;

  // The routes of the photo search. The catalogue is not owned.
  TWebUIFindPhotosFeature = class(TWebUISmallNetworkFeature)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    procedure HandleLimits(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleFind(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

implementation

uses
  Math, base64, uwebuidatasets, uwebuisavedtables, uwebuisearchtexts,
  uwebuisimilarphotos, uwebuiuploads;

const
  csRequestFields: array[0..3] of string = ('words', 'model', 'name', 'pictures');
  csPictureFields: array[0..4] of string = ('name', 'width', 'height', 'bytes',
    'jpeg');

{ TWebUIPhotoEmbedder }

constructor TWebUIPhotoEmbedder.Create(const Folder: string);
var
  WeightsPos: integer;
begin
  inherited Create;
  FNetInput := TNNetVolume.Create;
  FEmbedding := TNNetVolume.Create;
  FTokenizer := TNeuralHFTokenizer.Create;
  FTokenizer.LoadCLIPVocabAndMerges(Folder + csWebUIClipVocabularyFile,
    Folder + csWebUIClipMergesFile);
  FProcessor := ReadClipImageProcessorConfig(Folder + csWebUIClipProcessorFile);
  WeightsPos := 0;
  if not FileExists(Folder + csWebUIClipWeightsFiles[0]) then WeightsPos := 1;
  BuildClipFromSafeTensors(Folder + csWebUIClipWeightsFiles[WeightsPos],
    FTextNet, FVisionNet, FConfig, {TextSeqLen=}0, {pTrainable=}false);
  if (FProcessor.CropWidth <> FConfig.ImageSize) or
    (FProcessor.CropHeight <> FConfig.ImageSize) then
    raise EPretrainedImportError.CreateFmt('%s crops to %d x %d pixels, the' +
      ' model takes %d', [csWebUIClipProcessorFile, FProcessor.CropWidth,
      FProcessor.CropHeight, FConfig.ImageSize]);
  if FTokenizer.GetVocabSize() > FConfig.TextVocabSize then
    raise EPretrainedImportError.CreateFmt('%s has %d tokens, the model only %d',
      [csWebUIClipVocabularyFile, FTokenizer.GetVocabSize(),
      FConfig.TextVocabSize]);
end;

destructor TWebUIPhotoEmbedder.Destroy;
begin
  FVisionNet.Free;
  FTextNet.Free;
  FTokenizer.Free;
  FEmbedding.Free;
  FNetInput.Free;
  inherited Destroy;
end;

function TWebUIPhotoEmbedder.EmbeddingAt(Net: TNNet; TokenPos: integer):
  TNeuralFloatDynArr;
begin
  ClipExtractEmbedding(Net.GetLastLayer().Output, TokenPos, FEmbedding);
  if IsNan(FEmbedding.GetSum()) then
    raise Exception.Create('the model did not lead to numbers');
  Result := Copy(FEmbedding.FData, 0, FEmbedding.Size);
end;

function TWebUIPhotoEmbedder.EncodeWords(const Words: string): TNeuralFloatDynArr;
begin
  if not EncodeRequestWords(FTokenizer, Words, FNetInput,
    FConfig.TextMaxPositions) then
    raise EWebUIOutputError.Create('Too many words for this model. Use fewer.');
  FTextNet.Compute(FNetInput, 0, {Parallel=}true);
  Result := EmbeddingAt(FTextNet, ClipTextEosPosition(FNetInput,
    FConfig.EosTokenId));
end;

function TWebUIPhotoEmbedder.EncodePicture(Picture: TNNetVolume):
  TNeuralFloatDynArr;
begin
  ClipPreprocessImage(Picture, FNetInput, FProcessor);
  FVisionNet.Compute(FNetInput, 0, {Parallel=}true);
  Result := EmbeddingAt(FVisionNet, {TokenPos=}0);
end;

procedure TWebUIPhotoEmbedder.KeepList(const Key: string;
  const Embeddings: TWebUIEmbeddingArray);
begin
  FListKey := Key;
  FListEmbeddings := Embeddings;
end;

{ TWebUIFindPhotosJob }

constructor TWebUIFindPhotosJob.Create(ACatalogue: TWebUICheckpointCatalogue;
  ASlot: TWebUICheckpointSlot; AStore: TWebUIOutputStore;
  AEntry: TWebUICheckpointEntry; const AWords, ASourceName: string;
  const APhotos: TWebUIFoundPhotoArray; AStepDelayMs: integer);
begin
  inherited Create(csWebUIFindPhotosKind, WebUIJobTitle('Find photos', AWords),
    ACatalogue, ASlot, AStore, AEntry, TJSONObject.Create(['words', AWords,
    'source', TJSONObject.Create(['kind', 'upload', 'name', ASourceName])]),
    csWebUISavedTableExtension, AStepDelayMs);
  FWords := AWords;
  FSourceName := ASourceName;
  FPhotos := APhotos;
  FDoingText := 'searching the photos';
  FSmallerText := 'Choose fewer photos.';
end;

procedure TWebUIFindPhotosJob.Finished();
begin
  // The job list keeps finished jobs.
  FPhotos := nil;
  inherited Finished();
end;

function TWebUIFindPhotosJob.LoadCheckpoint(const Local: TWebUICheckpointLocal):
  TWebUILoadedCheckpoint;
begin
  Result := TWebUIPhotoEmbedderCheckpoint.Create(Local.Entry.Id, Local.Entry.Name);
  try
    TWebUIPhotoEmbedderCheckpoint(Result).AdoptSession(TWebUIPhotoEmbedder.Create(
      IncludeTrailingPathDelimiter(Local.SourceDirs[0])));
  except
    Result.Free;
    raise;
  end;
end;

function TWebUIFindPhotosJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The photos could not be searched (' + Reason + '). Choose other' +
    ' photos, then try again.';
end;

procedure TWebUIFindPhotosJob.ReadPhoto(PhotoPos: integer; Picture: TNNetVolume);
var
  Data: TMemoryStream;
  ImageFormat: TWebUIImageFormat;
begin
  Data := MemoryStreamOf(FPhotos[PhotoPos].Square);
  try
    try
      ReadDatasetPicture(Data, Picture, ImageFormat);
    except
      on E: EWebUIUploadRefused do
        raise EWebUIOutputError.CreateFmt('The photo "%s" could not be read.' +
          ' Leave it out.', [FPhotos[PhotoPos].Name]);
    end;
  finally
    Data.Free;
  end;
end;

function TWebUIFindPhotosJob.EncodePhotos(Embedder: TWebUIPhotoEmbedder):
  TWebUIEmbeddingArray;
var
  Picture: TNNetVolume;
  PhotoPos, PhotoCount: integer;
begin
  Result := nil;
  PhotoCount := Length(FPhotos);
  SetLength(Result, PhotoCount);
  Picture := TNNetVolume.Create;
  try
    for PhotoPos := 0 to PhotoCount - 1 do
    begin
      ReportStep(PhotoPos / PhotoCount, PhotoPos + 1, PhotoCount,
        Format('Photo %d of %d', [PhotoPos + 1, PhotoCount]));
      ReadPhoto(PhotoPos, Picture);
      Result[PhotoPos] := Embedder.EncodePicture(Picture);
    end;
  finally
    Picture.Free;
  end;
end;

procedure TWebUIFindPhotosJob.SaveHits(const FileName: string;
  const Hits: TIntegerDynArray; const Scores: TDoubleDynArray);
var
  Table: TJSONObject;
  HitList: TJSONArray;
  HitPos: integer;
begin
  HitList := TJSONArray.Create;
  Table := TJSONObject.Create(['version', csWebUISavedTableVersion, 'name',
    FSourceName, 'words', FWords, 'picture_count', Length(FPhotos), 'hits',
    HitList]);
  try
    for HitPos := 0 to High(Hits) do
      with FPhotos[Hits[HitPos]] do
        HitList.Add(TJSONObject.Create(['picture', Hits[HitPos], 'score',
          CosineJSON(Scores[HitPos]), 'name', Name, 'width', Width, 'height',
          Height, 'bytes', FileBytes, 'thumbnail', EncodeStringBase64(Square)]));
    CheckCancelled();
    SaveTextFile(FileName, Table.AsJSON);
  finally
    Table.Free;
  end;
end;

procedure TWebUIFindPhotosJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Embedder: TWebUIPhotoEmbedder;
  WordsEmbedding: TNeuralFloatDynArr;
  Hits: TIntegerDynArray;                    // photo positions, best first
  Scores: TDoubleDynArray;                   // of Hits
  ListKey: string;
  PhotoPos, EncodedCount: integer;
  StartTick: QWord;

  function KeyOfPhotos(): string;
  var
    Squares: TStringArray;
    SquarePos: integer;
  begin
    Squares := nil;
    SetLength(Squares, Length(FPhotos));
    for SquarePos := 0 to High(FPhotos) do
      Squares[SquarePos] := FPhotos[SquarePos].Square;
    Result := MD5OfList(Squares);
  end;

begin
  StartTick := GetTickCount64();
  Embedder := (Loaded as TWebUIPhotoEmbedderCheckpoint).Session;
  AddPhase('Searching the photos');
  // First: too many words then fail before the photos are computed.
  WordsEmbedding := Embedder.EncodeWords(FWords);
  RestartGeneratingClock();
  EncodedCount := 1;
  ListKey := KeyOfPhotos();
  if ListKey <> Embedder.ListKey then
  begin
    Embedder.KeepList(ListKey, EncodePhotos(Embedder));
    Inc(EncodedCount, Length(FPhotos));
  end;
  Hits := nil;
  Scores := nil;
  for PhotoPos := 0 to High(FPhotos) do
    AddRankedHit(PhotoPos, TNNetVolume.DotProduct(@WordsEmbedding[0],
      @Embedder.ListEmbeddings[PhotoPos][0], Length(WordsEmbedding)),
      csWebUIFindPhotosMaxHits, Hits, Scores);
  ReportProgress(-1, 0, 0, 'Saving the result');
  SaveHits(FileName, Hits, Scores);
  Info.Add('picture_count', Length(FPhotos));
  Info.Add('hit_count', Length(Hits));
  Info.Add('encoded_count', EncodedCount);
  Info.Add('preview', WebUIOneLineStart(FWords, csWebUISavedTablePreviewBytes));
  Info.Add('elapsed_seconds', RoundedNumberJSON((GetTickCount64() - StartTick) /
    1000, 3));
end;

{ The request }

// Reads one item of "pictures"; '' or what is wrong, as PhotoFactsProblem.
function PhotoProblem(Node: TJSONData; out Photo: TWebUIFoundPhoto): string;
var
  SquareWidth, SquareHeight: int64;
begin
  Photo := Default(TWebUIFoundPhoto);
  Result := PhotoFactsProblem(Node, csPictureFields, Photo.Name, Photo.Width,
    Photo.Height, Photo.FileBytes);
  if Result <> '' then exit;
  if not DecodeBase64Node(FindRequestValue(TJSONObject(Node), 'jpeg'),
    Photo.Square) or not ReadJPEGSize(Photo.Square, SquareWidth, SquareHeight) or
    (SquareWidth <> csWebUIFindPhotosSide) or
    (SquareHeight <> csWebUIFindPhotosSide) then
    Exit(Format('needs a "jpeg": its middle square as a JPEG of %d x %0:d' +
      ' pixels, in base64.', [csWebUIFindPhotosSide]));
  if Length(Photo.Square) > csWebUIFindPhotosMaxPhotoBytes then
    Exit(Format('has a "jpeg" above %d KB.',
      [csWebUIFindPhotosMaxPhotoBytes div 1024]));
end;

// Reads "pictures" after CheckPhotosRequest; false with the refusal.
function CheckPhotos(RequestObject: TJSONObject; out Photos: TWebUIFoundPhotoArray;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Pictures: TJSONData;
  PhotoPos: integer;
  Problem: string;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Photos := nil;
  Pictures := FindRequestValue(RequestObject, 'pictures');
  SetLength(Photos, Pictures.Count);
  for PhotoPos := 0 to High(Photos) do
  begin
    Problem := PhotoProblem(Pictures.Items[PhotoPos], Photos[PhotoPos]);
    if Problem <> '' then
      Exit(WebUIRefuse(400, 'pictures_invalid', Format('Picture %d %s',
        [PhotoPos + 1, Problem]), Status, ErrorCode, ErrorText));
  end;
  Result := true;
end;

{ TWebUIFindPhotosFeature }

constructor TWebUIFindPhotosFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUIFindPhotosKind, 'find_photos_jobs_busy',
    'Other photos are being searched. Wait until that is done, or stop it, then' +
    ' try again.');
  FCatalogue := ACatalogue;
end;

procedure TWebUIFindPhotosFeature.RegisterRoutes();
var
  BodyRule: TWebUIBodyRule;
begin
  BodyRule := TableBodyRule(csWebUIFindPhotosMaxBodyBytes, 'Choose fewer photos',
    'The small copies of the photos are');
  BodyRule.BusyText := 'Other photos are being sent right now. Try again in a' +
    ' moment.';
  Handler.AddRoute('GET', csWebUIFindPhotosPath, @HandleLimits);
  Handler.AddRoute('POST', csWebUIFindPhotosPath, @HandleFind, BodyRule);
end;

procedure TWebUIFindPhotosFeature.HandleLimits(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
begin
  SendJSONWithTime(AResponse, 200, 'limits', TJSONObject.Create([
    'min_pictures', csWebUIFindPhotosMin,
    'max_pictures', csWebUIFindPhotosMax,
    'side', csWebUIFindPhotosSide,
    'max_jpeg_bytes', csWebUIFindPhotosMaxPhotoBytes,
    'max_name_chars', csWebUISimilarPhotosMaxNameChars,
    'max_words_chars', csWebUIMaxWordsChars,
    'max_hits', csWebUIFindPhotosMaxHits,
    'max_body_bytes', csWebUIFindPhotosMaxBodyBytes]));
end;

procedure TWebUIFindPhotosFeature.HandleFind(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject: TJSONObject;
  Job: TWebUIJob;
  Entry: TWebUICheckpointEntry;
  Photos: TWebUIFoundPhotoArray;
  Words, SourceName, ErrorCode, ErrorText: string;
  Status: integer;
  HasMathError: boolean;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  Job := nil;
  try
    // First: later code could raise the pending error.
    HasMathError := HasPendingMathError();
    // The photos last: they take the longest.
    if CheckPhotosRequest(RequestObject, csRequestFields, HasMathError,
      'Find Photos by Words', csWebUIFindPhotosMin, csWebUIFindPhotosMax,
      SourceName, Status, ErrorCode, ErrorText) and
      FindGenerateEntry(FCatalogue, RequestObject, csWebUIPhotoSearchTask,
      'photo search model', Entry, Status, ErrorCode, ErrorText) and
      CheckRequestWords(RequestObject, Entry, 'find', Words, Status, ErrorCode,
      ErrorText) and CheckPhotos(RequestObject, Photos, Status, ErrorCode,
      ErrorText) then
      Job := TWebUIFindPhotosJob.Create(FCatalogue,
        Handler.JobSystem.CheckpointSlot, FStore, Entry, Words, SourceName,
        Photos, Handler.Options.TestStepDelayMs);
  finally
    RequestObject.Free;
  end;
  SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

end.
