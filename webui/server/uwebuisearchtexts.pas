unit uwebuisearchtexts;

(*
uwebuisearchtexts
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

// uwebuisearchtexts -- the routes of Search by Meaning: a compute job ranks the
// texts of one column of a table by how close their meaning is to a question,
// also when they share no word with it. A sentence embedding model (catalogue
// task "search", family "bert-embedding") turns the question and each passage of
// the texts into a vector; the cosine of two vectors is the score. A text ranks
// by its best passage.
//   POST /api/search-texts  {"question", "model"?, "name", "columns", "rows",
//                            "column"}
//   GET  /api/search-texts  the limits of a request
// The loaded model keeps the vectors of the last list, so the next question
// about the same list computes only its own.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Types, fpjson, fphttpserver, neuralvolume, neuralnetwork,
  neuralpretrained, neuralhftokenizer, uwebuihttp, uwebuijobs,
  uwebuicheckpoints, uwebuioutputs, uwebuismallnetworks, uwebuifindduplicates;

const
  csWebUISearchTextsPath = '/api/search-texts';
  csWebUISearchTextsKind = 'text_search';
  csWebUISearchMaxQuestionChars = 300;
  csWebUISearchMaxTextChars = 20000;         // of one text
  csWebUISearchMaxTotalChars = 1000000;      // of the searched texts
  csWebUISearchMaxHits = 100;
  // The most tokens of a passage, [CLS] and [SEP] included.
  csWebUISearchMaxPassageTokens = 128;
  // The files of a bert-embedding entry (its one source).
  csWebUIBertConfigFile = 'config.json';
  csWebUIBertWeightsFile = 'model.safetensors';
  csWebUIBertTokenizerFile = 'tokenizer.json';

type
  // A part of a text that the model takes in one go.
  TWebUIPassage = record
    Row: integer;                            // of its text, set by the job
    Text: string;
    TokenIds: TNeuralIntegerArray;           // [CLS] and [SEP] included
  end;
  TWebUIPassages = array of TWebUIPassage;

  // A loaded sentence embedding model, on the CPU. Its nets have one length at a
  // time and share the weights of the first; each computes on its own thread.
  // Coded by Claude (AI).
  TWebUITextEmbedder = class(TObject)
  private
    FFolder: string;
    FConfig: TBertConfig;
    FTokenizer: TNeuralHFTokenizer;
    FClsTokenId, FSepTokenId, FPadTokenId: integer;
    FNets: array of TNNet;
    FNetLength: integer;                     // of FNets; 0: none
    // The work of EncodeNext; the threads count FNextPos up.
    FPassages: TWebUIPassages;
    FOrder: TIntegerDynArray;
    FNextPos, FLastPos: integer;
    FOnPassage: TThreadMethod;
    FListKey: string;
    FListEmbeddings: TNeuralFloatDynArr;
    procedure FreeNets(KeptCount: integer);
    function EncodeContent(const Text: string): TNeuralIntegerArray;
    function WithEndTokens(const ContentIds: TNeuralIntegerArray):
      TNeuralIntegerArray;
    procedure EncodeNext(Index, ThreadCount: integer);
  public
    // Loads the files of Folder; raises when they are something else.
    constructor Create(const Folder: string);
    destructor Destroy; override;
    function MaxPassageTokenCount(): integer;
    // Text at its sentence ends, as many sentences together as fit; a longer
    // sentence at a space. None for a text without tokens.
    function SplitIntoPassages(const Text: string): TWebUIPassages;
    // The tokens of a question; more than MaxPassageTokenCount when too long.
    function QuestionTokens(const Question: string): TNeuralIntegerArray;
    // Reads nets for PassageCount passages of up to TokenCount tokens from disk,
    // as far as they are missing. FitsLonger: a longer net will do.
    procedure PrepareNets(TokenCount, PassageCount: integer;
      FitsLonger: boolean = false);
    // The vector of length 1, by the first net of PrepareNets.
    function Encode(const TokenIds: TNeuralIntegerArray): TNeuralFloatDynArr;
    // Forgets the last list and makes room for one of PassageCount passages.
    procedure BeginList(PassageCount: integer);
    // Encodes Passages[Order[FirstPos..LastPos]] with the nets of PrepareNets.
    // The threads call OnPassage before each passage; it may raise to end the work.
    procedure EncodeList(const Passages: TWebUIPassages;
      const Order: TIntegerDynArray; FirstPos, LastPos: integer;
      OnPassage: TThreadMethod);
    // Keeps the list as the one of Key ('': forgets it) and frees all nets but one.
    procedure EndList(const Key: string);
    // The cosine of Embedding and passage PassagePos of the list.
    function Similarity(const Embedding: TNeuralFloatDynArr;
      PassagePos: integer): double;
    property ListKey: string read FListKey;  // '': no list
  end;

  // A loaded Search by Meaning checkpoint: owns its embedder.
  TWebUITextEmbedderCheckpoint =
    specialize TWebUISessionCheckpoint<TWebUITextEmbedder>;

  // Ranks the texts and saves the best with their rows.
  // Coded by Claude (AI).
  TWebUISearchTextsJob = class(TWebUIGenerateJob)
  private
    FTable: TWebUIDuplicatesTable;
    FQuestion: string;
    FStartedCount, FPassageCount: integer;
    procedure ReportPassage();
    function SplitTexts(Embedder: TWebUITextEmbedder): TWebUIPassages;
    procedure EncodePassages(Embedder: TWebUITextEmbedder;
      const Passages: TWebUIPassages);
    procedure SaveHits(const FileName: string; const Passages: TWebUIPassages;
      const Hits: TIntegerDynArray; const Scores: TDoubleDynArray);
  protected
    procedure Finished(); override;
    function LoadCheckpoint(const Local: TWebUICheckpointLocal):
      TWebUILoadedCheckpoint; override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      ASlot: TWebUICheckpointSlot; AStore: TWebUIOutputStore;
      AEntry: TWebUICheckpointEntry; const ATable: TWebUIDuplicatesTable;
      const AQuestion: string; AStepDelayMs: integer);
  end;

  // The routes of Search by Meaning. The catalogue is not owned.
  TWebUISearchTextsFeature = class(TWebUISmallNetworkFeature)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    procedure HandleLimits(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleSearch(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

// Enters ItemPos at its rank in Hits (positions, best first, at most MaxHits),
// after those of the same score. Scores has the scores of Hits.
procedure AddRankedHit(ItemPos: integer; Score: double; MaxHits: integer;
  var Hits: TIntegerDynArray; var Scores: TDoubleDynArray);
// A cosine for a saved table, with 4 decimals.
function CosineJSON(Score: double): TJSONData;
// Also tells lists apart whose texts are equal once joined.
function MD5OfList(const Texts: TStringArray): string;

implementation

uses
  Math, Generics.Collections, md5, neuralthread, uwebuisavedtables,
  uwebuitextlists, uwebuitranslate;

const
  csRequestFields: array[0..5] of string = ('question', 'model', 'name',
    'columns', 'rows', 'column');
  // A net computes all its positions, so short passages get a short one.
  csNetLengths: array[0..3] of integer = (16, 32, 64,
    csWebUISearchMaxPassageTokens);
  // Building a net takes as long as computing several short passages.
  csPassagesPerNet = 8;
  csMaxNets = 8;

procedure AddRankedHit(ItemPos: integer; Score: double; MaxHits: integer;
  var Hits: TIntegerDynArray; var Scores: TDoubleDynArray);
var
  HitPos: integer;
begin
  HitPos := Length(Hits);
  while (HitPos > 0) and (Scores[HitPos - 1] < Score) do Dec(HitPos);
  if HitPos >= MaxHits then exit;
  Insert(ItemPos, Hits, HitPos);
  Insert(Score, Scores, HitPos);
  if Length(Hits) <= MaxHits then exit;
  SetLength(Hits, MaxHits);
  SetLength(Scores, MaxHits);
end;

function CosineJSON(Score: double): TJSONData;
begin
  Result := TWebUIPlainNumber.Create(RoundTo(EnsureRange(Score, -1, 1), -4));
end;

function MD5OfList(const Texts: TStringArray): string;
var
  Context: TMDContext;
  Digest: TMDDigest;
  Text: string;
  ByteCount: integer;
begin
  MDInit(Context, MD_VERSION_5);
  for Text in Texts do
  begin
    ByteCount := Length(Text);
    MDUpdate(Context, ByteCount, SizeOf(ByteCount));
    MDUpdate(Context, PChar(Text)^, ByteCount);
  end;
  MDFinal(Context, Digest);
  Result := MDPrint(Digest);
end;

{ TWebUITextEmbedder }

constructor TWebUITextEmbedder.Create(const Folder: string);
begin
  inherited Create;
  FFolder := Folder;
  FConfig := ReadBertConfigFromJSONFile(Folder + csWebUIBertConfigFile);
  FTokenizer := TNeuralHFTokenizer.Create;
  FTokenizer.LoadFromFile(Folder + csWebUIBertTokenizerFile);
  FClsTokenId := FTokenizer.TokenToId('[CLS]');
  FSepTokenId := FTokenizer.TokenToId('[SEP]');
  FPadTokenId := Max(0, FTokenizer.TokenToId('[PAD]'));
  if (FClsTokenId < 0) or (FSepTokenId < 0) then
    raise EPretrainedImportError.CreateFmt('%s has no [CLS] or no [SEP] token',
      [csWebUIBertTokenizerFile]);
  if FTokenizer.GetVocabSize() > FConfig.VocabSize then
    raise EPretrainedImportError.CreateFmt('%s has %d tokens, the model only %d',
      [csWebUIBertTokenizerFile, FTokenizer.GetVocabSize(), FConfig.VocabSize]);
  PrepareNets(1, 1);
end;

destructor TWebUITextEmbedder.Destroy;
begin
  FreeNets(0);
  FTokenizer.Free;
  inherited Destroy;
end;

procedure TWebUITextEmbedder.FreeNets(KeptCount: integer);
var
  NetPos: integer;
begin
  // The first net owns the weights of the others.
  for NetPos := High(FNets) downto KeptCount do FNets[NetPos].Free;
  SetLength(FNets, Min(KeptCount, Length(FNets)));
  if FNets = nil then FNetLength := 0;
end;

function TWebUITextEmbedder.MaxPassageTokenCount(): integer;
begin
  Result := Min(csWebUISearchMaxPassageTokens, FConfig.MaxPositions -
    FConfig.PositionOffset);
end;

function TWebUITextEmbedder.EncodeContent(const Text: string): TNeuralIntegerArray;
var
  PlainSpans: TNeuralTextSpanArray;
begin
  // A typed "[SEP]" is text.
  PlainSpans := nil;
  SetLength(PlainSpans, 1);
  PlainSpans[0].Start := 1;
  PlainSpans[0].Len := Length(Text);
  Result := FTokenizer.EncodeWithPlainSpans(Text, PlainSpans, []);
end;

function TWebUITextEmbedder.WithEndTokens(const ContentIds: TNeuralIntegerArray):
  TNeuralIntegerArray;
begin
  Result := Concat([FClsTokenId], ContentIds, [FSepTokenId]);
end;

function TWebUITextEmbedder.QuestionTokens(const Question: string):
  TNeuralIntegerArray;
begin
  Result := WithEndTokens(EncodeContent(Question));
end;

function TWebUITextEmbedder.SplitIntoPassages(const Text: string): TWebUIPassages;
var
  MaxContentCount: integer;
  PassageText: string;
  ContentIds: TNeuralIntegerArray;           // of PassageText

  procedure EndPassage();
  begin
    if ContentIds = nil then exit;
    SetLength(Result, Length(Result) + 1);
    Result[High(Result)].Text := PassageText;
    Result[High(Result)].TokenIds := WithEndTokens(ContentIds);
    PassageText := '';
    ContentIds := nil;
  end;

  // JoinsPassage: a space parts Piece from the piece before it.
  procedure AddPiece(const Piece: string; JoinsPassage: boolean);
  var
    PieceIds: TNeuralIntegerArray;
    BreakPos: integer;
  begin
    PieceIds := EncodeContent(Piece);
    if PieceIds = nil then exit;
    if Length(PieceIds) > MaxContentCount then
    begin
      BreakPos := MiddleBreakPos(Piece);
      if BreakPos > 1 then
      begin
        AddPiece(Trim(Copy(Piece, 1, BreakPos - 1)), JoinsPassage);
        AddPiece(Trim(Copy(Piece, BreakPos, MaxInt)), Piece[BreakPos] = ' ');
        exit;
      end;
      SetLength(PieceIds, MaxContentCount);
    end;
    if not JoinsPassage or
      (Length(ContentIds) + Length(PieceIds) > MaxContentCount) then EndPassage();
    if PassageText <> '' then PassageText := PassageText + ' ';
    PassageText := PassageText + Piece;
    // The tokenizer never joins two words, so the counts add up.
    ContentIds := Concat(ContentIds, PieceIds);
  end;

var
  Line, Sentence: string;
begin
  Result := nil;
  MaxContentCount := MaxPassageTokenCount() - 2;
  PassageText := '';
  ContentIds := nil;
  for Line in Text.Split([#13, #10]) do
    for Sentence in SplitIntoSentences(Line) do AddPiece(Sentence, true);
  EndPassage();
end;

procedure TWebUITextEmbedder.PrepareNets(TokenCount, PassageCount: integer;
  FitsLonger: boolean);
var
  Net: TNNet;
  LengthPos, NetLength, NetCount: integer;
begin
  LengthPos := 0;
  while csNetLengths[LengthPos] < TokenCount do Inc(LengthPos);
  NetLength := Min(csNetLengths[LengthPos], MaxPassageTokenCount());
  if (FNetLength < NetLength) or (not FitsLonger and (FNetLength > NetLength)) then
    FreeNets(0);
  if FNets = nil then FNetLength := NetLength;
  NetCount := EnsureRange((PassageCount + csPassagesPerNet - 1) div
    csPassagesPerNet, 1, Min(NeuralDefaultThreadCount, csMaxNets));
  while Length(FNets) < NetCount do
  begin
    // The mask makes the vector of a padded passage the exact one.
    Net := BuildBertFromSafeTensorsWithConfig(FFolder + csWebUIBertWeightsFile,
      FConfig, FNetLength, {pTrainable=}false, {pIncludePooler=}false,
      {pSeqClsHead=}false, {pQuantizeInt8=}false, {pPaddingMask=}true);
    // First into FNets, which frees it also when the link fails.
    Insert(Net, FNets, Length(FNets));
    if Length(FNets) > 1 then Net.LinkWeightsFrom(FNets[0]);
  end;
end;

function TWebUITextEmbedder.Encode(const TokenIds: TNeuralIntegerArray):
  TNeuralFloatDynArr;
var
  Embedding: TNNetVolume;
begin
  Embedding := TNNetVolume.Create;
  try
    BertEncodeTokens(FNets[0], TokenIds, FPadTokenId, Embedding);
    Result := Copy(Embedding.FData, 0, FConfig.HiddenSize);
  finally
    Embedding.Free;
  end;
end;

procedure TWebUITextEmbedder.BeginList(PassageCount: integer);
begin
  FListKey := '';
  FListEmbeddings := nil;
  SetLength(FListEmbeddings, PassageCount * FConfig.HiddenSize);
end;

procedure TWebUITextEmbedder.EncodeNext(Index, ThreadCount: integer);
var
  Embedding: TNNetVolume;
  OrderPos: integer;
begin
  Embedding := TNNetVolume.Create;
  try
    repeat
      OrderPos := NeuralAtomicIncrement(FNextPos) - 1;
      if OrderPos > FLastPos then break;
      FOnPassage();
      BertEncodeTokens(FNets[Index], FPassages[FOrder[OrderPos]].TokenIds,
        FPadTokenId, Embedding);
      Move(Embedding.FData[0], FListEmbeddings[FOrder[OrderPos] *
        FConfig.HiddenSize], FConfig.HiddenSize * SizeOf(TNeuralFloat));
    until false;
  finally
    // After a failure the other threads end too, not after the whole list.
    NeuralAtomicExchange(FNextPos, FLastPos + 1);
    Embedding.Free;
  end;
end;

procedure TWebUITextEmbedder.EncodeList(const Passages: TWebUIPassages;
  const Order: TIntegerDynArray; FirstPos, LastPos: integer;
  OnPassage: TThreadMethod);
var
  Threads: TNeuralThreadList;
begin
  FPassages := Passages;
  FOrder := Order;
  FNextPos := FirstPos;
  FLastPos := LastPos;
  FOnPassage := OnPassage;
  Threads := nil;
  try
    if Length(FNets) = 1 then EncodeNext(0, 1)
    else
    begin
      Threads := TNeuralThreadList.Create(Length(FNets));
      Threads.StartProc(@EncodeNext);
    end;
  finally
    Threads.Free;
    FPassages := nil;
    FOrder := nil;
  end;
end;

procedure TWebUITextEmbedder.EndList(const Key: string);
begin
  FListKey := Key;
  if Key = '' then FListEmbeddings := nil;
  FreeNets(1);
end;

function TWebUITextEmbedder.Similarity(const Embedding: TNeuralFloatDynArr;
  PassagePos: integer): double;
begin
  Result := TNNetVolume.DotProduct(@Embedding[0], @FListEmbeddings[PassagePos *
    FConfig.HiddenSize], FConfig.HiddenSize);
end;

{ TWebUISearchTextsJob }

constructor TWebUISearchTextsJob.Create(ACatalogue: TWebUICheckpointCatalogue;
  ASlot: TWebUICheckpointSlot; AStore: TWebUIOutputStore;
  AEntry: TWebUICheckpointEntry; const ATable: TWebUIDuplicatesTable;
  const AQuestion: string; AStepDelayMs: integer);
begin
  inherited Create(csWebUISearchTextsKind, WebUIJobTitle('Search', AQuestion),
    ACatalogue, ASlot, AStore, AEntry, TJSONObject.Create(['question', AQuestion,
    'column', ComparedColumnTitle(ATable), 'source', TJSONObject.Create(['kind',
    'upload', 'name', ATable.SourceName])]), csWebUISavedTableExtension,
    AStepDelayMs);
  FTable := ATable;
  FQuestion := AQuestion;
  FDoingText := 'searching the texts';
  FSmallerText := 'Use fewer rows or columns.';
end;

procedure TWebUISearchTextsJob.Finished();
begin
  // The job list keeps finished jobs.
  FTable := Default(TWebUIDuplicatesTable);
  inherited Finished();
end;

function TWebUISearchTextsJob.LoadCheckpoint(const Local: TWebUICheckpointLocal):
  TWebUILoadedCheckpoint;
begin
  Result := TWebUITextEmbedderCheckpoint.Create(Local.Entry.Id, Local.Entry.Name);
  try
    TWebUITextEmbedderCheckpoint(Result).AdoptSession(TWebUITextEmbedder.Create(
      IncludeTrailingPathDelimiter(Local.SourceDirs[0])));
  except
    Result.Free;
    raise;
  end;
end;

function TWebUISearchTextsJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The texts could not be searched (' + Reason + '). Use fewer rows or' +
    ' another column, then try again.';
end;

procedure TWebUISearchTextsJob.ReportPassage();
var
  PassageNumber: integer;
begin
  PassageNumber := NeuralAtomicIncrement(FStartedCount);
  ReportStep((PassageNumber - 1) / FPassageCount, PassageNumber, FPassageCount,
    Format('Passage %s of %s', [CountText(PassageNumber),
    CountText(FPassageCount)]));
end;

function TWebUISearchTextsJob.SplitTexts(Embedder: TWebUITextEmbedder):
  TWebUIPassages;
var
  TextPassages: TWebUIPassages;
  RowPos, PassagePos, PassageCount: integer;
begin
  Result := nil;
  PassageCount := 0;
  for RowPos := 0 to High(FTable.Texts) do
  begin
    CheckCancelled();
    TextPassages := Embedder.SplitIntoPassages(FTable.Texts[RowPos]);
    if PassageCount + Length(TextPassages) > Length(Result) then
      SetLength(Result, 2 * (PassageCount + Length(TextPassages)));
    for PassagePos := 0 to High(TextPassages) do
    begin
      Result[PassageCount] := TextPassages[PassagePos];
      Result[PassageCount].Row := RowPos;
      Inc(PassageCount);
    end;
  end;
  SetLength(Result, PassageCount);
end;

procedure TWebUISearchTextsJob.EncodePassages(Embedder: TWebUITextEmbedder;
  const Passages: TWebUIPassages);
var
  SortKeys: TInt64DynArray;                  // token count, position
  Order: TIntegerDynArray;
  PassagePos, FirstPos, LastPos, LengthPos, MaxPos: integer;
begin
  MaxPos := High(Passages);
  SortKeys := nil;
  Order := nil;
  SetLength(SortKeys, MaxPos + 1);
  SetLength(Order, MaxPos + 1);
  for PassagePos := 0 to MaxPos do
    SortKeys[PassagePos] := (int64(Length(Passages[PassagePos].TokenIds)) shl 32) or
      PassagePos;
  specialize TArrayHelper<int64>.Sort(SortKeys);
  for PassagePos := 0 to MaxPos do
    Order[PassagePos] := SortKeys[PassagePos] and $FFFFFFFF;
  FPassageCount := MaxPos + 1;
  FStartedCount := 0;
  Embedder.BeginList(FPassageCount);
  FirstPos := 0;
  for LengthPos := 0 to High(csNetLengths) do
  begin
    LastPos := FirstPos - 1;
    while (LastPos < MaxPos) and (Length(Passages[Order[LastPos + 1]].TokenIds) <=
      csNetLengths[LengthPos]) do Inc(LastPos);
    if LastPos < FirstPos then continue;
    CheckCancelled();
    FIsReadingWeights := true;
    Embedder.PrepareNets(csNetLengths[LengthPos], LastPos - FirstPos + 1);
    FIsReadingWeights := false;
    Embedder.EncodeList(Passages, Order, FirstPos, LastPos, @ReportPassage);
    FirstPos := LastPos + 1;
  end;
end;

procedure TWebUISearchTextsJob.SaveHits(const FileName: string;
  const Passages: TWebUIPassages; const Hits: TIntegerDynArray;
  const Scores: TDoubleDynArray);
var
  Table: TJSONObject;
  HitList: TJSONArray;
  Rows: TJSONData;
  HitPos, RowPos: integer;
begin
  Table := TJSONObject.Create(['version', csWebUISavedTableVersion, 'name',
    FTable.SourceName, 'question', FQuestion, 'columns',
    StringArrayJSON(FTable.Columns), 'column', FTable.Column]);
  Rows := nil;
  try
    HitList := TJSONArray.Create;
    Table.Add('hits', HitList);
    Rows := GetJSON(FTable.RowsText);
    for HitPos := 0 to High(Hits) do
    begin
      RowPos := Passages[Hits[HitPos]].Row;
      HitList.Add(TJSONObject.Create(['row', RowPos, 'cells',
        Rows.Items[RowPos].Clone, 'score', CosineJSON(Scores[HitPos]), 'passage',
        Passages[Hits[HitPos]].Text]));
    end;
    CheckCancelled();
    SaveTextFile(FileName, Table.AsJSON);
  finally
    Rows.Free;
    Table.Free;
  end;
end;

procedure TWebUISearchTextsJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Embedder: TWebUITextEmbedder;
  Passages: TWebUIPassages;
  QuestionIds: TNeuralIntegerArray;
  QuestionEmbedding: TNeuralFloatDynArr;
  Hits: TIntegerDynArray;                    // passage positions, best first
  Scores: TDoubleDynArray;                   // of Hits
  ListKey, EncodedKey: string;
  SearchedCount, EncodedCount: integer;
  StartTick: QWord;

  function KeyOfList(): string;
  var
    Texts: TStringArray;
    PassagePos: integer;
  begin
    Texts := nil;
    SetLength(Texts, Length(Passages));
    for PassagePos := 0 to High(Passages) do
      Texts[PassagePos] := Passages[PassagePos].Text;
    Result := MD5OfList(Texts);
  end;

  procedure RankTexts();
  var
    PassagePos, BestPos: integer;
    Score, BestScore: double;
  begin
    BestPos := 0;
    BestScore := -Infinity;
    for PassagePos := 0 to High(Passages) do
    begin
      Score := Embedder.Similarity(QuestionEmbedding, PassagePos);
      if IsNan(Score) then
        raise Exception.Create('the model did not lead to numbers');
      if Score > BestScore then
      begin
        BestPos := PassagePos;
        BestScore := Score;
      end;
      if (PassagePos < High(Passages)) and
        (Passages[PassagePos + 1].Row = Passages[PassagePos].Row) then continue;
      Inc(SearchedCount);
      AddRankedHit(BestPos, BestScore, csWebUISearchMaxHits, Hits, Scores);
      BestScore := -Infinity;
    end;
  end;

begin
  StartTick := GetTickCount64();
  Embedder := (Loaded as TWebUITextEmbedderCheckpoint).Session;
  AddPhase('Searching the texts');
  ReportProgress(-1, 0, 0, 'Reading the texts');
  QuestionIds := Embedder.QuestionTokens(FQuestion);
  if Length(QuestionIds) > Embedder.MaxPassageTokenCount() then
    raise EWebUIOutputError.Create('The question is too long for this model.' +
      ' Shorten it, then press Search again.');
  Passages := SplitTexts(Embedder);
  if Passages = nil then
    raise EWebUIOutputError.Create('This column has no text to search. Choose' +
      ' another column, then press Search again.');
  RestartGeneratingClock();
  EncodedCount := 1;
  ListKey := KeyOfList();
  if ListKey <> Embedder.ListKey then
  begin
    EncodedKey := '';
    try
      EncodePassages(Embedder, Passages);
      EncodedKey := ListKey;
    finally
      Embedder.EndList(EncodedKey);
    end;
    Inc(EncodedCount, Length(Passages));
  end;
  FIsReadingWeights := true;
  Embedder.PrepareNets(Length(QuestionIds), 1, {FitsLonger=}true);
  FIsReadingWeights := false;
  QuestionEmbedding := Embedder.Encode(QuestionIds);
  Hits := nil;
  Scores := nil;
  SearchedCount := 0;
  RankTexts();
  ReportProgress(-1, 0, 0, 'Saving the table');
  SaveHits(FileName, Passages, Hits, Scores);
  Info.Add('row_count', Length(FTable.Texts));
  Info.Add('searched_count', SearchedCount);
  Info.Add('hit_count', Length(Hits));
  Info.Add('passage_count', Length(Passages));
  Info.Add('encoded_count', EncodedCount);
  Info.Add('preview', WebUIOneLineStart(FQuestion, csWebUISavedTablePreviewBytes));
  Info.Add('elapsed_seconds', RoundedNumberJSON((GetTickCount64() - StartTick) /
    1000, 3));
end;

{ TWebUISearchTextsFeature }

function SearchTableRule(): TWebUITableRule;
begin
  Result.ToolName := 'Search by Meaning';
  Result.Purpose := 'to search';
  Result.MinRows := 1;
  Result.MaxTextChars := csWebUISearchMaxTextChars;
  Result.MaxTotalChars := csWebUISearchMaxTotalChars;
end;

constructor TWebUISearchTextsFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUISearchTextsKind, 'search_jobs_busy',
    'Another list is being searched. Wait until that is done, or stop it, then' +
    ' try again.');
  FCatalogue := ACatalogue;
end;

procedure TWebUISearchTextsFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', csWebUISearchTextsPath, @HandleLimits);
  Handler.AddRoute('POST', csWebUISearchTextsPath, @HandleSearch,
    TableBodyRule(csWebUIDuplicatesMaxBodyBytes, 'Leave out columns or rows'));
end;

procedure TWebUISearchTextsFeature.HandleLimits(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  Limits: TJSONObject;
begin
  Limits := TableLimitsJSON(SearchTableRule());
  Limits.Add('max_question_chars', csWebUISearchMaxQuestionChars);
  Limits.Add('max_hits', csWebUISearchMaxHits);
  SendJSONWithTime(AResponse, 200, 'limits', Limits);
end;

procedure TWebUISearchTextsFeature.HandleSearch(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject: TJSONObject;
  Job: TWebUIJob;
  Entry: TWebUICheckpointEntry;
  Table: TWebUIDuplicatesTable;
  Question, ErrorCode, ErrorText: string;
  Status: integer;
  HasMathError: boolean;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  Job := nil;
  try
    // First: later code could raise the pending error.
    HasMathError := HasPendingMathError();
    if CheckRequestPrompt(RequestObject, 'question', 'There is no question. Type' +
      ' one, then press Search.', 'The question has %d characters; the limit is' +
      ' %d. Shorten it, then press Search again.', csWebUISearchMaxQuestionChars,
      Question, Status, ErrorCode, ErrorText) and
      FindGenerateEntry(FCatalogue, RequestObject, csWebUISearchTask,
      'text search model', Entry, Status, ErrorCode, ErrorText) and
      CheckComparedTable(RequestObject, csRequestFields, HasMathError,
      SearchTableRule(), Table, Status, ErrorCode, ErrorText) then
      Job := TWebUISearchTextsJob.Create(FCatalogue,
        Handler.JobSystem.CheckpointSlot, FStore, Entry, Table, Trim(Question),
        Handler.Options.TestStepDelayMs);
  finally
    RequestObject.Free;
  end;
  SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

end.
