unit uwebuihubdatasets;

(*
uwebuihubdatasets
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

// uwebuihubdatasets -- a Hugging Face image dataset as a dataset of the
// classifier feature, read through Hugging Face's dataset viewer
// (datasets-server.huggingface.co; no Parquet reader):
//   POST /api/hub-datasets/look-up   {"dataset", "config"?}: the facts the
//                                    page needs, or why it cannot train
//   POST /api/hub-datasets/download  a dataset_download job (download lane)
//                                    that writes the pictures into the store.
// Anonymous requests only, to csWebUIHubViewerEndpoint and huggingface.co/api/datasets/.

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}

interface

uses
  Types, Classes, SysUtils, fpjson, fphttpserver, uwebuihttp, uwebuijobs,
  uwebuidatasets, uwebuiaddedmodels;

const
  csWebUIHubLookUpPath = '/api/hub-datasets/look-up';
  csWebUIHubDownloadPath = '/api/hub-datasets/download';
  csWebUIDatasetDownloadJobKind = 'dataset_download';
  csWebUIHubViewerEndpoint = 'https://datasets-server.huggingface.co';
  // Rows of one /rows or /filter page: the viewer's largest "length".
  csWebUIHubRowsPerPage = 100;
  // The page's time estimate: pictures x csWebUIHubSecondsPerPicture + per
  // part ceil(pictures / 100) x csWebUIHubSecondsPerRowsPage; a class the
  // /rows pages leave short costs csWebUIHubSecondsPerFilterPage more per
  // page. From C8's real runs (2026-12-16, Colab CPU VM, one kept
  // connection): pictures 0.008-0.010 s, /rows pages 0.55-0.80 s; /filter
  // pages 5-9 s each, derived from the first run (one connection per
  // request), not measured alone.
  csWebUIHubSecondsPerPicture = 0.01;
  csWebUIHubSecondsPerRowsPage = 0.8;
  csWebUIHubSecondsPerFilterPage = 5.0;
  // The pictures per class the page offers first (C0's proposal).
  csWebUIHubDefaultTrainingPerCategory = 500;
  csWebUIHubDefaultHeldOutPerCategory = 100;
  // Look-ups running at a time, all pages together.
  csWebUIMaxHubLookUps = 2;

type
  // A class column (a ClassLabel) of the looked-up config.
  TWebUIHubCategoryColumn = record
    Name: string;
    // As the store keeps them (DatasetCategoryNames), in label order.
    CategoryNames: TStringArray;
    // Pictures per category of each part; nil when Hugging Face gave no count.
    Counts: array[TWebUIDatasetPart] of TIntegerDynArray;
  end;

  // What a look-up found; Config '' while the user must choose one of Configs.
  TWebUIHubDatasetFacts = record
    RepoId, Revision, LicenceTag: string;
    Configs: TStringArray;
    Config: string;
    ImageColumn: string;
    // The split of each part; held-out '' when the store makes its own share.
    PartSplits: array[TWebUIDatasetPart] of string;
    Columns: array of TWebUIHubCategoryColumn;
  end;

  // The look-up and download routes; the store is not owned.
  TWebUIHubDatasetsFeature = class(TWebUIFeature)
  private
    FStore: TWebUIDatasetStore;
    FTestEndpoint: string;
    FLookUpSlots: TWebUIBodySlots;
    // LookUpHubDataset within the look-up slots; false after it sent the refusal.
    function LookUpOrSendError(const Text, ConfigText: string;
      AResponse: TFPHTTPConnectionResponse;
      out Facts: TWebUIHubDatasetFacts): boolean;
    procedure HandleLookUp(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleDownload(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    // The selftest can simulate a CPU count when using a fake Hub.
    TestPictureWorkers: integer;
    // ATestEndpoint '' = the real hosts; else a test server (TestHubURL).
    constructor Create(AStore: TWebUIDatasetStore; const ATestEndpoint: string);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
  end;

// Reads the dataset Text names (ConfigText: the config to use, '' = the one
// the address names or the only one); raises EWebUIDatasetRefused.
function LookUpHubDataset(const Text, ConfigText, TestEndpoint: string):
  TWebUIHubDatasetFacts;
// The "dataset" of the look-up reply.
function HubDatasetFactsJSON(const Facts: TWebUIHubDatasetFacts): TJSONObject;
// True for an https address on Hugging Face's viewer host or below
// huggingface.co/api/datasets/: the only places this unit fetches from.
function IsAllowedHubDatasetURL(const URL: string): boolean;

function InspectHubDataset(const Text, ConfigText, TestEndpoint: string;
  out Files: TWebUIHubFileArray): TJSONObject;

implementation

uses
  Math, SyncObjs, jsonparser, fphttpclient, neuralhfhub, neuralchathttp,
  neuralvolume, neuralthread,
  uwebuicheckpoints, uwebuioutputs, uwebuiuploads;

const
  csHubApiDatasetsPrefix = 'https://huggingface.co/api/datasets/';
  // Byte caps of one answer: C0 saw 33-66 KB per 100-row page and pictures
  // of 0.9 to 47 KB; a dataset's information lists its files.
  csMaxViewerJSONBytes = 1024 * 1024;
  csMaxHubInfoBytes = 4 * 1024 * 1024;
  csMaxPictureBytes = 4 * 1024 * 1024;
  // The full-size FPImage and RGB volume together use 20 bytes per pixel.
  csMaxDecodingPixels = 4 * csWebUIMaxUploadPixels;
  // A look-up makes 7 requests (8 for a renamed dataset).
  csMaxLookUpRequests = 16;
  csMaxLookUpBytes = int64(16) * 1024 * 1024;
  // A download: per planned picture 2 requests and 1 MiB on average, plus
  // this much for the pages; then it stops with a sentence.
  csDownloadExtraRequests = 2000;
  csDownloadExtraBytes = int64(256) * 1024 * 1024;
  // Retries of a picture answered 500 or 502-504, those of a page or an answer
  // 429 or none (about 8 minutes), and the longest pause, also of a Retry-After.
  csMaxRetries = 4;
  csMaxOutageRetries = 12;
  csMaxRetryWaitSeconds = 60;
  // Pictures failing one after another that point to an outage or a broken dataset.
  csMaxFailedInARow = 5;
  // The viewer signs a picture link for 1 hour (C0); an older page is asked again.
  csPictureLinkLifeMs = 50 * 60 * 1000;
  // Configs and splits read at most from /splits.
  csMaxSplitEntries = 10000;
  // Rows a /filter page asks for beyond the pictures still wanted (rows
  // without a readable picture).
  csFilterMarginRows = 5;
  csMaxColumnNameChars = 64;
  csLookUpFields: array[0..1] of string = ('dataset', 'config');
  csDownloadFields: array[0..6] of string = ('dataset', 'config', 'column',
    'revision', 'training_per_category', 'held_out_per_category', 'name');
  csPartFields: array[TWebUIDatasetPart] of string = ('training_per_category',
    'held_out_per_category');
  // A part's name in JSON, as in the dataset routes' categories.
  csPartNames: array[TWebUIDatasetPart] of string = ('training', 'held_out');
  csHeldOutSplits: array[0..2] of string = ('test', 'validation', 'valid');
  // Classes the result lists at most in missing_classes and in incomplete_classes.
  csMaxListedCategories = 20;

type
  // The GETs of one look-up or one download: each URL checked by
  // IsAllowedHubDatasetURL, anonymous, no redirect followed, all counted.
  TWebUIHubDatasetClient = class(TObject)
  private
    FReaders: array of TWebUIHubReader;
    FLock: TCriticalSection;
    FTestEndpoint, FShown: string;
    FJob: TWebUIJob;              // nil: no retry (an HTTP thread waits)
    FRequestCount, FMaxRequests, FRetryCount: integer;
    FByteCount, FReservedBytes, FMaxBytes: int64;
    FWaitedMs, FResumeTick: QWord;
    function ReserveRequest(MaxBytes: int64): int64;
    procedure FinishRequest(ReservedBytes, ReceivedBytes: int64;
      var WaitSeconds: integer);
    procedure RefuseByteLimit();
    function GetWaitedMs(): QWord;
    // Raises EWebUIDatasetRefused for a failed viewer answer of What.
    procedure RefuseViewerAnswer(Status: integer; const Body, What: string);
  public
    // The revision every viewer answer must carry; '' = the first one sets it.
    Revision: string;
    // Shown: the dataset's name for sentences.
    constructor Create(const ATestEndpoint, AShown: string; AJob: TWebUIJob;
      AMaxRequests: integer; AMaxBytes: int64; AReaderCount: integer = 1);
    destructor Destroy; override;
    // The status of a GET of URL (at most MaxBytes); raises when URL is not
    // allowed or a bound is passed; retries for a job (429, no answer: longer).
    function Get(const URL: string; MaxBytes: int64; out Body: string;
      ReaderPos: integer = 0; MaxRetries: integer = csMaxRetries): integer;
    // The JSON object of GET <viewer>/<Route>, its revision checked when
    // IsPinned; raises EWebUIDatasetRefused with a sentence about What.
    function ViewerJSON(const Route, What: string;
      IsPinned: boolean = true): TJSONObject;
    property RequestCount: integer read FRequestCount;
    // Retries after a busy or missing answer, and the time spent waiting.
    property RetryCount: integer read FRetryCount;
    property WaitedMs: QWord read GetWaitedMs;
  end;

  TWebUIHubRowAction = (hraIgnore, hraSkip, hraFetch);
  TWebUIHubPictureSlot = record
    Action: TWebUIHubRowAction;
    Category, Status: integer;
    URL, Link, Bytes: string;
    IsFetched: boolean;
    Picture: TNNetVolume;
  end;

  TWebUIHubDatasetDownloadJob = class(TWebUIJob)
  private
    FStore: TWebUIDatasetStore;
    FFacts: TWebUIHubDatasetFacts;
    FColumn: TWebUIHubCategoryColumn;
    FCaps: array[TWebUIDatasetPart] of integer;   // -1 = all
    // Pictures per category of each part; zeros for a part without a split.
    FPlannedCounts, FSavedCounts: array[TWebUIDatasetPart] of TIntegerDynArray;
    FIsStopping: TWebUIStopCheck;
    FIsFinishCalled, FIsFinishRefused, FIsKept: boolean;
    FName, FTestEndpoint, FDatasetId: string;
    FPlannedCount, FSavedCount, FKeptCount, FSkippedCount, FFailedInARow: integer;
    // Set from the fifth 5xx in a row to the next picture that arrives.
    FIsOutageSuspected: boolean;
    // What the requests cost, for the result and the page's time estimate.
    FRowsPageCount, FFilterPageCount, FPictureFetchCount: integer;
    FRowsPageMs, FFilterPageMs, FPictureMs: QWord;
    FClient: TWebUIHubDatasetClient;
    FWorkers: TNeuralThreadList;
    FBatch: array of TWebUIHubPictureSlot;
    FPictureWorkerCount, FBatchCount: integer;
    FReservedPixels: LongInt;
    procedure FetchPicture(Index, WorkerCount: integer);
    procedure FetchBatch();
    procedure FetchPictures();
    // The pictures of Part: /rows pages first, then /filter for classes short.
    procedure FetchPart(Part: TWebUIDatasetPart);
    // Finishes the dataset in the store and reports what it holds in the result.
    function FinishDataset(): TWebUIDataset;
    // After a stop or failure: finishes the dataset with the pictures saved so far.
    // Returns the part of a sentence that tells the outcome; never raises.
    function KeepSavedPictures(): string;
  protected
    procedure Execute(); override;
  public
    constructor Create(AStore: TWebUIDatasetStore;
      const AFacts: TWebUIHubDatasetFacts; ColumnPos: integer;
      TrainingCap, HeldOutCap, APlannedCount, APictureWorkerCount: integer;
      const AName, ATestEndpoint: string; AIsStopping: TWebUIStopCheck);
  end;

procedure Refuse(Status: integer; const Code, Text: string);
begin
  raise EWebUIDatasetRefused.Create(Status, Code, Text);
end;

function IsAllowedHubDatasetURL(const URL: string): boolean;
var
  CharPos: integer;
begin
  Result := ((Copy(URL, 1, Length(csWebUIHubViewerEndpoint) + 1) =
    csWebUIHubViewerEndpoint + '/') or (Copy(URL, 1,
    Length(csHubApiDatasetsPrefix)) = csHubApiDatasetsPrefix)) and
    (Length(URL) <= 4096);
  if Result then
    for CharPos := 1 to Length(URL) do
      if (URL[CharPos] <= ' ') or (URL[CharPos] in ['\', '"', '<', '>', #127..#255])
      then Exit(false);
end;

function EncodedQuery(const Names, Values: array of string): string;
var
  FieldPos: integer;
begin
  Result := '';
  for FieldPos := 0 to High(Names) do
  begin
    if Result <> '' then Result := Result + '&';
    Result := Result + Names[FieldPos] + '=' + EncodeURLElement(Values[FieldPos]);
  end;
end;

// Body as a JSON object when it nests at most csWebUIMaxJSONDepth deep; else nil.
function ParsedObject(const Body: string): TJSONObject;
var
  Parsed: TJSONData;
begin
  Result := nil;
  if not IsJSONNestingWithin(Body) then exit;
  try
    Parsed := GetJSON(Body);
  except
    exit;
  end;
  if Parsed is TJSONObject then Result := TJSONObject(Parsed)
  else Parsed.Free;
end;

// The member Name of Node when Node is an object; else nil. Names may hold ".".
function Member(Node: TJSONData; const Name: string): TJSONData;
begin
  Result := nil;
  if Node is TJSONObject then Result := TJSONObject(Node).Find(Name);
end;

// A whole number from 0 to 1,000,000,000 in Node; else -1.
function CountOf(Node: TJSONData): integer;
begin
  Result := -1;
  if (Node is TJSONIntegerNumber) or (Node is TJSONInt64Number) then
    if (Node.AsInt64 >= 0) and (Node.AsInt64 <= 1000000000) then
      Result := Node.AsInteger;
end;

// Letters, digits, ".", "_", "-": a column name this program puts in a filter.
function IsHubColumnName(const Name: string): boolean;
var
  CharPos: integer;
begin
  Result := (Name <> '') and (Length(Name) <= csMaxColumnNameChars);
  if Result then
    for CharPos := 1 to Length(Name) do
      if not (Name[CharPos] in ['A'..'Z', 'a'..'z', '0'..'9', '.', '_', '-']) then
        Exit(false);
end;

{ TWebUIHubDatasetClient }

constructor TWebUIHubDatasetClient.Create(const ATestEndpoint, AShown: string;
  AJob: TWebUIJob; AMaxRequests: integer; AMaxBytes: int64; AReaderCount: integer);
begin
  inherited Create;
  FLock := TCriticalSection.Create;
  SetLength(FReaders, AReaderCount);
  FTestEndpoint := ATestEndpoint;
  FShown := AShown;
  FJob := AJob;
  FMaxRequests := AMaxRequests;
  FMaxBytes := AMaxBytes;
end;

destructor TWebUIHubDatasetClient.Destroy;
var
  Reader: TWebUIHubReader;
begin
  for Reader in FReaders do Reader.Free;
  FLock.Free;
  inherited Destroy;
end;

procedure TWebUIHubDatasetClient.RefuseByteLimit();
begin
  Refuse(502, 'hub_error', Format('Hugging Face sent more than %s MB for' +
    ' %s, the most this program reads for it, so it stopped. Choose fewer' +
    ' pictures per class.', [GroupedNumber(FMaxBytes div (1024 * 1024)),
    FShown]));
end;

function TWebUIHubDatasetClient.ReserveRequest(MaxBytes: int64): int64;
var
  NowTick: QWord;
  PauseMs: integer;
begin
  repeat
    if FJob <> nil then FJob.CheckCancelled();
    FLock.Enter;
    try
      NowTick := GetTickCount64();
      if FRequestCount >= FMaxRequests then
        Refuse(502, 'hub_error', Format('Reading %s took more than %s requests,' +
          ' the most this program makes for it, so it stopped. Try again later,' +
          ' or choose fewer pictures per class.', [FShown,
          GroupedNumber(FMaxRequests)]));
      if NowTick < FResumeTick then PauseMs := Min(QWord(100), FResumeTick - NowTick)
      // Near the byte limit, let earlier requests return unused bytes first.
      else if (FReservedBytes > 0) and
        (FByteCount + FReservedBytes + MaxBytes > FMaxBytes) then PauseMs := 10
      else
      begin
        Result := Min(MaxBytes, FMaxBytes - FByteCount);
        if Result <= 0 then RefuseByteLimit();
        Inc(FRequestCount);
        Inc(FReservedBytes, Result);
        exit;
      end;
    finally
      FLock.Leave;
    end;
    Sleep(PauseMs);
  until false;
end;

procedure TWebUIHubDatasetClient.FinishRequest(ReservedBytes, ReceivedBytes: int64;
  var WaitSeconds: integer);
var
  NowTick, ResumeTick: QWord;
begin
  FLock.Enter;
  try
    Dec(FReservedBytes, ReservedBytes);
    Inc(FByteCount, ReceivedBytes);
    if FByteCount > FMaxBytes then RefuseByteLimit();
    if WaitSeconds < 0 then exit;
    // All readers respect the longest pause. Count overlapping waits once.
    NowTick := GetTickCount64();
    ResumeTick := NowTick + QWord(WaitSeconds) * 1000;
    if ResumeTick > FResumeTick then
    begin
      Inc(FWaitedMs, ResumeTick - Max(NowTick, FResumeTick));
      FResumeTick := ResumeTick;
    end
    else WaitSeconds := (FResumeTick - NowTick + 999) div 1000;
    Inc(FRetryCount);
  finally
    FLock.Leave;
  end;
end;

function TWebUIHubDatasetClient.GetWaitedMs(): QWord;
var
  NowTick: QWord;
begin
  // Only the coordinator reads the counters, after all workers have returned.
  Result := FWaitedMs;
  NowTick := GetTickCount64();
  if NowTick < FResumeTick then Dec(Result, FResumeTick - NowTick);
end;

function TWebUIHubDatasetClient.Get(const URL: string; MaxBytes: int64;
  out Body: string; ReaderPos, MaxRetries: integer): integer;
var
  SentURL, Endpoint, Code, ErrorText: string;
  Attempt, WaitSeconds, RetryLimit: integer;
  Reader: TWebUIHubReader;
  ReservedBytes, ReceivedBytes: int64;
begin
  Body := '';
  if not IsAllowedHubDatasetURL(URL) then
    Refuse(502, 'hub_error', Format('Hugging Face gave %s an address outside' +
      ' %s and huggingface.co/api/datasets/, so this program did not fetch it.' +
      ' Report the dataset to the program''s authors.', [FShown,
      csWebUIHubViewerEndpoint]));
  SentURL := URL;
  if FTestEndpoint <> '' then SentURL := TestHubURL(FTestEndpoint, URL);
  // Only this worker uses ReaderPos during a batch. Pages use reader zero
  // between batches, and a look-up uses just that reader.
  Reader := FReaders[ReaderPos];
  if Reader = nil then
  begin
    Reader := TWebUIHubReader.Create;
    Reader.IsRedirectRefused := true;
    Reader.IsConnectionKept := true;
    FReaders[ReaderPos] := Reader;
  end;
  Attempt := 0;
  repeat
    ReservedBytes := ReserveRequest(MaxBytes);
    ReceivedBytes := 0;
    WaitSeconds := -1;
    try
      Result := Reader.Read('', SentURL, ReservedBytes, Body);
      ReceivedBytes := Length(Body);
      if Result = csWebUIHubReplyTooLarge then
      begin
        ReceivedBytes := ReservedBytes;
        if ReservedBytes < MaxBytes then RefuseByteLimit();
      end;
      if (Result = HubStatusConnection) and (Reader.Failure = hfNoTLS) then
      begin
        Endpoint := HubDefaultEndpoint;
        if Pos(csWebUIHubViewerEndpoint, URL) = 1 then Endpoint := csWebUIHubViewerEndpoint;
        ErrorText := HubAnswerRefusalText(Reader, Result, Endpoint, 'dataset', FShown, Code);
        Refuse(502, Code, ErrorText);
      end;
      RetryLimit := MaxRetries;
      if (Result = HubStatusConnection) or (Result = 429) then
        RetryLimit := csMaxOutageRetries;
      if (FJob = nil) or (Attempt >= RetryLimit) or not ((Result =
        HubStatusConnection) or (Result = 429) or (Result = 500) or
        ((Result >= 502) and (Result <= 504))) then exit;
      WaitSeconds := StrToIntDef(Reader.ResponseHeader('Retry-After'), -1);
      if WaitSeconds < 0 then WaitSeconds := 2 shl Attempt;
      WaitSeconds := Min(WaitSeconds, csMaxRetryWaitSeconds);
    finally
      FinishRequest(ReservedBytes, ReceivedBytes, WaitSeconds);
    end;
    FJob.ReportDetail(Format('Hugging Face is busy; trying again in %d s',
      [WaitSeconds]));
    Inc(Attempt);
  until false;
end;

procedure TWebUIHubDatasetClient.RefuseViewerAnswer(Status: integer;
  const Body, What: string);
var
  ErrorObject: TJSONObject;
  ErrorCode, ErrorText, Location, NewName, Code, HubBody: string;
  HubStatus: integer;
begin
  ErrorCode := QuotedHubText(FReaders[0].ResponseHeader('X-Error-Code'));
  ErrorText := '';
  ErrorObject := ParsedObject(Body);
  try
    if (ErrorObject <> nil) and (ErrorObject.Find('error') is TJSONString) then
      ErrorText := QuotedHubText(ErrorObject.Strings['error']);
  finally
    ErrorObject.Free;
  end;
  if Status = csWebUIHubReplyTooLarge then
    Refuse(502, 'hub_error', Format('Hugging Face sent a %s of %s larger than' +
      ' this program reads. Try again in a few minutes.', [What, FShown]));
  if (Status = 404) and (Pos('renamed', LowerCase(ErrorText)) > 0) then
  begin
    // The hub's information answers a renamed dataset with a redirect.
    NewName := '';
    HubStatus := Get(csHubApiDatasetsPrefix + FShown, csMaxHubInfoBytes,
      HubBody);
    Location := FReaders[0].ResponseHeader('Location');
    if (HubStatus >= 300) and (HubStatus <= 399) and
      (Pos('/api/datasets/', Location) > 0) then
    begin
      NewName := Copy(Location, Pos('/api/datasets/', Location) + 14, MaxInt);
      if (Pos('?', NewName) > 0) then NewName := Copy(NewName, 1,
        Pos('?', NewName) - 1);
      if (Pos('/', NewName) = 0) or not IsHubNamePart(Copy(NewName, 1,
        Pos('/', NewName) - 1)) or not IsHubNamePart(Copy(NewName,
        Pos('/', NewName) + 1, MaxInt)) then NewName := '';
    end;
    if NewName <> '' then
      Refuse(404, 'dataset_renamed', Format('%s has been renamed on Hugging' +
        ' Face to %s. Look up %s instead.', [FShown, NewName, NewName]));
    Refuse(404, 'dataset_renamed', Format('%s has been renamed on Hugging' +
      ' Face. Look it up under its new name, as its page on huggingface.co' +
      ' shows it.', [FShown]));
  end;
  if (Status = 401) or (Status = 404) then
    Refuse(404, 'dataset_not_found', Format('%s was not found, or it is private' +
      ' or gated; this program reads only public datasets without a token.',
      [FShown]));
  if ErrorCode = 'TooBigContentError' then
    Refuse(422, 'rows_too_large', Format('Hugging Face refuses to serve rows of' +
      ' %s (its files are too large to page), so this program cannot read it.',
      [FShown]));
  if (Status = 501) or ((Status >= 400) and (Status <= 499) and (Status <> 429)
    and (ErrorCode <> '')) then
  begin
    if ErrorCode = '' then ErrorCode := ErrorText;
    if ErrorCode = '' then ErrorCode := 'HTTP ' + IntToStr(Status);
    Refuse(422, 'viewer_unavailable', Format('Hugging Face cannot show %s as' +
      ' rows (%s), so this program cannot read it.', [FShown, ErrorCode]));
  end;
  ErrorText := HubAnswerRefusalText(FReaders[0], Status, csWebUIHubViewerEndpoint,
    What, FShown, Code);
  Refuse(502, Code, ErrorText);
end;

function TWebUIHubDatasetClient.ViewerJSON(const Route, What: string;
  IsPinned: boolean): TJSONObject;
var
  Body, AnswerRevision: string;
  Status: integer;
begin
  Status := Get(csWebUIHubViewerEndpoint + '/' + Route, csMaxViewerJSONBytes,
    Body, 0, csMaxOutageRetries);
  if Status <> 200 then RefuseViewerAnswer(Status, Body, What);
  AnswerRevision := FReaders[0].ResponseHeader('x-revision');
  if not IsPinned then AnswerRevision := Revision
  else if (AnswerRevision = '') or not IsHubNamePart(AnswerRevision) then
    Refuse(502, 'hub_error', Format('Hugging Face did not say which revision of' +
      ' %s it shows, so this program cannot pin it. Try again in a few' +
      ' minutes.', [FShown]));
  if Revision = '' then Revision := AnswerRevision
  else if not SameText(AnswerRevision, Revision) then
    Refuse(409, 'dataset_changed', Format('%s changed on Hugging Face since the' +
      ' look-up; look it up again.', [FShown]));
  Result := ParsedObject(Body);
  if Result = nil then
    Refuse(502, 'hub_error', Format('Hugging Face sent %s for %s that this' +
      ' program cannot read. Try again in a few minutes.', [What, FShown]));
end;

{ The look-up }

function InferDatasetKind(Features: TJSONData): string;
var
  Index: integer;
  Field: TJSONData;
  Name, Description: string;
  HasImage, HasLabel, HasText, HasPrompt, HasReply: boolean;
begin
  Result := '';
  if not ((Features is TJSONObject) or (Features is TJSONArray)) then exit;
  HasImage := false;
  HasLabel := false;
  HasText := false;
  HasPrompt := false;
  HasReply := false;
  for Index := 0 to Features.Count - 1 do
  begin
    Field := Features.Items[Index];
    if Features is TJSONObject then Name := TJSONObject(Features).Names[Index]
    else if Field is TJSONObject then Name := TJSONObject(Field).Get('name', '')
    else continue;
    Name := LowerCase(Name);
    Description := LowerCase(Field.AsJSON);
    if ((Name = 'messages') or (Name = 'conversations')) and
      (((Pos('"role"', Description) > 0) and (Pos('"content"', Description) > 0)) or
       ((Pos('"from"', Description) > 0) and (Pos('"value"', Description) > 0))) then
      exit('chat');
    if (Name = 'image') or (Name = 'img') or (Pos('"image"', Description) > 0) then HasImage := true;
    if (Name = 'label') or (Pos('"classlabel"', Description) > 0) or
      (Pos('"class_label"', Description) > 0) then HasLabel := true;
    if (Name = 'text') or (Name = 'document') or (Name = 'content') then HasText := true;
    if (Name = 'instruction') or (Name = 'question') or (Name = 'prompt') then HasPrompt := true;
    if (Name = 'output') or (Name = 'answer') or (Name = 'response') then HasReply := true;
  end;
  if HasImage and HasLabel then Result := 'image'
  else if HasPrompt and HasReply then Result := 'chat'
  else if HasText and not HasImage then Result := 'text';
end;

function MatchesDataFile(Paths: TJSONData; const FileName: string): boolean;
var
  Index, Star: integer;
  Pattern: string;
begin
  Result := false;
  if Paths is TJSONObject then exit(MatchesDataFile(Member(Paths, 'path'), FileName));
  if Paths is TJSONArray then
    for Index := 0 to Paths.Count - 1 do
      if MatchesDataFile(Paths.Items[Index], FileName) then exit(true);
  if not (Paths is TJSONString) then exit;
  Pattern := Paths.AsString;
  if Copy(Pattern, 1, 2) = './' then Delete(Pattern, 1, 2);
  Star := Pos('*', Pattern);
  if Star = 0 then exit(Pattern = FileName);
  if Length(FileName) < Length(Pattern) - 1 then exit;
  if Pos('/', Copy(FileName, Star, Length(FileName) - Length(Pattern) + 1)) > 0 then exit;
  Result := (Copy(FileName, 1, Star - 1) = Copy(Pattern, 1, Star - 1)) and
    (Copy(FileName, Length(FileName) - (Length(Pattern) - Star) + 1, MaxInt) =
      Copy(Pattern, Star + 1, MaxInt));
end;

function InspectHubDataset(const Text, ConfigText, TestEndpoint: string;
  out Files: TWebUIHubFileArray): TJSONObject;
var
  Client: TWebUIHubDatasetClient;
  Address: TWebUIHubAddress;
  Root, Viewer, Item, Selected: TJSONObject;
  Configs, Info, Paths, Siblings, Rows: TJSONData;
  Names: TJSONArray;
  Problem, Body, Config, Name, Revision, Kind, Ext, DataDir: string;
  Index, FileCount, CharPos: integer;
  Bytes, Size: int64;
  TextOnly: boolean;

  function ViewerObject(const Route: string): TJSONObject;
  var
    Query: string;
  begin
    Result := nil;
    if Route = 'first-rows' then Query := '&split=train' else Query := '';
    if Client.Get(csWebUIHubViewerEndpoint + '/' + Route + '?' +
      EncodedQuery(['dataset','config'], [Address.RepoId, Config]) + Query,
      csMaxViewerJSONBytes, Body) = 200 then Result := ParsedObject(Body);
  end;

begin
  Files := nil;
  if not ParseHubAddress(Text, whkDataset, Address, Problem) then
    Refuse(400, 'invalid_dataset', Problem);
  Config := ConfigText;
  if Config = '' then Config := Address.Config;
  Root := nil;
  Names := TJSONArray.Create;
  Client := TWebUIHubDatasetClient.Create(TestEndpoint, Address.RepoId, nil,
    csMaxLookUpRequests, csMaxLookUpBytes);
  try
    if Client.Get(csHubApiDatasetsPrefix + Address.RepoId + '?blobs=true',
      csMaxHubInfoBytes, Body) = 200 then Root := ParsedObject(Body);
    if Root = nil then Refuse(502, 'hub_error', 'Cannot read this public Hugging Face dataset.');
    Revision := Root.Get('sha', '');
    if (Length(Revision) <> 40) or not IsHubNamePart(Revision) then
      Refuse(502, 'hub_error', 'Hugging Face did not supply a dataset revision.');
    if (Address.Revision <> 'main') and not SameText(Address.Revision, Revision) then
      Refuse(400, 'revision_not_current', 'Use the current dataset revision.');
    Configs := Root.FindPath('cardData.configs');
    Selected := nil;
    Paths := nil;
    DataDir := '';
    if Configs is TJSONArray then
      for Index := 0 to Configs.Count - 1 do
        if Configs.Items[Index] is TJSONObject then
        begin
          Item := TJSONObject(Configs.Items[Index]);
          Name := Item.Get('config_name', '');
          if not IsWebUIDisplayText(Name, csWebUIMaxCategoryNameChars) then
            Refuse(422, 'invalid_config', 'Unsupported dataset configuration name.');
          Names.Add(Name);
          if Config <> '' then
          begin
            if Config = Name then Selected := Item;
          end
          else if (Selected = nil) or Item.Get('default', false) or
            ((Name = 'default') and not Selected.Get('default', false)) then
            Selected := Item;
        end;
    if Names.Count = 0 then
    begin
      Names.Add('default');
      if Config = '' then Config := 'default';
      if Config <> 'default' then Refuse(400, 'invalid_config', 'Choose a listed configuration.');
    end
    else
    begin
      if Selected = nil then Refuse(400, 'invalid_config', 'Choose a listed configuration.');
      Config := Selected.Get('config_name', '');
      Paths := Selected.Find('data_files');
      DataDir := Selected.Get('data_dir', '');
      if Copy(DataDir, 1, 2) = './' then Delete(DataDir, 1, 2);
      if (DataDir <> '') and (DataDir[Length(DataDir)] <> '/') then DataDir := DataDir + '/';
    end;
    Info := Root.FindPath('cardData.dataset_info');
    Kind := '';
    if Info is TJSONArray then
    begin
      for Index := 0 to Info.Count - 1 do
        if (Info.Items[Index] is TJSONObject) and
          (TJSONObject(Info.Items[Index]).Get('config_name', '') = Config) then
          Kind := InferDatasetKind(Member(Info.Items[Index], 'features'));
    end
    else if Names.Count = 1 then Kind := InferDatasetKind(Member(Info, 'features'));
    if Kind = '' then
    begin
      Viewer := ViewerObject('info');
      try
        Kind := InferDatasetKind(Member(Member(Viewer, 'dataset_info'), 'features'));
      finally
        Viewer.Free;
      end;
    end;
    if Kind = '' then
    begin
      Viewer := ViewerObject('first-rows');
      try
        Rows := Member(Viewer, 'rows');
        if (Rows is TJSONArray) and (Rows.Count > 0) then
          Kind := InferDatasetKind(Member(Rows.Items[0], 'row'));
      finally
        Viewer.Free;
      end;
    end;
    Bytes := 0;
    FileCount := 0;
    TextOnly := true;
    Siblings := Root.Find('siblings');
    if (Siblings is TJSONArray) and ((Names.Count = 1) or (Paths <> nil) or
      (DataDir <> '')) then
    begin
      SetLength(Files, Siblings.Count);
      for Index := 0 to Siblings.Count - 1 do
      begin
        if not (Siblings.Items[Index] is TJSONObject) then continue;
        Item := TJSONObject(Siblings.Items[Index]);
        Name := Item.Get('rfilename', '');
        if Copy(Name, 1, Length(DataDir)) <> DataDir then continue;
        if (Paths <> nil) and not MatchesDataFile(Paths,
          Copy(Name, Length(DataDir) + 1, MaxInt)) then continue;
        Ext := LowerCase(ExtractFileExt(Name));
        if (Ext <> '.txt') and (Ext <> '.parquet') and (Ext <> '.jsonl') and
          (Ext <> '.json') and (Ext <> '.csv') and (Ext <> '.zip') and
          (Ext <> '.gz') and (Ext <> '.zst') then continue;
        if (Length(Name) > 1024) or (Pos('..', Name) > 0) or
          (Pos('/./', '/' + Name + '/') > 0) or (Name[1] = '/') then
          Refuse(422, 'invalid_file', 'Unsupported dataset file path.');
        for CharPos := 1 to Length(Name) do
          if not (Name[CharPos] in ['a'..'z','A'..'Z','0'..'9','/','_','-','.']) then
            Refuse(422, 'invalid_file', 'Unsupported dataset file path.');
        Size := Item.Get('size', int64(-1));
        if Size = 0 then continue;
        if (Size < 0) or (Size > High(int64) - Bytes) then
          Refuse(422, 'invalid_size', 'Cannot determine dataset size.');
        Files[FileCount].Name := Name;
        Files[FileCount].SizeBytes := Size;
        Inc(FileCount);
        Inc(Bytes, Size);
        TextOnly := TextOnly and ((Ext = '.txt') or (Pos('.txt.', LowerCase(Name)) > 0));
      end;
      SetLength(Files, FileCount);
    end;
    if (Kind = '') and TextOnly and (FileCount > 0) then Kind := 'text';
    Result := TJSONObject.Create(['repo', Address.RepoId, 'revision', Revision,
      'config', Config, 'kind', Kind, 'download_bytes', Bytes, 'file_count', FileCount]);
    Result.Add('configs', Names);
    Names := nil;
  finally
    Names.Free;
    Root.Free;
    Client.Free;
  end;
end;

function LookUpHubDataset(const Text, ConfigText, TestEndpoint: string):
  TWebUIHubDatasetFacts;
var
  Client: TWebUIHubDatasetClient;
  Address: TWebUIHubAddress;
  Root, Features, Column, Statistic: TJSONObject;
  Node, Names, Items: TJSONData;
  Splits: TStringList;
  ProblemText, Body, Repo, SplitName, ConfigName, ListText, Shown: string;
  ItemPos, NamePos, ImageCount, Status, Count: integer;
  Part: TWebUIDatasetPart;
  RawNames: TStringArray;
  OutOfRangeColumn: string;
  OutOfRangeCount, UnsafeCount: integer;
  IsCounted: boolean;

  function Viewer(const Route, What: string;
    IsPinned: boolean = true): TJSONObject;
  begin
    FreeAndNil(Root);
    Root := Client.ViewerJSON(Route, What, IsPinned);
    Result := Root;
  end;

  function Query(const Names, Values: array of string): string;
  begin
    Result := EncodedQuery(Names, Values);
  end;

begin
  Result := Default(TWebUIHubDatasetFacts);
  if not ParseHubAddress(Text, whkDataset, Address, ProblemText) then
    Refuse(400, 'invalid_dataset', ProblemText);
  Repo := Address.RepoId;
  if ConfigText <> '' then Address.Config := ConfigText;
  Root := nil;
  Splits := TStringList.Create;
  Client := TWebUIHubDatasetClient.Create(TestEndpoint, Repo, nil,
    csMaxLookUpRequests, csMaxLookUpBytes);
  try
    // 1. Can the viewer page and filter its rows?
    // The revision is pinned by /splits.
    Viewer('is-valid?' + Query(['dataset'], [Repo]), 'state', false);
    if not Root.Get('viewer', false) then
      Refuse(422, 'viewer_unavailable', Format('Hugging Face cannot show %s as' +
        ' rows (its dataset viewer is off for it), so this program cannot read' +
        ' it.', [Repo]));
    if not Root.Get('filter', false) then
      Refuse(422, 'viewer_unavailable', Format('Hugging Face cannot show %s as' +
        ' rows (it cannot filter them by class), so this program cannot read' +
        ' it.', [Repo]));
    // 2. The hub's spelling and licence; a failure leaves them unknown.
    Result.RepoId := Repo;
    Status := Client.Get(csHubApiDatasetsPrefix + Repo, csMaxHubInfoBytes, Body);
    if Status = 200 then
    begin
      FreeAndNil(Root);
      Root := ParsedObject(Body);
      if Root <> nil then
      begin
        Shown := Root.Get('id', '');
        if (Pos('/', Shown) > 0) and SameText(Shown, Repo) and
          IsHubNamePart(Copy(Shown, 1, Pos('/', Shown) - 1)) and
          IsHubNamePart(Copy(Shown, Pos('/', Shown) + 1, MaxInt)) then
          Result.RepoId := Shown;
        Result.LicenceTag := HubLicenceTag(Root);
      end;
    end;
    Repo := Result.RepoId;
    // 3. Configs and splits; the revision is pinned here.
    Viewer('splits?' + Query(['dataset'], [Repo]), 'list of parts');
    Items := Root.Find('splits');
    if not (Items is TJSONArray) or (Items.Count > csMaxSplitEntries) then
      Refuse(502, 'hub_error', Format('Hugging Face sent a list of parts for %s' +
        ' that this program cannot read. Try again in a few minutes.', [Repo]));
    for ItemPos := 0 to Items.Count - 1 do
      if Items.Items[ItemPos] is TJSONObject then
      begin
        ConfigName := TJSONObject(Items.Items[ItemPos]).Get('config', '');
        SplitName := TJSONObject(Items.Items[ItemPos]).Get('split', '');
        if not IsWebUIDisplayText(ConfigName, csWebUIMaxCategoryNameChars) or
          (SplitName = '') then continue;
        if not IsStringInList(ConfigName, Result.Configs) then
          Insert(ConfigName, Result.Configs, Length(Result.Configs));
        Splits.Add(ConfigName + #0 + SplitName);
      end;
    Result.Revision := Client.Revision;
    if (Address.Revision <> 'main') and not SameText(Address.Revision,
      Result.Revision) then
      Refuse(400, 'revision_not_current', Format('This program reads %s only' +
        ' at its current revision (%s), the one Hugging Face shows as rows.' +
        ' Remove /tree/%s from the address, then look it up again.', [Repo,
        Copy(Result.Revision, 1, 12), Address.Revision]));
    if Length(Result.Configs) = 0 then
      Refuse(422, 'viewer_unavailable', Format('Hugging Face cannot show %s as' +
        ' rows (it lists no parts), so this program cannot read it.', [Repo]));
    if Address.Config <> '' then
    begin
      if not IsStringInList(Address.Config, Result.Configs) then
      begin
        ListText := '';
        for ItemPos := 0 to Min(9, High(Result.Configs)) do
          ListText := ListText + ', ' + Result.Configs[ItemPos];
        if Length(Result.Configs) > 10 then ListText := ListText + ', ...';
        Refuse(400, 'config_unknown', Format('"%s" is not a config of %s.' +
          ' Choose one of: %s.', [QuotedHubText(Address.Config), Repo,
          Copy(ListText, 3, MaxInt)]));
      end;
      Result.Config := Address.Config;
    end
    else if Length(Result.Configs) = 1 then Result.Config := Result.Configs[0]
    // The user chooses a config; the page asks again with it.
    else exit;
    for ItemPos := 0 to Splits.Count - 1 do
      if Copy(Splits[ItemPos], 1, Pos(#0, Splits[ItemPos]) - 1) = Result.Config
      then
      begin
        SplitName := Copy(Splits[ItemPos], Pos(#0, Splits[ItemPos]) + 1, MaxInt);
        if SplitName = 'train' then Result.PartSplits[wdpTraining] := SplitName;
      end;
    for NamePos := 0 to High(csHeldOutSplits) do
      if (Result.PartSplits[wdpHeldOut] = '') and (Splits.IndexOf(Result.Config +
        #0 + csHeldOutSplits[NamePos]) >= 0) then
        Result.PartSplits[wdpHeldOut] := csHeldOutSplits[NamePos];
    if Result.PartSplits[wdpTraining] = '' then
      Refuse(422, 'no_train_split', Format('%s (config %s) has no train split,' +
        ' so this program does not know which pictures to train on.', [Repo,
        QuotedHubText(Result.Config)]));
    // 4. The columns.
    Viewer('info?' + Query(['dataset', 'config'], [Repo, Result.Config]),
      'description');
    if Root.Get('partial', false) then
      Refuse(422, 'dataset_partial', Format('Hugging Face converted only part' +
        ' of %s, so this program cannot read all of it.', [Repo]));
    Node := Member(Root.Find('dataset_info'), 'features');
    if not (Node is TJSONObject) then
      Node := Member(Member(Root.Find('dataset_info'), Result.Config),
        'features');
    if not (Node is TJSONObject) then
      Refuse(502, 'hub_error', Format('Hugging Face sent a description of %s' +
        ' without its columns. Try again in a few minutes.', [Repo]));
    Features := TJSONObject(Node);
    ImageCount := 0;
    OutOfRangeColumn := '';
    OutOfRangeCount := 0;
    UnsafeCount := 0;
    for ItemPos := 0 to Features.Count - 1 do
    begin
      if not (Features.Items[ItemPos] is TJSONObject) then continue;
      Column := TJSONObject(Features.Items[ItemPos]);
      if Column.Get('_type', '') = 'Image' then
      begin
        Inc(ImageCount);
        Result.ImageColumn := Features.Names[ItemPos];
      end
      else if Column.Get('_type', '') = 'ClassLabel' then
      begin
        Names := Column.Find('names');
        if not IsHubColumnName(Features.Names[ItemPos]) then
          Inc(UnsafeCount)
        else if not (Names is TJSONArray) or
          (Names.Count < csWebUIMinDatasetCategories) or
          (Names.Count > csWebUIMaxDatasetCategories) then
        begin
          if OutOfRangeColumn = '' then
          begin
            OutOfRangeColumn := Features.Names[ItemPos];
            if Names is TJSONArray then OutOfRangeCount := Names.Count;
          end;
        end
        else
        begin
          RawNames := nil;
          SetLength(RawNames, Names.Count);
          for NamePos := 0 to Names.Count - 1 do
            if Names.Items[NamePos] is TJSONString then
              RawNames[NamePos] := Names.Items[NamePos].AsString;
          SetLength(Result.Columns, Length(Result.Columns) + 1);
          Result.Columns[High(Result.Columns)].Name := Features.Names[ItemPos];
          // Raw names here; made safe once the counts are matched to them.
          Result.Columns[High(Result.Columns)].CategoryNames := RawNames;
        end;
      end;
    end;
    if ImageCount = 0 then
      Refuse(422, 'no_picture_column', Format('%s has no picture column, so it' +
        ' cannot train a classifier.', [Repo]));
    if ImageCount > 1 then
      Refuse(422, 'no_picture_column', Format('%s has %d picture columns; this' +
        ' program reads datasets with one.', [Repo, ImageCount]));
    if Length(Result.Columns) = 0 then
    begin
      if OutOfRangeColumn <> '' then
        Refuse(422, 'category_count', Format('The class column %s of %s has %s' +
          ' classes; a classifier here needs %d to %s.', [OutOfRangeColumn, Repo,
          GroupedNumber(OutOfRangeCount), csWebUIMinDatasetCategories,
          GroupedNumber(csWebUIMaxDatasetCategories)]));
      if UnsafeCount > 0 then
        Refuse(422, 'no_category_column', Format('The class columns of %s have' +
          ' names this program does not send to Hugging Face (only letters,' +
          ' digits, ".", "_" and "-", at most %d).', [Repo,
          csMaxColumnNameChars]));
      Refuse(422, 'no_category_column', Format('%s has no class column (a' +
        ' ClassLabel), so it cannot train a classifier.', [Repo]));
    end;
    // 5. One row: the viewer pages this dataset and links its pictures here.
    Viewer('rows?' + Query(['dataset', 'config', 'split', 'offset', 'length'],
      [Repo, Result.Config, Result.PartSplits[wdpTraining], '0', '1']),
      'first row');
    Node := Root.Find('rows');
    if (Node is TJSONArray) and (Node.Count > 0) then
      Node := Member(Member(Member(Node.Items[0], 'row'), Result.ImageColumn),
        'src')
    else Node := nil;
    if not (Node is TJSONString) then
      Refuse(422, 'viewer_unavailable', Format('Hugging Face cannot show %s as' +
        ' rows (it gives no picture link), so this program cannot read it.',
        [Repo]));
    if not IsAllowedHubDatasetURL(Node.AsString) then
      Refuse(502, 'hub_error', Format('Hugging Face gave %s an address outside' +
        ' %s and huggingface.co/api/datasets/, so this program did not fetch it.' +
        ' Report the dataset to the program''s authors.', [Repo,
        csWebUIHubViewerEndpoint]));
    // 6. Pictures per class and part; a missing count stays unknown.
    for Part := Low(Part) to High(Part) do
    begin
      if Result.PartSplits[Part] = '' then continue;
      FreeAndNil(Root);
      try
        Root := Client.ViewerJSON('statistics?' + Query(['dataset', 'config',
          'split'], [Repo, Result.Config, Result.PartSplits[Part]]),
          'statistics');
      except
        on E: EWebUIDatasetRefused do
          if E.Code = 'dataset_changed' then raise;
      end;
      if Root = nil then continue;
      Items := Root.Find('statistics');
      if not (Items is TJSONArray) then continue;
      for ItemPos := 0 to Items.Count - 1 do
      begin
        if not (Items.Items[ItemPos] is TJSONObject) then continue;
        Statistic := TJSONObject(Items.Items[ItemPos]);
        Node := Statistic.FindPath('column_statistics.frequencies');
        if not (Node is TJSONObject) then continue;
        for NamePos := 0 to High(Result.Columns) do
          if Result.Columns[NamePos].Name = Statistic.Get('column_name', '') then
          begin
            SetLength(Result.Columns[NamePos].Counts[Part],
              Length(Result.Columns[NamePos].CategoryNames));
            IsCounted := false;
            for Count := 0 to High(Result.Columns[NamePos].CategoryNames) do
            begin
              Result.Columns[NamePos].Counts[Part][Count] := Max(0, CountOf(
                TJSONObject(Node).Find(Result.Columns[NamePos].CategoryNames[Count])));
              if TJSONObject(Node).Find(Result.Columns[NamePos].CategoryNames[
                Count]) <> nil then IsCounted := true;
            end;
            // Frequencies under other keys than the names: no count.
            if not IsCounted then Result.Columns[NamePos].Counts[Part] := nil;
          end;
      end;
    end;
    for NamePos := 0 to High(Result.Columns) do
      Result.Columns[NamePos].CategoryNames := DatasetCategoryNames(
        Result.Columns[NamePos].CategoryNames);
  finally
    Root.Free;
    Client.Free;
    Splits.Free;
  end;
end;

// The pictures of a category in Part, at most Cap (-1 = all); Cap itself when
// Hugging Face gave no count.
function CategoryPictureCount(const Column: TWebUIHubCategoryColumn;
  Part: TWebUIDatasetPart; CategoryPos, Cap: integer): integer;
begin
  if Column.Counts[Part] = nil then Exit(Cap);
  Result := Column.Counts[Part][CategoryPos];
  if Cap >= 0 then Result := Min(Cap, Result);
end;

// The column's pictures of Part (-1 when not counted), capped at Cap per
// category (-1 = all).
function PartPictureCount(const Column: TWebUIHubCategoryColumn;
  Part: TWebUIDatasetPart; Cap: integer): integer;
var
  CategoryPos: integer;
begin
  if (Column.Counts[Part] = nil) and (Cap < 0) then Exit(-1);
  Result := 0;
  for CategoryPos := 0 to High(Column.CategoryNames) do
    Inc(Result, CategoryPictureCount(Column, Part, CategoryPos, Cap));
end;

// The name part of RepoId cut to the store's name limit (hub names are ASCII).
function SuggestedDatasetName(const RepoId: string): string;
begin
  Result := Copy(Copy(RepoId, Pos('/', RepoId) + 1, MaxInt), 1,
    csWebUIMaxDatasetNameChars);
end;

function HubDatasetFactsJSON(const Facts: TWebUIHubDatasetFacts): TJSONObject;
var
  Configs, Columns, Categories, Choices: TJSONArray;
  ColumnObject, Parts, Category: TJSONObject;
  ItemPos, CategoryPos: integer;
  Part: TWebUIDatasetPart;

  function NullOr(const Text: string): TJSONData;
  begin
    if Text = '' then Result := TJSONNull.Create
    else Result := TJSONString.Create(Text);
  end;

  function CountJSON(Count: integer): TJSONData;
  begin
    if Count < 0 then Result := TJSONNull.Create
    else Result := TJSONIntegerNumber.Create(Count);
  end;

begin
  Configs := TJSONArray.Create;
  for ItemPos := 0 to High(Facts.Configs) do Configs.Add(Facts.Configs[ItemPos]);
  Parts := TJSONObject.Create;
  for Part := Low(Part) to High(Part) do
    Parts.Add(csPartNames[Part], NullOr(Facts.PartSplits[Part]));
  Columns := TJSONArray.Create;
  for ItemPos := 0 to High(Facts.Columns) do
  begin
    Categories := TJSONArray.Create;
    for CategoryPos := 0 to High(Facts.Columns[ItemPos].CategoryNames) do
    begin
      Category := TJSONObject.Create(['name',
        Facts.Columns[ItemPos].CategoryNames[CategoryPos]]);
      for Part := Low(Part) to High(Part) do
        if Facts.Columns[ItemPos].Counts[Part] = nil then
          Category.Add(csPartNames[Part], TJSONNull.Create)
        else
          Category.Add(csPartNames[Part],
            Facts.Columns[ItemPos].Counts[Part][CategoryPos]);
      Categories.Add(Category);
    end;
    ColumnObject := TJSONObject.Create(['name', Facts.Columns[ItemPos].Name,
      'category_count', Length(Facts.Columns[ItemPos].CategoryNames)]);
    ColumnObject.Add('categories', Categories);
    ColumnObject.Add('training_pictures', CountJSON(PartPictureCount(
      Facts.Columns[ItemPos], wdpTraining, -1)));
    if Facts.PartSplits[wdpHeldOut] = '' then
      ColumnObject.Add('held_out_pictures', TJSONNull.Create)
    else ColumnObject.Add('held_out_pictures', CountJSON(PartPictureCount(
      Facts.Columns[ItemPos], wdpHeldOut, -1)));
    Columns.Add(ColumnObject);
  end;
  Choices := TJSONArray.Create;
  if Facts.Config = '' then Choices.Add('config')
  else if Length(Facts.Columns) > 1 then Choices.Add('column');
  Result := TJSONObject.Create(['dataset', Facts.RepoId,
    'revision', Facts.Revision]);
  Result.Add('licence_tag', NullOr(Facts.LicenceTag));
  Result.Add('licence', AddedLicenceText(Facts.LicenceTag));
  Result.Add('configs', Configs);
  Result.Add('config', NullOr(Facts.Config));
  Result.Add('image_column', NullOr(Facts.ImageColumn));
  Result.Add('parts', Parts);
  Result.Add('columns', Columns);
  if Length(Facts.Columns) = 1 then Result.Add('column', Facts.Columns[0].Name)
  else Result.Add('column', TJSONNull.Create);
  Result.Add('choices', Choices);
  Result.Add('suggested_name', SuggestedDatasetName(Facts.RepoId));
  Result.Add('defaults', TJSONObject.Create([
    'training_per_category', csWebUIHubDefaultTrainingPerCategory,
    'held_out_per_category', csWebUIHubDefaultHeldOutPerCategory]));
  Result.Add('pictures_max', csWebUIMaxDatasetPictures);
  Result.Add('rows_per_page', csWebUIHubRowsPerPage);
  Result.Add('seconds_per_picture', csWebUIHubSecondsPerPicture);
  Result.Add('seconds_per_rows_page', csWebUIHubSecondsPerRowsPage);
  Result.Add('seconds_per_filter_page', csWebUIHubSecondsPerFilterPage);
end;

{ TWebUIHubDatasetDownloadJob }

constructor TWebUIHubDatasetDownloadJob.Create(AStore: TWebUIDatasetStore;
  const AFacts: TWebUIHubDatasetFacts; ColumnPos: integer;
  TrainingCap, HeldOutCap, APlannedCount, APictureWorkerCount: integer;
  const AName, ATestEndpoint: string; AIsStopping: TWebUIStopCheck);
var
  Part: TWebUIDatasetPart;
  CategoryPos: integer;
begin
  // Titled as a model's download ("Download <name>").
  inherited Create(csWebUIDatasetDownloadJobKind, 'Download ' + AName,
    wjlDownload);
  FStore := AStore;
  FFacts := AFacts;
  FColumn := AFacts.Columns[ColumnPos];
  FCaps[wdpTraining] := TrainingCap;
  FCaps[wdpHeldOut] := HeldOutCap;
  for Part := Low(Part) to High(Part) do
  begin
    SetLength(FPlannedCounts[Part], Length(FColumn.CategoryNames));
    SetLength(FSavedCounts[Part], Length(FColumn.CategoryNames));
    if FFacts.PartSplits[Part] <> '' then
      for CategoryPos := 0 to High(FPlannedCounts[Part]) do
        FPlannedCounts[Part][CategoryPos] :=
          CategoryPictureCount(FColumn, Part, CategoryPos, FCaps[Part]);
  end;
  FIsStopping := AIsStopping;
  FPlannedCount := APlannedCount;
  // A batch never crosses a viewer page or fetches more than the plan.
  FPictureWorkerCount := Max(1, Min(APictureWorkerCount,
    Min(csWebUIHubRowsPerPage, FPlannedCount)));
  FName := AName;
  FTestEndpoint := ATestEndpoint;
  SetResultValue('dataset', TJSONNull.Create);
  SetResultValue('source', TJSONObject.Create(['dataset', FFacts.RepoId,
    'config', FFacts.Config, 'column', FColumn.Name, 'revision',
    FFacts.Revision]));
  SetResultValue('pictures_planned', TJSONIntegerNumber.Create(FPlannedCount));
  SetResultValue('pictures_saved', TJSONIntegerNumber.Create(0));
  SetResultValue('pictures_skipped', TJSONIntegerNumber.Create(0));
  SetResultValue('kept', TJSONBoolean.Create(false));
  SetResultValue('stopped', TJSONBoolean.Create(false));
  SetResultValue('error_code', TJSONNull.Create);
end;

// Keep only the compressed response when the batch cannot hold another volume.
procedure DecodeHubPicture(var Slot: TWebUIHubPictureSlot;
  TryReservePixels: TWebUITryReserveImagePixels = nil);
var
  Stream: TStringBodyStream;
  PictureFormat: TWebUIImageFormat;
begin
  Stream := TStringBodyStream.Create(Slot.Bytes);
  try
    Slot.Picture := TNNetVolume.Create;
    try
      if not ReadDatasetPicture(Stream, Slot.Picture, PictureFormat,
        TryReservePixels) then
      begin
        FreeAndNil(Slot.Picture);
        exit;
      end;
    except
      on E: EWebUIUploadRefused do FreeAndNil(Slot.Picture);
    end;
    Slot.Bytes := '';
  finally
    Stream.Free;
  end;
end;

procedure TWebUIHubDatasetDownloadJob.FetchPicture(Index, WorkerCount: integer);
var
  Slot: ^TWebUIHubPictureSlot;
  MaxRetries: integer;

  function TryReservePixels(PixelCount: integer): boolean;
  var
    InUse, WorkerLimit: LongInt;
  begin
    // SaveRow may need to decode the first row while later rows still hold volumes.
    WorkerLimit := csMaxDecodingPixels;
    if FBatchCount > csMaxDecodingPixels div csWebUIMaxUploadPixels then
      Dec(WorkerLimit, csWebUIMaxUploadPixels);
    repeat
      InUse := NeuralAtomicRead(FReservedPixels);
      if InUse + PixelCount > WorkerLimit then Exit(false);
    until NeuralAtomicCmpExchange(FReservedPixels, InUse + PixelCount, InUse) = InUse;
    Result := true;
  end;

begin
  if Index >= FBatchCount then exit;
  Slot := @FBatch[Index];
  if Slot^.Action <> hraFetch then exit;
  MaxRetries := csMaxRetries;
  if FIsOutageSuspected then MaxRetries := csMaxOutageRetries;
  Slot^.Status := FClient.Get(Slot^.URL, csMaxPictureBytes, Slot^.Bytes, Index,
    MaxRetries);
  Slot^.IsFetched := true;
  if Slot^.Status <> 200 then exit;
  CheckCancelled();
  DecodeHubPicture(Slot^, @TryReservePixels);
end;

procedure TWebUIHubDatasetDownloadJob.FetchBatch();
var
  StartTick: QWord;
  SlotPos, MaxSlotPos, NextPicture: integer;
begin
  NextPicture := Min(FSavedCount + 1, FPlannedCount);
  ReportProgress(FSavedCount / Max(1, FPlannedCount), NextPicture,
    FPlannedCount, Format('Saving picture %s of %s',
    [GroupedNumber(NextPicture), GroupedNumber(FPlannedCount)]));
  StartTick := GetTickCount64();
  try
    if FBatchCount = 1 then FetchPicture(0, 1)
    else
    begin
      if FWorkers = nil then FWorkers := TNeuralThreadList.Create(FPictureWorkerCount);
      // StartProc joins every worker before returning or raising.
      FWorkers.StartProc(@FetchPicture);
    end;
  finally
    Inc(FPictureMs, GetTickCount64() - StartTick);
    MaxSlotPos := FBatchCount - 1;
    for SlotPos := 0 to MaxSlotPos do
      if FBatch[SlotPos].IsFetched then Inc(FPictureFetchCount);
  end;
end;

procedure TWebUIHubDatasetDownloadJob.FetchPictures();
var
  Part: TWebUIDatasetPart;
begin
  SetLength(FBatch, FPictureWorkerCount);
  try
    for Part := Low(Part) to High(Part) do
      if FFacts.PartSplits[Part] <> '' then FetchPart(Part);
  finally
    FreeAndNil(FWorkers);
    FBatch := nil;
  end;
end;

procedure TWebUIHubDatasetDownloadJob.FetchPart(Part: TWebUIDatasetPart);
var
  // Wanted and Saved share the arrays of FPlannedCounts and FSavedCounts.
  Wanted, Saved, Seen: TIntegerDynArray;
  Taken: TStringList;
  Page: TJSONObject;
  Rows: TJSONData;
  Route, Code: string;
  PageTick: QWord;
  CategoryPos, PartPlanned, SweepPages, PageCount, EmptyPages, Offset, Total,
    RowCount, ShortCount: integer;

  procedure Skip();
  begin
    Inc(FSkippedCount);
    SetResultValue('pictures_skipped', TJSONIntegerNumber.Create(FSkippedCount));
  end;

  // GET Route as the current page; checks its rows.
  procedure FetchPage(IsFilter: boolean);
  var
    StartTick: QWord;
  begin
    FreeAndNil(Page);
    StartTick := GetTickCount64();
    Page := FClient.ViewerJSON(Route, 'page of rows');
    if IsFilter then
    begin
      Inc(FFilterPageCount);
      Inc(FFilterPageMs, GetTickCount64() - StartTick);
    end
    else
    begin
      Inc(FRowsPageCount);
      Inc(FRowsPageMs, GetTickCount64() - StartTick);
    end;
    PageTick := GetTickCount64();
    Rows := Page.Find('rows');
    if not (Rows is TJSONArray) or (Rows.Count > csWebUIHubRowsPerPage) then
      Refuse(502, 'hub_error', Format('Hugging Face sent a page of rows of %s' +
        ' that this program cannot read. Try again in a few minutes.',
        [FFacts.RepoId]));
  end;

  // False when a pending picture could fill the class. Revisit this row once
  // the decoder has accepted or refused that picture.
  function PlanRow(var Slot: TWebUIHubPictureSlot; Row: TJSONData;
    FilterCategory: integer): boolean;
  var
    Cell: TJSONData;
    SlotPos, MaxSlotPos, Pending, QueryPos: integer;
  begin
    Result := true;
    Slot.IsFetched := false;
    Slot.Category := CountOf(Member(Row, FColumn.Name));
    Slot.Action := hraSkip;
    if (Slot.Category < 0) or (Slot.Category > High(Wanted)) or
      ((FilterCategory >= 0) and (Slot.Category <> FilterCategory)) then
    begin
      Slot.Category := -1;
      exit;
    end;
    Slot.Action := hraIgnore;
    if Saved[Slot.Category] >= Wanted[Slot.Category] then exit;
    MaxSlotPos := FBatchCount - 1;
    Pending := 0;
    for SlotPos := 0 to MaxSlotPos do
      if (FBatch[SlotPos].Action = hraFetch) and
        (FBatch[SlotPos].Category = Slot.Category) then Inc(Pending);
    if Saved[Slot.Category] + Pending >= Wanted[Slot.Category] then exit(false);
    Cell := Member(Member(Row, FFacts.ImageColumn), 'src');
    if not (Cell is TJSONString) then
    begin
      Slot.Action := hraSkip;
      exit;
    end;
    Slot.URL := Cell.AsString;
    Slot.Link := Slot.URL;
    QueryPos := Pos('?', Slot.Link);
    if QueryPos > 0 then SetLength(Slot.Link, QueryPos - 1);
    if Taken.IndexOf(Slot.Link) >= 0 then exit;
    for SlotPos := 0 to MaxSlotPos do
      if (FBatch[SlotPos].Action = hraFetch) and
        SameText(FBatch[SlotPos].Link, Slot.Link) then exit;
    Slot.Action := hraFetch;
  end;

  // Skips a picture that is missing, too large or answered 5xx; any other
  // status, the fifth failure in a row and a 5xx in an outage end the job.
  procedure SkipFailedPicture(const Slot: TWebUIHubPictureSlot; SlotPos: integer);
  var
    IsServerError: boolean;
  begin
    Inc(FFailedInARow);
    IsServerError := (Slot.Status >= 500) and (Slot.Status <= 599);
    if (FFailedInARow >= csMaxFailedInARow) or
      (IsServerError and FIsOutageSuspected) or not (IsServerError or
      (Slot.Status = csWebUIHubReplyTooLarge) or (Slot.Status = 404) or
      (Slot.Status = 410)) then
    begin
      if Slot.Status = csWebUIHubReplyTooLarge then
        Refuse(502, 'hub_error', Format('A picture of %s is larger than the' +
          ' %d MB this program reads. Choose fewer pictures, or another' +
          ' dataset.', [FFacts.RepoId, csMaxPictureBytes div (1024 * 1024)]));
      Refuse(502, 'hub_error', HubAnswerRefusalText(FClient.FReaders[SlotPos],
        Slot.Status, csWebUIHubViewerEndpoint, 'picture', FFacts.RepoId, Code));
    end;
    Taken.Add(Slot.Link);
    Skip();
  end;

  procedure SaveRow(var Slot: TWebUIHubPictureSlot; SlotPos: integer;
    IsFilter: boolean);
  var
    StartTick: QWord;
  begin
    if not IsFilter and (Slot.Category >= 0) then Inc(Seen[Slot.Category]);
    case Slot.Action of
      hraIgnore: exit;
      hraSkip:
        begin
          Skip();
          exit;
        end;
    end;
    if Slot.Status <> 200 then
    begin
      SkipFailedPicture(Slot, SlotPos);
      exit;
    end;
    FFailedInARow := 0;
    FIsOutageSuspected := false;
    Taken.Add(Slot.Link);
    if Slot.Bytes <> '' then
    begin
      StartTick := GetTickCount64();
      DecodeHubPicture(Slot);
      Inc(FPictureMs, GetTickCount64() - StartTick);
      CheckCancelled();
    end;
    if Slot.Picture = nil then
    begin
      Skip();
      exit;
    end;
    FStore.AddPicture(FDatasetId, Slot.Category, Part, Slot.Picture);
    FreeAndNil(Slot.Picture);
    Inc(Saved[Slot.Category]);
    Inc(FSavedCount);
    SetResultValue('pictures_saved', TJSONIntegerNumber.Create(FSavedCount));
  end;

  function SavePage(IsFilter: boolean; FilterCategory: integer): integer;
  var
    RowPos, MaxRefreshedRowPos, SlotPos, MaxSlotPos, SavedBefore,
      BatchLimit, RunRowPos, RunSkippedCount: integer;
    HasPictures, IsPatientBatch: boolean;
    RunSeen: TIntegerDynArray;
    RunLinks: TStringArray;

    // Remembers the state before the first of the failures in a row.
    procedure StartFailureRun();
    begin
      RunRowPos := RowPos;
      RunSkippedCount := FSkippedCount;
      RunSeen := Copy(Seen);
      RunLinks := nil;
    end;

    // Back to the first failed row of this page, to ask for these pictures again.
    procedure RewindFailureRun();
    var
      Link: string;
    begin
      for Link in RunLinks do Taken.Delete(Taken.IndexOf(Link));
      Seen := Copy(RunSeen);
      FSkippedCount := RunSkippedCount;
      SetResultValue('pictures_skipped', TJSONIntegerNumber.Create(FSkippedCount));
      RowPos := RunRowPos;
      FFailedInARow := 0;
      FIsOutageSuspected := true;
    end;

  begin
    SavedBefore := FSavedCount;
    RowPos := 0;
    StartFailureRun();
    MaxRefreshedRowPos := -1;
    while RowPos < Rows.Count do
    begin
      CheckCancelled();
      if GetTickCount64() - PageTick > csPictureLinkLifeMs then
      begin
        FetchPage(IsFilter);
        MaxRefreshedRowPos := Max(MaxRefreshedRowPos, RowPos);
        if RowPos >= Rows.Count then break;
      end;
      FBatchCount := 0;
      HasPictures := false;
      BatchLimit := Min(FPictureWorkerCount, Rows.Count - RowPos);
      while FBatchCount < BatchLimit do
      begin
        if not PlanRow(FBatch[FBatchCount],
          Member(Rows.Items[RowPos + FBatchCount], 'row'), FilterCategory) then break;
        if FBatch[FBatchCount].Action = hraFetch then HasPictures := true;
        Inc(FBatchCount);
      end;
      MaxSlotPos := FBatchCount - 1;
      try
        IsPatientBatch := FIsOutageSuspected;
        if HasPictures then FetchBatch();
        // One picture that arrived ends the outage for the whole batch.
        for SlotPos := 0 to MaxSlotPos do
          if (FBatch[SlotPos].Action = hraFetch) and
            (FBatch[SlotPos].Status = 200) then FIsOutageSuspected := false;
        for SlotPos := 0 to MaxSlotPos do
        begin
          CheckCancelled();
          // Keep earlier rows. All remaining rows of this batch share one
          // refresh, even if several signatures failed together.
          if (FBatch[SlotPos].Action = hraFetch) and
            (FBatch[SlotPos].Status = 403) and (RowPos > MaxRefreshedRowPos) then
          begin
            FetchPage(IsFilter);
            MaxRefreshedRowPos := RowPos + MaxSlotPos - SlotPos;
            break;
          end;
          if (FBatch[SlotPos].Action = hraFetch) and
            (FBatch[SlotPos].Status <> 200) then
          begin
            if FFailedInARow = 0 then StartFailureRun();
            if (FFailedInARow = csMaxFailedInARow - 1) and not IsPatientBatch and
              (FBatch[SlotPos].Status >= 500) and (FBatch[SlotPos].Status <= 599) then
            begin
              RewindFailureRun();
              break;
            end;
            Insert(FBatch[SlotPos].Link, RunLinks, Length(RunLinks));
          end;
          SaveRow(FBatch[SlotPos], SlotPos, IsFilter);
          Inc(RowPos);
        end;
      finally
        // Workers have joined. Also release rows skipped on cancellation, failure or refresh.
        for SlotPos := 0 to MaxSlotPos do
        begin
          FreeAndNil(FBatch[SlotPos].Picture);
          FBatch[SlotPos].Bytes := '';
        end;
        FReservedPixels := 0;
      end;
    end;
    Result := FSavedCount - SavedBefore;
  end;

  function PageRoute(const Kind: string; FilterCategory, RowOffset,
    Length: integer): string;
  begin
    if FilterCategory < 0 then
      Result := Kind + '?' + EncodedQuery(['dataset', 'config', 'split', 'offset',
        'length'], [FFacts.RepoId, FFacts.Config, FFacts.PartSplits[Part],
        IntToStr(RowOffset), IntToStr(Length)])
    else
      Result := Kind + '?' + EncodedQuery(['dataset', 'config', 'split', 'where',
        'offset', 'length'], [FFacts.RepoId, FFacts.Config,
        FFacts.PartSplits[Part], '"' + FColumn.Name + '"=' +
        IntToStr(FilterCategory), IntToStr(RowOffset), IntToStr(Length)]);
  end;

begin
  Wanted := FPlannedCounts[Part];
  Saved := FSavedCounts[Part];
  SetLength(Seen, Length(Wanted));
  PartPlanned := SumInt(Wanted);
  Page := nil;
  Taken := TStringList.Create;
  Taken.Sorted := true;
  try
    // 1. /rows in order: every row carries its class, so a few pages serve
    // all classes ("all" reads each row once). As many pages as the part's
    // pictures fill; it ends early when 2 pages in a row gave nothing (a
    // dataset ordered by class).
    SweepPages := (PartPlanned + csWebUIHubRowsPerPage - 1) div
      csWebUIHubRowsPerPage;
    Offset := 0;
    PageCount := 0;
    EmptyPages := 0;
    while (PageCount < SweepPages) and (EmptyPages < 2) do
    begin
      ShortCount := 0;
      for CategoryPos := 0 to High(Wanted) do
        if Saved[CategoryPos] < Wanted[CategoryPos] then Inc(ShortCount);
      if ShortCount = 0 then break;
      Route := PageRoute('rows', -1, Offset, csWebUIHubRowsPerPage);
      FetchPage(false);
      Inc(PageCount);
      RowCount := Rows.Count;
      if RowCount = 0 then break;
      if SavePage(false, -1) = 0 then Inc(EmptyPages) else EmptyPages := 0;
      Inc(Offset, RowCount);
      Total := CountOf(Page.Find('num_rows_total'));
      if (Total >= 0) and (Offset >= Total) then break;
    end;
    // 2. /filter for the classes still short, after the rows already seen
    // (the viewer keeps the split's order), for only what is still wanted.
    for CategoryPos := 0 to High(Wanted) do
    begin
      if (FColumn.Counts[Part] <> nil) and (Seen[CategoryPos] >=
        FColumn.Counts[Part][CategoryPos]) then continue;
      Offset := Seen[CategoryPos];
      while Saved[CategoryPos] < Wanted[CategoryPos] do
      begin
        Route := PageRoute('filter', CategoryPos, Offset, Min(
          csWebUIHubRowsPerPage, Wanted[CategoryPos] - Saved[CategoryPos] +
          csFilterMarginRows));
        FetchPage(true);
        RowCount := Rows.Count;
        if RowCount = 0 then break;
        SavePage(true, CategoryPos);
        Inc(Offset, RowCount);
        Total := CountOf(Page.Find('num_rows_total'));
        if (Total >= 0) and (Offset >= Total) then break;
      end;
    end;
  finally
    Page.Free;
    Taken.Free;
  end;
end;

function TWebUIHubDatasetDownloadJob.FinishDataset(): TWebUIDataset;
var
  Guid: TGUID;
  Missing, Incomplete: TJSONArray;
  CategoryPos, KeptPos, LeftOutPos, KeptCount, PlannedCount,
    IncompleteCount: integer;
begin
  CreateGUID(Guid);
  FIsFinishCalled := true;
  try
    Result := FStore.Finish(FDatasetId, int64(Guid.D1 and $7FFFFFFF));
  except
    on EWebUIDatasetRefused do
    begin
      FIsFinishRefused := true;
      raise;
    end;
  end;
  if Result.State <> wdsReady then
    raise Exception.Create('The pictures were saved, but the dataset could' +
      ' not be finished, so nothing was kept. Free some disk space, then' +
      ' download it again.');
  FIsKept := true;
  Missing := TJSONArray.Create;
  for LeftOutPos := 0 to Min(High(Result.LeftOut), csMaxListedCategories - 1) do
    Missing.Add(TJSONObject.Create(['name', Result.LeftOut[LeftOutPos].Name,
      'pictures', Result.LeftOut[LeftOutPos].PictureCount]));
  // The store keeps the order of the categories, so one pass pairs them.
  Incomplete := TJSONArray.Create;
  IncompleteCount := 0;
  FKeptCount := 0;
  KeptPos := 0;
  for CategoryPos := 0 to High(FColumn.CategoryNames) do
  begin
    if KeptPos > High(Result.Categories) then break;
    if Result.Categories[KeptPos].Name <> FColumn.CategoryNames[CategoryPos] then
      continue;
    KeptCount := Result.Categories[KeptPos].PictureCounts[wdpTraining] +
      Result.Categories[KeptPos].PictureCounts[wdpHeldOut];
    PlannedCount := FPlannedCounts[wdpTraining][CategoryPos] +
      FPlannedCounts[wdpHeldOut][CategoryPos];
    Inc(FKeptCount, KeptCount);
    Inc(KeptPos);
    if KeptCount >= PlannedCount then continue;
    Inc(IncompleteCount);
    if IncompleteCount <= csMaxListedCategories then
      Incomplete.Add(TJSONObject.Create(['name',
        FColumn.CategoryNames[CategoryPos], 'kept', KeptCount, 'planned',
        PlannedCount]));
  end;
  SetResultValue('pictures_kept', TJSONIntegerNumber.Create(FKeptCount));
  SetResultValue('missing_classes', Missing);
  SetResultValue('missing_class_count', TJSONIntegerNumber.Create(
    Length(Result.LeftOut)));
  SetResultValue('incomplete_classes', Incomplete);
  SetResultValue('incomplete_class_count', TJSONIntegerNumber.Create(
    IncompleteCount));
  SetResultValue('held_out_complete', TJSONBoolean.Create(
    SumInt(FSavedCounts[wdpHeldOut]) >= SumInt(FPlannedCounts[wdpHeldOut])));
  SetResultValue('kept', TJSONBoolean.Create(true));
end;

function TWebUIHubDatasetDownloadJob.KeepSavedPictures(): string;
begin
  Result := '';
  if (FSavedCount = 0) or FIsFinishCalled then exit;
  // At the program's end nobody waits for Finish: the pictures go.
  if FIsStopping() then Exit('the pictures saved so far were deleted.');
  // A Stop from here on must not turn a failure into a cancellation.
  EndCancel();
  ReportDetail('Keeping the pictures saved so far');
  try
    FinishDataset();
    Result := Format('kept %s of %s pictures.', [GroupedNumber(FKeptCount),
      GroupedNumber(FPlannedCount)]);
  except
    on E: Exception do
      if (E is EWebUIDatasetRefused) and
        (EWebUIDatasetRefused(E).Code = 'too_few_categories') then
      begin
        if FSavedCount = 1 then Result := 'the 1 picture saved so far was'
        else Result := Format('the %s pictures saved so far were',
          [GroupedNumber(FSavedCount)]);
        Result := Result + Format(' deleted: a dataset needs %d classes with 2' +
          ' or more pictures.', [csWebUIMinDatasetCategories]);
      end
      else if (E is EWebUIDatasetRefused) and
        (EWebUIDatasetRefused(E).Code = 'dataset_not_receiving') then
        Result := 'another request finished the dataset with the pictures' +
          ' saved so far.'
      else Result := 'the pictures saved so far could not be kept.';
  end;
end;

procedure TWebUIHubDatasetDownloadJob.Execute();
var
  Details: TJSONObject;
  Dataset: TWebUIDataset;
  IsStopped: boolean;
  StartTick: QWord;
  Summary, KeptText: string;

  function CapJSON(Cap: integer): TJSONData;
  begin
    if Cap < 0 then Result := TJSONString.Create('all')
    else Result := TJSONIntegerNumber.Create(Cap);
  end;

  // Seconds per item, for the page's time estimate; null without items.
  function SecondsEach(Ms: QWord; Count: integer): TJSONData;
  begin
    if Count = 0 then Result := TJSONNull.Create
    else Result := TJSONFloatNumber.Create(RoundTo(Ms / 1000 / Count, -3));
  end;

begin
  StartTick := GetTickCount64();
  FDatasetId := '';
  FClient := TWebUIHubDatasetClient.Create(FTestEndpoint, FFacts.RepoId, Self,
    2 * FPlannedCount + csDownloadExtraRequests, int64(FPlannedCount) * 1024 *
    1024 + csDownloadExtraBytes, FPictureWorkerCount);
  FClient.Revision := FFacts.Revision;
  try
    try
      ReportProgress(0, 0, FPlannedCount, 'Making the dataset');
      Details := TJSONObject.Create(['config', FFacts.Config, 'column',
        FColumn.Name, 'revision', FFacts.Revision]);
      try
        Details.Add('training_split', FFacts.PartSplits[wdpTraining]);
        if FFacts.PartSplits[wdpHeldOut] = '' then
        begin
          Details.Add('held_out_split', TJSONNull.Create);
          Details.Add('held_out_per_category', TJSONNull.Create);
        end
        else
        begin
          Details.Add('held_out_split', FFacts.PartSplits[wdpHeldOut]);
          Details.Add('held_out_per_category', CapJSON(FCaps[wdpHeldOut]));
        end;
        Details.Add('training_per_category', CapJSON(FCaps[wdpTraining]));
        if FFacts.LicenceTag = '' then Details.Add('licence', TJSONNull.Create)
        else Details.Add('licence', FFacts.LicenceTag);
        Dataset := FStore.CreateDataset(FName, FColumn.CategoryNames,
          csWebUIDatasetSourceHuggingFace, FFacts.RepoId, Details.AsJSON);
      finally
        Details.Free;
      end;
      FDatasetId := Dataset.Id;
      SetResultValue('dataset', TJSONObject.Create(['id', Dataset.Id, 'name',
        Dataset.Name]));
      FetchPictures();
      CheckCancelled();
      if FSavedCount = 0 then
        Refuse(422, 'no_pictures', Format('This program found no picture in %s' +
          ' that it could save. Choose another config or dataset.',
          [FFacts.RepoId]));
      EndCancel();
      ReportProgress(1, FSavedCount, FPlannedCount, 'Finishing the dataset');
      Dataset := FinishDataset();
      Summary := Format('Saved %s pictures in %d classes from %s.',
        [GroupedNumber(FSavedCount), Length(Dataset.Categories), FFacts.RepoId]);
      if FSkippedCount = 1 then
        Summary := Summary + ' This program skipped 1 picture that was' +
          ' missing, too large or unreadable, or had no class.'
      else if FSkippedCount > 1 then
        Summary := Summary + Format(' This program skipped %s pictures that' +
          ' were missing, too large or unreadable, or had no class.',
          [GroupedNumber(FSkippedCount)]);
      if Length(Dataset.LeftOut) > 0 then
        Summary := Summary + Format(' %d classes had too few pictures and were' +
          ' left out.', [Length(Dataset.LeftOut)]);
      SetResultValue('summary', TJSONString.Create(Summary));
    except
      on E: Exception do
      begin
        IsStopped := (E is EWebUIJobCancelled) or CancelRequested;
        KeptText := KeepSavedPictures();
        SetResultValue('stopped', TJSONBoolean.Create(IsStopped));
        if IsStopped then
        begin
          if KeptText = '' then KeptText := 'no picture had been saved yet.';
          SetResultValue('summary', TJSONString.Create('Stopped; ' + KeptText));
          raise EWebUIJobCancelled.Create('cancelled');
        end;
        // The refusal's code tells the page what to offer (dataset_changed:
        // look it up again).
        if E is EWebUIDatasetRefused then
          SetResultValue('error_code', TJSONString.Create(
            EWebUIDatasetRefused(E).Code));
        if KeptText <> '' then
          KeptText := ' ' + UpCase(KeptText[1]) + Copy(KeptText, 2, MaxInt);
        SetResultValue('summary', TJSONString.Create(E.Message + KeptText));
        raise Exception.Create(E.Message);
      end;
    end;
  finally
    SetResultValue('seconds', TJSONFloatNumber.Create(RoundTo((GetTickCount64() -
      StartTick) / 1000, -1)));
    SetResultValue('requests', TJSONIntegerNumber.Create(FClient.RequestCount));
    SetResultValue('retries', TJSONIntegerNumber.Create(FClient.RetryCount));
    SetResultValue('seconds_waited', TJSONFloatNumber.Create(RoundTo(
      FClient.WaitedMs / 1000, -1)));
    SetResultValue('rows_pages', TJSONIntegerNumber.Create(FRowsPageCount));
    SetResultValue('filter_pages', TJSONIntegerNumber.Create(FFilterPageCount));
    SetResultValue('pictures_fetched', TJSONIntegerNumber.Create(
      FPictureFetchCount));
    SetResultValue('seconds_per_rows_page', SecondsEach(FRowsPageMs,
      FRowsPageCount));
    SetResultValue('seconds_per_filter_page', SecondsEach(FFilterPageMs,
      FFilterPageCount));
    SetResultValue('seconds_per_picture', SecondsEach(FPictureMs,
      FPictureFetchCount));
    FreeAndNil(FClient);
    // Not kept: deleted; but a dataset another request finished meanwhile is
    // not this download's to delete.
    if not FIsKept and (FDatasetId <> '') then
      try
        FStore.Delete(FDatasetId, not FIsFinishCalled or FIsFinishRefused);
      except
        on E: EWebUIDatasetRefused do ;
      end;
  end;
end;

{ TWebUIHubDatasetsFeature }

constructor TWebUIHubDatasetsFeature.Create(AStore: TWebUIDatasetStore;
  const ATestEndpoint: string);
begin
  inherited Create;
  FStore := AStore;
  FTestEndpoint := ATestEndpoint;
  FLookUpSlots := TWebUIBodySlots.Create(csWebUIMaxHubLookUps);
end;

destructor TWebUIHubDatasetsFeature.Destroy;
begin
  FLookUpSlots.Free;
  inherited Destroy;
end;

procedure TWebUIHubDatasetsFeature.RegisterRoutes();
begin
  Handler.AddRoute('POST', csWebUIHubLookUpPath, @HandleLookUp);
  Handler.AddRoute('POST', csWebUIHubDownloadPath, @HandleDownload);
end;

function TWebUIHubDatasetsFeature.LookUpOrSendError(const Text,
  ConfigText: string; AResponse: TFPHTTPConnectionResponse;
  out Facts: TWebUIHubDatasetFacts): boolean;
begin
  Facts := Default(TWebUIHubDatasetFacts);
  if not FLookUpSlots.TryEnter() then
  begin
    SendError(AResponse, 429, Format('%d Hugging Face look-ups are running' +
      ' already. Wait until one has finished, then try again.',
      [csWebUIMaxHubLookUps]), 'hub_busy');
    Exit(false);
  end;
  try
    try
      Facts := LookUpHubDataset(Text, ConfigText, FTestEndpoint);
      Result := true;
    except
      on E: EWebUIDatasetRefused do
      begin
        SendError(AResponse, E.Status, E.Message, E.Code);
        Result := false;
      end;
    end;
  finally
    FLookUpSlots.Leave;
  end;
end;

// The text of the string field Name ('' when absent or null); false after a
// 400 when it is of another type.
function ReadTextField(RequestObject: TJSONObject; const Name: string;
  AResponse: TFPHTTPConnectionResponse; out Text: string): boolean;
var
  Node: TJSONData;
begin
  Text := '';
  Node := FindRequestValue(RequestObject, Name);
  Result := (Node = nil) or (Node is TJSONString);
  if not Result then
    SendError(AResponse, 400, Format('"%s" must be a text. Fix the request.',
      [Name]), 'invalid_field')
  else if Node <> nil then Text := Node.AsString;
end;

procedure TWebUIHubDatasetsFeature.HandleLookUp(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject: TJSONObject;
  DatasetText, ConfigText, FieldName: string;
  Facts: TWebUIHubDatasetFacts;
begin
  if PathRest <> '' then
  begin
    SendError(AResponse, 404, 'No such address: ' + ARequest.Method + ' ' +
      RequestPath(ARequest) + '.');
    exit;
  end;
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    FieldName := FirstUnknownField(RequestObject, csLookUpFields);
    if FieldName <> '' then
    begin
      SendError(AResponse, 400, Format('"%s" is not a field of this request.' +
        ' Leave it out.', [FieldName]), 'unknown_field');
      exit;
    end;
    if not ReadTextField(RequestObject, 'dataset', AResponse, DatasetText) or
      not ReadTextField(RequestObject, 'config', AResponse, ConfigText) then exit;
  finally
    RequestObject.Free;
  end;
  if not LookUpOrSendError(DatasetText, ConfigText, AResponse, Facts) then exit;
  SendJSONWithTime(AResponse, 200, 'dataset', HubDatasetFactsJSON(Facts));
end;

procedure TWebUIHubDatasetsFeature.HandleDownload(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject: TJSONObject;
  Node: TJSONData;
  DatasetText, ConfigText, ColumnText, RevisionText, Name, FieldName,
    ListText: string;
  Facts: TWebUIHubDatasetFacts;
  Caps: array[TWebUIDatasetPart] of integer;
  IsCapGiven: array[TWebUIDatasetPart] of boolean;
  Part: TWebUIDatasetPart;
  ColumnPos, PlannedCount, PartCount, PictureWorkerCount, JobId: integer;
  Snapshot: TJSONObject;
begin
  if PathRest <> '' then
  begin
    SendError(AResponse, 404, 'No such address: ' + ARequest.Method + ' ' +
      RequestPath(ARequest) + '.');
    exit;
  end;
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    FieldName := FirstUnknownField(RequestObject, csDownloadFields);
    if FieldName <> '' then
    begin
      SendError(AResponse, 400, Format('"%s" is not a field of this request.' +
        ' Leave it out.', [FieldName]), 'unknown_field');
      exit;
    end;
    if not ReadTextField(RequestObject, 'dataset', AResponse, DatasetText) or
      not ReadTextField(RequestObject, 'config', AResponse, ConfigText) or
      not ReadTextField(RequestObject, 'column', AResponse, ColumnText) or
      not ReadTextField(RequestObject, 'revision', AResponse, RevisionText) or
      not ReadTextField(RequestObject, 'name', AResponse, Name) then exit;
    for Part := Low(Part) to High(Part) do
    begin
      Node := FindRequestValue(RequestObject, csPartFields[Part]);
      IsCapGiven[Part] := Node <> nil;
      if Part = wdpTraining then Caps[Part] := csWebUIHubDefaultTrainingPerCategory
      else Caps[Part] := csWebUIHubDefaultHeldOutPerCategory;
      if Node = nil then continue;
      if (Node is TJSONString) and (Node.AsString = 'all') then Caps[Part] := -1
      else if ((Node is TJSONIntegerNumber) or (Node is TJSONInt64Number)) and
        (Node.AsInt64 >= 1) and (Node.AsInt64 <= csWebUIMaxDatasetPictures) then
        Caps[Part] := Node.AsInteger
      else
      begin
        SendError(AResponse, 400, Format('"%s" must be "all" or a whole number' +
          ' from 1 to %s. Choose how many pictures of each class to take.',
          [csPartFields[Part], GroupedNumber(csWebUIMaxDatasetPictures)]),
          'per_category_invalid');
        exit;
      end;
    end;
  finally
    RequestObject.Free;
  end;
  Name := Trim(Name);
  if (Name <> '') and (DatasetNameProblem(Name) <> '') then
  begin
    SendError(AResponse, 400, DatasetNameProblem(Name), 'dataset_name_invalid');
    exit;
  end;
  // Never the page's word: the dataset is looked up again here.
  if not LookUpOrSendError(DatasetText, ConfigText, AResponse, Facts) then exit;
  if Facts.Config = '' then
  begin
    ListText := '';
    for ColumnPos := 0 to Min(9, High(Facts.Configs)) do
      ListText := ListText + ', ' + Facts.Configs[ColumnPos];
    SendError(AResponse, 400, Format('%s has several configs (%s); choose one,' +
      ' then download again.', [Facts.RepoId, Copy(ListText, 3, MaxInt)]),
      'config_missing');
    exit;
  end;
  if (RevisionText <> '') and (RevisionText <> Facts.Revision) then
  begin
    SendError(AResponse, 409, Format('%s changed on Hugging Face since the' +
      ' look-up; look it up again.', [Facts.RepoId]), 'dataset_changed');
    exit;
  end;
  ColumnPos := -1;
  if (ColumnText = '') and (Length(Facts.Columns) = 1) then ColumnPos := 0;
  for PartCount := 0 to High(Facts.Columns) do
    if (ColumnText <> '') and (Facts.Columns[PartCount].Name = ColumnText) then
      ColumnPos := PartCount;
  if ColumnPos < 0 then
  begin
    ListText := '';
    for PartCount := 0 to High(Facts.Columns) do
      ListText := ListText + ', ' + Facts.Columns[PartCount].Name;
    if ColumnText = '' then
      SendError(AResponse, 400, Format('%s has several class columns (%s);' +
        ' choose one, then download again.', [Facts.RepoId, Copy(ListText, 3,
        MaxInt)]), 'column_missing')
    else
      SendError(AResponse, 400, Format('"%s" is not a class column of %s.' +
        ' Choose one of: %s.', [QuotedHubText(ColumnText), Facts.RepoId,
        Copy(ListText, 3, MaxInt)]), 'column_unknown');
    exit;
  end;
  if (Facts.PartSplits[wdpHeldOut] = '') and IsCapGiven[wdpHeldOut] then
  begin
    SendError(AResponse, 400, Format('%s has no test part, so this program' +
      ' holds out some of the training pictures itself. Leave out' +
      ' "held_out_per_category".', [Facts.RepoId]), 'per_category_invalid');
    exit;
  end;
  PlannedCount := 0;
  for Part := Low(Part) to High(Part) do
  begin
    if Facts.PartSplits[Part] = '' then continue;
    PartCount := PartPictureCount(Facts.Columns[ColumnPos], Part, Caps[Part]);
    if PartCount < 0 then
    begin
      SendError(AResponse, 400, Format('Hugging Face gives no picture counts for' +
        ' %s, so "all" cannot be checked against the limit of %s pictures.' +
        ' Choose a number of pictures per class.', [Facts.RepoId,
        GroupedNumber(csWebUIMaxDatasetPictures)]), 'counts_unknown');
      exit;
    end;
    Inc(PlannedCount, PartCount);
  end;
  if PlannedCount > csWebUIMaxDatasetPictures then
  begin
    SendError(AResponse, 400, Format('This choice makes %s pictures; a dataset' +
      ' holds at most %s. Choose fewer pictures per class.',
      [GroupedNumber(PlannedCount), GroupedNumber(csWebUIMaxDatasetPictures)]),
      'too_many_pictures');
    exit;
  end;
  if PlannedCount = 0 then
  begin
    SendError(AResponse, 422, Format('Hugging Face counts no pictures in %s' +
      ' (config %s). Choose another config or dataset.', [Facts.RepoId,
      Facts.Config]), 'no_pictures');
    exit;
  end;
  if Name = '' then Name := SuggestedDatasetName(Facts.RepoId);
  Name := Trim(Name);
  if DatasetNameProblem(Name) <> '' then
  begin
    SendError(AResponse, 400, DatasetNameProblem(Name), 'dataset_name_invalid');
    exit;
  end;
  PictureWorkerCount := NeuralDefaultThreadCount;
  if (FTestEndpoint <> '') and (TestPictureWorkers > 0) then
    PictureWorkerCount := TestPictureWorkers;
  JobId := Handler.JobSystem.Submit(TWebUIHubDatasetDownloadJob.Create(FStore,
    Facts, ColumnPos, Caps[wdpTraining], Caps[wdpHeldOut], PlannedCount,
    PictureWorkerCount, Name, FTestEndpoint, @IsStopping));
  Snapshot := Handler.JobSystem.Jobs.SnapshotJSON(JobId);
  if Snapshot = nil then
    SendJSONWithTime(AResponse, 200, 'job', TJSONNull.Create())
  else SendJSONWithTime(AResponse, 200, 'job', Snapshot);
end;

end.
