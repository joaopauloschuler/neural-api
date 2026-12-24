unit TestNeuralHFHub;
// Tests for the opt-in HuggingFace Hub download helper (neuralhfhub.pas).
//
// Everything except TestLiveFetchSmallRepo runs OFFLINE: URL building,
// cache-path layout, cache-dir override, index-json shard parsing and the
// skip-if-present cache-hit path (a planted file must be returned without
// any network activity).
//
// The THubFetcher tests (progress, cancel, file list, HEAD size, 404) talk
// to a loopback TFPHTTPServer on 127.0.0.1 started inside the test; the
// token tests start a second one, on another port, as another origin.
//
// TestLiveFetchSmallRepo actually downloads prajjwal1/bert-tiny's
// config.json (~285 bytes) from huggingface.co into a temp cache. It is
// gated behind the NEURAL_HUB_LIVE_TEST=1 environment variable so the
// suite still passes on offline machines; set the variable to exercise the
// real network path.
//
// This unit is coded by Claude (AI).
{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpcunit, testregistry, fphttpserver, neuralhfhub;

type
  // TFPHTTPServer keeps Address protected; republished to bind 127.0.0.1.
  THubTestHTTPServer = class(TFPHTTPServer)
  public
    property Address;
  end;

  // Loopback Hub stand-in on its own thread: serves fixed files of the repo
  // test-user/test-repo at /{repo}/resolve/main/{file}, logs GET paths, and
  // calls CancelFetcherOnGet.Cancel (from this server thread) before a body.
  THubTestServerThread = class(TThread)
  private
    FServer: THubTestHTTPServer;
    FIsListening: boolean;
    FIsStopRequested: boolean;
    FStartError: string;
    procedure ServerIdle(Sender: TObject);
    procedure ServerRequest(Sender: TObject;
      var ARequest: TFPHTTPConnectionRequest;
      var AResponse: TFPHTTPConnectionResponse);
  protected
    procedure Execute; override;
  public
    ServedGetPaths: TStringList;
    // "METHOD path [Authorization]" of every request, in order.
    RequestLog: TStringList;
    // path=Location: a 302 for a GET or HEAD of path. Set before any request.
    RedirectLocations: TStringList;
    CancelFetcherOnGet: THubFetcher;
    constructor Create(APort: word);
    destructor Destroy; override;
  end;

  TTestNeuralHFHub = class(TTestCase)
  private
    FTempDir: string;
    FServerThread: THubTestServerThread;
    FOtherServerThread: THubTestServerThread;
    FEndpoint: string;
    FOtherEndpoint: string;
    FProgressLog: array of THubFetchProgress;
    FCancelAtBodyStart: boolean;
    FCancelAtFileIndex: integer;
    FRaiseAtBodyStart: boolean;
    function SnapshotHasNoFiles: boolean;
    function MakeTempCacheDir: string;
    procedure RemoveTree(const Dir: string);
    function StartServerThread: THubTestServerThread;
    procedure StartTestServer;
    function CreateTestFetcher: THubFetcher;
    function CreateTokenFetcher: THubFetcher;
    procedure CheckTokenFetch(const Locations, OtherLocations,
      ExpectedLog, ExpectedOtherLog: array of string);
    procedure LogProgress(Sender: TObject; const Progress: THubFetchProgress;
      var Cancel: boolean);
  protected
    procedure TearDown; override;
  published
    procedure TestResolveURL;
    procedure TestResolveURLRejectsTraversal;
    procedure TestLocalPathLayoutAndCacheOverride;
    procedure TestShardListFromIndexJson;
    procedure TestShardListRejectsMalformedIndex;
    procedure TestCacheHitSkipsDownload;
    procedure TestLiveFetchSmallRepo;
    procedure TestFetcherProgressReportsTotals;
    procedure TestFetcherCancelLeavesNoFile;
    procedure TestFetcherFileListSkipsCachedFiles;
    procedure TestFetcherRemoteFileSize;
    procedure TestFetcherTry404LeavesNoFile;
    procedure TestFetcherTruncatedBodyLeavesNoFile;
    procedure TestFetcherCancelInFileList;
    procedure TestFetcherCancelMethodFromServerThread;
    procedure TestFetcherHandlerExceptionPassesThrough;
    procedure TestFetcherRemoteFileSizeRedirects;
    procedure TestFetcherFetchModel;
    procedure TestIndexShardPathsKeepTheFolder;
    procedure TestFetcherFetchWeightsShardedSubfolder;
    procedure TestFetcherFetchURL;
    procedure TestFetchURLFollowsRelativeRedirect;
    procedure TestErrorStatusAndBadIndex;
    procedure TestResolveSameOrigin;
    procedure TestTokenKeptOnSameOriginRedirect;
    procedure TestTokenDroppedOnOtherPort;
    procedure TestTokenStaysDroppedOnReturn;
    procedure TestTokenDroppedOnSchemeRelativeRedirect;
    procedure TestHeadSendsNothingToOtherOrigin;
  end;

implementation

const
  TestRepoId = 'test-user/test-repo';
  TestRepoPrefix = '/test-user/test-repo/resolve/main/';
  TestWeightsBytes = 262144;
  TestUnetIndexName = 'unet/diffusion_pytorch_model.safetensors.index.json';
  // Served outside the repo prefix, for THubFetcher.FetchURL.
  TestExternalPath = '/external/data/dictionary.json';
  TestExternalBody = '{"word": "reading"}';
  TestExternalMovedPath = '/external/moved/dictionary.json';
  TestToken = 'hf_test';
  TestTokenHeader = ' [Bearer hf_test]';
  TestNoTokenHeader = ' []';
  TestConfigPath = TestRepoPrefix + 'config.json';
  TestTargetPath = TestRepoPrefix + 'unet/config.json';

// Body the loopback server serves for a file name; '' means 404.
function TestFileBody(const FileName: string): string;
var
  BytePos: integer;
begin
  Result := '';
  if FileName = 'config.json' then Result := '{"served": "root"}'
  else if FileName = 'short.bin' then Result := StringOfChar('s', 1000)
  else if FileName = 'unet/config.json' then Result := '{"served": "unet"}'
  else if FileName = 'model.safetensors' then Result := 'safetensors bytes'
  else if FileName = TestUnetIndexName then
    Result := '{"weight_map": {"a": "diffusion_pytorch_model-00001-of-00002' +
      '.safetensors", "b": "diffusion_pytorch_model-00002-of-00002' +
      '.safetensors"}}'
  else if (FileName = 'unet/diffusion_pytorch_model-00001-of-00002.safetensors')
    or (FileName = 'unet/diffusion_pytorch_model-00002-of-00002.safetensors') then
    Result := 'shard of ' + FileName
  else if FileName = 'weights.bin' then
  begin
    SetLength(Result, TestWeightsBytes);
    for BytePos := 1 to TestWeightsBytes do
      Result[BytePos] := Chr(Ord('a') + BytePos mod 26);
  end;
end;

function ReadWholeFile(const FileName: string): string;
var
  Stream: TFileStream;
begin
  Stream := TFileStream.Create(FileName, fmOpenRead or fmShareDenyNone);
  try
    SetLength(Result, Stream.Size);
    if Stream.Size > 0 then Stream.ReadBuffer(Result[1], Stream.Size);
  finally
    Stream.Free;
  end;
end;

constructor THubTestServerThread.Create(APort: word);
begin
  ServedGetPaths := TStringList.Create;
  RequestLog := TStringList.Create;
  RedirectLocations := TStringList.Create;
  FServer := THubTestHTTPServer.Create(nil);
  FServer.Address := '127.0.0.1';
  FServer.Port := APort;
  FServer.Threaded := False;
  FServer.AcceptIdleTimeout := 20;
  FServer.OnAcceptIdle := @ServerIdle;
  FServer.OnRequest := @ServerRequest;
  inherited Create(False);
end;

destructor THubTestServerThread.Destroy;
begin
  FIsStopRequested := True;
  WaitFor;
  FServer.Free;
  ServedGetPaths.Free;
  RequestLog.Free;
  RedirectLocations.Free;
  inherited Destroy;
end;

procedure THubTestServerThread.Execute;
begin
  try
    FServer.Active := True; // blocks until ServerIdle stops it
  except
    on E: Exception do FStartError := E.Message;
  end;
end;

procedure THubTestServerThread.ServerIdle(Sender: TObject);
begin
  FIsListening := True;
  if FIsStopRequested then FServer.Active := False;
end;

procedure THubTestServerThread.ServerRequest(Sender: TObject;
  var ARequest: TFPHTTPConnectionRequest;
  var AResponse: TFPHTTPConnectionResponse);
var
  FileName, Body: string;
begin
  FileName := ARequest.URI;
  RequestLog.Add(ARequest.Method + ' ' + FileName + ' [' +
    ARequest.Authorization + ']');
  if RedirectLocations.IndexOfName(FileName) >= 0 then
  begin
    AResponse.Code := 302;
    AResponse.CodeText := 'Found';
    AResponse.Location := RedirectLocations.Values[FileName];
    AResponse.ContentLength := 0;
    AResponse.SendHeaders;
    Exit;
  end;
  if (FileName = TestExternalMovedPath) and (ARequest.Method = 'GET') then
  begin
    // The dataset form of huggingface.co: 307 with a relative Location.
    ServedGetPaths.Add(FileName);
    AResponse.Code := 307;
    AResponse.CodeText := 'Temporary Redirect';
    AResponse.Location := TestExternalPath;
    AResponse.Content := '';
    Exit;
  end;
  if (FileName = TestExternalPath) and (ARequest.Method = 'GET') then
  begin
    ServedGetPaths.Add(FileName);
    AResponse.Code := 200;
    AResponse.FreeContentStream := True;
    AResponse.ContentStream := TStringStream.Create(TestExternalBody);
    Exit;
  end;
  if Pos(TestRepoPrefix, FileName) = 1 then
    Delete(FileName, 1, Length(TestRepoPrefix))
  else
    FileName := '';
  if (ARequest.Method = 'HEAD') and ((FileName = 'lfs.bin') or
    (FileName = 'cdn.bin') or (FileName = 'moved.bin')) then
  begin
    // lfs.bin: Hub-style LFS 302 to another host; cdn.bin: the same without
    // X-Linked-Size; moved.bin: relative redirect to weights.bin.
    AResponse.Code := 302;
    AResponse.CodeText := 'Found';
    if FileName = 'moved.bin' then
      AResponse.Location := TestRepoPrefix + 'weights.bin'
    else
      AResponse.Location := 'http://cdn.invalid/' + FileName;
    if FileName = 'lfs.bin' then
      AResponse.SetCustomHeader('X-Linked-Size', '12345');
    AResponse.ContentLength := 17; // redirect body length: never returned
    AResponse.SendHeaders;
    Exit;
  end;
  Body := TestFileBody(FileName);
  if Body = '' then
  begin
    AResponse.Code := 404;
    AResponse.CodeText := 'Not Found';
    AResponse.Content := 'not found';
    Exit;
  end;
  AResponse.Code := 200;
  if ARequest.Method = 'HEAD' then
  begin
    AResponse.ContentLength := Length(Body);
    AResponse.SendHeaders;
    Exit;
  end;
  ServedGetPaths.Add(FileName);
  if Assigned(CancelFetcherOnGet) then CancelFetcherOnGet.Cancel;
  AResponse.FreeContentStream := True;
  AResponse.ContentStream := TStringStream.Create(Body);
  if FileName = 'short.bin' then
    AResponse.ContentLength := Length(Body) + 1000; // body ends early
end;

function TTestNeuralHFHub.MakeTempCacheDir: string;
begin
  Result := IncludeTrailingPathDelimiter(GetTempDir) + 'neuralhfhub_test_' +
    IntToStr(GetProcessID) + '_' + IntToStr(Random(1000000));
  if not ForceDirectories(Result) then
    Fail('Cannot create temp dir ' + Result);
  FTempDir := Result;
end;

procedure TTestNeuralHFHub.RemoveTree(const Dir: string);
var
  Rec: TSearchRec;
begin
  if (Dir = '') or not DirectoryExists(Dir) then Exit;
  if FindFirst(IncludeTrailingPathDelimiter(Dir) + '*', faAnyFile, Rec) = 0
  then
  begin
    repeat
      if (Rec.Name = '.') or (Rec.Name = '..') then Continue;
      if (Rec.Attr and faDirectory) <> 0 then
        RemoveTree(IncludeTrailingPathDelimiter(Dir) + Rec.Name)
      else
        DeleteFile(IncludeTrailingPathDelimiter(Dir) + Rec.Name);
    until FindNext(Rec) <> 0;
    FindClose(Rec);
  end;
  RemoveDir(Dir);
end;

function TTestNeuralHFHub.StartServerThread: THubTestServerThread;
var
  Attempt, WaitStep: integer;
begin
  for Attempt := 1 to 10 do
  begin
    Result := THubTestServerThread.Create(20000 + Random(30000));
    WaitStep := 0;
    while (not Result.FIsListening) and (not Result.Finished)
      and (WaitStep < 500) do
    begin
      Sleep(10);
      Inc(WaitStep);
    end;
    if Result.FIsListening then Exit;
    FreeAndNil(Result);
  end;
  Fail('cannot start the loopback HTTP server');
end;

procedure TTestNeuralHFHub.StartTestServer;
begin
  FServerThread := StartServerThread;
  FEndpoint := 'http://127.0.0.1:' + IntToStr(FServerThread.FServer.Port);
end;

function TTestNeuralHFHub.CreateTestFetcher: THubFetcher;
begin
  HubSetCacheDir(MakeTempCacheDir);
  StartTestServer;
  SetLength(FProgressLog, 0);
  FCancelAtBodyStart := False;
  FCancelAtFileIndex := -1;
  FRaiseAtBodyStart := False;
  Result := THubFetcher.Create;
  Result.Endpoint := FEndpoint;
  Result.OnProgress := @LogProgress;
end;

// CreateTestFetcher with TestToken, and the second server on another port.
function TTestNeuralHFHub.CreateTokenFetcher: THubFetcher;
begin
  Result := CreateTestFetcher;
  Result.Token := TestToken;
  FOtherServerThread := StartServerThread;
  FOtherEndpoint := 'http://127.0.0.1:' +
    IntToStr(FOtherServerThread.FServer.Port);
end;

procedure TTestNeuralHFHub.LogProgress(Sender: TObject;
  const Progress: THubFetchProgress; var Cancel: boolean);
begin
  SetLength(FProgressLog, Length(FProgressLog) + 1);
  FProgressLog[High(FProgressLog)] := Progress;
  if FCancelAtBodyStart and (Progress.FileBytesTotal > 0) then
    Cancel := True;
  if Progress.FileIndex = FCancelAtFileIndex then
    Cancel := True;
  if FRaiseAtBodyStart and (Progress.FileBytesTotal > 0) then
    raise EConvertError.Create('handler stop');
end;

// True when the test repo's snapshot dir holds no file (no final, no .part).
function TTestNeuralHFHub.SnapshotHasNoFiles: boolean;
var
  Rec: TSearchRec;
begin
  Result := FindFirst(IncludeTrailingPathDelimiter(ExtractFileDir(
    HubLocalPath(TestRepoId, 'weights.bin'))) + '*',
    faAnyFile and not faDirectory, Rec) <> 0;
  FindClose(Rec);
end;

procedure TTestNeuralHFHub.TearDown;
begin
  FreeAndNil(FServerThread);
  FreeAndNil(FOtherServerThread);
  HubSetCacheDir(''); // restore the default for the next test
  RemoveTree(FTempDir);
  FTempDir := '';
  inherited TearDown;
end;

procedure TTestNeuralHFHub.TestResolveURL;
begin
  AssertEquals(
    'https://huggingface.co/prajjwal1/bert-tiny/resolve/main/config.json',
    HubResolveURL('prajjwal1/bert-tiny', 'config.json'));
  AssertEquals(
    'https://huggingface.co/roneneldan/TinyStories-1M/resolve/v1/' +
    'model.safetensors',
    HubResolveURL('roneneldan/TinyStories-1M', 'model.safetensors', 'v1'));
  // nested file names keep their forward slashes in the URL
  AssertEquals(
    'https://huggingface.co/a/b/resolve/main/onnx/model.onnx',
    HubResolveURL('a/b', 'onnx/model.onnx'));
end;

procedure TTestNeuralHFHub.TestResolveURLRejectsTraversal;
var
  Raised: boolean;
begin
  Raised := False;
  try
    HubResolveURL('prajjwal1/bert-tiny', '../../etc/passwd');
  except
    on EHubError do Raised := True;
  end;
  AssertTrue('".." in file name must raise EHubError', Raised);
  Raised := False;
  try
    HubResolveURL('', 'config.json');
  except
    on EHubError do Raised := True;
  end;
  AssertTrue('empty repo id must raise EHubError', Raised);
  Raised := False;
  try
    HubLocalPath('a/b', '/abs/path.json');
  except
    on EHubError do Raised := True;
  end;
  AssertTrue('absolute file name must raise EHubError', Raised);
end;

procedure TTestNeuralHFHub.TestLocalPathLayoutAndCacheOverride;
var
  CacheDir, Expected: string;
begin
  CacheDir := MakeTempCacheDir;
  HubSetCacheDir(CacheDir);
  AssertEquals(CacheDir, HubGetCacheDir);
  Expected := IncludeTrailingPathDelimiter(CacheDir) + 'prajjwal1' +
    DirectorySeparator + 'bert-tiny' + DirectorySeparator + 'main' +
    DirectorySeparator + 'config.json';
  AssertEquals(Expected,
    HubLocalPath('prajjwal1/bert-tiny', 'config.json'));
  // restoring the default must change the root back
  HubSetCacheDir('');
  AssertTrue('default cache dir must not be the override',
    HubGetCacheDir <> CacheDir);
end;

procedure TTestNeuralHFHub.TestShardListFromIndexJson;
var
  Shards: TStringArray;
begin
  Shards := HubShardListFromIndexJson(
    '{"metadata": {"total_size": 42}, "weight_map": {' +
    '"model.layers.0.w": "model-00001-of-00002.safetensors",' +
    '"model.layers.1.w": "model-00002-of-00002.safetensors",' +
    '"model.layers.2.w": "model-00001-of-00002.safetensors"}}');
  AssertEquals('duplicates must collapse', 2, Length(Shards));
  AssertEquals('model-00001-of-00002.safetensors', Shards[0]);
  AssertEquals('model-00002-of-00002.safetensors', Shards[1]);
end;

procedure TTestNeuralHFHub.TestShardListRejectsMalformedIndex;
var
  Raised: boolean;
begin
  Raised := False;
  try
    HubShardListFromIndexJson('{"metadata": {}}');
  except
    on EHubError do Raised := True;
  end;
  AssertTrue('missing weight_map must raise EHubError', Raised);
  Raised := False;
  try
    HubShardListFromIndexJson('not json at all');
  except
    on EHubError do Raised := True;
  end;
  AssertTrue('invalid JSON must raise EHubError', Raised);
  Raised := False;
  try
    HubShardListFromIndexJson('{"weight_map": {}}');
  except
    on EHubError do Raised := True;
  end;
  AssertTrue('empty weight_map must raise EHubError', Raised);
end;

procedure TTestNeuralHFHub.TestCacheHitSkipsDownload;
var
  CacheDir, Planted, Got: string;
  Sink: TStringList;
begin
  // Plant a file where HubLocalPath says it would live, then fetch from a
  // deliberately NONEXISTENT repo: skip-if-present must return the planted
  // file without ever opening a connection (a network attempt would fail).
  CacheDir := MakeTempCacheDir;
  HubSetCacheDir(CacheDir);
  Planted := HubLocalPath('no-such-user-xyz/no-such-repo', 'config.json');
  ForceDirectories(ExtractFileDir(Planted));
  Sink := TStringList.Create;
  try
    Sink.Text := '{"model_type": "planted"}';
    Sink.SaveToFile(Planted);
  finally
    Sink.Free;
  end;
  Got := HubFetchFile('no-such-user-xyz/no-such-repo', 'config.json');
  AssertEquals(Planted, Got);
  Sink := TStringList.Create;
  try
    Sink.LoadFromFile(Got);
    AssertEquals('{"model_type": "planted"}', Trim(Sink.Text));
  finally
    Sink.Free;
  end;
end;

procedure TTestNeuralHFHub.TestLiveFetchSmallRepo;
var
  CacheDir, P1, P2, OptPath: string;
  Sink: TStringList;
  Age1: longint;
begin
  if GetEnvironmentVariable('NEURAL_HUB_LIVE_TEST') <> '1' then
    Exit; // offline machines: pass without touching the network
  CacheDir := MakeTempCacheDir;
  HubSetCacheDir(CacheDir);
  // ~285-byte download from a tiny repo
  P1 := HubFetchFile('prajjwal1/bert-tiny', 'config.json');
  AssertTrue('downloaded file must exist', FileExists(P1));
  Sink := TStringList.Create;
  try
    Sink.LoadFromFile(P1);
    AssertTrue('config.json must contain vocab_size',
      Pos('vocab_size', Sink.Text) > 0);
  finally
    Sink.Free;
  end;
  // second fetch must be a cache hit (same path, file untouched)
  Age1 := FileAge(P1);
  P2 := HubFetchFile('prajjwal1/bert-tiny', 'config.json');
  AssertEquals(P1, P2);
  AssertEquals('cache hit must not rewrite the file', Age1, FileAge(P1));
  // optional-file path: this repo has no tokenizer.json -> false, no raise
  AssertFalse('404 on optional file must return false',
    HubTryFetchFile('prajjwal1/bert-tiny', 'tokenizer.json', OptPath));
end;

procedure TTestNeuralHFHub.TestFetcherProgressReportsTotals;
var
  Fetcher: THubFetcher;
  LocalPath: string;
  LogPos, MaxLogPos: integer;
  Last: THubFetchProgress;
begin
  Fetcher := CreateTestFetcher;
  try
    LocalPath := Fetcher.FetchFile(TestRepoId, 'weights.bin');
  finally
    Fetcher.Free;
  end;
  AssertEquals(HubLocalPath(TestRepoId, 'weights.bin'), LocalPath);
  AssertTrue('downloaded bytes must match',
    ReadWholeFile(LocalPath) = TestFileBody('weights.bin'));
  AssertTrue('several progress events expected', Length(FProgressLog) >= 3);
  MaxLogPos := High(FProgressLog);
  for LogPos := 0 to MaxLogPos do
  begin
    AssertEquals('file index', 0, FProgressLog[LogPos].FileIndex);
    AssertEquals('file count', 1, FProgressLog[LogPos].FileCount);
    AssertEquals('weights.bin', FProgressLog[LogPos].FileName);
    AssertTrue('total is -1 or the Content-Length',
      (FProgressLog[LogPos].FileBytesTotal = -1) or
      (FProgressLog[LogPos].FileBytesTotal = TestWeightsBytes));
    if LogPos > 0 then
      AssertTrue('received bytes must not decrease',
        FProgressLog[LogPos].FileBytesReceived >=
        FProgressLog[LogPos - 1].FileBytesReceived);
  end;
  Last := FProgressLog[MaxLogPos];
  AssertEquals('last event received', TestWeightsBytes,
    Last.FileBytesReceived);
  AssertEquals('last event total', TestWeightsBytes, Last.FileBytesTotal);
end;

procedure TTestNeuralHFHub.TestFetcherCancelLeavesNoFile;
var
  Fetcher: THubFetcher;
  RaisedCancelled: boolean;
begin
  Fetcher := CreateTestFetcher;
  try
    FCancelAtBodyStart := True;
    RaisedCancelled := False;
    try
      Fetcher.FetchFile(TestRepoId, 'weights.bin');
    except
      on EHubCancelled do RaisedCancelled := True;
    end;
    AssertTrue('cancel must raise EHubCancelled', RaisedCancelled);
    AssertTrue('IsCancelled', Fetcher.IsCancelled);
    AssertTrue('cancel came before the end of the body',
      FProgressLog[High(FProgressLog)].FileBytesReceived < TestWeightsBytes);
    // a cancelled fetcher refuses later fetches
    RaisedCancelled := False;
    try
      Fetcher.FetchFile(TestRepoId, 'config.json');
    except
      on EHubCancelled do RaisedCancelled := True;
    end;
    AssertTrue('later fetch must raise EHubCancelled', RaisedCancelled);
  finally
    Fetcher.Free;
  end;
  AssertTrue('cancel must leave no file in the snapshot dir',
    SnapshotHasNoFiles);
end;

procedure TTestNeuralHFHub.TestFetcherFileListSkipsCachedFiles;
var
  Fetcher: THubFetcher;
  Planted, SnapshotDir: string;
  Sink: TStringList;
  LogPos, MaxLogPos: integer;
  SeenFileIndex: array[0..2] of boolean;
begin
  Fetcher := CreateTestFetcher;
  try
    Planted := HubLocalPath(TestRepoId, 'config.json');
    ForceDirectories(ExtractFileDir(Planted));
    Sink := TStringList.Create;
    try
      Sink.Text := 'planted';
      Sink.SaveToFile(Planted);
    finally
      Sink.Free;
    end;
    SnapshotDir := Fetcher.FetchFiles(TestRepoId,
      ['config.json', 'unet/config.json', 'weights.bin']);
  finally
    Fetcher.Free;
  end;
  AssertEquals(ExtractFileDir(Planted), SnapshotDir);
  AssertEquals('cached file must not be requested', -1,
    FServerThread.ServedGetPaths.IndexOf('config.json'));
  AssertEquals('two GETs expected', 2, FServerThread.ServedGetPaths.Count);
  AssertEquals('planted file untouched', 'planted', Trim(ReadWholeFile(Planted)));
  AssertEquals(TestFileBody('unet/config.json'),
    ReadWholeFile(HubLocalPath(TestRepoId, 'unet/config.json')));
  AssertTrue(FileExists(HubLocalPath(TestRepoId, 'weights.bin')));
  FillChar(SeenFileIndex, SizeOf(SeenFileIndex), 0);
  MaxLogPos := High(FProgressLog);
  for LogPos := 0 to MaxLogPos do
  begin
    AssertEquals('file count', 3, FProgressLog[LogPos].FileCount);
    SeenFileIndex[FProgressLog[LogPos].FileIndex] := True;
  end;
  AssertTrue('progress for every file',
    SeenFileIndex[0] and SeenFileIndex[1] and SeenFileIndex[2]);
  AssertEquals('first event is the cache hit', 0, FProgressLog[0].FileIndex);
  AssertEquals('cache hit reports its size', Length(ReadWholeFile(Planted)),
    FProgressLog[0].FileBytesTotal);
  AssertEquals('last event is the last file', 2,
    FProgressLog[MaxLogPos].FileIndex);
end;

procedure TTestNeuralHFHub.TestFetcherRemoteFileSize;
var
  Fetcher: THubFetcher;
begin
  Fetcher := CreateTestFetcher;
  try
    AssertEquals(TestWeightsBytes,
      Fetcher.RemoteFileSize(TestRepoId, 'weights.bin'));
  finally
    Fetcher.Free;
  end;
  AssertEquals('HEAD must not GET', 0, FServerThread.ServedGetPaths.Count);
  AssertFalse('HEAD must not create a file',
    FileExists(HubLocalPath(TestRepoId, 'weights.bin')));
end;

procedure TTestNeuralHFHub.TestFetcherTry404LeavesNoFile;
var
  Fetcher: THubFetcher;
  LocalPath: string;
begin
  Fetcher := CreateTestFetcher;
  try
    AssertFalse('404 must return false',
      Fetcher.TryFetchFile(TestRepoId, 'missing.json', LocalPath));
  finally
    Fetcher.Free;
  end;
  AssertTrue('404 must leave no file', SnapshotHasNoFiles);
end;

procedure TTestNeuralHFHub.TestFetcherTruncatedBodyLeavesNoFile;
var
  Fetcher: THubFetcher;
  IsTruncationReported: boolean;
begin
  Fetcher := CreateTestFetcher;
  try
    IsTruncationReported := False;
    try
      Fetcher.FetchFile(TestRepoId, 'short.bin');
    except
      on E: EHubError do
        IsTruncationReported := (not (E is EHubCancelled)) and
          (Pos('truncated', E.Message) > 0);
    end;
  finally
    Fetcher.Free;
  end;
  AssertTrue('short body must raise EHubError "truncated"',
    IsTruncationReported);
  AssertTrue('truncation must leave no file', SnapshotHasNoFiles);
end;

procedure TTestNeuralHFHub.TestFetcherCancelInFileList;
var
  Fetcher: THubFetcher;
  RaisedCancelled: boolean;
begin
  Fetcher := CreateTestFetcher;
  try
    FCancelAtFileIndex := 1;
    RaisedCancelled := False;
    try
      Fetcher.FetchFiles(TestRepoId,
        ['config.json', 'unet/config.json', 'weights.bin']);
    except
      on EHubCancelled do RaisedCancelled := True;
    end;
  finally
    Fetcher.Free;
  end;
  AssertTrue('cancel in a list must raise EHubCancelled', RaisedCancelled);
  AssertTrue('file 0 completed', FileExists(HubLocalPath(TestRepoId,
    'config.json')));
  AssertFalse('file 1 not created', FileExists(HubLocalPath(TestRepoId,
    'unet/config.json')));
  AssertEquals('only file 0 was requested', 1,
    FServerThread.ServedGetPaths.Count);
end;

procedure TTestNeuralHFHub.TestFetcherCancelMethodFromServerThread;
var
  Fetcher: THubFetcher;
  RaisedCancelled: boolean;
begin
  Fetcher := CreateTestFetcher;
  try
    Fetcher.OnProgress := nil; // cancel must not depend on the handler
    FServerThread.CancelFetcherOnGet := Fetcher;
    RaisedCancelled := False;
    try
      Fetcher.FetchFile(TestRepoId, 'weights.bin');
    except
      on EHubCancelled do RaisedCancelled := True;
    end;
    FServerThread.CancelFetcherOnGet := nil;
    AssertTrue('Cancel from another thread must raise EHubCancelled',
      RaisedCancelled);
    AssertTrue('IsCancelled', Fetcher.IsCancelled);
  finally
    Fetcher.Free;
  end;
  AssertTrue('cancel must leave no file', SnapshotHasNoFiles);
end;

procedure TTestNeuralHFHub.TestFetcherHandlerExceptionPassesThrough;
var
  Fetcher: THubFetcher;
  CaughtClass, CaughtMessage: string;
begin
  Fetcher := CreateTestFetcher;
  try
    FRaiseAtBodyStart := True;
    CaughtClass := '';
    try
      Fetcher.FetchFile(TestRepoId, 'weights.bin');
    except
      on E: Exception do
      begin
        CaughtClass := E.ClassName;
        CaughtMessage := E.Message;
      end;
    end;
  finally
    Fetcher.Free;
  end;
  AssertEquals('handler exception class', 'EConvertError', CaughtClass);
  AssertEquals('handler exception message', 'handler stop', CaughtMessage);
  AssertTrue('handler exception must leave no file', SnapshotHasNoFiles);
end;

procedure TTestNeuralHFHub.TestFetcherRemoteFileSizeRedirects;
var
  Fetcher: THubFetcher;
begin
  Fetcher := CreateTestFetcher;
  try
    AssertEquals('X-Linked-Size on a cross-host 302', 12345,
      Fetcher.RemoteFileSize(TestRepoId, 'lfs.bin'));
    AssertEquals('cross-host 302 without X-Linked-Size', -1,
      Fetcher.RemoteFileSize(TestRepoId, 'cdn.bin'));
    AssertEquals('relative 302 followed by hand', TestWeightsBytes,
      Fetcher.RemoteFileSize(TestRepoId, 'moved.bin'));
  finally
    Fetcher.Free;
  end;
end;

// No tokenizer.json and no index: config.json and model.safetensors only.
procedure TTestNeuralHFHub.TestFetcherFetchModel;
var
  Fetcher: THubFetcher;
  SnapshotDir: string;
begin
  Fetcher := CreateTestFetcher;
  try
    SnapshotDir := Fetcher.FetchModel(TestRepoId);
  finally
    Fetcher.Free;
  end;
  AssertEquals(ExtractFileDir(HubLocalPath(TestRepoId, HubConfigFileName)),
    SnapshotDir);
  AssertTrue(FileExists(HubLocalPath(TestRepoId, HubConfigFileName)));
  AssertEquals('safetensors bytes',
    ReadWholeFile(HubLocalPath(TestRepoId, HubSafeTensorsFileName)));
  AssertFalse('a missing tokenizer.json is skipped',
    FileExists(HubLocalPath(TestRepoId, HubTokenizerJsonFileName)));
  AssertEquals('GETs served', 2, FServerThread.ServedGetPaths.Count);
  AssertTrue('progress reported', Length(FProgressLog) > 0);
end;

procedure TTestNeuralHFHub.TestIndexShardPathsKeepTheFolder;
var
  Shards: TStringArray;
begin
  Shards := HubIndexShardPaths(TestUnetIndexName,
    TestFileBody(TestUnetIndexName));
  AssertEquals(2, Length(Shards));
  AssertEquals('unet/diffusion_pytorch_model-00001-of-00002.safetensors',
    Shards[0]);
  Shards := HubIndexShardPaths('model.safetensors.index.json',
    TestFileBody(TestUnetIndexName));
  AssertEquals('a root index adds no folder',
    'diffusion_pytorch_model-00002-of-00002.safetensors', Shards[1]);
  AssertTrue(HubIsShardIndexName(TestUnetIndexName));
  AssertFalse(HubIsShardIndexName('model.safetensors'));
  AssertFalse(HubIsShardIndexName('.index.json'));
end;

// The index layout comes first; its shards land beside it in unet/.
procedure TTestNeuralHFHub.TestFetcherFetchWeightsShardedSubfolder;
var
  Fetcher: THubFetcher;
  LocalIndex: string;
  LocalFiles: TStringArray;
const
  csLayouts: array[0..1] of string = (TestUnetIndexName,
    'unet/diffusion_pytorch_model.safetensors');
begin
  Fetcher := CreateTestFetcher;
  try
    AssertFalse('nothing local yet', HubLocalWeightFiles(TestRepoId, csLayouts,
      LocalFiles));
    LocalIndex := Fetcher.FetchWeights(TestRepoId, csLayouts);
  finally
    Fetcher.Free;
  end;
  AssertEquals(HubLocalPath(TestRepoId, TestUnetIndexName), LocalIndex);
  AssertEquals('shard of unet/diffusion_pytorch_model-00002-of-00002.safetensors',
    ReadWholeFile(HubLocalPath(TestRepoId,
    'unet/diffusion_pytorch_model-00002-of-00002.safetensors')));
  AssertEquals('index and two shards were requested', 3,
    FServerThread.ServedGetPaths.Count);
  AssertTrue('complete in the cache', HubLocalWeightFiles(TestRepoId, csLayouts,
    LocalFiles));
  AssertEquals(3, Length(LocalFiles));
  AssertEquals(TestUnetIndexName, LocalFiles[0]);
  DeleteFile(HubLocalPath(TestRepoId,
    'unet/diffusion_pytorch_model-00001-of-00002.safetensors'));
  AssertFalse('a missing shard makes it incomplete',
    HubLocalWeightFiles(TestRepoId, csLayouts, LocalFiles));
  Fetcher := THubFetcher.Create;
  try
    Fetcher.Endpoint := FEndpoint;
    try
      Fetcher.FetchWeights(TestRepoId, ['none.safetensors']);
      Fail('FetchWeights must raise when no layout exists');
    except
      on E: EHubError do
        AssertTrue(E.Message, Pos('none.safetensors', E.Message) > 0);
    end;
  finally
    Fetcher.Free;
  end;
end;

procedure TTestNeuralHFHub.TestFetcherFetchURL;
var
  Fetcher: THubFetcher;
  LocalPath: string;
  IsRefused: boolean;
begin
  Fetcher := CreateTestFetcher;
  try
    LocalPath := Fetcher.FetchURL(FEndpoint + TestExternalPath, TestRepoId,
      'misaki/dictionary.json');
    AssertEquals(HubLocalPath(TestRepoId, 'misaki/dictionary.json'), LocalPath);
    AssertEquals(TestExternalBody, ReadWholeFile(LocalPath));
    AssertTrue('progress names the cache file',
      FProgressLog[High(FProgressLog)].FileName = 'misaki/dictionary.json');
    Fetcher.FetchURL(FEndpoint + TestExternalPath, TestRepoId,
      'misaki/dictionary.json');
    AssertEquals('the second call is a cache hit', 1,
      FServerThread.ServedGetPaths.Count);
    IsRefused := false;
    try
      Fetcher.FetchURL(FEndpoint + '/external/missing.json', TestRepoId,
        'misaki/missing.json');
    except
      on E: EHubError do IsRefused := E.Status = 404;
    end;
    AssertTrue('a 404 raises EHubError with Status 404', IsRefused);
    AssertFalse('a 404 leaves no file', FileExists(HubLocalPath(TestRepoId,
      'misaki/missing.json')) or FileExists(HubLocalPath(TestRepoId,
      'misaki/missing.json') + '.part'));
    IsRefused := false;
    try
      Fetcher.FetchURL('file:///etc/passwd', TestRepoId, 'misaki/passwd');
    except
      on E: EHubError do IsRefused := true;
    end;
    AssertTrue('a non-http URL is refused', IsRefused);
    IsRefused := false;
    try
      Fetcher.FetchURL('http://127.0.0.1:1/x.json', TestRepoId, 'misaki/x.json');
    except
      on E: EHubError do IsRefused := Pos('not an https URL', E.Message) > 0;
    end;
    AssertTrue('an http URL outside Endpoint is refused', IsRefused);
  finally
    Fetcher.Free;
  end;
end;

procedure TTestNeuralHFHub.TestFetchURLFollowsRelativeRedirect;
var
  Fetcher: THubFetcher;
  LocalPath: string;
begin
  Fetcher := CreateTestFetcher;
  try
    LocalPath := Fetcher.FetchURL(FEndpoint + TestExternalMovedPath, TestRepoId,
      'misaki/moved.json');
  finally
    Fetcher.Free;
  end;
  AssertEquals(TestExternalBody, ReadWholeFile(LocalPath));
  AssertEquals('the 307 and its target were requested', 2,
    FServerThread.ServedGetPaths.Count);
  AssertEquals(TestExternalPath, FServerThread.ServedGetPaths[1]);
end;

// Status on network errors; a malformed index never counts as complete.
procedure TTestNeuralHFHub.TestErrorStatusAndBadIndex;
var
  Fetcher: THubFetcher;
  ErrorStatus: integer;
  IsComplete, IsRefused: boolean;
  LayoutFiles: TStringArray;
  NoWeightsCount: integer;
begin
  Fetcher := THubFetcher.Create;
  try
    Fetcher.Endpoint := 'http://127.0.0.1:1';
    ErrorStatus := -2;
    try
      Fetcher.FetchFile(TestRepoId, 'config.json');
    except
      on E: EHubError do ErrorStatus := E.Status;
    end;
  finally
    Fetcher.Free;
  end;
  AssertEquals('connection refused is HubStatusConnection', HubStatusConnection,
    ErrorStatus);
  NoWeightsCount := -1;
  Fetcher := CreateTestFetcher;
  try
    try
      Fetcher.FetchWeights(TestRepoId, ['none.safetensors', 'none.bin']);
    except
      on E: EHubNoWeights do NoWeightsCount := Length(E.TriedNames);
    end;
  finally
    Fetcher.Free;
  end;
  AssertEquals('EHubNoWeights lists the layouts tried', 2, NoWeightsCount);
  IsRefused := false;
  try
    HubIndexShardPaths('unet/x.index.json',
      '{"weight_map": {"a": "../../../etc/passwd"}}');
  except
    on EHubError do IsRefused := true;
  end;
  AssertTrue('a shard name that leaves the folder is refused', IsRefused);
  ForceDirectories(ExtractFileDir(HubLocalPath(TestRepoId, TestUnetIndexName)));
  with TStringList.Create do
  try
    Text := '{"weight_map": {"a": "../../../x.safetensors"}}';
    SaveToFile(HubLocalPath(TestRepoId, TestUnetIndexName));
  finally
    Free;
  end;
  LayoutFiles := HubLocalLayoutFiles(TestRepoId, TestUnetIndexName, IsComplete);
  AssertFalse('a bad index in the cache is incomplete', IsComplete);
  AssertEquals(1, Length(LayoutFiles));
  AssertEquals(-1, HubLocalFileSize(HubLocalPath(TestRepoId, 'nothing.bin')));
end;

procedure TTestNeuralHFHub.TestResolveSameOrigin;

  procedure Check(IsSame: boolean; const RequestURL, Location,
    ExpectedTarget: string);
  var
    TargetURL: string;
  begin
    AssertEquals(RequestURL + ' -> ' + Location, IsSame,
      HubResolveSameOrigin(RequestURL, Location, TargetURL));
    AssertEquals(ExpectedTarget, TargetURL);
  end;

begin
  Check(true, 'https://hub.test/a/b', '/c/d', 'https://hub.test/c/d');
  Check(true, 'https://hub.test/a/b', 'd', 'https://hub.test/a/d');
  Check(true, 'https://hub.test/a', 'HTTPS://Hub.Test:443/b',
    'HTTPS://Hub.Test:443/b');
  Check(true, 'http://hub.test:80/a', 'http://hub.test/b', 'http://hub.test/b');
  Check(false, 'https://hub.test/a', 'http://hub.test/b', 'http://hub.test/b');
  Check(false, 'https://hub.test/a', 'http://hub.test:443/b',
    'http://hub.test:443/b');
  Check(false, 'https://hub.test/a', 'https://hub.test:8443/b',
    'https://hub.test:8443/b');
  Check(false, 'https://hub.test/a', 'https://cdn.hub.test/b',
    'https://cdn.hub.test/b');
  Check(false, 'https://hub.test/a', '//cdn.test/b', 'https://cdn.test/b');
  Check(false, 'https://hub.test/a', 'https://hub.test@cdn.test/b',
    'https://hub.test@cdn.test/b');
  Check(true, 'http://[::1]:80/a', 'http://[::1]/b', 'http://[::1]/b');
  Check(false, 'http://[::1]/a', 'http://[::2]/b', 'http://[::2]/b');
  Check(false, 'hub.test/a', '/b', '');
  Check(false, 'https://hub.test/a', 'https://hub.test:99999999999999999999/b', '');
  Check(false, 'https://hub.test/a', '//hub.test:99999999999999999999/b', '');
end;

// Fetches config.json with TestToken after setting both servers' redirects,
// then compares the body (that of TestTargetPath) and both request logs.
procedure TTestNeuralHFHub.CheckTokenFetch(const Locations, OtherLocations,
  ExpectedLog, ExpectedOtherLog: array of string);
var
  Fetcher: THubFetcher;
  LocalPath: string;

  // '$A' and '$B' in a location stand for the host:port of the two servers.
  procedure SetLocations(Server: THubTestServerThread;
    const NewLocations: array of string);
  var
    LocationPos: integer;
  begin
    for LocationPos := 0 to High(NewLocations) do
      Server.RedirectLocations.Add(StringReplace(StringReplace(
        NewLocations[LocationPos], '$A', Copy(FEndpoint, 8, MaxInt), []),
        '$B', Copy(FOtherEndpoint, 8, MaxInt), []));
  end;

  procedure CheckLog(const ServerName: string; Server: THubTestServerThread;
    const Expected: array of string);
  var
    LogPos: integer;
  begin
    AssertEquals('requests to ' + ServerName, Length(Expected),
      Server.RequestLog.Count);
    for LogPos := 0 to High(Expected) do
      AssertEquals(ServerName, 'GET ' + Expected[LogPos],
        Server.RequestLog[LogPos]);
  end;

begin
  Fetcher := CreateTokenFetcher;
  try
    SetLocations(FServerThread, Locations);
    SetLocations(FOtherServerThread, OtherLocations);
    LocalPath := Fetcher.FetchFile(TestRepoId, 'config.json');
  finally
    Fetcher.Free;
  end;
  AssertEquals('the body still downloads', TestFileBody('unet/config.json'),
    ReadWholeFile(LocalPath));
  CheckLog('the first server', FServerThread, ExpectedLog);
  CheckLog('the other server', FOtherServerThread, ExpectedOtherLog);
end;

procedure TTestNeuralHFHub.TestTokenKeptOnSameOriginRedirect;
begin
  CheckTokenFetch([TestConfigPath + '=' + TestTargetPath], [],
    [TestConfigPath + TestTokenHeader, TestTargetPath + TestTokenHeader], []);
end;

procedure TTestNeuralHFHub.TestTokenDroppedOnOtherPort;
begin
  CheckTokenFetch([TestConfigPath + '=http://$B' + TestTargetPath], [],
    [TestConfigPath + TestTokenHeader], [TestTargetPath + TestNoTokenHeader]);
end;

procedure TTestNeuralHFHub.TestTokenStaysDroppedOnReturn;
begin
  CheckTokenFetch([TestConfigPath + '=http://$B/hop'],
    ['/hop=http://$A' + TestTargetPath],
    [TestConfigPath + TestTokenHeader, TestTargetPath + TestNoTokenHeader],
    ['/hop' + TestNoTokenHeader]);
end;

procedure TTestNeuralHFHub.TestTokenDroppedOnSchemeRelativeRedirect;
begin
  CheckTokenFetch([TestConfigPath + '=//$B' + TestTargetPath], [],
    [TestConfigPath + TestTokenHeader], [TestTargetPath + TestNoTokenHeader]);
end;

procedure TTestNeuralHFHub.TestHeadSendsNothingToOtherOrigin;
var
  Fetcher: THubFetcher;
begin
  Fetcher := CreateTokenFetcher;
  try
    FServerThread.RedirectLocations.Add(TestRepoPrefix + 'port.bin=' +
      FOtherEndpoint + TestTargetPath);
    FServerThread.RedirectLocations.Add(TestRepoPrefix + 'relative.bin=' +
      Copy(FOtherEndpoint, 6, MaxInt) + TestTargetPath);
    FServerThread.RedirectLocations.Add(TestRepoPrefix + 'huge.bin=' +
      'http://127.0.0.1:99999999999999999999/');
    FServerThread.RedirectLocations.Add(TestRepoPrefix + 'same.bin=' +
      TestTargetPath);
    AssertEquals('another port', -1,
      Fetcher.RemoteFileSize(TestRepoId, 'port.bin'));
    AssertEquals('//host:port', -1,
      Fetcher.RemoteFileSize(TestRepoId, 'relative.bin'));
    AssertEquals('an unusable port', -1,
      Fetcher.RemoteFileSize(TestRepoId, 'huge.bin'));
    AssertEquals('the same origin', Length(TestFileBody('unet/config.json')),
      Fetcher.RemoteFileSize(TestRepoId, 'same.bin'));
  finally
    Fetcher.Free;
  end;
  AssertEquals('requests to the other server', 0,
    FOtherServerThread.RequestLog.Count);
  AssertEquals('requests to the first server', 5,
    FServerThread.RequestLog.Count);
  AssertEquals('the same origin keeps the token', 'HEAD ' + TestTargetPath +
    TestTokenHeader, FServerThread.RequestLog[4]);
end;

initialization
  RegisterTest(TTestNeuralHFHub);

end.
