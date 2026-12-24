(*
neuralhfhub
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

// neuralhfhub -- OPT-IN HuggingFace Hub download helper.
//
// The pretrained-checkpoint importers in neuralpretrained.pas are strictly
// offline: they take local file/directory paths and never touch the
// network. This unit is the small online companion that turns a Hub repo
// id into those local paths, so
//
//   Net := BuildFromPretrained(HubFetchModel('prajjwal1/bert-tiny'));
//
// works end to end. neuralpretrained.pas does NOT depend on this unit;
// only programs that explicitly add neuralhfhub to their uses clause pull
// in fphttpclient/OpenSSL.
//
// What it does:
//   * HubFetchFile(Repo, File) downloads
//       https://huggingface.co/{repo}/resolve/{rev}/{file}
//     (rev defaults to 'main') into a local cache directory and returns
//     the local path. Files already in the cache are NOT re-downloaded.
//   * HubFetchModel(Repo) fetches config.json, tokenizer.json (when the
//     repo has one) and the weights -- model.safetensors first, then the
//     sharded model.safetensors.index.json, then the torch.save
//     pytorch_model.bin and the sharded pytorch_model.bin.index.json
//     (following either index to its shards) -- and returns the local
//     snapshot DIRECTORY, which is exactly what BuildFromPretrained
//     accepts.
//   * Gated repos: pass a token explicitly or set the HF_TOKEN
//     environment variable; it is sent as "Authorization: Bearer ...".
//   * Cache layout: {cache}/{repo}/{revision}/{file}. The cache root
//     defaults to ~/.cache/neural-api/hub (XDG_CACHE_HOME aware) and can
//     be overridden with HubSetCacheDir or the NEURAL_API_HUB_CACHE
//     environment variable.
//
// Robustness notes:
//   * resolve/ URLs redirect to the CDN, so AllowRedirect is on. The token
//     stays on the origin (scheme, host, port) it was made for: a redirect to
//     another origin drops it for the rest of that request's redirects.
//   * Downloads go to "<name>.part" first and are renamed only on
//     success, so an interrupted or cancelled download never poisons the
//     cache. Two concurrent fetches of one file share that part file and
//     are not supported: the caller must serialize them.
//   * THubFetcher fetches single files or a list of files of one repo,
//     with a throttled progress callback and cancel from any thread;
//     FetchURL puts a file from another https URL (a dataset file) into a
//     repo's snapshot folder with the same machinery.
//   * 404s on OPTIONAL files (tokenizer.json, model.safetensors when the
//     checkpoint is sharded) are handled via HubTryFetchFile; everything
//     else raises EHubError with the HTTP status in EHubError.Status.

unit neuralhfhub;

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fphttpclient;

const
  HubDefaultEndpoint = 'https://huggingface.co';
  // EHubError.Status values besides HTTP statuses.
  HubStatusConnection = 0;   // no HTTP answer, or the answer was cut off
  HubStatusNotHttp = -1;     // not a network error (bad name, bad index, disk)
  // File names of a Hub model repo that HubFetchModel and the importers read.
  HubConfigFileName = 'config.json';
  HubTokenizerJsonFileName = 'tokenizer.json';
  HubSafeTensorsFileName = 'model.safetensors';
  // The weights layouts HubFetchModel tries, in this order (FetchWeights).
  HubModelWeightLayouts: array[0..3] of string = (HubSafeTensorsFileName,
    'model.safetensors.index.json', 'pytorch_model.bin',
    'pytorch_model.bin.index.json');

type
  TStringArray = array of string;

  EHubError = class(Exception)
  private
    FStatus: integer;
  public
    constructor Create(const Msg: string);
    constructor CreateStatus(const Msg: string; AStatus: integer);
    // The HTTP status, HubStatusConnection or HubStatusNotHttp.
    property Status: integer read FStatus;
  end;
  // Raised by THubFetcher after a cancel (THubFetcher.Cancel or the
  // OnProgress Cancel parameter).
  EHubCancelled = class(EHubError);
  // The cache folder or a file in it cannot be created, written or renamed.
  EHubDiskError = class(EHubError);
  // FetchWeights found none of its layouts; TriedNames lists them.
  EHubNoWeights = class(EHubError)
  public
    TriedNames: TStringArray;
  end;

  // FileIndex is 0-based (of FileCount). FileBytesTotal is the server's
  // Content-Length, or -1 while unknown (no header, chunked, or not yet read).
  THubFetchProgress = record
    FileIndex: integer;
    FileCount: integer;
    FileName: string;
    FileBytesReceived: int64;
    FileBytesTotal: int64;
  end;

  // Runs on the thread that called the THubFetcher method, at most every
  // ~100 ms or 1 MiB plus each file's first and last event. Cancel := true cancels.
  THubFetchProgressEvent = procedure(Sender: TObject;
    const Progress: THubFetchProgress; var Cancel: boolean) of object;

  // Downloads files of Hub repos into the cache with progress and cancel.
  // Fetch methods run on one thread; after a cancel every later fetch raises.
  THubFetcher = class(TObject)
  private
    FEndpoint: string;
    FRevision: string;
    FToken: string;
    FForceDownload: boolean;
    FOnProgress: THubFetchProgressEvent;
    FCancelState: longint; // 0 or 1; set with InterLockedExchange
    FIsHandlerRaising: boolean;
    FProgress: THubFetchProgress;
    FPartStream: TFileStream;
    FLastReportTick: QWord;
    FLastReportBytes: int64;
    procedure SetEndpoint(const AValue: string);
    function GetIsCancelled: boolean;
    procedure ReportProgress(BytesReceived, BytesTotal: int64);
    procedure RaiseIfCancelled;
    procedure ClientDataReceived(Sender: TObject;
      const ContentLength, CurrentPos: Int64);
    function Fetch(const RepoId, FileName: string; Allow404: boolean;
      out LocalPath: string): boolean;
    function FetchToPath(const URL, FileName, LocalPath: string;
      Allow404, SendToken: boolean): boolean;
  public
    constructor Create(const ARevision: string = 'main';
      const AToken: string = '');
    // As HubFetchFile; raises EHubCancelled on cancel (the part file is
    // deleted, the final file is never created).
    function FetchFile(const RepoId, FileName: string): string;
    // As HubTryFetchFile: a 404 returns false; other errors raise.
    function TryFetchFile(const RepoId, FileName: string;
      out LocalPath: string): boolean;
    // Fetches FileNames (sub-paths allowed) in order, skipping cached files;
    // returns the snapshot directory. Progress covers the whole list.
    function FetchFiles(const RepoId: string;
      const FileNames: array of string): string;
    // As HubFetchModel (config.json, optional tokenizer.json, the first weights
    // layout found); returns the snapshot directory.
    function FetchModel(const RepoId: string): string;
    // Fetches the first of Layouts the repo has (an .index.json layout with its
    // shards); returns its local path. Raises EHubError when none exists.
    function FetchWeights(const RepoId: string;
      const Layouts: array of string): string;
    // Downloads an https URL (or one below Endpoint, for a test server) to
    // HubLocalPath(RepoId, FileName, Revision) as FetchFile does; no token.
    function FetchURL(const URL, RepoId, FileName: string): string;
    // FetchURL into a caller-selected local file, without changing the Hub cache.
    procedure FetchURLToPath(const URL, FileName, LocalPath: string);
    // Size in bytes from HEAD: X-Linked-Size, else a 200's Content-Length;
    // -1 when unknown (incl. redirects to another origin). Raises EHubError.
    function RemoteFileSize(const RepoId, FileName: string): int64;
    // Any thread may call it. The fetch stops at the next read; a stalled
    // connection delays it up to IOTimeout (60 s). Then EHubCancelled.
    procedure Cancel;
    // Base URL of the Hub (default HubDefaultEndpoint); a mirror or test server.
    property Endpoint: string read FEndpoint write SetEndpoint;
    property Revision: string read FRevision write FRevision;
    // '' sends HF_TOKEN, but only when Endpoint is HubDefaultEndpoint.
    property Token: string read FToken write FToken;
    property ForceDownload: boolean read FForceDownload write FForceDownload;
    property OnProgress: THubFetchProgressEvent read FOnProgress
      write FOnProgress;
    property IsCancelled: boolean read GetIsCancelled;
  end;

// ---- cache directory -----------------------------------------------------
// Resolution order: HubSetCacheDir override > NEURAL_API_HUB_CACHE env >
// $XDG_CACHE_HOME/neural-api/hub > ~/.cache/neural-api/hub.
function HubGetCacheDir: string;
// '' restores the default. Call it before any thread fetches: the override
// is an unguarded unit-level string.
procedure HubSetCacheDir(const Dir: string);

// ---- pure helpers (no network) ---------------------------------------------
// https://huggingface.co/{repo}/resolve/{rev}/{file}
function HubResolveURL(const RepoId, FileName: string;
  const Revision: string = 'main'): string;
// {Endpoint}/{repo}/resolve/{rev}/{file}; EHubError for a name that could
// leave the cache folder.
function HubResolveURLAt(const Endpoint, RepoId, FileName,
  Revision: string): string;
// {cache}/{repo}/{rev}/{file} -- where HubFetchFile will put the file.
function HubLocalPath(const RepoId, FileName: string;
  const Revision: string = 'main'): string;
// Parses a model.safetensors.index.json (or pytorch_model.bin.index.json -
// same layout) TEXT and returns the unique shard file names referenced by
// its "weight_map", sorted. Raises EHubError on malformed input.
function HubShardListFromIndexJson(const IndexJsonText: string): TStringArray;
// True for a sharded-weights index name (*.index.json).
function HubIsShardIndexName(const FileName: string): boolean;
// The shards of the index IndexFileName (a repo path), each prefixed with
// the index's folder ("unet/x.index.json" -> "unet/<shard>"). Raises EHubError
// on malformed input or a shard name that could leave the snapshot folder.
function HubIndexShardPaths(const IndexFileName,
  IndexJsonText: string): TStringArray;
// No network: the files (repo paths) of one weights layout, the layout file
// first, then the shards of an index in the cache; IsComplete: all present.
// An unreadable or malformed index gives [Layout] and IsComplete false.
function HubLocalLayoutFiles(const RepoId, Layout: string;
  out IsComplete: boolean; const Revision: string = 'main'): TStringArray;
// No network: the files (repo paths) of the first of Layouts that is complete
// in the cache, an index with all its shards; false when none is.
function HubLocalWeightFiles(const RepoId: string;
  const Layouts: array of string; out FileNames: TStringArray;
  const Revision: string = 'main'): boolean;
// Size in bytes of a local file; -1 when it cannot be opened.
function HubLocalFileSize(const FileName: string): int64;
// True for an absolute https:// URL.
function HubIsHttpsURL(const URL: string): boolean;
// Resolves a redirect's Location as fphttpclient does. True when TargetURL has
// RequestURL's scheme, host and port; false and '' when it cannot resolve.
function HubResolveSameOrigin(const RequestURL, Location: string;
  out TargetURL: string): boolean;

// ---- downloads -------------------------------------------------------------
// HTTP client with redirects, timeout and user agent. Sends Token, or HF_TOKEN
// when Endpoint is the Hub; its OnRedirect drops it on leaving the origin.
function HubCreateClient(const Token, Endpoint: string): TFPHTTPClient;
// Downloads one file (skip-if-present) and returns its local path.
// Raises EHubError on any HTTP/network failure (including 404).
function HubFetchFile(const RepoId, FileName: string;
  const Revision: string = 'main'; const Token: string = '';
  ForceDownload: boolean = false): string;
// Same, but a 404 returns false instead of raising (other errors still
// raise). Used for optional files.
function HubTryFetchFile(const RepoId, FileName: string;
  out LocalPath: string; const Revision: string = 'main';
  const Token: string = ''; ForceDownload: boolean = false): boolean;
// Fetches config.json + tokenizer.json (if present) + the weights
// (model.safetensors, sharded safetensors index, pytorch_model.bin or
// sharded .bin index - single-file or index + shards) and returns the
// local snapshot directory -- pass it straight to BuildFromPretrained /
// BuildLlamaFromSafeTensors(dir + '/model.safetensors') etc.
function HubFetchModel(const RepoId: string; const Revision: string = 'main';
  const Token: string = ''): string;

implementation

uses
  Math, opensslsockets, uriparser, fpjson, jsonparser;

var
  CacheDirOverride: string = '';

constructor EHubError.Create(const Msg: string);
begin
  CreateStatus(Msg, HubStatusNotHttp);
end;

constructor EHubError.CreateStatus(const Msg: string; AStatus: integer);
begin
  inherited Create(Msg);
  FStatus := AStatus;
end;

// Rejects repo ids / file names that could escape the cache directory.
procedure CheckPathComponent(const S, What: string);
var
  I: integer;
  PartsCount: integer;
  Parts: TStringList;
begin
  if S = '' then
    raise EHubError.Create('neuralhfhub: empty ' + What + '.');
  if (Pos('\', S) > 0) or (S[1] = '/') or (S[Length(S)] = '/') then
    raise EHubError.Create('neuralhfhub: invalid ' + What + ' "' + S + '".');
  Parts := TStringList.Create;
  try
    Parts.Delimiter := '/';
    Parts.StrictDelimiter := True;
    Parts.DelimitedText := S;
    PartsCount := Parts.Count - 1;
    for I := 0 to PartsCount do
      if (Parts[I] = '') or (Parts[I] = '.') or (Parts[I] = '..') then
        raise EHubError.Create('neuralhfhub: invalid ' + What + ' "' + S +
          '".');
  finally
    Parts.Free;
  end;
end;

function HubGetCacheDir: string;
var
  Base: string;
begin
  if CacheDirOverride <> '' then Exit(CacheDirOverride);
  Result := GetEnvironmentVariable('NEURAL_API_HUB_CACHE');
  if Result <> '' then Exit(Result);
  Base := GetEnvironmentVariable('XDG_CACHE_HOME');
  if Base = '' then
    Base := IncludeTrailingPathDelimiter(GetUserDir) + '.cache';
  Result := IncludeTrailingPathDelimiter(Base) + 'neural-api' +
    DirectorySeparator + 'hub';
end;

procedure HubSetCacheDir(const Dir: string);
begin
  CacheDirOverride := Dir;
end;

function HubResolveURLAt(const Endpoint, RepoId, FileName,
  Revision: string): string;
begin
  CheckPathComponent(RepoId, 'repo id');
  CheckPathComponent(FileName, 'file name');
  CheckPathComponent(Revision, 'revision');
  Result := Endpoint + '/' + RepoId + '/resolve/' + Revision + '/' + FileName;
end;

function HubResolveURL(const RepoId, FileName: string;
  const Revision: string): string;
begin
  Result := HubResolveURLAt(HubDefaultEndpoint, RepoId, FileName, Revision);
end;

// {cache}/{repo}/{rev} -- the directory HubFetchModel and FetchFiles return.
function SnapshotDir(const RepoId, Revision: string): string;
begin
  CheckPathComponent(RepoId, 'repo id');
  CheckPathComponent(Revision, 'revision');
  Result := IncludeTrailingPathDelimiter(HubGetCacheDir) +
    StringReplace(RepoId, '/', DirectorySeparator, [rfReplaceAll]) +
    DirectorySeparator +
    StringReplace(Revision, '/', DirectorySeparator, [rfReplaceAll]);
end;

function HubLocalPath(const RepoId, FileName: string;
  const Revision: string): string;
begin
  CheckPathComponent(FileName, 'file name');
  Result := SnapshotDir(RepoId, Revision) + DirectorySeparator +
    StringReplace(FileName, '/', DirectorySeparator, [rfReplaceAll]);
end;

function HubShardListFromIndexJson(const IndexJsonText: string): TStringArray;
var
  Root: TJSONData;
  WeightMap: TJSONData;
  WM: TJSONObject;
  Item: TJSONData;
  Shards: TStringList;
  I: integer;
  WeightMapCount, ShardsCount, WeightMapMax, ShardsMax: integer;
begin
  Root := nil;
  Shards := TStringList.Create;
  try
    Shards.Sorted := True;
    Shards.Duplicates := dupIgnore;
    try
      Root := GetJSON(IndexJsonText);
    except
      on E: Exception do
        raise EHubError.Create(
          'neuralhfhub: index json is not valid JSON (' + E.Message + ').');
    end;
    if not (Root is TJSONObject) then
      raise EHubError.Create('neuralhfhub: index json is not an object.');
    WeightMap := TJSONObject(Root).Find('weight_map');
    if not (WeightMap is TJSONObject) then
      raise EHubError.Create(
        'neuralhfhub: index json has no "weight_map" object.');
    WM := TJSONObject(WeightMap); // #4/#7: cast once, reuse across the loop
    WeightMapCount := WM.Count;
    if WeightMapCount = 0 then
      raise EHubError.Create('neuralhfhub: index "weight_map" is empty.');
    WeightMapMax := WeightMapCount - 1;
    for I := 0 to WeightMapMax do
    begin
      Item := WM.Items[I]; // #7: resolve the getter once per iteration
      if not (Item.JSONType = jtString) then
        raise EHubError.Create('neuralhfhub: index weight_map entry "' +
          WM.Names[I] + '" is not a string.');
      Shards.Add(Item.AsString);
    end;
    ShardsCount := Shards.Count;
    Result := nil;
    SetLength(Result, ShardsCount);
    ShardsMax := ShardsCount - 1;
    for I := 0 to ShardsMax do
      Result[I] := Shards[I];
  finally
    Shards.Free;
    Root.Free;
  end;
end;

function HubIsShardIndexName(const FileName: string): boolean;
const
  csIndexSuffix = '.index.json';
begin
  Result := (Length(FileName) > Length(csIndexSuffix)) and
    (Copy(FileName, Length(FileName) - Length(csIndexSuffix) + 1,
    Length(csIndexSuffix)) = csIndexSuffix);
end;

function HubIndexShardPaths(const IndexFileName,
  IndexJsonText: string): TStringArray;
var
  FolderPrefix: string;
  SlashPos, ShardPos: integer;
begin
  Result := HubShardListFromIndexJson(IndexJsonText);
  FolderPrefix := '';
  for SlashPos := Length(IndexFileName) downto 1 do
    if IndexFileName[SlashPos] = '/' then
    begin
      FolderPrefix := Copy(IndexFileName, 1, SlashPos);
      break;
    end;
  for ShardPos := 0 to High(Result) do
  begin
    Result[ShardPos] := FolderPrefix + Result[ShardPos];
    CheckPathComponent(Result[ShardPos], 'shard name');
  end;
end;

// The whole text of an existing local file; EHubDiskError when unreadable.
function ReadLocalText(const FileName: string): string;
var
  Lines: TStringList;
begin
  Lines := TStringList.Create;
  try
    try
      Lines.LoadFromFile(FileName);
    except
      on E: EStreamError do
        raise EHubDiskError.Create('neuralhfhub: cannot read ' + FileName +
          ' (' + E.Message + ').');
    end;
    Result := Lines.Text;
  finally
    Lines.Free;
  end;
end;

function HubLocalLayoutFiles(const RepoId, Layout: string;
  out IsComplete: boolean; const Revision: string): TStringArray;
var
  LayoutLocalPath: string;
  ShardNames: TStringArray;
  ShardPos: integer;
begin
  Result := nil;
  SetLength(Result, 1);
  Result[0] := Layout;
  LayoutLocalPath := HubLocalPath(RepoId, Layout, Revision);
  IsComplete := FileExists(LayoutLocalPath);
  if not (IsComplete and HubIsShardIndexName(Layout)) then exit;
  try
    ShardNames := HubIndexShardPaths(Layout, ReadLocalText(LayoutLocalPath));
  except
    on EHubError do
    begin
      IsComplete := false;
      exit;
    end;
  end;
  SetLength(Result, Length(ShardNames) + 1);
  for ShardPos := 0 to High(ShardNames) do
  begin
    Result[ShardPos + 1] := ShardNames[ShardPos];
    if not FileExists(HubLocalPath(RepoId, ShardNames[ShardPos], Revision)) then
      IsComplete := false;
  end;
end;

function HubLocalWeightFiles(const RepoId: string;
  const Layouts: array of string; out FileNames: TStringArray;
  const Revision: string): boolean;
var
  LayoutPos: integer;
  IsComplete: boolean;
begin
  for LayoutPos := 0 to High(Layouts) do
  begin
    FileNames := HubLocalLayoutFiles(RepoId, Layouts[LayoutPos], IsComplete,
      Revision);
    if IsComplete then Exit(true);
  end;
  FileNames := nil;
  Result := false;
end;

function HubIsHttpsURL(const URL: string): boolean;
begin
  Result := (LowerCase(Copy(URL, 1, 8)) = 'https://') and (Length(URL) > 8);
end;

function HubResolveSameOrigin(const RequestURL, Location: string;
  out TargetURL: string): boolean;

  function EffectivePort(const URI: TURI): word;
  begin
    Result := URI.Port;
    if Result = 0 then
    begin
      if SameText(URI.Protocol, 'https') then Result := 443
      else Result := 80;
    end;
  end;

var
  RequestURI, TargetURI: TURI;
begin
  TargetURL := Location;
  try
    if (not IsAbsoluteURI(Location)) and
      (not ResolveRelativeURI(RequestURL, Location, TargetURL)) then
      Exit(false);
    RequestURI := ParseURI(RequestURL, false);
    TargetURI := ParseURI(TargetURL, false);
  except
    // a port with too many digits
    on EConvertError do
    begin
      TargetURL := '';
      Exit(false);
    end;
  end;
  Result := SameText(RequestURI.Protocol, TargetURI.Protocol) and
    SameText(RequestURI.Host, TargetURI.Host) and
    (EffectivePort(RequestURI) = EffectivePort(TargetURI));
end;

type
  // Follows redirects without taking the token to another origin.
  // Coded by Claude (AI).
  THubHTTPClient = class(TFPHTTPClient)
  private
    procedure DropTokenOnNewOrigin(Sender: TObject; const RequestURL: string;
      var Location: string);
  public
    constructor Create(AOwner: TComponent); override;
  end;

constructor THubHTTPClient.Create(AOwner: TComponent);
begin
  inherited Create(AOwner);
  OnRedirect := @DropTokenOnNewOrigin;
end;

// fphttpclient sends RequestHeaders again on every hop, so a deleted token
// stays away, also when a later redirect returns to the first origin.
procedure THubHTTPClient.DropTokenOnNewOrigin(Sender: TObject;
  const RequestURL: string; var Location: string);
var
  TargetURL: string;
  HeaderPos: integer;
begin
  if HubResolveSameOrigin(RequestURL, Location, TargetURL) then Exit;
  HeaderPos := IndexOfHeader('Authorization');
  while HeaderPos >= 0 do
  begin
    RequestHeaders.Delete(HeaderPos);
    HeaderPos := IndexOfHeader('Authorization');
  end;
end;

const
  ProgressReportMs = 100;
  ProgressReportBytes = 1048576;
  MaxHeadRedirects = 10;

function HubLocalFileSize(const FileName: string): int64;
var
  Stream: TFileStream;
begin
  try
    Stream := TFileStream.Create(FileName, fmOpenRead or fmShareDenyNone);
  except
    on EStreamError do Exit(-1);
  end;
  try
    Result := Stream.Size;
  finally
    Stream.Free;
  end;
end;

function HubCreateClient(const Token, Endpoint: string): TFPHTTPClient;
var
  UseToken: string;
begin
  UseToken := Token;
  if (UseToken = '') and (Endpoint = HubDefaultEndpoint) then
    UseToken := GetEnvironmentVariable('HF_TOKEN');
  Result := THubHTTPClient.Create(nil);
  Result.AllowRedirect := True;
  Result.MaxRedirects := MaxHeadRedirects;
  Result.IOTimeout := 60000;
  Result.AddHeader('User-Agent', 'neural-api/neuralhfhub');
  if UseToken <> '' then
    Result.AddHeader('Authorization', 'Bearer ' + UseToken);
end;

// Integer value of a header of the last response, -1 when absent or malformed.
function ResponseHeaderInt64(Client: TFPHTTPClient;
  const HeaderName: string): int64;
begin
  Result := StrToInt64Def(Trim(TFPHTTPClient.GetHeader(Client.ResponseHeaders,
    HeaderName)), -1);
end;

constructor THubFetcher.Create(const ARevision: string; const AToken: string);
begin
  inherited Create;
  FEndpoint := HubDefaultEndpoint;
  FRevision := ARevision;
  FToken := AToken;
  FProgress.FileCount := 1;
end;

procedure THubFetcher.SetEndpoint(const AValue: string);
begin
  FEndpoint := AValue;
  while (FEndpoint <> '') and (FEndpoint[Length(FEndpoint)] = '/') do
    SetLength(FEndpoint, Length(FEndpoint) - 1);
end;

function THubFetcher.GetIsCancelled: boolean;
begin
  Result := FCancelState <> 0;
end;

procedure THubFetcher.Cancel;
begin
  InterLockedExchange(FCancelState, 1);
end;

procedure THubFetcher.ReportProgress(BytesReceived, BytesTotal: int64);
var
  IsCancelAsked: boolean;
begin
  FLastReportTick := GetTickCount64;
  FLastReportBytes := BytesReceived;
  if not Assigned(FOnProgress) then Exit;
  FProgress.FileBytesReceived := BytesReceived;
  FProgress.FileBytesTotal := BytesTotal;
  IsCancelAsked := False;
  try
    FOnProgress(Self, FProgress, IsCancelAsked);
  except
    FIsHandlerRaising := True;
    raise;
  end;
  if IsCancelAsked then Cancel;
end;

procedure THubFetcher.RaiseIfCancelled;
begin
  if IsCancelled then
    raise EHubCancelled.Create('neuralhfhub: download cancelled.');
end;

procedure THubFetcher.ClientDataReceived(Sender: TObject;
  const ContentLength, CurrentPos: Int64);
var
  BytesTotal, BytesReceived: int64;
begin
  // CurrentPos also counts header bytes; the part stream counts body bytes.
  if Assigned(FOnProgress) and Assigned(FPartStream) then
  begin
    if ContentLength > 0 then BytesTotal := ContentLength
    else BytesTotal := -1;
    BytesReceived := FPartStream.Position;
    if (BytesTotal <> FProgress.FileBytesTotal) or
      (BytesReceived - FLastReportBytes >= ProgressReportBytes) or
      (GetTickCount64 - FLastReportTick >= ProgressReportMs) then
      ReportProgress(BytesReceived, BytesTotal);
  end;
  if IsCancelled then
    (Sender as TFPHTTPClient).Terminate;
end;

// A file of RepoId through FetchToPath; the token goes along.
function THubFetcher.Fetch(const RepoId, FileName: string; Allow404: boolean;
  out LocalPath: string): boolean;
begin
  RaiseIfCancelled;
  LocalPath := HubLocalPath(RepoId, FileName, FRevision);
  Result := FetchToPath(HubResolveURLAt(FEndpoint, RepoId, FileName, FRevision),
    FileName, LocalPath, Allow404, True);
end;

// Core download of URL into LocalPath (FileName names it in the progress).
// True on success, false on 404 when Allow404; EHubCancelled / EHubError.
function THubFetcher.FetchToPath(const URL, FileName, LocalPath: string;
  Allow404, SendToken: boolean): boolean;
var
  PartPath, CacheDir: string;
  Client: TFPHTTPClient;
  Status: integer;
  BytesWritten, BytesStated: int64;
begin
  RaiseIfCancelled;
  FIsHandlerRaising := False;
  FProgress.FileName := FileName;
  if (not FForceDownload) and FileExists(LocalPath) then
  begin
    // cache hit: no network at all
    if Assigned(FOnProgress) then
    begin
      BytesWritten := Max(0, HubLocalFileSize(LocalPath));
      ReportProgress(BytesWritten, BytesWritten);
    end;
    RaiseIfCancelled;
    Exit(True);
  end;
  ReportProgress(0, -1);
  RaiseIfCancelled;
  CacheDir := ExtractFileDir(LocalPath);
  // DirectoryExists: another thread may have created it meanwhile
  if (not ForceDirectories(CacheDir)) and (not DirectoryExists(CacheDir)) then
    raise EHubDiskError.Create('neuralhfhub: cannot create cache directory ' +
      CacheDir + '.');
  PartPath := LocalPath + '.part';
  if SendToken then Client := HubCreateClient(FToken, FEndpoint)
  else Client := HubCreateClient('', '');
  try
    Client.OnDataReceived := @ClientDataReceived;
    try
      FPartStream := TFileStream.Create(PartPath, fmCreate);
    except
      on E: EStreamError do
        raise EHubDiskError.Create('neuralhfhub: cannot create ' + PartPath +
          ' (' + E.Message + ').');
    end;
    try
      try
        Client.Get(URL, FPartStream);
        Status := Client.ResponseStatusCode;
      except
        on E: Exception do
        begin
          Status := Client.ResponseStatusCode;
          FreeAndNil(FPartStream);
          DeleteFile(PartPath);
          if FIsHandlerRaising then raise;
          RaiseIfCancelled;
          if (Status = 404) and Allow404 then Exit(False);
          if E is EStreamError then
            raise EHubDiskError.Create('neuralhfhub: writing ' + PartPath +
              ' failed: ' + E.Message);
          // Status 0: no HTTP answer (refused, timed out, cut off).
          raise EHubError.CreateStatus('neuralhfhub: GET ' + URL + ' failed' +
            ' (HTTP ' + IntToStr(Status) + '): ' + E.Message, Status);
        end;
      end;
      BytesWritten := FPartStream.Size;
    finally
      FreeAndNil(FPartStream);
    end;
    BytesStated := ResponseHeaderInt64(Client, 'Content-Length');
  finally
    Client.Free;
  end;
  if IsCancelled or (Status <> 200) then
  begin
    DeleteFile(PartPath);
    RaiseIfCancelled;
    if (Status = 404) and Allow404 then Exit(False);
    raise EHubError.CreateStatus('neuralhfhub: GET ' + URL +
      ' returned HTTP ' + IntToStr(Status) + '.', Status);
  end;
  if (BytesStated >= 0) and (BytesWritten <> BytesStated) then
  begin
    DeleteFile(PartPath);
    raise EHubError.CreateStatus('neuralhfhub: GET ' + URL +
      ' was truncated (' + IntToStr(BytesWritten) + ' of ' +
      IntToStr(BytesStated) + ' bytes).', HubStatusConnection);
  end;
  if FForceDownload and FileExists(LocalPath) then
    DeleteFile(LocalPath);
  if not RenameFile(PartPath, LocalPath) then
  begin
    DeleteFile(PartPath);
    raise EHubDiskError.Create('neuralhfhub: cannot rename ' + PartPath +
      ' to ' + LocalPath + '.');
  end;
  ReportProgress(BytesWritten, BytesWritten);
  RaiseIfCancelled;
  Result := True;
end;

function THubFetcher.FetchFile(const RepoId, FileName: string): string;
begin
  FProgress.FileIndex := 0;
  FProgress.FileCount := 1;
  Fetch(RepoId, FileName, False, Result);
end;

function THubFetcher.TryFetchFile(const RepoId, FileName: string;
  out LocalPath: string): boolean;
begin
  FProgress.FileIndex := 0;
  FProgress.FileCount := 1;
  Result := Fetch(RepoId, FileName, True, LocalPath);
end;

function THubFetcher.FetchFiles(const RepoId: string;
  const FileNames: array of string): string;
var
  FilePos, MaxFilePos: integer;
  LocalPath: string;
begin
  Result := SnapshotDir(RepoId, FRevision);
  MaxFilePos := High(FileNames);
  // reject a bad name before any download starts
  for FilePos := 0 to MaxFilePos do
    HubLocalPath(RepoId, FileNames[FilePos], FRevision);
  FProgress.FileCount := Length(FileNames);
  for FilePos := 0 to MaxFilePos do
  begin
    FProgress.FileIndex := FilePos;
    Fetch(RepoId, FileNames[FilePos], False, LocalPath);
  end;
end;

function THubFetcher.RemoteFileSize(const RepoId, FileName: string): int64;
var
  URL, Location, NextURL: string;
  Client: TFPHTTPClient;
  Hop, Status: integer;
begin
  URL := HubResolveURLAt(FEndpoint, RepoId, FileName, FRevision);
  Client := HubCreateClient(FToken, FEndpoint);
  try
    // redirects by hand: the size may be in a redirect's own headers
    Client.AllowRedirect := False;
    for Hop := 0 to MaxHeadRedirects do
    begin
      try
        Client.HTTPMethod('HEAD', URL, nil, [200, 301, 302, 303, 307, 308]);
      except
        on E: Exception do
          raise EHubError.Create('neuralhfhub: HEAD ' + URL + ' failed' +
            ' (HTTP ' + IntToStr(Client.ResponseStatusCode) + '): ' +
            E.Message);
      end;
      Result := ResponseHeaderInt64(Client, 'X-Linked-Size');
      if Result >= 0 then Exit;
      Status := Client.ResponseStatusCode;
      if Status = 200 then
        Exit(ResponseHeaderInt64(Client, 'Content-Length'));
      Location := TFPHTTPClient.GetHeader(Client.ResponseHeaders, 'Location');
      if Location = '' then
        raise EHubError.Create('neuralhfhub: HEAD ' + URL + ' returned HTTP ' +
          IntToStr(Status) + ' without Location.');
      // another origin must not see the token
      if not HubResolveSameOrigin(URL, Location, NextURL) then Exit(-1);
      URL := NextURL;
    end;
    raise EHubError.Create('neuralhfhub: HEAD ' + URL + ' exceeded ' +
      IntToStr(MaxHeadRedirects) + ' redirects.');
  finally
    Client.Free;
  end;
end;

// Shared body of HubFetchFile and HubTryFetchFile: one temporary fetcher.
function FetchWithTemporaryFetcher(const RepoId, FileName, Revision,
  Token: string; ForceDownload, Allow404: boolean;
  out LocalPath: string): boolean;
var
  Fetcher: THubFetcher;
begin
  Fetcher := THubFetcher.Create(Revision, Token);
  try
    Fetcher.ForceDownload := ForceDownload;
    Result := Fetcher.Fetch(RepoId, FileName, Allow404, LocalPath);
  finally
    Fetcher.Free;
  end;
end;

function HubFetchFile(const RepoId, FileName: string;
  const Revision: string; const Token: string;
  ForceDownload: boolean): string;
begin
  FetchWithTemporaryFetcher(RepoId, FileName, Revision, Token, ForceDownload,
    False, Result);
end;

function HubTryFetchFile(const RepoId, FileName: string;
  out LocalPath: string; const Revision: string;
  const Token: string; ForceDownload: boolean): boolean;
begin
  Result := FetchWithTemporaryFetcher(RepoId, FileName, Revision, Token,
    ForceDownload, True, LocalPath);
end;

function THubFetcher.FetchModel(const RepoId: string): string;
var
  TokenizerPath: string;
begin
  // config.json is mandatory: every importer needs it and every HF model
  // repo has one. A missing config is a hard error (bad repo id / gating).
  Result := ExtractFileDir(FetchFile(RepoId, HubConfigFileName));
  // tokenizer.json is optional (e.g. older SentencePiece-only repos).
  TryFetchFile(RepoId, HubTokenizerJsonFileName, TokenizerPath);
  FetchWeights(RepoId, HubModelWeightLayouts);
end;

function THubFetcher.FetchWeights(const RepoId: string;
  const Layouts: array of string): string;
var
  LayoutPos: integer;
  TriedText: string;
  NoWeights: EHubNoWeights;
begin
  TriedText := '';
  for LayoutPos := 0 to High(Layouts) do
  begin
    if TryFetchFile(RepoId, Layouts[LayoutPos], Result) then
    begin
      // The importers' sharded readers take the index path directly.
      if HubIsShardIndexName(Layouts[LayoutPos]) then
        FetchFiles(RepoId, HubIndexShardPaths(Layouts[LayoutPos],
          ReadLocalText(Result)));
      exit;
    end;
    if TriedText <> '' then TriedText := TriedText + ', ';
    TriedText := TriedText + Layouts[LayoutPos];
  end;
  NoWeights := EHubNoWeights.CreateStatus('neuralhfhub: no weights found in "' +
    RepoId + '" - tried ' + TriedText + '.', 404);
  SetLength(NoWeights.TriedNames, Length(Layouts));
  for LayoutPos := 0 to High(Layouts) do
    NoWeights.TriedNames[LayoutPos] := Layouts[LayoutPos];
  raise NoWeights;
end;

function THubFetcher.FetchURL(const URL, RepoId, FileName: string): string;
begin
  Result := HubLocalPath(RepoId, FileName, FRevision);
  FetchURLToPath(URL, FileName, Result);
end;

procedure THubFetcher.FetchURLToPath(const URL, FileName, LocalPath: string);
begin
  // http only below Endpoint: a test server stands in for the real host.
  if not HubIsHttpsURL(URL) and (Pos(FEndpoint + '/', URL) <> 1) then
    raise EHubError.Create('neuralhfhub: "' + URL + '" is not an https URL.');
  FProgress.FileIndex := 0;
  FProgress.FileCount := 1;
  FetchToPath(URL, FileName, LocalPath, False, False);
end;

function HubFetchModel(const RepoId: string; const Revision: string;
  const Token: string): string;
var
  Fetcher: THubFetcher;
begin
  Fetcher := THubFetcher.Create(Revision, Token);
  try
    Result := Fetcher.FetchModel(RepoId);
  finally
    Fetcher.Free;
  end;
end;

end.
