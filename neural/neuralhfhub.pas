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
//   * resolve/ URLs redirect to the CDN, so AllowRedirect is on.
//   * Downloads go to "<name>.part" first and are renamed only on
//     success, so an interrupted or cancelled download never poisons the
//     cache. Two concurrent fetches of one file share that part file and
//     are not supported: the caller must serialize them.
//   * THubFetcher fetches single files or a list of files of one repo,
//     with a throttled progress callback and cancel from any thread.
//   * 404s on OPTIONAL files (tokenizer.json, model.safetensors when the
//     checkpoint is sharded) are handled via HubTryFetchFile; everything
//     else raises EHubError with the HTTP status.

unit neuralhfhub;

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils;

const
  HubDefaultEndpoint = 'https://huggingface.co';
  // File names of a Hub model repo that HubFetchModel and the importers read.
  HubConfigFileName = 'config.json';
  HubTokenizerJsonFileName = 'tokenizer.json';
  HubSafeTensorsFileName = 'model.safetensors';

type
  EHubError = class(Exception);
  // Raised by THubFetcher after a cancel (THubFetcher.Cancel or the
  // OnProgress Cancel parameter).
  EHubCancelled = class(EHubError);

  TStringArray = array of string;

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
    // Size in bytes from HEAD: X-Linked-Size, else a 200's Content-Length;
    // -1 when unknown (incl. cross-host redirects). Raises EHubError.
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
// {cache}/{repo}/{rev}/{file} -- where HubFetchFile will put the file.
function HubLocalPath(const RepoId, FileName: string;
  const Revision: string = 'main'): string;
// Parses a model.safetensors.index.json (or pytorch_model.bin.index.json -
// same layout) TEXT and returns the unique shard file names referenced by
// its "weight_map", sorted. Raises EHubError on malformed input.
function HubShardListFromIndexJson(const IndexJsonText: string): TStringArray;

// ---- downloads -------------------------------------------------------------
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
  fphttpclient, opensslsockets, uriparser, fpjson, jsonparser;

var
  CacheDirOverride: string = '';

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

// {Endpoint}/{repo}/resolve/{rev}/{file}
function ResolveURLAt(const Endpoint, RepoId, FileName,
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
  Result := ResolveURLAt(HubDefaultEndpoint, RepoId, FileName, Revision);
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
    SetLength(Result, ShardsCount);
    ShardsMax := ShardsCount - 1;
    for I := 0 to ShardsMax do
      Result[I] := Shards[I];
  finally
    Shards.Free;
    Root.Free;
  end;
end;

const
  ProgressReportMs = 100;
  ProgressReportBytes = 1048576;
  MaxHeadRedirects = 10;

// Size of an existing local file in bytes (exact name, no wildcards).
function LocalFileSize(const FileName: string): int64;
var
  Stream: TFileStream;
begin
  Stream := TFileStream.Create(FileName, fmOpenRead or fmShareDenyNone);
  try
    Result := Stream.Size;
  finally
    Stream.Free;
  end;
end;

// HTTP client with redirects, timeout and user agent. Sends Token, or
// HF_TOKEN when Endpoint is the Hub itself. The caller frees it.
function CreateHubClient(const Token, Endpoint: string): TFPHTTPClient;
var
  UseToken: string;
begin
  UseToken := Token;
  if (UseToken = '') and (Endpoint = HubDefaultEndpoint) then
    UseToken := GetEnvironmentVariable('HF_TOKEN');
  Result := TFPHTTPClient.Create(nil);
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

// Core download. Returns true on success, false on 404 when Allow404,
// raises EHubCancelled on cancel and EHubError otherwise.
function THubFetcher.Fetch(const RepoId, FileName: string; Allow404: boolean;
  out LocalPath: string): boolean;
var
  URL, PartPath, CacheDir: string;
  Client: TFPHTTPClient;
  Status: integer;
  BytesWritten, BytesStated: int64;
begin
  RaiseIfCancelled;
  FIsHandlerRaising := False;
  FProgress.FileName := FileName;
  LocalPath := HubLocalPath(RepoId, FileName, FRevision);
  if (not FForceDownload) and FileExists(LocalPath) then
  begin
    // cache hit: no network at all
    if Assigned(FOnProgress) then
    begin
      BytesWritten := LocalFileSize(LocalPath);
      ReportProgress(BytesWritten, BytesWritten);
    end;
    RaiseIfCancelled;
    Exit(True);
  end;
  ReportProgress(0, -1);
  RaiseIfCancelled;
  URL := ResolveURLAt(FEndpoint, RepoId, FileName, FRevision);
  CacheDir := ExtractFileDir(LocalPath);
  // DirectoryExists: another thread may have created it meanwhile
  if (not ForceDirectories(CacheDir)) and (not DirectoryExists(CacheDir)) then
    raise EHubError.Create('neuralhfhub: cannot create cache directory ' +
      CacheDir + '.');
  PartPath := LocalPath + '.part';
  Client := CreateHubClient(FToken, FEndpoint);
  try
    Client.OnDataReceived := @ClientDataReceived;
    FPartStream := TFileStream.Create(PartPath, fmCreate);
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
          raise EHubError.Create('neuralhfhub: GET ' + URL + ' failed' +
            ' (HTTP ' + IntToStr(Status) + '): ' + E.Message);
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
    raise EHubError.Create('neuralhfhub: GET ' + URL +
      ' returned HTTP ' + IntToStr(Status) + '.');
  end;
  if (BytesStated >= 0) and (BytesWritten <> BytesStated) then
  begin
    DeleteFile(PartPath);
    raise EHubError.Create('neuralhfhub: GET ' + URL + ' was truncated (' +
      IntToStr(BytesWritten) + ' of ' + IntToStr(BytesStated) + ' bytes).');
  end;
  if FForceDownload and FileExists(LocalPath) then
    DeleteFile(LocalPath);
  if not RenameFile(PartPath, LocalPath) then
  begin
    DeleteFile(PartPath);
    raise EHubError.Create('neuralhfhub: cannot rename ' + PartPath +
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
  URL := ResolveURLAt(FEndpoint, RepoId, FileName, FRevision);
  Client := CreateHubClient(FToken, FEndpoint);
  try
    // redirects by hand: a cross-host CDN must not see the token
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
      if not IsAbsoluteURI(Location) then
      begin
        if not ResolveRelativeURI(URL, Location, NextURL) then
          raise EHubError.Create('neuralhfhub: HEAD ' + URL +
            ' returned an unusable Location "' + Location + '".');
      end
      else if SameText(ParseURI(Location).Host, ParseURI(URL).Host) then
        NextURL := Location
      else
        Exit(-1);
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
  ConfigPath, WeightsPath, IndexPath: string;

  // Downloads every shard referenced by an already-fetched index json
  // (model.safetensors.index.json / pytorch_model.bin.index.json - the
  // importers' sharded readers take the index path directly).
  procedure FetchIndexShards(const pIndexPath: string);
  var
    IndexText: TStringList;
  begin
    IndexText := TStringList.Create;
    try
      IndexText.LoadFromFile(pIndexPath);
      FetchFiles(RepoId, HubShardListFromIndexJson(IndexText.Text));
    finally
      IndexText.Free;
    end;
  end;

begin
  // config.json is mandatory: every importer needs it and every HF model
  // repo has one. A missing config is a hard error (bad repo id / gating).
  ConfigPath := FetchFile(RepoId, HubConfigFileName);
  Result := ExtractFileDir(ConfigPath);
  // tokenizer.json is optional (e.g. older SentencePiece-only repos).
  TryFetchFile(RepoId, HubTokenizerJsonFileName, WeightsPath);
  // Weights, in preference order: single-file model.safetensors, the
  // sharded safetensors index + its shards, the torch.save
  // pytorch_model.bin, then the sharded .bin index + its shards.
  if TryFetchFile(RepoId, HubSafeTensorsFileName, WeightsPath) then
    exit;
  if TryFetchFile(RepoId, 'model.safetensors.index.json', IndexPath) then
  begin
    FetchIndexShards(IndexPath);
    exit;
  end;
  if TryFetchFile(RepoId, 'pytorch_model.bin', WeightsPath) then
    exit;
  if TryFetchFile(RepoId, 'pytorch_model.bin.index.json', IndexPath) then
  begin
    FetchIndexShards(IndexPath);
    exit;
  end;
  raise EHubError.Create('neuralhfhub: no weights found in "' + RepoId +
    '" - tried model.safetensors, model.safetensors.index.json, ' +
    'pytorch_model.bin and pytorch_model.bin.index.json.');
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
