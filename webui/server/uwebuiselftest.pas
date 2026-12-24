unit uwebuiselftest;

(*
uwebuiselftest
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

// uwebuiselftest -- the offline checks of WebUIServer --selftest (no
// checkpoint, no internet): options, paths, jobs, the slot, the HTTP server
// on a loopback port, the catalogue, chat, outputs, speech, music, image and
// uploads.

{$mode objfpc}{$H+}
{$WARN SYMBOL_PLATFORM OFF}

interface

// Runs the checks of Sections (csWebUISelfTestSections; none: all), prints PASS/
// FAIL/SKIP lines, then SELFTEST OK or FAILED; returns the number of failures.
function RunWebUISelfTest(const Sections: array of string): integer;

implementation

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF}
  nccommand, neuralpretrained, neuralhftokenizer, Types, Classes, SysUtils, StrUtils, Math,
  SyncObjs, fpjson, jsonparser,
  sockets, ssockets, fphttpclient, fphttpserver, neuralhfhub, neuralchathttp,
  neuralchat, neuralchatengine, neuralmusicgensession, neuralimageresize, uwebuioptions, uwebuijobs,
  uwebuihttp, uwebuidebug, uwebuicheckpoints, uwebuichat, uwebuioutputs,
  neuralaudio, uwebuispeech, uwebuimusic, uwebuisynth, uwebuisynthstudio, neuralsynthedit, neuralsynthvariations, uwebuiimage, uwebuiaddedmodels, uwebuiuploads,
  uwebuiupscale, uwebuitranscribe, uwebuicutout, uwebuidatasets,
  uwebuiclassifiers, uwebuiclassify, uwebuiclassifiercheck, uwebuiffmpeg, uwebuivideo, uwebuihubdatasets,
  uwebuidatasetcatalogue, uwebuidatasetimports, uwebuipicturetransform,
  uwebuinetworks, uwebuicoder, ncbackend, ncfiles, neuralthread, md5,
  neuralvolume, neuralnetwork, neuraldecode, neuraldatasets, FPImage,
  FPReadPNG, FPWritePNG, FPWriteJPEG, FPWriteBMP, FPWritePNM, FPWritePCX,
  paszlib;

type
  // Hands out the engine of the loaded chat checkpoint, which only the compute
  // lane may ask for. The caller uses it while no job runs.
  TChatEngineProbeJob = class(TWebUIJob)
  private
    FSlot: TWebUICheckpointSlot;
  protected
    procedure Execute(); override;
  public
    Engine: TChatEngine;
    constructor Create(ASlot: TWebUICheckpointSlot);
  end;

  // Records how many probe jobs of each lane run at the same moment.
  TProbeJob = class(TWebUIJob)
  private
    FDurationMs: integer;
  protected
    procedure Execute(); override;
  public
    constructor Create(ALane: TWebUIJobLane; ADurationMs: integer);
  end;

  // Logs its creation and its unload into SlotEventLog.
  TDummyCheckpoint = class(TWebUILoadedCheckpoint)
  private
    FIsLoaded: boolean;
  public
    constructor Create(const AId, ADisplayName: string);
    procedure Unload(); override;
  end;

  TDummyCheckpointFactory = class(TObject)
  public
    FailNext: boolean;
    LastJob: TWebUIJob;
    function Build(Job: TWebUIJob; const CheckpointId: string):
      TWebUILoadedCheckpoint;
  end;

  // Runs the checkpoint slot checks on the compute lane, the slot's thread.
  TSlotCheckJob = class(TWebUIJob)
  protected
    procedure Execute(); override;
  public
    Slot: TWebUICheckpointSlot;
    Factory: TDummyCheckpointFactory;
  end;

  // Waits on its cancel target; returns normally once it was called.
  TCancelTargetJob = class(TWebUIJob)
  private
    FStopped: longint;
    procedure StopWaiting();
  protected
    procedure Execute(); override;
  public
    TargetCalls: longint;
    Executed: boolean;
    constructor Create();
  end;

  // Another thread waiting on the same job.
  TJobWaiterThread = class(TThread)
  protected
    procedure Execute(); override;
  public
    Job: TWebUIJob;
    WaitPassed: boolean;
  end;

  TServerThread = class(TThread)
  public
    Server: TChatHTTPServer;
    RunError: string;
  protected
    procedure Execute(); override;
  end;

  // One HttpCall on its own thread, for a request that waits on a job.
  THttpCallThread = class(TThread)
  protected
    procedure Execute(); override;
  public
    Method, URL, RequestBody: string;
    Code: integer;
    ReplyText: string;
    constructor Create(const AMethod, AURL, ARequestBody: string);
  end;

  // A stand-in for huggingface.co on 127.0.0.1: serves FakeHubBody's files
  // under /<repo>/resolve/main/ and /__url/<host>/<path> (TestHubURL),
  // FakeHubAddedAnswer's model information and files of hubtest/*, and
  // FakeHubDatasetAnswer's dataset viewer of hubdata/*.
  TFakeHubThread = class(TThread)
  private
    FServer: TChatHTTPServer;
    FIsStopRequested: boolean;
    FLock: TCriticalSection;
    FServedPaths: TStringList;
    FWaitingPictures: integer;
    FBatchReady: TEvent;
    procedure SendCutFile(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse);
    procedure ServerIdle(Sender: TObject);
    procedure ServerRequest(Sender: TObject;
      var ARequest: TFPHTTPConnectionRequest;
      var AResponse: TFPHTTPConnectionResponse);
  protected
    procedure Execute(); override;
  public
    // Holds slow.bin or the first red picture until the test releases it.
    SlowGate: TEvent;
    // Likewise the model information of hubtest/slow, and the weights of
    // hubtest/Chat-One.
    InspectGate, DownloadGate: TEvent;
    // Holds the second half of cut.bin, the file with an ETag.
    CutGate: TEvent;
    // 'Range|If-Range' of each GET of cut.bin; read it while none runs.
    CutRanges: TStringList;
    // Where hubtest/unreachable redirects: a port nothing listens on.
    ClosedURL: string;
    constructor Create(APort: word);
    destructor Destroy; override;
    procedure Stop();
    // How many GETs Path (the URL path) got.
    function ServedCount(const Path: string): integer;
  end;

  // A TWebUICheckpointLoader that signals Entered, then waits for Gate.
  TBlockingLoader = class(TObject)
  public
    Entered, Gate: TEvent;
    LoadedDirs: TStringArray;
    constructor Create;
    destructor Destroy; override;
    function Load(Job: TWebUIJob; const Local: TWebUICheckpointLocal):
      TWebUILoadedCheckpoint;
  end;

  // Loads LoadId through BeginCheckpointLoad on the compute lane.
  TLoadAsJob = class(TWebUIJob)
  protected
    procedure Execute(); override;
  public
    LoadId: string;
    Catalogue: TWebUICheckpointCatalogue;
    Slot: TWebUICheckpointSlot;
    Loader: TBlockingLoader;
  end;

var
  Failures: integer;
  Skips: integer;
  ProbeLock: TCriticalSection;
  ProbeRunning: array[TWebUIJobLane] of integer;
  ProbeMaxRunning: array[TWebUIJobLane] of integer;
  ProbeLanesOverlapped: boolean;
  SlotEventLog: TStringList;

// One PASS/FAIL line; any thread (the slot checks run on the compute lane).
procedure Check(Condition: boolean; const What: string);
begin
  if Condition then WriteLn('PASS: ', What)
  else
  begin
    WriteLn('FAIL: ', What);
    InterLockedIncrement(Failures);
  end;
  // Whole lines: the server's connection threads log errors to the console.
  Flush(Output);
end;

// One SKIP line: a check this platform cannot run; neither pass nor failure.
procedure Skip(const What, Reason: string);
begin
  WriteLn('SKIP: ', What, ' (', Reason, ')');
  InterLockedIncrement(Skips);
  Flush(Output);
end;

// True when SetFileMode can lock this program out of a file (Unix, not root);
// else prints the SKIP line of the check What.
function CanDenyFileAccess(const What: string): boolean;
begin
  {$IFDEF UNIX}
  Result := fpGetUID() <> 0;
  if not Result then Skip(What, 'root reads and writes any file');
  {$ELSE}
  Result := false;
  Skip(What, 'needs chmod');
  {$ENDIF}
end;

// chmod Path to the octal Mode on Unix; nothing elsewhere (CanDenyFileAccess).
procedure SetFileMode(const Path: string; Mode: integer);
begin
  {$IFDEF UNIX}
  fpChmod(Path, Mode);
  {$ENDIF}
end;

constructor TChatEngineProbeJob.Create(ASlot: TWebUICheckpointSlot);
begin
  inherited Create('probe', 'Engine probe', wjlCompute);
  FSlot := ASlot;
end;

procedure TChatEngineProbeJob.Execute();
begin
  Engine := (FSlot.Current as TWebUIChatCheckpoint).Engine;
end;

constructor TProbeJob.Create(ALane: TWebUIJobLane; ADurationMs: integer);
begin
  inherited Create('probe', 'Probe', ALane);
  FDurationMs := ADurationMs;
end;

procedure TProbeJob.Execute();
var
  StartTick: QWord;
  OtherLane: TWebUIJobLane;
begin
  if Lane = wjlCompute then OtherLane := wjlDownload else OtherLane := wjlCompute;
  ProbeLock.Enter;
  try
    Inc(ProbeRunning[Lane]);
    if ProbeRunning[Lane] > ProbeMaxRunning[Lane] then
      ProbeMaxRunning[Lane] := ProbeRunning[Lane];
  finally
    ProbeLock.Leave;
  end;
  try
    StartTick := GetTickCount64();
    while (GetTickCount64() - StartTick < QWord(FDurationMs)) and
      not CancelRequested do
    begin
      ProbeLock.Enter;
      try
        if ProbeRunning[OtherLane] > 0 then ProbeLanesOverlapped := true;
      finally
        ProbeLock.Leave;
      end;
      Sleep(10);
    end;
  finally
    ProbeLock.Enter;
    try
      Dec(ProbeRunning[Lane]);
    finally
      ProbeLock.Leave;
    end;
  end;
end;

constructor TDummyCheckpoint.Create(const AId, ADisplayName: string);
begin
  inherited Create(AId, ADisplayName);
  FIsLoaded := true;
  SlotEventLog.Add('load ' + AId);
end;

procedure TDummyCheckpoint.Unload();
begin
  if FIsLoaded then SlotEventLog.Add('unload ' + Id);
  FIsLoaded := false;
end;

function TDummyCheckpointFactory.Build(Job: TWebUIJob;
  const CheckpointId: string): TWebUILoadedCheckpoint;
begin
  SlotEventLog.Add('factory ' + CheckpointId);
  LastJob := Job;
  Job.AddPhase('Loading ' + CheckpointId);
  if FailNext then
  begin
    FailNext := false;
    raise Exception.Create('dummy load failure');
  end;
  Result := TDummyCheckpoint.Create(CheckpointId, UpperCase(CheckpointId));
end;

procedure TSlotCheckJob.Execute();
var
  First: TWebUILoadedCheckpoint;
  Snapshot: TJSONObject;
  LoadFailed: boolean;
  Defaults: TWebUIEngineSettingValues;
begin
  Defaults := WebUIDefaultEngineSettings();
  Snapshot := Slot.SnapshotJSON();
  Check((Snapshot.Get('state', '') = 'empty') and
    (Snapshot.Find('id') is TJSONNull), 'slot: starts empty (id null)');
  Snapshot.Free;
  First := Slot.EnsureLoaded(Self, 'a', @Factory.Build, Defaults, []);
  Check((First.Id = 'a') and (Slot.Current = First) and
    (Slot.LastUnloadedName = '') and (Factory.LastJob = Self),
    'slot: EnsureLoaded builds the first checkpoint; the factory gets the running job');
  Check(Slot.EnsureLoaded(Self, 'a', @Factory.Build, Defaults, []) = First,
    'slot: EnsureLoaded of the loaded id reuses it without the factory');
  Slot.EnsureLoaded(Self, 'b', @Factory.Build, Defaults, []);
  Check(SlotEventLog.CommaText = '"factory a","load a","unload a","factory b","load b"',
    'slot: the previous checkpoint is unloaded before the next is built (' +
    SlotEventLog.CommaText + ')');
  Check(PhaseLines() = '"Loading a","Unloaded A","Loading b"',
    'slot: phases log "Unloaded A" before "Loading b" (' + PhaseLines() + ')');
  Check(Slot.LastUnloadedName = 'A', 'slot: LastUnloadedName names it');
  Snapshot := Slot.SnapshotJSON();
  Check((Snapshot.Get('state', '') = 'loaded') and (Snapshot.Get('id', '') = 'b')
    and (Snapshot.Get('name', '') = 'B'), 'slot: snapshot {loaded, b, B}');
  Snapshot.Free;
  SlotEventLog.Clear;
  Factory.FailNext := true;
  LoadFailed := false;
  try
    Slot.EnsureLoaded(Self, 'c', @Factory.Build, Defaults, []);
  except
    LoadFailed := true;
  end;
  Snapshot := Slot.SnapshotJSON();
  Check(LoadFailed and (Slot.Current = nil) and
    (SlotEventLog.CommaText = '"unload b","factory c"') and
    (Snapshot.Get('state', '') = 'empty'),
    'slot: a failed load leaves the slot empty after unloading the old one');
  Snapshot.Free;
  Slot.EnsureLoaded(Self, 'd', @Factory.Build, Defaults, []);
  Slot.Unload();
  Check((Slot.Current = nil) and (SlotEventLog[SlotEventLog.Count - 1] = 'unload d'),
    'slot: Unload frees the loaded checkpoint');
  // Left loaded on purpose: the job system's destructor must unload it.
  Slot.EnsureLoaded(Self, 'e', @Factory.Build, Defaults, []);
end;

constructor TCancelTargetJob.Create();
begin
  inherited Create('probe', 'Cancel target', wjlCompute);
end;

procedure TCancelTargetJob.StopWaiting();
begin
  InterLockedIncrement(TargetCalls);
  InterLockedExchange(FStopped, 1);
end;

procedure TCancelTargetJob.Execute();
var
  StartTick: QWord;
begin
  Executed := true;
  SetCancelTarget(@StopWaiting);
  try
    StartTick := GetTickCount64();
    while (InterLockedExchangeAdd(FStopped, 0) = 0) and
      (GetTickCount64() - StartTick < 5000) do
      Sleep(5);
  finally
    ClearCancelTarget();
  end;
end;

procedure TJobWaiterThread.Execute();
begin
  WaitPassed := Job.WaitUntilFinished(5000);
end;

procedure TServerThread.Execute();
begin
  try
    Server.Active := true;
  except
    on E: Exception do RunError := E.ClassName + ': ' + E.Message;
  end;
end;

const
  csFakeHubPrefix = '/test/fake/resolve/main/';
  csFakeHubSlowFile = 'slow.bin';
  csFakeHubCutPath = '/test/cut/resolve/main/cut.bin';
  csFakeHubCutBytes = 200000;

// The body the fake Hub serves for a URL path; '' = 404.
function FakeHubBody(const Path: string): string;
begin
  if (Path = csFakeHubPrefix + 'config.json') or
    (Path = '/test/fake2/resolve/main/config.json') or
    (Path = '/test/cut/resolve/main/config.json') then Result := '{}'
  else if Path = csFakeHubPrefix + 'a.bin' then Result := StringOfChar('a', 100000)
  else if Path = csFakeHubPrefix + csFakeHubSlowFile then
    Result := StringOfChar('s', 200000)
  else if Path = csFakeHubPrefix + 'unet/w.safetensors' then
    Result := StringOfChar('w', 50000)
  else if Path = '/test/fake2/resolve/main/voices/af_heart.pt' then
    Result := StringOfChar('v', 1000)
  else if Path = '/__url/example.invalid/dict.json' then Result := '{"word": 1}'
  else Result := '';
end;

const
  csFakeLlamaConfig = '{"model_type":"llama"}';
  csFakeShardIndex = '{"weight_map":{"a":"model-00001-of-00002.safetensors",' +
    '"b":"model-00002-of-00002.safetensors"}}';

// The model information the fake Hub gives for a repository: Id, the fields
// in Extra (JSON text after a comma) and siblings Files ("name=size").
function FakeHubInfo(const Id, Extra: string; const Files: array of string):
  string;
var
  FilePos: integer;
  Siblings: string;
begin
  Siblings := '';
  for FilePos := 0 to High(Files) do
  begin
    if Siblings <> '' then Siblings := Siblings + ',';
    Siblings := Siblings + Format('{"rfilename":"%s","size":%s}', [Copy(Files[FilePos],
      1, Pos('=', Files[FilePos]) - 1), Copy(Files[FilePos],
      Pos('=', Files[FilePos]) + 1, MaxInt)]);
  end;
  Result := '{"id":"' + Id + '","siblings":[' + Siblings + ']';
  if Extra <> '' then Result := Result + ',' + Extra;
  Result := Result + '}';
end;

// The fake Hub's answer for hubtest/* (model information without the query,
// and files); Code 0 = not one of them.
function FakeHubAddedAnswer(const Path: string; out Code: integer): string;
const
  csInfo = '/api/models/';
var
  Repo: string;
begin
  Code := 200;
  Result := '';
  Repo := LowerCase(Copy(Path, Length(csInfo) + 1, MaxInt));
  if Copy(Path, 1, Length(csInfo)) <> csInfo then Repo := '';
  if Repo = 'hubtest/chat-one' then
    Result := FakeHubInfo('hubtest/Chat-One', '"gated":false,"pipeline_tag":' +
      '"text-generation","cardData":{"license":"apache-2.0"}', ['config.json=22',
      'model.safetensors=3000', 'tokenizer.json=2', 'tokenizer_config.json=2',
      'generation_config.json=2', 'README.md=5'])
  else if Repo = 'hubtest/chat-sharded/revision/v1' then
    Result := FakeHubInfo('hubtest/chat-sharded', '"gated":false,"tags":' +
      '["text-generation","license:llama3.2"]', ['config.json=22',
      'model.safetensors.index.json=' + IntToStr(Length(csFakeShardIndex)),
      'model-00001-of-00002.safetensors=1000',
      'model-00002-of-00002.safetensors=2000', 'tokenizer.json=2',
      'chat_template.jinja=5'])
  else if Repo = 'hubtest/no-licence' then
    Result := FakeHubInfo('hubtest/no-licence', '', ['config.json=22',
      'model.safetensors=10', 'tokenizer.json=2'])
  else if Repo = 'hubtest/shipped' then
    Result := FakeHubInfo('hubtest/Shipped', '"cardData":{"license":"mit"}',
      ['config.json=22', 'model.safetensors=10', 'tokenizer.json=2'])
  else if Repo = 'hubtest/gated' then
    Result := FakeHubInfo('hubtest/gated', '"gated":"manual","cardData":' +
      '{"license":"gemma"}', ['config.json=22', 'model.safetensors=10',
      'tokenizer.json=2'])
  else if Repo = 'hubtest/neox' then
    Result := FakeHubInfo('hubtest/neox', '', ['config.json=26',
      'model.safetensors=10', 'tokenizer.json=2'])
  else if Repo = 'hubtest/gguf-only' then
    Result := FakeHubInfo('hubtest/gguf-only', '', ['model-q4.gguf=10',
      'README.md=5'])
  else if Repo = 'hubtest/pth-only' then
    Result := FakeHubInfo('hubtest/pth-only', '', ['config.json=22',
      'consolidated.pth=10', 'tokenizer.json=2'])
  else if Repo = 'hubtest/diffusion' then
    Result := FakeHubInfo('hubtest/diffusion', '', ['model_index.json=2',
      'unet/config.json=2'])
  else if Repo = 'hubtest/musicgen' then
    Result := FakeHubInfo('hubtest/musicgen', '"pipeline_tag":"text-to-audio"',
      ['config.json=22', 'model.safetensors=10'])
  else if Repo = 'hubtest/no-tokenizer' then
    Result := FakeHubInfo('hubtest/no-tokenizer', '', ['config.json=22',
      'model.safetensors=10'])
  else if Repo = 'hubtest/deep-info' then
    Result := '{"id":"hubtest/deep-info","x":' + StringOfChar('[', 1000000) + '}'
  else if (Repo = 'hubtest/deep-config') or (Repo = 'hubtest/odd-sizes') then
    Result := FakeHubInfo(Repo, '"cardData":{"license":"<b>Mine</b>"}',
      ['config.json=22', 'model.safetensors=1e300', 'tokenizer.json=-5'])
  else if Repo = 'hubtest/deep-index' then
    Result := FakeHubInfo(Repo, '', ['config.json=22',
      'model.safetensors.index.json=10', 'tokenizer.json=2'])
  else if Repo = 'hubtest/long-tag' then
    Result := FakeHubInfo(Repo, '"pipeline_tag":"' + StringOfChar('z', 300) +
      '"', ['config.json=22', 'model.safetensors=10', 'tokenizer.json=2'])
  else if Repo = 'hubtest/broken' then
  begin
    Code := 500;
    Result := 'internal error';
  end
  else if Repo = 'hubtest/slow' then
  begin
    Code := 404;
    Result := 'not found';
  end
  else if Copy(Path, 1, 9) = '/hubtest/' then
  begin
    if Path = '/hubtest/gated/resolve/main/config.json' then
    begin
      Code := 403;
      Result := 'access to this model is restricted';
    end
    else if Path = '/hubtest/neox/resolve/main/config.json' then
      Result := '{"model_type":"gpt_neox"}'
    else if Path = '/hubtest/deep-config/resolve/main/config.json' then
      Result := StringOfChar('[', 1000000)
    else if Path = '/hubtest/deep-index/resolve/main/model.safetensors.index.json'
    then Result := '{"weight_map":' + StringOfChar('[', 1000000) + '}'
    else if Path = '/hubtest/chat-sharded/resolve/v1/config.json' then
      Result := '{"model_type":"qwen2"}'
    else if Path = '/hubtest/chat-sharded/resolve/v1/model.safetensors.index.json'
    then Result := csFakeShardIndex
    else if ExtractFileName(Path) = 'config.json' then Result := csFakeLlamaConfig
    else if Path = '/hubtest/Chat-One/resolve/main/model.safetensors' then
      Result := StringOfChar('m', 3000)
    else if (ExtractFileName(Path) = 'tokenizer.json') or
      (ExtractFileName(Path) = 'tokenizer_config.json') or
      (ExtractFileName(Path) = 'generation_config.json') then Result := '{}'
    else
    begin
      Code := 404;
      Result := 'not found';
    end;
  end
  else Code := 0;
end;

const
  csFakeViewerPrefix = '/__url/datasets-server.huggingface.co/';
  csFakeHubDatasetsPrefix = '/__url/huggingface.co/api/datasets/';
  csFakeRevision = 'a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1';
  csFakeOtherRevision = 'b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2';
  csFakeForeignLink = 'https://evil.example/x.jpg';

// A W x H JPEG of one colour: red for an even Category, else blue.
function SampleJpeg(W, H, Category: integer): string;
var
  Picture: TFPMemoryImage;
  Writer: TFPWriterJPEG;
  Stream: TMemoryStream;
  X, Y: integer;
  Colour: TFPColor;
begin
  Picture := TFPMemoryImage.Create(W, H);
  Writer := TFPWriterJPEG.Create;
  Stream := TMemoryStream.Create;
  try
    Colour := FPColor($FFFF * ((Category + 1) mod 2), 0, $FFFF * (Category mod 2));
    for Y := 0 to H - 1 do
      for X := 0 to W - 1 do Picture.Colors[X, Y] := Colour;
    Picture.SaveToStream(Stream, Writer);
    SetString(Result, PChar(Stream.Memory), Stream.Size);
  finally
    Stream.Free;
    Writer.Free;
    Picture.Free;
  end;
end;

// The rows the fake viewer has of Category in Split of Dataset.
function FakeViewerRowCount(const Dataset, Split: string; Category: integer):
  integer;
begin
  Result := 0;
  if Dataset = 'hubdata/sorted' then Result := 150
  else if Split = 'test' then Result := 1
  else if Dataset = 'hubdata/slow' then Result := 10
  else if (Dataset = 'hubdata/replacements') and (Category = 0) then Result := 4
  else if Split = 'train' then Result := 3 - Category;
end;

// A ClassLabel feature of Names (JSON strings, comma separated).
function FakeClassLabel(const Names: string): string;
begin
  Result := '{"_type":"ClassLabel","names":[' + Names + ']}';
end;

// The class of each row of Split of Dataset, in the split's order: the
// classes in turn (hubdata/sorted: all of class 0, then all of class 1).
function FakeViewerLabels(const Dataset, Split: string): TIntegerDynArray;
var
  Counts: array[0..1] of integer;
  Category, RowPos: integer;
begin
  Result := nil;
  if Dataset = 'hubdata/sorted' then
  begin
    SetLength(Result, 300);
    for RowPos := 0 to 299 do Result[RowPos] := Ord(RowPos >= 150);
    exit;
  end;
  for Category := 0 to 1 do
    Counts[Category] := FakeViewerRowCount(Dataset, Split, Category);
  while Counts[0] + Counts[1] > 0 do
    for Category := 0 to 1 do
      if Counts[Category] > 0 then
      begin
        Dec(Counts[Category]);
        SetLength(Result, Length(Result) + 1);
        Result[High(Result)] := Category;
      end;
end;

// The JSON of a /rows or /filter page: the rows of Labels at RowIndexes.
// hubdata/foreign links elsewhere except in the look-up's one-row probe
// (IsProbe); hubdata/foreignprobe always.
function FakeViewerPage(const Dataset, Split: string;
  const Labels, RowIndexes: TIntegerDynArray; Total: integer;
  IsProbe: boolean): string;
var
  Rows, Link: string;
  ItemPos: integer;
begin
  Rows := '';
  for ItemPos := 0 to High(RowIndexes) do
  begin
    Link := Format('https://datasets-server.huggingface.co/cached-assets/%s/--/' +
      '%s/--/default/%s/c%d-%d/image/image.jpg?Expires=1&Signature=x',
      [Dataset, csFakeRevision, Split, Labels[RowIndexes[ItemPos]],
      RowIndexes[ItemPos]]);
    if (Dataset = 'hubdata/replacements') and (RowIndexes[ItemPos] = 2) then
    begin
      Link := StringReplace(Link, '/c0-2/', '/c0-0/', []);
      Link := StringReplace(Link, 'Signature=x', 'Signature=other', []);
    end;
    if ((Dataset = 'hubdata/foreign') and not IsProbe) or
      (Dataset = 'hubdata/foreignprobe') then
      Link := csFakeForeignLink;
    if Rows <> '' then Rows := Rows + ',';
    Rows := Rows + Format('{"row_idx":%d,"row":{"image":{"src":"%s",' +
      '"height":80,"width":80},"img":{"src":"%s"},"label":%d},' +
      '"truncated_cells":[]}', [RowIndexes[ItemPos], Link, Link,
      Labels[RowIndexes[ItemPos]]]);
  end;
  Result := Format('{"features":[],"rows":[%s],"num_rows_total":%d,' +
    '"num_rows_per_page":100,"partial":false}', [Rows, Total]);
end;

// The fake answer of the dataset viewer and the hub's dataset information
// (Path below /__url/); Code 0 = not one of them.
function FakeHubDatasetAnswer(const Path: string; Query: TStrings;
  out Code: integer; out Revision, ErrorCode, Location: string): string;
var
  Dataset, Route, Split, Features, Where: string;
  Category, Offset, Length_, RowPos, NamePos: integer;
  Labels, RowIndexes: TIntegerDynArray;
begin
  Code := 200;
  Revision := csFakeRevision;
  ErrorCode := '';
  Location := '';
  Result := '';
  if Copy(Path, 1, Length(csFakeHubDatasetsPrefix)) = csFakeHubDatasetsPrefix then
  begin
    Revision := '';
    Dataset := LowerCase(Copy(Path, Length(csFakeHubDatasetsPrefix) + 1, MaxInt));
    if Dataset = 'hubdata/colours' then
      Result := '{"id":"hubdata/Colours","cardData":{"license":"mit"}}'
    else if Dataset = 'hubdata/corpora' then
      Result := '{"sha":"' + csFakeRevision + '","cardData":{"configs":[' +
        '{"config_name":"books","data_dir":"books"},' +
        '{"config_name":"talk","default":true,"data_dir":"talk","data_files":"*.jsonl"}],' +
        '"dataset_info":[{"config_name":"books","features":[{"name":"text"}]},' +
        '{"config_name":"talk","features":[{"name":"messages","list":[' +
        '{"name":"role"},{"name":"content"}]}]}]},"siblings":[' +
        '{"rfilename":"books/train.txt","size":20},' +
        '{"rfilename":"talk/train.jsonl","size":3},' +
        '{"rfilename":"talk/other/train.jsonl","size":10}]}'
    else if Dataset = 'hubdata/old' then
    begin
      Code := 307;
      Location := '/api/datasets/hubdata/new';
    end
    else
    begin
      Code := 404;
      Result := '{"error":"Repository not found"}';
    end;
    exit;
  end;
  if Path = '/__url/huggingface.co/datasets/hubdata/corpora/resolve/' +
    csFakeRevision + '/talk/train.jsonl' then exit('{}' + #10);
  if Path = '/__url/huggingface.co/datasets/hubdata/corpora/resolve/' +
    csFakeRevision + '/books/train.txt' then exit('short');
  if Copy(Path, 1, Length(csFakeViewerPrefix)) <> csFakeViewerPrefix then
  begin
    Code := 0;
    exit;
  end;
  Route := Copy(Path, Length(csFakeViewerPrefix) + 1, MaxInt);
  if Copy(Route, 1, 14) = 'cached-assets/' then
  begin
    Revision := '';
    if (Pos('/hubdata/slow/', Route) > 0) and (Pos('/train/c0-4/', Route) > 0) then
      Code := 429
    else if (Pos('/hubdata/replacements/', Route) > 0) and
      (Pos('/train/c0-4/', Route) > 0) then Result := 'invalid picture'
    else if ((Pos('/hubdata/expired/', Route) > 0) or
      (Pos('/hubdata/serial/', Route) > 0)) and (Pos('/train/', Route) > 0)
      and (Query.Values['Signature'] = 'x') then Code := 403
    else if (Pos('/hubdata/denied/', Route) > 0) and
      ((Pos('/train/c0-2/', Route) > 0) or
      ((Pos('/train/c1-1/', Route) > 0) and (Query.Values['Signature'] = 'x'))) then
      Code := 403
    else if (Pos('/hubdata/wide/', Route) > 0) and (Pos('/train/', Route) > 0) then
      Result := SampleJpeg(1301, 11, Ord(Pos('/c1-', Route) > 0))
    // The two red pictures differ in shape so the test can check their order.
    else if (Pos('/hubdata/colours/', Route) > 0) and (Pos('/c0-2/', Route) > 0) then
      Result := SampleJpeg(80, 40, 0)
    else if (Pos('/hubdata/colours/', Route) > 0) and (Pos('/c1-', Route) > 0) then
      Result := SampleJpeg(32, 24, 1)
    else Result := SampleJpeg(80, 80, Ord(Pos('/c1-', Route) > 0));
    exit;
  end;
  Dataset := LowerCase(Query.Values['dataset']);
  Split := Query.Values['split'];
  if Dataset = 'hubdata/absent' then
  begin
    Code := 401;
    ErrorCode := 'ExternalUnauthenticatedError';
    Exit('{"error":"The dataset does not exist, or is not accessible without' +
      ' authentication (private or gated)."}');
  end;
  if Dataset = 'hubdata/old' then
  begin
    Code := 404;
    Exit('{"error":"The dataset has been renamed. Please use the new name."}');
  end;
  if Route = 'is-valid' then
  begin
    if Dataset = 'hubdata/noviewer' then
      Result := '{"viewer":false,"preview":false,"filter":false,"statistics":false}'
    else Result := '{"viewer":true,"preview":true,"filter":true,"statistics":true}';
  end
  else if Route = 'splits' then
  begin
    if Dataset = 'hubdata/script' then
    begin
      Code := 501;
      ErrorCode := 'ConfigNamesError';
      Result := '{"error":"Cannot get the config names for the dataset."}';
    end
    else if Dataset = 'hubdata/configs' then
      Result := '{"splits":[{"dataset":"hubdata/configs","config":"a","split":' +
        '"train"},{"dataset":"hubdata/configs","config":"a","split":' +
        '"validation"},{"dataset":"hubdata/configs","config":"b","split":' +
        '"train"}],"pending":[],"failed":[]}'
    else
      Result := '{"splits":[{"dataset":"' + Dataset + '","config":"default",' +
        '"split":"train"},{"dataset":"' + Dataset + '","config":"default",' +
        '"split":"test"}],"pending":[],"failed":[]}';
  end
  else if Route = 'info' then
  begin
    Features := '"image":{"_type":"Image"},"label":' +
      FakeClassLabel('"red","blue"');
    if Dataset = 'hubdata/noimage' then
      Features := '"text":{"_type":"Value","dtype":"string"},"label":' +
        FakeClassLabel('"red","blue"')
    else if Dataset = 'hubdata/nolabel' then
      Features := '"image":{"_type":"Image"},"label":{"_type":"Value",' +
        '"dtype":"int64"}'
    else if Dataset = 'hubdata/one' then
      Features := '"image":{"_type":"Image"},"label":' + FakeClassLabel('"only"')
    else if Dataset = 'hubdata/many' then
    begin
      Features := '"x0"';
      for NamePos := 1 to 1000 do
        Features := Features + ',"x' + IntToStr(NamePos) + '"';
      Features := '"image":{"_type":"Image"},"label":' + FakeClassLabel(Features);
    end
    else if Dataset = 'hubdata/hostile' then
      Features := '"image":{"_type":"Image"},"label":' + FakeClassLabel(
        '"  ","a\u0007b","' + StringOfChar('x', 150) + '","dup","dup","../..",' +
        '"a‮b"')
    else if (Dataset = 'hubdata/configs') and (Query.Values['config'] = 'a') then
      Features := '"img":{"_type":"Image"},"fine_label":' +
        FakeClassLabel('"x","y","z"') + ',"coarse_label":' +
        FakeClassLabel('"p","q"');
    Result := '{"dataset_info":{"features":{' + Features + '}},"partial":' +
      BoolToStr(Dataset = 'hubdata/partial', 'true', 'false') + '}';
  end
  else if (Route = 'rows') or (Route = 'filter') then
  begin
    if Dataset = 'hubdata/big' then
    begin
      Code := 422;
      ErrorCode := 'TooBigContentError';
      Exit('{"error":"Scan size limit exceeded."}');
    end;
    // hubdata/shifty: the test split's pages are of another revision.
    if (Dataset = 'hubdata/shifty') and (Split = 'test') then
      Revision := csFakeOtherRevision;
    Labels := FakeViewerLabels(Dataset, Split);
    Offset := StrToIntDef(Query.Values['offset'], 0);
    Length_ := Min(100, StrToIntDef(Query.Values['length'], 100));
    Category := -1;
    if Route = 'filter' then
    begin
      Where := Query.Values['where'];
      Category := StrToIntDef(Copy(Where, Pos('=', Where) + 1, MaxInt), -1);
    end;
    RowIndexes := nil;
    NamePos := 0;
    for RowPos := 0 to High(Labels) do
      if (Category < 0) or (Labels[RowPos] = Category) then
      begin
        if (NamePos >= Offset) and (Length(RowIndexes) < Length_) then
        begin
          SetLength(RowIndexes, Length(RowIndexes) + 1);
          RowIndexes[High(RowIndexes)] := RowPos;
        end;
        Inc(NamePos);
      end;
    Result := FakeViewerPage(Dataset, Split, Labels, RowIndexes, NamePos,
      Length_ = 1);
  end
  else if Route = 'statistics' then
  begin
    if Dataset = 'hubdata/huge' then
      Result := '{"statistics":[{"column_name":"label","column_statistics":' +
        '{"frequencies":{"red":70000,"blue":70000}}}]}'
    else if (Dataset = 'hubdata/configs') or (Dataset = 'hubdata/hostile') then
    begin
      Code := 404;
      Result := '{"error":"not ready"}';
    end
    else
      Result := Format('{"statistics":[{"column_name":"label","column_type":' +
        '"class_label","column_statistics":{"frequencies":{"red":%d,"blue":%d}' +
        '}}],"partial":false}', [FakeViewerRowCount(Dataset, Split, 0),
        FakeViewerRowCount(Dataset, Split, 1)]);
  end
  else
  begin
    Code := 404;
    Result := '{"error":"no such route"}';
  end;
end;

constructor TFakeHubThread.Create(APort: word);
begin
  inherited Create(true);
  FreeOnTerminate := false;
  FLock := TCriticalSection.Create;
  FServedPaths := TStringList.Create;
  FBatchReady := TEvent.Create(nil, true, false, '');
  SlowGate := TEvent.Create(nil, true, false, '');
  InspectGate := TEvent.Create(nil, true, false, '');
  DownloadGate := TEvent.Create(nil, true, true, '');
  CutGate := TEvent.Create(nil, true, false, '');
  CutRanges := TStringList.Create;
  FServer := TChatHTTPServer.Create(nil);
  FServer.Address := '127.0.0.1';
  FServer.Port := APort;
  FServer.Threaded := true;
  FServer.AcceptIdleTimeout := 20;
  FServer.OnAcceptIdle := @ServerIdle;
  FServer.OnRequest := @ServerRequest;
end;

destructor TFakeHubThread.Destroy;
begin
  FServer.Free;
  FServedPaths.Free;
  FBatchReady.Free;
  SlowGate.Free;
  InspectGate.Free;
  DownloadGate.Free;
  CutGate.Free;
  CutRanges.Free;
  FLock.Free;
  inherited Destroy;
end;

procedure TFakeHubThread.Execute();
begin
  try
    FServer.Active := true;
  except
    on E: Exception do WriteLn('fake hub: ', E.Message);
  end;
end;

procedure TFakeHubThread.ServerIdle(Sender: TObject);
begin
  if FIsStopRequested then FServer.Active := false;
end;

procedure TFakeHubThread.Stop();
begin
  FIsStopRequested := true;
  WaitFor;
end;

// The body of cut.bin: each block of 4 bytes differs from the others.
function FakeHubCutBody(): string;
var
  BlockPos: integer;
begin
  SetLength(Result, csFakeHubCutBytes);
  for BlockPos := 0 to csFakeHubCutBytes div 4 - 1 do
    PLongWord(@Result[1 + BlockPos * 4])^ := BlockPos;
end;

// A whole file stops at its half until CutGate opens; a range comes at once.
procedure TFakeHubThread.SendCutFile(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse);
const
  csHalfBytes = csFakeHubCutBytes div 2;
var
  Body, RangeText: string;
  RangeStart: integer;
begin
  Body := FakeHubCutBody();
  RangeText := ARequest.GetFieldByName('Range');
  FLock.Enter;
  try
    CutRanges.Add(RangeText + '|' + ARequest.GetFieldByName('If-Range'));
  finally
    FLock.Leave;
  end;
  AResponse.ETag := '"v1"';
  AResponse.FreeContentStream := true;
  if RangeText <> '' then
  begin
    // 'bytes=N-'
    RangeStart := StrToInt(Copy(RangeText, 7, Length(RangeText) - 7));
    AResponse.Code := 206;
    AResponse.SetCustomHeader('Content-Range', Format('bytes %d-%d/%d',
      [RangeStart, csFakeHubCutBytes - 1, csFakeHubCutBytes]));
    AResponse.ContentStream := TStringStream.Create(Copy(Body, RangeStart + 1,
      csFakeHubCutBytes));
    exit;
  end;
  AResponse.Code := 200;
  AResponse.ContentStream := TStringStream.Create(Copy(Body, 1, csHalfBytes));
  AResponse.ContentLength := csFakeHubCutBytes;
  AResponse.SendContent;
  CutGate.WaitFor(10000);
  try
    TStreamableResponse(AResponse).Connection.Socket.WriteBuffer(Body[csHalfBytes + 1],
      csFakeHubCutBytes - csHalfBytes);
  except
    on EStreamError do ; // the client left after its cancel
  end;
end;

procedure TFakeHubThread.ServerRequest(Sender: TObject;
  var ARequest: TFPHTTPConnectionRequest;
  var AResponse: TFPHTTPConnectionResponse);
var
  Body, Path, Revision, ErrorCode, Location: string;
  Code, BatchSize: integer;
begin
  FLock.Enter;
  try
    FServedPaths.Add(ARequest.URI);
  finally
    FLock.Leave;
  end;
  if ARequest.URI = csFakeHubPrefix + csFakeHubSlowFile then
    SlowGate.WaitFor(10000);
  if ARequest.URI = csFakeHubCutPath then
  begin
    SendCutFile(ARequest, AResponse);
    exit;
  end;
  Path := ARequest.URI;
  if Pos('?', Path) > 0 then Path := Copy(Path, 1, Pos('?', Path) - 1);
  if Path = '/api/models/hubtest/slow' then InspectGate.WaitFor(10000);
  if Path = '/hubtest/Chat-One/resolve/main/model.safetensors' then
    DownloadGate.WaitFor(10000);
  if Path = '/api/models/hubtest/unreachable' then
  begin
    AResponse.Code := 302;
    AResponse.Location := ClosedURL;
    exit;
  end;
  // Sends the request back to itself until the client gives up.
  if Path = '/api/models/hubtest/loop' then
  begin
    AResponse.Code := 302;
    AResponse.Location := Format('http://127.0.0.1:%d%s', [FServer.Port,
      ARequest.URI]);
    exit;
  end;
  Body := FakeHubDatasetAnswer(Path, ARequest.QueryFields, Code, Revision,
    ErrorCode, Location);
  if Code <> 0 then
  begin
    if (Path = csFakeViewerPrefix + 'rows') and
      IsStringInList(ARequest.QueryFields.Values['dataset'],
        ['hubdata/expired', 'hubdata/serial', 'hubdata/denied']) and
      (ServedCount(ARequest.URI) > 1) then
      Body := StringReplace(Body, 'Signature=x', 'Signature=fresh', [rfReplaceAll]);
    if (Pos('/hubdata/colours/', Path) > 0) and (Pos('/train/c0-0/', Path) > 0)
      and (SlowGate.WaitFor(5000) <> wrSignaled) then Code := 408;
    BatchSize := 0;
    if Pos('/hubdata/busy/', Path) > 0 then BatchSize := 4
    else if Pos('/hubdata/wide/', Path) > 0 then BatchSize := 5;
    if (BatchSize > 0) and (Pos('/train/', Path) > 0) and
      (ServedCount(ARequest.URI) = 1) then
    begin
      // The viewer waits for the entire batch before replying to any worker.
      if InterlockedIncrement(FWaitingPictures) = BatchSize then FBatchReady.SetEvent;
      if FBatchReady.WaitFor(5000) <> wrSignaled then Code := 408
      else if Pos('/hubdata/busy/', Path) > 0 then
      begin
        Code := 429;
        AResponse.SetCustomHeader('Retry-After', '1');
      end;
      InterlockedDecrement(FWaitingPictures);
    end
    else if Code = 429 then AResponse.SetCustomHeader('Retry-After', '30');
    AResponse.Code := Code;
    if Revision <> '' then AResponse.SetCustomHeader('x-revision', Revision);
    if ErrorCode <> '' then AResponse.SetCustomHeader('X-Error-Code', ErrorCode);
    if Location <> '' then AResponse.Location := Location;
    AResponse.FreeContentStream := true;
    AResponse.ContentStream := TStringStream.Create(Body);
    if (Pos('/hubdata/colours/', Path) > 0) and (Pos('/train/c0-2/', Path) > 0) then
    begin
      AResponse.SendContent;
      SlowGate.SetEvent;
    end;
    exit;
  end;
  Body := FakeHubAddedAnswer(Path, Code);
  if Code <> 0 then
  begin
    AResponse.Code := Code;
    AResponse.FreeContentStream := true;
    AResponse.ContentStream := TStringStream.Create(Body);
    exit;
  end;
  Body := FakeHubBody(ARequest.URI);
  if Body = '' then
  begin
    AResponse.Code := 404;
    AResponse.Content := 'not found';
    exit;
  end;
  AResponse.Code := 200;
  AResponse.FreeContentStream := true;
  AResponse.ContentStream := TStringStream.Create(Body);
end;

function TFakeHubThread.ServedCount(const Path: string): integer;
var
  PathPos: integer;
begin
  Result := 0;
  FLock.Enter;
  try
    for PathPos := 0 to FServedPaths.Count - 1 do
      if FServedPaths[PathPos] = Path then Inc(Result);
  finally
    FLock.Leave;
  end;
end;

constructor TBlockingLoader.Create;
begin
  inherited Create;
  Entered := TEvent.Create(nil, true, false, '');
  Gate := TEvent.Create(nil, true, false, '');
end;

destructor TBlockingLoader.Destroy;
begin
  Entered.Free;
  Gate.Free;
  inherited Destroy;
end;

function TBlockingLoader.Load(Job: TWebUIJob;
  const Local: TWebUICheckpointLocal): TWebUILoadedCheckpoint;
begin
  LoadedDirs := Local.SourceDirs;
  Entered.SetEvent;
  Gate.WaitFor(10000);
  Result := TDummyCheckpoint.Create(Local.Entry.Id, Local.Entry.Name);
end;

procedure TLoadAsJob.Execute();
begin
  BeginCheckpointLoad(Self, Catalogue, Slot, LoadId, @Loader.Load,
    WebUIDefaultEngineSettings(), []);
end;

// A free TCP port on 127.0.0.1 (bound once with port 0, then released); 0 on failure.
function FindFreeLoopbackPort(): integer;
var
  Socket: longint;
  Address: TInetSockAddr;
  AddressLength: TSockLen;
begin
  Result := 0;
  Socket := fpSocket(AF_INET, SOCK_STREAM, 0);
  if Socket < 0 then exit;
  try
    FillChar(Address, SizeOf(Address), 0);
    Address.sin_family := AF_INET;
    Address.sin_port := 0;
    Address.sin_addr := StrToNetAddr('127.0.0.1');
    if fpBind(Socket, @Address, SizeOf(Address)) <> 0 then exit;
    AddressLength := SizeOf(Address);
    if fpGetSockName(Socket, @Address, @AddressLength) <> 0 then exit;
    Result := NToHs(Address.sin_port);
  finally
    CloseSocket(Socket);
  end;
end;

// One HTTP request with ExtraHeaders ("Name: value"); a body goes as JSON unless
// they name a Content-Type. Code -1 when the connection failed (Result = error).
function HttpCallWithHeaders(const Method, URL, RequestBody: string;
  const ExtraHeaders: array of string; out Code: integer;
  out Headers: string): string;
var
  Client: TFPHTTPClient;
  ResponseBody: TStringStream;
  HeaderPos, ColonPos: integer;
begin
  Code := -1;
  Headers := '';
  Client := TFPHTTPClient.Create(nil);
  ResponseBody := TStringStream.Create('');
  try
    for HeaderPos := 0 to High(ExtraHeaders) do
    begin
      ColonPos := Pos(':', ExtraHeaders[HeaderPos]);
      Client.AddHeader(Copy(ExtraHeaders[HeaderPos], 1, ColonPos - 1),
        Trim(Copy(ExtraHeaders[HeaderPos], ColonPos + 1, MaxInt)));
    end;
    if RequestBody <> '' then
    begin
      Client.RequestBody := TStringStream.Create(RequestBody);
      if Client.IndexOfHeader('Content-Type') < 0 then
        Client.AddHeader('Content-Type', 'application/json');
    end;
    try
      Client.HTTPMethod(Method, URL, ResponseBody, []);
      Code := Client.ResponseStatusCode;
      Headers := Client.ResponseHeaders.Text;
      Result := ResponseBody.DataString;
    except
      on E: Exception do Result := E.Message;
    end;
  finally
    Client.RequestBody.Free;
    ResponseBody.Free;
    Client.Free;
  end;
end;

// True when Headers (a response head) holds every csWebUISecurityHeaders line.
function HasSecurityHeaders(const Headers: string): boolean;
var
  HeaderPos: integer;
begin
  Result := true;
  for HeaderPos := 0 to High(csWebUISecurityHeaders) do
    Result := Result and (Pos(csWebUISecurityHeaders[HeaderPos, 0] + ': ' +
      csWebUISecurityHeaders[HeaderPos, 1], Headers) > 0);
end;

function HttpCall(const Method, URL, RequestBody: string; out Code: integer;
  out Headers: string): string;
begin
  Result := HttpCallWithHeaders(Method, URL, RequestBody, [], Code, Headers);
end;

constructor THttpCallThread.Create(const AMethod, AURL, ARequestBody: string);
begin
  inherited Create(true);
  FreeOnTerminate := false;
  Method := AMethod;
  URL := AURL;
  RequestBody := ARequestBody;
  Code := -1;
  Start;
end;

procedure THttpCallThread.Execute();
var
  Headers: string;
begin
  ReplyText := HttpCall(Method, URL, RequestBody, Code, Headers);
end;

var
  // The entry ScanReadHook gives its files while a scan runs.
  ScanHookCatalogue: TWebUICheckpointCatalogue;
  ScanHookEntry: TWebUICheckpointEntry;

// TWebUICheckpointCatalogue.OnScanRead, once: an event refresh between the
// scan's disk reads and their storing (the scan must not overwrite it).
procedure ScanReadHook;
var
  FileHandle: THandle;
  FilePos: integer;
  FileName, Content: string;
begin
  ScanHookCatalogue.OnScanRead := nil;
  Content := 'x';
  for FilePos := 0 to High(ScanHookEntry.Sources[0].FileNames) do
  begin
    FileName := HubLocalPath(ScanHookEntry.Sources[0].RepoId,
      ScanHookEntry.Sources[0].FileNames[FilePos]);
    ForceDirectories(ExtractFileDir(FileName));
    FileHandle := FileCreate(FileName);
    FileWrite(FileHandle, Content[1], Length(Content));
    FileClose(FileHandle);
  end;
  ScanHookCatalogue.RefreshEntryDiskStates(ScanHookEntry);
end;

// The text of an HTTP/1.1 POST of Body (JSON) to Path on 127.0.0.1:Port.
function RawPostText(Port: integer; const Path, Body: string): string;
begin
  Result := 'POST ' + Path + ' HTTP/1.1'#13#10 +
    Format('Host: 127.0.0.1:%d'#13#10, [Port]) +
    'Content-Type: application/json'#13#10 +
    Format('Content-Length: %d'#13#10#13#10, [Length(Body)]) + Body;
end;

// Reads Socket into Text until Text holds Marker ('' = until the server
// closes the connection); the last Read result (> 0 when Marker stopped it).
type
  TRawReadBuffer = array[0..4095] of char;

function RawReadUntil(Socket: TInetSocket; var Text: string;
  const Marker: string): integer;
var
  Buffer: TRawReadBuffer;
  Chunk: string;
begin
  Buffer := Default(TRawReadBuffer);
  repeat
    Result := Socket.Read(Buffer, SizeOf(Buffer));
    if Result > 0 then
    begin
      SetString(Chunk, PChar(@Buffer[0]), Result);
      Text := Text + Chunk;
    end;
  until (Result <= 0) or ((Marker <> '') and (Pos(Marker, Text) > 0));
end;

// Sends RequestText as is to 127.0.0.1:Port and returns the whole reply (the
// server closes the connection after it); for headers TFPHTTPClient fixes.
function RawHttpExchange(Port: integer; const RequestText: string): string;
var
  Socket: TInetSocket;
begin
  Result := '';
  try
    Socket := TInetSocket.Create('127.0.0.1', Port);
    try
      Socket.IOTimeout := 5000;
      Socket.WriteBuffer(RequestText[1], Length(RequestText));
      RawReadUntil(Socket, Result, '');
    finally
      Socket.Free;
    end;
  except
    on E: Exception do
      if Result = '' then Result := 'connection failed: ' + E.Message;
  end;
end;

// The status code of a raw "HTTP/1.1 NNN ..." reply, or -1.
function RawStatusCode(const Reply: string): integer;
begin
  if Copy(Reply, 1, 5) <> 'HTTP/' then Exit(-1);
  Result := StrToIntDef(Copy(Reply, Pos(' ', Reply) + 1, 3), -1);
end;

function FileByteCount(const FileName: string): int64;
var
  FileStream: TFileStream;
begin
  FileStream := TFileStream.Create(FileName, fmOpenRead or fmShareDenyNone);
  try
    Result := FileStream.Size;
  finally
    FileStream.Free;
  end;
end;

// A test clip of 5 frames, 48 x 32 at 24 per second (testsrc), with a 0.25 s
// AAC tone when HasSound, made by Ffmpeg; false with ErrorText.
function MakeTestClip(Ffmpeg: TWebUIFfmpeg; const FileName: string;
  HasSound: boolean; out ErrorText: string; const Size: string = '48x32';
  const PixelFormat: string = 'yuv420p'; const FrameRate: string = '24';
  FrameCount: integer = 5): boolean;
var
  SoundArguments: TStringArray;
  Run: TWebUIFfmpegRun;
begin
  SoundArguments := nil;
  if HasSound then
    SoundArguments := TStringArray.Create('-f', 'lavfi', '-i',
      'sine=frequency=440:duration=0.25', '-c:a', 'aac');
  Run := TWebUIFfmpegRun.Create(Ffmpeg.Path, Concat(TStringArray.Create(
    '-f', 'lavfi', '-i', 'testsrc=size=' + Size + ':rate=' + FrameRate),
    SoundArguments, TStringArray.Create('-frames:v', IntToStr(FrameCount), '-c:v', 'libx264', '-pix_fmt',
    PixelFormat, '-f', 'mp4', '-y', FileName)), 60000);
  try
    Result := Run.Execute('test clip', '', ErrorText);
  finally
    Run.Free;
  end;
end;

// The whole file as raw bytes.
function FileBytes(const FileName: string): string;
var
  FileStream: TFileStream;
begin
  Result := '';
  FileStream := TFileStream.Create(FileName, fmOpenRead or fmShareDenyNone);
  try
    SetLength(Result, FileStream.Size);
    if FileStream.Size > 0 then FileStream.ReadBuffer(Result[1], FileStream.Size);
  finally
    FileStream.Free;
  end;
end;

function ParseJSONObject(const Text: string): TJSONObject;
var
  Parsed: TJSONData;
begin
  Result := nil;
  try
    Parsed := GetJSON(Text);
  except
    exit;
  end;
  if Parsed is TJSONObject then Result := TJSONObject(Parsed)
  else Parsed.Free;
end;

type
  // Counts the OnTile calls of a tiled run.
  TTileCounter = class(TObject)
  public
    Count: integer;
    procedure OnTile(TileIndex, TileCount: integer);
  end;

procedure TTileCounter.OnTile(TileIndex, TileCount: integer);
begin
  Inc(Count);
end;

type
  // A TWebUIGenerateJob with a stand-in loader and generator: StepCount
  // steps through ReportStep, then a short file; FailAtStep > 0 raises there.
  TDummyGenerateJob = class(TWebUIGenerateJob)
  protected
    function LoadCheckpoint(const Local: TWebUICheckpointLocal):
      TWebUILoadedCheckpoint; override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
  public
    StepCount, FailAtStep: integer;
    FailLoad: boolean;
    TempFileSeen: boolean;
    // EOutOfMemory in the load or at that step; a read failure at that step.
    IsLoadOutOfMemory: boolean;
    OutOfMemoryAtStep, ReadFailAtStep: integer;
  end;

function TDummyGenerateJob.LoadCheckpoint(const Local: TWebUICheckpointLocal):
  TWebUILoadedCheckpoint;
begin
  if FailLoad then
    raise Exception.Create('Gen Music could not be loaded (dummy). Delete it' +
      ' and download it again.');
  if IsLoadOutOfMemory then raise EOutOfMemory.Create('Out of memory');
  AddPhase('Reading dummy weights');
  Result := TWebUILoadedCheckpoint.Create(Local.Entry.Id, Local.Entry.Name);
end;

procedure TDummyGenerateJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  StepIndex: integer;
  Lines: TStringList;
begin
  Lines := TStringList.Create;
  try
    Lines.Text := 'partial';
    Lines.SaveToFile(FileName);
    for StepIndex := 1 to StepCount do
    begin
      if StepIndex = FailAtStep then raise Exception.Create('dummy step failure');
      if StepIndex = OutOfMemoryAtStep then
        raise EOutOfMemory.Create('Out of memory');
      if StepIndex = ReadFailAtStep then
      begin
        FIsReadingWeights := true;
        raise Exception.Create('dummy read failure');
      end;
      ReportStep(StepIndex / StepCount, StepIndex, StepCount, '');
    end;
    Lines.Text := 'generated by ' + Loaded.Id;
    Lines.SaveToFile(FileName);
  finally
    Lines.Free;
  end;
  TempFileSeen := FileExists(FileName) and
    (ExtractFileExt(FileName) = '.tmp');
  Info.Add('duration_seconds', 1.5);
end;

type
  // A WebUIServer on a free loopback port with the checkpoint and outputs
  // features of Catalogue (not owned), and the calls the generation checks make.
  TGenerateTestServer = class(TObject)
  private
    FServerThread: TServerThread;
  public
    Store: TWebUIOutputStore;
    JobSystem: TWebUIJobSystem;
    Handler: TWebUIHTTPHandler;
    CheckpointFeature: TWebUICheckpointFeature;
    OutputsFeature: TWebUIOutputsFeature;
    BaseURL, Headers: string;
    Code: integer;
    Reply: TJSONObject;       // the last Submit's answer
    JobObject: TJSONObject;   // the last WaitJob's snapshot
    // Add a feature through Handler.AddFeature, then call Start.
    constructor Create(const ClientDir, DataDir: string;
      Catalogue: TWebUICheckpointCatalogue; const ChatArgs: TStringArray = nil);
    destructor Destroy; override;
    // Starts listening; waits until GET /api/outputs/<Kind> answers 200.
    function Start(const Kind: string): string;
    function Call(const Method, Path, RequestBody: string): string;
    // "<status> <error.code>" of a refused POST.
    function Refusal(const Path, RequestBody: string): string;
    // The id of the job a POST started, else -1; the answer stays in Reply.
    function Submit(const Path, RequestBody: string): integer;
    // Polls until job Id is in State (true), in another final state or
    // TimeoutMs passed (false).
    function WaitJob(Id: integer; const State: string; TimeoutMs: integer): boolean;
    // result.output of JobObject, or nil.
    function OutputOfJob(): TJSONObject;
    // POST /api/uploads of Bytes (Path: the sound route); the upload id or ''.
    function PostUpload(const Bytes: string;
      const Path: string = csWebUIUploadsPath): string;
  end;

constructor TGenerateTestServer.Create(const ClientDir, DataDir: string;
  Catalogue: TWebUICheckpointCatalogue; const ChatArgs: TStringArray);
var
  Opt: TWebUIOptions;
begin
  inherited Create;
  Opt := Default(TWebUIOptions);
  Opt.Host := '127.0.0.1';
  Opt.Port := FindFreeLoopbackPort();
  Opt.DataDir := DataDir;
  Opt.ClientDir := ClientDir;
  Opt.ChatArgs := ChatArgs;
  BaseURL := Format('http://127.0.0.1:%d', [Opt.Port]);
  Store := TWebUIOutputStore.Create(Opt.DataDir + '/' + csWebUIOutputsFolder);
  JobSystem := TWebUIJobSystem.Create(50);
  Handler := TWebUIHTTPHandler.Create(Opt, JobSystem);
  CheckpointFeature := TWebUICheckpointFeature.Create(Catalogue);
  Handler.AddFeature(CheckpointFeature);
  OutputsFeature := TWebUIOutputsFeature.Create(Store);
  Handler.AddFeature(OutputsFeature);
end;

destructor TGenerateTestServer.Destroy;
begin
  FreeAndNil(Reply);
  FreeAndNil(JobObject);
  Handler.RequestStop();
  if FServerThread <> nil then
  begin
    FServerThread.WaitFor;
    JobSystem.Jobs.CancelAll();
    FServerThread.Server.Free;
    FServerThread.Free;
  end
  else JobSystem.Jobs.CancelAll();
  JobSystem.StopWorkers();
  Handler.Free;
  JobSystem.Free;
  Store.Free;
  inherited Destroy;
end;

function TGenerateTestServer.Start(const Kind: string): string;
var
  StartTick: QWord;
begin
  FServerThread := TServerThread.Create(true);
  FServerThread.FreeOnTerminate := false;
  FServerThread.Server := CreateWebUIHTTPServer(Handler, Handler.Options.Host,
    Handler.Options.Port);
  FServerThread.Start;
  StartTick := GetTickCount64();
  repeat
    Result := Call('GET', '/api/outputs/' + Kind, '');
    if Code = 200 then break;
    Sleep(50);
  until GetTickCount64() - StartTick > 3000;
end;

function TGenerateTestServer.Call(const Method, Path, RequestBody: string): string;
begin
  Result := HttpCall(Method, BaseURL + Path, RequestBody, Code, Headers);
end;

function TGenerateTestServer.Refusal(const Path, RequestBody: string): string;
var
  RefusalReply: TJSONObject;
begin
  RefusalReply := ParseJSONObject(Call('POST', Path, RequestBody));
  Result := IntToStr(Code);
  if (RefusalReply <> nil) and (RefusalReply.Find('error') is TJSONObject) then
    Result := Result + ' ' + RefusalReply.Objects['error'].Get('code', '');
  RefusalReply.Free;
end;

function TGenerateTestServer.Submit(const Path, RequestBody: string): integer;
begin
  Result := -1;
  FreeAndNil(Reply);
  Reply := ParseJSONObject(Call('POST', Path, RequestBody));
  if (Code = 200) and (Reply <> nil) and (Reply.Find('job') is TJSONObject) then
    Result := Reply.Objects['job'].Get('id', -1);
end;

function TGenerateTestServer.WaitJob(Id: integer; const State: string;
  TimeoutMs: integer): boolean;
var
  JobReply: TJSONObject;
  StartTick: QWord;
begin
  StartTick := GetTickCount64();
  repeat
    FreeAndNil(JobObject);
    JobReply := ParseJSONObject(Call('GET', '/api/jobs/' + IntToStr(Id), ''));
    if (JobReply <> nil) and (JobReply.Find('job') is TJSONObject) then
      JobObject := TJSONObject(JobReply.Objects['job'].Clone);
    JobReply.Free;
    if (JobObject <> nil) and ((JobObject.Get('state', '') = State) or
      IsStringInList(JobObject.Get('state', ''), ['done', 'failed',
      'cancelled'])) then Exit(JobObject.Get('state', '') = State);
    Sleep(20);
  until GetTickCount64() - StartTick > QWord(TimeoutMs);
  Result := false;
end;

function TGenerateTestServer.OutputOfJob(): TJSONObject;
begin
  Result := nil;
  if (JobObject <> nil) and (JobObject.Find('result') is TJSONObject) and
    (JobObject.Objects['result'].Find('output') is TJSONObject) then
    Result := JobObject.Objects['result'].Objects['output'];
end;

function TGenerateTestServer.PostUpload(const Bytes, Path: string): string;
var
  UploadCode: integer;
  UploadHeaders: string;
  UploadReply: TJSONObject;
begin
  Result := '';
  UploadReply := ParseJSONObject(HttpCallWithHeaders('POST', BaseURL + Path,
    Bytes, ['Content-Type: application/octet-stream'], UploadCode,
    UploadHeaders));
  if (UploadReply <> nil) and (UploadReply.Find('upload') is TJSONObject) then
    Result := UploadReply.Objects['upload'].Get('id', '');
  UploadReply.Free;
end;

type
  // Gives prepared replies, one per call, in the place of a model.
  // Coded by Claude (AI).
  TCoderScriptBackend = class(TNCBackend)
  public
    Replies: TStringArray;
    HasVision: boolean;
    // Of the last request.
    SystemPrompt: string;
    RequestPictures: integer;
    function Generate(const Messages: TNCMessages;
      const StopStrings: array of string;
      OnText: TNCTextEvent): TNCReply; override;
    function TakesPictures(): boolean; override;
  end;

function TCoderScriptBackend.TakesPictures(): boolean;
begin
  Result := HasVision;
end;

function TCoderScriptBackend.Generate(const Messages: TNCMessages;
  const StopStrings: array of string; OnText: TNCTextEvent): TNCReply;
begin
  SystemPrompt := Messages[0].Content;
  RequestPictures := PictureCount(Messages);
  if Length(Replies) = 0 then
    raise ENCBackendError.Create('the script has no reply left');
  Result.Text := Replies[0];
  Result.StopReason := nsrStopString;
  Delete(Replies, 0, 1);
  if Assigned(OnText) then OnText(Result.Text);
end;

// Value as 4 little-endian bytes.
function LE32(Value: longword): string;
begin
  SetLength(Result, 4);
  Move(Value, Result[1], 4);
end;

// Value as 2 little-endian bytes.
function LE16(Value: word): string;
begin
  SetLength(Result, 2);
  Move(Value, Result[1], 2);
end;

// The "fmt " chunk of 16-bit PCM.
function FormatChunk(SampleRate, Channels: integer): string;
begin
  Result := 'fmt ' + LE32(16) + LE16(1) + LE16(Channels) + LE32(SampleRate) +
    LE32(SampleRate * Channels * 2) + LE16(Channels * 2) + LE16(16);
end;

// A WAV file of 16-bit PCM: Frames frames of a 440 Hz tone per channel.
function SampleWav(SampleRate, Channels, Frames: integer): string;
var
  Data: string;
  FramePos, ChannelPos: integer;
  Sample: smallint;
begin
  SetLength(Data, Frames * Channels * 2);
  for FramePos := 0 to Frames - 1 do
  begin
    Sample := Round(8000 * Sin(2 * Pi * 440 * FramePos / SampleRate));
    for ChannelPos := 0 to Channels - 1 do
      Move(Sample, Data[1 + (FramePos * Channels + ChannelPos) * 2], 2);
  end;
  Result := 'WAVE' + FormatChunk(SampleRate, Channels) + 'data' +
    LE32(Length(Data)) + Data;
  Result := 'RIFF' + LE32(Length(Result)) + Result;
end;

// A W x H PNG gradient; with alpha its top-left 4 x 4 is half transparent.
function SamplePng(W, H: integer; WithAlpha: boolean): string;
var
  Picture: TFPMemoryImage;
  Writer: TFPWriterPNG;
  Stream: TMemoryStream;
  X, Y: integer;
  Colour: TFPColor;
begin
  Picture := TFPMemoryImage.Create(W, H);
  Writer := TFPWriterPNG.Create;
  Stream := TMemoryStream.Create;
  try
    for Y := 0 to H - 1 do
      for X := 0 to W - 1 do
      begin
        Colour.Red := ((X * 37 + Y * 11) mod 256) * 257;
        Colour.Green := ((X * 5 + Y * 23) mod 256) * 257;
        Colour.Blue := ((X * Y) mod 256) * 257;
        Colour.Alpha := alphaOpaque;
        if WithAlpha and (X < 4) and (Y < 4) then Colour.Alpha := $8000;
        Picture.Colors[X, Y] := Colour;
      end;
    Writer.UseAlpha := WithAlpha;
    Picture.SaveToStream(Stream, Writer);
    SetString(Result, PChar(Stream.Memory), Stream.Size);
  finally
    Stream.Free;
    Writer.Free;
    Picture.Free;
  end;
end;

// A W x H PNG, black, with white columns Left..Right in rows Top..Bottom.
function MaskPng(W, H, Left, Top, Right, Bottom: integer): string;
var
  Picture: TFPMemoryImage;
  Stream: TMemoryStream;
  Writer: TFPWriterPNG;
  X, Y: integer;
begin
  Picture := TFPMemoryImage.Create(W, H);
  Writer := TFPWriterPNG.Create;
  Stream := TMemoryStream.Create;
  try
    for Y := 0 to H - 1 do
      for X := 0 to W - 1 do
        if (X >= Left) and (X <= Right) and (Y >= Top) and (Y <= Bottom) then
          Picture.Colors[X, Y] := colWhite
        else Picture.Colors[X, Y] := colBlack;
    Picture.SaveToStream(Stream, Writer);
    SetString(Result, PChar(Stream.Memory), Stream.Size);
  finally
    Stream.Free;
    Writer.Free;
    Picture.Free;
  end;
end;

function RunWebUISelfTest(const Sections: array of string): integer;

  // Parses ArgList, plus --client-dir ClientDir when ClientDir is not '' and
  // --selftest (no client folder lookup) when it is '*' without a folder.
  function ParseArgs(const ArgList: array of string; const ClientDir: string;
    out Opt: TWebUIOptions): boolean;
  var
    Args: TStringList;
    ArgPos: integer;
  begin
    Args := TStringList.Create;
    try
      for ArgPos := 0 to High(ArgList) do Args.Add(ArgList[ArgPos]);
      if ClientDir = '*' then Args.Add('--selftest')
      else if ClientDir <> '' then
      begin
        Args.Add('--client-dir');
        Args.Add(ClientDir);
      end;
      Result := ParseWebUIOptions(Args, Opt);
    finally
      Args.Free;
    end;
  end;

  function WaitForState(Job: TWebUIJob; Wanted: TWebUIJobState;
    TimeoutMs: integer): boolean;
  var
    StartTick: QWord;
  begin
    StartTick := GetTickCount64();
    repeat
      if Job.State = Wanted then Exit(true);
      Sleep(5);
    until GetTickCount64() - StartTick > QWord(TimeoutMs);
    Result := Job.State = Wanted;
  end;

  procedure OptionChecks(const FoundClientDir: string);
  var
    Opt: TWebUIOptions;
    IsParsed: boolean;
    ClientDir: string;

    // The chat launch options of O's start values.
    function LaunchOf(const O: TWebUIOptions): TChatOptions;
    var
      ErrorMsg: string;
    begin
      WebUIChatLaunchOptions(O, O.EngineSettings, Result, ErrorMsg);
    end;

  begin
    ClientDir := FoundClientDir;
    if ClientDir = '' then ClientDir := '*';
    IsParsed := ParseArgs([], '', Opt);
    if FoundClientDir <> '' then
      Check(IsParsed and (Opt.Host = csWebUIDefaultHost) and
        (Opt.Port = csWebUIDefaultPort) and (Opt.CheckpointDir = '') and
        (Opt.DataDir = WebUIDefaultDataDir()) and (Opt.ClientDir = FoundClientDir),
        'options: defaults (127.0.0.1:8090, default data folder, webui/client found)')
    else
      Check(not IsParsed and (Pos('--client-dir', Opt.ErrorMsg) > 0),
        'options: without a client folder the error names --client-dir');
    Check(ParseArgs(['--host', '0.0.0.0', '--port', '9123', '--debug-endpoints'],
      ClientDir, Opt) and (Opt.Host = '0.0.0.0') and (Opt.Port = 9123) and
      Opt.DebugEndpoints, 'options: --host, --port, --debug-endpoints');
    Check(ParseArgs(['--checkpoint-dir', 'ckpt', '--data-dir', 'data'], ClientDir,
      Opt) and (Opt.CheckpointDir = ExpandFileName('ckpt')) and
      (Opt.DataDir = ExpandFileName('data')),
      'options: --checkpoint-dir and --data-dir become absolute');
    Check(not ParseArgs(['--port', '70000'], ClientDir, Opt) and
      (Pos('--port', Opt.ErrorMsg) > 0), 'options: --port 70000 is rejected');
    Check(not ParseArgs(['--port'], '', Opt) and
      (Pos('needs a value', Opt.ErrorMsg) > 0),
      'options: a flag without its value is rejected');
    Check(not ParseArgs(['--bogus'], ClientDir, Opt) and
      (Pos('--bogus', Opt.ErrorMsg) > 0), 'options: an unknown flag is rejected');
    Check(not ParseArgs(['--client-dir', '/proc'], '', Opt) and
      (Pos('index.html', Opt.ErrorMsg) > 0),
      'options: --client-dir without index.html is rejected');
    Check(ParseArgs(['--help'], '', Opt) and Opt.ShowHelp, 'options: --help');
    Check(ParseArgs(['--selftest=models,chat'], '', Opt) and Opt.SelfTest and
      (string.Join('|', Opt.SelfTestSections) = 'models|chat') and
      ParseArgs(['--selftest'], '', Opt) and Opt.SelfTest and
      (Opt.SelfTestSections = nil),
      'options: --selftest=models,chat names sections, --selftest none');
    Check(not ParseArgs(['--selftest=models,modles'], '', Opt) and
      (Pos('"modles"', Opt.ErrorMsg) > 0) and
      not ParseArgs(['--selftest='], '', Opt),
      'options: an unknown or empty --selftest section is rejected');
    Check(ParseArgs([], ClientDir, Opt) and
      (LaunchOf(Opt).WeightMode = cwmInt4) and LaunchOf(Opt).KVInt8 and
      (LaunchOf(Opt).DefaultKVSlots = csChatServerDefaultKVSlots) and
      (LaunchOf(Opt).CtxLen = 0) and (Opt.TestChatTokenDelayMs = 0) and
      LaunchOf(Opt).Gpu and (LaunchOf(Opt).PrefillWindow = 16) and
      not LaunchOf(Opt).PrefillWindowSet and
      (LaunchOf(Opt).PrefillTailWindow = 0) and (Opt.EngineSettingFlags = []),
      'options: chat defaults are int4, the graphics card on, prefill window 16' +
      ' (the engine''s default rule) and tail window 0, KV int8, 4 slots');
    Check(ParseArgs(['--prefill-window', '16', '--prefill-tail-window', '0',
      '--gpu', '--int4'], ClientDir, Opt) and
      (Opt.EngineSettingFlags = [wesPrecision, wesUseOpenCL, wesPrefillWindow,
      wesPrefillTailWindow]) and (Opt.EngineSettings.WeightMode = cwmInt4) and
      Opt.EngineSettings.UseOpenCL and (Opt.EngineSettings.PrefillWindow = 16) and
      (Opt.EngineSettings.PrefillTailWindow = 0) and
      not LaunchOf(Opt).PrefillWindowSet,
      'options: --prefill-window 16 --prefill-tail-window 0 --gpu --int4 are' +
      ' engine setting flags');
    Check(ParseArgs(['--prefill-window', '32', '--prefill-tail-window', '8'],
      ClientDir, Opt) and (LaunchOf(Opt).PrefillWindow = 32) and
      LaunchOf(Opt).PrefillWindowSet and (LaunchOf(Opt).PrefillTailWindow = 8),
      'options: --prefill-window 32 reaches the engine as a typed window');
    Check(not ParseArgs(['--prefill-window', '1'], ClientDir, Opt) and
      (Pos('--prefill-window must be 0 or a whole number from 2 to 256',
      Opt.ErrorMsg) > 0) and
      not ParseArgs(['--prefill-window', '8', '--prefill-tail-window', '8'],
      ClientDir, Opt) and (Pos('--prefill-tail-window must be', Opt.ErrorMsg) > 0)
      and not ParseArgs(['--prefill-window', 'wide'], ClientDir, Opt),
      'options: a prefill window of 1, a tail window not below the window and' +
      ' a window that is not a number are rejected: ' + Opt.ErrorMsg);
    Check(ParseArgs(['--fp32', '--ctx', '2048', '--max-threads', '3', '--cpu',
      '--gpu-platform', '1', '--gpu-device', '2', '--test-chat-token-delay', '40'],
      ClientDir, Opt) and (LaunchOf(Opt).WeightMode = cwmFP32) and
      not LaunchOf(Opt).KVInt8 and (LaunchOf(Opt).CtxLen = 2048) and
      (LaunchOf(Opt).MaxThreads = 3) and not LaunchOf(Opt).Gpu and
      (LaunchOf(Opt).GpuPlatform = 1) and (LaunchOf(Opt).GpuDevice = 2) and
      (Opt.TestChatTokenDelayMs = 40),
      'options: chat flags --fp32 --ctx --max-threads --cpu --gpu-platform' +
      ' --gpu-device and --test-chat-token-delay');
    Check(ParseArgs(['--int4', '--kv-int8'], ClientDir, Opt) and
      (LaunchOf(Opt).WeightMode = cwmInt4) and LaunchOf(Opt).KVInt8,
      'options: --int4 --kv-int8');
    Check(not ParseArgs(['--ctx', 'many'], ClientDir, Opt) and
      (Opt.ErrorMsg <> ''), 'options: a bad --ctx value is rejected');
    Check(ParseArgs(['--test-music-frame-rate', '2'], ClientDir, Opt) and
      (Opt.TestMusicFrameRate = 2) and
      not ParseArgs(['--test-music-frame-rate', '0'], ClientDir, Opt) and
      (Pos('--test-music-frame-rate', Opt.ErrorMsg) > 0),
      'options: --test-music-frame-rate 2 is taken, 0 is rejected');
    Check(ParseArgs(['--coder', GetTempDir(false)], ClientDir, Opt) and
      (Opt.CoderFolder = ExpandFileName(GetTempDir(false))) and
      ParseArgs(['--coder', GetTempDir(false), '--host', '127.0.0.2'], ClientDir,
      Opt) and ParseArgs(['--port', '9123'], ClientDir, Opt) and
      (Opt.CoderFolder = ''), 'options: --coder FOLDER with a loopback --host;' +
      ' off without it');
    Check(not ParseArgs(['--coder', GetTempDir(false), '--host', '0.0.0.0'],
      ClientDir, Opt) and (Pos('--coder cannot be used with --host 0.0.0.0',
      Opt.ErrorMsg) = 1) and not ParseArgs(['--host', '127.example.org',
      '--coder', GetTempDir(false)], ClientDir, Opt) and
      not ParseArgs(['--host', '127.1', '--coder', GetTempDir(false)], ClientDir,
      Opt) and not ParseArgs(['--host', '127.0.0.256', '--coder',
      GetTempDir(false)], ClientDir, Opt) and not ParseArgs(['--host', '::1',
      '--coder', GetTempDir(false)], ClientDir, Opt) and
      not ParseArgs(['--coder', '/nonexistent/folder'], ClientDir, Opt) and
      (Pos('--coder needs an existing folder', Opt.ErrorMsg) = 1) and
      not ParseArgs(['--coder', ''], ClientDir, Opt),
      'options: --coder is refused with another --host, and without an' +
      ' existing folder');
  end;

  procedure PathChecks(const RootDir: string);
  const
    csAccepted: array[0..7] of string = ('index.html', '', 'css/webui.css',
      'img/examples/', 'js/webui-shell.js', '....html', 'console.html',
      'js/com10.js');
    csRejected: array[0..15] of string = ('../index.html',
      '..%2f..%2fetc/passwd', '%2e%2e/', '%2E%2E%2Fetc%2Fpasswd',
      'css/../../x', '/etc/passwd', '%2fetc%2fpasswd', 'a\..\b',
      '%5c..%5cb', 'x%00.html', 'C:/Windows', '%zz', 'abc%2', '..',
      'css/%2e%2e/%2e%2e/x', 'img/..');
    // Names Windows maps to another file or to a device.
    csAliased: array[0..8] of string = ('index.html.', 'index.html%20',
      'css./webui.css', 'CON', 'nul.txt', 'css/Aux.css', 'com1', 'LPT9.html',
      'js/prn%20.js');
  var
    PathPos: integer;
    FileName, Decoded: string;
    AllAccepted: boolean;

    // True when ResolveStaticPath refuses every one of UrlPaths; prints the others.
    function IsEveryPathRejected(const UrlPaths: array of string): boolean;
    var
      UrlPos: integer;
    begin
      Result := true;
      for UrlPos := 0 to High(UrlPaths) do
        if ResolveStaticPath(RootDir, UrlPaths[UrlPos], FileName) then
        begin
          Result := false;
          WriteLn('  wrongly accepted: "', UrlPaths[UrlPos], '" -> ', FileName);
        end;
    end;

  begin
    FileName := '';
    Decoded := '';
    AllAccepted := true;
    for PathPos := 0 to High(csAccepted) do
      if not (ResolveStaticPath(RootDir, csAccepted[PathPos], FileName) and
        (Pos(IncludeTrailingPathDelimiter(RootDir), FileName) = 1)) then
      begin
        AllAccepted := false;
        WriteLn('  wrongly rejected: "', csAccepted[PathPos], '"');
      end;
    Check(AllAccepted, 'paths: ordinary names resolve inside the client folder');
    Check(ResolveStaticPath(RootDir, '', FileName) and
      (ExtractFileName(FileName) = 'index.html'), 'paths: "" maps to index.html');
    Check(IsEveryPathRejected(csRejected), Format('paths: %d traversal,' +
      ' absolute, backslash, NUL and bad-escape forms are rejected',
      [Length(csRejected)]));
    Check(IsEveryPathRejected(csAliased), Format('paths: %d names ending in "."' +
      ' or " " and device names (CON, NUL, COM1, ...) are rejected',
      [Length(csAliased)]));
    Check(PercentDecode('%41b%2f%2E', Decoded) and (Decoded = 'Ab/.'),
      'paths: percent escapes decode once');
    Check(PercentDecode('%252e', Decoded) and (Decoded = '%2e'),
      'paths: a double-encoded escape decodes to literal text only');
  end;

  procedure ContentTypeChecks();
  begin
    Check((ContentTypeForFile('a.html') = 'text/html; charset=utf-8') and
      (ContentTypeForFile('a.CSS') = 'text/css; charset=utf-8') and
      (ContentTypeForFile('a.js') = 'text/javascript; charset=utf-8') and
      (ContentTypeForFile('a.svg') = 'image/svg+xml') and
      (ContentTypeForFile('a.png') = 'image/png') and
      (ContentTypeForFile('a.jpg') = 'image/jpeg') and
      (ContentTypeForFile('a.jpeg') = 'image/jpeg') and
      (ContentTypeForFile('a.wav') = 'audio/wav') and
      (ContentTypeForFile('a.mid') = 'audio/midi') and
      (ContentTypeForFile('a.json') = 'application/json') and
      (ContentTypeForFile('a.map') = 'application/json') and
      (ContentTypeForFile('a.ico') = 'image/x-icon') and
      (ContentTypeForFile('a.txt') = 'text/plain; charset=utf-8') and
      (ContentTypeForFile('a.srt') = 'application/x-subrip') and
      (ContentTypeForFile('a.vtt') = 'text/vtt; charset=utf-8') and
      (ContentTypeForFile('a.bin') = 'application/octet-stream'),
      'content types: html css js svg png jpg wav mid json map ico txt srt vtt, others' +
      ' octet-stream');
  end;

  procedure JobChecks();
  const
    csSnapshotKeys: array[0..20] of string = ('id', 'kind', 'lane', 'title',
      'state', 'fraction', 'step', 'step_count', 'detail', 'phases',
      'created_ms', 'started_ms', 'finished_ms', 'error', 'cancel_requested',
      'queue_position', 'result', 'bytes_done', 'bytes_total',
      'bytes_per_second', 'eta_seconds');
  var
    JobSystem: TWebUIJobSystem;
    BlockerJob, DoneJob, FailedJob, RunningJob, QueuedJob, DownloadJob,
      AfterJob: TWebUIJob;
    TargetJob, NeverStartedJob: TCancelTargetJob;
    Probes: array[0..3] of TWebUIJob;
    Waiters: array[0..1] of TJobWaiterThread;
    ProbePos, KeyPos: integer;
    Snapshot: TJSONObject;
    AllKeys, AllProbesDone, WasActive, WasQueued, WasRunning,
      NegativeRefused: boolean;
    Lane: TWebUIJobLane;
  begin
    for Lane := Low(TWebUIJobLane) to High(TWebUIJobLane) do
    begin
      ProbeRunning[Lane] := 0;
      ProbeMaxRunning[Lane] := 0;
    end;
    ProbeLanesOverlapped := false;
    JobSystem := TWebUIJobSystem.Create(3);
    try
      // The blocker keeps DoneJob queued long enough to observe it.
      BlockerJob := JobSystem.SubmitHeld(TProbeJob.Create(wjlCompute, 150));
      DoneJob := JobSystem.SubmitHeld(TWebUIDebugJob.Create(wjlCompute, 0.3,
        false, false, 'done'));
      WasQueued := DoneJob.State = wjsQueued;
      WasRunning := WaitForState(DoneJob, wjsRunning, 2000);
      Check(WasQueued and WasRunning and DoneJob.WaitUntilFinished(5000) and
        (DoneJob.State = wjsDone),
        'jobs: a job was seen queued, then running, then done');
      BlockerJob.Release();
      Check(DoneJob.WaitUntilFinished(0) and DoneJob.WaitUntilFinished(0),
        'jobs: a finished job stays signalled for every later wait');
      NegativeRefused := false;
      try
        DoneJob.WaitUntilFinished(-1);
      except
        on E: EArgumentException do NegativeRefused := true;
      end;
      Check(NegativeRefused, 'jobs: WaitUntilFinished refuses a negative timeout');
      Snapshot := JobSystem.Jobs.SnapshotJSON(DoneJob.Id);
      AllKeys := Snapshot <> nil;
      if AllKeys then
        for KeyPos := 0 to High(csSnapshotKeys) do
          if Snapshot.IndexOfName(csSnapshotKeys[KeyPos]) < 0 then
          begin
            AllKeys := false;
            WriteLn('  missing key: ', csSnapshotKeys[KeyPos]);
          end;
      Check(AllKeys, 'jobs: snapshot has every documented key');
      Check(AllKeys and (Snapshot.Get('state', '') = 'done') and
        (Snapshot.Get('fraction', 0.0) = 1.0) and
        (Snapshot.Get('step', 0) = 3) and (Snapshot.Get('step_count', 0) = 3) and
        (Snapshot.Objects['result'].Get('ticks', 0) = 3) and
        (Snapshot.Get('lane', '') = 'compute') and
        (Snapshot.Get('finished_ms', int64(0)) >= Snapshot.Get('started_ms', int64(0))) and
        (Snapshot.Get('started_ms', int64(0)) >= Snapshot.Get('created_ms', int64(0))),
        'jobs: snapshot values of a finished job (fraction 1, 3 of 3 steps, result, times)');
      Snapshot.Free;
      DoneJob.Release();

      FailedJob := JobSystem.SubmitHeld(TWebUIDebugJob.Create(wjlCompute, 0.4,
        true, false, 'failure'));
      Check(FailedJob.WaitUntilFinished(5000) and (FailedJob.State = wjsFailed) and
        (Pos('failed on purpose', FailedJob.ErrorText()) > 0),
        'jobs: an exception in Execute ends the job as failed with its message');
      FailedJob.Release();

      RunningJob := JobSystem.SubmitHeld(TWebUIDebugJob.Create(wjlCompute, 10,
        false, false, 'long'));
      QueuedJob := JobSystem.SubmitHeld(TWebUIDebugJob.Create(wjlCompute, 10,
        false, false, 'queued'));
      Check(WaitForState(RunningJob, wjsRunning, 2000) and
        (QueuedJob.State = wjsQueued), 'jobs: a second compute job waits in the queue');
      Snapshot := JobSystem.Jobs.SnapshotJSON(QueuedJob.Id);
      Check((Snapshot <> nil) and (Snapshot.Get('queue_position', 0) = 1),
        'jobs: the waiting job reports queue_position 1');
      Snapshot.Free;
      Check(JobSystem.Jobs.ActiveCount() = 2, 'jobs: ActiveCount counts queued and running');
      JobSystem.Jobs.RequestCancel(QueuedJob.Id, WasActive);
      Check(WasActive and (QueuedJob.State = wjsCancelled) and
        (RunningJob.State = wjsRunning),
        'jobs: cancelling a queued job ends it at once, the running one goes on');
      JobSystem.Jobs.RequestCancel(RunningJob.Id, WasActive);
      Check(WasActive and RunningJob.WaitUntilFinished(2000) and
        (RunningJob.State = wjsCancelled),
        'jobs: cancelling a running job ends it as cancelled within 2 s');
      Check(JobSystem.Jobs.RequestCancel(RunningJob.Id, WasActive) and not WasActive,
        'jobs: cancelling a finished job changes nothing');
      RunningJob.Release();
      QueuedJob.Release();

      TargetJob := TCancelTargetJob.Create();
      JobSystem.SubmitHeld(TargetJob);
      for ProbePos := 0 to High(Waiters) do
      begin
        Waiters[ProbePos] := TJobWaiterThread.Create(true);
        Waiters[ProbePos].Job := TargetJob;
        Waiters[ProbePos].Start;
      end;
      WaitForState(TargetJob, wjsRunning, 2000);
      Sleep(50);
      JobSystem.Jobs.RequestCancel(TargetJob.Id, WasActive);
      JobSystem.Jobs.RequestCancel(TargetJob.Id, WasActive);
      Check(TargetJob.WaitUntilFinished(2000) and (TargetJob.State = wjsCancelled) and
        (TargetJob.TargetCalls = 1),
        Format('jobs: two cancels call the cancel target once (%d) and the job' +
        ' that then returns normally ends cancelled', [TargetJob.TargetCalls]));
      for ProbePos := 0 to High(Waiters) do Waiters[ProbePos].WaitFor;
      Check(Waiters[0].WaitPassed and Waiters[1].WaitPassed,
        'jobs: two threads waiting on one job both wake when it ends');
      for ProbePos := 0 to High(Waiters) do Waiters[ProbePos].Free;
      TargetJob.Release();

      BlockerJob := JobSystem.SubmitHeld(TProbeJob.Create(wjlCompute, 200));
      NeverStartedJob := TCancelTargetJob.Create();
      JobSystem.SubmitHeld(NeverStartedJob);
      AfterJob := JobSystem.SubmitHeld(TProbeJob.Create(wjlCompute, 10));
      JobSystem.Jobs.RequestCancel(NeverStartedJob.Id, WasActive);
      Check(AfterJob.WaitUntilFinished(5000) and BlockerJob.WaitUntilFinished(0) and
        (NeverStartedJob.State = wjsCancelled) and not NeverStartedJob.Executed and
        (NeverStartedJob.TargetCalls = 0),
        'jobs: a job cancelled before it starts never runs Execute');
      BlockerJob.Release();
      NeverStartedJob.Release();
      AfterJob.Release();

      for ProbePos := 0 to High(Probes) do
        Probes[ProbePos] := JobSystem.SubmitHeld(TProbeJob.Create(wjlCompute, 150));
      DownloadJob := JobSystem.SubmitHeld(TProbeJob.Create(wjlDownload, 300));
      AllProbesDone := true;
      for ProbePos := 0 to High(Probes) do
      begin
        AllProbesDone := Probes[ProbePos].WaitUntilFinished(5000) and
          (Probes[ProbePos].State = wjsDone) and AllProbesDone;
        Probes[ProbePos].Release();
      end;
      AllProbesDone := DownloadJob.WaitUntilFinished(5000) and AllProbesDone;
      DownloadJob.Release();
      Check(AllProbesDone and (ProbeMaxRunning[wjlCompute] = 1),
        'jobs: four compute jobs ran strictly one at a time');
      Check(ProbeLanesOverlapped,
        'jobs: the download lane ran beside a compute job');
      // A lane prunes after its job's finish event fires; prune here to not race it.
      JobSystem.Jobs.PruneFinished();
      Check(JobSystem.Jobs.Count() = 3,
        Format('jobs: finished history pruned to 3 (now %d)', [JobSystem.Jobs.Count()]));
    finally
      JobSystem.Free;
    end;
  end;

  procedure SlotChecks();
  var
    JobSystem: TWebUIJobSystem;
    Factory: TDummyCheckpointFactory;
    SlotJob: TSlotCheckJob;
    WrongThreadRefused: boolean;
  begin
    SlotEventLog := TStringList.Create;
    Factory := TDummyCheckpointFactory.Create;
    JobSystem := TWebUIJobSystem.Create(50);
    try
      SlotJob := TSlotCheckJob.Create('probe', 'Slot checks', wjlCompute);
      SlotJob.Slot := JobSystem.CheckpointSlot;
      SlotJob.Factory := Factory;
      JobSystem.SubmitHeld(SlotJob);
      Check(SlotJob.WaitUntilFinished(5000) and (SlotJob.State = wjsDone),
        'slot: the slot checks ran as a compute job ' + SlotJob.ErrorText());
      SlotJob.Release();
      WrongThreadRefused := false;
      try
        JobSystem.CheckpointSlot.Unload();
      except
        on E: EWebUIWrongThread do WrongThreadRefused := true;
      end;
      Check(WrongThreadRefused and (SlotEventLog[SlotEventLog.Count - 1] = 'load e'),
        'slot: Unload off the compute lane raises and unloads nothing');
    finally
      JobSystem.Free;
    end;
    Check(SlotEventLog[SlotEventLog.Count - 1] = 'unload e',
      'slot: the job system''s destructor unloads what is still loaded');
    Factory.Free;
    FreeAndNil(SlotEventLog);
  end;

  procedure LoopbackChecks(const ClientDir: string);
  var
    Opt: TWebUIOptions;
    JobSystem: TWebUIJobSystem;
    Handler: TWebUIHTTPHandler;
    ServerThread: TServerThread;
    BaseURL, Body, Headers, OutputFile, PartialFile, PartFile, HostLine,
      RawReply: string;
    Code, Port, JobId, Attempt: integer;
    Reply, JobObject: TJSONObject;
    StartTick: QWord;

    function JobState(Id: integer): string;
    var
      StateReply: TJSONObject;
    begin
      Result := '';
      StateReply := ParseJSONObject(HttpCall('GET', BaseURL + '/api/jobs/' +
        IntToStr(Id), '', Code, Headers));
      if (StateReply <> nil) and (StateReply.Find('job') is TJSONObject) then
        Result := StateReply.Objects['job'].Get('state', '');
      StateReply.Free;
    end;

    function WaitJobState(Id: integer; const Wanted: string): boolean;
    begin
      StartTick := GetTickCount64();
      repeat
        if JobState(Id) = Wanted then Exit(true);
        Sleep(50);
      until GetTickCount64() - StartTick > 5000;
      Result := false;
    end;

    function PostDebugJob(const RequestBody: string): integer;
    var
      JobReply: TJSONObject;
    begin
      Result := -1;
      JobReply := ParseJSONObject(HttpCall('POST', BaseURL + '/api/debug/job',
        RequestBody, Code, Headers));
      if (Code = 200) and (JobReply <> nil) and (JobReply.Find('job') is TJSONObject) then
        Result := JobReply.Objects['job'].Get('id', -1);
      JobReply.Free;
    end;

  begin
    Port := FindFreeLoopbackPort();
    Check(Port > 0, Format('loopback: found free port %d on 127.0.0.1', [Port]));
    if Port <= 0 then exit;
    Opt.Host := '127.0.0.1';
    Opt.Port := Port;
    Opt.CheckpointDir := '';
    Opt.DataDir := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-%d', [GetProcessID()]);
    Opt.ClientDir := ClientDir;
    Opt.DebugEndpoints := true;
    Opt.ShowHelp := false;
    Opt.SelfTest := false;
    Opt.ErrorMsg := '';
    BaseURL := Format('http://127.0.0.1:%d', [Port]);
    JobSystem := TWebUIJobSystem.Create(50);
    Handler := TWebUIHTTPHandler.Create(Opt, JobSystem);
    Handler.AddFeature(TWebUIDebugFeature.Create);
    ForceDirectories(Handler.OutputsDir);
    OutputFile := IncludeTrailingPathDelimiter(Handler.OutputsDir) + 'selftest.txt';
    PartialFile := IncludeTrailingPathDelimiter(Handler.OutputsDir) + 'partial.tmp';
    PartFile := IncludeTrailingPathDelimiter(Handler.OutputsDir) + 'partial.part';
    HostLine := Format('Host: 127.0.0.1:%d'#13#10, [Port]);
    with TStringList.Create do
    try
      // 16 bytes: "selftest output" and a line feed.
      Text := 'selftest output';
      SaveToFile(OutputFile);
      SaveToFile(PartialFile);
      SaveToFile(PartFile);
    finally
      Free;
    end;
    ServerThread := TServerThread.Create(true);
    ServerThread.FreeOnTerminate := false;
    ServerThread.Server := CreateWebUIHTTPServer(Handler, Opt.Host, Opt.Port);
    ServerThread.Start;
    try
      Attempt := 0;
      repeat
        Body := HttpCall('GET', BaseURL + '/', '', Code, Headers);
        if Code > 0 then break;
        Inc(Attempt);
        Sleep(50);
      until Attempt > 60;
      Check((Code = 200) and (Pos('<title>CAI Neural API</title>', Body) > 0) and
        (Pos('text/html', Headers) > 0) and (Pos('no-cache', Headers) > 0),
        'loopback: GET / serves index.html as text/html with Cache-Control no-cache');
      HttpCall('GET', BaseURL + '/css/webui.css', '', Code, Headers);
      Check((Code = 200) and (Pos('text/css', Headers) > 0),
        'loopback: GET /css/webui.css is text/css');
      Body := HttpCall('HEAD', BaseURL + '/index.html', '', Code, Headers);
      Check((Code = 200) and (Body = '') and (Pos('Content-Length: ' +
        IntToStr(FileByteCount(ClientDir + '/index.html')), Headers) > 0),
        'loopback: HEAD /index.html sends the length and no body');
      Body := HttpCall('GET', BaseURL + '/api/system', '', Code, Headers);
      Reply := ParseJSONObject(Body);
      Check((Code = 200) and (Reply <> nil) and (Reply.Get('port', 0) = Port) and
        (Reply.Get('started_ms', int64(0)) > 0) and
        (Reply.Get('started_ms', int64(0)) <= Reply.Get('now_ms', int64(0))) and
        (Reply.Get('data_dir', '') = Opt.DataDir) and
        (Reply.Get('checkpoint_dir', '') <> '') and
        (Reply.Get('cpu_threads', 0) > 0) and
        (Reply.Find('loaded_checkpoint') is TJSONObject) and
        (Reply.Find('process_rss_bytes') <> nil) and
        (Reply.Find('total_ram_bytes') <> nil),
        'loopback: GET /api/system has port, started_ms, folders, threads, RAM and the slot');
      {$IFDEF LINUX}
      Check((Reply <> nil) and (Reply.Get('process_rss_bytes', int64(0)) > 0) and
        (Reply.Get('total_ram_bytes', int64(0)) > Reply.Get('process_rss_bytes', int64(0))),
        'loopback: RSS and total RAM are read from /proc on Linux');
      {$ELSE}
      Skip('loopback: RSS and total RAM are read from /proc on Linux',
        'the server reads RAM figures only on Linux');
      {$ENDIF}
      Reply.Free;
      HttpCall('GET', BaseURL + '/..%2f..%2fetc/passwd', '', Code, Headers);
      Check(Code = 403, Format('loopback: GET /..%%2f..%%2fetc/passwd is refused (%d)', [Code]));
      HttpCall('GET', BaseURL + '/%2e%2e/', '', Code, Headers);
      Check(Code = 403, Format('loopback: GET /%%2e%%2e/ is refused (%d)', [Code]));
      HttpCall('GET', BaseURL + '/files/%2e%2e/%2e%2e/etc/passwd', '', Code, Headers);
      Check(Code = 403, Format('loopback: GET /files/%%2e%%2e/... is refused (%d)', [Code]));
      HttpCall('GET', BaseURL + '/no-such-file.html', '', Code, Headers);
      Check(Code = 404, 'loopback: a missing file is 404');
      Body := HttpCall('GET', BaseURL + '/files/selftest.txt', '', Code, Headers);
      Check((Code = 200) and (Pos('selftest output', Body) = 1) and
        (Pos('text/plain', Headers) > 0), 'loopback: /files/ serves the outputs folder');
      Body := HttpCall('GET', BaseURL + '/api/nothing', '', Code, Headers);
      Check((Code = 404) and (Pos('"error"', Body) > 0),
        'loopback: an unknown /api/ address is a JSON 404');
      Check(HasSecurityHeaders(Headers),
        'loopback: a 404 carries the security headers');
      HttpCall('GET', BaseURL + '/index.html', '', Code, Headers);
      Check((Code = 200) and HasSecurityHeaders(Headers),
        'loopback: a static file carries the security headers');
      HttpCall('GET', BaseURL + '/api/system', '', Code, Headers);
      Check((Code = 200) and HasSecurityHeaders(Headers),
        'loopback: an API reply carries the security headers');
      HttpCall('GET', BaseURL + '/files/partial.tmp', '', Code, Headers);
      Check(Code = 404, 'loopback: a .tmp file a job is still writing is 404');
      HttpCall('GET', BaseURL + '/files/partial.part', '', Code, Headers);
      Check(Code = 404, 'loopback: a .part file is 404');

      // Range requests.
      Body := HttpCallWithHeaders('GET', BaseURL + '/files/selftest.txt', '',
        ['Range: bytes=0-3'], Code, Headers);
      Check((Code = 206) and (Body = 'self') and
        (Pos('Content-Range: bytes 0-3/16', Headers) > 0) and
        (Pos('Accept-Ranges: bytes', Headers) > 0),
        'range: bytes=0-3 is 206 "self" with Content-Range bytes 0-3/16');
      Body := HttpCallWithHeaders('GET', BaseURL + '/files/selftest.txt', '',
        ['Range: bytes=9-'], Code, Headers);
      Check((Code = 206) and (Body = 'output'#10) and
        (Pos('Content-Range: bytes 9-15/16', Headers) > 0),
        'range: bytes=9- is the rest of the file');
      Body := HttpCallWithHeaders('GET', BaseURL + '/files/selftest.txt', '',
        ['Range: bytes=-7'], Code, Headers);
      Check((Code = 206) and (Body = 'output'#10),
        'range: bytes=-7 is the last 7 bytes');
      Body := HttpCallWithHeaders('GET', BaseURL + '/files/selftest.txt', '',
        ['Range: bytes=16-'], Code, Headers);
      Check((Code = 416) and (Pos('Content-Range: bytes */16', Headers) > 0),
        'range: bytes=16- of a 16-byte file is 416 with Content-Range bytes */16');
      Body := HttpCallWithHeaders('GET', BaseURL + '/files/selftest.txt', '',
        ['Range: bytes=5-x'], Code, Headers);
      Check((Code = 200) and (Length(Body) = 16),
        'range: a malformed range is ignored (200, whole file)');
      Body := HttpCallWithHeaders('GET', BaseURL + '/index.html', '',
        ['Range: bytes=0-14'], Code, Headers);
      Check((Code = 206) and (Length(Body) = 15),
        'range: the client folder answers ranges too');
      Body := HttpCallWithHeaders('HEAD', BaseURL + '/files/selftest.txt', '',
        ['Range: bytes=0-3'], Code, Headers);
      Check((Code = 206) and (Body = '') and (Pos('Content-Length: 4', Headers) > 0),
        'range: HEAD with a range sends the range length and no body');

      // Methods.
      HttpCall('POST', BaseURL + '/api/system', '', Code, Headers);
      Check((Code = 405) and (Pos('Allow: GET', Headers) > 0),
        'methods: POST /api/system is 405 with Allow: GET');
      HttpCall('PUT', BaseURL + '/index.html', '', Code, Headers);
      Check((Code = 405) and (Pos('Allow: GET, HEAD', Headers) > 0),
        'methods: PUT /index.html is 405 with Allow: GET, HEAD');
      HttpCall('GET', BaseURL + '/api/jobs/1/cancel', '', Code, Headers);
      Check((Code = 405) and (Pos('Allow: POST', Headers) > 0),
        'methods: GET /api/jobs/1/cancel is 405 with Allow: POST');
      HttpCall('GET', BaseURL + '/api/jobs/+1', '', Code, Headers);
      Check(Code = 404, 'jobs api: an id with a sign is 404');
      HttpCall('GET', BaseURL + '/api/jobs/0x1', '', Code, Headers);
      Check(Code = 404, 'jobs api: a hexadecimal id is 404');

      // Request validation.
      RawReply := RawHttpExchange(Port, 'GET /api/system HTTP/1.1'#13#10 +
        Format('Host: attacker.example:%d'#13#10#13#10, [Port]));
      Check(RawStatusCode(RawReply) = 403,
        Format('requests: a foreign Host header is 403 (%d)', [RawStatusCode(RawReply)]));
      RawReply := RawHttpExchange(Port, 'GET /api/system HTTP/1.0'#13#10#13#10);
      Check(RawStatusCode(RawReply) = 403,
        Format('requests: a request without Host is 403 (%d)', [RawStatusCode(RawReply)]));
      Check(HasSecurityHeaders(RawReply),
        'requests: a refused request carries the security headers');
      RawReply := RawHttpExchange(Port, 'GET /api/system HTTP/1.1'#13#10 +
        Format('Host: localhost:%d'#13#10#13#10, [Port]));
      Check(RawStatusCode(RawReply) = 200,
        Format('requests: Host localhost:<port> is accepted (%d)', [RawStatusCode(RawReply)]));
      RawReply := RawHttpExchange(Port, 'POST /api/debug/job HTTP/1.1'#13#10 +
        HostLine + 'Content-Type: application/json'#13#10 +
        'Content-Length: 2000000'#13#10#13#10);
      Check(RawStatusCode(RawReply) = 413,
        Format('requests: a 2 MB body is 413 without being read (%d)',
        [RawStatusCode(RawReply)]));
      HttpCallWithHeaders('POST', BaseURL + '/api/debug/job', '{"seconds":0.1}',
        ['Content-Type: text/plain'], Code, Headers);
      Check(Code = 415, Format('requests: a text/plain POST is 415 (%d)', [Code]));
      HttpCallWithHeaders('POST', BaseURL + '/api/jobs/1/cancel', '',
        ['Origin: http://attacker.example'], Code, Headers);
      Check(Code = 403, Format('requests: a POST from a foreign Origin is 403 (%d)', [Code]));
      HttpCallWithHeaders('POST', BaseURL + '/api/jobs/1/cancel', '',
        ['Origin: null'], Code, Headers);
      Check(Code = 403, Format('requests: a POST from Origin null is 403 (%d)', [Code]));
      Body := HttpCallWithHeaders('POST', BaseURL + '/api/debug/job',
        '{"seconds":0.1}', ['Origin: ' + BaseURL], Code, Headers);
      Check((Code = 200) and (Pos('Access-Control', Headers) = 0),
        'requests: a JSON POST from this page''s Origin is accepted, no CORS headers');
      JobId := -1;
      Reply := ParseJSONObject(Body);
      if (Reply <> nil) and (Reply.Find('job') is TJSONObject) then
        JobId := Reply.Objects['job'].Get('id', -1);
      Reply.Free;
      WaitJobState(JobId, 'done');

      JobId := PostDebugJob('{"seconds":0.3}');
      Check(JobId > 0, 'loopback: POST /api/debug/job creates a job');
      Check(WaitJobState(JobId, 'done'), 'loopback: the debug job runs to done');
      JobId := PostDebugJob('{"seconds":20,"lane":"download"}');
      Check(WaitJobState(JobId, 'running'), 'loopback: a download-lane debug job runs');
      Body := HttpCall('POST', BaseURL + '/api/jobs/' + IntToStr(JobId) + '/cancel',
        '', Code, Headers);
      Check(Code = 200, 'loopback: POST /api/jobs/<id>/cancel answers 200');
      Check(WaitJobState(JobId, 'cancelled'), 'loopback: the cancelled job ends as cancelled');
      HttpCall('POST', BaseURL + '/api/jobs/' + IntToStr(JobId) + '/cancel', '',
        Code, Headers);
      Check(Code = 409, 'loopback: cancelling it again is 409');
      Body := HttpCall('GET', BaseURL + '/api/jobs', '', Code, Headers);
      Reply := ParseJSONObject(Body);
      JobObject := nil;
      if (Reply <> nil) and (Reply.Find('jobs') is TJSONArray) and
        (Reply.Arrays['jobs'].Count = 3) then
        JobObject := Reply.Arrays['jobs'].Objects[0];
      Check((Code = 200) and (JobObject <> nil) and
        (JobObject.Get('id', 0) = JobId) and (Reply.Get('now_ms', int64(0)) > 0) and
        (JobObject.Find('phases') is TJSONArray),
        'loopback: GET /api/jobs lists the jobs, newest first, with now_ms and phases');
      Reply.Free;
    finally
      // The program's shutdown order: stop accepting, cancel, server, jobs.
      Handler.RequestStop();
      ServerThread.WaitFor;
      JobSystem.Jobs.CancelAll();
      Check(ServerThread.RunError = '', 'loopback: the server stopped cleanly ' +
        ServerThread.RunError);
      ServerThread.Server.Free;
      ServerThread.Free;
      DeleteFile(OutputFile);
      DeleteFile(PartialFile);
      DeleteFile(PartFile);
      RemoveDir(Handler.OutputsDir);
      RemoveDir(Opt.DataDir);
      Handler.Free;
      JobSystem.Free;
    end;
  end;

  // Points the Hub cache at TempRoot/cache, written as ExpandFileName gives it
  // (IsSafeCheckpointPath compares with that form); returns that folder.
  function UseTestCacheDir(const TempRoot: string): string;
  begin
    Result := ExpandFileName(TempRoot + '/cache');
    HubSetCacheDir(Result);
  end;

  procedure CopyFixture(const Source, Target: string);
  var
    SourceStream, TargetStream: TFileStream;
  begin
    SourceStream := TFileStream.Create(Source, fmOpenRead or fmShareDenyNone);
    try
      TargetStream := TFileStream.Create(Target, fmCreate);
      try
        TargetStream.CopyFrom(SourceStream, 0);
      finally
        TargetStream.Free;
      end;
    finally
      SourceStream.Free;
    end;
  end;

  // Copies the files below Source into Target, creating its folders.
  procedure CopyFixtureTree(const Source, Target: string);
  var
    Info: TSearchRec;
  begin
    ForceDirectories(Target);
    if FindFirst(IncludeTrailingPathDelimiter(Source) + '*', faAnyFile, Info) = 0
    then
    try
      repeat
        if (Info.Name = '.') or (Info.Name = '..') then continue;
        if (Info.Attr and faDirectory) <> 0 then
          CopyFixtureTree(IncludeTrailingPathDelimiter(Source) + Info.Name,
            IncludeTrailingPathDelimiter(Target) + Info.Name)
        else CopyFixture(IncludeTrailingPathDelimiter(Source) + Info.Name,
          IncludeTrailingPathDelimiter(Target) + Info.Name);
      until FindNext(Info) <> 0;
    finally
      FindClose(Info);
    end;
  end;

  procedure WriteTextFile(const FileName, Content: string);
  var
    Lines: TStringList;
  begin
    ForceDirectories(ExtractFileDir(FileName));
    Lines := TStringList.Create;
    try
      Lines.Text := Content;
      Lines.SaveToFile(FileName);
    finally
      Lines.Free;
    end;
  end;

  // Bytes as the whole file FileName, creating its folder.
  procedure SaveBytes(const FileName, Bytes: string);
  var
    Stream: TFileStream;
  begin
    ForceDirectories(ExtractFileDir(FileName));
    Stream := TFileStream.Create(FileName, fmCreate);
    try
      if Bytes <> '' then Stream.WriteBuffer(Bytes[1], Length(Bytes));
    finally
      Stream.Free;
    end;
  end;

  // A catalogue with one recommended entry per task; Extra is appended to the
  // checkpoints list, Replace* changes the text before parsing.
  function TestCatalogueText(const Extra, ReplaceFrom, ReplaceTo: string): string;
  begin
    Result := '{"version": 1, "checkpoints": [' +
      '{"id": "fake-a", "name": "Fake A", "task": "chat", "family": "chat-engine",' +
      ' "description": "d", "recommended": true, "size_bytes": 350100,' +
      ' "sources": [{"repo": "test/fake", "files": ["config.json", "a.bin",' +
      ' "slow.bin"], "optional_files": ["missing-optional.json"],' +
      ' "weights": ["unet/w"], "url_files": [{"url":' +
      ' "https://example.invalid/dict.json", "file": "misaki/dict.json"}]}]},' +
      '{"id": "fake-b", "name": "Fake B", "task": "music", "family": "musicgen",' +
      ' "description": "d", "recommended": true, "size_bytes": 50000,' +
      ' "sources": [{"repo": "test/fake", "files": ["config.json"],' +
      ' "weights": ["unet/w"]}]},' +
      '{"id": "fake-c", "name": "Fake C", "task": "speech", "family": "kokoro",' +
      ' "description": "d", "recommended": true, "size_bytes": 1000,' +
      ' "sources": [{"repo": "test/fake2", "files": ["config.json"]}],' +
      ' "voices": {"default": "af_heart", "ids": ["af_heart", "bf_emma"]}},' +
      '{"id": "fake-d", "name": "Fake D", "task": "image", "family": "stable-diffusion",' +
      ' "description": "d", "recommended": true, "size_bytes": 1000,' +
      ' "sources": [{"repo": "test/broken", "files": ["absent.json"]}],' +
      ' "sizes": [{"name": "Square", "width": 512, "height": 512}]},' +
      '{"id": "fake-e", "name": "Fake E", "task": "image", "family": "stable-diffusion",' +
      ' "description": "d", "recommended": false, "size_bytes": 1000,' +
      ' "sources": [{"repo": "test/fake", "weights": ["absent/w"]}]}' +
      Extra + ']}';
    if ReplaceFrom <> '' then
      Result := StringReplace(Result, ReplaceFrom, ReplaceTo, []);
  end;

  // Loads Text into a new catalogue; '' when it loads, else the message.
  function CatalogueError(const Text: string): string;
  var
    Catalogue: TWebUICheckpointCatalogue;
  begin
    Result := '';
    Catalogue := TWebUICheckpointCatalogue.Create;
    try
      try
        Catalogue.LoadFromJSONText(Text, 'test.json');
      except
        on E: EWebUICatalogueError do Result := E.Message;
      end;
    finally
      Catalogue.Free;
    end;
  end;

  procedure CatalogueChecks();
  const
    csBadCases: array[0..20, 0..2] of string = (
      ('"task": "chat"', '"task": "video"', 'entry 1 ("fake-a"), field "task"'),
      ('"size_bytes": 50000,', '', 'entry 2 ("fake-b"), field "size_bytes" is missing'),
      ('"recommended": true, "size_bytes": 50000', '"recommended": false, "size_bytes": 50000',
        'task "music" has 0 entries'),
      ('"family": "chat-engine",', '"family": "chat-engine", "colour": 1,', 'field "colour" is not known'),
      ('"task": "image", "family": "stable-diffusion",', '"task": "image", "family": "musicgen",',
        'entry 4 ("fake-d"), field "family" must be "stable-diffusion" or "qwen-image-2.1" for task "image"'),
      ('"a.bin"', '"../a.bin"', 'item 2: "../a.bin" is not a usable file name'),
      ('"id": "fake-b"', '"id": "fake-a"', 'entry 2 ("fake-a"), field "id" is used'),
      ('"id": "fake-b"', '"id": "Fake B"', 'field "id" may hold only'),
      ('"https://example.invalid', '"file:///etc', 'the url must start with https://'),
      ('"ids": ["af_heart", "bf_emma"]', '"ids": ["bf_emma"]', 'field "default" must be one of'),
      ('"sources": [{"repo": "test/fake2"', '"sources": [{"repox": "test/fake2"',
        'entry 3 ("fake-c"), sources item 1, field "repox" is not known'),
      ('"version": 1', '"version": 3', 'top level, field "version" must be 1.'),
      ('"version": 1,', '', 'top level, field "version" must be 1.'),
      ('"version": 1', '"version": 1, "extra": 0', 'top level, field "extra" is not known'),
      ('"id": "fake-b"', '"id": ".."', 'field "id" must not be "." or ".."'),
      ('"size_bytes": 50000', '"size_bytes": 50000.5', 'field "size_bytes" must be a whole number'),
      ('"size_bytes": 50000', '"size_bytes": "50000"', 'field "size_bytes" must be a whole number'),
      ('"size_bytes": 50000', '"size_bytes": 1000000000000000000', 'field "size_bytes" must be a whole number'),
      ('"https://example.invalid', '"http://example.invalid', 'the url must start with https://'),
      ('"width": 512', '"width": 512.5', 'fields "width" and "height" must be whole numbers'),
      ('"files": ["config.json", "a.bin"', '"files": ["config.json", "misaki/dict.json", "a.bin"',
        'sources item 1 lists the file "misaki/dict.json" twice'));
  var
    Catalogue: TWebUICheckpointCatalogue;
    CaseIndex, RepoPos: integer;
    ErrorText: string;
    AllMessages, IsSame: boolean;
    MusicEntry, SpeechEntry, QwenSmallEntry, QwenLargeEntry: TWebUICheckpointEntry;
    RepoFiles: TMusicGenRepoFilesArray;
    ItemList: TWebUICheckpointItems;
    ItemPos: integer;
    HasRequiredDefault, HasOptionalOther: boolean;
  begin
    Check(CatalogueError(TestCatalogueText('', '', '')) = '',
      'catalogue: the test catalogue loads');
    Check(Pos('test.json is not valid JSON', CatalogueError('{"checkpoints": [')) = 1,
      'catalogue: broken JSON names the file');
    AllMessages := true;
    for CaseIndex := 0 to High(csBadCases) do
    begin
      ErrorText := CatalogueError(TestCatalogueText('', csBadCases[CaseIndex, 0],
        csBadCases[CaseIndex, 1]));
      if Pos(csBadCases[CaseIndex, 2], ErrorText) = 0 then
      begin
        AllMessages := false;
        WriteLn('  case ', CaseIndex + 1, ': "', ErrorText, '"');
      end;
    end;
    Check(AllMessages, Format('catalogue: %d malformed catalogues each name the' +
      ' entry and the field', [Length(csBadCases)]));
    ErrorText := CatalogueError('{"version": 2, "group": "g", "name": "G",' +
      ' "maker": "M", "task": "chat", "family": "chat-engine", "description":' +
      ' "d", "licence_kind": "open", "variants": [{"id": "g-1", "name": "G",' +
      ' "recommended": true, "size_bytes": 5, "sources": [{"repo": "t/g",' +
      ' "files": ["x"]}]}]}');
    Check(Pos('test.json: this is a version 2 file (one group), which is read' +
      ' only inside a catalogue folder', ErrorText) = 1,
      'catalogue: a lone version 2 file is refused, pointing at the folder: ' +
      ErrorText);
    ErrorText := CatalogueError(TestCatalogueText(', {"id": "fake-f", "name": "F",' +
      ' "task": "image", "family": "stable-diffusion", "description": "d", "recommended": true,' +
      ' "size_bytes": 5, "sources": [{"repo": "t/e", "files": ["x"]}]}', '', ''));
    Check(Pos('task "image" has 2 entries marked "recommended"', ErrorText) > 0,
      'catalogue: two recommended entries of one task are refused');
    Catalogue := TWebUICheckpointCatalogue.Create;
    try
      ErrorText := '';
      try
        Catalogue.LoadFromPath(WebUIDefaultCataloguePath());
      except
        on E: Exception do ErrorText := E.Message;
      end;
      Check((ErrorText = '') and (Catalogue.Count() >= 4) and
        (Catalogue.Recommended('chat') <> nil) and
        (Catalogue.Recommended('speech') <> nil) and
        (Catalogue.Recommended('music') <> nil) and
        (Catalogue.Recommended('image') <> nil),
        Format('catalogue: the folder webui/catalogue loads (%d models, one' +
        ' recommended per task) %s', [Catalogue.Count(), ErrorText]));
      QwenLargeEntry := Catalogue.FindById('qwen2.5-3b-instruct');
      QwenSmallEntry := Catalogue.FindById('qwen2.5-0.5b-instruct');
      Check((QwenLargeEntry <> nil) and (QwenSmallEntry <> nil) and
        (QwenLargeEntry.GroupId = 'qwen2.5-instruct') and
        (QwenSmallEntry.GroupId = 'qwen2.5-instruct') and
        (QwenLargeEntry.GroupName = 'Qwen2.5 Instruct') and
        (QwenLargeEntry.Variant = '3B') and (QwenLargeEntry.Maker = 'Qwen') and
        (QwenLargeEntry.LicenceKind = 'non-commercial') and
        (QwenSmallEntry.LicenceKind = 'open') and (QwenSmallEntry.Licence = '') and
        (Catalogue.Entries()[0].Id = 'gemma-4-e2b-it') and
        (Length(Catalogue.Entries()[0].AttachmentKinds) = 2) and
        (Catalogue.Entries()[Catalogue.Count() - 1].Task = 'cutout') and
        (Catalogue.FindById('qwen3-0.6b') <> nil) and
        (Catalogue.FindById('qwen3-0.6b').RamBytes = 0) and
        (Length(Catalogue.Version) = 16),
        'catalogue: groups and variants: Qwen2.5 3B overrides the group''s' +
        ' open licence with non-commercial; chat first (Gemma 4 E2B, which takes' +
        ' pictures and sounds), cutout last; Qwen3 has' +
        ' no ram_bytes; version ' + Catalogue.Version);
      MusicEntry := Catalogue.Recommended('music');
      RepoFiles := MusicGenSessionFiles(DefaultMusicGenRepos());
      IsSame := (MusicEntry <> nil) and
        (Length(MusicEntry.Sources) = Length(RepoFiles));
      if IsSame then
        for RepoPos := 0 to High(RepoFiles) do
          IsSame := IsSame and (MusicEntry.Sources[RepoPos].RepoId =
            RepoFiles[RepoPos].RepoId) and
            (Length(MusicEntry.Sources[RepoPos].FileNames) =
            Length(RepoFiles[RepoPos].FileNames)) and
            (Length(MusicEntry.Sources[RepoPos].OptionalFileNames) =
            Length(RepoFiles[RepoPos].OptionalFileNames));
      Check(IsSame, 'catalogue: the music sources are MusicGenSessionFiles' +
        '(DefaultMusicGenRepos)');
      SpeechEntry := Catalogue.Recommended('speech');
      HasRequiredDefault := false;
      HasOptionalOther := false;
      if SpeechEntry <> nil then
      begin
        ItemList := SpeechEntry.Items();
        for ItemPos := 0 to High(ItemList) do
        begin
          if (ItemList[ItemPos].Kind = wciRequired) and
            (ItemList[ItemPos].FileName = 'voices/' + SpeechEntry.DefaultVoice +
            '.pt') then HasRequiredDefault := true;
          if (ItemList[ItemPos].Kind = wciOptional) and
            (Pos('voices/', ItemList[ItemPos].FileName) = 1) then
            HasOptionalOther := true;
        end;
      end;
      Check(HasRequiredDefault and HasOptionalOther,
        'catalogue: the default voice is a required file, the others optional');
    finally
      Catalogue.Free;
    end;
  end;

  // A catalogue folder of 3000 entries in a temp folder: load time, reply
  // sizes, no disk read per entry for /api/catalogue, the state list, errors.
  procedure CatalogueFolderChecks(const ClientDir: string);
  const
    csChatGroupCount = 999;
    // Changes to the text of GroupText('chat', ..., 'g0002', ...).
    csBadGroupCases: array[0..7, 0..2] of string = (
      ('"variant": "2B",', '"variant": "2B", "group": "x",', 'variant 2, field "group" is not known'),
      ('"maker": "Maker",', '', 'top level, field "maker" is missing'),
      ('"licence_kind": "open"', '"licence_kind": "free"', 'variant 1 ("g0002-v1"), field "licence_kind" must be "open"'),
      ('"licence_kind": "open",', '', 'variant 1 ("g0002-v1"), field "licence_kind" is missing'),
      ('"group": "g0002"', '"group": "G G"', 'top level, field "group" may hold only'),
      ('"variants": [', '"variants": [], "sources": [', 'field "variants" must be a list with at least one'),
      ('"id": "g0002-v2"', '"id": "g0002-v1"', 'variant 2 ("g0002-v1"), field "id" is used by an earlier entry'),
      ('"size_bytes": 1000, ', '', 'variant 1 ("g0002-v1"), field "size_bytes" is missing'));
  var
    Opt: TWebUIOptions;
    Catalogue: TWebUICheckpointCatalogue;
    JobSystem: TWebUIJobSystem;
    Handler: TWebUIHTTPHandler;
    ServerThread: TServerThread;
    TempRoot, CacheRoot, OldCacheDir, Folder, BaseURL, Headers, Body,
      ErrorText, CatalogueBody, GoodText, BadFile: string;
    Code, Port, GroupPos: integer;
    StartTick: QWord;
    LoadMs, FirstStatesMs, CatalogueMs, StatesMs, RescanMs, AddMs,
      RemoveMs: QWord;
    AddedItem: TJSONObject;
    AddedEntry, ListedEntry: TWebUICheckpointEntry;
    VersionBefore, TextBefore: string;
    IsRemoved: boolean;
    ScanCount, FolderBytesBefore, FolderBytesAfter, PartBytes, ScannedMs: int64;
    CaseIndex: integer;
    AllMessages: boolean;
    PartFile: string;
    BytesOnDisk: int64;
    Reply: TJSONObject;
    Entry, OtherEntry: TWebUICheckpointEntry;

    function GroupFileName(const Task, GroupId: string): string;
    begin
      Result := Folder + PathDelim + Task + PathDelim + GroupId + '.json';
    end;

    // A group of VariantCount variants <GroupId>-v<n>, each with the files
    // config.json and w.bin in the repo synthetic/<id>; Extra goes on the group.
    function GroupText(const Task, Family, GroupId, Extra: string;
      VariantCount: integer; IsRecommended: boolean): string;
    var
      VariantPos: integer;
      VariantId: string;
    begin
      Result := Format('{"version": 2, "group": "%s", "name": "Group %s",' +
        ' "maker": "Maker", "task": "%s", "family": "%s", "description":' +
        ' "A synthetic model.", "licence_kind": "open"%s, "variants": [',
        [GroupId, GroupId, Task, Family, Extra]);
      for VariantPos := 1 to VariantCount do
      begin
        VariantId := Format('%s-v%d', [GroupId, VariantPos]);
        if VariantPos > 1 then Result := Result + ',';
        Result := Result + Format('{"id": "%s", "variant": "%dB", "name":' +
          ' "Model %s", "recommended": %s, "size_bytes": 1000, "sources":' +
          ' [{"repo": "synthetic/%s", "files": ["config.json", "w.bin"]}]',
          [VariantId, VariantPos, VariantId,
          BoolToStr(IsRecommended and (VariantPos = 1), 'true', 'false'),
          VariantId]);
        // One variant with its own licence, as Qwen2.5 3B has.
        if (GroupId = 'g0001') and (VariantPos = 2) then
          Result := Result + ', "licence": "Licence: L.", "licence_kind":' +
            ' "non-commercial"';
        Result := Result + '}';
      end;
      Result := Result + ']}';
    end;

    // The files of VariantId in the test cache: both (true) or config.json.
    procedure PutFiles(const VariantId: string; IsComplete: boolean);
    begin
      WriteTextFile(HubLocalPath('synthetic/' + VariantId, 'config.json'), '{}');
      if IsComplete then
        WriteTextFile(HubLocalPath('synthetic/' + VariantId, 'w.bin'), 'w');
    end;

    // Loads Folder into a new catalogue; '' when it loads, else the message.
    function FolderError(): string;
    var
      LoadedCatalogue: TWebUICheckpointCatalogue;
    begin
      Result := '';
      LoadedCatalogue := TWebUICheckpointCatalogue.Create;
      try
        try
          LoadedCatalogue.LoadFromPath(Folder);
        except
          on E: EWebUICatalogueError do Result := E.Message;
        end;
      finally
        LoadedCatalogue.Free;
      end;
    end;

    // The ids in the "checkpoints" of Text, "id=state;" each.
    function ListedStates(const Text: string): string;
    var
      Parsed: TJSONObject;
      EntryPos: integer;
    begin
      Result := '';
      Parsed := ParseJSONObject(Text);
      try
        if (Parsed = nil) or not (Parsed.Find('checkpoints') is TJSONArray) then
          exit;
        for EntryPos := 0 to Parsed.Arrays['checkpoints'].Count - 1 do
          Result := Result + Parsed.Arrays['checkpoints'].Objects[EntryPos].Get(
            'id', '') + '=' + Parsed.Arrays['checkpoints'].Objects[EntryPos].Get(
            'state', '') + ';';
      finally
        Parsed.Free;
      end;
    end;

  begin
    Reply := nil;
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-folder-%d', [GetProcessID()]);
    Folder := TempRoot + PathDelim + 'catalogue';
    OldCacheDir := HubGetCacheDir;
    CacheRoot := UseTestCacheDir(TempRoot);
    for GroupPos := 1 to csChatGroupCount do
      WriteTextFile(GroupFileName('chat', Format('g%.4d', [GroupPos])),
        GroupText('chat', 'chat-engine', Format('g%.4d', [GroupPos]), '', 3,
        GroupPos = 1));
    WriteTextFile(GroupFileName('speech', 'voice'), GroupText('speech', 'kokoro',
      'voice', ', "voices": {"default": "af_heart", "ids": ["af_heart"]}', 1,
      true));
    WriteTextFile(GroupFileName('music', 'tune'), GroupText('music', 'musicgen',
      'tune', '', 1, true));
    WriteTextFile(GroupFileName('image', 'picture'), GroupText('image',
      'stable-diffusion', 'picture', '', 1, true));
    PutFiles('g0005-v1', true);
    PutFiles('g0007-v2', true);
    PutFiles('g0009-v3', false);
    Catalogue := TWebUICheckpointCatalogue.Create;
    StartTick := GetTickCount64();
    ErrorText := '';
    try
      Catalogue.LoadFromPath(Folder);
    except
      on E: Exception do ErrorText := E.Message;
    end;
    LoadMs := GetTickCount64() - StartTick;
    Entry := Catalogue.FindById('g0001-v2');
    OtherEntry := Catalogue.FindById('g0001-v1');
    Check((ErrorText = '') and (Catalogue.Count() = 3000) and
      (Catalogue.Entries()[0] = OtherEntry) and
      (Catalogue.Entries()[2999].Id = 'picture-v1') and (Entry <> nil) and
      (Entry.GroupId = 'g0001') and (Entry.GroupName = 'Group g0001') and
      (Entry.Variant = '2B') and (Entry.Maker = 'Maker') and
      (Entry.Description = 'A synthetic model.') and
      (Entry.LicenceKind = 'non-commercial') and (Entry.Licence = 'Licence: L.')
      and (OtherEntry.LicenceKind = 'open') and (OtherEntry.Licence = '') and
      not Entry.IsAddedByUser,
      Format('catalogue folder: 1002 group files, %d entries load in %d ms in' +
      ' order (chat files by name, image last); group fields reach each' +
      ' variant, a variant''s licence replaces the group''s %s',
      [Catalogue.Count(), LoadMs, ErrorText]));
    // Every ?rescan=1 below reads the disk; the interval has its own check.
    Catalogue.RescanMinIntervalMs := 0;
    Port := FindFreeLoopbackPort();
    BaseURL := Format('http://127.0.0.1:%d', [Port]);
    Opt := Default(TWebUIOptions);
    Opt.Host := '127.0.0.1';
    Opt.Port := Port;
    Opt.DataDir := TempRoot + '/data';
    Opt.ClientDir := ClientDir;
    JobSystem := TWebUIJobSystem.Create(50);
    Handler := TWebUIHTTPHandler.Create(Opt, JobSystem);
    Handler.AddFeature(TWebUICheckpointFeature.Create(Catalogue));
    ServerThread := TServerThread.Create(true);
    ServerThread.FreeOnTerminate := false;
    ServerThread.Server := CreateWebUIHTTPServer(Handler, Opt.Host, Opt.Port);
    ServerThread.Start;
    try
      StartTick := GetTickCount64();
      repeat
        HttpCall('GET', BaseURL + '/api/system', '', Code, Headers);
        if Code = 200 then break;
        Sleep(50);
      until GetTickCount64() - StartTick > 3000;
      ScanCount := Catalogue.EntryScanCount();
      StartTick := GetTickCount64();
      Body := HttpCall('GET', BaseURL + '/api/checkpoint-states', '', Code, Headers);
      FirstStatesMs := GetTickCount64() - StartTick;
      Check((Code = 200) and (ScanCount = 0) and
        (Catalogue.EntryScanCount() = 3000) and (ListedStates(Body) =
        'g0005-v1=on_disk;g0007-v2=on_disk;g0009-v3=partial;'),
        Format('catalogue folder: the first GET /api/checkpoint-states reads' +
        ' each entry once (%d reads, %d ms) and lists only the 3 entries that' +
        ' are not missing (%d bytes): %s', [Catalogue.EntryScanCount(),
        FirstStatesMs, Length(Body), ListedStates(Body)]));
      ScanCount := Catalogue.EntryScanCount();
      StartTick := GetTickCount64();
      CatalogueBody := HttpCall('GET', BaseURL + '/api/catalogue', '', Code,
        Headers);
      CatalogueMs := GetTickCount64() - StartTick;
      Reply := ParseJSONObject(CatalogueBody);
      Check((Code = 200) and (Reply <> nil) and
        (Reply.Get('catalogue_version', '') = Catalogue.Version) and
        (Reply.Find('checkpoints') is TJSONArray) and
        (Reply.Arrays['checkpoints'].Count = 3000) and
        (Reply.Arrays['checkpoints'].Objects[1].Get('licence_kind', '') =
        'non-commercial') and
        (Reply.Arrays['checkpoints'].Objects[1].Get('group', '') = 'g0001') and
        (Reply.Arrays['checkpoints'].Objects[1].Get('repo', '') =
        'synthetic/g0001-v2') and
        (Reply.Arrays['checkpoints'].Objects[1].Find('state') = nil) and
        not Reply.Arrays['checkpoints'].Objects[1].Get('added_by_user', true) and
        (Pos('ETag: "' + Catalogue.Version + '"', Headers) > 0) and
        (Catalogue.EntryScanCount() = ScanCount),
        Format('catalogue folder: GET /api/catalogue lists 3000 entries without' +
        ' state in %d bytes (%d ms) with an ETag and reads no entry''s files',
        [Length(CatalogueBody), CatalogueMs]));
      FreeAndNil(Reply);
      Body := HttpCallWithHeaders('GET', BaseURL + '/api/catalogue', '',
        ['If-None-Match: "' + Catalogue.Version + '"'], Code, Headers);
      Check((Code = 304) and (Body = ''),
        'catalogue folder: GET /api/catalogue with the ETag in If-None-Match' +
        ' is 304 without a body');
      Reply := ParseJSONObject(HttpCall('GET', BaseURL + '/api/system', '', Code,
        Headers));
      Check((Reply <> nil) and (Reply.Get('catalogue_version', '') =
        Catalogue.Version), 'catalogue folder: GET /api/system has the' +
        ' catalogue_version');
      FreeAndNil(Reply);

      PutFiles('g0500-v1', true);
      StartTick := GetTickCount64();
      Body := HttpCall('GET', BaseURL + '/api/checkpoint-states', '', Code, Headers);
      StatesMs := GetTickCount64() - StartTick;
      Check((Code = 200) and (Pos('g0500', Body) = 0) and
        (Catalogue.EntryScanCount() = ScanCount),
        Format('catalogue folder: GET /api/checkpoint-states serves the stored' +
        ' states (%d ms, no entry read): a file another program wrote does not' +
        ' show yet', [StatesMs]));
      StartTick := GetTickCount64();
      Body := HttpCall('GET', BaseURL + '/api/checkpoint-states?rescan=1', '',
        Code, Headers);
      RescanMs := GetTickCount64() - StartTick;
      Check((Code = 200) and (Pos('g0500-v1=on_disk;', ListedStates(Body)) > 0)
        and (Catalogue.EntryScanCount() = ScanCount + 3000),
        Format('catalogue folder: ?rescan=1 reads every entry again (%d ms) and' +
        ' shows it: %s', [RescanMs, ListedStates(Body)]));
      HttpCall('GET', BaseURL + '/api/checkpoint-states?rescan=yes', '', Code,
        Headers);
      Check(Code = 400, 'catalogue folder: ?rescan other than 1 is 400');
      Catalogue.RescanMinIntervalMs := 60000;
      ScanCount := Catalogue.EntryScanCount();
      HttpCall('GET', BaseURL + '/api/checkpoint-states?rescan=1', '', Code, Headers);
      Check((Code = 200) and not Catalogue.RescanAll() and
        (Catalogue.EntryScanCount() = ScanCount),
        'catalogue folder: a rescan asked for within the interval of the last' +
        ' one (?rescan=1, RescanAll) reuses its result');
      Catalogue.RescanMinIntervalMs := 0;
      ScanHookCatalogue := Catalogue;
      ScanHookEntry := Catalogue.FindById('g0600-v1');
      Catalogue.OnScanRead := @ScanReadHook;
      Check(Catalogue.RescanAll() and (Catalogue.OnScanRead = nil) and
        (Catalogue.StoredDiskState(ScanHookEntry, BytesOnDisk) = wdsOnDisk),
        'catalogue folder: a refresh between a scan''s disk reads and their' +
        ' storing is kept (the scan read the entry as missing)');
      Catalogue.ReadScanTotals(FolderBytesBefore, ScannedMs);
      PutFiles('g0700-v1', true);
      PartFile := HubLocalPath('synthetic/g0701-v1', 'w.bin') + '.part';
      WriteTextFile(PartFile, '12345');
      Catalogue.RefreshEntryDiskStates(Catalogue.FindById('g0700-v1'));
      Catalogue.RefreshEntryDiskStates(Catalogue.FindById('g0701-v1'));
      Catalogue.ReadScanTotals(FolderBytesAfter, ScannedMs);
      PartBytes := FolderBytesAfter - FolderBytesBefore;
      // The two new files and the .part file, as written (line ends differ).
      Body := Format('%d, %d', [FileByteCount(HubLocalPath('synthetic/g0700-v1',
        'config.json')) + FileByteCount(HubLocalPath('synthetic/g0700-v1',
        'w.bin')), FileByteCount(PartFile)]);
      DeleteFile(PartFile);
      Catalogue.RefreshEntryDiskStates(Catalogue.FindById('g0701-v1'));
      Catalogue.ReadScanTotals(FolderBytesAfter, ScannedMs);
      Check(Format('%d, %d', [FolderBytesAfter - FolderBytesBefore,
        PartBytes - (FolderBytesAfter - FolderBytesBefore)]) = Body,
        Format('catalogue folder: folder_bytes follows refreshes: + the two' +
        ' new files, + a .part file, - it again when it goes (%d and %d;' +
        ' expected %s)', [FolderBytesAfter - FolderBytesBefore, PartBytes, Body]));
      Reply := ParseJSONObject(HttpCall('GET', BaseURL +
        '/api/checkpoints/g0001-v2', '', Code, Headers));
      Check((Code = 200) and (Reply <> nil) and
        (Reply.Find('checkpoint') is TJSONObject) and
        (Reply.Objects['checkpoint'].Get('variant', '') = '2B') and
        (Reply.Objects['checkpoint'].Get('family', '') = 'chat-engine') and
        (Reply.Objects['checkpoint'].Get('state', '') = 'missing') and
        (Reply.Objects['checkpoint'].Find('folders') is TJSONArray),
        'catalogue folder: GET /api/checkpoints/<id> gives one entry with its' +
        ' state and folders');
      FreeAndNil(Reply);
      HttpCall('GET', BaseURL + '/api/checkpoints/nope', '', Code, Headers);
      Check(Code = 404, 'catalogue folder: GET /api/checkpoints/<unknown id> is 404');
      HttpCall('GET', BaseURL + '/api/checkpoints/g0001-v2/download', '', Code,
        Headers);
      Check((Code = 405) and (Pos('Allow: POST', Headers) > 0),
        'catalogue folder: GET of /api/checkpoints/<id>/download is 405');

      // One added model at 3000 entries: the cost of one change of the lists.
      Catalogue.LoadAddedModels(TempRoot + PathDelim + 'data' + PathDelim +
        csWebUIAddedModelsFile);
      VersionBefore := Catalogue.Version;
      TextBefore := Catalogue.CatalogueText;
      AddedItem := ParseJSONObject('{"name": "Big List Model", "task": "chat",' +
        ' "family": "chat-engine", "description": "d", "size_bytes": 10,' +
        ' "licence": "l", "sources": [{"repo": "hubtest/Big-List", "model_repo":' +
        ' true, "files": ["tokenizer.json"]}], "maker": "hubtest",' +
        ' "added_by_user": true, "added_ms": 1}');
      StartTick := GetTickCount64();
      AddedEntry := Catalogue.AddUserEntry(AddedItem, ListedEntry);
      AddMs := GetTickCount64() - StartTick;
      AddedItem.Free;
      Body := Catalogue.CatalogueText;
      Check((AddedEntry <> nil) and (Catalogue.Count() = 3001) and
        (Catalogue.Entries()[3000] = AddedEntry) and
        (Catalogue.FindById('added.hubtest.big-list') = AddedEntry) and
        (Catalogue.Version <> VersionBefore) and
        (Pos('"id":"added.hubtest.big-list"', Body) > 0) and
        (Pos('"catalogue_version":"' + Catalogue.Version + '"', Body) = 2),
        Format('catalogue folder: adding a model at 3000 entries takes %d ms' +
        ' (new lists and indexes, a %d-byte catalogue body, the file saved);' +
        ' it is listed last with a new catalogue_version', [AddMs,
        Length(Body)]));
      StartTick := GetTickCount64();
      IsRemoved := (AddedEntry <> nil) and
        Catalogue.RemoveUserEntry(AddedEntry.Id);
      RemoveMs := GetTickCount64() - StartTick;
      Check(IsRemoved and (Catalogue.Count() = 3000) and
        (Catalogue.FindById('added.hubtest.big-list') = nil) and
        (Catalogue.Version = VersionBefore) and
        (Catalogue.CatalogueText = TextBefore),
        Format('catalogue folder: removing it takes %d ms and gives back the' +
        ' same catalogue_version and body as before', [RemoveMs]));
    finally
      FreeAndNil(Reply);
      Handler.RequestStop();
      ServerThread.WaitFor;
      JobSystem.Jobs.CancelAll();
      ServerThread.Server.Free;
      ServerThread.Free;
      Handler.Free;
      JobSystem.Free;
      Catalogue.Free;
      HubSetCacheDir(OldCacheDir);
    end;

    // Each bad file is named; the folder is whole again after each case.
    BadFile := GroupFileName('chat', 'g0002');
    GoodText := GroupText('chat', 'chat-engine', 'g0002', '', 3, false);
    WriteTextFile(BadFile, '{"version": 2,');
    ErrorText := FolderError();
    Check(Pos(BadFile + ' is not valid JSON', ErrorText) = 1,
      'catalogue folder: broken JSON names the file: ' + ErrorText);
    WriteTextFile(BadFile, StringReplace(GoodText, '"maker"', '"colour": 1,' +
      ' "maker"', []));
    ErrorText := FolderError();
    Check(Pos(BadFile + ': top level, field "colour" is not known', ErrorText) = 1,
      'catalogue folder: an unknown field names the file and the field: ' +
      ErrorText);
    WriteTextFile(BadFile, StringReplace(GoodText, '"id": "g0002-v3"',
      '"id": "g0001-v3"', []));
    ErrorText := FolderError();
    Check((Pos(BadFile + ': variant 3 ("g0001-v3"), field "id" is used in ' +
      GroupFileName('chat', 'g0001') + ' too', ErrorText) = 1),
      'catalogue folder: an id in two files names both files: ' + ErrorText);
    WriteTextFile(BadFile, StringReplace(GoodText, '"group": "g0002"',
      '"group": "g0003"', []));
    ErrorText := FolderError();
    Check(Pos(BadFile + ': top level, field "group" must be "g0002", the file' +
      ' name without .json', ErrorText) = 1,
      'catalogue folder: a group that is not the file name is refused: ' +
      ErrorText);
    WriteTextFile(BadFile, StringReplace(GoodText, '"recommended": false',
      '"recommended": true', []));
    ErrorText := FolderError();
    Check((Pos('task "chat" has 2 entries marked "recommended" ("g0001-v1" in ' +
      GroupFileName('chat', 'g0001') + ', "g0002-v1" in ' + BadFile + ')',
      ErrorText) > 0), 'catalogue folder: two recommended entries in two files' +
      ' name both: ' + ErrorText);
    WriteTextFile(BadFile, TestCatalogueText('', '', ''));
    ErrorText := FolderError();
    Check(Pos(BadFile + ': top level, field "version" must be 2 in a catalogue' +
      ' folder', ErrorText) = 1, 'catalogue folder: a version 1 file inside the' +
      ' folder is refused: ' + ErrorText);
    WriteTextFile(BadFile, GoodText);
    WriteTextFile(GroupFileName('music', 'g0002'), StringReplace(GroupText(
      'music', 'musicgen', 'g0002', '', 1, false), '"id": "g0002-v1"',
      '"id": "tune-2"', []));
    ErrorText := FolderError();
    DeleteFile(GroupFileName('music', 'g0002'));
    Check(Pos('the group "g0002" is in ' + BadFile + ' and in ' +
      GroupFileName('music', 'g0002'), ErrorText) > 0,
      'catalogue folder: one group in two task folders names both files: ' +
      ErrorText);
    WriteTextFile(GroupFileName('image', 'wrong-task'), GroupText('chat',
      'chat-engine', 'wrong-task', '', 1, false));
    ErrorText := FolderError();
    DeleteFile(GroupFileName('image', 'wrong-task'));
    Check(Pos(GroupFileName('image', 'wrong-task') + ': top level, field' +
      ' "task" must be "image", the name of its folder', ErrorText) = 1,
      'catalogue folder: a file in another task''s folder is refused: ' +
      ErrorText);
    ForceDirectories(Folder + PathDelim + 'video');
    ErrorText := FolderError();
    RemoveDir(Folder + PathDelim + 'video');
    Check((Pos(Folder + ': the folder "video" is not a task', ErrorText) = 1) and
      (FolderError() = ''), 'catalogue folder: a folder that is not a task is' +
      ' refused; the folder loads again once whole: ' + ErrorText);
    AllMessages := true;
    for CaseIndex := 0 to High(csBadGroupCases) do
    begin
      WriteTextFile(BadFile, StringReplace(GoodText, csBadGroupCases[CaseIndex, 0],
        csBadGroupCases[CaseIndex, 1], []));
      ErrorText := FolderError();
      if Pos(BadFile + ': ' , ErrorText) <> 1 then AllMessages := false;
      if Pos(csBadGroupCases[CaseIndex, 2], ErrorText) = 0 then
      begin
        AllMessages := false;
        WriteLn('  group case ', CaseIndex + 1, ': "', ErrorText, '"');
      end;
    end;
    WriteTextFile(BadFile, GoodText);
    Check(AllMessages, Format('catalogue folder: %d malformed groups each name' +
      ' the file, the variant and the field', [Length(csBadGroupCases)]));
    ForceDirectories(Folder + PathDelim + '.git' + PathDelim + 'objects');
    ForceDirectories(Folder + PathDelim + '__MACOSX' + PathDelim + 'chat');
    WriteTextFile(Folder + PathDelim + '.DS_Store', 'x');
    WriteTextFile(Folder + PathDelim + 'chat' + PathDelim + '._g0001.json', 'x');
    WriteTextFile(Folder + PathDelim + 'chat' + PathDelim + '.#g0002.json', 'x');
    WriteTextFile(Folder + PathDelim + 'chat' + PathDelim + 'notes.txt', 'x');
    ErrorText := FolderError();
    Check(ErrorText = '', 'catalogue folder: hidden names (.git, .DS_Store,' +
      ' ._x.json, .#x.json), __MACOSX and files not ending in .json are' +
      ' ignored: ' + ErrorText);
    RemoveFolderTree(Folder + PathDelim + '.git');
    RemoveFolderTree(Folder + PathDelim + '__MACOSX');
    DeleteFile(Folder + PathDelim + '.DS_Store');
    DeleteFile(Folder + PathDelim + 'chat' + PathDelim + '._g0001.json');
    DeleteFile(Folder + PathDelim + 'chat' + PathDelim + '.#g0002.json');
    DeleteFile(Folder + PathDelim + 'chat' + PathDelim + 'notes.txt');
    RenameFile(Folder + PathDelim + 'music', Folder + PathDelim + 'Music');
    WriteTextFile(Folder + PathDelim + 'Music' + PathDelim + 'Tune2.json',
      GroupText('music', 'musicgen', 'tune2', '', 1, false));
    ErrorText := FolderError();
    DeleteFile(Folder + PathDelim + 'Music' + PathDelim + 'Tune2.json');
    RenameFile(Folder + PathDelim + 'Music', Folder + PathDelim + 'music');
    Check(ErrorText = '', 'catalogue folder: task folder and file names match' +
      ' letter case aside (Music/Tune2.json for group "tune2"): ' + ErrorText);
    if DirectoryExists(Folder + PathDelim + 'IMAGE') then
      Skip('catalogue folder: two folders of one task in other letter case are' +
        ' refused', 'the file system ignores letter case')
    else
    begin
      ForceDirectories(Folder + PathDelim + 'IMAGE');
      ErrorText := FolderError();
      RemoveDir(Folder + PathDelim + 'IMAGE');
      Check(Pos('the folders "', ErrorText) > 0,
        'catalogue folder: two folders of one task in other letter case are' +
        ' refused: ' + ErrorText);
    end;
    RemoveFolderTree(CacheRoot);
    RemoveFolderTree(TempRoot);
  end;

  procedure CheckpointLoopbackChecks(const ClientDir: string);
  var
    Opt: TWebUIOptions;
    Catalogue: TWebUICheckpointCatalogue;
    JobSystem: TWebUIJobSystem;
    Handler: TWebUIHTTPHandler;
    ServerThread: TServerThread;
    FakeHub: TFakeHubThread;
    Loader: TBlockingLoader;
    LoadJob: TLoadAsJob;
    Fetcher: THubFetcher;
    UnetDir, IndexFile: string;
    ClosedPort: integer;
    TempRoot, CacheRoot, OldCacheDir, BaseURL, HubURL, Headers, Body, Detail,
      ErrorText, OutsideDir: string;
    {$IFDEF UNIX}
    FakeDir: string;
    {$ENDIF}
    Code, Port, HubPort, FirstJobId, JobId, SecondId: integer;
    Reply, JobObject, EntryObject, StatesReply: TJSONObject;
    Fraction: double;
    StartTick: QWord;
    BytesOnDisk: int64;
    Local: TWebUICheckpointLocal;
    IsSeen: boolean;
    CutFile: string;
    PartBytes, InfoBytes, FolderBytes, FolderBytesAfter, ScannedMs: int64;

    function FakePath(const Repo, FileName: string): string;
    begin
      Result := HubLocalPath(Repo, FileName);
    end;

    // The entry of GET /api/checkpoints/<Id>, which reads its files first
    // (owned by Reply, freed by the caller).
    function DetailEntry(const Id: string): TJSONObject;
    begin
      Result := nil;
      FreeAndNil(Reply);
      Reply := ParseJSONObject(HttpCall('GET', BaseURL + '/api/checkpoints/' + Id,
        '', Code, Headers));
      if (Reply <> nil) and (Reply.Find('checkpoint') is TJSONObject) then
        Result := Reply.Objects['checkpoint'];
    end;

    function EntryState(const Id: string): string;
    begin
      EntryObject := DetailEntry(Id);
      if EntryObject = nil then Result := '' else Result := EntryObject.Get('state', '');
    end;

    // The ids, states and download errors of GET /api/checkpoint-states,
    // "id=state=error;" each.
    function StatesText(): string;
    var
      StatesReply: TJSONObject;
      Entries: TJSONArray;
      EntryPos: integer;
    begin
      Result := '';
      StatesReply := ParseJSONObject(HttpCall('GET', BaseURL +
        '/api/checkpoint-states', '', Code, Headers));
      try
        if (StatesReply = nil) or not (StatesReply.Find('checkpoints') is TJSONArray)
        then exit;
        Entries := StatesReply.Arrays['checkpoints'];
        for EntryPos := 0 to Entries.Count - 1 do
          Result := Result + Entries.Objects[EntryPos].Get('id', '') + '=' +
            Entries.Objects[EntryPos].Get('state', '') + '=' +
            Entries.Objects[EntryPos].Get('download_error', '') + ';';
      finally
        StatesReply.Free;
      end;
    end;

    function JobSnapshot(Id: integer): TJSONObject;
    var
      JobReply: TJSONObject;
    begin
      Result := nil;
      JobReply := ParseJSONObject(HttpCall('GET', BaseURL + '/api/jobs/' +
        IntToStr(Id), '', Code, Headers));
      if (JobReply <> nil) and (JobReply.Find('job') is TJSONObject) then
        Result := TJSONObject(JobReply.Objects['job'].Clone);
      JobReply.Free;
    end;

    function WaitJob(Id: integer; const Wanted: string; TimeoutMs: integer): boolean;
    var
      Snapshot: TJSONObject;
      State: string;
    begin
      StartTick := GetTickCount64();
      repeat
        Snapshot := JobSnapshot(Id);
        State := '';
        if Snapshot <> nil then State := Snapshot.Get('state', '');
        if State = 'failed' then ErrorText := Snapshot.Get('error', '');
        Snapshot.Free;
        if State = Wanted then Exit(true);
        Sleep(20);
      until GetTickCount64() - StartTick > QWord(TimeoutMs);
      Result := false;
    end;

    function PostDownload(const Id: string): integer;
    var
      PostReply: TJSONObject;
    begin
      Result := -1;
      PostReply := ParseJSONObject(HttpCall('POST', BaseURL + '/api/checkpoints/' +
        Id + '/download', '', Code, Headers));
      if (Code = 200) and (PostReply <> nil) and (PostReply.Find('job') is TJSONObject) then
        Result := PostReply.Objects['job'].Get('id', -1);
      PostReply.Free;
    end;

    // Cancels a download of cut-a inside cut.bin; the size of the part it
    // leaves, 0 when the download did not go so.
    function CancelInsideCutFile(): int64;
    var
      Snapshot: TJSONObject;
      CutJobId: integer;
      BytesDone: int64;
    begin
      Result := 0;
      FakeHub.CutGate.ResetEvent;
      CutJobId := PostDownload('cut-a');
      StartTick := GetTickCount64();
      repeat
        BytesDone := 0;
        Snapshot := JobSnapshot(CutJobId);
        // config.json has 2 bytes.
        if Snapshot <> nil then BytesDone := Snapshot.Get('bytes_done', int64(0));
        Snapshot.Free;
        if BytesDone <= 2 then Sleep(10);
      until (BytesDone > 2) or (GetTickCount64() - StartTick > 5000);
      HttpCall('POST', BaseURL + '/api/jobs/' + IntToStr(CutJobId) + '/cancel',
        '', Code, Headers);
      FakeHub.CutGate.SetEvent;
      if WaitJob(CutJobId, 'cancelled', 5000) and FileExists(CutFile + '.part') then
        Result := FileByteCount(CutFile + '.part');
    end;

  begin
    Reply := nil;
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-ckpt-%d', [GetProcessID()]);
    OldCacheDir := HubGetCacheDir;
    CacheRoot := UseTestCacheDir(TempRoot);
    OutsideDir := TempRoot + '/outside';
    ForceDirectories(CacheRoot);
    ForceDirectories(OutsideDir);
    Catalogue := TWebUICheckpointCatalogue.Create;
    Catalogue.LoadFromJSONText(TestCatalogueText(',{"id": "cut-a", "name":' +
      ' "Cut A", "task": "chat", "family": "chat-engine", "description": "d",' +
      ' "recommended": false, "size_bytes": 200002, "sources": [{"repo":' +
      ' "test/cut", "files": ["config.json", "cut.bin"]}]},{"id": "cut-b",' +
      ' "name": "Cut B", "task": "chat", "family": "chat-engine",' +
      ' "description": "d", "recommended": false, "size_bytes": 200000,' +
      ' "sources": [{"repo": "test/cut", "files": ["cut.bin"]}]}', '', ''),
      'test.json');
    SlotEventLog := TStringList.Create;
    Loader := TBlockingLoader.Create;
    Port := FindFreeLoopbackPort();
    HubPort := FindFreeLoopbackPort();
    Check((Port > 0) and (HubPort > 0) and (HubPort <> Port),
      Format('models: free ports %d (server) and %d (fake Hub)', [Port, HubPort]));
    BaseURL := Format('http://127.0.0.1:%d', [Port]);
    HubURL := Format('http://127.0.0.1:%d', [HubPort]);
    FakeHub := TFakeHubThread.Create(HubPort);
    FakeHub.Start;
    Opt := Default(TWebUIOptions);
    Opt.Host := '127.0.0.1';
    Opt.Port := Port;
    Opt.DataDir := TempRoot + '/data';
    Opt.ClientDir := ClientDir;
    JobSystem := TWebUIJobSystem.Create(50);
    Handler := TWebUIHTTPHandler.Create(Opt, JobSystem);
    Handler.AddFeature(TWebUICheckpointFeature.Create(Catalogue, HubURL));
    ServerThread := TServerThread.Create(true);
    ServerThread.FreeOnTerminate := false;
    ServerThread.Server := CreateWebUIHTTPServer(Handler, Opt.Host, Opt.Port);
    ServerThread.Start;
    try
      // State from the disk.
      StartTick := GetTickCount64();
      repeat
        EntryState('fake-a');
        if Code = 200 then break;
        Sleep(50);
      until GetTickCount64() - StartTick > 3000;
      StatesReply := ParseJSONObject(HttpCall('GET', BaseURL +
        '/api/checkpoint-states', '', Code, Headers));
      Check((EntryState('fake-a') = 'missing') and (EntryObject.Get('bytes_on_disk',
        int64(-1)) = 0) and (StatesReply <> nil) and
        (StatesReply.Get('folder', '') = CacheRoot) and
        (StatesReply.Get('free_bytes', int64(0)) > 0) and
        (EntryObject.Find('job_id') is TJSONNull) and
        (EntryObject.Arrays['folders'].Strings[0] =
        ExtractFileDir(FakePath('test/fake', 'config.json'))),
        'models: GET /api/checkpoints/<id>: missing, 0 bytes, folders;' +
        ' GET /api/checkpoint-states: folder, free space');
      StatesReply.Free;
      HttpCall('GET', BaseURL + '/api/checkpoints', '', Code, Headers);
      Check(Code = 404, 'models: GET /api/checkpoints, the old list, is an' +
        ' unknown address (404)');
      WriteTextFile(FakePath('test/fake', 'a.bin') + '.part', 'partial');
      Check((EntryState('fake-a') = 'missing') and
        (EntryObject.Get('bytes_on_disk', int64(-1)) = 0),
        'models: a .part file without its .part.info file does not count');
      WriteTextFile(FakePath('test/fake', 'config.json'), '{}');
      Check(StatesText() = '', 'models: GET /api/checkpoint-states without' +
        ' ?rescan=1 does not show a file another program wrote (stored states);' +
        ' GET /api/checkpoints/<id> below does');
      IsSeen := (EntryState('fake-a') = 'partial') and
        (EntryState('fake-b') = 'partial');
      BytesOnDisk := EntryObject.Get('bytes_on_disk', int64(0));
      Check(IsSeen and (BytesOnDisk = 3), Format('models: one file of two' +
        ' entries makes both partial, %d bytes on disk', [BytesOnDisk]));
      Check(not Catalogue.ResolveLocal('fake-b', Local, ErrorText) and
        (Pos('only partly downloaded', ErrorText) > 0) and
        not Catalogue.ResolveLocal('fake-c', Local, ErrorText) and
        (Pos('is not downloaded yet', ErrorText) > 0) and
        not Catalogue.ResolveLocal('nope', Local, ErrorText),
        'models: ResolveLocal refuses partial, missing and unknown ids in words');

      // Download, dedupe, progress, 409 while downloading, cancel.
      UnetDir := ExtractFileDir(FakePath('test/fake', 'unet/w.safetensors'));
      ForceDirectories(UnetDir);
      FirstJobId := PostDownload('fake-a');
      SecondId := PostDownload('fake-a');
      Check((FirstJobId > 0) and (SecondId = FirstJobId),
        'models: a second download request returns the same job');
      IsSeen := false;
      Detail := '';
      Fraction := -1;
      StartTick := GetTickCount64();
      repeat
        JobObject := JobSnapshot(FirstJobId);
        if JobObject <> nil then
        begin
          Detail := JobObject.Get('detail', '');
          Fraction := JobObject.Get('fraction', -1.0);
          IsSeen := Pos(csFakeHubSlowFile, Detail) > 0;
          JobObject.Free;
        end;
        if not IsSeen then Sleep(10);
      until IsSeen or (GetTickCount64() - StartTick > 5000);
      Check(IsSeen and (Detail = 'File 3 of 6: slow.bin') and (Fraction > 0) and
        (Fraction < 1), Format('models: progress "%s", fraction %.2f', [Detail,
        Fraction]));
      Check((EntryState('fake-a') = 'downloading') and
        (EntryObject.Get('job_id', 0) = FirstJobId),
        'models: GET /api/checkpoints/<id> shows downloading with the job id');
      Body := StatesText();
      Check(Pos('fake-a=downloading=;', Body) > 0,
        'models: GET /api/checkpoint-states shows the download: ' + Body);
      Body := HttpCall('DELETE', BaseURL + '/api/checkpoints/fake-a', '', Code, Headers);
      Check((Code = 409) and (Pos('Fake A is downloading', Body) > 0),
        'models: DELETE while downloading is 409 with a sentence');
      HttpCall('DELETE', BaseURL + '/api/checkpoints/fake-b', '', Code, Headers);
      Check((Code = 200) and FileExists(FakePath('test/fake', 'config.json')) and
        DirectoryExists(UnetDir),
        'models: deleting another entry keeps a file and a folder the download' +
        ' will use');
      HttpCall('POST', BaseURL + '/api/jobs/' + IntToStr(FirstJobId) + '/cancel',
        '', Code, Headers);
      // The fake Hub answers slow.bin only now, after the cancel request.
      FakeHub.SlowGate.SetEvent;
      Check(WaitJob(FirstJobId, 'cancelled', 5000) and
        FileExists(FakePath('test/fake', 'a.bin')) and
        not FileExists(FakePath('test/fake', csFakeHubSlowFile)) and
        not FileExists(FakePath('test/fake', csFakeHubSlowFile) + '.part') and
        (EntryState('fake-a') = 'partial'),
        'models: cancel in the middle keeps finished files, leaves no part' +
        ' file when the server sends no ETag');

      // Retry resumes after the kept files; optional 404 is skipped.
      JobId := PostDownload('fake-a');
      ErrorText := '';
      IsSeen := (JobId > 0) and (JobId <> FirstJobId) and WaitJob(JobId, 'done',
        10000);
      Check(IsSeen, 'models: the retry is a new job that ends done ' + ErrorText);
      JobObject := JobSnapshot(JobId);
      Check((JobObject <> nil) and (JobObject.Get('fraction', 0.0) = 1.0) and
        (JobObject.Find('bytes_done') <> nil) and
        (JobObject.Find('eta_seconds') <> nil),
        'models: the finished job has fraction 1 and the transfer fields');
      JobObject.Free;
      Check(FakeHub.ServedCount(csFakeHubPrefix + 'a.bin') = 1,
        Format('models: the retry did not fetch a finished file again (%d GETs)',
        [FakeHub.ServedCount(csFakeHubPrefix + 'a.bin')]));
      Check(FakeHub.ServedCount(csFakeHubPrefix + 'missing-optional.json') = 1,
        'models: an optional file that answers 404 is skipped');
      Check(FileExists(FakePath('test/fake', 'misaki/dict.json')) and
        (FakeHub.ServedCount('/__url/example.invalid/dict.json') = 1),
        'models: a URL file comes through the test server''s /__url/ form');
      IsSeen := EntryState('fake-a') = 'on_disk';
      // config.json is the 3-byte file written above, kept as found.
      BytesOnDisk := EntryObject.Get('bytes_on_disk', int64(0));
      Check(IsSeen and (BytesOnDisk = 3 + 100000 + 200000 + 50000 + 11) and
        (EntryState('fake-b') = 'on_disk'),
        Format('models: both entries on disk, %d bytes', [BytesOnDisk]));
      Check(Catalogue.ResolveLocal('fake-a', Local, ErrorText) and
        (Local.SourceDirs[0] = ExtractFileDir(FakePath('test/fake', 'config.json'))),
        'models: ResolveLocal gives the snapshot folder of an on-disk entry');

      // A server with an ETag: the file in progress resumes.
      CutFile := FakePath('test/cut', 'cut.bin');
      PartBytes := CancelInsideCutFile();
      Body := StatesText();
      IsSeen := (EntryState('cut-a') = 'partial') and
        (EntryObject.Get('bytes_on_disk', int64(0)) = 2 + PartBytes) and
        (EntryState('cut-b') = 'partial') and
        (EntryObject.Get('bytes_on_disk', int64(0)) = PartBytes);
      Check(IsSeen and (PartBytes > 0) and (PartBytes < csFakeHubCutBytes) and
        FileExists(CutFile + '.part.info') and (Pos('cut-a=partial=;', Body) > 0)
        and (Pos('cut-b=partial=;', Body) > 0), Format('models: a cancel inside a' +
        ' file keeps a part of %d bytes that counts for both entries of the' +
        ' file: %s', [PartBytes, Body]));
      Check(not Catalogue.ResolveLocal('cut-b', Local, ErrorText) and
        (Pos('only partly downloaded', ErrorText) > 0),
        'models: ResolveLocal refuses an entry that has only a part');
      Catalogue.ReadScanTotals(FolderBytes, ScannedMs);
      InfoBytes := FileByteCount(CutFile + '.part.info');
      FreeAndNil(Reply);
      Reply := ParseJSONObject(HttpCall('DELETE', BaseURL +
        '/api/checkpoints/cut-b', '', Code, Headers));
      Catalogue.ReadScanTotals(FolderBytesAfter, ScannedMs);
      Check((Code = 200) and (Reply <> nil) and
        (Reply.Get('freed_bytes', int64(0)) = PartBytes) and
        (FolderBytes - FolderBytesAfter = PartBytes + InfoBytes) and
        not FileExists(CutFile + '.part') and
        not FileExists(CutFile + '.part.info') and
        FileExists(FakePath('test/cut', 'config.json')) and
        (EntryState('cut-b') = 'missing') and (EntryState('cut-a') = 'partial'),
        'models: DELETE of one entry deletes the part and its .part.info file,' +
        ' and freed_bytes and folder_bytes count it');
      PartBytes := CancelInsideCutFile();
      JobId := PostDownload('cut-a');
      Check(WaitJob(JobId, 'done', 5000) and (EntryState('cut-a') = 'on_disk') and
        (FakeHub.CutRanges.Count = 3) and (FakeHub.CutRanges[2] =
        Format('bytes=%d-|"v1"', [PartBytes])) and
        (FileBytes(CutFile) = FakeHubCutBody()) and
        not FileExists(CutFile + '.part') and
        not FileExists(CutFile + '.part.info'), 'models: the retry asks for the' +
        ' rest of the file only and completes it: ' + FakeHub.CutRanges.CommaText);

      JobId := PostDownload('fake-c');
      Check(WaitJob(JobId, 'done', 5000) and (EntryState('fake-c') = 'on_disk') and
        (EntryObject.Arrays['voices'].Objects[0].Get('on_disk', false)) and
        not (EntryObject.Arrays['voices'].Objects[1].Get('on_disk', true)),
        'models: a missing optional voice is skipped; voices report on_disk');
      ErrorText := '';
      JobId := PostDownload('fake-d');
      IsSeen := WaitJob(JobId, 'failed', 5000);
      Check(IsSeen and (Pos('has no file absent.json', ErrorText) > 0),
        'models: a failed download gives a plain sentence: ' + ErrorText);
      Check((EntryState('fake-d') = 'missing') and
        (Pos('absent.json', EntryObject.Get('download_error', '')) > 0),
        'models: GET /api/checkpoints/<id> keeps the failure text in download_error');
      Body := StatesText();
      Check((Pos('fake-d=missing=', Body) > 0) and (Pos('fake-e', Body) = 0) and
        (Pos('fake-a=on_disk=;', Body) > 0),
        'models: GET /api/checkpoint-states lists a missing entry only with a' +
        ' download_error: ' + Body);
      ErrorText := '';
      JobId := PostDownload('fake-e');
      IsSeen := WaitJob(JobId, 'failed', 5000);
      Check(IsSeen and (Pos('has no file absent/w.safetensors.index.json or' +
        ' absent/w.safetensors.', ErrorText) > 0),
        'models: no weights names the layouts tried: ' + ErrorText);
      ClosedPort := FindFreeLoopbackPort();
      Fetcher := THubFetcher.Create();
      ErrorText := '';
      StartTick := GetTickCount64();
      try
        Fetcher.Endpoint := Format('http://127.0.0.1:%d', [ClosedPort]);
        try
          Fetcher.FetchFile('test/closed', 'config.json');
        except
          on E: Exception do
            ErrorText := DownloadFailureText(Catalogue.FindById('fake-e'),
              'config.json', E);
        end;
      finally
        Fetcher.Free;
      end;
      Check((Pos('the connection to the download server failed. Check the' +
        ' internet connection', ErrorText) > 0) and
        (GetTickCount64() - StartTick < 3000),
        Format('models: a refused connection gives the connection sentence in' +
        ' %d ms: %s', [GetTickCount64() - StartTick, ErrorText]));

      Check((CheckpointLoadFailureText('Fake', 'VAE: missing tensor "a.weight"') =
        'Fake could not be loaded (VAE: missing tensor "a.weight"). This program' +
        ' cannot read this kind of model file, so downloading it again is' +
        ' unlikely to help.') and
        (CheckpointLoadFailureText('Fake', 'file too short') =
        'Fake could not be loaded (file too short). If its files are damaged,' +
        ' delete it on the Models screen and download it again.'),
        'models: a load that misses a tensor does not advise another download;' +
        ' any other failed load does');

      // A bad shard index: GET and DELETE still work, the layout is incomplete.
      IndexFile := FakePath('test/fake', 'absent/w.safetensors.index.json');
      WriteTextFile(IndexFile,
        '{"weight_map": {"a": "../../../outside.safetensors"}}');
      Check((EntryState('fake-e') = 'partial') and (Code = 200),
        'models: an index with a "../" shard name makes the entry partial');
      if CanDenyFileAccess('models: an unreadable index makes the entry partial') then
      begin
        SetFileMode(IndexFile, 0);
          Check((EntryState('fake-e') = 'partial') and (Code = 200),
          'models: an unreadable index makes the entry partial');
        SetFileMode(IndexFile, &644);
      end;
      HttpCall('DELETE', BaseURL + '/api/checkpoints/fake-e', '', Code, Headers);
      Check((Code = 200) and not FileExists(IndexFile) and
        (EntryState('fake-e') = 'missing'),
        'models: DELETE removes the entry with a bad index');

      // A reserved id, a load in progress and a loaded model block DELETE.
      Catalogue.FilesLock.Enter;
      Catalogue.Reserve('fake-a');
      Catalogue.FilesLock.Leave;
      Body := HttpCall('DELETE', BaseURL + '/api/checkpoints/fake-a', '', Code, Headers);
      Catalogue.Unreserve('fake-a');
      Check((Code = 409) and (Pos('Fake A is in use right now', Body) > 0) and
        FileExists(FakePath('test/fake', 'a.bin')),
        'models: DELETE of a reserved id is 409 and deletes nothing');
      LoadJob := TLoadAsJob.Create('load', 'Load', wjlCompute);
      LoadJob.LoadId := 'fake-a';
      LoadJob.Catalogue := Catalogue;
      LoadJob.Slot := JobSystem.CheckpointSlot;
      LoadJob.Loader := Loader;
      JobSystem.SubmitHeld(LoadJob);
      IsSeen := Loader.Entered.WaitFor(5000) = wrSignaled;
      Body := HttpCall('DELETE', BaseURL + '/api/checkpoints/fake-a', '', Code, Headers);
      Check(IsSeen and Catalogue.IsReserved('fake-a') and (Code = 409) and
        (Pos('in use right now', Body) > 0),
        'models: DELETE while BeginCheckpointLoad runs is 409');
      Loader.Gate.SetEvent;
      LoadJob.WaitUntilFinished(5000);
      Check((LoadJob.State = wjsDone) and not Catalogue.IsReserved('fake-a') and
        (Length(Loader.LoadedDirs) = 1) and (Loader.LoadedDirs[0] =
        ExtractFileDir(FakePath('test/fake', 'config.json'))),
        'models: BeginCheckpointLoad passes the folders and releases the id');
      LoadJob.Release();
      Check(EntryState('fake-a') = 'loaded', 'models: the slot''s entry is "loaded"');
      Body := HttpCall('DELETE', BaseURL + '/api/checkpoints/fake-a', '', Code, Headers);
      Check((Code = 409) and (Pos('in use right now', Body) > 0),
        'models: DELETE of the loaded model is 409 with a sentence');
      LoadJob := TLoadAsJob.Create('load', 'Load', wjlCompute);
      LoadJob.LoadId := 'fake-e';
      LoadJob.Catalogue := Catalogue;
      LoadJob.Slot := JobSystem.CheckpointSlot;
      LoadJob.Loader := Loader;
      JobSystem.SubmitHeld(LoadJob);
      LoadJob.WaitUntilFinished(5000);
      Check((LoadJob.State = wjsFailed) and
        (Pos('Fake E is not downloaded yet', LoadJob.ErrorText()) > 0) and
        not Catalogue.IsReserved('fake-e'),
        'models: BeginCheckpointLoad of a missing model fails in words: ' +
        LoadJob.ErrorText());
      LoadJob.Release();
      Reply.Free;
      Reply := ParseJSONObject(HttpCall('POST', BaseURL + '/api/unload', '', Code,
        Headers));
      JobId := -1;
      if (Reply <> nil) and (Reply.Find('job') is TJSONObject) then
        JobId := Reply.Objects['job'].Get('id', -1);
      Check(WaitJob(JobId, 'done', 5000) and (EntryState('fake-a') = 'on_disk'),
        'models: POST /api/unload empties the slot');
      Body := HttpCall('DELETE', BaseURL + '/api/checkpoints/fake-a', '', Code, Headers);
      Check((Code = 200) and not FileExists(FakePath('test/fake', 'a.bin')) and
        FileExists(FakePath('test/fake', 'config.json')) and
        FileExists(FakePath('test/fake', 'unet/w.safetensors')) and
        not DirectoryExists(ExtractFileDir(FakePath('test/fake', 'misaki/dict.json')))
        and (EntryState('fake-b') = 'on_disk'),
        'models: DELETE removes own files and empty folders, keeps files of' +
        ' another on-disk entry');
      HttpCall('DELETE', BaseURL + '/api/checkpoints/nope', '', Code, Headers);
      Check(Code = 404, 'models: DELETE of an unknown id is 404');

      // Path safety: a symbolic link inside the folder is not followed.
      Check(not IsSafeCheckpointPath(CacheRoot, CacheRoot + PathDelim + '..' +
        PathDelim + 'x', ErrorText) and IsSafeCheckpointPath(CacheRoot,
        FakePath('test/fake', 'config.json'), ErrorText),
        'models: IsSafeCheckpointPath refuses .. and accepts a path inside');
      {$IFDEF UNIX}
      FakeDir := ExtractFileDir(ExtractFileDir(FakePath('test/fake2', 'config.json')));
      Check(RenameFile(FakeDir, OutsideDir + '/fake2') and
        (fpSymlink(PChar(OutsideDir + '/fake2'), PChar(FakeDir)) = 0),
        'models: the repo folder of fake-c is now a link to a folder outside');
      Check(not IsSafeCheckpointPath(CacheRoot, FakePath('test/fake2',
        'config.json'), ErrorText) and (ErrorText = FakeDir),
        'models: IsSafeCheckpointPath refuses links');
      Body := HttpCall('DELETE', BaseURL + '/api/checkpoints/fake-c', '', Code, Headers);
      Check((Code = 409) and (Pos('Fake C was not deleted: ' + FakeDir +
        ' is a link to another place', Body) > 0) and
        FileExists(OutsideDir + '/fake2/main/config.json'),
        'models: DELETE behind a link is 409 and names the link: ' + Body);
      {$ELSE}
      Skip('models: IsSafeCheckpointPath refuses links; DELETE behind a link is' +
        ' 409', 'making a symbolic link needs a privilege on Windows');
      {$ENDIF}
    finally
      FreeAndNil(Reply);
      Handler.RequestStop();
      ServerThread.WaitFor;
      JobSystem.Jobs.CancelAll();
      ServerThread.Server.Free;
      ServerThread.Free;
      FakeHub.Stop();
      FakeHub.Free;
      Handler.Free;
      JobSystem.Free;
      Catalogue.Free;
      Loader.Free;
      FreeAndNil(SlotEventLog);
      HubSetCacheDir(OldCacheDir);
      // The cache first: FindFirst skips the link once its target is gone.
      RemoveFolderTree(CacheRoot);
      RemoveFolderTree(TempRoot);
    end;
  end;

  // The models the user adds: name parsing, POST /api/hub/inspect against the
  // fake Hub, add, rename, remove, added-models.json across restarts.
  procedure AddedModelsChecks(const ClientDir: string);
  const
    csShippedChat = ',{"id": "shipped-chat", "name": "Shipped Chat", "task":' +
      ' "chat", "family": "chat-engine", "description": "d", "recommended":' +
      ' false, "size_bytes": 10, "sources": [{"repo": "hubtest/Shipped",' +
      ' "model_repo": true, "files": ["tokenizer.json"]}]}';
    // Text, then the repo and revision it gives ('' = refused, with that
    // part of the sentence).
    csNameCases: array[0..21, 0..2] of string = (
      ('Qwen/Qwen2.5-0.5B-Instruct', 'Qwen/Qwen2.5-0.5B-Instruct', 'main'),
      ('  hubtest/chat-one  ', 'hubtest/chat-one', 'main'),
      ('https://huggingface.co/hubtest/chat-one', 'hubtest/chat-one', 'main'),
      ('https://huggingface.co/hubtest/chat-one/', 'hubtest/chat-one', 'main'),
      ('huggingface.co/hubtest/chat-one?library=x#top', 'hubtest/chat-one', 'main'),
      ('https://hf.co/hubtest/chat-one/tree/v1', 'hubtest/chat-one', 'v1'),
      ('https://huggingface.co/hubtest/chat-one/blob/dev_2/config.json',
       'hubtest/chat-one', 'dev_2'),
      ('', '', 'Type the name of a model'),
      ('chat-one', '', 'has no owner'),
      ('hubtest/chat-one/extra', '', 'is not a model name'),
      ('https://example.com/hubtest/chat-one', '', 'is not a Hugging Face address'),
      ('https://huggingface.co/datasets/hubtest/x', '', 'is a dataset, not a model'),
      ('https://huggingface.co/spaces/hubtest/x', '', 'is a Space'),
      ('hubtest/..etc', '', 'is not a valid Hugging Face model name'),
      ('hubtest/-chat', '', 'is not a valid Hugging Face model name'),
      ('https://huggingface.co/hubtest/chat-one/tree/a..b', '',
       'is not a revision this program can use'),
      ('https://huggingface.co/hubtest', '', 'the name of the model is missing'),
      ('hubtest/', '', 'the name of the model is missing'),
      ('https://huggingface.co/', '', 'names no model'),
      ('hubtest/con', '', 'Windows keeps names such as con'),
      ('Nul.x/chat', '', 'Windows keeps names such as con'),
      ('https://huggingface.co/hubtest/chat-one/tree/lpt1', '',
       'Windows keeps names such as con'));
  var
    Opt: TWebUIOptions;
    Catalogue, Restarted: TWebUICheckpointCatalogue;
    JobSystem: TWebUIJobSystem;
    Handler: TWebUIHTTPHandler;
    CheckpointFeature: TWebUICheckpointFeature;
    ServerThread: TServerThread;
    FakeHub: TFakeHubThread;
    Slow: array[0..1] of THttpCallThread;
    TempRoot, CacheRoot, OldCacheDir, DataDir, AddedFile, OtherFile, BaseURL,
      HubURL, Headers, Body, RepoId, Revision, ErrorText, Problems, Notes,
      VersionBefore, OneId, ShardedId, OpenId: string;
    Code, Port, HubPort, ClosedPort, CasePos, JobId, SlowPos: integer;
    Reply, Item: TJSONObject;
    IsSeen: boolean;
    StartTick: QWord;
    Entry, Existing: TWebUICheckpointEntry;
    FileStream: TFileStream;

    // POST Path with Request; Reply holds the parsed answer (nil when none).
    function Call(const Method, Path, Request: string): integer;
    begin
      FreeAndNil(Reply);
      Body := HttpCall(Method, BaseURL + Path, Request, Code, Headers);
      Reply := ParseJSONObject(Body);
      Result := Code;
    end;

    function ErrorCodeOf(): string;
    begin
      Result := '';
      if (Reply <> nil) and (Reply.Find('error') is TJSONObject) then
        Result := Reply.Objects['error'].Get('code', '');
    end;

    function ErrorMessageOf(): string;
    begin
      Result := '';
      if (Reply <> nil) and (Reply.Find('error') is TJSONObject) then
        Result := Reply.Objects['error'].Get('message', '');
    end;

    // The "checkpoint" of Reply; nil when it has none.
    function Found(): TJSONObject;
    begin
      Result := nil;
      if (Reply <> nil) and (Reply.Find('checkpoint') is TJSONObject) then
        Result := Reply.Objects['checkpoint'];
    end;

    function Inspect(const ModelText: string): integer;
    begin
      Result := Call('POST', '/api/hub/inspect', '{"model": "' +
        StringToJSONString(ModelText) + '"}');
    end;

    // POST /api/hub/inspect of ModelText refuses with Status and ErrorCode,
    // its sentence holding Words.
    function IsRefused(const ModelText: string; Status: integer;
      const ErrorCodeText, Words: string): boolean;
    begin
      Inspect(ModelText);
      Result := (Code = Status) and (ErrorCodeOf() = ErrorCodeText) and
        (Pos(Words, ErrorMessageOf()) > 0);
      if not Result then
        WriteLn('  ', ModelText, ': ', Code, ' ', Body);
    end;

    function StateOf(const Id: string): string;
    begin
      Call('GET', '/api/checkpoints/' + Id, '');
      if Found() = nil then Result := '' else Result := Found().Get('state', '');
    end;

    function SystemVersion(): string;
    begin
      Call('GET', '/api/system', '');
      Result := '';
      if Reply <> nil then Result := Reply.Get('catalogue_version', '');
    end;

    function WaitJob(Id: integer; const Wanted: string): boolean;
    begin
      StartTick := GetTickCount64();
      repeat
        Call('GET', '/api/jobs/' + IntToStr(Id), '');
        if (Reply <> nil) and (Reply.Find('job') is TJSONObject) and
          (Reply.Objects['job'].Get('state', '') = Wanted) then Exit(true);
        Sleep(20);
      until GetTickCount64() - StartTick > 10000;
      Result := false;
    end;

    function OneFile(const FileName: string): string;
    begin
      Result := HubLocalPath('hubtest/Chat-One', FileName);
    end;

  begin
    Reply := nil;
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-added-%d', [GetProcessID()]);
    OldCacheDir := HubGetCacheDir;
    CacheRoot := UseTestCacheDir(TempRoot);
    DataDir := TempRoot + PathDelim + 'data';
    AddedFile := DataDir + PathDelim + csWebUIAddedModelsFile;
    ForceDirectories(CacheRoot);
    ForceDirectories(DataDir);

    // Names and display names, no network.
    Problems := '';
    for CasePos := 0 to High(csNameCases) do
    begin
      IsSeen := ParseHubModelName(csNameCases[CasePos, 0], RepoId, Revision,
        ErrorText);
      if csNameCases[CasePos, 1] <> '' then
        IsSeen := IsSeen and (RepoId = csNameCases[CasePos, 1]) and
          (Revision = csNameCases[CasePos, 2])
      else IsSeen := not IsSeen and (Pos(csNameCases[CasePos, 2], ErrorText) > 0);
      if not IsSeen then
        Problems := Problems + Format(' [%s: %s %s %s]', [csNameCases[CasePos, 0],
          RepoId, Revision, ErrorText]);
    end;
    Check(Problems = '', Format('added models: %d names (owner/name, huggingface.co' +
      ' and hf.co addresses with /tree/ or /blob/ revisions) are read or' +
      ' refused in words%s', [Length(csNameCases), Problems]));
    // U+1F600 is one character (two UTF-16 units); U+202E reverses text.
    Check(CheckAddedModelName(StringOfChar('x', 79) + #$F0#$9F#$98#$80,
      ErrorText) and
      not CheckAddedModelName(StringOfChar('x', 80) + #$F0#$9F#$98#$80,
      ErrorText) and
      not CheckAddedModelName('a'#$E2#$80#$AE'b', ErrorText) and
      not CheckAddedModelName('a'#$ED#$A0#$80'b', ErrorText) and
      not CheckAddedModelName('a'#$FF'b', ErrorText) and
      (Pos('text-direction marks', ErrorText) > 0) and
      (SuggestedModelName('hubtest/' + StringOfChar('a', 96), 'v1') =
      StringOfChar('a', 80)) and
      (SuggestedModelName('hubtest/' + StringOfChar('b', 70), 'release-2') =
      StringOfChar('b', 70) + ' (release-') and
      (SuggestedModelName('hubtest/___', 'main') = '___'),
      'added models: a name counts characters (a pair of UTF-16 units is one);' +
      ' text-direction marks, lone surrogates and text that is not UTF-8 are' +
      ' refused; a suggested name is cut to 80 characters');
    Check(CheckAddedModelName(' My model ', ErrorText) and
      CheckAddedModelName(StringOfChar('x', 79) + #$C3#$A9, ErrorText) and
      not CheckAddedModelName('  ', ErrorText) and
      not CheckAddedModelName(StringOfChar('x', 81), ErrorText) and
      not CheckAddedModelName('a'#9'b', ErrorText) and
      not CheckAddedModelName('a'#$C2#$85'b', ErrorText) and
      (Pos('1 to 80 characters', ErrorText) > 0) and
      (SuggestedModelName('hubtest/chat_one-x', 'v1') = 'chat one x (v1)') and
      IsOpenLicenceTag('MIT') and not IsOpenLicenceTag('llama3.2') and
      not IsOpenLicenceTag(''),
      'added models: display names of 1 to 80 characters (UTF-8 counted as' +
      ' characters) without control characters; suggested names; open licence' +
      ' tags');
    Check(Pos('must not start with "added."', CatalogueError(TestCatalogueText(
      '', '"id": "fake-e"', '"id": "added.fake-e"'))) > 0,
      'added models: a catalogue entry may not use the "added." id prefix' +
      ' (kept for the models the user adds, so ids never collide)');

    Catalogue := TWebUICheckpointCatalogue.Create;
    Catalogue.LoadFromJSONText(TestCatalogueText(csShippedChat, '', ''),
      'test.json');
    Notes := Catalogue.LoadAddedModels(AddedFile);
    Check((Notes = '') and (Catalogue.Count() = 6),
      'added models: no added-models.json, no line, no model: ' + Notes);
    Port := FindFreeLoopbackPort();
    HubPort := FindFreeLoopbackPort();
    ClosedPort := FindFreeLoopbackPort();
    BaseURL := Format('http://127.0.0.1:%d', [Port]);
    HubURL := Format('http://127.0.0.1:%d', [HubPort]);
    FakeHub := TFakeHubThread.Create(HubPort);
    FakeHub.ClosedURL := Format('http://127.0.0.1:%d/api/models/x/y', [ClosedPort]);
    FakeHub.Start;
    Opt := Default(TWebUIOptions);
    Opt.Host := '127.0.0.1';
    Opt.Port := Port;
    Opt.DataDir := DataDir;
    Opt.ClientDir := ClientDir;
    JobSystem := TWebUIJobSystem.Create(50);
    Handler := TWebUIHTTPHandler.Create(Opt, JobSystem);
    CheckpointFeature := TWebUICheckpointFeature.Create(Catalogue, HubURL);
    Handler.AddFeature(CheckpointFeature);
    Handler.AddFeature(TWebUIAddedModelsFeature.Create(CheckpointFeature, HubURL));
    ServerThread := TServerThread.Create(true);
    ServerThread.FreeOnTerminate := false;
    ServerThread.Server := CreateWebUIHTTPServer(Handler, Opt.Host, Opt.Port);
    ServerThread.Start;
    Slow[0] := nil;
    Slow[1] := nil;
    try
      StartTick := GetTickCount64();
      repeat
        Call('GET', '/api/system', '');
        if Code = 200 then break;
        Sleep(50);
      until GetTickCount64() - StartTick > 3000;

      // Inspect.
      Inspect('hubtest/chat-one');
      Check((Code = 200) and (Found() <> nil) and
        (Found().Get('repo', '') = 'hubtest/Chat-One') and
        (Found().Get('revision', '') = 'main') and
        (Found().Get('task', '') = 'chat') and
        (Found().Get('family', '') = 'chat-engine') and
        (Found().Get('model_type', '') = 'llama') and
        (Found().Get('maker', '') = 'hubtest') and
        (Found().Arrays['files'].Count = 5) and
        (Found().Arrays['files'].Objects[1].Get('file', '') = 'model.safetensors') and
        (Found().Arrays['files'].Objects[1].Get('size_bytes', 0) = 3000) and
        (Found().Get('size_bytes', 0) = 22 + 3000 + 2 + 2 + 2) and
        not Found().Get('gated', true) and
        (Found().Get('licence_tag', '') = 'apache-2.0') and
        Found().Get('licence_is_open', false) and
        (Found().Get('licence', '') = 'Licence on Hugging Face: apache-2.0.') and
        (Found().Get('suggested_name', '') = 'Chat One') and
        (Found().Find('already_listed') is TJSONNull),
        'added models: POST /api/hub/inspect of a one-file chat repository gives' +
        ' the hub''s spelling, model_type, the files with sizes, the licence' +
        ' tag (open) and a suggested name: ' + Body);
      Inspect('https://huggingface.co/hubtest/chat-sharded/tree/v1');
      Check((Code = 200) and (Found() <> nil) and
        (Found().Get('revision', '') = 'v1') and
        (Found().Get('model_type', '') = 'qwen2') and
        (Found().Arrays['files'].Count = 6) and
        (Found().Arrays['files'].Objects[2].Get('file', '') =
        'model-00001-of-00002.safetensors') and
        (Found().Get('size_bytes', 0) = 22 + Length(csFakeShardIndex) + 1000 +
        2000 + 2 + 5) and
        (Found().Get('licence_tag', '') = 'llama3.2') and
        not Found().Get('licence_is_open', true) and
        (Found().Get('suggested_name', '') = 'chat sharded (v1)') and
        (FakeHub.ServedCount('/api/models/hubtest/chat-sharded/revision/v1' +
        '?blobs=true') = 1),
        'added models: inspect of a sharded repository at a revision (from a' +
        ' /tree/ address) reads the index for the shards and takes the licence' +
        ' from the tags: ' + Body);
      Inspect('https://huggingface.co/hubtest/chat-sharded/blob/v1/config.json');
      Check((Code = 200) and (Found() <> nil) and
        (Found().Get('revision', '') = 'v1'),
        'added models: a /blob/<rev>/<file> address gives the revision');
      Inspect('hubtest/shipped');
      Check((Code = 200) and (Found() <> nil) and
        (Found().Find('already_listed') is TJSONObject) and
        (Found().Objects['already_listed'].Get('id', '') = 'shipped-chat') and
        not Found().Objects['already_listed'].Get('added_by_user', true),
        'added models: inspect of a repository the list has names its entry');
      Check(IsRefused('hubtest/absent', 404, 'repo_not_found', 'was not found') and
        IsRefused('hubtest/chat-sharded', 404, 'repo_not_found', 'was not found') and
        IsRefused('https://huggingface.co/hubtest/chat-one/tree/nope', 404,
        'repo_not_found', 'or its revision nope') and
        IsRefused('hubtest/gated', 403, 'gated', 'set HF_TOKEN') and
        IsRefused('hubtest/neox', 422, 'unsupported_architecture', '"gpt_neox"') and
        IsRefused('hubtest/gguf-only', 422, 'no_readable_weights', 'GGUF') and
        IsRefused('hubtest/pth-only', 422, 'no_readable_weights',
        'no weights this program can read') and
        IsRefused('hubtest/diffusion', 422, 'not_chat_model', 'model_index.json') and
        IsRefused('hubtest/musicgen', 422, 'not_chat_model', '"text-to-audio"') and
        IsRefused('hubtest/no-tokenizer', 422, 'no_tokenizer', 'tokenizer.json') and
        IsRefused('hubtest/broken', 502, 'hub_error', 'answered 500') and
        IsRefused('hubtest/unreachable', 502, 'hub_unreachable', 'could not be' +
        ' reached') and
        IsRefused('chat-one', 400, 'invalid_repo', 'has no owner') and
        IsRefused('https://huggingface.co/datasets/hubtest/x', 400,
        'invalid_repo', 'This address is a dataset'),
        'added models: inspect refuses in words with error codes: not found' +
        ' (repository or revision), gated, architecture not supported, no' +
        ' readable weights (GGUF, .pth), not a chat model (pipeline, tag), no' +
        ' tokenizer, hub error, hub unreachable, bad name');
      // What a hostile hub may send.
      Check(IsRefused('hubtest/deep-info', 502, 'hub_error', 'cannot read') and
        IsRefused('hubtest/deep-config', 502, 'hub_error', 'a config.json for') and
        IsRefused('hubtest/deep-index', 502, 'hub_error',
        'a model.safetensors.index.json for') and
        (Inspect('hubtest/chat-one') = 200),
        'added models: model information, a config.json (1 MB of "[") and an' +
        ' index that nest deeper than 64 levels are refused as hub_error' +
        ' without parsing; the server keeps answering');
      Inspect('hubtest/odd-sizes');
      Check((Code = 200) and (Found() <> nil) and
        (Found().Arrays['files'].Objects[1].Find('size_bytes') is TJSONNull) and
        (Found().Arrays['files'].Objects[2].Find('size_bytes') is TJSONNull) and
        (Found().Get('size_bytes', 0) = 22) and
        (Found().Get('licence_tag', '') = 'other'),
        'added models: a size of 1e300 or -5 counts as not given; a licence tag' +
        ' with other characters than a-z 0-9 . + _ - is "other": ' + Body);
      Check(IsRefused('hubtest/long-tag', 422, 'not_chat_model',
        StringOfChar('z', 61) + '..." model') and
        (Pos(StringOfChar('z', 62), ErrorMessageOf()) = 0) and
        IsRefused('hubtest/loop', 502, 'hub_error', 'cannot follow'),
        'added models: hub text in a sentence is cut to 64 characters; a' +
        ' redirect loop is hub_error with its own sentence (not "check the' +
        ' internet connection")');
      Call('POST', '/api/hub/inspect', '{"model": ' + StringOfChar('[', 100000) +
        '}');
      Check((Code = 400) and (Pos('nest deeper than 64 levels',
        ErrorMessageOf()) > 0),
        'added models: a request body nesting deeper than 64 levels is 400: ' +
        Copy(Body, 1, 200));
      Call('POST', '/api/hub/inspect', '{"model": "hubtest/chat-one", "x": 1}');
      IsSeen := (Code = 400) and (ErrorCodeOf() = 'unknown_field');
      Call('POST', '/api/hub/inspect', '{"model": 5}');
      Check(IsSeen and (Code = 400) and (ErrorCodeOf() = 'invalid_field'),
        'added models: an unknown field or a model that is not a text is 400');
      FakeHub.InspectGate.ResetEvent;
      for SlowPos := 0 to 1 do
        Slow[SlowPos] := THttpCallThread.Create('POST', BaseURL +
          '/api/hub/inspect', '{"model": "hubtest/slow"}');
      StartTick := GetTickCount64();
      while (FakeHub.ServedCount('/api/models/hubtest/slow?blobs=true') < 2) and
        (GetTickCount64() - StartTick < 5000) do Sleep(10);
      Inspect('hubtest/chat-one');
      IsSeen := (Code = 429) and (ErrorCodeOf() = 'hub_busy');
      FakeHub.InspectGate.SetEvent;
      for SlowPos := 0 to 1 do
      begin
        Slow[SlowPos].WaitFor;
        IsSeen := IsSeen and (Slow[SlowPos].Code = 404);
        FreeAndNil(Slow[SlowPos]);
      end;
      Inspect('hubtest/chat-one');
      Check(IsSeen and (Code = 200), Format('added models: while %d hub checks' +
        ' wait for the hub, a third is 429 hub_busy; after them it runs',
        [csWebUIMaxHubChecks]));

      // Add.
      VersionBefore := SystemVersion();
      Call('POST', '/api/added-models', '{"model": "hubtest/chat-sharded/x"}');
      IsSeen := (Code = 400) and (ErrorCodeOf() = 'invalid_repo');
      Call('POST', '/api/added-models', '{"model":' +
        ' "https://huggingface.co/hubtest/chat-sharded/tree/v1"}');
      Check(IsSeen and (Code = 400) and (ErrorCodeOf() = 'licence_not_accepted') and
        (Pos('"llama3.2"', ErrorMessageOf()) > 0) and
        (Catalogue.Count() = 6) and (SystemVersion() = VersionBefore),
        'added models: adding a model whose licence is not open needs' +
        ' licence_accepted (400 with the tag); nothing changes');
      Call('POST', '/api/added-models', '{"model":' +
        ' "https://huggingface.co/hubtest/chat-sharded/tree/v1", "name":' +
        ' "a'#9'b", "licence_accepted": true}');
      Check((Code = 400) and (ErrorCodeOf() = 'name_invalid'),
        'added models: a name with a control character is 400 name_invalid');
      Call('POST', '/api/added-models', '{"model":' +
        ' "https://huggingface.co/hubtest/chat-sharded/tree/v1", "name":' +
        ' "  My Sharded  ", "licence_accepted": true}');
      ShardedId := '';
      if Found() <> nil then ShardedId := Found().Get('id', '');
      Check((Code = 200) and (ShardedId = 'added.hubtest.chat-sharded.v1') and
        (Found().Get('name', '') = 'My Sharded') and
        Found().Get('added_by_user', false) and
        not Found().Get('recommended', true) and
        (Found().Find('licence_kind') is TJSONNull) and
        (Found().Get('licence', '') = 'Licence on Hugging Face: llama3.2.') and
        (Found().Get('maker', '') = 'hubtest') and
        (Found().Get('group', '') = ShardedId) and
        (Found().Get('state', '') = 'missing') and
        (Reply.Find('job') is TJSONNull) and
        (Reply.Get('catalogue_version', '') <> VersionBefore) and
        (Reply.Get('catalogue_version', '') = SystemVersion()),
        'added models: POST /api/added-models with licence_accepted lists the' +
        ' model (id added.<owner>.<name>.<rev>, own group, maker = owner,' +
        ' licence sentence, licence_kind null) with a new catalogue_version: ' +
        Body);
      Call('GET', '/api/catalogue', '');
      Check((Code = 200) and (Pos('"id":"' + ShardedId + '"', Body) > 0) and
        (Pos('"added_by_user":true', Body) > 0),
        'added models: GET /api/catalogue lists it with added_by_user true');
      Call('POST', '/api/added-models', '{"model": "hubtest/shipped"}');
      Check((Code = 409) and (ErrorCodeOf() = 'already_listed') and
        (Pos('Shipped Chat', ErrorMessageOf()) > 0),
        'added models: a repository the catalogue ships is 409 already_listed');

      // Add with download; another add while it downloads.
      FakeHub.DownloadGate.ResetEvent;
      Call('POST', '/api/added-models', '{"model": "hubtest/chat-one",' +
        ' "download": true}');
      OneId := '';
      JobId := 0;
      if Found() <> nil then OneId := Found().Get('id', '');
      if Reply.Find('job') is TJSONObject then
        JobId := Reply.Objects['job'].Get('id', 0);
      Check((Code = 200) and (OneId = 'added.hubtest.chat-one') and (JobId > 0),
        'added models: "download": true starts the download job: ' + Body);
      StartTick := GetTickCount64();
      while (FakeHub.ServedCount('/hubtest/Chat-One/resolve/main/' +
        'model.safetensors') = 0) and (GetTickCount64() - StartTick < 5000) do
        Sleep(10);
      Call('DELETE', '/api/added-models/' + OneId, '');
      Check((Code = 409) and (ErrorCodeOf() = 'downloading') and
        (Pos('then remove it', ErrorMessageOf()) > 0),
        'added models: while its download runs, an added model cannot be' +
        ' removed (409 downloading)');
      VersionBefore := SystemVersion();
      Call('POST', '/api/added-models', '{"model": "hubtest/no-licence"}');
      IsSeen := (Code = 400) and (ErrorCodeOf() = 'licence_not_accepted') and
        (Pos('No licence is stated', ErrorMessageOf()) > 0);
      Call('POST', '/api/added-models', '{"model": "hubtest/no-licence",' +
        ' "licence_accepted": true}');
      OpenId := '';
      if Found() <> nil then OpenId := Found().Get('id', '');
      Check(IsSeen and (Code = 200) and (OpenId = 'added.hubtest.no-licence') and
        (Found().Get('name', '') = 'no licence') and
        (Found().Get('licence', '') = 'No licence is stated on Hugging Face.') and
        (Reply.Get('catalogue_version', '') <> VersionBefore) and
        (StateOf(OneId) = 'downloading'),
        'added models: while a download runs, another model is added (no' +
        ' stated licence needs acceptance too; without a name the suggested' +
        ' one is used; new catalogue_version); the download goes on');
      VersionBefore := SystemVersion();
      Call('POST', '/api/added-models/' + OpenId, '{"name": "Renamed Open"}');
      IsSeen := (Code = 200) and (Found() <> nil) and
        (Found().Get('name', '') = 'Renamed Open') and
        (Reply.Get('catalogue_version', '') <> VersionBefore);
      Call('POST', '/api/added-models', '{"model": "HubTest/No-Licence",' +
        ' "licence_accepted": true}');
      Check(IsSeen and (Code = 409) and (ErrorCodeOf() = 'already_listed') and
        (Catalogue.Count() = 9) and (StateOf(OneId) = 'downloading'),
        'added models: during the download another entry is renamed (new' +
        ' catalogue_version); adding a listed repository in other letter case' +
        ' is 409 already_listed');
      FakeHub.DownloadGate.SetEvent;
      Check(WaitJob(JobId, 'done') and (StateOf(OneId) = 'on_disk') and
        FileExists(OneFile('model.safetensors')) and
        FileExists(OneFile('tokenizer_config.json')),
        'added models: the download of the added model ends on disk');
      Call('POST', '/api/added-models', '{"model": "hubtest/chat-one"}');
      Check((Code = 409) and (ErrorCodeOf() = 'already_listed'),
        'added models: adding the same repository again is 409');

      // Rename.
      VersionBefore := SystemVersion();
      Entry := Catalogue.FindById(OneId);
      Call('POST', '/api/added-models/' + OneId, '{"name": "One, renamed"}');
      Check((Code = 200) and (Catalogue.FindById(OneId) = Entry) and
        (Entry.Name = 'One, renamed') and (Entry.GroupName = 'One, renamed'),
        'added models: a rename changes the listed entry in place (no new' +
        ' entry object, so none is retired)');
      IsSeen := (Code = 200) and (Found() <> nil) and
        (Found().Get('name', '') = 'One, renamed') and
        (Found().Get('state', '') = 'on_disk') and
        (Reply.Get('catalogue_version', '') <> VersionBefore);
      Call('GET', '/api/catalogue', '');
      Check(IsSeen and (Pos('"name":"One, renamed"', Body) > 0) and
        (Catalogue.FindById(OneId).Name = 'One, renamed'),
        'added models: POST /api/added-models/<id> renames it (state kept, new' +
        ' catalogue_version)');
      Call('POST', '/api/added-models/' + OneId, '{"name": ""}');
      IsSeen := (Code = 400) and (ErrorCodeOf() = 'name_invalid');
      Call('POST', '/api/added-models/' + OneId, '{"name": "a\u202eb"}');
      IsSeen := IsSeen and (Code = 400) and (ErrorCodeOf() = 'name_invalid');
      Call('POST', '/api/added-models/shipped-chat', '{"name": "x"}');
      IsSeen := IsSeen and (Code = 409) and (ErrorCodeOf() = 'not_added_by_user')
        and (Pos('cannot be renamed', ErrorMessageOf()) > 0);
      Call('DELETE', '/api/added-models/shipped-chat', '');
      IsSeen := IsSeen and (Code = 409) and (ErrorCodeOf() = 'not_added_by_user')
        and (Pos('cannot be removed', ErrorMessageOf()) > 0);
      Call('POST', '/api/added-models/nope', '{"name": "x"}');
      Check(IsSeen and (Code = 404),
        'added models: an empty name is 400; a shipped entry cannot be renamed' +
        ' or removed (409 not_added_by_user); an unknown id is 404');

      // Remove.
      Catalogue.FilesLock.Enter;
      Catalogue.Reserve(OneId);
      Catalogue.FilesLock.Leave;
      Call('DELETE', '/api/added-models/' + OneId, '');
      Catalogue.Unreserve(OneId);
      Check((Code = 409) and (ErrorCodeOf() = 'in_use') and
        (Pos('press Remove from list again', ErrorMessageOf()) > 0),
        'added models: removing a model that is loading is 409 in_use');
      VersionBefore := SystemVersion();
      Call('DELETE', '/api/added-models/' + OneId, '{"keep_files": true}');
      Check((Code = 200) and (Reply.Get('removed', '') = OneId) and
        (Reply.Get('freed_bytes', -1) = 0) and
        (Reply.Get('catalogue_version', '') <> VersionBefore) and
        (Catalogue.FindById(OneId) = nil) and
        FileExists(OneFile('model.safetensors')),
        'added models: DELETE with keep_files unlists it and keeps its files');
      Call('POST', '/api/added-models', '{"model": "hubtest/chat-one"}');
      Check((Code = 200) and (Found() <> nil) and
        (Found().Get('id', '') = OneId) and
        (Found().Get('state', '') = 'on_disk'),
        'added models: added again, it finds its kept files at once (on_disk)');
      Call('DELETE', '/api/added-models/' + OneId, '');
      Check((Code = 200) and (Reply.Get('freed_bytes', 0) = 3000 + 22 + 2 + 2 + 2)
        and not FileExists(OneFile('model.safetensors')) and
        (Catalogue.FindById(OneId) = nil),
        'added models: DELETE deletes its files by default: ' + Body);

      // added-models.json across a restart.
      Call('POST', '/api/added-models', '{"model": "hubtest/chat-one"}');
      Restarted := TWebUICheckpointCatalogue.Create;
      try
        Restarted.LoadFromJSONText(TestCatalogueText(csShippedChat, '', ''),
          'test.json');
        Notes := Restarted.LoadAddedModels(AddedFile);
        Entry := Restarted.FindById(OpenId);
        Check((Pos('Models you added: 3, listed from', Notes) > 0) and
          (Restarted.Count() = 9) and (Restarted.Version = Catalogue.Version) and
          (Restarted.CatalogueText = Catalogue.CatalogueText) and
          (Entry <> nil) and Entry.IsAddedByUser and
          (Entry.Name = 'Renamed Open') and (Entry.AddedMs > 0) and
          (Restarted.Entries()[8].Id = OneId),
          'added models: a restart lists the same models from' +
          ' added-models.json, in order, with the same catalogue_version: ' +
          Notes);
      finally
        Restarted.Free;
      end;

      // A catalogue update ships a repository the user added.
      Restarted := TWebUICheckpointCatalogue.Create;
      try
        Restarted.LoadFromJSONText(TestCatalogueText(csShippedChat + ',{"id":' +
          ' "shipped-one", "name": "Shipped One", "task": "chat", "family":' +
          ' "chat-engine", "description": "d", "recommended": false,' +
          ' "size_bytes": 10, "sources": [{"repo": "hubtest/Chat-One",' +
          ' "model_repo": true, "files": ["tokenizer.json"]}]}', '', ''),
          'test.json');
        Restarted.LoadAddedModels(AddedFile);
        Check((Restarted.Count() = 10) and (Restarted.FindById(OneId) <> nil) and
          (Length(Restarted.EntriesSharingFiles(Restarted.FindById(OneId))) = 2),
          'added models: when a later catalogue ships a repository the user' +
          ' added, both entries are listed and share the files');
      finally
        Restarted.Free;
      end;

      // A malformed file, bad items, an id collision.
      OtherFile := DataDir + PathDelim + 'other' + PathDelim +
        csWebUIAddedModelsFile;
      WriteTextFile(OtherFile, '{"version": 1, "models": [');
      Restarted := TWebUICheckpointCatalogue.Create;
      try
        Restarted.LoadFromJSONText(TestCatalogueText('', '', ''), 'test.json');
        Notes := Restarted.LoadAddedModels(OtherFile);
        Check((Pos('cannot be read', Notes) > 0) and (Restarted.Count() = 5) and
          not FileExists(OtherFile) and FileExists(OtherFile + '.unreadable'),
          'added models: a malformed added-models.json is kept as' +
          ' .unreadable, one line says so, and the program starts: ' + Notes);
      finally
        Restarted.Free;
      end;
      WriteTextFile(OtherFile, '{"version": 1, "models": ' +
        StringOfChar('[', 100) + '}');
      Restarted := TWebUICheckpointCatalogue.Create;
      try
        Restarted.LoadFromJSONText(TestCatalogueText('', '', ''), 'test.json');
        Notes := Restarted.LoadAddedModels(OtherFile);
        Check((Pos('nest deeper than 64 levels', Notes) > 0) and
          FileExists(OtherFile + '.unreadable') and
          FileExists(OtherFile + '.unreadable-2') and not FileExists(OtherFile),
          'added models: a second unreadable file (here nesting too deep) is' +
          ' kept as .unreadable-2; the first is not overwritten: ' + Notes);
      finally
        Restarted.Free;
      end;
      // Too large to read: left in place, and changes are not saved.
      FileStream := TFileStream.Create(OtherFile, fmCreate);
      try
        // Sparse on most file systems: no disk space used.
        FileStream.Size := csWebUIMaxAddedModelsFileBytes + 1;
      finally
        FileStream.Free;
      end;
      Restarted := TWebUICheckpointCatalogue.Create;
      try
        Restarted.LoadFromJSONText(TestCatalogueText('', '', ''), 'test.json');
        Notes := Restarted.LoadAddedModels(OtherFile);
        IsSeen := false;
        Item := ParseJSONObject('{"name": "Big", "task": "chat", "family":' +
          ' "chat-engine", "description": "d", "size_bytes": 10, "licence": "l",' +
          ' "sources": [{"repo": "hubtest/big", "model_repo": true,' +
          ' "files": ["tokenizer.json"]}], "maker": "hubtest", "added_by_user":' +
          ' true, "added_ms": 1}');
        try
          Restarted.AddUserEntry(Item, Existing);
        except
          on E: EWebUIAddedModelsSaveError do
            IsSeen := Pos('could not be read at start', E.Message) > 0;
        end;
        Item.Free;
        Check(IsSeen and (Pos('larger than 32 MB', Notes) > 0) and
          FileExists(OtherFile) and not FileExists(OtherFile + '.unreadable-3') and
          (Restarted.Count() = 5),
          'added models: an added-models.json larger than 32 MB is not read nor' +
          ' renamed; an add is refused (added_models_not_saved): ' + Notes);
      finally
        Restarted.Free;
      end;
      DeleteFile(OtherFile);
      if CanDenyFileAccess('added models: an added-models.json that cannot be' +
        ' read is left in place') then
      begin
        WriteTextFile(OtherFile, '{"version": 1, "models": []}');
        SetFileMode(OtherFile, &000);
        Restarted := TWebUICheckpointCatalogue.Create;
        try
          Restarted.LoadFromJSONText(TestCatalogueText('', '', ''), 'test.json');
          Notes := Restarted.LoadAddedModels(OtherFile);
          Check((Pos('could not be read', Notes) > 0) and
            (Pos('rights of its folder', Notes) > 0) and FileExists(OtherFile) and
            not FileExists(OtherFile + '.unreadable-3'),
            'added models: an added-models.json that cannot be read (rights) is' +
            ' left in place, not renamed; one line says so: ' + Notes);
        finally
          Restarted.Free;
          SetFileMode(OtherFile, &644);
        end;
      end;
      Item := ParseJSONObject(FileBytes(AddedFile));
      Item.Arrays['models'].Objects[1].Strings['name'] := '';
      Item.Arrays['models'].Objects[2].Strings['id'] := 'shipped-chat';
      WriteTextFile(OtherFile, '{"version": 1, "models": [' +
        Item.Arrays['models'].Items[0].AsJSON + ', ' +
        Item.Arrays['models'].Items[1].AsJSON + ', ' +
        Item.Arrays['models'].Items[0].AsJSON + ', 7, ' +
        StringReplace(Item.Arrays['models'].Items[0].AsJSON, ShardedId,
        'added.repeat', []) + ', ' +
        Item.Arrays['models'].Items[2].AsJSON + ']}');
      Item.Free;
      Restarted := TWebUICheckpointCatalogue.Create;
      try
        Restarted.LoadFromJSONText(TestCatalogueText(csShippedChat, '', ''),
          'test.json');
        Notes := Restarted.LoadAddedModels(OtherFile);
        Check((Restarted.Count() = 7) and
          (Restarted.FindById(ShardedId) <> nil) and
          (Pos('model 2 ("' + OpenId + '"), field "name" is empty', Notes)
          > 0) and (Pos('model 3 ("' + ShardedId + '"), field "id" is used by' +
          ' an earlier model', Notes) > 0) and
          (Pos('model 4 must be an object', Notes) > 0) and
          (Pos('model 5 ("added.repeat") has the repository and revision of' +
          ' an earlier model', Notes) > 0) and
          (Pos('model 6, field "id" must start with "added."', Notes) > 0) and
          (Pos('Models you added: 1,', Notes) > 0),
          'added models: each bad item gets one line and is left out; the good' +
          ' one is listed: ' + Notes);
        Item := ParseJSONObject('{"name": "Again", "task": "chat", "family":' +
          ' "chat-engine", "description": "d", "size_bytes": 10, "licence": "l",' +
          ' "sources": [{"repo": "hubtest/No-Licence", "model_repo": true,' +
          ' "files": ["tokenizer.json"]}], "maker": "hubtest", "added_by_user":' +
          ' true, "added_ms": 1}');
        Entry := Restarted.AddUserEntry(Item, Existing);
        Item.Free;
        Item := ParseJSONObject(FileBytes(OtherFile));
        Check((Entry <> nil) and (Entry.Id = OpenId + '-2') and (Item <> nil) and
          (Item.Arrays['models'].Count = 7) and
          (Item.Arrays['models'].Objects[3].Get('duplicate_id', '') = ShardedId) and
          (Item.Arrays['models'].Objects[3].Find('id') = nil) and
          (Item.Arrays['models'].Objects[5].Get('duplicate_id', '') =
          'added.repeat'),
          'added models: a new id never takes one a left-out item holds' +
          ' (added.hubtest.no-licence-2); left-out items are saved back, a' +
          ' repeated id or repository with "duplicate_id" instead of "id"');
        Item.Free;
        Restarted.RemoveUserEntry(ShardedId);
      finally
        Restarted.Free;
      end;
      Restarted := TWebUICheckpointCatalogue.Create;
      try
        Restarted.LoadFromJSONText(TestCatalogueText(csShippedChat, '', ''),
          'test.json');
        Notes := Restarted.LoadAddedModels(OtherFile);
        Check((Restarted.FindById(ShardedId) = nil) and
          (Restarted.FindById('added.repeat') = nil) and
          (Restarted.FindById(OpenId + '-2') <> nil),
          'added models: once the first model is removed, the repeated items' +
          ' stay left out at the next start: ' + Notes);
      finally
        Restarted.Free;
      end;

      // The data folder cannot be written.
      if CanDenyFileAccess('added models: when added-models.json cannot be' +
        ' saved, the add is 500 added_models_not_saved and nothing changes') then
      begin
        VersionBefore := SystemVersion();
        OtherFile := HubLocalPath('hubtest/no-licence', 'config.json');
        WriteTextFile(OtherFile, '{}');
        SetFileMode(DataDir, &555);
        Call('DELETE', '/api/added-models/' + OpenId, '');
        SetFileMode(DataDir, &755);
        Check((Code = 500) and (ErrorCodeOf() = 'added_models_not_saved') and
          (Catalogue.FindById(OpenId) <> nil) and FileExists(OtherFile) and
          (SystemVersion() = VersionBefore),
          'added models: when added-models.json cannot be saved, a remove is' +
          ' 500 added_models_not_saved and nothing changes: the entry is' +
          ' listed and its files are still there: ' + Body);
      end;
    finally
      FreeAndNil(Reply);
      FakeHub.InspectGate.SetEvent;
      FakeHub.DownloadGate.SetEvent;
      for SlowPos := 0 to 1 do
        if Slow[SlowPos] <> nil then
        begin
          Slow[SlowPos].WaitFor;
          Slow[SlowPos].Free;
        end;
      Handler.RequestStop();
      ServerThread.WaitFor;
      JobSystem.Jobs.CancelAll();
      ServerThread.Server.Free;
      ServerThread.Free;
      FakeHub.Stop();
      FakeHub.Free;
      Handler.Free;
      JobSystem.Free;
      Catalogue.Free;
      HubSetCacheDir(OldCacheDir);
      RemoveFolderTree(CacheRoot);
      RemoveFolderTree(TempRoot);
    end;
  end;

  // GET/POST /api/settings, the settings file across restarts, flag
  // precedence and the OpenCL state; the reload is checked with the chat model.
  procedure EngineSettingsChecks(const ClientDir: string);
  var
    Opt: TWebUIOptions;
    JobSystem: TWebUIJobSystem;
    Handler: TWebUIHTTPHandler;
    ServerThread: TServerThread;
    TempRoot, SettingsFile, BaseURL, Body, Headers, FileNote, FileText: string;
    Code: integer;
    IsRefused: boolean;
    Reply: TJSONObject;
    StartTick: QWord;

    // A server with the options of Args whose settings file is SettingsFile;
    // FileNote gets LoadFromFile's log line.
    procedure StartServer(const Args: array of string);
    begin
      ParseArgs(Args, ClientDir, Opt);
      Opt.Port := FindFreeLoopbackPort();
      Opt.DataDir := TempRoot;
      BaseURL := Format('http://127.0.0.1:%d', [Opt.Port]);
      JobSystem := TWebUIJobSystem.Create(50);
      Handler := TWebUIHTTPHandler.Create(Opt, JobSystem);
      FileNote := Handler.EngineSettings.LoadFromFile(SettingsFile);
      ServerThread := TServerThread.Create(true);
      ServerThread.FreeOnTerminate := false;
      ServerThread.Server := CreateWebUIHTTPServer(Handler, Opt.Host, Opt.Port);
      ServerThread.Start;
      StartTick := GetTickCount64();
      repeat
        HttpCall('GET', BaseURL + '/api/settings', '', Code, Headers);
        if Code = 200 then break;
        Sleep(50);
      until GetTickCount64() - StartTick > 3000;
    end;

    procedure StopServer();
    begin
      Handler.RequestStop();
      ServerThread.WaitFor;
      JobSystem.Jobs.CancelAll();
      ServerThread.Server.Free;
      ServerThread.Free;
      Handler.Free;
      JobSystem.Free;
    end;

    // GET /api/settings into Reply.
    procedure ReadSettings();
    begin
      FreeAndNil(Reply);
      Reply := ParseJSONObject(HttpCall('GET', BaseURL + '/api/settings', '',
        Code, Headers));
    end;

    // The JSON text of settings.<Name>.<Field> in Reply; '' when missing.
    function SettingField(const Name, Field: string): string;
    var
      Node: TJSONData;
    begin
      Result := '';
      if (Reply = nil) or not (Reply.Find('settings') is TJSONObject) or
        not (Reply.Objects['settings'].Find(Name) is TJSONObject) then exit;
      Node := Reply.Objects['settings'].Objects[Name].Find(Field);
      if Node <> nil then Result := Node.AsJSON;
    end;

    // The four values in Reply: "int4,true,16,0".
    function ValuesText(): string;
    begin
      Result := SettingField('precision', 'value') + ',' +
        SettingField('use_graphics_card', 'value') + ',' +
        SettingField('prefill_window', 'value') + ',' +
        SettingField('prefill_tail_window', 'value');
    end;

    function GraphicsCardState(): string;
    begin
      Result := '';
      if (Reply <> nil) and (Reply.Find('graphics_card') is TJSONObject) then
        Result := Reply.Objects['graphics_card'].Get('state', '');
    end;

    function ReadFileText(): string;
    begin
      Result := '';
      if not FileExists(SettingsFile) then exit;
      with TStringList.Create do
      try
        LoadFromFile(SettingsFile);
        Result := Text;
      finally
        Free;
      end;
    end;

  begin
    Reply := nil;
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-settings-%d', [GetProcessID()]);
    SettingsFile := IncludeTrailingPathDelimiter(TempRoot) +
      csWebUIEngineSettingsFile;
    RemoveFolderTree(TempRoot);
    try
      StartServer([]);
      try
        ReadSettings();
        Check((Code = 200) and (FileNote = '') and (ValuesText() =
          '"int4",true,16,0') and (SettingField('precision', 'default') =
          '"int4"') and (SettingField('precision', 'allowed') =
          '["int4", "int8", "fp32"]') and
          (SettingField('use_graphics_card', 'default') = 'true') and
          (SettingField('prefill_window', 'min') = '0') and
          (SettingField('prefill_window', 'max') = '256') and
          (SettingField('prefill_tail_window', 'max') = '15') and
          (SettingField('precision', 'flag') = 'null') and
          (Reply.Get('settings_file', '') = SettingsFile) and
          not Reply.Get('reload_pending', true) and (Reply.Find('now_ms') <> nil),
          'settings: GET /api/settings without flags or file gives the defaults' +
          ' (int4, graphics card on, prefill window 16, tail 0) with their ranges: '
          + Reply.AsJSON);
        {$IFDEF OpenCL}
        Check(GraphicsCardState() = 'not_checked',
          'settings: before any load the graphics card is "not_checked"' +
          ' (GET loads no OpenCL)');
        {$ELSE}
        Check(GraphicsCardState() = 'not_built',
          'settings: a build without OpenCL reports the graphics card "not_built"');
        {$ENDIF}
        Body := HttpCall('POST', BaseURL + '/api/settings', '{"precision":' +
          ' "int8", "prefill_window": 32, "prefill_tail_window": 8,' +
          ' "use_graphics_card": true}', Code, Headers);
        FreeAndNil(Reply);
        Reply := ParseJSONObject(Body);
        FileText := ReadFileText();
        Check((Code = 200) and (ValuesText() = '"int8",true,32,8') and
          (SettingField('prefill_tail_window', 'max') = '31') and
          (Pos('"precision" : "int8"', FileText) > 0) and
          (Pos('"prefill_window" : 32', FileText) > 0) and
          (Pos('"prefill_tail_window" : 8', FileText) > 0) and
          not FileExists(SettingsFile + '.tmp'),
          'settings: POST /api/settings changes the values, answers like GET and' +
          ' writes ' + csWebUIEngineSettingsFile + ' (no .tmp left): ' + FileText);
        Body := HttpCall('POST', BaseURL + '/api/settings', '{"colour": "red"}',
          Code, Headers);
        Check((Code = 400) and (Pos('"code" : "unknown_setting"', Body) > 0) and
          (Pos('\"colour\" is not a setting.', Body) > 0),
          'settings: an unknown field is 400 unknown_setting: ' + Body);
        Body := HttpCall('POST', BaseURL + '/api/settings', '{"precision":' +
          ' "int3"}', Code, Headers);
        Check((Code = 400) and (Pos('"code" : "setting_invalid"', Body) > 0) and
          (Pos('"Model precision must be Smallest (4-bit), Balanced (8-bit) or' +
          ' Full (32-bit): \"int4\", \"int8\" or \"fp32\"."', Body) > 0),
          'settings: an unknown precision is 400 with the page''s label: ' + Body);
        HttpCall('POST', BaseURL + '/api/settings', '{"use_graphics_card":' +
          ' "yes"}', Code, Headers);
        Check(Code = 400, 'settings: use_graphics_card "yes" is 400');
        HttpCall('POST', BaseURL + '/api/settings', '{"prefill_window": 2.5}',
          Code, Headers);
        Check(Code = 400, 'settings: a prefill window of 2.5 is 400');
        Body := HttpCall('POST', BaseURL + '/api/settings', '{"prefill_window":' +
          ' 1}', Code, Headers);
        Check((Code = 400) and (Pos('"code" : "setting_out_of_range"', Body) > 0)
          and (Pos('"Prefill window must be 0 or a whole number from 2 to 256."',
          Body) > 0),
          'settings: a prefill window of 1 is 400 setting_out_of_range: ' + Body);
        Body := HttpCall('POST', BaseURL + '/api/settings',
          '{"prefill_tail_window": 40, "precision": "fp32"}', Code, Headers);
        IsRefused := Code = 400;
        ReadSettings();
        Check(IsRefused and (Pos('"Prefill tail window must be 0 (automatic),' +
          ' 1 (none) or a whole number from 2 to 31, below the prefill' +
          ' window."', Body) > 0) and
          (ValuesText() = '"int8",true,32,8'),
          'settings: a tail window above the window is 400 and a refused request' +
          ' changes no setting: ' + Body);
        HttpCall('POST', BaseURL + '/api/settings', '[1]', Code, Headers);
        Check(Code = 400, 'settings: a body that is not an object is 400');
      finally
        StopServer();
      end;

      StartServer([]);
      try
        ReadSettings();
        Check((FileNote = '') and (ValuesText() = '"int8",true,32,8'),
          'settings: the values of the file are back after a restart: ' +
          ValuesText());
      finally
        StopServer();
      end;

      StartServer(['--cpu', '--fp32']);
      try
        ReadSettings();
        Check((ValuesText() = '"fp32",false,32,8') and
          (SettingField('precision', 'flag') = '"--fp32"') and
          (SettingField('use_graphics_card', 'flag') = '"--cpu"') and
          (SettingField('prefill_window', 'flag') = 'null') and
          (GraphicsCardState() = 'off'),
          'settings: a flag wins over the file at start and is named in "flag";' +
          ' the graphics card is "off": ' + ValuesText());
        HttpCall('POST', BaseURL + '/api/settings', '{"precision": "int4"}', Code,
          Headers);
        ReadSettings();
        FileText := ReadFileText();
        Check((Code = 200) and (ValuesText() = '"int4",false,32,8') and
          (Pos('"precision" : "int4"', FileText) > 0) and
          (Pos('"use_graphics_card" : true', FileText) > 0),
          'settings: a change from the page wins over a flag and is saved; the' +
          ' file keeps the page''s own graphics card choice, not --cpu: ' +
          FileText);
        Handler.EngineSettings.NoteOpenCLOutcome(false,
          'CPU (no OpenCL platform found)');
        HttpCall('POST', BaseURL + '/api/settings', '{"use_graphics_card": true}',
          Code, Headers);
        ReadSettings();
        {$IFDEF OpenCL}
        Check((GraphicsCardState() = 'unusable') and
          (Reply.Objects['graphics_card'].Get('detail', '') =
          'CPU (no OpenCL platform found)'),
          'settings: after a load found no usable OpenCL device the graphics' +
          ' card is "unusable" with the load''s reason');
        {$ELSE}
        Check(GraphicsCardState() = 'not_built',
          'settings: without OpenCL the graphics card stays "not_built"');
        {$ENDIF}
      finally
        StopServer();
      end;

      // The file keeps only what the page chose, also for the window pair.
      SysUtils.DeleteFile(SettingsFile);
      StartServer(['--prefill-tail-window', '8']);
      try
        HttpCall('POST', BaseURL + '/api/settings', '{"prefill_window": 32}',
          Code, Headers);
        FileText := ReadFileText();
        Check((Code = 200) and (Pos('"prefill_window" : 32', FileText) > 0) and
          (Pos('prefill_tail_window', FileText) = 0),
          'settings: a window change saves the window, not the tail window of' +
          ' --prefill-tail-window 8: ' + FileText);
      finally
        StopServer();
      end;
      SysUtils.DeleteFile(SettingsFile);
      StartServer(['--prefill-window', '32']);
      try
        HttpCall('POST', BaseURL + '/api/settings', '{"prefill_tail_window": 8}',
          Code, Headers);
        FileText := ReadFileText();
        Check((Code = 200) and (Pos('"prefill_tail_window" : 8', FileText) > 0) and
          (Pos('"prefill_window"', FileText) = 0),
          'settings: a tail window change saves the tail window, not the window' +
          ' of --prefill-window 32: ' + FileText);
      finally
        StopServer();
      end;
      StartServer([]);
      try
        ReadSettings();
        Check((FileNote = '') and (ValuesText() = '"int4",true,16,8'),
          'settings: without the flag the next start uses the saved tail window' +
          ' with the default window: ' + ValuesText());
      finally
        StopServer();
      end;

      WriteTextFile(SettingsFile, 'not json {');
      StartServer([]);
      try
        ReadSettings();
        Check((Pos('is not usable', FileNote) > 0) and
          (Pos(SettingsFile, FileNote) > 0) and
          (ValuesText() = '"int4",true,16,0'),
          'settings: a malformed file is ignored with one log line and the' +
          ' defaults are used: ' + FileNote);
      finally
        StopServer();
      end;
      WriteTextFile(SettingsFile, '{"version": 1, "precision": "fp32",' +
        ' "colour": 1}');
      StartServer([]);
      try
        ReadSettings();
        Check((Pos('"colour" is not a setting', FileNote) > 0) and
          (ValuesText() = '"int4",true,16,0'),
          'settings: a file with an unknown field is ignored as a whole: ' +
          FileNote);
      finally
        StopServer();
      end;
    finally
      FreeAndNil(Reply);
      RemoveFolderTree(TempRoot);
    end;
  end;

  const
    // A catalogue needs a recommended entry of each task: those besides chat.
    csNoChatEntries =
      '{"id": "tiny-music", "name": "Tiny Music", "task": "music", "family":' +
      ' "musicgen", "description": "d", "recommended": true, "size_bytes": 1000,' +
      ' "sources": [{"repo": "test/tiny-chat", "files": ["config.json"]}]},' +
      '{"id": "absent-speech", "name": "Absent Speech", "task": "speech",' +
      ' "family": "kokoro", "description": "d", "recommended": true,' +
      ' "size_bytes": 1000, "sources": [{"repo": "test/absent", "files":' +
      ' ["config.json"]}], "voices": {"default": "af_heart", "ids":' +
      ' ["af_heart"]}},' +
      '{"id": "absent-image", "name": "Absent Image", "task": "image",' +
      ' "family": "stable-diffusion", "description": "d", "recommended": true,' +
      ' "size_bytes": 1000, "sources": [{"repo": "test/absent", "files":' +
      ' ["config.json"]}], "sizes": [{"name": "Square", "width": 512,' +
      ' "height": 512}]}';

  // The grammars of the answer formats, on whole texts, without a model.
  procedure AnswerFormatChecks();
  const
    csObjectFormat = '"response_format": {"type": "json_object"}';
    // The names é "\ and b, the second one optional.
    csTwoFields = '"answer_format": "fields", "answer_fields": [{"name":' +
      ' "'#$C3#$A9' \"\\", "type": "number", "required": true}, {"name": "b",' +
      ' "type": "text", "required": false}]';
    csSchema = '{"type": "object", "properties": {"'#$C3#$A9' \"\\":' +
      ' {"type": "integer", "description": "d"}, "b": {"type": "string"}},' +
      ' "required": ["'#$C3#$A9' \"\\"]}';
  var
    AcceptedText: string;     // of the choice under test, for the report

    // Whether the grammar that ReadAnswerFormat makes of Fields takes all of Text.
    function Accepts(const Fields, Text: string): boolean;
    var
      RequestObject: TJSONObject;
      GBNFText, ErrorCode, ErrMsg: string;
      Grammar: TNNetGrammar;
      Machine: TNNetGrammarMachine;
    begin
      Result := false;
      RequestObject := TJSONObject(GetJSON('{' + Fields + '}'));
      Grammar := nil;
      Machine := nil;
      try
        if not ReadAnswerFormat(RequestObject, GBNFText, ErrorCode, ErrMsg) then
          raise Exception.Create(ErrMsg);
        Grammar := TNNetGrammar.Create(GBNFText);
        Machine := TNNetGrammarMachine.Create(Grammar);
        Result := Machine.FeedString(Text) and Machine.IsComplete();
      finally
        Machine.Free;
        Grammar.Free;
        RequestObject.Free;
      end;
    end;

    function AcceptsJSON(const Text: string): boolean;
    begin
      Result := Accepts('"answer_format": "json"', Text);
    end;

    function AcceptsList(const Text: string): boolean;
    begin
      Result := Accepts('"answer_format": "list"', Text);
    end;

    // "response_format" with Schema.
    function SchemaFormat(const Schema: string): string;
    begin
      Result := '"response_format": {"type": "json_schema", "json_schema":' +
        ' {"name": "Test-1_a", "strict": false, "schema": ' + Schema + '}}';
    end;

    // One required field of FieldType that is named a.
    function AcceptsField(const FieldType, Text: string): boolean;
    begin
      Result := Accepts('"answer_format": "fields", "answer_fields":' +
        ' [{"name": "a", "type": "' + FieldType + '"}]', '{"a": ' + Text + '}');
    end;

    // The most fields, each a list of texts that may be left out: f1 to f20.
    function TwentyListFields(): string;
    var
      FieldPos: integer;
    begin
      Result := '';
      for FieldPos := 1 to 20 do
      begin
        if FieldPos > 1 then Result := Result + ', ';
        Result := Result + Format('{"name": "f%d", "type": "text_list",' +
          ' "required": false}', [FieldPos]);
      end;
      Result := '"answer_format": "fields", "answer_fields": [' + Result + ']';
    end;

    // Each printable ASCII character and some longer ones, alone and in a
    // text, as one of two choices: exactly the choices are accepted.
    function AreChoicesExact(): boolean;
    const
      csTexts: array[0..5] of string = ('root ::= "a" | [b]* # c',
        '\\"\n', '# x', #$E6#$97#$A5#$E6#$9C#$AC, #$F0#$9F#$98#$80'"',
        '::= {2} (.)?');
    var
      CharCode: integer;
      Choice: string;
      Choices: TJSONArray;
      Fields: string;
    begin
      Result := true;
      for CharCode := 33 to 126 + Length(csTexts) do
      begin
        if CharCode <= 126 then Choice := Chr(CharCode)
        else Choice := csTexts[CharCode - 127];
        AcceptedText := Choice;
        Choices := TJSONArray.Create([Choice, 'a' + Choice + ' b']);
        try
          Fields := '"answer_format": "choices", "answer_choices": ' +
            Choices.AsJSON;
        finally
          Choices.Free;
        end;
        Result := Accepts(Fields, Choice) and
          Accepts(Fields, 'a' + Choice + ' b') and
          not Accepts(Fields, 'a' + Choice) and
          not Accepts(Fields, Choice + 'b') and not Accepts(Fields, '');
        if not Result then exit;
      end;
    end;

  begin
    Check(AreChoicesExact(), 'chat: the grammar of "answer_choices" accepts' +
      ' exactly the choices, whatever characters they hold: ' + AcceptedText);
    Check(Accepts('"answer_format": "yes_no"', 'Yes') and
      Accepts('"answer_format": "yes_no"', 'No') and
      not Accepts('"answer_format": "yes_no"', 'yes') and
      not Accepts('"answer_format": "yes_no"', 'Yes.'),
      'chat: the yes_no grammar accepts Yes and No only');
    Check(AcceptsList('- a') and AcceptsList('- a b'#10'- '#$C3#$A9' # "x"') and
      AcceptsList(DupeString('- a'#10, 49) + '- a') and
      not AcceptsList(DupeString('- a'#10, 50) + '- a') and
      not AcceptsList('- ') and not AcceptsList('- a'#10) and
      not AcceptsList('a') and not AcceptsList('- a'#9'b') and
      not AcceptsList('- '#$C3),
      'chat: the list grammar accepts 1 to 50 "- " lines');
    Check(AcceptsJSON('{}') and AcceptsJSON('[]') and
      AcceptsJSON('{"a": [1, -0.5e+10, true, false, null], "'#$C3#$A9'": {'#10 +
      '  "#[\\\"\u00e9\n]": "'#$F0#$9F#$98#$80'"'#10'}}') and
      not AcceptsJSON('1') and not AcceptsJSON('{"a": 01}') and
      not AcceptsJSON('{"a"}') and not AcceptsJSON('[1,]') and
      not AcceptsJSON('["'#10'"]') and not AcceptsJSON('["'#0'"]') and
      not AcceptsJSON('["'#127'"]') and not AcceptsJSON('["\x"]') and
      not AcceptsJSON('["\u12"]') and not AcceptsJSON('["'#$FF'"]') and
      not AcceptsJSON('["'#$C3'"]') and not AcceptsJSON('[] ') and
      not AcceptsJSON('[' + StringOfChar(' ', 17) + ']'),
      'chat: the JSON grammar accepts an object or a list and refuses control' +
      ' characters, bytes that are not UTF-8, bad escapes and loose commas');
    Check(AcceptsField('text', '"x \" '#$C3#$A9'"') and
      AcceptsField('text', '""') and not AcceptsField('text', '1') and
      not AcceptsField('text', '"'#10'"') and
      AcceptsField('number', '-1.5') and not AcceptsField('number', '"1"') and
      AcceptsField('yes_no', 'true') and AcceptsField('yes_no', 'false') and
      not AcceptsField('yes_no', '"Yes"') and not AcceptsField('yes_no', 'null'),
      'chat: a text, number or yes_no field accepts its type only');
    Check(AcceptsField('text_list', '[]') and
      AcceptsField('text_list', '["x", "y"]') and
      AcceptsField('text_list', '["x"' + DupeString(', "x"', 49) + ']') and
      not AcceptsField('text_list', '["x"' + DupeString(', "x"', 50) + ']') and
      not AcceptsField('text_list', '[1]') and
      not AcceptsField('text_list', '"x"'),
      'chat: a text_list field accepts 0 to 50 texts');
    Check(Accepts(csTwoFields, '{"'#$C3#$A9' \"\\": 7, "b": "x"}') and
      Accepts(csTwoFields, '{"'#$C3#$A9' \"\\": 7}') and
      not Accepts(csTwoFields, '{"b": "x"}') and
      not Accepts(csTwoFields, '{"'#$C3#$A9' \"\\": 7, "c": "x"}') and
      not Accepts(csTwoFields, '{}'),
      'chat: only a field that is not required may be left out');
    Check(Accepts(TwentyListFields(), '{}') and
      Accepts(TwentyListFields(), '{"f1": ["x"], "f20": []}') and
      not Accepts(TwentyListFields(), '{"f20": [], "f1": []}'),
      'chat: 20 fields that may all be left out keep their order');
    Check(Accepts('"response_format": null, "answer_format": "yes_no"', 'Yes'),
      'chat: "response_format": null counts as absent');
    Check(Accepts(csObjectFormat, '{"a": [1]}') and Accepts(csObjectFormat, '{}')
      and not Accepts(csObjectFormat, '[]') and
      not Accepts(csObjectFormat, '{} '),
      'chat: the json_object format accepts one object only');
    Check(Accepts(SchemaFormat(csSchema), '{"'#$C3#$A9' \"\\": 7}') and
      Accepts(SchemaFormat(csSchema), '{"'#$C3#$A9' \"\\":7,"b":"x"}') and
      not Accepts(SchemaFormat(csSchema), '{"b":"x"}') and
      not Accepts(SchemaFormat(csSchema), '{"'#$C3#$A9' \"\\":7,"c":1}') and
      not Accepts(SchemaFormat(csSchema), '{"'#$C3#$A9' \"\\":"7"}'),
      'chat: a json_schema format accepts the objects of its schema only');
  end;

  // The chat feature end to end on tests/fixtures' tiny random-weight
  // qwen3_5 model (vocab 400), laid out like the Hub cache: no real checkpoint.
  procedure ChatLoopbackChecks(const ClientDir: string);
  const
    csTinyFiles: array[0..2] of string = ('tiny_qwen3_5_w32.safetensors',
      'tiny_qwen3_5_w32_config.json', 'tiny_bpe_split_qwen35_tokenizer.json');
    csSnapshotFiles: array[0..2] of string = ('model.safetensors', 'config.json',
      'tokenizer.json');
    csNestedFiles: array[0..5] of string = ('tokenizer_config.json',
      'generation_config.json', 'tokenizer.json', 'config.json',
      'model.safetensors.index.json', 'model.safetensors');
    csNestedLevels = 200000;
    csChatRepos: array[0..1] of string = ('test/tiny-chat', 'test/tiny-chat-2');
    csRequireTinyChat = '"model": "tiny-chat", "require_loaded": true,';
    csNotLoadedCode = '"code" : "chat_model_not_loaded"';
    // The pico Gemma 4 with both towers (tests/fixtures), a text tokenizer.
    csMMFiles: array[0..2] of string = ('tiny_gemma4mm.safetensors',
      'tiny_gemma4mm_config.json', 'tiny_bpe_split_qwen35_tokenizer.json');
    // The words by which DetectChatFormat tells the templates apart.
    csThinkingChatML = '<|im_start|> <think> </think>';
    csQwen35Template = csThinkingChatML + ' preserve_thinking';
    csQwen38Template = csQwen35Template + ' reasoning_effort';
  var
    IsReloaded: boolean;
    Opt: TWebUIOptions;
    Catalogue: TWebUICheckpointCatalogue;
    JobSystem: TWebUIJobSystem;
    Handler: TWebUIHTTPHandler;
    Uploads: TWebUIUploadStore;
    PictureId, SoundId: string;
    ServerThread: TServerThread;
    CallThread: THttpCallThread;
    Socket: TInetSocket;
    FixtureDir, TempRoot, OldCacheDir, BaseURL, Headers, Body,
      StreamText, ChunkText, RequestText, SlotState, SlotId, FreshReply,
      LongText, GreedyBody: string;
    Code, Port, FilePos, RepoPos, JobId, ProbeId, FrameCount, ReadCount,
      WordPos, ContextTokens: integer;
    Reply, JobObject: TJSONObject;
    Models: TJSONArray;
    StartTick: QWord;
    IsSeen, WasActive: boolean;
    AttemptPos: integer;
    ElapsedMs: QWord;
    StateText: string;
    Buffer: array[0..1023] of char;

    // The context length of the model in Folder, without --ctx.
    function ContextTokensOf(const Folder: string): integer;
    begin
      Result := ReadWebUIChatModelSettings(DefaultChatOptions(),
        TempRoot + Folder).Options.CtxLen;
    end;

    // ChatPromptOpensReasoning of a model folder that holds only ChatTemplate.
    function OpensReasoning(const ChatTemplate: string;
      ReasoningEffort: TChatReasoningEffort): boolean;
    var
      LaunchOptions: TChatOptions;
    begin
      LaunchOptions := DefaultChatOptions();
      LaunchOptions.ReasoningEffort := ReasoningEffort;
      WriteTextFile(TempRoot + '/template/tokenizer_config.json',
        '{"chat_template": "' + ChatTemplate + '"}');
      Result := ChatPromptOpensReasoning(ReadWebUIChatModelSettings(
        LaunchOptions, TempRoot + '/template'));
    end;

    function PostJSON(const Path, RequestBody: string): string;
    begin
      Result := HttpCall('POST', BaseURL + Path, RequestBody, Code, Headers);
    end;

    // The newest job of Kind in GET /api/jobs (a copy), or nil.
    function NewestJob(const Kind: string): TJSONObject;
    var
      JobsReply: TJSONObject;
      Jobs: TJSONArray;
      JobPos: integer;
    begin
      Result := nil;
      JobsReply := ParseJSONObject(HttpCall('GET', BaseURL + '/api/jobs', '',
        Code, Headers));
      try
        if (JobsReply = nil) or not (JobsReply.Find('jobs') is TJSONArray) then
          exit;
        Jobs := JobsReply.Arrays['jobs'];
        for JobPos := 0 to Jobs.Count - 1 do
          if Jobs.Objects[JobPos].Get('kind', '') = Kind then
            Exit(TJSONObject(Jobs.Objects[JobPos].Clone));
      finally
        JobsReply.Free;
      end;
    end;

    function JobSnapshot(Id: integer): TJSONObject;
    var
      JobReply: TJSONObject;
    begin
      Result := nil;
      JobReply := ParseJSONObject(HttpCall('GET', BaseURL + '/api/jobs/' +
        IntToStr(Id), '', Code, Headers));
      if (JobReply <> nil) and (JobReply.Find('job') is TJSONObject) then
        Result := TJSONObject(JobReply.Objects['job'].Clone);
      JobReply.Free;
    end;

    // Waits until the job is in State; its last snapshot stays in JobObject.
    function WaitJobState(Id: integer; const State: string;
      TimeoutMs: integer): boolean;
    begin
      StartTick := GetTickCount64();
      repeat
        FreeAndNil(JobObject);
        JobObject := JobSnapshot(Id);
        if (JobObject <> nil) and (JobObject.Get('state', '') = State) then
          Exit(true);
        Sleep(20);
      until GetTickCount64() - StartTick > QWord(TimeoutMs);
      Result := false;
    end;

    function PhaseLog(): string;
    begin
      Result := '';
      if (JobObject <> nil) and (JobObject.Find('phases') is TJSONArray) then
        Result := JobObject.Arrays['phases'].AsJSON;
    end;

    // Title "<Prefix> · <Text>"; the separator is not compared (no codepage
    // directive here, so a non-ASCII literal is not byte-exact).
    function IsTitled(Job: TJSONObject; const Prefix, Text: string): boolean;
    var
      Title: string;
    begin
      Title := Job.Get('title', '');
      Result := (Copy(Title, 1, Length(Prefix) + 1) = Prefix + ' ') and
        (Copy(Title, Length(Title) - Length(Text) + 1, MaxInt) = Text) and
        (Length(Title) <= Length(Prefix) + Length(Text) + 4);
    end;

    function ChatBody(const Extra, UserText: string): string;
    begin
      Result := '{' + Extra + '"messages": [{"role": "system", "content":' +
        ' "Be brief."}, {"role": "user", "content": "' + UserText + '"}]}';
    end;

    // A chat request to Model whose user message has Parts, then a question.
    function AttachmentBody(const Model, Parts: string): string;
    begin
      Result := '{"model": "' + Model + '", "max_tokens": 2, "messages":' +
        ' [{"role": "user", "content": [' + Parts + '{"type": "text",' +
        ' "text": "What is this?"}]}]}';
    end;

    function UploadPart(const PartType, Id: string): string;
    begin
      Result := '{"type": "' + PartType + '", "upload": "' + Id + '"}, ';
    end;

    // POST of Bytes to an upload route: the upload id, or ''.
    function PostUploadBytes(const Path, Bytes: string): string;
    var
      UploadReply: TJSONObject;
    begin
      Result := '';
      UploadReply := ParseJSONObject(HttpCallWithHeaders('POST', BaseURL + Path,
        Bytes, ['Content-Type: application/octet-stream'], Code, Headers));
      if (UploadReply <> nil) and (UploadReply.Find('upload') is TJSONObject) then
        Result := UploadReply.Objects['upload'].Get('id', '');
      UploadReply.Free;
    end;

    // The "attachments" of entry Id in GET /api/catalogue, as JSON text.
    function CatalogueAttachments(const Id: string): string;
    var
      CatalogueReply: TJSONObject;
      Items: TJSONArray;
      ItemPos: integer;
    begin
      Result := '';
      CatalogueReply := ParseJSONObject(HttpCall('GET', BaseURL +
        '/api/catalogue', '', Code, Headers));
      try
        if (CatalogueReply = nil) or
          not (CatalogueReply.Find('checkpoints') is TJSONArray) then exit;
        Items := CatalogueReply.Arrays['checkpoints'];
        for ItemPos := 0 to Items.Count - 1 do
          if (Items.Objects[ItemPos].Get('id', '') = Id) and
            (Items.Objects[ItemPos].Find('attachments') is TJSONArray) then
            Result := Items.Objects[ItemPos].Arrays['attachments'].AsJSON;
      finally
        CatalogueReply.Free;
      end;
    end;

    function IsUploadFile(const Id, Extension: string): boolean;
    begin
      Result := FileExists(Uploads.UploadsDir + Id + Extension);
    end;

    // The number at the start of a chat job's detail ("12 tokens"), else -1.
    function DetailTokens(Job: TJSONObject): integer;
    var
      Detail: string;
    begin
      Result := -1;
      if Job = nil then exit;
      Detail := Job.Get('detail', '');
      if Pos(' tokens', Detail) > 0 then
        Result := StrToIntDef(Copy(Detail, 1, Pos(' ', Detail) - 1), -1);
    end;

    // Waits for the newest chat job whose title holds TitleText to reach a
    // state, detail and token count; it stays in JobObject.
    function WaitChatJob(const TitleText, State, Detail: string;
      MinTokens, TimeoutMs: integer): boolean;
    begin
      StartTick := GetTickCount64();
      repeat
        FreeAndNil(JobObject);
        JobObject := NewestJob('chat');
        if (JobObject <> nil) and (Pos(TitleText, JobObject.Get('title', '')) > 0) and
          ((State = '') or (JobObject.Get('state', '') = State)) and
          ((Detail = '') or (JobObject.Get('detail', '') = Detail)) and
          (DetailTokens(JobObject) >= MinTokens) then Exit(true);
        Sleep(20);
      until GetTickCount64() - StartTick > QWord(TimeoutMs);
      Result := false;
    end;

    function ReplyFinishReason(const ReplyBody: string): string;
    var
      ReplyObject: TJSONObject;
    begin
      Result := '';
      ReplyObject := ParseJSONObject(ReplyBody);
      try
        if (ReplyObject <> nil) and (ReplyObject.Find('choices') is TJSONArray) then
          Result := ReplyObject.Arrays['choices'].Objects[0].Get(
            'finish_reason', '');
      finally
        ReplyObject.Free;
      end;
    end;

    // The message content of a non-streamed chat reply, or '' on failure.
    function ReplyContent(const ReplyBody: string): string;
    var
      ReplyObject: TJSONObject;
    begin
      Result := '';
      ReplyObject := ParseJSONObject(ReplyBody);
      try
        if (ReplyObject <> nil) and (ReplyObject.Find('choices') is TJSONArray) then
          Result := ReplyObject.Arrays['choices'].Objects[0].Objects['message'].Get(
            'content', '');
      finally
        ReplyObject.Free;
      end;
    end;

    // Cancels ProbeId when it is still in the list.
    procedure EndProbe();
    begin
      if ProbeId > 0 then JobSystem.Jobs.RequestCancel(ProbeId, WasActive);
      ProbeId := 0;
    end;

    procedure CheckLoadedRefusal(const Fields: string; Status: integer);
    var
      JobCount: integer;
      Response: string;
    begin
      JobCount := JobSystem.Jobs.Count();
      Response := PostJSON('/v1/chat/completions',
        ChatBody(Fields + ' "max_tokens": 2,', 'Private draft'));
      Check((Code = Status) and (JobCount = JobSystem.Jobs.Count()) and
        ((Status <> 409) or (Pos(csNotLoadedCode, Response) > 0)),
        Format('chat: %s returns %d without a job: %s', [Fields, Status, Response]));
    end;

    procedure CheckReplyStop(const Fields, TitleText, ExpectedError: string;
      Status: integer);
    var
      ReplyCall: THttpCallThread;
      IsRunning: boolean;
      StopReply: string;
    begin
      ReplyCall := THttpCallThread.Create('POST', BaseURL + '/v1/chat/completions',
        ChatBody(Fields + ' "max_tokens": 400, "top_k": 1,' +
        ' "request_id": "rq-story",', 'Tell me a story'));
      try
        IsRunning := WaitChatJob(TitleText, 'running', '', 3, 20000);
        StopReply := PostJSON('/api/chat/stop', '{"request_id": "rq-story"}');
        ReplyCall.WaitFor;
        Check(IsRunning and (Pos('"stopped" : true', StopReply) > 0) and
          (ReplyCall.Code = Status) and (Pos(ExpectedError, ReplyCall.ReplyText) > 0),
          'chat: POST /api/chat/stop stops generation with ' + Fields +
          ' and returns ' + ExpectedError);
      finally
        ReplyCall.Free;
        FreeAndNil(JobObject);
      end;
    end;

    function LoadedEngine(): TChatEngine;
    var
      EngineJob: TChatEngineProbeJob;
    begin
      EngineJob := TChatEngineProbeJob.Create(JobSystem.CheckpointSlot);
      JobSystem.SubmitHeld(EngineJob);
      EngineJob.WaitUntilFinishedForever();
      Result := EngineJob.Engine;
      EngineJob.Release();
    end;

    // The engine is as it was loaded, and a free greedy reply too.
    procedure CheckFreeAfterFormat(const Event: string);
    var
      Engine: TChatEngine;
    begin
      Engine := LoadedEngine();
      Check((Engine.Grammar = nil) and
        (Engine.Opt.ReasoningEffort = reDefault) and
        (Engine.OnDecodeStep = nil),
        'chat: ' + Event + ' leaves no grammar or reasoning choice in the engine');
      Body := PostJSON('/v1/chat/completions', GreedyBody);
      Check((Code = 200) and (ReplyContent(Body) = FreshReply),
        'chat: after ' + Event + ' the greedy reply equals the fresh engine''s: ' +
        Body);
    end;

    // One reply under Fields is Expected, or OtherExpected, and ends by itself.
    procedure CheckChoiceReply(const Fields, Expected, OtherExpected: string);
    begin
      Body := PostJSON('/v1/chat/completions', ChatBody('"model": "tiny-chat",' +
        ' "max_tokens": 100, ' + Fields, 'Is it so?'));
      Check((Code = 200) and (ReplyFinishReason(Body) = 'stop') and
        ((ReplyContent(Body) = Expected) or (ReplyContent(Body) = OtherExpected)),
        'chat: the reply is one of the allowed texts with ' + Fields + ' ' + Body);
    end;

    procedure CheckBadFormat(const Path, Fields, ErrorCode: string);
    var
      JobCount: integer;
      Extra: string;
    begin
      JobCount := JobSystem.Jobs.Count();
      Extra := '"model": "tiny-chat",' + Fields + ', "max_tokens": 2,';
      if Path = '/v1/completions' then Body := '{' + Extra + '"prompt": "a"}'
      else Body := ChatBody(Extra, 'Hi');
      Body := PostJSON(Path, Body);
      Check((Code = 400) and (JobCount = JobSystem.Jobs.Count()) and
        (Pos('"code" : "' + ErrorCode + '"', Body) > 0),
        'chat: ' + Path + ' with ' + Fields + ' is 400 ' + ErrorCode +
        ' without a job: ' + Body);
    end;

    // ErrorCode for a json_schema format whose "json_schema" object is Fields.
    procedure CheckBadSchema(const Fields, ErrorCode: string);
    begin
      CheckBadFormat('/v1/chat/completions', '"response_format": {"type":' +
        ' "json_schema", "json_schema": {' + Fields + '}}', ErrorCode);
    end;

    // Replies under a schema without free text end by themselves and match it.
    procedure SchemaReplyChecks();
    const
      csFields = '"model": "tiny-chat", "max_tokens": 300, "response_format":' +
        ' {"type": "json_schema", "json_schema": {"name": "weather",' +
        ' "schema": {"type": "object", "properties": {' +
        '"windy": {"type": "boolean"}, "unit \"'#$C3#$A9'\"": {"enum":' +
        ' ["C", "F"]}, "days": {"type": "array", "items": {"type":' +
        ' ["integer", "null"]}, "minItems": 1, "maxItems": 3}},' +
        ' "required": ["unit \"'#$C3#$A9'\"", "days"]}}},';
    var
      ReplyPos, MemberPos: integer;
      Answer: TJSONObject;
      TemperatureUnit, Days: TJSONData;
      IsMatch: boolean;
    begin
      for ReplyPos := 1 to 6 do
      begin
        Body := PostJSON('/v1/chat/completions', ChatBody(csFields,
          'The weather, please'));
        Answer := ParseJSONObject(ReplyContent(Body));
        try
          IsMatch := (Code = 200) and (ReplyFinishReason(Body) = 'stop') and
            (Answer <> nil);
          if IsMatch then
          begin
            TemperatureUnit := Answer.Find('unit "'#$C3#$A9'"');
            Days := Answer.Find('days');
            IsMatch := (TemperatureUnit is TJSONString) and
              ((TemperatureUnit.AsString = 'C') or (TemperatureUnit.AsString = 'F')) and
              (Days is TJSONArray) and (Days.Count in [1..3]);
            for MemberPos := 0 to Answer.Count - 1 do
              IsMatch := IsMatch and ((Answer.Items[MemberPos] = TemperatureUnit) or
                (Answer.Items[MemberPos] = Days) or
                ((Answer.Names[MemberPos] = 'windy') and
                (Answer.Items[MemberPos] is TJSONBoolean)));
          end;
          Check(IsMatch, 'chat: a json_schema answer ends and matches its' +
            ' schema: ' + Body);
        finally
          Answer.Free;
        end;
      end;
      CheckFreeAfterFormat('a json_schema answer');
    end;

    procedure AnswerFormatReplyChecks();
    const
      csChatPath = '/v1/chat/completions';
      csFieldsFormat = '"answer_format": "fields"';
      csNumberField = '{"name": "a", "type": "number"}';
      csChoicesFormat = '"answer_format": "choices"';
      // As JSON: a quote and backslash, and two characters above ASCII.
      csOddChoices = csChoicesFormat + ', "answer_choices":' +
        ' ["C# \"x\\y\" [z]", "'#$C3#$A9#$E6#$97#$A5'"],';
      csGreedy = ' "top_k": 1,';
      // The random tiny model writes on: these are the longest free parts.
      csListStream = '"model": "tiny-chat", "stream": true,' +
        ' "answer_format": "list",';
    var
      Finish, Content: string;
      Parsed: TJSONData;
      ReplyPos, StopCount: integer;

      procedure CheckBadFields(const FieldsText, ErrorCode: string);
      begin
        CheckBadFormat(csChatPath, csFieldsFormat + ', "answer_fields": [' +
          FieldsText + ']', ErrorCode);
      end;

    begin
      CheckChoiceReply('"answer_format": "yes_no",' + csGreedy, 'Yes', 'No');
      CheckChoiceReply('"answer_format": "yes_no",', 'Yes', 'No');
      CheckChoiceReply(csOddChoices + csGreedy, 'C# "x\y" [z]',
        #$C3#$A9#$E6#$97#$A5);
      CheckChoiceReply(csOddChoices + ' "repetition_penalty": 1.5,',
        'C# "x\y" [z]', #$C3#$A9#$E6#$97#$A5);
      CheckChoiceReply(csChoicesFormat + ', "answer_choices": ["'#$C3#$A9 +
        '", "'#$E6#$97#$A5'"],', #$C3#$A9, #$E6#$97#$A5);
      CheckFreeAfterFormat('an answer that ended');

      StopCount := 0;
      for ReplyPos := 1 to 6 do
      begin
        Body := PostJSON(csChatPath, ChatBody('"model": "tiny-chat",' +
          ' "max_tokens": 40, "answer_format": "json",', 'A record, please'));
        Finish := ReplyFinishReason(Body);
        Content := ReplyContent(Body);
        Parsed := nil;
        if Finish = 'stop' then
        try
          Inc(StopCount);
          Parsed := GetJSON(Content);
        except
          on E: Exception do Finish := E.Message;
        end;
        Check((Code = 200) and (Content <> '') and (Content[1] in ['{', '[']) and
          ((Finish = 'length') or ((Finish = 'stop') and (Parsed <> nil))),
          'chat: a JSON answer that ends by itself parses: ' + Body);
        Parsed.Free;
      end;
      WriteLn(Format('chat: %d of 6 JSON answers ended by themselves', [StopCount]));
      Body := PostJSON(csChatPath, ChatBody('"model": "tiny-chat",' +
        ' "max_tokens": 2, "answer_format": "json",' + csGreedy, 'Cut'));
      Check((Code = 200) and (ReplyFinishReason(Body) = 'length'),
        'chat: "max_tokens" cuts a JSON answer: ' + Body);
      CheckFreeAfterFormat('an answer cut by its length');

      Body := PostJSON(csChatPath, ChatBody('"model": "tiny-chat",' +
        ' "max_tokens": 200, ' + csFieldsFormat + ', "answer_fields": [{"name":' +
        ' "'#$C3#$A9'", "type": "yes_no"}],', 'Fields, please'));
      Parsed := ParseJSONObject(ReplyContent(Body));
      Check((Code = 200) and (ReplyFinishReason(Body) = 'stop') and
        (Parsed <> nil) and (Parsed.Count = 1) and
        (TJSONObject(Parsed).Find(#$C3#$A9) is TJSONBoolean),
        'chat: a fields answer ends and holds its field: ' + Body);
      Parsed.Free;

      SchemaReplyChecks();
      CheckReplyStop(csListStream, 'Tell me a story', 'EWebUIJobCancelled', 200);
      CheckFreeAfterFormat('a stopped answer');

      ReadCount := 0;
      RequestText := RawPostText(Port, csChatPath, ChatBody(csListStream +
        ' "max_tokens": 400,' + csGreedy, 'Leaving'));
      Socket := TInetSocket.Create('127.0.0.1', Port);
      try
        Socket.IOTimeout := 5000;
        Socket.WriteBuffer(RequestText[1], Length(RequestText));
        ReadCount := Socket.Read(Buffer, SizeOf(Buffer));
      finally
        Socket.Free;
      end;
      Check((ReadCount > 0) and WaitChatJob('Leaving', 'done', '', 1, 5000) and
        (DetailTokens(JobObject) < 400),
        'chat: a client that leaves ends its list answer early');
      FreeAndNil(JobObject);
      CheckFreeAfterFormat('a client that left');

      Body := PostJSON(csChatPath, ChatBody('"model": "tiny-chat",' +
        ' "answer_format": "yes_no",', LongText));
      Check((Code = 400) and (Pos('context_length_exceeded', Body) > 0),
        'chat: a too long conversation with a format is refused: ' + Body);
      CheckFreeAfterFormat('a refused answer');

      CheckBadFormat(csChatPath, '"answer_format": "xml"', 'answer_format_unknown');
      CheckBadFormat(csChatPath, '"answer_format": null', 'answer_format_unknown');
      CheckBadFormat(csChatPath, '"answer_format": ""', 'answer_format_unknown');
      CheckBadFormat(csChatPath, '"answer_choices": ["a", "b"]',
        'answer_choices_unused');
      CheckBadFormat(csChatPath, csChoicesFormat, 'answer_choices_count');
      CheckBadFormat(csChatPath, csChoicesFormat + ', "answer_choices": ["a"]',
        'answer_choices_count');
      CheckBadFormat(csChatPath, csChoicesFormat + ', "answer_choices": ["0"' +
        DupeString(', "x"', 20) + ']', 'answer_choices_count');
      CheckBadFormat(csChatPath, csChoicesFormat + ', "answer_choices": ["a", 1]',
        'answer_choice_invalid');
      CheckBadFormat(csChatPath, csChoicesFormat +
        ', "answer_choices": ["a", "b\n"]', 'answer_choice_invalid');
      CheckBadFormat(csChatPath, csChoicesFormat +
        ', "answer_choices": ["a", ""]', 'answer_choice_invalid');
      CheckBadFormat(csChatPath, csChoicesFormat + ', "answer_choices": ["a", "' +
        StringOfChar('b', 101) + '"]', 'answer_choice_invalid');
      CheckBadFormat(csChatPath, csChoicesFormat +
        ', "answer_choices": ["a", "b", "a"]', 'answer_choice_repeated');
      CheckBadFormat(csChatPath, '"answer_fields": [' + csNumberField + ']',
        'answer_fields_unused');
      CheckBadFormat(csChatPath, csFieldsFormat, 'answer_fields_count');
      CheckBadFields('', 'answer_fields_count');
      CheckBadFields(csNumberField + DupeString(', ' + csNumberField, 20),
        'answer_fields_count');
      CheckBadFields('"a"', 'answer_field_invalid');
      CheckBadFields('{"name": " a", "type": "text"}', 'answer_field_invalid');
      CheckBadFields('{"name": "' + StringOfChar('a', 101) +
        '", "type": "text"}', 'answer_field_invalid');
      CheckBadFields('{"name": "a"}', 'answer_field_invalid');
      CheckBadFields(csNumberField + ', {"name": "b", "type": "date"}',
        'answer_field_invalid');
      Check(Pos('field 2', Body) > 0,
        'chat: a refused field is named by its number: ' + Body);
      CheckBadFields('{"name": "a", "type": "text", "required": 1}',
        'answer_field_invalid');
      CheckBadFields(csNumberField + ', ' + csNumberField,
        'answer_field_repeated');
      CheckBadFormat('/v1/completions', '"answer_fields": []',
        'answer_format_not_supported');
      CheckBadFormat('/v1/completions', '"answer_format": "yes_no"',
        'answer_format_not_supported');
      CheckBadFormat('/v1/completions', '"response_format": {"type": "text"}',
        'answer_format_not_supported');
      CheckBadFormat(csChatPath, '"answer_format": "json", "response_format":' +
        ' {"type": "text"}', 'answer_format_conflict');
      CheckBadFormat(csChatPath, '"response_format": "json_object"',
        'response_format_invalid');
      CheckBadFormat(csChatPath, '"response_format": {"type": "xml"}',
        'response_format_invalid');
      CheckBadFormat(csChatPath, '"response_format": {"type": "json_schema"}',
        'response_format_invalid');
      CheckBadSchema('"schema": {"type": "object"}', 'response_format_invalid');
      CheckBadSchema('"name": "a b", "schema": {"type": "object"}',
        'response_format_invalid');
      CheckBadSchema('"name": "' + StringOfChar('a', 65) +
        '", "schema": {"type": "object"}', 'response_format_invalid');
      CheckBadSchema('"name": "a", "schema": true', 'response_format_invalid');
      CheckBadSchema('"name": "a", "schema": {"type": "array"}',
        'response_schema_not_supported');
      CheckBadSchema('"name": "a", "schema": {"type": "object",' +
        ' "properties": {"b": {"type": "string", "pattern": "x"}}}',
        'response_schema_not_supported');
      Check(Pos('#/properties/b: \"pattern\"', Body) > 0,
        'chat: the refusal of a schema names the place and the keyword: ' + Body);
      CheckBadSchema('"name": "a", "schema": {"type": "object", "title": "' +
        StringOfChar('a', 16384) + '"}', 'response_schema_not_supported');
    end;

    // The probe holds the lane while a model switch waits ahead of this
    // reply, or while the HTTP thread changes the engine settings.
    procedure CheckQueuedLoadedReply(ChangePrecision: boolean);
    var
      ReplyJobId: integer;
      QueuedCall: THttpCallThread;
    begin
      QueuedCall := THttpCallThread.Create('POST', BaseURL + '/v1/chat/completions',
        ChatBody(csRequireTinyChat + ' "max_tokens": 2,', 'Private draft'));
      try
        ReplyJobId := -1;
        if WaitChatJob('Chat', 'queued', '', -1, 20000) then
          ReplyJobId := JobObject.Get('id', -1);
        if ChangePrecision then
        begin
          Body := PostJSON('/api/settings', '{"precision": "int8"}');
          Check((Code = 200) and (Pos('"reload_pending" : true', Body) > 0),
            'chat: after a precision change the model in memory is pending a reload');
        end;
        EndProbe();
        QueuedCall.WaitFor;
        Check((ReplyJobId > 0) and (QueuedCall.Code = 409) and
          (Pos(csNotLoadedCode, QueuedCall.ReplyText) > 0) and
          WaitJobState(ReplyJobId, 'failed', 3000) and
          (Pos('Loading ', PhaseLog()) = 0) and (Pos('Unloaded ', PhaseLog()) = 0),
          'chat: require_loaded rechecks the model and settings after waiting' +
          ' and refuses without reloading: ' + QueuedCall.ReplyText);
      finally
        EndProbe();
        QueuedCall.Free;
        FreeAndNil(JobObject);
      end;
    end;

    // Puts deeply nested JSON into FileName of tiny-chat-2, asks for its chat
    // defaults and its load, then restores the file.
    procedure CheckNestedModelFile(const FileName: string);
    var
      ModelFile, NestedText, DefaultsBody: string;
      HeaderBytes: int64;
      DefaultsCode, NestedJobId: integer;
    begin
      ModelFile := HubLocalPath('test/tiny-chat-2', FileName);
      if FileExists(ModelFile) then RenameFile(ModelFile, ModelFile + '.kept');
      NestedText := '{"a": ' + StringOfChar('[', csNestedLevels);
      if FileName = 'model.safetensors' then
      begin
        HeaderBytes := Length(NestedText);
        SetLength(NestedText, HeaderBytes + 8);
        Move(NestedText[1], NestedText[9], HeaderBytes);
        Move(HeaderBytes, NestedText[1], 8);
      end;
      WriteTextFile(ModelFile, NestedText);
      try
        DefaultsBody := HttpCall('GET', BaseURL + '/api/chat/defaults/tiny-chat-2',
          '', DefaultsCode, Headers);
        if FileName = 'tokenizer_config.json' then
          Check((DefaultsCode = 422) and
            (Pos('"model_files_unreadable"', DefaultsBody) > 0) and
            (Pos('Tiny Chat Two cannot be used: ' + FileName +
            ' nests lists and objects deeper than 64 levels, so' +
            ' it cannot be read. Choose another model.', DefaultsBody) > 0),
            'chat: the defaults of a model with a deeply nested ' + FileName +
            ' are 422: ' + DefaultsBody)
        else
          Check(DefaultsCode = 200, 'chat: a deeply nested ' + FileName +
            ' leaves the defaults readable: ' + DefaultsBody);
        // A generation_config.json that cannot be read counts as absent.
        if FileName <> 'generation_config.json' then
        begin
          Reply := ParseJSONObject(PostJSON('/api/chat/load', '{"model": "tiny-chat-2"}'));
          NestedJobId := -1;
          if (Reply <> nil) and (Reply.Find('job') is TJSONObject) then
            NestedJobId := Reply.Objects['job'].Get('id', -1);
          FreeAndNil(Reply);
          StateText := '';
          if (NestedJobId > 0) and WaitJobState(NestedJobId, 'failed', 30000) then
            StateText := JobObject.Get('error', '');
          Check(Pos(FileName + ' nests lists and objects deeper than', StateText) > 0,
            'chat: a deeply nested ' + FileName + ' fails the load by its name: ' +
            StateText);
        end;
        HttpCall('GET', BaseURL + '/api/system', '', Code, Headers);
        Check(Code = 200, 'chat: the server runs on after a deeply nested ' + FileName);
      finally
        DeleteFile(ModelFile);
        if FileExists(ModelFile + '.kept') then
          RenameFile(ModelFile + '.kept', ModelFile);
      end;
    end;

  begin
    Reply := nil;
    JobObject := nil;
    ProbeId := 0;
    FixtureDir := ExpandFileName(IncludeTrailingPathDelimiter(ClientDir) +
      '../../tests/fixtures') + '/';
    IsSeen := true;
    for FilePos := 0 to High(csTinyFiles) do
      IsSeen := IsSeen and FileExists(FixtureDir + csTinyFiles[FilePos]);
    Check(IsSeen, 'chat: the tiny qwen3_5 fixture files are in ' + FixtureDir);
    if not IsSeen then exit;
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-chat-%d', [GetProcessID()]);
    Check(OpensReasoning(csQwen35Template, reDefault) and
      OpensReasoning(csQwen38Template, reDefault) and
      not OpensReasoning(csQwen35Template, reOff) and
      not OpensReasoning(csQwen38Template, reOff) and
      not OpensReasoning(csThinkingChatML, reDefault),
      'chat: the prompt opens the reasoning for the Qwen3.5 and Qwen3.8' +
      ' templates unless reasoning is off, and never for plain ChatML');
    OldCacheDir := HubGetCacheDir;
    UseTestCacheDir(TempRoot);
    for RepoPos := 0 to High(csChatRepos) do
    begin
      ForceDirectories(ExtractFileDir(HubLocalPath(csChatRepos[RepoPos],
        'config.json')));
      for FilePos := 0 to High(csTinyFiles) do
        CopyFixture(FixtureDir + csTinyFiles[FilePos],
          HubLocalPath(csChatRepos[RepoPos], csSnapshotFiles[FilePos]));
    end;
    // The tiny model with a model_type the network builder does not know.
    ForceDirectories(ExtractFileDir(HubLocalPath('test/odd-chat', 'config.json')));
    for FilePos := 0 to High(csTinyFiles) do
      CopyFixture(FixtureDir + csTinyFiles[FilePos],
        HubLocalPath('test/odd-chat', csSnapshotFiles[FilePos]));
    WriteTextFile(HubLocalPath('test/odd-chat', 'config.json'), StringReplace(
      FileBytes(FixtureDir + 'tiny_qwen3_5_w32_config.json'),
      '"model_type": "qwen3_5",', '"model_type": "odd_kind",', []));
    // The pico Gemma 4 with both towers, and a copy without the audio tower.
    for RepoPos := 0 to 1 do
    begin
      if RepoPos = 0 then RequestText := 'test/tiny-mm'
      else RequestText := 'test/tiny-mm-vision';
      ForceDirectories(ExtractFileDir(HubLocalPath(RequestText, 'config.json')));
      for FilePos := 0 to High(csMMFiles) do
        CopyFixture(FixtureDir + csMMFiles[FilePos],
          HubLocalPath(RequestText, csSnapshotFiles[FilePos]));
    end;
    WriteTextFile(HubLocalPath('test/tiny-mm-vision', 'config.json'),
      StringReplace(FileBytes(FixtureDir + 'tiny_gemma4mm_config.json'),
      '"audio_config":', '"unused_audio_config":', []));
    Catalogue := TWebUICheckpointCatalogue.Create;
    Catalogue.LoadFromJSONText('{"version": 1, "checkpoints": [' +
      '{"id": "tiny-chat", "name": "Tiny Chat", "task": "chat", "family":' +
      ' "chat-engine", "description": "d", "recommended": true, "size_bytes":' +
      ' 300000, "sources": [{"repo": "test/tiny-chat", "model_repo": true,' +
      ' "files": ["tokenizer.json"]}]},' +
      '{"id": "tiny-chat-2", "name": "Tiny Chat Two", "task": "chat", "family":' +
      ' "chat-engine", "description": "d", "recommended": false, "size_bytes":' +
      ' 300000, "sources": [{"repo": "test/tiny-chat-2", "model_repo": true,' +
      ' "files": ["tokenizer.json"]}]},' +
      '{"id": "odd-chat", "name": "Odd Chat", "task": "chat", "family":' +
      ' "chat-engine", "description": "d", "recommended": false, "size_bytes":' +
      ' 300000, "sources": [{"repo": "test/odd-chat", "model_repo": true,' +
      ' "files": ["tokenizer.json"]}]},' +
      '{"id": "absent-chat", "name": "Absent Chat", "task": "chat", "family":' +
      ' "chat-engine", "description": "d", "recommended": false, "size_bytes":' +
      ' 300000, "sources": [{"repo": "test/absent-chat", "model_repo": true,' +
      ' "files": ["tokenizer.json"]}]},' +
      '{"id": "tiny-mm", "name": "Tiny MM", "task": "chat", "family":' +
      ' "chat-engine", "description": "d", "recommended": false, "size_bytes":' +
      ' 300000, "attachments": ["image", "audio"], "sources": [{"repo":' +
      ' "test/tiny-mm", "model_repo": true, "files": ["tokenizer.json"]}]},' +
      '{"id": "tiny-mm-vision", "name": "Tiny MM Vision", "task": "chat",' +
      ' "family": "chat-engine", "description": "d", "recommended": false,' +
      ' "size_bytes": 300000, "attachments": ["image"], "sources": [{"repo":' +
      ' "test/tiny-mm-vision", "model_repo": true, "files":' +
      ' ["tokenizer.json"]}]},' +
      csNoChatEntries + ']}', 'chat-test.json');
    Check(ParseArgs(['--cpu', '--ctx', '2048', '--test-chat-token-delay', '30'],
      ClientDir, Opt), 'chat: options --cpu --ctx 2048 --test-chat-token-delay 30');
    Port := FindFreeLoopbackPort();
    BaseURL := Format('http://127.0.0.1:%d', [Port]);
    Opt.Port := Port;
    Opt.DataDir := TempRoot + '/data';
    JobSystem := TWebUIJobSystem.Create(50);
    Handler := TWebUIHTTPHandler.Create(Opt, JobSystem);
    Uploads := TWebUIUploadStore.Create(TempRoot + '/data/' + csWebUIUploadsFolder);
    Handler.AddFeature(TWebUICheckpointFeature.Create(Catalogue));
    Handler.AddFeature(TWebUIChatFeature.Create(Catalogue, Uploads));
    Handler.AddFeature(TWebUIUploadsFeature.Create(Uploads));
    ServerThread := TServerThread.Create(true);
    ServerThread.FreeOnTerminate := false;
    ServerThread.Server := CreateWebUIHTTPServer(Handler, Opt.Host, Opt.Port);
    ServerThread.Start;
    try
      StartTick := GetTickCount64();
      repeat
        Body := HttpCall('GET', BaseURL + '/v1/models', '', Code, Headers);
        if Code = 200 then break;
        Sleep(50);
      until GetTickCount64() - StartTick > 3000;
      Reply := ParseJSONObject(Body);
      IsSeen := (Reply <> nil) and (Reply.Find('data') is TJSONArray);
      if IsSeen then
      begin
        Models := Reply.Arrays['data'];
        IsSeen := (Models.Count = 5) and
          (Models.Objects[0].Get('id', '') = 'tiny-chat') and
          (Models.Objects[1].Get('id', '') = 'tiny-chat-2') and
          (Models.Objects[2].Get('id', '') = 'odd-chat') and
          (Models.Objects[3].Get('id', '') = 'tiny-mm') and
          (Models.Objects[0].Get('name', '') = 'Tiny Chat');
      end;
      Check((Code = 200) and IsSeen, 'chat: GET /v1/models lists the chat' +
        ' entries on disk only: ' + Body);
      FreeAndNil(Reply);

      Body := PostJSON('/v1/chat/completions', ChatBody('"model": "absent-chat",',
        'Hello'));
      Check((Code = 409) and (Pos('Absent Chat is not downloaded yet. Press' +
        ' Download, then try again when the download has finished.', Body) > 0),
        'chat: a model that is not downloaded is 409 with the sentence: ' + Body);
      Body := PostJSON('/v1/chat/completions', ChatBody('"model": "nope",', 'Hi'));
      Check((Code = 404) and (Pos('There is no model \"nope\"', Body) > 0),
        'chat: an unknown model is 404: ' + Body);
      Body := PostJSON('/v1/chat/completions', ChatBody('"model": "tiny-music",',
        'Hi'));
      Check((Code = 400) and (Pos('Tiny Music is not a chat model', Body) > 0),
        'chat: a model of another task is 400: ' + Body);
      Body := PostJSON('/v1/chat/completions', ChatBody('"model": 7,', 'Hi'));
      Check(Code = 400, 'chat: a model that is not a string is 400');
      Body := PostJSON('/api/chat/load', '{"model": "absent-chat"}');
      Check((Code = 409) and (Pos('is not downloaded yet', Body) > 0),
        'chat: POST /api/chat/load of a missing model is 409');
      Reply := ParseJSONObject(PostJSON('/api/chat/load', '{"model": "odd-chat"}'));
      JobId := -1;
      if (Code = 200) and (Reply <> nil) and (Reply.Find('job') is TJSONObject) then
        JobId := Reply.Objects['job'].Get('id', -1);
      FreeAndNil(Reply);
      StateText := '';
      if (JobId > 0) and WaitJobState(JobId, 'failed', 30000) then
        StateText := JobObject.Get('error', '');
      Check((Pos('Odd Chat could not be loaded: this program cannot run this' +
        ' kind of model (', StateText) = 1) and
        (Pos('odd_kind', StateText) > 0) and
        (Pos('Choose another model on the Models screen.', StateText) > 0) and
        (Pos('download it again', StateText) = 0),
        'chat: a model whose model_type the engine cannot build fails to load' +
        ' with two plain sentences (engine words in brackets), not the' +
        ' damaged-files advice: ' + StateText);

      Reply := ParseJSONObject(HttpCall('GET', BaseURL +
        '/api/chat/defaults/tiny-chat', '', Code, Headers));
      Check((Code = 200) and (Reply <> nil) and (Reply.Find('defaults') is
        TJSONObject) and (Abs(Reply.Objects['defaults'].Get('top_p', 0.0) - 0.2) <
        1e-6) and (Abs(Reply.Objects['defaults'].Get('repetition_penalty', 0.0) -
        1.05) < 1e-6) and (Reply.Objects['defaults'].Get('top_k', -1) = 0) and
        (Reply.Objects['defaults'].Get('max_tokens', 0) = 8192) and
        (Reply.Find('reasoning') is TJSONBoolean) and
        (Reply.Find('reasoning_in_prompt') is TJSONBoolean),
        'chat: GET /api/chat/defaults/<id> gives the fallback sampling (top-p' +
        ' 0.2, repetition 1.05) of a model without generation_config.json,' +
        ' and whether its format writes reasoning and its prompt opens it');
      Check((Reply <> nil) and (Reply.Get('context_tokens', 0) = 2048),
        'chat: GET /api/chat/defaults/<id> gives --ctx as "context_tokens"');
      FreeAndNil(Reply);
      ForceDirectories(TempRoot + '/context');
      WriteTextFile(TempRoot + '/context/config.json',
        '{"max_position_embeddings": 4096}');
      ContextTokens := ContextTokensOf('/context');
      WriteTextFile(TempRoot + '/context/config.json',
        '{"max_position_embeddings": 131072}');
      Check((ContextTokens = 4096) and (ContextTokensOf('/context') = 32768)
        and (ContextTokensOf('/no-context') = 32768),
        'chat: without --ctx the context is max_position_embeddings, at most' +
        ' 32768, also when the model gives none');
      HttpCall('GET', BaseURL + '/api/chat/defaults/absent-chat', '', Code, Headers);
      Check(Code = 409, 'chat: GET /api/chat/defaults of a missing model is 409');
      for FilePos := 0 to High(csNestedFiles) do
        CheckNestedModelFile(csNestedFiles[FilePos]);

      // Attachments: the catalogue field, the files' answer, the refusals.
      Check((Pos('field "attachments" belongs to a "chat" entry.',
        CatalogueError('{"version": 1, "checkpoints": [{"id": "s", "name": "S",' +
        ' "task": "speech", "family": "kokoro", "description": "d",' +
        ' "recommended": true, "size_bytes": 1, "attachments": ["image"],' +
        ' "sources": [{"repo": "a/b", "files": ["c.json"]}], "voices":' +
        ' {"default": "af_heart", "ids": ["af_heart"]}}]}')) > 0) and
        (Pos('field "attachments" must be a list of "image" and "audio", each' +
        ' at most once.', CatalogueError('{"version": 1, "checkpoints": [{"id":' +
        ' "c", "name": "C", "task": "chat", "family": "chat-engine",' +
        ' "description": "d", "recommended": true, "size_bytes": 1,' +
        ' "attachments": ["image", "image"], "sources": [{"repo": "a/b",' +
        ' "files": ["c.json"]}]}]}')) > 0),
        'chat: the catalogue loader refuses "attachments" on a speech entry' +
        ' and a kind given twice');
      Check((CatalogueAttachments('tiny-mm') = '["image", "audio"]') and
        (CatalogueAttachments('tiny-chat') = '[]'),
        'chat: GET /api/catalogue gives each entry its "attachments": ' +
        CatalogueAttachments('tiny-mm'));
      Body := HttpCall('GET', BaseURL + '/api/chat/defaults/tiny-mm', '', Code,
        Headers);
      Reply := ParseJSONObject(Body);
      Check((Code = 200) and (Reply <> nil) and
        (Reply.Find('attachments') is TJSONArray) and
        (Reply.Arrays['attachments'].AsJSON = '["image", "audio"]') and
        (Reply.Find('reasoning_marks') is TJSONNull),
        'chat: GET /api/chat/defaults of the pico Gemma 4 reads "attachments"' +
        ' from its files: ' + Body);
      Check((Reply <> nil) and (Reply.Find('attachment_limits') is TJSONObject) and
        (Reply.Objects['attachment_limits'].Get('attachments_max', 0) =
        csWebUIChatMaxAttachments) and
        (Reply.Objects['attachment_limits'].Get('sound_seconds_max', 0) =
        csWebUIChatMaxSoundSeconds) and
        (Pos('"picture" : { "side_max" : 4096, "pixels_max" : 4194304,' +
        ' "upload_bytes_max" : 33554432 }', Body) > 0),
        'chat: GET /api/chat/defaults gives the "attachment_limits" of a model' +
        ' that reads pictures and sounds: ' + Body);
      FreeAndNil(Reply);
      Body := HttpCall('GET', BaseURL + '/api/chat/defaults/tiny-mm-vision', '',
        Code, Headers);
      Check(Pos('"attachments" : ["image"]', Body) > 0,
        'chat: a config.json without audio_config gives pictures only: ' + Body);
      Body := HttpCall('GET', BaseURL + '/api/chat/defaults/tiny-chat', '',
        Code, Headers);
      Check(Pos('"attachments" : []', Body) > 0,
        'chat: a text model takes no attachments: ' + Body);
      PictureId := PostUploadBytes(csWebUIUploadsPath, SamplePng(8, 8, false));
      Body := PostJSON('/v1/chat/completions', AttachmentBody('tiny-chat',
        UploadPart('image_upload', PictureId)));
      Check((PictureId <> '') and (Code = 400) and
        (Pos('"attachments_not_supported"', Body) > 0) and
        (Pos('Tiny Chat cannot read pictures or sounds.', Body) > 0) and
        IsUploadFile(PictureId, '.png'),
        'chat: a picture sent to a text model is 400 attachments_not_supported' +
        ' and its upload stays waiting: ' + Body);
      Body := PostJSON('/v1/chat/completions', AttachmentBody('tiny-mm',
        '{"type": "image_url", "image_url": {"url": "data:image/png;base64,' +
        'AAAA"}}, '));
      Check((Code = 400) and (Pos('"attachment_inline"', Body) > 0),
        'chat: an inline data: picture is 400 attachment_inline: ' + Body);
      SoundId := PostUploadBytes(csWebUIAudioUploadsPath, SampleWav(8000, 1, 800));
      Body := PostJSON('/v1/chat/completions', AttachmentBody('tiny-mm-vision',
        UploadPart('audio_upload', SoundId)));
      Check((SoundId <> '') and (Code = 400) and
        (Pos('"attachment_kind_not_supported"', Body) > 0) and
        (Pos('Tiny MM Vision cannot read sounds.', Body) > 0) and
        IsUploadFile(SoundId, '.wav'),
        'chat: a sound sent to a pictures-only model is 400' +
        ' attachment_kind_not_supported, the upload kept: ' + Body);
      RequestText := '';
      for FilePos := 0 to csWebUIChatMaxAttachments do
        RequestText := RequestText + UploadPart('image_upload', PictureId);
      Body := PostJSON('/v1/chat/completions', AttachmentBody('tiny-mm',
        RequestText));
      Check((Code = 400) and (Pos('"too_many_attachments"', Body) > 0) and
        IsUploadFile(PictureId, '.png'),
        'chat: 11 attachments are 400 too_many_attachments: ' + Body);
      Body := PostJSON('/v1/chat/completions', AttachmentBody('tiny-mm',
        UploadPart('image_upload', PictureId) + UploadPart('audio_upload',
        SoundId) + UploadPart('image_upload', 'nope') +
        UploadPart('audio_upload', 'nope2')));
      Check((Code = 404) and (Pos('"upload_unknown"', Body) > 0) and
        (Pos('"uploads" : ["nope", "nope2"]', Body) > 0) and
        (Pos('This picture is no longer on the server. Add it again, or' +
        ' remove it from the message.', Body) > 0) and
        IsUploadFile(PictureId, '.png') and IsUploadFile(SoundId, '.wav') and
        (Uploads.WaitingCount() = 2) and (Uploads.HeldCount() = 0),
        'chat: unknown uploads are 404 upload_unknown naming them all, and the' +
        ' other uploads stay waiting: ' + Body);
      Body := PostJSON('/v1/chat/completions', AttachmentBody('tiny-mm',
        UploadPart('audio_upload', PictureId)));
      Check((Code = 404) and (Pos('"upload_unknown"', Body) > 0) and
        (Pos('This sound is no longer on the server.', Body) > 0) and
        IsUploadFile(PictureId, '.png') and (Uploads.WaitingCount() = 2),
        'chat: a picture named in an audio_upload part is 404 upload_unknown: ' +
        Body);
      Body := HttpCall('DELETE', BaseURL + csWebUIUploadsPath + '/' + SoundId,
        '', Code, Headers);
      Check((Code = 200) and (Pos('"deleted" : true', Body) > 0) and
        not IsUploadFile(SoundId, '.wav') and (Uploads.WaitingCount() = 1),
        'chat: DELETE /api/uploads/<id> deletes a waiting upload: ' + Body);
      SoundId := PostUploadBytes(csWebUIAudioUploadsPath,
        SampleWav(8000, 1, 8000 * 31));
      Body := PostJSON('/v1/chat/completions', AttachmentBody('tiny-mm',
        UploadPart('image_upload', PictureId) + UploadPart('audio_upload',
        SoundId)));
      Check((SoundId <> '') and (Code = 400) and
        (Pos('"sound_too_long"', Body) > 0) and
        (Pos('This sound is 31 seconds long; Tiny MM reads at most 30 seconds' +
        ' of a sound.', Body) > 0) and IsUploadFile(SoundId, '.wav') and
        (Uploads.WaitingCount() = 2) and (Uploads.HeldCount() = 0),
        'chat: a sound over 30 seconds is 400 sound_too_long, every upload' +
        ' left waiting: ' + Body);
      Body := HttpCall('DELETE', BaseURL + csWebUIUploadsPath + '/' + SoundId,
        '', Code, Headers);
      Body := HttpCall('DELETE', BaseURL + csWebUIUploadsPath + '/' + SoundId,
        '', Code, Headers);
      Check((Code = 200) and (Pos('"deleted" : false', Body) > 0) and
        not IsUploadFile(SoundId, '.wav'),
        'chat: DELETE of an upload already gone answers deleted: false: ' + Body);
      Body := HttpCall('DELETE', BaseURL + csWebUIUploadsPath + '/notes',
        '', Code, Headers);
      Check(Code = 404, 'chat: DELETE /api/uploads/<not an id> is 404');

      CheckLoadedRefusal('"require_loaded": "true", "model": "tiny-chat",', 400);
      CheckLoadedRefusal('"require_loaded": null, "model": "tiny-chat",', 400);
      CheckLoadedRefusal('"require_loaded": true,', 400);
      CheckLoadedRefusal('"require_loaded": true, "model": "",', 400);
      CheckLoadedRefusal('"require_loaded": true, "model": "  ",', 400);
      CheckLoadedRefusal(csRequireTinyChat, 409);

      // Load, then the same load again.
      Reply := ParseJSONObject(PostJSON('/api/chat/load', '{"model": "tiny-chat"}'));
      JobId := -1;
      if (Code = 200) and (Reply <> nil) and (Reply.Find('job') is TJSONObject) then
        JobId := Reply.Objects['job'].Get('id', -1);
      FreeAndNil(Reply);
      Check((JobId > 0) and WaitJobState(JobId, 'done', 30000) and
        (JobObject.Get('kind', '') = 'load') and
        (JobObject.Get('title', '') = 'Load Tiny Chat') and
        (Pos('"Loading Tiny Chat"', PhaseLog()) > 0) and
        (Pos('"Loaded Tiny Chat"', PhaseLog()) > 0) and
        (Pos('Model: qwen3_5', PhaseLog()) > 0),
        'chat: POST /api/chat/load runs a load job whose phases hold the engine' +
        ' notices: ' + PhaseLog());
      FreeAndNil(JobObject);
      Reply := ParseJSONObject(PostJSON('/api/chat/load', '{"model": "tiny-chat"}'));
      Check((Code = 200) and (Reply <> nil) and Reply.Get('loaded', false) and
        (Reply.Find('job') is TJSONNull),
        'chat: POST /api/chat/load of the loaded model answers loaded: true');
      FreeAndNil(Reply);

      CheckLoadedRefusal('"require_loaded": true, "model": "tiny-chat-2",', 409);
      CheckLoadedRefusal('"require_loaded": true, "model": "TINY-CHAT",', 409);
      CheckLoadedRefusal('"require_loaded": true, "model": "tiny-music",', 409);
      Body := PostJSON('/v1/chat/completions',
        ChatBody(csRequireTinyChat + ' "max_tokens": 4,', 'Private draft'));
      Check((Code = 200) and (Pos('"model" : "tiny-chat"', Body) > 0) and
        (Pos('"role" : "assistant"', Body) > 0),
        'chat: require_loaded reuses Tiny Chat: ' + Body);
      JobObject := NewestJob('chat');
      Check((JobObject <> nil) and (JobObject.Get('title', '') = 'Chat') and
        (Pos('Private draft', JobObject.AsJSON) = 0) and
        (Pos('Loading ', PhaseLog()) = 0) and (Pos('Unloaded ', PhaseLog()) = 0),
        'chat: require_loaded keeps the draft out of Activity and skips loading');
      FreeAndNil(JobObject);
      Body := PostJSON('/v1/completions', '{' + csRequireTinyChat +
        ' "prompt": "Private text", "max_tokens": 2}');
      Check((Code = 200) and (Pos('"text_completion"', Body) > 0),
        'chat: require_loaded also accepts text completions: ' + Body);
      JobObject := NewestJob('chat');
      Check((JobObject <> nil) and (JobObject.Get('title', '') = 'Complete') and
        (Pos('Private text', JobObject.AsJSON) = 0),
        'chat: require_loaded keeps the text prompt out of Activity');
      FreeAndNil(JobObject);

      // A streamed round trip with the usage chunk.
      StreamText := HttpCall('POST', BaseURL + '/v1/chat/completions',
        ChatBody('"model": "tiny-chat", "stream": true, "stream_options":' +
        ' {"include_usage": true}, "max_tokens": 6, "temperature": 0.5,',
        'Hello there, how are you?'), Code, Headers);
      FrameCount := 0;
      ChunkText := StreamText;
      while Pos('"delta" : { "content"', ChunkText) > 0 do
      begin
        Inc(FrameCount);
        Delete(ChunkText, 1, Pos('"delta" : { "content"', ChunkText) + 5);
      end;
      Check((Code = 200) and (Pos('text/event-stream', Headers) > 0) and
        (Pos('"role" : "assistant"', StreamText) > 0) and (FrameCount >= 1) and
        (Pos('"completion_tokens" : 6', StreamText) > 0) and
        (Pos('"time_to_first_token_ms" : ', StreamText) > 0) and
        (Pos('"tokens_per_second" : ', StreamText) > 0) and
        (Pos('"model" : "tiny-chat"', StreamText) > 0) and
        (Pos('data: [DONE]', StreamText) > 0),
        Format('chat: a streamed reply has the role chunk, %d content frames,' +
        ' usage with time_to_first_token_ms and tokens_per_second, then [DONE]',
        [FrameCount]));
      JobObject := NewestJob('chat');
      Check((JobObject <> nil) and (JobObject.Get('state', '') = 'done') and
        IsTitled(JobObject, 'Chat', 'Hello there, how are you?') and
        (JobObject.Get('detail', '') = '6 tokens'),
        'chat: the jobs list shows the reply as a chat job with "6 tokens": ' +
        JobObject.AsJSON);
      FreeAndNil(JobObject);

      // Without "model": the loaded chat model answers; not streamed.
      Reply := ParseJSONObject(PostJSON('/v1/chat/completions',
        ChatBody('"max_tokens": 4,', 'Hi')));
      Check((Code = 200) and (Reply <> nil) and
        (Reply.Get('model', '') = 'tiny-chat') and
        (Reply.Arrays['choices'].Objects[0].Objects['message'].Get('role', '') =
        'assistant') and (Reply.Objects['usage'].Get('completion_tokens', 0) > 0),
        'chat: a request without "model" gets a whole reply from the loaded model');
      FreeAndNil(Reply);
      Reply := ParseJSONObject(PostJSON('/v1/completions',
        '{"model": "tiny-chat", "prompt": "Once upon", "max_tokens": 3}'));
      Check((Code = 200) and (Reply <> nil) and
        (Reply.Get('object', '') = 'text_completion'),
        'chat: POST /v1/completions answers a text_completion');
      FreeAndNil(Reply);
      JobObject := NewestJob('chat');
      Check((JobObject <> nil) and
        IsTitled(JobObject, 'Complete', 'Once upon'),
        'chat: a /v1/completions job is titled "Complete · <prompt>"');
      FreeAndNil(JobObject);

      // A malformed request is refused before its job could unload the model
      // in memory; a query string does not change the route.
      Body := PostJSON('/v1/chat/completions', ChatBody('"model": "tiny-chat-2",' +
        ' "n": 2,', 'Two please'));
      JobSystem.CheckpointSlot.ReadState(SlotState, SlotId);
      Check((Code = 400) and (Pos('only \"n\": 1 is supported', Body) > 0) and
        (SlotState = 'loaded') and (SlotId = 'tiny-chat'),
        'chat: a request with "n": 2 is 400 and Tiny Chat stays in memory: ' + Body);
      Body := PostJSON('/v1/chat/completions', ChatBody('"model": "tiny-chat-2",' +
        ' "stream": "yes",', 'Stream it'));
      JobSystem.CheckpointSlot.ReadState(SlotState, SlotId);
      Check((Code = 400) and (SlotId = 'tiny-chat'),
        'chat: a request with "stream": "yes" is 400 and loads nothing: ' + Body);
      Body := PostJSON('/v1/completions', '{"model": "tiny-chat-2", "prompt": 5}');
      JobSystem.CheckpointSlot.ReadState(SlotState, SlotId);
      Check((Code = 400) and (SlotId = 'tiny-chat'),
        'chat: a completion whose prompt is not a string is 400 and loads nothing');
      Body := PostJSON('/v1/chat/completions', ChatBody('"model": "tiny-chat",' +
        ' "request_id": 12,', 'Hi'));
      Check(Code = 400, 'chat: a request_id that is not a text is 400');
      Body := PostJSON('/v1/chat/completions?from=test', ChatBody('"model":' +
        ' "tiny-chat", "max_tokens": 2,', 'Query'));
      Check(Code = 200, 'chat: a query string after /v1/chat/completions is' +
        ' served: ' + IntToStr(Code));

      // Too long for the context window: 400 with a machine-readable code.
      LongText := '';
      for WordPos := 1 to 2500 do LongText := LongText + 'word ';
      Body := PostJSON('/v1/chat/completions', ChatBody('"model": "tiny-chat",' +
        ' "max_tokens": 2,', LongText));
      Check((Code = 400) and (Pos('"code" : "context_length_exceeded"', Body) > 0)
        and (Pos('This conversation is longer than Tiny Chat can read at once.',
        Body) > 0) and (Pos('--ctx', Body) = 0),
        'chat: a prompt longer than the context window is 400 with code' +
        ' context_length_exceeded and a web UI sentence: ' + Body);
      Body := RawHttpExchange(Port, 'POST /v1/chat/completions HTTP/1.1'#13#10 +
        Format('Host: 127.0.0.1:%d'#13#10, [Port]) +
        'Content-Type: application/json'#13#10 +
        'Content-Length: 2000000'#13#10#13#10);
      Check((RawStatusCode(Body) = 413) and
        (Pos('"code" : "request_too_large"', Body) > 0),
        'chat: a body over 1 MiB is 413 with code request_too_large');

      // A request queued behind another job, cancelled before it runs. The
      // probe holds the compute lane until it is cancelled.
      ProbeId := JobSystem.Submit(TProbeJob.Create(wjlCompute, 120000));
      CallThread := THttpCallThread.Create('POST', BaseURL + '/v1/chat/completions',
        ChatBody('"model": "tiny-chat", "stream": true, "max_tokens": 4,',
        'Queued'));
      try
        IsSeen := WaitChatJob('Queued', 'queued', '', -1, 20000);
        JobId := -1;
        if IsSeen then JobId := JobObject.Get('id', -1);
        if IsSeen then PostJSON('/api/jobs/' + IntToStr(JobId) + '/cancel', '');
        EndProbe();
        CallThread.WaitFor;
        Check(IsSeen and (CallThread.Code = 409) and
          (Pos('The answer was stopped before it was finished. Send the message' +
          ' again to get a whole answer.', CallThread.ReplyText) > 0) and
          WaitJobState(JobId, 'cancelled', 3000) and
          (JobObject.Find('started_ms') is TJSONNull),
          'chat: a request cancelled while queued gets a 409 JSON error and' +
          ' never runs: ' + CallThread.ReplyText);
      finally
        EndProbe();
        CallThread.Free;
        FreeAndNil(JobObject);
      end;

      // POST /api/chat/stop of a queued reply, and of one not yet arrived.
      ProbeId := JobSystem.Submit(TProbeJob.Create(wjlCompute, 120000));
      CallThread := THttpCallThread.Create('POST', BaseURL + '/v1/chat/completions',
        ChatBody(csRequireTinyChat + ' "stream": true, "max_tokens": 4,' +
        ' "request_id": "rq-queued",', 'Stopped in the queue'));
      try
        IsSeen := WaitChatJob('Chat', 'queued', '', -1, 20000);
        JobId := -1;
        if IsSeen then JobId := JobObject.Get('id', -1);
        Body := PostJSON('/api/chat/stop', '{"request_id": "rq-queued"}');
        EndProbe();
        CallThread.WaitFor;
        Check(IsSeen and (JobObject.Find('result') is TJSONObject) and
          (JobObject.Objects['result'].Get('request_id', '') = 'rq-queued'),
          'chat: a reply job names its request_id in the result');
        Check(IsSeen and (Pos('"stopped" : true', Body) > 0) and
          (CallThread.Code = 409) and WaitJobState(JobId, 'cancelled', 3000) and
          (JobObject.Find('started_ms') is TJSONNull),
          'chat: POST /api/chat/stop cancels a queued require_loaded reply: ' +
          Body);
      finally
        EndProbe();
        CallThread.Free;
        FreeAndNil(JobObject);
      end;
      Body := PostJSON('/api/chat/stop', '{"request_id": "rq-early"}');
      Check((Code = 200) and (Pos('"stopped" : false', Body) > 0),
        'chat: POST /api/chat/stop of a reply that has not arrived answers' +
        ' stopped: false');
      JobObject := NewestJob('chat');
      JobId := -1;
      if JobObject <> nil then JobId := JobObject.Get('id', -1);
      FreeAndNil(JobObject);
      Body := PostJSON('/v1/chat/completions', ChatBody('"model": "tiny-chat",' +
        ' "request_id": "rq-early",', 'Too late'));
      ReadCount := Code;
      JobObject := NewestJob('chat');
      Check((ReadCount = 409) and (JobObject <> nil) and
        (JobObject.Get('id', -1) = JobId),
        'chat: a reply stopped before it arrived is 409 and starts no job: ' +
        Body);
      FreeAndNil(JobObject);

      // A streamed reply cancelled from the jobs list stops at the next token.
      // The cancel is sent once a content frame has arrived: the job reports
      // tokens before the first text is written (special tokens and split UTF-8
      // write nothing), and a cancel then is a 409, not a stream. The random
      // tiny model may end its reply on its own first (an end-of-text token);
      // such an attempt is repeated.
      for AttemptPos := 1 to 3 do
      begin
        StreamText := '';
        JobId := -1;
        IsSeen := false;
        ElapsedMs := 0;
        RequestText := RawPostText(Port, '/v1/chat/completions', ChatBody(
          '"model": "tiny-chat", "stream": true, "max_tokens": 400,',
          'A long one ' + IntToStr(AttemptPos)));
        try
          Socket := TInetSocket.Create('127.0.0.1', Port);
          try
            Socket.IOTimeout := 5000;
            Socket.WriteBuffer(RequestText[1], Length(RequestText));
            IsSeen := RawReadUntil(Socket, StreamText,
              '"delta" : { "content"') > 0;
            JobObject := NewestJob('chat');
            if (JobObject <> nil) and (Pos('A long one ' + IntToStr(AttemptPos),
              JobObject.Get('title', '')) > 0) then JobId := JobObject.Get('id', -1);
            FreeAndNil(JobObject);
            if IsSeen then PostJSON('/api/jobs/' + IntToStr(JobId) + '/cancel', '');
            StartTick := GetTickCount64();
            if IsSeen then RawReadUntil(Socket, StreamText, '');
            ElapsedMs := GetTickCount64() - StartTick;
          finally
            Socket.Free;
          end;
        except
          // One failed check, not the end of the selftest.
          on E: Exception do StreamText := StreamText + ' [socket: ' + E.Message + ']';
        end;
        try
          WaitJobState(JobId, 'cancelled', 3000);
          StateText := '';
          if JobObject <> nil then
            StateText := JobObject.Get('state', '') + ', ' +
              JobObject.Get('detail', '');
          if (StateText <> '') and (Copy(StateText, 1, 4) = 'done') and
            (AttemptPos < 3) then continue;
          Check(IsSeen and (RawStatusCode(StreamText) = 200) and
            (Pos('EWebUIJobCancelled: The answer was stopped before it was' +
            ' finished.', StreamText) > 0) and
            (Pos('[DONE]', StreamText) = 0) and (ElapsedMs < 3000) and
            (Copy(StateText, 1, 9) = 'cancelled'),
            Format('chat: a cancel from the jobs list ends the stream with an' +
            ' error frame and the job as cancelled (attempt %d: HTTP %d, %s,' +
            ' %d ms)', [AttemptPos, RawStatusCode(StreamText), StateText,
            ElapsedMs]));
          break;
        finally
          FreeAndNil(JobObject);
        end;
      end;

      // A client that goes away mid-stream: the job ends at its next write.
      RequestText := RawPostText(Port, '/v1/chat/completions', ChatBody(
        '"model": "tiny-chat", "stream": true, "max_tokens": 400,', 'Going away'));
      Socket := TInetSocket.Create('127.0.0.1', Port);
      try
        Socket.IOTimeout := 5000;
        Socket.WriteBuffer(RequestText[1], Length(RequestText));
        ReadCount := Socket.Read(Buffer, SizeOf(Buffer));
      finally
        Socket.Free;
      end;
      Sleep(100);
      JobObject := NewestJob('chat');
      JobId := -1;
      if JobObject <> nil then JobId := JobObject.Get('id', -1);
      Check((ReadCount > 0) and (JobObject <> nil) and
        IsTitled(JobObject, 'Chat', 'Going away') and
        WaitJobState(JobId, 'done', 3000) and
        (StrToIntDef(Copy(JobObject.Get('detail', ''), 1,
        Pos(' ', JobObject.Get('detail', '')) - 1), 400) < 100),
        'chat: a client that disconnects mid-stream ends its job early: ' +
        JobObject.Get('detail', ''));
      FreeAndNil(JobObject);

      // Another chat model: its load unloads the first one.
      ProbeId := JobSystem.Submit(TProbeJob.Create(wjlCompute, 120000));
      Reply := ParseJSONObject(PostJSON('/api/chat/load', '{"model": "tiny-chat-2"}'));
      JobId := -1;
      if (Reply <> nil) and (Reply.Find('job') is TJSONObject) then
        JobId := Reply.Objects['job'].Get('id', -1);
      FreeAndNil(Reply);
      CheckQueuedLoadedReply(false);
      JobSystem.CheckpointSlot.ReadState(SlotState, SlotId);
      Check((SlotId = 'tiny-chat-2') and WaitJobState(JobId, 'done', 30000) and
        (Pos('"Unloaded Tiny Chat", "Loading Tiny Chat Two"', PhaseLog()) > 0),
        'chat: loading another model starts with "Unloaded Tiny Chat" and' +
        ' the queued reply leaves Tiny Chat Two in memory');
      FreeAndNil(JobObject);
      // On a fresh engine: the greedy reference reply.
      GreedyBody := ChatBody('"model": "tiny-chat", "max_tokens": 8,' +
        ' "top_k": 1,', 'Tell me a story');
      Body := PostJSON('/v1/chat/completions', GreedyBody);
      FreshReply := ReplyContent(Body);
      Check((Code = 200) and (FreshReply <> ''),
        'chat: a reply from the unloaded model loads it again: ' + Body);

      // Stopped while reading a long message (the prefill).
      CallThread := THttpCallThread.Create('POST', BaseURL + '/v1/chat/completions',
        ChatBody('"model": "tiny-chat", "stream": true, "max_tokens": 4,' +
        ' "request_id": "rq-prefill",', 'Read this: ' + Copy(LongText, 1, 1000)));
      try
        IsSeen := WaitChatJob('Read this:', 'running',
          'Reading the message', -1, 20000);
        JobId := -1;
        if IsSeen then JobId := JobObject.Get('id', -1);
        Body := PostJSON('/api/chat/stop', '{"request_id": "rq-prefill"}');
        StartTick := GetTickCount64();
        CallThread.WaitFor;
        Check(IsSeen and (Pos('"stopped" : true', Body) > 0) and
          (CallThread.Code = 409) and (GetTickCount64() - StartTick < 3000) and
          WaitJobState(JobId, 'cancelled', 3000) and
          (JobObject.Get('detail', '') = 'Reading the message'),
          'chat: POST /api/chat/stop during the prefill ends the reply before' +
          ' its first token: ' + CallThread.ReplyText);
      finally
        CallThread.Free;
        FreeAndNil(JobObject);
      end;

      // Stop during generation, then repeat the greedy request: the same text.
      CheckReplyStop('"model": "tiny-chat", "stream": true,', 'Tell me a story',
        'EWebUIJobCancelled', 200);
      CheckReplyStop(csRequireTinyChat, 'Chat', 'The answer was stopped', 409);
      Body := PostJSON('/v1/chat/completions', GreedyBody);
      Check((Code = 200) and (ReplyContent(Body) = FreshReply),
        'chat: after stopped replies the greedy reply equals the fresh engine''s: "' +
        ReplyContent(Body) + '" vs "' + FreshReply + '"');
      AnswerFormatReplyChecks();

      // A changed engine setting: the model in memory loads again before
      // the next job, through the same unload/load path.
      ProbeId := JobSystem.Submit(TProbeJob.Create(wjlCompute, 120000));
      CheckQueuedLoadedReply(true);
      CheckLoadedRefusal(csRequireTinyChat, 409);
      Reply := ParseJSONObject(PostJSON('/api/chat/load', '{"model": "tiny-chat"}'));
      JobId := -1;
      if (Reply <> nil) and (Reply.Find('job') is TJSONObject) then
        JobId := Reply.Objects['job'].Get('id', -1);
      FreeAndNil(Reply);
      IsReloaded := (JobId > 0) and WaitJobState(JobId, 'done', 30000);
      Check(IsReloaded and
        (Pos('"Unloaded Tiny Chat", "Loading Tiny Chat"', PhaseLog()) > 0) and
        (Pos('int8 weights', PhaseLog()) > 0),
        'chat: POST /api/chat/load of the model in memory loads it again with' +
        ' int8 weights: ' + PhaseLog());
      FreeAndNil(JobObject);
      Body := HttpCall('GET', BaseURL + '/api/settings', '', Code, Headers);
      Check(Pos('"reload_pending" : false', Body) > 0,
        'chat: after the reload no reload is pending');
      PostJSON('/api/settings', '{"prefill_window": 8, "prefill_tail_window": 4}');
      Body := PostJSON('/v1/chat/completions', ChatBody('"model": "tiny-chat",' +
        ' "require_loaded": false, "max_tokens": 3,', 'Windows changed'));
      JobObject := NewestJob('chat');
      Check((Code = 200) and (ReplyContent(Body) <> '') and (JobObject <> nil) and
        (Pos('"Unloaded Tiny Chat", "Loading Tiny Chat"', PhaseLog()) > 0) and
        (Pos('width-8', PhaseLog()) > 0),
        'chat: a reply after a prefill window change loads the model again with' +
        ' the new window, then answers: ' + PhaseLog());
      FreeAndNil(JobObject);
      // The graphics card asked: OpenCL runs or the CPU takes over; never a failure.
      PostJSON('/api/settings', '{"use_graphics_card": true}');
      Body := PostJSON('/v1/chat/completions', ChatBody('"model": "tiny-chat",' +
        ' "max_tokens": 3,', 'Graphics card'));
      StateText := HttpCall('GET', BaseURL + '/api/settings', '', ReadCount,
        Headers);
      {$IFDEF OpenCL}
      Check((Code = 200) and (ReplyContent(Body) <> '') and
        ((Pos('"state" : "in_use"', StateText) > 0) or
        (Pos('"state" : "unusable"', StateText) > 0)),
        'chat: with the graphics card asked the reply comes (OpenCL or the CPU' +
        ' fallback) and the state is reported: ' + Copy(StateText,
        Pos('"graphics_card"', StateText), 160));
      {$ELSE}
      Check((Code = 200) and (ReplyContent(Body) <> '') and
        (Pos('"state" : "not_built"', StateText) > 0),
        'chat: with the graphics card asked a build without OpenCL answers on' +
        ' the CPU and reports "not_built"');
      {$ENDIF}

      // A reply with a picture: the first request moves the upload to the
      // held list, later ones read it again (here the pico's text tokenizer
      // cannot spell the markers, so the job refuses after reading the files).
      Uploads.RemoveAllFiles();
      PictureId := PostUploadBytes(csWebUIUploadsPath, SamplePng(8, 8, false));
      Body := PostJSON('/v1/chat/completions', AttachmentBody('tiny-mm',
        UploadPart('image_upload', PictureId)));
      Check((PictureId <> '') and (Code = 400) and
        (Pos('"attachments_not_supported"', Body) > 0) and
        IsUploadFile(PictureId, '.png') and (Uploads.WaitingCount() = 0) and
        (Uploads.HeldCount() = 1),
        'chat: a reply with a picture ends with its upload held: ' +
        IntToStr(Code) + ' ' + Body);
      Body := PostJSON('/v1/chat/completions', AttachmentBody('tiny-mm',
        UploadPart('image_upload', PictureId) +
        UploadPart('image_upload', PictureId)));
      Check((Code = 400) and (Pos('"attachments_not_supported"', Body) > 0) and
        IsUploadFile(PictureId, '.png') and (Uploads.HeldCount() = 1),
        'chat: a held upload named again, twice in one request, is read and' +
        ' stays held: ' + IntToStr(Code) + ' ' + Body);
      Body := HttpCall('DELETE', BaseURL + csWebUIUploadsPath + '/' + PictureId,
        '', Code, Headers);
      Check((Code = 200) and (Pos('"deleted" : true', Body) > 0) and
        not IsUploadFile(PictureId, '.png') and (Uploads.HeldCount() = 0),
        'chat: DELETE /api/uploads/<id> deletes a held upload: ' + Body);
      Body := PostJSON('/v1/chat/completions', AttachmentBody('tiny-mm',
        UploadPart('image_upload', PictureId)));
      Check((Code = 404) and (Pos('"upload_unknown"', Body) > 0) and
        (Pos('This picture is no longer on the server.', Body) > 0),
        'chat: a deleted held upload is 404 upload_unknown: ' + Body);

      // After CancelAll (the program stopping) a new request is refused.
      JobSystem.Jobs.CancelAll();
      Body := PostJSON('/v1/chat/completions', ChatBody('"model": "tiny-chat",' +
        ' "max_tokens": 2,', 'After stop'));
      Check((Code = 503) and (Pos('The program is stopping and takes no new' +
        ' work.', Body) > 0),
        'chat: a request after CancelAll is 503 with the sentence: ' + Body);
    finally
      FreeAndNil(Reply);
      FreeAndNil(JobObject);
      Handler.RequestStop();
      ServerThread.WaitFor;
      JobSystem.Jobs.CancelAll();
      ServerThread.Server.Free;
      ServerThread.Free;
      Handler.Free;
      JobSystem.Free;
      Uploads.Free;
      Catalogue.Free;
      HubSetCacheDir(OldCacheDir);
      RemoveFolderTree(TempRoot);
    end;
  end;

  // The /api/coder routes on prepared replies, then one reply of the tiny model.
  procedure CoderChecks(const ClientDir: string);
  const
    csFixtureFiles: array[0..2] of string = ('tiny_qwen3_5_w32.safetensors',
      'tiny_qwen3_5_w32_config.json', 'tiny_bpe_split_qwen35_tokenizer.json');
    csSnapshotFiles: array[0..2] of string = ('model.safetensors', 'config.json',
      'tokenizer.json');
    csVisionFiles: array[0..3] of string = ('.safetensors', '_config.json',
      '_tokenizer.json', '_preprocessor_config.json');
    csVisionSnapshotFiles: array[0..3] of string = ('model.safetensors',
      'config.json', 'tokenizer.json', 'preprocessor_config.json');
    csReplacementCharacter = #$EF#$BF#$BD;
    csGetPath = '/api/coder';
    csTaskPath = '/api/coder/task';
    csStopPath = '/api/coder/stop';
    csNewPath = '/api/coder/new';
    csApprovalPath = '/api/coder/approval';
    csAnswerReply = '<final_answer>All done.</final_answer>';
  var
    Server: TGenerateTestServer;
    Catalogue: TWebUICheckpointCatalogue;
    Script: TCoderScriptBackend;
    Feature: TWebUICoderFeature;
    Snapshot: TJSONObject;        // the last GET /api/coder
    SnapshotText: string;         // as sent: the JSON scanner of fpc drops a NUL
    FixtureDir, TempRoot, WorkFolder, OldCacheDir, Text: string;
    FilePos: integer;
    OldSession, OldApprovalId: Int64;
    LocalServer: TWebUIHTTPServer;
    IsSeen: boolean;
    StartTick: QWord;

    procedure SaveTestPicture(const FileName: string);
    var
      Picture: TNNetVolume;
    begin
      Picture := TNNetVolume.Create(60, 30, 3, 100);
      try
        SaveImageFromVolumeIntoPNGFile(Picture, FileName, {pByteSamples=}true);
      finally
        Picture.Free;
      end;
    end;

    // The backend of the slot with the tiny vision checkpoint.
    procedure VisionChecks();
    var
      Backend: TWebUICoderBackend;
      Messages: TNCMessages;
      TextTokens: integer;
      IsRightOnDisk: boolean;
    begin
      Backend := TWebUICoderBackend.Create(Catalogue, Server.JobSystem,
        Server.Handler.EngineSettings);
      try
        Backend.SetTask('tiny-chat', 'x');
        IsRightOnDisk := not Backend.TakesPictures();
        Backend.SetTask('tiny-vision', 'x');
        IsRightOnDisk := IsRightOnDisk and Backend.TakesPictures();
        SetLength(Messages, 1);
        Messages[0] := NCMessage(nrUser, 'the cat');
        Backend.Generate(Messages, [], nil);
        TextTokens := Backend.InputTokens;
        SetLength(Messages[0].Pictures, 1);
        Messages[0].Pictures[0] := Default(TNCPicture);
        Messages[0].Pictures[0].PNG := FileBytes(WorkFolder + '/s.png');
        Messages[0].Pictures[0].Name := 's.png';
        Messages[0].Pictures[0].Width := 60;
        Messages[0].Pictures[0].Height := 30;
        Backend.Generate(Messages, [], nil);
        Check(IsRightOnDisk and Backend.TakesPictures() and (TextTokens > 0) and
          // More would be the sentence that a refused picture leaves.
          (Backend.InputTokens > TextTokens + 2) and
          (Backend.InputTokens < TextTokens + 10), Format('coder: the files tell' +
          ' whether a model takes pictures before it is loaded; the tiny vision' +
          ' model gets the picture (%d tokens, %d without it)',
          [Backend.InputTokens, TextTokens]));
      finally
        Backend.Free;
      end;
    end;

    // The settings of a request for a summary reach the engine.
    procedure ShortReplyChecks();
    var
      Backend: TWebUICoderBackend;
      Messages: TNCMessages;
      WholeReply, ShortReply: TNCReply;
      WholeTokens: integer;
    begin
      Backend := TWebUICoderBackend.Create(Catalogue, Server.JobSystem,
        Server.Handler.EngineSettings);
      try
        Backend.SetTask('tiny-chat', 'x');
        SetLength(Messages, 1);
        Messages[0] := NCMessage(nrUser, 'the cat');
        WholeReply := Backend.Generate(Messages, [], nil);
        WholeTokens := Backend.OutputTokens;
        Backend.MaxReplyTokens := 1;
        Backend.AvoidsReasoning := true;
        ShortReply := Backend.Generate(Messages, [], nil);
        Check((WholeTokens > 1) and (Backend.OutputTokens = 1) and
          (ShortReply.StopReason = nsrTokenLimit) and
          (Pos('<think>', WholeReply.Text) = 1) and
          (Pos('<think>', ShortReply.Text) = 0), Format('coder: a request can' +
          ' limit its reply and turn the reasoning off (%d tokens, %d without)',
          [Backend.OutputTokens, WholeTokens]));
      finally
        Backend.Free;
      end;
    end;

    procedure Look();
    begin
      FreeAndNil(Snapshot);
      SnapshotText := Server.Call('GET', csGetPath, '');
      Snapshot := ParseJSONObject(SnapshotText);
    end;

    function WaitForCoder(const State: string; TimeoutMs: integer = 10000): boolean;
    var
      WaitStart: QWord;
    begin
      WaitStart := GetTickCount64();
      repeat
        Look();
        if (Snapshot <> nil) and (Snapshot.Get('state', '') = State) then
          exit(true);
        Sleep(20);
      until GetTickCount64() - WaitStart > QWord(TimeoutMs);
      Result := false;
    end;

    // The newest event of Kind in Snapshot; an empty object when there is none.
    function LastEvent(const Kind: string): TJSONObject;
    var
      Events: TJSONArray;
      EventPos: integer;
    begin
      if Snapshot.Find('events') is TJSONArray then
      begin
        Events := Snapshot.Arrays['events'];
        for EventPos := Events.Count - 1 downto 0 do
          if Events.Objects[EventPos].Get('kind', '') = Kind then
            exit(Events.Objects[EventPos]);
      end;
      Snapshot.Delete('none');
      Result := TJSONObject.Create();
      Snapshot.Add('none', Result);
    end;

    function EventKinds(): string;
    var
      EventPos: integer;
    begin
      Result := '';
      for EventPos := 0 to Snapshot.Arrays['events'].Count - 1 do
        Result := Result + Snapshot.Arrays['events'].Objects[EventPos].Get(
          'kind', '') + ' ';
    end;

    // Starts a task that gets Replies; true once it is in State.
    function RunScript(const Replies: array of string; const State: string): boolean;
    var
      ReplyPos: integer;
    begin
      SetLength(Script.Replies, Length(Replies));
      for ReplyPos := 0 to High(Replies) do
        Script.Replies[ReplyPos] := Replies[ReplyPos];
      Server.Call('POST', csTaskPath, '{"model": "tiny-chat", "task": "Work"}');
      Result := (Server.Code = 200) and WaitForCoder(State);
    end;

    function PendingId(): Int64;
    begin
      Result := -1;
      if (Snapshot <> nil) and (Snapshot.Find('approval') is TJSONObject) then
        Result := Snapshot.Objects['approval'].Get('id', Int64(-1));
    end;

    // "200", or the refusal of the answer to request Id.
    function Answer(Id: Int64; const Approve: string): string;
    begin
      Result := Server.Refusal(csApprovalPath, Format('{"id": %d, "approve": %s}',
        [Id, Approve]));
    end;

    procedure StartServer(const Folder: string; Backend: TNCBackend;
      const ChatArgs: TStringArray);
    begin
      Server := TGenerateTestServer.Create(ClientDir, TempRoot + '/data',
        Catalogue, ChatArgs);
      Feature := TWebUICoderFeature.Create(Catalogue, Folder, Backend);
      Server.Handler.AddFeature(Feature);
      Server.Start('speech');
    end;

    {$IFDEF UNIX}
    // What a file request says about its target, and what it does when that changed.
    procedure TargetChecks();
    const
      csChangedText = 'the file changed while this waited for approval. Read it' +
        ' again, then save.';

      // Asks for 'new' in FileName; the four target fields, or the state on failure.
      function Propose(const Tag, FileName: string): string;
      var
        Approval: TJSONObject;
      begin
        if not RunScript(['<' + Tag + ' filename="' + FileName + '">new</' + Tag +
          '>', csAnswerReply], 'waiting_for_approval') then
          exit('no request');
        Approval := Snapshot.Objects['approval'];
        Result := Approval.Find('target_state').AsJSON + ' ' +
          Approval.Find('target_size').AsJSON + ' ' +
          Approval.Find('old_text').AsJSON + ' ' +
          Approval.Find('old_text_problem').AsJSON;
      end;

      // Answers the request; the result of the file event and its error.
      function Finish(const Approve: string): string;
      begin
        if (Answer(PendingId(), Approve) <> '200') or not WaitForCoder('idle') then
          exit('no end');
        Result := LastEvent('file').Get('result', '');
        if Result = 'failed' then
          Result := LastEvent('file').Get('error', '') + '|' +
            LastEvent('ended').Get('result', '');
      end;

      procedure CheckTarget(const Tag, FileName, Expected, Name: string);
      var
        Fields: string;
      begin
        Fields := Propose(Tag, FileName);
        Check((Fields = Expected) and (Finish('false') = 'not_approved'),
          'coder: a request for ' + Name + ' says so: ' + Copy(Fields, 1, 200));
      end;

    var
      Fields, OldText: string;
    begin
      CheckTarget('savetofile', 'none/new.txt', '"new" null null null',
        'a file in a folder that does not exist');
      SaveBytes(WorkFolder + '/old.txt', 'old');
      Fields := Propose('savetofile', 'old.txt');
      Check((Fields = '"exists" 3 "old" null') and
        (LastEvent('approval').Find('content') <> nil) and
        (LastEvent('approval').Find('old_text') = nil) and
        (LastEvent('approval').Find('target_state') = nil) and
        (Finish('true') = 'done') and (FileBytes(WorkFolder + '/old.txt') = 'new'),
        'coder: a save shows the old text, but not in the event log, and is' +
        ' written: ' + Fields);
      CheckTarget('appendtofile', 'old.txt', '"exists" 3 null null',
        'adding to a file');
      SaveBytes(WorkFolder + '/old.txt', '');
      CheckTarget('savetofile', 'old.txt', '"exists" 0 "" null', 'an empty file');
      OldText := StringOfChar('x', csMaxOldTextBytes);
      SaveBytes(WorkFolder + '/old.txt', OldText);
      CheckTarget('savetofile', 'old.txt', Format('"exists" %d "%s" null',
        [csMaxOldTextBytes, OldText]), 'the largest file it shows');
      SaveBytes(WorkFolder + '/old.txt', OldText + 'x');
      CheckTarget('savetofile', 'old.txt', Format('"exists" %d null "too_large"',
        [csMaxOldTextBytes + 1]), 'a file above that size');
      SaveBytes(WorkFolder + '/old.txt', #$EF#$BB#$BF'"\'#13#10#1#$C3#$A9);
      Propose('savetofile', 'old.txt');
      OldText := Snapshot.Objects['approval'].Get('old_text', '');
      Check((OldText = FileBytes(WorkFolder + '/old.txt')) and
        (Finish('false') = 'not_approved'), 'coder: the old text keeps its byte' +
        ' order mark, line ends, control characters and accents');
      SaveBytes(WorkFolder + '/old.txt', 'a'#$FF);
      CheckTarget('savetofile', 'old.txt', '"exists" 2 null "not_text"',
        'a file that is not UTF-8');
      SaveBytes(WorkFolder + '/old.txt', 'a'#0);
      CheckTarget('savetofile', 'old.txt', '"exists" 2 null "not_text"',
        'a file with a NUL byte');
      ForceDirectories(WorkFolder + '/folder');
      CheckTarget('savetofile', 'folder', '"unreadable" null null "unreadable"',
        'a folder');
      CheckTarget('savetofile', '/dev/zero', '"unreadable" null null "unreadable"',
        'a device');
      Check(FpMkfifo(WorkFolder + '/pipe', &600) = 0, 'coder: makes a pipe');
      CheckTarget('savetofile', 'pipe', '"unreadable" null null "unreadable"',
        'a pipe without a writer');
      CheckTarget('appendtofile', 'pipe', '"unreadable" null null null',
        'adding to a pipe');

      SaveBytes(WorkFolder + '/old.txt', 'old');
      fpSymlink('old.txt', PChar(WorkFolder + '/link'));
      Fields := Propose('savetofile', 'link');
      Check((Fields = '"exists" 3 "old" null') and
        (Snapshot.Objects['approval'].Get('write_target', '') =
        ExpandFileName(WorkFolder + '/old.txt')) and (Finish('true') = 'done') and
        (FileBytes(WorkFolder + '/old.txt') = 'new'),
        'coder: behind a symbolic link the request is about the file it leads to: ' +
        Fields);

      Propose('savetofile', 'old.txt');
      SaveBytes(WorkFolder + '/old.txt', 'two');
      Fields := Finish('true');
      Check((Fields = csChangedText + '|answered') and
        (FileBytes(WorkFolder + '/old.txt') = 'two'), 'coder: a file that changed' +
        ' is not replaced, and the turn goes on: ' + Fields);
      Propose('savetofile', 'old.txt');
      DeleteFile(WorkFolder + '/old.txt');
      Fields := Finish('true');
      Check((Fields = csChangedText + '|answered') and
        not FileExists(WorkFolder + '/old.txt'),
        'coder: a file that was deleted is not written: ' + Fields);
      Propose('savetofile', 'old.txt');
      SaveBytes(WorkFolder + '/old.txt', 'one');
      Fields := Finish('true');
      Check((Fields = csChangedText + '|answered') and
        (FileBytes(WorkFolder + '/old.txt') = 'one'),
        'coder: a file that appeared is not replaced: ' + Fields);

      Propose('appendtofile', 'old.txt');
      SaveBytes(WorkFolder + '/old.txt', 'one two ');
      Fields := Finish('true');
      Check((Fields = 'done') and
        (FileBytes(WorkFolder + '/old.txt') = 'one two new'),
        'coder: a file that grew is still added to: ' + Fields);
      Propose('appendtofile', 'old.txt');
      DeleteFile(WorkFolder + '/old.txt');
      Fields := Finish('true');
      Check((Fields = csChangedText + '|answered') and
        not FileExists(WorkFolder + '/old.txt'),
        'coder: a deleted file is not added to: ' + Fields);

      // The link leads to the same bytes: only the path tells.
      SaveBytes(WorkFolder + '/old.txt', 'old');
      SaveBytes(WorkFolder + '/other.txt', 'old');
      Propose('savetofile', 'old.txt');
      DeleteFile(WorkFolder + '/old.txt');
      fpSymlink('other.txt', PChar(WorkFolder + '/old.txt'));
      Fields := Finish('true');
      Check((Pos('the path leads to another place', Fields) = 1) and
        (FileBytes(WorkFolder + '/other.txt') = 'old'), 'coder: a symbolic link in' +
        ' the place of the file is not followed: ' + Fields);
    end;
    {$ENDIF}

  begin
    FixtureDir := ExpandFileName(IncludeTrailingPathDelimiter(ClientDir) +
      '../../tests/fixtures') + '/';
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-coder-%d', [GetProcessID()]);
    WorkFolder := TempRoot + '/work';
    ForceDirectories(WorkFolder);
    OldCacheDir := HubGetCacheDir;
    UseTestCacheDir(TempRoot);
    ForceDirectories(ExtractFileDir(HubLocalPath('test/tiny-chat', 'config.json')));
    for FilePos := 0 to High(csFixtureFiles) do
      CopyFixture(FixtureDir + csFixtureFiles[FilePos],
        HubLocalPath('test/tiny-chat', csSnapshotFiles[FilePos]));
    ForceDirectories(ExtractFileDir(HubLocalPath('test/tiny-vision', 'config.json')));
    for FilePos := 0 to High(csVisionFiles) do
      CopyFixture(FixtureDir + 'tiny_qwen3_5_vl' + csVisionFiles[FilePos],
        HubLocalPath('test/tiny-vision', csVisionSnapshotFiles[FilePos]));
    SaveTestPicture(WorkFolder + '/s.png');
    Snapshot := nil;
    Server := nil;
    Catalogue := TWebUICheckpointCatalogue.Create;
    try
      Catalogue.LoadFromJSONText('{"version": 1, "checkpoints": [' +
        '{"id": "tiny-chat", "name": "Tiny Chat", "task": "chat", "family":' +
        ' "chat-engine", "description": "d", "recommended": true, "size_bytes":' +
        ' 300000, "sources": [{"repo": "test/tiny-chat", "model_repo": true,' +
        ' "files": ["tokenizer.json"]}]},' +
        '{"id": "tiny-vision", "name": "Tiny Vision", "task": "chat", "family":' +
        ' "chat-engine", "description": "d", "recommended": false, "size_bytes":' +
        ' 300000, "sources": [{"repo": "test/tiny-vision", "model_repo": true,' +
        ' "files": ["tokenizer.json", "preprocessor_config.json"]}]},' +
        csNoChatEntries + ']}', 'coder-test.json');

      StartServer('', nil, nil);
      Text := Server.Call('GET', csGetPath, '');
      Check((Server.Code = 409) and (Pos('"coder_off"', Text) > 0) and
        (Pos('--coder FOLDER', Text) > 0) and
        (Server.Refusal(csTaskPath, '{"task": "x"}') = '409 coder_off') and
        (Answer(1, 'true') = '409 coder_off') and
        (Server.Refusal(csStopPath, '') = '409 coder_off') and
        (Server.Refusal(csNewPath, '') = '409 coder_off') and
        (Pos('"coder" : { "available" : false', Server.Call('GET', '/api/system',
        '')) > 0), 'coder: without --coder every route is 409 coder_off and' +
        ' names the flag; GET /api/system says it is not available: ' + Text);
      FreeAndNil(Server);

      Script := TCoderScriptBackend.Create();
      StartServer(WorkFolder, Script, nil);
      Look();
      Check((Server.Code = 200) and (Snapshot.Get('state', '') = 'idle') and
        (Snapshot.Get('folder', '') = WorkFolder) and (EventKinds() = ''),
        'coder: GET /api/coder is idle, names the folder and has no event');
      HttpCallWithHeaders('POST', Server.BaseURL + csTaskPath, '{"task": "x"}',
        ['Origin: http://other.example'], FilePos, Text);
      Check((FilePos = 403) and
        (Server.Refusal(csTaskPath, '{"task": " "}') = '400 task_empty') and
        (Server.Refusal(csTaskPath, '{"task": "x", "auto_approve": true}') =
        '400 unknown_field') and (Server.Refusal(csTaskPath,
        '{"model": "absent", "task": "x"}') = '404 ') and
        (Server.Refusal(csGetPath + '/stop', '{"folder": "/"}') =
        '400 unknown_field') and (Answer(1, '"yes"') = '400 approval_invalid') and
        (Answer(1, 'true') = '409 approval_stale'), 'coder: refused are another' +
        ' site''s page, an empty task, an unknown field or model, and an answer' +
        ' to nothing');
      LocalServer := CreateWebUIHTTPServer(Server.Handler, 'localhost', 8090);
      Check(LocalServer.Address = '127.0.0.1',
        'coder: --host localhost listens on 127.0.0.1 only');
      LocalServer.Free;

      {$IFDEF UNIX}
      // Approve a file and a command; the bytes \377 are not UTF-8.
      IsSeen := RunScript(['I look.<savetofile filename="a.txt">hello' +
        '</savetofile><runcode>cat a.txt; printf "\377"; exit 3</runcode>',
        csAnswerReply], 'waiting_for_approval');
      OldApprovalId := PendingId();
      Check(IsSeen and (OldApprovalId > Snapshot.Get('session', Int64(0))) and (LastEvent('approval').Get(
        'approval', Int64(-1)) = OldApprovalId) and (LastEvent('approval').Get('tag', '') =
        'savetofile') and (LastEvent('approval').Get('write_target', '') =
        ExpandFileName(WorkFolder + '/a.txt')) and
        not FileExists(WorkFolder + '/a.txt'),
        'coder: a file waits for approval with its resolved target');
      Check((Server.Refusal(csTaskPath, '{"task": "x"}') = '409 coder_busy') and
        (Server.Refusal(csNewPath, '') = '409 coder_busy') and
        (Answer(OldApprovalId + 1, 'true') = '409 approval_stale'), 'coder: a' +
        ' second task, a new conversation and a wrong approval id are 409');
      IsSeen := Answer(OldApprovalId, 'true') = '200';
      StartTick := GetTickCount64();
      repeat
        IsSeen := IsSeen and WaitForCoder('waiting_for_approval');
      until (PendingId() <> OldApprovalId) or
        (GetTickCount64() - StartTick > 10000);
      Check(IsSeen and (LastEvent('file').Get('result', '') = 'done') and
        (LastEvent('file').Get('file_size', 0) = 5) and
        (LastEvent('approval').Get('tag', '') = 'runcode') and
        (Answer(OldApprovalId, 'true') = '409 approval_stale'),
        'coder: the approved file is written; its approval id is stale then');
      IsSeen := (Answer(PendingId(), 'true') = '200') and WaitForCoder('idle');
      Check(IsSeen and (EventKinds() = 'task reply approval decision file commands' +
        ' approval decision output reply answer ended ') and
        (Pos('"text" : "hello' + csReplacementCharacter + '"',
        LastEvent('output').AsJSON) > 0) and
        (LastEvent('output').Get('exit_code', 0) = 3) and
        (LastEvent('answer').Get('text', '') = 'All done.') and
        (LastEvent('ended').Get('result', '') = 'answered') and
        (LastEvent('ended').Get('steps', 0) = 2), 'coder: approved commands run;' +
        ' the events are in order, bytes that are not UTF-8 become U+FFFD: ' +
        Snapshot.AsJSON);
      FreeAndNil(Snapshot);
      Snapshot := ParseJSONObject(Server.Call('GET', csGetPath + '?after=11', ''));
      Check(EventKinds() = 'ended ', 'coder: ?after=N gives the later events');

      IsSeen := RunScript(['<runcode>touch rejected</runcode>'],
        'waiting_for_approval') and (Answer(PendingId(), 'false') = '200') and
        WaitForCoder('idle');
      Check(IsSeen and (LastEvent('ended').Get('result', '') = 'not_approved') and
        not LastEvent('decision').Get('approved', true) and
        not FileExists(WorkFolder + '/rejected'),
        'coder: a rejected command does not run and ends the turn');

      IsSeen := RunScript(['<runcode>touch rejected</runcode>'],
        'waiting_for_approval') and (Server.Refusal(csStopPath, '{}') = '200') and
        WaitForCoder('idle');
      Check(IsSeen and (LastEvent('ended').Get('result', '') = 'stopped') and
        LastEvent('decision').Get('stopped', false) and
        not FileExists(WorkFolder + '/rejected'),
        'coder: Stop rejects the pending request and ends the turn');

      IsSeen := RunScript(['I finished.', 'I finished.', 'I finished.'], 'idle');
      Check(IsSeen and (LastEvent('ended').Get('result', '') = 'error') and
        (Pos('the same reply', LastEvent('ended').Get('error', '')) > 0),
        'coder: the same reply again and again ends the turn with the reason');

      IsSeen := RunScript(['<runcode>touch started; sleep 30</runcode>'],
        'waiting_for_approval') and (Answer(PendingId(), 'true') = '200');
      StartTick := GetTickCount64();
      while not FileExists(WorkFolder + '/started') and
        (GetTickCount64() - StartTick < 10000) do Sleep(20);
      StartTick := GetTickCount64();
      IsSeen := IsSeen and (Server.Refusal(csStopPath, '{}') = '200') and
        WaitForCoder('idle');
      Check(IsSeen and (GetTickCount64() - StartTick < 5000) and
        LastEvent('output').Get('stopped', false) and
        (LastEvent('ended').Get('result', '') = 'stopped'),
        'coder: Stop kills the running command');

      // Two pictures as ncshow leaves them; the second one without its source.
      Script.HasVision := true;
      IsSeen := RunScript(['<runcode>cd "$NEURALCODER_PICTURES" && mkdir 1 2 &&' +
        ' cp "$OLDPWD/s.png" 1/picture.png && cp 1/picture.png 2 &&' +
        ' printf "1920x1080\n<b>s.png" >1/source.txt</runcode>', csAnswerReply],
        'waiting_for_approval') and (Answer(PendingId(), 'true') = '200') and
        WaitForCoder('idle');
      Text := '';
      if LastEvent('output').Find('pictures') <> nil then
        Text := LastEvent('output').Find('pictures').AsJSON;
      Check(IsSeen and (Script.RequestPictures = 2) and (Text = '[{ "name" :' +
        ' "<b>s.png", "original_width" : 1920, "original_height" : 1080, "width"' +
        ' : 60, "height" : 30 }, { "name" : "picture", "original_width" : null,' +
        ' "original_height" : null, "width" : 60, "height" : 30 }]'),
        'coder: the output event names the pictures the model gets: ' + Text);
      IsSeen := Pos('- ncshow:', Script.SystemPrompt) > 0;
      if FileExists(OwnDirectory() + '/ncshow') then
        Check(IsSeen, 'coder: a model that takes pictures is told about ncshow')
      else Skip('coder: ncshow in the system prompt', 'ncshow is not built');

      Script.HasVision := false;
      IsSeen := RunScript(['<runcode>echo "[$NEURALCODER_PICTURES]"</runcode>',
        csAnswerReply], 'waiting_for_approval') and
        (Answer(PendingId(), 'true') = '200') and WaitForCoder('idle');
      Check(IsSeen and (Trim(LastEvent('output').Get('text', '')) = '[]') and
        (LastEvent('output').Arrays['pictures'].Count = 0) and
        (Pos('- ncshow:', Script.SystemPrompt) = 0),
        'coder: a model without pictures has no ncshow and no place for pictures');

      IsSeen := RunScript(['<runcode>echo "a'#0'"</runcode>',
        '<runcode>echo "'#$FF'"</runcode>', csAnswerReply], 'idle');
      Text := 'task reply commands output reply commands output reply answer ended ';
      Check(IsSeen and (Copy(EventKinds(), Length(EventKinds()) - Length(Text) + 1,
        MaxInt) = Text) and (LastEvent('output').Get('exit_code', 0) = 127) and
        (Pos('"text" : "echo \"a\u0000\""', SnapshotText) > 0), 'coder: commands' +
        ' with a NUL byte or a byte that is not UTF-8 are not asked for, and the' +
        ' page gets the NUL byte: ' + EventKinds());

      IsSeen := RunScript(['<savetofile filename="b.bin">a'#$FF'</savetofile>',
        '<appendtofile filename="b'#$FE'.txt">x</appendtofile>',
        '<savetofile filename="b.txt">'#$C3#$A9#0'</savetofile>', csAnswerReply],
        'waiting_for_approval');
      Text := 'task reply file reply file reply approval ';
      Check(IsSeen and (Copy(EventKinds(), Length(EventKinds()) - Length(Text) + 1,
        MaxInt) = Text) and (LastEvent('file').Get('result', '') = 'failed') and
        (Pos('the content holds a byte that is not UTF-8', SnapshotText) > 0) and
        (Pos('the path holds a byte that is not UTF-8',
        LastEvent('file').Get('error', '')) = 1) and
        not FileExists(WorkFolder + '/b.bin') and
        not FileExists(WorkFolder + '/b'#$FE'.txt'), 'coder: a file whose content' +
        ' or path has a byte that is not UTF-8 is not asked for and not written: ' +
        EventKinds());
      IsSeen := (Answer(PendingId(), 'true') = '200') and WaitForCoder('idle');
      Check(IsSeen and (LastEvent('file').Get('result', '') = 'done') and
        (LastEvent('file').Get('file_size', 0) = 3), 'coder: a file with a NUL' +
        ' byte is asked for and written');

      TargetChecks();

      IsSeen := RunScript([], 'idle');
      Check(IsSeen and (LastEvent('ended').Get('result', '') = 'error') and
        (LastEvent('ended').Get('error', '') = 'the script has no reply left'),
        'coder: an error of the model ends the turn with its text');

      OldSession := Snapshot.Get('session', Int64(0));
      IsSeen := Server.Refusal(csNewPath, '{}') = '200';
      Look();
      Check(IsSeen and (EventKinds() = '') and
        (Snapshot.Get('session', Int64(0)) <> OldSession),
        'coder: a new conversation has no events and another session id');

      Feature.Session.MaxEvents := 3;
      IsSeen := RunScript([csAnswerReply], 'idle');
      Check(IsSeen and (EventKinds() = 'dropped reply answer ended ') and
        (LastEvent('dropped').Get('count', 0) = 1), 'coder: past the limit the' +
        ' oldest events go and a "dropped" event says so: ' + EventKinds());

      IsSeen := RunScript(['<runcode>touch rejected</runcode>'],
        'waiting_for_approval');
      StartTick := GetTickCount64();
      FreeAndNil(Server);
      Check(IsSeen and (GetTickCount64() - StartTick < 5000) and
        not FileExists(WorkFolder + '/rejected'),
        'coder: the program ends while a request is pending');
      {$ELSE}
      Skip('coder: turns with prepared replies', 'the commands need a Unix shell');
      FreeAndNil(Server);
      {$ENDIF}

      // TWebUICoderBackend: the tiny model writes no tags, so it is stopped.
      StartServer(WorkFolder, nil, ['--ctx', '16384']);
      Text := Server.Call('POST', csTaskPath, '{"task": "Say hello"}');
      IsSeen := Server.Code = 200;
      StartTick := GetTickCount64();
      repeat
        Sleep(50);
        Look();
        // The first event may be only the "<think>" of the chat template.
        IsSeen := IsSeen and (Snapshot <> nil);
      until not IsSeen or (Snapshot.Get('state', '') = 'idle') or
        (Snapshot.Arrays['events'].Count > 2) or
        (GetTickCount64() - StartTick > 60000);
      Text := Text + EventKinds();
      Server.Call('POST', csStopPath, '');
      IsSeen := IsSeen and WaitForCoder('idle', 30000);
      // As sent: this model may write a reply event of NUL bytes only.
      Check(IsSeen and (Pos('reply ', EventKinds()) > 0) and
        (Pos('"text" : ""', SnapshotText) = 0) and
        (LastEvent('ended').Get('result', '') = 'stopped') and
        (Pos('"id" : "tiny-chat"', Server.Call('GET', '/api/system', '')) > 0),
        Format('coder: the model of the slot replies in a compute job and Stop' +
        ' ends it (%d ms): %s', [GetTickCount64() - StartTick, Text +
        LastEvent('ended').AsJSON]));
      FreeAndNil(Server);

      StartServer('', nil, ['--ctx', '1024', '--max-new-tokens', '3', '--format',
        'qwen3_5']); // its template opens the reasoning
      VisionChecks();
      ShortReplyChecks();
    finally
      Snapshot.Free;
      Server.Free;
      Catalogue.Free;
      HubSetCacheDir(OldCacheDir);
      RemoveFolderTree(TempRoot);
    end;
  end;

  // The names of the files in Folder whose name ends in Suffix ('' = all).
  function FilesIn(const Folder, Suffix: string): string;
  var
    Info: TSearchRec;
    Names: TStringList;
  begin
    Names := TStringList.Create;
    try
      Names.Sorted := true;
      if FindFirst(IncludeTrailingPathDelimiter(Folder) + '*', faAnyFile, Info) = 0 then
      try
        repeat
          if (Info.Attr and faDirectory) <> 0 then continue;
          if (Suffix = '') or (Copy(Info.Name, Length(Info.Name) - Length(Suffix) + 1,
            MaxInt) = Suffix) then Names.Add(Info.Name);
        until FindNext(Info) <> 0;
      finally
        FindClose(Info);
      end;
      Result := Names.CommaText;
    finally
      Names.Free;
    end;
  end;

  // Keep of the output store: the cap, the limit (1 of 3 here), the stored field.
  procedure KeptOutputChecks();
  const
    // UTF-8 bytes: the compiler would convert a typed non-ASCII literal.
    csAccentedText = 'Ol'#$C3#$A1', '#$E4#$B8#$96;
  var
    TempRoot, ImageDir, OldId, SecondId, ThirdId, NewId, SidecarName, Before,
      ErrorCode, ErrorText: string;
    Store, SecondStore: TWebUIOutputStore;
    Item: TJSONObject;
    Items: TJSONArray;
    Total, KeptByUserTotal, Status: integer;
    IsBlocked: boolean;

    function PublishImage(): string;
    var
      ItemSettings, ItemInfo: TJSONObject;
      Companions: TWebUIOutputCompanions;
    begin
      Sleep(3);
      Result := Store.AllocateId('image');
      WriteTextFile(Store.TempFileName('image', Result, 'png'), 'picture');
      WriteTextFile(Store.TempFileName('image', Result, 'input.png'), 'input');
      SetLength(Companions, 1);
      Companions[0].Name := 'input';
      Companions[0].Extension := 'input.png';
      ItemSettings := TJSONObject.Create(['prompt',
        csAccentedText + ' "x"' + #10 + 'end']);
      ItemInfo := TJSONObject.Create(['seconds', 2.25, 'seed',
        int64(1797212539566)]);
      try
        Store.Publish('image', Result, 'png', 'ck', 'Ck', ItemSettings,
          ItemInfo, Companions).Free;
      finally
        ItemSettings.Free;
        ItemInfo.Free;
      end;
    end;

    // "<status> <error.code>" of SetKeptByUser ("200 " when it succeeds).
    function Keep(const Kind, Id: string; IsKept: boolean): string;
    begin
      Store.SetKeptByUser(Kind, Id, IsKept, Item, Status, ErrorCode, ErrorText);
      FreeAndNil(Item);
      Result := IntToStr(Status) + ' ' + ErrorCode;
    end;

    function IsStored(const Id: string): boolean;
    begin
      Result := FileExists(ImageDir + Id + '.png') and
        FileExists(ImageDir + Id + '.input.png') and
        FileExists(ImageDir + Id + '.json');
    end;

  begin
    Item := nil;
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-keep-%d', [GetProcessID()]);
    Store := TWebUIOutputStore.Create(TempRoot + '/outputs', 3);
    try
      ImageDir := Store.KindDir('image');
      OldId := PublishImage();
      SidecarName := ImageDir + OldId + '.json';
      Before := FileBytes(SidecarName);
      Check(Store.SetKeptByUser('image', OldId, true, Item, Status, ErrorCode,
        ErrorText) and Item.Get('kept_by_user', false) and
        (Item.Get('url', '') = '/files/image/' + OldId + '.png') and
        (Item.Get('input_url', '') = '/files/image/' + OldId + '.input.png') and
        (Pos(csAccentedText + ' \"x\"\nend', FileBytes(SidecarName)) > 0) and
        (Item.Objects['info'].Get('seconds', 0.0) = 2.25) and
        (Item.Objects['info'].Get('seed', int64(0)) = 1797212539566),
        'keep: a sidecar without the field is marked; settings, info and' +
        ' companions stay: ' + ErrorText);
      FreeAndNil(Item);
      Check((Pos('"kept_by_user" : true', FileBytes(SidecarName)) > 0) and
        (Pos('url"', FileBytes(SidecarName)) = 0) and
        (FilesIn(ImageDir, '.tmp') = ''),
        'keep: the sidecar stores the field and no URL');
      SecondId := PublishImage();
      ThirdId := PublishImage();
      NewId := PublishImage();
      Items := Store.ListJSON('image', 0, 1, Total, KeptByUserTotal);
      Check((Total = 3) and (KeptByUserTotal = 1) and (Items.Count = 1) and
        IsStored(OldId) and not FileExists(ImageDir + SecondId + '.png') and
        IsStored(ThirdId) and IsStored(NewId),
        'keep: the cap deletes the oldest item not marked; the total stays 3');
      Items.Free;
      Check((Store.MaxKeptByUser() = 1) and
        (Keep('image', NewId, true) = '409 keep_limit') and
        (Keep('image', OldId, true) = '200 ') and
        (Keep('image', NewId, false) = '200 '),
        'keep: one more than the limit is refused; repeating a value is not');
      Check((Keep('image', '20990101-000000-000', true) = '404 unknown_output')
        and (Keep('image', '../image', true) = '404 unknown_output') and
        (Keep('video', OldId, true) = '404 unknown_output') and
        (Keep('synth_render', OldId, true) = '400 not_keepable'),
        'keep: unknown and unsafe ids are 404, a studio preview is 400');
      SecondId := Store.AllocateId('image');
      WriteTextFile(Store.TempFileName('image', SecondId, 'png'), 'unfinished');
      Check(Keep('image', SecondId, false) = '404 unknown_output',
        'keep: an output a job still writes is 404');
      Store.Discard('image', SecondId);
      SecondStore := TWebUIOutputStore.Create(TempRoot + '/outputs', 3);
      try
        Item := SecondStore.ItemJSON('image', OldId);
        Check((Item <> nil) and Item.Get('kept_by_user', false),
          'keep: a new store object reads the mark');
        FreeAndNil(Item);
      finally
        SecondStore.Free;
      end;
      // A folder in the place of the temporary file makes the write fail.
      IsBlocked := CreateDir(SidecarName + '.tmp');
      ErrorText := Keep('image', OldId, false);
      RemoveDir(SidecarName + '.tmp');
      Item := Store.ItemJSON('image', OldId);
      Check(IsBlocked and (ErrorText = '500 keep_not_saved') and (Item <> nil)
        and Item.Get('kept_by_user', false),
        'keep: a failed write leaves the old sidecar');
      FreeAndNil(Item);
      Check((Keep('image', OldId, false) = '200 ') and
        (FileBytes(SidecarName) = Before + LineEnding) and
        (Keep('image', NewId, true) = '200 '),
        'keep: turned off, the field is gone and the place is free');
      WriteTextFile(SidecarName, StringReplace(Before, '{',
        '{"kept_by_user": "yes",', []));
      Item := Store.ItemJSON('image', OldId);
      Check((Item <> nil) and (Item.Find('kept_by_user') = nil),
        'keep: a field that is not a boolean means not marked');
      FreeAndNil(Item);
      Check(Store.Delete('image', NewId) and
        not FileExists(ImageDir + NewId + '.png'),
        'keep: Delete removes a marked item');
      // A folder in the place of the output's MP3 cannot be deleted as a file.
      IsBlocked := CreateDir(ImageDir + OldId + '.mp3');
      Store.Delete('image', OldId, nil, Status, ErrorCode, ErrorText);
      Item := Store.ItemJSON('image', OldId);
      Check(IsBlocked and (Status = 500) and (ErrorCode = 'output_not_deleted') and
        (Pos(ExcludeTrailingPathDelimiter(ImageDir), ErrorText) > 0) and
        not Store.Delete('image', OldId) and (Item <> nil) and IsStored(OldId),
        'outputs: a file that cannot be deleted fails Delete and the item stays: ' + ErrorText);
      FreeAndNil(Item);
      RemoveDir(ImageDir + OldId + '.mp3');
      Check(Store.Delete('image', OldId) and not IsStored(OldId) and
        (Pos(OldId, FilesIn(ImageDir, '')) = 0),
        'outputs: Delete succeeds once every file can be deleted');
      Store.Delete('image', OldId, nil, Status, ErrorCode, ErrorText);
      Check((Status = 404) and (ErrorCode = 'unknown_output'),
        'outputs: deleting a deleted item is 404 unknown_output');
    finally
      Item.Free;
      Store.Free;
      RemoveFolderTree(TempRoot);
    end;
  end;

  procedure OutputStoreChecks();
  var
    TempRoot, IdA, IdB, IdC, IdD, IdE, IdF, SpeechDir, FutureId: string;
    Total, FuturePos: integer;
    Store, SecondStore: TWebUIOutputStore;
    Item, Settings, Info: TJSONObject;
    Items: TJSONArray;
    IsRefused: boolean;

    function PublishText(const Id, Text: string): TJSONObject;
    begin
      WriteTextFile(Store.TempFileName('speech', Id, 'wav'), Text);
      Result := Store.Publish('speech', Id, 'wav', 'ck', 'Ck Name', Settings, Info);
    end;

  begin
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-outputs-%d', [GetProcessID()]);
    Store := TWebUIOutputStore.Create(TempRoot + '/outputs', 3);
    Settings := TJSONObject.Create(['text', 'hello', 'speed', 1.5]);
    Info := TJSONObject.Create(['duration_seconds', 2.25]);
    try
      SpeechDir := Store.KindDir('speech');
      IdA := Store.AllocateId('speech');
      IdB := Store.AllocateId('speech');
      Check(IsWebUIOutputId(IdA) and IsWebUIOutputId(IdB) and (IdA <> IdB) and
        DirectoryExists(SpeechDir), 'outputs: AllocateId gives two different' +
        ' path-safe ids and creates the kind folder (' + IdA + ', ' + IdB + ')');
      IsRefused := false;
      try
        Store.AllocateId('video');
      except
        IsRefused := true;
      end;
      Check(IsRefused and not IsWebUIOutputKind('video') and
        IsWebUIOutputKind('image') and not IsWebUIOutputId('../x') and
        not IsWebUIOutputId('A1') and not IsWebUIOutputId(''),
        'outputs: unknown kinds and unsafe ids are refused');
      Check(Store.TempFileName('speech', IdA, 'wav') = SpeechDir + IdA + '.wav.tmp',
        'outputs: the temporary name is <id>.<ext>.tmp');
      Item := PublishText(IdA, 'first');
      Check((Item.Get('id', '') = IdA) and (Item.Get('kind', '') = 'speech') and
        (Item.Get('url', '') = '/files/speech/' + IdA + '.wav') and
        (Item.Get('file', '') = IdA + '.wav') and (Item.Get('bytes', 0) > 0) and
        (Item.Objects['checkpoint'].Get('name', '') = 'Ck Name') and
        (Item.Objects['settings'].Get('text', '') = 'hello') and
        (Item.Objects['info'].Get('duration_seconds', 0.0) = 2.25) and
        FileExists(SpeechDir + IdA + '.wav') and FileExists(SpeechDir + IdA + '.json') and
        (FilesIn(SpeechDir, '.tmp') = ''),
        'outputs: Publish renames the file, writes the sidecar and returns the item: ' +
        Item.AsJSON);
      Item.Free;
      Sleep(3);
      PublishText(IdB, 'second').Free;
      Sleep(3);
      IdC := Store.AllocateId('speech');
      PublishText(IdC, 'third').Free;
      Items := Store.ListJSON('speech', 0, 10, Total);
      Check((Items.Count = 3) and (Total = 3) and (Items.Objects[0].Get('id', '') = IdC) and
        (Items.Objects[1].Get('id', '') = IdB) and (Items.Objects[2].Get('id', '') = IdA),
        'outputs: the list is newest first');
      Items.Free;
      Items := Store.ListJSON('speech', 0, 2, Total);
      Check((Items.Count = 2) and (Total = 3), 'outputs: the list is bounded by its count');
      Items.Free;
      Items := Store.ListJSON('speech', 2, 2, Total);
      Check((Items.Count = 1) and (Items.Objects[0].Get('id', '') = IdA),
        'outputs: an offset pages through the list');
      Items.Free;
      Sleep(3);
      IdD := Store.AllocateId('speech');
      PublishText(IdD, 'fourth').Free;
      Items := Store.ListJSON('speech', 0, 10, Total);
      Check((Items.Count = 3) and (Items.Objects[0].Get('id', '') = IdD) and
        not FileExists(SpeechDir + IdA + '.wav') and
        not FileExists(SpeechDir + IdA + '.json'),
        'outputs: the cap (3 here) deletes the oldest item, file and sidecar');
      Items.Free;
      IdE := Store.AllocateId('speech');
      WriteTextFile(Store.TempFileName('speech', IdE, 'wav'), 'unfinished');
      Check(not Store.Delete('speech', IdE),
        'outputs: an id a job still writes cannot be deleted');
      Store.Discard('speech', IdE);
      Check(FilesIn(SpeechDir, '.tmp') = '', 'outputs: Discard removes the' +
        ' temporary file of an unpublished id');
      Item := Store.ItemJSON('speech', IdB);
      Check((Item <> nil) and (Item.Get('url', '') = '/files/speech/' + IdB + '.wav'),
        'outputs: ItemJSON finds one item');
      Item.Free;
      Check(Store.Delete('speech', IdB) and not FileExists(SpeechDir + IdB + '.wav')
        and not FileExists(SpeechDir + IdB + '.json') and
        not Store.Delete('speech', IdB) and (Store.ItemJSON('speech', IdB) = nil),
        'outputs: Delete removes file and sidecar; a second Delete finds nothing');
      Check(not Store.Delete('speech', '../outputs') and
        not Store.Delete('speech', IdC + '.wav') and not Store.Delete('video', IdC)
        and FileExists(SpeechDir + IdC + '.wav'),
        'outputs: Delete refuses unsafe ids and unknown kinds');
      WriteTextFile(SpeechDir + '20000101-000000-000.json', '{not json');
      WriteTextFile(SpeechDir + '20000101-000000-001.json',
        '{"id": "20000101-000000-001", "file": "../../etc/passwd"}');
      Items := Store.ListJSON('speech', 0, 10, Total);
      Check(Items.Count = 2, 'outputs: a broken sidecar or one naming another' +
        ' file is left out of the list');
      Items.Free;
      // A clock that stepped back: two items look newer than the new one.
      for FuturePos := 1 to 2 do
      begin
        FutureId := Format('29990101-000000-%.3d', [FuturePos]);
        WriteTextFile(SpeechDir + FutureId + '.wav', 'future');
        WriteTextFile(SpeechDir + FutureId + '.json', Format('{"id": "%s",' +
          ' "kind": "speech", "file": "%s.wav", "created_ms": %d}',
          [FutureId, FutureId, WebUIUnixMs() + 100000000]));
      end;
      IdF := Store.AllocateId('speech');
      Item := PublishText(IdF, 'after the clock stepped back');
      Item.Free;
      Items := Store.ListJSON('speech', 0, 10, Total);
      Check((Total = 3) and FileExists(SpeechDir + IdF + '.wav') and
        FileExists(SpeechDir + '29990101-000000-002.wav') and
        FileExists(SpeechDir + '29990101-000000-001.wav'),
        'outputs: the cap never deletes the item being published (clock' +
        ' stepped back): ' + FilesIn(SpeechDir, '.wav'));
      Items.Free;
      WriteTextFile(SpeechDir + 'x1.wav.tmp', 'left');
      WriteTextFile(SpeechDir + 'x1.json.tmp', 'left');
      WriteTextFile(Store.KindDir('image') + 'x2.png.tmp', 'left');
      // Media without a sidecar: the program stopped between the two renames.
      WriteTextFile(SpeechDir + '20261212-101010-100.wav', 'orphan');
      WriteTextFile(Store.KindDir('image') + '20261212-101010-101.png', 'orphan');
      SecondStore := TWebUIOutputStore.Create(TempRoot + '/outputs');
      try
        Check((SecondStore.RemoveStaleTempFiles() = 3) and
          (FilesIn(SpeechDir, '.tmp') = '') and
          FileExists(SpeechDir + IdF + '.wav'),
          'outputs: start-up removes the stale .tmp files and keeps the outputs');
        Check((SecondStore.RemoveOrphanFiles() = 2) and
          not FileExists(SpeechDir + '20261212-101010-100.wav') and
          (FilesIn(Store.KindDir('image'), '') = '') and
          FileExists(SpeechDir + IdF + '.wav') and FileExists(SpeechDir + IdF + '.json') and
          FileExists(SpeechDir + '20000101-000000-000.json'),
          'outputs: start-up then removes media files without a sidecar and' +
          ' keeps the published outputs');
      finally
        SecondStore.Free;
      end;
    finally
      Settings.Free;
      Info.Free;
      Store.Free;
      RemoveFolderTree(TempRoot);
    end;
  end;

  // A catalogue with one recommended entry per task: gen-music (family test,
  // on disk in the test cache), tiny-kokoro (the tiny Kokoro fixture) and absent ones.
  function OutputTestCatalogue(): TWebUICheckpointCatalogue;
  begin
    Result := TWebUICheckpointCatalogue.Create;
    Result.LoadFromJSONText('{"version": 1, "checkpoints": [' +
      '{"id": "absent-chat", "name": "Absent Chat", "task": "chat", "family":' +
      ' "chat-engine", "description": "d", "recommended": true, "size_bytes":' +
      ' 1000, "sources": [{"repo": "test/absent", "files": ["x.json"]}]},' +
      '{"id": "gen-music", "name": "Gen Music", "task": "music", "family":' +
      ' "musicgen", "description": "d", "recommended": true, "size_bytes": 1000,' +
      ' "sources": [{"repo": "test/gen", "files": ["config.json"]}]},' +
      '{"id": "absent-image", "name": "Absent Image", "task": "image",' +
      ' "family": "stable-diffusion", "description": "d", "recommended": true,' +
      ' "size_bytes": 1000, "sources": [{"repo": "test/absent", "files":' +
      ' ["config.json"]}], "sizes": [{"name": "Square", "width": 512,' +
      ' "height": 512}]},' +
      '{"id": "tiny-kokoro", "name": "Tiny Kokoro", "task": "speech", "family":' +
      ' "kokoro", "description": "d", "recommended": true, "size_bytes": 300000,' +
      ' "sources": [{"repo": "test/tiny-kokoro", "files": ["config.json",' +
      ' "kokoro-v1_0.pth"], "url_files": [' +
      '{"url": "https://example.invalid/us_gold.json", "file": "misaki/us_gold.json"},' +
      '{"url": "https://example.invalid/us_silver.json", "file": "misaki/us_silver.json"},' +
      '{"url": "https://example.invalid/gb_gold.json", "file": "misaki/gb_gold.json"},' +
      '{"url": "https://example.invalid/gb_silver.json", "file": "misaki/gb_silver.json"}]}],' +
      ' "voices": {"default": "af_heart", "ids": ["af_heart", "bf_emma",' +
      ' "am_adam"]}, "defaults": {"speed": 1.0}},' +
      '{"id": "absent-kokoro", "name": "Absent Kokoro", "task": "speech",' +
      ' "family": "kokoro", "description": "d", "recommended": false,' +
      ' "size_bytes": 1000, "sources": [{"repo": "test/absent-kokoro", "files":' +
      ' ["config.json"]}], "voices": {"default": "af_heart", "ids": ["af_heart"]}}' +
      ']}', 'outputs-test.json');
  end;

  procedure GenerateJobChecks();
  const
    csTinyKokoroFiles: array[0..6] of string = ('config.json',
      'kokoro-v1_0.pth', 'voices/af_heart.pt', 'misaki/us_gold.json',
      'misaki/us_silver.json', 'misaki/gb_gold.json', 'misaki/gb_silver.json');
  var
    FilePos: integer;
    TempRoot, OldCacheDir, KindDir: string;
    Catalogue: TWebUICheckpointCatalogue;
    Store: TWebUIOutputStore;
    JobSystem: TWebUIJobSystem;
    Job: TDummyGenerateJob;
    Snapshot, ResultObject: TJSONObject;
    Phases: string;
    Items: TJSONArray;
    StartTick: QWord;
    WasActive: boolean;

    function NewJob(StepCount: integer; StepDelayMs: integer): TDummyGenerateJob;
    begin
      Result := TDummyGenerateJob.Create('music', 'Music · test', Catalogue,
        JobSystem.CheckpointSlot, Store, Catalogue.FindById('gen-music'),
        TJSONObject.Create(['prompt', 'test']), 'wav', StepDelayMs);
      Result.StepCount := StepCount;
    end;

    function SnapshotOf(SnapJob: TWebUIJob): TJSONObject;
    begin
      FreeAndNil(Snapshot);
      Snapshot := JobSystem.Jobs.SnapshotJSON(SnapJob.Id);
      Result := Snapshot;
    end;

    function PublishedCount(): integer;
    var
      Total: integer;
    begin
      Items := Store.ListJSON('music', 0, 100, Total);
      Result := Items.Count;
      FreeAndNil(Items);
    end;

  begin
    Snapshot := nil;
    Items := nil;
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-generate-%d', [GetProcessID()]);
    OldCacheDir := HubGetCacheDir;
    UseTestCacheDir(TempRoot);
    WriteTextFile(HubLocalPath('test/gen', 'config.json'), '{}');
    // Stand-in files: the dummy loader reads none of them.
    for FilePos := 0 to High(csTinyKokoroFiles) do
      WriteTextFile(HubLocalPath('test/tiny-kokoro', csTinyKokoroFiles[FilePos]),
        'x');
    Catalogue := OutputTestCatalogue();
    Store := TWebUIOutputStore.Create(TempRoot + '/outputs');
    KindDir := Store.KindDir('music');
    JobSystem := TWebUIJobSystem.Create(50);
    try
      Job := NewJob(4, 0);
      JobSystem.SubmitHeld(Job);
      Check(Job.WaitUntilFinished(10000) and (Job.State = wjsDone),
        'generate: a dummy job loads, generates and ends done ' + Job.ErrorText());
      SnapshotOf(Job);
      ResultObject := Snapshot.Objects['result'];
      Phases := Snapshot.Arrays['phases'].AsJSON;
      Check((Phases = '["Loading Gen Music", "Reading dummy weights", "Loaded Gen Music"]')
        and (ResultObject.Get('stage', '') = 'generating') and
        (Snapshot.Get('step', 0) = 4) and (Snapshot.Get('step_count', 0) = 4) and
        (Snapshot.Get('fraction', 0.0) = 1.0) and Job.TempFileSeen and
        (ResultObject.Get('generating_started_ms', int64(0)) >=
        Snapshot.Get('started_ms', int64(0))) and
        (ResultObject.Get('generating_started_ms', int64(0)) > 0),
        'generate: phases "Loading", the loader''s, "Loaded"; steps 4 of 4;' +
        ' generating_started_ms is set; the generator wrote a .tmp name: ' + Phases);
      Check((ResultObject.Find('output') is TJSONObject) and
        (ResultObject.Objects['output'].Get('kind', '') = 'music') and
        (ResultObject.Objects['output'].Objects['settings'].Get('prompt', '') = 'test') and
        (ResultObject.Objects['output'].Objects['info'].Get('duration_seconds', 0.0) = 1.5) and
        (ResultObject.Objects['output'].Objects['checkpoint'].Get('id', '') = 'gen-music') and
        FileExists(KindDir + ResultObject.Objects['output'].Get('file', '')) and
        (FilesIn(KindDir, '.tmp') = '') and (PublishedCount() = 1),
        'generate: result.output is the published item (settings, info,' +
        ' checkpoint) and no .tmp file is left');
      Job.Release();

      Job := NewJob(2, 0);
      JobSystem.SubmitHeld(Job);
      Job.WaitUntilFinished(10000);
      SnapshotOf(Job);
      Check((Job.State = wjsDone) and (Snapshot.Arrays['phases'].Count = 0) and
        (PublishedCount() = 2),
        'generate: a second job of the loaded checkpoint adds no load phase');
      Job.Release();

      Job := NewJob(200, 50);
      JobSystem.SubmitHeld(Job);
      StartTick := GetTickCount64();
      while (SnapshotOf(Job).Get('step', 0) < 2) and
        (GetTickCount64() - StartTick < 10000) do Sleep(10);
      JobSystem.Jobs.RequestCancel(Job.Id, WasActive);
      Check(WasActive and Job.WaitUntilFinished(5000) and
        (Job.State = wjsCancelled) and (PublishedCount() = 2) and
        (FilesIn(KindDir, '.tmp') = ''),
        'generate: Stop during the steps ends the job cancelled with no' +
        ' published file and no .tmp file (' + FilesIn(KindDir, '') + ')');
      Job.Release();

      Job := NewJob(5, 0);
      Job.FailAtStep := 3;
      JobSystem.SubmitHeld(Job);
      Job.WaitUntilFinished(10000);
      Check((Job.State = wjsFailed) and (Job.ErrorText() = 'The output was not' +
        ' made (dummy step failure). Change the settings and try again.') and
        (PublishedCount() = 2) and (FilesIn(KindDir, '.tmp') = ''),
        'generate: a failing step ends failed with the plain sentence and no' +
        ' file: ' + Job.ErrorText());
      Job.Release();

      // A folder the job cannot write into.
      if CanDenyFileAccess('generate: an unwritable output folder fails with' +
        ' the write sentence') then
      begin
        SetFileMode(KindDir, &555);
        try
          Job := NewJob(2, 0);
          JobSystem.SubmitHeld(Job);
          Job.WaitUntilFinished(10000);
          Check((Job.State = wjsFailed) and (Job.ErrorText() =
            WebUIOutputWriteFailureText(KindDir)) and (PublishedCount() = 2),
            'generate: an unwritable output folder fails with the write' +
            ' sentence: ' + Job.ErrorText());
          Job.Release();
        finally
          SetFileMode(KindDir, &755);
        end;
      end;

      Job := TDummyGenerateJob.Create('speech', 'Speak · x', Catalogue,
        JobSystem.CheckpointSlot, Store, Catalogue.FindById('tiny-kokoro'),
        nil, 'wav', 0);
      Job.FailLoad := true;
      JobSystem.SubmitHeld(Job);
      Job.WaitUntilFinished(10000);
      SnapshotOf(Job);
      Check((Job.State = wjsFailed) and (Pos('could not be loaded (dummy)',
        Job.ErrorText()) > 0) and (Snapshot.Objects['result'].Get('stage', '') = 'loading')
        and (Pos('"Unloaded Gen Music"', Snapshot.Arrays['phases'].AsJSON) = 2),
        'generate: a failed load ends failed with the loader''s sentence after' +
        ' "Unloaded Gen Music": ' + Job.ErrorText());
      Job.Release();

      // Out of memory is never worded as a damaged download.
      Job := TDummyGenerateJob.Create('speech', 'Speak · x', Catalogue,
        JobSystem.CheckpointSlot, Store, Catalogue.FindById('tiny-kokoro'),
        nil, 'wav', 0);
      Job.IsLoadOutOfMemory := true;
      JobSystem.SubmitHeld(Job);
      Job.WaitUntilFinished(10000);
      Check((Job.State = wjsFailed) and (Job.ErrorText() = 'The server ran' +
        ' out of memory while loading ' + Catalogue.FindById('tiny-kokoro').Name +
        '. Choose smaller settings or a smaller model.'),
        'generate: running out of memory in the load gives the memory sentence: ' +
        Job.ErrorText());
      Job.Release();
      Job := NewJob(3, 0);
      Job.OutOfMemoryAtStep := 2;
      JobSystem.SubmitHeld(Job);
      Job.WaitUntilFinished(10000);
      Check((Job.State = wjsFailed) and (Job.ErrorText() = 'The server ran' +
        ' out of memory while making the output. Choose smaller settings or a' +
        ' smaller model.'),
        'generate: running out of memory while generating gives the memory' +
        ' sentence: ' + Job.ErrorText());
      Job.Release();
      Job := NewJob(3, 0);
      Job.ReadFailAtStep := 2;
      JobSystem.SubmitHeld(Job);
      Job.WaitUntilFinished(10000);
      Check((Job.State = wjsFailed) and (Pos('Gen Music could not be loaded' +
        ' (dummy read failure)', Job.ErrorText()) = 1),
        'generate: a failure while the job reads weights gives the load' +
        ' sentence: ' + Job.ErrorText());
      Job.Release();
    finally
      FreeAndNil(Snapshot);
      JobSystem.Free;
      Store.Free;
      Catalogue.Free;
      HubSetCacheDir(OldCacheDir);
      RemoveFolderTree(TempRoot);
    end;
  end;

  // JoinSeries on a store that keeps 5 clips, over clips of known samples.
  procedure SpeechSeriesChecks();
  var
    Store: TWebUIOutputStore;
    Feature: TWebUISpeechFeature;
    Ffmpeg: TWebUIFfmpeg;
    FfmpegFeature: TWebUIFfmpegFeature;
    TempRoot, SpeechDir, Outcomes, ErrorText, Pause, JoinedId, Mp3Name, Wav: string;
    PartIds: array[1..5] of string;
    Joined: TJSONObject;
    Status: integer;
    IsMade, IsMp3Made: boolean;

    // The samples of clip PartIndex, 16-bit, FrameCount frames.
    function PartSamples(PartIndex, FrameCount: integer): string;
    begin
      Result := StringOfChar(Chr(Ord('a') + PartIndex), 2 * FrameCount);
    end;

    // A stored clip of a series; returns its id.
    function PublishPart(const SeriesId: string; PartIndex, PartCount,
      SampleRate: integer; const Samples: string): string;
    var
      Wave: TFileStream;
      Settings, Info: TJSONObject;
    begin
      Result := Store.AllocateId('speech');
      Wave := TFileStream.Create(Store.TempFileName('speech', Result, 'wav'), fmCreate);
      WriteWav16Header(Wave, 1, SampleRate, Length(Samples) div 2);
      if Samples <> '' then Wave.WriteBuffer(Samples[1], Length(Samples));
      Wave.Free;
      Settings := TJSONObject.Create(['text', Format('Text %d.', [PartIndex]),
        'voice', 'bf_emma', 'speed', 1.25, 'series', TJSONObject.Create(['id',
        SeriesId, 'part', PartIndex, 'part_count', PartCount])]);
      Info := TJSONObject.Create(['part_count', PartIndex, 'voice_name', 'Emma',
        'truncated', PartIndex = 2, 'skipped_symbols', IntToStr(PartIndex),
        'unknown_word_count', PartIndex]);
      Store.Publish('speech', Result, 'wav', 'ck', 'Ck Name', Settings, Info).Free;
      Settings.Free;
      Info.Free;
    end;

    // "<status> <error.code>"; Joined and IsMade are set on 200.
    function Join(const SeriesId: string): string;
    var
      ErrorCode: string;
    begin
      FreeAndNil(Joined);
      Feature.JoinSeries(SeriesId, Joined, IsMade, Status, ErrorCode, ErrorText);
      Result := IntToStr(Status) + ' ' + ErrorCode;
    end;

  begin
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-series-%d', [GetProcessID()]);
    Store := TWebUIOutputStore.Create(TempRoot, 5);
    Feature := TWebUISpeechFeature.Create(nil, Store);
    Joined := nil;
    SpeechDir := Store.KindDir('speech');
    try
      Outcomes := Join('') + ', ' + Join('Up/../x') + ', ' + Join('series-none');
      Check(Outcomes = '400 series_invalid, 400 series_invalid, 404 series_unknown',
        'speech series: a bad or unknown series_id is refused: ' + Outcomes);

      // Five parts, stored out of order, fill the store; one is longer than the copy buffer.
      PartIds[4] := PublishPart('series-a', 4, 5, 24000, PartSamples(4, 40000));
      PartIds[1] := PublishPart('series-a', 1, 5, 24000, PartSamples(1, 100));
      PartIds[3] := PublishPart('series-a', 3, 5, 24000, '');
      PartIds[5] := PublishPart('series-a', 5, 5, 24000, PartSamples(5, 1));
      Outcomes := Join('series-a');
      Check((Outcomes = '409 series_incomplete') and (ErrorText = 'Clip 2 of 5 is' +
        ' not on the server. Speak the text again to get all clips.'),
        'speech series: a missing clip is named: ' + ErrorText);
      PartIds[2] := PublishPart('series-a', 2, 5, 24000, PartSamples(2, 200));
      Outcomes := Join('series-a');
      Pause := StringOfChar(#0, 2 * 7200);
      Check((Outcomes = '200 ') and IsMade and (Joined <> nil),
        'speech series: the clips of a full store are joined: ' + Outcomes + ' ' + ErrorText);
      if Joined = nil then exit;
      JoinedId := Joined.Get('id', '');
      Wav := ReadFileBytes(SpeechDir + Joined.Get('file', ''));
      Check(Copy(Wav, 45, MaxInt) = PartSamples(1, 100) + Pause +
        PartSamples(2, 200) + Pause + Pause + PartSamples(4, 40000) + Pause +
        PartSamples(5, 1), 'speech series: the file holds the samples of the' +
        ' clips in their order, with 300 ms of silence between two');
      Check((LEtoN(PLongWord(@Wav[41])^) = longword(Length(Wav) - 44)) and
        (LEtoN(PLongWord(@Wav[25])^) = 24000) and
        (FilesIn(SpeechDir, '.tmp') = ''),
        'speech series: the header gives the size and the rate; no .tmp file stays');
      Check((Joined.Objects['settings'].AsJSON = '{ "text" : "Text 1.\nText 2.' +
        '\nText 3.\nText 4.\nText 5.", "voice" : "bf_emma", "speed" :' +
        ' 1.2500000000000000E+000, "joined" : { "series_id" : "series-a",' +
        ' "part_count" : 5 } }') and
        (Joined.Objects['checkpoint'].Get('id', '') = 'ck') and
        (Joined.Objects['checkpoint'].Get('name', '') = 'Ck Name'),
        'speech series: settings and checkpoint of the joined clip: ' +
        Joined.Objects['settings'].AsJSON);
      Check((Abs(Joined.Objects['info'].Get('duration_seconds', 0.0) -
        (Length(Wav) - 44) / 48000) < 1E-9) and
        (Joined.Objects['info'].Get('sample_rate', 0) = 24000) and
        (Joined.Objects['info'].Get('part_count', 0) = 15) and
        (Joined.Objects['info'].Get('voice_name', '') = 'Emma') and
        Joined.Objects['info'].Get('truncated', false) and
        (Joined.Objects['info'].Get('skipped_symbols', '') = '12345') and
        (Joined.Objects['info'].Get('unknown_word_count', 0) = 15),
        'speech series: info of the joined clip: ' + Joined.Objects['info'].AsJSON);

      Ffmpeg := TWebUIFfmpeg.Create('', GetEnvironmentVariable('PATH'));
      FfmpegFeature := TWebUIFfmpegFeature.Create(Store, Ffmpeg, nil);
      try
        if Ffmpeg.HasMp3Encoder then
          Check(FfmpegFeature.MakeMp3('speech', JoinedId, Mp3Name, IsMp3Made,
            Status, Outcomes, ErrorText) and IsMp3Made,
            'speech series: the joined clip is saved as MP3 ' + ErrorText)
        else Skip('speech series: the joined clip is saved as MP3',
          Ffmpeg.Mp3UnavailableText);
      finally
        FfmpegFeature.Free;
        Ffmpeg.Free;
      end;

      // The cap deleted the oldest clip (part 4) when the joined one was stored.
      Store.Delete('speech', PartIds[2]);
      Outcomes := Join('series-a');
      Check((Outcomes = '200 ') and not IsMade and (Joined.Get('id', '') = JoinedId) and
        not FileExists(SpeechDir + PartIds[4] + '.wav'),
        'speech series: a repeat gives the same clip, also when parts are gone');
      Store.Delete('speech', JoinedId);
      Outcomes := Join('series-a');
      Check((Outcomes = '409 series_incomplete') and (Pos('Clips 2 and 4 of 5 are' +
        ' not on the server.', ErrorText) = 1),
        'speech series: two missing clips are named: ' + ErrorText);

      PublishPart('series-b', 1, 2, 24000, PartSamples(1, 10));
      PublishPart('series-b', 2, 3, 24000, PartSamples(2, 10));
      Outcomes := Join('series-b');
      PublishPart('series-c', 1, 2, 24000, PartSamples(1, 10));
      PublishPart('series-c', 2, 2, 16000, PartSamples(2, 10));
      Outcomes := Outcomes + ', ' + Join('series-c');
      // The newest clip of a part counts.
      PublishPart('series-c', 2, 2, 24000, PartSamples(3, 10));
      Outcomes := Outcomes + ', ' + Join('series-c');
      Check((Outcomes = '409 series_mismatch, 409 series_mismatch, 200 ') and
        (Joined <> nil) and (Copy(ReadFileBytes(SpeechDir + Joined.Get('file', '')),
        45, MaxInt) = PartSamples(1, 10) + Pause + PartSamples(3, 10)),
        'speech series: other part counts and sample rates do not fit; the' +
        ' newest clip of a part counts: ' + Outcomes);

      PublishPart('series-d', 1, 2, 24000, PartSamples(1, 10));
      PartIds[2] := PublishPart('series-d', 2, 2, 24000, PartSamples(2, 10));
      WriteTextFile(SpeechDir + PartIds[2] + '.wav', 'no sound');
      Outcomes := Join('series-d');
      Check((Outcomes = '500 join_failed') and (FilesIn(SpeechDir, '.tmp') = '') and
        (Pos('Wav16', ErrorText) = 0),
        'speech series: a damaged clip fails the join with a plain sentence: ' + ErrorText);
    finally
      Joined.Free;
      Feature.Free;
      Store.Free;
      RemoveFolderTree(TempRoot);
    end;
  end;

  procedure SpeechChecks(const ClientDir: string);
  const
    csKokoroFiles: array[0..6, 0..1] of string = (
      ('tiny_kokoro82m/config.json', 'config.json'),
      ('tiny_kokoro82m/kokoro-v1_0.pth', 'kokoro-v1_0.pth'),
      ('tiny_kokoro82m/voices/af_heart.pt', 'voices/af_heart.pt'),
      ('tiny_kokoro82m/voices/af_heart.pt', 'voices/bf_emma.pt'),
      ('g2p_english/us_gold.json', 'misaki/us_gold.json'),
      ('g2p_english/us_silver.json', 'misaki/us_silver.json'),
      ('g2p_english/gb_gold.json', 'misaki/gb_gold.json'));
  var
    Catalogue: TWebUICheckpointCatalogue;
    Server: TGenerateTestServer;
    FixtureDir, TempRoot, OldCacheDir, Body,
      FirstId, SecondId, SpeechDir, Url, ErrorCodes: string;
    FilePos, JobId: integer;
    Output, Joined: TJSONObject;
    Feature: TWebUISpeechFeature;
    Status: integer;
    ErrorCode, ErrorText: string;
    Voices: TJSONArray;
    StartTick: QWord;
    IsFixturePresent, IsDone, AreAnswersRight: boolean;
    HighestRunningStep, RunningStepCount: integer;
    WavBytes: int64;

  begin
    FixtureDir := ExpandFileName(IncludeTrailingPathDelimiter(ClientDir) +
      '../../tests/fixtures') + '/';
    IsFixturePresent := true;
    for FilePos := 0 to High(csKokoroFiles) do
      IsFixturePresent := IsFixturePresent and
        FileExists(FixtureDir + csKokoroFiles[FilePos, 0]);
    Check(IsFixturePresent, 'speech: the tiny Kokoro fixture and the G2P subsets are in ' +
      FixtureDir);
    if not IsFixturePresent then exit;
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-speech-%d', [GetProcessID()]);
    OldCacheDir := HubGetCacheDir;
    UseTestCacheDir(TempRoot);
    WriteTextFile(HubLocalPath('test/gen', 'config.json'), '{}');
    for FilePos := 0 to High(csKokoroFiles) do
    begin
      ForceDirectories(ExtractFileDir(HubLocalPath('test/tiny-kokoro',
        csKokoroFiles[FilePos, 1])));
      CopyFixture(FixtureDir + csKokoroFiles[FilePos, 0],
        HubLocalPath('test/tiny-kokoro', csKokoroFiles[FilePos, 1]));
    end;
    CopyFixture(FixtureDir + 'g2p_english/gb_silver.json',
      HubLocalPath('test/tiny-kokoro', 'misaki/gb_silver.json'));
    Catalogue := OutputTestCatalogue();
    Voices := SpeechVoicesJSON(Catalogue.FindById('tiny-kokoro'));
    Check(Voices.AsJSON = '[{ "id" : "af_heart", "name" : "Heart", "accent" :' +
      ' "American", "gender" : "female", "on_disk" : true }, { "id" : "bf_emma",' +
      ' "name" : "Emma", "accent" : "British", "gender" : "female", "on_disk" :' +
      ' true }, { "id" : "am_adam", "name" : "Adam", "accent" : "American",' +
      ' "gender" : "male", "on_disk" : false }]',
      'speech: the voices of a temp catalogue entry, with names and what is on disk: ' +
      Voices.AsJSON);
    Voices.Free;
    Server := TGenerateTestServer.Create(ClientDir, TempRoot + '/data', Catalogue);
    try
      Feature := TWebUISpeechFeature.Create(Catalogue, Server.Store);
      Server.Handler.AddFeature(Feature);
      SpeechDir := Server.Store.KindDir('speech');
      Body := Server.Start('speech');
      Check((Server.Code = 200) and (Pos('"outputs" : []', Body) > 0),
        'speech: GET /api/outputs/speech answers an empty list: ' + Body);
      Body := Server.Call('GET', '/api/checkpoints/tiny-kokoro', '');
      Check((Pos('"name" : "Emma", "accent" : "British", "gender" : "female",' +
        ' "on_disk" : true', Body) > 0) and
        (Pos('"limits" : { "max_text_chars" : 2000, "speed_min" : ', Body) > 0),
        'speech: GET /api/checkpoints/<id> lists the voices and limits of the entry');

      ErrorCodes := Server.Refusal('/api/speech', '{}') + ', ' + Server.Refusal('/api/speech', '{"text": "  \n "}') + ', ' +
        Server.Refusal('/api/speech', '{"text": "' + StringOfChar('a', csWebUISpeechMaxTextChars + 1) +
        '"}') + ', ' + Server.Refusal('/api/speech', '{"text": "Hi.", "voice": "xx_none"}') + ', ' +
        Server.Refusal('/api/speech', '{"text": "Hi.", "voice": "am_adam"}') + ', ' +
        Server.Refusal('/api/speech', '{"text": "Hi.", "speed": 3}') + ', ' +
        Server.Refusal('/api/speech', '{"text": "Hi.", "speed": "fast"}') + ', ' +
        Server.Refusal('/api/speech', '{"text": "Hi.", "model": "nope"}') + ', ' +
        Server.Refusal('/api/speech', '{"text": "Hi.", "model": "gen-music"}') + ', ' +
        Server.Refusal('/api/speech', '{"text": "Hi.", "model": "absent-kokoro"}') + ', ' +
        Server.Refusal('/api/speech', '{"text": 5}');
      Check(ErrorCodes = '400 text_empty, 400 text_empty, 400 text_too_long,' +
        ' 400 voice_unknown, 409 voice_not_downloaded, 400 speed_out_of_range,' +
        ' 400 speed_out_of_range, 404 unknown_model, 400 wrong_model,' +
        ' 409 model_not_downloaded, 400 text_empty',
        'speech: POST /api/speech refuses bad requests on the HTTP thread: ' +
        ErrorCodes);
      Body := Server.Call('POST', '/api/speech', '{"text": "' + StringOfChar('a', csWebUISpeechMaxTextChars + 1) + '"}');
      Check(Pos('The text has 2001 characters; this voice model reads at most 2000' +
        ' in one go. Shorten the text and press Speak again.', Body) > 0,
        'speech: the too-long sentence names the limit and the next step');
      ErrorCodes := '';
      for Body in TStringArray.Create('5', '{}', '{"id": "A", "part": 1, "part_count": 2}',
        '{"id": "s-1", "part": 1, "part_count": 1}', '{"id": "s-1", "part": 1, "part_count": 11}',
        '{"id": "s-1", "part": 0, "part_count": 2}', '{"id": "s-1", "part": 3, "part_count": 2}',
        '{"id": "s-1", "part": "1", "part_count": 2}') do
        if Server.Refusal('/api/speech', '{"text": "Hi.", "series": ' + Body + '}') <>
          '400 series_invalid' then ErrorCodes := ErrorCodes + Body;
      Check((ErrorCodes = '') and (Server.Refusal('/api/speech/join', '{}') =
        '400 series_invalid') and (Server.Refusal('/api/speech/join',
        '{"series_id": 5}') = '400 series_invalid') and
        (Server.Refusal('/api/speech/join', '{"series_id": "s-1"}') = '404 series_unknown'),
        'speech: a bad "series" and a bad or unknown "series_id" are refused ' + ErrorCodes);
      Check(Server.JobSystem.Jobs.Count() = 0, 'speech: no refused request made a job');

      JobId := Server.Submit('/api/speech', '{"text": "The quick brown fox.", "voice": "af_heart",' +
        ' "speed": 1.0, "model": "tiny-kokoro"}');
      Check((JobId > 0) and (Server.Reply.Objects['job'].Get('kind', '') = 'speech') and
        (Pos('Speak ', Server.Reply.Objects['job'].Get('title', '')) = 1) and
        (Pos('The quick brown fox.', Server.Reply.Objects['job'].Get('title', '')) > 0),
        'speech: POST /api/speech returns the speech job titled after the text');
      IsDone := Server.WaitJob(JobId, 'done', 120000);
      Body := '';
      if Server.JobObject <> nil then Body := Server.JobObject.Get('error', '');
      Check(IsDone, 'speech: the tiny Kokoro fixture speaks the text (job' +
        ' done) ' + Body);
      Output := Server.OutputOfJob();
      Body := '';
      if Server.JobObject <> nil then Body := Server.JobObject.Arrays['phases'].AsJSON;
      Check((Output <> nil) and (Pos('"Loading Tiny Kokoro", "Reading the voice' +
        ' model", "Running on CPU", "Reading the pronunciation dictionaries",' +
        ' "Loaded Tiny Kokoro"',
        Server.JobObject.Arrays['phases'].AsJSON) > 0) and
        (Output.Objects['settings'].Get('voice', '') = 'af_heart') and
        (Output.Objects['info'].Get('voice_name', '') = 'Heart') and
        (Output.Objects['info'].Get('duration_seconds', 0.0) > 0) and
        (Output.Objects['info'].Find('truncated') is TJSONBoolean) and
        (Output.Objects['info'].Find('skipped_symbols') is TJSONString) and
        (Output.Objects['info'].Find('unknown_word_count') is TJSONIntegerNumber),
        'speech: phases, settings and info (with the G2P outcomes) of the' +
        ' first clip: ' + Body);
      if Output <> nil then
      begin
        FirstId := Output.Get('id', '');
        Url := Output.Get('url', '');
        Body := Server.Call('GET', Url, '');
        WavBytes := Length(Body);
        Check((Server.Code = 200) and (Copy(Body, 1, 4) = 'RIFF') and
          (Copy(Body, 9, 4) = 'WAVE') and (Pos('audio/wav', Server.Headers) > 0) and
          (Abs((WavBytes - 44) / 2 / 24000 -
          Output.Objects['info'].Get('duration_seconds', 0.0)) < 0.001),
          Format('speech: GET %s serves the WAV (%d bytes) and its duration' +
          ' matches the samples', [Url, WavBytes]));
      end;

      JobId := Server.Submit('/api/speech', '{"text": "The quick brown fox jumps over the lazy' +
        ' dog. The sunflowerfield.", "voice": "bf_emma", "speed": 1.5}');
      IsDone := Server.WaitJob(JobId, 'done', 120000);
      Check(IsDone and (Server.OutputOfJob() <> nil) and
        (Server.JobObject.Arrays['phases'].Count = 0) and
        (Server.JobObject.Get('step_count', 0) >= 2) and
        (Server.JobObject.Get('step', 0) = Server.JobObject.Get('step_count', 0)) and
        (Server.OutputOfJob().Objects['info'].Get('voice_name', '') = 'Emma') and
        (Server.OutputOfJob().Objects['info'].Get('part_count', 0) =
        Server.JobObject.Get('step_count', 0)),
        'speech: a longer text in another voice reports its parts as steps' +
        ' (step = step_count >= 2) with no load phase');
      if Server.OutputOfJob() <> nil then SecondId := Server.OutputOfJob().Get('id', '');

      Body := Server.Call('GET', '/api/outputs/speech', '');
      FreeAndNil(Server.Reply);
      Server.Reply := ParseJSONObject(Body);
      Check((Server.Code = 200) and (Server.Reply <> nil) and (Server.Reply.Arrays['outputs'].Count = 2)
        and (Server.Reply.Arrays['outputs'].Objects[0].Get('id', '') = SecondId) and
        (Server.Reply.Arrays['outputs'].Objects[1].Get('id', '') = FirstId) and
        (Server.Reply.Get('max_kept', 0) = csWebUIMaxOutputsPerKind),
        'speech: GET /api/outputs/speech lists both clips, newest first');
      Body := Server.Call('GET', '/api/outputs/speech?limit=1&offset=1',
        '');
      AreAnswersRight := (Server.Code = 200) and (Pos('"total" : 2', Body) > 0) and
        (Pos(FirstId, Body) > 0) and (Pos(SecondId, Body) = 0);
      Server.Call('GET', '/api/outputs/speech?limit=0', '');
      AreAnswersRight := AreAnswersRight and (Server.Code = 400);
      Server.Call('GET', '/api/outputs/speech?offset=-1', '');
      AreAnswersRight := AreAnswersRight and (Server.Code = 400);
      Server.Call('GET', '/api/outputs/video', '');
      AreAnswersRight := AreAnswersRight and (Server.Code = 404);
      Server.Call('GET', '/api/outputs/speech/' + FirstId, '');
      AreAnswersRight := AreAnswersRight and (Server.Code = 200);
      Check(AreAnswersRight, 'speech: ?limit=1&offset=1 gives the older clip' +
        ' and the total, limit=0 and offset=-1 are 400, an unknown kind is 404,' +
        ' /api/outputs/speech/<id> gives one');

      Server.Handler.Options.TestStepDelayMs := 400;
      JobId := Server.Submit('/api/speech', '{"text": "The quick brown fox jumps over the lazy' +
        ' dog. The sunflowerfield. The quick brown fox."}');
      HighestRunningStep := 0;
      RunningStepCount := 0;
      StartTick := GetTickCount64();
      repeat
        Server.WaitJob(JobId, 'running', 5000);
        if Server.JobObject <> nil then
        begin
          HighestRunningStep := Max(HighestRunningStep, Server.JobObject.Get('step', 0));
          RunningStepCount := Server.JobObject.Get('step_count', 0);
        end;
        if HighestRunningStep >= 1 then break;
        Sleep(20);
      until GetTickCount64() - StartTick > 60000;
      Server.Call('POST', '/api/jobs/' + IntToStr(JobId) + '/cancel', '');
      AreAnswersRight := Server.Code = 200;
      // Every snapshot until the end: the job must not reach its last part.
      StartTick := GetTickCount64();
      repeat
        IsDone := Server.WaitJob(JobId, 'cancelled', 50);
        if (Server.JobObject <> nil) and (Server.JobObject.Get('state', '') = 'running') then
          HighestRunningStep := Max(HighestRunningStep, Server.JobObject.Get('step', 0));
      until IsDone or (GetTickCount64() - StartTick > 10000);
      Check(AreAnswersRight and IsDone and (RunningStepCount >= 3) and
        (HighestRunningStep < RunningStepCount) and
        (Server.OutputOfJob() = nil) and (FilesIn(SpeechDir, '.tmp') = '') and
        (FilesIn(SpeechDir, '.wav') = FirstId + '.wav,' + SecondId + '.wav'),
        Format('speech: Stop between parts ends the job cancelled at part %d' +
        ' of %d; no clip and no .tmp file stay (%s)', [HighestRunningStep,
        RunningStepCount, FilesIn(SpeechDir, '')]));
      Server.Handler.Options.TestStepDelayMs := 0;

      JobId := Server.Submit('/api/speech', '{"text": "#", "model": null,' +
        ' "voice": null, "speed": null}');
      IsDone := Server.WaitJob(JobId, 'failed', 60000);
      Check(IsDone and (Server.JobObject.Get('error', '') = 'The text has no words' +
        ' that can be spoken. Type words in English, then press Speak again.') and
        (FilesIn(SpeechDir, '.wav') = FirstId + '.wav,' + SecondId + '.wav'),
        'speech: a text without words (EKokoroNoWords) fails with its own' +
        ' sentence and no clip (null model, voice and speed mean the defaults)');

      Body := Server.Call('DELETE', '/api/outputs/speech/' + FirstId, '');
      AreAnswersRight := (Server.Code = 200) and (Pos('"deleted" : true', Body) > 0);
      Server.Call('GET', Url, '');
      AreAnswersRight := AreAnswersRight and (Server.Code = 404);
      Server.Call('DELETE', '/api/outputs/speech/' + FirstId, '');
      AreAnswersRight := AreAnswersRight and (Server.Code = 404);
      Server.Call('DELETE', '/api/outputs/speech/..%2F..%2Fx', '');
      AreAnswersRight := AreAnswersRight and (Server.Code = 404);
      Server.Call('DELETE', '/api/outputs/video/' + SecondId, '');
      AreAnswersRight := AreAnswersRight and (Server.Code = 404) and
        FileExists(SpeechDir + SecondId + '.wav');
      Check(AreAnswersRight, 'speech: DELETE removes the clip (its URL is then 404), a' +
        ' second DELETE, an unsafe id and an unknown kind are 404');

      JobId := Server.Submit('/api/speech', '{"text": "The quick brown fox.", "series":' +
        ' {"id": "s-1", "part": 1, "part_count": 2}}');
      IsDone := Server.WaitJob(JobId, 'done', 120000) and (Server.OutputOfJob() <> nil) and
        (Server.OutputOfJob().Objects['settings'].Objects['series'].AsJSON =
        '{ "id" : "s-1", "part" : 1, "part_count" : 2 }');
      JobId := Server.Submit('/api/speech', '{"text": "The lazy dog.", "series":' +
        ' {"id": "s-1", "part": 2, "part_count": 2}}');
      IsDone := IsDone and Server.WaitJob(JobId, 'done', 120000);
      Body := Server.Call('POST', '/api/speech/join', '{"series_id": "s-1"}');
      FreeAndNil(Server.Reply);
      Server.Reply := ParseJSONObject(Body);
      Check(IsDone and (Server.Code = 200) and (Server.Reply <> nil) and
        Server.Reply.Get('made', false) and (Server.Reply.Get('now_ms', int64(0)) > 0) and
        (Server.Reply.Objects['output'].Objects['settings'].Get('text', '') =
        'The quick brown fox.'#10'The lazy dog.'),
        'speech: "series" is stored with the clip and POST /api/speech/join joins the clips: ' +
        Body);
      Server.Handler.RequestStop();
      Feature.JoinSeries('s-2', Joined, AreAnswersRight, Status, ErrorCode, ErrorText);
      Check((Joined = nil) and (Status = 503) and (ErrorCode = 'stopping'),
        'speech: a join while the program stops is 503 stopping');
    finally
      Server.Free;
      Catalogue.Free;
      HubSetCacheDir(OldCacheDir);
      RemoveFolderTree(TempRoot);
    end;
  end;

  procedure SynthChecks(const ClientDir: string);
  const
    csTinyScore = '{"key": "A minor", "tempo": 120, "bars": 1, "progression":' +
      ' "i", "tracks": {"kick": {"instrument": "kick", "steps": "x... x..."},' +
      ' "bass": {"instrument": "sub", "steps": "1 . . . 5 . . ."}}}';
  var
    Catalogue: TWebUICheckpointCatalogue;
    Server: TGenerateTestServer;
    TempRoot, Body, ErrorCodes, Wav: string;
    Answer, Output, Info: TJSONObject;
    JobId: integer;
    IsDone: boolean;
  begin
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-synth-%d', [GetProcessID()]);
    Catalogue := TWebUICheckpointCatalogue.Create;
    Server := TGenerateTestServer.Create(ClientDir, TempRoot + '/data', Catalogue);
    try
      Server.Handler.AddFeature(TWebUISynthFeature.Create(Server.Store));
      Body := Server.Start('synth');
      Check((Server.Code = 200) and (Pos('"outputs" : []', Body) > 0),
        'synth: GET /api/outputs/synth answers an empty list');
      Answer := ParseJSONObject(Server.Call('GET', '/api/synth/catalogue', ''));
      Check((Server.Code = 200) and (Answer <> nil) and
        (Answer.Arrays['instruments'].Count = 44) and
        (Answer.Arrays['sounds'].Count = 41) and
        (Answer.Arrays['effects'].Count > 0) and
        (Answer.Arrays['templates'].Count > 0),
        'synth: GET /api/synth/catalogue lists 44 instruments, 41 sounds, the' +
        ' effects and the templates of examples/Synth/templates');
      Answer.Free;
      Answer := ParseJSONObject(Server.Call('GET', '/api/synth/templates/calm', ''));
      Check((Server.Code = 200) and (Answer <> nil) and
        (Pos('"title"', Answer.Get('text', '')) > 0),
        'synth: GET /api/synth/templates/calm gives the template''s text');
      Answer.Free;
      Server.Call('GET', '/api/synth/templates/..%2Fcalm', '');
      Check(Server.Code = 404, 'synth: a template name outside the list is' +
        ' not found');
      ErrorCodes := Server.Refusal('/api/synth', '{}') + ', ' +
        Server.Refusal('/api/synth', '{"sound": "wosh"}') + ', ' +
        Server.Refusal('/api/synth', '{"sound": "chime", "duration": 99}') +
        ', ' + Server.Refusal('/api/synth', '{"score": "' +
        StringReplace(csTinyScore, '"', '\"', [rfReplaceAll]) +
        '", "bars": "9"}');
      Check(ErrorCodes = '400 score_missing, 400 sound_unknown, 400' +
        ' duration_out_of_range, 400 score_problems', 'synth: refuses a' +
        ' request with nothing to render, an unknown sound, a duration out' +
        ' of range and bars outside the score: ' + ErrorCodes);
      ErrorCodes := Server.Refusal('/api/synth', '{"score": 5}') + ', ' +
        Server.Refusal('/api/synth', '{"score": "{}", "sound": "chime"}') +
        ', ' + Server.Refusal('/api/synth', '{"sound": "chime", "bars": "1"}') +
        ', ' + Server.Refusal('/api/synth', '{"score": ' + csTinyScore +
        ', "bars": 1.5}') + ', ' + Server.Refusal('/api/synth', '{"score": ' +
        csTinyScore + ', "bars": 1e300}') + ', ' + Server.Refusal('/api/synth',
        '{"score": ' + csTinyScore + ', "bars": "9"}') + ', ' +
        Server.Refusal('/api/synth', '{"sound": "chime", "seed": "abc"}') +
        ', ' + Server.Refusal('/api/synth', '{"sound": "chime", "pitch": 1e300}') +
        ', ' + Server.Refusal('/api/synth', '{"sound": "chime", "seed": 2.5}');
      Check(ErrorCodes = '400 score_invalid, 400 score_and_sound, 400' +
        ' bars_with_sound, 400 bars_out_of_range, 400 bars_out_of_range, 400' +
        ' score_problems, 400 seed_invalid, 400 pitch_out_of_range, 400' +
        ' seed_out_of_range', 'synth: refuses a score that is a number, a' +
        ' score with a sound, bars with a sound, bars 1.5 and 1e300, and' +
        ' reads a score sent as an object (bars 9 is outside it), a seed as' +
        ' text, a pitch of 1e300 and a seed of 2.5: ' + ErrorCodes);
      Answer := ParseJSONObject(Server.Call('POST', '/api/synth', '{"score": ' +
        csTinyScore + ', "bars": 1e300}'));
      Check((Answer <> nil) and (Answer.Objects['error'].Get('message', '') =
        'A bar number must be a whole number from 1 to 1; got 1e+300.'),
        'synth: bars 1e300 is refused with a sentence that gives the range');
      Answer.Free;
      Answer := ParseJSONObject(Server.Call('POST', '/api/synth',
        '{"score": "{\"key\": \"A minr\", \"tempo\": 300}"}'));
      Check((Server.Code = 400) and (Answer <> nil) and
        (Answer.Objects['error'].Get('code', '') = 'score_problems') and
        (Pos('"place" : "key"', Answer.Objects['error'].Arrays['problems'].AsJSON) > 0)
        and (Pos('"place" : "tempo"', Answer.Objects['error'].Arrays['problems'].AsJSON) > 0),
        'synth: a score with problems is refused with every problem in' +
        ' error.problems [{place, sentence}] (key and tempo among them)');
      Answer.Free;
      JobId := Server.Submit('/api/synth', '{"score": "' +
        StringReplace(csTinyScore, '"', '\"', [rfReplaceAll]) +
        '", "seed": 3}');
      IsDone := (JobId > 0) and Server.WaitJob(JobId, 'done', 120000);
      Output := Server.OutputOfJob();
      Wav := '';
      if IsDone and (Output <> nil) then
        Wav := Server.Call('GET', Output.Get('url', ''), '');
      Info := nil;
      if (Output <> nil) and (Output.Find('info') is TJSONObject) then
        Info := Output.Objects['info'];
      Check(IsDone and (Output <> nil) and (Copy(Wav, 1, 4) = 'RIFF') and
        (Output.Get('kind', '') = 'synth') and (Info <> nil) and
        (Info.Get('channels', 0) = 2) and (Output.Get('score_url', '') <> '') and
        (Output.Find('checkpoint') = nil),
        'synth: a tiny score renders to a stereo WAV of kind synth with its' +
        ' score beside it and no model named');
      Check((Info <> nil) and (Info.Find('check') is TJSONObject) and
        (Pos('needs work', Info.Objects['check'].Get('verdict', '')) = 1) and
        (Info.Objects['check'].Arrays['findings'].Count > 0) and
        (Pos('verdict:', Info.Objects['check'].Get('text', '')) > 0) and
        (Output.Objects['settings'].Get('check', false)),
        'synth: by default the score is checked: info.check holds the verdict' +
        ' (the tiny score''s bass is boomy), the findings and the text');
      if (Output <> nil) and (Output.Get('score_url', '') <> '') then
      begin
        Body := Server.Call('GET', Output.Get('score_url', ''), '');
        Check(Body = csTinyScore, 'synth: the score_url serves the score text');
      end;
      ErrorCodes := Server.Refusal('/api/synth', '{"sound": "chime", "check":' +
        ' true}') + ', ' + Server.Refusal('/api/synth', '{"score": ' +
        csTinyScore + ', "check": "yes"}');
      Check(ErrorCodes = '400 check_with_sound, 400 check_invalid', 'synth:' +
        ' refuses the check with a sound and a check that is not true or' +
        ' false: ' + ErrorCodes);
      JobId := Server.Submit('/api/synth', '{"score": ' + csTinyScore +
        ', "check": false}');
      IsDone := (JobId > 0) and Server.WaitJob(JobId, 'done', 120000);
      Output := Server.OutputOfJob();
      Check(IsDone and (Output <> nil) and
        (Output.Objects['info'].Find('check') = nil) and
        (Output.Objects['info'].Find('warnings') <> nil) and
        not Output.Objects['settings'].Get('check', true),
        'synth: "check": false renders without the report');
      JobId := Server.Submit('/api/synth', '{"sound": "chime", "pitch": 2,' +
        ' "intensity": 0.7, "seed": 4}');
      IsDone := (JobId > 0) and Server.WaitJob(JobId, 'done', 60000);
      Output := Server.OutputOfJob();
      Check(IsDone and (Output <> nil) and
        (Output.Objects['info'].Get('channels', 0) = 1) and
        (Output.Objects['settings'].Get('sound', '') = 'chime') and
        (Output.Get('kind', '') = 'synth_sound'),
        'synth: the sound "chime" renders to a mono WAV of kind synth_sound');
      Body := Server.Call('GET', '/api/outputs/synth_sound', '');
      Check((Server.Code = 200) and (Pos('"chime"', Body) > 0),
        'synth: GET /api/outputs/synth_sound lists the sound');
    finally
      Server.Free;
      Catalogue.Free;
      RemoveFolderTree(TempRoot);
    end;
  end;

  procedure SynthStudioChecks(const ClientDir: string);
  const
    csStudioScore = '{"key": "A minor", "tempo": 120, "sections": [{"name":' +
      ' "a", "bars": 1}, {"name": "b", "bars": 1}], "progression": "i",' +
      ' "tracks": {"kick": {"instrument": "kick", "steps": "x... x... x... x..."}}}';
    csStudio = '/api/synth/studio/';
    // Bright bells with the master's lowpass opened (tools/synth_check_edits_fixture.py "highs").
    csHarshScore = '{"key": "A minor", "tempo": 120, "progression": "i VI III VII",' +
      ' "sections": [{"name": "intro", "bars": 2}, {"name": "build", "bars": 2},' +
      ' {"name": "lift", "bars": 2}], "master": {"lowpass": 16000}, "tracks": {"bell":' +
      ' {"instrument": "bell", "octave": 7, "steps": "1 3 5 3 1 3 5 8", "volume": 12},' +
      ' "keys": {"instrument": "piano", "steps": "* . . . * . . .", "volume": -10}}}';
  var
    CheckKey: string;
    HighsDb: double;
    Catalogue: TWebUICheckpointCatalogue;
    Server: TGenerateTestServer;
    SessionStore: TWebUISynthSessionStore;
    TempRoot, SessionsDir, Id, SecondId, ThirdId, EditId, ErrorCodes, Body, Key, NotesFile, NoteStart,
      Url, Reindented, AgentId: string;
    Answer, Reply, Session: TJSONObject;
    Versions: TJSONArray;
    ItemPos, JobId, OlderJobId, NewerJobId, DebugJobId, SharedJobId, Revision: integer;
    ExportBytes: int64;
    IsDone, IsRight: boolean;
    StudioFeature: TWebUISynthStudioFeature;

    // A JSON string of Text.
    function Quoted(const Text: string): string;
    begin
      Quoted := '"' + StringToJSONString(Text) + '"';
    end;

    // POST csStudio + Tail; the answer's "result" (owned by Answer), or nil.
    function Post(const Tail, RequestBody: string): TJSONObject;
    begin
      FreeAndNil(Answer);
      Answer := ParseJSONObject(Server.Call('POST', csStudio + Tail, RequestBody));
      Post := nil;
      if (Answer <> nil) and (Answer.Find('result') is TJSONObject) then
        Post := Answer.Objects['result'];
    end;

    function Get(const TailAndQuery: string): TJSONObject;
    begin
      FreeAndNil(Answer);
      Answer := ParseJSONObject(Server.Call('GET', csStudio + TailAndQuery, ''));
      Get := nil;
      if (Answer <> nil) and (Answer.Find('result') is TJSONObject) then
        Get := Answer.Objects['result'];
    end;

    // The current version of a state answer, -1 without one.
    function CurrentOf(State: TJSONObject): integer;
    begin
      CurrentOf := -1;
      if (State <> nil) and (State.Find('score') is TJSONObject) then
        CurrentOf := State.Objects['score'].Get('version', -1);
    end;

    function SessionOf(State: TJSONObject): TJSONObject;
    begin
      SessionOf := nil;
      if (State <> nil) and (State.Find('session') is TJSONObject) then
        SessionOf := State.Objects['session'];
    end;

    // The job's state, then " superseded" when its result says so.
    function JobStateOf(JobId: integer): string;
    var
      JobReply: TJSONObject;
    begin
      JobStateOf := '';
      JobReply := ParseJSONObject(Server.Call('GET', '/api/jobs/' +
        IntToStr(JobId), ''));
      try
        if (JobReply <> nil) and (JobReply.Find('job') is TJSONObject) then
          with JobReply.Objects['job'] do
          begin
            JobStateOf := Get('state', '');
            if (Find('result') is TJSONObject) and
              Objects['result'].Get('superseded', false) then
              JobStateOf := Get('state', '') + ' superseded';
          end;
      finally
        JobReply.Free;
      end;
    end;

    // The job id of a render answer, -1 without one.
    function RenderJobId(State: TJSONObject): integer;
    begin
      RenderJobId := -1;
      if (State <> nil) and (State.Find('job') is TJSONObject) then
        RenderJobId := State.Objects['job'].Get('id', -1);
    end;

    // A session folder with Content as its session.json.
    procedure PlantSession(const SessionId, Content: string);
    begin
      ForceDirectories(SessionsDir + '/' + SessionId + '/versions');
      SaveTextFile(SessionsDir + '/' + SessionId + '/session.json', Content);
    end;

    // A text edit of the session: the score with Tempo; the state.
    function TypeTempo(Tempo: integer): TJSONObject;
    begin
      TypeTempo := Post('text', '{"session": "' + Id + '", "text": ' +
        Quoted(StringReplace(csStudioScore, '"tempo": 120', '"tempo": ' +
        IntToStr(Tempo), [])) + '}');
    end;

    procedure BlankProjectChecks;
    var
      State, Outline, Project: TJSONObject;
      ProjectId, Request, ScoreText, Title, Audio: string;
      RenderId: integer;
      IsGood: boolean;
    begin
      Check((Server.Refusal(csStudio + 'load', '{"blank":true,"text":"{}"}') = '400 load_needs_one') and
        (Server.Refusal(csStudio + 'load', '{"blank":true,"preset":"calm"}') = '400 load_needs_one') and
        (Server.Refusal(csStudio + 'load', '{"blank":"true"}') = '400 blank_invalid'),
        'studio: load refuses ambiguous sources and a non-boolean blank flag');
      State := Post('load', '{"blank":true}');
      ProjectId := SessionOf(State).Get('id', '');
      Title := SessionOf(State).Get('title', '');
      Request := '{"session":' + Quoted(ProjectId);
      ScoreText := State.Objects['score'].Get('text', '');
      Outline := State.Objects['score'].Objects['outline'];
      Check((CurrentOf(State) = 1) and (SessionOf(State).Find('preset') is TJSONNull) and
        (SessionOf(State).Arrays['versions'].Objects[0].Get('origin', '') = 'blank') and
        State.Objects['score'].Get('blank', false) and (Outline.Get('bars', 0) = 4) and
        (Outline.Get('key', '') = 'C major') and (Outline.Get('tempo', 0) = 120) and
        Outline.Get('sections_written', false) and (Outline.Arrays['sections'].Count = 1) and
        (Outline.Arrays['sections'].Objects[0].Get('name', '') = 'main') and
        (Outline.Arrays['tracks'].Count = 1) and
        (Outline.Arrays['tracks'].Objects[0].Objects['levels'].Arrays['main'].Count = 4),
        'studio: a blank project starts with four editable bars in main and no template');
      State := Post('load', '{"blank":true}');
      IsGood := (ProjectId <> SessionOf(State).Get('id', '')) and (Title <> SessionOf(State).Get('title', ''));
      State := Post('load', '{"text":' + Quoted(ScoreText) + ',"title":' + Quoted(Title) + '}');
      IsGood := IsGood and not State.Objects['score'].Get('blank', true);
      Project := Get('library?view=drafts&session=' + ProjectId).Arrays['projects'].Objects[0];
      Check(IsGood and (Project.Get('title', '') = Title) and (Project.Find('preset') is TJSONNull),
        'studio: Library keeps independent blank drafts and importing the same text stays a text project');
      State := Post('render', Request + '}');
      RenderId := RenderJobId(State);
      if (RenderId > 0) and Server.WaitJob(RenderId, 'done', 120000) then State := Post('render', Request + '}');
      Audio := '';
      if State.Get('cached', false) then Audio := Server.Call('GET', State.Get('url', ''), '');
      Check((State.Find('loudness') is TJSONNull) and (Length(Audio) > 44) and
        (Copy(Audio, 45, MaxInt) = StringOfChar(#0, Length(Audio) - 44)),
        'studio: explicitly rendering the blank score gives silence with null loudness');
      State := Post('edit', Request + ',"ops":[{"op":"set","path":"tempo","value":100},' +
        '{"op":"set","path":"key","value":"D major"}]}');
      IsGood := (CurrentOf(State) = 2) and State.Objects['score'].Get('blank', false);
      State := Post('edit', Request + ',"ops":[{"op":"set","path":"tracks.piano.steps","value":"1..."}]}');
      IsGood := IsGood and (CurrentOf(State) = 3) and not State.Objects['score'].Get('blank', true);
      State := Post('ask', Request + ',"dry_run":true,"version":2,"change":"A waltz"}');
      Check(State.Objects['request'].Get('blank', false) and (Pos('Music description', State.Get('prompt', '')) > 0),
        'studio: ask uses the blank version for a new composition even after the first note');
      State := Post('ask', Request + ',"dry_run":true,"change":"A waltz"}');
      Check(not State.Objects['request'].Get('blank', true) and (Pos('Requested change', State.Get('prompt', '')) > 0),
        'studio: ask uses the current version with music for an edit');
      State := Post('open', Request + '}');
      IsGood := IsGood and not State.Objects['score'].Get('blank', true);
      State := Post('undo', Request + '}');
      Check(IsGood and (CurrentOf(State) = 2) and State.Objects['score'].Get('blank', false),
        'studio: tempo and key keep a score blank, a note survives reopen and undo restores silence');
    end;

    procedure PromptPreviewChecks;
    const
      csChange: string = 'Soften the kick '#$F0#$9F#$8E#$B5;
    var
      State: TJSONObject;
      ProjectId, Folder, Request, Before, Preview, PromptKey, RenderKey, SavedId, SaveBody: string;
      Revision: integer;
    begin
      State := Post('load', '{"text":' + Quoted(csStudioScore) + '}');
      ProjectId := SessionOf(State).Get('id', '');
      Folder := SessionsDir + '/' + ProjectId + '/';
      Request := '{"session":' + Quoted(ProjectId);
      Post('notes', Request + ',"seconds":0.5,"text":"too fast"}');
      State := Post('edit', Request + ',"ops":[{"op":"set","path":"tempo","value":112}]}');
      Revision := State.Get('revision', 0);
      RenderKey := State.Objects['score'].Get('render_key', '');
      Before := FileBytes(Folder + 'session.json');
      Check((Server.Refusal(csStudio + 'ask', Request + ',"dry_run":"true"}') = '400 dry_run_invalid') and
        (Server.Refusal(csStudio + 'ask', Request + ',"for_narration":null}') = '400 for_narration_invalid') and
        (Server.Refusal(csStudio + 'ask', Request + ',"for_narration":"false"}') = '400 for_narration_invalid') and
        (Server.Refusal(csStudio + 'ask', Request + ',"change":null}') = '400 change_invalid') and
        (Server.Refusal(csStudio + 'ask', Request + ',"change":' + Quoted(StringOfChar('a',
          csSynthStudioChangeMaxChars + 1)) + '}') = '400 change_invalid') and
        (Server.Refusal(csStudio + 'ask', Request + ',"prompt_key":false}') = '400 prompt_key_invalid'),
        'studio: ask checks the preview flag, change text, length and prompt key before saving');
      Request := Request + ',"change":' + Quoted(csChange);
      State := Post('ask', Request + ',"dry_run":true}');
      Preview := State.Get('prompt', '');
      PromptKey := State.Get('prompt_key', '');
      Check((PromptKey <> '') and (State.Get('revision', 0) = Revision) and
        (State.Objects['request'].Find('id') = nil) and (State.Find('file') = nil) and
        not State.Objects['request'].Get('for_narration', true) and (Pos('check report', Preview) = 0) and
        (Pos('narration', Preview) = 0) and (Pos(csChange, Preview) > 0) and
        (Pos('too fast', Preview) > Pos(csChange, Preview)) and (Pos('What changed from v1 to v2', Preview) > 0),
        'studio: preview includes the change, open note and diff without allocating a request');
      SaveBody := Request + ',"revision":' + IntToStr(Revision) + ',"prompt_key":' + Quoted(PromptKey) + '}';
      State := Post('ask', Request + ',"dry_run":true,"for_narration":true}');
      Check((State.Get('prompt_key', '') <> PromptKey) and (Pos('narration', State.Get('prompt', '')) > 0) and
        (Pos('check report', State.Get('prompt', '')) = 0) and
        (Server.Refusal(csStudio + 'ask', Request + ',"for_narration":true,"prompt_key":' + Quoted(PromptKey) +
          '}') = '409 prompt_changed'), 'studio: narration changes the prompt and invalidates a general preview');
      ForceDirectories(Folder + 'checks');
      SaveTextFile(Folder + 'checks/' + RenderKey + '.json', '{"format":1,"text":"fine under narration",' +
        '"findings":[{"topic":"loop seam","text":"a click at the seam","level":"fix","fixes":[]}]}');
      Check((Server.Refusal(csStudio + 'ask', SaveBody) = '409 prompt_changed') and
        (FileBytes(Folder + 'session.json') = Before) and not FileExists(Folder + 'versions/v0002.json') and
        not FileExists(Folder + 'request.json'),
        'studio: a new check invalidates the prompt before ask writes any file or promotes the draft');
      State := Post('ask', Request + ',"dry_run":true}');
      Preview := State.Get('prompt', '');
      PromptKey := State.Get('prompt_key', '');
      SaveBody := Request + ',"prompt_key":' + Quoted(PromptKey) + '}';
      State := Post('ask', SaveBody);
      SavedId := State.Objects['request'].Get('id', '');
      Revision := State.Get('revision', 0);
      Before := FileBytes(Folder + 'request.json');
      Post('ask', '{"session":' + Quoted(ProjectId) + ',"change":"another idea","dry_run":true}');
      State := Get('ask?session=' + ProjectId);
      Check((Pos('a click at the seam', Preview) > 0) and (Pos('narration', Preview) = 0) and
        (State.Get('prompt', '') = Preview) and
        (State.Get('prompt_key', '') = PromptKey) and (State.Objects['request'].Get('change', '') = csChange) and
        (FileBytes(Folder + 'request.json') = Before), 'studio: another preview preserves the saved prompt');
      State := Post('ask', SaveBody);
      Check((SavedId <> '') and (State.Objects['request'].Get('id', '') = SavedId) and
        (State.Get('revision', 0) = Revision), 'studio: the same prompt key reuses the saved request');
    end;

    procedure LibraryChecks;
    var
      State: TJSONObject;
      Request, SaveRequest, Audio, MasterURL, Plan, PreviewFile, RenderKey: string;
      RenderId, SavedRevision: integer;
      IsGood: boolean;

      procedure RetrySave;
      var
        CopyId, CopySave, MasterFile, OtherAudio: string;
        Reply: TJSONObject;
      begin
        Reply := Post('library/duplicate', Request + '}');
        CopyId := SessionOf(Reply).Get('id', '');
        CopySave := '{"session": "' + CopyId + '", "version": 1, "title": "Retry"}';
        MasterFile := SessionsDir + '/' + CopyId + '/masters/' + RenderKey + '.wav';
        ForceDirectories(ExtractFileDir(MasterFile));
        OtherAudio := Audio;
        OtherAudio[Length(OtherAudio)] := Chr(Ord(OtherAudio[Length(OtherAudio)]) xor 1);
        SaveTextFile(MasterFile, OtherAudio);
        Check((Server.Refusal(csStudio + 'library/save', CopySave) = '500 master_not_saved') and
          (ReadFileBytes(MasterFile) = OtherAudio), 'studio: save leaves a different WAV with the same header intact');
        SaveTextFile(MasterFile, Audio);
        Reply := Post('library/save', CopySave);
        Check((Reply <> nil) and (Reply.Objects['take'].Get('id', 0) = 1) and
          (Server.Call('GET', Reply.Objects['take'].Get('url', ''), '') = Audio),
          'studio: retry uses the exact WAV left by an interrupted save and the preview shared by two projects');
        SaveTextFile(PreviewFile, 'incomplete');
        RenderId := RenderJobId(Post('render', Request + '}'));
        Check((RenderId > 0) and Server.WaitJob(RenderId, 'done', 120000),
          'studio: render replaces a damaged listening preview');
      end;

      procedure TrashChecks;
      const
        csRetry = 'studio: a failed master deletion leaves its take in Trash for retry';
      var
        Selection, Folder, SharedURL, EmptyPlan: string;
        Snapshot: TJSONObject;
        Passed: boolean;
      begin
        Folder := SessionsDir + '/' + Id + '/';
        Selection := Request + ', "take": 1';
        Snapshot := Post('library/trash', Selection + '}');
        SharedURL := Snapshot.Objects['project'].Arrays['takes'].Objects[0].Get('url', '');
        Snapshot := Get('library?view=trash&session=' + Id);
        Passed := (Snapshot.Get('total', 0) = 1) and
          (Snapshot.Arrays['projects'].Objects[0].Arrays['takes'].Count = 1);
        Snapshot := Post('library/purge', Selection + ', "dry_run": true}');
        Plan := Snapshot.Get('plan', '');
        Passed := Passed and (Snapshot.Get('bytes', -1) = 0) and
          (Server.Refusal(csStudio + 'library/purge', Selection + ', "plan":' + Quoted(Plan) + '}') =
            '400 confirm_missing');
        Post('library/purge', Selection + ', "confirm":true, "plan":' + Quoted(Plan) + '}');
        Check(Passed and (Server.Call('GET', SharedURL, '') = Audio) and
          FileExists(Folder + 'versions/v0002.json'),
          'studio: deleting one take requires confirmation and leaves the shared master and score intact');
        Post('library/trash', Request + ', "take": 2}');
        Snapshot := Get('storage');
        Passed := (Snapshot.Get('trash_bytes', -1) = Length(Audio)) and
          (Snapshot.Get('saved_bytes', -1) >= Length(Audio));
        Snapshot := Post('library/purge', '{"all":true,"dry_run":true}');
        EmptyPlan := Snapshot.Get('plan', '');
        if CanDenyFileAccess(csRetry) then
        begin
          SetFileMode(Folder + 'masters', &555);
          try
            Snapshot := Post('library/purge', '{"all":true,"confirm":true,"plan":' + Quoted(EmptyPlan) + '}');
          finally
            SetFileMode(Folder + 'masters', &755);
          end;
          IsGood := (Snapshot <> nil) and (Snapshot.Get('files_left', -1) = 1);
          Snapshot := Post('library/purge', '{"all":true,"dry_run":true}');
          Check(IsGood and (Snapshot.Get('takes', -1) = 1) and (Snapshot.Get('bytes', -1) = Length(Audio)) and
            not FileExists(Folder + 'session.json.tmp') and (Server.Call('GET', SharedURL, '') = Audio), csRetry);
        end;
        Post('library/restore', Request + ', "take": 2}');
        Check(Passed and (Server.Refusal(csStudio + 'library/purge',
          '{"all":true,"confirm":true,"plan":' + Quoted(EmptyPlan) + '}') = '409 trash_changed') and
          (Server.Call('GET', SharedURL, '') = Audio),
          'studio: Storage counts one master in Trash and restoring a take invalidates Empty Trash');
        Post('library/trash', Request + '}');
        Snapshot := Get('library?session=' + Id);
        Passed := (Snapshot.Get('total', -1) = 0) and
          (Server.Refusal(csStudio + 'open', Request + '}') = '404 session_unknown');
        Post('library/restore', Request + '}');
        Snapshot := Post('open', Request + '}');
        Passed := Passed and (CurrentOf(Snapshot) = 3);
        SaveTextFile(Folder + 'unrelated.txt', 'keep');
        Post('library/trash', Request + '}');
        Snapshot := Post('library/purge', '{"all":true,"dry_run":true}');
        EmptyPlan := Snapshot.Get('plan', '');
        Passed := Passed and (Snapshot.Get('projects', -1) = 1) and (Snapshot.Get('bytes', 0) > Length(Audio));
        Snapshot := Post('library/purge', '{"all":true,"confirm":true,"plan":' + Quoted(EmptyPlan) + '}');
        Check(Passed and (Snapshot.Get('files_left', -1) = 0) and not FileExists(Folder + 'session.json') and
          not FileExists(Folder + 'masters/' + RenderKey + '.wav') and FileExists(Folder + 'unrelated.txt'),
          'studio: Trash restores the current draft and Empty Trash removes only project files');
      end;

    begin
      State := Post('load', '{"text": ' + Quoted(csStudioScore) + '}');
      Id := SessionOf(State).Get('id', '');
      Request := '{"session": "' + Id + '"';
      TypeTempo(143);
      SaveRequest := Request + ', "version": 2, "title": "Short beat"}';
      State := Post('render', Request + '}');
      RenderId := RenderJobId(State);
      if RenderId > 0 then
      begin
        Check(Server.WaitJob(RenderId, 'done', 120000), 'studio: render the Library test score');
        State := Post('render', Request + '}');
      end;
      Audio := Server.Call('GET', State.Get('url', ''), '');
      PreviewFile := Server.Store.KindDir(csWebUISynthRenderKind) + ExtractFileName(State.Get('url', ''));
      RenderKey := State.Get('key', '');
      State := Post('library/save', SaveRequest);
      MasterURL := State.Objects['take'].Get('url', '');
      IsGood := (Copy(Audio, 1, 4) = 'RIFF') and (State.Objects['take'].Get('version', 0) = 2) and
        not State.Objects['project'].Get('draft', true) and
        FileExists(SessionsDir + '/' + Id + '/versions/v0002.json');
      if IsGood then RetrySave;
      State := Post('previews/clear', '{"dry_run":true}');
      Plan := State.Get('plan', '');
      Post('previews/clear', '{"plan":' + Quoted(Plan) + '}');
      State := Post('library/save', SaveRequest);
      Check(IsGood and (State.Objects['project'].Arrays['takes'].Count = 2) and
        (Server.Call('GET', MasterURL, '') = Audio),
        'studio: the Library keeps a draft score and reuses its exact listening WAV after clearing previews');
      SavedRevision := State.Objects['project'].Get('revision', -1);
      TypeTempo(144);
      Check((Server.Refusal(csStudio + 'current', Request + ', "version": 2, "revision": ' +
        IntToStr(SavedRevision) + '}') = '409 project_changed') and
        (CurrentOf(Post('open', Request + '}')) = 3),
        'studio: Edit take with a stale Library revision leaves the newer draft current');
      State := Post('history/cleanup', Request + ', "dry_run": true, "version": 2}');
      IsGood := (State.Arrays['protected'].Objects[0].Get('reason', '') = 'kept') and
        (Server.Refusal(csStudio + 'library/update', Request + ', "revision": 1, "title": "old"}') =
          '409 project_changed');
      Post('library/update', Request + ', "title": "A test", "favorite": true, "collections": ["Sketches"]}');
      State := Get('library?view=saved&q=beat&favorite=true&collection=Sketches&limit=1');
      IsGood := IsGood and (State.Get('total', 0) = 1) and
        (State.Arrays['projects'].Objects[0].Get('title', '') = 'A test') and
        State.Arrays['projects'].Objects[0].Get('draft', false);
      State := Post('library/duplicate', Request + ', "version": 2}');
      Check(IsGood and (CurrentOf(State) = 1) and (SessionOf(State).Get('id', '') <> Id) and
        (Pos('"tempo": 143', State.Objects['score'].Get('text', '')) > 0),
        'studio: Library search finds a saved take with a newer draft, protects its score and copies it');
      TrashChecks;
    end;

    procedure HistoryChecks;
    var
      State: TJSONObject;
      Step: integer;
      Request, Plan, Folder, PreviousScore, CurrentScore: string;
      IsGood: boolean;
    begin
      State := Post('load', '{"text": ' + Quoted(csStudioScore) + '}');
      Id := SessionOf(State).Get('id', '');
      Request := '{"session": "' + Id + '"';
      for Step := 1 to csSynthStudioUndoLimit + 2 do TypeTempo(60 + Step);
      State := Post('open', Request + '}');
      IsGood := (CurrentOf(State) = csSynthStudioUndoLimit + 3) and
        (SessionOf(State).Arrays['versions'].Count = csSynthStudioUndoLimit + 2) and
        not FileExists(SessionsDir + '/' + Id + '/versions/v0003.json');
      for Step := 1 to csSynthStudioUndoLimit do State := Post('undo', Request + '}');
      Check(IsGood and (CurrentOf(State) = 3) and not SessionOf(State).Get('can_undo', true) and
        SessionOf(State).Get('can_redo', false), 'studio: reopening preserves the draft and 50 undo steps');
      State := Post('history/cleanup', Request + ', "dry_run": true}');
      Plan := State.Get('plan', '');
      IsGood := (State.Arrays['remove'].Count = csSynthStudioUndoLimit) and
        (CurrentOf(Post('redo', Request + '}')) = 4) and
        (Server.Refusal(csStudio + 'history/cleanup', Request + ', "plan": "' + Plan + '"}') = '409 history_changed');
      State := Post('history/cleanup', Request + ', "dry_run": true}');
      Plan := State.Get('plan', '');
      State := Post('history/cleanup', Request + ', "plan": "' + Plan + '"}');
      IsGood := IsGood and (CurrentOf(State.Objects['state']) = 4) and
        (SessionOf(State.Objects['state']).Arrays['versions'].Count = 2) and
        not SessionOf(State.Objects['state']).Get('can_redo', true);
      Check(IsGood and (CurrentOf(TypeTempo(130)) = csSynthStudioUndoLimit + 4),
        'studio: history cleanup rejects stale plans, keeps the original and current scores and preserves numbering');

      State := Post('load', '{"text": ' + Quoted(csStudioScore) + '}');
      Id := SessionOf(State).Get('id', '');
      Request := '{"session": "' + Id + '"';
      Folder := SessionsDir + '/' + Id + '/versions/';
      TypeTempo(110);
      Post('version', Request + ', "version": 2, "starred": true}');
      Post('version', Request + ', "version": 2, "starred": false}');
      TypeTempo(115);
      Post('version', Request + ', "version": 3, "starred": true}');
      State := Post('history/cleanup', Request + ', "dry_run": true}');
      Plan := State.Get('plan', '');
      PreviousScore := FileBytes(Folder + 'v0002.json');
      CurrentScore := FileBytes(Folder + 'v0003.json');
      SaveTextFile(Folder + 'v0002.json', StringReplace(PreviousScore, '110', '112', []));
      IsGood := (State.Arrays['remove'].Count = 1) and
        (Server.Refusal(csStudio + 'history/cleanup', Request + ', "plan": "' + Plan + '"}') = '409 history_changed')
        and FileExists(Folder + 'v0002.json');
      SaveTextFile(Folder + 'v0002.json', PreviousScore);
      DeleteFile(Folder + 'v0003.json');
      Check(IsGood and
        (Server.Refusal(csStudio + 'history/cleanup', Request + ', "plan": "' + Plan + '"}') = '409 history_unreadable')
        and FileExists(Folder + 'v0002.json'),
        'studio: history cleanup refuses a same-size score change or a missing current score before deleting files');
      SaveTextFile(Folder + 'v0003.json', CurrentScore);
      Post('notes', Request + ', "version": 2, "seconds": 0, "text": "Change the tempo"}');
      TypeTempo(119);
      Post('ask', Request + '}');
      Post('notes/update', Request + ', "id": "n1", "delete": true}');
      State := Post('history/cleanup', Request + ', "version": 2, "dry_run": true}');
      Check((State.Arrays['remove'].Count = 0) and (State.Arrays['protected'].Count = 1) and
        (State.Arrays['protected'].Objects[0].Get('reason', '') = 'request'),
        'studio: the last hand-off still refers to a deleted note''s score');
    end;

    // Task S17: variations of the original test's VARI score: a batch of four rendered and checked
    // as tasks in the lane, one kept and undone, "more like this", newest batch wins, refusals.
    procedure VariationChecks;
    const
      csVari = '{"title": "Vari", "key": "A minor", "tempo": 120, "seed": 2, "progression":' +
        ' "i VI III VII", "sections": [{"name": "intro", "bars": 1}, {"name": "lift", "bars": 2}],' +
        ' "tracks": {"pad": {"instrument": "pad", "play": "chords", "settings": {"tone": 2000}},' +
        ' "kick": {"instrument": "kick", "steps": "x... x... x... x..."}, "hat": {"instrument":' +
        ' "hat", "steps": "..x. ..x. ..x. ..x."}, "arp": {"instrument": "pluck", "steps":' +
        ' "1358 5315 1358 5318", "accent": "3+3+2", "volume": -4}}}';
    var
      VariId, Words, PatternLetter, PatternLabel, KindOfC, LabelOfC, Codes: string;
      Found: TSynthVariations;
      Doc, Item: TJSONObject;
      ItemPos, VariJobId, QueuedId, LaneJobId: integer;
      IsGood: boolean;

      // The batch's document once it no longer runs (nil after 120 s).
      function WaitBatch(const Batch: string): TJSONObject;
      var
        Waited: integer;
        Found: TJSONObject;
      begin
        WaitBatch := nil;
        for Waited := 1 to 2400 do
        begin
          Found := Get('variations?session=' + VariId + '&batch=' + Batch);
          WaitBatch := Found;
          if (Found = nil) or (Found.Get('state', '') <> 'running') then exit;
          Sleep(50);
        end;
        WaitBatch := nil;
      end;

      // The id of the first queued task whose title has Words, -1 without one.
      function QueuedTaskId(const TitleWords: string): integer;
      var
        Jobs: TJSONObject;
        JobPos: integer;
      begin
        QueuedTaskId := -1;
        Jobs := ParseJSONObject(Server.Call('GET', '/api/jobs', ''));
        try
          if (Jobs <> nil) and (Jobs.Find('jobs') is TJSONArray) then
            for JobPos := 0 to Jobs.Arrays['jobs'].Count - 1 do
              with Jobs.Arrays['jobs'].Objects[JobPos] do
                if (Get('state', '') = 'queued') and (Pos(TitleWords, Get('title', '')) > 0) then
                  Exit(Get('id', -1));
        finally
          Jobs.Free;
        end;
      end;

{$IFDEF UNIX}
      // Task S18 on VARI's session after the checks above (v1 current, v2 a kept candidate, batches
      // b0001-b0003): the disk answer against the files, the clean-up's list and removal, path safety.
      procedure CleanupChecks;
      var
        Dir, OutputsDir, OldMidiName, Plan, Listed, Expected, Codes, CurrentMix, FirstMix, FirstCut, FirstId,
          Outside, SharingId: string;
        Doc: TJSONObject;
        Rows: TJSONArray;
        Info: TSearchRec;
        RowPos, Tempo, LaneJobId, QueuedId: integer;
        RenderBytes, RemovedBytes: int64;
        IsGood, IsKept: boolean;
        Names, NewestKeys: TStringList;

        // Whether Path is a symbolic link itself.
        function IsLink(const Path: string): boolean;
        var
          Status: Stat;
        begin
          Result := (FpLStat(Path, Status) = 0) and FpS_ISLNK(Status.st_mode);
        end;

        // Bytes of the regular files below Folder (links neither counted nor followed).
        function TreeBytes(const Folder: string): int64;
        var
          Found: TSearchRec;
          Status: Stat;
        begin
          Result := 0;
          if FindFirst(Folder + '/*', faAnyFile or faDirectory, Found) = 0 then
          try
            repeat
              if (Found.Name = '.') or (Found.Name = '..') or
                (FpLStat(Folder + '/' + Found.Name, Status) <> 0) then continue;
              if FpS_ISDIR(Status.st_mode) then Inc(Result, TreeBytes(Folder + '/' + Found.Name))
              else if FpS_ISREG(Status.st_mode) then Inc(Result, Status.st_size);
            until FindNext(Found) <> 0;
          finally
            FindClose(Found);
          end;
        end;

        // The render outputs of the session: their files' bytes; Names gets "render <id>" of each candidate's
        // render that the newest batch does not name (cleanup.py keeps those).
        function SessionRenderBytes(): int64;
        var
          Sidecar: TJSONObject;
          Status: Stat;
          Found: TSearchRec;
        begin
          Result := 0;
          if FindFirst(OutputsDir + '*.json', faAnyFile, Info) = 0 then
          try
            repeat
              Sidecar := ParseJSONObject(ReadFileBytes(OutputsDir + Info.Name));
              try
                if (Sidecar = nil) or not (Sidecar.Find('settings') is TJSONObject) or
                  (Sidecar.Objects['settings'].Get('session', '') <> VariId) then continue;
                if (Sidecar.Objects['settings'].Get('variation', '') <> '') and
                  (NewestKeys.IndexOf(Sidecar.Objects['settings'].Get('render_key', '')) < 0) then
                  Names.Add('render ' + Sidecar.Get('id', ''));
                if FindFirst(OutputsDir + Sidecar.Get('id', '') + '.*', faAnyFile, Found) = 0 then
                try
                  repeat
                    if (FpLStat(OutputsDir + Found.Name, Status) = 0) and FpS_ISREG(Status.st_mode) then
                      Inc(Result, Status.st_size);
                  until FindNext(Found) <> 0;
                finally
                  FindClose(Found);
                end;
              finally
                Sidecar.Free;
              end;
            until FindNext(Info) <> 0;
          finally
            FindClose(Info);
          end;
        end;

        // The URL of a render answer, after the task it names when there is one.
        function PlayedUrl(const RequestBody: string): string;
        var
          JobId: integer;
        begin
          Result := '';
          Doc := Post('render', RequestBody);
          JobId := RenderJobId(Doc);
          if JobId > 0 then
          begin
            Server.WaitJob(JobId, 'done', 120000);
            Doc := Post('render', RequestBody);
          end;
          if (Doc <> nil) and Doc.Get('cached', false) then
            Result := Copy(Doc.Get('url', ''), Length(csWebUIFilesURL + csWebUISynthRenderKind + '/') + 1, MaxInt);
        end;

        // The rows of a clean-up answer as sorted "kind name" lines.
        function RowsText(Answer: TJSONObject): string;
        var
          Lines: TStringList;
          LinePos: integer;
        begin
          Result := '';
          if (Answer = nil) or not (Answer.Find('remove') is TJSONArray) then exit;
          Lines := TStringList.Create;
          try
            Rows := Answer.Arrays['remove'];
            for LinePos := 0 to Rows.Count - 1 do
              Lines.Add(Rows.Objects[LinePos].Get('kind', '') + ' ' + Rows.Objects[LinePos].Get('name', ''));
            Lines.Sort;
            Result := Lines.CommaText;
          finally
            Lines.Free;
          end;
        end;

        // Whether the file a row names is there.
        function RowFileExists(Row: TJSONObject): boolean;
        begin
          if Row.Get('kind', '') = 'render' then Result := FileExists(OutputsDir + Row.Get('name', '') + '.json')
          else if Row.Get('kind', '') = 'mix' then Result := FileExists(OutputsDir + Row.Get('name', ''))
          else Result := FileExists(Dir + '/' + Row.Get('name', ''));
        end;

      begin
        Dir := SessionsDir + '/' + VariId;
        OutputsDir := Server.Store.KindDir(csWebUISynthRenderKind);
        // v3 to v12 (the tempo changed), v3 starred, v12 current and played without the kick; v1 without
        // the hat and its intro alone.
        for Tempo := 121 to 130 do
          Post('text', '{"session": "' + VariId + '", "text": ' + Quoted(StringReplace(csVari, '"tempo": 120',
            '"tempo": ' + IntToStr(Tempo), [])) + '}');
        Post('version', '{"session": "' + VariId + '", "version": 3, "starred": true}');
        PlayedUrl('{"session": "' + VariId + '"}');
        CurrentMix := PlayedUrl('{"session": "' + VariId + '", "mute": ["kick"]}');
        FirstMix := PlayedUrl('{"session": "' + VariId + '", "version": 1, "mute": ["hat"]}');
        FirstCut := PlayedUrl('{"session": "' + VariId + '", "version": 1, "section": "intro"}');
        FirstId := Copy(FirstCut, 1, Pos('.', FirstCut) - 1);
        Post('export', '{"session": "' + VariId + '", "format": "json"}');
        // A stale check, an old saved file, a read inbox file; a crafted name and links to a file outside.
        Outside := TempRoot + '/outside.txt';
        SaveTextFile(Outside, 'not the session''s');
        ForceDirectories(Dir + '/checks');
        ForceDirectories(Dir + '/exports');
        SaveTextFile(Dir + '/checks/0000000000000000beef.json', '{"format": 1}');
        SaveTextFile(Dir + '/checks/0000000000000000beef.spectrogram', StringOfChar('x', 300));
        FpSymlink(PChar(Outside), PChar(Dir + '/checks/1111111111111111beef.json'));
        OldMidiName := '';
        Reply := Post('export', '{"session": "' + VariId + '", "format": "mid"}');
        if Reply <> nil then OldMidiName := Reply.Get('name', '');
        FileSetDate(Dir + '/exports/' + OldMidiName, DateTimeToFileDate(Now - 2 / 24));
        SaveTextFile(Dir + '/exports/old-take.wav', StringOfChar('w', 1000));
        SaveTextFile(Dir + '/exports/Evil.wav', 'w');
        FileSetDate(Dir + '/exports/old-take.wav', DateTimeToFileDate(Now - 2 / 24));
        FileSetDate(Dir + '/exports/Evil.wav', DateTimeToFileDate(Now - 2 / 24));
        FileSetDate(Outside, DateTimeToFileDate(Now - 2 / 24));
        FpSymlink(PChar(Outside), PChar(Dir + '/exports/linked-take.wav'));
        ForceDirectories(Dir + '/inbox');
        SaveTextFile(Dir + '/inbox/20261216-120000-abcdef.json.read', '{}');
        SaveTextFile(Dir + '/inbox/notes.read', 'kept');
        Names := TStringList.Create;
        NewestKeys := TStringList.Create;
        try
          Doc := Get('variations?session=' + VariId + '&batch=b0003');
          if Doc <> nil then
            for RowPos := 0 to Doc.Arrays['items'].Count - 1 do
              NewestKeys.Add(Doc.Arrays['items'].Objects[RowPos].Get('key', ''));
          RenderBytes := SessionRenderBytes();
          Doc := Get('disk?session=' + VariId);
          IsGood := (Doc <> nil) and (Doc.Get('session_renders', int64(-1)) = RenderBytes) and
            (Doc.Get('total', int64(-1)) = RenderBytes + TreeBytes(Dir)) and
            (Doc.Objects['kinds'].Get('checks', int64(-1)) = TreeBytes(Dir + '/checks')) and
            (Doc.Objects['kinds'].Get('exports', int64(-1)) = TreeBytes(Dir + '/exports')) and
            (Doc.Objects['kinds'].Get('variations', int64(-1)) = TreeBytes(Dir + '/variations')) and
            (Doc.Objects['kinds'].Get('mixes', int64(0)) > 0) and (Doc.Get('studio_renders', int64(0)) >= RenderBytes);
          Check(IsGood, 'studio: GET disk gives the bytes of the files there: the session''s renders ' +
            IntToStr(RenderBytes) + ', its folder by kind (links not counted)');
          // The list: the candidates' renders (v2's among them: an old version), v1's mix and cut (not the
          // current one's), the stale check, the old saved files, the read inbox file.
          Names.Add('mix ' + FirstMix);
          Names.Add('mix ' + FirstCut);
          Names.Add('check checks/0000000000000000beef.json');
          Names.Add('check checks/0000000000000000beef.spectrogram');
          Names.Add('export exports/old-take.wav');
          Names.Add('export exports/' + OldMidiName);
          Names.Add('inbox inbox/20261216-120000-abcdef.json.read');
          Names.Sort;
          Expected := Names.CommaText;
        finally
          NewestKeys.Free;
          Names.Free;
        end;
        Doc := Post('cleanup', '{"session": "' + VariId + '", "dry_run": true}');
        Listed := RowsText(Doc);
        Plan := '';
        IsKept := Doc <> nil;
        if Doc <> nil then
        begin
          Plan := Doc.Get('plan', '');
          for RowPos := 0 to Doc.Arrays['remove'].Count - 1 do
            IsKept := IsKept and RowFileExists(Doc.Arrays['remove'].Objects[RowPos]);
        end;
        Check((Listed = Expected) and IsKept and (Pos('render ', Listed) > 0) and (CurrentMix <> '') and
          (FirstId <> ''), 'studio: a dry run lists the renders of old versions and old batches, the mixes' +
          ' of a kept render but the current one''s, a check no version names, saved files (WAV, MIDI) older than an hour,' +
          ' a read inbox file, and removes nothing: ' + Listed);
        Doc := Post('cleanup', '{"session": "' + VariId + '", "plan": "' + Plan + '"}');
        IsGood := (Doc <> nil) and (RowsText(Doc) = Expected) and (Doc.Get('busy', -1) = 0);
        RemovedBytes := 0;
        if IsGood then
          for RowPos := 0 to Doc.Arrays['remove'].Count - 1 do
            with Doc.Arrays['remove'].Objects[RowPos] do
            begin
              IsGood := IsGood and Get('removed', false) and not RowFileExists(Doc.Arrays['remove'].Objects[RowPos]);
              if IsStringInList(Get('kind', ''), ['render', 'mix']) then Inc(RemovedBytes, Get('bytes', int64(0)));
            end;
        IsGood := IsGood and (Doc.Objects['disk'].Get('session_renders', int64(-1)) = RenderBytes - RemovedBytes);
        // What stays: the current render and its mix, v1's render, versions, a crafted name, links and their target.
        IsGood := IsGood and FileExists(OutputsDir + CurrentMix) and FileExists(OutputsDir + FirstId + '.json') and
          FileExists(OutputsDir + FirstId + '.listen.wav') and FileExists(Dir + '/versions/v0002.json') and
          FileExists(Dir + '/exports/Evil.wav') and FileExists(Dir + '/inbox/notes.read') and
          IsLink(Dir + '/checks/1111111111111111beef.json') and
          IsLink(Dir + '/exports/linked-take.wav') and
          (ReadFileBytes(Outside) = 'not the session''s');
        Check(IsGood, 'studio: the clean-up with the dry run''s plan removes exactly what it listed (disk' +
          ' renders down by the bytes listed); the current render and its mix, the first version''s render,' +
          ' every version, a crafted name, links into the folder and the file they point at stay');
        Doc := Post('cleanup', '{"session": "' + VariId + '", "dry_run": true}');
        IsGood := (Doc <> nil) and (Doc.Get('files', -1) = 0);
        Doc := Post('render', '{"session": "' + VariId + '"}');
        IsGood := IsGood and (Doc <> nil) and Doc.Get('cached', false);
        Reply := Get('session?session=' + VariId);
        IsGood := IsGood and (CurrentOf(Reply) = 12) and (SessionOf(Reply).Arrays['versions'].Count = 12) and
          SessionOf(Reply).Arrays['versions'].Objects[2].Get('starred', false);
        Reply := Post('undo', '{"session": "' + VariId + '"}');
        IsGood := IsGood and (CurrentOf(Reply) = 11);
        // A new batch after the clean-up takes the next number (asked with the lane busy, then stopped).
        LaneJobId := Server.Submit('/api/debug/job', '{"lane": "compute", "seconds": 30}');
        Doc := Post('variations', '{"session": "' + VariId + '"}');
        IsGood := IsGood and (Doc <> nil) and (Doc.Get('id', '') = 'b0004');
        QueuedId := QueuedTaskId(', variation ');
        if QueuedId > 0 then Server.Call('POST', '/api/jobs/' + IntToStr(QueuedId) + '/cancel', '{}');
        Server.Call('POST', '/api/jobs/' + IntToStr(LaneJobId) + '/cancel', '{}');
        Doc := WaitBatch('b0004');
        IsGood := IsGood and (QueuedId > 0) and (Doc <> nil) and (Doc.Get('state', '') = 'stopped') and
          Server.WaitJob(LaneJobId, 'cancelled', 60000);
        Check(IsGood, 'studio: after the clean-up a second dry run lists nothing, the current version v12 plays' +
          ' from the cache, v3 is still starred, undo goes to v11, and a new batch is b0004');
        Codes := Server.Refusal(csStudio + 'cleanup', '{"session": "' + VariId + '"}') + ', ' +
          Server.Refusal(csStudio + 'cleanup', '{"session": "' + VariId + '", "dry_run": "yes"}') + ', ' +
          Server.Refusal(csStudio + 'cleanup', '{"session": "../' + VariId + '", "dry_run": true}') + ', ' +
          Server.Refusal(csStudio + 'cleanup', '{"session": "' + VariId + '", "plan": "../../x"}');
        Server.Call('GET', csStudio + 'disk', '');
        Codes := Codes + ', ' + IntToStr(Server.Code);
        Server.Call('GET', csStudio + 'cleanup', '');
        Codes := Codes + ', ' + IntToStr(Server.Code);
        Check(Codes = '400 plan_missing, 400 dry_run_invalid, 404 session_unknown, 409 cleanup_changed, 400,' +
          ' 405', 'studio: clean-up refuses no plan, a dry_run not true or false, a crafted session id, a plan' +
          ' that is not the list''s; GET disk without a session, GET cleanup: ' + Codes);
        // Renders are shared by key: v4 (tempo 122, kept by no rule) rendered here is listed, until a second
        // session opened on the same score has it as its current version and gets the same output.
        FirstId := PlayedUrl('{"session": "' + VariId + '", "version": 4}');
        FirstId := Copy(FirstId, 1, Pos('.', FirstId) - 1);
        Listed := RowsText(Post('cleanup', '{"session": "' + VariId + '", "dry_run": true}'));
        IsGood := (FirstId <> '') and (Pos('render ' + FirstId, Listed) > 0);
        Doc := Post('load', '{"text": ' + Quoted(StringReplace(csVari, '"tempo": 120', '"tempo": 122', [])) + '}');
        SharingId := '';
        if SessionOf(Doc) <> nil then SharingId := SessionOf(Doc).Get('id', '');
        IsGood := IsGood and (Pos(FirstId + '.', PlayedUrl('{"session": "' + SharingId + '"}')) = 1);
        Listed := RowsText(Post('cleanup', '{"session": "' + VariId + '", "dry_run": true}'));
        Check(IsGood and (Pos('render ' + FirstId, Listed) = 0), 'studio: a render shared by key with a second' +
          ' session''s current version is not in the first session''s clean-up list: ' + Listed);
      end;
{$ENDIF}

    begin
      Reply := Post('load', '{"text": ' + Quoted(csVari) + '}');
      VariId := '';
      if SessionOf(Reply) <> nil then VariId := SessionOf(Reply).Get('id', '');
      // As the original's test: v1 rendered first, so a candidate renders only what it changed.
      VariJobId := RenderJobId(Post('render', '{"session": "' + VariId + '"}'));
      IsGood := (VariJobId > 0) and Server.WaitJob(VariJobId, 'done', 120000);
      Found := SynthMakeVariations(csVari, 0);
      Doc := Post('variations', '{"session": "' + VariId + '"}');
      IsGood := IsGood and (Doc <> nil) and (Doc.Get('id', '') = 'b0001') and (Doc.Get('root', 0) = 1) and
        (Doc.Arrays['items'].Count = 4) and (Length(Found) = 4);
      if IsGood then
        for ItemPos := 0 to 3 do
          with Doc.Arrays['items'].Objects[ItemPos] do
            IsGood := IsGood and (Get('letter', '') = csSynthStudioVariationLetters[ItemPos + 1]) and
              (Get('kind', '') = Found[ItemPos].Kind) and (Get('label', '') = Found[ItemPos].LabelText);
      Doc := WaitBatch('b0001');
      Words := '';
      PatternLetter := '';
      PatternLabel := '';
      KindOfC := '';
      LabelOfC := '';
      IsGood := IsGood and (Doc <> nil) and (Doc.Get('state', '') = 'done') and
        (Doc.Objects['timing'].Find('render') <> nil) and (Doc.Objects['timing'].Find('check') <> nil) and
        FileExists(SessionsDir + '/' + VariId + '/variations/b0001/batch.json') and
        FileExists(SessionsDir + '/' + VariId + '/variations/b0001/a.json') and
        not FileExists(SessionsDir + '/' + VariId + '/variations/b0001/batch.json.part');
      if IsGood then
        for ItemPos := 0 to 3 do
        begin
          Item := Doc.Arrays['items'].Objects[ItemPos];
          IsGood := IsGood and (Item.Get('status', '') = 'done') and (Item.Find('render') is TJSONObject) and
            (Item.Find('check') is TJSONObject) and (Item.Objects['check'].Get('verdict', '') <> '') and
            (Item.Objects['check'].Find('headline') is TJSONArray) and
            (Item.Objects['check'].Find('image') is TJSONObject) and
            (Item.Objects['check'].Find('fix') is TJSONIntegerNumber) and
            FileExists(SessionsDir + '/' + VariId + '/checks/' + Item.Get('key', '') + '.json');
          if Item.Get('kind', '') = 'pattern' then
          begin
            PatternLetter := Item.Get('letter', '');
            PatternLabel := Item.Get('label', '');
            Words := '';
            for VariJobId := 0 to Item.Objects['render'].Arrays['tracks'].Count - 1 do
              Words := Words + Item.Objects['render'].Arrays['tracks'].Strings[VariJobId] + ' ';
          end;
          if Item.Get('letter', '') = 'c' then
          begin
            KindOfC := Item.Get('kind', '');
            LabelOfC := Item.Get('label', '');
          end;
        end;
      IsGood := IsGood and (PatternLetter <> '') and (Words = 'arp ');
      Check(IsGood, 'studio: a batch of VARI gives four candidates a-d with the engine''s kinds and' +
        ' labels, each rendered then checked (verdict, headline, spectrogram, kept check file);' +
        ' the pattern candidate renders only the arp: ' + Words);
      // Each task in Activity under the variation's name.
      Answer.Free;
      Answer := ParseJSONObject(Server.Call('GET', '/api/jobs', ''));
      Words := '';
      if Answer <> nil then Words := Answer.AsJSON;
      Check((Pos('Vari, variation d', Words) > 0) and (Pos('checking Vari, variation d', Words) > 0),
        'studio: a batch''s renders and checks are tasks named "Vari, variation <letter>" in Activity');
      Reply := Post('render', '{"session": "' + VariId + '", "variation": "b0001/' + PatternLetter + '"}');
      IsGood := (Reply <> nil) and Reply.Get('cached', false) and (Reply.Find('version') is TJSONNull) and
        (Reply.Get('variation', '') = 'b0001/' + PatternLetter);
      Reply := Get('session?session=' + VariId);
      IsGood := IsGood and (SessionOf(Reply) <> nil) and (SessionOf(Reply).Arrays['versions'].Count = 1);
      Reply := Post('variations/keep', '{"session": "' + VariId + '", "batch": "b0001", "letter": "' +
        PatternLetter + '"}');
      IsGood := IsGood and (CurrentOf(Reply) = 2) and
        (SessionOf(Reply).Arrays['versions'].Objects[1].Get('origin', '') = 'variation') and
        (SessionOf(Reply).Arrays['versions'].Objects[1].Get('parent', 0) = 1) and
        (SessionOf(Reply).Arrays['versions'].Objects[1].Get('label', '') = 'variation: ' + PatternLabel);
      Reply := Post('variations/keep', '{"session": "' + VariId + '", "batch": "b0001", "letter": "' +
        PatternLetter + '"}');
      IsGood := IsGood and (CurrentOf(Reply) = 2) and (SessionOf(Reply).Arrays['versions'].Count = 2);
      Reply := Get('variations?session=' + VariId + '&batch=b0001');
      IsGood := IsGood and (Reply <> nil) and (Reply.Arrays['items'].Objects[Pos(PatternLetter, 'abcd') -
        1].Get('kept', 0) = 2);
      Reply := Post('undo', '{"session": "' + VariId + '"}');
      Check(IsGood and (CurrentOf(Reply) = 1), 'studio: a candidate plays through render "variation"' +
        ' (from the cache, version null) and is no version until kept; keep makes v2 (origin variation,' +
        ' parent v1, "variation: <label>"), marked kept; kept again: no second version; undo goes to v1');
      // More like this with the lane busy: its waiting render is dropped by a newer batch.
      LaneJobId := Server.Submit('/api/debug/job', '{"lane": "compute", "seconds": 30}');
      Doc := Post('variations', '{"session": "' + VariId + '", "batch": "b0001", "letter": "c"}');
      IsGood := (LaneJobId > 0) and (Doc <> nil) and (Doc.Get('id', '') = 'b0002') and
        (Doc.Get('root', 0) = 1) and (Doc.Objects['base'].Get('batch', '') = 'b0001') and
        (Doc.Objects['base'].Get('letter', '') = 'c') and (Doc.Get('first', '') = KindOfC) and
        (Doc.Arrays['items'].Objects[0].Get('kind', '') = KindOfC) and
        (Doc.Arrays['chain'].Count = 1) and (Doc.Arrays['chain'].Strings[0] = LabelOfC);
      QueuedId := QueuedTaskId(', variation ');
      Doc := Post('variations', '{"session": "' + VariId + '", "shuffle": 1}');
      IsGood := IsGood and (QueuedId > 0) and (Doc <> nil) and (Doc.Get('id', '') = 'b0003') and
        (Doc.Get('shuffle', 0) = 1) and Server.WaitJob(QueuedId, 'cancelled', 5000) and
        (JobStateOf(QueuedId) = 'cancelled superseded');
      Reply := Get('variations?session=' + VariId + '&batch=b0002');
      IsGood := IsGood and (Reply <> nil) and (Reply.Get('state', '') = 'stopped') and
        (Reply.Get('progress', '') = 'stopped (a newer batch was asked for)');
      // Stop in Activity on b0003's task waiting behind the busy lane stops the batch.
      QueuedId := QueuedTaskId(', variation ');
      IsGood := IsGood and (QueuedId > 0);
      if QueuedId > 0 then Server.Call('POST', '/api/jobs/' + IntToStr(QueuedId) + '/cancel', '{}');
      Server.Call('POST', '/api/jobs/' + IntToStr(LaneJobId) + '/cancel', '{}');
      Doc := WaitBatch('b0003');
      IsGood := IsGood and (Doc <> nil) and (Doc.Get('state', '') = 'stopped') and
        (Doc.Get('progress', '') = 'stopped (a task of this batch was stopped in Activity)') and
        Server.WaitJob(LaneJobId, 'cancelled', 60000);
      Reply := Get('variations?session=' + VariId);
      Words := '';
      if (Answer <> nil) and (Answer.Find('result') is TJSONArray) then
        for ItemPos := 0 to Answer.Arrays['result'].Count - 1 do
          Words := Words + Answer.Arrays['result'].Objects[ItemPos].Get('id', '') + ' ';
      Check(IsGood and (Words = 'b0003 b0002 b0001 '), 'studio: more like this of c is b0002 (base b0001/c,' +
        ' led by c''s kind, chain [c''s label]); a newer batch drops its waiting render (cancelled' +
        ' superseded) and marks it stopped; Stop on b0003''s (shuffle 1) waiting task stops that batch; the list' +
        ' is newest first: ' +
        Words);
      Codes := Server.Refusal(csStudio + 'variations', '{"session": "' + VariId + '", "shuffle": 1000}') +
        ', ' + Server.Refusal(csStudio + 'variations', '{"session": "' + VariId + '", "shuffle": "x"}') +
        ', ' + Server.Refusal(csStudio + 'variations', '{"session": "' + VariId + '", "batch": "b0001"}') +
        ', ' + Server.Refusal(csStudio + 'variations', '{"session": "' + VariId + '", "batch": "../x",' +
        ' "letter": "a"}') + ', ' + Server.Refusal(csStudio + 'variations', '{"session": "' + VariId +
        '", "batch": "b0001", "letter": "e"}') + ', ' + Server.Refusal(csStudio + 'variations',
        '{"session": "' + VariId + '", "batch": "b0009", "letter": "a"}') + ', ' + Server.Refusal(csStudio +
        'render', '{"session": "' + VariId + '", "variation": "b0001"}') + ', ' + Server.Refusal(csStudio +
        'variations/keep', '{"session": "' + VariId + '", "batch": "b0009", "letter": "a"}');
      Check(Codes = '400 shuffle_invalid, 400 shuffle_invalid, 400 letter_missing, 400 batch_invalid, 400' +
        ' letter_invalid, 404 batch_unknown, 400 variation_invalid, 404 batch_unknown', 'studio: variations' +
        ' refuse shuffle 1000 or text, more like this without a letter, a bad batch id, letter e, an' +
        ' unknown batch; render refuses "variation" without a letter; keep an unknown batch: ' + Codes);
      {$IFDEF UNIX}
      CleanupChecks;
      {$ENDIF}
    end;

    // variations.check_brief on three reports, against the original's answers (d809763; the loudness
    // title with the port's words, neuralsynthagent: "as a video plays it" without "at volume 0").
    procedure CheckBriefChecks;
    const
      csDoc0 = '{"facts":{"voice_share":0.4251,"bass_share":0.125,"highs_db":-17.5,"lufs":-28.04,"true_p' +
        'eak":-9.95},"findings":[{"topic":"voice range","level":"fix","text":"too much"},{"topic"' +
        ':"bass","level":"note","text":"a lot"},{"topic":"sections","level":"note","text":"the li' +
        'ft is flat"},{"topic":"sections","level":"fix","text":"the lift drops"},{"topic":"sectio' +
        'ns","level":"note","text":"the build is weak"},{"topic":"bass","level":"ok","text":"fine' +
        ' after all"}],"sections":[{"name":"intro"},{"name":"build","build_db":2.25},{"name":"lif' +
        't","lift_db":-0.04}],"key":"k0","verdict":"verdict 0","level":"fix","spectrogram":{"rows' +
        '":1}}';
      csBrief0 = '{"key":"k0","verdict":"verdict 0","level":"fix","headline":[{"name":"voice","value":"43 ' +
        '%","level":"fix","title":"share of the sound in the voice''s range (300 Hz-3 kHz); the l' +
        'oudest bar there must stay under the limit"},{"name":"bass","value":"12 %","level":"ok",' +
        '"title":"share of the power under 150 Hz"},{"name":"highs","value":"-18 dB","level":"ok"' +
        ',"title":"level above 5 kHz against the whole"},{"name":"build","value":"+2.2 dB","level' +
        '":"note","title":"the build: the build is weak"},{"name":"lift","value":"-0.0 dB","level' +
        '":"fix","title":"the lift: the lift is flat; the lift drops"},{"name":"loudness","value"' +
        ':"-28.0 LUFS","level":"ok","title":"integrated, as a video plays it; true pe' +
        'ak -9.9 dBTP"}],"fix":2,"note":3}';
      csDoc1 = '{"facts":{"voice_share":0.005,"bass_share":0.995,"highs_db":0.5,"lufs":-27.95,"true_peak' +
        '":-1.05},"findings":[],"sections":[],"key":"k1","verdict":"verdict 1","level":"ok","spec' +
        'trogram":{"rows":1}}';
      csBrief1 = '{"key":"k1","verdict":"verdict 1","level":"ok","headline":[{"name":"voice","value":"0 %"' +
        ',"level":"ok","title":"share of the sound in the voice''s range (300 Hz-3 kHz); the loud' +
        'est bar there must stay under the limit"},{"name":"bass","value":"100 %","level":"ok","t' +
        'itle":"share of the power under 150 Hz"},{"name":"highs","value":"0 dB","level":"ok","ti' +
        'tle":"level above 5 kHz against the whole"},{"name":"loudness","value":"-27.9 LUFS","lev' +
        'el":"ok","title":"integrated, as a video plays it; true peak -1.1 dBTP"}],"f' +
        'ix":0,"note":0}';
      csDoc2 = '{"facts":{"voice_share":0.2,"bass_share":0.3,"highs_db":-9.0,"lufs":-28.0,"true_peak":-3' +
        '.0},"findings":[{"topic":"highs","level":"fix","text":"harsh"},{"topic":"bass","level":"' +
        'fix","text":"boomy"}],"sections":[{"name":"a"},{"name":"b","lift_db":0.5}],"key":"k2","v' +
        'erdict":"verdict 2","level":"fix","spectrogram":{"rows":1}}';
      csBrief2 = '{"key":"k2","verdict":"verdict 2","level":"fix","headline":[{"name":"voice","value":"20 ' +
        '%","level":"ok","title":"share of the sound in the voice''s range (300 Hz-3 kHz); the lo' +
        'udest bar there must stay under the limit"},{"name":"bass","value":"30 %","level":"fix",' +
        '"title":"share of the power under 150 Hz"},{"name":"highs","value":"-9 dB","level":"fix"' +
        ',"title":"level above 5 kHz against the whole"},{"name":"lift","value":"+0.5 dB","level"' +
        ':"ok","title":"the b: "},{"name":"loudness","value":"-28.0 LUFS","level":"ok","title":"i' +
        'ntegrated, as a video plays it; true peak -3.0 dBTP"}],"fix":2,"note":0}';
      csDocs: array[0..2] of string = (csDoc0, csDoc1, csDoc2);
      csBriefs: array[0..2] of string = (csBrief0, csBrief1, csBrief2);
    var
      CasePos: integer;
      Doc, Brief, Expected: TJSONObject;
      Mismatches: string;
      HasImage: boolean;
    begin
      Mismatches := '';
      for CasePos := 0 to 2 do
      begin
        Doc := ParseJSONObject(csDocs[CasePos]);
        Expected := ParseJSONObject(csBriefs[CasePos]);
        Brief := nil;
        try
          Brief := SynthStudioCheckBrief(Doc);
          HasImage := Brief.Find('image') is TJSONObject;
          Brief.Delete('image');
          if not HasImage or (Brief.AsJSON <> Expected.AsJSON) then
            Mismatches := Mismatches + ' ' + IntToStr(CasePos) + ': ' + Brief.AsJSON;
        finally
          Brief.Free;
          Expected.Free;
          Doc.Free;
        end;
      end;
      Check(Mismatches = '', 'studio: check_brief of three reports equals the original''s (key,' +
        ' verdict, level, headline, fix and note counts; "image" holds the spectrogram''s facts);' +
        ' cases that differ:' + Mismatches);
    end;

  begin
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-studio-%d', [GetProcessID()]);
    SessionsDir := TempRoot + '/data/' + csWebUISynthSessionsFolder;
    Catalogue := TWebUICheckpointCatalogue.Create;
    Server := TGenerateTestServer.Create(ClientDir, TempRoot + '/data', Catalogue);
    SessionStore := TWebUISynthSessionStore.Create(SessionsDir);
    Answer := nil;
    try
      StudioFeature := TWebUISynthStudioFeature.Create(SessionStore, Server.Store);
      Server.Handler.AddFeature(StudioFeature);
      Server.Handler.AddFeature(TWebUIDebugFeature.Create);
      Server.Start(csWebUISynthRenderKind);
      Reply := Get('info');
      Check((Reply <> nil) and (Reply.Get('default_preset', '') = 'momentum') and
        (Reply.Get('audition_gain_db', 0.0) = 12.0),
        'studio: GET info names the default template and the +12 dB listening level');
      FreeAndNil(Answer);
      Answer := ParseJSONObject(Server.Call('GET', csStudio + 'presets', ''));
      IsRight := (Server.Code = 200) and (Answer <> nil) and
        (Answer.Find('result') is TJSONArray) and (Answer.Arrays['result'].Count = 17);
      if IsRight then
        for ItemPos := 0 to 16 do
          with Answer.Arrays['result'].Objects[ItemPos] do
            IsRight := IsRight and (Get('one_line', '') <> '') and
              (Length(Get('one_line', '')) <= 3 * csSynthStudioOneLineChars);
      Check(IsRight, 'studio: GET presets lists the 17 templates, each with its' +
        ' one-line description');
      ErrorCodes := Server.Refusal(csStudio + 'load', '{}') + ', ' +
        Server.Refusal(csStudio + 'load', '{"preset": "calm", "text": "{}"}') +
        ', ' + Server.Refusal(csStudio + 'load', '{"preset": "calmm"}') + ', ' +
        Server.Refusal(csStudio + 'load', '{"text": 5}') + ', ' +
        Server.Refusal(csStudio + 'load', '{"text": ' + Quoted(StringReplace(
        csStudioScore, '"tempo": 120', '"tempo": 400', [])) + '}');
      Check(ErrorCodes = '400 load_needs_one, 400 load_needs_one, 404' +
        ' preset_unknown, 400 text_invalid, 400 score_problems', 'studio: load' +
        ' refuses nothing to load, both a template and a text, an unknown' +
        ' template, a text that is a number and a score with problems: ' +
        ErrorCodes);
      Reply := Post('load', '{"text": ' + Quoted(csStudioScore) + '}');
      Session := SessionOf(Reply);
      if Session <> nil then Id := Session.Get('id', '');
      Versions := nil;
      if (Session <> nil) and (Session.Find('versions') is TJSONArray) then
        Versions := Session.Arrays['versions'];
      Check((Server.Code = 200) and (Session <> nil) and IsSynthSessionId(Id) and
        (Session.Get('current', 0) = 1) and (Versions <> nil) and
        (Versions.Count = 1) and (Versions.Objects[0].Get('origin', '') = 'text') and
        (Versions.Objects[0].Find('parent').JSONType = jtNull) and
        (CurrentOf(Reply) = 1) and (Length(Reply.Objects['score'].Get(
        'render_key', '')) = 20) and
        (FileBytes(SessionsDir + '/' + Id + '/versions/v0001.json') = csStudioScore) and
        FileExists(SessionsDir + '/' + Id + '/session.json'),
        'studio: load of a text makes a session whose version 1 (origin text, no' +
        ' parent) is the text as given, in versions/v0001.json');
      Reply := Post('validate', '{"text": ' + Quoted(StringReplace(csStudioScore,
        '"tempo": 120', '"tempo": 400', [])) + '}');
      Check((Reply <> nil) and not Reply.Get('ok', true) and
        (Pos('"place" : "tempo"', Reply.Arrays['problems'].AsJSON) > 0),
        'studio: validate of a bad score answers ok false and the problem at' +
        ' place "tempo", rendering nothing');
      Reply := Post('validate', '{"text": ' + Quoted(csStudioScore) + '}');
      Check((Reply <> nil) and Reply.Get('ok', false) and
        (Reply.Arrays['problems'].Count = 0), 'studio: validate of a good' +
        ' score answers ok true and no problems');
      Reply := Post('text', '{"session": "' + Id + '", "text": ' +
        Quoted('{"key": "A minr"') + '}');
      Check((Reply <> nil) and not Reply.Get('ok', true) and
        (Reply.Arrays['problems'].Count > 0) and
        not FileExists(SessionsDir + '/' + Id + '/versions/v0002.json'),
        'studio: text with problems answers ok false with the problems and' +
        ' writes no version');
      Reply := Post('text', '{"session": "' + Id + '", "text": ' +
        Quoted(csStudioScore) + '}');
      Check((Reply <> nil) and Reply.Get('unchanged', false) and
        (CurrentOf(Reply) = 1), 'studio: the same text again is unchanged');
      TypeTempo(100);
      Reply := TypeTempo(110);
      Session := SessionOf(Reply);
      Check((CurrentOf(Reply) = 3) and (Session <> nil) and
        Session.Get('can_undo', false) and not Session.Get('can_redo', true) and
        (Session.Arrays['versions'].Objects[2].Get('parent', 0) = 2) and
        (Session.Arrays['versions'].Objects[2].Get('origin', '') = 'edit'),
        'studio: two typed texts are versions 2 and 3 (origin edit, each the' +
        ' child of the one before); undo possible, redo not');
      IsRight := CurrentOf(Post('undo', '{"session": "' + Id + '"}')) = 2;
      IsRight := IsRight and (CurrentOf(Post('undo', '{"session": "' + Id + '"}')) = 1);
      IsRight := IsRight and (CurrentOf(Post('undo', '{"session": "' + Id + '"}')) = 1);
      Reply := Post('redo', '{"session": "' + Id + '"}');
      IsRight := IsRight and (CurrentOf(Reply) = 2) and
        SessionOf(Reply).Get('can_redo', false);
      Check(IsRight, 'studio: undo goes 3 -> 2 -> 1 and stops at the first' +
        ' version; redo goes back to 2 and can go on');
      Reply := TypeTempo(90);
      Session := SessionOf(Reply);
      IsRight := (CurrentOf(Reply) = 4) and (Session <> nil) and
        (Session.Arrays['versions'].Objects[3].Get('parent', 0) = 2) and
        not Session.Get('can_redo', true);
      IsRight := IsRight and (CurrentOf(Post('redo', '{"session": "' + Id + '"}')) = 4);
      IsRight := IsRight and (CurrentOf(Post('current', '{"session": "' + Id +
        '", "version": 3}')) = 3);
      IsRight := IsRight and (CurrentOf(Post('undo', '{"session": "' + Id + '"}')) = 2);
      Check(IsRight, 'studio: a text after an undo starts a branch (v4, child of' +
        ' v2), redo is forgotten; set current to v3, then undo goes to its parent v2');
      Reply := Post('version', '{"session": "' + Id + '", "version": 3,' +
        ' "label": "  the \t fast one ", "starred": true}');
      IsRight := (Reply <> nil) and (Reply.Find('session') is TJSONObject);
      if IsRight then
        with Reply.Objects['session'].Arrays['versions'].Objects[2] do
          IsRight := (Get('label', '') = 'the fast one') and Get('starred', false);
      Check(IsRight, 'studio: version renames v3 (spaces collapsed) and stars it');
      ErrorCodes := Server.Refusal(csStudio + 'version', '{"session": "' + Id +
        '", "version": 3, "label": "  "}') + ', ' + Server.Refusal(csStudio +
        'version', '{"session": "' + Id + '", "version": 3, "starred": "yes"}') +
        ', ' + Server.Refusal(csStudio + 'version', '{"session": "' + Id +
        '", "label": "x"}') + ', ' + Server.Refusal(csStudio + 'current',
        '{"session": "' + Id + '", "version": 9}') + ', ' + Server.Refusal(
        csStudio + 'current', '{"session": "' + Id + '", "version": "x"}') +
        ', ' + Server.Refusal(csStudio + 'current', '{"session": "' + Id +
        '", "version": 1.5}') + ', ' + Server.Refusal(csStudio + 'open',
        '{"session": "../x"}') + ', ' + Server.Refusal(csStudio + 'open',
        '{"session": "20260101-000000-abcd"}') + ', ' + Server.Refusal(csStudio +
        'undo', '{}') + ', ' + Server.Refusal(csStudio + 'validate', '{}') +
        ', ' + Server.Refusal(csStudio + 'text', '{"session": "' + Id + '"}');
      Check(ErrorCodes = '400 label_invalid, 400 starred_invalid, 400' +
        ' version_missing, 404 version_unknown, 400 version_invalid, 400' +
        ' version_invalid, 404 session_unknown, 404 session_unknown, 400' +
        ' session_missing, 400 text_missing, 400 text_missing', 'studio:' +
        ' refuses an empty name, a star that is not true or false, no version,' +
        ' an unknown version, a version as text or 1.5, a session id with a' +
        ' path in it, an unknown session, no session and no text: ' + ErrorCodes);
      Reply := Post('load', '{"preset": "calm", "title": "Second"}');
      SecondId := '';
      if SessionOf(Reply) <> nil then SecondId := SessionOf(Reply).Get('id', '');
      // Answer, which Reply points into, is replaced here.
      FreeAndNil(Answer);
      Answer := ParseJSONObject(Server.Call('GET', csStudio + 'sessions', ''));
      IsRight := (Answer <> nil) and (Answer.Find('result') is TJSONArray) and
        (Answer.Arrays['result'].Count = 2) and (SecondId <> Id) and
        (SecondId <> '');
      if IsRight then
        for ItemPos := 0 to 1 do
          with Answer.Arrays['result'].Objects[ItemPos] do
            if Get('id', '') = Id then
              IsRight := IsRight and (Get('versions', 0) = 4)
            else IsRight := IsRight and (Get('title', '') = 'Second') and
              (Get('preset', '') = 'calm') and (Get('versions', 0) = 1);
      Check(IsRight, 'studio: a template loads as a second session (title' +
        ' given); sessions lists both with their version counts');
      Reply := Post('open', '{"session": "' + Id + '"}');
      IsRight := (CurrentOf(Reply) = 2) and (Reply.Get('revision', 0) > 0);
      Body := '';
      if IsRight then Body := IntToStr(Reply.Get('revision', 0));
      Reply := Get('session?session=' + Id + '&since=' + Body);
      IsRight := IsRight and (Reply <> nil) and Reply.Get('unchanged', false);
      Reply := Get('session?session=' + Id + '&since=0');
      IsRight := IsRight and (CurrentOf(Reply) = 2);
      Reply := Get('score?session=' + Id + '&version=1');
      IsRight := IsRight and (Reply <> nil) and (Reply.Get('text', '') =
        csStudioScore);
      Check(IsRight, 'studio: open gives the session at v2; session?since= its' +
        ' revision is unchanged, an older one the state; score gives v1''s text');
      Server.Call('GET', csStudio + 'undo', '');
      IsRight := Server.Code = 405;
      Server.Call('POST', csStudio + 'nothing', '{}');
      Check(IsRight and (Server.Code = 404), 'studio: GET of a POST address is' +
        ' 405, an unknown address 404');
      ErrorCodes := Server.Refusal(csStudio + 'render', '{"session": "' + Id +
        '", "mute": "kick"}') + ', ' + Server.Refusal(csStudio + 'render',
        '{"session": "' + Id + '", "narration": true}') + ', ' +
        Server.Refusal(csStudio + 'render', '{"session": "' + Id +
        '", "variation": "b0001/a"}') + ', ' + Server.Refusal(csStudio + 'render',
        '{"session": "' + Id + '", "section": "c"}') + ', ' +
        Server.Refusal(csStudio + 'render', '{"session": "' + Id + '", "version": 7}');
      Check(ErrorCodes = '400 mute_invalid, 400 narration_not_available,' +
        ' 404 batch_unknown, 400 section_unknown, 404 version_unknown',
        'studio: render refuses a mute that is not a list, narration, a variation of no batch,' +
        ' an unknown section and an unknown version: ' + ErrorCodes);
      // Render v1: a task, then the same request answers from the cache.
      Reply := Post('render', '{"session": "' + Id + '", "version": 1}');
      JobId := -1;
      if (Reply <> nil) and (Reply.Find('job') is TJSONObject) then
        JobId := Reply.Objects['job'].Get('id', -1);
      Key := '';
      if Reply <> nil then Key := Reply.Get('key', '');
      IsDone := (JobId > 0) and not Reply.Get('cached', true) and
        Server.WaitJob(JobId, 'done', 120000);
      Check(IsDone and (Server.OutputOfJob() <> nil) and
        (Server.OutputOfJob().Get('kind', '') = csWebUISynthRenderKind) and
        (Server.OutputOfJob().Get('listen_url', '') <> ''),
        'studio: render of v1 is a task in the compute lane that makes an' +
        ' output of kind synth_render with its listening WAV');
      Reply := Post('render', '{"session": "' + Id + '", "version": 1}');
      Url := '';
      if Reply <> nil then Url := Reply.Get('url', '');
      Check((Reply <> nil) and Reply.Get('cached', false) and
        (Reply.Find('job').JSONType = jtNull) and (Reply.Get('key', '') = Key) and
        (Copy(Server.Call('GET', Url, ''), 1, 4) = 'RIFF') and
        (Reply.Find('check') = nil),
        'studio: render of the unchanged v1 again answers from the cache with no' +
        ' new task (its WAV; the check is asked for apart)');
      // Task S12: the meters and the mix gain; a mute mixes the kept stems now, with no task.
      IsRight := (Reply <> nil) and (Reply.Find('mix_gain') is TJSONNumber) and
        (Reply.Find('meters') is TJSONObject) and
        (Reply.Objects['meters'].Find('kick') is TJSONArray) and
        (Reply.Objects['meters'].Arrays['kick'].Count = (Reply.Get('samples', 0) + 2399) div 2400) and
        (Abs(Reply.Get('meter_seconds', 0.0) - 0.05) < 1e-12);
      Check(IsRight, 'studio: a render answers mix_gain and per-track meters every 50 ms');
      Reply := Post('render', '{"session": "' + Id + '", "version": 1, "mute":' +
        ' ["kick", "nope"]}');
      IsRight := (Reply <> nil) and Reply.Get('cached', false) and
        (Reply.Find('job').JSONType = jtNull) and (Reply.Find('timing') is TJSONObject) and
        (Reply.Find('muted') is TJSONArray) and (Reply.Arrays['muted'].AsJSON = '["kick"]') and
        (Pos('.m', Reply.Get('url', '')) > 0) and (Reply.Get('url', '') <> Url);
      if IsRight then
      begin
        Body := Server.Call('GET', Reply.Get('url', ''), '');
        // The only track muted: the listening mix is the piece's length in silence.
        IsRight := (Copy(Body, 1, 4) = 'RIFF') and (Length(Body) = 44 + 4 *
          Reply.Get('samples', 0)) and (Body = Copy(Body, 1, 44) + StringOfChar(#0,
          Length(Body) - 44));
      end;
      Check(IsRight, 'studio: render with mute ["kick", "nope"] mixes the kept stems' +
        ' at once (no task; unknown names left out): silence of the piece''s length');
      Reply := Post('render', '{"session": "' + Id + '", "version": 1, "mute":' +
        ' ["kick"]}');
      Check((Reply <> nil) and Reply.Get('cached', false) and
        (Reply.Find('timing') = nil) and (Pos('.m', Reply.Get('url', '')) > 0),
        'studio: the same mute again answers the listening mix already made');
      Reindented := StringReplace(StringReplace(csStudioScore, ', ', ','#10'    ',
        [rfReplaceAll]), '{"key"', '{'#10'  "key"', []);
      Reply := Post('text', '{"session": "' + Id + '", "version": 1, "text": ' +
        Quoted(Reindented) + '}');
      IsRight := CurrentOf(Reply) = 5;
      Reply := Post('render', '{"session": "' + Id + '"}');
      Check(IsRight and (Reply <> nil) and Reply.Get('cached', false) and
        (Reply.Get('version', 0) = 5) and (Reply.Get('key', '') = Key),
        'studio: the score re-indented is a new version (v5) with the same' +
        ' render key, answered from the cache');
      Reply := Post('render', '{"session": "' + Id + '", "version": 1,' +
        ' "section": "b"}');
      IsRight := (Reply <> nil) and (Reply.Find('section') is TJSONObject);
      if IsRight then
      begin
        Body := Server.Call('GET', Reply.Get('url', ''), '');
        IsRight := (Pos('.s2.listen.wav', Reply.Get('url', '')) > 0) and
          (Reply.Objects['section'].Get('start', 0.0) = 2.0) and
          (Copy(Body, 1, 4) = 'RIFF') and (Length(Body) = 44 + 2 * 48000 * 4);
      end;
      Check(IsRight, 'studio: render of section b gives its cut of the' +
        ' listening WAV (from 2 s, the last 2 s of the piece)');
      // Newest request wins: with the lane busy, a session's older waiting
      // render is dropped unless another session waits on it.
      DebugJobId := Server.Submit('/api/debug/job', '{"lane": "compute",' +
        ' "seconds": 30}');
      OlderJobId := RenderJobId(Post('render', '{"session": "' + Id +
        '", "version": 2}'));
      Reply := Post('load', '{"text": ' + Quoted(StringReplace(csStudioScore,
        '"tempo": 120', '"tempo": 100', [])) + '}');
      ThirdId := '';
      if SessionOf(Reply) <> nil then ThirdId := SessionOf(Reply).Get('id', '');
      SharedJobId := RenderJobId(Post('render', '{"session": "' + ThirdId + '"}'));
      NewerJobId := RenderJobId(Post('render', '{"session": "' + Id +
        '", "version": 3}'));
      IsRight := (DebugJobId > 0) and (OlderJobId > 0) and (NewerJobId > 0) and
        (OlderJobId <> NewerJobId) and (SharedJobId = OlderJobId) and
        (JobStateOf(OlderJobId) = 'queued');
      Check(IsRight, 'studio: two sessions asking for one score share its task;' +
        ' a newer render of the first leaves it waiting for the second');
      Reply := Post('render', '{"session": "' + Id + '", "version": 1}');
      IsRight := (Reply <> nil) and Reply.Get('cached', false) and
        Server.WaitJob(NewerJobId, 'cancelled', 5000) and
        (JobStateOf(NewerJobId) = 'cancelled superseded');
      Check(IsRight, 'studio: a newer render answered from the cache drops the' +
        ' session''s render still waiting, marked superseded');
      Post('text', '{"session": "' + ThirdId + '", "text": ' +
        Quoted(csStudioScore) + '}');
      Reply := Post('render', '{"session": "' + ThirdId + '"}');
      IsRight := (Reply <> nil) and Reply.Get('cached', false) and
        Server.WaitJob(OlderJobId, 'cancelled', 5000) and
        (JobStateOf(OlderJobId) = 'cancelled superseded');
      Server.Call('POST', '/api/jobs/' + IntToStr(DebugJobId) + '/cancel', '{}');
      IsRight := IsRight and Server.WaitJob(DebugJobId, 'cancelled', 60000) and
        (JobStateOf(DebugJobId) = 'cancelled');
      Check(IsRight, 'studio: when its last waiting session leaves, the shared' +
        ' render is dropped too; a task stopped with Stop is not superseded');
      // Files left by a failed write and session.json files this server did not write.
      SaveTextFile(SessionsDir + '/' + Id + '/versions/v0006.json', 'left over');
      Reply := TypeTempo(130);
      IsRight := (CurrentOf(Reply) = 6) and (Pos('"tempo": 130', Reply.Objects['score'].Get('text', '')) > 0) and
        (FileBytes(SessionsDir + '/' + Id + '/versions/v0006.json') = 'left over');
      Post('version', '{"session": "' + Id + '", "version": 6, "starred": true}');
      IsRight := IsRight and (Pos('"tempo": 130', FileBytes(
        SessionsDir + '/' + Id + '/versions/v0006.json')) > 0);
      Check(IsRight, 'studio: the draft ignores a leftover file and starring the draft writes its score');
      PlantSession('20260101-000000-aaa1', 'not json');
      PlantSession('20260101-000000-aaa2', '{"format": 1, "id":' +
        ' "20260101-000000-aaa2", "created": "x", "preset": null, "title": "t",' +
        ' "current": 9, "versions": [], "redo": [], "revision": 1}');
      PlantSession('20260101-000000-aaa3', '{"format": 1, "id":' +
        ' "20260101-000000-aaa3", "created": "x", "preset": null, "title": "t",' +
        ' "current": 1, "versions": [{"number": 1e30, "parent": null,' +
        ' "origin": "text", "label": "l", "created": "x", "starred": false}],' +
        ' "redo": [], "revision": 1}');
      ErrorCodes := Server.Refusal(csStudio + 'open',
        '{"session": "20260101-000000-aaa1"}') + ', ' + Server.Refusal(csStudio +
        'open', '{"session": "20260101-000000-aaa2"}') + ', ' + Server.Refusal(
        csStudio + 'text', '{"session": "20260101-000000-aaa3", "text": ' +
        Quoted(csStudioScore) + '}') + ', ' + Server.Refusal(csStudio + 'load',
        '{"preset": "calm", "title": "' + StringOfChar('t', 121) + '"}');
      Check(ErrorCodes = '500 session_unreadable, 500 session_unreadable, 500' +
        ' session_unreadable, 400 title_invalid', 'studio: a session.json that' +
        ' is not JSON, one whose current names no version and one with a version' +
        ' number out of range are unreadable; a title of 121 characters is' +
        ' refused: ' + ErrorCodes);
      // Task S10: the outline, the edit operations and the patch catalogue.
      Reply := Post('load', '{"preset": "momentum"}');
      EditId := '';
      if SessionOf(Reply) <> nil then EditId := SessionOf(Reply).Get('id', '');
      IsRight := (Reply <> nil) and (Reply.Find('score') is TJSONObject) and
        (Reply.Objects['score'].Find('outline') is TJSONObject);
      if IsRight then
        with Reply.Objects['score'].Objects['outline'] do
          IsRight := (Arrays['sections'].Count = 2) and (Arrays['tracks'].Count = 7) and
            (Objects['progression'].Arrays['chords'].Objects[0].Get('numeral', '') =
            'i(add9)') and (Arrays['sections'].Objects[1].Get('first_bar', 0) = 23) and
            (Get('steps_per_bar', 0) = 16);
      Check(IsRight, 'studio: the momentum template''s score has its outline (2' +
        ' sections, 7 tracks, first chord i(add9), the turn from bar 23)');
      Reply := Post('validate', '{"text": ' + Quoted(csStudioScore) + '}');
      Check((Reply <> nil) and (Reply.Find('outline') is TJSONObject) and
        (Reply.Objects['outline'].Arrays['tracks'].Objects[0].Get('steps', '') =
        'x... x... x... x...'), 'studio: validate answers the outline');
      Reply := Get('patches');
      IsRight := (Reply <> nil) and (Reply.Find('instruments') is TJSONArray) and
        (Reply.Arrays['instruments'].Count = 44) and
        (Reply.Arrays['effects'].Count > 0) and
        (Reply.Arrays['instruments'].Objects[0].Get('group', '') = 'drums');
      if IsRight then
        for ItemPos := 0 to 43 do
          with Reply.Arrays['instruments'].Objects[ItemPos] do
            if Get('name', '') = 'pad' then
              IsRight := IsRight and (Objects['settings'].Objects['tone'].Get('unit',
                '') = 'Hz') and (Objects['settings'].Objects['tone'].Get('scale',
                '') = 'log');
      Check(IsRight, 'studio: GET patches lists the 44 instruments (drums first)' +
        ' and the effects; pad''s tone is in Hz on a log slider');
      Reply := Post('edit', '{"session": "' + EditId + '", "ops": [{"op": "set",' +
        ' "path": "tempo", "value": 100}]}');
      Session := SessionOf(Reply);
      IsRight := (CurrentOf(Reply) = 2) and (Session <> nil) and
        (Session.Arrays['versions'].Objects[1].Get('origin', '') = 'edit') and
        (Session.Arrays['versions'].Objects[1].Get('label', '') = 'tempo 100') and
        (Session.Arrays['versions'].Objects[1].Get('parent', 0) = 1) and
        (Reply.Objects['score'].Objects['outline'].Get('tempo', 0) = 100) and
        (Pos('"tempo": 100,', Reply.Objects['score'].Get('text', '')) > 0) and
        Session.Arrays['versions'].Objects[1].Get('draft', false) and
        (Session.Arrays['versions'].Objects[1].Find('text') = nil) and
        not FileExists(SessionsDir + '/' + EditId + '/versions/v0002.json');
      Check(IsRight, 'studio: edit set tempo saves a draft with the score''s layout and returns only metadata' +
        ' in session.versions');
      Reply := Post('edit', '{"session": "' + EditId + '", "ops": [{"op":' +
        ' "add_track", "instrument": "hat"}, {"op": "delete_track", "name": "riser"},' +
        ' {"op": "rename_section", "name": "turn", "to": "ending"}, {"op":' +
        ' "add_section", "after": 0, "name": "bridge", "bars": 2}, {"op":' +
        ' "remove_section", "name": "bridge"}]}');
      IsRight := (CurrentOf(Reply) = 3) and (Reply.Find('labels') is TJSONArray) and
        (Reply.Arrays['labels'].Count = 5) and
        (Reply.Arrays['labels'].Strings[0] = '+ track hat_2 (hat)');
      if IsRight then
        with Reply.Objects['score'].Objects['outline'] do
          IsRight := (Arrays['tracks'].Count = 7) and
            (Arrays['sections'].Objects[1].Get('name', '') = 'ending') and
            (Arrays['sections'].Count = 2);
      Check(IsRight, 'studio: edit adds and deletes a track, renames, adds and' +
        ' removes a section in one version (v3, five labels)');
      Reply := Post('edit', '{"session": "' + EditId + '", "label": "brighter",' +
        ' "ops": [{"op": "change_instrument", "track": "ostinato", "instrument":' +
        ' "bell"}, {"op": "play_mode", "track": "pad", "mode": "steps"}, {"op":' +
        ' "section_plays", "track": "kick", "section": "ending", "plays": false}]}');
      Session := SessionOf(Reply);
      IsRight := (CurrentOf(Reply) = 4) and (Session <> nil) and
        (Session.Arrays['versions'].Objects[3].Get('label', '') = 'brighter') and
        (Reply.Find('edit_notes') is TJSONArray) and
        (Reply.Arrays['edit_notes'].Strings[0] = 'keeps tone, ring');
      Check(IsRight, 'studio: edit changes an instrument (its notes answered), a' +
        ' play mode and where a track plays, named by the label given');
      Reply := Post('edit', '{"session": "' + EditId + '", "dry_run": true, "ops":' +
        ' [{"op": "set", "path": "tempo", "value": 90}]}');
      IsRight := (Reply <> nil) and Reply.Get('ok', false) and
        (Pos('"tempo": 90,', Reply.Get('text', '')) > 0) and
        (Reply.Objects['outline'].Get('tempo', 0) = 90) and
        not FileExists(SessionsDir + '/' + EditId + '/versions/v0005.json');
      Reply := Post('edit', '{"session": "' + EditId + '", "ops": [{"op": "set",' +
        ' "path": "tempo", "value": 400}]}');
      IsRight := IsRight and (Reply <> nil) and not Reply.Get('ok', true) and
        (Pos('"place" : "tempo"', Reply.Arrays['problems'].AsJSON) > 0) and
        (Reply.Find('outline').JSONType = jtNull) and
        not FileExists(SessionsDir + '/' + EditId + '/versions/v0005.json');
      Reply := Post('edit', '{"session": "' + EditId + '", "ops": [{"op": "set",' +
        ' "path": "tracks.kick.volume", "value": 100000000000000000000}]}');
      IsRight := IsRight and (Reply <> nil) and not Reply.Get('ok', true) and
        (Pos('100000000000000000000 is out of range', Reply.Arrays['problems'].AsJSON) > 0);
      Reply := Post('edit', '{"session": "' + EditId + '", "ops": [{"op": "set",' +
        ' "path": "tempo", "value": 100}]}');
      IsRight := IsRight and (Reply <> nil) and Reply.Get('unchanged', false) and
        (CurrentOf(Reply) = 4);
      Check(IsRight, 'studio: a dry run answers the text and outline and writes' +
        ' nothing; a result with problems answers them and writes nothing (a' +
        ' number beyond 64 bits keeps its digits); the same score is unchanged');
      Reply := Post('edit', '{"session": "' + EditId + '", "version": 2, "ops":' +
        ' [{"op": "set", "path": "tempo", "value": 110}]}');
      Session := SessionOf(Reply);
      Check((CurrentOf(Reply) = 5) and (Session <> nil) and
        (Session.Arrays['versions'].Objects[4].Get('parent', 0) = 2) and
        (Reply.Objects['score'].Objects['outline'].Get('tempo', 0) = 110) and
        (Pos('"tempo": 110,', Reply.Objects['score'].Get('text', '')) > 0) and
        not FileExists(SessionsDir + '/' + EditId + '/versions/v0005.json'), 'studio: edit of version 2 while 4 is' +
        ' current makes version 5, a child of 2, and current');
      ErrorCodes := Server.Refusal(csStudio + 'edit', '{"session": "' + EditId +
        '", "ops": [{"op": "delete", "path": "tracks.nope"}]}') + ', ' +
        Server.Refusal(csStudio + 'edit', '{"session": "' + EditId +
        '", "ops": {"op": "set"}}') + ', ' + Server.Refusal(csStudio + 'edit',
        '{"session": "' + EditId + '", "ops": []}') + ', ' + Server.Refusal(
        csStudio + 'edit', '{"session": "' + EditId + '", "ops": [{"op":' +
        ' "change_instrument", "track": "pad", "instrument": "bel"}]}');
      Body := '';
      for ItemPos := 0 to csSynthMaxEditOps do
        Body := Body + ', {"op": "set", "path": "tempo", "value": 100}';
      ErrorCodes := ErrorCodes + ', ' + Server.Refusal(csStudio + 'edit',
        '{"session": "' + EditId + '", "ops": [' + Copy(Body, 3, MaxInt) + ']}');
      Check(ErrorCodes = '400 edit_refused, 400 ops_invalid, 400 ops_invalid, 400' +
        ' edit_refused, 400 ops_invalid', 'studio: edit refuses a path with nothing' +
        ' there, ops that are not a list or an empty list, an unknown instrument,' +
        ' 1001 ops: ' + ErrorCodes);
      // Task S12: a muted mix whose stems are no longer kept is a task on the lane that
      // renders them; its WAV equals the mix made at once from kept stems.
      Reply := Post('load', '{"text": ' + Quoted(StringReplace(csStudioScore, '}}}',
        '}, "kick2": {"instrument": "kick", "steps": "..x. ..x. ..x. ..x."}}}', [])) + '}');
      Session := SessionOf(Reply);
      SecondId := '';
      if Session <> nil then SecondId := Session.Get('id', '');
      Reply := Post('render', '{"session": "' + SecondId + '"}');
      JobId := RenderJobId(Reply);
      IsDone := (JobId > 0) and Server.WaitJob(JobId, 'done', 120000);
      Reply := Post('render', '{"session": "' + SecondId + '", "mute": ["kick2"]}');
      IsRight := IsDone and (Reply <> nil) and Reply.Get('cached', false) and
        (Reply.Find('timing') is TJSONObject) and (Reply.Find('output') is TJSONObject);
      Url := '';
      Body := '';
      if IsRight then
      begin
        Url := Reply.Get('url', '');
        Body := Server.Call('GET', Url, '');
        // The mix file away and every stem dropped, as after a restart.
        IsRight := DeleteFile(ExtractFilePath(Server.Store.ItemFileName(
          csWebUISynthRenderKind, Reply.Objects['output'].Get('id', ''), 'wav')) +
          Copy(Url, LastDelimiter('/', Url) + 1, MaxInt));
        StudioFeature.Stems.MakeRoom(StudioFeature.Stems.Budget, nil);
      end;
      Reply := Post('render', '{"session": "' + SecondId + '", "mute": ["kick2"]}');
      JobId := RenderJobId(Reply);
      IsDone := IsRight and (JobId > 0) and not Reply.Get('cached', true) and
        Server.WaitJob(JobId, 'done', 120000);
      Reply := Post('render', '{"session": "' + SecondId + '", "mute": ["kick2"]}');
      Check(IsDone and (Reply <> nil) and Reply.Get('cached', false) and
        (Reply.Get('url', '') = Url) and (Copy(Body, 1, 4) = 'RIFF') and
        (Server.Call('GET', Url, '') = Body), 'studio: with the stems gone a muted' +
        ' render is a task that renders them; its listening mix equals the one' +
        ' made from kept stems');
      // Task S13: the check of a version as a task, kept; its advice applied as a version.
      Reply := Post('load', '{"text": ' + Quoted(csHarshScore) + '}');
      Session := SessionOf(Reply);
      ThirdId := '';
      if Session <> nil then ThirdId := Session.Get('id', '');
      Reply := Post('check', '{"session": "' + ThirdId + '"}');
      JobId := -1;
      if (Reply <> nil) and (Reply.Get('status', '') = 'pending') and (Reply.Find('job') is TJSONObject) then
        JobId := Reply.Objects['job'].Get('id', -1);
      IsDone := (JobId > 0) and Server.WaitJob(JobId, 'done', 120000);
      Reply := Post('check', '{"session": "' + ThirdId + '"}');
      CheckKey := '';
      EditId := '';
      HighsDb := 0;
      IsRight := IsDone and (Reply <> nil) and (Reply.Get('status', '') = 'done') and
        (Reply.Get('version', 0) = 1) and (Reply.Find('spectrogram') is TJSONObject) and
        (Reply.Find('findings') is TJSONArray) and (Reply.Find('facts') is TJSONObject);
      if IsRight then
      begin
        CheckKey := Reply.Get('key', '');
        HighsDb := Reply.Objects['facts'].Get('highs_db', 0.0);
        for ItemPos := 0 to Reply.Arrays['findings'].Count - 1 do
          with Reply.Arrays['findings'].Objects[ItemPos] do
            if (Get('topic', '') = 'highs') and (Find('edits') is TJSONArray) and
              (Arrays['edits'].Count > 0) and (Arrays['edits'].Objects[0].Get('label', '') =
              'master lowpass down to 6000 Hz') then
              EditId := Arrays['edits'].Objects[0].Get('id', '');
        Body := IntToStr(Reply.Objects['spectrogram'].Get('rows', 0) *
          Reply.Objects['spectrogram'].Get('columns', 0));
        Reply := Get('spectrogram?session=' + ThirdId + '&key=' + CheckKey);
        IsRight := (EditId <> '') and (Reply <> nil) and (Length(Reply.Get('levels', '')) =
          4 * ((StrToInt(Body) + 2) div 3));
      end;
      Check(IsRight, 'studio: check of v1 is a task, then answered kept: the highs' +
        ' finding carries the edit "master lowpass down to 6000 Hz"; spectrogram' +
        ' gives rows x columns levels');
      Reply := Post('check/apply', '{"session": "' + ThirdId + '", "version": 1,' +
        ' "key": "' + CheckKey + '", "edit": "' + EditId + '"}');
      Session := SessionOf(Reply);
      IsRight := (CurrentOf(Reply) = 2) and (Session <> nil) and
        (Session.Arrays['versions'].Count = 2) and
        (Session.Arrays['versions'].Objects[1].Get('origin', '') = 'check') and
        (Session.Arrays['versions'].Objects[1].Get('label', '') =
        'check: master lowpass down to 6000 Hz') and
        (Pos('"lowpass": 6000', Reply.Objects['score'].Get('text', '')) > 0);
      ErrorCodes := Server.Refusal(csStudio + 'check/apply', '{"session": "' + ThirdId +
        '", "version": 2, "key": "' + CheckKey + '", "edit": "' + EditId + '"}');
      Check(IsRight and (ErrorCodes = '409 check_stale'), 'studio: check/apply makes v2' +
        ' (origin check, label "check: master lowpass down to 6000 Hz", master lowpass' +
        ' 6000); the same advice on v2 is 409 check_stale: ' + ErrorCodes);
      Reply := Post('check', '{"session": "' + ThirdId + '"}');
      JobId := -1;
      if (Reply <> nil) and (Reply.Find('job') is TJSONObject) then
        JobId := Reply.Objects['job'].Get('id', -1);
      IsDone := (JobId > 0) and Server.WaitJob(JobId, 'done', 120000);
      Reply := Post('check', '{"session": "' + ThirdId + '"}');
      IsRight := IsDone and (Reply <> nil) and (Reply.Get('version', 0) = 2) and
        (Reply.Find('facts') is TJSONObject) and (Reply.Find('findings') is TJSONArray) and
        (Reply.Objects['facts'].Get('highs_db', 0.0) < HighsDb - 1);
      if IsRight then
        for ItemPos := 0 to Reply.Arrays['findings'].Count - 1 do
          with Reply.Arrays['findings'].Objects[ItemPos] do
            if (Get('topic', '') = 'highs') and (Pos('master', Arrays['fixes'].AsJSON) > 0) then
              IsRight := false;
      Check(IsRight, 'studio: the check of v2 shows what the advice did: the highs' +
        ' more than 1 dB lower, no master lowpass advice');
      // Task S14: exports of a rendered version (the second session's v1, a 4 s loop); the
      // score file first, so that it is the session's first save (no exports folder yet).
      Reply := Post('export', '{"session": "' + SecondId + '", "format": "json"}');
      Reindented := '';
      if Reply <> nil then Reindented := Server.Call('GET', Reply.Get('url', ''), '');
      IsRight := (Reply <> nil) and (Reply.Get('name', '') = 'untitled-v1.json') and
        (Pos('"kick2"', Reindented) > 0);
      Reply := Post('export', '{"session": "' + SecondId + '", "format": "wav", "length":' +
        ' "loops", "count": 3, "level": "listening"}');
      Body := '';
      IsRight := IsRight and (Reply <> nil) and (Reply.Get('samples', 0) = 3 * 192000) and
        (Reply.Get('name', '') = 'untitled-v1-3loops-listening.wav') and
        (Reply.Get('true_peak', 0.0) <= -1.0);
      if IsRight then Body := Server.Call('GET', Reply.Get('url', ''), '');
      IsRight := IsRight and (Server.Code = 200) and (Copy(Body, 1, 4) = 'RIFF') and
        (Length(Body) = 44 + 3 * 192000 * 4) and (LEtoN(PLongWord(@Body[41])^) = 3 * 192000 * 4);
      ErrorCodes := Server.Refusal(csStudio + 'export', '{"session": "' + SecondId +
        '", "format": "wav", "length": "loops", "count": 65}') + ', ' +
        Server.Refusal(csStudio + 'export', '{"session": "' + SecondId + '", "format": "yaml"}') +
        ', ' + Server.Refusal(csStudio + 'export', '{"session": "' + SecondId +
        '", "format": "mp3"}') + ', ' + Server.Refusal(csStudio + 'export', '{"session": "' +
        ThirdId + '", "format": "wav"}');
      Check(IsRight and (ErrorCodes = '400 export_refused, 400 format_invalid, 409' +
        ' ffmpeg_missing, 409 render_missing'), 'studio: the score file, the session''s first save, is the' +
        ' version''s text; export of 3 loops at the listening level is a WAV of 3 passes (header' +
        ' and length), true peak at most -1 dBTP; refused: 65 loops, yaml, MP3 without ffmpeg, no render: ' +
        ErrorCodes);
      // MIDI of a version without a render; then the same version with a tempo out of range.
      Reply := Post('load', '{"text": ' + Quoted(csStudioScore) + '}');
      Session := SessionOf(Reply);
      EditId := '';
      if Session <> nil then EditId := Session.Get('id', '');
      ExportBytes := -1;
      Reply := Get('storage');
      if Reply <> nil then ExportBytes := Reply.Get('export_bytes', int64(-1));
      Reply := Post('export', '{"session": "' + EditId + '", "format": "mid"}');
      IsRight := (Reply <> nil) and (Reply.Get('name', '') = 'untitled-v1.mid') and
        (Reply.Get('format', '') = 'mid') and (Reply.Get('version', 0) = 1);
      Body := '';
      if IsRight then Body := Server.Call('GET', Reply.Get('url', ''), '');
      IsRight := IsRight and (Server.Code = 200) and (Copy(Body, 1, 8) = 'MThd'#0#0#0#6) and
        (Pos('content-type: audio/midi', LowerCase(Server.Headers)) > 0) and
        (Pos('filename="untitled-v1.mid"', Server.Headers) > 0);
      Reply := Get('storage');
      IsRight := IsRight and (Reply <> nil) and (ExportBytes >= 0) and
        (Reply.Get('export_bytes', int64(-1)) = ExportBytes + Length(Body));
      ErrorCodes := Server.Refusal(csStudio + 'export', '{"session": "' + EditId +
        '", "version": 1, "format": "mid", "mix": "listening", "mute": ["kick"]}');
      SaveTextFile(SessionsDir + '/' + EditId + '/versions/v0001.json',
        StringReplace(csStudioScore, '"tempo": 120', '"tempo": 9999', []));
      ErrorCodes := ErrorCodes + ', ' + Server.Refusal(csStudio + 'export', '{"session": "' +
        EditId + '", "format": "mid"}') + ', ' + Server.Refusal(csStudio + 'export',
        '{"session": "' + EditId + '", "format": "json"}');
      Check(IsRight and (ErrorCodes = '400 mix_invalid, 400 score_problems, 200'), 'studio: export' +
        ' of a MIDI file without a render or ffmpeg (header, name, content type), counted in the storage' +
        ' totals; refused: a listening mix, a score with problems (its JSON is still saved): ' + ErrorCodes);
      // Task S15: listening notes pinned, edited, followed across a version, deleted.
      Reply := Post('load', '{"text": ' + Quoted(csStudioScore) + '}');
      Session := SessionOf(Reply);
      EditId := '';
      if Session <> nil then EditId := Session.Get('id', '');
      Reply := Post('notes', '{"session": "' + EditId + '", "seconds": 2.5, "text": "  this ' +
        '  part drags "}');
      IsRight := (Reply <> nil) and (Reply.Get('note', '') = 'n1') and
        (Reply.Arrays['notes'].Count = 1) and
        (Reply.Arrays['notes'].Objects[0].Get('text', '') = 'this part drags') and
        (Reply.Arrays['notes'].Objects[0].Objects['at'].Get('bar', 0) = 2) and
        (Reply.Arrays['notes'].Objects[0].Objects['at'].Get('beat', 0) = 2) and
        (Reply.Arrays['notes'].Objects[0].Objects['at'].Get('section', '') = 'b') and
        (Pos('"id" : "n1"', FileBytes(SessionsDir + '/' + EditId + '/notes.json')) > 0) and
        not FileExists(SessionsDir + '/' + EditId + '/notes.json.part');
      Reply := Post('notes/update', '{"session": "' + EditId + '", "id": "n1", "text":' +
        ' "love this bell", "status": "resolved"}');
      IsRight := IsRight and (Reply <> nil) and
        (Reply.Arrays['notes'].Objects[0].Get('text', '') = 'love this bell') and
        (Reply.Arrays['notes'].Objects[0].Get('status', '') = 'resolved');
      Reply := Post('text', '{"session": "' + EditId + '", "text": ' + Quoted(StringReplace(
        csStudioScore, '"name": "a", "bars": 1', '"name": "a", "bars": 2', [])) + '}');
      IsRight := IsRight and (CurrentOf(Reply) = 2) and
        (Reply.Arrays['notes'].Objects[0].Objects['at'].Get('bar', 0) = 3) and
        (Reply.Arrays['notes'].Objects[0].Objects['at'].Get('moved', '') =
        'was bar 2 on v1; the sections before it changed length');
      Reply := Post('notes/update', '{"session": "' + EditId + '", "id": "n1", "delete": true}');
      Check(IsRight and (Reply <> nil) and (Reply.Arrays['notes'].Count = 0), 'studio: a note' +
        ' pinned at 2.5 s is bar 2, beat 2 of b in notes.json; its words and status change;' +
        ' with a 2-bar a it is bar 3 ("was bar 2 on v1; ..."); deleted');
      Body := '';
      for ItemPos := 1 to csSynthStudioNoteMaxChars + 1 do Body := Body + 'x';
      ErrorCodes := Server.Refusal(csStudio + 'notes', '{"session": "' + EditId +
        '", "seconds": 1, "text": "   "}') + ', ' + Server.Refusal(csStudio + 'notes',
        '{"session": "' + EditId + '", "seconds": 1, "text": "' + Body + '"}') + ', ' +
        Server.Refusal(csStudio + 'notes', '{"session": "' + EditId + '", "seconds": "x",' +
        ' "text": "a"}') + ', ' + Server.Refusal(csStudio + 'notes', '{"session": "' +
        EditId + '", "text": "a"}') + ', ' + Server.Refusal(csStudio + 'notes/update',
        '{"session": "' + EditId + '", "id": "n1", "text": "a"}') + ', ' +
        Server.Refusal(csStudio + 'notes/update', '{"session": "' + EditId + '", "id": "n1",' +
        ' "status": "done"}');
      Check(ErrorCodes = '400 note_invalid, 400 note_invalid, 400 seconds_invalid, 400' +
        ' seconds_missing, 404 note_unknown, 400 status_invalid', 'studio: notes refuse empty' +
        ' words, 501 characters, seconds not a number or missing, an unknown note, an unknown' +
        ' status: ' + ErrorCodes);
      ErrorCodes := Server.Refusal(csStudio + 'notes/update', '{"session": "' + EditId +
        '", "id": "n1", "delete": "yes"}') + ', ' + Server.Refusal(csStudio + 'notes/update',
        '{"session": "' + EditId + '", "id": "n1"}');
      Check(ErrorCodes = '400 delete_invalid, 400 note_change_missing', 'studio: notes/update' +
        ' refuses "delete" that is not true or false, and no change at all: ' + ErrorCodes);
      // One request_id pins one note; no request_id pins a new note each time.
      NotesFile := SessionsDir + '/' + EditId + '/notes.json';
      NoteStart := '{"session": "' + EditId + '", "seconds": 1, "text": ';
      Reply := Post('notes', NoteStart + '"it drags", "request_id": "r1"}');
      IsRight := (Reply <> nil) and (Reply.Get('note', '') = 'n2') and
        (Reply.Arrays['notes'].Objects[0].Find('request_id') = nil) and
        (Pos('"request_id" : "r1"', FileBytes(NotesFile)) > 0);
      Body := FileBytes(NotesFile);
      Revision := 0;
      if IsRight then Revision := Reply.Get('revision', 0);
      Reply := Post('notes', NoteStart + '" it  drags", "version": 99, "request_id": "r1"}');
      IsRight := IsRight and (Reply <> nil) and (Reply.Get('note', '') = 'n2') and
        (Reply.Arrays['notes'].Count = 1) and (Reply.Get('revision', 0) = Revision) and
        (FileBytes(NotesFile) = Body);
      Reply := Post('notes', NoteStart + '"it rushes", "request_id": "r1"}');
      IsRight := IsRight and (Reply <> nil) and (Reply.Get('note', '') = 'n2') and
        (Reply.Arrays['notes'].Count = 1) and (Reply.Get('revision', 0) > Revision) and
        (Reply.Arrays['notes'].Objects[0].Get('text', '') = 'it rushes');
      Post('notes', NoteStart + '"same"}');
      Reply := Post('notes', NoteStart + '"same"}');
      IsRight := IsRight and (Reply <> nil) and (Reply.Arrays['notes'].Count = 3);
      Post('notes/update', '{"session": "' + EditId + '", "id": "n2", "delete": true}');
      Reply := Post('notes', NoteStart + '"it drags", "request_id": "r1"}');
      Check(IsRight and (Reply <> nil) and (Reply.Get('note', '') = 'n5') and
        (Reply.Arrays['notes'].Count = 3), 'studio: a repeated request_id returns its note' +
        ' unchanged, or with the changed words; a deleted note is pinned anew; without' +
        ' request_id the same words pin two notes');
      Body := '';
      for ItemPos := 2 to csSynthStudioMaxNotes do
        Body := Body + ',{"id":"n' + IntToStr(ItemPos) + '","text":"x","section":"a","answers":[]}';
      SaveTextFile(NotesFile, '{"format":1,"next":' + IntToStr(csSynthStudioMaxNotes + 1) +
        ',"notes":[{"id":"n1","text":"x","section":"a","answers":[],"request_id":"r1"}' + Body + ']}');
      Reply := Post('notes', NoteStart + '"it drags", "request_id": "r1"}');
      IsRight := (Reply <> nil) and (Reply.Get('note', '') = 'n1') and
        (Reply.Arrays['notes'].Count = csSynthStudioMaxNotes) and
        (Reply.Arrays['notes'].Objects[0].Get('text', '') = 'it drags');
      ErrorCodes := Server.Refusal(csStudio + 'notes', NoteStart + '"a", "request_id": "r2"}') +
        ', ' + Server.Refusal(csStudio + 'notes', NoteStart + '"a", "request_id": ""}') +
        ', ' + Server.Refusal(csStudio + 'notes', NoteStart + '"a", "request_id": 7}') +
        ', ' + Server.Refusal(csStudio + 'notes', NoteStart + '"a", "request_id": "' +
        StringOfChar('r', csSynthStudioRequestIdMaxChars + 1) + '"}');
      Check(IsRight and (ErrorCodes = '409 notes_full, 400 request_id_invalid, 400' +
        ' request_id_invalid, 400 request_id_invalid'), 'studio: a repeated request_id works at' +
        ' the note limit; a request_id is 1 to 64 characters: ' + ErrorCodes);
      SaveTextFile(NotesFile, '{broken');
      Reply := Post('open', '{"session": "' + EditId + '"}');
      ErrorCodes := Server.Refusal(csStudio + 'notes', '{"session": "' + EditId +
        '", "seconds": 1, "text": "a"}');
      Check((CurrentOf(Reply) = 2) and (Reply.Arrays['notes'].Count = 0) and
        (Pos('notes.json', Reply.Get('notes_problem', '')) > 0) and
        (ErrorCodes = '500 notes_unreadable'), 'studio: a broken notes.json leaves the session' +
        ' open with no notes and "notes_problem"; adding a note is 500 notes_unreadable: ' + ErrorCodes);
      PromptPreviewChecks;
      // Task S16: Ask an agent without a provider: the hand-off, a pasted reply as a proposal,
      // keep, discard, refusals, and the proposals Synth propose leaves in the inbox.
      Reply := Post('load', '{"text": ' + Quoted(csStudioScore) + '}');
      Session := SessionOf(Reply);
      AgentId := '';
      if Session <> nil then AgentId := Session.Get('id', '');
      Post('notes', '{"session": "' + AgentId + '", "seconds": 0.5, "text": "too fast"}');
      ErrorCodes := Server.Refusal(csStudio + 'proposal/paste', '{"session": "' + AgentId +
        '", "reply": "x"}');
      Reply := Post('ask', '{"session": "' + AgentId + '"}');
      IsRight := (Reply <> nil) and (Reply.Find('request') is TJSONObject) and
        (Reply.Get('revision', 0) > 0) and
        (Reply.Objects['request'].Find('score') = nil) and
        (Reply.Objects['request'].Arrays['notes'].Count = 1) and
        (Reply.Objects['request'].Get('base', 0) = 1) and
        (Pos('- n1: bar 1, beat 2, in the a (0.5 s): "too fast"', Reply.Get('prompt', '')) > 0) and
        (Pos('```json', Reply.Get('prompt', '')) > 0) and
        FileExists(SessionsDir + '/' + AgentId + '/request.json');
      if IsRight then Body := Reply.Objects['request'].Get('id', '');
      ErrorCodes := ErrorCodes + ', ' + Server.Refusal(csStudio + 'ask',
        '{"session": "' + AgentId + '", "revision": 0}') + ', ' +
        Server.Refusal(csStudio + 'proposal/paste', '{"session": "' + AgentId +
        '", "request": "another", "reply": "x"}');
      Reply := Get('ask?session=' + AgentId);
      IsRight := IsRight and (Reply <> nil) and (Reply.Objects['request'].Get('id', '') = Body);
      Reply := Post('proposal/paste', '{"session": "' + AgentId + '", "request": ' + Quoted(Body) + ', "reply": ' + Quoted(
        'summary: slower'#10'```json'#10'[{"op": "set", "path": "tempo", "value": 100}]'#10'```'#10 +
        'n1: slower now'#10) + '}');
      IsRight := IsRight and (Reply <> nil) and (Reply.Get('proposal', '') = 'p1') and
        (CurrentOf(Reply) = 1) and (Reply.Arrays['proposals'].Count = 1) and
        (Reply.Arrays['proposals'].Objects[0].Get('status', '') = 'pending') and
        (Reply.Arrays['proposals'].Objects[0].Get('version', 0) = 2) and
        (Reply.Arrays['proposals'].Objects[0].Get('request', '') = Body) and
        (SessionOf(Reply).Arrays['versions'].Objects[1].Get('origin', '') = 'agent') and
        (SessionOf(Reply).Arrays['versions'].Objects[1].Get('label', '') = 'agent: slower') and
        (Reply.Arrays['notes'].Objects[0].Arrays['answers'].Count = 1) and
        (Reply.Arrays['notes'].Objects[0].Arrays['answers'].Objects[0].Get('text', '') = 'slower now') and
        (Pos('"tempo": 100', FileBytes(SessionsDir + '/' + AgentId + '/versions/v0002.json')) > 0);
      ErrorCodes := ErrorCodes + ', ' + Server.Refusal(csStudio + 'proposal/decide',
        '{"session": "' + AgentId + '", "revision": 0, "id": "p1", "keep": true}');
      Check(IsRight and (ErrorCodes = '400 ask_first, 409 project_changed, 409 request_changed, 409 project_changed'),
        'studio: the server refuses missing or stale prompts and stale revisions.' +
        ' Ask writes request.json (its prompt names n1 at bar 1, beat 2, the score in a' +
        ' json block; GET ask gives it again); a pasted reply with an edit is v2 (origin agent, "agent:' +
        ' slower"), a proposal that is not current, its line on n1: ' + ErrorCodes);
      Reply := Post('proposal/decide', '{"session": "' + AgentId + '", "id": "p1", "keep": true}');
      IsRight := (Reply <> nil) and (CurrentOf(Reply) = 2) and
        (Reply.Arrays['proposals'].Objects[0].Get('status', '') = 'kept') and
        (Reply.Arrays['notes'].Objects[0].Get('status', '') = 'resolved') and
        (Reply.Arrays['notes'].Objects[0].Arrays['answers'].Objects[0].Get('status', '') = 'kept');
      Reply := Post('undo', '{"session": "' + AgentId + '"}');
      IsRight := IsRight and (CurrentOf(Reply) = 1);
      Reply := Post('proposal/paste', '{"session": "' + AgentId + '", "reply": ' + Quoted(
        '```json'#10'{"op": "set", "path": "tempo", "value": 90}'#10'```') + '}');
      IsRight := IsRight and (Reply <> nil) and (Reply.Get('proposal', '') = 'p2') and (CurrentOf(Reply) = 1);
      Reply := Post('proposal/decide', '{"session": "' + AgentId + '", "id": "p2", "keep": false}');
      IsRight := IsRight and (Reply <> nil) and (CurrentOf(Reply) = 1) and
        (Reply.Arrays['proposals'].Objects[1].Get('status', '') = 'discarded') and
        (SessionOf(Reply).Arrays['versions'].Count = 3) and
        (SessionOf(Reply).Arrays['versions'].Objects[2].Get('label', '') =
        'discarded '#$C2#$B7' agent: changes for the notes');
      Check(IsRight, 'studio: keep makes the proposal current (n1 resolved, its line kept) and undo' +
        ' goes back; a second proposal discarded stays in the list as "discarded · agent: ..."');
      ErrorCodes := Server.Refusal(csStudio + 'proposal/paste', '{"session": "' + AgentId +
        '", "reply": "no score here"}') + ', ' + Server.Refusal(csStudio + 'proposal/paste',
        '{"session": "' + AgentId + '", "reply": ' + Quoted('```json'#10 + StringOfChar('x', 200001) +
        #10'```') + '}') + ', ' + Server.Refusal(csStudio + 'proposal/paste', '{"session": "' +
        AgentId + '", "reply": ' + Quoted('```json'#10'[{"op": "delete", "path": "tracks.nothing"}]' +
        #10'```') + '}') + ', ' + Server.Refusal(csStudio + 'proposal/paste', '{"session": "' +
        AgentId + '", "reply": ' + Quoted('```json'#10 + StringReplace(csStudioScore, '"tempo": 120',
        '"tempo": 400', []) + #10'```') + '}') + ', ' + Server.Refusal(csStudio + 'proposal/paste',
        '{"session": "' + AgentId + '", "reply": ' + Quoted('```json'#10 + csStudioScore + #10'```') +
        '}') + ', ' + Server.Refusal(csStudio + 'proposal/decide', '{"session": "' + AgentId +
        '", "id": "p1", "keep": false}') + ', ' + Server.Refusal(csStudio + 'proposal/decide',
        '{"session": "' + AgentId + '", "id": "p9", "keep": true}') + ', ' +
        Server.Refusal(csStudio + 'proposal/decide', '{"session": "' + AgentId + '", "id": "p2",' +
        ' "keep": "yes"}');
      Reply := Get('session?session=' + AgentId);
      Check((ErrorCodes = '400 reply_no_score, 400 reply_too_large, 400 edit_refused, 400' +
        ' score_problems, 400 score_unchanged, 400 proposal_decided, 404 proposal_unknown, 400' +
        ' keep_invalid') and (Reply <> nil) and (Reply.Arrays['proposals'].Count = 2) and
        (SessionOf(Reply).Arrays['versions'].Count = 3), 'studio: a reply without a score, a score' +
        ' over 200000 characters, an edit that does not apply, a score with problems, the base''s own' +
        ' score, a proposal decided twice, an unknown one and "keep" not a boolean are refused,' +
        ' nothing kept: ' + ErrorCodes);
      // A keep cut short before proposals.json (p1 pending again, its v2 current): discarding it is refused.
      Post('current', '{"session": "' + AgentId + '", "version": 2}');
      Body := FileBytes(SessionsDir + '/' + AgentId + '/proposals.json');
      SaveTextFile(SessionsDir + '/' + AgentId + '/proposals.json', StringReplace(Body, '"kept"', '"pending"', []));
      ErrorCodes := Server.Refusal(csStudio + 'proposal/decide', '{"session": "' + AgentId +
        '", "id": "p1", "keep": false}');
      SaveTextFile(SessionsDir + '/' + AgentId + '/proposals.json', Body);
      Reply := Post('current', '{"session": "' + AgentId + '", "version": 1}');
      Check((ErrorCodes = '409 proposal_current') and (CurrentOf(Reply) = 1) and (Pos('"pending"', Body) = 0),
        'studio: after a keep cut short by a crash, discarding the proposal whose version is current is 409' +
        ' proposal_current: ' + ErrorCodes);
      // Synth propose writes inbox files; the poll turns them into proposals (a broken one too).
      ForceDirectories(SessionsDir + '/' + AgentId + '/inbox');
      SaveTextFile(SessionsDir + '/' + AgentId + '/inbox/20261216-120000-abcdef.json',
        '{"format": 1, "base": 1, "score": ' + Quoted(StringReplace(csStudioScore, '"tempo": 120',
        '"tempo": 80', [])) + ', "explanations": {"n1": "from the inbox"}, "summary": "via file",' +
        ' "agent": "tester", "request": null}');
      SaveTextFile(SessionsDir + '/' + AgentId + '/inbox/20261216-120001-abcdef.json', '{broken');
      Body := IntToStr(Reply.Get('revision', 0));
      Reply := Get('session?session=' + AgentId + '&since=' + Body);
      IsRight := (Reply <> nil) and (Reply.Find('made') is TJSONArray) and
        (Reply.Arrays['made'].Count = 2) and (Reply.Arrays['proposals'].Count = 4) and
        (Reply.Arrays['proposals'].Objects[2].Get('status', '') = 'pending') and
        (Reply.Arrays['proposals'].Objects[2].Get('source', '') = 'propose') and
        (Reply.Arrays['proposals'].Objects[2].Get('agent', '') = 'tester') and
        (Reply.Arrays['proposals'].Objects[2].Get('version', 0) = 4) and
        (Reply.Arrays['proposals'].Objects[3].Get('status', '') = 'invalid') and
        (CurrentOf(Reply) = 1) and
        not FileExists(SessionsDir + '/' + AgentId + '/inbox/20261216-120000-abcdef.json') and
        not FileExists(SessionsDir + '/' + AgentId + '/inbox/20261216-120001-abcdef.json');
      Body := IntToStr(Reply.Get('revision', 0));
      Reply := Get('session?session=' + AgentId + '&since=' + Body);
      Check(IsRight and (Reply <> nil) and Reply.Get('unchanged', false), 'studio: the poll turns' +
        ' two inbox files into proposals (v4 from "tester"; the broken file an invalid one), removes' +
        ' them, and answers unchanged afterwards');
      // Untrusted inbox files: nested past the JSON depth limit, and a link (to /dev/zero).
      SaveTextFile(SessionsDir + '/' + AgentId + '/inbox/20261216-120002-abcdef.json',
        StringOfChar('[', 200000));
      {$IFDEF UNIX}
      fpSymlink(PChar('/dev/zero'), PChar(SessionsDir + '/' + AgentId + '/inbox/20261216-120003-abcdef.json'));
      {$ENDIF}
      Reply := Get('session?session=' + AgentId + '&since=' + Body);
      IsRight := (Reply <> nil) and (Reply.Find('made') is TJSONArray) and
        (Reply.Arrays['made'].Count = 1) and (Reply.Arrays['proposals'].Count = 5) and
        (Reply.Arrays['proposals'].Objects[4].Get('status', '') = 'invalid') and
        (Pos('nests deeper', Reply.Arrays['proposals'].Objects[4].Arrays['problems'].Objects[0].Get(
        'sentence', '')) > 0) and (CurrentOf(Reply) = 1);
      {$IFDEF UNIX}
      IsRight := IsRight and FileExists(SessionsDir + '/' + AgentId + '/inbox/20261216-120003-abcdef.json');
      {$ENDIF}
      Body := '0';
      if Reply <> nil then Body := IntToStr(Reply.Get('revision', 0));
      Reply := Get('session?session=' + AgentId + '&since=' + Body);
      Check(IsRight and (Reply <> nil) and Reply.Get('unchanged', false), 'studio: an inbox file nested' +
        ' 200000 levels deep becomes an invalid proposal ("nests deeper") and the session still' +
        ' answers; a link to /dev/zero in inbox/ is skipped and left alone');
      VariationChecks;
      CheckBriefChecks;
      HistoryChecks;
      LibraryChecks;
      BlankProjectChecks;
    finally
      FreeAndNil(Answer);
      Server.Free;
      SessionStore.Free;
      Catalogue.Free;
      RemoveFolderTree(TempRoot);
    end;
  end;

  procedure MusicChecks(const ClientDir: string);
  const
    // Per MusicGenSessionFiles source: config.json and model.safetensors.
    csPicoFiles: array[0..2, 0..1] of string = (
      ('tiny_musicgen_config.json', 'tiny_musicgen.safetensors'),
      ('tiny_musicgen_t5enc_config.json', 'tiny_musicgen_t5enc.safetensors'),
      ('tiny_musicgen_encodec_config.json', 'tiny_musicgen_encodec.safetensors'));
    // The pico T5 has 40 ids; the unigram fixture's first 40 pieces fit.
    csPicoT5VocabSize = 40;
    csSevenSeedRequest = '{"prompt": "the cat", "seconds": 5, "seed": 7}';
  var
    Catalogue: TWebUICheckpointCatalogue;
    Server: TGenerateTestServer;
    RepoFiles: TMusicGenRepoFilesArray;
    Tokenizer: TJSONObject;
    FixtureDir, TempRoot, OldCacheDir, Body, MusicDir, FirstId, FirstBytes,
      SeedSevenBytes, ErrorCodes, Phases, RandomSeedText, T5WeightsFile,
      T5Weights: string;
    RepoPos, JobId, HighestRunningStep, RunningStepCount,
      FirstTokenCount: integer;
    PreparingClockMs: int64;
    Output, Info: TJSONObject;
    IsDone, IsFixturePresent, AreAnswersRight, HasPreparingDetail: boolean;
    StartTick: QWord;

    // The catalogue of these checks; PicoDefaults: the pico entry's defaults.
    function MusicCatalogueText(const PicoDefaults: string): string;
    begin
      Result := '{"version": 1, "checkpoints": [' +
      '{"id": "absent-chat", "name": "Absent Chat", "task": "chat", "family":' +
      ' "chat-engine", "description": "d", "recommended": true, "size_bytes":' +
      ' 1000, "sources": [{"repo": "test/absent", "files": ["x.json"]}]},' +
      '{"id": "absent-speech", "name": "Absent Speech", "task": "speech",' +
      ' "family": "kokoro", "description": "d", "recommended": true,' +
      ' "size_bytes": 1000, "sources": [{"repo": "test/absent", "files":' +
      ' ["y.json"]}], "voices": {"default": "af_heart", "ids": ["af_heart"]}},' +
      '{"id": "absent-image", "name": "Absent Image", "task": "image",' +
      ' "family": "stable-diffusion", "description": "d", "recommended": true,' +
      ' "size_bytes": 1000, "sources": [{"repo": "test/absent", "files":' +
      ' ["z.json"]}]},' +
      '{"id": "pico-musicgen", "name": "Pico MusicGen", "task": "music",' +
      ' "family": "musicgen", "description": "d", "recommended": true,' +
      ' "size_bytes": 100000, "sources_from": "musicgen",' +
      ' "defaults": ' + PicoDefaults + '},' +
      '{"id": "absent-musicgen", "name": "Absent MusicGen", "task": "music",' +
      ' "family": "musicgen", "description": "d", "recommended": false,' +
      ' "size_bytes": 1000, "sources": [{"repo": "test/absent", "files":' +
      ' ["config.json"]}, {"repo": "test/absent2", "files": ["config.json"]},' +
      ' {"repo": "test/absent3", "files": ["config.json"]}]}]}';
    end;

    // The job's result.generating_started_ms; 0 when there is none.
    function GeneratingClock(): int64;
    begin
      Result := 0;
      if (Server.JobObject <> nil) and
        (Server.JobObject.Find('result') is TJSONObject) then
        Result := Server.JobObject.Objects['result'].Get(
          'generating_started_ms', int64(0));
    end;

    // The bytes of the WAV of Output, '' when it is not served.
    function ServedWav(ServedOutput: TJSONObject): string;
    begin
      Result := '';
      if ServedOutput = nil then exit;
      Result := Server.Call('GET', ServedOutput.Get('url', ''), '');
      if Server.Code <> 200 then Result := '';
    end;

    // Submits RequestBody and waits until the job is done; false otherwise.
    function GenerateClip(const RequestBody: string): boolean;
    begin
      JobId := Server.Submit('/api/music', RequestBody);
      Result := (JobId > 0) and Server.WaitJob(JobId, 'done', 120000) and
        (Server.OutputOfJob() <> nil);
      Phases := '';
      if Server.JobObject <> nil then
        Phases := Server.JobObject.Arrays['phases'].AsJSON + ' ' +
          Server.JobObject.Get('error', '');
    end;

  begin
    FixtureDir := ExpandFileName(IncludeTrailingPathDelimiter(ClientDir) +
      '../../tests/fixtures') + '/';
    IsFixturePresent := FileExists(FixtureDir + 'tiny_unigram_tokenizer.json');
    for RepoPos := 0 to High(csPicoFiles) do
      IsFixturePresent := IsFixturePresent and
        FileExists(FixtureDir + csPicoFiles[RepoPos, 0]) and
        FileExists(FixtureDir + csPicoFiles[RepoPos, 1]);
    Check(IsFixturePresent, 'music: the pico MusicGen, T5 and EnCodec' +
      ' fixtures and a unigram tokenizer are in ' + FixtureDir);
    if not IsFixturePresent then exit;
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-music-%d', [GetProcessID()]);
    OldCacheDir := HubGetCacheDir;
    UseTestCacheDir(TempRoot);
    // The three source folders of "sources_from": "musicgen", in their order.
    RepoFiles := MusicGenSessionFiles(DefaultMusicGenRepos());
    for RepoPos := 0 to High(RepoFiles) do
    begin
      ForceDirectories(ExtractFileDir(HubLocalPath(RepoFiles[RepoPos].RepoId,
        HubConfigFileName)));
      CopyFixture(FixtureDir + csPicoFiles[RepoPos, 0],
        HubLocalPath(RepoFiles[RepoPos].RepoId, HubConfigFileName));
      CopyFixture(FixtureDir + csPicoFiles[RepoPos, 1],
        HubLocalPath(RepoFiles[RepoPos].RepoId, HubSafeTensorsFileName));
    end;
    Tokenizer := ParseJSONObject(FileBytes(FixtureDir +
      'tiny_unigram_tokenizer.json'));
    while Tokenizer.Objects['model'].Arrays['vocab'].Count > csPicoT5VocabSize do
      Tokenizer.Objects['model'].Arrays['vocab'].Delete(csPicoT5VocabSize);
    WriteTextFile(HubLocalPath(RepoFiles[1].RepoId, HubTokenizerJsonFileName),
      Tokenizer.AsJSON);
    Tokenizer.Free;
    WriteTextFile(HubLocalPath(RepoFiles[0].RepoId, GenerationConfigFileName),
      '{"do_sample": true, "guidance_scale": 2.5, "top_k": 8,' +
      ' "temperature": 0.9}');
    Catalogue := TWebUICheckpointCatalogue.Create;
    Check(Pos('field "defaults", "seconds" must be a number from 5 to 30.',
      CatalogueError(MusicCatalogueText('{"seconds": 40}'))) > 0,
      'music: the catalogue loader refuses a defaults.seconds outside 5..30');
    Catalogue.LoadFromJSONText(MusicCatalogueText('{"seconds": 5}'),
      'music-test.json');
    Server := TGenerateTestServer.Create(ClientDir, TempRoot + '/data', Catalogue);
    try
      Server.Handler.AddFeature(TWebUIMusicFeature.Create(Catalogue, Server.Store));
      // 2 frames per second asked: 5 s are 10 pico frames, 6 s are 12.
      Server.Handler.Options.TestMusicFrameRate := 2;
      MusicDir := Server.Store.KindDir('music');
      Body := Server.Start('music');
      Check((Server.Code = 200) and (Pos('"outputs" : []', Body) > 0),
        'music: GET /api/outputs/music answers an empty list');
      Body := Server.Call('GET', '/api/checkpoints/pico-musicgen', '');
      Check((Pos('"limits" : { "max_prompt_chars" : 500, "seconds_min" : 5,' +
        ' "seconds_max" : 30, "guidance_min" : ', Body) > 0) and
        (Pos('"defaults" : { "seconds" : 5.0000000000000000E+000, "guidance" :' +
        ' 2.5000000000000000E+000, "top_k" : 8, "temperature" :' +
        ' 9.0000000000000002E-001 }', Body) > 0),
        'music: GET /api/checkpoints/<id> gives the limits and the defaults the' +
        ' generation_config.json on disk resolves (guidance 2.5, top-k 8,' +
        ' temperature 0.9)');

      ErrorCodes := Server.Refusal('/api/music', '{}') + ', ' +
        Server.Refusal('/api/music', '{"prompt": " \n "}') + ', ' +
        Server.Refusal('/api/music', '{"prompt": "' + StringOfChar('a',
        csWebUIMusicMaxPromptChars + 1) + '"}') + ', ' +
        Server.Refusal('/api/music', '{"prompt": "x", "seconds": 4}') + ', ' +
        Server.Refusal('/api/music', '{"prompt": "x", "seconds": "long"}') + ', ' +
        Server.Refusal('/api/music', '{"prompt": "x", "guidance": 11}') + ', ' +
        Server.Refusal('/api/music', '{"prompt": "x", "top_k": 2.5}') + ', ' +
        Server.Refusal('/api/music', '{"prompt": "x", "temperature": 0}') + ', ' +
        Server.Refusal('/api/music', '{"prompt": "x", "seed": -1}') + ', ' +
        Server.Refusal('/api/music', '{"prompt": "x", "seed": "abc"}') + ', ' +
        Server.Refusal('/api/music', '{"prompt": "x", "model": "nope"}') + ', ' +
        Server.Refusal('/api/music', '{"prompt": "x", "model": "absent-speech"}') + ', ' +
        Server.Refusal('/api/music', '{"prompt": "x", "model": "absent-musicgen"}') +
        ', ' + Server.Refusal('/api/music', '{"prompt": "x", "model": 5}');
      Check(ErrorCodes = '400 prompt_empty, 400 prompt_empty, 400 prompt_too_long,' +
        ' 400 seconds_out_of_range, 400 seconds_out_of_range,' +
        ' 400 guidance_out_of_range, 400 top_k_out_of_range,' +
        ' 400 temperature_out_of_range, 400 seed_invalid, 400 seed_invalid,' +
        ' 404 unknown_model, 400 wrong_model, 409 model_not_downloaded,' +
        ' 400 invalid_model',
        'music: POST /api/music refuses bad requests on the HTTP thread: ' +
        ErrorCodes);
      Check(Server.JobSystem.Jobs.Count() = 0, 'music: no refused request made a job');

      IsDone := GenerateClip(csSevenSeedRequest);
      Check(IsDone and (Server.Reply.Objects['job'].Get('kind', '') = 'music') and
        (Pos('Music ', Server.Reply.Objects['job'].Get('title', '')) = 1) and
        (Pos(' the cat', Server.Reply.Objects['job'].Get('title', '')) > 0),
        'music: POST /api/music returns the music job titled after the prompt,' +
        ' and the pico checkpoint makes a clip ' + Phases);
      Output := Server.OutputOfJob();
      Check(IsDone and (Pos('"Loading Pico MusicGen", "Reading the settings",' +
        ' "Running on CPU", "Reading the word list", "Reading the EnCodec' +
        ' decoder", "Reading the T5 text encoder", "Reading the MusicGen' +
        ' decoder", "Loaded Pico MusicGen"', Phases) > 0),
        'music: the load phases name each part the session reads: ' + Phases);
      if Output <> nil then
      begin
        Info := Output.Objects['info'];
        FirstId := Output.Get('id', '');
        FirstTokenCount := Info.Get('token_count', 0);
        FirstBytes := ServedWav(Output);
        Check((Info.Get('seed', 0) = 7) and (Info.Get('guidance', 0.0) = 2.5) and
          (Info.Get('top_k', 0) = 8) and
        (Abs(Info.Get('temperature', 0.0) - 0.9) < 1e-9) and
          (Info.Get('frame_count', 0) = 10) and (Info.Get('sample_rate', 0) = 8000) and
          (Info.Get('step_count', 0) > 0) and
          (Info.Get('step_count', 0) = Server.JobObject.Get('step', -1)) and
          (Info.Get('step_count', 0) = Server.JobObject.Get('step_count', -1)) and
          (Output.Objects['settings'].AsJSON = '{ "prompt" : "the cat", "seconds"' +
          ' : 5.0000000000000000E+000, "seed" : 7 }'),
          'music: info holds the resolved seed, guidance, top-k, temperature,' +
          ' frames and steps (step = step_count), settings what was asked: ' +
          Output.AsJSON);
        Check((Copy(FirstBytes, 1, 4) = 'RIFF') and (Copy(FirstBytes, 9, 4) = 'WAVE')
          and (Length(FirstBytes) > 44) and
          (Abs((Length(FirstBytes) - 44) / 2 / 8000 -
          Info.Get('duration_seconds', 0.0)) < 1e-6),
          Format('music: GET %s serves the WAV (%d bytes) and its duration' +
          ' matches the samples', [Output.Get('url', ''), Length(FirstBytes)]));
      end;

      SeedSevenBytes := FirstBytes;
      IsDone := GenerateClip('{"prompt": "the cat", "seconds": 5, "seed": 7,' +
        ' "model": null, "guidance": null, "top_k": null, "temperature": null}');
      Check(IsDone and (FirstBytes <> '') and
        (ServedWav(Server.OutputOfJob()) = FirstBytes) and
        (Server.JobObject.Arrays['phases'].Count = 0),
        'music: the same seed again gives identical WAV bytes, with no load or' +
        ' rebuild; null fields (model too) mean the defaults ' + Phases);

      IsDone := GenerateClip('{"prompt": "the cat", "seconds": 5, "guidance": 1,' +
        ' "top_k": 0, "temperature": 1.5}');
      AreAnswersRight := IsDone;
      if IsDone then
      begin
        Info := Server.OutputOfJob().Objects['info'];
        RandomSeedText := IntToStr(Info.Get('seed', -1));
        AreAnswersRight := (Info.Get('guidance', 0.0) = 1) and
          (Info.Get('top_k', -1) = 0) and (Info.Get('temperature', 0.0) = 1.5) and
          (Info.Get('seed', -1) >= 0) and
          (Server.OutputOfJob().Objects['settings'].Find('seed') = nil);
        FirstBytes := ServedWav(Server.OutputOfJob());
      end;
      Check(AreAnswersRight, 'music: the Advanced values reach the session, and' +
        ' without a seed the server picks one and records it (' +
        RandomSeedText + ')');
      IsDone := GenerateClip('{"prompt": "the cat", "seconds": 5, "guidance": 1,' +
        ' "top_k": 0, "temperature": 1.5, "seed": ' + RandomSeedText + '}');
      Check(IsDone and (ServedWav(Server.OutputOfJob()) = FirstBytes),
        'music: the recorded seed makes the same clip again');

      Server.Handler.Options.TestStepDelayMs := 150;
      JobId := Server.Submit('/api/music', '{"prompt": "the cat", "seconds": 6,' +
        ' "seed": 7}');
      HasPreparingDetail := false;
      PreparingClockMs := 0;
      StartTick := GetTickCount64();
      repeat
        IsDone := Server.WaitJob(JobId, 'done', 10);
        if (Server.JobObject <> nil) and (Server.JobObject.Get('detail', '') =
          csWebUIMusicPreparingText) then
        begin
          HasPreparingDetail := true;
          PreparingClockMs := GeneratingClock();
        end;
      until IsDone or (GetTickCount64() - StartTick > 60000);
      Phases := '';
      if Server.JobObject <> nil then
        Phases := Server.JobObject.Arrays['phases'].AsJSON;
      Check(IsDone and HasPreparingDetail and
        (Phases = '["Reading the MusicGen decoder"]') and
        (Server.OutputOfJob().Objects['info'].Get('frame_count', 0) = 12),
        'music: another length rebuilds only the decoder, with the detail "' +
        csWebUIMusicPreparingText + '" while it reads: ' + Phases);
      Check(IsDone and (PreparingClockMs > 0) and
        (GeneratingClock() >= PreparingClockMs + 150),
        Format('music: generating_started_ms restarts at the first decode step,' +
        ' after the rebuild (%d ms later)', [GeneratingClock() -
        PreparingClockMs]));
      Check(IsDone and (Server.JobObject.Get('detail', '') =
        csWebUIMusicFinishingText),
        'music: after the last decode step the detail is "' +
        csWebUIMusicFinishingText + '"');
      Server.Handler.Options.TestStepDelayMs := 0;

      IsDone := GenerateClip('{"prompt": "a dog and a bird", "seconds": 6,' +
        ' "seed": 7}');
      Check(IsDone and (Pos('["Reading the T5 text encoder", "Reading the' +
        ' MusicGen decoder"]', Phases) = 1) and
        (Server.OutputOfJob().Objects['info'].Get('token_count', 0) <>
        FirstTokenCount),
        Format('music: another prompt token count (%d, was %d) rebuilds the T5' +
        ' encoder and the decoder: %s', [Server.OutputOfJob().Objects['info'].Get(
        'token_count', 0), FirstTokenCount, Phases]));

      // A rebuild inside the request that cannot read its weights is a load
      // failure, not a request failure.
      T5WeightsFile := HubLocalPath(RepoFiles[1].RepoId, HubSafeTensorsFileName);
      T5Weights := FileBytes(T5WeightsFile);
      WriteTextFile(T5WeightsFile, 'not safetensors');
      JobId := Server.Submit('/api/music', '{"prompt": "x", "seconds": 6}');
      IsDone := Server.WaitJob(JobId, 'failed', 60000);
      Body := '';
      if Server.JobObject <> nil then Body := Server.JobObject.Get('error', '');
      WriteTextFile(T5WeightsFile, T5Weights);
      Check(IsDone and (Pos('Pico MusicGen could not be loaded (', Body) = 1) and
        (Server.OutputOfJob() = nil),
        'music: a rebuild that cannot read its weights fails with the load' +
        ' sentence: ' + Body);

      // Stop a 5 s seed-7 clip while it decodes: the request rebuilds both
      // networks for "the cat" at 10 frames, then stops at step 2.
      Server.Handler.Options.TestStepDelayMs := 150;
      JobId := Server.Submit('/api/music', csSevenSeedRequest);
      HighestRunningStep := 0;
      RunningStepCount := 0;
      StartTick := GetTickCount64();
      repeat
        Server.WaitJob(JobId, 'running', 5000);
        if Server.JobObject <> nil then
        begin
          HighestRunningStep := Max(HighestRunningStep, Server.JobObject.Get('step', 0));
          RunningStepCount := Server.JobObject.Get('step_count', 0);
        end;
        if HighestRunningStep >= 2 then break;
        Sleep(20);
      until GetTickCount64() - StartTick > 60000;
      Server.Call('POST', '/api/jobs/' + IntToStr(JobId) + '/cancel', '');
      AreAnswersRight := Server.Code = 200;
      StartTick := GetTickCount64();
      repeat
        IsDone := Server.WaitJob(JobId, 'cancelled', 50);
        if (Server.JobObject <> nil) and (Server.JobObject.Get('state', '') = 'running') then
          HighestRunningStep := Max(HighestRunningStep, Server.JobObject.Get('step', 0));
      until IsDone or (GetTickCount64() - StartTick > 10000);
      Body := FilesIn(MusicDir, '.wav');
      Check(AreAnswersRight and IsDone and (RunningStepCount > 3) and
        (HighestRunningStep < RunningStepCount) and (Server.OutputOfJob() = nil) and
        (FilesIn(MusicDir, '.tmp') = '') and (Pos(FirstId + '.wav', Body) > 0) and
        (Length(Body) - Length(StringReplace(Body, ',', '', [rfReplaceAll])) = 5),
        Format('music: Stop at step %d of %d ends the job cancelled; no clip and' +
        ' no .tmp file stay (%s)', [HighestRunningStep, RunningStepCount,
        FilesIn(MusicDir, '')]));
      Server.Handler.Options.TestStepDelayMs := 0;

      IsDone := GenerateClip(csSevenSeedRequest);
      Check(IsDone and (Server.JobObject.Arrays['phases'].Count = 0) and
        (ServedWav(Server.OutputOfJob()) = SeedSevenBytes),
        'music: after Stop the same request reuses the stopped decoder (no' +
        ' build) and makes the clip made before the Stop, byte for byte ' +
        Phases);

      // generation_config.json values outside the limits give way to the recipe.
      WriteTextFile(HubLocalPath(RepoFiles[0].RepoId, GenerationConfigFileName),
        '{"guidance_scale": 50, "top_k": -3, "temperature": 0}');
      Body := Server.Call('GET', '/api/checkpoints/pico-musicgen', '');
      Check(Pos('"defaults" : { "seconds" : 5.0000000000000000E+000, "guidance" :' +
        ' 3.0000000000000000E+000, "top_k" : 250, "temperature" :' +
        ' 1.0000000000000000E+000 }', Body) > 0,
        'music: generation_config.json values outside the limits fall back to' +
        ' guidance 3, top-k 250, temperature 1');
    finally
      Server.Free;
      Catalogue.Free;
      HubSetCacheDir(OldCacheDir);
      RemoveFolderTree(TempRoot);
    end;
  end;

  procedure ImageChecks(const ClientDir: string);
  const
    csSevenSeedRequest = '{"prompt": "a red cat", "steps": 3, "seed": 7}';
    csQwenSevenSeedRequest = '{"prompt": "a red cat", "model": "pico-qwen",' +
      ' "steps": 2, "seed": 7}';
  var
    Catalogue: TWebUICheckpointCatalogue;
    Server: TGenerateTestServer;
    Uploads: TWebUIUploadStore;
    FixtureDir, TempRoot, OldCacheDir, Body, ImageDir, FirstId, FirstBytes,
      ErrorCodes, Phases, RandomSeedText, SdDir, QwenDir, QwenTokenizerFile,
      QwenVaeFile, SdBytes, QwenGuidedBytes, WideBytes, WideRequest,
      SdDpmDefaults, SamplerBytes, SamplerRequest, SamplerFailures,
      DpmBytes, HighResBytes, Details: string;
    JobId, HighestRunningStep, RunningStepCount, PngWidth, PngHeight,
      SamplerPos: integer;
    EncodingClockMs: int64;
    Output, Info: TJSONObject;
    IsDone, IsFixturePresent, AreAnswersRight, HasEncodingDetail,
      IsDetailSeen: boolean;
    StartTick: QWord;

    // The catalogue of these checks; SdSizes: the pico SD entry's sizes.
    function ImageCatalogueText(const SdSizes, QwenDefaults: string): string;
    begin
      Result := '{"version": 1, "checkpoints": [' +
      '{"id": "absent-chat", "name": "Absent Chat", "task": "chat", "family":' +
      ' "chat-engine", "description": "d", "recommended": true, "size_bytes":' +
      ' 1000, "sources": [{"repo": "test/absent", "files": ["x.json"]}]},' +
      '{"id": "absent-speech", "name": "Absent Speech", "task": "speech",' +
      ' "family": "kokoro", "description": "d", "recommended": true,' +
      ' "size_bytes": 1000, "sources": [{"repo": "test/absent", "files":' +
      ' ["y.json"]}], "voices": {"default": "af_heart", "ids": ["af_heart"]}},' +
      '{"id": "absent-music", "name": "Absent Music", "task": "music",' +
      ' "family": "musicgen", "description": "d", "recommended": true,' +
      ' "size_bytes": 1000, "sources": [{"repo": "test/absent", "files":' +
      ' ["z.json"]}]},' +
      '{"id": "pico-sd", "name": "Pico SD", "task": "image", "family":' +
      ' "stable-diffusion", "description": "d", "recommended": true,' +
      ' "size_bytes": 100000, "sources": [{"repo": "test/pico-sd", "files":' +
      ' ["model_index.json"]}], "sizes": ' + SdSizes + '},' +
      '{"id": "pico-qwen", "name": "Pico Qwen", "task": "image", "family":' +
      ' "qwen-image-2.1", "description": "d", "recommended": false,' +
      ' "size_bytes": 100000, "sources": [{"repo": "test/pico-qwen", "files":' +
      ' ["model_index.json"]}], "sizes": [{"name": "Square", "width": 64,' +
      ' "height": 64}, {"name": "Wide", "width": 64, "height": 32}],' +
      ' "defaults": ' + QwenDefaults + '},' +
      '{"id": "pico-sd-dpm", "name": "Pico SD DPM", "task": "image", "family":' +
      ' "stable-diffusion", "description": "d", "recommended": false,' +
      ' "size_bytes": 100000, "sources": [{"repo": "test/pico-sd", "files":' +
      ' ["model_index.json"]}], "sizes": [{"name": "Square", "width": 16,' +
      ' "height": 16}], "defaults": ' + SdDpmDefaults + '},' +
      '{"id": "pico-sd-odd", "name": "Pico SD Odd", "task": "image", "family":' +
      ' "stable-diffusion", "description": "d", "recommended": false,' +
      ' "size_bytes": 100000, "sources": [{"repo": "test/pico-sd-odd", "files":' +
      ' ["model_index.json"]}]},' +
      '{"id": "pico-sd-inpaint", "name": "Pico SD Inpaint", "task": "image",' +
      ' "family": "stable-diffusion", "description": "d", "recommended": false,' +
      ' "size_bytes": 100000, "sources": [{"repo": "test/pico-sd-inpaint",' +
      ' "files": ["model_index.json"]}], "sizes": ' + SdSizes + '},' +
      '{"id": "pico-sd-euler-a", "name": "Pico SD Euler a", "task": "image",' +
      ' "family": "stable-diffusion", "description": "d", "recommended": false,' +
      ' "size_bytes": 100000, "sources": [{"repo": "test/pico-sd-euler-a",' +
      ' "files": ["model_index.json"]}], "sizes": ' + SdSizes + '},' +
      '{"id": "absent-sd", "name": "Absent SD", "task": "image", "family":' +
      ' "stable-diffusion", "description": "d", "recommended": false,' +
      ' "size_bytes": 1000, "sources": [{"repo": "test/absent", "files":' +
      ' ["model_index.json"]}]}]}';
    end;

    // The bytes of the PNG of Output with its IHDR size; '' when not served.
    function ServedPng(ServedOutput: TJSONObject; out Width, Height: integer):
      string;
    begin
      Result := '';
      Width := 0;
      Height := 0;
      if ServedOutput = nil then exit;
      Result := Server.Call('GET', ServedOutput.Get('url', ''), '');
      if (Server.Code <> 200) or (Copy(Result, 1, 8) <> #137'PNG'#13#10#26#10) or
        (Copy(Result, 13, 4) <> 'IHDR') then Exit('');
      Width := BEtoN(PLongWord(@Result[17])^);
      Height := BEtoN(PLongWord(@Result[21])^);
    end;

    // The job's result.generating_started_ms; 0 when there is none.
    function GeneratingClock(): int64;
    begin
      Result := 0;
      if (Server.JobObject <> nil) and
        (Server.JobObject.Find('result') is TJSONObject) then
        Result := Server.JobObject.Objects['result'].Get(
          'generating_started_ms', int64(0));
    end;

    // Submits RequestBody and waits until the job ends in State.
    function GenerateImage(const RequestBody, State: string): boolean;
    begin
      JobId := Server.Submit('/api/image', RequestBody);
      Result := (JobId > 0) and Server.WaitJob(JobId, State, 120000);
      if State = 'done' then Result := Result and (Server.OutputOfJob() <> nil);
      Phases := '';
      if Server.JobObject <> nil then
        Phases := Server.JobObject.Arrays['phases'].AsJSON + ' ' +
          Server.JobObject.Get('error', '');
    end;

    // GenerateImage to 'done' with the test step delay; IsSeen: Detail was the
    // job's detail at some poll.
    function GenerateWatchingDetail(const RequestBody, Detail: string;
      out IsSeen: boolean): boolean;
    begin
      Server.Handler.Options.TestStepDelayMs := 150;
      JobId := Server.Submit('/api/image', RequestBody);
      IsSeen := false;
      StartTick := GetTickCount64();
      repeat
        Result := Server.WaitJob(JobId, 'done', 10);
        if (Server.JobObject <> nil) and
          (Server.JobObject.Get('detail', '') = Detail) then
          IsSeen := true;
      until Result or (GetTickCount64() - StartTick > 60000);
      Server.Handler.Options.TestStepDelayMs := 0;
      Result := Result and (Server.OutputOfJob() <> nil);
      Phases := '';
      if Server.JobObject <> nil then
        Phases := Server.JobObject.Arrays['phases'].AsJSON + ' ' +
          Server.JobObject.Get('error', '');
    end;

    // The PNG of pico SD's "a red cat", 3 steps, seed 7 with the extra JSON
    // fields Fields; '' when the job failed or a part was read for it.
    function SamplerImage(const Fields: string): string;
    begin
      Result := '';
      if GenerateImage('{"prompt": "a red cat", "steps": 3, "seed": 7' + Fields +
        '}', 'done') and (Server.JobObject.Arrays['phases'].Count = 0) then
        Result := ServedPng(Server.OutputOfJob(), PngWidth, PngHeight);
    end;

    // Submits RequestBody, waits until step 2 runs, presses Stop; true when
    // the job ends cancelled.
    function StopAtStepTwo(const RequestBody: string): boolean;
    begin
      Server.Handler.Options.TestStepDelayMs := 150;
      JobId := Server.Submit('/api/image', RequestBody);
      HighestRunningStep := 0;
      RunningStepCount := 0;
      StartTick := GetTickCount64();
      repeat
        Server.WaitJob(JobId, 'running', 5000);
        if Server.JobObject <> nil then
        begin
          HighestRunningStep := Max(HighestRunningStep,
            Server.JobObject.Get('step', 0));
          RunningStepCount := Server.JobObject.Get('step_count', 0);
        end;
        if HighestRunningStep >= 2 then break;
        Sleep(20);
      until GetTickCount64() - StartTick > 60000;
      Server.Call('POST', '/api/jobs/' + IntToStr(JobId) + '/cancel', '');
      Result := Server.Code = 200;
      StartTick := GetTickCount64();
      repeat
        IsDone := Server.WaitJob(JobId, 'cancelled', 50);
        if (Server.JobObject <> nil) and
          (Server.JobObject.Get('state', '') = 'running') then
          HighestRunningStep := Max(HighestRunningStep,
            Server.JobObject.Get('step', 0));
      until IsDone or (GetTickCount64() - StartTick > 10000);
      Result := Result and IsDone;
      Server.Handler.Options.TestStepDelayMs := 0;
    end;

    // Submits RequestBody with a step delay, collecting each new detail in
    // Details; presses Stop at a detail holding StopWhen; true when it ends in State.
    function WatchImage(const RequestBody, StopWhen, State: string): boolean;
    var
      Detail: string;
      IsStopPressed: boolean;
    begin
      Server.Handler.Options.TestStepDelayMs := 150;
      JobId := Server.Submit('/api/image', RequestBody);
      Details := '';
      IsStopPressed := false;
      StartTick := GetTickCount64();
      repeat
        IsDone := Server.WaitJob(JobId, State, 10);
        if (Server.JobObject <> nil) and
          (Server.JobObject.Get('state', '') = 'running') then
        begin
          Detail := Server.JobObject.Get('detail', '');
          if (Detail <> '') and (Pos(' | ' + Detail + ' | ', ' | ' + Details +
            ' | ') = 0) then
            Details := Details + ' | ' + Detail;
          if (StopWhen <> '') and not IsStopPressed and
            (Pos(StopWhen, Detail) > 0) then
          begin
            Server.Call('POST', '/api/jobs/' + IntToStr(JobId) + '/cancel', '');
            IsStopPressed := true;
          end;
        end;
      until IsDone or (GetTickCount64() - StartTick > 60000);
      Server.Handler.Options.TestStepDelayMs := 0;
      Result := IsDone and ((StopWhen = '') or IsStopPressed);
      Phases := '';
      if Server.JobObject <> nil then
        Phases := Server.JobObject.Arrays['phases'].AsJSON;
    end;

    // POST /api/image that starts from a picture: the refusals, the steps, the
    // picture used, and plain images unchanged by one.
    procedure StartImageChecks();
    const
      csPlainRequest = '{"prompt": "a red cat", "model": "pico-sd-dpm",' +
        ' "steps": 4, "seed": 7}';
    var
      UploadId, PlainId, PlainBytes, StartBytes, StartRequest: string;
      Settings: TJSONObject;
      IsSame: boolean;

      // A request for "a red cat" with 4 steps and seed 7; Fields: more of it.
      function StartBody(const Fields: string): string;
      begin
        Result := '{"prompt": "a red cat", "model": "pico-sd-dpm", "steps": 4,' +
          ' "seed": 7, ' + Fields + '}';
      end;

      function UploadField(const Id: string): string;
      begin
        Result := '"upload": "' + Id + '"';
      end;

      function IsWaiting(const Id: string): boolean;
      begin
        Result := FileExists(Uploads.UploadsDir + Id + '.png');
      end;

      // "WxH r,g,b" of the last output's input picture, the colour at (X, Y).
      function InputPixel(X, Y: integer): string;
      var
        Picture: TFPMemoryImage;
        Colour: TFPColor;
      begin
        Result := '';
        if Server.OutputOfJob() = nil then exit;
        Picture := TFPMemoryImage.Create(0, 0);
        try
          Picture.LoadFromFile(ImageDir + Server.OutputOfJob().Get('id', '') +
            '.input.png');
          Colour := Picture.Colors[X, Y];
          Result := Format('%dx%d %d,%d,%d', [Picture.Width, Picture.Height,
            Colour.Red shr 8, Colour.Green shr 8, Colour.Blue shr 8]);
        finally
          Picture.Free;
        end;
      end;

      function MaskField(const Id: string): string;
      begin
        Result := '"mask_upload": "' + Id + '"';
      end;

      // The last output against its input: "<marked pixels> marked, <changed>
      // changed, <changed> outside", the last two of the marked and the others.
      function PartOfOutput(): string;
      var
        Pictures: array[0..2] of TFPMemoryImage;
        PicturePos, X, Y, MarkedCount, ChangedCount, OutsideCount: integer;
        Id: string;
        IsChanged: boolean;
      begin
        Result := '';
        if Server.OutputOfJob() = nil then exit;
        Id := Server.OutputOfJob().Get('id', '');
        MarkedCount := 0;
        ChangedCount := 0;
        OutsideCount := 0;
        for PicturePos := 0 to 2 do
          Pictures[PicturePos] := TFPMemoryImage.Create(0, 0);
        try
          Pictures[0].LoadFromFile(ImageDir + Id + '.png');
          Pictures[1].LoadFromFile(ImageDir + Id + '.input.png');
          Pictures[2].LoadFromFile(ImageDir + Id + '.mask.png');
          for Y := 0 to Pictures[2].Height - 1 do
            for X := 0 to Pictures[2].Width - 1 do
            begin
              IsChanged := Pictures[0].Colors[X, Y] <> Pictures[1].Colors[X, Y];
              if Pictures[2].Colors[X, Y].Red > $8000 then
              begin
                Inc(MarkedCount);
                Inc(ChangedCount, Ord(IsChanged));
              end
              else Inc(OutsideCount, Ord(IsChanged));
            end;
        finally
          for PicturePos := 0 to 2 do Pictures[PicturePos].Free;
        end;
        Result := Format('%d marked, %d changed, %d outside', [MarkedCount,
          ChangedCount, OutsideCount]);
      end;

      // PartOfOutput of a W x H picture with that MaskPng, and "by the prompt"
      // when another prompt draws other pixels: the sampler saw the mask.
      function StrokePart(W, H, Left, Top, Right, Bottom: integer): string;
      var
        RequestBody, StrokeBytes: string;

        function MakeStroke(const Prompt: string): boolean;
        begin
          RequestBody := StringReplace(StartBody('"strength": 1, ' + UploadField(
            Server.PostUpload(SamplePng(W, H, false))) + ', ' + MaskField(
            Server.PostUpload(MaskPng(W, H, Left, Top, Right, Bottom)))),
            'a red cat', Prompt, []);
          Result := GenerateImage(RequestBody, 'done');
        end;

      begin
        if not MakeStroke('a red cat') then Exit(Phases);
        Result := PartOfOutput();
        StrokeBytes := ServedPng(Server.OutputOfJob(), PngWidth, PngHeight);
        if MakeStroke('a blue house on a hill') and (StrokeBytes <> '') and
          (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) <> StrokeBytes)
          then Result := Result + ', by the prompt';
      end;

      // "mask_upload": the refusals, the pixels changed and kept, thin strokes,
      // the steps of each sampler, Stop, the saved files used again.
      procedure MaskChecks();
      var
        MaskId, OffCropId, SmallId, Id, PartBytes, StepCounts, Part: string;
        SamplerId, StrengthText: string;
        AreStepsRight: boolean;
      begin
        UploadId := Server.PostUpload(SamplePng(48, 16, false));
        // Columns 20 to 27 are 4 to 11 of the centred 16 x 16 part.
        MaskId := Server.PostUpload(MaskPng(48, 16, 20, 4, 27, 9));
        OffCropId := Server.PostUpload(MaskPng(48, 16, 0, 0, 15, 15));
        SmallId := Server.PostUpload(MaskPng(16, 16, 0, 0, 15, 15));
        ErrorCodes := Server.Refusal('/api/image', StartBody(MaskField(MaskId))) +
          ', ' + Server.Refusal('/api/image', '{"prompt": "x", "model":' +
          ' "pico-qwen", ' + UploadField(UploadId) + ', ' + MaskField(MaskId) +
          '}') + ', ' +
          Server.Refusal('/api/image', StartBody(UploadField(UploadId) + ', ' +
          MaskField(SmallId))) + ', ' +
          Server.Refusal('/api/image', StartBody(UploadField(UploadId) + ', ' +
          MaskField(OffCropId))) + ', ' +
          Server.Refusal('/api/image', StartBody(UploadField(UploadId) + ', ' +
          MaskField('nope'))) + ', ' +
          Server.Refusal('/api/image', StartBody(UploadField(UploadId) + ', ' +
          MaskField(UploadId))) + ', ' +
          Server.Refusal('/api/image', StartBody(UploadField(UploadId) +
          ', "mask_upload": 5')) + ', ' +
          Server.Refusal('/api/image', StartBody(UploadField(UploadId) +
          ', "karras_sigmas": true, ' + MaskField(MaskId))) + ', ' +
          Server.Refusal('/api/image', StartBody(UploadField(UploadId) +
          ', "highres_fix": {"scale": 2}, ' + MaskField(MaskId))) + ', ' +
          Server.Refusal('/api/image', StartBody(UploadField('nope') + ', ' +
          MaskField(MaskId))) + ', ' +
          Server.Refusal('/api/image', StartBody('"output": {"kind": "image",' +
          ' "id": "20200101-000000-000"}, ' + MaskField(MaskId)));
        Check((ErrorCodes = '400 mask_without_image, 400 mask_not_offered, 400' +
          ' mask_size_mismatch, 400 mask_empty, 404 mask_unknown, 400' +
          ' mask_invalid, 400 mask_invalid, 400 karras_sigmas_unused, 400' +
          ' start_image_highres_fix, 404 upload_unknown, 404 source_unknown')
          and IsWaiting(UploadId) and IsWaiting(MaskId) and
          IsWaiting(OffCropId) and IsWaiting(SmallId), 'image: the refusals of' +
          ' a mask, also of one the centred crop cuts off, leave the picture' +
          ' and the mask waiting: ' + ErrorCodes);
        Uploads.Discard(OffCropId);
        Uploads.Discard(SmallId);

        IsDone := GenerateImage(StartBody(UploadField(UploadId) + ', ' +
          MaskField(MaskId)), 'done');
        Output := Server.OutputOfJob();
        if not (IsDone and (Output <> nil)) then
        begin
          Check(false, 'image: a mask makes an image: ' + Phases);
          exit;
        end;
        Id := Output.Get('id', '');
        PartBytes := ServedPng(Output, PngWidth, PngHeight);
        Part := PartOfOutput();
        Check((Part = '48 marked, 48 changed, 0 outside') and
          (InputPixel(0, 1) = '16x16 91,103,16'), 'image: a mask changes the' +
          ' marked pixels, and every other pixel is the input''s: ' + Part);
        Check((Output.Get('mask_url', '') = '/files/image/' + Id + '.mask.png')
          and Output.Objects['settings'].Get('mask', false) and
          not Output.Objects['settings'].Get('karras_sigmas', true) and
          (Output.Objects['settings'].Find('_mask_file') = nil) and
          (Output.Objects['info'].Get('sampler', '') = 'dpm++2m') and
          not Output.Objects['info'].Get('karras_sigmas', true) and
          not IsWaiting(UploadId) and not IsWaiting(MaskId), 'image: the record' +
          ' of a mask has mask_url, "mask" and the default Karras schedule' +
          ' turned off; both uploads are gone: ' + Output.AsJSON);
        IsDone := GenerateImage(StartBody(UploadField(Server.PostUpload(
          FileBytes(ImageDir + Id + '.input.png'))) + ', ' + MaskField(
          Server.PostUpload(FileBytes(ImageDir + Id + '.mask.png')))), 'done');
        Check(IsDone and (PartBytes <> '') and (ServedPng(Server.OutputOfJob(),
          PngWidth, PngHeight) = PartBytes), 'image: the saved input and mask,' +
          ' sent again, make the same PNG bytes ' + Phases);

        // Pixel (5, 5) of the image: not the first pixel of its latent cell.
        Part := StrokePart(16, 16, 5, 5, 5, 5);
        // Column (200 - 120) * 16 div 240 = 5, rows 2 to 13.
        Part := Part + '; ' + StrokePart(480, 240, 200, 30, 201, 209);
        Check(Part = '1 marked, 1 changed, 0 outside, by the prompt; 12 marked,' +
          ' 12 changed, 0 outside, by the prompt', 'image: one marked pixel, and' +
          ' a 2-pixel stroke on a 480 x 240 picture, are redrawn by the' +
          ' prompt: ' + Part);

        StepCounts := '';
        AreStepsRight := true;
        for SamplerId in csWebUIOfferedSamplerIds do
          for StrengthText in TStringArray.Create('0.5', '1') do
          begin
            IsDone := GenerateImage(StartBody('"sampler": "' + SamplerId +
              '", "strength": ' + StrengthText + ', "output": {"kind": "image",' +
              ' "id": "' + PlainId + '"}, ' + MaskField(Server.PostUpload(
              MaskPng(16, 16, 4, 4, 9, 9)))), 'done');
            AreStepsRight := AreStepsRight and IsDone and
              (Pos(' 0 outside', PartOfOutput()) > 0) and
              (Server.JobObject.Get('step_count', 0) =
              Server.OutputOfJob().Objects['info'].Get('step_count', -1));
            if IsDone then
              StepCounts := StepCounts + Format(' %s at %s: %d of %d', [SamplerId,
                StrengthText, Server.OutputOfJob().Objects['info'].Get(
                'step_count', -1), Server.JobObject.Get('step_count', 0)]);
          end;
        Check(AreStepsRight, 'image: with a mask each sampler runs the steps' +
          ' the job shows:' + StepCounts);

        UploadId := Server.PostUpload(SamplePng(20, 30, false));
        MaskId := Server.PostUpload(MaskPng(20, 30, 8, 8, 12, 20));
        IsDone := WatchImage(StartBody('"strength": 1, ' + UploadField(UploadId) +
          ', ' + MaskField(MaskId)), 'Step 2', 'cancelled');
        Check(IsDone and (Server.OutputOfJob() = nil) and
          not IsWaiting(UploadId) and not IsWaiting(MaskId) and
          (FilesIn(ImageDir, '.tmp') = ''), 'image: Stop with a mask leaves no' +
          ' file, and both uploads are gone:' + Details);
        IsDone := GenerateImage(csPlainRequest, 'done') and (ServedPng(
          Server.OutputOfJob(), PngWidth, PngHeight) = PlainBytes) and
          GenerateImage(StartRequest, 'done');
        Check(IsDone and (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) =
          StartBytes) and (Server.OutputOfJob().Find('mask_url') = nil),
          'image: a plain image and a start image have identical PNG bytes' +
          ' before and after images with a mask ' + Phases);
      end;

    begin
      UploadId := Server.PostUpload(SamplePng(48, 16, false));
      ErrorCodes := Server.Refusal('/api/image', '{"prompt": "x", "model":' +
        ' "pico-qwen", ' + UploadField(UploadId) + '}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "model": "pico-qwen",' +
        ' "strength": 0.5}') + ', ' +
        Server.Refusal('/api/image', StartBody('"strength": 0.5')) + ', ' +
        Server.Refusal('/api/image', StartBody('"strength": 0, ' +
        UploadField(UploadId))) + ', ' +
        Server.Refusal('/api/image', StartBody('"strength": 0.00001, ' +
        UploadField(UploadId))) + ', ' +
        Server.Refusal('/api/image', StartBody('"strength": 1.5, ' +
        UploadField(UploadId))) + ', ' +
        Server.Refusal('/api/image', StartBody('"strength": "x", ' +
        UploadField(UploadId))) + ', ' +
        Server.Refusal('/api/image', StartBody('"highres_fix": {"scale": 2}, ' +
        UploadField(UploadId))) + ', ' +
        Server.Refusal('/api/image', StartBody('"strength": 0.2, ' +
        UploadField(UploadId))) + ', ' +
        Server.Refusal('/api/image', StartBody('"output": {"kind": "image",' +
        ' "id": "20200101-000000-000"}, ' + UploadField(UploadId))) + ', ' +
        Server.Refusal('/api/image', StartBody('"output": {"kind": "image",' +
        ' "id": "20200101-000000-000"}'));
      Check((ErrorCodes = '400 start_image_not_offered, 400' +
        ' start_image_not_offered, 400 strength_without_image, 400' +
        ' strength_out_of_range, 400 strength_out_of_range, 400' +
        ' strength_out_of_range, 400 strength_out_of_range, 400' +
        ' start_image_highres_fix, 400 start_image_steps_too_few, 400' +
        ' source_missing, 404 source_unknown') and IsWaiting(UploadId),
        'image: the refusals of a picture to start from leave the upload' +
        ' waiting: ' + ErrorCodes);

      IsDone := GenerateImage(csPlainRequest, 'done');
      PlainBytes := ServedPng(Server.OutputOfJob(), PngWidth, PngHeight);
      if IsDone then PlainId := Server.OutputOfJob().Get('id', '');
      IsDone := WatchImage(StartBody('"strength": 0.5, "name": "photo.png", ' +
        UploadField(UploadId)), '', 'done');
      Output := Server.OutputOfJob();
      if IsDone and (Output <> nil) then
      begin
        Info := Output.Objects['info'];
        Settings := Output.Objects['settings'];
        StartBytes := ServedPng(Output, PngWidth, PngHeight);
        Check((StartBytes <> '') and (StartBytes <> PlainBytes) and
          (PngWidth = 16) and (PngHeight = 16) and
          (Info.Get('steps', 0) = 4) and (Info.Get('step_count', 0) = 2) and
          (Info.Get('input_width', 0) = 48) and (Info.Get('input_height', 0) = 16)
          and (Server.JobObject.Get('step', 0) = 2) and
          (Server.JobObject.Get('step_count', 0) = 2) and
          (Pos('Image · a red cat', Server.JobObject.Get('title', '')) = 1) and
          (Settings.Get('strength', 0.0) = 0.5) and
          (Settings.Objects['source'].AsJSON =
          '{ "kind" : "upload", "name" : "photo.png" }') and
          (Settings.Count = 7) and not IsWaiting(UploadId),
          'image: a start image at strength 0.5 runs 2 of the 4 steps asked;' +
          ' settings keep the source and the strength; the upload is gone: ' +
          Output.AsJSON);
        // Column 16 of the 48 x 16 picture: 16 * 37 + 11, 16 * 5 + 23, 16.
        Check(InputPixel(0, 1) = '16x16 91,103,16', 'image: the input kept is' +
          ' the centre of the 48 x 16 picture at the output''s size: ' +
          InputPixel(0, 1));
        Check((Pos(csWebUIImageReadingSourceText, Details) > 0) and
          (Pos('Step 1 of 2', Details) > 0) and
          (Pos('to edit', Details) = 0) and (Pos('new size', Details) = 0) and
          (Phases = '[]'), 'image: a start image reports "Reading the image",' +
          ' then its own steps:' + Details + ' ' + Phases);
      end
      else Check(false, 'image: a start image makes an image: ' + Phases);

      StartRequest := StartBody('"output": {"kind": "image", "id": "' + PlainId +
        '"}');
      IsDone := GenerateImage(StartRequest, 'done');
      StartBytes := ServedPng(Server.OutputOfJob(), PngWidth, PngHeight);
      IsSame := IsDone and (StartBytes <> '') and (StartBytes <> PlainBytes) and
        SameValue(Server.OutputOfJob().Objects['settings'].Get('strength', 0.0),
        0.6, 1e-9) and
        (Server.OutputOfJob().Objects['settings'].Objects['source'].Get('id', '') =
        PlainId) and GenerateImage(StartRequest, 'done') and
        (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) = StartBytes);
      Check(IsSame and FileExists(ImageDir + PlainId + '.png'), 'image: an' +
        ' earlier output starts an image at the default strength 0.6 and stays;' +
        ' the same seed gives identical PNG bytes ' + Phases);
      IsSame := GenerateImage(csPlainRequest, 'done') and (PlainBytes <> '') and
        (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) = PlainBytes);
      UploadId := Server.PostUpload(SamplePng(20, 30, false));
      IsDone := WatchImage(StartBody('"strength": 1, ' + UploadField(UploadId)),
        'Step 2', 'cancelled');
      Check(IsDone and (Server.OutputOfJob() = nil) and not IsWaiting(UploadId)
        and (FilesIn(ImageDir, '.tmp') = ''), 'image: Stop during a start image' +
        ' leaves no file, and the upload is gone:' + Details);
      Check(IsSame and GenerateImage(csPlainRequest, 'done') and
        (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) = PlainBytes),
        'image: a plain image has identical PNG bytes before a start image,' +
        ' after one and after a stopped one ' + Phases);

      IsDone := GenerateImage(StartBody(UploadField(Server.PostUpload(
        SamplePng(16, 16, true)))), 'done');
      // Black at half opacity (alpha $80 of $FF) over white.
      Check(IsDone and (InputPixel(0, 0) = '16x16 127,127,127'), 'image: a' +
        ' see-through picture is laid over white: ' + InputPixel(0, 0));
      IsDone := GenerateImage('{"prompt": "a red cat", "model": "pico-sd",' +
        ' "steps": 4, "size": "wide", ' + UploadField(Server.PostUpload(
        SamplePng(4096, 8, false))) + '}', 'done');
      Body := InputPixel(0, 0);
      Check(IsDone and (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) <> '')
        and (PngWidth = 32) and (PngHeight = 16) and (Pos('32x16 ', Body) = 1),
        'image: a 4096 x 8 picture starts a 32 x 16 image: ' + Body + ' ' +
        Phases);
      IsDone := GenerateImage(StartBody('"sampler": "pndm", "strength": 0.5, ' +
        UploadField(Server.PostUpload(SamplePng(8, 8, false)))), 'done');
      Check(IsDone and (Server.JobObject.Get('step', 0) =
        Server.OutputOfJob().Objects['info'].Get('step_count', -1)) and
        (Pos('16x16 ', InputPixel(0, 0)) = 1), 'image: a start image with PNDM,' +
        ' from a picture smaller than the output ' + Phases);
      MaskChecks();
    end;

    // The same seed gives the same PNG bytes from the first image after a load
    // on, also after another size and after the high res fix.
    procedure SeedRepeatChecks(const Model: string; WithPicture, WithMask,
      WithHighResFix: boolean);
    var
      RepeatFailures, SeedBytes: string;

      // The PNG at Width x 16 from freshly uploaded sources; '' when it failed.
      function SeedImage(Width: integer): string;
      var
        Fields: string;
      begin
        Result := '';
        Fields := '';
        if WithPicture then Fields := ', "strength": 0.8, "upload": "' +
          Server.PostUpload(SamplePng(Width, 16, false)) + '"';
        if WithMask then Fields := Fields + ', "mask_upload": "' +
          Server.PostUpload(MaskPng(Width, 16, 4, 4, 11, 11)) + '"';
        if GenerateImage('{"prompt": "a red cat", "model": "' + Model + '",' +
          ' "steps": 4, "seed": 7, "width": ' + IntToStr(Width) +
          ', "height": 16' + Fields + '}', 'done') then
          Result := ServedPng(Server.OutputOfJob(), PngWidth, PngHeight);
      end;

      procedure Compare(const Moment: string);
      begin
        if SeedImage(16) <> SeedBytes then
          RepeatFailures := RepeatFailures + ' ' + Moment + ';';
      end;

    begin
      // Without this the kept tokenizer and UNet hide the first image's draws.
      IsDone := Server.WaitJob(Server.Submit('/api/unload', ''), 'done', 10000);
      RepeatFailures := '';
      SeedBytes := SeedImage(16);
      IsDone := IsDone and (Pos('"Loaded ', Phases) > 0) and (SeedBytes <> '');
      Compare('the second image');
      if SeedImage(32) = '' then
        RepeatFailures := RepeatFailures + ' the 32 x 16 image;';
      Compare('after another size');
      if WithHighResFix then
      begin
        if not GenerateImage('{"prompt": "a red cat", "model": "' + Model +
          '", "steps": 4, "seed": 7, "highres_fix": {"scale": 2}}', 'done') then
          RepeatFailures := RepeatFailures + ' the high res fix;';
        Compare('after the high res fix');
      end;
      Check(IsDone and (RepeatFailures = ''), Format('image: %s, picture %s,' +
        ' mask %s: the first image after a load and the later ones with its' +
        ' seed have identical PNG bytes; failed:%s %s', [Model,
        BoolToStr(WithPicture, 'yes', 'no'), BoolToStr(WithMask, 'yes', 'no'),
        RepeatFailures, Phases]));
    end;

  begin
    FixtureDir := ExpandFileName(IncludeTrailingPathDelimiter(ClientDir) +
      '../../tests/fixtures') + '/';
    IsFixturePresent := FileExists(FixtureDir + 'tiny_sd15/model_index.json') and
      FileExists(FixtureDir + 'tiny_qwenimage21/model_index.json') and
      FileExists(FixtureDir + 'tiny_wordpiece_tokenizer.json');
    Check(IsFixturePresent, 'image: the tiny Stable Diffusion and Qwen-Image' +
      ' 2.1 fixtures and a WordPiece tokenizer are in ' + FixtureDir);
    if not IsFixturePresent then exit;
    SdDpmDefaults := '{"sampler": "dpm++2m", "karras_sigmas": true}';
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-image-%d', [GetProcessID()]);
    OldCacheDir := HubGetCacheDir;
    UseTestCacheDir(TempRoot);
    SdDir := ExtractFileDir(HubLocalPath('test/pico-sd', 'model_index.json'));
    QwenDir := ExtractFileDir(HubLocalPath('test/pico-qwen', 'model_index.json'));
    CopyFixtureTree(FixtureDir + 'tiny_sd15', SdDir);
    // A scheduler the library has no sampler for: it runs DDIM and says so.
    Body := ExtractFileDir(HubLocalPath('test/pico-sd-odd', 'model_index.json'));
    CopyFixtureTree(FixtureDir + 'tiny_sd15', Body);
    WriteTextFile(Body + '/scheduler/scheduler_config.json',
      '{"_class_name": "KDPM2DiscreteScheduler", "beta_end": 0.012,' +
      ' "beta_schedule": "scaled_linear", "beta_start": 0.00085,' +
      ' "num_train_timesteps": 1000, "prediction_type": "epsilon",' +
      ' "steps_offset": 1, "timestep_spacing": "leading"}');
    CopyFixtureTree(FixtureDir + 'tiny_sd15_inpaint', ExtractFileDir(
      HubLocalPath('test/pico-sd-inpaint', 'model_index.json')));
    // The model's own scheduler Euler a draws noise each step.
    Body := ExtractFileDir(HubLocalPath('test/pico-sd-euler-a',
      'model_index.json'));
    CopyFixtureTree(FixtureDir + 'tiny_sd15', Body);
    CopyFixture(FixtureDir + 'tiny_sd15_ip2p/scheduler/scheduler_config.json',
      Body + '/scheduler/scheduler_config.json');
    CopyFixtureTree(FixtureDir + 'tiny_qwenimage21', QwenDir);
    // Test seam: the pico Qwen-Image has no word list; a WordPiece one whose
    // 255 ids fit its 300-id text encoder stands in for Qwen's BPE tokenizer.
    QwenTokenizerFile := QwenDir + '/processor/tokenizer.json';
    QwenVaeFile := QwenDir + '/vae/diffusion_pytorch_model.safetensors';
    Catalogue := TWebUICheckpointCatalogue.Create;
    Check(Pos('sizes item 1, fields "width" and "height" must be multiples of' +
      ' 8 for family "stable-diffusion".', CatalogueError(ImageCatalogueText(
      '[{"name": "Odd", "width": 20, "height": 16}]', '{}'))) > 0,
      'image: the catalogue loader refuses a Stable Diffusion size that is not' +
      ' a multiple of 8');
    Check((Pos('sizes item 1, fields "width" and "height" must be whole numbers' +
      ' from 16 to 1024.', CatalogueError(ImageCatalogueText(
      '[{"name": "Tall", "width": 512, "height": 1032}]', '{}'))) > 0) and
      (Pos('sizes item 1, "width" times "height" must be at most 524288.',
      CatalogueError(ImageCatalogueText('[{"name": "Big", "width": 1024,' +
      ' "height": 1024}]', '{}'))) > 0),
      'image: the catalogue loader refuses a Stable Diffusion preset beyond' +
      ' twice the native side (512) or twice its pixel count');
    Check(Pos('field "defaults", "steps" must be a whole number from 2 to 100.',
      CatalogueError(ImageCatalogueText('[{"name": "Square", "width": 16,' +
      ' "height": 16}]', '{"steps": 1}'))) > 0,
      'image: the catalogue loader refuses Qwen-Image defaults.steps 1');
    SdDpmDefaults := '{"sampler": "dpm++3m"}';
    Body := CatalogueError(ImageCatalogueText('[{"name": "Square", "width": 16,' +
      ' "height": 16}]', '{}'));
    SdDpmDefaults := '{"sampler": "ddim", "karras_sigmas": true}';
    ErrorCodes := CatalogueError(ImageCatalogueText('[{"name": "Square",' +
      ' "width": 16, "height": 16}]', '{}'));
    SdDpmDefaults := '{"karras_sigmas": true}';
    Check((Pos('field "defaults", "sampler" must be "auto", "dpm++2m", "euler",' +
      ' "ddim" or "pndm".', Body) > 0) and
      (Pos('field "defaults", "karras_sigmas" true needs a "sampler" that uses' +
      ' Karras sigmas: "dpm++2m" or "euler".',
      ErrorCodes) > 0) and (Pos('"karras_sigmas" true needs a "sampler"',
      CatalogueError(ImageCatalogueText('[{"name": "Square", "width": 16,' +
      ' "height": 16}]', '{}'))) > 0),
      'image: the catalogue loader refuses an unknown defaults.sampler and' +
      ' defaults.karras_sigmas true with DDIM or with the model''s own: ' + Body +
      ' / ' + ErrorCodes);
    SdDpmDefaults := '{"sampler": "dpm++2m", "karras_sigmas": true}';
    Check(Pos('fields "defaults", "sampler" and "karras_sigmas" do not belong to' +
      ' family "qwen-image-2.1", which has no sampler choice.',
      CatalogueError(ImageCatalogueText('[{"name": "Square", "width": 16,' +
      ' "height": 16}]', '{"sampler": "euler"}'))) > 0,
      'image: the catalogue loader refuses a sampler default for Qwen-Image');
    SdDpmDefaults := '{"sampler": "euler-a"}';
    Body := CatalogueError(ImageCatalogueText('[{"name": "Square", "width": 16,' +
      ' "height": 16}]', '{}'));
    SdDpmDefaults := '{"sampler": "dpm++2m-sde", "karras_sigmas": true}';
    ErrorCodes := CatalogueError(ImageCatalogueText('[{"name": "Square",' +
      ' "width": 16, "height": 16}]', '{}'));
    SdDpmDefaults := '{"karras_sigmas": false}';
    Check((Pos('field "defaults", "sampler" must be', Body) > 0) and
      (Pos('field "defaults", "sampler" must be', ErrorCodes) > 0) and
      (CatalogueError(ImageCatalogueText('[{"name": "Square", "width": 16,' +
      ' "height": 16}]', '{}')) = ''),
      'image: the catalogue loader refuses Euler a and DPM++ 2M SDE as a default' +
      ' sampler (not offered), and accepts defaults.karras_sigmas false without' +
      ' a sampler');
    SdDpmDefaults := '{"highres_scale": 3, "highres_strength": 0.4}';
    Body := CatalogueError(ImageCatalogueText('[{"name": "Square", "width": 16,' +
      ' "height": 16}]', '{}'));
    SdDpmDefaults := '{"highres_scale": 1.5, "highres_strength": 0}';
    ErrorCodes := CatalogueError(ImageCatalogueText('[{"name": "Square",' +
      ' "width": 16, "height": 16}]', '{}'));
    SdDpmDefaults := '{"highres_scale": 1.5, "highres_strength": 0.4}';
    Check((Pos('field "defaults", "highres_scale" must be 1.5 or 2.', Body) > 0)
      and (Pos('field "defaults", "highres_strength" must be a number above 0',
      ErrorCodes) > 0) and (CatalogueError(ImageCatalogueText('[{"name":' +
      ' "Square", "width": 16, "height": 16}]', '{}')) = '') and
      (Pos('fields "defaults", "highres_scale" and "highres_strength" do not' +
      ' belong to family "qwen-image-2.1"', CatalogueError(ImageCatalogueText(
      '[{"name": "Square", "width": 16, "height": 16}]',
      '{"highres_scale": 2}'))) > 0),
      'image: the catalogue loader takes a high res fix default scale the page' +
      ' offers and a strength in (0, 1] for Stable Diffusion, and refuses' +
      ' others and any for Qwen-Image: ' + Body + ' / ' + ErrorCodes);
    SdDpmDefaults := '{"sampler": "dpm++2m", "karras_sigmas": true}';
    Catalogue.LoadFromJSONText(ImageCatalogueText('[{"name": "Square", "width":' +
      ' 16, "height": 16}, {"name": "Wide", "width": 32, "height": 16}]',
      '{"steps": 2}'), 'image-test.json');
    Uploads := TWebUIUploadStore.Create(TempRoot + '/data/' + csWebUIUploadsFolder);
    Server := TGenerateTestServer.Create(ClientDir, TempRoot + '/data', Catalogue);
    try
      Uploads.RemoveAllFiles();
      Server.Handler.AddFeature(TWebUIUploadsFeature.Create(Uploads));
      Server.Handler.AddFeature(TWebUIImageFeature.Create(Catalogue,
        Server.Store, Uploads));
      ImageDir := Server.Store.KindDir('image');
      Body := Server.Start('image');
      Check((Server.Code = 200) and (Pos('"outputs" : []', Body) > 0),
        'image: GET /api/outputs/image answers an empty list');
      Body := Server.Call('GET', '/api/checkpoints/pico-sd', '');
      Check((Pos('"limits" : { "max_prompt_chars" : 1000, "negative_prompt" :' +
        ' true, "negative_prompt_needs_guidance" : true, "size_multiple" : 2,' +
        ' "side_min" : 2, "side_max" : 32, "pixels_max" : 512, "steps_min" : 1,' +
        ' "steps_max" : 100, "guidance_min" : ', Body) > 0) and
        (Pos('"defaults" : { "steps" : 25, "guidance" : 7.5000000000000000E+000,' +
        ' "width" : 16, "height" : 16, "sampler" : "auto", "karras_sigmas" :' +
        ' false, "highres_scale" : 1.5000000000000000E+000, "highres_strength"' +
        ' : 5.0000000000000000E-001 }', Body) > 0),
        'image: GET /api/checkpoints/<id> gives the pico SD limits (side multiple 2' +
        ' from its VAE config, sides to twice its native 16 and pixels to twice' +
        ' 16 x 16) and defaults (25 steps, guidance 7.5, the first size)');
      Check(Pos('"samplers" : [{ "id" : "dpm++2m", "name" : "DPM++ 2M",' +
        ' "uses_karras_sigmas" : true }, { "id" : "euler", "name" : "Euler",' +
        ' "uses_karras_sigmas" : true }, { "id" : "ddim", "name" : "DDIM",' +
        ' "uses_karras_sigmas" : false }, { "id" : "pndm", "name" : "PNDM",' +
        ' "uses_karras_sigmas" : false }], "model_sampler" : { "id" : "ddim",' +
        ' "name" : "DDIM", "karras_sigmas" : false, "notice" : "" } }', Body) > 0,
        'image: the pico SD details offer four samplers (no Euler a, DPM++ 2M' +
        ' SDE or LCM) and name the' +
        ' model''s own, DDIM from its scheduler config; its defaults are the' +
        ' model''s own ("auto") without Karras sigmas: ' + Body);
      Check(Pos('"seed_max" : 2147483647, "highres_fix" : { "scales" :' +
        ' [1.5000000000000000E+000, 2.0000000000000000E+000], "scale_max" :' +
        ' 4.0000000000000000E+000 }, "start_image" : { "strength_default" :' +
        ' 5.9999999999999998E-001, "input_pixels_max" : 4194304,' +
        ' "input_side_max" : 4096, "upload_bytes_max" : 33554432, "mask" :' +
        ' true }, "samplers" :', Body) > 0,
        'image: the pico SD limits offer the high res fix at 1.5 and 2 (at most' +
        ' 4 through the API) with no pixel limit of its own, and a picture to' +
        ' start from, also with a mask: ' + Body);
      Body := Server.Call('GET', '/api/checkpoints/pico-sd-dpm', '');
      Check(Pos('"defaults" : { "steps" : 25, "guidance" :' +
        ' 7.5000000000000000E+000, "width" : 16, "height" : 16, "sampler" :' +
        ' "dpm++2m", "karras_sigmas" : true, "highres_scale" :' +
        ' 1.5000000000000000E+000, "highres_strength" : 5.0000000000000000E-001' +
        ' }', Body) > 0,
        'image: an entry whose catalogue defaults name DPM++ 2M with Karras' +
        ' sigmas reports them as its defaults: ' + Body);
      Body := Server.Call('GET', '/api/checkpoints/pico-sd-odd', '');
      Check(Pos('"model_sampler" : { "id" : "ddim", "name" : "DDIM",' +
        ' "karras_sigmas" : false, "notice" : "scheduler \"KDPM2DiscreteScheduler\"' +
        ' has no sampler here; sampling with DDIM" }', Body) > 0,
        'image: a scheduler config the library has no sampler for runs DDIM' +
        ' as the model''s own, and the details carry the library''s notice: ' +
        Body);
      Body := Server.Call('GET', '/api/checkpoints/pico-qwen', '');
      Check((Pos('"samplers" : [] }', Body) > 0) and (Pos('"model_sampler"',
        Body) = 0) and (Pos('"sampler" :', Body) = 0) and
        (Pos('highres', Body) = 0) and (Pos('start_image', Body) = 0),
        'image: the Qwen-Image details offer no sampler, no high res fix and' +
        ' no picture to start from: ' +
        Body);
      Check((Pos('"negative_prompt_needs_guidance" : true, "size_multiple" : 32,' +
        ' "side_min" : 32, "side_max" : 2048, "pixels_max" : 2097152,' +
        ' "steps_min" : 2,', Body) > 0) and
        (Pos('"defaults" : { "steps" : 2, "guidance" : 1.0000000000000000E+000,' +
        ' "width" : 64, "height" : 64 }', Body) > 0),
        'image: the Qwen-Image limits (multiple 32, twice the native 1024, at' +
        ' least 2 steps, negative prompt only with guidance) and defaults (the' +
        ' catalogue''s steps)');

      ErrorCodes := Server.Refusal('/api/image', '{}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": " \n "}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "' + StringOfChar('a',
        csWebUIImageMaxPromptChars + 1) + '"}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "negative_prompt": 5}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "negative_prompt": "' +
        StringOfChar('a', csWebUIImageMaxPromptChars + 1) + '"}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "size": "Huge"}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "width": 16}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "width": 17,' +
        ' "height": 16}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "width": 16,' +
        ' "height": 8194}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "model": "pico-qwen",' +
        ' "width": 48, "height": 64}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "width": 34,' +
        ' "height": 16}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "width": 32,' +
        ' "height": 32}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "model": "pico-qwen",' +
        ' "width": 2048, "height": 2048}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "steps": 0}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "model": "pico-qwen",' +
        ' "steps": 1}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "steps": 2.5}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "guidance": 0.5}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "guidance": 21}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "seed": -1}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "seed": "abc"}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "model": "nope"}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "model": "absent-speech"}') +
        ', ' + Server.Refusal('/api/image', '{"prompt": "x", "model":' +
        ' "absent-sd"}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "model": 5}');
      Check(ErrorCodes = '400 prompt_empty, 400 prompt_empty, 400 prompt_too_long,' +
        ' 400 negative_prompt_invalid, 400 negative_prompt_too_long,' +
        ' 400 size_invalid, 400 size_invalid, 400 size_invalid,' +
        ' 400 size_invalid, 400 size_invalid, 400 size_invalid,' +
        ' 400 size_too_large, 400 size_too_large, 400 steps_out_of_range,' +
        ' 400 steps_out_of_range, 400 steps_out_of_range,' +
        ' 400 guidance_out_of_range, 400 guidance_out_of_range,' +
        ' 400 seed_invalid, 400 seed_invalid, 404 unknown_model,' +
        ' 400 wrong_model, 409 model_not_downloaded, 400 invalid_model',
        'image: POST /api/image refuses bad requests on the HTTP thread: ' +
        ErrorCodes);
      ErrorCodes := Server.Refusal('/api/image', '{"prompt": "x", "sampler":' +
        ' "dpm++3m"}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "sampler": 5}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "sampler": "lcm"}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "sampler": "euler-a"}') +
        ', ' + Server.Refusal('/api/image', '{"prompt": "x", "sampler":' +
        ' "dpm++2m-sde", "karras_sigmas": true}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "karras_sigmas": "yes"}') +
        ', ' + Server.Refusal('/api/image', '{"prompt": "x", "sampler": "ddim",' +
        ' "karras_sigmas": true}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "karras_sigmas": true}') +
        ', ' + Server.Refusal('/api/image', '{"prompt": "x", "model":' +
        ' "pico-qwen", "sampler": "euler"}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "model": "pico-qwen",' +
        ' "karras_sigmas": false}');
      Check(ErrorCodes = '400 sampler_unknown, 400 sampler_unknown,' +
        ' 400 sampler_unknown, 400 sampler_unknown, 400 sampler_unknown,' +
        ' 400 karras_sigmas_invalid,' +
        ' 400 karras_sigmas_unused, 400 karras_sigmas_unused,' +
        ' 400 sampler_not_offered, 400 sampler_not_offered',
        'image: POST /api/image refuses an unknown sampler (LCM, Euler a and' +
        ' DPM++ 2M SDE are not offered),' +
        ' a karras_sigmas that is not true or false, Karras sigmas with DDIM or' +
        ' with the model''s own (DDIM), and any sampler field for Qwen-Image: ' +
        ErrorCodes);
      ErrorCodes := Server.Refusal('/api/image', '{"prompt": "x",' +
        ' "highres_fix": 2}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "highres_fix": {}}') +
        ', ' + Server.Refusal('/api/image', '{"prompt": "x", "highres_fix":' +
        ' {"scale": 2, "size": 3}}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "highres_fix":' +
        ' {"scale": 1}}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "highres_fix":' +
        ' {"scale": 4.5}}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "highres_fix":' +
        ' {"scale": 1.00001}}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "highres_fix":' +
        ' {"scale": 1.01}}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "highres_fix":' +
        ' {"scale": 2, "strength": 0}}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "highres_fix":' +
        ' {"scale": 2, "strength": 1.5}}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "size": "Wide",' +
        ' "highres_fix": {"scale": 1.5}}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "steps": 1,' +
        ' "highres_fix": {"scale": 2}}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "steps": 3,' +
        ' "highres_fix": {"scale": 2, "strength": 0.3}}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "model": "pico-qwen",' +
        ' "highres_fix": {"scale": 2}}') + ', ' +
        Server.Refusal('/api/image', '{"prompt": "x", "highres_fix":' +
        ' {"scale": 3}}');
      Body := Server.Call('POST', '/api/image', '{"prompt": "x", "highres_fix":' +
        ' {"scale": 3}}');
      Check((ErrorCodes = '400 highres_fix_invalid, 400 highres_fix_invalid,' +
        ' 400 highres_fix_invalid, 400 highres_scale_out_of_range,' +
        ' 400 highres_scale_out_of_range, 400 highres_scale_out_of_range,' +
        ' 400 highres_size_unchanged, 400 highres_strength_out_of_range,' +
        ' 400 highres_strength_out_of_range, 400 highres_size_too_large,' +
        ' 400 highres_steps_too_few, 400 highres_steps_too_few,' +
        ' 400 highres_fix_not_offered, 400 highres_size_too_large') and
        (Pos('With the high res fix, 16 × 16 pixels become 48 × 48 pixels; a' +
        ' side may be at most 32 pixels. Choose a smaller size, or turn \"High' +
        ' res fix\" off.', Body) > 0),
        'image: POST /api/image refuses a high res fix that is not {"scale",' +
        ' "strength"?}, a scale outside (1, 4] once rounded to 4 decimals' +
        ' (1.00001), a scale that leaves the size (1.01), a strength outside' +
        ' (0, 1], an' +
        ' enlarged side above side_max (32 x 16 at 1.5: 48), Steps times' +
        ' strength below one step, and any for Qwen-Image: ' + ErrorCodes +
        ' / ' + Body);
      Check(Server.JobSystem.Jobs.Count() = 0, 'image: no refused request made a job');

      // Stable Diffusion: the pico checkpoint, 3 DDIM steps.
      IsDone := GenerateImage(csSevenSeedRequest, 'done');
      Check(IsDone and (Server.Reply.Objects['job'].Get('kind', '') = 'image') and
        (Pos('Image ', Server.Reply.Objects['job'].Get('title', '')) = 1) and
        (Pos(' a red cat', Server.Reply.Objects['job'].Get('title', '')) > 0),
        'image: POST /api/image returns the image job titled after the prompt,' +
        ' and the pico Stable Diffusion makes an image ' + Phases);
      Check(IsDone and (Pos('["Loading Pico SD", "Reading the settings",' +
        ' "Running on CPU", "Weights: int8 UNet and text encoder, fp32 image' +
        ' decoder", "Reading the text encoder", "Reading the image' +
        ' network", "Reading the image decoder", "Loaded Pico SD"]', Phases) = 1),
        'image: the load phases name each part the pipeline reads: ' + Phases);
      Output := Server.OutputOfJob();
      if Output <> nil then
      begin
        Info := Output.Objects['info'];
        FirstId := Output.Get('id', '');
        FirstBytes := ServedPng(Output, PngWidth, PngHeight);
        SdBytes := FirstBytes;
        Check((FirstBytes <> '') and (PngWidth = 16) and (PngHeight = 16) and
          (Info.Get('width', 0) = 16) and (Info.Get('height', 0) = 16) and
          (Pos('.png', Output.Get('url', '')) > 0),
          Format('image: GET %s serves a %d x %d PNG, the first size', [
          Output.Get('url', ''), PngWidth, PngHeight]));
        Check((Info.Get('seed', 0) = 7) and (Info.Get('steps', 0) = 3) and
          (Info.Get('step_count', 0) = 3) and (Info.Get('guidance', 0.0) = 7.5) and
          (Info.Get('scheduler', '') = 'DDIMScheduler') and
          (Info.Find('elapsed_seconds') is TJSONNumber) and
          (Server.JobObject.Get('step', -1) = 3) and
          (Server.JobObject.Get('step_count', -1) = 3) and
          (Server.JobObject.Get('detail', '') = csWebUIImageFinishingText) and
          (Output.Objects['settings'].AsJSON = '{ "prompt" : "a red cat",' +
          ' "width" : 16, "height" : 16, "steps" : 3, "seed" : 7 }'),
          'image: info holds size, steps, the resolved guidance, seed and' +
          ' scheduler; the job reports step 3 of 3, then "' +
          csWebUIImageFinishingText + '"; settings what was asked: ' +
          Output.AsJSON);
      end;

      IsDone := GenerateImage('{"prompt": "a red cat", "steps": 3, "seed": 7,' +
        ' "model": null, "negative_prompt": null, "guidance": null,' +
        ' "size": null}', 'done');
      Check(IsDone and (FirstBytes <> '') and
        (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) = FirstBytes) and
        (Server.JobObject.Arrays['phases'].Count = 0),
        'image: the same seed again gives identical PNG bytes with no load;' +
        ' null fields mean the defaults ' + Phases);

      // Samplers on the kept pipeline: no part is read for a change.
      Check((SdBytes <> '') and (SamplerImage(', "sampler": "auto"') = SdBytes) and
        (SamplerImage(', "sampler": "ddim", "karras_sigmas": false') = SdBytes),
        'image: "auto" and DDIM (pico SD''s own) give the default image byte for' +
        ' byte ' + Phases);
      Body := '';
      SamplerFailures := '';
      for SamplerPos := 0 to High(csWebUIOfferedSamplerIds) do
        if csWebUIOfferedSamplerIds[SamplerPos] <> 'ddim' then
        begin
          SamplerRequest := ', "sampler": "' + csWebUIOfferedSamplerIds[SamplerPos] +
            '"';
          SamplerBytes := SamplerImage(SamplerRequest);
          if (SamplerBytes = '') or (SamplerBytes = SdBytes) or
            (SamplerImage(SamplerRequest) <> SamplerBytes) or
            (Pos(SamplerBytes, Body) > 0) then
            SamplerFailures := SamplerFailures + ' ' +
              csWebUIOfferedSamplerIds[SamplerPos];
          Body := Body + SamplerBytes;
        end;
      Check((SdBytes <> '') and (SamplerFailures = ''), 'image: DPM++ 2M,' +
        ' Euler and PNDM each make an image other than the' +
        ' default and than each other, the same again for the same seed, and' +
        ' switch without reading a part; failed:' + SamplerFailures + ' ' + Phases);
      SamplerBytes := SamplerImage(', "sampler": "euler", "karras_sigmas": true');
      Body := SamplerImage(', "sampler": "dpm++2m", "karras_sigmas": true');
      DpmBytes := SamplerImage(', "sampler": "dpm++2m"');
      Check((SamplerBytes <> '') and (Body <> '') and (DpmBytes <> '') and
        (SamplerBytes <> SamplerImage(', "sampler": "euler", "karras_sigmas":' +
        ' false')) and (Body <> DpmBytes) and
        (SamplerImage(', "sampler": "dpm++2m", "karras_sigmas": true') = Body),
        'image: Karras sigmas on and off give other images with Euler and with' +
        ' DPM++ 2M; the same again for the same seed ' + Phases);
      Output := Server.OutputOfJob();
      Check((Output <> nil) and (Output.Objects['info'].Get('sampler', '') =
        'dpm++2m') and (Output.Objects['info'].Get('sampler_name', '') =
        'DPM++ 2M') and Output.Objects['info'].Get('karras_sigmas', false) and
        (Output.Objects['info'].Get('step_count', 0) = 3) and
        (Output.Objects['settings'].AsJSON = '{ "prompt" : "a red cat", "width"' +
        ' : 16, "height" : 16, "steps" : 3, "seed" : 7, "sampler" : "dpm++2m",' +
        ' "karras_sigmas" : true }'),
        'image: info names the sampler, its name on the page and the Karras' +
        ' sigmas; settings keep the fields sent: ' + Output.AsJSON);
      IsDone := GenerateImage('{"prompt": "a red cat", "steps": 3, "seed": 7,' +
        ' "sampler": "pndm"}', 'done');
      Check(IsDone and (Server.OutputOfJob().Objects['info'].Get('sampler', '') =
        'pndm') and not Server.OutputOfJob().Objects['info'].Get('karras_sigmas',
        true) and (Server.OutputOfJob().Objects['info'].Get('step_count', 0) = 4),
        'image: PNDM records karras_sigmas false and runs one step more than' +
        ' asked ' + Phases);
      IsDone := GenerateImage('{"prompt": "a red cat", "model": "pico-sd-dpm",' +
        ' "steps": 3, "seed": 7}', 'done');
      Check(IsDone and (Server.OutputOfJob().Objects['info'].Get('sampler', '') =
        'dpm++2m') and Server.OutputOfJob().Objects['info'].Get('karras_sigmas',
        false) and (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) = Body) and
        (Server.OutputOfJob().Objects['settings'].Find('sampler') = nil),
        'image: a request without a sampler runs the entry''s default (DPM++ 2M' +
        ' with Karras sigmas): the same image as asking for it ' + Phases);
      IsDone := GenerateImage('{"prompt": "a red cat", "model": "pico-sd-dpm",' +
        ' "steps": 3, "seed": 7, "sampler": "auto"}', 'done');
      Check(IsDone and (Server.OutputOfJob().Objects['info'].Get('sampler', '') =
        'ddim') and not Server.OutputOfJob().Objects['info'].Get('karras_sigmas',
        true) and (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) = SdBytes),
        'image: "auto" on that entry runs the model''s own DDIM without the' +
        ' entry''s Karras default ' + Phases);
      IsDone := GenerateImage('{"prompt": "a red cat", "model": "pico-sd-dpm",' +
        ' "steps": 3, "seed": 7, "sampler": "euler"}', 'done');
      Check(IsDone and (Server.OutputOfJob().Objects['info'].Get('sampler', '') =
        'euler') and not Server.OutputOfJob().Objects['info'].Get('karras_sigmas',
        true), 'image: Euler on that entry keeps the model''s own Karras setting' +
        ' (off), not the default sampler''s ' + Phases);
      IsDone := GenerateImage('{"prompt": "a red cat", "model": "pico-sd-dpm",' +
        ' "steps": 3, "seed": 7, "karras_sigmas": false}', 'done');
      Check(IsDone and (Server.OutputOfJob().Objects['info'].Get('sampler', '') =
        'dpm++2m') and not Server.OutputOfJob().Objects['info'].Get('karras_sigmas',
        true) and (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) =
        DpmBytes), 'image: karras_sigmas false on that entry runs its default' +
        ' DPM++ 2M without Karras sigmas: the image of pico SD''s DPM++ 2M ' +
        Phases);
      // Back to pico SD for the checks below, which expect it loaded.
      GenerateImage(csSevenSeedRequest, 'done');

      IsDone := GenerateImage('{"prompt": "a red cat", "steps": 3, "seed": 7,' +
        ' "negative_prompt": "blurry"}', 'done');
      Check(IsDone and (SdBytes <> '') and (ServedPng(Server.OutputOfJob(),
        PngWidth, PngHeight) <> SdBytes) and (Server.OutputOfJob().Objects[
        'info'].Get('guidance', 0.0) = 7.5),
        'image: Stable Diffusion at guidance 7.5: the same seed with a negative' +
        ' prompt gives other PNG bytes than without one ' + Phases);
      IsDone := GenerateImage('{"prompt": "a red cat", "steps": 3, "seed": 7,' +
        ' "negative_prompt": "blurry", "guidance": 1}', 'done');
      Body := ServedPng(Server.OutputOfJob(), PngWidth, PngHeight);
      IsDone := IsDone and (Server.OutputOfJob().Objects['info'].Get(
        'guidance', 0.0) = 1);
      Check(IsDone and GenerateImage('{"prompt": "a red cat", "steps": 3,' +
        ' "seed": 7, "guidance": 1}', 'done') and (Body <> '') and
        (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) = Body),
        'image: Stable Diffusion at guidance 1 ignores the negative prompt' +
        ' (identical PNG bytes) and info.guidance records 1');

      IsDone := GenerateImage('{"prompt": "a red cat", "steps": 2, "size":' +
        ' "wide", "negative_prompt": "blurry", "guidance": 3}', 'done');
      Check(IsDone and (Phases = '["Preparing for the new size 32 × 16"] '),
        'image: a new size rebuilds the Stable Diffusion networks from the' +
        ' weights in memory, worded "Preparing", reading nothing: ' + Phases);
      AreAnswersRight := IsDone;
      if IsDone then
      begin
        Info := Server.OutputOfJob().Objects['info'];
        RandomSeedText := IntToStr(Info.Get('seed', -1));
        FirstBytes := ServedPng(Server.OutputOfJob(), PngWidth, PngHeight);
        WideBytes := FirstBytes;
        AreAnswersRight := (PngWidth = 32) and (PngHeight = 16) and
          (Info.Get('guidance', 0.0) = 3) and (Info.Get('steps', 0) = 2) and
          (Info.Get('seed', -1) >= 0) and
          (Server.OutputOfJob().Objects['settings'].Find('seed') = nil) and
          (Server.OutputOfJob().Objects['settings'].Get('negative_prompt', '') =
          'blurry');
      end;
      Check(AreAnswersRight, 'image: a size preset by name ("wide": 32 x 16),' +
        ' the negative prompt and guidance reach the pipeline; without a seed' +
        ' the server picks one and records it (' + RandomSeedText + ') ' + Phases);
      WideRequest := '{"prompt": "a red cat", "steps": 2, "width": 32,' +
        ' "height": 16, "negative_prompt": "blurry", "guidance": 3, "seed": ' +
        RandomSeedText + '}';
      IsDone := GenerateImage(WideRequest, 'done');
      Check(IsDone and (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) =
        FirstBytes), 'image: the recorded seed makes the same image again');

      Body := FilesIn(ImageDir, '.png');
      AreAnswersRight := StopAtStepTwo('{"prompt": "a red cat", "steps": 8,' +
        ' "seed": 7}');
      Check(AreAnswersRight and (RunningStepCount = 8) and (HighestRunningStep < RunningStepCount) and
        (Server.OutputOfJob() = nil) and (FilesIn(ImageDir, '.tmp') = '') and
        (FilesIn(ImageDir, '.png') = Body),
        Format('image: Stop at step %d of %d ends the job cancelled; no image' +
        ' and no .tmp file stay (%s)', [HighestRunningStep, RunningStepCount,
        FilesIn(ImageDir, '')]));

      // The high res fix: 16 x 16, then 32 x 32 (4 DDIM steps, then 2).
      HighResBytes := '';
      IsDone := WatchImage('{"prompt": "a red cat", "steps": 4, "seed": 7,' +
        ' "highres_fix": {"scale": 2}}', '', 'done');
      Output := Server.OutputOfJob();
      if IsDone and (Output <> nil) then
      begin
        Info := Output.Objects['info'];
        HighResBytes := ServedPng(Output, PngWidth, PngHeight);
        Check((HighResBytes <> '') and (PngWidth = 32) and (PngHeight = 32) and
          (Info.Get('width', 0) = 32) and (Info.Get('height', 0) = 32) and
          (Info.Get('steps', 0) = 4) and (Info.Get('step_count', 0) = 6) and
          (Server.JobObject.Get('step', 0) = 6) and
          (Server.JobObject.Get('step_count', 0) = 6) and
          (Output.Objects['settings'].AsJSON = '{ "prompt" : "a red cat",' +
          ' "width" : 16, "height" : 16, "steps" : 4, "seed" : 7,' +
          ' "highres_fix" : { "scale" : 2.0000000000000000E+000, "strength" :' +
          ' 5.0000000000000000E-001 } }') and
          (Pos('Reading', Phases) = 0) and
          (Pos('"Preparing for the new size 32 × 32"]', Phases) > 0),
          Format('image: the high res fix at 2 makes a %d x %d PNG from 16 x 16;' +
          ' settings keep the size asked and the strength used, info the' +
          ' enlarged size and both passes'' 6 steps; the networks are rebuilt' +
          ' for 32 x 32 from memory: %s %s', [PngWidth, PngHeight, Phases,
          Output.AsJSON]));
      end
      else Check(false, 'image: the high res fix makes an image: ' + Phases +
        ' ' + Details);
      Check(IsDone and (Pos(' | Pass 1 of 2 · step 1 of 6', Details) > 0) and
        (Pos('Pass 2 of 2: enlarging to 32 × 32', Details) >
        Pos('Pass 1 of 2 · step 4 of 6', Details)) and
        (Pos('Pass 2 of 2: preparing for 32 × 32', Details) >
        Pos('Pass 2 of 2: enlarging to 32 × 32', Details)) and
        (Pos('Pass 2 of 2: refining at 32 × 32 · step', Details) >
        Pos('Pass 2 of 2: preparing for 32 × 32', Details)) and
        (Pos('Preparing for the new size 32', Details) = 0) and
        (Pos(csWebUIImageFinishingText, Details) >
        Pos('Pass 2 of 2: refining at 32 × 32 · step 6 of 6', Details)),
        'image: the high res fix reports pass 1''s steps, the enlarging (decode,' +
        ' encoder build), the preparing of pass 2, its steps out of both' +
        ' passes'' 6, and "Finishing" only after pass 2:' +
        Details);
      IsDone := GenerateImage('{"prompt": "a red cat", "steps": 4, "seed": 7,' +
        ' "highres_fix": {"scale": 2, "strength": 0.5}}', 'done');
      Check(IsDone and (HighResBytes <> '') and (ServedPng(Server.OutputOfJob(),
        PngWidth, PngHeight) = HighResBytes) and (Phases = '["Preparing for the' +
        ' new size 16 × 16", "Preparing for the new size 32 × 32"] '),
        'image: the same high res request again makes identical PNG bytes, each' +
        ' pass rebuilding for its own size: ' + Phases);
      Body := FilesIn(ImageDir, '.png');
      IsDone := WatchImage('{"prompt": "a red cat", "steps": 4, "seed": 7,' +
        ' "highres_fix": {"scale": 2}}', 'refining', 'cancelled');
      Check(IsDone and (Server.OutputOfJob() = nil) and
        (FilesIn(ImageDir, '.tmp') = '') and (FilesIn(ImageDir, '.png') = Body),
        'image: Stop during the high res fix''s pass 2 ends the job cancelled;' +
        ' no image and no .tmp file stay: ' + Details);
      IsDone := GenerateImage('{"prompt": "a red cat", "steps": 4, "seed": 7,' +
        ' "highres_fix": {"scale": 2}}', 'done');
      Check(IsDone and (HighResBytes <> '') and (ServedPng(Server.OutputOfJob(),
        PngWidth, PngHeight) = HighResBytes),
        'image: after that Stop the same high res request makes identical PNG' +
        ' bytes ' + Phases);

      StartImageChecks();

      // Qwen-Image 2.1: no word list fails the load with the load sentence.
      IsDone := GenerateImage(csQwenSevenSeedRequest, 'failed');
      Check(IsDone and (Pos('Pico Qwen could not be loaded (', Server.JobObject.Get(
        'error', '')) = 1) and (Pos('tokenizer.json is missing',
        Server.JobObject.Get('error', '')) > 0),
        'image: a Qwen-Image checkpoint without processor/tokenizer.json fails' +
        ' to load with the load sentence: ' + Phases);
      CopyFixture(FixtureDir + 'tiny_wordpiece_tokenizer.json', QwenTokenizerFile);

      Server.Handler.Options.TestStepDelayMs := 150;
      JobId := Server.Submit('/api/image', csQwenSevenSeedRequest);
      HasEncodingDetail := false;
      EncodingClockMs := 0;
      StartTick := GetTickCount64();
      repeat
        IsDone := Server.WaitJob(JobId, 'done', 10);
        if (Server.JobObject <> nil) and (Server.JobObject.Get('detail', '') =
          csWebUIImageEncodingText) then
        begin
          HasEncodingDetail := true;
          EncodingClockMs := GeneratingClock();
        end;
      until IsDone or (GetTickCount64() - StartTick > 60000);
      Server.Handler.Options.TestStepDelayMs := 0;
      Phases := '';
      if Server.JobObject <> nil then
        Phases := Server.JobObject.Arrays['phases'].AsJSON;
      Check(IsDone and (Pos('"Loading Pico Qwen", "Reading the settings",' +
        ' "Running on CPU", "Weights: int4 transformer, int8 text encoder,' +
        ' fp32 image decoder", "Reading the text encoder", "Reading the image' +
        ' network", "Reading the image decoder", "Loaded Pico Qwen"]', Phases) > 0),
        'image: Qwen-Image reads each part in its load: ' + Phases);
      Check(IsDone and HasEncodingDetail and (EncodingClockMs > 0) and
        (GeneratingClock() >= EncodingClockMs + 150),
        Format('image: the detail is "%s" while Qwen-Image encodes the prompt,' +
        ' and generating_started_ms restarts at the first step (%d ms later)',
        [csWebUIImageEncodingText, GeneratingClock() - EncodingClockMs]));
      Output := Server.OutputOfJob();
      FirstBytes := '';
      if Output <> nil then
      begin
        Info := Output.Objects['info'];
        FirstBytes := ServedPng(Output, PngWidth, PngHeight);
        Check((FirstBytes <> '') and (PngWidth = 64) and (PngHeight = 64) and
          (Info.Get('steps', 0) = 2) and (Info.Get('step_count', 0) = 2) and
          (Info.Get('guidance', 0.0) = 1) and (Info.Get('seed', 0) = 7) and
          (Info.Find('scheduler') = nil) and
          (Server.JobObject.Get('detail', '') = csWebUIImageFinishingText),
          Format('image: Qwen-Image serves a %d x %d PNG; 2 steps, guidance 1,' +
          ' seed 7: %s', [PngWidth, PngHeight, Output.AsJSON]));
      end;
      IsDone := GenerateImage(csQwenSevenSeedRequest, 'done');
      Check(IsDone and (FirstBytes <> '') and (Phases = '[] ') and
        (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) = FirstBytes),
        'image: Qwen-Image with the same seed, from the kept parts (no load, no' +
        ' part read), gives the PNG bytes of the fresh load: ' + Phases);
      // The kept prompt embeds: another prompt is encoded, the same one is not.
      IsDone := GenerateWatchingDetail('{"prompt": "a blue dog", "model":' +
        ' "pico-qwen", "steps": 2, "seed": 7}', csWebUIImageEncodingText,
        IsDetailSeen);
      Check(IsDone and IsDetailSeen and (Phases = '[] ') and
        (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) <> FirstBytes),
        'image: Qwen-Image encodes another prompt with the kept text encoder' +
        ' ("' + csWebUIImageEncodingText + '") and draws other bytes: ' + Phases);
      IsDone := GenerateWatchingDetail(csQwenSevenSeedRequest,
        csWebUIImageEncodingText, IsDetailSeen);
      Check(IsDone and IsDetailSeen and (ServedPng(Server.OutputOfJob(),
        PngWidth, PngHeight) = FirstBytes),
        'image: Qwen-Image encodes "a red cat" again after another prompt and' +
        ' draws its first bytes: ' + Phases);
      IsDone := GenerateWatchingDetail(csQwenSevenSeedRequest,
        csWebUIImageEncodingText, IsDetailSeen);
      Check(IsDone and not IsDetailSeen and (ServedPng(Server.OutputOfJob(),
        PngWidth, PngHeight) = FirstBytes),
        'image: Qwen-Image takes the same prompt''s kept embeds (no "' +
        csWebUIImageEncodingText + '") and draws its first bytes: ' + Phases);
      IsDone := GenerateImage('{"prompt": "a red cat", "model": "pico-qwen",' +
        ' "size": "Wide", "steps": 2, "seed": 7, "negative_prompt": "blurry",' +
        ' "guidance": 2}', 'done');
      Check(IsDone and (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) <> '')
        and (PngWidth = 64) and (PngHeight = 32) and (Phases = '[] '),
        'image: Qwen-Image with a negative prompt and guidance 2 encodes both' +
        ' prompts with the kept text encoder at 64 x 32, reading nothing: ' +
        Phases);
      IsDone := GenerateImage('{"prompt": "a red cat", "model": "pico-qwen",' +
        ' "steps": 2, "seed": 7, "negative_prompt": "blurry", "guidance": 2}',
        'done');
      QwenGuidedBytes := ServedPng(Server.OutputOfJob(), PngWidth, PngHeight);
      IsDone := IsDone and GenerateImage('{"prompt": "a red cat", "model":' +
        ' "pico-qwen", "steps": 2, "seed": 7, "guidance": 2}', 'done');
      Body := ServedPng(Server.OutputOfJob(), PngWidth, PngHeight);
      Check(IsDone and (QwenGuidedBytes <> '') and (Body <> '') and
        (Body <> QwenGuidedBytes) and (Body <> FirstBytes) and
        (Server.OutputOfJob().Objects['info'].Get('guidance', 0.0) = 2) and
        (Phases = '[] '),
        'image: Qwen-Image at guidance 2 runs guidance with an empty negative' +
        ' prompt (as examples/QwenImage): other bytes than with "blurry" and' +
        ' than guidance 1; info.guidance 2 ' + Phases);
      IsDone := GenerateImage('{"prompt": "a red cat", "model": "pico-qwen",' +
        ' "steps": 2, "seed": 7, "negative_prompt": "blurry"}', 'done');
      Check(IsDone and (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) =
        FirstBytes) and (Server.OutputOfJob().Objects['info'].Get('guidance',
        0.0) = 1),
        'image: Qwen-Image at guidance 1 ignores the negative prompt: identical' +
        ' bytes ' + Phases);

      // The kept parts need no file; after Free memory a part that cannot be
      // read is a load failure.
      WriteTextFile(QwenVaeFile, 'not safetensors');
      IsDone := GenerateImage(csQwenSevenSeedRequest, 'done');
      Check(IsDone and (Phases = '[] ') and (ServedPng(Server.OutputOfJob(),
        PngWidth, PngHeight) = FirstBytes),
        'image: Qwen-Image draws from its kept parts while a file is damaged: ' +
        Phases);
      JobId := Server.Submit('/api/unload', '');
      Server.WaitJob(JobId, 'done', 10000);
      IsDone := GenerateImage(csQwenSevenSeedRequest, 'failed');
      Body := '';
      if Server.JobObject <> nil then Body := Server.JobObject.Get('error', '');
      CopyFixture(FixtureDir + 'tiny_qwenimage21/vae/diffusion_pytorch_model.safetensors',
        QwenVaeFile);
      Check(IsDone and (Pos('Pico Qwen could not be loaded (', Body) = 1) and
        (Server.OutputOfJob() = nil) and (FilesIn(ImageDir, '.tmp') = ''),
        'image: a Qwen-Image part that cannot be read fails with the load' +
        ' sentence: ' + Body);
      IsDone := GenerateImage(csQwenSevenSeedRequest, 'done');
      Check(IsDone and (Pos('"Reading the image decoder", "Loaded Pico Qwen"]',
        Phases) > 0) and (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) =
        FirstBytes), 'image: once the part is whole again, Qwen-Image loads' +
        ' again and makes the same seed''s image with identical PNG bytes ' +
        Phases);

      AreAnswersRight := StopAtStepTwo('{"prompt": "a red cat", "model":' +
        ' "pico-qwen", "steps": 6, "seed": 7}');
      Check(AreAnswersRight and (RunningStepCount = 6) and
        (HighestRunningStep < RunningStepCount) and
        (Server.OutputOfJob() = nil) and (FilesIn(ImageDir, '.tmp') = ''),
        Format('image: Qwen-Image Stop at step %d of %d leaves no image',
        [HighestRunningStep, RunningStepCount]));
      IsDone := GenerateImage(csQwenSevenSeedRequest, 'done');
      Check(IsDone and (Phases = '[] ') and (ServedPng(Server.OutputOfJob(),
        PngWidth, PngHeight) = FirstBytes), 'image: after a Stop, Qwen-Image' +
        ' makes the same seed''s image again from its kept parts with identical' +
        ' PNG bytes ' + Phases);

      // Stop while Stable Diffusion loads: nothing stays loaded half-way.
      Server.Handler.Options.TestStepDelayMs := 150;
      JobId := Server.Submit('/api/image', csSevenSeedRequest);
      StartTick := GetTickCount64();
      repeat
        Server.WaitJob(JobId, 'running', 20);
        Phases := '';
        if Server.JobObject <> nil then
          Phases := Server.JobObject.Arrays['phases'].AsJSON;
      until (Pos('"Reading the text encoder"', Phases) > 0) or
        (GetTickCount64() - StartTick > 30000);
      Server.Call('POST', '/api/jobs/' + IntToStr(JobId) + '/cancel', '');
      IsDone := Server.WaitJob(JobId, 'cancelled', 30000);
      Server.Handler.Options.TestStepDelayMs := 0;
      Phases := '';
      if Server.JobObject <> nil then
        Phases := Server.JobObject.Arrays['phases'].AsJSON;
      Check(IsDone and (Pos('Loaded Pico SD', Phases) = 0) and
        (Server.OutputOfJob() = nil) and (FilesIn(ImageDir, '.tmp') = ''),
        'image: Stop during the Stable Diffusion load ends the job cancelled' +
        ' before "Loaded": ' + Phases);
      IsDone := GenerateImage(WideRequest, 'done');
      Check(IsDone and (Pos('"Loaded Pico SD"', Phases) > 0) and
        (Pos('Preparing for the new size', Phases) = 0) and
        (ServedPng(Server.OutputOfJob(), PngWidth, PngHeight) = WideBytes),
        'image: the next request loads Stable Diffusion again, built at its own' +
        ' size 32 x 16 (no second build), and makes the same image (identical' +
        ' PNG bytes) ' + Phases);

      SeedRepeatChecks('pico-sd', false, false, true);
      SeedRepeatChecks('pico-sd', true, false, true);
      SeedRepeatChecks('pico-sd', true, true, true);
      SeedRepeatChecks('pico-sd-inpaint', true, true, false);
      SeedRepeatChecks('pico-sd-euler-a', false, false, true);
      SeedRepeatChecks('pico-sd-euler-a', true, false, true);
      SeedRepeatChecks('pico-sd-euler-a', true, true, true);
    finally
      Server.Free;
      Uploads.Free;
      Catalogue.Free;
      HubSetCacheDir(OldCacheDir);
      RemoveFolderTree(TempRoot);
    end;
  end;

  procedure PictureTransformChecks(Upscaler: TWebUIUpscaler);
  const
    csCrop = '{"aspect":"center_crop"}';
    csSquare = '{"aspect":"make_square","padding":"gray"}';
    csModel = '{"size":"model_2x","model":"cai-super-resolution-2x"}';
  var
    Picture, Changed: TNNetVolume;
    Transform: TWebUIPictureTransform;
    Shape: TWebUIPictureGeometry;
    Resolution: TWebUIDatasetResolution;
    Echo: TJSONObject;
    Counter: TTileCounter;
    PixelPos, Channel: integer;

    function Settings(const Text: string): TWebUIPictureTransform;
    var
      Request: TJSONObject;
    begin
      Request := ParseJSONObject(Text);
      try
        Result := ReadPictureTransform(Request);
      finally
        Request.Free;
      end;
    end;

    function Refused(const Text: string; Width, Height: integer): boolean;
    var
      Candidate: TWebUIPictureTransform;
    begin
      Result := false;
      try
        Candidate := Settings(Text);
        Candidate.Geometry(Width, Height);
      except
        on E: EWebUIDatasetRefused do Result := E.Status = 400;
      end;
    end;

    function MatchesRow(const Filter: string; const Pixels: array of integer): boolean;
    var
      Resized: TNNetVolume;
      Position: integer;
    begin
      Transform := Settings('{"size":"resize","width":5,"height":1,"filter":"' +
        Filter + '"}');
      Resized := Transform.Apply(Picture);
      try
        Result := (Resized.SizeX = Length(Pixels)) and (Resized.SizeY = 1);
        if Result then
          for Position := 0 to High(Pixels) do
            if Resized.FData[Position * 3] <> Pixels[Position] then Exit(false);
      finally
        Resized.Free;
      end;
    end;

    function PixelIs(X, Y, Red, Green, Blue: integer): boolean;
    begin
      Result := (Changed[X, Y, 0] = Red) and (Changed[X, Y, 1] = Green) and
        (Changed[X, Y, 2] = Blue);
    end;

  begin
    Check(Refused('{}', 5, 2) and Refused('{"aspect":"keep","size":"keep"}', 5, 2)
      and Refused('{"aspect":"stretch"}', 5, 2) and
      Refused('{"aspect":"make_square","padding":"white"}', 5, 2) and
      Refused('{"size":"resize","width":1,"height":2,"filter":"box"}', 5, 2) and
      Refused('{"size":"model_2x","width":20}', 5, 2) and
      Refused('{"size":"model_2x","model":42}', 5, 2),
      'picture transform rejects no change, unknown choices and unrelated or invalid fields');
    Check(Refused('{"size":"resize","width":8}', 5, 2) and
      Refused('{"size":"resize","width":1.5,"height":2}', 5, 2) and
      Refused('{"size":"resize","width":4097,"height":1}', 5, 2) and
      Refused('{"size":"resize","width":2049,"height":2048}', 5, 2) and
      Refused(csCrop, 0, 9) and Refused(csCrop, 4097, 1) and
      Refused(csCrop, 2048, 2049) and Refused(csModel, 2049, 1) and
      Refused(csModel, 1024, 1025) and
      Refused('{"aspect":"make_square","size":"resize","width":1,"height":1}', 2049, 1)
      and Refused('{"size":"resize","width":4096,"height":1}', 1, 4096),
      'picture transform checks input, square, horizontal resize and output bounds');
    Transform := Settings('{"size":"resize","width":4096,"height":1024}');
    Shape := Transform.Geometry(5, 2);
    Resolution := Default(TWebUIDatasetResolution);
    Resolution.Add(Shape.Width, Shape.Height);
    Shape := Transform.Geometry(3, 5);
    Resolution.Add(Shape.Width, Shape.Height);
    Echo := Transform.AsJSON();
    try
      Check(Resolution.IsUniform() and (Shape.Width = 4096) and (Shape.Height = 1024)
        and (Echo.Get('filter', '') = 'bilinear') and (Echo.Get('aspect', '') = 'keep')
        and (Echo.Find('padding') = nil) and (Echo.Find('model') = nil),
        'picture transform predicts a fixed rectangle for mixed sizes and records defaults');
    finally
      Echo.Free;
    end;

    Picture := TNNetVolume.Create(5, 2, 3);
    Changed := nil;
    Counter := TTileCounter.Create;
    try
      for PixelPos := 0 to Picture.Size - 1 do Picture.FData[PixelPos] := PixelPos + 1;
      Transform := Settings('{"aspect":"center_crop","size":"resize","width":4,' +
        '"height":2,"filter":"nearest"}');
      Changed := Transform.Apply(Picture);
      Check((Changed.SizeX = 4) and (Changed.SizeY = 2) and PixelIs(0, 0, 4, 5, 6)
        and PixelIs(1, 0, 4, 5, 6) and PixelIs(3, 1, 22, 23, 24),
        'picture transform crops 1 column left and 2 right before resizing to a rectangle');
      FreeAndNil(Changed);
      Transform := Settings('{"aspect":"make_square"}');
      Changed := Transform.Apply(Picture);
      Check((Changed.SizeX = 5) and (Changed.SizeY = 5) and PixelIs(0, 0, 0, 0, 0)
        and PixelIs(0, 1, 1, 2, 3) and PixelIs(4, 2, 28, 29, 30)
        and PixelIs(0, 3, 0, 0, 0) and PixelIs(4, 4, 0, 0, 0),
        'picture transform adds 1 black row above and 2 below');
      FreeAndNil(Changed);
      Picture.ReSize(2, 5, 3);
      for PixelPos := 0 to Picture.Size - 1 do Picture.FData[PixelPos] := PixelPos + 1;
      Transform := Settings(csSquare);
      Changed := Transform.Apply(Picture);
      Check(PixelIs(0, 0, 127, 127, 127) and PixelIs(1, 0, 1, 2, 3)
        and PixelIs(2, 4, 28, 29, 30) and PixelIs(3, 4, 127, 127, 127)
        and PixelIs(4, 2, 127, 127, 127),
        'picture transform adds 1 gray column left and 2 right');
      FreeAndNil(Changed);
      Transform := Settings(csCrop);
      Changed := Transform.Apply(Picture);
      Check((Changed.SizeX = 2) and (Changed.SizeY = 2) and PixelIs(0, 0, 7, 8, 9)
        and PixelIs(1, 1, 16, 17, 18), 'picture transform crops 1 row above and 2 below');
      FreeAndNil(Changed);
      Picture.ReSize(3, 1, 3);
      for PixelPos := 0 to 2 do
        for Channel := 0 to 2 do Picture[PixelPos, 0, Channel] := 30 + 90 * PixelPos;
      Check(MatchesRow('nearest', [30, 30, 120, 210, 210]) and
        MatchesRow('bilinear', [30, 66, 120, 174, 210]) and
        MatchesRow('bicubic', [23, 58, 120, 182, 217]) and
        MatchesRow('lanczos', [23, 50, 120, 190, 217]),
        'picture transform uses the four PIL filters with byte rounding');
      Transform := Settings(csModel);
      Echo := Transform.AsJSON();
      try
        Check(Transform.UsesModel() and (Echo.Get('model', '') = 'cai-super-resolution-2x'),
          'picture transform records the image enlarge model id');
      finally
        Echo.Free;
      end;
      Changed := Transform.Apply(Picture, Upscaler, @Counter.OnTile);
      Check((Changed.SizeX = 6) and (Changed.SizeY = 2) and (Changed.Depth = 3)
        and (Changed.GetMin() >= 0) and (Changed.GetMax() <= 255),
        'picture transform doubles both sides with the bundled model');
      FreeAndNil(Changed);
      Transform := Settings('{"aspect":"make_square","size":"model_2x"}');
      Changed := Transform.Apply(Picture, Upscaler, @Counter.OnTile);
      Check((Changed.SizeX = 6) and (Changed.SizeY = 6) and (Counter.Count = 2)
        and (Picture.SizeX = 3) and (Picture.SizeY = 1) and (Picture[0, 0, 0] = 30),
        'picture transform reuses the model after padding and preserves the source');
    finally
      Counter.Free;
      Changed.Free;
      Picture.Free;
    end;
  end;

  // POST /api/upscale with the bundled CAI Super Resolution file: the bundled
  // source kind, the refusals, the record, alpha, tiles, Stop, the swap.
  procedure UpscaleChecks(const ClientDir: string);
  const
    csNnBytes = 335213;
    // Another network in the .nn layout: structure line, data line.
    csOtherNn = '-1)TNNetInput:16;16;3;1;0;0;0;0#0)TNNetConvolutionLinear:' +
      '3;1;0;0;0;0;0;0'#10'!0]1;1;1;3;0'#10;
  var
    Catalogue, DefaultCatalogue: TWebUICheckpointCatalogue;
    Server: TGenerateTestServer;
    Uploads: TWebUIUploadStore;
    Entry: TWebUICheckpointEntry;
    Counter: TTileCounter;
    UpTile, UpWhole, UpThin: TWebUICAISuperResolutionUpscaler;
    Image, Tiled, Whole, Thin, Served, Expected: TNNetVolume;
    TempRoot, OldCacheDir, BundledFile, CatDir, Body, UpscaleDir, UploadId,
      FirstId, Phases, ErrorText, BigId, MusicId: string;
    JobId, PixelPos, Width, Height: integer;
    Output, Info, Source: TJSONObject;
    MaxDiff, ThinDiff: double;
    IsDone, HasTransparent: boolean;
    BytesOnDisk: int64;
    StartTick: QWord;
    Job: TDummyGenerateJob;

    // Submits RequestBody, waits until the job ends in State; Phases gets
    // its phases and error.
    function RunUpscale(const RequestBody, State: string): boolean;
    begin
      JobId := Server.Submit(csWebUIUpscalePath, RequestBody);
      Result := (JobId > 0) and Server.WaitJob(JobId, State, 20000);
      if State = 'done' then Result := Result and (Server.OutputOfJob() <> nil);
      Phases := '';
      if Server.JobObject <> nil then
        Phases := Server.JobObject.Arrays['phases'].AsJSON + ' ' +
          Server.JobObject.Get('error', '');
    end;

    // The served PNG at URL decoded with alpha into Served; false when not served.
    function LoadServed(const URL: string): boolean;
    begin
      Body := Server.Call('GET', URL, '');
      Result := (Server.Code = 200) and (Copy(Body, 1, 4) = #137'PNG');
      if not Result then exit;
      SaveBytes(TempRoot + '/served.png', Body);
      Result := LoadImageFromFileIntoVolume(TempRoot + '/served.png', Served,
        true);
    end;

    function UploadGone(const Id: string): boolean;
    begin
      Result := not FileExists(Uploads.UploadsDir + Id + '.png');
    end;

  begin
    BundledFile := IncludeTrailingPathDelimiter(WebUIDefaultCataloguePath()) +
      'upscale' + DirectorySeparator + csCAISuperResolutionFileName;
    Check(FileExists(BundledFile), 'upscale: the bundled model file is ' +
      BundledFile);
    if not FileExists(BundledFile) then exit;
    DefaultCatalogue := TWebUICheckpointCatalogue.Create;
    try
      DefaultCatalogue.LoadFromPath(WebUIDefaultCataloguePath());
      Entry := DefaultCatalogue.Recommended('upscale');
      Body := '';
      if Entry <> nil then Body := Entry.CatalogueJSON().AsJSON;
      Check((Entry <> nil) and (Entry.Id = 'cai-super-resolution-2x') and
        Entry.IsBundled() and (Entry.Family = csWebUICAISuperResolutionFamily) and
        (DefaultCatalogue.StoredDiskState(Entry, BytesOnDisk) = wdsOnDisk) and
        (BytesOnDisk = csNnBytes) and (Pos('"bundled" : true', Body) > 0) and
        (Pos('"repo" : null', Body) > 0),
        'upscale: webui/catalogue has the recommended upscale entry, bundled' +
        ' with the program and on disk: ' + Body);
    finally
      DefaultCatalogue.Free;
    end;
    Check((Pos('field "family" must be "cai-super-resolution" for task' +
      ' "upscale"', CatalogueError(TestCatalogueText(', {"id": "u", "name":' +
      ' "U", "task": "upscale", "family": "musicgen", "description": "d",' +
      ' "recommended": true, "size_bytes": 5, "sources": [{"bundled_file":' +
      ' "x.nn"}]}', '', ''))) > 0) and
      (Pos('must be the name of a file in the folder of this catalogue file',
      CatalogueError(TestCatalogueText(', {"id": "u", "name": "U", "task":' +
      ' "upscale", "family": "cai-super-resolution", "description": "d",' +
      ' "recommended": true, "size_bytes": 5, "sources": [{"bundled_file":' +
      ' "../x.nn"}]}', '', ''))) > 0) and
      (Pos('a "bundled_file" source must be the only source',
      CatalogueError(TestCatalogueText(', {"id": "u", "name": "U", "task":' +
      ' "upscale", "family": "cai-super-resolution", "description": "d",' +
      ' "recommended": true, "size_bytes": 5, "sources": [{"bundled_file":' +
      ' "x.nn"}, {"repo": "t/u", "files": ["a"]}]}', '', ''))) > 0) and
      (Pos('sources item 1, field "repo" is not known',
      CatalogueError(TestCatalogueText(', {"id": "u", "name": "U", "task":' +
      ' "upscale", "family": "cai-super-resolution", "description": "d",' +
      ' "recommended": true, "size_bytes": 5, "sources": [{"bundled_file":' +
      ' "x.nn", "repo": "t/u"}]}', '', ''))) > 0) and
      (Pos('family "cai-super-resolution" needs one "bundled_file" source',
      CatalogueError(TestCatalogueText(', {"id": "u", "name": "U", "task":' +
      ' "upscale", "family": "cai-super-resolution", "description": "d",' +
      ' "recommended": true, "size_bytes": 5, "sources": [{"repo": "t/u",' +
      ' "files": ["x.nn"]}]}', '', ''))) > 0) and
      (Pos('a "bundled_file" source is not for family "chat-engine"',
      CatalogueError(TestCatalogueText(', {"id": "u", "name": "U", "task":' +
      ' "chat", "family": "chat-engine", "description": "d",' +
      ' "recommended": false, "size_bytes": 5, "sources": [{"bundled_file":' +
      ' "x.nn"}]}', '', ''))) > 0) and
      (Pos('task "upscale" has 0 entries', CatalogueError(TestCatalogueText(
      ', {"id": "u", "name": "U", "task": "upscale", "family":' +
      ' "cai-super-resolution", "description": "d", "recommended": false,' +
      ' "size_bytes": 5, "sources": [{"bundled_file": "x.nn"}]}', '', ''))) > 0) and
      (CatalogueError(TestCatalogueText(', {"id": "u", "name": "U", "task":' +
      ' "upscale", "family": "cai-super-resolution", "description": "d",' +
      ' "recommended": true, "size_bytes": 5, "sources": [{"bundled_file":' +
      ' "x.nn"}]}', '', '')) = ''),
      'upscale: the catalogue takes task "upscale" with a bundled file and' +
      ' refuses a wrong family, a path, a second source, a Hub field, a Hub' +
      ' source for its family, a bundled file on a chat entry and upscale' +
      ' entries none of them recommended');

    // Tiles equal the whole image: pad 6 covers the receptive field (pad 1 does not).
    Counter := TTileCounter.Create;
    UpTile := nil;
    UpWhole := nil;
    UpThin := nil;
    Image := TNNetVolume.Create(70, 50, 3);
    Tiled := nil;
    Whole := nil;
    Thin := nil;
    try
      UpTile := TWebUICAISuperResolutionUpscaler.Create(BundledFile,
        Default(TWebUIOpenCLChoice), 32, 6);
      UpWhole := TWebUICAISuperResolutionUpscaler.Create(BundledFile,
        Default(TWebUIOpenCLChoice));
      UpThin := TWebUICAISuperResolutionUpscaler.Create(BundledFile,
        Default(TWebUIOpenCLChoice), 32, 1);
      for PixelPos := 0 to Image.Size - 1 do
        Image.FData[PixelPos] := (PixelPos * 37 + (PixelPos div 210) * 91) mod 256;
      Tiled := UpTile.Upscale(Image, @Counter.OnTile);
      Whole := UpWhole.Upscale(Image, nil);
      Thin := UpThin.Upscale(Image, nil);
      MaxDiff := 0;
      ThinDiff := 0;
      for PixelPos := 0 to Whole.Size - 1 do
      begin
        MaxDiff := Max(MaxDiff, Abs(Tiled.FData[PixelPos] - Whole.FData[PixelPos]) / 64);
        ThinDiff := Max(ThinDiff, Abs(Thin.FData[PixelPos] - Whole.FData[PixelPos]) / 64);
      end;
      Check((Tiled.SizeX = 140) and (Tiled.SizeY = 100) and (Counter.Count > 4) and
        (MaxDiff < 1e-4) and (ThinDiff > 1e-4), Format('upscale: a 70 x 50' +
        ' image in %d tiles of 32 (pad 6) equals the whole-image net (max' +
        ' |diff| %g in net units); pad 1 differs (%g)', [Counter.Count, MaxDiff,
        ThinDiff]));
      PictureTransformChecks(UpTile);
    finally
      Thin.Free;
      Whole.Free;
      Tiled.Free;
      Image.Free;
      UpThin.Free;
      UpWhole.Free;
      UpTile.Free;
      Counter.Free;
    end;

    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-upscale-%d', [GetProcessID()]);
    OldCacheDir := HubGetCacheDir;
    UseTestCacheDir(TempRoot);
    CatDir := TempRoot + '/catalogue/';
    ForceDirectories(CatDir);
    CopyFixture(BundledFile, CatDir + csCAISuperResolutionFileName);
    SaveBytes(CatDir + 'other.nn', csOtherNn);
    WriteTextFile(HubLocalPath('test/gen-music', 'config.json'), '{}');
    WriteTextFile(CatDir + 'upscale-test.json', Format('{"version": 1,' +
      ' "checkpoints": [' +
      '{"id": "upscale-main", "name": "Enlarge Test", "task": "upscale", "family":' +
      ' "cai-super-resolution", "description": "d", "recommended": true,' +
      ' "size_bytes": %d, "sources": [{"bundled_file": "%s"}]},' +
      '{"id": "upscale-other", "name": "Enlarge Other", "task": "upscale",' +
      ' "family": "cai-super-resolution", "description": "d", "size_bytes": %d,' +
      ' "sources": [{"bundled_file": "other.nn"}]},' +
      '{"id": "upscale-missing", "name": "Enlarge Missing", "task": "upscale",' +
      ' "family": "cai-super-resolution", "description": "d", "size_bytes": 5,' +
      ' "sources": [{"bundled_file": "missing.nn"}]},' +
      '{"id": "gen-music", "name": "Gen Music", "task": "music", "family":' +
      ' "musicgen", "description": "d", "recommended": true, "size_bytes": 3,' +
      ' "sources": [{"repo": "test/gen-music", "files": ["config.json"]}]},' +
      '{"id": "gen-chat", "name": "Gen Chat", "task": "chat", "family":' +
      ' "chat-engine", "description": "d", "recommended": true, "size_bytes": 3,' +
      ' "sources": [{"repo": "test/gen-music", "files": ["config.json"]}]},' +
      '{"id": "gen-speech", "name": "Gen Speech", "task": "speech", "family":' +
      ' "kokoro", "description": "d", "recommended": true, "size_bytes": 3,' +
      ' "sources": [{"repo": "test/gen-music", "files": ["config.json"]}],' +
      ' "voices": {"default": "af_heart", "ids": ["af_heart"]}},' +
      '{"id": "gen-image", "name": "Gen Image", "task": "image", "family":' +
      ' "stable-diffusion", "description": "d", "recommended": true,' +
      ' "size_bytes": 3, "sources": [{"repo": "test/gen-music", "files":' +
      ' ["config.json"]}], "sizes": [{"name": "Square", "width": 512,' +
      ' "height": 512}]}]}',
      [csNnBytes, csCAISuperResolutionFileName, Length(csOtherNn)]));
    Catalogue := TWebUICheckpointCatalogue.Create;
    Served := TNNetVolume.Create;
    Expected := nil;
    Uploads := TWebUIUploadStore.Create(TempRoot + '/data/' + csWebUIUploadsFolder);
    Server := nil;
    try
      Catalogue.LoadFromFile(CatDir + 'upscale-test.json');
      Uploads.RemoveAllFiles();
      Server := TGenerateTestServer.Create(ClientDir, TempRoot + '/data', Catalogue);
      Server.Handler.AddFeature(TWebUIUploadsFeature.Create(Uploads));
      Server.Handler.AddFeature(TWebUIUpscaleFeature.Create(Catalogue,
        Server.Store, Uploads));
      UpscaleDir := Server.Store.KindDir('upscale');
      Body := Server.Start('upscale');
      Check(Server.Code = 200, 'upscale: GET /api/outputs/upscale answers');
      Body := Server.Call('GET', '/api/checkpoints/upscale-main', '');
      Check((Pos('"limits" : { "scale" : 2, "pixels_max" : 4194304,' +
        ' "side_max" : 4096, "upload_bytes_max" : 33554432, "video" : {' +
        ' "upload_bytes_max" : 536870912, "seconds_max" : 600, "frames_max" :' +
        ' 36000, "frame_rate_min" : 1, "frame_rate_max" : 120, "pixels_max" :' +
        ' 4194304, "side_max" : 4096 } }', Body) > 0) and
        (Pos('"bundled" : true', Body) > 0) and
        (Pos('"disk_state" : "on_disk"', Body) > 0),
        'upscale: GET /api/checkpoints/<id> gives the limits in pixels, bundled' +
        ' true and on_disk: ' + Body);
      Body := Server.Call('GET', '/api/checkpoints/upscale-missing', '');
      Check(Pos('"disk_state" : "unusable"', Body) > 0,
        'upscale: a bundled entry whose file is missing is "unusable"');
      Check((Pos('"unusable_message" : "Enlarge Missing is part of this program,' +
        ' but its file ', Body) > 0) and (Pos('Install the program again to get' +
        ' the file back."', Body) > 0) and (Pos('"unusable_message"',
        Server.Call('GET', '/api/checkpoint-states', '')) > 0) and
        (Pos('"unusable_message"', Server.Call('GET',
        '/api/checkpoints/upscale-main', '')) = 0),
        'upscale: an unusable bundled entry carries its sentence in' +
        ' "unusable_message" (details and states), a usable one has none: ' + Body);
      Body := Server.Call('DELETE', '/api/checkpoints/upscale-main', '');
      ErrorText := IntToStr(Server.Code);
      Check((Server.Code = 409) and (Pos('"code" : "bundled"', Body) > 0) and
        (Pos('is part of this program, so it cannot be deleted', Body) > 0) and
        FileExists(CatDir + csCAISuperResolutionFileName) and
        (Server.Refusal('/api/checkpoints/upscale-main/download', '') = '409 bundled'),
        'upscale: the bundled model cannot be deleted nor downloaded (409' +
        ' bundled), its file stays: ' + Body);

      UploadId := Server.PostUpload(SamplePng(20, 12, false));
      ErrorText := Server.Refusal(csWebUIUpscalePath, '{}') + '|' +
        Server.Refusal(csWebUIUpscalePath, '{"upload": "' + UploadId +
        '", "output": {"kind": "image", "id": "20200101-000000-000"}}') + '|' +
        Server.Refusal(csWebUIUpscalePath, '{"upload": "nope"}') + '|' +
        Server.Refusal(csWebUIUpscalePath, '{"output": {"kind": "image",' +
        ' "id": "20200101-000000-000"}}') + '|' +
        Server.Refusal(csWebUIUpscalePath, '{"output": {"kind": "music",' +
        ' "id": "20200101-000000-000"}}') + '|' +
        Server.Refusal(csWebUIUpscalePath, '{"upload": "' + UploadId +
        '", "name": "a\u0007b"}') + '|' +
        Server.Refusal(csWebUIUpscalePath, '{"upload": "' + UploadId +
        '", "model": "gen-music"}') + '|' +
        Server.Refusal(csWebUIUpscalePath, '{"upload": "' + UploadId +
        '", "model": "upscale-missing"}');
      // A published "image" output whose PNG header says 5000 x 1.
      BigId := Server.Store.AllocateId('image');
      SaveBytes(Server.Store.TempFileName('image', BigId, 'png'),
        #137'PNG'#13#10#26#10#0#0#0#13'IHDR'#0#0#$13#$88#0#0#0#1#8#2#0#0#0);
      Server.Store.Publish('image', BigId, 'png', 'x', 'X', nil, nil).Free;
      ErrorText := ErrorText + '|' + Server.Refusal(csWebUIUpscalePath,
        '{"output": {"kind": "image", "id": "' + BigId + '"}}');
      Check(ErrorText = '400 source_missing|400 source_missing|404' +
        ' upload_unknown|404 source_unknown|400 source_invalid|400' +
        ' name_invalid|400 wrong_model|409 model_not_downloaded|400' +
        ' image_too_large', 'upscale: the refusals: ' + ErrorText);
      Check(not UploadGone(UploadId), 'upscale: an upload a request refused' +
        ' before taking it is still there');
      Body := Server.PostUpload(SampleWav(16000, 1, 1600), csWebUIAudioUploadsPath);
      ErrorText := Server.Refusal(csWebUIUpscalePath, '{"upload": "' + Body + '"}');
      Check((Body <> '') and (ErrorText = '404 upload_unknown') and
        FileExists(Uploads.UploadsDir + Body + '.wav'), 'upscale: a sound' +
        ' upload id is unknown here, and the sound stays: ' + ErrorText);
      Uploads.Discard(Body);

      IsDone := RunUpscale('{"upload": "' + UploadId + '", "name": "photo.jpg"}',
        'done');
      Output := Server.OutputOfJob();
      Info := nil;
      Source := nil;
      if IsDone then
      begin
        Info := Output.Objects['info'];
        Source := Output.Objects['settings'].Objects['source'];
        FirstId := Output.Get('id', '');
      end;
      Check(IsDone and (Info.Get('input_width', 0) = 20) and
        (Info.Get('input_height', 0) = 12) and (Info.Get('width', 0) = 40) and
        (Info.Get('height', 0) = 24) and (Info.Get('scale', 0) = 2) and
        (Info.Get('tile_count', 0) = 1) and not Info.Get('has_alpha', true) and
        (Info.Find('elapsed_seconds') is TJSONNumber) and
        (Source.AsJSON = '{ "kind" : "upload", "name" : "photo.jpg" }') and
        (Output.Get('input_url', '') = '/files/upscale/' + FirstId +
        '.input.png') and (Pos('"Reading the model"', Phases) > 0) and
        (Pos('"Running on CPU"', Phases) > 0) and
        (Pos('"Loaded Enlarge Test"', Phases) > 0) and
        (Pos('"Reading the image"', Phases) > 0) and
        (Pos('"Saving the image"', Phases) > 0) and UploadGone(UploadId) and
        (FilesIn(UpscaleDir, '.tmp') = ''),
        'upscale: a 20 x 12 upload becomes 40 x 24 with its record, input_url,' +
        ' phases, and the upload is gone: ' + Phases);
      // The output is the example's x/64 - 2 net, (y + 2) * 64, rounded.
      Expected := nil;
      if IsDone and LoadServed(Output.Get('input_url', '')) then
      begin
        Check((Served.SizeX = 20) and (Served.SizeY = 12),
          'upscale: input_url serves the 20 x 12 input');
        Served.ReSize(20, 12, 3);
        LoadImageFromFileIntoVolume(TempRoot + '/served.png', Served);
        UpWhole := TWebUICAISuperResolutionUpscaler.Create(BundledFile,
        Default(TWebUIOpenCLChoice));
        try
          Expected := UpWhole.Upscale(Served, nil);
        finally
          UpWhole.Free;
        end;
      end;
      MaxDiff := 99;
      if (Expected <> nil) and LoadServed(Output.Get('url', '')) and
        (Served.Depth = 4) and (Served.SizeX = 40) then
      begin
        MaxDiff := 0;
        for PixelPos := 0 to 40 * 24 - 1 do
          for Width := 0 to 2 do
            MaxDiff := Max(MaxDiff, Abs(Served.FData[PixelPos * 4 + Width] -
              EnsureRange(Round(Expected.FData[PixelPos * 3 + Width]), 0, 255)));
      end;
      Check(MaxDiff = 0, Format('upscale: the served PNG equals the' +
        ' example''s pixel mapping rounded and clamped (max |diff| %g)',
        [MaxDiff]));
      Expected.Free;
      Expected := nil;

      UploadId := Server.PostUpload(SamplePng(20, 12, true));
      IsDone := RunUpscale('{"upload": "' + UploadId + '"}', 'done');
      HasTransparent := false;
      if IsDone and LoadServed(Server.OutputOfJob().Get('url', '')) then
        HasTransparent := (Served.Depth = 4) and (Served.FData[3] < 200) and
          (Served.FData[(39 + 23 * 40) * 4 + 3] = 255);
      Check(IsDone and HasTransparent and
        Server.OutputOfJob().Objects['info'].Get('has_alpha', false) and
        (Copy(Body, 26, 1) = #6) and (Pos('Reading the model', Phases) = 0) and
        (Pos('Loading', Phases) = 0) and UploadGone(UploadId),
        'upscale: an RGBA image keeps its alpha (an RGBA PNG), and the second' +
        ' request reads no model file: ' + Phases);

      Job := TDummyGenerateJob.Create('music', 'Music · test', Catalogue,
        Server.JobSystem.CheckpointSlot, Server.Store,
        Catalogue.FindById('gen-music'), TJSONObject.Create(['prompt', 't']),
        'wav', 0);
      Job.StepCount := 1;
      MusicId := IntToStr(Server.JobSystem.Submit(Job));
      IsDone := Server.WaitJob(StrToInt(MusicId), 'done', 10000) and
        (Pos('"Unloaded Enlarge Test"',
        Server.JobObject.Arrays['phases'].AsJSON) > 0);
      IsDone := IsDone and RunUpscale('{"output": {"kind": "upscale", "id": "' +
        FirstId + '"}}', 'done');
      ErrorText := '';
      if Server.JobObject <> nil then ErrorText := Server.JobObject.Get('title', '');
      Output := Server.OutputOfJob();
      Check(IsDone and (Pos('"Unloaded Gen Music"', Phases) > 0) and
        (Pos('"Reading the model"', Phases) > 0) and
        (Output.Objects['info'].Get('width', 0) = 80) and
        (Output.Objects['info'].Get('height', 0) = 48) and
        (Output.Objects['settings'].Objects['source'].AsJSON =
        '{ "kind" : "upscale", "id" : "' + FirstId + '" }') and
        FileExists(UpscaleDir + FirstId + '.png') and
        FileExists(UpscaleDir + Output.Get('id', '') + '.input.png') and
        (Pos('Enlarge', ErrorText) = 1) and (Pos(' enlarged image', ErrorText) > 0) and
        (Pos(FirstId, ErrorText) = 0),
        'upscale: another task''s model swaps it out (Unloaded), and an output' +
        ' is enlarged again (40 x 24 -> 80 x 48, titled "' + ErrorText +
        '"), its file kept: ' + Phases);

      UploadId := Server.PostUpload(SamplePng(300, 40, false));
      Server.Handler.Options.TestStepDelayMs := 150;
      JobId := Server.Submit(csWebUIUpscalePath, '{"upload": "' + UploadId + '"}');
      Width := 0;
      Height := 0;
      StartTick := GetTickCount64();
      repeat
        Server.WaitJob(JobId, 'running', 5000);
        if Server.JobObject <> nil then
        begin
          Width := Server.JobObject.Get('step', 0);
          Height := Server.JobObject.Get('step_count', 0);
          Body := Server.JobObject.Get('detail', '');
        end;
      until (Width >= 2) or (Server.JobObject = nil) or
        (Server.JobObject.Get('state', '') <> 'running') or
        (GetTickCount64() - StartTick > 20000);
      ErrorText := Body;
      Server.Call('POST', '/api/jobs/' + IntToStr(JobId) + '/cancel', '');
      IsDone := Server.WaitJob(JobId, 'cancelled', 10000);
      Server.Handler.Options.TestStepDelayMs := 0;
      Check(IsDone and (Height = 3) and (Pos('Enlarging part', ErrorText) = 1) and
        UploadGone(UploadId) and (FilesIn(UpscaleDir, '.tmp') = ''),
        Format('upscale: Stop during the parts (%d of %d, "%s") ends the job' +
        ' cancelled, no temporary file, the upload gone', [Width, Height,
        ErrorText]));

      UploadId := Server.PostUpload(SamplePng(8, 8, false));
      IsDone := RunUpscale('{"upload": "' + UploadId + '", "model":' +
        ' "upscale-other"}', 'failed');
      Check(IsDone and (Pos('Enlarge Other could not be loaded (the file holds' +
        ' another network)', Phases) > 0) and (Pos('install the program again',
        Phases) > 0) and UploadGone(UploadId),
        'upscale: a bundled file of another network fails the load with the' +
        ' reinstall sentence, and the upload is gone: ' + Phases);

      // The graphics card asked: OpenCL runs or the CPU takes over; never a failure.
      Server.Call('POST', '/api/settings', '{"use_graphics_card": true}');
      UploadId := Server.PostUpload(SamplePng(20, 12, false));
      IsDone := RunUpscale('{"upload": "' + UploadId + '"}', 'done');
      Body := Server.Call('GET', '/api/settings', '');
      {$IFDEF OpenCL}
      Check(IsDone and (Pos('"Running on ', Phases) > 0) and
        ((Pos('"state" : "in_use"', Body) > 0) or
        (Pos('"state" : "unusable"', Body) > 0)),
        'upscale: with the graphics card asked the picture is enlarged (OpenCL' +
        ' or the CPU) and the state is reported: ' + Phases + ' ' +
        Copy(Body, Pos('"graphics_card"', Body), 160));
      {$ELSE}
      Check(IsDone and (Pos('"Running on CPU (built without OpenCL)"', Phases) > 0)
        and (Pos('"state" : "not_built"', Body) > 0),
        'upscale: with the graphics card asked a build without OpenCL enlarges' +
        ' on the CPU and reports "not_built": ' + Phases);
      {$ENDIF}
    finally
      Server.Free;
      Uploads.Free;
      Expected.Free;
      Served.Free;
      Catalogue.Free;
      HubSetCacheDir(OldCacheDir);
      RemoveFolderTree(TempRoot);
    end;
  end;

  // POST /api/image-edit with the pico Qwen-Image 2.1: "can_edit", the edit
  // limits, the refusals, an upload and an output edited, the upload deleted.
  procedure ImageEditChecks(const ClientDir: string);
  var
    Catalogue: TWebUICheckpointCatalogue;
    Server: TGenerateTestServer;
    Uploads: TWebUIUploadStore;
    FixtureDir, TempRoot, OldCacheDir, QwenDir, Body, ErrorText, UploadId,
      TallId, FirstId, Phases, ImageDir, CanEditText: string;
    JobId, EntryPos: integer;
    Output, Info, Source, Reply, Tokenizer: TJSONObject;
    Items: TJSONArray;
    IsDone: boolean;

    // The catalogue of these checks; SdExtra and QwenExtra end the entries.
    function EditCatalogueText(const SdExtra, QwenExtra: string): string;
    begin
      Result := '{"version": 1, "checkpoints": [' +
        '{"id": "absent-chat", "name": "Absent Chat", "task": "chat", "family":' +
        ' "chat-engine", "description": "d", "recommended": true, "size_bytes":' +
        ' 1000, "sources": [{"repo": "test/absent", "files": ["x.json"]}]},' +
        '{"id": "absent-speech", "name": "Absent Speech", "task": "speech",' +
        ' "family": "kokoro", "description": "d", "recommended": true,' +
        ' "size_bytes": 1000, "sources": [{"repo": "test/absent", "files":' +
        ' ["y.json"]}], "voices": {"default": "af_heart", "ids": ["af_heart"]}},' +
        '{"id": "absent-music", "name": "Absent Music", "task": "music",' +
        ' "family": "musicgen", "description": "d", "recommended": true,' +
        ' "size_bytes": 1000, "sources": [{"repo": "test/absent", "files":' +
        ' ["z.json"]}]},' +
        '{"id": "absent-sd", "name": "Absent SD", "task": "image", "family":' +
        ' "stable-diffusion", "description": "d", "recommended": true,' +
        ' "size_bytes": 1000, "sources": [{"repo": "test/absent", "files":' +
        ' ["model_index.json"]}]' + SdExtra + '},' +
        '{"id": "pico-qwen", "name": "Pico Qwen", "task": "image", "family":' +
        ' "qwen-image-2.1", "description": "d", "recommended": false,' +
        ' "size_bytes": 100000, "sources": [{"repo": "test/pico-qwen", "files":' +
        ' ["model_index.json"]}], "sizes": [{"name": "Square", "width": 64,' +
        ' "height": 64}]' + QwenExtra + '}]}';
    end;

    // Submits RequestBody, waits until the job ends in State; Phases gets
    // its phases and error.
    function RunEdit(const RequestBody, State: string): boolean;
    begin
      JobId := Server.Submit(csWebUIImageEditPath, RequestBody);
      Result := (JobId > 0) and Server.WaitJob(JobId, State, 120000);
      if State = 'done' then Result := Result and (Server.OutputOfJob() <> nil);
      Phases := '';
      if Server.JobObject <> nil then
        Phases := Server.JobObject.Arrays['phases'].AsJSON + ' ' +
          Server.JobObject.Get('error', '');
    end;

    function UploadGone(const Id: string): boolean;
    begin
      Result := not FileExists(Uploads.UploadsDir + Id + '.png');
    end;

  begin
    FixtureDir := ExpandFileName(IncludeTrailingPathDelimiter(ClientDir) +
      '../../tests/fixtures') + '/';
    if not (FileExists(FixtureDir + 'tiny_qwenimage21/model_index.json') and
      FileExists(FixtureDir + 'tiny_wordpiece_tokenizer.json')) then
    begin
      Check(false, 'image edit: the tiny Qwen-Image 2.1 fixture and a' +
        ' WordPiece tokenizer are in ' + FixtureDir);
      exit;
    end;
    Check((Pos('field "can_edit" true belongs to an "image" entry of a family' +
      ' that edits pictures, not to family "stable-diffusion".',
      CatalogueError(EditCatalogueText(', "can_edit": true', ''))) > 0) and
      (Pos('an entry with "can_edit" true needs "defaults", "edit_pixels"',
      CatalogueError(EditCatalogueText('', ', "can_edit": true'))) > 0),
      'image edit: the catalogue loader refuses "can_edit" on Stable Diffusion' +
      ' and an entry that edits without defaults.edit_pixels and edit_steps');
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-image-edit-%d', [GetProcessID()]);
    OldCacheDir := HubGetCacheDir;
    UseTestCacheDir(TempRoot);
    QwenDir := ExtractFileDir(HubLocalPath('test/pico-qwen', 'model_index.json'));
    CopyFixtureTree(FixtureDir + 'tiny_qwenimage21', QwenDir);
    // Test seam (as ImageChecks): the WordPiece word list, here with the edit
    // template's three special tokens at the pico text encoder's ids.
    Tokenizer := ParseJSONObject(FileBytes(FixtureDir +
      'tiny_wordpiece_tokenizer.json'));
    try
      Tokenizer.Arrays['added_tokens'].Add(TJSONObject.Create(['id', 290,
        'content', '<|image_pad|>', 'special', true, 'normalized', false]));
      Tokenizer.Arrays['added_tokens'].Add(TJSONObject.Create(['id', 292,
        'content', '<|vision_start|>', 'special', true, 'normalized', false]));
      Tokenizer.Arrays['added_tokens'].Add(TJSONObject.Create(['id', 293,
        'content', '<|vision_end|>', 'special', true, 'normalized', false]));
      WriteTextFile(QwenDir + '/processor/tokenizer.json', Tokenizer.AsJSON);
    finally
      Tokenizer.Free;
    end;
    Catalogue := TWebUICheckpointCatalogue.Create;
    Uploads := TWebUIUploadStore.Create(TempRoot + '/data/' + csWebUIUploadsFolder);
    Server := nil;
    try
      Catalogue.LoadFromJSONText(EditCatalogueText('', ', "can_edit": true,' +
        ' "defaults": {"edit_pixels": 4096, "edit_steps": 2}'),
        'image-edit-test.json');
      Uploads.RemoveAllFiles();
      Server := TGenerateTestServer.Create(ClientDir, TempRoot + '/data', Catalogue);
      Server.Handler.AddFeature(TWebUIUploadsFeature.Create(Uploads));
      Server.Handler.AddFeature(TWebUIImageEditFeature.Create(Catalogue,
        Server.Store, Uploads));
      ImageDir := Server.Store.KindDir('image');
      Server.Start('image');
      CanEditText := '';
      Reply := ParseJSONObject(Server.Call('GET', '/api/catalogue', ''));
      if (Reply <> nil) and (Reply.Find('checkpoints') is TJSONArray) then
      begin
        Items := Reply.Arrays['checkpoints'];
        for EntryPos := 0 to Items.Count - 1 do
          CanEditText := CanEditText + Items.Objects[EntryPos].Get('id', '') +
            '=' + BoolToStr(Items.Objects[EntryPos].Get('can_edit', false),
            'true', 'false') + ' ';
      end;
      Reply.Free;
      Body := Server.Call('GET', '/api/checkpoints/pico-qwen', '');
      Check((Pos('absent-sd=false', CanEditText) > 0) and
        (Pos('absent-chat=false', CanEditText) > 0) and
        (Pos('pico-qwen=true', CanEditText) > 0) and
        (Pos('"edit" : { "area_pixels" : 4096, "size_multiple" : 32,' +
        ' "side_max" : 2048, "input_pixels_max" : 4194304, "input_side_max" :' +
        ' 4096, "upload_bytes_max" : 33554432 }', Body) > 0) and
        (Pos('"edit_steps" : 2', Body) > 0),
        'image edit: /api/catalogue carries "can_edit" and the details of an' +
        ' entry that can edit give limits.edit (defaults.edit_pixels) and' +
        ' defaults.edit_steps: ' + CanEditText + Body);

      UploadId := Server.PostUpload(SamplePng(96, 32, false));
      TallId := Server.PostUpload(SamplePng(4096, 1, false));
      ErrorText := Server.Refusal(csWebUIImageEditPath, '{"prompt": "x"}') +
        '|' + Server.Refusal(csWebUIImageEditPath, '{"upload": "' + UploadId +
        '"}') + '|' + Server.Refusal(csWebUIImageEditPath, '{"prompt": "x",' +
        ' "model": "absent-sd", "upload": "' + UploadId + '"}') + '|' +
        Server.Refusal(csWebUIImageEditPath, '{"prompt": "x", "upload":' +
        ' "nope"}') + '|' + Server.Refusal(csWebUIImageEditPath,
        '{"prompt": "x", "output": {"kind": "image", "id":' +
        ' "20200101-000000-000"}}') + '|' + Server.Refusal(csWebUIImageEditPath,
        '{"prompt": "x", "steps": 1, "upload": "' + UploadId + '"}') + '|' +
        Server.Refusal(csWebUIImageEditPath, '{"prompt": "x", "upload": "' +
        TallId + '"}') + '|' + Server.Refusal(csWebUIImageEditPath,
        '{"prompt": "x", "upload": "' + UploadId + '", "mask_upload": "' +
        UploadId + '"}');
      Check((ErrorText = '400 source_missing|400 prompt_empty|400 wrong_model|' +
        '404 upload_unknown|404 source_unknown|400 steps_out_of_range|400' +
        ' image_shape_not_supported|400 mask_not_offered') and not UploadGone(UploadId) and
        UploadGone(TallId), 'image edit: the refusals, an upload refused before' +
        ' its take stays, a 4096 x 1 upload refused after it is deleted: ' +
        ErrorText);
      Body := Server.PostUpload(SampleWav(16000, 1, 1600), csWebUIAudioUploadsPath);
      ErrorText := Server.Refusal(csWebUIImageEditPath, '{"prompt": "x",' +
        ' "upload": "' + Body + '"}');
      Check((Body <> '') and (ErrorText = '404 upload_unknown') and
        FileExists(Uploads.UploadsDir + Body + '.wav'), 'image edit: a sound' +
        ' upload id is unknown here, and the sound stays: ' + ErrorText);
      Uploads.Discard(Body);
      // Without the vision processor config: refused before the upload is taken.
      RenameFile(QwenDir + '/processor/preprocessor_config.json',
        QwenDir + '/processor/preprocessor_config.json.off');
      ErrorText := Server.Refusal(csWebUIImageEditPath, '{"prompt": "x",' +
        ' "upload": "' + UploadId + '"}');
      RenameFile(QwenDir + '/processor/preprocessor_config.json.off',
        QwenDir + '/processor/preprocessor_config.json');
      Check((ErrorText = '409 model_files_incomplete') and
        not UploadGone(UploadId), 'image edit: a model without' +
        ' processor/preprocessor_config.json is refused and the upload stays: ' +
        ErrorText);

      // No "steps": defaults.edit_steps (2).
      IsDone := RunEdit('{"upload": "' + UploadId + '", "name": "photo.png",' +
        ' "prompt": "make it red", "seed": 7}', 'done');
      Output := Server.OutputOfJob();
      Info := nil;
      Source := nil;
      if IsDone then
      begin
        Info := Output.Objects['info'];
        Source := Output.Objects['settings'].Objects['source'];
        FirstId := Output.Get('id', '');
      end;
      Check(IsDone and (Output.Get('kind', '') = 'image') and
        (Info.Get('input_width', 0) = 96) and (Info.Get('input_height', 0) = 32)
        and (Info.Get('width', 0) = 96) and (Info.Get('height', 0) = 32) and
        (Info.Get('steps', 0) = 2) and (Info.Get('seed', 0) = 7) and
        (Source.Get('kind', '') = 'upload') and
        (Source.Get('name', '') = 'photo.png') and
        (Output.Objects['settings'].Get('prompt', '') = 'make it red') and
        (Output.Get('input_url', '') = '/files/image/' + FirstId + '.input.png')
        and FileExists(ImageDir + FirstId + '.input.png') and
        UploadGone(UploadId) and (FilesIn(ImageDir, '.tmp') = '') and
        (Pos('"Reading the text encoder", "Reading the image network",' +
        ' "Reading the image decoder", "Loaded Pico Qwen", "Reading the vision' +
        ' encoder", "Reading the image encoder"]', Phases) > 0),
        'image edit: a 96 x 32 upload becomes a 96 x 32 "image" output (its' +
        ' aspect at 64 x 64 pixels) with input_url and settings.source; the' +
        ' upload is gone: ' + Phases);
      IsDone := RunEdit('{"output": {"kind": "image", "id": "' + FirstId +
        '"}, "prompt": "make it blue", "steps": 2, "seed": 7, "guidance": 2,' +
        ' "negative_prompt": "blurry"}', 'done');
      Output := Server.OutputOfJob();
      Check(IsDone and (Output.Objects['settings'].Objects['source'].Get('id',
        '') = FirstId) and (Output.Objects['info'].Get('guidance', 0.0) = 2) and
        FileExists(ImageDir + FirstId + '.png') and
        FileExists(ImageDir + Output.Get('id', '') + '.input.png') and
        (Pos('["Reading the vision encoder", "Reading the image encoder"]',
        Phases) = 1),
        'image edit: an earlier output is edited again (copied, kept) with a' +
        ' negative prompt at guidance 2 (the kept text encoder encodes both;' +
        ' the image encoders are read again per edit): ' + Phases);
    finally
      Server.Free;
      Uploads.Free;
      Catalogue.Free;
      HubSetCacheDir(OldCacheDir);
      RemoveFolderTree(TempRoot);
    end;
  end;

  // POST /api/uploads, its body rule, the upload store and the image checks.
  procedure UploadChecks(const ClientDir: string);
  const
    csImageWidth = 37;
    csImageHeight = 23;
    csUploadTypes: array[0..1] of string = ('application/octet-stream',
      'image/png');
    csRefusedUploadTypes: array[0..3] of string = ('application/json',
      'text/plain', 'multipart/form-data; boundary=x',
      'application/x-www-form-urlencoded');
    // Content-Length texts fcl-web's StrToIntDef reads as 16.
    csOddLengths: array[0..3] of string = ('$10', '+16', '0x10',
      '000000000000000000016');
    // Escapes that would reach <data>/uploads from <data>/outputs.
    csParentEscapes: array[0..4] of string = ('%2e%2e/', '..%2f', '.%2e/',
      '%2e%2e%2f', '%2E%2E/');
  type
    TSampleFile = record
      Name, Format, Bytes: string;
      HasAlpha: boolean;
    end;
  var
    Opt: TWebUIOptions;
    JobSystem: TWebUIJobSystem;
    Handler: TWebUIHTTPHandler;
    ServerThread: TServerThread;
    Store, StartStore: TWebUIUploadStore;
    TempRoot, BaseURL, Body, Headers, RawReply, ReplyCode, FirstId, StoredBytes,
      HalfRequest, Flipped, Problems: string;
    Samples: array of TSampleFile;
    Code, Port, SamplePos, CutPos, FlipPos, UploadPos: integer;
    Upload: TWebUIUpload;
    Reply: TJSONObject;
    Ids: TStringList;
    Socket: TInetSocket;
    IsAllRefused, IsAllAnswered: boolean;
    UploadStream: TMemoryStream;
    DecodedFormat: TWebUIImageFormat;
    PNMWriter: TFPWriterPNM;
    JPEGWriter: TFPWriterJPEG;
    UploadsFeature: TWebUIUploadsFeature;
    TypePos, ScanPos, WaitingBefore, MissingPos: integer;
    Cuts: array[0..3] of integer;
    HeldIds: array[0..2] of string;
    HeldUploads: TWebUIUploadArray;
    SortedIds: TStringList;
    LinkedDir, OtherDir, Escape: string;
    StartMs: QWord;
    {$IFDEF LINUX}
    RSSBeforeKB, PeakKB: int64;
    {$ENDIF}

    // A csImageWidth x csImageHeight gradient; with alpha a transparent corner.
    function SampleImage(WithAlpha: boolean): TFPMemoryImage;
    var
      X, Y: integer;
      Colour: TFPColor;
    begin
      Result := TFPMemoryImage.Create(csImageWidth, csImageHeight);
      for Y := 0 to csImageHeight - 1 do
        for X := 0 to csImageWidth - 1 do
        begin
          Colour.Red := X * 1700;
          Colour.Green := Y * 2800;
          Colour.Blue := (X + Y) * 1000;
          Colour.Alpha := alphaOpaque;
          if WithAlpha and (X < 5) and (Y < 5) then Colour.Alpha := $4000;
          Result.Colors[X, Y] := Colour;
        end;
    end;

    // The file Writer makes of a sample image; frees Writer.
    function Encoded(Writer: TFPCustomImageWriter; WithAlpha: boolean): string;
    var
      Image: TFPMemoryImage;
      Output: TMemoryStream;
    begin
      Image := SampleImage(WithAlpha);
      Output := TMemoryStream.Create;
      try
        Image.SaveToStream(Output, Writer);
        SetString(Result, PChar(Output.Memory), Output.Size);
      finally
        Output.Free;
        Image.Free;
        Writer.Free;
      end;
    end;

    procedure AddSample(const Name, Format, Bytes: string; HasAlpha: boolean);
    begin
      SetLength(Samples, Length(Samples) + 1);
      Samples[High(Samples)].Name := Name;
      Samples[High(Samples)].Format := Format;
      Samples[High(Samples)].Bytes := Bytes;
      Samples[High(Samples)].HasAlpha := HasAlpha;
    end;

    // A P3 (colour) or P1 (black and white) file of the sample image, made
    // here: TFPWriterPNM 3.2.2 writes a byte past its line buffer in text mode.
    function TextPNM(const Kind: string): string;
    var
      Image: TFPMemoryImage;
      X, Y: integer;
      Colour: TFPColor;
    begin
      Image := SampleImage(false);
      try
        Result := Format('%s'#10'# sample'#10'%d %d'#10, [Kind, csImageWidth,
          csImageHeight]);
        if Kind = 'P3' then Result := Result + '255'#10;
        for Y := 0 to csImageHeight - 1 do
        begin
          for X := 0 to csImageWidth - 1 do
          begin
            Colour := Image.Colors[X, Y];
            if Kind = 'P3' then
              Result := Result + Format('%d %d %d ', [Colour.Red shr 8,
                Colour.Green shr 8, Colour.Blue shr 8])
            else
              Result := Result + IntToStr(Ord(Colour.Red < $8000)) + ' ';
          end;
          Result := Result + #10;
        end;
      finally
        Image.Free;
      end;
    end;

    procedure AddSamples();
    var
      PNGWriter: TFPWriterPNG;
      BMPWriter: TFPWriterBMP;
    begin
      PNGWriter := TFPWriterPNG.Create;
      PNGWriter.UseAlpha := false;
      AddSample('PNG', 'png', Encoded(PNGWriter, false), false);
      PNGWriter := TFPWriterPNG.Create;
      PNGWriter.UseAlpha := true;
      AddSample('PNG with alpha', 'png', Encoded(PNGWriter, true), true);
      AddSample('JPEG', 'jpeg', Encoded(TFPWriterJPEG.Create, false), false);
      AddSample('BMP 24-bit', 'bmp', Encoded(TFPWriterBMP.Create, false), false);
      BMPWriter := TFPWriterBMP.Create;
      BMPWriter.BitsPerPixel := 32;
      AddSample('BMP 32-bit', 'bmp', Encoded(BMPWriter, true), false);
      AddSample('PNM P3', 'pnm', TextPNM('P3'), false);
      AddSample('PNM P1', 'pnm', TextPNM('P1'), false);
      AddSample('PCX', 'pcx', Encoded(TFPWriterPCX.Create, false), false);
    end;

    function RawUpload(const FileBytes, ContentType, ExtraHeaders: string): string;
    begin
      Result := RawHttpExchange(Port, 'POST /api/uploads HTTP/1.1'#13#10 +
        Format('Host: 127.0.0.1:%d'#13#10, [Port]) + ExtraHeaders +
        'Content-Type: ' + ContentType + #13#10 +
        Format('Content-Length: %d'#13#10#13#10, [Length(FileBytes)]) +
        FileBytes);
    end;

    // The JSON object after the head of a raw reply, or nil.
    function RawReplyJSON(const Raw: string): TJSONObject;
    var
      BodyPos: integer;
    begin
      BodyPos := Pos(#13#10#13#10, Raw);
      if BodyPos = 0 then Exit(nil);
      Result := ParseJSONObject(Copy(Raw, BodyPos + 4, MaxInt));
    end;

    // "<status> <error.code>" of an upload ("200 " when accepted); the
    // accepted upload stays in Reply, the error sentence in Body.
    function UploadAnswer(const FileBytes: string;
      const ContentType: string = 'application/octet-stream'): string;
    begin
      FreeAndNil(Reply);
      Body := '';
      RawReply := RawUpload(FileBytes, ContentType, '');
      Reply := RawReplyJSON(RawReply);
      Result := IntToStr(RawStatusCode(RawReply)) + ' ';
      if (Reply <> nil) and (Reply.Find('error') is TJSONObject) then
      begin
        Result := Result + Reply.Objects['error'].Get('code', '');
        Body := Reply.Objects['error'].Get('message', '');
      end;
    end;

    function UploadField(const Name: string): string;
    begin
      Result := '';
      if (Reply <> nil) and (Reply.Find('upload') is TJSONObject) and
        (Reply.Objects['upload'].Find(Name) <> nil) then
        Result := Reply.Objects['upload'].Find(Name).AsString;
    end;

    function FileCountIn(const Folder: string): integer;
    var
      Info: TSearchRec;
    begin
      Result := 0;
      if FindFirst(IncludeTrailingPathDelimiter(Folder) + '*', faAnyFile,
        Info) = 0 then
      try
        repeat
          if (Info.Attr and faDirectory) = 0 then Inc(Result);
        until FindNext(Info) <> 0;
      finally
        FindClose(Info);
      end;
    end;

    // True when FileName is an 8-bit RGB (or RGBA) PNG of Width x Height.
    function IsServerPNG(const FileName: string; Width, Height: integer;
      HasAlpha: boolean): boolean;
    var
      Bytes: string;
      Image: TFPMemoryImage;
      Reader: TFPReaderPNG;
      ColourType: integer;
    begin
      Result := false;
      if not FileExists(FileName) then exit;
      Bytes := FileBytes(FileName);
      if (Length(Bytes) < 33) or (Copy(Bytes, 13, 4) <> 'IHDR') then exit;
      ColourType := 2;
      if HasAlpha then ColourType := 6;
      if (Ord(Bytes[25]) <> 8) or (Ord(Bytes[26]) <> ColourType) then exit;
      Image := TFPMemoryImage.Create(0, 0);
      Reader := TFPReaderPNG.Create;
      try
        try
          Image.LoadFromFile(FileName, Reader);
        except
          exit;
        end;
        Result := (Image.Width = Width) and (Image.Height = Height);
      finally
        Reader.Free;
        Image.Free;
      end;
    end;

    function LE16Text(Value: integer): string;
    begin
      Result := Chr(Value and $FF) + Chr((Value shr 8) and $FF);
    end;

    function LE32Text(Value: int64): string;
    begin
      Result := LE16Text(Value and $FFFF) + LE16Text((Value shr 16) and $FFFF);
    end;

    function BE32Text(Value: int64): string;
    begin
      Result := Chr((Value shr 24) and $FF) + Chr((Value shr 16) and $FF) +
        Chr((Value shr 8) and $FF) + Chr(Value and $FF);
    end;

    // A PNG of an IHDR claiming Width x Height and an IEND (no pixels).
    function ClaimedPNG(Width, Height: int64): string;
    begin
      Result := #$89'PNG'#13#10#$1A#10 + BE32Text(13) + 'IHDR' +
        BE32Text(Width) + BE32Text(Height) + #8#2#0#0#0 + BE32Text(0) +
        BE32Text(0) + 'IEND' + BE32Text(0);
    end;

    // One PNG chunk: length, type, data and CRC.
    function PNGChunk(const Kind, Data: string): string;
    var
      Crc: cardinal;
    begin
      Crc := paszlib.crc32(0, nil, 0);
      Crc := paszlib.crc32(Crc, PChar(Kind + Data), Length(Kind) + Length(Data));
      Result := BE32Text(Length(Data)) + Kind + Data + BE32Text(Crc);
    end;

    // Raw compressed as one zlib stream.
    function ZlibOf(const Raw: string): string;
    var
      OutLength: cardinal;
    begin
      OutLength := Length(Raw) + 64;
      SetLength(Result, OutLength);
      paszlib.compress(PChar(Result), OutLength, PChar(Raw), Length(Raw));
      SetLength(Result, OutLength);
    end;

    // A 4 x 4 PNG of ColourType (2: RGB, 3: palette) whose chunks after IHDR
    // are Middle; its raw rows are RawBytes zero bytes.
    function CraftedPNG(ColourType: integer; const Middle: string): string;
    begin
      Result := #$89'PNG'#13#10#$1A#10 + PNGChunk('IHDR', BE32Text(4) +
        BE32Text(4) + #8 + Chr(ColourType) + #0#0#0) + Middle +
        PNGChunk('IEND', '');
    end;

    // The JPEG Bytes with the byte at Offset after the first Marker changed.
    function PatchedJPEG(const Bytes, Marker: string; Offset: integer;
      Value: byte): string;
    begin
      Result := Bytes;
      if Pos(Marker, Result) > 0 then
        Result[Pos(Marker, Result) + Offset] := Chr(Value);
    end;

    // Opens a socket and sends the head of an upload of Total bytes plus
    // Part of its body.
    function StartUpload(Total: integer; const Part: string): TInetSocket;
    var
      Text: string;
    begin
      Result := TInetSocket.Create('127.0.0.1', Port);
      Result.IOTimeout := 5000;
      Text := 'POST /api/uploads HTTP/1.1'#13#10 +
        Format('Host: 127.0.0.1:%d'#13#10, [Port]) +
        'Content-Type: application/octet-stream'#13#10 +
        Format('Content-Length: %d'#13#10#13#10, [Total]) + Part;
      Result.WriteBuffer(Text[1], Length(Text));
    end;

    function ReplyOf(Socket: TInetSocket): string;
    begin
      Result := '';
      try
        RawReadUntil(Socket, Result, '');
      except
        on E: Exception do Result := Result + ' read failed: ' + E.Message;
      end;
    end;

    // A request to Path with the Content-Length header LengthText and Body.
    function RawWithLength(const Path, ContentType, LengthText,
      BodyText: string): string;
    begin
      Result := RawHttpExchange(Port, 'POST ' + Path + ' HTTP/1.1'#13#10 +
        Format('Host: 127.0.0.1:%d'#13#10, [Port]) +
        'Content-Type: ' + ContentType + #13#10 +
        'Content-Length: ' + LengthText + #13#10#13#10 + BodyText);
    end;

    // A claimed-size file is refused as too_many_pixels naming SizeText, and
    // (Linux) the peak RSS of the request stays within 16 MiB.
    procedure CheckClaimedSize(const Name, FileBytes, SizeText: string);
    begin
      {$IFDEF LINUX}
      RSSBeforeKB := ProcessStatusKB('VmRSS');
      if not ResetProcessPeakRSS() then RSSBeforeKB := -1;
      {$ENDIF}
      ReplyCode := UploadAnswer(FileBytes);
      Check((ReplyCode = '400 too_many_pixels') and (Pos(SizeText, Body) > 0),
        'uploads: a ' + Name + ' whose header claims ' + SizeText +
        ' pixels is refused before decoding: ' + ReplyCode + ' ' + Body);
      {$IFDEF LINUX}
      PeakKB := ProcessStatusKB('VmHWM');
      if RSSBeforeKB > 0 then
        Check(PeakKB - RSSBeforeKB < 16 * 1024, Format('uploads: the %s' +
          ' claiming %s did not raise the peak memory (%d KB above the' +
          ' %d KB before)', [Name, SizeText, PeakKB - RSSBeforeKB, RSSBeforeKB]))
      else
        Skip('uploads: the ' + Name + ' claiming ' + SizeText +
          ' did not raise the peak memory', 'cannot reset VmHWM here');
      {$ELSE}
      Skip('uploads: the ' + Name + ' claiming ' + SizeText +
        ' did not raise the peak memory', 'peak memory is read from /proc on Linux');
      {$ENDIF}
    end;

  begin
    Port := FindFreeLoopbackPort();
    if Port <= 0 then
    begin
      Check(false, 'uploads: found a free port');
      exit;
    end;
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-uploads-%d', [GetProcessID()]);
    Opt := Default(TWebUIOptions);
    Opt.Host := '127.0.0.1';
    Opt.Port := Port;
    Opt.DataDir := TempRoot;
    Opt.ClientDir := ClientDir;
    BaseURL := Format('http://127.0.0.1:%d', [Port]);
    Reply := nil;
    Samples := nil;
    Ids := TStringList.Create;

    // Cleanup at start: only the names the store writes go.
    ForceDirectories(TempRoot + '/' + csWebUIUploadsFolder + '/keep');
    ForceDirectories(TempRoot + '/' + csWebUIOutputsFolder);
    with TStringList.Create do
    try
      Text := 'left over';
      SaveToFile(TempRoot + '/' + csWebUIUploadsFolder + '/20261214-101010-123.png');
      SaveToFile(TempRoot + '/' + csWebUIUploadsFolder +
        '/20261214-101010-123-2.png.tmp');
      SaveToFile(TempRoot + '/' + csWebUIUploadsFolder +
        '/20261214-101010-125-0123456789abcdef0123456789abcdef.wav');
      SaveToFile(TempRoot + '/' + csWebUIUploadsFolder + '/notes.txt');
      SaveToFile(TempRoot + '/' + csWebUIUploadsFolder + '/old.png');
      SaveToFile(TempRoot + '/' + csWebUIUploadsFolder + '/20261214-101010-123.jpg');
    finally
      Free;
    end;
    StartStore := TWebUIUploadStore.Create(TempRoot + '/' + csWebUIUploadsFolder);
    Check((StartStore.RemoveAllFiles() = 3) and
      (FileCountIn(StartStore.UploadsDir) = 3) and
      DirectoryExists(StartStore.UploadsDir + 'keep'),
      'uploads: RemoveAllFiles deletes <id>.png, <id>.wav and <id>.png.tmp' +
      ' only (ids with and without the random part); other files and folders' +
      ' stay');
    StartStore.Free;
    {$IFDEF UNIX}
    OtherDir := TempRoot + '/elsewhere';
    LinkedDir := TempRoot + '/linked-uploads';
    ForceDirectories(OtherDir);
    with TStringList.Create do
    try
      Text := 'not ours';
      SaveToFile(OtherDir + '/20261214-101010-124.png');
    finally
      Free;
    end;
    if fpSymlink(PChar(OtherDir), PChar(LinkedDir)) = 0 then
    begin
      StartStore := TWebUIUploadStore.Create(LinkedDir);
      Check((StartStore.RemoveAllFiles() = 0) and
        FileExists(OtherDir + '/20261214-101010-124.png'),
        'uploads: RemoveAllFiles deletes nothing through a linked folder');
      StartStore.Free;
    end
    else
      Check(false, 'uploads: made a linked uploads folder');
    {$ELSE}
    Skip('uploads: RemoveAllFiles deletes nothing through a linked folder',
      'makes the link with fpSymlink');
    {$ENDIF}
    RemoveFolderTree(TempRoot + '/' + csWebUIUploadsFolder);

    // Held uploads (chat): at most 2 here; borrowed ones are never deleted.
    StartStore := TWebUIUploadStore.Create(TempRoot + '/' + csWebUIUploadsFolder,
      csWebUIMaxWaitingUploads, 2);
    UploadStream := TMemoryStream.Create;
    try
      StartStore.RemoveAllFiles();
      for UploadPos := 0 to 2 do
      begin
        UploadStream.Clear;
        Body := SamplePng(4, 4, false);
        UploadStream.WriteBuffer(Body[1], Length(Body));
        HeldIds[UploadPos] := StartStore.AddImage(UploadStream, 64, 4096).Id;
      end;
      Check(IsWebUIUploadId(HeldIds[0]) and (HeldIds[0] <> HeldIds[1]) and
        not IsWebUIUploadId(Copy(HeldIds[0], 1, Length(HeldIds[0]) - 1) + 'G'),
        'uploads: an upload id is a time id, "-" and 32 random hex digits: ' +
        HeldIds[0]);
      Check(StartStore.Borrow([HeldIds[0], HeldIds[0]], [wukImage, wukImage],
        HeldUploads, MissingPos) and (StartStore.HeldCount() = 1) and
        (StartStore.WaitingCount() = 2) and
        not StartStore.Take(HeldIds[0], wukImage, Upload) and
        not StartStore.Borrow([HeldIds[1], HeldIds[0]], [wukImage, wukAudio],
        HeldUploads, MissingPos) and (MissingPos = 1) and
        (StartStore.WaitingCount() = 2),
        'uploads: Borrow holds an id named twice once, Take no longer finds it,' +
        ' and a wrong kind borrows nothing');
      StartStore.GiveBack([HeldIds[0], HeldIds[0]]);
      StartStore.Borrow([HeldIds[1]], [wukImage], HeldUploads, MissingPos);
      StartStore.GiveBack([HeldIds[1]]);
      StartStore.Borrow([HeldIds[0]], [wukImage], HeldUploads, MissingPos);
      StartStore.GiveBack([HeldIds[0]]);
      StartStore.Borrow([HeldIds[2]], [wukImage], HeldUploads, MissingPos);
      Check((StartStore.HeldCount() = 2) and
        FileExists(StartStore.UploadsDir + HeldIds[0] + '.png') and
        not FileExists(StartStore.UploadsDir + HeldIds[1] + '.png'),
        'uploads: over the held cap the least recently used upload goes');
      Check(StartStore.Remove(HeldIds[2]) and
        FileExists(StartStore.UploadsDir + HeldIds[2] + '.png') and
        not StartStore.Find(HeldIds[2], Upload),
        'uploads: Remove of a borrowed upload keeps its file while it is read');
      StartStore.GiveBack([HeldIds[2]]);
      Check(not FileExists(StartStore.UploadsDir + HeldIds[2] + '.png') and
        (StartStore.HeldCount() = 1) and StartStore.Remove(HeldIds[0]) and
        not FileExists(StartStore.UploadsDir + HeldIds[0] + '.png') and
        not StartStore.Remove(HeldIds[0]),
        'uploads: the last GiveBack deletes a removed upload; Remove of a held' +
        ' one deletes it at once');
    finally
      UploadStream.Free;
      UploadStream := nil;
      StartStore.Free;
    end;
    RemoveFolderTree(TempRoot + '/' + csWebUIUploadsFolder);

    Store := TWebUIUploadStore.Create(TempRoot + '/' + csWebUIUploadsFolder);
    JobSystem := TWebUIJobSystem.Create(50);
    Handler := TWebUIHTTPHandler.Create(Opt, JobSystem);
    Handler.AddFeature(TWebUIDebugFeature.Create);
    UploadsFeature := TWebUIUploadsFeature.Create(Store);
    // Short test limits: a pause of 1.5 s, a whole body in 2.2 s.
    UploadsFeature.BodyTimeMs := 2200;
    Handler.AddFeature(UploadsFeature);
    ServerThread := TServerThread.Create(true);
    ServerThread.FreeOnTerminate := false;
    ServerThread.Server := CreateWebUIHTTPServer(Handler, Opt.Host, Opt.Port);
    TWebUIHTTPServer(ServerThread.Server).ReceiveTimeoutMs := 1500;
    ServerThread.Start;
    try
      UploadPos := 0;
      repeat
        HttpCall('GET', BaseURL + '/api/system', '', Code, Headers);
        Inc(UploadPos);
        if Code <= 0 then Sleep(50);
      until (Code > 0) or (UploadPos > 60);
      AddSamples();

      // The body rules: the JSON routes keep theirs.
      RawReply := RawHttpExchange(Port, 'POST /api/debug/job HTTP/1.1'#13#10 +
        Format('Host: 127.0.0.1:%d'#13#10, [Port]) +
        'Content-Type: application/json'#13#10 +
        'Content-Length: 2097152'#13#10#13#10);
      Check((RawStatusCode(RawReply) = 413) and
        (Pos('"code" : "request_too_large"', RawReply) > 0) and
        (Pos('larger than 1024 KiB', RawReply) > 0),
        'upload rules: a 2 MiB JSON body to another route is still 413 (1024 KiB)');
      for TypePos := 0 to High(csUploadTypes) do
      begin
        HttpCallWithHeaders('POST', BaseURL + '/api/debug/job', '{"seconds":0.1}',
          ['Content-Type: ' + csUploadTypes[TypePos]], Code, Headers);
        Check(Code = 415, Format('upload rules: another route still refuses a' +
          ' %s body with 415 (%d)', [csUploadTypes[TypePos], Code]));
      end;
      for TypePos := 0 to High(csRefusedUploadTypes) do
        Check(Copy(UploadAnswer(Samples[0].Bytes, csRefusedUploadTypes[TypePos]),
          1, 3) = '415', 'upload rules: POST /api/uploads refuses ' +
          csRefusedUploadTypes[TypePos] + ' with 415');
      Check(UploadAnswer(Samples[0].Bytes, 'image/png') = '200 ',
        'upload rules: POST /api/uploads takes Content-Type image/png');
      RawReply := RawHttpExchange(Port, 'POST /api/uploads HTTP/1.1'#13#10 +
        Format('Host: 127.0.0.1:%d'#13#10, [Port]) +
        'Content-Type: application/octet-stream'#13#10 +
        Format('Content-Length: %d'#13#10#13#10, [33 * 1024 * 1024]));
      Check((RawStatusCode(RawReply) = 413) and
        (Pos('larger than 32 MB', RawReply) > 0) and
        (FileCountIn(Store.UploadsDir) = 1),
        'upload rules: a 33 MiB upload is 413 "larger than 32 MB", unread and' +
        ' not stored');
      RawReply := RawHttpExchange(Port, 'POST /api/uploads HTTP/1.1'#13#10 +
        Format('Host: 127.0.0.1:%d'#13#10, [Port]) +
        'Content-Type: application/octet-stream'#13#10 +
        'Transfer-Encoding: chunked'#13#10#13#10);
      Check((RawStatusCode(RawReply) = 411) and
        (Pos('"length_required"', RawReply) > 0),
        'upload rules: a chunked upload without Content-Length is 411');
      Check(Copy(UploadAnswer(''), 1, 16) = '400 upload_empty',
        'upload rules: an empty upload is 400 upload_empty');
      RawReply := RawUpload(Samples[0].Bytes, 'application/octet-stream',
        'Origin: http://attacker.example'#13#10);
      Check(RawStatusCode(RawReply) = 403,
        'upload rules: an upload from a foreign Origin is 403');
      RawReply := RawHttpExchange(Port, 'POST /api/uploads HTTP/1.1'#13#10 +
        Format('Host: attacker.example:%d'#13#10, [Port]) +
        'Content-Type: application/octet-stream'#13#10 +
        Format('Content-Length: %d'#13#10#13#10, [Length(Samples[0].Bytes)]) +
        Samples[0].Bytes);
      Check(RawStatusCode(RawReply) = 403,
        'upload rules: an upload addressed to a foreign Host is 403');
      HttpCall('GET', BaseURL + '/api/uploads', '', Code, Headers);
      Check((Code = 405) and (Pos('Allow: POST', Headers) > 0),
        'upload rules: GET /api/uploads is 405 with Allow: POST');

      // Every sample format: 200 with its size, format and alpha, stored as
      // a PNG the server wrote.
      for SamplePos := 0 to High(Samples) do
      begin
        ReplyCode := UploadAnswer(Samples[SamplePos].Bytes);
        Upload := Default(TWebUIUpload);
        Check((ReplyCode = '200 ') and (UploadField('width') = '37') and
          (UploadField('height') = '23') and
          (UploadField('format') = Samples[SamplePos].Format) and
          (Reply.Objects['upload'].Get('has_alpha', not
          Samples[SamplePos].HasAlpha) = Samples[SamplePos].HasAlpha) and
          (UploadField('bytes') = IntToStr(Length(Samples[SamplePos].Bytes))) and
          (Reply.Get('now_ms', int64(0)) > 0),
          'uploads: a ' + Samples[SamplePos].Name + ' is 200 with 37 x 23, ' +
          Samples[SamplePos].Format + ', has_alpha and bytes: ' + ReplyCode + Body);
        Check(Store.Take(UploadField('id'), wukImage, Upload) and
          IsServerPNG(Upload.FileName, 37, 23, Samples[SamplePos].HasAlpha) and
          (FileBytes(Upload.FileName) <> Samples[SamplePos].Bytes) and
          (ExtractFilePath(Upload.FileName) = Store.UploadsDir),
          'uploads: the ' + Samples[SamplePos].Name + ' is stored as an 8-bit ' +
          'PNG the server wrote, not the bytes sent');
        DeleteFile(Upload.FileName);
      end;

      // Formats and files this program does not read.
      ReplyCode := UploadAnswer('GIF89a'#1#0#1#0#0#0#0',' + StringOfChar(#0, 20));
      Check((ReplyCode = '400 image_format_not_accepted') and
        (Pos('GIF images', Body) > 0), 'uploads: a GIF is refused, naming' +
        ' GIF: ' + Body);
      ReplyCode := UploadAnswer('II*'#0 + StringOfChar(#0, 40));
      Check(ReplyCode = '400 image_format_not_accepted',
        'uploads: a TIFF is refused: ' + Body);
      ReplyCode := UploadAnswer('RIFF'#0#0#0#0'WEBPVP8 ' + StringOfChar(#0, 20));
      Check(ReplyCode = '400 image_format_not_accepted',
        'uploads: a WebP is refused: ' + Body);
      StoredBytes := Samples[3].Bytes;
      StoredBytes[29] := #8;
      ReplyCode := UploadAnswer(StoredBytes);
      Check(ReplyCode = '400 image_format_not_accepted',
        'uploads: an 8-bit (palette) BMP is refused: ' + Body);
      PNMWriter := TFPWriterPNM.Create;
      PNMWriter.BinaryFormat := true;
      PNMWriter.ColorDepth := pcdRGB;
      ReplyCode := UploadAnswer(Encoded(PNMWriter, false));
      Check(ReplyCode = '400 image_format_not_accepted', 'uploads: a binary' +
        ' PNM (P6) is refused (the 3.2.2 reader cannot read one): ' + Body);
      ReplyCode := UploadAnswer('Hello, this is a text file and not an image.'#10);
      Check(ReplyCode = '400 not_an_image',
        'uploads: text bytes are 400 not_an_image: ' + Body);
      ReplyCode := UploadAnswer(#0#0#2#0#0#0#0#0#0#0#0#0#16#0#16#0#24#0 +
        StringOfChar(#7, 768));
      Check(ReplyCode = '400 not_an_image',
        'uploads: a TGA (no signature) is 400 not_an_image');

      // Crafted files the readers would take with unset memory or a leak.
      ReplyCode := UploadAnswer(CraftedPNG(3, PNGChunk('PLTE', #1#2#3) +
        PNGChunk('PLTE', #4#5#6) + PNGChunk('IDAT', ZlibOf(StringOfChar(#0,
        20)))));
      Check(ReplyCode = '400 image_damaged', 'uploads: a PNG with two PLTE' +
        ' chunks is refused: ' + ReplyCode);
      ReplyCode := UploadAnswer(CraftedPNG(3, PNGChunk('PLTE', #1#2#3) +
        PNGChunk('IDAT', ZlibOf(StringOfChar(#0, 20))) +
        PNGChunk('PLTE', #4#5#6)));
      Check(ReplyCode = '400 image_damaged', 'uploads: a PNG with a PLTE after' +
        ' its IDAT is refused: ' + ReplyCode);
      ReplyCode := UploadAnswer(CraftedPNG(3, PNGChunk('PLTE', #1#2#3) +
        PNGChunk('IDAT', ZlibOf(StringOfChar(#0, 20)))));
      Check(ReplyCode = '200 ', 'uploads: the same palette PNG with one PLTE' +
        ' is taken: ' + ReplyCode + Body);
      ReplyCode := UploadAnswer(CraftedPNG(2, PNGChunk('IDAT',
        ZlibOf(StringOfChar(#0, 26)))));
      Check(ReplyCode = '400 image_damaged', 'uploads: a PNG whose zlib data' +
        ' ends after 2 of its 4 rows is refused: ' + ReplyCode);
      ReplyCode := UploadAnswer(CraftedPNG(2, PNGChunk('IDAT',
        ZlibOf(StringOfChar(#0, 53)))));
      Check(ReplyCode = '400 image_damaged', 'uploads: a PNG whose zlib data' +
        ' holds more than its rows is refused: ' + ReplyCode);
      ReplyCode := UploadAnswer(CraftedPNG(2, PNGChunk('IDAT',
        ZlibOf(StringOfChar(#0, 52)))));
      Check(ReplyCode = '200 ', 'uploads: the same PNG with all 4 rows is' +
        ' taken: ' + ReplyCode + Body);
      // FF DA, length (2), count, then id and tables per component.
      ReplyCode := UploadAnswer(PatchedJPEG(Samples[2].Bytes, #$FF#$DA, 7,
        Ord(Samples[2].Bytes[Pos(#$FF#$DA, Samples[2].Bytes) + 5])));
      Check(ReplyCode = '400 image_damaged', 'uploads: a JPEG scan that names' +
        ' a component twice is refused: ' + ReplyCode);
      ReplyCode := UploadAnswer(PatchedJPEG(Samples[2].Bytes, #$FF#$DA, 5, 200));
      Check(ReplyCode = '400 image_damaged', 'uploads: a JPEG scan that names' +
        ' a component the frame lacks is refused: ' + ReplyCode);
      ReplyCode := UploadAnswer(PatchedJPEG(Samples[2].Bytes, #$FF#$C0, 1, $C3));
      Check((ReplyCode = '400 image_format_not_accepted') and
        (Pos('This kind of JPEG image', Body) > 0), 'uploads: a lossless' +
        ' (SOF3) JPEG is refused as a kind this program cannot read: ' +
        ReplyCode + ' ' + Body);
      ReplyCode := UploadAnswer(PatchedJPEG(Samples[2].Bytes, #$FF#$C0, 1, $C9));
      Check(ReplyCode = '400 image_format_not_accepted', 'uploads: an' +
        ' arithmetic-coded (SOF9) JPEG is refused as a kind: ' + ReplyCode);
      JPEGWriter := TFPWriterJPEG.Create;
      JPEGWriter.ProgressiveEncoding := true;
      StoredBytes := Encoded(JPEGWriter, false);
      Flipped := Copy(StoredBytes, 1, Length(StoredBytes) - 2);
      // The last scan, repeated until there are csWebUIMaxJPEGScans + 1.
      CutPos := Length(Flipped);
      while (CutPos > 1) and (Copy(Flipped, CutPos, 2) <> #$FF#$DA) do Dec(CutPos);
      Body := Copy(Flipped, CutPos, MaxInt);
      ScanPos := 0;
      for FlipPos := 1 to Length(Flipped) - 1 do
        if Copy(Flipped, FlipPos, 2) = #$FF#$DA then Inc(ScanPos);
      for FlipPos := ScanPos + 1 to csWebUIMaxJPEGScans + 1 do
        Flipped := Flipped + Body;
      Check((UploadAnswer(StoredBytes) = '200 ') and
        (UploadAnswer(Flipped + #$FF#$D9) = '400 image_damaged'),
        Format('uploads: a progressive JPEG (%d scans) is taken; with %d scans' +
        ' it is refused', [ScanPos, csWebUIMaxJPEGScans + 1]));

      // Headers that claim a huge image: refused before any pixel memory.
      CheckClaimedSize('PNG', ClaimedPNG(100000, 100000), '100,000 × 100,000');
      CheckClaimedSize('JPEG', #$FF#$D8#$FF#$C0#0#17#8#$FF#$FF#$FF#$FF#3 +
        #1#$11#0#2#$11#0#3#$11#0#$FF#$D9, '65,535 × 65,535');
      CheckClaimedSize('BMP', 'BM' + LE32Text(54) + LE32Text(0) + LE32Text(54) +
        LE32Text(40) + LE32Text(100000) + LE32Text(100000) + LE16Text(1) +
        LE16Text(24) + StringOfChar(#0, 24), '100,000 × 100,000');
      CheckClaimedSize('PNM', 'P3'#10'100000 100000'#10'255'#10'1 2 3'#10,
        '100,000 × 100,000');
      CheckClaimedSize('PCX', #10#5#1#8 + LE16Text(0) + LE16Text(0) +
        LE16Text(65534) + LE16Text(65534) + StringOfChar(#0, 53) + #3 +
        LE16Text(65535) + LE16Text(1) + StringOfChar(#0, 58), '65,535 × 65,535');
      ReplyCode := UploadAnswer(ClaimedPNG(3000, 3000));
      Check((ReplyCode = '400 too_many_pixels') and
        (Pos('3,000 × 3,000 pixels', Body) > 0) and
        (Pos('4,194,304 pixels (2048 × 2048)', Body) > 0),
        'uploads: 3000 x 3000 names its size and the limit in pixels: ' + Body);
      ReplyCode := UploadAnswer(ClaimedPNG(5000, 10));
      Check((ReplyCode = '400 too_many_pixels') and
        (Pos('5,000 × 10 pixels', Body) > 0) and
        (Pos('at most 4,096 pixels', Body) > 0),
        'uploads: a side over 4096 names the side limit: ' + Body);
      UploadStream := TMemoryStream.Create;
      try
        UploadStream.WriteBuffer(Samples[0].Bytes[1], Length(Samples[0].Bytes));
        try
          DecodeUploadedImage(UploadStream, 4096, 100, DecodedFormat).Free;
          ReplyCode := 'decoded';
        except
          on E: EWebUIUploadRefused do ReplyCode := E.Code;
        end;
      finally
        UploadStream.Free;
      end;
      Check(ReplyCode = 'too_many_pixels', 'uploads: DecodeUploadedImage takes' +
        ' a caller''s smaller limit (37 x 23 over 100 pixels)');

      // Truncated files: 400 for every format.
      for SamplePos := 0 to High(Samples) do
      begin
        Problems := '';
        Cuts[0] := 10;
        Cuts[1] := 30;
        Cuts[2] := Length(Samples[SamplePos].Bytes) div 2;
        Cuts[3] := Length(Samples[SamplePos].Bytes) - 8;
        for CutPos in Cuts do
        begin
          ReplyCode := UploadAnswer(Copy(Samples[SamplePos].Bytes, 1, CutPos));
          if Copy(ReplyCode, 1, 3) <> '400' then
            Problems := Problems + Format(' %d bytes: %s;', [CutPos, ReplyCode]);
        end;
        Check(Problems = '', 'uploads: a ' + Samples[SamplePos].Name +
          ' cut at 10, 30, half and all but 8 bytes is 400' + Problems);
      end;

      // Bit flips: never a 500 or a crash; a PNG (CRC) is always refused.
      for SamplePos := 0 to High(Samples) do
      begin
        IsAllRefused := true;
        IsAllAnswered := true;
        for FlipPos := 0 to 47 do
        begin
          Flipped := Samples[SamplePos].Bytes;
          CutPos := 1 + FlipPos * Length(Flipped) div 48;
          Flipped[CutPos] := Chr(Ord(Flipped[CutPos]) xor (1 shl (FlipPos mod 8)));
          ReplyCode := UploadAnswer(Flipped);
          if Copy(ReplyCode, 1, 3) <> '400' then IsAllRefused := false;
          if (Copy(ReplyCode, 1, 3) <> '400') and (ReplyCode <> '200 ') then
            IsAllAnswered := false;
        end;
        Check(IsAllAnswered, 'uploads: 48 bit flips of a ' +
          Samples[SamplePos].Name + ' each answer 200 or 400');
        if Samples[SamplePos].Format = 'png' then
          Check(IsAllRefused, 'uploads: every bit flip of a ' +
            Samples[SamplePos].Name + ' is 400 (CRC)');
      end;
      HttpCall('GET', BaseURL + '/api/system', '', Code, Headers);
      Check(Code = 200, 'uploads: the server answers after the damaged files');

      // One upload in transfer at a time: a second is 429 meanwhile.
      HalfRequest := 'POST /api/uploads HTTP/1.1'#13#10 +
        Format('Host: 127.0.0.1:%d'#13#10, [Port]) +
        'Content-Type: application/octet-stream'#13#10 +
        Format('Content-Length: %d'#13#10#13#10, [Length(Samples[0].Bytes)]);
      Socket := TInetSocket.Create('127.0.0.1', Port);
      try
        Socket.IOTimeout := 5000;
        Body := HalfRequest + Copy(Samples[0].Bytes, 1, 20);
        Socket.WriteBuffer(Body[1], Length(Body));
        Sleep(300);
        // Sent whole: a refused body this small is read and dropped first.
        RawReply := RawHttpExchange(Port, HalfRequest + Samples[0].Bytes);
        Check((RawStatusCode(RawReply) = 429) and
          (Pos('"code" : "busy"', RawReply) > 0) and
          (Pos('Another image is being received', RawReply) > 0),
          'uploads: a second upload while one is in transfer is 429 busy');
        Body := Copy(Samples[0].Bytes, 21, MaxInt);
        Socket.WriteBuffer(Body[1], Length(Body));
        RawReply := '';
        RawReadUntil(Socket, RawReply, '');
        Check(RawStatusCode(RawReply) = 200,
          'uploads: the first upload, finished after the 429, is 200');
      finally
        Socket.Free;
      end;
      Check(Copy(UploadAnswer(Samples[0].Bytes), 1, 4) = '200 ',
        'uploads: after it, the next upload is taken again');

      // Reading has time limits; a short or stalled body is dropped.
      WaitingBefore := Store.WaitingCount();
      Socket := StartUpload(Length(Samples[0].Bytes), Copy(Samples[0].Bytes, 1,
        Length(Samples[0].Bytes) div 2));
      try
        fpShutdown(Socket.Handle, 1);
        RawReply := ReplyOf(Socket);
      finally
        Socket.Free;
      end;
      Check((RawStatusCode(RawReply) = 400) and
        (Pos('"body_incomplete"', RawReply) > 0) and
        (Store.WaitingCount() = WaitingBefore),
        'uploads: a body that ends before its Content-Length is 400' +
        ' body_incomplete and nothing is stored');
      StartMs := GetTickCount64();
      Socket := StartUpload(Length(Samples[0].Bytes), Copy(Samples[0].Bytes, 1,
        10));
      try
        RawReply := ReplyOf(Socket);
      finally
        Socket.Free;
      end;
      Check((RawStatusCode(RawReply) = 408) and
        (Pos('"request_timeout"', RawReply) > 0) and
        (GetTickCount64() - StartMs < 4000),
        Format('uploads: a stalled upload ends with 408 after the receive' +
        ' timeout (%d ms)', [GetTickCount64() - StartMs]));
      Check(Copy(UploadAnswer(Samples[0].Bytes), 1, 4) = '200 ',
        'uploads: after the stalled one, an upload is taken (the slot is free)');
      // One byte each 500 ms: no pause reaches 1.5 s, the whole passes 2.2 s.
      Socket := StartUpload(Length(Samples[0].Bytes), Samples[0].Bytes[1]);
      try
        for FlipPos := 2 to 6 do
        begin
          Sleep(500);
          Socket.WriteBuffer(Samples[0].Bytes[FlipPos], 1);
        end;
        RawReply := ReplyOf(Socket);
      finally
        Socket.Free;
      end;
      Check((RawStatusCode(RawReply) = 408) and
        (Pos('took longer than 2 seconds', RawReply) > 0),
        'uploads: a trickling upload ends with 408 at the body time limit');
      for TypePos := 0 to High(csOddLengths) do
      begin
        Escape := csOddLengths[TypePos];
        RawReply := RawWithLength('/api/debug/job', 'application/json', Escape,
          '{"seconds":0.1}');
        Check((RawStatusCode(RawReply) = 400) and
          (Pos('"invalid_content_length"', RawReply) > 0),
          'upload rules: Content-Length "' + Escape + '" on a JSON route is 400');
        RawReply := RawWithLength(csWebUIUploadsPath, 'application/octet-stream',
          Escape, StringOfChar('x', 16));
        Check((RawStatusCode(RawReply) = 400) and
          (Pos('"invalid_content_length"', RawReply) > 0),
          'upload rules: Content-Length "' + Escape + '" on the upload route is 400');
      end;
      RawReply := RawWithLength('/api/debug/job', 'application/json',
        '2147483647', '');
      Check(RawStatusCode(RawReply) = 413, 'upload rules: a Content-Length of' +
        ' 2^31 - 1 on a JSON route is 413');
      RawReply := RawHttpExchange(Port, 'POST /api/uploads HTTP/1.1'#13#10 +
        Format('Host: 127.0.0.1:%d'#13#10, [Port]) +
        'Content-Type: application/octet-stream'#13#10#13#10);
      Check(RawStatusCode(RawReply) = 411, 'upload rules: an upload with' +
        ' neither Content-Length nor Transfer-Encoding is 411');
      RawReply := RawUpload(Samples[0].Bytes, 'application/octet-stream',
        Format('Origin: http://127.0.0.1:%d'#13#10, [Port]));
      Check(RawStatusCode(RawReply) = 200,
        'upload rules: an upload with the page''s own Origin is 200');
      RawReply := RawUpload(Samples[0].Bytes, 'text/plain', '');
      Check((RawStatusCode(RawReply) = 415) and
        (Pos('Reload the page, then send the image again.', RawReply) > 0),
        'upload rules: the upload 415 sentence is plain');

      // Take, Discard and the cap of waiting uploads.
      FirstId := UploadField('id');
      Check(Store.Take(FirstId, wukImage, Upload) and FileExists(Upload.FileName) and
        not Store.Take(FirstId, wukImage, Upload),
        'uploads: Take gives an upload once; a second Take of its id fails');
      DeleteFile(Upload.FileName);
      UploadAnswer(Samples[0].Bytes);
      FirstId := UploadField('id');
      Check(Store.Discard(FirstId) and not Store.Take(FirstId, wukImage, Upload),
        'uploads: Discard removes a waiting upload');
      // Empties the store of the uploads the checks above left.
      Store.RemoveAllFiles();
      for UploadPos := 1 to csWebUIMaxWaitingUploads + 2 do
      begin
        UploadAnswer(Samples[0].Bytes);
        Ids.Add(UploadField('id'));
      end;
      Check((Store.WaitingCount() = csWebUIMaxWaitingUploads) and
        (FileCountIn(Store.UploadsDir) = csWebUIMaxWaitingUploads) and
        not Store.Take(Ids[0], wukImage, Upload) and not Store.Take(Ids[1], wukImage, Upload) and
        Store.Take(Ids[2], wukImage, Upload),
        Format('uploads: 12 uploads keep the newest %d; the 2 oldest are' +
        ' gone (%d waiting, %d files)', [csWebUIMaxWaitingUploads,
        Store.WaitingCount(), FileCountIn(Store.UploadsDir)]));
      SortedIds := TStringList.Create;
      try
        SortedIds.Assign(Ids);
        SortedIds.Sort;
        Problems := '';
        for UploadPos := 1 to SortedIds.Count - 1 do
          if SortedIds[UploadPos] = SortedIds[UploadPos - 1] then
            Problems := Problems + ' ' + SortedIds[UploadPos];
        Check((SortedIds.Count = 12) and (Problems = ''),
          'uploads: the 12 ids are all different' + Problems);
      finally
        SortedIds.Free;
      end;

      // Never under outputs/, never served.
      Check(FileCountIn(Handler.OutputsDir) = 0,
        'uploads: nothing is written under outputs/');
      // Each path names the real stored file if /files/ resolved it wrongly.
      Check(FileExists(Store.UploadsDir + Ids[5] + '.png'),
        'uploads: the upload the /files/ checks ask for is on disk');
      for TypePos := 0 to High(csParentEscapes) do
      begin
        Escape := csParentEscapes[TypePos];
        RawReply := RawHttpExchange(Port, 'GET /files/' + Escape + 'uploads/' +
          Ids[5] + '.png HTTP/1.1'#13#10 + Format('Host: 127.0.0.1:%d'#13#10#13#10,
          [Port]));
        Code := RawStatusCode(RawReply);
        Check((Code = 400) or (Code = 403) or (Code = 404), Format('uploads:' +
          ' /files/%suploads/<id>.png does not serve the upload (%d)',
          [Escape, RawStatusCode(RawReply)]));
      end;

      // A store that cannot write: 500 upload_not_saved, nothing kept.
      WaitingBefore := Store.WaitingCount();
      RemoveFolderTree(Store.UploadsDir);
      with TStringList.Create do
      try
        Text := 'a file where the folder should be';
        SaveToFile(ExcludeTrailingPathDelimiter(Store.UploadsDir));
      finally
        Free;
      end;
      ReplyCode := UploadAnswer(Samples[0].Bytes);
      Check((ReplyCode = '500 upload_not_saved') and
        (Store.WaitingCount() = WaitingBefore), 'uploads: an upload the store' +
        ' cannot write is 500 upload_not_saved: ' + ReplyCode + ' ' + Body);
      DeleteFile(ExcludeTrailingPathDelimiter(Store.UploadsDir));
    finally
      FreeAndNil(Reply);
      Ids.Free;
      Handler.RequestStop();
      ServerThread.WaitFor;
      JobSystem.Jobs.CancelAll();
      ServerThread.Server.Free;
      ServerThread.Free;
      Handler.Free;
      JobSystem.Free;
      Store.Free;
      RemoveFolderTree(TempRoot);
    end;
  end;

  // WhisperPartStarts on sounds of parts of 6000 samples: a window of 30
  // samples, a step of 7, and the last 1000 samples of a part searched.
  procedure WhisperPartStartsChecks();
  const
    csPartSamples = 6000;
  var
    Samples: TNNetVolume;

    // SampleCount samples of a tone of Amplitude.
    procedure MakeTone(SampleCount: integer; Amplitude: TNeuralFloat);
    var
      SamplePos: integer;
    begin
      Samples.ReSize(SampleCount, 1, 1);
      for SamplePos := 0 to SampleCount - 1 do
        Samples.FData[SamplePos] := Amplitude * Sin(2 * Pi * SamplePos / 10);
    end;

    procedure Quieten(FirstSample, SampleCount: integer; Volume: TNeuralFloat);
    var
      SamplePos: integer;
    begin
      for SamplePos := FirstSample to FirstSample + SampleCount - 1 do
        Samples.FData[SamplePos] := Samples.FData[SamplePos] * Volume;
    end;

    // The starts as text, after a check of what holds for every sound.
    function StartsText(): string;
    var
      Starts: TIntegerDynArray;
      PartPos, PartEnd: integer;
      IsRight: boolean;
    begin
      Starts := WhisperPartStarts(Samples, csPartSamples);
      Result := '';
      IsRight := (Samples.Size = 0) = (Length(Starts) = 0);
      if Length(Starts) > 0 then IsRight := IsRight and (Starts[0] = 0);
      for PartPos := 0 to High(Starts) do
      begin
        if PartPos < High(Starts) then PartEnd := Starts[PartPos + 1]
        else PartEnd := Samples.Size;
        IsRight := IsRight and (PartEnd > Starts[PartPos]) and
          (PartEnd - Starts[PartPos] <= csPartSamples);
        Result := Result + ' ' + IntToStr(Starts[PartPos]);
      end;
      if not IsRight then Result := Result + ' (wrong parts)';
    end;

  var
    Text: string;
  begin
    Samples := TNNetVolume.Create;
    try
      MakeTone(15000, 0.5);
      Quieten(5200, 100, 0);
      Quieten(10700, 100, 0);
      Text := StartsText();
      // Windows start at 5970 - 7k and, for the second part, 11255 - 7k.
      Check(Text = ' 0 5285 10780', 'transcribe: a part ends in the latest' +
        ' quietest window of a pause, and the next part is searched from' +
        ' there:' + Text);
      MakeTone(15000, 0.5);
      Quieten(4800, 100, 0);
      Quieten(6100, 100, 0);
      Quieten(11500, 100, 0.6);
      Text := StartsText();
      Check(Text = ' 0 6000 12000', 'transcribe: a pause outside the last sixth' +
        ' of a part, and a dip that is not quiet enough, leave the parts at' +
        ' full length:' + Text);
      MakeTone(15000, 0.5);
      Text := StartsText();
      MakeTone(15000, 0);
      Text := Text + '|' + StartsText();
      MakeTone(6000, 0.5);
      Quieten(5500, 100, 0);
      Text := Text + '|' + StartsText();
      MakeTone(6001, 0.5);
      Text := Text + '|' + StartsText();
      MakeTone(0, 0);
      Text := Text + '|' + StartsText();
      Check(Text = ' 0 6000 12000| 0 6000 12000| 0| 0 6000|',
        'transcribe: the parts of a steady tone, of silence, of exactly one' +
        ' part, of one sample more and of no samples:' + Text);
    finally
      Samples.Free;
    end;
  end;

  // NarrowToSound on made-up sounds; GroupSubtitleCues, ShareTimeOverText, SrtText
  // and VttText on made-up words.
  procedure SubtitleTextChecks();
  var
    Words: TWebUITimedTexts;

    procedure AddWord(const Text: string; StartSeconds, EndSeconds: double);
    begin
      SetLength(Words, Length(Words) + 1);
      Words[High(Words)].Text := Text;
      Words[High(Words)].StartSeconds := StartSeconds;
      Words[High(Words)].EndSeconds := EndSeconds;
    end;

    // The cues of Words as "start-end text|...", "/" between lines, after a
    // check of what holds for all cues; forgets Words.
    function CuesText(): string;
    var
      Cues: TWebUITimedTexts;
      CuePos, LinePos: integer;
      Lines: TStringArray;
      IsRight: boolean;
    begin
      Cues := GroupSubtitleCues(Words);
      Words := nil;
      Result := '';
      IsRight := true;
      for CuePos := 0 to High(Cues) do
      begin
        Lines := Cues[CuePos].Text.Split([#10]);
        IsRight := IsRight and (Length(Lines) in [1, 2]) and
          (Cues[CuePos].EndSeconds > Cues[CuePos].StartSeconds) and
          (Cues[CuePos].EndSeconds - Cues[CuePos].StartSeconds < 7.0011) and
          ((CuePos = 0) or
          (Cues[CuePos].StartSeconds >= Cues[CuePos - 1].EndSeconds));
        for LinePos := 0 to High(Lines) do
          IsRight := IsRight and (Lines[LinePos] <> '') and
            (CodePointCount(Lines[LinePos]) <= 42);
        if CuePos > 0 then Result := Result + '|';
        Result := Result + Format('%.3f-%.3f ', [Cues[CuePos].StartSeconds,
          Cues[CuePos].EndSeconds]) +
          StringReplace(Cues[CuePos].Text, #10, '/', [rfReplaceAll]);
      end;
      if not IsRight then Result := Result + ' (wrong cues)';
    end;

    // The times NarrowToSound gives a word of 0.5 to 2.5 s in a 3 s sound of
    // QuietVolume, with volume 0.5 from 1.5 to 2 s.
    function NarrowedText(QuietVolume: TNeuralFloat): string;
    const
      csSampleRate = 16000;
    var
      Samples: TNNetVolume;
      SamplePos: integer;
      StartSeconds, EndSeconds: double;
    begin
      Samples := TNNetVolume.Create(3 * csSampleRate, 1, 1);
      try
        Samples.Fill(QuietVolume);
        for SamplePos := 3 * csSampleRate div 2 to 2 * csSampleRate - 1 do
          Samples.FData[SamplePos] := 0.5;
        StartSeconds := 0.5;
        EndSeconds := 2.5;
        NarrowToSound(Samples, csSampleRate, StartSeconds, EndSeconds);
        Result := Format('%.2f-%.2f ', [StartSeconds, EndSeconds]);
        // A word outside the loud half second, up to the end of the sound.
        StartSeconds := 2.5;
        EndSeconds := 3;
        NarrowToSound(Samples, csSampleRate, StartSeconds, EndSeconds);
        Result := Result + Format('%.2f-%.2f', [StartSeconds, EndSeconds]);
      finally
        Samples.Free;
      end;
    end;

  const
    csNi = #$E4#$BD#$A0;           // one Chinese character
    csFullStop = #$E3#$80#$82;     // the ideographic full stop
  var
    Text: string;
    WordPos: integer;
  begin
    Text := NarrowedText(0) + '|' + NarrowedText(0.02) + '|' + NarrowedText(0.2);
    Check(Text = '1.45-2.05 2.50-3.00|1.45-2.05 2.50-3.00|0.50-2.50 2.50-3.00',
      'subtitles: a word leaves the quiet around it and keeps its times in' +
      ' even sound: ' + Text);
    AddWord(' Hello', 0, 0.5);
    AddWord(' there.', 0.5, 1);
    AddWord(' Version', 1, 1.5);
    AddWord(' 3.5', 1.5, 2);
    AddWord(' then', 2.79, 3);
    AddWord(' stop', 3.8, 4);
    Text := CuesText();
    Check(Text = '0.000-1.000 Hello there.|1.000-3.000 Version 3.5 then|' +
      '3.800-4.000 stop', 'subtitles: a cue ends at a sentence end and at a' +
      ' pause of 0.8 s, not at 0.79 s nor inside a number: ' + Text);
    for WordPos := 0 to 8 do AddWord(' word', WordPos, WordPos + 1);
    Text := CuesText();
    AddWord('long', 1, 20);
    AddWord(' next', 20, 20);
    AddWord(' last', 20, 20.1);
    AddWord('!', 19, 19);
    AddWord(' ', 20.1, 20.1);
    AddWord('So', 20.1, 20.1);
    Text := Text + '|' + CuesText();
    Check(Text = '0.000-7.000 word word word word word word word|7.000-9.000' +
      ' word word|1.000-8.000 long|20.000-20.100 next last!|20.100-20.101 So',
      'subtitles: a cue lasts at most 7 s and at least 1 ms, and cues do not' +
      ' overlap: ' + Text);
    for WordPos := 0 to 18 do AddWord(' ninechars', WordPos / 10, WordPos / 10 + 0.1);
    Text := CuesText();
    Check(Text = '0.000-0.800 ninechars ninechars ninechars ninechars/' +
      'ninechars ninechars ninechars ninechars|0.800-1.600 ninechars ninechars' +
      ' ninechars ninechars/ninechars ninechars ninechars ninechars|' +
      '1.600-1.900 ninechars ninechars ninechars', 'subtitles: two lines of at' +
      ' most 42 characters, broken at spaces: ' + Text);
    AddWord(DupeString(csNi, 100), 0, 10);
    Text := CuesText();
    Words := ShareTimeOverText(csNi + csNi + csFullStop + csNi + ' ok', 7, true);
    Text := Text + '|' + IntToStr(Length(Words)) + '|' + CuesText();
    Words := ShareTimeOverText('one  three', 10, false);
    Text := Text + '|' + CuesText();
    Check(Text = '0.000-4.200 ' + DupeString(csNi, 42) + '|4.200-10.000 ' +
      DupeString(csNi, 42) + '/' + DupeString(csNi, 16) + '|6|0.000-3.000 ' +
      csNi + csNi + csFullStop + '|3.000-7.000 ' + csNi + ' ok|0.000-3.000 one|' +
      '4.000-10.000 three', 'subtitles: unspaced text is cut by characters,' +
      ' time is shared by character count, and an ideographic full stop ends' +
      ' a cue: ' + Text);
    AddWord(' a<b & --> c', 3661.0014, 3662.5);
    AddWord(' caf'#$C3#$A9, 3664, 3665.25);
    Text := SrtText(GroupSubtitleCues(Words));
    Check(Text = '1'#10'01:01:01,001 --> 01:01:02,500'#10'a<b & '#$E2#$86#$92 +
      ' c'#10#10'2'#10'01:01:04,000 --> 01:01:05,250'#10'caf'#$C3#$A9#10#10,
      'subtitles: the SRT text of times over an hour: ' + Text);
    Text := VttText(GroupSubtitleCues(Words));
    Check(Text = 'WEBVTT'#10#10'01:01:01.001 --> 01:01:02.500'#10'a&lt;b &amp;' +
      ' --&gt; c'#10#10'01:01:04.000 --> 01:01:05.250'#10'caf'#$C3#$A9#10#10,
      'subtitles: the VTT text escapes & < >: ' + Text);
  end;

  // POST /api/uploads/audio, CheckUploadedWav on hostile files and POST
  // /api/transcribe with the pico Whisper of tests/fixtures (random weights).
  procedure TranscribeChecks(const ClientDir: string);
  var
    Catalogue: TWebUICheckpointCatalogue;
    Server: TGenerateTestServer;
    Uploads: TWebUIUploadStore;
    Info, Output, Settings: TJSONObject;
    FixtureDir, TempRoot, OldCacheDir, Body, ErrorText, UploadId, ImageId,
      Phases, Base, Bytes, Headers, OutputDir: string;
    JobId, PartIndex, PartCount: integer;
    IsInState: boolean;
    WavInfo: TWebUIWavInfo;
    StartTick: QWord;

    // Text with the 4 bytes at Pos (0-based) replaced by Value.
    function Poke32(const Text: string; Pos: integer; Value: longword): string;
    begin
      Result := Text;
      UniqueString(Result);
      Move(Value, Result[Pos + 1], 4);
    end;

    function Poke16(const Text: string; Pos: integer; Value: word): string;
    begin
      Result := Text;
      UniqueString(Result);
      Move(Value, Result[Pos + 1], 2);
    end;

    // Count empty "LIST" chunks.
    function EmptyChunks(Count: integer): string;
    var
      ChunkPos: integer;
    begin
      Result := '';
      for ChunkPos := 1 to Count do Result := Result + 'LIST' + LE32(0);
    end;

    // RIFF and WAVE around Chunks, with a right RIFF size.
    function RiffAround(const Chunks: string): string;
    begin
      Result := 'RIFF' + LE32(4 + Length(Chunks)) + 'WAVE' + Chunks;
    end;

    // The error.code CheckUploadedWav gives Text, or 'ok'.
    function WavCode(const Text: string; MaxSeconds: integer): string;
    begin
      Result := 'ok';
      ErrorText := '';
      try
        WavInfo := CheckUploadedWav(PByte(PChar(Text)), Length(Text), MaxSeconds);
      except
        on E: EWebUIUploadRefused do
        begin
          Result := E.Code;
          ErrorText := E.Message;
        end;
      end;
    end;

    // POST /api/uploads/audio of FileBytes; "<status> <upload id or error.code>".
    function PostAudio(const FileBytes, ContentType: string): string;
    var
      Code: integer;
      Reply: TJSONObject;
    begin
      Reply := ParseJSONObject(HttpCallWithHeaders('POST', Server.BaseURL +
        csWebUIAudioUploadsPath, FileBytes, ['Content-Type: ' + ContentType],
        Code, Headers));
      Result := IntToStr(Code) + ' ';
      FreeAndNil(Info);
      if (Reply <> nil) and (Reply.Find('upload') is TJSONObject) then
      begin
        Info := TJSONObject(Reply.Objects['upload'].Clone);
        Result := Result + Info.Get('id', '');
      end
      else if (Reply <> nil) and (Reply.Find('error') is TJSONObject) then
        Result := Result + Reply.Objects['error'].Get('code', '');
      Reply.Free;
    end;

    function UploadIdOf(const Answer: string): string;
    begin
      Result := Copy(Answer, Pos(' ', Answer) + 1, MaxInt);
    end;

    // "recording_invalid x<count>" when every bad "recording" gets that code.
    function RecordingRefusals(): string;
    const
      csBadRecordings: array[0..11] of string = ('5', '{}',
        '{"id": "", "part": 1, "part_count": 2, "seconds": 9}',
        '{"id": "a/b", "part": 1, "part_count": 2, "seconds": 9}',
        '{"id": 7, "part": 1, "part_count": 2, "seconds": 9}',
        '{"id": "a", "part": 0, "part_count": 2, "seconds": 9}',
        '{"id": "a", "part": 3, "part_count": 2, "seconds": 9}',
        '{"id": "a", "part": 1.5, "part_count": 2, "seconds": 9}',
        '{"id": "a", "part": 1, "part_count": 101, "seconds": 9}',
        '{"id": "a", "part": 1, "part_count": 2, "seconds": 0}',
        '{"id": "a", "part": 1, "part_count": 2}',
        '{"id": "a", "part": 1, "part_count": 2, "seconds": 1e999}');
    var
      Bad: string;
    begin
      for Bad in csBadRecordings do
      begin
        Result := Server.Refusal(csWebUITranscribePath, '{"upload": "' +
          UploadId + '", "recording": ' + Bad + '}');
        if Result <> '400 recording_invalid' then Exit(Bad + ': ' + Result);
      end;
      Result := Format('recording_invalid x%d', [Length(csBadRecordings)]);
    end;

    // Publishes a transcript of recording RecordingId with these info values.
    procedure PublishSection(const RecordingId, Language, Preview: string);
    var
      SectionId: string;
      SectionSettings, SectionInfo: TJSONObject;
    begin
      SectionId := Server.Store.AllocateId('transcript');
      WriteTextFile(Server.Store.TempFileName('transcript', SectionId, 'txt'),
        Preview);
      SectionSettings := TJSONObject.Create(['recording',
        TJSONObject.Create(['id', RecordingId])]);
      SectionInfo := TJSONObject.Create(['language', Language, 'preview',
        Preview]);
      Server.Store.Publish('transcript', SectionId, 'txt', '', '',
        SectionSettings, SectionInfo).Free;
      SectionSettings.Free;
      SectionInfo.Free;
      Sleep(2);   // created_ms orders the items
    end;

    // Submits RequestBody, waits until the job ends in State; Phases gets
    // its phases and error.
    function RunTranscribe(const RequestBody, State: string): boolean;
    begin
      JobId := Server.Submit(csWebUITranscribePath, RequestBody);
      Result := (JobId > 0) and Server.WaitJob(JobId, State, 60000);
      if State = 'done' then Result := Result and (Server.OutputOfJob() <> nil);
      Phases := '';
      if Server.JobObject <> nil then
        Phases := Server.JobObject.Arrays['phases'].AsJSON + ' ' +
          Server.JobObject.Get('error', '');
    end;

    function AudioGone(const Id: string): boolean;
    begin
      Result := not FileExists(Uploads.UploadsDir + Id + '.wav');
    end;

    procedure PutPicoWhisper(const Repo, WeightsFile: string);
    var
      Dir: string;
    begin
      Dir := ExtractFileDir(HubLocalPath(Repo, 'config.json')) + '/';
      ForceDirectories(Dir);
      CopyFixture(FixtureDir + 'tiny_whisper_config.json', Dir + 'config.json');
      CopyFixture(FixtureDir + 'tiny_wordpiece_tokenizer.json', Dir +
        'tokenizer.json');
      if WeightsFile <> '' then
        CopyFixture(FixtureDir + WeightsFile, Dir + 'model.safetensors')
      else WriteTextFile(Dir + 'model.safetensors', 'not a safetensors file');
    end;

  begin
    Info := nil;
    // The WAV check alone. Offsets: 4 RIFF size, 20 format tag, 22 channels,
    // 24 rate, 32 block align, 34 bits, 40 data size, 44 the samples.
    Base := SampleWav(16000, 1, 1600);
    ErrorText := WavCode(Base, 600);
    Check((ErrorText = 'ok') and (WavInfo.SampleRate = 16000) and
      (WavInfo.ChannelCount = 1) and (WavInfo.FrameCount = 1600),
      'audio: CheckUploadedWav takes 0.1 s of 16 kHz mono 16-bit PCM: ' +
      ErrorText);
    Body := WavCode(Copy(Base, 1, Length(Base) - 10), 600) + '|' +
      WavCode(Poke32(Copy(Base, 1, Length(Base) - 10), 4, Length(Base) - 18),
      600) + '|' +
      WavCode(Poke32(Base, 40, $FFFFFFF0), 600) + '|' +
      WavCode(Poke16(Base, 20, 3), 600) + '|' +
      WavCode(Poke16(Base, 34, 8), 600) + '|' +
      WavCode(Poke16(Base, 22, 3), 600) + '|' +
      WavCode(Poke32(Base, 24, 96000), 600) + '|' +
      WavCode(Poke16(Base, 32, 3), 600) + '|' +
      WavCode(SampleWav(16000, 1, 0), 600) + '|' +
      WavCode(RiffAround(FormatChunk(16000, 1) + 'LIST' + LE32($FFFFFFF8) +
        'data' + LE32(2) + 'ab'), 600) + '|' +
      WavCode(RiffAround('data' + LE32(2) + 'ab' + FormatChunk(16000, 1)), 600) +
      '|' + WavCode(RiffAround(FormatChunk(16000, 1)), 600) + '|' +
      WavCode('ID3'#4#0#0#0#0#0#0'mp3 data', 600) + '|' +
      WavCode('hello, this is text', 600) + '|' + WavCode('', 600);
    Check(Body = 'audio_damaged|audio_damaged|audio_damaged|' +
      'audio_format_not_accepted|audio_format_not_accepted|' +
      'audio_format_not_accepted|audio_format_not_accepted|audio_damaged|' +
      'audio_empty|audio_damaged|audio_damaged|audio_damaged|' +
      'audio_format_not_accepted|not_audio|not_audio',
      'audio: CheckUploadedWav refuses a cut file (RIFF size, then data size),' +
      ' a data size past the end, float, 8-bit, 3 channels, 96 kHz, a wrong' +
      ' block align, no samples, a chunk size past the end, data before fmt,' +
      ' no data, MP3, text, nothing: ' + Body);
    Body := WavCode(Poke32(Base, 24, $80003E80), 600) + '|' +
      WavCode(RiffAround(FormatChunk(16000, 1) + FormatChunk(16000, 1) +
        'data' + LE32(3200) + StringOfChar('a', 3200)), 600) + '|' +
      WavCode(RiffAround(FormatChunk(16000, 1) + 'data' + LE32(3200) +
        StringOfChar('a', 3200) + 'data' + LE32(2) + 'ab'), 600) + '|' +
      WavCode(Poke32(Base, 28, 16000), 600) + '|' +
      WavCode(RiffAround(FormatChunk(16000, 1) + 'data' + LE32(3200) +
        StringOfChar('a', 3200) + EmptyChunks(15)), 600) + '|' +
      WavCode(RiffAround(FormatChunk(16000, 1) + 'data' + LE32(3200) +
        StringOfChar('a', 3200) + EmptyChunks(14)), 600) + '|' +
      WavCode(SampleWav(48000, 1, 4799), 600) + '|' +
      WavCode(SampleWav(48000, 1, 1), 600);
    Check(Body = 'audio_format_not_accepted|audio_damaged|audio_damaged|' +
      'audio_damaged|audio_damaged|ok|audio_empty|audio_empty',
      'audio: CheckUploadedWav refuses a rate field of 2^31 and more, two' +
      ' "fmt ", two "data", a wrong byte rate, 17 chunks (16 pass), and less' +
      ' than a tenth of a second (1 frame at 48 kHz): ' + Body);
    Check((WavCode('ID3'#4#0#0#0#0#0#0'mp3 data', 600) =
      'audio_format_not_accepted') and (Pos('MP3 sound files cannot be read' +
      ' by this program. Send the sound as a WAV file of 16-bit PCM, mono or' +
      ' stereo, 8,000 to 48,000 samples per second.', ErrorText) = 1) and
      (WavCode(SampleWav(8000, 1, 16000), 1) = 'audio_too_long') and
      (ErrorText = 'This recording is 2 seconds long; this program takes at' +
      ' most 1 second. Choose a shorter recording, or cut this one first.') and
      (SpokenDuration(600) = '10 minutes') and
      (SpokenDuration(61) = '1 minute 1 second'),
      'audio: the format and length refusals name the format, the length and' +
      ' the limit: ' + ErrorText);

    FixtureDir := ExpandFileName(IncludeTrailingPathDelimiter(ClientDir) +
      '../../tests/fixtures') + '/';
    if not (FileExists(FixtureDir + 'tiny_whisper.safetensors') and
      FileExists(FixtureDir + 'tiny_wordpiece_tokenizer.json')) then
    begin
      Check(false, 'transcribe: the pico Whisper fixture and a WordPiece' +
        ' tokenizer are in ' + FixtureDir);
      exit;
    end;
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-transcribe-%d', [GetProcessID()]);
    OldCacheDir := HubGetCacheDir;
    UseTestCacheDir(TempRoot);
    PutPicoWhisper('test/pico-whisper', 'tiny_whisper.safetensors');
    PutPicoWhisper('test/broken-whisper', '');
    WriteTextFile(HubLocalPath('test/gen-music', 'config.json'), '{}');
    Catalogue := TWebUICheckpointCatalogue.Create;
    Uploads := TWebUIUploadStore.Create(TempRoot + '/data/' + csWebUIUploadsFolder);
    Server := nil;
    try
      Catalogue.LoadFromJSONText('{"version": 1, "checkpoints": [' +
        '{"id": "gen-chat", "name": "Gen Chat", "task": "chat", "family":' +
        ' "chat-engine", "description": "d", "recommended": true, "size_bytes":' +
        ' 3, "sources": [{"repo": "test/gen-music", "files": ["config.json"]}]},' +
        '{"id": "gen-speech", "name": "Gen Speech", "task": "speech", "family":' +
        ' "kokoro", "description": "d", "recommended": true, "size_bytes": 3,' +
        ' "sources": [{"repo": "test/gen-music", "files": ["config.json"]}],' +
        ' "voices": {"default": "af_heart", "ids": ["af_heart"]}},' +
        '{"id": "gen-music", "name": "Gen Music", "task": "music", "family":' +
        ' "musicgen", "description": "d", "recommended": true, "size_bytes": 3,' +
        ' "sources": [{"repo": "test/gen-music", "files": ["config.json"]}]},' +
        '{"id": "gen-image", "name": "Gen Image", "task": "image", "family":' +
        ' "stable-diffusion", "description": "d", "recommended": true,' +
        ' "size_bytes": 3, "sources": [{"repo": "test/gen-music", "files":' +
        ' ["config.json"]}]},' +
        '{"id": "pico-whisper", "name": "Pico Whisper", "task": "transcribe",' +
        ' "family": "whisper", "description": "d", "recommended": true,' +
        ' "size_bytes": 3, "sources": [{"repo": "test/pico-whisper", "files":' +
        ' ["config.json", "tokenizer.json", "model.safetensors"]}]},' +
        '{"id": "broken-whisper", "name": "Broken Whisper", "task":' +
        ' "transcribe", "family": "whisper", "description": "d", "size_bytes":' +
        ' 3, "sources": [{"repo": "test/broken-whisper", "files": ["config.json",' +
        ' "tokenizer.json", "model.safetensors"]}]},' +
        '{"id": "missing-whisper", "name": "Missing Whisper", "task":' +
        ' "transcribe", "family": "whisper", "description": "d", "size_bytes":' +
        ' 3, "sources": [{"repo": "test/missing-whisper", "files":' +
        ' ["model.safetensors"]}]}]}', 'transcribe-test.json');
      Uploads.RemoveAllFiles();
      Server := TGenerateTestServer.Create(ClientDir, TempRoot + '/data', Catalogue);
      Server.Handler.AddFeature(TWebUIUploadsFeature.Create(Uploads));
      Server.Handler.AddFeature(TWebUITranscribeFeature.Create(Catalogue,
        Server.Store, Uploads));
      OutputDir := Server.Store.KindDir('transcript');
      Server.Start('transcript');
      Check(Server.Code = 200, 'transcribe: GET /api/outputs/transcript answers');
      Body := Server.Call('GET', '/api/checkpoints/pico-whisper', '');
      Check((Pos('"limits" : { "seconds_max" : 600, "upload_bytes_max" :' +
        ' 33554432, "sample_rate_min" : 8000, "sample_rate_max" : 48000,' +
        ' "channels_max" : 2, "can_translate" : false, "languages" :' +
        ' [{ "code" : "en", "name" : "English" }, { "code" : "zh"', Body) > 0) and
        (Pos('{ "code" : "su", "name" : "Sundanese" }]', Body) > 0),
        'transcribe: GET /api/checkpoints/<id> gives the limits and the 99' +
        ' languages; an English-only model cannot translate: ' +
        Copy(Body, Pos('"limits"', Body), 300));
      Check(CanWhisperEntryTranslate(Catalogue.FindById('missing-whisper')),
        'transcribe: a model without a readable config.json counts as able to' +
        ' translate');
      Check(IsWhisperTextUnspaced('ja', false) and
        not IsWhisperTextUnspaced('ja', true) and
        not IsWhisperTextUnspaced('pt', false), 'transcribe: subtitles split' +
        ' Japanese into characters, not its English translation');

      UploadId := PostAudio(SampleWav(22050, 2, 22050), 'audio/wav');
      Check((Copy(UploadId, 1, 4) = '200 ') and (Info <> nil) and
        (Info.Get('format', '') = 'wav') and
        (Info.Get('sample_rate', 0) = 22050) and (Info.Get('channels', 0) = 2) and
        (Abs(Info.Get('duration_seconds', 0.0) - 1) < 1e-9) and
        (Info.Get('bytes', 0) = 44 + 22050 * 4) and
        FileExists(Uploads.UploadsDir + UploadIdOf(UploadId) + '.wav'),
        'audio: POST /api/uploads/audio takes 1 s of 22.05 kHz stereo and' +
        ' answers its id, format, rate, channels, length and bytes: ' + UploadId);
      UploadId := UploadIdOf(UploadId);
      Body := PostAudio('ID3'#4#0#0#0#0#0#0'mp3 data', 'audio/mpeg') + '|' +
        PostAudio(Copy(SampleWav(16000, 1, 100), 1, 100), 'audio/wav') + '|' +
        IntToStr(RawStatusCode(RawHttpExchange(Server.Handler.Options.Port,
        'POST ' + csWebUIAudioUploadsPath + ' HTTP/1.1'#13#10'Host: 127.0.0.1:' +
        IntToStr(Server.Handler.Options.Port) + #13#10'Content-Type: audio/wav' +
        #13#10'Content-Length: 0'#13#10#13#10))) + ' ' +
        BoolToStr(Pos('"The request held no sound.', RawHttpExchange(
        Server.Handler.Options.Port, 'POST ' + csWebUIAudioUploadsPath +
        ' HTTP/1.1'#13#10'Host: 127.0.0.1:' +
        IntToStr(Server.Handler.Options.Port) + #13#10'Content-Type: audio/wav' +
        #13#10'Content-Length: 0'#13#10#13#10)) > 0, 'upload_empty', 'other') +
        '|' +
        Copy(PostAudio(SampleWav(16000, 1, 100), 'text/plain'), 1, 3) + '|' +
        Copy(PostAudio(SampleWav(16000, 1, 100), 'image/png'), 1, 3);
      Check(Body = '400 audio_format_not_accepted|400 audio_damaged|400' +
        ' upload_empty|415|415',
        'audio: the sound route refuses MP3, a cut WAV, an empty body, and' +
        ' text/ and image/ types: ' + Body);

      ImageId := Server.PostUpload(SamplePng(8, 8, false));
      ErrorText := Server.Refusal(csWebUITranscribePath, '{}') + '|' +
        Server.Refusal(csWebUITranscribePath, '{"upload": "nope"}') + '|' +
        Server.Refusal(csWebUITranscribePath, '{"upload": 5}') + '|' +
        Server.Refusal(csWebUITranscribePath, '{"upload": "' + ImageId + '"}') +
        '|' + Server.Refusal(csWebUITranscribePath, '{"upload": "' + UploadId +
        '", "language": "xx"}') + '|' +
        Server.Refusal(csWebUITranscribePath, '{"upload": "' + UploadId +
        '", "language": 7}') + '|' +
        Server.Refusal(csWebUITranscribePath, '{"upload": "' + UploadId +
        '", "task": "Translate"}') + '|' +
        Server.Refusal(csWebUITranscribePath, '{"upload": "' + UploadId +
        '", "task": 7}') + '|' +
        Server.Refusal(csWebUITranscribePath, '{"upload": "' + UploadId +
        '", "task": "translate"}') + '|' +
        Server.Refusal(csWebUITranscribePath, '{"upload": "' + UploadId +
        '", "part_start_seconds": -1}') + '|' +
        Server.Refusal(csWebUITranscribePath, '{"upload": "' + UploadId +
        '", "part_start_seconds": "5"}') + '|' +
        Server.Refusal(csWebUITranscribePath, '{"upload": "' + UploadId +
        '", "part_start_seconds": 1e999}') + '|' +
        RecordingRefusals() + '|' +
        Server.Refusal(csWebUITranscribePath, '{"upload": "' + UploadId +
        '", "name": "a\u0007b"}') + '|' +
        Server.Refusal(csWebUITranscribePath, '{"upload": "' + UploadId +
        '", "model": "gen-music"}') + '|' +
        Server.Refusal(csWebUITranscribePath, '{"upload": "' + UploadId +
        '", "model": "missing-whisper"}');
      Check(ErrorText = '400 source_missing|404 upload_unknown|400' +
        ' source_invalid|404 upload_unknown|400 language_unknown|400' +
        ' language_unknown|400 task_invalid|400 task_invalid|400' +
        ' translation_not_offered|400 part_start_invalid|400 part_start_invalid|400' +
        ' part_start_invalid|recording_invalid x12|400 name_invalid|400 wrong_model|409' +
        ' model_not_downloaded', 'transcribe: the refusals: ' + ErrorText);
      Check(not AudioGone(UploadId) and FileExists(Uploads.UploadsDir +
        ImageId + '.png'), 'transcribe: uploads a request refused before' +
        ' taking them stay, an image upload too');
      Body := Server.Call('POST', csWebUITranscribePath, '{"upload": "' +
        UploadId + '", "task": "translate"}');
      Check(Pos('Pico Whisper knows only English, so it cannot translate.' +
        ' Choose \"The spoken language\", or another model.', Body) > 0,
        'transcribe: the refusal of a translation names the model: ' + Body);

      IsInState := RunTranscribe('{"upload": "' + UploadId + '", "name":' +
        ' "clip.mp3", "language": null}', 'done');
      Output := Server.OutputOfJob();
      Body := '';
      Info.Free;
      Info := nil;
      if IsInState then
      begin
        Info := TJSONObject(Output.Objects['info'].Clone);
        Settings := Output.Objects['settings'];
        Body := Server.Call('GET', Output.Get('url', ''), '');
      end;
      Check(IsInState and (Abs(Info.Get('duration_seconds', 0.0) - 1) < 1e-6) and
        (Info.Get('part_count', 0) = 4) and
        // The pico decoder is 12 wide, its prologue 1: a part decodes at most
        // 11 tokens, and exactly 11 when it is cut.
        (Info.Get('token_count', 99) <= 4 * 11) and
        (Info.Get('cut_part_count', 99) <= 4) and
        (Info.Get('token_count', 0) >= 11 * Info.Get('cut_part_count', 99)) and
        (Info.Find('language') is TJSONNull) and
        not Info.Get('is_language_detected', true) and
        (Info.Find('elapsed_seconds') is TJSONNumber) and
        (Trim(Body) = Info.Get('preview', '?')) and
        (Pos('Content-Type: text/plain; charset=utf-8', Server.Headers) > 0) and
        (Settings.Objects['source'].AsJSON =
        '{ "kind" : "upload", "name" : "clip.mp3" }') and
        (Settings.Find('language') is TJSONNull) and
        (Settings.Get('task', '') = 'transcribe') and
        (Settings.Find('part_start_seconds') = nil) and
        (Output.Get('url', '') = '/files/transcript/' + Output.Get('id', '') +
        '.txt') and (Pos('"Reading the model"', Phases) > 0) and
        (Pos('"Running on CPU"', Phases) > 0) and
        (Pos('"Loaded Pico Whisper"', Phases) > 0) and
        (Pos('"Reading the sound"', Phases) > 0) and
        (Pos('"Saving the text"', Phases) > 0) and AudioGone(UploadId) and
        (FilesIn(OutputDir, '.tmp') = '') and
        (Pos(' · clip.mp3', Server.JobObject.Get('title', '')) > 0),
        'transcribe: 1 s of 22.05 kHz stereo (resampled to 16 kHz mono) is 4' +
        ' parts of the pico model''s 0.26 s; the text file, the record and' +
        ' the phases; the upload is gone: ' + Phases + ' ' + Body);
      ErrorText := '';
      Bytes := '';
      Base := '';
      if IsInState then
      begin
        Base := OutputDir + Output.Get('id', '');
        ErrorText := Server.Call('GET', Output.Get('srt_url', ''), '');
        IsInState := Pos('Content-Type: application/x-subrip', Server.Headers) > 0;
        Bytes := Server.Call('GET', Output.Get('vtt_url', ''), '');
        IsInState := IsInState and
          (Pos('Content-Type: text/vtt; charset=utf-8', Server.Headers) > 0);
      end;
      // The WordPiece fixture's text differs from its joined tokens, so these
      // times are each part's time shared over its text.
      Check(IsInState and (Trim(Body) <> '') and
        (Output.Get('srt_url', '') = '/files/transcript/' +
        Output.Get('id', '') + '.srt') and
        (Pos('1'#10'00:00:00,', ErrorText) = 1) and (Pos(' --> ', ErrorText) > 0) and
        (Pos('WEBVTT'#10#10'00:00:00.', Bytes) = 1) and
        FileExists(Base + '.srt') and FileExists(Base + '.vtt'),
        'transcribe: the subtitle files, their URLs and content types: ' +
        ErrorText + Bytes);
      Server.Call('DELETE', '/api/outputs/transcript/' + ExtractFileName(Base), '');
      Check((Server.Code = 200) and (Base <> '') and
        not FileExists(Base + '.txt') and not FileExists(Base + '.srt') and
        not FileExists(Base + '.vtt'),
        'transcribe: Delete removes the text and its subtitles');

      UploadId := UploadIdOf(PostAudio(SampleWav(22050, 2, 22050), 'audio/wav'));
      WebUISubtitleFailureForTest := true;
      try
        IsInState := RunTranscribe('{"upload": "' + UploadId +
          '", "task": "transcribe", "part_start_seconds": 660.5, "recording": {"id": "rec-1",' +
          ' "part": 2, "part_count": 3, "seconds": 1300.5}}', 'done');
      finally
        WebUISubtitleFailureForTest := false;
      end;
      Output := Server.OutputOfJob();
      Check(IsInState and (Output.Find('srt_url') = nil) and
        (Output.Find('vtt_url') = nil) and (Output.Find('companions') = nil) and
        (Server.Call('GET', Output.Get('url', ''), '') = Body) and
        (Pos('"The subtitles could not be made"', Phases) > 0) and
        (FilesIn(OutputDir, '.tmp') = '') and (FilesIn(OutputDir, '.srt') = ''),
        'transcribe: a subtitle failure keeps the transcript, names no' +
        ' subtitle file and leaves none: ' + Phases);
      Check(IsInState and (Abs(Output.Objects['settings'].Get(
        'part_start_seconds', 0.0) - 660.5) < 1e-9) and
        (Output.Objects['settings'].Get('task', '') = 'transcribe') and
        (Output.Objects['settings'].Objects['recording'].Get('id', '') =
        'rec-1') and
        (Output.Objects['settings'].Objects['recording'].Get('part', 0) = 2) and
        (Output.Objects['settings'].Objects['recording'].Get('part_count', 0) = 3) and
        (Abs(Output.Objects['settings'].Objects['recording'].Get('seconds', 0.0) -
        1300.5) < 1e-9),
        'transcribe: the settings hold task, part_start_seconds and recording');

      PublishSection('rec-other', 'fr', 'Bonjour');
      PublishSection('rec-2', 'de', '');
      Check(FindRecordingLanguage(Server.Store, 'rec-2') < 0,
        'transcribe: a section without speech gives no language');
      PublishSection('rec-2', 'pt', 'Bom dia');
      PublishSection('rec-2', 'es', 'Hola');
      Check(FindRecordingLanguage(Server.Store, 'rec-2') =
        FindWebUIWhisperLanguage('pt'), 'transcribe: the sections of a' +
        ' recording take the language of the earliest one with speech');

      UploadId := UploadIdOf(PostAudio(SampleWav(16000, 1, 4000), 'audio/wav'));
      IsInState := RunTranscribe('{"upload": "' + UploadId + '", "language":' +
        ' "fr"}', 'failed');
      Check(IsInState and (Pos('Pico Whisper knows only English. Choose English' +
        ' or Detect, or choose another model.', Phases) > 0) and
        (Pos('Reading the model', Phases) = 0) and AudioGone(UploadId),
        'transcribe: French on an English-only model fails with its sentence,' +
        ' the model stays loaded, the upload is gone: ' + Phases);

      UploadId := UploadIdOf(PostAudio(SampleWav(16000, 1, 4000), 'audio/wav'));
      IsInState := RunTranscribe('{"upload": "' + UploadId + '", "model":' +
        ' "broken-whisper"}', 'failed');
      Check(IsInState and (Pos('Broken Whisper could not be loaded', Phases) > 0) and
        AudioGone(UploadId) and (FilesIn(OutputDir, '.tmp') = ''),
        'transcribe: a model whose weights file is not safetensors fails the' +
        ' load with its sentence, and the upload is gone: ' + Phases);

      UploadId := UploadIdOf(PostAudio(SampleWav(16000, 1, 32000), 'audio/wav'));
      Server.Handler.Options.TestStepDelayMs := 150;
      JobId := Server.Submit(csWebUITranscribePath, '{"upload": "' + UploadId +
        '"}');
      PartIndex := 0;
      PartCount := 0;
      StartTick := GetTickCount64();
      repeat
        Sleep(20);
        Server.WaitJob(JobId, 'running', 5000);
        if Server.JobObject <> nil then
        begin
          PartIndex := Server.JobObject.Get('step', 0);
          PartCount := Server.JobObject.Get('step_count', 0);
          ErrorText := Server.JobObject.Get('detail', '');
        end;
      until (PartIndex >= 2) or (Server.JobObject = nil) or
        (Server.JobObject.Get('state', '') <> 'running') or
        (GetTickCount64() - StartTick > 20000);
      Server.Call('POST', '/api/jobs/' + IntToStr(JobId) + '/cancel', '');
      IsInState := Server.WaitJob(JobId, 'cancelled', 10000);
      Server.Handler.Options.TestStepDelayMs := 0;
      Check(IsInState and (PartCount = 8) and (Pos('Part ', ErrorText) = 1) and
        AudioGone(UploadId) and (FilesIn(OutputDir, '.tmp') = ''),
        Format('transcribe: Stop between the parts (%d of %d, "%s") ends the' +
        ' job cancelled, no temporary file, the upload gone', [PartIndex,
        PartCount, ErrorText]));
    finally
      Info.Free;
      Server.Free;
      Uploads.Free;
      Catalogue.Free;
      HubSetCacheDir(OldCacheDir);
      RemoveFolderTree(TempRoot);
    end;
  end;

  // POST /api/cutout with the pico RVM fixture: catalogue, limits, refusals,
  // records and pixels (kept net, rebuild, refiner), Enlarge, Stop, uploads;
  // with ffmpeg, POST /api/cutout/video on a 5-frame clip.
  procedure CutoutChecks(const ClientDir: string);
  const
    csPicoRevision = '0123456789abcdef0123456789abcdef01234567';
    csRvmEntry = '{"id": "%s", "name": "%s", "task": "cutout", "family":' +
      ' "rvm", "description": "d", "recommended": %s, "size_bytes": 3,' +
      ' "sources": [{"repo": "test/%s", "revision": "%s", "files":' +
      ' ["rvm_mobilenetv3.pth"]}]}';
  var
    DefaultCatalogue, Catalogue: TWebUICheckpointCatalogue;
    Server: TGenerateTestServer;
    Uploads: TWebUIUploadStore;
    Entry: TWebUICheckpointEntry;
    Served, Frame, Expected: TNNetVolume;
    FixtureFile, TempRoot, OldCacheDir, CatDir, BundledFile, Body, ErrorText,
      UploadId, NarrowId, FirstId, Phases, CutoutDir: string;
    JobId: integer;
    Output, Info: TJSONObject;
    MaxDiff: double;
    IsDone: boolean;
    Ffmpeg: TWebUIFfmpeg;
    Prober: TWebUIVideoProber;
    // The downloaded RVM MobileNetV3 of the catalogue (it may be absent).
    RealModelFile, RealModelEntry: string;

    // Submits RequestBody to Path, waits until the job ends in State; Phases
    // gets its phases, error and title.
    function RunJob(const Path, RequestBody, State: string): boolean;
    begin
      JobId := Server.Submit(Path, RequestBody);
      Result := (JobId > 0) and Server.WaitJob(JobId, State, 30000);
      if State = 'done' then Result := Result and (Server.OutputOfJob() <> nil);
      Phases := '';
      if Server.JobObject <> nil then
        Phases := Server.JobObject.Arrays['phases'].AsJSON + ' ' +
          Server.JobObject.Get('error', '') + ' ' +
          Server.JobObject.Get('title', '');
    end;

    // The served PNG at URL decoded with alpha into Served; false when not served.
    function LoadServed(const URL: string): boolean;
    begin
      Body := Server.Call('GET', URL, '');
      Result := (Server.Code = 200) and (Copy(Body, 1, 4) = #137'PNG');
      if not Result then exit;
      SaveBytes(TempRoot + '/served.png', Body);
      Result := LoadImageFromFileIntoVolume(TempRoot + '/served.png', Served,
        true);
    end;

    // Max |served - expected| of a cutout output: TRVMMatting.Step from an
    // empty state on a new net without shared outputs; 99 when unreadable.
    function ReferenceMaxDiff(Item: TJSONObject): double;
    var
      Matting: TRVMMatting;
      Config: TRVMConfig;
      Width, Height, PixelPos, ChannelPos: integer;
    begin
      Result := 99;
      if (Item = nil) or not LoadServed(Item.Get('input_url', '')) or
        (Served.Depth <> 4) then exit;
      Width := Served.SizeX;
      Height := Served.SizeY;
      Frame.ReSize(Width, Height, 3);
      for PixelPos := 0 to Width * Height - 1 do
        for ChannelPos := 0 to 2 do
          Frame.FData[PixelPos * 3 + ChannelPos] :=
            Served.FData[PixelPos * 4 + ChannelPos] / 255;
      Matting := TRVMMatting.Create(BuildRVMFromSafeTensors(FixtureFile, Width,
        Height, RVMDefaultDownsampleRatio(Width, Height), Config,
        {pTrainable=}false));
      try
        Matting.Step(Frame, Expected);
      finally
        Matting.Free;
      end;
      Expected.Mul(255);
      for PixelPos := 0 to Width * Height - 1 do
        Expected.FData[PixelPos * 4 + 3] := Expected.FData[PixelPos * 4 + 3] *
          Served.FData[PixelPos * 4 + 3] / 255;
      if not LoadServed(Item.Get('url', '')) or (Served.SizeX <> Width) or
        (Served.SizeY <> Height) or (Served.Depth <> 4) then exit;
      Result := 0;
      for PixelPos := 0 to Served.Size - 1 do
        Result := Max(Result, Abs(Served.FData[PixelPos] -
          EnsureRange(Round(Expected.FData[PixelPos]), 0, 255)));
    end;

    function UploadGone(const Id: string): boolean;
    begin
      Result := not FileExists(Uploads.UploadsDir + Id + '.png');
    end;

    // The frames of VideoFile as raw bytes of PixelFormat ('rgb24', 'rgba');
    // Decoder before the input ('libvpx-vp9' keeps a WebM's alpha) or ''.
    function DecodedFrames(const VideoFile, Demuxer, Decoder,
      PixelFormat: string): string;
    var
      Run: TWebUIFfmpegRun;
      DecoderArguments: TStringArray;
    begin
      DecoderArguments := nil;
      if Decoder <> '' then DecoderArguments := TStringArray.Create('-c:v',
        Decoder);
      Run := TWebUIFfmpegRun.Create(Ffmpeg.Path, Concat(DecoderArguments,
        FfmpegInputArguments(Demuxer, VideoFile), TStringArray.Create('-vf',
        'scale=flags=bicubic,format=' + PixelFormat, '-f', 'rawvideo', '-y',
        'file:' + TempRoot + '/frames.raw')), 60000);
      try
        Result := '';
        if Run.Execute('decode', '', ErrorText) then
          Result := FileBytes(TempRoot + '/frames.raw');
      finally
        Run.Free;
      end;
    end;

    // Video Cut Out of 5-frame clips with sound: facts, pixels, the
    // state, an odd size, refusals, the bound shared with Video Enlarge, Stop.
    procedure VideoCutoutChecks();
    const
      csWidth = 48;
      csHeight = 32;
      csFrames = 5;
    var
      ClipFile, OddClipFile, VideoDir, Stem, KeptFiles: string;
      Background: TWebUICutoutBackground;
      Composed: TNNetVolume;
      ProbedInfo: TWebUIVideoInfo;
      IsTransparent: boolean;
      StartTick, ChecksStartTick: QWord;
      BusyJobIds: array[0..1] of integer;

      // Result Stem (.mp4, .webm) against TRVMMatting of ModelFile on the
      // clip's frames, state carried; TWebUIRVMMatter in process gives the same.
      procedure CheckVideoPixels(const AClipFile, AStem, ModelFile,
        ModelName: string);
      var
        SourceBytes, ResultBytes, AlphaBytes: string;
        Matting: TRVMMatting;
        Matter: TWebUIRVMMatter;
        MatterIn, MatterOut: TNNetVolume;
        Config: TRVMConfig;
        FramePos, PixelPos, ChannelPos, PassPos, FrameBase: integer;
        // [0]: state carried; [1]: an empty state for each frame.
        ColorDiff: array[0..1] of double;
        AlphaDiff, ReferenceGap, MatterDiff: double;
        IsAlphaRead: boolean;
      begin
        // The source frames decoded as the frame loop reads them.
        SourceBytes := DecodedFrames(AClipFile, 'mov', '', 'rgb24');
        ResultBytes := DecodedFrames(AStem + '.mp4', 'mov', '', 'rgb24');
        AlphaBytes := '';
        IsAlphaRead := IsTransparent;
        if IsTransparent then
        begin
          AlphaBytes := DecodedFrames(AStem + '.webm', 'webm', 'libvpx-vp9',
            'rgba');
          if (AlphaBytes = '') and (Pos('Unknown decoder', ErrorText) > 0) then
          begin
            Skip('cutout video, ' + ModelName + ': the WebM''s alpha is RVM''s',
              'this ffmpeg encodes VP9 but has no libvpx-vp9 decoder');
            IsAlphaRead := false;
          end;
        end;
        ColorDiff[0] := 99;
        ColorDiff[1] := 99;
        AlphaDiff := 99;
        MatterDiff := 99;
        ReferenceGap := 0;
        if (Length(SourceBytes) = csWidth * csHeight * 3 * csFrames) and
          (Length(ResultBytes) = Length(SourceBytes)) and (not IsAlphaRead or
          (Length(AlphaBytes) = csWidth * csHeight * 4 * csFrames)) then
        begin
          AlphaDiff := 0;
          MatterDiff := 0;
          Matting := TRVMMatting.Create(BuildRVMFromSafeTensors(ModelFile,
            csWidth, csHeight, RVMDefaultDownsampleRatio(csWidth, csHeight),
            Config, {pTrainable=}false));
          Matter := TWebUIRVMMatter.Create(ModelFile,
            Default(TWebUIOpenCLChoice));
          MatterIn := TNNetVolume.Create(csWidth, csHeight, 3);
          MatterOut := TNNetVolume.Create;
          Served.ReSize(csWidth, csHeight, 3 * csFrames);
          try
            Matter.Build(csWidth, csHeight);
            Matter.ResetState();
            for PassPos := 0 to 1 do
            begin
              ColorDiff[PassPos] := 0;
              Matting.ResetState();
              for FramePos := 0 to csFrames - 1 do
              begin
                if PassPos = 1 then Matting.ResetState();
                FrameBase := FramePos * csWidth * csHeight;
                Frame.ReSize(csWidth, csHeight, 3);
                for PixelPos := 0 to csWidth * csHeight * 3 - 1 do
                begin
                  Frame.FData[PixelPos] := Ord(SourceBytes[FrameBase * 3 +
                    PixelPos + 1]) / 255;
                  MatterIn.FData[PixelPos] := Frame.FData[PixelPos] * 255;
                end;
                Matting.Step(Frame, Expected);
                Expected.Mul(255);
                if PassPos = 0 then
                begin
                  Matter.CutOut(MatterIn, MatterOut);
                  for PixelPos := 0 to Expected.Size - 1 do
                    MatterDiff := Max(MatterDiff, Abs(MatterOut.FData[PixelPos] -
                      Expected.FData[PixelPos]));
                end;
                ComposeOverBackground(Expected, Background, Composed);
                for PixelPos := 0 to csWidth * csHeight - 1 do
                begin
                  for ChannelPos := 0 to 2 do
                  begin
                    ColorDiff[PassPos] := ColorDiff[PassPos] + Abs(Ord(
                      ResultBytes[(FrameBase + PixelPos) * 3 + ChannelPos + 1]) -
                      Composed.FData[PixelPos * 3 + ChannelPos]);
                    // Served keeps the carried pass for the gap between passes.
                    if PassPos = 0 then
                      Served.FData[(FrameBase + PixelPos) * 3 + ChannelPos] :=
                        Composed.FData[PixelPos * 3 + ChannelPos]
                    else ReferenceGap := ReferenceGap + Abs(Served.FData[
                      (FrameBase + PixelPos) * 3 + ChannelPos] -
                      Composed.FData[PixelPos * 3 + ChannelPos]);
                  end;
                  if IsAlphaRead and (PassPos = 0) then
                    AlphaDiff := AlphaDiff + Abs(Ord(AlphaBytes[(FrameBase +
                      PixelPos) * 4 + 4]) - Expected.FData[PixelPos * 4 + 3]);
                end;
              end;
              ColorDiff[PassPos] := ColorDiff[PassPos] / (csWidth * csHeight *
                3 * csFrames);
            end;
          finally
            MatterOut.Free;
            MatterIn.Free;
            Matter.Free;
            Matting.Free;
          end;
          AlphaDiff := AlphaDiff / (csWidth * csHeight * csFrames);
          ReferenceGap := ReferenceGap / (csWidth * csHeight * 3 * csFrames);
        end;
        Check((ColorDiff[0] <= 4) and (AlphaDiff <= 4) and (MatterDiff < 0.5)
          and (ReferenceGap > 0), Format('cutout video, %s: the MP4''s frames' +
          ' are RVM''s cut-out over blue with the recurrent state carried' +
          ' (mean |diff| %.2f; %.2f against an empty state per frame), the' +
          ' WebM''s alpha is RVM''s (mean |diff| %.2f%s); in process' +
          ' TWebUIRVMMatter.CutOut frame after frame equals TRVMMatting with' +
          ' the state carried (largest |diff| %.4f), whose frames differ from' +
          ' an empty state per frame (mean |diff| %.3f)', [ModelName,
          ColorDiff[0], ColorDiff[1], AlphaDiff, BoolToStr(IsAlphaRead, '',
          ', not read'), MatterDiff, ReferenceGap]));
      end;

    begin
      ChecksStartTick := GetTickCount64();
      ClipFile := TempRoot + '/clip.mp4';
      IsDone := MakeTestClip(Ffmpeg, ClipFile, true, ErrorText);
      Check(IsDone, 'cutout video: ffmpeg makes a 5-frame test clip: ' +
        ErrorText);
      if not IsDone then exit;
      VideoDir := Server.Store.KindDir(csWebUIVideoCutoutKind);
      Background := csWebUICutoutBackgrounds[CutoutBackgroundIndex('blue')];
      Composed := TNNetVolume.Create;
      try
        // Two pixels of one colour: alpha 0, then alpha 255.
        Expected.ReSize(2, 1, 4);
        Expected.FData[0] := 200;
        Expected.FData[1] := 100;
        Expected.FData[2] := 50;
        Expected.FData[3] := 0;
        Expected.FData[4] := 200;
        Expected.FData[5] := 100;
        Expected.FData[6] := 50;
        Expected.FData[7] := 255;
        ComposeOverBackground(Expected, Background, Composed);
        Check((Composed.Depth = 3) and (Composed.FData[0] = 0) and
          (Composed.FData[1] = 71) and (Composed.FData[2] = 187) and
          (Composed.FData[3] = 200) and (Composed.FData[4] = 100) and
          (Composed.FData[5] = 50), 'cutout video: ComposeOverBackground gives' +
          ' the colour where alpha is 0 and the subject where it is 255');
        UploadId := Server.PostUpload(FileBytes(ClipFile),
          csWebUIVideoUploadsPath);
        ErrorText := Server.Refusal(csWebUIVideoCutoutPath, '{"upload": "' +
          UploadId + '", "background": "pink"}') + '|' +
          Server.Refusal(csWebUIVideoCutoutPath, '{"upload": "' + UploadId +
          '", "background": 3}') + '|' +
          Server.Refusal(csWebUIVideoCutoutPath, '{"upload": "' + UploadId +
          '", "background": "blue", "start_seconds": 9}');
        Check((ErrorText = '400 background_not_supported|400' +
          ' background_not_supported|400 start_seconds_out_of_range') and
          FileExists(Uploads.UploadsDir + UploadId + '.mp4'), 'cutout video:' +
          ' a background name not in the list, a number and a part after the' +
          ' video''s end are refused, the upload stays: ' + ErrorText);
        StartTick := GetTickCount64();
        IsDone := RunJob(csWebUIVideoCutoutPath, '{"upload": "' + UploadId +
          '", "name": "clip.mp4", "background": "blue"}', 'done');
        Output := Server.OutputOfJob();
        Info := nil;
        if IsDone then Info := Output.Objects['info'];
        IsTransparent := Ffmpeg.TransparentVideoUnavailableText = '';
        ProbedInfo := Default(TWebUIVideoInfo);
        Stem := '';
        ErrorText := '';
        if Info <> nil then
        begin
          Stem := VideoDir + Output.Get('id', '');
          try
            Prober.Probe(Stem + '.mp4', ProbedInfo);
          except
            on E: Exception do ErrorText := E.Message;
          end;
        end;
        Check(IsDone and (Info <> nil) and (Info.Get('frames', 0) = csFrames) and
          (Info.Get('width', 0) = csWidth) and (Info.Get('height', 0) =
          csHeight) and (Info.Get('frame_rate', '') = '24/1') and
          (Info.Get('sound', '') = 'copied') and (Info.Get('background', '') =
          'blue') and (Info.Get('transparent', false) = IsTransparent) and
          (ProbedInfo.Width = csWidth) and (ProbedInfo.Height = csHeight) and
          (ProbedInfo.FrameCount = csFrames) and
          (VideoFrameRateText(ProbedInfo) = '24/1') and ProbedInfo.HasAudio and
          (Output.Get('poster_url', '') <> '') and
          ((Output.Get('transparent_url', '') <> '') = IsTransparent) and
          not FileExists(Uploads.UploadsDir + UploadId + '.mp4') and
          (FilesIn(VideoDir, '.tmp') = '') and (Pos('"Cutting out the frames"',
          Phases) > 0) and (Pos('Cut out video · clip.mp4', Phases) > 0),
          Format('cutout video: a 48 x 32 clip of 5 frames with sound becomes' +
          ' an MP4 of 5 frames at 24/1, 48 x 32, its AAC sound copied (read' +
          ' back with ffprobe), a poster, a WebM when ffmpeg has libvpx-vp9 and' +
          ' libopus (%s), the upload gone; %d ms %s %s', [BoolToStr(
          IsTransparent, 'yes', 'no'), GetTickCount64() - StartTick, ErrorText,
          Phases]));
        if Info = nil then exit;
        CheckVideoPixels(ClipFile, Stem, FixtureFile, 'the pico model');
        if not FileExists(RealModelFile) then
          Skip('cutout video: with RVM MobileNetV3 the frames are RVM''s with' +
            ' the recurrent state carried', 'the model is not downloaded: ' +
            RealModelFile)
        else
        begin
          UploadId := Server.PostUpload(FileBytes(ClipFile),
            csWebUIVideoUploadsPath);
          if RunJob(csWebUIVideoCutoutPath, '{"upload": "' + UploadId +
            '", "background": "blue", "model": "real-rvm"}', 'done') then
            CheckVideoPixels(ClipFile, VideoDir + Server.OutputOfJob().Get('id',
              ''), RealModelFile, 'RVM MobileNetV3')
          else Check(false, 'cutout video: RVM MobileNetV3 cuts out the clip: ' +
            Phases);
        end;
        // An odd size loses its last column and row in both files.
        OddClipFile := TempRoot + '/odd.mp4';
        if not MakeTestClip(Ffmpeg, OddClipFile, true, ErrorText, '49x33',
          'yuv444p') then
          Check(false, 'cutout video: ffmpeg makes a 49 x 33 test clip: ' +
            ErrorText)
        else
        begin
          UploadId := Server.PostUpload(FileBytes(OddClipFile),
            csWebUIVideoUploadsPath);
          IsDone := RunJob(csWebUIVideoCutoutPath, '{"upload": "' + UploadId +
            '"}', 'done');
          Info := nil;
          ProbedInfo := Default(TWebUIVideoInfo);
          Body := '';
          if IsDone then
          begin
            Output := Server.OutputOfJob();
            Info := Output.Objects['info'];
            Stem := VideoDir + Output.Get('id', '');
            try
              Prober.Probe(Stem + '.mp4', ProbedInfo);
            except
              on E: Exception do ErrorText := E.Message;
            end;
            if IsTransparent then
              Body := DecodedFrames(Stem + '.webm', 'webm', '', 'rgb24');
          end;
          Check(IsDone and (Info <> nil) and (Info.Get('input_width', 0) = 49) and
            (Info.Get('input_height', 0) = 33) and (Info.Get('width', 0) = 48) and
            (Info.Get('height', 0) = 32) and (ProbedInfo.Width = 48) and
            (ProbedInfo.Height = 32) and (ProbedInfo.FrameCount = csFrames) and
            ProbedInfo.HasAudio and (not IsTransparent or
            (Length(Body) = 48 * 32 * 3 * csFrames)), 'cutout video: a 49 x 33' +
            ' clip gives an MP4 (and a WebM) of 48 x 32, 5 frames, sound kept: ' +
            ErrorText + ' ' + Phases);
        end;
        // The bound of 2 video jobs counts Video Enlarge and Video Cut Out
        // together: a third start is refused and its upload stays.
        Server.Handler.Options.TestStepDelayMs := 300;
        BusyJobIds[0] := Server.Submit(csWebUIVideoCutoutPath, '{"upload": "' +
          Server.PostUpload(FileBytes(ClipFile), csWebUIVideoUploadsPath) +
          '"}');
        BusyJobIds[1] := Server.Submit(csWebUIVideoUpscalePath, '{"upload": "' +
          Server.PostUpload(FileBytes(ClipFile), csWebUIVideoUploadsPath) +
          '"}');
        UploadId := Server.PostUpload(FileBytes(ClipFile),
          csWebUIVideoUploadsPath);
        ErrorText := Server.Refusal(csWebUIVideoCutoutPath, '{"upload": "' +
          UploadId + '"}');
        Server.Call('POST', '/api/jobs/' + IntToStr(BusyJobIds[0]) + '/cancel', '');
        Server.Call('POST', '/api/jobs/' + IntToStr(BusyJobIds[1]) + '/cancel', '');
        IsDone := Server.WaitJob(BusyJobIds[0], 'cancelled', 20000) and
          Server.WaitJob(BusyJobIds[1], 'cancelled', 20000);
        Server.Handler.Options.TestStepDelayMs := 0;
        Check((BusyJobIds[0] > 0) and (BusyJobIds[1] > 0) and IsDone and
          (ErrorText = '429 video_jobs_busy') and
          FileExists(Uploads.UploadsDir + UploadId + '.mp4'), 'cutout video:' +
          ' with a Cut Out video and an Enlarge video under way a third video' +
          ' start is 429 video_jobs_busy, its upload kept: ' + ErrorText);
        DeleteFile(Uploads.UploadsDir + UploadId + '.mp4');
        // Stop at frame 2 of 5 leaves nothing.
        KeptFiles := FilesIn(VideoDir, '');
        UploadId := Server.PostUpload(FileBytes(ClipFile),
          csWebUIVideoUploadsPath);
        Server.Handler.Options.TestStepDelayMs := 300;
        JobId := Server.Submit(csWebUIVideoCutoutPath, '{"upload": "' +
          UploadId + '", "background": "white"}');
        StartTick := GetTickCount64();
        repeat
          Sleep(50);
          Body := Server.Call('GET', '/api/jobs/' + IntToStr(JobId), '');
        until (Pos('Frame 2 of 5', Body) > 0) or
          (GetTickCount64() - StartTick > 20000);
        Server.Call('POST', '/api/jobs/' + IntToStr(JobId) + '/cancel', '');
        IsDone := Server.WaitJob(JobId, 'cancelled', 20000);
        Server.Handler.Options.TestStepDelayMs := 0;
        Check(IsDone and (Pos('Frame 2 of 5', Body) > 0) and
          (FilesIn(VideoDir, '') = KeptFiles) and
          not FileExists(Uploads.UploadsDir + UploadId + '.mp4'),
          'cutout video: Stop at frame 2 of 5 ends the job as cancelled, keeps' +
          ' no output, no temporary file and no upload' + Format(' (the video' +
          ' cut-out checks took %d ms)', [GetTickCount64() - ChecksStartTick]));
      finally
        Composed.Free;
      end;
    end;

  begin
    DefaultCatalogue := TWebUICheckpointCatalogue.Create;
    try
      DefaultCatalogue.LoadFromPath(WebUIDefaultCataloguePath());
      Entry := DefaultCatalogue.Recommended('cutout');
      Check((Entry <> nil) and (Entry.Id = 'rvm-mobilenetv3') and
        (Entry.Family = csWebUIRVMFamily) and (Entry.LicenceKind = 'open') and
        (Pos('GPL 3.0', Entry.Licence) > 0) and (Entry.SizeBytes = 15217721) and
        (Entry.Sources[0].RepoId = 'SJTU-TES/RobustVideoMatting') and
        (Length(Entry.Sources[0].Revision) = 40) and
        (Entry.Sources[0].FileNames[0] = 'rvm_mobilenetv3.pth'),
        'cutout: webui/catalogue recommends RVM MobileNetV3 (family rvm, GPL' +
        ' 3.0 licence line, one .pth at a pinned revision)');
      RealModelFile := '';
      if Entry <> nil then
        RealModelFile := HubLocalPath(Entry.Sources[0].RepoId,
          Entry.Sources[0].FileNames[0], Entry.Sources[0].Revision);
    finally
      DefaultCatalogue.Free;
    end;
    Body := CatalogueError(TestCatalogueText(', ' + Format(csRvmEntry, ['r',
      'R', 'true', 'r', 'main']), '', ''));
    ErrorText := CatalogueError(TestCatalogueText(', ' + Format(csRvmEntry,
      ['r', 'R', 'true', 'r', Copy(csPicoRevision, 1, 39) + 'g']), '', ''));
    Check((Pos('family "rvm" needs "revision": the 40-character commit id',
      Body) > 0) and (Pos('needs "revision"', ErrorText) > 0) and
      (CatalogueError(TestCatalogueText(', ' + Format(csRvmEntry, ['r', 'R',
      'true', 'r', csPicoRevision]), '', '')) = ''),
      'cutout: the catalogue refuses an rvm entry at "main" and at a revision' +
      ' that is not 40 hex digits, and takes a full commit id: ' + Body);
    FixtureFile := ExpandFileName(IncludeTrailingPathDelimiter(ClientDir) +
      '../../tests/fixtures/tiny_rvm_mobilenetv3.pth');
    BundledFile := IncludeTrailingPathDelimiter(WebUIDefaultCataloguePath()) +
      'upscale' + DirectorySeparator + csCAISuperResolutionFileName;
    if not (FileExists(FixtureFile) and FileExists(BundledFile)) then
    begin
      Check(false, 'cutout: the pico RVM fixture ' + FixtureFile + ' and ' +
        BundledFile + ' exist');
      exit;
    end;
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-cutout-%d', [GetProcessID()]);
    OldCacheDir := HubGetCacheDir;
    UseTestCacheDir(TempRoot);
    ForceDirectories(ExtractFileDir(HubLocalPath('test/pico-rvm',
      'rvm_mobilenetv3.pth', csPicoRevision)));
    CopyFixture(FixtureFile, HubLocalPath('test/pico-rvm', 'rvm_mobilenetv3.pth',
      csPicoRevision));
    SaveBytes(HubLocalPath('test/broken-rvm', 'rvm_mobilenetv3.pth',
      csPicoRevision), 'not a checkpoint');
    RealModelEntry := '';
    if FileExists(RealModelFile) then
    begin
      ForceDirectories(ExtractFileDir(HubLocalPath('test/real-rvm',
        'rvm_mobilenetv3.pth', csPicoRevision)));
      CopyFixture(RealModelFile, HubLocalPath('test/real-rvm',
        'rvm_mobilenetv3.pth', csPicoRevision));
      RealModelEntry := ', ' + Format(csRvmEntry, ['real-rvm', 'Real RVM',
        'false', 'real-rvm', csPicoRevision]);
    end;
    WriteTextFile(HubLocalPath('test/gen-music', 'config.json'), '{}');
    CatDir := TempRoot + '/catalogue/';
    ForceDirectories(CatDir);
    CopyFixture(BundledFile, CatDir + csCAISuperResolutionFileName);
    WriteTextFile(CatDir + 'cutout-test.json', Format('{"version": 1,' +
      ' "checkpoints": [' +
      '{"id": "gen-chat", "name": "Gen Chat", "task": "chat", "family":' +
      ' "chat-engine", "description": "d", "recommended": true, "size_bytes":' +
      ' 3, "sources": [{"repo": "test/gen-music", "files": ["config.json"]}]},' +
      '{"id": "gen-speech", "name": "Gen Speech", "task": "speech", "family":' +
      ' "kokoro", "description": "d", "recommended": true, "size_bytes": 3,' +
      ' "sources": [{"repo": "test/gen-music", "files": ["config.json"]}],' +
      ' "voices": {"default": "af_heart", "ids": ["af_heart"]}},' +
      '{"id": "gen-music", "name": "Gen Music", "task": "music", "family":' +
      ' "musicgen", "description": "d", "recommended": true, "size_bytes": 3,' +
      ' "sources": [{"repo": "test/gen-music", "files": ["config.json"]}]},' +
      '{"id": "gen-image", "name": "Gen Image", "task": "image", "family":' +
      ' "stable-diffusion", "description": "d", "recommended": true,' +
      ' "size_bytes": 3, "sources": [{"repo": "test/gen-music", "files":' +
      ' ["config.json"]}]},' +
      '{"id": "upscale-main", "name": "Enlarge Test", "task": "upscale",' +
      ' "family": "cai-super-resolution", "description": "d", "recommended":' +
      ' true, "size_bytes": %d, "sources": [{"bundled_file": "%s"}]}, ' +
      Format(csRvmEntry, ['pico-rvm', 'Pico RVM', 'true', 'pico-rvm',
      csPicoRevision]) + ', ' +
      Format(csRvmEntry, ['broken-rvm', 'Broken RVM', 'false', 'broken-rvm',
      csPicoRevision]) + ', ' +
      Format(csRvmEntry, ['missing-rvm', 'Missing RVM', 'false', 'missing-rvm',
      csPicoRevision]) + RealModelEntry + ']}',
      [FileByteCount(BundledFile), csCAISuperResolutionFileName]));
    Catalogue := TWebUICheckpointCatalogue.Create;
    Uploads := TWebUIUploadStore.Create(TempRoot + '/data/' + csWebUIUploadsFolder);
    Served := TNNetVolume.Create;
    Frame := TNNetVolume.Create;
    Expected := TNNetVolume.Create;
    Ffmpeg := TWebUIFfmpeg.Create('', GetEnvironmentVariable('PATH'));
    Prober := TWebUIVideoProber.Create(Ffmpeg);
    Server := nil;
    try
      Catalogue.LoadFromFile(CatDir + 'cutout-test.json');
      Uploads.RemoveAllFiles();
      Server := TGenerateTestServer.Create(ClientDir, TempRoot + '/data', Catalogue);
      Server.Handler.AddFeature(TWebUIUploadsFeature.Create(Uploads, Prober));
      Server.Handler.AddFeature(TWebUICutoutFeature.Create(Catalogue,
        Server.Store, Uploads));
      Server.Handler.AddFeature(TWebUIVideoCutoutFeature.Create(Catalogue,
        Server.Store, Uploads, Prober));
      Server.Handler.AddFeature(TWebUIUpscaleFeature.Create(Catalogue,
        Server.Store, Uploads));
      Server.Handler.AddFeature(TWebUIVideoUpscaleFeature.Create(Catalogue,
        Server.Store, Uploads, Prober));
      CutoutDir := Server.Store.KindDir('cutout');
      Server.Start('cutout');
      Check(Server.Code = 200, 'cutout: GET /api/outputs/cutout answers');
      Body := Server.Call('GET', '/api/checkpoints/pico-rvm', '');
      Check((Pos('"limits" : { "side_max" : 4096, "pixels_max" : 4194304,' +
        ' "upload_bytes_max" : 33554432, "video" : { "upload_bytes_max" :' +
        ' 536870912,', Body) > 0) and (Pos('"backgrounds" : [{ "name" :' +
        ' "green", "color" : "#00b140" }, { "name" : "blue", "color" :' +
        ' "#0047bb" }', Body) > 0),
        'cutout: GET /api/checkpoints/<id> gives the picture limits, the' +
        ' video limits and the background colours: ' +
        Copy(Body, Pos('"limits"', Body), 400));

      UploadId := Server.PostUpload(SamplePng(44, 36, true));
      NarrowId := Server.PostUpload(SamplePng(1000, 2, false));
      ErrorText := Server.Refusal(csWebUICutoutPath, '{}') + '|' +
        Server.Refusal(csWebUICutoutPath, '{"upload": "nope"}') + '|' +
        Server.Refusal(csWebUICutoutPath, '{"output": {"kind": "music",' +
        ' "id": "20200101-000000-000"}}') + '|' +
        Server.Refusal(csWebUICutoutPath, '{"output": {"kind": "cutout",' +
        ' "id": "20200101-000000-000"}}') + '|' +
        Server.Refusal(csWebUICutoutPath, '{"upload": "' + UploadId +
        '", "model": "gen-music"}') + '|' +
        Server.Refusal(csWebUICutoutPath, '{"upload": "' + UploadId +
        '", "model": "missing-rvm"}') + '|' +
        Server.Refusal(csWebUICutoutPath, '{"upload": "' + NarrowId + '"}');
      Check((ErrorText = '400 source_missing|404 upload_unknown|400' +
        ' source_invalid|404 source_unknown|400 wrong_model|409' +
        ' model_not_downloaded|400 image_shape_not_supported') and
        not UploadGone(UploadId) and UploadGone(NarrowId),
        'cutout: the refusals; an upload refused before it is taken stays, a' +
        ' 1000 x 2 image (no pixel left at ratio 0.48) is refused and deleted: ' +
        ErrorText);

      IsDone := RunJob(csWebUICutoutPath, '{"upload": "' + UploadId +
        '", "name": "person.png"}', 'done');
      Output := Server.OutputOfJob();
      Info := nil;
      if IsDone then
      begin
        Info := Output.Objects['info'];
        FirstId := Output.Get('id', '');
      end;
      Check(IsDone and (Info.Get('width', 0) = 44) and
        (Info.Get('height', 0) = 36) and Info.Get('has_alpha', false) and
        Info.Get('input_has_alpha', false) and
        (Info.Get('variant', '') = 'mobilenetv3') and
        (Info.Get('downsample_ratio', 0.0) = 1) and
        (Info.Find('elapsed_seconds') is TJSONNumber) and
        (Output.Objects['settings'].Objects['source'].AsJSON =
        '{ "kind" : "upload", "name" : "person.png" }') and
        (Output.Get('url', '') = '/files/cutout/' + FirstId + '.png') and
        (Output.Get('input_url', '') = '/files/cutout/' + FirstId +
        '.input.png') and (Pos('"Reading the model"', Phases) > 0) and
        (Pos('"Running on CPU"', Phases) > 0) and
        (Pos('"Loaded Pico RVM"', Phases) > 0) and
        (Pos('"Reading the image"', Phases) > 0) and
        (Pos('"Preparing the model for this size"', Phases) > 0) and
        (Pos('"Saving the image"', Phases) > 0) and
        (Pos('Cut Out · person.png', Phases) > 0) and UploadGone(UploadId) and
        (FilesIn(CutoutDir, '.tmp') = ''),
        'cutout: a 44 x 36 RGBA upload gives its record, input_url, phases,' +
        ' title, and the upload is gone: ' + Phases);
      MaxDiff := 99;
      if IsDone then MaxDiff := ReferenceMaxDiff(Output);
      Check(MaxDiff <= 1, Format('cutout: the served RGBA PNG equals RVM''s' +
        ' foreground and alpha (Step on a net without shared outputs) times' +
        ' the input''s alpha, rounded (max |diff| %g)', [MaxDiff]));

      IsDone := RunJob(csWebUICutoutPath, '{"output": {"kind": "cutout",' +
        ' "id": "' + FirstId + '"}}', 'done');
      Output := Server.OutputOfJob();
      MaxDiff := 99;
      if IsDone then MaxDiff := ReferenceMaxDiff(Output);
      Check(IsDone and (Output.Objects['settings'].Objects['source'].AsJSON =
        '{ "kind" : "cutout", "id" : "' + FirstId + '" }') and
        Output.Objects['info'].Get('input_has_alpha', false) and
        (Pos('Reading the model', Phases) = 0) and
        (Pos('Preparing the model', Phases) = 0) and
        (Pos('Cut Out · cut-out image', Phases) > 0) and (MaxDiff <= 1) and
        FileExists(CutoutDir + FirstId + '.png'),
        Format('cutout: a cutout result is cut out again on the kept net of' +
        ' its size, equal to a new net from an empty state (max |diff| %g),' +
        ' its file kept: %s', [MaxDiff, Phases]));

      UploadId := Server.PostUpload(SamplePng(600, 40, false));
      IsDone := RunJob(csWebUICutoutPath, '{"upload": "' + UploadId + '"}',
        'done');
      Output := Server.OutputOfJob();
      MaxDiff := 99;
      if IsDone then MaxDiff := ReferenceMaxDiff(Output);
      Check(IsDone and (Abs(Output.Objects['info'].Get('downsample_ratio',
        0.0) - 0.8) < 1e-9) and (Pos('Reading the model', Phases) = 0) and
        (Pos('"Preparing the model for this size"', Phases) > 0) and
        (MaxDiff <= 1) and UploadGone(UploadId),
        Format('cutout: a 600 x 40 picture rebuilds the net from the open' +
        ' checkpoint (ratio 0.8, the refiner) and equals a new net (max' +
        ' |diff| %g): %s', [MaxDiff, Phases]));

      IsDone := RunJob(csWebUIUpscalePath, '{"output": {"kind": "cutout",' +
        ' "id": "' + FirstId + '"}}', 'done');
      Output := Server.OutputOfJob();
      Check(IsDone and (Output.Objects['info'].Get('width', 0) = 88) and
        Output.Objects['info'].Get('has_alpha', false) and
        (Pos('"Unloaded Pico RVM"', Phases) > 0) and
        (Pos('Enlarge · cut-out image', Phases) > 0),
        'cutout: Image Enlarge takes a cutout result (44 x 36 -> 88 x 72, alpha' +
        ' kept): ' + Phases);

      UploadId := Server.PostUpload(SamplePng(5, 3, false));
      IsDone := RunJob(csWebUICutoutPath, '{"upload": "' + UploadId + '"}',
        'done');
      Output := Server.OutputOfJob();
      Check(IsDone and (Output.Objects['info'].Get('width', 0) = 5) and
        (Output.Objects['info'].Get('height', 0) = 3) and
        not Output.Objects['info'].Get('input_has_alpha', true) and
        (Pos('"Reading the model"', Phases) > 0) and UploadGone(UploadId),
        'cutout: a 5 x 3 image is cut out, after Image Enlarge the model is' +
        ' read again: ' + Phases);

      UploadId := Server.PostUpload(SamplePng(8, 8, false));
      IsDone := RunJob(csWebUICutoutPath, '{"upload": "' + UploadId +
        '", "model": "broken-rvm"}', 'failed');
      Check(IsDone and (Pos('Broken RVM could not be loaded', Phases) > 0) and
        UploadGone(UploadId) and (FilesIn(CutoutDir, '.tmp') = ''),
        'cutout: a model file that is no checkpoint fails the load with its' +
        ' sentence, and the upload is gone: ' + Phases);

      UploadId := Server.PostUpload(SamplePng(44, 36, false));
      Server.Handler.Options.TestStepDelayMs := 300;
      JobId := Server.Submit(csWebUICutoutPath, '{"upload": "' + UploadId + '"}');
      Server.WaitJob(JobId, 'running', 5000);
      Server.Call('POST', '/api/jobs/' + IntToStr(JobId) + '/cancel', '');
      IsDone := Server.WaitJob(JobId, 'cancelled', 10000);
      Server.Handler.Options.TestStepDelayMs := 0;
      Check(IsDone and UploadGone(UploadId) and (FilesIn(CutoutDir, '.tmp') = ''),
        'cutout: Stop ends the job cancelled, no temporary file, the upload gone');
      if Prober.UnavailableText() <> '' then
        Skip('cutout video: a 5-frame clip cut out over blue, its pixels, the' +
          ' WebM, refusals and Stop', 'no ffmpeg with ffprobe, libx264 and aac' +
          ' on the PATH: ' + Prober.UnavailableText())
      else VideoCutoutChecks();
    finally
      Server.Free;
      Prober.Free;
      Ffmpeg.Free;
      Expected.Free;
      Frame.Free;
      Served.Free;
      Uploads.Free;
      Catalogue.Free;
      HubSetCacheDir(OldCacheDir);
      RemoveFolderTree(TempRoot);
    end;
  end;

  procedure DatasetChecks(const ClientDir: string);
  var
    TempRoot, DatasetsDir, Id, OtherId, Answer, Listing: string;
    ManyNames: array of string;
    Store, Restarted: TWebUIDatasetStore;
    Catalogue: TWebUICheckpointCatalogue;
    Server: TGenerateTestServer;
    Dataset, Twin: TWebUIDataset;
    Picture: TNNetVolume;
    Order, OtherOrder: TIntegerDynArray;
    Reply: TJSONObject;
    Position, CategoryPos, Removed, Unreadable, TotalBefore: integer;
    IsPermutation, IsSame, IsKept: boolean;
    Seen: array of boolean;
    Counts: array[0..3] of integer;
    OnDiskCount: integer;
    OutsideDir, LinkedDir: string;

    // "<code>|<sentence>" of a refused store call, '' when it was accepted.
    function StoreRefusal(const Name: string;
      const Categories: array of string): string;
    begin
      Result := '';
      try
        Store.CreateDataset(Name, Categories, csWebUIDatasetSourceFolder, '');
      except
        on E: EWebUIDatasetRefused do Result := E.Code + '|' + E.Message;
      end;
    end;

    procedure AddPictures(const DatasetId: string; CategoryIndex, Count: integer);
    var
      PicturePos: integer;
    begin
      for PicturePos := 1 to Count do
      begin
        Picture.Fill(PicturePos * 7 mod 256);
        Store.AddPicture(DatasetId, CategoryIndex, wdpTraining, Picture);
      end;
    end;

    procedure AddValued(const DatasetId: string; CategoryIndex: integer;
      Part: TWebUIDatasetPart; Count, Value: integer);
    var
      PicturePos: integer;
    begin
      Picture.Fill(Value);
      for PicturePos := 1 to Count do
        Store.AddPicture(DatasetId, CategoryIndex, Part, Picture);
    end;

    procedure CheckResolutions();
    var
      Training, HeldOut: TFileNameList;
      ExternalDir, PicturePath, Original, RequestText: string;
      PictureStream: TFileStream;
      Width, Height: int64;
      JobId: integer;
      Details: TJSONObject;
      Summary: TJSONArray;

      procedure ReopenLegacy(const DatasetId: string);
      var
        RecordPath: string;
        RecordData: TJSONObject;
      begin
        RecordPath := DatasetsDir + PathDelim + DatasetId + PathDelim +
          csWebUIDatasetRecordFile;
        RecordData := ParseJSONObject(FileBytes(RecordPath));
        try
          Check(RecordData.Find('resolution') is TJSONObject,
            'datasets: the ready record includes the resolution');
          RecordData.Delete('resolution');
          if RecordData.Find('external_fingerprint') <> nil then
            RecordData.Delete('external_fingerprint');
          SaveBytes(RecordPath, RecordData.AsJSON);
        finally
          RecordData.Free;
        end;
        Store.LoadAll(Unreadable);
        Check(Store.Find(DatasetId, Dataset) and Dataset.Resolution.IsKnown(),
          'datasets: restart recovers dimensions from a legacy record');
      end;

      function ListAccepted(): boolean;
      begin
        Training.Clear;
        HeldOut.Clear;
        Store.Reserve(Dataset.Id);
        try
          try
            Store.ListPictures(Dataset, Training, HeldOut);
            Result := true;
          except
            on E: EWebUIDatasetRefused do Result := false;
          end;
        finally
          Store.Unreserve(Dataset.Id);
        end;
      end;

    begin
      Training := TFileNameList.Create;
      HeldOut := TFileNameList.Create;
      try
        Dataset := Store.CreateDataset('Dimensions', ['skip', 'a', 'b'],
          csWebUIDatasetSourceFolder, '');
        Id := Dataset.Id;
        Picture.ReSize(17, 7, 3);
        Store.AddPicture(Id, 0, wdpTraining, Picture);
        Picture.ReSize(6, 4, 3);
        AddValued(Id, 1, wdpTraining, 2, 10);
        AddValued(Id, 2, wdpTraining, 1, 20);
        Picture.ReSize(4, 6, 3);
        AddValued(Id, 2, wdpHeldOut, 1, 30);
        Dataset := Store.Finish(Id, 23);
        Summary := Store.ListJSON();
        Details := DatasetJSON(Dataset, true);
        try
          Check((Summary.Objects[0].Objects['resolution'].AsJSON =
            Details.Objects['resolution'].AsJSON) and
            (Details.Objects['resolution'].Get('kind', '') = 'mixed') and
            (Details.Objects['resolution'].Find('width') is TJSONNull) and
            (Details.Objects['resolution'].Find('height') is TJSONNull) and
            (Dataset.Resolution.Landscape = 3) and (Dataset.Resolution.Portrait = 1)
            and (Dataset.Resolution.MaxWidth = 6) and (Dataset.Resolution.MinWidth = 4)
            and (Dataset.Resolution.MinHeight = 4) and (Dataset.Resolution.MaxHeight = 6),
            'datasets: summary and detail count both parts and omit the discarded class');
        finally
          Details.Free;
          Summary.Free;
        end;
        Store.LoadAll(Unreadable);
        Check(Store.Find(Id, Dataset) and ListAccepted() and
          (Dataset.Resolution.Portrait = 1) and (Dataset.Resolution.MaxWidth = 6),
          'datasets: the server reopens a mixed dataset with its recorded dimensions');
        ReopenLegacy(Id);
        Check(ListAccepted() and (Training.Count = 2) and (HeldOut.Count = 2) and
          (HeldOut.Integers[1] = 1) and (Dataset.Resolution.Portrait = 1),
          'datasets: the mixed legacy split keeps its class indices');
        PicturePath := HeldOut[1];
        ReadDatasetPictureFile(PicturePath, Picture);
        Check((Picture.SizeX = 4) and (Picture.SizeY = 6),
          'datasets: bounded decoding retains the held-out dimensions');
        Original := FileBytes(PicturePath);
        {$IFDEF UNIX}
        SaveBytes(TempRoot + '/outside.png', Original);
        DeleteFile(PicturePath);
        if fpSymlink(PChar(TempRoot + '/outside.png'), PChar(PicturePath)) = 0 then
        begin
          Check(not ListAccepted(), 'datasets: refuse a linked picture with identical bytes');
          DeleteFile(PicturePath);
        end;
        SaveBytes(PicturePath, Original);
        {$ENDIF}
        PictureStream := TFileStream.Create(PicturePath, fmOpenWrite);
        try
          PictureStream.Position := csWebUIMaxUploadBytes;
          PictureStream.WriteBuffer(Original[Length(Original) - 11], 12);
        finally
          PictureStream.Free;
        end;
        Check(not ReadPNGSize(PicturePath, Width, Height, true),
          'datasets: the PNG header check enforces the byte limit even with an intact IEND');
        SaveBytes(PicturePath, Copy(Original, 1, 24));
        Check(not ListAccepted(), 'datasets: rechecking refuses an incomplete held-out PNG');
        Store.LoadAll(Unreadable);
        Check(Store.Find(Id, Dataset) and not Dataset.Resolution.IsKnown() and
          FileExists(PicturePath), 'datasets: an incomplete legacy PNG leaves resolution unknown');
        Details := Dataset.Resolution.AsJSON();
        try
          Check((Details.Get('kind', '') = 'unknown') and
            (Details.Find('width') is TJSONNull) and (Details.Find('height') is TJSONNull) and
            (Details.Get('landscape', -1) = 0) and (Details.Get('portrait', -1) = 0),
            'datasets: an incomplete scan publishes no partial dimensions or counts');
        finally
          Details.Free;
        end;
        Store.Delete(Id);

        ExternalDir := TempRoot + PathDelim + 'reference';
        PicturePath := ExternalDir + '/a/one.png';
        Original := SamplePng(8, 8, false);
        SaveBytes(PicturePath, Original);
        SaveBytes(ExternalDir + '/a/two.jpeg', SampleJpeg(8, 8, 0));
        SaveBytes(ExternalDir + '/a-/one.PNG', Original);
        ForceDirectories(ExternalDir + '/a-/sub');
        Picture.ReSize(8, 8, 3);
        Picture.Fill(40);
        SaveImageFromVolumeIntoFile(Picture, ExternalDir + '/a-/sub/two.bmp');
        Details := TJSONObject.Create(['name', 'External', 'kind', 'image',
          'path', ExternalDir]);
        try
          RequestText := Details.AsJSON;
        finally
          Details.Free;
        end;
        Details := ParseJSONObject(Server.Call('POST', '/api/dataset-imports', RequestText));
        try
          Check((Server.Code = 200) and (Details.Objects['dataset'].Objects[
            'resolution'].Get('width', 0) = 8), 'datasets: register a uniform server folder');
          if Server.Code <> 200 then exit;
          Id := Details.Objects['dataset'].Get('id', '');
        finally
          Details.Free;
        end;
        Store.LoadAll(Unreadable);
        Check(Store.Find(Id, Dataset) and ListAccepted() and
          (Training.ClassCount = 2) and (HeldOut.ClassCount = 2) and
          (Training.Count = 2) and (HeldOut.Count = 2) and
          (Training.Integers[0] = 0) and (Training.Integers[1] = 1) and
          (HeldOut.Integers[0] = 0) and (HeldOut.Integers[1] = 1),
          'datasets: both parts of the server folder keep class order after restart');
        JobId := Server.Submit(csWebUIDatasetsPath + '/' + Id + '/transform',
          '{"name":"From server","size":"resize","width":6,"height":3}');
        if Server.WaitJob(JobId, 'done', 10000) then
        begin
          Details := Server.JobObject.Objects['result'].Objects['dataset'];
          Check((Details.Get('picture_count', 0) = 4) and not Details.Get('external', true)
            and (Details.FindPath('resolution.width').AsInteger = 6)
            and (Details.FindPath('resolution.height').AsInteger = 3)
            and (FileBytes(PicturePath) = Original),
            'transform copies the server PNG, JPEG and BMP pictures into a local dataset');
          Store.Delete(Details.Get('id', ''));
        end
        else Check(false, 'transform a server folder');
        RenameFile(PicturePath, ExternalDir + '/a/renamed.png');
        Check(not ListAccepted(), 'datasets: refuse a renamed server file at identical dimensions');
        Check(Server.Refusal(csWebUIDatasetsPath + '/' + Id + '/transform',
          '{"dry_run":true,"aspect":"center_crop"}') = '400 dataset_import_invalid',
          'transform rejects a server folder whose file names changed');
        RenameFile(ExternalDir + '/a/renamed.png', PicturePath);
        ReopenLegacy(Id);
        Check(Dataset.Resolution.IsUniform() and (Dataset.Resolution.Square = 4)
          and ListAccepted(), 'datasets: read the server reference without copying its files');
        SaveBytes(ExternalDir + '/a/empty.jpg', '');
        Check(not ListAccepted(), 'datasets: refuse an empty picture in a server class');
        Store.LoadAll(Unreadable);
        Check(Store.Find(Id, Dataset) and not Dataset.Resolution.IsKnown() and
          FileExists(ExternalDir + '/a/empty.jpg') and (FileBytes(PicturePath) = Original),
          'datasets: a failed legacy scan keeps the server reference and all originals');
        DeleteFile(ExternalDir + '/a/empty.jpg');
        Store.LoadAll(Unreadable);
        Check(Store.Find(Id, Dataset) and Dataset.Resolution.IsUniform() and ListAccepted(),
          'datasets: the next restart recovers the repaired server reference');
        SaveBytes(PicturePath, SamplePng(9, 8, false));
        Check(not ListAccepted(), 'datasets: refuse a changed server picture at the same count');
        Store.Delete(Id);
        Check(FileExists(PicturePath), 'datasets: deleting the reference leaves the original');
      finally
        HeldOut.Free;
        Training.Free;
      end;
    end;

    // True when every picture of each part's folder <nnn> has the value
    // Values[nnn], and each folder holds Counts[nnn] of them in all.
    function HasLabels(const DatasetId: string; const Values,
      PictureCounts: array of integer): boolean;
    var
      FolderPos, FilePos: integer;
      Part: TWebUIDatasetPart;
      Info: TSearchRec;
      Folder: string;
      Seen: integer;
      Loaded: TNNetVolume;
    begin
      Result := true;
      Loaded := TNNetVolume.Create;
      try
        for FolderPos := 0 to High(Values) do
        begin
          Seen := 0;
          for Part := Low(Part) to High(Part) do
          begin
            Folder := Store.PartFolder(DatasetId, Part) +
              Format('%.3d', [FolderPos]) + PathDelim;
            if FindFirst(Folder + '*.png', faAnyFile, Info) = 0 then
            try
              repeat
                Inc(Seen);
                Result := Result and LoadImageFromFileIntoVolume(Folder +
                  Info.Name, Loaded);
                for FilePos := 0 to Loaded.Size - 1 do
                  Result := Result and (Round(Loaded.Raw[FilePos]) =
                    Values[FolderPos]);
              until FindNext(Info) <> 0;
            finally
              FindClose(Info);
            end;
          end;
          Result := Result and (Seen = PictureCounts[FolderPos]);
        end;
      finally
        Loaded.Free;
      end;
    end;

    function FinishRefusal(const DatasetId: string; Seed: int64): string;
    begin
      Result := '';
      try
        Dataset := Store.Finish(DatasetId, Seed);
      except
        on E: EWebUIDatasetRefused do Result := E.Code + '|' + E.Message;
      end;
    end;

    // The sorted names below Folder, one level, joined by ','.
    function NamesIn(const Folder: string): string;
    var
      Info: TSearchRec;
      List: TStringList;
    begin
      List := TStringList.Create;
      try
        if FindFirst(IncludeTrailingPathDelimiter(Folder) + '*', faAnyFile or
          faDirectory, Info) = 0 then
        try
          repeat
            if (Info.Name <> '.') and (Info.Name <> '..') then List.Add(Info.Name);
          until FindNext(Info) <> 0;
        finally
          FindClose(Info);
        end;
        List.Sort;
        List.Delimiter := ',';
        List.StrictDelimiter := true;
        Result := List.DelimitedText;
      finally
        List.Free;
      end;
    end;

    procedure CheckPictureBytes();
    var
      Noise: TIntegerDynArray;
      SamplePos: integer;
      Stored: TNNetVolume;
      FileName: string;
    begin
      Dataset := Store.CreateDataset('Noise', ['a', 'b'], csWebUIDatasetSourceFolder, '');
      Picture.ReSize(384, 384, 3);
      Noise := ShuffledPositions(Picture.Size, 11);
      for SamplePos := 0 to Picture.Size - 1 do
        Picture.Raw[SamplePos] := Noise[SamplePos] mod 256;
      Store.AddPicture(Dataset.Id, 0, wdpTraining, Picture);
      FileName := Store.PartFolder(Dataset.Id, wdpTraining) + '000/000001.png';
      Stored := TNNetVolume.Create;
      try
        ReadDatasetPictureFile(FileName, Stored);
        Check((FileByteCount(FileName) <= MaxPictureFileBytes(Picture.SizeX, Picture.SizeY))
          and (Stored.SumDiff(Picture) = 0), 'datasets: a noisy RGB picture fits the' +
          ' reserved bytes and retains every sample');
      finally
        Stored.Free;
        Store.Delete(Dataset.Id);
      end;
    end;

    // GET /api/datasets/<id>/pictures/<class>/<part>/<position>.
    procedure CheckPictureRoute();
    var
      PictureId, ExternalId, ExternalDir, TrainingDir, ClassDir, FirstFile,
        Requested, Body, Request: string;
      Details: TJSONObject;

      // "<status>", then " <error.code>" when there is one; Body keeps the answer.
      function Answered(const Rest: string): string;
      var
        ErrorReply: TJSONObject;
      begin
        Body := Server.Call('GET', csWebUIDatasetsPath + '/' + Requested +
          '/pictures/' + Rest, '');
        Result := IntToStr(Server.Code);
        if Server.Code = 200 then exit;
        ErrorReply := ParseJSONObject(Body);
        if (ErrorReply <> nil) and (ErrorReply.Find('error') is TJSONObject) then
          Result := Trim(Result + ' ' + ErrorReply.Objects['error'].Get('code', ''));
        ErrorReply.Free;
      end;

      function IsServed(const Rest, FileName: string): boolean;
      begin
        Result := (Answered(Rest) = '200') and (Body <> '') and
          (Body = FileBytes(FileName)) and HasSecurityHeaders(Server.Headers)
          and (Pos('content-type: image/png', LowerCase(Server.Headers)) > 0);
      end;

      procedure CheckAnswers(const Rests: array of string; const Expected, Text: string);
      var
        Rest, Status: string;
      begin
        for Rest in Rests do
        begin
          Status := Answered(Rest);
          Check(Status = Expected, 'datasets: picture route, ' + Text + ': ' +
            Rest + ' answers ' + Status);
        end;
      end;

      {$IFDEF UNIX}
      // The answer while Path is a link to its own moved content.
      procedure CheckLinked(const Path, Text: string);
      var
        MovedPath: string;
      begin
        MovedPath := TempRoot + PathDelim + 'moved';
        if RenameFile(Path, MovedPath) and
          (fpSymlink(PChar(MovedPath), PChar(Path)) = 0) then
          CheckAnswers(['0/training/0'], '409 dataset_changed', 'a linked ' + Text)
        else Check(false, 'datasets: made a linked ' + Text);
        DeleteFile(Path);
        Check(RenameFile(MovedPath, Path) and IsServed('0/training/0', FirstFile),
          'datasets: picture route serves again after the linked ' + Text);
      end;
      {$ENDIF}

    begin
      Dataset := Store.CreateDataset('Shown', ['a', 'b'], csWebUIDatasetSourceFolder, '');
      PictureId := Dataset.Id;
      Requested := PictureId;
      Picture.ReSize(8, 8, 3);
      // Class a: training holds files 1 and 3, held-out holds 2 and 4.
      AddValued(PictureId, 0, wdpTraining, 1, 10);
      AddValued(PictureId, 0, wdpHeldOut, 1, 20);
      AddValued(PictureId, 0, wdpTraining, 1, 30);
      AddValued(PictureId, 0, wdpHeldOut, 1, 40);
      AddValued(PictureId, 1, wdpTraining, 2, 50);
      CheckAnswers(['0/training/0'], '409 dataset_not_ready', 'a receiving dataset');
      Store.Finish(PictureId, 1);
      TrainingDir := Store.PartFolder(PictureId, wdpTraining);
      ClassDir := TrainingDir + '000' + PathDelim;
      FirstFile := ClassDir + '000001.png';
      Check(IsServed('0/training/0', FirstFile) and
        IsServed('0/training/1', ClassDir + '000003.png') and
        IsServed('0/held-out/0', Store.PartFolder(PictureId, wdpHeldOut) +
        '000/000002.png') and IsServed('0/held-out/1',
        Store.PartFolder(PictureId, wdpHeldOut) + '000/000004.png'),
        'datasets: picture route sends the exact PNG of each part, also after' +
        ' a gap in the file numbers');
      CheckAnswers(['2/training/0', '9999/training/0', '0/training/2',
        '1/held-out/1', '0/training/999999'], '404 picture_not_found',
        'a class or position beyond the counts');
      CheckAnswers(['', '0', '0/training', '0/training/', '0/training/0/',
        '0/training/0/0', '-1/training/0', '0/training/-1', '0/training/+1',
        '0/training/$1', '0/training/1.png', '0/training/0000000', 'a/training/0',
        '99999999999/training/0', '0/Training/0', '0/other/0', '0//0',
        '../training/0', '0/../0', '0/training/..', '%2e%2e/training/0',
        '0/%2e%2e/0', '0/training/%2e%2e', '0/training/%2e%2e%2f%2e%2e%2fdataset.json',
        '0%2ftraining%2f0', '0/training%5c..%5cheld-out/0', '0/training/0%00'],
        '404', 'another address shape');
      SaveBytes(ClassDir + '000009.png', FileBytes(FirstFile));
      CheckAnswers(['0/training/0'], '409 dataset_changed', 'an added file');
      DeleteFile(ClassDir + '000009.png');
      RenameFile(ClassDir + '000003.png', ClassDir + 'x.png');
      CheckAnswers(['0/training/0', '0/training/1'], '409 dataset_changed',
        'a renamed file');
      RenameFile(ClassDir + 'x.png', ClassDir + '000003.png');
      {$IFDEF UNIX}
      CheckLinked(FirstFile, 'picture');
      CheckLinked(ExcludeTrailingPathDelimiter(ClassDir), 'class folder');
      CheckLinked(ExcludeTrailingPathDelimiter(TrainingDir), 'part folder');
      CheckLinked(DatasetsDir + PathDelim + PictureId, 'dataset folder');
      CheckLinked(DatasetsDir, 'datasets folder');
      {$ELSE}
      Skip('datasets: picture route refuses links', 'makes the links with fpSymlink');
      {$ENDIF}

      ExternalDir := TempRoot + PathDelim + 'shown-external';
      SaveBytes(ExternalDir + '/a/1.png', FileBytes(FirstFile));
      SaveBytes(ExternalDir + '/a/2.png', FileBytes(FirstFile));
      SaveBytes(ExternalDir + '/b/1.png', FileBytes(FirstFile));
      SaveBytes(ExternalDir + '/b/2.png', FileBytes(FirstFile));
      Details := TJSONObject.Create(['name', 'Shown external', 'kind', 'image',
        'path', ExternalDir]);
      Request := Details.AsJSON;
      Details.Free;
      Details := ParseJSONObject(Server.Call('POST', '/api/dataset-imports', Request));
      ExternalId := '';
      if (Details <> nil) and (Details.Find('dataset') is TJSONObject) then
        ExternalId := Details.Objects['dataset'].Get('id', '');
      Details.Free;
      Requested := ExternalId;
      CheckAnswers(['0/training/0', '7/training/0'], '409 dataset_pictures_external',
        'an external folder');
      Store.Delete(ExternalId);
      Requested := PictureId;
      Store.Delete(PictureId);
      CheckAnswers(['0/training/0'], '404 dataset_not_found', 'a deleted dataset');
    end;

    procedure CheckTransforms();
    const
      csSquare = '{"name":"Square","aspect":"make_square","padding":"gray"}';
      csResize = '{"name":"Fixed","aspect":"center_crop","size":"resize",' +
        '"width":7,"height":3,"filter":"nearest"}';
      csModel = '{"name":"Twice","size":"model_2x"}';
    var
      SourceId, Route, OldCache, Original, FirstFile, TargetId, Pending, Body: string;
      JobId, QueuedId: integer;
      Plan, Details: TJSONObject;
      Source, Target: TWebUIDataset;
      WasActive: boolean;

      function Completed(const Request: string): boolean;
      var
        JobResult: TJSONObject;
      begin
        JobId := Server.Submit(Route, Request);
        Result := (JobId > 0) and Server.WaitJob(JobId, 'done', 90000);
        if Result then
        begin
          JobResult := Server.JobObject.Objects['result'];
          TargetId := JobResult.Objects['dataset'].Get('id', '');
          Result := (TargetId <> SourceId) and Store.Find(TargetId, Target)
            and (Target.State = wdsReady) and (Target.SplitSeed = Source.SplitSeed)
            and (JobResult.Get('pictures_saved', 0) = 6)
            and (JobResult.Get('backend', '') = 'CPU')
            and (Server.JobObject.Get('kind', '') = 'dataset_transform');
        end;
        if not Result then
          Check(false, 'transform job ' + Server.Call('GET', '/api/jobs/' + IntToStr(JobId), ''));
      end;

      function SplitMatches(const Target: TWebUIDataset): boolean;
      var
        Training, HeldOut: TFileNameList;

        function Matches(Files: TFileNameList; const Classes, Values: array of integer): boolean;
        var
          PicturePos: integer;
        begin
          Result := Files.Count = Length(Classes);
          if not Result then exit;
          for PicturePos := 0 to Files.Count - 1 do
          begin
            ReadDatasetPictureFile(Files[PicturePos], Picture);
            if (Files.Integers[PicturePos] <> Classes[PicturePos]) or
              (Picture.SizeX <> 7) or (Picture.SizeY <> 3) or
              (Round(Picture.Raw[0]) <> Values[PicturePos]) then Exit(false);
          end;
        end;

      begin
        Result := false;
        if not Store.Reserve(Target.Id) then exit;
        Training := TFileNameList.Create;
        HeldOut := TFileNameList.Create;
        try
          Store.ListPictures(Target, Training, HeldOut);
          Result := (Target.Categories[0].Name = 'z') and (Target.Categories[1].Name = 'a')
            and Matches(Training, [0, 0, 1], [10, 11, 20])
            and Matches(HeldOut, [0, 1, 1], [12, 21, 22]);
        finally
          HeldOut.Free;
          Training.Free;
          Store.Unreserve(Target.Id);
        end;
      end;

      procedure StartSlowJob();
      var
        StartTick: QWord;
      begin
        Server.Handler.Options.TestStepDelayMs := 150;
        JobId := Server.Submit(Route, csResize);
        StartTick := GetTickCount64();
        repeat
          Sleep(10);
          Body := Server.Call('GET', '/api/jobs/' + IntToStr(JobId), '');
        until (Pos('Saved picture', Body) > 0) or (GetTickCount64() - StartTick > 5000);
        Pending := StringReplace(NamesIn(DatasetsDir), SourceId, '', []);
        Pending := StringReplace(Pending, ',', '', []);
        if not IsWebUITimeId(Pending) then
          raise Exception.Create('Missing unfinished transform ' + Body);
      end;

      function CleanedUp(const State: string): boolean;
      begin
        Result := Server.WaitJob(JobId, State, 10000) and (Store.Count() = 1)
          and (NamesIn(DatasetsDir) = SourceId) and Store.Find(SourceId, Source)
          and (Source.ReservationCount = 0)
          and (Server.JobObject.FindPath('result.dataset') is TJSONNull);
      end;

    begin
      OldCache := HubGetCacheDir;
      UseTestCacheDir(TempRoot);
      try
        Catalogue.LoadFromPath(WebUIDefaultCataloguePath());
        Source := Store.CreateDataset('Input', ['z', 'a'], csWebUIDatasetSourceFolder, '');
        SourceId := Source.Id;
        Route := csWebUIDatasetsPath + '/' + SourceId + '/transform';
        Check(Server.Refusal(Route, csResize) = '409 dataset_not_ready',
          'transform rejects an unfinished source');
        Picture.ReSize(6, 4, 3);
        AddValued(SourceId, 0, wdpTraining, 1, 10);
        AddValued(SourceId, 0, wdpTraining, 1, 11);
        AddValued(SourceId, 0, wdpHeldOut, 1, 12);
        Picture.ReSize(4, 8, 3);
        AddValued(SourceId, 1, wdpTraining, 1, 20);
        AddValued(SourceId, 1, wdpHeldOut, 1, 21);
        AddValued(SourceId, 1, wdpHeldOut, 1, 22);
        Source := Store.Finish(SourceId, 37);
        FirstFile := Store.PartFolder(SourceId, wdpTraining) + '000/000001.png';
        Original := FileBytes(FirstFile);
        Check((Server.Refusal(Route, '{"aspect":"make_square"}') = '400 dataset_name_invalid')
          and (Server.Refusal(Route, '{"dry_run":1}') = '400 invalid_transform')
          and (Server.Refusal(Route, '{"dry_run":true,"other":3}') = '400 unknown_field')
          and (Server.Refusal(Route, '{"name":"test","aspect":null}') = '400 invalid_transform')
          and (Server.Refusal(Route, '{"dry_run":true,"size":"model_2x","model":"missing"}')
            = '404 unknown_model'), 'transform validates fields, the new dataset name and the model');
        Plan := ParseJSONObject(Server.Call('POST', Route,
          '{"dry_run":true,"aspect":"make_square","padding":"gray"}'));
        try
          Check((Server.Code = 200) and (Plan.FindPath('plan.resolution.kind').AsString = 'mixed')
            and (Plan.FindPath('plan.resolution.square').AsInteger = 6)
            and (Plan.FindPath('plan.estimated_bytes').AsInt64 > 0)
            and (Plan.FindPath('plan.free_bytes') <> nil)
            and (Plan.FindPath('plan.min_free_bytes').AsInt64 =
              MaxPictureFileBytes(8, 8) + 16 * 1024 * 1024 + 1)
            and (Plan.FindPath('plan.stored_bytes_max').AsInt64 = csWebUIMaxDatasetBytes)
            and (Store.Count() = 1) and Store.Find(SourceId, Source) and
            (Source.ReservationCount = 0), 'transform previews six squares of two sizes without writing');
          if not Completed(csSquare) then exit;
          Check(Plan.FindPath('plan.resolution').AsJSON =
            Server.JobObject.FindPath('result.dataset.resolution').AsJSON,
            'transform produces the exact mixed resolution from the preview');
          Store.Delete(TargetId);
        finally
          Plan.Free;
        end;
        if not Completed(csResize) then exit;
        Store.LoadAll(Unreadable);
        Check(Store.Find(TargetId, Target) and (Target.Name = 'Fixed') and
          (Target.SourceKind = csWebUIDatasetSourceTransform) and (Target.SourceAddress = SourceId)
          and SplitMatches(Target) and (FileBytes(FirstFile) = Original),
          'transform preserves class order, pixels in each split and the original across restart');
        Details := ParseJSONObject(Target.SourceDetails);
        try
          Check((Details.Get('source_name', '') = 'Input') and (Details.Get('backend', '') = 'CPU')
            and (Details.FindPath('settings.filter').AsString = 'nearest'),
            'transform keeps the source name, backend and settings');
        finally
          Details.Free;
        end;
        Store.Delete(TargetId);
        if not Completed(csModel) then exit;
        Check((Target.Resolution.MinWidth = 8) and (Target.Resolution.MaxWidth = 12)
          and (Target.Resolution.MinHeight = 8) and (Target.Resolution.MaxHeight = 16)
          and (Server.JobObject.FindPath('result.dataset.source.settings.model').AsString =
            'cai-super-resolution-2x'), 'transform enlarges all six pictures with the bundled CPU model');
        Store.Delete(TargetId);

        StartSlowJob();
        QueuedId := Server.Submit(Route, csSquare);
        Server.Call('DELETE', csWebUIDatasetsPath + '/' + SourceId, '');
        Check((Server.Code = 409) and Store.Find(SourceId, Source) and
          (Source.ReservationCount = 2) and not Store.Find(Pending, Target) and
          not Store.Delete(Pending) and (Server.Refusal(csWebUIDatasetsPath + '/' +
          Pending + '/finish', '{}') = '404 dataset_not_found'),
          'transform reserves its source and keeps the unfinished target private');
        Server.JobSystem.Jobs.RequestCancel(QueuedId, WasActive);
        Check(WasActive and Server.WaitJob(QueuedId, 'cancelled', 5000) and
          Store.Find(SourceId, Source) and (Source.ReservationCount = 1),
          'cancelling a queued transform releases its reservation');
        Server.JobSystem.Jobs.RequestCancel(JobId, WasActive);
        Check(WasActive and CleanedUp('cancelled'), 'cancelling after a write removes the partial dataset');

        StartSlowJob();
        SaveBytes(FirstFile, SamplePng(5, 5, false));
        Check(CleanedUp('failed'), 'transform discards its target if a source picture changes');
        SaveBytes(FirstFile, Original);
        StartSlowJob();
        SaveBytes(Store.PartFolder(Pending, wdpTraining) + '000/999999.png', Original);
        Check(CleanedUp('failed') and (Server.JobObject.FindPath('result.error_code').AsString =
          'dataset_not_saved'), 'transform also removes a broken target after Finish fails');
      finally
        Server.Handler.Options.TestStepDelayMs := 0;
        HubSetCacheDir(OldCache);
      end;
    end;

    function FilesCount(const Folder: string): integer;
    var
      Info: TSearchRec;
    begin
      Result := 0;
      if FindFirst(IncludeTrailingPathDelimiter(Folder) + '*.png', faAnyFile,
        Info) = 0 then
      try
        repeat
          Inc(Result);
        until FindNext(Info) <> 0;
      finally
        FindClose(Info);
      end;
    end;

    function HeldOutNames(const DatasetId: string): string;
    var
      FolderPos: integer;
    begin
      Result := '';
      for FolderPos := 0 to 2 do
        Result := Result + NamesIn(Store.PartFolder(DatasetId, wdpHeldOut) +
          Format('%.3d', [FolderPos])) + ';';
    end;

    function PostPicture(const Path, Bytes, ContentType: string): string;
    var
      Headers: string;
    begin
      FreeAndNil(Reply);
      Reply := ParseJSONObject(HttpCallWithHeaders('POST', Server.BaseURL + Path,
        Bytes, ['Content-Type: ' + ContentType], Server.Code, Headers));
      Result := IntToStr(Server.Code);
      if (Reply <> nil) and (Reply.Find('error') is TJSONObject) and
        (Reply.Objects['error'].Get('code', '') <> '') then
        Result := Result + ' ' + Reply.Objects['error'].Get('code', '');
    end;

  begin
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-datasets-%d', [GetProcessID()]);
    DatasetsDir := TempRoot + PathDelim + csWebUIDatasetsFolder;
    RemoveFolderTree(TempRoot);
    Picture := TNNetVolume.Create(6, 4, 3);
    Store := TWebUIDatasetStore.Create(DatasetsDir, 4);
    Catalogue := TWebUICheckpointCatalogue.Create;
    Server := nil;
    Reply := nil;
    try
      Store.LoadAll(Unreadable);

      // The shuffle: a permutation, the same for a seed, another for another.
      Order := ShuffledPositions(50, 7);
      OtherOrder := ShuffledPositions(50, 7);
      SetLength(Seen, 50);
      IsPermutation := Length(Order) = 50;
      IsSame := true;
      for Position := 0 to High(Order) do
      begin
        IsPermutation := IsPermutation and (Order[Position] >= 0) and
          (Order[Position] < 50) and not Seen[Order[Position]];
        Seen[Order[Position]] := true;
        IsSame := IsSame and (Order[Position] = OtherOrder[Position]);
      end;
      OtherOrder := ShuffledPositions(50, 8);
      Check(IsPermutation and IsSame and (CompareByte(Order[0], OtherOrder[0],
        50 * SizeOf(integer)) <> 0), 'datasets: ShuffledPositions is a' +
        ' permutation, the same for one seed and another for the next');

      // Create refusals, each with its sentence.
      Answer := StoreRefusal('Leaves', ['healthy']);
      Check(Pos('too_few_categories|A classifier needs at least 2 classes, and' +
        ' this dataset names 1.', Answer) = 1, 'datasets: one class is' +
        ' refused: ' + Answer);
      Answer := StoreRefusal('Leaves', ['cat', ' cat ']);
      Check(Pos('category_name_repeated|The class name "cat" appears twice.',
        Answer) = 1, 'datasets: names equal after trimming are refused: ' + Answer);
      Answer := StoreRefusal('Leaves', ['ok', 'a'#10'b']);
      Check(Pos('category_name_invalid|The name of class 2 must have 1 to 100' +
        ' characters', Answer) = 1, 'datasets: a control character in a class' +
        ' name is refused: ' + Answer);
      Check((Pos('category_name_invalid|', StoreRefusal('Leaves', ['ok', '  '])) = 1)
        and (Pos('category_name_invalid|', StoreRefusal('Leaves', ['ok',
        StringOfChar('x', 101)])) = 1) and (Pos('category_name_invalid|',
        StoreRefusal('Leaves', ['ok', 'right'#$E2#$80#$AE'left'])) = 1),
        'datasets: an empty class name, one of 101 characters and one with a' +
        ' text-direction mark are refused');
      Answer := StoreRefusal(' ', ['a', 'b']);
      Check(Pos('dataset_name_invalid|The dataset name must have 1 to 80' +
        ' characters', Answer) = 1, 'datasets: an empty dataset name is' +
        ' refused: ' + Answer);
      SetLength(ManyNames, 1001);
      for Position := 0 to High(ManyNames) do
        ManyNames[Position] := 'c' + IntToStr(Position);
      Answer := StoreRefusal('Big', ManyNames);
      Check(Pos('too_many_categories|This dataset names 1,00', Answer) = 1,
        'datasets: more than 1,000 classes are refused: ' + Answer);
      Check(NamesIn(DatasetsDir) = '', 'datasets: a refused create writes' +
        ' nothing: ' + NamesIn(DatasetsDir));

      // Hostile class names are data: only server-made names reach the disk.
      Dataset := Store.CreateDataset('../../evil', ['../../evil', 'a/b\c',
        'CON', '..', '%2e%2e'], csWebUIDatasetSourceFolder, '');
      Id := Dataset.Id;
      AddPictures(Id, 0, 3);
      AddPictures(Id, 1, 2);
      AddPictures(Id, 2, 2);
      AddPictures(Id, 4, 1);
      Dataset := Store.Finish(Id, 11);
      Listing := NamesIn(DatasetsDir + PathDelim + Id) + '|' +
        NamesIn(Store.PartFolder(Id, wdpTraining)) + '|' +
        NamesIn(Store.PartFolder(Id, wdpHeldOut)) + '|' + NamesIn(TempRoot);
      Check((Listing = 'dataset.json,held-out,training|000,001,002|' +
        '000,001,002|' + csWebUIDatasetsFolder) and (Length(Dataset.Categories) = 3)
        and (Dataset.Categories[0].Name = '../../evil') and
        (Dataset.Categories[1].Name = 'a/b\c') and (Dataset.Name = '../../evil'),
        'datasets: hostile class names stay in the record only; the folders are' +
        ' 000.. and nothing is written outside the dataset: ' + Listing);
      Check((Length(Dataset.LeftOut) = 2) and (Dataset.LeftOut[0].Name = '..')
        and (Dataset.LeftOut[0].PictureCount = 0) and
        (Dataset.LeftOut[1].Name = '%2e%2e') and
        (Dataset.LeftOut[1].PictureCount = 1) and
        (Dataset.LeftOut[1].Reason = csWebUILeftOutTooFew),
        'datasets: classes with fewer than 2 pictures are left out and named');
      Store.Delete(Id);

      // The split: at least 1 held out per class, about 1 in 10, nothing lost,
      // the classes renumbered in order; the same seed holds out the same files.
      Counts[0] := 25; Counts[1] := 2; Counts[2] := 1; Counts[3] := 10;
      for Position := 0 to 1 do
      begin
        Dataset := Store.CreateDataset('Split', ['a', 'b', 'c', 'd'],
          csWebUIDatasetSourceFolder, '');
        for CategoryPos := 0 to 3 do
          AddPictures(Dataset.Id, CategoryPos, Counts[CategoryPos]);
        if Position = 0 then Id := Dataset.Id else OtherId := Dataset.Id;
      end;
      TotalBefore := 25 + 2 + 1 + 10;
      Dataset := Store.Finish(Id, 42);
      Twin := Store.Finish(OtherId, 42);
      Check((Length(Dataset.Categories) = 3) and
        (Dataset.Categories[0].Name = 'a') and
        (Dataset.Categories[0].PictureCounts[wdpHeldOut] = 3) and
        (Dataset.Categories[0].PictureCounts[wdpTraining] = 22) and
        (Dataset.Categories[1].Name = 'b') and
        (Dataset.Categories[1].PictureCounts[wdpHeldOut] = 1) and
        (Dataset.Categories[1].PictureCounts[wdpTraining] = 1) and
        (Dataset.Categories[2].Name = 'd') and
        (Dataset.Categories[2].PictureCounts[wdpHeldOut] = 1) and
        (Dataset.Categories[2].PictureCounts[wdpTraining] = 9) and
        (Length(NamesIn(Store.PartFolder(Id, wdpTraining) + '002')) > 0) and
        (Dataset.State = wdsReady) and (Dataset.SplitSeed = 42),
        'datasets: 25, 2, 1 and 10 pictures split as 22+3, 1+1, left out,' +
        ' 9+1; class d moves to folder 002');
      IsKept := true;
      OnDiskCount := 0;
      for CategoryPos := 0 to 2 do
        for Position := 0 to 1 do
        begin
          Inc(OnDiskCount, FilesCount(Store.PartFolder(Id,
            TWebUIDatasetPart(Position)) + Format('%.3d', [CategoryPos])));
          IsKept := IsKept and (FilesCount(Store.PartFolder(Id,
            TWebUIDatasetPart(Position)) + Format('%.3d', [CategoryPos])) =
            Dataset.Categories[CategoryPos].PictureCounts[TWebUIDatasetPart(Position)]);
        end;
      Check(IsKept and (OnDiskCount = TotalBefore - 1),
        'datasets: the files on disk match the counts; only the left-out' +
        ' picture is gone');
      Check((HeldOutNames(Id) = HeldOutNames(OtherId)) and
        (Twin.Categories[0].PictureCounts[wdpHeldOut] = 3),
        'datasets: the same seed holds out the same pictures: ' + HeldOutNames(Id));
      Check((Store.Find(Id, Twin)) and (Twin.State = wdsReady) and
        (Pos('dataset_not_receiving|', FinishRefusal(Id, 1)) = 1),
        'datasets: a ready dataset cannot be finished again');
      Store.Delete(OtherId);

      // Finish refuses fewer than 2 classes with 2 pictures; the dataset stays.
      Dataset := Store.CreateDataset('Few', ['x', 'y', 'z'],
        csWebUIDatasetSourceFolder, '');
      OtherId := Dataset.Id;
      AddPictures(OtherId, 0, 3);
      AddPictures(OtherId, 1, 1);
      Answer := FinishRefusal(OtherId, 5);
      Check((Answer = 'too_few_categories|Only 1 class has 2 or more pictures;' +
        ' a classifier needs at least 2 such classes. Add pictures, then finish' +
        ' the dataset again.') and Store.Find(OtherId, Twin) and
        (Twin.State = wdsReceiving) and (NamesIn(Store.PartFolder(OtherId,
        wdpHeldOut)) = ''), 'datasets: finish refuses one class with 2' +
        ' pictures and changes nothing: ' + Answer);
      AddPictures(OtherId, 1, 1);
      Check(FinishRefusal(OtherId, 5) = '', 'datasets: after one more picture' +
        ' the dataset finishes');

      // Reserved by a job: delete is refused until the job ends.
      Check(Store.Reserve(Id), 'datasets: a ready dataset can be reserved');
      Answer := '';
      try
        Store.Delete(Id);
      except
        on E: EWebUIDatasetRefused do Answer := IntToStr(E.Status) + ' ' + E.Code;
      end;
      Store.Unreserve(Id);
      Check((Answer = '409 dataset_in_use') and Store.Delete(Id) and
        not DirectoryExists(DatasetsDir + PathDelim + Id) and
        not Store.Delete(Id), 'datasets: delete is refused while reserved,' +
        ' then deletes the folder: ' + Answer);

      // Labels follow the pictures through leave-out and renumbering: each
      // class has its own pixel value; b and c have equal counts.
      Dataset := Store.CreateDataset('Labels', ['a', 'b', 'c', 'd', 'e'],
        csWebUIDatasetSourceFolder, '');
      Id := Dataset.Id;
      AddValued(Id, 0, wdpTraining, 1, 10);
      AddValued(Id, 1, wdpTraining, 4, 100);
      AddValued(Id, 2, wdpTraining, 4, 200);
      AddValued(Id, 3, wdpHeldOut, 2, 50);
      AddValued(Id, 4, wdpTraining, 3, 150);
      AddValued(Id, 4, wdpHeldOut, 1, 150);
      Dataset := Store.Finish(Id, 3);
      Check((Length(Dataset.Categories) = 3) and
        (Dataset.Categories[0].Name = 'b') and (Dataset.Categories[1].Name = 'c')
        and (Dataset.Categories[2].Name = 'e') and
        (Dataset.Categories[2].PictureCounts[wdpTraining] = 3) and
        (Dataset.Categories[2].PictureCounts[wdpHeldOut] = 1) and
        HasLabels(Id, [100, 200, 150], [4, 4, 4]) and
        (Length(Dataset.LeftOut) = 2) and
        (Dataset.LeftOut[0].Reason = csWebUILeftOutTooFew) and
        (Dataset.LeftOut[1].Name = 'd') and
        (Dataset.LeftOut[1].Reason = csWebUILeftOutNoTraining),
        'datasets: after leave-out and renumbering each folder holds only its' +
        ' class''s pictures (checked by pixel value); a class with held-out' +
        ' pictures only is left out as no_training_pictures, one with both' +
        ' parts is kept as it was');
      Store.Delete(Id);

      // A finish that fails after pictures moved: the dataset is broken and
      // can only be deleted. A file planted at held-out/000 makes removing
      // class A's folders fail after B's and C's held-out moves.
      Dataset := Store.CreateDataset('Broken', ['A', 'B', 'C'],
        csWebUIDatasetSourceFolder, '');
      Id := Dataset.Id;
      AddValued(Id, 0, wdpTraining, 1, 10);
      AddValued(Id, 1, wdpTraining, 5, 100);
      AddValued(Id, 2, wdpTraining, 5, 200);
      ForceDirectories(Store.PartFolder(Id, wdpHeldOut));
      SaveBytes(Store.PartFolder(Id, wdpHeldOut) + '000', 'planted');
      Answer := '';
      try
        Store.Finish(Id, 9);
      except
        on E: EWebUIDatasetSaveError do Answer := E.Message;
      end;
      Check((Pos('could not be arranged in', Answer) > 0) and
        (Pos('Delete it', Answer) > 0) and Store.Find(Id, Twin) and
        (Twin.State = wdsBroken) and (Length(Twin.Categories) = 3) and
        (FilesCount(Store.PartFolder(Id, wdpHeldOut) + '001') = 1),
        'datasets: a finish that fails midway leaves the dataset broken: ' +
        Answer);
      Answer := FinishRefusal(Id, 9);
      try
        AddValued(Id, 1, wdpTraining, 1, 100);
      except
        on E: EWebUIDatasetRefused do Answer := Answer + ',' + E.Code;
      end;
      Check((Pos('dataset_broken|This dataset could not be finished', Answer) = 1)
        and (Pos(',dataset_broken', Answer) > 0) and Store.Delete(Id) and
        not DirectoryExists(DatasetsDir + PathDelim + Id),
        'datasets: a broken dataset takes no finish and no picture, and is' +
        ' deleted: ' + Answer);

      // The layout check: a folder beyond the classes makes the finish fail.
      Dataset := Store.CreateDataset('Extra', ['x', 'y'],
        csWebUIDatasetSourceFolder, '');
      Id := Dataset.Id;
      AddValued(Id, 0, wdpTraining, 3, 10);
      AddValued(Id, 1, wdpTraining, 3, 20);
      ForceDirectories(Store.PartFolder(Id, wdpTraining) + '007');
      Answer := '';
      try
        Store.Finish(Id, 9);
      except
        on E: EWebUIDatasetSaveError do Answer := E.Message;
      end;
      Check((Pos('could not be arranged in', Answer) > 0) and Store.Find(Id,
        Twin) and (Twin.State = wdsBroken) and Store.Delete(Id),
        'datasets: a planted extra class folder is found before the dataset' +
        ' becomes ready: ' + Answer);

      // The count limit (4 in this store).
      Store.CreateDataset('n2', ['a', 'b'], csWebUIDatasetSourceFolder, '');
      Store.CreateDataset('n3', ['a', 'b'], csWebUIDatasetSourceFolder, '');
      Dataset := Store.CreateDataset('n4', ['a', 'b'], csWebUIDatasetSourceFolder, '');
      Answer := StoreRefusal('n5', ['a', 'b']);
      Check(Pos('too_many_datasets|This program keeps at most 4 datasets, and' +
        ' there are 4.', Answer) = 1, 'datasets: the count limit: ' + Answer);

      // Start-up: receiving datasets and folders without a record go; ready
      // ones stay; other folders are not touched.
      ForceDirectories(DatasetsDir + PathDelim + '20200101-000000-000');
      ForceDirectories(DatasetsDir + PathDelim + 'notes');
      OutsideDir := TempRoot + PathDelim + 'outside-id';
      ForceDirectories(OutsideDir);
      SaveBytes(OutsideDir + PathDelim + csWebUIDatasetRecordFile,
        '{"state": "receiving"}');
      LinkedDir := DatasetsDir + PathDelim + '20200104-000000-000';
      {$IFDEF UNIX}
      fpSymlink(PChar(OutsideDir), PChar(LinkedDir));
      {$ENDIF}
      Restarted := TWebUIDatasetStore.Create(DatasetsDir);
      try
        Removed := Restarted.LoadAll(Unreadable);
        Check((Removed = 4) and (Unreadable = 0) and (Restarted.Count() = 1) and
          Restarted.Find(OtherId, Twin) and (Twin.State = wdsReady) and
          (Twin.Categories[1].Name = 'y') and
          (Twin.Categories[1].PictureCounts[wdpHeldOut] = 1) and
          not DirectoryExists(DatasetsDir + PathDelim + Dataset.Id) and
          DirectoryExists(DatasetsDir + PathDelim + 'notes') and
          FileExists(OutsideDir + PathDelim + csWebUIDatasetRecordFile),
          Format('datasets: a restart deletes 3 receiving datasets and a' +
          ' folder without a record, keeps the ready one, and neither reads' +
          ' nor deletes through a linked dataset folder (%d removed, %d kept)',
          [Removed, Restarted.Count()]));
      finally
        Restarted.Free;
      end;

      // Idle receiving datasets go after the idle time.
      Restarted := TWebUIDatasetStore.Create(DatasetsDir, 4, 50);
      try
        Restarted.LoadAll(Unreadable);
        Dataset := Restarted.CreateDataset('idle', ['a', 'b'],
          csWebUIDatasetSourceFolder, '');
        Sleep(120);
        Restarted.RemoveIdle();
        Check(not Restarted.Find(Dataset.Id, Twin) and Restarted.Find(OtherId,
          Twin) and not DirectoryExists(DatasetsDir + PathDelim + Dataset.Id),
          'datasets: a receiving dataset idle past its time is deleted, a' +
          ' ready one stays');
      finally
        Restarted.Free;
      end;
      {$IFDEF UNIX}
      OutsideDir := TempRoot + PathDelim + 'elsewhere';
      ForceDirectories(OutsideDir + PathDelim + '20200103-000000-000');
      LinkedDir := TempRoot + PathDelim + 'linked-datasets';
      if fpSymlink(PChar(OutsideDir), PChar(LinkedDir)) = 0 then
      begin
        Restarted := TWebUIDatasetStore.Create(LinkedDir);
        try
          Removed := Restarted.LoadAll(Unreadable);
          Answer := '';
          try
            Restarted.CreateDataset('n', ['a', 'b'], csWebUIDatasetSourceFolder, '');
          except
            on E: EWebUIDatasetRefused do Answer := IntToStr(E.Status) + ' ' + E.Code;
          end;
          try
            Restarted.ListJSON().Free;
          except
            on E: EWebUIDatasetRefused do Answer := Answer + ',' + E.Code;
          end;
          Check(Restarted.IsFolderLinked and (Removed = 0) and
            (Answer = '500 datasets_folder_linked,datasets_folder_linked') and
            DirectoryExists(OutsideDir + PathDelim + '20200103-000000-000') and
            (NamesIn(OutsideDir) = '20200103-000000-000'),
            'datasets: a linked datasets folder is not used: nothing deleted' +
            ' or written through it, create and list refused: ' + Answer);
        finally
          Restarted.Free;
        end;
      end
      else Check(false, 'datasets: made a linked datasets folder');
      {$ELSE}
      Skip('datasets: a linked datasets folder is not used',
        'makes the link with fpSymlink');
      {$ENDIF}
      FreeAndNil(Store);
      RemoveFolderTree(TempRoot);

      // The routes.
      Server := TGenerateTestServer.Create(ClientDir, TempRoot, Catalogue);
      Store := TWebUIDatasetStore.Create(DatasetsDir);
      Store.LoadAll(Unreadable);
      Server.Handler.AddFeature(TWebUIDatasetsFeature.Create(Store, Catalogue));
      Server.Handler.AddFeature(TWebUIFolderImports.Create(TempRoot, Store));
      Server.Start('image');
      Reply := ParseJSONObject(Server.Call('GET', csWebUIDatasetsPath, ''));
      Check((Server.Code = 200) and (Reply <> nil) and
        (Reply.Find('datasets') is TJSONArray) and
        (Reply.Arrays['datasets'].Count = 0) and
        (Reply.Find('limits') is TJSONObject) and
        (Reply.Objects['limits'].Get('categories_max', 0) = 1000) and
        (Reply.Objects['limits'].Get('side_max', 0) = csWebUIMaxUploadSide) and
        (Reply.Objects['limits'].Get('pixels_max', 0) = csWebUIMaxUploadPixels),
        'datasets: GET /api/datasets lists none, with the limits');
      FreeAndNil(Reply);
      Check((Server.Refusal(csWebUIDatasetsPath, '{"name": "x", "categories":' +
        ' ["a", "b"], "path": "/etc"}') = '400 unknown_field') and
        (Server.Refusal(csWebUIDatasetsPath, '{"name": "x", "categories": "a"}') =
        '400 categories_invalid') and (Server.Refusal(csWebUIDatasetsPath,
        '{"name": "x", "categories": ["a", 3]}') = '400 categories_invalid') and
        (Server.Refusal(csWebUIDatasetsPath, '{"categories": ["a", "b"]}') =
        '400 dataset_name_invalid') and (Server.Refusal(csWebUIDatasetsPath,
        '{"name": "x", "categories": ["a"]}') = '400 too_few_categories'),
        'datasets: POST /api/datasets refuses an unknown field, a class list' +
        ' that is not names, no name and one class');
      Reply := ParseJSONObject(Server.Call('POST', csWebUIDatasetsPath,
        '{"name": "Leaves", "categories": ["healthy", "sick"]}'));
      Id := '';
      if (Reply <> nil) and (Reply.Find('dataset') is TJSONObject) then
        Id := Reply.Objects['dataset'].Get('id', '');
      Check((Server.Code = 200) and (Id <> '') and
        (Reply.Objects['dataset'].Get('state', '') = 'receiving') and
        (Reply.Objects['dataset'].Arrays['categories'].Count = 2),
        'datasets: POST /api/datasets makes a receiving dataset: ' + Id);
      FreeAndNil(Reply);
      Answer := PostPicture(csWebUIDatasetPicturesPath + Id + '/0?max_side=16',
        SamplePng(40, 20, false), 'application/octet-stream');
      Check((Answer = '200') and (Reply.Find('picture') is TJSONObject) and
        (Reply.Objects['picture'].Get('width', 0) = 16) and
        (Reply.Objects['picture'].Get('height', 0) = 8) and
        (Reply.Objects['picture'].Get('category_pictures', 0) = 1) and
        FileExists(Store.PartFolder(Id, wdpTraining) + '000' + PathDelim +
        '000001.png'), 'datasets: a 40 x 20 picture with max_side 16 is stored' +
        ' as 16 x 8 in training/000/000001.png: ' + Answer);
      Answer := PostPicture(csWebUIDatasetPicturesPath + Id + '/2',
        SamplePng(8, 8, false), 'application/octet-stream') + ',' +
        PostPicture(csWebUIDatasetPicturesPath + Id + '/0?max_side=8',
        SamplePng(8, 8, false), 'application/octet-stream') + ',' +
        PostPicture(csWebUIDatasetPicturesPath + Id + '/0', 'hello',
        'application/octet-stream') + ',' +
        PostPicture(csWebUIDatasetPicturesPath + Id + '/0',
        SamplePng(8, 8, false), 'application/json') + ',' +
        PostPicture(csWebUIDatasetPicturesPath + '20200101-000000-000/0',
        SamplePng(8, 8, false), 'application/octet-stream') + ',' +
        PostPicture(csWebUIDatasetPicturesPath + Id + '/..%2f0',
        SamplePng(8, 8, false), 'application/octet-stream');
      Check(Answer = '400 category_unknown,400 max_side_invalid,400' +
        ' not_an_image,415,404 dataset_not_found,404', 'datasets: picture' +
        ' refusals: unknown class, max_side, not an image, wrong type, unknown' +
        ' dataset, a class that is not a number: ' + Answer);
      Answer := PostPicture(csWebUIDatasetPicturesPath + Id + '/0',
        SamplePng(1101, 17, false), 'application/octet-stream');
      Check((Answer = '200') and (Reply.Objects['picture'].Get('width', 0) = 1101)
        and (Reply.Objects['picture'].Get('height', 0) = 17),
        'datasets: without max_side the server keeps 1101 x 17 pixels');
      PostPicture(csWebUIDatasetPicturesPath + Id + '/0', SamplePng(8, 8, false),
        'application/octet-stream');
      PostPicture(csWebUIDatasetPicturesPath + Id + '/1', SamplePng(8, 8, false),
        'application/octet-stream');
      Check(Server.Refusal(csWebUIDatasetsPath + '/' + Id + '/finish', '') =
        '400 too_few_categories', 'datasets: finish over HTTP refuses a class' +
        ' with 1 picture as the only other class');
      PostPicture(csWebUIDatasetPicturesPath + Id + '/1', SamplePng(8, 8, false),
        'application/octet-stream');
      Reply := ParseJSONObject(Server.Call('POST', csWebUIDatasetsPath + '/' +
        Id + '/finish', ''));
      Check((Server.Code = 200) and (Reply <> nil) and
        (Reply.Find('dataset') is TJSONObject) and
        (Reply.Objects['dataset'].Get('state', '') = 'ready') and
        (Reply.Objects['dataset'].Arrays['categories'].Objects[0].Get('training',
        0) = 2) and (Reply.Objects['dataset'].Arrays['categories'].Objects[0].Get(
        'held_out', 0) = 1) and (Reply.Objects['dataset'].Arrays['categories'].
        Objects[1].Get('held_out', 0) = 1), 'datasets: POST' +
        ' /api/datasets/<id>/finish splits 3 and 2 pictures into 2+1 and 1+1');
      FreeAndNil(Reply);
      Answer := PostPicture(csWebUIDatasetPicturesPath + Id + '/0',
        SamplePng(8, 8, false), 'application/octet-stream') + ',' +
        Server.Refusal(csWebUIDatasetsPath + '/' + Id + '/finish', '');
      Check(Answer = '409 dataset_not_receiving,409 dataset_not_receiving',
        'datasets: a ready dataset takes no picture and no second finish: ' +
        Answer);
      Reply := ParseJSONObject(Server.Call('GET', csWebUIDatasetsPath + '/' + Id, ''));
      Check((Server.Code = 200) and (Reply <> nil) and
        (Reply.Find('dataset') is TJSONObject) and
        (Reply.Objects['dataset'].Get('picture_count', 0) = 5) and
        (Reply.FindPath('dataset.resolution.max_width').AsInteger = 1101),
        'datasets: GET /api/datasets/<id> answers the counts and stored sizes');
      FreeAndNil(Reply);
      Store.Reserve(Id);
      Answer := Server.Call('DELETE', csWebUIDatasetsPath + '/' + Id, '');
      Answer := IntToStr(Server.Code);
      Store.Unreserve(Id);
      Reply := ParseJSONObject(Server.Call('DELETE', csWebUIDatasetsPath + '/' +
        Id, ''));
      Check((Answer = '409') and (Server.Code = 200) and (Reply <> nil) and
        Reply.Get('deleted', false) and not DirectoryExists(DatasetsDir +
        PathDelim + Id), 'datasets: DELETE is 409 while a job reserved the' +
        ' dataset, then deletes it');
      FreeAndNil(Reply);
      Reply := ParseJSONObject(Server.Call('DELETE', csWebUIDatasetsPath + '/' +
        Id, ''));
      Answer := IntToStr(Server.Code);
      Server.Call('DELETE', csWebUIDatasetsPath + '/..%2f..%2foutputs', '');
      Answer := Answer + ',' + IntToStr(Server.Code);
      Server.Call('GET', csWebUIDatasetsPath + '/' + Id + '/x', '');
      Answer := Answer + ',' + IntToStr(Server.Code);
      Server.Call('DELETE', csWebUIDatasetsPath + '/' + Id + '/x', '');
      Check((Answer = '200,404,404') and (Reply <> nil) and
        not Reply.Get('deleted', true) and (Server.Code = 404),
        'datasets: a second DELETE answers deleted false; an id of another' +
        ' shape and an extra path segment (GET, DELETE) are 404: ' + Answer);
      CheckResolutions();
      CheckPictureBytes();
      CheckPictureRoute();
      CheckTransforms();
    finally
      Reply.Free;
      Server.Free;
      Store.Free;
      Catalogue.Free;
      Picture.Free;
      RemoveFolderTree(TempRoot);
    end;
  end;

  // Folder uploads of a dataset and of a model over HTTP: the position after
  // each chunk, repeated and misplaced chunks, damaged files and both cancels.
  procedure FolderUploadChecks(const ClientDir: string);
  const
    csDatasets = '/api/dataset-imports';
    csModels = '/api/model-imports';
    csTextFiles = '[{"name":"a.txt","size":6},{"name":"b.txt","size":4}]';
    csConfig = '{"model_type":"llama"}';
    csBadConfig = '{"model_type":"other"}';
    csNestedFiles: array[0..4] of string = ('tokenizer_config.json',
      'tokenizer.json', 'generation_config.json', 'config.json',
      'model.safetensors.index.json');
  var
    TempRoot, Id, SecondId, Answer, PartialFile, FinishedFolder, ModelFolder,
      NestedText: string;
    FilePos: integer;
    Store: TWebUIDatasetStore;
    Uploads: TWebUIUploadStore;
    Catalogue: TWebUICheckpointCatalogue;
    Server: TGenerateTestServer;

    procedure StartServer();
    begin
      Catalogue := TWebUICheckpointCatalogue.Create;
      Catalogue.LoadFromJSONText(TestCatalogueText('', '', ''), 'test.json');
      Catalogue.LoadAddedModels(TempRoot + PathDelim + 'added-models.json');
      Server := TGenerateTestServer.Create(ClientDir, TempRoot, Catalogue, ['--cpu']);
      Server.Handler.AddFeature(TWebUIFolderImports.Create(TempRoot, Store));
      Server.Handler.AddFeature(TWebUIFolderImports.Create(TempRoot, nil, Catalogue));
      Server.Handler.AddFeature(TWebUIChatFeature.Create(Catalogue, Uploads));
      Server.Handler.AddFeature(TWebUIAddedModelsFeature.Create(
        Server.CheckpointFeature, ''));
      Server.Start('image');
    end;

    procedure StopServer();
    begin
      FreeAndNil(Server);
      FreeAndNil(Catalogue);
    end;

    // "<code>" and what the reply says: error code, position, item name.
    function Summary(const ReplyText: string): string;
    var
      Reply, Upload: TJSONObject;
    begin
      Result := IntToStr(Server.Code);
      Reply := ParseJSONObject(ReplyText);
      if Reply = nil then exit;
      if Reply.Find('error') is TJSONObject then
        Result := Result + ' ' + Reply.Objects['error'].Get('code', '');
      if Reply.Find('upload') is TJSONObject then
      begin
        Upload := Reply.Objects['upload'];
        Result := Result + ' ' + Upload.Get('state', '');
        if Upload.Find('offset') <> nil then
          Result := Result + Format(' %d:%d', [Upload.Get('index', -1), Upload.Get('offset', -1)]);
      end;
      if Reply.Find('received') <> nil then Result := Result + ' received';
      if Reply.Find('deleted') <> nil then Result := Result + ' deleted';
      if Reply.Find('dataset') is TJSONObject then
        Result := Result + ' dataset ' + Reply.Objects['dataset'].Get('name', '');
      if Reply.Find('checkpoint') is TJSONObject then
        Result := Result + ' checkpoint ' + Reply.Objects['checkpoint'].Get('name', '');
      Reply.Free;
    end;

    function StartUpload(const Route, Name, Files: string): string;
    var
      Reply: TJSONObject;
    begin
      Result := '';
      Reply := ParseJSONObject(Server.Call('POST', Route, '{"name":"' + Name +
        '","kind":"text","files":' + Files + '}'));
      if (Reply <> nil) and (Reply.Find('upload') is TJSONObject) then
        Result := Reply.Objects['upload'].Get('id', '');
      Reply.Free;
    end;

    // The whole reply to one chunk.
    function SendChunk(const Route, UploadId: string; Index, Offset: integer;
      const Bytes: string): string;
    var
      Headers: string;
    begin
      Result := HttpCallWithHeaders('POST', Format('%s%s/%s?index=%d&offset=%d',
        [Server.BaseURL, Route, UploadId, Index, Offset]), Bytes,
        ['Content-Type: application/octet-stream'], Server.Code, Headers);
    end;

    function Send(const Route, UploadId: string; Index, Offset: integer;
      const Bytes: string): string;
    begin
      Result := Summary(SendChunk(Route, UploadId, Index, Offset, Bytes));
    end;

    function State(const Route, UploadId: string): string;
    begin
      Result := Summary(Server.Call('GET', Route + '/' + UploadId, ''));
    end;

    function Cancel(const Route, UploadId, Query: string): string;
    begin
      Result := Summary(Server.Call('DELETE', Route + '/' + UploadId + Query, ''));
    end;

    function ModelFiles(const Config: string): string;
    begin
      Result := Format('[{"name":"config.json","size":%d},' +
        '{"name":"tokenizer.json","size":2},{"name":"model.safetensors","size":8}]',
        [Length(Config)]);
    end;

    // Uploads Bytes as model.gguf in ChunkCount chunks; the last answer.
    function UploadGGUF(const Bytes: string; ChunkCount: integer = 1): string;
    var
      UploadId: string;
      ChunkPos, ChunkBytes: integer;
    begin
      UploadId := StartUpload(csModels, 'My GGUF',
        Format('[{"name":"model.gguf","size":%d}]', [Length(Bytes)]));
      ChunkBytes := (Length(Bytes) + ChunkCount - 1) div ChunkCount;
      for ChunkPos := 0 to ChunkCount - 1 do
        Result := SendChunk(csModels, UploadId, 0, ChunkPos * ChunkBytes,
          Copy(Bytes, ChunkPos * ChunkBytes + 1, ChunkBytes));
    end;

    // A .gguf model from the upload to its removal, and the refused files.
    procedure GGUFChecks();
    const
      csChatFixture = 'tiny_llama_chat.gguf';
      csSamplingFixture = 'tiny_llama_chat_sampling.gguf';
      csDamagedGGUF = '"model.gguf is damaged or incomplete. Copy or download' +
        ' the file again."';
    var
      FixtureDir, ModelId, Bytes, Folder: string;
      Reply, Checkpoint: TJSONObject;
      ArrayPos: integer;

      procedure CheckRefusal(const FileBytes, Sentence, What: string);
      begin
        Answer := UploadGGUF(FileBytes);
        Check((Summary(Answer) = '400 model_import_invalid') and
          (Pos(Sentence, Answer) > 0) and (Pos('upload.partial', Answer) = 0),
          'folder uploads: ' + What + ' is refused: ' + Answer);
      end;

      // "<code> <context> <top_p> <attachments>" of the defaults of ModelId.
      function Defaults(): string;
      begin
        Reply := ParseJSONObject(Server.Call('GET', '/api/chat/defaults/' +
          ModelId, ''));
        Result := IntToStr(Server.Code);
        if (Reply <> nil) and (Server.Code = 200) then
          Result := Result + Format(' %d %.2f %s', [Reply.Get('context_tokens', 0),
            Reply.Objects['defaults'].Get('top_p', 0.0),
            Reply.Find('attachments').AsJSON]);
        FreeAndNil(Reply);
      end;

      // The answer to 'Hi' in at most 4 tokens, loading the model when needed.
      function Complete(): string;
      begin
        Result := Server.Call('POST', '/v1/chat/completions', '{"model":"' +
          ModelId + '","max_tokens":4,"messages":[{"role":"user","content":"Hi"}]}');
      end;

      procedure TakeModelId();
      begin
        ModelId := '';
        Reply := ParseJSONObject(Answer);
        if (Reply <> nil) and (Reply.Find('checkpoint') is TJSONObject) then
        begin
          Checkpoint := Reply.Objects['checkpoint'];
          ModelId := Checkpoint.Get('id', '');
          Folder := Checkpoint.Get('model_folder', '');
        end;
        FreeAndNil(Reply);
      end;

      function Remove(): string;
      begin
        Result := Summary(Server.Call('DELETE', '/api/added-models/' + ModelId, '{}'));
      end;

    begin
      FixtureDir := ExpandFileName(IncludeTrailingPathDelimiter(ClientDir) +
        '../../tests/fixtures') + PathDelim;
      Bytes := FileBytes(FixtureDir + csChatFixture);
      Answer := UploadGGUF(Bytes, 2);
      TakeModelId();
      Check((Summary(Answer) = '200 checkpoint My GGUF') and (ModelId <> '') and
        (FileBytes(Folder + PathDelim + 'model.gguf') = Bytes) and
        (Pos('A chat model from a GGUF file.', Answer) > 0),
        'folder uploads: a .gguf file in two chunks is a model: ' + Answer);
      if ModelId = '' then exit;
      Answer := Defaults();
      Check(Answer = '200 64 0.20 []', 'folder uploads: a .gguf model gives' +
        ' its context, the fallback sampling and no attachments: ' + Answer);
      Answer := Complete();
      Check((Server.Code = 200) and (Pos('"choices"', Answer) > 0),
        'folder uploads: an uploaded .gguf model answers: ' + Answer);
      StopServer();
      StartServer();
      Answer := Server.Call('GET', '/api/checkpoints/' + ModelId, '');
      Check((Server.Code = 200) and (Pos('on_disk', Answer) > 0),
        'folder uploads: after a restart the .gguf model is on disk: ' + Answer);
      Answer := Complete();
      Check((Server.Code = 200) and (Pos('"choices"', Answer) > 0),
        'folder uploads: after a restart the .gguf model answers: ' + Answer);
      StopServer();
      StartServer();
      Answer := Remove();
      Check((Pos('200', Answer) = 1) and not DirectoryExists(Folder),
        'folder uploads: removing an uploaded .gguf model deletes its folder: ' +
        Answer);

      // A server folder, with a file the entry leaves out.
      ForceDirectories(TempRoot + PathDelim + 'gguf-folder');
      CopyFixture(FixtureDir + csSamplingFixture, TempRoot + PathDelim +
        'gguf-folder' + PathDelim + 'sampling.gguf');
      SaveBytes(TempRoot + PathDelim + 'gguf-folder' + PathDelim + 'params.json', '{}');
      Answer := Server.Call('POST', csModels, '{"name":"Folder GGUF","path":"' +
        TempRoot + PathDelim + 'gguf-folder"}');
      TakeModelId();
      Answer := Defaults();
      Check(Answer = '200 64 0.75 []',
        'folder uploads: a server folder with one .gguf file is a model with' +
        ' the sampling of its metadata: ' + Answer);
      Answer := Remove();
      Check((Pos('200', Answer) = 1) and FileExists(Folder + PathDelim +
        'sampling.gguf'), 'folder uploads: removing a server .gguf model keeps' +
        ' its file: ' + Answer);
      CopyFixture(FixtureDir + csChatFixture, Folder + PathDelim + 'second.gguf');
      Answer := Server.Call('POST', csModels, '{"name":"Two","path":"' + Folder + '"}');
      Check((Server.Code = 400) and (Pos('more than one .gguf file', Answer) > 0),
        'folder uploads: a server folder with two .gguf files is refused: ' + Answer);

      // config.json makes it a Transformers folder: the .gguf files stay out.
      SaveBytes(Folder + PathDelim + 'config.json', csConfig);
      SaveBytes(Folder + PathDelim + 'tokenizer.json', '{}');
      SaveBytes(Folder + PathDelim + 'model.safetensors', '12345678');
      Answer := Server.Call('POST', csModels, '{"name":"Both","path":"' + Folder + '"}');
      TakeModelId();
      Check((Server.Code = 200) and (Catalogue.FindById(ModelId) <> nil) and
        (Catalogue.FindById(ModelId).SizeBytes = Length(csConfig) + 2 + 2 + 8),
        'folder uploads: a folder with config.json leaves its .gguf files out: ' +
        Answer);

      Answer := Server.Call('POST', csModels, '{"name":"Two","files":' +
        '[{"name":"a.gguf","size":4},{"name":"b.json","size":4}]}');
      Check((Server.Code = 400) and (Pos('without other files', Answer) > 0),
        'folder uploads: a .gguf file with another file is refused: ' + Answer);
      CheckRefusal(Copy(Bytes, 1, Length(Bytes) - 64), csDamagedGGUF,
        'a .gguf file cut at its end');
      CheckRefusal(Copy(Bytes, 1, 300), csDamagedGGUF,
        'a .gguf file cut in its header');
      CheckRefusal(FileBytes(FixtureDir + 'tiny_kquant.gguf'),
        'model.gguf cannot be used: ', 'a .gguf file without a chat model');
      // After the key: u32 type, the value. One of the two blocks is left over.
      ArrayPos := Pos('llama.block_count', Bytes) + Length('llama.block_count');
      CheckRefusal(Copy(Bytes, 1, ArrayPos + 3) + #1#0#0#0 +
        Copy(Bytes, ArrayPos + 8, MaxInt), 'is not supported',
        'a .gguf file with a tensor the model does not use');
      // After the key: u32 type, u32 element type, u64 count.
      ArrayPos := Pos('tokenizer.ggml.tokens', Bytes) + Length('tokenizer.ggml.tokens');
      CheckRefusal(Copy(Bytes, 1, ArrayPos + 7) + #255#255#255#127#0#0#0#0 +
        Copy(Bytes, ArrayPos + 16, MaxInt), csDamagedGGUF,
        'a .gguf file with a false array count');
      CheckRefusal(Copy(Bytes, 1, 4) + #1 + Copy(Bytes, 6, MaxInt),
        'model.gguf cannot be used: gguf: unsupported version 1 (supported: 2, 3)"',
        'a .gguf file of an older version');
      // After the name: u32 n_dims, two u64 dimensions, u32 dtype.
      ArrayPos := Pos('blk.0.ffn_up.weight', Bytes) + Length('blk.0.ffn_up.weight');
      CheckRefusal(Copy(Bytes, 1, ArrayPos + 19) + #15#0#0#0 +
        Copy(Bytes, ArrayPos + 24, MaxInt), 'This GGUF file uses Q8_K weights,' +
        ' which WebUI cannot read. Choose a Q4_0, Q4_K_M, Q8_0 or F16 file.',
        'a .gguf file with an unreadable weight type');
    end;

  begin
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-folder-uploads-%d', [GetProcessID()]);
    RemoveFolderTree(TempRoot);
    Store := TWebUIDatasetStore.Create(TempRoot + PathDelim + csWebUIDatasetsFolder);
    Uploads := TWebUIUploadStore.Create(TempRoot + PathDelim + csWebUIUploadsFolder);
    Catalogue := nil;
    Server := nil;
    try
      StartServer();

      Id := StartUpload(csDatasets, 'Letters', csTextFiles);
      Answer := State(csDatasets, Id) + ',' + Send(csDatasets, Id, 0, 0, 'abc') +
        ',' + State(csDatasets, Id);
      Check((Id <> '') and (Answer = '200 receiving 0:0,200 received,200 receiving 0:3'),
        'folder uploads: the server tells the position after a chunk: ' + Answer);
      Answer := Send(csDatasets, Id, 0, 0, 'xyz') + ',' + Send(csDatasets, Id, 1, 0,
        'xyz') + ',' + State(csDatasets, Id);
      PartialFile := DatasetImportsRoot(TempRoot) + PathDelim + 'upload.partial' +
        PathDelim + '0.txt';
      Check((Answer = '409 upload_position,409 upload_position,200 receiving 0:3')
        and (FileBytes(PartialFile) = 'abc'),
        'folder uploads: a chunk at the wrong position changes nothing: ' + Answer);

      SaveBytes(PartialFile, 'a');
      Answer := Send(csDatasets, Id, 0, 3, 'def');
      DeleteFile(PartialFile);
      CreateDir(PartialFile);
      Answer := Answer + ',' + Send(csDatasets, Id, 0, 3, 'def') + ',' +
        State(csDatasets, Id);
      RemoveDir(PartialFile);
      Check(Answer = '400 dataset_import_invalid,500 dataset_not_saved,200 receiving 0:3',
        'folder uploads: a shorter file and a failed write are errors and keep' +
        ' the upload: ' + Answer);
      SaveBytes(PartialFile, 'abc-half a chunk');
      Answer := Send(csDatasets, Id, 0, 3, 'de') + ',' + State(csDatasets, Id);
      Check((Answer = '200 received,200 receiving 0:5') and
        (FileBytes(PartialFile) = 'abcde'),
        'folder uploads: the next chunk cuts a longer partial file back: ' + Answer);

      Answer := Send(csDatasets, Id, 0, 5, 'f') + ',' + State(csDatasets, Id) + ',' +
        Send(csDatasets, Id, 1, 0, 'ghij') + ',' + State(csDatasets, Id) + ',' +
        Send(csDatasets, Id, 1, 0, 'ghij');
      FinishedFolder := DatasetImportsRoot(TempRoot) + PathDelim + Id + PathDelim;
      Check((Answer = '200 received,200 receiving 1:0,200 dataset Letters,' +
        '200 finished dataset Letters,200 dataset Letters') and
        (FileBytes(FinishedFolder + '0.txt') = 'abcdef') and
        (FileBytes(FinishedFolder + '1.txt') = 'ghij'),
        'folder uploads: a finished upload answers its dataset to a query and' +
        ' to a repeated last chunk: ' + Answer);

      SecondId := StartUpload(csDatasets, 'Second', csTextFiles);
      Answer := Cancel(csDatasets, Id, '?unfinished=1') + ',' +
        State(csDatasets, SecondId) + ',' +
        Cancel(csDatasets, SecondId, '?unfinished=1') + ',' +
        State(csDatasets, SecondId) + ',' +
        Cancel(csDatasets, SecondId, '?unfinished=1') + ',' +
        Send(csDatasets, SecondId, 0, 0, 'abc');
      Check((Answer = '409 upload_finished,200 receiving 0:0,200 deleted,' +
        '404 upload_unknown,404 upload_unknown,404 upload_unknown') and
        FileExists(FinishedFolder + '0.txt') and not DirectoryExists(
        ExtractFileDir(PartialFile)), 'folder uploads: the unfinished-only cancel' +
        ' removes the active upload and leaves a finished dataset: ' + Answer);
      SecondId := StartUpload(csDatasets, 'Third', csTextFiles);
      Answer := Cancel(csDatasets, SecondId, '') + ',' + State(csDatasets, SecondId) +
        ',' + Cancel(csDatasets, Id, '') + ',' + State(csDatasets, Id);
      Check((Answer = '200 deleted,404 upload_unknown,200 deleted,404 upload_unknown')
        and not DirectoryExists(FinishedFolder), 'folder uploads: a plain DELETE' +
        ' removes an active upload and a finished dataset: ' + Answer);

      Id := StartUpload(csModels, 'Model', ModelFiles(csConfig));
      Answer := Send(csModels, Id, 0, 0, csConfig) + ',' + State(csModels, Id) + ',' +
        Send(csModels, Id, 0, 0, csConfig) + ',' + Send(csModels, Id, 1, 0, '{}') +
        ',' + Send(csModels, Id, 2, 0, '12345678') + ',' + State(csModels, Id) + ',' +
        Send(csModels, Id, 2, 0, '12345678') + ',' +
        Cancel(csModels, Id, '?unfinished=1') + ',' + State(csModels, '');
      Check((Answer = '200 received,200 receiving 1:0,409 upload_position,200 received,' +
        '200 checkpoint Model,200 finished checkpoint Model,200 checkpoint Model,' +
        '409 upload_finished,404 upload_unknown') and FileExists(TempRoot + PathDelim +
        'model-uploads' + PathDelim + Id + PathDelim + 'config.json'),
        'folder uploads: a model upload has the same position, repeat and cancel: ' +
        Answer);
      Id := StartUpload(csModels, 'Wrong', ModelFiles(csBadConfig));
      Send(csModels, Id, 0, 0, csBadConfig);
      Send(csModels, Id, 1, 0, '{}');
      Answer := Send(csModels, Id, 2, 0, '12345678') + ',' + State(csModels, Id);
      Check((Answer = '400 model_import_invalid,404 upload_unknown') and
        not DirectoryExists(TempRoot + PathDelim + 'model-uploads' + PathDelim +
        'upload.partial'), 'folder uploads: a refused model ends its upload: ' + Answer);
      ModelFolder := TempRoot + PathDelim + 'nested-model' + PathDelim;
      // Every second text opens with '"', which hides the brackets from a
      // check that knows only strings in double quotes.
      for FilePos := 0 to High(csNestedFiles) do
      begin
        NestedText := StringOfChar('[', 200000);
        if FilePos mod 2 = 1 then NestedText := '['#39'"'#39', ' + NestedText;
        ForceDirectories(ModelFolder);
        SaveBytes(ModelFolder + 'config.json', csConfig);
        SaveBytes(ModelFolder + 'tokenizer.json', '{}');
        SaveBytes(ModelFolder + 'model.safetensors', '12345678');
        SaveBytes(ModelFolder + csNestedFiles[FilePos], NestedText);
        Answer := Server.Call('POST', csModels, '{"name":"Nested","path":"' +
          ExcludeTrailingPathDelimiter(ModelFolder) + '"}');
        Check((Summary(Answer) = '400 model_import_invalid') and
          (Pos('"' + csNestedFiles[FilePos] + ' nests lists and objects deeper' +
          ' than 64 levels, so it cannot be read."', Answer) > 0),
          'folder uploads: a deeply nested ' + csNestedFiles[FilePos] +
          ' is refused by its name: ' + Answer);
        Server.Call('GET', '/api/system', '');
        Check(Server.Code = 200, 'folder uploads: the server runs on after ' +
          csNestedFiles[FilePos]);
        RemoveFolderTree(ExcludeTrailingPathDelimiter(ModelFolder));
      end;
      GGUFChecks();
    finally
      StopServer();
      Uploads.Free;
      Store.Free;
      RemoveFolderTree(TempRoot);
    end;
  end;

  // Training a classifier over HTTP: refusals, a real 2-epoch run, Stop after
  // one epoch and before the first, the trained entry's rules, a restart;
  // then POST /api/classify with the trained classifiers.
  procedure ClassifierTrainingChecks(const ClientDir: string);
  const
    // A tiny network built by hand: the "Colour late stop" training's.
    csHandBuiltLayers = '[{"kind": "convolution", "filters": 4}, {"kind":' +
      ' "max_pool", "size": 4}, {"kind": "fully_connected", "units": 8}]';
  var
    TempRoot, DataDir, ClassifiersDir, Id, NotReadyId, Answer, EntryId,
      FolderName, Listing, ErrorCode, ErrorText, StateText, DetailText,
      LateId, ContinuedId, ChainId: string;
    Store: TWebUIDatasetStore;
    Uploads: TWebUIUploadStore;
    Catalogue, Restarted: TWebUICheckpointCatalogue;
    Server: TGenerateTestServer;
    Feature: TWebUICheckpointFeature;
    Dataset: TWebUIDataset;
    Picture: TNNetVolume;
    Reply, Outcome: TJSONObject;
    Epochs: TJSONArray;
    Loaded: TNNet;
    CategoryNames: SysUtils.TStringArray;
    JobId, CategoryPos, PicturePos, X, Y, Status, PartialCount,
      UnlistedCount: integer;
    FreedBytes: int64;
    IsSeenProgress, IsRefusedWhileRunning: boolean;
    StartTick: QWord;

    // The sorted names below Folder, one level, joined by ','.
    function FolderNames(const Folder: string): string;
    var
      Info: TSearchRec;
      List: TStringList;
    begin
      List := TStringList.Create;
      try
        if FindFirst(IncludeTrailingPathDelimiter(Folder) + '*', faAnyFile or
          faDirectory, Info) = 0 then
        try
          repeat
            if (Info.Name <> '.') and (Info.Name <> '..') then List.Add(Info.Name);
          until FindNext(Info) <> 0;
        finally
          FindClose(Info);
        end;
        List.Sort;
        List.Delimiter := ',';
        List.StrictDelimiter := true;
        Result := List.DelimitedText;
      finally
        List.Free;
      end;
    end;

    function Train(const Fields: string): string;
    begin
      Result := Server.Refusal(csWebUIClassifierTrainingPath, '{"dataset": "' +
        Id + '"' + Fields + '}');
    end;

    // The job's result object of the last WaitJob, or nil.
    function JobResult(): TJSONObject;
    begin
      Result := nil;
      if (Server.JobObject <> nil) and
        (Server.JobObject.Find('result') is TJSONObject) then
        Result := Server.JobObject.Objects['result'];
    end;

    // Polls job JobId until its result lists Count epochs (true) or it ends.
    function WaitEpochs(Count: integer): boolean;
    begin
      StartTick := GetTickCount64();
      repeat
        Server.WaitJob(JobId, 'running', 1);
        if (JobResult() <> nil) and (JobResult().Find('epochs') is TJSONArray) and
          (JobResult().Arrays['epochs'].Count >= Count) then Exit(true);
        if (Server.JobObject <> nil) and
          (Server.JobObject.Get('state', '') <> 'running') and
          (Server.JobObject.Get('state', '') <> 'queued') then Exit(false);
        Sleep(10);
      until GetTickCount64() - StartTick > 60000;
      Result := false;
    end;

    // An 8 x 8 PNG of the colours of category CategoryPos (0 red, 1 blue);
    // Pixels (nil: not wanted) gets the same values as a (8, 8, 3) volume.
    function ColourPng(CategoryPos: integer; Pixels: TNNetVolume = nil): string;
    var
      Image: TFPMemoryImage;
      Writer: TFPWriterPNG;
      Stream: TMemoryStream;
      Colour: TFPColor;
      PixelX, PixelY: integer;
    begin
      Image := TFPMemoryImage.Create(8, 8);
      Writer := TFPWriterPNG.Create;
      Stream := TMemoryStream.Create;
      if Pixels <> nil then Pixels.ReSize(8, 8, 3);
      try
        for PixelY := 0 to 7 do
          for PixelX := 0 to 7 do
          begin
            Colour.Red := (Random(60) + 180 * (1 - CategoryPos)) * 257;
            Colour.Green := Random(60) * 257;
            Colour.Blue := (Random(60) + 180 * CategoryPos) * 257;
            Colour.Alpha := alphaOpaque;
            Image.Colors[PixelX, PixelY] := Colour;
            if Pixels <> nil then
            begin
              Pixels[PixelX, PixelY, 0] := Colour.Red div 257;
              Pixels[PixelX, PixelY, 1] := Colour.Green div 257;
              Pixels[PixelX, PixelY, 2] := Colour.Blue div 257;
            end;
          end;
        Image.SaveToStream(Stream, Writer);
        SetString(Result, PChar(Stream.Memory), Stream.Size);
      finally
        Stream.Free;
        Writer.Free;
        Image.Free;
      end;
    end;

    // True when Layers (a check's report) gives NN's sizes and weights: item k
    // is layer k; the last item the last layer with its fully connected weights.
    function IsAsLibrary(Layers: TJSONArray; NN: TNNet): boolean;
    var
      ItemPos: integer;
      Item, Output: TJSONObject;
      Layer: TNNetLayer;
      Weights: int64;
    begin
      Result := (Layers <> nil) and (Layers.Count = NN.Layers.Count - 1);
      if not Result then exit;
      for ItemPos := 0 to Layers.Count - 1 do
      begin
        Item := Layers.Objects[ItemPos];
        Layer := NN.Layers[ItemPos];
        Weights := Layer.CountWeights();
        if ItemPos = Layers.Count - 1 then Layer := NN.GetLastLayer();
        Output := Item.Objects['output'];
        if (Item.Get('position', -1) <> ItemPos) or
          (Output.Get('width', 0) <> Layer.Output.SizeX) or
          (Output.Get('height', 0) <> Layer.Output.SizeY) or
          (Output.Get('depth', 0) <> Layer.Output.Depth) or
          (Item.Get('weights', int64(-1)) <> Weights) then Result := false;
      end;
    end;

    // POST /api/networks/check of Body; Reply keeps the answer. "<status>
    // <error.code>" of a refusal, else "<error.code> <position>" or "valid".
    function CheckAnswer(const Body: string): string;
    var
      Network: TJSONObject;
    begin
      FreeAndNil(Reply);
      Reply := ParseJSONObject(Server.Call('POST', csWebUINetworkCheckPath, Body));
      Result := IntToStr(Server.Code);
      if Reply = nil then exit;
      if Reply.Find('error') is TJSONObject then
        Exit(Result + ' ' + Reply.Objects['error'].Get('code', ''));
      if not (Reply.Find('network') is TJSONObject) then exit;
      Network := Reply.Objects['network'];
      if Network.Find('error') is TJSONObject then
        Result := Network.Objects['error'].Get('code', '') + ' ' +
          Network.Objects['error'].Elements['position'].AsJSON
      else if Network.Get('is_valid', false) then Result := 'valid';
    end;

    // GET /api/networks and POST /api/networks/check: the vocabulary, a list
    // and the ready-made stack against the library's own layers, the refusals.
    procedure NetworkChecks();
    const
      BadSizes: array[0..7] of string = ('"input_width": 32',
        '"input_height": 32', '"input_width": 0, "input_height": 28',
        '"input_width": 28, "input_height": 2.5',
        '"input_width": "28", "input_height": 28',
        '"input_width": null, "input_height": null',
        '"input_width": 4294967324, "input_height": 28',
        '"input_width": 4096, "input_height": 1025');
    var
      ReadyLayers: TJSONArray;
      Direct, Built: TNNet;
      Specs: TWebUILayerSpecArray;
      NetworkError: TWebUINetworkError;
      LayerList, CheckText: string;
      LayerPos, SizePos: integer;
      IsBuilt: boolean;
      ElapsedMs: QWord;
      SmallerBytes: int64;

      function ReadyBytes(Side: integer): int64;
      var
        LibraryNet: THistoricalNets;
        Network: TJSONObject;
        AnswerText: string;
      begin
        Result := 0;
        LibraryNet := THistoricalNets.Create();
        try
          LibraryNet.AddSimpleImageClassifier(Side, 2);
          AnswerText := CheckAnswer(Format('{"dataset": "%s", "input_width": %d,' +
            ' "input_height": %d}', [Id, Side, Side]));
          Network := nil;
          if AnswerText = 'valid' then Network := Reply.Objects['network'];
          Check((Network <> nil) and (Network.Get('input_width', 0) = Side) and
            (Network.Get('input_height', 0) = Side) and
            IsAsLibrary(Network.Arrays['layers'], LibraryNet) and
            (Network.Get('total_weights', int64(0)) = LibraryNet.CountWeights()),
            Format('networks: omitting layers previews the ready-made network' +
            ' at %d x %d over the selected dataset: %s', [Side, Side, AnswerText]));
          if Network <> nil then Result := Network.Get('estimated_bytes', int64(0));
        finally
          LibraryNet.Free;
        end;
      end;

    begin
      ReadyLayers := nil;
      Reply := ParseJSONObject(Server.Call('GET', csWebUINetworksPath, ''));
      if (Reply <> nil) and (Reply.Find('starting_stacks') is TJSONArray) and
        (Reply.Arrays['starting_stacks'].Count > 0) then
        ReadyLayers := TJSONArray(Reply.Arrays['starting_stacks'].Objects[0].
          Arrays['layers'].Clone);
      Check((Server.Code = 200) and (Reply <> nil) and
        (Reply.Arrays['kinds'].Count = 6) and
        (Reply.Objects['limits'].Get('layers_max', 0) = csWebUIMaxNetworkLayers) and
        (Reply.Objects['limits'].Get('input_side_max', 0) = csWebUIMaxUploadSide) and
        (Reply.Objects['limits'].Get('input_pixels_max', 0) = csWebUIMaxUploadPixels) and
        (Reply.Arrays['starting_stacks'].Objects[0].Get('id', '') = 'ready_made')
        and (ReadyLayers <> nil) and (ReadyLayers.Count = 11), 'networks: GET' +
        ' /api/networks gives the 6 kinds, the limits and the ready-made stack');
      Direct := TNNet.Create();
      try
        // Every kind, defaults among them, for 3 categories.
        CheckText := CheckAnswer('{"categories": 3, "input_width": 36,' +
          ' "input_height": 20, "layers": [{"kind":' +
          ' "convolution", "filters": 8}, {"kind": "max_pool"}, {"kind":' +
          ' "normalisation", "method": "per_channel"}, {"kind": "average_pool",' +
          ' "size": 2}, {"kind": "dropout", "percent": 25}, {"kind":' +
          ' "fully_connected", "units": 16, "activation": "linear"}]}');
        Direct.AddLayer([TNNetInput.Create(36, 20, 3),
          TNNetConvolutionReLU.Create(8, 3, 1, 1), TNNetMaxPool.Create(2),
          TNNetChannelStdNormalization.Create(), TNNetAvgPool.Create(2),
          TNNetDropout.Create(0.25), TNNetFullConnectLinear.Create(16),
          TNNetFullConnectLinear.Create(3), TNNetSoftMax.Create(1)]);
        Check((CheckText = 'valid') and IsAsLibrary(Reply.Objects['network'].
          Arrays['layers'], Direct) and (Reply.Objects['network'].Get(
          'total_weights', int64(0)) = Direct.CountWeights()) and
          (Reply.Objects['network'].Get('total_parameters', int64(0)) =
          Direct.CountWeights() + 8 + 16 + 3), 'networks: every kind at 36 x 20' +
          ' gives the library sizes and weights plus the biases: ' + CheckText);
      finally
        Direct.Free;
      end;
      // The ready-made stack without a dataset or explicit dimensions.
      Direct := THistoricalNets.Create();
      Built := TNNet.Create();
      try
        THistoricalNets(Direct).AddSimpleImageClassifier(64, 2);
        Check(not BuildClassifierNetwork(Built, nil, 2, 4096, 1024, nil,
          NetworkError) and (NetworkError.Code = 'too_many_weights') and
          (Built.Layers.Count = 0), 'networks: the class layer exceeds the' +
          ' weight limit, so the builder allocates no layers');
        CheckText := 'no stack';
        if ReadyLayers <> nil then
          CheckText := CheckAnswer('{"categories": 2, "layers": ' +
            ReadyLayers.AsJSON + '}');
        IsBuilt := BuildClassifierNetwork(Built, ReadyMadeLayerSpecs(), 2, nil,
          NetworkError);
        Check((CheckText = 'valid') and IsAsLibrary(Reply.Objects['network'].
          Arrays['layers'], Direct) and (Reply.Objects['network'].Get(
          'total_weights', int64(0)) = Direct.CountWeights()) and IsBuilt and
          (Built.SaveStructureToString() = Direct.SaveStructureToString()),
          Format('networks: the ready-made stack in the list''s words gives the' +
          ' sizes, weights and structure of AddSimpleImageClassifier (check %d' +
          ' ms): %s', [Reply.Objects['network'].Get('check_ms', -1),
          CheckText]));
        Check(IsBuilt and InRange(ClassifierTrainingThreadLimit(Built),
          1, NeuralDefaultThreadCount), 'networks: training can fit a worker' +
          ' for the ready-made network and respects the CPU count');
      finally
        Built.Free;
        Direct.Free;
      end;
      CheckText := CheckAnswer('{"dataset": "' + Id + '", "layers": []}');
      Check((CheckText = 'valid') and (Reply.Objects['network'].Get(
        'input_width', 0) = Picture.SizeX) and (Reply.Objects['network'].Get(
        'input_height', 0) = Picture.SizeY) and (Reply.Objects['network'].Get(
        'total_weights', int64(0)) = 2 * Picture.Size), 'networks: an empty' +
        ' layer list uses the selected dataset size and class count');
      SmallerBytes := ReadyBytes(28);
      Check((SmallerBytes > 0) and (ReadyBytes(32) > SmallerBytes),
        'networks: the estimate for a trainable copy grows from 28 to 32');
      Check((CheckAnswer('{"input_width": 1, "input_height": 1, "categories": 2,' +
        ' "layers": [{"kind": "fully_connected", "units": 128}]}') = 'valid') and
        (Reply.Objects['network'].Get('estimated_bytes', int64(0)) >=
        128 * (TNNetNeuron.InstanceSize + 5 * TNNetVolume.InstanceSize)),
        'networks: the estimate covers the neurons and their volume objects' +
        ' even when each neuron has only three weights');
      Check((CheckAnswer('{"input_width": 29, "input_height": 17}') = 'valid')
        and (Reply.FindPath('network.layers[1].output.width').AsInteger = 33)
        and (Reply.FindPath('network.layers[1].output.height').AsInteger = 21),
        'networks: the ready-made network keeps the axes of a rectangular input');
      for SizePos := 0 to High(BadSizes) do
        Check(CheckAnswer('{' + BadSizes[SizePos] + '}') = '400 input_size_invalid',
          'networks: refused ' + BadSizes[SizePos]);
      Check((CheckAnswer('{"input_width": 1024, "input_height": 1024}') =
        'layer_too_large 1') and (Reply.Objects['network'].Arrays['layers'].Count = 1)
        and (Reply.Objects['network'].Find('estimated_bytes') is TJSONNull),
        'networks: the ready-made network refuses a large convolution before allocation');
      Check((CheckAnswer('{"input_width": 1024, "input_height": 768,' +
        ' "layers": [{"kind": "fully_connected", "units": 4096}]}') =
        'too_many_weights 1') and (Reply.Objects['network'].Arrays['layers'].Count = 1),
        'networks: 64-bit weight count refuses a large rectangular input');
      // A large allowed network: about 4.6 million weights.
      CheckText := CheckAnswer('{"categories": 2, "layers": [' +
        '{"kind": "convolution", "filters": 128}, {"kind": "convolution",' +
        ' "filters": 128}, {"kind": "max_pool"}, {"kind": "convolution",' +
        ' "filters": 256}, {"kind": "convolution", "filters": 256}, {"kind":' +
        ' "max_pool"}, {"kind": "convolution", "filters": 512}, {"kind":' +
        ' "convolution", "filters": 512}, {"kind": "max_pool"}]}');
      Check((CheckText = 'valid') and (Reply.Objects['network'].Get(
        'total_weights', int64(0)) > 4000000), Format('networks: a large allowed' +
        ' network (%d weights) is built in %d ms', [Reply.Objects['network'].Get(
        'total_weights', int64(0)), Reply.Objects['network'].Get('check_ms', -1)]));
      // Refusals: of the request (status and code), of a layer (code, position).
      LayerList := '';
      for LayerPos := 1 to csWebUIMaxNetworkLayers + 1 do
        LayerList := LayerList + ', {"kind": "dropout"}';
      CheckText := CheckAnswer('{"layers": [{"kind": "lstm"}]}') + ',' +
        CheckAnswer('{"layers": [{"kind": "max_pool", "stride": 2}]}') + ',' +
        CheckAnswer('{"layers": [{"kind": "convolution", "filters": 2.5}]}') +
        ',' + CheckAnswer('{"layers": [{"kind": "convolution", "size": 3,' +
        ' "padding": 3}]}') + ',' + CheckAnswer('{"layers": [{"kind":' +
        ' "dropout", "percent": 30}]}') + ',' + CheckAnswer('{"layers":' +
        ' [{"kind": "fully_connected", "activation": "tanh"}]}') + ',' +
        CheckAnswer('{"layers": [3]}') + ',' + CheckAnswer('{"layers": [' +
        Copy(LayerList, 3, MaxInt) + ']}') + ',' + CheckAnswer('{"layers": 5}') +
        ',' + CheckAnswer('{"layers": [], "x": 1}') + ',' + CheckAnswer(
        '{"layers": [{"kind": {"a": 1}}]}') + ',' + CheckAnswer('{"layers": [],' +
        ' "categories": 1}') + ',' + CheckAnswer('{"layers": [], "dataset":' +
        ' "nope"}') + ',' + CheckAnswer('{"layers": [{"kind": "max_pool",' +
        ' "size": 8}, {"kind": "max_pool", "size": 8}, {"kind": "max_pool"}]}') +
        ',' + CheckAnswer('{"layers": [{"kind": "convolution", "filters": 512},' +
        ' {"kind": "convolution", "filters": 512}]}');
      Check(CheckText = 'unknown_kind 1,unknown_setting 1,setting_invalid 1,' +
        'setting_invalid 1,setting_invalid 1,setting_invalid 1,layer_invalid 1,' +
        'too_many_layers null,400 layers_invalid,400 unknown_field,400' +
        ' too_deep,400 categories_out_of_range,404 dataset_not_found,' +
        'picture_too_small 3,layer_too_large 2', 'networks: refusals (unknown' +
        ' kind and setting, a fraction, padding of the filter size, a dropout' +
        ' percentage and an activation not offered, a layer not an object, 33' +
        ' layers, no list, an unknown field, nesting, 1 category, an unknown' +
        ' dataset, a picture that vanishes, a convolution too large): ' +
        CheckText);
      CheckAnswer('{"layers": [{"kind": "max_pool", "size": 8}, {"kind":' +
        ' "max_pool", "size": 8}, {"kind": "max_pool"}]}');
      Check(Reply.Objects['network'].Objects['error'].Get('message', '') =
        'Layer 3 (max pool): the picture reaching it is 1 x 1, smaller than its' +
        ' size 2, so it would not do its work. Remove it, make its size' +
        ' smaller, or keep more of the picture in the layers before it.', 'networks: the first error is a sentence' +
        ' naming the layer by its position and kind: ' + Reply.AsJSON);
      // 6.1 billion weights asked: refused before anything is made for it.
      StartTick := GetTickCount64();
      CheckText := CheckAnswer('{"layers": [{"kind": "convolution", "filters":' +
        ' 512, "size": 11, "padding": 0}, {"kind": "fully_connected", "units":' +
        ' 4096}]}');
      ElapsedMs := GetTickCount64() - StartTick;
      Check((CheckText = 'too_many_weights 2') and (ElapsedMs < 1000) and
        (Reply.Objects['network'].Arrays['layers'].Count = 2), Format('networks:' +
        ' a layer of too many weights is refused in %d ms, before it is made: %s',
        [ElapsedMs, CheckText]));
      // Lists that hold too many values, refused before they are built whole:
      // a wide 1 x 1 convolution with 31 dropouts, and 31 growing convolutions.
      LayerList := '';
      for LayerPos := 1 to csWebUIMaxNetworkLayers - 1 do
        LayerList := LayerList + ', {"kind": "dropout"}';
      StartTick := GetTickCount64();
      CheckText := CheckAnswer('{"categories": 2, "layers": [{"kind":' +
        ' "convolution", "filters": 512, "size": 1, "padding": 0}' + LayerList +
        ']}');
      ElapsedMs := GetTickCount64() - StartTick;
      LayerList := '';
      for LayerPos := 1 to csWebUIMaxNetworkLayers - 1 do
        LayerList := LayerList + ', {"kind": "convolution", "filters": 1,' +
          ' "size": 11, "padding": 10}';
      StartTick := GetTickCount64();
      CheckText := CheckText + ' (' + IntToStr(ElapsedMs) + ' ms), ' +
        CheckAnswer('{"categories": 2, "layers": [' + Copy(LayerList, 3,
        MaxInt) + ']}');
      ElapsedMs := Max(ElapsedMs, GetTickCount64() - StartTick);
      CheckText := CheckText + ' (' + IntToStr(GetTickCount64() - StartTick) +
        ' ms)';
      Check((Pos('network_too_large ', CheckText) = 1) and
        (Pos('), network_too_large ', CheckText) > 0) and
        (Pos(' null', CheckText) = 0) and (Pos('too_large 1 ', CheckText) = 0)
        and (ElapsedMs < 1000), 'networks: a list holding too many values (a' +
        ' 512-wide 1 x 1 convolution and 31 dropouts; 31 convolutions growing' +
        ' the picture) is refused quickly at a named layer: ' + CheckText);
      Specs := nil;
      Check(ReadNetworkLayers(ReadyLayers, Specs, NetworkError) and
        (LayerSpecsJSON(Specs).AsJSON = ReadyLayers.AsJSON), 'networks: the' +
        ' ready-made stack reads back as the same list');
      Check(Train(', "batch_size": 4, "layers": [{"kind": "lstm"}]') + ',' +
        Train(', "batch_size": 4, "layers": [{"kind": "convolution", "filters":' +
        ' 512, "size": 1, "padding": 0}, {"kind": "fully_connected", "units":' +
        ' 4096}]') = '400 unknown_kind,400 too_many_weights', 'classifiers: a' +
        ' training refuses the lists the check refuses');
      FreeAndNil(Reply);
      ReadyLayers.Free;
    end;

    // The training record and result of the classifier LateId, trained with
    // csHandBuiltLayers, hold that list with its defaults filled in.
    procedure HandBuiltRecordCheck(const ClassifierId: string;
      TrainingResult: TJSONObject);
    var
      Root: TJSONData;
      Request: TJSONData;
      Specs: TWebUILayerSpecArray;
      NetworkError: TWebUINetworkError;
      Expected: TJSONArray;
      RecordName: string;
    begin
      RecordName := ClassifiersDir + Catalogue.FindById(ClassifierId).Sources[0].
        TrainedFolderName + PathDelim + csWebUIClassifierRecordFile;
      Root := nil;
      Request := GetJSON(csHandBuiltLayers);
      Expected := nil;
      try
        ReadNetworkLayers(Request, Specs, NetworkError);
        Expected := LayerSpecsJSON(Specs);
        try
          Root := uwebuioutputs.ReadJSONFile(RecordName);
        except
          on E: Exception do Root := nil;
        end;
        Check((Root is TJSONObject) and (TJSONObject(Root).Find('network') is
          TJSONObject) and (TJSONObject(Root).Objects['network'].Get('kind', '') =
          'own') and (TJSONObject(Root).Objects['network'].Arrays['layers'].AsJSON
          = Expected.AsJSON) and (Expected.Objects[0].Get('padding', -1) = 1) and
          (TrainingResult.Objects['network'].Arrays['layers'].AsJSON =
          Expected.AsJSON),
          'classifiers: a training with a hand-built list keeps it, defaults' +
          ' filled in, in training.json and the job result: ' + Expected.AsJSON);
      finally
        Expected.Free;
        Request.Free;
        Root.Free;
      end;
    end;

    // "name size md5;" of each file of Folder, in name order.
    function FolderFingerprint(const Folder: string): string;
    var
      Names: TStringList;
      NamePos: integer;
    begin
      Result := '';
      Names := TStringList.Create;
      try
        Names.Delimiter := ',';
        Names.StrictDelimiter := true;
        Names.DelimitedText := FolderNames(Folder);
        for NamePos := 0 to Names.Count - 1 do
          Result := Result + Format('%s %d %s;', [Names[NamePos],
            HubLocalFileSize(Folder + PathDelim + Names[NamePos]),
            MD5Print(MD5File(Folder + PathDelim + Names[NamePos]))]);
      finally
        Names.Free;
      end;
    end;

    // One training and one held-out picture per class.
    function SmallDataset(const Name: string;
      const CategoryNames: array of string; Width: integer = 64;
      Height: integer = 64; Mixed: boolean = false): string;
    var
      SmallCategoryPos: integer;
      Pixels: TNNetVolume;
    begin
      Result := Store.CreateDataset(Name, CategoryNames,
        csWebUIDatasetSourceFolder, '').Id;
      Pixels := TNNetVolume.Create;
      try
        for SmallCategoryPos := 0 to High(CategoryNames) do
        begin
          Pixels.ReSize(Width, Height, 3);
          Pixels.Fill(50 + SmallCategoryPos * 60);
          Store.AddPicture(Result, SmallCategoryPos, wdpTraining, Pixels);
          if Mixed then Pixels.ReSize(Height, Width, 3);
          Store.AddPicture(Result, SmallCategoryPos, wdpHeldOut, Pixels);
        end;
      finally
        Pixels.Free;
      end;
      Store.Finish(Result, 3);
    end;

    procedure CheckTrainingSizes();
    var
      RectangleId, MixedId, ReversedId, LargeId, Prefix, ModelId, Folder, Refusals: string;
      Facts: TWebUITrainedClassifierFacts;
      Settings: TWebUIClassifierSettings;
      Unknown: TWebUIDataset;
      Info, RecordObject: TJSONObject;
      IsDone, Refused: boolean;

      function TrainEpoch(const Fields: string): string;
      begin
        Result := '';
        JobId := Server.Submit(csWebUIClassifierTrainingPath, Prefix + Fields + '}');
        if (JobId > 0) and Server.WaitJob(JobId, 'done', 30000) and
          (JobResult() <> nil) and (JobResult().Find('classifier') is TJSONObject)
          then Result := JobResult().Objects['classifier'].Get('id', '');
      end;

      procedure CheckResizeOffer(const OriginalId, SelectedId: string; Expected: boolean);
      var
        CandidateId, Query: string;
      begin
        RecordObject.Objects['dataset'].Strings['id'] := OriginalId;
        WriteTextFile(IncludeTrailingPathDelimiter(Folder) +
          csWebUIClassifierRecordFile, RecordObject.FormatJSON());
        CandidateId := OriginalId;
        Query := '?start_from=' + ModelId;
        if SelectedId <> '' then
        begin
          CandidateId := SelectedId;
          Query := Query + '&dataset=' + SelectedId;
        end;
        Reply := ParseJSONObject(Server.Call('GET', csWebUIClassifierTrainingPath +
          Query, ''));
        Check(((Reply.Find('resize_dataset') is TJSONObject) = Expected) and
          (not Expected or ((Reply.Objects['resize_dataset'].Get('id', '') =
          CandidateId) and (Reply.Objects['resize_dataset'].Objects['resolution'].
          Get('kind', '') = 'mixed'))) and (Reply.Arrays['datasets'].Count = 1),
          'classifiers: offer to resize only for the same classes in the same' +
          ' order, expected ' + BoolToStr(Expected, true) + ' for ' + Query);
        FreeAndNil(Reply);
      end;

    begin
      RectangleId := SmallDataset('Landscape', ['red', 'blue'], 32, 20);
      MixedId := SmallDataset('Mixed', ['red', 'blue'], 32, 20, true);
      LargeId := SmallDataset('Large', ['red', 'blue'], 352, 352);
      Check(Server.Refusal(csWebUIClassifierTrainingPath, '{"dataset": "' +
        LargeId + '", "batch_size": 2}') = '400 layer_too_large',
        'classifiers: reject an oversized ready-made convolution before queueing');
      Prefix := '{"dataset": "' + RectangleId + '", "epochs": 1, "batch_size": 2';
      Refusals := Server.Refusal(csWebUIClassifierTrainingPath, '{"dataset": "' +
        MixedId + '", "batch_size": 2}') + ',' +
        Server.Refusal(csWebUIClassifierTrainingPath, Prefix +
        ', "input_width": 32}') + ',' +
        Server.Refusal(csWebUIClassifierTrainingPath, Prefix +
        ', "input_width": 20, "input_height": 32}') + ',' +
        Server.Refusal(csWebUIClassifierTrainingPath, Prefix +
        ', "input_width": 32, "input_height": 32, "layers": []}') + ',' +
        Server.Refusal(csWebUIClassifierTrainingPath, Prefix +
        ', "input_width": 31, "input_height": 20}') + ',' +
        Server.Refusal(csWebUIClassifierTrainingPath, Prefix +
        ', "start_from": "' + EntryId + '"}');
      Check(Refusals = '400 dataset_resolution_mixed,400 input_size_invalid,' +
        '400 input_size_mismatch,400 input_size_mismatch,400 input_size_mismatch,' +
        '400 input_size_mismatch',
        'classifiers: refuse mixed splits, a missing dimension, swapped axes,' +
        ' wrong height or width and a square starting model: ' + Refusals);
      Store.Find(RectangleId, Unknown);
      Unknown.Resolution := Default(TWebUIDatasetResolution);
      Reply := TJSONObject.Create;
      Check(not CheckClassifierSettings(Reply, Unknown, Settings, Status,
        ErrorCode, ErrorText) and (ErrorCode = 'dataset_unavailable'),
        'classifiers: refuse an unknown dataset resolution');
      FreeAndNil(Reply);

      ModelId := TrainEpoch('');
      Check((ModelId <> '') and (JobResult().Get('input_width', 0) = 32) and
        (JobResult().Get('input_height', 0) = 20), 'classifiers: the ready-made' +
        ' network trains for one epoch at the dataset size of 32 x 20');
      if ModelId = '' then exit;
      Folder := Catalogue.FindById(ModelId).SnapshotDir(0);
      Facts := ReadTrainedClassifierFacts(Folder);
      RecordObject := uwebuioutputs.ReadJSONFile(IncludeTrailingPathDelimiter(
        Folder) + csWebUIClassifierRecordFile) as TJSONObject;
      try
        Check((Facts.InputWidth = 32) and (Facts.InputHeight = 20) and
          not Facts.IsLegacyInput and Facts.HasFlip and (Facts.CropSize = 0)
          and (RecordObject.Objects['input'].Get('resizing', '') = 'none') and
          (RecordObject.Objects['held_out_pass'].Get('crop_size', -1) = 0),
          'classifiers: training.json keeps the native size and flip without a crop');
        ReversedId := SmallDataset('Other order', ['blue', 'red'], 32, 20, true);
        CheckResizeOffer(MixedId, '', true);
        CheckResizeOffer(ReversedId, '', false);
        CheckResizeOffer(MixedId, ReversedId, false);
        CheckResizeOffer(ReversedId, MixedId, true);
      finally
        RecordObject.Objects['dataset'].Strings['id'] := RectangleId;
        WriteTextFile(IncludeTrailingPathDelimiter(Folder) +
          csWebUIClassifierRecordFile, RecordObject.FormatJSON());
        RecordObject.Free;
      end;
      Facts.InputWidth := 20;
      Facts.InputHeight := 32;
      Refused := false;
      try
        LoadTrainedClassifierNetwork(Folder, Facts).Free;
      except
        on E: Exception do Refused := Pos('20 x 32 RGB', E.Message) > 0;
      end;
      Check(Refused, 'classifiers: loading checks both network axes against the record');

      Reply := ParseJSONObject(Server.Call('GET', csWebUIClassifierTrainingPath +
        '?dataset=' + RectangleId, ''));
      Check((Reply.Get('input_width', 0) = 32) and
        (Reply.Get('input_height', 0) = 20) and
        (Reply.Find('input_side') = nil) and
        (Reply.Arrays['starting_points'].Count = 1) and
        (Reply.Arrays['starting_points'].Objects[0].Get('id', '') = ModelId),
        'classifiers: only the 32 x 20 model matches the landscape dataset');
      FreeAndNil(Reply);
      Reply := ParseJSONObject(Server.Call('GET', csWebUIClassifierTrainingPath +
        '?start_from=' + ModelId, ''));
      Check((Reply.Objects['start_from'].Get('input_width', 0) = 32) and
        (Reply.Objects['start_from'].Get('input_height', 0) = 20) and
        (Reply.Find('resize_dataset') = nil) and
        (Reply.Arrays['datasets'].Count = 1) and
        (Reply.Arrays['datasets'].Objects[0].Get('id', '') = RectangleId),
        'classifiers: only the uniform 32 x 20 dataset matches the model');
      FreeAndNil(Reply);
      JobId := Server.Submit(csWebUIClassifyPath, '{"model": "' + ModelId +
        '", "upload": "' + Server.PostUpload(ColourPng(0)) + '"}');
      IsDone := (JobId > 0) and Server.WaitJob(JobId, 'done', 30000) and
        (Server.OutputOfJob() <> nil);
      Info := nil;
      if IsDone then Info := Server.OutputOfJob().Objects['info'];
      Check(IsDone and (Info.Get('width', 0) = 8) and (Info.Get('height', 0) = 8)
        and (Info.Get('input_width', 0) = 32) and (Info.Get('input_height', 0) = 20)
        and (Info.Arrays['categories'].Count = 2), 'classify: a 32 x 20 model' +
        ' classifies an 8 x 8 upload and keeps both sizes');
      ModelId := TrainEpoch(', "start_from": "' + ModelId + '", "input_width":' +
        ' 32, "input_height": 20');
      Check((ModelId <> '') and (JobResult().Arrays['epochs'].Count = 2) and
        (JobResult().Get('input_width', 0) = 32) and
        (JobResult().Get('input_height', 0) = 20), 'classifiers: the 32 x 20' +
        ' model continues at the requested size for one more epoch');
      ModelId := TrainEpoch(', "layers": [], "input_width": 32, "input_height":' +
        ' 20, "flip": false');
      if ModelId = '' then
      begin
        Check(false, 'classifiers: the custom 32 x 20 network did not train');
        exit;
      end;
      Facts := ReadTrainedClassifierFacts(Catalogue.FindById(ModelId).SnapshotDir(0));
      Check((Facts.InputWidth = 32) and (Facts.InputHeight = 20) and
        not Facts.IsAveraged and not Facts.HasFlip and (Facts.CropSize = 0),
        'classifiers: an explicit 32 x 20 input without flip uses the picture once');
      CopyFixture(Store.PartFolder(MixedId, wdpHeldOut) + '000/000002.png',
        Store.PartFolder(RectangleId, wdpHeldOut) + '000/000002.png');
      JobId := Server.Submit(csWebUIClassifierTrainingPath, Prefix +
        ', "start_from": "' + ModelId + '"}');
      Check((JobId > 0) and Server.WaitJob(JobId, 'failed', 30000) and
        (JobResult().Find('classifier') is TJSONNull) and
        (Pos('changed', JobResult().Get('summary', '')) > 0),
        'classifiers: the queued job rejects a replaced held-out picture');
    end;

    // Continues LateId (Colour late stop, 1 epoch, csHandBuiltLayers) for 1
    // more epoch: refusals, the matching filters, the new model and its record,
    // the old files unchanged; ContinuedId is the new model.
    procedure ContinueChecks();
    var
      OtherNamesId, ThreeId, OldFolder, NewFolder, OldPrint, Refusals,
        Body, Phases, JobText: string;
      Matches: array[0..2] of string;
      OldRecord, NewRecord: TJSONData;
      Facts, Info: TJSONObject;
      NewEpochs, Stretches: TJSONArray;
      IsDone, IsRight: boolean;
      RecordName, SavedRecord: string;
      Edited: TJSONObject;
      ChainEpochs: TJSONArray;

      // RecordName's text, or Text written as RecordName.
      function RecordText(): string;
      var
        Lines: TStringList;
      begin
        Lines := TStringList.Create;
        try
          Lines.LoadFromFile(RecordName);
          Result := Lines.Text;
        finally
          Lines.Free;
        end;
      end;

      procedure WriteRecord(const Text: string);
      var
        Lines: TStringList;
      begin
        Lines := TStringList.Create;
        try
          Lines.Text := Text;
          Lines.SaveToFile(RecordName);
        finally
          Lines.Free;
        end;
      end;

      // SavedRecord with epochs_done and best_epoch set.
      procedure WriteEpochs(EpochsDone, BestEpoch: int64);
      begin
        Edited := TJSONObject(GetJSON(SavedRecord));
        try
          Edited.Int64s['epochs_done'] := EpochsDone;
          Edited.Int64s['best_epoch'] := BestEpoch;
          WriteRecord(Edited.FormatJSON());
        finally
          FreeAndNil(Edited);
        end;
      end;

      function Continuing(const DatasetId, Fields: string): string;
      begin
        Result := Server.Refusal(csWebUIClassifierTrainingPath, '{"dataset": "' +
          DatasetId + '", "start_from": ' + Fields + '}');
      end;

      // The ids of the items of the GET answer's list Field, joined by ','.
      function ListedIds(const Query, Field: string): string;
      var
        Items: TJSONArray;
        ItemPos: integer;
      begin
        Result := '';
        FreeAndNil(Reply);
        Reply := ParseJSONObject(Server.Call('GET', csWebUIClassifierTrainingPath +
          '?' + Query, ''));
        if (Reply = nil) or not (Reply.Find(Field) is TJSONArray) then
          Exit(IntToStr(Server.Code));
        Items := Reply.Arrays[Field];
        for ItemPos := 0 to Items.Count - 1 do
          Result := Result + Items.Objects[ItemPos].Get('id', '') + ',';
      end;

    begin
      OldRecord := nil;
      NewRecord := nil;
      try
        OldFolder := ClassifiersDir + Catalogue.FindById(LateId).Sources[0].
          TrainedFolderName;
        OldPrint := FolderFingerprint(OldFolder);
        OtherNamesId := SmallDataset('Other names', ['red', 'green']);
        ThreeId := SmallDataset('Three', ['red', 'blue', 'green']);
        Refusals := Continuing(Id, '"' + LateId + '", "layers": ' +
          csHandBuiltLayers) + ',' + Continuing(Id, '5') + ',' +
          Continuing(Id, '"nope"') + ',' + Continuing(Id, '"fake-c"') + ',' +
          Continuing(OtherNamesId, '"' + LateId + '"') + ',' +
          Continuing(ThreeId, '"' + LateId + '"');
        Check(Refusals = '400 layers_with_start_from,400 start_from_invalid,404' +
          ' start_from_not_found,400 start_from_not_classifier,400' +
          ' categories_differ,400 categories_differ', 'classifiers: continuing' +
          ' refuses layers with start_from, a start that is not a text, a' +
          ' missing id, a model that is not a trained classifier, other class' +
          ' names and another class count: ' + Refusals);
        Body := Server.Call('POST', csWebUIClassifierTrainingPath, '{"dataset":' +
          ' "' + OtherNamesId + '", "start_from": "' + LateId + '"}');
        Check(Pos('Class 2 of Colour late stop is \"blue\", but class 2 of' +
          ' dataset Other names is \"green\".', Body) > 0, 'classifiers: other' +
          ' class names are refused with the first difference: ' + Body);
        Matches[0] := ListedIds('dataset=' + Id, 'starting_points');
        Matches[1] := ListedIds('dataset=' + OtherNamesId, 'starting_points');
        Matches[2] := ListedIds('start_from=' + LateId, 'datasets');
        Check((Pos(LateId + ',', Matches[0]) = 1) and (Pos(EntryId + ',',
          Matches[0]) > 0) and (Matches[1] = '') and (Matches[2] = Id + ','),
          'classifiers: GET ?dataset= lists the models of the same classes,' +
          ' newest first, none for other names; ?start_from= lists the dataset' +
          ' of the same classes only: ' + Matches[0] + ' / ' + Matches[1] + ' / ' +
          Matches[2]);
        FreeAndNil(Reply);

        // 1 more epoch: the fit's own epoch counter numbers it 2 only when it
        // got InitialEpoch 1.
        JobId := Server.Submit(csWebUIClassifierTrainingPath, '{"dataset": "' +
          Id + '", "name": "Colour more", "start_from": "' + LateId + '",' +
          ' "epochs": 1, "batch_size": 4}');
        Server.WaitJob(JobId, 'done', 60000);
        Outcome := JobResult();
        JobText := '';
        if Server.JobObject <> nil then JobText := Server.JobObject.AsJSON;
        ContinuedId := '';
        if (Outcome <> nil) and (Outcome.Find('classifier') is TJSONObject) then
          ContinuedId := Outcome.Objects['classifier'].Get('id', '');
        Check((ContinuedId <> '') and
          (Outcome.Find('start_from') is TJSONObject) and
          (Outcome.Find('network') is TJSONObject) and (ContinuedId <> LateId) and
          (Outcome.Get('epoch_count', 0) = 2) and
          (Outcome.Arrays['epochs'].Count = 2) and
          (Outcome.Arrays['epochs'].Objects[0].Get('epoch', 0) = 1) and
          (Outcome.Arrays['epochs'].Objects[1].Get('epoch', 0) = 2) and
          (Outcome.Objects['start_from'].Get('id', '') = LateId) and
          (Outcome.Objects['start_from'].Get('epochs', 0) = 1) and
          (Outcome.Objects['network'].Get('kind', '') = 'own') and
          (Pos('Continued "Colour late stop" (1 epoch) with 1 more epoch.',
          Outcome.Get('summary', '')) = 1), 'classifiers: continuing for 1' +
          ' more epoch keeps a new model; the fit numbers its epoch 2 (InitialEpoch' +
          ' 1), after the carried epoch 1: ' + JobText);
        if ContinuedId = '' then exit;
        NewFolder := ClassifiersDir + Catalogue.FindById(ContinuedId).Sources[0].
          TrainedFolderName;
        OldRecord := uwebuioutputs.ReadJSONFile(OldFolder + PathDelim +
          csWebUIClassifierRecordFile);
        NewRecord := uwebuioutputs.ReadJSONFile(NewFolder + PathDelim +
          csWebUIClassifierRecordFile);
        try
          NewEpochs := TJSONObject(NewRecord).Arrays['epochs'];
          Stretches := TJSONObject(NewRecord).Arrays['stretches'];
          IsRight := (TJSONObject(NewRecord).Objects['start_from'].AsJSON =
          '{ "id" : "' + LateId + '", "name" : "Colour late stop", "epochs" : 1 }')
          and (TJSONObject(NewRecord).Get('epochs_done', 0) = 2) and
          (NewEpochs.Count = 2) and (NewEpochs.Items[0].AsJSON =
          TJSONObject(OldRecord).Arrays['epochs'].Items[0].AsJSON) and
          (NewEpochs.Objects[1].Get('epoch', 0) = 2) and (Stretches.Count = 2) and
          (Stretches.Objects[0].Get('first_epoch', 0) = 1) and
          (Stretches.Objects[1].Get('first_epoch', 0) = 2) and
          (Stretches.Objects[1].Objects['settings'].Get('epochs', 0) = 1) and
          (TJSONObject(NewRecord).Objects['network'].AsJSON =
          TJSONObject(OldRecord).Objects['network'].AsJSON);
        except
          on E: Exception do IsRight := false;
        end;
        Check(IsRight and (FolderFingerprint(OldFolder) = OldPrint), 'classifiers: the' +
          ' old model''s files are byte-identical, and the new record holds the' +
          ' start, epoch 1 carried then epoch 2, both stretches and the' +
          ' network: ' + OldPrint + ' / ' + NewRecord.AsJSON);

        FreeAndNil(Reply);
        Reply := ParseJSONObject(Server.Call('GET', '/api/checkpoints/' +
          ContinuedId, ''));
        Facts := nil;
        if (Reply <> nil) and (Reply.Find('checkpoint') is TJSONObject) and
          (Reply.Objects['checkpoint'].Find('classifier') is TJSONObject) then
          Facts := Reply.Objects['checkpoint'].Objects['classifier'];
        Check((Facts <> nil) and (Facts.Get('epochs_done', 0) = 2) and
          (Facts.Find('network') is TJSONObject) and
          (Facts.Find('start_from') is TJSONObject) and
          (Facts.Objects['network'].AsJSON = '{ "kind" : "own", "layer_count" : 3 }')
          and (Facts.Objects['start_from'].Get('id', '') = LateId) and
          (Facts.Objects['start_from'].Get('epochs', 0) = 1), 'classifiers: the' +
          ' detail of a continued model gives its network and its start');
        FreeAndNil(Reply);

        JobId := Server.Submit(csWebUIClassifyPath, '{"model": "' + ContinuedId +
          '", "upload": "' + Server.PostUpload(ColourPng(1)) + '"}');
        IsDone := (JobId > 0) and Server.WaitJob(JobId, 'done', 30000) and
          (Server.OutputOfJob() <> nil);
        Phases := '';
        if Server.JobObject <> nil then Phases := Server.JobObject.AsJSON;
        Info := nil;
        if IsDone then Info := Server.OutputOfJob().Objects['info'];
        Check(IsDone and (Info.Get('category_count', 0) = 2) and
          (Info.Arrays['categories'].Count = 2), 'classifiers: Classify loads' +
          ' the continued model and answers with its 2 classes: ' + Phases);
        JobId := Server.Submit('/api/unload', '');
        Server.WaitJob(JobId, 'done', 10000);

        // A chain, whose saved network is not its last epoch's: the record of
        // ContinuedId says 3 epochs, best 2 (written here, not learned).
        RecordName := NewFolder + PathDelim + csWebUIClassifierRecordFile;
        SavedRecord := RecordText();
        Edited := TJSONObject(GetJSON(SavedRecord));
        try
          Edited.Integers['epochs_done'] := 3;
          Edited.Integers['best_epoch'] := 2;
          Edited.Arrays['epochs'].Add(Edited.Arrays['epochs'].Items[1].Clone);
          Edited.Arrays['epochs'].Objects[2].Integers['epoch'] := 3;
          Edited.Arrays['stretches'].Objects[1].Integers['epoch_count'] := 2;
          WriteRecord(Edited.FormatJSON());
        finally
          FreeAndNil(Edited);
        end;
        JobId := Server.Submit(csWebUIClassifierTrainingPath, '{"dataset": "' +
          Id + '", "name": "Colour chain", "start_from": "' + ContinuedId + '",' +
          ' "epochs": 1, "batch_size": 4}');
        Server.WaitJob(JobId, 'done', 60000);
        Outcome := JobResult();
        JobText := '';
        if Server.JobObject <> nil then JobText := Server.JobObject.AsJSON;
        ChainId := '';
        if (Outcome <> nil) and (Outcome.Find('classifier') is TJSONObject) then
          ChainId := Outcome.Objects['classifier'].Get('id', '');
        IsRight := false;
        if ChainId <> '' then
        try
          FreeAndNil(NewRecord);
          NewRecord := uwebuioutputs.ReadJSONFile(ClassifiersDir +
            Catalogue.FindById(ChainId).Sources[0].TrainedFolderName + PathDelim +
            csWebUIClassifierRecordFile);
          ChainEpochs := TJSONObject(NewRecord).Arrays['epochs'];
          Stretches := TJSONObject(NewRecord).Arrays['stretches'];
          IsRight := (Outcome.Objects['start_from'].Get('epochs', 0) = 2) and
            (ChainEpochs.Count = 3) and
            (ChainEpochs.Objects[1].Get('epoch', 0) = 2) and
            (ChainEpochs.Objects[2].Get('epoch', 0) = 3) and
            (Stretches.Count = 3) and
            (Stretches.Objects[1].Get('epoch_count', 0) = 1) and
            (Stretches.Objects[2].Get('first_epoch', 0) = 3) and
            (TJSONObject(NewRecord).Get('epochs_done', 0) = 3);
        except
          on E: Exception do IsRight := false;
        end;
        Check(IsRight, 'classifiers: a chain goes on from the saved network''s' +
          ' epoch (best 2 of 3): the first new epoch is 3, the carried list and' +
          ' stretches end at epoch 2: ' + JobText);
        // A huge epochs_done is refused as a record; a chain past its cap in words.
        WriteEpochs(2147483600, 2);
        Body := Server.Call('POST', csWebUIClassifierTrainingPath, '{"dataset":' +
          ' "' + Id + '", "start_from": "' + ContinuedId + '", "epochs": 1}');
        Refusals := IntToStr(Server.Code);
        WriteEpochs(csWebUIClassifierMaxChainEpochs, 4990);
        Phases := Server.Call('POST', csWebUIClassifierTrainingPath, '{"dataset":' +
          ' "' + Id + '", "start_from": "' + ContinuedId + '", "epochs": 11,' +
          ' "batch_size": 4}');
        WriteRecord(SavedRecord);
        Check((Refusals = '409') and (Pos('start_from_unusable', Body) > 0) and
          (Pos('epochs_done', Body) > 0) and (Pos('epochs_beyond_chain', Phases) >
          0) and (Pos('goes on from its epoch 4990, and a model trains at most' +
          ' 5000 epochs in all, so it can take 10 more.', Phases) > 0),
          'classifiers: a record with a huge epochs_done is refused, and a chain' +
          ' past 5000 epochs says how many more it can take: ' + Body + ' / ' +
          Phases);
        Server.Call('DELETE', csWebUIDatasetsPath + '/' + OtherNamesId, '');
        Server.Call('DELETE', csWebUIDatasetsPath + '/' + ThreeId, '');
      finally
        NewRecord.Free;
        OldRecord.Free;
      end;
    end;

    // GET /api/classifier-training/<id> of LateId: its record as trained, an old
    // one, damaged epochs, and the refusals.
    procedure TrainingDetailsChecks();
    var
      RecordName, SavedText, Refusals, Body: string;
      RecordObject, Training: TJSONObject;
      IsRight: boolean;

      // The answer's "training" for ClassifierId; nil on a refusal.
      function Details(const ClassifierId: string): TJSONObject;
      begin
        FreeAndNil(Reply);
        Body := Server.Call('GET', csWebUIClassifierTrainingPath + '/' +
          ClassifierId, '');
        Reply := ParseJSONObject(Body);
        Result := nil;
        if (Server.Code = 200) and (Reply <> nil) and (Reply.Find('training') is
          TJSONObject) then Result := Reply.Objects['training'];
      end;

      function DetailsRefusal(const ClassifierId: string): string;
      begin
        Details(ClassifierId);
        Result := IntToStr(Server.Code);
        if (Reply <> nil) and (Reply.Find('error') is TJSONObject) then
          Result := Result + ' ' + Reply.Objects['error'].Get('code', '');
      end;

      function IsSameField(const FieldName: string): boolean;
      begin
        Result := (Training.Find(FieldName) <> nil) and (Training.Find(
          FieldName).AsJSON = RecordObject.Find(FieldName).AsJSON);
      end;

    begin
      RecordName := IncludeTrailingPathDelimiter(Catalogue.FindById(LateId).
        SnapshotDir(0)) + csWebUIClassifierRecordFile;
      RecordObject := uwebuioutputs.ReadJSONFile(RecordName) as TJSONObject;
      try
        SavedText := RecordObject.FormatJSON();
        Training := Details(LateId);
        Check((Training <> nil) and (Training.Objects['classifier'].AsJSON =
          '{ "id" : "' + LateId + '", "name" : "Colour late stop" }') and
          IsSameField('dataset') and IsSameField('settings') and
          IsSameField('network') and IsSameField('stretches') and
          IsSameField('best_epoch') and IsSameField('best_held_out_accuracy') and
          IsSameField('trained_ms') and (Training.Get('epoch_count', 0) = 1) and
          (Training.Arrays['epochs'].Count = 1) and
          (Training.Arrays['epochs'].Objects[0].Find('learning_rate') <> nil) and
          (Training.Arrays['epochs'].Objects[0].Find('seconds') <> nil) and
          (Training.Get('held_out_counted', 0) = RecordObject.Objects[
          'held_out_pass'].Get('pictures_counted', -1)) and
          (Training.Get('held_out_pictures', 0) = RecordObject.Objects[
          'held_out_pass'].Get('pictures', -1)) and
          (Training.Get('input_width', 0) = 64) and
          (Training.Get('input_height', 0) = 64) and
          (Training.Find('start_from') = nil) and (Reply.Get('now_ms',
          int64(0)) > 0) and (Pos(DataDir, Body) = 0), 'classifiers: the' +
          ' training details give the record''s dataset, settings, network,' +
          ' epochs, accuracy and time, and no folder: ' + Body);

        RecordObject.Delete('best_epoch');
        RecordObject.Delete('network');
        RecordObject.Delete('stretches');
        RecordObject.Delete('epochs');
        WriteTextFile(RecordName, RecordObject.FormatJSON());
        Training := Details(LateId);
        Check((Training <> nil) and (Training.Find('best_epoch') = nil) and
          (Training.Find('network') = nil) and (Training.Find('stretches') = nil)
          and (Training.Find('epochs') = nil) and IsSameField('settings') and
          (Training.Get('epoch_count', 0) = 1), 'classifiers: the training' +
          ' details of an old record leave out what it lacks: ' + Body);

        RecordObject.Integers['epochs_done'] := 5;
        RecordObject.Strings['settings'] := 'Adam';
        RecordObject.Add('stretches', GetJSON('[{"first_epoch": 0}]'));
        RecordObject.Add('epochs', GetJSON('[7, null, {"epoch": 1},' +
          ' {"epoch": 1.5, "training_accuracy": 0.5, "held_out_accuracy": 0.5},' +
          ' {"epoch": 1, "training_accuracy": 0.5, "held_out_accuracy": 1.5},' +
          ' {"epoch": 1, "training_accuracy": "0.5", "held_out_accuracy": 0.5},' +
          ' {"epoch": 2, "training_accuracy": 0, "held_out_accuracy": 1,' +
          ' "learning_rate": "x", "seconds": null},' +
          ' {"epoch": 2, "training_accuracy": 0.5, "held_out_accuracy": 0.5},' +
          ' {"epoch": 3, "training_accuracy": 0.5, "held_out_accuracy": 0.25,' +
          ' "learning_rate": 0.5, "seconds": 2},' +
          ' {"epoch": 6, "training_accuracy": 0.5, "held_out_accuracy": 0.5}]'));
        WriteTextFile(RecordName, RecordObject.FormatJSON());
        Training := Details(LateId);
        IsRight := (Training <> nil) and (Training.Find('settings') = nil) and
          (Training.Find('stretches') = nil) and (Training.Find('epochs') is
          TJSONArray) and (Training.Arrays['epochs'].Count = 2);
        if IsRight then
          IsRight := (Training.Arrays['epochs'].Objects[0].Count = 3) and
            (Training.Arrays['epochs'].Objects[0].Get('epoch', 0) = 2) and
            (Training.Arrays['epochs'].Objects[1].Get('epoch', 0) = 3) and
            (Training.Arrays['epochs'].Objects[1].Get('learning_rate', 0.0) = 0.5)
            and (Training.Arrays['epochs'].Objects[1].Get('seconds', 0.0) = 2);
        Check(IsRight, 'classifiers: the training details pass on only epochs' +
          ' with a whole number and both accuracies, without a rate or time that' +
          ' is no number: ' + Body);

        WriteTextFile(RecordName, '{');
        Refusals := DetailsRefusal(LateId) + ',';
        WriteTextFile(RecordName, SavedText);
        Refusals := Refusals + DetailsRefusal('nope') + ',' + DetailsRefusal('');
        IsRight := Pos('it may have been deleted', Body) > 0;
        Refusals := Refusals + ',' + DetailsRefusal('fake-c');
        IsRight := IsRight and (Pos('has no training details', Body) > 0);
        Server.Call('POST', csWebUIClassifierTrainingPath + '/' + LateId, '{}');
        Refusals := Refusals + ',' + IntToStr(Server.Code);
        Check(IsRight and (Refusals = '409 start_from_unusable,404' +
          ' start_from_not_found,404 start_from_not_found,400' +
          ' start_from_not_classifier,405'), 'classifiers: the training details' +
          ' refuse a damaged record, an unknown and an empty id, a model not' +
          ' trained here and POST: ' + Refusals);
      finally
        WriteTextFile(RecordName, SavedText);
        RecordObject.Free;
        FreeAndNil(Reply);
      end;
    end;

    // POST /api/classify with LateId (Colour late stop) and EntryId (Colour
    // check): details, refusals, answers, the slot kept and swapped.
    procedure ClassifyChecks();
    var
      Phases, UploadId, Body, Prefix, ExpectedText, Folder, RecordName: string;
      // IsAsInProcess's answer, taken before the Check whose message shows ExpectedText.
      IsSame: boolean;
      Info, Facts, Limits: TJSONObject;
      Answers: TJSONArray;
      ProbabilitySum: double;
      IsOrdered, IsDone, IsModelNamed: boolean;
      Pixels: TNNetVolume;
      LateClassifier: TWebUIImageClassifier;
      Legacy: TWebUITrainedClassifierFacts;
      RecordObject: TJSONObject;

      // Classifies a picture of CategoryPos with Model; Info and Answers of the
      // output (nil when it did not end done), Phases of the job.
      function RunClassify(const Model: string; CategoryPos: integer;
        const Fields: string): boolean;
      var
        AnswerPos: integer;
      begin
        Info := nil;
        Answers := nil;
        JobId := Server.Submit(csWebUIClassifyPath, '{"model": "' + Model +
          '", "upload": "' + Server.PostUpload(ColourPng(CategoryPos, Pixels)) +
          '"' + Fields + '}');
        // The submit's answer names the model, so a waiting job shows it too.
        IsModelNamed := (JobId > 0) and (Server.Reply.Objects['job'].Find(
          'result') is TJSONObject) and (Server.Reply.Objects['job'].Objects[
          'result'].Find('checkpoint') is TJSONObject) and (Server.Reply.Objects[
          'job'].Objects['result'].Objects['checkpoint'].Get('id', '') = Model);
        Result := (JobId > 0) and Server.WaitJob(JobId, 'done', 30000) and
          (Server.OutputOfJob() <> nil);
        Phases := '';
        if Server.JobObject <> nil then
          Phases := Server.JobObject.Arrays['phases'].AsJSON + ' ' +
            Server.JobObject.Get('error', '');
        if not Result then exit;
        Info := Server.OutputOfJob().Objects['info'];
        Answers := Info.Arrays['categories'];
        ProbabilitySum := 0;
        IsOrdered := true;
        for AnswerPos := 0 to Answers.Count - 1 do
        begin
          ProbabilitySum := ProbabilitySum +
            Answers.Objects[AnswerPos].Get('probability', 0.0);
          if (AnswerPos > 0) and (Answers.Objects[AnswerPos].Get('probability',
            0.0) > Answers.Objects[AnswerPos - 1].Get('probability', 0.0)) then
            IsOrdered := false;
        end;
      end;

      // True when Answers are the first of LateClassifier's own answers for
      // Pixels in the job's order (ties in class order), each within 0.00001
      // (the route rounds to 6 decimals). Training is not repeatable, so the
      // checks never ask which class a briefly trained network puts first.
      function IsAsInProcess(): boolean;
      var
        Probabilities, Picture: TNNetVolume;
        IsListed: array of boolean;
        AnswerPos, CategoryPos, BestPos: integer;
      begin
        Result := Answers <> nil;
        ExpectedText := '';
        if not Result then exit;
        Probabilities := TNNetVolume.Create;
        Picture := TNNetVolume.Create(Pixels);
        try
          LateClassifier.Classify(Picture, Probabilities);
          SetLength(IsListed, Length(LateClassifier.CategoryNames));
          for AnswerPos := 0 to Answers.Count - 1 do
          begin
            BestPos := -1;
            for CategoryPos := 0 to High(IsListed) do
              if not IsListed[CategoryPos] and ((BestPos < 0) or
                (Probabilities.FData[CategoryPos] >
                Probabilities.FData[BestPos])) then
                BestPos := CategoryPos;
            IsListed[BestPos] := true;
            ExpectedText := ExpectedText + Format(' %s %.6f',
              [LateClassifier.CategoryNames[BestPos],
              Probabilities.FData[BestPos]]);
            if (Answers.Objects[AnswerPos].Get('name', '') <>
              LateClassifier.CategoryNames[BestPos]) or
              (Abs(Answers.Objects[AnswerPos].Get('probability', -1.0) -
              Probabilities.FData[BestPos]) > 0.00001) then
              Result := false;
          end;
        finally
          Picture.Free;
          Probabilities.Free;
        end;
        ExpectedText := 'in process:' + ExpectedText + ', route: ' +
          Answers.AsJSON;
      end;

    begin
      Pixels := TNNetVolume.Create;
      LateClassifier := nil;
      try
        // Exercise classification and continuation from a legacy training record.
        Folder := Catalogue.FindById(LateId).SnapshotDir(0);
        RecordName := IncludeTrailingPathDelimiter(Folder) + csWebUIClassifierRecordFile;
        RecordObject := uwebuioutputs.ReadJSONFile(RecordName) as TJSONObject;
        try
          RecordObject.Objects['input'] := TJSONObject.Create(['side', 64,
            'depth', 3, 'encoding', 'csEncodeRGB', 'resizing', 'stretched']);
          RecordObject.Objects['held_out_pass'].Arrays['averaged'].Add('centre_crop');
          RecordObject.Objects['held_out_pass'].Integers['crop_size'] := 8;
          WriteTextFile(RecordName, RecordObject.FormatJSON());
        finally
          RecordObject.Free;
        end;
        Legacy := ReadTrainedClassifierFacts(Folder);
        Check(Legacy.IsLegacyInput and (Legacy.InputWidth = 64) and
          (Legacy.InputHeight = 64) and Legacy.HasFlip and (Legacy.CropSize = 8),
          'classify: a legacy record keeps its square input and centre crop');
        LateClassifier := TWebUIImageClassifier.Create(Folder, Default(TWebUIOpenCLChoice));
        Reply := ParseJSONObject(Server.Call('GET', '/api/checkpoints/' + LateId,
          ''));
        Facts := nil;
        Limits := nil;
        if (Reply <> nil) and (Reply.Find('checkpoint') is TJSONObject) then
        begin
          if Reply.Objects['checkpoint'].Find('classifier') is TJSONObject then
            Facts := Reply.Objects['checkpoint'].Objects['classifier'];
          if Reply.Objects['checkpoint'].Find('limits') is TJSONObject then
            Limits := Reply.Objects['checkpoint'].Objects['limits'];
        end;
        Check((Facts <> nil) and (Limits <> nil) and
          (Facts.Get('category_count', 0) = 2) and
          (Facts.Arrays['categories'].AsJSON = '["red", "blue"]') and
          (Facts.Get('input_width', 0) = 64) and
          (Facts.Get('input_height', 0) = 64) and
          (Facts.Get('input_side', 0) = 64) and
          (Facts.Get('dataset_name', '') = 'Colours') and
          (Facts.Get('held_out_pictures', 0) >= 2) and
          (Facts.Get('epochs_done', 0) = 1) and
          (Facts.Get('trained_ms', int64(0)) > 0) and
          (Facts.Get('top_default', 0) = 2) and
          (Limits.Get('side_max', 0) = csWebUIMaxUploadSide), 'classify: the' +
          ' detail of a trained classifier gives its classes, input size, dataset,' +
          ' held-out count, epochs, time and the picture limits');
        FreeAndNil(Reply);

        UploadId := Server.PostUpload(ColourPng(0));
        Prefix := '{"model": "' + LateId + '", "upload": "' + UploadId + '"';
        Answer := Server.Refusal(csWebUIClassifyPath, Prefix + ', "x": 1}') + ',' +
          Server.Refusal(csWebUIClassifyPath, '{"upload": "' + UploadId + '"}') +
          ',' + Server.Refusal(csWebUIClassifyPath, '{"model": "nope", "upload":' +
          ' "' + UploadId + '"}') + ',' + Server.Refusal(csWebUIClassifyPath,
          '{"model": "fake-c", "upload": "' + UploadId + '"}') + ',' +
          Server.Refusal(csWebUIClassifyPath, '{"model": "' + LateId + '",' +
          ' "upload": "nope"}') + ',' + Server.Refusal(csWebUIClassifyPath,
          '{"model": "' + LateId + '"}') + ',' + Server.Refusal(
          csWebUIClassifyPath, Prefix + ', "top": 0}') + ',' + Server.Refusal(
          csWebUIClassifyPath, Prefix + ', "top": 3}') + ',' + Server.Refusal(
          csWebUIClassifyPath, Prefix + ', "top": 1.5}');
        // A folder without its record, then without its network.
        RenameFile(ClassifiersDir + FolderName + PathDelim +
          csWebUIClassifierRecordFile, ClassifiersDir + 'record.json');
        Answer := Answer + ',' + Server.Refusal(csWebUIClassifyPath, '{"model": "' +
          EntryId + '", "upload": "' + UploadId + '"}');
        Body := Server.Call('POST', csWebUIClassifyPath, '{"model": "' + EntryId +
          '", "upload": "' + UploadId + '"}');
        RenameFile(ClassifiersDir + 'record.json', ClassifiersDir + FolderName +
          PathDelim + csWebUIClassifierRecordFile);
        RenameFile(ClassifiersDir + FolderName + PathDelim +
          csWebUIClassifierModelFile, ClassifiersDir + 'network.nn');
        Answer := Answer + ',' + Server.Refusal(csWebUIClassifyPath, '{"model": "' +
          EntryId + '", "upload": "' + UploadId + '"}');
        RenameFile(ClassifiersDir + 'network.nn', ClassifiersDir + FolderName +
          PathDelim + csWebUIClassifierModelFile);
        Check(Answer = '400 unknown_field,400 model_missing,404 unknown_model,400' +
          ' wrong_model,404 upload_unknown,400 source_missing,400' +
          ' top_out_of_range,400 top_out_of_range,400 top_out_of_range,409' +
          ' model_not_downloaded,409 model_not_downloaded', 'classify: refusals' +
          ' (unknown field, no model, unknown model, not a classifier, unknown' +
          ' upload, no picture, top 0, 3 of 2 and 1.5, no record, no network): ' +
          Answer);
        Check((Pos('Colour check cannot be used: ', Body) > 0) and
          (Pos('Delete this classifier and train it again.', Body) > 0),
          'classify: a classifier without its record is refused in words: ' + Body);
        Uploads.Discard(UploadId);

        // Each job runs before its Check: the message must show its phases.
        IsDone := RunClassify(LateId, 0, '');
        IsSame := IsAsInProcess();
        Check(IsDone and IsSame and IsOrdered and
          (Answers.Count = 2) and (Abs(ProbabilitySum - 1) < 0.001) and
          (Info.Get('category_count', 0) = 2) and (Info.Get('width', 0) = 8) and
          (Pos('"Loaded Colour late stop"', Phases) > 0) and
          (Server.OutputOfJob().Get('kind', '') = csWebUIClassifyTask) and
          (Server.OutputOfJob().Find('input_url') = nil) and
          (Server.OutputOfJob().Objects['settings'].Get('top', 0) = 2),
          'classify: a red picture loads the classifier and answers as the same' +
          ' network in this process, both classes (default top capped at 2) in' +
          ' order, summing to 1, the picture as the output: ' + Phases + ' ' +
          Format('%g ', [ProbabilitySum]) + ExpectedText);
        Check(IsModelNamed, 'classify: the answer of the submit names the' +
          ' model in result.checkpoint');
        Body := Server.Call('GET', '/api/checkpoints/' + LateId, '');
        Check(Pos('"state" : "loaded"', Body) > 0, 'classify: the classifier' +
          ' stays loaded in the slot');
        IsDone := RunClassify(LateId, 1, ', "top": 2');
        IsSame := IsAsInProcess();
        Check(IsDone and IsSame and
          IsOrdered and (Abs(ProbabilitySum - 1) < 0.001) and
          (Pos('Loading', Phases) = 0) and (Pos('Reading the model', Phases) = 0),
          'classify: a blue picture is classified without loading again, as the' +
          ' same network in this process (not carrying the first answer), summing' +
          ' to 1: ' + Phases + ' ' + Format('%g ', [ProbabilitySum]) + ExpectedText);
        IsDone := RunClassify(EntryId, 0, '');
        Check(IsDone and
          (Pos('"Unloaded Colour late stop"', Phases) > 0) and
          (Pos('"Loaded Colour check"', Phases) > 0), 'classify: another' +
          ' classifier takes the slot: ' + Phases);
        IsDone := RunClassify(LateId, 1, ', "top": 1');
        IsSame := IsAsInProcess();
        Check(IsDone and IsSame and
          (Answers.Count = 1) and (Pos('"Loaded Colour late stop"', Phases) > 0),
          'classify: after another model the classifier loads again, top 1' +
          ' gives the one class the same network in this process puts first: ' +
          Phases + ' ' + ExpectedText);
        // A loaded classifier is in use: free the slot so it can be removed.
        JobId := Server.Submit('/api/unload', '');
        Server.WaitJob(JobId, 'done', 10000);
      finally
        LateClassifier.Free;
        Pixels.Free;
      end;
    end;

    // POST /api/classifier-check on the two-class dataset, on one of 30 classes
    // and on a server folder of its classes with pictures of another size.
    procedure ClassifierCheckChecks();
    const
      csManyClasses = 30;
    var
      ManyId, ManyModelId, ExternalId, SwappedId, Refusals, ErrorMessage,
        Problem, HeldOutFile: string;
      Names: array of string;
      Many: TWebUIDataset;
      SmallPicture: TNNetVolume;
      QueuedId, NamePos, CopyPos: integer;
      HasSeenProgress: boolean;

      function CheckBody(const Model, DatasetId: string): string;
      begin
        Result := '{"model": "' + Model + '", "dataset": "' + DatasetId + '"}';
      end;

      function IsInUse(const DatasetId: string): boolean;
      begin
        Result := Pos('"in_use" : true', Server.Call('GET', csWebUIDatasetsPath +
          '/' + DatasetId, '')) > 0;
      end;

      function RegisterFolder(const Name, Folder: string): string;
      var
        Answered: TJSONObject;
      begin
        Result := '';
        Answered := ParseJSONObject(Server.Call('POST', '/api/dataset-imports',
          '{"name": "' + Name + '", "kind": "image", "path": "' + Folder + '"}'));
        if (Answered <> nil) and (Answered.Find('dataset') is TJSONObject) then
          Result := Answered.Objects['dataset'].Get('id', '');
        Answered.Free;
      end;

      // '' when the result of the last job holds the counts of the same network
      // over the same held-out pictures in this process, else what differs.
      function CountsProblem(const Model, DatasetId: string): string;
      var
        Classifier: TWebUIImageClassifier;
        Training, HeldOut: TFileNameList;
        Source, Probabilities: TNNetVolume;
        Checked: TWebUIDataset;
        Counts: array of array of integer;
        Fields, MixUp: TJSONArray;
        Row, Column, Correct, RowSum, MixUpCount, Listed, LastCount,
          LastPlace: integer;
      begin
        Result := '';
        Fields := nil;
        if (Server.JobObject = nil) or (JobResult() = nil) or
          (JobResult().Find('class_counts') = nil) then Exit('no counts');
        Store.Find(DatasetId, Checked);
        SetLength(Counts, Length(Checked.Categories), Length(Checked.Categories));
        Training := TFileNameList.Create;
        HeldOut := TFileNameList.Create;
        Source := TNNetVolume.Create;
        Probabilities := TNNetVolume.Create;
        Classifier := TWebUIImageClassifier.Create(Catalogue.FindById(Model).
          SnapshotDir(0), Default(TWebUIOpenCLChoice));
        try
          Store.ListPictures(Checked, Training, HeldOut);
          for Row := 0 to HeldOut.Count - 1 do
          begin
            ReadDatasetPictureFile(HeldOut[Row], Source);
            Classifier.Classify(Source, Probabilities);
            Column := 0;
            for Correct := 1 to High(Counts) do
              if Probabilities.FData[Correct] > Probabilities.FData[Column] then
                Column := Correct;
            Inc(Counts[HeldOut.Integers[Row], Column]);
          end;
          if (HeldOut.Count < Length(Counts)) or
            (JobResult().Get('picture_count', -1) <> HeldOut.Count) then
            Result := 'picture_count';
        finally
          Classifier.Free;
          Probabilities.Free;
          Source.Free;
          HeldOut.Free;
          Training.Free;
        end;
        Correct := 0;
        MixUpCount := 0;
        if (JobResult().Find('confusion') <> nil) <>
          (Length(Counts) <= csWebUIConfusionMaxClasses) then
          Exit('confusion for ' + IntToStr(Length(Counts)) + ' classes');
        for Row := 0 to High(Counts) do
        begin
          RowSum := 0;
          if JobResult().Find('confusion') <> nil then
            Fields := JobResult().Arrays['confusion'].Arrays[Row];
          for Column := 0 to High(Counts) do
          begin
            Inc(RowSum, Counts[Row, Column]);
            if (Row <> Column) and (Counts[Row, Column] > 0) then Inc(MixUpCount);
            if (Fields <> nil) and (Fields.Integers[Column] <>
              Counts[Row, Column]) then Result := 'confusion';
          end;
          Inc(Correct, Counts[Row, Row]);
          if (JobResult().Arrays['class_counts'].Integers[Row] <> RowSum) or
            (RowSum <> Checked.Categories[Row].PictureCounts[wdpHeldOut]) then
            Result := 'class_counts';
          if JobResult().Arrays['class_correct'].Integers[Row] <>
            Counts[Row, Row] then Result := 'class_correct';
        end;
        if JobResult().Get('correct_count', -1) <> Correct then
          Result := 'correct_count';
        // Each listed once with its count, ordered; the rest is not larger.
        Fields := JobResult().Arrays['mix_ups'];
        if Fields.Count <> Min(MixUpCount, csWebUIMaxMixUps) then
          Result := 'mix_ups count';
        LastCount := MaxInt;
        LastPlace := -1;
        for Listed := 0 to Fields.Count - 1 do
        begin
          MixUp := Fields.Arrays[Listed];
          Row := MixUp.Integers[0];
          Column := MixUp.Integers[1];
          if (Row = Column) or (Counts[Row, Column] <> MixUp.Integers[2]) or
            (MixUp.Integers[2] > LastCount) or ((MixUp.Integers[2] = LastCount)
            and (Row * Length(Counts) + Column <= LastPlace)) then
            Result := 'mix_ups';
          LastCount := MixUp.Integers[2];
          LastPlace := Row * Length(Counts) + Column;
          Counts[Row, Column] := 0;
        end;
        for Row := 0 to High(Counts) do
          for Column := 0 to High(Counts) do
            if (Row <> Column) and (Counts[Row, Column] > LastCount) then
              Result := 'mix_ups miss a larger one';
      end;

      // Runs the check to its end; '' when it is done with the right counts.
      function RunProblem(const Model, DatasetId: string): string;
      begin
        JobId := Server.Submit(csWebUIClassifierCheckPath, CheckBody(Model,
          DatasetId));
        if not Server.WaitJob(JobId, 'done', 30000) then
          Exit('not done: ' + Server.Reply.AsJSON);
        Result := CountsProblem(Model, DatasetId);
        if IsInUse(DatasetId) then Result := Result + ' still in use';
      end;

    begin
      Server.Handler.Options.TestStepDelayMs := 0;
      SmallPicture := TNNetVolume.Create(16, 16, 3);
      try
        Problem := RunProblem(LateId, Id);
        Check((Problem = '') and (Server.JobObject.Get('kind', '') =
          csWebUIClassifierCheckJobKind) and (Pos('Check ',
          Server.JobObject.Get('title', '')) = 1) and (Pos(' Colour late stop',
          Server.JobObject.Get('title', '')) > 0) and (JobResult().Get('dataset_id', '') = Id)
          and (JobResult().Get('dataset_name', '') = 'Colours') and
          (JobResult().Objects['checkpoint'].Get('id', '') = LateId) and
          (Server.Reply.Objects['job'].Objects['result'].Get('dataset_id', '') =
          Id), 'classifier check: the counts, the confusion table and the' +
          ' mix-ups equal the same network in this process: ' + Problem + ' ' +
          Server.JobObject.AsJSON);

        SetLength(Names, csManyClasses);
        for NamePos := 0 to High(Names) do
          Names[NamePos] := Format('class %.2d', [NamePos + 1]);
        ManyId := Store.CreateDataset('Many classes', Names,
          csWebUIDatasetSourceFolder, '').Id;
        for NamePos := 0 to High(Names) do
        begin
          for CopyPos := 0 to 2 do
          begin
            SmallPicture.Fill(NamePos * 8);
            SmallPicture[CopyPos, 0, 0] := 255;
            Store.AddPicture(ManyId, NamePos, wdpTraining, SmallPicture);
          end;
          for CopyPos := 1 to 2 do
            SaveBytes(TempRoot + Format('/many/%s/%d.png', [Names[NamePos],
              CopyPos]), ColourPng(NamePos mod 2));
        end;
        Many := Store.Finish(ManyId, 3);
        JobId := Server.Submit(csWebUIClassifierTrainingPath, '{"dataset": "' +
          ManyId + '", "epochs": 1, "batch_size": 16, "layers": []}');
        ManyModelId := '';
        if Server.WaitJob(JobId, 'done', 60000) then
          ManyModelId := JobResult().Objects['classifier'].Get('id', '');
        Problem := RunProblem(ManyModelId, ManyId);
        Check((Problem = '') and (Length(Many.Categories) = csManyClasses) and
          (JobResult().Find('confusion') = nil), 'classifier check: 30 classes' +
          ' give the counts and at most 20 mix-ups, no confusion table: ' +
          Problem + ' ' + Server.JobObject.AsJSON);
        ExternalId := RegisterFolder('Many outside', TempRoot + '/many');
        Problem := RunProblem(ManyModelId, ExternalId);
        Check((ExternalId <> '') and (Problem = ''), 'classifier check: a server' +
          ' folder with pictures of another size is checked in place: ' + Problem);

        for NamePos := 1 to 2 do
        begin
          SaveBytes(TempRoot + Format('/swapped/red/%d.png', [NamePos]),
            ColourPng(0));
          SaveBytes(TempRoot + Format('/swapped/blue/%d.png', [NamePos]),
            ColourPng(1));
        end;
        SwappedId := RegisterFolder('Swapped', TempRoot + '/swapped');
        Refusals := Server.Refusal(csWebUIClassifierCheckPath, '{"model": "' +
          LateId + '", "dataset": "' + Id + '", "x": 1}') + ',' +
          Server.Refusal(csWebUIClassifierCheckPath, '{"dataset": "' + Id +
          '"}') + ',' + Server.Refusal(csWebUIClassifierCheckPath, '{"model": "' +
          LateId + '"}') + ',' + Server.Refusal(csWebUIClassifierCheckPath,
          CheckBody('nope', Id)) + ',' + Server.Refusal(
          csWebUIClassifierCheckPath, CheckBody('fake-c', Id)) + ',' +
          Server.Refusal(csWebUIClassifierCheckPath, CheckBody(LateId, 'nope')) +
          ',' + Server.Refusal(csWebUIClassifierCheckPath, CheckBody(LateId,
          NotReadyId)) + ',' + Server.Refusal(csWebUIClassifierCheckPath,
          CheckBody(LateId, ManyId));
        ErrorMessage := Server.Call('POST', csWebUIClassifierCheckPath,
          CheckBody(LateId, SwappedId));
        Check((Refusals = '400 unknown_field,400 model_missing,400' +
          ' dataset_missing,404 unknown_model,400 wrong_model,404' +
          ' dataset_not_found,409 dataset_not_ready,400 categories_differ') and
          (Pos('Class 1 of Colour late stop is \"red\", but class 1 of dataset' +
          ' Swapped is \"blue\". A check needs the same classes in the same' +
          ' order.', ErrorMessage) > 0) and not IsInUse(ManyId), 'classifier' +
          ' check: refusals, the last for another class order in words: ' +
          Refusals + ' ' + ErrorMessage);

        // One check runs, one waits behind it.
        Server.Handler.Options.TestStepDelayMs := 200;
        JobId := Server.Submit(csWebUIClassifierCheckPath, CheckBody(ManyModelId,
          ManyId));
        QueuedId := Server.Submit(csWebUIClassifierCheckPath, CheckBody(LateId,
          Id));
        StartTick := GetTickCount64();
        repeat
          Server.WaitJob(JobId, 'running', 1);
          HasSeenProgress := (Server.JobObject <> nil) and
            (Pos('Picture ', Server.JobObject.Get('detail', '')) = 1) and
            (Server.JobObject.Get('step_count', 0) >= csManyClasses);
        until HasSeenProgress or (GetTickCount64() - StartTick > 20000);
        Server.Call('DELETE', csWebUIDatasetsPath + '/' + ManyId, '');
        Refusals := IntToStr(Server.Code);
        Server.Call('DELETE', csWebUIDatasetsPath + '/' + Id, '');
        Refusals := Refusals + ',' + IntToStr(Server.Code);
        Server.Call('POST', '/api/jobs/' + IntToStr(QueuedId) + '/cancel', '');
        Server.WaitJob(QueuedId, 'cancelled', 1000);
        Check(HasSeenProgress and (Refusals = '409,409') and
          (Server.JobObject.Get('state', '') = 'cancelled') and
          (Server.JobObject.Find('started_ms') is TJSONNull) and
          not IsInUse(Id) and IsInUse(ManyId), 'classifier check: a running and' +
          ' a waiting check keep their datasets from being deleted; Stop while' +
          ' waiting releases its dataset at once: ' + Refusals);
        Server.Call('POST', '/api/jobs/' + IntToStr(JobId) + '/cancel', '');
        Server.WaitJob(JobId, 'cancelled', 10000);
        Check((Server.JobObject.Get('state', '') = 'cancelled') and
          (JobResult().Find('picture_count') = nil) and not IsInUse(ManyId),
          'classifier check: Stop while running keeps no counts and releases the' +
          ' dataset: ' + Server.JobObject.AsJSON);
        Server.Handler.Options.TestStepDelayMs := 0;

        // A held-out picture that is no picture any more.
        HeldOutFile := Store.StoredPictureFile(ManyId, 0, wdpHeldOut, 0);
        SaveBytes(HeldOutFile, 'not a picture');
        JobId := Server.Submit(csWebUIClassifierCheckPath, CheckBody(ManyModelId,
          ManyId));
        Server.WaitJob(JobId, 'failed', 10000);
        Check((Server.JobObject.Get('state', '') = 'failed') and
          (Pos('Cannot read picture', Server.JobObject.Get('error', '')) > 0) and
          (JobResult().Find('picture_count') = nil) and not IsInUse(ManyId),
          'classifier check: an unreadable picture fails the check in words and' +
          ' releases the dataset: ' + Server.JobObject.Get('error', ''));

        JobId := Server.Submit('/api/unload', '');
        Server.WaitJob(JobId, 'done', 10000);
        Feature := TWebUICheckpointFeature.Create(Catalogue);
        Feature.Handler := Server.Handler;
        Feature.RemoveAddedEntry(ManyModelId, false, FreedBytes, Status,
          ErrorCode, ErrorText);
        FreeAndNil(Feature);
        Store.Delete(ManyId);
        Store.Delete(ExternalId);
        Store.Delete(SwappedId);
      finally
        SmallPicture.Free;
        Server.Handler.Options.TestStepDelayMs := 25;
      end;
    end;

    // POST /api/classify-explanation: the maps equal TNNet.GradCAM's in this
    // process, the slot keeps its model, and each refusal.
    procedure ExplanationChecks();
    var
      WideId, WideModelId, PlainModelId, OutputId, MirroredId, WideOutputId,
        PlainOutputId, DeletedId, FirstAnswer, Refusals, Problem,
        RecordName, Phases: string;
      NamePos, TrainingId: integer;
      IsFailed: boolean;
      Expected, Mirrored: TNNetVolume;

      // A 64 x 64 PNG, the input size, so no resizing breaks the mirroring: red
      // on its left 24 columns, blue elsewhere.
      function SidesPng(IsMirrored: boolean): string;
      var
        Image: TFPMemoryImage;
        Writer: TFPWriterPNG;
        Stream: TMemoryStream;
        PixelX, PixelY, ShownX: integer;
      begin
        Image := TFPMemoryImage.Create(64, 64);
        Writer := TFPWriterPNG.Create;
        Stream := TMemoryStream.Create;
        try
          for PixelY := 0 to 63 do
            for PixelX := 0 to 63 do
            begin
              ShownX := PixelX;
              if IsMirrored then ShownX := 63 - PixelX;
              if PixelX < 24 then
                Image.Colors[ShownX, PixelY] := FPColor(220 * 257, 514 * PixelY,
                  0, alphaOpaque)
              else Image.Colors[ShownX, PixelY] := FPColor(0, 514 * PixelY,
                220 * 257, alphaOpaque);
            end;
          Image.SaveToStream(Stream, Writer);
          SetString(Result, PChar(Stream.Memory), Stream.Size);
        finally
          Stream.Free;
          Writer.Free;
          Image.Free;
        end;
      end;

      // The output id of a classification of Png with Model, '' when it failed.
      function Classified(const Model, Png: string): string;
      begin
        Result := '';
        JobId := Server.Submit(csWebUIClassifyPath, '{"model": "' + Model +
          '", "upload": "' + Server.PostUpload(Png) + '"}');
        if Server.WaitJob(JobId, 'done', 30000) and (Server.OutputOfJob() <> nil)
          then Result := Server.OutputOfJob().Get('id', '');
      end;

      function TrainedOn(const DatasetId, Fields: string): string;
      begin
        Result := '';
        JobId := Server.Submit(csWebUIClassifierTrainingPath, '{"dataset": "' +
          DatasetId + '", "epochs": 1' + Fields + '}');
        if Server.WaitJob(JobId, 'done', 60000) and
          (JobResult().Find('classifier') is TJSONObject) then
          Result := JobResult().Objects['classifier'].Get('id', '');
      end;

      function Body(const Output, Category: string): string;
      begin
        Result := '{"output": "' + Output + '", "category": "' + Category + '"}';
      end;

      // Fills the class layer of the trained classifier Model with NaN; its
      // file keeps its size, which the catalogue checks.
      procedure SpoilClassWeights(const Model: string);
      var
        NN: TNNet;
        Folder, FileName, NetworkText: string;
        ByteCount: integer;
      begin
        Folder := Catalogue.FindById(Model).SnapshotDir(0);
        NN := LoadTrainedClassifierNetwork(Folder,
          ReadTrainedClassifierFacts(Folder));
        try
          NN.Layers[NN.GetLastLayerIdx() - 1].Neurons[0].Weights.Fill(NaN);
          FileName := IncludeTrailingPathDelimiter(Folder) +
            csWebUIClassifierModelFile;
          ByteCount := Length(ReadFileBytes(FileName));
          NN.SaveToFile(FileName);
          NetworkText := ReadFileBytes(FileName);
          // Spaces before a number are ignored.
          SaveTextFile(FileName, StringReplace(NetworkText, 'Nan',
            StringOfChar(' ', ByteCount - Length(NetworkText)) + 'Nan', []));
        finally
          NN.Free;
        end;
      end;

      function Explain(const Output, Category, State: string): boolean;
      begin
        JobId := Server.Submit(csWebUIClassifyExplanationPath, Body(Output,
          Category));
        Result := (JobId > 0) and Server.WaitJob(JobId, State, 30000) and
          (JobResult() <> nil);
      end;

      // The map of the class NamePos in this process, reduced in size, 0..1.
      procedure ExpectMap(const Model, Png: string; IsAveraged: boolean);
      var
        NN: TNNet;
        Facts: TWebUITrainedClassifierFacts;
        Image, Input, ViewMap: TNNetVolume;
        ImageFormat: TWebUIImageFormat;
        Data: TMemoryStream;
        LayerIdx, AnswerPos: integer;
      begin
        Facts := ReadTrainedClassifierFacts(Catalogue.FindById(Model).SnapshotDir(0));
        NN := LoadTrainedClassifierNetwork(Catalogue.FindById(Model).SnapshotDir(0),
          Facts);
        Data := TMemoryStream.Create;
        Image := TNNetVolume.Create;
        ViewMap := TNNetVolume.Create;
        Input := TNNetVolume.Create(Facts.InputWidth, Facts.InputHeight, 3);
        try
          Data.WriteBuffer(Png[1], Length(Png));
          Data.Position := 0;
          ReadDatasetPicture(Data, Image, ImageFormat);
          PrepareClassifierInput(Image, Input, false);
          NN.EnableDropouts(false);
          NN.SetLearningRate(0.5, 0);
          TNNet.GradCAM(NN, Input, Expected, LayerIdx, AnswerPos, -1, NamePos,
            false);
          if IsAveraged then
          begin
            Input.FlipX();
            TNNet.GradCAM(NN, Input, ViewMap, LayerIdx, AnswerPos, -1, NamePos,
              false);
            ViewMap.FlipX();
            Expected.Add(ViewMap);
          end;
          ResizeImagePIL(Expected, Expected, Min(Expected.SizeX,
            csWebUIExplanationMaxMapSide), Min(Expected.SizeY,
            csWebUIExplanationMaxMapSide), irfBox);
          if Expected.GetMax() > 0 then Expected.Divi(Expected.GetMax());
        finally
          Input.Free;
          ViewMap.Free;
          Image.Free;
          Data.Free;
          NN.Free;
        end;
      end;

      // '' when the last job's map is Volume (Width x Height, 0..1).
      function MapProblem(Volume: TNNetVolume; Width, Height,
        ViewCount: integer): string;
      var
        Cells: TJSONArray;
        CellPos: integer;
        Largest: double;
      begin
        if (JobResult() = nil) or not (JobResult().Find('map') is TJSONArray) then
          Exit('no map ' + Server.JobObject.AsJSON);
        Cells := JobResult().Arrays['map'];
        if (JobResult().Get('map_width', 0) <> Width) or (JobResult().Get(
          'map_height', 0) <> Height) or (Cells.Count <> Width * Height) or
          (JobResult().Get('view_count', 0) <> ViewCount) then
          Exit(Format('%d x %d, %d cells, %d views', [JobResult().Get('map_width',
            0), JobResult().Get('map_height', 0), Cells.Count,
            JobResult().Get('view_count', 0)]));
        Largest := 0;
        for CellPos := 0 to Cells.Count - 1 do
        begin
          Largest := Max(Largest, Cells.Floats[CellPos]);
          if not InRange(Cells.Floats[CellPos], 0, 1) or ((Volume <> nil) and
            (Abs(Cells.Floats[CellPos] - Volume.FData[CellPos]) > 0.002)) then
            Exit(Format('cell %d is %.4f', [CellPos, Cells.Floats[CellPos]]));
        end;
        Result := '';
        if (JobResult().Get('has_evidence', false) <> (Largest = 1)) or
          ((Largest <> 1) and (Largest <> 0)) then
          Result := Format('largest %.4f, has_evidence', [Largest]);
      end;

      procedure ReadMap(Volume: TNNetVolume);
      var
        CellPos: integer;
      begin
        Volume.ReSize(JobResult().Get('map_width', 0), JobResult().Get(
          'map_height', 0), 1);
        for CellPos := 0 to Volume.Size - 1 do
          Volume.FData[CellPos] := JobResult().Arrays['map'].Floats[CellPos];
      end;

    begin
      Server.Handler.Options.TestStepDelayMs := 0;
      Expected := TNNetVolume.Create;
      Mirrored := TNNetVolume.Create;
      Feature := TWebUICheckpointFeature.Create(Catalogue);
      Feature.Handler := Server.Handler;
      try
        OutputId := Classified(LateId, SidesPng(false));
        MirroredId := Classified(LateId, SidesPng(true));
        FirstAnswer := '';
        if Classified(LateId, SidesPng(false)) <> '' then
          FirstAnswer := Server.OutputOfJob().Objects['info'].Arrays[
            'categories'].AsJSON;
        for NamePos := 0 to 1 do
        begin
          Problem := '';
          ExpectMap(LateId, SidesPng(false), true);
          if not Explain(OutputId, CategoryNames[NamePos], 'done') then
            Problem := 'not done';
          Problem := Problem + MapProblem(Expected, 32, 32, 2);
          Check((Problem = '') and (Server.JobObject.Get('kind', '') =
            csWebUIClassifyExplanationJobKind) and (JobResult().Get('output_id',
            '') = OutputId) and (JobResult().Get('category', '') =
            CategoryNames[NamePos]) and (JobResult().Objects['checkpoint'].Get(
            'id', '') = LateId) and (JobResult().Find('output') = nil),
            'explanation: the map of ' + CategoryNames[NamePos] + ' averages' +
            ' the picture and its flip as TNNet.GradCAM in this process: ' +
            Problem);
          if Problem = '' then ReadMap(Mirrored);
          Mirrored.FlipX();
          Problem := '';
          if not Explain(MirroredId, CategoryNames[NamePos], 'done') then
            Problem := 'not done';
          Problem := Problem + MapProblem(Mirrored, 32, 32, 2);
          Check(Problem = '', 'explanation: a mirrored picture gives the' +
            ' mirrored map of ' + CategoryNames[NamePos] + ': ' + Problem);
        end;
        Answer := Classified(LateId, SidesPng(false));
        Phases := Server.JobObject.Arrays['phases'].AsJSON;
        Check((Answer <> '') and (FirstAnswer <> '') and
          (Server.OutputOfJob().Objects['info'].Arrays['categories'].AsJSON =
          FirstAnswer) and (Pos('Loading', Phases) = 0), 'explanation: the' +
          ' model in the slot stays loaded and answers as before: ' + Phases);

        // Not averaged, not square, and only the width is above the limit.
        WideId := SmallDataset('Wide', ['red', 'blue'], 100, 24);
        WideModelId := TrainedOn(WideId, ', "batch_size": 2, "flip": false,' +
          ' "layers": [{"kind": "convolution", "filters": 2},' +
          ' {"kind": "max_pool", "size": 4}]');
        WideOutputId := Classified(WideModelId, SidesPng(false));
        Problem := '';
        if not Explain(WideOutputId, 'blue', 'done') then Problem := 'not done';
        NamePos := 1;
        ExpectMap(WideModelId, SidesPng(false), false);
        Problem := Problem + MapProblem(Expected, 32, 24, 1);
        Check(Problem = '', 'explanation: a map of 100 x 24 is averaged down to' +
          ' 32 x 24, from one view: ' + Problem);

        // The training holds the compute lane while the image is deleted.
        DeletedId := Classified(WideModelId, SidesPng(false));
        Server.Handler.Options.TestStepDelayMs := 200;
        TrainingId := Server.Submit(csWebUIClassifierTrainingPath,
          '{"dataset": "' + WideId + '", "epochs": 1, "batch_size": 2,' +
          ' "layers": []}');
        Server.Handler.Options.TestStepDelayMs := 0;
        JobId := Server.Submit(csWebUIClassifyExplanationPath, Body(DeletedId,
          'red'));
        Server.Store.Delete(csWebUIClassifyTask, DeletedId, nil);
        IsFailed := Server.WaitJob(JobId, 'failed', 60000);
        Check(IsFailed and (Server.JobObject.Get('error', '') = 'This image was' +
          ' deleted. Choose another image.') and (JobResult().Find('map') = nil),
          'explanation: an image deleted while the job waits: ' +
          Server.JobObject.Get('error', ''));
        PlainModelId := '';
        if Server.WaitJob(TrainingId, 'done', 60000) then
          PlainModelId := JobResult().Objects['classifier'].Get('id', '');
        PlainOutputId := Classified(PlainModelId, SidesPng(false));
        IsFailed := Explain(PlainOutputId, 'red', 'failed');
        Check(IsFailed and
          (Server.JobObject.Get('error', '') = 'This network has no convolution' +
          ' layer, so it cannot show where it looked.') and
          (JobResult().Find('map') = nil), 'explanation: a fully connected' +
          ' network fails with its sentence: ' + Server.JobObject.Get('error',
          ''));

        SpoilClassWeights(WideModelId);
        IsFailed := Explain(WideOutputId, 'red', 'failed');
        Check(IsFailed and (Pos('numbers that are not valid',
          Server.JobObject.Get('error', '')) > 0) and (JobResult().Find('map') =
          nil), 'explanation: a network with weights that are not a number: ' +
          Server.JobObject.Get('error', ''));

        Refusals := Server.Refusal(csWebUIClassifyExplanationPath,
          '{"output": "' + OutputId + '", "category": "red", "x": 1}') + ',' +
          Server.Refusal(csWebUIClassifyExplanationPath, '{"category": "red"}') +
          ',' + Server.Refusal(csWebUIClassifyExplanationPath,
          '{"output": 7, "category": "red"}') + ',' + Server.Refusal(
          csWebUIClassifyExplanationPath, Body('../classify', 'red')) + ',' +
          Server.Refusal(csWebUIClassifyExplanationPath, Body(
          '20990101-000000-000', 'red')) + ',' + Server.Refusal(csWebUIClassifyExplanationPath,
          '{"output": "' + OutputId + '"}') + ',' + Server.Refusal(
          csWebUIClassifyExplanationPath, Body(OutputId, 'green'));
        RecordName := IncludeTrailingPathDelimiter(Catalogue.FindById(
          WideModelId).SnapshotDir(0)) + csWebUIClassifierRecordFile;
        RenameFile(RecordName, RecordName + '.moved');
        Refusals := Refusals + ',' + Server.Refusal(
          csWebUIClassifyExplanationPath, Body(WideOutputId, 'red'));
        RenameFile(RecordName + '.moved', RecordName);
        JobId := Server.Submit('/api/unload', '');
        Server.WaitJob(JobId, 'done', 10000);
        Feature.RemoveAddedEntry(WideModelId, false, FreedBytes, Status,
          ErrorCode, ErrorText);
        Feature.RemoveAddedEntry(PlainModelId, false, FreedBytes, Status,
          ErrorCode, ErrorText);
        Refusals := Refusals + ',' + Server.Refusal(
          csWebUIClassifyExplanationPath, Body(WideOutputId, 'red'));
        Check(Refusals = '400 unknown_field,400 output_invalid,400' +
          ' output_invalid,400 output_invalid,404 unknown_output,400' +
          ' category_unknown,400 category_unknown,409 model_not_downloaded,404' +
          ' unknown_model', 'explanation: refusals (unknown field, no output,' +
          ' a number, an unsafe id, a deleted output, no class, another class,' +
          ' a model without its record, a deleted model): ' + Refusals);
        Store.Delete(WideId);
      finally
        FreeAndNil(Feature);
        Mirrored.Free;
        Expected.Free;
        Server.Handler.Options.TestStepDelayMs := 25;
      end;
    end;

  begin
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-classifiers-%d', [GetProcessID()]);
    DataDir := TempRoot;
    ClassifiersDir := TempRoot + PathDelim + csWebUIClassifiersFolder + PathDelim;
    RemoveFolderTree(TempRoot);
    ForceDirectories(TempRoot);
    StartTick := GetTickCount64();
    Picture := TNNetVolume.Create(64, 64, 3);
    Store := TWebUIDatasetStore.Create(TempRoot + PathDelim + csWebUIDatasetsFolder);
    Uploads := TWebUIUploadStore.Create(TempRoot + PathDelim + csWebUIUploadsFolder);
    Catalogue := TWebUICheckpointCatalogue.Create;
    Server := nil;
    Feature := nil;
    Reply := nil;
    try
      Catalogue.LoadFromJSONText(TestCatalogueText('', '', ''), 'test.json');
      Catalogue.LoadAddedModels(TempRoot + PathDelim + csWebUIAddedModelsFile);
      Store.LoadAll(PartialCount);
      // Two classes told apart by colour: red and blue squares on noise.
      Dataset := Store.CreateDataset('Colours', ['red', 'blue'],
        csWebUIDatasetSourceFolder, '');
      Id := Dataset.Id;
      RandSeed := 5;
      for CategoryPos := 0 to 1 do
        for PicturePos := 1 to 24 do
        begin
          for X := 0 to Picture.SizeX - 1 do
            for Y := 0 to Picture.SizeY - 1 do
            begin
              Picture[X, Y, 0] := Random(60) + 180 * (1 - CategoryPos);
              Picture[X, Y, 1] := Random(60);
              Picture[X, Y, 2] := Random(60) + 180 * CategoryPos;
            end;
          Store.AddPicture(Id, CategoryPos, wdpTraining, Picture);
        end;
      Dataset := Store.Finish(Id, 3);
      NotReadyId := Store.CreateDataset('Unfinished', ['a', 'b'],
        csWebUIDatasetSourceFolder, '').Id;

      Server := TGenerateTestServer.Create(ClientDir, DataDir, Catalogue);
      Server.Handler.AddFeature(TWebUIDatasetsFeature.Create(Store));
      Server.Handler.AddFeature(TWebUIClassifierTrainingFeature.Create(Catalogue,
        Store, DataDir));
      Server.Handler.AddFeature(TWebUINetworksFeature.Create(Store));
      Server.Handler.AddFeature(TWebUIUploadsFeature.Create(Uploads));
      Server.Handler.AddFeature(TWebUIClassifyFeature.Create(Catalogue,
        Server.Store, Uploads));
      Server.Handler.AddFeature(TWebUIClassifyExplanationFeature.Create(
        Catalogue, Server.Store));
      Server.Handler.AddFeature(TWebUIClassifierCheckFeature.Create(Catalogue,
        Store));
      Server.Handler.AddFeature(TWebUIFolderImports.Create(DataDir, Store));
      // Each batch waits 25 ms, so Stop lands inside an epoch.
      Server.Handler.Options.TestStepDelayMs := 25;
      Server.Start('image');

      Reply := ParseJSONObject(Server.Call('GET', csWebUIClassifierTrainingPath, ''));
      Check((Server.Code = 200) and (Reply <> nil) and
        (Reply.Find('defaults') is TJSONObject) and
        (Reply.Objects['defaults'].Get('optimizer', '') = 'adam') and
        (Reply.Objects['defaults'].Get('epochs', 0) = 50) and
        (Reply.Objects['defaults'].Get('batch_size', 0) = 64) and
        (Reply.Find('optimizers') is TJSONArray) and
        (Reply.Arrays['optimizers'].Count = 4) and
        SameValue(Reply.Arrays['optimizers'].Objects[3].Get('learning_rate',
        0.0), 0.0001, 1e-9) and
        Reply.Arrays['optimizers'].Objects[0].Get('uses_momentum', false) and
        (Reply.Get('input_width', 0) = 64) and
        (Reply.Get('input_side', 0) = 64) and
        (Reply.Get('input_height', 0) = 64), 'classifiers: GET' +
        ' /api/classifier-training gives the defaults, the 4 optimizers (Lion' +
        ' with its own rate, momentum only for SGD) and the default input size');
      FreeAndNil(Reply);
      NetworkChecks();

      // Refusals, each with its code; one sentence in full.
      Answer := Server.Refusal(csWebUIClassifierTrainingPath, '{"dataset": "' +
        Id + '", "path": "/etc"}') + ',' +
        Server.Refusal(csWebUIClassifierTrainingPath, '{"name": "x"}') + ',' +
        Server.Refusal(csWebUIClassifierTrainingPath,
        '{"dataset": "20200101-000000-000"}') + ',' +
        Server.Refusal(csWebUIClassifierTrainingPath, '{"dataset": "' +
        NotReadyId + '"}') + ',' + Train(', "name": " "') + ',' +
        Train(', "optimizer": "rmsprop"') + ',' + Train(', "epochs": 0') + ',' +
        Train(', "epochs": 1.5') + ',' + Train(', "learning_rate": 2') + ',' +
        Train(', "batch_size": 2000') + ',' +
        Train(', "learning_rate_decay": 0.5') + ',' + Train(', "l2_decay": -1') +
        ',' + Train(', "momentum": 1') + ',' + Train(', "flip": "yes"') + ',' +
        Train(', "batch_size": 100');
      Check(Answer = '400 unknown_field,400 dataset_missing,404' +
        ' dataset_not_found,409 dataset_not_ready,400 name_invalid,400' +
        ' optimizer_invalid,400 epochs_out_of_range,400 epochs_out_of_range,400' +
        ' learning_rate_out_of_range,400 batch_size_out_of_range,400' +
        ' learning_rate_decay_out_of_range,400 l2_decay_out_of_range,400' +
        ' momentum_out_of_range,400 flip_invalid,400 batch_size_too_large',
        'classifiers: training refusals (unknown field, no dataset, unknown and' +
        ' unfinished dataset, name, optimizer, each number, flip, a batch' +
        ' larger than the training pictures): ' + Answer);
      Reply := ParseJSONObject(Server.Call('POST', csWebUIClassifierTrainingPath,
        '{"dataset": "' + Id + '", "epochs": 0}'));
      Check((Reply <> nil) and (Reply.Find('error') is TJSONObject) and
        (Reply.Objects['error'].Get('message', '') = 'Epochs must be a whole' +
        ' number from 1 to 500. Change it in the training settings, or leave it' +
        ' empty to use the default.'), 'classifiers: an epoch count out of' +
        ' range is refused in words');
      FreeAndNil(Reply);
      Reply := ParseJSONObject(Server.Call('POST', csWebUIClassifierTrainingPath,
        '{"dataset": "' + Id + '", "learning_rate": 2}'));
      Check((Reply <> nil) and (Reply.Find('error') is TJSONObject) and
        (Pos('from 0.000001 to 1.', Reply.Objects['error'].Get('message', '')) >
        0), 'classifiers: a refusal prints a small limit as a plain decimal');
      FreeAndNil(Reply);

      // A real training: 2 epochs of batch 4.
      JobId := Server.Submit(csWebUIClassifierTrainingPath, '{"dataset": "' + Id +
        '", "name": "Colour check", "epochs": 2, "batch_size": 4,' +
        ' "learning_rate": 0.00004}');
      IsSeenProgress := false;
      IsRefusedWhileRunning := false;
      StartTick := GetTickCount64();
      repeat
        Server.WaitJob(JobId, 'running', 1);
        StateText := '';
        if Server.JobObject <> nil then
        begin
          StateText := Server.JobObject.Get('state', '');
          if (Server.JobObject.Get('step_count', 0) > 0) and
            (Pos('Epoch ', Server.JobObject.Get('detail', '')) = 1) and
            (Server.JobObject.Get('fraction', -1.0) > 0) then
            IsSeenProgress := true;
        end;
        if (StateText = 'running') and not IsRefusedWhileRunning then
        begin
          Server.Call('DELETE', csWebUIDatasetsPath + '/' + Id, '');
          IsRefusedWhileRunning := Server.Code = 409;
        end;
        Sleep(20);
      until ((StateText <> 'running') and (StateText <> 'queued')) or
        (GetTickCount64() - StartTick > 120000);
      Outcome := JobResult();
      EntryId := '';
      if (Outcome <> nil) and (Outcome.Find('classifier') is TJSONObject) then
        EntryId := Outcome.Objects['classifier'].Get('id', '');
      Epochs := nil;
      if (Outcome <> nil) and (Outcome.Find('epochs') is TJSONArray) then
        Epochs := Outcome.Arrays['epochs'];
      Check((StateText = 'done') and (Server.JobObject.Get('kind', '') =
        csWebUITrainingJobKind) and (Epochs <> nil) and (Epochs.Count >= 1) and
        (Epochs.Objects[0].Get('epoch', 0) = 1) and
        (Epochs.Objects[0].Find('held_out_accuracy') is TJSONNumber) and
        (Epochs.Objects[0].Find('training_accuracy') is TJSONNumber) and
        InRange(Epochs.Objects[0].Get('training_accuracy', -1.0), 0.0, 1.0) and
        (Epochs.Objects[0].Find('seconds') is TJSONNumber) and
        (Pos('added.trained-', EntryId) = 1) and
        (Outcome.Get('name', '') = 'Colour check') and
        not Outcome.Get('stopped', true) and (Outcome.Get('threads', 0) >= 1) and
        SameValue(Outcome.Objects['settings'].Get('learning_rate', 0.0), 0.00004,
        1e-12) and SameValue(Epochs.Objects[0].Get('learning_rate', 0.0),
        0.00004, 1e-12) and (Pos(Format('on %d of %d pictures',
        [Outcome.Get('held_out_counted', -1), Outcome.Get('held_out_pictures',
        -1)]), Outcome.Get('summary', '')) > 0),
        Format('classifiers: 2 epochs train to done with the model name, the' +
        ' per-epoch list, the unrounded rate 0.00004, the counted held-out pictures and the' +
        ' listed classifier (%s, %d ms): %s', [StateText,
        GetTickCount64() - StartTick, Server.JobObject.AsJSON]));
      Check(IsSeenProgress and IsRefusedWhileRunning, 'classifiers: while' +
        ' training the job shows batch N of M and "Epoch K of E", and the' +
        ' dataset cannot be deleted');
      FolderName := '';
      if Catalogue.FindById(EntryId) <> nil then
        FolderName := Catalogue.FindById(EntryId).Sources[0].TrainedFolderName;
      Listing := FolderNames(ClassifiersDir + FolderName);
      Check((FolderName <> '') and (Listing = csWebUIClassifierCategoriesFile +
        ',' + csWebUIClassifierModelFile + ',' + csWebUIClassifierRecordFile) and
        (FolderNames(ClassifiersDir) = FolderName), 'classifiers: the folder' +
        ' holds the network, the class names and the training record, and' +
        ' nothing else is left: ' + FolderNames(ClassifiersDir) + ' / ' + Listing);
      Loaded := nil;
      try
        try
          Loaded := LoadTrainedClassifier(ClassifiersDir + FolderName,
            CategoryNames);
        except
          on E: Exception do Answer := E.Message;
        end;
        Check((Loaded <> nil) and (Length(CategoryNames) = 2) and
          (CategoryNames[1] = 'blue'), 'classifiers: LoadTrainedClassifier' +
          ' reads the network and the class names back');
      finally
        Loaded.Free;
      end;
      Reply := ParseJSONObject(Server.Call('GET', '/api/checkpoints/' + EntryId,
        ''));
      Check((Server.Code = 200) and (Reply <> nil) and
        (Reply.Find('checkpoint') is TJSONObject) and
        Reply.Objects['checkpoint'].Get('trained_by_user', false) and
        Reply.Objects['checkpoint'].Get('added_by_user', false) and
        (Reply.Objects['checkpoint'].Get('task', '') = 'classify') and
        (Reply.Objects['checkpoint'].Get('state', '') = 'on_disk'),
        'classifiers: the classifier is listed as task classify, trained_by_user' +
        ' and on disk');
      FreeAndNil(Reply);
      Check((Server.Refusal('/api/checkpoints/' + EntryId + '/download', '') =
        '409 trained_by_user'), 'classifiers: a trained classifier has nothing' +
        ' to download');
      Reply := ParseJSONObject(Server.Call('DELETE', '/api/checkpoints/' +
        EntryId, ''));
      Check((Server.Code = 409) and (Reply <> nil) and
        (Reply.Objects['error'].Get('code', '') = 'trained_by_user'),
        'classifiers: DELETE of its files is refused (remove it instead)');
      FreeAndNil(Reply);

      // Stop after the first epoch keeps that epoch's network.
      JobId := Server.Submit(csWebUIClassifierTrainingPath, '{"dataset": "' + Id +
        '", "epochs": 5, "batch_size": 4, "optimizer": "sgd", "layers": ' +
        csHandBuiltLayers + '}');
      if WaitEpochs(1) then
        Server.Call('POST', '/api/jobs/' + IntToStr(JobId) + '/cancel', '');
      Server.WaitJob(JobId, 'cancelled', 60000);
      Outcome := JobResult();
      Check((Server.JobObject <> nil) and
        (Server.JobObject.Get('state', '') = 'cancelled') and (Outcome <> nil) and
        Outcome.Get('stopped', false) and
        (Outcome.Find('classifier') is TJSONObject) and
        (Outcome.Arrays['epochs'].Count < 5) and
        (Pos('Stopped after ', Outcome.Get('summary', '')) = 1) and
        SameValue(Outcome.Objects['settings'].Get('momentum', 0.0), 0.9, 1e-6),
        'classifiers: Stop after the first epoch keeps the network of an ended' +
        ' epoch and says so: ' + Outcome.Get('summary', ''));

      // A Stop once the last epoch ended is too late: the job is done.
      // ... with a network built by hand; the classify checks load it.
      JobId := Server.Submit(csWebUIClassifierTrainingPath, '{"dataset": "' + Id +
        '", "name": "Colour late stop", "epochs": 1, "batch_size": 4,' +
        ' "layers": ' + csHandBuiltLayers + '}');
      if WaitEpochs(1) then
        Server.Call('POST', '/api/jobs/' + IntToStr(JobId) + '/cancel', '');
      Server.WaitJob(JobId, 'done', 60000);
      Outcome := JobResult();
      Check((Server.JobObject <> nil) and
        (Server.JobObject.Get('state', '') = 'done') and (Outcome <> nil) and
        not Outcome.Get('stopped', true) and
        (Pos('Trained 1 epoch.', Outcome.Get('summary', '')) = 1),
        'classifiers: a Stop after the last epoch ended leaves the job done' +
        ' and complete: ' + Outcome.Get('summary', ''));
      LateId := '';
      if (Outcome <> nil) and (Outcome.Find('classifier') is TJSONObject) then
        LateId := Outcome.Objects['classifier'].Get('id', '');
      if LateId <> '' then HandBuiltRecordCheck(LateId, Outcome);
      if LateId <> '' then TrainingDetailsChecks();
      // The classify checks reuse this run's two trained classifiers.
      if LateId <> '' then ClassifyChecks()
      else Check(false, 'classify: no trained classifier to classify with');
      if LateId <> '' then ClassifierCheckChecks();
      if LateId <> '' then ExplanationChecks();
      CheckTrainingSizes();
      ContinuedId := '';
      ChainId := '';
      if LateId <> '' then ContinueChecks();
      if LateId <> '' then
      begin
        Feature := TWebUICheckpointFeature.Create(Catalogue);
        Feature.Handler := Server.Handler;
        Feature.RemoveAddedEntry(LateId, false, FreedBytes, Status, ErrorCode,
          ErrorText);
        // The record is self-contained: its start deleted, it still lists and
        // is offered to train more.
        if ContinuedId <> '' then
        begin
          Reply := ParseJSONObject(Server.Call('GET', '/api/checkpoints/' +
            ContinuedId, ''));
          Answer := Server.Call('GET', csWebUIClassifierTrainingPath +
            '?start_from=' + ContinuedId, '');
          Check((Catalogue.FindById(LateId) = nil) and (Reply <> nil) and
            (Reply.Objects['checkpoint'].Get('state', '') = 'on_disk') and
            (Reply.Objects['checkpoint'].Find('classifier') is TJSONObject) and
            (Server.Code = 200) and (Pos('"id" : "' + Id + '"', Answer) > 0),
            'classifiers: a continued model whose start was deleted still lists' +
            ' and is offered its dataset: ' + Answer);
          FreeAndNil(Reply);
          Feature.RemoveAddedEntry(ContinuedId, false, FreedBytes, Status,
            ErrorCode, ErrorText);
          if ChainId <> '' then
            Feature.RemoveAddedEntry(ChainId, false, FreedBytes, Status,
              ErrorCode, ErrorText);
        end;
        FreeAndNil(Feature);
      end;

      // Stop inside the first epoch keeps nothing; 200 ms a batch leaves
      // about 2 s between the first batch and the epoch's end.
      Server.Handler.Options.TestStepDelayMs := 200;
      JobId := Server.Submit(csWebUIClassifierTrainingPath, '{"dataset": "' + Id +
        '", "epochs": 5, "batch_size": 4}');
      Server.Handler.Options.TestStepDelayMs := 25;
      StartTick := GetTickCount64();
      repeat
        Server.WaitJob(JobId, 'running', 1);
        Sleep(5);
      until ((Server.JobObject <> nil) and
        (Server.JobObject.Get('step', 0) >= 1)) or
        (GetTickCount64() - StartTick > 30000);
      DetailText := '';
      if Server.JobObject <> nil then
        DetailText := Server.JobObject.Get('detail', '');
      Server.Call('POST', '/api/jobs/' + IntToStr(JobId) + '/cancel', '');
      Server.WaitJob(JobId, 'cancelled', 60000);
      Outcome := JobResult();
      Check((Pos('Epoch 1 of', DetailText) = 1) and (Server.JobObject <> nil) and
        (Server.JobObject.Get('state', '') = 'cancelled') and (Outcome <> nil) and
        Outcome.Get('stopped', false) and
        (Outcome.Find('classifier') is TJSONNull) and
        (Outcome.Arrays['epochs'].Count = 0) and
        (Pos(csWebUIPartialClassifierExtension, FolderNames(ClassifiersDir)) = 0),
        'classifiers: Stop inside the first epoch keeps nothing and leaves no' +
        ' partial folder: ' + DetailText + ' / ' + FolderNames(ClassifiersDir));

      // Rename, then remove: the folder goes with the entry.
      Check((Catalogue.RenameUserEntry(EntryId, 'Colours 2') <> nil) and
        (Catalogue.FindById(EntryId).Name = 'Colours 2'), 'classifiers: a' +
        ' trained classifier is renamed like an added model');
      Feature := TWebUICheckpointFeature.Create(Catalogue);
      Feature.Handler := Server.Handler;
      Check(not Feature.RemoveAddedEntry(EntryId, true, FreedBytes, Status,
        ErrorCode, ErrorText) and (ErrorCode = 'trained_by_user') and
        DirectoryExists(ClassifiersDir + FolderName), 'classifiers: remove with' +
        ' keep_files is refused: ' + ErrorText);
      Check(Feature.RemoveAddedEntry(EntryId, false, FreedBytes, Status,
        ErrorCode, ErrorText) and (FreedBytes > 0) and
        not DirectoryExists(ClassifiersDir + FolderName) and
        (Catalogue.FindById(EntryId) = nil), 'classifiers: remove unlists the' +
        ' classifier and deletes its folder: ' + ErrorText);

      // A restart lists the kept classifier and deletes a partial folder and
      // an unlisted trained one, not a folder of another name.
      ForceDirectories(ClassifiersDir + '20200101-000000-000' +
        csWebUIPartialClassifierExtension);
      ForceDirectories(ClassifiersDir + '20200101-000000-001');
      ForceDirectories(ClassifiersDir + 'mine');
      Restarted := TWebUICheckpointCatalogue.Create;
      try
        Restarted.LoadFromJSONText(TestCatalogueText('', '', ''), 'test.json');
        Answer := Restarted.LoadAddedModels(TempRoot + PathDelim +
          csWebUIAddedModelsFile);
        RemoveUnusedClassifierFolders(DataDir, Restarted, PartialCount,
          UnlistedCount);
        Check((PartialCount = 1) and (UnlistedCount = 1) and
          DirectoryExists(ClassifiersDir + 'mine') and
          (Restarted.Count() = Catalogue.Count()) and
          (Restarted.Entries()[Restarted.Count() - 1].IsTrainedByUser()) and
          DirectoryExists(ClassifiersDir + Restarted.Entries()[
          Restarted.Count() - 1].Sources[0].TrainedFolderName),
          'classifiers: a restart lists the trained classifier again and' +
          ' deletes a partial training folder and an unlisted trained one: ' +
          FolderNames(ClassifiersDir) + ' / ' + Answer);
      finally
        Restarted.Free;
      end;
      Server.Call('DELETE', csWebUIDatasetsPath + '/' + Id, '');
      Check(Server.Code = 200, 'classifiers: the dataset can be deleted once' +
        ' no training holds it');
    finally
      Reply.Free;
      Feature.Free;
      Server.Free;
      Uploads.Free;
      Store.Free;
      Catalogue.Free;
      Picture.Free;
      RemoveFolderTree(TempRoot);
    end;
  end;

  procedure HubDatasetChecks(const ClientDir: string);
  var
    Store: TWebUIDatasetStore;
    HubFeature: TWebUIHubDatasetsFeature;
    Catalogue: TWebUICheckpointCatalogue;
    Server: TGenerateTestServer;
    FakeHub: TFakeHubThread;
    Reply, Facts, Source: TJSONObject;
    Dataset: TWebUIDataset;
    TempRoot, HubURL, Answer, Expected, Id, Folder, Names, State,
      LongName: string;
    JobId, CountBefore, NamePos, HubPort: integer;
    StartTick: QWord;
    IsSized: boolean;
    SafeNames: TStringArray;

    // POST look-up of DatasetText (and Config); Facts is the reply's "dataset".
    procedure LookUp(const DatasetText, Config: string;
      const Path: string = csWebUIHubLookUpPath);
    var
      Body: string;
    begin
      FreeAndNil(Reply);
      Facts := nil;
      Body := '{"dataset": "' + DatasetText + '"';
      if Config <> '' then Body := Body + ', "config": "' + Config + '"';
      Reply := ParseJSONObject(Server.Call('POST', Path, Body + '}'));
      if (Server.Code = 200) and (Reply <> nil) and
        (Reply.Find('dataset') is TJSONObject) then
        Facts := Reply.Objects['dataset'];
    end;

    function JSONText(Data: TJSONData): string;
    begin
      if Data = nil then Result := 'nil' else Result := Data.AsJSON;
    end;

    // "<status> <code>" of a look-up of DatasetText.
    function LookUpRefusal(const DatasetText: string): string;
    begin
      Result := Server.Refusal(csWebUIHubLookUpPath, '{"dataset": "' +
        DatasetText + '"}');
    end;

    // The download's job state after it ended (10 s at most), its error in Answer.
    function DownloadState(const Body: string): string;
    begin
      Result := '';
      Answer := '';
      JobId := Server.Submit(csWebUIHubDownloadPath, Body);
      if JobId < 0 then exit;
      Server.WaitJob(JobId, 'done', 10000);
      if Server.JobObject <> nil then
      begin
        Result := Server.JobObject.Get('state', '');
        Answer := Server.JobObject.Get('error', '');
      end;
    end;

    // The /filter pages the fake viewer served of Dataset (as encoded) whose
    // address holds Part.
    function ServedFilterPages(const Dataset, Part: string): integer;
    var
      PathPos: integer;
      Path: string;
    begin
      Result := 0;
      FakeHub.FLock.Enter;
      try
        for PathPos := 0 to FakeHub.FServedPaths.Count - 1 do
        begin
          Path := FakeHub.FServedPaths[PathPos];
          if (Pos('/datasets-server.huggingface.co/filter?dataset=' + Dataset +
            '&', Path) > 0) and (Pos(Part, Path) > 0) then Inc(Result);
        end;
      finally
        FakeHub.FLock.Leave;
      end;
    end;

    // "<width>x<height>" of a PNG, '' when it cannot be read.
    function PictureSize(const FileName: string): string;
    var
      Image: TFPMemoryImage;
    begin
      Result := '';
      Image := TFPMemoryImage.Create(1, 1);
      try
        try
          Image.LoadFromFile(FileName);
          Result := Format('%dx%d', [Image.Width, Image.Height]);
        except
          Result := '';
        end;
      finally
        Image.Free;
      end;
    end;

    // The dataset id the last job named, '' when none.
    function JobDatasetId(): string;
    begin
      Result := '';
      if (Server.JobObject <> nil) and
        (Server.JobObject.FindPath('result.dataset') is TJSONObject) then
        Result := Server.JobObject.Objects['result'].Objects['dataset'].Get('id', '');
    end;

  begin
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-hub-datasets-%d', [GetProcessID()]);
    LongName := StringOfChar('l', 90);
    RemoveFolderTree(TempRoot);
    ForceDirectories(TempRoot);
    Store := TWebUIDatasetStore.Create(TempRoot + PathDelim + csWebUIDatasetsFolder);
    Catalogue := TWebUICheckpointCatalogue.Create;
    HubPort := FindFreeLoopbackPort();
    FakeHub := TFakeHubThread.Create(HubPort);
    HubURL := Format('http://127.0.0.1:%d', [HubPort]);
    FakeHub.Start;
    Server := nil;
    Reply := nil;
    try
      Catalogue.LoadFromJSONText(TestCatalogueText('', '', ''), 'test.json');
      Store.LoadAll(NamePos);
      Server := TGenerateTestServer.Create(ClientDir, TempRoot, Catalogue);
      Server.Handler.AddFeature(TWebUIDatasetsFeature.Create(Store));
      HubFeature := TWebUIHubDatasetsFeature.Create(Store, HubURL);
      HubFeature.TestPictureWorkers := 4;
      Server.Handler.AddFeature(HubFeature);
      Server.Handler.AddFeature(TWebUIDatasetCatalogueFeature.Create(TempRoot, HubURL));
      Server.Start('image');

      LookUp('hubdata/corpora', '', '/api/dataset-hub/look-up');
      Check((Facts <> nil) and (Facts.Get('config', '') = 'talk')
        and (Facts.Get('kind', '') = 'chat')
        and (Facts.Get('file_count', 0) = 1) and (Facts.Get('download_bytes', 0) = 3),
        'hub datasets: the default config limits the wildcard to one directory');
      LookUp('hubdata/corpora', 'books', '/api/dataset-hub/look-up');
      Check((Facts <> nil) and (Facts.Get('kind', '') = 'text')
        and (Facts.Get('download_bytes', 0) = 20),
        'hub datasets: an explicit config uses its own directory and features');
      Check(Server.Refusal('/api/dataset-hub/look-up',
        '{"dataset":"https://huggingface.co/datasets/hubdata/corpora/tree/v1"}') =
        '400 revision_not_current', 'hub datasets: refuse stale corpus revisions');
      JobId := Server.Submit('/api/dataset-hub/download',
        '{"dataset":"hubdata/corpora","config":"talk","kind":"chat","name":"Talk",' +
        '"revision":"' + csFakeRevision + '"}');
      Check((JobId >= 0) and Server.WaitJob(JobId, 'done', 10000) and
        (Server.JobObject.FindPath('result.import_id') <> nil),
        'hub datasets: the corpus job publishes an import');
      JobId := Server.Submit('/api/dataset-hub/download',
        '{"dataset":"hubdata/corpora","config":"books","kind":"text","name":"Books",' +
        '"revision":"' + csFakeRevision + '"}');
      Check((JobId >= 0) and Server.WaitJob(JobId, 'failed', 10000) and
        (Server.JobObject.FindPath('result.import_id') = nil) and
        not DirectoryExists(DatasetImportsRoot(TempRoot) + PathDelim + 'hub.partial'),
        'hub datasets: a short file fails the job and leaves no partial folder');

      // A good dataset: the facts the page needs.
      LookUp('https://huggingface.co/datasets/hubdata/colours/viewer/default/train', '');
      Check((Facts <> nil) and (Facts.Get('dataset', '') = 'hubdata/Colours') and
        (Facts.Get('revision', '') = csFakeRevision) and
        (Facts.Get('licence_tag', '') = 'mit') and
        (Facts.Get('config', '') = 'default') and
        (Facts.Get('image_column', '') = 'image') and
        (Facts.Get('column', '') = 'label') and
        (Facts.FindPath('parts.training').AsString = 'train') and
        (Facts.FindPath('parts.held_out').AsString = 'test') and
        (Facts.Arrays['choices'].Count = 0) and
        (Facts.Arrays['columns'].Objects[0].Arrays['categories'].AsJSON =
        '[{ "name" : "red", "training" : 3, "held_out" : 1 }, { "name" :' +
        ' "blue", "training" : 2, "held_out" : 1 }]') and
        (Facts.Arrays['columns'].Objects[0].Get('training_pictures', 0) = 5) and
        (Facts.Arrays['columns'].Objects[0].Get('held_out_pictures', 0) = 2),
        'hub datasets: the look-up of a viewer address gives the hub''s' +
        ' spelling, the pinned revision, licence, config, columns, parts and' +
        ' per-class counts: ' + JSONText(Facts));

      // Refusals with their codes.
      Answer := LookUpRefusal('hubdata/absent') + ',' +
        LookUpRefusal('hubdata/script') + ',' + LookUpRefusal('hubdata/noimage') +
        ',' + LookUpRefusal('hubdata/nolabel') + ',' + LookUpRefusal('hubdata/one') +
        ',' + LookUpRefusal('hubdata/many') + ',' + LookUpRefusal('hubdata/noviewer') +
        ',' + LookUpRefusal('hubdata/old') + ',' + LookUpRefusal('hubdata/big') +
        ',' + LookUpRefusal('hubdata/partial') + ',' +
        LookUpRefusal('https://huggingface.co/hubdata/colours') + ',' +
        LookUpRefusal('https://huggingface.co/datasets/hubdata/colours/tree/v1') +
        ',' + LookUpRefusal('hubdata/foreignprobe') + ',' +
        Server.Refusal(csWebUIHubLookUpPath, '{"dataset": "hubdata/colours",' +
        ' "path": "x"}');
      Expected := '404 dataset_not_found,422 viewer_unavailable,422' +
        ' no_picture_column,422 no_category_column,422 category_count,422' +
        ' category_count,422 viewer_unavailable,404 dataset_renamed,422' +
        ' rows_too_large,422 dataset_partial,400 invalid_dataset,400' +
        ' revision_not_current,502 hub_error,400 unknown_field';
      Check(Answer = Expected, 'hub datasets: look-up refusals (not found or' +
        ' private or gated, a script dataset, no picture column, no class' +
        ' column, 1 and 1,001 classes, viewer off, renamed, rows too large,' +
        ' partial, a model address, an old revision, a picture link on another' +
        ' host, an unknown field): ' + Answer);
      Answer := Server.Call('POST', csWebUIHubLookUpPath,
        '{"dataset": "hubdata/old"}') + Server.Call('POST', csWebUIHubLookUpPath,
        '{"dataset": "hubdata/absent"}') + Server.Call('POST', csWebUIHubLookUpPath,
        '{"dataset": "hubdata/script"}');
      Check((Pos('hubdata/old has been renamed on Hugging Face to hubdata/new.',
        Answer) > 0) and (Pos('hubdata/absent was not found, or it is private or' +
        ' gated; this program reads only public datasets without a token.',
        Answer) > 0) and (Pos('Hugging Face cannot show hubdata/script as rows' +
        ' (ConfigNamesError), so this program cannot read it.', Answer) > 0),
        'hub datasets: the renamed, not found and script refusals in words, the' +
        ' new name from the hub''s redirect: ' + Answer);

      // Several configs, several class columns, only a train split.
      LookUp('hubdata/configs', '');
      Check((Facts <> nil) and (Facts.Find('config') is TJSONNull) and
        (Facts.Arrays['configs'].AsJSON = '["a", "b"]') and
        (Facts.Arrays['choices'].AsJSON = '["config"]') and
        (Facts.Arrays['columns'].Count = 0), 'hub datasets: with several' +
        ' configs the look-up lists them and asks for one');
      LookUp('hubdata/configs', 'a');
      Check((Facts <> nil) and (Facts.Get('config', '') = 'a') and
        (Facts.Arrays['choices'].AsJSON = '["column"]') and
        (Facts.Arrays['columns'].Count = 2) and
        (Facts.FindPath('parts.held_out').AsString = 'validation') and
        (Facts.Arrays['columns'].Objects[0].Arrays['categories'].Objects[0].Find(
        'training') is TJSONNull), 'hub datasets: config a has two class' +
        ' columns to choose from, validation as the held-out part and no counts');
      LookUp('hubdata/configs', 'b');
      Check((Facts <> nil) and (Facts.FindPath('parts.held_out') is TJSONNull) and
        (Facts.Arrays['choices'].Count = 0), 'hub datasets: config b has only' +
        ' a train split, so the store makes its own held-out share');

      // Hostile class names become names the store takes.
      LookUp('hubdata/hostile', '');
      Names := '';
      if Facts <> nil then
        Names := Facts.Arrays['columns'].Objects[0].Arrays['categories'].AsJSON;
      SafeNames := DatasetCategoryNames(['  ', 'a'#7'b', StringOfChar('x', 150),
        'dup', 'dup', '../..', 'a'#$E2#$80#$AE'b']);
      Dataset := Store.CreateDataset('Hostile', SafeNames,
        csWebUIDatasetSourceHuggingFace, 'hubdata/hostile');
      Check((Length(SafeNames) = 7) and (SafeNames[0] = 'class 1') and
        (SafeNames[1] = 'class 2') and (SafeNames[2] = StringOfChar('x', 100)) and
        (SafeNames[3] = 'dup') and (SafeNames[4] = 'dup (2)') and
        (SafeNames[5] = '../..') and (SafeNames[6] = 'class 7') and
        (Pos('"class 1"', Names) > 0) and (Pos('"dup (2)"', Names) > 0) and
        (Pos('"class 7"', Names) > 0) and (Dataset.Id <> '') and
        DirectoryExists(Store.PartFolder(Dataset.Id, wdpTraining)),
        'hub datasets: empty, control-character, too long, repeated and' +
        ' text-direction class names are made names the store takes; "../.."' +
        ' stays data: ' + Names);
      Store.Delete(Dataset.Id);

      // Download refusals before any job.
      Answer := Server.Refusal(csWebUIHubDownloadPath,
        '{"dataset": "hubdata/configs"}') + ',' + Server.Refusal(
        csWebUIHubDownloadPath, '{"dataset": "hubdata/configs", "config": "a"}') +
        ',' + Server.Refusal(csWebUIHubDownloadPath, '{"dataset":' +
        ' "hubdata/colours", "training_per_category": 0}') + ',' +
        Server.Refusal(csWebUIHubDownloadPath, '{"dataset": "hubdata/huge",' +
        ' "training_per_category": "all"}') + ',' + Server.Refusal(
        csWebUIHubDownloadPath, '{"dataset": "hubdata/colours", "revision":' +
        ' "c3c3"}') + ',' + Server.Refusal(csWebUIHubDownloadPath, '{"dataset":' +
        ' "hubdata/configs", "config": "b", "held_out_per_category": 5}') + ',' +
        Server.Refusal(csWebUIHubDownloadPath, '{"dataset": "hubdata/configs",' +
        ' "config": "a", "column": "fine_label", "training_per_category":' +
        ' "all"}');
      Check(Answer = '400 config_missing,400 column_missing,400' +
        ' per_category_invalid,400 too_many_pictures,409 dataset_changed,400' +
        ' per_category_invalid,400 counts_unknown', 'hub datasets: download' +
        ' refusals (no config, no column, a cap of 0, over 120,000 pictures, a' +
        ' changed revision, a held-out cap without a test part, "all" without' +
        ' counts): ' + Answer);

      // A download into the store.
      State := DownloadState('{"dataset": "hubdata/colours", "revision": "' +
        csFakeRevision + '", "training_per_category": 2,' +
        ' "held_out_per_category": "all", "name": "Colours"}');
      Answer := State + ' ' + Answer;
      Id := JobDatasetId();
      FreeAndNil(Reply);
      Reply := ParseJSONObject(Server.Call('GET', csWebUIDatasetsPath + '/' + Id, ''));
      Source := nil;
      if (Reply <> nil) and (Reply.FindPath('dataset.source') is TJSONObject) then
        Source := TJSONObject(Reply.FindPath('dataset.source'));
      Folder := Store.PartFolder(Id, wdpTraining) + '000';
      // The viewer sent the second red picture before the first.
      IsSized := (PictureSize(Folder + PathDelim + '000001.png') = '80x80') and
        (PictureSize(Folder + PathDelim + '000002.png') = '80x40') and
        (PictureSize(Store.PartFolder(Id, wdpTraining) + '001' + PathDelim +
        '000001.png') = '32x24') and
        (PictureSize(Store.PartFolder(Id, wdpHeldOut) + '001' + PathDelim +
        '000003.png') = '32x24');
      Check((State = 'done') and (Id <> '') and (Source <> nil) and
        (Reply.FindPath('dataset.state').AsString = 'ready') and
        (Reply.FindPath('dataset.resolution.kind').AsString = 'mixed') and
        (Reply.FindPath('dataset.resolution.min_width').AsInteger = 32) and
        (Reply.FindPath('dataset.resolution.max_width').AsInteger = 80) and
        (Reply.FindPath('dataset.categories').AsJSON = '[{ "name" : "red",' +
        ' "folder" : "000", "training" : 2, "held_out" : 1 }, { "name" : "blue",' +
        ' "folder" : "001", "training" : 2, "held_out" : 1 }]') and
        (Source.Get('kind', '') = 'huggingface') and
        (Source.Get('address', '') = 'hubdata/Colours') and
        (Source.Get('config', '') = 'default') and
        (Source.Get('column', '') = 'label') and
        (Source.Get('revision', '') = csFakeRevision) and
        (Source.Get('training_per_category', 0) = 2) and
        (Source.Get('held_out_per_category', '') = 'all') and
        (Source.Get('licence', '') = 'mit') and
        (FilesIn(Folder, '.png') = '000001.png,000002.png') and
        (FilesIn(Store.PartFolder(Id, wdpHeldOut) + '001', '.png') = '000003.png')
        and IsSized and (Server.JobObject.Get('kind', '') = 'dataset_download') and
        (Server.JobObject.Get('lane', '') = 'download') and
        (Server.JobObject.Get('title', '') = 'Download Colours') and
        (Server.JobObject.FindPath('result.pictures_saved').AsInteger = 6) and
        (Server.JobObject.FindPath('result.rows_pages').AsInteger = 2) and
        (Server.JobObject.FindPath('result.filter_pages').AsInteger = 0) and
        (Server.JobObject.FindPath('result.pictures_fetched').AsInteger = 6) and
        (Server.JobObject.FindPath('result.requests').AsInteger = 8) and
        (Server.JobObject.FindPath('result.retries').AsInteger = 0) and
        (Server.JobObject.FindPath('result.error_code') is TJSONNull),
        'hub datasets: a download reads one /rows page per part (no /filter),' +
        ' writes 2 training and 1 test picture per class at original size in' +
        ' row order despite reversed red replies, and the source (name, config, column, revision,' +
        ' caps, licence) in the record (a class numbers its pictures across' +
        ' both parts): ' + FilesIn(Folder, '.png') + ' ' + FilesIn(
        Store.PartFolder(Id, wdpHeldOut) + '001', '.png') + ' ' + BoolToStr(
        IsSized, 'sized', 'not sized') + ' ' + Answer + ' ' + JSONText(Reply) + ' ' +
        JSONText(Server.JobObject));

      State := DownloadState('{"dataset":"hubdata/replacements","training_per_category":2}');
      Id := JobDatasetId();
      Check((State = 'done') and
        (Server.JobObject.FindPath('result.pictures_saved').AsInteger = 6) and
        (Server.JobObject.FindPath('result.pictures_fetched').AsInteger = 7) and
        (Server.JobObject.FindPath('result.pictures_skipped').AsInteger = 1) and
        (Pos('skipped 1 row without', Server.JobObject.FindPath('result.summary').AsString) > 0) and
        (Server.JobObject.FindPath('result.filter_pages').AsInteger = 0),
        'hub datasets: the job ignores a duplicate with a different signature' +
        ' in the first batch and revisits the last red row when the decoder' +
        ' refuses the preceding picture: ' + JSONText(Server.JobObject));
      Store.Delete(Id);

      HubFeature.TestPictureWorkers := 1;
      State := DownloadState('{"dataset":"hubdata/serial"}');
      Id := JobDatasetId();
      Check((State = 'done') and
        (Server.JobObject.FindPath('result.rows_pages').AsInteger = 3) and
        (Server.JobObject.FindPath('result.pictures_fetched').AsInteger = 8) and
        (Server.JobObject.FindPath('result.pictures_saved').AsInteger = 7),
        'hub datasets: one worker sees just one 403 before refreshing the page: ' +
        JSONText(Server.JobObject));
      Store.Delete(Id);

      HubFeature.TestPictureWorkers := 5;
      State := DownloadState('{"dataset":"hubdata/wide"}');
      Id := JobDatasetId();
      Check((State = 'done') and
        (Server.JobObject.FindPath('result.pictures_fetched').AsInteger = 7) and
        (Server.JobObject.FindPath('result.pictures_saved').AsInteger = 7) and
        Store.Find(Id, Dataset) and (Dataset.Resolution.MaxWidth = 1301) and
        (Dataset.Resolution.MinHeight = 11) and (Dataset.Resolution.Landscape = 5),
        'hub datasets: five workers fetch all five training pictures' +
        ' concurrently and keep 1301 x 11 pixels: ' + JSONText(Server.JobObject));
      Store.Delete(Id);
      HubFeature.TestPictureWorkers := 4;

      State := DownloadState('{"dataset":"hubdata/expired","training_per_category":2}');
      Id := JobDatasetId();
      Check((State = 'done') and
        (Server.JobObject.FindPath('result.rows_pages').AsInteger = 3) and
        (Server.JobObject.FindPath('result.pictures_fetched').AsInteger = 10) and
        (Server.JobObject.FindPath('result.pictures_saved').AsInteger = 6) and
        (Server.JobObject.FindPath('result.requests').AsInteger = 13) and
        (Server.JobObject.FindPath('result.retries').AsInteger = 0),
        'hub datasets: a 403 on all four pictures, including the first, costs' +
        ' one page refresh with fresh signatures: ' + JSONText(Server.JobObject));
      Store.Delete(Id);

      CountBefore := Store.Count();
      State := DownloadState('{"dataset":"hubdata/denied","training_per_category":2}');
      Id := JobDatasetId();
      Check((State = 'failed') and
        (Server.JobObject.FindPath('result.error_code').AsString = 'hub_error') and
        (Server.JobObject.FindPath('result.rows_pages').AsInteger = 2) and
        (Server.JobObject.FindPath('result.pictures_fetched').AsInteger = 7) and
        (Server.JobObject.FindPath('result.pictures_saved').AsInteger = 2) and
        (Store.Count() = CountBefore) and (Id <> '') and
        not DirectoryExists(Store.DatasetsDir + Id),
        'hub datasets: a later row still returns 403 after the shared refresh.' +
        ' The job fails and removes both saved pictures: ' + JSONText(Server.JobObject));

      FakeHub.FBatchReady.ResetEvent;
      State := DownloadState('{"dataset":"hubdata/busy","training_per_category":2}');
      Id := JobDatasetId();
      Check((State = 'done') and
        (Server.JobObject.FindPath('result.retries').AsInteger = 4) and
        (Server.JobObject.FindPath('result.requests').AsInteger = 12) and
        (Server.JobObject.FindPath('result.pictures_fetched').AsInteger = 6) and
        (Server.JobObject.FindPath('result.pictures_saved').AsInteger = 6) and
        (Server.JobObject.FindPath('result.seconds_waited').AsFloat >= 1) and
        (Server.JobObject.FindPath('result.seconds_waited').AsFloat < 2),
        'hub datasets: four concurrent 429 replies share a one-second wait' +
        ' and each counts as a retry: ' + JSONText(Server.JobObject));
      Store.Delete(Id);

      // A split ordered by class: the /rows page holds only red, /filter
      // tops up blue with a short page.
      HubFeature.TestPictureWorkers := 0;  // Use the server's CPU count.
      State := DownloadState('{"dataset": "hubdata/sorted",' +
        ' "training_per_category": 2, "held_out_per_category": 1}');
      Id := JobDatasetId();
      Check((State = 'done') and (Server.JobObject <> nil) and
        (Server.JobObject.FindPath('result.rows_pages').AsInteger = 2) and
        (Server.JobObject.FindPath('result.filter_pages').AsInteger = 2) and
        (Server.JobObject.FindPath('result.pictures_fetched').AsInteger = 6) and
        (Server.JobObject.FindPath('result.pictures_skipped').AsInteger = 0) and
        (FilesIn(Store.PartFolder(Id, wdpTraining) + '001', '.png') =
        '000001.png,000002.png') and (ServedFilterPages('hubdata%2Fsorted',
        '&length=7') = 1) and (ServedFilterPages('hubdata%2Fsorted',
        '&length=6') = 1), 'hub datasets: with a split ordered by class, the' +
        ' class the /rows page missed is topped up by one /filter page per part' +
        ' asking only for the pictures still wanted + 5 rows: ' + Answer + ' ' +
        JSONText(Server.JobObject));
      Store.Delete(Id);

      // A long hub name: the suggested and default dataset name are cut to 80.
      LookUp('hubdata/' + LongName, '');
      State := DownloadState('{"dataset": "hubdata/' + LongName + '",' +
        ' "training_per_category": 1}');
      Id := JobDatasetId();
      Check((Facts <> nil) and (Facts.Get('suggested_name', '') =
        StringOfChar('l', 80)) and (State = 'done') and (Server.JobObject <> nil)
        and (Server.JobObject.FindPath('result.dataset.name').AsString =
        StringOfChar('l', 80)), 'hub datasets: a 90-character hub name gives an' +
        ' 80-character suggested and default dataset name: ' + Answer);
      Store.Delete(Id);

      // The fifth picture asks for a 30-second pause after four saves.
      HubFeature.TestPictureWorkers := 4;
      CountBefore := Store.Count();
      JobId := Server.Submit(csWebUIHubDownloadPath, '{"dataset": "hubdata/slow",' +
        ' "training_per_category": 10}');
      StartTick := GetTickCount64();
      repeat
        Server.WaitJob(JobId, 'never', 30);
        if (Server.JobObject <> nil) and
          (Pos('trying again in 30 s', Server.JobObject.Get('detail', '')) > 0) then
          break;
      until GetTickCount64() - StartTick > 10000;
      Id := JobDatasetId();
      Server.Call('POST', '/api/jobs/' + IntToStr(JobId) + '/cancel', '');
      Server.WaitJob(JobId, 'cancelled', 10000);
      Check((Server.JobObject <> nil) and
        (Server.JobObject.Get('state', '') = 'cancelled') and (Id <> '') and
        (Server.JobObject.FindPath('result.stopped').AsBoolean) and
        (Server.JobObject.FindPath('result.retries').AsInteger = 1) and
        (Server.JobObject.FindPath('result.seconds_waited').AsFloat < 30) and
        (Server.JobObject.FindPath('result.pictures_saved').AsInteger = 4) and
        (Store.Count() = CountBefore) and not DirectoryExists(
        Store.DatasetsDir + Id), 'hub datasets: Stop interrupts the shared' +
        ' retry wait and deletes the partial dataset: ' + JSONText(Server.JobObject));

      // A revision change, and a picture link on another host, stop the download.
      CountBefore := Store.Count();
      State := DownloadState('{"dataset": "hubdata/shifty"}');
      Answer := State + ' ' + Answer;
      Id := JobDatasetId();
      Check((Pos('failed hubdata/shifty changed on Hugging Face since the' +
        ' look-up; look it up again.', Answer) = 1) and
        (Server.JobObject.FindPath('result.error_code').AsString =
        'dataset_changed') and (Store.Count() =
        CountBefore) and (Id <> '') and not DirectoryExists(Store.DatasetsDir +
        Id), 'hub datasets: a page of another revision stops the download and' +
        ' deletes its dataset: ' + Answer);
      State := DownloadState('{"dataset": "hubdata/foreign"}');
      Answer := State + ' ' + Answer;
      Check((Pos('failed Hugging Face gave hubdata/foreign an address outside',
        Answer) = 1) and (Store.Count() = CountBefore) and
        (FakeHub.ServedCount('/__url/evil.example/x.jpg') = 0),
        'hub datasets: a picture link on another host is refused before it is' +
        ' fetched: ' + Answer);
    finally
      FreeAndNil(Reply);
      Server.Free;
      FakeHub.Stop;
      FakeHub.Free;
      Catalogue.Free;
      Store.Free;
      RemoveFolderTree(TempRoot);
    end;
  end;

  // TWebUIFfmpeg, TWebUIFfmpegRun (a stand-in script on Unix) and the MP3 route;
  // the real encodes only where the PATH has an ffmpeg with libmp3lame.
  procedure FfmpegChecks(const ClientDir: string);
  const
    csHostileText = '"; rm -rf ~; -i http://127.0.0.1:9/x $(id) `id`';
  var
    Ffmpeg, Missing, NoPath: TWebUIFfmpeg;
    MissingFeature: TWebUIFfmpegFeature;
    Server: TGenerateTestServer;
    Catalogue: TWebUICheckpointCatalogue;
    Reply, System, Status: TJSONObject;
    Calls: array[0..1] of THttpCallThread;
    Plain, Hostile: TStringArray;
    TempRoot, SpeechId, MusicId, ImageId, BrokenId, Mp3Name, ErrorCode,
      ErrorText, Mp3Bytes, Mp3Url, SpeechDir, FakeScript, FakeId: string;
    Fake: TWebUIFfmpeg;
    FakeFeature: TWebUIFfmpegFeature;
    FakeRun: TWebUIFfmpegRun;
    StopStartTick, StopMs: QWord;
    ArgPos, HttpStatus, MadeCount, CallPos: integer;
    IsMade, IsSame: boolean;

    // Publishes Bytes as the output Kind/<new id>.<Extension>; returns the id.
    function PublishBytes(const Kind, Extension, Bytes: string): string;
    var
      Item: TJSONObject;
    begin
      Result := Server.Store.AllocateId(Kind);
      SaveBytes(Server.Store.TempFileName(Kind, Result, Extension), Bytes);
      Item := Server.Store.Publish(Kind, Result, Extension, 'ck', 'Ck', nil, nil);
      Item.Free;
    end;

    // The WAV of SampleWav with a LIST/INFO chunk whose title is Title.
    function WavWithTitle(const Title: string): string;
    var
      Wav, Info: string;
    begin
      Wav := SampleWav(24000, 1, 48000);
      Info := 'INFO' + 'INAM' + LE32(Length(Title) + 1) + Title + #0;
      if Odd(Length(Info)) then Info := Info + #0;
      Wav := Wav + 'LIST' + LE32(Length(Info)) + Info;
      Result := 'RIFF' + LE32(Length(Wav) - 8) + Copy(Wav, 9, MaxInt);
    end;

    // "<status> <error.code>" of POST Path.
    function Refusal(const Path: string): string;
    begin
      Result := Server.Refusal(Path, '{}');
    end;

  begin
    Missing := TWebUIFfmpeg.Create('/nonexistent/ffmpeg-' + IntToStr(GetProcessID()),
      GetEnvironmentVariable('PATH'));
    NoPath := TWebUIFfmpeg.Create(ExcludeTrailingPathDelimiter(
      GetTempDir(false)), '');
    try
      Check(not NoPath.IsAvailable() and (Pos('is a folder',
        NoPath.UnavailableText) > 0), 'ffmpeg: a --ffmpeg folder is named' +
        ' a folder: ' + NoPath.UnavailableText);
      NoPath.Free;
      NoPath := TWebUIFfmpeg.Create('', '');
      Status := Missing.StatusJSON();
      Check(not Missing.IsAvailable() and not Missing.HasMp3Encoder and
        (Status.Get('available', true) = false) and (Status.Find('version') is
        TJSONNull) and (Pos('given with --ffmpeg', Missing.UnavailableText) > 0)
        and (Missing.Mp3UnavailableText = Missing.UnavailableText) and
        (Pos('cannot be used', Missing.StartLine()) > 0),
        'ffmpeg: a --ffmpeg file that does not exist: not available, the' +
        ' status and the start line say so: ' + Missing.UnavailableText);
      Status.Free;
      Check(not NoPath.IsAvailable() and (Pos('which was not found on the' +
        ' server', NoPath.UnavailableText) > 0),
        'ffmpeg: an empty PATH: not available: ' + NoPath.UnavailableText);
    finally
      NoPath.Free;
    end;
    // Every name is one argument, whatever it holds: no shell splits it.
    Plain := FfmpegMp3Arguments('/d/a.wav', '/d/a.mp3.tmp');
    Hostile := FfmpegMp3Arguments('/d/' + csHostileText + '.wav',
      '/d/' + csHostileText + '.mp3.tmp');
    IsSame := Length(Plain) = Length(Hostile);
    for ArgPos := 0 to High(Plain) do
      if IsSame and (Plain[ArgPos] <> Hostile[ArgPos]) then
        IsSame := ((Plain[ArgPos] = 'file:/d/a.wav') and
          (Hostile[ArgPos] = 'file:/d/' + csHostileText + '.wav')) or
          ((Plain[ArgPos] = 'file:/d/a.mp3.tmp') and
          (Hostile[ArgPos] = 'file:/d/' + csHostileText + '.mp3.tmp'));
    Check(IsSame and (Length(Plain) = 18) and (Plain[0] = '-protocol_whitelist')
      and (Plain[3] = 'wav'), 'ffmpeg: a hostile file name stays one' +
      ' "file:" argument; the list is otherwise the fixed one: ' +
      string.Join(' ', Plain));
    Ffmpeg := TWebUIFfmpeg.Create('', GetEnvironmentVariable('PATH'));
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-ffmpeg-%d', [GetProcessID()]);
    Catalogue := OutputTestCatalogue();
    Server := TGenerateTestServer.Create(ClientDir, TempRoot, Catalogue);
    MissingFeature := TWebUIFfmpegFeature.Create(Server.Store, Missing,
      Server.OutputsFeature);
    try
      Server.Handler.AddFeature(TWebUIFfmpegFeature.Create(Server.Store, Ffmpeg,
        Server.OutputsFeature));
      Server.Start('speech');
      SpeechDir := Server.Store.KindDir('speech');
      SpeechId := PublishBytes('speech', 'wav', WavWithTitle(csHostileText));
      Check(not MissingFeature.MakeMp3('speech', SpeechId, Mp3Name, IsMade,
        HttpStatus, ErrorCode, ErrorText) and (HttpStatus = 409) and
        (ErrorCode = 'ffmpeg_missing') and (ErrorText = Missing.UnavailableText)
        and not FileExists(SpeechDir + SpeechId + '.mp3'),
        'ffmpeg: without ffmpeg the MP3 is refused with its sentence (409' +
        ' ffmpeg_missing)');
      System := ParseJSONObject(Server.Call('GET', '/api/system', ''));
      Check((System <> nil) and (System.Find('ffmpeg') is TJSONObject) and
        (System.Objects['ffmpeg'].Get('available', false) = Ffmpeg.IsAvailable())
        and (System.Objects['ffmpeg'].Get('mp3_encoder', false) =
        Ffmpeg.HasMp3Encoder), 'ffmpeg: GET /api/system has "ffmpeg" with' +
        ' available and mp3_encoder');
      System.Free;
      Check((Refusal('/api/outputs/speech/20990101-000000-000/mp3') =
        '404 unknown_output') and (Refusal('/api/outputs/video/' + SpeechId +
        '/mp3') = '404 ') and (Refusal('/api/outputs/speech/' + SpeechId +
        '/ogg') = '404 '), 'ffmpeg: an unknown output, kind or format is' +
        ' 404');
      // One POST route serves "keep" and "mp3" (the MP3 checks follow).
      Reply := ParseJSONObject(Server.Call('POST', '/api/outputs/speech/' +
        SpeechId + '/keep', '{"keep": true}'));
      Check((Server.Code = 200) and (Reply <> nil) and
        (Reply.Get('now_ms', int64(0)) > 0) and
        Reply.Objects['output'].Get('kept_by_user', false),
        'keep: POST .../keep answers the marked output');
      Reply.Free;
      Reply := ParseJSONObject(Server.Call('GET', '/api/outputs/speech', ''));
      Check((Reply <> nil) and (Reply.Get('kept_by_user_total', -1) = 1) and
        (Reply.Get('kept_by_user_max', -1) = 100) and
        (Reply.Get('max_kept', -1) = 200),
        'keep: the list counts the marked outputs and gives the limit');
      Reply.Free;
      Reply := ParseJSONObject(Server.Call('GET', '/api/outputs/synth_render', ''));
      Check((Reply <> nil) and (Reply.Find('kept_by_user_total') is TJSONNull)
        and (Reply.Find('kept_by_user_max') is TJSONNull) and
        (Reply.Find('max_kept') is TJSONNull),
        'keep: the counts of the studio previews are null');
      Reply.Free;
      Check((Server.Refusal('/api/outputs/speech/' + SpeechId + '/keep',
        '{"keep": 1}') = '400 keep_invalid') and (Refusal('/api/outputs/speech/' +
        SpeechId + '/keep') = '400 keep_invalid') and
        (Server.Refusal('/api/outputs/synth_render/' + SpeechId + '/keep',
        '{"keep": true}') = '400 not_keepable') and
        (Server.Refusal('/api/outputs/speech/20990101-000000-000/keep',
        '{"keep": true}') = '404 unknown_output') and
        (Server.Refusal('/api/outputs/video/' + SpeechId + '/keep',
        '{"keep": true}') = '404 '), 'keep: the refusals of the route');
      ImageId := PublishBytes('image', 'png', SamplePng(4, 4, false));
      Check(Refusal('/api/outputs/image/' + ImageId + '/mp3') = '400 not_audio',
        'ffmpeg: an output that is not a sound clip is 400 not_audio');
      {$IFDEF UNIX}
      // A stand-in "ffmpeg": answers the probes, kills itself (when
      // <script>.kill exists) or ends without writing, or ignores SIGTERM.
      FakeScript := TempRoot + '/fake-ffmpeg';
      SaveBytes(FakeScript, '#!/bin/sh' + LineEnding +
        'for a in "$@"; do case "$a" in' + LineEnding +
        '  -version) echo "ffmpeg version 0.0-selftest Copyright (c) none"; exit 0;;' + LineEnding +
        '  -encoders) echo " A....D libmp3lame           stand-in"; exit 0;;' + LineEnding +
        '  -sleep) trap "" TERM; exec /bin/sleep 30;;' + LineEnding +
        'esac; done' + LineEnding +
        'if [ -e "$0.kill" ]; then kill -9 $$; fi' + LineEnding + 'exit 0' + LineEnding);
      fpChmod(FakeScript, &755);
      Fake := TWebUIFfmpeg.Create(FakeScript, '');
      FakeFeature := TWebUIFfmpegFeature.Create(Server.Store, Fake,
        Server.OutputsFeature);
      try
        Check(Fake.IsAvailable() and Fake.HasMp3Encoder and
          (Fake.Version = '0.0-selftest'), 'ffmpeg: a --ffmpeg script that' +
          ' answers -version and -encoders is taken: ' + Fake.StartLine());
        FakeId := PublishBytes('speech', 'wav', SampleWav(24000, 1, 4800));
        SaveBytes(FakeScript + '.kill', 'x');
        Check(not FakeFeature.MakeMp3('speech', FakeId, Mp3Name, IsMade,
          HttpStatus, ErrorCode, ErrorText) and (HttpStatus = 500) and
          (Pos('ffmpeg was ended by the system (signal 9)', ErrorText) > 0) and
          not FileExists(SpeechDir + FakeId + '.mp3') and
          not FileExists(SpeechDir + FakeId + '.mp3.tmp'), 'ffmpeg: a run' +
          ' killed by a signal is a failure, nothing kept: ' + ErrorText);
        DeleteFile(FakeScript + '.kill');
        Check(not FakeFeature.MakeMp3('speech', FakeId, Mp3Name, IsMade,
          HttpStatus, ErrorCode, ErrorText) and (HttpStatus = 500) and
          (Pos('ended without writing it', ErrorText) > 0) and
          not FileExists(SpeechDir + FakeId + '.mp3'), 'ffmpeg: exit code 0' +
          ' without an MP3 is a failure, not "deleted": ' + ErrorText);
        FakeRun := TWebUIFfmpegRun.Create(FakeScript, ['-sleep'], 500);
        try
          StopStartTick := GetTickCount64();
          IsSame := FakeRun.Execute('The test run', '', ErrorText);
          StopMs := GetTickCount64() - StopStartTick;
        finally
          FakeRun.Free;
        end;
        Check(not IsSame and (Pos('did not finish within', ErrorText) > 0) and
          (StopMs >= 2400) and (StopMs < 5000), Format('ffmpeg: a run past its' +
          ' time limit that ignores SIGTERM is killed 2 s later (%d ms for a' +
          ' 500 ms limit)', [StopMs]));
      finally
        FakeFeature.Free;
        Fake.Free;
      end;
      {$ELSE}
      Skip('ffmpeg: a stand-in script killed by a signal, ending without' +
        ' output, past its time limit', 'needs a Unix shell');
      {$ENDIF}
      if not Ffmpeg.IsAvailable() or not Ffmpeg.HasMp3Encoder then
      begin
        Skip('ffmpeg: a WAV output saved as MP3, kept, made once, deleted' +
          ' with its output; a damaged WAV refused', 'no ffmpeg with ' +
          csWebUIMp3EncoderName + ' on the PATH: ' + Ffmpeg.Mp3UnavailableText);
        ErrorCode := 'ffmpeg_missing';
        if Ffmpeg.IsAvailable() then ErrorCode := 'mp3_encoder_missing';
        Check(Refusal('/api/outputs/speech/' + SpeechId + '/mp3') =
          '409 ' + ErrorCode, 'ffmpeg: the route refuses with 409 here');
        exit;
      end;
      Check(Pos(Ffmpeg.Version, Ffmpeg.StartLine()) > 0,
        'ffmpeg: found on the PATH: ' + Ffmpeg.StartLine());
      Reply := ParseJSONObject(Server.Call('POST', '/api/outputs/speech/' +
        SpeechId + '/mp3', '{}'));
      try
        Check((Server.Code = 200) and (Reply <> nil) and
          (Reply.Get('made', false) = true) and (Reply.Get('url', '') =
          '/files/speech/' + SpeechId + '.mp3') and FileExists(SpeechDir +
          SpeechId + '.mp3') and not FileExists(SpeechDir + SpeechId +
          '.mp3.tmp'), 'ffmpeg: POST .../mp3 makes <id>.mp3 beside the WAV (' +
          IntToStr(Reply.Get('encode_ms', -1)) + ' ms for 2 s)');
        Mp3Url := Reply.Get('url', '');
      finally
        Reply.Free;
      end;
      Mp3Bytes := Server.Call('GET', Mp3Url, '');
      Check((Server.Code = 200) and ((Copy(Mp3Bytes, 1, 3) = 'ID3') or
        ((Length(Mp3Bytes) > 1) and (Mp3Bytes[1] = #$FF) and
        (Ord(Mp3Bytes[2]) and $E0 = $E0))) and (Length(Mp3Bytes) > 1000) and
        (Length(Mp3Bytes) < 96000) and (Pos('audio/mpeg', Server.Headers) > 0)
        and (Pos('rm -rf', Mp3Bytes) = 0), Format('ffmpeg: the MP3 is served' +
        ' as audio/mpeg, starts with an MP3 or ID3 mark, has %d bytes (WAV' +
        ' 96044) and no WAV title in it', [Length(Mp3Bytes)]));
      Reply := ParseJSONObject(Server.Call('POST', '/api/outputs/speech/' +
        SpeechId + '/mp3', '{}'));
      Check((Server.Code = 200) and (Reply <> nil) and
        (Reply.Get('made', true) = false) and (FileBytes(SpeechDir + SpeechId +
        '.mp3') = Mp3Bytes), 'ffmpeg: a second request does not encode again');
      Reply.Free;
      MusicId := PublishBytes('music', 'wav', SampleWav(32000, 2, 64000));
      for CallPos := 0 to 1 do
        Calls[CallPos] := THttpCallThread.Create('POST', Server.BaseURL +
          '/api/outputs/music/' + MusicId + '/mp3', '{}');
      MadeCount := 0;
      IsSame := true;
      for CallPos := 0 to 1 do
      begin
        Calls[CallPos].WaitFor;
        Reply := ParseJSONObject(Calls[CallPos].ReplyText);
        IsSame := IsSame and (Calls[CallPos].Code = 200) and (Reply <> nil);
        if (Reply <> nil) and Reply.Get('made', false) then Inc(MadeCount);
        Reply.Free;
        Calls[CallPos].Free;
      end;
      Check(IsSame and (MadeCount = 1) and FileExists(Server.Store.ItemFileName(
        'music', MusicId, 'mp3')), 'ffmpeg: two requests at once for a stereo' +
        ' 32 kHz clip: both 200, one encode');
      BrokenId := PublishBytes('speech', 'wav', 'RIFF' + LE32(4) + 'WAVE' +
        'not a sound');
      Reply := ParseJSONObject(Server.Call('POST', '/api/outputs/speech/' +
        BrokenId + '/mp3', '{}'));
      Check((Server.Code = 500) and (Reply <> nil) and (Pos('The MP3 was not' +
        ' made: ffmpeg stopped with exit code', Reply.FindPath(
        'error.message').AsString) = 1) and not FileExists(SpeechDir + BrokenId + '.mp3')
        and not FileExists(SpeechDir + BrokenId + '.mp3.tmp'),
        'ffmpeg: a damaged WAV is 500 mp3_failed with ffmpeg''s line, no file' +
        ' left');
      Reply.Free;
      Server.Call('DELETE', '/api/outputs/speech/' + SpeechId, '');
      Check((Server.Code = 200) and not FileExists(SpeechDir + SpeechId +
        '.mp3') and not FileExists(SpeechDir + SpeechId + '.wav'),
        'ffmpeg: deleting the output deletes its MP3');
    finally
      MissingFeature.Free;
      Server.Free;
      Catalogue.Free;
      Missing.Free;
      Ffmpeg.Free;
      RemoveFolderTree(TempRoot);
    end;
  end;

  // Video Enlarge: the box check, the argument lists, and with ffmpeg,
  // ffprobe and libx264 on the PATH a 5-frame clip through the routes.
  procedure VideoChecks(const ClientDir: string);
  const
    csHostileName = '/d/"; rm -rf ~; -i http://127.0.0.1:9/x $(id).mp4';
  var
    Ffmpeg, Missing: TWebUIFfmpeg;
    Prober, MissingProber: TWebUIVideoProber;
    Catalogue: TWebUICheckpointCatalogue;
    Server: TGenerateTestServer;
    Uploads: TWebUIUploadStore;
    Arguments: TStringArray;
    Output, Info: TJSONObject;
    ProbedInfo: TWebUIVideoInfo;
    TempRoot, ClipSound, ClipQuiet, UploadId, ErrorText, Body, VideoDir,
      ResultFile: string;
    ArgPos, FileArgCount, JobId: integer;
    IsDone: boolean;
    StartTick, ChecksStartTick: QWord;

    // The frames FirstFrame.. (FrameCount of them; 0: all) of the video FileName as
    // the frame loop reads them, one byte per colour value; '' when it fails.
    function LoopFrames(const FileName: string; FirstFrame,
      FrameCount: integer): string;
    var
      VideoInfo: TWebUIVideoInfo;
      Loop: TWebUIVideoFrameLoop;
      Frame: TNNetVolume;
      ValuePos, OldLength: integer;
    begin
      Result := '';
      Frame := TNNetVolume.Create;
      Loop := nil;
      try
        try
          Prober.Probe(FileName, VideoInfo);
          Loop := TWebUIVideoFrameLoop.Create(Ffmpeg, FileName, VideoInfo,
            VideoInfo.Width, VideoInfo.Height, csWebUIMaxVideoFrames,
            TempRoot + '/loop.mp4', nil);
          Loop.FirstFrame := FirstFrame;
          if FrameCount > 0 then Loop.PartFrameCount := FrameCount;
          Loop.Start();
          while Loop.ReadFrame(Frame) do
          begin
            OldLength := Length(Result);
            SetLength(Result, OldLength + Frame.Size);
            for ValuePos := 0 to Frame.Size - 1 do
              Result[OldLength + ValuePos + 1] := Chr(Round(
                Frame.FData[ValuePos]));
          end;
        except
          on E: Exception do
          begin
            ErrorText := E.Message;
            Result := '';
          end;
        end;
      finally
        Loop.Free;
        Frame.Free;
      end;
    end;

    // Three frames at the start and three after a seek equal the whole decode's.
    procedure CheckPartFrames(const FrameRate: string);
    const
      csFrameBytes = 48 * 32 * 3;
      csPartFrames = 3;
      // Below and above csWebUIVideoPrerollSeconds.
      csFirstFrames: array[0..1] of integer = (2, 331);
    var
      ClipFile, WholeFrames: string;
      IsSame: array[0..1] of boolean;
      PartPos: integer;
    begin
      ClipFile := TempRoot + '/part.mp4';
      ErrorText := '';
      WholeFrames := '';
      if MakeTestClip(Ffmpeg, ClipFile, false, ErrorText, '48x32', 'yuv420p',
        FrameRate, 340) then WholeFrames := LoopFrames(ClipFile, 0, 0);
      for PartPos := 0 to 1 do
        IsSame[PartPos] := (Length(WholeFrames) = 340 * csFrameBytes) and
          (LoopFrames(ClipFile, csFirstFrames[PartPos], csPartFrames) =
          Copy(WholeFrames, csFirstFrames[PartPos] * csFrameBytes + 1,
          csPartFrames * csFrameBytes));
      Check(IsSame[0] and IsSame[1], 'video: at ' + FrameRate + ' frames a' +
        ' second frames 2 to 4 and 331 to 333 of 340, read as a part, are' +
        ' byte for byte those of the whole video: ' + BoolToStr(IsSame[0],
        'same', 'different') + ', ' + BoolToStr(IsSame[1], 'same',
        'different') + ' ' + ErrorText);
    end;

    // A job of UploadId with PartFields: '<frames> <seconds> <start> <end> <sound>
    // <frames of the file> <start and end of the settings, -1: absent>'.
    function PartJobFacts(const PartFields: string): string;
    var
      PartInfo, PartSettings: TJSONObject;

      function Seconds(Facts: TJSONObject; const Name: string): string;
      begin
        Result := FormatFloat('0.###', Facts.Get(Name, -1.0));
      end;

    begin
      JobId := Server.Submit(csWebUIVideoUpscalePath, '{"upload": "' +
        UploadId + '", ' + PartFields + '}');
      if (JobId < 0) or not Server.WaitJob(JobId, 'done', 60000) then
        Exit('not done');
      Output := Server.OutputOfJob();
      PartInfo := Output.Objects['info'];
      PartSettings := Output.Objects['settings'];
      Prober.Probe(VideoDir + Output.Get('file', ''), ProbedInfo);
      Result := Format('%d %s %s %s %s %d %s %s', [PartInfo.Get('frames', 0),
        Seconds(PartInfo, 'duration_seconds'), Seconds(PartInfo,
        'start_seconds'), Seconds(PartInfo, 'end_seconds'),
        PartInfo.Get('sound', ''), ProbedInfo.FrameCount,
        Seconds(PartSettings, 'start_seconds'), Seconds(PartSettings,
        'end_seconds')]);
    end;

    // Refused upload of Bytes on the video route: "<status> <error.code>".
    function VideoUploadRefusal(const Bytes: string): string;
    var
      UploadCode: integer;
      UploadHeaders: string;
      Reply: TJSONObject;
    begin
      Reply := ParseJSONObject(HttpCallWithHeaders('POST', Server.BaseURL +
        csWebUIVideoUploadsPath, Bytes, ['Content-Type: application/octet-stream'],
        UploadCode, UploadHeaders));
      Result := IntToStr(UploadCode) + ' ';
      if (Reply <> nil) and (Reply.FindPath('error.code') <> nil) then
        Result := Result + Reply.FindPath('error.code').AsString;
      Reply.Free;
    end;

  begin
    ChecksStartTick := GetTickCount64();
    // The box structure decides, not the name.
    ErrorText := '';
    try
      CheckUploadedVideo(PByte(PChar('This is text, named clip.mp4.')), 29);
    except
      on E: EWebUIUploadRefused do ErrorText := E.Code;
    end;
    try
      Body := #0#0#0#16'ftypisom'#0#0#0#0#0#0#1#0'moov';
      CheckUploadedVideo(PByte(PChar(Body)), Length(Body));
    except
      on E: EWebUIUploadRefused do ErrorText := ErrorText + ' ' + E.Code;
    end;
    Check(ErrorText = 'video_format_not_accepted video_damaged', 'video: a' +
      ' text file is not a video; a box running past the end is damaged: ' +
      ErrorText);
    // Every name stays one "file:" argument after a fixed "-f mov".
    Arguments := Concat(FfprobeVideoArguments(csHostileName),
      FfmpegRawFramesOutArguments(csHostileName, 0, '24/1', 48, 32, 10,
      '1000000us', 240),
      FfmpegVideoFromRawFramesArguments(wveH264Mp4, 96, 64, '24/1', '1/1',
      csHostileName, '1.000000', 1, true, csHostileName),
      FfmpegVideoFromRawFramesArguments(wveVp9AlphaWebm, 96, 64, '24/1', '1/1',
      csHostileName, '1.000000', 1, false, csHostileName, '1000000us'));
    FileArgCount := 0;
    for ArgPos := 0 to High(Arguments) do
      if Arguments[ArgPos] = 'file:' + csHostileName then
      begin
        Inc(FileArgCount);
        if (ArgPos < 5) or (Arguments[ArgPos - 1] <> '-i') or
          (Arguments[ArgPos - 2] <> 'mov') or (Arguments[ArgPos - 5] <>
          '-protocol_whitelist') then
          if Arguments[ArgPos - 1] <> '-y' then FileArgCount := -100;
      end;
    Check(FileArgCount = 6, 'video: ffprobe, the frame reader and both' +
      ' encoders (MP4, WebM) give each path as one "file:" argument, inputs' +
      ' after -protocol_whitelist file -f mov: ' + string.Join(' ', Arguments));
    ErrorText := string.Join(' ', FfmpegRawFramesOutArguments('/d/a.mp4', 0,
      '24/1', 48, 32, 10));
    Check(ErrorText = '-protocol_whitelist file -f mov -i file:/d/a.mp4 -map' +
      ' 0:0 -an -sn -dn -vf fps=24/1,scale=48:32:flags=bicubic,setsar=1,' +
      'format=rgb24 -frames:v 10 -f rawvideo -pix_fmt rgb24 pipe:1', 'video:' +
      ' a whole video is read without a seek: ' + ErrorText);
    Ffmpeg := TWebUIFfmpeg.Create('', GetEnvironmentVariable('PATH'));
    Missing := TWebUIFfmpeg.Create('/nonexistent/ffmpeg-' +
      IntToStr(GetProcessID()), '');
    Prober := TWebUIVideoProber.Create(Ffmpeg);
    MissingProber := TWebUIVideoProber.Create(Missing);
    TempRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
      Format('webui-selftest-video-%d', [GetProcessID()]);
    Catalogue := TWebUICheckpointCatalogue.Create;
    Uploads := TWebUIUploadStore.Create(TempRoot + '/data/' + csWebUIUploadsFolder);
    Server := nil;
    try
      Check((MissingProber.UnavailableText() = Missing.UnavailableText) and
        (Missing.VideoUnavailableText = Missing.UnavailableText), 'video:' +
        ' without ffmpeg Video Enlarge is off with ffmpeg''s sentence');
      if Prober.UnavailableText() <> '' then
      begin
        Skip('video: a 5-frame clip with and without sound enlarged through' +
          ' the routes, its refusals and Stop', 'no ffmpeg with ffprobe,' +
          ' libx264 and aac on the PATH: ' + Prober.UnavailableText());
        exit;
      end;
      Catalogue.LoadFromPath(WebUIDefaultCataloguePath());
      Server := TGenerateTestServer.Create(ClientDir, TempRoot + '/data', Catalogue);
      Server.Handler.AddFeature(TWebUIUploadsFeature.Create(Uploads, Prober));
      Server.Handler.AddFeature(TWebUIVideoUpscaleFeature.Create(Catalogue,
        Server.Store, Uploads, Prober));
      Server.Handler.AddFeature(TWebUIVideoCutoutFeature.Create(Catalogue,
        Server.Store, Uploads, MissingProber));
      Server.Start(csWebUIVideoUpscaleKind);
      VideoDir := Server.Store.KindDir(csWebUIVideoUpscaleKind);
      ClipSound := TempRoot + '/sound.mp4';
      ClipQuiet := TempRoot + '/quiet.mp4';
      ForceDirectories(TempRoot);
      ErrorText := '';
      IsDone := MakeTestClip(Ffmpeg, ClipSound, true, ErrorText) and
        MakeTestClip(Ffmpeg, ClipQuiet, false, ErrorText);
      Check(IsDone, 'video: ffmpeg makes two 5-frame test clips: ' + ErrorText);
      if not IsDone then exit;
      // Refusals: a text named .mp4, a clip beyond a lowered limit, no ffmpeg.
      ErrorText := VideoUploadRefusal('This is text, named clip.mp4.');
      Prober.MaxFrames := 3;
      ErrorText := ErrorText + '|' + VideoUploadRefusal(FileBytes(ClipQuiet));
      Prober.MaxFrames := csWebUIMaxVideoFrames;
      Check((ErrorText = '400 video_format_not_accepted|400' +
        ' video_too_many_frames') and (FilesIn(Uploads.UploadsDir, '') = ''),
        'video: a text file named .mp4 and a clip beyond a lowered frame limit' +
        ' (3) are refused, nothing kept: ' + ErrorText);
      UploadId := Server.PostUpload(FileBytes(ClipSound), csWebUIVideoUploadsPath);
      Check(UploadId <> '', 'video: POST /api/uploads/video takes the clip');
      ErrorText := '';
      try
        MissingProber.Probe(ClipQuiet, ProbedInfo);
      except
        on E: EWebUIUploadRefused do
          ErrorText := IntToStr(E.Status) + ' ' + E.Code;
      end;
      ErrorText := ErrorText + '|' + Server.Refusal(csWebUIVideoCutoutPath,
        '{"upload": "' + UploadId + '", "background": "blue"}');
      Check((ErrorText = '409 ffmpeg_missing|409 ffmpeg_missing') and
        FileExists(Uploads.UploadsDir + UploadId + '.mp4'), 'video: without' +
        ' ffmpeg a video is refused as 409 ffmpeg_missing, by the prober and by' +
        ' POST /api/cutout/video (the upload stays): ' + ErrorText);
      CheckPartFrames('24/1');
      CheckPartFrames('30000/1001');
      // Each refusal of a part leaves the upload to the next start.
      ErrorText := Server.Refusal(csWebUIVideoUpscalePath, '{"upload": "' +
          UploadId + '", "start_seconds": "1"}') + '|' +
        Server.Refusal(csWebUIVideoUpscalePath, '{"upload": "' + UploadId +
          '", "end_seconds": 601}') + '|' +
        Server.Refusal(csWebUIVideoUpscalePath, '{"upload": "' + UploadId +
          '", "end_seconds": 0.3}') + '|' +
        Server.Refusal(csWebUIVideoUpscalePath, '{"upload": "' + UploadId +
          '", "start_seconds": 0.21}') + '|' +
        Server.Refusal(csWebUIVideoUpscalePath, '{"upload": "' + UploadId +
          '", "start_seconds": 0.1, "end_seconds": 0.1}') + '|' +
        Server.Refusal(csWebUIVideoUpscalePath, '{"upload": "nope",' +
          ' "start_seconds": 5}');
      Check((ErrorText = '400 start_seconds_out_of_range|400' +
        ' end_seconds_out_of_range|400 end_seconds_out_of_range|400' +
        ' start_seconds_out_of_range|400 video_part_empty|404' +
        ' upload_unknown') and FileExists(Uploads.UploadsDir + UploadId +
        '.mp4'), 'video: a part that is no number, beyond 600 s, beyond the' +
        ' 5-frame video or empty is refused, its upload kept: ' + ErrorText);
      // Enlarge the clip with sound.
      StartTick := GetTickCount64();
      JobId := Server.Submit(csWebUIVideoUpscalePath, '{"upload": "' + UploadId +
        '", "name": "clip.mp4"}');
      IsDone := (JobId > 0) and Server.WaitJob(JobId, 'done', 60000);
      Output := Server.OutputOfJob();
      Info := nil;
      if IsDone and (Output <> nil) then Info := Output.Objects['info'];
      ResultFile := '';
      if Info <> nil then
        ResultFile := VideoDir + Output.Get('file', '');
      ProbedInfo := Default(TWebUIVideoInfo);
      ErrorText := '';
      if ResultFile <> '' then
        try
          Prober.Probe(ResultFile, ProbedInfo);
        except
          on E: Exception do ErrorText := E.Message;
        end;
      Check(IsDone and (Info <> nil) and (Info.Get('frames', 0) = 5) and
        (Info.Get('width', 0) = 96) and (Info.Get('height', 0) = 64) and
        (Info.Get('frame_rate', '') = '24/1') and (Info.Get('sound', '') =
        'copied') and (ProbedInfo.Width = 96) and (ProbedInfo.Height = 64) and
        (ProbedInfo.FrameCount = 5) and (VideoFrameRateText(ProbedInfo) = '24/1') and
        ProbedInfo.HasAudio and (ProbedInfo.AudioCodec = 'aac') and
        (Output.Get('poster_url', '') <> '') and
        not FileExists(Uploads.UploadsDir + UploadId + '.mp4') and
        (FilesIn(VideoDir, '.tmp') = ''), Format('video: a 48 x 32 clip of 5' +
        ' frames with sound becomes a 96 x 64 H.264 MP4 of 5 frames at 24/1' +
        ' with its AAC sound copied (read back with ffprobe), a poster, the' +
        ' upload gone; %d ms %s', [GetTickCount64() - StartTick, ErrorText]));
      if not IsDone then
        Check(false, 'video: the job: ' + Copy(Server.Call('GET', '/api/jobs/' +
          IntToStr(JobId), ''), 1, 1500));
      if Server.JobObject <> nil then
        Check(Pos('"Enlarging the frames"', Server.JobObject.Arrays[
          'phases'].AsJSON) > 0, 'video: the phases: ' +
          Server.JobObject.Arrays['phases'].AsJSON);
      Body := Server.Call('GET', '/files/' + csWebUIVideoUpscaleKind + '/' +
        ExtractFileName(ResultFile), '');
      Check((Server.Code = 200) and (Pos('video/mp4', Server.Headers) > 0) and
        (Copy(Body, 5, 4) = 'ftyp'), 'video: /files/ serves the MP4 as video/mp4');
      // Without sound; Stop half-way leaves no output and no temporary file.
      UploadId := Server.PostUpload(FileBytes(ClipQuiet), csWebUIVideoUploadsPath);
      Server.Handler.Options.TestStepDelayMs := 400;
      JobId := Server.Submit(csWebUIVideoUpscalePath, '{"upload": "' + UploadId +
        '"}');
      StartTick := GetTickCount64();
      repeat
        Sleep(50);
        Body := Server.Call('GET', '/api/jobs/' + IntToStr(JobId), '');
      until (Pos('Frame 2 of 5', Body) > 0) or (GetTickCount64() - StartTick > 20000);
      Server.Call('POST', '/api/jobs/' + IntToStr(JobId) + '/cancel', '');
      IsDone := Server.WaitJob(JobId, 'cancelled', 20000);
      Server.Handler.Options.TestStepDelayMs := 0;
      Check(IsDone and (Pos('Frame 2 of 5', Body) > 0) and
        (FilesIn(VideoDir, '.tmp') = '') and (FilesIn(VideoDir, '.mp4') =
        ExtractFileName(ResultFile)) and
        not FileExists(Uploads.UploadsDir + UploadId + '.mp4'), 'video: Stop' +
        ' at frame 2 of 5 ends the job as cancelled, keeps no output, no' +
        ' temporary file and no upload: ' + FilesIn(VideoDir, ''));
      UploadId := Server.PostUpload(FileBytes(ClipSound), csWebUIVideoUploadsPath);
      ErrorText := PartJobFacts('"start_seconds": 0.08, "end_seconds": 0.25');
      UploadId := Server.PostUpload(FileBytes(ClipSound), csWebUIVideoUploadsPath);
      ErrorText := ErrorText + '|' + PartJobFacts('"end_seconds": 0.1');
      Check(ErrorText = '3 0.125 0.083 0.208 aac 3 0.08 0.25|2 0.083 0' +
        ' 0.083 copied 2 -1 0.1', 'video: seconds 0.08 to 0.25 of the 5 frames make a' +
        ' video of the last 3 with AAC sound, up to 0.1 one of the first 2 with' +
        ' the sound copied: ' + ErrorText + Format(' (the video checks took' +
        ' %d ms)', [GetTickCount64() - ChecksStartTick]));
    finally
      Server.Free;
      Uploads.Free;
      Catalogue.Free;
      MissingProber.Free;
      Prober.Free;
      Missing.Free;
      Ffmpeg.Free;
      RemoveFolderTree(TempRoot);
    end;
  end;

  // True when section Name is to run.
  function IsAsked(const Name: string): boolean;
  begin
    if not IsStringInList(Name, csWebUISelfTestSections) then
      Check(false, 'csWebUISelfTestSections lists the section ' + Name);
    Result := (Length(Sections) = 0) or IsStringInList(Name, Sections);
  end;

var
  ClientDir: string;
begin
  Failures := 0;
  Skips := 0;
  ProbeLock := TCriticalSection.Create;
  try
    ClientDir := WebUIDefaultClientDir();
    Check(ClientDir <> '', 'client folder found below the current or the' +
      ' program''s folder: ' + ClientDir);
    if IsAsked('options') then OptionChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('paths') then PathChecks(ClientDir);
    if IsAsked('content-types') then ContentTypeChecks();
    if IsAsked('jobs') then JobChecks();
    if IsAsked('slot') then SlotChecks();
    if (ClientDir <> '') and IsAsked('server') then LoopbackChecks(ClientDir);
    if IsAsked('catalogue') then CatalogueChecks();
    if (ClientDir <> '') and IsAsked('catalogue-folder') then CatalogueFolderChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('models') then CheckpointLoopbackChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('added-models') then AddedModelsChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('settings') then EngineSettingsChecks(ClientDir);
    if IsAsked('chat') then AnswerFormatChecks();
    if (ClientDir <> '') and IsAsked('chat') then ChatLoopbackChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('coder') then CoderChecks(ClientDir);
    if IsAsked('outputs') then OutputStoreChecks();
    if IsAsked('kept-outputs') then KeptOutputChecks();
    if IsAsked('generate') then GenerateJobChecks();
    if IsAsked('speech') then SpeechSeriesChecks();
    if (ClientDir <> '') and IsAsked('speech') then SpeechChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('music') then MusicChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('synth') then SynthChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('studio') then SynthStudioChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('ffmpeg') then FfmpegChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('video') then VideoChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('image') then ImageChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('uploads') then UploadChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('upscale') then UpscaleChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('image-edit') then ImageEditChecks(ClientDir);
    if IsAsked('whisper-parts') then WhisperPartStartsChecks();
    if IsAsked('subtitles') then SubtitleTextChecks();
    if (ClientDir <> '') and IsAsked('transcribe') then TranscribeChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('cutout') then CutoutChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('datasets') then DatasetChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('folder-uploads') then FolderUploadChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('classifiers') then ClassifierTrainingChecks(ClientDir);
    if (ClientDir <> '') and IsAsked('hub-datasets') then HubDatasetChecks(ClientDir);
  finally
    ProbeLock.Free;
  end;
  if Length(Sections) > 0 then
    WriteLn('SECTIONS: only ', string.Join(', ', Sections));
  if Skips > 0 then
    WriteLn('SKIPPED: ', Skips, ' check(s) this platform cannot run');
  if Failures = 0 then WriteLn('SELFTEST OK')
  else WriteLn('SELFTEST FAILED: ', Failures, ' check(s)');
  Result := Failures;
end;

end.
