program WebUIServer;
(*
WebUIServer: the HTTP server of the CAI Neural API browser user interface
(webui/client). It serves the client files, a JSON API under /api/ and the
generated files of the data folder under /files/. There is no login: it
listens on 127.0.0.1 by default, so only this computer can reach it.

  WebUIServer [--host 127.0.0.1] [--port 8090] [--checkpoint-dir DIR]
              [--data-dir DIR] [--client-dir DIR] [--debug-endpoints]

The job system (webui/server/uwebuijobs.pas) runs compute jobs one at a time
on one worker thread and downloads on a second one; the HTTP side
(webui/server/uwebuihttp.pas) is threaded and only submits jobs and reads
snapshots. webui/README.md lists the endpoints and their JSON.

Ctrl+C (SIGINT) or SIGTERM stops the program: running jobs are cancelled,
then the server and the job threads end. A second Ctrl+C ends it at once.

--selftest runs the offline checks (no checkpoint, no internet) and exits.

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

{$mode objfpc}{$H+}

uses
  // cmem is skipped in the Debug build mode: it enables Valgrind (-gv), and
  // FPC then pulls in cmem itself, so naming it here is a duplicate.
  {$IFDEF UNIX}{$IFNDEF Debug}cmem,{$ENDIF} cthreads, BaseUnix,{$ENDIF}
  Classes, SysUtils, SyncObjs, fpjson, jsonparser, sockets, ssockets,
  fphttpclient, neuralhfhub, neuralchathttp, uwebuioptions, uwebuijobs,
  uwebuihttp, uwebuidebug;

// ---------------------------------------------------------------------------
// Ctrl+C / SIGTERM
// ---------------------------------------------------------------------------
var
  // The handler the stop signals stop; set while the server runs.
  SignalStopHandler: TWebUIHTTPHandler = nil;

{$IFDEF UNIX}
// Only sets the handler's stop flag; the accept-idle loop acts on it.
procedure HandleStopSignal(Signal: cint; Info: PSigInfo; Context: PSigContext); cdecl;
begin
  if SignalStopHandler <> nil then SignalStopHandler.RequestStop();
end;

// SIGINT/SIGTERM request a clean stop (SA_RESETHAND: a second one kills);
// SIGPIPE is ignored so a browser closing a connection cannot end the program.
procedure InstallStopSignals();
var
  Action: SigActionRec;
begin
  FillChar(Action, SizeOf(Action), 0);
  Action.sa_handler := SigActionHandler(@HandleStopSignal);
  Action.sa_flags := SA_SIGINFO or SA_RESETHAND;
  fpSigEmptySet(Action.sa_mask);
  fpSigAction(SIGINT, @Action, nil);
  fpSigAction(SIGTERM, @Action, nil);
  FillChar(Action, SizeOf(Action), 0);
  Action.sa_handler := SigActionHandler(SIG_IGN);
  fpSigEmptySet(Action.sa_mask);
  fpSigAction(SIGPIPE, @Action, nil);
end;
{$ELSE}
procedure InstallStopSignals();
begin
end;
{$ENDIF}

// ---------------------------------------------------------------------------
// --selftest
// ---------------------------------------------------------------------------
type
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

var
  Failures: integer;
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
begin
  Snapshot := Slot.SnapshotJSON();
  Check((Snapshot.Get('state', '') = 'empty') and
    (Snapshot.Find('id') is TJSONNull), 'slot: starts empty (id null)');
  Snapshot.Free;
  First := Slot.EnsureLoaded(Self, 'a', @Factory.Build);
  Check((First.Id = 'a') and (Slot.Current = First) and
    (Slot.LastUnloadedName = '') and (Factory.LastJob = Self),
    'slot: EnsureLoaded builds the first checkpoint; the factory gets the running job');
  Check(Slot.EnsureLoaded(Self, 'a', @Factory.Build) = First,
    'slot: EnsureLoaded of the loaded id reuses it without the factory');
  Slot.EnsureLoaded(Self, 'b', @Factory.Build);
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
    Slot.EnsureLoaded(Self, 'c', @Factory.Build);
  except
    LoadFailed := true;
  end;
  Snapshot := Slot.SnapshotJSON();
  Check(LoadFailed and (Slot.Current = nil) and
    (SlotEventLog.CommaText = '"unload b","factory c"') and
    (Snapshot.Get('state', '') = 'empty'),
    'slot: a failed load leaves the slot empty after unloading the old one');
  Snapshot.Free;
  Slot.EnsureLoaded(Self, 'd', @Factory.Build);
  Slot.Unload();
  Check((Slot.Current = nil) and (SlotEventLog[SlotEventLog.Count - 1] = 'unload d'),
    'slot: Unload frees the loaded checkpoint');
  // Left loaded on purpose: the job system's destructor must unload it.
  Slot.EnsureLoaded(Self, 'e', @Factory.Build);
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

// One HTTP request with ExtraHeaders ("Name: value"); a body is sent as
// application/json unless ExtraHeaders names a Content-Type. Code -1 when the
// connection failed (Result = the error).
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

function HttpCall(const Method, URL, RequestBody: string; out Code: integer;
  out Headers: string): string;
begin
  Result := HttpCallWithHeaders(Method, URL, RequestBody, [], Code, Headers);
end;

// Sends RequestText as is to 127.0.0.1:Port and returns the whole reply (the
// server closes the connection after it); for headers TFPHTTPClient fixes.
function RawHttpExchange(Port: integer; const RequestText: string): string;
var
  Socket: TInetSocket;
  Buffer: array[0..4095] of char;
  ReadCount: integer;
  Chunk: string;
begin
  Result := '';
  try
    Socket := TInetSocket.Create('127.0.0.1', Port);
    try
      Socket.IOTimeout := 5000;
      Socket.WriteBuffer(RequestText[1], Length(RequestText));
      repeat
        ReadCount := Socket.Read(Buffer, SizeOf(Buffer));
        if ReadCount > 0 then
        begin
          SetString(Chunk, PChar(@Buffer[0]), ReadCount);
          Result := Result + Chunk;
        end;
      until ReadCount <= 0;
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

procedure SelfTest();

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
  end;

  procedure PathChecks(const RootDir: string);
  const
    csAccepted: array[0..5] of string = ('index.html', '', 'css/webui.css',
      'img/examples/', 'js/webui-shell.js', '....html');
    csRejected: array[0..15] of string = ('../index.html',
      '..%2f..%2fetc/passwd', '%2e%2e/', '%2E%2E%2Fetc%2Fpasswd',
      'css/../../x', '/etc/passwd', '%2fetc%2fpasswd', 'a\..\b',
      '%5c..%5cb', 'x%00.html', 'C:/Windows', '%zz', 'abc%2', '..',
      'css/%2e%2e/%2e%2e/x', 'img/..');
  var
    PathPos: integer;
    FileName, Decoded: string;
    AllAccepted, AllRejected: boolean;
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
    AllRejected := true;
    for PathPos := 0 to High(csRejected) do
      if ResolveStaticPath(RootDir, csRejected[PathPos], FileName) then
      begin
        AllRejected := false;
        WriteLn('  wrongly accepted: "', csRejected[PathPos], '" -> ', FileName);
      end;
    Check(AllRejected, Format('paths: %d traversal, absolute, backslash, NUL' +
      ' and bad-escape forms are rejected', [Length(csRejected)]));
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
      (ContentTypeForFile('a.json') = 'application/json') and
      (ContentTypeForFile('a.map') = 'application/json') and
      (ContentTypeForFile('a.ico') = 'image/x-icon') and
      (ContentTypeForFile('a.txt') = 'text/plain; charset=utf-8') and
      (ContentTypeForFile('a.bin') = 'application/octet-stream'),
      'content types: html css js svg png jpg wav json map ico txt, others octet-stream');
  end;

  procedure JobChecks();
  const
    csSnapshotKeys: array[0..16] of string = ('id', 'kind', 'lane', 'title',
      'state', 'fraction', 'step', 'step_count', 'detail', 'phases',
      'created_ms', 'started_ms', 'finished_ms', 'error', 'cancel_requested',
      'queue_position', 'result');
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

var
  ClientDir: string;
begin
  Failures := 0;
  ProbeLock := TCriticalSection.Create;
  try
    ClientDir := WebUIDefaultClientDir();
    Check(ClientDir <> '', 'client folder found below the current or the' +
      ' program''s folder: ' + ClientDir);
    OptionChecks(ClientDir);
    if ClientDir <> '' then PathChecks(ClientDir);
    ContentTypeChecks();
    JobChecks();
    SlotChecks();
    if ClientDir <> '' then LoopbackChecks(ClientDir);
  finally
    ProbeLock.Free;
  end;
  if Failures = 0 then WriteLn('SELFTEST OK')
  else
  begin
    WriteLn('SELFTEST FAILED: ', Failures, ' check(s)');
    Halt(1);
  end;
end;

// ---------------------------------------------------------------------------
// Main.
// ---------------------------------------------------------------------------
var
  Opt: TWebUIOptions;
  Args: TStringList;
  JobSystem: TWebUIJobSystem;
  Handler: TWebUIHTTPHandler;
  Server: TChatHTTPServer;
  OutputsDir: string;
  ArgPos: integer;
begin
  Args := TStringList.Create;
  for ArgPos := 1 to ParamCount do Args.Add(ParamStr(ArgPos));
  if not ParseWebUIOptions(Args, Opt) then
  begin
    Args.Free;
    WriteLn('Error: ', Opt.ErrorMsg);
    WriteLn;
    PrintWebUIUsage();
    Halt(1);
  end;
  Args.Free;
  if Opt.SelfTest then
  begin
    SelfTest();
    Halt(0);
  end;
  if Opt.ShowHelp then
  begin
    PrintWebUIUsage();
    Halt(0);
  end;
  if Opt.CheckpointDir <> '' then HubSetCacheDir(Opt.CheckpointDir);
  // Every Halt comes before the job system exists: no worker thread is left.
  OutputsDir := IncludeTrailingPathDelimiter(Opt.DataDir) + csWebUIOutputsFolder;
  if not ForceDirectories(OutputsDir) then
  begin
    WriteLn(StdErr, 'Error: cannot create the data folder ', OutputsDir,
      '; choose another with --data-dir');
    Halt(1);
  end;
  JobSystem := TWebUIJobSystem.Create(50);
  Handler := TWebUIHTTPHandler.Create(Opt, JobSystem);
  if Opt.DebugEndpoints then Handler.AddFeature(TWebUIDebugFeature.Create);
  Server := CreateWebUIHTTPServer(Handler, Opt.Host, Opt.Port);
  try
    WriteLn(Format('%s %s: open http://%s:%d/ in a browser (Ctrl+C stops)',
      [csWebUIProgramName, csWebUIVersion, Opt.Host, Opt.Port]));
    if not IsLoopbackHost(Opt.Host) then
      WriteLn(Format('Warning: --host %s is not a loopback address: other' +
        ' computers can reach this program, and it has no login.', [Opt.Host]));
    WriteLn('Checkpoint folder: ', ExcludeTrailingPathDelimiter(HubGetCacheDir));
    WriteLn('Data folder:       ', Opt.DataDir);
    WriteLn('Browser files:     ', Opt.ClientDir);
    if Opt.DebugEndpoints then
      WriteLn('Debug endpoints:   POST /api/debug/job is enabled');
    Flush(Output);
    SignalStopHandler := Handler;
    InstallStopSignals();
    try
      Server.Active := true; // blocks: the accept loop, until a stop signal
    except
      on E: Exception do
      begin
        WriteLn(StdErr, Format('Error: cannot listen on %s:%d (%s); another' +
          ' program may use the port, choose another with --port',
          [Opt.Host, Opt.Port, E.Message]));
        ExitCode := 1;
      end;
    end;
    if ExitCode = 0 then WriteLn('Stopping: cancelling the running jobs.');
  finally
    // Jobs are cancelled first so connection threads that wait on a job end,
    // then the server waits for them, then the job threads stop.
    Handler.RequestStop();
    JobSystem.Jobs.CancelAll();
    Server.Free;
    SignalStopHandler := nil;
    Handler.Free;
    JobSystem.Free;
  end;
end.
