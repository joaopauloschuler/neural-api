unit uwebuiffmpeg;

(*
uwebuiffmpeg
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


// uwebuiffmpeg -- the program ffmpeg, called by command line (no linking):
//   TWebUIFfmpeg        found once at start (--ffmpeg, else the PATH), its
//                       version and whether it has the MP3 encoder libmp3lame;
//   TWebUIFfmpegRun     one run: an argument list given to the process
//                       directly (no shell), stdin closed, the output read
//                       and bounded, a time limit, Cancel, a failure sentence;
//   TWebUIFfmpegFeature the "ffmpeg" field of GET /api/system and
//                       POST /api/outputs/<kind>/<id>/mp3 (an MP3 kept beside
//                       a stored WAV output, made once).
// Every path given to ffmpeg is one the server made; no request text reaches
// an argument (docs/SECURITY.md "The program ffmpeg").

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, SyncObjs, process, fpjson, fphttpserver, neuralchathttp,
  uwebuihttp, uwebuioutputs;

const
  // ffmpeg's MP3 encoder (LAME); some builds leave it out.
  csWebUIMp3EncoderName = 'libmp3lame';
  // A hung ffmpeg is stopped after this. The longest WAV the features make
  // (Speak: 2000 characters at half speed, a few minutes) encodes in seconds.
  csWebUIMp3TimeLimitMs = 300 * 1000;
  // ffmpeg -version and -encoders at start.
  csWebUIFfmpegProbeTimeLimitMs = 20 * 1000;
  // The last bytes of ffmpeg's output that a run keeps (an error's last line).
  csWebUIFfmpegKeptOutputBytes = 8192;
  // What a probe keeps: far above any -encoders list (about 20 KB).
  csWebUIFfmpegProbeOutputBytes = 4 * 1024 * 1024;
  // After SIGTERM a run waits this long for the program, then sends SIGKILL.
  csWebUIFfmpegTermWaitMs = 2000;

type
  TWebUIStopCheck = function(): boolean of object;

  // The ffmpeg program this run of the server uses; read-only after Create.
  TWebUIFfmpeg = class(TObject)
  private
    FPath: string;              // absolute; '' when none can be used
    FVersion: string;           // "6.1.1-3ubuntu5"; '' when it did not run
    FHasMp3Encoder: boolean;
    FUnavailableText: string;   // why it cannot be used; '' when it can
    FMp3UnavailableText: string;
  public
    // OptionPath: --ffmpeg ('' = search SearchPath, the PATH's folder list).
    // Runs ffmpeg -version and -encoders; never raises.
    constructor Create(const OptionPath, SearchPath: string);
    function IsAvailable(): boolean;
    // The start-up line: found (path, version, MP3 encoder) or what is off.
    function StartLine(): string;
    // {"available", "version", "path", "mp3_encoder", "unavailable_text",
    //  "mp3_unavailable_text"}; caller frees.
    function StatusJSON(): TJSONObject;
    property Path: string read FPath;
    property Version: string read FVersion;
    property HasMp3Encoder: boolean read FHasMp3Encoder;
    property UnavailableText: string read FUnavailableText;
    // '' when MP3 files can be made, else the sentence of the refusal.
    property Mp3UnavailableText: string read FMp3UnavailableText;
  end;

  // One run of the program at ExePath: a fixed set of global flags plus
  // Arguments, a short environment of its own, no inherited files (Unix).
  TWebUIFfmpegRun = class(TObject)
  private
    FExePath: string;
    FArguments: TStringList;
    FTimeLimitMs: integer;
    FCancelRequested: longint;
    FOutput: string;
    FIsTimedOut, FIsCancelled: boolean;
    procedure KeepOutput(const Chunk: string);
    // OnForkEvent: in the child, between fork and exec.
    procedure CloseInheritedFiles(Sender: TObject);
  public
    // Polled during the run; true stops it as a cancel (nil: none).
    StopCheck: TWebUIStopCheck;
    // The last bytes of the output kept (default csWebUIFfmpegKeptOutputBytes).
    KeptOutputBytes: integer;
    constructor Create(const AExePath: string; const Arguments: array of string;
      ATimeLimitMs: integer);
    destructor Destroy; override;
    // True when the program exited by itself with code 0; else false with
    // FailureText: What ('The MP3 was not made'), the cause and Advice.
    function Execute(const What, Advice: string; out FailureText: string): boolean;
    // Any thread: stops the running program (a job's cancel target).
    procedure Cancel();
    // stdout and stderr together, at most the last KeptOutputBytes.
    property Output: string read FOutput;
    property IsCancelled: boolean read FIsCancelled;
  end;

  // GET /api/system "ffmpeg" and POST /api/outputs/<kind>/<id>/mp3.
  // The store and Ffmpeg are not owned.
  TWebUIFfmpegFeature = class(TWebUIFeature)
  private
    FStore: TWebUIOutputStore;
    FFfmpeg: TWebUIFfmpeg;
    // One MP3 encode at a time: a second request for the same file waits and
    // then finds it made.
    FMp3Lock: TCriticalSection;
    function IsStopping(): boolean;
    procedure HandleMp3(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(AStore: TWebUIOutputStore; AFfmpeg: TWebUIFfmpeg);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
    procedure AddSystemFields(Reply: TJSONObject); override;
    // Makes <id>.mp3 beside the WAV of Kind/Id unless it is there (IsMade
    // false); false with the refusal. Any thread.
    function MakeMp3(const Kind, Id: string; out Mp3Name: string;
      out IsMade: boolean; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
  end;

// The arguments that read FileName (a path the server made) with the demuxer
// Demuxer only (no format probing), from the local file system only.
function FfmpegInputArguments(const Demuxer, FileName: string): TStringArray;
// The arguments that write FileName (a temporary path of the server) with
// the muxer Muxer, replacing it if present.
function FfmpegOutputArguments(const Muxer, FileName: string): TStringArray;
// The MP3 arguments for WavFileName to Mp3TempName (VBR quality 2).
function FfmpegMp3Arguments(const WavFileName, Mp3TempName: string): TStringArray;

implementation

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF}{$IFDEF LINUX} syscall,{$ENDIF} uwebuijobs;

const
  // Before every caller's arguments: no banner, no reading of stdin, no
  // progress lines, only errors in the output, stop at the first error.
  csGlobalFlags: array[0..5] of string = ('-hide_banner', '-nostdin',
    '-nostats', '-loglevel', 'error', '-xerror');
  // The environment variables the child keeps; LC_ALL=C is added. FFREPORT,
  // AV_LOG_FORCE_* and the rest of the server's environment are left out.
  csKeptEnvironment: array[0..1] of string = ('LD_LIBRARY_PATH', 'SystemRoot');
  csInstallAdvice = ' Install ffmpeg (on Linux from the system''s packages,' +
    ' on Windows and macOS from ffmpeg.org), then start this program again.';
  csDamagedAdvice = ' Try again; if it fails again, the file may be damaged.';
{$IFDEF LINUX}
  // close_range(2), Linux 5.9 and later; the same number on every architecture
  // but alpha.
  csSyscallCloseRange = 436;
{$ENDIF}

function JoinArrays(const Parts: array of TStringArray): TStringArray;
var
  PartPos, ItemPos, Count: integer;
begin
  Count := 0;
  for PartPos := 0 to High(Parts) do Inc(Count, Length(Parts[PartPos]));
  SetLength(Result, Count);
  Count := 0;
  for PartPos := 0 to High(Parts) do
    for ItemPos := 0 to High(Parts[PartPos]) do
    begin
      Result[Count] := Parts[PartPos][ItemPos];
      Inc(Count);
    end;
end;

function FfmpegInputArguments(const Demuxer, FileName: string): TStringArray;
begin
  // "file:" keeps a name with ':' from naming another protocol.
  Result := TStringArray.Create('-protocol_whitelist', 'file', '-f', Demuxer,
    '-i', 'file:' + FileName);
end;

function FfmpegOutputArguments(const Muxer, FileName: string): TStringArray;
begin
  Result := TStringArray.Create('-f', Muxer, '-y', 'file:' + FileName);
end;

function FfmpegMp3Arguments(const WavFileName, Mp3TempName: string): TStringArray;
begin
  // The first audio stream only, no metadata copied from the WAV; LAME VBR
  // quality 2 (about 190 kbit/s for stereo), the sample rate kept.
  Result := JoinArrays([FfmpegInputArguments('wav', WavFileName),
    TStringArray.Create('-map', '0:a:0', '-map_metadata', '-1', '-codec:a',
      csWebUIMp3EncoderName, '-q:a', '2'),
    FfmpegOutputArguments('mp3', Mp3TempName)]);
end;

// The last line of Text that is not empty, at most 300 characters.
function LastOutputLine(const Text: string): string;
var
  Lines: TStringList;
  LinePos: integer;
begin
  Result := '';
  Lines := TStringList.Create;
  try
    Lines.Text := Text;
    for LinePos := Lines.Count - 1 downto 0 do
      if Trim(Lines[LinePos]) <> '' then
      begin
        Result := Trim(Lines[LinePos]);
        break;
      end;
  finally
    Lines.Free;
  end;
  if Length(Result) > 300 then Result := Copy(Result, 1, 300) + '...';
end;

{ TWebUIFfmpegRun }

constructor TWebUIFfmpegRun.Create(const AExePath: string;
  const Arguments: array of string; ATimeLimitMs: integer);
var
  ArgPos: integer;
begin
  inherited Create;
  FExePath := AExePath;
  FTimeLimitMs := ATimeLimitMs;
  KeptOutputBytes := csWebUIFfmpegKeptOutputBytes;
  FArguments := TStringList.Create;
  for ArgPos := 0 to High(csGlobalFlags) do FArguments.Add(csGlobalFlags[ArgPos]);
  for ArgPos := 0 to High(Arguments) do FArguments.Add(Arguments[ArgPos]);
end;

destructor TWebUIFfmpegRun.Destroy;
begin
  FArguments.Free;
  inherited Destroy;
end;

procedure TWebUIFfmpegRun.Cancel();
begin
  InterLockedExchange(FCancelRequested, 1);
end;

procedure TWebUIFfmpegRun.KeepOutput(const Chunk: string);
begin
  FOutput := FOutput + Chunk;
  if Length(FOutput) > KeptOutputBytes then
    Delete(FOutput, 1, Length(FOutput) - KeptOutputBytes);
end;

procedure TWebUIFfmpegRun.CloseInheritedFiles(Sender: TObject);
{$IFDEF UNIX}
var
  Limit: TRLimit;
  MaxFilePos, FilePos: cint;
begin
  // System calls only (no memory is allocated between fork and exec): the
  // listening socket, the connections and open files stay with the server.
  {$IFDEF LINUX}
  if do_syscall(csSyscallCloseRange, 3, TSysParam(High(cuint)), 0) = 0 then
    exit;
  {$ENDIF}
  MaxFilePos := 65535;
  if (fpGetRLimit(RLIMIT_NOFILE, @Limit) = 0) and
    (Limit.rlim_cur < 65536) then MaxFilePos := cint(Limit.rlim_cur) - 1;
  for FilePos := 3 to MaxFilePos do fpClose(FilePos);
end;
{$ELSE}
begin
end;
{$ENDIF}

function TWebUIFfmpegRun.Execute(const What, Advice: string;
  out FailureText: string): boolean;
var
  Child: TProcess;
  Buffer: string;
  StopTick: QWord;
  ReadCount, EnvPos, ExitCode: integer;
  IsStopping, IsSignalled: boolean;

  procedure ReadAvailable();
  begin
    while Child.Output.NumBytesAvailable > 0 do
    begin
      ReadCount := Child.Output.Read(Buffer[1], Length(Buffer));
      if ReadCount <= 0 then break;
      KeepOutput(Copy(Buffer, 1, ReadCount));
    end;
  end;

begin
  Result := false;
  FailureText := '';
  FOutput := '';
  FIsTimedOut := false;
  FIsCancelled := false;
  IsSignalled := false;
  SetLength(Buffer, 4096);
  Child := TProcess.Create(nil);
  try
    Child.Executable := FExePath;
    Child.Parameters.Assign(FArguments);
    // One pipe for both streams: read in one loop, no deadlock on a full pipe.
    Child.Options := [poUsePipes, poStderrToOutPut, poNoConsole];
    Child.OnForkEvent := @CloseInheritedFiles;
    Child.Environment.Add('LC_ALL=C');
    for EnvPos := 0 to High(csKeptEnvironment) do
      if GetEnvironmentVariable(csKeptEnvironment[EnvPos]) <> '' then
        Child.Environment.Add(csKeptEnvironment[EnvPos] + '=' +
          GetEnvironmentVariable(csKeptEnvironment[EnvPos]));
    try
      Child.Execute();
    except
      on E: Exception do
      begin
        FailureText := Format('%s: the program %s could not be started (%s).',
          [What, FExePath, E.Message]) + Advice;
        exit;
      end;
    end;
    Child.CloseInput();
    StopTick := GetTickCount64() + QWord(FTimeLimitMs);
    IsStopping := false;
    while Child.Running do
    begin
      ReadAvailable();
      if not IsStopping then
      begin
        if (InterLockedExchangeAdd(FCancelRequested, 0) <> 0) or
          (Assigned(StopCheck) and StopCheck()) then FIsCancelled := true
        else if GetTickCount64() > StopTick then FIsTimedOut := true;
        if FIsCancelled or FIsTimedOut then
        begin
          IsStopping := true;
          StopTick := GetTickCount64() + csWebUIFfmpegTermWaitMs;
          {$IFDEF UNIX}
          // ffmpeg ends at its next step on SIGTERM; SIGKILL follows below.
          fpKill(Child.ProcessID, SIGTERM);
          {$ELSE}
          Child.Terminate(1);
          {$ENDIF}
        end;
      end
      {$IFDEF UNIX}
      else if GetTickCount64() > StopTick then
      begin
        fpKill(Child.ProcessID, SIGKILL);
        StopTick := High(QWord);
      end
      {$ENDIF};
      if Child.Output.NumBytesAvailable = 0 then Sleep(10);
    end;
    ReadAvailable();
    // TProcess.ExitCode is 0 for a program a signal ended: read the status.
    {$IFDEF UNIX}
    IsSignalled := not wifexited(Child.ExitStatus);
    if IsSignalled then ExitCode := wtermsig(Child.ExitStatus)
    else ExitCode := wexitstatus(Child.ExitStatus);
    {$ELSE}
    ExitCode := Child.ExitStatus;
    {$ENDIF}
  finally
    Child.Free;
  end;
  if FIsCancelled then FailureText := What + ': it was stopped.'
  else if FIsTimedOut then
    FailureText := Format('%s: ffmpeg did not finish within %d seconds.',
      [What, FTimeLimitMs div 1000]) + Advice
  else if IsSignalled then
    FailureText := Format('%s: ffmpeg was ended by the system (signal %d),' +
      ' for example for lack of memory or a fault in ffmpeg.', [What,
      ExitCode]) + Advice
  else if ExitCode <> 0 then
  begin
    FailureText := Format('%s: ffmpeg stopped with exit code %d', [What,
      ExitCode]);
    if LastOutputLine(FOutput) <> '' then
      FailureText := FailureText + ' ("' + LastOutputLine(FOutput) + '")';
    FailureText := FailureText + '.' + Advice;
  end
  else Result := true;
end;

{ TWebUIFfmpeg }

// True for "/usr/bin", "C:\x", "\\server\x"; false for "", "." and "bin".
function IsAbsoluteFolder(const Folder: string): boolean;
begin
  {$IFDEF WINDOWS}
  Result := ((Length(Folder) >= 3) and (Folder[2] = ':') and
    (Folder[3] in ['\', '/'])) or (Copy(Folder, 1, 2) = '\\');
  {$ELSE}
  Result := (Folder <> '') and (Folder[1] = '/');
  {$ENDIF}
end;

// True when FileName is a file this user may run (Unix: the x bit).
function IsRunnableFile(const FileName: string): boolean;
begin
  Result := FileExists(FileName) and not DirectoryExists(FileName);
  {$IFDEF UNIX}
  Result := Result and (fpAccess(PChar(FileName), X_OK) = 0);
  {$ENDIF}
end;

// Folder/Name of the first absolute folder of SearchPath that holds a runnable
// Name, or ''. Relative entries are skipped; quotes around an entry removed.
function FindProgramOnPath(const Name, SearchPath: string): string;
var
  Folders: TStringArray;
  Folder: string;
  FolderPos: integer;
begin
  Folders := SearchPath.Split(PathSeparator);
  for FolderPos := 0 to High(Folders) do
  begin
    Folder := Folders[FolderPos];
    {$IFDEF WINDOWS}
    Folder := StringReplace(Folder, '"', '', [rfReplaceAll]);
    {$ENDIF}
    if not IsAbsoluteFolder(Folder) then continue;
    Result := IncludeTrailingPathDelimiter(Folder) + Name;
    if IsRunnableFile(Result) then exit;
  end;
  Result := '';
end;

constructor TWebUIFfmpeg.Create(const OptionPath, SearchPath: string);
var
  Run: TWebUIFfmpegRun;
  FailureText, FirstLine: string;
  Lines: TStringList;
  LinePos, CopyrightPos: integer;
  IsListed: boolean;
begin
  inherited Create;
  FPath := '';
  if OptionPath <> '' then
  begin
    if DirectoryExists(OptionPath) then
      FUnavailableText := Format('This needs the program ffmpeg, but %s, given' +
        ' with --ffmpeg, is a folder. Give the path of the ffmpeg program' +
        ' itself, or leave --ffmpeg out to use the one on the PATH, then start' +
        ' this program again.', [OptionPath])
    else if not FileExists(OptionPath) then
      FUnavailableText := Format('This needs the program ffmpeg, but the file' +
        ' given with --ffmpeg, %s, does not exist. Give the path of the ffmpeg' +
        ' program, or leave --ffmpeg out to use the one on the PATH, then' +
        ' start this program again.', [OptionPath])
    else FPath := ExpandFileName(OptionPath);
  end
  else
  begin
    FPath := FindProgramOnPath({$IFDEF WINDOWS}'ffmpeg.exe'{$ELSE}'ffmpeg'{$ENDIF},
      SearchPath);
    if FPath = '' then
      FUnavailableText := 'This needs the program ffmpeg, which was not' +
      ' found on this computer.' + csInstallAdvice;
  end;
  if FPath <> '' then
  begin
    Run := TWebUIFfmpegRun.Create(FPath, ['-version'],
      csWebUIFfmpegProbeTimeLimitMs);
    try
      if Run.Execute('it did not run', '', FailureText) then
      begin
        Lines := TStringList.Create;
        try
          Lines.Text := Run.Output;
          FirstLine := '';
          if Lines.Count > 0 then FirstLine := Trim(Lines[0]);
        finally
          Lines.Free;
        end;
        if Pos('ffmpeg version ', FirstLine) = 1 then
        begin
          FVersion := Copy(FirstLine, Length('ffmpeg version ') + 1, MaxInt);
          CopyrightPos := Pos(' Copyright', FVersion);
          if CopyrightPos > 0 then FVersion := Copy(FVersion, 1, CopyrightPos - 1);
        end
        else FailureText := Format('it does not answer -version as ffmpeg' +
          ' does ("%s").', [LastOutputLine(FirstLine)]);
      end;
    finally
      Run.Free;
    end;
    if FVersion = '' then
    begin
      FUnavailableText := 'This needs the program ffmpeg, but ' + FPath +
        ' could not be used: ' + FailureText + csInstallAdvice;
      FPath := '';
    end;
  end;
  if FVersion = '' then
  begin
    FMp3UnavailableText := FUnavailableText;
    exit;
  end;
  Run := TWebUIFfmpegRun.Create(FPath, ['-encoders'],
    csWebUIFfmpegProbeTimeLimitMs);
  try
    // The whole list: libmp3lame need not be among its last lines.
    Run.KeptOutputBytes := csWebUIFfmpegProbeOutputBytes;
    IsListed := Run.Execute('ffmpeg -encoders failed', '', FailureText);
    if IsListed then
    begin
      Lines := TStringList.Create;
      try
        Lines.Text := Run.Output;
        for LinePos := 0 to Lines.Count - 1 do
          if Pos(' ' + csWebUIMp3EncoderName + ' ', Lines[LinePos] + ' ') > 0
            then FHasMp3Encoder := true;
      finally
        Lines.Free;
      end;
    end;
  finally
    Run.Free;
  end;
  if not IsListed then
    FMp3UnavailableText := Format('The ffmpeg on this computer (%s, version' +
      ' %s) did not list its encoders, so this program cannot tell whether it' +
      ' makes MP3 files (%s). Start this program again; if it happens again,' +
      ' install ffmpeg again.', [FPath, FVersion, FailureText])
  else if not FHasMp3Encoder then
    FMp3UnavailableText := Format('The ffmpeg on this computer (%s, version' +
      ' %s) cannot make MP3 files: it was built without the MP3 encoder %s.' +
      ' Install an ffmpeg that has %s (most packages do), then start this' +
      ' program again.', [FPath, FVersion, csWebUIMp3EncoderName,
      csWebUIMp3EncoderName]);
end;

function TWebUIFfmpeg.IsAvailable(): boolean;
begin
  Result := FVersion <> '';
end;

function TWebUIFfmpeg.StartLine(): string;
begin
  if not IsAvailable() then
    Exit('ffmpeg:            cannot be used; Save as MP3 is off. ' +
      FUnavailableText);
  Result := Format('ffmpeg:            %s (version %s)', [FPath, FVersion]);
  if FHasMp3Encoder then Result := Result + ', MP3 encoder ' +
    csWebUIMp3EncoderName
  else Result := Result + '; Save as MP3 is off. ' + FMp3UnavailableText;
end;

function TWebUIFfmpeg.StatusJSON(): TJSONObject;

  function TextOrNull(const Text: string): TJSONData;
  begin
    if Text = '' then Result := TJSONNull.Create()
    else Result := TJSONString.Create(Text);
  end;

begin
  Result := TJSONObject.Create(['available', IsAvailable(),
    'mp3_encoder', FHasMp3Encoder]);
  Result.Add('version', TextOrNull(FVersion));
  Result.Add('path', TextOrNull(FPath));
  Result.Add('unavailable_text', TextOrNull(FUnavailableText));
  Result.Add('mp3_unavailable_text', TextOrNull(FMp3UnavailableText));
end;

{ TWebUIFfmpegFeature }

constructor TWebUIFfmpegFeature.Create(AStore: TWebUIOutputStore;
  AFfmpeg: TWebUIFfmpeg);
begin
  inherited Create;
  FStore := AStore;
  FFfmpeg := AFfmpeg;
  FMp3Lock := TCriticalSection.Create;
end;

destructor TWebUIFfmpegFeature.Destroy;
begin
  FMp3Lock.Free;
  inherited Destroy;
end;

procedure TWebUIFfmpegFeature.RegisterRoutes();
begin
  Handler.AddRoute('POST', '/api/outputs/', @HandleMp3);
end;

procedure TWebUIFfmpegFeature.AddSystemFields(Reply: TJSONObject);
begin
  Reply.Add('ffmpeg', FFfmpeg.StatusJSON());
end;

function TWebUIFfmpegFeature.IsStopping(): boolean;
begin
  Result := (Handler <> nil) and Handler.StopRequested();
end;

function TWebUIFfmpegFeature.MakeMp3(const Kind, Id: string;
  out Mp3Name: string; out IsMade: boolean; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Item: TJSONObject;
  WavName, TempName, FailureText: string;
  Run: TWebUIFfmpegRun;
begin
  Mp3Name := '';
  IsMade := false;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Item := FStore.ItemJSON(Kind, Id);
  if Item = nil then
    Exit(WebUIRefuse(404, 'unknown_output', 'There is no such output; it may' +
      ' be deleted already. Reload the page to see the current list.', Status,
      ErrorCode, ErrorText));
  try
    WavName := Item.Get('file', '');
  finally
    Item.Free;
  end;
  if LowerCase(ExtractFileExt(WavName)) <> '.wav' then
    Exit(WebUIRefuse(400, 'not_audio', 'This output is not a sound clip, so' +
      ' it cannot be saved as MP3.', Status, ErrorCode, ErrorText));
  if not FFfmpeg.IsAvailable() then
    Exit(WebUIRefuse(409, 'ffmpeg_missing', FFfmpeg.UnavailableText, Status,
      ErrorCode, ErrorText));
  if not FFfmpeg.HasMp3Encoder then
    Exit(WebUIRefuse(409, 'mp3_encoder_missing', FFfmpeg.Mp3UnavailableText,
      Status, ErrorCode, ErrorText));
  Mp3Name := Id + '.mp3';
  FMp3Lock.Enter;
  try
    if FileExists(FStore.ItemFileName(Kind, Id, 'mp3')) then Exit(true);
    // A request that waited for the lock while the program began to stop.
    if IsStopping() then
      Exit(WebUIRefuse(503, 'stopping', csWebUIStoppingText, Status,
        ErrorCode, ErrorText));
    TempName := FStore.TempFileName(Kind, Id, 'mp3');
    Run := TWebUIFfmpegRun.Create(FFfmpeg.Path, FfmpegMp3Arguments(
      FStore.KindDir(Kind) + WavName, TempName), csWebUIMp3TimeLimitMs);
    try
      Run.StopCheck := @IsStopping;
      Result := Run.Execute('The MP3 was not made', csDamagedAdvice,
        FailureText);
    finally
      Run.Free;
    end;
    if Result and (FileByteSize(TempName) <= 0) then
    begin
      Result := false;
      FailureText := 'The MP3 was not made: ffmpeg ended without writing it.' +
        csDamagedAdvice;
    end;
    if not Result then
    begin
      DeleteFile(TempName);
      Exit(WebUIRefuse(500, 'mp3_failed', FailureText, Status, ErrorCode,
        ErrorText));
    end;
    // Renamed only while the output still exists (a Delete may have come).
    if not FStore.PublishItemFile(Kind, Id, 'mp3') then
      Exit(WebUIRefuse(404, 'unknown_output', 'The output was deleted while' +
        ' its MP3 was made. Reload the page to see the current list.', Status,
        ErrorCode, ErrorText));
    IsMade := true;
  finally
    FMp3Lock.Leave;
  end;
end;

procedure TWebUIFfmpegFeature.HandleMp3(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Parts: TStringArray;
  Mp3Name, ErrorCode, ErrorText: string;
  IsMade: boolean;
  Status: integer;
  StartTick: QWord;
  Reply: TJSONObject;
begin
  Parts := PathRest.Split('/');
  if (Length(Parts) <> 3) or (Parts[2] <> 'mp3') or
    not IsWebUIOutputKind(Parts[0]) then
  begin
    SendError(AResponse, 404, 'No such address: POST ' +
      RequestPath(ARequest) + '.');
    exit;
  end;
  StartTick := GetTickCount64();
  if not MakeMp3(Parts[0], Parts[1], Mp3Name, IsMade, Status, ErrorCode,
    ErrorText) then
  begin
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs(), 'kind', Parts[0],
    'id', Parts[1], 'file', Mp3Name, 'url', csWebUIFilesURL + Parts[0] + '/' +
    Mp3Name, 'made', IsMade]);
  Reply.Add('bytes', TJSONInt64Number.Create(FileByteSize(
    FStore.ItemFileName(Parts[0], Parts[1], 'mp3'))));
  if IsMade then Reply.Add('encode_ms', TJSONInt64Number.Create(
    GetTickCount64() - StartTick));
  SendJSON(AResponse, 200, Reply);
end;

end.
