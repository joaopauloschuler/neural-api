unit uwebuioptions;

(*
uwebuioptions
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

// uwebuioptions -- the WebUIServer command line: the options record, its
// parser, the default folders and the usage text.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, neuralchatengine;

const
  csWebUIProgramName = 'WebUIServer';
  csWebUIVersion = '0.1.0';
  csWebUIDefaultHost = '127.0.0.1';
  // ChatServer listens on 8080 by default; the web UI uses the next free decade.
  csWebUIDefaultPort = 8090;
  csWebUIDataEnvVar = 'NEURAL_API_WEBUI_DATA';
  // The data folder subtree served under /files/.
  csWebUIOutputsFolder = 'outputs';
  // The checkpoint catalogue below the repository folder.
  csWebUICatalogueRelativePath = 'webui/checkpoints.json';
  // ChatServer flags the web UI takes for every chat checkpoint it loads
  // (ParseChatServerArgs reads them): without a value, then with one.
  csWebUIChatFlags: array[0..6] of string = ('--fp32', '--int8', '--int4',
    '--kv-int8', '--kv-fp32', '--gpu', '--cpu');
  csWebUIChatValueFlags: array[0..3] of string = ('--ctx', '--max-threads',
    '--gpu-platform', '--gpu-device');

type
  // The OpenCL offload of every model the program runs (--gpu / --cpu,
  // --gpu-platform, --gpu-device): chat, music and image.
  TWebUIOpenCLChoice = record
    IsEnabled: boolean;
    PlatformIndex, DeviceIndex: integer;
  end;

  TWebUIOptions = record
    Host: string;
    Port: integer;
    CheckpointDir: string;   // '' = the neuralhfhub default (HubGetCacheDir)
    DataDir: string;         // absolute
    ClientDir: string;       // absolute; holds index.html
    CatalogueFile: string;   // absolute; the checkpoint catalogue
    // Test hook: downloads go to this server instead of huggingface.co.
    TestHubEndpoint: string;
    // Test hook: the chat job waits this long after each token and each
    // prompt window (UI checks).
    TestChatTokenDelayMs: integer;
    // Test hook: a speech, music or image job waits this long after each
    // generation step and twice while loading (UI checks of progress, Stop).
    TestStepDelayMs: integer;
    // Test hook: a music job decodes this many EnCodec frames per second of
    // the length asked (0 = the codec's frame rate), so a tiny test model fits.
    TestMusicFrameRate: integer;
    DebugEndpoints: boolean;
    // Launch options of every chat checkpoint load (ModelDir empty); read
    // them through WebUIChatLaunchOptions, which applies OpenCL.
    ChatOptions: TChatOptions;
    OpenCL: TWebUIOpenCLChoice;
    ShowHelp: boolean;
    SelfTest: boolean;
    ErrorMsg: string;        // set when ParseWebUIOptions returns false
  end;

// NEURAL_API_WEBUI_DATA > $XDG_DATA_HOME/neural-api/webui >
// ~/.local/share/neural-api/webui (the HubGetCacheDir resolution style).
function WebUIDefaultDataDir(): string;
// The file RelativePath ('/'-separated) below the current folder, else below
// the executable's folder or one of its parents; '' when none has it.
function FindWebUIFile(const RelativePath: string): string;
// The folder of FindWebUIFile('webui/client/index.html'), or ''.
function WebUIDefaultClientDir(): string;
// FindWebUIFile(csWebUICatalogueRelativePath), or ''.
function WebUIDefaultCatalogueFile(): string;
// Fills Opt from Args (ParamStr(1..)); false + Opt.ErrorMsg on a bad flag or
// a client folder that cannot be found. Paths come back absolute.
function ParseWebUIOptions(Args: TStrings; out Opt: TWebUIOptions): boolean;
// Opt.ChatOptions with the OpenCL choice of Opt.OpenCL.
function WebUIChatLaunchOptions(const Opt: TWebUIOptions): TChatOptions;
procedure PrintWebUIUsage();

implementation

function WebUIDefaultDataDir(): string;
var
  Base: string;
begin
  Result := GetEnvironmentVariable(csWebUIDataEnvVar);
  if Result <> '' then Exit(ExpandFileName(Result));
  Base := GetEnvironmentVariable('XDG_DATA_HOME');
  if Base = '' then
    Base := IncludeTrailingPathDelimiter(GetUserDir) + '.local' +
      DirectorySeparator + 'share';
  Result := IncludeTrailingPathDelimiter(Base) + 'neural-api' +
    DirectorySeparator + 'webui';
end;

function FindWebUIFile(const RelativePath: string): string;
var
  SearchDir, ParentDir, LocalRelativePath: string;

  // StartDir/RelativePath when that file exists, else ''.
  function FileBelow(const StartDir: string): string;
  begin
    Result := ExpandFileName(IncludeTrailingPathDelimiter(StartDir) +
      LocalRelativePath);
    if not FileExists(Result) then Result := '';
  end;

begin
  LocalRelativePath := StringReplace(RelativePath, '/', DirectorySeparator,
    [rfReplaceAll]);
  Result := FileBelow(GetCurrentDir);
  if Result <> '' then exit;
  SearchDir := ExcludeTrailingPathDelimiter(ExtractFileDir(ExpandFileName(ParamStr(0))));
  while SearchDir <> '' do
  begin
    Result := FileBelow(SearchDir);
    if Result <> '' then exit;
    ParentDir := ExcludeTrailingPathDelimiter(ExtractFileDir(SearchDir));
    if ParentDir = SearchDir then break;
    SearchDir := ParentDir;
  end;
  Result := '';
end;

function WebUIDefaultClientDir(): string;
begin
  Result := ExtractFileDir(FindWebUIFile('webui/client/index.html'));
end;

function WebUIDefaultCatalogueFile(): string;
begin
  Result := FindWebUIFile(csWebUICatalogueRelativePath);
end;

function ParseWebUIOptions(Args: TStrings; out Opt: TWebUIOptions): boolean;
var
  ArgPos: integer;
  Flag: string;

  // The value after Flag; false + ErrorMsg when Args ends first.
  function TakeValue(out Value: string): boolean;
  begin
    Result := ArgPos + 1 < Args.Count;
    if Result then
    begin
      Inc(ArgPos);
      Value := Args[ArgPos];
    end
    else
      Opt.ErrorMsg := Flag + ' needs a value';
  end;

  // The milliseconds (0 to 10000) after Flag; false with Opt.ErrorMsg.
  function TakeDelayMs(out DelayMs: integer): boolean;
  var
    DelayText: string;
  begin
    DelayMs := 0;
    Result := TakeValue(DelayText);
    if not Result then exit;
    DelayMs := StrToIntDef(DelayText, -1);
    Result := (DelayMs >= 0) and (DelayMs <= 10000);
    if not Result then
      Opt.ErrorMsg := Flag + ' needs milliseconds from 0 to 10000, not "' +
        DelayText + '"';
  end;

  function IsListed(const Names: array of string): boolean;
  var
    NamePos: integer;
  begin
    for NamePos := 0 to High(Names) do
      if Names[NamePos] = Flag then Exit(true);
    Result := false;
  end;

var
  Value: string;
  PortNumber: integer;
  ChatArgs: TStringList;
begin
  Result := false;
  ChatArgs := TStringList.Create;
  try
    Opt.Host := csWebUIDefaultHost;
    Opt.Port := csWebUIDefaultPort;
    Opt.CheckpointDir := '';
    Opt.DataDir := '';
    Opt.ClientDir := '';
    Opt.CatalogueFile := '';
    Opt.TestHubEndpoint := '';
    Opt.TestChatTokenDelayMs := 0;
    Opt.TestStepDelayMs := 0;
    Opt.TestMusicFrameRate := 0;
    Opt.DebugEndpoints := false;
    Opt.ShowHelp := false;
    Opt.SelfTest := false;
    Opt.ErrorMsg := '';
    ArgPos := 0;
    while ArgPos < Args.Count do
    begin
      Flag := Args[ArgPos];
      if (Flag = '--help') or (Flag = '-h') then Opt.ShowHelp := true
      else if Flag = '--selftest' then Opt.SelfTest := true
      else if Flag = '--debug-endpoints' then Opt.DebugEndpoints := true
      else if Flag = '--host' then
      begin
        if not TakeValue(Value) then exit;
        if Value = '' then
        begin
          Opt.ErrorMsg := '--host needs an address such as 127.0.0.1';
          exit;
        end;
        Opt.Host := Value;
      end
      else if Flag = '--port' then
      begin
        if not TakeValue(Value) then exit;
        PortNumber := StrToIntDef(Value, -1);
        if (PortNumber < 1) or (PortNumber > 65535) then
        begin
          Opt.ErrorMsg := '--port must be a number from 1 to 65535, not "' +
            Value + '"';
          exit;
        end;
        Opt.Port := PortNumber;
      end
      else if Flag = '--checkpoint-dir' then
      begin
        if not TakeValue(Value) then exit;
        Opt.CheckpointDir := ExpandFileName(Value);
      end
      else if Flag = '--data-dir' then
      begin
        if not TakeValue(Value) then exit;
        Opt.DataDir := ExpandFileName(Value);
      end
      else if Flag = '--client-dir' then
      begin
        if not TakeValue(Value) then exit;
        Opt.ClientDir := ExpandFileName(Value);
        if not FileExists(IncludeTrailingPathDelimiter(Opt.ClientDir) +
          'index.html') then
        begin
          Opt.ErrorMsg := '--client-dir ' + Opt.ClientDir +
            ' has no index.html; give the webui/client folder of the repository';
          exit;
        end;
      end
      else if Flag = '--catalogue' then
      begin
        if not TakeValue(Value) then exit;
        Opt.CatalogueFile := ExpandFileName(Value);
        if not FileExists(Opt.CatalogueFile) then
        begin
          Opt.ErrorMsg := '--catalogue ' + Opt.CatalogueFile + ' does not exist';
          exit;
        end;
      end
      else if Flag = '--test-hub-endpoint' then
      begin
        if not TakeValue(Value) then exit;
        if (Pos('http://', Value) <> 1) and (Pos('https://', Value) <> 1) then
        begin
          Opt.ErrorMsg := '--test-hub-endpoint needs an http:// address, not "' +
            Value + '"';
          exit;
        end;
        Opt.TestHubEndpoint := Value;
      end
      else if Flag = '--test-chat-token-delay' then
      begin
        if not TakeDelayMs(Opt.TestChatTokenDelayMs) then exit;
      end
      else if Flag = '--test-step-delay' then
      begin
        if not TakeDelayMs(Opt.TestStepDelayMs) then exit;
      end
      else if Flag = '--test-music-frame-rate' then
      begin
        if not TakeValue(Value) then exit;
        Opt.TestMusicFrameRate := StrToIntDef(Value, -1);
        if (Opt.TestMusicFrameRate < 1) or (Opt.TestMusicFrameRate > 100) then
        begin
          Opt.ErrorMsg := '--test-music-frame-rate needs a number from 1 to' +
            ' 100, not "' + Value + '"';
          exit;
        end;
      end
      else if IsListed(csWebUIChatFlags) then ChatArgs.Add(Flag)
      else if IsListed(csWebUIChatValueFlags) then
      begin
        if not TakeValue(Value) then exit;
        ChatArgs.Add(Flag);
        ChatArgs.Add(Value);
      end
      else
      begin
        Opt.ErrorMsg := 'unknown option "' + Flag + '"';
        exit;
      end;
      Inc(ArgPos);
    end;
    if not ParseChatServerArgs(ChatArgs, Opt.ChatOptions) then
    begin
      Opt.ErrorMsg := Opt.ChatOptions.ErrorMsg;
      exit;
    end;
    Opt.OpenCL.IsEnabled := Opt.ChatOptions.Gpu;
    Opt.OpenCL.PlatformIndex := Opt.ChatOptions.GpuPlatform;
    Opt.OpenCL.DeviceIndex := Opt.ChatOptions.GpuDevice;
    if Opt.DataDir = '' then Opt.DataDir := WebUIDefaultDataDir();
    // --help and --selftest need no client folder.
    if (Opt.ClientDir = '') and not (Opt.ShowHelp or Opt.SelfTest) then
    begin
      Opt.ClientDir := WebUIDefaultClientDir();
      if Opt.ClientDir = '' then
      begin
        Opt.ErrorMsg := 'cannot find the browser files (webui/client/index.html)' +
          ' below the current folder or the program''s folder; start the' +
          ' program from the repository folder or pass --client-dir';
        exit;
      end;
    end;
    if (Opt.CatalogueFile = '') and not (Opt.ShowHelp or Opt.SelfTest) then
    begin
      Opt.CatalogueFile := WebUIDefaultCatalogueFile();
      if Opt.CatalogueFile = '' then
      begin
        Opt.ErrorMsg := 'cannot find the model list (' +
          csWebUICatalogueRelativePath + ') below the current folder or the' +
          ' program''s folder; start the program from the repository folder or' +
          ' pass --catalogue';
        exit;
      end;
    end;
    Result := true;
  finally
    ChatArgs.Free;
  end;
end;

function WebUIChatLaunchOptions(const Opt: TWebUIOptions): TChatOptions;
begin
  Result := Opt.ChatOptions;
  Result.Gpu := Opt.OpenCL.IsEnabled;
  Result.GpuPlatform := Opt.OpenCL.PlatformIndex;
  Result.GpuDevice := Opt.OpenCL.DeviceIndex;
end;

procedure PrintWebUIUsage();
begin
  WriteLn('Usage: ', csWebUIProgramName, ' [options]');
  WriteLn;
  WriteLn('The browser user interface of the CAI Neural API: chat, speech, music');
  WriteLn('and image generation on this computer. Open http://HOST:PORT/ in a browser.');
  WriteLn;
  WriteLn('Options:');
  WriteLn('  --host ADDR            listen address (default ', csWebUIDefaultHost,
    ', this computer only)');
  WriteLn('  --port N               listen port (default ', csWebUIDefaultPort, ')');
  WriteLn('  --checkpoint-dir DIR   checkpoint folder (default: the download cache,');
  WriteLn('                         NEURAL_API_HUB_CACHE or ~/.cache/neural-api/hub)');
  WriteLn('  --data-dir DIR         folder for the results (default: ',
    csWebUIDataEnvVar, ',');
  WriteLn('                         else $XDG_DATA_HOME/neural-api/webui,');
  WriteLn('                         else ~/.local/share/neural-api/webui)');
  WriteLn('  --client-dir DIR       browser files (default: webui/client found below');
  WriteLn('                         the current folder or the program''s folder)');
  WriteLn('  --catalogue FILE       the model list (default: ', csWebUICatalogueRelativePath);
  WriteLn('                         found like --client-dir)');
  WriteLn('  --test-hub-endpoint URL  download from this test server instead of');
  WriteLn('                         huggingface.co and GitHub (for UI checks)');
  WriteLn('  --debug-endpoints      enable POST /api/debug/job (fake jobs for UI checks)');
  WriteLn('  --test-chat-token-delay MS  wait MS after each chat token and each');
  WriteLn('                         prompt window (for UI checks)');
  WriteLn('  --test-step-delay MS   wait MS after each speech, music or image step');
  WriteLn('                         and twice while loading (for UI checks)');
  WriteLn('  --test-music-frame-rate N  a music job makes N frames per second asked');
  WriteLn('                         (a tiny test model stands in for MusicGen)');
  WriteLn('  --selftest             run the offline checks and exit');
  WriteLn('  --help                 show this text');
  WriteLn;
  WriteLn('Chat model options (ChatServer''s flags and defaults; every chat model):');
  WriteLn('  --int8 | --int4 | --fp32  weight storage (default int8)');
  WriteLn('  --kv-int8 | --kv-fp32  KV cache storage (default: int8 unless --fp32)');
  WriteLn('  --ctx N                context length in tokens (default: the model''s,');
  WriteLn('                         at most 32768)');
  WriteLn('  --max-threads N        CPU threads (default: all)');
  WriteLn('  --gpu | --cpu          OpenCL offload on or off, also of the music and');
  WriteLn('                         image models (default: on when built with OpenCL)');
  WriteLn('  --gpu-platform N, --gpu-device N  OpenCL platform and device (default 0)');
end;

end.
