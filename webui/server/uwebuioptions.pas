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
  // --host with this value listens on every IPv4 network of the computer.
  csWebUIAllNetworksHost = '0.0.0.0';
  // ChatServer listens on 8080 by default; the web UI uses the next free decade.
  csWebUIDefaultPort = 8090;
  csWebUIDataEnvVar = 'NEURAL_API_WEBUI_DATA';
  // The data folder subtree served under /files/.
  csWebUIOutputsFolder = 'outputs';
  // The checkpoint catalogue folder below the repository folder.
  csWebUICatalogueRelativePath = 'webui/catalogue';
  // ChatServer flags the web UI takes for every chat checkpoint it loads
  // (ParseChatServerArgs reads them): without a value, then with one. The
  // flags of the engine settings are parsed apart (csWebUIEngineSettingFlags).
  csWebUIChatFlags: array[0..1] of string = ('--kv-int8', '--kv-fp32');
  csWebUIChatValueFlags: array[0..3] of string = ('--ctx', '--max-threads',
    '--gpu-platform', '--gpu-device');
  // The engine settings file in the data folder (GET/POST /api/settings).
  csWebUIEngineSettingsFile = 'engine-settings.json';
  // Widest prefill window the page may choose (the width-N twin holds N rows
  // of activations per layer).
  csWebUIMaxPrefillWindow = 256;
  // The parts of --selftest, in the order they run (RunWebUISelfTest).
  csWebUISelfTestSections: array[0..63] of string = (
    'options', 'paths', 'content-types', 'jobs', 'slot', 'server',
    'catalogue', 'catalogue-folder', 'models', 'added-models', 'settings',
    'chat', 'missing-files', 'coder', 'outputs', 'kept-outputs', 'generate',
    'speech', 'music',
    'synth', 'studio', 'ffmpeg', 'video', 'image', 'image-styles', 'uploads',
    'upscale', 'image-edit', 'whisper-parts', 'subtitles', 'transcribe', 'sound-check', 'cutout',
    'colorize', 'blur', 'detect', 'erase', 'translate', 'describe', 'datasets',
    'folder-uploads', 'classifiers', 'classifier-files', 'hub-datasets',
    'sort-texts', 'text-tables', 'predict-column', 'forecast',
    'find-duplicates', 'match-tables', 'label-texts', 'group-rows',
    'unusual-rows', 'similar-photos', 'search-texts', 'find-photos', 'animated-gif',
    'table-totals', 'stack-tables', 'sound-mix', 'sound-noise', 'sound-cut',
    'sound-effect', 'moving-photo');

type
  // The engine settings the page can change; a flag gives the start value.
  TWebUIEngineSetting = (wesPrecision, wesUseOpenCL, wesPrefillWindow,
    wesPrefillTailWindow);
  TWebUIEngineSettingSet = set of TWebUIEngineSetting;

  TWebUIEngineSettingValues = record
    WeightMode: TChatWeightMode;   // --int4 / --int8 / --fp32
    UseOpenCL: boolean;            // --gpu / --cpu
    PrefillWindow: integer;        // --prefill-window: 0, or 2 to the max
    PrefillTailWindow: integer;    // --prefill-tail-window: 0 auto, 1 none,
                                   // else 2 to PrefillWindow - 1
  end;

  // The OpenCL offload of every model the program runs (--gpu / --cpu,
  // --gpu-platform, --gpu-device): every task but training a classifier.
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
    CataloguePath: string;   // absolute; the catalogue folder or a version 1 file
    // --ffmpeg: the ffmpeg program ('' = search the PATH); a missing file
    // turns off what needs ffmpeg (TWebUIFfmpeg), it does not stop the start.
    FfmpegPath: string;
    // --coder: the folder the coding agent works in, absolute ('' = it is off).
    CoderFolder: string;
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
    // The ChatServer flags given, without those of the engine settings.
    ChatArgs: TStringArray;
    // The start value of each engine setting (its flag, else the default)
    // and the settings a flag gave.
    EngineSettings: TWebUIEngineSettingValues;
    EngineSettingFlags: TWebUIEngineSettingSet;
    // The OpenCL platform and device; jobs take IsEnabled from the engine
    // settings (here: the start value).
    OpenCL: TWebUIOpenCLChoice;
    ShowHelp: boolean;
    SelfTest: boolean;
    // --selftest=NAME,NAME: the csWebUISelfTestSections to run; nil: all.
    SelfTestSections: TStringArray;
    ErrorMsg: string;        // set when ParseWebUIOptions returns false
  end;

// True for 127.x.x.x with all four numbers, and for localhost. Not for ::1, 127.1
// or another name: fcl-net binds what is not an IPv4 address to every network.
function IsLoopbackHost(const Host: string): boolean;
// NEURAL_API_WEBUI_DATA > $XDG_DATA_HOME/neural-api/webui >
// ~/.local/share/neural-api/webui (the HubGetCacheDir resolution style).
function WebUIDefaultDataDir(): string;
// The file or folder RelativePath ('/'-separated) below the current folder,
// else below the executable's folder or one of its parents; '' when none has it.
function FindWebUIPath(const RelativePath: string): string;
// The folder of FindWebUIPath('webui/client/index.html'), or ''.
function WebUIDefaultClientDir(): string;
// FindWebUIPath(csWebUICatalogueRelativePath), or ''.
function WebUIDefaultCataloguePath(): string;
// Fills Opt from Args (ParamStr(1..)); false + Opt.ErrorMsg on a bad flag or
// a client folder that cannot be found. Paths come back absolute.
function ParseWebUIOptions(Args: TStrings; out Opt: TWebUIOptions): boolean;
// ParseChatServerArgs of Opt.ChatArgs plus the flags of Values (a prefill
// window of csDefaultPrefillWindow is left to the engine's default rule).
function WebUIChatLaunchOptions(const Opt: TWebUIOptions;
  const Values: TWebUIEngineSettingValues; out ChatOptions: TChatOptions;
  out ErrorMsg: string): boolean;
// int4, the graphics card on, and DefaultChatOptions' prefill window (16) and
// tail window (0, automatic).
function WebUIDefaultEngineSettings(): TWebUIEngineSettingValues;
// False with the first setting out of range (PrefillWindowFault, or a window
// above 256) and its range ("must be 0 or a whole number from 2 to 256").
function IsEngineSettingInRange(const Values: TWebUIEngineSettingValues;
  out Setting: TWebUIEngineSetting; out RangeText: string): boolean;
// True when A and B hold the same value for every setting of Settings.
function IsSameEngineSettings(const A, B: TWebUIEngineSettingValues;
  Settings: TWebUIEngineSettingSet): boolean;
procedure PrintWebUIUsage();

const
  // The JSON field of each setting (GET/POST /api/settings, the file).
  csWebUIEngineSettingNames: array[TWebUIEngineSetting] of string =
    ('precision', 'use_graphics_card', 'prefill_window', 'prefill_tail_window');
  // The flag that sets each setting (the first of a pair).
  csWebUIEngineSettingFlags: array[TWebUIEngineSetting] of string =
    ('--int4', '--gpu', '--prefill-window', '--prefill-tail-window');
  // The settings each kind of loaded checkpoint is built with.
  csWebUIChatEngineSettings: TWebUIEngineSettingSet = [wesPrecision,
    wesUseOpenCL, wesPrefillWindow, wesPrefillTailWindow];
  csWebUIOpenCLEngineSettings: TWebUIEngineSettingSet = [wesUseOpenCL];

implementation

uses
  sockets, neuraldecode;

function IsLoopbackHost(const Host: string): boolean;
var
  Address: in_addr;
begin
  // The parser of TInetServer.Bind.
  Result := SameText(Host, 'localhost') or
    (TryStrToHostAddr(Host, Address) and (Address.s_addr shr 24 = 127));
end;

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

function FindWebUIPath(const RelativePath: string): string;
var
  SearchDir, ParentDir, LocalRelativePath: string;

  // StartDir/RelativePath when that file or folder exists, else ''.
  function FileBelow(const StartDir: string): string;
  begin
    Result := ExpandFileName(IncludeTrailingPathDelimiter(StartDir) +
      LocalRelativePath);
    if not (FileExists(Result) or DirectoryExists(Result)) then Result := '';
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
  Result := ExtractFileDir(FindWebUIPath('webui/client/index.html'));
end;

function WebUIDefaultCataloguePath(): string;
begin
  Result := FindWebUIPath(csWebUICatalogueRelativePath);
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

  // True when Flag is --int4, --int8 or --fp32 (ChatWeightModeName).
  function IsWeightModeFlag(out WeightMode: TChatWeightMode): boolean;
  var
    Mode: TChatWeightMode;
  begin
    for Mode := Low(TChatWeightMode) to High(TChatWeightMode) do
      if Flag = '--' + ChatWeightModeName(Mode) then
      begin
        WeightMode := Mode;
        Exit(true);
      end;
    WeightMode := Low(TChatWeightMode);
    Result := false;
  end;

  function IsListed(const Name: string; const Names: array of string): boolean;
  var
    NamePos: integer;
  begin
    for NamePos := 0 to High(Names) do
      if Names[NamePos] = Name then Exit(true);
    Result := false;
  end;

  // The whole number after Flag into Setting; false with Opt.ErrorMsg.
  function TakeEngineSettingNumber(Setting: TWebUIEngineSetting;
    out Number: integer): boolean;
  var
    NumberText: string;
  begin
    Number := 0;
    Result := TakeValue(NumberText);
    if not Result then exit;
    Result := TryStrToInt(NumberText, Number);
    if Result then Include(Opt.EngineSettingFlags, Setting)
    else Opt.ErrorMsg := Flag + ' needs a whole number, not "' + NumberText + '"';
  end;

var
  Value, RangeText: string;
  PortNumber: integer;
  ChatArgs: TStringList;
  BadSetting: TWebUIEngineSetting;
  StartChatOptions: TChatOptions;
  FlagWeightMode: TChatWeightMode;
begin
  Result := false;
  ChatArgs := TStringList.Create;
  try
    Opt.Host := csWebUIDefaultHost;
    Opt.Port := csWebUIDefaultPort;
    Opt.CheckpointDir := '';
    Opt.DataDir := '';
    Opt.ClientDir := '';
    Opt.CataloguePath := '';
    Opt.FfmpegPath := '';
    Opt.CoderFolder := '';
    Opt.TestHubEndpoint := '';
    Opt.TestChatTokenDelayMs := 0;
    Opt.TestStepDelayMs := 0;
    Opt.TestMusicFrameRate := 0;
    Opt.DebugEndpoints := false;
    Opt.EngineSettings := WebUIDefaultEngineSettings();
    Opt.EngineSettingFlags := [];
    Opt.ShowHelp := false;
    Opt.SelfTest := false;
    Opt.SelfTestSections := nil;
    Opt.ErrorMsg := '';
    ArgPos := 0;
    while ArgPos < Args.Count do
    begin
      Flag := Args[ArgPos];
      if (Flag = '--help') or (Flag = '-h') then Opt.ShowHelp := true
      else if Flag = '--selftest' then Opt.SelfTest := true
      else if Copy(Flag, 1, Length('--selftest=')) = '--selftest=' then
      begin
        Opt.SelfTest := true;
        Opt.SelfTestSections := Copy(Flag, Length('--selftest=') + 1,
          MaxInt).Split([',']);
        if Opt.SelfTestSections = nil then Opt.SelfTestSections := [''];
        for Value in Opt.SelfTestSections do
          if not IsListed(Value, csWebUISelfTestSections) then
          begin
            Opt.ErrorMsg := '--selftest has no section "' + Value + '"; it has ' +
              string.Join(', ', csWebUISelfTestSections);
            exit;
          end;
      end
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
        Opt.CataloguePath := ExcludeTrailingPathDelimiter(ExpandFileName(Value));
        if not (FileExists(Opt.CataloguePath) or
          DirectoryExists(Opt.CataloguePath)) then
        begin
          Opt.ErrorMsg := '--catalogue ' + Opt.CataloguePath + ' does not exist';
          exit;
        end;
      end
      else if Flag = '--ffmpeg' then
      begin
        if not TakeValue(Value) then exit;
        if Value = '' then
        begin
          Opt.ErrorMsg := '--ffmpeg needs the path of the ffmpeg program';
          exit;
        end;
        Opt.FfmpegPath := ExpandFileName(Value);
      end
      else if Flag = '--coder' then
      begin
        if not TakeValue(Value) then exit;
        if (Value = '') or not DirectoryExists(Value) then
        begin
          Opt.ErrorMsg := '--coder needs an existing folder, not "' + Value +
            '"; the coding agent works in it';
          exit;
        end;
        Opt.CoderFolder := ExpandFileName(Value);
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
      else if IsWeightModeFlag(FlagWeightMode) then
      begin
        Opt.EngineSettings.WeightMode := FlagWeightMode;
        Include(Opt.EngineSettingFlags, wesPrecision);
      end
      else if (Flag = '--gpu') or (Flag = '--cpu') then
      begin
        Opt.EngineSettings.UseOpenCL := Flag = '--gpu';
        Include(Opt.EngineSettingFlags, wesUseOpenCL);
      end
      else if Flag = '--prefill-window' then
      begin
        if not TakeEngineSettingNumber(wesPrefillWindow,
          Opt.EngineSettings.PrefillWindow) then exit;
      end
      else if Flag = '--prefill-tail-window' then
      begin
        if not TakeEngineSettingNumber(wesPrefillTailWindow,
          Opt.EngineSettings.PrefillTailWindow) then exit;
      end
      else if IsListed(Flag, csWebUIChatFlags) then ChatArgs.Add(Flag)
      else if IsListed(Flag, csWebUIChatValueFlags) then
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
    if (Opt.CoderFolder <> '') and not IsLoopbackHost(Opt.Host) then
    begin
      Opt.ErrorMsg := '--coder cannot be used with --host ' + Opt.Host +
        ': the program has no login, so every computer that reaches it could' +
        ' run commands here. Leave out --coder, or use --host 127.0.0.1';
      exit;
    end;
    if not IsEngineSettingInRange(Opt.EngineSettings, BadSetting, RangeText) then
    begin
      Opt.ErrorMsg := csWebUIEngineSettingFlags[BadSetting] + ' ' + RangeText;
      exit;
    end;
    Opt.ChatArgs := ChatArgs.ToStringArray;
    // The chat flags are checked now, not at the first chat load.
    if not WebUIChatLaunchOptions(Opt, Opt.EngineSettings, StartChatOptions,
      Opt.ErrorMsg) then exit;
    Opt.OpenCL.IsEnabled := StartChatOptions.Gpu;
    Opt.OpenCL.PlatformIndex := StartChatOptions.GpuPlatform;
    Opt.OpenCL.DeviceIndex := StartChatOptions.GpuDevice;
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
    if (Opt.CataloguePath = '') and not (Opt.ShowHelp or Opt.SelfTest) then
    begin
      Opt.CataloguePath := WebUIDefaultCataloguePath();
      if Opt.CataloguePath = '' then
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

function WebUIChatLaunchOptions(const Opt: TWebUIOptions;
  const Values: TWebUIEngineSettingValues; out ChatOptions: TChatOptions;
  out ErrorMsg: string): boolean;
var
  Args: TStringList;
  ArgPos: integer;
begin
  Args := TStringList.Create;
  try
    for ArgPos := 0 to High(Opt.ChatArgs) do Args.Add(Opt.ChatArgs[ArgPos]);
    Args.Add('--' + ChatWeightModeName(Values.WeightMode));
    if Values.UseOpenCL then Args.Add('--gpu') else Args.Add('--cpu');
    // A typed window is an error where the engine cannot honour it; the
    // default one turns itself off there instead.
    if Values.PrefillWindow <> csDefaultPrefillWindow then
    begin
      Args.Add('--prefill-window');
      Args.Add(IntToStr(Values.PrefillWindow));
    end;
    Args.Add('--prefill-tail-window');
    Args.Add(IntToStr(Values.PrefillTailWindow));
    Result := ParseChatServerArgs(Args, ChatOptions);
    ErrorMsg := ChatOptions.ErrorMsg;
  finally
    Args.Free;
  end;
end;

function WebUIDefaultEngineSettings(): TWebUIEngineSettingValues;
var
  ChatDefaults: TChatOptions;
begin
  ChatDefaults := DefaultChatOptions();
  Result.WeightMode := cwmInt4;
  Result.UseOpenCL := true;
  Result.PrefillWindow := ChatDefaults.PrefillWindow;
  Result.PrefillTailWindow := ChatDefaults.PrefillTailWindow;
end;

function IsEngineSettingInRange(const Values: TWebUIEngineSettingValues;
  out Setting: TWebUIEngineSetting; out RangeText: string): boolean;
var
  Fault: TPrefillWindowFault;
begin
  Result := false;
  RangeText := '';
  Fault := PrefillWindowFault(Values.PrefillWindow, Values.PrefillTailWindow);
  Setting := wesPrefillWindow;
  if (Fault = pwfWindowRange) or
    (Values.PrefillWindow > csWebUIMaxPrefillWindow) then
  begin
    RangeText := Format('must be 0 or a whole number from 2 to %d',
      [csWebUIMaxPrefillWindow]);
    exit;
  end;
  Setting := wesPrefillTailWindow;
  if Fault <> pwfNone then
  begin
    if Values.PrefillWindow > 2 then
      RangeText := Format('must be 0 (automatic), 1 (none) or a whole number' +
        ' from 2 to %d, below the prefill window', [Values.PrefillWindow - 1])
    else
      RangeText := Format('must be 0 (automatic) or 1 (none) while the' +
        ' prefill window is %d', [Values.PrefillWindow]);
    exit;
  end;
  Result := true;
end;

function IsSameEngineSettings(const A, B: TWebUIEngineSettingValues;
  Settings: TWebUIEngineSettingSet): boolean;
begin
  Result := not ((wesPrecision in Settings) and (A.WeightMode <> B.WeightMode))
    and not ((wesUseOpenCL in Settings) and (A.UseOpenCL <> B.UseOpenCL))
    and not ((wesPrefillWindow in Settings) and
      (A.PrefillWindow <> B.PrefillWindow))
    and not ((wesPrefillTailWindow in Settings) and
      (A.PrefillTailWindow <> B.PrefillTailWindow));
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
  WriteLn('  --catalogue PATH       the model list: a folder of <task>/<group>.json');
  WriteLn('                         files or one version 1 file (default: ',
    csWebUICatalogueRelativePath, ',');
  WriteLn('                         found like --client-dir)');
  WriteLn('  --ffmpeg PATH          the ffmpeg program, for Save as MP3 (default: ffmpeg');
  WriteLn('                         found on the PATH; without it, Save as MP3 is off)');
  WriteLn('  --coder FOLDER         let the coding agent work in FOLDER: a chat model');
  WriteLn('                         runs commands and writes files, each after a yes in');
  WriteLn('                         the browser; only with a loopback --host (default: off)');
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
  WriteLn('  --selftest=NAME,NAME   run only these sections of them, such as models');
  WriteLn('  --help                 show this text');
  WriteLn;
  WriteLn('Engine settings (the page changes them under Speed and memory; a flag');
  WriteLn('gives the start value, else ', csWebUIEngineSettingsFile,
    ' in the data folder, else the default):');
  WriteLn('  --int4 | --int8 | --fp32  chat weight storage (default int4)');
  WriteLn('  --gpu | --cpu          OpenCL offload on or off for every task but training');
  WriteLn('                         (default on; the CPU is used when the program was');
  WriteLn('                         built without OpenCL or no device works)');
  WriteLn('  --prefill-window N     prompt tokens per prefill forward: 0, or 2 to ',
    csWebUIMaxPrefillWindow, ' (default ', csDefaultPrefillWindow, ')');
  WriteLn('  --prefill-tail-window T  width for the leftover of the prefill windows:');
  WriteLn('                         0 automatic (default), 1 none, else below N');
  WriteLn;
  WriteLn('Chat model options (ChatServer''s flags and defaults; every chat model):');
  WriteLn('  --kv-int8 | --kv-fp32  KV cache storage (default: int8 unless --fp32)');
  WriteLn('  --ctx N                context length in tokens (default: the model''s,');
  WriteLn('                         at most 32768)');
  WriteLn('  --max-threads N        CPU threads (default: all)');
  WriteLn('  --gpu-platform N, --gpu-device N  OpenCL platform and device (default 0)');
end;

end.
