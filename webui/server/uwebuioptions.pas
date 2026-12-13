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
  Classes, SysUtils;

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

type
  TWebUIOptions = record
    Host: string;
    Port: integer;
    CheckpointDir: string;   // '' = the neuralhfhub default (HubGetCacheDir)
    DataDir: string;         // absolute
    ClientDir: string;       // absolute; holds index.html
    CatalogueFile: string;   // absolute; the checkpoint catalogue
    // Test hook: downloads go to this server instead of huggingface.co.
    TestHubEndpoint: string;
    DebugEndpoints: boolean;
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

var
  Value: string;
  PortNumber: integer;
begin
  Result := false;
  Opt.Host := csWebUIDefaultHost;
  Opt.Port := csWebUIDefaultPort;
  Opt.CheckpointDir := '';
  Opt.DataDir := '';
  Opt.ClientDir := '';
  Opt.CatalogueFile := '';
  Opt.TestHubEndpoint := '';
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
    else
    begin
      Opt.ErrorMsg := 'unknown option "' + Flag + '"';
      exit;
    end;
    Inc(ArgPos);
  end;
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
  WriteLn('  --data-dir DIR         folder for results and settings (default: ',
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
  WriteLn('  --selftest             run the offline checks and exit');
  WriteLn('  --help                 show this text');
end;

end.
