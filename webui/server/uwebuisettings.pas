unit uwebuisettings;

(*
uwebuisettings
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

// uwebuisettings -- the engine settings the page changes (GET and POST
// /api/settings, served by uwebuihttp): the values in force, the flags that
// gave start values, <data>/engine-settings.json, and what the last load
// that asked for OpenCL found. Start value: flag > file > default.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, SyncObjs, fpjson, neuralchatengine, uwebuioptions;

type
  // What the last load that asked for OpenCL found.
  TWebUIOpenCLState = (wosNotChecked, wosInUse, wosUnusable);

  // The new settings are in force, but the settings file could not be written.
  EWebUISettingsSaveError = class(Exception);

  // The engine settings in force; every method may run on any thread.
  TWebUIEngineSettings = class(TObject)
  private
    FLock: TCriticalSection;
    FOptions: TWebUIOptions;
    FValues: TWebUIEngineSettingValues;
    // The values the settings file holds, and which settings it holds.
    FFileValues: TWebUIEngineSettingValues;
    FFileSettings: TWebUIEngineSettingSet;
    FFileName: string;
    FOpenCLState: TWebUIOpenCLState;
    FOpenCLDetail: string;
    // Writes FFileValues of FFileSettings to FFileName (temp file + rename);
    // the caller holds FLock.
    procedure SaveFile();
    // The graphics card state by name; the caller holds FLock.
    function LockedGraphicsCardState(): string;
  public
    // Start values: the flags of AOptions, else AOptions.EngineSettings.
    constructor Create(const AOptions: TWebUIOptions);
    destructor Destroy; override;
    // Takes the settings no flag gave from AFileName (missing: none) and saves
    // later changes there; '' or the log line of a file it ignored.
    function LoadFromFile(const AFileName: string): string;
    function Values(): TWebUIEngineSettingValues;
    // The chat launch options and the OpenCL choice a job uses with AValues.
    function ChatLaunchOptions(const AValues: TWebUIEngineSettingValues): TChatOptions;
    function OpenCLChoice(const AValues: TWebUIEngineSettingValues): TWebUIOpenCLChoice;
    // Applies the settings RequestObject names and saves them; false with
    // ErrorCode and ErrorText changes nothing. Raises EWebUISettingsSaveError.
    function Change(RequestObject: TJSONObject;
      out ErrorCode, ErrorText: string): boolean;
    // {"settings": {<name>: {"value", "default", ...}}, "graphics_card": {...}};
    // Shown: the values it holds.
    function SettingsJSON(out Shown: TWebUIEngineSettingValues): TJSONObject;
    // "off", "not_built" or a name of csWebUIOpenCLStateNames.
    function GraphicsCardState(): string;
    // Called by each load that asked for OpenCL, with its device or problem.
    procedure NoteOpenCLOutcome(IsOnOpenCL: boolean; const Detail: string);
    property FileName: string read FFileName;
  end;

const
  csWebUIOpenCLStateNames: array[TWebUIOpenCLState] of string =
    ('not_checked', 'in_use', 'unusable');
  csWebUIEngineSettingsVersion = 1;
  // Locked while a server uses the data folder; never deleted, because two
  // servers could then lock two different files of this name.
  csWebUIDataFolderLockFile = 'server.lock';

// Reads the settings Fields names into Values (Given: those named), each in
// its own range; false with ErrorCode and ErrorText. IgnoredField is skipped.
function ReadEngineSettingFields(Fields: TJSONObject; const IgnoredField: string;
  var Values: TWebUIEngineSettingValues; out Given: TWebUIEngineSettingSet;
  out ErrorCode, ErrorText: string): boolean;
// Renames TempName over FileName, replacing it (MoveFileEx on Windows).
function ReplaceFileWith(const TempName, FileName: string): boolean;
// Returns once the bytes of FileName are on disk; false when they may not be.
// True on a file system that has no such request.
function FlushFileToDisk(const FileName: string): boolean;
// Puts the names in Folder, and so its last renames, on disk (Unix only).
procedure FlushFolderToDisk(const Folder: string);
// ReplaceFileWith for a record: after a power cut FileName holds the old or
// the new bytes, whole. False leaves FileName and TempName as they were.
function ReplaceFileDurably(const TempName, FileName: string): boolean;
// Writes Text to TempName, creating the folder; false, with no file left, when
// that fails.
function WriteTempFile(const TempName, Text: string): boolean;
// Writes Text to FileName.tmp (creating the folder), then ReplaceFileDurably;
// false, with no .tmp file left, when a step fails.
function WriteFileReplacing(const FileName, Text: string): boolean;
// The sentence for a data folder, or a folder in it, that cannot be made.
function DataFolderCreateErrorText(const Folder: string): string;
// Locks the existing DataDir until LockHandle is closed or the program ends;
// true with ErrorText (a warning) and no handle: its file system has no locks.
function LockDataFolder(const DataDir: string; out LockHandle: THandle;
  out ErrorText: string): boolean;

implementation

uses
  {$IFDEF WINDOWS}Windows,{$ENDIF}
  {$IFDEF UNIX}BaseUnix, Unix,{$ENDIF}
  jsonparser, uwebuihttp;

const
  // The page's label of each setting, for the sentences the page shows.
  csSettingLabels: array[TWebUIEngineSetting] of string = ('Model precision',
    'Use the graphics card', 'Prefill window', 'Prefill tail window');

function ReadEngineSettingFields(Fields: TJSONObject; const IgnoredField: string;
  var Values: TWebUIEngineSettingValues; out Given: TWebUIEngineSettingSet;
  out ErrorCode, ErrorText: string): boolean;
var
  FieldPos: integer;
  FieldName: string;
  Node: TJSONData;
  Setting, BadSetting: TWebUIEngineSetting;
  WeightMode: TChatWeightMode;
  IsKnown: boolean;
  RangeText: string;
  Number: integer;
  Probe: TWebUIEngineSettingValues;

  function Refuse(const Code, Text: string): boolean;
  begin
    ErrorCode := Code;
    ErrorText := Text;
    Result := false;
  end;

  function IsWholeNumber(Number: TJSONData): boolean;
  begin
    Result := (Number is TJSONIntegerNumber) or
      ((Number is TJSONFloatNumber) and (Frac(Number.AsFloat) = 0) and
      (Abs(Number.AsFloat) < 1e6));
  end;

begin
  Given := [];
  ErrorCode := '';
  ErrorText := '';
  FieldName := FirstUnknownField(Fields, csWebUIEngineSettingNames,
    IgnoredField);
  if FieldName <> '' then
    Exit(Refuse('unknown_setting', Format('"%s" is not a setting. The' +
      ' settings are precision, use_graphics_card, prefill_window and' +
      ' prefill_tail_window.', [FieldName])));
  for FieldPos := 0 to Fields.Count - 1 do
  begin
    FieldName := Fields.Names[FieldPos];
    if FieldName = IgnoredField then continue;
    Node := Fields.Items[FieldPos];
    for Setting := Low(TWebUIEngineSetting) to High(TWebUIEngineSetting) do
      if csWebUIEngineSettingNames[Setting] = FieldName then break;
    case Setting of
      wesPrecision:
        begin
          IsKnown := false;
          if Node is TJSONString then
            for WeightMode := Low(TChatWeightMode) to High(TChatWeightMode) do
              if ChatWeightModeName(WeightMode) = Node.AsString then
              begin
                Values.WeightMode := WeightMode;
                IsKnown := true;
              end;
          if not IsKnown then
            Exit(Refuse('setting_invalid', 'Model precision must be Smallest' +
              ' (4-bit), Balanced (8-bit) or Full (32-bit): "int4", "int8"' +
              ' or "fp32".'));
        end;
      wesUseOpenCL:
        begin
          if not (Node is TJSONBoolean) then
            Exit(Refuse('setting_invalid', 'Use the graphics card must be' +
              ' on or off: true or false.'));
          Values.UseOpenCL := Node.AsBoolean;
        end;
      wesPrefillWindow, wesPrefillTailWindow:
        begin
          if not IsWholeNumber(Node) then
            Exit(Refuse('setting_invalid', csSettingLabels[Setting] +
              ' must be a whole number.'));
          Number := Round(Node.AsFloat);
          // Its own range here; the tail against the window in Change.
          Probe := WebUIDefaultEngineSettings();
          if Setting = wesPrefillWindow then
          begin
            Values.PrefillWindow := Number;
            Probe.PrefillWindow := Number;
            Probe.PrefillTailWindow := 0;
          end
          else
          begin
            Values.PrefillTailWindow := Number;
            Probe.PrefillWindow := csWebUIMaxPrefillWindow;
            Probe.PrefillTailWindow := Number;
          end;
          if not IsEngineSettingInRange(Probe, BadSetting, RangeText) then
            Exit(Refuse('setting_out_of_range', csSettingLabels[Setting] + ' ' +
              RangeText + '.'));
        end;
    end;
    Include(Given, Setting);
  end;
  Result := true;
end;

function ReplaceFileWith(const TempName, FileName: string): boolean;
begin
  {$IFDEF WINDOWS}
  Result := MoveFileExW(PWideChar(UnicodeString(TempName)),
    PWideChar(UnicodeString(FileName)), MOVEFILE_REPLACE_EXISTING);
  {$ELSE}
  Result := RenameFile(TempName, FileName);
  {$ENDIF}
end;

{$IFDEF UNIX}
// fsync of the file or folder Path. A file needs O_RDWR: some network file
// systems refuse or skip the flush of a handle that cannot write.
function FlushPath(const Path: string; OpenFlags: cint): boolean;
var
  Handle, ErrorCode: cint;
begin
  repeat
    Handle := fpOpen(Path, OpenFlags);
  until (Handle >= 0) or (fpgeterrno() <> ESysEINTR);
  if Handle < 0 then Exit(false);
  repeat
    Result := fpfsync(Handle) = 0;
    ErrorCode := fpgeterrno();
  until Result or (ErrorCode <> ESysEINTR);
  // Some network and FUSE file systems refuse fsync; that fails no save.
  if not Result then
    Result := (ErrorCode = ESysEINVAL) or (ErrorCode = ESysENOSYS) or
      (ErrorCode = ESysEOPNOTSUPP);
  fpClose(Handle);
end;
{$ENDIF}

function FlushFileToDisk(const FileName: string): boolean;
{$IFDEF UNIX}
begin
  Result := FlushPath(FileName, O_RDWR);
end;
{$ELSE}
var
  Handle: THandle;
begin
  Handle := FileOpen(FileName, fmOpenReadWrite or fmShareDenyNone);
  if Handle = THandle(-1) then Exit(false);
  Result := FileFlush(Handle);
  FileClose(Handle);
end;
{$ENDIF}

procedure FlushFolderToDisk(const Folder: string);
begin
  {$IFDEF UNIX}
  FlushPath(Folder, O_RDONLY);
  {$ENDIF}
end;

function ReplaceFileDurably(const TempName, FileName: string): boolean;
{$IFDEF WINDOWS}
const
  MOVEFILE_WRITE_THROUGH = $00000008; // the Windows unit of FPC 3.2.2 lacks it
{$ENDIF}
begin
  if not FlushFileToDisk(TempName) then Exit(false);
  {$IFDEF WINDOWS}
  Result := MoveFileExW(PWideChar(UnicodeString(TempName)),
    PWideChar(UnicodeString(FileName)),
    MOVEFILE_REPLACE_EXISTING or MOVEFILE_WRITE_THROUGH);
  {$ELSE}
  Result := ReplaceFileWith(TempName, FileName);
  if Result then FlushFolderToDisk(ExtractFileDir(ExpandFileName(FileName)));
  {$ENDIF}
end;

function WriteTempFile(const TempName, Text: string): boolean;
var
  Lines: TStringList;
begin
  Lines := TStringList.Create;
  try
    Lines.Text := Text;
    try
      ForceDirectories(ExtractFileDir(TempName));
      Lines.SaveToFile(TempName);
      Result := true;
    except
      Result := false;
    end;
  finally
    Lines.Free;
  end;
  if not Result then SysUtils.DeleteFile(TempName);
end;

function WriteFileReplacing(const FileName, Text: string): boolean;
var
  TempName: string;
begin
  TempName := FileName + '.tmp';
  if not WriteTempFile(TempName, Text) then Exit(false);
  Result := ReplaceFileDurably(TempName, FileName);
  if not Result then SysUtils.DeleteFile(TempName);
end;

function DataFolderCreateErrorText(const Folder: string): string;
begin
  Result := 'cannot create the data folder ' + Folder +
    '; choose another with --data-dir';
end;

function LockDataFolder(const DataDir: string; out LockHandle: THandle;
  out ErrorText: string): boolean;
{$IFDEF UNIX}
const
  csCloseOnExec = 1; // FD_CLOEXEC, which BaseUnix lacks on Linux
{$ENDIF}
var
  LockFileName: string;
  IsTaken: boolean;
  {$IFDEF UNIX}
  LockError: cint;
  {$ENDIF}
begin
  ErrorText := '';
  IsTaken := false;
  LockFileName := IncludeTrailingPathDelimiter(DataDir) +
    csWebUIDataFolderLockFile;
  {$IFDEF UNIX}
  // Not FileCreate: it returns -1 both for a taken lock and for no permission.
  repeat
    LockHandle := FpOpen(LockFileName, O_RDWR or O_CREAT, &666);
  until (LockHandle >= 0) or (fpgeterrno() <> ESysEINTR);
  Result := LockHandle >= 0;
  if Result then
  begin
    // A command that outlives a killed server must not keep the lock.
    FpFcntl(LockHandle, F_SETFD, csCloseOnExec);
    LockError := 0;
    while (LockError = 0) and (fpFlock(LockHandle, LOCK_EX or LOCK_NB) <> 0) do
    begin
      LockError := fpgeterrno();
      if LockError = ESysEINTR then LockError := 0;
    end;
    if LockError <> 0 then
    begin
      FpClose(LockHandle);
      LockHandle := feInvalidHandle;
      IsTaken := LockError = ESysEWOULDBLOCK;
      Result := not IsTaken;
      if Result then
        ErrorText := Format('the data folder %s cannot be locked (%s). Do not' +
          ' start another WebUIServer with this folder: it would delete files' +
          ' that this one uses.', [DataDir, SysErrorMessage(LockError)]);
    end;
  end;
  {$ELSE}
  LockHandle := FileCreate(LockFileName, fmShareExclusive, 0);
  Result := LockHandle <> feInvalidHandle;
  if not Result then IsTaken := GetLastOSError() = ERROR_SHARING_VIOLATION;
  {$ENDIF}
  if Result then exit;
  if IsTaken then
    ErrorText := Format('another WebUIServer is using the data folder %s.' +
      ' Close it, or start this one with another folder, for example' +
      ' --data-dir %s-2.', [DataDir, ExcludeTrailingPathDelimiter(DataDir)])
  else
    ErrorText := DataFolderCreateErrorText(DataDir);
end;

{ TWebUIEngineSettings }

constructor TWebUIEngineSettings.Create(const AOptions: TWebUIOptions);
begin
  inherited Create;
  // SyncObjs.: the Windows unit declares another TCriticalSection.
  FLock := SyncObjs.TCriticalSection.Create;
  FOptions := AOptions;
  FValues := AOptions.EngineSettings;
  FFileValues := FValues;
  FFileSettings := [];
  FFileName := '';
  FOpenCLState := wosNotChecked;
  FOpenCLDetail := '';
end;

destructor TWebUIEngineSettings.Destroy;
begin
  FLock.Free;
  inherited Destroy;
end;

function TWebUIEngineSettings.LoadFromFile(const AFileName: string): string;
var
  Lines: TStringList;
  Parsed: TJSONData;
  FileValues: TWebUIEngineSettingValues;
  Given: TWebUIEngineSettingSet;
  ErrorCode, Problem: string;
  Setting: TWebUIEngineSetting;
begin
  Result := '';
  Problem := '';
  FileValues := FValues;
  Given := [];
  if FileExists(AFileName) then
  begin
    Parsed := nil;
    Lines := TStringList.Create;
    try
      try
        Lines.LoadFromFile(AFileName);
        Parsed := GetJSON(Lines.Text);
        if not (Parsed is TJSONObject) then Problem := 'not a JSON object'
        else if not (TJSONObject(Parsed).Find('version') is TJSONIntegerNumber) or
          (TJSONObject(Parsed).Integers['version'] <>
          csWebUIEngineSettingsVersion) then
          Problem := Format('"version" is not %d', [csWebUIEngineSettingsVersion])
        else if not ReadEngineSettingFields(TJSONObject(Parsed), 'version',
          FileValues, Given, ErrorCode, Problem) then
          Given := [];
      except
        on E: Exception do Problem := 'not JSON: ' + E.Message;
      end;
    finally
      Parsed.Free;
      Lines.Free;
    end;
    if Problem <> '' then
      Result := Format('Warning: the settings file %s is not usable (%s); the' +
        ' flags and the defaults are used. A change on the page writes the' +
        ' file again.', [AFileName, Problem]);
  end;
  FLock.Enter;
  try
    FFileName := AFileName;
    FFileSettings := Given;
    FFileValues := FileValues;
    for Setting in Given - FOptions.EngineSettingFlags do
      case Setting of
        wesPrecision: FValues.WeightMode := FileValues.WeightMode;
        wesUseOpenCL: FValues.UseOpenCL := FileValues.UseOpenCL;
        wesPrefillWindow: FValues.PrefillWindow := FileValues.PrefillWindow;
        wesPrefillTailWindow:
          FValues.PrefillTailWindow := FileValues.PrefillTailWindow;
      end;
    // A file tail window above a flag's window would be out of range.
    if not IsEngineSettingInRange(FValues, Setting, Problem) then
      FValues.PrefillTailWindow := 0;
  finally
    FLock.Leave;
  end;
end;

function TWebUIEngineSettings.Values(): TWebUIEngineSettingValues;
begin
  FLock.Enter;
  try
    Result := FValues;
  finally
    FLock.Leave;
  end;
end;

function TWebUIEngineSettings.ChatLaunchOptions(
  const AValues: TWebUIEngineSettingValues): TChatOptions;
var
  ErrorMsg: string;
begin
  // The values passed IsEngineSettingInRange, which ParseChatServerArgs accepts.
  if not WebUIChatLaunchOptions(FOptions, AValues, Result, ErrorMsg) then
    raise Exception.Create('the chat launch options are not valid: ' + ErrorMsg);
end;

function TWebUIEngineSettings.OpenCLChoice(
  const AValues: TWebUIEngineSettingValues): TWebUIOpenCLChoice;
begin
  Result := FOptions.OpenCL;
  Result.IsEnabled := AValues.UseOpenCL;
end;

function TWebUIEngineSettings.Change(RequestObject: TJSONObject;
  out ErrorCode, ErrorText: string): boolean;
var
  NewValues: TWebUIEngineSettingValues;
  Given: TWebUIEngineSettingSet;
  BadSetting: TWebUIEngineSetting;
  RangeText: string;
begin
  FLock.Enter;
  try
    NewValues := FValues;
    Result := ReadEngineSettingFields(RequestObject, '', NewValues, Given,
      ErrorCode, ErrorText);
    if not Result then exit;
    Result := IsEngineSettingInRange(NewValues, BadSetting, RangeText);
    if not Result then
    begin
      ErrorCode := 'setting_out_of_range';
      ErrorText := csSettingLabels[BadSetting] + ' ' + RangeText + '.';
      exit;
    end;
    FValues := NewValues;
    if Given = [] then exit;
    // The file keeps only what the page chose, never a flag's start value.
    if wesPrecision in Given then FFileValues.WeightMode := NewValues.WeightMode;
    if wesUseOpenCL in Given then FFileValues.UseOpenCL := NewValues.UseOpenCL;
    if wesPrefillWindow in Given then
      FFileValues.PrefillWindow := NewValues.PrefillWindow;
    if wesPrefillTailWindow in Given then
      FFileValues.PrefillTailWindow := NewValues.PrefillTailWindow;
    FFileSettings := FFileSettings + Given;
    // A partner the file kept from an earlier change that no longer fits
    // the new value is left out, so the file stays readable.
    if ([wesPrefillWindow, wesPrefillTailWindow] <= FFileSettings) and
      not IsEngineSettingInRange(FFileValues, BadSetting, RangeText) then
      FFileSettings := FFileSettings -
        ([wesPrefillWindow, wesPrefillTailWindow] - Given);
    if FFileName <> '' then SaveFile();
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIEngineSettings.SaveFile();
var
  Root: TJSONObject;
  IsSaved: boolean;
begin
  Root := TJSONObject.Create(['version', csWebUIEngineSettingsVersion]);
  try
    if wesPrecision in FFileSettings then
      Root.Add(csWebUIEngineSettingNames[wesPrecision],
        ChatWeightModeName(FFileValues.WeightMode));
    if wesUseOpenCL in FFileSettings then
      Root.Add(csWebUIEngineSettingNames[wesUseOpenCL], FFileValues.UseOpenCL);
    if wesPrefillWindow in FFileSettings then
      Root.Add(csWebUIEngineSettingNames[wesPrefillWindow],
        FFileValues.PrefillWindow);
    if wesPrefillTailWindow in FFileSettings then
      Root.Add(csWebUIEngineSettingNames[wesPrefillTailWindow],
        FFileValues.PrefillTailWindow);
    IsSaved := WriteFileReplacing(FFileName, Root.FormatJSON());
  finally
    Root.Free;
  end;
  if not IsSaved then
    raise EWebUISettingsSaveError.Create('The new settings are in use, but' +
      ' they could not be saved to ' + FFileName + ', so the next start does' +
      ' not have them. Free some disk space or check the folder''s rights,' +
      ' then change the setting again.');
end;

function TWebUIEngineSettings.SettingsJSON(
  out Shown: TWebUIEngineSettingValues): TJSONObject;
var
  Defaults, StartValues: TWebUIEngineSettingValues;
  Settings, Item: TJSONObject;
  GraphicsCard: TJSONObject;
  Setting: TWebUIEngineSetting;
  WeightMode: TChatWeightMode;
  Allowed: TJSONArray;
  FlagText: string;
begin
  Defaults := WebUIDefaultEngineSettings();
  StartValues := FOptions.EngineSettings;
  FLock.Enter;
  try
    Shown := FValues;
    Settings := TJSONObject.Create;
    Result := TJSONObject.Create(['settings', Settings]);
    for Setting := Low(TWebUIEngineSetting) to High(TWebUIEngineSetting) do
    begin
      Item := TJSONObject.Create;
      Settings.Add(csWebUIEngineSettingNames[Setting], Item);
      case Setting of
        wesPrecision:
          begin
            Item.Add('value', ChatWeightModeName(FValues.WeightMode));
            Item.Add('default', ChatWeightModeName(Defaults.WeightMode));
            Allowed := TJSONArray.Create;
            for WeightMode := High(TChatWeightMode) downto Low(TChatWeightMode) do
              Allowed.Add(ChatWeightModeName(WeightMode));
            Item.Add('allowed', Allowed);
            FlagText := '--' + ChatWeightModeName(StartValues.WeightMode);
          end;
        wesUseOpenCL:
          begin
            Item.Add('value', FValues.UseOpenCL);
            Item.Add('default', Defaults.UseOpenCL);
            Item.Add('allowed', TJSONArray.Create([true, false]));
            if StartValues.UseOpenCL then FlagText := '--gpu'
            else FlagText := '--cpu';
          end;
        wesPrefillWindow:
          begin
            Item.Add('value', FValues.PrefillWindow);
            Item.Add('default', Defaults.PrefillWindow);
            Item.Add('min', 0);
            Item.Add('max', csWebUIMaxPrefillWindow);
            FlagText := '--prefill-window ' + IntToStr(StartValues.PrefillWindow);
          end;
        wesPrefillTailWindow:
          begin
            Item.Add('value', FValues.PrefillTailWindow);
            Item.Add('default', Defaults.PrefillTailWindow);
            Item.Add('min', 0);
            if FValues.PrefillWindow > 2 then
              Item.Add('max', FValues.PrefillWindow - 1)
            else
              Item.Add('max', 1);
            FlagText := '--prefill-tail-window ' +
              IntToStr(StartValues.PrefillTailWindow);
          end;
      end;
      if Setting in FOptions.EngineSettingFlags then Item.Add('flag', FlagText)
      else Item.Add('flag', TJSONNull.Create());
    end;
    GraphicsCard := TJSONObject.Create(['state', LockedGraphicsCardState(),
      'built_with_opencl', {$IFDEF OpenCL}true{$ELSE}false{$ENDIF}]);
    if FOpenCLDetail = '' then GraphicsCard.Add('detail', TJSONNull.Create())
    else GraphicsCard.Add('detail', FOpenCLDetail);
    Result.Add('graphics_card', GraphicsCard);
    if FFileName = '' then Result.Add('settings_file', TJSONNull.Create())
    else Result.Add('settings_file', FFileName);
  finally
    FLock.Leave;
  end;
end;

function TWebUIEngineSettings.LockedGraphicsCardState(): string;
begin
  {$IFDEF OpenCL}
  if not FValues.UseOpenCL then Result := 'off'
  else Result := csWebUIOpenCLStateNames[FOpenCLState];
  {$ELSE}
  Result := 'not_built';
  {$ENDIF}
end;

function TWebUIEngineSettings.GraphicsCardState(): string;
begin
  FLock.Enter;
  try
    Result := LockedGraphicsCardState();
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIEngineSettings.NoteOpenCLOutcome(IsOnOpenCL: boolean;
  const Detail: string);
begin
  FLock.Enter;
  try
    if IsOnOpenCL then FOpenCLState := wosInUse
    else FOpenCLState := wosUnusable;
    FOpenCLDetail := Detail;
  finally
    FLock.Leave;
  end;
end;

end.
