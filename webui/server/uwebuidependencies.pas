unit uwebuidependencies;

{$mode objfpc}{$H+}

interface

uses
  SysUtils, fpjson, fphttpserver, uwebuihttp, uwebuiffmpeg;

type
  TWebUIDependencies = class(TWebUIFeature)
  private
    FStartup, FLastCheck: TJSONObject;
    FCheckedAt: QWord;
    FSlots: TWebUIBodySlots;
    procedure HandleCheck(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(Ffmpeg: TWebUIFfmpeg);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
    procedure AddSystemFields(Reply: TJSONObject); override;
  end;

implementation

uses
  openssl, neuralchathttp;

const
  ServerOS = {$IFDEF WINDOWS}'windows'{$ELSE}
    {$IFDEF DARWIN}'macos'{$ELSE}
    {$IFDEF LINUX}'linux'{$ELSE}'other'{$ENDIF}{$ENDIF}{$ENDIF};
  CheckIntervalMs = 2000;

function DependencyJSON(Available: boolean; const Version, Detail: string): TJSONObject;
var
  VersionChar: char;
  DisplayVersion: string;
begin
  DisplayVersion := Copy(Version, 1, 96);
  for VersionChar in DisplayVersion do
    if not (VersionChar in ['A'..'Z', 'a'..'z', '0'..'9', '.', '-', '_', '+', ' ', ':', '~']) then
    begin
      DisplayVersion := '';
      break;
    end;
  Result := TJSONObject.Create(['available', Available, 'version', DisplayVersion,
    'detail', Detail]);
end;

function DependenciesJSON(Ffmpeg: TWebUIFfmpeg): TJSONObject;
var
  FfmpegDetail, SSLDetail, SSLVersion: string;
  HasSSL: boolean;
begin
  if not Ffmpeg.IsAvailable() then
    FfmpegDetail := 'The server could not find FFmpeg or read its version. Check --ffmpeg and PATH.'
  else if Ffmpeg.Mp3UnavailableText <> '' then
    FfmpegDetail := 'FFmpeg runs, but MP3 encoding is unavailable.'
  else if Ffmpeg.VideoUnavailableText <> '' then
    FfmpegDetail := 'FFmpeg runs, but video processing needs ffprobe, libx264 and AAC.'
  else if Ffmpeg.TransparentVideoUnavailableText <> '' then
    FfmpegDetail := 'MP3 and MP4 are available. Transparent video needs VP9 and Opus.'
  else
    FfmpegDetail := 'FFmpeg, ffprobe and the required audio and video encoders are available.';

  SSLVersion := '';
  try
    // FPC 3.2.2 can return false if another thread finished loading while we waited.
    HasSSL := InitSSLInterface() or IsSSLLoaded();
    if HasSSL then SSLVersion := OpenSSLGetVersion(0);
  except
    HasSSL := false;
  end;
  if HasSSL then SSLDetail := 'The server can load the OpenSSL libraries for HTTPS.'
  else SSLDetail := 'The server could not load compatible OpenSSL libraries for HTTPS.';

  Result := TJSONObject.Create();
  Result.Add('os', ServerOS);
  Result.Add('ffmpeg', DependencyJSON(Ffmpeg.IsAvailable(), Ffmpeg.Version, FfmpegDetail));
  Result.Add('openssl', DependencyJSON(HasSSL, SSLVersion, SSLDetail));
end;

constructor TWebUIDependencies.Create(Ffmpeg: TWebUIFfmpeg);
begin
  inherited Create;
  FStartup := DependenciesJSON(Ffmpeg);
  FSlots := TWebUIBodySlots.Create(1);
end;

destructor TWebUIDependencies.Destroy;
begin
  FSlots.Free;
  FLastCheck.Free;
  FStartup.Free;
  inherited Destroy;
end;

procedure TWebUIDependencies.RegisterRoutes();
begin
  Handler.AddRoute('POST', '/api/system/dependencies', @HandleCheck);
end;

procedure TWebUIDependencies.AddSystemFields(Reply: TJSONObject);
begin
  Reply.Add('dependencies', FStartup.Clone());
end;

procedure TWebUIDependencies.HandleCheck(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Ffmpeg: TWebUIFfmpeg;
  Reply: TJSONObject;
begin
  if not FSlots.TryEnter() then
  begin
    SendError(AResponse, 429, 'A dependency check is already running. Try again shortly.', 'busy');
    exit;
  end;
  try
    if (FLastCheck = nil) or (GetTickCount64() - FCheckedAt >= CheckIntervalMs) then
    begin
      Ffmpeg := TWebUIFfmpeg.Create(Handler.Options.FfmpegPath, GetEnvironmentVariable('PATH'));
      try
        FreeAndNil(FLastCheck);
        FLastCheck := DependenciesJSON(Ffmpeg);
        FCheckedAt := GetTickCount64();
      finally
        Ffmpeg.Free;
      end;
    end;
    Reply := TJSONObject(FLastCheck.Clone());
  finally
    FSlots.Leave();
  end;
  SendJSON(AResponse, 200, Reply);
end;

end.
