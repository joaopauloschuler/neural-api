unit nchttpbackend;

(*
nchttpbackend: what the providers reached over HTTP share: the transfer, the
splitting of server-sent events, the stop at a closing tag, retries and errors.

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

interface

uses
  Classes, SysUtils, fpjson, ssockets, ncbackend, ncapproval;

const
  csConnectTimeoutMs = 15000;
  // Without a byte from the server; a local server may take minutes to read a
  // long conversation before its first token.
  csIdleTimeoutMs = 600000;
  // How long a reply that reached a stop string is waited for to end: its token
  // counts come last.
  csTokenCountWaitMs = 1000;
  csMaxRetries = 3;
  csFirstRetryWaitMs = 1000; // doubles with each retry
  // A server that asks for a longer wait is not asked again.
  csMaxRetryAfterSeconds = 120;

type
  // The connection failed or ended before the end of the reply, or the server was
  // overloaded during it: worth a retry while no text was shown.
  ENCConnectionError = class(ENCBackendError);

  TNCHttpAnswer = record
    StatusCode: integer;
    RetryAfter: string; // header; '' when absent
  end;

  // Receives the response body as it arrives; false ends the transfer.
  TNCBodyEvent = function(StatusCode: integer; const Bytes: string): boolean
    of object;

  TNCDataEvent = procedure(const Data: string) of object;

  // Splits a stream of server-sent events, cut anywhere, into the data of each
  // event. Comments and fields other than data are dropped.
  // Coded by Claude (AI).
  TNCEventSplitter = class(TObject)
  private
    FOnData: TNCDataEvent;
    FLine, FData: string;
    FHasData, FIsAfterCarriageReturn: boolean;
    procedure TakeLine();
    procedure EndEvent();
  public
    constructor Create(OnData: TNCDataEvent);
    procedure Add(const Bytes: string);
    // The stream ended: delivers an event that no blank line followed.
    procedure Finish();
  end;

  // Coded by Claude (AI).
  TNCHttpTransport = class(TObject)
  private
    FStopCheck: TNCStopCheck;
    procedure ProvideSocketHandler(Sender: TObject; const UseSSL: boolean;
      out Handler: TSocketHandler);
  public
    // Raises ENCConnectionError when the server gives no whole answer.
    function Post(const URL: string; Headers: TStrings; const Body: string;
      OnBody: TNCBodyEvent): TNCHttpAnswer; virtual;
    procedure Wait(Milliseconds: integer); virtual;
    // Ends Post and Wait early once true, also while the server sends nothing.
    // Not while connecting (csConnectTimeoutMs), nor with https on Windows
    // before the next bytes of the server.
    property StopCheck: TNCStopCheck read FStopCheck write FStopCheck;
  end;

  TNCProvider = (npLocal, npOpenAI, npAnthropic);

  TNCProviderOptions = record
    Provider: TNCProvider;
    Endpoint: string;   // base URL
    Model: string;
    Key: string;        // '' sends none
    Effort: string;     // '' sends none
    PromptCache: string; // one of csPromptCacheNames; '' for a provider without it
    MaxTokens: integer; // 0 = not set by the user
    HasTemperature: boolean;
    Temperature: double;
    ContextLength: integer;      // 0 = unknown
    ContextLengthSource: string; // the flag or variable that gave it
    Pictures: TNCSwitch;         // unset: as the provider is known to take them
  end;

  // A provider adds the request and the decoding of one event.
  // Coded by Claude (AI).
  TNCHttpBackend = class(TNCBackend)
  private
    FTransport: TNCHttpTransport;
    FSplitter: TNCEventSplitter; // of the transfer in progress
    FScanner: TNCStopScanner;    // of the Generate call in progress
    FErrorBody: string;
    FHasReplyEnded: boolean;
    FIsRefused: boolean;         // the server refused the content of the request
    FStopStringTime: QWord;      // when FScanner stopped
    FOnNotice: TNCTextEvent;
    FTokensPerByte: double;      // of the last counted conversation, else 0
    // StopRequested, or the wait for the token counts is over.
    function IsTransferOver(): boolean;
    function TakeBody(StatusCode: integer; const Bytes: string): boolean;
    procedure TakeData(const Data: string);
    // One transfer; its reply is complete when the status is a success.
    function Exchange(const Body: string): TNCHttpAnswer;
    // Returns without a complete reply once StopRequested.
    procedure ExchangeWithRetries(const Body: string);
  protected
    FOptions: TNCProviderOptions;
    FStopReason: TNCStopReason; // of a reply that reached no stop string
    function RequestURL(): string; virtual; abstract;
    procedure AddProviderHeaders(Headers: TStrings); virtual; abstract;
    function BuildRequest(const Messages: TNCMessages): TJSONObject;
      virtual; abstract;
    // Calls TakeText and EndReply, and sets FStopReason, as the event says.
    procedure DecodeEvent(Event: TJSONObject); virtual; abstract;
    procedure TakeText(const Text: string);
    procedure EndReply();
    // The output token limit to send: the one of the user, else Default (0 for
    // none), and never above MaxReplyTokens.
    function RequestMaxTokens(Default: integer): integer;
    // The effort to send, '' for none: an effort nobody set may be refused.
    function RequestEffort(): string;
  public
    // Owns Transport; nil is the real one.
    constructor Create(const Options: TNCProviderOptions;
      Transport: TNCHttpTransport = nil);
    destructor Destroy(); override;
    function Generate(const Messages: TNCMessages;
      const StopStrings: array of string;
      OnText: TNCTextEvent): TNCReply; override;
    function ContextLength(): integer; override;
    // What the server reported for the last conversation, scaled to the bytes of
    // Messages; the estimate until a server reports its input tokens.
    function CountTokens(const Messages: TNCMessages): integer; override;
    function TakesPictures(): boolean; override;
    property Options: TNCProviderOptions read FOptions;
    // Set it between replies; the other options stay.
    property Model: string read FOptions.Model write FOptions.Model;
    // A line for the user before the wait of each retry.
    property OnNotice: TNCTextEvent read FOnNotice write FOnNotice;
  end;

const
  csLowestEffort = 'low';
  csProviderNames: array[TNCProvider] of string = ('local', 'openai',
    'anthropic');

// A string as JSON takes it: bytes that are not UTF-8 become U+FFFD.
function JSONString(const S: string): TJSONStringType;
function MessageObject(Role: TNCRole; const Content: string): TJSONObject;
// The string at Path; '' when there is none.
function JSONText(Data: TJSONData; const Path: string): string;
// The number at Path; Default when there is none.
function JSONCount(Data: TJSONData; const Path: string;
  Default: integer): integer;

implementation

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF}
  StrUtils, ctypes, dynlibs, sockets, fphttpclient, opensslsockets, openssl, jsonparser,
  nccommand, nctext;

const
  csMaskedKey = '[key]';
  csPictureAdvice = ' (the request holds pictures: /undo-steps removes the picture;' +
    ' --pictures off stops sending them)';
  csCacheField = 'cache_control';
  csCacheAdvice = ' (start with --prompt-cache off when the server does not take ' +
    csCacheField + ')';
  csMaxErrorBodyBytes = 65536;
  csStopPollMs = 100;
  {$IFDEF WINDOWS}
  csReadTimeoutError = 10060; // WSAETIMEDOUT
  {$ELSE}
  csReadTimeoutError = ESysEAGAIN;
  {$ENDIF}
  csReplacementCharacter = #$EF#$BF#$BD;

type
  // Leaves TFPHTTPClient, which closes the connection on the way.
  ENCTransferEnd = class(Exception);

  // Coded by Claude (AI).
  TNCResponseStream = class(TStream)
  private
    FClient: TFPHTTPClient;
    FOnBody: TNCBodyEvent;
  public
    constructor Create(Client: TFPHTTPClient; OnBody: TNCBodyEvent);
    function Write(const Buffer; Count: Longint): Longint; override;
  end;

  // Reads in short waits, so that StopCheck ends a read without any byte.
  // Coded by Claude (AI).
  TNCPlainSocketHandler = class(TSocketHandler)
  private
    FStopCheck: TNCStopCheck;
  public
    function Recv(const Buffer; Count: Integer): Integer; override;
  end;

  // A TLS connection only to a server with a certificate that OpenSSL trusts and
  // that names the host (by default TOpenSSLSocketHandler checks neither).
  // Coded by Claude (AI).
  TNCVerifiedSocketHandler = class(TOpenSSLSocketHandler)
  private
    FStopCheck: TNCStopCheck;
    function HostName(): string;
    // Trusts the default certificates of OpenSSL and sets the host to check.
    function RequireTrustedHost(): boolean;
  protected
    function InitContext(NeedCertificate: boolean): boolean; override;
  public
    constructor Create(); override;
    function Connect(): boolean; override;
    // As TNCPlainSocketHandler.Recv.
    function Recv(const Buffer; Count: Integer): Integer; override;
  end;

function JSONString(const S: string): TJSONStringType;
var
  Valid: RawByteString;
  Position, RunStart, CharLength: integer;
begin
  Valid := '';
  RunStart := 1;
  Position := 1;
  while Position <= Length(S) do
  begin
    CharLength := ValidCharacterLength(S, Position);
    if CharLength = 0 then
    begin
      Valid := Valid + Copy(S, RunStart, Position - RunStart) +
        csReplacementCharacter;
      CharLength := 1;
      RunStart := Position + 1;
    end;
    Inc(Position, CharLength);
  end;
  Valid := Valid + Copy(S, RunStart, MaxInt);
  // The bytes are UTF-8 already: no conversion from the system code page.
  SetCodePage(Valid, CP_UTF8, false);
  Result := Valid;
end;

function JSONText(Data: TJSONData; const Path: string): string;
var
  Found: TJSONData;
  Bytes: RawByteString;
begin
  Found := Data.FindPath(Path);
  if not Assigned(Found) or (Found.JSONType <> jtString) then exit('');
  Bytes := Found.AsString;
  SetCodePage(Bytes, DefaultSystemCodePage, false);
  Result := Bytes;
end;

function JSONCount(Data: TJSONData; const Path: string;
  Default: integer): integer;
var
  Found: TJSONData;
begin
  Found := Data.FindPath(Path);
  if Assigned(Found) and (Found.JSONType = jtNumber) then
    Result := Found.AsInteger
  else Result := Default;
end;

// The message of an error body or event; '' when there is none.
function JSONErrorMessage(Data: TJSONData): string;
begin
  Result := JSONText(Data, 'error.message');
  if Result = '' then Result := JSONText(Data, 'error');
end;

function MessageObject(Role: TNCRole; const Content: string): TJSONObject;
begin
  Result := TJSONObject.Create();
  Result.Add('role', csRoleNames[Role]);
  Result.Add('content', JSONString(Content));
end;

{ TNCEventSplitter }

constructor TNCEventSplitter.Create(OnData: TNCDataEvent);
begin
  inherited Create();
  FOnData := OnData;
end;

procedure TNCEventSplitter.EndEvent();
var
  Data: string;
begin
  if not FHasData then exit;
  Data := FData;
  FData := '';
  FHasData := false;
  FOnData(Data);
end;

procedure TNCEventSplitter.TakeLine();
const
  csDataField = 'data:';
var
  Value: string;
begin
  if FLine = '' then EndEvent()
  else if AnsiStartsStr(csDataField, FLine) then
  begin
    Value := Copy(FLine, Length(csDataField) + 1, MaxInt);
    if AnsiStartsStr(' ', Value) then Delete(Value, 1, 1);
    if FHasData then FData := FData + #10;
    FData := FData + Value;
    FHasData := true;
  end;
  FLine := '';
end;

procedure TNCEventSplitter.Add(const Bytes: string);
var
  BytePos, LineStart: integer;
begin
  LineStart := 1;
  for BytePos := 1 to Length(Bytes) do
  begin
    if FIsAfterCarriageReturn and (Bytes[BytePos] = #10) then
      LineStart := BytePos + 1
    else if Bytes[BytePos] in [#10, #13] then
    begin
      FLine := FLine + Copy(Bytes, LineStart, BytePos - LineStart);
      LineStart := BytePos + 1;
      TakeLine();
    end;
    FIsAfterCarriageReturn := Bytes[BytePos] = #13;
  end;
  FLine := FLine + Copy(Bytes, LineStart, MaxInt);
end;

procedure TNCEventSplitter.Finish();
begin
  if FLine <> '' then TakeLine();
  EndEvent();
end;

{ TNCResponseStream }

constructor TNCResponseStream.Create(Client: TFPHTTPClient; OnBody: TNCBodyEvent);
begin
  inherited Create();
  FClient := Client;
  FOnBody := OnBody;
end;

function TNCResponseStream.Write(const Buffer; Count: Longint): Longint;
var
  Bytes: string;
begin
  SetString(Bytes, PChar(@Buffer), Count);
  // TFPHTTPClient.Terminate may wait for one more read: only this ends at once.
  if not FOnBody(FClient.ResponseStatusCode, Bytes) then
    raise ENCTransferEnd.Create('');
  Result := Count;
end;

// The time limit of one read; the limit of the writes stays csIdleTimeoutMs.
procedure SetReadLimit(Socket: TSocketStream; Milliseconds: integer);
var
  {$IFDEF WINDOWS}
  Limit: cardinal;
  {$ELSE}
  Limit: TTimeVal;
  {$ENDIF}
begin
  {$IFDEF WINDOWS}
  Limit := Milliseconds;
  {$ELSE}
  Limit.tv_sec := Milliseconds div 1000;
  Limit.tv_usec := (Milliseconds mod 1000) * 1000;
  {$ENDIF}
  fpSetSockOpt(Socket.Handle, SOL_SOCKET, SO_RCVTIMEO, @Limit, SizeOf(Limit));
end;

// After a read that got no byte in time: whether to read again.
function MayReadAgain(StopCheck: TNCStopCheck; StartTime: QWord): boolean;
begin
  if Assigned(StopCheck) and StopCheck() then raise ENCTransferEnd.Create('');
  Result := GetTickCount64() - StartTime < csIdleTimeoutMs;
end;

{ TNCPlainSocketHandler }

function TNCPlainSocketHandler.Recv(const Buffer; Count: Integer): Integer;
var
  StartTime: QWord;
begin
  SetReadLimit(Socket, csStopPollMs);
  StartTime := GetTickCount64();
  repeat
    Result := inherited Recv(Buffer, Count);
  until (Result >= 0) or (FLastError <> csReadTimeoutError) or
    not MayReadAgain(FStopCheck, StartTime);
end;

{ TNCVerifiedSocketHandler }

constructor TNCVerifiedSocketHandler.Create();
begin
  inherited Create();
  VerifyPeerCert := true;
end;

function TNCVerifiedSocketHandler.HostName(): string;
begin
  Result := (Socket as TInetSocket).Host;
end;

function TNCVerifiedSocketHandler.RequireTrustedHost(): boolean;
var
  // Functions of OpenSSL 1.1.0 and later that the openssl unit does not declare.
  GetContext: function(Connection: PSSL): PSSL_CTX; cdecl;
  TrustDefaultPaths: function(Context: PSSL_CTX): cint; cdecl;
  SetExpectedHost: function(Connection: PSSL; Name: PChar): cint; cdecl;
begin
  Pointer(GetContext) := GetProcedureAddress(SSLLibHandle, 'SSL_get_SSL_CTX');
  Pointer(TrustDefaultPaths) := GetProcedureAddress(SSLLibHandle,
    'SSL_CTX_set_default_verify_paths');
  Pointer(SetExpectedHost) := GetProcedureAddress(SSLLibHandle, 'SSL_set1_host');
  Result := Assigned(GetContext) and Assigned(TrustDefaultPaths) and
    Assigned(SetExpectedHost) and (HostName() <> '') and
    (TrustDefaultPaths(GetContext(SSL.SSL)) = 1) and
    (SetExpectedHost(SSL.SSL, PChar(HostName())) = 1);
end;

function TNCVerifiedSocketHandler.InitContext(NeedCertificate: boolean): boolean;
begin
  Result := inherited InitContext(NeedCertificate);
  if Result and not RequireTrustedHost() then
    raise ENCBackendError.Create('this OpenSSL library cannot check the' +
      ' certificate of the server (1.1.0 or later is needed)');
end;

function TNCVerifiedSocketHandler.Connect(): boolean;
var
  ErrorText: function(Code: clong): PChar; cdecl;
  VerifyCode: integer;
  Reason: string;
begin
  // The handshake blocks: a server that never answers it is given up early.
  SetReadLimit(Socket, csConnectTimeoutMs);
  Result := inherited Connect();
  if Result or not Assigned(SSL) then exit;
  VerifyCode := SSL.VerifyResult();
  if VerifyCode = X509_V_OK then exit; // the handshake failed for another reason
  Pointer(ErrorText) := GetProcedureAddress(SSLUtilHandle,
    'X509_verify_cert_error_string');
  if Assigned(ErrorText) then Reason := ErrorText(VerifyCode)
  else Reason := 'code ' + IntToStr(VerifyCode);
  raise ENCBackendError.Create('the certificate of ' + HostName() +
    ' is not accepted: ' + Reason);
end;

function TNCVerifiedSocketHandler.Recv(const Buffer; Count: Integer): Integer;
var
  StartTime: QWord;
  ErrorCode: integer;
begin
  // OpenSSL takes the read time limit of Windows for a broken connection.
  SetReadLimit(Socket, {$IFDEF WINDOWS}csIdleTimeoutMs{$ELSE}csStopPollMs{$ENDIF});
  StartTime := GetTickCount64();
  // Not the inherited method: it reports a read time limit as the end of the stream.
  repeat
    Result := SSL.Read(@Buffer, Count);
    if Result > 0 then exit;
    ErrorCode := SSL.GetError(Result);
    if ErrorCode = SSL_ERROR_ZERO_RETURN then exit(0);
  until not (ErrorCode in [SSL_ERROR_WANT_READ, SSL_ERROR_WANT_WRITE]) or
    not MayReadAgain(FStopCheck, StartTime);
end;

{ TNCHttpTransport }

procedure TNCHttpTransport.ProvideSocketHandler(Sender: TObject;
  const UseSSL: boolean; out Handler: TSocketHandler);
begin
  if UseSSL then
  begin
    Handler := TNCVerifiedSocketHandler.Create();
    TNCVerifiedSocketHandler(Handler).FStopCheck := FStopCheck;
  end
  else
  begin
    Handler := TNCPlainSocketHandler.Create();
    TNCPlainSocketHandler(Handler).FStopCheck := FStopCheck;
  end;
end;

function TNCHttpTransport.Post(const URL: string; Headers: TStrings;
  const Body: string; OnBody: TNCBodyEvent): TNCHttpAnswer;
var
  Client: TFPHTTPClient;
  RequestStream: TStringStream;
  ResponseStream: TNCResponseStream;
  {$IFDEF UNIX}
  PreviousPipeHandler: SignalHandler;
  {$ENDIF}
begin
  RequestStream := nil;
  ResponseStream := nil;
  {$IFDEF UNIX}
  // A server that closes while the request is sent must not end this program.
  PreviousPipeHandler := ReplaceSignalHandler(SIGPIPE, SignalHandler(SIG_IGN));
  {$ENDIF}
  Client := TFPHTTPClient.Create(nil);
  try
    RequestStream := TStringStream.Create(Body);
    ResponseStream := TNCResponseStream.Create(Client, OnBody);
    Client.ConnectTimeout := csConnectTimeoutMs;
    Client.IOTimeout := csIdleTimeoutMs;
    Client.RequestHeaders.AddStrings(Headers);
    Client.RequestBody := RequestStream;
    Client.OnGetSocketHandler := @ProvideSocketHandler;
    try
      Client.HTTPMethod('POST', URL, ResponseStream, []);
    except
      on ENCTransferEnd do ;
      on E: ESocketError do raise ENCConnectionError.Create(E.Message);
      on E: EHTTPClient do raise ENCConnectionError.Create(E.Message);
      on E: EStreamError do raise ENCConnectionError.Create(E.Message);
    end;
    Result.StatusCode := Client.ResponseStatusCode;
    if Result.StatusCode = 0 then
      raise ENCConnectionError.Create('the server closed the connection' +
        ' without an answer');
    Result.RetryAfter := Client.GetHeader(Client.ResponseHeaders, 'Retry-After');
  finally
    Client.Free;
    ResponseStream.Free;
    RequestStream.Free;
    {$IFDEF UNIX}
    FpSignal(SIGPIPE, PreviousPipeHandler);
    {$ENDIF}
  end;
end;

procedure TNCHttpTransport.Wait(Milliseconds: integer);
var
  Deadline: QWord;
begin
  Deadline := GetTickCount64() + QWord(Milliseconds);
  while (GetTickCount64() < Deadline) and
    not (Assigned(FStopCheck) and FStopCheck()) do Sleep(csStopPollMs);
end;

{ TNCHttpBackend }

function IsSuccess(StatusCode: integer): boolean;
begin
  Result := (StatusCode >= 200) and (StatusCode <= 299);
end;

function IsRetryStatus(StatusCode: integer): boolean;
begin
  case StatusCode of
    408, 409, 429, 500..599: Result := true;
    else Result := false;
  end;
end;

// Whether the status may be about the content of the request, and not about the key,
// the address or the load of the server. Some servers answer a picture with 500.
function IsContentStatus(StatusCode: integer): boolean;
begin
  case StatusCode of
    401, 403, 404, 408, 409, 429, 501..599: Result := false;
    else Result := true;
  end;
end;

constructor TNCHttpBackend.Create(const Options: TNCProviderOptions;
  Transport: TNCHttpTransport);
begin
  inherited Create();
  FOptions := Options;
  FTransport := Transport;
  if Assigned(FTransport) then exit;
  FTransport := TNCHttpTransport.Create();
  if AnsiStartsText('https:', FOptions.Endpoint) and not InitSSLInterface() then
    raise ENCBackendError.Create('https needs the OpenSSL library, which could' +
      ' not be loaded');
end;

destructor TNCHttpBackend.Destroy();
begin
  FTransport.Free;
  inherited Destroy();
end;

function TNCHttpBackend.RequestMaxTokens(Default: integer): integer;
begin
  Result := FOptions.MaxTokens;
  if Result = 0 then Result := Default;
  if (MaxReplyTokens > 0) and ((Result = 0) or (Result > MaxReplyTokens)) then
    Result := MaxReplyTokens;
end;

function TNCHttpBackend.RequestEffort(): string;
begin
  Result := FOptions.Effort;
  if AvoidsReasoning and (Result <> '') then Result := csLowestEffort;
end;

procedure TNCHttpBackend.TakeText(const Text: string);
begin
  if FScanner.Stopped then
  begin
    // The model writes on: that text would cost more than the counts are worth.
    if Trim(Text) <> '' then EndReply();
    exit;
  end;
  FScanner.Add(Text);
  if FScanner.Stopped then FStopStringTime := GetTickCount64();
end;

procedure TNCHttpBackend.EndReply();
begin
  FHasReplyEnded := true;
end;

function TNCHttpBackend.IsTransferOver(): boolean;
begin
  Result := StopRequested() or (FScanner.Stopped and
    (GetTickCount64() - FStopStringTime >= csTokenCountWaitMs));
end;

procedure TNCHttpBackend.TakeData(const Data: string);
var
  Event: TJSONData;
  ErrorMessage: string;
begin
  if FHasReplyEnded then exit;
  if Data = '[DONE]' then
  begin
    EndReply();
    exit;
  end;
  Event := nil;
  try
    try
      Event := GetJSON(Data);
    except
      on E: Exception do
        raise ENCBackendError.Create('unreadable event in the reply: ' + E.Message);
    end;
    if not (Event is TJSONObject) then exit;
    ErrorMessage := JSONErrorMessage(Event);
    if (ErrorMessage <> '') or (JSONText(Event, 'type') = 'error') then
    begin
      ErrorMessage := 'error during the reply: ' + ErrorMessage;
      // What status 529 says when it comes before the reply.
      if JSONText(Event, 'error.type') = 'overloaded_error' then
        raise ENCConnectionError.Create(ErrorMessage);
      raise ENCBackendError.Create(ErrorMessage);
    end;
    DecodeEvent(TJSONObject(Event));
  finally
    Event.Free;
  end;
end;

function TNCHttpBackend.TakeBody(StatusCode: integer;
  const Bytes: string): boolean;
begin
  if IsSuccess(StatusCode) then
  begin
    FSplitter.Add(Bytes);
    Result := not FHasReplyEnded and not IsTransferOver();
  end
  else
  begin
    FErrorBody := FErrorBody + Bytes;
    Result := Length(FErrorBody) < csMaxErrorBodyBytes;
  end;
end;

function TNCHttpBackend.Exchange(const Body: string): TNCHttpAnswer;
var
  Headers: TStringList;
begin
  FErrorBody := '';
  FHasReplyEnded := false;
  FStopReason := nsrEndOfReply;
  FSplitter := TNCEventSplitter.Create(@TakeData);
  Headers := TStringList.Create();
  try
    Headers.Add('Content-Type: application/json');
    Headers.Add('User-Agent: NeuralCoder');
    AddProviderHeaders(Headers);
    Result := FTransport.Post(RequestURL(), Headers, Body, @TakeBody);
    if not IsSuccess(Result.StatusCode) then exit;
    // A stop may cut an event in the middle: Finish would report it as unreadable.
    if StopRequested() then exit;
    if not FHasReplyEnded then FSplitter.Finish();
    if not FHasReplyEnded and not FScanner.Stopped then
      raise ENCConnectionError.Create('the connection ended before the end of' +
        ' the reply');
  finally
    Headers.Free;
    FreeAndNil(FSplitter);
  end;
end;

procedure TNCHttpBackend.ExchangeWithRetries(const Body: string);
var
  Answer: TNCHttpAnswer;
  RetryCount, WaitMs, RetryAfterSeconds: integer;
  Failure: string;
  CanRetry: boolean;

  function StatusFailure(): string;
  var
    ErrorData: TJSONData;
    ErrorMessage: string;
  begin
    ErrorMessage := '';
    ErrorData := nil;
    try
      try
        ErrorData := GetJSON(FErrorBody);
        if Assigned(ErrorData) then ErrorMessage := JSONErrorMessage(ErrorData);
      except
        on Exception do ; // not JSON: the status has to do
      end;
    finally
      ErrorData.Free;
    end;
    Result := 'status ' + IntToStr(Answer.StatusCode);
    if ErrorMessage <> '' then Result := Result + ': ' + ErrorMessage;
  end;

begin
  RetryCount := 0;
  while not StopRequested() do
  begin
    Answer.RetryAfter := '';
    FIsRefused := false;
    try
      Answer := Exchange(Body);
      if IsSuccess(Answer.StatusCode) then exit;
      Failure := StatusFailure();
      FIsRefused := IsContentStatus(Answer.StatusCode);
      CanRetry := IsRetryStatus(Answer.StatusCode);
    except
      on E: ENCBackendError do
      begin
        // Only the token counts are missing.
        if FScanner.Stopped then exit;
        if not (E is ENCConnectionError) then raise;
        Failure := E.Message;
        CanRetry := FScanner.Text = '';
      end;
    end;
    if StopRequested() then exit;
    WaitMs := csFirstRetryWaitMs shl RetryCount;
    if TryStrToInt(Trim(Answer.RetryAfter), RetryAfterSeconds) and
      (RetryAfterSeconds >= 0) then
    begin
      if RetryAfterSeconds > csMaxRetryAfterSeconds then
      begin
        Failure := Failure + ' (the server asks to wait ' +
          IntToStr(RetryAfterSeconds) + ' seconds)';
        CanRetry := false;
      end
      else WaitMs := RetryAfterSeconds * 1000;
    end;
    if not CanRetry or (RetryCount = csMaxRetries) then
      raise ENCBackendError.Create(Failure);
    if Assigned(FOnNotice) then
      FOnNotice(Format('[%s: no reply yet, retry in %d s]',
        [csProviderNames[FOptions.Provider], WaitMs div 1000]));
    FTransport.Wait(WaitMs);
    Inc(RetryCount);
  end;
end;

function TNCHttpBackend.Generate(const Messages: TNCMessages;
  const StopStrings: array of string; OnText: TNCTextEvent): TNCReply;
var
  Request: TJSONObject;
  Body: RawByteString;
  ErrorMessage: string;
begin
  FInputTokens := 0;
  FCachedTokens := 0;
  FCacheWriteTokens := 0;
  FOutputTokens := 0;
  Request := BuildRequest(Messages);
  try
    Body := Request.AsJSON;
  finally
    Request.Free;
  end;
  SetCodePage(Body, DefaultSystemCodePage, false);
  FScanner := TNCStopScanner.Create(StopStrings, OnText);
  FTransport.StopCheck := @IsTransferOver;
  try
    try
      ExchangeWithRetries(Body);
    except
      on E: ENCBackendError do
      begin
        ErrorMessage := csProviderNames[FOptions.Provider] + ': ' + E.Message;
        // A server may repeat the key it was sent.
        if FOptions.Key <> '' then
          ErrorMessage := StringReplace(ErrorMessage, FOptions.Key, csMaskedKey,
            [rfReplaceAll]);
        if FIsRefused and (Pos(csCacheField, FErrorBody) > 0) then
          ErrorMessage := ErrorMessage + csCacheAdvice
        else if FIsRefused and (PictureCount(Messages) > 0) then
          ErrorMessage := ErrorMessage + csPictureAdvice;
        raise ENCBackendError.Create(ErrorMessage);
      end;
    end;
    Result.Text := FScanner.Text;
    if FScanner.Stopped then Result.StopReason := nsrStopString
    else if StopRequested() then Result.StopReason := nsrStopped
    else Result.StopReason := FStopReason;
    if (FInputTokens > 0) and (MessageBytes(Messages) > 0) then
      FTokensPerByte := FInputTokens / MessageBytes(Messages);
  finally
    FreeAndNil(FScanner);
  end;
end;

function TNCHttpBackend.TakesPictures(): boolean;
begin
  // An OpenAI-style server does not tell whether its model takes them.
  Result := (FOptions.Pictures = nswOn) or
    ((FOptions.Pictures = nswUnset) and (FOptions.Provider = npAnthropic));
end;

function TNCHttpBackend.ContextLength(): integer;
begin
  Result := FOptions.ContextLength;
end;

function TNCHttpBackend.CountTokens(const Messages: TNCMessages): integer;
begin
  if FTokensPerByte > 0 then Result := Round(MessageBytes(Messages) * FTokensPerByte)
  else Result := inherited CountTokens(Messages);
end;

end.
