unit uwebuihttp;

(*
uwebuihttp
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

// uwebuihttp -- the WebUIServer HTTP side: a route table (method + path
// prefix) that feature units fill through TWebUIFeature, the static files of
// the client folder and of <data>/outputs (/files/), and the system and job
// endpoints. The server is threaded: fcl-web runs each connection on its own
// thread, so a route handler must only read the handler's fields, submit jobs
// and read snapshots. Code that touches a loaded checkpoint runs as a compute
// job (see uwebuijobs). Register every route before the server starts.
//
// Every request passes CheckRequestAllowed first: the Host header must name
// this server (stops DNS rebinding) and a request that changes something must
// not come from another site's page (Origin, Content-Type). This is request
// validation, not a login: anyone who can reach the port can use the UI.
// The same checks run before the body is read, and the route's body rule
// (size, content types) decides whether it is read at all.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, SyncObjs, fpjson, ssockets, httpdefs, httpprotocol, fphttpserver,
  neuralvolume, neuralthread, neuralhfhub, neuralchathttp,
  neuralchatengine, uwebuioptions, uwebuijobs, uwebuisettings;

const
  // Larger request bodies get 413 without being read (WebUIJSONBodyRule).
  csWebUIMaxRequestBodyBytes = 1024 * 1024;
  // A JSON body must arrive within this time: 1 MiB at 35 KB/s, far below
  // any link a browser sends over.
  csWebUIJSONBodyTimeMs = 30 * 1000;
  // No byte for this long while a request is read ends the connection: a
  // browser that is sending never pauses so long.
  csWebUIReceiveTimeoutMs = 30 * 1000;
  // A streamed answer ends when its client takes no data for this long: the
  // compute thread writes it. Other replies have no such limit.
  csWebUIStreamSendTimeoutMs = 30 * 1000;
  // At the stop, open connections get this long to end by themselves.
  csWebUIStopGraceMs = 2000;
  // The program ends when accepting fails this long for another reason than a
  // shortage (IsAcceptShortage), with no connection accepted in between.
  csWebUIAcceptGiveUpMs = 60 * 1000;
  // The request line and headers must arrive within this time.
  csWebUIRequestHeadTimeMs = 30 * 1000;
  // A refused request's body up to this size is read and dropped, so the
  // refusal reaches a browser that is still sending; larger ones are not read.
  csWebUIMaxDiscardedBodyBytes = 1024 * 1024;
  // fpjson parses recursively without a limit: deeper text could overflow the
  // stack, so JSON from a client or the hub nests at most this deep.
  csWebUIMaxJSONDepth = csMaxJSONDepth;
  // Sent with every response: no framing, no type sniffing, no referrer, and
  // scripts, styles, images, media and requests from this server only.
  csWebUISecurityHeaders: array[0..3, 0..1] of string = (
    ('X-Frame-Options', 'DENY'),
    ('X-Content-Type-Options', 'nosniff'),
    ('Referrer-Policy', 'no-referrer'),
    ('Content-Security-Policy', 'default-src ''self''; script-src ''self'';' +
      ' style-src ''self'' ''unsafe-inline''; img-src ''self'' data:;' +
      ' media-src ''self''; connect-src ''self''; frame-ancestors ''none'''));
  // The 500 sentence of a request that raised; the details go to stdout.
  csWebUIInternalErrorText = 'The program could not do this. Try again; if it' +
    ' keeps failing, restart the program.';

type
  // A JSON number written as plain decimals with up to 15 significant digits
  // ("0.995921"), not as Str's exponent form ("9.9592100000000002E-001").
  TWebUIPlainNumber = class(TJSONFloatNumber)
  protected
    function GetAsString: TJSONStringType; override;
  end;

  // Answers one routed request; PathRest is the request path after the
  // route's PathPrefix, still percent-encoded.
  TWebUIRouteHandler = procedure(ARequest: TFPHTTPConnectionRequest;
    AResponse: TFPHTTPConnectionResponse; const PathRest: string) of object;

  TWebUIFileUse = procedure(const FileName: string; IsOpen: boolean) of object;

  // A read-only TMemoryStream over a request or response body, without copying it.
  TStringBodyStream = class(TMemoryStream)
  private
    FText: string;
  protected
    function Realloc(var NewCapacity: PtrInt): Pointer; override;
  public
    constructor Create(const AText: string);
  end;

  // Counts the requests of one route whose body is being read or answered;
  // at most Max at a time. Any thread.
  TWebUIBodySlots = class(TObject)
  private
    FInUse, FMax: longint;
  public
    constructor Create(AMax: integer);
    function TryEnter(): boolean;
    procedure Leave();
  end;

  // What a route takes as request body; WebUIJSONBodyRule is the rule of a
  // route added without one.
  TWebUIBodyRule = record
    MaxBodyBytes: int64;
    MaxBodyMs: integer;       // the whole body must arrive within this time
    // The Content-Type of a body must start with one of these (lower case);
    // ContentTypeText names them in the 415 sentence.
    ContentTypePrefixes: array of string;
    ContentTypeText: string;
    // True: the body stays bytes in TWebUIConnectionRequest.Body (Content is
    // empty), a Content-Length is required and Transfer-Encoding refused.
    IsBinary: boolean;
    Slots: TWebUIBodySlots;   // not owned; nil = no limit
    TooLargeText: string;     // the 413 sentence
    BusyText: string;         // the 429 sentence when Slots are all in use
    WrongTypeText: string;    // the 415 sentence; '' = one naming the types
    IncompleteText: string;   // 400 body_incomplete: the sender stopped early
    TooSlowText: string;      // 408 request_timeout: MaxBodyMs or a pause passed
    // A route that is off: every request gets OffStatus, OffCode and OffText
    // before its body is read ('' = on).
    OffText, OffCode: string;
    OffStatus: integer;
  end;

  // How the body of a request arrived.
  TWebUIBodyArrival = (baComplete, baEndedEarly, baTooSlow);

  TWebUIRoute = record
    Method: string;       // '' = any method
    PathPrefix: string;   // ending in '/' = prefix match, else exact match
    Handler: TWebUIRouteHandler;
    BodyRule: TWebUIBodyRule;
  end;

  TWebUIHTTPHandler = class;

  // A group of routes added by one unit (debug jobs, checkpoints, chat, ...).
  // TWebUIHTTPHandler.AddFeature owns it and calls RegisterRoutes once.
  TWebUIFeature = class(TObject)
  protected
    // True once the program began to stop; false without a Handler.
    function IsStopping(): boolean;
  public
    Handler: TWebUIHTTPHandler;
    procedure RegisterRoutes(); virtual; abstract;
    // Adds the feature's fields to GET /api/system; nothing by default.
    procedure AddSystemFields(Reply: TJSONObject); virtual;
  end;

  // A request with what TWebUIHTTPConnection decided about its body.
  TWebUIConnectionRequest = class(TFPHTTPConnectionRequest)
  public
    // Owned: the body of a route whose rule IsBinary (read-only), else nil.
    Body: TMemoryStream;
    // The slots this request holds until ReleaseBody or destruction.
    HeldSlots: TWebUIBodySlots;
    // The route's slots were all in use: the body was not read (429).
    IsSlotRefused: boolean;
    // Not baComplete: the body was dropped and the request is refused.
    BodyArrival: TWebUIBodyArrival;
    procedure ReleaseBody();
    destructor Destroy; override;
  end;

  // The socket calls of one connection; Recv fails once a deadline set by
  // the connection has passed, and notes when the peer ended the stream.
  TWebUISocketHandler = class(TSocketHandler)
  private
    FDeadlineTicks: QWord;   // 0 = none
  public
    IsPastDeadline: boolean;
    HasEnded: boolean;       // a Recv returned 0
    procedure StartDeadline(TimeMs: integer);
    function Recv(const Buffer; Count: integer): integer; override;
  end;

  // Reads a body only when CheckRequestAllowed will accept the request, and
  // only after taking a slot of the route's rule; reading has time limits.
  TWebUIHTTPConnection = class(TFPHTTPConnection)
  private
    // Reads the body within TimeMs; any shortfall drops it.
    function ReadBodyWithin(ARequest: TFPHTTPConnectionRequest;
      TimeMs: integer): TWebUIBodyArrival;
  protected
    procedure SetupSocket; override;
    procedure ReadRequestContent(ARequest: TFPHTTPConnectionRequest); override;
  public
    SocketHandler: TWebUISocketHandler;   // not owned (the socket owns it)
    destructor Destroy; override;
  end;

  TWebUIHTTPServer = class(TChatHTTPServer)
  private
    FNewSocketHandler: TWebUISocketHandler;   // accept thread only
    // The live connections, each with an open socket; FConnectionsLock guards it.
    FOpenConnections: TFPList;
    FConnectionsLock: TCriticalSection;
    procedure ForgetConnection(Connection: TWebUIHTTPConnection);
    // Wakes every connection thread that waits in a send or a receive.
    procedure ShutdownOpenConnections();
  protected
    function CreateRequest: TFPHTTPConnectionRequest; override;
    function CreateConnection(Data: TSocketStream): TFPHTTPConnection; override;
    procedure DoConnect(Sender: TObject; Data: TSocketStream); override;
    // The thread touches nothing of the server once ConnectionCount is lowered.
    function CreateConnectionThread(
      Conn: TFPHTTPConnection): TFPHTTPConnectionThread; override;
    function GetSocketHandler(const AUseSSL: boolean): TSocketHandler; override;
  public
    // Not owned; its routes give the body rules. Set by CreateWebUIHTTPServer.
    Handler: TWebUIHTTPHandler;
    // Default csWebUIReceiveTimeoutMs; the selftest sets less.
    ReceiveTimeoutMs: integer;
    // Likewise csWebUIStreamSendTimeoutMs.
    StreamSendTimeoutMs: integer;
    // Likewise csWebUIStopGraceMs.
    StopGraceMs: integer;
    constructor Create(AOwner: TComponent); override;
    // Ends the connections still open after StopGraceMs; waits for all threads.
    destructor Destroy; override;
  end;

  // The OnRequest handler of the web UI server. Owns its features; not the
  // job system.
  TWebUIHTTPHandler = class(TObject)
  private
    FRoutes: array of TWebUIRoute;
    FFeatures: TFPList;
    FStopRequested: longint;
    FAcceptedHosts: TStringList;   // lower case "host:port"
    FStartedMs: int64;
    FHasAnnouncedListening: boolean;
    // Accept thread only. When accepting began to fail for another reason than
    // a shortage, and when the last warning was printed; 0 = not, never.
    FAcceptFailingSinceTicks, FAcceptWarningTicks: QWord;
    // Options.Host is csWebUIAllNetworksHost.
    function ListensOnAllNetworks(): boolean;
    function IsAcceptedHost(const HostPort: string): boolean;
    // OriginHostPort names this program's page; RequestHost is the request's
    // Host header, already accepted.
    function IsAcceptedOriginHost(const OriginHostPort,
      RequestHost: string): boolean;
    function AllowedMethods(const PathPrefix: string): string;
    procedure HandleSystem(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleSettingsGet(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleSettingsPost(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleJobList(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleJobGet(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleJobPost(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleUnknownAPI(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleClientFile(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleOutputFile(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    Options: TWebUIOptions;
    // Owned; the start values of Options until LoadFromFile is called.
    EngineSettings: TWebUIEngineSettings;
    JobSystem: TWebUIJobSystem;   // not owned
    OutputsDir: string;           // <data>/outputs, served under /files/
    // Match the resolved folder so escaped output URLs use the same handler.
    HandledOutputDir: string;
    OutputFileHandler: TWebUIRouteHandler;
    // Printed once by the accept loop, when the port is bound.
    ListeningText: string;
    // Default csWebUIAcceptGiveUpMs; the selftest sets less.
    AcceptGiveUpMs: integer;
    constructor Create(const AOptions: TWebUIOptions;
      AJobSystem: TWebUIJobSystem);
    destructor Destroy; override;
    // The 403 sentences of RequestRefusal.
    function HostRefusalText(const RequestHost: string): string;
    function OriginRefusalText(const Origin, RequestHost: string): string;
    // Adds a route; the longest matching PathPrefix wins, then the first added.
    // Without BodyRule the route takes WebUIJSONBodyRule.
    procedure AddRoute(const Method, PathPrefix: string;
      Handler: TWebUIRouteHandler); overload;
    procedure AddRoute(const Method, PathPrefix: string;
      Handler: TWebUIRouteHandler; const BodyRule: TWebUIBodyRule); overload;
    // Takes ownership of Feature and lets it register its routes.
    procedure AddFeature(Feature: TWebUIFeature);
    // Index of the route for Method + Path, or -1; AnyMethodRoute is the
    // route the path alone selects (-1 when none), for a 405.
    function FindRoute(const Method, Path: string; out PathRest: string;
      out AnyMethodRoute: integer): integer;
    // Answers the request (or 405s it) when a path matches; false = 404.
    function RouteRequest(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse): boolean;
    // The body rule of the route the request's method and path select (the
    // JSON rule for an unknown address or method).
    function BodyRuleFor(ARequest: TFPHTTPConnectionRequest): TWebUIBodyRule;
    // Host, Content-Length, body size, Origin and Content-Type checks on the
    // headers alone; true with the refusal's status, sentence and error.code.
    function RequestRefusal(ARequest: TFPHTTPConnectionRequest;
      const Rule: TWebUIBodyRule; out Code: integer;
      out Text, ErrorCode: string): boolean;
    // RequestRefusal, the route's slots, then how the body arrived; false
    // after it sent the refusal.
    function CheckRequestAllowed(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse): boolean;
    // TFPHTTPServer.OnRequest: checks, routes, 404s, and turns exceptions into 500s.
    procedure HandleRequest(Sender: TObject;
      var ARequest: TFPHTTPConnectionRequest;
      var AResponse: TFPHTTPConnectionResponse);
    function SystemJSON(): TJSONObject;
    // EngineSettings.SettingsJSON with now_ms, reload_pending and
    // loaded_checkpoint (the id reload_pending is about, or null).
    function SettingsReplyJSON(): TJSONObject;
    // TFPHTTPServer.OnAcceptIdle, also called at each connection: prints
    // ListeningText the first time; ends the accept loop after RequestStop.
    procedure AcceptIdle(Sender: TObject);
    // TSocketServer.OnAcceptError: keeps the accept loop running through a
    // shortage of file handles; when it gives up, E.Message is the reason.
    procedure AcceptError(Sender: TObject; ASocket: longint; E: Exception;
      var ErrorAction: TAcceptErrorAction);
    // AcceptError for the socket error ErrorCode; waits before a new attempt.
    function ActionAfterAcceptError(ErrorCode: integer): TAcceptErrorAction;
    // The port was bound: a later failure is not about the port.
    property HasAnnouncedListening: boolean read FHasAnnouncedListening;
    // Any thread, signal handlers included: Server.Active := true returns
    // within AcceptIdleTimeout.
    procedure RequestStop();
    function StopRequested(): boolean;
  end;

  TByteRangeKind = (brkNone, brkRange, brkUnsatisfiable);

// A threaded server on Host:Port wired to Handler; Active := true blocks.
function CreateWebUIHTTPServer(Handler: TWebUIHTTPHandler; const Host: string;
  Port: integer): TWebUIHTTPServer;
// At most csWebUIMaxRequestBodyBytes of application/json, read into Content.
function WebUIJSONBodyRule(): TWebUIBodyRule;
// The Content-Length header as a number; -1 when it is missing or not digits.
function RequestBodyBytes(ARequest: TFPHTTPConnectionRequest): int64;
// A read that gets no byte for TimeMs fails; writing keeps its own limit.
procedure SetSocketReceiveTimeout(Socket: TSocketStream; TimeMs: integer);
// A write fails when the client takes no data for TimeMs. Only for replies a
// job writes: a paused download may wait without limit.
procedure SetSocketSendTimeout(Socket: TSocketStream; TimeMs: integer);
// True when Text is 1..MaxDigits characters, all '0'..'9'.
function IsDecimalDigits(const Text: string; MaxDigits: integer): boolean;
// The request path without the query string, still percent-encoded.
function RequestPath(ARequest: TFPHTTPConnectionRequest): string;
// Decodes %XX escapes; false on a malformed escape.
function PercentDecode(const Encoded: string; out Decoded: string): boolean;
// The file below RootDir that UrlPath (relative, percent-encoded) names; false
// for escapes, absolute paths, '\', ':', NUL or an IsAliasedPathSegment segment.
function ResolveStaticPath(const RootDir, UrlPath: string;
  out FileName: string): boolean;
// True for names a job is still writing (<name>.tmp, <name>.part).
function IsPartialFileName(const FileName: string): boolean;
function ContentTypeForFile(const FileName: string): string;
// One "bytes=a-b", "bytes=a-" or "bytes=-n" range of a FileBytes file;
// brkNone for no, several or malformed ranges (send the whole file).
function ParseByteRange(const RangeHeader: string; FileBytes: int64;
  out FirstByte, LastByte: int64): TByteRangeKind;
// GET/HEAD of the file UrlPath names below RootDir: 403 when rejected, 404
// when missing or partial, 206/416 for a Range, else 200; no-cache.
procedure ServeStaticFile(const RootDir, UrlPath: string;
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse);
// FileName must come from ResolveStaticPath. FileUse tracks a response until the file closes.
procedure ServeResolvedFile(const FileName: string; ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; FileUse: TWebUIFileUse = nil);
// The line that says where to open the page of a server on Host and Port.
function WebUIListeningText(const Host: string; Port: integer): string;
// True when Text's arrays and objects nest at most MaxDepth deep (brackets in
// strings, escapes included, do not count). One pass, no parsing.
function IsJSONNestingWithin(const Text: string;
  MaxDepth: integer = csWebUIMaxJSONDepth): boolean;
// ParseJSONObjectBody after IsJSONNestingWithin; false with ErrMsg.
function ParseWebUIBody(const Body: string; out RequestObject: TJSONObject;
  out ErrMsg: string): boolean;
// True when Value is one of List.
function IsStringInList(const Value: string; const List: array of string): boolean;
// Items as a JSON array of strings.
function StringArrayJSON(const Items: array of string): TJSONArray;
// Value rounded to Decimals places, a TWebUIPlainNumber.
function RoundedNumberJSON(Value: double; Decimals: integer): TJSONFloatNumber;
// The first field of Obj that is not one of Known (IgnoredField aside); ''.
function FirstUnknownField(Obj: TJSONObject; const Known: array of string;
  const IgnoredField: string = ''): string;
// True for '..' and for segments Windows maps to another file or a device: a
// name ending in '.' or ' ', or CON, PRN, AUX, NUL, COM1-9, LPT1-9 (any case).
function IsAliasedPathSegment(const Segment: string): boolean;
// The JSON object in the request body ({} when empty); false after it sent 400.
function ParseRequestObject(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; out RequestObject: TJSONObject): boolean;
// {"now_ms": .., Name: Value}; sends it with Code.
procedure SendJSONWithTime(AResponse: TFPHTTPConnectionResponse; Code: integer;
  const Name: string; Value: TJSONData);
// 405 with an Allow header listing AllowedMethods ("GET, HEAD").
procedure SendMethodNotAllowed(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const AllowedMethods: string);

implementation

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF} sockets, Math;

type
  // A read-only window [Start, Start + Length) of a file; owns the file.
  TFileRangeStream = class(TStream)
  private
    FFile: TFileStream;
    FFileUse: TWebUIFileUse;
    FStart, FLength, FPosition: int64;
  protected
    function GetSize: int64; override;
  public
    constructor Create(AFile: TFileStream; AStart, ALength: int64; FileUse: TWebUIFileUse);
    destructor Destroy; override;
    function Read(var Buffer; Count: longint): longint; override;
    function Seek(const Offset: int64; Origin: TSeekOrigin): int64; override;
  end;

constructor TStringBodyStream.Create(const AText: string);
begin
  inherited Create;
  FText := AText;
  SetPointer(PChar(FText), Length(FText));
end;

function TStringBodyStream.Realloc(var NewCapacity: PtrInt): Pointer;
begin
  // Clear (from Destroy) asks for 0: the string frees its own memory.
  if NewCapacity > 0 then
    raise EStreamError.Create('A request body cannot be written to.');
  Result := nil;
end;

constructor TFileRangeStream.Create(AFile: TFileStream; AStart, ALength: int64;
  FileUse: TWebUIFileUse);
begin
  inherited Create;
  if Assigned(FileUse) then FileUse(AFile.FileName, true);
  FFileUse := FileUse;
  FFile := AFile;
  FStart := AStart;
  FLength := ALength;
end;

destructor TFileRangeStream.Destroy;
var
  FileName: string;
begin
  if Assigned(FFileUse) then FileName := FFile.FileName;
  FFile.Free;
  if Assigned(FFileUse) then FFileUse(FileName, false);
  inherited Destroy;
end;

function TFileRangeStream.GetSize: int64;
begin
  Result := FLength;
end;

function TFileRangeStream.Read(var Buffer; Count: longint): longint;
var
  Remaining: int64;
begin
  Remaining := FLength - FPosition;
  if Count > Remaining then Count := longint(Remaining);
  if Count <= 0 then Exit(0);
  FFile.Position := FStart + FPosition;
  Result := FFile.Read(Buffer, Count);
  Inc(FPosition, Result);
end;

function TFileRangeStream.Seek(const Offset: int64; Origin: TSeekOrigin): int64;
begin
  case Origin of
    soBeginning: FPosition := Offset;
    soCurrent: FPosition := FPosition + Offset;
    soEnd: FPosition := FLength + Offset;
  end;
  if FPosition < 0 then FPosition := 0;
  Result := FPosition;
end;

{ TWebUIFeature }

function TWebUIFeature.IsStopping(): boolean;
begin
  Result := (Handler <> nil) and Handler.StopRequested();
end;

procedure TWebUIFeature.AddSystemFields(Reply: TJSONObject);
begin
end;

{ TWebUIBodySlots }

constructor TWebUIBodySlots.Create(AMax: integer);
begin
  inherited Create;
  FMax := AMax;
end;

function TWebUIBodySlots.TryEnter(): boolean;
begin
  Result := InterLockedIncrement(FInUse) <= FMax;
  if not Result then InterLockedDecrement(FInUse);
end;

procedure TWebUIBodySlots.Leave();
begin
  InterLockedDecrement(FInUse);
end;

{ TWebUIConnectionRequest }

procedure TWebUIConnectionRequest.ReleaseBody();
begin
  FreeAndNil(Body);
  if HeldSlots <> nil then HeldSlots.Leave();
  HeldSlots := nil;
end;

destructor TWebUIConnectionRequest.Destroy;
begin
  ReleaseBody();
  inherited Destroy;
end;

{ TWebUISocketHandler }

procedure TWebUISocketHandler.StartDeadline(TimeMs: integer);
begin
  FDeadlineTicks := GetTickCount64() + QWord(TimeMs);
  IsPastDeadline := false;
  HasEnded := false;
end;

function TWebUISocketHandler.Recv(const Buffer; Count: integer): integer;
begin
  if (FDeadlineTicks <> 0) and (GetTickCount64() > FDeadlineTicks) then
  begin
    IsPastDeadline := true;
    FLastError := -1;
    Exit(-1);
  end;
  Result := inherited Recv(Buffer, Count);
  if Result = 0 then HasEnded := true;
end;

// OptionName is SO_RCVTIMEO or SO_SNDTIMEO.
procedure SetSocketTimeout(Socket: TSocketStream; OptionName, TimeMs: integer);
var
  {$IFDEF UNIX}
  Time: TTimeVal;
  {$ELSE}
  Time: longword;
  {$ENDIF}
begin
  {$IFDEF UNIX}
  Time.tv_sec := TimeMs div 1000;
  Time.tv_usec := (TimeMs mod 1000) * 1000;
  {$ELSE}
  Time := TimeMs;
  {$ENDIF}
  fpsetsockopt(Socket.Handle, SOL_SOCKET, OptionName, @Time, SizeOf(Time));
end;

procedure SetSocketReceiveTimeout(Socket: TSocketStream; TimeMs: integer);
begin
  SetSocketTimeout(Socket, SO_RCVTIMEO, TimeMs);
end;

procedure SetSocketSendTimeout(Socket: TSocketStream; TimeMs: integer);
begin
  SetSocketTimeout(Socket, SO_SNDTIMEO, TimeMs);
end;

{ TWebUIHTTPConnection }

destructor TWebUIHTTPConnection.Destroy;
begin
  // Before the inherited destructor closes the socket.
  if Server is TWebUIHTTPServer then
    TWebUIHTTPServer(Server).ForgetConnection(Self);
  inherited Destroy;
end;

procedure TWebUIHTTPConnection.SetupSocket;
var
  TimeoutMs: integer;
begin
  inherited SetupSocket;
  TimeoutMs := csWebUIReceiveTimeoutMs;
  if Server is TWebUIHTTPServer then
    TimeoutMs := TWebUIHTTPServer(Server).ReceiveTimeoutMs;
  SetSocketReceiveTimeout(Socket, TimeoutMs);
  if SocketHandler <> nil then
    SocketHandler.StartDeadline(csWebUIRequestHeadTimeMs);
end;

function TWebUIHTTPConnection.ReadBodyWithin(ARequest: TFPHTTPConnectionRequest;
  TimeMs: integer): TWebUIBodyArrival;
var
  NoContent: string;
begin
  Result := baComplete;
  if SocketHandler <> nil then SocketHandler.StartDeadline(TimeMs);
  try
    inherited ReadRequestContent(ARequest);
  except
    // A pause past the receive timeout, the deadline or a broken connection.
    on E: Exception do Result := baTooSlow;
  end;
  // fcl-web stops at the end of the stream and keeps the unread rest as
  // unset bytes: such a body is dropped.
  if (Result = baComplete) and (SocketHandler <> nil) and
    SocketHandler.HasEnded then Result := baEndedEarly;
  if Result <> baComplete then
  begin
    NoContent := '';
    // InitContent is TRequest's (protected; reached through this unit's class).
    TWebUIConnectionRequest(ARequest).InitContent(NoContent);
  end;
end;

procedure TWebUIHTTPConnection.ReadRequestContent(
  ARequest: TFPHTTPConnectionRequest);
var
  WebUIRequest: TWebUIConnectionRequest;
  Handler: TWebUIHTTPHandler;
  Rule: TWebUIBodyRule;
  RefusalCode: integer;
  RefusalText, ErrorCode, NoContent, BodyText: string;
  IsRefused: boolean;
begin
  Handler := nil;
  if Server is TWebUIHTTPServer then Handler := TWebUIHTTPServer(Server).Handler;
  if (Handler = nil) or not (ARequest is TWebUIConnectionRequest) then
  begin
    ReadBodyWithin(ARequest, csWebUIJSONBodyTimeMs);
    exit;
  end;
  WebUIRequest := TWebUIConnectionRequest(ARequest);
  NoContent := '';
  Rule := Handler.BodyRuleFor(ARequest);
  // CheckRequestAllowed sends the refusal.
  IsRefused := Handler.RequestRefusal(ARequest, Rule, RefusalCode, RefusalText,
    ErrorCode);
  if not IsRefused and (Rule.Slots <> nil) then
  begin
    IsRefused := not Rule.Slots.TryEnter();
    if IsRefused then WebUIRequest.IsSlotRefused := true
    else WebUIRequest.HeldSlots := Rule.Slots;
  end;
  if IsRefused then
  begin
    // Both parsers agree on a small length: read and drop it, so a browser
    // that is still sending receives the refusal.
    if (RequestBodyBytes(ARequest) = ARequest.ContentLength) and
      (ARequest.ContentLength <= csWebUIMaxDiscardedBodyBytes) then
      ReadBodyWithin(ARequest, csWebUIJSONBodyTimeMs);
    WebUIRequest.InitContent(NoContent);
    exit;
  end;
  WebUIRequest.BodyArrival := ReadBodyWithin(ARequest, Rule.MaxBodyMs);
  if Rule.IsBinary and (WebUIRequest.BodyArrival = baComplete) then
  begin
    // Moved, not copied; an empty Content also keeps InitPostVars from
    // copying the body once more.
    BodyText := WebUIRequest.Content;
    WebUIRequest.InitContent(NoContent);
    WebUIRequest.Body := TStringBodyStream.Create(BodyText);
  end;
end;

{ TWebUIHTTPServer }

constructor TWebUIHTTPServer.Create(AOwner: TComponent);
begin
  inherited Create(AOwner);
  FOpenConnections := TFPList.Create;
  FConnectionsLock := TCriticalSection.Create;
  ReceiveTimeoutMs := csWebUIReceiveTimeoutMs;
  StreamSendTimeoutMs := csWebUIStreamSendTimeoutMs;
  StopGraceMs := csWebUIStopGraceMs;
end;

destructor TWebUIHTTPServer.Destroy;
const
  csPollMs = 50;
var
  StartTick: QWord;
begin
  Active := false;
  StartTick := GetTickCount64();
  while (ConnectionCount > 0) and
    (GetTickCount64() - StartTick < QWord(StopGraceMs)) do Sleep(csPollMs);
  // No time limit: a connection thread may wait for a job that is ending, and
  // the features must outlive it.
  while ConnectionCount > 0 do
  begin
    ShutdownOpenConnections();
    Sleep(csPollMs);
  end;
  inherited Destroy;
  FOpenConnections.Free;
  FConnectionsLock.Free;
end;

procedure TWebUIHTTPServer.ForgetConnection(Connection: TWebUIHTTPConnection);
begin
  FConnectionsLock.Enter;
  try
    FOpenConnections.Remove(Connection);
  finally
    FConnectionsLock.Leave;
  end;
end;

procedure TWebUIHTTPServer.ShutdownOpenConnections();
const
  csBothDirections = 2;
var
  ConnectionPos: integer;
begin
  FConnectionsLock.Enter;
  try
    for ConnectionPos := 0 to FOpenConnections.Count - 1 do
      fpShutdown(TWebUIHTTPConnection(
        FOpenConnections[ConnectionPos]).Socket.Handle, csBothDirections);
  finally
    FConnectionsLock.Leave;
  end;
end;

function TWebUIHTTPServer.CreateConnectionThread(
  Conn: TFPHTTPConnection): TFPHTTPConnectionThread;
begin
  // Without fcl-web's thread list, which the thread would use after its
  // connection is freed, when the server may be gone.
  try
    Result := TFPHTTPConnectionThread.CreateConnection(Conn);
  except
    // No thread could start: this connection is dropped. Left open, it would
    // stay in ConnectionCount and Destroy would never end.
    on E: EThread do
    begin
      Conn.Free;
      Result := nil;
    end;
  end;
end;

function TWebUIHTTPServer.CreateRequest: TFPHTTPConnectionRequest;
begin
  Result := TWebUIConnectionRequest.Create;
end;

function TWebUIHTTPServer.GetSocketHandler(const AUseSSL: boolean): TSocketHandler;
begin
  FNewSocketHandler := nil;
  if AUseSSL then Exit(inherited GetSocketHandler(AUseSSL));
  FNewSocketHandler := TWebUISocketHandler.Create;
  Result := FNewSocketHandler;
end;

function TWebUIHTTPServer.CreateConnection(Data: TSocketStream): TFPHTTPConnection;
begin
  Result := TWebUIHTTPConnection.Create(Self, Data);
  // The accept thread creates the socket's handler just before this call.
  if (FNewSocketHandler <> nil) and (FNewSocketHandler.Socket = Data) then
    TWebUIHTTPConnection(Result).SocketHandler := FNewSocketHandler;
  FNewSocketHandler := nil;
  FConnectionsLock.Enter;
  try
    FOpenConnections.Add(Result);
  finally
    FConnectionsLock.Leave;
  end;
end;

procedure TWebUIHTTPServer.DoConnect(Sender: TObject; Data: TSocketStream);
begin
  // Under a flood of connections the accept loop is never idle.
  if Handler <> nil then Handler.AcceptIdle(Sender);
  inherited DoConnect(Sender, Data);
end;

function CreateWebUIHTTPServer(Handler: TWebUIHTTPHandler; const Host: string;
  Port: integer): TWebUIHTTPServer;
begin
  Result := TWebUIHTTPServer.Create(nil);
  Result.Handler := Handler;
  Result.Address := Host;
  // fcl-net does not look names up: it would listen on every network.
  if SameText(Host, 'localhost') then Result.Address := '127.0.0.1';
  Result.Port := Port;
  Result.Threaded := true;
  Result.OnRequest := @Handler.HandleRequest;
  Result.AcceptIdleTimeout := 250;
  Result.OnAcceptIdle := @Handler.AcceptIdle;
end;

function WebUIJSONBodyRule(): TWebUIBodyRule;
begin
  Result := Default(TWebUIBodyRule);
  Result.MaxBodyBytes := csWebUIMaxRequestBodyBytes;
  Result.MaxBodyMs := csWebUIJSONBodyTimeMs;
  Result.IncompleteText := 'The request did not arrive completely. Check the' +
    ' connection, then try again.';
  Result.TooSlowText := 'The request took too long to arrive. Check the' +
    ' connection, then try again.';
  SetLength(Result.ContentTypePrefixes, 1);
  Result.ContentTypePrefixes[0] := 'application/json';
  Result.ContentTypeText := 'application/json';
  Result.TooLargeText := 'The request body is larger than ' +
    IntToStr(csWebUIMaxRequestBodyBytes div 1024) + ' KiB. Send a smaller' +
    ' request.';
end;

function RequestBodyBytes(ARequest: TFPHTTPConnectionRequest): int64;
var
  LengthText: string;
begin
  LengthText := Trim(ARequest.GetFieldByName('Content-Length'));
  if IsDecimalDigits(LengthText, 18) then Result := StrToInt64(LengthText)
  else Result := -1;
end;

function IsDecimalDigits(const Text: string; MaxDigits: integer): boolean;
var
  CharPos: integer;
begin
  Result := (Text <> '') and (Length(Text) <= MaxDigits);
  if not Result then exit;
  for CharPos := 1 to Length(Text) do
    if not (Text[CharPos] in ['0'..'9']) then Exit(false);
end;

// "host:port" with brackets around an IPv6 host.
function HostPortText(const Host: string; Port: integer): string;
begin
  if (Pos(':', Host) > 0) and (Copy(Host, 1, 1) <> '[') then
    Result := '[' + Host + ']:' + IntToStr(Port)
  else
    Result := Host + ':' + IntToStr(Port);
end;

// Trimmed, and with ":80" when no port follows the host: browsers leave that
// port out of Host and Origin. '' stays ''.
function WithDefaultPort(const HostPort: string): string;
begin
  Result := Trim(HostPort);
  // The colons inside the brackets of an IPv6 host are not a port's.
  if (Result <> '') and (Pos(':', Copy(Result, Pos(']', Result) + 1,
    MaxInt)) = 0) then Result := Result + ':80';
end;

// True for "A.B.C.D:<Port>" with both numbers in their one usual form.
function IsIPv4HostPort(const HostPort: string; Port: integer): boolean;
var
  AddressText: string;
  Address: in_addr;
begin
  AddressText := Copy(HostPort, 1, Pos(':', HostPort) - 1);
  Result := TryStrToHostAddr(AddressText, Address) and
    (HostAddrToStr(Address) = AddressText) and
    (HostPort = AddressText + ':' + IntToStr(Port));
end;

function WebUIListeningText(const Host: string; Port: integer): string;
begin
  if Host = csWebUIAllNetworksHost then
    Result := Format('Ready: open http://127.0.0.1:%d/ in a browser on this' +
      ' computer, or http://<its IPv4 address>:%d/ on another one' +
      ' (Ctrl+C stops)', [Port, Port])
  else
    Result := Format('Ready: open http://%s:%d/ in a browser (Ctrl+C stops)',
      [Host, Port]);
end;

function RequestPath(ARequest: TFPHTTPConnectionRequest): string;
var
  QueryPos: integer;
begin
  Result := ARequest.URI;
  QueryPos := Pos('?', Result);
  if QueryPos > 0 then SetLength(Result, QueryPos - 1);
  if Result = '' then Result := '/';
end;

function PercentDecode(const Encoded: string; out Decoded: string): boolean;
var
  CharPos, DecodedLength, CodeValue: integer;
begin
  Result := false;
  SetLength(Decoded, Length(Encoded));
  DecodedLength := 0;
  CharPos := 1;
  while CharPos <= Length(Encoded) do
  begin
    Inc(DecodedLength);
    if Encoded[CharPos] = '%' then
    begin
      if CharPos + 2 > Length(Encoded) then exit;
      CodeValue := StrToIntDef('$' + Copy(Encoded, CharPos + 1, 2), -1);
      if (CodeValue < 0) or not (Encoded[CharPos + 1] in ['0'..'9', 'a'..'f', 'A'..'F'])
        or not (Encoded[CharPos + 2] in ['0'..'9', 'a'..'f', 'A'..'F']) then exit;
      Decoded[DecodedLength] := Chr(CodeValue);
      Inc(CharPos, 3);
    end
    else
    begin
      Decoded[DecodedLength] := Encoded[CharPos];
      Inc(CharPos);
    end;
  end;
  SetLength(Decoded, DecodedLength);
  Result := true;
end;

function IsAliasedPathSegment(const Segment: string): boolean;
const
  csDeviceNames: array[0..21] of string = ('CON', 'PRN', 'AUX', 'NUL', 'COM1',
    'COM2', 'COM3', 'COM4', 'COM5', 'COM6', 'COM7', 'COM8', 'COM9', 'LPT1',
    'LPT2', 'LPT3', 'LPT4', 'LPT5', 'LPT6', 'LPT7', 'LPT8', 'LPT9');
var
  BaseName: string;
  DotPos, NamePos: integer;
begin
  Result := (Segment <> '') and (Segment[Length(Segment)] in ['.', ' ']);
  if Result then exit;
  BaseName := Segment;
  DotPos := Pos('.', BaseName);
  if DotPos > 0 then BaseName := Copy(BaseName, 1, DotPos - 1);
  BaseName := UpperCase(TrimRight(BaseName));
  for NamePos := 0 to High(csDeviceNames) do
    if BaseName = csDeviceNames[NamePos] then Exit(true);
end;

function ResolveStaticPath(const RootDir, UrlPath: string;
  out FileName: string): boolean;
var
  RelativePath, RootPrefix: string;
  Segments: TStringList;
  SegmentPos: integer;
begin
  Result := false;
  FileName := '';
  if not PercentDecode(UrlPath, RelativePath) then exit;
  if (Pos(#0, RelativePath) > 0) or (Pos('\', RelativePath) > 0) or
    (Pos(':', RelativePath) > 0) then exit;
  if (RelativePath <> '') and (RelativePath[1] = '/') then exit;
  Segments := TStringList.Create;
  try
    Segments.Delimiter := '/';
    Segments.StrictDelimiter := true;
    Segments.DelimitedText := RelativePath;
    for SegmentPos := 0 to Segments.Count - 1 do
      if IsAliasedPathSegment(Segments[SegmentPos]) then exit;
  finally
    Segments.Free;
  end;
  if (RelativePath = '') or (RelativePath[Length(RelativePath)] = '/') then
    RelativePath := RelativePath + 'index.html';
  RootPrefix := IncludeTrailingPathDelimiter(ExpandFileName(RootDir));
  FileName := ExpandFileName(RootPrefix +
    StringReplace(RelativePath, '/', DirectorySeparator, [rfReplaceAll]));
  Result := (Length(FileName) > Length(RootPrefix)) and
    (Copy(FileName, 1, Length(RootPrefix)) = RootPrefix);
  if not Result then FileName := '';
end;

function IsPartialFileName(const FileName: string): boolean;
var
  Extension: string;
begin
  Extension := LowerCase(ExtractFileExt(FileName));
  Result := (Extension = '.tmp') or (Extension = '.part');
end;

function ContentTypeForFile(const FileName: string): string;
var
  Extension: string;
begin
  Extension := LowerCase(ExtractFileExt(FileName));
  if (Extension = '.html') or (Extension = '.htm') then Result := 'text/html; charset=utf-8'
  else if Extension = '.css' then Result := 'text/css; charset=utf-8'
  else if Extension = '.js' then Result := 'text/javascript; charset=utf-8'
  else if (Extension = '.json') or (Extension = '.map') then
    Result := 'application/json'
  else if Extension = '.svg' then Result := 'image/svg+xml'
  else if Extension = '.png' then Result := 'image/png'
  else if Extension = '.gif' then Result := 'image/gif'
  else if (Extension = '.jpg') or (Extension = '.jpeg') then Result := 'image/jpeg'
  else if Extension = '.wav' then Result := 'audio/wav'
  else if Extension = '.mp3' then Result := 'audio/mpeg'
  else if Extension = '.mid' then Result := 'audio/midi'
  else if Extension = '.mp4' then Result := 'video/mp4'
  else if Extension = '.webm' then Result := 'video/webm'
  else if Extension = '.ico' then Result := 'image/x-icon'
  else if Extension = '.txt' then Result := 'text/plain; charset=utf-8'
  else if Extension = '.srt' then Result := 'application/x-subrip'
  else if Extension = '.vtt' then Result := 'text/vtt; charset=utf-8'
  else Result := 'application/octet-stream';
end;

function ParseByteRange(const RangeHeader: string; FileBytes: int64;
  out FirstByte, LastByte: int64): TByteRangeKind;
var
  Spec, FirstText, LastText: string;
  DashPos: integer;
  RangeFirst, RangeLast: int64;
begin
  Result := brkNone;
  FirstByte := 0;
  LastByte := FileBytes - 1;
  Spec := Trim(RangeHeader);
  if LowerCase(Copy(Spec, 1, 6)) <> 'bytes=' then exit;
  Spec := Trim(Copy(Spec, 7, MaxInt));
  if Pos(',', Spec) > 0 then exit;
  DashPos := Pos('-', Spec);
  if DashPos = 0 then exit;
  FirstText := Trim(Copy(Spec, 1, DashPos - 1));
  LastText := Trim(Copy(Spec, DashPos + 1, MaxInt));
  if FirstText = '' then
  begin
    // "-n": the last n bytes.
    if not IsDecimalDigits(LastText, 18) then exit;
    RangeLast := StrToInt64(LastText);
    if (RangeLast = 0) or (FileBytes = 0) then Exit(brkUnsatisfiable);
    if RangeLast > FileBytes then RangeLast := FileBytes;
    FirstByte := FileBytes - RangeLast;
    Exit(brkRange);
  end;
  if not IsDecimalDigits(FirstText, 18) then exit;
  RangeFirst := StrToInt64(FirstText);
  RangeLast := FileBytes - 1;
  if LastText <> '' then
  begin
    if not IsDecimalDigits(LastText, 18) then exit;
    RangeLast := StrToInt64(LastText);
    if RangeLast < RangeFirst then exit;
  end;
  if RangeFirst >= FileBytes then Exit(brkUnsatisfiable);
  if RangeLast >= FileBytes then RangeLast := FileBytes - 1;
  FirstByte := RangeFirst;
  LastByte := RangeLast;
  Result := brkRange;
end;

// A short plain-text reply for the static file routes.
procedure SendPlainText(AResponse: TFPHTTPConnectionResponse; Code: integer;
  const Text: string);
begin
  AResponse.Code := Code;
  AResponse.ContentType := 'text/plain; charset=utf-8';
  AResponse.Content := Text;
end;

procedure ServeStaticFile(const RootDir, UrlPath: string;
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse);
var
  FileName: string;
begin
  if ResolveStaticPath(RootDir, UrlPath, FileName) then ServeResolvedFile(FileName, ARequest, AResponse)
  else SendPlainText(AResponse, 403, 'Forbidden');
end;

procedure ServeResolvedFile(const FileName: string; ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; FileUse: TWebUIFileUse);
var
  FileStream: TFileStream;
  FileBytes, FirstByte, LastByte, BodyBytes: int64;
  RangeKind: TByteRangeKind;
begin
  if IsPartialFileName(FileName) or DirectoryExists(FileName) or
    not FileExists(FileName) then
  begin
    SendPlainText(AResponse, 404, 'Not found');
    exit;
  end;
  FileStream := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
  try
    FileBytes := FileStream.Size;
    RangeKind := ParseByteRange(ARequest.GetFieldByName('Range'), FileBytes,
      FirstByte, LastByte);
    AResponse.SetHeader(hhAcceptRanges, 'bytes');
    AResponse.CacheControl := 'no-cache';
    if RangeKind = brkUnsatisfiable then
    begin
      AResponse.SetHeader(hhContentRange, 'bytes */' + IntToStr(FileBytes));
      SendPlainText(AResponse, 416, 'Range not satisfiable');
      exit;
    end;
    BodyBytes := LastByte - FirstByte + 1;
    // fcl-web 3.2.2 keeps Content-Length in an Integer: a range beyond 2 GiB
    // gets its first 2 GiB less a byte, as a partial answer may (a video
    // element then asks for the rest); a whole file beyond it is refused.
    if (BodyBytes > High(longint)) and (RangeKind = brkRange) then
    begin
      BodyBytes := High(longint);
      LastByte := FirstByte + BodyBytes - 1;
    end;
    if BodyBytes > High(longint) then
    begin
      SendPlainText(AResponse, 500, 'This file is larger than 2 GiB, which' +
        ' this server cannot send in one reply. Request a byte range below' +
        ' 2 GiB, or open the file from the data folder on the server.');
      exit;
    end;
    AResponse.ContentType := ContentTypeForFile(FileName);
    if RangeKind = brkRange then
    begin
      AResponse.Code := 206;
      AResponse.SetHeader(hhContentRange, 'bytes ' + IntToStr(FirstByte) + '-' +
        IntToStr(LastByte) + '/' + IntToStr(FileBytes));
    end
    else
      AResponse.Code := 200;
    if ARequest.Method = 'HEAD' then
    begin
      // Headers only: the Content-Length a GET would send, an empty body.
      AResponse.ContentLength := longint(BodyBytes);
      exit;
    end;
    AResponse.FreeContentStream := true;
    if (RangeKind = brkRange) or Assigned(FileUse) then
      AResponse.ContentStream := TFileRangeStream.Create(FileStream, FirstByte,
        BodyBytes, FileUse)
    else
      AResponse.ContentStream := FileStream;
    FileStream := nil;  // the response owns it now
  finally
    FileStream.Free;
  end;
end;

function IsJSONNestingWithin(const Text: string; MaxDepth: integer): boolean;
begin
  Result := neuralvolume.IsJSONNestingWithin(Text, MaxDepth);
end;

function ParseWebUIBody(const Body: string; out RequestObject: TJSONObject;
  out ErrMsg: string): boolean;
begin
  RequestObject := nil;
  if not IsJSONNestingWithin(Body) then
  begin
    ErrMsg := Format('its arrays and objects nest deeper than %d levels',
      [csWebUIMaxJSONDepth]);
    Exit(false);
  end;
  Result := ParseJSONObjectBody(Body, RequestObject, ErrMsg);
end;

function IsStringInList(const Value: string; const List: array of string): boolean;
var
  ItemPos: integer;
begin
  for ItemPos := 0 to High(List) do
    if Value = List[ItemPos] then Exit(true);
  Result := false;
end;

function StringArrayJSON(const Items: array of string): TJSONArray;
var
  ItemPos: integer;
begin
  Result := TJSONArray.Create();
  for ItemPos := 0 to High(Items) do Result.Add(Items[ItemPos]);
end;

function TWebUIPlainNumber.GetAsString: TJSONStringType;
var
  PointSettings: TFormatSettings;
begin
  PointSettings := DefaultFormatSettings;
  PointSettings.DecimalSeparator := '.';
  Result := FloatToStrF(AsFloat, ffGeneral, 15, 0, PointSettings);
end;

function RoundedNumberJSON(Value: double; Decimals: integer): TJSONFloatNumber;
begin
  Result := TWebUIPlainNumber.Create(RoundTo(Value, -Decimals));
end;

function FirstUnknownField(Obj: TJSONObject; const Known: array of string;
  const IgnoredField: string): string;
var
  FieldPos: integer;
begin
  for FieldPos := 0 to Obj.Count - 1 do
  begin
    Result := Obj.Names[FieldPos];
    if (Result <> IgnoredField) and not IsStringInList(Result, Known) then exit;
  end;
  Result := '';
end;

function ParseRequestObject(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; out RequestObject: TJSONObject): boolean;
var
  ErrMsg: string;
begin
  if Trim(ARequest.Content) = '' then
  begin
    RequestObject := TJSONObject.Create();
    Exit(true);
  end;
  Result := ParseWebUIBody(ARequest.Content, RequestObject, ErrMsg);
  if not Result then
    SendError(AResponse, 400, 'The request body is not usable (' + ErrMsg +
      '). Send a JSON object.');
end;

procedure SendJSONWithTime(AResponse: TFPHTTPConnectionResponse; Code: integer;
  const Name: string; Value: TJSONData);
var
  Root: TJSONObject;
begin
  Root := TJSONObject.Create(['now_ms', WebUIUnixMs()]);
  Root.Add(Name, Value);
  SendJSON(AResponse, Code, Root);
end;

procedure SendMethodNotAllowed(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const AllowedMethods: string);
begin
  AResponse.SetHeader(hhAllow, AllowedMethods);
  SendError(AResponse, 405, ARequest.Method + ' is not possible at ' +
    RequestPath(ARequest) + '. This address accepts ' + AllowedMethods + '.');
end;

// A /proc value in kB converted to a JSON byte count; null when unknown.
function KilobytesToBytesJSON(Kilobytes: int64): TJSONData;
begin
  if Kilobytes < 0 then Result := TJSONNull.Create()
  else Result := TJSONInt64Number.Create(Kilobytes * 1024);
end;

// "host:port" of an "http://host:port" Origin; false for any other form.
function OriginHostPort(const Origin: string; out HostPort: string): boolean;
const
  csHttpScheme = 'http://';
begin
  HostPort := '';
  Result := LowerCase(Copy(Origin, 1, Length(csHttpScheme))) = csHttpScheme;
  if not Result then exit;
  HostPort := Copy(Origin, Length(csHttpScheme) + 1, MaxInt);
  Result := (HostPort <> '') and (Pos('/', HostPort) = 0);
end;

{ TWebUIHTTPHandler }

constructor TWebUIHTTPHandler.Create(const AOptions: TWebUIOptions;
  AJobSystem: TWebUIJobSystem);
begin
  inherited Create;
  Options := AOptions;
  EngineSettings := TWebUIEngineSettings.Create(AOptions);
  JobSystem := AJobSystem;
  AcceptGiveUpMs := csWebUIAcceptGiveUpMs;
  FStartedMs := WebUIUnixMs();
  OutputsDir := IncludeTrailingPathDelimiter(Options.DataDir) +
    csWebUIOutputsFolder;
  FAcceptedHosts := TStringList.Create;
  FAcceptedHosts.Add(HostPortText('127.0.0.1', Options.Port));
  FAcceptedHosts.Add(HostPortText('localhost', Options.Port));
  FAcceptedHosts.Add(HostPortText('::1', Options.Port));
  if FAcceptedHosts.IndexOf(LowerCase(HostPortText(Options.Host,
    Options.Port))) < 0 then
    FAcceptedHosts.Add(LowerCase(HostPortText(Options.Host, Options.Port)));
  FFeatures := TFPList.Create;
  AddRoute('GET', '/', @HandleClientFile);
  AddRoute('HEAD', '/', @HandleClientFile);
  AddRoute('GET', '/files/', @HandleOutputFile);
  AddRoute('HEAD', '/files/', @HandleOutputFile);
  AddRoute('', '/api/', @HandleUnknownAPI);
  AddRoute('GET', '/api/system', @HandleSystem);
  AddRoute('GET', '/api/settings', @HandleSettingsGet);
  AddRoute('POST', '/api/settings', @HandleSettingsPost);
  AddRoute('GET', '/api/jobs', @HandleJobList);
  AddRoute('GET', '/api/jobs/', @HandleJobGet);
  AddRoute('POST', '/api/jobs/', @HandleJobPost);
end;

destructor TWebUIHTTPHandler.Destroy;
var
  FeaturePos: integer;
begin
  for FeaturePos := FFeatures.Count - 1 downto 0 do
    TWebUIFeature(FFeatures[FeaturePos]).Free;
  FFeatures.Free;
  FAcceptedHosts.Free;
  EngineSettings.Free;
  inherited Destroy;
end;

procedure TWebUIHTTPHandler.AddRoute(const Method, PathPrefix: string;
  Handler: TWebUIRouteHandler);
begin
  AddRoute(Method, PathPrefix, Handler, WebUIJSONBodyRule());
end;

procedure TWebUIHTTPHandler.AddRoute(const Method, PathPrefix: string;
  Handler: TWebUIRouteHandler; const BodyRule: TWebUIBodyRule);
var
  RoutePos: integer;
begin
  RoutePos := Length(FRoutes);
  SetLength(FRoutes, RoutePos + 1);
  FRoutes[RoutePos].Method := Method;
  FRoutes[RoutePos].PathPrefix := PathPrefix;
  FRoutes[RoutePos].Handler := Handler;
  FRoutes[RoutePos].BodyRule := BodyRule;
end;

procedure TWebUIHTTPHandler.AddFeature(Feature: TWebUIFeature);
begin
  FFeatures.Add(Feature);
  Feature.Handler := Self;
  Feature.RegisterRoutes();
end;

function TWebUIHTTPHandler.FindRoute(const Method, Path: string;
  out PathRest: string; out AnyMethodRoute: integer): integer;
var
  RoutePos, BestLength, AnyBestLength: integer;
  Prefix: string;
begin
  Result := -1;
  AnyMethodRoute := -1;
  BestLength := -1;
  AnyBestLength := -1;
  PathRest := '';
  for RoutePos := 0 to High(FRoutes) do
  begin
    Prefix := FRoutes[RoutePos].PathPrefix;
    if (Prefix <> '') and (Prefix[Length(Prefix)] = '/') then
    begin
      if Copy(Path, 1, Length(Prefix)) <> Prefix then continue;
    end
    else if Path <> Prefix then continue;
    if Length(Prefix) > AnyBestLength then
    begin
      AnyMethodRoute := RoutePos;
      AnyBestLength := Length(Prefix);
    end;
    if (FRoutes[RoutePos].Method <> '') and (FRoutes[RoutePos].Method <> Method) then
      continue;
    if Length(Prefix) > BestLength then
    begin
      Result := RoutePos;
      BestLength := Length(Prefix);
      PathRest := Copy(Path, Length(Prefix) + 1, MaxInt);
    end;
  end;
  // A longer path match under another method: that address, wrong method.
  if AnyBestLength > BestLength then Result := -1;
end;

function TWebUIHTTPHandler.AllowedMethods(const PathPrefix: string): string;
var
  RoutePos: integer;
begin
  Result := '';
  for RoutePos := 0 to High(FRoutes) do
    if (FRoutes[RoutePos].PathPrefix = PathPrefix) and
      (FRoutes[RoutePos].Method <> '') then
    begin
      if Result <> '' then Result := Result + ', ';
      Result := Result + FRoutes[RoutePos].Method;
    end;
end;

function TWebUIHTTPHandler.RouteRequest(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse): boolean;
var
  RoutePos, AnyMethodRoute: integer;
  PathRest: string;
begin
  RoutePos := FindRoute(ARequest.Method, RequestPath(ARequest), PathRest,
    AnyMethodRoute);
  if RoutePos >= 0 then
  begin
    FRoutes[RoutePos].Handler(ARequest, AResponse, PathRest);
    Exit(true);
  end;
  Result := AnyMethodRoute >= 0;
  if Result then
    SendMethodNotAllowed(ARequest, AResponse,
      AllowedMethods(FRoutes[AnyMethodRoute].PathPrefix));
end;

function TWebUIHTTPHandler.ListensOnAllNetworks(): boolean;
begin
  Result := Options.Host = csWebUIAllNetworksHost;
end;

function TWebUIHTTPHandler.IsAcceptedHost(const HostPort: string): boolean;
var
  FullHostPort: string;
begin
  FullHostPort := WithDefaultPort(HostPort);
  Result := (FAcceptedHosts.IndexOf(LowerCase(FullHostPort)) >= 0) or
    (ListensOnAllNetworks() and IsIPv4HostPort(FullHostPort, Options.Port));
end;

function TWebUIHTTPHandler.IsAcceptedOriginHost(const OriginHostPort,
  RequestHost: string): boolean;
begin
  // Any IPv4 address would let another computer's page change things here.
  if ListensOnAllNetworks() then
    Result := SameText(WithDefaultPort(OriginHostPort),
      WithDefaultPort(RequestHost))
  else
    Result := IsAcceptedHost(OriginHostPort);
end;

function TWebUIHTTPHandler.HostRefusalText(const RequestHost: string): string;
var
  PortText: string;
begin
  PortText := IntToStr(Options.Port);
  if ListensOnAllNetworks() then
    Result := 'This program answers only requests addressed to an IPv4' +
      ' address of this computer, 127.0.0.1 or localhost, with port ' +
      PortText + '; this one was addressed to "' + RequestHost +
      '". Open http://127.0.0.1:' + PortText + '/ on this computer, or use' +
      ' its IPv4 address on another one.'
  else
    Result := 'This program answers only requests addressed to ' +
      StringReplace(FAcceptedHosts.CommaText, ',', ', ', [rfReplaceAll]) +
      '; this one was addressed to "' + RequestHost +
      '". Open http://127.0.0.1:' + PortText + '/ instead.';
end;

function TWebUIHTTPHandler.OriginRefusalText(const Origin,
  RequestHost: string): string;
var
  PageHost: string;
begin
  if ListensOnAllNetworks() then PageHost := Trim(RequestHost)
  else PageHost := '127.0.0.1:' + IntToStr(Options.Port);
  Result := 'This request came from the page "' + Origin + '", which is not' +
    ' this program''s page. Only the page at http://' + PageHost +
    '/ may change things here.';
end;

function TWebUIHTTPHandler.BodyRuleFor(
  ARequest: TFPHTTPConnectionRequest): TWebUIBodyRule;
var
  RoutePos, AnyMethodRoute: integer;
  PathRest: string;
begin
  RoutePos := FindRoute(ARequest.Method, RequestPath(ARequest), PathRest,
    AnyMethodRoute);
  if RoutePos >= 0 then Result := FRoutes[RoutePos].BodyRule
  else Result := WebUIJSONBodyRule();
end;

function TWebUIHTTPHandler.RequestRefusal(ARequest: TFPHTTPConnectionRequest;
  const Rule: TWebUIBodyRule; out Code: integer;
  out Text, ErrorCode: string): boolean;
var
  Origin, OriginHost, ContentType, LengthText: string;
  DeclaredBytes: int64;
  PrefixPos: integer;
  IsTypeAccepted: boolean;

  function Refuse(ACode: integer; const AText, AErrorCode: string): boolean;
  begin
    Code := ACode;
    Text := AText;
    ErrorCode := AErrorCode;
    Result := true;
  end;

begin
  Result := false;
  Code := 0;
  Text := '';
  ErrorCode := '';
  OriginHost := '';
  if not IsAcceptedHost(ARequest.Host) then
    Exit(Refuse(403, HostRefusalText(ARequest.Host), ''));
  if Rule.OffText <> '' then
    Exit(Refuse(Rule.OffStatus, Rule.OffText, Rule.OffCode));
  // fcl-web reads Content-Length with StrToIntDef ("$10", "+5", 32 bits):
  // only plain digits pass, and the larger of both readings is checked.
  LengthText := Trim(ARequest.GetFieldByName('Content-Length'));
  DeclaredBytes := RequestBodyBytes(ARequest);
  if (LengthText <> '') and (DeclaredBytes < 0) then
    Exit(Refuse(400, 'The request stated its length in a form this program' +
      ' does not read. Send it again from this program''s page.',
      'invalid_content_length'));
  if (ARequest.ContentLength > 0) and (ARequest.ContentLength > DeclaredBytes) then
    DeclaredBytes := ARequest.ContentLength;
  if DeclaredBytes > Rule.MaxBodyBytes then
    Exit(Refuse(413, Rule.TooLargeText, 'request_too_large'));
  if Rule.IsBinary and ((DeclaredBytes < 0) or
    (ARequest.GetFieldByName('Transfer-Encoding') <> '')) then
    Exit(Refuse(411, 'The request did not state its length. Send the file' +
      ' as one body with a Content-Length header.', 'length_required'));
  if (ARequest.Method <> 'GET') and (ARequest.Method <> 'HEAD') then
  begin
    Origin := ARequest.GetFieldByName('Origin');
    if (Origin <> '') and not (OriginHostPort(Origin, OriginHost) and
      IsAcceptedOriginHost(OriginHost, ARequest.Host)) then
      Exit(Refuse(403, OriginRefusalText(Origin, ARequest.Host), ''));
    ContentType := LowerCase(Trim(ARequest.ContentType));
    IsTypeAccepted := false;
    for PrefixPos := 0 to High(Rule.ContentTypePrefixes) do
      if Copy(ContentType, 1, Length(Rule.ContentTypePrefixes[PrefixPos])) =
        Rule.ContentTypePrefixes[PrefixPos] then IsTypeAccepted := true;
    if (DeclaredBytes > 0) and not IsTypeAccepted then
    begin
      if Rule.WrongTypeText <> '' then
        Exit(Refuse(415, Rule.WrongTypeText, ''));
      Exit(Refuse(415, 'The request body must be sent as ' +
        Rule.ContentTypeText + '; this one was "' + ARequest.ContentType +
        '". Send it with Content-Type: ' + Rule.ContentTypePrefixes[0] + '.',
        ''));
    end;
  end;
end;

function TWebUIHTTPHandler.CheckRequestAllowed(
  ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse): boolean;
var
  Rule: TWebUIBodyRule;
  RefusalCode: integer;
  RefusalText, ErrorCode: string;
begin
  Rule := BodyRuleFor(ARequest);
  Result := not RequestRefusal(ARequest, Rule, RefusalCode, RefusalText,
    ErrorCode);
  if not Result then
  begin
    SendError(AResponse, RefusalCode, RefusalText, ErrorCode);
    exit;
  end;
  if not (ARequest is TWebUIConnectionRequest) then exit;
  Result := false;
  if TWebUIConnectionRequest(ARequest).IsSlotRefused then
    SendError(AResponse, 429, Rule.BusyText, 'busy')
  else if TWebUIConnectionRequest(ARequest).BodyArrival = baEndedEarly then
    SendError(AResponse, 400, Rule.IncompleteText, 'body_incomplete')
  else if TWebUIConnectionRequest(ARequest).BodyArrival = baTooSlow then
    SendError(AResponse, 408, Rule.TooSlowText, 'request_timeout')
  else
    Result := true;
end;

procedure TWebUIHTTPHandler.HandleRequest(Sender: TObject;
  var ARequest: TFPHTTPConnectionRequest;
  var AResponse: TFPHTTPConnectionResponse);
var
  HeaderPos: integer;
begin
  for HeaderPos := 0 to High(csWebUISecurityHeaders) do
    AResponse.SetCustomHeader(csWebUISecurityHeaders[HeaderPos, 0],
      csWebUISecurityHeaders[HeaderPos, 1]);
  try
    if not CheckRequestAllowed(ARequest, AResponse) then exit;
    if not RouteRequest(ARequest, AResponse) then
      SendError(AResponse, 404, 'No such address: ' + ARequest.Method + ' ' +
        RequestPath(ARequest) + '.');
  except
    // Nothing may escape into the connection thread.
    on E: EWebUIJobsStopping do
      SendError(AResponse, 503, E.Message);
    on E: Exception do
    begin
      WriteLn(Format('Error: %s %s failed: %s: %s', [ARequest.Method,
        RequestPath(ARequest), E.ClassName, E.Message]));
      SendError(AResponse, 500, csWebUIInternalErrorText);
    end;
  end;
end;

procedure TWebUIHTTPHandler.AcceptIdle(Sender: TObject);
begin
  FAcceptFailingSinceTicks := 0;
  // fcl-web's own handler ends the loop at every error and cannot be overridden.
  if Sender is TSocketServer then
    TSocketServer(Sender).OnAcceptError := @AcceptError;
  if not FHasAnnouncedListening then
  begin
    FHasAnnouncedListening := true;
    if ListeningText <> '' then
    begin
      WriteLn(ListeningText);
      Flush(Output);
    end;
  end;
  if StopRequested() and (Sender is TSocketServer) then
    TSocketServer(Sender).StopAccepting(false);
end;

procedure TWebUIHTTPHandler.AcceptError(Sender: TObject; ASocket: longint;
  E: Exception; var ErrorAction: TAcceptErrorAction);
var
  ErrorCode: integer;
begin
  ErrorCode := SocketError;   // first: a later socket call replaces it
  ErrorAction := ActionAfterAcceptError(ErrorCode);
  if ErrorAction = aeaRaise then E.Message := SysErrorMessage(ErrorCode);
end;

// Ends once connections close or other programs free what they hold.
function IsAcceptShortage(ErrorCode: integer): boolean;
begin
  Result := (ErrorCode = EsockEMFILE) or (ErrorCode = EsockENOBUFS)
    {$IFDEF UNIX}or (ErrorCode = ESysENFILE) or (ErrorCode = ESysENOMEM){$ENDIF};
end;

function TWebUIHTTPHandler.ActionAfterAcceptError(
  ErrorCode: integer): TAcceptErrorAction;
const
  csRetryPauseMs = 100;
  csWarningIntervalMs = 60 * 1000;
var
  NowTicks: QWord;
  Advice: string;
begin
  if StopRequested() then Exit(aeaStop);
  NowTicks := GetTickCount64();
  if IsAcceptShortage(ErrorCode) then FAcceptFailingSinceTicks := 0
  else if FAcceptFailingSinceTicks = 0 then FAcceptFailingSinceTicks := NowTicks
  else if NowTicks - FAcceptFailingSinceTicks >= QWord(AcceptGiveUpMs) then
    Exit(aeaRaise);
  if (FAcceptWarningTicks = 0) or
    (NowTicks - FAcceptWarningTicks >= csWarningIntervalMs) then
  begin
    FAcceptWarningTicks := NowTicks;
    Advice := '';
    if IsAcceptShortage(ErrorCode) then
      Advice := ' Close browser tabs that you do not need, or raise the limit' +
        ' of open files.';
    WriteLn(StdErr, Format('Warning: a new connection could not be accepted' +
      ' (%s). The program keeps trying.%s', [SysErrorMessage(ErrorCode), Advice]));
    Flush(StdErr);
  end;
  // The waiting connection makes the next attempt start at once.
  Sleep(csRetryPauseMs);
  Result := aeaIgnore;
end;

procedure TWebUIHTTPHandler.RequestStop();
begin
  InterLockedExchange(FStopRequested, 1);
end;

function TWebUIHTTPHandler.StopRequested(): boolean;
begin
  Result := InterLockedExchangeAdd(FStopRequested, 0) <> 0;
end;

function TWebUIHTTPHandler.SystemJSON(): TJSONObject;
var
  FeaturePos: integer;
begin
  Result := TJSONObject.Create([
    'program', csWebUIProgramName,
    'version', csWebUIVersion,
    'host', Options.Host,
    'port', Options.Port,
    'checkpoint_dir', ExcludeTrailingPathDelimiter(HubGetCacheDir),
    'data_dir', Options.DataDir,
    'outputs_dir', OutputsDir,
    'cpu_threads', NeuralDefaultThreadCount,
    'debug_endpoints', Options.DebugEndpoints,
    'started_ms', FStartedMs,
    'now_ms', WebUIUnixMs()]);
  Result.Add('process_rss_bytes', KilobytesToBytesJSON(ProcessStatusKB('VmRSS')));
  Result.Add('total_ram_bytes',
    KilobytesToBytesJSON(ReadProcFieldKB('/proc/meminfo', 'MemTotal')));
  Result.Add('precision',
    ChatWeightModeName(EngineSettings.Values().WeightMode));
  Result.Add('graphics_card_state', EngineSettings.GraphicsCardState());
  Result.Add('loaded_checkpoint', JobSystem.CheckpointSlot.SnapshotJSON());
  for FeaturePos := 0 to FFeatures.Count - 1 do
    TWebUIFeature(FFeatures[FeaturePos]).AddSystemFields(Result);
end;

procedure TWebUIHTTPHandler.HandleSystem(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
begin
  SendJSON(AResponse, 200, SystemJSON());
end;

function TWebUIHTTPHandler.SettingsReplyJSON(): TJSONObject;
var
  Shown: TWebUIEngineSettingValues;
  CheckpointId: string;
  IsReloadPending: boolean;
begin
  Result := EngineSettings.SettingsJSON(Shown);
  Result.Add('now_ms', WebUIUnixMs());
  IsReloadPending := JobSystem.CheckpointSlot.IsBuiltWithOther(Shown,
    CheckpointId);
  Result.Add('reload_pending', IsReloadPending);
  if CheckpointId = '' then Result.Add('loaded_checkpoint', TJSONNull.Create())
  else Result.Add('loaded_checkpoint', CheckpointId);
end;

procedure TWebUIHTTPHandler.HandleSettingsGet(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
begin
  SendJSON(AResponse, 200, SettingsReplyJSON());
end;

procedure TWebUIHTTPHandler.HandleSettingsPost(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject: TJSONObject;
  ErrorCode, ErrorText: string;
  IsAccepted: boolean;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    try
      IsAccepted := EngineSettings.Change(RequestObject, ErrorCode, ErrorText);
    except
      on E: EWebUISettingsSaveError do
      begin
        SendError(AResponse, 500, E.Message, 'settings_not_saved');
        exit;
      end;
    end;
  finally
    RequestObject.Free;
  end;
  if IsAccepted then SendJSON(AResponse, 200, SettingsReplyJSON())
  else SendError(AResponse, 400, ErrorText, ErrorCode);
end;

procedure TWebUIHTTPHandler.HandleJobList(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
begin
  SendJSONWithTime(AResponse, 200, 'jobs', JobSystem.Jobs.SnapshotAllJSON());
end;

// The 404 for a job id that is unknown or already pruned.
procedure SendNoSuchJob(AResponse: TFPHTTPConnectionResponse;
  const IdText: string);
begin
  SendError(AResponse, 404, 'The program does not know the task ' + IdText +
    ' (it may have restarted). Reload the page to see what is running.');
end;

// "<id>" of /api/jobs/<id> (decimal digits only); false after a 404.
function ParseJobId(const IdText: string; AResponse: TFPHTTPConnectionResponse;
  out JobId: integer): boolean;
begin
  JobId := 0;
  Result := IsDecimalDigits(IdText, 9);
  if Result then
  begin
    JobId := StrToInt(IdText);
    Result := JobId > 0;
  end;
  if not Result then SendNoSuchJob(AResponse, '"' + IdText + '"');
end;

procedure TWebUIHTTPHandler.HandleJobGet(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  JobId: integer;
  Snapshot: TJSONObject;
begin
  if (Pos('/', PathRest) > 0) and
    (Copy(PathRest, Pos('/', PathRest) + 1, MaxInt) = 'cancel') then
  begin
    SendMethodNotAllowed(ARequest, AResponse, 'POST');
    exit;
  end;
  if not ParseJobId(PathRest, AResponse, JobId) then exit;
  Snapshot := JobSystem.Jobs.SnapshotJSON(JobId);
  if Snapshot = nil then
  begin
    SendNoSuchJob(AResponse, IntToStr(JobId));
    exit;
  end;
  SendJSONWithTime(AResponse, 200, 'job', Snapshot);
end;

procedure TWebUIHTTPHandler.HandleJobPost(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  JobId, SlashPos: integer;
  WasActive: boolean;
  Snapshot: TJSONObject;
begin
  SlashPos := Pos('/', PathRest);
  if (SlashPos = 0) and IsDecimalDigits(PathRest, 9) then
  begin
    SendMethodNotAllowed(ARequest, AResponse, 'GET');
    exit;
  end;
  if (SlashPos = 0) or (Copy(PathRest, SlashPos + 1, MaxInt) <> 'cancel') then
  begin
    HandleUnknownAPI(ARequest, AResponse, PathRest);
    exit;
  end;
  if not ParseJobId(Copy(PathRest, 1, SlashPos - 1), AResponse, JobId) then exit;
  if not JobSystem.Jobs.RequestCancel(JobId, WasActive) then
  begin
    SendNoSuchJob(AResponse, IntToStr(JobId));
    exit;
  end;
  if not WasActive then
  begin
    SendError(AResponse, 409, 'This has already finished. Nothing was' +
      ' stopped.');
    exit;
  end;
  // The lane may finish and prune the job in between.
  Snapshot := JobSystem.Jobs.SnapshotJSON(JobId);
  if Snapshot = nil then
  begin
    SendNoSuchJob(AResponse, IntToStr(JobId));
    exit;
  end;
  SendJSONWithTime(AResponse, 200, 'job', Snapshot);
end;

procedure TWebUIHTTPHandler.HandleUnknownAPI(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
begin
  SendError(AResponse, 404, 'No such address: ' + ARequest.Method + ' ' +
    RequestPath(ARequest) + '.');
end;

procedure TWebUIHTTPHandler.HandleClientFile(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
begin
  ServeStaticFile(Options.ClientDir, PathRest, ARequest, AResponse);
end;

procedure TWebUIHTTPHandler.HandleOutputFile(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  FileName: string;
begin
  if not ResolveStaticPath(OutputsDir, PathRest, FileName) then SendPlainText(AResponse, 403, 'Forbidden')
  else if Assigned(OutputFileHandler) and SameFileName(ExtractFilePath(FileName), HandledOutputDir) then
    OutputFileHandler(ARequest, AResponse, FileName)
  else ServeResolvedFile(FileName, ARequest, AResponse);
end;

end.
