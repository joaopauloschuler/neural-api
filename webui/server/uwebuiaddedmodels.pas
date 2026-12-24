unit uwebuiaddedmodels;

(*
uwebuiaddedmodels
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

// uwebuiaddedmodels -- chat models the user adds from Hugging Face by naming
// the repository: POST /api/hub/inspect reads the repository on the hub,
// POST /api/added-models adds it to the model list, POST and DELETE
// /api/added-models/<id> rename and remove it. The list and the file
// <data>/added-models.json belong to TWebUICheckpointCatalogue.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, SyncObjs, fpjson, fphttpserver, fphttpclient, uwebuihttp,
  uwebuicheckpoints;

const
  // The Hugging Face licence tags of permissive licences. Only decides
  // whether the page must ask the user to accept the licence before adding;
  // never sets "licence_kind", which stays null for the models the user adds.
  csWebUIOpenLicenceTags: array[0..5] of string = ('apache-2.0', 'mit',
    'bsd-2-clause', 'bsd-3-clause', 'cc0-1.0', 'unlicense');
  // Hub checks (inspect or add) running at a time, all pages together.
  csWebUIMaxHubChecks = 2;
  // Hugging Face's limit for the owner and the name of a repository.
  csWebUIMaxHubNameLength = 96;
  // TWebUIHubReader.Read's status when the reply passed its byte cap.
  csWebUIHubReplyTooLarge = -2;

type
  // The kind of repository an address names.
  TWebUIHubRepoKind = (whkModel, whkDataset);

  // What ParseHubAddress read: the repository, its revision ("main" when none
  // was given) and, from a dataset viewer address, the config ('' when none).
  TWebUIHubAddress = record
    RepoId, Revision, Config: string;
  end;

  // Why a GET got no HTTP answer.
  TWebUIHubFailure = (
    hfUnreachable,  // no connection, the secure connection failed, cut off
    hfProtocol,     // too many redirects, one to another scheme, a bad reply
    hfNoTLS);       // the OpenSSL library is missing or unusable

  // One GET of the hub into memory, at most MaxBytes.
  TWebUIHubReader = class(TObject)
  private
    FClient: TFPHTTPClient;
    FMaxBytes: int64;
    FIsTooLarge: boolean;
    FResponseHeaders: TStringList;
    // The host and endpoint FClient was made for, while IsConnectionKept.
    FClientKey: string;
    // FClient's AllowRedirect as HubCreateClient made it.
    FIsRedirectAllowedFirst: boolean;
    procedure DataReceived(Sender: TObject; const ContentLength,
      CurrentPos: int64);
  public
    // After a HubStatusConnection: why, and the exception's words.
    Failure: TWebUIHubFailure;
    FailureText: string;
    // Set before Read: a redirect is not followed and answers its 3xx status.
    IsRedirectRefused: boolean;
    // Set before Read: one client and its connection (HTTP keep-alive) serve
    // every Read to the same host; another host, a failure or a cut reply
    // makes a new one. The redirect rule above holds for the kept client.
    IsConnectionKept: boolean;
    destructor Destroy; override;
    // The HTTP status; HubStatusConnection without an answer, or
    // csWebUIHubReplyTooLarge. Endpoint decides whether HF_TOKEN is sent ('': never).
    function Read(const Endpoint, URL: string; MaxBytes: int64;
      out Body: string): integer;
    // A header of the last Read's answer ('' when absent), its name in any case.
    function ResponseHeader(const Name: string): string;
  end;

  // A file of a repository on the hub.
  TWebUIHubFile = record
    Name: string;
    SizeBytes: int64;             // -1 when the hub gave none
  end;
  TWebUIHubFileArray = array of TWebUIHubFile;

  // What POST /api/hub/inspect found in a repository.
  TWebUIHubInspection = record
    RepoId: string;               // as the hub writes it
    Revision: string;
    ModelType: string;
    LicenceTag: string;           // lower case; '' when none is stated
    IsGated: boolean;
    Files: TWebUIHubFileArray;    // what a download fetches
    // csWebUIChatOptionalFiles: those the repository has, and the others.
    OptionalFiles, AbsentFiles: TStringArray;
    SizeBytes: int64;             // of Files whose size is known
  end;

  // The routes of the models the user adds.
  TWebUIAddedModelsFeature = class(TWebUIFeature)
  private
    FCheckpoints: TWebUICheckpointFeature;
    FHubEndpoint: string;         // '' = huggingface.co
    FLock: TCriticalSection;
    FRunningChecks: integer;      // guarded by FLock
    // False when csWebUIMaxHubChecks are running; else counts one more.
    function BeginHubCheck(): boolean;
    procedure EndHubCheck();
    // Reads ModelText's repository on the hub; false with Status, ErrorCode
    // and ErrorText. Waits for the hub (seconds), so never under a lock.
    function InspectModel(const ModelText: string;
      out Inspection: TWebUIHubInspection; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
    // BeginHubCheck, InspectModel, EndHubCheck; false after sending the error.
    function InspectOrSendError(const ModelText: string;
      AResponse: TFPHTTPConnectionResponse;
      out Inspection: TWebUIHubInspection): boolean;
    // The entry of an id in the path; nil after sending 404 or 409.
    function FindAddedEntryOr409(const Id, Verb: string;
      AResponse: TFPHTTPConnectionResponse): TWebUICheckpointEntry;
    procedure HandleInspect(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleAdd(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    // POST /api/added-models/<id>: the rename, or <id>/refresh.
    procedure HandleChange(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleRefresh(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const Id: string);
    procedure HandleRename(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleRemove(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    // AHubEndpoint '' = huggingface.co; else a test server (--test-hub-endpoint).
    constructor Create(ACheckpoints: TWebUICheckpointFeature;
      const AHubEndpoint: string);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
  end;

// Reads "owner/name" or a huggingface.co address of a model (with /tree/<rev>
// or /blob/<rev>/... for a revision; else "main"); false with ErrorText.
function ParseHubModelName(const Text: string; out RepoId, Revision,
  ErrorText: string): boolean;
// ParseHubModelName for Kind; a dataset address is huggingface.co/datasets/...
// and may end in /viewer/<config>[/<split>] (the split is not kept).
function ParseHubAddress(const Text: string; Kind: TWebUIHubRepoKind;
  out Address: TWebUIHubAddress; out ErrorText: string): boolean;
// Hugging Face's rule for an owner or a name of a repository.
function IsHubNamePart(const Part: string): boolean;
// Text from the hub for a sentence: at most 64 characters, control characters as "?".
function QuotedHubText(const Text: string): string;
// The licence tag of a model or dataset information Root: cardData.license,
// else the first "license:" tag; lower case, "other" when odd; '' when none.
function HubLicenceTag(Root: TJSONObject): string;
// The licence sentence of an added entry or a looked-up dataset.
function AddedLicenceText(const LicenceTag: string): string;
// The 502 sentence of a GET that got HubStatus (not 200, not too large) for
// the What of Shown at Endpoint; Code hub_unreachable or hub_error.
function HubAnswerRefusalText(Reader: TWebUIHubReader; HubStatus: integer;
  const Endpoint, What, Shown: string; out Code: string): string;
// True for a tag of csWebUIOpenLicenceTags, letter case aside.
function IsOpenLicenceTag(const Tag: string): boolean;
// The display name the page offers for RepoId at Revision: the name part with
// "-" and "_" as spaces, " (<rev>)" when not main, cut to
// csWebUIMaxAddedNameLength characters.
function SuggestedModelName(const RepoId, Revision: string): string;
// The "checkpoint" of the POST /api/hub/inspect reply; Listed may be nil.
function HubInspectionJSON(const Inspection: TWebUIHubInspection;
  Listed: TWebUICheckpointEntry): TJSONObject;

implementation

uses
  Math, StrUtils, uriparser, neuralhfhub, neuralpretrained, neuralchathttp,
  uwebuijobs, uwebuioutputs;

const
  // Waits for the hub; a check makes at most three requests.
  csHubConnectTimeoutMs = 10000;
  csHubIOTimeoutMs = 15000;
  // Byte caps of the replies read into memory.
  csHubMaxInfoBytes = 16 * 1024 * 1024;
  csHubMaxFileBytes = 4 * 1024 * 1024;
  // Siblings in the model information, and shards in an index, read at most.
  csHubMaxSiblings = 50000;
  csHubMaxShards = 4096;
  // A sibling size above this (1 TiB) is taken as not given.
  csHubMaxSiblingBytes = int64(1) shl 40;
  // Hub text (model_type, pipeline_tag) quoted in a sentence, in characters.
  csHubMaxQuotedLength = 64;
  csMaxModelTextLength = 512;
  // The pipeline tags of a model that may chat ('' = none given).
  csChatPipelineTags: array[0..3] of string = ('text-generation',
    'text2text-generation', 'conversational', 'image-text-to-text');
  // POST /api/added-models/<id> + this reads its file list again.
  csRefreshPathSuffix = '/refresh';
  csAddFields: array[0..3] of string = ('model', 'name', 'licence_accepted',
    'download');
  csHubPrefixes: array[0..5] of string = ('https://huggingface.co/',
    'http://huggingface.co/', 'https://www.huggingface.co/', 'huggingface.co/',
    'https://hf.co/', 'hf.co/');

procedure TWebUIHubReader.DataReceived(Sender: TObject; const ContentLength,
  CurrentPos: int64);
begin
  if (CurrentPos > FMaxBytes) or (ContentLength > FMaxBytes) then
  begin
    FIsTooLarge := true;
    FClient.Terminate;
  end;
end;

function TWebUIHubReader.Read(const Endpoint, URL: string; MaxBytes: int64;
  out Body: string): integer;
var
  Stream: TStringStream;
  Key: string;
  IsDropped, IsReused: boolean;
  Attempt: integer;
begin
  Body := '';
  FMaxBytes := MaxBytes;
  if FResponseHeaders = nil then FResponseHeaders := TStringList.Create;
  // fphttpclient's kept socket does not check the host: one client per host.
  Key := Endpoint + ' ' + LowerCase(ParseURI(URL, false).Host);
  if (FClient <> nil) and not (IsConnectionKept and (Key = FClientKey)) then
    FreeAndNil(FClient);
  Result := HubStatusConnection;
  // A kept connection the server has closed fails at once: asked again on a
  // new one (once, not a retry of the caller's).
  for Attempt := 1 to 2 do
  begin
    FIsTooLarge := false;
    FResponseHeaders.Clear;
    IsReused := FClient <> nil;
    if FClient = nil then
    begin
      FClient := HubCreateClient('', Endpoint);
      FClientKey := Key;
      FIsRedirectAllowedFirst := FClient.AllowRedirect;
      FClient.ConnectTimeout := csHubConnectTimeoutMs;
      FClient.IOTimeout := csHubIOTimeoutMs;
      FClient.OnDataReceived := @DataReceived;
      FClient.KeepConnection := IsConnectionKept;
    end;
    // Set at every Read, so a kept client follows the current rule.
    FClient.AllowRedirect := FIsRedirectAllowedFirst and not IsRedirectRefused;
    IsDropped := true;
    Stream := TStringStream.Create('');
    try
      try
        FClient.HTTPMethod('GET', URL, Stream, []);
        Result := FClient.ResponseStatusCode;
        FResponseHeaders.Assign(FClient.ResponseHeaders);
        IsDropped := false;
      except
        on E: Exception do
        begin
          Result := HubStatusConnection;
          FailureText := E.Message;
          if OpenSSLLoadError(E.Message) <> '' then Failure := hfNoTLS
          else if E is EHTTPClient then Failure := hfProtocol
          else Failure := hfUnreachable;
        end;
      end;
      if FIsTooLarge then
      begin
        Result := csWebUIHubReplyTooLarge;
        IsDropped := true;
      end
      else Body := Stream.DataString;
    finally
      Stream.Free;
      if IsDropped or not IsConnectionKept then FreeAndNil(FClient);
    end;
    if not ((Result = HubStatusConnection) and IsReused) then break;
  end;
end;

destructor TWebUIHubReader.Destroy;
begin
  FClient.Free;
  FResponseHeaders.Free;
  inherited Destroy;
end;

function TWebUIHubReader.ResponseHeader(const Name: string): string;
var
  LinePos, ColonPos: integer;
begin
  Result := '';
  if FResponseHeaders = nil then exit;
  for LinePos := 0 to FResponseHeaders.Count - 1 do
  begin
    ColonPos := Pos(':', FResponseHeaders[LinePos]);
    if (ColonPos > 0) and SameText(Trim(Copy(FResponseHeaders[LinePos], 1,
      ColonPos - 1)), Name) then
      Exit(Trim(Copy(FResponseHeaders[LinePos], ColonPos + 1, MaxInt)));
  end;
end;

function HubAnswerRefusalText(Reader: TWebUIHubReader; HubStatus: integer;
  const Endpoint, What, Shown: string; out Code: string): string;
begin
  Code := 'hub_error';
  if HubStatus <> HubStatusConnection then
    Exit(Format('Hugging Face answered %d when asked for the %s of %s. Try' +
      ' again in a few minutes.', [HubStatus, What, Shown]));
  case Reader.Failure of
    hfNoTLS:
      begin
        Code := 'hub_unreachable';
        Result := Format('This program could not start a secure connection to' +
          ' Hugging Face (%s): %s. Install OpenSSL, then start the program' +
          ' again.', [Endpoint, Reader.FailureText]);
      end;
    hfProtocol:
      Result := Format('Hugging Face (%s) sent the request for the %s of %s on' +
        ' in a way this program cannot follow (%s). Try again in a few minutes;' +
        ' if it keeps happening, report it to the program''s authors.',
        [Endpoint, What, Shown, Reader.FailureText]);
  else
    begin
      Code := 'hub_unreachable';
      Result := Format('Hugging Face (%s) could not be reached, or the secure' +
        ' connection to it failed (%s). Check the internet connection; if it' +
        ' works, check that the server''s date and time are right, then try' +
        ' again.', [Endpoint, Reader.FailureText]);
    end;
  end;
end;

// Text from the hub for a sentence: at most csHubMaxQuotedLength characters,
// control characters as "?".
function QuotedHubText(const Text: string): string;
var
  WideText: UnicodeString;
  CharPos: integer;
begin
  WideText := UTF8Decode(Text);
  if Length(WideText) > csHubMaxQuotedLength then
    WideText := Copy(WideText, 1, csHubMaxQuotedLength - 3) + '...';
  for CharPos := 1 to Length(WideText) do
    if Ord(WideText[CharPos]) < 32 then WideText[CharPos] := '?';
  Result := UTF8Encode(WideText);
end;

// Hugging Face's rule for an owner or a name: letters, digits, ".", "_",
// "-"; no "--" or ".."; not starting or ending with "." or "-". Also no name
// Windows keeps for a device (IsAliasedPathSegment): the files go to a folder
// of that name.
function IsHubNamePart(const Part: string): boolean;
var
  CharPos: integer;
begin
  Result := (Length(Part) >= 1) and (Length(Part) <= csWebUIMaxHubNameLength) and
    (Pos('--', Part) = 0) and (Pos('..', Part) = 0) and
    not (Part[1] in ['.', '-']) and not (Part[Length(Part)] in ['.', '-']) and
    not IsAliasedPathSegment(Part);
  if Result then
    for CharPos := 1 to Length(Part) do
      if not (Part[CharPos] in ['A'..'Z', 'a'..'z', '0'..'9', '.', '_', '-']) then
        Exit(false);
end;

function IsHubRevision(const Revision: string): boolean;
var
  CharPos: integer;
begin
  Result := (Length(Revision) >= 1) and
    (Length(Revision) <= csWebUIMaxHubNameLength) and
    (Pos('..', Revision) = 0) and (Revision[1] <> '.') and
    not IsAliasedPathSegment(Revision);
  if Result then
    for CharPos := 1 to Length(Revision) do
      if not (Revision[CharPos] in ['A'..'Z', 'a'..'z', '0'..'9', '.', '_',
        '-']) then Exit(false);
end;

// The refusal of a name Windows keeps for a device, or one ending in ".".
function AliasedNameText(const Part: string): string;
begin
  Result := Format('"%s" cannot be used: Windows keeps names such as con,' +
    ' nul, com1 or lpt1 for devices and drops a "." at the end of a name, so' +
    ' the files of this model could not be saved under it. Choose another' +
    ' model or revision.', [Part]);
end;

function ParseHubAddress(const Text: string; Kind: TWebUIHubRepoKind;
  out Address: TWebUIHubAddress; out ErrorText: string): boolean;
const
  csNouns: array[TWebUIHubRepoKind] of string = ('model', 'dataset');
  csExamples: array[TWebUIHubRepoKind] of string = (
    'Qwen/Qwen2.5-0.5B-Instruct', 'uoft-cs/cifar10');
  csPages: array[TWebUIHubRepoKind] of string = ('huggingface.co/owner/name',
    'huggingface.co/datasets/owner/name');
var
  Rest, Noun, Example: string;
  Parts: TStringArray;
  PrefixPos, CutPos: integer;
  IsAddress: boolean;
begin
  Address := Default(TWebUIHubAddress);
  Address.Revision := 'main';
  ErrorText := '';
  Result := false;
  Noun := csNouns[Kind];
  Example := csExamples[Kind];
  Rest := Trim(Text);
  if Rest = '' then
  begin
    ErrorText := Format('Type the name of a %s on Hugging Face. It looks like' +
      ' owner/name, for example %s.', [Noun, Example]);
    exit;
  end;
  if Length(Rest) > csMaxModelTextLength then
  begin
    ErrorText := Format('The %s name is longer than %d characters. Give' +
      ' the name as owner/name, for example %s.', [Noun, csMaxModelTextLength,
      Example]);
    exit;
  end;
  IsAddress := false;
  for PrefixPos := 0 to High(csHubPrefixes) do
    if LowerCase(Copy(Rest, 1, Length(csHubPrefixes[PrefixPos]))) =
      csHubPrefixes[PrefixPos] then
    begin
      Delete(Rest, 1, Length(csHubPrefixes[PrefixPos]));
      IsAddress := true;
      break;
    end;
  if not IsAddress and (Pos('://', Rest) > 0) then
  begin
    ErrorText := Format('"%s" is not a Hugging Face address. Give the name as' +
      ' owner/name, or paste the address of the %s page on huggingface.co.',
      [Trim(Text), Noun]);
    exit;
  end;
  if IsAddress then
  begin
    CutPos := Pos('?', Rest);
    if (Pos('#', Rest) > 0) and ((CutPos = 0) or (Pos('#', Rest) < CutPos)) then
      CutPos := Pos('#', Rest);
    if CutPos > 0 then Rest := Copy(Rest, 1, CutPos - 1);
    while (Rest <> '') and (Rest[Length(Rest)] = '/') do
      SetLength(Rest, Length(Rest) - 1);
  end;
  Parts := Rest.Split('/');
  if (Kind = whkModel) and (Length(Parts) >= 1) and ((Parts[0] = 'datasets') or
    (Parts[0] = 'spaces')) or (Kind = whkDataset) and IsAddress and
    ((Length(Parts) < 1) or (Parts[0] <> 'datasets')) and
    ((Length(Parts) >= 2) or (Length(Parts) = 1) and (Parts[0] = 'spaces')) then
  begin
    if (Length(Parts) >= 1) and (Parts[0] = 'spaces') then
      ErrorText := 'This address is a Space (an app), not a ' + Noun + '.'
    else if Kind = whkModel then
      ErrorText := 'This address is a dataset, not a model.'
    else ErrorText := 'This address is a model, not a dataset.';
    ErrorText := ErrorText + Format(' Paste the address of a %s page; it looks' +
      ' like %s.', [Noun, csPages[Kind]]);
    exit;
  end;
  // huggingface.co/datasets/owner/name: the rest reads as a model's address.
  if (Kind = whkDataset) and IsAddress and (Length(Parts) >= 1) and
    (Parts[0] = 'datasets') then
    Delete(Parts, 0, 1);
  if IsAddress and (Length(Parts) = 0) then SetLength(Parts, 1);
  // huggingface.co/<owner> or "<owner>/": the name is missing.
  if ((Length(Parts) = 1) and IsAddress) or
    ((Length(Parts) = 2) and (Parts[1] = '')) then
  begin
    if Parts[0] = '' then
      ErrorText := Format('"%s" names no %s. Paste the address of a %s' +
        ' page; it looks like %s.', [Trim(Text), Noun, Noun, csPages[Kind]])
    else
      ErrorText := Format('"%s" names only the owner %s; the name of the' +
        ' %s is missing. Give the name as owner/name, for example %s.',
        [Trim(Text), Parts[0], Noun, Example]);
    exit;
  end;
  if Length(Parts) < 2 then
  begin
    ErrorText := Format('"%s" has no owner. Give the name as owner/name, for' +
      ' example %s.', [Trim(Text), Example]);
    exit;
  end;
  if (Length(Parts) > 2) and not IsAddress then
  begin
    ErrorText := Format('"%s" is not a %s name. Give the name as' +
      ' owner/name, or paste the address of the %s page.', [Trim(Text), Noun,
      Noun]);
    exit;
  end;
  if (Kind = whkModel) and (IsAliasedPathSegment(Parts[0]) or
    IsAliasedPathSegment(Parts[1])) then
  begin
    ErrorText := AliasedNameText(Parts[0] + '/' + Parts[1]);
    exit;
  end;
  if not IsHubNamePart(Parts[0]) or not IsHubNamePart(Parts[1]) then
  begin
    ErrorText := Format('"%s" is not a valid Hugging Face %s name. Owner' +
      ' and name hold only letters, digits, ".", "_" and "-" (at most %d each,' +
      ' no "--" or "..", not starting or ending with "." or "-").',
      [Parts[0] + '/' + Parts[1], Noun, csWebUIMaxHubNameLength]);
    exit;
  end;
  // huggingface.co/datasets/<owner>/<name>/viewer/<config>/<split>
  if (Kind = whkDataset) and (Length(Parts) >= 4) and (Parts[2] = 'viewer') then
  begin
    if not IsHubRevision(Parts[3]) then
    begin
      ErrorText := Format('"%s" is not a config this program can use. Paste' +
        ' the address of the dataset page without the viewer part.', [Parts[3]]);
      exit;
    end;
    Address.Config := Parts[3];
  end
  // huggingface.co/<owner>/<name>/tree/<rev>, /blob/<rev>/..., ...
  else if (Length(Parts) >= 4) and IsStringInList(Parts[2], ['tree', 'blob',
    'resolve', 'commit']) then
  begin
    Address.Revision := Parts[3];
    if (Kind = whkModel) and IsAliasedPathSegment(Address.Revision) then
    begin
      ErrorText := AliasedNameText(Address.Revision);
      exit;
    end;
    if not IsHubRevision(Address.Revision) then
    begin
      ErrorText := Format('"%s" is not a revision this program can use. Use a' +
        ' branch, tag or commit made of letters, digits, ".", "_" and "-", or' +
        ' leave it out to use main.', [Address.Revision]);
      exit;
    end;
  end;
  Address.RepoId := Parts[0] + '/' + Parts[1];
  Result := true;
end;

function ParseHubModelName(const Text: string; out RepoId, Revision,
  ErrorText: string): boolean;
var
  Address: TWebUIHubAddress;
begin
  Result := ParseHubAddress(Text, whkModel, Address, ErrorText);
  RepoId := Address.RepoId;
  Revision := Address.Revision;
end;

function IsOpenLicenceTag(const Tag: string): boolean;
begin
  Result := IsStringInList(LowerCase(Tag), csWebUIOpenLicenceTags);
end;

function SuggestedModelName(const RepoId, Revision: string): string;
var
  NamePart: string;
begin
  NamePart := Copy(RepoId, Pos('/', RepoId) + 1, MaxInt);
  Result := Trim(StringReplace(StringReplace(NamePart, '-', ' ',
    [rfReplaceAll]), '_', ' ', [rfReplaceAll]));
  if Result = '' then Result := NamePart;
  if Revision <> 'main' then Result := Result + ' (' + Revision + ')';
  // The hub's names are ASCII: a byte is a character.
  Result := Trim(Copy(Result, 1, csWebUIMaxAddedNameLength));
end;

function RepoOwner(const RepoId: string): string;
begin
  Result := Copy(RepoId, 1, Pos('/', RepoId) - 1);
end;

function HubLicenceTag(Root: TJSONObject): string;
var
  Node, Tags: TJSONData;
  ItemPos: integer;
begin
  Result := '';
  Node := Root.FindPath('cardData.license');
  if (Node is TJSONArray) and (Node.Count > 0) then Node := Node.Items[0];
  if (Node <> nil) and (Node.JSONType = jtString) then
    Result := LowerCase(Trim(Node.AsString));
  Tags := Root.Find('tags');
  if (Result = '') and (Tags is TJSONArray) then
    for ItemPos := 0 to Tags.Count - 1 do
      if (Tags.Items[ItemPos].JSONType = jtString) and
        (Copy(Tags.Items[ItemPos].AsString, 1, 8) = 'license:') then
      begin
        Result := LowerCase(Copy(Tags.Items[ItemPos].AsString, 9, MaxInt));
        break;
      end;
  // Shown to the user and saved: a short tag of the hub's characters only.
  if Length(Result) > csHubMaxQuotedLength then Result := 'other';
  for ItemPos := 1 to Length(Result) do
    if not (Result[ItemPos] in ['a'..'z', '0'..'9', '.', '+', '_', '-']) then
      Exit('other');
end;

function AddedLicenceText(const LicenceTag: string): string;
begin
  if LicenceTag = '' then Result := 'No licence is stated on Hugging Face.'
  else Result := 'Licence on Hugging Face: ' + LicenceTag + '.';
end;

function HubInspectionJSON(const Inspection: TWebUIHubInspection;
  Listed: TWebUICheckpointEntry): TJSONObject;
var
  FileList: TJSONArray;
  FileObject: TJSONObject;
  FilePos: integer;
begin
  FileList := TJSONArray.Create;
  for FilePos := 0 to High(Inspection.Files) do
  begin
    FileObject := TJSONObject.Create(['file', Inspection.Files[FilePos].Name]);
    if Inspection.Files[FilePos].SizeBytes >= 0 then
      FileObject.Add('size_bytes',
        TJSONInt64Number.Create(Inspection.Files[FilePos].SizeBytes))
    else FileObject.Add('size_bytes', TJSONNull.Create);
    FileList.Add(FileObject);
  end;
  Result := TJSONObject.Create([
    'repo', Inspection.RepoId,
    'revision', Inspection.Revision,
    'task', csWebUITaskNames[0],
    'family', 'chat-engine',
    'model_type', Inspection.ModelType,
    'maker', RepoOwner(Inspection.RepoId)]);
  Result.Add('files', FileList);
  Result.Add('size_bytes', TJSONInt64Number.Create(Inspection.SizeBytes));
  Result.Add('gated', Inspection.IsGated);
  if Inspection.LicenceTag = '' then Result.Add('licence_tag', TJSONNull.Create)
  else Result.Add('licence_tag', Inspection.LicenceTag);
  Result.Add('licence_is_open', IsOpenLicenceTag(Inspection.LicenceTag));
  Result.Add('licence', AddedLicenceText(Inspection.LicenceTag));
  Result.Add('suggested_name', SuggestedModelName(Inspection.RepoId,
    Inspection.Revision));
  if Listed = nil then Result.Add('already_listed', TJSONNull.Create)
  else
    Result.Add('already_listed', TJSONObject.Create(['id', Listed.Id,
      'name', Listed.Name, 'added_by_user', Listed.IsAddedByUser]));
end;

// The added-models.json item (without "id") of Inspection under Name.
function AddedModelItem(const Inspection: TWebUIHubInspection;
  const Name: string): TJSONObject;
var
  Source: TJSONObject;
begin
  Source := TJSONObject.Create([
    'repo', Inspection.RepoId,
    'revision', Inspection.Revision,
    'model_repo', true,
    'files', TJSONArray.Create([HubTokenizerJsonFileName])]);
  Source.Add('optional_files', StringArrayJSON(Inspection.OptionalFiles));
  Source.Add('absent_files', StringArrayJSON(Inspection.AbsentFiles));
  Result := TJSONObject.Create([
    'name', Trim(Name),
    'task', csWebUITaskNames[0],
    'family', 'chat-engine',
    'description', 'A chat model from Hugging Face (' + Inspection.RepoId + ').',
    'size_bytes', TJSONInt64Number.Create(Max(1, Inspection.SizeBytes)),
    'licence', AddedLicenceText(Inspection.LicenceTag),
    'sources', TJSONArray.Create([Source]),
    'maker', RepoOwner(Inspection.RepoId),
    'added_by_user', true,
    'added_ms', TJSONInt64Number.Create(WebUIUnixMs())]);
end;

{ TWebUIAddedModelsFeature }

constructor TWebUIAddedModelsFeature.Create(ACheckpoints: TWebUICheckpointFeature;
  const AHubEndpoint: string);
begin
  inherited Create;
  FCheckpoints := ACheckpoints;
  FHubEndpoint := AHubEndpoint;
  FLock := TCriticalSection.Create;
end;

destructor TWebUIAddedModelsFeature.Destroy;
begin
  FLock.Free;
  inherited Destroy;
end;

procedure TWebUIAddedModelsFeature.RegisterRoutes();
begin
  Handler.AddRoute('POST', '/api/hub/inspect', @HandleInspect);
  Handler.AddRoute('POST', '/api/added-models', @HandleAdd);
  Handler.AddRoute('POST', '/api/added-models/', @HandleChange);
  Handler.AddRoute('DELETE', '/api/added-models/', @HandleRemove);
end;

function TWebUIAddedModelsFeature.BeginHubCheck(): boolean;
begin
  FLock.Enter;
  try
    Result := FRunningChecks < csWebUIMaxHubChecks;
    if Result then Inc(FRunningChecks);
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIAddedModelsFeature.EndHubCheck();
begin
  FLock.Enter;
  try
    Dec(FRunningChecks);
  finally
    FLock.Leave;
  end;
end;

function TWebUIAddedModelsFeature.InspectModel(const ModelText: string;
  out Inspection: TWebUIHubInspection; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Reader: TWebUIHubReader;
  Endpoint, RepoId, Revision, Body, InfoURL, Layout, Shown, Field,
    NameProblem: string;
  Root, Node, ConfigRoot: TJSONData;
  Siblings: TWebUIHubFileArray;
  SiblingIndex: TStringList;    // sorted names; Objects = position in Siblings
  Shards: TStringArray;
  HubStatus, ItemPos, LayoutPos, ShardPos, FileCount: integer;
  HasGguf: boolean;

  // Status, ErrorCode and ErrorText; false.
  function Refuse(AStatus: integer; const ACode, AText: string): boolean;
  begin
    Result := WebUIRefuse(AStatus, ACode, AText, Status, ErrorCode, ErrorText);
  end;

  // The sibling FileName's position; -1.
  function SiblingPos(const FileName: string): integer;
  var
    IndexPos: integer;
  begin
    if SiblingIndex.Find(FileName, IndexPos) then
      Result := PtrInt(SiblingIndex.Objects[IndexPos])
    else Result := -1;
  end;

  procedure AddFile(const FileName: string);
  var
    Found: integer;
  begin
    if FileCount = Length(Inspection.Files) then
      SetLength(Inspection.Files, 2 * FileCount + 8);
    Inspection.Files[FileCount].Name := FileName;
    Found := SiblingPos(FileName);
    if Found >= 0 then
      Inspection.Files[FileCount].SizeBytes := Siblings[Found].SizeBytes
    else Inspection.Files[FileCount].SizeBytes := -1;
    // At most csHubMaxShards + 6 files of at most 1 TiB: no overflow.
    if Inspection.Files[FileCount].SizeBytes > 0 then
      Inc(Inspection.SizeBytes, Inspection.Files[FileCount].SizeBytes);
    Inc(FileCount);
  end;

  // The refusal of a failed GET (HubStatus is not 200).
  function RefuseHubAnswer(const What: string): boolean;
  var
    Code, Text: string;
  begin
    if HubStatus = csWebUIHubReplyTooLarge then
      Result := Refuse(502, 'hub_error', Format('Hugging Face sent a %s larger' +
        ' than this program reads for %s. Add a smaller repository, or report' +
        ' the model to the program''s authors.', [What, Shown]))
    else
    begin
      Text := HubAnswerRefusalText(Reader, HubStatus, Endpoint, What, Shown, Code);
      Result := Refuse(502, Code, Text);
    end;
  end;

  // The refusal of a reply that is not JSON or nests too deep.
  function RefuseUnreadable(const What: string): boolean;
  begin
    Result := Refuse(502, 'hub_error', Format('Hugging Face sent %s for %s' +
      ' that this program cannot read. Try again in a few minutes.', [What,
      Shown]));
  end;

  // Body parsed when it nests at most csWebUIMaxJSONDepth deep; else nil.
  function ParseHubJSON(): TJSONData;
  begin
    Result := nil;
    if IsJSONNestingWithin(Body) then
      try
        Result := GetJSON(Body);
      except
        Result := nil;
      end;
  end;

  function RefuseGated(): boolean;
  begin
    Result := Refuse(403, 'gated', Format('%s is gated: Hugging Face shares' +
      ' its files only after you accept its terms on the model page. Accept' +
      ' them, set HF_TOKEN to a token of your account, then start the program' +
      ' again.', [Shown]));
  end;

  function RefuseNotChat(const Reason: string): boolean;
  begin
    Result := Refuse(422, 'not_chat_model', Format('%s %s, not a chat model.' +
      ' Only chat models can be added here.', [Shown, Reason]));
  end;

  // A whole number of bytes from 0 to csHubMaxSiblingBytes; else -1.
  function SiblingBytes(SizeNode: TJSONData): int64;
  var
    Value: double;
  begin
    Result := -1;
    if SizeNode is TJSONFloatNumber then
    begin
      Value := SizeNode.AsFloat;
      if (Value >= 0) and (Value <= csHubMaxSiblingBytes) and
        (Frac(Value) = 0) then Result := Trunc(Value);
    end
    else if SizeNode is TJSONQWordNumber then
    begin
      if SizeNode.AsQWord <= QWord(csHubMaxSiblingBytes) then
        Result := SizeNode.AsQWord;
    end
    else if SizeNode is TJSONNumber then
    begin
      Result := SizeNode.AsInt64;
      if (Result < 0) or (Result > csHubMaxSiblingBytes) then Result := -1;
    end;
  end;

  // False when the list has more than csHubMaxSiblings names.
  function ReadSiblings(): boolean;
  var
    SiblingList: TJSONData;
    SiblingObject: TJSONObject;
    SizeNode: TJSONData;
    ItemPos, SiblingCount: integer;
  begin
    Siblings := nil;
    SiblingCount := 0;
    SiblingList := TJSONObject(Root).Find('siblings');
    if not (SiblingList is TJSONArray) then Exit(true);
    if SiblingList.Count > csHubMaxSiblings then Exit(false);
    SetLength(Siblings, SiblingList.Count);
    for ItemPos := 0 to SiblingList.Count - 1 do
    begin
      if not (SiblingList.Items[ItemPos] is TJSONObject) then continue;
      SiblingObject := TJSONObject(SiblingList.Items[ItemPos]);
      if SiblingObject.Get('rfilename', '') = '' then continue;
      Siblings[SiblingCount].Name := SiblingObject.Get('rfilename', '');
      SizeNode := SiblingObject.FindPath('lfs.size');
      if not (SizeNode is TJSONNumber) then SizeNode := SiblingObject.Find('size');
      Siblings[SiblingCount].SizeBytes := SiblingBytes(SizeNode);
      SiblingIndex.AddObject(Siblings[SiblingCount].Name,
        TObject(PtrInt(SiblingCount)));
      Inc(SiblingCount);
    end;
    SetLength(Siblings, SiblingCount);
    // Sorted once, not on every add.
    SiblingIndex.Sorted := true;
    Result := true;
  end;

begin
  Inspection := Default(TWebUIHubInspection);
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  // Not ErrorText itself: Refuse empties it before reading the sentence.
  if not ParseHubModelName(ModelText, RepoId, Revision, NameProblem) then
    Exit(Refuse(400, 'invalid_repo', NameProblem));
  if FHubEndpoint = '' then Endpoint := HubDefaultEndpoint
  else Endpoint := FHubEndpoint;
  Shown := RepoId;
  if Revision <> 'main' then Shown := RepoId + ' (revision ' + Revision + ')';
  InfoURL := Endpoint + '/api/models/' + RepoId;
  if Revision <> 'main' then InfoURL := InfoURL + '/revision/' + Revision;
  InfoURL := InfoURL + '?blobs=true';
  Root := nil;
  ConfigRoot := nil;
  FileCount := 0;
  SiblingIndex := TStringList.Create;
  SiblingIndex.CaseSensitive := true;
  SiblingIndex.UseLocale := false;
  Reader := TWebUIHubReader.Create;
  try
    HubStatus := Reader.Read(Endpoint, InfoURL, csHubMaxInfoBytes, Body);
    // The hub answers 401 for a private repository as for a missing one.
    if (HubStatus = 404) or (HubStatus = 401) then
    begin
      if Revision <> 'main' then
        Exit(Refuse(404, 'repo_not_found', Format('%s or its revision %s was' +
          ' not found on Hugging Face. Check the spelling; a private model' +
          ' also needs HF_TOKEN set before the program starts.', [RepoId,
          Revision])));
      Exit(Refuse(404, 'repo_not_found', Format('%s was not found on Hugging' +
        ' Face. Check the spelling; a private model also needs HF_TOKEN set' +
        ' before the program starts.', [RepoId])));
    end;
    if HubStatus <> 200 then Exit(RefuseHubAnswer('model information'));
    Root := ParseHubJSON();
    if not (Root is TJSONObject) then Exit(RefuseUnreadable('model information'));
    // The hub's spelling, as on the model page.
    Field := TJSONObject(Root).Get('id', '');
    if (Pos('/', Field) > 0) and IsHubNamePart(RepoOwner(Field)) and
      IsHubNamePart(Copy(Field, Pos('/', Field) + 1, MaxInt)) then
      RepoId := Field;
    if Revision <> 'main' then Shown := RepoId + ' (revision ' + Revision + ')'
    else Shown := RepoId;
    Inspection.RepoId := RepoId;
    Inspection.Revision := Revision;
    Node := TJSONObject(Root).Find('gated');
    Inspection.IsGated := (Node <> nil) and
      (((Node.JSONType = jtBoolean) and Node.AsBoolean) or
      ((Node.JSONType = jtString) and (Node.AsString <> '') and
      (Node.AsString <> 'false')));
    Inspection.LicenceTag := HubLicenceTag(TJSONObject(Root));
    if not ReadSiblings() then
      Exit(Refuse(502, 'hub_error', Format('Hugging Face lists more than %d' +
        ' files for %s, more than this program reads. Choose another model.',
        [csHubMaxSiblings, Shown])));
    if SiblingPos('model_index.json') >= 0 then
      Exit(RefuseNotChat('is an image pipeline (it has model_index.json)'));
    Field := TJSONObject(Root).Get('pipeline_tag', '');
    if (Field <> '') and not IsStringInList(Field, csChatPipelineTags) then
      Exit(RefuseNotChat(Format('is a "%s" model', [QuotedHubText(Field)])));
    HasGguf := false;
    for ItemPos := 0 to High(Siblings) do
      if LowerCase(ExtractFileExt(Siblings[ItemPos].Name)) = '.gguf' then
        HasGguf := true;
    if SiblingPos(HubConfigFileName) < 0 then
    begin
      if HasGguf then
        Exit(Refuse(422, 'no_readable_weights', Format('%s holds GGUF files' +
          ' only. This program reads models in the Transformers layout' +
          ' (config.json with model.safetensors or pytorch_model.bin).',
          [Shown])));
      Exit(RefuseNotChat('has no config.json, so it is not a Transformers' +
        ' model'));
    end;
    HubStatus := Reader.Read(Endpoint, HubResolveURLAt(Endpoint, RepoId,
      HubConfigFileName, Revision), csHubMaxFileBytes, Body);
    if (HubStatus = 401) or (HubStatus = 403) then Exit(RefuseGated());
    if HubStatus <> 200 then Exit(RefuseHubAnswer(HubConfigFileName));
    if not IsJSONNestingWithin(Body) then
      Exit(RefuseUnreadable('a ' + HubConfigFileName));
    ConfigRoot := ParseHubJSON();
    if ConfigRoot is TJSONObject then
      Inspection.ModelType := TJSONObject(ConfigRoot).Get('model_type', '');
    if Inspection.ModelType = '' then
      Exit(RefuseNotChat('has a config.json without "model_type"'));
    if not PretrainedModelTypeCanBuildWeightTwin(Inspection.ModelType) then
      Exit(Refuse(422, 'unsupported_architecture', Format('%s is a "%s" model,' +
        ' a kind this program cannot run as chat. Choose a model of a kind it' +
        ' runs, such as Llama, Qwen, Mistral, Gemma or Phi-3.', [Shown,
        QuotedHubText(Inspection.ModelType)])));
    Layout := '';
    for LayoutPos := 0 to High(HubModelWeightLayouts) do
      if SiblingPos(HubModelWeightLayouts[LayoutPos]) >= 0 then
      begin
        Layout := HubModelWeightLayouts[LayoutPos];
        break;
      end;
    if Layout = '' then
      Exit(Refuse(422, 'no_readable_weights', Format('%s has no weights this' +
        ' program can read. It reads model.safetensors or pytorch_model.bin' +
        ' (one file or shards with an index), not GGUF or other formats.',
        [Shown])));
    if SiblingPos(HubTokenizerJsonFileName) < 0 then
      Exit(Refuse(422, 'no_tokenizer', Format('%s has no tokenizer.json, which' +
        ' this program needs to read and write text. Look for a copy of the' +
        ' model that has one.', [Shown])));
    AddFile(HubConfigFileName);
    AddFile(Layout);
    if HubIsShardIndexName(Layout) then
    begin
      HubStatus := Reader.Read(Endpoint, HubResolveURLAt(Endpoint, RepoId, Layout,
        Revision), csHubMaxFileBytes, Body);
      if (HubStatus = 401) or (HubStatus = 403) then Exit(RefuseGated());
      if HubStatus <> 200 then Exit(RefuseHubAnswer(Layout));
      // HubIndexShardPaths parses without a depth limit.
      if not IsJSONNestingWithin(Body) then
        Exit(RefuseUnreadable('a ' + Layout));
      try
        Shards := HubIndexShardPaths(Layout, Body);
      except
        on E: EHubError do
          Exit(Refuse(422, 'no_readable_weights', Format('%s has a %s this' +
            ' program cannot read (%s). Choose another model or revision.',
            [Shown, Layout, E.Message])));
      end;
      if Length(Shards) > csHubMaxShards then
        Exit(Refuse(422, 'no_readable_weights', Format('%s lists %d weights' +
          ' files in %s, more than the %d this program reads. Choose another' +
          ' model.', [Shown, Length(Shards), Layout, csHubMaxShards])));
      for ShardPos := 0 to High(Shards) do
      begin
        if SiblingPos(Shards[ShardPos]) < 0 then
          Exit(Refuse(422, 'no_readable_weights', Format('%s lists the weights' +
            ' file %s in %s, but the repository does not have it. Choose' +
            ' another model or revision.', [Shown, Shards[ShardPos], Layout])));
        AddFile(Shards[ShardPos]);
      end;
    end;
    AddFile(HubTokenizerJsonFileName);
    for ItemPos := 0 to High(csWebUIChatOptionalFiles) do
      if SiblingPos(csWebUIChatOptionalFiles[ItemPos]) >= 0 then
      begin
        Inspection.OptionalFiles := Concat(Inspection.OptionalFiles,
          [csWebUIChatOptionalFiles[ItemPos]]);
        AddFile(csWebUIChatOptionalFiles[ItemPos]);
      end
      else
        Inspection.AbsentFiles := Concat(Inspection.AbsentFiles,
          [csWebUIChatOptionalFiles[ItemPos]]);
    SetLength(Inspection.Files, FileCount);
    if Inspection.SizeBytes > csWebUIMaxCatalogueBytes then
      Exit(Refuse(502, 'hub_error', Format('Hugging Face gives the files of %s' +
        ' a size above %d TB together, more than this program lists. Choose' +
        ' another model.', [Shown, csWebUIMaxCatalogueBytes div
        (int64(1000) * 1000 * 1000 * 1000)])));
    Result := true;
  finally
    Reader.Free;
    SiblingIndex.Free;
    Root.Free;
    ConfigRoot.Free;
  end;
end;

function TWebUIAddedModelsFeature.InspectOrSendError(const ModelText: string;
  AResponse: TFPHTTPConnectionResponse;
  out Inspection: TWebUIHubInspection): boolean;
var
  Status: integer;
  ErrorCode, ErrorText: string;
begin
  Inspection := Default(TWebUIHubInspection);
  if not BeginHubCheck() then
  begin
    SendError(AResponse, 429, Format('%d Hugging Face checks are running' +
      ' already. Wait until one has finished, then try again.',
      [csWebUIMaxHubChecks]), 'hub_busy');
    Exit(false);
  end;
  try
    Result := InspectModel(ModelText, Inspection, Status, ErrorCode, ErrorText);
  finally
    EndHubCheck();
  end;
  if not Result then SendError(AResponse, Status, ErrorText, ErrorCode);
end;

// Sends a 400 for a field outside Known, or of the wrong type; false then.
function CheckRequestFields(RequestObject: TJSONObject;
  const Known: array of string; AResponse: TFPHTTPConnectionResponse): boolean;
var
  FieldPos: integer;
  FieldName, Wanted: string;
  Value: TJSONData;
begin
  FieldName := FirstUnknownField(RequestObject, Known);
  if FieldName <> '' then
  begin
    SendError(AResponse, 400, Format('"%s" is not a field of this request.' +
      ' Leave it out.', [FieldName]), 'unknown_field');
    Exit(false);
  end;
  for FieldPos := 0 to RequestObject.Count - 1 do
  begin
    FieldName := RequestObject.Names[FieldPos];
    Value := RequestObject.Items[FieldPos];
    if Value.JSONType = jtNull then continue;
    if (FieldName = 'model') or (FieldName = 'name') then Wanted := 'a text'
    else Wanted := 'true or false';
    if ((Wanted = 'a text') and (Value.JSONType <> jtString)) or
      ((Wanted <> 'a text') and (Value.JSONType <> jtBoolean)) then
    begin
      SendError(AResponse, 400, Format('"%s" must be %s. Fix the request.',
        [FieldName, Wanted]), 'invalid_field');
      Exit(false);
    end;
  end;
  Result := true;
end;

// The text of a string field; '' when absent or null.
function RequestText(RequestObject: TJSONObject; const Name: string): string;
var
  Value: TJSONData;
begin
  Value := FindRequestValue(RequestObject, Name);
  if Value = nil then Result := '' else Result := Value.AsString;
end;

function RequestFlag(RequestObject: TJSONObject; const Name: string): boolean;
var
  Value: TJSONData;
begin
  Value := FindRequestValue(RequestObject, Name);
  Result := (Value <> nil) and Value.AsBoolean;
end;

procedure TWebUIAddedModelsFeature.HandleInspect(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject: TJSONObject;
  ModelText: string;
  Inspection: TWebUIHubInspection;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    if not CheckRequestFields(RequestObject, ['model'], AResponse) then exit;
    ModelText := RequestText(RequestObject, 'model');
  finally
    RequestObject.Free;
  end;
  if not InspectOrSendError(ModelText, AResponse, Inspection) then exit;
  SendJSONWithTime(AResponse, 200, 'checkpoint', HubInspectionJSON(Inspection,
    FCheckpoints.Catalogue.FindByRepo(Inspection.RepoId, Inspection.Revision)));
end;

// The 409 of a repository the list has already.
procedure SendAlreadyListed(AResponse: TFPHTTPConnectionResponse;
  const Shown: string; Listed: TWebUICheckpointEntry);
begin
  SendError(AResponse, 409, Format('%s is already in the model list as "%s".' +
    ' Use that entry instead.', [Shown, Listed.Name]), 'already_listed');
end;

procedure TWebUIAddedModelsFeature.HandleAdd(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject, Item, Reply: TJSONObject;
  ModelText, Name, ErrorText: string;
  IsLicenceAccepted, IsDownloading: boolean;
  Inspection: TWebUIHubInspection;
  Entry, Existing: TWebUICheckpointEntry;
  JobId: integer;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    if not CheckRequestFields(RequestObject, csAddFields, AResponse) then exit;
    ModelText := RequestText(RequestObject, 'model');
    Name := RequestText(RequestObject, 'name');
    IsLicenceAccepted := RequestFlag(RequestObject, 'licence_accepted');
    IsDownloading := RequestFlag(RequestObject, 'download');
    if (FindRequestValue(RequestObject, 'name') <> nil) and
      not CheckAddedModelName(Name, ErrorText) then
    begin
      SendError(AResponse, 400, ErrorText, 'name_invalid');
      exit;
    end;
  finally
    RequestObject.Free;
  end;
  // Never the client's word: the hub is read again here.
  if not InspectOrSendError(ModelText, AResponse, Inspection) then exit;
  Existing := FCheckpoints.Catalogue.FindByRepo(Inspection.RepoId,
    Inspection.Revision);
  if Existing <> nil then
  begin
    SendAlreadyListed(AResponse, Inspection.RepoId, Existing);
    exit;
  end;
  if not IsOpenLicenceTag(Inspection.LicenceTag) and not IsLicenceAccepted then
  begin
    if Inspection.LicenceTag = '' then
      ErrorText := Format('No licence is stated on Hugging Face for %s, so' +
        ' accept its terms yourself before adding it. Read the model page,' +
        ' then tick the box to accept them.', [Inspection.RepoId])
    else
      ErrorText := Format('%s is under the licence "%s", which you have to' +
        ' accept before adding it. Read it on the model page, then tick the' +
        ' box to accept it.', [Inspection.RepoId, Inspection.LicenceTag]);
    SendError(AResponse, 400, ErrorText, 'licence_not_accepted');
    exit;
  end;
  if Trim(Name) = '' then
    Name := SuggestedModelName(Inspection.RepoId, Inspection.Revision);
  Item := AddedModelItem(Inspection, Name);
  try
    try
      Entry := FCheckpoints.Catalogue.AddUserEntry(Item, Existing);
    except
      on E: EWebUIAddedModelsSaveError do
      begin
        SendError(AResponse, 500, E.Message, 'added_models_not_saved');
        exit;
      end;
      // What the hub gave breaks a rule of the model list.
      on E: EWebUICatalogueError do
      begin
        SendError(AResponse, 502, Format('Hugging Face sent details of %s' +
          ' that this program cannot list (%s). Choose another model or' +
          ' revision.', [Inspection.RepoId, E.Message]), 'hub_error');
        exit;
      end;
    end;
  finally
    Item.Free;
  end;
  // Another request added the same repository meanwhile.
  if Entry = nil then
  begin
    SendAlreadyListed(AResponse, Inspection.RepoId, Existing);
    exit;
  end;
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs(),
    'catalogue_version', FCheckpoints.Catalogue.Version]);
  JobId := 0;
  if IsDownloading then JobId := FCheckpoints.StartDownload(Entry);
  if JobId > 0 then
    Reply.Add('job', Handler.JobSystem.Jobs.SnapshotJSON(JobId))
  else Reply.Add('job', TJSONNull.Create);
  Reply.Add('checkpoint', FCheckpoints.DetailJSON(Entry));
  SendJSON(AResponse, 200, Reply);
end;

function TWebUIAddedModelsFeature.FindAddedEntryOr409(const Id, Verb: string;
  AResponse: TFPHTTPConnectionResponse): TWebUICheckpointEntry;
begin
  Result := FCheckpoints.FindEntryOr404(Id, AResponse);
  if (Result <> nil) and not Result.IsAddedByUser then
  begin
    SendError(AResponse, 409, Format('%s is in the program''s model list, so' +
      ' it cannot be %s. Only the models you added can.', [Result.Name, Verb]),
      'not_added_by_user');
    Result := nil;
  end;
end;

procedure TWebUIAddedModelsFeature.HandleChange(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
begin
  if EndsStr(csRefreshPathSuffix, PathRest) then
    HandleRefresh(ARequest, AResponse, Copy(PathRest, 1, Length(PathRest) -
      Length(csRefreshPathSuffix)))
  else HandleRename(ARequest, AResponse, PathRest);
end;

procedure TWebUIAddedModelsFeature.HandleRefresh(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const Id: string);
var
  RequestObject, Reply: TJSONObject;
  Entry: TWebUICheckpointEntry;
  Inspection: TWebUIHubInspection;
  BytesOnDisk: int64;
  Status, JobId: integer;
  ErrorCode, ErrorText: string;
begin
  Entry := FindAddedEntryOr409(Id, 'checked again', AResponse);
  if Entry = nil then exit;
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    if not CheckRequestFields(RequestObject, [], AResponse) then exit;
  finally
    RequestObject.Free;
  end;
  if (Entry.ModelFolder <> '') or Entry.IsTrainedByUser() then
  begin
    SendError(AResponse, 409, Format('%s does not come from Hugging Face, so' +
      ' there is no file list to check.', [Entry.Name]), 'no_repository');
    exit;
  end;
  if not InspectOrSendError('https://huggingface.co/' + Entry.Sources[0].RepoId +
    '/tree/' + Entry.Sources[0].Revision, AResponse, Inspection) then exit;
  if not FCheckpoints.RefreshAddedEntry(Id, Inspection.OptionalFiles,
    Inspection.AbsentFiles, Max(1, Inspection.SizeBytes), Entry, Status,
    ErrorCode, ErrorText) then
  begin
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  // A model that is not whole keeps its Download or Continue download.
  JobId := 0;
  FCheckpoints.Catalogue.RefreshEntryDiskStates(Entry);
  if (FCheckpoints.Catalogue.StoredDiskState(Entry, BytesOnDisk) = wdsOnDisk) and
    (Length(FCheckpoints.Catalogue.StoredMissingFiles(Entry)) > 0) then
    JobId := FCheckpoints.StartDownload(Entry);
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs(),
    'catalogue_version', FCheckpoints.Catalogue.Version]);
  if JobId > 0 then
    Reply.Add('job', Handler.JobSystem.Jobs.SnapshotJSON(JobId))
  else Reply.Add('job', TJSONNull.Create);
  Reply.Add('checkpoint', FCheckpoints.DetailJSON(Entry));
  SendJSON(AResponse, 200, Reply);
end;

procedure TWebUIAddedModelsFeature.HandleRename(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject, Reply: TJSONObject;
  Name, ErrorText: string;
  Entry: TWebUICheckpointEntry;
begin
  Entry := FindAddedEntryOr409(PathRest, 'renamed', AResponse);
  if Entry = nil then exit;
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    if not CheckRequestFields(RequestObject, ['name'], AResponse) then exit;
    Name := RequestText(RequestObject, 'name');
  finally
    RequestObject.Free;
  end;
  if not CheckAddedModelName(Name, ErrorText) then
  begin
    SendError(AResponse, 400, ErrorText, 'name_invalid');
    exit;
  end;
  try
    Entry := FCheckpoints.Catalogue.RenameUserEntry(Entry.Id, Trim(Name));
  except
    on E: EWebUIAddedModelsSaveError do
    begin
      SendError(AResponse, 500, E.Message, 'added_models_not_saved');
      exit;
    end;
  end;
  // Removed meanwhile.
  if Entry = nil then
  begin
    FCheckpoints.FindEntryOr404(PathRest, AResponse);
    exit;
  end;
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs(),
    'catalogue_version', FCheckpoints.Catalogue.Version]);
  Reply.Add('checkpoint', FCheckpoints.DetailJSON(Entry));
  SendJSON(AResponse, 200, Reply);
end;

procedure TWebUIAddedModelsFeature.HandleRemove(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject, Reply: TJSONObject;
  Entry: TWebUICheckpointEntry;
  IsKeepingFiles: boolean;
  FreedBytes: int64;
  Status: integer;
  ErrorCode, ErrorText: string;
begin
  Entry := FindAddedEntryOr409(PathRest, 'removed', AResponse);
  if Entry = nil then exit;
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    if not CheckRequestFields(RequestObject, ['keep_files'], AResponse) then exit;
    IsKeepingFiles := RequestFlag(RequestObject, 'keep_files');
  finally
    RequestObject.Free;
  end;
  // Found again by id under the locks: a remove and add meanwhile.
  if not FCheckpoints.RemoveAddedEntry(Entry.Id, IsKeepingFiles, FreedBytes,
    Status, ErrorCode, ErrorText) then
  begin
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs(),
    'catalogue_version', FCheckpoints.Catalogue.Version,
    'removed', Entry.Id]);
  Reply.Add('freed_bytes', TJSONInt64Number.Create(FreedBytes));
  SendJSON(AResponse, 200, Reply);
end;

end.
