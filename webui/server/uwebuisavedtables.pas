unit uwebuisavedtables;

(*
uwebuisavedtables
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

// uwebuisavedtables -- the base of the jobs that make one table row per text of
// a list (Sort Texts, Make a Table from Texts). It keeps the finished rows for
// the HTTP threads and saves them as an output of the job's kind, also after a
// Stop or a failure: <id>.table.json, because <id>.json is the sidecar.
// Its route corrects one cell of a saved table:
//   POST /api/saved-tables/<kind>/<id>/cell
//     {"revision", "row", "column", "value"} or {..., "restore": true}

{$mode objfpc}{$H+}

interface

uses
  SysUtils, SyncObjs, fpjson, fphttpserver, uwebuihttp, uwebuijobs,
  uwebuicheckpoints, uwebuisettings, uwebuichat, uwebuioutputs;

const
  csWebUISavedTableExtension = 'table.json';
  csWebUISavedTableVersion = 1;
  // info.preview: the start of the first text, in bytes.
  csWebUISavedTablePreviewBytes = 200;
  csWebUISavedTablesPath = '/api/saved-tables';
  // The longest text a user can type into a cell, in characters.
  csWebUISavedTableCellMaxChars = 2000;

type
  // The job kind is the output kind. Subclasses keep the rows and call
  // SaveTable once their row loop ended for any reason.
  // Coded by Claude (AI).
  TWebUISavedTableJob = class(TWebUIChatEngineJob)
  private
    FStore: TWebUIOutputStore;     // not owned
    // The request's "source", '' without one. As text, because its JSON nodes
    // take many times the memory and the job list keeps finished jobs.
    FSourceText: string;
  protected
    FTexts: TStringArray;
    FRowsLock: TCriticalSection;   // guards FRowCount and the subclass's rows
    FRowCount: integer;            // finished rows
    // Adds the result of row RowPos to Row, which has its "text"; in FRowsLock.
    procedure AddRowFields(Row: TJSONObject; RowPos: integer); virtual; abstract;
    // Adds what a saved table has besides its model, text count and rows, the
    // settings of the request, and the count of the rows with a problem.
    procedure FillSavedTable(Table, Settings, Info: TJSONObject); virtual; abstract;
    // The finished rows from FirstRow on; RowCount: all finished rows.
    function RowsJSON(FirstRow: integer; out RowCount: integer): TJSONArray;
    // Adds "source" to Table when the request had one.
    procedure AddSource(Table: TJSONObject);
    // {id, name} of the chat model.
    function ModelJSON(): TJSONObject;
    // Publishes the finished rows, if any, and sets result.output, else
    // result.save_error. Never raises, so the job ends as it would without it.
    procedure SaveTable();
  public
    // The title is "<TitlePrefix> · 340 texts". ASourceText: SourceProblem's.
    constructor Create(const AKind, TitlePrefix: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AEntry: TWebUICheckpointEntry; AEngineSettings: TWebUIEngineSettings;
      AStore: TWebUIOutputStore; const ATexts: TStringArray;
      const ASourceText: string);
    destructor Destroy; override;
  end;

  // The correction of one cell of a saved table. The model's answer stays in
  // the row; the user's is in its "corrected". The store is not owned.
  // Coded by Claude (AI).
  TWebUISavedTablesFeature = class(TWebUIFeature)
  private
    FStore: TWebUIOutputStore;
    procedure HandleCell(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
    // Carries out a cell request on the output Kind/Id. True with the output and
    // its changed row (the caller frees both), else false with the refusal.
    function CorrectCell(const Kind, Id: string; RequestObject: TJSONObject;
      out Item, Row: TJSONObject; out IsKeepLimitReached: boolean;
      out Status: integer; out ErrorCode, ErrorText: string): boolean;
  end;

// Reads "revision" of a request and the table it changes, whose revision it must
// be; false with the refusal. ChangeName: what the user made, 'correction'.
function ReadTableToChange(Store: TWebUIOutputStore; const Kind, Id: string;
  RequestObject: TJSONObject; HasMathError: boolean; const ChangeName: string;
  out Table: TJSONObject; out Revision: integer; out Preview: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
// Stores Table, nil for the original one, as the next revision of the output;
// false with the refusal.
function StoreChangedTable(Store: TWebUIOutputStore; const Kind, Id: string;
  Table: TJSONObject; Revision: integer; const Preview, ChangeName: string;
  out Item: TJSONObject; out IsKeepLimitReached: boolean; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;

implementation

uses
  Math, neuralchathttp, neuralhftokenizer, uwebuisorttexts, uwebuitexttables;

const
  csSortCellFields: array[0..3] of string = ('revision', 'row', 'value',
    'restore');
  csTableCellFields: array[0..4] of string = ('revision', 'row', 'value',
    'restore', 'column');
  csCorrectedField = 'corrected';

{ TWebUISavedTableJob }

constructor TWebUISavedTableJob.Create(const AKind, TitlePrefix: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AEntry: TWebUICheckpointEntry; AEngineSettings: TWebUIEngineSettings;
  AStore: TWebUIOutputStore; const ATexts: TStringArray;
  const ASourceText: string);
var
  CountedTexts: string;
begin
  CountedTexts := '1 text';
  if Length(ATexts) > 1 then CountedTexts := Format('%d texts', [Length(ATexts)]);
  inherited Create(AKind, WebUIJobTitle(TitlePrefix, CountedTexts), ACatalogue,
    ASlot, AEntry, AEngineSettings);
  FRowsLock := TCriticalSection.Create;
  FStore := AStore;
  FTexts := Copy(ATexts);
  FSourceText := ASourceText;
end;

destructor TWebUISavedTableJob.Destroy;
begin
  FRowsLock.Free;
  inherited Destroy;
end;

function TWebUISavedTableJob.ModelJSON(): TJSONObject;
begin
  Result := TJSONObject.Create(['id', FEntry.Id, 'name', FEntry.Name]);
end;

function TWebUISavedTableJob.RowsJSON(FirstRow: integer;
  out RowCount: integer): TJSONArray;
var
  Row: TJSONObject;
  RowPos: integer;
begin
  Result := TJSONArray.Create;
  FRowsLock.Enter;
  try
    RowCount := FRowCount;
    for RowPos := FirstRow to FRowCount - 1 do
    begin
      Row := TJSONObject.Create(['text', FTexts[RowPos]]);
      Result.Add(Row);
      AddRowFields(Row, RowPos);
    end;
  finally
    FRowsLock.Leave;
  end;
end;

procedure TWebUISavedTableJob.AddSource(Table: TJSONObject);
begin
  if FSourceText <> '' then Table.Add('source', GetJSON(FSourceText));
end;

procedure TWebUISavedTableJob.SaveTable();
var
  Table, Settings, Info: TJSONObject;
  OutputId: string;
  RowCount: integer;
begin
  // Only this thread adds rows.
  if FRowCount = 0 then exit;
  OutputId := '';
  Table := nil;
  Settings := nil;
  Info := nil;
  try
    try
      Table := TJSONObject.Create(['version', csWebUISavedTableVersion, 'model',
        ModelJSON(), 'text_count', Length(FTexts)]);
      Settings := TJSONObject.Create;
      Table.Add('rows', RowsJSON(0, RowCount));
      Info := TJSONObject.Create(['text_count', Length(FTexts), 'row_count',
        RowCount]);
      FillSavedTable(Table, Settings, Info);
      Info.Add('preview', WebUIOneLineStart(FTexts[0],
        csWebUISavedTablePreviewBytes));
      AddSource(Table);
      if FSourceText <> '' then
        Info.Add('source_columns', Table.Objects['source'].Arrays[
          'columns'].Count);
      OutputId := FStore.AllocateId(Kind);
      SaveTextFile(FStore.TempFileName(Kind, OutputId,
        csWebUISavedTableExtension), Table.AsJSON);
      SetResultValue('output', FStore.Publish(Kind, OutputId,
        csWebUISavedTableExtension, FEntry.Id, FEntry.Name, Settings, Info));
    finally
      if OutputId <> '' then FStore.Discard(Kind, OutputId);
      Info.Free;
      Settings.Free;
      Table.Free;
    end;
  except
    on E: Exception do
    begin
      AddPhase('The table was not saved: ' + E.Message);
      SetResultValue('save_error', TJSONString.Create(
        WebUIOutputWriteFailureText(FStore.KindDir(Kind))));
    end;
  end;
end;

{ TWebUISavedTablesFeature }

constructor TWebUISavedTablesFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create;
  FStore := AStore;
end;

procedure TWebUISavedTablesFeature.RegisterRoutes();
begin
  Handler.AddRoute('POST', csWebUISavedTablesPath + '/', @HandleCell);
end;

// The user's Value as the cell of Column stores it (the caller frees it);
// nil with Problem when it does not fit.
function CellValueOf(Value: TJSONData; Column: TJSONObject;
  out Problem: string): TJSONData;
var
  ColumnType, Text: string;
  Choices: TJSONArray;
  ChoicePos: integer;
  IsValid: boolean;
begin
  Result := nil;
  Problem := '';
  if Value is TJSONNull then Exit(TJSONNull.Create);
  ColumnType := Column.Get('type', '');
  if ColumnType = csWebUITableColumnTypeNames[wtcText] then
  begin
    Problem := '"value" must be a text or null.';
    if not (Value is TJSONString) then exit;
    Text := Trim(Value.AsString);
    // An empty text is an empty cell, as in the model's answer.
    if Text = '' then Exit(TJSONNull.Create);
    Problem := 'The text has a line break or another control character. Remove' +
      ' it, then save again.';
    if WebUIOneLineStart(Text, MaxInt) <> Text then exit;
    Problem := Format('The text has %d characters; the limit is %d. Shorten it,' +
      ' then save again.', [CodePointCount(Text), csWebUISavedTableCellMaxChars]);
    if CodePointCount(Text) > csWebUISavedTableCellMaxChars then exit;
    Exit(TJSONString.Create(Text));
  end;
  if ColumnType = csWebUITableColumnTypeNames[wtcNumber] then
  begin
    Problem := '"value" must be a number or null.';
    IsValid := IsWebUINumberIn(Value, -MaxDouble, MaxDouble, false);
  end
  else if ColumnType = csWebUITableColumnTypeNames[wtcYesNo] then
  begin
    Problem := '"value" must be true, false or null.';
    IsValid := Value is TJSONBoolean;
  end
  else
  begin
    Problem := '"value" must be one of the choices of the column or null.';
    IsValid := false;
    Choices := Column.Get('choices', TJSONArray(nil));
    if (Value is TJSONString) and (Choices <> nil) then
      for ChoicePos := 0 to Choices.Count - 1 do
        IsValid := IsValid or (Choices.Strings[ChoicePos] = Value.AsString);
  end;
  if IsValid then Result := Value.Clone;
end;

// Whether a row of the table holds a correction.
function HasCorrections(Rows: TJSONArray): boolean;
var
  RowPos: integer;
begin
  for RowPos := 0 to Rows.Count - 1 do
    if Rows.Objects[RowPos].Find(csCorrectedField) <> nil then Exit(true);
  Result := false;
end;

// ChangeName: that of ReadTableToChange.
function RefuseStaleTable(const ChangeName: string; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Result := WebUIRefuse(409, 'table_changed', Format('This table was changed' +
    ' somewhere else. It was read again; make your %s once more.', [ChangeName]),
    Status, ErrorCode, ErrorText);
end;

function ReadTableToChange(Store: TWebUIOutputStore; const Kind, Id: string;
  RequestObject: TJSONObject; HasMathError: boolean; const ChangeName: string;
  out Table: TJSONObject; out Revision: integer; out Preview: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  RevisionNode: TJSONData;
  Item: TJSONObject;
  MainText, CompanionText: string;
  IsCorrected: boolean;
begin
  Table := nil;
  Revision := 0;
  Preview := '';
  RevisionNode := RequestObject.Find('revision');
  if HasMathError or not IsWebUINumberIn(RevisionNode, 0, MaxInt, true) then
    Exit(WebUIRefuse(400, 'revision_invalid', '"revision" must be the' +
      ' "correction.revision" of the table, or 0 without one.', Status,
      ErrorCode, ErrorText));
  Revision := RevisionNode.AsInteger;
  Item := Store.ItemWithTexts(Kind, Id, '', MainText, CompanionText);
  if Item = nil then Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
  try
    Preview := Item.Objects['info'].Get('preview', '');
    // The user made the change for another table.
    if OutputRevision(Item, IsCorrected) <> Revision then
      Exit(RefuseStaleTable(ChangeName, Status, ErrorCode, ErrorText));
  finally
    Item.Free;
  end;
  Table := GetJSON(MainText) as TJSONObject;
  Result := true;
end;

function StoreChangedTable(Store: TWebUIOutputStore; const Kind, Id: string;
  Table: TJSONObject; Revision: integer; const Preview, ChangeName: string;
  out Item: TJSONObject; out IsKeepLimitReached: boolean; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Files: TWebUICorrectedFiles;
  InfoFields: TJSONObject;
  Outcome: TWebUICorrectionResult;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Files := nil;
  if Table <> nil then
  begin
    SetLength(Files, 1);
    Files[0].Name := '';
    Files[0].Extension := csWebUISavedTableExtension;
    Files[0].Text := Table.AsJSON;
  end;
  InfoFields := TJSONObject.Create(['preview', Preview]);
  try
    Outcome := Store.ReplaceItemFiles(Kind, Id, Revision, Files, InfoFields, Item,
      IsKeepLimitReached);
  finally
    InfoFields.Free;
  end;
  case Outcome of
    wcrDone: Result := true;
    wcrUnknownOutput: Result := RefuseUnknownOutput(Status, ErrorCode, ErrorText);
    wcrNotSaved: Result := WebUIRefuse(500, 'table_not_saved', Format('The' +
      ' %s could not be saved in %s. Free some disk space or check the' +
      ' folder''s rights, then try again.', [ChangeName,
      ExcludeTrailingPathDelimiter(Store.KindDir(Kind))]), Status, ErrorCode,
      ErrorText);
  else
    Result := RefuseStaleTable(ChangeName, Status, ErrorCode, ErrorText);
  end;
end;

function TWebUISavedTablesFeature.CorrectCell(const Kind, Id: string;
  RequestObject: TJSONObject; out Item, Row: TJSONObject;
  out IsKeepLimitReached: boolean; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Table: TJSONObject;
  Preview: string;
  Revision: integer;

  // True once the user's value, or its removal, is in Row, a row of Table.
  function ChangeRow(): boolean;
  var
    Rows, Columns: TJSONArray;
    Corrected: TJSONObject;
    Node, Value, CellValue: TJSONData;
    IsRestore: boolean;
    ColumnKey, Problem: string;
    CategoryCount: integer;
  begin
    Rows := Table.Arrays['rows'];
    Node := RequestObject.Find('row');
    if not IsWebUINumberIn(Node, 0, Rows.Count - 1, true) then
      Exit(WebUIRefuse(400, 'row_invalid', Format('"row" must be a whole number' +
        ' from 0 to %d.', [Rows.Count - 1]), Status, ErrorCode, ErrorText));
    Row := Rows.Objects[Node.AsInteger];
    Columns := nil;
    ColumnKey := '';
    if Kind = csWebUITextTableJobKind then
    begin
      Columns := Table.Arrays['columns'];
      Node := RequestObject.Find('column');
      if not IsWebUINumberIn(Node, 0, Columns.Count - 1, true) then
        Exit(WebUIRefuse(400, 'column_invalid', Format('"column" must be a whole' +
          ' number from 0 to %d.', [Columns.Count - 1]), Status, ErrorCode,
          ErrorText));
      ColumnKey := IntToStr(Node.AsInteger);
    end;
    Value := RequestObject.Find('value');
    Node := RequestObject.Find('restore');
    IsRestore := (Node is TJSONBoolean) and Node.AsBoolean;
    if (IsRestore = (Value <> nil)) or ((Node <> nil) and not IsRestore) then
      Exit(WebUIRefuse(400, 'value_invalid', 'Send either "value" or "restore":' +
        ' true.', Status, ErrorCode, ErrorText));
    if Columns = nil then
    begin
      CategoryCount := Table.Arrays['categories'].Count;
      if not IsRestore and not IsWebUINumberIn(Value, 0, CategoryCount - 1,
        true) then
        Exit(WebUIRefuse(400, 'value_invalid', Format('"value" must be the number' +
          ' of a category, from 0 to %d.', [CategoryCount - 1]), Status,
          ErrorCode, ErrorText));
      Row.Delete(csCorrectedField);
      if not IsRestore then Row.Add(csCorrectedField, Value.AsInteger);
      Exit(true);
    end;
    CellValue := nil;
    if not IsRestore then
    begin
      CellValue := CellValueOf(Value, Columns.Objects[StrToInt(ColumnKey)],
        Problem);
      if CellValue = nil then
        Exit(WebUIRefuse(400, 'value_invalid', Problem, Status, ErrorCode,
          ErrorText));
    end;
    Corrected := Row.Get(csCorrectedField, TJSONObject(nil));
    if Corrected = nil then
    begin
      Corrected := TJSONObject.Create;
      Row.Add(csCorrectedField, Corrected);
    end;
    Corrected.Delete(ColumnKey);
    if CellValue <> nil then Corrected.Add(ColumnKey, CellValue);
    if Corrected.Count = 0 then Row.Delete(csCorrectedField);
    Result := true;
  end;

var
  ChangedTable: TJSONObject;
  UnknownField: string;
  HasMathError: boolean;
begin
  Item := nil;
  Row := nil;
  Table := nil;
  IsKeepLimitReached := false;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  // First: later code could raise the pending error.
  HasMathError := HasPendingMathError();
  if Kind = csWebUISortTextsJobKind then
    UnknownField := FirstUnknownField(RequestObject, csSortCellFields)
  else UnknownField := FirstUnknownField(RequestObject, csTableCellFields);
  if UnknownField <> '' then
    Exit(WebUIRefuse(400, 'unknown_field', Format('"%s" is not a field of this' +
      ' request. Leave it out.', [UnknownField]), Status, ErrorCode, ErrorText));
  if HasMathError and (RequestObject.Find('value') is TJSONNumber) then
    Exit(WebUIRefuse(400, 'value_invalid', 'The number is too large. Type a' +
      ' smaller one.', Status, ErrorCode, ErrorText));
  // It checks the revision before the row: the user made the correction for
  // another table.
  if not ReadTableToChange(FStore, Kind, Id, RequestObject, HasMathError,
    'correction', Table, Revision, Preview, Status, ErrorCode, ErrorText) then
    Exit(false);
  try
    Result := ChangeRow();
    if not Result then exit;
    ChangedTable := Table;
    if not HasCorrections(Table.Arrays['rows']) then ChangedTable := nil;
    Result := StoreChangedTable(FStore, Kind, Id, ChangedTable, Revision, Preview,
      'correction', Item, IsKeepLimitReached, Status, ErrorCode, ErrorText);
    if Result then Row := TJSONObject(Row.Clone);
  finally
    Table.Free;
  end;
end;

procedure TWebUISavedTablesFeature.HandleCell(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject, Item, Row: TJSONObject;
  Kind, Id, ErrorCode, ErrorText: string;
  Status, SlashPos: integer;
  IsSaved, IsKeepLimitReached: boolean;
begin
  SlashPos := Pos('/', PathRest);
  Kind := Copy(PathRest, 1, SlashPos - 1);
  // A path of another kind has no id for ParseOutputPartPath, which sends 404.
  if (Kind <> csWebUISortTextsJobKind) and (Kind <> csWebUITextTableJobKind) then
    SlashPos := Length(PathRest);
  if not ParseOutputPartPath(ARequest, AResponse, Copy(PathRest, SlashPos + 1,
    MaxInt), 'cell', Id) or
    not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    IsSaved := CorrectCell(Kind, Id, RequestObject, Item, Row,
      IsKeepLimitReached, Status, ErrorCode, ErrorText);
  finally
    RequestObject.Free;
  end;
  if IsSaved then SendChangedOutput(AResponse, Item, IsKeepLimitReached, Row)
  else SendError(AResponse, Status, ErrorText, ErrorCode);
end;

end.
