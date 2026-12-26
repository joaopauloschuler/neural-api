unit uwebuimatchtables;

(*
uwebuimatchtables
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

// uwebuimatchtables -- the routes of Match Two Tables: a compute job finds for
// each row of the first table the row of the second one whose key, the text in
// one column, is the same or the most similar, and saves both tables with the
// matches. TWebUIDuplicateFinder of Find Duplicates compares the keys.
//   POST /api/match-tables  {"match", "first", "second"}, each of the two with
//                           {"name", "columns", "column", "rows"}
//   GET  /api/match-tables  the limits of a request

{$mode objfpc}{$H+}

interface

uses
  SysUtils, fpjson, fphttpserver, uwebuihttp, uwebuijobs, uwebuioutputs,
  uwebuismallnetworks, uwebuifindduplicates;

const
  csWebUIMatchTablesPath = '/api/match-tables';
  csWebUIMatchTablesKind = 'match_tables';
  csWebUIMatchTablesMinRows = 1;

type
  TWebUIMatchedTables = record
    Match: TWebUIDuplicateMatch;
    First, Second: TWebUIDuplicatesTable;
  end;

  // Finds the matches and saves the tables with them.
  // Coded by Claude (AI).
  TWebUIMatchTablesJob = class(TWebUIDuplicateRowsJob)
  private
    FTables: TWebUIMatchedTables;
    procedure SaveMatches(const FileName: string; Finder: TWebUIDuplicateFinder;
      const Matches: array of TWebUIDuplicateRow; Info: TJSONObject);
  protected
    procedure Finished(); override;
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(AStore: TWebUIOutputStore;
      const ATables: TWebUIMatchedTables; AStepDelayMs: integer);
  end;

  // The routes of Match Two Tables.
  TWebUIMatchTablesFeature = class(TWebUISmallNetworkFeature)
  private
    procedure HandleLimits(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleMatch(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

// Reads a request into Tables; false with the refusal.
function CheckMatchTablesRequest(RequestObject: TJSONObject;
  out Tables: TWebUIMatchedTables; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;

implementation

uses
  Math, uwebuisavedtables, uwebuitextlists;

const
  csRequestFields: array[0..2] of string = ('match', 'first', 'second');
  csTableFields: array[0..3] of string = ('name', 'columns', 'column', 'rows');

{ TWebUIMatchTablesJob }

constructor TWebUIMatchTablesJob.Create(AStore: TWebUIOutputStore;
  const ATables: TWebUIMatchedTables; AStepDelayMs: integer);
begin
  inherited Create(csWebUIMatchTablesKind, WebUIJobTitle('Match',
    ComparedColumnTitle(ATables.First)), AStore, TJSONObject.Create(['match',
    csWebUIDuplicateMatchNames[ATables.Match], 'column', ComparedColumnTitle(
    ATables.First), 'second_column', ComparedColumnTitle(ATables.Second),
    'second_name', ATables.Second.SourceName, 'source', TJSONObject.Create([
    'kind', 'upload', 'name', ATables.First.SourceName])]),
    csWebUISavedTableExtension, AStepDelayMs);
  FTables := ATables;
  FRowCount := Length(ATables.First.Texts) + Length(ATables.Second.Texts);
  FDoingText := 'matching the tables';
  FSmallerText := 'Use fewer rows or columns.';
end;

function TWebUIMatchTablesJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The tables were not matched (' + Reason + '). Use fewer rows or' +
    ' other columns, then try again.';
end;

// The table as it was sent.
function TableJSON(const Table: TWebUIDuplicatesTable): TJSONObject;
begin
  Result := TJSONObject.Create(['name', Table.SourceName, 'columns',
    StringArrayJSON(Table.Columns), 'column', Table.Column, 'rows',
    GetJSON(Table.RowsText)]);
end;

procedure TWebUIMatchTablesJob.SaveMatches(const FileName: string;
  Finder: TWebUIDuplicateFinder; const Matches: array of TWebUIDuplicateRow;
  Info: TJSONObject);
var
  Table, MatchJSON: TJSONObject;
  MatchList, Repeats: TJSONArray;
  KindCounts: array[TWebUIDuplicateKind] of integer;
  Match: TWebUIDuplicateRow;
  RowPos: integer;
begin
  FillChar(KindCounts, SizeOf(KindCounts), 0);
  Table := TJSONObject.Create(['version', csWebUISavedTableVersion, 'match',
    csWebUIDuplicateMatchNames[FTables.Match]]);
  try
    Table.Add('first', TableJSON(FTables.First));
    Table.Add('second', TableJSON(FTables.Second));
    MatchList := TJSONArray.Create;
    Table.Add('matches', MatchList);
    for Match in Matches do
    begin
      Inc(KindCounts[Match.Kind]);
      MatchJSON := TJSONObject.Create(['kind', csWebUIDuplicateKindNames[
        Match.Kind]]);
      MatchList.Add(MatchJSON);
      if Match.Kind in [wdkSame, wdkNear] then
      begin
        MatchJSON.Add('row', Match.FirstRow);
        MatchJSON.Add('similarity', TWebUIPlainNumber.Create(RoundTo(
          Match.Similarity, -4)));
      end
      else
      begin
        MatchJSON.Add('row', TJSONNull.Create);
        MatchJSON.Add('similarity', TJSONNull.Create);
      end;
    end;
    Repeats := TJSONArray.Create;
    Table.Add('repeats', Repeats);
    for RowPos := 0 to Finder.RowCount - 1 do
      if Finder.Rows[RowPos].Kind = wdkSame then
        Repeats.Add(TJSONObject.Create(['row', RowPos, 'first_row',
          Finder.Rows[RowPos].FirstRow]));
    Info.Add('row_count', Length(Matches));
    Info.Add('second_row_count', Finder.RowCount);
    Info.Add('same_count', KindCounts[wdkSame]);
    Info.Add('near_count', KindCounts[wdkNear]);
    Info.Add('none_count', KindCounts[wdkNone]);
    Info.Add('blank_count', KindCounts[wdkBlank]);
    Info.Add('repeat_count', Repeats.Count);
    Info.Add('preview', ComparedColumnTitle(FTables.First));
    CheckCancelled();
    SaveTextFile(FileName, Table.AsJSON);
  finally
    Table.Free;
  end;
end;

procedure TWebUIMatchTablesJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  Finder: TWebUIDuplicateFinder;
  Matches: array of TWebUIDuplicateRow;
  Key: string;
  RowPos: integer;
begin
  Matches := nil;
  SetLength(Matches, Length(FTables.First.Texts));
  Finder := TWebUIDuplicateFinder.Create(FTables.Match,
    Length(FTables.Second.Texts), @ReportRow);
  try
    for Key in FTables.Second.Texts do
    begin
      BeginRow();
      Finder.IndexRow(Key);
      EndRow();
    end;
    for RowPos := 0 to High(Matches) do
    begin
      BeginRow();
      Matches[RowPos] := Finder.FindRow(FTables.First.Texts[RowPos]);
      EndRow();
    end;
    ReportProgress(-1, 0, 0, 'Saving the tables');
    SaveMatches(FileName, Finder, Matches, Info);
  finally
    Finder.Free;
  end;
end;

procedure TWebUIMatchTablesJob.Finished();
begin
  // The job list keeps finished jobs.
  FTables := Default(TWebUIMatchedTables);
  inherited Finished();
end;

{ The request }

function CheckMatchTablesRequest(RequestObject: TJSONObject;
  out Tables: TWebUIMatchedTables; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  UnknownField: string;
  CellCount, CharCount: integer;

  function Refuse(const Code, Text: string): boolean;
  begin
    Result := WebUIRefuse(400, Code, Text, Status, ErrorCode, ErrorText);
  end;

  // Reads the table of Field; Title starts the text of its refusal.
  function CheckTable(const Field, Title: string;
    out Table: TWebUIDuplicatesTable): boolean;
  var
    Node: TJSONData;
  begin
    Node := RequestObject.Find(Field);
    if not (Node is TJSONObject) then
      Exit(Refuse('table_invalid', Format('%s: "%s" must be an object with' +
        ' "columns", "column" and "rows".', [Title, Field])));
    Result := CheckComparedTable(TJSONObject(Node), csTableFields, false,
      DuplicatesTableRule('Match Two Tables', csWebUIMatchTablesMinRows), Table,
      Status, ErrorCode, ErrorText);
    if not Result then ErrorText := Title + ': ' + ErrorText;
  end;

begin
  Tables := Default(TWebUIMatchedTables);
  // First: later code could raise the pending error. It names no table.
  if HasPendingMathError() then
    Exit(Refuse('column_invalid', 'A number of the request is too large.'));
  UnknownField := FirstUnknownField(RequestObject, csRequestFields);
  if UnknownField <> '' then
    Exit(Refuse('unknown_field', Format('"%s" is not a field of this request.' +
      ' Leave it out.', [UnknownField])));
  if not CheckDuplicateMatch(RequestObject, Tables.Match, Status, ErrorCode,
    ErrorText) or not CheckTable('first', 'First table', Tables.First) or
    not CheckTable('second', 'Second table', Tables.Second) then Exit(false);
  CellCount := Length(Tables.First.Texts) * Length(Tables.First.Columns) +
    Length(Tables.Second.Texts) * Length(Tables.Second.Columns);
  if CellCount > csWebUIDuplicatesMaxCells then
    Exit(Refuse('rows_invalid', Format('The two tables have %s cells together;' +
      ' the limit is %s. Leave out columns or rows.', [CountText(CellCount),
      CountText(csWebUIDuplicatesMaxCells)])));
  CharCount := Tables.First.SourceChars + Tables.Second.SourceChars;
  Result := (CharCount <= csWebUIDuplicatesMaxSourceChars) or
    Refuse('rows_invalid', Format('The two tables have %s characters together;' +
      ' the limit is %s. Leave out columns or rows.', [CountText(CharCount),
      CountText(csWebUIDuplicatesMaxSourceChars)]));
end;

{ TWebUIMatchTablesFeature }

constructor TWebUIMatchTablesFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUIMatchTablesKind, 'match_jobs_busy',
    'Two other tables are being matched. Wait until that is done, or stop it,' +
    ' then try again.');
end;

procedure TWebUIMatchTablesFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', csWebUIMatchTablesPath, @HandleLimits);
  Handler.AddRoute('POST', csWebUIMatchTablesPath, @HandleMatch,
    TableBodyRule(csWebUIDuplicatesMaxBodyBytes, 'Leave out columns or rows',
    'The two tables are together'));
end;

procedure TWebUIMatchTablesFeature.HandleLimits(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
begin
  SendJSONWithTime(AResponse, 200, 'limits', TableLimitsJSON(
    DuplicatesTableRule('Match Two Tables', csWebUIMatchTablesMinRows)));
end;

procedure TWebUIMatchTablesFeature.HandleMatch(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject: TJSONObject;
  Job: TWebUIJob;
  Tables: TWebUIMatchedTables;
  Status: integer;
  ErrorCode, ErrorText: string;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  Job := nil;
  try
    if CheckMatchTablesRequest(RequestObject, Tables, Status, ErrorCode,
      ErrorText) then
      Job := TWebUIMatchTablesJob.Create(FStore, Tables,
        Handler.Options.TestStepDelayMs);
  finally
    RequestObject.Free;
  end;
  SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

end.
