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

{$mode objfpc}{$H+}

interface

uses
  SysUtils, SyncObjs, fpjson, uwebuijobs, uwebuicheckpoints, uwebuisettings,
  uwebuichat, uwebuioutputs;

const
  csWebUISavedTableExtension = 'table.json';
  csWebUISavedTableVersion = 1;
  // info.preview: the start of the first text, in bytes.
  csWebUISavedTablePreviewBytes = 200;

type
  // The job kind is the output kind. Subclasses keep the rows and call
  // SaveTable once their row loop ended for any reason.
  // Coded by Claude (AI).
  TWebUISavedTableJob = class(TWebUIChatEngineJob)
  private
    FStore: TWebUIOutputStore;     // not owned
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
    // {id, name} of the chat model.
    function ModelJSON(): TJSONObject;
    // Publishes the finished rows, if any, and sets result.output, else
    // result.save_error. Never raises, so the job ends as it would without it.
    procedure SaveTable();
  public
    // The title is "<TitlePrefix> · 340 texts".
    constructor Create(const AKind, TitlePrefix: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AEntry: TWebUICheckpointEntry; AEngineSettings: TWebUIEngineSettings;
      AStore: TWebUIOutputStore; const ATexts: TStringArray);
    destructor Destroy; override;
  end;

implementation

{ TWebUISavedTableJob }

constructor TWebUISavedTableJob.Create(const AKind, TitlePrefix: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AEntry: TWebUICheckpointEntry; AEngineSettings: TWebUIEngineSettings;
  AStore: TWebUIOutputStore; const ATexts: TStringArray);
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

end.
