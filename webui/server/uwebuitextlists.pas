unit uwebuitextlists;

(*
uwebuitextlists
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

// uwebuitextlists -- the "texts" of a request: the list of texts that a chat
// model reads one by one (Sort Texts, Make a Table from Texts), and its
// "source": the columns and rows of the file the texts come from.

{$mode objfpc}{$H+}

interface

uses
  SysUtils, fpjson, uwebuihttp;

const
  csWebUIListMaxTexts = 500;
  csWebUIListMaxTextChars = 2000;
  csWebUIListMaxTotalChars = 200000;
  // The error code of a list that TextsProblem refuses.
  csWebUITextsInvalid = 'texts_invalid';
  csWebUISourceMinColumns = 2;
  csWebUISourceMaxColumns = 50;
  csWebUISourceMaxRows = 5000;
  // The column names and the cells together.
  csWebUISourceMaxChars = 500000;
  // The error code of a source that SourceProblem refuses.
  csWebUISourceInvalid = 'source_invalid';
  // Room for the texts and the source at 4 bytes a character.
  csWebUIListMaxBodyBytes = 4 * 1024 * 1024;
  // Bodies of one list route in transfer at the same time.
  csWebUIListMaxBodies = 2;

// "2,000".
function CountText(Count: integer): string;
// Adds the characters of each item of a list to TotalChars; false when one is
// not a text.
function CountTextItems(Items: TJSONData; var TotalChars: integer): boolean;
// Reads "texts" into Texts; '' or what to correct. Verb and PastVerb say what
// happens to the texts: 'sort', 'sorted'.
function TextsProblem(Node: TJSONData; const Verb, PastVerb: string;
  out Texts: TStringArray): string;
// Reads "source", the file of TextCount texts, into SourceText as JSON ('' when
// Node is nil); '' or what to correct. The cells stay as they were sent.
function SourceProblem(Node: TJSONData; TextCount: integer;
  out SourceText: string): string;
// Adds the limits of "texts", "source" and the body to the limits of a route.
procedure AddListLimits(Limits: TJSONObject);
// The body rule of a route that takes "texts" and "source"; Slots is not owned.
function WebUIListBodyRule(Slots: TWebUIBodySlots): TWebUIBodyRule;

implementation

uses
  neuralhftokenizer, uwebuicheckpoints, uwebuioutputs;

const
  csSourceFields: array[0..2] of string = ('columns', 'rows', 'text_rows');
  csTurnOffKeepColumns = ' Turn off Keep the other columns, or ';

function CountText(Count: integer): string;
var
  Settings: TFormatSettings;
begin
  Settings := DefaultFormatSettings;
  Settings.ThousandSeparator := ',';
  Result := FormatFloat('#,##0', Count, Settings);
end;

function TextsProblem(Node: TJSONData; const Verb, PastVerb: string;
  out Texts: TStringArray): string;
var
  Items: TJSONArray;
  TextPos, CharCount, TotalChars: integer;
begin
  Texts := nil;
  if not (Node is TJSONArray) or (Node.Count = 0) then
    Exit(Format('Enter 1 to %d texts.', [csWebUIListMaxTexts]));
  Items := TJSONArray(Node);
  if Items.Count > csWebUIListMaxTexts then
    Exit(Format('Up to %d texts can be %s at once. This list has %s.',
      [csWebUIListMaxTexts, PastVerb, CountText(Items.Count)]));
  SetLength(Texts, Items.Count);
  TotalChars := 0;
  for TextPos := 0 to Items.Count - 1 do
  begin
    if not (Items.Items[TextPos] is TJSONString) then
      Exit(Format('Item %d of the list is not a text.', [TextPos + 1]));
    Texts[TextPos] := Items.Strings[TextPos];
    if Trim(Texts[TextPos]) = '' then
      Exit(Format('Text %d is empty. Remove it.', [TextPos + 1]));
    CharCount := CodePointCount(Texts[TextPos]);
    if CharCount > csWebUIListMaxTextChars then
      Exit(Format('Text %d is longer than %s characters. Shorten it.', [TextPos +
        1, CountText(csWebUIListMaxTextChars)]));
    Inc(TotalChars, CharCount);
  end;
  Result := '';
  if TotalChars > csWebUIListMaxTotalChars then
    Result := Format('The texts are too long together: they have %s characters,' +
      ' and up to %s can be %s at once. %s them in smaller lists.',
      [CountText(TotalChars), CountText(csWebUIListMaxTotalChars), PastVerb,
      UpCase(Verb[1]) + Copy(Verb, 2, MaxInt)]);
end;

function CountTextItems(Items: TJSONData; var TotalChars: integer): boolean;
var
  ItemPos: integer;
begin
  Result := false;
  for ItemPos := 0 to Items.Count - 1 do
  begin
    if not (Items.Items[ItemPos] is TJSONString) then exit;
    Inc(TotalChars, CodePointCount(Items.Items[ItemPos].AsString));
  end;
  Result := true;
end;

function SourceProblem(Node: TJSONData; TextCount: integer;
  out SourceText: string): string;
var
  Source: TJSONObject;
  Columns, Rows, TextRows: TJSONData;
  UnknownField: string;
  RowPos, TextPos, LastTextRow, TotalChars: integer;

begin
  SourceText := '';
  if Node = nil then Exit('');
  if HasPendingMathError() then
    Exit('A number of the request is too large.');
  if not (Node is TJSONObject) then
    Exit('"source" must be an object with "columns", "rows" and "text_rows".');
  Source := TJSONObject(Node);
  UnknownField := FirstUnknownField(Source, csSourceFields);
  if UnknownField <> '' then
    Exit(Format('"%s" is not a field of "source". Leave it out.', [UnknownField]));
  Columns := Source.Find('columns');
  Rows := Source.Find('rows');
  TextRows := Source.Find('text_rows');
  if not (Columns is TJSONArray) or (Columns.Count < csWebUISourceMinColumns) then
    Exit(Format('The "columns" of "source" must be %d to %d names.',
      [csWebUISourceMinColumns, csWebUISourceMaxColumns]));
  if Columns.Count > csWebUISourceMaxColumns then
    Exit(Format('This file has %s columns; up to %d can be kept.' +
      csTurnOffKeepColumns + 'remove some in the file.', [CountText(
      Columns.Count), csWebUISourceMaxColumns]));
  if not (Rows is TJSONArray) or (Rows.Count = 0) then
    Exit(Format('The "rows" of "source" must be 1 to %s rows.', [CountText(
      csWebUISourceMaxRows)]));
  if Rows.Count > csWebUISourceMaxRows then
    Exit(Format('This file has %s rows; up to %s can be kept.' +
      csTurnOffKeepColumns + 'remove some in the file.', [CountText(Rows.Count),
      CountText(csWebUISourceMaxRows)]));
  TotalChars := 0;
  if not CountTextItems(Columns, TotalChars) then
    Exit('Each name in the "columns" of "source" must be a text.');
  for RowPos := 0 to Rows.Count - 1 do
    if not (Rows.Items[RowPos] is TJSONArray) or
      (Rows.Items[RowPos].Count <> Columns.Count) or
      not CountTextItems(Rows.Items[RowPos], TotalChars) then
      Exit(Format('Row %d of "source" must be a list of %d texts, one per' +
        ' column.', [RowPos + 1, Columns.Count]));
  if TotalChars > csWebUISourceMaxChars then
    Exit(Format('This file has %s characters; up to %s can be kept.' +
      csTurnOffKeepColumns + 'shorten the file.', [CountText(TotalChars),
      CountText(csWebUISourceMaxChars)]));
  if not (TextRows is TJSONArray) or (TextRows.Count <> TextCount) then
    Exit('The "text_rows" of "source" must have one row number per text.');
  LastTextRow := -1;
  for TextPos := 0 to TextRows.Count - 1 do
  begin
    if not IsWebUINumberIn(TextRows.Items[TextPos], LastTextRow + 1,
      Rows.Count - 1, true) then
      Exit(Format('Item %d of "text_rows" must be a whole number up to %d,' +
        ' larger than the item before it.', [TextPos + 1, Rows.Count - 1]));
    LastTextRow := TextRows.Items[TextPos].AsInteger;
  end;
  SourceText := Source.AsJSON;
  Result := '';
end;

procedure AddListLimits(Limits: TJSONObject);
begin
  Limits.Add('max_texts', csWebUIListMaxTexts);
  Limits.Add('max_text_chars', csWebUIListMaxTextChars);
  Limits.Add('max_total_chars', csWebUIListMaxTotalChars);
  Limits.Add('max_source_columns', csWebUISourceMaxColumns);
  Limits.Add('max_source_rows', csWebUISourceMaxRows);
  Limits.Add('max_source_chars', csWebUISourceMaxChars);
  Limits.Add('max_body_bytes', csWebUIListMaxBodyBytes);
end;

function WebUIListBodyRule(Slots: TWebUIBodySlots): TWebUIBodyRule;
begin
  Result := WebUIJSONBodyRule();
  Result.MaxBodyBytes := csWebUIListMaxBodyBytes;
  // The slowest accepted sender is the one of WebUIJSONBodyRule.
  Result.MaxBodyMs := csWebUIJSONBodyTimeMs * (csWebUIListMaxBodyBytes div
    csWebUIMaxRequestBodyBytes);
  Result.TooLargeText := Format('The list and the file''s other columns are' +
    ' larger than %d MB. Turn off Keep the other columns, then try again.',
    [csWebUIListMaxBodyBytes div (1024 * 1024)]);
  Result.Slots := Slots;
  Result.BusyText := 'Other lists are being sent right now. Try again in a moment.';
end;

end.
