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
// model reads one by one (Sort Texts, Make a Table from Texts).

{$mode objfpc}{$H+}

interface

uses
  SysUtils, fpjson;

const
  csWebUIListMaxTexts = 500;
  csWebUIListMaxTextChars = 2000;
  // Keeps a request below csWebUIMaxRequestBodyBytes at 4 bytes a character.
  csWebUIListMaxTotalChars = 200000;
  // The error code of a list that TextsProblem refuses.
  csWebUITextsInvalid = 'texts_invalid';

// "2,000".
function CountText(Count: integer): string;
// Reads "texts" into Texts; '' or what to correct. Verb and PastVerb say what
// happens to the texts: 'sort', 'sorted'.
function TextsProblem(Node: TJSONData; const Verb, PastVerb: string;
  out Texts: TStringArray): string;

implementation

uses
  neuralhftokenizer;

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

end.
