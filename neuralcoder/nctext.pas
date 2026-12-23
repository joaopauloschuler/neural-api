unit nctext;

(*
nctext: texts as a terminal, a model or a JSON file may show them: control and
invisible characters, and bytes that are not UTF-8, as escapes.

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

const
  // Python holds a byte that is not UTF-8 as this surrogate plus the byte, and
  // bpsa writes it into a message as the escape of that surrogate.
  csLoneByteSurrogate = $DC00;

// The bytes of the UTF-8 character at Position, 0 when there is no valid one.
function ValidCharacterLength(const S: string; Position: integer): integer;
// Characters of S; each byte that is not part of a valid one counts as one.
function CharacterCount(const S: string): integer;
// The escape that stands for the character at Position, '' when it is shown as
// it is; advances Position past the character.
function NextDisplayEscape(const S: string; var Position: integer): string;
// S with the escapes of NextDisplayEscape; line feeds and tabs stay.
function VisibleText(const S: string): string;
// VisibleText on one line: a line feed becomes \n.
function VisibleLine(const S: string): string;
// S as a JSON string in ASCII, with its quotes.
function JsonLiteral(const S: string): string;
// S in quotes and in ASCII, as the ascii() of Python writes it.
function QuotedAscii(const S: string): string;

implementation

uses
  SysUtils;

function ValidCharacterLength(const S: string; Position: integer): integer;
var
  LowestSecond, HighestSecond: byte;
  BytePos: integer;
begin
  LowestSecond := $80;
  HighestSecond := $BF;
  case Ord(S[Position]) of
    $00..$7F: exit(1);
    $C2..$DF: Result := 2;
    $E0..$EF: Result := 3;
    $F0..$F4: Result := 4;
  else exit(0);
  end;
  if Position + Result - 1 > Length(S) then exit(0);
  // Overlong forms, surrogates and what is above U+10FFFF.
  case Ord(S[Position]) of
    $E0: LowestSecond := $A0;
    $ED: HighestSecond := $9F;
    $F0: LowestSecond := $90;
    $F4: HighestSecond := $8F;
  end;
  if (Ord(S[Position + 1]) < LowestSecond) or (Ord(S[Position + 1]) > HighestSecond) then
    exit(0);
  for BytePos := Position + 2 to Position + Result - 1 do
    if (Ord(S[BytePos]) and $C0) <> $80 then exit(0);
end;

function CharacterCount(const S: string): integer;
var
  Position, ByteCount: integer;
begin
  Result := 0;
  Position := 1;
  while Position <= Length(S) do
  begin
    ByteCount := ValidCharacterLength(S, Position);
    if ByteCount = 0 then ByteCount := 1;
    Inc(Position, ByteCount);
    Inc(Result);
  end;
end;

// Reads the character at Position and moves past it. False for a byte that is
// not part of a valid one; CodePoint is then that byte.
function TakeCodePoint(const S: string; var Position: integer;
  out CodePoint: cardinal): boolean;
var
  ByteCount, BytePos: integer;
begin
  ByteCount := ValidCharacterLength(S, Position);
  Result := ByteCount > 0;
  CodePoint := Ord(S[Position]);
  if ByteCount > 1 then
  begin
    CodePoint := CodePoint and ($7F shr ByteCount);
    for BytePos := Position + 1 to Position + ByteCount - 1 do
      CodePoint := (CodePoint shl 6) or (Ord(S[BytePos]) and $3F);
  end;
  if Result then Inc(Position, ByteCount) else Inc(Position);
end;

function HexEscape(Letter: char; Value: cardinal; DigitCount: integer): string;
begin
  Result := '\' + Letter + LowerCase(IntToHex(Value, DigitCount));
end;

type
  TCodePointRange = record
    First, Last: cardinal;
  end;

const
  // Unicode categories Cf (format), Zl and Zp (line and paragraph separator).
  csFormatCharacters: array[0..20] of TCodePointRange = (
    (First: $AD; Last: $AD), (First: $600; Last: $605),
    (First: $61C; Last: $61C), (First: $6DD; Last: $6DD),
    (First: $70F; Last: $70F), (First: $890; Last: $891),
    (First: $8E2; Last: $8E2), (First: $180E; Last: $180E),
    (First: $200B; Last: $200F), (First: $2028; Last: $202E),
    (First: $2060; Last: $2064), (First: $2066; Last: $206F),
    (First: $FEFF; Last: $FEFF), (First: $FFF9; Last: $FFFB),
    (First: $110BD; Last: $110BD), (First: $110CD; Last: $110CD),
    (First: $13430; Last: $1343F), (First: $1BCA0; Last: $1BCA3),
    (First: $1D173; Last: $1D17A), (First: $E0001; Last: $E0001),
    (First: $E0020; Last: $E007F));

function IsFormatCharacter(CodePoint: cardinal): boolean;
var
  RangePos: integer;
begin
  for RangePos := 0 to High(csFormatCharacters) do
    if (CodePoint >= csFormatCharacters[RangePos].First) and
      (CodePoint <= csFormatCharacters[RangePos].Last) then exit(true);
  Result := false;
end;

function NextDisplayEscape(const S: string; var Position: integer): string;
var
  CodePoint: cardinal;
begin
  Result := '';
  if not TakeCodePoint(S, Position, CodePoint) then exit(HexEscape('x', CodePoint, 2));
  if (CodePoint = 9) or (CodePoint = 10) then exit;
  if (CodePoint < 32) or ((CodePoint >= $7F) and (CodePoint < $A0)) then
    Result := HexEscape('x', CodePoint, 2)
  else if IsFormatCharacter(CodePoint) then
    if CodePoint <= $FFFF then Result := HexEscape('u', CodePoint, 4)
    else Result := HexEscape('U', CodePoint, 8);
end;

function VisibleText(const S: string): string;
var
  Position, CharStart: integer;
  Escaped: string;
begin
  Result := '';
  Position := 1;
  while Position <= Length(S) do
  begin
    CharStart := Position;
    Escaped := NextDisplayEscape(S, Position);
    if Escaped = '' then Escaped := Copy(S, CharStart, Position - CharStart);
    Result := Result + Escaped;
  end;
end;

function VisibleLine(const S: string): string;
begin
  Result := StringReplace(VisibleText(S), #10, '\n', [rfReplaceAll]);
end;

function JsonLiteral(const S: string): string;
var
  Position: integer;
  CodePoint: cardinal;
begin
  Result := '"';
  Position := 1;
  while Position <= Length(S) do
  begin
    if not TakeCodePoint(S, Position, CodePoint) then
      CodePoint := csLoneByteSurrogate + CodePoint;
    case CodePoint of
      8: Result := Result + '\b';
      9: Result := Result + '\t';
      10: Result := Result + '\n';
      12: Result := Result + '\f';
      13: Result := Result + '\r';
      Ord('"'), Ord('\'): Result := Result + '\' + Chr(CodePoint);
      32, 33, 35..91, 93..126: Result := Result + Chr(CodePoint);
      $10000..$10FFFF: Result := Result +
        HexEscape('u', $D800 + ((CodePoint - $10000) shr 10), 4) +
        HexEscape('u', $DC00 + (CodePoint and $3FF), 4);
    else Result := Result + HexEscape('u', CodePoint, 4);
    end;
  end;
  Result := Result + '"';
end;

function QuotedAscii(const S: string): string;
var
  Position: integer;
  CodePoint: cardinal;
  Quote: char;
begin
  Quote := '''';
  if (Pos('''', S) > 0) and (Pos('"', S) = 0) then Quote := '"';
  Result := Quote;
  Position := 1;
  while Position <= Length(S) do
  begin
    if not TakeCodePoint(S, Position, CodePoint) then
      CodePoint := csLoneByteSurrogate + CodePoint;
    if (CodePoint = Ord(Quote)) or (CodePoint = Ord('\')) then
      Result := Result + '\' + Chr(CodePoint)
    else case CodePoint of
      9: Result := Result + '\t';
      10: Result := Result + '\n';
      13: Result := Result + '\r';
      32..126: Result := Result + Chr(CodePoint);
      0..8, 11, 12, 14..31, 127..255: Result := Result + HexEscape('x', CodePoint, 2);
      256..$FFFF: Result := Result + HexEscape('u', CodePoint, 4);
    else Result := Result + HexEscape('U', CodePoint, 8);
    end;
  end;
  Result := Result + Quote;
end;

end.
