(*
neuralsynththeory
Copyright (C) 2026 Joao Paulo Schwarz Schuler

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program; if not, write to the Free Software
Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
*)

// Music theory of Synth scores: note names, keys and modes, chords written as
// Roman numerals or chord names, chord tones by degree, close and led voicings;
// plus the text helpers of every Synth refusal sentence (the nearest known name,
// numbers and texts as the score's writer reads them).
// A refusal raises ESynthNotation with a sentence that does not name its place:
// the score reader adds the place.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynththeory;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}
{$Q-}{$R-}
// Float literals as Double: beside integers only (1.0 / HarmonicPos) FPC computes in Single.
{$MINFPCONSTPREC 64}

interface

uses
  Classes, SysUtils, Math;

type
  // Coded by Claude (AI).
  ESynthNotation = class(Exception);

  TSynthMode = (smMajor, smMinor, smDorian, smPhrygian, smLydian, smMixolydian);
  TSynthIntegerArray = array of integer;

  { A key: its name ("A minor"), tonic pitch class and mode. }
  // Coded by Claude (AI).
  TSynthKey = record
    Name: string;
    Tonic: integer;
    Mode: TSynthMode;
  end;

  { A chord as written (Symbol), in letters (Name), its root pitch class, its
    tones in semitones above the root (0 first, ascending, under 12), its bass. }
  // Coded by Claude (AI).
  TSynthChord = record
    Symbol: string;
    Name: string;
    Root: integer;
    Intervals: TSynthIntegerArray;
    Bass: integer;
  end;

const
  csSynthModeNames: array[TSynthMode] of string =
    ('major', 'minor', 'dorian', 'phrygian', 'lydian', 'mixolydian');
  csSynthModeSteps: array[TSynthMode, 0..6] of integer = (
    (0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10), (0, 2, 3, 5, 7, 9, 10),
    (0, 1, 3, 5, 7, 8, 10), (0, 2, 4, 6, 7, 9, 11), (0, 2, 4, 5, 7, 9, 10));

// C 0 ... B 11, with # or b (F# 6, Bb 10); Name must be a letter A-G and an optional accidental.
function SynthPitchClass(const Name: string): integer;
// A note name with its octave as a MIDI number (C4 60, A4 69); ESynthNotation otherwise.
function SynthNoteNumber(const Text: string): integer;
// A MIDI number as a note name (60 'C4'), spelled with flats or sharps.
function SynthNoteName(Midi: integer; Flats: boolean = False): string;
// A pitch class (0..11, or any integer modulo 12) as its letter name (C#, Db).
function SynthPitchName(PitchClass: integer; Flats: boolean = False): string;
// 440 * 2^((Midi - 69) / 12).
function SynthNoteHz(Midi: Double): Double;
// "A minor", "Am", "F# major", "Bb" (a bare note is major), "D dorian".
function SynthParseKey(const Text: string): TSynthKey;
// The pitch class of each degree (1 to 7) of the key's scale, at index 0..6.
function SynthKeyScale(const Key: TSynthKey): TSynthIntegerArray;
// Whether notes of this key are spelled with flats (F major, D minor, Bb...).
function SynthKeyFlats(const Key: TSynthKey): boolean;
// A Roman numeral of Key (i, VI, iv7, V7sus4, bVII, vii°) or a chord name (Am,
// Fmaj7, Dm(add9), C/E); after '/' a bass note, after a numeral also /3, /5, /7.
function SynthParseChord(const Symbol: string; const Key: TSynthKey): TSynthChord;
// Semitones above the chord's root for chord degree Degree (1 root, 3 third, 5
// fifth, 7 seventh, 9 ninth, 8 octave ...): the chord's own tone, else the key's.
function SynthDegreeInterval(const Chord: TSynthChord; const Key: TSynthKey; Degree: integer): integer;
// The chord in close position, root first, its root in Octave (MIDI numbers).
function SynthCloseVoicing(const Chord: TSynthChord; Octave: integer): TSynthIntegerArray;
// Close position with its lowest note in Octave: root position when Previous is
// empty, else the inversion whose mean pitch is nearest Previous's.
function SynthLedVoicing(const Chord: TSynthChord; Octave: integer; const Previous: TSynthIntegerArray): TSynthIntegerArray;

// Python difflib.get_close_matches(Name, Known, n=MaxCount, cutoff=0.6): best first.
function SynthClosestNames(const Name: string; const Known: array of string; MaxCount: integer): TStringArray;
// The same with n=1: '' when none.
function SynthClosestName(const Name: string; const Known: array of string): string;
// "; did you mean 'x'?" for the closest known name, else ''.
function SynthDidYouMean(const Name: string; const Known: array of string): string;
// The names joined with ', '.
function SynthJoinNames(const Names: array of string; const Separator: string = ', '): string;
// A number as the score's writer reads it: shortest digits that read back the
// same Double; WholeDot adds '.0' to a whole number (Python's repr of a float).
function SynthNumberText(Value: Double; WholeDot: boolean = False): string;
// Text in single quotes, as the original's refusals quote it.
function SynthQuoted(const Text: string): string;
// The bytes of the whitespace character at byte CharPos of UTF-8 Text, 0 for
// none (Python's str.isspace: ASCII, U+0085, U+00A0, U+1680, U+2000-200A, ...).
function SynthSpaceAt(const Text: string; CharPos: integer): integer;
// Text without leading and trailing whitespace (Python's str.strip()).
function SynthStrip(const Text: string): string;
// Whitespace-separated words (Python's str.split()).
function SynthSplitWords(const Text: string): TStringArray;
// The bytes of the UTF-8 character at byte CharPos (1 for a byte that starts none).
function SynthCharLength(const Text: string; CharPos: integer): integer;
// The 1-based character number of byte CharPos of UTF-8 Text.
function SynthCharIndex(const Text: string; CharPos: integer): integer;
// The first Count characters (code points) of UTF-8 Text.
function SynthFirstChars(const Text: string; Count: integer): string;
// A number written as text, as Python's float() reads it (digits required;
// '_' between digits; no inf or nan); a too large one gives +-Infinity.
function SynthReadNumber(const Text: string; out Value: Double): boolean;
// Whether the sign bit of Value is set (-0.0 too).
function SynthIsNegative(Value: Double): boolean;
// f"{Value:.{Digits}f}" exactly as Python writes it (half to even on the exact binary value).
function SynthFixedText(Value: Double; Digits: integer): string;
// f"{Value:g}" as Python: six significant digits, trailing zeros dropped, exponent form outside 1e-4 to 1e6.
function SynthShortText(Value: Double): string;
procedure SynthSortIntegers(var Values: TSynthIntegerArray);
// Python's floor modulo for a positive Modulus.
function SynthFloorMod(Value, Modulus: integer): integer;

var
  // '.' as decimal separator, whatever the locale.
  SynthFormatSettings: TFormatSettings;

implementation

const
  csNaturals: array['A'..'G'] of integer = (9, 11, 0, 2, 4, 5, 7);
  csSharpNames: array[0..11] of string =
    ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B');
  csFlatNames: array[0..11] of string =
    ('C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B');
  // Chord-name suffix words, longest first, as the original tries them; the
  // three non-ASCII ones (degree, half-diminished and delta signs) are added at
  // initialization from their UTF-8 bytes, so no source code page applies.
  csAsciiSuffixWords: array[0..36] of string = (
    'maj13', 'maj11', 'maj9', 'maj7', 'add#11', 'add11', 'add13', 'add9', 'add2', 'add4',
    'add6', 'sus2', 'sus4', 'dim7', 'dim', 'aug', 'min', '69', '6/9', '13', '11', '#11',
    'b13', 'b9', '#9', 'b5', '#5', 'no3', 'no5', 'sus', 'maj', 'M7', 'm', '9', '7', '6', '5');
  csRomanNumerals: array[0..13] of string =
    ('VII', 'VI', 'V', 'IV', 'III', 'II', 'I', 'vii', 'vi', 'v', 'iv', 'iii', 'ii', 'i');
  csRomanDegrees: array[0..13] of integer = (6, 5, 4, 3, 2, 1, 0, 6, 5, 4, 3, 2, 1, 0);
  csNoTone = -1;

var
  DegreeSign, HalfDimSign, DeltaSign: string;
  SuffixWords: array of string;

function SynthFloorMod(Value, Modulus: integer): integer;
begin
  Result := Value mod Modulus;
  if Result < 0 then Inc(Result, Modulus);
end;

// ----- numbers as Python writes them ---------------------------------------------------------------

// The exact decimal digits of |Value| (finite, a Double is a finite binary fraction): the point
// is after the first PointPos digits; at least one digit before it.
procedure ExactDecimal(Value: Double; out Digits: string; out PointPos: integer);
var
  Bits, Mantissa: QWord;
  Exponent, Step, DigitPos, Carry, Factor, FractionCount: integer;
  Numbers: array of byte;
begin
  Bits := PQWord(@Value)^ and QWord($7FFFFFFFFFFFFFFF);
  Exponent := Bits shr 52;
  Mantissa := Bits and ((QWord(1) shl 52) - 1);
  if Exponent = 0 then Exponent := -1074
  else
  begin
    Mantissa := Mantissa or (QWord(1) shl 52);
    Exponent := Exponent - 1075;
  end;
  Numbers := nil;
  repeat
    SetLength(Numbers, Length(Numbers) + 1);
    Numbers[High(Numbers)] := Mantissa mod 10;
    Mantissa := Mantissa div 10;
  until Mantissa = 0;
  // M * 2^E: doubled E times, or M * 5^-E over 10^-E.
  if Exponent >= 0 then Factor := 2 else Factor := 5;
  if Exponent >= 0 then FractionCount := 0 else FractionCount := -Exponent;
  for Step := 1 to Abs(Exponent) do
  begin
    Carry := 0;
    for DigitPos := 0 to High(Numbers) do
    begin
      Carry := Numbers[DigitPos] * Factor + Carry;
      Numbers[DigitPos] := Carry mod 10;
      Carry := Carry div 10;
    end;
    while Carry > 0 do
    begin
      SetLength(Numbers, Length(Numbers) + 1);
      Numbers[High(Numbers)] := Carry mod 10;
      Carry := Carry div 10;
    end;
  end;
  while Length(Numbers) <= FractionCount do
  begin
    SetLength(Numbers, Length(Numbers) + 1);
    Numbers[High(Numbers)] := 0;
  end;
  SetLength(Digits, Length(Numbers));
  for DigitPos := 0 to High(Numbers) do Digits[Length(Numbers) - DigitPos] := Chr(Ord('0') + Numbers[DigitPos]);
  PointPos := Length(Numbers) - FractionCount;
end;

// The first Keep digits of Digits rounded half to even on the exact rest; one digit longer on a carry out.
function RoundedDigits(const Digits: string; Keep: integer): string;
var
  RestPos, DigitPos: integer;
  IsUp, IsAboveHalf: boolean;
begin
  Result := Copy(Digits, 1, Keep);
  while Length(Result) < Keep do Result := Result + '0';
  if Keep >= Length(Digits) then Exit;
  IsAboveHalf := False;
  for RestPos := Keep + 2 to Length(Digits) do
    if Digits[RestPos] <> '0' then IsAboveHalf := True;
  IsUp := (Digits[Keep + 1] > '5') or ((Digits[Keep + 1] = '5') and (IsAboveHalf or
    ((Keep > 0) and Odd(Ord(Result[Keep]) - Ord('0')))));
  if not IsUp then Exit;
  DigitPos := Keep;
  while (DigitPos >= 1) and (Result[DigitPos] = '9') do
  begin
    Result[DigitPos] := '0';
    Dec(DigitPos);
  end;
  if DigitPos >= 1 then Result[DigitPos] := Succ(Result[DigitPos]) else Result := '1' + Result;
end;

function SynthIsNegative(Value: Double): boolean;
begin
  Result := PQWord(@Value)^ shr 63 = 1;
end;

function SynthFixedText(Value: Double; Digits: integer): string;
var
  Exact, Rounded: string;
  PointPos: integer;
begin
  if IsNan(Value) then Exit('nan');
  if IsInfinite(Value) then
  begin
    if Value > 0 then Exit('inf') else Exit('-inf');
  end;
  ExactDecimal(Value, Exact, PointPos);
  Rounded := RoundedDigits(Exact, PointPos + Digits);
  if Length(Rounded) > PointPos + Digits then Inc(PointPos);
  Result := Copy(Rounded, 1, PointPos);
  while (Length(Result) > 1) and (Result[1] = '0') do Delete(Result, 1, 1);
  if Digits > 0 then Result := Result + '.' + Copy(Rounded, PointPos + 1, Digits);
  if SynthIsNegative(Value) then Result := '-' + Result;
end;

function SynthShortText(Value: Double): string;
var
  Exact, Rounded, Mantissa, Fraction: string;
  PointPos, FirstPos, Keep, Exponent: integer;
begin
  if IsNan(Value) then Exit('nan');
  if IsInfinite(Value) then
  begin
    if Value > 0 then Exit('inf') else Exit('-inf');
  end;
  if Value = 0 then
  begin
    if SynthIsNegative(Value) then Exit('-0') else Exit('0');
  end;
  ExactDecimal(Value, Exact, PointPos);
  FirstPos := 1;
  while Exact[FirstPos] = '0' do Inc(FirstPos);
  Keep := FirstPos - 1 + 6;
  Rounded := RoundedDigits(Exact, Keep);
  if Length(Rounded) > Keep then Inc(PointPos);
  // A carry may move the first digit left (0999999.5 rounds to 1000000).
  FirstPos := 1;
  while Rounded[FirstPos] = '0' do Inc(FirstPos);
  Exponent := PointPos - FirstPos;
  Mantissa := Copy(Rounded, FirstPos, 6);
  while Length(Mantissa) < 6 do Mantissa := Mantissa + '0';
  if (Exponent >= -4) and (Exponent < 6) then
  begin
    if Exponent >= 0 then
    begin
      Result := Copy(Mantissa, 1, Exponent + 1);
      Fraction := Copy(Mantissa, Exponent + 2, MaxInt);
    end
    else
    begin
      Result := '0';
      Fraction := StringOfChar('0', -Exponent - 1) + Mantissa;
    end;
  end
  else
  begin
    Result := Mantissa[1];
    Fraction := Copy(Mantissa, 2, MaxInt);
  end;
  while (Fraction <> '') and (Fraction[Length(Fraction)] = '0') do Delete(Fraction, Length(Fraction), 1);
  if Fraction <> '' then Result := Result + '.' + Fraction;
  if (Exponent < -4) or (Exponent >= 6) then
  begin
    if Exponent < 0 then Result := Result + 'e-' else Result := Result + 'e+';
    if Abs(Exponent) < 10 then Result := Result + '0';
    Result := Result + IntToStr(Abs(Exponent));
  end;
  if SynthIsNegative(Value) then Result := '-' + Result;
end;

function SynthQuoted(const Text: string): string;
begin
  Result := '''' + Text + '''';
end;

function SynthJoinNames(const Names: array of string; const Separator: string): string;
var
  NamePos: integer;
begin
  Result := '';
  for NamePos := 0 to High(Names) do
  begin
    if NamePos > 0 then Result := Result + Separator;
    Result := Result + Names[NamePos];
  end;
end;

function SynthFirstChars(const Text: string; Count: integer): string;
var
  BytePos, Chars: integer;
begin
  BytePos := 1;
  Chars := 0;
  while (BytePos <= Length(Text)) and (Chars < Count) do
  begin
    Inc(BytePos, SynthCharLength(Text, BytePos));
    Inc(Chars);
  end;
  Result := Copy(Text, 1, BytePos - 1);
end;

function SynthSpaceAt(const Text: string; CharPos: integer): integer;
var
  Lead, Second, Third: byte;
begin
  Result := 0;
  if (CharPos < 1) or (CharPos > Length(Text)) then Exit;
  Lead := Ord(Text[CharPos]);
  if Lead in [9..13, 28..32] then Exit(1);
  if CharPos + 1 > Length(Text) then Exit;
  Second := Ord(Text[CharPos + 1]);
  if (Lead = $C2) and (Second in [$85, $A0]) then Exit(2);
  if CharPos + 2 > Length(Text) then Exit;
  Third := Ord(Text[CharPos + 2]);
  if ((Lead = $E1) and (Second = $9A) and (Third = $80)) or
    ((Lead = $E2) and (Second = $80) and (Third in [$80..$8A, $A8, $A9, $AF])) or
    ((Lead = $E2) and (Second = $81) and (Third = $9F)) or
    ((Lead = $E3) and (Second = $80) and (Third = $80)) then Exit(3);
end;

// The byte after the whitespace that ends at Upto (backwards from Upto).
function SpaceBefore(const Text: string; Upto: integer): integer;
var
  Back: integer;
begin
  for Back := 1 to 3 do
    if (Upto - Back + 1 >= 1) and (SynthSpaceAt(Text, Upto - Back + 1) = Back) then Exit(Back);
  Result := 0;
end;

function SynthStrip(const Text: string): string;
var
  First, Last, Size: integer;
begin
  First := 1;
  repeat
    Size := SynthSpaceAt(Text, First);
    Inc(First, Size);
  until Size = 0;
  Last := Length(Text);
  repeat
    Size := SpaceBefore(Text, Last);
    Dec(Last, Size);
  until (Size = 0) or (Last < First);
  Result := Copy(Text, First, Last - First + 1);
end;

function SynthSplitWords(const Text: string): TStringArray;
var
  CharPos, WordStart, WordCount, Size: integer;
begin
  Result := nil;
  WordCount := 0;
  CharPos := 1;
  while CharPos <= Length(Text) do
  begin
    repeat
      Size := SynthSpaceAt(Text, CharPos);
      Inc(CharPos, Size);
    until Size = 0;
    if CharPos > Length(Text) then Break;
    WordStart := CharPos;
    while (CharPos <= Length(Text)) and (SynthSpaceAt(Text, CharPos) = 0) do Inc(CharPos);
    SetLength(Result, WordCount + 1);
    Result[WordCount] := Copy(Text, WordStart, CharPos - WordStart);
    Inc(WordCount);
  end;
end;

function SynthCharLength(const Text: string; CharPos: integer): integer;
var
  Lead: byte;
  Wanted, Next: integer;
begin
  Result := 1;
  if (CharPos < 1) or (CharPos > Length(Text)) then Exit;
  Lead := Ord(Text[CharPos]);
  if Lead >= $F0 then Wanted := 4 else if Lead >= $E0 then Wanted := 3 else if Lead >= $C0 then Wanted := 2 else Wanted := 1;
  for Next := 1 to Wanted - 1 do
    if (CharPos + Next > Length(Text)) or (Ord(Text[CharPos + Next]) and $C0 <> $80) then Exit(1);
  Result := Wanted;
end;

function SynthCharIndex(const Text: string; CharPos: integer): integer;
var
  BytePos: integer;
begin
  Result := 1;
  BytePos := 1;
  while (BytePos < CharPos) and (BytePos <= Length(Text)) do
  begin
    Inc(BytePos, SynthCharLength(Text, BytePos));
    Inc(Result);
  end;
end;

function SynthReadNumber(const Text: string; out Value: Double): boolean;
var
  Written, Digits: string;
  CharPos, Magnitude, Exponent, IntDigits, LeadZeros: integer;
  Negative, Seen: boolean;

  // Digits with single '_' between them (Python); False when none.
  function ReadDigits(out Read: string): boolean;
  begin
    Read := '';
    while CharPos <= Length(Written) do
    begin
      if Written[CharPos] in ['0'..'9'] then Read := Read + Written[CharPos]
      else if (Written[CharPos] = '_') and (Read <> '') and (CharPos < Length(Written)) and (Written[CharPos + 1] in ['0'..'9']) then
      else Break;
      Inc(CharPos);
    end;
    Result := Read <> '';
  end;

var
  Whole, Fraction, ExponentDigits: string;
  ExponentNegative: boolean;
begin
  Value := 0;
  Result := False;
  Written := SynthStrip(Text);
  CharPos := 1;
  Negative := False;
  if (CharPos <= Length(Written)) and (Written[CharPos] in ['+', '-']) then
  begin
    Negative := Written[CharPos] = '-';
    Inc(CharPos);
  end;
  Seen := ReadDigits(Whole);
  Fraction := '';
  if (CharPos <= Length(Written)) and (Written[CharPos] = '.') then
  begin
    Inc(CharPos);
    if ReadDigits(Fraction) then Seen := True;
  end;
  if not Seen then Exit;
  Exponent := 0;
  if (CharPos <= Length(Written)) and (Written[CharPos] in ['e', 'E']) then
  begin
    Inc(CharPos);
    ExponentNegative := False;
    if (CharPos <= Length(Written)) and (Written[CharPos] in ['+', '-']) then
    begin
      ExponentNegative := Written[CharPos] = '-';
      Inc(CharPos);
    end;
    if not ReadDigits(ExponentDigits) then Exit;
    while (Length(ExponentDigits) > 1) and (ExponentDigits[1] = '0') do Delete(ExponentDigits, 1, 1);
    if Length(ExponentDigits) > 6 then Exponent := 999999 else Exponent := StrToInt(ExponentDigits);
    if ExponentNegative then Exponent := -Exponent;
  end;
  if CharPos <= Length(Written) then Exit;
  Result := True;
  // The value is 0.ddd x 10^Magnitude: beyond about 1e308 it is no Double.
  Digits := Whole + Fraction;
  LeadZeros := 0;
  while (LeadZeros < Length(Digits)) and (Digits[LeadZeros + 1] = '0') do Inc(LeadZeros);
  IntDigits := Length(Whole);
  Magnitude := IntDigits - LeadZeros + Exponent;
  if LeadZeros = Length(Digits) then Value := 0
  else if Magnitude >= 309 then Value := Infinity
  else if Magnitude < -330 then Value := 0
  else
  begin
    if Whole = '' then Whole := '0';
    if Fraction <> '' then Whole := Whole + '.' + Fraction;
    // A digit string too long for FPC's reader is refused as no number.
    if not TryStrToFloat(Whole + 'E' + IntToStr(Exponent), Value, SynthFormatSettings) then Exit(False);
  end;
  // The sign bit set, so that -0.0 stays negative as Python's float() keeps it.
  if Negative then PQWord(@Value)^ := PQWord(@Value)^ or (QWord(1) shl 63);
end;

procedure SynthSortIntegers(var Values: TSynthIntegerArray);
var
  OuterPos, InnerPos, Held: integer;
begin
  for OuterPos := 1 to High(Values) do
  begin
    Held := Values[OuterPos];
    InnerPos := OuterPos - 1;
    while (InnerPos >= 0) and (Values[InnerPos] > Held) do
    begin
      Values[InnerPos + 1] := Values[InnerPos];
      Dec(InnerPos);
    end;
    Values[InnerPos + 1] := Held;
  end;
end;

function SynthNumberText(Value: Double; WholeDot: boolean): string;
var
  Precision, ExponentPos, Exponent, DigitCount, ReadCode: integer;
  ReadBack: Double;
  Written, Digits, Sign: string;
begin
  if IsNan(Value) then Exit('nan');
  if IsInfinite(Value) then
  begin
    if Value > 0 then Exit('inf') else Exit('-inf');
  end;
  if Value = 0 then
  begin
    if WholeDot then Exit('0.0') else Exit('0');
  end;
  Sign := '';
  if Value < 0 then
  begin
    Sign := '-';
    Value := -Value;
  end;
  Written := '';
  for Precision := 1 to 17 do
  begin
    Str(Value:Precision + 7, Written);
    Written := Trim(Written);
    Val(Written, ReadBack, ReadCode);
    if (ReadCode = 0) and (ReadBack = Value) then Break;
  end;
  // Written is 'd.dddE+x' (Str: no locale): the digits without the point, and the exponent.
  ExponentPos := Pos('E', Written);
  Exponent := StrToInt(Copy(Written, ExponentPos + 1, MaxInt));
  Digits := StringReplace(Copy(Written, 1, ExponentPos - 1), '.', '', []);
  while (Length(Digits) > 1) and (Digits[Length(Digits)] = '0') do Delete(Digits, Length(Digits), 1);
  DigitCount := Length(Digits);
  if (Exponent >= -4) and (Exponent < 16) then
  begin
    if Exponent >= DigitCount - 1 then
    begin
      Result := Digits + StringOfChar('0', Exponent - DigitCount + 1);
      if WholeDot then Result := Result + '.0';
    end
    else if Exponent >= 0 then
      Result := Copy(Digits, 1, Exponent + 1) + '.' + Copy(Digits, Exponent + 2, MaxInt)
    else
      Result := '0.' + StringOfChar('0', -Exponent - 1) + Digits;
  end
  else
  begin
    Result := Digits[1];
    if DigitCount > 1 then Result := Result + '.' + Copy(Digits, 2, MaxInt);
    if Exponent < 0 then
      Result := Result + 'e-' + Format('%.2d', [-Exponent])
    else
      Result := Result + 'e+' + Format('%.2d', [Exponent]);
  end;
  Result := Sign + Result;
end;

// difflib.SequenceMatcher(None, A, B).ratio(): 2 M / (|A| + |B|), M the
// characters of the matching blocks found by the longest-match recursion.
function SequenceRatio(const A, B: string): Double;
var
  Prev, Cur: array of integer;

  procedure LongestMatch(ALo, AHi, BLo, BHi: integer; out BestA, BestB, BestSize: integer);
  var
    APos, BPos, RunLength: integer;
  begin
    BestA := ALo;
    BestB := BLo;
    BestSize := 0;
    FillChar(Prev[0], Length(Prev) * SizeOf(integer), 0);
    for APos := ALo to AHi - 1 do
    begin
      FillChar(Cur[0], Length(Cur) * SizeOf(integer), 0);
      for BPos := BLo to BHi - 1 do
        if A[APos + 1] = B[BPos + 1] then
        begin
          RunLength := Prev[BPos] + 1;
          Cur[BPos + 1] := RunLength;
          if RunLength > BestSize then
          begin
            BestA := APos - RunLength + 1;
            BestB := BPos - RunLength + 1;
            BestSize := RunLength;
          end;
        end;
      Move(Cur[0], Prev[0], Length(Cur) * SizeOf(integer));
    end;
  end;

  function MatchedCount(ALo, AHi, BLo, BHi: integer): integer;
  var
    BestA, BestB, BestSize: integer;
  begin
    Result := 0;
    if (ALo >= AHi) or (BLo >= BHi) then Exit;
    LongestMatch(ALo, AHi, BLo, BHi, BestA, BestB, BestSize);
    if BestSize = 0 then Exit;
    Result := BestSize + MatchedCount(ALo, BestA, BLo, BestB) +
      MatchedCount(BestA + BestSize, AHi, BestB + BestSize, BHi);
  end;

begin
  if Length(A) + Length(B) = 0 then Exit(1.0);
  SetLength(Prev, Length(B) + 1);
  SetLength(Cur, Length(B) + 1);
  Result := 2.0 * MatchedCount(0, Length(A), 0, Length(B)) / (Length(A) + Length(B));
end;

function SynthClosestNames(const Name: string; const Known: array of string; MaxCount: integer): TStringArray;
var
  KnownPos, PlacePos, FoundCount: integer;
  Score: Double;
  Scores: array of Double;
begin
  Result := nil;
  SetLength(Result, MaxCount);
  SetLength(Scores, MaxCount);
  FoundCount := 0;
  for KnownPos := 0 to High(Known) do
  begin
    Score := SequenceRatio(Known[KnownPos], Name);
    if Score < 0.6 then Continue;
    // heapq.nlargest on (score, name): a tie goes to the larger name.
    PlacePos := FoundCount;
    while (PlacePos > 0) and ((Score > Scores[PlacePos - 1]) or
      ((Score = Scores[PlacePos - 1]) and (Known[KnownPos] > Result[PlacePos - 1]))) do
    begin
      if PlacePos < MaxCount then
      begin
        Scores[PlacePos] := Scores[PlacePos - 1];
        Result[PlacePos] := Result[PlacePos - 1];
      end;
      Dec(PlacePos);
    end;
    if PlacePos >= MaxCount then Continue;
    Scores[PlacePos] := Score;
    Result[PlacePos] := Known[KnownPos];
    if FoundCount < MaxCount then Inc(FoundCount);
  end;
  SetLength(Result, FoundCount);
end;

function SynthClosestName(const Name: string; const Known: array of string): string;
var
  Closest: TStringArray;
begin
  Closest := SynthClosestNames(Name, Known, 1);
  if Length(Closest) = 0 then Result := '' else Result := Closest[0];
end;

function SynthDidYouMean(const Name: string; const Known: array of string): string;
var
  Closest: string;
begin
  Closest := SynthClosestName(Name, Known);
  if Closest = '' then Result := '' else Result := '; did you mean ' + SynthQuoted(Closest) + '?';
end;

function SynthPitchClass(const Name: string): integer;
begin
  Result := csNaturals[Name[1]];
  if Length(Name) > 1 then
  begin
    if Name[2] = '#' then Inc(Result) else if Name[2] = 'b' then Dec(Result);
  end;
  Result := SynthFloorMod(Result, 12);
end;

// Length of the pitch (^([A-G])([#b]?)) at the start of Text, 0 when none.
function PitchLength(const Text: string): integer;
begin
  Result := 0;
  if (Length(Text) >= 1) and (Text[1] in ['A'..'G']) then
  begin
    Result := 1;
    if (Length(Text) >= 2) and (Text[2] in ['#', 'b']) then Result := 2;
  end;
end;

function SynthNoteNumber(const Text: string): integer;
var
  Written: string;
  Letters: integer;
begin
  Written := SynthStrip(Text);
  Letters := PitchLength(Written);
  if (Letters = 0) or (Length(Written) <> Letters + 1) or not (Written[Letters + 1] in ['0'..'9']) then
    raise ESynthNotation.Create(SynthQuoted(Text) + ' is not a note: write a capital letter, an optional # or b and an octave, ' +
      'e.g. A4, C#5, Bb3 (C4 is middle C)');
  Result := 12 * (Ord(Written[Letters + 1]) - Ord('0') + 1) + csNaturals[Written[1]];
  if Letters = 2 then
  begin
    if Written[2] = '#' then Inc(Result) else Dec(Result);
  end;
end;

function SynthNoteName(Midi: integer; Flats: boolean): string;
begin
  Result := SynthPitchName(Midi, Flats) + IntToStr(Floor(Midi / 12) - 1);
end;

function SynthPitchName(PitchClass: integer; Flats: boolean): string;
begin
  if Flats then Result := csFlatNames[SynthFloorMod(PitchClass, 12)] else Result := csSharpNames[SynthFloorMod(PitchClass, 12)];
end;

function SynthNoteHz(Midi: Double): Double;
begin
  Result := 440.0 * Power(2, (Midi - 69) / 12);
end;

function ModeNames: TStringArray;
var
  Mode: TSynthMode;
begin
  Result := nil;
  SetLength(Result, Ord(High(TSynthMode)) + 1);
  for Mode := Low(TSynthMode) to High(TSynthMode) do Result[Ord(Mode)] := csSynthModeNames[Mode];
end;

function SynthParseKey(const Text: string): TSynthKey;
var
  Words: TStringArray;
  TonicText, Rest, ModeText, Guess: string;
  Letters: integer;
  Mode: TSynthMode;
  Found: boolean;
begin
  Words := SynthSplitWords(StringReplace(Text, '-', ' ', [rfReplaceAll]));
  if (Length(Words) = 0) or (PitchLength(Words[0]) = 0) or (Length(Words) > 2) then
    raise ESynthNotation.Create('key ' + SynthQuoted(Text) + ': write a note and a mode, e.g. ''A minor'', ''F# major'', ''Bb'', ''Em'', ' +
      '''D dorian'' (modes: ' + SynthJoinNames(ModeNames) + ')');
  Letters := PitchLength(Words[0]);
  TonicText := Copy(Words[0], 1, Letters);
  Rest := Copy(Words[0], Letters + 1, MaxInt);
  if ((Rest <> '') and (Rest <> 'm')) or ((Rest = 'm') and (Length(Words) > 1)) then
    raise ESynthNotation.Create('key ' + SynthQuoted(Text) + ': write a note and a mode, e.g. ''A minor'', ''F# major'', ''Bb'', ''Em'', ''D dorian''');
  if Rest = 'm' then ModeText := 'minor'
  else if Length(Words) > 1 then ModeText := LowerCase(Words[1])
  else ModeText := 'major';
  if ModeText = 'maj' then ModeText := 'major'
  else if (ModeText = 'min') or (ModeText = 'aeolian') then ModeText := 'minor'
  else if ModeText = 'ionian' then ModeText := 'major';
  Found := False;
  Mode := smMajor;
  for Mode := Low(TSynthMode) to High(TSynthMode) do
    if csSynthModeNames[Mode] = ModeText then
    begin
      Found := True;
      Break;
    end;
  if not Found then
  begin
    Guess := SynthClosestName(ModeText, ModeNames);
    if Guess <> '' then Guess := '; did you mean ' + SynthQuoted(TonicText + ' ' + Guess) + '?';
    raise ESynthNotation.Create('key ' + SynthQuoted(Text) + ': unknown mode ' + SynthQuoted(Words[High(Words)]) + Guess +
      ' (modes: ' + SynthJoinNames(ModeNames) + ')');
  end;
  Result.Name := TonicText + ' ' + ModeText;
  Result.Tonic := SynthPitchClass(TonicText);
  Result.Mode := Mode;
end;

function SynthKeyScale(const Key: TSynthKey): TSynthIntegerArray;
var
  DegreePos: integer;
begin
  Result := nil;
  SetLength(Result, 7);
  for DegreePos := 0 to 6 do
    Result[DegreePos] := (Key.Tonic + csSynthModeSteps[Key.Mode, DegreePos]) mod 12;
end;

function SynthKeyFlats(const Key: TSynthKey): boolean;
const
  csFlatOffsets: array[TSynthMode] of integer = (0, 3, -2, -4, -5, -7);
var
  Shifted: integer;
  FirstWord: TStringArray;
begin
  Shifted := SynthFloorMod(Key.Tonic + csFlatOffsets[Key.Mode], 12);
  FirstWord := SynthSplitWords(Key.Name);
  Result := (Shifted in [5, 10, 3, 8, 1, 6]) or ((Length(FirstWord) > 0) and (Pos('b', FirstWord[0]) > 0));
end;

function StartsWith(const Text, Prefix: string): boolean;
begin
  Result := Copy(Text, 1, Length(Prefix)) = Prefix;
end;

// The tones a chord suffix gives (Minor: a lower-case numeral's triad); Quoted
// is the chord as written, for the refusal.
function SuffixTones(const Text: string; Minor: boolean; const Quoted: string): TSynthIntegerArray;
var
  Third, Fifth, Seventh, WordPos, Tone: integer;
  Extra: array[0..11] of boolean;
  Rest, Word: string;
  IsDim, IsFirst: boolean;

  procedure AddExtra(Interval: integer);
  begin
    Extra[Interval] := True;
  end;

begin
  if Minor then Third := 3 else Third := 4;
  Fifth := 7;
  Seventh := csNoTone;
  FillChar(Extra, SizeOf(Extra), 0);
  IsDim := False;
  Rest := StringReplace(StringReplace(StringReplace(StringReplace(Text, '(', '', [rfReplaceAll]), ')', '', [rfReplaceAll]),
    ',', '', [rfReplaceAll]), ' ', '', [rfReplaceAll]);
  IsFirst := True;
  while Rest <> '' do
  begin
    Word := '';
    for WordPos := 0 to High(SuffixWords) do
      if StartsWith(Rest, SuffixWords[WordPos]) then
      begin
        Word := SuffixWords[WordPos];
        Break;
      end;
    if (Word = '') or ((Word = 'm') and not IsFirst) then
      raise ESynthNotation.Create(Quoted + ': cannot read ' + SynthQuoted(Rest) + ' in the chord: use m, maj7, m7, 7, 6, 9, add9, ' +
        'sus2, sus4, 7sus4, dim, m7b5, aug, #11, b9 (e.g. Am7, Fmaj7, Dm(add9), G7sus4, Bdim; Roman numerals: i, VI, iv7, V7, bVII, vii' +
        DegreeSign + ')');
    Delete(Rest, 1, Length(Word));
    if (Word = 'm') or (Word = 'min') then
    begin
      if not IsFirst then
        raise ESynthNotation.Create(Quoted + ': ''m'' (minor) must come right after the chord''s root');
      Third := 3;
    end
    else if (Word = 'dim') or (Word = DegreeSign) then
    begin
      Third := 3; Fifth := 6; IsDim := True;
    end
    else if (Word = 'dim7') or (Word = DegreeSign + '7') then
    begin
      Third := 3; Fifth := 6; Seventh := 9; IsDim := True;
    end
    else if (Word = HalfDimSign) or (Word = HalfDimSign + '7') then
    begin
      Third := 3; Fifth := 6; Seventh := 10;
    end
    else if (Word = 'aug') or (Word = '+') then
    begin
      Third := 4; Fifth := 8;
    end
    else if Word = 'maj' then
    else if (Word = 'maj7') or (Word = 'M7') or (Word = DeltaSign) then
      Seventh := 11
    else if (Word = 'maj9') or (Word = 'maj11') or (Word = 'maj13') then
    begin
      Seventh := 11;
      AddExtra(2);
      if Word = 'maj11' then AddExtra(5);
      if Word = 'maj13' then AddExtra(9);
    end
    else if Word = '7' then
    begin
      if IsDim then Seventh := 9 else Seventh := 10;
    end
    else if (Word = '9') or (Word = '11') or (Word = '13') then
    begin
      if Seventh = csNoTone then Seventh := 10;
      AddExtra(2);
      if Word = '11' then AddExtra(5);
      if Word = '13' then AddExtra(9);
    end
    else if Word = '6' then AddExtra(9)
    else if (Word = '69') or (Word = '6/9') then
    begin
      AddExtra(9); AddExtra(2);
    end
    else if Word = '5' then Third := csNoTone
    else if Word = 'sus2' then Third := 2
    else if (Word = 'sus4') or (Word = 'sus') then Third := 5
    else if (Word = 'add9') or (Word = 'add2') then AddExtra(2)
    else if (Word = 'add11') or (Word = 'add4') then AddExtra(5)
    else if (Word = 'add13') or (Word = 'add6') then AddExtra(9)
    else if (Word = 'add#11') or (Word = '#11') then AddExtra(6)
    else if Word = 'b9' then AddExtra(1)
    else if Word = '#9' then AddExtra(3)
    else if Word = 'b13' then AddExtra(8)
    else if Word = 'b5' then Fifth := 6
    else if Word = '#5' then Fifth := 8
    else if Word = 'no3' then Third := csNoTone
    else if Word = 'no5' then Fifth := csNoTone;
    IsFirst := False;
  end;
  Extra[0] := True;
  if Third <> csNoTone then Extra[Third] := True;
  if Fifth <> csNoTone then Extra[Fifth] := True;
  if Seventh <> csNoTone then Extra[Seventh] := True;
  Result := nil;
  for Tone := 0 to 11 do
    if Extra[Tone] then
    begin
      SetLength(Result, Length(Result) + 1);
      Result[High(Result)] := Tone;
    end;
end;

function HasTone(const Tones: TSynthIntegerArray; Tone: integer): boolean;
var
  TonePos: integer;
begin
  Result := False;
  for TonePos := 0 to High(Tones) do
    if Tones[TonePos] = Tone then Exit(True);
end;

function SynthParseChord(const Symbol: string; const Key: TSynthKey): TSynthChord;
const
  csSlashThird: array[0..3] of integer = (4, 3, 5, 2);
  csSlashFifth: array[0..2] of integer = (7, 6, 8);
  csSlashSeventh: array[0..2] of integer = (10, 11, 9);
var
  Text, Body, Slash, Numeral, Suffix, Quoted: string;
  SlashPos, NumeralPos, Letters, Accidental, Found, WantedPos: integer;
  IsRoman, HasSlash, Flats, IsLowerNumeral: boolean;
  Wanted: array of integer;
  Scale: TSynthIntegerArray;
begin
  Text := SynthStrip(Symbol);
  Quoted := SynthQuoted(Text);
  Body := Text;
  Slash := '';
  HasSlash := False;
  if (Pos('/', Text) > 0) and not ((Length(Text) >= 3) and (Copy(Text, Length(Text) - 2, 3) = '6/9')) then
  begin
    SlashPos := Length(Text);
    while Text[SlashPos] <> '/' do Dec(SlashPos);
    Body := Copy(Text, 1, SlashPos - 1);
    Slash := Copy(Text, SlashPos + 1, MaxInt);
    HasSlash := True;
  end;
  // ^([b#]?)(VII|VI|V|IV|III|II|I|vii|vi|v|iv|iii|ii|i), the alternatives in order.
  Accidental := 0;
  Letters := 0;
  if (Body <> '') and (Body[1] in ['b', '#']) then
  begin
    if Body[1] = 'b' then Accidental := -1 else Accidental := 1;
    Letters := 1;
  end;
  IsRoman := False;
  Numeral := '';
  for NumeralPos := 0 to High(csRomanNumerals) do
    if StartsWith(Copy(Body, Letters + 1, MaxInt), csRomanNumerals[NumeralPos]) then
    begin
      IsRoman := True;
      Numeral := csRomanNumerals[NumeralPos];
      Break;
    end;
  Result.Symbol := Text;
  Flats := False;
  if IsRoman then
  begin
    Scale := SynthKeyScale(Key);
    Result.Root := SynthFloorMod(Scale[csRomanDegrees[NumeralPos]] + Accidental, 12);
    Suffix := Copy(Body, Letters + Length(Numeral) + 1, MaxInt);
    if StartsWith(Suffix, 'm') and not StartsWith(Suffix, 'maj') then
      raise ESynthNotation.Create(Quoted + ': a Roman numeral shows minor by lower case (vi, not VIm)');
    IsLowerNumeral := Numeral[1] in ['i', 'v'];
    Result.Intervals := SuffixTones(Suffix, IsLowerNumeral, Quoted);
    Flats := SynthKeyFlats(Key) or (Accidental = -1);
    if Flats then Result.Name := csFlatNames[Result.Root] else Result.Name := csSharpNames[Result.Root];
    if IsLowerNumeral and not (StartsWith(Suffix, DegreeSign) or StartsWith(Suffix, HalfDimSign) or StartsWith(Suffix, 'dim')) then
      Result.Name := Result.Name + 'm';
    Result.Name := Result.Name + Suffix;
  end
  else
  begin
    Letters := PitchLength(Body);
    if Letters = 0 then
      raise ESynthNotation.Create(Quoted + ' is not a chord: write a Roman numeral of the key (i, VI, iv7, V, bVII) or a chord name ' +
        '(Am, F, Cmaj7, G7sus4, Dm(add9), C/E)');
    Result.Root := SynthPitchClass(Copy(Body, 1, Letters));
    Result.Intervals := SuffixTones(Copy(Body, Letters + 1, MaxInt), False, Quoted);
    Flats := Pos('b', Copy(Body, 1, Letters)) > 0;
    Result.Name := Body;
  end;
  Result.Bass := Result.Root;
  if HasSlash then
  begin
    if IsRoman and ((Slash = '3') or (Slash = '5') or (Slash = '7')) then
    begin
      if Slash = '3' then
      begin
        SetLength(Wanted, Length(csSlashThird));
        for WantedPos := 0 to High(csSlashThird) do Wanted[WantedPos] := csSlashThird[WantedPos];
      end
      else if Slash = '5' then
      begin
        SetLength(Wanted, Length(csSlashFifth));
        for WantedPos := 0 to High(csSlashFifth) do Wanted[WantedPos] := csSlashFifth[WantedPos];
      end
      else
      begin
        SetLength(Wanted, Length(csSlashSeventh));
        for WantedPos := 0 to High(csSlashSeventh) do Wanted[WantedPos] := csSlashSeventh[WantedPos];
      end;
      Found := csNoTone;
      for WantedPos := 0 to High(Wanted) do
        if HasTone(Result.Intervals, Wanted[WantedPos]) then
        begin
          Found := Wanted[WantedPos];
          Break;
        end;
      if Found = csNoTone then
      begin
        // The original writes "3th"; ours "3rd".
        if Slash = '3' then Slash := '3rd' else Slash := Slash + 'th';
        raise ESynthNotation.Create(Quoted + ': the chord has no ' + Slash + ' to put in the bass');
      end;
      Result.Bass := (Result.Root + Found) mod 12;
      if Flats then Result.Name := Result.Name + '/' + csFlatNames[Result.Bass]
      else Result.Name := Result.Name + '/' + csSharpNames[Result.Bass];
    end
    else if (PitchLength(Slash) > 0) and (PitchLength(Slash) = Length(Slash)) then
    begin
      Result.Bass := SynthPitchClass(Slash);
      if IsRoman then Result.Name := Result.Name + '/' + Slash;
    end
    else
      raise ESynthNotation.Create(Quoted + ': after ''/'' write the bass note (C/E, Am/G; after a numeral also /3, /5, /7)');
  end;
end;

function SynthDegreeInterval(const Chord: TSynthChord; const Key: TSynthKey; Degree: integer): integer;
const
  // Which semitones above the root can play each chord degree, in order of preference.
  csDegreeTones: array[1..7, 0..2] of integer = (
    (0, csNoTone, csNoTone), (2, 1, csNoTone), (4, 3, csNoTone), (5, 6, csNoTone),
    (7, 6, 8), (9, 8, csNoTone), (10, 11, 9));
  csDegreeDefault: array[1..7] of integer = (0, 2, 4, 5, 7, 9, 10);
var
  OctaveCount, BaseDegree, Fifth, Third, TonePos, Tone, ScalePos: integer;
  Candidates: array of integer;
  ScaleTones: array[0..11] of boolean;
  Scale: TSynthIntegerArray;

  function FirstTone(DegreeOf: integer): integer;
  var
    CandidatePos: integer;
  begin
    Result := csNoTone;
    for CandidatePos := 0 to 2 do
      if (csDegreeTones[DegreeOf, CandidatePos] <> csNoTone) and HasTone(Chord.Intervals, csDegreeTones[DegreeOf, CandidatePos]) then
        Exit(csDegreeTones[DegreeOf, CandidatePos]);
  end;

  procedure AddCandidate(Interval: integer);
  begin
    SetLength(Candidates, Length(Candidates) + 1);
    Candidates[High(Candidates)] := Interval;
  end;

begin
  OctaveCount := Floor((Degree - 1) / 7);
  BaseDegree := (Degree - 1) - 7 * OctaveCount + 1;
  Fifth := FirstTone(5);
  Third := FirstTone(3);
  Candidates := nil;
  for TonePos := 0 to 2 do
  begin
    Tone := csDegreeTones[BaseDegree, TonePos];
    if (Tone <> csNoTone) and HasTone(Chord.Intervals, Tone) and
      (((Tone <> Fifth) and (Tone <> Third)) or (BaseDegree in [3, 5])) then
      AddCandidate(Tone);
  end;
  if (BaseDegree = 3) and (Length(Candidates) = 0) then
  begin
    if HasTone(Chord.Intervals, 5) then AddCandidate(5);
    if HasTone(Chord.Intervals, 2) then AddCandidate(2);
  end;
  if (BaseDegree = 7) and (Fifth <> 6) then
  begin
    TonePos := 0;
    while TonePos < Length(Candidates) do
      if Candidates[TonePos] = 9 then Delete(Candidates, TonePos, 1) else Inc(TonePos);
  end;
  if Length(Candidates) > 0 then
    Result := Candidates[0]
  else
  begin
    FillChar(ScaleTones, SizeOf(ScaleTones), 0);
    Scale := SynthKeyScale(Key);
    for ScalePos := 0 to 6 do ScaleTones[SynthFloorMod(Scale[ScalePos] - Chord.Root, 12)] := True;
    Result := csDegreeDefault[BaseDegree];
    for TonePos := 0 to 2 do
    begin
      Tone := csDegreeTones[BaseDegree, TonePos];
      if (Tone <> csNoTone) and ScaleTones[Tone] then
      begin
        Result := Tone;
        Break;
      end;
    end;
  end;
  Result := Result + 12 * OctaveCount;
end;

function SynthCloseVoicing(const Chord: TSynthChord; Octave: integer): TSynthIntegerArray;
var
  TonePos: integer;
begin
  Result := nil;
  SetLength(Result, Length(Chord.Intervals));
  for TonePos := 0 to High(Chord.Intervals) do
    Result[TonePos] := 12 * (Octave + 1) + Chord.Root + Chord.Intervals[TonePos];
end;

function MeanPitch(const Notes: TSynthIntegerArray): Double;
var
  NotePos: integer;
  Total: Int64;
begin
  Total := 0;
  for NotePos := 0 to High(Notes) do Inc(Total, Notes[NotePos]);
  Result := Total / Length(Notes);
end;

function SynthLedVoicing(const Chord: TSynthChord; Octave: integer; const Previous: TSynthIntegerArray): TSynthIntegerArray;
var
  Target: Double;
  Inversion, ToneCount, TonePos, Low, Rotated: integer;
  Notes: TSynthIntegerArray;
  HasBest: boolean;
begin
  if Length(Previous) = 0 then Exit(SynthCloseVoicing(Chord, Octave));
  Target := MeanPitch(Previous);
  Result := nil;
  HasBest := False;
  ToneCount := Length(Chord.Intervals);
  for Inversion := 0 to ToneCount - 1 do
  begin
    Notes := nil;
    SetLength(Notes, ToneCount);
    Low := 12 * (Octave + 1) + (Chord.Root + Chord.Intervals[Inversion]) mod 12;
    for TonePos := 0 to ToneCount - 1 do
    begin
      if Inversion + TonePos < ToneCount then
        Rotated := Chord.Intervals[Inversion + TonePos]
      else
        Rotated := Chord.Intervals[Inversion + TonePos - ToneCount] + 12;
      Notes[TonePos] := Low + Rotated - Chord.Intervals[Inversion];
    end;
    if not HasBest or (Abs(MeanPitch(Notes) - Target) < Abs(MeanPitch(Result) - Target) - 1e-9) then
    begin
      Result := Notes;
      HasBest := True;
    end;
  end;
end;

procedure AddSuffixWords;
var
  WordPos: integer;
begin
  DegreeSign := Chr($C2) + Chr($B0);
  HalfDimSign := Chr($C3) + Chr($B8);
  DeltaSign := Chr($CE) + Chr($94);
  SetLength(SuffixWords, Length(csAsciiSuffixWords) + 6);
  for WordPos := 0 to High(csAsciiSuffixWords) do SuffixWords[WordPos] := csAsciiSuffixWords[WordPos];
  SuffixWords[37] := DegreeSign + '7';
  SuffixWords[38] := DegreeSign;
  SuffixWords[39] := HalfDimSign + '7';
  SuffixWords[40] := HalfDimSign;
  SuffixWords[41] := '+';
  SuffixWords[42] := DeltaSign;
end;

initialization
  AddSuffixWords;
  SynthFormatSettings := DefaultFormatSettings;
  SynthFormatSettings.DecimalSeparator := '.';
  SynthFormatSettings.ThousandSeparator := #0;
end.
