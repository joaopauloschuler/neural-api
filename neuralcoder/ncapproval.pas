unit ncapproval;

(*
ncapproval: asks the user, with one key press, whether an action of the model
may run. The behaviour and the wording follow beyond-python-smolagents (bpsa).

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
  ncbackend;

const
  csAutoApproveVariable = 'NEURALCODER_AUTO_APPROVE';
  csNoTerminalAdvice = 'To run without asking, use --auto-approve on or set ' +
    csAutoApproveVariable + '=on.';
  csPreviewLines = 5;
  csPreviewCharacters = 4000; // counted as displayed, control characters escaped
  csCtrlC = #3;

type
  TNCSwitch = (nswUnset, nswOff, nswOn);

  // Where the answer to the approval question is read from.
  TNCKeySource = (
    nksNone,     // nobody can answer
    nksStdin,
    nksTerminal  // /dev/tty, for example when the task was piped into stdin
  );

  // Decides whether an action of the model may run, asking the user unless
  // AutoApprove is set.
  // Coded by Claude (AI).
  TNCApproval = class(TObject)
  private
    FOnText: TNCTextEvent;
    FAutoApprove: boolean;
    FUseStyles: boolean;
    function Styled(const S, StyleCode: string): string;
    procedure PrintLine(const S: string);
  protected
    // Waits for one key, in lower case; false when no key can be read.
    function ReadKey(out Key: string): boolean; virtual;
  public
    // OnText receives the question. UseStyles allows colors and reverse video.
    constructor Create(OnText: TNCTextEvent; UseStyles: boolean);
    // TagType is the tag name without brackets ('runcode'). WriteTarget is the
    // resolved path of a tag that writes a file; '' shows no target line.
    function Approved(const TagType, Content: string;
      const WriteTarget: string = ''): boolean; virtual;
    property AutoApprove: boolean read FAutoApprove write FAutoApprove;
  end;

  // Marks the control characters of streamed text for the terminal: as
  // MarkControlCharacters does for whole text, but CR LF is a plain line break.
  // Coded by Claude (AI).
  TNCTextMarker = class(TObject)
  private
    FOnText: TNCTextEvent;
    FUseStyles: boolean;
    FHeld: string; // a CR or a part of a UTF-8 character, until the next chunk
    procedure Show(const S: string);
  public
    // OnText receives the marked text.
    constructor Create(OnText: TNCTextEvent; UseStyles: boolean);
    procedure Add(const Chunk: string);
    // Shows what is held; call it before other text goes to the terminal.
    procedure Finish();
  end;

function HandleIsTerminal(Handle: THandle): boolean;
// True when stdout is a terminal that understands ANSI styles.
function OutputShowsStyles(): boolean;

// CommandLineValue wins, then the value of csAutoApproveVariable, else off.
// Warning is not empty when EnvironmentValue is ignored as invalid.
function ResolveAutoApprove(CommandLineValue: TNCSwitch;
  const EnvironmentValue: string; out Warning: string): boolean;

// Whether text of the model and of commands is marked on stdout.
function ModelTextIsMarked(StdoutIsTerminal, AutoApprove: boolean): boolean;

function ChooseKeySource(StdinIsTerminal, StdoutIsTerminal,
  TerminalCanBeOpened: boolean): TNCKeySource;
// ChooseKeySource for the terminals of this process.
function ApprovalKeySource(): TNCKeySource;

// S with control and invisible format characters as hexadecimal escapes, in
// reverse video when UseStyles; a line break follows each lone CR.
function MarkControlCharacters(const S: string; UseStyles: boolean): string;
function ControlCharacterCount(const S: string): integer;
// The marked start of Content. HiddenNotice is empty when nothing is hidden.
function ApprovalPreview(const Content: string; UseStyles: boolean;
  out HiddenNotice: string): string;

implementation

uses
  {$IFDEF UNIX}BaseUnix, termio,{$ENDIF}
  {$IFDEF WINDOWS}Windows,{$ENDIF}
  SysUtils, StrUtils, neuralhftokenizer, nccommand;

const
  csHeaderStyle = '1;33';
  csQuestionStyle = '1;36';
  csWarningStyle = '33';
  csDimStyle = '2';
  csReverseOn = #27'[7m';
  csReverseOff = #27'[27m';
  csFrameWidth = 50;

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

// The escape that stands for the character at Position, '' when it is shown as
// it is; advances Position past the character.
function NextDisplayEscape(const S: string; var Position: integer): string;
var
  CharStart, BytePos: integer;
  CodePoint: cardinal;
begin
  Result := '';
  CharStart := Position;
  CodePoint := NextCodePoint(S, Position);
  if CodePointToUTF8(CodePoint) <> Copy(S, CharStart, Position - CharStart) then
    // Not valid UTF-8: every byte is shown.
    for BytePos := CharStart to Position - 1 do
      Result := Result + '\x' + LowerCase(IntToHex(Ord(S[BytePos]), 2))
  else if (CodePoint = 9) or (CodePoint = 10) then exit
  else if (CodePoint < 32) or ((CodePoint >= $7F) and (CodePoint < $A0)) then
    Result := '\x' + LowerCase(IntToHex(CodePoint, 2))
  else if IsFormatCharacter(CodePoint) then
  begin
    if CodePoint <= $FFFF then
      Result := '\u' + LowerCase(IntToHex(CodePoint, 4))
    else Result := '\U' + LowerCase(IntToHex(CodePoint, 8));
  end;
end;

// A CR with a character after it other than LF.
function IsLoneCarriageReturn(const S: string; BytePos: integer): boolean;
begin
  Result := (S[BytePos] = #13) and (BytePos < Length(S)) and
    (S[BytePos + 1] <> #10);
end;

// True for LF and for a CR that is not the first half of a CR LF pair.
function EndsLine(const S: string; BytePos: integer): boolean;
begin
  Result := (S[BytePos] = #10) or ((S[BytePos] = #13) and
    ((BytePos = Length(S)) or (S[BytePos + 1] <> #10)));
end;

function MarkControlCharacters(const S: string; UseStyles: boolean): string;
var
  Position, CharStart: integer;
  Escaped: string;
  InReverse: boolean;

  procedure SetReverse(Reverse: boolean);
  begin
    if not UseStyles or (Reverse = InReverse) then exit;
    if Reverse then Result := Result + csReverseOn
    else Result := Result + csReverseOff;
    InReverse := Reverse;
  end;

begin
  Result := '';
  InReverse := false;
  Position := 1;
  while Position <= Length(S) do
  begin
    CharStart := Position;
    Escaped := NextDisplayEscape(S, Position);
    SetReverse(Escaped <> '');
    if Escaped = '' then
      Result := Result + Copy(S, CharStart, Position - CharStart)
    else Result := Result + Escaped;
    if IsLoneCarriageReturn(S, CharStart) then
    begin
      SetReverse(false);
      Result := Result + LineEnding;
    end;
  end;
  SetReverse(false);
end;

// How many bytes at the end of S need the text after them to be shown: a CR, or
// a UTF-8 character that is not complete.
function UnsettledTailLength(const S: string): integer;
var
  TailLength: integer;
  TailByte: byte;
begin
  Result := 0;
  if AnsiEndsStr(#13, S) then exit(1);
  for TailLength := 1 to 3 do
  begin
    if TailLength > Length(S) then exit;
    TailByte := Ord(S[Length(S) - TailLength + 1]);
    if (TailByte and $C0) = $80 then continue;
    if ((TailByte >= $C0) and (TailLength < 2)) or
      ((TailByte >= $E0) and (TailLength < 3)) or (TailByte >= $F0) then
      Result := TailLength;
    exit;
  end;
end;

function ControlCharacterCount(const S: string): integer;
var
  Position: integer;
begin
  Result := 0;
  Position := 1;
  while Position <= Length(S) do
    if NextDisplayEscape(S, Position) <> '' then Inc(Result);
end;

function Plural(Count: integer; const SingularNoun: string): string;
begin
  Result := Format('%.0n %s', [Count * 1.0, SingularNoun]);
  if Count <> 1 then Result := Result + 's';
end;

// How many leading bytes of S fit in MaxCharacters once escaped.
function BytesWithinDisplayedLimit(const S: string; MaxCharacters: integer): integer;
var
  Position, DisplayedCharacters: integer;
  Escaped: string;
begin
  Result := 0;
  DisplayedCharacters := 0;
  Position := 1;
  while Position <= Length(S) do
  begin
    Escaped := NextDisplayEscape(S, Position);
    if Escaped = '' then Inc(DisplayedCharacters)
    else Inc(DisplayedCharacters, Length(Escaped));
    if IsLoneCarriageReturn(S, Result + 1) then Inc(DisplayedCharacters);
    if DisplayedCharacters > MaxCharacters then exit;
    Result := Position - 1;
  end;
end;

// How many leading bytes of S hold MaxLines lines, without the last LF.
function BytesWithinLines(const S: string; MaxLines: integer): integer;
var
  BytePos, LineCount: integer;
begin
  LineCount := 0;
  for BytePos := 1 to Length(S) do
    if EndsLine(S, BytePos) then
    begin
      Inc(LineCount);
      if LineCount = MaxLines then
      begin
        if S[BytePos] = #10 then exit(BytePos - 1);
        exit(BytePos);
      end;
    end;
  Result := Length(S);
end;

function ApprovalPreview(const Content: string; UseStyles: boolean;
  out HiddenNotice: string): string;
var
  Shown, Hidden: string;
  BytePos, HiddenLines: integer;
  IsCutAtLineEnd: boolean;
begin
  HiddenNotice := '';
  Shown := Copy(Content, 1, BytesWithinDisplayedLimit(Content, csPreviewCharacters));
  SetLength(Shown, BytesWithinLines(Shown, csPreviewLines));
  Hidden := Copy(Content, Length(Shown) + 1, MaxInt);
  IsCutAtLineEnd := AnsiStartsStr(#10, Hidden) or AnsiEndsStr(#13, Shown);
  if AnsiStartsStr(#10, Hidden) then Delete(Hidden, 1, 1);
  Result := MarkControlCharacters(Shown, UseStyles);
  if Hidden = '' then exit;
  HiddenLines := 0;
  for BytePos := 1 to Length(Hidden) do
    if EndsLine(Hidden, BytePos) then Inc(HiddenLines);
  if not (Hidden[Length(Hidden)] in [#10, #13]) then Inc(HiddenLines);
  if not IsCutAtLineEnd then
  begin
    Dec(HiddenLines);
    HiddenNotice := 'the line above is cut here; ';
  end;
  HiddenNotice := '... (' + HiddenNotice + 'hidden: ' +
    Plural(CodePointCount(Hidden), 'character') + ', ' +
    Plural(HiddenLines, 'more line') + ', press ''f'' to see full content)';
end;

function ControlCharacterNotice(const Content: string; UseStyles: boolean): string;
var
  RealCharacters: integer;
begin
  Result := '';
  RealCharacters := ControlCharacterCount(Content);
  if RealCharacters = 0 then exit;
  Result := 'Note: the whole content holds ' +
    Plural(RealCharacters, 'real control or format character') +
    ', including any not shown. Those shown marked (in reverse video) are' +
    ' real characters, not typed text.';
  if not UseStyles then
    Result := Result + ' This output cannot show the marking, so here they' +
      ' look the same as typed text.';
end;

// Path on one line, escaped; three or more blanks in a row become their count,
// so that padding cannot spread the path over rows.
function OneLinePath(const Path: string): string;
var
  Position, CharStart, BlankCount: integer;
  Escaped, Blanks: string;

  procedure EndBlanks();
  begin
    if BlankCount >= 3 then
      Blanks := '[' + Plural(BlankCount, 'whitespace character') + ']';
    Result := Result + Blanks;
    Blanks := '';
    BlankCount := 0;
  end;

  function IsBlank(CodePoint: cardinal): boolean;
  begin
    case CodePoint of
      9, 32, $A0, $1680, $2000..$200A, $202F, $205F, $3000: Result := true;
    else Result := false;
    end;
  end;

begin
  Result := '';
  Blanks := '';
  BlankCount := 0;
  Position := 1;
  while Position <= Length(Path) do
  begin
    CharStart := Position;
    Escaped := NextDisplayEscape(Path, Position);
    if Path[CharStart] = #10 then Escaped := '\x0a';
    if Escaped = '' then
    begin
      Escaped := Copy(Path, CharStart, Position - CharStart);
      if IsBlank(NextCodePoint(Path, CharStart)) then
      begin
        Inc(BlankCount);
        Blanks := Blanks + Escaped;
        continue;
      end;
    end;
    EndBlanks();
    Result := Result + Escaped;
  end;
  EndBlanks();
end;

function ResolveAutoApprove(CommandLineValue: TNCSwitch;
  const EnvironmentValue: string; out Warning: string): boolean;
begin
  Warning := '';
  if CommandLineValue <> nswUnset then exit(CommandLineValue = nswOn);
  case LowerCase(Trim(EnvironmentValue)) of
    '1', 'true', 'yes', 'on': Result := true;
    '0', 'false', 'no', 'off', '': Result := false;
  else
    Result := false;
    Warning := 'Ignoring ' + csAutoApproveVariable + '=''' +
      MarkControlCharacters(EnvironmentValue, false) +
      ''': expected 1, true, yes, on, 0, false, no or off.';
  end;
end;

function HandleIsTerminal(Handle: THandle): boolean;
begin
  {$IFDEF UNIX}
  Result := IsATTY(Handle) = 1;
  {$ELSE}
  Result := GetFileType(Handle) = FILE_TYPE_CHAR;
  {$ENDIF}
end;

function OutputShowsStyles(): boolean;
begin
  {$IFDEF UNIX}
  Result := HandleIsTerminal(StdOutputHandle) and
    (GetEnvironmentVariable('TERM') <> 'dumb');
  {$ELSE}
  Result := false;
  {$ENDIF}
end;

function ModelTextIsMarked(StdoutIsTerminal, AutoApprove: boolean): boolean;
begin
  // A script that captures stdout gets the bytes as they are. When approval is
  // asked, a pipe may still end at the terminal of the user ("| tee log").
  Result := StdoutIsTerminal or not AutoApprove;
end;

function ChooseKeySource(StdinIsTerminal, StdoutIsTerminal,
  TerminalCanBeOpened: boolean): TNCKeySource;
begin
  if StdinIsTerminal then Result := nksStdin
  // Without a terminal on stdout the user would not see the question.
  else if StdoutIsTerminal and TerminalCanBeOpened then Result := nksTerminal
  else Result := nksNone;
end;

{$IFDEF UNIX}
var
  // The terminal that ReadTerminalKey holds in raw mode.
  RawTerminalHandle: cint;
  SavedTerminalState: TermIOS;

function OpenTerminal(): cint;
begin
  Result := FpOpen('/dev/tty', O_RDONLY or O_NOCTTY);
end;

procedure RestoreTerminalAndExit(Signal: cint); cdecl;
begin
  TCSetAttr(RawTerminalHandle, TCSADRAIN, SavedTerminalState);
  EndBySignal(Signal);
end;

// One key press without Enter. Raw mode delivers Ctrl-C as csCtrlC.
function ReadTerminalKey(TerminalHandle: cint; out Key: string): boolean;
var
  RawState: TermIOS;
  Buffer: string[16]; // the sequence of an arrow key arrives whole
  ByteCount: TSSize;
  Position: integer;
begin
  Key := '';
  if TCGetAttr(TerminalHandle, SavedTerminalState) <> 0 then exit(false);
  RawTerminalHandle := TerminalHandle;
  RawState := SavedTerminalState;
  CFMakeRaw(RawState);
  RawState.c_cc[VMIN] := 1;
  RawState.c_cc[VTIME] := 0;
  ByteCount := 0;
  SetSignalHandlers(SignalHandler(SIG_DFL), @RestoreTerminalAndExit);
  try
    // The flush drops keys typed before the question was shown.
    if TCSetAttr(TerminalHandle, TCSAFLUSH, RawState) = 0 then
      repeat
        ByteCount := FpRead(TerminalHandle, Buffer[1], High(Buffer));
      until (ByteCount >= 0) or (FpGetErrno() <> ESysEINTR);
  finally
    TCSetAttr(TerminalHandle, TCSADRAIN, SavedTerminalState);
    SetSignalHandlers(@RestoreTerminalAndExit, SignalHandler(SIG_DFL));
  end;
  Result := ByteCount > 0;
  if not Result then exit;
  SetLength(Buffer, ByteCount);
  Position := 1;
  NextCodePoint(Buffer, Position);
  Key := LowerCase(Copy(Buffer, 1, Position - 1));
end;
{$ENDIF}

function ApprovalKeySource(): TNCKeySource;
{$IFDEF UNIX}
var
  TerminalHandle: cint;
begin
  TerminalHandle := OpenTerminal();
  Result := ChooseKeySource(HandleIsTerminal(StdInputHandle),
    HandleIsTerminal(StdOutputHandle), TerminalHandle >= 0);
  if TerminalHandle >= 0 then FpClose(TerminalHandle);
end;
{$ELSE}
begin
  Result := nksNone; // no key reader for this platform
end;
{$ENDIF}

{ TNCTextMarker }

constructor TNCTextMarker.Create(OnText: TNCTextEvent; UseStyles: boolean);
begin
  inherited Create();
  FOnText := OnText;
  FUseStyles := UseStyles;
end;

procedure TNCTextMarker.Show(const S: string);
begin
  if (S <> '') and Assigned(FOnText) then
    FOnText(MarkControlCharacters(StringReplace(S, #13#10, #10, [rfReplaceAll]),
      FUseStyles));
end;

procedure TNCTextMarker.Add(const Chunk: string);
var
  Pending: string;
  ShownLength: integer;
begin
  Pending := FHeld + Chunk;
  ShownLength := Length(Pending) - UnsettledTailLength(Pending);
  FHeld := Copy(Pending, ShownLength + 1, MaxInt);
  Show(Copy(Pending, 1, ShownLength));
end;

procedure TNCTextMarker.Finish();
begin
  Show(FHeld);
  FHeld := '';
end;

{ TNCApproval }

constructor TNCApproval.Create(OnText: TNCTextEvent; UseStyles: boolean);
begin
  inherited Create();
  FOnText := OnText;
  FUseStyles := UseStyles;
end;

function TNCApproval.Styled(const S, StyleCode: string): string;
begin
  if FUseStyles then Result := #27'[' + StyleCode + 'm' + S + #27'[0m'
  else Result := S;
end;

procedure TNCApproval.PrintLine(const S: string);
begin
  if Assigned(FOnText) then FOnText(S + LineEnding);
end;

function TNCApproval.ReadKey(out Key: string): boolean;
{$IFDEF UNIX}
var
  TerminalHandle: cint;
{$ENDIF}
begin
  Key := '';
  Result := false;
  {$IFDEF UNIX}
  case ApprovalKeySource() of
    nksStdin: Result := ReadTerminalKey(StdInputHandle, Key);
    nksTerminal:
    begin
      TerminalHandle := OpenTerminal();
      if TerminalHandle < 0 then exit;
      Result := ReadTerminalKey(TerminalHandle, Key);
      FpClose(TerminalHandle);
    end;
  end;
  {$ENDIF}
end;

function TNCApproval.Approved(const TagType, Content: string;
  const WriteTarget: string): boolean;
var
  Preview, HiddenNotice, ControlNotice, Question, KeyAdvice, Key: string;

  procedure PrintControlNotice();
  begin
    if ControlNotice <> '' then PrintLine(ControlNotice);
  end;

  procedure PrintWriteTarget();
  begin
    if WriteTarget <> '' then
      PrintLine(Styled('Write target: ', csQuestionStyle) + OneLinePath(WriteTarget));
  end;

begin
  if FAutoApprove then
  begin
    PrintLine(Styled('Auto-approved: ' + TagType, csDimStyle));
    exit(true);
  end;
  PrintLine('');
  PrintLine(Styled(DupeString('═', csFrameWidth), csHeaderStyle));
  PrintLine(Styled('  Approval required: ' + UpperCase(TagType), csHeaderStyle));
  PrintLine(Styled(DupeString('═', csFrameWidth), csHeaderStyle));
  Preview := ApprovalPreview(Content, FUseStyles, HiddenNotice);
  PrintLine(Preview);
  if HiddenNotice <> '' then PrintLine(Styled(HiddenNotice, csDimStyle));
  ControlNotice := ControlCharacterNotice(Content, FUseStyles);
  PrintControlNotice();
  PrintLine(Styled(DupeString('─', csFrameWidth), csHeaderStyle));
  PrintWriteTarget();
  Question := 'Approve? (y)es / (n)o: ';
  KeyAdvice := 'Please press y or n';
  if HiddenNotice <> '' then
  begin
    Question := 'Approve? (y)es / (n)o / (f)ull: ';
    KeyAdvice := 'Please press y, n, or f';
  end;
  repeat
    if Assigned(FOnText) then FOnText(Styled(Question, csQuestionStyle));
    if not ReadKey(Key) then
    begin
      PrintLine('');
      PrintLine(Styled('Not approved: no key could be read from a terminal. ' +
        csNoTerminalAdvice, csWarningStyle));
      exit(false);
    end;
    if Key = csCtrlC then
    begin
      PrintLine('');
      exit(false);
    end;
    PrintLine(MarkControlCharacters(Key, FUseStyles));
    if Key = 'y' then exit(true);
    if Key = 'n' then exit(false);
    if (Key = 'f') and (HiddenNotice <> '') then
    begin
      PrintLine(MarkControlCharacters(Content, FUseStyles));
      PrintControlNotice();
      PrintWriteTarget();
    end
    else PrintLine(Styled(KeyAdvice, csWarningStyle));
  until false;
end;

end.
