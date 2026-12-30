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
  ncbackend, nccommand;

const
  csNoTerminalAdvice = 'To run without asking, use --auto-approve on or set ' +
    csAutoApproveVariable + '=on.';
  csPreviewLines = 5;
  csPreviewDiffLines = 40;   // of <replaceinfile>: the added lines follow the removed ones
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
    // resolved path of a tag that writes a file, '' for none, and Change the line
    // that says what happens to it. Content is what is approved: the commands, the
    // text of the file, or for <replaceinfile> a ReplacementDiff.
    function Approved(const TagType, Content: string;
      const WriteTarget: string = ''; const Change: string = ''): boolean; virtual;
    // Why a write cannot be shown as it is, '' when it can. It then fails with
    // that reason and is not asked for. Here always '': a terminal shows any byte.
    function WriteProblem(const Content, WriteTarget: string): string; virtual;
    // Why an approved write must not happen now, because its target is no longer what
    // the user saw; '' when it may. Here always '': the question shows the path only.
    function ChangeProblem(const WriteTarget: string): string; virtual;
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
// MarksUnclear is the one of NextDisplayEscape, here and below.
function MarkControlCharacters(const S: string; UseStyles: boolean;
  MarksUnclear: boolean = false): string;
function ControlCharacterCount(const S: string; MarksUnclear: boolean = false): integer;
// How many bytes at the end of S need the text after them to be shown: a CR, or
// a UTF-8 character that is not complete.
function UnsettledTailLength(const S: string): integer;
// The marked start of Content. HiddenNotice is empty when nothing is hidden.
function ApprovalPreview(const Content: string; UseStyles: boolean;
  out HiddenNotice: string; MaxLines: integer = csPreviewLines): string;

implementation

uses
  {$IFDEF UNIX}BaseUnix, termio,{$ENDIF}
  {$IFDEF WINDOWS}Windows,{$ENDIF}
  SysUtils, StrUtils, neuralhftokenizer, nctext, nctags;

const
  csHeaderStyle = '1;33';
  csQuestionStyle = '1;36';
  csWarningStyle = '33';
  csDimStyle = '2';
  csReverseOn = #27'[7m';
  csReverseOff = #27'[27m';
  csFrameWidth = 50;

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

function MarkControlCharacters(const S: string; UseStyles: boolean;
  MarksUnclear: boolean): string;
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
    Escaped := NextDisplayEscape(S, Position, MarksUnclear);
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

function ControlCharacterCount(const S: string; MarksUnclear: boolean): integer;
var
  Position: integer;
begin
  Result := 0;
  Position := 1;
  while Position <= Length(S) do
    if NextDisplayEscape(S, Position, MarksUnclear) <> '' then Inc(Result);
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
    Escaped := NextDisplayEscape(S, Position, {MarksUnclear=}true);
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
  out HiddenNotice: string; MaxLines: integer): string;
var
  Shown, Hidden: string;
  BytePos, HiddenLines: integer;
  IsCutAtLineEnd: boolean;
begin
  HiddenNotice := '';
  Shown := Copy(Content, 1, BytesWithinDisplayedLimit(Content, csPreviewCharacters));
  SetLength(Shown, BytesWithinLines(Shown, MaxLines));
  Hidden := Copy(Content, Length(Shown) + 1, MaxInt);
  IsCutAtLineEnd := AnsiStartsStr(#10, Hidden) or AnsiEndsStr(#13, Shown);
  if AnsiStartsStr(#10, Hidden) then Delete(Hidden, 1, 1);
  Result := MarkControlCharacters(Shown, UseStyles, {MarksUnclear=}true);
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
  RealCharacters := ControlCharacterCount(Content, {MarksUnclear=}true);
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
  KillCommandsAndExit(Signal);
end;

// One key press without Enter. Raw mode delivers Ctrl-C as csCtrlC.
function ReadTerminalKey(TerminalHandle: cint; out Key: string): boolean;
var
  RawState: TermIOS;
  Buffer: string[16]; // the sequence of an arrow key arrives whole
  ByteCount: TSSize;
  Position: integer;
  PreviousHandlers: TNCSignalHandlers;
begin
  Key := '';
  if TCGetAttr(TerminalHandle, SavedTerminalState) <> 0 then exit(false);
  RawTerminalHandle := TerminalHandle;
  RawState := SavedTerminalState;
  CFMakeRaw(RawState);
  RawState.c_cc[VMIN] := 1;
  RawState.c_cc[VTIME] := 0;
  ByteCount := 0;
  TakeSignals(@RestoreTerminalAndExit, PreviousHandlers);
  try
    // The flush drops keys typed before the question was shown.
    if TCSetAttr(TerminalHandle, TCSAFLUSH, RawState) = 0 then
      repeat
        ByteCount := FpRead(TerminalHandle, Buffer[1], High(Buffer));
      until (ByteCount >= 0) or (FpGetErrno() <> ESysEINTR);
  finally
    TCSetAttr(TerminalHandle, TCSADRAIN, SavedTerminalState);
    RestoreSignals(PreviousHandlers);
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

function TNCApproval.WriteProblem(const Content, WriteTarget: string): string;
begin
  Result := '';
end;

function TNCApproval.ChangeProblem(const WriteTarget: string): string;
begin
  Result := '';
end;

function TNCApproval.Approved(const TagType, Content: string;
  const WriteTarget, Change: string): boolean;
var
  Preview, HiddenNotice, ControlNotice, Question, KeyAdvice, Key: string;
  MaxLines: integer;

  procedure PrintControlNotice();
  begin
    if ControlNotice <> '' then PrintLine(ControlNotice);
  end;

  procedure PrintWriteTarget();
  begin
    if WriteTarget = '' then exit;
    PrintLine(Styled('Write target: ', csQuestionStyle) + OneLinePath(WriteTarget));
    if Change <> '' then PrintLine(Change);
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
  MaxLines := csPreviewLines;
  if TagType = csTagNames[ntkReplaceInFile] then MaxLines := csPreviewDiffLines;
  Preview := ApprovalPreview(Content, FUseStyles, HiddenNotice, MaxLines);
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
      PrintLine(MarkControlCharacters(Content, FUseStyles, {MarksUnclear=}true));
      PrintControlNotice();
      PrintWriteTarget();
    end
    else PrintLine(Styled(KeyAdvice, csWarningStyle));
  until false;
end;

end.
