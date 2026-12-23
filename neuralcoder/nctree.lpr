program nctree;
(*
nctree: a tree view of a directory with the line count of each text file and, on
request, the signatures of each Pascal file. A tool program of NeuralCoder; it
follows bptree of beyond-python-smolagents (bpsa).

  nctree neuralcoder -s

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

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF}
  Classes, SysUtils, StrUtils, nccommand, ncfiles, nctext, nctesting;

const
  csDescription = 'nctree: directory tree with the line count of each text file;' +
    ' -s adds the signatures of Pascal files';
  csUsage = 'nctree [folder] [-d DEPTH] [--no-files] [-s] [--skip-dirs A,B]';
  csOptions: array[0..5] of string = ('-d', '--depth', '--no-files', '-s',
    '--signatures', '--skip-dirs');
  csDefaultDepth = 6;
  csDefaultSkipDirs = 'build,dist,__pycache__,venv,env,node_modules,' +
    'bower_components,coverage,target,vendor,CMakeFiles,Pods,DerivedData,out,bin,' +
    'backup';
  csPascalExtensions: array[0..4] of string = ('.pas', '.pp', '.lpr', '.dpr', '.inc');
  csMaxOutputLines = 1000;
  csMaxCountFactor = 10; // the tree is read up to this multiple of the line limit
  csMaxFileSignatures = 200;
  csMaxSignatureBytes = 200;
  csMaxReadFileBytes = 64 * 1024 * 1024; // a larger file is not opened
  csBlanks = [' ', #9, #10, #13];
  csNameStart = ['A'..'Z', 'a'..'z', '_', '&'];
  csNameCharacters = ['A'..'Z', 'a'..'z', '_', '&', '0'..'9'];

type
  TTreeOptions = record
    Folder: string;
    MaxDepth: integer; // 0 shows the entries of Folder only
    ShowsFiles, ShowsSignatures: boolean;
    SkipDirs: string;  // names separated by commas
    MaxLines: integer;
  end;

  // Coded by Claude (AI).
  TTreeView = class(TObject)
  private
    FOptions: TTreeOptions;
    FLines, FSkipDirs: TStringList;
    FTotalLines, FLinesLeftOut: Int64;
    procedure AddLine(const S: string);
    procedure AddSignatures(const FileName, Prefix: string);
    procedure AddFile(const FileName, Prefix, Connector: string; Size: Int64);
    procedure AddFolder(const Folder, Prefix: string; Depth: integer);
  public
    constructor Create(const Options: TTreeOptions);
    destructor Destroy(); override;
    function Text(): string;
  end;

// Source with each comment replaced by one blank.
function WithoutComments(const Source: string): string;
var
  Position, KeptLength: integer;

  procedure Keep(C: char);
  begin
    Inc(KeptLength);
    Result[KeptLength] := C;
  end;

  procedure SkipComment(const Opening, Closing: string);
  begin
    Position := PosEx(Closing, Source, Position + Length(Opening));
    if Position = 0 then Position := Length(Source) + 1
    else Inc(Position, Length(Closing));
    Keep(' ');
  end;

  function StartsHere(const S: string): boolean;
  begin
    Result := (Source[Position] = S[1]) and (Copy(Source, Position, Length(S)) = S);
  end;

begin
  SetLength(Result, Length(Source));
  KeptLength := 0;
  Position := 1;
  while Position <= Length(Source) do
    if StartsHere('{') then SkipComment('{', '}')
    else if StartsHere('(*') then SkipComment('(*', '*' + ')')
    else if StartsHere('//') then
      while (Position <= Length(Source)) and (Source[Position] <> #10) do Inc(Position)
    else
    begin
      if Source[Position] = '''' then
      repeat
        Keep(Source[Position]);
        Inc(Position);
      until (Position > Length(Source)) or (Source[Position] in ['''', #10]);
      if Position <= Length(Source) then Keep(Source[Position]);
      Inc(Position);
    end;
  SetLength(Result, KeptLength);
end;

// Adds the unit or program name, the class, record and interface types and the
// routine headers of Source: of the interface section when it is a unit.
procedure ListPascalSignatures(const Source: string; Signatures: TStrings);
var
  Code, Word, Indent: string;
  Position, HeaderStart, WordEnd: integer;
  IsUnit, IsTaken: boolean;
  SeenInType: TStringList; // both branches of an $IFDEF may hold the same header

  procedure SkipBlanks();
  begin
    while (Position <= Length(Code)) and (Code[Position] in csBlanks) do Inc(Position);
  end;

  function CharHere(): char;
  begin
    if Position <= Length(Code) then Result := Code[Position] else Result := #0;
  end;

  // Reads the name at Position in lower case, '' when there is none.
  function NextWord(): string;
  var
    WordStart: integer;
  begin
    SkipBlanks();
    WordStart := Position;
    if CharHere() in csNameStart then
      while CharHere() in csNameCharacters do Inc(Position);
    Result := LowerCase(Copy(Code, WordStart, Position - WordStart));
  end;

  // Moves past the first of Endings outside of parentheses and strings; false
  // at the end of the code.
  function SkipThrough(Endings: TSysCharSet): boolean;
  var
    Depth: integer;
    InString: boolean;
  begin
    Depth := 0;
    InString := false;
    Result := false;
    while (Position <= Length(Code)) and not Result do
    begin
      if Code[Position] = '''' then InString := not InString;
      if not InString then
      begin
        if Code[Position] in ['(', '['] then Inc(Depth)
        else if Code[Position] in [')', ']'] then Dec(Depth);
        Result := (Depth <= 0) and (Code[Position] in Endings);
      end;
      Inc(Position);
    end;
  end;

  procedure AddHeader();
  var
    Header: string;
  begin
    Header := Indent + DelSpace1(Trim(StringsReplace(
      Copy(Code, HeaderStart, Position - HeaderStart), [#13, #10, #9],
      [' ', ' ', ' '], [rfReplaceAll])));
    if SeenInType.IndexOf(Header) >= 0 then exit;
    SeenInType.Add(Header);
    Signatures.Add(Header);
  end;

  // Adds the routine whose keyword ends at Position; false when there is none.
  function TakeRoutine(IsOperator: boolean): boolean;
  var
    NameEnd: integer;
  begin
    Result := false;
    if NextWord() = '' then
      if not IsOperator or (CharHere() in [',', ';']) or ((CharHere() = ':') and
        (Copy(Code, Position, 2) <> ':=')) then exit;
    NameEnd := Position;
    // A dotted name is the body of a method; its class shows the header.
    if not SkipThrough([':', ';', '.']) or (Code[Position - 1] = '.') then exit;
    Position := NameEnd;
    Result := SkipThrough([';']);
    if Result then AddHeader();
  end;

  // Adds the type whose name ends at Position; false when there is none.
  function TakeType(): boolean;
  var
    Kind: string;
    HeaderEnd: integer;
  begin
    Result := false;
    SkipBlanks();
    if (CharHere() = '<') and not SkipThrough(['>']) then exit;
    SkipBlanks();
    if CharHere() <> '=' then exit;
    Inc(Position);
    Kind := NextWord();
    if (Kind = 'packed') or (Kind = 'bitpacked') then Kind := NextWord();
    if not AnsiMatchStr(Kind, ['class', 'record', 'interface', 'object']) then exit;
    HeaderEnd := Position;
    Kind := NextWord();
    if Kind = 'of' then exit;
    if Kind = 'helper' then
    begin
      // The rest of the line: for the type it extends.
      while not (CharHere() in [#0, #10, #13, ';']) do Inc(Position);
      HeaderEnd := Position;
    end;
    if (Kind = 'abstract') or (Kind = 'sealed') then
    begin
      HeaderEnd := Position;
      SkipBlanks();
    end;
    if CharHere() = '(' then
    begin
      if not SkipThrough([')']) then exit;
      HeaderEnd := Position;
    end
    // class; only announces a type that follows.
    else if (Kind = '') and (CharHere() = ';') then exit;
    Position := HeaderEnd;
    SeenInType.Clear();
    AddHeader();
    Result := true;
  end;

  // The blanks at the start of the line, at most eight.
  procedure ReadIndent();
  var
    LineStart: integer;
  begin
    LineStart := HeaderStart;
    while (LineStart > 1) and (Code[LineStart - 1] in [' ', #9]) do Dec(LineStart);
    Indent := LeftStr(StringReplace(Copy(Code, LineStart, HeaderStart - LineStart),
      #9, '  ', [rfReplaceAll]), 8);
  end;

begin
  Code := WithoutComments(Source);
  SeenInType := TStringList.Create();
  try
    SeenInType.CaseSensitive := true;
    Position := 1;
    SkipBlanks();
    HeaderStart := Position;
    Indent := '';
    Word := NextWord();
    IsUnit := Word = 'unit';
    if IsUnit or (Word = 'program') or (Word = 'library') then
    begin
      if SkipThrough([';']) then AddHeader();
    end
    else Position := 1;
    if IsUnit then
    repeat
      Word := NextWord();
      if Word = '' then Inc(Position);
    until (Word = 'interface') or (Position > Length(Code));
    while Position <= Length(Code) do
    begin
      SkipBlanks();
      HeaderStart := Position;
      ReadIndent();
      Word := NextWord();
      if IsUnit and (Word = 'implementation') then break;
      if (Word = 'class') or (Word = 'generic') then Word := NextWord()
      else if Word = 'type' then
      begin
        SkipBlanks();
        HeaderStart := Position;
        ReadIndent();
        Word := NextWord();
        if Word = 'generic' then Word := NextWord();
      end;
      WordEnd := Position;
      if AnsiMatchStr(Word, ['function', 'procedure', 'constructor', 'destructor',
        'operator']) then IsTaken := TakeRoutine(Word = 'operator')
      else IsTaken := (Word <> '') and TakeType();
      // The next header may start on the next line.
      if not IsTaken then Position := WordEnd;
      while (Position <= Length(Code)) and (Code[Position] <> #10) do Inc(Position);
    end;
  finally
    SeenInType.Free;
  end;
end;

type
  TFileKind = (fkText, fkBinary, fkUnreadable);

// A file with a NUL byte in its first bytes is binary.
function CountFileLines(const FileName: string; out LineCount: Int64): TFileKind;
var
  Buffer: array[0..65535] of char;
  Handle: THandle;
  ByteCount, BytePos: integer;
  LastByte: char;
begin
  LineCount := 0;
  Handle := FileOpen(FileName, fmOpenRead or fmShareDenyNone);
  if Handle = feInvalidHandle then exit(fkUnreadable);
  try
    ByteCount := FileRead(Handle, Buffer, SizeOf(Buffer));
    if ByteCount < 0 then exit(fkUnreadable);
    if IndexByte(Buffer, ByteCount, 0) >= 0 then exit(fkBinary);
    LastByte := #10;
    while ByteCount > 0 do
    begin
      for BytePos := 0 to ByteCount - 1 do
        if Buffer[BytePos] = #10 then Inc(LineCount);
      LastByte := Buffer[ByteCount - 1];
      ByteCount := FileRead(Handle, Buffer, SizeOf(Buffer));
    end;
    if LastByte <> #10 then Inc(LineCount);
    Result := fkText;
  finally
    FileClose(Handle);
  end;
end;

function WithoutControlCharacters(const S: string): string;
var
  CharPos: integer;
begin
  Result := S;
  for CharPos := 1 to Length(Result) do
    if Result[CharPos] in [#0..#31, #127] then Result[CharPos] := '?';
end;

{ TTreeView }

constructor TTreeView.Create(const Options: TTreeOptions);
begin
  inherited Create();
  FOptions := Options;
  FLines := TStringList.Create();
  FSkipDirs := TStringList.Create();
  FSkipDirs.CaseSensitive := true;
  FSkipDirs.StrictDelimiter := true;
  FSkipDirs.CommaText := Options.SkipDirs;
end;

destructor TTreeView.Destroy();
begin
  FSkipDirs.Free;
  FLines.Free;
  inherited Destroy();
end;

procedure TTreeView.AddLine(const S: string);
begin
  if FLines.Count < FOptions.MaxLines then FLines.Add(WithoutControlCharacters(S))
  else Inc(FLinesLeftOut);
end;

procedure TTreeView.AddSignatures(const FileName, Prefix: string);
var
  Signatures: TStringList;
  SignaturePos: integer;
begin
  Signatures := TStringList.Create();
  try
    ListPascalSignatures(ReadTextFile(FileName), Signatures);
    for SignaturePos := 0 to Signatures.Count - 1 do
    begin
      if SignaturePos = csMaxFileSignatures then
      begin
        AddLine(Format('%s... %d more signatures in this file', [Prefix,
          Signatures.Count - SignaturePos]));
        break;
      end;
      AddLine(Prefix + CutLine(Signatures[SignaturePos], csMaxSignatureBytes));
    end;
  finally
    Signatures.Free;
  end;
end;

procedure TTreeView.AddFile(const FileName, Prefix, Connector: string; Size: Int64);
var
  LineCount: Int64;
  FileKind: TFileKind;
  Note: string;
begin
  // Files behind the limit are only counted, not read.
  if FLines.Count >= FOptions.MaxLines then
  begin
    AddLine('');
    exit;
  end;
  FileKind := fkBinary;
  Note := '';
  if Size > csMaxReadFileBytes then Note := ' (large file, lines not counted)'
  else FileKind := CountFileLines(FileName, LineCount);
  if FileKind = fkUnreadable then Note := ' (not readable)'
  else if FileKind = fkText then
  begin
    Note := Format(' (%d %s)', [LineCount, IfThen(LineCount = 1, 'line', 'lines')]);
    Inc(FTotalLines, LineCount);
  end;
  AddLine(Prefix + Connector + ExtractFileName(FileName) + Note);
  if FOptions.ShowsSignatures and (FileKind = fkText) and
    AnsiMatchText(ExtractFileExt(FileName), csPascalExtensions) then
    AddSignatures(FileName, Prefix + IfThen(Connector = '└── ', '    ', '│   ') + '    ');
end;

procedure TTreeView.AddFolder(const Folder, Prefix: string; Depth: integer);
var
  Folders, Files: TStringList; // symbolic links are among the files
  Entry: TSearchRec;
  EntryPos: integer;
  Path, Name, Connector, LinkTarget: string;
  IsLast: boolean;
begin
  if Depth > FOptions.MaxDepth then exit;
  Folders := TStringList.Create();
  Files := TStringList.Create();
  try
    Folders.UseLocale := false;
    Files.UseLocale := false;
    Folders.CaseSensitive := true;
    Files.CaseSensitive := true;
    if FindFirst(Folder + '*', faAnyFile or faSymLink, Entry) = 0 then
    repeat
      // FindFirst cuts a name at a backslash, also on Unix.
      if (Entry.Name = '') or (Entry.Name[1] = '.') then continue;
      if (Entry.Attr and faSymLink) <> 0 then
        Files.AddObject(Entry.Name, TObject(PtrInt(-1)))
      else if (Entry.Attr and faDirectory) <> 0 then Folders.Add(Entry.Name)
      // Reading a pipe or a device would not end.
      else if {$IFDEF UNIX}FpS_ISREG(Entry.Mode){$ELSE}true{$ENDIF} then
        Files.AddObject(Entry.Name, TObject(PtrInt(Entry.Size)));
    until FindNext(Entry) <> 0;
    FindClose(Entry);
    Folders.Sort();
    Files.Sort();
    if not FOptions.ShowsFiles then Files.Clear();
    for EntryPos := 0 to Folders.Count + Files.Count - 1 do
    begin
      if FLinesLeftOut >= csMaxCountFactor * FOptions.MaxLines then exit;
      IsLast := EntryPos = Folders.Count + Files.Count - 1;
      Connector := IfThen(IsLast, '└── ', '├── ');
      if EntryPos >= Folders.Count then
      begin
        Name := Files[EntryPos - Folders.Count];
        if PtrInt(Files.Objects[EntryPos - Folders.Count]) >= 0 then
          AddFile(Folder + Name, Prefix, Connector,
            PtrInt(Files.Objects[EntryPos - Folders.Count]))
        else
        begin
          LinkTarget := '(link)';
          {$IFDEF UNIX}
          LinkTarget := FpReadLink(Folder + Name);
          {$ENDIF}
          AddLine(Prefix + Connector + Name + ' -> ' + LinkTarget);
        end;
        continue;
      end;
      Name := Folders[EntryPos];
      Path := Folder + Name + PathDelim;
      if FSkipDirs.IndexOf(Name) >= 0 then
        AddLine(Prefix + Connector + Name + '/  (not inspected)')
      {$IFDEF UNIX}
      else if FpAccess(Path, R_OK or X_OK) <> 0 then
        AddLine(Prefix + Connector + Name + '/  (not readable)')
      {$ENDIF}
      else
      begin
        AddLine(Prefix + Connector + Name + '/');
        AddFolder(Path, Prefix + IfThen(IsLast, '    ', '│   '), Depth + 1);
      end;
    end;
  finally
    Files.Free;
    Folders.Free;
  end;
end;

function TTreeView.Text(): string;
begin
  FLines.Clear();
  FTotalLines := 0;
  FLinesLeftOut := 0;
  AddLine(ExtractFileName(ExcludeTrailingPathDelimiter(FOptions.Folder)) + '/');
  AddFolder(IncludeTrailingPathDelimiter(FOptions.Folder), '', 0);
  Result := FLines.Text;
  if FTotalLines > 0 then
    Result := Result + LineEnding + 'Total lines of the text files shown: ' +
      IntToStr(FTotalLines) + LineEnding;
  if FLinesLeftOut > 0 then
    Result := Result + Format('... %s%d more lines left out (the limit is %d): name' +
      ' a subfolder, or use -d, --no-files or --skip-dirs',
      [IfThen(FOptions.ShowsSignatures or
      (FLinesLeftOut >= csMaxCountFactor * FOptions.MaxLines), 'at least '), FLinesLeftOut,
      FOptions.MaxLines]) + LineEnding;
end;

procedure PrintUsage();
begin
  WriteLn('Usage: ', csUsage);
  WriteLn('Shows the tree of a folder (default: the current one) with the line count of');
  WriteLn('each text file. Hidden entries are left out; symbolic links are not followed.');
  WriteLn;
  WriteLn('  -d, --depth N       levels below the entries of the folder (default ',
    csDefaultDepth, ')');
  WriteLn('  --no-files          only folders');
  WriteLn('  -s, --signatures    also the types and the routine headers of Pascal files');
  WriteLn('                      (of a unit: its interface section)');
  WriteLn('  --skip-dirs A,B,C   folders to show but not to enter, instead of:');
  WriteLn('                      ', Copy(csDefaultSkipDirs, 1, 48));
  WriteLn('                      ', Copy(csDefaultSkipDirs, 49, MaxInt));
  WriteLn('  --describe          one line about this program');
  WriteLn('  --help              this text');
  WriteLn('  --selftest          checks this program in a temporary folder');
  WriteLn;
  WriteLn('The output ends after ', csMaxOutputLines, ' lines, and the signatures of a' +
    ' file after ', csMaxFileSignatures, '.');
end;

procedure Fail(const ErrorMsg: string);
begin
  WriteLn(StdErr, 'nctree: ', ErrorMsg);
  Halt(1);
end;

function DefaultOptions(const Folder: string): TTreeOptions;
begin
  Result.Folder := Folder;
  Result.MaxDepth := csDefaultDepth;
  Result.ShowsFiles := true;
  Result.ShowsSignatures := false;
  Result.SkipDirs := csDefaultSkipDirs;
  Result.MaxLines := csMaxOutputLines;
end;

function ReadOptions(): TTreeOptions;
var
  ArgPos: integer;
  Flag: string;
  HasFolder: boolean;

  function TakeValue(): string;
  begin
    if ArgPos >= ParamCount then Fail(Flag + ' needs a value');
    Inc(ArgPos);
    Result := ParamStr(ArgPos);
  end;

begin
  Result := DefaultOptions('.');
  HasFolder := false;
  ArgPos := 1;
  while ArgPos <= ParamCount do
  begin
    Flag := ParamStr(ArgPos);
    if (Flag = '-d') or (Flag = '--depth') then
    begin
      if not TryStrToInt(TakeValue(), Result.MaxDepth) or (Result.MaxDepth < 0) then
        Fail(Flag + ' needs a whole number, 0 or more');
    end
    else if Flag = '--no-files' then Result.ShowsFiles := false
    else if (Flag = '-s') or (Flag = '--signatures') then
      Result.ShowsSignatures := true
    else if Flag = '--skip-dirs' then Result.SkipDirs := TakeValue()
    else if AnsiStartsStr('-', Flag) then
      Fail(UnknownOptionText(Flag, csOptions, csUsage))
    else if HasFolder then Fail('more than one folder: ' + Flag)
    else
    begin
      Result.Folder := Flag;
      HasFolder := true;
    end;
    Inc(ArgPos);
  end;
  if not DirectoryExists(Result.Folder) then
    Fail('''' + Result.Folder + ''' is not a folder');
end;

function TreeText(const Options: TTreeOptions): string;
var
  View: TTreeView;
begin
  View := TTreeView.Create(Options);
  try
    Result := View.Text();
  finally
    View.Free;
  end;
end;

procedure TestTree(const Folder: string);
var
  Options: TTreeOptions;
  Expected: string;
  FilePos: integer;
begin
  WriteTextFile(Folder + 'top/b.txt', 'one'#10'two', false);
  WriteTextFile(Folder + 'top/B.txt', 'one'#10, false);
  WriteTextFile(Folder + 'top/empty', '', false);
  WriteTextFile(Folder + 'top/image.bin', 'a'#10#0'b'#10, false);
  WriteTextFile(Folder + 'top/.hidden', 'x', false);
  WriteTextFile(Folder + 'top/sub/deep/c.txt', 'x'#13#10'y'#13#10, false);
  WriteTextFile(Folder + 'top/bin/d.txt', 'x', false);
  Expected := 'top/'#10'├── bin/  (not inspected)'#10'├── sub/'#10 +
    '│   └── deep/'#10'│       └── c.txt (2 lines)'#10'├── B.txt (1 line)'#10 +
    '├── b.txt (2 lines)'#10'├── empty (0 lines)'#10'└── image.bin'#10#10 +
    'Total lines of the text files shown: 5'#10;
  Options := DefaultOptions(Folder + 'top');
  Check(AdjustLineBreaks(TreeText(Options), tlbsLF) = Expected,
    'tree: ' + TreeText(Options));
  {$IFDEF UNIX}
  FpSymlink('..', PChar(Folder + 'top/sub/loop'));
  FpMkfifo(PChar(Folder + 'top/sub/pipe'), &600);
  Check(TreeText(Options) = StringReplace(Expected, '│   └── deep/'#10'│       └── c.txt' +
    ' (2 lines)'#10, '│   ├── deep/'#10'│   │   └── c.txt (2 lines)'#10 +
    '│   └── loop -> ..'#10, []), 'a link loop and a pipe: ' + TreeText(Options));
  {$ENDIF}
  Options.MaxDepth := 0;
  Check((Pos('sub/', TreeText(Options)) > 0) and (Pos('deep', TreeText(Options)) = 0),
    'depth 0');
  Options.MaxDepth := 1;
  Check((Pos('deep/', TreeText(Options)) > 0) and (Pos('c.txt', TreeText(Options)) = 0),
    'depth 1');
  Options := DefaultOptions(Folder + 'top/');
  Options.ShowsFiles := false;
  Options.SkipDirs := 'sub,none';
  Check(AdjustLineBreaks(TreeText(Options), tlbsLF) =
    'top/'#10'├── bin/'#10'└── sub/  (not inspected)'#10, 'folders only, own skip list');
  Options := DefaultOptions(Folder + 'top');
  Options.MaxLines := 3;
  Check(Pos('├── sub/'#10'... ', AdjustLineBreaks(TreeText(Options), tlbsLF)) > 0,
    'the output is cut: ' + TreeText(Options));
  for FilePos := 1 to 15 do
    WriteTextFile(Folder + 'many/' + IntToStr(FilePos), '', false);
  Options := DefaultOptions(Folder + 'many');
  Options.MaxLines := 1;
  Check(Pos('... at least 10 more', TreeText(Options)) > 0,
    'a large tree is not read to its end: ' + TreeText(Options));
  {$IFDEF UNIX}
  WriteTextFile(Folder + 'odd/a\', '', false);
  Check(Pos('odd/', TreeText(DefaultOptions(Folder + 'odd'))) = 1,
    'a name that ends with a backslash');
  FpUnlink(PChar(Folder + 'odd/a\')); // FindFirst does not name it to the clean-up
  {$ENDIF}
end;

procedure TestUnknownOption(const Folder: string);
var
  Output: string;
begin
  Output := Trim(RunShellCommands('nctree --dept 2', 10, 1000, Folder).Output);
  Check(Output = 'nctree: unknown option --dept; did you mean --depth? Usage: ' + csUsage,
    'an unknown option is refused with a hint: ' + Output);
end;

procedure TestSignatures(const Folder: string);
const
  csUnit = '{ unit Wrong; }'#10'unit My.Shapes;'#10'(' + '* procedure Hidden; *' +
    ')'#10'interface'#10'uses SysUtils;'#10'type'#10 +
    '  TShape = class;'#10'  TShapeClass = class of TShape;'#10 +
    '  TPoint = packed record X, Y: integer; end;'#10 +
    '  TNotify = procedure(Sender: TObject);'#10 +
    '  TShape = class(TObject, IShape)'#10'  private'#10'    FName: string;'#10 +
    '  public'#10'    constructor Create(const Name: string = '';)'';'#10 +
    '      Size: integer);'#10'    class function Count(): integer; virtual;'#10 +
    '    class operator =(const A, B: TShape): boolean;'#10 +
    '    class operator :=(A: integer): TShape;'#10'    Operator: integer;'#10 +
    '  end;'#10'  THelper = class helper for TShape'#10'  end;'#10 +
    '  IShape = interface'#10'    procedure Draw(); // procedure No;'#10 +
    '  end;'#10'{$IFDEF A}'#10'function Area(S: TShape): double;'#10'{$ELSE}'#10 +
    'function Area(S: TShape): double;'#10'{$ENDIF}'#10'implementation'#10 +
    'procedure Private1;'#10'begin end;'#10'end.'#10;
  csProgram = 'program Demo;'#10'type'#10'  TA = class'#10'    procedure Run;'#10 +
    '  end;'#10'procedure TA.Run;'#10'begin end;'#10'procedure Main;'#10'begin end;'#10 +
    'begin'#10'end.'#10;
var
  Signatures: TStringList;
  Options: TTreeOptions;
begin
  Signatures := TStringList.Create();
  try
    ListPascalSignatures(csUnit, Signatures);
    Signatures.LineBreak := #10;
    Check(Signatures.Text = 'unit My.Shapes;'#10'  TPoint = packed record'#10 +
      '  TShape = class(TObject, IShape)'#10 +
      '    constructor Create(const Name: string = '';)''; Size: integer);'#10 +
      '    class function Count(): integer;'#10 +
      '    class operator =(const A, B: TShape): boolean;'#10 +
      '    class operator :=(A: integer): TShape;'#10 +
      '  THelper = class helper for TShape'#10'  IShape = interface'#10 +
      '    procedure Draw();'#10'function Area(S: TShape): double;'#10,
      'signatures of a unit: ' + Signatures.Text);
    Signatures.Clear();
    ListPascalSignatures(csProgram, Signatures);
    Check(Signatures.Text = 'program Demo;'#10'  TA = class'#10'    procedure Run;'#10 +
      'procedure Main;'#10, 'signatures of a program: ' + Signatures.Text);
    Signatures.Clear();
    ListPascalSignatures('{ not closed', Signatures);
    ListPascalSignatures('procedure Open(', Signatures);
    ListPascalSignatures('', Signatures);
    Check(Signatures.Count = 0, 'broken sources');
  finally
    Signatures.Free;
  end;
  WriteTextFile(Folder + 'p.lpr', csProgram, false);
  Options := DefaultOptions(Folder);
  Options.ShowsSignatures := true;
  Check(Pos('└── p.lpr (11 lines)'#10'        program Demo;'#10'          TA = class'#10,
    AdjustLineBreaks(TreeText(Options), tlbsLF)) > 0,
    'signatures in the tree: ' + TreeText(Options));
end;

begin
  if ParamStr(1) = '--describe' then WriteLn(csDescription)
  else if (ParamStr(1) = '--help') or (ParamStr(1) = '-h') then PrintUsage()
  else if ParamStr(1) = '--selftest' then
  begin
    TestInTemporaryFolder(@TestTree);
    TestInTemporaryFolder(@TestSignatures);
    TestInTemporaryFolder(@TestUnknownOption);
    if not ChecksPassed() then Halt(1);
  end
  else
  try
    Write(TreeText(ReadOptions()));
  except
    on E: Exception do Fail(E.Message);
  end;
end.
