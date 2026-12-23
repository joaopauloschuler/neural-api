program ncshow;

(*
ncshow: a tool of NeuralCoder that shows pictures to the model. It writes them as PNG
files, scaled down when they are large, for ncpictures to take after the command block.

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
  // As in NeuralCoder.lpr.
  {$IFDEF UNIX}{$IFNDEF Debug}cmem,{$ENDIF} cthreads,{$ENDIF}
  Classes, SysUtils, StrUtils, Math, FPimage, neuralvolume, neuraldatasets,
  neuralimageresize, ncbackend, nccommand, ncfiles, ncpictures, nctesting;

const
  csDescription = 'ncshow: shows picture files (PNG, JPEG, BMP, GIF) to you: ncshow' +
    ' FILE... [--max-side N]';
  // The longest side that every Anthropic model takes without scaling it down; the
  // newer ones take 2576 pixels, for three times the tokens. Source: "Resolution and
  // token cost" in platform.claude.com/docs/en/build-with-claude/vision
  csDefaultMaxSide = 1568;
  csFailedExitCode = 1;
  csNoPicturesExitCode = 2;
  csNoPicturesMessage = 'ncshow: this model takes no pictures. For the text in a' +
    ' picture, run: tesseract FILE stdout';

type
  TShowOptions = record
    FileNames: TStringArray;
    MaxSide: integer;
  end;

  TPictureFormat = record
    Start: string;      // the first bytes of a file
    Extensions: string; // between commas; the image reader is chosen by them
    HasAlpha: boolean;
  end;

const
  csPictureFormats: array[0..3] of TPictureFormat = (
    (Start: #137'PNG'#13#10#26#10; Extensions: ',.png,'; HasAlpha: true),
    (Start: #255#216#255; Extensions: ',.jpg,.jpeg,'; HasAlpha: false),
    (Start: 'GIF8'; Extensions: ',.gif,'; HasAlpha: true),
    // The fourth byte of a pixel has no agreed meaning in this format.
    (Start: 'BM'; Extensions: ',.bmp,'; HasAlpha: false));

procedure PrintUsage();
begin
  WriteLn('Usage: ncshow FILE... [--max-side N]');
  WriteLn('Shows PNG, JPEG, BMP and GIF files to the model of NeuralCoder: the pictures come');
  WriteLn('with the output of the command block. Of an animation, the first picture is shown.');
  WriteLn;
  WriteLn('  --max-side N        the longest side in pixels, up to ', csMaxPictureSide,
    ' (default ', csDefaultMaxSide, ').');
  WriteLn('                      A larger picture is scaled down and costs fewer tokens.');
  WriteLn('  --describe          one line about this program');
  WriteLn('  --help              this text');
  WriteLn('  --selftest          checks this program in a temporary folder');
  WriteLn;
  WriteLn('A command block shows up to ', csMaxBlockPictures, ' pictures. Exit code ',
    csNoPicturesExitCode, ': the model takes none.');
end;

procedure Fail(const ErrorMsg: string);
begin
  WriteLn(StdErr, 'ncshow: ', ErrorMsg);
  Halt(csFailedExitCode);
end;

function ReadOptions(): TShowOptions;
var
  ArgPos: integer;
begin
  Result.FileNames := nil;
  Result.MaxSide := csDefaultMaxSide;
  ArgPos := 1;
  while ArgPos <= ParamCount do
  begin
    if ParamStr(ArgPos) = '--max-side' then
    begin
      Inc(ArgPos);
      if not TryStrToInt(ParamStr(ArgPos), Result.MaxSide) or
        not InRange(Result.MaxSide, 1, csMaxPictureSide) then
        Fail(Format('--max-side needs a whole number from 1 to %d', [csMaxPictureSide]));
    end
    else if AnsiStartsStr('-', ParamStr(ArgPos)) then
      Fail('unknown option ' + ParamStr(ArgPos) + ' (see --help)')
    else Insert(ParamStr(ArgPos), Result.FileNames, Length(Result.FileNames));
    Inc(ArgPos);
  end;
  if Length(Result.FileNames) = 0 then Fail('no file given (see --help)');
end;

// The position in csPictureFormats; raises an exception for another file.
function FormatOf(const FileName: string): integer;
var
  Source: TFileStream;
  Start: string;
begin
  if DirectoryExists(FileName) then raise Exception.Create('it is a folder');
  if not FileExists(FileName) then raise Exception.Create('there is no such file');
  if FileGetAttr(FileName) and (faSysFile or faDirectory) <> 0 then
    raise Exception.Create('it is no regular file');
  SetLength(Start, 8);
  Source := TFileStream.Create(FileName, fmOpenRead or fmShareDenyNone);
  try
    SetLength(Start, Source.Read(Start[1], Length(Start)));
  finally
    Source.Free;
  end;
  for Result := 0 to High(csPictureFormats) do
    if AnsiStartsStr(csPictureFormats[Result].Start, Start) then exit;
  raise Exception.Create('it is no PNG, JPEG, BMP or GIF file. ImageMagick converts' +
    ' other formats: convert FILE picture.png');
end;

// Puts the picture over a white background.
procedure Flatten(Image: TFPMemoryImage);
var
  X, Y: integer;
  Color: TFPColor;

  function OverWhite(Sample: word): word;
  begin
    Result := (cardinal(Sample) * Color.alpha + cardinal(alphaOpaque) *
      (alphaOpaque - Color.alpha)) div alphaOpaque;
  end;

begin
  for Y := 0 to Image.Height - 1 do
    for X := 0 to Image.Width - 1 do
    begin
      Color := Image.Colors[X, Y];
      if Color.alpha = alphaOpaque then continue;
      Color.red := OverWhite(Color.red);
      Color.green := OverWhite(Color.green);
      Color.blue := OverWhite(Color.blue);
      Color.alpha := alphaOpaque;
      Image.Colors[X, Y] := Color;
    end;
end;

// Loads FileName as opaque RGB. Folder is for a copy when the file name does not
// have the extension of its format.
procedure LoadPicture(const FileName, Folder: string; Volume: TNNetVolume);
var
  Image: TFPMemoryImage;
  PictureFormat: TPictureFormat;
  ReadName, Extension: string;
begin
  PictureFormat := csPictureFormats[FormatOf(FileName)];
  ReadName := FileName;
  Extension := LowerCase(ExtractFileExt(FileName));
  if (Extension = '') or (Pos(',' + Extension + ',', PictureFormat.Extensions) = 0) then
  begin
    ReadName := Folder + 'copy' + ExtractWord(1, PictureFormat.Extensions, [',']);
    WriteTextFile(ReadName, ReadTextFile(FileName), {IsAppend=}false);
  end;
  Image := TFPMemoryImage.Create(1, 1);
  try
    try
      if not LoadFPImageFromFile(Image, ReadName) then
        raise Exception.Create('unknown format');
    except
      on E: Exception do raise Exception.Create('it cannot be read: ' + E.Message);
    end;
    if PictureFormat.HasAlpha then Flatten(Image);
    LoadImageIntoVolume(Image, Volume);
  finally
    Image.Free;
  end;
end;

// Writes the picture into the folder PicturesFolder; returns the line about it.
function ShowPicture(const FileName, PicturesFolder: string; MaxSide: integer): string;
const
  csUnfinishedFile = 'unfinished.png';
var
  Folder: string;
  Number, Width, Height, LongestSide: integer;
  Volume: TNNetVolume;
  Picture: TNCPicture;
  IsShown: boolean;
begin
  FormatOf(FileName); // before the count: a wrong file is reported as such
  Folder := NewPictureFolder(PicturesFolder, Number);
  if Folder = '' then raise Exception.CreateFmt('a command block shows up to %d' +
    ' pictures; show it in the next block', [csMaxBlockPictures]);
  IsShown := false;
  Volume := TNNetVolume.Create();
  try
    LoadPicture(FileName, Folder, Volume);
    Width := Volume.SizeX;
    Height := Volume.SizeY;
    LongestSide := Max(Width, Height);
    if LongestSide > MaxSide then
      ResizeImagePIL(Volume, Volume, Max(1, Round(Width * MaxSide / LongestSide)),
        Max(1, Round(Height * MaxSide / LongestSide)), irfLanczos, {RoundToBytes=}true);
    SaveImageFromVolumeIntoPNGFile(Volume, Folder + csUnfinishedFile,
      {pByteSamples=}true);
    WriteTextFile(Folder + csSourceFile, Format('%dx%d'#10'%s', [Width, Height,
      FileName]), {IsAppend=}false);
    if not RenameFile(Folder + csUnfinishedFile, Folder + csPictureFile) then
      raise Exception.Create('the picture could not be written');
    IsShown := ReadPicture(Folder, Picture);
    if not IsShown then raise Exception.CreateFmt('as PNG it has more than %d bytes;' +
      ' use a smaller --max-side', [csMaxPictureBytes]);
    Result := PictureLine(Number, Picture);
  finally
    Volume.Free;
    if not IsShown then DeleteFolder(Folder);
  end;
end;

// Returns the exit code.
function ShowPictures(const Options: TShowOptions): integer;
var
  FileName, Folder: string;
begin
  Folder := GetEnvironmentVariable(csPicturesVariable);
  if Folder = '' then
  begin
    WriteLn(StdErr, csNoPicturesMessage);
    exit(csNoPicturesExitCode);
  end;
  Result := 0;
  for FileName in Options.FileNames do
  try
    WriteLn(ShowPicture(FileName, Folder, Options.MaxSide));
  except
    on E: Exception do
    begin
      WriteLn(StdErr, 'ncshow: ', FileName, ' is not shown: ', E.Message);
      Result := csFailedExitCode;
    end;
  end;
end;

// A picture in one color; Depth 4 has an alpha channel.
procedure SavePicture(const FileName: string; Width, Height, Depth: integer;
  Red, Green, Blue: TNeuralFloat; Alpha: TNeuralFloat = 255);
var
  Volume: TNNetVolume;
  X, Y: integer;
begin
  Volume := TNNetVolume.Create(Width, Height, Depth);
  try
    for Y := 0 to Height - 1 do
      for X := 0 to Width - 1 do
      begin
        Volume[X, Y, 0] := Red;
        Volume[X, Y, 1] := Green;
        Volume[X, Y, 2] := Blue;
        if Depth = 4 then Volume[X, Y, 3] := Alpha;
      end;
    SaveImageFromVolumeIntoFile(Volume, FileName);
  finally
    Volume.Free;
  end;
end;

procedure TestShow(const Folder: string);
var
  BlockFolder: string;
  BlockCount: integer = 0;

  procedure StartBlock();
  begin
    Inc(BlockCount);
    BlockFolder := Folder + 'block' + IntToStr(BlockCount) + PathDelim;
    CreateDir(BlockFolder);
  end;

  // The line about the picture, or the error.
  function Show(const FileName: string; MaxSide: integer = csDefaultMaxSide): string;
  begin
    try
      Result := ShowPicture(Folder + FileName, BlockFolder, MaxSide);
    except
      on E: Exception do Result := 'Error: ' + E.Message;
    end;
    Result := StringReplace(Result, Folder, '', []);
  end;

  // The picture Number was written, with about this color in its middle.
  function HasColor(Number: integer; Red, Green, Blue: TNeuralFloat): boolean;
  var
    Volume: TNNetVolume;
    X, Y: integer;
  begin
    Volume := TNNetVolume.Create();
    try
      LoadImageFromFileIntoVolume(BlockFolder + IntToStr(Number) + PathDelim +
        csPictureFile, Volume, {pWithAlpha=}true);
      X := Volume.SizeX div 2;
      Y := Volume.SizeY div 2;
      Result := (Abs(Volume[X, Y, 0] - Red) < 4) and (Abs(Volume[X, Y, 1] - Green) < 4)
        and (Abs(Volume[X, Y, 2] - Blue) < 4) and (Volume[X, Y, 3] = 255);
    finally
      Volume.Free;
    end;
  end;

  procedure CheckLine(const Line, Expected: string);
  begin
    Check(Line = Expected, 'expected "' + Expected + '": ' + Line);
  end;

begin
  SavePicture(Folder + 'large.png', 2000, 1000, 3, 200, 100, 50);
  SavePicture(Folder + 'small.png', 30, 20, 3, 10, 20, 30);
  SavePicture(Folder + 'clear.png', 30, 20, 4, 200, 0, 0, 51);
  SavePicture(Folder + 'thin.bmp', 300, 2, 3, 0, 250, 0);
  SavePicture(Folder + 'photo.jpg', 40, 30, 3, 90, 90, 90);
  RenameFile(Folder + 'photo.jpg', Folder + 'photo.png');
  WriteTextFile(Folder + 'text.png', 'no picture', false);
  WriteTextFile(Folder + 'cut.png', Copy(ReadTextFile(Folder + 'large.png'), 1, 60),
    false);
  StartBlock();
  CheckLine(Show('large.png'), 'Picture 1: large.png, 2000x1000, sent as 1568x784');
  Check(HasColor(1, 200, 100, 50), 'color of a picture that was scaled down');
  CheckLine(Show('small.png'), 'Picture 2: small.png, 30x20, sent as 30x20');
  CheckLine(Show('clear.png'), 'Picture 3: clear.png, 30x20, sent as 30x20');
  Check(HasColor(3, 244, 204, 204), 'a transparent picture is put over white');
  Check(Pos('no PNG, JPEG', Show('text.png')) > 0, 'a text file is refused');
  Check(Pos('cannot be read', Show('cut.png')) > 0, 'a cut file is refused');
  CheckLine(Show('none.png'), 'Error: there is no such file');
  CheckLine(Show(''), 'Error: it is a folder');
  CheckLine(Show('small.png', 15), 'Picture 4: small.png, 30x20, sent as 15x10');
  Check(Pos('up to 4 pictures', Show('small.png')) > 0, 'the fifth picture is refused');
  StartBlock();
  CheckLine(Show('thin.bmp', 100), 'Picture 1: thin.bmp, 300x2, sent as 100x1');
  Check(HasColor(1, 0, 250, 0), 'color of a BMP file');
  CheckLine(Show('photo.png'), 'Picture 2: photo.png, 40x30, sent as 40x30');
  Check(HasColor(2, 90, 90, 90), 'a JPEG file with a wrong extension');
  BlockFolder := Folder + 'gone';
  Check(Pos('only while its command block', Show('small.png')) > 0,
    'the folder of the block is gone');
end;

procedure TestWithoutFolder();
var
  CommandResult: TNCCommandResult;
begin
  SetCommandVariable(csPicturesVariable, '');
  CommandResult := RunShellCommands('ncshow a.png', 10, 1000);
  Check((CommandResult.ExitCode = csNoPicturesExitCode) and
    (Trim(CommandResult.Output) = csNoPicturesMessage),
    'a model that takes no pictures: ' + CommandResult.Output);
end;

begin
  if ParamStr(1) = '--describe' then WriteLn(csDescription)
  else if (ParamStr(1) = '--help') or (ParamStr(1) = '-h') then PrintUsage()
  else if ParamStr(1) = '--selftest' then
  begin
    TestInTemporaryFolder(@TestShow);
    TestWithoutFolder();
    if not ChecksPassed() then Halt(csFailedExitCode);
  end
  else Halt(ShowPictures(ReadOptions()));
end.
