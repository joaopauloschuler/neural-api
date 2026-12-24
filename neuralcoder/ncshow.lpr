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
  // Not neuraldatasets for the files: it brings neuralnetwork, and with it OpenCL.
  Classes, SysUtils, StrUtils, Math, FPimage, FPReadPNG, FPReadJPEG, FPReadGif,
  FPReadBMP, FPWritePNG, FPWriteJPEG, FPWriteBMP, neuralvolume, neuralimageresize,
  ncbackend, nccommand, ncfiles, ncpictures, nctext, nctesting;

const
  csUsage = 'ncshow FILE... [--max-side N]';
  csDescription = 'ncshow: shows picture files (PNG, JPEG, BMP, GIF) to you: ' + csUsage;
  // The longest side that every Anthropic model takes; the newer ones take 2576
  // pixels, for up to three times the tokens. Source: "Resolution and token cost" in
  // platform.claude.com/docs/en/build-with-claude/vision
  csDefaultMaxSide = 1568;
  // A picture takes up to 20 bytes per pixel here: 8 decoded, then 12 as a volume.
  csMaxPixels = 50000000;
  csMaxFileBytes = 4 * csMaxPixels + 65536; // as BMP, the largest of the formats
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
    Start: string; // the first bytes of a file
    Reader: TFPCustomImageReaderClass;
    HasAlpha: boolean;
  end;

  // Refuses a size above csMaxPixels, which a small file can declare, before the image
  // reader allocates the pixels: SetSize of TFPMemoryImage counts bytes in 32 bits.
  // Coded by Claude (AI).
  TLimitedImage = class(TFPMemoryImage)
  public
    procedure SetSize(AWidth, AHeight: integer); override;
  end;

const
  csPictureFormats: array[0..3] of TPictureFormat = (
    (Start: #137'PNG'#13#10#26#10; Reader: TFPReaderPNG; HasAlpha: true),
    (Start: #255#216#255; Reader: TFPReaderJPEG; HasAlpha: false),
    (Start: 'GIF8'; Reader: TFPReaderGif; HasAlpha: true),
    // The fourth byte of a pixel has no agreed meaning in this format.
    (Start: 'BM'; Reader: TFPReaderBMP; HasAlpha: false));

procedure CheckPixels(Width, Height: integer);
begin
  if (Width < 0) or (Height < 0) or (Int64(Width) * Height > csMaxPixels) then
    raise Exception.CreateFmt('%ux%u is more than %d pixels',
      [Width, Height, csMaxPixels]);
end;

procedure TLimitedImage.SetSize(AWidth, AHeight: integer);
begin
  CheckPixels(AWidth, AHeight);
  inherited SetSize(AWidth, AHeight);
end;

procedure PrintUsage();
begin
  WriteLn('Usage: ', csUsage);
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
      Fail(UnknownOptionText(ParamStr(ArgPos), ['--max-side'], csUsage))
    else Insert(ParamStr(ArgPos), Result.FileNames, Length(Result.FileNames));
    Inc(ArgPos);
  end;
  if Length(Result.FileNames) = 0 then Fail('no file given. Usage: ' + csUsage);
end;

// The position in csPictureFormats; raises an exception for another file.
function FormatOf(const FileName: string): integer;
var
  Source: TFileStream;
  Start: string;
begin
  if DirectoryExists(FileName) then raise Exception.Create('it is a folder');
  if not FileExists(FileName) then raise Exception.Create('there is no such file');
  // Opening a pipe would wait for a writer.
  if not IsRegularFile(FileName, csMaxFileBytes, {FollowLink=}true) then
    raise Exception.CreateFmt('it is no regular file of up to %d bytes',
      [csMaxFileBytes]);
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

// Volume becomes the picture as RGB over a white background, 0..255.
procedure ImageToVolume(Image: TFPMemoryImage; HasAlpha: boolean; Volume: TNNetVolume);
var
  X, Y, RawPos: integer;
  Color: TFPColor;

  function OverWhite(Sample: word): integer;
  begin
    Result := ((Sample shr 8) * integer(Color.alpha) + 255 *
      (alphaOpaque - Color.alpha) + alphaOpaque div 2) div alphaOpaque;
  end;

begin
  Volume.ReSize(Image.Width, Image.Height, 3);
  RawPos := 0;
  for Y := 0 to Image.Height - 1 do
    for X := 0 to Image.Width - 1 do
    begin
      Color := Image.Colors[X, Y];
      if not HasAlpha then Color.alpha := alphaOpaque;
      Volume.FData[RawPos] := OverWhite(Color.red);
      Volume.FData[RawPos + 1] := OverWhite(Color.green);
      Volume.FData[RawPos + 2] := OverWhite(Color.blue);
      Inc(RawPos, 3);
    end;
end;

// Writes a volume of RGB or RGBA bytes; the extension of FileName gives the format.
procedure SaveVolume(Volume: TNNetVolume; const FileName: string);
var
  Image: TFPMemoryImage;
  Writer: TFPWriterPNG;
  X, Y: integer;

  function Sample(Channel: integer): word;
  begin
    Result := Round(Volume[X, Y, Channel]) * 257;
  end;

begin
  Writer := nil;
  Image := TFPMemoryImage.Create(Volume.SizeX, Volume.SizeY);
  try
    for Y := 0 to Volume.SizeY - 1 do
      for X := 0 to Volume.SizeX - 1 do
        if Volume.Depth = 4 then
          Image.Colors[X, Y] := FPColor(Sample(0), Sample(1), Sample(2), Sample(3))
        else Image.Colors[X, Y] := FPColor(Sample(0), Sample(1), Sample(2));
    if ExtractFileExt(FileName) = '.png' then
    begin
      Writer := TFPWriterPNG.Create();
      Writer.WordSized := false;
      Writer.UseAlpha := Volume.Depth = 4;
      Image.SaveToFile(FileName, Writer);
    end
    else Image.SaveToFile(FileName);
  finally
    Writer.Free;
    Image.Free;
  end;
end;

// Loads FileName as opaque RGB.
procedure LoadPicture(const FileName: string; Volume: TNNetVolume);
var
  Image: TLimitedImage;
  Source: TFileStream;
  Reader: TFPCustomImageReader;
  PictureFormat: TPictureFormat;
begin
  PictureFormat := csPictureFormats[FormatOf(FileName)];
  Source := nil;
  Reader := PictureFormat.Reader.Create();
  Image := TLimitedImage.Create(0, 0);
  try
    try
      Source := TFileStream.Create(FileName, fmOpenRead or fmShareDenyNone);
      if Reader is TFPReaderJPEG then
      begin
        TFPReaderJPEG(Reader).Performance := jpBestQuality;
        // It decodes a progressive file before it sets the size of the image.
        with PictureFormat.Reader.ImageSize(Source) do CheckPixels(X, Y);
      end;
      Image.LoadFromStream(Source, Reader);
      if Image.Width * Image.Height = 0 then
        raise Exception.Create('it holds no picture');
    except
      on E: Exception do raise Exception.Create('it cannot be read: ' + E.Message);
    end;
    ImageToVolume(Image, PictureFormat.HasAlpha, Volume);
  finally
    Image.Free;
    Reader.Free;
    Source.Free;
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
    LoadPicture(FileName, Volume);
    Width := Volume.SizeX;
    Height := Volume.SizeY;
    LongestSide := Max(Width, Height);
    if LongestSide > MaxSide then
      ResizeImagePIL(Volume, Volume, Max(1, Round(Width * MaxSide / LongestSide)),
        Max(1, Round(Height * MaxSide / LongestSide)), irfLanczos, {RoundToBytes=}true);
    SaveVolume(Volume, Folder + csUnfinishedFile);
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
    SaveVolume(Volume, FileName);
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
    Image: TFPMemoryImage;
    Color: TFPColor;
  begin
    Image := TFPMemoryImage.Create(0, 0);
    try
      Image.LoadFromFile(BlockFolder + IntToStr(Number) + PathDelim + csPictureFile);
      Color := Image.Colors[Image.Width div 2, Image.Height div 2];
      Result := (Abs(Color.red shr 8 - Red) < 4) and (Abs(Color.green shr 8 - Green) < 4)
        and (Abs(Color.blue shr 8 - Blue) < 4) and (Color.alpha = alphaOpaque);
    finally
      Image.Free;
    end;
  end;

  procedure CheckLine(const Line, Expected: string);
  begin
    Check(Line = Expected, 'expected "' + Expected + '": ' + Line);
  end;

const
  // Files that declare 60000x60000 pixels: a progressive JPEG and a BMP.
  csHugeJPEG = #255#216#255#194#0#11#8#234#96#234#96#1#1#17#0#255#218#0#8#1#1#0#0#0#0;
  csHugeBMP = 'BM'#54#0#0#0#0#0#0#0#54#0#0#0#40#0#0#0#96#234#0#0#96#234#0#0#1#0#24#0 +
    #0#0#0#0#0#0#0#0#0#0#0#0#0#0#0#0#0#0#0#0#0#0#0#0;
{$IFDEF UNIX}
  csForgedName = 'a'#13'b'#10'Picture 2: c.png';
{$ENDIF}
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
  WriteTextFile(Folder + 'huge.jpg', csHugeJPEG, false);
  WriteTextFile(Folder + 'huge.bmp', csHugeBMP, false);
  CheckLine(Show('huge.jpg'), 'Error: it cannot be read: 60000x60000 is more than' +
    ' 50000000 pixels');
  CheckLine(Show('huge.bmp'), 'Error: it cannot be read: 60000x60000 is more than' +
    ' 50000000 pixels');
  CheckLine(Show('none.png'), 'Error: there is no such file');
  CheckLine(Show(''), 'Error: it is a folder');
  CheckLine(Show('small.png', 15), 'Picture 4: small.png, 30x20, sent as 15x10');
  Check(Pos('up to 4 pictures', Show('small.png')) > 0, 'the fifth picture is refused');
  StartBlock();
  CheckLine(Show('thin.bmp', 100), 'Picture 1: thin.bmp, 300x2, sent as 100x1');
  Check(HasColor(1, 0, 250, 0), 'color of a BMP file');
  CheckLine(Show('photo.png'), 'Picture 2: photo.png, 40x30, sent as 40x30');
  Check(HasColor(2, 90, 90, 90), 'a JPEG file with a wrong extension');
  {$IFDEF UNIX}
  RunShellCommands('mkfifo pipe; ln -s pipe link.png; ln -s small.png seen.png', 10,
    1000, Folder);
  Check(Pos('no regular file', Show('link.png')) > 0, 'a link to a pipe is refused');
  CheckLine(Show('seen.png'), 'Picture 3: seen.png, 30x20, sent as 30x20');
  WriteTextFile(Folder + csForgedName, ReadTextFile(Folder + 'small.png'), false);
  CheckLine(Show(csForgedName), 'Picture 4: a?b?Picture 2: c.png, 30x20, sent as' +
    ' 30x20');
  {$ENDIF}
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
  CommandResult := RunShellCommands('ncshow a.png --max 100', 10, 1000);
  Check((CommandResult.ExitCode = csFailedExitCode) and (Trim(CommandResult.Output) =
    'ncshow: unknown option --max; did you mean --max-side? Usage: ' + csUsage),
    'an unknown option is refused with a hint: ' + CommandResult.Output);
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
