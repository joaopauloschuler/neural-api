unit ncpictures;

(*
ncpictures: the way of a picture from the tool ncshow to the next message. Each
command block gets a folder of its own, named in NEURALCODER_PICTURES. ncshow puts
its pictures into the numbered folders 1, 2, ... of it, and the program that ran the
block takes them from there. No text that a command prints attaches a picture.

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
  csPicturesVariable = 'NEURALCODER_PICTURES';
  // The files of a numbered folder: the picture, complete once it has this name,
  // and the size and the name of the file it was made from, one line each.
  csPictureFile = 'picture.png';
  csSourceFile = 'source.txt';
  // With csMaxPictures of ncconversation a request stays far below 20 pictures, above
  // which the Anthropic API refuses large ones; a model compares few at a time.
  csMaxBlockPictures = 4;
  // The Anthropic API takes 10 MB per picture in base64, which adds a third.
  csMaxPictureBytes = 7500000;
  csMaxPictureSide = 8000; // of the Anthropic API

// RunShellCommands for a block that may show pictures. Pictures is empty when
// TakesPictures is false or the run was stopped.
function RunWithPictures(const Commands: string; TakesPictures: boolean;
  TimeoutSeconds, MaxOutputChars: integer; const WorkingDirectory: string;
  StopCheck: TNCStopCheck; out Pictures: TNCPictures;
  OnOutput: TNCTextEvent = nil; OnWait: TNCWaitEvent = nil): TNCCommandResult;
// A new temporary folder for one command block that only this user can enter, with a
// path delimiter; '' when there can be none.
function CreateBlockFolder(const Prefix: string): string;
// Creates the first free numbered folder in Folder. Returns its path with a path
// delimiter, or '' when there are csMaxBlockPictures already.
function NewPictureFolder(const Folder: string; out Number: integer): string;
// The picture in a numbered folder; false when it is no PNG within the limits.
function ReadPicture(const Folder: string; out Picture: TNCPicture): boolean;
// Whether FileName is a file, not a pipe or a device, of at most MaxBytes. A symbolic
// link is one only with FollowLink.
function IsRegularFile(const FileName: string; MaxBytes: Int64;
  FollowLink: boolean = false): boolean;
// The line that tells the model about a picture.
function PictureLine(Number: integer; const Picture: TNCPicture): string;

implementation

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF}
  Classes, SysUtils, StrUtils, ncfiles;

const
  csMaxNameBytes = 200;
  csMaxSourceFileBytes = 65536;

function CreateBlockFolder(const Prefix: string): string;
const
  csMaxTries = 100; // another program may take the name first
var
  TryCnt: integer;
begin
  for TryCnt := 1 to csMaxTries do
  begin
    Result := GetTempFileName('', Prefix);
    {$IFDEF UNIX}
    if FpMkdir(Result, &700) = 0 then exit(Result + PathDelim);
    {$ELSE}
    if CreateDir(Result) then exit(Result + PathDelim);
    {$ENDIF}
  end;
  Result := '';
end;

function IsRegularFile(const FileName: string; MaxBytes: Int64;
  FollowLink: boolean): boolean;
{$IFDEF UNIX}
var
  Info: TStat;
begin
  if FollowLink then Result := FpStat(FileName, Info) = 0
  else Result := FpLstat(FileName, Info) = 0;
  Result := Result and FpS_ISREG(Info.st_mode) and (Info.st_size <= MaxBytes);
end;
{$ELSE}
var
  Found: TSearchRec;
begin
  Result := (FindFirst(FileName, faAnyFile, Found) = 0) and
    ((Found.Attr and faDirectory) = 0) and (FollowLink or
    ((Found.Attr and faSymLink) = 0)) and (Found.Size <= MaxBytes);
  FindClose(Found);
end;
{$ENDIF}

// The size in the header of a PNG file; false for any other or an incomplete one.
function ReadPNGSize(const PNG: string; out Width, Height: integer): boolean;
const
  csStart = #137'PNG'#13#10#26#10#0#0#0#13'IHDR';
  csEnd = #0#0#0#0'IEND'#$AE#$42#$60#$82;

  function NumberAt(Position: integer): cardinal;
  begin
    Result := BEtoN(PCardinal(@PNG[Position])^);
  end;

begin
  Width := 0;
  Height := 0;
  // Not AnsiStartsStr and AnsiEndsStr: they stop comparing at a #0.
  if (Length(PNG) < Length(csStart) + 8 + Length(csEnd)) or
    (Copy(PNG, 1, Length(csStart)) <> csStart) or
    (RightStr(PNG, Length(csEnd)) <> csEnd) or
    (NumberAt(Length(csStart) + 1) > csMaxPictureSide) or
    (NumberAt(Length(csStart) + 5) > csMaxPictureSide) then exit(false);
  Width := NumberAt(Length(csStart) + 1);
  Height := NumberAt(Length(csStart) + 5);
  Result := (Width > 0) and (Height > 0);
end;

// Name as a part of one line, with ? for a control character.
function PictureName(const Name: string): string;
var
  Position: integer;
begin
  Result := Name;
  for Position := 1 to Length(Result) do
    if Result[Position] in [#0..#31, #127] then Result[Position] := '?';
  Result := CutLine(Result, csMaxNameBytes);
  if Result = '' then Result := 'picture';
end;

function ReadPicture(const Folder: string; out Picture: TNCPicture): boolean;
var
  Source, Size: string;
begin
  Picture := Default(TNCPicture);
  // Not a symbolic link to another folder either.
  if ((FileGetAttr(ExcludeTrailingPathDelimiter(Folder)) and
    (faDirectory or faSymLink)) <> faDirectory) or
    not IsRegularFile(Folder + csPictureFile, csMaxPictureBytes) then exit(false);
  Source := '';
  try
    Picture.PNG := ReadTextFile(Folder + csPictureFile, csMaxPictureBytes);
    if IsRegularFile(Folder + csSourceFile, csMaxSourceFileBytes) then
      Source := ReadTextFile(Folder + csSourceFile, csMaxSourceFileBytes);
  except
    // A process that the block left behind may change the files meanwhile.
    on EStreamError do exit(false);
    on EInOutError do exit(false);
  end;
  Result := ReadPNGSize(Picture.PNG, Picture.Width, Picture.Height);
  if not Result then exit;
  Size := Copy2SymbDel(Source, #10);
  Picture.OriginalWidth := StrToIntDef(Copy2SymbDel(Size, 'x'), 0);
  Picture.OriginalHeight := StrToIntDef(Size, 0);
  Picture.Name := PictureName(Source);
end;

function PictureLine(Number: integer; const Picture: TNCPicture): string;
begin
  Result := Format('Picture %d: %s, %dx%d, sent as %dx%d', [Number, Picture.Name,
    Picture.OriginalWidth, Picture.OriginalHeight, Picture.Width, Picture.Height]);
end;

function NumberedFolder(const Folder: string; Number: integer): string;
begin
  Result := IncludeTrailingPathDelimiter(Folder) + IntToStr(Number) + PathDelim;
end;

function NewPictureFolder(const Folder: string; out Number: integer): string;
begin
  // Creating a folder fails when it exists: calls at the same time do not share one.
  Number := 0;
  while Number < csMaxBlockPictures do
  begin
    Inc(Number);
    Result := NumberedFolder(Folder, Number);
    if CreateDir(ExcludeTrailingPathDelimiter(Result)) then exit;
    if not DirectoryExists(Result) then
      raise EInOutError.Create('cannot write to the folder of ' + csPicturesVariable +
        ', which exists only while its command block runs');
  end;
  Result := '';
end;

function TakePictures(const Folder: string): TNCPictures;
var
  Number: integer;
  Picture: TNCPicture;
begin
  Result := nil;
  for Number := 1 to csMaxBlockPictures do
    if ReadPicture(NumberedFolder(Folder, Number), Picture) then
      Insert(Picture, Result, Length(Result));
end;

function RunWithPictures(const Commands: string; TakesPictures: boolean;
  TimeoutSeconds, MaxOutputChars: integer; const WorkingDirectory: string;
  StopCheck: TNCStopCheck; out Pictures: TNCPictures;
  OnOutput: TNCTextEvent; OnWait: TNCWaitEvent): TNCCommandResult;
var
  Folder: string;
begin
  Pictures := nil;
  Folder := '';
  if TakesPictures then Folder := CreateBlockFolder('ncpictures');
  // Also without a folder: this program may itself be a command of a NeuralCoder.
  SetCommandVariable(csPicturesVariable, Folder);
  try
    Result := RunShellCommands(Commands, TimeoutSeconds, MaxOutputChars,
      WorkingDirectory, StopCheck, OnOutput, OnWait);
    if (Folder <> '') and not Result.Stopped then Pictures := TakePictures(Folder);
  finally
    SetCommandVariable(csPicturesVariable, '');
    if Folder <> '' then DeleteFolder(Folder);
  end;
end;

end.
