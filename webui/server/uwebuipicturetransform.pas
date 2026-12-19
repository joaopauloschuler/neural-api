unit uwebuipicturetransform;

(*
uwebuipicturetransform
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
*)

{$mode objfpc}{$H+}
{$modeswitch advancedrecords}

interface

uses
  fpjson, neuralvolume, neuralpretrained, uwebuiupscale;

type
  TWebUIPictureGeometry = record
    AspectWidth, AspectHeight, Width, Height: integer;
    // RGB pixels in the input, output and full-image work buffers, excluding codecs and net.
    WorkingPixels: integer;
  end;

  TWebUIPictureAspect = (wpaKeep, wpaCenterCrop, wpaMakeSquare);
  TWebUIPicturePadding = (wppBlack, wppGray);
  TWebUIPictureSize = (wpsKeep, wpsResize, wpsModel2x);
  TWebUIPictureFilter = (wpfNearest, wpfBilinear, wpfBicubic, wpfLanczos);

  TWebUIPictureTransform = record
  private
    FAspect: TWebUIPictureAspect;
    FPadding: TWebUIPicturePadding;
    FSize: TWebUIPictureSize;
    FWidth, FHeight: integer;
    FFilter: TWebUIPictureFilter;
    procedure RequireChange();
  public
    ModelId: string;  // the route fills in the default id after resolving the entry
    function UsesModel(): boolean;
    function AsJSON(): TJSONObject;
    // Checks every stage before allocation. Raises EWebUIDatasetRefused.
    function Geometry(InputWidth, InputHeight: integer): TWebUIPictureGeometry;
    // Returns a new RGB picture (0..255). Caller frees it. Borrows Picture and Upscaler.
    function Apply(Picture: TNNetVolume; Upscaler: TWebUIUpscaler = nil;
      OnTile: TNNetTileEvent = nil): TNNetVolume;
  end;

// Reads the transform fields only. The route checks unknown fields and model availability.
function ReadPictureTransform(RequestObject: TJSONObject): TWebUIPictureTransform;

implementation

uses
  SysUtils, StrUtils, Math, neuralimageresize, uwebuicheckpoints, uwebuidatasets,
  uwebuijobs, uwebuioutputs, uwebuiuploads;

const
  csAspectNames: array[TWebUIPictureAspect] of string =
    ('keep', 'center_crop', 'make_square');
  csPaddingNames: array[TWebUIPicturePadding] of string = ('black', 'gray');
  csPaddingValues: array[TWebUIPicturePadding] of integer = (0, 127);
  csSizeNames: array[TWebUIPictureSize] of string = ('keep', 'resize', 'model_2x');
  csFilterNames: array[TWebUIPictureFilter] of string =
    ('nearest', 'bilinear', 'bicubic', 'lanczos');
  csFilters: array[TWebUIPictureFilter] of TImageResampleFilter =
    (irfNearest, irfBilinear, irfBicubic, irfLanczos);

function CheckedPixels(Width, Height: integer; const Stage: string): integer;
begin
  try
    Result := CheckImageSize(Width, Height, csWebUIMaxUploadSide, csWebUIMaxUploadPixels);
    if Result > 0 then exit;
  except
    on E: EWebUIUploadRefused do
      raise EWebUIDatasetRefused.Create(400, 'transform_size_invalid', Stage +
        ' exceeds the picture limits. ' + E.Message);
  end;
  raise EWebUIDatasetRefused.Create(400, 'transform_size_invalid', Stage +
    ' must have at least one pixel on each side.');
end;

function ReadPictureTransform(RequestObject: TJSONObject): TWebUIPictureTransform;
var
  ModelNode: TJSONData;

  function Choice(const Name: string; const Choices: array of string;
    DefaultPos: integer): integer;
  var
    Node: TJSONData;
  begin
    Node := FindRequestValue(RequestObject, Name);
    if Node = nil then Exit(DefaultPos);
    if Node is TJSONString then
    begin
      Result := IndexStr(Node.AsString, Choices);
      if Result >= 0 then exit;
    end;
    raise EWebUIDatasetRefused.Create(400, 'invalid_transform', Format(
      '"%s" must be %s.', [Name, WebUIListText(Choices, true, ' or ')]));
  end;

  function Side(const Name: string): integer;
  var
    Node: TJSONData;
  begin
    Node := RequestObject.Find(Name);
    if not IsWebUINumberIn(Node, 1, csWebUIMaxUploadSide, true) then
      raise EWebUIDatasetRefused.Create(400, 'transform_size_invalid', Format(
        'Give "%s" as a whole number from 1 to %d.', [Name, csWebUIMaxUploadSide]));
    Result := Round(Node.AsFloat);
  end;

  procedure RefuseUnused(const Name, Setting, Value: string);
  begin
    if FindRequestValue(RequestObject, Name) <> nil then
      raise EWebUIDatasetRefused.Create(400, 'invalid_transform', Format(
        'Use "%s" only when "%s" is "%s".', [Name, Setting, Value]));
  end;

begin
  Result := Default(TWebUIPictureTransform);
  Result.FAspect := TWebUIPictureAspect(Choice('aspect', csAspectNames, Ord(wpaKeep)));
  Result.FSize := TWebUIPictureSize(Choice('size', csSizeNames, Ord(wpsKeep)));
  Result.RequireChange();
  if Result.FAspect = wpaMakeSquare then
    Result.FPadding := TWebUIPicturePadding(Choice('padding', csPaddingNames, Ord(wppBlack)))
  else RefuseUnused('padding', 'aspect', 'make_square');
  if Result.FSize = wpsResize then
  begin
    Result.FWidth := Side('width');
    Result.FHeight := Side('height');
    CheckedPixels(Result.FWidth, Result.FHeight, 'The resized picture');
    Result.FFilter := TWebUIPictureFilter(Choice('filter', csFilterNames, Ord(wpfBilinear)));
  end
  else
  begin
    RefuseUnused('width', 'size', 'resize');
    RefuseUnused('height', 'size', 'resize');
    RefuseUnused('filter', 'size', 'resize');
  end;
  if Result.UsesModel() then
  begin
    ModelNode := FindRequestValue(RequestObject, 'model');
    if ModelNode = nil then exit;
    if not (ModelNode is TJSONString) or (Trim(ModelNode.AsString) = '') then
      raise EWebUIDatasetRefused.Create(400, 'invalid_model',
        'Give the id of an image enlarge model in "model".');
    Result.ModelId := ModelNode.AsString;
  end
  else RefuseUnused('model', 'size', 'model_2x');
end;

procedure TWebUIPictureTransform.RequireChange();
begin
  if (FAspect = wpaKeep) and (FSize = wpsKeep) then
    raise EWebUIDatasetRefused.Create(400, 'invalid_transform',
      'Choose a change to the aspect ratio or picture size.');
end;

function TWebUIPictureTransform.UsesModel(): boolean;
begin
  Result := FSize = wpsModel2x;
end;

function TWebUIPictureTransform.AsJSON(): TJSONObject;
begin
  Result := TJSONObject.Create(['aspect', csAspectNames[FAspect],
    'size', csSizeNames[FSize]]);
  if FAspect = wpaMakeSquare then Result.Add('padding', csPaddingNames[FPadding]);
  if FSize = wpsResize then
  begin
    Result.Add('width', FWidth);
    Result.Add('height', FHeight);
    Result.Add('filter', csFilterNames[FFilter]);
  end;
  if UsesModel() and (ModelId <> '') then Result.Add('model', ModelId);
end;

function TWebUIPictureTransform.Geometry(InputWidth,
  InputHeight: integer): TWebUIPictureGeometry;
var
  AspectPixels: integer;
begin
  RequireChange();
  AspectPixels := CheckedPixels(InputWidth, InputHeight, 'The source picture');
  Result.WorkingPixels := AspectPixels;
  Result.AspectWidth := InputWidth;
  Result.AspectHeight := InputHeight;
  if FAspect <> wpaKeep then
  begin
    if FAspect = wpaCenterCrop then Result.AspectWidth := Min(InputWidth, InputHeight)
    else Result.AspectWidth := Max(InputWidth, InputHeight);
    Result.AspectHeight := Result.AspectWidth;
    AspectPixels := CheckedPixels(Result.AspectWidth, Result.AspectHeight,
      'The square picture');
    Inc(Result.WorkingPixels, AspectPixels);
  end;
  Result.Width := Result.AspectWidth;
  Result.Height := Result.AspectHeight;
  case FSize of
    wpsResize:
      begin
        Result.Width := FWidth;
        Result.Height := FHeight;
        // ResizeImagePIL holds all the rows at the new width before it resizes vertically.
        Inc(Result.WorkingPixels, CheckedPixels(Result.Width, Result.AspectHeight,
          'The intermediate picture during resizing'));
      end;
    wpsModel2x:
      begin
        Result.Width := Result.AspectWidth * csWebUICAISuperResolutionScale;
        Result.Height := Result.AspectHeight * csWebUICAISuperResolutionScale;
        Inc(Result.WorkingPixels, AspectPixels);  // the session's normalised input
      end;
  end;
  if FSize <> wpsKeep then
    Inc(Result.WorkingPixels, CheckedPixels(Result.Width, Result.Height, 'The output picture'));
end;

function TWebUIPictureTransform.Apply(Picture: TNNetVolume; Upscaler: TWebUIUpscaler;
  OnTile: TNNetTileEvent): TNNetVolume;
var
  Shape: TWebUIPictureGeometry;
  Square, Source: TNNetVolume;
  ExtraX, ExtraY: integer;
begin
  if (Picture = nil) or (Picture.Depth <> 3) then
    raise EWebUIDatasetRefused.Create(400, 'dataset_picture_invalid',
      'The transform needs an RGB picture.');
  Shape := Geometry(Picture.SizeX, Picture.SizeY);
  if UsesModel() and ((Upscaler = nil) or
    (Upscaler.Scale() <> csWebUICAISuperResolutionScale)) then
    raise EWebUIDatasetRefused.Create(400, 'invalid_model',
      'Choose an image enlarge model that doubles both sides.');
  Source := Picture;
  Square := nil;
  try
    if FAspect <> wpaKeep then
    begin
      Square := TNNetVolume.Create;
      if FAspect = wpaCenterCrop then
        Square.CopyCropping(Picture, (Picture.SizeX - Shape.AspectWidth) div 2,
          (Picture.SizeY - Shape.AspectHeight) div 2, Shape.AspectWidth, Shape.AspectHeight)
      else
      begin
        Square.ReSize(Shape.AspectWidth, Shape.AspectHeight, 3);
        Square.Fill(csPaddingValues[FPadding]);
        ExtraX := Shape.AspectWidth - Picture.SizeX;
        ExtraY := Shape.AspectHeight - Picture.SizeY;
        PasteOutpaintOriginal(Picture, ExtraX div 2, ExtraY div 2,
          ExtraX - ExtraX div 2, ExtraY - ExtraY div 2, 0, Square);
      end;
      Source := Square;
    end;
    case FSize of
      wpsKeep:
        begin
          Result := Square;
          Square := nil;
        end;
      wpsResize:
        begin
          Result := TNNetVolume.Create;
          try
            ResizeImagePIL(Source, Result, Shape.Width, Shape.Height, csFilters[FFilter], true);
          except
            Result.Free;
            raise;
          end;
        end;
      wpsModel2x:
        begin
          Result := Upscaler.Upscale(Source, OnTile);
          if (Result = nil) or (Result.SizeX <> Shape.Width) or
            (Result.SizeY <> Shape.Height) or (Result.Depth <> 3) then
          begin
            Result.Free;
            raise Exception.Create('The image enlarge model returned the wrong picture size.');
          end;
          TNNetVolume.ReluL(Result.DataPtr, Result.DataPtr, 0, 255, 0, Result.Size);
        end;
    end;
  finally
    Square.Free;
  end;
end;

end.
