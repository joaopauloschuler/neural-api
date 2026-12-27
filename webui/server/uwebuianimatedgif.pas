unit uwebuianimatedgif;

(*
uwebuianimatedgif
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


// uwebuianimatedgif -- the routes of Make an Animated GIF: a compute job turns
// JPEG pictures of one size, in the order of the request, into one GIF. No model
// is needed.
//   POST /api/animated-gif  {"pictures", "name", "frame_ms", "repeat",
//                            "back_and_forth"}
//   GET  /api/animated-gif  the limits of a request

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, fphttpserver, neuralvolume, uwebuihttp,
  uwebuijobs, uwebuioutputs, uwebuismallnetworks;

const
  csWebUIAnimatedGIFPath = '/api/animated-gif';
  csWebUIAnimatedGIFKind = 'animated_gif';
  csWebUIAnimatedGIFMinPictures = 2;
  csWebUIAnimatedGIFMaxPictures = 50;
  csWebUIAnimatedGIFMaxSide = 960;           // in pixels
  csWebUIAnimatedGIFMaxWidth = 640;
  // The widths the page offers; a request may have any up to the largest.
  csWebUIAnimatedGIFWidths: array[0..3] of integer = (240, 320, 480,
    csWebUIAnimatedGIFMaxWidth);
  csWebUIAnimatedGIFMinFrameMs = 100;
  csWebUIAnimatedGIFMaxFrameMs = 10000;
  // Base64 adds a third: the most pictures of this size fit in a body.
  csWebUIAnimatedGIFMaxPictureBytes = 460 * 1024;
  csWebUIAnimatedGIFMaxBodyBytes = 32 * 1024 * 1024;
  csWebUIAnimatedGIFPosterSide = 320;        // at most, in pixels

type
  TWebUIAnimatedGIFRequest = record
    SourceName: string;                      // of the first picture, or ''
    Pictures: TStringArray;                  // JPEG files
    FrameMs: integer;
    IsRepeated, IsBackAndForth: boolean;
  end;

  // Writes the GIF and its poster, the first picture.
  // Coded by Claude (AI).
  TWebUIAnimatedGIFJob = class(TWebUIOutputJob)
  private
    FRequest: TWebUIAnimatedGIFRequest;
    function FrameCount(): integer;
    procedure ReportFrame(FramePos, PicturePos: integer);
    procedure ReadPicture(PicturePos: integer; Picture: TNNetVolume);
    procedure SavePoster(Picture: TNNetVolume);
  protected
    procedure Finished(); override;
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(AStore: TWebUIOutputStore;
      const ARequest: TWebUIAnimatedGIFRequest; AStepDelayMs: integer);
  end;

  // The routes of Make an Animated GIF.
  TWebUIAnimatedGIFFeature = class(TWebUISmallNetworkFeature)
  private
    procedure HandleLimits(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleMake(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

implementation

uses
  neuraldatasets, neuralgif, uwebuicheckpoints, uwebuidatasets, uwebuiuploads;

const
  csRequestFields: array[0..4] of string = ('pictures', 'name', 'frame_ms',
    'repeat', 'back_and_forth');
  csMaxNameBytes = 200;
  csPosterExtension = 'poster.png';
  csSmallerAdvice = 'Choose fewer pictures or a smaller width.';

function UnreadablePictureText(PicturePos: integer): string;
begin
  Result := Format('Picture %d could not be read. Leave it out.', [PicturePos + 1]);
end;

// A stream with Bytes, for the caller to free.
function StreamOf(const Bytes: string): TMemoryStream;
begin
  Result := TMemoryStream.Create;
  Result.Write(PChar(Bytes)^, Length(Bytes));
end;

{ TWebUIAnimatedGIFJob }

constructor TWebUIAnimatedGIFJob.Create(AStore: TWebUIOutputStore;
  const ARequest: TWebUIAnimatedGIFRequest; AStepDelayMs: integer);
var
  ShownName: string;
begin
  ShownName := ARequest.SourceName;
  if ShownName = '' then
    ShownName := Format('%d pictures', [Length(ARequest.Pictures)]);
  inherited Create(csWebUIAnimatedGIFKind, WebUIJobTitle('Animated GIF',
    ShownName), AStore, TJSONObject.Create(['frame_ms', ARequest.FrameMs,
    'repeat', ARequest.IsRepeated, 'back_and_forth', ARequest.IsBackAndForth,
    'source', TJSONObject.Create(['kind', 'upload', 'name',
    ARequest.SourceName])]), 'gif', AStepDelayMs);
  FRequest := ARequest;
  FDoingText := 'making the GIF';
  FSmallerText := csSmallerAdvice;
end;

function TWebUIAnimatedGIFJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The GIF was not made (' + Reason + '). ' + csSmallerAdvice;
end;

function TWebUIAnimatedGIFJob.FrameCount(): integer;
begin
  Result := Length(FRequest.Pictures);
  // The way back shows neither the last nor the first picture twice.
  if FRequest.IsBackAndForth then Inc(Result, Result - 2);
end;

procedure TWebUIAnimatedGIFJob.ReportFrame(FramePos, PicturePos: integer);
var
  Detail: string;
begin
  Detail := Format('Picture %d of %d', [PicturePos + 1, Length(FRequest.Pictures)]);
  if FramePos > PicturePos then Detail := Detail + ', on the way back';
  ReportStep(FramePos / FrameCount(), FramePos + 1, FrameCount(), Detail);
end;

procedure TWebUIAnimatedGIFJob.ReadPicture(PicturePos: integer;
  Picture: TNNetVolume);
var
  Data: TMemoryStream;
  ImageFormat: TWebUIImageFormat;
begin
  Data := StreamOf(FRequest.Pictures[PicturePos]);
  try
    try
      ReadDatasetPicture(Data, Picture, ImageFormat);
    except
      on E: EWebUIUploadRefused do
        raise EWebUIOutputError.Create(UnreadablePictureText(PicturePos));
    end;
  finally
    Data.Free;
  end;
end;

procedure TWebUIAnimatedGIFJob.SavePoster(Picture: TNNetVolume);
var
  Poster: TNNetVolume;
begin
  Poster := TNNetVolume.Create;
  try
    Poster.Copy(Picture);
    ShrinkDatasetPicture(Poster, csWebUIAnimatedGIFPosterSide);
    AddCompanion('poster', csPosterExtension);
    SaveImageFromVolumeIntoPNGFile(Poster, CompanionTempName(csPosterExtension),
      true);
  finally
    Poster.Free;
  end;
end;

procedure TWebUIAnimatedGIFJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
const
  csLoopCounts: array[boolean] of integer = (-1, 0);
var
  Stream: TFileStream;
  Writer: TNNetAnimatedGIFWriter;
  Picture: TNNetVolume;
  FramePos, PicturePos: integer;
begin
  Writer := nil;
  Picture := nil;
  // The job's own stream: it also closes when the writer cannot end the file.
  Stream := TFileStream.Create(FileName, fmCreate);
  try
    Picture := TNNetVolume.Create;
    for FramePos := 0 to FrameCount() - 1 do
    begin
      PicturePos := FramePos;
      if PicturePos > High(FRequest.Pictures) then
        PicturePos := 2 * High(FRequest.Pictures) - FramePos;
      ReportFrame(FramePos, PicturePos);
      ReadPicture(PicturePos, Picture);
      if FramePos = 0 then
      begin
        SavePoster(Picture);
        Writer := TNNetAnimatedGIFWriter.CreateOnStream(Stream, Picture.SizeX,
          Picture.SizeY, FRequest.FrameMs div 10, gpColorCube,
          csLoopCounts[FRequest.IsRepeated]);
        Writer.Dither := true;
      end;
      Writer.AddFrame(Picture);
    end;
    Writer.Finish();
    Info.Add('width', Picture.SizeX);
    Info.Add('height', Picture.SizeY);
    Info.Add('picture_count', Length(FRequest.Pictures));
    Info.Add('frame_count', FrameCount());
    Info.Add('duration_seconds', RoundedNumberJSON(FrameCount() *
      FRequest.FrameMs / 1000, 2));
  finally
    try
      Writer.Free;
    finally
      Picture.Free;
      Stream.Free;
    end;
  end;
end;

procedure TWebUIAnimatedGIFJob.Finished();
begin
  // The job list keeps finished jobs.
  FRequest.Pictures := nil;
  inherited Finished();
end;

{ The request }

// Reads "pictures" and checks the sizes without decoding the pixels; '' or the
// refusal.
function PicturesProblem(Node: TJSONData; out Pictures: TStringArray): string;
var
  PicturePos: integer;
  Width, Height, FirstWidth, FirstHeight: int64;

  // The size of picture PicturePos; false when it is no usable JPEG.
  function ReadSize(): boolean;
  var
    Data: TMemoryStream;
  begin
    Data := StreamOf(Pictures[PicturePos]);
    try
      try
        Result := CheckJPEGOrBMPSize(Data, Width, Height) = wifJPEG;
      except
        on E: EWebUIUploadRefused do Result := false;
      end;
    finally
      Data.Free;
    end;
  end;

begin
  Pictures := nil;
  if not (Node is TJSONArray) or (Node.Count < csWebUIAnimatedGIFMinPictures) or
    (Node.Count > csWebUIAnimatedGIFMaxPictures) then
    Exit(Format('Choose %d to %d pictures.', [csWebUIAnimatedGIFMinPictures,
      csWebUIAnimatedGIFMaxPictures]));
  SetLength(Pictures, Node.Count);
  Width := 0;
  Height := 0;
  FirstWidth := 0;
  FirstHeight := 0;
  for PicturePos := 0 to High(Pictures) do
  begin
    if not DecodeBase64Node(Node.Items[PicturePos], Pictures[PicturePos]) then
      Exit(UnreadablePictureText(PicturePos));
    if Length(Pictures[PicturePos]) > csWebUIAnimatedGIFMaxPictureBytes then
      Exit(Format('Picture %d is larger than %d KB. Choose a smaller width.',
        [PicturePos + 1, csWebUIAnimatedGIFMaxPictureBytes div 1024]));
    if not ReadSize() then Exit(UnreadablePictureText(PicturePos));
    if (Width > csWebUIAnimatedGIFMaxWidth) or (Height > csWebUIAnimatedGIFMaxSide) then
      Exit(Format('Picture %d is %d × %d pixels. A picture can be up to %d' +
        ' pixels wide and %d pixels high.', [PicturePos + 1, Width, Height,
        csWebUIAnimatedGIFMaxWidth, csWebUIAnimatedGIFMaxSide]));
    if PicturePos = 0 then
    begin
      FirstWidth := Width;
      FirstHeight := Height;
    end;
    if (Width <> FirstWidth) or (Height <> FirstHeight) then
      Exit(Format('Picture %d is %d × %d pixels, but picture 1 is %d × %d.' +
        ' All pictures must have the same size.', [PicturePos + 1, Width,
        Height, FirstWidth, FirstHeight]));
  end;
  Result := '';
end;

// Reads the request; false with the refusal. HasMathError: HasPendingMathError
// was true, so a number of the request is too large to read.
function CheckRequest(RequestObject: TJSONObject; HasMathError: boolean;
  out Request: TWebUIAnimatedGIFRequest; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  Problem: string;

  function Refuse(const Code, Text: string): boolean;
  begin
    Result := WebUIRefuse(400, Code, Text, Status, ErrorCode, ErrorText);
  end;

  // Leaves Value as it is without the field; false after a refusal.
  function ReadBoolean(const Name: string; var Value: boolean): boolean;
  begin
    Node := FindRequestValue(RequestObject, Name);
    if Node = nil then Exit(true);
    if not (Node is TJSONBoolean) then
      Exit(Refuse(Name + '_invalid', '"' + Name + '" must be true or false.'));
    Value := Node.AsBoolean;
    Result := true;
  end;

begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Request := Default(TWebUIAnimatedGIFRequest);
  Problem := FirstUnknownField(RequestObject, csRequestFields);
  if Problem <> '' then
    Exit(Refuse('unknown_field', Format('"%s" is not a field of this request.' +
      ' Leave it out.', [Problem])));
  Node := FindRequestValue(RequestObject, 'name');
  if (Node <> nil) and not (Node is TJSONString) then
    Exit(Refuse('name_invalid', '"name" must be the name of the first file.'));
  if Node <> nil then
    Request.SourceName := WebUIOneLineStart(Node.AsString, csMaxNameBytes);
  Node := FindRequestValue(RequestObject, 'frame_ms');
  if HasMathError or not IsWebUINumberIn(Node, csWebUIAnimatedGIFMinFrameMs,
    csWebUIAnimatedGIFMaxFrameMs, true) or (Node.AsInteger mod 10 <> 0) then
    Exit(Refuse('frame_ms_invalid', 'The time per picture must be 0.1 to 10' +
      ' seconds, in steps of 0.01 seconds.'));
  Request.FrameMs := Node.AsInteger;
  Request.IsRepeated := true;
  if not ReadBoolean('repeat', Request.IsRepeated) or
    not ReadBoolean('back_and_forth', Request.IsBackAndForth) then Exit(false);
  // Last: it takes the longest.
  Problem := PicturesProblem(FindRequestValue(RequestObject, 'pictures'),
    Request.Pictures);
  if Problem <> '' then Exit(Refuse('pictures_invalid', Problem));
  Result := true;
end;

{ TWebUIAnimatedGIFFeature }

constructor TWebUIAnimatedGIFFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUIAnimatedGIFKind, 'animated_gif_jobs_busy',
    'Another GIF is being made. Wait until that is done, or stop it, then try' +
    ' again.');
end;

procedure TWebUIAnimatedGIFFeature.RegisterRoutes();
var
  BodyRule: TWebUIBodyRule;
begin
  BodyRule := TableBodyRule(csWebUIAnimatedGIFMaxBodyBytes,
    'Choose fewer pictures or a smaller width', 'The pictures together are');
  BodyRule.BusyText := 'Other pictures are being sent right now. Try again in' +
    ' a moment.';
  Handler.AddRoute('GET', csWebUIAnimatedGIFPath, @HandleLimits);
  Handler.AddRoute('POST', csWebUIAnimatedGIFPath, @HandleMake, BodyRule);
end;

procedure TWebUIAnimatedGIFFeature.HandleLimits(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  Widths: TJSONArray;
  Width: integer;
begin
  Widths := TJSONArray.Create;
  for Width in csWebUIAnimatedGIFWidths do Widths.Add(Width);
  SendJSONWithTime(AResponse, 200, 'limits', TJSONObject.Create([
    'min_pictures', csWebUIAnimatedGIFMinPictures,
    'max_pictures', csWebUIAnimatedGIFMaxPictures,
    'max_side', csWebUIAnimatedGIFMaxSide,
    'widths', Widths,
    'min_frame_ms', csWebUIAnimatedGIFMinFrameMs,
    'max_frame_ms', csWebUIAnimatedGIFMaxFrameMs,
    'max_picture_bytes', csWebUIAnimatedGIFMaxPictureBytes,
    'max_body_bytes', csWebUIAnimatedGIFMaxBodyBytes]));
end;

procedure TWebUIAnimatedGIFFeature.HandleMake(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject: TJSONObject;
  Job: TWebUIJob;
  Request: TWebUIAnimatedGIFRequest;
  Status: integer;
  ErrorCode, ErrorText: string;
  HasMathError: boolean;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  Job := nil;
  try
    // First: later code could raise the pending error.
    HasMathError := HasPendingMathError();
    if CheckRequest(RequestObject, HasMathError, Request, Status, ErrorCode,
      ErrorText) then
      Job := TWebUIAnimatedGIFJob.Create(FStore, Request,
        Handler.Options.TestStepDelayMs);
  finally
    RequestObject.Free;
  end;
  SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

end.
