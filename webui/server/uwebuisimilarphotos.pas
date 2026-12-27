unit uwebuisimilarphotos;

(*
uwebuisimilarphotos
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


// uwebuisimilarphotos -- the routes of Find Similar Photos: a compute job groups
// photos that look alike and saves the groups. The browser sends a grey copy of
// 32 x 32 pixels of each photo, never the photo, and no model is needed.
//   POST /api/similar-photos  {"match", "name", "pictures"}
//   GET  /api/similar-photos  the limits of a request

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Types, fpjson, fphttpserver, neuralimagemetrics,
  uwebuihttp, uwebuijobs, uwebuioutputs, uwebuismallnetworks;

const
  csWebUISimilarPhotosPath = '/api/similar-photos';
  csWebUISimilarPhotosKind = 'similar_photos';
  csWebUISimilarPhotosMin = 2;
  csWebUISimilarPhotosMax = 500;
  csWebUISimilarPhotosSide = 32;             // of a grey copy, in pixels
  csWebUISimilarPhotosMaxThumbnailBytes = 16 * 1024;
  csWebUISimilarPhotosMaxNameChars = 300;
  csWebUISimilarPhotosMaxBodyBytes = 16 * 1024 * 1024;

type
  TWebUIPhotoMatch = (wpmSame, wpmSimilar);

  TWebUISimilarPhoto = record
    Name: string;
    Width, Height: integer;                  // of the original
    FileBytes: int64;                        // of the original
    Grey: string;                            // a byte per pixel, row by row
    Thumbnail: string;                       // a JPEG in base64, or ''
  end;
  TWebUISimilarPhotoArray = array of TWebUISimilarPhoto;

  TWebUIPhotoGroupMember = record
    PhotoPos: integer;
    Similarity: double;                      // to the first photo, 0 to 1
  end;

  TWebUIPhotoGroup = record
    // Of the first photo, which AddPhoto compares with later ones.
    AspectRatio: double;
    Grey: string;
    Pixels: TIMDoubleArray;
    Members: array of TWebUIPhotoGroupMember;
  end;

  // Takes photos in the order of KeepOrderOf: each joins the group whose first
  // photo is the most similar one, or starts a group. Most groups have one photo.
  // Coded by Claude (AI).
  TWebUISimilarPhotoFinder = class(TObject)
  private
    FMatch: TWebUIPhotoMatch;
    FGroups: array of TWebUIPhotoGroup;
    function GetGroup(GroupPos: integer): TWebUIPhotoGroup;
    // The SSIM of the parts that overlap when Group is moved by the shift, or
    // -1 when they do not belong together.
    function SimilarityAt(const Candidate, Group: TWebUIPhotoGroup; ShiftX,
      ShiftY: integer; LeastCorrelation: double): double;
    // SimilarityAt without a shift; when that is -1, with the best one.
    function SimilarityOf(const Candidate, Group: TWebUIPhotoGroup): double;
  public
    constructor Create(AMatch: TWebUIPhotoMatch);
    procedure AddPhoto(const Photo: TWebUISimilarPhoto; PhotoPos: integer);
    function GroupCount(): integer;
    property Groups[GroupPos: integer]: TWebUIPhotoGroup read GetGroup;
  end;

  // Finds the groups and saves them.
  // Coded by Claude (AI).
  TWebUISimilarPhotosJob = class(TWebUIOutputJob)
  private
    FPhotos: TWebUISimilarPhotoArray;
    FMatch: TWebUIPhotoMatch;
    FSourceName, FShownName: string;
    procedure SaveGroups(const FileName: string; Finder: TWebUISimilarPhotoFinder;
      Info: TJSONObject);
  protected
    procedure Finished(); override;
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    // ASourceName: the name of the folder, or ''.
    constructor Create(AStore: TWebUIOutputStore; const ASourceName: string;
      const APhotos: TWebUISimilarPhotoArray; AMatch: TWebUIPhotoMatch;
      AStepDelayMs: integer);
  end;

  // The routes of Find Similar Photos.
  TWebUISimilarPhotosFeature = class(TWebUISmallNetworkFeature)
  private
    procedure HandleLimits(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleFind(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

const
  csWebUIPhotoMatchNames: array[TWebUIPhotoMatch] of string = ('same', 'similar');

// The positions of the photos, the best one to keep first: most pixels, then
// most file bytes, then the order of the request.
function KeepOrderOf(const Photos: TWebUISimilarPhotoArray): TIntegerDynArray;
// Checks the fields of a request about photos, its "name" and the count of its
// "pictures"; false with the refusal. HasMathError: HasPendingMathError was true.
function CheckPhotosRequest(RequestObject: TJSONObject;
  const Fields: array of string; HasMathError: boolean; const ToolName: string;
  MinPhotos, MaxPhotos: integer; out SourceName: string; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
// Reads the facts of the original from an item of "pictures"; '' or what is
// wrong with the item, as the end of a sentence that starts with its position.
function PhotoFactsProblem(Node: TJSONData; const Fields: array of string;
  out Name: string; out Width, Height: integer; out FileBytes: int64): string;

implementation

uses
  Math, StrUtils, neuralhftokenizer, uwebuicheckpoints,
  uwebuisavedtables, uwebuitextlists;

type
  TPhotoMatchLimits = record
    LeastSSIM, LeastCorrelation, MostGreyDifference, MostRatioFactor: double;
    MostShift: integer;                      // in pixels of the grey copy
  end;

const
  csRequestFields: array[0..2] of string = ('match', 'name', 'pictures');
  csPictureFields: array[0..5] of string = ('name', 'width', 'height', 'bytes',
    'grey', 'thumbnail');
  csGreyBytes = csWebUISimilarPhotosSide * csWebUISimilarPhotosSide;
  // Measured on photos and their smaller, recompressed, brighter and shifted
  // copies. SSIM alone calls dark photos and small objects on white alike; the
  // correlation of the whole copy does not.
  csMatchLimits: array[TWebUIPhotoMatch] of TPhotoMatchLimits = (
    (LeastSSIM: 0.95; LeastCorrelation: 0.99; MostGreyDifference: 16;
      MostRatioFactor: 1.02; MostShift: 0),
    (LeastSSIM: 0.75; LeastCorrelation: 0.9; MostGreyDifference: 25;
      MostRatioFactor: 1.1; MostShift: 2));
  // Higher than without a shift: the best of many shifts fits by chance sooner.
  csLeastShiftedCorrelation = 0.95;
  // Below this standard deviation a photo is nearly blank, and what is left of
  // it is mostly rounding: only an equal grey copy is alike.
  csBlankDeviation = 2;
  csMaxPhotoSide = 1000000;
  csMaxPhotoBytes = 1e12;
  csReportPhotos = 10;
  csJPEGStart = #$FF#$D8#$FF;

function KeepOrderOf(const Photos: TWebUISimilarPhotoArray): TIntegerDynArray;
var
  PhotoPos, Place: integer;

  function IsBetter(const First, Second: TWebUISimilarPhoto): boolean;
  var
    FirstPixels, SecondPixels: int64;
  begin
    FirstPixels := int64(First.Width) * First.Height;
    SecondPixels := int64(Second.Width) * Second.Height;
    Result := (FirstPixels > SecondPixels) or ((FirstPixels = SecondPixels) and
      (First.FileBytes > Second.FileBytes));
  end;

begin
  Result := nil;
  for PhotoPos := 0 to High(Photos) do
  begin
    Place := PhotoPos;
    while (Place > 0) and IsBetter(Photos[PhotoPos], Photos[Result[Place - 1]]) do
      Dec(Place);
    Insert(PhotoPos, Result, Place);
  end;
end;

{ TWebUISimilarPhotoFinder }

constructor TWebUISimilarPhotoFinder.Create(AMatch: TWebUIPhotoMatch);
begin
  inherited Create();
  FMatch := AMatch;
end;

function TWebUISimilarPhotoFinder.GetGroup(GroupPos: integer): TWebUIPhotoGroup;
begin
  Result := FGroups[GroupPos];
end;

function TWebUISimilarPhotoFinder.GroupCount(): integer;
begin
  Result := Length(FGroups);
end;

// The part of Pixels that overlaps a copy moved by the shift.
function OverlapOf(const Pixels: TIMDoubleArray; ShiftX, ShiftY: integer):
  TIMDoubleArray;
var
  Row, Width, Height: integer;
begin
  Result := nil;
  Width := csWebUISimilarPhotosSide - Abs(ShiftX);
  Height := csWebUISimilarPhotosSide - Abs(ShiftY);
  SetLength(Result, Width * Height);
  for Row := 0 to Height - 1 do
    Move(Pixels[(Row + Max(0, ShiftY)) * csWebUISimilarPhotosSide +
      Max(0, ShiftX)], Result[Row * Width], Width * SizeOf(Pixels[0]));
end;

// The correlation of two overlaps; 0 when one of them is nearly blank.
function CorrelationOf(const First, Second: TIMDoubleArray): double;
var
  PixelPos, PixelCount: integer;
  FirstPixel, SecondPixel, FirstSum, SecondSum, FirstSquares, SecondSquares,
    Products, FirstVariance, SecondVariance: double;
begin
  FirstSum := 0;
  SecondSum := 0;
  FirstSquares := 0;
  SecondSquares := 0;
  Products := 0;
  PixelCount := Length(First);
  for PixelPos := 0 to PixelCount - 1 do
  begin
    FirstPixel := First[PixelPos];
    SecondPixel := Second[PixelPos];
    FirstSum := FirstSum + FirstPixel;
    SecondSum := SecondSum + SecondPixel;
    FirstSquares := FirstSquares + FirstPixel * FirstPixel;
    SecondSquares := SecondSquares + SecondPixel * SecondPixel;
    Products := Products + FirstPixel * SecondPixel;
  end;
  FirstVariance := FirstSquares / PixelCount - Sqr(FirstSum / PixelCount);
  SecondVariance := SecondSquares / PixelCount - Sqr(SecondSum / PixelCount);
  if Min(FirstVariance, SecondVariance) < Sqr(csBlankDeviation) then Exit(0);
  Result := (Products / PixelCount - FirstSum / PixelCount * SecondSum /
    PixelCount) / Sqrt(FirstVariance * SecondVariance);
end;

function TWebUISimilarPhotoFinder.SimilarityAt(const Candidate,
  Group: TWebUIPhotoGroup; ShiftX, ShiftY: integer;
  LeastCorrelation: double): double;
var
  First, Second: TIMDoubleArray;
  PixelPos: integer;
  DifferenceSum: double;
begin
  Result := -1;
  First := OverlapOf(Candidate.Pixels, ShiftX, ShiftY);
  Second := OverlapOf(Group.Pixels, -ShiftX, -ShiftY);
  if CorrelationOf(First, Second) < LeastCorrelation then exit;
  DifferenceSum := 0;
  for PixelPos := 0 to High(First) do
    DifferenceSum := DifferenceSum + Abs(First[PixelPos] - Second[PixelPos]);
  if DifferenceSum > csMatchLimits[FMatch].MostGreyDifference * Length(First) then
    exit;
  Result := ComputeSSIM(First, Second, csWebUISimilarPhotosSide - Abs(ShiftY),
    csWebUISimilarPhotosSide - Abs(ShiftX), 1, 255);
  if Result < csMatchLimits[FMatch].LeastSSIM then Result := -1
  else Result := Min(Result, 1);
end;

function TWebUISimilarPhotoFinder.SimilarityOf(const Candidate,
  Group: TWebUIPhotoGroup): double;
var
  Limits: TPhotoMatchLimits;
  ShiftX, ShiftY, BestShiftX, BestShiftY: integer;
  Correlation, BestCorrelation: double;
begin
  Limits := csMatchLimits[FMatch];
  if Max(Candidate.AspectRatio, Group.AspectRatio) > Limits.MostRatioFactor *
    Min(Candidate.AspectRatio, Group.AspectRatio) then Exit(-1);
  if Candidate.Grey = Group.Grey then Exit(1);
  Result := SimilarityAt(Candidate, Group, 0, 0, Limits.LeastCorrelation);
  if (Result >= 0) or (Limits.MostShift = 0) then exit;
  BestCorrelation := 0;
  BestShiftX := 0;
  BestShiftY := 0;
  for ShiftY := -Limits.MostShift to Limits.MostShift do
    for ShiftX := -Limits.MostShift to Limits.MostShift do
    begin
      Correlation := CorrelationOf(OverlapOf(Candidate.Pixels, ShiftX, ShiftY),
        OverlapOf(Group.Pixels, -ShiftX, -ShiftY));
      if Correlation <= BestCorrelation then continue;
      BestCorrelation := Correlation;
      BestShiftX := ShiftX;
      BestShiftY := ShiftY;
    end;
  if BestCorrelation >= csLeastShiftedCorrelation then
    Result := SimilarityAt(Candidate, Group, BestShiftX, BestShiftY,
      csLeastShiftedCorrelation);
end;

procedure TWebUISimilarPhotoFinder.AddPhoto(const Photo: TWebUISimilarPhoto;
  PhotoPos: integer);
var
  Candidate: TWebUIPhotoGroup;
  Member: TWebUIPhotoGroupMember;
  PixelPos, GroupPos, BestGroupPos: integer;
  Similarity: double;
begin
  Candidate := Default(TWebUIPhotoGroup);
  Candidate.AspectRatio := Photo.Width / Photo.Height;
  Candidate.Grey := Photo.Grey;
  SetLength(Candidate.Pixels, csGreyBytes);
  for PixelPos := 0 to csGreyBytes - 1 do
    Candidate.Pixels[PixelPos] := Ord(Photo.Grey[PixelPos + 1]);
  Member.PhotoPos := PhotoPos;
  Member.Similarity := -1;
  BestGroupPos := -1;
  for GroupPos := 0 to High(FGroups) do
  begin
    Similarity := SimilarityOf(Candidate, FGroups[GroupPos]);
    if Similarity <= Member.Similarity then continue;
    Member.Similarity := Similarity;
    BestGroupPos := GroupPos;
  end;
  if BestGroupPos < 0 then
  begin
    Member.Similarity := 1;
    BestGroupPos := Length(FGroups);
    Insert(Candidate, FGroups, BestGroupPos);
  end;
  Insert(Member, FGroups[BestGroupPos].Members,
    Length(FGroups[BestGroupPos].Members));
end;

{ TWebUISimilarPhotosJob }

constructor TWebUISimilarPhotosJob.Create(AStore: TWebUIOutputStore;
  const ASourceName: string; const APhotos: TWebUISimilarPhotoArray;
  AMatch: TWebUIPhotoMatch; AStepDelayMs: integer);
begin
  FShownName := ASourceName;
  if FShownName = '' then
    FShownName := Format('%s photos', [CountText(Length(APhotos))]);
  inherited Create(csWebUISimilarPhotosKind, WebUIJobTitle('Similar photos',
    FShownName), AStore, TJSONObject.Create(['match', csWebUIPhotoMatchNames[
    AMatch], 'source', TJSONObject.Create(['kind', 'upload', 'name',
    ASourceName])]), csWebUISavedTableExtension, AStepDelayMs);
  FSourceName := ASourceName;
  FPhotos := APhotos;
  FMatch := AMatch;
  FDoingText := 'comparing the photos';
  FSmallerText := 'Choose fewer photos.';
end;

function TWebUISimilarPhotosJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The photos were not compared (' + Reason + '). Choose other' +
    ' photos, then try again.';
end;

procedure TWebUISimilarPhotosJob.SaveGroups(const FileName: string;
  Finder: TWebUISimilarPhotoFinder; Info: TJSONObject);
var
  Table: TJSONObject;
  Pictures, Groups, GroupPictures: TJSONArray;
  Group: TWebUIPhotoGroup;
  Member: TWebUIPhotoGroupMember;
  GroupPos: integer;
begin
  Pictures := TJSONArray.Create;
  Groups := TJSONArray.Create;
  Table := TJSONObject.Create(['version', csWebUISavedTableVersion, 'name',
    FSourceName, 'match', csWebUIPhotoMatchNames[FMatch], 'picture_count',
    Length(FPhotos), 'groups', Groups, 'pictures', Pictures]);
  try
    for GroupPos := 0 to Finder.GroupCount() - 1 do
    begin
      Group := Finder.Groups[GroupPos];
      if Length(Group.Members) < 2 then continue;
      GroupPictures := TJSONArray.Create;
      Groups.Add(TJSONObject.Create(['pictures', GroupPictures]));
      for Member in Group.Members do
      begin
        GroupPictures.Add(TJSONObject.Create(['picture', Pictures.Count,
          'similarity', RoundedNumberJSON(Member.Similarity, 4)]));
        with FPhotos[Member.PhotoPos] do
          Pictures.Add(TJSONObject.Create(['name', Name, 'width', Width,
            'height', Height, 'bytes', FileBytes, 'thumbnail', Thumbnail]));
      end;
    end;
    Info.Add('picture_count', Length(FPhotos));
    Info.Add('group_count', Groups.Count);
    Info.Add('repeat_count', Pictures.Count - Groups.Count);
    Info.Add('preview', FShownName);
    CheckCancelled();
    SaveTextFile(FileName, Table.AsJSON);
  finally
    Table.Free;
  end;
end;

procedure TWebUISimilarPhotosJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  Finder: TWebUISimilarPhotoFinder;
  PhotoPos, PhotoNumber: integer;
begin
  Finder := TWebUISimilarPhotoFinder.Create(FMatch);
  try
    PhotoNumber := 0;
    for PhotoPos in KeepOrderOf(FPhotos) do
    begin
      Finder.AddPhoto(FPhotos[PhotoPos], PhotoPos);
      Inc(PhotoNumber);
      if PhotoNumber mod csReportPhotos = 0 then
        ReportStep(PhotoNumber / Length(FPhotos), PhotoNumber, Length(FPhotos),
          Format('Photo %d of %d', [PhotoNumber, Length(FPhotos)]));
    end;
    ReportProgress(-1, 0, 0, 'Saving the groups');
    SaveGroups(FileName, Finder, Info);
  finally
    Finder.Free;
  end;
end;

procedure TWebUISimilarPhotosJob.Finished();
begin
  // The job list keeps finished jobs.
  FPhotos := nil;
  inherited Finished();
end;

{ The request }

function PhotoFactsProblem(Node: TJSONData; const Fields: array of string;
  out Name: string; out Width, Height: integer; out FileBytes: int64): string;
var
  Item: TJSONObject;
  NameNode: TJSONData;
  UnknownField: string;

  function IsSide(const Field: string; out Side: integer): boolean;
  begin
    Side := 0;
    Result := IsWebUINumberIn(FindRequestValue(Item, Field), 1, csMaxPhotoSide,
      true);
    if Result then Side := FindRequestValue(Item, Field).AsInteger;
  end;

begin
  Name := '';
  Width := 0;
  Height := 0;
  FileBytes := 0;
  if not (Node is TJSONObject) then Exit('must be an object.');
  Item := TJSONObject(Node);
  UnknownField := FirstUnknownField(Item, Fields);
  if UnknownField <> '' then
    Exit(Format('has the field "%s", which is not one of a picture. Leave it' +
      ' out.', [UnknownField]));
  NameNode := FindRequestValue(Item, 'name');
  if NameNode is TJSONString then Name := NameNode.AsString;
  if (Name = '') or (CodePointCount(Name) > csWebUISimilarPhotosMaxNameChars) then
    Exit(Format('needs a "name", a text of 1 to %d characters.',
      [csWebUISimilarPhotosMaxNameChars]));
  if not IsSide('width', Width) or not IsSide('height', Height) then
    Exit(Format('needs a "width" and a "height", whole numbers from 1 to %s.',
      [CountText(csMaxPhotoSide)]));
  if not IsWebUINumberIn(FindRequestValue(Item, 'bytes'), 0, csMaxPhotoBytes,
    true) then
    Exit('needs "bytes", the size of its file.');
  FileBytes := FindRequestValue(Item, 'bytes').AsInt64;
  Result := '';
end;

// Reads one item of "pictures"; '' or what is wrong, as PhotoFactsProblem.
function PhotoProblem(Node: TJSONData; out Photo: TWebUISimilarPhoto): string;
var
  Item: TJSONObject;
  ThumbnailNode: TJSONData;
  ThumbnailBytes: string;
begin
  Photo := Default(TWebUISimilarPhoto);
  Result := PhotoFactsProblem(Node, csPictureFields, Photo.Name, Photo.Width,
    Photo.Height, Photo.FileBytes);
  if Result <> '' then exit;
  Item := TJSONObject(Node);
  if not DecodeBase64Node(FindRequestValue(Item, 'grey'), Photo.Grey) or
    (Length(Photo.Grey) <> csGreyBytes) then
    Exit(Format('needs a "grey" copy: %d x %0:d pixels of one byte each, in' +
      ' base64.', [csWebUISimilarPhotosSide]));
  ThumbnailNode := FindRequestValue(Item, 'thumbnail');
  if not DecodeBase64Node(ThumbnailNode, ThumbnailBytes) or
    ((ThumbnailBytes <> '') and not StartsStr(csJPEGStart, ThumbnailBytes)) then
    Exit('needs a "thumbnail": a JPEG in base64, or an empty text.');
  if Length(ThumbnailBytes) > csWebUISimilarPhotosMaxThumbnailBytes then
    Exit(Format('has a thumbnail above %d KB.',
      [csWebUISimilarPhotosMaxThumbnailBytes div 1024]));
  Photo.Thumbnail := ThumbnailNode.AsString;
  Result := '';
end;

function CheckPhotosRequest(RequestObject: TJSONObject;
  const Fields: array of string; HasMathError: boolean; const ToolName: string;
  MinPhotos, MaxPhotos: integer; out SourceName: string; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  UnknownField: string;

  function Refuse(const Code, Text: string): boolean;
  begin
    Result := WebUIRefuse(400, Code, Text, Status, ErrorCode, ErrorText);
  end;

begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  SourceName := '';
  UnknownField := FirstUnknownField(RequestObject, Fields);
  if UnknownField <> '' then
    Exit(Refuse('unknown_field', Format('"%s" is not a field of this request.' +
      ' Leave it out.', [UnknownField])));
  Node := FindRequestValue(RequestObject, 'name');
  if (Node <> nil) and not (Node is TJSONString) then
    Exit(Refuse('name_invalid', '"name" must be the name of the folder.'));
  if Node <> nil then
    SourceName := WebUIOneLineStart(Node.AsString, csWebUISavedTablePreviewBytes);
  Node := FindRequestValue(RequestObject, 'pictures');
  if not (Node is TJSONArray) then
    Exit(Refuse('pictures_invalid', '"pictures" must be a list of pictures.'));
  if (Node.Count < MinPhotos) or (Node.Count > MaxPhotos) then
    Exit(Refuse('pictures_invalid', Format('%s needs %d to %d photos; this' +
      ' request has %s.', [ToolName, MinPhotos, MaxPhotos,
      CountText(Node.Count)])));
  if HasMathError then
    Exit(Refuse('pictures_invalid', 'A number in "pictures" is too large.'));
  Result := true;
end;

// Reads the request; false with the refusal. HasMathError as CheckPhotosRequest.
function CheckRequest(RequestObject: TJSONObject; HasMathError: boolean;
  out Match: TWebUIPhotoMatch; out SourceName: string;
  out Photos: TWebUISimilarPhotoArray; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  MatchPos, PhotoPos: integer;
  Problem: string;

  function Refuse(const Code, Text: string): boolean;
  begin
    Result := WebUIRefuse(400, Code, Text, Status, ErrorCode, ErrorText);
  end;

begin
  Match := wpmSame;
  Photos := nil;
  if not CheckPhotosRequest(RequestObject, csRequestFields, HasMathError,
    'Find Similar Photos', csWebUISimilarPhotosMin, csWebUISimilarPhotosMax,
    SourceName, Status, ErrorCode, ErrorText) then Exit(false);
  Node := FindRequestValue(RequestObject, 'match');
  MatchPos := -1;
  if Node is TJSONString then
    MatchPos := IndexStr(Node.AsString, csWebUIPhotoMatchNames);
  if MatchPos < 0 then
    Exit(Refuse('match_invalid', '"match" must be "same" or "similar".'));
  Match := TWebUIPhotoMatch(MatchPos);
  Node := FindRequestValue(RequestObject, 'pictures');
  SetLength(Photos, Node.Count);
  for PhotoPos := 0 to Node.Count - 1 do
  begin
    Problem := PhotoProblem(Node.Items[PhotoPos], Photos[PhotoPos]);
    if Problem <> '' then
      Exit(Refuse('pictures_invalid', Format('Picture %d %s', [PhotoPos + 1,
        Problem])));
  end;
  Result := true;
end;

{ TWebUISimilarPhotosFeature }

constructor TWebUISimilarPhotosFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUISimilarPhotosKind, 'similar_photos_jobs_busy',
    'Other photos are being compared. Wait until that is done, or stop it, then' +
    ' try again.');
end;

procedure TWebUISimilarPhotosFeature.RegisterRoutes();
var
  BodyRule: TWebUIBodyRule;
begin
  BodyRule := TableBodyRule(csWebUISimilarPhotosMaxBodyBytes,
    'Choose fewer photos', 'The small copies of the photos are');
  BodyRule.BusyText := 'Other photos are being sent right now. Try again in a' +
    ' moment.';
  Handler.AddRoute('GET', csWebUISimilarPhotosPath, @HandleLimits);
  Handler.AddRoute('POST', csWebUISimilarPhotosPath, @HandleFind, BodyRule);
end;

procedure TWebUISimilarPhotosFeature.HandleLimits(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
begin
  SendJSONWithTime(AResponse, 200, 'limits', TJSONObject.Create([
    'min_pictures', csWebUISimilarPhotosMin,
    'max_pictures', csWebUISimilarPhotosMax,
    'side', csWebUISimilarPhotosSide,
    'max_thumbnail_bytes', csWebUISimilarPhotosMaxThumbnailBytes,
    'max_name_chars', csWebUISimilarPhotosMaxNameChars,
    'max_body_bytes', csWebUISimilarPhotosMaxBodyBytes]));
end;

procedure TWebUISimilarPhotosFeature.HandleFind(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject: TJSONObject;
  Job: TWebUIJob;
  Match: TWebUIPhotoMatch;
  SourceName: string;
  Photos: TWebUISimilarPhotoArray;
  Status: integer;
  ErrorCode, ErrorText: string;
  HasMathError: boolean;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  Job := nil;
  try
    // First: later code could raise the pending error.
    HasMathError := HasPendingMathError();
    if CheckRequest(RequestObject, HasMathError, Match, SourceName, Photos,
      Status, ErrorCode, ErrorText) then
      Job := TWebUISimilarPhotosJob.Create(FStore, SourceName, Photos, Match,
        Handler.Options.TestStepDelayMs);
  finally
    RequestObject.Free;
  end;
  SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

end.
