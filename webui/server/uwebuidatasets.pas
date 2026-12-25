unit uwebuidatasets;

(*
uwebuidatasets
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

// uwebuidatasets -- picture datasets for training an image classifier:
//   TWebUIDatasetStore    <data>/datasets/<id>/ with dataset.json and the
//                         picture folders training/<nnn>/ and held-out/<nnn>/
//                         (<nnn>: the category's position, 000 first, so the
//                         library's sorted folder loaders see category order);
//                         every folder and file name is made by the store;
//   TWebUIDatasetsFeature GET/POST /api/datasets, GET/DELETE
//                         /api/datasets/<id>, POST /api/datasets/<id>/finish,
//                         POST /api/datasets/<id>/transform,
//                         GET /api/datasets/<id>/pictures/<class>/<part> and
//                         .../<position>, POST /api/datasets/<id>/pictures/move
//                         and .../remove,
//                         POST /api/datasets/pictures/<id>/<category>, which
//                         adds to a ready dataset too with ?add=.
// "Category" is the code's word for what the page calls a class (a picture
// category), so it never reads as a Pascal class.

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}
{$modeswitch advancedrecords}

interface

uses
  Types, Classes, SysUtils, SyncObjs, md5, fpjson, fphttpserver, neuralvolume,
  neuraldatasets, uwebuihttp, uwebuiuploads, uwebuicheckpoints;

const
  csWebUIDatasetsFolder = 'datasets';
  csWebUIDatasetsPath = '/api/datasets';
  csWebUIDatasetPicturesPath = '/api/datasets/pictures/';
  csWebUIDatasetRecordFile = 'dataset.json';
  // Holds a removed picture until the record no longer counts it.
  csWebUIRemovedPictureFile = 'removed.png';
  // Holds a new picture of a ready dataset until its record is pending.
  csWebUIAddedPictureFile = 'added.png';
  // TWebUIPictureChange.FromCategory of a new picture; -1 there is no change.
  csWebUIFromAddedPicture = -2;
  // Picture file names have six digits, and a number is never used twice.
  csWebUIMaxPictureNumber = 999999;
  // File names in one answer of the picture list route.
  csWebUIMaxListedPictures = 100;
  // Datasets the store keeps, unfinished ones included: the Datasets list
  // stays one screen, and each may hold csWebUIMaxDatasetBytes.
  csWebUIMaxDatasets = 20;
  csWebUIMinDatasetCategories = 2;
  // Folder names 000..999; Tiny ImageNet has 200 categories.
  csWebUIMaxDatasetCategories = 1000;
  // Picture count and stored bytes are independent limits.
  csWebUIMaxDatasetPictures = 120000;
  // Total PNG bytes of one dataset, including both parts.
  csWebUIMaxDatasetBytes = int64(4) * 1024 * 1024 * 1024;
  // Range of an explicit "max_side" request. No limit beyond the upload rules by default.
  csWebUIMaxDatasetPictureSide = 1024;
  csWebUIMinDatasetPictureSide = 16;
  csWebUIMaxDatasetNameChars = 80;
  csWebUIMaxCategoryNameChars = 100;
  // A receiving dataset that got no request for this long is deleted.
  csWebUIDatasetIdleMs = 60 * 60 * 1000;
  // Finish moves about 1 picture in this many of a category to held-out/.
  csWebUIHeldOutShare = 10;

type
  // wdsBroken: a finish failed after it began to move files; the folders may
  // no longer match the record, so the dataset can only be deleted.
  TWebUIDatasetState = (wdsReceiving, wdsReady, wdsBroken);
  // The two picture folders: training/ and held-out/.
  TWebUIDatasetPart = (wdpTraining, wdpHeldOut);
  // The part a new picture of a ready dataset goes to; wapAuto keeps about one
  // in csWebUIHeldOutShare held out.
  TWebUIAddedPart = (wapAuto, wapTraining, wapHeldOut);

const
  csWebUIAddedPartNames: array[TWebUIAddedPart] of string =
    ('auto', 'training', 'held-out');
  csWebUIDatasetStateNames: array[TWebUIDatasetState] of string =
    ('receiving', 'ready', 'broken');
  csWebUIDatasetPartFolders: array[TWebUIDatasetPart] of string =
    ('training', 'held-out');
  // The origin of a picture dataset.
  csWebUIDatasetSourceFolder = 'folder';
  csWebUIDatasetSourceServer = 'server';
  csWebUIDatasetSourceHuggingFace = 'huggingface';
  csWebUIDatasetSourceTransform = 'transform';
  // Why Finish left a category out (left_out[].reason).
  csWebUILeftOutTooFew = 'too_few_pictures';
  csWebUILeftOutNoTraining = 'no_training_pictures';

type
  // A refused request: Status and Code for the reply, Message the sentence.
  EWebUIDatasetRefused = class(Exception)
  public
    Status: integer;
    Code: string;
    constructor Create(AStatus: integer; const ACode, AMessage: string);
  end;

  // A file or folder of a dataset could not be written; Message says where.
  EWebUIDatasetSaveError = class(Exception);

  // Identifies the ordered file names, dimensions, byte counts and modification times.
  TWebUIDatasetFingerprint = record
  private
    FContext: TMD5Context;
  public
    procedure Start();
    procedure Add(const FileName, RelativeName: string; Width, Height: integer);
    function Finish(): string;
  end;

  TWebUIDatasetResolution = record
    MinWidth, MaxWidth, MinHeight, MaxHeight: integer;
    Landscape, Portrait, Square: integer;
    procedure Add(Width, Height: integer);
    procedure Include(const Other: TWebUIDatasetResolution);
    function IsKnown(): boolean;
    function IsUniform(): boolean;
    function AsJSON(): TJSONObject;
  end;

  TWebUIDatasetCategory = record
    Name: string;
    PictureCounts: array[TWebUIDatasetPart] of integer;
    Resolution: TWebUIDatasetResolution;   // both parts, while receiving
    // Largest number a picture file of either part ever had, from 1; 0 in an
    // older ready record until ChangePicture reads the file names.
    LastPictureNumber: integer;
  end;

  // One picture on its way to another category, into the dataset or out of it.
  TWebUIPictureChange = record
    FromCategory: integer;        // csWebUIFromAddedPicture: a new picture
    ToCategory: integer;          // -1: remove the picture
    Part: TWebUIDatasetPart;
    // Without folders; FileName '' for a new picture, NewFileName '' for a removal.
    FileName, NewFileName: string;
    Width, Height: integer;       // of a new picture; not in the record
  end;
  PWebUIPictureChange = ^TWebUIPictureChange;

  // A category Finish left out, with the pictures it had and why.
  TWebUIDatasetLeftOut = record
    Name, Reason: string;
    PictureCount: integer;
  end;

  TWebUIDataset = record
    Id, Name, SourceKind, SourceAddress: string;
    // The source's other fields as a JSON object's text ('' none), kept in
    // the record's "source" beside kind and address.
    SourceDetails: string;
    State: TWebUIDatasetState;
    AddedMs, FinishedMs, LastRequestMs: int64;
    SplitSeed: int64;
    Categories: array of TWebUIDatasetCategory;
    LeftOut: array of TWebUIDatasetLeftOut;
    StoredBytes: int64;
    Resolution: TWebUIDatasetResolution;
    ExternalFingerprint: string;
    WritingCount: integer;        // pictures being written now
    WritingBytes: int64;          // the most those pictures can take
    IsFinishing: boolean;         // Finish is moving its files
    Revision: integer;            // picture changes since Finish
    IsChanging: boolean;          // ChangePicture or AddToReady is at work
    // The record on disk may still hold a pending change that these fields
    // already settle: write them before anything else.
    IsRecordStale: boolean;
    // The files fit neither side of the record's pending change: keep both.
    HasUnclearChange: boolean;
    Writer: TObject;              // only this job can access the unfinished dataset
    ReservationCount: integer;    // jobs that read it (Reserve)
  end;
  PWebUIDataset = ^TWebUIDataset;
  TWebUIDatasetArray = array of TWebUIDataset;
  TWebUIDatasetPictureEvent = procedure(const FileName: string;
    Width, Height: integer) of object;

  // The datasets below one folder. Any thread; the picture writes, Finish's
  // file moves and the file removal of Delete and RemoveIdle run outside the lock.
  TWebUIDatasetStore = class(TObject)
  private
    FLock: TCriticalSection;
    FDatasetsDir: string;
    FMaxDatasets: integer;
    FIdleMs: int64;
    FIsFolderLinked: boolean;
    FDatasets: array of TWebUIDataset;   // oldest first
    // Caller holds FLock; -1 when there is none.
    function IndexOf(const Id: string): integer;
    // Caller holds FLock: a copy that shares no array with the list.
    function CopyAt(Index: integer): TWebUIDataset;
    // Caller holds FLock: the dataset Id, its idle clock restarted; else
    // raises 404 dataset_not_found.
    function IndexOrRefuse(const Id: string; Writer: TObject = nil): integer;
    // Caller holds FLock: raises 409 unless the dataset at Index takes pictures.
    procedure RefuseUnlessReceiving(Index: integer);
    // Caller holds FLock: raises unless the class exists and the dataset has room
    // for one more picture of at most MaxBytes.
    procedure RefuseUnlessRoom(Index, CategoryIndex: integer; MaxBytes: int64);
    // Caller holds FLock: the index of the ready dataset Id; raises unless its
    // pictures may change now. Purpose ends the sentence of dataset_in_use.
    function ChangeableIndex(const Id, Purpose: string): integer;
    // Caller holds FLock: ChangeableIndex for one more picture of Width x Height,
    // which a uniform dataset stores at its own size.
    function IndexForAdding(const Id: string; CategoryIndex: integer;
      Width, Height: integer): integer;
    // 500 datasets_folder_linked when LoadAll found a linked datasets folder.
    procedure RefuseIfFolderLinked();
    // IgnoredFile is counted, but neither read nor part of the result.
    function CheckStoredPictures(const Dataset: TWebUIDataset;
      Training, HeldOut: TFileNameList;
      OnPicture: TWebUIDatasetPictureEvent = nil;
      const IgnoredFile: string = ''): TWebUIDatasetResolution;
    procedure ScanPictures(var Dataset: TWebUIDataset;
      Training, HeldOut: TFileNameList; OnPicture: TWebUIDatasetPictureEvent = nil);
    // Moves pictures to held-out/, removes left-out categories, renumbers the
    // folders and checks the result; outside the lock. Raises on any failure.
    procedure SplitPictures(var Dataset: TWebUIDataset; Seed: int64);
    function CategoryFolder(const Id: string; CategoryIndex: integer;
      Part: TWebUIDatasetPart): string;
    // Whether a folder on the way to the category's pictures is a link.
    function IsCategoryFolderLinked(const Id: string; CategoryIndex: integer;
      Part: TWebUIDatasetPart): boolean;
    // The sorted file names of a category's part; nil when the folder does not
    // match the record.
    function StoredPictureNames(const Dataset: TWebUIDataset;
      CategoryIndex: integer; Part: TWebUIDatasetPart): TStringList;
    // A ready dataset whose pictures the server stores; else raises the refusal.
    function FindShownDataset(const Id: string; CategoryIndex: integer): TWebUIDataset;
    // Raises why a folder or file read for Id does not match its record.
    procedure RefuseChangedPictures(const Id: string);
    procedure ChangedPicturePaths(const Id: string;
      const Change: TWebUIPictureChange; out Source, Target: string);
    // The file work of a change, outside the lock; Picture only for a new one.
    // After an exception Dataset still describes the files.
    procedure ApplyPictureChange(var Dataset: TWebUIDataset;
      var Change: TWebUIPictureChange; Picture: TNNetVolume);
    // ApplyPictureChange for a dataset marked IsChanging; the list gets the result.
    procedure RunPictureChange(var Dataset: TWebUIDataset;
      var Change: TWebUIPictureChange; Picture: TNNetVolume = nil);
    // Settles the pending change a stopped server left in the record, in memory only.
    procedure SettlePendingChange(var Dataset: TWebUIDataset;
      Change: TWebUIPictureChange);
  protected
    // PendingChange: noted beside the state Dataset has before that change.
    procedure WriteRecord(const Dataset: TWebUIDataset;
      PendingChange: PWebUIPictureChange = nil); virtual;
  public
    constructor Create(const ADatasetsDir: string;
      AMaxDatasets: integer = csWebUIMaxDatasets;
      AIdleMs: int64 = csWebUIDatasetIdleMs);
    destructor Destroy; override;
    // Lists the ready datasets of the folder; deletes the unfinished ones and
    // folders without a record. Returns how many it deleted. Not through links.
    function LoadAll(out UnreadableCount: integer): integer;
    // External supplies the split counts of a ready server folder. With Writer,
    // hide the dataset and allow only that writer to add, finish or discard it.
    function CreateDataset(const Name: string; const CategoryNames: array of string;
      const SourceKind, SourceAddress: string;
      const SourceDetails: string = ''; External: PWebUIDataset = nil;
      Writer: TObject = nil): TWebUIDataset;
    // Writes Picture (W, H, 3 of 0..255) as the next PNG of the category at
    // CategoryIndex in Part; returns the category's picture count there.
    function AddPicture(const Id: string; CategoryIndex: integer;
      Part: TWebUIDatasetPart; Picture: TNNetVolume; Writer: TObject = nil): integer;
    // Raises the refusal AddPicture would give before a picture of Id is
    // decoded; restarts its idle clock.
    procedure CheckReceiving(const Id: string);
    // Restarts the idle clock of Id; nothing when there is none.
    procedure Touch(const Id: string);
    // Leaves out unusable categories, gives every category without held-out
    // pictures some (shuffled by Seed); ready, or broken after a file failure.
    function Finish(const Id: string; Seed: int64; Writer: TObject = nil): TWebUIDataset;
    function Find(const Id: string; out Dataset: TWebUIDataset): boolean;
    // Copies of the ready datasets, newest first.
    function ReadyDatasets(): TWebUIDatasetArray;
    // Rechecks the ready dataset. Pass two empty lists to collect file names or nil for both.
    // Reserve the dataset before calling this outside the store.
    procedure ListPictures(const Dataset: TWebUIDataset;
      Training, HeldOut: TFileNameList; OnPicture: TWebUIDatasetPictureEvent = nil);
    // Moves a ready dataset's picture to ToCategory in the same part under a new
    // number, or removes it for good (ToCategory -1). NewFileName '' after a removal.
    function ChangePicture(const Id: string; CategoryIndex: integer;
      Part: TWebUIDatasetPart; const FileName: string; ToCategory: integer;
      out NewFileName: string): TWebUIDataset;
    // Adds Picture to a class of a ready dataset. When all its pictures have one
    // size, Picture is first cropped and resized to it (WasFitted).
    function AddToReady(const Id: string; CategoryIndex: integer;
      PartChoice: TWebUIAddedPart; Picture: TNNetVolume;
      out Part: TWebUIDatasetPart; out FileName: string;
      out WasFitted: boolean): TWebUIDataset;
    // Raises the refusal AddToReady would give before a picture is decoded.
    procedure CheckAddToReady(const Id: string; CategoryIndex: integer);
    // At most Count names from position First (from 0) of a class's sorted files
    // in Part, with the revision and the total they belong to.
    function ListPictureNames(const Id: string; CategoryIndex: integer;
      Part: TWebUIDatasetPart; First, Count: integer;
      out Revision, Total: integer): TStringArray;
    // The picture ExpectedName of a class in Part, or without a name the one at
    // Position (from 0) of the sorted files. Raises EWebUIDatasetRefused.
    function StoredPictureFile(const Id: string; CategoryIndex: integer;
      Part: TWebUIDatasetPart; Position: integer;
      const ExpectedName: string = ''): string;
    // Deletes the dataset's files; false when there is none. Raises 409 while
    // a job reserved it or its files are being written, finished or changed.
    // IsOnlyReceiving: a dataset no longer receiving is left (false), for a
    // download cleaning up a dataset another request may have finished.
    function Delete(const Id: string; IsOnlyReceiving: boolean = false;
      Writer: TObject = nil): boolean;
    // For a job that reads a ready dataset: Delete refuses until Unreserve.
    // False when there is no such ready dataset, or a picture of it is moving.
    function Reserve(const Id: string): boolean;
    procedure Unreserve(const Id: string);
    // Deletes the receiving datasets that got no request for the idle time.
    procedure RemoveIdle();
    // The datasets as JSON summaries, newest first; raises like CreateDataset
    // when the folder is linked.
    function ListJSON(): TJSONArray;
    function Count(): integer;
    // <data>/datasets/<id>/<part>/ with a trailing delimiter.
    function PartFolder(const Id: string; Part: TWebUIDatasetPart): string;
    property DatasetsDir: string read FDatasetsDir;
    // Set by LoadAll: the datasets folder is a link, so the store is not used.
    property IsFolderLinked: boolean read FIsFolderLinked;
  end;

  // The dataset routes; the store is not owned.
  TWebUIDatasetsFeature = class(TWebUIFeature)
  private
    FStore: TWebUIDatasetStore;
    FCatalogue: TWebUICheckpointCatalogue;
    FPictureSlots: TWebUIBodySlots;
    FBodyTimeMs: integer;
    // The dataset id of PathRest's first segment and the rest; false after
    // it sent 404.
    function SplitDatasetPath(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string;
      out Id, Rest: string): boolean;
    procedure SendRefusal(AResponse: TFPHTTPConnectionResponse;
      E: EWebUIDatasetRefused);
    procedure HandleList(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleCreate(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleGet(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    // Rest: pictures/<class>/<part>, then /<position> for one picture.
    procedure SendPicture(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const Id, Rest: string);
    procedure HandleAction(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandlePictureChange(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const Id: string; IsMove: boolean);
    procedure HandleDelete(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleAddPicture(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(AStore: TWebUIDatasetStore;
      ACatalogue: TWebUICheckpointCatalogue = nil);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
    // Default csWebUIUploadBodyTimeMs; the selftest sets less before AddFeature.
    property BodyTimeMs: integer read FBodyTimeMs write FBodyTimeMs;
  end;

function PictureCount(const Dataset: TWebUIDataset): integer;
// The upper bound the store reserves while writing one PNG.
function MaxPictureFileBytes(Width, Height: integer): int64;
// The dataset summary, optionally with its category names and split counts.
function DatasetJSON(const Dataset: TWebUIDataset;
  WithCategories: boolean): TJSONObject;
// The limits of the store's rules, for GET /api/datasets.
function DatasetLimitsJSON(): TJSONObject;
// '' when CreateDataset takes Name, else the sentence of its refusal.
function DatasetNameProblem(const Name: string): string;
// Text cut to MaxChars characters (a surrogate pair kept whole), trimmed.
function CutToChars(const Text: string; MaxChars: integer): string;
// Names made to pass CreateDataset's rule for class names, in order: trimmed,
// cut to the length, a refused one as "class <n>", a repeated one with " (2)".
function DatasetCategoryNames(const Names: array of string): TStringArray;
// Dimensions in pixels of a file from ListPictures. Raises EWebUIDatasetRefused.
procedure ReadDatasetPictureSize(const FileName: string; out Width, Height: integer);
// Bounded decode of a file from ListPictures at its original size.
procedure ReadDatasetPictureFile(const FileName: string; Picture: TNNetVolume);
// Decodes an image at its original size. False if the caller deferred decoding.
function ReadDatasetPicture(Data: TMemoryStream; Picture: TNNetVolume;
  out ImageFormat: TWebUIImageFormat;
  TryReservePixels: TWebUITryReserveImagePixels = nil): boolean;
// Bilinear shrink to fit MaxSide, preserving aspect ratio and rounding to whole values.
procedure ShrinkDatasetPicture(Picture: TNNetVolume; MaxSide: integer);
// Crops the centre to the shape of Width x Height, then resizes it bilinearly to
// that size.
procedure FitDatasetPicture(Picture: TNNetVolume; Width, Height: integer);
// Positions 0..Count-1 in an order that depends on Seed only.
function ShuffledPositions(Count: integer; Seed: int64): TIntegerDynArray;
function DatasetHeldOutCount(TrainingCount: integer): integer;

implementation

uses
  Math, StrUtils, jsonparser, FPImage, neuralchathttp, uwebuidatasetimports,
  neuralimageresize, neuraldecode, uwebuijobs, uwebuisettings,
  uwebuidatasettransform, uwebuioutputs;

const
  csPictureExtension = '.png';
  csDatasetNotFoundText = 'There is no such dataset: it was deleted, or it was' +
    ' left unfinished. Reload the page to see the current list.';
  csDatasetBrokenText = 'This dataset could not be finished, so it cannot be' +
    ' used. Delete it, then send the pictures again.';
  csDatasetChangedText = 'The dataset folders or pictures changed.' +
    ' Check the original files before using this dataset.';
  csDatasetChangingText = 'A picture of this dataset is being added, moved or' +
    ' removed. Wait a moment, then try again.';
  csPictureNotFoundText = 'There is no such picture in this dataset.';

type
  // What ReadDatasetRecord found in a dataset folder.
  TDatasetRecordReading = (drrReady, drrUnfinished, drrUnreadable);

constructor EWebUIDatasetRefused.Create(AStatus: integer; const ACode,
  AMessage: string);
begin
  inherited Create(AMessage);
  Status := AStatus;
  Code := ACode;
end;

procedure Refuse(Status: integer; const Code, Text: string);
begin
  raise EWebUIDatasetRefused.Create(Status, Code, Text);
end;

procedure TWebUIDatasetFingerprint.Start();
begin
  MD5Init(FContext);
end;

procedure TWebUIDatasetFingerprint.Add(const FileName, RelativeName: string;
  Width, Height: integer);
var
  FileFacts: string;
begin
  FileFacts := RelativeName + #0 + Format('%d,%d,%d,%d',
    [Width, Height, StoredFileBytes(FileName), FileAge(FileName)]) + #0;
  MD5Update(FContext, FileFacts[1], Length(FileFacts));
end;

function TWebUIDatasetFingerprint.Finish(): string;
var
  Digest: TMD5Digest;
begin
  MD5Final(FContext, Digest);
  Result := MD5Print(Digest);
end;

procedure TWebUIDatasetResolution.Add(Width, Height: integer);
var
  Picture: TWebUIDatasetResolution;
begin
  Picture := Default(TWebUIDatasetResolution);
  Picture.MinWidth := Width;
  Picture.MaxWidth := Width;
  Picture.MinHeight := Height;
  Picture.MaxHeight := Height;
  if Width > Height then Picture.Landscape := 1
  else if Width < Height then Picture.Portrait := 1
  else Picture.Square := 1;
  Include(Picture);
end;

procedure TWebUIDatasetResolution.Include(const Other: TWebUIDatasetResolution);
begin
  if not Other.IsKnown() then exit;
  if not IsKnown() then
  begin
    Self := Other;
    exit;
  end;
  MinWidth := Min(MinWidth, Other.MinWidth);
  MaxWidth := Max(MaxWidth, Other.MaxWidth);
  MinHeight := Min(MinHeight, Other.MinHeight);
  MaxHeight := Max(MaxHeight, Other.MaxHeight);
  Inc(Landscape, Other.Landscape);
  Inc(Portrait, Other.Portrait);
  Inc(Square, Other.Square);
end;

function TWebUIDatasetResolution.IsKnown(): boolean;
begin
  Result := (MinWidth > 0) and (MinHeight > 0);
end;

function TWebUIDatasetResolution.IsUniform(): boolean;
begin
  Result := IsKnown() and (MinWidth = MaxWidth) and (MinHeight = MaxHeight);
end;

function TWebUIDatasetResolution.AsJSON(): TJSONObject;
begin
  Result := TJSONObject.Create(['min_width', MinWidth, 'max_width', MaxWidth,
    'min_height', MinHeight, 'max_height', MaxHeight,
    'landscape', Landscape, 'portrait', Portrait, 'square', Square]);
  if IsUniform() then
  begin
    Result.Add('kind', 'uniform');
    Result.Add('width', MinWidth);
    Result.Add('height', MinHeight);
  end
  else
  begin
    if IsKnown() then Result.Add('kind', 'mixed')
    else Result.Add('kind', 'unknown');
    Result.Add('width', TJSONNull.Create);
    Result.Add('height', TJSONNull.Create);
  end;
end;

function CategoryFolderName(CategoryIndex: integer): string;
begin
  Result := Format('%.3d', [CategoryIndex]);
end;

function PictureFileName(PictureNumber: integer): string;
begin
  Result := Format('%.6d', [PictureNumber]) + csPictureExtension;
end;

// The number of a picture file name the server makes; 0 for any other name.
function PictureNumberOf(const FileName: string): integer;
begin
  Result := 0;
  if IsDecimalDigits(Copy(FileName, 1, 6), 6) then
    Result := StrToInt(Copy(FileName, 1, 6));
  if FileName <> PictureFileName(Result) then Result := 0;
end;

function PictureCount(const Dataset: TWebUIDataset): integer;
var
  CategoryPos: integer;
  Part: TWebUIDatasetPart;
begin
  Result := 0;
  for CategoryPos := 0 to High(Dataset.Categories) do
    for Part := Low(Part) to High(Part) do
      Inc(Result, Dataset.Categories[CategoryPos].PictureCounts[Part]);
end;

function ShuffledPositions(Count: integer; Seed: int64): TIntegerDynArray;
var
  Position, OtherPos, Swapped: integer;
  Base: UInt64;
begin
  Result := nil;
  SetLength(Result, Count);
  for Position := 0 to Count - 1 do Result[Position] := Position;
  Base := SplitMix64(UInt64(Seed));
  // Fisher-Yates; draw i is SplitMix64 of the seed's hash xor i.
  for Position := Count - 1 downto 1 do
  begin
    OtherPos := integer(SplitMix64(Base xor UInt64(Position)) mod
      UInt64(Position + 1));
    Swapped := Result[Position];
    Result[Position] := Result[OtherPos];
    Result[OtherPos] := Swapped;
  end;
end;

function DatasetHeldOutCount(TrainingCount: integer): integer;
begin
  Result := Max(1, Min(TrainingCount - 1, (TrainingCount +
    csWebUIHeldOutShare div 2) div csWebUIHeldOutShare));
end;

// The names below Folder, sorted: the picture files (*.png) when IsPictures,
// else every entry. Bytes: the sum of the sizes of the listed files.
function NamesIn(const Folder: string; IsPictures: boolean;
  out Bytes: int64): TStringList;
var
  Info: TSearchRec;
begin
  Bytes := 0;
  Result := TStringList.Create;
  if FindFirst(Folder + '*', faAnyFile or faSymLink, Info) = 0 then
  try
    repeat
      if (Info.Name = '.') or (Info.Name = '..') then continue;
      if IsPictures and (((Info.Attr and faDirectory) <> 0) or
        (ExtractFileExt(Info.Name) <> csPictureExtension)) then continue;
      Result.Add(Info.Name);
      if (Info.Attr and faDirectory) = 0 then Inc(Bytes, Info.Size);
    until FindNext(Info) <> 0;
  finally
    FindClose(Info);
  end;
  Result.Sort;
end;

// The object of Dataset.SourceDetails without kind and address; empty when
// there are none.
function SourceDetailsJSON(const Dataset: TWebUIDataset): TJSONObject;
var
  Parsed: TJSONData;
begin
  Parsed := nil;
  if Dataset.SourceDetails <> '' then
  try
    Parsed := GetJSON(Dataset.SourceDetails);
  except
    Parsed := nil;
  end;
  if Parsed is TJSONObject then Result := TJSONObject(Parsed)
  else
  begin
    Parsed.Free;
    Result := TJSONObject.Create;
  end;
  if Result.IndexOfName('kind') >= 0 then Result.Delete('kind');
  if Result.IndexOfName('address') >= 0 then Result.Delete('address');
end;

function DatasetJSON(const Dataset: TWebUIDataset;
  WithCategories: boolean): TJSONObject;
var
  Categories, LeftOut: TJSONArray;
  CategoryPos: integer;
  Source: TJSONObject;
begin
  Source := SourceDetailsJSON(Dataset);
  Source.Add('kind', Dataset.SourceKind);
  if Dataset.SourceAddress = '' then Source.Add('address', TJSONNull.Create)
  else Source.Add('address', Dataset.SourceAddress);
  Result := TJSONObject.Create([
    'id', Dataset.Id,
    'name', Dataset.Name,
    'state', csWebUIDatasetStateNames[Dataset.State],
    'source', Source,
    'added_ms', Dataset.AddedMs,
    'category_count', Length(Dataset.Categories),
    'picture_count', PictureCount(Dataset),
    'resolution', Dataset.Resolution.AsJSON(),
    'external', Dataset.SourceKind = csWebUIDatasetSourceServer,
    'stored_bytes', TJSONInt64Number.Create(Dataset.StoredBytes),
    'in_use', Dataset.ReservationCount > 0,
    'revision', Dataset.Revision]);
  if Dataset.State = wdsReady then
  begin
    Result.Add('finished_ms', Dataset.FinishedMs);
    Result.Add('split_seed', Dataset.SplitSeed);
  end
  else
  begin
    Result.Add('finished_ms', TJSONNull.Create);
    Result.Add('split_seed', TJSONNull.Create);
  end;
  LeftOut := TJSONArray.Create;
  for CategoryPos := 0 to High(Dataset.LeftOut) do
    LeftOut.Add(TJSONObject.Create(['name', Dataset.LeftOut[CategoryPos].Name,
      'pictures', Dataset.LeftOut[CategoryPos].PictureCount,
      'reason', Dataset.LeftOut[CategoryPos].Reason]));
  Result.Add('left_out', LeftOut);
  if not WithCategories then exit;
  Categories := TJSONArray.Create;
  for CategoryPos := 0 to High(Dataset.Categories) do
    Categories.Add(TJSONObject.Create([
      'name', Dataset.Categories[CategoryPos].Name,
      'folder', CategoryFolderName(CategoryPos),
      'training', Dataset.Categories[CategoryPos].PictureCounts[wdpTraining],
      'held_out', Dataset.Categories[CategoryPos].PictureCounts[wdpHeldOut]]));
  Result.Add('categories', Categories);
end;

function DatasetLimitsJSON(): TJSONObject;
begin
  Result := UploadedImageLimitsJSON();
  Result.Add('datasets_max', csWebUIMaxDatasets);
  Result.Add('categories_min', csWebUIMinDatasetCategories);
  Result.Add('categories_max', csWebUIMaxDatasetCategories);
  Result.Add('pictures_max', csWebUIMaxDatasetPictures);
  Result.Add('stored_bytes_max', csWebUIMaxDatasetBytes);
  Result.Add('name_chars_max', csWebUIMaxDatasetNameChars);
  Result.Add('category_name_chars_max', csWebUIMaxCategoryNameChars);
  Result.Add('picture_side_min', csWebUIMinDatasetPictureSide);
  Result.Add('picture_side_max', csWebUIMaxDatasetPictureSide);
  Result.Add('idle_seconds_max', csWebUIDatasetIdleMs div 1000);
end;

function DatasetNameProblem(const Name: string): string;
begin
  Result := '';
  if not IsWebUIDisplayText(Name, csWebUIMaxDatasetNameChars) then
    Result := Format('The dataset name must have 1 to %d characters, with no' +
      ' line breaks, control characters or text-direction marks. Type another' +
      ' name.', [csWebUIMaxDatasetNameChars]);
end;

function CutToChars(const Text: string; MaxChars: integer): string;
var
  WideText: UnicodeString;
  CutPos: integer;
begin
  WideText := UTF8Decode(Text);
  CutPos := Min(Length(WideText), MaxChars);
  if (CutPos > 0) and (CutPos < Length(WideText)) and
    (Ord(WideText[CutPos]) >= $D800) and (Ord(WideText[CutPos]) <= $DBFF) then
    Dec(CutPos);
  Result := Trim(UTF8Encode(Copy(WideText, 1, CutPos)));
end;

function DatasetCategoryNames(const Names: array of string): TStringArray;
var
  SafeNames: TStringArray;
  NamePos, Copies: integer;
  Name, Base: string;

  function IsTaken(const Candidate: string): boolean;
  var
    TakenPos: integer;
  begin
    for TakenPos := 0 to NamePos - 1 do
      if SafeNames[TakenPos] = Candidate then Exit(true);
    Result := false;
  end;

begin
  SafeNames := nil;
  SetLength(SafeNames, Length(Names));
  for NamePos := 0 to High(Names) do
  begin
    Name := Trim(Names[NamePos]);
    if not IsWebUIDisplayText(Name, csWebUIMaxCategoryNameChars) then
      Name := CutToChars(Name, csWebUIMaxCategoryNameChars);
    if not IsWebUIDisplayText(Name, csWebUIMaxCategoryNameChars) then
      Name := Format('class %d', [NamePos + 1]);
    Base := Name;
    Copies := 1;
    while IsTaken(Name) do
    begin
      Inc(Copies);
      Name := CutToChars(Base, csWebUIMaxCategoryNameChars - 8) +
        Format(' (%d)', [Copies]);
    end;
    SafeNames[NamePos] := Name;
  end;
  Result := SafeNames;
end;

procedure InspectDatasetPicture(const FileName: string; out Width, Height: integer;
  Picture: TNNetVolume);
var
  Data: TMemoryStream;
  FileStream: TFileStream;
  ImageFormat: TWebUIImageFormat;
  Extension: string;
  ImageWidth, ImageHeight, ByteCount: int64;
begin
  Data := nil;
  try
    try
      if not IsRegularFile(FileName) then
        raise EReadError.Create('Expected a regular file.');
      Extension := LowerCase(ExtractFileExt(FileName));
      if (Picture = nil) and (Extension = csPictureExtension) then
      begin
        if not ReadPNGSize(FileName, ImageWidth, ImageHeight, true) or
          (CheckImageSize(ImageWidth, ImageHeight, csWebUIMaxUploadSide,
            csWebUIMaxUploadPixels) = 0) then
          raise EReadError.Create('Invalid, incomplete or oversized PNG file.');
        ImageFormat := wifPNG;
      end
      else
      begin
        FileStream := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
        try
          ByteCount := FileStream.Size;
          if (ByteCount <= 0) or (ByteCount > csWebUIMaxUploadBytes) then
            raise EReadError.Create('The file is empty or exceeds the image byte limit.');
          Data := TMemoryStream.Create;
          Data.Size := ByteCount;
          FileStream.ReadBuffer(Data.Memory^, ByteCount);
        finally
          FileStream.Free;
        end;
        if Picture = nil then
          ImageFormat := CheckJPEGOrBMPSize(Data, ImageWidth, ImageHeight)
        else
        begin
          ReadDatasetPicture(Data, Picture, ImageFormat);
          ImageWidth := Picture.SizeX;
          ImageHeight := Picture.SizeY;
        end;
      end;
      if Extension = '.jpg' then Extension := '.jpeg';
      if not (ImageFormat in [wifPNG, wifJPEG, wifBMP]) or
        (Extension <> '.' + csWebUIImageFormatNames[ImageFormat]) then
        raise EReadError.Create('The file extension does not match the image format.');
      Width := ImageWidth;
      Height := ImageHeight;
    except
      on E: Exception do
        Refuse(400, 'dataset_picture_invalid', Format('Cannot read picture "%s". %s',
          [ExtractFileName(FileName), E.Message]));
    end;
  finally
    Data.Free;
  end;
end;

procedure ReadDatasetPictureSize(const FileName: string; out Width, Height: integer);
begin
  InspectDatasetPicture(FileName, Width, Height, nil);
end;

procedure ReadDatasetPictureFile(const FileName: string; Picture: TNNetVolume);
var
  Width, Height: integer;
begin
  InspectDatasetPicture(FileName, Width, Height, Picture);
end;

function ReadDatasetPicture(Data: TMemoryStream; Picture: TNNetVolume;
  out ImageFormat: TWebUIImageFormat;
  TryReservePixels: TWebUITryReserveImagePixels): boolean;
var
  Image: TFPMemoryImage;
begin
  Image := DecodeUploadedImage(Data, csWebUIMaxUploadSide,
    csWebUIMaxUploadPixels, ImageFormat, TryReservePixels);
  Result := Image <> nil;
  if not Result then exit;
  try
    LoadImageIntoVolume(Image, Picture);
  finally
    Image.Free;
  end;
end;

procedure ShrinkDatasetPicture(Picture: TNNetVolume; MaxSide: integer);
var
  LongSide: integer;
begin
  LongSide := Max(Picture.SizeX, Picture.SizeY);
  if LongSide > MaxSide then
    ResizeImagePIL(Picture, Picture,
      Max(1, Round(Picture.SizeX * MaxSide / LongSide)),
      Max(1, Round(Picture.SizeY * MaxSide / LongSide)), irfBilinear, true);
end;

procedure FitDatasetPicture(Picture: TNNetVolume; Width, Height: integer);
var
  Cropped: TNNetVolume;
  CropWidth, CropHeight: integer;
begin
  if (Picture.SizeX = Width) and (Picture.SizeY = Height) then exit;
  CropWidth := EnsureRange(Round(Picture.SizeY * Width / Height), 1, Picture.SizeX);
  CropHeight := EnsureRange(Round(Picture.SizeX * Height / Width), 1, Picture.SizeY);
  Cropped := TNNetVolume.Create;
  try
    Cropped.CopyCropping(Picture, (Picture.SizeX - CropWidth) div 2,
      (Picture.SizeY - CropHeight) div 2, CropWidth, CropHeight);
    ResizeImagePIL(Cropped, Picture, Width, Height, irfBilinear, true);
  finally
    Cropped.Free;
  end;
end;

// The most bytes the PNG of Picture can take: raw RGB rows with their filter
// byte, plus the zlib and chunk overhead of stored (incompressible) blocks.
function MaxPictureFileBytes(Width, Height: integer): int64;
var
  RawBytes: int64;
begin
  RawBytes := int64(Width * 3 + 1) * Height;
  Result := RawBytes + RawBytes div 16000 * 5 + 64 * 1024;
end;

{ TWebUIDatasetStore }

constructor TWebUIDatasetStore.Create(const ADatasetsDir: string;
  AMaxDatasets: integer; AIdleMs: int64);
begin
  inherited Create;
  FLock := TCriticalSection.Create;
  // Absolute: RemoveFolderTree refuses relative paths.
  FDatasetsDir := IncludeTrailingPathDelimiter(ExpandFileName(ADatasetsDir));
  FMaxDatasets := AMaxDatasets;
  FIdleMs := AIdleMs;
end;

destructor TWebUIDatasetStore.Destroy;
begin
  FLock.Free;
  inherited Destroy;
end;

function TWebUIDatasetStore.IndexOf(const Id: string): integer;
begin
  for Result := 0 to High(FDatasets) do
    if FDatasets[Result].Id = Id then exit;
  Result := -1;
end;

function TWebUIDatasetStore.CopyAt(Index: integer): TWebUIDataset;
begin
  Result := FDatasets[Index];
  Result.Categories := Copy(FDatasets[Index].Categories);
  Result.LeftOut := Copy(FDatasets[Index].LeftOut);
end;

function TWebUIDatasetStore.IndexOrRefuse(const Id: string; Writer: TObject): integer;
begin
  Result := IndexOf(Id);
  if (Result < 0) or (FDatasets[Result].Writer <> Writer) then
    Refuse(404, 'dataset_not_found', csDatasetNotFoundText);
  FDatasets[Result].LastRequestMs := WebUIUnixMs();
end;

procedure TWebUIDatasetStore.RefuseUnlessReceiving(Index: integer);
begin
  if FDatasets[Index].State = wdsBroken then
    Refuse(409, 'dataset_broken', csDatasetBrokenText);
  if (FDatasets[Index].State <> wdsReceiving) or FDatasets[Index].IsFinishing then
    Refuse(409, 'dataset_not_receiving', 'This dataset is finished, so no' +
      ' picture can be added to it. Make a new dataset for more pictures.');
end;

procedure TWebUIDatasetStore.RefuseUnlessRoom(Index, CategoryIndex: integer;
  MaxBytes: int64);
var
  CountAdvice, BytesAdvice: string;
begin
  if not InRange(CategoryIndex, 0, High(FDatasets[Index].Categories)) then
    Refuse(400, 'category_unknown', Format('This dataset has no class number' +
      ' %d. Reload the page, then send the pictures again.', [CategoryIndex]));
  CountAdvice := 'Finish it with these pictures, or choose a folder with fewer.';
  BytesAdvice := 'Finish it with these pictures, or send smaller pictures.';
  if FDatasets[Index].State = wdsReady then
  begin
    CountAdvice := 'Remove pictures you do not need, then try again.';
    BytesAdvice := CountAdvice;
  end;
  if PictureCount(FDatasets[Index]) + FDatasets[Index].WritingCount >=
    csWebUIMaxDatasetPictures then
    Refuse(409, 'dataset_full', Format('This dataset holds %s pictures, the' +
      ' most this program keeps in one dataset. %s',
      [GroupedNumber(csWebUIMaxDatasetPictures), CountAdvice]));
  // Writes in progress count with the most their files can take.
  if FDatasets[Index].StoredBytes + FDatasets[Index].WritingBytes + MaxBytes >
    csWebUIMaxDatasetBytes then
    Refuse(409, 'dataset_full', Format('The pictures of this dataset take %d' +
      ' GB, the most this program keeps for one dataset. %s',
      [csWebUIMaxDatasetBytes div (1024 * 1024 * 1024), BytesAdvice]));
end;

procedure TWebUIDatasetStore.RefuseIfFolderLinked();
begin
  if FIsFolderLinked then
    Refuse(500, 'datasets_folder_linked', 'The datasets folder ' +
      ExcludeTrailingPathDelimiter(FDatasetsDir) + ' is a link to another' +
      ' folder, so this program keeps no datasets there. Replace the link with' +
      ' a folder, then start the program again.');
end;

function TWebUIDatasetStore.PartFolder(const Id: string;
  Part: TWebUIDatasetPart): string;
begin
  Result := FDatasetsDir + Id + PathDelim + csWebUIDatasetPartFolders[Part] +
    PathDelim;
end;

procedure TWebUIDatasetStore.WriteRecord(const Dataset: TWebUIDataset;
  PendingChange: PWebUIPictureChange);
var
  Root, Source, Pending: TJSONObject;
  Categories, LeftOut: TJSONArray;
  CategoryPos: integer;
  IsSaved: boolean;
begin
  Source := SourceDetailsJSON(Dataset);
  Source.Add('kind', Dataset.SourceKind);
  Source.Add('address', Dataset.SourceAddress);
  Categories := TJSONArray.Create;
  for CategoryPos := 0 to High(Dataset.Categories) do
  begin
    Categories.Add(TJSONObject.Create([
      'name', Dataset.Categories[CategoryPos].Name,
      'training', Dataset.Categories[CategoryPos].PictureCounts[wdpTraining],
      'held_out', Dataset.Categories[CategoryPos].PictureCounts[wdpHeldOut]]));
    if Dataset.Categories[CategoryPos].LastPictureNumber > 0 then
      Categories.Objects[CategoryPos].Add('last_number',
        Dataset.Categories[CategoryPos].LastPictureNumber);
  end;
  LeftOut := TJSONArray.Create;
  for CategoryPos := 0 to High(Dataset.LeftOut) do
    LeftOut.Add(TJSONObject.Create(['name', Dataset.LeftOut[CategoryPos].Name,
      'pictures', Dataset.LeftOut[CategoryPos].PictureCount,
      'reason', Dataset.LeftOut[CategoryPos].Reason]));
  Root := TJSONObject.Create([
    'version', 1,
    'id', Dataset.Id,
    'name', Dataset.Name,
    'state', csWebUIDatasetStateNames[Dataset.State],
    'source', Source,
    'added_ms', Dataset.AddedMs,
    'finished_ms', Dataset.FinishedMs,
    'split_seed', Dataset.SplitSeed,
    'stored_bytes', TJSONInt64Number.Create(Dataset.StoredBytes),
    'resolution', Dataset.Resolution.AsJSON(),
    'categories', Categories,
    'left_out', LeftOut,
    'revision', Dataset.Revision]);
  if PendingChange <> nil then
  begin
    Pending := TJSONObject.Create(['from', PendingChange^.FromCategory,
      'to', PendingChange^.ToCategory,
      'part', csWebUIDatasetPartFolders[PendingChange^.Part],
      'file', PendingChange^.FileName, 'new_file', PendingChange^.NewFileName]);
    if PendingChange^.ToCategory < 0 then
    begin
      Pending.Nulls['to'] := true;
      Pending.Nulls['new_file'] := true;
    end;
    if PendingChange^.FromCategory = csWebUIFromAddedPicture then
    begin
      Pending.Nulls['from'] := true;
      Pending.Nulls['file'] := true;
    end;
    Root.Add('pending_change', Pending);
  end;
  if Dataset.ExternalFingerprint <> '' then
    Root.Add('external_fingerprint', Dataset.ExternalFingerprint);
  try
    IsSaved := WriteFileReplacing(FDatasetsDir + Dataset.Id + PathDelim +
      csWebUIDatasetRecordFile, Root.FormatJSON());
  finally
    Root.Free;
  end;
  if not IsSaved then
    raise EWebUIDatasetSaveError.Create('The dataset could not be saved in ' +
      FDatasetsDir + Dataset.Id + '. Free some disk space or check the' +
      ' folder''s rights.');
end;

// Ignore incomplete or inconsistent dimensions. LoadAll scans those records.
procedure ReadResolution(Root: TJSONObject; var Dataset: TWebUIDataset);
var
  Item: TJSONObject;
  Resolution: TWebUIDatasetResolution;
  Total: integer;
begin
  if not (Root.Find('resolution') is TJSONObject) then exit;
  Item := Root.Objects['resolution'];
  Total := PictureCount(Dataset);
  try
    Resolution.MinWidth := Item.Get('min_width', 0);
    Resolution.MaxWidth := Item.Get('max_width', 0);
    Resolution.MinHeight := Item.Get('min_height', 0);
    Resolution.MaxHeight := Item.Get('max_height', 0);
    Resolution.Landscape := Item.Get('landscape', -1);
    Resolution.Portrait := Item.Get('portrait', -1);
    Resolution.Square := Item.Get('square', -1);
    if not Resolution.IsKnown() or
      not InRange(Resolution.MaxWidth, Resolution.MinWidth, csWebUIMaxUploadSide) or
      not InRange(Resolution.MaxHeight, Resolution.MinHeight, csWebUIMaxUploadSide) or
      (Resolution.Landscape < 0) or (Resolution.Portrait < 0) or
      (Resolution.Square < 0) or
      (int64(Resolution.Landscape) + Resolution.Portrait + Resolution.Square <> Total)
      then exit;
    if Resolution.IsUniform() then
    begin
      if (Item.Get('kind', '') <> 'uniform') or
        (Item.Get('width', 0) <> Resolution.MinWidth) or
        (Item.Get('height', 0) <> Resolution.MinHeight) or
        (Resolution.MinWidth * Resolution.MinHeight > csWebUIMaxUploadPixels) or
        ((Resolution.MinWidth = Resolution.MinHeight) and (Resolution.Square <> Total)) or
        ((Resolution.MinWidth > Resolution.MinHeight) and (Resolution.Landscape <> Total)) or
        ((Resolution.MinWidth < Resolution.MinHeight) and (Resolution.Portrait <> Total))
        then exit;
    end
    else if Item.Get('kind', '') <> 'mixed' then exit;
    Dataset.Resolution := Resolution;
  except
    // The picture files can still supply the dimensions.
  end;
end;

// The record's pending change, with FromCategory -1 when it is not one that
// WriteRecord made for Dataset: the names become paths.
function ReadPendingChange(Node: TJSONData;
  const Dataset: TWebUIDataset): TWebUIPictureChange;
var
  Change: TWebUIPictureChange;
  Item: TJSONObject;
  PartIndex: integer;
begin
  Change := Default(TWebUIPictureChange);
  Result := Default(TWebUIPictureChange);
  Result.FromCategory := -1;
  if not (Node is TJSONObject) then exit;
  Item := TJSONObject(Node);
  PartIndex := AnsiIndexStr(Item.Get('part', ''), csWebUIDatasetPartFolders);
  Change.FromCategory := Item.Get('from', -1);
  Change.ToCategory := Item.Get('to', -1);
  Change.FileName := Item.Get('file', '');
  Change.NewFileName := Item.Get('new_file', '');
  if PartIndex < 0 then exit;
  Change.Part := TWebUIDatasetPart(PartIndex);
  if Item.Find('from') is TJSONNull then
  begin
    if not (Item.Find('file') is TJSONNull) or (Change.ToCategory < 0) then exit;
    Change.FromCategory := csWebUIFromAddedPicture;
  end
  else if (PictureNumberOf(Change.FileName) = 0) or
    not InRange(Change.FromCategory, 0, High(Dataset.Categories)) or
    (Change.ToCategory = Change.FromCategory) or
    (Dataset.Categories[Change.FromCategory].PictureCounts[Change.Part] < 2) then exit;
  if Item.Find('to') is TJSONNull then
  begin
    if not (Item.Find('new_file') is TJSONNull) then exit;
  end
  else if not InRange(Change.ToCategory, 0, High(Dataset.Categories)) or
    (PictureNumberOf(Change.NewFileName) = 0) then exit;
  Result := Change;
end;

// The record of the dataset folder Id: drrReady with Dataset; drrUnfinished
// when there is none or it is receiving or broken; else drrUnreadable.
// HasUnclearChange tells that PendingChange holds a change to settle.
function ReadDatasetRecord(const FileName, Id: string;
  out Dataset: TWebUIDataset;
  out PendingChange: TWebUIPictureChange): TDatasetRecordReading;
var
  Lines: TStringList;
  Parsed: TJSONData;
  Root, Item: TJSONObject;
  Categories, LeftOut: TJSONArray;
  ItemPos: integer;
  StateName: string;
begin
  Dataset := Default(TWebUIDataset);
  PendingChange := Default(TWebUIPictureChange);
  if IsSymbolicLink(FileName) then Exit(drrUnreadable);
  if not FileExists(FileName) then Exit(drrUnfinished);
  if not IsRegularFile(FileName) then Exit(drrUnreadable);
  Result := drrUnreadable;
  Parsed := nil;
  Lines := TStringList.Create;
  try
    try
      Lines.LoadFromFile(FileName);
      Parsed := GetJSON(Lines.Text);
      if not (Parsed is TJSONObject) then exit;
      Root := TJSONObject(Parsed);
      StateName := Root.Get('state', '');
      if (StateName = csWebUIDatasetStateNames[wdsReceiving]) or
        (StateName = csWebUIDatasetStateNames[wdsBroken]) then
        Exit(drrUnfinished);
      if not ((Root.Get('id', '') = Id) and
        (StateName = csWebUIDatasetStateNames[wdsReady]) and
        IsWebUIDisplayText(Root.Get('name', ''), csWebUIMaxDatasetNameChars) and
        (Root.Find('categories') is TJSONArray) and
        (Root.Find('source') is TJSONObject)) then exit;
      Dataset.Id := Id;
      Dataset.Name := Root.Get('name', '');
      Dataset.State := wdsReady;
      Dataset.SourceKind := Root.Objects['source'].Get('kind', '');
      Dataset.SourceAddress := Root.Objects['source'].Get('address', '');
      Item := TJSONObject(Root.Objects['source'].Clone);
      try
        if Item.IndexOfName('kind') >= 0 then Item.Delete('kind');
        if Item.IndexOfName('address') >= 0 then Item.Delete('address');
        if Item.Count > 0 then Dataset.SourceDetails := Item.AsJSON;
      finally
        Item.Free;
      end;
      Dataset.AddedMs := Root.Get('added_ms', int64(0));
      Dataset.FinishedMs := Root.Get('finished_ms', int64(0));
      Dataset.LastRequestMs := Dataset.FinishedMs;
      Dataset.SplitSeed := Root.Get('split_seed', int64(0));
      Dataset.StoredBytes := Root.Get('stored_bytes', int64(0));
      Dataset.ExternalFingerprint := Root.Get('external_fingerprint', '');
      Categories := Root.Arrays['categories'];
      if (Categories.Count < csWebUIMinDatasetCategories) or
        (Categories.Count > csWebUIMaxDatasetCategories) then exit;
      SetLength(Dataset.Categories, Categories.Count);
      for ItemPos := 0 to Categories.Count - 1 do
      begin
        if not (Categories[ItemPos] is TJSONObject) then exit;
        Item := Categories.Objects[ItemPos];
        Dataset.Categories[ItemPos].Name := Item.Get('name', '');
        Dataset.Categories[ItemPos].PictureCounts[wdpTraining] :=
          Item.Get('training', 0);
        Dataset.Categories[ItemPos].PictureCounts[wdpHeldOut] :=
          Item.Get('held_out', 0);
        if not InRange(Item.Get('training', int64(0)), 1, csWebUIMaxDatasetPictures)
          or not InRange(Item.Get('held_out', int64(0)), 1, csWebUIMaxDatasetPictures)
          then exit;
        Dataset.Categories[ItemPos].LastPictureNumber := EnsureRange(
          Item.Get('last_number', 0), 0, csWebUIMaxPictureNumber);
      end;
      if PictureCount(Dataset) > csWebUIMaxDatasetPictures then exit;
      Dataset.Revision := Root.Get('revision', 0);
      Dataset.HasUnclearChange := Root.Find('pending_change') <> nil;
      if Dataset.HasUnclearChange then
        PendingChange := ReadPendingChange(Root.Find('pending_change'), Dataset);
      ReadResolution(Root, Dataset);
      if Root.Find('left_out') is TJSONArray then
      begin
        LeftOut := Root.Arrays['left_out'];
        SetLength(Dataset.LeftOut, LeftOut.Count);
        for ItemPos := 0 to LeftOut.Count - 1 do
          if LeftOut[ItemPos] is TJSONObject then
          begin
            Dataset.LeftOut[ItemPos].Name :=
              LeftOut.Objects[ItemPos].Get('name', '');
            Dataset.LeftOut[ItemPos].Reason :=
              LeftOut.Objects[ItemPos].Get('reason', '');
            Dataset.LeftOut[ItemPos].PictureCount :=
              LeftOut.Objects[ItemPos].Get('pictures', 0);
          end;
      end;
      Result := drrReady;
    except
      // A field of another type, or text that is not JSON.
      Result := drrUnreadable;
    end;
  finally
    Parsed.Free;
    Lines.Free;
  end;
end;

function TWebUIDatasetStore.LoadAll(out UnreadableCount: integer): integer;
var
  Info: TSearchRec;
  Names: TStringList;
  NamePos: integer;
  Folder: string;
  Dataset: TWebUIDataset;
  PendingChange: TWebUIPictureChange;
begin
  Result := 0;
  UnreadableCount := 0;
  Names := TStringList.Create;
  FLock.Enter;
  try
    SetLength(FDatasets, 0);
    ForceDirectories(FDatasetsDir);
    // A linked folder may hold anything: the store neither reads, writes nor
    // deletes through it, and refuses every dataset request.
    FIsFolderLinked := IsSymbolicLink(ExcludeTrailingPathDelimiter(FDatasetsDir));
    if FIsFolderLinked then exit;
    if FindFirst(FDatasetsDir + '*', faAnyFile or faSymLink, Info) = 0 then
    try
      repeat
        if ((Info.Attr and faDirectory) <> 0) and IsWebUITimeId(Info.Name) and
          not IsSymbolicLink(FDatasetsDir + Info.Name) then Names.Add(Info.Name);
      until FindNext(Info) <> 0;
    finally
      FindClose(Info);
    end;
    Names.Sort;
    for NamePos := 0 to Names.Count - 1 do
    begin
      Folder := FDatasetsDir + Names[NamePos];
      case ReadDatasetRecord(Folder + PathDelim + csWebUIDatasetRecordFile,
        Names[NamePos], Dataset, PendingChange) of
        drrReady:
          begin
            if Dataset.HasUnclearChange then
              SettlePendingChange(Dataset, PendingChange);
            if not Dataset.Resolution.IsKnown() or
              ((Dataset.SourceKind = csWebUIDatasetSourceServer) and
               (Dataset.ExternalFingerprint = '')) then
            try
              ScanPictures(Dataset, nil, nil);
            except
              // Keep the record and files even if a legacy folder is unavailable.
              on E: EWebUIDatasetRefused do
                Dataset.Resolution := Default(TWebUIDatasetResolution);
            end;
            if Dataset.IsRecordStale then
            try
              WriteRecord(Dataset);
              Dataset.IsRecordStale := false;
            except
              // The pending change stays on disk for the next start.
              on E: EWebUIDatasetSaveError do ;
            end;
            if not Dataset.IsRecordStale and not Dataset.HasUnclearChange then
            begin
              DeleteFile(Folder + PathDelim + csWebUIRemovedPictureFile);
              DeleteFile(Folder + PathDelim + csWebUIAddedPictureFile);
            end;
            Insert(Dataset, FDatasets, Length(FDatasets));
          end;
        // No record (a create or delete that stopped half way), receiving
        // (the page that sent it is gone) or broken: nothing can use it.
        drrUnfinished:
          if RemoveFolderTree(Folder) then Inc(Result);
        drrUnreadable: Inc(UnreadableCount);
      end;
    end;
  finally
    FLock.Leave;
    Names.Free;
  end;
end;

procedure TWebUIDatasetStore.RemoveIdle();
var
  Index: integer;
  NowMs: int64;
  IdleIds: TStringList;
begin
  IdleIds := TStringList.Create;
  try
    FLock.Enter;
    try
      NowMs := WebUIUnixMs();
      for Index := High(FDatasets) downto 0 do
        if (FDatasets[Index].State = wdsReceiving) and
          (FDatasets[Index].Writer = nil) and
          (FDatasets[Index].WritingCount = 0) and
          not FDatasets[Index].IsFinishing and
          (FDatasets[Index].ReservationCount = 0) and
          (NowMs - FDatasets[Index].LastRequestMs > FIdleMs) then
        begin
          IdleIds.Add(FDatasets[Index].Id);
          System.Delete(FDatasets, Index, 1);
        end;
    finally
      FLock.Leave;
    end;
    // Out of the list, so no request reaches them; a new id never equals one
    // while its folder exists (CreateDataset).
    for Index := 0 to IdleIds.Count - 1 do
    begin
      DeleteFile(FDatasetsDir + IdleIds[Index] + PathDelim +
        csWebUIDatasetRecordFile);
      RemoveFolderTree(FDatasetsDir + IdleIds[Index]);
    end;
  finally
    IdleIds.Free;
  end;
end;

function TWebUIDatasetStore.CreateDataset(const Name: string;
  const CategoryNames: array of string;
  const SourceKind, SourceAddress, SourceDetails: string;
  External: PWebUIDataset; Writer: TObject): TWebUIDataset;
var
  CategoryPos, OtherPos: integer;
  Trimmed: string;

  function IsIdTaken(const Id: string): boolean;
  begin
    Result := (IndexOf(Id) >= 0) or DirectoryExists(FDatasetsDir + Id);
  end;

begin
  RefuseIfFolderLinked();
  if DatasetNameProblem(Name) <> '' then
    Refuse(400, 'dataset_name_invalid', DatasetNameProblem(Name));
  if Length(CategoryNames) < csWebUIMinDatasetCategories then
    Refuse(400, 'too_few_categories', Format('A classifier needs at least %d' +
      ' classes, and this dataset names %d. Choose a folder with a subfolder' +
      ' for each class.', [csWebUIMinDatasetCategories, Length(CategoryNames)]));
  if Length(CategoryNames) > csWebUIMaxDatasetCategories then
    Refuse(400, 'too_many_categories', Format('This dataset names %s classes;' +
      ' this program takes at most %s. Choose a folder with fewer' +
      ' subfolders.', [GroupedNumber(Length(CategoryNames)),
      GroupedNumber(csWebUIMaxDatasetCategories)]));
  Result := Default(TWebUIDataset);
  SetLength(Result.Categories, Length(CategoryNames));
  for CategoryPos := 0 to High(CategoryNames) do
  begin
    if not IsWebUIDisplayText(CategoryNames[CategoryPos],
      csWebUIMaxCategoryNameChars) then
      Refuse(400, 'category_name_invalid', Format('The name of class %d must' +
        ' have 1 to %d characters, with no line breaks, control characters or' +
        ' text-direction marks. Rename that folder, then choose it again.',
        [CategoryPos + 1, csWebUIMaxCategoryNameChars]));
    Trimmed := Trim(CategoryNames[CategoryPos]);
    for OtherPos := 0 to CategoryPos - 1 do
      if Result.Categories[OtherPos].Name = Trimmed then
        Refuse(400, 'category_name_repeated', Format('The class name "%s"' +
          ' appears twice. Give each class its own name, then choose the' +
          ' folder again.', [Trimmed]));
    Result.Categories[CategoryPos].Name := Trimmed;
  end;
  Result.Name := Trim(Name);
  Result.SourceKind := SourceKind;
  Result.SourceAddress := SourceAddress;
  Result.SourceDetails := SourceDetails;
  Result.State := wdsReceiving;
  Result.Writer := Writer;
  if External <> nil then
  begin
    if (Writer <> nil) or (Length(External^.Categories) <> Length(CategoryNames)) or
      (SourceKind <> csWebUIDatasetSourceServer) then
      Refuse(400, 'dataset_import_invalid', 'Invalid server folder metadata.');
    Result.State := wdsReady;
    Result.StoredBytes := External^.StoredBytes;
    Result.SplitSeed := External^.SplitSeed;
    Result.Resolution := External^.Resolution;
    Result.ExternalFingerprint := External^.ExternalFingerprint;
    for CategoryPos := 0 to High(CategoryNames) do
      Result.Categories[CategoryPos].PictureCounts :=
        External^.Categories[CategoryPos].PictureCounts;
  end;
  RemoveIdle();
  FLock.Enter;
  try
    if Length(FDatasets) >= FMaxDatasets then
      Refuse(409, 'too_many_datasets', Format('This program keeps at most %d' +
        ' datasets, and there are %d. Delete a dataset you no longer need,' +
        ' then try again.', [FMaxDatasets, Length(FDatasets)]));
    Result.Id := NewWebUITimeId(@IsIdTaken);
    Result.AddedMs := WebUIUnixMs();
    Result.LastRequestMs := Result.AddedMs;
    if External <> nil then Result.FinishedMs := Result.AddedMs;
    // Written under the lock: the id is taken once its folder exists.
    try
      if not ForceDirectories(PartFolder(Result.Id, wdpTraining)) then
        raise EWebUIDatasetSaveError.Create('');
      WriteRecord(Result);
    except
      RemoveFolderTree(FDatasetsDir + Result.Id);
      raise EWebUIDatasetSaveError.Create('The dataset could not be saved in ' +
        ExcludeTrailingPathDelimiter(FDatasetsDir) + '. Free some disk space or' +
        ' check the folder''s rights, then try again.');
    end;
    Insert(Result, FDatasets, Length(FDatasets));
    Result := CopyAt(High(FDatasets));
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIDatasetStore.CheckReceiving(const Id: string);
begin
  FLock.Enter;
  try
    RefuseUnlessReceiving(IndexOrRefuse(Id));
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIDatasetStore.Touch(const Id: string);
var
  Index: integer;
begin
  FLock.Enter;
  try
    Index := IndexOf(Id);
    if Index >= 0 then FDatasets[Index].LastRequestMs := WebUIUnixMs();
  finally
    FLock.Leave;
  end;
end;

function TWebUIDatasetStore.AddPicture(const Id: string; CategoryIndex: integer;
  Part: TWebUIDatasetPart; Picture: TNNetVolume; Writer: TObject): integer;
var
  Index, PictureNumber: integer;
  Folder, FileName: string;
  IsWritten: boolean;
  StoredBytes, MaxBytes: int64;
begin
  MaxBytes := MaxPictureFileBytes(Picture.SizeX, Picture.SizeY);
  FLock.Enter;
  try
    Index := IndexOrRefuse(Id, Writer);
    RefuseUnlessReceiving(Index);
    RefuseUnlessRoom(Index, CategoryIndex, MaxBytes);
    Inc(FDatasets[Index].Categories[CategoryIndex].LastPictureNumber);
    PictureNumber := FDatasets[Index].Categories[CategoryIndex].LastPictureNumber;
    Inc(FDatasets[Index].WritingCount);
    Inc(FDatasets[Index].WritingBytes, MaxBytes);
  finally
    FLock.Leave;
  end;
  Folder := PartFolder(Id, Part) + CategoryFolderName(CategoryIndex) + PathDelim;
  FileName := Folder + PictureFileName(PictureNumber);
  StoredBytes := 0;
  try
    ForceDirectories(Folder);
    IsWritten := SaveImageFromVolumeIntoPNGFile(Picture, FileName + '.tmp',
      {pByteSamples=}true) and
      ReplaceFileWith(FileName + '.tmp', FileName);
    if IsWritten then StoredBytes := StoredFileBytes(FileName);
  except
    IsWritten := false;
  end;
  if not IsWritten then DeleteFile(FileName + '.tmp');
  FLock.Enter;
  try
    // Delete and Finish wait for WritingCount 0, so Index still holds Id.
    Index := IndexOf(Id);
    Dec(FDatasets[Index].WritingCount);
    Dec(FDatasets[Index].WritingBytes, MaxBytes);
    if IsWritten then
    begin
      Inc(FDatasets[Index].Categories[CategoryIndex].PictureCounts[Part]);
      FDatasets[Index].Categories[CategoryIndex].Resolution.Add(
        Picture.SizeX, Picture.SizeY);
      FDatasets[Index].Resolution.Add(Picture.SizeX, Picture.SizeY);
      Inc(FDatasets[Index].StoredBytes, StoredBytes);
    end;
    FDatasets[Index].LastRequestMs := WebUIUnixMs();
    Result := FDatasets[Index].Categories[CategoryIndex].PictureCounts[Part];
  finally
    FLock.Leave;
  end;
  if not IsWritten then
    raise EWebUIDatasetSaveError.Create('The picture could not be saved in ' +
      ExcludeTrailingPathDelimiter(Folder) + '. Free some disk space or check' +
      ' the folder''s rights, then send it again.');
end;

procedure FailDatasetSplit(const Folder: string);
begin
  raise EWebUIDatasetSaveError.Create('The pictures of this dataset could' +
    ' not be arranged in ' + ExcludeTrailingPathDelimiter(Folder) + ', so it' +
    ' cannot be used. Delete it, check the free disk space and the folder''s' +
    ' rights, then send the pictures again.');
end;

function TWebUIDatasetStore.CheckStoredPictures(const Dataset: TWebUIDataset;
  Training, HeldOut: TFileNameList; OnPicture: TWebUIDatasetPictureEvent;
  const IgnoredFile: string): TWebUIDatasetResolution;
var
  Part: TWebUIDatasetPart;
  PartDir, CategoryDir, FileName: string;
  Names: TStringList;
  List: TFileNameList;
  CategoryPos, FilePos, Width, Height: integer;
  FolderBytes, TotalBytes: int64;

  procedure RequireLayout(IsValid: boolean);
  begin
    if IsValid then exit;
    if Dataset.State <> wdsReady then
      FailDatasetSplit(PartDir);
    Refuse(409, 'dataset_changed', csDatasetChangedText);
  end;

begin
  Result := Default(TWebUIDatasetResolution);
  PartDir := FDatasetsDir + Dataset.Id;
  RequireLayout(IsWebUITimeId(Dataset.Id) and
    not IsSymbolicLink(ExcludeTrailingPathDelimiter(FDatasetsDir)) and
    not IsSymbolicLink(FDatasetsDir + Dataset.Id));
  TotalBytes := 0;
  for Part := Low(Part) to High(Part) do
  begin
    if Part = wdpTraining then List := Training else List := HeldOut;
    PartDir := PartFolder(Dataset.Id, Part);
    RequireLayout(not IsSymbolicLink(ExcludeTrailingPathDelimiter(PartDir)));
    Names := NamesIn(PartDir, false, FolderBytes);
    try
      RequireLayout(Names.Count = Length(Dataset.Categories));
      for CategoryPos := 0 to Names.Count - 1 do
        RequireLayout(Names[CategoryPos] = CategoryFolderName(CategoryPos));
    finally
      Names.Free;
    end;
    for CategoryPos := 0 to High(Dataset.Categories) do
    begin
      CategoryDir := PartDir + CategoryFolderName(CategoryPos) + PathDelim;
      RequireLayout(not IsSymbolicLink(ExcludeTrailingPathDelimiter(CategoryDir)));
      Names := NamesIn(CategoryDir, false, FolderBytes);
      try
        Inc(TotalBytes, FolderBytes);
        RequireLayout((Names.Count > 0) and
          (Names.Count = Dataset.Categories[CategoryPos].PictureCounts[Part]));
        for FilePos := 0 to Names.Count - 1 do
        begin
          FileName := CategoryDir + Names[FilePos];
          RequireLayout(PictureNumberOf(Names[FilePos]) > 0);
          if FileName = IgnoredFile then continue;
          // Finish already counted pixels for every successful write.
          if Dataset.State = wdsReady then
          begin
            ReadDatasetPictureSize(FileName, Width, Height);
            Result.Add(Width, Height);
            if Assigned(OnPicture) then OnPicture(FileName, Width, Height);
          end
          else RequireLayout(IsRegularFile(FileName));
          if List <> nil then List.AddInteger(FileName, CategoryPos);
        end;
      finally
        Names.Free;
      end;
    end;
  end;
  RequireLayout(TotalBytes = Dataset.StoredBytes);
end;

procedure TWebUIDatasetStore.ScanPictures(var Dataset: TWebUIDataset;
  Training, HeldOut: TFileNameList; OnPicture: TWebUIDatasetPictureEvent);
var
  Current: TWebUIDataset;
  Resolution: TWebUIDatasetResolution;
begin
  if Dataset.SourceKind = csWebUIDatasetSourceServer then
  begin
    Current := ListExternalPictures(Dataset, Training, HeldOut, OnPicture);
    Resolution := Current.Resolution;
    Dataset.ExternalFingerprint := Current.ExternalFingerprint;
  end
  else Resolution := CheckStoredPictures(Dataset, Training, HeldOut, OnPicture);
  if Dataset.Resolution.IsKnown() and not CompareMem(@Resolution,
    @Dataset.Resolution, SizeOf(Resolution)) then
    Refuse(409, 'dataset_changed', 'The picture sizes in this dataset changed.' +
      ' Check the original files before using this dataset.');
  Dataset.Resolution := Resolution;
end;

procedure TWebUIDatasetStore.ListPictures(const Dataset: TWebUIDataset;
  Training, HeldOut: TFileNameList; OnPicture: TWebUIDatasetPictureEvent);
var
  Checked: TWebUIDataset;
begin
  if Dataset.State <> wdsReady then
    Refuse(409, 'dataset_unavailable', 'Choose a finished dataset.');
  if not Dataset.Resolution.IsKnown() then
    Refuse(409, 'dataset_unavailable', 'The server could not check this dataset.' +
      ' Check that all pictures are readable, then restart the server to scan them again.');
  Checked := Dataset;
  ScanPictures(Checked, Training, HeldOut, OnPicture);
  if Training <> nil then Training.ClassCount := Length(Dataset.Categories);
  if HeldOut <> nil then HeldOut.ClassCount := Length(Dataset.Categories);
end;

function TWebUIDatasetStore.CategoryFolder(const Id: string;
  CategoryIndex: integer; Part: TWebUIDatasetPart): string;
begin
  Result := PartFolder(Id, Part) + CategoryFolderName(CategoryIndex) + PathDelim;
end;

function TWebUIDatasetStore.IsCategoryFolderLinked(const Id: string;
  CategoryIndex: integer; Part: TWebUIDatasetPart): boolean;
begin
  Result := not IsWebUITimeId(Id) or
    IsSymbolicLink(ExcludeTrailingPathDelimiter(FDatasetsDir)) or
    IsSymbolicLink(FDatasetsDir + Id) or
    IsSymbolicLink(ExcludeTrailingPathDelimiter(PartFolder(Id, Part))) or
    IsSymbolicLink(ExcludeTrailingPathDelimiter(CategoryFolder(Id,
      CategoryIndex, Part)));
end;

function TWebUIDatasetStore.StoredPictureNames(const Dataset: TWebUIDataset;
  CategoryIndex: integer; Part: TWebUIDatasetPart): TStringList;
var
  FilePos: integer;
  FolderBytes: int64;
  IsMatching: boolean;
begin
  if IsCategoryFolderLinked(Dataset.Id, CategoryIndex, Part) then Exit(nil);
  Result := NamesIn(CategoryFolder(Dataset.Id, CategoryIndex, Part), false,
    FolderBytes);
  IsMatching := Result.Count =
    Dataset.Categories[CategoryIndex].PictureCounts[Part];
  // Any other name would shift the positions of the pictures after it.
  for FilePos := 0 to Result.Count - 1 do
    IsMatching := IsMatching and (PictureNumberOf(Result[FilePos]) > 0);
  if not IsMatching then FreeAndNil(Result);
end;

// Raises the refusal of a dataset that has no finished pictures.
procedure RefuseUnlessReady(const Dataset: TWebUIDataset; const Consequence: string);
begin
  if Dataset.State = wdsBroken then
    Refuse(409, 'dataset_broken', csDatasetBrokenText);
  if Dataset.State <> wdsReady then
    Refuse(409, 'dataset_not_ready', 'This dataset is not finished, so its' +
      ' pictures cannot be ' + Consequence + ' yet.');
end;

function TWebUIDatasetStore.FindShownDataset(const Id: string;
  CategoryIndex: integer): TWebUIDataset;
begin
  if not Find(Id, Result) then
    Refuse(404, 'dataset_not_found', csDatasetNotFoundText);
  RefuseUnlessReady(Result, 'shown');
  if Result.SourceKind = csWebUIDatasetSourceServer then
    Refuse(409, 'dataset_pictures_external', 'The pictures of this dataset' +
      ' stay in their own folder on the server, so this program does not show them.');
  if (CategoryIndex < 0) or (CategoryIndex > High(Result.Categories)) then
    Refuse(404, 'picture_not_found', csPictureNotFoundText);
end;

procedure TWebUIDatasetStore.RefuseChangedPictures(const Id: string);
var
  Current: TWebUIDataset;
begin
  // Delete takes the dataset off the list before it removes the files.
  if not Find(Id, Current) then
    Refuse(404, 'dataset_not_found', csDatasetNotFoundText);
  if Current.IsChanging then
    Refuse(409, 'dataset_busy', csDatasetChangingText);
  Refuse(409, 'dataset_changed', csDatasetChangedText);
end;

function TWebUIDatasetStore.ListPictureNames(const Id: string;
  CategoryIndex: integer; Part: TWebUIDatasetPart; First, Count: integer;
  out Revision, Total: integer): TStringArray;
var
  Dataset: TWebUIDataset;
  Names: TStringList;
  NamePos: integer;
begin
  Result := nil;
  Dataset := FindShownDataset(Id, CategoryIndex);
  Names := StoredPictureNames(Dataset, CategoryIndex, Part);
  if Names = nil then RefuseChangedPictures(Id);
  try
    Revision := Dataset.Revision;
    Total := Names.Count;
    SetLength(Result, EnsureRange(Total - First, 0, Count));
    for NamePos := 0 to High(Result) do Result[NamePos] := Names[First + NamePos];
  finally
    Names.Free;
  end;
end;

function TWebUIDatasetStore.StoredPictureFile(const Id: string;
  CategoryIndex: integer; Part: TWebUIDatasetPart; Position: integer;
  const ExpectedName: string): string;
var
  Dataset: TWebUIDataset;
  Names: TStringList;
begin
  Dataset := FindShownDataset(Id, CategoryIndex);
  Result := CategoryFolder(Id, CategoryIndex, Part);
  if ExpectedName <> '' then
  begin
    // Only a name the server makes reaches the path.
    if IsCategoryFolderLinked(Id, CategoryIndex, Part) or
      (PictureNumberOf(ExpectedName) = 0) then RefuseChangedPictures(Id);
    Result := Result + ExpectedName;
  end
  else
  begin
    if (Position < 0) or
      (Position >= Dataset.Categories[CategoryIndex].PictureCounts[Part]) then
      Refuse(404, 'picture_not_found', csPictureNotFoundText);
    Names := StoredPictureNames(Dataset, CategoryIndex, Part);
    if Names = nil then RefuseChangedPictures(Id);
    Result := Result + Names[Position];
    Names.Free;
  end;
  if not IsRegularFile(Result) then RefuseChangedPictures(Id);
end;

procedure TWebUIDatasetStore.ChangedPicturePaths(const Id: string;
  const Change: TWebUIPictureChange; out Source, Target: string);
begin
  if Change.FromCategory = csWebUIFromAddedPicture then
    Source := FDatasetsDir + Id + PathDelim + csWebUIAddedPictureFile
  else Source := CategoryFolder(Id, Change.FromCategory, Change.Part) +
    Change.FileName;
  if Change.ToCategory < 0 then
    Target := FDatasetsDir + Id + PathDelim + csWebUIRemovedPictureFile
  else Target := CategoryFolder(Id, Change.ToCategory, Change.Part) +
    Change.NewFileName;
end;

type
  // Where the picture of a change is; pplUnclear also when the disk cannot tell.
  TPicturePlace = (pplSource, pplTarget, pplUnclear);

function PicturePlace(const Source, Target: string): TPicturePlace;
begin
  if IsRegularFile(Source) and IsFileMissing(Target) then Result := pplSource
  else if IsRegularFile(Target) and IsFileMissing(Source) then Result := pplTarget
  else Result := pplUnclear;
end;

// Dataset once Change is done. PictureBytes: the size of the picture. A removal
// from mixed pictures leaves the resolution unknown: only a scan can tell it.
function DatasetAfterChange(const Dataset: TWebUIDataset;
  const Change: TWebUIPictureChange; PictureBytes: int64): TWebUIDataset;
begin
  Result := Dataset;
  Result.Categories := Copy(Dataset.Categories);
  Inc(Result.Revision);
  if Change.FromCategory = csWebUIFromAddedPicture then
  begin
    Inc(Result.StoredBytes, PictureBytes);
    Result.Resolution.Add(Change.Width, Change.Height);
  end
  else Dec(Result.Categories[Change.FromCategory].PictureCounts[Change.Part]);
  if Change.ToCategory >= 0 then
  begin
    Inc(Result.Categories[Change.ToCategory].PictureCounts[Change.Part]);
    Result.Categories[Change.ToCategory].LastPictureNumber :=
      Max(Result.Categories[Change.ToCategory].LastPictureNumber,
      PictureNumberOf(Change.NewFileName));
    exit;
  end;
  Dec(Result.StoredBytes, PictureBytes);
  if not Result.Resolution.IsUniform() then
    Result.Resolution := Default(TWebUIDatasetResolution)
  else if Result.Resolution.Landscape > 0 then Dec(Result.Resolution.Landscape)
  else if Result.Resolution.Portrait > 0 then Dec(Result.Resolution.Portrait)
  else Dec(Result.Resolution.Square);
end;

procedure TWebUIDatasetStore.SettlePendingChange(var Dataset: TWebUIDataset;
  Change: TWebUIPictureChange);
var
  Source, Target: string;
begin
  if Change.FromCategory = -1 then exit;
  ChangedPicturePaths(Dataset.Id, Change, Source, Target);
  case PicturePlace(Source, Target) of
    pplUnclear: exit;
    pplTarget:
      begin
        if Change.FromCategory = csWebUIFromAddedPicture then
        try
          ReadDatasetPictureSize(Target, Change.Width, Change.Height);
        except
          on E: EWebUIDatasetRefused do exit;
        end;
        Dataset := DatasetAfterChange(Dataset, Change, StoredFileBytes(Target));
      end;
  end;
  Dataset.HasUnclearChange := false;
  Dataset.IsRecordStale := true;
end;

procedure TWebUIDatasetStore.ApplyPictureChange(var Dataset: TWebUIDataset;
  var Change: TWebUIPictureChange; Picture: TNNetVolume);
var
  Source, Target, RemovedFile: string;
  Changed: TWebUIDataset;
  IsNewPicture, IsWritten: boolean;

  // Checks both parts of the category, whose files share one numbering.
  procedure ReadLastNumber(CategoryIndex: integer);
  var
    Part: TWebUIDatasetPart;
    Names: TStringList;
  begin
    for Part := Low(Part) to High(Part) do
    begin
      Names := StoredPictureNames(Dataset, CategoryIndex, Part);
      if Names = nil then Refuse(409, 'dataset_changed', csDatasetChangedText);
      Dataset.Categories[CategoryIndex].LastPictureNumber :=
        Max(Dataset.Categories[CategoryIndex].LastPictureNumber,
        PictureNumberOf(Names[Names.Count - 1]));
      Names.Free;
    end;
  end;

  procedure SaveSettledRecord();
  begin
    WriteRecord(Dataset);
    Dataset.IsRecordStale := false;
  end;

  procedure FailPictureChange();
  begin
    if IsNewPicture then
      raise EWebUIDatasetSaveError.Create('The picture could not be saved in ' +
        FDatasetsDir + Dataset.Id + '. Free some disk space or check the' +
        ' folder''s rights, then send it again.');
    raise EWebUIDatasetSaveError.Create('The picture ' + Change.FileName +
      ' could not be moved or removed in ' + FDatasetsDir + Dataset.Id +
      '. Check the folder''s rights, then try again.');
  end;

begin
  IsNewPicture := Change.FromCategory = csWebUIFromAddedPicture;
  if Dataset.HasUnclearChange then
    Refuse(409, 'dataset_changed', 'An earlier change of a picture in this' +
      ' dataset stopped half way, and its files do not show how it ended. Check' +
      ' the folder ' + FDatasetsDir + Dataset.Id + ', then restart the server.');
  if not IsNewPicture then ReadLastNumber(Change.FromCategory);
  if Change.ToCategory >= 0 then
  begin
    ReadLastNumber(Change.ToCategory);
    Change.NewFileName := PictureFileName(
      Dataset.Categories[Change.ToCategory].LastPictureNumber + 1);
  end;
  ChangedPicturePaths(Dataset.Id, Change, Source, Target);
  if not IsNewPicture and not IsRegularFile(Source) then
    Refuse(409, 'dataset_changed', 'This picture was already moved or removed.' +
      ' Reload the pictures, then try again.');
  if not IsNewPicture and
    (Dataset.Categories[Change.FromCategory].PictureCounts[Change.Part] < 2) then
    Refuse(409, 'last_picture', Format('This is the only %s picture of class' +
      ' "%s". Each class needs at least one, so it stays there.',
      [csWebUIDatasetPartFolders[Change.Part],
      Dataset.Categories[Change.FromCategory].Name]));
  if (Change.ToCategory >= 0) and (Dataset.Categories[
    Change.ToCategory].LastPictureNumber >= csWebUIMaxPictureNumber) then
    Refuse(409, 'dataset_full', Format('Class "%s" has used all its picture' +
      ' numbers, so it takes no more pictures.',
      [Dataset.Categories[Change.ToCategory].Name]));
  if IsNewPicture then
  begin
    // A pending change on disk may still need the file at Source.
    if Dataset.IsRecordStale then SaveSettledRecord();
    if Dataset.Resolution.IsUniform() then
      FitDatasetPicture(Picture, Dataset.Resolution.MinWidth,
        Dataset.Resolution.MinHeight);
    DeleteFile(Source);
    try
      IsWritten := SaveImageFromVolumeIntoPNGFile(Picture, Source,
        {pByteSamples=}true);
    except
      IsWritten := false;
    end;
    if not IsWritten then FailPictureChange();
    Change.Width := Picture.SizeX;
    Change.Height := Picture.SizeY;
  end;
  Changed := DatasetAfterChange(Dataset, Change, StoredFileBytes(Source));
  // Reads the other pictures first, so an unreadable one stops the change here.
  if not Changed.Resolution.IsKnown() and (Change.ToCategory < 0) then
    Changed.Resolution := CheckStoredPictures(Dataset, nil, nil, nil, Source);
  // An earlier change is settled on disk before its record or file is replaced.
  if Dataset.IsRecordStale then SaveSettledRecord();
  RemovedFile := FDatasetsDir + Dataset.Id + PathDelim + csWebUIRemovedPictureFile;
  DeleteFile(RemovedFile);
  // On Unix RenameFile would replace a file at Target.
  if PicturePlace(Source, Target) <> pplSource then FailPictureChange();
  Dataset.IsRecordStale := true;
  WriteRecord(Dataset, @Change);
  RenameFile(Source, Target);
  case PicturePlace(Source, Target) of
    pplSource:
      begin
        try
          SaveSettledRecord();
        except
          // The next change or the next start drops the pending change.
          on E: EWebUIDatasetSaveError do ;
        end;
        FailPictureChange();
      end;
    pplUnclear:
      begin
        Dataset.HasUnclearChange := true;
        FailPictureChange();
      end;
  end;
  Changed.IsRecordStale := true;
  Dataset := Changed;
  try
    SaveSettledRecord();
    DeleteFile(RemovedFile);
  except
    // The change is done. The pending change on disk completes it at the next start.
    on E: Exception do ;
  end;
end;

procedure TWebUIDatasetStore.RunPictureChange(var Dataset: TWebUIDataset;
  var Change: TWebUIPictureChange; Picture: TNNetVolume);
var
  Index: integer;
begin
  try
    ApplyPictureChange(Dataset, Change, Picture);
  finally
    // A pending change on disk still needs the file.
    if not Dataset.IsRecordStale and not Dataset.HasUnclearChange then
      DeleteFile(FDatasetsDir + Dataset.Id + PathDelim + csWebUIAddedPictureFile);
    FLock.Enter;
    try
      // Delete refuses while IsChanging, so the list still holds the dataset.
      Index := IndexOf(Dataset.Id);
      Dataset.IsChanging := false;
      Dataset.LastRequestMs := WebUIUnixMs();
      FDatasets[Index] := Dataset;
      Dataset := CopyAt(Index);
    finally
      FLock.Leave;
    end;
  end;
end;

function TWebUIDatasetStore.ChangeableIndex(const Id, Purpose: string): integer;
begin
  Result := IndexOrRefuse(Id);
  RefuseUnlessReady(FDatasets[Result], 'changed');
  if FDatasets[Result].SourceKind = csWebUIDatasetSourceServer then
    Refuse(409, 'dataset_pictures_external', 'The pictures of this dataset' +
      ' stay in their own folder on the server. This program does not change' +
      ' that folder.');
  if FDatasets[Result].ReservationCount > 0 then
    Refuse(409, 'dataset_in_use', 'A running or queued job uses this' +
      ' dataset. Wait for the job to finish or cancel it, then ' + Purpose + '.');
  if FDatasets[Result].IsChanging then
    Refuse(409, 'dataset_busy', csDatasetChangingText);
end;

function TWebUIDatasetStore.ChangePicture(const Id: string;
  CategoryIndex: integer; Part: TWebUIDatasetPart; const FileName: string;
  ToCategory: integer; out NewFileName: string): TWebUIDataset;
var
  Index: integer;
  Change: TWebUIPictureChange;
begin
  if PictureNumberOf(FileName) = 0 then
    Refuse(400, 'file_invalid', '"file" must be the name of a picture in the' +
      ' list, such as 000012.png. Reload the page, then try again.');
  FLock.Enter;
  try
    Index := ChangeableIndex(Id, 'change the picture');
    if not InRange(CategoryIndex, 0, High(FDatasets[Index].Categories)) or
      not InRange(ToCategory, -1, High(FDatasets[Index].Categories)) or
      (ToCategory = CategoryIndex) then
      Refuse(400, 'category_unknown', 'Choose another class of this dataset' +
        ' for the picture. Reload the page if the class is not in the list.');
    FDatasets[Index].IsChanging := true;
    Result := CopyAt(Index);
  finally
    FLock.Leave;
  end;
  Change := Default(TWebUIPictureChange);
  Change.FromCategory := CategoryIndex;
  Change.ToCategory := ToCategory;
  Change.Part := Part;
  Change.FileName := FileName;
  RunPictureChange(Result, Change);
  NewFileName := Change.NewFileName;
end;

function TWebUIDatasetStore.IndexForAdding(const Id: string;
  CategoryIndex: integer; Width, Height: integer): integer;
begin
  Result := ChangeableIndex(Id, 'add the picture');
  // DatasetAfterChange can count a new picture only into known sizes.
  if not FDatasets[Result].Resolution.IsKnown() then
    Refuse(409, 'dataset_changed', csDatasetChangedText);
  if FDatasets[Result].Resolution.IsUniform() then
  begin
    Width := FDatasets[Result].Resolution.MinWidth;
    Height := FDatasets[Result].Resolution.MinHeight;
  end;
  RefuseUnlessRoom(Result, CategoryIndex, MaxPictureFileBytes(Width, Height));
end;

procedure TWebUIDatasetStore.CheckAddToReady(const Id: string;
  CategoryIndex: integer);
begin
  FLock.Enter;
  try
    IndexForAdding(Id, CategoryIndex, 1, 1);
  finally
    FLock.Leave;
  end;
end;

function TWebUIDatasetStore.AddToReady(const Id: string; CategoryIndex: integer;
  PartChoice: TWebUIAddedPart; Picture: TNNetVolume; out Part: TWebUIDatasetPart;
  out FileName: string; out WasFitted: boolean): TWebUIDataset;
var
  Index, HeldOutCount, TotalCount: integer;
  Change: TWebUIPictureChange;
begin
  FLock.Enter;
  try
    Index := IndexForAdding(Id, CategoryIndex, Picture.SizeX, Picture.SizeY);
    FDatasets[Index].IsChanging := true;
    Result := CopyAt(Index);
  finally
    FLock.Leave;
  end;
  HeldOutCount := Result.Categories[CategoryIndex].PictureCounts[wdpHeldOut];
  TotalCount := HeldOutCount +
    Result.Categories[CategoryIndex].PictureCounts[wdpTraining];
  if (PartChoice = wapHeldOut) or ((PartChoice = wapAuto) and
    (HeldOutCount < DatasetHeldOutCount(TotalCount + 1))) then Part := wdpHeldOut
  else Part := wdpTraining;
  Change := Default(TWebUIPictureChange);
  Change.FromCategory := csWebUIFromAddedPicture;
  Change.ToCategory := CategoryIndex;
  Change.Part := Part;
  WasFitted := Result.Resolution.IsUniform() and
    ((Picture.SizeX <> Result.Resolution.MinWidth) or
    (Picture.SizeY <> Result.Resolution.MinHeight));
  RunPictureChange(Result, Change, Picture);
  FileName := Change.NewFileName;
end;

procedure TWebUIDatasetStore.SplitPictures(var Dataset: TWebUIDataset;
  Seed: int64);
var
  Counts: array of array[TWebUIDatasetPart] of integer;
  KeptPositions: array of integer;
  KeptCategories: array of TWebUIDatasetCategory;
  Files: TStringList;
  Order: TIntegerDynArray;
  CategoryPos, MoveCount, MovePos, KeptPos, TrainingCount: integer;
  Part: TWebUIDatasetPart;
  FolderBytes, TotalBytes: int64;
  SourceFolder, TargetFolder, KeptText, Reason: string;

  function CountPictures(const Folder: string; out Bytes: int64): integer;
  begin
    Files := NamesIn(Folder, true, Bytes);
    Result := Files.Count;
    FreeAndNil(Files);
  end;

begin
  SetLength(Counts, Length(Dataset.Categories));
  KeptPositions := nil;
  TotalBytes := 0;
  Dataset.LeftOut := nil;
  // Counting changes nothing: a refusal here leaves the dataset as it was.
  for CategoryPos := 0 to High(Dataset.Categories) do
  begin
    for Part := Low(Part) to High(Part) do
    begin
      Counts[CategoryPos][Part] := CountPictures(PartFolder(Dataset.Id, Part) +
        CategoryFolderName(CategoryPos) + PathDelim, FolderBytes);
      if Counts[CategoryPos][Part] <> Dataset.Categories[CategoryPos].PictureCounts[Part] then
        FailDatasetSplit(PartFolder(Dataset.Id, Part));
      Inc(TotalBytes, FolderBytes);
    end;
    TrainingCount := Counts[CategoryPos][wdpTraining];
    if TrainingCount + Counts[CategoryPos][wdpHeldOut] < 2 then
      Reason := csWebUILeftOutTooFew
    else if TrainingCount = 0 then Reason := csWebUILeftOutNoTraining
    else Reason := '';
    if Reason = '' then
      Insert(CategoryPos, KeptPositions, Length(KeptPositions))
    else
    begin
      SetLength(Dataset.LeftOut, Length(Dataset.LeftOut) + 1);
      Dataset.LeftOut[High(Dataset.LeftOut)].Name :=
        Dataset.Categories[CategoryPos].Name;
      Dataset.LeftOut[High(Dataset.LeftOut)].Reason := Reason;
      Dataset.LeftOut[High(Dataset.LeftOut)].PictureCount :=
        TrainingCount + Counts[CategoryPos][wdpHeldOut];
    end;
  end;
  if Length(KeptPositions) < csWebUIMinDatasetCategories then
  begin
    if Length(KeptPositions) = 1 then KeptText := 'Only 1 class has'
    else KeptText := 'No class has';
    Refuse(400, 'too_few_categories', Format('%s 2 or more pictures; a' +
      ' classifier needs at least %d such classes. Add pictures, then finish' +
      ' the dataset again.', [KeptText, csWebUIMinDatasetCategories]));
  end;
  // From here every failure raises EWebUIDatasetSaveError: Finish marks the
  // dataset broken, so a half-changed layout is never read as ready.
  // A kept category without held-out pictures (it has 2 or more) moves about
  // one in csWebUIHeldOutShare, at least 1, and keeps at least 1 for training.
  for KeptPos := 0 to High(KeptPositions) do
  begin
    CategoryPos := KeptPositions[KeptPos];
    if Counts[CategoryPos][wdpHeldOut] > 0 then continue;
    TrainingCount := Counts[CategoryPos][wdpTraining];
    MoveCount := DatasetHeldOutCount(TrainingCount);
    SourceFolder := PartFolder(Dataset.Id, wdpTraining) +
      CategoryFolderName(CategoryPos) + PathDelim;
    TargetFolder := PartFolder(Dataset.Id, wdpHeldOut) +
      CategoryFolderName(CategoryPos) + PathDelim;
    if not ForceDirectories(TargetFolder) then FailDatasetSplit(TargetFolder);
    Files := NamesIn(SourceFolder, true, FolderBytes);
    try
      Order := ShuffledPositions(Files.Count, Seed xor CategoryPos);
      for MovePos := 0 to MoveCount - 1 do
        if not RenameFile(SourceFolder + Files[Order[MovePos]],
          TargetFolder + Files[Order[MovePos]]) then
          FailDatasetSplit(SourceFolder);
    finally
      FreeAndNil(Files);
    end;
    Dec(Counts[CategoryPos][wdpTraining], MoveCount);
    Inc(Counts[CategoryPos][wdpHeldOut], MoveCount);
  end;
  // Left-out categories go; the kept ones take the positions 000, 001, ...
  KeptPos := 0;
  KeptCategories := nil;
  Dataset.Resolution := Default(TWebUIDatasetResolution);
  for CategoryPos := 0 to High(Dataset.Categories) do
    if (KeptPos <= High(KeptPositions)) and
      (KeptPositions[KeptPos] = CategoryPos) then
    begin
      for Part := Low(Part) to High(Part) do
      begin
        SourceFolder := PartFolder(Dataset.Id, Part) +
          CategoryFolderName(CategoryPos);
        TargetFolder := PartFolder(Dataset.Id, Part) +
          CategoryFolderName(KeptPos);
        if not DirectoryExists(SourceFolder) then
        begin
          if not ForceDirectories(TargetFolder) then FailDatasetSplit(TargetFolder);
        end
        else if (SourceFolder <> TargetFolder) and
          not RenameFile(SourceFolder, TargetFolder) then FailDatasetSplit(SourceFolder);
      end;
      Insert(Dataset.Categories[CategoryPos], KeptCategories,
        Length(KeptCategories));
      KeptCategories[High(KeptCategories)].PictureCounts := Counts[CategoryPos];
      Dataset.Resolution.Include(Dataset.Categories[CategoryPos].Resolution);
      Inc(KeptPos);
    end
    else
      for Part := Low(Part) to High(Part) do
      begin
        SourceFolder := PartFolder(Dataset.Id, Part) +
          CategoryFolderName(CategoryPos);
        CountPictures(SourceFolder + PathDelim, FolderBytes);
        Dec(TotalBytes, FolderBytes);
        if not RemoveFolderTree(SourceFolder) then FailDatasetSplit(SourceFolder);
      end;
  Dataset.Categories := KeptCategories;
  Dataset.StoredBytes := TotalBytes;
  CheckStoredPictures(Dataset, nil, nil);
end;

function TWebUIDatasetStore.Finish(const Id: string; Seed: int64;
  Writer: TObject): TWebUIDataset;
var
  Index: integer;
  Arranged: TWebUIDataset;
  IsReady, IsRefused: boolean;
begin
  FLock.Enter;
  try
    Index := IndexOrRefuse(Id, Writer);
    if FDatasets[Index].State = wdsBroken then
      Refuse(409, 'dataset_broken', csDatasetBrokenText);
    if (FDatasets[Index].State <> wdsReceiving) or FDatasets[Index].IsFinishing then
      Refuse(409, 'dataset_not_receiving', 'This dataset is finished already.' +
        ' Reload the page to see it in the list.');
    if FDatasets[Index].WritingCount > 0 then
      Refuse(409, 'dataset_busy', 'A picture is being saved into this dataset.' +
        ' Wait until it has arrived, then finish the dataset again.');
    FDatasets[Index].IsFinishing := true;
    Arranged := CopyAt(Index);
  finally
    FLock.Leave;
  end;
  IsReady := false;
  IsRefused := false;
  try
    try
      SplitPictures(Arranged, Seed);
      Arranged.Writer := nil;
      Arranged.State := wdsReady;
      Arranged.SplitSeed := Seed;
      Arranged.FinishedMs := WebUIUnixMs();
      Arranged.IsFinishing := false;
      // The ready record is written only after CheckStoredPictures passed.
      WriteRecord(Arranged);
      IsReady := true;
    except
      on E: EWebUIDatasetRefused do
      begin
        IsRefused := true;
        raise;
      end;
    end;
  finally
    FLock.Enter;
    try
      // Delete refuses while IsFinishing, so Index still holds Id.
      Index := IndexOf(Id);
      FDatasets[Index].IsFinishing := false;
      if IsReady then FDatasets[Index] := Arranged
      else if not IsRefused then
      begin
        // The folders may no longer match the categories: only Delete is
        // offered. A restart deletes it too (its record is never ready).
        FDatasets[Index].State := wdsBroken;
        FDatasets[Index].Resolution := Default(TWebUIDatasetResolution);
        try
          WriteRecord(FDatasets[Index]);
        except
          on E: EWebUIDatasetSaveError do ;
        end;
      end;
      FDatasets[Index].LastRequestMs := WebUIUnixMs();
      Result := CopyAt(Index);
    finally
      FLock.Leave;
    end;
  end;
end;

function TWebUIDatasetStore.Find(const Id: string;
  out Dataset: TWebUIDataset): boolean;
var
  Index: integer;
begin
  Dataset := Default(TWebUIDataset);
  FLock.Enter;
  try
    Index := IndexOf(Id);
    Result := (Index >= 0) and (FDatasets[Index].Writer = nil);
    if Result then Dataset := CopyAt(Index);
  finally
    FLock.Leave;
  end;
end;

function TWebUIDatasetStore.ReadyDatasets(): TWebUIDatasetArray;
var
  Index: integer;
begin
  Result := nil;
  FLock.Enter;
  try
    for Index := High(FDatasets) downto 0 do
      if FDatasets[Index].State = wdsReady then
      begin
        SetLength(Result, Length(Result) + 1);
        Result[High(Result)] := CopyAt(Index);
      end;
  finally
    FLock.Leave;
  end;
end;

function TWebUIDatasetStore.Delete(const Id: string;
  IsOnlyReceiving: boolean; Writer: TObject): boolean;
var
  Index: integer;
begin
  FLock.Enter;
  try
    Index := IndexOf(Id);
    Result := (Index >= 0) and (FDatasets[Index].Writer = Writer) and
      not (IsOnlyReceiving and (FDatasets[Index].State <> wdsReceiving));
    if not Result then exit;
    if FDatasets[Index].ReservationCount > 0 then
      Refuse(409, 'dataset_in_use', 'A running or queued job uses this' +
        ' dataset. Wait for the job to finish or cancel it, then delete the dataset.');
    if FDatasets[Index].IsChanging then
      Refuse(409, 'dataset_busy', csDatasetChangingText);
    if (FDatasets[Index].WritingCount > 0) or FDatasets[Index].IsFinishing then
      Refuse(409, 'dataset_busy', 'Pictures are being saved into this dataset.' +
        ' Wait a moment, then delete it again.');
    System.Delete(FDatasets, Index, 1);
  finally
    FLock.Leave;
  end;
  // The record goes first: a folder without one is deleted at start-up. A new
  // id is never this one while its folder exists (CreateDataset).
  DeleteFile(FDatasetsDir + Id + PathDelim + csWebUIDatasetRecordFile);
  RemoveFolderTree(FDatasetsDir + Id);
end;

function TWebUIDatasetStore.Reserve(const Id: string): boolean;
var
  Index: integer;
begin
  FLock.Enter;
  try
    Index := IndexOf(Id);
    Result := (Index >= 0) and (FDatasets[Index].State = wdsReady) and
      not FDatasets[Index].IsChanging;
    if Result then Inc(FDatasets[Index].ReservationCount);
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIDatasetStore.Unreserve(const Id: string);
var
  Index: integer;
begin
  FLock.Enter;
  try
    Index := IndexOf(Id);
    if (Index >= 0) and (FDatasets[Index].ReservationCount > 0) then
      Dec(FDatasets[Index].ReservationCount);
  finally
    FLock.Leave;
  end;
end;

function TWebUIDatasetStore.ListJSON(): TJSONArray;
var
  Index: integer;
begin
  RefuseIfFolderLinked();
  RemoveIdle();
  Result := TJSONArray.Create;
  FLock.Enter;
  try
    for Index := High(FDatasets) downto 0 do
      if FDatasets[Index].Writer = nil then
        Result.Add(DatasetJSON(FDatasets[Index], false));
  finally
    FLock.Leave;
  end;
end;

function TWebUIDatasetStore.Count(): integer;
begin
  FLock.Enter;
  try
    Result := Length(FDatasets);
  finally
    FLock.Leave;
  end;
end;

{ TWebUIDatasetsFeature }

constructor TWebUIDatasetsFeature.Create(AStore: TWebUIDatasetStore;
  ACatalogue: TWebUICheckpointCatalogue);
begin
  inherited Create;
  FStore := AStore;
  FCatalogue := ACatalogue;
  FPictureSlots := TWebUIBodySlots.Create(1);
  FBodyTimeMs := csWebUIUploadBodyTimeMs;
end;

destructor TWebUIDatasetsFeature.Destroy;
begin
  FPictureSlots.Free;
  inherited Destroy;
end;

procedure TWebUIDatasetsFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', csWebUIDatasetsPath, @HandleList);
  Handler.AddRoute('POST', csWebUIDatasetsPath, @HandleCreate);
  Handler.AddRoute('GET', csWebUIDatasetsPath + '/', @HandleGet);
  Handler.AddRoute('POST', csWebUIDatasetsPath + '/', @HandleAction);
  Handler.AddRoute('DELETE', csWebUIDatasetsPath + '/', @HandleDelete);
  Handler.AddRoute('POST', csWebUIDatasetPicturesPath, @HandleAddPicture,
    UploadBodyRule(wukImage, FPictureSlots, FBodyTimeMs));
end;

procedure TWebUIDatasetsFeature.SendRefusal(AResponse: TFPHTTPConnectionResponse;
  E: EWebUIDatasetRefused);
begin
  SendError(AResponse, E.Status, E.Message, E.Code);
end;

function TWebUIDatasetsFeature.SplitDatasetPath(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string; out Id, Rest: string): boolean;
var
  SlashPos: integer;
begin
  SlashPos := Pos('/', PathRest);
  if SlashPos = 0 then SlashPos := Length(PathRest) + 1;
  Id := Copy(PathRest, 1, SlashPos - 1);
  Rest := Copy(PathRest, SlashPos + 1, MaxInt);
  Result := IsWebUITimeId(Id);
  if not Result then
    SendError(AResponse, 404, 'No such address: ' + ARequest.Method + ' ' +
      RequestPath(ARequest) + '. Name a dataset: ' + csWebUIDatasetsPath +
      '/<id>.');
end;

procedure TWebUIDatasetsFeature.HandleList(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Reply: TJSONObject;
  Datasets: TJSONArray;
begin
  try
    Datasets := FStore.ListJSON();
  except
    on E: EWebUIDatasetRefused do
    begin
      SendRefusal(AResponse, E);
      exit;
    end;
  end;
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs()]);
  Reply.Add('datasets', Datasets);
  Reply.Add('limits', DatasetLimitsJSON());
  SendJSON(AResponse, 200, Reply);
end;

procedure TWebUIDatasetsFeature.HandleCreate(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject: TJSONObject;
  CategoriesNode: TJSONData;
  FieldName: string;
  CategoryNames: array of string;
  ItemPos: integer;
  Dataset: TWebUIDataset;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    FieldName := FirstUnknownField(RequestObject, ['name', 'categories']);
    if FieldName <> '' then
    begin
      SendError(AResponse, 400, Format('"%s" is not a field of this request.' +
        ' Leave it out.', [FieldName]), 'unknown_field');
      exit;
    end;
    if not (RequestObject.Find('name') is TJSONString) then
    begin
      SendError(AResponse, 400, 'The request named no dataset. Type a name' +
        ' for the dataset, then try again.', 'dataset_name_invalid');
      exit;
    end;
    CategoriesNode := RequestObject.Find('categories');
    if not (CategoriesNode is TJSONArray) or
      (TJSONArray(CategoriesNode).Count > csWebUIMaxDatasetCategories) then
    begin
      // An array beyond the limit is refused before its items are read.
      if CategoriesNode is TJSONArray then
        SendError(AResponse, 400, Format('This dataset names %s classes; this' +
          ' program takes at most %s. Choose a folder with fewer subfolders.',
          [GroupedNumber(TJSONArray(CategoriesNode).Count),
          GroupedNumber(csWebUIMaxDatasetCategories)]), 'too_many_categories')
      else
        SendError(AResponse, 400, '"categories" must be a list of class' +
          ' names. Reload the page, then try again.', 'categories_invalid');
      exit;
    end;
    SetLength(CategoryNames, TJSONArray(CategoriesNode).Count);
    for ItemPos := 0 to High(CategoryNames) do
    begin
      if not (TJSONArray(CategoriesNode)[ItemPos] is TJSONString) then
      begin
        SendError(AResponse, 400, '"categories" must be a list of class' +
          ' names. Reload the page, then try again.', 'categories_invalid');
        exit;
      end;
      CategoryNames[ItemPos] := TJSONArray(CategoriesNode).Strings[ItemPos];
    end;
    try
      Dataset := FStore.CreateDataset(RequestObject.Get('name', ''),
        CategoryNames, csWebUIDatasetSourceFolder, '');
    except
      on E: EWebUIDatasetRefused do
      begin
        SendRefusal(AResponse, E);
        exit;
      end;
      on E: EWebUIDatasetSaveError do
      begin
        SendError(AResponse, 500, E.Message, 'dataset_not_saved');
        exit;
      end;
    end;
    SendJSONWithTime(AResponse, 200, 'dataset', DatasetJSON(Dataset, true));
  finally
    RequestObject.Free;
  end;
end;

// 404 for a path below /api/datasets/<id>/ that no route of Method serves.
procedure SendNoSuchDatasetAddress(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse);
begin
  SendError(AResponse, 404, 'No such address: ' + ARequest.Method + ' ' +
    RequestPath(ARequest) + '. The dataset routes are ' + csWebUIDatasetsPath +
    '/<id>, ' + csWebUIDatasetsPath + '/<id>/finish, ' + csWebUIDatasetsPath +
    '/<id>/transform, ' + csWebUIDatasetsPath + '/<id>/pictures/move, ' +
    csWebUIDatasetsPath + '/<id>/pictures/remove, ' + csWebUIDatasetsPath +
    '/<id>/pictures/<class number>/<training or held-out> and ' +
    csWebUIDatasetsPath +
    '/<id>/pictures/<class number>/<training or held-out>/<position>.');
end;

procedure TWebUIDatasetsFeature.SendPicture(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const Id, Rest: string);
var
  Segments: TStringArray;
  PartIndex: integer;

  procedure SendPictureNames();
  var
    FirstText, CountText, FileName: string;
    Revision, Total: integer;
    Reply: TJSONObject;
    Files: TJSONArray;
    FileNames: TStringArray;
  begin
    FirstText := ARequest.QueryFields.Values['from'];
    if FirstText = '' then FirstText := '0';
    CountText := ARequest.QueryFields.Values['count'];
    if CountText = '' then CountText := IntToStr(csWebUIMaxListedPictures);
    if not IsDecimalDigits(FirstText, 6) or not IsDecimalDigits(CountText, 3) or
      not InRange(StrToInt(CountText), 1, csWebUIMaxListedPictures) then
    begin
      SendError(AResponse, 400, Format('"from" must be a whole number from 0,' +
        ' and "count" one from 1 to %d. Reload the page, then try again.',
        [csWebUIMaxListedPictures]), 'range_invalid');
      exit;
    end;
    FileNames := FStore.ListPictureNames(Id, StrToInt(Segments[1]),
      TWebUIDatasetPart(PartIndex), StrToInt(FirstText), StrToInt(CountText),
      Revision, Total);
    Files := TJSONArray.Create;
    for FileName in FileNames do Files.Add(FileName);
    Reply := TJSONObject.Create(['now_ms', WebUIUnixMs(), 'revision', Revision,
      'total', Total]);
    Reply.Add('files', Files);
    SendJSON(AResponse, 200, Reply);
  end;

begin
  Segments := Rest.Split('/');
  PartIndex := -1;
  if InRange(Length(Segments), 3, 4) then
    PartIndex := AnsiIndexStr(Segments[2], csWebUIDatasetPartFolders);
  if (PartIndex < 0) or (Segments[0] <> 'pictures') or
    not IsDecimalDigits(Segments[1], 4) or ((Length(Segments) = 4) and
    not IsDecimalDigits(Segments[3], 6)) then
  begin
    SendNoSuchDatasetAddress(ARequest, AResponse);
    exit;
  end;
  try
    if Length(Segments) = 3 then SendPictureNames()
    else ServeResolvedFile(FStore.StoredPictureFile(Id, StrToInt(Segments[1]),
      TWebUIDatasetPart(PartIndex), StrToInt(Segments[3]),
      ARequest.QueryFields.Values['file']), ARequest, AResponse);
  except
    on E: EWebUIDatasetRefused do SendRefusal(AResponse, E);
    // Delete can remove the file between the check and the open.
    on E: EFOpenError do
      SendError(AResponse, 404, csPictureNotFoundText, 'picture_not_found');
  end;
end;

procedure TWebUIDatasetsFeature.HandlePictureChange(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const Id: string; IsMove: boolean);
var
  RequestObject, Reply: TJSONObject;
  Dataset: TWebUIDataset;
  FieldName, FileName, NewFileName: string;
  PartIndex, CategoryIndex, ToCategory: integer;

  // -2, which is no class and no removal, for anything but a whole number.
  function CategoryOf(const Name: string): integer;
  begin
    Result := -2;
    if (RequestObject.Find(Name) is TJSONIntegerNumber) and
      (RequestObject.Integers[Name] >= 0) then
      Result := RequestObject.Integers[Name];
  end;

begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    FieldName := FirstUnknownField(RequestObject, ['class', 'part', 'file', 'to']);
    if (FieldName = '') and not IsMove and (RequestObject.Find('to') <> nil) then
      FieldName := 'to';
    if FieldName <> '' then
    begin
      SendError(AResponse, 400, Format('"%s" is not a field of this request.' +
        ' Leave it out.', [FieldName]), 'unknown_field');
      exit;
    end;
    PartIndex := AnsiIndexStr(RequestObject.Get('part', ''),
      csWebUIDatasetPartFolders);
    if PartIndex < 0 then
    begin
      SendError(AResponse, 400, '"part" must be "training" or "held-out".' +
        ' Reload the page, then try again.', 'part_invalid');
      exit;
    end;
    CategoryIndex := CategoryOf('class');
    if IsMove then ToCategory := CategoryOf('to') else ToCategory := -1;
    FileName := RequestObject.Get('file', '');
  finally
    RequestObject.Free;
  end;
  try
    Dataset := FStore.ChangePicture(Id, CategoryIndex,
      TWebUIDatasetPart(PartIndex), FileName, ToCategory, NewFileName);
  except
    on E: EWebUIDatasetRefused do
    begin
      SendRefusal(AResponse, E);
      exit;
    end;
    on E: EWebUIDatasetSaveError do
    begin
      SendError(AResponse, 500, E.Message, 'dataset_not_saved');
      exit;
    end;
  end;
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs()]);
  Reply.Add('dataset', DatasetJSON(Dataset, true));
  if IsMove then
    Reply.Add('picture', TJSONObject.Create(['class', ToCategory,
      'part', csWebUIDatasetPartFolders[TWebUIDatasetPart(PartIndex)],
      'file', NewFileName]))
  else Reply.Add('picture', TJSONNull.Create);
  SendJSON(AResponse, 200, Reply);
end;

procedure TWebUIDatasetsFeature.HandleGet(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Id, Rest: string;
  Dataset: TWebUIDataset;
begin
  if not SplitDatasetPath(ARequest, AResponse, PathRest, Id, Rest) then exit;
  if Rest <> '' then
  begin
    SendPicture(ARequest, AResponse, Id, Rest);
    exit;
  end;
  FStore.Touch(Id);
  if not FStore.Find(Id, Dataset) then
    SendError(AResponse, 404, csDatasetNotFoundText, 'dataset_not_found')
  else SendJSONWithTime(AResponse, 200, 'dataset', DatasetJSON(Dataset, true));
end;

procedure TWebUIDatasetsFeature.HandleAction(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Id, Rest, FieldName: string;
  RequestObject: TJSONObject;
  Dataset: TWebUIDataset;
  Guid: TGUID;
  Seed: int64;
begin
  if not SplitDatasetPath(ARequest, AResponse, PathRest, Id, Rest) then exit;
  if Rest = 'transform' then
  begin
    HandleDatasetTransform(Handler, FStore, FCatalogue, Id, ARequest, AResponse);
    exit;
  end;
  if (Rest = 'pictures/move') or (Rest = 'pictures/remove') then
  begin
    HandlePictureChange(ARequest, AResponse, Id, Rest = 'pictures/move');
    exit;
  end;
  if Rest <> 'finish' then
  begin
    if Rest = '' then SendMethodNotAllowed(ARequest, AResponse, 'GET, DELETE')
    else SendNoSuchDatasetAddress(ARequest, AResponse);
    exit;
  end;
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    FieldName := FirstUnknownField(RequestObject, []);
    if FieldName <> '' then
    begin
      SendError(AResponse, 400, Format('"%s" is not a field of this request.' +
        ' Leave it out.', [FieldName]), 'unknown_field');
      exit;
    end;
  finally
    RequestObject.Free;
  end;
  // The split's seed, kept in the record: from the system's random source.
  CreateGUID(Guid);
  Seed := int64(Guid.D1 and $7FFFFFFF);
  try
    Dataset := FStore.Finish(Id, Seed);
  except
    on E: EWebUIDatasetRefused do
    begin
      SendRefusal(AResponse, E);
      exit;
    end;
    on E: EWebUIDatasetSaveError do
    begin
      SendError(AResponse, 500, E.Message, 'dataset_not_saved');
      exit;
    end;
  end;
  SendJSONWithTime(AResponse, 200, 'dataset', DatasetJSON(Dataset, true));
end;

procedure TWebUIDatasetsFeature.HandleDelete(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Id, Rest: string;
  IsDeleted: boolean;
begin
  if not SplitDatasetPath(ARequest, AResponse, PathRest, Id, Rest) then exit;
  if Rest <> '' then
  begin
    SendNoSuchDatasetAddress(ARequest, AResponse);
    exit;
  end;
  try
    IsDeleted := FStore.Delete(Id);
  except
    on E: EWebUIDatasetRefused do
    begin
      SendRefusal(AResponse, E);
      exit;
    end;
  end;
  SendJSON(AResponse, 200, TJSONObject.Create(['now_ms', WebUIUnixMs(),
    'id', Id, 'deleted', IsDeleted]));
end;

procedure TWebUIDatasetsFeature.HandleAddPicture(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  Id, CategoryText, MaxSideText, FileName: string;
  SentFormat: TWebUIImageFormat;
  CategoryIndex, MaxSide, CategoryPictures, PartChoice: integer;
  Body: TMemoryStream;
  Picture: TNNetVolume;
  IsAddingToReady, WasFitted: boolean;
  Part: TWebUIDatasetPart;
  Dataset: TWebUIDataset;
  Reply, PictureJSON: TJSONObject;

  // Before every reply: the page may send its next picture at once (else 429).
  procedure ReleaseBody();
  begin
    (ARequest as TWebUIConnectionRequest).ReleaseBody();
  end;

begin
  if not SplitDatasetPath(ARequest, AResponse, PathRest, Id, CategoryText) then
    exit;
  if not IsDecimalDigits(CategoryText, 4) then
  begin
    SendError(AResponse, 404, 'No such address: POST ' + RequestPath(ARequest) +
      '. Send a picture to ' + csWebUIDatasetPicturesPath +
      '<id>/<class number>.');
    exit;
  end;
  CategoryIndex := StrToInt(CategoryText);
  IsAddingToReady := ARequest.QueryFields.IndexOfName('add') >= 0;
  PartChoice := AnsiIndexStr(ARequest.QueryFields.Values['add'],
    csWebUIAddedPartNames);
  if IsAddingToReady and ((PartChoice < 0) or
    (ARequest.QueryFields.IndexOfName('max_side') >= 0)) then
  begin
    ReleaseBody();
    SendError(AResponse, 400, '"add" must be "auto", "training" or "held-out",' +
      ' without "max_side". Reload the page, then try again.', 'add_invalid');
    exit;
  end;
  MaxSide := 0;
  MaxSideText := ARequest.QueryFields.Values['max_side'];
  if MaxSideText <> '' then
  begin
    if not IsDecimalDigits(MaxSideText, 5) or
      (StrToInt(MaxSideText) < csWebUIMinDatasetPictureSide) or
      (StrToInt(MaxSideText) > csWebUIMaxDatasetPictureSide) then
    begin
      FStore.Touch(Id);
      ReleaseBody();
      SendError(AResponse, 400, Format('"max_side" must be a whole number from' +
        ' %d to %d. Reload the page, then send the pictures again.',
        [csWebUIMinDatasetPictureSide, csWebUIMaxDatasetPictureSide]),
        'max_side_invalid');
      exit;
    end;
    MaxSide := StrToInt(MaxSideText);
  end;
  Picture := TNNetVolume.Create;
  try
    try
      try
        // An unknown, finished or broken dataset is refused before the decode.
        if IsAddingToReady then FStore.CheckAddToReady(Id, CategoryIndex)
        else FStore.CheckReceiving(Id);
        Body := UploadRequestBody(ARequest, AResponse, wukImage);
        if Body = nil then exit;
        ReadDatasetPicture(Body, Picture, SentFormat);
        if MaxSide > 0 then ShrinkDatasetPicture(Picture, MaxSide);
        if IsAddingToReady then
        begin
          Dataset := FStore.AddToReady(Id, CategoryIndex,
            TWebUIAddedPart(PartChoice), Picture, Part, FileName, WasFitted);
          CategoryPictures := Dataset.Categories[CategoryIndex].PictureCounts[Part];
        end
        else CategoryPictures := FStore.AddPicture(Id, CategoryIndex, wdpTraining,
          Picture);
      finally
        ReleaseBody();
      end;
    except
      on E: EWebUIUploadRefused do
      begin
        SendError(AResponse, 400, E.Message, E.Code);
        exit;
      end;
      on E: EWebUIDatasetRefused do
      begin
        SendRefusal(AResponse, E);
        exit;
      end;
      on E: EWebUIDatasetSaveError do
      begin
        SendError(AResponse, 500, E.Message, 'picture_not_saved');
        exit;
      end;
    end;
    Reply := TJSONObject.Create(['now_ms', WebUIUnixMs()]);
    PictureJSON := TJSONObject.Create([
      'category', CategoryIndex,
      'width', Picture.SizeX,
      'height', Picture.SizeY,
      'format', csWebUIImageFormatNames[SentFormat],
      'category_pictures', CategoryPictures]);
    Reply.Add('picture', PictureJSON);
    if IsAddingToReady then
    begin
      PictureJSON.Add('part', csWebUIDatasetPartFolders[Part]);
      PictureJSON.Add('file', FileName);
      PictureJSON.Add('was_fitted', WasFitted);
      Reply.Add('dataset', DatasetJSON(Dataset, true));
    end;
    SendJSON(AResponse, 200, Reply);
  finally
    Picture.Free;
  end;
end;

end.
