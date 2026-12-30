unit uwebuiclassifierfiles;

(*
uwebuiclassifierfiles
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

// uwebuiclassifierfiles -- a trained classifier as one file, out and in:
//   GET  /api/classifiers/<model id>/file  a ZIP of classifier.nn,
//        categories.json and training.json, sent as an attachment
//   POST /api/classifiers {"upload": "<id>"}  checks the ZIP that POST
//        /api/uploads/classifier took and lists its classifier as a new model
// The ZIP is untrusted. Its three files are unpacked into bounded memory and
// checked in full before any of them is written: the network's structure must
// be, letter for letter, the one BuildClassifierNetwork builds from the layers
// it names (so within the limits of the Train screen), its data one number per
// weight of that network. The JSON files are written anew from their known
// fields, never copied. webui/docs/SECURITY.md, "Saved classifiers".

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}

interface

uses
  Classes, SysUtils, fpjson, fphttpserver, uwebuihttp, uwebuicheckpoints,
  uwebuiuploads;

const
  csWebUIClassifiersPath = '/api/classifiers';
  // GET csWebUIClassifiersPath/<model id> + this.
  csWebUIClassifierFileSuffix = '/file';
  // Unpacked, classifier.nn: csWebUIMaxNetworkWeights weights at up to 25
  // characters ("-1.23456789012345E-005;").
  csWebUIMaxNetworkTextBytes = 128 * 1024 * 1024;
  // Unpacked, each JSON file: 1,000 class names, or the epochs of the longest
  // chain of trainings.
  csWebUIMaxClassifierJSONBytes = 8 * 1024 * 1024;

type
  TWebUIClassifierFilesFeature = class(TWebUIFeature)
  private
    FCheckpoints: TWebUICheckpointFeature;
    FUploads: TWebUIUploadStore;
    FDataDir: string;
    // One file is packed or checked at a time: both hold it in memory.
    FSlot: TWebUIBodySlots;
    // False after it sent 429.
    function EnterSlotOr429(AResponse: TFPHTTPConnectionResponse): boolean;
    // Checks the ZIP FileName, then lists it; NameInFile is the model's name there.
    // Raises EWebUIUploadRefused, or another exception when it cannot be saved.
    function AddFromFile(const FileName: string;
      out NameInFile: string): TWebUICheckpointEntry;
    procedure HandleFile(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleAdd(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    // The feature and the store are not owned. ADataDir: <data>.
    constructor Create(ACheckpoints: TWebUICheckpointFeature;
      AUploads: TWebUIUploadStore; const ADataDir: string);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
  end;

implementation

uses
  Math, StrUtils, jsonscanner, jsonparser, zipper, crc, neuralchathttp, neuralnetwork, uwebuijobs,
  uwebuisettings, uwebuioutputs, uwebuidatasets, uwebuinetworks,
  uwebuiclassifiers;

type
  TClassifierFile = (tcfNetwork, tcfCategories, tcfRecord);

const
  csFileNames: array[TClassifierFile] of string = (csWebUIClassifierModelFile,
    csWebUIClassifierCategoriesFile, csWebUIClassifierRecordFile);
  csMaxBytes: array[TClassifierFile] of int64 = (csWebUIMaxNetworkTextBytes,
    csWebUIMaxClassifierJSONBytes, csWebUIMaxClassifierJSONBytes);

procedure RefuseDamaged();
begin
  RefuseUpload('classifier_file_damaged', 'This classifier file is damaged or' +
    ' incomplete. Copy it again, or save the classifier to a new file.');
end;

procedure RefuseContents();
begin
  RefuseUpload('classifier_file_contents', Format('This ZIP file is not a' +
    ' classifier saved by this program: such a file holds %s, once each, and' +
    ' nothing else. Choose another file.', [WebUIListText(csFileNames, false,
    ' and ')]));
end;

procedure RefuseTooLarge();
begin
  RefuseUpload('classifier_file_too_large', Format('The classifier in this' +
    ' file is larger than this program takes (at most %d layers and %s' +
    ' weights). Choose another file.', [csWebUIMaxNetworkLayers,
    GroupedNumber(csWebUIMaxNetworkWeights)]));
end;

procedure RefuseNetwork();
begin
  RefuseUpload('classifier_file_network', 'The network in this file is not one' +
    ' that this program trains as a classifier. Choose another file.');
end;

procedure RefuseRecord();
begin
  RefuseUpload('classifier_file_record', Format('The %s in this file is not' +
    ' the record of a training this program can use. Save the classifier to a' +
    ' new file.', [csWebUIClassifierRecordFile]));
end;

type
  // Takes at most MaxBytes, whatever size the ZIP declared.
  TBoundedStream = class(TMemoryStream)
  public
    MaxBytes: int64;
    Checksum: cardinal;
    IsFilled: boolean;
    function Write(const Buffer; Count: longint): longint; override;
    function Text(): string;
  end;

  // The three files of a ZIP, unpacked and checked against its directory.
  TClassifierZip = class(TObject)
  private
    procedure GiveStream(Sender: TObject; var AStream: TStream;
      AItem: TFullZipFileEntry);
    // Without this the unzipper would free the stream.
    procedure KeepStream(Sender: TObject; var AStream: TStream;
      AItem: TFullZipFileEntry);
  public
    Files: array[TClassifierFile] of TBoundedStream;
    constructor Create();
    destructor Destroy; override;
    procedure Unpack(const FileName: string);
  end;

function TBoundedStream.Write(const Buffer; Count: longint): longint;
begin
  if Position + Count > MaxBytes then RefuseTooLarge();
  Checksum := crc32(Checksum, @Buffer, Count);
  Result := inherited Write(Buffer, Count);
end;

function TBoundedStream.Text(): string;
begin
  SetString(Result, PChar(Memory), Size);
end;

function FindClassifierFile(const Name: string;
  out Found: TClassifierFile): boolean;
var
  NamePos: integer;
begin
  NamePos := IndexStr(Name, csFileNames);
  Result := NamePos >= 0;
  if Result then Found := TClassifierFile(NamePos);
end;

constructor TClassifierZip.Create();
var
  FileKind: TClassifierFile;
begin
  inherited Create;
  for FileKind := Low(FileKind) to High(FileKind) do
  begin
    Files[FileKind] := TBoundedStream.Create;
    Files[FileKind].MaxBytes := csMaxBytes[FileKind];
  end;
end;

destructor TClassifierZip.Destroy;
var
  FileKind: TClassifierFile;
begin
  for FileKind := Low(FileKind) to High(FileKind) do Files[FileKind].Free;
  inherited Destroy;
end;

procedure TClassifierZip.GiveStream(Sender: TObject; var AStream: TStream;
  AItem: TFullZipFileEntry);
var
  FileKind: TClassifierFile;
begin
  // The name is now the one in front of the data, not the directory's.
  if not FindClassifierFile(AItem.ArchiveFileName, FileKind) or
    Files[FileKind].IsFilled then RefuseDamaged();
  Files[FileKind].IsFilled := true;
  AStream := Files[FileKind];
end;

procedure TClassifierZip.KeepStream(Sender: TObject; var AStream: TStream;
  AItem: TFullZipFileEntry);
begin
  AStream := nil;
end;

// Refuses a ZIP whose last bytes are not the plain end record of a directory of
// three files: TUnZipper would first read a directory of any length.
procedure CheckZipEnd(const FileName: string);
const
  // The end record of a ZIP without a comment, and the Zip64 locator before it.
  csEndBytes = 22;
  csLocatorBytes = 20;
var
  Stream: TFileStream;
  Bytes: array[0..csLocatorBytes + csEndBytes - 1] of byte;

  function IsAt(BytePos: integer; const Expected: string): boolean;
  var
    CharPos: integer;
  begin
    Result := true;
    for CharPos := 1 to Length(Expected) do
      Result := Result and (Bytes[BytePos + CharPos - 1] = Ord(Expected[CharPos]));
  end;

begin
  Stream := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
  try
    if Stream.Size < SizeOf(Bytes) then RefuseDamaged();
    Stream.Seek(-SizeOf(Bytes), soFromEnd);
    Stream.ReadBuffer(Bytes, SizeOf(Bytes));
  finally
    Stream.Free;
  end;
  // A comment length other than 0 sends TUnZipper to an earlier end record.
  if not IsAt(csLocatorBytes, 'PK'#5#6) or IsAt(0, 'PK'#6#7) or
    not IsAt(csLocatorBytes + csEndBytes - 2, #0#0) then RefuseDamaged();
  // The number of files on this disk and in all.
  if not IsAt(csLocatorBytes + 8, Char(Length(csFileNames)) + #0 +
    Char(Length(csFileNames)) + #0) then RefuseContents();
end;

procedure TClassifierZip.Unpack(const FileName: string);
var
  Zip: TUnZipper;
  EntryPos: integer;
  Entry: TFullZipFileEntry;
  FileKind: TClassifierFile;
  Found: set of TClassifierFile;
  Checksums: array[TClassifierFile] of cardinal;
begin
  CheckZipEnd(FileName);
  Zip := TUnZipper.Create;
  try
    try
      Zip.FileName := FileName;
      Zip.OnCreateStream := @GiveStream;
      Zip.OnDoneStream := @KeepStream;
      Zip.Examine();
      Found := [];
      for EntryPos := 0 to Zip.Entries.Count - 1 do
      begin
        Entry := Zip.Entries.FullEntries[EntryPos];
        if not FindClassifierFile(Entry.ArchiveFileName, FileKind) or
          (FileKind in Found) or Entry.IsLink or Entry.IsDirectory then
          RefuseContents();
        Include(Found, FileKind);
        Checksums[FileKind] := Entry.CRC32;
        if (Entry.Size < 0) or (Entry.Size > csMaxBytes[FileKind]) then
          RefuseTooLarge();
      end;
      if Found <> [Low(TClassifierFile)..High(TClassifierFile)] then
        RefuseContents();
      Zip.UnZipAllFiles();
    except
      on E: EWebUIUploadRefused do raise;
      on E: EOutOfMemory do raise;
      // The unzipper's and the stream's own words name offsets and paths.
      on E: Exception do RefuseDamaged();
    end;
    // The unzipper checks only a compressed file's checksum.
    for FileKind := Low(FileKind) to High(FileKind) do
      if not Files[FileKind].IsFilled or (Files[FileKind].Size = 0) or
        (Files[FileKind].Checksum <> Checksums[FileKind]) then RefuseDamaged();
  finally
    Zip.Free;
  end;
end;

// True when the text from Cursor to TextEnd is TNNet's data text of NN: per
// weight one finite number, nothing more; LoadFromFile trusts its sizes.
function IsNetworkData(Cursor, TextEnd: PChar; NN: TNNet): boolean;
const
  csMaxNumberLength = 40;
  csMaxSingle = 3.4e38;
var
  LayerPos, NeuronPos, WeightPos: integer;
  Layer: TNNetLayer;
  Sizes: string;

  function Skip(const Expected: string): boolean;
  begin
    Result := (TextEnd - Cursor >= Length(Expected)) and
      (CompareByte(Cursor^, Expected[1], Length(Expected)) = 0);
    if Result then Inc(Cursor, Length(Expected));
  end;

  function SkipNumber(): boolean;
  var
    Start: PChar;
    Number: string;
    Value: double;
    ErrorPos: integer;
  begin
    Start := Cursor;
    while (Cursor < TextEnd) and (Cursor - Start <= csMaxNumberLength) and
      (Cursor^ in ['0'..'9', '+', '-', '.', 'E', 'e']) do Inc(Cursor);
    if (Cursor = Start) or (Cursor - Start > csMaxNumberLength) then
      Exit(false);
    SetString(Number, Start, Cursor - Start);
    Val(Number, Value, ErrorPos);
    Result := (ErrorPos = 0) and (Value >= -csMaxSingle) and
      (Value <= csMaxSingle);
  end;

begin
  for LayerPos := 0 to NN.Layers.Count - 1 do
  begin
    if (LayerPos > 0) and not Skip('!') then Exit(false);
    Layer := NN.Layers[LayerPos];
    for NeuronPos := 0 to Layer.Neurons.Count - 1 do
    begin
      if (NeuronPos > 0) and not Skip('[') then Exit(false);
      with Layer.Neurons[NeuronPos].Weights do
        Sizes := Format(']1;%d;%d;%d', [SizeX, SizeY, Depth]);
      if not SkipNumber() or not Skip(Sizes) then Exit(false);
      for WeightPos := 1 to Layer.Neurons[NeuronPos].Weights.Size do
        if not Skip(';') or not SkipNumber() then Exit(false);
    end;
  end;
  Result := Cursor = TextEnd;
end;

// Refuses a classifier.nn text that is not a network of BuildClassifierNetwork
// with CategoryCount outputs; else its layers and input size.
procedure CheckNetworkText(Text: TMemoryStream; CategoryCount: integer;
  out Specs: TWebUILayerSpecArray; out InputWidth, InputHeight: integer);
var
  Start, TextEnd, StructureEnd, DataStart: PChar;
  Structure: string;
  OutputCount: integer;
  NN: TNNet;
  Error: TWebUINetworkError;
begin
  // Two lines: the structure, then the data (TNNet.SaveToFile).
  Start := PChar(Text.Memory);
  TextEnd := Start + Text.Size;
  if (TextEnd - 1)^ <> #10 then RefuseDamaged();
  Dec(TextEnd);
  if (TextEnd > Start) and ((TextEnd - 1)^ = #13) then Dec(TextEnd);
  StructureEnd := Start;
  while (StructureEnd < TextEnd) and not (StructureEnd^ in [#10, #13]) do
    Inc(StructureEnd);
  if StructureEnd = TextEnd then RefuseDamaged();
  DataStart := StructureEnd + 1;
  if (StructureEnd^ = #13) and (DataStart^ = #10) then Inc(DataStart);
  SetString(Structure, Start, StructureEnd - Start);
  if not ReadSavedNetworkLayers(Structure, Specs, InputWidth, InputHeight,
    OutputCount) then RefuseNetwork();
  if OutputCount <> CategoryCount then
    RefuseUpload('classifier_file_classes', Format('This file names %d classes,' +
      ' but its network tells %d apart. Save the classifier to a new file.',
      [CategoryCount, OutputCount]));
  NN := TNNet.Create();
  try
    // Checks every size before it allocates a layer.
    if not BuildClassifierNetwork(NN, Specs, CategoryCount, InputWidth,
      InputHeight, nil, Error) then
    begin
      if IsStringInList(Error.Code, ['too_many_weights', 'layer_too_large',
        'network_too_large', 'input_size_invalid', 'build_failed']) then
        RefuseTooLarge();
      RefuseNetwork();
    end;
    if NN.SaveStructureToString() <> Structure then RefuseNetwork();
    if not IsNetworkData(DataStart, TextEnd, NN) then RefuseDamaged();
  finally
    NN.Free;
  end;
end;

type
  // Raises at an object of too many fields: fpjson's search for a repeated name
  // takes quadratic time when the names are made to share one hash.
  TFewFieldsParser = class(TJSONParser)
  private
    FObjectDepth: integer;
    // Per open object, by its nesting.
    FFieldCounts: array of integer;
  protected
    procedure StartObject; override;
    procedure EndObject; override;
    procedure KeyValue(const AKey: TJSONStringType); override;
  end;

procedure TFewFieldsParser.StartObject;
begin
  inherited StartObject;
  Inc(FObjectDepth);
  if FObjectDepth > Length(FFieldCounts) then
    SetLength(FFieldCounts, FObjectDepth);
  FFieldCounts[FObjectDepth - 1] := 0;
end;

procedure TFewFieldsParser.EndObject;
begin
  Dec(FObjectDepth);
  inherited EndObject;
end;

procedure TFewFieldsParser.KeyValue(const AKey: TJSONStringType);
const
  // A training record has fewer than 20 fields.
  csMaxFields = 100;
begin
  inherited KeyValue(AKey);
  Inc(FFieldCounts[FObjectDepth - 1]);
  if FFieldCounts[FObjectDepth - 1] > csMaxFields then
    raise EJSONParser.Create('An object has too many fields.');
end;

// The value of the JSON text in Text; never nil.
function ParseUntrustedJSON(Text: TBoundedStream): TJSONData;
var
  Source: string;
  Parser: TFewFieldsParser;
begin
  Source := Text.Text();
  // fpjson parses without a depth limit.
  if not IsJSONNestingWithin(Source) then RefuseDamaged();
  Result := nil;
  try
    Parser := TFewFieldsParser.Create(Source, [joUTF8]);
    try
      Result := Parser.Parse();
    finally
      Parser.Free;
    end;
  except
    on E: EOutOfMemory do raise;
    on E: Exception do Result := nil;
  end;
  if Result = nil then RefuseDamaged();
end;

function ReadCategoryNames(Text: TBoundedStream): SysUtils.TStringArray;
var
  Root: TJSONData;
  Name: string;
  NamePos: integer;
  IsRight: boolean;
begin
  Result := nil;
  Root := ParseUntrustedJSON(Text);
  try
    IsRight := (Root is TJSONArray) and InRange(Root.Count,
      csWebUIMinDatasetCategories, csWebUIMaxDatasetCategories);
    if IsRight then SetLength(Result, Root.Count);
    for NamePos := 0 to High(Result) do
    begin
      IsRight := (Root.Items[NamePos] is TJSONString) and
        IsWebUIDisplayText(Root.Items[NamePos].AsString,
        csWebUIMaxCategoryNameChars);
      if not IsRight then break;
      Name := Trim(Root.Items[NamePos].AsString);
      // As in a dataset: a class is named by its text alone.
      IsRight := not IsStringInList(Name, Result);
      Result[NamePos] := Name;
    end;
  finally
    Root.Free;
  end;
  if not IsRight then
    RefuseUpload('classifier_file_classes', Format('The %s in this file is not' +
      ' a list of %d to %s different class names of at most %d characters. Save the' +
      ' classifier to a new file.', [csWebUIClassifierCategoriesFile,
      csWebUIMinDatasetCategories, GroupedNumber(csWebUIMaxDatasetCategories),
      csWebUIMaxCategoryNameChars]));
end;

function CategoryNamesText(const Names: SysUtils.TStringArray): string;
var
  List: TJSONArray;
begin
  List := StringArrayJSON(Names);
  try
    Result := List.FormatJSON();
  finally
    List.Free;
  end;
end;

// Name, or with " (2)", " (3)", ... when a model of the list has it.
function FreeModelName(Catalogue: TWebUICheckpointCatalogue;
  const Name: string): string;
var
  Entries: TWebUICheckpointEntryArray;
  Copies: integer;

  function IsTaken(): boolean;
  var
    Entry: TWebUICheckpointEntry;
  begin
    for Entry in Entries do
      if Entry.Name = FreeModelName then Exit(true);
    Result := false;
  end;

begin
  Entries := Catalogue.Entries();
  Result := Name;
  Copies := 1;
  while IsTaken() do
  begin
    Inc(Copies);
    Result := CutToChars(Name, csWebUIMaxAddedNameLength - 8) +
      Format(' (%d)', [Copies]);
  end;
end;

// The Content-Disposition of the saved file of the model Name: an ASCII name
// for old clients, then the name itself without what file systems refuse.
function AttachmentHeader(const Name: string): string;
const
  csSuffix = ' classifier.zip';
var
  PlainName, EncodedName: string;
  Character: char;
begin
  PlainName := '';
  EncodedName := '';
  for Character in Name do
  begin
    if Character in ['A'..'Z', 'a'..'z', '0'..'9', '-', '_', ' '] then
      PlainName := PlainName + Character
    // One "_" per character: not for the later bytes of a UTF-8 one.
    else if (Ord(Character) and $C0) <> $80 then PlainName := PlainName + '_';
    if Character in ['A'..'Z', 'a'..'z', '0'..'9', '-', '_'] then
      EncodedName := EncodedName + Character
    else if Character in ['/', '\', ':', '*', '?', '"', '<', '>', '|', '.'] then
      EncodedName := EncodedName + '_'
    else EncodedName := EncodedName + '%' + IntToHex(Ord(Character), 2);
  end;
  Result := Format('attachment; filename="%s"; filename*=UTF-8''''%s',
    [PlainName + csSuffix, EncodedName + StringReplace(csSuffix, ' ', '%20', [])]);
end;

{ TWebUIClassifierFilesFeature }

constructor TWebUIClassifierFilesFeature.Create(
  ACheckpoints: TWebUICheckpointFeature; AUploads: TWebUIUploadStore;
  const ADataDir: string);
begin
  inherited Create;
  FCheckpoints := ACheckpoints;
  FUploads := AUploads;
  // RemoveFolderTree takes absolute paths only.
  FDataDir := ExpandFileName(ADataDir);
  FSlot := TWebUIBodySlots.Create(1);
end;

destructor TWebUIClassifierFilesFeature.Destroy;
begin
  FSlot.Free;
  inherited Destroy;
end;

procedure TWebUIClassifierFilesFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', csWebUIClassifiersPath + '/', @HandleFile);
  Handler.AddRoute('POST', csWebUIClassifiersPath, @HandleAdd);
end;

function TWebUIClassifierFilesFeature.EnterSlotOr429(
  AResponse: TFPHTTPConnectionResponse): boolean;
begin
  Result := FSlot.TryEnter();
  if not Result then
    SendError(AResponse, 429, 'Another classifier is being saved to a file or' +
      ' added from one. Wait until that is done, then try again.',
      'classifier_file_busy');
end;

// The ZIP of the classifier in Folder, listed as Name; owned by the caller.
function PackClassifier(const Folder, Name: string): TMemoryStream;
var
  Prefix: string;
  Root: TJSONData;
  TrainingRecord: TJSONObject;
  Zip: TZipper;
  Network: TFileStream;
  Categories, RecordText: TStringStream;
begin
  Prefix := IncludeTrailingPathDelimiter(Folder);
  Categories := nil;
  RecordText := nil;
  TrainingRecord := nil;
  Network := nil;
  Zip := nil;
  Result := TMemoryStream.Create;
  try
    try
      Categories := TStringStream.Create(CategoryNamesText(
        ReadTrainedClassifierFacts(Folder).CategoryNames));
      // ReadTrainedClassifierFacts read it as an object.
      Root := ReadJSONFile(Prefix + csWebUIClassifierRecordFile);
      try
        TrainingRecord := PortableTrainingRecord(Root as TJSONObject);
      finally
        Root.Free;
      end;
      TrainingRecord.Strings['name'] := Name;
      RecordText := TStringStream.Create(TrainingRecord.FormatJSON());
      Network := TFileStream.Create(Prefix + csWebUIClassifierModelFile,
        fmOpenRead or fmShareDenyWrite);
      Zip := TZipper.Create;
      // Never a temporary file.
      Zip.InMemSize := High(int64);
      Zip.Entries.AddFileEntry(Network, csWebUIClassifierModelFile);
      Zip.Entries.AddFileEntry(Categories, csWebUIClassifierCategoriesFile);
      Zip.Entries.AddFileEntry(RecordText, csWebUIClassifierRecordFile);
      Zip.SaveToStream(Result);
      Result.Position := 0;
    except
      Result.Free;
      raise;
    end;
  finally
    Zip.Free;
    Network.Free;
    RecordText.Free;
    TrainingRecord.Free;
    Categories.Free;
  end;
end;

procedure TWebUIClassifierFilesFeature.HandleFile(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  Entry: TWebUICheckpointEntry;
  Local: TWebUICheckpointLocal;
  ZipStream: TMemoryStream;
begin
  if not EndsStr(csWebUIClassifierFileSuffix, PathRest) then
  begin
    SendError(AResponse, 404, 'No such address: ' + ARequest.Method + ' ' +
      RequestPath(ARequest) + '.');
    exit;
  end;
  Entry := FCheckpoints.FindEntryOr404(Copy(PathRest, 1, Length(PathRest) -
    Length(csWebUIClassifierFileSuffix)), AResponse);
  if Entry = nil then exit;
  if not Entry.IsTrainedByUser() then
  begin
    SendError(AResponse, 400, Format('%s is not a classifier trained here, so' +
      ' it cannot be saved to a file.', [Entry.Name]), 'not_classifier');
    exit;
  end;
  if not EnterSlotOr429(AResponse) then exit;
  try
    try
      // A removal answers "in use" meanwhile.
      ReserveLocalCheckpoint(FCheckpoints.Catalogue, Entry.Id, Local);
    except
      on E: Exception do
      begin
        SendError(AResponse, 409, E.Message, 'model_not_downloaded');
        exit;
      end;
    end;
    try
      ZipStream := PackClassifier(Local.SourceDirs[0], Entry.Name);
    finally
      FCheckpoints.Catalogue.Unreserve(Entry.Id);
    end;
  finally
    FSlot.Leave();
  end;
  AResponse.Code := 200;
  AResponse.ContentType := 'application/zip';
  AResponse.CacheControl := 'no-store';
  AResponse.SetCustomHeader('Content-Disposition', AttachmentHeader(Entry.Name));
  AResponse.FreeContentStream := true;
  AResponse.ContentStream := ZipStream;
end;

function TWebUIClassifierFilesFeature.AddFromFile(const FileName: string;
  out NameInFile: string): TWebUICheckpointEntry;
var
  Zip: TClassifierZip;
  CategoryNames: SysUtils.TStringArray;
  Specs: TWebUILayerSpecArray;
  InputWidth, InputHeight: integer;
  Root: TJSONData;
  TrainingRecord, Item: TJSONObject;
  Facts: TWebUITrainedClassifierFacts;
  FolderName, PartialFolder, FinalFolder, ModelFile, DatasetName: string;
  IsListed: boolean;

  procedure RequireSaved(IsSaved: boolean);
  begin
    if not IsSaved then
      raise Exception.CreateFmt('Its files could not be written in %s. Check' +
        ' the free space and the rights of that folder.',
        [ExtractFileDir(ExcludeTrailingPathDelimiter(FinalFolder))]);
  end;

  // The layers of the network as a training record lists them.
  function LayersText(const Layers: TWebUILayerSpecArray): string;
  var
    List: TJSONArray;
  begin
    List := LayerSpecsJSON(Layers);
    Result := List.AsJSON;
    List.Free;
  end;

begin
  TrainingRecord := nil;
  Item := nil;
  PartialFolder := '';
  FinalFolder := '';
  IsListed := false;
  Zip := TClassifierZip.Create();
  try
    Zip.Unpack(FileName);
    CategoryNames := ReadCategoryNames(Zip.Files[tcfCategories]);
    CheckNetworkText(Zip.Files[tcfNetwork], Length(CategoryNames), Specs,
      InputWidth, InputHeight);
    Root := ParseUntrustedJSON(Zip.Files[tcfRecord]);
    try
      if not (Root is TJSONObject) then RefuseRecord();
      TrainingRecord := PortableTrainingRecord(TJSONObject(Root));
    finally
      Root.Free;
    end;
    DatasetName := '';
    if TrainingRecord.Find('dataset') <> nil then
      DatasetName := TrainingRecord.Objects['dataset'].Get('name', '');
    NameInFile := TrainedClassifierName(TrainingRecord.Get('name', ''),
      DatasetName);
    TrainingRecord.Strings['name'] := FreeModelName(FCheckpoints.Catalogue,
      NameInFile);

    PartialFolder := MakePartialClassifierFolder(FDataDir, FolderName);
    FinalFolder := WebUIClassifierFolder(FDataDir, FolderName);
    RequireSaved(WriteFileReplacing(PartialFolder +
      csWebUIClassifierCategoriesFile, CategoryNamesText(CategoryNames)) and
      WriteFileReplacing(PartialFolder + csWebUIClassifierRecordFile,
      TrainingRecord.FormatJSON()));
    try
      Facts := ReadTrainedClassifierFacts(PartialFolder);
    except
      on E: EOutOfMemory do raise;
      on E: Exception do RefuseRecord();
    end;
    if (Facts.InputWidth <> InputWidth) or (Facts.InputHeight <> InputHeight) or
      ((Facts.NetworkKind <> '') and (LayersText(Facts.Layers) <>
      LayersText(Specs))) then RefuseRecord();
    // Last and whole: a start deletes a folder without it, and lists the others.
    ModelFile := PartialFolder + csWebUIClassifierModelFile;
    Zip.Files[tcfNetwork].SaveToFile(ModelFile + '.tmp');
    RequireSaved(ReplaceFileDurably(ModelFile + '.tmp', ModelFile) and
      RenameFile(ExcludeTrailingPathDelimiter(PartialFolder),
      ExcludeTrailingPathDelimiter(FinalFolder)));
    Item := TrainedClassifierItem(FinalFolder, Facts.Name, Facts);
    Result := FCheckpoints.Catalogue.AddTrainedEntry(Item, FolderName);
    IsListed := true;
  finally
    if (PartialFolder <> '') and not IsListed then
    begin
      RemoveFolderTree(ExcludeTrailingPathDelimiter(PartialFolder));
      RemoveFolderTree(ExcludeTrailingPathDelimiter(FinalFolder));
    end;
    Item.Free;
    TrainingRecord.Free;
    Zip.Free;
  end;
end;

procedure TWebUIClassifierFilesFeature.HandleAdd(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject, Reply: TJSONObject;
  Node: TJSONData;
  FieldName, UploadId, NameInFile: string;
  Upload: TWebUIUpload;
  Entry: TWebUICheckpointEntry;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    FieldName := FirstUnknownField(RequestObject, ['upload']);
    if FieldName <> '' then
    begin
      SendError(AResponse, 400, Format('"%s" is not a field of this request.' +
        ' Leave it out.', [FieldName]), 'unknown_field');
      exit;
    end;
    Node := RequestObject.Find('upload');
    if not (Node is TJSONString) then
    begin
      SendError(AResponse, 400, Format('"upload" must be the id that POST %s' +
        ' gave. Choose the file again.', [csWebUIClassifierUploadsPath]),
        'source_invalid');
      exit;
    end;
    UploadId := Node.AsString;
  finally
    RequestObject.Free;
  end;
  if not EnterSlotOr429(AResponse) then exit;
  try
    if not FUploads.Take(UploadId, wukClassifier, Upload) then
    begin
      SendError(AResponse, 404, UploadNotHereText(wukClassifier),
        'upload_unknown');
      exit;
    end;
    try
      Entry := AddFromFile(Upload.FileName, NameInFile);
    except
      on E: EWebUIUploadRefused do
      begin
        SendError(AResponse, E.Status, E.Message, E.Code);
        exit;
      end;
      on E: EWebUIAddedModelsSaveError do
      begin
        SendError(AResponse, 500, E.Message, 'added_models_not_saved');
        exit;
      end;
      on E: Exception do
      begin
        SendError(AResponse, 500, Format('The classifier could not be added: %s.',
          [WithoutFullStop(E.Message)]), 'classifier_not_saved');
        exit;
      end;
    end;
  finally
    if Upload.FileName <> '' then DeleteFile(Upload.FileName);
    FSlot.Leave();
  end;
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs(),
    'catalogue_version', FCheckpoints.Catalogue.Version,
    'name_in_file', NameInFile]);
  Reply.Add('checkpoint', FCheckpoints.DetailJSON(Entry));
  SendJSON(AResponse, 200, Reply);
end;

end.
