unit uwebuiimagestyles;

(*
uwebuiimagestyles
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

// The styles of the Image screen: LoRA files the user uploads, one folder
// <data>/image-styles/<id>/ each with style.safetensors and record.json.
//   GET    /api/image-styles       -> {"now_ms", "styles": [...]}
//   POST   /api/image-styles       {"name", "files": [{"name", "size"}]}; the
//                                  chunks and the cancel of TWebUIFolderImports
//   DELETE /api/image-styles/<id>  -> {"deleted": true}

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, SyncObjs, fpjson, fphttpserver, uwebuidatasetimports;

type
  // The styles on disk, read at each call. An image job reserves its style
  // from the request until the job ends: Delete refuses a reserved one.
  TWebUIImageStyleStore = class(TObject)
  private
    FFolder: string;
    FLock: TCriticalSection;
    FReservedIds: TStringList;  // one item per reservation
    function ReadStyle(const Id: string): TJSONObject;
  public
    constructor Create(const DataDir: string);
    destructor Destroy; override;
    // {"id", "name", "size_bytes", "added_ms"} of each style, by name.
    function ListJSON(): TJSONArray;
    // That object of style Id (the caller owns it); nil when there is none.
    function Find(const Id: string): TJSONObject;
    // Find, and one reservation that Release ends.
    function Reserve(const Id: string): TJSONObject;
    procedure Release(const Id: string);
    // Raises EWebUIDatasetRefused: 404 style_unknown, 409 style_in_use.
    procedure Delete(const Id: string);
    // Moves Stage, which holds the checked file, into the list as style Id.
    function Publish(const Stage, Id, Name: string): TJSONObject;
    // The LoRA file of style Id, for the image pipeline only.
    function StyleFileName(const Id: string): string;
    property Folder: string read FFolder;
  end;

  // /api/image-styles. The store is not owned.
  TWebUIImageStylesFeature = class(TWebUIFolderImports)
  private
    FStyles: TWebUIImageStyleStore;
  protected
    function ItemFieldName(): string; override;
    function ErrorSubject(): string; override;
    procedure SendList(Response: TFPHTTPConnectionResponse); override;
    procedure DeleteItem(const Id: string); override;
    procedure BeginImport(Request: TJSONObject;
      Response: TFPHTTPConnectionResponse); override;
    procedure CheckManifest(Manifest: TJSONArray; const Kind: string;
      Bytes: int64); override;
    function StagedFileName(FileIndex: integer; const Name: string): string; override;
    function PublishUpload(const Id: string; Upload: TJSONObject): TJSONObject; override;
  public
    constructor Create(AStyles: TWebUIImageStyleStore);
  end;

const
  csWebUIImageStylesPath = '/api/image-styles';
  csWebUIImageStylesFolder = 'image-styles';
  csWebUIStyleGoneText = 'This style is no longer on the server. Choose another' +
    ' style or None.';

// Refuses with 400 style_unsupported a SafeTensors file whose tensor names
// show that it is no LoRA for Stable Diffusion 1.x or 2.x. Reads the header only.
procedure CheckImageStyleFile(const FileName: string);

implementation

uses
  StrUtils, neuralsafetensors, neuralpretrained, uwebuihttp, uwebuijobs,
  uwebuicheckpoints, uwebuioutputs, uwebuidatasets, uwebuisettings;

const
  csStyleFile = 'style.safetensors';
  csStyleRecord = 'record.json';
  csMaxStyleBytes = 1024 * 1024 * 1024;

procedure CheckImageStyleFile(const FileName: string);
const
  // The input width of the SDXL UNet's text attention (1.5: 768, 2.x: 1024).
  csSDXLTextWidth = 2048;
var
  Reader: TNNetSafeTensorsReader;
  Name: string;
  TensorPos, MarkerPos: integer;
  IsLoHaOrLoKr, IsDoRA, HasMiddleFactor, IsSDXL, IsOtherModel, HasPair: boolean;

  procedure RefuseWhen(Condition: boolean; const Reason: string);
  begin
    if Condition then
      raise EWebUIDatasetRefused.Create(400, 'style_unsupported', Reason);
  end;

begin
  IsLoHaOrLoKr := false;
  IsDoRA := false;
  HasMiddleFactor := false;
  IsSDXL := false;
  IsOtherModel := false;
  HasPair := false;
  Reader := nil;
  try
    try
      Reader := TNNetSafeTensorsReader.Create(FileName);
    except
      on E: EOutOfMemory do raise;
      on E: Exception do
        Require(false, 'This file is damaged or is not a SafeTensors file.' +
          ' Download it again.');
    end;
    for TensorPos := 0 to Reader.Count - 1 do
    begin
      Name := Reader.TensorName(TensorPos);
      if ContainsStr(Name, 'hada_') or ContainsStr(Name, 'lokr_') then
        IsLoHaOrLoKr := true;
      if ContainsStr(Name, 'dora_scale') or
        ContainsStr(Name, 'lora_magnitude_vector') then IsDoRA := true;
      if ContainsStr(Name, '.lora_mid.') then HasMiddleFactor := true;
      if StartsStr('lora_te2_', Name) or StartsStr('text_encoder_2.', Name) or
        (ContainsStr(Name, 'attn2') and ContainsStr(Name, 'to_k') and
        (Reader.DimCount(Name) = 2) and
        (Reader.DimSize(Name, 1) = csSDXLTextWidth)) then IsSDXL := true;
      if StartsStr('transformer.', Name) or StartsStr('lora_transformer_', Name) or
        ContainsStr(Name, 'double_blocks') then IsOtherModel := true;
      for MarkerPos := 0 to High(LoRADownMarkers) do
        if ContainsStr(Name, LoRADownMarkers[MarkerPos]) and
          Reader.HasTensor(StringReplace(Name, LoRADownMarkers[MarkerPos],
          LoRAUpMarkers[MarkerPos], [])) then HasPair := true;
    end;
  finally
    Reader.Free;
  end;
  RefuseWhen(IsLoHaOrLoKr, 'This is a LoHa or LoKr style. WebUI reads LoRA' +
    ' styles only.');
  RefuseWhen(IsDoRA, 'This is a DoRA style, which WebUI cannot use.');
  RefuseWhen(IsSDXL, 'This style is for Stable Diffusion XL. Choose one for' +
    ' Stable Diffusion 1.5.');
  RefuseWhen(HasMiddleFactor, 'This is a LoCon style with middle layers (Tucker),' +
    ' which WebUI cannot use.');
  RefuseWhen(IsOtherModel, 'This style is for another kind of image model.');
  RefuseWhen(not HasPair, 'This file holds no style (LoRA).');
end;

{ TWebUIImageStyleStore }

constructor TWebUIImageStyleStore.Create(const DataDir: string);
begin
  inherited Create;
  FFolder := IncludeTrailingPathDelimiter(ExpandFileName(DataDir)) +
    csWebUIImageStylesFolder;
  FLock := TCriticalSection.Create;
  FReservedIds := TStringList.Create;
end;

destructor TWebUIImageStyleStore.Destroy;
begin
  FReservedIds.Free;
  FLock.Free;
  inherited Destroy;
end;

function TWebUIImageStyleStore.StyleFileName(const Id: string): string;
begin
  Result := FFolder + PathDelim + Id + PathDelim + csStyleFile;
end;

function TWebUIImageStyleStore.ReadStyle(const Id: string): TJSONObject;
var
  StyleFolder: string;
  RecordData: TJSONData;
begin
  Result := nil;
  StyleFolder := FFolder + PathDelim + Id;
  if not IsImportId(Id) or IsSymbolicLink(FFolder) or
    IsSymbolicLink(StyleFolder) or IsSymbolicLink(StyleFileName(Id)) or
    IsSymbolicLink(StyleFolder + PathDelim + csStyleRecord) or
    not FileExists(StyleFileName(Id)) then exit;
  RecordData := nil;
  try
    try
      RecordData := ReadJSONFile(StyleFolder + PathDelim + csStyleRecord);
      if RecordData is TJSONObject then
        Result := TJSONObject.Create(['id', Id,
          'name', TJSONObject(RecordData).Get('name', ''),
          'size_bytes', TJSONObject(RecordData).Get('size_bytes', int64(0)),
          'added_ms', TJSONObject(RecordData).Get('added_ms', int64(0))]);
    except
      on E: EOutOfMemory do raise;
      on E: Exception do;  // an unreadable record: the style is not listed
    end;
  finally
    RecordData.Free;
  end;
end;

function TWebUIImageStyleStore.ListJSON(): TJSONArray;
var
  Id: string;
  Style: TJSONObject;
  StylePos: integer;
begin
  Result := TJSONArray.Create;
  FLock.Enter;
  try
    for Id in ImportFolderIds(FFolder) do
    begin
      Style := ReadStyle(Id);
      if Style = nil then continue;
      StylePos := Result.Count;
      while (StylePos > 0) and (CompareText(Result.Objects[StylePos - 1].Get(
        'name', ''), Style.Get('name', '')) > 0) do
        Dec(StylePos);
      Result.Insert(StylePos, Style);
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUIImageStyleStore.Find(const Id: string): TJSONObject;
begin
  FLock.Enter;
  try
    Result := ReadStyle(Id);
  finally
    FLock.Leave;
  end;
end;

function TWebUIImageStyleStore.Reserve(const Id: string): TJSONObject;
begin
  FLock.Enter;
  try
    Result := ReadStyle(Id);
    if Result <> nil then FReservedIds.Add(Id);
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIImageStyleStore.Release(const Id: string);
var
  ReservedPos: integer;
begin
  FLock.Enter;
  try
    ReservedPos := FReservedIds.IndexOf(Id);
    if ReservedPos >= 0 then FReservedIds.Delete(ReservedPos);
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIImageStyleStore.Delete(const Id: string);
var
  Style: TJSONObject;
begin
  FLock.Enter;
  try
    Style := ReadStyle(Id);
    if Style = nil then
      raise EWebUIDatasetRefused.Create(404, 'style_unknown',
        csWebUIStyleGoneText);
    Style.Free;
    if FReservedIds.IndexOf(Id) >= 0 then
      raise EWebUIDatasetRefused.Create(409, 'style_in_use', 'An image is being' +
        ' made with this style. Wait until it ends or stop it, then delete the' +
        ' style.');
    Require(RemoveFolderTree(FFolder + PathDelim + Id), 'Cannot delete the' +
      ' style. Check the permissions of its folder.');
  finally
    FLock.Leave;
  end;
end;

function TWebUIImageStyleStore.Publish(const Stage, Id, Name: string): TJSONObject;
begin
  Result := TJSONObject.Create(['id', Id, 'name', Trim(Name),
    'size_bytes', FileByteSize(Stage + PathDelim + csStyleFile),
    'added_ms', WebUIUnixMs()]);
  FLock.Enter;
  try
    try
      SaveTextFile(Stage + PathDelim + csStyleRecord, Result.AsJSON);
      if not FlushFileToDisk(Stage + PathDelim + csStyleRecord) or
        not RenameFile(Stage, FFolder + PathDelim + Id) then
        raise EWebUIDatasetSaveError.Create('Cannot save the style.');
      FlushFolderToDisk(FFolder);
    except
      Result.Free;
      raise;
    end;
  finally
    FLock.Leave;
  end;
end;

{ TWebUIImageStylesFeature }

constructor TWebUIImageStylesFeature.Create(AStyles: TWebUIImageStyleStore);
begin
  CreateAt(csWebUIImageStylesPath, AStyles.Folder);
  FStyles := AStyles;
end;

function TWebUIImageStylesFeature.ItemFieldName(): string;
begin
  Result := 'style';
end;

function TWebUIImageStylesFeature.ErrorSubject(): string;
begin
  Result := 'style';
end;

procedure TWebUIImageStylesFeature.SendList(Response: TFPHTTPConnectionResponse);
begin
  SendJSONWithTime(Response, 200, 'styles', FStyles.ListJSON());
end;

procedure TWebUIImageStylesFeature.DeleteItem(const Id: string);
begin
  FStyles.Delete(Id);
end;

procedure TWebUIImageStylesFeature.BeginImport(Request: TJSONObject;
  Response: TFPHTTPConnectionResponse);
var
  Name, NameError: string;
begin
  Name := Request.Get('name', '');
  if not CheckAddedModelName(Name, NameError) then Require(false, NameError);
  BeginUpload(Name, 'text', Request, Response);
end;

procedure TWebUIImageStylesFeature.CheckManifest(Manifest: TJSONArray;
  const Kind: string; Bytes: int64);
begin
  Require((Manifest.Count = 1) and EndsText('.safetensors',
    Manifest.Objects[0].Get('name', '')), 'Choose one .safetensors file.');
  Require(Bytes <= csMaxStyleBytes, 'A style file may have at most 1 GiB.');
end;

function TWebUIImageStylesFeature.StagedFileName(FileIndex: integer;
  const Name: string): string;
begin
  Result := csStyleFile;
end;

function TWebUIImageStylesFeature.PublishUpload(const Id: string;
  Upload: TJSONObject): TJSONObject;
begin
  CheckImageStyleFile(FStage + PathDelim + csStyleFile);
  Result := FStyles.Publish(FStage, Id, Upload.Get('name', ''));
end;

end.
