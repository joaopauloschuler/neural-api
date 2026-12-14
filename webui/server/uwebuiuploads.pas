unit uwebuiuploads;

(*
uwebuiuploads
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

// uwebuiuploads -- images the page sends for a later job:
//   DecodeUploadedImage   checks the structure of an image file, then decodes
//                         it with the one fcl-image reader of its format;
//   TWebUIUploadStore     <data>/uploads/<id>.png: each upload decoded once
//                         and stored as a PNG this server wrote, kept until
//                         one job takes it (at most csWebUIMaxWaitingUploads);
//   TWebUIUploadsFeature  POST /api/uploads with the raw bytes of one image.
// The checks exist because the fcl-image 3.2.2 readers trust their headers:
// webui/docs/SECURITY.md ("Uploaded images") lists what each check prevents.

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}

interface

uses
  Classes, SysUtils, SyncObjs, fpjson, FPImage, fphttpserver, neuralchathttp,
  neuralvolume, uwebuihttp, uwebuioutputs;

const
  csWebUIUploadsFolder = 'uploads';
  csWebUIUploadsPath = '/api/uploads';
  // The largest file POST /api/uploads reads (413 above, unread). Its
  // sentence says "32 MB": the page's sizes count 1 MB as 1024 x 1024 bytes.
  csWebUIMaxUploadBytes = 32 * 1024 * 1024;
  // The whole file must arrive within this time: on 127.0.0.1 32 MiB takes
  // under a second; a remote browser needs about 2.3 Mbit/s for 32 MiB.
  csWebUIUploadBodyTimeMs = 120 * 1000;
  // The store's ceiling for a decoded image; a caller may pass smaller limits.
  csWebUIMaxUploadSide = 4096;
  csWebUIMaxUploadPixels = 2048 * 2048;
  // Uploads no job has taken yet; the oldest goes when another arrives.
  csWebUIMaxWaitingUploads = 10;
  // A JPEG with more scans is refused: each scan walks the whole image.
  // Encoders write 6 to about 20.
  csWebUIMaxJPEGScans = 100;

type
  TWebUIImageFormat = (wifPNG, wifJPEG, wifBMP, wifPNM, wifPCX);

const
  csWebUIImageFormatNames: array[TWebUIImageFormat] of string =
    ('png', 'jpeg', 'bmp', 'pnm', 'pcx');

type
  // A refused image: Message is the sentence for the user, Code its error.code.
  EWebUIImageRefused = class(Exception)
  public
    Code: string;
    constructor Create(const ACode, AMessage: string);
  end;

  // The stored PNG of an upload could not be written; Message says where.
  EWebUIUploadSaveError = class(Exception);

  // One upload the store holds.
  TWebUIUpload = record
    Id: string;
    FileName: string;           // <uploads folder>/<id>.png, written by the store
    Width, Height: integer;
    Bytes: int64;               // the size of the file as it was sent
    Format: TWebUIImageFormat;  // the format of the file as it was sent
    HasAlpha: boolean;          // a pixel is not fully opaque; the PNG is RGBA
  end;

  // The uploads below one folder. Any thread; every method takes the lock
  // except the decode and the PNG write of Add.
  TWebUIUploadStore = class(TObject)
  private
    FLock: TCriticalSection;
    FUploadsDir: string;
    FMaxWaiting: integer;
    FWaiting: array of TWebUIUpload;   // oldest first
    FPendingIds: TStringList;          // ids whose PNG is being written
    // Caller holds FLock.
    function IndexOfWaiting(const Id: string): integer;
    procedure RemoveWaitingAt(Index: integer);
  public
    constructor Create(const AUploadsDir: string;
      AMaxWaiting: integer = csWebUIMaxWaitingUploads);
    destructor Destroy; override;
    // Creates the folder and deletes the files the store writes (<id>.png and
    // <id>.png.tmp) left in it; returns how many. Not through a link.
    function RemoveAllFiles(): integer;
    // Decodes Data within the limits (each at most the store's ceiling), writes
    // <id>.png and keeps it; raises EWebUIImageRefused, EWebUIUploadSaveError.
    function Add(Data: TMemoryStream; MaxSide, MaxPixels: integer): TWebUIUpload;
    // Hands the upload Id to the caller, who deletes Upload.FileName when its
    // job ends; Id is unknown from then on. False when Id is not waiting.
    function Take(const Id: string; out Upload: TWebUIUpload): boolean;
    // Deletes a waiting upload and its file; false when Id is not waiting.
    function Discard(const Id: string): boolean;
    function WaitingCount(): integer;
    property UploadsDir: string read FUploadsDir;
  end;

  // POST /api/uploads; the store is not owned.
  TWebUIUploadsFeature = class(TWebUIFeature)
  private
    FStore: TWebUIUploadStore;
    FTransferSlots: TWebUIBodySlots;   // one upload is read and stored at a time
    FBodyTimeMs: integer;
    procedure HandleUpload(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(AStore: TWebUIUploadStore);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
    // Default csWebUIUploadBodyTimeMs; the selftest sets less before AddFeature.
    property BodyTimeMs: integer read FBodyTimeMs write FBodyTimeMs;
  end;

// Checks Data (a whole image file) for a format this program reads, a sound
// structure and the limits, then decodes it; raises EWebUIImageRefused.
function DecodeUploadedImage(Data: TMemoryStream; MaxSide, MaxPixels: integer;
  out Format: TWebUIImageFormat): TFPMemoryImage;
// {"id", "width", "height", "bytes", "format", "has_alpha"}.
function UploadJSON(const Upload: TWebUIUpload): TJSONObject;
// Raises EWebUIImageRefused too_many_pixels (two sentences naming the size and
// the limit) for a Width x Height beyond the limits; negative ones: damaged.
procedure CheckImageSize(Width, Height: int64; MaxSide, MaxPixels: integer);
// Width and height from the header of the PNG FileName; false when it is not
// a PNG or cannot be read.
function ReadPNGSize(const FileName: string; out Width, Height: int64): boolean;

const
  // "name" of an upload source (display only), in characters.
  csWebUIImageSourceMaxNameChars = 255;

type
  // The image a job reads: an upload (deleted when the job ends) or the PNG of
  // an earlier output (copied, never changed).
  TWebUIImageSource = record
    FileName: string;
    IsUpload: boolean;
  end;

// "name" and "upload" or "output" ({"kind": "image"|"upscale", "id"}) of a
// request into Settings.source; takes the upload last (see API.md, Uploads).
function CheckImageSourceRequest(RequestObject: TJSONObject;
  Outputs: TWebUIOutputStore; Uploads: TWebUIUploadStore; const ActionWord,
  ButtonName: string; Settings: TJSONObject; out Source: TWebUIImageSource;
  out Width, Height: int64; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
// The source CheckImageSourceRequest put into Settings, taken out of it.
function TakeImageSourceSettings(Settings: TJSONObject): TWebUIImageSource;
// Deletes the file of an upload source; an output source stays.
procedure DeleteImageSourceUpload(const Source: TWebUIImageSource);
// Reads the source into Image (0..255, alpha kept) and leaves it at InputName
// (an upload moves); raises EWebUIOutputError with the sentence for the user.
procedure ReadImageSource(const Source: TWebUIImageSource; Image: TNNetVolume;
  const InputName: string);

implementation

uses
  Math, zbase, zinflate, FPReadPNG, FPReadJPEG, FPReadBMP, FPReadPNM, FPReadPCX,
  FPWritePNG, neuraldatasets, uwebuisettings, uwebuicheckpoints;

type
  // TFPReaderPCX without the leak of its line buffer when the file is bad.
  TWebUIReaderPCX = class(TFPReaderPCX)
  protected
    procedure InternalRead(Stream: TStream; Img: TFPCustomImage); override;
  end;

const
  csPNGSignature: array[0..7] of byte = ($89, $50, $4E, $47, $0D, $0A, $1A, $0A);
  csReaderClasses: array[TWebUIImageFormat] of TFPCustomImageReaderClass =
    (TFPReaderPNG, TFPReaderJPEG, TFPReaderBMP, TFPReaderPNM, TWebUIReaderPCX);
  csNotAnImageText = 'This file is not an image this program can read.' +
    ' Choose a PNG, JPEG or BMP image.';
  csDamagedText = 'This image file is damaged or incomplete, so this program' +
    ' cannot read it. Choose another file, or save this image again.';

type
  // A TFPMemoryImage whose SetSize refuses sizes beyond MaxSide or MaxPixels
  // before it allocates pixels: every accepted reader calls it first.
  TWebUIBoundedImage = class(TFPMemoryImage)
  public
    MaxSide, MaxPixels: integer;
    procedure SetSize(AWidth, AHeight: integer); override;
  end;

constructor EWebUIImageRefused.Create(const ACode, AMessage: string);
begin
  inherited Create(AMessage);
  Code := ACode;
end;

procedure RefuseImage(const Code, Text: string);
begin
  raise EWebUIImageRefused.Create(Code, Text);
end;

procedure RefuseDamaged();
begin
  RefuseImage('image_damaged', csDamagedText);
end;

// The two sentences of a format this program does not read; Kind names it
// ("GIF images", "This kind of BMP image").
procedure RefuseFormat(const Kind: string);
begin
  RefuseImage('image_format_not_accepted', Kind + ' cannot be read by this' +
    ' program. Save the image as PNG or JPEG, then choose it again.');
end;

// 4194304 -> "4,194,304".
function GroupedNumber(Value: int64): string;
var
  DigitPos: integer;
begin
  Result := IntToStr(Value);
  DigitPos := Length(Result) - 3;
  while DigitPos > 0 do
  begin
    Insert(',', Result, DigitPos + 1);
    Dec(DigitPos, 3);
  end;
end;

procedure CheckImageSize(Width, Height: int64; MaxSide, MaxPixels: integer);
var
  SquareSide: integer;
  LimitText: string;
begin
  if (Width < 0) or (Height < 0) then RefuseDamaged();
  if (Width > MaxSide) or (Height > MaxSide) then
    RefuseImage('too_many_pixels', Format('This image is %s × %s pixels; a' +
      ' side may be at most %s pixels. Choose a smaller image, or make this' +
      ' one smaller first.', [GroupedNumber(Width), GroupedNumber(Height),
      GroupedNumber(MaxSide)]));
  if Width * Height > MaxPixels then
  begin
    LimitText := GroupedNumber(MaxPixels) + ' pixels';
    SquareSide := Trunc(Sqrt(MaxPixels));
    if SquareSide * SquareSide = MaxPixels then
      LimitText := LimitText + Format(' (%d × %d)', [SquareSide, SquareSide]);
    RefuseImage('too_many_pixels', Format('This image is %s × %s pixels, more' +
      ' than the %s this program takes. Choose a smaller image, or make this' +
      ' one smaller first.', [GroupedNumber(Width), GroupedNumber(Height),
      LimitText]));
  end;
end;

procedure TWebUIReaderPCX.InternalRead(Stream: TStream; Img: TFPCustomImage);
begin
  FScanLine := nil;
  try
    inherited InternalRead(Stream, Img);
  except
    FreeMem(FScanLine);
    FScanLine := nil;
    raise;
  end;
  // Freed by the inherited code.
  FScanLine := nil;
end;

procedure TWebUIBoundedImage.SetSize(AWidth, AHeight: integer);
begin
  CheckImageSize(AWidth, AHeight, MaxSide, MaxPixels);
  inherited SetSize(AWidth, AHeight);
end;

function ReadBE16(Bytes: PByte; Pos: int64): longword;
begin
  Result := (longword(Bytes[Pos]) shl 8) or Bytes[Pos + 1];
end;

function ReadBE32(Bytes: PByte; Pos: int64): longword;
begin
  Result := (longword(Bytes[Pos]) shl 24) or (longword(Bytes[Pos + 1]) shl 16) or
    (longword(Bytes[Pos + 2]) shl 8) or Bytes[Pos + 3];
end;

function ReadPNGSize(const FileName: string; out Width, Height: int64): boolean;
var
  Stream: TFileStream;
  // The signature, then the first chunk's length, type and width, height.
  Bytes: array[0..23] of byte;
  ChunkType: string;
begin
  Width := 0;
  Height := 0;
  Result := false;
  try
    Stream := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
    try
      if Stream.Read(Bytes, SizeOf(Bytes)) <> SizeOf(Bytes) then exit;
    finally
      Stream.Free;
    end;
  except
    exit;
  end;
  if not CompareMem(@Bytes[0], @csPNGSignature[0], Length(csPNGSignature)) then
    exit;
  SetString(ChunkType, PChar(@Bytes[12]), 4);
  if (ReadBE32(@Bytes[0], 8) <> 13) or (ChunkType <> 'IHDR') then exit;
  Width := ReadBE32(@Bytes[0], 16);
  Height := ReadBE32(@Bytes[0], 20);
  Result := true;
end;

function ReadLE16(Bytes: PByte; Pos: int64): longword;
begin
  Result := Bytes[Pos] or (longword(Bytes[Pos + 1]) shl 8);
end;

function ReadLE32(Bytes: PByte; Pos: int64): longword;
begin
  Result := Bytes[Pos] or (longword(Bytes[Pos + 1]) shl 8) or
    (longword(Bytes[Pos + 2]) shl 16) or (longword(Bytes[Pos + 3]) shl 24);
end;

function HasBytesAt(Bytes: PByte; ByteCount, Pos: int64;
  const Expected: string): boolean;
begin
  Result := (Pos + Length(Expected) <= ByteCount) and
    CompareMem(Bytes + Pos, PChar(Expected), Length(Expected));
end;

// The bytes the zlib data of the IDAT chunks must inflate to: per Adam7 pass
// (or the whole image), rows x (1 filter byte + the row's bytes).
function PNGRawBytes(Width, Height: int64; BitsPerPixel: integer;
  IsInterlaced: boolean): int64;
const
  csPasses: array[0..6, 0..3] of integer = ((0, 0, 8, 8), (4, 0, 8, 8),
    (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2));
var
  PassPos: integer;
  PassWidth, PassHeight: int64;
begin
  if not IsInterlaced then
    Exit(Height * (1 + (Width * BitsPerPixel + 7) div 8));
  Result := 0;
  for PassPos := 0 to 6 do
  begin
    PassWidth := (Width - csPasses[PassPos, 0] + csPasses[PassPos, 2] - 1) div
      csPasses[PassPos, 2];
    PassHeight := (Height - csPasses[PassPos, 1] + csPasses[PassPos, 3] - 1) div
      csPasses[PassPos, 3];
    if (PassWidth > 0) and (PassHeight > 0) then
      Inc(Result, PassHeight * (1 + (PassWidth * BitsPerPixel + 7) div 8));
  end;
end;

// Chunks inside the file in the order of the specification, one IHDR, PLTE
// and tRNS each, and zlib data that inflates to exactly the image's rows.
procedure CheckPNG(Bytes: PByte; ByteCount: int64; MaxSide, MaxPixels: integer);
const
  csChannels: array[0..6] of integer = (1, 0, 3, 1, 2, 0, 4);
  // libpng writes 8 KiB IDAT chunks: 4,096 for 32 MiB. TFPReaderPNG grows its
  // data stream by each chunk, so a file of tiny chunks costs much time.
  csMaxChunks = 100000;
var
  Pos, ChunkLength, DataPos, RawBytes, OutBytes: int64;
  ChunkType: string;
  BitDepth, ColorType: byte;
  PaletteLength: int64;
  ChunkCount, Status: integer;
  IsFirst, HasEnd, HasAlphaChunk, HasData: boolean;
  Stream: z_stream;
  Scratch: array[0..65535] of byte;

  // Inflates one IDAT chunk's data into Scratch, counting the bytes; stops
  // one byte past RawBytes (enough to see data that goes on).
  procedure InflateData(DataStart, DataLength: int64);
  var
    OutSpace: int64;
  begin
    Stream.next_in := Bytes + DataStart;
    Stream.avail_in := DataLength;
    while (Status = Z_OK) and (Stream.avail_in > 0) and (OutBytes <= RawBytes) do
    begin
      OutSpace := Min(int64(SizeOf(Scratch)), RawBytes + 1 - OutBytes);
      Stream.next_out := @Scratch[0];
      Stream.avail_out := OutSpace;
      Status := inflate(Stream, Z_NO_FLUSH);
      Inc(OutBytes, OutSpace - Stream.avail_out);
      if Status = Z_BUF_ERROR then Status := Z_OK;
    end;
  end;

begin
  Pos := Length(csPNGSignature);
  IsFirst := true;
  HasEnd := false;
  HasAlphaChunk := false;
  HasData := false;
  PaletteLength := -1;
  ColorType := 0;
  RawBytes := 0;
  OutBytes := 0;
  ChunkCount := 0;
  Status := Z_OK;
  Stream := Default(z_stream);
  if inflateInit(Stream) <> Z_OK then RefuseDamaged();
  try
    repeat
      Inc(ChunkCount);
      if (Pos + 12 > ByteCount) or (ChunkCount > csMaxChunks) then
        RefuseDamaged();
      ChunkLength := ReadBE32(Bytes, Pos);
      if ChunkLength > ByteCount - Pos - 12 then RefuseDamaged();
      SetString(ChunkType, PChar(Bytes) + Pos + 4, 4);
      DataPos := Pos + 8;
      if IsFirst then
      begin
        if (ChunkType <> 'IHDR') or (ChunkLength <> 13) then RefuseDamaged();
        BitDepth := Bytes[DataPos + 8];
        ColorType := Bytes[DataPos + 9];
        // The combinations of the PNG specification; the reader has no
        // conversion for the others.
        case ColorType of
          0: if not (BitDepth in [1, 2, 4, 8, 16]) then RefuseDamaged();
          3: if not (BitDepth in [1, 2, 4, 8]) then RefuseDamaged();
          2, 4, 6: if not (BitDepth in [8, 16]) then RefuseDamaged();
        else
          RefuseDamaged();
        end;
        if (Bytes[DataPos + 10] <> 0) or (Bytes[DataPos + 11] <> 0) or
          (Bytes[DataPos + 12] > 1) then RefuseDamaged();
        if (ReadBE32(Bytes, DataPos) = 0) or (ReadBE32(Bytes, DataPos + 4) = 0) then
          RefuseDamaged();
        CheckImageSize(ReadBE32(Bytes, DataPos), ReadBE32(Bytes, DataPos + 4),
          MaxSide, MaxPixels);
        RawBytes := PNGRawBytes(ReadBE32(Bytes, DataPos), ReadBE32(Bytes,
          DataPos + 4), csChannels[ColorType] * BitDepth, Bytes[DataPos + 12] = 1);
      end
      else if ChunkType = 'IHDR' then RefuseDamaged()
      else if ChunkType = 'PLTE' then
      begin
        // The reader makes a palette for each PLTE and frees only the last.
        if (PaletteLength >= 0) or HasData or HasAlphaChunk or
          (ChunkLength = 0) or (ChunkLength mod 3 <> 0) or (ChunkLength > 768) then
          RefuseDamaged();
        PaletteLength := ChunkLength div 3;
      end
      else if ChunkType = 'tRNS' then
      begin
        if HasAlphaChunk or HasData then RefuseDamaged();
        HasAlphaChunk := true;
        // TFPReaderPNG reads 2 (grey) or 6 (colour) bytes without a check.
        case ColorType of
          0: if ChunkLength <> 2 then RefuseDamaged();
          2: if ChunkLength <> 6 then RefuseDamaged();
          3: if (PaletteLength < 0) or (ChunkLength > PaletteLength) then
               RefuseDamaged();
        end;
      end
      else if ChunkType = 'IDAT' then
      begin
        if (ColorType = 3) and (PaletteLength < 0) then RefuseDamaged();
        HasData := true;
        InflateData(DataPos, ChunkLength);
      end
      else if ChunkType = 'IEND' then HasEnd := true;
      Pos := DataPos + ChunkLength + 4;
      IsFirst := false;
    until HasEnd;
  finally
    inflateEnd(Stream);
  end;
  // A stream that ends early leaves the reader's line buffers unset.
  if not HasData or (Status <> Z_STREAM_END) or (OutBytes <> RawBytes) then
    RefuseDamaged();
end;

// One baseline, extended or progressive frame of 8-bit samples, scans that
// name its components once each, at most csWebUIMaxJPEGScans scans, an EOI.
procedure CheckJPEG(Bytes: PByte; ByteCount: int64; MaxSide, MaxPixels: integer);
const
  csJPEGKindText = 'This kind of JPEG image (lossless, arithmetic-coded or' +
    ' hierarchical)';
var
  Pos, SegmentLength: int64;
  Marker, ComponentCount, ScanComponentCount: byte;
  ComponentPos, OtherPos: integer;
  HasFrame: boolean;
  ScanCount: integer;
  FrameWidth, FrameHeight: int64;
  FrameIds: array[0..3] of byte = (0, 0, 0, 0);
  ScanIds: array[0..3] of byte;
  IsKnownId: boolean;
begin
  Pos := 2;
  HasFrame := false;
  ScanCount := 0;
  ComponentCount := 0;
  while true do
  begin
    // pasjpeg's next_marker skips other bytes up to the next 0xFF.
    while (Pos < ByteCount) and (Bytes[Pos] <> $FF) do Inc(Pos);
    while (Pos < ByteCount) and (Bytes[Pos] = $FF) do Inc(Pos);
    if Pos >= ByteCount then RefuseDamaged();
    Marker := Bytes[Pos];
    Inc(Pos);
    case Marker of
      $D9: break;
      $00, $01, $D0..$D7: continue;
      $D8: RefuseDamaged();
      // pasjpeg reads only Huffman-coded frames; DHP starts a hierarchical file.
      $C3, $C5..$C7, $C9..$CB, $CD..$CF, $DE: RefuseFormat(csJPEGKindText);
    end;
    if Pos + 2 > ByteCount then RefuseDamaged();
    SegmentLength := ReadBE16(Bytes, Pos);
    if (SegmentLength < 2) or (Pos + SegmentLength > ByteCount) then
      RefuseDamaged();
    if Marker in [$C0..$C2] then
    begin
      if HasFrame or (SegmentLength < 8) then RefuseDamaged();
      if Bytes[Pos + 2] <> 8 then
        RefuseFormat('JPEG images with more than 8 bits per colour');
      FrameHeight := ReadBE16(Bytes, Pos + 3);
      FrameWidth := ReadBE16(Bytes, Pos + 5);
      ComponentCount := Bytes[Pos + 7];
      if not (ComponentCount in [1, 3, 4]) or (FrameWidth = 0) or
        (FrameHeight = 0) or (SegmentLength < 8 + 3 * ComponentCount) then
        RefuseDamaged();
      // A scan names components by these ids: each must be unique.
      for ComponentPos := 0 to ComponentCount - 1 do
      begin
        FrameIds[ComponentPos] := Bytes[Pos + 8 + 3 * ComponentPos];
        for OtherPos := 0 to ComponentPos - 1 do
          if FrameIds[OtherPos] = FrameIds[ComponentPos] then RefuseDamaged();
      end;
      CheckImageSize(FrameWidth, FrameHeight, MaxSide, MaxPixels);
      HasFrame := true;
    end;
    if Marker = $DA then
    begin
      if not HasFrame or (SegmentLength < 3) then RefuseDamaged();
      // pasjpeg's get_sos does not check the ids: a component named twice or
      // not at all leaves rows of the image unwritten.
      ScanComponentCount := Bytes[Pos + 2];
      if (ScanComponentCount < 1) or (ScanComponentCount > ComponentCount) or
        (SegmentLength <> 6 + 2 * ScanComponentCount) then RefuseDamaged();
      for ComponentPos := 0 to ScanComponentCount - 1 do
      begin
        ScanIds[ComponentPos] := Bytes[Pos + 3 + 2 * ComponentPos];
        IsKnownId := false;
        for OtherPos := 0 to ComponentCount - 1 do
          if FrameIds[OtherPos] = ScanIds[ComponentPos] then IsKnownId := true;
        if not IsKnownId then RefuseDamaged();
        for OtherPos := 0 to ComponentPos - 1 do
          if ScanIds[OtherPos] = ScanIds[ComponentPos] then RefuseDamaged();
      end;
    end;
    Inc(Pos, SegmentLength);
    if Marker = $DA then
    begin
      Inc(ScanCount);
      if ScanCount > csWebUIMaxJPEGScans then RefuseDamaged();
      // Entropy-coded data: 0xFF is followed by 0x00 (a data byte), a restart
      // marker or more 0xFF fill bytes; anything else starts the next marker.
      while true do
      begin
        if Pos + 1 >= ByteCount then RefuseDamaged();
        if (Bytes[Pos] = $FF) and not (Bytes[Pos + 1] in [$00, $D0..$D7, $FF]) then
          break;
        Inc(Pos);
      end;
    end;
  end;
  if ScanCount = 0 then RefuseDamaged();
end;

// Uncompressed 16, 24 and 32 bits per pixel, a header of at least 40 bytes,
// and all pixels present where TFPReaderBMP reads them.
procedure CheckBMP(Bytes: PByte; ByteCount: int64; MaxSide, MaxPixels: integer);
const
  csBMPKindText = 'This kind of BMP image (with a palette, compression or' +
    ' an old header)';
var
  HeaderBytes, PixelStart, RowBytes, ColourCount: int64;
  Width, Height: int64;
  BitCount: longword;
  Compression: longword;
begin
  if ByteCount < 14 + 40 then RefuseDamaged();
  HeaderBytes := longint(ReadLE32(Bytes, 14));
  Width := longint(ReadLE32(Bytes, 18));
  Height := Abs(int64(longint(ReadLE32(Bytes, 22))));
  BitCount := ReadLE16(Bytes, 28);
  Compression := ReadLE32(Bytes, 30);
  ColourCount := ReadLE32(Bytes, 46);
  if (HeaderBytes < 40) or (BitCount <= 8) or
    ((Compression <> 0) and (Compression <> 3)) then RefuseFormat(csBMPKindText);
  if ((BitCount <> 16) and (BitCount <> 24) and (BitCount <> 32)) or
    ((Compression = 3) and (BitCount = 24)) then RefuseDamaged();
  // Masks inside a longer header: the reader looks for them after it.
  if (Compression = 3) and (HeaderBytes <> 40) then RefuseFormat(csBMPKindText);
  if (Width <= 0) or (Height = 0) then RefuseDamaged();
  CheckImageSize(Width, Height, MaxSide, MaxPixels);
  PixelStart := 14 + HeaderBytes;
  if Compression = 3 then Inc(PixelStart, 12)
  else Inc(PixelStart, ColourCount * 4);
  if ReadLE32(Bytes, 10) <> PixelStart then RefuseFormat(csBMPKindText);
  RowBytes := ((Width * BitCount + 31) div 32) * 4;
  if PixelStart + RowBytes * Height > ByteCount then RefuseDamaged();
end;

// P1 to P3 (text) with every number at most 6 characters long; P4 to P6
// (binary) are refused.
procedure CheckPNM(Bytes: PByte; ByteCount: int64; MaxSide, MaxPixels: integer);
const
  csWhiteSpace = [9, 10, 13, 32];
var
  Pos: int64;
  Width, Height: int64;

  // The next number as ReadInteger reads it ('' at the end), and the white
  // space character after it.
  function NextToken(): string;
  var
    Start: int64;
  begin
    // DropWhiteSpaces: white space, and a '#' comment up to a line feed.
    while Pos < ByteCount do
    begin
      if Bytes[Pos] in csWhiteSpace then Inc(Pos)
      else if Bytes[Pos] = Ord('#') then
      begin
        while (Pos < ByteCount) and (Bytes[Pos] <> 10) do Inc(Pos);
      end
      else break;
    end;
    Start := Pos;
    while (Pos < ByteCount) and not (Bytes[Pos] in csWhiteSpace) do Inc(Pos);
    if Pos - Start > 6 then RefuseDamaged();
    SetString(Result, PChar(Bytes) + Start, Pos - Start);
    if Pos < ByteCount then Inc(Pos);
  end;

  function NextHeaderNumber(): int64;
  var
    Token: string;
  begin
    Token := NextToken();
    if not IsDecimalDigits(Token, 6) or (Pos >= ByteCount) then RefuseDamaged();
    Result := StrToInt64(Token);
    if Result = 0 then RefuseDamaged();
  end;

begin
  if Bytes[1] in [Ord('4')..Ord('6')] then
    RefuseFormat('Binary PNM images (PBM, PGM and PPM)');
  Pos := 2;
  Width := NextHeaderNumber();
  Height := NextHeaderNumber();
  CheckImageSize(Width, Height, MaxSide, MaxPixels);
  if Bytes[1] <> Ord('1') then NextHeaderNumber();
  while Pos < ByteCount do NextToken();
end;

// 1 bit in 1 or 4 planes, 8 bits in 1 plane (palette at the end) or 3 planes,
// lines long enough for the width, and uncompressed pixels all present.
procedure CheckPCX(Bytes: PByte; ByteCount: int64; MaxSide, MaxPixels: integer);
var
  BitsPerPixel, Planes, Encoding: byte;
  PaletteType, LineBytes: longword;
  Width, Height, NeededLineBytes, PixelBytes: int64;
begin
  if ByteCount < 128 then RefuseImage('not_an_image', csNotAnImageText);
  Encoding := Bytes[2];
  BitsPerPixel := Bytes[3];
  Planes := Bytes[65];
  LineBytes := ReadLE16(Bytes, 66);
  PaletteType := ReadLE16(Bytes, 68);
  // The header test of TFPReaderPCX.InternalCheck.
  if not (Bytes[1] in [0, 2, 3, 5]) or not (Planes in [1, 3, 4]) or
    ((PaletteType <> 1) and (PaletteType <> 2)) then
    RefuseImage('not_an_image', csNotAnImageText);
  if not (Encoding in [0, 1]) then RefuseDamaged();
  if not (((BitsPerPixel = 1) and (Planes in [1, 4])) or
    ((BitsPerPixel = 8) and (Planes = 1)) or
    ((BitsPerPixel = 8) and (Planes = 3) and (PaletteType = 1))) then
    RefuseFormat('This kind of PCX image');
  Width := int64(ReadLE16(Bytes, 8)) - ReadLE16(Bytes, 4) + 1;
  Height := int64(ReadLE16(Bytes, 10)) - ReadLE16(Bytes, 6) + 1;
  if (Width <= 0) or (Height <= 0) then RefuseDamaged();
  CheckImageSize(Width, Height, MaxSide, MaxPixels);
  NeededLineBytes := (Width * BitsPerPixel + 7) div 8;
  if (LineBytes < NeededLineBytes) or (LineBytes > NeededLineBytes + 4) then
    RefuseDamaged();
  PixelBytes := ByteCount - 128;
  if (BitsPerPixel = 8) and (Planes = 1) then
  begin
    if (ByteCount < 128 + 769) or (Bytes[ByteCount - 769] <> $0C) then
      RefuseDamaged();
    Dec(PixelBytes, 769);
  end;
  if (Encoding = 0) and (int64(LineBytes) * Planes * Height > PixelBytes) then
    RefuseDamaged();
end;

// The format of a file this program does not read, named for the refusal;
// '' when the content matches none of them.
function RefusedFormatName(Bytes: PByte; ByteCount: int64): string;
begin
  Result := '';
  if HasBytesAt(Bytes, ByteCount, 0, 'GIF8') then Result := 'GIF images'
  else if HasBytesAt(Bytes, ByteCount, 0, 'II*'#0) or
    HasBytesAt(Bytes, ByteCount, 0, 'MM'#0'*') then Result := 'TIFF images'
  else if HasBytesAt(Bytes, ByteCount, 0, '8BPS') then Result := 'Photoshop images'
  else if HasBytesAt(Bytes, ByteCount, 0, 'RIFF') and
    HasBytesAt(Bytes, ByteCount, 8, 'WEBP') then Result := 'WebP images'
  else if HasBytesAt(Bytes, ByteCount, 4, 'ftypavi') then Result := 'AVIF images'
  else if HasBytesAt(Bytes, ByteCount, 4, 'ftyphei') or
    HasBytesAt(Bytes, ByteCount, 4, 'ftyphev') or
    HasBytesAt(Bytes, ByteCount, 4, 'ftypmif1') or
    HasBytesAt(Bytes, ByteCount, 4, 'ftypmsf1') then Result := 'HEIC images'
  else if HasBytesAt(Bytes, ByteCount, 0, #$FF#$0A) or
    HasBytesAt(Bytes, ByteCount, 0, #0#0#0#$0C'JXL ') then Result := 'JPEG XL images'
  else if HasBytesAt(Bytes, ByteCount, 0, '/* XPM */') then Result := 'XPM images'
  else if HasBytesAt(Bytes, ByteCount, 0, 'P7') then Result := 'PAM images';
end;

// The format of Bytes after its structure check; raises EWebUIImageRefused.
function CheckImageStructure(Bytes: PByte; ByteCount: int64;
  MaxSide, MaxPixels: integer): TWebUIImageFormat;
var
  RefusedName: string;
begin
  if (ByteCount >= Length(csPNGSignature)) and
    CompareMem(Bytes, @csPNGSignature[0], Length(csPNGSignature)) then
  begin
    CheckPNG(Bytes, ByteCount, MaxSide, MaxPixels);
    Exit(wifPNG);
  end;
  if HasBytesAt(Bytes, ByteCount, 0, #$FF#$D8#$FF) then
  begin
    CheckJPEG(Bytes, ByteCount, MaxSide, MaxPixels);
    Exit(wifJPEG);
  end;
  if HasBytesAt(Bytes, ByteCount, 0, 'BM') then
  begin
    CheckBMP(Bytes, ByteCount, MaxSide, MaxPixels);
    Exit(wifBMP);
  end;
  if (ByteCount >= 3) and (Bytes[0] = Ord('P')) and
    (Bytes[1] in [Ord('1')..Ord('6')]) and (Bytes[2] in [9, 10, 13, 32]) then
  begin
    CheckPNM(Bytes, ByteCount, MaxSide, MaxPixels);
    Exit(wifPNM);
  end;
  if (ByteCount >= 1) and (Bytes[0] = $0A) then
  begin
    CheckPCX(Bytes, ByteCount, MaxSide, MaxPixels);
    Exit(wifPCX);
  end;
  RefusedName := RefusedFormatName(Bytes, ByteCount);
  if RefusedName <> '' then RefuseFormat(RefusedName);
  RefuseImage('not_an_image', csNotAnImageText);
  Result := wifPNG;  // not reached
end;

function DecodeUploadedImage(Data: TMemoryStream; MaxSide, MaxPixels: integer;
  out Format: TWebUIImageFormat): TFPMemoryImage;
var
  Reader: TFPCustomImageReader;
  Image: TWebUIBoundedImage;
begin
  Format := CheckImageStructure(PByte(Data.Memory), Data.Size, MaxSide,
    MaxPixels);
  Reader := nil;
  Image := TWebUIBoundedImage.Create(0, 0);
  try
    Image.MaxSide := MaxSide;
    Image.MaxPixels := MaxPixels;
    Reader := csReaderClasses[Format].Create;
    try
      Data.Position := 0;
      // ImageRead runs the reader's own content test, then InternalRead.
      Reader.ImageRead(Data, Image);
      if (Image.Width = 0) or (Image.Height = 0) then RefuseDamaged();
    except
      on E: EWebUIImageRefused do raise;
      on E: Exception do
      begin
        WriteLn(SysUtils.Format('Upload: the %s reader refused the file: %s: %s',
          [csWebUIImageFormatNames[Format], E.ClassName, E.Message]));
        RefuseDamaged();
      end;
    end;
  except
    Image.Free;
    Reader.Free;
    raise;
  end;
  Reader.Free;
  Result := Image;
end;

// True when a pixel of Image is not fully opaque.
function HasTransparentPixel(Image: TFPCustomImage): boolean;
var
  X, Y: integer;
begin
  for Y := 0 to Image.Height - 1 do
    for X := 0 to Image.Width - 1 do
      if Image.Colors[X, Y].Alpha <> alphaOpaque then Exit(true);
  Result := false;
end;

function UploadJSON(const Upload: TWebUIUpload): TJSONObject;
begin
  Result := TJSONObject.Create([
    'id', Upload.Id,
    'width', Upload.Width,
    'height', Upload.Height,
    'bytes', Upload.Bytes,
    'format', csWebUIImageFormatNames[Upload.Format],
    'has_alpha', Upload.HasAlpha]);
end;

{ TWebUIUploadStore }

constructor TWebUIUploadStore.Create(const AUploadsDir: string;
  AMaxWaiting: integer);
begin
  inherited Create;
  FLock := TCriticalSection.Create;
  FUploadsDir := IncludeTrailingPathDelimiter(AUploadsDir);
  FMaxWaiting := AMaxWaiting;
  FPendingIds := TStringList.Create;
end;

destructor TWebUIUploadStore.Destroy;
begin
  FPendingIds.Free;
  FLock.Free;
  inherited Destroy;
end;

function TWebUIUploadStore.IndexOfWaiting(const Id: string): integer;
begin
  for Result := 0 to High(FWaiting) do
    if FWaiting[Result].Id = Id then exit;
  Result := -1;
end;

procedure TWebUIUploadStore.RemoveWaitingAt(Index: integer);
begin
  Delete(FWaiting, Index, 1);
end;

// True for <id>.png and <id>.png.tmp with an id of NewWebUITimeId.
function IsStoreFileName(const FileName: string): boolean;
var
  Stem: string;
begin
  Stem := FileName;
  if ExtractFileExt(Stem) = '.tmp' then Stem := ChangeFileExt(Stem, '');
  Result := (ExtractFileExt(Stem) = '.png') and
    IsWebUITimeId(ChangeFileExt(Stem, ''));
end;

function TWebUIUploadStore.RemoveAllFiles(): integer;
var
  Info: TSearchRec;
  Names: TStringList;
  NamePos: integer;
begin
  Result := 0;
  Names := TStringList.Create;
  FLock.Enter;
  try
    SetLength(FWaiting, 0);
    ForceDirectories(FUploadsDir);
    // A linked folder may hold anything: nothing is deleted through it.
    if IsSymbolicLink(ExcludeTrailingPathDelimiter(FUploadsDir)) then exit;
    if FindFirst(FUploadsDir + '*', faAnyFile, Info) = 0 then
    try
      repeat
        if ((Info.Attr and faDirectory) = 0) and IsStoreFileName(Info.Name) and
          not IsSymbolicLink(FUploadsDir + Info.Name) then Names.Add(Info.Name);
      until FindNext(Info) <> 0;
    finally
      FindClose(Info);
    end;
    for NamePos := 0 to Names.Count - 1 do
      if SysUtils.DeleteFile(FUploadsDir + Names[NamePos]) then Inc(Result);
  finally
    FLock.Leave;
    Names.Free;
  end;
end;

function TWebUIUploadStore.Add(Data: TMemoryStream; MaxSide,
  MaxPixels: integer): TWebUIUpload;
var
  Image: TFPMemoryImage;
  Writer: TFPWriterPNG;
  TempName: string;
  IsWritten: boolean;

  function IsIdTaken(const Id: string): boolean;
  begin
    Result := (IndexOfWaiting(Id) >= 0) or (FPendingIds.IndexOf(Id) >= 0) or
      FileExists(FUploadsDir + Id + '.png');
  end;

begin
  Result := Default(TWebUIUpload);
  Image := DecodeUploadedImage(Data, Min(MaxSide, csWebUIMaxUploadSide),
    Min(MaxPixels, csWebUIMaxUploadPixels), Result.Format);
  try
    Result.Width := Image.Width;
    Result.Height := Image.Height;
    Result.Bytes := Data.Size;
    Result.HasAlpha := (Result.Format = wifPNG) and HasTransparentPixel(Image);
    FLock.Enter;
    try
      Result.Id := NewWebUITimeId(@IsIdTaken);
      FPendingIds.Add(Result.Id);
    finally
      FLock.Leave;
    end;
    Result.FileName := FUploadsDir + Result.Id + '.png';
    TempName := Result.FileName + '.tmp';
    Writer := nil;
    try
      Writer := TFPWriterPNG.Create;
      Writer.UseAlpha := Result.HasAlpha;
      Writer.WordSized := false;
      Writer.Indexed := false;
      Writer.GrayScale := false;
      ForceDirectories(FUploadsDir);
      Image.SaveToFile(TempName, Writer);
      IsWritten := ReplaceFileWith(TempName, Result.FileName);
    except
      IsWritten := false;
    end;
    Writer.Free;
  finally
    Image.Free;
  end;
  FLock.Enter;
  try
    FPendingIds.Delete(FPendingIds.IndexOf(Result.Id));
    if IsWritten then
    begin
      Insert(Result, FWaiting, Length(FWaiting));
      while Length(FWaiting) > FMaxWaiting do
      begin
        SysUtils.DeleteFile(FWaiting[0].FileName);
        RemoveWaitingAt(0);
      end;
    end;
  finally
    FLock.Leave;
  end;
  if not IsWritten then
  begin
    SysUtils.DeleteFile(TempName);
    raise EWebUIUploadSaveError.Create('The image could not be saved in ' +
      ExcludeTrailingPathDelimiter(FUploadsDir) + '. Free some disk space or' +
      ' check the folder''s rights, then send the image again.');
  end;
end;

function TWebUIUploadStore.Take(const Id: string; out Upload: TWebUIUpload): boolean;
var
  Index: integer;
begin
  Upload := Default(TWebUIUpload);
  FLock.Enter;
  try
    Index := IndexOfWaiting(Id);
    Result := Index >= 0;
    if not Result then exit;
    Upload := FWaiting[Index];
    RemoveWaitingAt(Index);
  finally
    FLock.Leave;
  end;
end;

function TWebUIUploadStore.Discard(const Id: string): boolean;
var
  Upload: TWebUIUpload;
begin
  Result := Take(Id, Upload);
  if Result then SysUtils.DeleteFile(Upload.FileName);
end;

function TWebUIUploadStore.WaitingCount(): integer;
begin
  FLock.Enter;
  try
    Result := Length(FWaiting);
  finally
    FLock.Leave;
  end;
end;

{ TWebUIUploadsFeature }

constructor TWebUIUploadsFeature.Create(AStore: TWebUIUploadStore);
begin
  inherited Create;
  FStore := AStore;
  FTransferSlots := TWebUIBodySlots.Create(1);
  FBodyTimeMs := csWebUIUploadBodyTimeMs;
end;

destructor TWebUIUploadsFeature.Destroy;
begin
  FTransferSlots.Free;
  inherited Destroy;
end;

procedure TWebUIUploadsFeature.RegisterRoutes();
var
  Rule: TWebUIBodyRule;
  TimeText: string;
begin
  Rule := Default(TWebUIBodyRule);
  Rule.MaxBodyBytes := csWebUIMaxUploadBytes;
  Rule.MaxBodyMs := FBodyTimeMs;
  // Neither is a type a form or a request without a CORS preflight can send.
  Rule.ContentTypePrefixes := ['application/octet-stream', 'image/'];
  Rule.ContentTypeText := 'application/octet-stream or an image/ type';
  Rule.WrongTypeText := 'The image was sent in a form this program does not' +
    ' take. Reload the page, then send the image again.';
  Rule.IsBinary := true;
  Rule.Slots := FTransferSlots;
  Rule.IncompleteText := 'The image did not arrive completely. Check the' +
    ' connection, then send the image again.';
  if FBodyTimeMs >= 60 * 1000 then
    TimeText := IntToStr(FBodyTimeMs div (60 * 1000)) + ' minutes'
  else
    TimeText := IntToStr(Max(1, FBodyTimeMs div 1000)) + ' seconds';
  Rule.TooSlowText := 'The image took longer than ' + TimeText + ' to arrive.' +
    ' Choose a smaller image, or check the connection, then send it again.';
  Rule.TooLargeText := SysUtils.Format('This file is larger than %d MB.' +
    ' Choose a smaller image, for example one saved as JPEG.',
    [csWebUIMaxUploadBytes div (1024 * 1024)]);
  Rule.BusyText := 'Another image is being received. Wait until it has' +
    ' arrived, then send this one again.';
  Handler.AddRoute('POST', csWebUIUploadsPath, @HandleUpload, Rule);
end;

procedure TWebUIUploadsFeature.HandleUpload(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Body: TMemoryStream;
  Upload: TWebUIUpload;
begin
  Body := nil;
  if ARequest is TWebUIConnectionRequest then
    Body := TWebUIConnectionRequest(ARequest).Body;
  if (Body = nil) or (Body.Size = 0) then
  begin
    SendError(AResponse, 400, 'The request held no image. Choose an image' +
      ' file, then send it again.', 'upload_empty');
    exit;
  end;
  try
    Upload := FStore.Add(Body, csWebUIMaxUploadSide, csWebUIMaxUploadPixels);
  except
    on E: EWebUIImageRefused do
    begin
      SendError(AResponse, 400, E.Message, E.Code);
      exit;
    end;
    on E: EWebUIUploadSaveError do
    begin
      SendError(AResponse, 500, E.Message, 'upload_not_saved');
      exit;
    end;
  end;
  SendJSONWithTime(AResponse, 200, 'upload', UploadJSON(Upload));
end;

const
  csUploadNotHereText = 'This image is no longer on this computer. Choose' +
    ' the image again.';
  csOutputDeletedText = 'This image was deleted. Choose another image.';
  csSourceFileField = '_source_file';
  csSourceIsUploadField = '_source_is_upload';
  csImageSourceKinds: array[0..1] of string = ('image', 'upscale');

// image_too_large for a Width x Height beyond the upload limits; true when it fits.
function CheckImageSourceSize(Width, Height: int64; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  try
    CheckImageSize(Width, Height, csWebUIMaxUploadSide, csWebUIMaxUploadPixels);
  except
    on E: EWebUIImageRefused do
      Exit(WebUIRefuse(400, 'image_too_large', E.Message, Status, ErrorCode,
        ErrorText));
  end;
  Result := true;
end;

function CheckImageSourceRequest(RequestObject: TJSONObject;
  Outputs: TWebUIOutputStore; Uploads: TWebUIUploadStore; const ActionWord,
  ButtonName: string; Settings: TJSONObject; out Source: TWebUIImageSource;
  out Width, Height: int64; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  UploadNode, OutputNode, NameNode, KindNode, IdNode: TJSONData;
  Item, SourceObject: TJSONObject;
  Upload: TWebUIUpload;
  Kind, Id: string;
begin
  Source := Default(TWebUIImageSource);
  Width := 0;
  Height := 0;
  NameNode := FindRequestValue(RequestObject, 'name');
  if (NameNode <> nil) and not ((NameNode is TJSONString) and
    IsWebUIDisplayText(NameNode.AsString, csWebUIImageSourceMaxNameChars)) then
    Exit(WebUIRefuse(400, 'name_invalid', Format('"name" must be the name of' +
      ' the image: 1 to %d characters, with no line breaks, control characters' +
      ' or text-direction marks. Choose the image again.',
      [csWebUIImageSourceMaxNameChars]), Status, ErrorCode, ErrorText));
  UploadNode := FindRequestValue(RequestObject, 'upload');
  OutputNode := FindRequestValue(RequestObject, 'output');
  if (UploadNode = nil) = (OutputNode = nil) then
    Exit(WebUIRefuse(400, 'source_missing', Format('Give the image to %s:' +
      ' either "upload" (an image you sent) or "output" (an image made here),' +
      ' not both. Choose an image, then press %s.', [ActionWord, ButtonName]),
      Status, ErrorCode, ErrorText));
  if OutputNode <> nil then
  begin
    KindNode := nil;
    IdNode := nil;
    if OutputNode is TJSONObject then
    begin
      KindNode := TJSONObject(OutputNode).Find('kind');
      IdNode := TJSONObject(OutputNode).Find('id');
    end;
    if not ((KindNode is TJSONString) and (IdNode is TJSONString) and
      IsStringInList(KindNode.AsString, csImageSourceKinds) and
      IsWebUIOutputId(IdNode.AsString)) then
      Exit(WebUIRefuse(400, 'source_invalid', '"output" must be {"kind":' +
        ' "image" or "upscale", "id": "<output id>"}. Choose the image' +
        ' again.', Status, ErrorCode, ErrorText));
    Kind := KindNode.AsString;
    Id := IdNode.AsString;
    Item := Outputs.ItemJSON(Kind, Id);
    if Item = nil then
      Exit(WebUIRefuse(404, 'source_unknown', csOutputDeletedText, Status,
        ErrorCode, ErrorText));
    try
      Source.FileName := Outputs.KindDir(Kind) + Item.Get('file', '');
    finally
      Item.Free;
    end;
    if not ReadPNGSize(Source.FileName, Width, Height) then
      Exit(WebUIRefuse(404, 'source_unknown', csOutputDeletedText, Status,
        ErrorCode, ErrorText));
    if not CheckImageSourceSize(Width, Height, Status, ErrorCode, ErrorText) then
      Exit(false);
    SourceObject := TJSONObject.Create(['kind', Kind, 'id', Id]);
  end
  else
  begin
    if not (UploadNode is TJSONString) then
      Exit(WebUIRefuse(400, 'source_invalid', '"upload" must be the id that' +
        ' POST /api/uploads gave. Choose the image again.', Status, ErrorCode,
        ErrorText));
    // Last: from here the request owns the upload and deletes it on refusal.
    if not Uploads.Take(UploadNode.AsString, Upload) then
      Exit(WebUIRefuse(404, 'upload_unknown', csUploadNotHereText, Status,
        ErrorCode, ErrorText));
    Source.FileName := Upload.FileName;
    Source.IsUpload := true;
    Width := Upload.Width;
    Height := Upload.Height;
    if not CheckImageSourceSize(Width, Height, Status, ErrorCode, ErrorText) then
    begin
      DeleteImageSourceUpload(Source);
      Exit(false);
    end;
    SourceObject := TJSONObject.Create(['kind', 'upload']);
    if NameNode <> nil then SourceObject.Add('name', Trim(NameNode.AsString));
  end;
  Settings.Add('source', SourceObject);
  Settings.Add(csSourceFileField, Source.FileName);
  Settings.Add(csSourceIsUploadField, Source.IsUpload);
  Result := true;
end;

function TakeImageSourceSettings(Settings: TJSONObject): TWebUIImageSource;
begin
  Result := Default(TWebUIImageSource);
  if Settings = nil then exit;
  Result.FileName := Settings.Get(csSourceFileField, '');
  Result.IsUpload := Settings.Get(csSourceIsUploadField, false);
  Settings.Delete(csSourceFileField);
  Settings.Delete(csSourceIsUploadField);
end;

procedure DeleteImageSourceUpload(const Source: TWebUIImageSource);
begin
  if Source.IsUpload and (Source.FileName <> '') and FileExists(Source.FileName)
  then
    DeleteFile(Source.FileName);
end;

// Raises the "image is gone" sentence of an upload or of an output.
procedure RaiseImageSourceGone(const Source: TWebUIImageSource);
begin
  if Source.IsUpload then raise EWebUIOutputError.Create(csUploadNotHereText);
  raise EWebUIOutputError.Create(csOutputDeletedText);
end;

// Copies Source to Dest (both closed), replacing Dest.
procedure CopyWholeFile(const Source, Dest: string);
var
  SourceStream, DestStream: TFileStream;
begin
  SourceStream := TFileStream.Create(Source, fmOpenRead or fmShareDenyWrite);
  try
    DestStream := TFileStream.Create(Dest, fmCreate);
    try
      DestStream.CopyFrom(SourceStream, 0);
    finally
      DestStream.Free;
    end;
  finally
    SourceStream.Free;
  end;
end;

procedure ReadImageSource(const Source: TWebUIImageSource; Image: TNNetVolume;
  const InputName: string);
var
  IsRead: boolean;
begin
  if not FileExists(Source.FileName) then RaiseImageSourceGone(Source);
  // A server-written PNG (the upload store's or an output's), read before
  // it moves to a .tmp name the readers do not know.
  try
    IsRead := LoadImageFromFileIntoVolume(Source.FileName, Image, true);
  except
    on E: EOutOfMemory do raise;
    on E: Exception do IsRead := false;
  end;
  if not IsRead then
  begin
    if not FileExists(Source.FileName) then RaiseImageSourceGone(Source);
    raise EWebUIOutputError.Create('This image could not be read. Choose' +
      ' another image, or save this one again as PNG or JPEG.');
  end;
  // The input stays beside the output: the upload moves, an output is copied.
  if not (Source.IsUpload and RenameFile(Source.FileName, InputName)) then
    try
      CopyWholeFile(Source.FileName, InputName);
    except
      on E: EFOpenError do RaiseImageSourceGone(Source);
    end;
  try
    CheckImageSize(Image.SizeX, Image.SizeY, csWebUIMaxUploadSide,
      csWebUIMaxUploadPixels);
  except
    on E: EWebUIImageRefused do raise EWebUIOutputError.Create(E.Message);
  end;
end;

end.
