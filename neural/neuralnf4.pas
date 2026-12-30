unit neuralnf4;
// Decode of bitsandbytes 4-bit weights (NF4 and FP4, single and double
// quantization) into FP32, the format of `bnb-4bit` HF checkpoints
// (Linear4bit, e.g. a 4-bit Llama/Qwen):
//
//   - The weight matrix, flattened row-major, is split into BLOCKS (64 elements
//     in bitsandbytes). Each block shares one FP32 `absmax` scale. The 4-bit
//     code indexes a 16-value codebook (NF4: standard-normal quantiles, code 7
//     is exactly 0.0; FP4: a 4-bit float table); checkpoints ship it as the
//     `quant_map` tensor, so DequantizeBnb4bit takes the codebook as a pointer.
//
//       Decoded element = codebook[code] * absmax[element div BlockSize].
//
//   - Two codes per byte, HIGH nibble FIRST: for packed byte B, element 2*i
//     comes from (B shr 4) and element 2*i+1 from (B and $0F) (bitsandbytes'
//     kDequantizeBlockwise order; the OPPOSITE of MXFP4, whose low nibble is
//     the even element).
//
//   - With double quantization the absmax values are themselves U8 codes:
//     DecodeBnbNestedAbsmax turns them into FP32 with the nested codebook, one
//     nested absmax per NestedBlockSize blocks and a constant offset.
//
// DequantizeNF4 is the whole-tensor decode with the built-in NF4 codebook.
// TNNetBnb4bitReader serves the quantized linears of a bitsandbytes 4-bit
// safetensors checkpoint as FP32 [out, in] tensors.
// tools/make_pico_bnb_fixture.py holds the numpy reference (`decode_bnb4bit`)
// and writes the bitsandbytes fixtures the TestBnb* tests read.
//
// This unit is coded by Claude (AI).
{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, neuralvolume, neuralsafetensors;

const
  // Default NF4 block size in bitsandbytes (elements sharing one absmax).
  NF4_DEFAULT_BLOCKSIZE = 64;

type
  // An ESafeTensorsError, so importer handlers of reader errors catch it.
  ENF4Error = class(ESafeTensorsError);

  // One quantized linear of a TNNetBnb4bitReader: its codebook, block layout
  // and the sibling tensors its decode reads.
  TBnb4bitLinear = record
    // The code tensor's shard and DataBegin: renames and list compaction
    // leave both unchanged, so they find this record from FTensors.
    CodeShard: integer;
    CodeDataBegin: Int64;
    BlockSize: Int64;
    Codebook: array[0..15] of single;
    Absmax: TSafeTensorInfo;  // F32 scales, or U8 codes with double quantization
    IsDoubleQuantized: boolean;
    NestedBlockSize: Int64;
    NestedOffset: single;
    NestedQuantMap: array[0..255] of single;
    NestedAbsmax: array of single;
  end;

  { TNNetBnb4bitReader }
  // A safetensors reader (single file or sharded index) for checkpoints a
  // bitsandbytes 4-bit save_pretrained wrote. Each quantized linear X reports
  // dtype 'NF4' or 'FP4' and the shape [out, in] of X.quant_state, and loads
  // as FP32 (whole or by rows); its sibling tensors (X.absmax, X.quant_map,
  // X.quant_state.*, X.nested_*) leave the tensor list. Other tensors load
  // through TNNetSafeTensorsReader. Raises ENF4Error on an inconsistent file.
  TNNetBnb4bitReader = class(TNNetSafeTensorsReader)
  private
    FLinears: array of TBnb4bitLinear;
    // FLinears index of the quantized linear pName; -1 for any other name.
    function FindLinear(const pName: string): integer;
    // Validates the quantized linear pName and its sibling tensors, appends
    // its FLinears record and adds the sibling names to SiblingNames.
    procedure AddLinear(const pName, pQuantStateName, pQuantType: string;
      SiblingNames: TStringList);
    // Decodes elements FirstElement.. of FLinears[LinearIdx] into Dest[0..],
    // reading code bytes and absmax blocks in chunks of NeuralLoaderStageBytes.
    procedure DecodeElementRange(LinearIdx: integer; const CodeInfo:
      TSafeTensorInfo; FirstElement, NumElements: Int64; Dest: PSingle);
  public
    constructor Create(const pFileName: string);
    function QuantizedTensorCount: integer;
    // True when pName is a quantized linear whose absmax is itself quantized.
    function IsDoubleQuantized(const pName: string): boolean;
    procedure LoadTensorFlat(const pName: string;
      Dest: TNNetVolume); override;
    function CanStreamTensorRows(const pName: string): boolean; override;
    procedure LoadTensorRowsFlat(const pName: string;
      FirstRow, RowCount, RowSize: integer; Dest: TNNetVolume); override;
    // Raises for a quantized linear: its stored bytes are packed codes, not
    // the [out, in] values its shape states.
    procedure LoadTensorRawBytes(const pName: string;
      out Dest: TBytes); override;
  end;

// True for the dtypes TNNetBnb4bitReader reports for a quantized linear.
function IsBnb4bitDType(const DType: string): boolean;

// True when TensorName is X.quant_state.bitsandbytes__nf4 or __fp4, the tensor
// every quantized linear X of a bnb 4-bit file has; returns X and 'nf4'/'fp4'.
function SplitBnb4bitQuantStateName(const TensorName: string;
  out LinearName, QuantType: string): boolean;

// The 16-level NF4 codebook value for a raw 4-bit nibble (index 0..15).
function NF4Code(Nibble: byte): single;

// Decodes elements FirstElement..FirstElement+NumElements-1 into Dest[0..];
// Codes and Absmax point at the byte and the FP32 block scale of FirstElement.
procedure DequantizeBnb4bit(Codes: PByte; Codebook, Absmax: PSingle;
  FirstElement, NumElements: Int64; Dest: PSingle; BlockSize: Int64);

// FP32 absmax of blocks FirstBlock..FirstBlock+NumBlocks-1 into Dest[0..]; the
// pointers hold block FirstBlock's U8 code and its nested absmax.
procedure DecodeBnbNestedAbsmax(AbsmaxCodes: PByte;
  NestedQuantMap, NestedAbsmax: PSingle; FirstBlock, NumBlocks,
  NestedBlockSize: Int64; NestedOffset: single; Dest: PSingle);

// Decodes a whole NF4 weight of NumElements (Codes: ceil(NumElements/2) bytes,
// Absmax: one FP32 scale per block) into Dest. Raises ENF4Error on bad input.
procedure DequantizeNF4(const Codes: PByte; const Absmax: PSingle;
  NumElements: Int64; Dest: PSingle; BlockSize: Int64 = NF4_DEFAULT_BLOCKSIZE);

implementation

uses
  fpjson, jsonparser;

const
  // bitsandbytes NF4 codebook (functional.py create_normal_map, quant_type
  // "nf4"). 16 ascending nonlinear levels; index 7 is exactly 0.0.
  cNF4Code: array[0..15] of single = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
     0.0,
     0.07958029955625534,
     0.16093020141124725,
     0.24611230194568634,
     0.33791524171829224,
     0.44070982933044434,
     0.5626170039176941,
     0.7229568362236023,
     1.0
  );

function NF4Code(Nibble: byte): single;
begin
  Result := cNF4Code[Nibble and $0F];
end;

procedure DequantizeBnb4bit(Codes: PByte; Codebook, Absmax: PSingle;
  FirstElement, NumElements: Int64; Dest: PSingle; BlockSize: Int64);
var
  Element, BlockEnd, PairEnd, LastElement, FirstByte: Int64;
  PackedByte: byte;
  ScaleVal: single;
  SrcByte: PByte;
  DestElement: PSingle;
begin
  if (Codes = nil) or (Codebook = nil) or (Absmax = nil) or (Dest = nil) then
    raise ENF4Error.Create('DequantizeBnb4bit: nil pointer.');
  if (FirstElement < 0) or (NumElements <= 0) then
    raise ENF4Error.Create('DequantizeBnb4bit: FirstElement must be >= 0 ' +
      'and NumElements positive.');
  if BlockSize <= 0 then
    raise ENF4Error.Create('DequantizeBnb4bit: BlockSize must be positive.');
  LastElement := FirstElement + NumElements - 1;
  FirstByte := FirstElement shr 1;
  DestElement := Dest;
  // Block-outer: the absmax scale is block-invariant, so load it once per block
  // instead of an Int64 divide (Element div BlockSize) per element.
  Element := FirstElement;
  BlockEnd := (FirstElement div BlockSize) * BlockSize + BlockSize - 1;
  while Element <= LastElement do
  begin
    ScaleVal := Absmax^;
    if BlockEnd > LastElement then BlockEnd := LastElement;
    // Re-derived per block, so a block starting on a LOW nibble (odd BlockSize
    // or an odd FirstElement) still addresses the right byte.
    SrcByte := Codes + ((Element shr 1) - FirstByte);
    if (Element and 1) = 1 then
    begin
      DestElement^ := Codebook[SrcByte^ and $0F] * ScaleVal;
      Inc(DestElement);
      Inc(SrcByte);
      Inc(Element);
    end;
    // Two elements per byte, HIGH nibble first: one load feeds both.
    PairEnd := BlockEnd - 1;
    while Element <= PairEnd do
    begin
      PackedByte := SrcByte^;
      DestElement[0] := Codebook[PackedByte shr 4] * ScaleVal;
      DestElement[1] := Codebook[PackedByte and $0F] * ScaleVal;
      Inc(DestElement, 2);
      Inc(SrcByte);
      Inc(Element, 2);
    end;
    // Tail: a lone even element (odd span or the range ends inside a byte).
    if Element <= BlockEnd then
    begin
      DestElement^ := Codebook[SrcByte^ shr 4] * ScaleVal;
      Inc(DestElement);
      Inc(Element);
    end;
    Inc(Absmax);
    BlockEnd := Element + BlockSize - 1;
  end;
end;

procedure DecodeBnbNestedAbsmax(AbsmaxCodes: PByte;
  NestedQuantMap, NestedAbsmax: PSingle; FirstBlock, NumBlocks,
  NestedBlockSize: Int64; NestedOffset: single; Dest: PSingle);
var
  BlockIdx, FirstNested: Int64;
  Scaled: single;
begin
  if (AbsmaxCodes = nil) or (NestedQuantMap = nil) or (NestedAbsmax = nil) or
    (Dest = nil) then
    raise ENF4Error.Create('DecodeBnbNestedAbsmax: nil pointer.');
  if (FirstBlock < 0) or (NumBlocks <= 0) or (NestedBlockSize <= 0) then
    raise ENF4Error.Create('DecodeBnbNestedAbsmax: FirstBlock must be >= 0, ' +
      'NumBlocks and NestedBlockSize positive.');
  FirstNested := FirstBlock div NestedBlockSize;
  for BlockIdx := 0 to NumBlocks - 1 do
  begin
    // Product rounded to FP32 before the offset, as bitsandbytes computes it.
    Scaled := NestedQuantMap[AbsmaxCodes[BlockIdx]] *
      NestedAbsmax[(FirstBlock + BlockIdx) div NestedBlockSize - FirstNested];
    Dest[BlockIdx] := Scaled + NestedOffset;
  end;
end;

procedure DequantizeNF4(const Codes: PByte; const Absmax: PSingle;
  NumElements: Int64; Dest: PSingle; BlockSize: Int64 = NF4_DEFAULT_BLOCKSIZE);
begin
  DequantizeBnb4bit(Codes, @cNF4Code[0], Absmax, 0, NumElements, Dest,
    BlockSize);
end;

function IsBnb4bitDType(const DType: string): boolean;
begin
  Result := (DType = 'NF4') or (DType = 'FP4');
end;

const
  cBnbQuantStateMarker = '.quant_state.bitsandbytes__';
  cBnbNestedQuantMapSize = 256;

function SplitBnb4bitQuantStateName(const TensorName: string;
  out LinearName, QuantType: string): boolean;
var
  MarkerPos: integer;
begin
  MarkerPos := Pos(cBnbQuantStateMarker, TensorName);
  LinearName := Copy(TensorName, 1, MarkerPos - 1);
  QuantType := Copy(TensorName, MarkerPos + Length(cBnbQuantStateMarker),
    MaxInt);
  Result := (MarkerPos > 0) and ((QuantType = 'nf4') or (QuantType = 'fp4'));
end;

{ TNNetBnb4bitReader }

constructor TNNetBnb4bitReader.Create(const pFileName: string);
var
  SiblingNames: TStringList;
  TensorIdx, WriteIdx, TensorsHi: integer;
  QuantStateName, LinearName, QuantType: string;
begin
  inherited Create(pFileName);
  SiblingNames := TStringList.Create;
  try
    SiblingNames.Sorted := true;
    SiblingNames.Duplicates := dupIgnore;
    TensorsHi := High(FTensors);
    for TensorIdx := 0 to TensorsHi do
    begin
      QuantStateName := FTensors[TensorIdx].Name;
      if SplitBnb4bitQuantStateName(QuantStateName, LinearName, QuantType) then
        AddLinear(LinearName, QuantStateName, QuantType, SiblingNames);
    end;
    if SiblingNames.Count = 0 then exit;
    WriteIdx := 0;
    for TensorIdx := 0 to TensorsHi do
    begin
      if SiblingNames.IndexOf(FTensors[TensorIdx].Name) >= 0 then continue;
      if WriteIdx <> TensorIdx then FTensors[WriteIdx] := FTensors[TensorIdx];
      Inc(WriteIdx);
    end;
    SetLength(FTensors, WriteIdx);
    InvalidateTensorIndex;
  finally
    SiblingNames.Free;
  end;
end;

procedure TNNetBnb4bitReader.AddLinear(const pName, pQuantStateName,
  pQuantType: string; SiblingNames: TStringList);
var
  QuantStateJson: TJSONData;
  QuantState: TJSONObject;
  ShapeArr: TJSONArray;
  QuantStateBytes: TBytes;
  QuantStateText: string;
  Linear: TBnb4bitLinear;
  CodeInfo: TSafeTensorInfo;
  OutDim, InDim, ElementTotal, BlockCount: Int64;
  CodeIdx: integer;

  // Info of the sibling tensor pName + Suffix; raises unless it is DType with
  // ExpectedCount elements stored in ExpectedCount * ByteSize bytes.
  function SiblingInfo(const Suffix, DType: string; ByteSize: integer;
    ExpectedCount: Int64): TSafeTensorInfo;
  var
    SiblingIdx, DimIdx: integer;
    Found: Int64;
  begin
    SiblingIdx := FindTensor(pName + Suffix);
    if SiblingIdx < 0 then
      raise ENF4Error.CreateFmt('bnb 4-bit: tensor "%s%s" of the quantized ' +
        'linear "%s" is missing: %s', [pName, Suffix, pName, FFileName]);
    Result := FTensors[SiblingIdx];
    Found := 1;
    for DimIdx := 0 to High(Result.Shape) do
      Found := Found * Result.Shape[DimIdx];
    if (Result.DType <> DType) or (Found <> ExpectedCount) or
       (Result.DataEnd - Result.DataBegin <> ExpectedCount * ByteSize) then
      raise ENF4Error.CreateFmt('bnb 4-bit: tensor "%s" must be %s with %d ' +
        'elements, found %s %s in %d bytes: %s', [Result.Name, DType,
        ExpectedCount, Result.DType, ShapeAsString(Result.Name),
        Result.DataEnd - Result.DataBegin, FFileName]);
    if Suffix <> '' then SiblingNames.Add(Result.Name);
  end;

  function JsonPositiveInt(const Key: string): Int64;
  var
    Value: TJSONData;
  begin
    Value := QuantState.Find(Key);
    if (Value = nil) or (Value.JSONType <> jtNumber) or (Value.AsInt64 <= 0) then
      raise ENF4Error.CreateFmt('bnb 4-bit: "%s" needs a positive integer ' +
        '"%s": %s', [pQuantStateName, Key, FFileName]);
    Result := Value.AsInt64;
  end;

  procedure ReadFloats(const Info: TSafeTensorInfo; Count: integer;
    Dest: PSingle);
  begin
    ReadTensorBytes(Info, 0, Int64(Count) * SizeOf(single), Dest);
  end;

begin
  Linear := Default(TBnb4bitLinear);
  inherited LoadTensorRawBytes(pQuantStateName, QuantStateBytes);
  SetString(QuantStateText, PAnsiChar(QuantStateBytes),
    Length(QuantStateBytes));
  RaiseIfJSONNestsTooDeep(QuantStateText, pQuantStateName + ' in ' + FFileName,
    ENF4Error);
  try
    QuantStateJson := GetJSON(QuantStateText);
  except
    on E: Exception do
      raise ENF4Error.CreateFmt('bnb 4-bit: "%s" is not valid JSON (%s): %s',
        [pQuantStateName, E.Message, FFileName]);
  end;
  try
    if not (QuantStateJson is TJSONObject) then
      raise ENF4Error.CreateFmt('bnb 4-bit: "%s" is not a JSON object: %s',
        [pQuantStateName, FFileName]);
    QuantState := TJSONObject(QuantStateJson);
    if QuantState.Get('quant_type', '') <> pQuantType then
      raise ENF4Error.CreateFmt('bnb 4-bit: "%s" states quant_type "%s", ' +
        'expected "%s": %s', [pQuantStateName, QuantState.Get('quant_type', ''),
        pQuantType, FFileName]);
    ShapeArr := TJSONArray(QuantState.Find('shape', jtArray));
    if (ShapeArr = nil) or (ShapeArr.Count <> 2) or
       (ShapeArr.Items[0].JSONType <> jtNumber) or
       (ShapeArr.Items[1].JSONType <> jtNumber) or
       (ShapeArr.Items[0].AsInt64 <= 0) or (ShapeArr.Items[1].AsInt64 <= 0) then
      raise ENF4Error.CreateFmt('bnb 4-bit: "%s" needs a "shape" of two ' +
        'positive integers [out, in]: %s', [pQuantStateName, FFileName]);
    OutDim := ShapeArr.Items[0].AsInt64;
    InDim := ShapeArr.Items[1].AsInt64;
    ElementTotal := OutDim * InDim;
    Linear.BlockSize := JsonPositiveInt('blocksize');
    BlockCount := (ElementTotal + Linear.BlockSize - 1) div Linear.BlockSize;
    Linear.IsDoubleQuantized := QuantState.Find('nested_blocksize') <> nil;
    if Linear.IsDoubleQuantized then
    begin
      Linear.NestedBlockSize := JsonPositiveInt('nested_blocksize');
      if (QuantState.Find('nested_offset') = nil) or
         (QuantState.Find('nested_offset').JSONType <> jtNumber) then
        raise ENF4Error.CreateFmt('bnb 4-bit: "%s" needs a number ' +
          '"nested_offset": %s', [pQuantStateName, FFileName]);
      Linear.NestedOffset := QuantState.Find('nested_offset').AsFloat;
    end;
  finally
    QuantStateJson.Free;
  end;
  SiblingNames.Add(pQuantStateName);
  CodeInfo := SiblingInfo('', 'U8', 1, (ElementTotal + 1) div 2);
  Linear.CodeShard := CodeInfo.Shard;
  Linear.CodeDataBegin := CodeInfo.DataBegin;
  ReadFloats(SiblingInfo('.quant_map', 'F32', SizeOf(single), 16), 16,
    @Linear.Codebook[0]);
  if Linear.IsDoubleQuantized then
  begin
    Linear.Absmax := SiblingInfo('.absmax', 'U8', 1, BlockCount);
    ReadFloats(SiblingInfo('.nested_quant_map', 'F32', SizeOf(single),
      cBnbNestedQuantMapSize), cBnbNestedQuantMapSize,
      @Linear.NestedQuantMap[0]);
    SetLength(Linear.NestedAbsmax, (BlockCount + Linear.NestedBlockSize - 1) div
      Linear.NestedBlockSize);
    ReadFloats(SiblingInfo('.nested_absmax', 'F32', SizeOf(single),
      Length(Linear.NestedAbsmax)), Length(Linear.NestedAbsmax),
      @Linear.NestedAbsmax[0]);
  end
  else
  begin
    Linear.Absmax := SiblingInfo('.absmax', 'F32', SizeOf(single), BlockCount);
    if HasTensor(pName + '.nested_absmax') or
       HasTensor(pName + '.nested_quant_map') then
      raise ENF4Error.CreateFmt('bnb 4-bit: "%s" has nested absmax tensors ' +
        'but "%s" states no double quantization: %s', [pName, pQuantStateName,
        FFileName]);
  end;
  CodeIdx := FindTensor(pName);
  FTensors[CodeIdx].DType := UpperCase(pQuantType);
  SetLength(FTensors[CodeIdx].Shape, 2);
  FTensors[CodeIdx].Shape[0] := OutDim;
  FTensors[CodeIdx].Shape[1] := InDim;
  SetLength(FLinears, Length(FLinears) + 1);
  FLinears[High(FLinears)] := Linear;
end;

function TNNetBnb4bitReader.FindLinear(const pName: string): integer;
var
  TensorIdx, LinearIdx: integer;
begin
  Result := -1;
  TensorIdx := FindTensor(pName);
  if (TensorIdx < 0) or not IsBnb4bitDType(FTensors[TensorIdx].DType) then
    exit;
  for LinearIdx := 0 to High(FLinears) do
    if (FLinears[LinearIdx].CodeShard = FTensors[TensorIdx].Shard) and
       (FLinears[LinearIdx].CodeDataBegin = FTensors[TensorIdx].DataBegin) then
      exit(LinearIdx);
end;

function TNNetBnb4bitReader.QuantizedTensorCount: integer;
begin
  Result := Length(FLinears);
end;

function TNNetBnb4bitReader.IsDoubleQuantized(const pName: string): boolean;
var
  LinearIdx: integer;
begin
  LinearIdx := FindLinear(pName);
  Result := (LinearIdx >= 0) and FLinears[LinearIdx].IsDoubleQuantized;
end;

procedure TNNetBnb4bitReader.DecodeElementRange(LinearIdx: integer;
  const CodeInfo: TSafeTensorInfo; FirstElement, NumElements: Int64;
  Dest: PSingle);
var
  Codes, AbsmaxCodes: TBytes;
  AbsmaxValues: array of single;
  ChunkElements, ChunkFirst, ChunkCount, ChunkLast, FirstByte, FirstBlock,
    BlockCount, Done: Int64;
begin
  // One code byte holds two elements, so a chunk reads at most
  // NeuralLoaderStageBytes + 1 code bytes (the + 1 when it starts odd).
  ChunkElements := Int64(NeuralLoaderStageBytes) * 2;
  if ChunkElements > NumElements then ChunkElements := NumElements;
  if ChunkElements < 1 then ChunkElements := 1;
  with FLinears[LinearIdx] do
  begin
    SetLength(Codes, ChunkElements div 2 + 1);
    SetLength(AbsmaxValues, ChunkElements div BlockSize + 2);
    if IsDoubleQuantized then SetLength(AbsmaxCodes, Length(AbsmaxValues));
    Done := 0;
    while Done < NumElements do
    begin
      ChunkFirst := FirstElement + Done;
      ChunkCount := NumElements - Done;
      if ChunkCount > ChunkElements then ChunkCount := ChunkElements;
      ChunkLast := ChunkFirst + ChunkCount - 1;
      FirstByte := ChunkFirst shr 1;
      FirstBlock := ChunkFirst div BlockSize;
      BlockCount := ChunkLast div BlockSize - FirstBlock + 1;
      ReadTensorBytes(CodeInfo, FirstByte, (ChunkLast shr 1) - FirstByte + 1,
        @Codes[0]);
      if IsDoubleQuantized then
      begin
        ReadTensorBytes(Absmax, FirstBlock, BlockCount, @AbsmaxCodes[0]);
        DecodeBnbNestedAbsmax(@AbsmaxCodes[0], @NestedQuantMap[0],
          @NestedAbsmax[FirstBlock div NestedBlockSize], FirstBlock,
          BlockCount, NestedBlockSize, NestedOffset, @AbsmaxValues[0]);
      end
      else
        ReadTensorBytes(Absmax, FirstBlock * SizeOf(single),
          BlockCount * SizeOf(single), @AbsmaxValues[0]);
      DequantizeBnb4bit(@Codes[0], @Codebook[0], @AbsmaxValues[0], ChunkFirst,
        ChunkCount, Dest + Done, BlockSize);
      Inc(Done, ChunkCount);
    end;
  end;
end;

procedure TNNetBnb4bitReader.LoadTensorFlat(const pName: string;
  Dest: TNNetVolume);
begin
  if FindLinear(pName) < 0 then
    inherited LoadTensorFlat(pName, Dest)
  else
    LoadTensorRowsFlat(pName, 0, DimSize(pName, 0), DimSize(pName, 1), Dest);
end;

function TNNetBnb4bitReader.CanStreamTensorRows(const pName: string): boolean;
begin
  Result := (FindLinear(pName) >= 0) or inherited CanStreamTensorRows(pName);
end;

procedure TNNetBnb4bitReader.LoadTensorRowsFlat(const pName: string;
  FirstRow, RowCount, RowSize: integer; Dest: TNNetVolume);
var
  LinearIdx, NumElements: integer;
begin
  LinearIdx := FindLinear(pName);
  if LinearIdx < 0 then
  begin
    inherited LoadTensorRowsFlat(pName, FirstRow, RowCount, RowSize, Dest);
    exit;
  end;
  NumElements := RowRangeElementCount(pName, FirstRow, RowCount, RowSize);
  Dest.ReSize(NumElements, 1, 1);
  DecodeElementRange(LinearIdx, GetInfo(pName), Int64(FirstRow) * RowSize,
    NumElements, PSingle(@Dest.FData[0]));
end;

procedure TNNetBnb4bitReader.LoadTensorRawBytes(const pName: string;
  out Dest: TBytes);
begin
  if FindLinear(pName) >= 0 then
    raise ENF4Error.CreateFmt('bnb 4-bit: "%s" is a quantized linear; its ' +
      'stored bytes are packed 4-bit codes, not the %s values its shape ' +
      'states: %s', [pName, ShapeAsString(pName), FFileName]);
  inherited LoadTensorRawBytes(pName, Dest);
end;

end.
