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
// tools/make_pico_bnb_fixture.py holds the numpy reference (`decode_bnb4bit`)
// and writes the bitsandbytes fixtures the TestBnb* tests read.
//
// This unit is coded by Claude (AI).
{$mode objfpc}{$H+}

interface

uses
  SysUtils;

const
  // Default NF4 block size in bitsandbytes (elements sharing one absmax).
  NF4_DEFAULT_BLOCKSIZE = 64;

type
  ENF4Error = class(Exception);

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

end.
