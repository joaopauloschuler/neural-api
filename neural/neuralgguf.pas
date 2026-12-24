unit neuralgguf;
// Pure-Pascal reader for the GGUF checkpoint format (llama.cpp / ggml -
// https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), the other
// de-facto LLM checkpoint container next to safetensors. GGUF ships typed
// metadata key/value pairs (the config travels INSIDE the file - no
// config.json) and, crucially, PRE-quantized tensor data.
//
// File layout (v2/v3, little-endian):
//   u32 magic 'GGUF', u32 version, u64 tensor_count, u64 metadata_kv_count
//   metadata_kv_count KV pairs: string key (u64 length + bytes), u32 value
//     type, value. Types: u8/i8/u16/i16/u32/i32/f32/bool/string/array/
//     u64/i64/f64; array = u32 element type + u64 count + packed elements.
//   tensor_count tensor infos: string name, u32 n_dims, u64 dims[n_dims]
//     (ggml order: dims[0] is the FASTEST-varying/contiguous axis, so an
//     HF row-major [out, in] matrix appears as dims [in, out]), u32 ggml
//     type, u64 offset (relative to the data section, aligned).
//   padding to general.alignment (default 32), then the tensor data blob.
//
// The reader subclasses TNNetSafeTensorsReader (the TNNetTorchBinReader
// pattern) and populates the same tensor table with the dims REVERSED into
// row-major order, so the whole public API - HasTensor/DimCount/DimSize/
// ShapeAsString/LoadTensorFlat/... - matches the safetensors reader and a
// [out, in] nn.Linear matrix reports the same shape from either format.
// LoadTensorFlat is overridden to decode the ggml dtypes:
//   F32  (type id 0) - native singles;
//   F16  (type id 1) - via neuralsafetensors.DecodeF16;
//   Q8_0 (type id 8) - blocks of 32 elements along the contiguous axis,
//        each block an f16 scale d + 32 int8 quants, x = d * q. Decoded
//        (dequantized) to FP32 on load - the int8-direct path into
//        TNNet.QuantizeWeightsInt8 storage is a possible follow-up.
//   Q2_K (10) / Q3_K (11) / Q4_K (12) / Q5_K (13) / Q6_K (14) - the k-quant
//        members of the dominant community mixes. ggml k-quant 256-element
//        super-blocks: Q4_K/Q5_K/Q6_K use 8 sub-blocks of 32 with a
//        block-level f16 d (plus f16 d_min for Q4_K/Q5_K), 6-bit packed
//        sub-scales/sub-mins and 4/5/6-bit packed quants; Q2_K and Q3_K use
//        16 sub-blocks of 16. Q3_K carries a 32-byte hmask (3rd bit-plane),
//        64 bytes of 2-bit low quants, 12 bytes of 6-bit packed sub-scales
//        and an f16 d. Dequantized to FP32 on load, mirroring ggml's
//        reference dequant_row_q2_K / q3_K / q4_K / q5_K / q6_K unpacking.
//   Q4_0 (2) / Q4_1 (3) / Q5_0 (6) / Q5_1 (7) - legacy round-to-nearest
//        quants in 32-element blocks: f16 d (+ f16 m for the _1 variants,
//        + a 4-byte 5th-bit plane for the _5 variants) and 16 bytes of 32
//        4-bit nibbles. x = d*(nibble[-bias]) [+ m]. Dequantized to FP32 on
//        load, mirroring ggml's dequantize_row_q4_0/q4_1/q5_0/q5_1.
// Anything else raises EGGUFError with the type name.
//
// Importer hooks (used by BuildLlamaFromGGUF in neuralpretrained.pas):
//   RenameTensor          - GGUF names tensors per the ggml convention
//                           (token_embd.weight, blk.N.attn_q.weight, ...);
//                           the importer renames them to their HF
//                           equivalents and reuses the safetensors path.
//   RegisterRowDeinterleave - llama.cpp's convert script PERMUTES the q/k
//                           projection rows of "llama" models from HF's
//                           rotate_half layout into the interleaved-pair
//                           layout (per head: new[2p] = old[p],
//                           new[2p+1] = old[p + head_dim/2]). Registering
//                           a tensor makes LoadTensorFlat serve the rows
//                           de-interleaved, i.e. back in HF order. A 1-D
//                           target (a per-row q/k bias) is permuted the
//                           same way (RowLen=1).
//   RegisterValueOffset   - llama.cpp's Gemma converters store each RMSNorm
//                           gain as 1 + w; registering a tensor with
//                           offset -1 makes LoadTensorFlat serve w.
//
// This unit is coded by Claude (AI).
{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, neuralvolume, neuralsafetensors;

const
  // GGUF metadata value-type ids (the wire format).
  GGUF_TYPE_UINT8   = 0;
  GGUF_TYPE_INT8    = 1;
  GGUF_TYPE_UINT16  = 2;
  GGUF_TYPE_INT16   = 3;
  GGUF_TYPE_UINT32  = 4;
  GGUF_TYPE_INT32   = 5;
  GGUF_TYPE_FLOAT32 = 6;
  GGUF_TYPE_BOOL    = 7;
  GGUF_TYPE_STRING  = 8;
  GGUF_TYPE_ARRAY   = 9;
  GGUF_TYPE_UINT64  = 10;
  GGUF_TYPE_INT64   = 11;
  GGUF_TYPE_FLOAT64 = 12;

  // ggml tensor dtype ids (the ones this reader decodes).
  GGML_TYPE_F32  = 0;
  GGML_TYPE_F16  = 1;
  GGML_TYPE_Q4_0 = 2;
  GGML_TYPE_Q4_1 = 3;
  GGML_TYPE_Q5_0 = 6;
  GGML_TYPE_Q5_1 = 7;
  GGML_TYPE_Q8_0 = 8;
  GGML_TYPE_Q2_K = 10;
  GGML_TYPE_Q3_K = 11;
  GGML_TYPE_Q4_K = 12;
  GGML_TYPE_Q5_K = 13;
  GGML_TYPE_Q6_K = 14;
  GGML_TYPE_BF16 = 30;

  // Q8_0 block geometry: 32 elements stored as f16 scale + 32 int8.
  GGUF_Q8_0_BLOCK_ELEMS = 32;
  GGUF_Q8_0_BLOCK_BYTES = 34;

  // k-quant super-block geometry. Every k-quant packs 256 elements
  // (QK_K) into one super-block of 8 sub-blocks of 32. Q4_K and Q6_K are
  // the two members of the dominant Q4_K_M mix.
  GGUF_QK_K            = 256;
  // block_q4_K = 144 bytes: f16 d, f16 d_min, 12 bytes of 6-bit packed
  // sub-scales/sub-mins, then 128 bytes of 4-bit quants (256 nibbles).
  GGUF_Q4_K_BLOCK_BYTES = 144;
  GGUF_K_SCALE_SIZE     = 12;
  // block_q5_K = 176 bytes: f16 d, f16 d_min, 12 bytes of 6-bit packed
  // sub-scales/sub-mins (same as Q4_K), 32 bytes qh (the 5th-bit plane),
  // then 128 bytes of 4-bit low quants (256 nibbles).
  GGUF_Q5_K_BLOCK_BYTES = 176;
  // block_q2_K = 84 bytes: 16 bytes of 4-bit packed sub-scales|sub-mins,
  // 64 bytes of 2-bit quants (256 fields), then f16 d and f16 d_min.
  GGUF_Q2_K_BLOCK_BYTES = 84;
  // block_q6_K = 210 bytes: 128 bytes ql (4-bit low), 64 bytes qh (2-bit
  // high), 16 int8 group scales, then f16 d.
  GGUF_Q6_K_BLOCK_BYTES = 210;
  // block_q3_K = 110 bytes: 32 bytes hmask (the 3rd bit-plane), 64 bytes qs
  // (2-bit low quants), 12 bytes of 6-bit packed sub-scales, then f16 d.
  // QK_K=256 elements as 16 sub-blocks of 16.
  GGUF_Q3_K_BLOCK_BYTES = 110;

  // Legacy round-to-nearest block geometries. Each block holds QK=32
  // elements along the contiguous axis (the same block size as Q8_0).
  GGUF_QK_LEGACY        = 32;
  // block_q4_0 = 18 bytes: f16 d, then 16 bytes (32 4-bit nibbles).
  GGUF_Q4_0_BLOCK_BYTES = 18;
  // block_q4_1 = 20 bytes: f16 d, f16 m, then 16 bytes (32 nibbles).
  GGUF_Q4_1_BLOCK_BYTES = 20;
  // block_q5_0 = 22 bytes: f16 d, 4 bytes qh (the 5th-bit plane), then 16
  // bytes (32 nibbles).
  GGUF_Q5_0_BLOCK_BYTES = 22;
  // block_q5_1 = 24 bytes: f16 d, f16 m, 4 bytes qh, then 16 bytes nibbles.
  GGUF_Q5_1_BLOCK_BYTES = 24;

type
  EGGUFError = class(ESafeTensorsError);

  // One parsed metadata KV pair. Scalars land in the matching field
  // (integers of every width in IntVal, f32/f64 in FloatVal); arrays keep
  // their element type in ArrElemType with the values in ArrStr (string
  // arrays) or ArrInt+ArrNum (numeric/bool arrays, both filled).
  TGGUFMetaValue = record
    Key: string;
    ValueType: integer;          // GGUF_TYPE_* of the value
    IntVal: Int64;               // u8..i64 scalars (and bool as 0/1)
    FloatVal: double;            // f32/f64 scalars
    BoolVal: boolean;
    StrVal: string;
    ArrElemType: integer;        // GGUF_TYPE_* of the elements (arrays)
    ArrStr: array of string;
    ArrInt: array of Int64;
    ArrNum: array of double;
  end;

  { TNNetGGUFReader }
  // Opens a .gguf file, parses and validates the header, metadata and
  // tensor table, and serves named tensors through the inherited
  // TNNetSafeTensorsReader API (shapes reported in row-major order, data
  // decoded to FP32). Raises EGGUFError (an ESafeTensorsError, so existing
  // importer handlers catch it) on truncated, malformed or unsupported
  // input - it never silently returns garbage.
  // Coded by Claude (AI).
  TNNetGGUFReader = class(TNNetSafeTensorsReader)
  private
    FVersion: integer;
    FAlignment: integer;
    FMeta: array of TGGUFMetaValue;
    FLastMetaIdx: integer;               // FindMeta one-entry memo, -1 = none
    FGGMLTypes: array of integer;        // parallel to inherited FTensors
    FDeinterleaveNames: array of string; // RegisterRowDeinterleave targets
    FDeinterleaveHeadDim: array of integer;
    FValueOffsetNames: array of string;  // RegisterValueOffset targets
    FValueOffsets: array of TNeuralFloat;
    procedure ParseFile(Stream: TFileStream);
    function ReadHeaderString(Stream: TFileStream): string;
    procedure ReadMetaValue(Stream: TFileStream; var Meta: TGGUFMetaValue);
    function FindMeta(const pKey: string): integer;
    function DeinterleaveHeadDimFor(const pName: string): integer;
    function ValueOffsetFor(const pName: string): TNeuralFloat;
    // Resolves and range-checks a row request shared by the row-streaming
    // loaders, and returns the stored bytes per row. Coded by Claude (AI).
    function ValidateRowStreamRange(const pName: string;
      FirstRow, RowCount, RowSize: integer;
      out Idx, GGMLType, HeadDim: integer): Int64;
    // Reads ElemCount elements of ggml dtype GGMLType, starting at absolute
    // byte position FilePos, into Dest.FData[DestOfs ...]. F32 lands
    // straight in the destination; every other dtype decodes through a
    // fixed few-MB block-aligned staging chunk, so a load never doubles the
    // tensor's footprint. FilePos must be a block boundary and ElemCount a
    // whole number of blocks. Coded by Claude (AI).
    procedure ReadGGMLSpanInto(GGMLType: integer; FilePos, ElemCount: Int64;
      Dest: TNNetVolume; DestOfs: Int64);
  public
    constructor Create(const pFileName: string);

    // ---- metadata access ----
    function MetaCount: integer;
    function MetaKey(Index: integer): string;
    function HasMetaKey(const pKey: string): boolean;
    // Typed scalar getters: a missing key returns Default; a key holding an
    // incompatible type raises EGGUFError (integers convert to float, bools
    // to 0/1 integers - the GGUF ecosystem is loose about scalar widths).
    function GetMetaInt(const pKey: string; Default: Int64): Int64;
    function GetMetaFloat(const pKey: string; Default: double): double;
    function GetMetaString(const pKey: string;
      const Default: string): string;
    function GetMetaBool(const pKey: string; Default: boolean): boolean;
    // Array getters: count of a missing key is 0; element getters raise on
    // a bad index or element type.
    function GetMetaArrayCount(const pKey: string): Int64;
    function GetMetaArrayString(const pKey: string; Index: integer): string;
    function GetMetaArrayNumber(const pKey: string; Index: integer): double;

    // ---- tensor access beyond the inherited API ----
    // The ggml dtype id of the named tensor (GGML_TYPE_*).
    function TensorGGMLType(const pName: string): integer;
    // Renames a tensor (importer hook - GGUF ggml names -> HF names).
    // Raises if pOldName is missing or pNewName already exists.
    procedure RenameTensor(const pOldName, pNewName: string);
    // Marks a 2-D tensor whose rows llama.cpp permuted into the
    // interleaved-rotary order; LoadTensorFlat will undo the permutation
    // (per HeadDim-row head: hf_row[p] = stored[2p],
    // hf_row[p + HeadDim/2] = stored[2p+1]) and serve HF-order rows.
    procedure RegisterRowDeinterleave(const pName: string;
      HeadDim: integer);
    // Marks a tensor whose stored values carry a constant offset; LoadTensorFlat
    // and LoadTensorRowsFlat serve stored + Offset, packed Q4_0 rows raise.
    procedure RegisterValueOffset(const pName: string; Offset: TNeuralFloat);

    procedure LoadTensorFlat(const pName: string;
      Dest: TNNetVolume); override;
    // Row streaming works for every dtype LoadTensorFlat decodes because
    // ggml never lets a quant block straddle a row: ne[0] is validated at
    // parse as a multiple of the block size, so row r starts at the
    // computable byte offset DataBegin + r*(ne[0]/blockElems)*blockBytes
    // and the per-block dequantizers row-scope cleanly. De-interleave-
    // registered 2-D tensors are served in HF order by mapping each
    // requested row through the per-head permutation while locating it -
    // no full-tensor copy. The 1-D bias targets permute along ne[0]
    // itself (their "rows" are single elements), so they are NOT
    // streamable and stay on LoadTensorFlat, which is where the int8
    // importers load biases anyway. Coded by Claude (AI).
    function CanStreamTensorRows(const pName: string): boolean; override;
    procedure LoadTensorRowsFlat(const pName: string;
      FirstRow, RowCount, RowSize: integer; Dest: TNNetVolume); override;
    // Q4_0 tensors, served as raw blocks. The de-interleave permutation of a
    // registered 2-D q/k projection moves whole ROWS, which leaves every
    // 32-code block intact, so those stream packed too. Coded by Claude (AI).
    function CanStreamTensorPackedQ4_0(const pName: string): boolean; override;
    procedure LoadTensorPackedRowsQ4_0(const pName: string;
      FirstRow, RowCount, RowSize: integer;
      Dest: TNNetVolumeQuant4); override;

    property Version: integer read FVersion;
    property Alignment: integer read FAlignment;
  end;

type
  // The ggml dtype a writer encodes a 2-D matrix tensor as. F32 is the
  // lossless default; F16 and BF16 halve the file (round-to-nearest-even via
  // EncodeF16 / EncodeBF16); Q8_0 quantizes 32-element blocks to an f16
  // scale + 32 int8 (~4x smaller, the dominant weight-only quant); Q4_0
  // quantizes the same 32-element blocks to an f16 scale + 32 nibbles (~8x
  // smaller). 1-D norm gains always stay F32 (the llama.cpp convention),
  // whatever the matrix dtype.
  TGGUFWriteDType = (gwF32, gwF16, gwQ8_0, gwQ4_0, gwBF16);

  // One tensor queued in a TNNetGGUFWriter: its ggml name, the row-major
  // shape (the writer reverses it to the ggml contiguous-first order on
  // disk), the chosen ggml dtype and the encoded little-endian bytes.
  TGGUFPendingTensor = record
    Name: string;
    Shape: array of Int64;       // row-major (as the reader serves it)
    GGMLType: integer;           // GGML_TYPE_* actually written
    Data: TBytes;                // already-encoded payload
  end;

  { TNNetGGUFWriter }
  // Builds a llama.cpp/ggml-loadable .gguf (the byte-for-byte inverse of
  // TNNetGGUFReader): magic 'GGUF', version 3, the typed metadata KV block
  // and the tensor section with ggml's REVERSED dimension order and 32-byte
  // data alignment. Metadata is queued through the typed Add* methods
  // (insertion order is preserved); tensors through AddTensorFlat (which
  // encodes F32/F16/BF16/Q8_0/Q4_0 and reverses the shape). SaveToFile emits
  // the file once. A file written here re-imports through TNNetGGUFReader /
  // BuildLlamaFromGGUF and loads with the Python "gguf" package.
  // Coded by Claude (AI).
  TNNetGGUFWriter = class
  private
    FFileName: string;
    FMeta: array of TGGUFMetaValue;
    FTensors: array of TGGUFPendingTensor;
    FAlignment: integer;
    FSaved: boolean;
    function FindMeta(const pKey: string): integer;
    function FindTensor(const pName: string): integer;
    procedure AddMeta(const Meta: TGGUFMetaValue);
    procedure WriteHeaderString(Stream: TStream; const S: string);
    procedure WriteMetaValue(Stream: TStream; const Meta: TGGUFMetaValue);
  public
    constructor Create(const pFileName: string);
    destructor Destroy; override;

    // ---- typed metadata (queued in call order, keys must be unique) ----
    procedure AddMetaUInt32(const pKey: string; Value: cardinal);
    procedure AddMetaInt32(const pKey: string; Value: integer);
    procedure AddMetaUInt64(const pKey: string; Value: QWord);
    procedure AddMetaFloat32(const pKey: string; Value: single);
    procedure AddMetaBool(const pKey: string; Value: boolean);
    procedure AddMetaString(const pKey, pValue: string);
    // A string array (e.g. tokenizer.ggml.tokens / .merges).
    procedure AddMetaStringArray(const pKey: string;
      const Values: array of string);
    // A float32 array (e.g. tokenizer.ggml.scores).
    procedure AddMetaFloat32Array(const pKey: string;
      const Values: array of single);
    // An int32 array (e.g. tokenizer.ggml.token_type).
    procedure AddMetaInt32Array(const pKey: string;
      const Values: array of Int64);

    // Queues a named tensor. pShape is the row-major shape (a 2-D matrix is
    // [out, in], the same view the reader serves); the writer reverses it to
    // ggml's contiguous-first order on disk. Src supplies the elements in
    // flat row-major order (prod(pShape) must equal Src.Size). pDType picks
    // the ggml encoding: gwF32/gwF16/gwBF16/gwQ8_0. Q8_0 requires the
    // contiguous (last) dimension to be a multiple of 32. Data is copied, so
    // Src may be freed/reused immediately. gwQ4_0, like gwQ8_0, needs the
    // contiguous dimension to be a multiple of 32.
    procedure AddTensorFlat(const pName: string; const pShape: array of Int64;
      Src: TNNetVolume; pDType: TGGUFWriteDType = gwF32);
    // Queues a Q8_0 tensor built DIRECTLY from int8 weight-only storage
    // (TNNetLayerConcatedWeights.QuantizeWeightsInt8: per-output-row symmetric
    // codes + one FP32 scale per row, dequant value = code * RowScale[r]),
    // without materializing the FP32 matrix. pShape is [out, in] (row-major,
    // as the reader serves it); the contiguous (last = in) dimension must be a
    // multiple of 32 AND each int8 row is exactly one output channel, so a
    // Q8_0 32-block never crosses a row boundary. pCodes holds NumRows * VS
    // codes in row-major order (row r at pCodes[r*VS .. r*VS+VS-1]); pScales
    // holds NumRows scales. The FAITHFUL mapping is NOT a byte copy (Q8_0 uses
    // one f16 scale per 32-block, int8 storage uses one scale per row): for
    // each block we recompute blockscale = max|code|*RowScale/127 and emit
    // q[i] = round(code[i]*127 / max|code|) (the row scale cancels in the
    // quants, surviving only in the f16 d). This reproduces the SAME bytes the
    // gwQ8_0 path would emit from the DEQUANTIZED FP32 row, within Q8_0
    // rounding. Coded by Claude (AI).
    procedure AddTensorFlatInt8(const pName: string;
      const pShape: array of Int64; const pCodes: array of ShortInt;
      const pScales: array of single; NumRows, VS: integer);
    function Count: integer;
    // Writes the queued metadata and tensors to FileName. Call once.
    procedure SaveToFile;

    property FileName: string read FFileName;
    property Alignment: integer read FAlignment write FAlignment;
  end;

// Human-readable name of a ggml tensor dtype id (for error messages).
function GGMLTypeName(TypeId: integer): string;
// TRUE for the ggml dtypes TNNetGGUFReader decodes (the LoadTensorFlat set).
function GGMLRowStreamable(TypeId: integer): boolean;

var
  // Size in bytes of the staging block the metadata ARRAY reader pulls the
  // header through. A 151k-token vocab is 151k elements, so an unstaged
  // read costs one syscall per element; staged, the whole array costs a few
  // hundred. Writable so tests can shrink it and exercise the refill
  // boundary on small fixtures. Coded by Claude (AI).
  NeuralGGUFMetaStageBytes: integer = 64 * 1024;

implementation

function GGMLTypeName(TypeId: integer): string;
begin
  case TypeId of
    0: Result := 'F32';
    1: Result := 'F16';
    2: Result := 'Q4_0';
    3: Result := 'Q4_1';
    6: Result := 'Q5_0';
    7: Result := 'Q5_1';
    8: Result := 'Q8_0';
    9: Result := 'Q8_1';
    10: Result := 'Q2_K';
    11: Result := 'Q3_K';
    12: Result := 'Q4_K';
    13: Result := 'Q5_K';
    14: Result := 'Q6_K';
    15: Result := 'Q8_K';
    24: Result := 'I8';
    25: Result := 'I16';
    26: Result := 'I32';
    27: Result := 'I64';
    28: Result := 'F64';
    30: Result := 'BF16';
    else Result := 'GGML_TYPE_' + IntToStr(TypeId);
  end;
end;

// Byte length of NumElements elements of the given ggml dtype; 0 for
// dtypes this reader cannot size (unsupported anyway).
function GGMLByteSize(TypeId: integer; NumElements: Int64): Int64;
begin
  case TypeId of
    GGML_TYPE_F32: Result := NumElements * 4;
    GGML_TYPE_F16, GGML_TYPE_BF16: Result := NumElements * 2;
    GGML_TYPE_Q8_0:
      Result := (NumElements div GGUF_Q8_0_BLOCK_ELEMS) *
        GGUF_Q8_0_BLOCK_BYTES;
    GGML_TYPE_Q2_K:
      Result := (NumElements div GGUF_QK_K) * GGUF_Q2_K_BLOCK_BYTES;
    GGML_TYPE_Q4_K:
      Result := (NumElements div GGUF_QK_K) * GGUF_Q4_K_BLOCK_BYTES;
    GGML_TYPE_Q5_K:
      Result := (NumElements div GGUF_QK_K) * GGUF_Q5_K_BLOCK_BYTES;
    GGML_TYPE_Q6_K:
      Result := (NumElements div GGUF_QK_K) * GGUF_Q6_K_BLOCK_BYTES;
    GGML_TYPE_Q3_K:
      Result := (NumElements div GGUF_QK_K) * GGUF_Q3_K_BLOCK_BYTES;
    GGML_TYPE_Q4_0:
      Result := (NumElements div GGUF_QK_LEGACY) * GGUF_Q4_0_BLOCK_BYTES;
    GGML_TYPE_Q4_1:
      Result := (NumElements div GGUF_QK_LEGACY) * GGUF_Q4_1_BLOCK_BYTES;
    GGML_TYPE_Q5_0:
      Result := (NumElements div GGUF_QK_LEGACY) * GGUF_Q5_0_BLOCK_BYTES;
    GGML_TYPE_Q5_1:
      Result := (NumElements div GGUF_QK_LEGACY) * GGUF_Q5_1_BLOCK_BYTES;
    else Result := 0;
  end;
end;

// Fewest bytes one value of a GGUF metadata type takes in the file (an empty
// string is its 8-byte length); 0 for a type the reader does not support.
function GGUFMetaTypeMinBytes(TypeId: integer): integer;
begin
  case TypeId of
    GGUF_TYPE_UINT8, GGUF_TYPE_INT8, GGUF_TYPE_BOOL: Result := 1;
    GGUF_TYPE_UINT16, GGUF_TYPE_INT16: Result := 2;
    GGUF_TYPE_UINT32, GGUF_TYPE_INT32, GGUF_TYPE_FLOAT32: Result := 4;
    GGUF_TYPE_UINT64, GGUF_TYPE_INT64, GGUF_TYPE_FLOAT64,
    GGUF_TYPE_STRING: Result := 8;
    else Result := 0;
  end;
end;

// Number of elements one stored block of the given ggml dtype covers (1 for
// the raw scalar dtypes). A span that starts on a block boundary and spans a
// whole multiple of this is independently decodable, which is what lets the
// loaders read a tensor in bounded chunks instead of whole.
// Coded by Claude (AI).
function GGMLBlockElems(TypeId: integer): integer;
begin
  case TypeId of
    GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16: Result := 1;
    GGML_TYPE_Q8_0: Result := GGUF_Q8_0_BLOCK_ELEMS;
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K: Result := GGUF_QK_K;
    GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0,
    GGML_TYPE_Q5_1: Result := GGUF_QK_LEGACY;
    else Result := 0;
  end;
end;

// llama.cpp stores q/k projection rows in a per-head INTERLEAVED rotary
// order; HF's rotate_half layout wants hf_row[p] = stored[2p] and
// hf_row[p + HeadDim/2] = stored[2p+1]. Returns the STORED row that HF row
// HFRow comes from - the single definition of that permutation, shared by
// the whole-tensor and the row-streaming loaders. Coded by Claude (AI).
function GGUFDeinterleavedSrcRow(HFRow: Int64; HeadDim: integer): Int64;
var
  RowInHead, HalfDim: Int64;
begin
  HalfDim := HeadDim shr 1;
  RowInHead := HFRow mod HeadDim;
  if RowInHead < HalfDim then
    Result := (HFRow - RowInHead) + 2 * RowInHead
  else
    Result := (HFRow - RowInHead) + 2 * (RowInHead - HalfDim) + 1;
end;

// Unpacks the 12 packed bytes of a Q4_K super-block into the 8 6-bit
// sub-block scales (Sc) and 8 6-bit sub-block mins (Mn). This mirrors
// ggml's get_scale_min_k4 EXACTLY. The 12 bytes hold, per the layout
// (groups d=bytes[0..3], m=bytes[4..7], m_d=bytes[8..11]):
//   sc[0..3] = d & 0x3F
//   sc[4..7] = (m_d & 0x0F) | ((d >> 2) & 0x30)
//   mn[0..3] = m & 0x3F
//   mn[4..7] = (m_d >> 4) | ((m >> 2) & 0x30)
procedure DequantizeQ4KScaleMin(const PackedSc: PByte;
  out Sc, Mn: array of byte);
var
  j: integer;
  d, m, m_d: byte;
begin
  for j := 0 to 3 do
  begin
    d   := PackedSc[j];
    m   := PackedSc[j + 4];
    m_d := PackedSc[j + 8];
    Sc[j]     := d and $3F;
    Sc[j + 4] := (m_d and $0F) or ((d shr 2) and $30);
    Mn[j]     := m and $3F;
    Mn[j + 4] := (m_d shr 4) or ((m shr 2) and $30);
  end;
end;

// Dequantizes a Q4_K tensor (NumBlocks super-blocks of 256) from Raw into
// Dest in flat row-major order. Block layout (144 bytes): f16 d, f16
// d_min, 12 packed scale bytes, then 128 bytes of 4-bit quants. The 256
// nibbles are 4 byte-chunks of 32; chunk c carries sub-block 2c in the low
// nibble and sub-block 2c+1 in the high nibble. Reconstruction per
// sub-block j (0..7): x = d*Sc[j]*q - d_min*Mn[j], q in [0,15].
procedure DequantizeQ4K(const Raw: PByte; NumBlocks: Int64;
  Dest: PSingle);
var
  b, c, i, jLo: Int64;
  Base, ChunkPtr: PByte;
  d, dmin, dscLo, dscHi, dmLo, dmHi: single;
  Sc, Mn: array[0..7] of byte;
  pb: byte;
  Outp, OutLo, OutHi: PSingle;
  NumBlocksM1: Int64;
begin
  NumBlocksM1 := NumBlocks - 1;
  Base := Raw;
  Outp := Dest;
  for b := 0 to NumBlocksM1 do
  begin
    d    := DecodeF16(PWord(Base)^);
    dmin := DecodeF16(PWord(Base + 2)^);
    DequantizeQ4KScaleMin(Base + 4, Sc, Mn);
    // Sub-blocks come in low/high-nibble pairs sharing one 32-byte chunk;
    // read each packed byte once and split it into both sub-blocks.
    for c := 0 to 3 do
    begin
      // even sub-block: low nibble; odd sub-block: high nibble.
      jLo := 2 * c;
      dscLo := d * Sc[jLo];
      dmLo  := dmin * Mn[jLo];
      dscHi := d * Sc[jLo + 1];
      dmHi  := dmin * Mn[jLo + 1];
      ChunkPtr := Base + 16 + (c shl 5);
      OutLo := Outp + (jLo shl 5);
      OutHi := OutLo + 32;
      for i := 0 to 31 do
      begin
        pb := (ChunkPtr + i)^;
        OutLo[i] := dscLo * (pb and $0F) - dmLo;
        OutHi[i] := dscHi * ((pb shr 4) and $0F) - dmHi;
      end;
    end;
    Inc(Base, GGUF_Q4_K_BLOCK_BYTES);
    Inc(Outp, GGUF_QK_K);
  end;
end;

// Dequantizes a Q5_K tensor (NumBlocks super-blocks of 256) from Raw into
// Dest in flat row-major order. Block layout (176 bytes): f16 d, f16 d_min,
// 12 packed scale bytes (same get_scale_min_k4 packing as Q4_K), 32 bytes
// qh (the 5th-bit plane), then 128 bytes of 4-bit low quants. Like Q4_K but
// each quant is 5-bit: q = ql | (qh_bit << 4) in [0,31]. Reconstruction per
// sub-block j (0..7): x = d*Sc[j]*q - d_min*Mn[j].
//
// ql layout (128 bytes): 4 byte-chunks of 32; chunk c carries sub-block 2c
// in the low nibble and 2c+1 in the high nibble (identical to Q4_K).
// qh layout (32 bytes): one bit-plane shared by all 8 sub-blocks - sub-block
// j takes bit j of byte (i mod 32). This mirrors ggml's
// qh.reshape(-1,1,32) >> [0..7] & 1 in dequantize_row_q5_K.
procedure DequantizeQ5K(const Raw: PByte; NumBlocks: Int64;
  Dest: PSingle);
var
  b, c, i, jLo: Int64;
  Base, QhPtr, QlPtr, QlChunk: PByte;
  d, dmin, dscLo, dscHi, dmLo, dmHi: single;
  Sc, Mn: array[0..7] of byte;
  qlb, qhb, qLo, qHi: byte;
  Outp, OutLo, OutHi: PSingle;
  NumBlocksM1: Int64;
begin
  NumBlocksM1 := NumBlocks - 1;
  Base := Raw;
  Outp := Dest;
  for b := 0 to NumBlocksM1 do
  begin
    d    := DecodeF16(PWord(Base)^);
    dmin := DecodeF16(PWord(Base + 2)^);
    DequantizeQ4KScaleMin(Base + 4, Sc, Mn);
    QhPtr := Base + 16;        // 32-byte 5th-bit plane
    QlPtr := Base + 48;        // 128 bytes of 4-bit low quants
    // Sub-blocks come in low/high-nibble pairs sharing one 32-byte chunk;
    // read the ql/qh bytes once and split them into both sub-blocks.
    for c := 0 to 3 do
    begin
      // even sub-block: low nibble; odd sub-block: high nibble.
      jLo := 2 * c;
      dscLo := d * Sc[jLo];
      dmLo  := dmin * Mn[jLo];
      dscHi := d * Sc[jLo + 1];
      dmHi  := dmin * Mn[jLo + 1];
      QlChunk := QlPtr + (c shl 5);
      OutLo := Outp + (jLo shl 5);
      OutHi := OutLo + 32;
      for i := 0 to 31 do
      begin
        qlb := (QlChunk + i)^;
        qhb := (QhPtr + i)^;
        qLo := (qlb and $0F) or (((qhb shr jLo) and $01) shl 4);
        qHi := ((qlb shr 4) and $0F) or (((qhb shr (jLo + 1)) and $01) shl 4);
        OutLo[i] := dscLo * qLo - dmLo;
        OutHi[i] := dscHi * qHi - dmHi;
      end;
    end;
    Inc(Base, GGUF_Q5_K_BLOCK_BYTES);
    Inc(Outp, GGUF_QK_K);
  end;
end;

// Dequantizes a Q2_K tensor (NumBlocks super-blocks of 256) from Raw into
// Dest in flat row-major order. Block layout (84 bytes): 16 bytes of 4-bit
// packed sub-scales|sub-mins (one byte per sub-block, scale in the low
// nibble, min in the high nibble), 64 bytes of 2-bit quants, then f16 d and
// f16 d_min. There are 16 sub-blocks of 16 elements. Reconstruction per
// sub-block sb (0..15): x = d*(scale[sb])*q - d_min*(min[sb]), q in [0,3].
//
// qs layout (64 bytes): output element e splits as c = e div 128,
// s = (e mod 128) div 32, p = e mod 32; the 2-bit field is at shift 2*s of
// byte (c*32 + p). This mirrors ggml's qs.reshape(-1,1,32) >> [0,2,4,6] & 3
// in dequantize_row_q2_K. The sub-block of element e is sb = e div 16.
procedure DequantizeQ2K(const Raw: PByte; NumBlocks: Int64;
  Dest: PSingle);
var
  b, e, c, s, sb, k, eBase, shift, byteBase: Int64;
  Base, ScPtr, QsPtr, QPtr: PByte;
  d, dmin, dl, ml: single;
  scale, mn, q, scb: byte;
  Outp: PSingle;
  NumBlocksM1: Int64;
begin
  NumBlocksM1 := NumBlocks - 1;
  Base := Raw;
  Outp := Dest;
  for b := 0 to NumBlocksM1 do
  begin
    ScPtr  := Base;            // 16 bytes scale|min
    QsPtr  := Base + 16;       // 64 bytes of 2-bit quants
    d    := DecodeF16(PWord(Base + 80)^);
    dmin := DecodeF16(PWord(Base + 82)^);
    // Each 16-element sub-block sb shares one scale|min byte, so the products
    // d*scale and dmin*mn are hoisted out of the per-element loop (#11/#5).
    for sb := 0 to 15 do
    begin
      scb := (ScPtr + sb)^;
      scale := scb and $0F;
      mn    := scb shr 4;
      dl := d * scale;
      ml := dmin * mn;
      eBase := sb shl 4;
      // eBase is 16-aligned; a 16-element sub-block never crosses a 32/128
      // boundary, so c, s, the shift and the byte base are invariant across k;
      // only the trailing byte offset (and e) advance by 1 (#5/#6).
      c := eBase shr 7;
      s := (eBase and 127) shr 5;
      shift := s shl 1;
      byteBase := c * 32 + (eBase and 31);
      e := eBase;
      QPtr := QsPtr + byteBase;
      for k := 0 to 15 do
      begin
        q := (QPtr^ shr shift) and $03;
        Outp[e] := dl * q - ml;
        Inc(QPtr);
        Inc(e);
      end;
    end;
    Inc(Base, GGUF_Q2_K_BLOCK_BYTES);
    Inc(Outp, GGUF_QK_K);
  end;
end;

// Dequantizes a Q6_K tensor (NumBlocks super-blocks of 256) from Raw into
// Dest in flat row-major order. Block layout (210 bytes): 128 bytes ql
// (4-bit low), 64 bytes qh (2-bit high), 16 int8 group scales, then f16 d.
// The 6-bit quant q = (ql | (qh << 4)) - 32 in [-32,31]; there are 16
// scale groups of 16 elements (scale group g = element index div 16).
// Reconstruction: x = d * scales[g] * q.
//
// ql layout: 2 byte-chunks of 64; chunk c carries sub-block 2c (low
// nibble) and sub-block 2c+1 (high nibble), sub-blocks 64 wide.
// qh layout: 2 byte-chunks of 32; chunk c packs four 32-wide sub-blocks at
// bit offsets 0,2,4,6.
procedure DequantizeQ6K(const Raw: PByte; NumBlocks: Int64;
  Dest: PSingle);
var
  b, i, g, k, iBase: Int64;
  iDiv128, qhShift, qlBase, qhBase: Int64;
  Base, QlPtr, QhPtr, Qlp, Qhp: PByte;
  d, dl: single;
  Scales: PShortInt;
  Outp: PSingle;
  ql, qh, qv: integer;
  NibShift: Int64;
  NumBlocksM1: Int64;
begin
  NumBlocksM1 := NumBlocks - 1;
  Base := Raw;
  Outp := Dest;
  for b := 0 to NumBlocksM1 do
  begin
    QlPtr := Base;
    QhPtr := Base + 128;
    Scales := PShortInt(Base + 192);
    d := DecodeF16(PWord(Base + 208)^);
    // Walk the 256 element indices; recompute each byte/bit position from
    // ggml's ql reshape((-1,1,64))>>[0,4] and qh reshape((-1,1,32))>>
    // [0,2,4,6] super-block decomposition (the two 128-element halves
    // n in {0,128} of dequantize_row_q6_K). Verified against the gguf
    // package's dequantize_blocks reshape semantics:
    //   ql byte  = (i div 128)*64 + (i mod 64); low nibble when (i mod 128)
    //              < 64, else high nibble.
    //   qh byte  = (i div 128)*32 + (i mod 32); 2-bit field at shift
    //              2*((i mod 128) div 32).
    // 16 scale groups of 16 elements; d*Scales[g] is invariant per group, so
    // hoist it out of the per-element loop (#11/#5).
    for g := 0 to 15 do
    begin
      dl := d * Scales[g];
      iBase := g shl 4;
      // iBase is 16-aligned; a 16-element group never crosses a 32/64/128
      // boundary, so iDiv128, the nibble-half selector, the qh shift and both
      // byte bases are invariant across k; only the byte offsets (and i)
      // advance by 1 (#5/#6).
      iDiv128 := iBase shr 7;
      // Nibble half as a shift (0 low, 4 high) instead of a per-element
      // test (#6).
      NibShift := ((iBase and 127) shr 6) shl 2;
      qhShift := ((iBase and 127) shr 5) shl 1;
      qlBase  := (iDiv128 shl 6) + (iBase and 63);
      qhBase  := (iDiv128 shl 5) + (iBase and 31);
      i := iBase;
      Qlp := QlPtr + qlBase;
      Qhp := QhPtr + qhBase;
      for k := 0 to 15 do
      begin
        ql := (Qlp^ shr NibShift) and $0F;
        qh := (Qhp^ shr qhShift) and $03;
        qv := (ql or (qh shl 4)) - 32;
        Outp[i] := dl * qv;
        Inc(Qlp);
        Inc(Qhp);
        Inc(i);
      end;
    end;
    Inc(Base, GGUF_Q6_K_BLOCK_BYTES);
    Inc(Outp, GGUF_QK_K);
  end;
end;

// Dequantizes a Q3_K tensor (NumBlocks super-blocks of 256) from Raw into
// Dest in flat row-major order. Block layout (110 bytes): 32 bytes hmask
// (the 3rd bit-plane), 64 bytes qs (2-bit low quants), 12 bytes of 6-bit
// packed sub-scales, then f16 d. There are 16 sub-blocks of 16 elements.
//
// Scale unpacking mirrors ggml/gguf's q3_K 6-bit packing: the first 8 bytes
// (lscales) carry the low 4 bits of each of the 16 scales (byte b holds
// scale b in the low nibble and scale b+8 in the high nibble); the last 4
// bytes (hscales) carry the high 2 bits (byte b, shift 2*g, holds scales
// b, b+4, b+8, b+12). scale = ((lscale & 0x0F) | ((hscale & 0x03) << 4))
// read as int8 minus 32. Reconstruction per sub-block sb: dl = d*scale[sb];
// q = ql - (qh << 2) where ql is the 2-bit low quant and qh is the hmask bit
// XORed with 1 (so a CLEAR high bit contributes -4, a SET bit contributes 0).
//
// qs layout: element e splits as h0 = e div 128, p = e mod 32,
// s = (e mod 128) div 32; the 2-bit field is at shift 2*s of byte
// (h0*32 + p) (ggml's qs.reshape(-1,2,1,32) >> [0,2,4,6]).
// hmask layout: hmask bit (e div 32) of byte (e mod 32)
// (ggml's hmask.reshape(-1,1,1,32) >> [0..7]).
procedure DequantizeQ3K(const Raw: PByte; NumBlocks: Int64;
  Dest: PSingle);
var
  b, e, h0, s, sb, k, eBase, sShift, hmShift, qsBase: Int64;
  Base, HmPtr, QsPtr, ScPtr, Qsp, Hmp: PByte;
  d, dl: single;
  Scales: array[0..15] of shortint;
  lsc, hsc: byte;
  ql, qh: integer;
  qv: integer;
  Outp: PSingle;
  NumBlocksM1: Int64;
  j: integer;
begin
  NumBlocksM1 := NumBlocks - 1;
  Base := Raw;
  Outp := Dest;
  for b := 0 to NumBlocksM1 do
  begin
    HmPtr := Base;             // 32 bytes hmask (3rd bit-plane)
    QsPtr := Base + 32;        // 64 bytes 2-bit low quants
    ScPtr := Base + 96;        // 12 bytes 6-bit packed scales
    d := DecodeF16(PWord(Base + 108)^);
    // Unpack the 16 6-bit signed scales (lscales bytes 0..7, hscales 8..11).
    for j := 0 to 15 do
    begin
      // low 4 bits: byte (j mod 8), low nibble for j<8 else high nibble.
      lsc := (ScPtr + (j and $07))^;
      if j < 8 then lsc := lsc and $0F
      else lsc := (lsc shr 4) and $0F;
      // high 2 bits: byte 8 + (j mod 4), shift 2*(j div 4).
      hsc := (ScPtr + 8 + (j and $03))^;
      hsc := (hsc shr ((j shr 2) shl 1)) and $03;
      Scales[j] := shortint(byte(lsc or (hsc shl 4)) - 32);
    end;
    // Each 16-element sub-block sb shares one scale, so d*Scales[sb] is
    // hoisted out of the per-element loop (#11/#5).
    for sb := 0 to 15 do
    begin
      dl := d * Scales[sb];
      eBase := sb shl 4;
      // eBase is 16-aligned; a 16-element sub-block never crosses a 32/128
      // boundary, so h0, s, the qs shift, the hmask shift and the qs byte base
      // are invariant across k; only the byte offsets (and e) advance by 1
      // (#5/#6).
      h0 := eBase shr 7;
      s  := (eBase and 127) shr 5;
      sShift  := s shl 1;
      hmShift := eBase shr 5;
      qsBase  := h0 * 32 + (eBase and 31);
      e := eBase;
      Qsp := QsPtr + qsBase;
      Hmp := HmPtr + (eBase and 31);
      for k := 0 to 15 do
      begin
        ql := (Qsp^ shr sShift) and $03;
        qh := (Hmp^ shr hmShift) and $01;
        qh := qh xor $01;        // CLEAR high bit -> contributes -4
        qv := ql - (qh shl 2);
        Outp[e] := dl * qv;
        Inc(Qsp);
        Inc(Hmp);
        Inc(e);
      end;
    end;
    Inc(Base, GGUF_Q3_K_BLOCK_BYTES);
    Inc(Outp, GGUF_QK_K);
  end;
end;

// Dequantizes a legacy Q4_0 tensor (NumBlocks blocks of 32) from Raw into
// Dest. Block layout (18 bytes): f16 d, then 16 bytes of 32 nibbles.
// x = d * (nibble - 8).
procedure DequantizeQ4_0(const Raw: PByte; NumBlocks: Int64; Dest: PSingle);
var
  b: Int64;
  Base, QPtr: PByte;
  d: single;
  e: integer;
  QByte: byte;
  Outp: PSingle;
  NumBlocksM1: Int64;
  HalfQK, HalfQKM1: integer;
begin
  NumBlocksM1 := NumBlocks - 1;
  HalfQK := GGUF_QK_LEGACY shr 1;
  HalfQKM1 := HalfQK - 1;
  Base := Raw;
  Outp := Dest;
  for b := 0 to NumBlocksM1 do
  begin
    d := DecodeF16(PWord(Base)^);
    QPtr := Base + 2;                 // invariant quant pointer, hoisted (#5)
    // One byte carries element e (low nibble) and e + 16 (high nibble), so
    // 16 loads serve the 32 outputs and the e < 16 test disappears.
    for e := 0 to HalfQKM1 do
    begin
      QByte := (QPtr + e)^;
      Outp[e] := d * (integer(QByte and $0F) - 8);
      Outp[e + HalfQK] := d * (integer(QByte shr 4) - 8);
    end;
    Inc(Base, GGUF_Q4_0_BLOCK_BYTES);
    Inc(Outp, GGUF_QK_LEGACY);
  end;
end;

// Dequantizes a legacy Q4_1 tensor (NumBlocks blocks of 32) from Raw into
// Dest. Block layout (20 bytes): f16 d, f16 m, then 16 bytes nibbles.
// x = d * nibble + m.
procedure DequantizeQ4_1(const Raw: PByte; NumBlocks: Int64; Dest: PSingle);
var
  b: Int64;
  Base, QPtr: PByte;
  d, m: single;
  e: integer;
  QByte: byte;
  Outp: PSingle;
  NumBlocksM1: Int64;
  HalfQK, HalfQKM1: integer;
begin
  NumBlocksM1 := NumBlocks - 1;
  HalfQK := GGUF_QK_LEGACY shr 1;
  HalfQKM1 := HalfQK - 1;
  Base := Raw;
  Outp := Dest;
  for b := 0 to NumBlocksM1 do
  begin
    d := DecodeF16(PWord(Base)^);
    m := DecodeF16(PWord(Base + 2)^);
    QPtr := Base + 4;                 // invariant quant pointer, hoisted (#5)
    // One byte carries element e (low nibble) and e + 16 (high nibble), so
    // 16 loads serve the 32 outputs and the e < 16 test disappears.
    for e := 0 to HalfQKM1 do
    begin
      QByte := (QPtr + e)^;
      Outp[e] := d * integer(QByte and $0F) + m;
      Outp[e + HalfQK] := d * integer(QByte shr 4) + m;
    end;
    Inc(Base, GGUF_Q4_1_BLOCK_BYTES);
    Inc(Outp, GGUF_QK_LEGACY);
  end;
end;

// Dequantizes a legacy Q5_0 tensor (NumBlocks blocks of 32) from Raw into
// Dest. Block layout (22 bytes): f16 d, 4 bytes qh (a 32-bit LE 5th-bit
// plane), then 16 bytes nibbles. x = d * ((nibble | (qh_bit << 4)) - 16).
procedure DequantizeQ5_0(const Raw: PByte; NumBlocks: Int64; Dest: PSingle);
var
  b: Int64;
  Base, QPtr: PByte;
  d: single;
  qh: cardinal;
  e: integer;
  q5: integer;
  QByte: byte;
  Outp: PSingle;
  NumBlocksM1: Int64;
  HalfQK, HalfQKM1: integer;
begin
  NumBlocksM1 := NumBlocks - 1;
  HalfQK := GGUF_QK_LEGACY shr 1;
  HalfQKM1 := HalfQK - 1;
  Base := Raw;
  Outp := Dest;
  for b := 0 to NumBlocksM1 do
  begin
    d := DecodeF16(PWord(Base)^);
    qh := PCardinal(Base + 2)^;
    QPtr := Base + 6;                 // invariant quant pointer, hoisted (#5)
    // One byte carries element e (low nibble) and e + 16 (high nibble),
    // whose 5th bits are qh bit e and qh bit e + 16.
    for e := 0 to HalfQKM1 do
    begin
      QByte := (QPtr + e)^;
      q5 := integer(QByte and $0F) or (integer((qh shr e) and $01) shl 4);
      Outp[e] := d * (q5 - 16);
      q5 := integer(QByte shr 4) or
        (integer((qh shr (e + HalfQK)) and $01) shl 4);
      Outp[e + HalfQK] := d * (q5 - 16);
    end;
    Inc(Base, GGUF_Q5_0_BLOCK_BYTES);
    Inc(Outp, GGUF_QK_LEGACY);
  end;
end;

// Dequantizes a legacy Q5_1 tensor (NumBlocks blocks of 32) from Raw into
// Dest. Block layout (24 bytes): f16 d, f16 m, 4 bytes qh, then 16 bytes
// nibbles. x = d * (nibble | (qh_bit << 4)) + m.
procedure DequantizeQ5_1(const Raw: PByte; NumBlocks: Int64; Dest: PSingle);
var
  b: Int64;
  Base, QPtr: PByte;
  d, m: single;
  qh: cardinal;
  e: integer;
  q5: integer;
  QByte: byte;
  Outp: PSingle;
  NumBlocksM1: Int64;
  HalfQK, HalfQKM1: integer;
begin
  NumBlocksM1 := NumBlocks - 1;
  HalfQK := GGUF_QK_LEGACY shr 1;
  HalfQKM1 := HalfQK - 1;
  Base := Raw;
  Outp := Dest;
  for b := 0 to NumBlocksM1 do
  begin
    d := DecodeF16(PWord(Base)^);
    m := DecodeF16(PWord(Base + 2)^);
    qh := PCardinal(Base + 4)^;
    QPtr := Base + 8;                 // invariant quant pointer, hoisted (#5)
    // One byte carries element e (low nibble) and e + 16 (high nibble),
    // whose 5th bits are qh bit e and qh bit e + 16.
    for e := 0 to HalfQKM1 do
    begin
      QByte := (QPtr + e)^;
      q5 := integer(QByte and $0F) or (integer((qh shr e) and $01) shl 4);
      Outp[e] := d * q5 + m;
      q5 := integer(QByte shr 4) or
        (integer((qh shr (e + HalfQK)) and $01) shl 4);
      Outp[e + HalfQK] := d * q5 + m;
    end;
    Inc(Base, GGUF_Q5_1_BLOCK_BYTES);
    Inc(Outp, GGUF_QK_LEGACY);
  end;
end;

{ TNNetGGUFReader }

constructor TNNetGGUFReader.Create(const pFileName: string);
var
  Stream: TFileStream;
begin
  inherited CreateBare; // Create(pFileName) would parse as safetensors
  FLastMetaIdx := -1;
  FFileName := pFileName;
  if not FileExists(pFileName) then
    raise EGGUFError.CreateFmt('gguf: file not found: %s', [pFileName]);
  RaiseIfGitLfsPointer(pFileName, EGGUFError);
  Stream := TFileStream.Create(pFileName, fmOpenRead or fmShareDenyWrite);
  // Single "shard": the inherited LoadTensorFlat machinery (and Destroy)
  // sees one open stream whose data section starts at the aligned offset
  // computed by ParseFile.
  SetLength(FStreams, 1);
  SetLength(FShardNames, 1);
  SetLength(FDataStarts, 1);
  SetLength(FDataSizes, 1);
  FStreams[0] := Stream; // owned (freed by the inherited Destroy)
  FShardNames[0] := pFileName;
  ParseFile(Stream);
end;

function TNNetGGUFReader.ReadHeaderString(Stream: TFileStream): string;
var
  Len: QWord;
begin
  Stream.ReadBuffer(Len, 8);
  if Len > QWord(Stream.Size) - QWord(Stream.Position) then
    raise EGGUFError.CreateFmt(
      'gguf: string length %d at offset %d runs past the end of file: %s',
      [Len, Stream.Position - 8, FFileName]);
  SetLength(Result, Len);
  if Len > 0 then Stream.ReadBuffer(Result[1], Len);
end;

procedure TNNetGGUFReader.ReadMetaValue(Stream: TFileStream;
  var Meta: TGGUFMetaValue);
var
  U8: byte;
  I8: shortint;
  U16: word;
  I16: smallint;
  U32: cardinal;
  I32: integer;
  U64: QWord;
  I64: Int64;
  F32: single;
  F64: double;
  Cnt: QWord;
  i, CntM1, MinElemBytes: integer;
  Buf: TBytes;
  BufLen, BufPos, BufBase, StreamSize: Int64;

  // ---- staged reader for the array branch ----
  // A 151k-token vocab is 151k elements: one ReadBuffer each is one syscall
  // each. These three read the array through a 64 KB staging block instead,
  // so the whole array costs a few hundred reads. BufBase is the file offset
  // of Buf[0], so BufBase + BufPos is the logical stream position the array
  // loop is at; the caller restores Stream.Position from it when done.

  // Guarantees Need readable bytes at Buf[BufPos].
  procedure BufEnsure(Need: Int64);
  var
    Left, Avail, WantLen: Int64;
  begin
    Left := BufLen - BufPos;
    if Left >= Need then exit;
    if Left > 0 then Move(Buf[BufPos], Buf[0], Left);
    BufBase := BufBase + BufPos;
    BufPos := 0;
    BufLen := Left;
    if Need > Length(Buf) then SetLength(Buf, Need);
    Avail := StreamSize - (BufBase + BufLen);
    WantLen := Int64(Length(Buf)) - BufLen;
    if WantLen > Avail then WantLen := Avail;
    if WantLen > 0 then
    begin
      Stream.Position := BufBase + BufLen;
      Stream.ReadBuffer(Buf[BufLen], WantLen);
      BufLen := BufLen + WantLen;
    end;
    if BufLen - BufPos < Need then
      raise EGGUFError.CreateFmt(
        'gguf: metadata array "%s" runs past the end of file: %s',
        [Meta.Key, FFileName]);
  end;

  // Pointer to the next N staged bytes, consuming them.
  function BufTake(N: Int64): PByte;
  begin
    BufEnsure(N);
    Result := PByte(@Buf[BufPos]);
    Inc(BufPos, N);
  end;

  function BufReadString: string;
  var
    Len: QWord;
  begin
    Move(BufTake(8)^, Len, 8);
    if Len > QWord(StreamSize - (BufBase + BufPos)) then
      raise EGGUFError.CreateFmt(
        'gguf: string length %d at offset %d runs past the end of file: %s',
        [Len, BufBase + BufPos - 8, FFileName]);
    SetLength(Result, Len);
    if Len > 0 then Move(BufTake(Int64(Len))^, Result[1], Len);
  end;

  // Reads one scalar of type TypeId into IntOut/FloatOut/StrOut.
  procedure ReadScalar(TypeId: integer; out IntOut: Int64;
    out FloatOut: double; out StrOut: string);
  begin
    IntOut := 0;
    FloatOut := 0;
    StrOut := '';
    case TypeId of
      GGUF_TYPE_UINT8:   begin Stream.ReadBuffer(U8, 1); IntOut := U8; end;
      GGUF_TYPE_INT8:    begin Stream.ReadBuffer(I8, 1); IntOut := I8; end;
      GGUF_TYPE_UINT16:  begin Stream.ReadBuffer(U16, 2); IntOut := U16; end;
      GGUF_TYPE_INT16:   begin Stream.ReadBuffer(I16, 2); IntOut := I16; end;
      GGUF_TYPE_UINT32:  begin Stream.ReadBuffer(U32, 4); IntOut := U32; end;
      GGUF_TYPE_INT32:   begin Stream.ReadBuffer(I32, 4); IntOut := I32; end;
      GGUF_TYPE_UINT64:  begin Stream.ReadBuffer(U64, 8);
                           IntOut := Int64(U64); end;
      GGUF_TYPE_INT64:   begin Stream.ReadBuffer(I64, 8); IntOut := I64; end;
      GGUF_TYPE_FLOAT32: begin Stream.ReadBuffer(F32, 4); FloatOut := F32; end;
      GGUF_TYPE_FLOAT64: begin Stream.ReadBuffer(F64, 8); FloatOut := F64; end;
      GGUF_TYPE_BOOL:    begin Stream.ReadBuffer(U8, 1); IntOut := U8; end;
      GGUF_TYPE_STRING:  StrOut := ReadHeaderString(Stream);
      else
        raise EGGUFError.CreateFmt(
          'gguf: metadata key "%s" has unsupported value type %d: %s',
          [Meta.Key, TypeId, FFileName]);
    end;
    if (TypeId <> GGUF_TYPE_FLOAT32) and (TypeId <> GGUF_TYPE_FLOAT64) then
      FloatOut := IntOut;
  end;

begin
  if Meta.ValueType = GGUF_TYPE_ARRAY then
  begin
    Stream.ReadBuffer(U32, 4);
    Meta.ArrElemType := integer(U32);
    if Meta.ArrElemType = GGUF_TYPE_ARRAY then
      raise EGGUFError.CreateFmt(
        'gguf: metadata key "%s" is a nested array (not supported): %s',
        [Meta.Key, FFileName]);
    Stream.ReadBuffer(Cnt, 8);
    if Cnt > QWord(High(integer)) then
      raise EGGUFError.CreateFmt(
        'gguf: metadata array "%s" is too large (%d elements): %s',
        [Meta.Key, Cnt, FFileName]);
    MinElemBytes := GGUFMetaTypeMinBytes(Meta.ArrElemType);
    if (Cnt > 0) and (MinElemBytes = 0) then
      raise EGGUFError.CreateFmt(
        'gguf: metadata key "%s" has unsupported value type %d: %s',
        [Meta.Key, Meta.ArrElemType, FFileName]);
    // Before the arrays are sized: a false count must not allocate memory.
    if Int64(Cnt) * MinElemBytes > Stream.Size - Stream.Position then
      raise EGGUFError.CreateFmt(
        'gguf: metadata array "%s" (%d elements) runs past the end of file: %s',
        [Meta.Key, Cnt, FFileName]);
    CntM1 := integer(Cnt) - 1;
    SetLength(Buf, NeuralGGUFMetaStageBytes);
    BufBase := Stream.Position;
    BufLen := 0;
    BufPos := 0;
    StreamSize := Stream.Size;
    // One loop per element type: the type test is loop-invariant, and the
    // integer types share the widening of ArrInt into ArrNum below.
    if Meta.ArrElemType = GGUF_TYPE_STRING then
    begin
      SetLength(Meta.ArrStr, Cnt);
      for i := 0 to CntM1 do Meta.ArrStr[i] := BufReadString;
    end
    else
    begin
      SetLength(Meta.ArrInt, Cnt);
      SetLength(Meta.ArrNum, Cnt);
      case Meta.ArrElemType of
        GGUF_TYPE_UINT8, GGUF_TYPE_BOOL:
          for i := 0 to CntM1 do Meta.ArrInt[i] := BufTake(1)^;
        GGUF_TYPE_INT8:
          for i := 0 to CntM1 do Meta.ArrInt[i] := PShortInt(BufTake(1))^;
        GGUF_TYPE_UINT16:
          for i := 0 to CntM1 do Meta.ArrInt[i] := PWord(BufTake(2))^;
        GGUF_TYPE_INT16:
          for i := 0 to CntM1 do Meta.ArrInt[i] := PSmallInt(BufTake(2))^;
        GGUF_TYPE_UINT32:
          for i := 0 to CntM1 do Meta.ArrInt[i] := PCardinal(BufTake(4))^;
        GGUF_TYPE_INT32:
          for i := 0 to CntM1 do Meta.ArrInt[i] := PInteger(BufTake(4))^;
        GGUF_TYPE_UINT64:
          for i := 0 to CntM1 do
            Meta.ArrInt[i] := Int64(PQWord(BufTake(8))^);
        GGUF_TYPE_INT64:
          for i := 0 to CntM1 do Meta.ArrInt[i] := PInt64(BufTake(8))^;
        GGUF_TYPE_FLOAT32:
          for i := 0 to CntM1 do
          begin
            Meta.ArrNum[i] := PSingle(BufTake(4))^;
            Meta.ArrInt[i] := 0;
          end;
        GGUF_TYPE_FLOAT64:
          for i := 0 to CntM1 do
          begin
            Meta.ArrNum[i] := PDouble(BufTake(8))^;
            Meta.ArrInt[i] := 0;
          end;
      end;
      // Integer elements are served as numbers too.
      if (Meta.ArrElemType <> GGUF_TYPE_FLOAT32) and
         (Meta.ArrElemType <> GGUF_TYPE_FLOAT64) then
        for i := 0 to CntM1 do Meta.ArrNum[i] := Meta.ArrInt[i];
    end;
    Stream.Position := BufBase + BufPos;
    Meta.StrVal := '';
  end
  else
  begin
    ReadScalar(Meta.ValueType, Meta.IntVal, Meta.FloatVal, Meta.StrVal);
    Meta.BoolVal := Meta.IntVal <> 0;
  end;
end;

procedure TNNetGGUFReader.ParseFile(Stream: TFileStream);
const
  // Lower bounds of a stored entry: a KV pair is an 8-byte key length, the
  // u32 type and a value; a tensor an 8-byte name length and 17 bytes or more.
  csMinKVPairBytes = 13;
  csMinTensorInfoBytes = 25;
var
  Magic, U32: cardinal;
  TensorCount, KVCount, U64: QWord;
  i, j, NDims: integer;
  KVCountM1, TensorCountM1, NDimsM1, FTensorsHi: integer;
  Dims: array of Int64;
  NumElements, ByteSize, DataStart: Int64;
begin
  if Stream.Size < 24 then
    raise EGGUFError.CreateFmt(
      'gguf: file too small (%d bytes; need at least the 24-byte header): %s',
      [Stream.Size, FFileName]);
  Stream.ReadBuffer(Magic, 4);
  if Magic <> $46554747 then // 'GGUF' little-endian
    raise EGGUFError.CreateFmt(
      'gguf: bad magic 0x%s (expected "GGUF"): %s',
      [IntToHex(Magic, 8), FFileName]);
  Stream.ReadBuffer(U32, 4);
  FVersion := integer(U32);
  if (FVersion <> 2) and (FVersion <> 3) then
    raise EGGUFError.CreateFmt(
      'gguf: unsupported version %d (supported: 2, 3): %s',
      [FVersion, FFileName]);
  Stream.ReadBuffer(TensorCount, 8);
  Stream.ReadBuffer(KVCount, 8);
  if (TensorCount > QWord(High(integer))) or
     (KVCount > QWord(High(integer))) or
     (Int64(KVCount) * csMinKVPairBytes +
      Int64(TensorCount) * csMinTensorInfoBytes >
      Stream.Size - Stream.Position) then
    raise EGGUFError.CreateFmt(
      'gguf: implausible header counts (%d tensors, %d KV pairs): %s',
      [TensorCount, KVCount, FFileName]);

  // ---- metadata KV pairs ----
  SetLength(FMeta, KVCount);
  FLastMetaIdx := -1;
  KVCountM1 := integer(KVCount) - 1;
  for i := 0 to KVCountM1 do
  begin
    FMeta[i].Key := ReadHeaderString(Stream);
    if FMeta[i].Key = '' then
      raise EGGUFError.CreateFmt(
        'gguf: empty metadata key (pair %d): %s', [i, FFileName]);
    if FindMeta(FMeta[i].Key) <> i then
      raise EGGUFError.CreateFmt(
        'gguf: duplicate metadata key "%s": %s', [FMeta[i].Key, FFileName]);
    Stream.ReadBuffer(U32, 4);
    FMeta[i].ValueType := integer(U32);
    ReadMetaValue(Stream, FMeta[i]);
  end;

  // ---- tensor infos ----
  SetLength(FTensors, TensorCount);
  SetLength(FGGMLTypes, TensorCount);
  // The name index is filled entry by entry below so the duplicate check
  // stays a hash lookup instead of a scan of everything read so far.
  ResetTensorIndex(integer(TensorCount));
  Dims := nil;
  TensorCountM1 := integer(TensorCount) - 1;
  for i := 0 to TensorCountM1 do
  begin
    FTensors[i].Name := ReadHeaderString(Stream);
    FTensors[i].Shard := 0;
    if FTensors[i].Name = '' then
      raise EGGUFError.CreateFmt(
        'gguf: empty tensor name (tensor %d): %s', [i, FFileName]);
    if FindTensor(FTensors[i].Name) >= 0 then
      raise EGGUFError.CreateFmt(
        'gguf: duplicate tensor name "%s": %s',
        [FTensors[i].Name, FFileName]);
    AddTensorToIndex(i);
    Stream.ReadBuffer(U32, 4);
    NDims := integer(U32);
    if (NDims < 1) or (NDims > 8) then
      raise EGGUFError.CreateFmt(
        'gguf: tensor "%s" has implausible n_dims %d: %s',
        [FTensors[i].Name, NDims, FFileName]);
    SetLength(Dims, NDims);
    NDimsM1 := NDims - 1;
    NumElements := 1;
    for j := 0 to NDimsM1 do
    begin
      Stream.ReadBuffer(U64, 8);
      if (U64 = 0) or (U64 > QWord(High(integer))) then
        raise EGGUFError.CreateFmt(
          'gguf: tensor "%s" has implausible dimension %d: %s',
          [FTensors[i].Name, U64, FFileName]);
      Dims[j] := Int64(U64);
      // Room for the 4 bytes per element of the widest dtype.
      if NumElements > (High(Int64) div 4) div Dims[j] then
        raise EGGUFError.CreateFmt(
          'gguf: tensor "%s" has too many elements: %s',
          [FTensors[i].Name, FFileName]);
      NumElements := NumElements * Dims[j];
    end;
    // ggml stores the contiguous axis FIRST; the inherited API reports
    // row-major (contiguous axis LAST), so the dims are reversed: a HF
    // [out, in] matrix arrives as [in, out] and is served as [out, in].
    SetLength(FTensors[i].Shape, NDims);
    for j := 0 to NDimsM1 do
      FTensors[i].Shape[j] := Dims[NDims - 1 - j];
    Stream.ReadBuffer(U32, 4);
    FGGMLTypes[i] := integer(U32);
    // Q8_0 and the legacy round-to-nearest quants all use 32-element blocks.
    if ((FGGMLTypes[i] = GGML_TYPE_Q8_0) or
        (FGGMLTypes[i] = GGML_TYPE_Q4_0) or
        (FGGMLTypes[i] = GGML_TYPE_Q4_1) or
        (FGGMLTypes[i] = GGML_TYPE_Q5_0) or
        (FGGMLTypes[i] = GGML_TYPE_Q5_1)) and
       ((Dims[0] mod GGUF_Q8_0_BLOCK_ELEMS) <> 0) then
      raise EGGUFError.CreateFmt(
        'gguf: tensor "%s" is %s but its contiguous dimension %d is not ' +
        'a multiple of the block size %d: %s',
        [FTensors[i].Name, GGMLTypeName(FGGMLTypes[i]), Dims[0],
         GGUF_Q8_0_BLOCK_ELEMS, FFileName]);
    if ((FGGMLTypes[i] = GGML_TYPE_Q2_K) or
        (FGGMLTypes[i] = GGML_TYPE_Q3_K) or
        (FGGMLTypes[i] = GGML_TYPE_Q4_K) or
        (FGGMLTypes[i] = GGML_TYPE_Q5_K) or
        (FGGMLTypes[i] = GGML_TYPE_Q6_K)) and
       ((Dims[0] mod GGUF_QK_K) <> 0) then
      raise EGGUFError.CreateFmt(
        'gguf: tensor "%s" is %s but its contiguous dimension %d is not a ' +
        'multiple of the k-quant super-block size %d: %s',
        [FTensors[i].Name, GGMLTypeName(FGGMLTypes[i]), Dims[0],
         GGUF_QK_K, FFileName]);
    Stream.ReadBuffer(U64, 8); // offset relative to the data section
    FTensors[i].DataBegin := Int64(U64);
    ByteSize := GGMLByteSize(FGGMLTypes[i], NumElements);
    if FTensors[i].DataBegin > High(Int64) - ByteSize then
      raise EGGUFError.CreateFmt(
        'gguf: tensor "%s" has implausible data offset %d: %s',
        [FTensors[i].Name, FTensors[i].DataBegin, FFileName]);
    // Unsupported dtypes keep DataEnd = DataBegin; LoadTensorFlat raises a
    // descriptive error for them, but the table (names/shapes/types) stays
    // inspectable.
    FTensors[i].DataEnd := FTensors[i].DataBegin + ByteSize;
    FTensors[i].DType := GGMLTypeName(FGGMLTypes[i]);
  end;

  // ---- alignment padding, then the data section ----
  FAlignment := integer(GetMetaInt('general.alignment', 32));
  if (FAlignment < 1) or ((FAlignment and (FAlignment - 1)) <> 0) then
    raise EGGUFError.CreateFmt(
      'gguf: general.alignment %d is not a positive power of two: %s',
      [FAlignment, FFileName]);
  DataStart := ((Stream.Position + FAlignment - 1) div FAlignment) *
    FAlignment;
  if DataStart > Stream.Size then
    raise EGGUFError.CreateFmt(
      'gguf: header ends at %d past the end of the %d-byte file: %s',
      [DataStart, Stream.Size, FFileName]);
  FDataStarts[0] := DataStart;
  FDataSizes[0] := Stream.Size - DataStart;
  FTensorsHi := High(FTensors);
  for i := 0 to FTensorsHi do
    if (FTensors[i].DataBegin < 0) or
       (FTensors[i].DataEnd > FDataSizes[0]) then
      raise EGGUFError.CreateFmt(
        'gguf: tensor "%s" data [%d, %d) falls outside the data section ' +
        '(size %d): %s', [FTensors[i].Name, FTensors[i].DataBegin,
         FTensors[i].DataEnd, FDataSizes[0], FFileName]);
end;

// Linear scan over the ~25 metadata keys, memoizing the last hit. The
// vocab/merge readers call GetMetaArray* once per token against the SAME key,
// so a one-entry memo turns a ~150k x 25 string-compare sweep into 150k
// pointer-equal string compares. FMeta[i].Key is written exactly once (during
// LoadFromFile, and never rewritten), so a recorded hit can never go stale;
// LoadFromFile clears the memo when it (re)allocates FMeta.
function TNNetGGUFReader.FindMeta(const pKey: string): integer;
var
  i, MetaHi: integer;
begin
  if (FLastMetaIdx >= 0) and (FMeta[FLastMetaIdx].Key = pKey) then
    exit(FLastMetaIdx);
  MetaHi := High(FMeta);
  for i := 0 to MetaHi do
    if FMeta[i].Key = pKey then
    begin
      FLastMetaIdx := i;
      exit(i);
    end;
  Result := -1;
end;

function TNNetGGUFReader.MetaCount: integer;
begin
  Result := Length(FMeta);
end;

function TNNetGGUFReader.MetaKey(Index: integer): string;
begin
  if (Index < 0) or (Index > High(FMeta)) then
    raise EGGUFError.CreateFmt(
      'gguf: metadata index %d out of range (0..%d): %s',
      [Index, High(FMeta), FFileName]);
  Result := FMeta[Index].Key;
end;

function TNNetGGUFReader.HasMetaKey(const pKey: string): boolean;
begin
  Result := FindMeta(pKey) >= 0;
end;

function TNNetGGUFReader.GetMetaInt(const pKey: string;
  Default: Int64): Int64;
var
  Idx: integer;
begin
  Idx := FindMeta(pKey);
  if Idx < 0 then exit(Default);
  case FMeta[Idx].ValueType of
    GGUF_TYPE_UINT8, GGUF_TYPE_INT8, GGUF_TYPE_UINT16, GGUF_TYPE_INT16,
    GGUF_TYPE_UINT32, GGUF_TYPE_INT32, GGUF_TYPE_UINT64, GGUF_TYPE_INT64,
    GGUF_TYPE_BOOL:
      Result := FMeta[Idx].IntVal;
    else
      raise EGGUFError.CreateFmt(
        'gguf: metadata key "%s" (type %d) is not an integer: %s',
        [pKey, FMeta[Idx].ValueType, FFileName]);
  end;
end;

function TNNetGGUFReader.GetMetaFloat(const pKey: string;
  Default: double): double;
var
  Idx: integer;
begin
  Idx := FindMeta(pKey);
  if Idx < 0 then exit(Default);
  case FMeta[Idx].ValueType of
    GGUF_TYPE_FLOAT32, GGUF_TYPE_FLOAT64:
      Result := FMeta[Idx].FloatVal;
    GGUF_TYPE_UINT8, GGUF_TYPE_INT8, GGUF_TYPE_UINT16, GGUF_TYPE_INT16,
    GGUF_TYPE_UINT32, GGUF_TYPE_INT32, GGUF_TYPE_UINT64, GGUF_TYPE_INT64:
      Result := FMeta[Idx].IntVal;
    else
      raise EGGUFError.CreateFmt(
        'gguf: metadata key "%s" (type %d) is not a number: %s',
        [pKey, FMeta[Idx].ValueType, FFileName]);
  end;
end;

function TNNetGGUFReader.GetMetaString(const pKey: string;
  const Default: string): string;
var
  Idx: integer;
begin
  Idx := FindMeta(pKey);
  if Idx < 0 then exit(Default);
  if FMeta[Idx].ValueType <> GGUF_TYPE_STRING then
    raise EGGUFError.CreateFmt(
      'gguf: metadata key "%s" (type %d) is not a string: %s',
      [pKey, FMeta[Idx].ValueType, FFileName]);
  Result := FMeta[Idx].StrVal;
end;

function TNNetGGUFReader.GetMetaBool(const pKey: string;
  Default: boolean): boolean;
var
  Idx: integer;
begin
  Idx := FindMeta(pKey);
  if Idx < 0 then exit(Default);
  if FMeta[Idx].ValueType <> GGUF_TYPE_BOOL then
    raise EGGUFError.CreateFmt(
      'gguf: metadata key "%s" (type %d) is not a bool: %s',
      [pKey, FMeta[Idx].ValueType, FFileName]);
  Result := FMeta[Idx].BoolVal;
end;

function TNNetGGUFReader.GetMetaArrayCount(const pKey: string): Int64;
var
  Idx: integer;
begin
  Idx := FindMeta(pKey);
  if Idx < 0 then exit(0);
  if FMeta[Idx].ValueType <> GGUF_TYPE_ARRAY then
    raise EGGUFError.CreateFmt(
      'gguf: metadata key "%s" (type %d) is not an array: %s',
      [pKey, FMeta[Idx].ValueType, FFileName]);
  if FMeta[Idx].ArrElemType = GGUF_TYPE_STRING then
    Result := Length(FMeta[Idx].ArrStr)
  else
    Result := Length(FMeta[Idx].ArrInt);
end;

function TNNetGGUFReader.GetMetaArrayString(const pKey: string;
  Index: integer): string;
var
  Idx: integer;
begin
  Idx := FindMeta(pKey);
  if (Idx < 0) or (FMeta[Idx].ValueType <> GGUF_TYPE_ARRAY) or
     (FMeta[Idx].ArrElemType <> GGUF_TYPE_STRING) then
    raise EGGUFError.CreateFmt(
      'gguf: metadata key "%s" is not a string array: %s', [pKey, FFileName]);
  if (Index < 0) or (Index > High(FMeta[Idx].ArrStr)) then
    raise EGGUFError.CreateFmt(
      'gguf: array index %d out of range for metadata key "%s": %s',
      [Index, pKey, FFileName]);
  Result := FMeta[Idx].ArrStr[Index];
end;

function TNNetGGUFReader.GetMetaArrayNumber(const pKey: string;
  Index: integer): double;
var
  Idx: integer;
begin
  Idx := FindMeta(pKey);
  if (Idx < 0) or (FMeta[Idx].ValueType <> GGUF_TYPE_ARRAY) or
     (FMeta[Idx].ArrElemType = GGUF_TYPE_STRING) then
    raise EGGUFError.CreateFmt(
      'gguf: metadata key "%s" is not a numeric array: %s',
      [pKey, FFileName]);
  if (Index < 0) or (Index > High(FMeta[Idx].ArrNum)) then
    raise EGGUFError.CreateFmt(
      'gguf: array index %d out of range for metadata key "%s": %s',
      [Index, pKey, FFileName]);
  Result := FMeta[Idx].ArrNum[Index];
end;

function TNNetGGUFReader.TensorGGMLType(const pName: string): integer;
var
  Idx: integer;
begin
  Idx := FindTensor(pName);
  if Idx < 0 then
    raise EGGUFError.CreateFmt(
      'gguf: tensor "%s" not found in %s', [pName, FFileName]);
  Result := FGGMLTypes[Idx];
end;

procedure TNNetGGUFReader.RenameTensor(const pOldName, pNewName: string);
var
  Idx: integer;
begin
  Idx := FindTensor(pOldName);
  if Idx < 0 then
    raise EGGUFError.CreateFmt(
      'gguf: cannot rename missing tensor "%s": %s', [pOldName, FFileName]);
  if FindTensor(pNewName) >= 0 then
    raise EGGUFError.CreateFmt(
      'gguf: cannot rename "%s" to "%s" - the target name already exists: %s',
      [pOldName, pNewName, FFileName]);
  RemoveTensorFromIndex(pOldName);
  FTensors[Idx].Name := pNewName;
  AddTensorToIndex(Idx);
end;

procedure TNNetGGUFReader.RegisterRowDeinterleave(const pName: string;
  HeadDim: integer);
var
  Idx, Rows: integer;
begin
  Idx := FindTensor(pName);
  if Idx < 0 then
    raise EGGUFError.CreateFmt(
      'gguf: cannot register de-interleave for missing tensor "%s": %s',
      [pName, FFileName]);
  if (HeadDim < 2) or Odd(HeadDim) then
    raise EGGUFError.CreateFmt(
      'gguf: de-interleave head_dim %d for "%s" must be an even number ' +
      '>= 2: %s', [HeadDim, pName, FFileName]);
  // 2-D for a projection matrix [Rows, Cols]; 1-D for a per-row bias [Rows]
  // (a q/k bias) - both permute per HEAD along the row axis, the
  // 1-D case being the RowLen=1 specialization handled in LoadTensorFlat.
  if (Length(FTensors[Idx].Shape) <> 2) and
     (Length(FTensors[Idx].Shape) <> 1) then
    raise EGGUFError.CreateFmt(
      'gguf: de-interleave target "%s" must be 1-D or 2-D, got %s: %s',
      [pName, ShapeAsString(pName), FFileName]);
  Rows := integer(FTensors[Idx].Shape[0]);
  if (Rows mod HeadDim) <> 0 then
    raise EGGUFError.CreateFmt(
      'gguf: de-interleave target "%s" has %d rows - not a multiple of ' +
      'head_dim %d: %s', [pName, Rows, HeadDim, FFileName]);
  SetLength(FDeinterleaveNames, Length(FDeinterleaveNames) + 1);
  SetLength(FDeinterleaveHeadDim, Length(FDeinterleaveHeadDim) + 1);
  FDeinterleaveNames[High(FDeinterleaveNames)] := pName;
  FDeinterleaveHeadDim[High(FDeinterleaveHeadDim)] := HeadDim;
end;

procedure TNNetGGUFReader.RegisterValueOffset(const pName: string;
  Offset: TNeuralFloat);
var
  Idx: integer;
begin
  Idx := FindTensor(pName);
  if Idx < 0 then
    raise EGGUFError.CreateFmt(
      'gguf: cannot register a value offset for missing tensor "%s": %s',
      [pName, FFileName]);
  SetLength(FValueOffsetNames, Length(FValueOffsetNames) + 1);
  SetLength(FValueOffsets, Length(FValueOffsets) + 1);
  FValueOffsetNames[High(FValueOffsetNames)] := pName;
  FValueOffsets[High(FValueOffsets)] := Offset;
end;

function TNNetGGUFReader.ValueOffsetFor(const pName: string): TNeuralFloat;
var
  i, NamesHi: integer;
begin
  NamesHi := High(FValueOffsetNames);
  for i := 0 to NamesHi do
    if FValueOffsetNames[i] = pName then
      exit(FValueOffsets[i]);
  Result := 0;
end;

function TNNetGGUFReader.DeinterleaveHeadDimFor(
  const pName: string): integer;
var
  i, NamesHi: integer;
begin
  NamesHi := High(FDeinterleaveNames);
  for i := 0 to NamesHi do
    if FDeinterleaveNames[i] = pName then
      exit(FDeinterleaveHeadDim[i]);
  Result := 0;
end;

// TRUE for the ggml dtypes this reader decodes (the LoadTensorFlat set).
// All of them row-scope: F32/F16/BF16 are raw scalars and every supported
// quant packs whole blocks along the contiguous axis with ne[0] a
// validated multiple of the block size, so no block ever straddles a
// row boundary. Coded by Claude (AI).
function GGMLRowStreamable(TypeId: integer): boolean;
begin
  Result := (TypeId = GGML_TYPE_F32) or (TypeId = GGML_TYPE_F16) or
    (TypeId = GGML_TYPE_BF16) or (TypeId = GGML_TYPE_Q8_0) or
    (TypeId = GGML_TYPE_Q2_K) or
    (TypeId = GGML_TYPE_Q3_K) or (TypeId = GGML_TYPE_Q4_K) or
    (TypeId = GGML_TYPE_Q5_K) or (TypeId = GGML_TYPE_Q6_K) or
    (TypeId = GGML_TYPE_Q4_0) or (TypeId = GGML_TYPE_Q4_1) or
    (TypeId = GGML_TYPE_Q5_0) or (TypeId = GGML_TYPE_Q5_1);
end;

// Decodes ElemCnt elements of ggml-encoded bytes at Raw into Outp as FP32.
// Raw must start on a block boundary and ElemCnt must be a whole number
// of blocks for quantized TypeIds - guaranteed by the callers, which only
// pass spans of whole ne[0]-rows for quantized dtypes. Coded by Claude (AI).
procedure DecodeGGMLSpan(TypeId: integer; Raw: PByte; ElemCnt: Int64;
  Outp: PSingle);
var
  BlockCnt, NumBlocksM1, BlockOfs, OutBase: Int64;
  Scale: single;
begin
  case TypeId of
    GGML_TYPE_F32:
      Move(Raw^, Outp^, ElemCnt * csNeuralFloatSize);
    GGML_TYPE_F16:
      // Rule #18: one TNNetVolume primitive over the whole span, so an AVX2
      // build widens 8 halves per iteration instead of branching per element.
      // ElemCnt is a whole number of rows bounded by the caller's chunking, so
      // it always fits an integer here.
      TNNetVolume.DecodeF16(TNeuralFloatArrPtr(Outp),
        TNeuralHalfArrPtr(Raw), integer(ElemCnt));
    GGML_TYPE_BF16:
      TNNetVolume.DecodeBF16(TNeuralFloatArrPtr(Outp),
        TNeuralHalfArrPtr(Raw), integer(ElemCnt));
    GGML_TYPE_Q8_0:
    begin
      // f16 scale d then 32 int8 quants per block; x = d * q. DequantizeInt8
      // is the exact inverse of the quantizer the int8 weight path uses, and
      // one block is four AVX2 iterations.
      NumBlocksM1 := (ElemCnt div GGUF_Q8_0_BLOCK_ELEMS) - 1;
      BlockOfs := 0;
      OutBase := 0;
      for BlockCnt := 0 to NumBlocksM1 do
      begin
        Scale := DecodeF16(PWord(Raw + BlockOfs)^);
        TNNetVolume.DequantizeInt8(TNeuralFloatArrPtr(@Outp[OutBase]),
          TNeuralInt8ArrPtr(Raw + BlockOfs + 2), GGUF_Q8_0_BLOCK_ELEMS, Scale);
        Inc(BlockOfs, GGUF_Q8_0_BLOCK_BYTES);
        Inc(OutBase, GGUF_Q8_0_BLOCK_ELEMS);
      end;
    end;
    GGML_TYPE_Q4_K:
      DequantizeQ4K(Raw, ElemCnt div GGUF_QK_K, Outp);
    GGML_TYPE_Q5_K:
      DequantizeQ5K(Raw, ElemCnt div GGUF_QK_K, Outp);
    GGML_TYPE_Q2_K:
      DequantizeQ2K(Raw, ElemCnt div GGUF_QK_K, Outp);
    GGML_TYPE_Q6_K:
      DequantizeQ6K(Raw, ElemCnt div GGUF_QK_K, Outp);
    GGML_TYPE_Q3_K:
      DequantizeQ3K(Raw, ElemCnt div GGUF_QK_K, Outp);
    GGML_TYPE_Q4_0:
      DequantizeQ4_0(Raw, ElemCnt div GGUF_QK_LEGACY, Outp);
    GGML_TYPE_Q4_1:
      DequantizeQ4_1(Raw, ElemCnt div GGUF_QK_LEGACY, Outp);
    GGML_TYPE_Q5_0:
      DequantizeQ5_0(Raw, ElemCnt div GGUF_QK_LEGACY, Outp);
    GGML_TYPE_Q5_1:
      DequantizeQ5_1(Raw, ElemCnt div GGUF_QK_LEGACY, Outp);
  end;
end;

procedure TNNetGGUFReader.ReadGGMLSpanInto(GGMLType: integer;
  FilePos, ElemCount: Int64; Dest: TNNetVolume; DestOfs: Int64);
var
  Stage: TBytes;
  Stream: TFileStream;
  BlockElems: integer;
  BlockBytes, ElemsPerChunk, Done, ThisElems: Int64;
begin
  if ElemCount <= 0 then exit;
  Stream := FStreams[0];
  Stream.Position := FilePos;
  if GGMLType = GGML_TYPE_F32 then
  begin
    // Native singles (TNeuralFloat = single, both little-endian): read
    // straight into the destination - no staging copy exists at all.
    ElemsPerChunk := NeuralLoaderStageBytes div csNeuralFloatSize;
    if ElemsPerChunk < 1 then ElemsPerChunk := 1;
    Done := 0;
    while Done < ElemCount do
    begin
      ThisElems := ElemCount - Done;
      if ThisElems > ElemsPerChunk then ThisElems := ElemsPerChunk;
      Stream.ReadBuffer(Dest.FData[DestOfs + Done],
        ThisElems * csNeuralFloatSize);
      Inc(Done, ThisElems);
    end;
    exit;
  end;
  BlockElems := GGMLBlockElems(GGMLType);
  BlockBytes := GGMLByteSize(GGMLType, BlockElems);
  ElemsPerChunk := (NeuralLoaderStageBytes div BlockBytes) * BlockElems;
  if ElemsPerChunk < BlockElems then ElemsPerChunk := BlockElems;
  if ElemsPerChunk > ElemCount then ElemsPerChunk := ElemCount;
  SetLength(Stage, GGMLByteSize(GGMLType, ElemsPerChunk));
  Done := 0;
  while Done < ElemCount do
  begin
    ThisElems := ElemCount - Done;
    if ThisElems > ElemsPerChunk then ThisElems := ElemsPerChunk;
    Stream.ReadBuffer(Stage[0], GGMLByteSize(GGMLType, ThisElems));
    DecodeGGMLSpan(GGMLType, PByte(@Stage[0]), ThisElems,
      PSingle(@Dest.FData[DestOfs + Done]));
    Inc(Done, ThisElems);
  end;
end;

function TNNetGGUFReader.CanStreamTensorRows(const pName: string): boolean;
var
  Idx: integer;
begin
  Idx := FindTensor(pName);
  if Idx < 0 then
    raise EGGUFError.CreateFmt(
      'gguf: tensor "%s" not found in %s', [pName, FFileName]);
  Result := GGMLRowStreamable(FGGMLTypes[Idx]);
  // De-interleave targets: only the 2-D projection form streams (rows map
  // 1:1 through the per-head permutation). The 1-D bias form permutes
  // single ELEMENTS along ne[0], which breaks the [*, ne[0]] row view -
  // it stays on LoadTensorFlat (biases are loaded whole anyway).
  if Result and (DeinterleaveHeadDimFor(pName) > 0) then
    Result := Length(FTensors[Idx].Shape) = 2;
  // Value-offset targets stay on LoadTensorFlat (whole-tensor loads).
  if Result and (ValueOffsetFor(pName) <> 0) then Result := false;
end;

function TNNetGGUFReader.ValidateRowStreamRange(const pName: string;
  FirstRow, RowCount, RowSize: integer;
  out Idx, GGMLType, HeadDim: integer): Int64;
var
  NumElements, InnerDim: Int64;
begin
  Idx := FindTensor(pName);
  if Idx < 0 then
    raise EGGUFError.CreateFmt(
      'gguf: tensor "%s" not found in %s', [pName, FFileName]);
  GGMLType := FGGMLTypes[Idx];
  if not GGMLRowStreamable(GGMLType) then
    raise EGGUFError.CreateFmt(
      'gguf: tensor "%s" has unsupported ggml dtype %s (supported: F32, ' +
      'F16, BF16, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q4_0, Q4_1, Q5_0, ' +
      'Q5_1): %s',
      [pName, GGMLTypeName(GGMLType), FFileName]);
  NumElements := ElementCount(pName);
  if (FirstRow < 0) or (RowCount <= 0) or (RowSize <= 0) or
     ((Int64(FirstRow) + RowCount) * RowSize > NumElements) then
    raise EGGUFError.CreateFmt(
      'gguf: rows %d..%d of RowSize=%d exceed the %d elements of "%s": %s',
      [FirstRow, FirstRow + RowCount - 1, RowSize, NumElements, pName,
       FFileName]);
  InnerDim := FTensors[Idx].Shape[High(FTensors[Idx].Shape)]; // ggml ne[0]
  HeadDim := DeinterleaveHeadDimFor(pName);
  // Quantized rows are only block-aligned at TRUE ne[0] boundaries, and
  // the de-interleave permutation is defined on true rows too - both need
  // RowSize = ne[0]. Plain F32/F16/BF16 without de-interleave is a raw
  // contiguous scalar range, so any RowSize consistent with the flat
  // element count (validated above) reads correctly and is allowed.
  if (RowSize <> InnerDim) and
     ((GGMLBlockElems(GGMLType) <> 1) or (HeadDim > 0)) then
    raise EGGUFError.CreateFmt(
      'gguf: row streaming on "%s" (%s%s) needs RowSize = the ' +
      'contiguous dimension %d, got %d: %s',
      [pName, GGMLTypeName(GGMLType), BoolToStr(HeadDim > 0,
       ', de-interleaved', ''), InnerDim, RowSize, FFileName]);
  if (HeadDim > 0) and (Length(FTensors[Idx].Shape) <> 2) then
    raise EGGUFError.CreateFmt(
      'gguf: row streaming cannot serve the de-interleaved 1-D ' +
      'tensor "%s" (%s) - use LoadTensorFlat: %s',
      [pName, ShapeAsString(pName), FFileName]);
  // With RowSize a whole number of blocks (= ne[0] for quantized dtypes;
  // any RowSize for the scalar F32/F16/BF16), row r spans exactly this many
  // bytes starting at DataBegin + r*Result.
  Result := GGMLByteSize(GGMLType, RowSize);
end;

function TNNetGGUFReader.CanStreamTensorPackedQ4_0(
  const pName: string): boolean;
var
  Idx: integer;
begin
  Idx := FindTensor(pName);
  if Idx < 0 then
    raise EGGUFError.CreateFmt(
      'gguf: tensor "%s" not found in %s', [pName, FFileName]);
  Result := FGGMLTypes[Idx] = GGML_TYPE_Q4_0;
  // Same restriction as CanStreamTensorRows: the 1-D bias form permutes
  // single elements along ne[0], which is not a row view.
  if Result and (DeinterleaveHeadDimFor(pName) > 0) then
    Result := Length(FTensors[Idx].Shape) = 2;
  if Result and (ValueOffsetFor(pName) <> 0) then Result := false;
end;

procedure TNNetGGUFReader.LoadTensorPackedRowsQ4_0(const pName: string;
  FirstRow, RowCount, RowSize: integer; Dest: TNNetVolumeQuant4);
var
  Idx, GGMLType, HeadDim, BlockIdx, MaxBlockPos, RowCountM1: integer;
  RowBytes, TensorBase, TotalRows: Int64;
  dr, r, SrcRow, HeadIdx, LoadedHead, BufFirstRow, RowsInHead: Int64;
  RawBytes: TBytes;
  SrcBlock: PByte;
  DestPacked: TNeuralByteArrPtr;
  DestScales: TNeuralFloatArrPtr;
begin
  RowBytes := ValidateRowStreamRange(pName, FirstRow, RowCount, RowSize,
    Idx, GGMLType, HeadDim);
  if GGMLType <> GGML_TYPE_Q4_0 then
    raise EGGUFError.CreateFmt(
      'gguf: LoadTensorPackedRowsQ4_0 on "%s" needs a Q4_0 tensor, got %s: %s',
      [pName, GGMLTypeName(GGMLType), FFileName]);
  if ValueOffsetFor(pName) <> 0 then
    raise EGGUFError.CreateFmt(
      'gguf: packed rows cannot carry the value offset registered for "%s" ' +
      '- use LoadTensorFlat: %s', [pName, FFileName]);
  Dest.ReSize(RowCount, 1, RowSize);
  MaxBlockPos := Dest.BlocksPerRow - 1;
  TensorBase := FDataStarts[0] + FTensors[Idx].DataBegin;
  TotalRows := ElementCount(pName) div RowSize;
  RowCountM1 := RowCount - 1;
  BufFirstRow := FirstRow;
  if HeadDim = 0 then
  begin
    // Contiguous stored rows: one sequential ranged read of the whole
    // request (the caller chunks it).
    SetLength(RawBytes, Int64(RowCount) * RowBytes);
    FStreams[0].Position := TensorBase + Int64(FirstRow) * RowBytes;
    FStreams[0].ReadBuffer(RawBytes[0], Int64(RowCount) * RowBytes);
  end
  else
    // De-interleaved q/k projection: the permutation never leaves the
    // HeadDim-row head, so one read per head serves every row inside it.
    SetLength(RawBytes, Int64(HeadDim) * RowBytes);
  LoadedHead := -1;
  for dr := 0 to RowCountM1 do
  begin
    r := Int64(FirstRow) + dr;
    SrcRow := r;
    if HeadDim > 0 then
    begin
      HeadIdx := r div HeadDim;
      if HeadIdx <> LoadedHead then
      begin
        BufFirstRow := HeadIdx * HeadDim;
        RowsInHead := HeadDim;
        if BufFirstRow + RowsInHead > TotalRows then
          RowsInHead := TotalRows - BufFirstRow;
        FStreams[0].Position := TensorBase + BufFirstRow * RowBytes;
        FStreams[0].ReadBuffer(RawBytes[0], RowsInHead * RowBytes);
        LoadedHead := HeadIdx;
      end;
      SrcRow := GGUFDeinterleavedSrcRow(r, HeadDim);
    end;
    SrcBlock := PByte(@RawBytes[(SrcRow - BufFirstRow) * RowBytes]);
    DestPacked := Dest.GetRawPtr(integer(dr), 0);
    DestScales := Dest.GetScaleRowPtr(integer(dr), 0);
    // Block layout (18 bytes): f16 d, then the 16 packed bytes the int4
    // container stores verbatim. DecodeF16 is the widening DequantizeQ4_0
    // applies, so the scales are bit-identical to a dequantized load.
    for BlockIdx := 0 to MaxBlockPos do
    begin
      DestScales^[BlockIdx] := DecodeF16(PWord(SrcBlock)^);
      Move((SrcBlock + 2)^,
        DestPacked^[BlockIdx * TNNetVolumeQuant4.PackedBlockBytes],
        TNNetVolumeQuant4.PackedBlockBytes);
      Inc(SrcBlock, GGUF_Q4_0_BLOCK_BYTES);
    end;
  end;
end;

procedure TNNetGGUFReader.LoadTensorRowsFlat(const pName: string;
  FirstRow, RowCount, RowSize: integer; Dest: TNNetVolume);
var
  Idx, GGMLType, HeadDim: integer;
  NumElements, ElemCount, RowBytes: Int64;
  dr, r, SrcRow, RowCountM1, TensorBase, DstOfs: Int64;
  TotalRows, HeadIdx, LoadedHead, HeadFirstRow, RowsInHead: Int64;
  RawBytes: TBytes;
  ValueOffset: TNeuralFloat;
begin
  RowBytes := ValidateRowStreamRange(pName, FirstRow, RowCount, RowSize,
    Idx, GGMLType, HeadDim);
  NumElements := ElementCount(pName);
  ElemCount := Int64(RowCount) * RowSize;
  if ElemCount > High(integer) then
    raise EGGUFError.CreateFmt(
      'gguf: row range of "%s" is too large (%d elements): %s',
      [pName, ElemCount, FFileName]);
  Dest.ReSize(integer(ElemCount), 1, 1);
  RowCountM1 := RowCount - 1;
  if HeadDim = 0 then
  begin
    // Contiguous stored rows: one sequential ranged read, decoded in
    // bounded chunks straight into the destination.
    ReadGGMLSpanInto(GGMLType, FDataStarts[0] + FTensors[Idx].DataBegin +
      Int64(FirstRow) * RowBytes, ElemCount, Dest, 0);
  end
  else
  begin
    // De-interleaved q/k projection: serve HF rotate_half order. The HF
    // row r lives at stored row SrcRow per llama.cpp's per-head permute
    // (hf_row[p] = stored[2p], hf_row[p + HeadDim/2] = stored[2p+1]) -
    // the same mapping LoadTensorFlat applies, here used to LOCATE each
    // row instead of shuffling a full-tensor copy. The permutation never
    // leaves the HeadDim-row head, so one sequential read of the whole
    // head serves every destination row inside it: HeadDim scattered
    // seek+read pairs collapse into a single contiguous read, and the
    // over-read is bounded by the two partial heads at the ends.
    TotalRows := NumElements div RowSize;
    SetLength(RawBytes, Int64(HeadDim) * RowBytes);
    TensorBase := FDataStarts[0] + FTensors[Idx].DataBegin;
    DstOfs := 0;
    LoadedHead := -1;
    HeadFirstRow := 0;
    for dr := 0 to RowCountM1 do
    begin
      r := Int64(FirstRow) + dr;
      HeadIdx := r div HeadDim;
      if HeadIdx <> LoadedHead then
      begin
        HeadFirstRow := HeadIdx * HeadDim;
        RowsInHead := HeadDim;
        if HeadFirstRow + RowsInHead > TotalRows then
          RowsInHead := TotalRows - HeadFirstRow;
        FStreams[0].Position := TensorBase + HeadFirstRow * RowBytes;
        FStreams[0].ReadBuffer(RawBytes[0], RowsInHead * RowBytes);
        LoadedHead := HeadIdx;
      end;
      SrcRow := GGUFDeinterleavedSrcRow(r, HeadDim);
      DecodeGGMLSpan(GGMLType,
        PByte(@RawBytes[(SrcRow - HeadFirstRow) * RowBytes]), RowSize,
        PSingle(@Dest.FData[DstOfs]));
      Inc(DstOfs, RowSize);
    end;
  end;
  ValueOffset := ValueOffsetFor(pName);
  if ValueOffset <> 0 then Dest.Add(ValueOffset);
end;

procedure TNNetGGUFReader.LoadTensorFlat(const pName: string;
  Dest: TNNetVolume);
var
  Idx, GGMLType, HeadDim: integer;
  ValueOffset: TNeuralFloat;
  NumElements: Int64;
  Rows, RowLen, r, SrcRow, RowBytes, rRowLen, RowsM1: Int64;
  Tmp: array of TNeuralFloat;
begin
  Idx := FindTensor(pName);
  if Idx < 0 then
    raise EGGUFError.CreateFmt(
      'gguf: tensor "%s" not found in %s', [pName, FFileName]);
  GGMLType := FGGMLTypes[Idx];
  if not GGMLRowStreamable(GGMLType) then
    raise EGGUFError.CreateFmt(
      'gguf: tensor "%s" has unsupported ggml dtype %s (supported: F32, ' +
      'F16, BF16, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q4_0, Q4_1, Q5_0, ' +
      'Q5_1): %s',
      [pName, GGMLTypeName(GGMLType), FFileName]);
  NumElements := ElementCount(pName);
  if NumElements > High(integer) then
    raise EGGUFError.CreateFmt(
      'gguf: tensor "%s" is too large (%d elements): %s',
      [pName, NumElements, FFileName]);
  // Registered q/k projections: undo llama.cpp's per-head interleaved-rotary
  // row permutation so the served rows are in HF rotate_half order.
  HeadDim := DeinterleaveHeadDimFor(pName);
  if (NumElements > 0) and (HeadDim > 0) and
     (Length(FTensors[Idx].Shape) = 2) then
  begin
    // The 2-D form is exactly what LoadTensorRowsFlat serves: it applies the
    // permutation while LOCATING each row, so the whole tensor arrives in HF
    // order with no second full copy and no post-hoc shuffle.
    Rows := FTensors[Idx].Shape[0];
    LoadTensorRowsFlat(pName, 0, integer(Rows),
      integer(NumElements div Rows), Dest);
  end
  else
  begin
    Dest.ReSize(integer(NumElements), 1, 1);
    if NumElements = 0 then exit;
    ReadGGMLSpanInto(GGMLType, FDataStarts[0] + FTensors[Idx].DataBegin,
      NumElements, Dest, 0);
    if HeadDim > 0 then
    begin
      // 1-D bias form: the permutation runs over single ELEMENTS along ne[0],
      // which is not a row view, so it is shuffled after the decode. These
      // targets are bias vectors, so the temporary is negligible.
      Rows := FTensors[Idx].Shape[0];
      RowLen := NumElements div Rows;
      SetLength(Tmp, NumElements);
      Move(Dest.FData[0], Tmp[0], NumElements * csNeuralFloatSize);
      RowsM1 := Rows - 1;
      RowBytes := RowLen * csNeuralFloatSize;   // invariant, hoisted (#5)
      rRowLen := 0;                             // = r * RowLen, carried (#6)
      for r := 0 to RowsM1 do
      begin
        SrcRow := GGUFDeinterleavedSrcRow(r, HeadDim);
        Move(Tmp[SrcRow * RowLen], Dest.FData[rRowLen], RowBytes);
        Inc(rRowLen, RowLen);
      end;
    end;
    // The 2-D branch above gets the offset from LoadTensorRowsFlat.
    ValueOffset := ValueOffsetFor(pName);
    if ValueOffset <> 0 then Dest.Add(ValueOffset);
  end;
end;

{ TNNetGGUFWriter }

constructor TNNetGGUFWriter.Create(const pFileName: string);
begin
  inherited Create;
  FFileName := pFileName;
  FAlignment := 32;
  FSaved := false;
end;

destructor TNNetGGUFWriter.Destroy;
begin
  inherited Destroy;
end;

function TNNetGGUFWriter.FindMeta(const pKey: string): integer;
var
  i, MetaHi: integer;
begin
  MetaHi := High(FMeta);
  for i := 0 to MetaHi do
    if FMeta[i].Key = pKey then exit(i);
  Result := -1;
end;

function TNNetGGUFWriter.FindTensor(const pName: string): integer;
var
  i, TensorsHi: integer;
begin
  TensorsHi := High(FTensors);
  for i := 0 to TensorsHi do
    if FTensors[i].Name = pName then exit(i);
  Result := -1;
end;

procedure TNNetGGUFWriter.AddMeta(const Meta: TGGUFMetaValue);
begin
  if Meta.Key = '' then
    raise EGGUFError.Create('gguf writer: empty metadata key.');
  if FindMeta(Meta.Key) >= 0 then
    raise EGGUFError.CreateFmt(
      'gguf writer: duplicate metadata key "%s".', [Meta.Key]);
  SetLength(FMeta, Length(FMeta) + 1);
  FMeta[High(FMeta)] := Meta;
end;

procedure TNNetGGUFWriter.AddMetaUInt32(const pKey: string; Value: cardinal);
var
  M: TGGUFMetaValue;
begin
  M := Default(TGGUFMetaValue);
  M.Key := pKey; M.ValueType := GGUF_TYPE_UINT32; M.IntVal := Value;
  AddMeta(M);
end;

procedure TNNetGGUFWriter.AddMetaInt32(const pKey: string; Value: integer);
var
  M: TGGUFMetaValue;
begin
  M := Default(TGGUFMetaValue);
  M.Key := pKey; M.ValueType := GGUF_TYPE_INT32; M.IntVal := Value;
  AddMeta(M);
end;

procedure TNNetGGUFWriter.AddMetaUInt64(const pKey: string; Value: QWord);
var
  M: TGGUFMetaValue;
begin
  M := Default(TGGUFMetaValue);
  M.Key := pKey; M.ValueType := GGUF_TYPE_UINT64; M.IntVal := Int64(Value);
  AddMeta(M);
end;

procedure TNNetGGUFWriter.AddMetaFloat32(const pKey: string; Value: single);
var
  M: TGGUFMetaValue;
begin
  M := Default(TGGUFMetaValue);
  M.Key := pKey; M.ValueType := GGUF_TYPE_FLOAT32; M.FloatVal := Value;
  AddMeta(M);
end;

procedure TNNetGGUFWriter.AddMetaBool(const pKey: string; Value: boolean);
var
  M: TGGUFMetaValue;
begin
  M := Default(TGGUFMetaValue);
  M.Key := pKey; M.ValueType := GGUF_TYPE_BOOL;
  M.BoolVal := Value;
  if Value then M.IntVal := 1 else M.IntVal := 0;
  AddMeta(M);
end;

procedure TNNetGGUFWriter.AddMetaString(const pKey, pValue: string);
var
  M: TGGUFMetaValue;
begin
  M := Default(TGGUFMetaValue);
  M.Key := pKey; M.ValueType := GGUF_TYPE_STRING; M.StrVal := pValue;
  AddMeta(M);
end;

procedure TNNetGGUFWriter.AddMetaStringArray(const pKey: string;
  const Values: array of string);
var
  M: TGGUFMetaValue;
  i, ValuesHi: integer;
begin
  M := Default(TGGUFMetaValue);
  M.Key := pKey; M.ValueType := GGUF_TYPE_ARRAY;
  M.ArrElemType := GGUF_TYPE_STRING;
  SetLength(M.ArrStr, Length(Values));
  ValuesHi := High(Values);
  for i := 0 to ValuesHi do M.ArrStr[i] := Values[i];
  AddMeta(M);
end;

procedure TNNetGGUFWriter.AddMetaFloat32Array(const pKey: string;
  const Values: array of single);
var
  M: TGGUFMetaValue;
  i, ValuesHi: integer;
begin
  M := Default(TGGUFMetaValue);
  M.Key := pKey; M.ValueType := GGUF_TYPE_ARRAY;
  M.ArrElemType := GGUF_TYPE_FLOAT32;
  SetLength(M.ArrNum, Length(Values));
  SetLength(M.ArrInt, Length(Values));
  ValuesHi := High(Values);
  for i := 0 to ValuesHi do M.ArrNum[i] := Values[i];
  AddMeta(M);
end;

procedure TNNetGGUFWriter.AddMetaInt32Array(const pKey: string;
  const Values: array of Int64);
var
  M: TGGUFMetaValue;
  i, ValuesHi: integer;
begin
  M := Default(TGGUFMetaValue);
  M.Key := pKey; M.ValueType := GGUF_TYPE_ARRAY;
  M.ArrElemType := GGUF_TYPE_INT32;
  SetLength(M.ArrInt, Length(Values));
  SetLength(M.ArrNum, Length(Values));
  ValuesHi := High(Values);
  for i := 0 to ValuesHi do M.ArrInt[i] := Values[i];
  AddMeta(M);
end;

procedure TNNetGGUFWriter.AddTensorFlat(const pName: string;
  const pShape: array of Int64; Src: TNNetVolume; pDType: TGGUFWriteDType);
var
  Idx, i, ContigDim: integer;
  NumElements, NumBlocks, b, e: Int64;
  ElemBase, ByteBase: Int64;
  QuantPtr: PShortInt;
  ScalePtr: PWord;
  AbsMax, V, Scale, InvScale, Q: single;
  Pending: TGGUFPendingTensor;
  pShapeHi, Q4RowBlocksM1: integer;
  NumBlocksM1, Q8ElemsM1, NumRows, NumRowsM1: Int64;
  Q4Row: TNNetVolumeQuant4;
begin
  if FSaved then
    raise EGGUFError.Create('gguf writer: AddTensorFlat after SaveToFile.');
  if pName = '' then
    raise EGGUFError.Create('gguf writer: empty tensor name.');
  if FindTensor(pName) >= 0 then
    raise EGGUFError.CreateFmt(
      'gguf writer: duplicate tensor name "%s".', [pName]);
  if Length(pShape) = 0 then
    raise EGGUFError.CreateFmt(
      'gguf writer: tensor "%s" needs at least one dimension.', [pName]);
  NumElements := 1;
  pShapeHi := High(pShape);
  for i := 0 to pShapeHi do
  begin
    if pShape[i] <= 0 then
      raise EGGUFError.CreateFmt(
        'gguf writer: tensor "%s" has a non-positive dimension %d.',
        [pName, pShape[i]]);
    NumElements := NumElements * pShape[i];
  end;
  if NumElements <> Src.Size then
    raise EGGUFError.CreateFmt(
      'gguf writer: tensor "%s" shape implies %d elements but the source ' +
      'holds %d.', [pName, NumElements, Src.Size]);
  Q8ElemsM1 := GGUF_Q8_0_BLOCK_ELEMS - 1;

  Pending := Default(TGGUFPendingTensor);
  Pending.Name := pName;
  SetLength(Pending.Shape, Length(pShape));
  for i := 0 to pShapeHi do Pending.Shape[i] := pShape[i];

  case pDType of
    gwF32:
    begin
      Pending.GGMLType := GGML_TYPE_F32;
      SetLength(Pending.Data, NumElements * 4);
      // Bit-exact contiguous copy (TNeuralFloat = single).
      Move(Src.FData[0], Pending.Data[0], NumElements * csNeuralFloatSize);
    end;
    gwF16:
    begin
      Pending.GGMLType := GGML_TYPE_F16;
      SetLength(Pending.Data, NumElements * 2);
      // Rule #18: one TNNetVolume primitive over the whole tensor, so an AVX2
      // build narrows 8 singles per iteration through F16C. NumElements is
      // checked equal to Src.Size above, so it fits an integer.
      TNNetVolume.EncodeF16(TNeuralHalfArrPtr(@Pending.Data[0]),
        TNeuralFloatArrPtr(@Src.FData[0]), integer(NumElements));
    end;
    gwBF16:
    begin
      Pending.GGMLType := GGML_TYPE_BF16;
      SetLength(Pending.Data, NumElements * 2);
      TNNetVolume.EncodeBF16(TNeuralHalfArrPtr(@Pending.Data[0]),
        TNeuralFloatArrPtr(@Src.FData[0]), integer(NumElements));
    end;
    gwQ8_0:
    begin
      ContigDim := integer(pShape[High(pShape)]);
      if (ContigDim mod GGUF_Q8_0_BLOCK_ELEMS) <> 0 then
        raise EGGUFError.CreateFmt(
          'gguf writer: tensor "%s" is Q8_0 but its contiguous dimension ' +
          '%d is not a multiple of the block size %d.',
          [pName, ContigDim, GGUF_Q8_0_BLOCK_ELEMS]);
      Pending.GGMLType := GGML_TYPE_Q8_0;
      NumBlocks := NumElements div GGUF_Q8_0_BLOCK_ELEMS;
      NumBlocksM1 := NumBlocks - 1;
      SetLength(Pending.Data, NumBlocks * GGUF_Q8_0_BLOCK_BYTES);
      ElemBase := 0;                   // = b * GGUF_Q8_0_BLOCK_ELEMS, carried (#6)
      ByteBase := 0;                   // = b * GGUF_Q8_0_BLOCK_BYTES, carried (#6)
      for b := 0 to NumBlocksM1 do
      begin
        // ggml quantize_row_q8_0: scale = max|x| / 127, quants = round(x/scale)
        // clamped to int8; the scale is stored as f16. Mirrors gguf's
        // quants.quantize(..., Q8_0) so a reader round-trip is bit-stable.
        AbsMax := 0;
        for i := 0 to Q8ElemsM1 do
        begin
          V := Abs(Src.FData[ElemBase + i]);
          if V > AbsMax then AbsMax := V;
        end;
        Scale := AbsMax / 127.0;
        if Scale = 0 then InvScale := 0 else InvScale := 1.0 / Scale;
        ScalePtr := PWord(@Pending.Data[ByteBase]);
        ScalePtr^ := EncodeF16(Scale);
        QuantPtr := PShortInt(@Pending.Data[ByteBase + 2]);
        for i := 0 to Q8ElemsM1 do
        begin
          Q := Src.FData[ElemBase + i] * InvScale;
          // round-half-away-from-zero then clamp to [-127, 127]
          if Q >= 0 then e := Trunc(Q + 0.5) else e := Trunc(Q - 0.5);
          if e > 127 then e := 127;
          if e < -127 then e := -127;
          QuantPtr^ := ShortInt(e);
          Inc(QuantPtr);
        end;
        Inc(ElemBase, GGUF_Q8_0_BLOCK_ELEMS);
        Inc(ByteBase, GGUF_Q8_0_BLOCK_BYTES);
      end;
    end;
    gwQ4_0:
    begin
      ContigDim := integer(pShape[High(pShape)]);
      if (ContigDim mod GGUF_QK_LEGACY) <> 0 then
        raise EGGUFError.CreateFmt(
          'gguf writer: tensor "%s" is Q4_0 but its contiguous dimension ' +
          '%d is not a multiple of the block size %d.',
          [pName, ContigDim, GGUF_QK_LEGACY]);
      Pending.GGMLType := GGML_TYPE_Q4_0;
      NumBlocks := NumElements div GGUF_QK_LEGACY;
      NumBlocksM1 := NumBlocks - 1;
      SetLength(Pending.Data, NumBlocks * GGUF_Q4_0_BLOCK_BYTES);
      // The Q4_0 rule and the packed nibble order live in
      // TNNetVolumeQuant4.QuantizeRow (scale = max/-8, low nibbles hold
      // elements 0..15), which is the layout ggml stores after the f16 d.
      Q4Row := TNNetVolumeQuant4.Create(1, 1, ContigDim);
      try
        ElemBase := 0;
        ByteBase := 0;
        Q4RowBlocksM1 := Q4Row.BlocksPerRow - 1;
        NumRows := NumElements div ContigDim;
        NumRowsM1 := NumRows - 1;
        for b := 0 to NumRowsM1 do
        begin
          Q4Row.QuantizeRow(0, 0, TNeuralFloatArrPtr(@Src.FData[ElemBase]));
          for i := 0 to Q4RowBlocksM1 do
          begin
            ScalePtr := PWord(@Pending.Data[ByteBase]);
            ScalePtr^ := EncodeF16(Q4Row.ScaleData.FData[i]);
            Move(Q4Row.FData[i * TNNetVolumeQuant4.PackedBlockBytes],
              Pending.Data[ByteBase + 2],
              TNNetVolumeQuant4.PackedBlockBytes);
            Inc(ByteBase, GGUF_Q4_0_BLOCK_BYTES);
          end;
          Inc(ElemBase, ContigDim);
        end;
      finally
        Q4Row.Free;
      end;
    end;
  end;

  Idx := Length(FTensors);
  SetLength(FTensors, Idx + 1);
  FTensors[Idx] := Pending;
end;

procedure TNNetGGUFWriter.AddTensorFlatInt8(const pName: string;
  const pShape: array of Int64; const pCodes: array of ShortInt;
  const pScales: array of single; NumRows, VS: integer);
var
  Idx, i, ContigDim, r, AbsMaxCode, c: integer;
  NumElements, NumBlocks, RowBlocks, b, RowBase, BlockBase, e: Int64;
  DataByteBase: Int64;
  QuantPtr: PShortInt;
  ScalePtr: PWord;
  Scale, Q: single;
  Pending: TGGUFPendingTensor;
  pShapeHi, NumRowsM1: integer;
  RowBlocksM1, Q8ElemsM1: Int64;
begin
  if FSaved then
    raise EGGUFError.Create('gguf writer: AddTensorFlatInt8 after SaveToFile.');
  if pName = '' then
    raise EGGUFError.Create('gguf writer: empty tensor name.');
  if FindTensor(pName) >= 0 then
    raise EGGUFError.CreateFmt(
      'gguf writer: duplicate tensor name "%s".', [pName]);
  if Length(pShape) = 0 then
    raise EGGUFError.CreateFmt(
      'gguf writer: tensor "%s" needs at least one dimension.', [pName]);
  if (NumRows <= 0) or (VS <= 0) then
    raise EGGUFError.CreateFmt(
      'gguf writer: tensor "%s" int8 source has non-positive geometry ' +
      '(%d rows x %d).', [pName, NumRows, VS]);
  NumElements := 1;
  pShapeHi := High(pShape);
  Q8ElemsM1 := GGUF_Q8_0_BLOCK_ELEMS - 1;
  for i := 0 to pShapeHi do
  begin
    if pShape[i] <= 0 then
      raise EGGUFError.CreateFmt(
        'gguf writer: tensor "%s" has a non-positive dimension %d.',
        [pName, pShape[i]]);
    NumElements := NumElements * pShape[i];
  end;
  if NumElements <> Int64(NumRows) * VS then
    raise EGGUFError.CreateFmt(
      'gguf writer: tensor "%s" shape implies %d elements but the int8 ' +
      'source holds %d rows x %d = %d.',
      [pName, NumElements, NumRows, VS, Int64(NumRows) * VS]);
  if Length(pCodes) < NumRows * VS then
    raise EGGUFError.CreateFmt(
      'gguf writer: tensor "%s" int8 source has %d codes, expected %d.',
      [pName, Length(pCodes), NumRows * VS]);
  if Length(pScales) < NumRows then
    raise EGGUFError.CreateFmt(
      'gguf writer: tensor "%s" int8 source has %d scales, expected %d.',
      [pName, Length(pScales), NumRows]);
  // The int8 storage is per-row symmetric; a Q8_0 32-block must stay inside
  // one row so its f16 scale derives from a single row scale. The contiguous
  // (last) dimension MUST equal the int8 vector size AND be a 32 multiple.
  ContigDim := integer(pShape[High(pShape)]);
  if ContigDim <> VS then
    raise EGGUFError.CreateFmt(
      'gguf writer: tensor "%s" Q8_0-from-int8 needs the contiguous ' +
      'dimension (%d) to equal the int8 vector size (%d) so 32-blocks do ' +
      'not cross row boundaries.', [pName, ContigDim, VS]);
  if (VS mod GGUF_Q8_0_BLOCK_ELEMS) <> 0 then
    raise EGGUFError.CreateFmt(
      'gguf writer: tensor "%s" is Q8_0 but its contiguous dimension %d is ' +
      'not a multiple of the block size %d.',
      [pName, VS, GGUF_Q8_0_BLOCK_ELEMS]);

  Pending := Default(TGGUFPendingTensor);
  Pending.Name := pName;
  SetLength(Pending.Shape, Length(pShape));
  for i := 0 to pShapeHi do Pending.Shape[i] := pShape[i];
  Pending.GGMLType := GGML_TYPE_Q8_0;
  NumBlocks := NumElements div GGUF_Q8_0_BLOCK_ELEMS;
  SetLength(Pending.Data, NumBlocks * GGUF_Q8_0_BLOCK_BYTES);
  RowBlocks := VS div GGUF_Q8_0_BLOCK_ELEMS;
  NumRowsM1 := NumRows - 1;
  RowBlocksM1 := RowBlocks - 1;
  DataByteBase := 0;                 // = (r*RowBlocks + b) * BLOCK_BYTES, carried (#6)
  for r := 0 to NumRowsM1 do
  begin
    RowBase := Int64(r) * VS;
    BlockBase := RowBase;            // = RowBase + b * BLOCK_ELEMS, carried (#6)
    for b := 0 to RowBlocksM1 do
    begin
      // Per-block absmax over the int8 CODES; the true FP32 value is
      // code * RowScale, so max|x| = AbsMaxCode * RowScale and the Q8_0
      // block scale = max|x|/127. The row scale rides into d only; the
      // quants q[i] = round(code[i]*127 / AbsMaxCode) are scale-invariant.
      AbsMaxCode := 0;
      for i := 0 to Q8ElemsM1 do
      begin
        c := pCodes[BlockBase + i];
        if c < 0 then c := -c;
        if c > AbsMaxCode then AbsMaxCode := c;
      end;
      Scale := (AbsMaxCode * pScales[r]) / 127.0;
      ScalePtr := PWord(@Pending.Data[DataByteBase]);
      ScalePtr^ := EncodeF16(Scale);
      QuantPtr := PShortInt(@Pending.Data[DataByteBase + 2]);
      // AbsMaxCode = 0 is invariant across the block: a zero block quantizes
      // to all-zero quants (the divide/round/clamp never runs).
      if AbsMaxCode = 0 then
      begin
        for i := 0 to Q8ElemsM1 do
        begin
          QuantPtr^ := 0;
          Inc(QuantPtr);
        end;
      end
      else
      begin
        for i := 0 to Q8ElemsM1 do
        begin
          Q := (pCodes[BlockBase + i] * 127.0) / AbsMaxCode;
          // round-half-away-from-zero then clamp to [-127, 127]
          if Q >= 0 then e := Trunc(Q + 0.5) else e := Trunc(Q - 0.5);
          if e > 127 then e := 127;
          if e < -127 then e := -127;
          QuantPtr^ := ShortInt(e);
          Inc(QuantPtr);
        end;
      end;
      Inc(BlockBase, GGUF_Q8_0_BLOCK_ELEMS);
      Inc(DataByteBase, GGUF_Q8_0_BLOCK_BYTES);
    end;
  end;

  Idx := Length(FTensors);
  SetLength(FTensors, Idx + 1);
  FTensors[Idx] := Pending;
end;

function TNNetGGUFWriter.Count: integer;
begin
  Result := Length(FTensors);
end;

procedure TNNetGGUFWriter.WriteHeaderString(Stream: TStream;
  const S: string);
var
  Len: QWord;
begin
  Len := Length(S);
  Stream.WriteBuffer(Len, 8);
  if Len > 0 then Stream.WriteBuffer(S[1], Len);
end;

procedure TNNetGGUFWriter.WriteMetaValue(Stream: TStream;
  const Meta: TGGUFMetaValue);
var
  U8: byte;
  U32: cardinal;
  U64: QWord;
  Cnt: QWord;
  i, CntM1: integer;
  ElemType: cardinal;

  procedure WriteScalar(TypeId: integer; const M: TGGUFMetaValue;
    StrIdx, NumIdx: integer);
  var
    lU8: byte;
    lU32: cardinal;
    lU64: QWord;
    lF32: single;
  begin
    case TypeId of
      GGUF_TYPE_UINT8, GGUF_TYPE_INT8, GGUF_TYPE_BOOL:
        begin lU8 := byte(M.IntVal); Stream.WriteBuffer(lU8, 1); end;
      GGUF_TYPE_UINT16, GGUF_TYPE_INT16:
        begin lU32 := cardinal(M.IntVal);
          Stream.WriteBuffer(lU32, 2); end;
      GGUF_TYPE_UINT32, GGUF_TYPE_INT32:
        begin lU32 := cardinal(M.IntVal);
          Stream.WriteBuffer(lU32, 4); end;
      GGUF_TYPE_UINT64, GGUF_TYPE_INT64:
        begin lU64 := QWord(M.IntVal); Stream.WriteBuffer(lU64, 8); end;
      GGUF_TYPE_FLOAT32:
        begin
          if NumIdx >= 0 then lF32 := M.ArrNum[NumIdx] else lF32 := M.FloatVal;
          Stream.WriteBuffer(lF32, 4);
        end;
      GGUF_TYPE_STRING:
        if StrIdx >= 0 then WriteHeaderString(Stream, M.ArrStr[StrIdx])
        else WriteHeaderString(Stream, M.StrVal);
      else
        raise EGGUFError.CreateFmt(
          'gguf writer: cannot write metadata "%s" value type %d.',
          [M.Key, TypeId]);
    end;
  end;

begin
  if Meta.ValueType = GGUF_TYPE_ARRAY then
  begin
    ElemType := cardinal(Meta.ArrElemType);
    Stream.WriteBuffer(ElemType, 4);
    if Meta.ArrElemType = GGUF_TYPE_STRING then
      Cnt := Length(Meta.ArrStr)
    else
      Cnt := Length(Meta.ArrInt);
    if Meta.ArrElemType = GGUF_TYPE_FLOAT32 then
      Cnt := Length(Meta.ArrNum);
    Stream.WriteBuffer(Cnt, 8);
    CntM1 := integer(Cnt) - 1;
    for i := 0 to CntM1 do
    begin
      case Meta.ArrElemType of
        GGUF_TYPE_STRING: WriteScalar(GGUF_TYPE_STRING, Meta, i, -1);
        GGUF_TYPE_FLOAT32: WriteScalar(GGUF_TYPE_FLOAT32, Meta, -1, i);
        GGUF_TYPE_UINT32, GGUF_TYPE_INT32:
          begin U32 := cardinal(Meta.ArrInt[i]); Stream.WriteBuffer(U32, 4); end;
        GGUF_TYPE_UINT64, GGUF_TYPE_INT64:
          begin U64 := QWord(Meta.ArrInt[i]); Stream.WriteBuffer(U64, 8); end;
        GGUF_TYPE_UINT8, GGUF_TYPE_INT8, GGUF_TYPE_BOOL:
          begin U8 := byte(Meta.ArrInt[i]); Stream.WriteBuffer(U8, 1); end;
        else
          raise EGGUFError.CreateFmt(
            'gguf writer: cannot write array element type %d for "%s".',
            [Meta.ArrElemType, Meta.Key]);
      end;
    end;
  end
  else
    WriteScalar(Meta.ValueType, Meta, -1, -1);
end;

procedure TNNetGGUFWriter.SaveToFile;
var
  Stream: TFileStream;
  Magic, U32: cardinal;
  U64, Offset: QWord;
  TensorCount, KVCount: QWord;
  i, j, NDims: integer;
  MetaHi, TensorsHi, NDimsM1: integer;
  Pad: array of byte;
  PadLen: Int64;
  HeaderEnd, DataStart: Int64;
begin
  if FSaved then
    raise EGGUFError.Create('gguf writer: SaveToFile called twice.');
  FSaved := true;
  if (FAlignment < 1) or ((FAlignment and (FAlignment - 1)) <> 0) then
    raise EGGUFError.CreateFmt(
      'gguf writer: alignment %d is not a positive power of two.',
      [FAlignment]);
  Stream := TFileStream.Create(FFileName, fmCreate);
  try
    // ---- header ----
    Magic := $46554747; // 'GGUF' little-endian
    Stream.WriteBuffer(Magic, 4);
    U32 := 3; // version 3
    Stream.WriteBuffer(U32, 4);
    TensorCount := Length(FTensors);
    KVCount := Length(FMeta);
    Stream.WriteBuffer(TensorCount, 8);
    Stream.WriteBuffer(KVCount, 8);

    // ---- metadata KV pairs ----
    MetaHi := High(FMeta);
    for i := 0 to MetaHi do
    begin
      WriteHeaderString(Stream, FMeta[i].Key);
      U32 := cardinal(FMeta[i].ValueType);
      Stream.WriteBuffer(U32, 4);
      WriteMetaValue(Stream, FMeta[i]);
    end;

    // ---- tensor infos (offsets computed below, relative to data section) ----
    // First pass: compute each tensor's aligned offset into the data blob.
    Offset := 0;
    TensorsHi := High(FTensors);
    for i := 0 to TensorsHi do
    begin
      WriteHeaderString(Stream, FTensors[i].Name);
      NDims := Length(FTensors[i].Shape);
      NDimsM1 := NDims - 1;
      U32 := cardinal(NDims);
      Stream.WriteBuffer(U32, 4);
      // ggml stores the contiguous axis FIRST: reverse the row-major shape.
      for j := 0 to NDimsM1 do
      begin
        U64 := QWord(FTensors[i].Shape[NDims - 1 - j]);
        Stream.WriteBuffer(U64, 8);
      end;
      U32 := cardinal(FTensors[i].GGMLType);
      Stream.WriteBuffer(U32, 4);
      Stream.WriteBuffer(Offset, 8);
      // Advance the data offset, aligning each tensor to FAlignment.
      Inc(Offset, QWord(Length(FTensors[i].Data)));
      Offset := ((Offset + QWord(FAlignment) - 1) div QWord(FAlignment)) *
        QWord(FAlignment);
    end;

    // ---- alignment padding, then the tensor data blob ----
    HeaderEnd := Stream.Position;
    DataStart := ((HeaderEnd + FAlignment - 1) div FAlignment) * FAlignment;
    PadLen := DataStart - HeaderEnd;
    if PadLen > 0 then
    begin
      SetLength(Pad, PadLen);
      FillChar(Pad[0], PadLen, 0);
      Stream.WriteBuffer(Pad[0], PadLen);
    end;
    // Write each tensor's payload, padding between tensors to FAlignment.
    for i := 0 to TensorsHi do
    begin
      if Length(FTensors[i].Data) > 0 then
        Stream.WriteBuffer(FTensors[i].Data[0], Length(FTensors[i].Data));
      if i < High(FTensors) then
      begin
        PadLen := Int64(FAlignment) -
          (Int64(Length(FTensors[i].Data)) mod FAlignment);
        if PadLen = FAlignment then PadLen := 0;
        if PadLen > 0 then
        begin
          SetLength(Pad, PadLen);
          FillChar(Pad[0], PadLen, 0);
          Stream.WriteBuffer(Pad[0], PadLen);
        end;
      end;
    end;
  finally
    Stream.Free;
  end;
end;

end.
