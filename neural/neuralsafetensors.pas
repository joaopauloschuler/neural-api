unit neuralsafetensors;
// Pure-Pascal reader AND writer for the HuggingFace "safetensors"
// tensor-storage format (https://github.com/huggingface/safetensors).
// No external dependencies beyond FPC's bundled fpjson.
//
// File layout:
//   bytes 0..7  : little-endian uint64 N = byte length of the JSON header
//   bytes 8..8+N-1 : UTF-8 JSON object mapping tensor name ->
//        {"dtype": "F32", "shape": [d0, d1, ...], "data_offsets": [b, e]}
//     (an optional "__metadata__" string->string object: MetadataValue)
//   bytes 8+N.. : raw tensor data; each tensor's bytes live at
//        [8+N+b, 8+N+e) and hold prod(shape) elements in ROW-MAJOR order
//        (C order: the LAST dimension is contiguous).
//
// Supported dtypes: F32 (native), F16 and BF16 (decoded by hand to single
// via bit manipulation), I64 (converted to single). All loads return 32-bit
// singles in the same row-major element order as stored.
//
// SHARDED CHECKPOINTS: HF repos above ~2B params ship as
// model-00001-of-000NN.safetensors shards plus a model.safetensors.index.json
// of the form {"metadata": {...}, "weight_map": {"tensor.name":
// "model-00001-of-000NN.safetensors", ...}}. Pass the path of the
// index .json to Create (detected by its ".json" extension) and the reader
// opens every referenced shard (resolved relative to the index's directory)
// behind the same API: tensor names span all shards transparently and
// LoadTensorFlat reads from the owning shard's stream. The weight_map is
// validated against the shard headers - a tensor mapped to a shard that
// does not contain it, a duplicate tensor name across shards, or a missing
// shard file all raise ESafeTensorsError.
//
// This unit is coded by Claude (AI).
{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, jsonparser, neuralvolume, neuralnetwork,
  neuralthread, neuralminhash;

type
  ESafeTensorsError = class(Exception);

  TSafeTensorInfo = record
    Name: string;
    DType: string;               // 'F32', 'F16', 'BF16', 'I64', ...
    Shape: array of Int64;       // row-major dims as stored in the file
    DataBegin, DataEnd: Int64;   // byte offsets RELATIVE to the data section
    Shard: integer;              // index of the owning shard file (0 if single)
    // The file has the elements of this 2-D tensor column by column (only
    // TNNetTorchBinReader sets it: a tensor saved as the .T of another).
    IsColumnMajor: boolean;
  end;

  { TNNetSafeTensorsReader }
  // Opens a safetensors file - OR a model.safetensors.index.json describing
  // a sharded checkpoint (see the unit header) - parses and validates the
  // header(s), and loads named tensors on demand. Raises ESafeTensorsError
  // (with a descriptive message) on truncated, malformed or inconsistent
  // files - it never silently returns garbage.
  TNNetSafeTensorsReader = class
  protected
    // Protected (not private) so format siblings can reuse the stream +
    // tensor-table + LoadTensorFlat machinery: TNNetTorchBinReader
    // (neuraltorchbin.pas) subclasses this reader and populates the same
    // fields from a torch.save zip instead of a safetensors header.
    FFileName: string;           // path given to Create (file or index.json)
    FStreams: array of TFileStream;  // one open stream per shard
    FShardNames: array of string;    // shard file paths (error messages)
    FDataStarts: array of Int64; // per shard: absolute offset of data section
    FDataSizes: array of Int64;  // per shard: byte length of data section
    FTensors: array of TSafeTensorInfo;
    // "__metadata__" string pairs of the headers (first shard's value wins).
    FMetaKeys, FMetaValues: TStringList;
    // In-flight state of one parallel F16/BF16 decode (DecodeHalfBuffer):
    // the shared neuralthread pool splits FParDecodeCount elements among
    // its workers via DecodeHalfJob. Valid only inside a DecodeHalfBuffer
    // call; a reader is not usable from two threads at once anyway (the
    // shard streams are shared/positioned), so one in-flight decode per
    // reader is the existing contract. Coded by Claude (AI).
    FParDecodeSrc: PWord;
    FParDecodeDst: PSingle;
    FParDecodeCount: integer;
    FParDecodeBF16: boolean;
    // Name -> FTensors index, open addressing with linear probing:
    // FNameSlots[Slot] holds a tensor index, csTensorSlotEmpty or
    // csTensorSlotDeleted. FIndexedSlots counts the non-empty slots (live
    // plus deleted) and keeps the load factor below one half, so a probe
    // always meets an empty slot. Without it FindTensor is a linear scan and
    // a load costs one scan per metadata query per tensor.
    FNameSlots: array of integer;
    FNameSlotMask: integer;
    FIndexedSlots: integer;
    FNameIndexValid: boolean;
    // Clears the name index and sizes it for pTensorCount names.
    procedure ResetTensorIndex(pTensorCount: integer);
    // Doubles the slot table and reinserts the live names, dropping deleted
    // slots.
    procedure GrowTensorIndex;
    // Rebuilds the name index from FTensors. Entries with an empty name are
    // skipped - a header parser oversizes FTensors before filling it.
    procedure RebuildTensorIndex;
    // Marks the name index stale so the next FindTensor rebuilds it. Call it
    // after any change to FTensors this class did not make itself.
    procedure InvalidateTensorIndex;
    // Records FTensors[Idx].Name -> Idx, so a header parser can index its
    // entries as it fills them. The caller must know the name is new. It is a
    // no-op while the index is stale, since FindTensor rebuilds it in full.
    procedure AddTensorToIndex(Idx: integer);
    // Drops pName from the name index (the FTensors entry is untouched).
    procedure RemoveTensorFromIndex(const pName: string);
    function FindTensor(const pName: string): integer;
    // Allocates WITHOUT parsing anything - the subclass constructor fills
    // the fields itself (Create(pFileName) would parse as safetensors).
    constructor CreateBare;
    procedure DecodeHalfJob(index, threadnum: integer);
    // Decodes Count F16 (IsBF16=false) or BF16 (IsBF16=true) words at Src
    // into singles at Dst - the hot loop of every checkpoint load. Large
    // buffers fan out over the shared neuralthread pool (element ranges are
    // disjoint, so the parallel result is bit-identical to the serial one);
    // small buffers decode inline. The caller's sequential ReadBuffer stays
    // on the calling thread, preserving the strictly sequential disk access
    // pattern. Coded by Claude (AI).
    procedure DecodeHalfBuffer(Src: PWord; Dst: PSingle; Count: integer;
      IsBF16: boolean);
    // Reads ElemCount elements of dtype DType starting at absolute byte
    // position FilePos of shard ShardIdx into Dest.FData[0..ElemCount-1].
    // F32 lands STRAIGHT in the destination (TNeuralFloat = single, both
    // little-endian) and F16/BF16/I64 decode through a fixed few-MB staging
    // buffer, so peak memory is the destination plus that chunk instead of
    // the destination plus a full second copy of the on-disk tensor.
    // Coded by Claude (AI).
    procedure ReadElementsInto(ShardIdx: integer; FilePos: Int64;
      const DType: string; ElemCount: integer; Dest: TNNetVolume);
    // Reads ByteCount stored bytes of the tensor Info, from its byte ByteOffset
    // on, verbatim into Dest.
    procedure ReadTensorBytes(const Info: TSafeTensorInfo;
      ByteOffset, ByteCount: Int64; Dest: Pointer);
    // Element count of rows FirstRow..FirstRow+RowCount-1 of RowSize elements
    // of pName; raises when the range leaves the tensor or exceeds an integer.
    function RowRangeElementCount(const pName: string;
      FirstRow, RowCount, RowSize: integer): integer;
  private
    // Opens one .safetensors file, validates and parses its header and
    // appends its tensors (tagged with the new shard index) to FTensors.
    // Returns the shard index.
    function OpenShard(const pShardFileName: string): integer;
    procedure ParseHeader(const HeaderJson: string; ShardIdx: integer);
    // Adds the string pairs of a "__metadata__" object to FMetaKeys/Values.
    procedure ReadMetadata(MetaObj: TJSONObject);
    // Parses a model.safetensors.index.json and opens every referenced shard.
    procedure OpenFromIndex(const pIndexFileName: string);
  public
    constructor Create(const pFileName: string);
    destructor Destroy; override;

    function Count: integer;
    // Number of open shard files (1 for a plain single-file checkpoint).
    function ShardCount: integer;
    function TensorName(Index: integer): string;
    function HasTensor(const pName: string): boolean;
    function GetInfo(const pName: string): TSafeTensorInfo;
    function GetDType(const pName: string): string;
    // Number of dimensions and the size of dimension Dim (0-based).
    function DimCount(const pName: string): integer;
    function DimSize(const pName: string; Dim: integer): Int64;
    function ElementCount(const pName: string): Int64;
    function ShapeAsString(const pName: string): string;
    // Loads the named tensor as a FLAT row-major array of singles into Dest:
    // Dest is resized to (ElementCount, 1, 1) and Dest.FData[i] receives the
    // i-th element in the stored row-major order (last dim contiguous).
    // Virtual so format siblings with non-raw storage (TNNetGGUFReader's
    // quantized blocks, neuralgguf.pas) can decode their own dtypes.
    procedure LoadTensorFlat(const pName: string;
      Dest: TNNetVolume); virtual;
    // TRUE when the named tensor can be served by LoadTensorRowsFlat: its
    // bytes live raw (undecoded, contiguous row-major) in FStreams at the
    // recorded offsets in a dtype that routine decodes (F32/F16/BF16). Row
    // streaming lets the int8 importers quantize per weight row without
    // ever materializing the whole tensor in FP32. Format siblings whose
    // LoadTensorFlat override decodes or synthesizes tensor content (GGUF
    // quantized blocks, in-memory and synthetic-view readers) MUST override
    // this to false unless they also override LoadTensorRowsFlat.
    // Coded by Claude (AI).
    function CanStreamTensorRows(const pName: string): boolean; virtual;
    // Loads rows FirstRow..FirstRow+RowCount-1 of the named tensor - viewed
    // flat row-major as [*, RowSize] - into Dest, resized to
    // (RowCount*RowSize, 1, 1). Element i of Dest receives element
    // (FirstRow*RowSize)+i of the flat tensor. Only valid when
    // CanStreamTensorRows returns true. Coded by Claude (AI).
    procedure LoadTensorRowsFlat(const pName: string;
      FirstRow, RowCount, RowSize: integer; Dest: TNNetVolume); virtual;
    // TRUE when LoadTensorPackedRowsQ4_0 can hand over the named tensor's raw
    // Q4_0 blocks. False here: only TNNetGGUFReader has Q4_0 tensors.
    function CanStreamTensorPackedQ4_0(const pName: string): boolean; virtual;
    // Serves rows FirstRow..FirstRow+RowCount-1 (RowSize codes each) of a Q4_0
    // tensor into Dest, resized to (RowCount, 1, RowSize), as packed nibbles
    // plus the f16 block scales widened exactly as the dequantizer widens them.
    procedure LoadTensorPackedRowsQ4_0(const pName: string;
      FirstRow, RowCount, RowSize: integer;
      Dest: TNNetVolumeQuant4); virtual;
    // Loads the named tensor's RAW on-disk bytes verbatim into Dest (no dtype
    // decoding). Used by the MXFP4 dequant-at-load path (gpt-oss), whose
    // packed-nibble "*_blocks" and E8M0 "*_scales" tensors ship as U8 and must
    // be read byte-for-byte. Dest is set to Length(Dest) = the tensor's byte
    // length. Coded by Claude (AI).
    procedure LoadTensorRawBytes(const pName: string;
      out Dest: TBytes); virtual;
    // Renames a tensor in place (the on-disk file is untouched; only this
    // reader's name table changes). Used by composite importers that load a
    // sub-net through a builder expecting a different name prefix - e.g. the
    // LLaVA importer feeds the language_model.* sub-tree to the stock Llama
    // builder by aliasing 'model.language_model.X' -> 'model.X'. Raises if
    // pOldName is absent or pNewName already exists. Coded by Claude (AI).
    procedure RenameTensor(const pOldName, pNewName: string);
    // Renames every tensor whose name starts with pOldPrefix, replacing that
    // leading prefix with pNewPrefix (e.g. 'model.language_model.' ->
    // 'model.'). No-op when nothing matches. Returns the count renamed.
    // Coded by Claude (AI).
    function RenameTensorPrefix(const pOldPrefix, pNewPrefix: string): integer;
    // Drops every tensor whose name starts with pPrefix from this reader's
    // name table (the on-disk file is untouched). Composite importers use it
    // to hide a sub-net's tensors from a downstream builder's strict
    // all-tensors-consumed check after that sub-net has been loaded - e.g.
    // the LLaVA importer drops the vision-tower + projector tensors before
    // handing the reader to the stock Llama builder. Returns the count
    // dropped. Coded by Claude (AI).
    function RemoveTensorsWithPrefix(const pPrefix: string): integer;
    // The header "__metadata__" value of pKey; '' when absent.
    function MetadataValue(const pKey: string): string;
    property FileName: string read FFileName;
  end;

  // The on-disk dtype a writer encodes a tensor as. F32 is the lossless
  // default; F16/BF16 halve the file at the cost of precision (encoded on
  // write via EncodeF16/EncodeBF16, read back through DecodeF16/DecodeBF16).
  TSafeTensorsWriteDType = (stwF32, stwF16, stwBF16);

  // One tensor queued in a TNNetSafeTensorsWriter (name + shape + the chosen
  // on-disk dtype + a private copy of its raw little-endian encoded bytes).
  TSafeTensorPending = record
    Name: string;
    Shape: array of Int64;
    DType: TSafeTensorsWriteDType;
    Data: TBytes;
  end;

  { TNNetSafeTensorsWriter }
  // Collects named F32 tensors and writes a spec-compliant .safetensors
  // file: 8-byte little-endian uint64 header length, a plain-ASCII JSON
  // header mapping name -> {"dtype","shape","data_offsets"} (plus an
  // optional "__metadata__" string->string object), then the raw tensor
  // bytes packed contiguously in insertion order. The header is padded
  // with spaces to an 8-byte boundary so the data section is aligned,
  // matching the reference Python serializer. Files written here read
  // back bit-exact through TNNetSafeTensorsReader and load with the
  // Python "safetensors" library. F32 is the default; AddTensorFlat also
  // accepts stwF16/stwBF16 to encode-on-write a half-width tensor (via
  // EncodeF16/EncodeBF16) for smaller exported checkpoints - the header
  // dtype string and data_offsets reflect the chosen 2-byte encoding.
  // Raises ESafeTensorsError on invalid input (duplicate or empty names,
  // shape/element-count mismatches, writing twice).
  TNNetSafeTensorsWriter = class
  private
    FFileName: string;
    FTensors: array of TSafeTensorPending;
    FMetaKeys, FMetaValues: TStringList;  // parallel "__metadata__" pairs
    FSaved: boolean;
    function FindTensor(const pName: string): integer;
    function BuildHeaderJson: string;
  public
    constructor Create(const pFileName: string);
    destructor Destroy; override;

    // Adds/overwrites one "__metadata__" key/value pair (string->string,
    // as the spec requires). Call before SaveToFile.
    procedure SetMetadata(const pKey, pValue: string);
    // Queues a named tensor: pShape are the row-major dims declared in the
    // header (an empty array declares a 0-dim scalar) and Src supplies the
    // elements - Src.FData[0..Size-1] is copied verbatim in its flat order,
    // so prod(pShape) must equal Src.Size. pDType selects the on-disk
    // encoding (stwF32 default = lossless; stwF16/stwBF16 encode-on-write to
    // half the bytes). The data is copied, so Src may be freed or reused
    // immediately.
    procedure AddTensorFlat(const pName: string; const pShape: array of Int64;
      Src: TNNetVolume; pDType: TSafeTensorsWriteDType = stwF32);
    function Count: integer;
    // Writes the collected tensors to FileName. May be called once.
    procedure SaveToFile;
    property FileName: string read FFileName;
  end;

// IEEE 754 half precision (binary16) -> single, by bit manipulation.
function DecodeF16(Bits: Word): Single;
// bfloat16 -> single (bf16 is the top 16 bits of a single's bit pattern).
function DecodeBF16(Bits: Word): Single;
// single -> IEEE 754 half (binary16), round-to-nearest-even, saturating to
// +/-Inf on overflow; the inverse of DecodeF16 (neuralnumpy reuses this).
function EncodeF16(Value: Single): Word;
// single -> bfloat16, round-to-nearest-even on the dropped low 16 bits
// (DecodeBF16 reconstructs by zero-extension, so RNE here yields the nearest
// representable bf16). NaN is mapped to a canonical quiet NaN; Inf is kept.
function EncodeBF16(Value: Single): Word;

// Exports every parameterized layer of NN as named F32 tensors so
// Pascal-trained models round-trip into PyTorch/transformers (and back via
// LoadNNetFromSafeTensors). Naming scheme, per layer L at index I with
// Neurons.Count > 0 (layers with LinkedNeurons = true share another layer's
// neurons and are skipped):
//   layer_<I>.<ClassName>.weights : [NeuronCount, SizeY, SizeX, Depth]
//     - all neurons' weight volumes packed neuron-major, each in CAI's
//       native row-major (Y, X, Depth) memory order. If neurons disagree
//       on their weight-volume shape (rare), one tensor per neuron is
//       written instead: layer_<I>.<ClassName>.neuron_<J>.weights with
//       shape [SizeY, SizeX, Depth].
//   layer_<I>.<ClassName>.biases  : [NeuronCount]
//     - the per-neuron scalar bias weights.
// Layers whose parameters live OUTSIDE their neuron list (e.g. the symbolic
// program of TNNetByteProcessing) are not covered - use the .nn serializer
// for those. "__metadata__" records format=cai-neural-api/v1.
procedure SaveNNetToSafeTensors(NN: TNNet; const pFileName: string);
// As SaveNNetToSafeTensors but encodes every weight/bias tensor as the given
// on-disk dtype (stwF16/stwBF16 produce ~half-size checkpoints at reduced
// precision; stwF32 is identical to SaveNNetToSafeTensors). The reloaded net
// is within the dtype's precision of the original, not bit-exact.
procedure SaveNNetToSafeTensorsEx(NN: TNNet; const pFileName: string;
  pDType: TSafeTensorsWriteDType);
// Loads tensors written by SaveNNetToSafeTensors back into an
// IDENTICALLY-STRUCTURED net, matching by name. Raises ESafeTensorsError
// if an expected tensor is missing or its element count disagrees with the
// layer. Refreshes each touched layer's derived weight caches and clears
// inertia/deltas, so the net is immediately ready for inference/training.
procedure LoadNNetFromSafeTensors(NN: TNNet; const pFileName: string);
// DestFile := every tensor of SourceFiles in file order, written as F32; a
// tensor name present in two sources raises ESafeTensorsError.
procedure MergeSafeTensorsFiles(const SourceFiles: array of string;
  const DestFile: string);

var
  // Size in bytes of the staging chunk every checkpoint reader here (and in
  // neuralgguf / neuralnumpy) decodes through. The destination volume is
  // already allocated when a tensor is read, so a whole-tensor staging copy
  // would double the peak footprint of a load - a multi-GB spike on the
  // largest embedding matrices. Chunked, the extra cost is this constant.
  // 8 MB keeps the reads long and stays well past the 256K-element crossover
  // where the parallel F16/BF16 decode starts paying. Writable so tests can
  // shrink it and exercise the chunk-boundary paths on small fixtures.
  // Coded by Claude (AI).
  NeuralLoaderStageBytes: integer = 8 * 1024 * 1024;

implementation

const
  // TNNetSafeTensorsReader name-index slot states and the smallest slot table.
  csTensorSlotEmpty = -1;
  csTensorSlotDeleted = -2;
  csMinTensorSlots = 64;
  // The header limit of the safetensors reference implementation.
  csMaxSafeTensorsHeaderBytes = 100000000;

procedure MergeSafeTensorsFiles(const SourceFiles: array of string;
  const DestFile: string);
var
  Reader: TNNetSafeTensorsReader;
  Writer: TNNetSafeTensorsWriter;
  Tensor: TNNetVolume;
  Info: TSafeTensorInfo;
  TensorName: string;
  SourcePos, TensorPos, MaxTensorPos: integer;
begin
  Writer := TNNetSafeTensorsWriter.Create(DestFile);
  Tensor := TNNetVolume.Create();
  try
    for SourcePos := 0 to High(SourceFiles) do
    begin
      Reader := TNNetSafeTensorsReader.Create(SourceFiles[SourcePos]);
      try
        MaxTensorPos := Reader.Count - 1;
        for TensorPos := 0 to MaxTensorPos do
        begin
          TensorName := Reader.TensorName(TensorPos);
          Info := Reader.GetInfo(TensorName);
          Reader.LoadTensorFlat(TensorName, Tensor);
          Writer.AddTensorFlat(TensorName, Info.Shape, Tensor);
        end;
      finally
        Reader.Free;
      end;
    end;
    Writer.SaveToFile();
  finally
    Tensor.Free;
    Writer.Free;
  end;
end;

function DecodeF16(Bits: Word): Single;
var
  Sign, Exponent, Mantissa: Cardinal;
  OutBits: Cardinal;
begin
  Sign := (Bits shr 15) and $1;
  Exponent := (Bits shr 10) and $1F;
  Mantissa := Bits and $3FF;
  if Exponent = 0 then
  begin
    if Mantissa = 0 then
    begin
      // signed zero
      OutBits := Sign shl 31;
      Result := PSingle(@OutBits)^;
    end
    else
    begin
      // subnormal half: value = (-1)^s * m * 2^-24 (exact in single)
      Result := Mantissa * 5.9604644775390625e-8; // 2^-24
      if Sign <> 0 then Result := -Result;
    end;
  end
  else if Exponent = $1F then
  begin
    // Inf / NaN: rebuild with single's all-ones exponent.
    OutBits := (Sign shl 31) or ($FF shl 23) or (Mantissa shl 13);
    Result := PSingle(@OutBits)^;
  end
  else
  begin
    // Normal: rebias exponent 15 -> 127, widen mantissa 10 -> 23 bits.
    OutBits := (Sign shl 31) or ((Exponent + 112) shl 23) or (Mantissa shl 13);
    Result := PSingle(@OutBits)^;
  end;
end;

function DecodeBF16(Bits: Word): Single;
var
  OutBits: Cardinal;
begin
  OutBits := Cardinal(Bits) shl 16;
  Result := PSingle(@OutBits)^;
end;

function EncodeF16(Value: Single): Word;
var
  Bits: Cardinal;
  Sign, Exp, Mant: Cardinal;
  E: integer;
  Half: Cardinal;
begin
  Bits := PCardinal(@Value)^;
  Sign := (Bits shr 16) and $8000;
  Exp := (Bits shr 23) and $FF;
  Mant := Bits and $7FFFFF;
  if Exp = $FF then
  begin
    // Inf or NaN
    if Mant <> 0 then
      Result := Word(Sign or $7E00) // canonical quiet NaN
    else
      Result := Word(Sign or $7C00); // Inf
    exit;
  end;
  E := integer(Exp) - 127 + 15; // rebias 127 -> 15
  if E >= $1F then
  begin
    // overflow -> Inf
    Result := Word(Sign or $7C00);
    exit;
  end
  else if E <= 0 then
  begin
    // subnormal or zero
    if E < -10 then
    begin
      Result := Word(Sign); // too small -> signed zero
      exit;
    end;
    // add implicit leading 1, then shift into subnormal position with rounding
    Mant := Mant or $800000;
    Half := Mant shr (14 - E);
    // round to nearest even using the bit just shifted out
    if (Mant shr (13 - E)) and 1 = 1 then
      Inc(Half);
    Result := Word(Sign or Half);
    exit;
  end
  else
  begin
    // normal: 10-bit mantissa = top 10 bits of the 23-bit mantissa
    Half := (Cardinal(E) shl 10) or (Mant shr 13);
    // round to nearest even on the dropped 13 bits
    if (Mant and $1000) <> 0 then // guard bit set
    begin
      if ((Mant and $FFF) <> 0) or ((Half and 1) = 1) then
        Inc(Half); // may carry into exponent, which is the correct behavior
    end;
    Result := Word(Sign or Half);
    exit;
  end;
end;

function EncodeBF16(Value: Single): Word;
var
  Bits, Exp, Mant, Rounded: Cardinal;
begin
  Bits := PCardinal(@Value)^;
  Exp := (Bits shr 23) and $FF;
  Mant := Bits and $7FFFFF;
  if (Exp = $FF) and (Mant <> 0) then
  begin
    // NaN: preserve sign, force a non-zero mantissa (canonical quiet NaN) so
    // the zero-extending DecodeBF16 cannot turn it into an Inf.
    Result := Word((Bits shr 16) or $0040);
    exit;
  end;
  // Round-to-nearest-even on the low 16 bits that DecodeBF16 discards.
  // Add half an ULP (0x8000) plus the round-bias (bit 16 of the kept part)
  // before truncating, the standard RNE-by-bias trick.
  Rounded := Bits + $7FFF + ((Bits shr 16) and 1);
  Result := Word(Rounded shr 16);
end;

function DTypeByteSize(const DType: string): integer;
begin
  if DType = 'F32' then Result := 4
  else if DType = 'F16' then Result := 2
  else if DType = 'BF16' then Result := 2
  else if DType = 'I64' then Result := 8
  else Result := 0; // unsupported
end;

{ TNNetSafeTensorsReader }

constructor TNNetSafeTensorsReader.CreateBare;
begin
  inherited Create;
end;

constructor TNNetSafeTensorsReader.Create(const pFileName: string);
begin
  inherited Create;
  FFileName := pFileName;
  if not FileExists(pFileName) then
    raise ESafeTensorsError.CreateFmt('safetensors: file not found: %s',
      [pFileName]);
  // A ".json" extension means a sharded-checkpoint index
  // (model.safetensors.index.json); anything else is a plain single-file
  // safetensors checkpoint.
  if LowerCase(ExtractFileExt(pFileName)) = '.json' then
    OpenFromIndex(pFileName)
  else
    OpenShard(pFileName);
end;

destructor TNNetSafeTensorsReader.Destroy;
var
  i, Hi: integer;
begin
  Hi := High(FStreams);
  for i := 0 to Hi do
    FStreams[i].Free;
  FMetaValues.Free;
  FMetaKeys.Free;
  inherited Destroy;
end;

function TNNetSafeTensorsReader.MetadataValue(const pKey: string): string;
var
  KeyIdx: integer;
begin
  Result := '';
  if FMetaKeys = nil then exit;
  KeyIdx := FMetaKeys.IndexOf(pKey);
  if KeyIdx >= 0 then Result := FMetaValues[KeyIdx];
end;

function TNNetSafeTensorsReader.OpenShard(
  const pShardFileName: string): integer;
var
  HeaderLen: QWord;
  HeaderBytes: TBytes;
  HeaderJson: string;
  Stream: TFileStream;
begin
  if not FileExists(pShardFileName) then
    raise ESafeTensorsError.CreateFmt('safetensors: file not found: %s',
      [pShardFileName]);
  RaiseIfGitLfsPointer(pShardFileName, ESafeTensorsError);
  Stream := TFileStream.Create(pShardFileName,
    fmOpenRead or fmShareDenyWrite);
  Result := Length(FStreams);
  SetLength(FStreams, Result + 1);
  SetLength(FShardNames, Result + 1);
  SetLength(FDataStarts, Result + 1);
  SetLength(FDataSizes, Result + 1);
  FStreams[Result] := Stream; // owned (freed by Destroy) from here on
  FShardNames[Result] := pShardFileName;
  if Stream.Size < 8 then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: file too small (%d bytes; need at least the 8-byte ' +
      'header length): %s', [Stream.Size, pShardFileName]);
  Stream.ReadBuffer(HeaderLen, 8); // little-endian uint64 (x86/ARM-LE host)
  {$IFDEF ENDIAN_BIG}
  HeaderLen := SwapEndian(HeaderLen);
  {$ENDIF}
  if (HeaderLen = 0) or (HeaderLen > QWord(Stream.Size) - 8) then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: invalid header length %d (file size %d): %s',
      [HeaderLen, Stream.Size, pShardFileName]);
  if HeaderLen > csMaxSafeTensorsHeaderBytes then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: the header has %d bytes, more than the limit of %d: %s',
      [HeaderLen, csMaxSafeTensorsHeaderBytes, pShardFileName]);
  SetLength(HeaderBytes, HeaderLen);
  Stream.ReadBuffer(HeaderBytes[0], HeaderLen);
  SetString(HeaderJson, PAnsiChar(@HeaderBytes[0]), HeaderLen);
  FDataStarts[Result] := 8 + Int64(HeaderLen);
  FDataSizes[Result] := Stream.Size - FDataStarts[Result];
  ParseHeader(HeaderJson, Result);
end;

procedure TNNetSafeTensorsReader.OpenFromIndex(const pIndexFileName: string);
var
  IndexText: TStringList;
  Root: TJSONData;
  WeightMap: TJSONData;
  WeightMapObj: TJSONObject;
  BaseDir, ShardFile, MappedTensor: string;
  ShardFiles: TStringList;
  i, ShardIdx, TensorIdx, WeightMapCount, MaxIdx: integer;
begin
  BaseDir := ExtractFilePath(pIndexFileName);
  RaiseIfGitLfsPointer(pIndexFileName, ESafeTensorsError);
  IndexText := TStringList.Create;
  ShardFiles := TStringList.Create;
  Root := nil;
  try
    IndexText.LoadFromFile(pIndexFileName);
    RaiseIfJSONNestsTooDeep(IndexText.Text, pIndexFileName, ESafeTensorsError);
    try
      Root := GetJSON(IndexText.Text);
    except
      on E: Exception do
        raise ESafeTensorsError.CreateFmt(
          'safetensors: index is not valid JSON (%s): %s',
          [E.Message, pIndexFileName]);
    end;
    if not (Root is TJSONObject) then
      raise ESafeTensorsError.CreateFmt(
        'safetensors: index JSON is not an object: %s', [pIndexFileName]);
    WeightMap := TJSONObject(Root).Find('weight_map');
    if not (WeightMap is TJSONObject) then
      raise ESafeTensorsError.CreateFmt(
        'safetensors: index has no "weight_map" object: %s',
        [pIndexFileName]);
    WeightMapObj := TJSONObject(WeightMap);
    if WeightMapObj.Count = 0 then
      raise ESafeTensorsError.CreateFmt(
        'safetensors: index "weight_map" is empty: %s', [pIndexFileName]);
    // Open each distinct shard once, in first-mention order.
    ShardFiles.Sorted := False;
    WeightMapCount := WeightMapObj.Count;
    MaxIdx := WeightMapCount - 1;
    for i := 0 to MaxIdx do
    begin
      if not (WeightMapObj.Items[i].JSONType = jtString) then
        raise ESafeTensorsError.CreateFmt(
          'safetensors: index weight_map entry "%s" is not a string: %s',
          [WeightMapObj.Names[i], pIndexFileName]);
      ShardFile := WeightMapObj.Items[i].AsString;
      if ShardFiles.IndexOf(ShardFile) < 0 then
      begin
        ShardFiles.Add(ShardFile);
        OpenShard(BaseDir + ShardFile);
      end;
    end;
    // Validate the weight_map against the shard headers: every mapped
    // tensor must exist and live in the shard the index claims.
    for i := 0 to MaxIdx do
    begin
      MappedTensor := WeightMapObj.Names[i];
      ShardFile := WeightMapObj.Items[i].AsString;
      ShardIdx := ShardFiles.IndexOf(ShardFile);
      TensorIdx := FindTensor(MappedTensor);
      if TensorIdx < 0 then
        raise ESafeTensorsError.CreateFmt(
          'safetensors: index maps tensor "%s" to shard "%s" but no shard ' +
          'contains it: %s', [MappedTensor, ShardFile, pIndexFileName]);
      if FTensors[TensorIdx].Shard <> ShardIdx then
        raise ESafeTensorsError.CreateFmt(
          'safetensors: index maps tensor "%s" to shard "%s" but it lives ' +
          'in "%s": %s', [MappedTensor, ShardFile,
           FShardNames[FTensors[TensorIdx].Shard], pIndexFileName]);
    end;
  finally
    Root.Free;
    ShardFiles.Free;
    IndexText.Free;
  end;
end;

procedure TNNetSafeTensorsReader.ReadMetadata(MetaObj: TJSONObject);
var
  PairCnt, MaxPairPos: integer;
begin
  if FMetaKeys = nil then
  begin
    FMetaKeys := TStringList.Create;
    FMetaValues := TStringList.Create;
  end;
  MaxPairPos := MetaObj.Count - 1;
  for PairCnt := 0 to MaxPairPos do
    if (MetaObj.Items[PairCnt].JSONType = jtString) and
      (FMetaKeys.IndexOf(MetaObj.Names[PairCnt]) < 0) then
    begin
      FMetaKeys.Add(MetaObj.Names[PairCnt]);
      FMetaValues.Add(MetaObj.Items[PairCnt].AsString);
    end;
end;

procedure TNNetSafeTensorsReader.ParseHeader(const HeaderJson: string;
  ShardIdx: integer);
var
  Root: TJSONData;
  Obj, TensorObj: TJSONObject;
  ShapeArr, OffsArr: TJSONArray;
  i, j, TensorCnt, ObjCount, ShapeCount, ObjMax, ShapeMax, DupIdx: integer;
  ExpectedBytes, NumElements, MaxElements, Dimension: Int64;
  ByteSize: integer;
  IsShapeTooLarge: boolean;
  ShardName, EntryName: string;
begin
  ShardName := FShardNames[ShardIdx];
  RaiseIfJSONNestsTooDeep(HeaderJson, ShardName, ESafeTensorsError);
  try
    Root := GetJSON(HeaderJson);
  except
    on E: Exception do
      raise ESafeTensorsError.CreateFmt(
        'safetensors: header is not valid JSON (%s): %s',
        [E.Message, ShardName]);
  end;
  try
    if not (Root is TJSONObject) then
      raise ESafeTensorsError.CreateFmt(
        'safetensors: header JSON is not an object: %s', [ShardName]);
    Obj := TJSONObject(Root);
    // The smallest dtypes of the format pack elements below one byte.
    MaxElements := FDataSizes[ShardIdx] * 8;
    // Appends to FTensors: with a sharded checkpoint each shard's header
    // contributes its own tensors (TensorCnt is the global write cursor).
    TensorCnt := Length(FTensors);
    ObjCount := Obj.Count;
    SetLength(FTensors, TensorCnt + ObjCount);
    ObjMax := ObjCount - 1;
    for i := 0 to ObjMax do
    begin
      EntryName := Obj.Names[i];
      if EntryName = '__metadata__' then
      begin
        if Obj.Items[i] is TJSONObject then
          ReadMetadata(TJSONObject(Obj.Items[i]));
        continue;
      end;
      if not (Obj.Items[i] is TJSONObject) then
        raise ESafeTensorsError.CreateFmt(
          'safetensors: entry "%s" is not an object: %s',
          [EntryName, ShardName]);
      TensorObj := TJSONObject(Obj.Items[i]);
      DupIdx := FindTensor(EntryName);
      if DupIdx >= 0 then
        raise ESafeTensorsError.CreateFmt(
          'safetensors: tensor "%s" in shard "%s" duplicates a tensor from ' +
          'shard "%s".', [EntryName, ShardName,
           FShardNames[FTensors[DupIdx].Shard]]);
      FTensors[TensorCnt].Name := EntryName;
      AddTensorToIndex(TensorCnt);
      FTensors[TensorCnt].Shard := ShardIdx;
      if TensorObj.IndexOfName('dtype') < 0 then
        raise ESafeTensorsError.CreateFmt(
          'safetensors: tensor "%s" has no dtype: %s',
          [EntryName, ShardName]);
      FTensors[TensorCnt].DType := TensorObj.Get('dtype', '');
      if (TensorObj.IndexOfName('shape') < 0) or
         not (TensorObj.Find('shape') is TJSONArray) then
        raise ESafeTensorsError.CreateFmt(
          'safetensors: tensor "%s" has no shape array: %s',
          [EntryName, ShardName]);
      ShapeArr := TJSONArray(TensorObj.Find('shape'));
      ShapeCount := ShapeArr.Count;
      SetLength(FTensors[TensorCnt].Shape, ShapeCount);
      NumElements := 1;
      IsShapeTooLarge := false;
      ShapeMax := ShapeCount - 1;
      for j := 0 to ShapeMax do
      begin
        Dimension := ShapeArr.Items[j].AsInt64;
        FTensors[TensorCnt].Shape[j] := Dimension;
        if Dimension < 0 then
          raise ESafeTensorsError.CreateFmt(
            'safetensors: tensor "%s" has a negative dimension: %s',
            [EntryName, ShardName]);
        if (Dimension > 0) and (NumElements > MaxElements div Dimension) then
          IsShapeTooLarge := true
        else
          NumElements := NumElements * Dimension;
      end;
      if IsShapeTooLarge and (NumElements > 0) then
        raise ESafeTensorsError.CreateFmt(
          'safetensors: the shape of tensor "%s" has more elements than the ' +
          'data section (size %d) can hold: %s',
          [EntryName, FDataSizes[ShardIdx], ShardName]);
      if (TensorObj.IndexOfName('data_offsets') < 0) or
         not (TensorObj.Find('data_offsets') is TJSONArray) then
        raise ESafeTensorsError.CreateFmt(
          'safetensors: tensor "%s" has no data_offsets array: %s',
          [EntryName, ShardName]);
      OffsArr := TJSONArray(TensorObj.Find('data_offsets'));
      if OffsArr.Count <> 2 then
        raise ESafeTensorsError.CreateFmt(
          'safetensors: tensor "%s" data_offsets must have 2 entries: %s',
          [EntryName, ShardName]);
      FTensors[TensorCnt].DataBegin := OffsArr.Items[0].AsInt64;
      FTensors[TensorCnt].DataEnd := OffsArr.Items[1].AsInt64;
      if (FTensors[TensorCnt].DataBegin < 0) or
         (FTensors[TensorCnt].DataEnd < FTensors[TensorCnt].DataBegin) or
         (FTensors[TensorCnt].DataEnd > FDataSizes[ShardIdx]) then
        raise ESafeTensorsError.CreateFmt(
          'safetensors: tensor "%s" data_offsets [%d, %d) fall outside the ' +
          'data section (size %d): %s',
          [EntryName, FTensors[TensorCnt].DataBegin,
           FTensors[TensorCnt].DataEnd, FDataSizes[ShardIdx], ShardName]);
      ByteSize := DTypeByteSize(FTensors[TensorCnt].DType);
      if ByteSize > 0 then
      begin
        ExpectedBytes := NumElements * ByteSize;
        if FTensors[TensorCnt].DataEnd - FTensors[TensorCnt].DataBegin <>
           ExpectedBytes then
          raise ESafeTensorsError.CreateFmt(
            'safetensors: tensor "%s" (%s, %d elements) expects %d bytes ' +
            'but data_offsets span %d bytes: %s',
            [EntryName, FTensors[TensorCnt].DType, NumElements,
             ExpectedBytes,
             FTensors[TensorCnt].DataEnd - FTensors[TensorCnt].DataBegin,
             ShardName]);
      end;
      Inc(TensorCnt);
    end;
    SetLength(FTensors, TensorCnt);
  finally
    Root.Free;
  end;
end;

procedure TNNetSafeTensorsReader.ResetTensorIndex(pTensorCount: integer);
var
  Capacity, WantedCapacity: integer;
begin
  WantedCapacity := pTensorCount * 2;
  Capacity := csMinTensorSlots;
  while Capacity < WantedCapacity do Capacity := Capacity * 2;
  SetLength(FNameSlots, 0);          // drop the old contents, do not copy them
  SetLength(FNameSlots, Capacity);
  FillDWord(FNameSlots[0], Capacity, DWord(csTensorSlotEmpty));
  FNameSlotMask := Capacity - 1;
  FIndexedSlots := 0;
  FNameIndexValid := True;
end;

procedure TNNetSafeTensorsReader.GrowTensorIndex;
var
  OldSlots: array of integer;
  i, OldSlotsHi, Idx, Slot, NewCapacity: integer;
begin
  OldSlots := Copy(FNameSlots, 0, Length(FNameSlots));
  NewCapacity := (FNameSlotMask + 1) * 2;
  SetLength(FNameSlots, 0);
  SetLength(FNameSlots, NewCapacity);
  FillDWord(FNameSlots[0], NewCapacity, DWord(csTensorSlotEmpty));
  FNameSlotMask := NewCapacity - 1;
  FIndexedSlots := 0;
  OldSlotsHi := High(OldSlots);
  for i := 0 to OldSlotsHi do
  begin
    Idx := OldSlots[i];
    if Idx < 0 then continue;
    Slot := integer(FNV1a32(PAnsiChar(FTensors[Idx].Name),
    Length(FTensors[Idx].Name))) and FNameSlotMask;
    while FNameSlots[Slot] >= 0 do Slot := (Slot + 1) and FNameSlotMask;
    FNameSlots[Slot] := Idx;
    Inc(FIndexedSlots);
  end;
end;

procedure TNNetSafeTensorsReader.RebuildTensorIndex;
var
  i, TensorsHi: integer;
begin
  ResetTensorIndex(Length(FTensors));
  TensorsHi := High(FTensors);
  for i := 0 to TensorsHi do
    if FTensors[i].Name <> '' then AddTensorToIndex(i);
end;

procedure TNNetSafeTensorsReader.InvalidateTensorIndex;
begin
  FNameIndexValid := False;
end;

procedure TNNetSafeTensorsReader.AddTensorToIndex(Idx: integer);
var
  Slot: integer;
begin
  // A stale index is rebuilt wholesale by the next FindTensor, so filling it
  // here would only build a table that is thrown away.
  if not FNameIndexValid then exit;
  if (FIndexedSlots + 1) * 2 > FNameSlotMask + 1 then GrowTensorIndex;
  Slot := integer(FNV1a32(PAnsiChar(FTensors[Idx].Name),
    Length(FTensors[Idx].Name))) and FNameSlotMask;
  while FNameSlots[Slot] >= 0 do Slot := (Slot + 1) and FNameSlotMask;
  if FNameSlots[Slot] = csTensorSlotEmpty then Inc(FIndexedSlots);
  FNameSlots[Slot] := Idx;
end;

procedure TNNetSafeTensorsReader.RemoveTensorFromIndex(const pName: string);
var
  Slot, Idx: integer;
begin
  if not FNameIndexValid then exit;
  Slot := integer(FNV1a32(PAnsiChar(pName), Length(pName))) and FNameSlotMask;
  repeat
    Idx := FNameSlots[Slot];
    if Idx = csTensorSlotEmpty then exit;
    if (Idx >= 0) and (FTensors[Idx].Name = pName) then
    begin
      FNameSlots[Slot] := csTensorSlotDeleted;
      exit;
    end;
    Slot := (Slot + 1) and FNameSlotMask;
  until False;
end;

function TNNetSafeTensorsReader.FindTensor(const pName: string): integer;
var
  Slot, Idx: integer;
begin
  if not FNameIndexValid then RebuildTensorIndex;
  Slot := integer(FNV1a32(PAnsiChar(pName), Length(pName))) and FNameSlotMask;
  repeat
    Idx := FNameSlots[Slot];
    if Idx = csTensorSlotEmpty then exit(-1);
    if (Idx >= 0) and (FTensors[Idx].Name = pName) then exit(Idx);
    Slot := (Slot + 1) and FNameSlotMask;
  until False;
end;

function TNNetSafeTensorsReader.Count: integer;
begin
  Result := Length(FTensors);
end;

procedure TNNetSafeTensorsReader.RenameTensor(const pOldName, pNewName: string);
var
  Idx: integer;
begin
  Idx := FindTensor(pOldName);
  if Idx < 0 then
    raise ESafeTensorsError.CreateFmt(
      'safetensors RenameTensor: tensor "%s" not found: %s',
      [pOldName, FFileName]);
  if (pNewName <> pOldName) and (FindTensor(pNewName) >= 0) then
    raise ESafeTensorsError.CreateFmt(
      'safetensors RenameTensor: target name "%s" already exists: %s',
      [pNewName, FFileName]);
  RemoveTensorFromIndex(pOldName);
  FTensors[Idx].Name := pNewName;
  AddTensorToIndex(Idx);
end;

function TNNetSafeTensorsReader.RenameTensorPrefix(
  const pOldPrefix, pNewPrefix: string): integer;
var
  i, OldLen, Hi: integer;
begin
  Result := 0;
  OldLen := Length(pOldPrefix);
  Hi := High(FTensors);
  for i := 0 to Hi do
    if (Length(FTensors[i].Name) >= OldLen) and
       (Copy(FTensors[i].Name, 1, OldLen) = pOldPrefix) then
    begin
      FTensors[i].Name := pNewPrefix +
        Copy(FTensors[i].Name, OldLen + 1, MaxInt);
      Inc(Result);
    end;
  if Result > 0 then InvalidateTensorIndex;
end;

function TNNetSafeTensorsReader.RemoveTensorsWithPrefix(
  const pPrefix: string): integer;
var
  i, PfxLen, WriteIdx, Hi: integer;
begin
  Result := 0;
  PfxLen := Length(pPrefix);
  WriteIdx := 0;
  Hi := High(FTensors);
  for i := 0 to Hi do
  begin
    if (Length(FTensors[i].Name) >= PfxLen) and
       (Copy(FTensors[i].Name, 1, PfxLen) = pPrefix) then
    begin
      Inc(Result);
      continue;   // drop this tensor (do not copy it forward)
    end;
    if WriteIdx <> i then FTensors[WriteIdx] := FTensors[i];
    Inc(WriteIdx);
  end;
  SetLength(FTensors, WriteIdx);
  if Result > 0 then InvalidateTensorIndex;
end;

function TNNetSafeTensorsReader.ShardCount: integer;
begin
  Result := Length(FStreams);
end;

function TNNetSafeTensorsReader.TensorName(Index: integer): string;
begin
  if (Index < 0) or (Index > High(FTensors)) then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: tensor index %d out of range (0..%d): %s',
      [Index, High(FTensors), FFileName]);
  Result := FTensors[Index].Name;
end;

function TNNetSafeTensorsReader.HasTensor(const pName: string): boolean;
begin
  Result := FindTensor(pName) >= 0;
end;

function TNNetSafeTensorsReader.GetInfo(const pName: string): TSafeTensorInfo;
var
  Idx: integer;
begin
  Idx := FindTensor(pName);
  if Idx < 0 then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: tensor "%s" not found in %s', [pName, FFileName]);
  Result := FTensors[Idx];
end;

function TNNetSafeTensorsReader.GetDType(const pName: string): string;
begin
  Result := GetInfo(pName).DType;
end;

function TNNetSafeTensorsReader.DimCount(const pName: string): integer;
begin
  Result := Length(GetInfo(pName).Shape);
end;

function TNNetSafeTensorsReader.DimSize(const pName: string;
  Dim: integer): Int64;
var
  Info: TSafeTensorInfo;
begin
  Info := GetInfo(pName);
  if (Dim < 0) or (Dim > High(Info.Shape)) then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: dimension %d out of range for tensor "%s" (%d dims): %s',
      [Dim, pName, Length(Info.Shape), FFileName]);
  Result := Info.Shape[Dim];
end;

function TNNetSafeTensorsReader.ElementCount(const pName: string): Int64;
var
  Info: TSafeTensorInfo;
  i, Hi: integer;
begin
  Info := GetInfo(pName);
  Result := 1;
  Hi := High(Info.Shape);
  for i := 0 to Hi do
    Result := Result * Info.Shape[i];
end;

function TNNetSafeTensorsReader.ShapeAsString(const pName: string): string;
var
  Info: TSafeTensorInfo;
  i, Hi: integer;
begin
  Info := GetInfo(pName);
  Result := '[';
  Hi := High(Info.Shape);
  for i := 0 to Hi do
  begin
    if i > 0 then Result := Result + ', ';
    Result := Result + IntToStr(Info.Shape[i]);
  end;
  Result := Result + ']';
end;

procedure TNNetSafeTensorsReader.DecodeHalfJob(index, threadnum: integer);
var
  StartPos, FinishPos, SpanLen: integer;
  WordPtr: PWord;
  DstPtr: PSingle;
begin
  TNeuralThreadList.CalculateWorkingRange(index, threadnum, FParDecodeCount,
    StartPos, FinishPos);
  if FinishPos < StartPos then exit;
  WordPtr := FParDecodeSrc;
  Inc(WordPtr, StartPos);
  DstPtr := FParDecodeDst;
  Inc(DstPtr, StartPos);
  SpanLen := FinishPos - StartPos + 1;
  // Rule #18: the widening loops are TNNetVolume primitives, so an AVX2 build
  // does 8 elements per iteration inside each worker's slice.
  if FParDecodeBF16 then
    TNNetVolume.DecodeBF16(TNeuralFloatArrPtr(DstPtr),
      TNeuralHalfArrPtr(WordPtr), SpanLen)
  else
    TNNetVolume.DecodeF16(TNeuralFloatArrPtr(DstPtr),
      TNeuralHalfArrPtr(WordPtr), SpanLen);
end;

procedure TNNetSafeTensorsReader.DecodeHalfBuffer(Src: PWord; Dst: PSingle;
  Count: integer; IsBF16: boolean);
const
  // Below this the pool dispatch costs more than it saves (a 256K-element
  // fan-out is ~0.5 MB of raw halves - well past the crossover).
  cParallelDecodeMinElements = 256 * 1024;
var
  i: integer;
begin
  if (Count >= cParallelDecodeMinElements) and
     (NeuralDefaultThreadCount > 1) then
  begin
    CreateNeuralThreadListIfRequired();
    FParDecodeSrc := Src;
    FParDecodeDst := Dst;
    FParDecodeCount := Count;
    FParDecodeBF16 := IsBF16;
    fNTL.StartProc({$IFDEF FPC}@DecodeHalfJob{$ELSE}DecodeHalfJob{$ENDIF});
    exit;
  end;
  // Below the fan-out threshold, but still vectorized per rule #18.
  if IsBF16 then
    TNNetVolume.DecodeBF16(TNeuralFloatArrPtr(Dst), TNeuralHalfArrPtr(Src),
      Count)
  else
    TNNetVolume.DecodeF16(TNeuralFloatArrPtr(Dst), TNeuralHalfArrPtr(Src),
      Count);
end;

procedure TNNetSafeTensorsReader.ReadElementsInto(ShardIdx: integer;
  FilePos: Int64; const DType: string; ElemCount: integer;
  Dest: TNNetVolume);
var
  Stage: TBytes;
  Stream: TFileStream;
  DSize, ElemsPerChunk, Done, ThisElems, i: integer;
  IsHalf, IsBF16: boolean;
  Int64Ptr: PInt64;
  DstPtr: PSingle;
begin
  if ElemCount <= 0 then exit;
  DSize := DTypeByteSize(DType);
  Stream := FStreams[ShardIdx];
  Stream.Position := FilePos;
  if DType = 'F32' then
  begin
    // TNeuralFloat = single, so the stored bytes ARE the destination format
    // (both little-endian, like every existing decode path assumes). Read
    // straight into Dest: no staging copy exists at all on this path.
    ElemsPerChunk := NeuralLoaderStageBytes div csNeuralFloatSize;
    if ElemsPerChunk < 1 then ElemsPerChunk := 1;
    Done := 0;
    while Done < ElemCount do
    begin
      ThisElems := ElemCount - Done;
      if ThisElems > ElemsPerChunk then ThisElems := ElemsPerChunk;
      Stream.ReadBuffer(Dest.FData[Done], ThisElems * csNeuralFloatSize);
      Inc(Done, ThisElems);
    end;
    exit;
  end;
  IsHalf := (DType = 'F16') or (DType = 'BF16');
  IsBF16 := DType = 'BF16';
  ElemsPerChunk := NeuralLoaderStageBytes div DSize;
  if ElemsPerChunk < 1 then ElemsPerChunk := 1;
  if ElemsPerChunk > ElemCount then ElemsPerChunk := ElemCount;
  SetLength(Stage, ElemsPerChunk * DSize);
  Done := 0;
  while Done < ElemCount do
  begin
    ThisElems := ElemCount - Done;
    if ThisElems > ElemsPerChunk then ThisElems := ElemsPerChunk;
    Stream.ReadBuffer(Stage[0], ThisElems * DSize);
    if IsHalf then
      DecodeHalfBuffer(PWord(@Stage[0]), PSingle(@Dest.FData[Done]),
        ThisElems, IsBF16)
    else // I64
    begin
      Int64Ptr := PInt64(@Stage[0]);
      DstPtr := PSingle(@Dest.FData[Done]);
      for i := 1 to ThisElems do
      begin
        DstPtr^ := Int64Ptr^;
        Inc(Int64Ptr);
        Inc(DstPtr);
      end;
    end;
    Inc(Done, ThisElems);
  end;
end;

procedure TNNetSafeTensorsReader.LoadTensorFlat(const pName: string;
  Dest: TNNetVolume);
var
  Info: TSafeTensorInfo;
  NumElements: Int64;
begin
  Info := GetInfo(pName);
  NumElements := ElementCount(pName);
  if DTypeByteSize(Info.DType) = 0 then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: tensor "%s" has unsupported dtype "%s" (supported: ' +
      'F32, F16, BF16, I64): %s', [pName, Info.DType, FFileName]);
  if NumElements > High(integer) then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: tensor "%s" is too large (%d elements): %s',
      [pName, NumElements, FFileName]);
  Dest.ReSize(integer(NumElements), 1, 1);
  if NumElements = 0 then exit;
  ReadElementsInto(Info.Shard,
    FDataStarts[Info.Shard] + Info.DataBegin, Info.DType,
    integer(NumElements), Dest);
end;

function TNNetSafeTensorsReader.CanStreamTensorPackedQ4_0(
  const pName: string): boolean;
begin
  Result := false;
end;

procedure TNNetSafeTensorsReader.LoadTensorPackedRowsQ4_0(
  const pName: string; FirstRow, RowCount, RowSize: integer;
  Dest: TNNetVolumeQuant4);
begin
  raise ESafeTensorsError.CreateFmt(
    'safetensors: "%s" holds no Q4_0 blocks to serve packed: %s',
    [pName, FFileName]);
end;

function TNNetSafeTensorsReader.CanStreamTensorRows(
  const pName: string): boolean;
var
  DType: string;
begin
  DType := GetDType(pName);
  Result := (DType = 'F32') or (DType = 'F16') or (DType = 'BF16');
end;

procedure TNNetSafeTensorsReader.LoadTensorRowsFlat(const pName: string;
  FirstRow, RowCount, RowSize: integer; Dest: TNNetVolume);
var
  Info: TSafeTensorInfo;
  ElemBegin: Int64;
  ElemCount, DSize: integer;
begin
  Info := GetInfo(pName);
  if (Info.DType <> 'F32') and (Info.DType <> 'F16') and
     (Info.DType <> 'BF16') then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: LoadTensorRowsFlat on "%s" needs dtype F32, F16 or ' +
      'BF16, got "%s": %s', [pName, Info.DType, FFileName]);
  ElemCount := RowRangeElementCount(pName, FirstRow, RowCount, RowSize);
  ElemBegin := Int64(FirstRow) * RowSize;
  DSize := DTypeByteSize(Info.DType);
  Dest.ReSize(ElemCount, 1, 1);
  ReadElementsInto(Info.Shard,
    FDataStarts[Info.Shard] + Info.DataBegin + ElemBegin * DSize,
    Info.DType, ElemCount, Dest);
end;

function TNNetSafeTensorsReader.RowRangeElementCount(const pName: string;
  FirstRow, RowCount, RowSize: integer): integer;
var
  NumElements, RangeElements: Int64;
begin
  NumElements := ElementCount(pName);
  if (FirstRow < 0) or (RowCount <= 0) or (RowSize <= 0) or
     ((Int64(FirstRow) + RowCount) * RowSize > NumElements) then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: rows %d..%d of RowSize=%d exceed the %d elements of ' +
      '"%s": %s', [FirstRow, FirstRow + RowCount - 1, RowSize, NumElements,
      pName, FFileName]);
  RangeElements := Int64(RowCount) * RowSize;
  if RangeElements > High(integer) then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: row range of "%s" is too large (%d elements): %s',
      [pName, RangeElements, FFileName]);
  Result := integer(RangeElements);
end;

procedure TNNetSafeTensorsReader.ReadTensorBytes(const Info: TSafeTensorInfo;
  ByteOffset, ByteCount: Int64; Dest: Pointer);
begin
  if ByteCount <= 0 then exit;
  FStreams[Info.Shard].Position :=
    FDataStarts[Info.Shard] + Info.DataBegin + ByteOffset;
  FStreams[Info.Shard].ReadBuffer(Dest^, ByteCount);
end;

procedure TNNetSafeTensorsReader.LoadTensorRawBytes(const pName: string;
  out Dest: TBytes);
var
  Info: TSafeTensorInfo;
  Len: Int64;
begin
  Info := GetInfo(pName);
  Len := Info.DataEnd - Info.DataBegin;
  SetLength(Dest, Len);
  if Len = 0 then exit;
  ReadTensorBytes(Info, 0, Len, @Dest[0]);
end;

{ TNNetSafeTensorsWriter }

// Escapes S for embedding in a JSON string literal: backslash, double
// quote and control characters (< U+0020) are escaped; everything else
// (including UTF-8 multi-byte sequences) passes through verbatim.
function JsonEscapeString(const S: string): string;
var
  i, Len: integer;
  C: char;
begin
  Result := '';
  Len := Length(S);
  for i := 1 to Len do
  begin
    C := S[i];
    case C of
      '"': Result := Result + '\"';
      '\': Result := Result + '\\';
      #8: Result := Result + '\b';
      #9: Result := Result + '\t';
      #10: Result := Result + '\n';
      #12: Result := Result + '\f';
      #13: Result := Result + '\r';
      else
        if C < #32 then
          Result := Result + '\u' + IntToHex(Ord(C), 4)
        else
          Result := Result + C;
    end;
  end;
end;

constructor TNNetSafeTensorsWriter.Create(const pFileName: string);
begin
  inherited Create;
  FFileName := pFileName;
  FMetaKeys := TStringList.Create;
  FMetaValues := TStringList.Create;
  FSaved := false;
end;

destructor TNNetSafeTensorsWriter.Destroy;
begin
  FMetaValues.Free;
  FMetaKeys.Free;
  inherited Destroy;
end;

function TNNetSafeTensorsWriter.FindTensor(const pName: string): integer;
var
  i, Hi: integer;
begin
  Hi := High(FTensors);
  for i := 0 to Hi do
    if FTensors[i].Name = pName then exit(i);
  Result := -1;
end;

procedure TNNetSafeTensorsWriter.SetMetadata(const pKey, pValue: string);
var
  Idx: integer;
begin
  Idx := FMetaKeys.IndexOf(pKey);
  if Idx >= 0 then
    FMetaValues[Idx] := pValue
  else
  begin
    FMetaKeys.Add(pKey);
    FMetaValues.Add(pValue);
  end;
end;

procedure TNNetSafeTensorsWriter.AddTensorFlat(const pName: string;
  const pShape: array of Int64; Src: TNNetVolume;
  pDType: TSafeTensorsWriteDType = stwF32);
var
  NumElements, MaxIdx: Int64;
  i, Idx, ElemBytes, ShapeHi: integer;
  SinglePtr: PSingle;
begin
  if pName = '' then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: cannot write a tensor with an empty name: %s',
      [FFileName]);
  if pName = '__metadata__' then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: "__metadata__" is reserved (use SetMetadata): %s',
      [FFileName]);
  if FindTensor(pName) >= 0 then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: duplicate tensor name "%s": %s', [pName, FFileName]);
  NumElements := 1;
  ShapeHi := High(pShape);
  for i := 0 to ShapeHi do
  begin
    if pShape[i] < 0 then
      raise ESafeTensorsError.CreateFmt(
        'safetensors: tensor "%s" has a negative dimension: %s',
        [pName, FFileName]);
    NumElements := NumElements * pShape[i];
  end;
  if NumElements > High(integer) then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: tensor "%s" is too large (%d elements): %s',
      [pName, NumElements, FFileName]);
  if NumElements <> Src.Size then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: tensor "%s" shape declares %d elements but the source ' +
      'volume holds %d: %s', [pName, NumElements, Src.Size, FFileName]);
  Idx := Length(FTensors);
  SetLength(FTensors, Idx + 1);
  FTensors[Idx].Name := pName;
  FTensors[Idx].DType := pDType;
  SetLength(FTensors[Idx].Shape, Length(pShape));
  for i := 0 to ShapeHi do
    FTensors[Idx].Shape[i] := pShape[i];
  if pDType = stwF32 then ElemBytes := 4 else ElemBytes := 2;
  SetLength(FTensors[Idx].Data, NumElements * ElemBytes);
  MaxIdx := NumElements - 1;
  if NumElements > 0 then
  begin
    case pDType of
      stwF32:
        begin
          // Element-wise copy through PSingle so the bytes are F32 even if
          // TNeuralFloat is ever widened.
          SinglePtr := PSingle(@FTensors[Idx].Data[0]);
          for i := 0 to MaxIdx do
          begin
            SinglePtr^ := Src.FData[i];
            Inc(SinglePtr);
          end;
        end;
      stwF16:
        // Rule #18: one TNNetVolume primitive over the whole tensor, so an
        // AVX2 build narrows 8 singles per iteration through F16C instead of
        // calling the scalar encoder per element. NumElements is bounded by
        // High(integer) above.
        TNNetVolume.EncodeF16(TNeuralHalfArrPtr(@FTensors[Idx].Data[0]),
          TNeuralFloatArrPtr(@Src.FData[0]), integer(NumElements));
      stwBF16:
        // Rule #18, as for stwF16 above: one TNNetVolume primitive over the
        // whole tensor, 8 elements per iteration on an AVX2 build.
        TNNetVolume.EncodeBF16(TNeuralHalfArrPtr(@FTensors[Idx].Data[0]),
          TNeuralFloatArrPtr(@Src.FData[0]), integer(NumElements));
    end;
  end;
end;

function TNNetSafeTensorsWriter.Count: integer;
begin
  Result := Length(FTensors);
end;

function TNNetSafeTensorsWriter.BuildHeaderJson: string;
var
  i, j, MetaCount, MetaMax, Hi: integer;
  ShapeHi: integer;
  Offset: Int64;
  Entry: string;
begin
  // Built by hand (not fpjson) so the output is deterministic plain ASCII
  // with no locale-dependent formatting; offsets/shapes are integers and
  // strings go through JsonEscapeString.
  Result := '{';
  MetaCount := FMetaKeys.Count;
  if MetaCount > 0 then
  begin
    Result := Result + '"__metadata__":{';
    MetaMax := MetaCount - 1;
    for i := 0 to MetaMax do
    begin
      if i > 0 then Result := Result + ',';
      Result := Result + '"' + JsonEscapeString(FMetaKeys[i]) + '":"' +
        JsonEscapeString(FMetaValues[i]) + '"';
    end;
    Result := Result + '}';
    if Length(FTensors) > 0 then Result := Result + ',';
  end;
  Offset := 0;
  Hi := High(FTensors);
  for i := 0 to Hi do
  begin
    if i > 0 then Result := Result + ',';
    case FTensors[i].DType of
      stwF16: Entry := '"' + JsonEscapeString(FTensors[i].Name) +
        '":{"dtype":"F16","shape":[';
      stwBF16: Entry := '"' + JsonEscapeString(FTensors[i].Name) +
        '":{"dtype":"BF16","shape":[';
      else Entry := '"' + JsonEscapeString(FTensors[i].Name) +
        '":{"dtype":"F32","shape":[';
    end;
    ShapeHi := High(FTensors[i].Shape);
    for j := 0 to ShapeHi do
    begin
      if j > 0 then Entry := Entry + ',';
      Entry := Entry + IntToStr(FTensors[i].Shape[j]);
    end;
    Entry := Entry + '],"data_offsets":[' + IntToStr(Offset) + ',' +
      IntToStr(Offset + Length(FTensors[i].Data)) + ']}';
    Offset := Offset + Length(FTensors[i].Data);
    Result := Result + Entry;
  end;
  Result := Result + '}';
  // Pad to an 8-byte boundary with spaces (valid JSON whitespace) so the
  // data section is aligned, like the reference Python serializer.
  while (8 + Length(Result)) mod 8 <> 0 do
    Result := Result + ' ';
end;

procedure TNNetSafeTensorsWriter.SaveToFile;
var
  HeaderJson: string;
  HeaderLen: QWord;
  Stream: TFileStream;
  i, Hi: integer;
begin
  if FSaved then
    raise ESafeTensorsError.CreateFmt(
      'safetensors: file already written (SaveToFile called twice): %s',
      [FFileName]);
  HeaderJson := BuildHeaderJson;
  Stream := TFileStream.Create(FFileName, fmCreate);
  try
    HeaderLen := Length(HeaderJson);
    {$IFDEF ENDIAN_BIG}
    HeaderLen := SwapEndian(HeaderLen);
    {$ENDIF}
    Stream.WriteBuffer(HeaderLen, 8); // little-endian uint64
    Stream.WriteBuffer(HeaderJson[1], Length(HeaderJson));
    Hi := High(FTensors);
    for i := 0 to Hi do
      if Length(FTensors[i].Data) > 0 then
        Stream.WriteBuffer(FTensors[i].Data[0], Length(FTensors[i].Data));
  finally
    Stream.Free;
  end;
  FSaved := true;
end;

{ Model export/import helpers }

// True when every neuron in L has the same weight-volume shape as
// Neurons[0] - the packed [NeuronCount, SizeY, SizeX, Depth] layout applies.
function LayerHasUniformNeurons(L: TNNetLayer): boolean;
var
  j, MaxNeurons: integer;
  W0, Wj: TNNetVolume;
begin
  MaxNeurons := L.Neurons.Count - 1;
  W0 := L.FArrNeurons[0].Weights;
  for j := 1 to MaxNeurons do
  begin
    Wj := L.FArrNeurons[j].Weights;
    if (Wj.SizeX <> W0.SizeX) or
       (Wj.SizeY <> W0.SizeY) or
       (Wj.Depth <> W0.Depth) then
      exit(false);
  end;
  Result := true;
end;

function LayerTensorBaseName(NN: TNNet; LayerIdx: integer): string;
begin
  Result := 'layer_' + IntToStr(LayerIdx) + '.' +
    NN.Layers[LayerIdx].ClassName;
end;

procedure SaveNNetToSafeTensors(NN: TNNet; const pFileName: string);
begin
  SaveNNetToSafeTensorsEx(NN, pFileName, stwF32);
end;

procedure SaveNNetToSafeTensorsEx(NN: TNNet; const pFileName: string;
  pDType: TSafeTensorsWriteDType);
var
  Writer: TNNetSafeTensorsWriter;
  Tmp: TNNetVolume;
  L: TNNetLayer;
  W: TNNetVolume;
  LayerIdx, j, Cursor, NeuronCount, MaxNeurons, LayerMax: integer;
  Base: string;
begin
  NN.EnsureHostWeights();
  Writer := TNNetSafeTensorsWriter.Create(pFileName);
  Tmp := TNNetVolume.Create;
  // Build the fast neuron mirror so the indexed FArrNeurons access below is
  // valid for every layer (even ones not yet run through a forward pass).
  NN.BuildArrNeurons();
  try
    Writer.SetMetadata('format', 'cai-neural-api/v1');
    LayerMax := NN.Layers.Count - 1;
    for LayerIdx := 0 to LayerMax do
    begin
      L := NN.Layers[LayerIdx];
      NeuronCount := L.Neurons.Count;
      MaxNeurons := NeuronCount - 1;
      if (NeuronCount = 0) or L.LinkedNeurons then continue;
      Base := LayerTensorBaseName(NN, LayerIdx);
      if LayerHasUniformNeurons(L) then
      begin
        W := L.FArrNeurons[0].Weights;
        Tmp.ReSize(NeuronCount * W.Size, 1, 1);
        Cursor := 0;
        for j := 0 to MaxNeurons do
        begin
          W := L.FArrNeurons[j].Weights;
          Move(W.FData[0], Tmp.FData[Cursor], W.Size * csNeuralFloatSize);
          Inc(Cursor, W.Size);
        end;
        Writer.AddTensorFlat(Base + '.weights',
          [NeuronCount, W.SizeY, W.SizeX, W.Depth], Tmp, pDType);
      end
      else
      begin
        for j := 0 to MaxNeurons do
        begin
          W := L.FArrNeurons[j].Weights;
          Writer.AddTensorFlat(
            Base + '.neuron_' + IntToStr(j) + '.weights',
            [W.SizeY, W.SizeX, W.Depth], W, pDType);
        end;
      end;
      Tmp.ReSize(NeuronCount, 1, 1);
      for j := 0 to MaxNeurons do
        Tmp.FData[j] := L.FArrNeurons[j].BiasWeight;
      Writer.AddTensorFlat(Base + '.biases', [NeuronCount], Tmp, pDType);
    end;
    Writer.SaveToFile;
  finally
    Tmp.Free;
    Writer.Free;
  end;
end;

procedure LoadNNetFromSafeTensors(NN: TNNet; const pFileName: string);
var
  Reader: TNNetSafeTensorsReader;
  Tmp: TNNetVolume;
  L: TNNetLayer;
  LayerIdx, j, Cursor, NeuronCount, MaxNeurons, LayerMax: integer;
  W: TNNetVolume;
  Base, TensorName: string;

  procedure LoadExpected(const pName: string; ExpectedElements: integer);
  begin
    if not Reader.HasTensor(pName) then
      raise ESafeTensorsError.CreateFmt(
        'safetensors: net layout expects tensor "%s" but the file does ' +
        'not contain it (was it saved from an identically-structured ' +
        'net?): %s', [pName, pFileName]);
    Reader.LoadTensorFlat(pName, Tmp);
    if Tmp.Size <> ExpectedElements then
      raise ESafeTensorsError.CreateFmt(
        'safetensors: tensor "%s" holds %d elements but the layer ' +
        'expects %d: %s', [pName, Tmp.Size, ExpectedElements, pFileName]);
  end;

begin
  NN.EnsureHostWeights();
  Reader := TNNetSafeTensorsReader.Create(pFileName);
  Tmp := TNNetVolume.Create;
  // Build the fast neuron mirror so the indexed FArrNeurons access below is
  // valid for every layer (even ones not yet run through a forward pass).
  NN.BuildArrNeurons();
  try
    LayerMax := NN.Layers.Count - 1;
    for LayerIdx := 0 to LayerMax do
    begin
      L := NN.Layers[LayerIdx];
      NeuronCount := L.Neurons.Count;
      MaxNeurons := NeuronCount - 1;
      if (NeuronCount = 0) or L.LinkedNeurons then continue;
      Base := LayerTensorBaseName(NN, LayerIdx);
      if LayerHasUniformNeurons(L) then
      begin
        LoadExpected(Base + '.weights',
          NeuronCount * L.FArrNeurons[0].Weights.Size);
        Cursor := 0;
        for j := 0 to MaxNeurons do
        begin
          W := L.FArrNeurons[j].Weights;
          Move(Tmp.FData[Cursor], W.FData[0], W.Size * csNeuralFloatSize);
          Inc(Cursor, W.Size);
        end;
      end
      else
      begin
        for j := 0 to MaxNeurons do
        begin
          TensorName := Base + '.neuron_' + IntToStr(j) + '.weights';
          W := L.FArrNeurons[j].Weights;
          LoadExpected(TensorName, W.Size);
          Move(Tmp.FData[0], W.FData[0], W.Size * csNeuralFloatSize);
        end;
      end;
      LoadExpected(Base + '.biases', NeuronCount);
      for j := 0 to MaxNeurons do
        L.FArrNeurons[j].BiasWeight := Tmp.FData[j];
      L.ClearInertia();
      L.ClearDeltas();
      L.FlushWeightCache();
    end;
  finally
    Tmp.Free;
    Reader.Free;
  end;
end;

end.
