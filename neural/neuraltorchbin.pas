unit neuraltorchbin;
// Pure-Pascal reader for PyTorch "pytorch_model.bin" checkpoints - the two
// torch.save containers (the long tail of older / fine-tuned HF repos
// that never got converted to safetensors, e.g. cerebras/Cerebras-GPT-*
// and roneneldan/TinyStories-*).
//
// File layout (torch.save, _use_new_zipfile_serialization=True, the default
// since torch 1.6): a ZIP archive containing
//   <archive>/data.pkl     a pickle (protocol 2) of the state_dict
//   <archive>/data/<N>     one raw little-endian storage blob per tensor
//   <archive>/version, byteorder, ...   small metadata entries (ignored,
//                          except byteorder which must be "little")
// All entries are STORED (uncompressed), so tensor data can be read straight
// from the container at an absolute file offset.
//
// LEGACY FILES (the default before torch 1.6, still written with
// _use_new_zipfile_serialization=False) hold, one after the other:
//   a pickle of a magic number, a pickle of the protocol version (1001),
//   a pickle of facts about the writing machine (little_endian must be true),
//   the pickle of the state_dict and a pickle of the list of storage keys;
//   then per key, in list order, an int64 element count and the raw storage.
// The first bytes of the file tell which container it is. Both go through
// the same restricted unpickler and the same tensor table code.
//
// SECURITY: pickle is a Turing-complete VM and unpickling untrusted data is
// arbitrary code execution - the hazard that motivated safetensors. A
// state_dict however only ever uses a dozen data-shaped opcodes plus
// persistent-id storage references. TNNetTorchBinReader implements EXACTLY
// that subset as a RESTRICTED unpickler:
//   * only the opcodes listed in the dispatcher below are accepted;
//   * GLOBAL/STACK_GLOBAL must name a whitelisted symbol (collections
//     OrderedDict, torch._utils _rebuild_tensor_v2 / _rebuild_parameter,
//     and the torch.*Storage dtype classes) - anything else (e.g. the
//     classic `os system` payload) raises ETorchBinError;
//   * REDUCE only ever calls those whitelisted callables; BUILD is accepted
//     only as a dict's attribute dict (dropped), INST / OBJ / NEWOBJ not
//     at all.
// Nothing is ever executed; the unpickler only builds a passive object tree.
// Non-tensor leaves (None/bool/int/float/str and list lengths) become
// read-only metadata named by their dotted path from the pickle root.
//
// The reader subclasses TNNetSafeTensorsReader and populates the same
// tensor table (same dtype strings, same flat row-major semantics), so the
// whole public API - HasTensor/DimSize/LoadTensorFlat/... including the
// F16/BF16 decoding - is inherited unchanged and the neuralpretrained.pas
// importer builders accept either format transparently.
//
// SHARDED CHECKPOINTS: large .bin repos ship as
// pytorch_model-00001-of-000NN.bin shards plus a
// pytorch_model.bin.index.json with the SAME {"metadata": {...},
// "weight_map": {"tensor.name": "shard file", ...}} layout as the
// safetensors index. Pass the index path to Create (detected by its
// ".json" extension, mirroring TNNetSafeTensorsReader) and the reader
// opens every referenced shard (resolved relative to the index's
// directory) behind the same API. The weight_map is validated: a tensor
// mapped to a shard that does not contain it, a duplicate tensor name
// across shards, or a missing shard file all raise ETorchBinError.
//
// Out of scope (raises a descriptive error): the tar format older than the
// legacy one, storage views and big-endian data in legacy files,
// DEFLATE-compressed entries, and non-contiguous tensors other than a
// transposed matrix (the projections of openai/clip-vit-base-patch32).
//
// This unit is coded by Claude (AI).
{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, contnrs, fpjson, jsonparser, neuralvolume, neuralsafetensors;

const
  // Tensor name under which a checkpoint whose pickle root is a bare tensor
  // (not a dict) is exposed.
  TorchBinBareTensorName = 'tensor';

type
  ETorchBinError = class(Exception);

  TTorchBinMetadataKind = (tmkNone, tmkBool, tmkInt, tmkFloat, tmkStr,
    tmkList);
  TTorchBinMetadataKindSet = set of TTorchBinMetadataKind;

  // One non-tensor value of a torch.save dict. Name is the dotted path from
  // the pickle root (list items are named by index: 'holdout.0').
  TTorchBinMetadata = record
    Name: string;
    Kind: TTorchBinMetadataKind;
    IntVal: Int64;    // tmkInt value; tmkBool 0/1; tmkList item count
    FloatVal: double; // tmkFloat value
    StrVal: string;   // tmkStr value
  end;

  { TNNetTorchBinReader }
  // Opens a torch.save checkpoint (zip or legacy container), runs the
  // restricted unpickler over the pickled state_dict and exposes every
  // tensor of it through the inherited TNNetSafeTensorsReader
  // API. Raises ETorchBinError on anything outside the state_dict pickle
  // subset - it never executes pickled code and never silently returns
  // garbage.
  TNNetTorchBinReader = class(TNNetSafeTensorsReader)
  private type
    TPickleKind = (pkNone, pkBool, pkInt, pkFloat, pkStr, pkTuple, pkList,
      pkDict, pkGlobal, pkPersId, pkTensor, pkMark);
    // The unpickler builds a passive tree of these. One list per file owns
    // them all: pickle graphs share nodes via the memo.
    TPickleNode = class
    public
      Kind: TPickleKind;
      IntVal: Int64;
      FloatVal: double;
      StrVal: string;                  // pkStr value; pkGlobal module
      NameVal: string;                 // pkGlobal symbol name
      Items: array of TPickleNode;     // pkTuple/pkList items
      Keys, Vals: array of TPickleNode; // pkDict entries (insertion order)
      // pkPersId payload: one reference to a storage
      StorageKey: string;
      StorageDType: string;            // safetensors dtype string ('F32', ...)
      StorageElemSize: integer;        // bytes per element
      StorageNumel: Int64;             // total elements in the storage
      StorageFilePos: Int64;           // legacy files: first byte; 0 = unknown
      // pkTensor payload (from _rebuild_tensor_v2)
      Storage: TPickleNode;            // the pkPersId node
      StorageOffset: Int64;            // element offset of this view
      Shape: array of Int64;
      Stride: array of Int64;
    end;
  private
    // FZip*/FArchivePrefix describe the shard CURRENTLY being parsed
    // (FCurShard); each OpenBinShard call overwrites them after baking
    // absolute byte offsets into the inherited tensor table.
    FZipNames: array of string;   // entry names from the central directory
    FZipMethod: array of word;    // compression method (0 = stored)
    FZipCompSize: array of QWord; // compressed byte size
    FZipSize: array of QWord;     // uncompressed byte size
    FZipLocalOfs: array of QWord; // local-header offset
    FArchivePrefix: string;       // "<archive>/" before data.pkl and data/
    FCurShard: integer;           // shard index currently being parsed
    FMetadata: array of TTorchBinMetadata; // [0..FMetadataCount-1] in use
    FMetadataCount: integer;
    // FMetadata index of pName, raising when it holds a kind outside
    // pKinds; -1 when absent.
    function FindMetadataOfKind(const pName: string;
      pKinds: TTorchBinMetadataKindSet): integer;
    // Current shard's file path - for error messages.
    function ShardPath: string;
    procedure ParseZipDirectory(Stream: TFileStream);
    function FindZipEntry(const pEntryName: string): integer;
    // Absolute file offset of a STORED entry's first data byte (resolved
    // through its local header: filename/extra lengths differ from the
    // central directory copies - torch pads extras for 64-byte alignment).
    function ZipEntryDataOffset(Stream: TFileStream;
      EntryIdx: integer): Int64;
    function ReadZipEntry(Stream: TFileStream; EntryIdx: integer): TBytes;
    // Adds a new node to PickleNodes, which owns it.
    function NewPickleNode(PickleNodes: TFPObjectList;
      pKind: TPickleKind): TPickleNode;
    procedure AppendDictEntry(Dict, Key, Value: TPickleNode);
    // Runs the restricted unpickler over the one pickle that starts at
    // PicklePos, moves PicklePos past it and returns the root object.
    function ParsePickle(const Pickle: TBytes; var PicklePos: Int64;
      PickleNodes: TFPObjectList): TPickleNode;
    // Records the metadata of the unpickled object Root and appends its
    // tensors to the inherited tensor table.
    procedure AddTensorsOfPickle(Root: TPickleNode;
      PickleNodes: TFPObjectList);
    // Absolute file offset of the first byte of the storage of a tensor.
    function StorageDataOffset(Storage: TPickleNode;
      const pTensorName: string): Int64;
    function HasLegacyMagic(Stream: TFileStream): boolean;
    procedure ReadLegacyFile(Stream: TFileStream);
    // Sets StorageFilePos of every pkPersId node. StorageKeys lists the
    // storages in file order; the first one starts at FirstStoragePos.
    procedure LocateLegacyStorages(Stream: TFileStream;
      StorageKeys: TPickleNode; FirstStoragePos: Int64;
      PickleNodes: TFPObjectList);
    // Opens one torch.save file, parses it and appends its tensors (tagged
    // with the new shard index) to the inherited tensor table. Returns the
    // shard index. Mirrors TNNetSafeTensorsReader.OpenShard.
    function OpenBinShard(const pShardFileName: string): integer;
    // Parses a pytorch_model.bin.index.json and opens every referenced
    // shard. Mirrors TNNetSafeTensorsReader.OpenFromIndex.
    procedure OpenFromBinIndex(const pIndexFileName: string);
    // Raises for a transposed matrix, whose rows are not stored as rows.
    procedure CheckRowMajor(const pName: string);
  public
    constructor Create(const pFileName: string);
    // The elements row by row, also those of a transposed matrix.
    procedure LoadTensorFlat(const pName: string; Dest: TNNetVolume); override;
    function CanStreamTensorRows(const pName: string): boolean; override;
    procedure LoadTensorRowsFlat(const pName: string;
      FirstRow, RowCount, RowSize: integer; Dest: TNNetVolume); override;
    procedure LoadTensorRawBytes(const pName: string; out Dest: TBytes); override;
    function MetadataCount: integer;
    function MetadataAt(Idx: integer): TTorchBinMetadata;
    // Index of the metadata named pName (a dotted path such as 'args.lr');
    // -1 when absent.
    function FindMetadata(const pName: string): integer;
    function HasMetadata(const pName: string): boolean;
    // Typed getters: pDefault when pName is absent; ETorchBinError when it
    // holds another kind. Int also takes a bool, Float an int, Bool an int.
    function GetMetadataStr(const pName, pDefault: string): string;
    function GetMetadataInt(const pName: string; pDefault: Int64): Int64;
    function GetMetadataFloat(const pName: string; pDefault: double): double;
    function GetMetadataBool(const pName: string; pDefault: boolean): boolean;
  end;

implementation

const
  // Bounds the recursive walks over the unpickled tree: the memo lets a
  // hostile pickle build a container that contains itself.
  MaxPickleNestingDepth = 64;
  // Bounds the nodes RecordMetadata visits: memo-shared containers can make
  // a small pickle expand exponentially when walked as a tree.
  MaxPickleVisitCount = 1 shl 20;
  // Bounds the memory of the dotted names: every item of a list repeats the
  // name of the list, which a hostile pickle can make megabytes long.
  MaxPickleNameBytes = 256 * 1024 * 1024;
  // Bounds the memory of the unpickled tree: a node takes over a hundred
  // bytes and a hostile pickle creates one per byte.
  MaxPickleNodeCount = 1 shl 22;
  // The pickles of a legacy file are read from one buffer of at most this size.
  MaxLegacyPickleBytes = 64 * 1024 * 1024;
  LegacyProtocolVersion = 1001;
  // The pickled magic number that starts a legacy torch.save file.
  LegacyMagicPickle: array[0..14] of byte = ($80, $02, $8A, $0A, $6C, $FC,
    $9C, $46, $F9, $20, $6A, $A8, $50, $19, $2E);

function DTypeOfStorageClass(const pClassName: string;
  out ByteSize: integer): string;
begin
  ByteSize := 0;
  if pClassName = 'FloatStorage' then begin ByteSize := 4; exit('F32'); end;
  if pClassName = 'HalfStorage' then begin ByteSize := 2; exit('F16'); end;
  if pClassName = 'BFloat16Storage' then
    begin ByteSize := 2; exit('BF16'); end;
  if pClassName = 'LongStorage' then begin ByteSize := 8; exit('I64'); end;
  if pClassName = 'DoubleStorage' then begin ByteSize := 8; exit('F64'); end;
  if pClassName = 'IntStorage' then begin ByteSize := 4; exit('I32'); end;
  if pClassName = 'ShortStorage' then begin ByteSize := 2; exit('I16'); end;
  if pClassName = 'CharStorage' then begin ByteSize := 1; exit('I8'); end;
  if pClassName = 'ByteStorage' then begin ByteSize := 1; exit('U8'); end;
  if pClassName = 'BoolStorage' then begin ByteSize := 1; exit('BOOL'); end;
  Result := '';
end;

function GlobalIsWhitelisted(const pModule, pName: string): boolean;
var
  Ignored: integer;
begin
  if (pModule = 'collections') and (pName = 'OrderedDict') then exit(true);
  if (pModule = 'torch._utils') and
     ((pName = '_rebuild_tensor_v2') or (pName = '_rebuild_parameter')) then
    exit(true);
  // The storage dtype classes ('torch FloatStorage', ...) only ever appear
  // inside persistent-id tuples, but they are loaded via GLOBAL like any
  // other symbol.
  if (pModule = 'torch') and
     (DTypeOfStorageClass(pName, Ignored) <> '') then exit(true);
  Result := false;
end;

{ TNNetTorchBinReader }

constructor TNNetTorchBinReader.Create(const pFileName: string);
begin
  inherited CreateBare; // Create(pFileName) would parse as safetensors
  FFileName := pFileName;
  if not FileExists(pFileName) then
    raise ETorchBinError.CreateFmt('torch.bin: file not found: %s',
      [pFileName]);
  // A ".json" extension means a sharded-checkpoint index
  // (pytorch_model.bin.index.json - the same weight_map layout as the
  // safetensors index); anything else is a single torch.save file.
  if LowerCase(ExtractFileExt(pFileName)) = '.json' then
    OpenFromBinIndex(pFileName)
  else
    OpenBinShard(pFileName);
end;

function TNNetTorchBinReader.ShardPath: string;
begin
  Result := FShardNames[FCurShard];
end;

function TNNetTorchBinReader.MetadataCount: integer;
begin
  Result := FMetadataCount;
end;

function TNNetTorchBinReader.MetadataAt(Idx: integer): TTorchBinMetadata;
begin
  if (Idx < 0) or (Idx >= FMetadataCount) then
    raise ETorchBinError.CreateFmt(
      'torch.bin: metadata index %d out of range (0..%d): %s',
      [Idx, FMetadataCount - 1, FFileName]);
  Result := FMetadata[Idx];
end;

function TNNetTorchBinReader.FindMetadata(const pName: string): integer;
var
  MetadataIdx, MaxMetadataPos: integer;
begin
  MaxMetadataPos := FMetadataCount - 1;
  for MetadataIdx := 0 to MaxMetadataPos do
    if FMetadata[MetadataIdx].Name = pName then exit(MetadataIdx);
  Result := -1;
end;

function TNNetTorchBinReader.HasMetadata(const pName: string): boolean;
begin
  Result := FindMetadata(pName) >= 0;
end;

function TNNetTorchBinReader.FindMetadataOfKind(const pName: string;
  pKinds: TTorchBinMetadataKindSet): integer;
const
  KindNames: array[TTorchBinMetadataKind] of string =
    ('None', 'bool', 'int', 'float', 'str', 'list');
begin
  Result := FindMetadata(pName);
  if (Result >= 0) and not (FMetadata[Result].Kind in pKinds) then
    raise ETorchBinError.CreateFmt(
      'torch.bin: metadata "%s" is a %s, not the requested type: %s',
      [pName, KindNames[FMetadata[Result].Kind], FFileName]);
end;

function TNNetTorchBinReader.GetMetadataStr(
  const pName, pDefault: string): string;
var
  Idx: integer;
begin
  Idx := FindMetadataOfKind(pName, [tmkStr]);
  if Idx < 0 then exit(pDefault);
  Result := FMetadata[Idx].StrVal;
end;

function TNNetTorchBinReader.GetMetadataInt(const pName: string;
  pDefault: Int64): Int64;
var
  Idx: integer;
begin
  Idx := FindMetadataOfKind(pName, [tmkInt, tmkBool]);
  if Idx < 0 then exit(pDefault);
  Result := FMetadata[Idx].IntVal;
end;

function TNNetTorchBinReader.GetMetadataFloat(const pName: string;
  pDefault: double): double;
var
  Idx: integer;
begin
  Idx := FindMetadataOfKind(pName, [tmkFloat, tmkInt]);
  if Idx < 0 then exit(pDefault);
  if FMetadata[Idx].Kind = tmkInt then
    Result := FMetadata[Idx].IntVal
  else
    Result := FMetadata[Idx].FloatVal;
end;

function TNNetTorchBinReader.GetMetadataBool(const pName: string;
  pDefault: boolean): boolean;
var
  Idx: integer;
begin
  Idx := FindMetadataOfKind(pName, [tmkBool, tmkInt]);
  if Idx < 0 then exit(pDefault);
  Result := FMetadata[Idx].IntVal <> 0;
end;

function TNNetTorchBinReader.OpenBinShard(
  const pShardFileName: string): integer;
var
  Stream: TFileStream;
  PklIdx, ByteOrderIdx: integer;
  PickleBytes, ByteOrderBytes: TBytes;
  ByteOrderStr: string;
  PickleNodes: TFPObjectList;
  PicklePos: Int64;
begin
  if not FileExists(pShardFileName) then
    raise ETorchBinError.CreateFmt('torch.bin: file not found: %s',
      [pShardFileName]);
  RaiseIfGitLfsPointer(pShardFileName, ETorchBinError);
  Stream := TFileStream.Create(pShardFileName,
    fmOpenRead or fmShareDenyWrite);
  // Register the stream in the inherited shard table immediately so the
  // inherited destructor owns it even if parsing fails below. Tensor
  // offsets are stored ABSOLUTE, so the shard data section is the whole
  // file (FDataStarts[shard] = 0).
  Result := Length(FStreams);
  SetLength(FStreams, Result + 1);
  SetLength(FShardNames, Result + 1);
  SetLength(FDataStarts, Result + 1);
  SetLength(FDataSizes, Result + 1);
  FStreams[Result] := Stream;
  FShardNames[Result] := pShardFileName;
  FDataStarts[Result] := 0;
  FDataSizes[Result] := Stream.Size;
  FCurShard := Result;
  if HasLegacyMagic(Stream) then
  begin
    ReadLegacyFile(Stream);
    exit;
  end;
  ParseZipDirectory(Stream);
  ByteOrderIdx := FindZipEntry(FArchivePrefix + 'byteorder');
  if ByteOrderIdx >= 0 then
  begin
    ByteOrderBytes := ReadZipEntry(Stream, ByteOrderIdx);
    SetString(ByteOrderStr, PAnsiChar(@ByteOrderBytes[0]),
      Length(ByteOrderBytes));
    if Trim(ByteOrderStr) <> 'little' then
      raise ETorchBinError.CreateFmt(
        'torch.bin: byteorder "%s" not supported (little-endian only): %s',
        [Trim(ByteOrderStr), pShardFileName]);
  end;
  PklIdx := FindZipEntry(FArchivePrefix + 'data.pkl');
  PickleBytes := ReadZipEntry(Stream, PklIdx);
  PicklePos := 0;
  PickleNodes := TFPObjectList.Create(True);
  try
    AddTensorsOfPickle(ParsePickle(PickleBytes, PicklePos, PickleNodes),
      PickleNodes);
  finally
    PickleNodes.Free;
  end;
end;

function TNNetTorchBinReader.HasLegacyMagic(Stream: TFileStream): boolean;
var
  FirstBytes: array[0..High(LegacyMagicPickle)] of byte;
begin
  Stream.Position := 0;
  Result := (Stream.Read(FirstBytes, SizeOf(FirstBytes)) =
    SizeOf(FirstBytes)) and
    CompareMem(@FirstBytes, @LegacyMagicPickle, SizeOf(FirstBytes));
end;

procedure TNNetTorchBinReader.ReadLegacyFile(Stream: TFileStream);
var
  Head: TBytes;
  HeadSize, HeadPos: Int64;
  PickleNodes: TFPObjectList;
  Protocol, SystemFacts, Root, StorageKeys: TPickleNode;
  FactPos, MaxFactPos: integer;
  IsLittleEndian: boolean;
begin
  HeadSize := Stream.Size;
  if HeadSize > MaxLegacyPickleBytes then HeadSize := MaxLegacyPickleBytes;
  SetLength(Head, HeadSize);
  Stream.Position := 0;
  Stream.ReadBuffer(Head[0], HeadSize);
  HeadPos := SizeOf(LegacyMagicPickle);
  PickleNodes := TFPObjectList.Create(True);
  try
    Protocol := ParsePickle(Head, HeadPos, PickleNodes);
    if (Protocol.Kind <> pkInt) or
       (Protocol.IntVal <> LegacyProtocolVersion) then
      raise ETorchBinError.CreateFmt(
        'torch.bin: the legacy torch.save file does not have protocol ' +
        'version %d, the only supported one: %s',
        [LegacyProtocolVersion, ShardPath]);
    SystemFacts := ParsePickle(Head, HeadPos, PickleNodes);
    IsLittleEndian := false;
    MaxFactPos := High(SystemFacts.Keys);
    for FactPos := 0 to MaxFactPos do
      if (SystemFacts.Keys[FactPos].Kind = pkStr) and
         (SystemFacts.Keys[FactPos].StrVal = 'little_endian') then
        IsLittleEndian := (SystemFacts.Vals[FactPos].Kind = pkBool) and
          (SystemFacts.Vals[FactPos].IntVal = 1);
    if not IsLittleEndian then
      raise ETorchBinError.CreateFmt(
        'torch.bin: the legacy torch.save file does not say that its data ' +
        'is little-endian, the only supported byte order: %s', [ShardPath]);
    Root := ParsePickle(Head, HeadPos, PickleNodes);
    StorageKeys := ParsePickle(Head, HeadPos, PickleNodes);
    LocateLegacyStorages(Stream, StorageKeys, HeadPos, PickleNodes);
    AddTensorsOfPickle(Root, PickleNodes);
  finally
    PickleNodes.Free;
  end;
end;

procedure TNNetTorchBinReader.LocateLegacyStorages(Stream: TFileStream;
  StorageKeys: TPickleNode; FirstStoragePos: Int64;
  PickleNodes: TFPObjectList);
var
  // References holds every pkPersId node, sorted by key; FirstReferences
  // holds the first one of each key.
  References, FirstReferences: TStringList;
  Node, Previous: TPickleNode;
  NodePos, MaxNodePos, ReferencePos, MaxReferencePos: integer;
  KeyPos, MaxKeyPos, FoundPos: integer;
  FilePos, StoredCount: Int64;

  procedure Fail(const Msg, pStorageKey: string);
  begin
    raise ETorchBinError.CreateFmt('torch.bin: storage "%s" %s: %s',
      [pStorageKey, Msg, ShardPath]);
  end;

begin
  if StorageKeys.Kind <> pkList then
    raise ETorchBinError.CreateFmt(
      'torch.bin: the legacy torch.save file has no list of storage keys: %s',
      [ShardPath]);
  References := TStringList.Create;
  FirstReferences := TStringList.Create;
  try
    References.CaseSensitive := True;
    References.UseLocale := False;
    FirstReferences.CaseSensitive := True;
    FirstReferences.UseLocale := False;
    MaxNodePos := PickleNodes.Count - 1;
    for NodePos := 0 to MaxNodePos do
    begin
      Node := TPickleNode(PickleNodes[NodePos]);
      if Node.Kind = pkPersId then References.AddObject(Node.StorageKey, Node);
    end;
    References.Sort;
    MaxReferencePos := References.Count - 1;
    Previous := nil;
    for ReferencePos := 0 to MaxReferencePos do
    begin
      Node := TPickleNode(References.Objects[ReferencePos]);
      if (Previous = nil) or (Previous.StorageKey <> Node.StorageKey) then
        FirstReferences.AddObject(Node.StorageKey, Node)
      else if (Previous.StorageDType <> Node.StorageDType) or
        (Previous.StorageNumel <> Node.StorageNumel) then
        Fail('is referenced with two different types or sizes',
          Node.StorageKey);
      Previous := Node;
    end;
    FirstReferences.Sorted := True;

    FilePos := FirstStoragePos;
    MaxKeyPos := High(StorageKeys.Items);
    for KeyPos := 0 to MaxKeyPos do
    begin
      if StorageKeys.Items[KeyPos].Kind <> pkStr then
        raise ETorchBinError.CreateFmt(
          'torch.bin: storage key %d is not a string: %s',
          [KeyPos, ShardPath]);
      if not FirstReferences.Find(StorageKeys.Items[KeyPos].StrVal,
        FoundPos) then
        Fail('is in the list of storage keys but belongs to no tensor',
          StorageKeys.Items[KeyPos].StrVal);
      Node := TPickleNode(FirstReferences.Objects[FoundPos]);
      if Node.StorageFilePos > 0 then
        Fail('is twice in the list of storage keys', Node.StorageKey);
      if Stream.Size - FilePos < SizeOf(StoredCount) then
        Fail('is missing because the file is truncated', Node.StorageKey);
      Stream.Position := FilePos;
      Stream.ReadBuffer(StoredCount, SizeOf(StoredCount));
      StoredCount := LEtoN(StoredCount);
      FilePos := FilePos + SizeOf(StoredCount);
      if StoredCount <> Node.StorageNumel then
        Fail(Format('has %d elements in the file but %d in the pickle',
          [StoredCount, Node.StorageNumel]), Node.StorageKey);
      if StoredCount > (Stream.Size - FilePos) div Node.StorageElemSize then
        Fail(Format('declares %d %s elements but only %d bytes are left in ' +
          'the file', [StoredCount, Node.StorageDType,
          Stream.Size - FilePos]), Node.StorageKey);
      Node.StorageFilePos := FilePos;
      FilePos := FilePos + StoredCount * Node.StorageElemSize;
    end;

    for ReferencePos := 0 to MaxReferencePos do
    begin
      Node := TPickleNode(References.Objects[ReferencePos]);
      FirstReferences.Find(Node.StorageKey, FoundPos);
      Node.StorageFilePos :=
        TPickleNode(FirstReferences.Objects[FoundPos]).StorageFilePos;
      if Node.StorageFilePos = 0 then
        Fail('belongs to a tensor but is not in the list of storage keys',
          Node.StorageKey);
    end;
  finally
    FirstReferences.Free;
    References.Free;
  end;
end;

procedure TNNetTorchBinReader.OpenFromBinIndex(const pIndexFileName: string);
var
  IndexText: TStringList;
  Root: TJSONData;
  WeightMap: TJSONData;
  WeightMapObj: TJSONObject;
  BaseDir, ShardFile, MappedTensor: string;
  ShardFiles: TStringList;
  i, ShardIdx, TensorIdx, WeightMapCount, WeightMapMax: integer;
begin
  BaseDir := ExtractFilePath(pIndexFileName);
  RaiseIfGitLfsPointer(pIndexFileName, ETorchBinError);
  IndexText := TStringList.Create;
  ShardFiles := TStringList.Create;
  Root := nil;
  try
    IndexText.LoadFromFile(pIndexFileName);
    RaiseIfJSONNestsTooDeep(IndexText.Text, pIndexFileName, ETorchBinError);
    try
      Root := GetJSON(IndexText.Text);
    except
      on E: Exception do
        raise ETorchBinError.CreateFmt(
          'torch.bin: index is not valid JSON (%s): %s',
          [E.Message, pIndexFileName]);
    end;
    if not (Root is TJSONObject) then
      raise ETorchBinError.CreateFmt(
        'torch.bin: index JSON is not an object: %s', [pIndexFileName]);
    WeightMap := TJSONObject(Root).Find('weight_map');
    if not (WeightMap is TJSONObject) then
      raise ETorchBinError.CreateFmt(
        'torch.bin: index has no "weight_map" object: %s',
        [pIndexFileName]);
    WeightMapObj := TJSONObject(WeightMap);
    WeightMapCount := WeightMapObj.Count;
    if WeightMapCount = 0 then
      raise ETorchBinError.CreateFmt(
        'torch.bin: index "weight_map" is empty: %s', [pIndexFileName]);
    // Open each distinct shard once, in first-mention order.
    ShardFiles.Sorted := False;
    WeightMapMax := WeightMapCount - 1;
    for i := 0 to WeightMapMax do
    begin
      if not (WeightMapObj.Items[i].JSONType = jtString) then
        raise ETorchBinError.CreateFmt(
          'torch.bin: index weight_map entry "%s" is not a string: %s',
          [WeightMapObj.Names[i], pIndexFileName]);
      ShardFile := WeightMapObj.Items[i].AsString;
      if ShardFiles.IndexOf(ShardFile) < 0 then
      begin
        ShardFiles.Add(ShardFile);
        OpenBinShard(BaseDir + ShardFile);
      end;
    end;
    // Validate the weight_map against the shard state_dicts: every mapped
    // tensor must exist and live in the shard the index claims.
    for i := 0 to WeightMapMax do
    begin
      MappedTensor := WeightMapObj.Names[i];
      ShardFile := WeightMapObj.Items[i].AsString;
      ShardIdx := ShardFiles.IndexOf(ShardFile);
      TensorIdx := FindTensor(MappedTensor);
      if TensorIdx < 0 then
        raise ETorchBinError.CreateFmt(
          'torch.bin: index maps tensor "%s" to shard "%s" but no shard ' +
          'contains it: %s', [MappedTensor, ShardFile, pIndexFileName]);
      if FTensors[TensorIdx].Shard <> ShardIdx then
        raise ETorchBinError.CreateFmt(
          'torch.bin: index maps tensor "%s" to shard "%s" but it lives ' +
          'in "%s": %s', [MappedTensor, ShardFile,
           FShardNames[FTensors[TensorIdx].Shard], pIndexFileName]);
    end;
  finally
    Root.Free;
    ShardFiles.Free;
    IndexText.Free;
  end;
end;

procedure TNNetTorchBinReader.ParseZipDirectory(Stream: TFileStream);
const
  EOCD_SIG = $06054B50;       // end of central directory
  Z64_LOCATOR_SIG = $07064B50; // zip64 EOCD locator
  Z64_EOCD_SIG = $06064B50;   // zip64 end of central directory
  CDIR_SIG = $02014B50;       // central directory file header
var
  Tail: TBytes;
  TailLen, ScanPos, EocdPos: Int64;
  EntryCount: QWord;
  CDirOfs: QWord;
  Z64EocdOfs: QWord;
  EntryCnt: QWord;
  EntryMax: QWord;
  Sig: Cardinal;
  Method: word;
  CompSize32, Size32, LocalOfs32: Cardinal;
  CompSize, Size, LocalOfs: QWord;
  NameLen, ExtraLen, CommentLen: word;
  EntryName: string;
  Extra: TBytes;
  ExtraPos, FieldId, FieldLen: integer;
  ZipIdx: integer;
  SlashPos: integer;
  ZipNamesHi: integer;

  function ReadWordAt(const Buf: TBytes; Ofs: Int64): word;
  begin
    Result := Buf[Ofs] or (word(Buf[Ofs + 1]) shl 8);
  end;

  function ReadDWordAt(const Buf: TBytes; Ofs: Int64): Cardinal;
  begin
    Result := Buf[Ofs] or (Cardinal(Buf[Ofs + 1]) shl 8) or
      (Cardinal(Buf[Ofs + 2]) shl 16) or (Cardinal(Buf[Ofs + 3]) shl 24);
  end;

  function ReadQWordAt(const Buf: TBytes; Ofs: Int64): QWord;
  begin
    Result := QWord(ReadDWordAt(Buf, Ofs)) or
      (QWord(ReadDWordAt(Buf, Ofs + 4)) shl 32);
  end;

begin
  if Stream.Size < 22 then
    raise ETorchBinError.CreateFmt(
      'torch.bin: the file is too small to be a torch.save checkpoint ' +
      '(%d bytes): %s',
      [Stream.Size, ShardPath]);
  // The EOCD record sits in the last 22..22+65535 bytes (variable comment).
  TailLen := 22 + 65535 + 20; // + room for the zip64 locator just before it
  if TailLen > Stream.Size then TailLen := Stream.Size;
  SetLength(Tail, TailLen);
  Stream.Position := Stream.Size - TailLen;
  Stream.ReadBuffer(Tail[0], TailLen);
  EocdPos := -1;
  ScanPos := TailLen - 22;
  while ScanPos >= 0 do
  begin
    if ReadDWordAt(Tail, ScanPos) = EOCD_SIG then
    begin
      EocdPos := ScanPos;
      break;
    end;
    Dec(ScanPos);
  end;
  if EocdPos < 0 then
    raise ETorchBinError.CreateFmt(
      'torch.bin: neither a torch.save zip checkpoint (no zip ' +
      'end-of-central-directory record) nor a legacy torch.save file; the ' +
      'older tar format is not supported: %s', [ShardPath]);
  EntryCount := ReadWordAt(Tail, EocdPos + 10);
  CDirOfs := ReadDWordAt(Tail, EocdPos + 16);
  if (EntryCount = $FFFF) or (CDirOfs = $FFFFFFFF) then
  begin
    // zip64: a locator record sits 20 bytes before the EOCD and points at
    // the zip64 EOCD, which carries the real 64-bit values.
    if (EocdPos < 20) or
       (ReadDWordAt(Tail, EocdPos - 20) <> Z64_LOCATOR_SIG) then
      raise ETorchBinError.CreateFmt(
        'torch.bin: zip64 sizes announced but no zip64 locator found: %s',
        [ShardPath]);
    Z64EocdOfs := ReadQWordAt(Tail, EocdPos - 20 + 8);
    SetLength(Tail, 56);
    Stream.Position := Z64EocdOfs;
    Stream.ReadBuffer(Tail[0], 56);
    if ReadDWordAt(Tail, 0) <> Z64_EOCD_SIG then
      raise ETorchBinError.CreateFmt(
        'torch.bin: zip64 end-of-central-directory signature missing: %s',
        [ShardPath]);
    EntryCount := ReadQWordAt(Tail, 32);
    CDirOfs := ReadQWordAt(Tail, 48);
  end;
  if EntryCount = 0 then
    raise ETorchBinError.CreateFmt('torch.bin: zip archive is empty: %s',
      [ShardPath]);
  // Walk the central directory.
  Stream.Position := CDirOfs;
  SetLength(FZipNames, EntryCount);
  SetLength(FZipMethod, EntryCount);
  SetLength(FZipCompSize, EntryCount);
  SetLength(FZipSize, EntryCount);
  SetLength(FZipLocalOfs, EntryCount);
  EntryMax := EntryCount - 1;
  for EntryCnt := 0 to EntryMax do
  begin
    SetLength(Tail, 46);
    Stream.ReadBuffer(Tail[0], 46);
    Sig := ReadDWordAt(Tail, 0);
    if Sig <> CDIR_SIG then
      raise ETorchBinError.CreateFmt(
        'torch.bin: bad central-directory entry signature $%x at entry ' +
        '%d: %s', [Sig, EntryCnt, ShardPath]);
    Method := ReadWordAt(Tail, 10);
    CompSize32 := ReadDWordAt(Tail, 20);
    Size32 := ReadDWordAt(Tail, 24);
    NameLen := ReadWordAt(Tail, 28);
    ExtraLen := ReadWordAt(Tail, 30);
    CommentLen := ReadWordAt(Tail, 32);
    LocalOfs32 := ReadDWordAt(Tail, 42);
    SetLength(EntryName, NameLen);
    if NameLen > 0 then Stream.ReadBuffer(EntryName[1], NameLen);
    CompSize := CompSize32;
    Size := Size32;
    LocalOfs := LocalOfs32;
    SetLength(Extra, ExtraLen);
    if ExtraLen > 0 then Stream.ReadBuffer(Extra[0], ExtraLen);
    // zip64 extended-information extra field (id $0001): 64-bit values for
    // exactly those header fields that saturated at $FFFFFFFF, in the
    // fixed order uncompressed size, compressed size, local-header offset.
    ExtraPos := 0;
    while ExtraPos + 4 <= ExtraLen do
    begin
      FieldId := ReadWordAt(Extra, ExtraPos);
      FieldLen := ReadWordAt(Extra, ExtraPos + 2);
      if FieldId = $0001 then
      begin
        ExtraPos := ExtraPos + 4;
        if Size32 = $FFFFFFFF then
        begin
          Size := ReadQWordAt(Extra, ExtraPos);
          ExtraPos := ExtraPos + 8;
        end;
        if CompSize32 = $FFFFFFFF then
        begin
          CompSize := ReadQWordAt(Extra, ExtraPos);
          ExtraPos := ExtraPos + 8;
        end;
        if LocalOfs32 = $FFFFFFFF then
          LocalOfs := ReadQWordAt(Extra, ExtraPos);
        break;
      end;
      ExtraPos := ExtraPos + 4 + FieldLen;
    end;
    if CommentLen > 0 then
      Stream.Position := Stream.Position + CommentLen;
    FZipNames[EntryCnt] := EntryName;
    FZipMethod[EntryCnt] := Method;
    FZipCompSize[EntryCnt] := CompSize;
    FZipSize[EntryCnt] := Size;
    FZipLocalOfs[EntryCnt] := LocalOfs;
  end;
  // The archive prefix is whatever precedes "data.pkl" ("<archive>/" for
  // torch.save; "" is tolerated for hand-rolled containers).
  FArchivePrefix := '';
  ZipIdx := -1;
  ZipNamesHi := High(FZipNames);
  for ScanPos := 0 to ZipNamesHi do
    if (FZipNames[ScanPos] = 'data.pkl') or
       (Copy(FZipNames[ScanPos],
         Length(FZipNames[ScanPos]) - 8, 9) = '/data.pkl') then
    begin
      ZipIdx := ScanPos;
      break;
    end;
  if ZipIdx < 0 then
    raise ETorchBinError.CreateFmt(
      'torch.bin: no data.pkl entry in the zip (not a torch.save ' +
      'checkpoint?): %s', [ShardPath]);
  SlashPos := Length(FZipNames[ZipIdx]) - Length('data.pkl');
  FArchivePrefix := Copy(FZipNames[ZipIdx], 1, SlashPos);
end;

function TNNetTorchBinReader.FindZipEntry(const pEntryName: string): integer;
var
  i, ZipNamesHi: integer;
begin
  ZipNamesHi := High(FZipNames);
  for i := 0 to ZipNamesHi do
    if FZipNames[i] = pEntryName then exit(i);
  Result := -1;
end;

function TNNetTorchBinReader.ZipEntryDataOffset(Stream: TFileStream;
  EntryIdx: integer): Int64;
const
  LOCAL_SIG = $04034B50;
var
  Hdr: array[0..29] of byte;
  Sig: Cardinal;
  NameLen, ExtraLen: word;
begin
  Stream.Position := FZipLocalOfs[EntryIdx];
  Stream.ReadBuffer(Hdr[0], 30);
  Sig := Hdr[0] or (Cardinal(Hdr[1]) shl 8) or (Cardinal(Hdr[2]) shl 16) or
    (Cardinal(Hdr[3]) shl 24);
  if Sig <> LOCAL_SIG then
    raise ETorchBinError.CreateFmt(
      'torch.bin: bad local-header signature for zip entry "%s": %s',
      [FZipNames[EntryIdx], ShardPath]);
  // The LOCAL name/extra lengths can differ from the central directory's
  // (torch pads the local extra field to 64-byte-align tensor data).
  NameLen := Hdr[26] or (word(Hdr[27]) shl 8);
  ExtraLen := Hdr[28] or (word(Hdr[29]) shl 8);
  Result := FZipLocalOfs[EntryIdx] + 30 + NameLen + ExtraLen;
end;

function TNNetTorchBinReader.ReadZipEntry(Stream: TFileStream;
  EntryIdx: integer): TBytes;
begin
  Result := nil;
  if FZipMethod[EntryIdx] <> 0 then
    raise ETorchBinError.CreateFmt(
      'torch.bin: zip entry "%s" uses compression method %d; only STORED ' +
      '(0) entries are supported (torch.save never compresses): %s',
      [FZipNames[EntryIdx], FZipMethod[EntryIdx], ShardPath]);
  SetLength(Result, FZipSize[EntryIdx]);
  if FZipSize[EntryIdx] = 0 then exit;
  Stream.Position := ZipEntryDataOffset(Stream, EntryIdx);
  Stream.ReadBuffer(Result[0], Length(Result));
end;

function TNNetTorchBinReader.NewPickleNode(PickleNodes: TFPObjectList;
  pKind: TPickleKind): TPickleNode;
begin
  if PickleNodes.Count >= MaxPickleNodeCount then
    raise ETorchBinError.CreateFmt(
      'torch.bin: the pickle holds more than %d values: %s',
      [MaxPickleNodeCount, ShardPath]);
  Result := TPickleNode.Create;
  Result.Kind := pKind;
  PickleNodes.Add(Result);
end;

procedure TNNetTorchBinReader.AppendDictEntry(Dict, Key, Value: TPickleNode);
var
  EntryPos: integer;
begin
  EntryPos := Length(Dict.Keys);
  SetLength(Dict.Keys, EntryPos + 1);
  SetLength(Dict.Vals, EntryPos + 1);
  Dict.Keys[EntryPos] := Key;
  Dict.Vals[EntryPos] := Value;
end;

function TNNetTorchBinReader.ParsePickle(const Pickle: TBytes;
  var PicklePos: Int64; PickleNodes: TFPObjectList): TPickleNode;
var
  Stack: array of TPickleNode;
  StackTop: integer;
  Memo: array of TPickleNode;
  MemoNext: integer;    // MEMOIZE writes here (= #memo entries so far)
  Pos: Int64;           // read cursor into Pickle
  PickleLen: Int64;
  i, j: integer;
  Node, ValNode: TPickleNode;
  MemoHi, LongLenM1, NodeItemsHi: integer;
  PairCnt, KeyBase: integer;

  procedure Fail(const Msg: string);
  begin
    raise ETorchBinError.CreateFmt('torch.bin: %s (pickle offset %d): %s',
      [Msg, Pos, ShardPath]);
  end;

  procedure FailAtEnd;
  begin
    if PickleLen = MaxLegacyPickleBytes then
      Fail(Format('truncated pickle stream, or pickles longer than the ' +
        'supported %d bytes', [MaxLegacyPickleBytes]))
    else
      Fail('truncated pickle stream');
  end;

  function NewNode(pKind: TPickleKind): TPickleNode;
  begin
    Result := NewPickleNode(PickleNodes, pKind);
  end;

  procedure Push(pNode: TPickleNode);
  begin
    if StackTop + 1 >= Length(Stack) then
      SetLength(Stack, (StackTop + 2) * 2);
    Inc(StackTop);
    Stack[StackTop] := pNode;
  end;

  function Pop: TPickleNode;
  begin
    if StackTop < 0 then Fail('pickle stack underflow');
    Result := Stack[StackTop];
    Dec(StackTop);
  end;

  function NeedBytes(Count: Int64): Int64; // returns start, advances Pos
  begin
    if Pos + Count > PickleLen then FailAtEnd;
    Result := Pos;
    Pos := Pos + Count;
  end;

  function ReadByte: byte;
  begin
    Result := Pickle[NeedBytes(1)];
  end;

  function ReadUInt2: word;
  var
    P: Int64;
  begin
    P := NeedBytes(2);
    Result := Pickle[P] or (word(Pickle[P + 1]) shl 8);
  end;

  function ReadUInt4: Cardinal;
  var
    P: Int64;
  begin
    P := NeedBytes(4);
    Result := Pickle[P] or (Cardinal(Pickle[P + 1]) shl 8) or
      (Cardinal(Pickle[P + 2]) shl 16) or (Cardinal(Pickle[P + 3]) shl 24);
  end;

  function ReadString(Len: Int64): string;
  var
    P: Int64;
  begin
    P := NeedBytes(Len);
    SetLength(Result, Len);
    if Len > 0 then Move(Pickle[P], Result[1], Len);
  end;

  function ReadLine: string; // newline-terminated GLOBAL argument
  var
    StartPos: Int64;
  begin
    StartPos := Pos;
    while (Pos < PickleLen) and (Pickle[Pos] <> 10) do Inc(Pos);
    if Pos >= PickleLen then FailAtEnd;
    SetLength(Result, Pos - StartPos);
    if Pos > StartPos then
      Move(Pickle[StartPos], Result[1], Pos - StartPos);
    Inc(Pos); // consume the newline
  end;

  procedure MemoPut(Idx: Cardinal);
  begin
    if StackTop < 0 then Fail('BINPUT/MEMOIZE on an empty stack');
    // A pickler memoizes a value once and counts from 0 (Python 2: from 1).
    if Idx > PickleNodes.Count then Fail('memo index out of range');
    if Idx >= Cardinal(Length(Memo)) then SetLength(Memo, (Idx + 1) * 2);
    Memo[Idx] := Stack[StackTop];
    if Int64(Idx) + 1 > MemoNext then MemoNext := Idx + 1;
  end;

  function MemoGet(Idx: Cardinal): TPickleNode;
  begin
    if (Idx >= Cardinal(Length(Memo))) or (Memo[Idx] = nil) then
      Fail('BINGET of an unset memo slot');
    Result := Memo[Idx];
  end;

  // Pops stack entries down to the topmost MARK into a fresh node of
  // pKind (preserving order); pops the MARK itself too.
  function PopToMark(pKind: TPickleKind): TPickleNode;
  var
    MarkPos, n: integer;
  begin
    MarkPos := StackTop;
    while (MarkPos >= 0) and (Stack[MarkPos].Kind <> pkMark) do
      Dec(MarkPos);
    if MarkPos < 0 then Fail('no MARK on the pickle stack');
    Result := NewNode(pKind);
    SetLength(Result.Items, StackTop - MarkPos);
    for n := MarkPos + 1 to StackTop do
      Result.Items[n - MarkPos - 1] := Stack[n];
    StackTop := MarkPos - 1;
  end;

  function TupleN(Count: integer): TPickleNode;
  var
    n: integer;
  begin
    Result := NewNode(pkTuple);
    SetLength(Result.Items, Count);
    for n := Count - 1 downto 0 do
      Result.Items[n] := Pop;
  end;

  function NodeAsInt(pNode: TPickleNode; const What: string): Int64;
  begin
    if pNode = nil then Fail(What + ' is missing');
    if not (pNode.Kind in [pkInt, pkBool]) then
      Fail(What + ' is not an integer');
    Result := pNode.IntVal;
  end;

  // Wraps the popped tuple ('storage', StorageClass, key, location, numel)
  // as a storage reference - see torch.serialization persistent_id.
  function ParseStorageReference(StorageT: TPickleNode): TPickleNode;
  var
    ItemCount: integer;
  begin
    ItemCount := Length(StorageT.Items);
    if (StorageT.Kind <> pkTuple) or
       (ItemCount < 5) or (ItemCount > 6) or
       (StorageT.Items[0].Kind <> pkStr) or
       (StorageT.Items[0].StrVal <> 'storage') or
       (StorageT.Items[1].Kind <> pkGlobal) or
       (StorageT.Items[2].Kind <> pkStr) then
      Fail('unrecognized persistent id (expected the ''storage'' tuple)');
    // Legacy files add view_metadata, None for a storage with its own data.
    if (ItemCount = 6) and (StorageT.Items[5].Kind <> pkNone) then
      Fail('a storage that is a view of another one is not supported');
    Result := NewNode(pkPersId);
    Result.StorageKey := StorageT.Items[2].StrVal;
    Result.StorageDType := DTypeOfStorageClass(StorageT.Items[1].NameVal,
      Result.StorageElemSize);
    if Result.StorageElemSize = 0 then
      Fail('"' + StorageT.Items[1].NameVal + '" is not a storage class');
    Result.StorageNumel := NodeAsInt(StorageT.Items[4], 'storage numel');
    if Result.StorageNumel < 0 then Fail('negative storage numel');
  end;

  // REDUCE dispatcher - the only "calls" the restricted unpickler performs,
  // each one a hard-coded constructor for a whitelisted symbol.
  function ApplyReduce(Callable, Args: TPickleNode): TPickleNode;
  var
    SizeT, StrideT: TPickleNode;
    n, SizeItemsHi: integer;
  begin
    if Callable.Kind <> pkGlobal then
      Fail('REDUCE callable is not a GLOBAL');
    if Args.Kind <> pkTuple then Fail('REDUCE args are not a tuple');
    if (Callable.StrVal = 'collections') and
       (Callable.NameVal = 'OrderedDict') then
    begin
      // OrderedDict(): a fresh dict; pickle fills it via SETITEM(S). Python 2
      // passes the entries as an argument instead.
      if (Length(Args.Items) > 0) and ((Args.Items[0].Kind <> pkList) or
         (Length(Args.Items[0].Items) > 0)) then
        Fail('OrderedDict with its entries as an argument (written by ' +
          'Python 2) is not supported');
      exit(NewNode(pkDict));
    end;
    if (Callable.StrVal = 'torch._utils') and
       (Callable.NameVal = '_rebuild_parameter') then
    begin
      // _rebuild_parameter(tensor, requires_grad, hooks) -> the tensor.
      if (Length(Args.Items) < 1) or (Args.Items[0].Kind <> pkTensor) then
        Fail('_rebuild_parameter expects a tensor argument');
      exit(Args.Items[0]);
    end;
    if (Callable.StrVal = 'torch._utils') and
       (Callable.NameVal = '_rebuild_tensor_v2') then
    begin
      // _rebuild_tensor_v2(storage_persid, storage_offset, size, stride,
      //                    requires_grad, backward_hooks[, metadata])
      if Length(Args.Items) < 6 then
        Fail('_rebuild_tensor_v2 expects at least 6 arguments');
      if Args.Items[0].Kind <> pkPersId then
        Fail('_rebuild_tensor_v2 storage is not a persistent id');
      Result := NewNode(pkTensor);
      Result.Storage := Args.Items[0];
      Result.StorageOffset := NodeAsInt(Args.Items[1], 'storage_offset');
      SizeT := Args.Items[2];
      StrideT := Args.Items[3];
      if (SizeT.Kind <> pkTuple) or (StrideT.Kind <> pkTuple) or
         (Length(SizeT.Items) <> Length(StrideT.Items)) then
        Fail('_rebuild_tensor_v2 size/stride are not matching tuples');
      SetLength(Result.Shape, Length(SizeT.Items));
      SetLength(Result.Stride, Length(StrideT.Items));
      SizeItemsHi := High(SizeT.Items);
      for n := 0 to SizeItemsHi do
      begin
        Result.Shape[n] := NodeAsInt(SizeT.Items[n], 'tensor size');
        Result.Stride[n] := NodeAsInt(StrideT.Items[n], 'tensor stride');
        if Result.Shape[n] < 0 then Fail('negative tensor size');
      end;
      exit;
    end;
    Fail('REDUCE on non-whitelisted callable "' + Callable.StrVal + ' ' +
      Callable.NameVal + '"');
    Result := nil; // unreachable
  end;

  procedure HandleGlobal(const Module, Name: string);
  var
    G: TPickleNode;
  begin
    if not GlobalIsWhitelisted(Module, Name) then
      Fail('refusing GLOBAL "' + Module + ' ' + Name + '" - only the ' +
        'state_dict whitelist (collections OrderedDict, torch._utils ' +
        '_rebuild_tensor_v2/_rebuild_parameter, torch *Storage) is allowed');
    G := NewNode(pkGlobal);
    G.StrVal := Module;
    G.NameVal := Name;
    Push(G);
  end;

var
  Op: byte;
  Module, SymName: string;
  Cnt: Cardinal;
  LongLen: byte;
  Accum: QWord;
  Stopped: boolean;
  FloatBits: QWord;
begin
  PickleLen := Length(Pickle);
  Pos := PicklePos;
  StackTop := -1;
  SetLength(Stack, 64);
  SetLength(Memo, 256);
  MemoHi := High(Memo);
  for i := 0 to MemoHi do Memo[i] := nil;
  MemoNext := 0;
  Result := nil;
  Stopped := false;
  while not Stopped do
  begin
    Op := ReadByte;
    case Op of
      $80: // PROTO
        if ReadByte > 5 then Fail('unsupported pickle protocol');
      $2E: // STOP '.'
        begin
          Result := Pop;
          Stopped := true;
        end;
      $7D: Push(NewNode(pkDict));   // EMPTY_DICT '}'
      $5D: Push(NewNode(pkList));   // EMPTY_LIST ']'
      $29: Push(NewNode(pkTuple));  // EMPTY_TUPLE ')'
      $28: Push(NewNode(pkMark));   // MARK '('
      $4E: Push(NewNode(pkNone));   // NONE 'N'
      $88, $89: // NEWTRUE / NEWFALSE
        begin
          Node := NewNode(pkBool);
          Node.IntVal := Ord(Op = $88);
          Push(Node);
        end;
      $4B: // BININT1 'K'
        begin
          Node := NewNode(pkInt);
          Node.IntVal := ReadByte;
          Push(Node);
        end;
      $4D: // BININT2 'M'
        begin
          Node := NewNode(pkInt);
          Node.IntVal := ReadUInt2;
          Push(Node);
        end;
      $4A: // BININT 'J' (signed 32-bit)
        begin
          Node := NewNode(pkInt);
          Node.IntVal := Int32(ReadUInt4);
          Push(Node);
        end;
      $8A: // LONG1: n bytes little-endian two's complement
        begin
          LongLen := ReadByte;
          if LongLen > 8 then
            Fail('LONG1 integer wider than 64 bits');
          Accum := 0;
          LongLenM1 := LongLen - 1;
          for i := 0 to LongLenM1 do
            Accum := Accum or (QWord(ReadByte) shl (8 * i));
          // Sign-extend from the top bit of the last byte.
          if (LongLen > 0) and (LongLen < 8) and
             (Accum and (QWord(1) shl (8 * LongLen - 1)) <> 0) then
            Accum := Accum or (QWord($FFFFFFFFFFFFFFFF) shl (8 * LongLen));
          Node := NewNode(pkInt);
          Node.IntVal := Int64(Accum);
          Push(Node);
        end;
      $47: // BINFLOAT 'G': 8-byte BIG-endian IEEE double
        begin
          FloatBits := 0;
          for i := 0 to 7 do
            FloatBits := (FloatBits shl 8) or ReadByte;
          Node := NewNode(pkFloat);
          Node.FloatVal := PDouble(@FloatBits)^;
          Push(Node);
        end;
      $58: // BINUNICODE 'X'
        begin
          Node := NewNode(pkStr);
          Node.StrVal := ReadString(ReadUInt4);
          Push(Node);
        end;
      $8C: // SHORT_BINUNICODE (protocol 4)
        begin
          Node := NewNode(pkStr);
          Node.StrVal := ReadString(ReadByte);
          Push(Node);
        end;
      $55: // SHORT_BINSTRING 'U'
        begin
          Node := NewNode(pkStr);
          Node.StrVal := ReadString(ReadByte);
          Push(Node);
        end;
      $71: MemoPut(ReadByte);    // BINPUT 'q'
      $72: MemoPut(ReadUInt4);   // LONG_BINPUT 'r'
      $94: // MEMOIZE (protocol 4)
        begin
          Cnt := MemoNext;
          MemoPut(Cnt);
        end;
      $68: Push(MemoGet(ReadByte));  // BINGET 'h'
      $6A: Push(MemoGet(ReadUInt4)); // LONG_BINGET 'j'
      $63: // GLOBAL 'c': two newline-terminated lines
        begin
          Module := ReadLine;
          SymName := ReadLine;
          HandleGlobal(Module, SymName);
        end;
      $93: // STACK_GLOBAL (protocol 4): pops name, module
        begin
          Node := Pop; // name
          ValNode := Pop; // module
          if (Node.Kind <> pkStr) or (ValNode.Kind <> pkStr) then
            Fail('STACK_GLOBAL arguments are not strings');
          HandleGlobal(ValNode.StrVal, Node.StrVal);
        end;
      $51: Push(ParseStorageReference(Pop)); // BINPERSID 'Q'
      $74: Push(PopToMark(pkTuple)); // TUPLE 't'
      $85: Push(TupleN(1));          // TUPLE1
      $86: Push(TupleN(2));          // TUPLE2
      $87: Push(TupleN(3));          // TUPLE3
      $52: // REDUCE 'R'
        begin
          Node := Pop;    // args
          ValNode := Pop; // callable
          Push(ApplyReduce(ValNode, Node));
        end;
      $73: // SETITEM 's'
        begin
          Node := Pop;    // value
          ValNode := Pop; // key
          if StackTop < 0 then Fail('SETITEM on an empty stack');
          if Stack[StackTop].Kind <> pkDict then
            Fail('SETITEM(S) on a non-dict');
          AppendDictEntry(Stack[StackTop], ValNode, Node);
        end;
      $75: // SETITEMS 'u': alternating key/value pairs down to MARK
        begin
          Node := PopToMark(pkTuple);
          if Length(Node.Items) mod 2 <> 0 then
            Fail('SETITEMS with an odd number of stack entries');
          if StackTop < 0 then Fail('SETITEMS on an empty stack');
          ValNode := Stack[StackTop];
          if ValNode.Kind <> pkDict then Fail('SETITEM(S) on a non-dict');
          // The whole batch is sized once: a state_dict arrives as one
          // SETITEMS of every tensor, so appending pair by pair would
          // regrow both arrays per key.
          PairCnt := Length(Node.Items) shr 1;
          KeyBase := Length(ValNode.Keys);
          SetLength(ValNode.Keys, KeyBase + PairCnt);
          SetLength(ValNode.Vals, KeyBase + PairCnt);
          for i := 0 to PairCnt - 1 do
          begin
            ValNode.Keys[KeyBase + i] := Node.Items[2 * i];
            ValNode.Vals[KeyBase + i] := Node.Items[2 * i + 1];
          end;
        end;
      $61: // APPEND 'a'
        begin
          Node := Pop;
          if (StackTop < 0) or (Stack[StackTop].Kind <> pkList) then
            Fail('APPEND on a non-list');
          ValNode := Stack[StackTop];
          SetLength(ValNode.Items, Length(ValNode.Items) + 1);
          ValNode.Items[High(ValNode.Items)] := Node;
        end;
      $65: // APPENDS 'e'
        begin
          Node := PopToMark(pkTuple);
          if (StackTop < 0) or (Stack[StackTop].Kind <> pkList) then
            Fail('APPENDS on a non-list');
          ValNode := Stack[StackTop];
          j := Length(ValNode.Items);
          SetLength(ValNode.Items, j + Length(Node.Items));
          NodeItemsHi := High(Node.Items);
          for i := 0 to NodeItemsHi do
            ValNode.Items[j + i] := Node.Items[i];
        end;
      $62: // BUILD 'b': sets attributes (e.g. a state_dict's _metadata)
        begin
          Node := Pop; // state
          if (StackTop < 0) or (Stack[StackTop].Kind <> pkDict) or
             not (Node.Kind in [pkDict, pkNone]) then
            Fail('BUILD is only accepted as dict attributes on a dict');
        end;
      $95: // FRAME (protocol 4): 8-byte length hint, ignored
        NeedBytes(8);
      else
        Fail(Format('unsupported pickle opcode $%2.2x - outside the ' +
          'restricted state_dict subset', [Op]));
    end;
  end;
  PicklePos := Pos;
end;

function TNNetTorchBinReader.StorageDataOffset(Storage: TPickleNode;
  const pTensorName: string): Int64;
var
  EntryName: string;
  EntryIdx: integer;
begin
  if Storage.StorageFilePos > 0 then exit(Storage.StorageFilePos);
  EntryName := FArchivePrefix + 'data/' + Storage.StorageKey;
  EntryIdx := FindZipEntry(EntryName);
  if EntryIdx < 0 then
    raise ETorchBinError.CreateFmt(
      'torch.bin: tensor "%s" references missing storage entry "%s": %s',
      [pTensorName, EntryName, ShardPath]);
  if FZipMethod[EntryIdx] <> 0 then
    raise ETorchBinError.CreateFmt(
      'torch.bin: storage entry "%s" is compressed (method %d); only ' +
      'STORED entries are supported: %s',
      [EntryName, FZipMethod[EntryIdx], ShardPath]);
  if QWord(Storage.StorageNumel) >
     FZipSize[EntryIdx] div QWord(Storage.StorageElemSize) then
    raise ETorchBinError.CreateFmt(
      'torch.bin: storage "%s" declares %d %s elements but the zip ' +
      'entry holds only %d bytes: %s',
      [EntryName, Storage.StorageNumel, Storage.StorageDType,
       FZipSize[EntryIdx], ShardPath]);
  Result := ZipEntryDataOffset(FStreams[FCurShard], EntryIdx);
end;

procedure TNNetTorchBinReader.CheckRowMajor(const pName: string);
begin
  if GetInfo(pName).IsColumnMajor then
    raise ETorchBinError.CreateFmt('torch.bin: tensor "%s" is stored ' +
      'transposed; only LoadTensorFlat reads it: %s', [pName, FFileName]);
end;

procedure TNNetTorchBinReader.LoadTensorFlat(const pName: string;
  Dest: TNNetVolume);
var
  Info: TSafeTensorInfo;
  Stored: TNNetVolume;
begin
  Info := GetInfo(pName);
  if not Info.IsColumnMajor then
  begin
    inherited LoadTensorFlat(pName, Dest);
    exit;
  end;
  Stored := TNNetVolume.Create;
  try
    inherited LoadTensorFlat(pName, Stored);
    Stored.ReSize(Info.Shape[1], 1, Info.Shape[0]);
    Dest.CopyTransposingXD(Stored);
    Dest.ReSize(Stored.Size, 1, 1);
  finally
    Stored.Free;
  end;
end;

function TNNetTorchBinReader.CanStreamTensorRows(const pName: string): boolean;
begin
  Result := not GetInfo(pName).IsColumnMajor and
    inherited CanStreamTensorRows(pName);
end;

procedure TNNetTorchBinReader.LoadTensorRowsFlat(const pName: string;
  FirstRow, RowCount, RowSize: integer; Dest: TNNetVolume);
begin
  CheckRowMajor(pName);
  inherited LoadTensorRowsFlat(pName, FirstRow, RowCount, RowSize, Dest);
end;

procedure TNNetTorchBinReader.LoadTensorRawBytes(const pName: string;
  out Dest: TBytes);
begin
  CheckRowMajor(pName);
  inherited LoadTensorRawBytes(pName, Dest);
end;

procedure TNNetTorchBinReader.AddTensorsOfPickle(Root: TPickleNode;
  PickleNodes: TFPObjectList);
var
  i, j, TensorCnt: integer;
  NumElements: Int64;       // of the dims right of j: also dim j's stride
  ByteBegin: Int64;
  Node, ValNode: TPickleNode;
  RootKeysHi, NodeShapeHi: integer;
  HasNested, IsColumnMajor: boolean;
  VisitCount: integer;  // nodes RecordMetadata has walked
  NameBytes: Int64;     // total length of the names of those nodes

  procedure Fail(const Msg: string);
  begin
    raise ETorchBinError.CreateFmt('torch.bin: %s: %s', [Msg, ShardPath]);
  end;

  // Copies Src's entries into the flat dict Dst, joining nested sub-dict
  // levels with a dot exactly as torch's own state_dict names them. A
  // non-string key is copied verbatim so the materialization loop below
  // still rejects it loudly.
  procedure FlattenInto(Src, Dst: TPickleNode; const Prefix: string;
    Depth: integer);
  var
    n, SrcKeysHi: integer;
    KeyNode: TPickleNode;
    FullName: string;
  begin
    if Depth > MaxPickleNestingDepth then
      Fail(Format('dicts nested deeper than %d levels (or a cyclic dict)',
        [MaxPickleNestingDepth]));
    SrcKeysHi := High(Src.Keys);
    for n := 0 to SrcKeysHi do
    begin
      if Src.Keys[n].Kind <> pkStr then
      begin
        AppendDictEntry(Dst, Src.Keys[n], Src.Vals[n]);
        continue;
      end;
      FullName := Prefix + Src.Keys[n].StrVal;
      if Src.Vals[n].Kind = pkDict then
        FlattenInto(Src.Vals[n], Dst, FullName + '.', Depth + 1)
      else
      begin
        KeyNode := NewPickleNode(PickleNodes, pkStr);
        KeyNode.StrVal := FullName;
        AppendDictEntry(Dst, KeyNode, Src.Vals[n]);
      end;
    end;
  end;

  function AddMetadata(const pName: string;
    pKind: TTorchBinMetadataKind): integer;
  begin
    Result := FMetadataCount;
    if Result = Length(FMetadata) then
      SetLength(FMetadata, 2 * Result + 16);
    Inc(FMetadataCount);
    FMetadata[Result].Name := pName;
    FMetadata[Result].Kind := pKind;
    FMetadata[Result].IntVal := 0;
    FMetadata[Result].FloatVal := 0;
    FMetadata[Result].StrVal := '';
  end;

  // Records every non-tensor leaf under pNode as FMetadata, named by its
  // dotted path. Tensors, globals and persistent ids are not metadata.
  procedure RecordMetadata(pNode: TPickleNode; const pName: string;
    Depth: integer);
  var
    n, MaxItemPos, MetadataIdx: integer;
    Prefix: string;
  begin
    if Depth > MaxPickleNestingDepth then
      Fail(Format('values nested deeper than %d levels (or a cyclic ' +
        'container)', [MaxPickleNestingDepth]));
    Inc(VisitCount);
    if VisitCount > MaxPickleVisitCount then
      Fail(Format('more than %d values when walked as a tree (shared ' +
        'containers expand exponentially?)', [MaxPickleVisitCount]));
    NameBytes := NameBytes + Length(pName);
    if NameBytes > MaxPickleNameBytes then
      Fail(Format('the names of the values take more than %d bytes',
        [MaxPickleNameBytes]));
    case pNode.Kind of
      pkDict:
        begin
          if pName = '' then Prefix := '' else Prefix := pName + '.';
          MaxItemPos := High(pNode.Keys);
          for n := 0 to MaxItemPos do
            if pNode.Keys[n].Kind = pkStr then
              RecordMetadata(pNode.Vals[n], Prefix + pNode.Keys[n].StrVal,
                Depth + 1);
        end;
      pkList, pkTuple:
        begin
          MetadataIdx := AddMetadata(pName, tmkList);
          FMetadata[MetadataIdx].IntVal := Length(pNode.Items);
          MaxItemPos := High(pNode.Items);
          for n := 0 to MaxItemPos do
            RecordMetadata(pNode.Items[n], pName + '.' + IntToStr(n),
              Depth + 1);
        end;
      pkNone: AddMetadata(pName, tmkNone);
      // AddMetadata regrows FMetadata, so its index is taken before the
      // element is addressed.
      pkBool, pkInt:
        begin
          if pNode.Kind = pkBool then
            MetadataIdx := AddMetadata(pName, tmkBool)
          else
            MetadataIdx := AddMetadata(pName, tmkInt);
          FMetadata[MetadataIdx].IntVal := pNode.IntVal;
        end;
      pkFloat:
        begin
          MetadataIdx := AddMetadata(pName, tmkFloat);
          FMetadata[MetadataIdx].FloatVal := pNode.FloatVal;
        end;
      pkStr:
        begin
          MetadataIdx := AddMetadata(pName, tmkStr);
          FMetadata[MetadataIdx].StrVal := pNode.StrVal;
        end;
    end;
  end;

begin
  // A bare tensor (torch.save(tensor), e.g. a voice pack) becomes a
  // one-entry state_dict named TorchBinBareTensorName.
  if (Root <> nil) and (Root.Kind = pkTensor) then
  begin
    Node := NewPickleNode(PickleNodes, pkDict);
    ValNode := NewPickleNode(PickleNodes, pkStr);
    ValNode.StrVal := TorchBinBareTensorName;
    AppendDictEntry(Node, ValNode, Root);
    Root := Node;
  end;
  if (Root = nil) or (Root.Kind <> pkDict) then
    raise ETorchBinError.CreateFmt(
      'torch.bin: the pickled object is neither a dict/state_dict nor a ' +
      'tensor: %s', [ShardPath]);
  VisitCount := 0;
  NameBytes := 0;
  RecordMetadata(Root, '', 0);

  // ---- unwrap a nested checkpoint dict --------------------------------
  // Many checkpoints (e.g. Real-ESRGAN .pth) wrap the actual state_dict in
  // a single top-level key: {'params_ema': {<tensors>}} (or 'params',
  // 'state_dict', 'model'). If no top-level value is a tensor but one of
  // those keys holds a dict, descend into it. EMA weights are preferred.
  if Length(Root.Keys) > 0 then
  begin
    RootKeysHi := High(Root.Keys);
    ValNode := nil;
    for i := 0 to RootKeysHi do
      if Root.Vals[i].Kind = pkTensor then begin ValNode := Root.Vals[i]; break; end;
    if ValNode = nil then
    begin
      // No tensor at top level - look for a known wrapper key.
      Node := nil;
      for i := 0 to RootKeysHi do
        if (Root.Keys[i].Kind = pkStr) and (Root.Vals[i].Kind = pkDict) and
           (Root.Keys[i].StrVal = 'params_ema') then
        begin Node := Root.Vals[i]; break; end;
      if Node = nil then
        for i := 0 to RootKeysHi do
          if (Root.Keys[i].Kind = pkStr) and (Root.Vals[i].Kind = pkDict) and
             ((Root.Keys[i].StrVal = 'params') or
              (Root.Keys[i].StrVal = 'state_dict') or
              (Root.Keys[i].StrVal = 'model')) then
          begin Node := Root.Vals[i]; break; end;
      if Node <> nil then Root := Node;
    end;
  end;

  // ---- flatten a composite checkpoint ---------------------------------
  // Composite adapters (e.g. IP-Adapter's ip-adapter_sd15.bin) group their
  // tensors in nested sub-dicts: {'image_proj': {'proj.weight': ...},
  // 'ip_adapter': {'1.to_k_ip.weight': ...}}. torch joins state_dict name
  // levels with a dot, so flatten them into that same flat naming.
  HasNested := false;
  RootKeysHi := High(Root.Keys);
  for i := 0 to RootKeysHi do
    if Root.Vals[i].Kind = pkDict then begin HasNested := true; break; end;
  if HasNested then
  begin
    Node := NewPickleNode(PickleNodes, pkDict);
    FlattenInto(Root, Node, '', 0);
    Root := Node;
  end;

  // ---- materialize the tensor table from the unpickled state_dict ----
  // Appends to FTensors: with a sharded checkpoint each shard's
  // state_dict contributes its own tensors (duplicate names across
  // shards are rejected via FindTensor below).
  TensorCnt := Length(FTensors);
  SetLength(FTensors, TensorCnt + Length(Root.Keys));
  RootKeysHi := High(Root.Keys);
  for i := 0 to RootKeysHi do
  begin
    ValNode := Root.Vals[i];
    if ValNode.Kind <> pkTensor then continue; // RecordMetadata kept it
    if (Root.Keys[i].Kind <> pkStr) then
      raise ETorchBinError.CreateFmt(
        'torch.bin: state_dict key %d is not a string: %s',
        [i, ShardPath]);
    Node := ValNode;
    if FindTensor(Root.Keys[i].StrVal) >= 0 then
      raise ETorchBinError.CreateFmt(
        'torch.bin: duplicate state_dict tensor "%s": %s',
        [Root.Keys[i].StrVal, ShardPath]);
    IsColumnMajor := (Length(Node.Shape) = 2) and (Node.Shape[0] > 1) and
      (Node.Shape[1] > 1) and (Node.Stride[0] = 1) and
      (Node.Stride[1] = Node.Shape[0]);
    // Any other tensor must be contiguous: reject the exception loudly.
    // (PyTorch semantics: strides of size<=1 dims are irrelevant.)
    NumElements := 1;
    for j := High(Node.Shape) downto 0 do
    begin
      if not IsColumnMajor and (Node.Shape[j] > 1) and
         (Node.Stride[j] <> NumElements) then
        raise ETorchBinError.CreateFmt(
          'torch.bin: tensor "%s" is not contiguous (dim %d stride %d, ' +
          'expected %d) - non-contiguous tensors are not supported: %s',
          [Root.Keys[i].StrVal, j, Node.Stride[j], NumElements,
           ShardPath]);
      if (Node.Shape[j] > 0) and
         (NumElements > High(Int64) div Node.Shape[j]) then
        raise ETorchBinError.CreateFmt(
          'torch.bin: tensor "%s" has more elements than 64 bits can count: ' +
          '%s', [Root.Keys[i].StrVal, ShardPath]);
      NumElements := NumElements * Node.Shape[j];
    end;
    FTensors[TensorCnt].Name := Root.Keys[i].StrVal;
    AddTensorToIndex(TensorCnt);
    FTensors[TensorCnt].Shard := FCurShard;
    FTensors[TensorCnt].IsColumnMajor := IsColumnMajor;
    FTensors[TensorCnt].DType := Node.Storage.StorageDType;
    SetLength(FTensors[TensorCnt].Shape, Length(Node.Shape));
    NodeShapeHi := High(Node.Shape);
    for j := 0 to NodeShapeHi do
      FTensors[TensorCnt].Shape[j] := Node.Shape[j];
    // Resolve the storage to an ABSOLUTE byte range (FDataStarts[FCurShard]
    // = 0, so the inherited LoadTensorFlat reads it directly; views share a
    // storage via their element offsets).
    if (Node.StorageOffset < 0) or
       (Node.StorageOffset > Node.Storage.StorageNumel - NumElements) then
      raise ETorchBinError.CreateFmt(
        'torch.bin: tensor "%s" (offset %d + %d elements) overruns its ' +
        'storage (%d elements): %s',
        [Root.Keys[i].StrVal, Node.StorageOffset, NumElements,
         Node.Storage.StorageNumel, ShardPath]);
    ByteBegin := StorageDataOffset(Node.Storage, Root.Keys[i].StrVal) +
      Node.StorageOffset * Node.Storage.StorageElemSize;
    FTensors[TensorCnt].DataBegin := ByteBegin;
    FTensors[TensorCnt].DataEnd :=
      ByteBegin + NumElements * Node.Storage.StorageElemSize;
    Inc(TensorCnt);
  end;
  SetLength(FTensors, TensorCnt);
end;

end.
