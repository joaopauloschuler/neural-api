(*
neuralopencl
Copyright (C) 2017 Joao Paulo Schwarz Schuler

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

unit neuralopencl;
// Coded and adapted by Joao Paulo Schwarz Schuler
// https://sourceforge.net/p/cai/

// This code was initially inspired on explamples found at:
// fpc\3.0.2\source\packages\opencl\examples

// This code was also inspired on:
// https://sourceforge.net/p/cai/svncode/HEAD/tree/trunk/lazarus/opencl/trillion-test/uopencl_trillion_test.pas

// Delphi developers require these OpenCL headers:
// https://github.com/CWBudde/PasOpenCL

{$IFDEF FPC} {$mode objfpc}{$H+} {$ENDIF}

interface

uses
  Classes, SysUtils, cl, {$IFDEF FPC}ctypes{$ELSE}Winapi.Windows,AnsiStrings,CL_Platform{$ENDIF}, neuralvolume;

type
  {$IFDEF FPC}
  TNeuralStrBuffer = array[0..999] of Char;
  TNeuralPChar     = PChar;
  {$ELSE}
  TNeuralStrBuffer = array[0..999] of AnsiChar;
  TNeuralPChar     = PAnsiChar;
  csize_t          = NativeUInt;
  cl_bool          = TCL_bool;
  cl_int           = TCL_int;
  cl_uint          = TCL_uint;
  cl_platform_id   = PCL_platform_id;
  cl_device_id     = PCL_device_id;
  cl_context       = PCL_context;
  cl_command_queue = PCL_command_queue;
  cl_program       = PCL_program;
  cl_map_flags     = TCL_map_flags;
  cl_mem_flags     = TCL_mem_flags;
  cl_mem           = PCL_mem ;
  cl_kernel        = PCL_kernel;
  // The code below also uses these OpenCL C names, which the Delphi CL
  // unit headers spell with the TCL_/PCL_ prefixes (FPC's cl.pp defines
  // the C names itself, so the aliases are only needed for Delphi).
  Pcsize_t         = CL.PSize_t;
  cl_ulong         = TCL_ulong;
  cl_event         = CL.PCL_event;
  cl_command_queue_properties = CL.TCL_command_queue_properties;
  {$ENDIF}

const
  csCLMemSize = SizeOf(cl_mem);
  /// Bytes per OpenCL half. There is no Pascal type for it: the FP16 B
  /// operand is only ever written and read by device kernels.
  csHalfSize = 2;
  /// Tile geometry of the FP32 cai_dot_product_tiled / cai_conv_implicit_tiled
  /// (the CAI_TILED_* defines in neural.cl; the launch geometry derives from
  /// them, so the two copies must agree): lanes per work-group, rows per lane
  /// and columns per tile.
  csTiledGemmLanes = 64;
  csTiledGemmRowsPerLane = 2;
  csTiledGemmCols = 16;
  /// The code kernels _int8_tiled / _int8_tiled_h / _int4_tiled (CAI_CODES_*):
  /// a lane owns 4 consecutive rows; the work-group size is required exactly.
  csTiledGemmCodesLanes = 128;
  csTiledGemmCodesRowsPerLane = 4;
  csTiledGemmCodesRowsPerTile = csTiledGemmCodesLanes * csTiledGemmCodesRowsPerLane;
  /// Reduction elements per K-step of every tiled kernel (CAI_TILED_KSTEP).
  csTiledGemmKStep = 32;
  /// The _block entry points (CAI_BLOCK_*): 256 lanes of 8x8 outputs own a
  /// 128-row x 128-column tile.
  csTiledGemmBlockLanes = 256;
  csTiledGemmBlockRows = 128;
  csTiledGemmBlockCols = 128;
  /// Work-groups per compute unit the block grid must launch to be picked by
  /// tgcAuto (AutoTiledGemmCodesGrid); otherwise tgcAuto picks large.
  csTiledGemmCodesMinGroupsPerUnit = 2;
  /// Split-K of the large grid: target work-groups per compute unit, least
  /// K-steps per split, most splits (AutoTiledGemmSplitCount states the rule).
  csTiledGemmSplitKGroupsPerUnit = 4;
  csTiledGemmSplitKMinSteps = 4;
  csTiledGemmSplitKMaxSplits = 32;
  /// TiledGemmSplitK value for the auto rule; 0 turns split-K off.
  csTiledGemmSplitKAuto = -1;
  /// Columns (FNumBs) from which Compute and ComputeResidentCodes take the
  /// tiled GEMM: one full column tile. Below it the tile would multiply
  /// zero-padded columns, while the existing kernels re-read each weight row
  /// only a handful of times.
  csTiledGemmMinColumns = csTiledGemmCols;
  /// Rows (FNumAs) from which the FP32 Compute takes the tiled GEMM: below one
  /// lane per row a work-group leaves most of its 128-row tile idle.
  csTiledGemmFP32MinRows = csTiledGemmLanes;

type
  /// Grid of the tiled code kernels: tgcAuto picks per shape
  /// (csTiledGemmCodesMinGroupsPerUnit); the others force one, for A/B timing.
  TTiledGemmCodesGrid = (tgcAuto, tgcLarge, tgcBlock);
  TPlatformNames = array of string;
  TPlatforms = array of cl_platform_id;
  TDeviceNames = array of string;
  TDevices = array of cl_device_id;

  // Host<->OpenCL transfers issued through TEasyOpenCL's Write/Read routines.
  TOpenCLTransferCounts = record
    UploadCount, UploadBytes, DownloadCount, DownloadBytes: Int64;
  end;

  // Event timing of one kernel name: launches, END - START and START - QUEUED.
  TOpenCLKernelProfile = record
    KernelName: string;
    LaunchCount, ExecutionNs, WaitNs: Int64;
  end;
  TOpenCLKernelProfileArray = array of TOpenCLKernelProfile;

  { TEasyOpenCL }
  TEasyOpenCL = class(TMObject)
  private
    FPlatformNames: TPlatformNames;
    FPlatformIds: TPlatforms;
    FDeviceNames: TDeviceNames;
    FDevices: TDevices;
    FCurrentPlatform: cl_platform_id;
    FCurrentDevice: cl_device_id;
    // Cached CL_DEVICE_MAX_COMPUTE_UNITS of FCurrentDevice, 0 while not
    // yet queried. The int8 launch sizer asks for it per GEMM per token.
    FMaxComputeUnits: integer;
    // Cached CL_DEVICE_MAX_WORK_GROUP_SIZE of FCurrentDevice, 0 while not
    // yet queried.
    FMaxWorkGroupSize: integer;
    // Cached CL_DEVICE_LOCAL_MEM_SIZE of FCurrentDevice in bytes, 0 while not
    // yet queried.
    FLocalMemSize: integer;
    FOpenCLProgramSource: TStringList;

    FContext: cl_context;        // OpenCL compute context
    FCommands: cl_command_queue; // OpenCL compute command queue
    FProg: cl_program;           // OpenCL compute program
    // When true the context/program above are BORROWED from another
    // TEasyOpenCL (the shared dot-product kernel) and must NOT be released by
    // this instance. Set by TNeuralKernel.CreateFromProgram so a helper kernel
    // can bind the already-compiled neural.cl program instead of recompiling it
    // per layer. (Coded by Claude (AI).)
    FBorrowedContext: boolean;
    // Same for the command queue, which is borrowed independently: a helper
    // kernel either shares the owner's queue or creates its own.
    FBorrowedQueue: boolean;
    // The instance that created FCommands (Self unless borrowed). Its counters
    // hold the non-blocking uploads enqueued on that queue and those known done.
    FQueueOwner: TEasyOpenCL;
    FUploadsEnqueued, FUploadsCompleted: LongInt;
    // QueueScratchBuffer's buffer, held by the queue owner; the generation
    // changes on every reallocation.
    FQueueScratch: cl_mem;
    FQueueScratchBytes: csize_t;
    FQueueScratchGeneration: integer;
    // Queue owner only, allocated with a queue created under
    // OpenCLEventProfiling: the launches not yet read, with their kernels.
    FProfiledEvents: array of cl_event;
    FProfiledKernels: array of cl_kernel;
    FProfiledEventCount: integer;
    {$IFDEF FPC}
    FCompilerOptions: string[255];
    {$ELSE}
    FCompilerOptions: ShortString;
    {$ENDIF}

    procedure PrintError(const S: string);
    procedure LoadPlatforms();
    procedure FreeContext();
    procedure CompileProgram(); overload;
    function UploadsEnqueuedNow(): LongInt;
    // The in-order queue finished every command enqueued before UploadCount
    // was read, so those uploads no longer read host memory.
    procedure MarkUploadsCompleted(UploadCount: LongInt);
    // OpenCLLocalSizeCap lowered to pKernel's CL_KERNEL_WORK_GROUP_SIZE. Not
    // checked: per-dimension CL_DEVICE_MAX_WORK_ITEM_SIZES (64+ in z on GPUs).
    function LocalSizeCapFor(pKernel: cl_kernel): csize_t;
    // clEnqueueNDRangeKernel on FCommands; the queue owner keeps the event
    // when its queue was created under OpenCLEventProfiling.
    function EnqueueKernel(pKernel: cl_kernel; WorkDim: cl_uint;
      GlobalSizes, LocalSizes: Pcsize_t): cl_int;
    procedure StoreProfiledLaunch(pKernel: cl_kernel; pEvent: cl_event);
    // Waits for the stored events, adds them to the kernel table and releases
    // them. Caller holds vOpenCLKernelProfileLock.
    procedure HarvestProfiledEvents();
    // Reads the stored events and frees the ring; no-op without one.
    procedure ReleaseProfiledEventRing();

  public
    constructor Create(); override;
    destructor Destroy(); override;

    procedure printDevicesInfo();
    function GetPlatformCount(): integer;
    function GetDeviceCount(): integer;
    procedure GetDevicesFromPlatform(PlatformId: cl_platform_id;
      out pDeviceNames: TDeviceNames; out pDevices: TDevices);

    procedure SetCurrentPlatform(pPlatformId: cl_platform_id);
    procedure SetCurrentDevice(pDeviceId: cl_device_id);
    // Makes platform PlatformIdx and its device DeviceIdx current (an index out
    // of range becomes 0); false, with Problem saying why, when none exists.
    function SelectPlatformAndDevice(var PlatformIdx, DeviceIdx: integer;
      out Problem: string): boolean;

    procedure CompileProgramFromFile(filename:string); overload;
    procedure CompileProgram(programsource: TStrings); overload;
    procedure CompileProgram(programsource: string);   overload;

    function CreateContext(): cl_context;
    function CreateCommandQueue(): cl_command_queue;
    function CreateBuffer(flags: cl_mem_flags; size: csize_t; ptr: Pointer = nil): cl_mem; overload;
    // CreateBuffer for an allocation the caller falls back from (nil): printed
    // the same, not counted in OpenCLFailureCount.
    function TryCreateBuffer(flags: cl_mem_flags; size: csize_t; ptr: Pointer = nil): cl_mem;
    function MapBuffer(buffer: cl_mem; cb: csize_t; map_flags: cl_map_flags; blocking: cl_bool = CL_TRUE): Pointer; overload;
    function MapHostInputBuffer(buffer: cl_mem; cb: csize_t): Pointer; overload;
    function UnmapMemObject(buffer: cl_mem; mapped_ptr: Pointer): cl_int;
    function RefreshHostInputBufferCache(buffer: cl_mem; cb: csize_t): cl_int;
    function WriteBuffer(buffer: cl_mem; cb: csize_t; ptr: Pointer; blocking: cl_bool = CL_FALSE): integer; overload;
    function ReadBuffer(buffer: cl_mem; cb: csize_t; ptr: Pointer; blocking: cl_bool = CL_TRUE): integer; overload;
    // Partial transfer: moves cb bytes into/out of the buffer starting at
    // offsetBytes, so a caller can refresh one live slice of a large
    // persistent buffer without moving the whole allocation.
    function WriteBufferAt(buffer: cl_mem; offsetBytes, cb: csize_t; ptr: Pointer; blocking: cl_bool = CL_FALSE): integer;
    function ReadBufferAt(buffer: cl_mem; offsetBytes, cb: csize_t; ptr: Pointer; blocking: cl_bool = CL_TRUE): integer;
    // True when a non-blocking upload enqueued on this queue (by any instance
    // sharing it) may still read its host memory.
    function HasPendingUploads(): boolean;
    // True for a helper that borrowed the program but runs its own command
    // queue (CreateFromProgram with pSharedQueue = False).
    function HasPrivateQueue(): boolean;
    // The one grow-only scratch buffer of this command queue, at least pBytes
    // (nil on failure), for a writer and reader enqueued back to back on it.
    function QueueScratchBuffer(pBytes: csize_t; out pGeneration: integer): cl_mem;
    // Bytes of this command queue's scratch buffer (0 before the first use).
    function QueueScratchBytes(): csize_t;
    // Enqueues a cb-byte copy from src at srcOffsetBytes to dst at dstOffsetBytes,
    // both in OpenCL memory, on this queue; ordered after earlier work, returns at once.
    function CopyBuffer(src, dst: cl_mem; cb: csize_t; dstOffsetBytes: csize_t = 0;
      srcOffsetBytes: csize_t = 0): integer;

    function CreateInputBuffer(size: csize_t): cl_mem; overload; {$IFDEF Release} inline; {$ENDIF}
    function CreateHostInputBuffer(size: csize_t; ptr: Pointer): cl_mem; overload; {$IFDEF Release} inline; {$ENDIF}
    function CreateOutputBuffer(size: csize_t): cl_mem; overload; {$IFDEF Release} inline; {$ENDIF}
    function CreateBuffer(size: csize_t): cl_mem;  overload; {$IFDEF Release} inline; {$ENDIF}

    function CreateKernel(kernelname: string): cl_kernel;
    // CL_DEVICE_MAX_COMPUTE_UNITS of the current device, 1 when the query
    // fails. Cached after the first call. Sizes launches that must fill the
    // device to run at speed.
    function DeviceMaxComputeUnits(): integer;
    // CL_DEVICE_MAX_WORK_GROUP_SIZE of the current device, 1 when the query
    // fails. Cached after the first call.
    function DeviceMaxWorkGroupSize(): integer;
    // CL_DEVICE_LOCAL_MEM_SIZE of the current device in bytes, capped at
    // MaxInt; 16 KB when the query fails. Cached after the first call.
    function DeviceLocalMemSize(): integer;
    // CL_KERNEL_WORK_GROUP_SIZE of pKernel on the current device (register
    // use can cap it below the device limit), 0 when the query fails.
    function KernelMaxWorkGroupSize(pKernel: cl_kernel): integer;
    // CL_KERNEL_LOCAL_MEM_SIZE of pKernel on the current device: the local
    // memory the kernel declares itself, in bytes; 0 when the query fails.
    function KernelLocalMemSize(pKernel: cl_kernel): integer;
    // CL_KERNEL_PRIVATE_MEM_SIZE of pKernel on the current device in bytes
    // (spilled registers and private arrays); -1 when the query fails.
    function KernelPrivateMemSize(pKernel: cl_kernel): int64;
    // Writes the built program's binary for the current device (PTX text on
    // NVIDIA) to FileName; false when there is none or the write fails.
    function SaveProgramBinary(const FileName: string): boolean;
    // The whole build log of the program for the current device.
    function BuildLog(): string;
    function RunKernel(pkernel:cl_kernel; ThreadCount: integer): integer;
    function RunKernel2D(pkernel:cl_kernel; d1size, d2size: csize_t): integer; overload;
    function RunKernel2D(pkernel:cl_kernel; d1size, d2size, d1groupsize, d2groupsize: csize_t): integer; overload;
    function RunKernel3D(pkernel:cl_kernel; d1size, d2size, d3size: csize_t): integer; overload;
    function RunKernel3D(pkernel:cl_kernel; d1size, d2size, d3size, d1groupsize, d2groupsize, d3groupsize: csize_t): integer; overload;
    /// Narrows ElementCount floats of pSrcFP32 to half in pDstHalf on this
    /// queue, no wait; pCastKernel is CreateKernel('cai_f32_to_half').
    function RunF32ToHalf(pCastKernel: cl_kernel; pSrcFP32, pDstHalf: cl_mem;
      ElementCount: longint): integer;
    function Finish():integer;

    property PlatformNames: TPlatformNames read FPlatformNames;
    property PlatformIds: TPlatforms read FPlatformIds;
    property DeviceNames: TDeviceNames read FDeviceNames;
    property Devices: TDevices read FDevices;

    property CurrentPlatform: cl_platform_id read FCurrentPlatform;
    property CurrentDevice: cl_device_id read FCurrentDevice;

    property Context: cl_context read FContext;
    property Commands: cl_command_queue read FCommands;
    property Prog: cl_program read FProg;
    property CompilerOptions: ShortString read FCompilerOptions write FCompilerOptions;
  end;

  /// EasyOpenCL with TVolume support
  TEasyOpenCLV = class (TEasyOpenCL)
    public
      function CreateBuffer(flags: cl_mem_flags; V: TNNetVolume): cl_mem; overload; {$IFDEF Release} inline; {$ENDIF}
      function CreateInputBuffer(V: TNNetVolume): cl_mem; overload; {$IFDEF Release} inline; {$ENDIF}
      function CreateHostInputBuffer(V: TNNetVolume): cl_mem; overload; {$IFDEF Release} inline; {$ENDIF}
      function CreateOutputBuffer(V: TNNetVolume): cl_mem; overload; {$IFDEF Release} inline; {$ENDIF}
      function CreateBuffer(V: TNNetVolume): cl_mem;  overload; {$IFDEF Release} inline; {$ENDIF}

      function WriteBuffer(buffer: cl_mem; V: TNNetVolume; blocking: cl_bool = CL_FALSE): integer; overload; {$IFDEF Release} inline; {$ENDIF}
      function ReadBuffer(buffer: cl_mem; V: TNNetVolume; blocking: cl_bool = CL_TRUE): integer; overload; {$IFDEF Release} inline; {$ENDIF}

      function CreateAndWriteBuffer(V: TNNetVolume; var buffer: cl_mem): integer; overload; {$IFDEF Release} inline; {$ENDIF}
      function CreateAndWriteBuffer(V: TNNetVolume): cl_mem; overload; {$IFDEF Release} inline; {$ENDIF}
      function CreateWriteSetArgument(V: TNNetVolume; kernel:cl_kernel; arg_index: cl_uint): cl_mem; {$IFDEF Release} inline; {$ENDIF}
      function CreateOutputSetArgument(V: TNNetVolume; kernel:cl_kernel; arg_index: cl_uint): cl_mem; {$IFDEF Release} inline; {$ENDIF}

      // Grow-only persistent device buffer, the convolution buffer-reuse model
      // applied to the auxiliary helper kernels: pass the SAME (buf, capBytes)
      // pair every forward and the buffer is (re)allocated only when the needed
      // size exceeds the current capacity, otherwise reused in place. This
      // replaces the per-forward CreateBuffer/clReleaseMemObject churn that made
      // deep transformer models allocate dozens of tiny device buffers per pass.
      // The owning helper must release the buffer once in its destructor and
      // zero-init (buf=nil, capBytes=0). (Coded by Claude (AI).)
      function EnsureBuffer(var buf: cl_mem; var capBytes: csize_t;
        flags: cl_mem_flags; neededBytes: csize_t): cl_mem;
      // Ensure a persistent buffer big enough for V, then upload V into it.
      // DoWrite=false skips the upload (reuse the resident contents) - safe when
      // V is unchanged since the last write: a reallocation (first call or any
      // growth) uploads regardless, because the fresh handle holds nothing.
      // pBlocking=true: V may change at once. Otherwise only after the queue
      // drains, which every TNNet forward does before it returns.
      function EnsureWriteBuffer(var buf: cl_mem; var capBytes: csize_t;
        V: TNNetVolume; DoWrite: boolean = true;
        pBlocking: boolean = false): cl_mem;
      // Ensure a persistent output buffer big enough for V (no upload).
      function EnsureOutputBuffer(var buf: cl_mem; var capBytes: csize_t;
        V: TNNetVolume): cl_mem;
  end;

  TNeuralKernel = class(TEasyOpenCLV)
    private
      /// OpenCL Kernel
      FKernel: cl_kernel;
      function PrepareKernel(kernelname: string = 'cai_dot_product'): integer;
      procedure UnprepareKernel();
    public
      constructor Create(pCurrentPlatform: cl_platform_id; pCurrentDevice: cl_device_id; kernelname: string = 'cai_dot_product'; pHideMessages: boolean = false);
      // Binds a kernel entry point against the ALREADY-COMPILED program of a
      // shared kernel (e.g. the net-wide dot-product kernel) instead of
      // recompiling neural.cl. The context and program are borrowed from
      // SharedKernel, and so is its command queue unless pSharedQueue is False;
      // borrowed handles are not released by this instance. Only the kernel
      // handle and the per-instance buffers are owned here. This is the
      // shared-program form of the auxiliary helper kernels (RoPE, softmax,
      // norms, gathers, ...). (Coded by Claude (AI).)
      constructor CreateFromProgram(SharedKernel: TEasyOpenCL;
        kernelname: string; pHideMessages: boolean = true;
        pSharedQueue: boolean = true);
      destructor Destroy(); override;

      property Kernel: cl_kernel read FKernel;
  end;

  // Do not use this class. It's under development
  TNNetVolumeCL = class(TNNetVolume)
    private
      // OpenCL Kernel
      FKernel: TNeuralKernel;
      // OpenCL Buffer
      FBufferCL: cl_mem;
    public
      procedure ReSize(pSizeX, pSizeY, pDepth: integer); override;
      procedure WriteToDevice(blocking: cl_bool = CL_FALSE);
      procedure ReadFromDevice(blocking: cl_bool = CL_TRUE);
      destructor Destroy(); override;

      property Kernel: TNeuralKernel read FKernel write FKernel;
  end;

  { TDotProductSharedKernel }
  TDotProductSharedKernel = class(TMObject)
    private
      /// Kernel Input Buffer A
      FInputBufferAs: cl_mem;
      /// Kernel Input Buffer B
      FInputBufferBs: cl_mem;
      /// Kernel Result Buffer
      FResultBuffer: cl_mem;
      /// Kernel parameters: number of vector As and Bs
      FNumAs, FNumBs: longint;
      /// Kernel parameters: size of vector As and vector Bs
      FSize: longint;
      /// Kernel parameter: activation function flag (1 means relu).
      FActFun: longint;
      /// Kernel parameter: number of OpenCL threads.
      FThreadCount: longint;
      /// OpenCL Group Sizes;
      FGroupSizeA, FGroupSizeB: longint;
      /// Average Previous Computing Time
      FPreviousComputeTime: TDateTime;
      /// Indicates if buffers should be stored on host.
      FHostInput: boolean;
      /// Byte capacities of the three device buffers above. Used by
      /// ReallocateBuffersIfRequired for grow-only reuse; kept in sync with the
      /// actual allocations (reset to 0 whenever a buffer is released).
      FCapAs, FCapBs, FCapResult: csize_t;
      /// Optional resident fused-bias buffer (arg 9 of cai_dot_product), one
      /// float per A row. Only allocated when a Compute call passes a bias
      /// volume; grow-only like the operands, uploaded only when NewVBias (or
      /// on first/grown allocation). nil (and UseBias=0) for every bias-less
      /// caller. Coded by Claude (AI).
      FBiasBuffer: cl_mem;
      FCapBias: csize_t;
      /// Resident copy of a host convolution input that cai_im2col
      /// (BuildInputColsOnDevice) or the implicit GEMM (ComputeImplicitConv)
      /// gathers from. Grow-only, re-uploaded each forward; nil until the first
      /// inference-only spatial conv forward with a host source. Coded by Claude (AI).
      FGatherSrcBuffer: cl_mem;
      FCapGatherSrc: csize_t;
      /// INT8 WEIGHT MODE (cai_dot_product_int8). The A operand is per-row
      /// symmetric int8 codes + per-row FP32 scales, both RESIDENT and
      /// IMMUTABLE (quantized layers are inference-only, so unlike the FP32
      /// weights they are uploaded exactly once, at PrepareForComputeInt8
      /// time, and never re-uploaded). FInt8Kernel is the net-wide
      /// cai_dot_product_int8 handle, INJECTED at Create time by the owning
      /// layer (which borrows it from TNNet) and NOT owned here - the net
      /// frees it. nil on every FP32-only instance. Buffers and enqueues ride
      /// the shared in-order queue via FDotProductKernel. Coded by Claude (AI).
      FInt8Kernel: TNeuralKernel;
      FDotProductKernel: TNeuralKernel;
      FCodesBuffer: cl_mem;
      FScalesBuffer: cl_mem;
      FCapCodes, FCapScales: csize_t;
      FInt8Ready: boolean;
      /// SPLIT-K INT8 MODE. cai_dot_product_int8 gives one work-item per
      /// (output row, sample), so a decode GEMV (FNumBs=1) launches only
      /// FNumAs work-items - far too few to fill a GPU. These two entry points
      /// are bound against FInt8Kernel's already-compiled program (so they ride
      /// the same queue) and split the reduction across a third grid axis:
      /// pass 1 writes raw slab sums into FPartialBuffer, pass 2 reduces them
      /// and applies scale/bias/activation. Owned here (raw cl_kernel handles),
      /// created lazily on the first split launch. Coded by Claude (AI).
      FSplitKKernel: cl_kernel;
      FSplitKReduceKernel: cl_kernel;
      FPartialBuffer: cl_mem;
      FCapPartial: csize_t;
      /// Q4_0 WEIGHT MODE (cai_dot_product_int4_splitk). FCodesBuffer holds the
      /// interleaved packed nibbles (half the int8 bytes), FBlockScalesBuffer
      /// one float per (row, block of 32), and FScalesBuffer a row of 1.0 so
      /// the int8 reduce pass needs no twin. Armed by PrepareForComputeInt4,
      /// which is mutually exclusive with PrepareForComputeInt8; the two-pass
      /// path is the only int4 path, so KSplits may be 1. Coded by Claude (AI).
      FInt4Ready: boolean;
      FBlockScalesBuffer: cl_mem;
      FCapBlockScales: csize_t;
      FSplitKInt4Kernel: cl_kernel;
      /// FBlockScalesBuffer holds one half per block instead of one float
      /// (pHalfScales of PrepareForComputeInt4 and every scale exact in
      /// half; a borrower takes the owner's), so the int4 kernels are the _hs
      /// twins (_h_hs with a half B). Coded by Claude (AI).
      FHalfBlockScales: boolean;
      /// FP16 ACTIVATION MODE (the _h twins of the FP32, int8 and int4 kernels).
      /// The A operand is unchanged - FP32 weights or weight codes; only B, the
      /// column matrix every one of the FNumAs output rows re-reads, narrows to
      /// half and lives in FInputBufferBsFP16 instead of FInputBufferBs. half is
      /// a STORAGE format here: the kernels read it with vload_half and
      /// accumulate in float, so the result buffer, the scales and the bias stay
      /// FP32 and the round trip to the CPU is Single-precision in both modes.
      /// The split-K partials stay FP32 too: a raw slab sum can exceed 65504.
      /// FFP16Kernel is net-owned and INJECTED at Create time like FInt8Kernel;
      /// the cl_kernel handles below are bound against its program and released
      /// here. FFP16Activations is the resolved verdict -
      /// PrepareFP16BOperandBuffer only sets it when the caller asked AND the
      /// kernel bound, so a device that rejected it keeps the FP32 B operand.
      /// Coded by Claude (AI).
      FFP16Kernel: TNeuralKernel;
      FFP16Activations: boolean;
      FInputBufferBsFP16: cl_mem;
      FCapBsFP16: csize_t;
      /// Int8 pass 1 that reads a half B; pass 2 is FSplitKReduceKernel in every
      /// mode. Coded by Claude (AI).
      FSplitKFP16Kernel: cl_kernel;
      FCastFP16Kernel: cl_kernel;
      FCastFP16LaunchCount: integer;
      /// Last (shape, buffer, kernel) tuple bound into the split-K entry points
      /// by BindSplitKInvariantArgs. The split-K handles are per-instance, so
      /// eleven of the sixteen arguments survive from launch to launch and are
      /// re-set only when one of these changes. FSplitKArgsBound is cleared
      /// whenever a buffer this tuple names is released. Coded by Claude (AI).
      FSplitKArgsBound: boolean;
      FBoundSplitKKernel, FBoundSplitKReduceKernel: cl_kernel;
      FBoundSplits, FBoundNumAs, FBoundNumBs, FBoundSize: longint;
      FBoundPartialBuffer, FBoundCodesBuffer: cl_mem;
      FBoundResultBuffer, FBoundScalesBuffer, FBoundBlockScalesBuffer: cl_mem;
      /// Last result buffer, residual flag and residual buffer bound into
      /// FSplitKReduceKernel (arguments 5, 9, 10); valid while FSplitKArgsBound.
      FBoundReduceTarget, FBoundReduceResidual: cl_mem;
      FBoundReduceUseResidual: longint;
      /// True when the last ComputeInt4Residual launch wrote the sum. Coded by Claude (AI).
      FLastResidualFused: boolean;
      /// Private clones of the single-launch entry points, created lazily on
      /// first use (the split-K recipe). The injected FDotProductKernel /
      /// FInt8Kernel / FFP16Kernel handles are net-wide in the default
      /// shared-kernel mode, so their cl_kernel argument state is rewritten by
      /// every other layer between this instance's launches - argument caching
      /// is only sound on a handle this instance owns. Launches still ride
      /// FDotProductKernel's in-order queue. Coded by Claude (AI).
      FMainKernel: cl_kernel;
      FSinglePassKernel: cl_kernel;
      /// Last tuple bound into FMainKernel by Compute: shape (args 0-3), the A
      /// operand (5), the result (7) and the bias pair (8/9) survive from
      /// launch to launch; only the activation (4) and the B operand (6) are
      /// set per call. Cleared with the handle by UnprepareForCompute; a buffer
      /// swapped by ReallocateBuffersIfRequired or a bias (re)allocation misses
      /// the value compare and rebinds. Coded by Claude (AI).
      FMainArgsBound: boolean;
      FBoundMainThreadCount, FBoundMainNumAs, FBoundMainNumBs: longint;
      FBoundMainSize, FBoundMainUseBias: longint;
      FBoundMainAsBuffer, FBoundMainResultBuffer, FBoundMainBiasBuffer: cl_mem;
      /// Single-pass twin for ComputeResidentCodes: shape (args 0-3), codes
      /// (5), result (7) and scales (10) survive between launches until
      /// UnprepareForCompute or BorrowCodesKeepingBuffers (a new codes/scales
      /// handle) clears this; the activation (4), B operand (6) and bias pair
      /// (8/9) are set per call. Coded by Claude (AI).
      FSinglePassArgsBound: boolean;
      FBoundSPThreadCount, FBoundSPNumAs, FBoundSPNumBs, FBoundSPSize: longint;
      FBoundSPCodesBuffer, FBoundSPResultBuffer, FBoundSPScalesBuffer: cl_mem;
      /// TILED GEMM (cai_dot_product_tiled for FP32 weights, _int8_tiled /
      /// _int8_tiled_h / _int4_tiled(_h) for resident codes) for a window of
      /// FNumBs >= TiledGemmMinColumns columns: one work-group per tile of
      /// rows x columns reads each weight once per column tile. The handle is
      /// owned here and bound lazily by PrepareTiled. In a code mode
      /// PrepareTiled also sets the arguments that are not per call: shape and
      /// result are fixed from PrepareForComputeInt8/Int4 to
      /// UnprepareForCompute (which releases the handle); codes and scales are
      /// re-set by BorrowCodesKeepingBuffers when it swaps their handles
      /// (BindTiledCodesArgs). In FP32 mode ReallocateBuffersIfRequired can
      /// change the shape between calls, so Compute sets every argument per
      /// launch. FTiledRejected remembers a device that refused the kernel or
      /// its work-group size, so the fallback is decided once.
      /// FTiledLaunchCount is the test hook that proves the tiled path ran.
      /// In a code mode FTiledKernel is the large grid (required) and
      /// FTiledBlockKernel (_block) is nil when the device rejects it.
      /// Coded by Claude (AI).
      FTiledKernel, FTiledBlockKernel: cl_kernel;
      FTiledRejected: boolean;
      FTiledLaunchCount, FLastTiledLanes, FLastTiledSplits: integer;
      /// Split-K pair (PrepareTiledSplitK): FP32 partials in the queue's
      /// scratch buffer, of generation FTiledScratchGeneration, then the merge.
      FTiledSplitKKernel, FTiledMergeKernel: cl_kernel;
      FTiledScratchGeneration: integer;
      FTiledSplitKRejected: boolean;
      /// IMPLICIT-GEMM CONVOLUTION (cai_conv_implicit_tiled, cai_conv_implicit):
      /// owned handles bound by PrepareImplicitConv; FImplicitConvReady once the
      /// untiled one bound. FImplicitConvLaunchCount is the test hook.
      /// Coded by Claude (AI).
      FImplicitConvKernel, FImplicitConvTiledKernel: cl_kernel;
      FImplicitConvReady: boolean;
      FImplicitConvLaunchCount: integer;
      /// TRANSPOSED CONVOLUTION (cai_conv_transpose): owned handle bound by
      /// PrepareTransposedConv.
      FTransposedConvKernel: cl_kernel;
      /// NEAREST-2X UPSAMPLE FOLD (PrepareUpsampleFold): the four 2x2 phase
      /// slabs cai_conv_upsample_fold_weights derives from FInputBufferAs; stale
      /// until derived after the A operand last changed.
      FUpsampleFoldBuffer: cl_mem;
      FUpsampleFoldWeightsKernel: cl_kernel;
      FUpsampleFoldStale: boolean;
      FUpsampleFoldLaunchCount: integer;
      /// MODULATED CONVOLUTION (PrepareModulatedConv): FModulatedAsBuffer is the
      /// slab cai_conv_modulate_weights derives per forward from FInputBufferAs;
      /// FModSquareSumsBuffer is stale until rebuilt after the A operand changed.
      FModulatedAsBuffer, FModSquareSumsBuffer, FModRowScalesBuffer,
        FModStyleBuffer: cl_mem;
      FModSquareSumsKernel, FModRowScalesKernel, FModulateWeightsKernel: cl_kernel;
      FModSquareSumsStale: boolean;
      FModInDepth: longint;
      FModulatedConvLaunchCount, FModSquareSumsLaunchCount: integer;
      /// True while FCodesBuffer / FScalesBuffer / FBlockScalesBuffer are
      /// retained references to another instance's resident weights
      /// (PrepareForComputeBorrowingCodes, or BorrowCodesKeepingBuffers, which
      /// swaps them for another owner's); the release in UnprepareForCompute
      /// is the same clReleaseMemObject either way. Coded by Claude (AI).
      FCodesBorrowed: boolean;
      /// FP32 twin of FCodesBorrowed: FInputBufferAs (the A operand) and
      /// FBiasBuffer are retained references to another instance's
      /// (PrepareForComputeBorrowingWeights). Coded by Claude (AI).
      FWeightsBorrowed, FBiasBorrowed: boolean;
      /// Retains Owner's codes/scales/block-scales as this instance's and sets
      /// FCodesBorrowed; the caller releases any handles it replaces.
      procedure RetainCodesOf(Owner: TDotProductSharedKernel);
      procedure PrintError(const S: string);
      /// Sets the tiled kernels' codes, scales and int4 block scales arguments
      /// from the current handles (split-K twin and merge included).
      function BindTiledCodesArgs(): integer;
      /// Shape (0-2), result (6) and BindTiledCodesArgs on one code kernel.
      function BindTiledFixedArgs(pKernel: cl_kernel): integer;
      /// Releases FTiledKernel, FTiledBlockKernel and the split-K pair.
      procedure ReleaseTiledKernels();
      /// Releases the modulated-convolution kernels and buffers.
      procedure ReleaseModulatedConv();

      /// How many slabs to cut the reduction axis into for the current shape:
      /// 1 means the launch already fills the device, so ComputeInt8 keeps the
      /// single-pass kernel. Coded by Claude (AI).
      function Int8SplitCount(): integer;
      /// Binds the two split-K entry points and sizes FPartialBuffer for
      /// pSplits. False when the device rejected either kernel, which sends
      /// ComputeInt8 back to the single-pass path. Coded by Claude (AI).
      function PrepareSplitK(pSplits: integer): boolean;
      /// Sets the split-K arguments that do not change between launches of the
      /// same shape, skipping the eleven clSetKernelArg calls when the cached
      /// tuple still matches. Coded by Claude (AI).
      function BindSplitKInvariantArgs(pKernel, pReduceKernel: cl_kernel;
        pSplits: longint): integer;
      /// Sets the FMainKernel arguments that survive between launches,
      /// skipping the eight clSetKernelArg calls when the cached tuple still
      /// matches. Coded by Claude (AI).
      function BindMainInvariantArgs(pUseBias: longint): integer;
      /// Single-pass sibling for FSinglePassKernel (args 0-3, 5, 7, 10).
      /// Coded by Claude (AI).
      function BindSinglePassInvariantArgs(): integer;
      /// Narrows ElementCount floats of pSrcFP32 into FInputBufferBsFP16 with
      /// cai_f32_to_half, on the shared in-order queue. Coded by Claude (AI).
      function CastBOperandToFP16(pSrcFP32: cl_mem; ElementCount: longint): integer;
      /// Resolves FFP16Activations (pFP16 and a bound FFP16Kernel) and creates
      /// the B buffer of that mode for FNumBs x FSize elements.
      procedure PrepareFP16BOperandBuffer(pFP16: boolean);
      /// The B operand Compute, ComputeInt8 and ComputeInt4 bind. In FP16 mode this
      /// narrows whatever the caller supplied into FInputBufferBsFP16 first;
      /// NewVBs = false means the caller's cai_im2col_h already wrote it.
      /// pExternalVBsIsHalf: pExternalVBs is already half and is bound as is.
      function PrepareBOperand(VBs: TNNetVolume; NewVBs: boolean;
        pExternalVBs: cl_mem; pExternalVBsIsHalf: boolean;
        var err: integer): cl_mem;
      /// Uploads VBias (one float per A row, else raises) into the resident
      /// grow-only bias buffer when needed; returns UseBias (0 for nil). Coded by Claude (AI).
      function PrepareBiasOperand(VBias: TNNetVolume; NewVBias: boolean;
        var err: integer): longint;
      /// True when the current shape and device take the tiled GEMM: at least
      /// TiledGemmMinColumns columns (and 4 rows in a code mode) and a
      /// work-group of the armed mode's required tiled kernel fits.
      function ShouldUseTiledGemm(): boolean;
      /// The grid the code kernels launch for the current shape (never
      /// tgcAuto): TiledGemmCodesGrid when that kernel exists, else the auto rule.
      function SelectCodesGrid(): TTiledGemmCodesGrid;
      /// Binds the tiled entry point for the armed weight mode (FP32 if none)
      /// and a code mode's fixed arguments; False when the device rejected it.
      function PrepareTiled(): boolean;
      /// Launches pKernel over the current shape with pLanes lanes per
      /// pRowsPerTile x pColsPerTile work-group and pSplits K-splits, on the shared queue.
      procedure RunTiledGemm(pKernel: cl_kernel;
        pLanes, pRowsPerTile, pColsPerTile: longint; pSplits: longint = 1);
      /// RunTiledGemm's grid over FNumAs rows and pNumBs columns, with
      /// pAxis2Groups work-groups along axis 2 (a 2-D launch when 1).
      procedure RunTiledGrid(pKernel: cl_kernel; pLanes, pRowsPerTile,
        pColsPerTile, pNumBs, pAxis2Groups: longint);
      /// Binds the 23 arguments of cai_conv_implicit(_tiled) and launches the
      /// tiled kernel when the shape allows; err accumulates failures.
      /// Uploads VAs when NewVAs and launches cai_conv_transpose over SrcBuffer,
      /// an InSizeX x InSizeY x InDepth source; reports its own failures.
      procedure LaunchTransposedConv(VAs: TNNetVolume; NewVAs: boolean;
        SrcBuffer: cl_mem; UseBias, InSizeX, InSizeY, InDepth, OutSizeX,
        FeatureSizeX, FeatureSizeY, Stride, PaddingX, PaddingY, Groups,
        pActFN: longint; err: integer);
      procedure LaunchImplicitConv(AsBuffer, SrcBuffer: cl_mem; NumBs,
        GemmSize, UseBias, OutSizeX, RowSpan, InSizeX, InSizeY, InDepth,
        Stride, PaddingX, PaddingY, DilationX, DilationY, PixelStride, OutFrames,
        FrameStep, UpsampleFold: longint; var err: integer);
      /// The large grid's split count (1 = none): TiledGemmSplitK fitted to
      /// FSize, or AutoTiledGemmSplitCount unless the queue is private.
      function SelectTiledSplitCount(): integer;
      /// Binds the split-K twin and the merge to the queue's scratch grown to
      /// pSplits partials; False when a kernel or the scratch failed.
      function PrepareTiledSplitK(pSplits: integer): boolean;
      /// The tiled code kernel name of the armed mode (no grid suffix) and the
      /// TNeuralKernel whose program builds it.
      function TiledCodesKernelName(out pCodesKernel: TNeuralKernel): string;
      /// pBaseName with the armed mode's suffix: _h for a half B, then _hs for
      /// half block scales; pCodesKernel is the TNeuralKernel that builds it.
      function CodesKernelName(const pBaseName: string;
        out pCodesKernel: TNeuralKernel): string;
      /// Creates pBaseName, an FP32-weight GEMM entry point, or its _h twin when
      /// B is half; nil when the device rejects it.
      function CreateFP32WeightsKernel(const pBaseName: string): cl_kernel;
      /// Binds the int4 split-K pass 1 of the armed B and block scale formats;
      /// false when the device rejects it.
      function PrepareInt4SplitKKernel(): boolean;
      /// FInputBufferBs, (re)allocated grow-only for FNumBs x FSize floats.
      function EnsureInputBufferBs(): cl_mem;
      /// The gather source: pExternalSrc when given (borrowed), otherwise
      /// FGatherSrcBuffer grown for SrcVol and uploaded when NewSrc or grown.
      function PrepareGatherSource(SrcVol: TNNetVolume; NewSrc: boolean;
        pExternalSrc: cl_mem; var err: integer): cl_mem;
      /// The shared body of ComputeInt8 and ComputeInt4: B operand, bias,
      /// tiled, split-K or single-pass launch against the resident codes.
      /// pResidual and pTarget (both or neither): the split-K pair adds
      /// pResidual and writes pTarget, and sets FLastResidualFused; every other
      /// launch ignores them. Coded by Claude (AI).
      procedure ComputeResidentCodes(VBs: TNNetVolume; pActFN: longint;
        NewVBs: boolean; VBias: TNNetVolume; NewVBias: boolean;
        pExternalVBs: cl_mem; pExternalVBsIsHalf: boolean;
        pResidual: cl_mem = nil; pTarget: cl_mem = nil);

    public
      constructor Create(DotProductKernel: TNeuralKernel;
        pInt8Kernel: TNeuralKernel = nil; pFP16Kernel: TNeuralKernel = nil);
      destructor Destroy(); override;

      procedure UnprepareForCompute();
      function PrepareForCompute(VAs, VBs: TNNetVolume; pSize: longint; GroupSizeA: integer=0; GroupSizeB: integer=0; pFP16: boolean = false): integer; overload;
      /// PrepareForCompute with the column count given instead of a B volume.
      /// pFP16 allocates the half B buffer; the first launch that needs an FP32 one allocates it.
      function PrepareForCompute(VAs: TNNetVolume; pNumBs, pSize: longint; GroupSizeA: integer=0; GroupSizeB: integer=0; pFP16: boolean = false): integer; overload;
      /// Grow-only sibling of PrepareForCompute: sets the same scalar shape state
      /// but only releases+recreates a device buffer when the needed byte size
      /// exceeds its current capacity, otherwise reuses it in place. Safe because
      /// Compute() re-uploads both operands every call, so stale buffer contents
      /// never leak. Use this from per-forward attention/gram ComputeOpenCL paths
      /// to avoid churning three clCreateBuffer/clReleaseMemObject pairs per GEMM.
      /// Coded by Claude (AI).
      procedure ReallocateBuffersIfRequired(VAs, VBs: TNNetVolume; pSize: longint; GroupSizeA: integer=0; GroupSizeB: integer=0);
      /// OpenCL im2col: gathers SrcVol (the conv input, zero-padded by PaddingX
      /// columns and PaddingY rows inside the gather) into FInputBufferBs, sized here on
      /// first use, with the shared cai_im2col kernel, so the host never builds
      /// nor uploads the column matrix. Call it after PrepareForCompute and
      /// BEFORE the matching Compute(..., NewVBs=false), on the same in-order
      /// command queue so the gather is ordered before the GEMM. Coded by Claude (AI).
      /// pExternalSrc BORROWS an already-resident gather source (a producing
      /// layer's output buffer) in place of FGatherSrcBuffer: nothing is
      /// uploaded and nothing is released here. SrcVol then only carries the
      /// shape. Coded by Claude (AI).
      procedure BuildInputColsOnDevice(Im2ColKernel: TNeuralKernel; SrcVol: TNNetVolume;
        OutSizeX, ColDepth, RowSpan, Stride, PaddingX, PaddingY, DilationX,
        DilationY: longint;
        NewSrc: boolean = true; pExternalSrc: cl_mem = nil);
      /// pExternalVBs BORROWS a B operand that is already on the device (a
      /// producing layer's output buffer): it is bound instead of
      /// FInputBufferBs, never uploaded and never released here. VBs then only
      /// carries the shape; nil means B already sits in FInputBufferBs.
      /// pExternalVBsIsHalf as in ComputeInt8. Coded by Claude (AI).
      procedure Compute(VAs, VBs: TNNetVolume; pActFN: longint; NewVAs:boolean = true; NewVBs:boolean = true; VBias: TNNetVolume = nil; NewVBias: boolean = true; pExternalVBs: cl_mem = nil; pExternalVBsIsHalf: boolean = false);
      /// Binds the implicit-GEMM convolution entry points after an FP32
      /// PrepareForCompute; False when the device rejected cai_conv_implicit.
      function PrepareImplicitConv(): boolean;
      /// Compute for an FP32 convolution with B gathered inside the GEMM from
      /// unpadded SrcVol (or borrowed pExternalSrc): no column matrix, no B buffer.
      /// OutFrames > 1 is the frames-along-depth 3-D conv: each output pixel has
      /// OutFrames columns, frame t's tap window is WindowDepth floats at t*FrameStep.
      procedure ComputeImplicitConv(VAs, SrcVol: TNNetVolume;
        OutSizeX, RowSpan, Stride, PaddingX, PaddingY, DilationX, DilationY,
        pActFN: longint;
        NewVAs: boolean; VBias: TNNetVolume; NewVBias: boolean;
        NewSrc: boolean = true; pExternalSrc: cl_mem = nil;
        OutFrames: longint = 1; FrameStep: longint = 0; WindowDepth: longint = 0);
      /// Binds cai_conv_transpose after an FP32 PrepareForCompute whose FNumBs
      /// is the output position count; False when the device rejected it.
      function PrepareTransposedConv(): boolean;
      /// Transposed convolution of SrcVol (or borrowed pExternalSrc) into the
      /// result buffer; VAs is the [row + k*FNumAs] neuron weight layout.
      procedure ComputeTransposedConv(VAs, SrcVol: TNNetVolume;
        OutSizeX, FeatureSizeX, FeatureSizeY, Stride, PaddingX, PaddingY,
        Groups, pActFN: longint; NewVAs: boolean; VBias: TNNetVolume;
        NewVBias: boolean; NewSrc: boolean; pExternalSrc: cl_mem);
      /// Grouped GEMM after PrepareTransposedConv: row a of group g = a div
      /// (NumAs/Groups) dots A[a + k*NumAs] with B[b*Groups*FSize + g*FSize + k].
      procedure ComputeGroupedGemm(VAs, VBs: TNNetVolume; Groups, pActFN: longint;
        NewVAs, NewVBs: boolean; VBias: TNNetVolume; NewVBias: boolean;
        pExternalVBs: cl_mem = nil);
      /// Allocates the phase slabs after PrepareImplicitConv on a 3x3 layout
      /// (FSize = 9 x depth); False when the device refused them.
      function PrepareUpsampleFold(): boolean;
      /// ComputeImplicitConv of a 3x3 pad-1 stride-1 conv over a nearest-2x
      /// upsample of SrcVol, as four 2x2 phase GEMMs over SrcVol itself.
      procedure ComputeUpsampleFoldConv(VAs, SrcVol: TNNetVolume; pActFN: longint;
        NewVAs: boolean; VBias: TNNetVolume; NewVBias: boolean;
        NewSrc: boolean; pExternalSrc: cl_mem);
      /// Allocates the modulation kernels and buffers after PrepareImplicitConv
      /// for InDepth input channels; False when the device refused them.
      function PrepareModulatedConv(InDepth: longint): boolean;
      /// ComputeImplicitConv (stride 1, SAME padding) of VAs modulated on OpenCL by
      /// StyleBuffer (InDepth floats) and, when Demodulate, demodulated per row;
      /// every row is scaled by OutputGain before the bias.
      procedure ComputeModulatedConv(VAs, SrcVol: TNNetVolume; StyleBuffer: cl_mem;
        FeatureSize, pActFN: longint; Demodulate: boolean; DemodEps: TNeuralFloat;
        OutputGain: TNeuralFloat; NewVAs: boolean; VBias: TNNetVolume; NewVBias: boolean;
        NewSrc: boolean; pExternalSrc: cl_mem);
      /// Arms the int8 weight mode: binds cai_dot_product_int8, uploads the
      /// interleaved codes (pCodes, NumAs*pSize bytes, layout
      /// codes[a + i*NumAs]) and per-row scales (pScales, NumAs floats) as
      /// resident immutable buffers, and sizes the B/result buffers for VBs.
      /// Blocking uploads: the caller's staging arrays may be freed on
      /// return. Coded by Claude (AI).
      function PrepareForComputeInt8(pCodes, pScales: Pointer;
        NumAs, pSize: longint; VBs: TNNetVolume;
        pFP16: boolean = false): integer;
      /// Int8 twin of Compute: same B upload, fused bias and activation
      /// semantics, but the A operand is the resident code buffer and the
      /// per-row scales ride as kernel arg 10 (deferred dequantization).
      /// pExternalVBsIsHalf (FP16 mode only): pExternalVBs is bound without a cast.
      procedure ComputeInt8(VBs: TNNetVolume; pActFN: longint;
        NewVBs: boolean = true; VBias: TNNetVolume = nil;
        NewVBias: boolean = true; pExternalVBs: cl_mem = nil;
        pExternalVBsIsHalf: boolean = false);
      /// Arms the Q4_0 weight mode: pPacked is NumAs*pSize/2 bytes in the
      /// layout packed[a + p*NumAs] (p = k/2, low nibble = code k, high = code
      /// k+1, biased +8); pBlockScales is NumAs*pSize/32 floats in the layout
      /// scale[a + blk*NumAs]. pSize must be a multiple of 32. Blocking
      /// uploads, as PrepareForComputeInt8. pHalfScales stores the block
      /// scales as half in OpenCL memory (narrowed once by cai_f32_to_half),
      /// read by the _hs kernels, when BlockScalesExactInHalf holds for all of
      /// them; otherwise they stay FP32, so the result never changes.
      /// pFP16 as in PrepareForComputeInt8. Coded by Claude (AI).
      function PrepareForComputeInt4(pPacked, pBlockScales: Pointer;
        NumAs, pSize: longint; VBs: TNNetVolume;
        pHalfScales: boolean = false; pFP16: boolean = false): integer;
      /// Arms Owner's weight mode (int8 or int4) by retaining its resident
      /// code/scale buffers - no second upload - and allocating only this
      /// instance's B/result buffers for VBs (any column count). Owner must be
      /// armed in this instance's context; False leaves this one unarmed. Coded by Claude (AI).
      function PrepareForComputeBorrowingCodes(Owner: TDotProductSharedKernel;
        VBs: TNNetVolume; pFP16: boolean = false): boolean;
      /// FP32 twin: retains Owner's A operand and bias and sizes only the result;
      /// never writes them, so weight changes reach it only through Owner's upload.
      function PrepareForComputeBorrowingWeights(Owner: TDotProductSharedKernel;
        pNumBs, pSize: longint; pFP16: boolean = false): boolean;
      /// Uploads VAs into the A buffer PrepareForCompute created, and VBias
      /// (nil: none); returns when both are in OpenCL memory. Coded by Claude (AI).
      function UploadResidentWeights(VAs, VBias: TNNetVolume): boolean;
      /// UploadResidentWeights in ranges: BeginResidentWeightUpload checks the A
      /// buffer against ElementCount and uploads the bias; then one
      /// UploadResidentWeightRange (blocking) per range of the A layout. After a
      /// False the A buffer holds no usable weights. Virtual for the tests.
      function BeginResidentWeightUpload(ElementCount: integer;
        VBias: TNNetVolume): boolean;
      function UploadResidentWeightRange(FirstElement, ElementCount: integer;
        Source: Pointer): boolean; virtual;
      /// Reads the FP32 A buffer (own or borrowed) back into VAs, bit for bit as
      /// it was uploaded; False when there is none of that size or the read fails.
      function DownloadResidentWeights(VAs: TNNetVolume): boolean;
      /// True when BorrowCodesKeepingBuffers(Owner) applies: both armed in the
      /// same weight mode, same rows and row size, same OpenCL context.
      function CanBorrowCodesKeepingBuffers(
        Owner: TDotProductSharedKernel): boolean;
      /// Retains Owner's resident codes/scales in place of this instance's (no
      /// upload); B and result buffers stay. False when the check fails.
      function BorrowCodesKeepingBuffers(
        Owner: TDotProductSharedKernel): boolean;
      /// Re-uploads VBias into the resident bias buffer when one exists (a
      /// launch with a bias created it); a no-op otherwise.
      procedure RefreshResidentBias(VBias: TNNetVolume);
      /// Int4 twin of ComputeInt8: same B operand, bias, activation and result
      /// contract, against the codes PrepareForComputeInt4 armed. Coded by Claude (AI).
      procedure ComputeInt4(VBs: TNNetVolume; pActFN: longint;
        NewVBs: boolean = true; VBias: TNNetVolume = nil;
        NewVBias: boolean = true; pExternalVBs: cl_mem = nil;
        pExternalVBsIsHalf: boolean = false);
      /// ComputeInt4 that, when it takes the split-K pair, adds pResidual
      /// (FNumAs x FNumBs floats) after the activation and writes pTarget
      /// instead of the result buffer; True then. False: it ran ComputeInt4
      /// (the tiled grids get no residual) and the result buffer holds the
      /// linear alone. Coded by Claude (AI).
      function ComputeInt4Residual(VBs: TNNetVolume; pActFN: longint;
        NewVBs: boolean; VBias: TNNetVolume; NewVBias: boolean;
        pExternalVBs: cl_mem; pExternalVBsIsHalf: boolean;
        pResidual, pTarget: cl_mem): boolean;
      procedure FinishAndLoadResult(Results: TNNetVolume; SaveCPU: TNeuralFloat = 0); overload;
      /// Bytes of the OpenCL buffers this instance holds now; retained
      /// (borrowed) codes and scales are left to their owner.
      function BufferBytes(): int64;
      /// Writes every later result into a retained reference to Buffer (Bytes
      /// long, at least the result size) in place of the private result buffer.
      procedure AdoptResultBuffer(Buffer: cl_mem; Bytes: csize_t);

      /// The underlying device kernel shared by this instance. Exposed so a layer
      /// can spin up a second TDotProductSharedKernel (e.g. a dedicated backward
      /// instance) bound to the same kernel without re-deriving it.
      property DotProductKernel: TNeuralKernel read FDotProductKernel;
      /// True after a successful PrepareForComputeInt8 (cleared by
      /// UnprepareForCompute). Layers gate their int8 device route on this,
      /// falling back to the fused CPU path when unarmed.
      property Int8Ready: boolean read FInt8Ready;
      /// True after a successful PrepareForComputeInt4 (cleared by
      /// UnprepareForCompute); the int4 layers gate their device route on it.
      property Int4Ready: boolean read FInt4Ready;
      /// True when the armed int4 block scales are stored as half (test hook).
      property HalfBlockScales: boolean read FHalfBlockScales;
      /// The resolved FP16 activation verdict, the half B buffer the last
      /// narrowing wrote, and the cai_f32_to_half launches so far (test hook).
      property FP16Activations: boolean read FFP16Activations;
      property InputBufferBsFP16: cl_mem read FInputBufferBsFP16;
      property CastFP16LaunchCount: integer read FCastFP16LaunchCount;
      /// The resident weight codes (nil when unarmed) and whether they are a
      /// retained reference to another instance's buffer: the test hooks that
      /// prove a borrower created no second copy.
      property CodesBuffer: cl_mem read FCodesBuffer;
      property CodesBorrowed: boolean read FCodesBorrowed;
      property WeightsBorrowed: boolean read FWeightsBorrowed;
      /// Launches of the tiled GEMM over this instance's lifetime; a test
      /// asserts it moved to prove the tiled path ran.
      property TiledGemmLaunchCount: integer read FTiledLaunchCount;
      /// Work-group lanes of the last tiled launch (0 before the first).
      property LastTiledGemmLanes: integer read FLastTiledLanes;
      /// K-splits of the last tiled launch (1 = no split, 0 before the first).
      property LastTiledGemmSplits: integer read FLastTiledSplits;
      /// True after a successful PrepareImplicitConv.
      property ImplicitConvReady: boolean read FImplicitConvReady;
      /// True after a successful PrepareTransposedConv.
      function TransposedConvReady(): boolean;
      /// Implicit-GEMM convolution launches (tiled ones count in
      /// TiledGemmLaunchCount too).
      property ImplicitConvLaunchCount: integer read FImplicitConvLaunchCount;
      /// True after a successful PrepareUpsampleFold.
      function UpsampleFoldReady(): boolean;
      /// ComputeUpsampleFoldConv launches (also counted as implicit convs).
      property UpsampleFoldLaunchCount: integer read FUpsampleFoldLaunchCount;
      /// True after a successful PrepareModulatedConv.
      function ModulatedConvReady(): boolean;
      /// InDepth floats a caller uploads a host-side style into.
      property ModulationStyleBuffer: cl_mem read FModStyleBuffer;
      /// ComputeModulatedConv launches, and rebuilds of the square-sum table.
      property ModulatedConvLaunchCount: integer read FModulatedConvLaunchCount;
      property ModSquareSumsLaunchCount: integer read FModSquareSumsLaunchCount;
      /// The buffer Compute/ComputeInt8 leave their result in and
      /// FinishAndLoadResult reads back from. Exposed so a layer can bind it
      /// (device residency) instead of downloading. Still owned here: released
      /// by UnprepareForCompute, replaced when PrepareForCompute or
      /// ReallocateBuffersIfRequired resizes it. Read it per use, never cache.
      property ResultBuffer: cl_mem read FResultBuffer;
  end;

  /// Class that does dot products via OpenCL
  TDotProductCL = class (TNeuralKernel)
    private
      /// Kernel parameters: number of vector As and Bs
      FNumAs, FNumBs: longint;
      /// Kernel parameters: size of vector As and vector Bs
      FSize: longint;
      /// Kernel parameter: activation function flag (1 means relu).
      FActFun: longint;
      /// Kernel parameter: number of OpenCL threads.
      FThreadCount: longint;
      /// Average Previous Computing Time
      FPreviousComputeTime: TDateTime;
      /// Indicates if buffers should be stored on host.
      FHostInput: boolean;

      FInputBufferAs: cl_mem;
      FInputBufferBs: cl_mem;
      FResultBuffer: cl_mem;

      /// OpenCL Group Sizes;
      FGroupSizeA, FGroupSizeB: longint;
    public
      constructor Create(pCurrentPlatform: cl_platform_id; pCurrentDevice: cl_device_id; kernelname: string = 'cai_dot_product'; pHideMessages: boolean = false);
      destructor Destroy(); override;

      procedure UnprepareForCompute();
      function PrepareForCompute(VAs, VBs: TNNetVolume; pSize: longint; kernelname: string = 'cai_dot_product'; GroupSizeA: integer=0; GroupSizeB: integer=0): integer;

      procedure Compute(VAs, VBs: TNNetVolume; pActFN: longint);
      procedure FinishAndLoadResult(Results: TNNetVolume; SaveCPU: TNeuralFloat = 0); overload;
  end;

/// Columns (FNumBs) from which Compute (FP32) and ComputeResidentCodes take
/// the tiled GEMM; 0 turns it off for both. csTiledGemmMinColumns unless
/// NEURAL_TILED_GEMM_MINCOLS is set (read once, at first use) or
/// SetTiledGemmMinColumns was called.
function TiledGemmMinColumns(): integer;
procedure SetTiledGemmMinColumns(pValue: integer);

/// Slab count T of the gated delta-rule scan: 0 = auto (from the head size),
/// 1 = one lane per state column; NEURAL_GDN_SLABS (read once) or the setter.
function GatedDeltaNetSlabs(): integer;
procedure SetGatedDeltaNetSlabs(pValue: integer);

/// Whether an int4 linear whose only reader is a two-source TNNetSum adds the
/// residual in its split-K reduce and writes the sum's buffer (the sum then
/// launches nothing): true unless NEURAL_OPENCL_FUSE_RESIDUAL=0 (read once) or
/// SetOpenCLFuseResidual(false). Read at every forward of such a linear on a
/// net with TNNet.FuseOpenCLResidualSums.
function OpenCLFuseResidual(): boolean;
procedure SetOpenCLFuseResidual(pValue: boolean);

/// Grid of the tiled code kernels: tgcAuto unless NEURAL_TILED_GEMM_GRID is
/// large or block (read once, at first use; other values mean tgcAuto) or
/// SetTiledGemmCodesGrid was called.
function TiledGemmCodesGrid(): TTiledGemmCodesGrid;
procedure SetTiledGemmCodesGrid(pValue: TTiledGemmCodesGrid);
/// The tgcAuto grid of an FNumAs x FNumBs code GEMM on pComputeUnits compute
/// units, given whether the block kernel exists (never tgcAuto).
function AutoTiledGemmCodesGrid(pNumAs, pNumBs, pComputeUnits: integer;
  pHasBlock: boolean): TTiledGemmCodesGrid;
/// Split count of the large code grid: csTiledGemmSplitKAuto unless
/// NEURAL_TILED_GEMM_SPLITK is 0 (off) or N >= 1 (read once) or SetTiledGemmSplitK was called.
function TiledGemmSplitK(): integer;
procedure SetTiledGemmSplitK(pValue: integer);
/// The auto split count of an FNumAs x FNumBs x FSize code GEMM on the large
/// grid with pComputeUnits compute units (1 = no split); fitted as below.
function AutoTiledGemmSplitCount(pNumAs, pNumBs, pSize,
  pComputeUnits: integer): integer;
/// pSplits clamped to [1, ceil(pSize/32)] and lowered until no split is
/// empty; TiledGemmStepsPerSplit gives the K-steps of all but the last.
function FitTiledGemmSplitCount(pSize, pSplits: integer): integer;
function TiledGemmStepsPerSplit(pSize, pSplits: integer): integer;

/// Whether inference-only FP32 spatial convolutions may take the implicit GEMM:
/// true unless NEURAL_OPENCL_IMPLICIT_CONV=0 or SetOpenCLImplicitConv(false).
function OpenCLImplicitConvEnabled(): boolean;
procedure SetOpenCLImplicitConv(pValue: boolean);

/// Whether int4 layers armed on OpenCL may keep their block scales as half
/// (PrepareForComputeInt4 still keeps FP32 when a scale is not exact in half):
/// true unless NEURAL_INT4_HALF_SCALES=0 (read once) or
/// SetInt4HalfBlockScales(false). Read when a layer arms its codes.
function Int4HalfBlockScales(): boolean;
procedure SetInt4HalfBlockScales(pValue: boolean);
/// True when each of the pCount FP32 values at pScales is zero or a normal
/// half exactly (bit tests, no rounding), so narrowing them to half and
/// reading them back gives the same bits. Half subnormals count as not
/// exact: their round trip would rest on the device's denormal handling.
function BlockScalesExactInHalf(pScales: Pointer; pCount: longint): boolean;

/// Event timing of every kernel launch: false unless NEURAL_OPENCL_EVENT_PROFILE=1
/// (read once) or SetOpenCLEventProfiling(true); only queues created after see it.
function OpenCLEventProfiling(): boolean;
procedure SetOpenCLEventProfiling(pValue: boolean);
/// The timed launches since ClearOpenCLKernelProfile, one row per kernel name,
/// largest ExecutionNs first; reads the events still waiting in every queue.
function OpenCLKernelProfileTable(): TOpenCLKernelProfileArray;
/// OpenCLKernelProfileTable as a text table (PassCount >= 1 gives per-pass
/// columns); '' when no launch was timed.
function OpenCLKernelProfileReport(PassCount: integer = 1): string;
/// Discards the events waiting in every queue and zeroes the kernel table.
procedure ClearOpenCLKernelProfile();

/// Split-row SDPA decode sizing (TNNetFusedSDPACL): csFusedSDPA* defaults
/// unless NEURAL_SDPA_GROUPS_PER_UNIT / _MIN_CHUNK_ROWS / _MAX_SPLITS /
/// _MAX_CHUNK_ROWS are set.
procedure FusedSDPASplitSizing(out GroupsPerUnit, MinChunkRows, MaxSplits,
  MaxChunkRows: integer);
/// Flash SDPA dispatch and split sizing: csFusedSDPAFlash* defaults unless
/// NEURAL_SDPA_FLASH_MIN_TOKENS / _MIN_SPLIT_KEYS are set.
procedure FusedSDPAFlashSizing(out MinTokens, MinSplitKeys: integer);

/// Size in bytes of an OpenCL buffer as the driver reports it (CL_MEM_SIZE);
/// 0 for nil or when the query fails.
function OpenCLMemBytes(Buffer: cl_mem): int64;

/// Releases Buffer and makes it a retained reference to SharedBuffer, so the
/// holder's own clReleaseMemObject later drops only that reference.
procedure AdoptRetainedOpenCLBuffer(var Buffer: cl_mem; SharedBuffer: cl_mem);

var
  // While true, TEasyOpenCL's Write/Read routines add every transfer to the
  // calling thread's OpenCLThreadTransfers; TNNet.LayerProfiling sets it.
  // It stays on once set: per transfer, two threadvar and two atomic adds.
  OpenCLTransferCounting: boolean = false;

  // The same transfers summed over every thread (NeuralAtomicAdd64), for
  // callers spanning worker threads; read it with OpenCLProcessTransferTotals.
  OpenCLProcessTransfers: TOpenCLTransferCounts;

  // 0 (default): a launch without a local size leaves it to the driver. N > 0:
  // TEasyOpenCL uses CappedPowerOfTwoLocalSizes(N) (env NEURAL_OPENCL_LOCAL_SIZE_CAP).
  OpenCLLocalSizeCap: integer = 0;

threadvar
  OpenCLThreadTransfers: TOpenCLTransferCounts;

// Total += Counts.
procedure AddOpenCLTransferCounts(var Total: TOpenCLTransferCounts;
  const Counts: TOpenCLTransferCounts);
// Total += After - Before: the transfers between two snapshots.
procedure AddOpenCLTransferDelta(var Total: TOpenCLTransferCounts;
  const After, Before: TOpenCLTransferCounts);
// OpenCLProcessTransfers read field by field with NeuralAtomicRead64.
function OpenCLProcessTransferTotals(): TOpenCLTransferCounts;

/// Failed TEasyOpenCL calls in this process (launches, buffers, transfers,
/// clFinish): still only printed; compare two reads to see a failure between.
function OpenCLFailureCount(): integer;

/// Where the running program finds neural.cl; '' when it does not.
function FindNeuralKernelSource(): string;

/// clBuildProgram calls made by TEasyOpenCL.CompileProgram in this process, and
/// the compiles it served from the process program cache instead.
function OpenCLProgramBuildCount(): integer;
function OpenCLProgramCacheHitCount(): integer;
/// Drops the cache's references (holders keep theirs). Otherwise a cached context
/// lives to exit, holding OpenCL memory, even once the driver marks it unusable.
procedure ClearOpenCLProgramCache();

/// LocalSizes[d] := the largest power of two dividing GlobalSizes[d], with the
/// product over all dimensions at most pCap; fewer local sizes, fewer PoCL compiles.
procedure CappedPowerOfTwoLocalSizes(const GlobalSizes: array of csize_t;
  var LocalSizes: array of csize_t; pCap: csize_t);

implementation
uses math, neuralthread;

const
  platform_str_info: array[1..5] of record
      id: dword;
      Name: PChar
    end
  =
    (
    (id: CL_PLATFORM_PROFILE; Name: 'PROFILE'),
    (id: CL_PLATFORM_VERSION; Name: 'VERSION'),
    (id: CL_PLATFORM_NAME; Name: 'NAME'),
    (id: CL_PLATFORM_VENDOR; Name: 'VENDOR'),
    (id: CL_PLATFORM_EXTENSIONS; Name: 'EXTENSIONS')
    );

  device_str_info: array[1..5] of record
      id: dword;
      Name: PChar
    end
  =
    (
    (id: CL_DEVICE_NAME; Name: 'DEVICE NAME'),
    (id: CL_DEVICE_VENDOR; Name: 'DEVICE VENDOR'),
    (id: CL_DEVICE_VERSION; Name: 'DEVICE VERSION'),
    (id: CL_DEVICE_PROFILE; Name: 'DEVICE PROFILE'),
    (id: CL_DEVICE_EXTENSIONS; Name: 'DEVICE EXTENSIONS')
    );

  device_word_info: array[1..10] of record
      id: dword;
      Name: PChar
    end
  =
    (
    (id: {$IFDEF FPC}CL_DEVICE_TYPE_INFO{$ELSE}CL_DEVICE_TYPE{$ENDIF}; Name: 'DEVICE TYPE'),
    (id: CL_DEVICE_MAX_WORK_GROUP_SIZE; Name: 'DEVICE MAX WORK GROUP SIZE'),
    (id: CL_DEVICE_MAX_COMPUTE_UNITS; Name: 'DEVICE MAX COMPUTE UNITS'),
    (id: CL_DEVICE_IMAGE3D_MAX_WIDTH; Name: 'DEVICE IMAGE3D MAX WIDTH'),
    (id: CL_DEVICE_IMAGE3D_MAX_HEIGHT; Name: 'DEVICE IMAGE3D MAX HEIGHT'),
    (id: CL_DEVICE_GLOBAL_MEM_SIZE; Name: 'DEVICE GLOBAL MEM SIZE'),
    (id: CL_DEVICE_LOCAL_MEM_SIZE; Name: 'DEVICE LOCAL MEM SIZE'),
    (id: CL_DEVICE_COMPILER_AVAILABLE; Name: 'DEVICE COMPILER AVAILABLE'),
    (id: CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE; Name: 'DEVICE MAX CONSTANT BUFFER SIZE'),
    (id: CL_DEVICE_MAX_CONSTANT_ARGS; Name: 'DEVICE MAX CONSTANT ARGS')
    );

{ TNNetVolumeCL }

procedure TNNetVolumeCL.ReSize(pSizeX, pSizeY, pDepth: integer);
begin
  inherited ReSize(pSizeX, pSizeY, pDepth);
  if Assigned(FBufferCL) then
  begin
    clReleaseMemObject(FBufferCL);
  end;

  if Assigned(FKernel) then
  begin
    FBufferCL := FKernel.CreateBuffer(Self);
  end;
end;

procedure TNNetVolumeCL.WriteToDevice(blocking: cl_bool);
begin
  FKernel.WriteBuffer(FBufferCL, Self, blocking);
end;

procedure TNNetVolumeCL.ReadFromDevice(blocking: cl_bool);
begin
  FKernel.ReadBuffer(FBufferCL, Self, blocking);
end;

destructor TNNetVolumeCL.Destroy();
begin
  if Assigned(FBufferCL) then
  begin
    clReleaseMemObject(FBufferCL);
  end;
  inherited Destroy();
end;

constructor TDotProductSharedKernel.Create(DotProductKernel: TNeuralKernel;
  pInt8Kernel: TNeuralKernel = nil; pFP16Kernel: TNeuralKernel = nil);
begin
  inherited Create();
  ErrorProc := {$IFDEF FPC}@{$ENDIF}Self.PrintError;
  FDotProductKernel := DotProductKernel;
  FInt8Kernel := pInt8Kernel;
  FFP16Kernel := pFP16Kernel;
  FHostInput := False;
end;

destructor TDotProductSharedKernel.Destroy();
begin
  UnprepareForCompute();
  // FInt8Kernel and FFP16Kernel are net-owned shared handles - not freed here.
  inherited Destroy();
end;

function OpenCLMemBytes(Buffer: cl_mem): int64;
var
  BufferSize, SizeWritten: csize_t;
begin
  Result := 0;
  if Buffer = nil then exit;
  BufferSize := 0;
  SizeWritten := 0;
  if clGetMemObjectInfo(Buffer, CL_MEM_SIZE, SizeOf(BufferSize), @BufferSize,
    {$IFDEF FPC}SizeWritten{$ELSE}@SizeWritten{$ENDIF}) = CL_SUCCESS then
    Result := BufferSize;
end;

procedure AdoptRetainedOpenCLBuffer(var Buffer: cl_mem; SharedBuffer: cl_mem);
begin
  if Buffer = SharedBuffer then exit;
  clRetainMemObject(SharedBuffer);
  if Assigned(Buffer) then clReleaseMemObject(Buffer);
  Buffer := SharedBuffer;
end;

// The bound-argument caches compare handles, so they are dropped too.
procedure TDotProductSharedKernel.AdoptResultBuffer(Buffer: cl_mem;
  Bytes: csize_t);
begin
  AdoptRetainedOpenCLBuffer(FResultBuffer, Buffer);
  FCapResult := Bytes;
  FMainArgsBound := false;
  FSinglePassArgsBound := false;
  FSplitKArgsBound := false;
end;

function TDotProductSharedKernel.BufferBytes(): int64;
begin
  Result := OpenCLMemBytes(FInputBufferBs) +
    OpenCLMemBytes(FResultBuffer) +
    OpenCLMemBytes(FGatherSrcBuffer) + OpenCLMemBytes(FPartialBuffer) +
    OpenCLMemBytes(FInputBufferBsFP16) + OpenCLMemBytes(FUpsampleFoldBuffer) +
    OpenCLMemBytes(FModulatedAsBuffer) + OpenCLMemBytes(FModSquareSumsBuffer) +
    OpenCLMemBytes(FModRowScalesBuffer) + OpenCLMemBytes(FModStyleBuffer);
  if not FWeightsBorrowed then
    Result := Result + OpenCLMemBytes(FInputBufferAs);
  if not FBiasBorrowed then
    Result := Result + OpenCLMemBytes(FBiasBuffer);
  if not FCodesBorrowed then
    Result := Result + OpenCLMemBytes(FCodesBuffer) +
      OpenCLMemBytes(FScalesBuffer) + OpenCLMemBytes(FBlockScalesBuffer);
end;

procedure TDotProductSharedKernel.UnprepareForCompute();
begin
  if Assigned(FInputBufferAs) then clReleaseMemObject(FInputBufferAs);
  if Assigned(FInputBufferBs) then clReleaseMemObject(FInputBufferBs);
  if Assigned(FResultBuffer)  then clReleaseMemObject(FResultBuffer);
  if Assigned(FBiasBuffer)    then clReleaseMemObject(FBiasBuffer);
  if Assigned(FGatherSrcBuffer) then clReleaseMemObject(FGatherSrcBuffer);
  if Assigned(FCodesBuffer)   then clReleaseMemObject(FCodesBuffer);
  if Assigned(FScalesBuffer)  then clReleaseMemObject(FScalesBuffer);
  if Assigned(FPartialBuffer) then clReleaseMemObject(FPartialBuffer);
  if Assigned(FInputBufferBsFP16) then clReleaseMemObject(FInputBufferBsFP16);
  if Assigned(FBlockScalesBuffer) then clReleaseMemObject(FBlockScalesBuffer);
  // Owned here, unlike FInt8Kernel and FFP16Kernel: these came from CreateKernel
  // against the net's program, so this instance releases them.
  if Assigned(FSplitKKernel)       then clReleaseKernel(FSplitKKernel);
  if Assigned(FSplitKReduceKernel) then clReleaseKernel(FSplitKReduceKernel);
  if Assigned(FSplitKFP16Kernel)   then clReleaseKernel(FSplitKFP16Kernel);
  if Assigned(FCastFP16Kernel)     then clReleaseKernel(FCastFP16Kernel);
  if Assigned(FSplitKInt4Kernel)   then clReleaseKernel(FSplitKInt4Kernel);
  if Assigned(FMainKernel)         then clReleaseKernel(FMainKernel);
  if Assigned(FSinglePassKernel)   then clReleaseKernel(FSinglePassKernel);
  ReleaseTiledKernels();
  if Assigned(FImplicitConvKernel)         then clReleaseKernel(FImplicitConvKernel);
  if Assigned(FImplicitConvTiledKernel)    then clReleaseKernel(FImplicitConvTiledKernel);
  if Assigned(FTransposedConvKernel)       then clReleaseKernel(FTransposedConvKernel);
  if Assigned(FUpsampleFoldWeightsKernel)  then clReleaseKernel(FUpsampleFoldWeightsKernel);
  if Assigned(FUpsampleFoldBuffer) then clReleaseMemObject(FUpsampleFoldBuffer);
  FImplicitConvKernel := nil;
  FImplicitConvTiledKernel := nil;
  FImplicitConvReady := false;
  FTransposedConvKernel := nil;
  FUpsampleFoldWeightsKernel := nil;
  FUpsampleFoldBuffer := nil;
  FUpsampleFoldStale := false;
  ReleaseModulatedConv();
  FMainKernel := nil;
  FSinglePassKernel := nil;
  FTiledRejected := false;
  FTiledSplitKRejected := false;
  FMainArgsBound := false;
  FSinglePassArgsBound := false;
  FSplitKInt4Kernel := nil;
  FHalfBlockScales := false;
  FBlockScalesBuffer := nil;
  FCapBlockScales := 0;
  FInt4Ready := false;
  FCodesBorrowed := false;
  FWeightsBorrowed := false;
  FBiasBorrowed := false;
  FPartialBuffer := nil;
  FInputBufferBsFP16 := nil;
  FSplitKKernel := nil;
  FSplitKReduceKernel := nil;
  FSplitKFP16Kernel := nil;
  FCastFP16Kernel := nil;
  FCapPartial := 0;
  FCapBsFP16 := 0;
  FFP16Activations := false;

  FInputBufferAs := nil;
  FInputBufferBs := nil;
  FResultBuffer  := nil;
  FBiasBuffer    := nil;
  FGatherSrcBuffer := nil;
  FCodesBuffer   := nil;
  FScalesBuffer  := nil;

  FCapAs := 0;
  FCapBs := 0;
  FCapResult := 0;
  FCapBias := 0;
  FCapGatherSrc := 0;
  FCapCodes := 0;
  FCapScales := 0;
  FInt8Ready := false;
  FSplitKArgsBound := false;
end;

// Grow-only buffer management for the per-forward attention/gram callers. Unlike
// PrepareForCompute (which unconditionally frees + recreates all three buffers),
// this keeps a buffer whenever it is already big enough. The scalar shape state
// (FNumAs/FNumBs/FSize/FThreadCount/FGroupSize*) is still set on every call, so
// the two different-shaped GEMMs of a single attention forward remain correct.
// CreateHostInputBuffer binds a buffer to a specific host pointer, so it cannot
// be reused across volumes; the FHostInput path therefore still allocates fresh.
// Coded by Claude (AI).
procedure TDotProductSharedKernel.ReallocateBuffersIfRequired(VAs, VBs: TNNetVolume;
  pSize: longint; GroupSizeA: integer; GroupSizeB: integer);
var
  NeededAs, NeededBs, NeededResult: csize_t;
begin
  FNumAs := VAs.Size div pSize;
  FNumBs := VBs.Size div pSize;
  FThreadCount := FNumAs * FNumBs;
  FSize := pSize;
  FGroupSizeA := GroupSizeA;
  FGroupSizeB := GroupSizeB;

  NeededResult := FNumAs * FNumBs * csNeuralFloatSize;

  if (FHostInput) then
  begin
    // Host-pointer buffers cannot be reused across volumes: free + recreate.
    if Assigned(FInputBufferAs) then clReleaseMemObject(FInputBufferAs);
    if Assigned(FInputBufferBs) then clReleaseMemObject(FInputBufferBs);
    FInputBufferAs := FDotProductKernel.CreateHostInputBuffer(VAs);
    FInputBufferBs := FDotProductKernel.CreateHostInputBuffer(VBs);
    FCapAs := VAs.GetMemSize();
    FCapBs := VBs.GetMemSize();
  end
  else
  begin
    NeededAs := VAs.GetMemSize();
    NeededBs := VBs.GetMemSize();
    // A borrowed A buffer holds another instance's weights: never written here.
    if (FInputBufferAs = nil) or FWeightsBorrowed or (NeededAs > FCapAs) then
    begin
      if Assigned(FInputBufferAs) then clReleaseMemObject(FInputBufferAs);
      FInputBufferAs := FDotProductKernel.CreateInputBuffer(NeededAs);
      FCapAs := NeededAs;
      FWeightsBorrowed := false;
    end;
    if (FInputBufferBs = nil) or (NeededBs > FCapBs) then
    begin
      if Assigned(FInputBufferBs) then clReleaseMemObject(FInputBufferBs);
      FInputBufferBs := FDotProductKernel.CreateInputBuffer(NeededBs);
      FCapBs := NeededBs;
    end;
  end;

  if (FResultBuffer = nil) or (NeededResult > FCapResult) then
  begin
    if Assigned(FResultBuffer) then clReleaseMemObject(FResultBuffer);
    FResultBuffer := FDotProductKernel.CreateOutputBuffer(NeededResult);
    FCapResult := NeededResult;
  end;

  FPreviousComputeTime := 0;
end;

function TDotProductSharedKernel.PrepareForCompute(VAs, VBs: TNNetVolume;
  pSize: longint; GroupSizeA: integer; GroupSizeB: integer;
  pFP16: boolean): integer;
begin
  Result := PrepareForCompute(VAs, VBs.Size div pSize, pSize, GroupSizeA,
    GroupSizeB, pFP16);
end;

function TDotProductSharedKernel.PrepareForCompute(VAs: TNNetVolume;
  pNumBs, pSize: longint; GroupSizeA: integer; GroupSizeB: integer;
  pFP16: boolean): integer;
begin
  UnprepareForCompute();
  FNumAs := VAs.Size div pSize;
  FNumBs := pNumBs;
  FThreadCount := FNumAs * FNumBs;
  FSize := pSize;
  FGroupSizeA := GroupSizeA;
  FGroupSizeB := GroupSizeB;

  // A layer armed before its operands are sized (empty volume, or fewer
  // elements than one row) gets nil buffers: OpenCL rejects 0-byte buffers.
  // The B buffer waits for EnsureInputBufferBs: a layer that binds a resident
  // B operand or gathers it inside the GEMM never needs one.
  if VAs.Size > 0 then
  begin
    if FHostInput
      then FInputBufferAs := FDotProductKernel.CreateHostInputBuffer(VAs)
      else FInputBufferAs := FDotProductKernel.CreateInputBuffer(VAs);
  end;

  if FThreadCount > 0 then
  begin
    FResultBuffer := FDotProductKernel.CreateOutputBuffer(FNumAs * FNumBs * csNeuralFloatSize);
    if pFP16 then PrepareFP16BOperandBuffer(true);
  end;
  FPreviousComputeTime := 0;

  PrepareForCompute := CL_SUCCESS;
end;

function TDotProductSharedKernel.EnsureInputBufferBs(): cl_mem;
var
  NeededBs: csize_t;
begin
  NeededBs := csize_t(FNumBs) * csize_t(FSize) * csNeuralFloatSize;
  if (NeededBs > 0) and ((FInputBufferBs = nil) or (NeededBs > FCapBs)) then
  begin
    if Assigned(FInputBufferBs) then clReleaseMemObject(FInputBufferBs);
    FInputBufferBs := FDotProductKernel.CreateInputBuffer(NeededBs);
    FCapBs := NeededBs;
  end;
  Result := FInputBufferBs;
end;

function TDotProductSharedKernel.PrepareGatherSource(SrcVol: TNNetVolume;
  NewSrc: boolean; pExternalSrc: cl_mem; var err: integer): cl_mem;
var
  NeededSrc: csize_t;
begin
  if pExternalSrc <> nil then exit(pExternalSrc);
  NeededSrc := SrcVol.GetMemSize();
  if (FGatherSrcBuffer = nil) or (NeededSrc > FCapGatherSrc) then
  begin
    if Assigned(FGatherSrcBuffer) then clReleaseMemObject(FGatherSrcBuffer);
    FGatherSrcBuffer := FDotProductKernel.CreateInputBuffer(NeededSrc);
    FCapGatherSrc := NeededSrc;
    NewSrc := true; // a fresh buffer holds nothing yet
  end;
  if NewSrc then
    err := err or FDotProductKernel.WriteBuffer(FGatherSrcBuffer, SrcVol);
  Result := FGatherSrcBuffer;
end;

procedure TDotProductSharedKernel.BuildInputColsOnDevice(Im2ColKernel: TNeuralKernel;
  SrcVol: TNNetVolume; OutSizeX, ColDepth, RowSpan, Stride, PaddingX, PaddingY,
  DilationX, DilationY: longint; NewSrc: boolean = true; pExternalSrc: cl_mem = nil);
var
  k: cl_kernel;
  N, InSizeX, InSizeY, InDepth: longint;
  err: integer;
  SrcBuffer, ColsBuffer: cl_mem;
begin
  k := Im2ColKernel.Kernel;
  // The OpenCL kernel indexes with int. TNNetConvolution.ShouldOpenCLIm2Col
  // refuses such a layer first; a raise here cannot leave a stale B operand.
  if Int64(FNumBs) * FSize > High(longint) then
    raise Exception.Create('BuildInputColsOnDevice: column matrix of ' +
      IntToStr(Int64(FNumBs) * FSize) +
      ' elements exceeds the int index range.');
  // The caller must pass cai_im2col_h whenever this instance is in FP16 mode:
  // the gather writes whichever B buffer the GEMM will read, and both verdicts
  // come from the one layer flag so they cannot disagree.
  if FFP16Activations
    then ColsBuffer := FInputBufferBsFP16
    else ColsBuffer := EnsureInputBufferBs();
  N := FNumBs * FSize;
  InSizeX := SrcVol.SizeX;
  InSizeY := SrcVol.SizeY;
  InDepth := SrcVol.Depth;

  err := CL_SUCCESS;
  SrcBuffer := PrepareGatherSource(SrcVol, NewSrc, pExternalSrc, err);

  err := err or clSetKernelArg(k, 0, csLongintSize, @N);
  err := err or clSetKernelArg(k, 1, csLongintSize, @OutSizeX);
  err := err or clSetKernelArg(k, 2, csLongintSize, @ColDepth);
  err := err or clSetKernelArg(k, 3, csLongintSize, @RowSpan);
  err := err or clSetKernelArg(k, 4, csLongintSize, @InSizeX);
  err := err or clSetKernelArg(k, 5, csLongintSize, @InSizeY);
  err := err or clSetKernelArg(k, 6, csLongintSize, @InDepth);
  err := err or clSetKernelArg(k, 7, csLongintSize, @Stride);
  err := err or clSetKernelArg(k, 8, csLongintSize, @PaddingX);
  err := err or clSetKernelArg(k, 9, csLongintSize, @PaddingY);
  err := err or clSetKernelArg(k, 10, csLongintSize, @DilationX);
  err := err or clSetKernelArg(k, 11, csLongintSize, @DilationY);
  err := err or clSetKernelArg(k, 12, csCLMemSize, @SrcBuffer);
  err := err or clSetKernelArg(k, 13, csCLMemSize, @ColsBuffer);
  if (err <> CL_SUCCESS) then
    ErrorProc('Error: BuildInputColsOnDevice - failed setting parameters: ' + IntToStr(err));

  // Enqueue the gather on the DOT-PRODUCT kernel's queue rather than on whatever
  // queue the im2col kernel holds. The source upload above, this gather and the
  // Compute GEMM that reads FInputBufferBs are only ordered while all three ride
  // one in-order queue; queues are unordered with respect to each other, so this
  // stays correct even when the im2col kernel was built with its own queue
  // (CreateFromProgram's pSharedQueue = False). No event or Finish is needed, and
  // the cross-kernel enqueue is legal because both kernels share the same context
  // (ComputeInt8 runs the int8 kernel on this queue for the same reason).
  FDotProductKernel.RunKernel(k, N);
end;

procedure TDotProductSharedKernel.Compute
(
  VAs, VBs: TNNetVolume;
  pActFN: longint;
  NewVAs:boolean = true; NewVBs:boolean = true;
  VBias: TNNetVolume = nil; NewVBias: boolean = true;
  pExternalVBs: cl_mem = nil; pExternalVBsIsHalf: boolean = false
);
var
  err: integer;
  UseBias: longint;
  BufferBs: cl_mem;
  K: cl_kernel;
  UseTiled: boolean;
begin
  FActFun := pActFN;
  if (VBs = nil) and NewVBs and (pExternalVBs = nil) then
    raise Exception.Create('TDotProductSharedKernel.Compute: NewVBs without a B volume.');

  if (VAs.Size = FSize * FNumAs) then
  begin
    if (VBs = nil) or (VBs.Size = FSize * FNumBs) then
    begin
      err := CL_SUCCESS;
      UseBias := PrepareBiasOperand(VBias, NewVBias, err);
      BufferBs := PrepareBOperand(VBs, NewVBs, pExternalVBs,
        pExternalVBsIsHalf, err);
      UseTiled := not (FInt8Ready or FInt4Ready) and
        (FNumAs >= csTiledGemmFP32MinRows) and ShouldUseTiledGemm() and
        PrepareTiled();
      if UseTiled then
      begin
        K := FTiledKernel;
        err := err or clSetKernelArg(K, 0, csLongintSize, @FNumAs);
        err := err or clSetKernelArg(K, 1, csLongintSize, @FNumBs);
        err := err or clSetKernelArg(K, 2, csLongintSize, @FSize);
        err := err or clSetKernelArg(K, 3, csLongintSize, @FActFun);
        err := err or clSetKernelArg(K, 4, csCLMemSize, @FInputBufferAs);
        err := err or clSetKernelArg(K, 5, csCLMemSize, @BufferBs);
        err := err or clSetKernelArg(K, 6, csCLMemSize, @FResultBuffer);
        err := err or clSetKernelArg(K, 7, csLongintSize, @UseBias);
        err := err or clSetKernelArg(K, 8, csCLMemSize, @FBiasBuffer);
      end
      else
      begin
        // Argument caching needs an entry point no other instance rebinds:
        // FDotProductKernel and FFP16Kernel are net-wide shared handles in
        // the default shared-kernel mode, so this instance clones a handle of
        // its own (the split-K recipe) and launches it on the same queue.
        if not Assigned(FMainKernel) then
          FMainKernel := CreateFP32WeightsKernel('cai_dot_product');
        K := FMainKernel;
        // Shape, A operand, result and bias stay bound across launches; only
        // the two arguments below change per call.
        err := err or BindMainInvariantArgs(UseBias);
        err := err or clSetKernelArg(K, 4, csLongintSize, @FActFun);
        err := err or clSetKernelArg(K, 6, csCLMemSize,  @BufferBs);
      end;
      if (err <> CL_SUCCESS) then
        ErrorProc('Error: TDotProductSharedKernel.Compute - failed preparing ' +
          'the B operand or setting kernel arguments: ' + IntToStr(err));

      if NewVAs and not FWeightsBorrowed then
      begin
        err := err or FDotProductKernel.WriteBuffer(FInputBufferAs, VAs);
        FUpsampleFoldStale := true;
      end;

      if (err <> CL_SUCCESS) then ErrorProc('Failed at WriteBuffer(input):' + IntToStr(err));

      if err = CL_SUCCESS then
      begin

        if UseTiled then
        begin
          RunTiledGemm(FTiledKernel, csTiledGemmLanes,
            csTiledGemmLanes * csTiledGemmRowsPerLane, csTiledGemmCols);
        end
        else if (FGroupSizeA > 0) and (FGroupSizeB > 0)  then
        begin
          FDotProductKernel.RunKernel2D(K, FNumAs, FNumBs, FGroupSizeA, FGroupSizeB);
        end
        else
        begin
          FDotProductKernel.RunKernel2D(K, FNumAs, FNumBs);
        end;

      end
      else
      begin
        ErrorProc
        (
          'Error: TDotProductCL.Compute - ' +
          ' Failed setting parameters: ' + IntToStr(err)
        );
      end;
    end
    else
    begin
      ErrorProc
      (
        'Error: TDotProductCL.Compute - VB size: ' +
        IntToStr(VAs.Size) +
        ' FSize: ' + IntToStr(FSize) +
        ' NumBs:' + IntToStr(FNumBs)
      );
    end;
  end
  else
  begin
    ErrorProc
    (
      'Error: TDotProductCL.Compute - VA size: ' +
      IntToStr(VAs.Size) +
      ' FSize: ' + IntToStr(FSize) +
      ' NumAs:' + IntToStr(FNumAs)
    );
  end;
end;

procedure TDotProductSharedKernel.PrepareFP16BOperandBuffer(pFP16: boolean);
begin
  // Asked for AND available: a device that rejected the half kernel keeps the
  // FP32 B operand rather than failing the layer.
  FFP16Activations := pFP16 and Assigned(FFP16Kernel) and
    Assigned(FFP16Kernel.Kernel);
  if FFP16Activations then
  begin
    // READ_WRITE, not CreateInputBuffer: cai_im2col_h and cai_f32_to_half write
    // this buffer. PrepareBOperand creates the FP32 staging copy on demand.
    FCapBsFP16 := csize_t(FNumBs) * FSize * csHalfSize;
    FInputBufferBsFP16 := FDotProductKernel.CreateBuffer(FCapBsFP16);
  end
  else EnsureInputBufferBs();
end;

function TDotProductSharedKernel.PrepareForComputeInt8(pCodes, pScales: Pointer;
  NumAs, pSize: longint; VBs: TNNetVolume; pFP16: boolean = false): integer;
var
  NeededCodes, NeededScales, NeededResult: csize_t;
  err: integer;
begin
  UnprepareForCompute();
  if not Assigned(FInt8Kernel) then
  begin
    ErrorProc('Error: PrepareForComputeInt8 - this TDotProductSharedKernel was ' +
      'built without a cai_dot_product_int8 handle.');
    PrepareForComputeInt8 := CL_INVALID_KERNEL;
    exit;
  end;
  FNumAs := NumAs;
  FNumBs := VBs.Size div pSize;
  FThreadCount := FNumAs * FNumBs;
  FSize := pSize;
  FGroupSizeA := 0;
  FGroupSizeB := 0;

  NeededCodes := FNumAs * FSize; // 1 byte per code
  NeededScales := FNumAs * csNeuralFloatSize;
  NeededResult := FNumAs * FNumBs * csNeuralFloatSize;

  FCodesBuffer := FDotProductKernel.CreateInputBuffer(NeededCodes);
  FScalesBuffer := FDotProductKernel.CreateInputBuffer(NeededScales);
  FResultBuffer := FDotProductKernel.CreateOutputBuffer(NeededResult);
  FCapCodes := NeededCodes;
  FCapScales := NeededScales;
  FCapResult := NeededResult;

  PrepareFP16BOperandBuffer(pFP16);

  // One-time blocking uploads: the codes/scales never change afterwards
  // (quantized layers are inference-only) and the caller's staging arrays
  // may be freed as soon as this returns.
  err := FDotProductKernel.WriteBuffer(FCodesBuffer, NeededCodes, pCodes, CL_TRUE);
  err := err or FDotProductKernel.WriteBuffer(FScalesBuffer, NeededScales,
    pScales, CL_TRUE);
  if (err <> CL_SUCCESS) then
    ErrorProc('Error: PrepareForComputeInt8 - failed uploading codes/scales: '
      + IntToStr(err));

  FPreviousComputeTime := 0;
  FInt8Ready := (err = CL_SUCCESS);
  PrepareForComputeInt8 := err;
end;

function TDotProductSharedKernel.PrepareForComputeInt4(pPacked,
  pBlockScales: Pointer; NumAs, pSize: longint; VBs: TNNetVolume;
  pHalfScales: boolean; pFP16: boolean): integer;
var
  NeededPacked, NeededBlockScales, NeededScales, NeededResult: csize_t;
  UnitScales: TNNetVolume;
  err: integer;
  BlockCount: longint;
  StagingScales: cl_mem;
  NarrowKernel: cl_kernel;
begin
  UnprepareForCompute();
  if not Assigned(FInt8Kernel) then
  begin
    ErrorProc('Error: PrepareForComputeInt4 - this TDotProductSharedKernel was ' +
      'built without a cai_dot_product_int8 handle.');
    PrepareForComputeInt4 := CL_INVALID_KERNEL;
    exit;
  end;
  if (pSize mod 32) <> 0 then
  begin
    ErrorProc('Error: PrepareForComputeInt4 - row size ' + IntToStr(pSize) +
      ' is not a multiple of the Q4_0 block size 32.');
    PrepareForComputeInt4 := CL_INVALID_VALUE;
    exit;
  end;
  FNumAs := NumAs;
  FNumBs := VBs.Size div pSize;
  FThreadCount := FNumAs * FNumBs;
  FSize := pSize;
  FGroupSizeA := 0;
  FGroupSizeB := 0;

  PrepareFP16BOperandBuffer(pFP16);

  BlockCount := FNumAs * (FSize div 32);
  FHalfBlockScales := pHalfScales and
    BlockScalesExactInHalf(pBlockScales, BlockCount);
  // A device that rejects the half-scale kernel keeps the FP32 block scales.
  if FHalfBlockScales and (not PrepareInt4SplitKKernel()) then
    FHalfBlockScales := false;
  NeededPacked := csize_t(FNumAs) * (FSize div 2);
  NeededBlockScales := csize_t(BlockCount) * csNeuralFloatSize;
  NeededScales := FNumAs * csNeuralFloatSize;
  NeededResult := FNumAs * FNumBs * csNeuralFloatSize;

  FCodesBuffer := FDotProductKernel.CreateInputBuffer(NeededPacked);
  if FHalfBlockScales then
  begin
    // FP32 staging copy; cai_f32_to_half writes the resident half buffer.
    StagingScales := FDotProductKernel.CreateInputBuffer(NeededBlockScales);
    NeededBlockScales := csize_t(BlockCount) * csHalfSize;
    FBlockScalesBuffer := FDotProductKernel.CreateBuffer(NeededBlockScales);
  end
  else
  begin
    StagingScales := nil;
    FBlockScalesBuffer := FDotProductKernel.CreateInputBuffer(NeededBlockScales);
  end;
  FScalesBuffer := FDotProductKernel.CreateInputBuffer(NeededScales);
  FResultBuffer := FDotProductKernel.CreateOutputBuffer(NeededResult);
  FCapCodes := NeededPacked;
  FCapBlockScales := NeededBlockScales;
  FCapScales := NeededScales;
  FCapResult := NeededResult;

  // The block scales are folded into the partials by pass 1, so the per-row
  // scale the shared reduce pass applies is 1.
  UnitScales := TNNetVolume.Create(FNumAs, 1, 1, 1);
  err := FDotProductKernel.WriteBuffer(FCodesBuffer, NeededPacked, pPacked, CL_TRUE);
  if FHalfBlockScales then
  begin
    err := err or FDotProductKernel.WriteBuffer(StagingScales,
      csize_t(BlockCount) * csNeuralFloatSize, pBlockScales, CL_TRUE);
    NarrowKernel := FInt8Kernel.CreateKernel('cai_f32_to_half');
    if Assigned(NarrowKernel) then
    begin
      if err = CL_SUCCESS then
        err := FDotProductKernel.RunF32ToHalf(NarrowKernel, StagingScales,
          FBlockScalesBuffer, BlockCount);
      // A borrower may ride another queue, so the narrowing completes here,
      // as the blocking writes do.
      err := err or FDotProductKernel.Finish();
      clReleaseKernel(NarrowKernel);
    end
    else err := CL_INVALID_KERNEL;
    clReleaseMemObject(StagingScales);
  end
  else
    err := err or FDotProductKernel.WriteBuffer(FBlockScalesBuffer,
      NeededBlockScales, pBlockScales, CL_TRUE);
  err := err or FDotProductKernel.WriteBuffer(FScalesBuffer, NeededScales,
    UnitScales.DataPtr, CL_TRUE);
  UnitScales.Free;
  if (err <> CL_SUCCESS) then
    ErrorProc('Error: PrepareForComputeInt4 - failed uploading codes/scales: '
      + IntToStr(err));

  FPreviousComputeTime := 0;
  FInt4Ready := (err = CL_SUCCESS);
  PrepareForComputeInt4 := err;
end;

// Owner's PrepareForComputeInt8/Int4 uploaded its codes with blocking writes,
// so they are complete before this instance's first launch even when the two
// ride different command queues. OpenCL refcounts the shared buffers: either
// instance may be unprepared or freed first. Coded by Claude (AI).
function TDotProductSharedKernel.PrepareForComputeBorrowingCodes(
  Owner: TDotProductSharedKernel; VBs: TNNetVolume;
  pFP16: boolean = false): boolean;
var
  NeededResult: csize_t;
begin
  Result := false;
  UnprepareForCompute();
  if (not Assigned(Owner)) or (Owner = Self) then exit;
  if not (Owner.FInt8Ready or Owner.FInt4Ready) then exit;
  if not Assigned(FInt8Kernel) then exit;
  if Owner.FDotProductKernel.Context <> FDotProductKernel.Context then exit;
  if (Owner.FSize <= 0) or (VBs.Size = 0) or
    ((VBs.Size mod Owner.FSize) <> 0) then exit;
  FNumAs := Owner.FNumAs;
  FSize := Owner.FSize;
  FNumBs := VBs.Size div FSize;
  FThreadCount := FNumAs * FNumBs;
  FGroupSizeA := 0;
  FGroupSizeB := 0;

  RetainCodesOf(Owner);

  NeededResult := FNumAs * FNumBs * csNeuralFloatSize;
  FResultBuffer := FDotProductKernel.CreateOutputBuffer(NeededResult);
  FCapResult := NeededResult;
  PrepareFP16BOperandBuffer(pFP16);
  // Owner's block scale format can need a kernel this B format does not have.
  if Owner.FInt4Ready and (not PrepareInt4SplitKKernel()) then
  begin
    UnprepareForCompute();
    exit;
  end;
  FPreviousComputeTime := 0;
  FInt8Ready := Owner.FInt8Ready;
  FInt4Ready := Owner.FInt4Ready;
  Result := true;
end;

// Both instances must have been armed in one OpenCL context; refcounting
// lets either be unprepared or freed first. Coded by Claude (AI).
function TDotProductSharedKernel.PrepareForComputeBorrowingWeights(
  Owner: TDotProductSharedKernel; pNumBs, pSize: longint;
  pFP16: boolean): boolean;
begin
  Result := false;
  if (not Assigned(Owner)) or (Owner = Self) or FHostInput or
    Owner.FHostInput or Owner.FInt8Ready or Owner.FInt4Ready or
    (not Assigned(Owner.FInputBufferAs)) or (Owner.FSize <> pSize) or
    (pNumBs <= 0) or
    (Owner.FDotProductKernel.Context <> FDotProductKernel.Context) then exit;
  UnprepareForCompute();
  FNumAs := Owner.FNumAs;
  FNumBs := pNumBs;
  FSize := pSize;
  FThreadCount := FNumAs * FNumBs;
  FGroupSizeA := 0;
  FGroupSizeB := 0;
  clRetainMemObject(Owner.FInputBufferAs);
  FInputBufferAs := Owner.FInputBufferAs;
  FCapAs := Owner.FCapAs;
  FWeightsBorrowed := true;
  if Assigned(Owner.FBiasBuffer) then
  begin
    clRetainMemObject(Owner.FBiasBuffer);
    FBiasBuffer := Owner.FBiasBuffer;
    FCapBias := Owner.FCapBias;
    FBiasBorrowed := true;
  end;
  FResultBuffer := FDotProductKernel.CreateOutputBuffer(
    FNumAs * FNumBs * csNeuralFloatSize);
  if pFP16 then PrepareFP16BOperandBuffer(true);
  FPreviousComputeTime := 0;
  Result := true;
end;

// The bias goes first: the in-order queue has it written once the blocking
// A upload returns.
function TDotProductSharedKernel.UploadResidentWeights(
  VAs, VBias: TNNetVolume): boolean;
begin
  Result := BeginResidentWeightUpload(VAs.Size, VBias) and
    (FDotProductKernel.WriteBuffer(FInputBufferAs, VAs, CL_TRUE) = CL_SUCCESS);
end;

function TDotProductSharedKernel.BeginResidentWeightUpload(
  ElementCount: integer; VBias: TNNetVolume): boolean;
var
  err: integer;
begin
  Result := false;
  if (not Assigned(FInputBufferAs)) or FWeightsBorrowed or FInt8Ready or
    FInt4Ready or (ElementCount <> FNumAs * FSize) then exit;
  err := CL_SUCCESS;
  PrepareBiasOperand(VBias, {NewVBias=}true, err);
  FUpsampleFoldStale := true;
  Result := err = CL_SUCCESS;
end;

function TDotProductSharedKernel.UploadResidentWeightRange(FirstElement,
  ElementCount: integer; Source: Pointer): boolean;
begin
  Result := FDotProductKernel.WriteBufferAt(FInputBufferAs,
    csize_t(FirstElement) * csNeuralFloatSize,
    csize_t(ElementCount) * csNeuralFloatSize, Source, CL_TRUE) = CL_SUCCESS;
end;

function TDotProductSharedKernel.DownloadResidentWeights(
  VAs: TNNetVolume): boolean;
begin
  Result := Assigned(FInputBufferAs) and (not FInt8Ready) and
    (not FInt4Ready) and (VAs.Size = FNumAs * FSize) and
    (FDotProductKernel.ReadBuffer(FInputBufferAs, VAs, CL_TRUE) = CL_SUCCESS);
end;

function TDotProductSharedKernel.CanBorrowCodesKeepingBuffers(
  Owner: TDotProductSharedKernel): boolean;
begin
  Result := Assigned(Owner) and (Owner <> Self) and
    (FInt8Ready or FInt4Ready) and
    (Owner.FInt8Ready = FInt8Ready) and (Owner.FInt4Ready = FInt4Ready) and
    (Owner.FNumAs = FNumAs) and (Owner.FSize = FSize) and
    Assigned(Owner.FCodesBuffer) and Assigned(Owner.FScalesBuffer) and
    ((not FInt4Ready) or Assigned(Owner.FBlockScalesBuffer)) and
    (Owner.FHalfBlockScales = FHalfBlockScales) and
    (Owner.FDotProductKernel.Context = FDotProductKernel.Context);
end;

// Launches already enqueued keep the buffers they were given: OpenCL defers a
// buffer's release until the commands using it finish. Coded by Claude (AI).
function TDotProductSharedKernel.BorrowCodesKeepingBuffers(
  Owner: TDotProductSharedKernel): boolean;
var
  OldCodes, OldScales, OldBlockScales: cl_mem;
begin
  Result := CanBorrowCodesKeepingBuffers(Owner);
  if not Result then exit;
  // Retain before release: Owner's buffers may already be the current ones.
  OldCodes := FCodesBuffer;
  OldScales := FScalesBuffer;
  OldBlockScales := FBlockScalesBuffer;
  RetainCodesOf(Owner);
  clReleaseMemObject(OldCodes);
  clReleaseMemObject(OldScales);
  if Assigned(OldBlockScales) then clReleaseMemObject(OldBlockScales);
  // A released handle value can be reused by a later buffer, so the cached
  // split-K and single-pass bindings are dropped rather than compared.
  FSplitKArgsBound := false;
  FSinglePassArgsBound := false;
  if Assigned(FTiledKernel) and (BindTiledCodesArgs() <> CL_SUCCESS) then
  begin
    // PrepareTiled binds fresh handles to the new buffers on the next launch.
    ReleaseTiledKernels();
  end;
end;

procedure TDotProductSharedKernel.RetainCodesOf(Owner: TDotProductSharedKernel);
begin
  clRetainMemObject(Owner.FCodesBuffer);
  FCodesBuffer := Owner.FCodesBuffer;
  FCapCodes := Owner.FCapCodes;
  clRetainMemObject(Owner.FScalesBuffer);
  FScalesBuffer := Owner.FScalesBuffer;
  FCapScales := Owner.FCapScales;
  if Assigned(Owner.FBlockScalesBuffer) then
  begin
    clRetainMemObject(Owner.FBlockScalesBuffer);
    FCapBlockScales := Owner.FCapBlockScales;
  end
  else FCapBlockScales := 0;
  FBlockScalesBuffer := Owner.FBlockScalesBuffer;
  FHalfBlockScales := Owner.FHalfBlockScales;
  FCodesBorrowed := true;
end;

function TDotProductSharedKernel.BindTiledCodesArgs(): integer;

  // pScalesPos < 0: the kernel takes no row scales.
  function BindOne(pKernel: cl_kernel; pScalesPos, pBlockScalesPos: integer): integer;
  begin
    Result := CL_SUCCESS;
    if not Assigned(pKernel) then exit;
    Result := clSetKernelArg(pKernel, 4, csCLMemSize, @FCodesBuffer);
    if pScalesPos >= 0 then
      Result := Result or clSetKernelArg(pKernel, pScalesPos, csCLMemSize,
        @FScalesBuffer);
    if FInt4Ready then
      Result := Result or clSetKernelArg(pKernel, pBlockScalesPos, csCLMemSize,
        @FBlockScalesBuffer);
  end;

begin
  Result := BindOne(FTiledKernel, 9, 10) or BindOne(FTiledBlockKernel, 9, 10) or
    BindOne(FTiledSplitKKernel, -1, 7);
  if Assigned(FTiledMergeKernel) then
    Result := Result or clSetKernelArg(FTiledMergeKernel, 8, csCLMemSize,
      @FScalesBuffer);
end;

function TDotProductSharedKernel.BindTiledFixedArgs(pKernel: cl_kernel): integer;
begin
  Result := clSetKernelArg(pKernel, 0, csLongintSize, @FNumAs);
  Result := Result or clSetKernelArg(pKernel, 1, csLongintSize, @FNumBs);
  Result := Result or clSetKernelArg(pKernel, 2, csLongintSize, @FSize);
  Result := Result or clSetKernelArg(pKernel, 6, csCLMemSize, @FResultBuffer);
end;

procedure TDotProductSharedKernel.ReleaseTiledKernels();
begin
  if Assigned(FTiledKernel) then clReleaseKernel(FTiledKernel);
  if Assigned(FTiledBlockKernel) then clReleaseKernel(FTiledBlockKernel);
  if Assigned(FTiledSplitKKernel) then clReleaseKernel(FTiledSplitKKernel);
  if Assigned(FTiledMergeKernel) then clReleaseKernel(FTiledMergeKernel);
  FTiledKernel := nil;
  FTiledBlockKernel := nil;
  FTiledSplitKKernel := nil;
  FTiledMergeKernel := nil;
end;

procedure TDotProductSharedKernel.RefreshResidentBias(VBias: TNNetVolume);
var
  err: integer;
begin
  if (VBias = nil) or (FBiasBuffer = nil) then exit;
  err := CL_SUCCESS;
  PrepareBiasOperand(VBias, {NewVBias=}true, err);
  if err <> CL_SUCCESS then
    ErrorProc('Error: TDotProductSharedKernel.RefreshResidentBias - failed ' +
      'uploading the bias: ' + IntToStr(err));
end;

const
  /// Work-items per compute unit the int8 launch aims for before it stops
  /// splitting. Enough to cover memory latency without cutting rows so thin
  /// that the reduce pass and the extra round trip dominate.
  csInt8SplitKThreadsPerUnit = 1024;
  /// Never cut a row into slabs shorter than this: below it the per-work-item
  /// setup outweighs the reduction work.
  csInt8SplitKMinSlab = 128;
  csInt8SplitKMaxSplits = 64;
  /// Int4 pass 1 moves half the bytes per multiply-accumulate of the int8
  /// pass, so its split sizing may want more work-items in flight.
  csInt4SplitKThreadsPerUnit = 1024;
  csInt4SplitKMinSlab = 128;
  csInt4SplitKMaxSplits = 64;
  /// Split-row SDPA decode: pass 1 aims for this many work-groups per compute
  /// unit, never cuts a chunk below MinChunkRows cache rows, and never splits
  /// a (KV head, token row) into more than MaxSplits chunks, because each
  /// chunk costs a partial state the merge pass has to read.
  csFusedSDPAGroupsPerUnit = 4;
  csFusedSDPAMinChunkRows = 64;
  csFusedSDPAMaxSplits = 64;
  /// Pass 3 walks a chunk's rows serially per lane, so this bounds that chain
  /// when a wide prefill window would otherwise get a few very long chunks.
  csFusedSDPAMaxChunkRows = 512;
  /// Flash SDPA (TNNetFusedSDPA): a causal step of at least FlashMinTokens rows
  /// takes the flash kernel (one decode token keeps the split decode), and its
  /// key splits are at least MinSplitKeys keys.
  csFusedSDPAFlashMinTokens = 2;
  csFusedSDPAFlashMinSplitKeys = 256;

var
  vFusedSDPAFlashOverridesLoaded: boolean = false;
  vFusedSDPAFlashMinTokens: integer = csFusedSDPAFlashMinTokens;
  vFusedSDPAFlashMinSplitKeys: integer = csFusedSDPAFlashMinSplitKeys;
  vInt4SplitKOverridesLoaded: boolean = false;
  vInt4SplitKThreadsPerUnit: integer = csInt4SplitKThreadsPerUnit;
  vInt4SplitKMinSlab: integer = csInt4SplitKMinSlab;
  vInt4SplitKMaxSplits: integer = csInt4SplitKMaxSplits;
  vFusedSDPASplitOverridesLoaded: boolean = false;
  vFusedSDPAGroupsPerUnit: integer = csFusedSDPAGroupsPerUnit;
  vFusedSDPAMinChunkRows: integer = csFusedSDPAMinChunkRows;
  vFusedSDPAMaxSplits: integer = csFusedSDPAMaxSplits;
  vFusedSDPAMaxChunkRows: integer = csFusedSDPAMaxChunkRows;

// Replaces pValue with the environment variable pName when it holds a
// positive integer; otherwise leaves it alone.
procedure ReadPositiveIntOverride(const pName: string; var pValue: integer);
var
  EnvValue: string;
  Parsed: integer;
begin
  EnvValue := GetEnvironmentVariable(pName);
  if (EnvValue <> '') and TryStrToInt(EnvValue, Parsed) and (Parsed > 0) then
    pValue := Parsed;
end;

// Reads the NEURAL_INT4_SPLITK_THREADS / _MINSLAB / _MAXSPLITS environment
// overrides once, so a split-sizing sweep needs no rebuild per point.
procedure LoadInt4SplitKOverrides();
begin
  if vInt4SplitKOverridesLoaded then exit;
  vInt4SplitKOverridesLoaded := true;
  ReadPositiveIntOverride('NEURAL_INT4_SPLITK_THREADS', vInt4SplitKThreadsPerUnit);
  ReadPositiveIntOverride('NEURAL_INT4_SPLITK_MINSLAB', vInt4SplitKMinSlab);
  ReadPositiveIntOverride('NEURAL_INT4_SPLITK_MAXSPLITS', vInt4SplitKMaxSplits);
end;

procedure FusedSDPASplitSizing(out GroupsPerUnit, MinChunkRows, MaxSplits,
  MaxChunkRows: integer);
begin
  if not vFusedSDPASplitOverridesLoaded then
  begin
    vFusedSDPASplitOverridesLoaded := true;
    ReadPositiveIntOverride('NEURAL_SDPA_GROUPS_PER_UNIT', vFusedSDPAGroupsPerUnit);
    ReadPositiveIntOverride('NEURAL_SDPA_MIN_CHUNK_ROWS', vFusedSDPAMinChunkRows);
    ReadPositiveIntOverride('NEURAL_SDPA_MAX_SPLITS', vFusedSDPAMaxSplits);
    ReadPositiveIntOverride('NEURAL_SDPA_MAX_CHUNK_ROWS', vFusedSDPAMaxChunkRows);
  end;
  GroupsPerUnit := vFusedSDPAGroupsPerUnit;
  MinChunkRows := vFusedSDPAMinChunkRows;
  MaxSplits := vFusedSDPAMaxSplits;
  MaxChunkRows := vFusedSDPAMaxChunkRows;
end;

procedure FusedSDPAFlashSizing(out MinTokens, MinSplitKeys: integer);
begin
  if not vFusedSDPAFlashOverridesLoaded then
  begin
    vFusedSDPAFlashOverridesLoaded := true;
    ReadPositiveIntOverride('NEURAL_SDPA_FLASH_MIN_TOKENS',
      vFusedSDPAFlashMinTokens);
    ReadPositiveIntOverride('NEURAL_SDPA_FLASH_MIN_SPLIT_KEYS',
      vFusedSDPAFlashMinSplitKeys);
  end;
  MinTokens := vFusedSDPAFlashMinTokens;
  MinSplitKeys := vFusedSDPAFlashMinSplitKeys;
end;

var
  vTiledGemmMinColumnsLoaded: boolean = false;
  vTiledGemmMinColumns: integer = csTiledGemmMinColumns;

function TiledGemmMinColumns(): integer;
var
  EnvValue: string;
  Parsed: integer;
begin
  if not vTiledGemmMinColumnsLoaded then
  begin
    vTiledGemmMinColumnsLoaded := true;
    EnvValue := GetEnvironmentVariable('NEURAL_TILED_GEMM_MINCOLS');
    if (EnvValue <> '') and TryStrToInt(EnvValue, Parsed) and (Parsed >= 0) then
      vTiledGemmMinColumns := Parsed;
  end;
  Result := vTiledGemmMinColumns;
end;

procedure SetTiledGemmMinColumns(pValue: integer);
begin
  vTiledGemmMinColumnsLoaded := true;
  vTiledGemmMinColumns := pValue;
end;

var
  vGatedDeltaNetSlabsLoaded: boolean = false;
  vGatedDeltaNetSlabs: integer = 0;

function GatedDeltaNetSlabs(): integer;
var
  EnvValue: string;
  Parsed: integer;
begin
  if not vGatedDeltaNetSlabsLoaded then
  begin
    vGatedDeltaNetSlabsLoaded := true;
    EnvValue := GetEnvironmentVariable('NEURAL_GDN_SLABS');
    if (EnvValue <> '') and TryStrToInt(EnvValue, Parsed) and (Parsed >= 0) then
      vGatedDeltaNetSlabs := Parsed;
  end;
  Result := vGatedDeltaNetSlabs;
end;

procedure SetGatedDeltaNetSlabs(pValue: integer);
begin
  vGatedDeltaNetSlabsLoaded := true;
  vGatedDeltaNetSlabs := pValue;
end;

var
  vOpenCLFuseResidualLoaded: boolean = false;
  vOpenCLFuseResidual: boolean = true;

function OpenCLFuseResidual(): boolean;
begin
  if not vOpenCLFuseResidualLoaded then
  begin
    vOpenCLFuseResidualLoaded := true;
    vOpenCLFuseResidual :=
      GetEnvironmentVariable('NEURAL_OPENCL_FUSE_RESIDUAL') <> '0';
  end;
  Result := vOpenCLFuseResidual;
end;

procedure SetOpenCLFuseResidual(pValue: boolean);
begin
  vOpenCLFuseResidualLoaded := true;
  vOpenCLFuseResidual := pValue;
end;

var
  vTiledGemmCodesGridLoaded: boolean = false;
  vTiledGemmCodesGrid: TTiledGemmCodesGrid = tgcAuto;

function TiledGemmCodesGrid(): TTiledGemmCodesGrid;
var
  EnvValue: string;
begin
  if not vTiledGemmCodesGridLoaded then
  begin
    vTiledGemmCodesGridLoaded := true;
    EnvValue := LowerCase(GetEnvironmentVariable('NEURAL_TILED_GEMM_GRID'));
    if EnvValue = 'large' then vTiledGemmCodesGrid := tgcLarge
    else if EnvValue = 'block' then vTiledGemmCodesGrid := tgcBlock;
  end;
  Result := vTiledGemmCodesGrid;
end;

function AutoTiledGemmCodesGrid(pNumAs, pNumBs, pComputeUnits: integer;
  pHasBlock: boolean): TTiledGemmCodesGrid;
var
  BlockTiles, BlockColTiles, MinTiles: int64;
begin
  // Block when its grid still gives every compute unit
  // csTiledGemmCodesMinGroupsPerUnit work-groups, with one full column tile
  // and at most 20% zero-padded columns over its column tiles (129..204
  // columns would multiply up to 2x the FMAs); else large.
  MinTiles := int64(csTiledGemmCodesMinGroupsPerUnit) * pComputeUnits;
  BlockColTiles := (pNumBs + csTiledGemmBlockCols - 1) div csTiledGemmBlockCols;
  BlockTiles := ((pNumAs + csTiledGemmBlockRows - 1) div csTiledGemmBlockRows) *
    BlockColTiles;
  if pHasBlock and (pNumBs >= csTiledGemmBlockCols) and
    (BlockColTiles * csTiledGemmBlockCols * 4 <= int64(pNumBs) * 5) and
    (BlockTiles >= MinTiles) then Result := tgcBlock
  else Result := tgcLarge;
end;

procedure SetTiledGemmCodesGrid(pValue: TTiledGemmCodesGrid);
begin
  vTiledGemmCodesGridLoaded := true;
  vTiledGemmCodesGrid := pValue;
end;

var
  vTiledGemmSplitKLoaded: boolean = false;
  vTiledGemmSplitK: integer = csTiledGemmSplitKAuto;

function TiledGemmSplitK(): integer;
var
  EnvValue: string;
  Parsed: integer;
begin
  if not vTiledGemmSplitKLoaded then
  begin
    EnvValue := GetEnvironmentVariable('NEURAL_TILED_GEMM_SPLITK');
    if (EnvValue <> '') and TryStrToInt(EnvValue, Parsed) and (Parsed >= 0) then
      vTiledGemmSplitK := Parsed;
    vTiledGemmSplitKLoaded := true;
  end;
  Result := vTiledGemmSplitK;
end;

procedure SetTiledGemmSplitK(pValue: integer);
begin
  vTiledGemmSplitKLoaded := true;
  vTiledGemmSplitK := pValue;
end;

function TiledGemmStepsPerSplit(pSize, pSplits: integer): integer;
var
  TotalSteps: integer;
begin
  TotalSteps := (pSize + csTiledGemmKStep - 1) div csTiledGemmKStep;
  if pSplits < 1 then pSplits := 1;
  Result := (TotalSteps + pSplits - 1) div pSplits;
end;

function FitTiledGemmSplitCount(pSize, pSplits: integer): integer;
var
  TotalSteps, StepsPerSplit: integer;
begin
  Result := 1;
  TotalSteps := (pSize + csTiledGemmKStep - 1) div csTiledGemmKStep;
  if (pSplits <= 1) or (TotalSteps <= 1) then exit;
  if pSplits > TotalSteps then pSplits := TotalSteps;
  StepsPerSplit := (TotalSteps + pSplits - 1) div pSplits;
  Result := (TotalSteps + StepsPerSplit - 1) div StepsPerSplit;
end;

function AutoTiledGemmSplitCount(pNumAs, pNumBs, pSize,
  pComputeUnits: integer): integer;
var
  Tiles, TargetGroups, MaxSplits: int64;
begin
  // The large grid launches Tiles work-groups, each walking all of K. Below
  // csTiledGemmCodesMinGroupsPerUnit per compute unit, K is cut until tiles x
  // splits reaches csTiledGemmSplitKGroupsPerUnit per unit, with at least
  // csTiledGemmSplitKMinSteps K-steps per split, at most
  // csTiledGemmSplitKMaxSplits splits, and partial bytes (rows x columns x
  // splits x 4) at most the int8 weight bytes (rows x K).
  Result := 1;
  if (pNumAs < 1) or (pNumBs < 1) or (pSize < 1) or (pComputeUnits < 1) then exit;
  Tiles := int64((pNumAs + csTiledGemmCodesRowsPerTile - 1) div
    csTiledGemmCodesRowsPerTile) *
    ((pNumBs + csTiledGemmCols - 1) div csTiledGemmCols);
  if Tiles >= int64(csTiledGemmCodesMinGroupsPerUnit) * pComputeUnits then exit;
  MaxSplits := ((pSize + csTiledGemmKStep - 1) div csTiledGemmKStep) div
    csTiledGemmSplitKMinSteps;
  if MaxSplits > csTiledGemmSplitKMaxSplits then
    MaxSplits := csTiledGemmSplitKMaxSplits;
  if MaxSplits > pSize div (4 * int64(pNumBs)) then
    MaxSplits := pSize div (4 * int64(pNumBs));
  if MaxSplits < 2 then exit;
  TargetGroups := int64(csTiledGemmSplitKGroupsPerUnit) * pComputeUnits;
  Result := FitTiledGemmSplitCount(pSize,
    integer(Min(MaxSplits, (TargetGroups + Tiles - 1) div Tiles)));
end;

var
  vOpenCLImplicitConvLoaded: boolean = false;
  vOpenCLImplicitConv: boolean = true;

function OpenCLImplicitConvEnabled(): boolean;
begin
  if not vOpenCLImplicitConvLoaded then
  begin
    vOpenCLImplicitConvLoaded := true;
    vOpenCLImplicitConv :=
      GetEnvironmentVariable('NEURAL_OPENCL_IMPLICIT_CONV') <> '0';
  end;
  Result := vOpenCLImplicitConv;
end;

procedure SetOpenCLImplicitConv(pValue: boolean);
begin
  vOpenCLImplicitConvLoaded := true;
  vOpenCLImplicitConv := pValue;
end;

var
  vInt4HalfBlockScalesLoaded: boolean = false;
  vInt4HalfBlockScales: boolean = true;

function Int4HalfBlockScales(): boolean;
begin
  if not vInt4HalfBlockScalesLoaded then
  begin
    vInt4HalfBlockScalesLoaded := true;
    vInt4HalfBlockScales :=
      GetEnvironmentVariable('NEURAL_INT4_HALF_SCALES') <> '0';
  end;
  Result := vInt4HalfBlockScales;
end;

procedure SetInt4HalfBlockScales(pValue: boolean);
begin
  vInt4HalfBlockScalesLoaded := true;
  vInt4HalfBlockScales := pValue;
end;

// Half normals: FP32 biased exponent 113..142 (2^-14 .. 2^15) and the 13
// mantissa bits a half lacks all zero. Coded by Claude (AI).
function BlockScalesExactInHalf(pScales: Pointer; pCount: longint): boolean;
var
  Bits: PLongWord;
  Magnitude, Exponent: LongWord;
  ScalePos: longint;
begin
  Result := false;
  Bits := PLongWord(pScales);
  for ScalePos := 0 to pCount - 1 do
  begin
    Magnitude := Bits[ScalePos] and $7FFFFFFF;
    if Magnitude <> 0 then
    begin
      Exponent := Magnitude shr 23;
      if (Exponent < 113) or (Exponent > 142) or
        ((Magnitude and $1FFF) <> 0) then exit;
    end;
  end;
  Result := true;
end;

const
  // Launches a queue owner keeps before it waits for them and reads them.
  csOpenCLProfiledEventRing = 4096;
  csOpenCLKernelProfileMaxNames = 512;

var
  vOpenCLEventProfilingLoaded: boolean = false;
  vOpenCLEventProfiling: boolean = false;
  // Guards the kernel table, every queue owner's stored events and
  // vOpenCLProfiledQueueOwners.
  vOpenCLKernelProfileLock: TRTLCriticalSection;
  vOpenCLKernelProfile: array[0..csOpenCLKernelProfileMaxNames - 1] of
    TOpenCLKernelProfile;
  vOpenCLKernelProfileCount: integer = 0;
  // The TEasyOpenCL instances that hold a ring of stored events.
  vOpenCLProfiledQueueOwners: TList = nil;

const
  // Error lines printed until csOpenCLErrorPause passes without an error: each
  // layer of a net prints its own once OpenCL memory runs out.
  csOpenCLErrorLines = 10;
  csOpenCLErrorPause = 2 / SecsPerDay;

var
  // Failed calls counted by CountOpenCLFailure (OpenCLFailureCount).
  vOpenCLFailureCount: longint = 0;
  // PrintOpenCLError's error lines since the last pause, and the last one's time.
  vOpenCLErrorLines: integer = 0;
  vOpenCLErrorTime: TDateTime = 0;
  vOpenCLErrorLock: TRTLCriticalSection;

// The default ErrorProc of the classes of this unit.
procedure PrintOpenCLError(const S: string);
var
  ErrorTime: TDateTime;
begin
  ErrorTime := Now();
  EnterCriticalSection(vOpenCLErrorLock);
  try
    if ErrorTime > vOpenCLErrorTime + csOpenCLErrorPause then
      vOpenCLErrorLines := 0;
    vOpenCLErrorTime := ErrorTime;
    Inc(vOpenCLErrorLines);
    if vOpenCLErrorLines <= csOpenCLErrorLines then WriteLn(S)
    else if vOpenCLErrorLines = csOpenCLErrorLines + 1 then
      WriteLn('More OpenCL errors follow; they are not printed.');
  finally
    LeaveCriticalSection(vOpenCLErrorLock);
  end;
end;

procedure TEasyOpenCL.PrintError(const S: string);
begin
  PrintOpenCLError(S);
end;

procedure TDotProductSharedKernel.PrintError(const S: string);
begin
  PrintOpenCLError(S);
end;

function OpenCLFailureCount(): integer;
begin
  Result := {$IFDEF FPC}InterLockedExchangeAdd{$ELSE}AtomicIncrement{$ENDIF}(
    vOpenCLFailureCount, 0);
end;

procedure CountOpenCLFailure();
begin
  {$IFDEF FPC}InterLockedIncrement{$ELSE}AtomicIncrement{$ENDIF}(
    vOpenCLFailureCount);
end;

function OpenCLEventProfiling(): boolean;
begin
  if not vOpenCLEventProfilingLoaded then
  begin
    vOpenCLEventProfilingLoaded := true;
    vOpenCLEventProfiling :=
      GetEnvironmentVariable('NEURAL_OPENCL_EVENT_PROFILE') = '1';
  end;
  Result := vOpenCLEventProfiling;
end;

procedure SetOpenCLEventProfiling(pValue: boolean);
begin
  vOpenCLEventProfilingLoaded := true;
  vOpenCLEventProfiling := pValue;
end;

// Caller holds vOpenCLKernelProfileLock.
procedure AddOpenCLKernelProfile(const KernelName: string;
  ExecutionNs, WaitNs: Int64);
var
  NamePos: integer;
begin
  NamePos := 0;
  while (NamePos < vOpenCLKernelProfileCount) and
    (vOpenCLKernelProfile[NamePos].KernelName <> KernelName) do Inc(NamePos);
  if NamePos = vOpenCLKernelProfileCount then
  begin
    if NamePos >= csOpenCLKernelProfileMaxNames then exit;
    vOpenCLKernelProfile[NamePos].KernelName := KernelName;
    vOpenCLKernelProfile[NamePos].LaunchCount := 0;
    vOpenCLKernelProfile[NamePos].ExecutionNs := 0;
    vOpenCLKernelProfile[NamePos].WaitNs := 0;
    Inc(vOpenCLKernelProfileCount);
  end;
  Inc(vOpenCLKernelProfile[NamePos].LaunchCount);
  Inc(vOpenCLKernelProfile[NamePos].ExecutionNs, ExecutionNs);
  Inc(vOpenCLKernelProfile[NamePos].WaitNs, WaitNs);
end;

// Caller holds vOpenCLKernelProfileLock.
procedure HarvestAllProfiledEvents();
var
  OwnerPos: integer;
begin
  for OwnerPos := 0 to vOpenCLProfiledQueueOwners.Count - 1 do
    TEasyOpenCL(vOpenCLProfiledQueueOwners[OwnerPos]).HarvestProfiledEvents();
end;

function OpenCLKernelProfileTable(): TOpenCLKernelProfileArray;
var
  NamePos, SortPos: integer;
  Swap: TOpenCLKernelProfile;
begin
  EnterCriticalSection(vOpenCLKernelProfileLock);
  try
    HarvestAllProfiledEvents();
    SetLength(Result, vOpenCLKernelProfileCount);
    for NamePos := 0 to vOpenCLKernelProfileCount - 1 do
      Result[NamePos] := vOpenCLKernelProfile[NamePos];
  finally
    LeaveCriticalSection(vOpenCLKernelProfileLock);
  end;
  for NamePos := 1 to High(Result) do
  begin
    SortPos := NamePos;
    while (SortPos > 0) and
      (Result[SortPos - 1].ExecutionNs < Result[SortPos].ExecutionNs) do
    begin
      Swap := Result[SortPos - 1];
      Result[SortPos - 1] := Result[SortPos];
      Result[SortPos] := Swap;
      Dec(SortPos);
    end;
  end;
end;

function OpenCLKernelProfileReport(PassCount: integer): string;
var
  Table: TOpenCLKernelProfileArray;
  Lines: TStringList;
  NamePos, NameWidth: integer;
  LaunchTotal, ExecutionNsTotal, WaitNsTotal: Int64;
  Row: string;
  Pct: double;
begin
  Result := '';
  Table := OpenCLKernelProfileTable();
  if Length(Table) = 0 then exit;
  if PassCount < 1 then PassCount := 1;
  NameWidth := 6;
  LaunchTotal := 0;
  ExecutionNsTotal := 0;
  WaitNsTotal := 0;
  for NamePos := 0 to High(Table) do
  begin
    NameWidth := Max(NameWidth, Length(Table[NamePos].KernelName));
    Inc(LaunchTotal, Table[NamePos].LaunchCount);
    Inc(ExecutionNsTotal, Table[NamePos].ExecutionNs);
    Inc(WaitNsTotal, Table[NamePos].WaitNs);
  end;
  Lines := TStringList.Create;
  try
    Lines.Add(Format('OpenCL kernels, event timing over %d pass(es): exec = ' +
      'END - START, wait = START - QUEUED.', [PassCount]));
    Row := Format('%-*s %9s %9s %11s %10s %11s %6s', [NameWidth, 'Kernel',
      'launches', 'per pass', 'exec ms', 'exec us/l', 'wait ms', 'exec %']);
    Lines.Add(Row);
    Lines.Add(StringOfChar('-', Length(Row)));
    for NamePos := 0 to High(Table) do
      with Table[NamePos] do
      begin
        Pct := 0;
        if ExecutionNsTotal > 0 then
          Pct := 100.0 * ExecutionNs / ExecutionNsTotal;
        Lines.Add(Format('%-*s %9d %9.1f %11.3f %10.2f %11.3f %6.1f',
          [NameWidth, KernelName, LaunchCount, LaunchCount / PassCount,
           ExecutionNs / 1e6, ExecutionNs / 1e3 / Max(1, LaunchCount),
           WaitNs / 1e6, Pct]));
      end;
    Lines.Add(StringOfChar('-', Length(Row)));
    Lines.Add(Format('%-*s %9d %9.1f %11.3f %10.2f %11.3f %6.1f',
      [NameWidth, 'TOTAL', LaunchTotal, LaunchTotal / PassCount,
       ExecutionNsTotal / 1e6, ExecutionNsTotal / 1e3 / Max(1, LaunchTotal),
       WaitNsTotal / 1e6, 100.0]));
    Lines.Add(Format('Kernel execution per pass: %.3f ms.',
      [ExecutionNsTotal / 1e6 / PassCount]));
    Result := Lines.Text;
  finally
    Lines.Free;
  end;
end;

procedure ClearOpenCLKernelProfile();
begin
  EnterCriticalSection(vOpenCLKernelProfileLock);
  try
    HarvestAllProfiledEvents();
    vOpenCLKernelProfileCount := 0;
  finally
    LeaveCriticalSection(vOpenCLKernelProfileLock);
  end;
end;

function TDotProductSharedKernel.ShouldUseTiledGemm(): boolean;
var
  MinColumns, MinLanes: integer;
begin
  MinColumns := TiledGemmMinColumns();
  if FInt8Ready or FInt4Ready
    then MinLanes := csTiledGemmCodesLanes
    else MinLanes := csTiledGemmLanes;
  Result := (MinColumns > 0) and (FNumBs >= MinColumns) and (FSize > 0) and
    (FDotProductKernel.DeviceMaxWorkGroupSize() >= MinLanes);
  // A code-kernel lane reads 4 rows starting at most at row FNumAs-4.
  if (FInt8Ready or FInt4Ready) and (FNumAs < csTiledGemmCodesRowsPerLane) then
    Result := false;
end;

// DeviceMaxComputeUnits is cached by TEasyOpenCL after its first query.
function TDotProductSharedKernel.SelectCodesGrid(): TTiledGemmCodesGrid;
begin
  Result := TiledGemmCodesGrid();
  if (Result = tgcLarge) or
    ((Result = tgcBlock) and Assigned(FTiledBlockKernel)) then exit;
  Result := AutoTiledGemmCodesGrid(FNumAs, FNumBs,
    FDotProductKernel.DeviceMaxComputeUnits(), Assigned(FTiledBlockKernel));
end;

function TDotProductSharedKernel.PrepareTiled(): boolean;
var
  err: integer;
  KernelName: string;
  CodesKernel: TNeuralKernel;
begin
  Result := Assigned(FTiledKernel);
  if Result or FTiledRejected then exit;
  FTiledRejected := true;
  if not (FInt8Ready or FInt4Ready) then
  begin
    FTiledKernel := CreateFP32WeightsKernel('cai_dot_product_tiled');
    if not Assigned(FTiledKernel) then exit;
    // Register use can cap the kernel below the device's work-group limit.
    if FDotProductKernel.KernelMaxWorkGroupSize(FTiledKernel) < csTiledGemmLanes then
    begin
      ReleaseTiledKernels();
      exit;
    end;
    FTiledRejected := false;
    Result := true;
    exit;
  end;
  KernelName := TiledCodesKernelName(CodesKernel);
  // The large grid is required: when registers cap it below its 128 lanes,
  // FTiledRejected keeps ComputeResidentCodes on the untiled kernels.
  FTiledKernel := CodesKernel.CreateKernel(KernelName);
  if (not Assigned(FTiledKernel)) or
    (FDotProductKernel.KernelMaxWorkGroupSize(FTiledKernel) <
      csTiledGemmCodesLanes) then
  begin
    ReleaseTiledKernels();
    exit;
  end;
  FTiledBlockKernel := CodesKernel.CreateKernel(KernelName + '_block');
  // Dropped when registers cap its work-group or its 32.5 KB of local memory
  // does not fit the device.
  if Assigned(FTiledBlockKernel) and
    ((FDotProductKernel.KernelMaxWorkGroupSize(FTiledBlockKernel) <
      csTiledGemmBlockLanes) or
    (FDotProductKernel.KernelLocalMemSize(FTiledBlockKernel) >
      FDotProductKernel.DeviceLocalMemSize())) then
  begin
    clReleaseKernel(FTiledBlockKernel);
    FTiledBlockKernel := nil;
  end;
  err := BindTiledFixedArgs(FTiledKernel);
  if Assigned(FTiledBlockKernel) then
    err := err or BindTiledFixedArgs(FTiledBlockKernel);
  err := err or BindTiledCodesArgs();
  if err <> CL_SUCCESS then
  begin
    ErrorProc('Error: TDotProductSharedKernel.PrepareTiled - failed setting ' +
      'the fixed tiled GEMM arguments: ' + IntToStr(err));
    ReleaseTiledKernels();
    exit;
  end;
  FTiledRejected := false;
  Result := true;
  // PrepareTiled runs inside the first compute call that takes the tiled
  // path; this grows the queue's scratch (clCreateBuffer) for this layer's
  // split there, as PrepareSplitK does for the untiled split-K.
  if SelectCodesGrid() = tgcLarge then PrepareTiledSplitK(SelectTiledSplitCount());
end;

function TDotProductSharedKernel.TiledCodesKernelName(
  out pCodesKernel: TNeuralKernel): string;
begin
  if FInt4Ready
    then Result := CodesKernelName('cai_dot_product_int4_tiled', pCodesKernel)
    else Result := CodesKernelName('cai_dot_product_int8_tiled', pCodesKernel);
end;

function TDotProductSharedKernel.CodesKernelName(const pBaseName: string;
  out pCodesKernel: TNeuralKernel): string;
begin
  Result := pBaseName;
  if FFP16Activations then
  begin
    Result := Result + '_h';
    pCodesKernel := FFP16Kernel;
  end
  else pCodesKernel := FInt8Kernel;
  // Set in the int4 mode only.
  if FHalfBlockScales then Result := Result + '_hs';
end;

function TDotProductSharedKernel.CreateFP32WeightsKernel(
  const pBaseName: string): cl_kernel;
begin
  if FFP16Activations
    then Result := FFP16Kernel.CreateKernel(pBaseName + '_h')
    else Result := FDotProductKernel.CreateKernel(pBaseName);
end;

// The partials live in one scratch buffer per command queue. On a private
// queue (one per layer) that buffer would be per layer too, so auto never
// splits there; a forced count still does.
function TDotProductSharedKernel.SelectTiledSplitCount(): integer;
begin
  Result := TiledGemmSplitK();
  if Result <> csTiledGemmSplitKAuto then
    Result := FitTiledGemmSplitCount(FSize, Result)
  else if FDotProductKernel.HasPrivateQueue() then
    Result := 1
  else
    Result := AutoTiledGemmSplitCount(FNumAs, FNumBs, FSize,
      FDotProductKernel.DeviceMaxComputeUnits());
end;

function TDotProductSharedKernel.PrepareTiledSplitK(pSplits: integer): boolean;
var
  err: integer;
  KernelName: string;
  CodesKernel: TNeuralKernel;
  NeededPartial: csize_t;
  Scratch: cl_mem;
  Generation: integer;
  BindPartial: boolean;
  NoResidual: longint;
  NilBuffer: cl_mem;

  // FTiledKernel and FTiledBlockKernel stay: the unsplit grids still run.
  procedure ReleaseSplitPair();
  begin
    if Assigned(FTiledSplitKKernel) then clReleaseKernel(FTiledSplitKKernel);
    if Assigned(FTiledMergeKernel) then clReleaseKernel(FTiledMergeKernel);
    FTiledSplitKKernel := nil;
    FTiledMergeKernel := nil;
  end;

begin
  Result := false;
  NoResidual := 0;
  NilBuffer := nil;
  // The kernels index the partials in int32.
  if FTiledSplitKRejected or (pSplits < 2) or (not Assigned(FTiledKernel)) or
    (int64(FNumAs) * FNumBs * pSplits >= High(longint)) then exit;
  BindPartial := false;
  if not Assigned(FTiledSplitKKernel) then
  begin
    FTiledSplitKRejected := true;
    KernelName := TiledCodesKernelName(CodesKernel) + '_splitk';
    FTiledSplitKKernel := CodesKernel.CreateKernel(KernelName);
    FTiledMergeKernel := FInt8Kernel.CreateKernel('cai_dot_product_int8_splitk_reduce');
    if (not Assigned(FTiledSplitKKernel)) or (not Assigned(FTiledMergeKernel)) or
      (FDotProductKernel.KernelMaxWorkGroupSize(FTiledSplitKKernel) <
        csTiledGemmCodesLanes) then
    begin
      ReleaseSplitPair();
      exit;
    end;
    err := clSetKernelArg(FTiledSplitKKernel, 0, csLongintSize, @FNumAs);
    err := err or clSetKernelArg(FTiledSplitKKernel, 1, csLongintSize, @FNumBs);
    err := err or clSetKernelArg(FTiledSplitKKernel, 2, csLongintSize, @FSize);
    err := err or clSetKernelArg(FTiledMergeKernel, 0, csLongintSize, @FNumAs);
    err := err or clSetKernelArg(FTiledMergeKernel, 1, csLongintSize, @FNumBs);
    err := err or clSetKernelArg(FTiledMergeKernel, 5, csCLMemSize, @FResultBuffer);
    // The tiled merge never adds a residual.
    err := err or clSetKernelArg(FTiledMergeKernel, 9, csLongintSize, @NoResidual);
    err := err or clSetKernelArg(FTiledMergeKernel, 10, csCLMemSize, @NilBuffer);
    err := err or BindTiledCodesArgs();
    if err <> CL_SUCCESS then
    begin
      ErrorProc('Error: TDotProductSharedKernel.PrepareTiledSplitK - failed ' +
        'setting the fixed arguments: ' + IntToStr(err));
      ReleaseSplitPair();
      exit;
    end;
    FTiledSplitKRejected := false;
    BindPartial := true;
  end;
  // Shared by every layer on this in-order queue: each launch enqueues its
  // split kernel and merge back to back, so no other writer comes between.
  NeededPartial := csize_t(FNumAs) * FNumBs * pSplits * csNeuralFloatSize;
  Scratch := FDotProductKernel.QueueScratchBuffer(NeededPartial, Generation);
  if not Assigned(Scratch) then
  begin
    ErrorProc('Error: TDotProductSharedKernel.PrepareTiledSplitK - failed ' +
      'allocating ' + IntToStr(NeededPartial) + ' bytes of split-K partials.');
    FTiledSplitKRejected := true;
    exit;
  end;
  if BindPartial or (Generation <> FTiledScratchGeneration) then
  begin
    err := clSetKernelArg(FTiledSplitKKernel, 6, csCLMemSize, @Scratch);
    err := err or clSetKernelArg(FTiledMergeKernel, 4, csCLMemSize, @Scratch);
    if err <> CL_SUCCESS then
    begin
      FTiledSplitKRejected := true;
      exit;
    end;
    FTiledScratchGeneration := Generation;
  end;
  Result := true;
end;

procedure TDotProductSharedKernel.RunTiledGemm(pKernel: cl_kernel;
  pLanes, pRowsPerTile, pColsPerTile: longint; pSplits: longint = 1);
begin
  RunTiledGrid(pKernel, pLanes, pRowsPerTile, pColsPerTile, FNumBs, pSplits);
  FLastTiledLanes := pLanes;
  FLastTiledSplits := pSplits;
end;

procedure TDotProductSharedKernel.RunTiledGrid(pKernel: cl_kernel; pLanes,
  pRowsPerTile, pColsPerTile, pNumBs, pAxis2Groups: longint);
var
  RowTiles, ColTiles: longint;
begin
  RowTiles := (FNumAs + pRowsPerTile - 1) div pRowsPerTile;
  ColTiles := (pNumBs + pColsPerTile - 1) div pColsPerTile;
  if pAxis2Groups > 1
    then FDotProductKernel.RunKernel3D(pKernel, RowTiles * pLanes, ColTiles,
      pAxis2Groups, pLanes, 1, 1)
    else FDotProductKernel.RunKernel2D(pKernel, RowTiles * pLanes, ColTiles,
      pLanes, 1);
  Inc(FTiledLaunchCount);
end;

function TDotProductSharedKernel.PrepareImplicitConv(): boolean;
begin
  Result := FImplicitConvReady;
  if Result or FInt8Ready or FInt4Ready then exit;
  FImplicitConvKernel := FDotProductKernel.CreateKernel('cai_conv_implicit');
  if not Assigned(FImplicitConvKernel) then exit;
  // Optional: without it every shape takes cai_conv_implicit.
  FImplicitConvTiledKernel := FDotProductKernel.CreateKernel('cai_conv_implicit_tiled');
  if Assigned(FImplicitConvTiledKernel) and
    (FDotProductKernel.KernelMaxWorkGroupSize(FImplicitConvTiledKernel) <
      csTiledGemmLanes) then
  begin
    clReleaseKernel(FImplicitConvTiledKernel);
    FImplicitConvTiledKernel := nil;
  end;
  FImplicitConvReady := true;
  Result := true;
end;

procedure TDotProductSharedKernel.ComputeImplicitConv(VAs, SrcVol: TNNetVolume;
  OutSizeX, RowSpan, Stride, PaddingX, PaddingY, DilationX, DilationY,
  pActFN: longint; NewVAs: boolean;
  VBias: TNNetVolume; NewVBias: boolean; NewSrc: boolean;
  pExternalSrc: cl_mem; OutFrames: longint; FrameStep: longint;
  WindowDepth: longint);
var
  err: integer;
  UseBias, InSizeX, InSizeY, InDepth, PixelStride: longint;
  SrcBuffer: cl_mem;
begin
  if not FImplicitConvReady then
  begin
    ErrorProc('Error: TDotProductSharedKernel.ComputeImplicitConv without ' +
      'PrepareImplicitConv.');
    exit;
  end;
  if VAs.Size <> FSize * FNumAs then
  begin
    ErrorProc('Error: TDotProductSharedKernel.ComputeImplicitConv - VA size: ' +
      IntToStr(VAs.Size) + ' FSize: ' + IntToStr(FSize) +
      ' NumAs:' + IntToStr(FNumAs));
    exit;
  end;
  FActFun := pActFN;
  InSizeX := SrcVol.SizeX;
  InSizeY := SrcVol.SizeY;
  PixelStride := SrcVol.Depth;
  if WindowDepth > 0 then InDepth := WindowDepth else InDepth := PixelStride;
  err := CL_SUCCESS;
  UseBias := PrepareBiasOperand(VBias, NewVBias, err);
  SrcBuffer := PrepareGatherSource(SrcVol, NewSrc, pExternalSrc, err);
  if NewVAs and not FWeightsBorrowed then
  begin
    err := err or FDotProductKernel.WriteBuffer(FInputBufferAs, VAs);
    FUpsampleFoldStale := true;
  end;
  if err <> CL_SUCCESS then
  begin
    ErrorProc('Error: TDotProductSharedKernel.ComputeImplicitConv - failed ' +
      'uploading: ' + IntToStr(err));
    exit;
  end;
  LaunchImplicitConv(FInputBufferAs, SrcBuffer, FNumBs, FSize, UseBias,
    OutSizeX, RowSpan, InSizeX, InSizeY, InDepth, Stride, PaddingX, PaddingY,
    DilationX, DilationY, PixelStride, OutFrames, FrameStep, {UpsampleFold=}0,
    err);
  if err <> CL_SUCCESS then
    ErrorProc('Error: TDotProductSharedKernel.ComputeImplicitConv - failed ' +
      'setting arguments: ' + IntToStr(err));
end;

procedure TDotProductSharedKernel.LaunchImplicitConv(AsBuffer,
  SrcBuffer: cl_mem; NumBs, GemmSize, UseBias, OutSizeX, RowSpan, InSizeX,
  InSizeY, InDepth, Stride, PaddingX, PaddingY, DilationX, DilationY, PixelStride,
  OutFrames, FrameStep, UpsampleFold: longint; var err: integer);
var
  K: cl_kernel;
  UseTiled: boolean;
  PhaseCount: longint;
begin
  UseTiled := Assigned(FImplicitConvTiledKernel) and
    (FNumAs >= csTiledGemmFP32MinRows) and ShouldUseTiledGemm();
  if UseTiled then K := FImplicitConvTiledKernel else K := FImplicitConvKernel;
  err := err or clSetKernelArg(K, 0, csLongintSize, @FNumAs);
  err := err or clSetKernelArg(K, 1, csLongintSize, @NumBs);
  err := err or clSetKernelArg(K, 2, csLongintSize, @GemmSize);
  err := err or clSetKernelArg(K, 3, csLongintSize, @FActFun);
  err := err or clSetKernelArg(K, 4, csCLMemSize, @AsBuffer);
  err := err or clSetKernelArg(K, 5, csCLMemSize, @SrcBuffer);
  err := err or clSetKernelArg(K, 6, csCLMemSize, @FResultBuffer);
  err := err or clSetKernelArg(K, 7, csLongintSize, @UseBias);
  err := err or clSetKernelArg(K, 8, csCLMemSize, @FBiasBuffer);
  err := err or clSetKernelArg(K, 9, csLongintSize, @OutSizeX);
  err := err or clSetKernelArg(K, 10, csLongintSize, @RowSpan);
  err := err or clSetKernelArg(K, 11, csLongintSize, @InSizeX);
  err := err or clSetKernelArg(K, 12, csLongintSize, @InSizeY);
  err := err or clSetKernelArg(K, 13, csLongintSize, @InDepth);
  err := err or clSetKernelArg(K, 14, csLongintSize, @Stride);
  err := err or clSetKernelArg(K, 15, csLongintSize, @PaddingX);
  err := err or clSetKernelArg(K, 16, csLongintSize, @PaddingY);
  err := err or clSetKernelArg(K, 17, csLongintSize, @DilationX);
  err := err or clSetKernelArg(K, 18, csLongintSize, @DilationY);
  err := err or clSetKernelArg(K, 19, csLongintSize, @PixelStride);
  err := err or clSetKernelArg(K, 20, csLongintSize, @OutFrames);
  err := err or clSetKernelArg(K, 21, csLongintSize, @FrameStep);
  err := err or clSetKernelArg(K, 22, csLongintSize, @UpsampleFold);
  if err <> CL_SUCCESS then exit;
  if UpsampleFold <> 0 then PhaseCount := 4 else PhaseCount := 1;
  if UseTiled
    then RunTiledGrid(K, csTiledGemmLanes,
      csTiledGemmLanes * csTiledGemmRowsPerLane, csTiledGemmCols, NumBs,
      PhaseCount)
    else if PhaseCount > 1
      then FDotProductKernel.RunKernel3D(K, FNumAs, NumBs, PhaseCount)
      else FDotProductKernel.RunKernel2D(K, FNumAs, NumBs);
  Inc(FImplicitConvLaunchCount);
end;

function TDotProductSharedKernel.TransposedConvReady(): boolean;
begin
  Result := Assigned(FTransposedConvKernel);
end;

function TDotProductSharedKernel.PrepareTransposedConv(): boolean;
begin
  if (not Assigned(FTransposedConvKernel)) and (not FInt8Ready) and
    (not FInt4Ready) then
    FTransposedConvKernel := FDotProductKernel.CreateKernel('cai_conv_transpose');
  Result := Assigned(FTransposedConvKernel);
end;

procedure TDotProductSharedKernel.ComputeTransposedConv(VAs, SrcVol: TNNetVolume;
  OutSizeX, FeatureSizeX, FeatureSizeY, Stride, PaddingX, PaddingY, Groups,
  pActFN: longint; NewVAs: boolean; VBias: TNNetVolume; NewVBias: boolean;
  NewSrc: boolean; pExternalSrc: cl_mem);
var
  err: integer;
  UseBias: longint;
  SrcBuffer: cl_mem;
begin
  err := CL_SUCCESS;
  UseBias := PrepareBiasOperand(VBias, NewVBias, err);
  SrcBuffer := PrepareGatherSource(SrcVol, NewSrc, pExternalSrc, err);
  LaunchTransposedConv(VAs, NewVAs, SrcBuffer, UseBias, SrcVol.SizeX,
    SrcVol.SizeY, SrcVol.Depth, OutSizeX, FeatureSizeX, FeatureSizeY, Stride,
    PaddingX, PaddingY, Groups, pActFN, err);
end;

// A 1x1 stride-1 transposed conv over a NumBs x 1 source of Groups*FSize-float
// pixels is exactly the grouped GEMM: row a reads only its group's FSize run.
procedure TDotProductSharedKernel.ComputeGroupedGemm(VAs, VBs: TNNetVolume;
  Groups, pActFN: longint; NewVAs, NewVBs: boolean; VBias: TNNetVolume;
  NewVBias: boolean; pExternalVBs: cl_mem);
var
  err: integer;
  UseBias: longint;
  SrcBuffer: cl_mem;
begin
  if (Groups < 1) or (FNumAs mod Groups <> 0) then
  begin
    ErrorProc('Error: TDotProductSharedKernel.ComputeGroupedGemm - ' +
      IntToStr(FNumAs) + ' rows do not split into ' + IntToStr(Groups) +
      ' groups.');
    exit;
  end;
  err := CL_SUCCESS;
  UseBias := PrepareBiasOperand(VBias, NewVBias, err);
  SrcBuffer := PrepareGatherSource(VBs, NewVBs, pExternalVBs, err);
  LaunchTransposedConv(VAs, NewVAs, SrcBuffer, UseBias, {InSizeX}FNumBs,
    {InSizeY}1, {InDepth}Groups * FSize, {OutSizeX}FNumBs, {FeatureSizeX}1,
    {FeatureSizeY}1, {Stride}1, {PaddingX}0, {PaddingY}0, Groups, pActFN, err);
end;

procedure TDotProductSharedKernel.LaunchTransposedConv(VAs: TNNetVolume;
  NewVAs: boolean; SrcBuffer: cl_mem; UseBias, InSizeX, InSizeY, InDepth,
  OutSizeX, FeatureSizeX, FeatureSizeY, Stride, PaddingX, PaddingY, Groups,
  pActFN: longint; err: integer);
var
  K: cl_kernel;
begin
  K := FTransposedConvKernel;
  if not Assigned(K) then
  begin
    ErrorProc('Error: TDotProductSharedKernel.LaunchTransposedConv without ' +
      'PrepareTransposedConv.');
    exit;
  end;
  if VAs.Size <> FSize * FNumAs then
  begin
    ErrorProc('Error: TDotProductSharedKernel.LaunchTransposedConv - VA size: ' +
      IntToStr(VAs.Size) + ' FSize: ' + IntToStr(FSize) +
      ' NumAs:' + IntToStr(FNumAs));
    exit;
  end;
  FActFun := pActFN;
  if NewVAs and not FWeightsBorrowed then
    err := err or FDotProductKernel.WriteBuffer(FInputBufferAs, VAs);
  if err <> CL_SUCCESS then
  begin
    ErrorProc('Error: TDotProductSharedKernel.LaunchTransposedConv - failed ' +
      'uploading: ' + IntToStr(err));
    exit;
  end;
  err := err or clSetKernelArg(K, 0, csLongintSize, @FNumAs);
  err := err or clSetKernelArg(K, 1, csLongintSize, @FNumBs);
  err := err or clSetKernelArg(K, 2, csLongintSize, @FActFun);
  err := err or clSetKernelArg(K, 3, csCLMemSize, @FInputBufferAs);
  err := err or clSetKernelArg(K, 4, csCLMemSize, @SrcBuffer);
  err := err or clSetKernelArg(K, 5, csCLMemSize, @FResultBuffer);
  err := err or clSetKernelArg(K, 6, csLongintSize, @UseBias);
  err := err or clSetKernelArg(K, 7, csCLMemSize, @FBiasBuffer);
  err := err or clSetKernelArg(K, 8, csLongintSize, @OutSizeX);
  err := err or clSetKernelArg(K, 9, csLongintSize, @InSizeX);
  err := err or clSetKernelArg(K, 10, csLongintSize, @InSizeY);
  err := err or clSetKernelArg(K, 11, csLongintSize, @InDepth);
  err := err or clSetKernelArg(K, 12, csLongintSize, @FeatureSizeX);
  err := err or clSetKernelArg(K, 13, csLongintSize, @FeatureSizeY);
  err := err or clSetKernelArg(K, 14, csLongintSize, @Stride);
  err := err or clSetKernelArg(K, 15, csLongintSize, @PaddingX);
  err := err or clSetKernelArg(K, 16, csLongintSize, @PaddingY);
  err := err or clSetKernelArg(K, 17, csLongintSize, @Groups);
  if err = CL_SUCCESS then
    err := FDotProductKernel.RunKernel2D(K, FNumAs, FNumBs);
  if err <> CL_SUCCESS then
    ErrorProc('Error: TDotProductSharedKernel.LaunchTransposedConv - failed ' +
      'launching: ' + IntToStr(err));
end;

function TDotProductSharedKernel.UpsampleFoldReady(): boolean;
begin
  Result := FImplicitConvReady and Assigned(FUpsampleFoldBuffer) and
    Assigned(FUpsampleFoldWeightsKernel);
end;

function TDotProductSharedKernel.PrepareUpsampleFold(): boolean;
begin
  Result := UpsampleFoldReady();
  if Result or (not FImplicitConvReady) or (FSize mod 9 <> 0) then exit;
  FUpsampleFoldWeightsKernel :=
    FDotProductKernel.CreateKernel('cai_conv_upsample_fold_weights');
  if not Assigned(FUpsampleFoldWeightsKernel) then exit;
  // Without it the conv runs unfolded.
  FUpsampleFoldBuffer := FDotProductKernel.TryCreateBuffer(CL_MEM_READ_WRITE,
    csize_t(FNumAs) * (FSize div 9) * 16 * csNeuralFloatSize);
  if not Assigned(FUpsampleFoldBuffer) then
  begin
    clReleaseKernel(FUpsampleFoldWeightsKernel);
    FUpsampleFoldWeightsKernel := nil;
    exit;
  end;
  FUpsampleFoldStale := true;
  Result := true;
end;

procedure TDotProductSharedKernel.ComputeUpsampleFoldConv(VAs,
  SrcVol: TNNetVolume; pActFN: longint; NewVAs: boolean; VBias: TNNetVolume;
  NewVBias: boolean; NewSrc: boolean; pExternalSrc: cl_mem);
var
  err: integer;
  UseBias, InDepth: longint;
  SrcBuffer: cl_mem;
begin
  InDepth := SrcVol.Depth;
  if (not UpsampleFoldReady()) or (VAs.Size <> FSize * FNumAs) or
    (FSize <> 9 * InDepth) or (FNumBs <> 4 * SrcVol.SizeX * SrcVol.SizeY) then
  begin
    ErrorProc('Error: TDotProductSharedKernel.ComputeUpsampleFoldConv - ' +
      'unarmed or shape mismatch: FSize ' + IntToStr(FSize) + ', NumBs ' +
      IntToStr(FNumBs) + ', source ' + IntToStr(SrcVol.SizeX) + 'x' +
      IntToStr(SrcVol.SizeY) + 'x' + IntToStr(InDepth));
    exit;
  end;
  FActFun := pActFN;
  err := CL_SUCCESS;
  UseBias := PrepareBiasOperand(VBias, NewVBias, err);
  SrcBuffer := PrepareGatherSource(SrcVol, NewSrc, pExternalSrc, err);
  if NewVAs then
  begin
    if not FWeightsBorrowed then
      err := err or FDotProductKernel.WriteBuffer(FInputBufferAs, VAs);
    FUpsampleFoldStale := true;
  end;
  if FUpsampleFoldStale and (err = CL_SUCCESS) then
  begin
    err := err or clSetKernelArg(FUpsampleFoldWeightsKernel, 0, csLongintSize,
      @FNumAs);
    err := err or clSetKernelArg(FUpsampleFoldWeightsKernel, 1, csLongintSize,
      @InDepth);
    err := err or clSetKernelArg(FUpsampleFoldWeightsKernel, 2, csCLMemSize,
      @FInputBufferAs);
    err := err or clSetKernelArg(FUpsampleFoldWeightsKernel, 3, csCLMemSize,
      @FUpsampleFoldBuffer);
    if err = CL_SUCCESS then
    begin
      FDotProductKernel.RunKernel3D(FUpsampleFoldWeightsKernel, FNumAs,
        InDepth, 16);
      FUpsampleFoldStale := false;
    end;
  end;
  if err = CL_SUCCESS then
    LaunchImplicitConv(FUpsampleFoldBuffer, SrcBuffer, FNumBs div 4,
      4 * InDepth, UseBias, {OutSizeX}SrcVol.SizeX, {RowSpan}2 * InDepth,
      SrcVol.SizeX, SrcVol.SizeY, InDepth, {Stride}1, {PaddingX}1,
      {PaddingY}1, {DilationX}1, {DilationY}1, {PixelStride}InDepth, {OutFrames}1,
      {FrameStep}0, {UpsampleFold}1, err);
  if err <> CL_SUCCESS then
  begin
    ErrorProc('Error: TDotProductSharedKernel.ComputeUpsampleFoldConv - ' +
      'failed uploading, deriving the phase weights or launching: ' +
      IntToStr(err));
    exit;
  end;
  Inc(FUpsampleFoldLaunchCount);
end;

function TDotProductSharedKernel.ModulatedConvReady(): boolean;
begin
  Result := FImplicitConvReady and Assigned(FModulatedAsBuffer) and
    Assigned(FModSquareSumsBuffer) and Assigned(FModRowScalesBuffer) and
    Assigned(FModStyleBuffer) and Assigned(FModSquareSumsKernel) and
    Assigned(FModRowScalesKernel) and Assigned(FModulateWeightsKernel);
end;

procedure TDotProductSharedKernel.ReleaseModulatedConv();
begin
  if Assigned(FModSquareSumsKernel) then clReleaseKernel(FModSquareSumsKernel);
  if Assigned(FModRowScalesKernel) then clReleaseKernel(FModRowScalesKernel);
  if Assigned(FModulateWeightsKernel) then clReleaseKernel(FModulateWeightsKernel);
  if Assigned(FModulatedAsBuffer) then clReleaseMemObject(FModulatedAsBuffer);
  if Assigned(FModSquareSumsBuffer) then clReleaseMemObject(FModSquareSumsBuffer);
  if Assigned(FModRowScalesBuffer) then clReleaseMemObject(FModRowScalesBuffer);
  if Assigned(FModStyleBuffer) then clReleaseMemObject(FModStyleBuffer);
  FModSquareSumsKernel := nil;
  FModRowScalesKernel := nil;
  FModulateWeightsKernel := nil;
  FModulatedAsBuffer := nil;
  FModSquareSumsBuffer := nil;
  FModRowScalesBuffer := nil;
  FModStyleBuffer := nil;
  FModSquareSumsStale := false;
  FModInDepth := 0;
end;

function TDotProductSharedKernel.PrepareModulatedConv(InDepth: longint): boolean;
begin
  Result := ModulatedConvReady() and (FModInDepth = InDepth);
  if Result or (not FImplicitConvReady) or (InDepth <= 0) or
    (FSize mod InDepth <> 0) then exit;
  ReleaseModulatedConv();
  FModSquareSumsKernel := FDotProductKernel.CreateKernel('cai_conv_weight_square_sums');
  FModRowScalesKernel := FDotProductKernel.CreateKernel('cai_conv_modulation_row_scales');
  FModulateWeightsKernel := FDotProductKernel.CreateKernel('cai_conv_modulate_weights');
  FModulatedAsBuffer := FDotProductKernel.CreateBuffer(CL_MEM_READ_WRITE,
    csize_t(FNumAs) * FSize * csNeuralFloatSize);
  FModSquareSumsBuffer := FDotProductKernel.CreateBuffer(CL_MEM_READ_WRITE,
    csize_t(FNumAs) * InDepth * csNeuralFloatSize);
  FModRowScalesBuffer := FDotProductKernel.CreateBuffer(CL_MEM_READ_WRITE,
    csize_t(FNumAs) * csNeuralFloatSize);
  FModStyleBuffer := FDotProductKernel.CreateBuffer(CL_MEM_READ_ONLY,
    csize_t(InDepth) * csNeuralFloatSize);
  FModInDepth := InDepth;
  FModSquareSumsStale := true;
  Result := ModulatedConvReady();
  if not Result then ReleaseModulatedConv();
end;

procedure TDotProductSharedKernel.ComputeModulatedConv(VAs, SrcVol: TNNetVolume;
  StyleBuffer: cl_mem; FeatureSize, pActFN: longint; Demodulate: boolean;
  DemodEps: TNeuralFloat; OutputGain: TNeuralFloat; NewVAs: boolean; VBias: TNNetVolume;
  NewVBias: boolean; NewSrc: boolean; pExternalSrc: cl_mem);
var
  err: integer;
  UseBias, InDepth, Padding, DemodulateFlag: longint;
  SrcBuffer: cl_mem;
begin
  InDepth := SrcVol.Depth;
  if (not ModulatedConvReady()) or (InDepth <> FModInDepth) or
    (VAs.Size <> FSize * FNumAs) or
    (FSize <> FeatureSize * FeatureSize * InDepth) or
    (FNumBs <> SrcVol.SizeX * SrcVol.SizeY) or (StyleBuffer = nil) then
  begin
    ErrorProc('Error: TDotProductSharedKernel.ComputeModulatedConv - ' +
      'unarmed or shape mismatch: FSize ' + IntToStr(FSize) + ', NumBs ' +
      IntToStr(FNumBs) + ', source ' + IntToStr(SrcVol.SizeX) + 'x' +
      IntToStr(SrcVol.SizeY) + 'x' + IntToStr(InDepth));
    exit;
  end;
  FActFun := pActFN;
  Padding := FeatureSize shr 1;
  if Demodulate then DemodulateFlag := 1 else DemodulateFlag := 0;
  err := CL_SUCCESS;
  UseBias := PrepareBiasOperand(VBias, NewVBias, err);
  SrcBuffer := PrepareGatherSource(SrcVol, NewSrc, pExternalSrc, err);
  if NewVAs then
  begin
    if not FWeightsBorrowed then
      err := err or FDotProductKernel.WriteBuffer(FInputBufferAs, VAs);
    FModSquareSumsStale := true;
  end;
  if FModSquareSumsStale and (err = CL_SUCCESS) then
  begin
    err := err or clSetKernelArg(FModSquareSumsKernel, 0, csLongintSize, @FNumAs);
    err := err or clSetKernelArg(FModSquareSumsKernel, 1, csLongintSize, @InDepth);
    err := err or clSetKernelArg(FModSquareSumsKernel, 2, csLongintSize, @FSize);
    err := err or clSetKernelArg(FModSquareSumsKernel, 3, csCLMemSize, @FInputBufferAs);
    err := err or clSetKernelArg(FModSquareSumsKernel, 4, csCLMemSize, @FModSquareSumsBuffer);
    if err = CL_SUCCESS then
      err := FDotProductKernel.RunKernel2D(FModSquareSumsKernel, FNumAs, InDepth);
    if err = CL_SUCCESS then
    begin
      FModSquareSumsStale := false;
      Inc(FModSquareSumsLaunchCount);
    end;
  end;
  err := err or clSetKernelArg(FModRowScalesKernel, 0, csLongintSize, @FNumAs);
  err := err or clSetKernelArg(FModRowScalesKernel, 1, csLongintSize, @InDepth);
  err := err or clSetKernelArg(FModRowScalesKernel, 2, csLongintSize, @DemodulateFlag);
  err := err or clSetKernelArg(FModRowScalesKernel, 3, csNeuralFloatSize, @DemodEps);
  err := err or clSetKernelArg(FModRowScalesKernel, 4, csNeuralFloatSize, @OutputGain);
  err := err or clSetKernelArg(FModRowScalesKernel, 5, csCLMemSize, @FModSquareSumsBuffer);
  err := err or clSetKernelArg(FModRowScalesKernel, 6, csCLMemSize, @StyleBuffer);
  err := err or clSetKernelArg(FModRowScalesKernel, 7, csCLMemSize, @FModRowScalesBuffer);
  err := err or clSetKernelArg(FModulateWeightsKernel, 0, csLongintSize, @FNumAs);
  err := err or clSetKernelArg(FModulateWeightsKernel, 1, csLongintSize, @FSize);
  err := err or clSetKernelArg(FModulateWeightsKernel, 2, csLongintSize, @InDepth);
  err := err or clSetKernelArg(FModulateWeightsKernel, 3, csCLMemSize, @FInputBufferAs);
  err := err or clSetKernelArg(FModulateWeightsKernel, 4, csCLMemSize, @StyleBuffer);
  err := err or clSetKernelArg(FModulateWeightsKernel, 5, csCLMemSize, @FModRowScalesBuffer);
  err := err or clSetKernelArg(FModulateWeightsKernel, 6, csCLMemSize, @FModulatedAsBuffer);
  if err = CL_SUCCESS then
    err := FDotProductKernel.RunKernel(FModRowScalesKernel, FNumAs);
  if err = CL_SUCCESS then
    err := FDotProductKernel.RunKernel2D(FModulateWeightsKernel, FNumAs, FSize);
  if err = CL_SUCCESS then
    LaunchImplicitConv(FModulatedAsBuffer, SrcBuffer, FNumBs, FSize, UseBias,
      {OutSizeX}SrcVol.SizeX, {RowSpan}FeatureSize * InDepth, SrcVol.SizeX,
      SrcVol.SizeY, InDepth, {Stride}1, Padding, Padding, {DilationX}1,
      {DilationY}1, {PixelStride}InDepth, {OutFrames}1, {FrameStep}0, {UpsampleFold}0, err);
  if err <> CL_SUCCESS then
  begin
    ErrorProc('Error: TDotProductSharedKernel.ComputeModulatedConv - failed ' +
      'uploading, modulating the weights or launching: ' + IntToStr(err));
    exit;
  end;
  Inc(FModulatedConvLaunchCount);
end;

function TDotProductSharedKernel.Int8SplitCount(): integer;
var
  Rows, TargetThreads, MaxSplitsBySize: integer;
  ThreadsPerUnit, MinSlab, MaxSplits: integer;
begin
  Result := 1;
  Rows := FNumAs * FNumBs;
  if (Rows < 1) or (FSize < 1) then exit;
  if FInt4Ready then
  begin
    LoadInt4SplitKOverrides();
    ThreadsPerUnit := vInt4SplitKThreadsPerUnit;
    MinSlab := vInt4SplitKMinSlab;
    MaxSplits := vInt4SplitKMaxSplits;
  end
  else
  begin
    ThreadsPerUnit := csInt8SplitKThreadsPerUnit;
    MinSlab := csInt8SplitKMinSlab;
    MaxSplits := csInt8SplitKMaxSplits;
  end;
  TargetThreads := FDotProductKernel.DeviceMaxComputeUnits() * ThreadsPerUnit;
  // Already fills the device (prefill, or a vocab-sized head): one pass wins,
  // because splitting would only add a partial buffer and a second launch.
  if Rows >= TargetThreads then exit;
  MaxSplitsBySize := FSize div MinSlab;
  if MaxSplitsBySize < 2 then exit;
  Result := (TargetThreads + Rows - 1) div Rows;
  if Result > MaxSplitsBySize then Result := MaxSplitsBySize;
  if Result > MaxSplits then Result := MaxSplits;
end;

function TDotProductSharedKernel.PrepareInt4SplitKKernel(): boolean;
var
  KernelName: string;
  CodesKernel: TNeuralKernel;
begin
  if not Assigned(FSplitKInt4Kernel) then
  begin
    KernelName := CodesKernelName('cai_dot_product_int4_splitk', CodesKernel);
    FSplitKInt4Kernel := CodesKernel.CreateKernel(KernelName);
  end;
  Result := Assigned(FSplitKInt4Kernel);
end;

function TDotProductSharedKernel.PrepareSplitK(pSplits: integer): boolean;
var
  NeededPartial: csize_t;
begin
  Result := false;
  if not Assigned(FInt8Kernel) then exit;
  // Pass 1 depends on the mode; its partials are FP32 and pass 2 is shared.
  if FInt4Ready then
  begin
    if not PrepareInt4SplitKKernel() then exit;
  end
  else if FFP16Activations then
  begin
    if not Assigned(FSplitKFP16Kernel) then
      FSplitKFP16Kernel :=
        FFP16Kernel.CreateKernel('cai_dot_product_int8_splitk_h');
    if not Assigned(FSplitKFP16Kernel) then exit;
  end
  else
  begin
    if not Assigned(FSplitKKernel) then
      FSplitKKernel := FInt8Kernel.CreateKernel('cai_dot_product_int8_splitk');
    if not Assigned(FSplitKKernel) then exit;
  end;
  if not Assigned(FSplitKReduceKernel) then
    FSplitKReduceKernel :=
      FInt8Kernel.CreateKernel('cai_dot_product_int8_splitk_reduce');
  if not Assigned(FSplitKReduceKernel) then exit;

  NeededPartial := csize_t(FNumAs) * FNumBs * pSplits * SizeOf(TNeuralFloat);
  if (FPartialBuffer = nil) or (NeededPartial > FCapPartial) then
  begin
    if Assigned(FPartialBuffer) then clReleaseMemObject(FPartialBuffer);
    // Without it the int8 path runs single-pass (int4 counts it below).
    FPartialBuffer := FDotProductKernel.TryCreateBuffer(CL_MEM_READ_WRITE,
      NeededPartial);
    FCapPartial := NeededPartial;
  end;
  Result := Assigned(FPartialBuffer);
end;

function TDotProductSharedKernel.CastBOperandToFP16(pSrcFP32: cl_mem;
  ElementCount: longint): integer;
begin
  if not Assigned(FCastFP16Kernel) then
    FCastFP16Kernel := FFP16Kernel.CreateKernel('cai_f32_to_half');
  if not Assigned(FCastFP16Kernel) then
  begin
    ErrorProc('Error: CastBOperandToFP16 - cai_f32_to_half is not available.');
    Result := CL_INVALID_KERNEL;
    exit;
  end;
  // Same in-order queue as the GEMM that reads it, so no wait is needed.
  Result := FDotProductKernel.RunF32ToHalf(FCastFP16Kernel, pSrcFP32,
    FInputBufferBsFP16, ElementCount);
  if Result = CL_SUCCESS then Inc(FCastFP16LaunchCount);
end;

function TDotProductSharedKernel.PrepareBOperand(VBs: TNNetVolume;
  NewVBs: boolean; pExternalVBs: cl_mem; pExternalVBsIsHalf: boolean;
  var err: integer): cl_mem;
begin
  if pExternalVBsIsHalf then
  begin
    Result := pExternalVBs;
    if not FFP16Activations then
    begin
      ErrorProc('Error: PrepareBOperand - a half B operand needs the ' +
        'FP16 activation mode.');
      err := err or CL_INVALID_VALUE;
    end;
    exit;
  end;
  if not FFP16Activations then
  begin
    if pExternalVBs <> nil then Result := pExternalVBs
    else
    begin
      Result := EnsureInputBufferBs();
      if NewVBs then err := err or FDotProductKernel.WriteBuffer(FInputBufferBs, VBs);
    end;
    exit;
  end;

  Result := FInputBufferBsFP16;
  // Nothing borrowed and nothing new: cai_im2col_h already wrote the half
  // buffer during this same forward.
  if (pExternalVBs = nil) and (not NewVBs) then exit;

  if pExternalVBs <> nil then
  begin
    // A borrowed resident source is FP32 - every other consumer of a producing
    // layer's output reads it as FP32 - so it is narrowed rather than bound.
    err := err or CastBOperandToFP16(pExternalVBs, FNumBs * FSize);
    exit;
  end;

  // Host-supplied B: upload FP32, then narrow in OpenCL memory. This staging
  // copy is reached only here, which is why PrepareFP16BOperandBuffer does
  // not size it. The caller checked VBs.Size = FNumBs * FSize.
  EnsureInputBufferBs();
  err := err or FDotProductKernel.WriteBuffer(FInputBufferBs, VBs);
  err := err or CastBOperandToFP16(FInputBufferBs, VBs.Size);
end;

function TDotProductSharedKernel.BindSplitKInvariantArgs(pKernel,
  pReduceKernel: cl_kernel; pSplits: longint): integer;
begin
  Result := CL_SUCCESS;
  if FSplitKArgsBound and (pKernel = FBoundSplitKKernel) and
    (pReduceKernel = FBoundSplitKReduceKernel) and (pSplits = FBoundSplits) and
    (FNumAs = FBoundNumAs) and (FNumBs = FBoundNumBs) and (FSize = FBoundSize) and
    (FPartialBuffer = FBoundPartialBuffer) and (FCodesBuffer = FBoundCodesBuffer) and
    (FResultBuffer = FBoundResultBuffer) and (FScalesBuffer = FBoundScalesBuffer)
    and (FBlockScalesBuffer = FBoundBlockScalesBuffer)
  then exit;

  FSplitKArgsBound := false;
  Result := clSetKernelArg(pKernel, 0, csLongintSize, @FNumAs);
  Result := Result or clSetKernelArg(pKernel, 1, csLongintSize, @FNumBs);
  Result := Result or clSetKernelArg(pKernel, 2, csLongintSize, @FSize);
  Result := Result or clSetKernelArg(pKernel, 3, csLongintSize, @pSplits);
  Result := Result or clSetKernelArg(pKernel, 4, csCLMemSize, @FCodesBuffer);
  Result := Result or clSetKernelArg(pKernel, 6, csCLMemSize, @FPartialBuffer);
  if pKernel = FSplitKInt4Kernel then
    Result := Result or clSetKernelArg(pKernel, 7, csCLMemSize, @FBlockScalesBuffer);

  Result := Result or clSetKernelArg(pReduceKernel, 0, csLongintSize, @FNumAs);
  Result := Result or clSetKernelArg(pReduceKernel, 1, csLongintSize, @FNumBs);
  Result := Result or clSetKernelArg(pReduceKernel, 2, csLongintSize, @pSplits);
  Result := Result or clSetKernelArg(pReduceKernel, 4, csCLMemSize, @FPartialBuffer);
  Result := Result or clSetKernelArg(pReduceKernel, 5, csCLMemSize, @FResultBuffer);
  Result := Result or clSetKernelArg(pReduceKernel, 8, csCLMemSize, @FScalesBuffer);
  if Result <> CL_SUCCESS then exit;

  FBoundSplitKKernel := pKernel;
  FBoundSplitKReduceKernel := pReduceKernel;
  FBoundSplits := pSplits;
  FBoundNumAs := FNumAs;
  FBoundNumBs := FNumBs;
  FBoundSize := FSize;
  FBoundPartialBuffer := FPartialBuffer;
  FBoundCodesBuffer := FCodesBuffer;
  FBoundResultBuffer := FResultBuffer;
  FBoundScalesBuffer := FScalesBuffer;
  FBoundBlockScalesBuffer := FBlockScalesBuffer;
  // Argument 5 holds FResultBuffer again; -1 makes the caller set 9 and 10.
  FBoundReduceTarget := FResultBuffer;
  FBoundReduceUseResidual := -1;
  FBoundReduceResidual := nil;
  FSplitKArgsBound := true;
end;

function TDotProductSharedKernel.BindMainInvariantArgs(pUseBias: longint): integer;
var
  K: cl_kernel;
begin
  Result := CL_SUCCESS;
  if FMainArgsBound and (FThreadCount = FBoundMainThreadCount) and
    (FNumAs = FBoundMainNumAs) and (FNumBs = FBoundMainNumBs) and
    (FSize = FBoundMainSize) and (FInputBufferAs = FBoundMainAsBuffer) and
    (FResultBuffer = FBoundMainResultBuffer) and
    (pUseBias = FBoundMainUseBias) and (FBiasBuffer = FBoundMainBiasBuffer)
  then exit;

  FMainArgsBound := false;
  K := FMainKernel;
  Result := clSetKernelArg(K, 0, csLongintSize, @FThreadCount);
  Result := Result or clSetKernelArg(K, 1, csLongintSize, @FNumAs);
  Result := Result or clSetKernelArg(K, 2, csLongintSize, @FNumBs);
  Result := Result or clSetKernelArg(K, 3, csLongintSize, @FSize);
  Result := Result or clSetKernelArg(K, 5, csCLMemSize, @FInputBufferAs);
  Result := Result or clSetKernelArg(K, 7, csCLMemSize, @FResultBuffer);
  Result := Result or clSetKernelArg(K, 8, csLongintSize, @pUseBias);
  Result := Result or clSetKernelArg(K, 9, csCLMemSize, @FBiasBuffer);
  if Result <> CL_SUCCESS then exit;

  FBoundMainThreadCount := FThreadCount;
  FBoundMainNumAs := FNumAs;
  FBoundMainNumBs := FNumBs;
  FBoundMainSize := FSize;
  FBoundMainAsBuffer := FInputBufferAs;
  FBoundMainResultBuffer := FResultBuffer;
  FBoundMainUseBias := pUseBias;
  FBoundMainBiasBuffer := FBiasBuffer;
  FMainArgsBound := true;
end;

function TDotProductSharedKernel.BindSinglePassInvariantArgs(): integer;
var
  K: cl_kernel;
begin
  Result := CL_SUCCESS;
  if FSinglePassArgsBound and (FThreadCount = FBoundSPThreadCount) and
    (FNumAs = FBoundSPNumAs) and (FNumBs = FBoundSPNumBs) and
    (FSize = FBoundSPSize) and (FCodesBuffer = FBoundSPCodesBuffer) and
    (FResultBuffer = FBoundSPResultBuffer) and
    (FScalesBuffer = FBoundSPScalesBuffer)
  then exit;

  FSinglePassArgsBound := false;
  K := FSinglePassKernel;
  Result := clSetKernelArg(K, 0, csLongintSize, @FThreadCount);
  Result := Result or clSetKernelArg(K, 1, csLongintSize, @FNumAs);
  Result := Result or clSetKernelArg(K, 2, csLongintSize, @FNumBs);
  Result := Result or clSetKernelArg(K, 3, csLongintSize, @FSize);
  Result := Result or clSetKernelArg(K, 5, csCLMemSize, @FCodesBuffer);
  Result := Result or clSetKernelArg(K, 7, csCLMemSize, @FResultBuffer);
  Result := Result or clSetKernelArg(K, 10, csCLMemSize, @FScalesBuffer);
  if Result <> CL_SUCCESS then exit;

  FBoundSPThreadCount := FThreadCount;
  FBoundSPNumAs := FNumAs;
  FBoundSPNumBs := FNumBs;
  FBoundSPSize := FSize;
  FBoundSPCodesBuffer := FCodesBuffer;
  FBoundSPResultBuffer := FResultBuffer;
  FBoundSPScalesBuffer := FScalesBuffer;
  FSinglePassArgsBound := true;
end;

procedure TDotProductSharedKernel.ComputeInt8(VBs: TNNetVolume;
  pActFN: longint; NewVBs: boolean = true; VBias: TNNetVolume = nil;
  NewVBias: boolean = true; pExternalVBs: cl_mem = nil;
  pExternalVBsIsHalf: boolean = false);
begin
  if not FInt8Ready then
  begin
    ErrorProc('Error: TDotProductSharedKernel.ComputeInt8 without ' +
      'PrepareForComputeInt8.');
    exit;
  end;
  ComputeResidentCodes(VBs, pActFN, NewVBs, VBias, NewVBias, pExternalVBs,
    pExternalVBsIsHalf);
end;

procedure TDotProductSharedKernel.ComputeInt4(VBs: TNNetVolume;
  pActFN: longint; NewVBs: boolean = true; VBias: TNNetVolume = nil;
  NewVBias: boolean = true; pExternalVBs: cl_mem = nil;
  pExternalVBsIsHalf: boolean = false);
begin
  if not FInt4Ready then
  begin
    ErrorProc('Error: TDotProductSharedKernel.ComputeInt4 without ' +
      'PrepareForComputeInt4.');
    exit;
  end;
  ComputeResidentCodes(VBs, pActFN, NewVBs, VBias, NewVBias, pExternalVBs,
    pExternalVBsIsHalf);
end;

function TDotProductSharedKernel.ComputeInt4Residual(VBs: TNNetVolume;
  pActFN: longint; NewVBs: boolean; VBias: TNNetVolume; NewVBias: boolean;
  pExternalVBs: cl_mem; pExternalVBsIsHalf: boolean;
  pResidual, pTarget: cl_mem): boolean;
begin
  Result := false;
  if not FInt4Ready then
  begin
    ErrorProc('Error: TDotProductSharedKernel.ComputeInt4Residual without ' +
      'PrepareForComputeInt4.');
    exit;
  end;
  ComputeResidentCodes(VBs, pActFN, NewVBs, VBias, NewVBias, pExternalVBs,
    pExternalVBsIsHalf, pResidual, pTarget);
  Result := FLastResidualFused;
end;

function TDotProductSharedKernel.PrepareBiasOperand(VBias: TNNetVolume;
  NewVBias: boolean; var err: integer): longint;
var
  NeededBias: csize_t;
begin
  // Fused bias: same contract as Compute (a bias-less caller passes UseBias=0
  // and a NULL buffer the kernel never reads). Resident grow-only buffer,
  // re-uploaded only when NewVBias or just (re)allocated.
  Result := 0;
  if VBias = nil then exit;
  // The kernels read one bias per A row: Bias[row].
  if VBias.Size <> FNumAs then
    raise Exception.Create('TDotProductSharedKernel.PrepareBiasOperand: the ' +
      'bias has ' + IntToStr(VBias.Size) + ' elements, the kernels read one ' +
      'per row (' + IntToStr(FNumAs) + ').');
  NeededBias := VBias.GetMemSize();
  if (FBiasBuffer = nil) or (NeededBias > FCapBias) then
  begin
    if Assigned(FBiasBuffer) then clReleaseMemObject(FBiasBuffer);
    FBiasBuffer := FDotProductKernel.CreateInputBuffer(NeededBias);
    FCapBias := NeededBias;
    FBiasBorrowed := false;
    NewVBias := true; // fresh/grown buffer: force upload regardless of caller
  end;
  if NewVBias and not FBiasBorrowed then
    err := err or FDotProductKernel.WriteBuffer(FBiasBuffer, VBias);
  Result := 1;
end;

procedure TDotProductSharedKernel.ComputeResidentCodes(VBs: TNNetVolume;
  pActFN: longint; NewVBs: boolean; VBias: TNNetVolume; NewVBias: boolean;
  pExternalVBs: cl_mem; pExternalVBsIsHalf: boolean; pResidual: cl_mem;
  pTarget: cl_mem);
var
  err: integer;
  UseBias, UseResidual: longint;
  K, KReduce: cl_kernel;
  BufferBs, ReduceTarget, ReduceResidual: cl_mem;
  Splits, Lanes, RowsPerTile, ColsPerTile, StepsPerSplit: longint;
  Grid: TTiledGemmCodesGrid;
begin
  FLastResidualFused := false;
  if (VBs.Size <> FSize * FNumBs) then
  begin
    ErrorProc('Error: TDotProductSharedKernel.ComputeResidentCodes - VB size: ' +
      IntToStr(VBs.Size) + ' FSize: ' + IntToStr(FSize) +
      ' NumBs:' + IntToStr(FNumBs));
    exit;
  end;
  FActFun := pActFN;
  err := CL_SUCCESS;
  UseBias := PrepareBiasOperand(VBias, NewVBias, err);

  // Binds (FP32) or narrows into (FP16) the B operand the GEMM below reads.
  BufferBs := PrepareBOperand(VBs, NewVBs, pExternalVBs,
    pExternalVBsIsHalf, err);

  // A window of columns: one work-group per (row tile, column tile), each
  // weight code read once per column tile. Only the four arguments below
  // change per call; the FNumBs = 1 decode paths further down are untouched.
  if ShouldUseTiledGemm() and PrepareTiled() then
  begin
    Grid := SelectCodesGrid();
    if Grid = tgcBlock then Splits := 1 else Splits := SelectTiledSplitCount();
    if (Splits > 1) and PrepareTiledSplitK(Splits) then
    begin
      // Raw partials, then the merge: same in-order queue, so no wait.
      StepsPerSplit := TiledGemmStepsPerSplit(FSize, Splits);
      err := err or clSetKernelArg(FTiledSplitKKernel, 3, csLongintSize,
        @StepsPerSplit);
      err := err or clSetKernelArg(FTiledSplitKKernel, 5, csCLMemSize, @BufferBs);
      err := err or clSetKernelArg(FTiledMergeKernel, 2, csLongintSize, @Splits);
      err := err or clSetKernelArg(FTiledMergeKernel, 3, csLongintSize, @FActFun);
      err := err or clSetKernelArg(FTiledMergeKernel, 6, csLongintSize, @UseBias);
      err := err or clSetKernelArg(FTiledMergeKernel, 7, csCLMemSize, @FBiasBuffer);
      if err = CL_SUCCESS then
      begin
        RunTiledGemm(FTiledSplitKKernel, csTiledGemmCodesLanes,
          csTiledGemmCodesRowsPerTile, csTiledGemmCols, Splits);
        FDotProductKernel.RunKernel2D(FTiledMergeKernel, FNumAs, FNumBs);
      end
      else
        ErrorProc('Error: TDotProductSharedKernel.ComputeResidentCodes - ' +
          'failed setting split-K tiled GEMM parameters: ' + IntToStr(err));
      exit;
    end;
    case Grid of
      tgcBlock:
        begin
          K := FTiledBlockKernel;
          Lanes := csTiledGemmBlockLanes;
          RowsPerTile := csTiledGemmBlockRows;
          ColsPerTile := csTiledGemmBlockCols;
        end;
    else
      begin
        K := FTiledKernel;
        Lanes := csTiledGemmCodesLanes;
        RowsPerTile := Lanes * csTiledGemmCodesRowsPerLane;
        ColsPerTile := csTiledGemmCols;
      end;
    end;
    err := err or clSetKernelArg(K, 3, csLongintSize, @FActFun);
    err := err or clSetKernelArg(K, 5, csCLMemSize, @BufferBs);
    err := err or clSetKernelArg(K, 7, csLongintSize, @UseBias);
    err := err or clSetKernelArg(K, 8, csCLMemSize, @FBiasBuffer);
    if err = CL_SUCCESS then
    begin
      RunTiledGemm(K, Lanes, RowsPerTile, ColsPerTile);
    end
    else
    begin
      ErrorProc('Error: TDotProductSharedKernel.ComputeResidentCodes - ' +
        'failed setting tiled GEMM parameters: ' + IntToStr(err));
    end;
    exit;
  end;

  Splits := Int8SplitCount();
  // Int4 has no single-pass kernel: its pass 1 runs with KSplits = 1 instead.
  if FInt4Ready and (not PrepareSplitK(Splits)) then
  begin
    CountOpenCLFailure();
    ErrorProc('Error: TDotProductSharedKernel.ComputeResidentCodes - ' +
      'the device rejected the int4 split-K kernels.');
    exit;
  end;
  if FInt4Ready or ((Splits > 1) and PrepareSplitK(Splits)) then
  begin
    // Pass 1: raw slab sums. Pass 2: reduce, scale, bias, activation. Both on
    // the same in-order queue, so pass 2 is ordered after pass 1 with no wait.
    if FInt4Ready then K := FSplitKInt4Kernel
    else if FFP16Activations then K := FSplitKFP16Kernel
    else K := FSplitKKernel;
    KReduce := FSplitKReduceKernel;
    // Shape, codes, scales, partial and result stay bound across launches of
    // the same shape; only the four arguments below change per call.
    err := err or BindSplitKInvariantArgs(K, KReduce, Splits);
    err := err or clSetKernelArg(K, 5, csCLMemSize, @BufferBs);
    err := err or clSetKernelArg(KReduce, 3, csLongintSize, @FActFun);
    err := err or clSetKernelArg(KReduce, 6, csLongintSize, @UseBias);
    err := err or clSetKernelArg(KReduce, 7, csCLMemSize, @FBiasBuffer);
    // Pass 2 takes the residual add: arguments 5, 9, 10, set only when they
    // change.
    if err = CL_SUCCESS then
    begin
      if Assigned(pResidual) and Assigned(pTarget) then
      begin
        UseResidual := 1;
        ReduceResidual := pResidual;
        ReduceTarget := pTarget;
      end
      else
      begin
        UseResidual := 0;
        ReduceResidual := nil;
        ReduceTarget := FResultBuffer;
      end;
      if ReduceTarget <> FBoundReduceTarget then
      begin
        err := err or clSetKernelArg(KReduce, 5, csCLMemSize, @ReduceTarget);
        FBoundReduceTarget := ReduceTarget;
      end;
      if (UseResidual <> FBoundReduceUseResidual) or
        (ReduceResidual <> FBoundReduceResidual) then
      begin
        err := err or clSetKernelArg(KReduce, 9, csLongintSize, @UseResidual);
        err := err or clSetKernelArg(KReduce, 10, csCLMemSize, @ReduceResidual);
        FBoundReduceUseResidual := UseResidual;
        FBoundReduceResidual := ReduceResidual;
      end;
      // A failed set leaves the bound tuple unknown: bind it all again next time.
      if err <> CL_SUCCESS then FSplitKArgsBound := false;
    end
    else UseResidual := 0;

    if err = CL_SUCCESS then
    begin
      FDotProductKernel.RunKernel3D(K, FNumAs, FNumBs, Splits);
      FDotProductKernel.RunKernel2D(KReduce, FNumAs, FNumBs);
      FLastResidualFused := UseResidual <> 0;
    end
    else
    begin
      ErrorProc('Error: TDotProductSharedKernel.ComputeResidentCodes - ' +
        'failed setting split-K parameters: ' + IntToStr(err));
    end;
    exit;
  end;

  // Same ownership rule as the split-K handles: the injected FInt8Kernel /
  // FFP16Kernel handles are net-wide in the default shared-kernel mode, so
  // argument caching is only sound on a private clone. A quant-mode flip
  // re-runs PrepareForComputeInt8/Int4, whose UnprepareForCompute releases
  // this clone, so FFP16Activations cannot go stale in it.
  if not Assigned(FSinglePassKernel) then
  begin
    if FFP16Activations
      then FSinglePassKernel := FFP16Kernel.CreateKernel('cai_dot_product_int8_h')
      else FSinglePassKernel := FInt8Kernel.CreateKernel('cai_dot_product_int8');
  end;
  K := FSinglePassKernel;
  // Shape, codes, result and scales stay bound across launches; only the four
  // arguments below change per call.
  err := err or BindSinglePassInvariantArgs();
  err := err or clSetKernelArg(K, 4, csLongintSize, @FActFun);
  err := err or clSetKernelArg(K, 6, csCLMemSize, @BufferBs);
  err := err or clSetKernelArg(K, 8, csLongintSize, @UseBias);
  err := err or clSetKernelArg(K, 9, csCLMemSize, @FBiasBuffer);

  if err = CL_SUCCESS then
  begin
    FDotProductKernel.RunKernel2D(K, FNumAs, FNumBs);
  end
  else
  begin
    ErrorProc('Error: TDotProductSharedKernel.ComputeResidentCodes - ' +
      'failed setting parameters: ' + IntToStr(err));
  end;
end;

procedure TDotProductSharedKernel.FinishAndLoadResult(Results: TNNetVolume;
  SaveCPU: TNeuralFloat);
var
  ResultSize: integer;
  err: integer; // error code returned from api calls
  finishTime, startTime: TDateTime;
begin
  ResultSize := FNumAs * FNumBs;
  if (ResultSize > Results.Size) then
  begin
    Results.ReSize(ResultSize,1,1);
    MessageProc
    (
      'Expected Result Size is: ' + IntToStr(ResultSize) +
      ' Found Result Size is:' + IntToStr(Results.Size)
    );
  end;

  if SaveCPU > 0 then
  begin
    //if Random(100)=0 then WriteLn(FPreviousComputeTime:6:4);
    // Time Collection
    if (Random(10)=0) then
    begin
      startTime := now();
      err := FDotProductKernel.ReadBuffer(FResultBuffer, Results);
      finishTime := now();
      FPreviousComputeTime := FPreviousComputeTime * 0.99 + (finishTime - startTime)* 24 * 60 * 60 * 1000 * 0.01;
    end
    else
    begin
      if FPreviousComputeTime*SaveCPU > 1 then // 1 ms
      begin
        Sleep(Floor(FPreviousComputeTime*SaveCPU));
      end;
      err := FDotProductKernel.ReadBuffer(FResultBuffer, Results);
    end;
  end
  else
  begin
    err := FDotProductKernel.ReadBuffer(FResultBuffer, Results);
  end;
  if (err <> CL_SUCCESS) then
  begin
    ErrorProc(' Error reading result buffer:' + IntToStr(err));
  end;
end;

function TNeuralKernel.PrepareKernel(kernelname: string): integer;
begin
  UnprepareKernel();
  FKernel := CreateKernel(kernelname);
  PrepareKernel := CL_SUCCESS;
end;

procedure TNeuralKernel.UnprepareKernel();
begin
  if Assigned(FKernel) then clReleaseKernel(FKernel);
  FKernel := nil;
end;

// Locates neural.cl, returning '' when no candidate exists. The same relative
// candidates are tried twice: first against the current directory, then against
// the directory holding the running binary. The executable-relative pass is what
// lets a program be started from anywhere - the test suite run from the repo
// root, or an example launched by an IDE with its own working directory - since
// otherwise the kernel silently fails to build and every offload returns
// garbage. (Coded by Claude (AI).)
function FindNeuralKernelSource(): string;
const
  // Ordered from the deepest example directory outwards, matching where the
  // binaries this library builds actually sit relative to neural/.
  Candidates: array[0..5] of string = (
    '../../../neural/neural.cl',
    'neural.cl',
    'neural-api/neural/neural.cl',
    '../neural/neural.cl',
    '../../neural/neural.cl',
    'neural/neural.cl'
  );
var
  I: integer;
  ExePath: string;
begin
  for I := Low(Candidates) to High(Candidates) do
  begin
    if FileExists(Candidates[I]) then
    begin
      Result := Candidates[I];
      exit;
    end;
  end;
  ExePath := ExtractFilePath(ParamStr(0));
  if ExePath <> '' then
  begin
    for I := Low(Candidates) to High(Candidates) do
    begin
      if FileExists(ExePath + Candidates[I]) then
      begin
        Result := ExePath + Candidates[I];
        exit;
      end;
    end;
  end;
  Result := '';
end;

constructor TNeuralKernel.Create(pCurrentPlatform: cl_platform_id;
  pCurrentDevice: cl_device_id; kernelname: string = 'cai_dot_product';
  pHideMessages: boolean = false);
var
  KernelSource: string;
begin
  inherited Create();
  // Optionally suppress the routine "clCreateContext/clBuildProgram/
  // clCreateKernel ... OK!" progress chatter emitted while compiling neural.cl:
  // a net enabling OpenCL builds this kernel once, but a process that spins up
  // many nets (or the per-layer benchmark) repeats the whole banner each time.
  // Default false keeps the historical verbose behaviour for existing callers;
  // pass pHideMessages=true to opt in. HideMessages only gags FMessageProc;
  // FErrorProc (build failures, missing neural.cl below) is untouched, so real
  // problems still surface. (Coded by Claude (AI).)
  if pHideMessages then HideMessages();
  SetCurrentPlatform(pCurrentPlatform);
  SetCurrentDevice(pCurrentDevice);

  // Create the OpenCL Kernel Here:
  KernelSource := FindNeuralKernelSource();
  if KernelSource <> '' then
  begin
    CompileProgramFromFile(KernelSource);
  end
  else
  begin
    // Report through ErrorProc, not MessageProc: a missing kernel means the
    // offload silently builds nothing and returns garbage, so this must stay
    // visible even when the routine progress messages are hidden.
    FErrorProc('File neural.cl could not be found.');
  end;
  PrepareKernel(kernelname);
end;

constructor TNeuralKernel.CreateFromProgram(SharedKernel: TEasyOpenCL;
  kernelname: string; pHideMessages: boolean = true;
  pSharedQueue: boolean = true);
begin
  inherited Create();
  // Suppress the per-layer "clCreateKernel ... OK!" chatter by default: a model
  // with many transformer blocks binds the same helper kernel dozens of times.
  if pHideMessages then HideMessages();
  // Borrow the shared kernel's context/program, and its command queue when
  // pSharedQueue. FBorrowedContext/FBorrowedQueue keep the destructor from
  // releasing what it does not own (they outlive this helper). No
  // CompileProgramFromFile call here: neural.cl was already built once when the
  // shared dot-product kernel was created.
  FBorrowedContext := true;
  FBorrowedQueue := pSharedQueue;
  FCurrentPlatform := SharedKernel.CurrentPlatform;
  FCurrentDevice   := SharedKernel.CurrentDevice;
  FContext  := SharedKernel.Context;
  FProg     := SharedKernel.Prog;
  if pSharedQueue then
  begin
    FCommands := SharedKernel.Commands;
    FQueueOwner := SharedKernel.FQueueOwner;
  end
  else FCommands := CreateCommandQueue(); // the command queue is given per kernel
  // Bind our own kernel handle into the shared (already-built) program.
  PrepareKernel(kernelname);
end;

destructor TNeuralKernel.Destroy();
begin
  UnprepareKernel();
  inherited Destroy();
end;

{ TDotProductCL }
constructor TDotProductCL.Create(pCurrentPlatform: cl_platform_id; pCurrentDevice: cl_device_id; kernelname: string = 'cai_dot_product'; pHideMessages: boolean = false);
begin
  inherited Create(pCurrentPlatform, pCurrentDevice, kernelname, pHideMessages);
  FInputBufferAs := nil;
  FInputBufferBs := nil;
  FResultBuffer  := nil;
  FHostInput     := False;

  FNumAs := 0;
  FNumBs := 0;
  FSize := 0;
end;

destructor TDotProductCL.Destroy();
begin
  UnprepareForCompute();

  inherited Destroy();
end;

procedure TDotProductCL.UnprepareForCompute();
begin
  if Assigned(FInputBufferAs) then clReleaseMemObject(FInputBufferAs);
  if Assigned(FInputBufferBs) then clReleaseMemObject(FInputBufferBs);
  if Assigned(FResultBuffer)  then clReleaseMemObject(FResultBuffer);

  FInputBufferAs := nil;
  FInputBufferBs := nil;
  FResultBuffer  := nil;
  UnprepareKernel();
end;

function TDotProductCL.PrepareForCompute(VAs, VBs: TNNetVolume; pSize: longint;
  kernelname: string; GroupSizeA: integer; GroupSizeB: integer): integer;
var
  err: integer; // error code returned from api calls
  UseBiasZero: longint; // this class never fuses bias
  NilBias: cl_mem;
begin
  UnprepareForCompute();

  FNumAs := VAs.Size div pSize;
  FNumBs := VBs.Size div pSize;
  FThreadCount := FNumAs * FNumBs;
  FSize := pSize;
  FGroupSizeA := GroupSizeA;
  FGroupSizeB := GroupSizeB;

  if (FHostInput) then
  begin
    FInputBufferAs := CreateHostInputBuffer(VAs);
    FInputBufferBs := CreateHostInputBuffer(VBs);
  end
  else
  begin
    FInputBufferAs := CreateInputBuffer(VAs);
    FInputBufferBs := CreateInputBuffer(VBs);
  end;
  FResultBuffer  := CreateOutputBuffer(FNumAs * FNumBs * csNeuralFloatSize);
  FPreviousComputeTime := 0;

  err := PrepareKernel(kernelname);

  err := err or clSetKernelArg(FKernel, 0, csLongintSize, @FThreadCount);
  if (err <> CL_SUCCESS) then ErrorProc('0 Error: Failed to set kernel arguments:' + IntToStr(err));

  err := err or clSetKernelArg(FKernel, 1, csLongintSize, @FNumAs);
  if (err <> CL_SUCCESS) then ErrorProc('1 Error: Failed to set kernel arguments:' + IntToStr(err));

  err := err or clSetKernelArg(FKernel, 2, csLongintSize, @FNumBs);
  if (err <> CL_SUCCESS) then ErrorProc('2 Error: Failed to set kernel arguments:' + IntToStr(err));

  err := err or clSetKernelArg(FKernel, 3, csLongintSize, @FSize);
  if (err <> CL_SUCCESS) then ErrorProc('3 Error: Failed to set kernel arguments:' + IntToStr(err));

  err := err or clSetKernelArg(FKernel, 4, csLongintSize, @FActFun);
  if (err <> CL_SUCCESS) then ErrorProc('4 Error: Failed to set kernel arguments:' + IntToStr(err));

  err := err or clSetKernelArg(FKernel, 5, csCLMemSize,  @FInputBufferAs);
  if (err <> CL_SUCCESS) then ErrorProc('5 Error: Failed to set kernel arguments:' + IntToStr(err));

  err := err or clSetKernelArg(FKernel, 6, csCLMemSize,  @FInputBufferBs);
  if (err <> CL_SUCCESS) then ErrorProc('6 Error: Failed to set kernel arguments:' + IntToStr(err));

  err := err or clSetKernelArg(FKernel, 7, csCLMemSize,  @FResultBuffer);
  if (err <> CL_SUCCESS) then ErrorProc('7 Error: Failed to set kernel arguments:' + IntToStr(err));

  // cai_dot_product gained two fused-bias args (8 UseBias, 9 FRowBias). This
  // class never fuses bias, but every arg must be set once before enqueue, so pin
  // UseBias=0 and a NULL bias buffer here (clSetKernelArg copies the value
  // immediately, so the locals are safe). Coded by Claude (AI).
  UseBiasZero := 0;
  NilBias := nil;
  err := err or clSetKernelArg(FKernel, 8, csLongintSize, @UseBiasZero);
  if (err <> CL_SUCCESS) then ErrorProc('8 Error: Failed to set kernel arguments:' + IntToStr(err));
  err := err or clSetKernelArg(FKernel, 9, csCLMemSize, @NilBias);
  if (err <> CL_SUCCESS) then ErrorProc('9 Error: Failed to set kernel arguments:' + IntToStr(err));

  PrepareForCompute := err;
end;

procedure TDotProductCL.Compute(VAs, VBs: TNNetVolume; pActFN: longint);
var
  err: integer;
begin
  if (VAs.Size = FSize * FNumAs) then
  begin
    if (VBs.Size = FSize * FNumBs) then
    begin
      if (FHostInput) then
      begin
        err :=
          //TODO: Fix this refresh.
          //RefreshHostInputBufferCache(FInputBufferAs, VAs.GetMemSize()) or
          //RefreshHostInputBufferCache(FInputBufferBs, VBs.GetMemSize())
          WriteBuffer(FInputBufferAs, VAs) or
          WriteBuffer(FInputBufferBs, VBs);
        ;
      end
      else
      begin
        err :=
          WriteBuffer(FInputBufferAs, VAs) or
          WriteBuffer(FInputBufferBs, VBs);
      end;

      FActFun := pActFN;

      err := err or clSetKernelArg(FKernel, 4, csLongintSize, @FActFun);

      if err = CL_SUCCESS then
      begin

        if (FGroupSizeA > 0) and (FGroupSizeB > 0)  then
        begin
          RunKernel2D(FKernel, FNumAs, FNumBs, FGroupSizeA, FGroupSizeB);
        end
        else
        begin
          RunKernel2D(FKernel, FNumAs, FNumBs);
        end;

      end
      else
      begin
        ErrorProc
        (
          'Error: TDotProductCL.Compute - ' +
          ' Failed setting parameters: ' + IntToStr(err)
        );
      end;
    end
    else
    begin
      ErrorProc
      (
        'Error: TDotProductCL.Compute - VB size: ' +
        IntToStr(VAs.Size) +
        ' FSize: ' + IntToStr(FSize) +
        ' NumBs:' + IntToStr(FNumBs)
      );
    end;
  end
  else
  begin
    ErrorProc
    (
      'Error: TDotProductCL.Compute - VA size: ' +
      IntToStr(VAs.Size) +
      ' FSize: ' + IntToStr(FSize) +
      ' NumAs:' + IntToStr(FNumAs)
    );
  end;
end;

procedure TDotProductCL.FinishAndLoadResult(Results: TNNetVolume; SaveCPU: TNeuralFloat);
var
  ResultSize: integer;
  err: integer; // error code returned from api calls
  finishTime, startTime: TDateTime;
begin
  ResultSize := FNumAs * FNumBs;
  if (ResultSize > Results.Size) then
  begin
    Results.ReSize(ResultSize,1,1);
    MessageProc
    (
      'Expected Result Size is: ' + IntToStr(ResultSize) +
      ' Found Result Size is:' + IntToStr(Results.Size)
    );
  end;

  if SaveCPU > 0 then
  begin
    if (Random(10)=0) then
    begin
      startTime := now();
      err := ReadBuffer(FResultBuffer, Results);
      finishTime := now();
      FPreviousComputeTime := FPreviousComputeTime * 0.99 + (finishTime - startTime)* 24 * 60 * 60 * 1000 * 0.01;
    end
    else
    begin
      if FPreviousComputeTime*SaveCPU > 1 then // 1 ms
      begin
        Sleep(Floor(FPreviousComputeTime*SaveCPU));
      end;
      err := ReadBuffer(FResultBuffer, Results);
    end;
  end
  else
  begin
    err := ReadBuffer(FResultBuffer, Results);
  end;
  if (err <> CL_SUCCESS) then
  begin
    ErrorProc(' Error reading result buffer:' + IntToStr(err));
  end;
end;

{ TEasyOpenCLV }
function TEasyOpenCLV.CreateBuffer(flags: cl_mem_flags; V: TNNetVolume): cl_mem;
begin
  Result := CreateBuffer(flags, V.GetMemSize());
end;

function TEasyOpenCLV.CreateInputBuffer(V: TNNetVolume): cl_mem;
begin
  Result := CreateBuffer(CL_MEM_READ_ONLY, V.GetMemSize());
end;

function TEasyOpenCLV.CreateHostInputBuffer(V: TNNetVolume): cl_mem;
begin
  Result := CreateBuffer(CL_MEM_READ_ONLY or CL_MEM_USE_HOST_PTR, V.GetMemSize(), V.DataPtr);
end;

function TEasyOpenCLV.CreateOutputBuffer(V: TNNetVolume): cl_mem;
begin
  Result := CreateBuffer(CL_MEM_WRITE_ONLY, V.GetMemSize());
end;

function TEasyOpenCLV.CreateBuffer(V: TNNetVolume): cl_mem;
begin
  Result := CreateBuffer(CL_MEM_READ_WRITE, V.GetMemSize());
end;

function TEasyOpenCLV.WriteBuffer(buffer: cl_mem; V: TNNetVolume; blocking: cl_bool): integer;
begin
  Result := WriteBuffer(buffer, V.GetMemSize(), V.DataPtr, blocking);
end;

function TEasyOpenCLV.ReadBuffer(buffer: cl_mem; V: TNNetVolume; blocking: cl_bool): integer;
begin
  Result := ReadBuffer(buffer, V.GetMemSize(), V.DataPtr, blocking);
end;

function TEasyOpenCLV.CreateAndWriteBuffer(V: TNNetVolume; var buffer: cl_mem
  ): integer;
begin
  buffer := CreateBuffer(V);
  Result := WriteBuffer(buffer,V);
end;

function TEasyOpenCLV.CreateAndWriteBuffer(V: TNNetVolume): cl_mem;
begin
  Result := nil;
  CreateAndWriteBuffer(V,Result);
end;

function TEasyOpenCLV.CreateWriteSetArgument(V: TNNetVolume; kernel:cl_kernel; arg_index: cl_uint): cl_mem;
begin
  Result := nil;
  CreateAndWriteBuffer(V, Result);
  clSetKernelArg(kernel, arg_index, csCLMemSize, @Result);
end;

function TEasyOpenCLV.CreateOutputSetArgument(V: TNNetVolume;
  kernel: cl_kernel; arg_index: cl_uint): cl_mem;
begin
  Result := CreateOutputBuffer(V);
  clSetKernelArg(kernel, arg_index, csCLMemSize, @Result);
end;

function TEasyOpenCLV.EnsureBuffer(var buf: cl_mem; var capBytes: {$IFDEF FPC}PtrUInt{$ELSE}UIntPtr{$ENDIF};
  flags: cl_mem_flags; neededBytes: {$IFDEF FPC}PtrUInt{$ELSE}UIntPtr{$ENDIF}): cl_mem;
begin
  // Grow only: reuse the existing allocation whenever it is large enough (a
  // buffer bigger than needed is harmless - WriteBuffer/ReadBuffer move exactly
  // V.GetMemSize() bytes and the kernels are bounded by explicit size args).
  if (buf = nil) or (neededBytes > capBytes) then
  begin
    if Assigned(buf) then clReleaseMemObject(buf);
    buf := CreateBuffer(flags, neededBytes);
    capBytes := neededBytes;
  end;
  Result := buf;
end;

function TEasyOpenCLV.EnsureWriteBuffer(var buf: cl_mem; var capBytes: csize_t;
  V: TNNetVolume; DoWrite: boolean = true; pBlocking: boolean = false): cl_mem;
var
  PreviousBuffer: cl_mem;
begin
  PreviousBuffer := buf;
  // READ_WRITE (not READ_ONLY) so one persistent buffer can back either an
  // input or output role across shapes without flag mismatches.
  Result := EnsureBuffer(buf, capBytes, CL_MEM_READ_WRITE, V.GetMemSize());
  // DoWrite=false leaves the resident device copy in place (weights unchanged),
  // but a fresh handle holds nothing, so the first call and any growth upload
  // whatever the caller asked for.
  if DoWrite or (Result <> PreviousBuffer) then
  begin
    if pBlocking then WriteBuffer(Result, V, CL_TRUE)
    else WriteBuffer(Result, V, CL_FALSE);
  end;
end;

function TEasyOpenCLV.EnsureOutputBuffer(var buf: cl_mem; var capBytes: csize_t;
  V: TNNetVolume): cl_mem;
begin
  Result := EnsureBuffer(buf, capBytes, CL_MEM_READ_WRITE, V.GetMemSize());
end;

{ TEasyOpenCL }
procedure TEasyOpenCL.LoadPlatforms();
var
  err: integer; // error code returned from api calls
  firstpointer, local_platformids: {$IFDEF FPC}pcl_platform_id{$ELSE}ppcl_platform_id{$ENDIF};
  local_platforms: cl_uint;
  i: integer;
  buf: TNeuralStrBuffer;
  bufwritten: csize_t;
  local_platformsM1: integer;
begin
  bufwritten := 0;
  err := clGetPlatformIDs(0, nil, @local_platforms);
  if (err <> CL_SUCCESS) then
  begin
    FErrorProc('Error: Cannot get number of platforms!');
    exit;
  end;
  getmem(local_platformids, local_platforms * sizeof(cl_platform_id));
  firstpointer := local_platformids;
  err := clGetPlatformIDs(local_platforms, local_platformids, nil);
  if (err <> CL_SUCCESS) then
  begin
    FErrorProc('Error: Cannot get platforms!');
    freemem(local_platformids);
    exit;
  end;

  SetLength(FPlatformNames, local_platforms);
  SetLength(FPlatformIds, local_platforms);

  if (local_platforms > 0) then
  begin
    local_platformsM1 := local_platforms - 1;
    for i := 0 to local_platformsM1 do
    begin
      {$IFDEF FPC}
      err := clGetPlatformInfo(local_platformids[i], CL_PLATFORM_NAME, sizeof(buf), @buf, bufwritten);
      FPlatformNames[i] := buf;
      FPlatformIds[i]   := local_platformids[i];
      {$ELSE}
      err := clGetPlatformInfo(local_platformids^, CL_PLATFORM_NAME, sizeof(buf), @buf, @bufwritten);
      FPlatformNames[i] := buf;
      FPlatformIds[i]   := local_platformids^;
      Inc(local_platformids);
      {$ENDIF}
    end;
  end;
  freemem(firstpointer);
end;

procedure TEasyOpenCL.FreeContext();
begin
  // A borrowed context, program or command queue belongs to the shared kernel
  // that created it; releasing one here would tear it out from under every other
  // borrower, so those references are only dropped. (Coded by Claude (AI).)
  if (not FBorrowedQueue) and Assigned(FQueueScratch) then
    clReleaseMemObject(FQueueScratch);
  FQueueScratch := nil;
  FQueueScratchBytes := 0;
  ReleaseProfiledEventRing();
  if (not FBorrowedQueue) and Assigned(FCommands) then
    clReleaseCommandQueue(FCommands);
  FCommands := nil;
  if FBorrowedContext then
  begin
    FProg := nil;
    FContext := nil;
  end
  else
  begin
    if Assigned(FProg) then clReleaseProgram(FProg);
    if Assigned(FContext) then clReleaseContext(FContext);
    FProg := nil;
    FContext := nil;
  end;
end;

type
  // A built program and its context, keyed by everything that changes the build.
  TOpenCLProgramCacheEntry = record
    PlatformId: cl_platform_id;
    DeviceId: cl_device_id;
    CompilerOptions: AnsiString;
    Source: AnsiString;
    Context: cl_context;
    Prog: cl_program;
  end;

var
  // NEURAL_OPENCL_BUILD_LOG prints one build log per process.
  vOpenCLBuildLogPrinted: boolean = false;
  // Each entry holds one reference to its context and program; every
  // TEasyOpenCL compiled from it holds its own. Guarded by the lock below.
  vOpenCLProgramCache: array of TOpenCLProgramCacheEntry;
  vOpenCLProgramCacheLock: TRTLCriticalSection;
  vOpenCLProgramBuilds: integer = 0;
  vOpenCLProgramCacheHits: integer = 0;

function OpenCLProgramBuildCount(): integer;
begin
  EnterCriticalSection(vOpenCLProgramCacheLock);
  Result := vOpenCLProgramBuilds;
  LeaveCriticalSection(vOpenCLProgramCacheLock);
end;

function OpenCLProgramCacheHitCount(): integer;
begin
  EnterCriticalSection(vOpenCLProgramCacheLock);
  Result := vOpenCLProgramCacheHits;
  LeaveCriticalSection(vOpenCLProgramCacheLock);
end;

procedure ClearOpenCLProgramCache();
var
  EntryCnt: integer;
begin
  EnterCriticalSection(vOpenCLProgramCacheLock);
  try
    for EntryCnt := 0 to High(vOpenCLProgramCache) do
    begin
      clReleaseProgram(vOpenCLProgramCache[EntryCnt].Prog);
      clReleaseContext(vOpenCLProgramCache[EntryCnt].Context);
    end;
    SetLength(vOpenCLProgramCache, 0);
  finally
    LeaveCriticalSection(vOpenCLProgramCacheLock);
  end;
end;

// Index of the cache entry built from Source with the current platform, device
// and compiler options; -1 when none. Caller holds vOpenCLProgramCacheLock.
function FindCachedOpenCLProgram(PlatformId: cl_platform_id;
  DeviceId: cl_device_id; const CompilerOptions: AnsiString;
  Source: TNeuralPChar): integer;
var
  EntryCnt, SourceLen: integer;
begin
  SourceLen := {$IFDEF FPC}StrLen{$ELSE}AnsiStrings.StrLen{$ENDIF}(Source);
  for EntryCnt := 0 to High(vOpenCLProgramCache) do
  begin
    if (vOpenCLProgramCache[EntryCnt].PlatformId = PlatformId) and
      (vOpenCLProgramCache[EntryCnt].DeviceId = DeviceId) and
      (Length(vOpenCLProgramCache[EntryCnt].Source) = SourceLen) and
      (vOpenCLProgramCache[EntryCnt].CompilerOptions = CompilerOptions) and
      ({$IFDEF FPC}StrComp{$ELSE}AnsiStrings.StrComp{$ENDIF}(
        TNeuralPChar(vOpenCLProgramCache[EntryCnt].Source), Source) = 0) then
    begin
      Result := EntryCnt;
      exit;
    end;
  end;
  Result := -1;
end;

procedure TEasyOpenCL.CompileProgram();
var
  localKernelSource: TNeuralPChar;
  errorlog, localCompilerOptions: TNeuralPChar;
  err: integer; // error code returned from api calls
  errorlogstr: TNeuralStrBuffer;
  loglen: csize_t;
  CacheIdx: integer;
  SavedExMask: TFPUExceptionMask;
begin
  err := 0;
  FreeContext();

  // GetText/StrNew return a caller-owned copy of the source: the try/finally
  // below disposes it on every exit path, early error returns included.
  {$IFDEF FPC}
  localKernelSource := FOpenCLProgramSource.GetText();
  {$ELSE}
  localKernelSource := AnsiStrings.StrNew(PAnsiChar(AnsiString(FOpenCLProgramSource.Text)));
  {$ENDIF}
  EnterCriticalSection(vOpenCLProgramCacheLock);
  try
    // Every TNNet.EnableOpenCL compiles neural.cl: reuse the context and the
    // built program, and give this instance its own command queue.
    CacheIdx := FindCachedOpenCLProgram(FCurrentPlatform, FCurrentDevice,
      FCompilerOptions, localKernelSource);
    if CacheIdx >= 0 then
    begin
      FContext := vOpenCLProgramCache[CacheIdx].Context;
      clRetainContext(FContext);
      FProg := vOpenCLProgramCache[CacheIdx].Prog;
      clRetainProgram(FProg);
      FCommands := CreateCommandQueue();
      Inc(vOpenCLProgramCacheHits);
      FMessageProc('OpenCL program reused from the process cache.');
      exit;
    end;

    // Create a compute context
    FContext := CreateContext();
    if FContext = nil then exit;

    // Create a command queue
    FCommands := CreateCommandQueue();

    // Create the compute program from the source buffer
    {$IFDEF FPC}
    FProg := clCreateProgramWithSource(context, 1, PPChar(@localKernelSource), nil,  err);
    {$ELSE}
    FProg := clCreateProgramWithSource(context, 1, PPAnsiChar(@localKernelSource), nil,  @err);
    {$ENDIF}
    if FProg = nil then
    begin
      FMessageProc(localKernelSource);
      FErrorProc('Error: Failed to create compute program:' + IntToStr(err));
      exit;
    end
    else
      FMessageProc('clCreateProgramWithSource OK!');

    localCompilerOptions := {$IFDEF FPC}StrAlloc{$ELSE}AnsiStrAlloc{$ENDIF}(length(FCompilerOptions)+1);
    {$IFDEF FPC}StrPCopy{$ELSE}AnsiStrings.StrPCopy{$ENDIF}(localCompilerOptions,FCompilerOptions);

    // Build the program executable. NVIDIA's PTX JIT compares against NaN while
    // compiling; with FPC's unmasked invalid-op trap that is an EInvalidOp.
    SavedExMask := GetExceptionMask();
    SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow,
      exUnderflow, exPrecision]);
    try
      err := clBuildProgram(FProg, 0, nil, localCompilerOptions, nil, nil);
    finally
      SetExceptionMask(SavedExMask);
    end;
    Inc(vOpenCLProgramBuilds);

    {$IFDEF FPC}StrDispose{$ELSE}AnsiStrings.StrDispose{$ENDIF}(localCompilerOptions);

    if (err <> CL_SUCCESS) then
    begin
      // The log goes into the whole buffer from index 0; the last byte is
      // forced to #0 so the PChar terminates even on a driver that fills it.
      errorlogstr[0] := #0;
      errorlog := @errorlogstr[0];
      loglen := SizeOf(errorlogstr);
      clGetProgramBuildInfo(FProg, FCurrentDevice, CL_PROGRAM_BUILD_LOG, SizeOf(errorlogstr), errorlog, {$IFDEF FPC}loglen{$ELSE}@loglen{$ENDIF});
      errorlogstr[High(errorlogstr)] := #0;
      FErrorProc('Error: Failed to build program executable:' + IntToStr(err) + ' ' + errorlog);
      exit;
    end
    else
    begin
      FMessageProc('clBuildProgram OK!');
      CacheIdx := Length(vOpenCLProgramCache);
      SetLength(vOpenCLProgramCache, CacheIdx + 1);
      vOpenCLProgramCache[CacheIdx].PlatformId := FCurrentPlatform;
      vOpenCLProgramCache[CacheIdx].DeviceId := FCurrentDevice;
      vOpenCLProgramCache[CacheIdx].CompilerOptions := FCompilerOptions;
      vOpenCLProgramCache[CacheIdx].Source := AnsiString(localKernelSource);
      vOpenCLProgramCache[CacheIdx].Context := FContext;
      vOpenCLProgramCache[CacheIdx].Prog := FProg;
      clRetainContext(FContext);
      clRetainProgram(FProg);
      // NEURAL_OPENCL_BUILD_LOG prints the first successful build's log (with
      // -cl-nv-verbose, NVIDIA's register use); TNNet builds with messages
      // hidden, so the opt-in bypasses FMessageProc.
      if (not vOpenCLBuildLogPrinted) and
        (GetEnvironmentVariable('NEURAL_OPENCL_BUILD_LOG') <> '') then
      begin
        vOpenCLBuildLogPrinted := true;
        DefaultMessageProc('OpenCL build log: ' + BuildLog());
      end;
    end;
  finally
    LeaveCriticalSection(vOpenCLProgramCacheLock);
    {$IFDEF FPC}StrDispose{$ELSE}AnsiStrings.StrDispose{$ENDIF}(localKernelSource);
  end;
end;

procedure TEasyOpenCL.printDevicesInfo();
var
  local_devices: TDeviceNames;
  local_deviceids: TDevices;
  i, j, k: integer;
  buf: TNeuralStrBuffer;
  bufwritten: csize_t;
  FPlatformIdsHi, platform_str_infoHi, device_str_infoHi: integer;
  device_word_infoHi, local_deviceidsHi: integer;
begin
  bufwritten := 0;
  platform_str_infoHi := high(platform_str_info);
  device_str_infoHi := high(device_str_info);
  device_word_infoHi := high(device_word_info);
  if GetPlatformCount()>0 then
  begin
    FPlatformIdsHi := High(FPlatformIds);
    for i := Low(FPlatformIds) to FPlatformIdsHi do
    begin
      FMessageProc('Platform info: ' + IntToStr(i) + ' ---------------------');
      for k := low(platform_str_info) to platform_str_infoHi do
      begin
        clGetPlatformInfo(FPlatformIds[i], platform_str_info[k].id, sizeof(buf), @buf, {$IFDEF FPC}bufwritten{$ELSE}@bufwritten{$ENDIF});
        MessageProc(platform_str_info[k].Name + ': ' + buf);
      end;

      GetDevicesFromPlatform(FPlatformIds[i], local_devices, local_deviceids);

      if Length(local_devices)>0 then
      begin
        local_deviceidsHi := High(local_deviceids);
        for j := Low(local_deviceids) to local_deviceidsHi do
        begin
          MessageProc('Device info: ' + IntToStr(j) + ' ------------');
          for k := low(device_str_info) to device_str_infoHi do
          begin
            clGetDeviceInfo(local_deviceids[j], device_str_info[k].id, sizeof(buf), @buf, {$IFDEF FPC}bufwritten{$ELSE}@bufwritten{$ENDIF});
            MessageProc(device_str_info[k].Name + ': ' + buf);
          end;

          for k := low(device_word_info) to device_word_infoHi do
          begin
            clGetDeviceInfo(local_deviceids[j], device_word_info[k].id, sizeof(buf), @buf, {$IFDEF FPC}bufwritten{$ELSE}@bufwritten{$ENDIF});
            MessageProc(device_word_info[k].Name + ': ' + IntToStr(pdword(@buf)^));
          end;
        end;
      end;
    end;
  end;
end;

function TEasyOpenCL.GetPlatformCount(): integer;
begin
  Result := Length(FPlatformNames);
end;

function TEasyOpenCL.GetDeviceCount(): integer;
begin
  Result := Length(FDeviceNames);
end;

procedure TEasyOpenCL.GetDevicesFromPlatform(PlatformId: cl_platform_id; out pDeviceNames: TDeviceNames; out pDevices: TDevices);
var
  err: integer; // error code returned from api calls
  local_devices: cl_uint;
  firstpointer, local_deviceids: {$IFDEF FPC}pcl_device_id{$ELSE}ppcl_device_id{$ENDIF};
  j: integer;
  buf: TNeuralStrBuffer;
  bufwritten: csize_t;
  local_devicesM1: integer;
begin
  bufwritten := 0;
  err := clGetDeviceIDs(PlatformId, CL_DEVICE_TYPE_ALL, 0, nil, @local_devices);
  if (err <> CL_SUCCESS) then
  begin
    FErrorProc('ERROR: Cannot get number of devices for platform.');
  end
  else
  begin
    SetLength(pDeviceNames, local_devices);
    SetLength(pDevices, local_devices);

    getmem(local_deviceids, local_devices * sizeof(cl_device_id));
    firstpointer := local_deviceids;
    err := clGetDeviceIDs(PlatformId, CL_DEVICE_TYPE_ALL, local_devices, local_deviceids, nil);

    if (local_devices > 0) then
    begin
      local_devicesM1 := local_devices - 1;
      for j := 0 to local_devicesM1 do
      begin
        {$IFDEF FPC}
        err := clGetDeviceInfo(local_deviceids[j], CL_DEVICE_NAME, sizeof(buf), @buf, bufwritten);
        pDeviceNames[j] := buf;
        pDevices[j] := local_deviceids[j];
        {$ELSE}
        err := clGetDeviceInfo(local_deviceids^, CL_DEVICE_NAME, sizeof(buf), @buf, @bufwritten);
        pDeviceNames[j] := buf;
        pDevices[j] := local_deviceids^;
        Inc(local_deviceids);
        {$ENDIF}
      end;
    end;
    freemem(firstpointer);
  end;
end;

procedure TEasyOpenCL.SetCurrentPlatform(pPlatformId: cl_platform_id);
begin
  FCurrentPlatform := pPlatformId;
  GetDevicesFromPlatform(pPlatformId, FDeviceNames, FDevices);
end;

procedure TEasyOpenCL.SetCurrentDevice(pDeviceId: cl_device_id);
begin
  FCurrentDevice := pDeviceId;
  FMaxComputeUnits := 0;
  FMaxWorkGroupSize := 0;
  FLocalMemSize := 0;
end;

function TEasyOpenCL.SelectPlatformAndDevice(var PlatformIdx,
  DeviceIdx: integer; out Problem: string): boolean;
begin
  Result := false;
  Problem := '';
  if GetPlatformCount() = 0 then
  begin
    Problem := 'no OpenCL platform found';
    exit;
  end;
  if (PlatformIdx < 0) or (PlatformIdx >= GetPlatformCount()) then
    PlatformIdx := 0;
  SetCurrentPlatform(FPlatformIds[PlatformIdx]);
  if GetDeviceCount() = 0 then
  begin
    Problem := 'no OpenCL device on platform ' + FPlatformNames[PlatformIdx];
    exit;
  end;
  if (DeviceIdx < 0) or (DeviceIdx >= GetDeviceCount()) then DeviceIdx := 0;
  SetCurrentDevice(FDevices[DeviceIdx]);
  Result := true;
end;

procedure TEasyOpenCL.CompileProgramFromFile(filename: string);
begin
  if FileExists(filename) then
  begin
    FOpenCLProgramSource.LoadFromFile(filename);
    CompileProgram();
  end
  else
  begin
    ErrorProc('File not found:' + filename);
  end;
end;

procedure TEasyOpenCL.CompileProgram(programsource: TStrings);
begin
  FOpenCLProgramSource.Text := programsource.Text;
  CompileProgram();
end;

procedure TEasyOpenCL.CompileProgram(programsource: string);
begin
  FOpenCLProgramSource.Text := programsource;
  CompileProgram();
end;

function TEasyOpenCL.CreateContext(): cl_context;
var
  err: integer; // error code returned from api calls
begin
  err := 0;
  Result := clCreateContext(nil, 1, @FCurrentDevice, nil, nil, {$IFDEF FPC}err{$ELSE}@err{$ENDIF});

  if Result = nil then
  begin
    FErrorProc('Error: Failed to create a compute context:' + IntToStr(err));
    exit;
  end
  else
    FMessageProc('clCreateContext OK!');
end;

function TEasyOpenCL.CreateCommandQueue(): cl_command_queue;
var
  err: integer; // error code returned from api calls
  QueueProperties: cl_command_queue_properties;
begin
  QueueProperties := 0;
  ReleaseProfiledEventRing();
  if OpenCLEventProfiling() then
  begin
    QueueProperties := CL_QUEUE_PROFILING_ENABLE;
    SetLength(FProfiledEvents, csOpenCLProfiledEventRing);
    SetLength(FProfiledKernels, csOpenCLProfiledEventRing);
    FProfiledEventCount := 0;
    EnterCriticalSection(vOpenCLKernelProfileLock);
    vOpenCLProfiledQueueOwners.Add(Self);
    LeaveCriticalSection(vOpenCLKernelProfileLock);
  end;
  // FPC's cl.pp mistypes clCreateCommandQueue's errcode_ret as a by-value
  // cl_int instead of a pointer, so whatever err holds is passed to the driver
  // as the address it writes the status to. Zero means "no status wanted": any
  // other value makes the driver write to a wild pointer and segfault.
  err := 0;
  Result := clCreateCommandQueue(context, FCurrentDevice, QueueProperties,
    {$IFDEF FPC}err{$ELSE}@err{$ENDIF});
  if Result = nil then
  begin
    FErrorProc('Error: Failed to create a command queue.');
    exit;
  end
  else
    FMessageProc('clCreateCommandQueue OK!');
end;

function TEasyOpenCL.CreateBuffer(flags: cl_mem_flags; size: csize_t; ptr: Pointer = nil): cl_mem;
begin
  Result := TryCreateBuffer(flags, size, ptr);
  if Result = nil then CountOpenCLFailure();
end;

function TEasyOpenCL.TryCreateBuffer(flags: cl_mem_flags; size: csize_t; ptr: Pointer = nil): cl_mem;
var
  err: integer; // error code returned from api calls
begin
  err := 0;
  Result := clCreateBuffer(FContext, flags, size, ptr, {$IFDEF FPC}err{$ELSE}@err{$ENDIF});

  if (err <> CL_SUCCESS) or (Result = nil) then
  begin
    FErrorProc('clCreateBuffer :'+ IntToStr(err)+ ' Size:'+ IntToStr(size)+' bytes.');
    if Assigned(Result) then clReleaseMemObject(Result);
    Result := nil;
  end;
end;

function TEasyOpenCL.MapBuffer(buffer: cl_mem; cb: csize_t;
  map_flags: cl_map_flags;
  blocking: cl_bool): Pointer;
var
  err: integer; // error code returned from api calls
begin
  err := 0;
  Result := clEnqueueMapBuffer(FCommands, buffer, blocking, map_flags, {offset=}0, cb,
    {num_events=}0, {events_list=}nil, {event=}nil, {$IFDEF FPC}err{$ELSE}@err{$ENDIF});
  if (err <> CL_SUCCESS) then
  begin
    CountOpenCLFailure();
    FErrorProc('clEnqueueMapBuffer :'+ IntToStr(err)+ ' Size:'+ IntToStr(cb)+' bytes.');
  end;
end;

function TEasyOpenCL.MapHostInputBuffer(buffer: cl_mem; cb: csize_t): Pointer;
begin
  Result := MapBuffer(buffer, cb, {map_flags=}CL_MAP_READ, {blocking=}CL_TRUE);
end;

function TEasyOpenCL.UnmapMemObject(buffer: cl_mem; mapped_ptr: Pointer): cl_int;
begin
  Result := clEnqueueUnmapMemObject(FCommands, buffer, mapped_ptr, {num_events=}0, {events_list=}nil, {event=}nil);
  if (Result <> CL_SUCCESS) then
  begin
    CountOpenCLFailure();
    FErrorProc('UnmapMemObject :'+ IntToStr(Result)+'.');
  end;
end;

function TEasyOpenCL.RefreshHostInputBufferCache(buffer: cl_mem; cb: csize_t
  ): cl_int;
var
  mapped_ptr: Pointer;
begin
  mapped_ptr := MapHostInputBuffer(buffer, cb);
  Result := UnmapMemObject(buffer, mapped_ptr);
end;

procedure AddOpenCLTransferCounts(var Total: TOpenCLTransferCounts;
  const Counts: TOpenCLTransferCounts);
begin
  Inc(Total.UploadCount, Counts.UploadCount);
  Inc(Total.UploadBytes, Counts.UploadBytes);
  Inc(Total.DownloadCount, Counts.DownloadCount);
  Inc(Total.DownloadBytes, Counts.DownloadBytes);
end;

procedure AddOpenCLTransferDelta(var Total: TOpenCLTransferCounts;
  const After, Before: TOpenCLTransferCounts);
begin
  Inc(Total.UploadCount, After.UploadCount - Before.UploadCount);
  Inc(Total.UploadBytes, After.UploadBytes - Before.UploadBytes);
  Inc(Total.DownloadCount, After.DownloadCount - Before.DownloadCount);
  Inc(Total.DownloadBytes, After.DownloadBytes - Before.DownloadBytes);
end;

function OpenCLProcessTransferTotals(): TOpenCLTransferCounts;
begin
  Result.UploadCount := NeuralAtomicRead64(OpenCLProcessTransfers.UploadCount);
  Result.UploadBytes := NeuralAtomicRead64(OpenCLProcessTransfers.UploadBytes);
  Result.DownloadCount :=
    NeuralAtomicRead64(OpenCLProcessTransfers.DownloadCount);
  Result.DownloadBytes :=
    NeuralAtomicRead64(OpenCLProcessTransfers.DownloadBytes);
end;

procedure CountOpenCLUpload(Bytes: csize_t);
begin
  Inc(OpenCLThreadTransfers.UploadCount);
  Inc(OpenCLThreadTransfers.UploadBytes, Bytes);
  NeuralAtomicAdd64(OpenCLProcessTransfers.UploadCount, 1);
  NeuralAtomicAdd64(OpenCLProcessTransfers.UploadBytes, Bytes);
end;

procedure CountOpenCLDownload(Bytes: csize_t);
begin
  Inc(OpenCLThreadTransfers.DownloadCount);
  Inc(OpenCLThreadTransfers.DownloadBytes, Bytes);
  NeuralAtomicAdd64(OpenCLProcessTransfers.DownloadCount, 1);
  NeuralAtomicAdd64(OpenCLProcessTransfers.DownloadBytes, Bytes);
end;

function TEasyOpenCL.WriteBuffer(buffer: cl_mem; cb: csize_t; ptr: Pointer; blocking: cl_bool): integer;
begin
  if OpenCLTransferCounting then CountOpenCLUpload(cb);
  Result := clEnqueueWriteBuffer(FCommands, buffer, blocking, 0, cb, ptr, 0, nil, nil);
  // Counted after the enqueue, so any count a reader sees is already queued.
  if blocking = CL_FALSE then
    {$IFDEF FPC}InterLockedIncrement{$ELSE}AtomicIncrement{$ENDIF}(
      FQueueOwner.FUploadsEnqueued);
  if (Result <> CL_SUCCESS) then
  begin
    CountOpenCLFailure();
    FErrorProc('clEnqueueWriteBuffer :'+ IntToStr(Result)+ ' Size:'+ IntToStr(cb)+' bytes.');
  end;
end;

function TEasyOpenCL.ReadBuffer(buffer: cl_mem; cb: csize_t; ptr: Pointer; blocking: cl_bool): integer;
var
  UploadCount: LongInt;
begin
  if OpenCLTransferCounting then CountOpenCLDownload(cb);
  UploadCount := UploadsEnqueuedNow();
  Result := clEnqueueReadBuffer(FCommands, buffer, blocking, 0, cb, ptr, 0, nil, nil);
  if (Result = CL_SUCCESS) and (blocking <> CL_FALSE) then
    MarkUploadsCompleted(UploadCount);
  if (Result <> CL_SUCCESS) then
  begin
    CountOpenCLFailure();
    if (Result = CL_OUT_OF_RESOURCES)
    then FErrorProc('ERROR: Out of computing resources - probably out of memory.')
    else FErrorProc('ERROR: Failed to read output array: ' + IntToStr(Result));
  end
end;

function TEasyOpenCL.WriteBufferAt(buffer: cl_mem; offsetBytes, cb: csize_t; ptr: Pointer; blocking: cl_bool): integer;
begin
  if OpenCLTransferCounting then CountOpenCLUpload(cb);
  Result := clEnqueueWriteBuffer(FCommands, buffer, blocking, offsetBytes, cb, ptr, 0, nil, nil);
  if blocking = CL_FALSE then
    {$IFDEF FPC}InterLockedIncrement{$ELSE}AtomicIncrement{$ENDIF}(
      FQueueOwner.FUploadsEnqueued);
  if (Result <> CL_SUCCESS) then
  begin
    CountOpenCLFailure();
    FErrorProc('ERROR: Failed to write buffer slice: ' + IntToStr(Result) +
      ' Offset:' + IntToStr(offsetBytes) + ' Size:' + IntToStr(cb) + ' bytes.');
  end;
end;

function TEasyOpenCL.ReadBufferAt(buffer: cl_mem; offsetBytes, cb: csize_t; ptr: Pointer; blocking: cl_bool): integer;
var
  UploadCount: LongInt;
begin
  if OpenCLTransferCounting then CountOpenCLDownload(cb);
  UploadCount := UploadsEnqueuedNow();
  Result := clEnqueueReadBuffer(FCommands, buffer, blocking, offsetBytes, cb, ptr, 0, nil, nil);
  if (Result = CL_SUCCESS) and (blocking <> CL_FALSE) then
    MarkUploadsCompleted(UploadCount);
  if (Result <> CL_SUCCESS) then
  begin
    CountOpenCLFailure();
    FErrorProc('ERROR: Failed to read buffer slice: ' + IntToStr(Result) +
      ' Offset:' + IntToStr(offsetBytes) + ' Size:' + IntToStr(cb) + ' bytes.');
  end;
end;

function TEasyOpenCL.CopyBuffer(src, dst: cl_mem; cb: csize_t;
  dstOffsetBytes: csize_t; srcOffsetBytes: csize_t): integer;
begin
  Result := clEnqueueCopyBuffer(FCommands, src, dst, srcOffsetBytes,
    dstOffsetBytes, cb, 0, nil, nil);
  if (Result <> CL_SUCCESS) then
  begin
    CountOpenCLFailure();
    FErrorProc('ERROR: Failed to copy buffer: ' + IntToStr(Result) +
      ' Size:' + IntToStr(cb) + ' bytes.');
  end;
end;

function TEasyOpenCL.CreateInputBuffer(size: csize_t): cl_mem;
begin
  Result := CreateBuffer(CL_MEM_READ_ONLY,size);
end;

function TEasyOpenCL.CreateHostInputBuffer(size: csize_t; ptr: Pointer): cl_mem;
begin
  Result := CreateBuffer(CL_MEM_READ_ONLY or CL_MEM_USE_HOST_PTR, size, ptr);
end;

function TEasyOpenCL.CreateOutputBuffer(size: csize_t): cl_mem;
begin
  Result := CreateBuffer(CL_MEM_WRITE_ONLY,size);
end;

function TEasyOpenCL.CreateBuffer(size: csize_t): cl_mem;
begin
  Result := CreateBuffer(CL_MEM_READ_WRITE,size);
end;

function TEasyOpenCL.CreateKernel(kernelname: string): cl_kernel;
var
  localKernelName: TNeuralPChar;
  err: integer; // error code returned from api calls
begin
  err := 0;
  localKernelName := {$IFDEF FPC}StrAlloc{$ELSE}AnsiStrAlloc{$ENDIF}(length(kernelname)+1);
  {$IFDEF FPC}StrPCopy{$ELSE}AnsiStrings.StrPCopy{$ENDIF}(localKernelName,kernelname);

  // Create the compute kernel in the program we wish to run
  Result := clCreateKernel(prog, localKernelName, {$IFDEF FPC}err{$ELSE}@err{$ENDIF});
  if (Result = nil) or (err <> CL_SUCCESS) then
  begin
    FErrorProc('Error: Failed to create compute kernel:'+kernelname);
  end
  else
  begin
    FMessageProc('clCreateKernel '+kernelname+' OK!');
  end;
  {$IFDEF FPC}StrDispose{$ELSE}AnsiStrings.StrDispose{$ENDIF}(localKernelName);
end;

function TEasyOpenCL.DeviceMaxComputeUnits(): integer;
var
  Units: cl_uint;
  BytesWritten: csize_t;
begin
  Result := FMaxComputeUnits;
  if Result > 0 then exit;
  Result := 1;
  if FCurrentDevice = nil then exit;
  Units := 0;
  if clGetDeviceInfo(FCurrentDevice, CL_DEVICE_MAX_COMPUTE_UNITS,
    SizeOf(Units), @Units, {$IFDEF FPC}BytesWritten{$ELSE}@BytesWritten{$ENDIF}) = CL_SUCCESS then
  begin
    if Units > 0 then Result := Units;
  end;
  FMaxComputeUnits := Result;
end;

function TEasyOpenCL.DeviceMaxWorkGroupSize(): integer;
var
  GroupSize: csize_t;
  BytesWritten: csize_t;
begin
  Result := FMaxWorkGroupSize;
  if Result > 0 then exit;
  Result := 1;
  if FCurrentDevice = nil then exit;
  GroupSize := 0;
  if clGetDeviceInfo(FCurrentDevice, CL_DEVICE_MAX_WORK_GROUP_SIZE,
    SizeOf(GroupSize), @GroupSize, {$IFDEF FPC}BytesWritten{$ELSE}@BytesWritten{$ENDIF}) = CL_SUCCESS then
  begin
    if GroupSize > 0 then Result := GroupSize;
  end;
  FMaxWorkGroupSize := Result;
end;

function TEasyOpenCL.DeviceLocalMemSize(): integer;
const
  csLocalMemFallbackBytes = 16384;
var
  LocalBytes: cl_ulong;
  BytesWritten: csize_t;
begin
  Result := FLocalMemSize;
  if Result > 0 then exit;
  Result := csLocalMemFallbackBytes;
  if FCurrentDevice = nil then exit;
  LocalBytes := 0;
  if clGetDeviceInfo(FCurrentDevice, CL_DEVICE_LOCAL_MEM_SIZE,
    SizeOf(LocalBytes), @LocalBytes, {$IFDEF FPC}BytesWritten{$ELSE}@BytesWritten{$ENDIF}) = CL_SUCCESS then
  begin
    if LocalBytes > 0 then
    begin
      if LocalBytes > MaxInt then Result := MaxInt else Result := LocalBytes;
    end;
  end;
  FLocalMemSize := Result;
end;

function TEasyOpenCL.KernelMaxWorkGroupSize(pKernel: cl_kernel): integer;
var
  GroupSize: csize_t;
  BytesWritten: csize_t;
begin
  Result := 0;
  if (FCurrentDevice = nil) or (pKernel = nil) then exit;
  GroupSize := 0;
  if clGetKernelWorkGroupInfo(pKernel, FCurrentDevice, CL_KERNEL_WORK_GROUP_SIZE,
    SizeOf(GroupSize), @GroupSize, @BytesWritten) = CL_SUCCESS then
    Result := GroupSize;
end;

function TEasyOpenCL.KernelLocalMemSize(pKernel: cl_kernel): integer;
var
  LocalBytes: cl_ulong;
  BytesWritten: csize_t;
begin
  Result := 0;
  if (FCurrentDevice = nil) or (pKernel = nil) then exit;
  LocalBytes := 0;
  if clGetKernelWorkGroupInfo(pKernel, FCurrentDevice, CL_KERNEL_LOCAL_MEM_SIZE,
    SizeOf(LocalBytes), @LocalBytes, @BytesWritten) = CL_SUCCESS then
  begin
    if LocalBytes > MaxInt then Result := MaxInt else Result := LocalBytes;
  end;
end;

function TEasyOpenCL.KernelPrivateMemSize(pKernel: cl_kernel): int64;
const
  // CL_KERNEL_PRIVATE_MEM_SIZE (OpenCL 1.1), absent from the FPC cl unit.
  csCLKernelPrivateMemSize = $11B4;
var
  PrivateBytes: cl_ulong;
  BytesWritten: csize_t;
begin
  Result := -1;
  if (FCurrentDevice = nil) or (pKernel = nil) then exit;
  PrivateBytes := 0;
  if clGetKernelWorkGroupInfo(pKernel, FCurrentDevice, csCLKernelPrivateMemSize,
    SizeOf(PrivateBytes), @PrivateBytes, @BytesWritten) = CL_SUCCESS then
    Result := PrivateBytes;
end;

function TEasyOpenCL.SaveProgramBinary(const FileName: string): boolean;
var
  DeviceCount: cl_uint;
  BinarySizes: array of csize_t;
  Binaries: array of PByte;
  BytesWritten: csize_t;
  DeviceIdx, ProgramDeviceIdx: integer;
  ProgramDevices: array of cl_device_id;
  BinaryStream: TFileStream;
begin
  Result := false;
  if FProg = nil then exit;
  DeviceCount := 0;
  if clGetProgramInfo(FProg, CL_PROGRAM_NUM_DEVICES, SizeOf(DeviceCount),
    @DeviceCount, {$IFDEF FPC}BytesWritten{$ELSE}@BytesWritten{$ENDIF})
    <> CL_SUCCESS then exit;
  if DeviceCount = 0 then exit;
  SetLength(ProgramDevices, DeviceCount);
  SetLength(BinarySizes, DeviceCount);
  SetLength(Binaries, DeviceCount);
  if clGetProgramInfo(FProg, CL_PROGRAM_DEVICES,
    DeviceCount * SizeOf(cl_device_id), @ProgramDevices[0],
    {$IFDEF FPC}BytesWritten{$ELSE}@BytesWritten{$ENDIF}) <> CL_SUCCESS then exit;
  if clGetProgramInfo(FProg, CL_PROGRAM_BINARY_SIZES,
    DeviceCount * SizeOf(csize_t), @BinarySizes[0],
    {$IFDEF FPC}BytesWritten{$ELSE}@BytesWritten{$ENDIF}) <> CL_SUCCESS then exit;
  ProgramDeviceIdx := 0;
  for DeviceIdx := 0 to DeviceCount - 1 do
  begin
    if ProgramDevices[DeviceIdx] = FCurrentDevice then
      ProgramDeviceIdx := DeviceIdx;
    if BinarySizes[DeviceIdx] > 0
      then Binaries[DeviceIdx] := GetMem(BinarySizes[DeviceIdx])
      else Binaries[DeviceIdx] := nil;
  end;
  try
    if (BinarySizes[ProgramDeviceIdx] = 0) or
      (clGetProgramInfo(FProg, CL_PROGRAM_BINARIES, DeviceCount * SizeOf(PByte),
       @Binaries[0], {$IFDEF FPC}BytesWritten{$ELSE}@BytesWritten{$ENDIF})
       <> CL_SUCCESS) then exit;
    BinaryStream := TFileStream.Create(FileName, fmCreate);
    try
      BinaryStream.WriteBuffer(Binaries[ProgramDeviceIdx]^,
        BinarySizes[ProgramDeviceIdx]);
    finally
      BinaryStream.Free;
    end;
    Result := true;
  finally
    for DeviceIdx := 0 to DeviceCount - 1 do
      if Binaries[DeviceIdx] <> nil then FreeMem(Binaries[DeviceIdx]);
  end;
end;

function TEasyOpenCL.BuildLog(): string;
var
  LogBytes: csize_t;
  LogText: AnsiString;
begin
  Result := '';
  if FProg = nil then exit;
  LogBytes := 0;
  if (clGetProgramBuildInfo(FProg, FCurrentDevice, CL_PROGRAM_BUILD_LOG, 0,
    nil, {$IFDEF FPC}LogBytes{$ELSE}@LogBytes{$ENDIF}) <> CL_SUCCESS) or
    (LogBytes < 2) then exit;
  SetLength(LogText, LogBytes);
  if clGetProgramBuildInfo(FProg, FCurrentDevice, CL_PROGRAM_BUILD_LOG,
    LogBytes, @LogText[1], {$IFDEF FPC}LogBytes{$ELSE}@LogBytes{$ENDIF})
    <> CL_SUCCESS then exit;
  SetLength(LogText,
    {$IFDEF FPC}StrLen{$ELSE}AnsiStrings.StrLen{$ENDIF}(PAnsiChar(LogText)));
  Result := string(LogText);
end;

procedure CappedPowerOfTwoLocalSizes(const GlobalSizes: array of csize_t;
  var LocalSizes: array of csize_t; pCap: csize_t);
var
  DimPos, MaxDimPos: integer;
  LocalProduct, DimLocalSize: csize_t;
begin
  LocalProduct := 1;
  MaxDimPos := High(GlobalSizes);
  for DimPos := 0 to MaxDimPos do
  begin
    DimLocalSize := 1;
    while (GlobalSizes[DimPos] mod (DimLocalSize * 2) = 0) and
      (LocalProduct * DimLocalSize * 2 <= pCap) do
      DimLocalSize := DimLocalSize * 2;
    LocalSizes[DimPos] := DimLocalSize;
    LocalProduct := LocalProduct * DimLocalSize;
  end;
end;

function TEasyOpenCL.LocalSizeCapFor(pKernel: cl_kernel): csize_t;
var
  KernelGroupSize: integer;
begin
  Result := OpenCLLocalSizeCap;
  KernelGroupSize := KernelMaxWorkGroupSize(pKernel);
  if (KernelGroupSize > 0) and (csize_t(KernelGroupSize) < Result) then
    Result := KernelGroupSize;
end;

function TEasyOpenCL.EnqueueKernel(pKernel: cl_kernel; WorkDim: cl_uint;
  GlobalSizes, LocalSizes: Pcsize_t): cl_int;
var
  LaunchEvent: cl_event;
begin
  if Length(FQueueOwner.FProfiledEvents) = 0 then
    Result := clEnqueueNDRangeKernel(FCommands, pKernel, WorkDim, nil,
      GlobalSizes, LocalSizes, 0, nil, nil)
  else
  begin
    LaunchEvent := nil;
    Result := clEnqueueNDRangeKernel(FCommands, pKernel, WorkDim, nil,
      GlobalSizes, LocalSizes, 0, nil, @LaunchEvent);
    if (Result = CL_SUCCESS) and Assigned(LaunchEvent) then
      FQueueOwner.StoreProfiledLaunch(pKernel, LaunchEvent);
  end;
  if Result <> CL_SUCCESS then CountOpenCLFailure();
end;

// The kernel is retained with its event: a layer may release its kernel
// before the event is read.
procedure TEasyOpenCL.StoreProfiledLaunch(pKernel: cl_kernel;
  pEvent: cl_event);
begin
  clRetainKernel(pKernel);
  EnterCriticalSection(vOpenCLKernelProfileLock);
  try
    if FProfiledEventCount >= Length(FProfiledEvents) then
      HarvestProfiledEvents();
    FProfiledEvents[FProfiledEventCount] := pEvent;
    FProfiledKernels[FProfiledEventCount] := pKernel;
    Inc(FProfiledEventCount);
  finally
    LeaveCriticalSection(vOpenCLKernelProfileLock);
  end;
end;

procedure TEasyOpenCL.HarvestProfiledEvents();
var
  EventPos: integer;
  Queued, Started, Ended: cl_ulong;
  SizeRet: csize_t;
  KernelName: array[0..255] of AnsiChar;
  LaunchEvent: cl_event;
begin
  if FProfiledEventCount = 0 then exit;
  clWaitForEvents(FProfiledEventCount,
    {$IFDEF FPC}cl_event(@FProfiledEvents[0]){$ELSE}@FProfiledEvents[0]{$ENDIF});
  for EventPos := 0 to FProfiledEventCount - 1 do
  begin
    LaunchEvent := FProfiledEvents[EventPos];
    Queued := 0; Started := 0; Ended := 0;
    SizeRet := 0;
    KernelName[0] := #0;
    if (clGetEventProfilingInfo(LaunchEvent, CL_PROFILING_COMMAND_QUEUED,
      SizeOf(cl_ulong), @Queued, {$IFDEF FPC}SizeRet{$ELSE}@SizeRet{$ENDIF}) =
      CL_SUCCESS) and
      (clGetEventProfilingInfo(LaunchEvent, CL_PROFILING_COMMAND_START,
      SizeOf(cl_ulong), @Started, {$IFDEF FPC}SizeRet{$ELSE}@SizeRet{$ENDIF}) =
      CL_SUCCESS) and
      (clGetEventProfilingInfo(LaunchEvent, CL_PROFILING_COMMAND_END,
      SizeOf(cl_ulong), @Ended, {$IFDEF FPC}SizeRet{$ELSE}@SizeRet{$ENDIF}) =
      CL_SUCCESS) and
      (clGetKernelInfo(FProfiledKernels[EventPos], CL_KERNEL_FUNCTION_NAME,
      SizeOf(KernelName) - 1, @KernelName[0],
      {$IFDEF FPC}SizeRet{$ELSE}@SizeRet{$ENDIF}) = CL_SUCCESS) then
    begin
      KernelName[High(KernelName)] := #0;
      AddOpenCLKernelProfile(string(PAnsiChar(@KernelName[0])),
        Int64(Ended) - Int64(Started), Int64(Started) - Int64(Queued));
    end;
    clReleaseEvent(LaunchEvent);
    clReleaseKernel(FProfiledKernels[EventPos]);
  end;
  FProfiledEventCount := 0;
end;

procedure TEasyOpenCL.ReleaseProfiledEventRing();
begin
  if Length(FProfiledEvents) = 0 then exit;
  EnterCriticalSection(vOpenCLKernelProfileLock);
  try
    HarvestProfiledEvents();
    vOpenCLProfiledQueueOwners.Remove(Self);
    SetLength(FProfiledEvents, 0);
    SetLength(FProfiledKernels, 0);
  finally
    LeaveCriticalSection(vOpenCLKernelProfileLock);
  end;
end;

function TEasyOpenCL.RunF32ToHalf(pCastKernel: cl_kernel; pSrcFP32,
  pDstHalf: cl_mem; ElementCount: longint): integer;
begin
  Result := clSetKernelArg(pCastKernel, 0, csLongintSize, @ElementCount);
  Result := Result or clSetKernelArg(pCastKernel, 1, csCLMemSize, @pSrcFP32);
  Result := Result or clSetKernelArg(pCastKernel, 2, csCLMemSize, @pDstHalf);
  if Result = CL_SUCCESS then Result := RunKernel(pCastKernel, ElementCount);
end;

function TEasyOpenCL.RunKernel(pkernel: cl_kernel; ThreadCount: integer): integer;
var
  GlobalThreadCount: array[0..0] of csize_t;
  LocalThreadCount: array[0..0] of csize_t;
  LocalSizesArg: pointer;
  work_dim: cl_uint;
begin
  GlobalThreadCount[0] := ThreadCount;
  work_dim := 1;
  LocalSizesArg := nil;
  if OpenCLLocalSizeCap > 0 then
  begin
    CappedPowerOfTwoLocalSizes(GlobalThreadCount, LocalThreadCount, LocalSizeCapFor(pkernel));
    LocalSizesArg := @LocalThreadCount[0];
  end;
  Result := EnqueueKernel(pkernel, work_dim, @GlobalThreadCount[0], LocalSizesArg);
  if (Result <> CL_SUCCESS) then
  begin
    if (Result = CL_INVALID_WORK_GROUP_SIZE)
    then FErrorProc('ERROR: Invalid work group size.')
    else FErrorProc('ERROR: Failed to execute kernel. Error:' + IntToStr(Result));
  end;
end;

function TEasyOpenCL.RunKernel2D(pkernel: cl_kernel;
  d1size, d2size: csize_t): integer;
var
  work_dim: cl_uint;
  dim_sizes, group_sizes: array[0..1] of csize_t;
  LocalSizesArg: pointer;
begin
  work_dim := 2;
  dim_sizes[0] := d1size;
  dim_sizes[1] := d2size;
  LocalSizesArg := nil;
  if OpenCLLocalSizeCap > 0 then
  begin
    CappedPowerOfTwoLocalSizes(dim_sizes, group_sizes, LocalSizeCapFor(pkernel));
    LocalSizesArg := @group_sizes[0];
  end;

  Result := EnqueueKernel(pkernel, work_dim, @dim_sizes[0], LocalSizesArg);

  if (Result <> CL_SUCCESS) then
  begin
    if (Result = CL_INVALID_WORK_GROUP_SIZE)
    then FErrorProc('ERROR: Invalid work group size.')
    else FErrorProc('ERROR: Failed to execute kernel. Error:' + IntToStr(Result));
  end;
end;

function TEasyOpenCL.RunKernel2D(pkernel: cl_kernel; d1size, d2size,
  d1groupsize, d2groupsize: csize_t): integer;
var
  work_dim: cl_uint;
  dim_sizes, group_sizes: array[0..1] of csize_t;
begin
  work_dim := 2;
  dim_sizes[0] := d1size;
  dim_sizes[1] := d2size;

  group_sizes[0] := d1groupsize;
  group_sizes[1] := d2groupsize;

  Result := EnqueueKernel(pkernel, work_dim, @dim_sizes[0], @group_sizes[0]);

  if (Result <> CL_SUCCESS) then
  begin
    if (Result = CL_INVALID_WORK_GROUP_SIZE)
    then FErrorProc('ERROR: Invalid work group size. Global (' +
      IntToStr(Int64(d1size)) + ', ' + IntToStr(Int64(d2size)) +
      ') group (' + IntToStr(Int64(d1groupsize)) + ', ' +
      IntToStr(Int64(d2groupsize)) + ').')
    else FErrorProc('ERROR: Failed to execute kernel. Error:' + IntToStr(Result));
  end;
end;

function TEasyOpenCL.RunKernel3D(pkernel: cl_kernel; d1size, d2size,
  d3size: csize_t): integer;
var
  work_dim: cl_uint;
  dim_sizes, group_sizes: array[0..2] of csize_t;
  LocalSizesArg: pointer;
begin
  work_dim := 3;
  dim_sizes[0] := d1size;
  dim_sizes[1] := d2size;
  dim_sizes[2] := d3size;
  LocalSizesArg := nil;
  if OpenCLLocalSizeCap > 0 then
  begin
    CappedPowerOfTwoLocalSizes(dim_sizes, group_sizes, LocalSizeCapFor(pkernel));
    LocalSizesArg := @group_sizes[0];
  end;

  Result := EnqueueKernel(pkernel, work_dim, @dim_sizes[0], LocalSizesArg);

  if (Result <> CL_SUCCESS) then
  begin
    if (Result = CL_INVALID_WORK_GROUP_SIZE)
    then FErrorProc('ERROR: Invalid work group size.')
    else FErrorProc('ERROR: Failed to execute kernel. Error:' + IntToStr(Result));
  end;
end;

function TEasyOpenCL.RunKernel3D(pkernel: cl_kernel; d1size, d2size, d3size,
  d1groupsize, d2groupsize, d3groupsize: csize_t): integer;
var
  work_dim: cl_uint;
  dim_sizes, group_sizes: array[0..2] of csize_t;
begin
  work_dim := 3;
  dim_sizes[0] := d1size;
  dim_sizes[1] := d2size;
  dim_sizes[2] := d3size;

  group_sizes[0] := d1groupsize;
  group_sizes[1] := d2groupsize;
  group_sizes[2] := d3groupsize;

  Result := EnqueueKernel(pkernel, work_dim, @dim_sizes[0], @group_sizes[0]);

  if (Result <> CL_SUCCESS) then
  begin
    if (Result = CL_INVALID_WORK_GROUP_SIZE)
    then FErrorProc('ERROR: Invalid work group size. Global (' +
      IntToStr(Int64(d1size)) + ', ' + IntToStr(Int64(d2size)) + ', ' +
      IntToStr(Int64(d3size)) + ') group (' + IntToStr(Int64(d1groupsize)) +
      ', ' + IntToStr(Int64(d2groupsize)) + ', ' +
      IntToStr(Int64(d3groupsize)) + ').')
    else FErrorProc('ERROR: Failed to execute kernel. Error:' + IntToStr(Result));
  end;
end;

function TEasyOpenCL.UploadsEnqueuedNow(): LongInt;
begin
  Result := {$IFDEF FPC}InterLockedExchangeAdd{$ELSE}AtomicIncrement{$ENDIF}(
    FQueueOwner.FUploadsEnqueued, 0);
end;

// The counters wrap: their difference decides, so overflow checks are off.
{$PUSH}{$Q-}{$R-}
procedure TEasyOpenCL.MarkUploadsCompleted(UploadCount: LongInt);
var
  Completed: LongInt;
begin
  repeat
    Completed := {$IFDEF FPC}InterLockedExchangeAdd{$ELSE}AtomicIncrement{$ENDIF}(
      FQueueOwner.FUploadsCompleted, 0);
    if LongInt(UploadCount - Completed) <= 0 then exit;
  until {$IFDEF FPC}InterlockedCompareExchange{$ELSE}AtomicCmpExchange{$ENDIF}(
    FQueueOwner.FUploadsCompleted, UploadCount, Completed) = Completed;
end;

function TEasyOpenCL.HasPendingUploads(): boolean;
begin
  Result := LongInt(UploadsEnqueuedNow() -
    {$IFDEF FPC}InterLockedExchangeAdd{$ELSE}AtomicIncrement{$ENDIF}(
    FQueueOwner.FUploadsCompleted, 0)) > 0;
end;
{$POP}

function TEasyOpenCL.HasPrivateQueue(): boolean;
begin
  Result := FBorrowedContext and not FBorrowedQueue;
end;

// A released buffer stays alive until the commands already enqueued with it
// finish, so growing it never pulls memory from under an earlier launch.
function TEasyOpenCL.QueueScratchBuffer(pBytes: csize_t;
  out pGeneration: integer): cl_mem;
var
  Owner: TEasyOpenCL;
begin
  Owner := FQueueOwner;
  if (Owner.FQueueScratch = nil) or (pBytes > Owner.FQueueScratchBytes) then
  begin
    if Assigned(Owner.FQueueScratch) then clReleaseMemObject(Owner.FQueueScratch);
    // nil: the split-K caller falls back; a copy into it fails and counts.
    Owner.FQueueScratch := Owner.TryCreateBuffer(CL_MEM_READ_WRITE, pBytes);
    if Assigned(Owner.FQueueScratch)
      then Owner.FQueueScratchBytes := pBytes
      else Owner.FQueueScratchBytes := 0;
    Inc(Owner.FQueueScratchGeneration);
  end;
  pGeneration := Owner.FQueueScratchGeneration;
  Result := Owner.FQueueScratch;
end;

function TEasyOpenCL.QueueScratchBytes(): csize_t;
begin
  Result := FQueueOwner.FQueueScratchBytes;
end;

function TEasyOpenCL.Finish(): integer;
var
  UploadCount: LongInt;
begin
  UploadCount := UploadsEnqueuedNow();
  Result := clFinish(FCommands);
  if Result = CL_SUCCESS then MarkUploadsCompleted(UploadCount);
  if FQueueOwner.FProfiledEventCount > 0 then
  begin
    EnterCriticalSection(vOpenCLKernelProfileLock);
    try
      FQueueOwner.HarvestProfiledEvents();
    finally
      LeaveCriticalSection(vOpenCLKernelProfileLock);
    end;
  end;

  if (Result = CL_SUCCESS) then
    FMessageProc('clFinish OK!')
  else
  begin
    CountOpenCLFailure();
    if Result = CL_INVALID_COMMAND_QUEUE
    then FErrorProc('ERROR while running OpenCL code.')
    else FErrorProc('Error at clFinish:' + IntToStr(Result));
  end;
end;

constructor TEasyOpenCL.Create();
begin
  inherited Create();
  FOpenCLProgramSource := TStringList.Create();
  {$IFDEF FPC}
  MessageProc := @Self.DefaultMessageProc;
  ErrorProc := @Self.PrintError;
  {$ELSE}
  MessageProc := Self.DefaultMessageProc;
  ErrorProc := Self.PrintError;
  {$ENDIF}
  LoadPlatforms();
  SetLength(FDeviceNames, 0);
  SetLength(FDevices, 0);

  FCompilerOptions := '-cl-fast-relaxed-math -cl-mad-enable';
  // Extra build options for diagnostics, such as -cl-nv-verbose.
  if GetEnvironmentVariable('NEURAL_OPENCL_BUILD_OPTIONS') <> '' then
    FCompilerOptions := FCompilerOptions + ' ' +
      GetEnvironmentVariable('NEURAL_OPENCL_BUILD_OPTIONS');

  FContext := nil;        // compute context
  FCommands := nil;       // compute command queue
  FProg := nil;           // compute program
  FBorrowedContext := false;
  FBorrowedQueue := false;
  FQueueOwner := Self;
  FUploadsEnqueued := 0;
  FUploadsCompleted := 0;
  FQueueScratch := nil;
  FQueueScratchBytes := 0;
  FQueueScratchGeneration := 0;
  FProfiledEventCount := 0;
end;

destructor TEasyOpenCL.Destroy();
begin
  FreeContext();
  FOpenCLProgramSource.Free;
  SetLength(FPlatformNames, 0);
  SetLength(FPlatformIds, 0);
  SetLength(FDeviceNames, 0);
  SetLength(FDevices, 0);
  inherited Destroy;
end;

initialization
NeuralInitCriticalSection(vOpenCLProgramCacheLock);
NeuralInitCriticalSection(vOpenCLKernelProfileLock);
NeuralInitCriticalSection(vOpenCLErrorLock);
vOpenCLProfiledQueueOwners := TList.Create;
ReadPositiveIntOverride('NEURAL_OPENCL_LOCAL_SIZE_CAP', OpenCLLocalSizeCap);
{$IFNDEF FPC}
InitOpenCL;
{$ENDIF}

finalization
ClearOpenCLProgramCache();
NeuralDoneCriticalSection(vOpenCLProgramCacheLock);
FreeAndNil(vOpenCLProfiledQueueOwners);
NeuralDoneCriticalSection(vOpenCLKernelProfileLock);
NeuralDoneCriticalSection(vOpenCLErrorLock);

end.
