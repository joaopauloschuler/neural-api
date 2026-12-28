(*
Neural Threads
Copyright (C) 2021 Joao Paulo Schwarz Schuler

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
(*
USAGE:
This API has easy to use, lightweight and platform independent parallel
processing API methods.

As an example, assuming that you need to run a procedure 10 times in parallel,
you can create 10 thread workers as follows:
FProcs := TNeuralThreadList.Create( 10 );

As an example, this is the procedure that we intend to run in parallel:
procedure MyClassName.RunNNThread(index, threadnum: integer);
begin
  WriteLn('This is thread ',index,' out of ',threadnum,' threads.');
end;

Then, to run the procedure RunNNThread passed as parameter 10 times in parallel, do this:
FProcs.StartProc({$IFDEF FPC}@RunNNThread{$ELSE}RunNNThread{$ENDIF});

You can control the blocking mode (waiting threads to finish
before the program continues) as per declaration:
procedure StartProc(pProc: TNeuralProc; pBlock: boolean = true);

Or, if you prefer, you can specifically say when to wait for threads to finish
as per this example:
FProcs.StartProc({$IFDEF FPC}@RunNNThread{$ELSE}RunNNThread{$ENDIF}, false);
// insert your code here
FProcs.WaitForProc(); // waits until all threads are finished.

When you are done, you should call:
FProcs.Free;
*)

unit neuralthread;
{$include neuralnetwork.inc}

interface

uses
  Classes, SysUtils,
  {$IFDEF FPC}
  fgl, UTF8Process
    {$IFDEF WINDOWS}
    ,windows
    {$ELSE}
    ,BaseUnix
    {$ENDIF}
  {$ELSE}
  Generics.Collections, Windows, neuraldelphi
  {$ENDIF}
  , syncobjs;

type
  TNeuralProc = procedure(index, threadnum: integer) of object;

  { TNeuralThread }
  TNeuralThread = class(TThread)
  protected
    FProc: TNeuralProc;
    FShouldStart: boolean;
    FRunning: boolean;
    FProcFinished: boolean;
    FIndex, FThreadNum: integer;
    FJobException: TObject;
    FNeuronStart:  {$IFDEF FPC}TEventObject{$ELSE}TEvent {$ENDIF};
    FNeuronFinish: {$IFDEF FPC}TEventObject{$ELSE}TEvent {$ENDIF};

    procedure Execute; override;
  public
    constructor Create(CreateSuspended : boolean; pIndex: integer);
    destructor Destroy(); override;

    procedure StartProc(pProc: TNeuralProc; pIndex, pThreadNum: integer); {$IFDEF Release} inline; {$ENDIF}
    procedure WaitForProc(); {$IFDEF Release} inline; {$ENDIF}
    procedure DoSomething(); {$IFDEF Release} inline; {$ENDIF}
    // The exception the last job raised (nil if none); the caller owns it.
    function TakeJobException(): TObject;
    property ShouldStart: boolean read FShouldStart;
    property Running: boolean read FRunning;
    property ProcFinished: boolean read FProcFinished;
  end;

  { TNeuralThreadList }
  {$IFDEF FPC}
  TNeuralThreadList = class (specialize TFPGObjectList<TNeuralThread>)
  {$ELSE}
  TNeuralThreadList = class (TObjectList<TNeuralThread>)
  {$ENDIF}
  private
    FStarted: boolean;
  public
    constructor Create(pSize: integer);
    destructor Destroy; override;

    class procedure CalculateWorkingRange(pIndex, pThreadnum, pSize: integer; out
      StartPos, FinishPos: integer);
    class function GetRandomNumberOnWorkingRange(pIndex, pThreadnum, pSize: integer): integer; overload;
    class function GetRandomNumberOnWorkingRange(pIndex, pThreadnum, pSize: integer; out MaxLen: integer): integer; overload;

    procedure StartEngine();
    procedure StopEngine();

    procedure StartProc(pProc: TNeuralProc; pBlock: boolean = true);
    // Waits for every worker, then re-raises the first exception a job raised.
    procedure WaitForProc();
  end;

  procedure NeuralThreadListCreate(pSize: integer);
  procedure NeuralThreadListFree();
  // The shared pool: dispatch from one thread at a time; not re-entrant (a job
  // must not call fNTL.StartProc).
  function fNTL: TNeuralThreadList; {$IFDEF FPC}{$IFDEF Release} inline; {$ENDIF}{$ENDIF}
  procedure CreateNeuralThreadListIfRequired();
  function NeuralDefaultThreadCount: integer;
  // A "Name:  <n> kB" field of a /proc file (MemTotal of /proc/meminfo) in kB;
  // -1 when the file or the field is unreadable (any OS without /proc).
  function ReadProcFieldKB(const ProcFileName, FieldName: string): int64;
  // ReadProcFieldKB of /proc/self/status: VmRSS, VmHWM, VmData of this process.
  function ProcessStatusKB(const FieldName: string): int64;
  // Sets this process's VmHWM back to its current VmRSS (writes 5 to
  // /proc/self/clear_refs, Linux 4.0 and later); false when that fails.
  function ResetProcessPeakRSS(): boolean;
  // Portable interlocked helpers for the layer-graph inference scheduler
  // (TNNet.ComputeParallel): claim/publish per-layer compute states and
  // count remaining layers across worker threads. All are full memory
  // barriers, so a value published with NeuralAtomicExchange is observed -
  // together with everything written before it - by a NeuralAtomicRead on
  // another core. Coded by Claude (AI).
  function NeuralAtomicCmpExchange(var Target: LongInt; NewValue, Comparand: LongInt): LongInt;
  function NeuralAtomicExchange(var Target: LongInt; NewValue: LongInt): LongInt;
  function NeuralAtomicIncrement(var Target: LongInt): LongInt;
  function NeuralAtomicDecrement(var Target: LongInt): LongInt;
  function NeuralAtomicRead(var Target: LongInt): LongInt;
  // 64-bit add and full-barrier read, also on 32-bit targets (a critical
  // section where the compiler has no 64-bit interlocked add).
  procedure NeuralAtomicAdd64(var Target: Int64; Value: Int64);
  function NeuralAtomicRead64(var Target: Int64): Int64;
  // SMT-polite busy-wait hint for spin loops: PAUSE on x86 (releases the
  // core's execution resources to the sibling hyperthread and saves power;
  // ~tens of ns), a no-op elsewhere. Unlike TThread.Yield it is NOT a
  // syscall - a hot scheduler worker yielding once per loop iteration costs
  // a kernel round-trip (worse still under virtualization) per idle probe.
  // Coded by Claude (AI).
  procedure NeuralPause;
  procedure NeuralInitCriticalSection(var pCritSec: TRTLCriticalSection);
  procedure NeuralDoneCriticalSection(var pCritSec: TRTLCriticalSection);
  function GetProcessId(): {$IFDEF FPC}integer{$ELSE}integer{$ENDIF};
  procedure DebugThreadCount();

implementation

function NeuralAtomicCmpExchange(var Target: LongInt; NewValue, Comparand: LongInt): LongInt;
begin
  {$IFDEF FPC}
  Result := InterlockedCompareExchange(Target, NewValue, Comparand);
  {$ELSE}
  Result := AtomicCmpExchange(Target, NewValue, Comparand);
  {$ENDIF}
end;

function NeuralAtomicExchange(var Target: LongInt; NewValue: LongInt): LongInt;
begin
  {$IFDEF FPC}
  Result := InterLockedExchange(Target, NewValue);
  {$ELSE}
  Result := AtomicExchange(Target, NewValue);
  {$ENDIF}
end;

function NeuralAtomicIncrement(var Target: LongInt): LongInt;
begin
  {$IFDEF FPC}
  Result := InterLockedIncrement(Target);
  {$ELSE}
  Result := AtomicIncrement(Target);
  {$ENDIF}
end;

function NeuralAtomicDecrement(var Target: LongInt): LongInt;
begin
  {$IFDEF FPC}
  Result := InterLockedDecrement(Target);
  {$ELSE}
  Result := AtomicDecrement(Target);
  {$ENDIF}
end;

function NeuralAtomicRead(var Target: LongInt): LongInt;
begin
  // Read with a full barrier: an add of zero returns the current value
  // without changing it.
  {$IFDEF FPC}
  Result := InterLockedExchangeAdd(Target, 0);
  {$ELSE}
  Result := AtomicCmpExchange(Target, 0, 0);
  {$ENDIF}
end;

{$IF DEFINED(FPC) AND NOT DEFINED(CPU64)}
var
  vAtomic64CritSec: TRTLCriticalSection;
{$IFEND}

procedure NeuralAtomicAdd64(var Target: Int64; Value: Int64);
begin
  {$IF DEFINED(FPC) AND DEFINED(CPU64)}
  InterLockedExchangeAdd64(Target, Value);
  {$ELSEIF DEFINED(FPC)}
  EnterCriticalSection(vAtomic64CritSec);
  Inc(Target, Value);
  LeaveCriticalSection(vAtomic64CritSec);
  {$ELSE}
  AtomicIncrement(Target, Value);
  {$IFEND}
end;

function NeuralAtomicRead64(var Target: Int64): Int64;
begin
  {$IF DEFINED(FPC) AND DEFINED(CPU64)}
  Result := InterLockedExchangeAdd64(Target, 0);
  {$ELSEIF DEFINED(FPC)}
  EnterCriticalSection(vAtomic64CritSec);
  Result := Target;
  LeaveCriticalSection(vAtomic64CritSec);
  {$ELSE}
  Result := AtomicCmpExchange(Target, 0, 0);
  {$IFEND}
end;

{$IF DEFINED(CPUX86_64) OR DEFINED(CPUX64) OR DEFINED(CPU386) OR DEFINED(CPUI386)}
procedure NeuralPause; assembler; {$IFDEF FPC}nostackframe;{$ENDIF}
asm
  pause
end;
{$ELSE}
procedure NeuralPause;
begin
end;
{$IFEND}

procedure NeuralInitCriticalSection(var pCritSec: TRTLCriticalSection);
begin
  {$IFDEF FPC}
  InitCriticalSection(pCritSec);
  {$ELSE}
  InitializeCriticalSection(pCritSec);
  {$ENDIF}
end;

procedure NeuralDoneCriticalSection(var pCritSec: TRTLCriticalSection);
begin
  {$IFDEF FPC}
  DoneCriticalsection(pCritSec);
  {$ELSE}
  DeleteCriticalSection(pCritSec);
  {$ENDIF}
end;

var
  vNTL: TNeuralThreadList;

procedure NeuralThreadListCreate(pSize: integer);
begin
  vNTL := TNeuralThreadList.Create(pSize);
end;

procedure NeuralThreadListFree();
begin
  if Assigned(vNTL) then
  begin
    vNTL.StopEngine();
    vNTL.Free;
    vNTL := nil;
  end;
end;

procedure CreateNeuralThreadListIfRequired();
begin
  if Not(Assigned(vNTL)) then
  begin
    if NeuralDefaultThreadCount > 1
      then NeuralThreadListCreate(NeuralDefaultThreadCount)
      else NeuralThreadListCreate(1);
  end;
end;

var vDefaultThreadCountCached: integer;

function NeuralDefaultThreadCount: integer;
begin
  if vDefaultThreadCountCached > 0 then
  begin
    Result := vDefaultThreadCountCached;
  end
  else
  begin
    {$IFDEF FPC}
    Result := GetSystemThreadCount;
    {$ELSE}
    Result := TThread.ProcessorCount;
    {$ENDIF}
    vDefaultThreadCountCached := Result;
  end;
end;

function ReadProcFieldKB(const ProcFileName, FieldName: string): int64;
var
  ProcLines: TStringList;
  LinePos: integer;
  FieldText: string;
begin
  Result := -1;
  if not FileExists(ProcFileName) then exit;
  ProcLines := TStringList.Create;
  try
    try
      ProcLines.LoadFromFile(ProcFileName);
    except
      exit;
    end;
    for LinePos := 0 to ProcLines.Count - 1 do
      if Pos(FieldName + ':', ProcLines[LinePos]) = 1 then
      begin
        FieldText := Trim(Copy(ProcLines[LinePos], Length(FieldName) + 2,
          MaxInt));
        Result := StrToInt64Def(Trim(Copy(FieldText, 1,
          Pos(' ', FieldText + ' ') - 1)), -1);
        exit;
      end;
  finally
    ProcLines.Free;
  end;
end;

function ProcessStatusKB(const FieldName: string): int64;
begin
  Result := ReadProcFieldKB('/proc/self/status', FieldName);
end;

function ResetProcessPeakRSS(): boolean;
{$IFDEF LINUX}
var
  ClearRefs: TFileStream;
  Command: char;
{$ENDIF}
begin
  Result := false;
  {$IFDEF LINUX}
  if not FileExists('/proc/self/clear_refs') then exit;
  Command := '5';
  try
    ClearRefs := TFileStream.Create('/proc/self/clear_refs', fmOpenWrite);
    try
      ClearRefs.WriteBuffer(Command, 1);
      Result := true;
    finally
      ClearRefs.Free;
    end;
  except
    Result := false;
  end;
  {$ENDIF}
end;

procedure DebugThreadCount;
begin
  WriteLn('CPU threads reported by the operating system: ', NeuralDefaultThreadCount,'.');
end;

{$IFDEF FPC}
function GetProcessId(): integer;
begin
  GetProcessId := {$IFDEF WINDOWS}GetCurrentProcessId(){$ELSE}fpgetppid(){$ENDIF};
end;

{$ELSE}
//TODO: properly implement process ID for delphi
function GetProcessId(): integer;
begin
  GetProcessId := Random(MaxInt);
end;
{$ENDIF}

function fNTL: TNeuralThreadList;
begin
  Result := vNTL;
end;

{ TNeuralThreadList }
constructor TNeuralThreadList.Create(pSize: integer);
var
  I: integer;
begin
  inherited Create(true);

  FStarted := false;

  for I := 1 to pSize do
  begin
    Self.Add( TNeuralThread.Create(true, I));
  end;
end;

destructor TNeuralThreadList.Destroy;
begin
  StopEngine();
  inherited Destroy;
end;

class procedure TNeuralThreadList.CalculateWorkingRange(pIndex, pThreadnum, pSize: integer; out StartPos, FinishPos: integer);
var
  BlockSize: integer;
begin
  BlockSize := pSize div pThreadnum {$IFDEF MakeQuick}div 10{$ENDIF};
  StartPos  := BlockSize * pIndex;
  FinishPos := BlockSize * (pIndex + 1) - 1;

  if pIndex = (pThreadnum-1) then
  begin
    FinishPos := pSize - 1;
  end;
end;

class function TNeuralThreadList.GetRandomNumberOnWorkingRange(pIndex,
  pThreadnum, pSize: integer): integer;
var
  StartPos, FinishPos: integer;
begin
  CalculateWorkingRange(pIndex, pThreadnum, pSize, StartPos, FinishPos);
  Result := StartPos + Random(FinishPos - StartPos + 1);
end;

class function TNeuralThreadList.GetRandomNumberOnWorkingRange(pIndex,
  pThreadnum, pSize: integer; out MaxLen: integer): integer;
var
  StartPos, FinishPos: integer;
begin
  CalculateWorkingRange(pIndex, pThreadnum, pSize, StartPos, FinishPos);
  Result := StartPos + Random(FinishPos - StartPos + 1);
  MaxLen := FinishPos - Result;
end;

procedure TNeuralThreadList.StartEngine();
var
  I: integer;
  localCount: integer;
  localCountM1: integer;
begin
  if not(FStarted) then
  begin
    localCount := Count;
    localCountM1 := localCount - 1;
    for I := 0 to localCountM1 do
    begin
      Self.Items[I].Start();
    end;
    FStarted := true;
  end;
end;

procedure TNeuralThreadList.StopEngine();
var
  I: integer;
  localCount: integer;
  localCountM1: integer;
begin
  if (FStarted) then
  begin
    localCount := Count;
    localCountM1 := localCount - 1;
    for I := 0 to localCountM1 do
    begin
      Self.Items[I].Terminate();
      Self.Items[I].DoSomething();
    end;

    for I := 0 to localCountM1 do
    begin
      Self.Items[I].DoSomething();
      Self.Items[I].WaitFor();
    end;
    FStarted := false;
  end;
end;

procedure TNeuralThreadList.StartProc(pProc: TNeuralProc; pBlock: boolean = true);
var
  I: integer;
  localCount: integer;
  localCountM1: integer;
begin
  localCount := Count;

  if localCount = 1 then
  begin
    pProc(0,1);
  end
  else
  begin
    if not(FStarted) then StartEngine();
    localCountM1 := localCount - 1;
    for I := 0 to localCountM1 do
    begin
      Self.Items[I].StartProc(pProc, I, localCount);
    end;

    if pBlock then WaitForProc();
  end;
end;

procedure TNeuralThreadList.WaitForProc();
var
  I: integer;
  MaxCount: integer;
  FirstException, JobException: TObject;
begin
  MaxCount := Count - 1;
  FirstException := nil;
  for I := 0 to MaxCount do
  begin
    Self.Items[I].WaitForProc();
    JobException := Self.Items[I].TakeJobException();
    if FirstException = nil
      then FirstException := JobException
      else JobException.Free;
  end;
  if FirstException <> nil then raise FirstException;
end;

{ TNeuralThread }
procedure TNeuralThread.Execute;
begin
  while (not Terminated) do
  begin
    FNeuronStart.WaitFor(INFINITE);
    FNeuronStart.ResetEvent;
    if (FShouldStart) then
    begin
      FRunning := true;
      FShouldStart := false;

      // An exception escaping Execute would end the thread before it signals
      // FNeuronFinish, and WaitForProc would wait forever.
      try
        FProc(FIndex, FThreadNum);
      except
        FJobException := TObject(AcquireExceptionObject);
      end;

      FRunning := false;
      FNeuronFinish.SetEvent;
      FProcFinished := true;
    end;
  end;
end;

constructor TNeuralThread.Create(CreateSuspended: boolean; pIndex: integer);
var
  NStartName, NFinishName: string;
  PidAndIndexStr: string;
begin
  inherited Create(CreateSuspended);
  FProc := nil;
  FJobException := nil;
  FIndex := pIndex;
  FThreadNum := 1;
  FShouldStart := false;
  FProcFinished := false;
  PidAndIndexStr := IntToStr(GetProcessId())+'-'+IntToStr(pIndex)+'-'+IntToHex(PtrUInt(Self), 8);
  NStartName := 'NStart-'+PidAndIndexStr;
  NFinishName := 'NFinish-'+PidAndIndexStr;
  {$IFDEF FPC}
  FNeuronStart := TEventObject.Create(nil, True, False, NStartName) ;
  FNeuronFinish := TEventObject.Create(nil, True, False, NFinishName) ;
  {$ELSE}
  FNeuronStart := TEvent.Create(nil, True, False, NStartName) ;
  FNeuronFinish := TEvent.Create(nil, True, False, NFinishName) ;
  {$ENDIF}
end;

destructor TNeuralThread.Destroy();
begin
  FJobException.Free;
  FNeuronStart.Free;
  FNeuronFinish.Free;
  inherited Destroy();
end;

procedure TNeuralThread.StartProc(pProc: TNeuralProc; pIndex,
  pThreadNum: integer);
begin
  // A non-blocking StartProc never followed by WaitForProc leaves one behind.
  FreeAndNil(FJobException);
  FNeuronStart.ResetEvent;
  FNeuronFinish.ResetEvent;
  FProcFinished := false;
  FProc := pProc;
  FIndex := pIndex;
  FThreadNum := pThreadNum;
  FShouldStart := true;
  FNeuronStart.SetEvent;
end;

procedure TNeuralThread.WaitForProc();
begin
  FNeuronFinish.WaitFor(INFINITE);
  FNeuronFinish.ResetEvent;
end;

procedure TNeuralThread.DoSomething();
begin
  FNeuronStart.SetEvent;
end;

function TNeuralThread.TakeJobException(): TObject;
begin
  Result := FJobException;
  FJobException := nil;
end;

initialization
vNTL := nil;
vDefaultThreadCountCached := 0;
{$IF DEFINED(FPC) AND NOT DEFINED(CPU64)}
InitCriticalSection(vAtomic64CritSec);
{$IFEND}

finalization
NeuralThreadListFree();
{$IF DEFINED(FPC) AND NOT DEFINED(CPU64)}
DoneCriticalSection(vAtomic64CritSec);
{$IFEND}

end.

