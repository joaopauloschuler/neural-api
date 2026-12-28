unit neuraldelphi;

(* Delphi compatibility shims for the FPC built-ins this library calls:
  FillDWord, CompareByte, CompareDWord and InterLockedIncrement, plus the
  PtrUInt alias. Reference this unit from an "IFNDEF FPC" branch of the
  uses clause; on FPC the built-ins are used directly, so this unit is
  never compiled there.

  Note on CompareByte/CompareDWord: FPC's versions return a byte/dword
  difference (any nonzero value when unequal). These shims return 1 when
  unequal; every call site in the library only tests the result against 0. *)

interface

uses
  System.SysUtils, System.SyncObjs;

type
  QWord = UInt64;
  PtrUInt = UIntPtr;

procedure FillDWord(var X; Count: NativeUInt; Value: Cardinal);

function CompareByte(const Buf1, Buf2; Length: NativeInt): NativeInt; inline;
function CompareDWord(const Buf1, Buf2; Length: NativeInt): NativeInt; inline;
function InterLockedIncrement(var AValue: Integer): Integer; inline;

implementation

procedure FillDWord(var X; Count: NativeUInt; Value: Cardinal);
var
  P: PCardinal;
  I: NativeUInt;
  CountM1: NativeUInt;
begin
  P := @X;
  CountM1 := Count - 1;
  for I := 0 to CountM1 do
  begin
    P^ := Value;
    Inc(P);
  end;
end;

{ Delphi stand-in for FPC's CompareByte: 0 when the Length bytes are
  equal, nonzero otherwise. }
function CompareByte(const Buf1, Buf2; Length: NativeInt): NativeInt;
begin
  if CompareMem(@Buf1, @Buf2, Length) then
    Result := 0
  else
    Result := 1;
end;

{ Delphi stand-in for FPC's CompareDWord: 0 when the Length dwords are
  equal, nonzero otherwise. }
function CompareDWord(const Buf1, Buf2; Length: NativeInt): NativeInt;
begin
  if CompareMem(@Buf1, @Buf2, Length * SizeOf(LongWord)) then
    Result := 0
  else
    Result := 1;
end;

function InterLockedIncrement(var AValue: Integer): Integer; inline;
begin
  Result := TInterLocked.Increment(AValue);
end;

end.
