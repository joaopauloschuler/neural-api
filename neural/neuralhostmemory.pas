(*
neuralhostmemory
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
// Host memory freed by this process, given back to the operating system.
// A unit of its own: dynlibs links the C library.
// Coded by Claude (AI).
unit neuralhostmemory;

{$mode objfpc}{$H+}

interface

// glibc keeps freed blocks (a net's neuron weights, read buffers) in its arenas;
// this returns their pages. Does nothing on other C libraries and systems.
procedure ReturnFreedHostMemory();

implementation

{$IF DEFINED(LINUX) AND NOT DEFINED(ANDROID)}
uses
  dynlibs;

type
  TMallocTrim = function(Pad: PtrUInt): longint; cdecl;

// Looked up, so musl libc still links.
procedure ReturnFreedHostMemory();
var
  LibC: TLibHandle;
  MallocTrim: TMallocTrim;
begin
  LibC := LoadLibrary('libc.so.6');
  if LibC = NilHandle then exit;
  MallocTrim := TMallocTrim(GetProcedureAddress(LibC, 'malloc_trim'));
  if Assigned(MallocTrim) then MallocTrim(0);
  UnloadLibrary(LibC);
end;
{$ELSE}
procedure ReturnFreedHostMemory();
begin
end;
{$ENDIF}

end.
