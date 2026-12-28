program FirstFishAshore;
(*
FirstFishAshore: a pond dries out, the next one is 5 m away, and a small soft fish with a brain of 116 weights has to get
there on her two front fins. No gradient and no hint what walking is: every mother has 12 daughters, each a little different
from her, and whichever daughter gets furthest in 15 seconds is the next mother.

Prints the line of mothers and daughters, one row per generation, until one of them reaches the pond. Then the control: the same
changes, but the next mother is any of the daughters.

Usage: FirstFishAshore [FIRST_SEED [LAST_SEED]]      (1 and 1; with more seeds than one, one line for each)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, mudfish;

const
  GENERATIONS = 80;              // at most
  UNIT_ = 0.1;                   // m per letter of the picture

var
  Reached: array[1..GENERATIONS] of double;

// One family. Returns the number of generations; the distances are in Reached.
function Family(Seed: integer; Selection, Draw: boolean): integer;
var Fam: TFamily; Brain: TBrain; Chosen, i: integer; Row: string;
begin
  Brain := TBrain.Create(); Fam := TFamily.Create(Seed);
  Reached[1] := Walk(Brain, Fam.Mother);
  Result := 1;
  repeat
    if Draw then
    begin
      Row := '';
      for i := -25 to Round(POND / UNIT_) do
        if (i < 0) and (Reached[Result] <= i * UNIT_) or (i > 0) and (Reached[Result] >= i * UNIT_) then Row := Row + '='
        else if i = 0 then Row := Row + '|' else if i < 0 then Row := Row + '~' else Row := Row + '.';
      WriteLn(Result:4, Reached[Result]:8:2, ' m  ', Row, '~~~');
    end;
    if (Result = GENERATIONS) or (Selection and (Reached[Result] >= POND)) then break;
    Fam.Generation(Selection, Chosen); Inc(Result); Reached[Result] := Fam.Reached[Chosen];
  until false;
  Fam.Free; Brain.Free;
end;

procedure Summary(Seed: integer);
var n, i, Worse: integer; s: string;
begin
  n := Family(Seed, true, false); Worse := 0; s := '';
  for i := 1 to n do begin s := s + Format(' %.2f', [Reached[i]]); if (i > 1) and (Reached[i] < Reached[i - 1]) then Inc(Worse); end;
  if Reached[n] >= POND then Write('seed ', Seed, ': reaches the pond in generation ', n) else Write('seed ', Seed, ': not there after ', n, ' generations');
  WriteLn('; ', Worse, ' did worse than their mothers;', s);
  Family(Seed, false, false);
  WriteLn('        without selection: the last ', Reached[GENERATIONS]:0:2, ' m, the best of all ', MaxValue(Reached):0:2, ' m');
  Flush(Output);
end;

var
  Seed, Last, n: integer;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1); Last := StrToIntDef(ParamStr(2), Seed);
  if Last > Seed then begin for n := Seed to Last do Summary(n); exit; end;
  WriteLn('A fish, ', WEIGHTS, ' weights, ', DAUGHTERS, ' daughters for every mother, ', SECONDS, ' s for each. Seed ', Seed);
  WriteLn;
  n := Family(Seed, true, true);
  if Reached[n] >= POND then WriteLn(#10'Generation ', n, ' reaches the pond.') else WriteLn(#10'Nobody has reached the pond.');
  Family(Seed, false, false);
  WriteLn('The same changes without selection: generation ', GENERATIONS, ' gets ', Reached[GENERATIONS]:0:2, ' m far, the best of all ',
    MaxValue(Reached):0:2, ' m.');
end.
