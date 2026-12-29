program FirstFishAshore;
(*
FirstFishAshore: a pond dries out, the next one is 5 m away, and a small soft fish with a brain of 116 weights has to get
there on her two front fins. No gradient and no hint what walking is: every mother has 12 daughters, each a little different
from her, and whichever daughter gets furthest in 15 seconds is the next mother.

Prints the line of mothers and daughters, one row per generation, until one of them reaches the pond. Then the control: the same
changes, but the next mother is any of the daughters. Writes FirstFishAshore.html, a page that shows mothers of both families crawl.

Usage: FirstFishAshore [FIRST_SEED [LAST_SEED]]      (1 and 1; with more seeds than one, one line for each and no page)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, mudfish, fishpage;

const
  UNIT_ = 0.1;                   // m per letter of the picture

// One family, until a mother reaches the pond; without selection always GENERATIONS.
function Family(Seed: integer; Selection, Draw: boolean): TFamilyLine;
var Fam: TFamily; Brain: TBrain; Chosen, i, n: integer; Row: string;
begin
  Brain := TBrain.Create(); Fam := TFamily.Create(Seed);
  Result.Reached[1] := Walk(Brain, Fam.Mother);
  n := 1;
  repeat
    Result.Mothers[n] := Fam.Mother;
    if Draw then
    begin
      Row := '';
      for i := -25 to Round(POND / UNIT_) do
        if (i < 0) and (Result.Reached[n] <= i * UNIT_) or (i > 0) and (Result.Reached[n] >= i * UNIT_) then Row := Row + '='
        else if i = 0 then Row := Row + '|' else if i < 0 then Row := Row + '~' else Row := Row + '.';
      WriteLn(n:4, Result.Reached[n]:8:2, ' m  ', Row, '~~~');
    end;
    if (n = GENERATIONS) or (Selection and (Result.Reached[n] >= POND)) then break;
    Fam.Generation(Selection, Chosen); Inc(n); Result.Reached[n] := Fam.Reached[Chosen];
  until false;
  Result.Last := n;
  Fam.Free; Brain.Free;
end;

procedure Summary(Seed: integer);
var Line: TFamilyLine; n, i, Worse: integer; s: string;
begin
  Line := Family(Seed, true, false); n := Line.Last; Worse := 0; s := '';
  for i := 1 to n do begin s := s + Format(' %.2f', [Line.Reached[i]]); if (i > 1) and (Line.Reached[i] < Line.Reached[i - 1]) then Inc(Worse); end;
  if Line.Reached[n] >= POND then Write('seed ', Seed, ': reaches the pond in generation ', n) else Write('seed ', Seed, ': not there after ', n, ' generations');
  WriteLn('; ', Worse, ' did worse than their mothers;', s);
  Line := Family(Seed, false, false);
  WriteLn('        without selection: the last ', Line.Reached[GENERATIONS]:0:2, ' m, the best of all ', MaxValue(Line.Reached):0:2, ' m');
  Flush(Output);
end;

// One seed: the family, the control and the page.
procedure Story(Seed: integer);
var Selected, Control: TFamilyLine;
begin
  WriteLn('A fish, ', WEIGHTS, ' weights, ', DAUGHTERS, ' daughters for every mother, ', SECONDS, ' s for each. Seed ', Seed);
  WriteLn;
  Selected := Family(Seed, true, true);
  if Selected.Reached[Selected.Last] >= POND then WriteLn(#10'Generation ', Selected.Last, ' reaches the pond.')
  else WriteLn(#10'Nobody has reached the pond.');
  Control := Family(Seed, false, false);
  WriteLn('The same changes without selection: generation ', GENERATIONS, ' gets ', Control.Reached[GENERATIONS]:0:2, ' m far, the best of all ',
    MaxValue(Control.Reached):0:2, ' m.');
  SaveFishPage(Selected, Control);
end;

var
  Seed, Last, n: integer;
begin
  DefaultFormatSettings.DecimalSeparator := '.';
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  Seed := StrToIntDef(ParamStr(1), 1); Last := StrToIntDef(ParamStr(2), Seed);
  if Last > Seed then for n := Seed to Last do Summary(n) else Story(Seed);
  Write('Press ENTER to quit'); ReadLn;
end.
