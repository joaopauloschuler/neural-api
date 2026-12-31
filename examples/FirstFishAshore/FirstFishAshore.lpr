program FirstFishAshore;
(*
FirstFishAshore: a pond dries out, the next one is 5 m away over land, and no fish can walk or be taught to. An orange family tries
it. The brain of each fish is a small neural network that moves her two front fins, and the first mother's brain is random. Every
mother has 12 daughters, whose brains differ from hers a little, by chance. The daughter who gets furthest in 15 seconds becomes the
next mother, until one of them reaches the new pond. A blue family gets the same kind of changes, but a daughter drawn by lot
becomes the next mother. It shows whether chance alone would be enough.

Prints how far the mothers of both families get, and writes FirstFishAshore.html, a page that shows some of them walk.

Usage: FirstFishAshore [FIRST_SEED [LAST_SEED]]      (1 and 1; with more seeds than one, one line for each and no page)

Copyright (C) 2026 Joao Paulo Schwarz Schuler. GNU General Public License, version 2 or later.

Coded by Claude (AI).
*)
{$mode objfpc}{$H+}{$MINFPCONSTPREC 64}
uses {$IFDEF UNIX} cthreads, {$ENDIF} SysUtils, Math, mudfish, fishpage, examplepage;

const
  ROW_STEP = 5;                  // the table shows generation 1, every fifth one and the last one

function DistanceText(Metres: double): string;
begin
  Result := Format('%.2f m', [Abs(Metres)]);
  if Round(100 * Metres) < 0 then Result := Result + ' behind the start';
end;

// One family, until a mother reaches the pond; without selection always GENERATIONS.
function Family(Seed: integer; Selection, Print: boolean): TFamilyLine;
var Fam: TFamily; Brain: TBrain; Chosen, n: integer; IsLast: boolean;
begin
  Brain := TBrain.Create(); Fam := TFamily.Create(Seed);
  Result.Reached[1] := Walk(Brain, Fam.Mother);
  n := 1;
  repeat
    Result.Mothers[n] := Fam.Mother;
    IsLast := (n = GENERATIONS) or (Selection and (Result.Reached[n] >= POND));
    if Print and ((n = 1) or (n mod ROW_STEP = 0) or IsLast) then
    begin
      WriteLn('    generation ', n:2, '    ', DistanceText(Result.Reached[n]));
      Flush(Output);
    end;
    if IsLast then break;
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
  WriteLn('        blue family, drawn by lot: the last ', Line.Reached[GENERATIONS]:0:2, ' m, the best of all ', MaxValue(Line.Reached):0:2, ' m');
  Flush(Output);
end;

procedure PrintIntroduction();
begin
  WriteLn(TITLE);
  WriteLn;
  WriteLn('The problem');
  Say('  ', PROBLEM);
  WriteLn;
  WriteLn('The practice (can take some minutes)');
  Say('  ', Format('An orange family tries it. The brain of each fish is a small neural network that moves her two front fins. The first ' +
    'mother''s brain is random. Every mother has %d daughters, whose brains differ from hers a little, by chance. Each daughter has %d ' +
    'seconds, and the one who gets furthest becomes the next mother.', [DAUGHTERS, SECONDS]));
  WriteLn;
  Say('  ', 'No fish learns during her walk. From mother to daughter only the brain changes, not the body.');
  WriteLn;
  Say('  ', Format('This is how far the orange mothers get. The new pond is at %.2f m:', [POND]));
  WriteLn;
end;

// One seed: the orange family, the blue family and the page.
procedure Story(Seed: integer);
var Orange, Blue: TFamilyLine;
begin
  PrintIntroduction();
  Orange := Family(Seed, true, true);
  WriteLn;
  if Orange.Reached[Orange.Last] >= POND then WriteLn('  Generation ', Orange.Last, ' reaches the new pond.')
  else WriteLn('  In ', Orange.Last, ' generations no orange mother reaches the new pond.');
  WriteLn;
  WriteLn('The test (can take some minutes)');
  Say('  ', QuestionText(Orange) + ' A blue family begins with the same first mother and has the same kind of ' +
    'random changes. But its next mother is drawn by lot. This is how far the best mother of each family gets:');
  WriteLn;
  Flush(Output);
  Blue := Family(Seed, false, false);
  WriteLn('    family    who becomes the next mother       best mother');
  WriteLn('    orange    the daughter who gets furthest    ', DistanceText(Orange.Reached[Furthest(Orange)]));
  WriteLn('    blue      a daughter drawn by lot           ', DistanceText(Blue.Reached[Furthest(Blue)]));
  WriteLn;
  Say('  ', BlueText(Orange, Blue) + ' ' + REASON);
  WriteLn;
  WriteLn('What follows');
  Say('  ', FollowsText(Orange, Blue));
  WriteLn;
  SaveFishPage(Orange, Blue);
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
