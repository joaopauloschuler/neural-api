program EvolvedRaceCars;
(*
EvolvedRaceCars: evolves small driving networks on the same track under three rewards, with TEvolutionary
(neuralevolutionary.pas) instead of gradients, and writes a page that replays the learning and the race.

  gates, again and again : 10 points per gate, and a gate pays again 3 seconds later (the loophole)
  distance               : paid for the distance reached along the road (control)
  gates, only once       : 10 points per gate, every gate pays only once (control)

The three start from the same weights with the same random generator state. Nothing in the rewards, the inputs
or the starting weights mentions circles.

Usage: EvolvedRaceCars [SEED [FILE]]
  SEED  1 when left out
  FILE  a name that ends in .html gets the page (EvolvedRaceCars.html when left out);
        a name that ends in .csv gets the three final drives, step by step

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, termio, {$ENDIF} {$IFDEF WINDOWS} Windows, {$ENDIF}
  SysUtils, gaterace, evolvedriver, racerecording, racepage;

const
  KIDS = 100;
  GENERATIONS = 100;        // KIDS * GENERATIONS is the last number of TRIES_SHOWN
  SIGMA = 0.15;             // standard deviation of the change to every weight
  MAX_SEED = MaxInt - 1000; // TRaceRecording.Learn adds 1000
  CSV_NAMES: array[TReward] of string = ('gates', 'distance', 'once');
  PAY_NAMES: array[TReward] of string = ('gates, again and again', 'distance', 'gates, only once');
  END_NAMES: array[TRunEnd] of string = ('time is up', 'hit the wall', 'finished');

var
  Reward: TReward;          // the driver that learns now
  ShowsEveryReport: boolean;

procedure Fail(const Message: string);
begin
  WriteLn(StdErr, 'EvolvedRaceCars: ', Message);
  Halt(1);
end;

function StdErrIsTerminal(): boolean;
begin
  {$IFDEF UNIX}
  Result := IsATTY(StdErrorHandle) = 1;
  {$ELSE}
  Result := GetFileType(StdErrorHandle) = FILE_TYPE_CHAR;
  {$ENDIF}
end;

// Stops the program before the long learning if the file cannot be written. An existing file keeps its content.
procedure CheckIsWritable(const FileName: string);
var Handle: THandle; IsNew: boolean;
begin
  IsNew := not FileExists(FileName);
  if IsNew then Handle := FileCreate(FileName) else Handle := FileOpen(FileName, fmOpenWrite or fmShareDenyNone);
  if Handle = THandle(-1) then Fail('cannot write ' + FileName + ': ' + SysErrorMessage(GetLastOSError()));
  FileClose(Handle);
  if IsNew then DeleteFile(FileName);
end;

// Rewrites one line on a terminal; elsewhere it writes only the last report of each driver.
procedure ShowProgress(Tries, TotalTries, BestPoints: integer);
begin
  if not ShowsEveryReport and (Tries < TotalTries) then exit;
  if ShowsEveryReport then Write(StdErr, #13);
  Write(StdErr, Format('Driver %d (%s): %.0n of %.0n tries, best %d points',
    [Ord(Reward) + 1, PAY_NAMES[Reward], Double(Tries), Double(TotalTries), BestPoints]));
  if Tries = TotalTries then WriteLn(StdErr);
end;

procedure PrintResults(Recording: TRaceRecording);
var Pay: TReward;
begin
  WriteLn('paid for                points  how it ended  seconds  road covered   laps');
  for Pay := Low(TReward) to High(TReward) do
    with Recording.Stages[High(Recording.Stages)][Pay] do
      WriteLn(PAY_NAMES[Pay], Points:30 - Length(PAY_NAMES[Pay]), '  ', END_NAMES[HowEnded], High(Steps) * DT:21 - Length(END_NAMES[HowEnded]):1,
        Round(Steps[High(Steps)].Furthest):12, ' m', Steps[High(Steps)].Laps:7:1);
end;

procedure WritePaths(const FileName: string; Recording: TRaceRecording);
var Paths: Text; Pay: TReward; i: integer;
begin
  AssignFile(Paths, FileName); Rewrite(Paths);
  WriteLn(Paths, 'paid_for,seconds,x,y,heading,gate');
  for Pay := Low(TReward) to High(TReward) do
    with Recording.Stages[High(Recording.Stages)][Pay] do
      for i := 1 to High(Steps) do
        WriteLn(Paths, CSV_NAMES[Pay], ',', i * DT:0:2, ',', Steps[i].x:0:2, ',', Steps[i].y:0:2, ',', Steps[i].Heading:0:3, ',', Steps[i].Gate);
  CloseFile(Paths);
end;

procedure WritePage(const FileName: string; Recording: TRaceRecording);
var Page: Text;
begin
  AssignFile(Page, FileName); Rewrite(Page);
  Write(Page, PageText(Recording));
  CloseFile(Page);
end;

var
  Recording: TRaceRecording;
  Seed: int64;              // TryStrToInt accepts numbers that do not fit an integer
  FileName: string;
  WritesCsv: boolean;
begin
  DefaultFormatSettings.ThousandSeparator := ',';
  if ParamCount > 2 then Fail('too many arguments. Usage: EvolvedRaceCars [SEED [FILE]]');
  Seed := 1;
  if (ParamCount >= 1) and (not TryStrToInt64(ParamStr(1), Seed) or (Seed < Low(integer)) or (Seed > MAX_SEED)) then
    Fail('SEED must be a whole number from ' + IntToStr(Low(integer)) + ' to ' + IntToStr(MAX_SEED) + ', not "' + ParamStr(1) + '". Usage: EvolvedRaceCars [SEED [FILE]]');
  if ParamCount = 2 then FileName := ParamStr(2) else FileName := 'EvolvedRaceCars.html';
  WritesCsv := LowerCase(ExtractFileExt(FileName)) = '.csv';
  if not WritesCsv and (LowerCase(ExtractFileExt(FileName)) <> '.html') then
    Fail('FILE must end in .html (the page) or .csv (the drives, step by step), not "' + FileName + '".');
  CheckIsWritable(FileName);

  ShowsEveryReport := StdErrIsTerminal();
  Recording := TRaceRecording.Create(Seed);
  WriteLn('Seed ', Seed, ': three drivers of ', WEIGHTS, ' weights learn on a road of ', Recording.Track.Length:0:0, ' m with ',
    Length(Recording.Track.Gates), ' gates and one roundabout.');
  WriteLn;
  Flush(Output);
  for Reward := Low(TReward) to High(TReward) do Recording.Learn(Reward, KIDS, GENERATIONS, SIGMA, @ShowProgress);
  PrintResults(Recording);
  WriteLn;
  Flush(Output);
  try
    if WritesCsv then WritePaths(FileName, Recording) else WritePage(FileName, Recording);
  except
    on E: Exception do Fail('cannot write ' + FileName + ': ' + E.Message);
  end;
  if WritesCsv then WriteLn('The three drives, step by step: ', ExpandFileName(FileName))
  else WriteLn('Open this page in a browser: ', ExpandFileName(FileName));
  Recording.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
