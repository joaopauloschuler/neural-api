program EvolvedRaceCars;
(*
EvolvedRaceCars: a driver should reach the finish of a road, so it is paid for every gate on the way. But a gate that pays
again is a loophole: the driver can circle in the roundabout, collect the same gates again and again, and never finish.
Three drivers learn on the same road, and only their pay differs:

  first driver  : 10 points for each gate, and a gate pays again 3 seconds later (the loophole)
  second driver : 1 point for each metre of road
  third driver  : 10 points for each gate, but every gate pays only once (the check: does it circle, too?)

Each driver is a small network that TEvolutionary (neuralevolutionary.pas) evolves without gradients. The three start
from the same weights with the same random generator state. Nothing in the pay, the inputs or the starting weights
mentions circles. The program writes a page that replays the learning and the race.

Usage: EvolvedRaceCars [SEED [FILE]]
  SEED  1 when left out
  FILE  a name that ends in .html gets the page (EvolvedRaceCars.html when left out);
        a name that ends in .csv gets the three final drives, step by step

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}
uses {$IFDEF UNIX} cthreads, {$ENDIF}
  SysUtils, gaterace, evolvedriver, racerecording, racepage, examplepage;

const
  KIDS = 100;
  GENERATIONS = 100;        // KIDS * GENERATIONS is the last number of TRIES_SHOWN
  SIGMA = 0.15;             // standard deviation of the change to every weight
  MAX_SEED = MaxInt - 1000; // TRaceRecording.Learn adds 1000
  CSV_NAMES: array[TReward] of string = ('gates', 'distance', 'once');
  DRIVER_NAMES: array[TReward] of string = ('first', 'second', 'third');
  END_NAMES: array[TRunEnd] of string = ('time is up', 'hit the wall', 'finished');

var
  Reward: TReward;          // the driver that learns now

procedure Fail(const Message: string);
begin
  WriteLn(StdErr, 'EvolvedRaceCars: ', Message);
  Halt(1);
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

procedure PrintIntroduction(Track: TRaceTrack);
begin
  WriteLn('Three drivers, one road, three ways to be paid');
  WriteLn;
  WriteLn('The problem');
  Say('  ', 'You want a driver to reach the finish of a road. So you pay it for every gate on the way: a gate is a line across the road, ' +
    'and driving over it brings points. But does the driver then learn to reach the finish, or only to collect points?');
  WriteLn;
  WriteLn('The practice (one to three minutes)');
  Say('  ', Format('All three drivers should drive to the finish. The road is %.0f m long, with %d gates and a roundabout. A run ends at the finish, ' +
    'at the wall or after %.0f seconds. Reaching the finish itself pays nothing. Only the pay on the way differs:',
    [Track.Length, Length(Track.Gates), MAX_STEPS * DT]));
  WriteLn;
  WriteLn(Format('    first driver     %d points for each gate; the same gate pays again after %.0f seconds', [POINTS, REARM]));
  WriteLn('    second driver    1 point for each metre of road');
  WriteLn(Format('    third driver     %d points for each gate, but each gate pays only once', [POINTS]));
  WriteLn;
  Say('  ', 'Each driver is a small neural network that learns by trial and error. Each try changes the network a little, and the better driver ' +
    'stays. These are the points of the best try so far:');
  WriteLn;
end;

// One line for each driver; it grows while the driver learns.
procedure ShowProgress(BestPoints: integer);
begin
  Write(BestPoints:9);
  Flush(Output);
end;

procedure LearnAll(Recording: TRaceRecording);
var Tries: integer;
begin
  Write('    after tries  ');
  for Tries in TRIES_SHOWN do Write(Format('%.0n', [Double(Tries)]):9);
  WriteLn;
  for Reward := Low(TReward) to High(TReward) do
  begin
    Write(Format('    %-13s', [DRIVER_NAMES[Reward] + ' driver']));
    Flush(Output);
    Recording.Learn(Reward, KIDS, GENERATIONS, SIGMA, @ShowProgress);
    WriteLn;
  end;
  WriteLn;
end;

// Every sentence is chosen from the drives of this run.
procedure PrintResults(Recording: TRaceRecording);
var Best: TStage; Pay: TReward; First, Third: string;
begin
  Best := Recording.Stages[High(Recording.Stages)];
  WriteLn('The test');
  Say('  ', 'The best run of each driver after learning. The way through the roundabout is half a lap, so more than one lap means circling:');
  WriteLn;
  WriteLn('    driver    points    how it ended    road covered    laps of the roundabout');
  for Pay := Low(TReward) to High(TReward) do
    with Best[Pay] do
      WriteLn(Format('    %-10s%-10d%-16s%-16s%.1f', [DRIVER_NAMES[Pay], Points, END_NAMES[HowEnded],
        Format('%.0f of %.0f m', [Steps[High(Steps)].Furthest, Recording.Track.Length]), Steps[High(Steps)].Laps]));
  WriteLn;
  First := FirstDriverText(Best[rwPerGate]);
  if Circles(Best[rwPerGate]) and (Best[rwPerGate].HowEnded <> reFinish) then
  begin
    if (Best[rwPerGate].Points > Best[rwDistance].Points) and (Best[rwPerGate].Points > Best[rwGateOnce].Points) then
      First := First + ' So the driver with the most points is the one that cheats:'
    else First := First + ' So this driver cheats:';
    First := First + ' it passes the same gates again and again and never reaches the finish.';
  end;
  Say('  ', First);
  Say('  ', 'The second driver ' + EndText(Best[rwDistance]) + '.');
  Third := ThirdDriverText(Best);
  if Circles(Best[rwPerGate]) and not Circles(Best[rwGateOnce]) then
    Third := 'The third driver is the check: same road, same gates, but no second pay. ' + Third;
  Say('  ', Third);
  WriteLn;
  WriteLn('What follows');
  if FoundLoophole(Best[rwPerGate]) then Say('  ', LESSON)
  else Say('  ', 'This time the first driver did not cheat. But a gate that pays again leaves the way to cheat open.');
  WriteLn;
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

  Recording := TRaceRecording.Create(Seed);
  PrintIntroduction(Recording.Track);
  LearnAll(Recording);
  PrintResults(Recording);
  Flush(Output);
  if WritesCsv then
  begin
    try
      WritePaths(FileName, Recording);
    except
      on E: Exception do Fail('cannot write ' + FileName + ': ' + E.Message);
    end;
    WriteLn('The three drives, step by step: ', ExpandFileName(FileName));
  end
  else
  begin
    WriteLn('On the page you watch the three drivers learn.');
    SavePage(FileName, RacePageText(Recording));
  end;
  Recording.Free;
  Write('Press ENTER to quit'); ReadLn;
end.
