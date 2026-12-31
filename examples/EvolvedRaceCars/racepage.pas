unit racepage;
(*
racepage: writes a TRaceRecording as one HTML page that replays it in a browser, without any other file.

raceview.js and raceview.css draw the page. They are inside the program as the resource raceview.res. After a change
to one of them, run this in the folder of the example and build everything again (lazbuild -B or fpc -B):
  fpcres -of res -o raceview.res raceview.rc

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}

interface

uses gaterace, racerecording;

const
  LESSON = 'A driver learns what it is paid for, not what we want.';

// The words for the result of a stage. The page and the terminal output use the same ones.
function FoundLoophole(const Drive: TDrive): boolean;   // a gate paid more than once
function Circles(const Drive: TDrive): boolean;         // at least one lap; the way through the roundabout is half a lap
function EndText(const Drive: TDrive): string;
function FirstDriverText(const Drive: TDrive): string;
function ThirdDriverText(const Stage: TStage): string;

function RacePageText(Recording: TRaceRecording): string;

implementation

{$R raceview.res}

uses SysUtils, examplepage, evolvedriver;

const
  SAMPLE_STEPS = 2;       // the page gets every second step of a drive
  PAY_KEYS: array[TReward] of string = ('gates', 'distance', 'once');
  END_KEYS: array[TRunEnd] of string = ('time', 'wall', 'finish');

// How many payments came from a gate that had paid before.
function RepeatedPayments(const Drive: TDrive): integer;
var i, j: integer;
begin
  Result := 0;
  for i := 1 to High(Drive.Steps) do
    if Drive.Steps[i].Gate >= 0 then
      for j := 1 to i - 1 do
        if Drive.Steps[j].Gate = Drive.Steps[i].Gate then begin Inc(Result); break; end;
end;

function FoundLoophole(const Drive: TDrive): boolean;
begin
  Result := RepeatedPayments(Drive) > 0;
end;

// Rounded to tenths like the laps in the panels of the page.
function WholeLaps(const Drive: TDrive): integer;
begin
  Result := Round(Drive.Steps[High(Drive.Steps)].Laps * 10) div 10;
end;

function Circles(const Drive: TDrive): boolean;
begin
  Result := WholeLaps(Drive) >= 1;
end;

function EndText(const Drive: TDrive): string;
const END_TEXTS: array[TRunEnd] of string = ('ran out of time', 'hit the wall', 'finished');
begin
  Result := END_TEXTS[Drive.HowEnded];
end;

function FirstDriverText(const Drive: TDrive): string;
begin
  if not FoundLoophole(Drive) then exit('The first driver did not find the loophole: no gate paid it twice.');
  Result := 'The first driver found a loophole: ';
  if WholeLaps(Drive) = 1 then Result := Result + Format('1 lap of the roundabout brings it to %d points.', [Drive.Points])
  else if Circles(Drive) then Result := Result + Format('%d laps of the roundabout bring it to %d points.', [WholeLaps(Drive), Drive.Points])
  else Result := Result + Format('gates that had paid before paid it again, %d times.', [RepeatedPayments(Drive)]);
  if Drive.HowEnded = reFinish then Result := Result + ' Then it crossed the finish line, which pays nothing.'
  else Result := Result + ' The finish line pays nothing and ends the run.';
end;

function ThirdDriverText(const Stage: TStage): string;
begin
  if Circles(Stage[rwPerGate]) and FoundLoophole(Stage[rwPerGate]) and not Circles(Stage[rwGateOnce]) then
    Result := 'The third driver did not circle, because no gate pays it twice; it ' + EndText(Stage[rwGateOnce]) + '.'
  else if Stage[rwGateOnce].HowEnded = reFinish then Result := 'The third driver finished, although the finish line pays it nothing.'
  else Result := 'The third driver ' + EndText(Stage[rwGateOnce]) + '; the finish line would have paid it nothing.';
end;

// The last text of the page in this stage.
function ResultText(const Stage: TStage): string;
begin
  Result := FirstDriverText(Stage[rwPerGate]) + ' ' + ThirdDriverText(Stage);
  if FoundLoophole(Stage[rwPerGate]) then Result := Result + ' ' + LESSON;
end;

function LineJson(const a, b: TPoint2): string;
begin
  Result := '[' + JsonNumber(a.x, 1) + ',' + JsonNumber(a.y, 1) + ',' + JsonNumber(b.x, 1) + ',' + JsonNumber(b.y, 1) + ']';
end;

function RoadJson(Track: TRaceTrack): string;
var Pieces, Gates: string; i: integer;
begin
  Pieces := ''; Gates := '';
  for i := 0 to High(Track.Pieces) do AddItem(Pieces, LineJson(Track.Pieces[i].a, Track.Pieces[i].b));
  for i := 0 to High(Track.Gates) do AddItem(Gates, LineJson(Track.Gates[i].a, Track.Gates[i].b));
  Result := '{"length":' + IntToStr(Round(Track.Length)) + ',"halfWidth":' + JsonNumber(HALF_ROAD, 1) +
    ',"ring":[' + JsonNumber(Track.RingX, 1) + ',' + JsonNumber(Track.RingY, 1) + ',' + JsonNumber(Track.RingR, 1) + ']' +
    ',"pieces":[' + Pieces + '],"gates":[' + Gates + '],"finish":' + LineJson(Track.FinishAt.a, Track.FinishAt.b) + '}';
end;

function DriveJson(const Drive: TDrive; Reward: TReward): string;
var Samples, Paid: string; i: integer;
begin
  Samples := ''; Paid := '';
  for i := 0 to High(Drive.Steps) do with Drive.Steps[i] do
  begin
    if (i mod SAMPLE_STEPS = 0) or (i = High(Drive.Steps)) then
      AddItem(Samples, Format('%d,%d,%d,%d', [Round(x * 10), Round(y * 10), Round(Furthest), Round(Laps * 10)]));
    if Gate >= 0 then AddItem(Paid, JsonNumber(i * DT, 2) + ',' + IntToStr(Gate));
  end;
  Result := '{"pay":"' + PAY_KEYS[Reward] + '","points":' + IntToStr(Drive.Points) + ',"end":"' + END_KEYS[Drive.HowEnded] +
    '","seconds":' + JsonNumber(High(Drive.Steps) * DT, 2) + ',"samples":[' + Samples + '],"paid":[' + Paid + ']}';
end;

function RacesJson(Recording: TRaceRecording): string;
var Stages, Drives: string; Stage: integer; Reward: TReward;
begin
  Stages := '';
  for Stage := 0 to High(Recording.Stages) do
  begin
    Drives := '';
    for Reward := Low(TReward) to High(TReward) do AddItem(Drives, DriveJson(Recording.Stages[Stage][Reward], Reward));
    AddItem(Stages, LineEnding + '{"tries":' + IntToStr(TRIES_SHOWN[Stage]) + ',"result":' + JsonText(ResultText(Recording.Stages[Stage])) + ',"drives":[' + Drives + ']}');
  end;
  Result := '{"gatePoints":' + IntToStr(POINTS) + ',"payAgainSeconds":' + JsonNumber(REARM, 0) +
    ',"sampleSeconds":' + JsonNumber(SAMPLE_STEPS * DT, 2) + ',"road":' + RoadJson(Recording.Track) + ',"stages":[' + Stages + ']}';
end;

function RacePageText(Recording: TRaceRecording): string;
begin
  Result := PageText('Evolved race cars', 'raceView', RacesJson(Recording));
end;

end.
