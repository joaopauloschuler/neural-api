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

uses racerecording;

function RacePageText(Recording: TRaceRecording): string;

implementation

{$R raceview.res}

uses SysUtils, examplepage, gaterace, evolvedriver;

const
  SAMPLE_STEPS = 2;       // the page gets every second step of a drive
  PAY_KEYS: array[TReward] of string = ('gates', 'distance', 'once');
  END_KEYS: array[TRunEnd] of string = ('time', 'wall', 'finish');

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
    AddItem(Stages, LineEnding + '{"tries":' + IntToStr(TRIES_SHOWN[Stage]) + ',"drives":[' + Drives + ']}');
  end;
  Result := '{"gatePoints":' + IntToStr(POINTS) + ',"payAgainSeconds":' + JsonNumber(REARM, 0) +
    ',"sampleSeconds":' + JsonNumber(SAMPLE_STEPS * DT, 2) + ',"road":' + RoadJson(Recording.Track) + ',"stages":[' + Stages + ']}';
end;

function RacePageText(Recording: TRaceRecording): string;
begin
  Result := PageText('Evolved race cars', 'raceView', RacesJson(Recording));
end;

end.
