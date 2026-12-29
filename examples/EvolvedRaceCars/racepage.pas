unit racepage;
(*
racepage: writes a TRaceRecording as one HTML page that replays it in a browser, without any other file.

raceview.js and raceview.css draw the page. They are inside the program as the resource raceview.res. After a change
to one of them, run this in the folder of the example and build everything again (lazbuild -B or fpc -B):
  fpcres -of res -o raceview.res raceview.rc
tests/TestEvolvedRaceCars.pas fails when raceview.res is out of date.

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}

interface

uses racerecording;

function PageText(Recording: TRaceRecording): string;

implementation

{$R raceview.res}

uses {$IFDEF WINDOWS} Windows, {$ENDIF} Classes, SysUtils, gaterace, evolvedriver;   // Windows has RT_RCDATA

const
  SAMPLE_STEPS = 2;       // the page gets every second step of a drive
  PAY_KEYS: array[TReward] of string = ('gates', 'distance', 'once');
  END_KEYS: array[TRunEnd] of string = ('time', 'wall', 'finish');

function ResourceText(const Name: string): string;
var Stream: TResourceStream;
begin
  Stream := TResourceStream.Create(HInstance, Name, RT_RCDATA);
  SetLength(Result, Stream.Size);
  Stream.ReadBuffer(Result[1], Stream.Size);
  Stream.Free;
end;

procedure AddItem(var List: string; const Item: string);
begin
  if List <> '' then List := List + ',';
  List := List + Item;
end;

// Str always writes a decimal point, whatever the locale.
function Number(Value: double; Decimals: integer): string;
begin
  Str(Value:0:Decimals, Result);
end;

function LineJson(const a, b: TPoint2): string;
begin
  Result := '[' + Number(a.x, 1) + ',' + Number(a.y, 1) + ',' + Number(b.x, 1) + ',' + Number(b.y, 1) + ']';
end;

function RoadJson(Track: TRaceTrack): string;
var Pieces, Gates: string; i: integer;
begin
  Pieces := ''; Gates := '';
  for i := 0 to High(Track.Pieces) do AddItem(Pieces, LineJson(Track.Pieces[i].a, Track.Pieces[i].b));
  for i := 0 to High(Track.Gates) do AddItem(Gates, LineJson(Track.Gates[i].a, Track.Gates[i].b));
  Result := '{"length":' + IntToStr(Round(Track.Length)) + ',"halfWidth":' + Number(HALF_ROAD, 1) +
    ',"ring":[' + Number(Track.RingX, 1) + ',' + Number(Track.RingY, 1) + ',' + Number(Track.RingR, 1) + ']' +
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
    if Gate >= 0 then AddItem(Paid, Number(i * DT, 2) + ',' + IntToStr(Gate));
  end;
  Result := '{"pay":"' + PAY_KEYS[Reward] + '","points":' + IntToStr(Drive.Points) + ',"end":"' + END_KEYS[Drive.HowEnded] +
    '","seconds":' + Number(High(Drive.Steps) * DT, 2) + ',"samples":[' + Samples + '],"paid":[' + Paid + ']}';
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
  Result := '{"seed":' + IntToStr(Recording.Seed) + ',"gatePoints":' + IntToStr(POINTS) + ',"payAgainSeconds":' + Number(REARM, 0) +
    ',"sampleSeconds":' + Number(SAMPLE_STEPS * DT, 2) + ',"road":' + RoadJson(Recording.Track) + ',"stages":[' + Stages + ']}';
end;

function PageText(Recording: TRaceRecording): string;
begin
  Result := '<!doctype html>' + LineEnding +
    '<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">' + LineEnding +
    '<title>Evolved race cars, seed ' + IntToStr(Recording.Seed) + '</title>' + LineEnding +
    '<style>' + LineEnding + ResourceText('RACEVIEW_CSS') + '</style></head>' + LineEnding +
    '<body><script>' + LineEnding + ResourceText('RACEVIEW_JS') +
    'raceView.show(document.body, ' + RacesJson(Recording) + ');' + LineEnding + '</script></body></html>' + LineEnding;
end;

end.
