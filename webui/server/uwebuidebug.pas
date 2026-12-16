unit uwebuidebug;

(*
uwebuidebug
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

Coded by Claude (AI).
*)

// uwebuidebug -- fake jobs for manual and automated UI checks: POST
// /api/debug/job, mounted only with --debug-endpoints.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, fphttpserver, neuralchathttp, uwebuijobs,
  uwebuihttp;

type
  // Counts 100 ms ticks for Seconds; FailHalfway raises at the middle tick.
  // On the download lane it reports a fraction only, like a download.
  TWebUIDebugJob = class(TWebUIJob)
  private
    FTickCount: integer;
    FFailHalfway: boolean;
    FIndeterminate: boolean;
  protected
    procedure Execute(); override;
  public
    constructor Create(ALane: TWebUIJobLane; Seconds: double;
      AFailHalfway, AIndeterminate: boolean; const ATitle: string);
  end;

  // POST /api/debug/job {"lane":"compute|download","seconds":5,"fail":false,
  // "indeterminate":false,"title":".."} -> {"now_ms":..,"job":{..}}.
  TWebUIDebugFeature = class(TWebUIFeature)
  private
    procedure HandleCreateJob(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    procedure RegisterRoutes(); override;
  end;

implementation

const
  csDebugTickMs = 100;
  csDebugMaxSeconds = 600;

constructor TWebUIDebugJob.Create(ALane: TWebUIJobLane; Seconds: double;
  AFailHalfway, AIndeterminate: boolean; const ATitle: string);
var
  JobKind: string;
begin
  if ALane = wjlDownload then JobKind := 'download' else JobKind := 'debug';
  inherited Create(JobKind, ATitle, ALane);
  FTickCount := Round(Seconds * 1000 / csDebugTickMs);
  if FTickCount < 1 then FTickCount := 1;
  FFailHalfway := AFailHalfway;
  FIndeterminate := AIndeterminate;
end;

procedure TWebUIDebugJob.Execute();
var
  TickIndex: integer;
begin
  for TickIndex := 1 to FTickCount do
  begin
    Sleep(csDebugTickMs);
    CheckCancelled();
    if FFailHalfway and (TickIndex * 2 >= FTickCount) then
      raise Exception.Create('The debug job failed on purpose halfway.' +
        ' Start another debug job to try again.');
    if FIndeterminate then
      ReportProgress(-1, 0, 0, Format('%d ticks', [TickIndex]))
    else if Lane = wjlDownload then
      ReportProgress(TickIndex / FTickCount, 0, 0,
        Format('File 1 of 1: debug-%d.bin', [Id]))
    else
      ReportProgress(TickIndex / FTickCount, TickIndex, FTickCount, '');
  end;
  SetResultValue('ticks', TJSONIntegerNumber.Create(FTickCount));
end;

procedure TWebUIDebugFeature.RegisterRoutes();
begin
  Handler.AddRoute('POST', '/api/debug/job', @HandleCreateJob);
end;

procedure TWebUIDebugFeature.HandleCreateJob(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Body: TJSONObject;
  LaneText, Title: string;
  Lane: TWebUIJobLane;
  Seconds: double;
  JobId: integer;
begin
  if not ParseRequestObject(ARequest, AResponse, Body) then exit;
  try
    LaneText := Body.Get('lane', 'compute');
    if LaneText = 'compute' then Lane := wjlCompute
    else if LaneText = 'download' then Lane := wjlDownload
    else
    begin
      SendError(AResponse, 400, '"lane" must be "compute" or "download".' +
        ' Send one of the two.');
      exit;
    end;
    Seconds := Body.Get('seconds', 5.0);
    if (Seconds <= 0) or (Seconds > csDebugMaxSeconds) then
    begin
      SendError(AResponse, 400, Format('"seconds" must be above 0 and at' +
        ' most %d. Send a smaller number.', [csDebugMaxSeconds]));
      exit;
    end;
    Title := Body.Get('title', '');
    if Title = '' then
      if Lane = wjlDownload then
        Title := 'Download debug file · ' + FloatToStrF(Seconds, ffGeneral, 4, 0) + ' s'
      else Title := 'Debug job · ' + FloatToStrF(Seconds, ffGeneral, 4, 0) + ' s';
    JobId := Handler.JobSystem.Submit(TWebUIDebugJob.Create(Lane, Seconds,
      Body.Get('fail', false), Body.Get('indeterminate', false), Title));
    SendJSONWithTime(AResponse, 200, 'job',
      Handler.JobSystem.Jobs.SnapshotJSON(JobId));
  finally
    Body.Free;
  end;
end;

end.
