program WebUIServer;
(*
WebUIServer: the HTTP server of the CAI Neural API browser user interface
(webui/client). It serves the client files, a JSON API under /api/ and the
generated files of the data folder under /files/. There is no login: it
listens on 127.0.0.1 by default, so only this computer can reach it.

  WebUIServer [--host 127.0.0.1] [--port 8090] [--checkpoint-dir DIR]
              [--data-dir DIR] [--client-dir DIR] [--catalogue PATH]
              [--debug-endpoints] [--test-hub-endpoint URL]

The job system (webui/server/uwebuijobs.pas) runs compute jobs one at a time
on one worker thread and downloads on a second one; the HTTP side
(webui/server/uwebuihttp.pas) is threaded and only submits jobs and reads
snapshots. webui/docs/API.md lists the endpoints and their JSON.

Ctrl+C (SIGINT) or SIGTERM stops the program: running jobs are cancelled,
then the server and the job threads end. A second Ctrl+C ends it at once.

--selftest runs the offline checks (no checkpoint, no internet) and exits.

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

{$mode objfpc}{$H+}

uses
  // cmem is skipped in the Debug build mode: it enables Valgrind (-gv), and
  // FPC then pulls in cmem itself, so naming it here is a duplicate.
  {$IFDEF UNIX}{$IFNDEF Debug}cmem,{$ENDIF} cthreads, BaseUnix,{$ENDIF}
  Classes, SysUtils, neuralhfhub, neuralchathttp, uwebuioptions, uwebuijobs,
  uwebuihttp, uwebuidebug, uwebuicheckpoints, uwebuichat, uwebuioutputs,
  uwebuispeech, uwebuimusic, uwebuisynth, uwebuisynthstudio, uwebuiimage, uwebuisettings, uwebuiaddedmodels,
  uwebuiuploads, uwebuiupscale, uwebuitranscribe, uwebuisoundcheck, uwebuicutout, uwebuicolorize, uwebuiblur, uwebuidetect, uwebuierase, uwebuitranslate, uwebuidescribe, uwebuidatasets,
  uwebuiclassifiers, uwebuiclassifierfiles, uwebuiclassify, uwebuiclassifiercheck, uwebuiffmpeg, uwebuivideo, uwebuisubtitlevideo, uwebuihubdatasets,
  uwebuidatasetcatalogue, uwebuidatasetimports, uwebuiimagestyles, uwebuisavedtables, uwebuisorttexts, uwebuitexttables, uwebuitablecolumns, uwebuigrouprows, uwebuitabletotals, uwebuiunusualrows, uwebuipredictcolumn, uwebuiforecast, uwebuifindduplicates, uwebuimatchtables, uwebuistacktables, uwebuilabeltexts, uwebuisimilarphotos, uwebuisearchtexts, uwebuifindphotos, uwebuianimatedgif, uwebuimovingphoto,
  uwebuinetworks, uwebuidependencies, uwebuicoder,
  {$IFDEF UNIX}nccommand,{$ENDIF} uwebuiselftest;

// ---------------------------------------------------------------------------
// Ctrl+C / SIGTERM
// ---------------------------------------------------------------------------
var
  // The handler the stop signals stop; set while the server runs.
  SignalStopHandler: TWebUIHTTPHandler = nil;

{$IFDEF UNIX}
// The first one only sets the handler's stop flag; the accept-idle loop acts on it. The
// next one kills the running command of Coder, removes its files and ends the program.
procedure HandleStopSignal(Signal: cint; Info: PSigInfo; Context: PSigContext); cdecl;
begin
  if (SignalStopHandler <> nil) and not SignalStopHandler.StopRequested() then
    SignalStopHandler.RequestStop()
  else KillCommandsAndExit(Signal);
end;

// SIGINT/SIGTERM request a clean stop; a second one kills.
procedure InstallStopSignals();
var
  Action: SigActionRec;
begin
  FillChar(Action, SizeOf(Action), 0);
  Action.sa_handler := SigActionHandler(@HandleStopSignal);
  Action.sa_flags := SA_SIGINFO;
  fpSigEmptySet(Action.sa_mask);
  fpSigAction(SIGINT, @Action, nil);
  fpSigAction(SIGTERM, @Action, nil);
end;

// Before the selftest and the server: a browser closing a connection, or an
// ffmpeg that ended while frames were written to it, is an error, not the end.
procedure IgnoreBrokenPipes();
var
  Action: SigActionRec;
begin
  FillChar(Action, SizeOf(Action), 0);
  Action.sa_handler := SigActionHandler(SIG_IGN);
  fpSigEmptySet(Action.sa_mask);
  fpSigAction(SIGPIPE, @Action, nil);
end;
{$ELSE}
// Ctrl+C / Ctrl+Break: the first requests a clean stop (true: handled); the
// next returns false, so the default handler ends the program.
function HandleCtrlBreak(IsCtrlBreak: boolean): boolean;
begin
  Result := (SignalStopHandler <> nil) and not SignalStopHandler.StopRequested();
  if Result then SignalStopHandler.RequestStop();
end;

procedure InstallStopSignals();
begin
  SysSetCtrlBreakHandler(@HandleCtrlBreak);
end;

procedure IgnoreBrokenPipes();
begin
end;
{$ENDIF}

// ---------------------------------------------------------------------------
// Main.
// ---------------------------------------------------------------------------
var
  Opt: TWebUIOptions;
  Args: TStringList;
  JobSystem: TWebUIJobSystem;
  Handler: TWebUIHTTPHandler;
  Server: TChatHTTPServer;
  Catalogue: TWebUICheckpointCatalogue;
  OutputStore: TWebUIOutputStore;
  UploadStore: TWebUIUploadStore;
  DatasetStore: TWebUIDatasetStore;
  StyleStore: TWebUIImageStyleStore;
  SynthSessionStore: TWebUISynthSessionStore;
  CheckpointFeature: TWebUICheckpointFeature;
  OutputsFeature: TWebUIOutputsFeature;
  CoderFeature: TWebUICoderFeature;
  Ffmpeg: TWebUIFfmpeg;
  VideoProber, SubtitleVideoProber: TWebUIVideoProber;
  // Open until the program ends, which releases the lock.
  DataFolderLock: THandle;
  OutputsDir, DataFolderLockText, SettingsFileNote, AddedModelsNote,
    ClassifiersNote: string;
  ArgPos, StaleTempCount, OrphanCount, OldUploadCount, OldDatasetCount,
    UnreadableDatasetCount, RemovedClassifierCount: integer;
begin
  IgnoreBrokenPipes();
  Args := TStringList.Create;
  for ArgPos := 1 to ParamCount do Args.Add(ParamStr(ArgPos));
  if not ParseWebUIOptions(Args, Opt) then
  begin
    Args.Free;
    WriteLn('Error: ', Opt.ErrorMsg);
    WriteLn;
    PrintWebUIUsage();
    Halt(1);
  end;
  Args.Free;
  if Opt.SelfTest then
  begin
    if RunWebUISelfTest(Opt.SelfTestSections) > 0 then Halt(1);
    Halt(0);
  end;
  if Opt.ShowHelp then
  begin
    PrintWebUIUsage();
    Halt(0);
  end;
  if Opt.CheckpointDir <> '' then HubSetCacheDir(Opt.CheckpointDir);
  // An absolute folder: the delete rules compare expanded paths.
  HubSetCacheDir(ExpandFileName(HubGetCacheDir));
  // Every Halt comes before the job system exists: no worker thread is left.
  Catalogue := TWebUICheckpointCatalogue.Create;
  try
    Catalogue.LoadFromPath(Opt.CataloguePath);
  except
    on E: EWebUICatalogueError do
    begin
      WriteLn(StdErr, 'Error: ', E.Message);
      Halt(1);
    end;
  end;
  if not ForceDirectories(Opt.DataDir) then
  begin
    WriteLn(StdErr, 'Error: ', DataFolderCreateErrorText(Opt.DataDir));
    Halt(1);
  end;
  // Before anything changes in the data folder: the cleanups below would
  // delete the files another server is using.
  if not LockDataFolder(Opt.DataDir, DataFolderLock, DataFolderLockText) then
  begin
    WriteLn(StdErr, 'Error: ', DataFolderLockText);
    Halt(1);
  end;
  if DataFolderLockText <> '' then
  begin
    WriteLn(StdErr, 'Warning: ', DataFolderLockText);
    Flush(StdErr); // buffered when it goes to a log file
  end;
  OutputsDir := IncludeTrailingPathDelimiter(Opt.DataDir) + csWebUIOutputsFolder;
  if not ForceDirectories(OutputsDir) then
  begin
    WriteLn(StdErr, 'Error: ', DataFolderCreateErrorText(OutputsDir));
    Halt(1);
  end;
  // After the data folder exists: an unreadable file is renamed there.
  AddedModelsNote := Catalogue.LoadAddedModels(
    IncludeTrailingPathDelimiter(Opt.DataDir) + csWebUIAddedModelsFile);
  OutputStore := TWebUIOutputStore.Create(OutputsDir);
  // Left by a program that stopped while a job wrote its output.
  StaleTempCount := OutputStore.RemoveStaleTempFiles();
  OrphanCount := OutputStore.RemoveOrphanFiles();
  // An upload lives only until its job ends: none survives a restart.
  UploadStore := TWebUIUploadStore.Create(IncludeTrailingPathDelimiter(
    Opt.DataDir) + csWebUIUploadsFolder);
  OldUploadCount := UploadStore.RemoveAllFiles();
  // A dataset the page was still sending when the program stopped is deleted.
  DatasetStore := TWebUIDatasetStore.Create(IncludeTrailingPathDelimiter(
    Opt.DataDir) + csWebUIDatasetsFolder);
  OldDatasetCount := DatasetStore.LoadAll(UnreadableDatasetCount);
  StyleStore := TWebUIImageStyleStore.Create(Opt.DataDir);
  // The program file is compiled at every build: a rebuilt server renders again.
  SynthStudioBuildStamp := {$I %DATE%} + ' ' + {$I %TIME%};
  SynthSessionStore := TWebUISynthSessionStore.Create(
    IncludeTrailingPathDelimiter(Opt.DataDir) + csWebUISynthSessionsFolder);
  // After LoadAddedModels: lists the trained classifiers that file lacks,
  // those of trainings a crash cut off (their .partial folders) too.
  ClassifiersNote := RestoreClassifierFolders(Opt.DataDir, Catalogue,
    RemovedClassifierCount);
  // Found once; when missing only what needs it is off.
  Ffmpeg := TWebUIFfmpeg.Create(Opt.FfmpegPath, GetEnvironmentVariable('PATH'));
  VideoProber := TWebUIVideoProber.Create(Ffmpeg);
  SubtitleVideoProber := TWebUIVideoProber.Create(Ffmpeg, true);
  JobSystem := TWebUIJobSystem.Create(50);
  Handler := TWebUIHTTPHandler.Create(Opt, JobSystem);
  SettingsFileNote := Handler.EngineSettings.LoadFromFile(
    IncludeTrailingPathDelimiter(Opt.DataDir) + csWebUIEngineSettingsFile);
  if Opt.DebugEndpoints then Handler.AddFeature(TWebUIDebugFeature.Create);
  CheckpointFeature := TWebUICheckpointFeature.Create(Catalogue,
    Opt.TestHubEndpoint);
  Handler.AddFeature(CheckpointFeature);
  Handler.AddFeature(TWebUIAddedModelsFeature.Create(CheckpointFeature,
    Opt.TestHubEndpoint));
  Handler.AddFeature(TWebUIChatFeature.Create(Catalogue, UploadStore));
  OutputsFeature := TWebUIOutputsFeature.Create(OutputStore);
  Handler.AddFeature(OutputsFeature);
  Handler.AddFeature(TWebUISpeechFeature.Create(Catalogue, OutputStore));
  Handler.AddFeature(TWebUIMusicFeature.Create(Catalogue, OutputStore));
  Handler.AddFeature(TWebUISynthFeature.Create(OutputStore));
  Handler.AddFeature(TWebUISynthStudioFeature.Create(SynthSessionStore,
    OutputStore, Ffmpeg));
  Handler.AddFeature(TWebUIImageFeature.Create(Catalogue, OutputStore,
    UploadStore, StyleStore));
  Handler.AddFeature(TWebUIUploadsFeature.Create(UploadStore, VideoProber,
    SubtitleVideoProber));
  Handler.AddFeature(TWebUIUpscaleFeature.Create(Catalogue, OutputStore,
    UploadStore));
  Handler.AddFeature(TWebUIImageEditFeature.Create(Catalogue, OutputStore,
    UploadStore));
  Handler.AddFeature(TWebUITranscribeFeature.Create(Catalogue, OutputStore,
    UploadStore));
  Handler.AddFeature(TWebUISoundCheckFeature.Create(OutputStore, UploadStore));
  Handler.AddFeature(TWebUISoundLoudnessFeature.Create(OutputStore, UploadStore));
  Handler.AddFeature(TWebUISoundMixFeature.Create(OutputStore, UploadStore));
  Handler.AddFeature(TWebUISoundNoiseFeature.Create(OutputStore, UploadStore));
  Handler.AddFeature(TWebUISoundCutFeature.Create(OutputStore, UploadStore));
  Handler.AddFeature(TWebUISoundEffectFeature.Create(OutputStore, UploadStore));
  Handler.AddFeature(TWebUICutoutFeature.Create(Catalogue, OutputStore,
    UploadStore));
  Handler.AddFeature(TWebUIColorizeFeature.Create(Catalogue, OutputStore,
    UploadStore));
  Handler.AddFeature(TWebUIBlurFeature.Create(Catalogue, OutputStore,
    UploadStore));
  Handler.AddFeature(TWebUIBlurAdjustFeature.Create(OutputStore));
  Handler.AddFeature(TWebUIMovingPhotoFeature.Create(Catalogue, OutputStore,
    UploadStore));
  Handler.AddFeature(TWebUIMovingPhotoAdjustFeature.Create(OutputStore));
  Handler.AddFeature(TWebUIDetectFeature.Create(Catalogue, OutputStore,
    UploadStore));
  Handler.AddFeature(TWebUIDetectHideFeature.Create(OutputStore));
  Handler.AddFeature(TWebUIEraseFeature.Create(Catalogue, OutputStore,
    UploadStore));
  Handler.AddFeature(TWebUITranslateFeature.Create(Catalogue, OutputStore));
  Handler.AddFeature(TWebUIDescribeFeature.Create(Catalogue, OutputStore,
    UploadStore));
  Handler.AddFeature(TWebUIDatasetsFeature.Create(DatasetStore, Catalogue));
  Handler.AddFeature(TWebUIFolderImports.Create(Opt.DataDir, DatasetStore));
  Handler.AddFeature(TWebUIFolderImports.Create(Opt.DataDir, nil, Catalogue));
  Handler.AddFeature(TWebUIImageStylesFeature.Create(StyleStore));
  Handler.AddFeature(TWebUIDatasetCatalogueFeature.Create(Opt.DataDir,
    Opt.TestHubEndpoint));
  Handler.AddFeature(TWebUIHubDatasetsFeature.Create(DatasetStore,
    Opt.TestHubEndpoint));
  Handler.AddFeature(TWebUIClassifierTrainingFeature.Create(Catalogue,
    DatasetStore, Opt.DataDir));
  Handler.AddFeature(TWebUIClassifierFilesFeature.Create(CheckpointFeature,
    UploadStore, Opt.DataDir));
  Handler.AddFeature(TWebUINetworksFeature.Create(DatasetStore));
  Handler.AddFeature(TWebUIClassifyFeature.Create(Catalogue, OutputStore,
    UploadStore));
  Handler.AddFeature(TWebUIClassifyExplanationFeature.Create(Catalogue,
    OutputStore));
  Handler.AddFeature(TWebUIClassifierCheckFeature.Create(Catalogue,
    DatasetStore));
  Handler.AddFeature(TWebUISortTextsFeature.Create(Catalogue, OutputStore));
  Handler.AddFeature(TWebUITextTablesFeature.Create(Catalogue, OutputStore));
  Handler.AddFeature(TWebUISavedTablesFeature.Create(OutputStore));
  Handler.AddFeature(TWebUIPredictColumnFeature.Create(OutputStore));
  Handler.AddFeature(TWebUIForecastFeature.Create(OutputStore));
  Handler.AddFeature(TWebUIFindDuplicatesFeature.Create(OutputStore));
  Handler.AddFeature(TWebUIMatchTablesFeature.Create(OutputStore));
  Handler.AddFeature(TWebUIStackTablesFeature.Create(OutputStore));
  Handler.AddFeature(TWebUILabelTextsFeature.Create(OutputStore));
  Handler.AddFeature(TWebUIGroupRowsFeature.Create(OutputStore));
  Handler.AddFeature(TWebUIUnusualRowsFeature.Create(OutputStore));
  Handler.AddFeature(TWebUITableTotalsFeature.Create(OutputStore));
  Handler.AddFeature(TWebUISimilarPhotosFeature.Create(OutputStore));
  Handler.AddFeature(TWebUISearchTextsFeature.Create(Catalogue, OutputStore));
  Handler.AddFeature(TWebUIFindPhotosFeature.Create(Catalogue, OutputStore));
  Handler.AddFeature(TWebUIAnimatedGIFFeature.Create(OutputStore));
  Handler.AddFeature(TWebUIFfmpegFeature.Create(OutputStore, Ffmpeg,
    OutputsFeature));
  Handler.AddFeature(TWebUIDependencies.Create(Ffmpeg));
  Handler.AddFeature(TWebUIVideoUpscaleFeature.Create(Catalogue, OutputStore,
    UploadStore, VideoProber));
  Handler.AddFeature(TWebUIVideoCutoutFeature.Create(Catalogue, OutputStore,
    UploadStore, VideoProber));
  Handler.AddFeature(TWebUIVideoHideFacesFeature.Create(Catalogue, OutputStore,
    UploadStore, VideoProber));
  Handler.AddFeature(TWebUISubtitleVideoFeature.Create(OutputStore,
    UploadStore, Ffmpeg));
  CoderFeature := TWebUICoderFeature.Create(Catalogue, Opt.CoderFolder);
  Handler.AddFeature(CoderFeature);
  Server := CreateWebUIHTTPServer(Handler, Opt.Host, Opt.Port);
  // Printed by the accept loop: only once the port is bound.
  Handler.ListeningText := WebUIListeningText(Opt.Host, Opt.Port);
  try
    WriteLn(csWebUIProgramName, ' ', csWebUIVersion);
    if not IsLoopbackHost(Opt.Host) then
      WriteLn(Format('Warning: --host %s is not a loopback address: other' +
        ' computers can reach this program, and it has no login.', [Opt.Host]));
    WriteLn('Checkpoint folder: ', ExcludeTrailingPathDelimiter(HubGetCacheDir));
    WriteLn('Data folder:       ', Opt.DataDir);
    WriteLn('Settings file:     ', Handler.EngineSettings.FileName);
    if SettingsFileNote <> '' then WriteLn(SettingsFileNote);
    if StaleTempCount + OrphanCount > 0 then
      WriteLn('Outputs:           removed ', StaleTempCount + OrphanCount,
        ' unfinished file(s) of an earlier run');
    if OldUploadCount > 0 then
      WriteLn('Uploads:           removed ', OldUploadCount,
        ' file(s) of an earlier run');
    if DatasetStore.IsFolderLinked then
      WriteLn('Datasets:          ', DatasetStore.DatasetsDir, ' is a link to' +
        ' another folder: no dataset is kept, and the dataset requests are' +
        ' refused. Replace the link with a folder, then restart.');
    if OldDatasetCount > 0 then
      WriteLn('Datasets:          removed ', OldDatasetCount,
        ' unfinished or broken dataset(s) of an earlier run');
    if UnreadableDatasetCount > 0 then
      WriteLn('Datasets:          ', UnreadableDatasetCount, ' folder(s) of ',
        DatasetStore.DatasetsDir, ' have an unreadable dataset.json and are' +
        ' not listed');
    WriteLn('Browser files:     ', Opt.ClientDir);
    WriteLn('Model list:        ', Opt.CataloguePath, ' (', Catalogue.Count(),
      ' models)');
    Write(AddedModelsNote);
    Write(ClassifiersNote);
    if RemovedClassifierCount > 0 then
      WriteLn('Classifiers:       removed ', RemovedClassifierCount,
        ' unfinished training(s) without a saved network');
    WriteLn(Ffmpeg.StartLine());
    if Opt.CoderFolder <> '' then
      WriteLn('Coding agent:      ', Opt.CoderFolder, ' (it asks in the browser' +
        ' before each command and file)');
    if Opt.TestHubEndpoint <> '' then
      WriteLn('Test downloads:    ', Opt.TestHubEndpoint,
        ' (not huggingface.co)');
    if Opt.DebugEndpoints then
      WriteLn('Debug endpoints:   POST /api/debug/job is enabled');
    Flush(Output);
    SignalStopHandler := Handler;
    InstallStopSignals();
    try
      Server.Active := true; // blocks: the accept loop, until a stop signal
    except
      on E: Exception do
      begin
        if Handler.HasAnnouncedListening then
          WriteLn(StdErr, Format('Error: this program can no longer accept' +
            ' connections (%s). Start it again.', [E.Message]))
        else WriteLn(StdErr, Format('Error: this program cannot use port %d on %s,' +
          ' because another program uses it already (or the address is not' +
          ' one of this computer''s). Close the other program, or start this' +
          ' one with another port, for example --port %d. (%s)',
          [Opt.Port, Opt.Host, Opt.Port + 1, E.Message]));
        ExitCode := 1;
      end;
    end;
    if ExitCode = 0 then WriteLn('Stopping: cancelling the running jobs.');
  finally
    // Jobs are cancelled first so connection threads that wait on a job end,
    // then the server waits for them, then the job threads stop (a running
    // job and its OnEnded hook may use a feature), then the features go.
    Handler.RequestStop();
    // Now, not in its destructor: a second Ctrl+C would leave a command running.
    if CoderFeature.Session <> nil then CoderFeature.Session.Stop();
    JobSystem.Jobs.CancelAll();
    Server.Free;
    SignalStopHandler := nil;
    JobSystem.StopWorkers();
    Handler.Free;
    JobSystem.Free;
    // Download jobs point at catalogue entries until the job system is gone;
    // generation jobs at the output store and the style store too.
    Catalogue.Free;
    OutputStore.Free;
    UploadStore.Free;
    DatasetStore.Free;
    StyleStore.Free;
    SynthSessionStore.Free;
    SubtitleVideoProber.Free;
    VideoProber.Free;
    Ffmpeg.Free;
  end;
end.
