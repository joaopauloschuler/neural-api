# Web UI server architecture

How `WebUIServer` is built: the words the code uses, the folders, the threads
and the compute lane, how the model list changes while the server runs, and
how to extend the server with a job, a loaded checkpoint or a route. The
browser code is in [`CLIENT.md`](CLIENT.md). Paths such as `server/` and
`client/` are relative to the `webui/` folder.

## Contents

- [Words and folders](#words-and-folders)
- [Threading model](#threading-model)
- [Replacing a file](#replacing-a-file)
- [The model list while the server runs](#the-model-list-while-the-server-runs)
- [Extending the server](#extending-the-server)

## Words and folders

A **model** is what the page offers for a task, such as "Qwen2.5 0.5B
Instruct"; the files it is made of are its **checkpoint**. The code and this
document say checkpoint (ids, classes, units); the visible text says model.
In JSON, requests name a `model` (`"model": "<id>"`) and replies describe a
`checkpoint` (`"checkpoint": {...}`, `"checkpoints": [...]`).

`WebUIServer` (Pascal, in `server/`) serves the browser files of `client/` and
a JSON API; it listens on 127.0.0.1 by default, so only this computer can
reach it.

| Folder | Holds |
| --- | --- |
| `server/` | `WebUIServer.lpr`, `.lpi` and its units (`uwebui*.pas`) |
| `client/` | `index.html`, `css/`, `js/`, vendored Bootstrap, marked, DOMPurify, highlight.js and KaTeX; see [`../DESIGN.md`](../DESIGN.md) and [`CLIENT.md`](CLIENT.md) |
| `catalogue/` | The model list the server offers: `<task>/<group>.json` (see [`CATALOGUE.md`](CATALOGUE.md)) |

## Threading model

1. fcl-web runs every HTTP connection on its own thread (`Threaded := true`).
2. HTTP threads handle requests, including network checks and dataset previews. They also submit jobs, request cancellation and read JSON snapshots.
3. An MP3 of a stored WAV is made on the HTTP thread of its request (`server/uwebuiffmpeg.pas`), one at a time, outside the lanes.
4. One compute worker thread runs compute jobs (load, unload, chat, speech, music, image, upscale, transcript, cutout, colorize, blur, detect, erase, translation, describe, training, classify, classify_explanation, dataset_transform, classifier_check, sort_texts, text_table, column_prediction, forecast, find_duplicates, match_tables, stack_tables, text_labels, group_rows, unusual_rows, table_totals, similar_photos, text_search, photo_search, animated_gif, moving_photo, sound_check, sound_loudness, sound_mix, sound_noise, sound_cut, sound_effect) strictly one at a time. A training job unloads the slot first and runs the library's `TNeuralImageLoadingFit` on that thread: its `OnAfterStep` and callbacks run there between batches, and its worker threads are its own (`TNeuralThreadList`), not the lanes'.
5. That compute thread alone touches `TWebUICheckpointSlot`: at most one checkpoint in memory; `EnsureLoaded` unloads the previous one first, also when the same checkpoint was built with other engine settings (`IsLoadedWith` and `IsBuiltWithOther` read that on any thread). `EnsureLoaded`, `Unload` and `Current` raise `EWebUIWrongThread` on any other thread; only the slot's destructor (run after the workers are joined) skips the check.
6. One download worker thread runs download jobs, beside the compute job.
7. The dataset picture upload route (`server/uwebuidatasets.pas`) decodes and writes each picture on the HTTP thread that received it. `TWebUIDatasetStore`'s lock covers its list, its counts and a new dataset's folder and record; picture writes, a finish's file moves, `ChangePicture`'s record writes and rename, and the file removal of delete and of the idle cleanup run outside it (the dataset is taken out of the list, or marked as writing, finishing or changing, first).

## A layer that fails

`TNNet.Compute` raises a layer's exception on the calling thread with its own
class, in a parallel pass too: the first worker that fails stops the others,
`TNNetExecutionPlanner.ComputeParallel` waits for all of them, and the next pass
of the same network starts clean. The outputs of the failed pass are unfinished,
so a job never publishes them. State that lives longer than one pass is the
caller's to reset: `TChatEngine` clears its key/value caches, and
`TWebUIMusicJob` unloads its model.

## Replacing a file

A file is written under a temporary name, then renamed. `server/uwebuisettings.pas`
has two routines for the rename:

- `ReplaceFileDurably`, for records the user is told are saved: it flushes the
  temporary file, renames it, then flushes the folder. `WriteFileReplacing`
  writes a text this way.
- `ReplaceFileWith`, for pictures, uploads and caches: it only renames.

A folder that is renamed as a whole needs `FlushFileToDisk` for its record
before the rename and `FlushFolderToDisk` for the parent folder after it.

## The model list while the server runs

Requests, download jobs and compute jobs read the list while an add, rename
or remove changes it. `TWebUICheckpointCatalogue` keeps the entries as an
array that never changes once published (`Entries()` returns it under a short
list lock), with the id index, the snapshot-folder index, `catalogue_version`
and the `GET /api/catalogue` body. A change holds the scan lock (one change or
rescan at a time), builds the new array, both indexes and the body, then swaps
them under the state lock and the list lock (`PublishUserEntries`). An entry
taken out of the list (removed) is freed only with the catalogue, so a job or
request that holds it never sees freed memory. A rename changes the listed
entry in place, so no object is retired and jobs see the new name: only
`Name`, `GroupName` and `CatalogueObjectText` change. Each name is one pointer
store, and the old name strings stay referenced (`FRetiredNames`, two short
strings per rename), so a thread that read the old name holds a live string;
`CatalogueObjectText` is read only under the scan lock the rename holds.
`GET /api/catalogue` reads `catalogue_version` (its ETag) and the body in one
list-lock section.
Each entry keeps its `/api/catalogue` object as text (`CatalogueObjectText`),
so the body is one join. The selftest measures one add and one remove at 3000
entries: 52 to 72 ms and 42 to 87 ms on its 1-CPU machine (new arrays and
indexes, the 1 MB body, the file written); readers wait only for the pointer
swap.

## Extending the server

**A job that makes a file** (the usual case): subclass `TWebUIGenerateJob`
(`server/uwebuioutputs.pas`, see "Generation jobs" below). It loads the
checkpoint through `BeginCheckpointLoad`, so the slot, the reservation and the
phases come with it; the subclass supplies only the loader and the step loop:

```pascal
type
  TMusicJob = class(TWebUIGenerateJob)
  protected
    function LoadCheckpoint(const Local: TWebUICheckpointLocal):
      TWebUILoadedCheckpoint; override;    // builds the session from Local.SourceDirs
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
  end;

procedure TMusicJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
begin
  for StepIndex := 1 to StepCount do
    ReportStep(StepIndex / StepCount, StepIndex, StepCount, '');  // raises on Stop
  ... write the WAV to FileName ...
  Info.Add('seed', Seed);
end;

JobId := Handler.JobSystem.Submit(TMusicJob.Create('music', 'Music · ' + Prompt,
  Catalogue, Handler.JobSystem.CheckpointSlot, Store, Entry, Settings, '.wav',
  Handler.Options.TestStepDelayMs));
```

**A job that makes a file with no model** (Synth): subclass `TWebUIOutputJob`,
the base of `TWebUIGenerateJob`, and supply `WriteOutput(FileName, Info)`;
its route subclasses `TWebUIOutputFeature` and supplies `AcceptRequest`
(true with the job, else the refusal and optional `Details`, extra fields of
the error object such as `problems`).

**Any other job**: subclass `TWebUIJob` (`server/uwebuijobs.pas`), override
`Execute`, report with `ReportProgress` and stop at `CheckCancelled`.

An exception ends the job as `failed` with its message. `MarkFinished`
decides the final state under the job's lock: after a cancel request any
ending (normal return, `EWebUIJobCancelled`, another exception) counts as
`cancelled`, and a job cancelled between being taken from the queue and
`Execute` never runs `Execute`.

**Cancel target**: a job that blocks in a call (a download, a long
generation) sets a quick `procedure of object` that aborts it:

```pascal
FFetcher := THubFetcher.Create(...);
SetCancelTarget(@FFetcher.Cancel);   // called at once if a cancel came already
try
  FFetcher.FetchFiles(RepoId, FileNames);
finally
  ClearCancelTarget();                // before FFetcher is freed
  FFetcher.Free;
end;
```

`RequestCancel` calls the target under the job's lock, on the first cancel
request only, so the target cannot run after `ClearCancelTarget` returns.

**Waiting**: `WaitUntilFinished(TimeoutMs: longint): boolean` waits up to
`TimeoutMs` (negative raises `EArgumentException`; capped at 1 hour); the
finished event is manual-reset, so any number of threads may wait and every
later wait returns at once. `WaitUntilFinishedForever()` loops it and returns
only after the job finished: an HTTP thread that serves its job's reply (chat)
MUST use it (or the same loop), never return while its job still runs.

**Reusing a job per id**: `TWebUIHeldJobs` (`uwebuijobs`) keeps `SubmitHeld`
jobs per key under the caller's lock: `ReleaseFinished` drops the finished
ones (an event sees each first), `Active(Key, SkipCancelRequested)` returns the
running or queued one to hand out again. The downloads (key: entry id; the
event records the failure sentence) and the chat loads use it.

**Holding a job**: `Handler.JobSystem.SubmitHeld(Job)` submits it and returns
it with one extra reference for the caller; `Release` it when done. `Submit`
returns only the id (the lane may finish and prune the job at once).
`OnEnded` (set before submitting) is called once the job's final state is
set, on the thread that ended it (its lane, or the one that cancelled it
while queued), outside the job's lock; it is read and written under that
lock, and an exception it raises is logged, not passed on. The studio's
variation batches chain their next task from it. A holder sets it to nil
before it lets the job go (`TWebUIHeldJobs.ClearOnEnded`); since a hook
already read can still run, shutdown stops the lane workers
(`JobSystem.StopWorkers`, after `Jobs.CancelAll` and the HTTP server) before
the handler and its features are freed.
`FindById` also adds a reference. After `Jobs.CancelAll` (the program
stopping) both raise `EWebUIJobsStopping` and free the job; `HandleRequest`
answers that exception with 503 and its sentence.

**Job titles**: `WebUIJobTitle(Prefix, Text)` (`uwebuijobs`) gives
`<Prefix> · <start of Text>`: control characters become spaces, the text is
cut at a whole UTF-8 character after `csWebUIJobTitleBytes` (48) bytes, with
`...` when cut.

**The slot from any thread**: `CheckpointSlot.ReadState(StateName, Id)` gives
the state name of `SnapshotJSON` and the checkpoint id (`''` when empty).

**A loaded checkpoint**: subclass `TWebUILoadedCheckpoint`, free the session
in `Unload` (safe to call twice; the slot calls `Unload`, then `Free`), and
pass a factory method
`function(Job: TWebUIJob; const CheckpointId: string): TWebUILoadedCheckpoint of object`
to `CheckpointSlot.EnsureLoaded(Self, Id, @Factory)` from a compute job. The
factory receives the running job, so it can `CheckCancelled`,
`ReportProgress` and `AddPhase` while it loads.

**Phases**: `AddPhase('Reading weights')` appends one line to the job's
`phases` list. `EnsureLoaded` itself appends `Unloaded <name>` before it calls
the factory, so the log always shows the unload before the new load.
`LastUnloadedName` still names what the last `EnsureLoaded` unloaded.

**Routes**: subclass `TWebUIFeature` (`server/uwebuihttp.pas`) and register in
`RegisterRoutes`; `WebUIServer.lpr` adds it with `Handler.AddFeature(...)`
before the server starts. A route is method + path; a path ending in `/` is a
prefix and the handler receives the rest. The longest match wins.

```pascal
procedure TWebUICheckpointFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', '/api/catalogue', @HandleCatalogue);
  Handler.AddRoute('POST', '/api/checkpoints/', @HandleAction);  // <id>/download
end;
```

**Catalogue to folders**: the lpr owns one
`TWebUICheckpointCatalogue` (`server/uwebuicheckpoints.pas`) and passes it to
the features. A compute job MUST load a catalogue checkpoint through
`BeginCheckpointLoad`, never through `ResolveLocal` and `EnsureLoaded` on
their own: under `Catalogue.FilesLock` it reserves the id (a DELETE of it
answers 409 until the load ends), then resolves the folders, then calls
`Slot.EnsureLoaded` with the loader. The slot id is the catalogue id. The
last two arguments are the engine settings values the job read when it
started and the settings the loader uses (`csWebUIChatEngineSettings`,
`csWebUIOpenCLEngineSettings` or `[]`): the slot reloads the checkpoint
when one of those differs from what it was built with.

The list changes while the server runs (models the user adds): read it with
`Catalogue.Entries()`, an array that never changes, or `FindById`; keep no
position across calls. An entry object never changes and is never freed while
the catalogue lives, so a job may keep it; a renamed model is a new object
with the same id, so look an id up again when the name must be current.

```pascal
function TChatFeature.BuildChat(Job: TWebUIJob;
  const Local: TWebUICheckpointLocal): TWebUILoadedCheckpoint;
begin
  // Local.Entry: the catalogue entry (Family, Defaults, VoiceIds, Sizes);
  // Local.SourceDirs[i]: the snapshot folder of Local.Entry.Sources[i].
  Result := TChatCheckpoint.Create(Local.Entry.Id, Local.Entry.Name, Local.SourceDirs[0]);
end;

procedure TChatJob.Execute();
var
  Chat: TChatCheckpoint;
begin
  // Raises "<Name> is not downloaded yet. Press Download, ..." when it is not.
  Chat := TChatCheckpoint(BeginCheckpointLoad(Self, Catalogue,
    Handler.JobSystem.CheckpointSlot, CheckpointId, @Feature.BuildChat,
    WebUIDefaultEngineSettings(), []));
  ...
end;
```

Helpers for handlers: `SendJSON`, `SendError`, `ParseJSONObjectBody`
(`neuralchathttp`; ChatServer parses its bodies with the same function),
`ParseRequestObject`, `SendJSONWithTime`, `SendMethodNotAllowed`,
`ServeStaticFile`.

**Chat (`server/uwebuichat.pas`)**: `TWebUIChatFeature` registers the
`/v1/` routes, `/api/chat/load` and `/api/chat/stop`. The `/v1/` handler checks
the request and the model on the HTTP thread, hands the parsed request object
to a `TWebUIChatJob` (which owns it), submits it with `SubmitHeld` and waits with
`WaitUntilFinishedForever`: the compute lane is the one lock, and the engine
runs on the compute thread that owns it. By default the job loads the entry
through `BeginCheckpointLoad`. A `TWebUIChatCheckpoint` owns its `TChatEngine`.

With `require_loaded: true`, `FindChatEntry` calls `LoadedChatEntry` on
the HTTP thread before submission. It resolves the Chat entry on disk
and checks `Slot.IsLoadedWith` against the current engine settings.
`TWebUIChatJob.Execute` repeats that check, compares the entry with
`FEntry` and verifies the engine in `FSlot.Current` on the compute thread.
Either thread can return 409 `chat_model_not_loaded`. This path bypasses
`EnsureEngine`, so a queued request cannot reload or replace a model.

Once it has the engine, the job makes a `TWebUIChatHTTPHandler` (a
`TChatHTTPHandler` whose `/v1/models` lists the chat entries on disk) for this
one request and calls its `HandleChatCompletions` or `HandleCompletions` (the
endpoint the outer router resolved), which writes the reply into the HTTP
thread's response. `TChatHTTPHandler` keeps the state of
one SSE stream in its fields, so one handler per request costs nothing and
shares no state. The HTTP thread must not return before the job finished.
When the job ends without having written anything (cancelled while queued,
failed while loading), the HTTP thread writes the JSON error.

Pictures and sounds of a chat message are uploads
([`API.md`](API.md#pictures-and-sounds-in-a-chat-message)). `ReadUploadParts`
replaces each `image_upload` / `audio_upload` part of the request object by an
`image_url` / `input_audio` part without data, so `ParseRequestMessages`
(`neuralchathttp`) places the engine's markers as it does for ChatServer; the
attachments come from the upload files instead of the request. The HTTP
thread checks the kinds against the model's files
(`ChatAttachmentKindsOnDisk`, which calls the engine's own
`ReadChatAttachmentConfig`), looks each upload up without changing anything
(`TWebUIUploadStore.Find`: kind, sound length), then borrows them all at once
(`Borrow`, which moves a waiting upload to the held list), passes their file
names to the job, and gives them back once the job has ended or never started
(`GiveBack`); the held uploads stay for the conversation's later turns until
`DELETE /api/uploads/<id>`, the held caps or a restart. The job reads them with
`LoadChatAttachmentFile` (a picture with transparent pixels: read as RGBA,
split by `SplitColorAndAlpha` of `neuralimageresize` and laid over white) and
calls `HandleChatWithAttachments`; a 400 the handler wrote but did not send
(context too long, attachments refused while building the prompt) gets a web
UI sentence (`TWebUIChatJob.ReplaceEngineRefusal`). The engine takes all
volumes of a request at once, so the job holds every decoded picture for the
whole reply. Stop cannot act while the towers load the first time, nor during
one picture's or sound's encode.

Cancel reaches the engine through two events: `TChatEngine.OnPrefillStep`,
called before each prefill forward (a window of prompt ids, or one id; the job
shows the detail `Reading the message`), and `TChatEngine.OnDecodeStep`, called
once per sampled token before its text reaches `OnToken` (the job counts tokens
there, the `N tokens` detail). Both raise `EWebUIJobCancelled` when a cancel
was requested; `GenerateFromIds` resets its live state on that exception as on
any other, so the next request prefills from a clean cache. Jobs and loaded checkpoints keep
copies of what they need (catalogue, slot, `TChatOptions`), never the feature,
so the feature may be freed before the job system.

**Generation jobs (`server/uwebuioutputs.pas`)**: `TWebUIOutputJob` makes
one output file: its `Execute` sets `result.stage` to `generating`, allocates
the output id, calls `WriteOutput` with the temporary file name, publishes the
file with its sidecar (no `checkpoint` when `OutputCheckpointId` is empty) and
puts it in `result.output`; it owns the settings, the info, the companions,
`ReportStep` and the failure rules. A job that
makes one output file with a model subclasses `TWebUIGenerateJob` (a
`TWebUIOutputJob`) and supplies the loader
and the generate step; the base class does the rest in `Execute`: it calls
`BeginCheckpointLoad` (phases `Loading <name>`, the loader's phases,
`Loaded <name>`) with the engine settings in force when the job started and
the settings its `EngineSettingKinds` names (default none, model inference
uses `use_graphics_card`, read in `LoadCheckpoint` through
`OpenCLChoice` and reported by `ReportCompute`: the phase `Running on <...>`
and `NoteOpenCLOutcome`), sets `result.stage`, allocates the output id, passes the
temporary file name to `Generate`, publishes the file with its sidecar and
puts it in `result.output`. A failure inside `Generate` becomes
`GenerateFailureText(Reason)`; a cancel at any point leaves neither a
published file nor a `.tmp` file. A session descends from
`TWebUIOpenCLSession` (`uwebuioutputs`): its constructor takes the
`OpenCLChoice` and selects the device (or says why the CPU is used in
`ComputeDescription`). Enlarge, Cut Out, Colorize, Blur Background, Find Objects, Describe Pictures, Transcribe and Classify build their
nets themselves and arm each with `EnableOpenCLOn(Net)` after
`SetTrainable(false)`; a net the OpenCL program did not take turns the session
into a CPU session ("CPU (the OpenCL program did not build)"), and
`ReportSessionCompute` reports once the outcome is known (Cut Out with RVM: after its
first `Build`). The Image pipelines take only the device from it and pass it
to their library pipeline's `EnableOpenCL`. Speak and Music pass the choice to
their library session's `Gpu` options instead.

```pascal
type
  TWebUIMusicJob = class(TWebUIGenerateJob)
  protected
    function LoadCheckpoint(const Local: TWebUICheckpointLocal):
      TWebUILoadedCheckpoint; override;   // AddPhase per part; raise a plain sentence
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;       // write FileName; fill Info
    function GenerateFailureText(const Reason: string): string; override;
  end;

procedure TWebUIMusicJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
begin
  // Settings: the request's checked settings; Entry: the catalogue entry.
  for each decoder step: ReportStep(Fraction, StepIndex, StepCount, Detail);
  ... write the WAV to FileName ...
  Info.Add('duration_seconds', Seconds);
end;

```

The POST route of such a job subclasses `TWebUIGenerateFeature` (a
`TWebUIOutputFeature`, which parses the body, answers a refusal and submits
the job) (`uwebuioutputs`): its constructor names the endpoint, `CheckRequest` checks
the body on the HTTP thread (true with the entry and the settings, else the
status, `error.code` and sentence), `CreateJob` builds the job (which owns the
settings); the base class parses the body, sends the refusal or submits the
job and answers `{"now_ms", "job"}`. `FindGenerateEntry(Catalogue,
RequestObject, Task, ModelWord, ...)` is the shared `model` check
(`invalid_model`, `unknown_model`, `wrong_model`, `model_not_downloaded`;
an absent or `null` `model` is the recommended entry). The checks set their
refusal with `WebUIRefuse(Status, Code, Text, ...)` and read an optional
field with `FindRequestValue` (`null` = absent); `IsWebUINumberIn`
(`uwebuicheckpoints`) checks a number range. Speech, Music and Image share
`CheckRequestPrompt(RequestObject, Field, EmptyText, TooLongFormat, MaxChars,
...)` (`<field>_empty`, `<field>_too_long`; `DescriptionEmptyText` and
`DescriptionTooLongFormat` give the wording of a description),
`CheckAdvancedNumber` (an optional Advanced number: `<name>_out_of_range`)
and `CheckRequestSeed` (`seed_invalid`); `PickWebUISeed` picks the seed of a
request without one. A loaded checkpoint that owns
one session object is a `specialize TWebUISessionCheckpoint<TSession>`
(`TWebUISpeechCheckpoint`, `TWebUIMusicCheckpoint`, `TWebUIImageCheckpoint`): `Unload` frees the
session. The family constants and `IsWebUISpeechEntry` / `IsWebUIMusicEntry`
are in `uwebuicheckpoints`, next to the limits. A job whose `Generate` spends
time before its first step (a rebuild) calls `RestartGeneratingClock` there,
so the ETA counts steps only.

`ReportStep` reports the progress, waits `--test-step-delay`, then raises
`EWebUIJobCancelled` when Stop was pressed: call it from the library's
per-step event. `Generate` may raise `EWebUIOutputError` with a sentence for
the user; it is shown as is. `CheckpointLoadExceptionText(Name, E, SmallerText)`
(`uwebuicheckpoints`) is the shared sentence for a loader that raises `E`:
`EOutOfMemory` and `EAccessViolation` (an allocation nobody checked) advise
less memory, anything else gives `CheckpointLoadFailureText`, the damaged-files
advice.

**Synth (`server/uwebuisynth.pas`)**: `TWebUISynthFeature` (a
`TWebUIOutputFeature`) serves `POST /api/synth`, `GET /api/synth/catalogue`
and `GET /api/synth/templates/<name>`. `AcceptRequest` reads the score on the
HTTP thread (`SynthReadScore`; `ESynthScoreProblems.Places` gives each
problem's place) and refuses it with `Details` `{"problems": [...]}`
(`SynthProblemsJSON` of `neural/neuralsynthcatalogue.pas`, shared with the
program `examples/Synth`). `TWebUISynthJob` (a `TWebUIOutputJob`: no model,
no slot; output kind `synth` for a score, `synth_sound` for a sound) renders
on the compute lane with `NeuralDefaultThreadCount` threads;
the renderer's `OnProgress` reports the step and returns `not
CancelRequested`, so Stop ends the render. The templates are the files of
`examples/Synth/templates` (`SynthFindTemplateDir`), the same the program and
the tests read.

**Sound check (`server/uwebuisoundcheck.pas`)**: `TWebUISoundCheckFeature` serves
`POST /api/sound-check`, `TWebUISoundLoudnessFeature` `POST /api/sound-loudness`,
`TWebUISoundMixFeature` `POST /api/sound-mix`, `TWebUISoundNoiseFeature`
`POST /api/sound-noise`, `TWebUISoundCutFeature` `POST /api/sound-cut` and
`TWebUISoundEffectFeature` `POST /api/sound-effect`;
`AcceptRequest` of their parent `TWebUISoundFileFeature` (a `TWebUIOutputFeature`)
takes the upload with `CheckUploadSourceRequest`. Their jobs share
`TWebUISoundFileJob` (a `TWebUIOutputJob`, no model), which reads the WAV with
`SynthReadWav`, whose `Int16Scale` undoes `level_db`. `TWebUISoundCheckJob` measures it with `SynthCheckRecording` and writes `SynthCheckPicture`.
`SynthCheckRecording` counts flat tops, calls `SynthMeasureRecordingLevels`, then
measures bands. `SynthMeasureRecordingLevels` finds the true peak at the sound's own
rate, resamples each channel in place to 48 kHz and measures loudness
(`SynthRecordingLoudness`). `SynthCheckRecording` gives figures only: the verdict of
`SynthCheckAudio` is about music under narration. `TWebUISoundLoudnessJob` calls only
`SynthMeasureRecordingLevels`, frees the samples and writes the output from the
uploaded 16-bit file a block at a time (`WriteScaledSound`), so it never holds two copies.
`TWebUISoundCutJob` calls only `WriteScaledSound`, with factor 1: the page has cut the sound.
`TWebUISoundMixFeature` checks both sounds before it takes either upload.
`TWebUISoundMixJob` measures the voice and the music with
`SynthMeasureRecordingLevels`, which leaves both at 48 kHz, and `AddMusic` adds the
music into the voice's samples in place: a repeat is computed from the position, never
built as a longer sound. `WriteUnderPeakLimit` then turns the mix down if `SynthTruePeak` says so, and writes it.
`TWebUISoundNoiseJob` gives `TNNetSteadyNoiseReducer` (`neural/neuralaudio.pas`) the upload in
blocks of about 10 s, so a long sound takes little memory. `Listen` finds the quietest moments and
their mean power per frequency; `Reduce` lowers each frequency of each STFT frame by how little it
stands out from that noise. Each block is read with context on both sides, so no block edge is heard.
`TWebUISoundEffectJob` calls `WebUIAddSoundEffect`, which runs `SynthAddReverb`, `SynthAddEchoes` or
`SynthToneFilter` (`neural/neuralsyntheffects.pas`, `neural/neuralsynthdsp.pas`) on windows of the sound in place, each
with silence in front and room for its tail behind. The tails are added over the next window, so the result equals one
call on the whole sound, with an FFT of at most 2^21 samples. `WriteUnderPeakLimit` writes it.

**Subtitles into a video (`server/uwebuisubtitlevideo.pas`)**: `TWebUISubtitleVideoFeature`
serves `POST /api/subtitle-video`; `AcceptRequest` reads the transcripts or the translation, puts their lines on the
video's time (`LinesForVideo`; the lines of a translated subtitle file are on it already) and takes a `wukSubtitleVideo` upload, which a second
`TWebUIVideoProber` with `AIsCopyOnly` probed. It counts against the bound on video jobs with
`ReserveVideoStart` of `uwebuivideo`. `TWebUISubtitleVideoJob` (a `TWebUIOutputJob`, no model) runs
ffmpeg once.

**Synth studio (`server/uwebuisynthstudio.pas`)**: the sessions and versions
of the studio screen, ported from `session.py` and the session part of
`app.py` of schu-video-generator. `TWebUISynthSessionStore` saves one working
draft and up to 50 undo or redo steps in
`<data>/synth-sessions/<id>/session.json`. Every edit gets a version number.
The store records `last_version` so history removal cannot reuse a number.
Draft entries carry `draft: true` and `text`. `SessionJSON` omits their texts.
`KeepVersion` saves the score to `versions/v0001.json`, ... before a note,
proposal, saved hand-off or variation batch refers to it. `VersionText`
reads either representation, including scores from older sessions.

`Load` can start a session from a template, score text or a built-in blank
score. `KeepFacts` caches `has_music` with the outline for each
score text. `IsBlankScore` also checks that version 1 has origin `blank`.
This keeps an import of the same text in edit mode. `ScoreJSON` and `Ask`
use the same test for the requested version.

The Library treats each session as a project. `SaveSession` records the
update time. A project can also carry `favorite`, `collections`, `last_take`
and `takes` in the same file. Each take stores a version number, a render
key, a title and the listening WAV's sample and channel counts.
`TWebUISynthStudioFeature.SaveTake` takes the render lock followed by the
session lock, copies the full listening WAV to `masters/<render key>.wav`
through a temporary file if needed, calls `KeepVersion`, and commits the
take and the version's `kept` flag together. The Library uses this master
even after the preview cache evicts the render or a new build changes the
render key. Listing existing projects requires no migration.

The project and each take can carry a `trashed` boolean in `session.json`.
The store treats a missing flag as false. Restoring a project preserves
individual take flags. `TSynthStudioStorage.AddProject` groups masters by
render key within a project and counts each file once for both `GET storage`
and `POST library/purge`. `ChangeTrash` takes the export, render and session
locks in that order. The server checks the removal plan again under those
locks. A take purge writes all new session records to temporary files
before removing any masters. It replaces a project's session record only
after removing its selected masters. A project purge keeps the record
until the other files have gone. Both operations keep a failed removal
visible in Trash for retry.

The store also keeps these project files.

- `TWebUISynthStudioCheckJob` writes `checks/<render key>.json` and
  `checks/<render key>.spectrogram`.
- The store writes listening notes to `notes.json.part` and renames it to
  `notes.json` under the store's lock. `neural/neuralsynthnotes.pas` places
  each note in the current version.
- **Ask an AI agent** calls `TWebUISynthSessionStore.Ask` with
  `dry_run: true` to preview a prompt without writing project files.
  `ReadProject` checks the supplied revision under the session lock before
  and after `Ask` computes the parent diff outside the lock. `Ask` skips the
  saved check for blank scores. For other scores, `SynthAgentCheckSummaryJSON`
  selects musical diagnostics by default or includes the full report for
  `for_narration: true`. `Ask` computes `prompt_key` from the prompt text.
  A new audio check can change the key without changing the revision.
  **Review proposal** and **Advanced · Synth propose** send the key back.
  After verifying the revision and key, `Ask` reuses an identical saved
  request or keeps the base score and its parent, writes `request.json`
  and advances the revision.
- `PasteReply` and `DecideProposal` check the supplied revision. `PasteReply`
  also checks the supplied request id against `request.json`. The store
  records proposals from the reply field and the `Synth propose` inbox
  in `proposals.json`. The [client](CLIENT.md#agent-prompts-and-replies)
  handles local Chat separately. Only **Review proposal** sends the
  pasted or local reply to `PasteReply`.
- `POST export` writes new downloads to `exports/<name>` using
  `neural/neuralsynthexports.pas`, or `neural/neuralsynthmidi.pas` for MIDI,
  which needs no render. Saved WAV downloads use the master directly.
- `POST variations` creates a batch in `variations/bNNNN/` with candidate
  scores `a.json` through `d.json` from `neural/neuralsynthvariations.pas`.
  The store writes `batch.json.part` and renames it to `batch.json` under
  its lock. `TWebUISynthVariationRun` queues each render or check in the
  compute lane through the previous job's `OnEnded`, outside the store's lock.

The server generates session ids (`YYYYMMDD-HHMMSS-xxxx`) without using the
compute lane's `RandSeed` and checks each id's shape before it builds a
path; version files are named from the number only. One lock serialises
every read-modify-write of `session.json` (the original's `RLock`);
`session.json` is replaced with `ReplaceFileDurably`. A refusal is
`ESynthStudioRefused` (status, code, sentence, problems). The studio stores
temporary renders as outputs of kind
`synth_render` in the output store: `TWebUISynthStudioRenderJob` is a
`TWebUISynthJob` of that kind (its `ScoreWritten` hook adds the listening
WAV companion and the render's numbers). The studio limits temporary
previews by bytes. `TWebUISynthStudioFeature` keeps,
under its own lock, the map render key -> output id (read once from the
outputs at the first render, then taken from each finished task), the
active task per key and the newest task per session (`TWebUIHeldJobs`); a
new render request drops the session's queued one with
`TWebUIJob.CancelIfQueued`, which checks the job is still queued under the
job's lock, so a job the lane has just taken is never stopped by it. The
feature also owns a `TSynthStemCache` (`neural/neuralsynthstems.pas`, its
own lock, 768 MB in memory, least recently used out): the render task gives
the renderer the kept stems through `OnKeptStem` and keeps the new ones from
`OnStemRendered` (both `TSynthScoreStems`), keyed by `SynthTrackKeys`; a
muted listening mix (`TWebUISynthStudioMixJob.MixKept`) runs on the HTTP
thread when every stem it needs is kept, outside the feature's lock: its key
goes into the feature's `FMixing` list under the lock first, so a second
request for the same mix waits for that file instead of writing it too; when
a stem is no longer kept the mix goes to the compute lane as a task that
renders the missing ones.
The clean-up (`cleanup.py`, `GET disk` and `POST cleanup`) is the store's
`DiskJSON` and `CleanUp`, called by the feature's `CleanUpSession` with the
export lock, the feature's lock and the store's lock taken in that order (the
order every other path takes them in; the output store's lock last), so no
export reads a render, no render is found, published or cut and no
`session.json`, batch or inbox file changes between the list and the
removal. `CleanUp` reads the render key of every version, ports
`kept_keys` (current, first, starred, the newest batch's candidates, the last
8 versions; the keys of the batch under way as `extra`) and the 1 GB cap,
groups the session's `synth_render` outputs by `settings.render_key`, and
lists the kinds this port adds (mixes and section cuts beside a kept render
but the current version's, checks no version or batch names, server exports
older than an hour, `inbox/*.read`). The list's fingerprint (`plan`, SHA-1 of
its sorted lines) must come back for the removal, which is computed again
under the same locks and refused (409) when it differs. A render output with
a `.tmp` file beside it or a mix being made on a request thread (`FMixing`)
is in use and left. `GET variations` without `batch` reads at most the
newest 50 `batch.json` under the store's lock only; the feature's lock is
taken after it just to read the batch under way, and a batch read
`running` that is not under way is read again before it is marked stopped.
`proposal/decide` saves `session.json`, then `notes.json`, then
`proposals.json`: until the last save the proposal reads pending, and every
change it makes repeats to the same result, so deciding again after a crash
finishes it.

**Speak (`server/uwebuispeech.pas`)**: `TWebUISpeechFeature` (a
`TWebUIGenerateFeature`) serves `POST /api/speech`; `CheckSpeechRequest` holds the checks. `TWebUISpeechJob`
loads a `TKokoroSession` (`neuralkokorosession`, the configuration KokoroTTS
uses: dictionaries in `<snapshot>/misaki`, voices in `<snapshot>/voices`),
selects the voice, sets the speed and calls `SpeakTextToWav` on the temporary
name. Progress and Stop use two events of `TNNetKokoro` (`neuralpretrained`):
`OnChunk`, which `SynthesizeText` calls before each text part (with the test
delay), and `OnStage`, which `Synthesize` calls after stage A, stage B and
the stage C decoder (`StageIndex` 1 to 3 of `KokoroSynthesisStageCount` = 4;
no test delay). An exception raised in either ends the call and leaves the
model usable (`TestKokoroTinyChunkAndStageEvents` in
`tests/TestNeuralPretrained.pas`), so Stop takes effect within one stage of
one part. The voices of an entry (`voices` in
`GET /api/checkpoints/<id>`, from `SpeechVoicesJSON`) carry display names by the
KokoroTTS README rules: the first letter of the id is the accent (`a`
American, `b` British), the second the gender (`f` female, `m` male), the
rest after `_` the name. After the WAV, `SpeechWords` turns the report of
`SpeakTextToWav` into words with the times of `KokoroTokenTimes`, and
`GroupSubtitleCues` and `SaveSubtitleFiles` (`uwebuitranscribe`) make the `srt`
and `vtt` companions; an exception there ends only the subtitles.
`TWebUISpeechFeature.JoinSeries` serves
`POST /api/speech/join` on the HTTP thread under its own lock. `TSpeechSeries`
opens the WAV of every part before it copies, so the cap can delete a part
meanwhile, and closes them before `Publish`, whose cap may delete parts too.
`JoinedCues` reads the `.vtt` of every part before `Publish` for the same reason.
`ReadWav16Header` and `WriteWav16Header` (`neuralaudio`) handle the headers.

**Music (`server/uwebuimusic.pas`)**: `TWebUIMusicFeature` serves
`POST /api/music`; `CheckMusicRequest` holds the checks and
`MusicRequestFromSettings` turns the settings into a `TMusicGenRequest`
(`MusicCheckpointRequest`, then the values sent). `TWebUIMusicJob` builds a
`TMusicGenSession` (`neuralmusicgensession`) from the entry's three snapshot
folders in `MusicGenSessionFiles` order (`MusicGenSessionOptionsFromDirs`),
then calls `GenerateToWav` on the temporary name. Progress and Stop use two
session events: `OnStep` (after each decode step: `ReportStep`, so the test
delay and the cancel check) and `OnBuild` (before the session reads the
weights of a part: a phase line, the `Preparing` detail and `ReportStep`;
it also marks the job so a failure gets the load sentence).
Stop never calls `TMusicGenSession.Cancel`: its flag is cleared only when a
`Generate*` call exits, so a cancel target that fired between two requests
would cancel the next one. `EWebUIJobCancelled` raised inside either event
ends `GenerateToWav`, whose `finally` frees its buffers; the session keeps
its built networks and the next request runs normally (covered by the
selftest: the same 5 s seed-7 request after a Stop builds nothing and gives
the clip made before the Stop, byte for byte; and by
`TestFailedBuildKeepsBuiltNetworks`: an exception from `OnBuild` leaves the
earlier networks serving the earlier counts).

**ffmpeg and MP3 (`server/uwebuiffmpeg.pas`)**: the program ffmpeg, called
by command line. `TWebUIFfmpeg` is made once by the lpr before the job
system (`--ffmpeg`, else `FindProgramOnPath`: the absolute folders of the
`PATH`, a file this user may run), runs `-version` and
`-encoders`, and keeps the path, the version, whether `libmp3lame` is there
and the two sentences of what is off; it never raises and never stops the
start. `TWebUIFfmpegRun` is one run: `TProcess` with `Parameters` (no shell),
the fixed flags `csGlobalFlags` before the caller's list, stdin closed,
stdout and stderr on one pipe read in one loop (last 8 KiB kept,
`KeptOutputBytes`), the run's own short environment, every descriptor above
2 closed in the child (`OnForkEvent`, Unix), a time limit, `Cancel` (any
thread; a `procedure of object`, so a job can `SetCancelTarget(@Run.Cancel)`)
and `StopCheck` (polled every 10 ms; the MP3 route passes the server's stop).
A stop sends SIGTERM and, 2 s later if the program still runs, SIGKILL (the
loop never blocks); on Windows `TerminateProcess`. Success is an exit by
itself with code 0, read from the raw wait status; a signal, an exit code or
a stop gives the failure sentence. `FfmpegInputArguments(Demuxer, File)` and
`FfmpegOutputArguments(Muxer, File)` give the safe input and output parts
(see [`SECURITY.md`](SECURITY.md#the-program-ffmpeg)); `FfmpegMp3Arguments`
joins them for the MP3. `TWebUIFfmpegFeature` adds `ffmpeg` to
`GET /api/system` and serves `POST /api/outputs/<kind>/<id>/mp3`.
`TWebUIOutputsFeature` owns the only `POST` route below `/api/outputs/`, because
`FindRoute` uses the first of two routes with the same method and prefix: its
`HandlePost` answers `keep` and `name` and passes every other request to `Mp3Handler`,
which `TWebUIFfmpegFeature.RegisterRoutes` sets. The MP3 is made on the
HTTP thread, under one lock (one encode at a time, so a second request finds
the file), into `TempFileName(kind, id, 'mp3')`, which must exist and not be
empty, then
`TWebUIOutputStore.PublishItemFile` renames it under the store's lock only
while the output's sidecar exists (a `DELETE` during the encode leaves
nothing). The MP3 is an `<id>.*` file, so delete, cap and start-up clean-up
need no change. An encode of a clip these features make takes well under a
second, so no job and no lane is used and nothing waits behind a model job.
`TWebUIFfmpeg` also checks `libx264`, `aac` and the `ffprobe` beside the
ffmpeg (`ProbePath`, `VideoUnavailableText`), and `libvpx-vp9` with
`libopus` for Cut Out's see-through WebM (`TransparentVideoUnavailableText`). A run can be piped
(`TWebUIFfmpegRun.Start` instead of `Execute`): stdin and stdout are the
caller's (`ReadStdout`, `WriteStdin`, `CloseStdin`; the stdin pipe is
non-blocking on Unix, so neither call ever blocks: 0 means "not now"),
stderr is read apart by `Service` (which also applies the time limit,
`RestartTimeLimit`, and the stop), `Wait` ends it. Freeing a run that still
runs kills it. `CreateWithFlags` runs another program of the installation
(ffprobe) with its own fixed flags.

**The videos of Image Enlarge, Cut Out and Find Objects and the frame loop (`server/uwebuivideo.pas`)**:
`TWebUIVideoProber` (a `TWebUIVideoProbe` of `uwebuiuploads`, so the upload
store calls it without knowing ffmpeg) runs ffprobe on a stored upload (a
piped run: stdout only; `StopCheck` makes it stoppable from a job) and fills
`TWebUIVideoInfo` (upright size, frame rate as N/D, frame count, seconds,
rotation, stream indexes, sound codec, sample aspect ratio), every number
range-checked, or raises the refusal; its limits are fields, so the selftest
lowers them. `TWebUIStopCheck` moved to `uwebuijobs`. The frame loop's
failures all go through `Fail`: after a Stop they raise `EWebUIJobCancelled`
(the job ends cancelled), else `EWebUIOutputError`. A route that is off
(Video uploads without ffmpeg) sets `OffText` in its `TWebUIBodyRule`, so it
is refused before the body is read; `TWebUIJobList.ActiveCount(Kind)`
bounds the video jobs. `TWebUIVideoFrameLoop` is the
shared part of V3 to V5: `Create(Ffmpeg, Video, Info, OutWidth, OutHeight,
MaxFrames, OutFile, StopCheck)`, optional `FirstFrame` and `PartFrameCount`
(the part of the video to read, from `VideoPartFrames`), optional `OutFrameRate` (V4 writes its
higher rate here before `Start`), `AddOutput(Encoding, FileName)` (a further
encoder before `Start`; output 0, the H.264 MP4, comes from `Create`),
`Start` (piped runs: the frame reader and one encoder per output, each taking
the sound from the upload; the arguments come from
`FfmpegVideoFromRawFramesArguments` of `uwebuiffmpeg` with a
`TWebUIVideoEncoding`: `wveH264Mp4` reads rgb24, `wveVp9AlphaWebm` rgba),
`ReadFrame(Volume): boolean` (one frame as a `TNNetVolume` of W × H × 3,
values 0..255, the layout `TWebUIUpscaler.Upscale` reads),
`WriteFrame(Volume, OutputPos = 0)` (rounded and clamped; the volume's depth
must be the encoding's, 3 or 4), `Finish` (closes every encoder's input, waits
for each and checks its file); freeing it before `Finish` ends every run.
The caller's loop decides how many frames it writes per frame read, so V4
(RIFE) keeps the previous frame and writes frame, middle frames, ...; V5
(RVM) keeps its recurrent state in its own job across `ReadFrame` calls and
resets it per job (one job is one video). Frames never touch the disk.
The video jobs share the base `TWebUIVideoSourceJob` (a
`TWebUIImageSourceJob` with extension `mp4` and the `poster` companion): its
`Generate` re-probes the upload, calls `PrepareVideo` (the job's model for
this video and the output size), creates the loop, calls `AddOutputs` and
`BeforeFrames` (nothing by default), then reads each frame, hands it to `ConvertFrame` (which writes the frame or
frames of its outputs) with `ReportStep` per frame ("Frame N of M"), calls
`EndFrames` in a `finally`, saves the first written frame as the poster,
finishes the loop and writes the common `info` fields, then `AddVideoInfo`.
The features share `TWebUIVideoSourceFeature` (the order of the request
checks; `video_jobs_busy` counts all kinds together, and a start that
passed the count holds a reservation, under one lock, until its job is
submitted: `TWebUIGenerateFeature.Submitted`, so two requests cannot both
take the last place). They take only entries that pass `IsWebUIVideoEntry`
(`takes_video` of the catalogue reply), so a BiRefNet or CLIPSeg model is refused with
the name of the model to choose. `TWebUIVideoUpscaleJob`
takes the checkpoint class and session of Image Enlarge through
`CreateUpscaleSession`, so the loaded model is shared with the picture mode,
and enlarges with `TWebUIUpscaler.Upscale` (the tile callback checks Stop).
`TWebUIVideoCutoutJob` takes Cut Out's through `CreateMatterSession`; its
`PrepareVideo` makes the size even (an odd last column or row is cropped
from each frame, since H.264 and VP9 in 4:2:0 need even sides), refuses a
size RVM cannot take (`CutoutShapeText`, shared with the picture's
`image_shape_not_supported`), builds the net for that size when needed
(`BuildModelForSize` of `TWebUIGenerateJob`, also used by the picture job:
the phase and the weights' failure sentence) and calls
`TWebUIRVMMatter.ResetState` once, so RVM's recurrent state is carried from
frame to frame of one video and starts empty for the next; `ConvertFrame`
calls `TWebUIRVMMatter.CutOut`, writes the RGBA cut-out to the WebM output
when there is one and `ComposeOverBackground` of `uwebuicutout` to the MP4;
`EndFrames` calls `ReleaseOutputs`. The colour is an index into the constant
list `csWebUICutoutBackgrounds`. `TWebUIVideoHideFacesJob` takes RetinaFace through
`CreateDetectorSession` and reads the video twice, because a frame also needs the
faces of later frames: `BeforeFrames` runs a loop without an output, which stores
only the boxes (with `IsForHiding` the detector drops no overlapping face;
`JoinedFaces` joins the boxes of one face), and `ConvertFrame` covers the areas `FacesToCover` gives.
`CreateFrameLoop` gives both loops the same part and options, so a frame number means
the same frame in both. `FacesToCover` leaves a nearby face out only when it lies
wholly in an area already covered. The
upload store got `wukVideo`, `AddVideo(Data, Prober)` (box check, write,
probe; a refusal from the writer is passed on by `Keep`),
`CheckUploadSourceRequest` (the audio-only check, now for any kind) and
`TWebUIAttachmentKind` (image and sound only, for chat attachments).

**Image (`server/uwebuiimage.pas`)**: `TWebUIImageFeature` serves
`POST /api/image`; `CheckImageRequest` holds the checks. One job class,
`TWebUIImageJob`, drives one pipeline object through the small
`TWebUIImagePipeline` abstraction (`Create(Folder, Options)` reads the configs;
its parent `TWebUIOpenCLSession` selects the OpenCL device, `Load`, `Generate(Prompt, NegativePrompt,
Width, Height, StepCount, Guidance, Seed, Image)`, `SchedulerName`, and the
events `OnStage` and `OnStep`); `TWebUIStableDiffusionPipeline` and
`TWebUIQwenImagePipeline` translate their library pipeline's `OnPhase` and
`OnStep` into those events (`CreateWebUIImagePipeline(Family, ...)` picks
one). Both pipelines keep their parts loaded from `Load` until the slot
unloads the checkpoint (`TStableDiffusionPipeline.LoadComponents`,
`TQwenImage21Pipeline.LoadComponents`; the Qwen one also keeps the last
prompt's and negative prompt's embeds, `EncodeKeptPrompt`, and frees the
vision tower and the VAE encoder after each edit); the image job unloads it
after a failed graphics card call or `EOutOfMemory` during an image. The job
turns a stage into a phase line and a detail through
`ReportStep` (so the test delay and Stop apply), restarts the generating
clock at the first step, and writes the PNG with
`SaveImageFromVolumeIntoPNGFile` (`neuraldatasets`), which writes PNG
whatever the extension (the temporary name ends in `.png.tmp`;
`SaveImageFromVolumeIntoFile` calls it for `.png`). The selftest runs
both families on the repository's tiny random-weight checkpoints
(`tests/fixtures/tiny_sd15`, `tests/fixtures/tiny_qwenimage21`); the tiny
Qwen-Image has no `processor/tokenizer.json`, so the selftest copies
`tests/fixtures/tiny_wordpiece_tokenizer.json` there (255 ids, below its
text encoder's 300): Qwen's own BPE tokenizer is not exercised.

**Image styles (`server/uwebuiimagestyles.pas`)**: `TWebUIImageStyleStore`
owns `<data>/image-styles/` and reads it at each call, under one lock.
`TWebUIImageStylesFeature` serves `/api/image-styles` as a subclass of
`TWebUIFolderImports` (`server/uwebuidatasetimports.pas`), which owns the
chunks, the position and the cancel; the subclass supplies the manifest
check, the published item and the error codes. `CheckImageRequest` reserves
the style, and `TWebUIImageJob.Finished` (or its destructor, when it never
ran) releases it. `TWebUIImagePipeline.SelectStyle` runs before `Load`, so a
first load reads the weights once, and before each image, so a request without
a style removes the last one.

**Image edit (`server/uwebuiimage.pas`, `server/uwebuiuploads.pas`)**:
`TWebUIImageEditFeature` serves `POST /api/image-edit` for the image entries
with `can_edit` (`IsWebUIImageEditEntry`, passed to `FindGenerateEntry`, which
asks `TWebUICheckpointCatalogue.Recommended(Task, IsUsable)` for the entry when
the request names none). It checks the entry's files can read images
(`HasImageEditFiles`: `TQwenImage21Pipeline.CheckEditSupport`, JSON only), the
prompts and the advanced fields with the helpers it shares with
`CheckImageRequest` (`CheckImagePrompts`, `CheckImageAdvanced`), then the
source, last because it takes the upload. `TWebUIImageEditJob` is a
`TWebUIImageWithInputJob`, the `TWebUIImageJob` that owns a source image: the
base job's `Generate` calls the virtual `RunPipeline`
(text to image: `TWebUIImagePipeline.Generate`) and `DefaultStepCount`
(`defaults.edit_steps` here); the edit job's `RunPipeline` reads the source
into the `input` companion and calls the pipeline's virtual `GenerateEdit`
(Qwen-Image: `EncodeConditionImages`, `EncodeEditPrompt`,
`GenerateEditFromEmbeds`, as `examples/QwenImage --image`; the base class
raises). `Finished` and the destructor of `TWebUIImageWithInputJob` delete the
upload. Its other child, `TWebUIImageStartJob`, serves a `POST /api/image`
that starts from a picture: `FitStartImage` crops before it resizes, so a
strip cannot grow to a huge picture, and lays it over white
(`LayImageOverWhite`, shared with Chat); the pipeline's virtual
`GenerateFromImage` (Stable Diffusion; the base class raises) sets a
`TStableDiffusionImg2Img` as the library pipeline's `Conditioner` for this
image only. The pipeline gets the steps asked, the progress counts the steps
that run (`PlannedStepCount`). With `mask_upload` the same job calls
`GenerateInpaint` instead, which sets a `TStableDiffusionInpainter`.
The pipeline class seeds the picture's sample noise (`SetSampleNoise`) and,
at the first denoise phase, the step noise itself, because the tokenizer load
and the UNet build also draw from the global `RandSeed`.
`CheckMaskedImageSourceRequest` (`uwebuiuploads`, shared with Erase) first checks
the source (`IsCheckOnly`) and the mask (`CheckMaskUpload`, which decodes and fits
it) and only then takes both uploads. `FitMask` and `FitStartImage` share the crop rectangle
(`CentredCrop`). The library reads one pixel per latent cell, so
`GenerateInpaint` marks every cell with a marked pixel whole; the job then
restores the unmarked pixels with the exact mask (`PasteInpaintCrop`). It
keeps the fitted mask as the `mask` companion. The image source
routines are shared with Image Enlarge (`uwebuiupscale`) and live in
`uwebuiuploads`: `CheckImageSourceRequest` (the request's `upload` / `output`
/ `name`, the upload taken last, its size checked), `TakeSourceFileSettings`
(the job takes the source out of its settings), `ReadImageSource` (reads the
image and moves or copies it to the job's companion) and
`DeleteSourceUpload`; Cut Out, Colorize, Blur Background, Moving 3D Photo, Find Objects, Erase and Describe Pictures share them all, Transcribe all but the image
ones. The output kinds a request may name as its source are one list,
`csImageSourceKinds` (`image`, `upscale`, `cutout`, `colorize`, `blur`, `detect`, `erase`), and
`ImageSourceTitleText` words the job title of a source for Enlarge, Cut Out,
Colorize, Blur Background, Find Objects, Erase, Describe Pictures and Classify. `limits.edit` of the details reply is added by
`AddImageEditLimits` through `RegisterWebUIEntryLimitsAddition`
(`uwebuicheckpoints`), which adds fields to the limits an entry already has.

**Transcribe (`server/uwebuitranscribe.pas`, `server/uwebuiuploads.pas`)**:
`TWebUITranscribeFeature` serves `POST /api/transcribe` for the entries of
task `transcribe` (family `whisper`). It checks the model
(`FindGenerateEntry`), the language against `csWebUIWhisperLanguages`, the
task (`CanWhisperEntryTranslate` reads the vocabulary size in the model's
`config.json`), then the source with `CheckUploadSourceRequest`, last because it takes the upload.
One upload store serves every kind (`TWebUIUploadKind`: images, sounds, two
kinds of video, saved classifiers). Each kind has its own route, cap of waiting
uploads, extension and check on the HTTP thread (for a sound
`CheckUploadedWav`), and its own body slot, which only the two video kinds
share; `Keep` writes every kind, `Take` hands out only the kind asked for. The request
helpers `CheckSourceName`, `TakeSourceUpload` and `AddSourceSettings` are
shared by the image and the sound checks. `TWebUITranscribeJob` loads the
entry into a `TWebUIWhisperModel` (the config, the tokenizer, the encoder
and the decoder of `BuildWhisperFromSafeTensorsWithConfig`, decoder width
4 + 224), kept in the slot between requests; `Generate` reads the WAV
resampled to 16 kHz, cuts it into parts of at most 30 seconds, at pauses
where it can (`WhisperPartStarts`), leaves out the parts of `IsDigitalSilence`,
then encodes each other part (`EncodePart`), detects the language when asked (`FindRecordingLanguage` for a later
section of a recording, else `DetectLanguage`, on each part until one gives text:
`MustForgetWhisperLanguage`), and
decodes it (`DecodePart`: `WhisperPrologue` and `DecodeWhisperGreedy` of
`neural/neuralpretrained.pas`, the code `examples/WhisperTranscribe` uses
too), with `ReportStep` after each part. `MeasurePart` reads the logits that
`DecodePart` left in the decoder, so no other decoder run may come between them.
`Generate` then leaves the part out (`IsWhisperPartWithoutSpeech`) or cuts a repeated end
(`TrimRepeatedEnd`), with the limits in `WebUIWhisperLimits`. `PartWords` times the words right after
`DecodePart`, while the decoder still holds the attention of the last step
(`WhisperWordTimestamps`): it gives each token the attention row that
predicted it, which is the row of the token before. `NarrowToSound` then takes
the quiet off both ends of a word, so a pause shows as a gap between words. After the text,
`GroupSubtitleCues` and `SaveSubtitleFiles` make the two subtitle files, and
`Generate` declares the `srt` and `vtt` companions only once both are
written, because `Publish` fails an output whose declared companion is
missing. Any exception in the subtitle steps ends only the subtitles. The limits of the details reply
come from `TranscribeLimitsJSON` through `RegisterWebUIEntryLimits`. The
selftest runs the job on `tests/fixtures/tiny_whisper.safetensors` (random
weights, 13 encoder positions, so 0.26-second parts) with the WordPiece
fixture tokenizer; the text it gives is not checked, only the record, the
parts and the upload's deletion. It checks `MeasurePart` against its own softmax, and
changes `WebUIWhisperLimits` to run jobs that leave parts out or trim them. `WhisperPartStarts` is checked on
synthetic sounds, `NarrowToSound` too, the cue grouping and both formats on made-up words. The
job's own subtitles use the shared times of `ShareTimeOverText`, since the
WordPiece tokenizer's words do not join to its text.

**Correcting a transcript**: `/api/transcribe/<id>/lines` needs no model. `ParseVttText`
reads the cues, accepting only what `VttText` would write again byte for byte.
`SplitTextAtCues` matches their characters other than white space with the `.txt`, which
gives each line's exact text and the white space before it in any language; files that do
not match are refused. `JoinCueLines` makes the new text and cues, and `SrtText` and
`VttText` the files. `TWebUIOutputStore.ReplaceItemFiles` writes them under new names
(`<id>.r<revision>.*`), then replaces the sidecar. The sidecar decides which files are the
item's, so a failure before that leaves the old set. It never changes the original files,
which a restore names again. The caller names the fields of `info` that follow the correction;
their old values stand in `correction.original` beside the names of the original files.

**Cut Out (`server/uwebuicutout.pas`)**: `TWebUICutoutFeature` serves `POST
/api/cutout` for the entries of task `cutout` (families `rvm`, `birefnet` and `clipseg`), shaped as Image
Enlarge: `FindGenerateEntry`, then `CheckImageSourceRequest` (last: it takes
the upload), then its `CheckSourceShape`, for an `rvm` entry `IsRVMFrameTooNarrow` (a side
that `RVMDownsampledSize` leaves at 0 pixels at `RVMDefaultDownsampleRatio`;
the upload is deleted). Image Enlarge, Cut Out, Colorize, Blur Background, Moving 3D Photo, Find Objects, Erase and Describe Pictures share the bases
`TWebUIImageSourceFeature` (that request check, the job title from
`ImageSourceTitleText`) and `TWebUIImageSourceJob` (the source, the `input`
companion, the upload's deletion, `ReadSplitImageSource`) of
`uwebuiuploads`. The families differ in a `TWebUIMatter` subclass
(`NeedsBuild`, `Build`, `ResetState`, `CutOut`, `ReleaseOutputs`, `AddInfo`),
which `CreateMatterSession` makes. The picture and the video job share the
loaded-checkpoint slot, so both name the one class `TWebUICutoutCheckpoint`,
whose session is a `TWebUIMatter`: a checkpoint class per family would make
`Loaded as ...` raise. `TWebUIBiRefNetMatter` builds its net while loading, at
512 × 512, with `pShareHostOutputs`: the builder then frees the training
buffers and the outputs of the layers built so far after the backbone, the
squeeze block and each decoder level, which lowers the peak of the load; its
`CutOut` keeps the picture's own colours (`BiRefNetComposeRGBA`), and so does
that of `TWebUIWordsMatter` (CLIPSeg), which the job tells the request's `words`
(checked in `CheckOwnFields`) through `SetWords`. It never uses OpenCL:
`RunCLIPSeg` reads outputs from inside the nets in RAM.
`TWebUICutoutJob` loads an `rvm` entry into a `TWebUIRVMMatter`,
kept in the slot between requests: the load opens the checkpoint and reads
its config (`InferRVMConfigFromTensors`); since an RVM net is built for one
frame size, `Generate` builds the net for the picture's size when none of
that size is kept (`BuildRVM` on the open reader with
`RVMDefaultDownsampleRatio`, the rule `examples/VideoMatting` uses;
`FIsReadingWeights` is set meanwhile, so a bad file gets the load's
sentence), runs `TWebUIRVMMatter.CutOut` (`TRVMMatting.Step`, the state
carried) once after `ResetState`, so from an empty recurrent state, and
writes RVM's foreground and alpha as an RGBA PNG, the input's own alpha
multiplied in. What stays between requests: the open reader and the config;
after a picture of at most 512 pixels on its longest side also its net (the
weights and the outputs of the layers that cannot share memory; the others
are freed with `ReleaseHostOutputs`); after a larger picture the net is freed,
since its refiner's full-size outputs do not share. The limits of the details
reply come from `CutoutLimitsJSON`: `UploadedImageLimitsJSON` of
`uwebuiuploads`, `UploadedVideoLimitsJSON` (shared with Image Enlarge) and the
background list, through `RegisterWebUIEntryLimits`. The selftest runs the job on
`tests/fixtures/tiny_rvm_mobilenetv3.pth` (random weights) and compares the
served PNG of three pictures with `TRVMMatting.Step` on a new net without
shared outputs from an empty state (equal after rounding): the first picture,
the same size again on the kept net, and a 600 × 40 picture that rebuilds the
net with the refiner; then a cut-out enlarged by Image Enlarge, a 5 × 3
picture, a broken file, Stop, and the catalogue's revision rule for `rvm`.
With `tests/fixtures/tiny_birefnet.safetensors` it compares the PNGs of a
transparent and of a 1000 × 2 picture with `BiRefNetRemoveBackground` on a net
without shared outputs, and runs RVM, BiRefNet and RVM again in the one slot.
With `tests/fixtures/tiny_clipseg.safetensors` it checks the `words` refusals, the
PNGs against `RunCLIPSeg`, too many words, and a net that finds nothing.
Its video part (48 × 32, 5 frames with sound) checks `ComposeOverBackground`,
the colour refusals, the refusal of BiRefNet, the result's facts read back by ffprobe, the decoded
frames of the MP4 and the WebM's alpha against `TRVMMatting.Step` with the
state carried, and Stop; with the downloaded RVM MobileNetV3 present it also
checks that the carried state is the one used (closer than an empty state
per frame), else that check is a SKIP line.

**Colorize (`server/uwebuicolorize.pas`)**: `TWebUIColorizeFeature` serves `POST
/api/colorize` for the entries of task `colorize` (family `ddcolor`) on the same
bases as Cut Out, without a shape check. `TWebUIColorizeJob` loads the entry into a
`TWebUIDDColorizer`, kept in the slot between requests: the net of
`BuildDDColorFromSafeTensors` at 256 × 256, which serves pictures of any size
(`DDColorColorize` puts the colours back at the picture's own size). The input's
alpha is joined to the result with `SaveSplitImage`. The selftest compares
the served PNGs of `tests/fixtures/tiny_ddcolor.pth` with `DDColorColorize` on a net
without shared outputs.

**Blur Background (`server/uwebuiblur.pas`)**: `TWebUIBlurFeature` serves `POST
/api/blur` for the entries of task `blur` (family `depth_anything_v2`) on the same
bases, with the request's `strength` and `focus` in `CheckOwnFields`.
`TWebUIBlurJob` loads the entry into a `TWebUIDepthEstimator`, which keeps the
checkpoint open and the net of the last input size. `DepthInputSize` chooses that
size: the picture's aspect ratio, at most 720 patches (504 × 280 pixels) and 37 a
side, because the net's memory grows with the square of the number of patches.
After a picture the kept net holds about 1.3 GB; the estimator gives what it freed
back to the system (`ReturnFreedHostMemory`), and all of it when it is unloaded.
`BlurByDepth` turns the depth into an amount of blur per pixel and mixes four
blurred levels, each made on a picture halved until its sigma is at most 2.5 pixels.
A pixel weighs in a level by its amount and its alpha, so the colours of the sharp
subject do not bleed into the blur. An edge between a nearer and a farther part
passes the depth in focus; `BuildAmounts` blurs it instead of leaving a sharp rim.
`POST /api/blur/adjust` runs a `TWebUIBlurAdjustJob`, a `TWebUIStoredInputJob`
(`uwebuiuploads`): a `TWebUIOutputJob`, not a `TWebUIGenerateJob`, so it never touches
the slot. That base reads the stored `input` of an earlier result, copies it to the new
one and keeps the earlier `checkpoint` and `settings.source`. Two limits: a part in front of the focus is blurred within its own outline, and what
the depth map misses at its size (a small dark head before dark trees) is blurred
with the background. The selftest compares the stored depth of the pico fixture with
the library's own calls. Two bases serve Moving 3D Photo too: `TWebUIDepthSourceJob`
(the estimator, `ReadSourceAndDepth`, the `depth` companion) and `TWebUIStoredDepthJob`
(a stored input with its depth).

**Moving 3D Photo (`server/uwebuimovingphoto.pas`)**: `TWebUIMovingPhotoFeature` ([route](API.md#moving-3d-photo))
uses the task `blur` and `TWebUIDepthCheckpoint`, so one loaded model serves both screens.
`TWebUIMovingPhotoJob` and `TWebUIMovingPhotoAdjustJob` write the GIF with `MakeMovingPhoto`. `PrepareWarpDepth`
widens near parts by one pixel of the depth map, so that an outline moves with its subject. For each pixel of a frame
`WarpByDepth` goes from near to far in steps that move the source by at most one pixel; the first depth that the map
has at the source is the visible one, so a near part hides what is behind it. What comes into view beside a
near part is its stretched edge; nothing is painted in. The steps read rows of the depth map mixed once per
row of the frame. A crop by the largest shift keeps the border out of every frame.

**Find Objects (`server/uwebuidetect.pas`)**: `TWebUIDetectFeature` serves `POST
/api/detect` for the entries of task `detect` (families `rt_detr`, `owlvit` and `retinaface`) on the
same bases, with the request's `min_confidence` and `words` in `CheckOwnFields`.
`CheckRequestWords` and `EncodeRequestWords` (`uwebuioutputs`) serve Cut Out and Find
Objects. `TWebUIDetectJob` loads the entry into a `TWebUIObjectDetector` of its family,
kept in the slot between requests. `TWebUIRtDetrDetector` holds the net of
`BuildRtDetrFromSafeTensors` at 640 × 640, which sees every picture stretched to that
square, as the model was trained. `FindObjects` turns the boxes of
`DecodeRtDetrDetections` into whole pixels, and `DrawLabelledBox`
(`neural/neuralimageresize.pas`) draws them, a colour per class and the surest on top.
`TWebUIOwlViTDetector` holds the text net and the vision net of OWL-ViT, which sees a
picture stretched to 768 × 768. `SetWords` runs the text net once per name, always on
the CPU, because `OwlViTQueryEmbedding` reads its output in RAM. `FindObjects` runs the
vision net once; many of its patches find the same thing, so `NeuralGreedyNMS` keeps
the surest of the boxes of one name that overlap by more than 0.3. OWLv2 is refused: its
tensor names differ, and it pads a picture instead of stretching it.
`TWebUIRetinaFaceDetector` fits a picture, without stretching it, into the top left of a
fixed square, so no net is rebuilt per picture. The 640 × 640 net sees every picture and
finds large faces. The 1280 × 1280 net, built when first needed, sees a picture with a
longer side than 640 and finds small faces. It never enlarges. Of a close-up it can find
only a part, so a box of it over 256 net pixels is left out when more than half of it lies in
a face of the 640 × 640 net. Any other box stays, as that net can miss a turned or covered face.
`ObjectsWithoutOverlaps`, shared with OWL-ViT, merges the faces of both (limit 0.4).
The selftest compares the served pixels and `detections` of
`tests/fixtures/tiny_rtdetr.safetensors` with those of a net without shared outputs,
and the `detections` of `tests/fixtures/tiny_owlvit.safetensors` and
`tests/fixtures/tiny_retinaface_mobilenet.pth` with the library's own calls.
`POST /api/detect/hide` runs a `TWebUIDetectHideJob`, also a `TWebUIStoredInputJob`:
`HideObjects` covers the grown boxes in the stored input, which `LayColorOverWhite` made
opaque, so no hidden colour is left behind a see-through pixel. `ReadStoredBoxes` checks
the boxes, because the record can be edited by hand.

**Erase (`server/uwebuierase.pas`)**: `TWebUIEraseFeature` serves `POST /api/erase` for
the entries of task `erase` (family `lama`) on the same bases, with a `CheckRequest` of
its own because the marking must have the source's size. `TWebUIEraseJob` loads the
entry into a `TWebUILaMaEraser`, kept in the slot between requests: LaMa at 224 × 224,
always on the CPU. The box filter that makes the part smaller and `FitMaskPart` read the
same pixels, so no colour of the erased thing reaches a pixel the net takes as known.
`LaMaComposite` puts the known pixels back before the part is enlarged, and
`PasteInpaintCrop` writes only the marked pixels. The net's memory is most of the peak,
so a photo of 2048 × 2048 pixels adds only about 0.2 GB; the kept net holds about 2.1 GB.
The selftest compares the filled pixels of `tests/fixtures/tiny_lama.safetensors` with
a net without shared outputs, and erases a result again: it must not change.

**Translate (`server/uwebuitranslate.pas`)**: `TWebUITranslateFeature` serves `POST
/api/translate` for the entries of task `translate` (family `marian`), each one language
pair. `TWebUITranslateJob` loads the entry into a `TWebUITranslator`, kept in the slot
between requests, always on the CPU. A Marian net has one source length and no padding
mask, so the translator keeps one encoder and decoder that own the weights and a second
pair of the current sentence's length that borrows them; memory stays near one model.
`DecodeSeq2SeqForcedPrefixCached` calls the job after each token, which reports progress
and lets Stop end the job inside a sentence. `SplitForTranslation` splits the text into
sentences and the text between them. For a transcript (`ReadTranscript`) or the cues of a
subtitle file (`ReadSubtitles`), `CheckRequest` puts the text and `.vtt` text into the settings and the job's constructor takes the latter out as cues.
`GroupCuesBySentence` joins the cues of a sentence, `SplitForTranslation` splits each group, and
`ShareTextOverCues` gives the translated words back to its cues; `JoinCueLines` and
`SaveSubtitleFiles` of `uwebuitranscribe` then write the files, and the job saves the untranslated
cues as the companion `source_vtt`. The selftest compares the translations of
`tests/fixtures/tiny_marian.bin` with the library's own calls on new nets.

`/api/translate/<id>/text` corrects a translation as `/api/transcribe/<id>/lines` corrects a
transcript, through the same routines (`HandleCorrection`, `ReadCorrectionRevision`,
`TakeCorrectedLines`, `SaveCorrection`). `OriginalsOfLines` finds the untranslated cues of a line
by their times. A correction passes `source_vtt` on unchanged.

**Describe Pictures (`server/uwebuidescribe.pas`)**: `TWebUIDescribeFeature` serves `POST
/api/describe` for the entries of task `describe` (family `blip`) on the same bases, and
the picture is the output file, as in Classify. `TWebUIDescribeJob` loads the entry into a
`TWebUIBlipCaptioner`, kept in the slot between requests: BLIP's vision net at 384 × 384,
its text decoder of 30 tokens in the vision net's OpenCL context, and the tokenizer.
`DecodeBlipCaptionGreedy` runs the whole decoder once per token. The end token is the
config's (`TBlipConfig.EosTokenId`), not one looked up in the tokenizer.
`POST /api/describe/<id>/description` calls `TWebUIOutputStore.SetDescriptionByUser`,
which writes only the sidecar; `ReplaceItemFiles` would drop the picture. The selftest
compares the texts of `tests/fixtures/tiny_blip.bin` with the library's own calls on new
nets.

**Sort Texts (`server/uwebuisorttexts.pas`)**: the [routes](API.md#sort-texts) submit a
`TWebUISortTextsJob`, a `TWebUISavedTableJob`, so it shares the loaded chat model with Chat.
The categories are one `dqkChoice` question of `TAnyJevL0Scorer` (`neural/neuralanyjev.pas`).
The scorer renders its prompt in the model's chat format; only a model without a chat template
(`TChatEngine.ChatTemplate`, from the `.gguf` or `tokenizer_config.json`) gets a plain prompt. `PromptIds`
encodes the texts and categories as ordinary text, so none of them can hold a control token.
That scorer reads three content-free probes again for each text; the job creates it with
`ajpNone`, reads the probes once (`ReadPrior`) and applies the prior itself, which gives the
same probabilities. `careful` is the scorer's `AMaxRotations`: 1, or 0 for every order of the
categories. The selftest compares the rows with
`TAnyJevL0Scorer` on `tests/fixtures/anyjev_qwen25`. `server/uwebuitextlists.pas` checks the
list of texts and its `source` for this job and the next one.

**Make a Table from Texts (`server/uwebuitexttables.pas`)**: the
[routes](API.md#make-a-table-from-texts) submit a `TWebUITextTableJob`, a
`TWebUISavedTableJob`. `TableRowSchema` makes the JSON Schema of a row from the column types
of Chat's answer fields (`AnswerFieldTypeSchema`), each with `null` as another choice. The job
compiles it into one grammar processor for all texts, because the processor decodes the whole
vocabulary, and lends it to the engine as `TChatEngine.Grammar` until it ends. Each row is a
greedy `ChatReply` with `PlainTextContent`, so a text cannot hold a control token. The
instructions are the system turn, or the start of the user turn for a chat format without one
(`InstructedChatMessages`, `neural/neuralchat.pas`). `MaxRowTokens` bounds a row, because a
JSON Schema text has no length limit here. An error of one row is its `problem`; only Stop, a
failed OpenCL call and too little memory end the job.

**Saved tables (`server/uwebuisavedtables.pas`)**: `TWebUISavedTableJob`, a
`TWebUIChatEngineJob`, is the base of the two jobs above. The finished rows live in the job under
`FRowsLock`, because HTTP threads read them while it runs and a job snapshot would copy them at
every poll. `Execute` calls `SaveTable` in a `finally` around the row loop: it publishes the rows as
an output of the job's kind ([`API.md`](API.md#saved-table)). `SaveTable` never raises and does not
check for a cancel, so the job keeps its own error and state. At a clean stop the program cancels
the jobs and waits for the workers before it frees the store, so the finished rows are saved then
too. The main file cannot have the extension `json`, because `<id>.json` is the sidecar.
`TWebUISavedTablesFeature` corrects a cell ([route](API.md#post-apisaved-tableskindidcell)):
it changes the row's `corrected` and gives the whole table to
`TWebUIOutputStore.ReplaceItemFiles`, which checks the revision again under its lock.

**Small networks (`server/uwebuismallnetworks.pas`)**: what the jobs that train on a user's table share: the number
texts, the fit, the job, the stored network and the submit of one job at a time. `TWebUISmallNetworkFit`, a `TNeuralDataLoadingFit`, takes
each training sample once per epoch; a subclass loads the samples. `TWebUISmallNetworkJob.Train` runs it.
Three rules of `TNeuralDataLoadingFit` matter here: without a hit function it counts no validation row, so its validation
loss stays 0 and early stopping ends the run; a learning rate that changes restarts Adam at every epoch; and it writes
`<FileNameBase>.nn` and `.csv`, which the job deletes. The callback raises on a Stop, which ends the fit. The fit
uses one thread: more are no faster on so small a network, and one gives the same table the same answers.
`RestartRandSeed` fixes the first weights.
`TWebUIStoredPredictor` is a network that an output keeps, with its encoder; a subclass adds the layers and writes and
reads the encoder. `StorePredictor` stores both as companions of the output and gives the predictor the network read
back from the text, so the job measures and uses what it stored. The encoder holds the MD5 of that text:
`TNNet.LoadDataFromString` does not refuse a damaged text, so `LoadNetwork` compares it, and the layers.
`ReadStoredPredictor` does so before a fill becomes a job. `LoadNetwork` makes the layers without random start weights,
because `RandSeed` belongs to the job that runs.

**Predict a Column (`server/uwebuipredictcolumn.pas`)**: the [routes](API.md#predict-a-column) submit a
`TWebUIColumnTrainingJob` or a `TWebUIColumnFillJob`, both `TWebUISmallNetworkJob`s. `TWebUIColumnPredictor`
holds the target, the network (64 and 32 ReLU neurons, then a softmax or one linear output) and a
`TWebUIColumnEncoder`, learned from the training rows only. `server/uwebuitablecolumns.pas` has that encoder, the
column types and the checks of a table that has them; it knows no target: the caller names the column to leave out, if
any. Each column of a row sets at most one input, so a row is kept as input positions and values, and
`TWebUIColumnFit` fills a volume from it for each sample. An input that no training row used stays 0, because its
weights are random. `<id>/try` answers one row on the request's thread, with its own predictor.

**Forecast a Column (`server/uwebuiforecast.pas`)**: the [route](API.md#forecast-a-column) submits a
`TWebUIForecastJob`, a `TWebUISmallNetworkJob`. `TWebUIForecaster` holds the numbers and splits them by time: training
rows, then rows that end the training, then held-out rows. Every target lies inside its own part, and the scales and the
season come from rows before the held-out part. The network (32 ReLU neurons, then one linear output per step) reads
the last rows, at least 16 and at least a season, as differences from the newest of them, and answers differences
from it. Inputs and answers have a scale each: over a long season the inputs differ far more than the next row does, and
one scale would cut them off. `FindSeason` takes a peak of the autocorrelation of the changes from row to row. The
network that was measured makes the forecast; it is not trained again on the newest rows.

**Find Duplicates (`server/uwebuifindduplicates.pas`)**: the [route](API.md#find-duplicates) submits a
`TWebUIFindDuplicatesJob`. `TWebUIDuplicateFinder` takes the rows in their order. A dictionary finds equal texts first.
Any other text of at least 8 characters gets the set of its trigrams and a MinHash signature of 128 values. Rows that
share a band of the signature (32 bands of 4 values for `near`, 64 of 2 for `loose`) are compared by their exact share of
common trigrams. For `near` they also need equal `NumbersOf`, whose hash is part of each band value, so rows with other
numbers share none. Only the first rows of groups enter the bands, so groups do not chain, and at most 100 per band value;
more look-alike rows, for `near` with the same numbers, can hide a similar one. `TNeuralMinHasher.ComputeSignature` runs once per trigram, and the smallest
value at each position is the signature of the row: the same as hashing the whole row, without computing repeated
trigrams again. It gets trigrams with `_` for a space and no punctuation, because `Shingle` splits at spaces and treats
quotes specially. The finder keeps at most 100,000 trigram signatures (100 MB). The job holds the rows as JSON text and
drops them when it ends or is stopped while it waits, because the job list keeps finished jobs.

**Match Two Tables (`server/uwebuimatchtables.pas`)**: the [route](API.md#match-two-tables) submits a
`TWebUIMatchTablesJob`, which shares `TWebUIDuplicateRowsJob` (the row count), `CheckComparedTable` and
`TWebUIDuplicateFinder` with Find Duplicates. `IndexRow` enters every different key of the second table into the bands,
also when similar keys are there, and `FindRow` looks up each key of the first table without adding it. The dictionary
finds equal keys, so the limit of 100 rows per band value (`csMaxBucketRows`) can hide only a similar key.

**Put Tables Together (`server/uwebuistacktables.pas`)**: the [route](API.md#put-tables-together) submits a
`TWebUIStackTablesJob`, also a `TWebUIDuplicateRowsJob`. The client decides which columns belong together and which have
numbers. `CellWithDecimalMark` edits the text of a number instead of writing its value again, so a long number keeps all
its digits.

**Label Texts from Examples (`server/uwebuilabeltexts.pas`)**: the [routes](API.md#label-texts-from-examples) submit a
`TWebUITextLabelsTrainingJob` or a `TWebUITextLabelsFillJob`. `TextInputsOf` hashes the words, the pairs of neighbouring
words and the trigrams of a text, compared as in Find Duplicates, to 4,096 inputs. A position holds 1 + ln(count), and
each of the three groups has length 1. Scripts without spaces rely on the trigrams. The network has 32 ReLU neurons and
a softmax; its inputs are 4 times these values, because it then learns in fewer epochs. The job keeps the training texts
as pairs of position and value and makes a dense volume per sample: 20,000 dense rows would take 328 MB. It encodes the
rows to label one at a time and keeps the table as JSON text until it ends. The split is per label, so a label of 5 rows
trains on 3. The epochs get fewer with more rows (300,000 samples together, 20 to 200 epochs). The training also ends
when 15 epochs lower the loss by less than 0.01: each better epoch writes the network file, which takes longer than the
epoch itself on a small table. An input that no training text used stays 0, because its weights are random; the encoder
names the used ones.

**Group Rows (`server/uwebuigrouprows.pas`)**: the [routes](API.md#group-rows) submit a `TWebUIGroupRowsJob` and store
the user's names. `TWebUIColumnEncoder` encodes the rows, with missing cells that set no input, so that empty cells do
not make a group. `TWebUIRowGrouper` runs `TNNetKMeans` with the squared Euclidean distance on dense rows; 500 inputs for
20,000 rows are 40 MB. It chooses the start rows itself (k-means++) with a private generator: `TNNetKMeans.Randomize`
can take one row twice and draws from `Random`, which HTTP threads use too. An empty cluster moves to the row farthest
from its centre. A try ends when no row changes its cluster, after at most 100 steps; the try with the least total
distance stays. The names go through `ReadTableToChange` and `StoreChangedTable` of `server/uwebuisavedtables.pas`, as
the corrected cells of Sort Texts and Make a Table from Texts do.

**Find Unusual Rows (`server/uwebuiunusualrows.pas`)**: the [route](API.md#find-unusual-rows) submits a
`TWebUIUnusualRowsJob`. `TWebUIUnusualRowScorer` splits the rows into 3 parts; a network (64 ReLU neurons, with the
inputs of `TWebUIColumnEncoder` as its outputs) trains on two of them and scores the third. A network that trained on a
row knows its wrong cell by heart and expects it. `TWebUIHiddenCellFit` hides one random column of a sample and often
some others, by the input of a missing cell, and only the outputs of hidden cells give an error. For the score each cell
is hidden once, so the network cannot copy it. The epochs get fewer with more rows (192,000 samples together, 10 to 500
epochs); there are no stopping samples, because a small table needs all its rows. The scale of a number is its middle
half (`LearnColumnScale` with `IsRobust`): one huge number makes the standard deviation so large that the other rows
look equal. A cell's distance is the unclipped difference in scales or, for a category, the probability of the likeliest
value less that of the cell's own. Divided by the mean distance of the column it is comparable between columns, and the
score is the root of the summed squares of `ln(1 + d²)`, so that a column with many far numbers does not hide the
others.

**Totals of a Table (`server/uwebuitabletotals.pas`)**: the [route](API.md#totals-of-a-table) submits a
`TWebUITableTotalsJob`, which finds the group of each row in a dictionary. Both columns are read as `wtyCategory`,
because `CheckTypedRows` refuses a table with a number column that has another text; `ParsePredictNumber` then finds the
numbers, and the job counts the other cells. `AddToSum` also adds up what each addition rounds away, so that a large
number hides no small one. Results are compared as they are written, so two that look the same are equal.

**Find Similar Photos (`server/uwebuisimilarphotos.pas`)**: the [route](API.md#find-similar-photos) submits a
`TWebUISimilarPhotosJob`. `TWebUISimilarPhotoFinder` takes the photos in the order of `KeepOrderOf`, the best one to keep
first, and compares each with the first photo of every group, so groups do not chain. The cheap tests (shape,
correlation, mean difference) come before `ComputeSSIM`. For `similar`, `SimilarityOf` tries small shifts of a pair that
fails. The correlation is there because the windows of SSIM call two dark
photos, or two small objects on white, alike. The limits are in `csMatchLimits` and
`csLeastShiftedCorrelation`. The job drops the copies when it ends,
because the job list keeps finished jobs.

**Make an Animated GIF (`server/uwebuianimatedgif.pas`)**: the [route](API.md#make-an-animated-gif) checks the size of
every JPEG from its header and submits a `TWebUIAnimatedGIFJob`. The job decodes one picture at a time
(`ReadDatasetPicture`), so beside the JPEG files only one picture is in memory, and adds it to a
`TNNetAnimatedGIFWriter` with `Dither`: the fixed palette of 252 colours would show steps in skies and skin. The
pictures travel in the request because the upload store keeps only 10 that wait.

**Search by Meaning (`server/uwebuisearchtexts.pas`)**: the [route](API.md#search-by-meaning) submits a
`TWebUISearchTextsJob`. `TWebUITextEmbedder` is the loaded model, on the CPU: a BERT net has one length, so the job
encodes the passages in the order of their length, with nets of 16, 32, 64 and then 128 tokens. It frees the nets of one
length before it builds the next. The padding mask gives a padded passage the vector it has at its exact length. For
many passages there are up to 8 nets, one per CPU thread, which take the next passage each and borrow the weights of the
first (`TNNet.LinkWeightsFrom`); this is about twice as fast as one net with `Parallel`. One net stays loaded for the
next question. The embedder keeps the vectors of the last list with a hash of its passages. The passages come from
`SplitIntoSentences` and `MiddleBreakPos` of `uwebuitranslate`, the checks of the table from `uwebuifindduplicates`.

**Find Photos by Words (`server/uwebuifindphotos.pas`)**: the [route](API.md#find-photos-by-words) submits a
`TWebUIFindPhotosJob`. `TWebUIPhotoEmbedder` is the loaded model, on the CPU: the text net and the vision net of CLIP
(`BuildClipFromSafeTensors`), one of each, computed with `Parallel`. The job computes the words first, so too many of them
fail before the photos are computed. The embedder keeps the vectors of the last photos with a hash of their JPEG files;
`KeepList` takes only a whole list, so a stopped job leaves the last one. The checks of the request come from
`uwebuisimilarphotos` (`CheckPhotosRequest`, `PhotoFactsProblem`), the ranking from `uwebuisearchtexts`
(`AddRankedHit`).

**Datasets (`server/uwebuidatasets.pas`)**: the picture store for training an
image classifier (`tasklist.md`, "Web UI: train an image classifier"; the
routes and rules are in [`API.md`](API.md#datasets)). `TWebUIDatasetStore`
owns `<data>/datasets/`: `CreateDataset` (the name and category checks),
`AddPicture` (a `TNNetVolume` written as the next PNG of a category in
`training/` or `held-out/`), `Finish` (`SplitPictures`: unusable categories left out, about 1 in 10 of
each other category held out by `ShuffledPositions` of the seed, folders
renumbered, then `CheckStoredPictures` checks every folder
against the kept categories). The store records the resolution across both
splits. `Reserve` and `Unreserve` protect ready datasets from deletion and changes while
a training, transform or check job needs them. `ListPictures` verifies both splits
in category order, including for registered server folders, which it checks
with `ListExternalPictures`. `ChangePicture` moves one picture of a ready
dataset to another category or removes it, and `AddToReady` adds one, fitted
by `FitDatasetPicture` when all pictures have one size: `IsChanging` keeps `Reserve`,
`Delete` and other changes out while `ApplyPictureChange` works outside the
lock, and `SettlePendingChange` finishes or drops a change that a stopped
server left (the steps are in [`API.md`](API.md#image-classification-datasets)).
`TWebUIDatasetsFeature` serves the routes; its picture
route reuses `UploadBodyRule`, `UploadRequestBody` and `DecodeUploadedImage`
of `uwebuiuploads`. It keeps both dimensions unless the caller supplies
`max_side`, in which case `ShrinkDatasetPicture` uses `ResizeImagePIL` of
`neural/neuralimageresize.pas` to shrink larger pictures.
`WebUIServer.lpr` calls `LoadAll` at startup to remove unfinished datasets
and scan older records missing resolution or an external fingerprint.
List and detail requests use the in-memory summary.

**Dataset transforms** (`server/uwebuidatasettransform.pas`,
`server/uwebuipicturetransform.pas`). The [transform route](API.md#post-apidatasetsidtransform)
uses `TWebUIPictureTransform.Geometry` for both the HTTP preview and the
compute job. `TWebUIDatasetTransformJob` reserves the source and checks its
files before and after the transform. CPU workers apply crop, padding and
resize filters in bounded batches. Model enlargement uses one shared
`TWebUIUpscaler` from the checkpoint slot with the current OpenCL settings.
The job writes pictures in source order using `AddPicture` and preserves
the class and split of each picture. Only the job can access the unfinished
copy (`Writer`). It checks for pending cancellation in `EndCancel(true)`
before `Finish` publishes the copy. A failure or cancellation deletes the
unfinished copy. `Finished` releases the source even on queued cancellation.

**Hugging Face datasets (`server/uwebuihubdatasets.pas`)**: a public image
dataset on Hugging Face read into the store through Hugging Face's dataset
viewer (task C0's lane; routes in [`API.md`](API.md#hugging-face-datasets-post-apihub-datasetslook-up-post-apihub-datasetsdownload),
rules in [`SECURITY.md`](SECURITY.md#hugging-face-datasets)).
`LookUpHubDataset` runs on the HTTP thread (2 at a time, no retries) and
returns `TWebUIHubDatasetFacts` (name, pinned revision, configs, parts, class
columns with counts); `HubDatasetFactsJSON` is its reply. The download is a
`TWebUIHubDatasetDownloadJob` on the download lane, after a second look-up on
the HTTP thread; it makes its receiving dataset only when it starts (so the
store's idle clean-up cannot remove it while it waits), reads `/rows` pages
of each part (every row carries its class), then `/filter` pages only for
classes still short.

The job uses `NeuralDefaultThreadCount` on the server to size a private
`TNeuralThreadList` for both parts. It needs at most one worker per planned
picture and per row of one viewer page (100 rows). The download lane handles
single-row batches itself, including every batch on a single CPU thread.
Each worker creates its own `TWebUIHubReader` on first use, fetches one
picture and decodes the response directly through `TStringBodyStream` and
`ReadDatasetPicture` at the resolution the viewer supplies.
After checking the file header, `DecodeUploadedImage` passes the source
pixel count to the job's `TryReservePixels`. The job limits a batch to
16,777,216 pixels and holds reservations until the end of the batch.
Batches with more than four rows leave 4,194,304 pixels for one serial
decode. If the remaining space cannot hold another picture, the worker
keeps only the compressed response and returns. All 100 CIFAR-10 pictures
on a page fit at once.
The download lane waits for the workers, then `SaveRow` decodes any
deferred picture, calls `AddPicture` in row order and frees the volume.
The job frees all remaining volumes and replies when it finishes or abandons
a batch, including after a 403 or Stop. It owns the per-class counts and duplicate checks
and reuses the first reader for pages between batches. A pending picture
can fill a class only if the decoder accepts it. The download lane revisits
the next row for that class after the batch when the cap depends on that
outcome. `SkipFailedPicture` decides which failed pictures the job skips. If
the fifth failure in a row is a 5xx, `RewindFailureRun` returns to the first failed row of the
page, and `FetchPicture` asks with `csMaxOutageRetries` until a picture
arrives. `TWebUIHubDatasetClient` checks page revisions and shares the
request and byte limits and the retry deadline across readers.

After Stop or a failure the job waits for the workers, then
`KeepSavedPictures` closes cancellation and calls `FinishDataset`, as a
complete download does. When the store refuses (fewer than 2 classes with 2
pictures), when finishing fails or when the server is stopping
(`IsStopping`; then without `Finish`), the job deletes the dataset. The job
keeps its first outcome and error in every case. It reuses from `uwebuiaddedmodels`
the address parser (`ParseHubAddress`, shared with the model parser), the
size-capped reader (`TWebUIHubReader`, now with refused redirects and the
answer's headers), the licence helpers and `HubAnswerRefusalText`; from
`uwebuidatasets` `DatasetNameProblem`, `DatasetCategoryNames` (names from
elsewhere made to pass the class-name rule) and the source details kept in
the record. The selftest's fake Hub (`FakeHubDatasetAnswer`) serves a canned
viewer for `hubdata/*`: a look-up, each refusal, the config and column
choices, hostile names, a download (folders, counts, original dimensions,
the record's source, the pages it read), a split ordered by class (the
`/filter` top-up and its length), a long name cut to 80, out-of-order
picture responses, duplicate links with different signatures, a replacement
for an unreadable picture, missing, too large and failing pictures, an outage
that ends and one that does not, a dataset without a readable picture, batches with one, four and five workers,
expired and refused links, overlapping retries,
Stop in the training part, in the held-out part, in the first and in the
third class of an ordered split, a revision change, a disk failure while
keeping the pictures, the server's end and a foreign picture link.

**Classifier training (`server/uwebuiclassifiers.pas`)**: `POST
/api/classifier-training` checks the request on the HTTP thread
(`CheckClassifierSettings`, `CheckAdvancedNumber` with the settings' own
advice), reserves the dataset and submits a `TWebUIClassifierTrainingJob`
(kind `training`). The job releases the reservation in `Finished`.
`ListPictures` supplies the file lists. For a fresh run, the route checks
the ready-made or custom network and the job builds it at the dataset width
and height. `ClassifierTrainingThreadLimit` estimates how many worker copies
fit in memory. The job also limits workers by batch size and training picture
count. `TNeuralImageLoadingFit.FitLoading` runs with `StrictImageLoading`,
`HasResizing = false` and `MaxCropSize = 0`. The job keeps the library's
best-model file in the `.partial` folder. Its own
`OnAfterStep` reports batch, epoch and fraction and turns a cancel into
`ShouldQuit`, except from an epoch's last batch to its held-out result, so a
Stop never cuts a held-out pass; a `TNeuralFitCallback` (`OnEpochBegin`,
`OnEvaluate`) adds each epoch to the result, calls `SaveBestNetwork` when the
held-out accuracy is the best so far, and after the last epoch calls
`TWebUIJob.EndCancel`, so a late Stop leaves the job done. A failure after a
saved epoch (`FBestEpoch` > 0) sets `FEarlyEndReason` and goes on as a normal
end. The job writes `categories.json` before it trains. `SaveBestNetwork` writes
`classifier.nn.tmp` and `training.json.tmp`, flushes both, then renames the network and last
the record; the order tells a start which record belongs to the network after a
crash. `Publish` writes the final `training.json`, renames the folder and lists
it with `TWebUICheckpointCatalogue.AddTrainedEntry`
(an `added-models.json` item with a `trained_classifier` source; `AddUserEntry`
and it share `ListUserEntry`). When `Publish` fails, `KeepUnlisted` renames the
folder to `<folder>.kept`. An entry with such a source is
`IsTrainedByUser`: never downloaded, its files not deleted by `DELETE
/api/checkpoints/<id>`, and `TWebUICheckpointFeature.RemoveTrainedEntry`
deletes its folder when it is removed from the list. `LoadTrainedClassifier`
reads a folder back, `ReadTrainedClassifierFacts` its names and record
(whole numbers range-checked). A trained entry whose names or record
`ReadTrainedClassifierFacts` refuses is `unusable` with that reason:
`uwebuiclassify` registers `TrainedClassifierProblem` through
`RegisterWebUITrainedEntryProblem`, `DiskState` asks it once `classifier.nn`
has its size, and `LocalFileUnusableText` gives its sentence
(`TrainedEntryProblemText`). At start `RestoreClassifierFolders` lists the
trained folders `added-models.json` lacks (`TrainedClassifierItem` builds the
item, as for `Publish`) and those a crash cut off (`FinishPartialFolder` checks
the network and record of a `.partial` folder and renames it to `<folder>`),
renames a network it cannot list to `<folder>.kept`
and deletes only folders without a network. The selftest trains 2 epochs over HTTP on a 2-class colour dataset and
checks the refusals, the progress fields, the unrounded rate, the counted
held-out pictures, the refused dataset delete, the files, the listing, Stop
after one epoch, after the last and inside the first, rename, remove, and
starts with a missing, damaged, partly refused and unsavable list, and with
trainings cut off at each step of saving a network.

**Reusing layers**: `reuse_from` goes through `FindStart` and
`HasReusableLayers`. At its start the job's `TakeReused` builds the recorded
layers for the new class count, then copies each layer but the last two (class
layer and softmax) with `TNNetLayer.CopyWeights`; `TNNet.CopyWeights` would
copy the class layer too. `ReserveTrained` guards the source for both.

**Continuing a trained model (C12)**: `start_from` makes the HTTP thread look
the model up (`FindStart`: a trained classifier entry whose record
`ReadTrainedClassifierFacts` accepts and whose `classifier.nn` exists) and
compare both input dimensions and the ordered class names using `CanContinue`.
Both filters of `GET /api/classifier-training` use the same test.
At its start the job's `TakeStart` reserves the model as
`BeginCheckpointLoad` does (`Reserve` under `FilesLock`), takes its current
name, checks compatibility again, keeps its `training.json` (`FStartRecord`) and
loads its network with `LoadTrainedClassifierNetwork` in place of
`BuildClassifierNetwork`, then unreserves it. The fit gets
`InitialEpoch` = the model's `best_epoch` (`classifier.nn` holds that epoch's
network; `epochs_done` for a record without it) and `FitLoading(...,
InitialEpoch + epochs)`: the library starts its epoch counter
(`FCurrentEpoch`) there, so `OnEvaluate` numbers the new epochs on and
`CheckLearningRate` gives the rate the new settings give at that epoch; the
optimizer object is new. Progress counts the new epochs only;
`AllEpochsJSON` and `StretchesJSON` join the starting record's lists with the
new ones for the result and the record. Only the new `.partial` folder is
ever written. The selftest continues "Colour late stop" for 1 more epoch:
refusals, the two filters, the new model (epoch 2 numbered by the fit), its
record, the old folder's sizes and MD5 sums unchanged, its detail facts,
Classify with it, and its listing after the start was removed.

**Networks built by hand (`server/uwebuinetworks.pas`)**: `GET
/api/networks` gives the layer kinds, their settings, the limits and the
starting stacks (`NetworkVocabularyJSON`). `POST /api/networks/check`
reads a custom list with `ReadNetworkLayers` or selects `ReadyMadeLayerSpecs`
when the request omits `layers`. `ReadClassifierInputSize` accepts an
explicit width and height, otherwise it takes the uniform dataset size
or the 64 × 64 preview default. `CheckClassifierNetwork` runs on the HTTP
thread. `CheckLayerSizes` checks the entire stack against the weight and
buffer limits before `BuildClassifierNetwork` adds the RGB input layer at
the chosen dimensions, each listed layer through
`TNNet.AddLayer` with the library's own classes
(`TNNetConvolutionReLU`/`Linear`, `TNNetMaxPool`, `TNNetAvgPool`,
`TNNetMovingStdNormalization`, `TNNetChannelStdNormalization`, `TNNetDropout`,
`TNNetFullConnectReLU`/`Linear`) and the category layer
(`TNNetFullConnectLinear` + `TNNetSoftMax`, as `AddSimpleImageClassifier`
ends). It checks each layer's `Output` sizes and `CountWeights` against
the calculated values. `LayerReportJSON` includes bias counts in
`parameters`. `EstimatedClassifierBytes` estimates one trainable CPU copy
for the preview and the training worker limit. At most
`csWebUIMaxNetworkChecks` (2) builds run at once (a unit-wide
`TWebUIBodySlots`; more answer 429); the network is freed on every path. The
training route runs the same check before it submits, and the job builds
with the same routine. The selftest compares the reported sizes and weights
with the same layers built directly, the ready-made stack with
`AddSimpleImageClassifier` (structure string), the refusals and their
sentence, the time of a refused 6-billion-weight layer, and trains the
1-epoch "Colour late stop" classifier with a hand-built list that the
classify checks then load.

**Classify (`server/uwebuiclassify.pas`)**: `TWebUIClassifyFeature` serves
`POST /api/classify` for trained classifiers (task `classify`), a
`TWebUIImageSourceFeature` like Image Enlarge, Cut Out, Colorize, Blur Background and Find Objects. Its
`CheckRequest` refuses unknown fields and a missing `model` first, then the
base runs `FindGenerateEntry` (an entry whose record is bad is already
`unusable` there: `model_not_downloaded`), the new virtual `CheckOwnFields`
(here: `ReadTrainedClassifierFacts` on the HTTP thread for the category count,
`top` through `CheckAdvancedNumber`, put into the settings), and the source
(last: it takes the upload). The three picture-source features share their
job creation and load: each passes its job class to
`TWebUIImageSourceFeature.Create`, whose `CreateJob` calls the class's virtual
constructor `CreateForSource`; each job passes its checkpoint class (a
`TWebUIOwningCheckpoint`, the parent of `TWebUISessionCheckpoint`) and
overrides only `CreateSession(Local, OpenCL)`, and
`TWebUIImageSourceJob.LoadCheckpoint` adds the "Reading the model" phase, the
`ReportCompute` of the session, wraps the session
(`AdoptSession`) and frees it when the wrap fails. `TWebUIClassifyJob` is a
`TWebUIImageSourceJob` built with
`IsInputCompanion` false: `ReadSplitImageSource` moves the upload into the
output's own file name, so the picture is the output file and the answer is
its `info` (the page's result area and Recent list read outputs). The load
puts a `TWebUIImageClassifier` in the slot with a network from
`LoadTrainedClassifierNetwork`, dropout off, `SetTrainable(false)` and a
`TNeuralImageLoadingFit` configured from `held_out_pass`. `Classify`
resizes to the saved dimensions (`CopyResizing`), encodes RGB with
`RgbImgToNeuronalInput(csEncodeRGB)` and calls `ClassifyImage`. Only a
legacy `side: 64` record adds `ShrinkDatasetPicture` before this step.
The output keeps the original picture size in `info.width` and `info.height`
and the model size in `info.input_width` and `info.input_height`.
The job fails when an output is not a number, lists the top outputs highest first (equal ones in category order)
and writes them with `RoundedNumberJSON` of `uwebuihttp` (a
`TWebUIPlainNumber`, plain decimals instead of fpjson's `Str` form). The
details reply gets `limits` (`UploadedImageEntryLimitsJSON`) and `classifier`
(`ClassifierFactsJSON`, with `top_default`) through
`RegisterWebUIEntryDetail` of `uwebuicheckpoints`, the generalized registry
that `RegisterWebUIEntryLimits` now calls with the field `limits`. The
selftest reuses the classifier training checks' two trained networks: the
details, the refusals of its own fields and of the model (unknown field, no
model, unknown model, not a classifier, unknown upload, no picture, three bad
`top`, no record, no network), a red and a blue picture (top answer, order, sum 1,
default top capped at the category count), no second load, the other
classifier taking the slot, and the reload.

**Classify explanation (`server/uwebuiclassify.pas`)**: the
[explanation route](API.md#post-apiclassify-explanation) submits a
`TWebUIClassifyExplanationJob`. `TNNet.GradCAM` needs a backward pass, which
the inference-only network in the slot cannot run, so the job loads its own
copy on the CPU, prepares the picture with `PrepareClassifierInput` as Classify
does, and frees the copy when it ends.

**Classifier files (`server/uwebuiclassifierfiles.pas`)**: a trained
classifier [out as a ZIP](API.md#get-apiclassifiersmodel-idfile) and
[in again](API.md#post-apiclassifiers). Both run on the HTTP thread, one at a
time. The training job and the import share `MakePartialClassifierFolder`,
`TrainedClassifierItem` and `AddTrainedEntry`; the checks of an untrusted file
are in [`SECURITY.md`](SECURITY.md#saved-classifiers).

**Classifier check (`server/uwebuiclassifiercheck.pas`)**: the
[check route](API.md#post-apiclassifier-check) submits a
`TWebUIClassifierCheckJob`. It reserves the dataset in its constructor and
releases it once, in `Finished` or its destructor. The job lists the held-out
pictures with `ListPictures`, loads through `BeginCheckpointLoad` with
`CreateClassifierSession` and `csWebUIOpenCLEngineSettings`, as Classify does,
so both share the loaded `TWebUIImageClassifier`. It decodes one picture at a
time and takes its class from `BestCategoryPos`. `EndCancel(true)` runs before
the counts go into the result, so a stopped check publishes none.
