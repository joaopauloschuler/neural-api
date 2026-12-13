# Web UI

The browser user interface of the CAI Neural API: chat, speech, music and image
generation on this computer, without a login. `WebUIServer` (Pascal, in
`server/`) serves the browser files of `client/` and a JSON API; it listens on
127.0.0.1 by default, so only this computer can reach it.

| Folder | Holds |
| --- | --- |
| `server/` | `WebUIServer.lpr`, `.lpi` and its units (`uwebui*.pas`) |
| `client/` | `index.html`, `css/`, `js/`, vendored Bootstrap; see `DESIGN.md` |
| `checkpoints.json` | The model list the server offers (below) |

## Build

With Lazarus (binary in `bin/<cpu>-<os>/bin/WebUIServer`):

```bash
lazbuild webui/server/WebUIServer.lpi
```

With plain `fpc` (the line `scripts/BuildExamples.sh` uses; that script also
compiles this program, so CI checks the build):

```bash
fpc -B -Mobjfpc -Sh -O2 -Funeural -Fu<lazutils>/lib/x86_64-linux \
  -FU/tmp/webui-units -owebui/server/WebUIServer webui/server/WebUIServer.lpr
```

`<lazutils>` is the LazUtils folder of the Lazarus install
(`neural/neuralthread.pas` uses `UTF8Process`). The units in `webui/server/`
are found beside the `.lpr`. No LCL unit is used.

## Run

```bash
bin/x86_64-linux/bin/WebUIServer
# then open http://127.0.0.1:8090/
```

| Flag | Meaning |
| --- | --- |
| `--host ADDR` | Listen address. Default `127.0.0.1`. Any other address prints a warning at start: other computers can then use the program, and it has no login |
| `--port N` | Listen port. Default `8090` (ChatServer uses 8080) |
| `--checkpoint-dir DIR` | Checkpoint folder; calls `HubSetCacheDir`. Default: `HubGetCacheDir` (`NEURAL_API_HUB_CACHE`, else `$XDG_CACHE_HOME/neural-api/hub`, else `~/.cache/neural-api/hub`) |
| `--data-dir DIR` | Data folder. Default: `NEURAL_API_WEBUI_DATA`, else `$XDG_DATA_HOME/neural-api/webui`, else `~/.local/share/neural-api/webui` |
| `--client-dir DIR` | Browser files. Default: `webui/client` below the current folder, else below the executable's folder or one of its parents |
| `--catalogue FILE` | The model list (below). Default: `webui/checkpoints.json`, found like `--client-dir`. A malformed file stops the program at start with a sentence naming the entry and the field |
| `--debug-endpoints` | Enables `POST /api/debug/job` (below). Off by default |
| `--test-hub-endpoint URL` | Test hook: downloads go to this server instead of huggingface.co, and a URL file `https://host/path` becomes `URL/__url/host/path`. For UI checks against a local stand-in; never needed in normal use |
| `--selftest` | Offline checks (no checkpoint, no internet); prints `PASS`/`FAIL` lines, then `SELFTEST OK`; exit code 1 on a failure |
| `--help` | Usage |

Ctrl+C (SIGINT) or SIGTERM stops the program cleanly: the signal handler only
sets a stop flag; within 250 ms the accept loop ends, then every job is
cancelled, the server frees (waiting for its connection threads), and the job
threads stop. A second Ctrl+C ends the program at once. SIGPIPE is ignored, so
a browser that closes a connection mid-file cannot end the program.

### Request checks

Every request passes `CheckRequestAllowed` before routing. This is request
validation, not a login: anyone who can reach the port can use the UI.

| Check | Answer |
| --- | --- |
| `Host` is not `127.0.0.1:<port>`, `localhost:<port>`, `[::1]:<port>` or `<--host>:<port>` (stops DNS rebinding) | 403 |
| Body over 1 MiB (`Content-Length`; the body is not read) | 413 |
| Not GET/HEAD, and an `Origin` header whose `host:port` is not one of the above (`null` included) | 403 |
| Not GET/HEAD, a body, and a `Content-Type` that does not start with `application/json` | 415 |

A body-less POST (cancel) passes with no `Origin` or this page's `Origin`.
No CORS header is ever sent, so other sites' pages cannot read replies. The
1 MiB limit is applied in `TWebUIHTTPConnection.ReadRequestContent`, the
fphttpserver 3.2.2 hook the server reaches through `CreateConnection`.

### Data folder layout

| Path | Holds |
| --- | --- |
| `<data>/outputs/` | Generated files (WAV, PNG). The server creates it at start and serves it under `/files/` |

A job writes an output file as `<name>.tmp` and renames it to `<name>` when
the file is complete. `/files/` answers 404 for names ending in `.tmp` or
`.part`, so the browser never receives a half-written file.

## Endpoints

JSON replies are `application/json`. A known address asked with a method it
does not accept is 405 with an `Allow` header (`POST /api/system` → `Allow:
GET`); an unknown address is 404. Errors use the `neuralchathttp`
envelope `{"error": {"message": "...", "type": "invalid_request_error" | "server_error"}}`;
the message is two plain sentences (what happened, what to do next).
Times are milliseconds since 1970-01-01 UTC (`Date.now()` scale); `now_ms` is
the server clock, so the client measures elapsed time on the server's clock.

### Static files

| Request | Answer |
| --- | --- |
| `GET`/`HEAD /...` | File below the client folder; `/` and paths ending in `/` serve `index.html` |
| `GET`/`HEAD /files/...` | File below `<data>/outputs/` |

`Cache-Control: no-cache` and `Accept-Ranges: bytes`. Content types: html,
css, js, svg, png, jpg, wav, json, map, ico, txt; others
`application/octet-stream`. The server decodes percent-escapes once, then
answers 403 for a `..` segment, an absolute path, `\`, `:`, NUL, a malformed
escape, or a result outside the root folder; 404 for a missing file and for
`.tmp`/`.part` names. Symbolic links inside a root are followed.

One `Range: bytes=a-b`, `bytes=a-` or `bytes=-n` gets 206 with
`Content-Range: bytes a-b/size` (the browser's audio element seeks this way);
a range starting at or past the end is 416 with `Content-Range: bytes */size`.
Several ranges or a malformed one are ignored (200, whole file). fcl-web 3.2.2
keeps `Content-Length` in an Integer, so a reply body over 2 GiB is refused
with 500 and a sentence; a range below 2 GiB of a larger file still works.

fcl-web's `fpwebfile` is not used: it serves one root from a class variable,
answers only GET, plugs into the `httproute`/module framework instead of
`TFPHTTPServer.OnRequest`, and takes content types from a `mime.types` file.
`ServeStaticFile` in `server/uwebuihttp.pas` is the small replacement.

### `GET /api/system`

```json
{
  "program": "WebUIServer", "version": "0.1.0",
  "host": "127.0.0.1", "port": 8090,
  "checkpoint_dir": "/home/user/.cache/neural-api/hub",
  "data_dir": "/home/user/.local/share/neural-api/webui",
  "outputs_dir": "/home/user/.local/share/neural-api/webui/outputs",
  "cpu_threads": 8, "debug_endpoints": false,
  "started_ms": 1797200401000, "now_ms": 1797200497878,
  "process_rss_bytes": 5738496, "total_ram_bytes": 16654594048,
  "loaded_checkpoint": {"state": "empty", "id": null, "name": null}
}
```

`process_rss_bytes` and `total_ram_bytes` are `null` where `/proc` is missing
(not Linux). `loaded_checkpoint.state` is `empty`, `loading` (`id` set, `name`
null) or `loaded`. `started_ms` is when this run of the program started; the
client compares it to notice a restart (job ids then start at 1 again).

### `GET /api/jobs`

`{"now_ms": ..., "jobs": [job, ...]}`, newest first: queued, running and the
last 50 finished jobs. A job:

```json
{
  "id": 3, "kind": "music", "lane": "compute", "title": "Music · slow piano",
  "state": "running", "fraction": 0.42, "step": 12, "step_count": 28,
  "detail": "", "phases": ["Unloaded Qwen3 0.6B", "Loading MusicGen small"],
  "error": "", "cancel_requested": false, "queue_position": 0,
  "created_ms": 1797200497000, "started_ms": 1797200497100, "finished_ms": null,
  "result": {}
}
```

| Field | Meaning |
| --- | --- |
| `kind` | `download`, `load`, `chat`, `speech`, `music`, `image`, `debug`. The client shows `download` and `load` as themselves, every other kind as `generation` |
| `lane` | `compute` or `download` |
| `state` | `queued`, `running`, `done`, `failed`, `cancelled` |
| `fraction` | 0..1, or `null` when unknown |
| `step`, `step_count` | Step i of n; `step_count` 0 = the job counts no steps |
| `detail` | Short text: current file, "96 tokens" |
| `phases` | Append-only phase log, oldest first ("Unloaded X" always before the new load's lines); at most 200 lines |
| `queue_position` | 1 = next to start on its lane; 0 when not queued |
| `error` | Failure sentence when `failed` |
| `result` | Object the job fills, e.g. output file URLs under `/files/` |
| `bytes_done`, `bytes_total` | Bytes of a transfer (`ReportTransfer`); `null` for a job that reports none |
| `bytes_per_second`, `eta_seconds` | Rate over the last 8 s of the transfer, and the seconds left at that rate; `null` while the job is not running, in its first second, or reports no bytes |

### `GET /api/jobs/<id>`

`{"now_ms": ..., "job": job}`; 404 for an unknown id (`<id>` is decimal
digits only) or a job pruned from the history.

### `POST /api/jobs/<id>/cancel`

`{"now_ms": ..., "job": job}`. A queued job ends as `cancelled` at once; a
running job gets `cancel_requested`, its cancel target is called (first
request only), and it ends at its next check. A cancel that arrives before the
job finishes always ends it as `cancelled`, whatever `Execute` then does. 404
for an unknown id, 409 when the job has already finished.

### Model list (`webui/checkpoints.json`)

Read once at start (`TWebUICheckpointCatalogue.LoadFromFile`). An unknown
field is an error, so a typing mistake is not silently ignored; the top level
holds only `version` (must be 1) and `checkpoints`. Sizes are whole numbers of
bytes from 1 to 100 TB, `width` / `height` whole numbers from 16 to 8192, an
id is never `.` or `..`, and one source never lists the same file twice
(across `files`, `optional_files`, `weights`, `url_files`, the voices, and
`config.json` plus the weights layouts of `model_repo`).

```jsonc
{"version": 1, "checkpoints": [{
  "id": "qwen2.5-0.5b-instruct",          // a-z 0-9 . _ - ; the slot id too
  "name": "Qwen2.5 0.5B Instruct",
  "task": "chat",                          // chat | speech | music | image
  "family": "chat-engine",                 // which loader step 7..10 uses
  "description": "One plain sentence.",
  "recommended": true,                     // exactly one per task
  "size_bytes": 1000000000,                // download size
  "ram_bytes": 2500000000,                 // optional
  "licence": "CC-BY-NC: ...",              // optional; a short licence note
  "sources": [{
    "repo": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "main",
    "model_repo": true,      // config.json + optional tokenizer.json + the first
                             // of HubModelWeightLayouts (FetchModel's rule)
    "files": ["tokenizer.json"],              // required
    "optional_files": ["generation_config.json"],  // a 404 is skipped
    "weights": ["unet/diffusion_pytorch_model"],   // <stem>.safetensors.index.json
                             // with its shards, else <stem>.safetensors
    "url_files": [{"url": "https://...", "file": "misaki/us_gold.json"}]
                             // https only; a same-host redirect is followed
  }],
  "sources_from": "musicgen",   // instead of "sources": MusicGenSessionFiles
                                // (DefaultMusicGenRepos) at run time
  "voices": {"default": "af_heart", "ids": ["af_heart", "bf_emma"]},  // speech:
                                // voices/<id>.pt; the default is required
  "sizes": [{"name": "Square", "width": 512, "height": 512}],  // image, at most 3
  "defaults": {"steps": 25}     // free object, passed to the client
}]}
```

Files live where `neuralhfhub` puts them: `<checkpoint folder>/<repo>/<revision>/<file>`;
a URL file goes into the snapshot folder of its source. An entry is
`on_disk` when every required file, URL file and weights group is present
(a shard index counts only with all its shards), `partial` when some file is,
else `missing`. Names ending in `.part` never count.

### `GET /api/checkpoints`

```json
{"now_ms": ..., "folder": "/home/user/.cache/neural-api/hub",
 "folder_bytes": 5300000000, "free_bytes": 212000000000,
 "loaded_checkpoint": {"state": "empty", "id": null, "name": null},
 "checkpoints": [{"id": "...", "name": "...", "task": "chat", "family": "...",
   "description": "...", "recommended": true, "licence": null,
   "state": "downloading", "disk_state": "partial", "size_bytes": 1000000000,
   "ram_bytes": null, "bytes_on_disk": 170000000, "job_id": 12,
   "download_error": "", "folders": ["/home/.../Qwen/Qwen2.5-0.5B-Instruct/main"],
   "voices": [{"id": "af_heart", "name": "Heart", "accent": "American",
     "gender": "female", "on_disk": true}], "default_voice": "af_heart",
   "sizes": [...], "defaults": {...}}]}
```

`licence` is the catalogue's note or `null`; the client shows it nowhere yet.
`state`: `downloading` (a download job is queued or running; `job_id` names
it), else `loading` / `loaded` when the checkpoint slot holds this id, else
`disk_state` (`missing`, `partial`, `on_disk`). `download_error` is the
sentence of the last failed download, cleared by the next one. `voices` and
`default_voice` appear on speech entries, `sizes` on image entries.

### `POST /api/checkpoints/<id>/download`

`{"now_ms", "job", "checkpoint"}`. Starts a `download` job on the download
lane, titled "Download <name>"; while one runs for the entry, the same job is
returned. Files come one by one through one `THubFetcher` (a file in the
cache is not fetched again, so a new download resumes after the files a
cancelled or failed one finished); optional files that answer 404 are skipped.
Progress: `fraction` over the entry's bytes (it never goes back), `detail`
"File i of n: <name>", and the `bytes_*` / `eta_seconds` fields. The speed is
measured over the last 8 s up to now, so it falls while the transfer stalls;
the ETA divides max(`size_bytes`, finished bytes + size of the current file)
minus the bytes done by it. Cancel through
`POST /api/jobs/<id>/cancel` (`SetCancelTarget(@Fetcher.Cancel)`); the file in
transfer is dropped, finished files stay. A failure is a two-sentence `error`
(missing file, no weights in any layout tried, refused token, server error,
connection, disk full), chosen from the class and `Status` of the
`neuralhfhub` exception (`EHubError.Status`: the HTTP status, 0 when nothing
answered; `EHubNoWeights`, `EHubDiskError`), never from its message text. Before it starts, the
job fails when the free space is below the bytes still missing. 404 for an
unknown id.

### `DELETE /api/checkpoints/<id>`

`{"now_ms", "freed_bytes", "checkpoint"}`. 409 with a sentence while the entry
is downloading, reserved by a load (`BeginCheckpointLoad`), loading or loaded
(the client unloads first through `/api/unload`). Deletes the entry's files
and leftover `.part` files, except files that another entry on disk, partly on
disk or downloading also lists, then the folders that became empty, except
folders that hold or will hold such a file. When any file of the entry lies
outside the checkpoint folder or behind a symbolic link inside it, nothing is
deleted and the answer is 409 with a sentence that names the link or path.
404 for an unknown id. The server expands the checkpoint folder to an
absolute path at start, so these comparisons hold for a relative
`--checkpoint-dir`.

### `POST /api/unload`

`{"now_ms", "job"}`: a compute-lane job (`kind` `load`, "Free memory") that
empties the checkpoint slot.

### `POST /api/debug/job` (only with `--debug-endpoints`)

Body (all optional): `{"lane": "compute" | "download", "seconds": 5,
"fail": false, "indeterminate": false, "title": "..."}`. Creates a fake job
that counts 100 ms ticks for `seconds` (at most 600) and can be cancelled. On
the compute lane it reports steps, on the download lane a fraction and a file
name; `indeterminate` reports neither; `fail` raises halfway. Reply
`{"now_ms": ..., "job": job}`. Meant for manual and automated UI checks.

## Threading model

1. fcl-web runs every HTTP connection on its own thread (`Threaded := true`).
2. HTTP threads only read the route table, submit jobs, request cancels and read JSON snapshots.
3. One compute worker thread runs compute jobs (load, chat, speech, music, image) strictly one at a time.
4. That compute thread alone touches `TWebUICheckpointSlot`: at most one checkpoint in memory; `EnsureLoaded` unloads the previous one first. `EnsureLoaded`, `Unload` and `Current` raise `EWebUIWrongThread` on any other thread; only the slot's destructor (run after the workers are joined) skips the check.
5. One download worker thread runs download jobs, beside the compute job.

## Extending the server (steps 6 to 10)

**A job**: subclass `TWebUIJob` (`server/uwebuijobs.pas`) and override `Execute`.

```pascal
type
  TMusicJob = class(TWebUIJob)
  protected
    procedure Execute(); override;   // runs on the compute lane
  end;

procedure TMusicJob.Execute();
var
  Session: TMusicCheckpoint;
begin
  Session := TMusicCheckpoint(Slot.EnsureLoaded(Self, 'musicgen-small', @BuildMusicGen));
  for StepIndex := 1 to StepCount do
  begin
    CheckCancelled();                          // raises EWebUIJobCancelled
    ReportProgress(StepIndex / StepCount, StepIndex, StepCount, '');
  end;
  SetResultValue('url', TJSONString.Create('/files/music/clip-3.wav'));
end;

JobId := Handler.JobSystem.Submit(TMusicJob.Create('music', 'Music · ' + Prompt, wjlCompute));
```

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
only after the job finished: a step 7 HTTP thread that serves its job's reply
MUST use it (or the same loop), never return while its job still runs.

**Holding a job**: `Handler.JobSystem.SubmitHeld(Job)` submits it and returns
it with one extra reference for the caller; `Release` it when done. `Submit`
returns only the id (the lane may finish and prune the job at once).
`FindById` also adds a reference.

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
  Handler.AddRoute('GET', '/api/checkpoints', @HandleList);
  Handler.AddRoute('POST', '/api/checkpoints/', @HandleAction);  // <id>/download
end;
```

**Catalogue to folders (steps 7 to 10)**: the lpr owns one
`TWebUICheckpointCatalogue` (`server/uwebuicheckpoints.pas`) and passes it to
the features. A compute job MUST load a catalogue checkpoint through
`BeginCheckpointLoad`, never through `ResolveLocal` and `EnsureLoaded` on
their own: under `Catalogue.FilesLock` it reserves the id (a DELETE of it
answers 409 until the load ends), then resolves the folders, then calls
`Slot.EnsureLoaded` with the loader. The slot id is the catalogue id.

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
    Handler.JobSystem.CheckpointSlot, CheckpointId, @Feature.BuildChat));
  ...
end;
```

Helpers for handlers: `SendJSON`, `SendError`, `ParseJSONObjectBody`
(`neuralchathttp`; ChatServer parses its bodies with the same function),
`ParseRequestObject`, `SendJSONWithTime`, `SendMethodNotAllowed`,
`ServeStaticFile`.

**Chat (step 7)**: the web UI handler owns a `TChatHTTPHandler` instead of
descending from it. `TChatHTTPHandler` keeps the state of one SSE stream in
its fields and drives the single KV-cache session of its engine, so it serves
one request at a time, while the web UI handler serves many threads at once
and must work with no chat checkpoint loaded. Step 7 registers `/v1/` routes
whose handler submits a compute job that calls
`ChatHandler.RouteRequest(ARequest, AResponse)` and then waits with
`WaitUntilFinishedForever`: the compute lane is the one lock, and the engine
runs on the compute thread that owns it. The HTTP thread must not return
before the job finished, because the job writes into that thread's response.

## Browser side

`client/js/webui.js` is a plain script (no modules, no build step) that
defines `window.webui`, like `webui-shell.js`. Screen scripts are plain
scripts loaded after it.

| Name | Does |
| --- | --- |
| `webui.api.get(path, options)`, `.post(path, body, options)`, `.del(path, options)` | JSON request; every POST and DELETE carries `Content-Type: application/json`. Resolves the reply, rejects with `webui.ApiError` `{status, message, isConnectionError}` (`status` 0 = no answer, a cut-off answer, or no answer within `options.timeoutMs`, default 10 s; `0` = no timeout, for a request that waits on a job) |
| `webui.jobs` | Jobs store: polls `GET /api/jobs` each second while a job is queued or running, every 4 s otherwise; no polling while the tab is hidden, an immediate refresh when it shows again. `subscribe(fn(store, changes))`, `refresh()`, `cancel(id)`, `find(id)`, `active()`, `recent()`, `serverNow()` |
| `webui.onSystem(fn)`, `webui.system`, `webui.refreshSystem()` | Last `GET /api/system` (polled every 5 s, one request at a time). A new `started_ms` (the program restarted) clears the "cleared from the panel" job ids |
| `webui.connection.subscribe(fn(isLost))` | `#connection-lost` shows while requests fail and hides at the next answer |
| `webui.setScreenState(name, state)` | Sets `data-screen-state` on `#screen-<name>` |
| `webui.cloneTemplate(id)`, `webui.cloneTemplateElements(id)` | Copy of a `<template>`'s first element / all elements |
| `webui.field(root, name)`, `webui.fillFields(root, {name: text})` | Find and fill `data-field` parts; text that did not change is not set again, so a `role="alert"` part is not read out again |
| `webui.setTextIfChanged(element, text)` | The same rule for one element |
| `webui.setDisabledReason(button, key, textOrNull)` | The only way to disable a submit button. Each caller uses its own `key` (the checkpoint panel uses `checkpoint`); the button is disabled while any key has a reason, and the first reason set shows in the element its `aria-describedby` names. `null` clears the caller's reason. A button that is `disabled` in `index.html` stays so until the first call |
| `webui.setProgress(element, fraction)` | Progress bar; `null` = indeterminate |
| `webui.confirm({title, text, acceptLabel})` | Shared confirm dialog; resolves `true` on accept |
| `webui.announce(text)` | Sentence for `#job-announcer` |
| `webui.formatBytes`, `formatBytesOf`, `formatClock`, `formatDuration`, `formatEta`, `formatPercent`, `estimateSecondsLeft` | Text as `DESIGN.md` words it |
| `webui.jobProgressText(job)`, `jobElapsedText(job)`, `jobEtaText(job)`, `jobDisplayKind(job)` | Job texts used by the panel |

`client/js/checkpoints.js` (loaded after `webui.js`) adds:

| Name | Does |
| --- | --- |
| `webui.checkpoints.fetch()` | `GET /api/checkpoints`; also runs when a download or load job starts or ends, when the slot changes in `GET /api/system`, and when the connection comes back |
| `.entries`, `.reply`, `.find(id)`, `.byTask(task)`, `.recommended(task)`, `.onDisk(task)` | The last list; `onDisk` = `disk_state` `on_disk` (loaded ones included) |
| `.download(id)`, `.cancelDownload(id)`, `.remove(id)` | Start / cancel the download job; delete (unloads first when the entry is in memory). A failed request's sentence goes to `.errorText(entry)` |
| `.progress(entry)` | `{fraction, bytesDone, bytesTotal, etaSeconds, file}` from the download job in `webui.jobs` |
| `.selected(task)`, `.select(task, id)` | The model the task uses, among those on disk: the remembered choice (`localStorage` key `webui.checkpoint.<task>`), else the recommended one, else the first; `null` when none |
| `.availability(task)` | `{state: 'ready' \| 'downloading' \| 'missing', entry}` |
| `.subscribe(fn(store))` | Runs after every change, and on every jobs poll while a download runs |

It renders the Models screen, the Home tiles, `#chat-checkpoint-select` and
`#image-checkpoint-select` (hidden below two models on disk), and one panel
per task screen in `#<screen>-checkpoint-panel`. The panel sets
`data-screen-state` to `missing`, `downloading` or `ready` (it leaves `loading`
and `generating` to the screen's job), disables the submit button with a
reason while no model is on disk through `webui.setDisabledReason(button,
'checkpoint', text)` (so it never enables a button another script disabled),
and fires a `webui:checkpoint`
event (`detail` = the availability) on the screen element after each render.

Listeners (jobs, system, connection) run inside `try`/`catch`: one that throws
is logged to the console and the others and the polling go on.

`webui.js` draws the job indicator, the jobs panel, `#job-announcer` and the
status line by itself. They do not show `phases`; the screens of later steps
that show a job's phases read them from the job. The `data-example` content of those global parts is
gone from `index.html`; the per-screen examples stay for the steps that wire
those screens.
