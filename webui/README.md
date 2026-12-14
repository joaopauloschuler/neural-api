# Web UI

A browser interface for chat, speech, music and images that runs on this
computer, without a login.

## Quick start

1. Build: `lazbuild webui/server/WebUIServer.lpi` (from the repository folder).
2. Run: `bin/x86_64-linux/bin/WebUIServer`; it prints `Ready: open
   http://127.0.0.1:8090/ ...` once it listens.
3. Open http://127.0.0.1:8090/ in a browser, choose a task, press Download for
   its model once, then use it.

### Windows

- The same `lazbuild` line builds `bin\x86_64-win64\bin\WebUIServer.exe`.
- Model downloads use HTTPS. FPC 3.2.2 loads only the OpenSSL 1.1 libraries,
  so put the x64 `libssl-1_1-x64.dll` and `libcrypto-1_1-x64.dll` next to the
  exe or in a folder on `PATH`.
- The RAM figures are not shown on Windows.
- Ctrl+C asks the server to stop cleanly; a second Ctrl+C ends it at once.
- `WebUIServer --selftest` reports some checks as `SKIP` on Windows (symbolic
  links, `chmod`, RAM figures); a SKIP line is neither a pass nor a failure.
- The Windows build was cross compiled from Linux, but it has not been run on
  Windows yet.

## Words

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
| `client/` | `index.html`, `css/`, `js/`, vendored Bootstrap, marked, DOMPurify and highlight.js; see `DESIGN.md` |
| `catalogue/` | The model list the server offers: `<task>/<group>.json` (below) |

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
# Ready: open http://127.0.0.1:8090/ in a browser (Ctrl+C stops)
```

The `Ready` line comes only once the port is bound. When another program uses
the port, the program stops with a sentence that says so and suggests
`--port` with the next number.

| Flag | Meaning |
| --- | --- |
| `--host ADDR` | Listen address. Default `127.0.0.1`. Any other address prints a warning at start: other computers can then use the program, and it has no login |
| `--port N` | Listen port. Default `8090` (ChatServer uses 8080) |
| `--checkpoint-dir DIR` | Checkpoint folder; calls `HubSetCacheDir`. Default: `HubGetCacheDir` (`NEURAL_API_HUB_CACHE`, else `$XDG_CACHE_HOME/neural-api/hub`, else `~/.cache/neural-api/hub`) |
| `--data-dir DIR` | Folder for the results (settings live in the browser). Default: `NEURAL_API_WEBUI_DATA`, else `$XDG_DATA_HOME/neural-api/webui`, else `~/.local/share/neural-api/webui` |
| `--client-dir DIR` | Browser files. Default: `webui/client` below the current folder, else below the executable's folder or one of its parents |
| `--catalogue PATH` | The model list (below): a catalogue folder, or one catalogue file of version 1. Default: the folder `webui/catalogue`, found like `--client-dir`. A malformed file stops the program at start with a sentence naming the file, the entry and the field |
| `--debug-endpoints` | Enables `POST /api/debug/job` (below). Off by default |
| `--test-hub-endpoint URL` | Test hook: downloads go to this server instead of huggingface.co, and a URL file `https://host/path` becomes `URL/__url/host/path`. For UI checks against a local stand-in; never needed in normal use |
| `--int4`, `--int8`, `--fp32` | Engine setting `precision`: weight storage of every chat model the program loads. Default `--int4` (ChatServer's default is `--int8`) |
| `--kv-int8`, `--kv-fp32` | KV cache storage of chat models. Default: int8, fp32 when the precision is fp32 |
| `--ctx N` | Chat context length in tokens. Default: the model's, at most 32768 |
| `--max-threads N` | CPU threads of a chat reply. Default: all |
| `--gpu`, `--cpu` | Engine setting `use_graphics_card`: OpenCL offload of chat models, of the music model (T5 encoder and MusicGen decoder) and of the image models (Stable Diffusion: the networks built after `EnableOpenCL`; Qwen-Image 2.1: the transformer step pass and the VAE decode) on or off. Default on. A program built without OpenCL, or a load that finds no usable device, uses the CPU (a phase line says so) and never fails for it |
| `--prefill-window N` | Engine setting `prefill_window`: chat prompt tokens per prefill forward (below). 0, or 2 to 256. Default 16 |
| `--prefill-tail-window T` | Engine setting `prefill_tail_window`: 0 (automatic), 1 (no tail twin), or 2 to N-1. Default 0 |
| `--gpu-platform N`, `--gpu-device N` | OpenCL platform and device. Default 0 and 0 |
| `--test-chat-token-delay MS` | Test hook: every chat token and every prompt window waits MS milliseconds (0 to 10000), so Stop and Cancel can be checked on a tiny test model. Default 0 |
| `--test-step-delay MS` | Test hook: a speech, music or image job waits MS milliseconds (0 to 10000) after each generation step, before each network the music session reads, and twice while it loads its checkpoint, so the loading panel, progress and Stop can be checked on a tiny test model. Default 0 |
| `--test-music-frame-rate N` | Test hook: a music job decodes N EnCodec frames (1 to 100) per second of the length asked instead of the codec's frame rate, so the pico MusicGen fixtures (64 positions) stand in for MusicGen in UI checks. Default: off |
| `--selftest` | Offline checks (no checkpoint, no internet; `server/uwebuiselftest.pas`); prints `PASS`/`FAIL`/`SKIP` lines (SKIP: a check this platform cannot run), then `SELFTEST OK`; exit code 1 on a failure |
| `--help` | Usage |

The other chat flags of ChatServer (`--ctx`, `--max-threads`, `--kv-*`, ...)
are parsed by `ParseChatServerArgs` too and are kept in
`TWebUIOptions.ChatArgs`; every chat load parses them again with the engine
settings in force (`WebUIChatLaunchOptions`).

### Engine settings

Four settings can be changed from the page (Chat settings, section "Speed
and memory"; the Music and Image screens open the same section through the
link "Speed and memory settings"): `precision`, `use_graphics_card`,
`prefill_window` and `prefill_tail_window`. `server/uwebuisettings.pas`
(`TWebUIEngineSettings`) holds them.

**Start value**: a flag, else `<data>/engine-settings.json`, else the
default (int4, graphics card on, 16, 0). A change from the page wins over a
flag for the rest of the run and is saved; the next start uses the flag
again. A file that is not JSON, has a version other than 1, an unknown field
or a value outside its own range is ignored as a whole, with one `Warning:` line at
start; the next change from the page writes it again. A tail window that
does not fit the window in force at start goes back to 0. The file holds
only the settings changed on the page: changing the window does not save
the tail window a flag gave, and the reverse; a tail or window kept in the
file from an earlier change that no longer fits is left out.

**What they mean** (read from `neural/neuralchatengine.pas`):

- `prefill_window` N: the engine reads the prompt N tokens per forward pass
  on a width-N "twin" network that borrows the loaded weights (its own
  activations, a second KV cache and a state copy cost memory); a family
  that cannot borrow weights builds a full second copy instead. 0 = one
  token per forward, no twin. 1 is not allowed. The value 16 is passed as
  the engine's default (not typed), so it turns itself off without an error
  when the context is 16 tokens or less or the family would need a full
  second copy. Any other value is typed: on a family that cannot borrow the
  weights the engine builds the full second copy (the checkpoint is read
  twice and its weights are held twice; a notice says so, and there is no
  tail twin), and a window that is not below the context stops the load. The
  chat job then says "<name> could not be loaded with the Prefill window
  under Speed and memory (<engine sentence>). Choose a smaller Prefill
  window there, or use the defaults, then try again." (it recognises the
  engine's sentence by its leading `--prefill-`).
- `prefill_tail_window` T: a second twin of width T reads what the width-N
  windows leave over; fewer than T tokens left go one at a time. 0 =
  automatic (16 when that is below N, else none: with N=16 there is no tail
  twin), 1 = none, otherwise 2 to N-1. With N=0 only 0 and 1 are allowed.
- `precision`: weights of the chat model stored as int4, int8 or fp32. The
  music and image models keep their own, set by the family's pipeline class
  for every catalogue entry of that family: the Stable Diffusion family runs
  an int8 UNet and text encoder, the Qwen-Image family an int4 transformer
  and an int8 text encoder, and both run the image decoder in fp32; MusicGen
  runs fp32.
- `use_graphics_card`: OpenCL for chat, music and image.

**When they apply**: all four are read when a chat model loads; only
`use_graphics_card` when a music or image model loads; speech uses none. A
change is accepted at once, also while a job runs: the running job keeps the
settings it started with, and the next job that needs the model in memory
unloads it and loads it again with the new settings through the usual
`Unloaded <name>`, `Loading <name>` phases (`TWebUICheckpointSlot` keeps the
settings each checkpoint was built with). A job reads the settings when it
starts on the compute thread, never while another job runs.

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
| A `Content-Length` that is not 1 to 18 plain digits (`$10`, `+16`, `0x10`, 19 or more digits) | 400 `invalid_content_length` |
| `Content-Length` over the route's limit (1 MiB; 32 MiB for `POST /api/uploads`); the body is not read | 413, `error.code` `request_too_large` |
| A binary route (`POST /api/uploads`) without `Content-Length`, or with a `Transfer-Encoding` | 411 `length_required` |
| Not GET/HEAD, and an `Origin` header whose `host:port` is not one of the above (`null` included) | 403 |
| Not GET/HEAD, a body, and a `Content-Type` that does not start with one of the route's types (`application/json`; for uploads `application/octet-stream` or `image/`) | 415 |
| The route's transfer slots are all taken (uploads: one at a time) | 429 `busy` |
| The body stopped before its `Content-Length` (the peer ended the stream) | 400 `body_incomplete`; the body is dropped |
| No byte for `csWebUIReceiveTimeoutMs` (30 s) while the body is read, or the whole body not in the route's time (30 s for JSON, 120 s for uploads) | 408 `request_timeout`; the body is dropped |

A body-less POST (cancel) passes with no `Origin` or this page's `Origin`.
No CORS header is ever sent, so other sites' pages cannot read replies.

**Body rule per route.** Each route has a `TWebUIBodyRule`
(`server/uwebuihttp.pas`): the largest body, the time it may take to arrive,
the accepted content types, whether the body is binary, optional
`TWebUIBodySlots` (how many bodies of the route may be in transfer at once)
and the sentences of its refusals. `AddRoute` without a rule gives
`WebUIJSONBodyRule()`, the 1 MiB JSON rule every route had before; a route
for another kind of body passes its own rule (see `TWebUIUploadsFeature`).
The checks run in `TWebUIHTTPConnection.ReadRequestContent`, the fphttpserver
3.2.2 hook the server reaches through `CreateConnection`, after the request
line and headers and before the body is read.

**Content-Length.** fcl-web reads it with `StrToIntDef` into 32 bits, which
takes `$10`, `+16`, `0x10` and leading zeros, and reads a value above 2^31 as
0 (no body). The server takes only 1 to 18 plain digits (else 400 before
anything is read) and checks the larger of its own reading and fcl-web's
against the limit and the content type, so no length both parsers read
differently reaches the body read.

**A refused request's body.** One whose length both parsers agree on and at
most `csWebUIMaxDiscardedBodyBytes` (1 MiB) is read and dropped before the
refusal (403, 415, 429) is sent, so a browser that is still sending receives
the sentence. A larger one is not read: fcl-web answers one request per
connection and closes it, and a browser may then report a reset connection
instead of the 413 or 429. The page should check the size and type before it
sends and send one image at a time.

**Time limits.** Every connection's socket gets a receive timeout
(`SO_RCVTIMEO`, `csWebUIReceiveTimeoutMs`, 30 s; never a send timeout, so
streamed replies such as chat's server-sent events and long `/files/`
downloads have no limit: fcl-web never reads after the request). The
request line and headers must arrive within `csWebUIRequestHeadTimeMs`
(30 s), a body within the rule's `MaxBodyMs`: `TWebUISocketHandler` (the
server's `GetSocketHandler`) fails a read once that deadline has passed. So a
stalled or trickling client frees its thread and the upload slot. 30 s
without a byte does not happen while a browser is sending. The selftest sets
shorter limits (`TWebUIHTTPServer.ReceiveTimeoutMs`,
`TWebUIUploadsFeature.BodyTimeMs`).

What else fcl-web 3.2.2 does not do, and what follows from it:

1. It has no chunked transfer: a chunked body is never read. A binary route
   answers 411; a JSON route keeps today's behaviour (no length, no body).
2. It reads a body by its `Content-Length` only, stops when the peer ends the
   stream, and keeps the unread rest as unset bytes without an error. The
   server's socket handler notes the end of the stream; such a body is
   dropped and answered 400 `body_incomplete`, so nothing of it is stored.

**Chat attachments.** `POST /v1/chat/completions`
keeps the 1 MiB JSON rule: its base64 attachments must fit in it, so an
image or audio attachment can be at most about 750 KB.

Every response, refusals included, carries `csWebUISecurityHeaders`
(`server/uwebuihttp.pas`):

| Header | Value |
| --- | --- |
| `X-Frame-Options` | `DENY` |
| `X-Content-Type-Options` | `nosniff` |
| `Referrer-Policy` | `no-referrer` |
| `Content-Security-Policy` | `default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self'; connect-src 'self'; frame-ancestors 'none'` |

`'unsafe-inline'` styles are needed for the `style="width: ..."` of the
progress bars that `webui.setProgress` sets; `data:` images for Bootstrap's
icons in its CSS (select arrows, check marks, close buttons). A request that
raises an exception answers 500 with "The program could not do this. Try
again; if it keeps failing, restart the program."; the class and message go
to stdout.

### Data folder layout

| Path | Holds |
| --- | --- |
| `<data>/outputs/` | Generated files. The server creates it at start and serves it under `/files/` |
| `<data>/outputs/<kind>/<id>.<ext>` | One output of kind `speech` (`.wav`), `music` (`.wav`), `image` (`.png`) or `upscale` (`.png`, with its input `<id>.input.png`) |
| `<data>/outputs/<kind>/<id>.json` | Its sidecar: settings, checkpoint, time, size and the numbers the client shows |
| `<data>/engine-settings.json` | The engine settings chosen on the page (above): `{"version": 1, "precision": "int8", "prefill_window": 32, "prefill_tail_window": 8}`, only the settings the page changed. Written to `engine-settings.json.tmp`, then renamed over the old file |
| `<data>/added-models.json` | The chat models the user added from Hugging Face (see "Models the user adds"), written the same way (`WriteFileReplacing` of `server/uwebuisettings.pas`) |
| `<data>/uploads/<id>.png` | An image the page sent (`POST /api/uploads`), stored as an 8-bit RGB or RGBA PNG this server wrote. Never under `outputs/`, so `/files/` never serves it |

`TWebUIOutputStore` (`server/uwebuioutputs.pas`) owns this folder. An id is
`yyyymmdd-hhnnss-zzz` of the local time, with `-2`, `-3`, ... on a clash
(only `a-z`, `0-9`, `-`; at most 64 characters). A job writes
`<id>.<ext>.tmp`; publishing writes `<id>.json.tmp`, renames the file to
`<id>.<ext>`, then the sidecar to `<id>.json`, so a listed output always has
its file. `/files/` answers 404 for names ending in `.tmp` or `.part`, so the
browser never receives a half-written file. A job that fails or is cancelled
deletes its `.tmp` files. At start the server deletes every `*.tmp` left in
the kind folders, then every file whose id has no `<id>.json` (the program
stopped between the two renames), and prints how many.

**Cap**: at most 200 outputs per kind (`csWebUIMaxOutputsPerKind`); the
server never refuses to generate. Each publish deletes the oldest outputs of
that kind beyond 200 (file and sidecar), but never the output it publishes
(a clock that stepped back can sort it last). The Speak screen says so under
its list. Delete keeps nothing else: there is no recycle bin.

**Write errors**: an `EStreamError` or `EInOutError` while the job writes its
file or while it publishes ends the job with "The output could not be written
to <folder>. Free some disk space or check the folder's rights, then try
again." `GenerateFailureText` is only for errors of the model.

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
answers 403 for a `..` segment, a segment ending in `.` or a space, a device
name such as `CON`, `NUL`, `COM1` or `LPT1` (any case, any extension), an
absolute path, `\`, `:`, NUL, a malformed escape, or a result outside the root
folder (on every platform: Windows reads these names as other files); 404 for
a missing file and for `.tmp`/`.part` names. Symbolic links inside a root are
followed.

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
  "loaded_checkpoint": {"state": "empty", "id": null, "name": null},
  "catalogue_version": "3f0c2a9e5b1d7c44"
}
```

`catalogue_version` is the one of `GET /api/catalogue` (a feature adds its
fields through `TWebUIFeature.AddSystemFields`).
`process_rss_bytes` and `total_ram_bytes` are `null` where `/proc` is missing
(not Linux). `loaded_checkpoint.state` is `empty`, `loading` (`id` set, `name`
null) or `loaded`. `started_ms` is when this run of the program started; the
client compares it to notice a restart (job ids then start at 1 again).

### `GET /api/settings`, `POST /api/settings`

```json
{
  "settings": {
    "precision": {"value": "int4", "default": "int4", "allowed": ["int4", "int8", "fp32"], "flag": null},
    "use_graphics_card": {"value": true, "default": true, "allowed": [true, false], "flag": "--cpu"},
    "prefill_window": {"value": 16, "default": 16, "min": 0, "max": 256, "flag": null},
    "prefill_tail_window": {"value": 0, "default": 0, "min": 0, "max": 15, "flag": null}
  },
  "graphics_card": {"state": "not_checked", "built_with_opencl": true, "detail": null},
  "settings_file": "/home/user/.local/share/neural-api/webui/engine-settings.json",
  "reload_pending": false, "loaded_checkpoint": null, "now_ms": 1797200497878
}
```

`flag` is the start-up flag that gave the start value (null: none). The
tail window's `max` is the window minus 1 (1 when the window is 2 or less);
1 is also refused for `prefill_window`. `graphics_card.state` is `off` (the
setting is off), `not_built` (built without OpenCL; the CPU is used),
`not_checked` (no load asked for OpenCL yet: a GET never loads OpenCL),
`in_use` (`detail`: "OpenCL on <platform> / <device>" or the music or image
session's description) or `unusable` (the last load found no usable device
and used the CPU; `detail` says why). A program built without OpenCL
reports `not_built` whatever the setting. `reload_pending` is true when the
checkpoint in memory (or loading), `loaded_checkpoint`, was built with other
values of the settings it uses than the ones this reply shows.

`POST /api/settings` takes any of the four fields, checks all of them
together, applies them and answers like GET. An unknown field (400
`unknown_setting`), a value of the wrong type (400 `setting_invalid`) or out
of range (400 `setting_out_of_range`) changes nothing; the sentence names the
setting with its label on the page and the allowed values ("Prefill window
must be 0 or a whole number from 2 to 256."), since the page shows it inside
Speed and memory. When the
file cannot be written the new values are in force anyway and the reply is
500 `settings_not_saved`. A change while a job runs is accepted (see "When
they apply" above).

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
| `kind` | `download`, `load`, `unload`, `chat`, `speech`, `music`, `image`, `debug`. The client shows `download` and `load` as themselves, `unload` as `load`, every other kind as `generation` |
| `lane` | `compute` or `download` |
| `state` | `queued`, `running`, `done`, `failed`, `cancelled` |
| `fraction` | 0..1, or `null` when unknown |
| `step`, `step_count` | Step i of n; `step_count` 0 = the job counts no steps |
| `detail` | Short text: current file, "96 tokens" |
| `phases` | Append-only phase log, oldest first ("Unloaded X" always before the new load's lines); at most 200 lines |
| `queue_position` | 1 = next to start on its lane; 0 when not queued |
| `error` | Failure sentence when `failed` |
| `result` | Object the job fills: `output` (the published file), `checkpoint`, `stage` (`loading` / `generating`) of generation and chat jobs, `request_id` of a chat job whose request named one |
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
for an unknown id, 409 when the job has already finished. The page shows
the jobs as "Activity" and never uses the word "job".

### Model list (`webui/catalogue`)

Read once at start (`TWebUICheckpointCatalogue.LoadFromPath`); the chat
models the user adds come after it (see "Models the user adds"). The folder
holds one file per model **group** (one model in several sizes):
`webui/catalogue/<task>/<group>.json`. Each size is a **variant**, which is
one catalogue entry with its own `id`. The task folders are `chat`, `speech`,
`music`, `image` and `upscale`; another folder, or a `.json` file outside a
task folder, is an error. Ignored: names that start with `.` (`.git`, `.DS_Store`, the
`._x.json` and `.#x.json` files of macOS and Emacs), `__MACOSX`, and files
not ending in `.json`. Letter case does not matter in task folder names and
between `group` and its file name (`Chat/Qwen3.json` holds group `qwen3`),
on Linux as on Windows; two folders of one task (`chat` and `Chat`) are an
error.

```jsonc
{"version": 2,                       // 2 = one group per file
 "group": "qwen2.5-instruct",        // the file name without .json; a-z 0-9 . _ -
 "name": "Qwen2.5 Instruct",         // the group's display name
 "maker": "Qwen",                    // who made the model, in plain words
 "task": "chat",                     // the name of the file's folder
 "family": "chat-engine",
 "description": "...",               // optional here: each variant may give its own
 "licence_kind": "open",             // open | non-commercial | research | other
 "variants": [
   {"id": "qwen2.5-0.5b-instruct", "variant": "0.5B",
    "name": "Qwen2.5 0.5B Instruct", "recommended": true,
    "size_bytes": 995137675, "ram_bytes": 2500000000, "sources": [...]},
   {"id": "qwen2.5-3b-instruct", "variant": "3B", "name": "Qwen2.5 3B Instruct",
    "size_bytes": 6179002426,
    "licence": "Licence: research and non-commercial use only (Qwen Research).",
    "licence_kind": "non-commercial", "sources": [...]}]}
```

`version`, `group`, `name`, `maker`, `task` and `family` belong to the group
only. `id`, `variant` (optional; absent when the group has one unnamed
size), `name`, `recommended`, `size_bytes` and `ram_bytes` belong to a variant
only. Every other field of an entry (`description`, `licence`,
`licence_kind`, `ram_bytes_is_lower_bound`, `sources`, `sources_from`,
`voices`, `sizes`, `defaults`) may stand on the group, the variant or both: a
variant's field replaces the group's (a variant's `sources` or
`sources_from` replaces both of the group's). After that each variant must
have `description` and `licence_kind`.

Rules over every file: an unknown field is an error naming the file and the
field (a typing mistake is not silently ignored); a file that is not valid
JSON names itself; an `id` in two files is an error naming both files; a
group in two task folders likewise; chat, speech, music and image each have
exactly one `recommended` entry, and so does upscale when it has entries (the
error lists the files of the ones marked; upscale is the one optional task:
without entries its feature refuses with `unknown_model`). The
order of the entries, which every list reply keeps: the task folders in the
order chat, speech, music, image, upscale; within a folder the files by name in byte order
(`CompareStr`); within a file the variants as written.

`--catalogue` also takes one file of version 1, the format before the
folder, which keeps working: `{"version": 1, "checkpoints": [entry, ...]}`
with the entry fields below and without `variant`, `maker` and
`licence_kind`; each entry is then its own group (`group` = `id`,
`group_name` = `name`; `variant`, `maker` and `licence_kind` are null in the
replies). It must hold one recommended entry per task (upscale: none, or
one when it has entries). A version 1 file
inside the folder is an error, and so is a version 2 file given alone: one
group is one task, so it is read only inside a folder.

The entry fields, as a version 1 entry writes them. Sizes are whole numbers of
bytes from 1 to 100 TB, `width` / `height` whole numbers from 16 to twice the
family's native side, with at most twice its pixel count (`stable-diffusion`:
multiples of 8 up to 1024, at most 524288 pixels; `qwen-image-2.1`: multiples
of 32 up to 2048, at most 2097152 pixels; another family: up to 8192), an
id is never `.` or `..`, and one source never lists the same file twice
(across `files`, `optional_files`, `weights`, `url_files`, the voices, and
`config.json` plus the weights layouts of `model_repo`).

```jsonc
{"version": 1, "checkpoints": [{
  "id": "qwen2.5-0.5b-instruct",          // a-z 0-9 . _ - ; the slot id too
  "name": "Qwen2.5 0.5B Instruct",
  "task": "chat",                          // chat | speech | music | image | upscale
  "family": "chat-engine",                 // which loader: see the table below
  "description": "One plain sentence.",
  "recommended": true,                     // exactly one per task
  "size_bytes": 1000000000,                // download size
  "ram_bytes": 2500000000,                 // optional: memory needed while it
                                           // works, an estimate (see below)
  "ram_bytes_is_lower_bound": false,       // optional: true when ram_bytes
                                           // counts only part of the use
  "licence": "Licence: ...",               // optional: the full sentence the
                                           // page shows before Download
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
  "defaults": {"steps": 25}     // free object, passed to the client; a music
                                // entry gives only "seconds" (the server resolves
                                // guidance, top_k and temperature); an image
                                // entry may give "steps" and "guidance" (the
                                // loader checks their range) and, for a family
                                // with samplers, "sampler" and "karras_sigmas"
                                // (see POST /api/image)
}]}
```

The catalogue object keeps each entry's `IsAddedByUser` (`added_by_user`,
true only for the models the user adds) and reads every file into a list that
is checked as a whole before it replaces the entries (`ReadCatalogueText`,
then `Commit`). Ids and groups that start with `added.` are refused here: they
are kept for the models the user adds, so a later catalogue never takes one of
their ids.

`family` must be one of the values of the entry's `task`; another value stops
the program at start with a sentence that names the allowed ones:

| `task` | `family` | Loaded by |
| --- | --- | --- |
| `chat` | `chat-engine` | `server/uwebuichat.pas` (`TChatEngine`) |
| `speech` | `kokoro` | `server/uwebuispeech.pas` (`TKokoroSession`) |
| `music` | `musicgen` | `server/uwebuimusic.pas` (`TMusicGenSession`) |
| `image` | `stable-diffusion`, `qwen-image-2.1` | `server/uwebuiimage.pas` |
| `upscale` | `cai-super-resolution` | `server/uwebuiupscale.pas` (`TWebUICAISuperResolutionUpscaler`) |

#### Models that are part of the program (`bundled_file`)

A source may be a file bundled with the program instead of a Hub repository:
`"sources": [{"bundled_file": "super-resolution-7-64-sep.nn"}]`. The family
decides the kind: a `cai-super-resolution` entry needs this source, and no
other family may use it (the third column of `csWebUITaskFamilies`). The value is
a plain file name (no folder, no `..`, not starting with `.`) in the folder of
the catalogue file that names it; the source has no other field and is the
entry's only source; `added-models.json` may not use it. Such an entry is
never downloaded and never deleted: `POST /api/checkpoints/<id>/download` and
`DELETE /api/checkpoints/<id>` answer 409 `bundled` ("<name> is part of this
program, so there is nothing to download." / "... so it cannot be
deleted."). Its disk
state is `on_disk` when the file is there with exactly `size_bytes` bytes,
else `unusable` (never `missing` or `partial`); a request for it then answers
409 `model_not_downloaded` with "<name> is part of this program, but its file
<path> is missing or damaged. Install the program again to get the file
back.", and a load failure says to install the program again instead of
deleting and downloading. The file is in no snapshot folder, so no other entry
shares it and `folder_bytes` does not count it. The catalogue folder ignores
files that do not end in `.json`, so the file sits beside its catalogue file:
`webui/catalogue/upscale/super-resolution-7-64-sep.nn` (335,213 bytes) is
the one copy in the repository (`.gitattributes` there keeps `*.nn` byte for
byte); the `examples/SuperResolution` programs and `examples/Cifar10Resize`
look for it there.

`licence` is the whole sentence the page shows in the Models detail pane and in the
download panel ("Licence: non-commercial use only (CC BY-NC 4.0)."); an entry
without one shows no line. The entries of `webui/catalogue` give it
for `qwen2.5-3b-instruct` and `qwen-image-2.1` (Qwen Research licence),
`musicgen-small` (CC BY-NC 4.0) and `stable-diffusion-1.5` (CreativeML
OpenRAIL-M), as their Hugging Face pages stated on 2026-12-14; the others are
Apache 2.0 and have none. `facebook/encodec_32khz`, which `musicgen-small`
also downloads, states no licence on its Hub page.

`licence_kind` sorts the licences for a filter: `open` (Apache 2.0: every
entry without a `licence` sentence), `non-commercial` (Qwen Research, CC BY-NC
4.0), `research` (none yet) and `other` (CreativeML OpenRAIL-M, whose use
rules are neither). `maker` is who made the model, in plain words: `Meta` for
`facebook/`, `Hugging Face` for `HuggingFaceTB/`, `Runway` for Stable
Diffusion 1.5 (its publisher; `stable-diffusion-v1-5/` is a community
mirror).

### How to add a model

1. Find the Hugging Face repository and the files the loader of its family
   reads (the table above; `examples/` shows each loader in use).
2. Another size of a model already listed: add a variant to its group file
   (`webui/catalogue/<task>/<group>.json`) with a new `id`, its `variant`,
   `name`, `size_bytes` (the sum of the file sizes) and `sources`; give
   `description`, `licence` or `licence_kind` only where they differ from the
   group's. A new model: copy a group file of the same task to
   `<group>.json`, set `group` to that file name without `.json`, and fill
   `name`, `maker`, `family`, `licence_kind` and the variants. Add `ram_bytes`
   and `licence` when known.
3. Set `"recommended": true` on it only when it should replace the task's
   current recommended entry (exactly one per task, over all files), and false
   there.
4. Run `WebUIServer --selftest`: its catalogue check loads `webui/catalogue`
   and names any file, entry and field it refuses.
5. Start the program, open the Models screen, open the new model's row,
   press Download in its detail pane, then use it on its screen.

A chat model only for yourself needs no file: add it on the page by its
Hugging Face name (see "Models the user adds").

Files live where `neuralhfhub` puts them: `<checkpoint folder>/<repo>/<revision>/<file>`;
a URL file goes into the snapshot folder of its source. An entry is
`on_disk` when every required file, URL file and weights group is present
(a shard index counts only with all its shards), `partial` when some file is,
else `missing`. Names ending in `.part` never count.

#### Memory estimates (`ram_bytes`)

`ram_bytes` is the memory a checkpoint needs while it makes an output, as an
estimate; `ram_bytes_is_lower_bound` (default false) marks one that counts
only part of the use. The client rounds it and `total_ram_bytes` of
`GET /api/system` to GB as it shows them (one decimal below 10 GB, else
whole) and compares those numbers, so the sentence never contradicts itself.
When the estimate is larger it shows "<name> needs about <ram> GB of memory
while it works (an estimate)." ("needs at least about <ram> GB of memory
while it works." for a lower bound) followed by "This computer has <total>
GB. The program may become very slow or stop. Choose a smaller model, or use
a computer with more memory." in the checkpoint panel (before the download),
for the entry's size in the Models detail pane, and above the submit button of each
task screen (`#chat-`, `#speak-`, `#music-`, `#image-memory-warning`) while
that checkpoint is the chosen one. Download, Send, Speak and Generate then
ask once per model and page load through the confirm dialog ("Try anyway" /
"Cancel"; `webui.checkpoints.confirmMemory(entry)`); the server never refuses
for memory. Where the two image numbers come from:

| Entry | `ram_bytes` | Source |
| --- | --- | --- |
| `stable-diffusion-1.5` | 4266665305, `ram_bytes_is_lower_bound` | The download size. The Image feature keeps the text encoder and the UNet in int8 and the VAE decoder in FP32 (`LoadComponents`); the UNet's activations at 512 x 512 come on top and are not measured, so the real need is higher |
| `qwen-image-2.1` | 13600000000 | The peak RSS of 12.7 GB measured in `examples/QwenImage/README.md` ("Performance and memory"), read as GiB (the example prints RSS in MiB): one-shot loading, int4 transformer and int8 text encoder, 1024 x 1024, which is the mode the Image feature uses. That run had OpenCL for the transformer step pass and the VAE decode; a CPU-only run was not measured |

The chat and speech entries' `ram_bytes` (2.5, 7, 14, 7.5 and 5 GB; 0.7 GB)
came with the catalogue and have no recorded source.

### Disk states: when the server reads the checkpoint folder

The server keeps each entry's disk state (`missing`, `partial`, `on_disk`)
and bytes on disk, and the bytes below the checkpoint folder
(`TWebUICheckpointCatalogue.StoredDiskState`, `ReadScanTotals`). It reads
every entry's files and walks the folder once, at the first request that
needs a state, then re-reads only what an event changes: the entry and every
entry with a source in the same snapshot folder when a download has written a
file (each shard of a weights group too) and when it ends (done, failed or
cancelled), after a `DELETE`, on `GET /api/checkpoints/<id>`, and before a
load (`ResolveLocal`). Load and unload change no file: the slot state is
combined with the stored disk state at each reply.

A **rescan** (`RescanAll`) re-reads every entry and walks the folder again,
for files that another program changes (the `examples/` programs share the
folder): 31 ms for 3000 entries with almost nothing on disk in `--selftest`'s
"catalogue folder" checks; files on disk take longer. It reads the disk
without holding the state lock, so downloads, loads, deletes and replies go
on meanwhile; a refresh made during the scan wins over what the scan read.
One rescan runs at a time, and one asked for within 2 s
(`csWebUIRescanMinIntervalMs`) of the end of the last reuses its result.
These ask for a rescan: `GET /api/checkpoint-states?rescan=1` (the page
sends it at page load and when the Models screen opens from another screen), and every
`GET /v1/models`.

`folder_bytes` is exact after a rescan. In between it changes by the bytes
of the snapshot folders a refresh reads again (every file any entry there may
have, `.part` files included, each counted once), so files that are no
entry's, or that another program changes, show only at the next rescan; a
file written while a rescan walks the folder may be missed until the next.

### `GET /api/catalogue`

Every entry without state, the same list until the catalogue changes;
`Cache-Control: no-cache` and `ETag: "<catalogue_version>"`. A request with
that value in `If-None-Match` gets 304 without a body. No file of an entry is
read; the body is built once per change of the list (`CatalogueText`: at
start, and when a model is added, renamed or removed). No `now_ms`, so the
body stays the same.

```json
{"catalogue_version": "3f0c2a9e5b1d7c44",
 "checkpoints": [{"id": "qwen2.5-3b-instruct", "group": "qwen2.5-instruct",
   "group_name": "Qwen2.5 Instruct", "variant": "3B",
   "name": "Qwen2.5 3B Instruct", "task": "chat", "maker": "Qwen",
   "description": "...", "size_bytes": 6179002426, "ram_bytes": 14000000000,
   "ram_bytes_is_lower_bound": false,
   "licence": "Licence: research and non-commercial use only (Qwen Research).",
   "licence_kind": "non-commercial", "recommended": false,
   "added_by_user": false, "repo": "Qwen/Qwen2.5-3B-Instruct"}]}
```

`catalogue_version` is the first 16 hex digits of the MD5 of every catalogue
file read, in load order (name and text): it changes whenever any field of
any entry may have changed, also those only in `GET /api/checkpoints/<id>`
(sources, voices, sizes, defaults), and when a file is only reformatted.
With models the user added, it is the first 16 hex digits of the MD5 of that
value and their `added-models.json` items, so it changes on each add, rename
and remove and comes back when they are all removed.
`variant`, `maker`, `licence_kind` (version 1 files), `licence` and
`ram_bytes` are null when not given. `repo` is the first source's repository,
null for a model that is part of the program; `bundled` is true for such a
model (see `bundled_file`): the page shows no Download or Delete button for
it and says "Part of the program" instead of a download size.

### `GET /api/checkpoint-states`

The state of the entries that are not `missing` (on disk, partial,
downloading, loading, loaded) or that have a `download_error`, from the
stored disk states (above); `?rescan=1` re-reads every entry first, any other
`rescan` value is 400.

```json
{"now_ms": ..., "folder": "/home/user/.cache/neural-api/hub",
 "folder_bytes": 5300000000, "free_bytes": 212000000000,
 "scanned_ms": 1797200401000,
 "loaded_checkpoint": {"state": "empty", "id": null, "name": null},
 "checkpoints": [{"id": "qwen2.5-0.5b-instruct", "state": "downloading",
   "disk_state": "partial", "bytes_on_disk": 170000000, "job_id": 12,
   "download_error": ""}]}
```

`state`: `downloading` (a download job is queued or running; `job_id` names
it), else `loading` / `loaded` when the checkpoint slot holds this id, else
`disk_state` (`missing`, `partial`, `on_disk`, or `unusable` for a model
that is part of the program whose file is missing or damaged; such an entry
also carries `unusable_message`, the sentence of `model_not_downloaded`, here
and in `GET /api/checkpoints/<id>`). `download_error` is the
sentence of the last failed download, cleared by the next one. An entry not
in the list is `missing`, with no download error. `scanned_ms` is when every
entry was last read; `free_bytes` is asked of the file system
on each request (null when unknown).

### `GET /api/checkpoints/<id>`

`{"now_ms", "checkpoint"}`: one entry with every field: those of
`/api/catalogue`, `family`, those of `/api/checkpoint-states`, `folders`
(the snapshot folder of each source), and per task `voices`,
`default_voice`, `sizes`, `limits` and `defaults` (below). The entry's files
are read again first. 404 for an unknown id; `GET .../<id>/download` is 405.

```json
{"now_ms": ..., "checkpoint": {"id": "kokoro-82m", "group": "kokoro", "...": "...",
  "family": "kokoro", "state": "on_disk", "disk_state": "on_disk",
  "bytes_on_disk": 354495768, "job_id": null, "download_error": "",
  "folders": ["/home/.../hexgrad/Kokoro-82M/main"],
  "voices": [{"id": "af_heart", "name": "Heart", "accent": "American",
    "gender": "female", "on_disk": true}], "default_voice": "af_heart",
  "limits": {...}, "defaults": {...}}}
```

Music entries (family `musicgen`) carry `limits` and resolved `defaults`, see
`POST /api/music`. `voices` and `default_voice` appear on speech entries,
`sizes` on image entries. Image entries (families `stable-diffusion` and
`qwen-image-2.1`) carry `limits` and resolved `defaults`, see
`POST /api/image`. Upscale entries (family `cai-super-resolution`) carry
`limits`: `{"scale": 2, "pixels_max": 4194304, "side_max": 4096,
"upload_bytes_max": 33554432}`, see `POST /api/upscale`. Speech voices, music
defaults and image limits read the entry's files (`voices/<id>.pt`,
`generation_config.json`, the image configs). A feature unit gives the limits
of its family through `RegisterWebUIEntryLimits` (`uwebuiupscale` does); new
features use it, while the older limits stay written in `uwebuicheckpoints`.

### `POST /api/checkpoints/<id>/download`

`{"now_ms", "job", "checkpoint"}`. Starts a `download` job on the download
lane, titled "Download <name>"; while one runs for the entry, the same job is
returned. Files come one by one through one `THubFetcher` (a file in the
cache is not fetched again, so a new download resumes after the files a
cancelled or failed one finished); optional files that answer 404 are skipped.
Progress: `fraction` over the entry's bytes (it never goes back), `detail`
"File i of n: <name>" (the page shows "Part i of n" with the name as its
tooltip), and the `bytes_*` / `eta_seconds` fields. The speed is
measured over the last 8 s up to now, so it falls while the transfer stalls;
the ETA divides max(`size_bytes`, finished bytes + size of the current file)
minus the bytes done by it. Cancel through
`POST /api/jobs/<id>/cancel` (`SetCancelTarget(@Fetcher.Cancel)`); the file in
transfer is dropped, finished files stay. `THubFetcher` writes a file to
`<file>.part` from its start each time, so after a cancel, a failure or a
stopped program "Continue download" fetches the missing files and the file
that was in transfer again from its first byte. A failure is a two-sentence `error`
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
outside the checkpoint folder or behind a symbolic link inside it (on Windows
any reparse point, junctions too), nothing is deleted and the answer is 409
with a sentence that names the link or path.
404 for an unknown id. The server expands the checkpoint folder to an
absolute path at start, so these comparisons hold for a relative
`--checkpoint-dir`.

### Models the user adds (Hugging Face)

A chat model that is not in the catalogue is added on the page by its
Hugging Face name; the server works out the rest
(`server/uwebuiaddedmodels.pas`). The user pastes `owner/name` or the address
of the model page; the server reads the repository on the Hub, and the page
shows what it found before anything changes.

Limits:
- Chat models only, in the Transformers layout: `config.json`, the weights as
  `model.safetensors` or `pytorch_model.bin` (one file, or shards with their
  `.index.json`), and `tokenizer.json`.
- The `model_type` of `config.json` must be one that
  `PretrainedModelTypeCanBuildWeightTwin` (`neural/neuralpretrained.pas`)
  accepts: `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3_moe`, `qwen3_vl`,
  `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, `gemma`, `gemma2`, `gemma3_text`,
  `gemma4`, `gemma4_text`, `phi3`, `olmo2`, `olmoe`, `mixtral`, `glm4`,
  `granite`, `granitemoe`, `minicpm`, `bitnet`. `BuildFromPretrained` builds
  more types (`gpt_neox`, `gpt2`, `phi`, `falcon`, ...), but no exported
  routine lists them, so the check refuses them for now.
- A gated or private model needs `HF_TOKEN` set when the program starts;
  there is no token field on the page.
- The server builds every Hub address itself from the name it parsed; it
  never fetches an address the user typed. It sets `HF_TOKEN` (as
  `Authorization: Bearer`) only on requests to huggingface.co
  (`HubCreateClient` of `neuralhfhub`), never on those to a test server. But
  `fphttpclient` keeps that header when it follows a redirect, to any host and
  scheme: when huggingface.co sends a request on (for example a weights file
  to its LFS or Xet download hosts), the token goes there too. The checks and
  the downloads share this.

**Accepted names**: `owner/name`, and `https://huggingface.co/owner/name`
(also `http://`, `www.`, `hf.co/`, without a scheme), with an optional
`/tree/<rev>`, `/blob/<rev>/...`, `/resolve/<rev>/...` or `/commit/<rev>` for
a revision (else `main`); a query or `#...` is dropped. Owner and name follow
the Hub's rule: letters, digits, `.`, `_`, `-`, at most 96 characters each, no
`--` or `..`, not starting or ending with `.` or `-`. A revision has the same
characters (no `/`). Owner, name and revision are also refused when Windows
keeps them for a device or drops their end (`IsAliasedPathSegment` of
`uwebuihttp`: `con`, `prn`, `aux`, `nul`, `com1`-`com9`, `lpt1`-`lpt9`, also
with an extension, or ending in `.` or a space), since they become folder
names. `datasets/...` and `spaces/...` are refused with their own sentence;
`huggingface.co/<owner>` or `<owner>/` says that the model's name is missing.
The whole text is at most 512 characters.

**Hub checks**: inspect and add each read the Hub on the HTTP thread, so
neither job lane waits. At most `csWebUIMaxHubChecks` (2) run at a time, all
pages together; a third is 429 `hub_busy`. A check makes at most three
requests, each with 10 s to connect and 15 s per read, and reads at most 16 MB
of model information and 4 MB of `config.json` or an index. fpjson parses
recursively without a depth limit, so before each parse
`IsJSONNestingWithin` (`uwebuihttp`, also used for every request body) scans
the text once and refuses arrays and objects nested deeper than 64
(`hub_error`; a request body: 400). At most 50000 siblings
(`csHubMaxSiblings`, else `hub_error`) and 4096 shards of an index
(`csHubMaxShards`, else `no_readable_weights`) are read; the siblings are
looked up in a sorted list. A sibling size that is not a whole number from 0
to 1 TiB counts as not given (null); a sum above 100 TB is `hub_error`:

1. `GET {hub}/api/models/<repo>[/revision/<rev>]?blobs=true`: the fields used
   are `id` (the Hub's spelling, used from then on), `siblings[].rfilename`
   with `siblings[].lfs.size` or `siblings[].size`, `gated` (`false`,
   `"auto"`, `"manual"`), `cardData.license` (a text or a list) or else the
   first `license:<tag>` of `tags`, and `pipeline_tag`.
2. `GET {hub}/<repo>/resolve/<rev>/config.json`: `model_type`.
3. For sharded weights, the index, for the shard names (`HubIndexShardPaths`).

#### `POST /api/hub/inspect`

`{"model": "Qwen/Qwen2.5-0.5B-Instruct"}` gives `{"now_ms", "checkpoint"}`;
nothing changes on the server.

```json
{"now_ms": 1797252815627,
 "checkpoint": {"repo": "hubtest/Chat-One", "revision": "main", "task": "chat",
  "family": "chat-engine", "model_type": "llama", "maker": "hubtest",
  "files": [{"file": "config.json", "size_bytes": 22},
            {"file": "model.safetensors", "size_bytes": 3000},
            {"file": "tokenizer.json", "size_bytes": 2},
            {"file": "tokenizer_config.json", "size_bytes": 2},
            {"file": "generation_config.json", "size_bytes": 2}],
  "size_bytes": 3028, "gated": false, "licence_tag": "apache-2.0",
  "licence_is_open": true, "licence": "Licence on Hugging Face: apache-2.0.",
  "suggested_name": "Chat One", "already_listed": null}}
```

| Field | Holds |
| --- | --- |
| `repo`, `revision` | The repository as the Hub spells it, and the revision (`main` when none was given) |
| `model_type` | From `config.json` |
| `maker` | The owner, as written |
| `files` | What a download fetches: `config.json`, the weights (the first layout of `HubModelWeightLayouts` the repository has, its shards after an index), `tokenizer.json`, then those of `tokenizer_config.json`, `chat_template.jinja` and `generation_config.json` it has; `size_bytes` null when the Hub gave none |
| `size_bytes` | The sum of the known sizes |
| `gated` | The Hub marks the model gated; the check got `config.json`, so this program has access |
| `licence_tag` | Lower case, only `a-z 0-9 . + _ -` and at most 64 characters (else `other`); null when none is stated |
| `licence_is_open` | The tag is one of `csWebUIOpenLicenceTags` (`apache-2.0`, `mit`, `bsd-2-clause`, `bsd-3-clause`, `cc0-1.0`, `unlicense`). Only decides whether the page must ask the user to accept the licence; it never sets `licence_kind` |
| `licence` | The sentence the entry will show |
| `suggested_name` | The name part with `-` and `_` as spaces, then ` (<rev>)` when the revision is not `main`, cut to 80 characters |
| `already_listed` | null, or `{"id", "name", "added_by_user"}` of the entry whose first source is this repository at this revision (letter case aside) |

Errors (`error.code`, the HTTP status, the sentence):

| Code | Status | When; sentence |
| --- | --- | --- |
| `invalid_repo` | 400 | The name cannot be read (above). "Type the name of a model on Hugging Face. It looks like owner/name, for example Qwen/Qwen2.5-0.5B-Instruct." and one sentence pair per case |
| `repo_not_found` | 404 | The Hub answers 404 or 401 for the model information. "<repo> was not found on Hugging Face. Check the spelling; a private model also needs HF_TOKEN set before the program starts." ("<repo> or its revision <rev> was not found ..." with a revision) |
| `gated` | 403 | `config.json` (or the index) answers 401 or 403. "<repo> is gated: Hugging Face shares its files only after you accept its terms on the model page. Accept them, set HF_TOKEN to a token of your account, then start the program again." |
| `unsupported_architecture` | 422 | `model_type` is not in the list above (Hub text quoted in a sentence, here and for `pipeline_tag`, is cut to 64 characters). "<repo> is a "<model_type>" model, a kind this program cannot run as chat. Choose a model of a kind it runs, such as Llama, Qwen, Mistral, Gemma or Phi-3." |
| `no_readable_weights` | 422 | No weights layout, GGUF files only, an unreadable index or one naming a missing shard. "<repo> has no weights this program can read. It reads model.safetensors or pytorch_model.bin (one file or shards with an index), not GGUF or other formats." (and variants) |
| `not_chat_model` | 422 | `model_index.json` (a diffusers pipeline), a `pipeline_tag` other than `text-generation`, `text2text-generation`, `conversational`, `image-text-to-text`, no `config.json`, or no `model_type`. "<repo> is a "text-to-audio" model, not a chat model. Only chat models can be added here." |
| `no_tokenizer` | 422 | No `tokenizer.json`. "<repo> has no tokenizer.json, which this program needs to read and write text. Look for a copy of the model that has one." |
| `hub_unreachable` | 502 | No HTTP answer: refused, timed out, cut off, or the secure connection failed (`fphttpclient` reports a failed TLS handshake as a failed connection). "Hugging Face (<hub>) could not be reached, or the secure connection to it failed (<words>). Check the internet connection; if it works, check that the computer's date and time are right, then try again." The OpenSSL library missing: "This program could not start a secure connection to Hugging Face (<hub>): <words>. Install OpenSSL, then start the program again." |
| `hub_error` | 502 | Another status, a reply that is not JSON, nests too deep or is too large, too many files, or a redirect the client cannot follow (a loop, another scheme): "Hugging Face (<hub>) sent the request for the <what> of <repo> on in a way this program cannot follow (<words>). Try again in a few minutes; if it keeps happening, report it to the program's authors." Else "Hugging Face answered <status> when asked for the <what> of <repo>. Try again in a few minutes." An add whose entry breaks a rule of the model list: "Hugging Face sent details of <repo> that this program cannot list (<reason>). Choose another model or revision." |
| `hub_busy` | 429 | Two checks run already. "2 Hugging Face checks are running already. Wait until one has finished, then try again." |
| `unknown_field`, `invalid_field` | 400 | A field outside the request's list, or of the wrong type |

#### `POST /api/added-models`

```
{"model": "https://huggingface.co/hubtest/chat-sharded/tree/v1",
 "name": "My Sharded", "licence_accepted": true, "download": false}
```

The server inspects the repository again (it never takes the client's word),
then lists it. `name` is optional (default: `suggested_name`); it is trimmed
and must be UTF-8 of 1 to 80 characters (code points: a surrogate pair is
one) without control characters (C0, DEL, C1), text-direction marks (U+061C,
U+200E, U+200F, U+202A-U+202E, U+2066-U+2069) or lone surrogates
(`CheckAddedModelName`), else 400 `name_invalid`. fpjson drops a lone
`\ud800` escape while parsing, so such a name arrives without it. `licence_accepted` must be true when
`licence_is_open` is false (also when no licence is stated), else 400
`licence_not_accepted` with the tag in the sentence. A repository the list has
at that revision, shipped or added (letter case aside), is 409
`already_listed`. `"download": true` starts the download job of
`POST /api/checkpoints/<id>/download`. Reply `{"now_ms", "catalogue_version",
"job" (null without download), "checkpoint"}`, the checkpoint as
`GET /api/checkpoints/<id>`.

The entry: `id` `added.<owner>.<name>[.<rev>]` in lower case (characters
outside `a-z 0-9 . _ -` become `-`), cut to 64, then `-2`, `-3`, ... when that
id is listed or held by a left-out item of the file; `group` = the id and
`group_name` = the name (a group of its own); `variant` null; `task` `chat`,
`family` `chat-engine`; `maker` = the owner as written; `description` "A chat
model from Hugging Face (<repo>)."; `licence` "Licence on Hugging Face:
<tag>." or "No licence is stated on Hugging Face."; `licence_kind` null;
`ram_bytes` null; `recommended` false; `added_by_user` true; `sources` like a
shipped chat entry: `[{"repo", "revision", "model_repo": true, "files":
["tokenizer.json"], "optional_files": [the optional files it has]}]`.
`size_bytes` is the sum of the known file sizes. The entry's disk state is read
before it is listed, so files kept from an earlier add count at once.

#### `POST /api/added-models/<id>`, `DELETE /api/added-models/<id>`

`POST` with `{"name": "..."}` renames (same name rule), at any time, also
while the model downloads or is loaded: the slot and the download job go by
id. Reply `{"now_ms", "catalogue_version", "checkpoint"}`.

`DELETE`, with an optional body `{"keep_files": true}`, unlists the model.
Under the files lock and the checkpoint feature's lock it finds the entry by
id again, checks it (below; with files to delete also every path), saves the
list without it, and only then deletes its files under the rules of
`DELETE /api/checkpoints/<id>` (files another entry lists stay). So when the
list cannot be saved, the entry stays listed and its files stay. It is refused
like that DELETE: 409 `in_use` ("<name> is in use right now, so it cannot be
removed. Wait until it is no longer busy (see Activity), then press Remove
from list again.") while a load reserves it, loads it or holds it (the page unloads
first through `/api/unload`), 409 `downloading` ("<name> is downloading. Press
Cancel download first, then remove it."), 409 `unsafe_path`. Reply `{"now_ms",
"catalogue_version", "removed", "freed_bytes"}`.

Both: 404 for an unknown id; 409 `not_added_by_user` for a shipped entry
("<name> is in the program's model list, so it cannot be renamed. Only the
models you added can."; the DELETE says "cannot be removed"); 500 `added_models_not_saved` when `added-models.json` cannot be
written ("The change could not be saved to <file>, so the model list did not
change. Free some disk space or check the folder's rights, then try again.").
An add answers that too.

#### `added-models.json`

```json
{"version": 1,
 "models": [{"id": "added.hubtest.chat-sharded.v1", "name": "My Sharded",
   "task": "chat", "family": "chat-engine",
   "description": "A chat model from Hugging Face (hubtest/chat-sharded).",
   "size_bytes": 3123, "licence": "Licence on Hugging Face: llama3.2.",
   "sources": [{"repo": "hubtest/chat-sharded", "revision": "v1",
     "model_repo": true, "files": ["tokenizer.json"],
     "optional_files": ["chat_template.jinja"]}],
   "maker": "hubtest", "added_by_user": true, "added_ms": 1797252815822}]}
```

In `<data>`, beside `engine-settings.json`, written to a `.tmp` file and
renamed over the old one (`WriteFileReplacing`). The lpr reads it after the
catalogue (`LoadAddedModels`) and prints "Models you added: <n>, listed from
<file>." An item is read by the catalogue reader (`ReadCatalogueText` with the
item's position): the fields above only, `added_by_user` true, `id` starting
with `added.`, task `chat`; an error names the item (`model 3 ("<id>"), field
"name" is empty. The model is left out of the list.`).
A bad item gets one line at each start, is left out of the list and is saved
back unchanged with the next change. An item whose id, or whose repository at
that revision (letter case aside), an earlier item has is left out the same
way (the first stays), but saved back with `"duplicate_id"` in place of
`"id"`: it stays left out after the first is removed. A file that is not JSON,
nests deeper than 64, is not an object, not `"version": 1` or has no `models`
list is renamed to `added-models.json.unreadable` (or `.unreadable-2`, ...:
never over an earlier one) with one line, and the next add starts a new file;
when even the rename fails, changes answer `added_models_not_saved`. A file
that cannot be read (rights, another program holding it) or is larger than
32 MB (`csWebUIMaxAddedModelsFileBytes`) is left where it is with one line;
the models it holds are not listed and every change answers
`added_models_not_saved` with the reason, so the file is never overwritten. When a later catalogue ships a repository the user
added, both entries are listed and share the files; the user may remove theirs.

#### The list while the server runs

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

### `POST /api/unload`

`{"now_ms", "job"}`: a compute-lane job (`kind` `unload`, "Free memory") that
empties the checkpoint slot. While another compute job runs it waits; the
Models detail pane then says "Waiting for <title> to finish before freeing memory."

### `POST /api/chat/load`

Body `{"model": id}` (absent: the chat model in memory, else the recommended
one). Loads a catalogue entry of family `chat-engine` on the compute lane.
Replies `{"now_ms", "model": id, "loaded": true, "job": null}` when that model
is already in memory with the engine settings in force, else `{"now_ms", "model", "loaded": false, "job"}` with
the load job (`kind` `load`, title `Load <name>`); a second request while it
runs returns the same job, unless that job's cancel was requested: then a new
load job queues behind it. The job's `phases` are `Unloaded <name>` (when
another model, or the same one built with other engine settings, was in
memory), `Loading <name>`, the engine's load notices
without their brackets, then `Loaded <name>`. Unknown id: 404; an entry of
another task or family: 400; not or partly downloaded: 409 with the
`ResolveLocal` sentence ("<name> is not downloaded yet. Press Download, ...").
A load that fails ends the job `failed` with two sentences: when the network
builder refuses the kind of model (`EPretrainedImportError`, for example an
unknown `model_type`), `CheckpointKindFailureText`: "<name> could not be
loaded: this program cannot run this kind of model (<engine words>). Choose
another model on the Models screen." Any other exception from the engine, or
`LoadModel` answering false, gives `CheckpointLoadFailureText`: "<name> could
not be loaded (<words>). If its files are damaged, delete it on the Models
screen and download it again."

### `GET /api/chat/defaults/<id>`

`{"now_ms", "model", "defaults": {"temperature", "top_p", "top_k", "min_p",
"repetition_penalty", "frequency_penalty", "presence_penalty", "max_tokens"}}`:
the values a reply of that chat model uses for the fields a request leaves
out, resolved like `LoadModel` does (`ApplyModelSamplingDefaults`: the launch
flags, then the model's `generation_config.json`, then the built-in fallback
top-p 0.2 and repetition penalty 1.05). `0` for `top_p`, `top_k`, `min_p` and
the two other penalties, and `1` for `repetition_penalty`, mean off. Answered
on the HTTP thread from the files; nothing is loaded. `"reasoning"` is true when
the model's chat template (or `--format`) writes a `<think>...</think>`
section before the answer. Same 404 / 400 / 409 as `/api/chat/load`.

### `POST /api/chat/stop`

Body `{"request_id": id}`: cancels the job of the completion request that
carried that `request_id` (a field the web UI adds; at most 100 bytes), whether
it is queued, loading, reading the prompt or streaming. Reply `{"now_ms",
"request_id", "stopped"}`; `stopped` is false when no such reply is queued or
running. A `request_id` stopped before its request arrived is remembered (the
last 64): that request then gets the 409 below and starts no job.

### `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`

ChatServer's OpenAI-style endpoints (`neuralchathttp`, see
`examples/ChatTerminal/ChatServer.md` for the request fields), served by the
compute lane. The request's `model` is a catalogue id (absent: as for
`/api/chat/load`), with the same 404 / 400 / 409 answers. The HTTP thread
checks the whole request (messages or prompt, `stream`, `stream_options`, `n`,
the sampling fields, `request_id`) with the handler's own parse routines before
it submits a job, so a malformed request is a 400 that never unloads or loads a
model. One call is enough for an outside client: the job loads the model first
when it is not in memory. A prompt longer than the context window is a 400 with
`error.code` `context_length_exceeded` (ChatServer adds the same field).
Each request is one job: `kind` `chat`, title `Chat · <start of the last user
message>` (`Complete · <prompt>` for `/v1/completions`), detail `N tokens`
while it writes. Additions to ChatServer's replies, there too:
`usage.time_to_first_token_ms` and `usage.tokens_per_second` (in the
`stream_options.include_usage` chunk and in whole replies; `null` when not
measured). How a request ends:

| Event | Reply |
| --- | --- |
| Cancelled while queued, while loading, or while reading the prompt | 409 `{"error": {"message": "The answer was stopped before it was finished. Send the message again to get a whole answer."}}`; a job cancelled while queued never runs |
| Failed before the reply started (load failure) | 500 with the job's sentence |
| Cancelled from Activity (`POST /api/jobs/<id>/cancel`) or `POST /api/chat/stop`, or the program stops (Ctrl+C cancels every job), while streaming | The engine stops at the next token; the stream ends with `data: {"error": {"message": "EWebUIJobCancelled: The answer was stopped before it was finished. Send the message again to get a whole answer.", "type": "server_error"}}` and no `[DONE]`; the job ends `cancelled` |
| The client closes the connection, also before the first token | The next write fails (the headers count), generation stops and the job ends `done` |
| Submitted after the program began stopping | 503 "The program is stopping and takes no new work. Start it again to continue." (every job submit after `CancelAll` is refused this way) |

A non-streamed reply notices a closed connection only when it is finished.
`GET /v1/models` lists the chat entries that are on disk
(`{"id", "object": "model", "created", "owned_by", "name"}`), answered on the
HTTP thread without touching the engine.

The client splits reasoning from the answer only for a model whose defaults
say `"reasoning": true`: Qwen thinking templates end the generation prompt with
`<think>\n`, so the streamed reply is reasoning, then `</think>` (the first one
outside a fenced code block), then the answer; the server sends the reply
unchanged.

### `GET /api/outputs/<kind>`, `GET /api/outputs/<kind>/<id>`, `DELETE /api/outputs/<kind>/<id>`

One route set for the kinds `speech`, `music`, `image`, `upscale`; another
kind is 404.

```json
{"now_ms": ..., "kind": "speech", "max_kept": 200, "total": 41, "offset": 0,
 "outputs": [{"id": "20261213-224219-566", "kind": "speech",
   "file": "20261213-224219-566.wav", "url": "/files/speech/20261213-224219-566.wav",
   "created_ms": 1797212539566, "bytes": 27644,
   "checkpoint": {"id": "kokoro-82m", "name": "Kokoro 82M"},
   "settings": {"text": "The quick brown fox.", "voice": "bf_emma", "speed": 1.3},
   "info": {"duration_seconds": 0.575, "sample_rate": 24000, "part_count": 1,
     "voice_name": "Emma", "truncated": false, "skipped_symbols": "",
     "unknown_word_count": 0}}]}
```

Newest first (`created_ms`, then id), at most `?limit=N` (1 to 200, default
50) from position `?offset=N` (default 0); another value is 400. `total` is
the number of outputs kept. Speech `info`: `truncated` (a part was cut to the
chunk limit), `skipped_symbols` (phoneme symbols outside the vocab),
`unknown_word_count` (tokens with letters or digits the G2P left unknown;
counted by the server from the report's `IsKnown`). A sidecar that cannot be read, names another id or
file, or whose file is missing is left out. `GET .../<id>` answers
`{"now_ms", "output"}`; `DELETE .../<id>` deletes the file and the sidecar and
answers `{"now_ms", "kind", "id", "deleted": true}`; an unknown or unsafe id,
and an output a job still writes, are 404.

**Companion files.** A job may write more files of one output beside it,
`<id>.<extension>` (`TWebUIGenerateJob.AddCompanion`, `CompanionTempName`):
`Publish` renames them from `.tmp` with the output before it writes the
sidecar, which lists them as `"companions": {"<name>": "<id>.<extension>"}`;
each listed file that is present adds `"<name>_url"` to the item (the Image
Enlarge input: `"input_url": "/files/upscale/<id>.input.png"`). `DELETE`, the
cap and the start-up clean-up treat them as the output's own files (`<id>.*`);
`Discard` deletes every `<id>.*.tmp` of an unpublished id.

### `POST /api/speech`

Body `{"text": "...", "voice": "af_heart", "speed": 1.0, "model": "kokoro-82m"}`;
`voice`, `speed` and `model` are optional (the entry's default voice, its
`defaults.speed` or 1, the recommended speech entry). The HTTP thread checks
the request; a refusal is `{"error": {"message", "type", "code"}}`:

| Status, `code` | When |
| --- | --- |
| 400 `text_empty` | `text` is missing, not a string, or only white space |
| 400 `text_too_long` | More than 2000 characters (code points; `csWebUISpeechMaxTextChars`) |
| 400 `voice_unknown` | `voice` is not one of the entry's voice ids |
| 409 `voice_not_downloaded` | The voice file `voices/<id>.pt` is not on disk |
| 400 `speed_out_of_range` | `speed` is not a number from 0.5 to 2.0 |
| 404 `unknown_model`, 400 `wrong_model`, 409 `model_not_downloaded` | `model` is unknown, not a `kokoro` speech entry, or not on disk |

Otherwise it submits a compute job of kind `speech`, titled
`Speak · <start of the text>`, and answers `{"now_ms", "job"}` at once. The
job's `result` (see `GET /api/jobs/<id>`) holds
`checkpoint: {id, name}`, `stage`: `loading` while the checkpoint loads, then
`generating`, `generating_started_ms` (when the stage became `generating`;
the client's ETA counts from it), and at the end `output` (the item above).
While it speaks, the job reports `step` / `step_count` (one step per text part
of at most 510 phonemes), the detail `Part i of n`, and a fraction that also
moves after stages A, B and the C decoder of each part. A text without
words fails with "The text has no words that can be spoken. Type words in
English, then press Speak again." (`EKokoroNoWords`).

Speech entries in `GET /api/checkpoints/<id>` also carry `limits`:
`{"max_text_chars": 2000, "speed_min": 0.5, "speed_max": 2.0}`
(`SpeechLimitsJSON`, constants in `uwebuicheckpoints`); the client takes the
slider range, the text limit and (with `defaults.speed`) the default speed
from there. Load phases: `Loading <name>`,
`Reading the voice model`, `Reading the pronunciation dictionaries`,
`Loaded <name>`.

### `POST /api/music`

Body `{"prompt": "...", "seconds": 10, "model": "musicgen-small", "guidance":
3, "top_k": 250, "temperature": 1, "seed": 42}`; only `prompt` is required.
An absent (or `null`) field, `model` included, means the default. The
advanced defaults are resolved as `MusicGenText --download` does it:
`CheckpointMusicGenRequest` over the `generation_config.json` of the MusicGen
folder when it is on disk, else MusicGen's recipe (guidance 3, top-k 250,
temperature 1); a value of that file outside the limits below gives way to
the recipe's. An absent `seconds` is the entry's `defaults.seconds` (the
catalogue loader refuses one outside 5..30), else 10 (`MusicDefaultSeconds`;
the check does not read `generation_config.json`). `seed` absent or
`"random"`: the job picks one (`Random` after `Randomize`, on the compute
thread) and records it in `info.seed`, so sending it back makes the same clip
again. The KV cache is always on. The HTTP thread checks the request:

| Status, `code` | When |
| --- | --- |
| 400 `prompt_empty` | `prompt` is missing, not a string, or only white space |
| 400 `prompt_too_long` | More than 500 characters (code points; `csWebUIMusicMaxPromptChars`) |
| 400 `seconds_out_of_range` | `seconds` is not a number from 5 to 30 |
| 400 `guidance_out_of_range` | `guidance` is not a number from 1 (no guidance) to 10 |
| 400 `top_k_out_of_range` | `top_k` is not a whole number from 0 (always the likeliest code) to 2048 |
| 400 `temperature_out_of_range` | `temperature` is not a number from 0.1 to 2 |
| 400 `seed_invalid` | `seed` is not a whole number from 0 to 2147483647 or `"random"` |
| 400 `invalid_model`, 404 `unknown_model`, 400 `wrong_model`, 409 `model_not_downloaded` | As for speech, with "music model" |

Otherwise it submits a compute job of kind `music`, titled `Music · <start of
the prompt>`, and answers `{"now_ms", "job"}`. `result` holds `checkpoint`,
`stage` and `generating_started_ms` as for speech, and at the end `output`:
`settings` are the checked request (`prompt`, `seconds`, and the advanced
fields that were sent); `info` is `{"duration_seconds", "sample_rate",
"frame_count", "step_count", "token_count", "seed", "guidance", "top_k",
"temperature"}` with the values the session used. Progress: one step per
MusicGen decode step (frames + codebooks - 1), detail `6 of 10 seconds of
music made` (both numbers rounded), and after the last decode step `Finishing
the clip` (EnCodec decode and the WAV). `generating_started_ms` is set again
at the first decode step, so the time spent reading rebuilt networks does
not count in the ETA. Load phases: `Loading <name>`, `Reading the settings`, `Running on
CPU` (or the OpenCL device), `Reading the word list`, then `Reading the
EnCodec decoder`, `Reading the T5 text encoder`, `Reading the MusicGen
decoder` (the networks for this request's token and frame counts, so the
first clip starts at once), `Loaded <name>`. A later request with another
prompt token count or length makes the session read the T5 encoder and/or
the MusicGen decoder again (whenever the prompt's token count or the clip
length changes): the job then adds those phase lines and reports the detail
`Preparing the model for this request` with no fraction. When such a rebuild
cannot read its weights, the job fails with the load sentence
(`CheckpointLoadFailureText`: "... could not be loaded (...). If its files
are damaged, delete it on the Models screen and download it again.");
running out of memory says "This computer ran out of memory while making the
music. Choose a shorter length or a smaller model."; another failure while
generating says "The music could not be made (...). Change the description
or choose a shorter length, then press Generate again."

All three generation features share these failure rules in
`TWebUIGenerateJob`: `EOutOfMemory` is tested first and always gives "This
computer ran out of memory while <loading the model | making the image |
making the music | speaking the text>. <a smaller-settings advice>", never the
damaged-download sentence; any other exception of `LoadCheckpoint`, or of
`Generate` while the job's `FIsReadingWeights` is set, gives
`CheckpointLoadFailureText`.


Music entries in `GET /api/checkpoints/<id>` carry `limits`: `{"max_prompt_chars":
500, "seconds_min": 5, "seconds_max": 30, "guidance_min": 1, "guidance_max":
10, "top_k_min": 0, "top_k_max": 2048, "temperature_min": 0.1,
"temperature_max": 2, "seed_max": 2147483647}` (`MusicLimitsJSON`), and
`defaults` with `seconds`, `guidance`, `top_k` and `temperature` resolved as
above (`MusicDefaultsJSON`): the client holds none of these numbers.

### `POST /api/image`

Body `{"prompt": "...", "model": "stable-diffusion-1.5", "negative_prompt":
"...", "width": 512, "height": 512, "steps": 25, "guidance": 7.5, "seed":
42, "sampler": "euler", "karras_sigmas": true}`; only `prompt` is required;
an absent (or `null`) field means the default. Instead of `width` and `height` the body may give `"size"`: the
`name` of one of the entry's size presets (case ignored); without either the
first preset is used. Text to image only. `seed` absent or `"random"`: the
job picks one (`PickWebUISeed`, on the compute thread) and records it in
`info.seed`. The HTTP thread checks the request:

| Status, `code` | When |
| --- | --- |
| 400 `prompt_empty`, 400 `prompt_too_long` | As for music, with "image" and 1000 characters (`csWebUIImageMaxPromptChars`) |
| 400 `negative_prompt_invalid`, 400 `negative_prompt_too_long` | `negative_prompt` is not text, or has more than 1000 characters |
| 400 `size_invalid` | `size` names no preset, `size` comes with `width` or `height`, only one of `width` and `height`, or a side that is not a multiple of `size_multiple` from `side_min` to `side_max` |
| 400 `size_too_large` | `width` times `height` is above `pixels_max` ("512 × 1024 pixels is more than this model makes well (at most 524288 pixels in all, twice its native size). Choose one of the sizes shown.") |
| 400 `steps_out_of_range` | `steps` is not a whole number from `steps_min` to 100 |
| 400 `guidance_out_of_range` | `guidance` is not a number from 1 (no guidance) to 20 |
| 400 `seed_invalid` | As for music |
| 400 `sampler_unknown` | `sampler` is not one of `"auto", "dpm++2m", "euler", "ddim", "pndm"` ('"sampler" must be "auto", "dpm++2m", "euler", "ddim" or "pndm". Choose a sampler under Advanced.'); `euler-a`, `dpm++2m-sde` and `lcm` are refused the same way |
| 400 `karras_sigmas_invalid` | `karras_sigmas` is not true or false |
| 400 `karras_sigmas_unused` | `karras_sigmas` is true and the sampler that would run does not use it ("DDIM does not use the Karras schedule. Turn "Karras schedule" off, or choose DPM++ 2M or Euler under Advanced."); false is always accepted |
| 400 `sampler_not_offered` | `sampler` or `karras_sigmas` for a family without a sampler choice, Qwen-Image ("Qwen-Image 2.1 has no sampler choice. Leave "sampler" and "karras_sigmas" out for this model.") |
| 400 `invalid_model`, 404 `unknown_model`, 400 `wrong_model`, 409 `model_not_downloaded` | As for speech, with "image model" |

Sampler (Stable Diffusion only; the ids and names are the library's
`csNNetSamplerOptions` in `neuraldiffusion`, which `examples/StableDiffusion
--sampler` also reads; `csWebUIOfferedSamplerIds` in `uwebuicheckpoints` lists
the offered ones in page order): `"auto"` is the model's own, the method its
`scheduler_config.json` names (`TStableDiffusionPipeline.SelectSamplerFromConfig`;
PNDM for Stable Diffusion 1.5); `dpm++2m`, `euler`, `ddim`, `pndm` choose that
method. Not offered: `euler-a` and `dpm++2m-sde`, which made broken pictures
on a real model (owner's decision; `tasklist.md`), and `lcm`, which needs an
LCM-distilled model or an LCM-LoRA (a distilled model names it as its own).
An older record that names one of them still shows its name. `sampler` absent: the
entry's `defaults.sampler`, else `"auto"`. `karras_sigmas` absent: the
entry's `defaults.karras_sigmas` when the sampler that runs is the entry's
default sampler, else the model's own `use_karras_sigmas`
(`ImageSamplerChoice`; as `examples/StableDiffusion --sampler` without
`--karras-sigmas`). Of the offered ones only DPM++ 2M and Euler use it
(`csNNetKarrasSamplerMethods`: the methods that step at continuous sigmas).
The kept pipeline switches between images without reading a file
(`TWebUIStableDiffusionPipeline.SelectSampler` sets the library pipeline's
`Sampler` and `KarrasSigmas`, as the example does; no phase line).

Otherwise it submits a compute job of kind `image`, titled `Image · <start
of the prompt>`; `result` holds `checkpoint`, `stage`,
`generating_started_ms` and at the end `output`: `settings` are the checked
request (`prompt`, `width`, `height`, and `negative_prompt`, `steps`,
`guidance`, `seed`, `sampler`, `karras_sigmas` when sent), `info` is
`{"width", "height", "steps", "step_count", "guidance", "seed", "scheduler",
"sampler", "sampler_name", "karras_sigmas", "elapsed_seconds"}`:
`steps` the steps asked, `step_count` the denoising passes the pipeline ran
(`guidance` is the scale the pipeline applied: 1 when guidance was off)
(PNDM runs one more than asked), `scheduler` the scheduler class of the
checkpoint's `scheduler_config.json` (Stable Diffusion only; Qwen-Image's
pipeline names none), `sampler` the id of the method that ran ("auto" is
recorded as the method it ran, e.g. `pndm`), `sampler_name` its name on the
page ("DPM++ 2M"), `karras_sigmas` whether it sampled at Karras sigmas (the
three only for Stable Diffusion), `elapsed_seconds` the time of the whole
generation.
The output is a PNG (`SaveImageFromVolumeIntoPNGFile`): RGB for Stable
Diffusion, RGBA for Qwen-Image 2.1, whose VAE decodes an alpha channel.

Progress: one step per denoising pass with the detail `Step i of n`, where
`n` is the steps asked and `i` the passes scaled to it (so PNDM's extra pass
does not show as "Step 26 of 25"); `Reading the description` while the
prompt is encoded; `Preparing the model for this request` while a part is
read before the first step; `Preparing for the new size W × H` (also a
phase line) while Stable Diffusion rebuilds its networks for a new size;
`Finishing the image` during the VAE
decode and the PNG write. `generating_started_ms` is set again at the first
step. There is no step preview: neither pipeline offers a cheap one.

Load phases: `Loading <name>`, `Reading the settings`, `Running on CPU` (or
the OpenCL device), `Weights: <format of each part>`, then the parts the
family keeps, `Loaded <name>`. The
two families differ only in a `TWebUIImagePipeline` subclass:

| Family | Pipeline | Load | Per image |
| --- | --- | --- | --- |
| `stable-diffusion` | `TStableDiffusionPipeline`, int8 UNet and text encoder, FP32 VAE decoder | `LoadComponents(Width, Height)` at the first request's size, so the first image does not build twice: `Reading the text encoder`, `Reading the image network` (UNet), `Reading the image decoder` (VAE decoder); they stay loaded | Another size rebuilds the UNet and the VAE decoder from the weights in memory (one phase line `Preparing for the new size W × H`; no file is read, `WeightFileLoadCount` stays). A prompt longer than the text encoder's window reads the text encoder again (`Reading the text encoder`). `RandSeed := Seed xor $9E3779B9` first, as `examples/StableDiffusion` does, so the samplers that add noise at each step (Euler a, DPM++ 2M SDE, LCM; none is offered now) would draw the same noise again for the same seed. CFG runs when guidance is above 1, with the negative prompt or an empty one |
| `qwen-image-2.1` | `TQwenImage21Pipeline`, int4 transformer, int8 text encoder | Only checks `processor/tokenizer.json` | One-shot, as measured in its README: `Reading the text encoder`, `Reading the image network` (transformer), `Reading the image decoder`, each freed after its stage. Guidance above 1 encodes the negative prompt, an empty one included, as `examples/QwenImage` does with `--negative-prompt ""` (it reads the text encoder a second time), and each step then runs the transformer on both prompts; at guidance 1 a negative prompt is ignored. Stop takes effect between stages and at each step, not inside the read of a part |

A part that cannot be read (also one read for an image, Qwen-Image) fails
the job with `CheckpointLoadFailureText`; running out of memory says "This
computer ran out of memory while making the image. Choose a smaller size or
a smaller model."; another failure says "The image could not be made (...).
Change the description or choose a smaller size, then press Generate again."

Image entries in `GET /api/checkpoints/<id>` carry `limits`: `{"max_prompt_chars":
1000, "negative_prompt": true, "negative_prompt_needs_guidance": true,
"size_multiple": 8, "side_min": 8, "side_max": 1024, "pixels_max": 524288,
"steps_min": 1, "steps_max": 100, "guidance_min": 1, "guidance_max": 20,
"guidance_doubles_step_time": false, "seed_max": 2147483647, "samplers":
[{"id": "dpm++2m", "name": "DPM++ 2M", "uses_karras_sigmas": true}, ...],
"model_sampler": {"id": "pndm", "name": "PNDM", "karras_sigmas": false,
"notice": ""}}` (`ImageLimitsJSON`; `samplers` is `[]` and `model_sampler`
absent for Qwen-Image; `model_sampler` is `null` until the checkpoint's
configs are on disk; its `karras_sigmas` is the config's `use_karras_sigmas`,
its `notice` the library's `SamplerNotice`, empty unless the config asks for
something the sampler does not do, e.g. 'scheduler "KDPM2DiscreteScheduler"
has no sampler here; sampling with DDIM'), and
`defaults` `{"steps", "guidance", "width", "height"}`, with `"sampler"` and
`"karras_sigmas"` (the Karras setting the default sampler runs with) for
Stable Diffusion (`ImageDefaultsJSON`). The size multiple, the native side
and the model's own sampler with its Karras flag and notice are read once per
disk state of the entry (`ImageConfigFacts`, one record cached on the entry
under a lock and read again when the entry's files change), not per request;
each caller reads the record once.
Per family (`csWebUIImageFamilies` in `uwebuicheckpoints`):

| | `stable-diffusion` | `qwen-image-2.1` |
| --- | --- | --- |
| `size_multiple` | The pipeline's `VaeScaleFactor` from `vae/config.json` when the checkpoint is on disk, else 8 | 32 (`csQwenImage21ImageSideMultiple`) |
| `steps_min` | 1 | 2 (its README: `--steps 1` fails) |
| default steps | 25 (`examples/StableDiffusion`) | 18 (`examples/QwenImage`) |
| default guidance | 7.5 (the pipeline's `GuidanceScale`) | 1 (the pipeline's `GuidanceScale`: no guidance) |
| native side | The pipeline's `DefaultImageSize` (UNet `sample_size` times `VaeScaleFactor`) when on disk, else 512 | 1024 (its README's default 1024x1024) |
| `side_max`, `pixels_max` | 2 x the native side, 2 x its square | the same rule: 2048, 2097152 |
| `negative_prompt_needs_guidance` | true (CFG only above guidance 1) | true (`GuidanceScale` > 1 turns on true CFG) |
| `guidance_doubles_step_time` | false | true (two transformer passes per step) |
| `samplers` | DPM++ 2M, Euler, DDIM, PNDM, and the model's own (`"auto"`); Stable Diffusion 1.5's catalogue entry defaults to DPM++ 2M with Karras sigmas (owner's decision), its own is PNDM | none (`[]`) |

The catalogue's `defaults.steps` / `defaults.guidance` replace the family's;
`width` and `height` are the first size preset. `defaults.sampler` (an id
above or `"auto"`) and `defaults.karras_sigmas` are read only for a family
with samplers; the loader refuses them for Qwen-Image, refuses an unknown
sampler (`euler-a` and `dpm++2m-sde` included), and refuses `karras_sigmas: true` unless the default sampler is one
that uses it (`"auto"` does not count: the model's own is not known before
download). The client holds none of
these numbers.

### `POST /api/uploads`

Sends one image for a later job. The body is the raw bytes of the image file,
with `Content-Type: application/octet-stream` or `image/<anything>` and a
`Content-Length`. The page must always set `Content-Type:
application/octet-stream` itself: `fetch(url, {method: "POST", body: file})`
sends no type when `file.type` is empty, and a missing type stays refused
(415). Those two types are not CORS-safelisted, so another site's page could only
send them after a preflight, which this server never answers; the `Origin`
check applies too. `multipart/form-data` is refused (415) because a plain
HTML form on another site can send it.

Reply `{"now_ms": ..., "upload": {"id": "20261214-171702-123", "width": 640,
"height": 480, "bytes": 81234, "format": "jpeg", "has_alpha": false}}`:
`bytes` and `format` describe the file as it was sent; `has_alpha` is true
when a pixel is not fully opaque (then the stored PNG is RGBA). The id uses
the outputs scheme (`NewWebUITimeId` of `server/uwebuioutputs.pas`).

**Limits** (`server/uwebuiuploads.pas`):

| Constant | Value | Meaning |
| --- | --- | --- |
| `csWebUIMaxUploadBytes` | 32 MiB | Largest body; checked on `Content-Length` before the body is read |
| `csWebUIMaxUploadSide` | 4096 | Longest side in pixels |
| `csWebUIMaxUploadPixels` | 4,194,304 (2048 × 2048) | Most pixels |
| `csWebUIMaxWaitingUploads` | 10 | Uploads kept until a job takes them; the oldest goes first |
| `csWebUIUploadBodyTimeMs` | 120 s | The whole body must arrive within it (408 after); 32 MiB on 127.0.0.1 takes under a second, a remote browser needs about 2.3 Mbit/s |
| `csWebUIMaxJPEGScans` | 100 | Most scans in a progressive JPEG (decode time; see below) |

One upload is received, checked and stored at a time: the route's body slot
is taken before the body is read and given back when the request ends. The
decode runs on the HTTP thread, not on the compute lane, so an upload never
waits behind a model job. The pixel limits are a parameter of
`DecodeUploadedImage` and `TWebUIUploadStore.Add`; a caller may pass smaller
ones, never larger ones (the store uses the smaller of the two).

**Answers**:

| Status, `error.code` | When | Sentence |
| --- | --- | --- |
| 200 | Stored | |
| 400 `upload_empty` | No body | "The request held no image. Choose an image file, then send it again." |
| 400 `invalid_content_length` | `Content-Length` not plain digits | "The request stated its length in a form this program does not read. Send it again from this program's page." |
| 400 `body_incomplete` | The body ended before its `Content-Length` | "The image did not arrive completely. Check the connection, then send the image again." |
| 400 `not_an_image` | No known signature (text, TGA, anything else) | "This file is not an image this program can read. Choose a PNG, JPEG or BMP image." |
| 400 `image_format_not_accepted` | A known format this program refuses (table below) | "<Kind> cannot be read by this program. Save the image as PNG or JPEG, then choose it again." |
| 400 `image_damaged` | Structure check failed, or the reader raised | "This image file is damaged or incomplete, so this program cannot read it. Choose another file, or save this image again." |
| 400 `too_many_pixels` | A side over 4096 | "This image is W × H pixels; a side may be at most 4,096 pixels. Choose a smaller image, or make this one smaller first." |
| 400 `too_many_pixels` | More than 4,194,304 pixels | "This image is W × H pixels, more than the 4,194,304 pixels (2048 × 2048) this program takes. Choose a smaller image, or make this one smaller first." |
| 403 | Foreign `Host` or `Origin` | As every route |
| 405 | Not POST | `Allow: POST` |
| 411 `length_required` | No `Content-Length`, or chunked | "The request did not state its length. Send the file as one body with a Content-Length header." |
| 408 `request_timeout` | No byte for 30 s, or the body not whole within 120 s | "The image took longer than 2 minutes to arrive. Choose a smaller image, or check the connection, then send it again." |
| 413 `request_too_large` | `Content-Length` over 32 MiB | "This file is larger than 32 MB. Choose a smaller image, for example one saved as JPEG." ("MB" as the page writes sizes: 1024 × 1024 bytes) |
| 415 | Another `Content-Type`, or none | "The image was sent in a form this program does not take. Reload the page, then send the image again." |
| 429 `busy` | Another upload is in transfer | "Another image is being received. Wait until it has arrived, then send this one again." |
| 500 `upload_not_saved` | The PNG could not be written | "The image could not be saved in <folder>. Free some disk space or check the folder's rights, then send the image again." |

**Formats.** The format comes from the content, never from the type or a
name. The fcl-image 3.2.2 readers trust their headers: several allocate by
the size a header claims before anything checks it, and several write past
their buffers on a crafted file. So each accepted format first passes a
structure check (`CheckImageStructure`) that reads the claimed size and
refuses it before any pixel memory exists, and then exactly one reader runs
(`TFPCustomImage.LoadFromStream` would try every other reader after a
failure). The image class (`TWebUIBoundedImage`) checks the size again in
`SetSize`. Any exception of the reader is a 400.

| Format | Answer | Why |
| --- | --- | --- |
| PNG | Accepted | Checked: chunk lengths within the file, at most 100,000 chunks, `IHDR` first with a valid bit depth and colour type, one `PLTE` and one `tRNS` (with valid lengths) before the first `IDAT`, a `PLTE` before `IDAT` for palette images, `IEND` present, and `IDAT` data that inflates to exactly the image's rows (each Adam7 pass when interlaced). The reader allocates each chunk by its stated length, dereferences a missing palette, makes a palette for each `PLTE` and frees only the last (a leak per chunk), and leaves its line buffers unset when the zlib data ends early; CRCs catch other damage |
| JPEG | Accepted: baseline, extended and progressive Huffman frames, 8 bits, 1, 3 or 4 components | The marker walk reads the frame size before pasjpeg allocates by it (progressive files get whole-image buffers before `SetSize`), refuses other component counts (the reader overreads its line buffer), repeated frame component ids, scans that name a component twice or one the frame lacks (pasjpeg does not check; rows stay unwritten, so unset memory would be stored), more than 100 scans, and a file without its end marker (pasjpeg decodes a cut file with only a warning). Lossless, arithmetic-coded and hierarchical files (SOF3, SOF5 to 7, SOF9 to 11, SOF13 to 15, DHP) are a kind this program cannot read |
| BMP | Accepted: uncompressed 16, 24 and 32 bits | Palette BMPs (1 to 8 bits) hit a double free and a palette overflow in the reader; RLE writes past its line buffer; bit masks are read wrongly after V4/V5 headers. All pixels must be in the file (short reads are silent). The alpha of 32-bit BMPs is ignored (the reader inverts it) |
| PNM | Accepted: text P1, P2, P3 | Every number at most 6 characters (the reader writes past a `String[7]` otherwise). Binary P4 to P6 are refused: the 3.2.2 reader reads their pixels from the stream after its own read-ahead buffer took them, so it fails on every such file |
| PCX | Accepted: 1 bit (1 or 4 planes), 8 bits (1 plane with its palette, or 3 planes) | Lines must hold the width (the reader reads its line by the width); grey 24-bit files cost quadratic time and are refused. `TWebUIReaderPCX` frees the reader's line buffer when it raises (the 3.2.2 reader leaks it) |
| GIF | Refused | The LZW decoder writes past its line and its stack on crafted codes |
| TIFF, Photoshop | Refused | Allocations by tag counts and whole-image buffers before `SetSize`; RLE writes unchecked |
| TGA | `not_an_image` | No signature to detect it by; its palette code writes past its buffer |
| XPM | Refused | The palette size from the file is allocated before any check |
| XWD | `not_an_image` | No signature; colour counts from the file are allocated before `SetSize` |
| WebP, AVIF, HEIC, JPEG XL, PAM | Refused | No fcl-image reader |

What the checks cannot rule out: faults inside pasjpeg (an IJG 6b port
without range checks) and the zlib inflate code on crafted streams; a JPEG
whose entropy data is damaged decodes with warnings, not an error, so it may
be stored with wrong pixels; a bit changed in the pixels of a BMP, PNM or PCX
gives another valid image. A progressive JPEG costs time per scan: on a
2.2 GHz Xeon (one thread), 2048 × 2048 grey with 100 scans that hold little
data took 1.15 s; refinement scans full of data fill the 32 MiB at about 57
scans and take about 2.9 s (40 of them: 2.0 s). With the limit at 100,
a lower one (about 40) would keep every case near 2 s.

**Store** (`TWebUIUploadStore`, storage only; the route's transfer slot
belongs to `TWebUIUploadsFeature`): the image is decoded once, here, and
written as `<id>.png.tmp`, then renamed to `<id>.png`. At start the server
deletes the files of `<data>/uploads/` whose names the store writes
(`<id>.png`, `<id>.png.tmp` with an id of the outputs shape; the names are
collected first, then deleted) and prints how many; other files, folders and
anything behind a linked `uploads` folder stay. `Take(Id, Upload)`
hands an upload to a job once (the job deletes the file when it ends);
`Discard(Id)` deletes one. Both are thread-safe.

### `POST /api/upscale`

Image Enlarge: makes a picture twice as wide and twice as tall with the CAI
Super Resolution network (`server/uwebuiupscale.pas`), on the CPU (the
graphics-card setting does not apply; a change of the engine settings does not
reload this model, `EngineSettingKinds` is empty). Body, one source:

```jsonc
{"upload": "<id from POST /api/uploads>", "name": "photo.jpg",  // name: optional
 "model": "cai-super-resolution-2x"}                            // optional
{"output": {"kind": "image" | "upscale", "id": "<output id>"}, "model": "..."}
```

`model` absent or null: the recommended `upscale` entry. `name` is the file
name the user chose, for display only (1 to 255 characters once trimmed, no
control characters or text-direction marks); it is recorded with an upload
source and is never used as a file name. Answer: `{"now_ms", "job"}`, a
compute job of kind `upscale` titled "Enlarge · <name>" ("Enlarge · image
from Image" and "Enlarge · enlarged image" for an output source). Refusals
(`error.code`), checked in this order:

| Status | `code` | When |
| --- | --- | --- |
| 400 / 404 / 409 | `invalid_model`, `unknown_model`, `wrong_model`, `model_not_downloaded` | as the other features, with "image enlarge model" |
| 400 | `name_invalid` | `name` is not a usable display name |
| 400 | `source_missing` | neither `upload` nor `output`, or both |
| 400 | `source_invalid` | `output` is not `{"kind": "image" or "upscale", "id"}`, or `upload` is not a text |
| 404 | `source_unknown` | no such output: "This image was deleted. Choose another image." |
| 404 | `upload_unknown` | no such waiting upload: "This image is no longer on this computer. Choose the image again." |
| 400 | `image_too_large` | more than 4,194,304 pixels (2048 × 2048) or a side above 4,096 (the upload store's sentence, in pixels) |

The upload is taken (`TWebUIUploadStore.Take`) last; from then on it is used
once and deleted when its job ends, whatever the outcome (done, failed,
cancelled, cancelled while queued: `TWebUIJob.Finished`), and when the request
is refused after the take. An output source is copied, never changed.

Phases: the load adds `Loading <name>`, `Reading the model`, `Running on CPU`,
`Loaded <name>` (only when the model is not the loaded one: the loaded
checkpoint keeps one network built at 128 × 128 with the weights, so a
request reads no model file); each request adds `Reading the image` and
`Saving the image`. Progress: `step` / `step_count` count the parts (tiles),
`detail` "Enlarging part 12 of 48"; `generating_started_ms` is reset at the
first part, so the ETA counts parts only. Stop ends the job at the next part
and frees the image and the network of that request.

How it computes (as `examples/SuperResolution`): the image is read as RGB(A)
0..255, the colour mapped to x/64 − 2, the network run in 128 × 128 tiles
(`TiledNetCompute`, pad 6 input pixels dropped on each inner tile side,
overlap 0), mapped back with (y + 2) × 64, rounded and clamped to 0..255. Pad
6 is more than the network's receptive radius of 4.5 input pixels (3 before
its 2× step, 3 output pixels after it), so the tiles equal the whole-image
result (the selftest checks 70 × 50 in tiles of 32 against the whole image to
1e-4, and that pad 1 differs). A side below 128 gets a network of its own
size with the same weights (no file read), so a small image is computed whole,
never padded with pixels it does not have. Alpha: when a pixel is not fully
opaque the alpha channel is resized bilinearly (`MergeColorAndResizedAlpha`,
shared with `TRRDBNetUpscaler`) and the output is an RGBA PNG; else RGB.

Output: `<id>.png` in `outputs/upscale/` and the decoded input beside it,
`<id>.input.png` (written by the server: the upload store's PNG, moved, or the
source output's PNG, copied; the uploaded bytes are never served). The item:

```json
{"id": "20261214-101500-123", "kind": "upscale", "file": "20261214-101500-123.png",
 "url": "/files/upscale/20261214-101500-123.png",
 "input_url": "/files/upscale/20261214-101500-123.input.png",
 "companions": {"input": "20261214-101500-123.input.png"},
 "checkpoint": {"id": "cai-super-resolution-2x", "name": "CAI Super Resolution 2×"},
 "settings": {"source": {"kind": "upload", "name": "photo.jpg"}},
 "info": {"input_width": 20, "input_height": 12, "width": 40, "height": 24,
   "scale": 2, "tile_count": 1, "has_alpha": false, "elapsed_seconds": 0.05}}
```

`settings.source` is `{"kind": "upload", "name"?}` or `{"kind": "image" |
"upscale", "id"}` (an output enlarged again). The newest 200 are kept.
Failures (job `error`): an image that cannot be read; "This computer ran out
of memory while enlarging the image. Choose a smaller image."; a damaged or
other model file ("<name> could not be loaded (the file holds another
network). Its file <path> comes with this program and may be damaged: install
the program again."). The loader checks the file's structure line against the
layers `THistoricalNets.AddCAISuperResolution` builds (class and output size
of each layer, for the file's input size) before it reads the weights.

**The page** (`client/js/enlarge.js`, `DESIGN.md` "Image Enlarge"): a tile
"Image Enlarge" on Home and the screen `#enlarge`. The user chooses one image
(button, drop or paste); PNG and JPEG files go to `POST /api/uploads` as they
are, any other image the browser can open is drawn into a canvas and sent as
PNG, then `POST /api/upscale` gets the `upload` id and the file `name`. The
page refuses an image above `limits.pixels_max` or `side_max`, or a file above
`upload_bytes_max`, before any upload, with a sentence in pixels (and MB of
file), never memory. "Enlarge" on an image of the Image screen and "Enlarge
again" on a result post `{"output": {"kind": "image" | "upscale", "id"}}`.
The job shows like the other tasks (detail, ETA, Stop); the input from
`input_url` lies over the result with a slider that wipes between them, and
the sizes come from `info`. On the Models screen an entry with `bundled: true`
shows "Part of the program" and no Download or Delete; `disk_state`
`unusable` shows the entry's `unusable_message`.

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
4. That compute thread alone touches `TWebUICheckpointSlot`: at most one checkpoint in memory; `EnsureLoaded` unloads the previous one first, also when the same checkpoint was built with other engine settings (`IsLoadedWith` and `IsBuiltWithOther` read that on any thread). `EnsureLoaded`, `Unload` and `Current` raise `EWebUIWrongThread` on any other thread; only the slot's destructor (run after the workers are joined) skips the check.
5. One download worker thread runs download jobs, beside the compute job.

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
runs on the compute thread that owns it. The job loads the entry through
`BeginCheckpointLoad` (the loaded checkpoint is a `TWebUIChatCheckpoint` that
owns its `TChatEngine`), then makes a `TWebUIChatHTTPHandler` (a
`TChatHTTPHandler` whose `/v1/models` lists the chat entries on disk) for this
one request and calls its `HandleChatCompletions` or `HandleCompletions` (the
endpoint the outer router resolved), which writes the reply into the HTTP
thread's response. `TChatHTTPHandler` keeps the state of
one SSE stream in its fields, so one handler per request costs nothing and
shares no state. The HTTP thread must not return before the job finished.
When the job ends without having written anything (cancelled while queued,
failed while loading), the HTTP thread writes the JSON error.

Cancel reaches the engine through two events: `TChatEngine.OnPrefillStep`,
called before each prefill forward (a window of prompt ids, or one id; the job
shows the detail `Reading the message`), and `TChatEngine.OnDecodeStep`, called
once per sampled token before its text reaches `OnToken` (the job counts tokens
there, the `N tokens` detail). Both raise `EWebUIJobCancelled` when a cancel
was requested; `GenerateFromIds` resets its live state on that exception as on
any other, so the next request prefills from a clean cache. Jobs and loaded checkpoints keep
copies of what they need (catalogue, slot, `TChatOptions`), never the feature,
so the feature may be freed before the job system.

**Generation jobs (`server/uwebuioutputs.pas`)**: a job that
makes one output file subclasses `TWebUIGenerateJob` and supplies the loader
and the generate step; the base class does the rest in `Execute`: it calls
`BeginCheckpointLoad` (phases `Loading <name>`, the loader's phases,
`Loaded <name>`) with the engine settings in force when the job started and
the settings its `EngineSettingKinds` names (default none; Music and Image:
`use_graphics_card`, read in `LoadCheckpoint` through `OpenCLChoice` and
reported back with `NoteOpenCLOutcome`), sets `result.stage`, allocates the output id, passes the
temporary file name to `Generate`, publishes the file with its sidecar and
puts it in `result.output`. A failure inside `Generate` becomes
`GenerateFailureText(Reason)`; a cancel at any point leaves neither a
published file nor a `.tmp` file.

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

The POST route of such a job subclasses `TWebUIGenerateFeature`
(`uwebuioutputs`): its constructor names the endpoint, `CheckRequest` checks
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
the user; it is shown as is. `CheckpointLoadFailureText(Name, Reason)`
(`uwebuicheckpoints`) is the shared sentence for a loader that fails.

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
rest after `_` the name.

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

**Image (`server/uwebuiimage.pas`)**: `TWebUIImageFeature` serves
`POST /api/image`; `CheckImageRequest` holds the checks. One job class,
`TWebUIImageJob`, drives one pipeline object through the small
`TWebUIImagePipeline` abstraction (`Create(Folder, Options)` reads the configs
and selects the OpenCL device, `Load`, `Generate(Prompt, NegativePrompt,
Width, Height, StepCount, Guidance, Seed, Image)`, `SchedulerName`, and the
events `OnStage` and `OnStep`); `TWebUIStableDiffusionPipeline` and
`TWebUIQwenImagePipeline` translate their library pipeline's `OnPhase` and
`OnStep` into those events (`CreateWebUIImagePipeline(Family, ...)` picks
one). The job turns a stage into a phase line and a detail through
`ReportStep` (so the test delay and Stop apply), restarts the generating
clock at the first step, and writes the PNG with
`SaveImageFromVolumeIntoPNGFile` (`neuraldatasets`), which writes PNG
whatever the extension (the temporary name ends in `.png.tmp`;
`SaveImageFromVolumeIntoFile` now calls it for `.png`). The selftest runs
both families on the repository's tiny random-weight checkpoints
(`tests/fixtures/tiny_sd15`, `tests/fixtures/tiny_qwenimage21`); the tiny
Qwen-Image has no `processor/tokenizer.json`, so the selftest copies
`tests/fixtures/tiny_wordpiece_tokenizer.json` there (255 ids, below its
text encoder's 300): Qwen's own BPE tokenizer is not exercised.

## Browser side

`client/js/webui.js` is a plain script (no modules, no build step) that
defines `window.webui`, like `webui-shell.js`. Screen scripts are plain
scripts loaded after it.

| Name | Does |
| --- | --- |
| `webui.api.get(path, options)`, `.post(path, body, options)`, `.postFile(path, file, options)`, `.del(path, body, options)` | JSON request; every POST and DELETE carries `Content-Type: application/json` (a DELETE sends `body` only when one is given); `.postFile` sends a `Blob` as the raw body with `Content-Type: application/octet-stream` (Image Enlarge's upload). `options.cache` is the fetch cache mode (default `no-store`; the catalogue uses `no-cache`, so the browser asks with the ETag and an unchanged catalogue costs a 304); `options.signal` is an `AbortSignal` of the caller. Resolves the reply, rejects with `webui.ApiError` `{status, message, code, isConnectionError, isTimeout}` (`code` = the reply's `error.code`, `''` without one; `status` 0 = no answer, a cut-off answer, or no answer within `options.timeoutMs`, default 10 s; `0` = no timeout, for a request that waits on a job or on Hugging Face; the caller's abort rejects with `isAborted` true and never shows `#connection-lost`). `message` is the server's sentence without a leading exception class; a reply without one gives `webui.api.INTERNAL_ERROR_TEXT` ("The program could not do this. Try again; if it keeps failing, restart the program.") and the status goes to the console. `webui.api.plainMessage(text)` drops the class from a stream's error frame |
| `webui.watchJob(id, {onUpdate, onFinish, onError})` | Follows one job (`GET /api/jobs/<id>` every 300 ms, paused while the page is hidden): `onUpdate(job)` while it is queued or running, `onFinish(job)` once at the end, `onError(error)` for a real refusal (404); lost contact keeps polling every 3 s. Returns `{stop, pollNow}`. The task screens and the chat load use it |
| `webui.jobs` | Jobs store: polls `GET /api/jobs` each second while a job is queued or running, every 4 s otherwise; no polling while the tab is hidden, an immediate refresh when it shows again. `subscribe(fn(store, changes))`, `refresh()`, `cancel(id)`, `find(id)`, `active()`, `recent()`, `serverNow()`, `reset()` |
| `webui.onSystem(fn)`, `webui.system`, `webui.refreshSystem()` | Last `GET /api/system` (polled every 5 s, one request at a time). A new `started_ms` (the program restarted) empties `webui.jobs` (`reset()`), fires `webui:server-restart` on `document` (the task screens and Chat forget their jobs), then reads the new list |
| `webui.connection.subscribe(fn(isLost))` | `#connection-lost` (role `alert`, its text set again so it is spoken) shows when a request cannot reach the program and hides at the next answer ("Contact with the program is back." is announced). A request that only timed out does not show it |
| `webui.callListener(what, fn, args)`, `webui.JOB_OWNED_SCREEN_STATES` | Calls a listener so that its exception goes to the console and the other listeners still run; the screen states (`loading`, `generating`) a running job owns |
| `webui.setScreenState(name, state)` | Sets `data-screen-state` on `#screen-<name>` |
| `webui.cloneTemplate(id)`, `webui.cloneTemplateElements(id)` | Copy of a `<template>`'s first element / all elements |
| `webui.field(root, name)`, `webui.fillFields(root, {name: text})` | Find and fill `data-field` parts; text that did not change is not set again, so a `role="alert"` part is not read out again |
| `webui.setTextIfChanged(element, text)` | The same rule for one element |
| `webui.setDisabledReason(button, key, textOrNull)` | The only way to disable a submit button. Each caller uses its own `key` (the checkpoint panel uses `checkpoint`, the Chat screen `chat`); the button is disabled while any key has a reason, and the first reason sentence shows in the element its `aria-describedby` names. `true` disables without a sentence (a cause the page already shows, such as an empty message box). `null` clears the caller's reason. A button that is `disabled` in `index.html` stays so until the first call |
| `webui.setProgress(element, fraction)` | Progress bar; `null` = indeterminate |
| `webui.formatSettingValue(value, offValue)`, `webui.readNumberBox(box, isInteger)`, `webui.numberBoxReason(box, isInteger, where, emptyMeaning)` | Placeholder text of a model default ("0.7", "0 (off)" when it equals `offValue`); an "empty means the model's default" text box (`type="text"`, `inputmode="decimal"` or `"numeric"` for whole numbers, range in `data-min` / `data-max`) as `{value, isValid}`: one rule for every box, an optional sign and digits with at most one "." or one "," as the decimal mark ("1,5" is 1.5; a whole-number box refuses a decimal mark); anything else is invalid, not empty, and gets `is-invalid`; `value` is `null` when the box is empty or invalid; the plain reason for an invalid box from its label and range ("Top-k under Advanced must be a whole number from 0 to 2048, or empty for the model's default."; `emptyMeaning` replaces "the model's default"). Chat's settings, Speed and memory and the Advanced boxes and seed boxes of Music and Image use them; each disables its submit button with that reason |
| `webui.tooLongReason(subject, charCount, limit, advice)` | "The description has 1,001 characters; the limit is 1,000. Shorten it." (Speak, Music and Image) |
| `webui.defaultedSlider(slider, onInput)` | A slider whose default comes from the server: `.setDefault(v)` moves it only until the user moved it or `.setChosen(v)` wrote a remembered value. Speak's speed and Music's length use it |
| `webui.confirm({title, text, acceptLabel, cancelLabel, otherLabel})` | Shared confirm dialog; resolves `true` on accept (`'other'` for the third button `otherLabel` adds, `#confirm-dialog-other`), once the dialog has closed (an accept pressed while it still fades in closes it when it is shown). Then the focus goes back to the element that had it before, when it is still in the page and the caller did not move the focus |
| `webui.announce(text)` | Sentence for `#job-announcer` |
| `webui.setAlertText(element, text)` | Text of a `role="alert"` element, spoken on every call (emptied, the sentence 50 ms later; a newer call cancels the one on its way). The add dialog and the rename field of the Models pane use it |
| `webui.storage.get(key)`, `.getJSON(key)`, `.set(key, text)` | `localStorage` that never throws (a private window may refuse it): `null` for an absent or broken value; a refused write is dropped |
| `webui.GB` | 1024³, the unit `formatBytes` writes as GB |
| `webui.formatBytes`, `formatBytesOf`, `formatClock`, `formatDuration`, `formatEta`, `formatPercent`, `estimateSecondsLeft` | Text as `DESIGN.md` words it |
| `webui.jobProgressText(job)`, `jobElapsedText(job)`, `jobEtaText(job)`, `jobDisplayKind(job)`, `jobScreenHash(job)` | Job texts used by the Activity panel ("Starts after Image · cat (about 40 s left)" for a queued job), and the screen a row links to (`#checkpoints` for downloads and freeing memory) |
| `webui.renderPhaseLog(list, detailsPre, job, screenRules, maxLines)` | Plain lines of the job's `phases` (the screen's rules `{pattern, text}` first, then the common ones: a server line `Reading …` or `Preparing …` as it is, `Unloaded X` → "Taking X out of memory", `Loaded X` → "X is ready", `Loading X` → "Starting"; a line no rule matches is left out, a repeat is dropped): the last `maxLines` (default 4) in the phase log (`data-state` done / running / failed), every raw line in the Details `<pre>`. When the log is longer than `maxLines` and its first phase is `Unloaded X`, that line stays first and the last `maxLines - 1` follow |
| `webui.jobs.follow(id)` | A screen shows this job and announces its end itself; the Activity panel's announcement leaves it out |

`client/js/checkpoints.js` (loaded after `webui.js`) adds the store
`webui.checkpoints`. Its entries merge three replies into one object per
catalogue entry, in catalogue order:

```js
{ // GET /api/catalogue, read once per page load and again only when
  // catalogue_version of GET /api/system changes:
  id, group, group_name, variant, name, task, maker, description, size_bytes,
  ram_bytes, ram_bytes_is_lower_bound, licence, licence_kind, recommended,
  added_by_user, repo,
  // GET /api/checkpoint-states; an entry the reply leaves out is missing:
  state, disk_state, bytes_on_disk, job_id, download_error,
  // GET /api/checkpoints/<id>, only once fetchDetails(id) has read them:
  family, folders, voices, default_voice, sizes, limits, defaults, detailKey }
```

| Name | Does |
| --- | --- |
| `.fetch({rescan})` | `GET /api/catalogue` when `GET /api/system` names another `catalogue_version` (and at page load), then `GET /api/checkpoint-states` (`?rescan=1` at page load and each time the Models screen opens from another screen). It also runs when a download or load job starts or ends, when the slot changes in `GET /api/system`, and when the connection comes back; a call during a fetch runs one more after it |
| `.fetchDetails(id)`, `.hasDetails(entry)` | `GET /api/checkpoints/<id>` unless its details are here, on their way (one request per id) or failed since the last `.fetch`; resolves the entry. A reply sent under another `catalogue_version` is dropped; one whose disk state differs from a states reply that came while it was on its way is older and dropped too (the next render asks again). The details stay until `disk_state` or `bytes_on_disk` of the entry changes (`detailKey`), or the catalogue changes. The download and delete replies bring them too |
| `.entries`, `.reply`, `.find(id)`, `.byTask(task)`, `.recommended(task)`, `.onDisk(task)`, `.hasDownloads()` | The merged entries; the last `GET /api/checkpoint-states` (folder, `folder_bytes`, `free_bytes`, `loaded_checkpoint`); lookups through the indexes by id and by task (`byTask` returns the store's own array); `onDisk` = `disk_state` `on_disk` (loaded ones included); true while a download is queued or running |
| `.download(id)`, `.cancelDownload(id)`, `.remove(id)` | Start / cancel the download job; delete (unloads first when the entry is in memory, `.unloadIfLoaded(id, buttonLabel)`; while the unload waits for another task, `.notes[id]` holds "Waiting for <title> to finish before freeing memory." for the Models detail pane). A failed request's sentence goes to `.errorText(entry)` |
| `.addModel(body, signal)`, `.renameAdded(id, name)`, `.removeAdded(id, isKeepingFiles)` | `POST /api/added-models`, `POST /api/added-models/<id>`, `DELETE /api/added-models/<id>` (`{"keep_files": true}` with `isKeepingFiles`; unloads first like `.remove`; announces "<name> was removed." and the freed size). Each then calls `.applyListChange(reply)`: it reads `GET /api/catalogue` of the reply's `catalogue_version` at once (not at the next `GET /api/system`; a fetch on its way finishes first, and once a list is here, a catalogue reply of another version than the wanted one is dropped), then the states, applies `reply.checkpoint` and, with a `job`, reads `webui.jobs`; it resolves the reply once the store lists the change. The server has done the change by then, so when that reading fails the reply still resolves (the error goes to the console) and the next `GET /api/system` reads the list again; the Models pane of a route whose id is not listed yet waits for that newer list Recents and the remembered choice keep a removed id in `localStorage`, but `.recent` and `.selected` look ids up in the list, so it is skipped |
| `.progress(entry)` | `{fraction, bytesDone, bytesTotal, etaSeconds, file}` from the download job in `webui.jobs` |
| `.selected(task)`, `.select(task, id)` | The model the task uses, among those on disk: the remembered choice (`localStorage` key `webui.checkpoint.<task>`), else the recommended one, else the first; `null` when none |
| `.availability(task)` | `{state: 'ready' \| 'downloading' \| 'missing' \| 'unusable', entry}`; for `missing` the entry is `.offered(task)`; `unusable` when no model is on disk and the offered one is part of the program (`bundled`) |
| `.unusableText(entry)` | The entry's `unusable_message` (a bundled entry whose file is missing or damaged), a fixed sentence when the reply has none |
| `.groupOf(entry)`, `.offered(task)` | The entries of the entry's group (`group`; a version 1 entry is its own group); the entry the task's panel offers: the recommended one, or when it `needsMoreMemory` and its group has a size whose known `ram_bytes` fits, the largest of those (by download size) |
| `.needsMoreMemory(entry)`, `.stateText(entry)` | True when `ram_bytes` is above `total_ram_bytes`, both rounded to GB as the warning shows them (false when either is unknown); the state sentence of `DESIGN.md` ("Downloading · 42%", "Partly downloaded · 1.2 GB here", ...) |
| `.recent(task)`, `.noteUsed(task, id)` | The ids of the last five models used for the task that are still listed and on disk, newest first (`localStorage` key `webui.checkpoint.recent.<task>`); Chat notes its model when a reply starts, Speak, Music and Image when the server accepted the request |
| `.downloadJobHash(job)` | `#checkpoints/<task>/<id>` of a download job's entry (from `result.checkpoint_id`, or the `job_id` an earlier state reply named), else null; the Activity row links there |
| `.subscribe(fn(store))` | Runs after every change, and on every jobs poll while a download runs |

It renders the Home tiles, the model choice `#<screen>-checkpoint-choice` of
Chat, Speak, Music and Image (Image Enlarge has none) (`DESIGN.md` "Model choice": hidden without a model on disk,
plain text with one, a select with more, ordered in memory / recently used /
by name, a "More models" link; Chat's sits in its header and, below 576 px,
also in the settings panel), the
line `#<screen>-swap-note` above the submit button ("<name in memory> is in
memory now. Generate first replaces it with <name>, so the first result takes
longer.", shown in the `ready` state when another model is in memory,
recomputed on every store change and `GET /api/system`), and one panel per task
screen in `#<screen>-checkpoint-panel` (licence line before the Download
button; "Continue download (X of Y already here)" for a `partial` entry,
"Continue download (Y)" while less than half a megabyte is on disk; a
sentence under the progress that the download goes on while the program
runs). The panel sets
`data-screen-state` to `missing`, `downloading` or `ready` (it leaves `loading`
and `generating` to the screen's job), disables the submit button with a
reason while no model is on disk through `webui.setDisabledReason(button,
'checkpoint', text)` (so it never enables a button another script disabled),
and fires a `webui:checkpoint`
event (`detail` = the availability) on the screen element after each render,
but only once the entry's details are here: the panel asks for them
(`fetchDetails`) for the entry each task screen shows, and while they are on
their way a `ready` screen keeps what it shows and its submit button waits
without a sentence, so a screen never fills voices, sizes, limits or
defaults without them.

Hash routes (`client/js/webui-shell.js`): `#<screen>/<sub-path>` shows
`<screen>` and puts the sub-path in the screen's `data-route`; a hash that
names no screen is Home. After each change it fires `webui:route` on
`document` (`detail`: `{screenName, subPath, isScreenChange}`).
`isScreenChange` is true only when the screen itself changed; then its `h1`
takes the focus and the page scrolls to the top. `#checkpoints/chat`,
`/speech`, `/music`, `/image` and `/upscale` open the Models screen with that task chosen
(from another screen the search is emptied: "More models" and the panel's
"Choose another chat model" use it); `#checkpoints/<task>/<id>` and
`#checkpoints/all/<id>` also open that entry's detail pane (a row click sets
that hash, so Back closes the pane); `#checkpoints/add` opens the dialog "Add
a model from Hugging Face" over the list as it is (task, search and pane
stay); another sub-path is the plain Models screen with the task All.

`client/js/checkpoints-screen.js` (loaded after `checkpoints.js`) runs the
Models screen as `DESIGN.md` describes it: one list of groups (one group per
`group` of the catalogue, its entries the sizes). Per `catalogue_version` it
builds the groups once, each size with its lower-case search text, and one array
per sort order; a search or filter change then walks one of those arrays (no
sorting) and builds DOM only for the rows shown: the first 50 (plus 50 per
"Show more") and the local groups; rows are kept per group and reused. A store
change (download progress each second) redraws only the local rows, the disk
line and the open pane; a new catalogue or a new `total_ram_bytes` filters
again. The search waits 150 ms after the last key. The screen does nothing
while it is hidden. Filters other than the search and the task stay in
`localStorage` `webui.models.filters.v1`. A download started in the pane that
ends `done` becomes the model of its task and is announced ("<name> is now
used for Speak."). The pane of a model the user added has Rename and Remove
from list (`DESIGN.md`).

`client/js/checkpoints-add.js` (loaded after `checkpoints-screen.js`) runs the
dialog `#add-model-dialog` (`DESIGN.md`, "Add a model from Hugging Face"). The
route `#checkpoints/add` opens it, any other route closes it, so Back closes it
on a phone. Step 1 sends the text as typed to `POST /api/hub/inspect`; step 2
sends it again with the name to `.addModel` (`"download": true` for "Add and
download"; the job is followed as a download started in the pane, so it
becomes Chat's model when it ends). Neither request has the page's 10 s time
limit (the server bounds its Hub requests). The check has an
`AbortController`: Cancel, Escape, Back and a newer check abort it, and a reply
that still comes is dropped (`requestSerial`). The add is never aborted: once
sent, the server lists the model and may start its download, so while it runs
the dialog's Back and Add buttons, the name field and the licence box wait;
if the user closes the dialog meanwhile, the reply still follows the download
and announces "<name> was added." (a refusal: "<name> was not added. " and the
server's sentence), only the dialog shows nothing more. The
server's sentence goes under the field it concerns: in step 1 under the
name field; in step 2 `name_invalid` under the name, `licence_not_accepted`
under the licence box, any other under the result. The page never shows the
code. The page never guesses a licence class and shows no memory
estimate: an added model reads "Memory use not known".

`client/js/chat.js` (loaded after the vendored marked, DOMPurify and
highlight.js) runs the Chat screen:

| Part | Does |
| --- | --- |
| Conversations | One `localStorage` key per conversation, `webui.chat.conversation.v1.<id>` (`{id, title, isTitleSet, systemPrompt, createdMs, updatedMs, messages: [{id, role, text, state, error, tokenCount, tokensPerSecond, model, hasReasoning}]}`), and `webui.chat.open.v1` (the conversation open last). Each conversation and message is checked on load: bad messages are dropped, bad fields repaired, unreadable conversations removed. A reply saved while `streaming` (the partial text is saved every 3 s) loads as `stopped`. Another tab's change arrives through the `storage` event and replaces that conversation here, except the one this tab is writing a reply into. Newest first; title from the first user message until renamed. A full storage shows "This conversation was not saved." in `#chat-error`; a start-up that cannot read storage shows "The saved chats could not be read." with a "Reset chat storage" button |
| Sending | `POST /api/chat/load` first (screen state `loading`; the panel shows, while the load waits behind another task, "Starts after <title> (about 40 s left)" in `#chat-loading-wait`, then at most 4 plain lines made from the job's `phases`, "Reading the model files", "Preparing memory", ..., the time so far in `#chat-loading-elapsed`, and the engine's own lines under Details), then `fetch('/v1/chat/completions')` with `stream: true`, `stream_options.include_usage` and a new `request_id`, read with a stream reader that splits `data:` lines across chunks. The reply's job carries the `request_id` in `result`, so `chat.js` finds it in `webui.jobs`: while it is queued the reply reads "Waiting for <title> to finish"; while it loads the model again (another task took it out of memory) the loading panel shows its phases. The load and reply jobs are `follow`ed, so Activity does not announce them again. Stop sends `POST /api/chat/stop` with that `request_id`, aborts the fetch and cancels a running load job; the reply ends `stopped` with its partial text and Regenerate. The history sent leaves out a question whose reply has no answer text (stopped before any, reasoning only, or failed), so user and assistant turns alternate. `context_length_exceeded` and `request_too_large` show "This conversation is longer than the model can read. ..." |
| Settings | `localStorage` key `webui.chat.settings.v1`; only the values the user chose are sent (`temperature` from Creativity, `max_tokens`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`). The engine uses one sampler, top-k before top-p before min-p: filling one of the three boxes empties the other two, and the request sends those two as 0. Placeholders show `GET /api/chat/defaults/<id>` of the chosen model |
| Rendering | `marked.parse`, then `DOMPurify.sanitize` (images, forms, styles, embedded media, `id`, `name` and `data-*` attributes removed), then every `class` is removed except `language-*` on `<code>`, then each `<pre>` becomes a `tpl-code-block` highlighted with highlight.js when the language is known (the common build plus Delphi/Pascal). Clicks act only on `button[data-action]`, so reply text cannot trigger an action. Only the streaming message is redrawn, at most every 80 ms; a finished reply updates only its own element and a failed one is announced once through `#job-announcer`. Reasoning: see `GET /api/chat/defaults/<id>` |
| Focus | After Send, Stop and the end of a reply, focus returns to `#chat-input` unless it is in the settings panel or the conversation list |
| Keys | Enter sends, Shift+Enter starts a new line (the box's placeholder says so); in a message being edited Ctrl+Enter sends it again and Escape leaves it as it was |

`client/js/engine-settings.js` (loaded after `chat.js`) runs the Speed and
memory section of the settings panel `#chat-settings`. The panel sits at
page level, outside every screen. On `show.bs.offcanvas` the trigger's
`data-settings-scope` picks the scope: `engine` (the "Speed and memory
settings" link of Music and Image) sets `data-scope="engine"`, which hides
the `[data-settings-part="chat"]` parts with CSS and titles the panel "Speed
and memory"; any other trigger shows the whole panel, "Chat settings". Each
opening reads `GET /api/settings`. A radio or the switch posts its one field
at once; a prefill box posts on `change` after `readNumberBox` (range in
`data-min` / `data-max`, the tail's `max` from the reply) and two rules of
its own (the window is not 1; a tail of 2 or more is below the window); a
smaller window that leaves the tail too large sends the tail as 0 with it.
Changes are posted one after the other (one promise chain), so the last
choice wins. The reply renders the values, the graphics card sentence (a
program without OpenCL: the switch unchecked and disabled), the flags note
("The program was started with --cpu; a change here lasts until the program
stops.") and the reload note: "The model loads again with the next
message." (Music: "... next clip.", Image: "... next image.", from the
link's `data-settings-task`), only when `reload_pending` and
`loaded_checkpoint` is a model of that screen's task. While the panel is
open, each `GET /api/system` and each job state change reads the settings
again, so the note goes once the model loaded again. "Use the defaults"
posts every `default`. A refused change, or one that could not be saved,
shows the server's sentence in `#engine-settings-error`, which stays until
the next accepted change; the controls go back to the last values the
program reported.

### Task screens (`client/js/taskscreen.js`)

`webui.createTaskScreen(config)` runs the shared part of the Speak, Music,
Image and Image Enlarge screens; `client/js/speak.js` is the first user. Element ids follow
`DESIGN.md` with the screen prefix (`speak-form`, `speak-submit`,
`speak-stop`, `speak-progress`, `speak-phase-log`, `speak-phase-details`,
`speak-progress-text`, `-eta`, `-bar`, `speak-error`, `-title`, `-text`,
`speak-result-empty`, `speak-result-clip`, `speak-recent`, `speak-clip-list`).

| `config` key | Holds |
| --- | --- |
| `screen`, `task`, `kind`, `endpoint` | Id prefix, catalogue task, output kind, POST address (`speak`, `speech`, `speech`, `/api/speech`) |
| `readForm()`, `writeForm(values)`, `validate(values)` | The form as a plain object; set it back (remembered values, Reuse settings); the reason sentence that blocks submit, or `''` |
| `requestBody(values)` | The POST body, or a promise of it (Image Enlarge uploads the image first; a rejection shows its message in the error area); the component adds `model` (the selected checkpoint) |
| Optional: `formFocus()` | The form's element for the focus after Stop, a failure or a delete when the form has no text box (Image Enlarge: "Choose an image" or "Choose another image") |
| `renderResult(output, isNew)`, `renderItem(output)` | Fill the result area; return one list element. In the element the component wires `data-action="delete"`, `reuse-settings`, `open` (shows it in the result area), `play` (with `playerId`) and `download` (an `<a>`: `href`, `download`), each when present |
| Optional: `playerId` | The `<audio>` of an audio screen (`speak-player`, `music-player`): the component sets its source for the output shown, plays a new output once, plays a row's clip on `data-action="play"`, and empties it when its clip is deleted |
| Optional: `seedLineId`, `useSeed(seed)` | The result's seed line (`music-result-seed`, `image-result-seed`): the component shows it with "Seed 123456" in its `data-field="seed"` part when the output's `info.seed` is a whole number, else hides it; its `data-action="use-seed"` button calls `useSeed(seed)` (the screen sets its seed control to Fixed with that number and returns the element to focus), then saves and checks the form |
| `fileName(output)` | The name of a saved file (`speech-<id>.wav`) |
| `submitLabel`, `failureTitle`, `deleteTitle`, `deleteText(output)`, `keptText(maxKept)` | Words: the submit button's label, the error title ("The clip was not made."), the confirm dialog, the sentence under the list ("This computer keeps your newest 200 clips; older ones are deleted automatically.") |
| Optional: `phaseRules`, `progressText(job)`, `stoppingText`, `renderProgress(job)` | Screen phase rules; the step wording ("Speaking part 2 of 3"); the text after Stop ("Stopping…"); a replacement for the whole progress rendering |
| Optional: `settingsFromOutput(output)` | What Reuse settings writes into the form, from the whole output (Image: settings plus checkpoint and the resolved seed); default `output.settings` |
| Optional: `resultActionIds: {reuse, remove}` | Buttons of the result panel that act on the output shown there (Image: `image-reuse-settings`, `image-delete`; Speak and Music: `speak-delete`, `music-delete`); `#<screen>-download` (the Save link) is set for every shown output |
| Optional: `onDelete(output)`, `doneAnnouncement`, `deletedAnnouncement`, `deleteFailureTitle`, `resultBodyId`, `recentId`, `recentListId`, `focusAfterDoneId` | Called after each delete (Speak empties the player when it holds that clip); announcements; ids that differ from the clip layout (Image: `image-result-figure`, `image-recent`, `image-gallery`, `image-result-image`) |

`createTaskScreen` returns `{validate, rememberForm, showError(title, text),
sendBody(body), showResult(output, isNew), reuseSettings(output),
deleteOutput(output, button), refreshRecent(), currentOutput(), outputs(),
isBusy()}`. `sendBody` starts a job with that body, not from the form (Enlarge
again); a job the screen shows gives way to the new one, and its result is
listed when it ends.

What it does: remembers the form in `localStorage` (`webui.taskscreen.<screen>.form.v1`)
and restores it; validates on every input through
`webui.setDisabledReason(submit, 'form', ...)` (no sentence of its own while
the checkpoint panel shows one); Ctrl+Enter submits; posts, then follows the
job with `webui.watchJob` (`GET /api/jobs/<id>` every 300 ms, paused while the
page is hidden; lost contact keeps the job and polls again, only a real
refusal such as 404 ends it) and sets `data-screen-state` to `loading` or
`generating` from `result.stage` (a queued job shows as `generating` with
"Starts after <title> (about 40 s left)"); the loading panel shows the time so
far in `#<screen>-loading-elapsed` (not live); a reply without a job shows a
plain error. On `webui:server-restart` it forgets its job and the jobs it saw
end; a job it showed ends in the error area ("The program was restarted,
which ended it. ..."). It shows the phase log, the
step text in `#<screen>-progress-text` (the only live region of the progress),
elapsed time and ETA in `#<screen>-progress-eta` (not live; the ETA counts
from `generating_started_ms`), and the bar (indeterminate at 0). Stop cancels
the job; while `cancel_requested` is set the step text reads `stoppingText`
and Stop stays disabled. At the end: `ready` with the new output (and
`renderResult(output, true)`), `failed` with the job's error sentence, or
`ready` after a cancel; one announcement (the screen's own; `webui.jobs.follow`
keeps the Activity panel quiet). Then it follows the next running job of its kind,
if any. A request the server refuses, or a lost connection, shows the
server's sentence in the error area. On a phone (below 768 px) it scrolls
`#<screen>-progress` into view after submit (smoothly unless the system asks
for reduced motion). Focus: Stop after a submit from
the form; after the job the player (`focusAfterDoneId`), or Speak after Stop
or a failure; after a delete the next row (else the previous one, else the
text box). After a reload (or in another tab) it finds the running job of its
kind in `webui.jobs` and follows it; a job of its kind that another tab
finished reloads the list. The recent list is `GET /api/outputs/<kind>`, 20 at
a time: "Show more" (`#<screen>-recent-more`) loads the next 20 until every
kept output is listed; `#<screen>-recent-note` holds `keptText(max_kept)`.
Delete asks through `webui.confirm`.
`webui.taskScreen.audioClipRow(output, {excerpt, detail, duration})`,
`.clipDuration(seconds)` ("0:06", at least 0:01), `.excerpt(text, maxChars)`
(one line, at most 80 characters with "…") and `.playQuietly(player)` (a
refused autoplay is ignored) serve the two audio screens.
`webui.taskScreen.advancedSettings(prefix, fields)` serves Music and Image:
the Advanced number boxes `fields` (`[{key, inputId, isInteger}]`; empty =
the model's default) and the Random / Fixed seed (`#<prefix>-seed-random`,
`-seed-fixed`, `-seed`). It returns `{applyLimits(limits, defaults)` (box
ranges from `limits.<key>_min` / `_max`, the defaults as placeholders, the
highest seed), `read(values)`, `write(values, isOtherSet)` (opens Advanced
when a value is set), `reason(values)`, `addToBody(values, body)` (only the
typed values; a Random seed is left out) and `useSeed(seed)}`.

```js
var musicScreen = webui.createTaskScreen({
  screen: 'music', task: 'music', kind: 'music', endpoint: '/api/music',
  submitLabel: 'Generate', failureTitle: 'The music was not made.',
  deleteTitle: 'Delete this clip?', deleteText: function (output) { ... },
  keptText: function (maxKept) { return 'This computer keeps your newest ' + maxKept + ' music clips; older ones are deleted automatically.'; },
  fileName: function (output) { return 'music-' + output.id + '.wav'; },
  readForm: ..., writeForm: ..., validate: ..., requestBody: ...,
  progressText: function (job) { return job.state === 'running' ? job.detail || '' : ''; },
  playerId: 'music-player',
  renderResult: function (output) { /* the caption; the component fills the player */ },
  renderItem: function (output) {
    return webui.taskScreen.audioClipRow(output, {excerpt: webui.taskScreen.excerpt(output.settings.prompt),
      detail: output.checkpoint.name, duration: webui.taskScreen.clipDuration(output.info.duration_seconds)});
  }
});

// Image: cards with data-action="open", reuse from the whole output.
webui.createTaskScreen({
  screen: 'image', task: 'image', kind: 'image', endpoint: '/api/image', ...,
  resultBodyId: 'image-result-figure', recentListId: 'image-gallery',
  focusAfterDoneId: 'image-download', seedLineId: 'image-result-seed',
  resultActionIds: { reuse: 'image-reuse-settings', remove: 'image-delete' },
  settingsFromOutput: settingsFromOutput,   // prompt, size, model, info's steps, guidance, seed
  renderItem: function (output) { var card = webui.cloneTemplate('tpl-image-card'); ...; return card; }
});
```

Speak (`client/js/speak.js`): the voice list comes from the `webui:checkpoint`
event's entry (`voices` of its details; the default voice first; once the model is on disk
only the voices whose file is on disk; a remembered voice that is not in that
list gives way to the default voice, and the stored form is corrected), the
slider range, the default speed and the text limit come from the entry's
`limits` and `defaults`, the speed shows as "1.3×", the newest clip plays once
when it is made, a row's play button shows that clip in the result area and
plays it, the saved file's name is `speech-<id>.wav`, and a row shows the
excerpt, the voice name and the duration. `#speak-result-note` ("Some
words could not be spoken and were skipped.") shows when the clip's
`info` reports `truncated`, `skipped_symbols` or `unknown_word_count`.

Image (`client/js/image.js`): the size buttons come from the chosen model's
`sizes` (`tpl-image-size-option`; the outline class from the side ratio; a
model without presets shows its default size), and a chosen size stays when
another model has the same one. Steps and guidance are Advanced boxes and
the seed control of `advancedSettings`; "Leave out of the image" is shown
when `limits.negative_prompt` is true. While the form holds a negative
description and the guidance it asks (the box, else the default) is 1 or
less, `#image-negative-prompt-help` says '"Leave out of the image" is used
only when Guidance is above 1.' (`negative_prompt_needs_guidance`); while
guidance is above 1 for a model with `guidance_doubles_step_time`,
`#image-guidance-time` says "Guidance above 1 about doubles the time for
each step." For a model whose `limits.samplers` is not empty,
`#image-sampler-box` shows the select `#image-sampler` ("Model's own (PNDM)"
first, then the offered samplers by `name`; the option of `defaults.sampler`
ends with " (default)", the model's own then reads "Model's own: PNDM
(default)"). An offered sampler that runs exactly as the model's own (its id
is `model_sampler.id` and it does not use Karras sigmas, e.g. PNDM for
Stable Diffusion 1.5) is not listed again; a stored or reused choice of it
shows as the model's own (the API still takes the id). While the model's own
is shown and `model_sampler.notice` is not empty, `#image-sampler-notice`
says "This model's own settings ask for more than this program does
(<notice>)." The checkbox `#image-karras` is enabled only for a sampler whose
`uses_karras_sigmas` is true; it shows the user's choice, else the Karras
setting the server applies (`defaults.karras_sigmas` for the default
sampler, the model's own for another). The user's Karras choice belongs to
the sampler it was made for: it is dropped when the shown sampler changes
(another sampler, another model, new catalogue defaults), and a choice equal
to what the server would apply is no choice, so all-default settings do not
open Advanced. The body sends `sampler` only when it is not the default and
`karras_sigmas` only for a kept choice. The form remembers `sampler`,
`karras` ('' = the default) and `karrasSampler` (the sampler the choice was
made for). The body sends the chosen
preset as `width` and `height`. The progress text is the server's detail
("Step 12 of 25"). The result figure sets the image's `width` and `height`
from `info` before its `src`, so the page does not jump while it loads, `alt`
to the prompt, the caption to the prompt and "512 × 512 · 25 steps · DPM++
2M Karras · took 1 min 12 s" (`info.sampler_name`, " Karras" when
`info.karras_sigmas`); the seed line is the shared one. Reuse settings (the figure's
button and each card's) selects the image's model when it is on disk and
writes the prompt, the negative prompt, the size, `info.steps`,
`info.guidance`, `info.sampler`, `info.karras_sigmas` and `info.seed` as Fixed
(a record without `info.sampler` but with `info.scheduler` was made before
samplers were recorded, with the model's own, so it chooses "Model's own";
a record naming a sampler that is no longer offered, e.g. Euler a, chooses
the default sampler and says so in `#image-reuse-note`: "This image was made
with Euler a, which is no longer offered; Sampler under Advanced was set to
the default."); when that model is not on disk it
writes only the prompt, the negative prompt and the seed and says so under
the description (`#image-reuse-note`: "The model of this image is not on
this computer; the other settings were left as they are."). A gallery card's image button
(click, Enter or Space) shows that image in the figure and scrolls it into
view. The saved file's name is `image-<id>.png`.

Music (`client/js/music.js`): the slider range and default length, the
ranges of the Advanced boxes and their placeholders come from the entry's
`limits` and `defaults` (a length the user moved, or a remembered one, is
kept when the details arrive again); the length shows as "10
seconds" with the hint "A longer clip takes longer to make." (the number of
decode steps grows with the frames); an empty Advanced box is not sent, so
the model's default applies; the seed box is enabled only while Fixed is
chosen, and Random sends no seed; Advanced opens by itself after a reload
when it holds values. A box holding text that is not a number in range
keeps Generate disabled with its reason. The progress text is the job's
`detail` ("6 of 10 seconds of music made", "Preparing the model for this
request" whenever the prompt's token count or the length changes, "Finishing
the clip"); the result shows "Seed 123456" with "Use this seed" (Advanced
opens, Fixed is chosen, the seed box gets the number and the focus); a row
shows the excerpt, the checkpoint name and the duration; the saved file's
name is `music-<id>.wav`. The design has no "Reuse settings" for Music.

Image Enlarge (`client/js/enlarge.js`): no form values; the chosen file is read with `createImageBitmap` (size, and a
preview of at most 1024 px drawn into a canvas and shown as a `data:` URL,
since the page's `img-src` does not allow `blob:`); its first bytes decide
whether it goes as it is (PNG, a JPEG without an Exif orientation other
than 1) or as PNG from a canvas (the bitmap is already upright). The limits
come from the `webui:checkpoint` event's entry. The progress text is the
job's `detail`. The result figure lays `input_url` over `url`; the range
input sets `--enlarge-wipe`, which cuts the input with `clip-path`. It sets
`webui.enlarge.enlargeOutput(kind, output)`, which `image.js` calls for
"Enlarge" (`#image-enlarge` and each card's `data-action="enlarge"`): it
switches to `#enlarge` and sends `{"output": {kind, id}}`. A saved file is
named after the chosen file ("photo-enlarged.png").

Listeners (jobs, system, connection) run inside `try`/`catch`: one that throws
is logged to the console and the others and the polling go on.

`webui.js` draws the job indicator (its `aria-label` always says it all:
"Activity: Download MusicGen Small, 42%" / "Activity: nothing is running";
the short progress shows from 576 px, the title from 1200 px), the Activity
panel (each row's title links to its screen; "Stop" or "Cancel download"),
`#job-announcer` and the status line by itself. They do not show `phases`; the screens that show a job's phases read them
from the job. No `data-example` content is left in `index.html`.
