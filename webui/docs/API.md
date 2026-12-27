# Web UI HTTP API

Every HTTP endpoint of `WebUIServer`: the request and reply fields, the error
codes and their sentences, the job records and the output records. The page
in `client/` uses these endpoints; another program on this computer may use
them too. The request checks every route passes are in
[`SECURITY.md`](SECURITY.md#request-checks); the catalogue file format is in
[`CATALOGUE.md`](CATALOGUE.md). Paths such as `server/` are relative to the
`webui/` folder.

## Contents

- [Conventions](#conventions)
- [Static files](#static-files)
- [System and settings](#system-and-settings)
- [Jobs](#jobs)
- [Models](#models)
- [Chat](#chat)
- [Outputs](#outputs)
- [Speak, Music and Image](#speak-music-and-image)
- [Uploads](#uploads)
- [Image Enlarge](#image-enlarge) (and Video Enlarge)
- [Image Edit](#image-edit)
- [Transcribe](#transcribe)
- [Cut Out](#cut-out) (and Video Cut Out)
- [Colorize](#colorize)
- [Blur Background](#blur-background)
- [Find Objects](#find-objects)
- [Erase](#erase)
- [Translate](#translate)
- [Describe Pictures](#describe-pictures)
- [Sort Texts](#sort-texts)
- [Make a Table from Texts](#make-a-table-from-texts)
- [Predict a Column](#predict-a-column)
- [Forecast a Column](#forecast-a-column)
- [Find Duplicates](#find-duplicates)
- [Match Two Tables](#match-two-tables)
- [Put Tables Together](#put-tables-together)
- [Label Texts from Examples](#label-texts-from-examples)
- [Group Rows](#group-rows)
- [Find Unusual Rows](#find-unusual-rows)
- [Totals of a Table](#totals-of-a-table)
- [Find Similar Photos](#find-similar-photos)
- [Search by Meaning](#search-by-meaning)
- [Find Photos by Words](#find-photos-by-words)
- [Make an Animated GIF](#make-an-animated-gif)
- [Moving 3D Photo](#moving-3d-photo)
- [Datasets](#datasets)
  - [Transform an image dataset](#post-apidatasetsidtransform)
- [Classifier training](#classifier-training)
  - [Save a classifier to a file](#get-apiclassifiersmodel-idfile)
  - [Add a classifier from a file](#post-apiclassifiers)
- [Networks built by hand](#networks-built-by-hand)
- [Classify](#classify)
  - [Show where a classifier looked](#post-apiclassify-explanation)
  - [Check a classifier with the held-out pictures](#post-apiclassifier-check)
- [Synth](#synth)
- [Sound check](#sound-check)
- [Sound loudness](#sound-loudness)
- [Sound mix](#sound-mix)
- [Sound noise](#sound-noise)
- [Sound cut](#sound-cut)
- [Sound effect](#sound-effect)
- [Coder](#coder)
- [Debug](#debug)

## Conventions

JSON replies are `application/json`. A known address asked with a method it
does not accept is 405 with an `Allow` header (`POST /api/system` → `Allow:
GET`); an unknown address is 404. Errors use the `neuralchathttp`
envelope `{"error": {"message": "...", "type": "invalid_request_error" | "server_error"}}`;
the message is two plain sentences (what happened, what to do next).
Times are milliseconds since 1970-01-01 UTC (`Date.now()` scale); `now_ms` is
the server clock, so the client measures elapsed time on the server's clock.

A **model** is what the page offers for a task, such as "Qwen2.5 0.5B
Instruct"; the files it is made of are its **checkpoint**. The code and this
document say checkpoint (ids, classes, units); the visible text says model.
In JSON, requests name a `model` (`"model": "<id>"`) and replies describe a
`checkpoint` (`"checkpoint": {...}`, `"checkpoints": [...]`).

## Static files

| Request | Answer |
| --- | --- |
| `GET`/`HEAD /...` | File below the client folder; `/` and paths ending in `/` serve `index.html` |
| `GET`/`HEAD /files/...` | File below `<data>/outputs/` |

The checks on the path, the content types, ranges and size limits are in [`SECURITY.md`](SECURITY.md#files-served).

## System and settings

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
  "precision": "int4", "graphics_card_state": "not_checked",
  "loaded_checkpoint": {"state": "empty", "id": null, "name": null},
  "catalogue_version": "3f0c2a9e5b1d7c44",
  "ffmpeg": {"available": true, "mp3_encoder": true, "version": "6.1.1-3ubuntu5",
    "path": "/usr/bin/ffmpeg", "unavailable_text": null, "mp3_unavailable_text": null,
    "ffprobe_path": "/usr/bin/ffprobe", "video_encoder": true,
    "video_unavailable_text": null, "transparent_video_unavailable_text": null}
}
```

`catalogue_version` is the one of `GET /api/catalogue` (a feature adds its
fields through `TWebUIFeature.AddSystemFields`).
`process_rss_bytes` and `total_ram_bytes` are `null` where `/proc` is missing
(not Linux). `precision` is the one the next Chat model loads with (`int4`,
`int8` or `fp32`; start-up flags included). `graphics_card_state` is the
`graphics_card.state` of `GET /api/settings`. `loaded_checkpoint.state` is `empty`, `loading` (`id` set, `name`
null) or `loaded`. `started_ms` is when this run of the program started; the
client compares it to notice a restart. Job ids rise by 1 within a run and have at most 9 digits; each
start begins at another number, so an id of an earlier run answers 404.

`ffmpeg` is the search for the program ffmpeg made once at start (the
start-up line says `cannot be used; Save as MP3 is off.` with the reason when
it fails)
(`server/uwebuiffmpeg.pas`, `--ffmpeg` in [`RUNNING.md`](RUNNING.md#command-line-options)):
`available` (it ran and answered `-version`), `version` (from its first
line), `path` (the program used; null when none), `mp3_encoder` (its
`-encoders` list has `libmp3lame`). `unavailable_text` says why ffmpeg cannot
be used and `mp3_unavailable_text` why MP3 files cannot be made (no ffmpeg,
or no `libmp3lame`); both are null when nothing is missing. The page shows
`mp3_unavailable_text` under its disabled "Save as MP3". The videos of
Image Enlarge, Cut Out, Find Objects and Transcribe need more: `video_encoder` (the `-encoders` list has `libx264`; `aac` is needed
too) and `ffprobe_path` (the `ffprobe` in the folder of the ffmpeg used,
answering `-version` with "ffprobe version "; null when it does not);
`video_unavailable_text` is the sentence when any of the three is missing
(ffmpeg's own sentence when ffmpeg is missing), null otherwise. The page shows
it under the disabled "Choose a video". `transparent_video_unavailable_text`
is null when Video Cut Out can also make its see-through WebM (the
`-encoders` list has `libvpx-vp9` and `libopus`), else the sentence why not
("The ffmpeg on the server (/usr/bin/ffmpeg, version 6.1.1) cannot make
videos with transparency: it was built without the VP9 encoder libvpx-vp9.
Install an ffmpeg that has libvpx-vp9 (most packages do), then start this
program again.", the same for `libopus`, or the video sentence); the MP4 is
made either way.

### `POST /api/system/dependencies`

Send `{}` to check the server again. The response has the same fields as
`dependencies` in `GET /api/system`, which always reports the startup checks.

```json
{
  "os": "linux",
  "ffmpeg": {"available": true, "version": "6.1.1-3ubuntu5",
    "detail": "FFmpeg, ffprobe and the required audio and video encoders are available."},
  "openssl": {"available": true, "version": "OpenSSL 3.0.13 30 Jan 2024",
    "detail": "The server can load the OpenSSL libraries for HTTPS."}
}
```

`os` identifies the server platform (`linux`, `windows`, `macos` or `other`).
An empty `version` means the server has no displayable version.
The server repeats the startup FFmpeg search and checks described above.
FFmpeg availability requires a version response. Missing encoders or ffprobe
affect individual features. The OpenSSL check calls Free Pascal's
`InitSSLInterface` for the HTTPS libraries, without running a command or
contacting a remote server. It reuses libraries already in memory.
Restart WebUIServer after changing dependencies to update media features,
the process environment and loaded libraries.

A simultaneous check returns 429 `busy`. For two seconds after a check,
the server returns its result without starting more processes.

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
`in_use` (`detail`: the load's description, "OpenCL on <platform> /
<device>" with what the task adds, e.g. Speak's " (stage A; stages B and C on
the CPU)") or `unusable` (the last load found no usable device, or the
device could not take the model, and used the CPU; `detail` says why). A
program built without OpenCL reports `not_built` whatever the setting. `reload_pending` is true when the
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
500 `settings_not_saved`. A change while a job runs is accepted (see "When they apply" in
[`RUNNING.md`](RUNNING.md#engine-settings)).

## Jobs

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
| `kind` | `download`, `load`, `unload`, `chat`, `speech`, `music`, `image`, `upscale`, `transcript`, `cutout`, `colorize`, `blur`, `detect`, `erase`, `translation`, `describe`, `training`, `classify`, `classify_explanation`, `dataset_transform`, `classifier_check`, `sort_texts`, `text_table`, `column_prediction`, `forecast`, `find_duplicates`, `match_tables`, `stack_tables`, `text_labels`, `group_rows`, `unusual_rows`, `table_totals`, `similar_photos`, `text_search`, `photo_search`, `animated_gif`, `moving_photo`, `sound_check`, `sound_loudness`, `sound_mix`, `sound_noise`, `sound_cut`, `sound_effect` (compute lane), `dataset_download` (an image, text or chat dataset on the download lane), `debug`. The client shows `dataset_download` as `download`, `download` and `load` as themselves, `unload` as `load`, every other kind as `generation` |
| `lane` | `compute` or `download` |
| `state` | `queued`, `running`, `done`, `failed`, `cancelled` |
| `fraction` | 0..1, or `null` when unknown |
| `step`, `step_count` | Step i of n; `step_count` 0 = the job counts no steps |
| `detail` | Short text: current file, "96 tokens" |
| `phases` | Append-only phase log, oldest first ("Unloaded X" always before the new load's lines); at most 200 lines |
| `queue_position` | 1 = next to start on its lane; 0 when not queued |
| `error` | Failure sentence when `failed` |
| `result` | Object the job fills: `output` (the published file), `checkpoint` (`{id, name}`; a job that makes an output has it from its submit on, so a waiting job names its model), `stage` (`loading` / `generating`) of generation and chat jobs, `request_id` of a chat job whose request named one; a `training` job's fields are under [Classifier training](#classifier-training), a `classifier_check` job's under [its route](#post-apiclassifier-check), a `classify_explanation` job's under [its route](#post-apiclassify-explanation), a `sort_texts` job's under [its route](#post-apisort-texts), a `text_table` job's under [its route](#post-apitext-tables), a `column_prediction` job's under [its route](#post-apipredict-column), a `forecast` job's under [its route](#post-apiforecast) |
| `bytes_done`, `bytes_total` | Bytes of a transfer (`ReportTransfer`); `null` for a job that reports none |
| `bytes_per_second`, `eta_seconds` | Rate over the last 8 s of the transfer, and the seconds left at that rate; `null` while the job is not running, in its first second, or reports no bytes |

### `GET /api/jobs/<id>`

`{"now_ms": ..., "job": job}`; 404 for an unknown id (`<id>` is decimal
digits only) or a job pruned from the history.

### `POST /api/jobs/<id>/cancel`

`{"now_ms": ..., "job": job}`. A queued job ends as `cancelled` at once; a
running job gets `cancel_requested`, its cancel target is called (first
request only), and it ends at its next check. A cancel that arrives before the
job finishes always ends it as `cancelled`, whatever `Execute` then does, but
for a job whose work is complete and only being saved (`EndCancel`: a
classifier training once its last epoch ended): its earlier cancel request is
dropped (`cancel_requested` false again, the job ends `done`) and a later one
answers 409 as for a finished job. 404
for an unknown id, 409 when the job has already finished. The page shows
the jobs as "Activity" and never uses the word "job".

## Models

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
   "name": "Qwen2.5 3B Instruct", "task": "chat", "family": "chat-engine", "maker": "Qwen",
   "description": "...", "size_bytes": 6179002426, "ram_bytes": 14000000000,
   "ram_bytes_is_lower_bound": false, "ram_bytes_fp32": null,
   "licence": "Licence: research and non-commercial use only (Qwen Research).",
   "licence_kind": "non-commercial", "recommended": false,
   "added_by_user": false, "bundled": false, "trained_by_user": false,
   "repo": "Qwen/Qwen2.5-3B-Instruct",
   "can_edit": false, "takes_video": false, "takes_words": false}]}
```

`catalogue_version` is the first 16 hex digits of the MD5 of every catalogue
file read, in load order (name and text): it changes whenever any field of
any entry may have changed, also those only in `GET /api/checkpoints/<id>`
(sources, voices, sizes, defaults), and when a file is only reformatted.
With models the user added, it is the first 16 hex digits of the MD5 of that
value and their `added-models.json` items, so it changes on each add, rename
and remove and comes back when they are all removed.
`variant`, `maker`, `licence_kind` (version 1 files), `licence`,
`ram_bytes` and `ram_bytes_fp32` are null when not given. `repo` is the first source's repository,
null for a model that is part of the program; `bundled` is true for such a
model (see `bundled_file` in
[`CATALOGUE.md`](CATALOGUE.md#models-that-are-part-of-the-program-bundled_file)): the page shows no Download or Delete button for
it and says "Part of the program" instead of a download size.
`trained_by_user` is true for an image classifier trained here (task
`classify`, [Classifier training](#classifier-training)); it is also
`added_by_user`, has no `repo`, is never downloaded, and is renamed and
removed through `/api/added-models/<id>`. `can_edit` is
the catalogue's `can_edit` (false when absent): true for an image model that
changes a picture by an instruction ([`POST /api/image-edit`](#image-edit)).
`takes_video` (`IsWebUIVideoEntry`) is true for a model that `POST
/api/upscale/video`, `POST /api/cutout/video` or `POST /api/detect/video` takes: the
Image Enlarge models, Robust Video Matting and RetinaFace. `takes_words`
(`IsWebUIWordsEntry`) is true for a model that needs `words`: CLIPSeg (`POST
/api/cutout`), OWL-ViT (`POST /api/detect`) and CLIP (`POST /api/find-photos`).

### `GET /api/checkpoint-states`

The state of the entries that are not `missing` (on disk, partial,
downloading, loading, loaded) or that have a `download_error`, from the
stored disk states
([`CATALOGUE.md`](CATALOGUE.md#disk-states-when-the-server-reads-the-checkpoint-folder)); `?rescan=1` re-reads every entry first, any other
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
sentence of the last failed download, cleared by the next one. Three fields
come only with an entry that is `on_disk` and only where they apply:
`missing_files`, the optional files the entry names that are not on disk (a
file the repository answered 404 for is not among them), `missing_bytes`,
their size (null when unknown, also when the entry's size does not fit the
files on disk), and `file_list_outdated` true for an added
model whose saved file list was made before the program asked for some file
(`POST /api/added-models/<id>/refresh`). An entry not
in the list is `missing`, with no download error. `scanned_ms` is when every
entry was last read; `free_bytes` is asked of the file system
on each request (null when unknown).

### `GET /api/checkpoints/<id>`

`{"now_ms", "checkpoint"}`: one entry with every field: those of
`/api/catalogue`, those of `/api/checkpoint-states`, `folders`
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
`POST /api/image`; an image entry with `can_edit` adds `limits.edit`
(`{"area_pixels", "size_multiple", "side_max", "input_pixels_max",
"input_side_max", "upload_bytes_max"}`, see `POST /api/image-edit`; added by
`uwebuiimage` through `RegisterWebUIEntryLimitsAddition`, which adds fields to
the limits an entry already has) and `defaults.edit_pixels` and
`defaults.edit_steps`. Upscale entries (family `cai-super-resolution`) carry
`limits`: `{"scale": 2, "pixels_max": 4194304, "side_max": 4096,
"upload_bytes_max": 33554432, "video": {"upload_bytes_max": 536870912,
"seconds_max": 600, "frames_max": 36000, "frame_rate_min": 1,
"frame_rate_max": 120, "pixels_max": 4194304, "side_max": 4096}}`, see
`POST /api/upscale` and `POST /api/upscale/video`. Cut Out entries (families
`rvm`, `birefnet` and `clipseg`) carry the picture limits and `backgrounds`, and `rvm`
also the same `video` object (see `POST /api/cutout/video`). Colorize entries (family `ddcolor`), Blur
Background entries (family `depth_anything_v2`), Erase entries (family `lama`) and Describe Pictures entries (family `blip`) carry the picture limits; Find Objects entries (families `rt_detr`, `owlvit` and `retinaface`) also carry `min_confidence` (see `POST /api/detect`), and `retinaface` also the `video` object (see `POST /api/detect/video`). Transcribe entries
(family `whisper`) carry `limits`: `{"seconds_max": 600, "upload_bytes_max":
115343360, "sample_rate_min": 8000, "sample_rate_max": 48000, "channels_max":
2, "can_translate": true, "languages": [{"code": "en", "name": "English"}, ...]}` (99 languages; `can_translate` is false for an English-only model), see
`POST /api/transcribe`. Translate entries (family `marian`) carry `limits`: `{"max_text_chars": 5000, "max_transcript_chars": 20000}`.
Trained classifiers (family
`cai-image-classifier`) carry `limits` and `classifier`, see `POST
/api/classify`. Speech voices, music
defaults and image limits read the entry's files (`voices/<id>.pt`,
`generation_config.json`, the image configs). A feature unit gives the limits
of its family through `RegisterWebUIEntryLimits` (`uwebuiupscale`,
`uwebuitranscribe`, `uwebuicutout`, `uwebuicolorize`, `uwebuiblur`, `uwebuidetect`, `uwebuierase`, `uwebuitranslate`, `uwebuidescribe` and `uwebuiclassify` do), and any other
field through `RegisterWebUIEntryDetail` (`uwebuiclassify`'s `classifier`);
new features use them, while the older limits stay written in
`uwebuicheckpoints`. The registered fields are read before the reply takes
the checkpoints feature's lock, so their file reads do not hold it.

### `POST /api/checkpoints/<id>/download`

`{"now_ms", "job", "checkpoint"}`. Starts a `download` job on the download
lane, titled "Download <name>"; while one runs for the entry, the same job is
returned. Files come one by one through one `THubFetcher` (a file in the
cache is not fetched again, so a new download goes on after the files a
cancelled or failed one finished); optional files that answer 404 are skipped.
For an entry that is on disk but has `missing_files` the job is titled
"Download the missing files of <name>", asks only for those files, and its
`bytes_*` count only them. Each may have at most 64 MiB
(`csWebUIMaxMissingFileBytes`); a larger one fails the job. For an entry on
disk without `missing_files` the job asks again for the files that answered
404 before. A model in memory stays usable meanwhile and is
loaded again by the next request once a file has come.
Progress: `fraction` over the entry's bytes (it never goes back), `detail`
"File i of n: <name>" (the page shows "Part i of n" with the name as its
tooltip), and the `bytes_*` / `eta_seconds` fields. The speed is
measured over the last 8 s up to now, so it falls while the transfer stalls,
and leaves out the bytes an earlier download left on disk;
the ETA divides max(`size_bytes`, finished bytes + size of the current file)
minus the bytes done by it. Cancel through
`POST /api/jobs/<id>/cancel` (`SetCancelTarget(@Fetcher.Cancel)`); finished
files stay. `THubFetcher` writes a file to `<file>.part`. When the server sent
a strong ETag and a `Content-Length`, the part stays after a cancel, a failure
or a stopped program, with both in `<file>.part.info`, and "Continue download"
asks only for the rest of that file; when the file changed on the server or
the server sends no range, the file starts again. Without them the part is
deleted. A failure is a two-sentence `error`
(missing file, no weights in any layout tried, refused token, server error,
connection, disk full), chosen from the class and `Status` of the
`neuralhfhub` exception (`EHubError.Status`: the HTTP status, 0 when nothing
answered; `EHubNoWeights`, `EHubDiskError`), never from its message text. Before it starts, the
job fails when the free space is below the bytes still missing. 404 for an
unknown id. 409 `bundled` for a model that is part of the program, 409
`trained_by_user` for a classifier trained here ("<name> is a classifier
trained here, so there is nothing to download.").

### `DELETE /api/checkpoints/<id>`

`{"now_ms", "freed_bytes", "checkpoint"}`. 409 `downloading` with a sentence
while the entry is downloading, 409 `in_use` while it is reserved by a load
(`BeginCheckpointLoad`), loading or loaded
(the client unloads first through `/api/unload`). Deletes the entry's files
and their parts (`.part` and `.part.info`; `freed_bytes` counts the `.part`
files), except files that another entry has or is downloading (a part stays
only for a running download), then the folders that became empty, except
folders that hold or will hold such a file. When any file of the entry lies
outside the checkpoint folder or behind a symbolic link inside it (on Windows
any reparse point, junctions too), nothing is deleted and the answer is 409
`unsafe_path` with a sentence that names the link or path. When a file cannot be deleted, the others still
are, and the answer is 500 `files_not_deleted` ("<name> was not deleted
completely: <path> could not be deleted. Check that no other program uses it
and the rights of its folder, then try again."): a second DELETE deletes the
rest.
404 for an unknown id. The server expands the checkpoint folder to an
absolute path at start, so these comparisons hold for a relative
`--checkpoint-dir`. 409 `trained_by_user` for a classifier trained here
("<name> is a classifier trained here: remove it from the list to delete its
files."): its files go only with `DELETE /api/added-models/<id>`.

### `POST /api/hub/inspect`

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
| `files` | What a download fetches: `config.json`, the weights (the first layout of `HubModelWeightLayouts` the repository has, its shards after an index), `tokenizer.json`, then those of `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`, `preprocessor_config.json` and `processor_config.json` it has; `size_bytes` null when the Hub gave none |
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
| `invalid_repo` | 400 | The name cannot be read ("Accepted names" in [`CATALOGUE.md`](CATALOGUE.md#models-the-user-adds-hugging-face)). "Type the name of a model on Hugging Face. It looks like owner/name, for example Qwen/Qwen2.5-0.5B-Instruct." and one sentence pair per case |
| `repo_not_found` | 404 | The Hub answers 404 or 401 for the model information. "<repo> was not found on Hugging Face. Check the spelling; a private model also needs HF_TOKEN set before the program starts." ("<repo> or its revision <rev> was not found ..." with a revision) |
| `gated` | 403 | `config.json` (or the index) answers 401 or 403. "<repo> is gated: Hugging Face shares its files only after you accept its terms on the model page. Accept them, set HF_TOKEN to a token of your account, then start the program again." |
| `unsupported_architecture` | 422 | `model_type` is not in the list of [`CATALOGUE.md`](CATALOGUE.md#models-the-user-adds-hugging-face) (Hub text quoted in a sentence, here and for `pipeline_tag`, is cut to 64 characters). "<repo> is a "<model_type>" model, a kind this program cannot run as chat. Choose a model of a kind it runs, such as Llama, Qwen, Mistral, Gemma or Phi-3." |
| `no_readable_weights` | 422 | No weights layout, GGUF files only, an unreadable index or one naming a missing shard. "<repo> has no weights this program can read. It reads model.safetensors or pytorch_model.bin (one file or shards with an index), not GGUF or other formats." (and variants) |
| `not_chat_model` | 422 | `model_index.json` (a diffusers pipeline), a `pipeline_tag` other than `text-generation`, `text2text-generation`, `conversational`, `image-text-to-text`, no `config.json`, or no `model_type`. "<repo> is a "text-to-audio" model, not a chat model. Only chat models can be added here." |
| `no_tokenizer` | 422 | No `tokenizer.json`. "<repo> has no tokenizer.json, which this program needs to read and write text. Look for a copy of the model that has one." |
| `hub_unreachable` | 502 | No HTTP answer: refused, timed out, cut off, or the secure connection failed (`fphttpclient` reports a failed TLS handshake as a failed connection). "Hugging Face (<hub>) could not be reached, or the secure connection to it failed (<words>). Check the internet connection; if it works, check that the server's date and time are right, then try again." The OpenSSL library missing: "This program could not start a secure connection to Hugging Face (<hub>): <words>. Install OpenSSL, then start the program again." |
| `hub_error` | 502 | Another status, a reply that is not JSON, nests too deep or is too large, too many files, or a redirect the client cannot follow (a loop, another scheme): "Hugging Face (<hub>) sent the request for the <what> of <repo> on in a way this program cannot follow (<words>). Try again in a few minutes; if it keeps happening, report it to the program's authors." Else "Hugging Face answered <status> when asked for the <what> of <repo>. Try again in a few minutes." An add whose entry breaks a rule of the model list: "Hugging Face sent details of <repo> that this program cannot list (<reason>). Choose another model or revision." |
| `hub_busy` | 429 | Two checks run already. "2 Hugging Face checks are running already. Wait until one has finished, then try again." |
| `unknown_field`, `invalid_field` | 400 | A field outside the request's list, or of the wrong type |

### `POST /api/model-imports`

Register a chat model folder with `{"name":"Local model","path":"/absolute/path"}`.
WebUI reads the server folder in place. Keep its files unchanged. WebUI checks
the model type in config.json, requires tokenizer.json and SafeTensors or
PyTorch weights, and checks indexed shards. A `.json` file that nests lists
and objects deeper than 64 levels or exceeds 64 MiB (16 MiB for `config.json`
and the weight index) is 400 `model_import_invalid`; `message` names the
file. Loading checks the actual tensor
and tokenizer contents. Select a folder without symbolic links.

A folder without `config.json` that holds one `.gguf` file is a GGUF model.
WebUI reads the file's metadata, tensor table and tokenizer before it lists
the model. 400 `model_import_invalid` refuses more than one `.gguf` file, a
part of a split model, a weight type the reader cannot decode, an unsupported
`general.architecture`, a tensor the model would not use, and a damaged file;
`message` gives the reason. For a damaged file, `message` is "<file> is damaged
or incomplete. Copy or download the file again." and the server log has the
technical reason. In a folder with `config.json`, WebUI ignores `.gguf` files.

To upload from a browser, send `{"name":"Local model","files":[{"name":"config.json","size":123},...]}`.
List only root files with extensions `.json`, `.bin`, `.safetensors` or `.jinja`,
or a single `.gguf` file and nothing else: `"files":[{"name":"model.gguf","size":123}]`.
Use ASCII letters, digits, dot, underscore and hyphen, up to 240 characters for
each file name, no leading dot. Include at most 4096 nonempty files. The
reply gives `upload.id` and `upload.chunk_bytes`. Send sequential binary chunks
as `application/octet-stream` to `POST /api/model-imports/<id>?index=0&offset=0`
using zero-based file indexes and byte offsets. Each intermediate reply
includes `received: true`. `upload_id`, `upload_in_progress`, the position
query, the repeated chunks and both forms of cancel work as for [folder imports](#folder-imports) at
`/api/model-imports/<id>`, with `checkpoint` in place of `dataset`. A plain
`DELETE /api/model-imports/<id>` removes only an unfinished upload.
The server discards unfinished uploads on restart or after one hour of
inactivity on the next import request.

Registration or the final chunk returns `checkpoint` as in the catalogue.
These entries have `repo: null`, `model_folder` and `external`. Refresh the
catalogue and checkpoint states. Omit download and direct checkpoint deletion
actions. Remove via `DELETE /api/added-models/<id>` with `{}`. For
`external: true` this only removes the registration. Otherwise the server
also deletes the upload under `<data>/model-uploads/<id>`.

### `POST /api/added-models`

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
`ram_bytes` and `ram_bytes_fp32` null; `recommended` false; `added_by_user` true; `sources` like a
shipped chat entry: `[{"repo", "revision", "model_repo": true, "files":
["tokenizer.json"], "optional_files": [the optional files it has]}]`.
`size_bytes` is the sum of the known file sizes. The entry's disk state is read
before it is listed, so files kept from an earlier add count at once.

### `POST /api/added-models/<id>`, `DELETE /api/added-models/<id>`

`POST` with `{"name": "..."}` renames (same name rule), at any time, also
while the model downloads or is loaded: the slot and the download job go by
id. Reply `{"now_ms", "catalogue_version", "checkpoint"}`.

`DELETE`, with an optional body `{"keep_files": true}`, unlists the model.
Under the files lock and the checkpoint feature's lock it finds the entry by
id again and checks it (below; with files to delete also every path). With
files to delete it then saves the unchanged list, so a list that cannot be
saved keeps the entry and its files, and deletes the files under the rules of
`DELETE /api/checkpoints/<id>` (files another entry lists stay). Last it saves
the list without the entry. When a file cannot be deleted, the entry stays
listed and the answer is 500 `files_not_deleted` ("<name> was not removed:
<path> could not be deleted. …"), so the remove can be repeated. It is refused
like that DELETE: 409 `in_use` ("<name> is in use right now, so it cannot be
removed. Wait until it is no longer busy (see Activity), then press Remove
from list again.") while a load reserves it, loads it or holds it (the page unloads
first through `/api/unload`), 409 `downloading` ("<name> is downloading. Press
Cancel download first, then remove it."), 409 `unsafe_path`. Reply `{"now_ms",
"catalogue_version", "removed", "freed_bytes"}`.

A classifier trained here (`trained_by_user`) is removed with its folder
`<data>/classifiers/<folder>/`, and an uploaded chat model with its folder, in
the same order (`freed_bytes`: the folder's bytes). For a classifier
`{"keep_files": true}` is refused with 409 `trained_by_user` ("<name> is a classifier trained here: its files go with
it, so they cannot be kept."); 409 `unsafe_path` when a folder between
`<data>` and its network file is a link.

### `POST /api/added-models/<id>/refresh`

Body `{}`. Reads the repository's file list again and saves it; id, name and
place in the list stay. When the model is on disk and the new list has files
that are not, the download job of those files starts. Reply `{"now_ms",
"catalogue_version", "job", "checkpoint"}`, `job` null when nothing is missing.
409 `no_repository` for a classifier trained here, 409 `downloading` while the
model downloads, 429 `hub_busy`, and the Hugging Face errors of `POST
/api/hub/inspect`; after an error the saved list is as before.

All three: 404 for an unknown id; 409 `not_added_by_user` for a shipped entry
("<name> is in the program's model list, so it cannot be renamed. Only the
models you added can."; the DELETE says "cannot be removed", the refresh has its own words); 500 `added_models_not_saved` when `added-models.json` cannot be
written ("The change could not be saved to <file>, so the model list did not
change. Free some disk space or check the folder's rights, then try again.").
An add answers that too.

### `POST /api/unload`

`{"now_ms", "job"}`: a compute-lane job (`kind` `unload`, "Free memory") that
empties the checkpoint slot. While another compute job runs it waits; the
Models detail pane then says "Waiting for <title> to finish before freeing memory."

## Chat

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
another model on the Models screen." Running out of memory gives "The server
ran out of memory while loading <name>. Free some memory or choose a smaller
model."; an access violation gives the sentence of the generation features
(`CheckpointLoadExceptionText`). Any other exception from the engine, or
`LoadModel` answering false, gives `CheckpointLoadFailureText`: "<name> could
not be loaded (<words>). If its files are damaged, delete it on the Models
screen and download it again." When <words> contain "missing tensor", its last
sentence is "This program cannot read this kind of model file, so downloading
it again is unlikely to help."

### `GET /api/chat/defaults/<id>`

`{"now_ms", "model", "defaults": {"temperature", "top_p", "top_k", "min_p",
"repetition_penalty", "frequency_penalty", "presence_penalty", "max_tokens"}}`:
the values a reply of that chat model uses for the fields a request leaves
out, resolved like `LoadModel` does (`ReadWebUIChatModelSettings`: the launch
flags, then the model's `generation_config.json`, or the `general.sampling.*`
metadata of a `.gguf` model, then the built-in fallback
top-p 0.2 and repetition penalty 1.05). `0` for `top_p`, `top_k`, `min_p` and
the two other penalties, and `1` for `repetition_penalty`, mean off. Answered
on the HTTP thread from the files; nothing is loaded. `"context_tokens"` is the
model's context length as `LoadModel` sets it: `--ctx`,
else `max_position_embeddings` of `config.json` (`<architecture>.context_length`
of a `.gguf` model), at most 32768, which is also
the value when the file gives none. `"reasoning"` is true when
the model's chat template (or `--format`) writes a `<think>...</think>`
section before the answer. `"reasoning_in_prompt"` is true when the prompt
itself opens that section (the Qwen3.5, 3.6 and 3.8 formats, unless the launch
options turn reasoning off): a reply then starts with reasoning, without
`<think>`. `"reasoning_marks"` is `{"start": "<|channel>",
"end": "<channel|>"}` for a model of the Gemma 4 chat format, else null: such
a model may write a thinking block between those marks inside its reply (see
below). `"attachments"` lists what a message to this model may carry,
`"image"` and/or `"audio"`, read from its files by the engine's own test
(`ReadChatAttachmentConfig`: a Gemma 4 or Qwen3.5 `model_type`, a
`vision_config` / `audio_config` in `config.json`, `model.safetensors`, and
for Qwen3.5 `preprocessor_config.json` or `processor_config.json`); `[]` for a text
model. `"attachments_incomplete"` is true when the model has a picture or sound
part but its files on disk are not enough to use it (`attachments` is `[]`). `"attachment_limits"` goes with a non-empty `attachments` (null
otherwise): `{"attachments_max": 10, "sound_seconds_max": 30, "picture":
{"side_max": 4096, "pixels_max": 4194304, "upload_bytes_max": 33554432},
"sound": {"upload_bytes_max": 115343360}}` (`csWebUIChatMaxAttachments`,
`csWebUIChatMaxSoundSeconds`, and the upload limits of `POST /api/uploads`
from `UploadedImageLimitsJSON` and `csWebUIMaxUploadAudioBytes`); the page checks a
file against them before it uploads it. Same 404 / 400 / 409 as `/api/chat/load`.
Files that cannot be read, such as a damaged `tokenizer_config.json`, are 422
`model_files_unreadable`: "<model> cannot be used: <reason>. Choose another
model." An unreadable `generation_config.json` or `config.json` counts as one
without values.

### `POST /api/chat/stop`

Send `{"request_id": id}` to cancel the matching completion job. WebUI adds
`request_id` (at most 100 bytes) to each completion request. The server
can cancel a queued job or stop it while it loads the model, reads the
prompt or generates a streamed or non-streamed reply.

The server returns `{"now_ms", "request_id", "stopped"}`. If no matching job
is queued or running, `stopped` is false. The server remembers the last 64
early stops. A matching request that arrives later gets the 409 below and
starts no job.

### `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`

ChatServer's OpenAI-style endpoints (`neuralchathttp`, see
`examples/ChatTerminal/ChatServer.md` for the request fields), served by the
compute lane. By default, both completion routes use the same catalogue
`model` id, fallback and 404 / 400 / 409 answers as `/api/chat/load`.
The job loads the model if needed. The HTTP thread checks the whole
request (messages or prompt, `stream`, `stream_options`, `n`, the sampling
fields, `request_id`, `require_loaded`) before it submits a job. A malformed
request returns 400 without loading or unloading a model.
A prompt longer than the context window is a 400 with
`error.code` `context_length_exceeded` (ChatServer adds the same field).

Both POST routes accept the optional WebUI field `require_loaded` (JSON
boolean, default `false`). Set it to `true` to use only the Chat model
already in memory. For example, with Qwen2.5 0.5B Instruct loaded, send
this body to `POST /v1/chat/completions`.

```json
{"model":"qwen2.5-0.5b-instruct","require_loaded":true,"stream":false,
 "messages":[{"role":"user","content":"Suggest a title for a lullaby."}]}
```

- The server returns 400 for a non-boolean flag or, with `true`, a missing
  or blank `model` id.
- With `true`, the server checks the exact Chat catalogue id, local files
  and current engine settings before queuing the job. At execution the
  job repeats these checks and verifies that the same entry still has a
  loaded engine. Either check can return 409 `chat_model_not_loaded`
  without loading or unloading a model. A refusal before submission
  creates no job. A refusal at execution marks the job `failed`.
- Activity shows only `Chat` or `Complete` as the title with `true`. By
  default the titles are `Chat · <start of the last user message>` and
  `Complete · <prompt>`, respectively.

`POST /v1/chat/completions` accepts the optional WebUI field `answer_format`.
The reply then holds only text of that format. Without the field the reply is
free text.

| `answer_format` | The reply |
| --- | --- |
| `"yes_no"` | `Yes` or `No` |
| `"choices"` | One text of `answer_choices`, for example `"answer_choices": ["Red", "Blue"]` |
| `"list"` | 1 to 50 lines that start with `- `, without a line break at the end |
| `"json"` | One JSON object or array |
| `"fields"` | One JSON object with the members in `answer_fields`, for example `"answer_fields": [{"name": "City", "type": "text", "required": true}]` |

The route also accepts the OpenAI field `response_format`, not together with
`answer_format`:

| `response_format` | The reply |
| --- | --- |
| `null` or `{"type": "text"}` | Free text |
| `{"type": "json_object"}` | One JSON object |
| `{"type": "json_schema", "json_schema": {"name": "weather", "schema": {...}}}` | One JSON object that matches the schema, whatever `strict` says |

The rules for `json_schema`:

- `name` has 1 to 64 letters `A` to `Z` in either case, digits, `_` or `-`.
- The root of `schema` has `"type": "object"`.
- Supported: `type` (also a list of types), `properties`, `required`,
  `additionalProperties` (`true` or `false`), `items`, `minItems`, `maxItems`,
  `enum`, `const`, `anyOf`, and `$ref` to an entry of `$defs` or `definitions` at
  the root, also a recursive one. `$ref`, `anyOf`, `enum` and `const` stand alone;
  only `type` may stand beside `enum` or `const`.
- `title`, `description`, `default`, `examples`, `$schema` and `$id` have no
  effect. The server refuses every other keyword, for example `pattern`,
  `minimum` and `oneOf`.
- Without `additionalProperties` an object has only the members in `properties`.
  JSON Schema itself would allow others.
- The members of the reply come in the order of `properties`, others last.
- Limits: 16 KiB for the schema without white space, 100 properties, 10 levels,
  arrays of 100 items in `minItems` and `maxItems`, 100 values in an `enum` or
  schemas in an `anyOf`, and 254 bytes for a name.
- The server follows at most 1024 ways to read the reply so far. A schema with
  more, for example nested `anyOf` objects that start with the same member, still
  gets a matching reply, but not every matching reply is possible.

The rules for all formats:

- `answer_choices` holds 2 to 20 different texts of 1 to 100 UTF-8 bytes. A
  choice has no space at either end, line break, control character or
  text-direction mark.
- `answer_fields` holds 1 to 20 fields; the reply has them in this order. A
  `name` follows the rule for a choice, and no two are the same. `type` is
  `text`, `number`, `yes_no` (`true` or `false`) or `text_list` (a list of 0 to
  50 texts). Only a field with `"required": false` may be missing in the reply;
  the default is `true`.
- `max_tokens`, the context length or a stop can still cut the reply. JSON is
  whole only when `finish_reason` is `stop`.
- The format holds from the first token, so the reply has no reasoning, also for
  a model with `"reasoning_in_prompt": true`: the prompt turns reasoning off.
- The server does not tell the model about the format: name the format, the
  choices or the fields in the last message.

| Status and `error.code` | When |
| --- | --- |
| 400 `answer_format_unknown` | `answer_format` is another value, `null` included |
| 400 `answer_choices_unused` | `answer_choices` without `"answer_format": "choices"` |
| 400 `answer_choices_count` | `answer_choices` is missing, not a list, or not 2 to 20 long |
| 400 `answer_choice_invalid` | A choice breaks the rule above; the sentence gives its number |
| 400 `answer_choice_repeated` | A choice repeats an earlier one |
| 400 `answer_fields_unused` | `answer_fields` without `"answer_format": "fields"` |
| 400 `answer_fields_count` | `answer_fields` is missing, not a list, or not 1 to 20 long |
| 400 `answer_field_invalid` | The `name`, `type` or `required` of a field breaks the rule above; the sentence gives its number |
| 400 `answer_field_repeated` | A field repeats an earlier `name` |
| 400 `answer_format_conflict` | `answer_format` and `response_format` in one request |
| 400 `response_format_invalid` | `response_format` or its `json_schema` has a wrong shape, `type` or `name` |
| 400 `response_schema_not_supported` | The schema breaks a rule or limit above; the sentence names the place and the keyword |
| 400 `answer_format_not_supported` | One of these fields sent to `/v1/completions`, or the tokenizer of the model has no single token that ends a reply (the job then fails) |

Both routes use job kind `chat` and detail `N tokens` while generating.
As in ChatServer, whole replies and the `stream_options.include_usage`
chunk include `usage.time_to_first_token_ms` and `usage.tokens_per_second`.
The server returns `null` for a measurement it lacks.

| Event | Reply |
| --- | --- |
| Cancelled while queued, loading, reading the prompt or generating a non-streamed reply | 409 `{"error": {"message": "The answer was stopped before it was finished. Send the message again to get a whole answer."}}`. A job cancelled while queued never runs. |
| Failed before the reply started (load failure) | 500 with the job's sentence |
| Out of memory while reading the prompt or writing the reply | "The server ran out of memory while writing the answer. Start a new conversation or choose a smaller model.": 500, or once the stream started its last frame `data: {"error": {"message": ..., "type": "server_error"}}` with no `[DONE]` |
| Cancelled from Activity (`POST /api/jobs/<id>/cancel`) or `POST /api/chat/stop`, or the program stops (Ctrl+C cancels every job), while streaming | The engine stops at the next token; the stream ends with `data: {"error": {"message": "EWebUIJobCancelled: The answer was stopped before it was finished. Send the message again to get a whole answer.", "type": "server_error"}}` and no `[DONE]`; the job ends `cancelled` |
| The client closes the connection, also before the first token | The next write fails (the headers count), generation stops and the job ends `done` |
| The client keeps the connection open but takes no data for 30 s | The same, and the server closes the connection: the stream ends without an error frame and without `[DONE]` |
| Submitted after the program began stopping | 503 "The program is stopping and takes no new work. Start it again to continue." (every job submit after `CancelAll` is refused this way) |

A non-streamed reply notices a closed connection only when it is finished.
`GET /v1/models` lists the chat entries that are on disk
(`{"id", "object": "model", "created", "owned_by", "name"}`), answered on the
HTTP thread without touching the engine.

The server sends the reply unchanged. The client uses the model's defaults
to separate reasoning from the answer. For Qwen thinking templates, the
server reports `"reasoning": true`, and the client treats the first `</think>`
outside a fenced code block as the end of the reasoning. With
`"reasoning_in_prompt": true` the generation prompt ends with `<think>\n`, so
a reply without `</think>`, for example a stopped one, is all reasoning and has
no answer. When Gemma 4 thinks, its reply
starts with `<|channel>thought\n...<channel|>`, then the answer
(`"reasoning_marks"` names the two marks). The web UI never asks Gemma 4 to
think (it sends no reasoning effort, and the engine's default for the Gemma 4
format is off), so its replies normally carry no such block. If an outside
client sends back a marked block on the next turn, the template removes it.
Chat shows the blocks under "Reasoning" and sends back only the answer.
Synth Sound and Synth Music Studio put only the answer in **Agent’s reply**.

### Pictures and sounds in a chat message

A model whose `"attachments"` (in `GET /api/chat/defaults/<id>`) is not empty
reads pictures and/or sounds sent with a message: Gemma 4 E2B and E4B
(pictures and sounds), Qwen3.5, Qwen3.6 and Qwen3.8 (pictures). The bytes never go in
the chat JSON (the 1 MiB rule of the chat routes stays): the page first sends
each file to [`POST /api/uploads`](#post-apiuploads) (a picture; the server
stores a PNG it wrote) or [`POST /api/uploads/audio`](#post-apiuploadsaudio)
(a sound; a checked 16-bit PCM WAV), then names the upload id in a message
part of `POST /v1/chat/completions`:

```json
{"model": "gemma-4-e2b-it", "stream": true, "request_id": "r1",
 "messages": [{"role": "user", "content": [
   {"type": "image_upload", "upload": "20261215-012937-198-85b64702aa644ca5ab70f8f4cdfb1c9b"},
   {"type": "audio_upload", "upload": "20261215-013043-122-773c860edbfa4744a733e9d6769b2426"},
   {"type": "text", "text": "What is in this picture?"}]}]}
```

An `image_upload` / `audio_upload` part puts its picture or sound where the
part is in the message (the model reads it there). This is a web UI addition:
ChatServer does not know these parts, and this server refuses ChatServer's
inline `image_url` / `input_audio` parts (`data:` URIs), so every picture and
sound passes the upload checks of [`SECURITY.md`](SECURITY.md#uploaded-images).
`/v1/completions` takes text only.

**Held uploads.** The server keeps a conversation's pictures and sounds; the
page does not send a file twice. The first chat request that names a waiting
upload moves it to the store's held list (`TWebUIUploadStore.Borrow`), apart
from the waiting list and its cap; later requests of the conversation name the
same id again, as often as they need, also twice in one request. Image
Enlarge, Image, Image edit and Transcribe take only waiting uploads, once: a
held id is not theirs.

- The held list keeps at most `csWebUIMaxHeldUploads` (40) uploads and
  `csWebUIMaxHeldUploadBytes` (512 MiB) of stored files. Over either cap the
  least recently used upload goes first; an upload a reply is reading is never
  deleted.
- A reply borrows its uploads for its whole run and gives them back when it has
  ended, in every outcome (done, failed, stopped, refused by the job). A
  `DELETE /api/uploads/<id>` of a borrowed upload deletes it when the reply
  gives it back.
- A held upload stays until the page deletes it, the cap pushes it out or the
  server stops (the startup cleanup deletes every stored upload).

The HTTP thread checks the request in this order: the parts and the count, the
model, the kinds the model reads, then each upload by a look that changes
nothing (it exists, waiting or held, with the part's kind; a sound is at most
30 s), then it borrows all of them at once (all or nothing). So every refusal
leaves the uploads as they were: waiting ones still waiting, held ones held.
The job reads each file with the engine's `LoadChatAttachmentFile` (a WAV
resampled to 16 kHz mono); a picture with transparent pixels is laid over white
first, as the model's pictures have no transparency. Gemma 4 turns a
picture into at most 280 soft tokens (the checkpoint's
`vision_soft_tokens_per_image`), Qwen3.5 into one per 32 × 32 pixels, and
Gemma 4 a sound into one soft token per 40 ms
(Gemma 4 E2B: a 512 × 512 picture with "What is in this picture?" was a
273-token prompt, an 8.55 s clip with a one-line question 232 tokens); the
towers load at the first attachment and stay loaded. The engine takes all
pictures and sounds of the request at once, so the job reads them all before
the reply starts and frees them when it ends.

Stop (`POST /api/chat/stop`, `DELETE /api/jobs/<id>`) acts between steps of
the reply. It cannot act while the picture and sound reader (the towers) loads
the first time, nor while one picture or sound is being encoded: it takes
effect after that part.

| Status, `error.code` | When | Sentence |
| --- | --- | --- |
| 400 `attachment_inline` | An `image_url` or `input_audio` part | "messages[i].content[j]: this program takes pictures and sounds as uploads only. Send the file to POST /api/uploads or POST /api/uploads/audio, then name its id in an image_upload or audio_upload part." |
| 400 `source_invalid` | `upload` missing, empty or not a string | "messages[i].content[j].upload must be the id that POST /api/uploads gave. Choose the picture again." (`/api/uploads/audio`, "sound" for a sound) |
| 400 `too_many_attachments` | More than `csWebUIChatMaxAttachments` (10) parts in all the messages | "This conversation carries 11 pictures and sounds; one message with its history may carry at most 10. Start a new conversation to send more." |
| 400 `attachments_not_supported` | The model's files show no tower (or, at reply time, its tokenizer cannot write the markers) | "<name> cannot read pictures or sounds. Remove them from the message, or choose a model that can read them." |
| 400 `attachment_kind_not_supported` | A sound to a model with a vision tower only (or a picture to one with an audio tower only) | "<name> cannot read sounds. Remove the sounds from the message, or choose a model that can read sounds." |
| 404 `upload_unknown` | An id the store does not hold, waiting or held (deleted, taken by another screen, pushed out by a cap, the server restarted), or an id of the other kind | "This picture is no longer on the server. Add it again, or remove it from the message." ("sound" when the first missing part is a sound). The error object adds `"uploads": ["<id>", ...]`, every id of the request that is missing, so the page marks exactly those (written by `SendUploadsGone`; also when `Borrow` misses an upload removed after the look) |
| 400 `sound_too_long` | A sound longer than `csWebUIChatMaxSoundSeconds` (30 s: Gemma 4 hears the first 30 s only) | "This sound is 31 seconds long; <name> reads at most 30 seconds of a sound. Send a shorter sound." |
| 400 `context_length_exceeded` | The conversation does not fit the model's context (text requests too) | "This conversation with its pictures and sounds is longer than <name> can read at once. Start a new conversation, or remove a picture or sound." (without attachments: "This conversation is longer than <name> can read at once. Start a new conversation, or send a shorter message.") |
| 400 `attachments_not_read` | The engine refused the attachments while building the prompt | "<name> could not read the pictures and sounds of this conversation. Remove them, or start a new conversation." |
| 500 | A held file could not be read | "This picture could not be read. Add it again, or remove it from the message." ("sound") |

The other answers are those of a text request. The job's `result` (in
`GET /api/jobs`) adds `attachments_encoded` (how many pictures and sounds the
reply encoded; 0 when all of them were in the reused part of the prompt) and
`attachment_ms` (the time spent on them, the towers' first load included).
They are not in `usage`: the streamed usage chunk is written by
`TChatHTTPHandler` in `neural/`, which this step did not change.

**Earlier turns.** The page keeps the conversation and resends it whole each
turn, each earlier picture and sound as its `image_upload` / `audio_upload`
part with the same upload id, in the message it belongs to. The rule follows
ChatTerminal, which keeps every attachment of the conversation and passes them
all again with each turn. The engine keys the prompt rows of a picture by its
pixels, so the resent picture matches the cached rows and the next turn starts
after it: the picture is not encoded again (`attachments_encoded` 0).
Replacing an earlier picture by a text such as "[image]" would change the
history: the model would no longer see the picture, and the prompt cache
would be read again from that point. A conversation may therefore carry at
most 10 pictures and sounds in all.

**What the page must do** (`client/js/chat.js` does it; see
[`../DESIGN.md`](../DESIGN.md) "Pictures and sounds in a message"):

1. Read `attachments` from `GET /api/chat/defaults/<id>` when a chat model is
   chosen; offer "Add a picture" when it holds `"image"` and "Add a sound" when
   it holds `"audio"`, and nothing when it is `[]`. The catalogue's
   `attachments` (in `GET /api/catalogue`) may be shown in the model list
   before a download; a model the user adds has `[]` there, its files decide.
2. Send a picture to `POST /api/uploads` as it is (the server decodes it), and
   a sound to `POST /api/uploads/audio` as 16 kHz mono 16-bit WAV made in the
   browser, as the Transcribe screen does; refuse a sound over 30 seconds
   before sending (`sound_too_long` otherwise).
3. Put an `image_upload` / `audio_upload` part per file in the user message,
   before its text part (the order ChatTerminal uses).
4. Store with the conversation, per attachment, the upload id and a small
   thumbnail (a picture) or the name and length (a sound); not the file. With
   every later turn send the same ids again; never upload a file again.
5. Call `DELETE /api/uploads/<id>` for each attachment when the user deletes a
   conversation, and for an attachment removed from a message before it is
   sent; skip an upload that another conversation still names.
6. Show the refusals above with their sentences. On `upload_unknown` (for
   example after a server restart) mark the attachments its `uploads` names,
   show the thumbnail with that sentence and let the user add the file again
   or remove it from the message.
7. For a model with `reasoning_marks`, show a `<|channel>thought ...
   <channel|>` block like the Qwen reasoning (or hide it), and send only the
   answer (the reply without its thinking blocks) back in the history, as for
   any other model; the template would cut the blocks anyway, and another
   model reading the history later must not see them.
8. Optionally show `attachments_encoded` / `attachment_ms` of the reply's job
   (found by `request_id`) in the usage line, for example "1 picture read in
   10.5 s".

## Outputs

### `GET /api/outputs/<kind>`, `GET /api/outputs/<kind>/<id>`, `DELETE /api/outputs/<kind>/<id>`

One route set for the kinds `speech`, `music`, `image`, `upscale`,
`transcript`, `cutout`, `colorize`, `blur`, `detect`, `erase`, `describe`, `classify`, `video_upscale`, `video_cutout`, `video_detect`, `video_subtitle` (`POST /api/subtitle-video`), `synth`
(scores rendered by `POST /api/synth`), `synth_sound` (sound effects of `POST /api/synth`),
`synth_render` (the Synth studio's renders, below), `sound_check` (`POST /api/sound-check`), `sound_loudness` (`POST /api/sound-loudness`), `sound_mix` (`POST /api/sound-mix`), `sound_noise` (`POST /api/sound-noise`), `sound_cut` (`POST /api/sound-cut`), `sound_effect` (`POST /api/sound-effect`), `translation` (`POST /api/translate`), `sort_texts` (`POST /api/sort-texts`), `text_table` (`POST /api/text-tables`), `column_prediction` (`POST /api/predict-column`), `forecast` (`POST /api/forecast`), `find_duplicates` (`POST /api/find-duplicates`), `match_tables` (`POST /api/match-tables`), `stack_tables` (`POST /api/stack-tables`), `text_labels` (`POST /api/label-texts`), `group_rows` (`POST /api/group-rows`), `unusual_rows` (`POST /api/unusual-rows`), `table_totals` (`POST /api/table-totals`), `similar_photos` (`POST /api/similar-photos`), `text_search` (`POST /api/search-texts`), `photo_search` (`POST /api/find-photos`), `animated_gif` (`POST /api/animated-gif`), `moving_photo` (`POST /api/moving-photo`); another kind is 404. An output made without a model (`synth`, `synth_sound`, `synth_render`, `sound_check`, `sound_loudness`, `sound_mix`, `sound_noise`, `sound_cut`, `video_subtitle`, `column_prediction`, `forecast`, `find_duplicates`, `match_tables`, `stack_tables`, `text_labels`, `group_rows`, `unusual_rows`, `table_totals`, `similar_photos`, `animated_gif`) has no
`checkpoint`.

```json
{"now_ms": ..., "kind": "speech", "total": 41, "offset": 0,
 "max_kept": 200, "kept_by_user_total": 3, "kept_by_user_max": 100,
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
the number of outputs stored, `max_kept` the most the server stores.
`kept_by_user_total` counts those the user marked Keep (route below),
`kept_by_user_max` is the most there can be. For `synth_render` these three
are null because the studio limits temporary previews by bytes. An item marked
Keep has `"kept_by_user": true`; other items lack the field. A result the user
named has `"name_by_user": "Interview Ana"`; other items lack the field. A `describe`
item whose text the user changed has `description_by_user`
([Describe Pictures](#describe-pictures)).

The transcripts of one recording (the same `settings.recording.id`) are kept and
deleted by the cap together: a mark on one section shows on all, and a new section
takes over the mark, also above `kept_by_user_max`. A recording also has one name,
which a new section takes over; if the stored names differ, that of the newest named
section counts. All three numbers count
transcripts, so a recording of 12 sections counts as 12. `DELETE` deletes one section.

Speech `info`: `truncated` (a part was cut to the
chunk limit), `skipped_symbols` (phoneme symbols outside the vocab),
`unknown_word_count` (tokens with letters or digits the G2P left unknown;
counted by the server from the report's `IsKnown`). A sidecar that cannot be read, names another id or
file, or whose file is missing is left out. `GET .../<id>` answers
`{"now_ms", "output"}`; an unknown or unsafe id, and an output a job still
writes, are 404. `DELETE .../<id>` deletes the output's files (`<id>.*`, the
sidecar last) and answers `{"now_ms", "kind", "id", "deleted": true}`. It
refuses such an id with 404 `unknown_output`. When a file cannot be deleted, or
a folder has such a name, it answers 500 `output_not_deleted` with the folder
in the sentence, and the output stays listed; the same `DELETE` works once the
cause is gone. So does 500 `keep_not_saved`: the section holds the only Keep mark
of its recording, and the server could not copy it to the other sections. 500
`name_not_saved` says the same of the name.

**Texts of the transcripts.** `GET /api/outputs/transcript?texts=1` (with
`limit` and `offset` as above) adds `"text"`, the whole text file, to each item
and `"texts_left_out": N` to the reply. The server reads the texts newest first,
up to 4 MiB in total (`csWebUIOutputTextsMaxBytes`). A text that would pass this
limit, or that the server cannot read, is left out: its item has no `"text"`, and
N counts it. An output deleted during the reading is not in `outputs`. `texts`
with another kind or another value is 400.

**Companion files.** A job may write more files of one output beside it,
`<id>.<extension>` (`TWebUIOutputJob.AddCompanion`, `CompanionTempName`):
`Publish` renames them from `.tmp` with the output before it writes the
sidecar, which lists them as `"companions": {"<name>": "<id>.<extension>"}`;
each listed file that is present adds `"<name>_url"` to the item (the Image
Enlarge input: `"input_url": "/files/upscale/<id>.input.png"`; the source of
an edited image: `"input_url": "/files/image/<id>.input.png"`, and with a
marked part `"mask_url": "/files/image/<id>.mask.png"`; the Cut Out,
Colorize and Find Objects inputs: `"input_url": "/files/cutout/<id>.input.png"`; the Blur
Background input and `"depth_url": "/files/blur/<id>.depth.png"`; the Erase
input and its `mask_url`; the score of a Synth
render: `"score_url": "/files/synth/<id>.score.json"`). `DELETE`, the
cap and the start-up clean-up treat them as the output's own files (`<id>.*`);
`Discard` deletes every `<id>.*.tmp` of an unpublished id.

### `POST /api/outputs/<kind>/<id>/keep`

Body `{"keep": true}` marks the output Keep: the cap never deletes it.
`{"keep": false}` removes the mark; the sidecar then stores `false`,
which no answer shows. For a section of a recording both act on all its stored sections. The answer is `{"now_ms", "output"}` with
the item as `GET .../<id>` gives it. Repeating the same value succeeds, also at
the limit. `DELETE` deletes a marked output too. The `result.output` of the job
that made the output does not follow the mark; read the item or the list.

**An edit marks Keep too.** A new name, a new description and a correction also mark the output Keep, with all
sections of its recording. They do not when it is kept already, when the user turned
Keep off for it, or for the same name or description again; removing a name, a description or a correction leaves
Keep as it is. When the mark would pass `kept_by_user_max`, the edit is saved without it and the answer also has
`"keep_limit_reached": true`, absent otherwise; the next edit tries again.

| Status, `error.code` | When |
| --- | --- |
| 400 `keep_invalid` | `keep` is missing or not a boolean |
| 400 `not_keepable` | The kind is `synth_render` |
| 404 (none) | Another kind |
| 404 `unknown_output` | An unknown or unsafe id, or an output a job still writes |
| 409 `keep_limit` | "This needs 12 of the 100 places for kept results of this kind, and 95 are taken. Turn off Keep on others, then try again." (12: the stored sections of the recording; 1 for another output) |
| 500 `keep_not_saved` | A sidecar could not be written; the marks stay as they were |

### `POST /api/outputs/<kind>/<id>/name`

Body `{"name": "Interview Ana"}` gives the output a name, `{"name": ""}` removes it.
The server trims the name and stores it as `name_by_user`; no file is renamed, and
the name may contain characters that a file name cannot. For a section of a recording
the name goes to all its stored sections. Keep, a correction and its undo leave the
name as it is. A new name [marks the output Keep](#post-apioutputskindidkeep). The answer is
`{"now_ms", "output"}`, with `keep_limit_reached` as there, and the item as `GET .../<id>` gives it. The
`result.output` of the job that made the output does not follow.

| Status, `error.code` | When |
| --- | --- |
| 400 `name_invalid` | `name` is missing, not a text, longer than 80 characters, or contains a line break, a control character or a text-direction mark |
| 400 `not_nameable` | The kind is `synth_render` |
| 404 (none) | Another kind |
| 404 `unknown_output` | An unknown or unsafe id, or an output a job still writes |
| 500 `name_not_saved` | A sidecar could not be written; the names stay as they were |

### `POST /api/outputs/<kind>/<id>/mp3`

The MP3 of an output whose file is a WAV (Speak and Music), made by ffmpeg on
the first request and kept beside the WAV as `<id>.mp3` (success: ffmpeg
ended by itself with exit code 0 and wrote a file that is not empty); later requests
answer at once. The body is ignored (send `{}`).

```json
{"now_ms": ..., "kind": "speech", "id": "20261213-224219-566",
 "file": "20261213-224219-566.mp3", "url": "/files/speech/20261213-224219-566.mp3",
 "made": true, "bytes": 11520, "encode_ms": 140}
```

`made` is true when this request encoded it (then `encode_ms`, the time of
the request), false when it was there. The page then saves `url` (served as
`audio/mpeg`) under the WAV's name with `.mp3`. The MP3 is one of the
output's own files (`<id>.*`): `DELETE`, the cap and the start-up clean-up
remove it with the output; it is `<id>.mp3.tmp` while ffmpeg writes it,
renamed when complete and only while the output still exists. The encode
runs on the HTTP thread of the request, one at a time (never behind a model
job: the compute lane is not used); a second request for the same output
waits and gets `made: false`. Encoder: `libmp3lame` VBR quality 2
(`-q:a 2`), sample rate and channels of the WAV; no bitrate choice.

| Status | `error.code` | When |
| --- | --- | --- |
| 404 | (none) | Another kind, or a last part other than `mp3`, `keep` and `name` |
| 404 | `unknown_output` | No such output ("There is no such output; it may be deleted already. Reload the page to see the current list."), or it was deleted while its MP3 was made |
| 400 | `not_audio` | "This output is not a sound clip, so it cannot be saved as MP3." |
| 409 | `ffmpeg_missing` | `unavailable_text` of `GET /api/system`: "This needs the program ffmpeg, which was not found on the server. Install ffmpeg (on Linux from the system's packages, on Windows and macOS from ffmpeg.org), then start this program again."; or the `--ffmpeg` file does not exist; or it is a folder ("... is a folder. Give the path of the ffmpeg program itself, ..."); or the program did not answer `-version` |
| 409 | `mp3_encoder_missing` | "The ffmpeg on the server (<path>, version <v>) cannot make MP3 files: it was built without the MP3 encoder libmp3lame. Install an ffmpeg that has libmp3lame (most packages do), then start this program again."; or, when the `-encoders` probe failed at start, "The ffmpeg on the server (...) did not list its encoders, so this program cannot tell whether it makes MP3 files (...). ..." |
| 500 | `mp3_failed` | "The MP3 was not made: ffmpeg stopped with exit code N ("<its last output line>"). Try again; if it fails again, the file may be damaged."; or "...: ffmpeg was ended by the system (signal N), for example for lack of memory or a fault in ffmpeg. ..."; or "...: ffmpeg did not finish within 300 seconds. ..."; or "...: ffmpeg ended without writing it. ..."; no file is left |
| 503 | `stopping` | The program began to stop while the request waited for the encode lock: "The program is stopping and takes no new work. Start it again to continue." |

## Speak, Music and Image

### `POST /api/speech`

Body `{"text": "...", "voice": "af_heart", "speed": 1.0, "model": "kokoro-82m"}`;
`voice`, `speed` and `model` are optional (the entry's default voice, its
`defaults.speed` or 1, the recommended speech entry). The optional `series`,
`{"id": "series-1f2e", "part": 1, "part_count": 4}`, says that the clip is
part 1 of 4 of one text; it is stored in the clip's `settings.series`
for `POST /api/speech/join`. The HTTP thread checks
the request; a refusal is `{"error": {"message", "type", "code"}}`:

| Status, `code` | When |
| --- | --- |
| 400 `text_empty` | `text` is missing, not a string, or only white space |
| 400 `text_too_long` | More than 2000 characters (code points; `csWebUISpeechMaxTextChars`) |
| 400 `voice_unknown` | `voice` is not one of the entry's voice ids |
| 409 `voice_not_downloaded` | The voice file `voices/<id>.pt` is not on disk |
| 400 `speed_out_of_range` | `speed` is not a number from 0.5 to 2.0 |
| 400 `series_invalid` | `series` is not an object with an `id` of 1 to 64 characters `a-z`, `0-9` and `-`, a `part_count` from 2 to 10 and a `part` from 1 to `part_count` |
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

The item has `srt_url` and `vtt_url`, the text of the clip with its times, in
the format of "Subtitles" under [Transcribe](#transcribe). The times come from
the voice model: a word ends with its last sound, before the time of a full
stop. The model may count up to half a second of the pause to that sound. Words
the pronunciation step could not read have a place but no length; words cut from
an overlong part are left out. Both URLs are absent when making the subtitles
failed (the clip stays; phase `The subtitles could not be made`) and for a clip
made by a version without subtitles.

Speech entries in `GET /api/checkpoints/<id>` also carry `limits`:
`{"max_text_chars": 2000, "speed_min": 0.5, "speed_max": 2.0}`
(`SpeechLimitsJSON`, constants in `uwebuicheckpoints`); the client takes the
slider range, the text limit and (with `defaults.speed`) the default speed
from there. Load phases: `Loading <name>`,
`Reading the voice model`, `Running on CPU` (or the OpenCL device of stage A),
`Reading the pronunciation dictionaries`, `Loaded <name>`.

### `POST /api/speech/join`

Body `{"series_id": "series-1f2e"}`. Makes one clip of the stored clips of a
series: their samples unchanged, in the order of `part`, with 300 ms of silence
between two. Of two clips of the same part the newer counts. The answer is
`{"now_ms", "output", "made"}`; `output` is an ordinary `speech` output (MP3,
Keep and `DELETE` work on it). When the series has a joined clip already, the
answer is that clip with `made: false`, also when parts are deleted since. The
copy runs on the HTTP thread of the request, one at a time.

The new clip has the checkpoint, `voice` and `speed` of part 1. Its
`settings.text` holds the texts with a line break between two, and
`settings.joined` is `{"series_id", "part_count"}`; it has no
`settings.series`. In `info`, `duration_seconds` is the whole length,
`part_count` and `unknown_word_count` are sums, `skipped_symbols` holds those of
all parts, and `truncated` is true when it is true for one part. `srt_url` and
`vtt_url` hold the cues of all parts at their times in the new clip; both are
absent when one part has no valid subtitles.

| Status, `code` | When |
| --- | --- |
| 400 `series_invalid` | `series_id` is missing or has other characters |
| 404 `series_unknown` | The server has no clip of the series |
| 409 `series_incomplete` | "Clips 2 and 4 of 5 are not on the server. Speak the text again to get all clips." |
| 409 `series_mismatch` | The clips differ in `part_count`, sample rate or channels |
| 500 `join_failed` | A clip could not be read or the new one not written; no file is left. The program prints the technical reason |
| 503 `stopping` | The program is stopping |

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
"temperature"}` with the values the session used. The server rounds
`info.guidance` and `info.temperature` to four decimal places. To reuse a
clip, prefer the values in `settings` for numbers the caller supplied and
`info` for omitted defaults and the actual seed.

The job reports one step per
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
(`CheckpointLoadFailureText`);
running out of memory says "The server ran out of memory while making the
music. Choose a shorter length or a smaller model."; another failure while
generating says "The music could not be made (...). Change the description
or choose a shorter length, then press Generate again." Any failure while
generating, except Stop, also unloads the model, so the next job loads it again.

All three generation features share these failure rules in
`TWebUIGenerateJob`: `EOutOfMemory` is tested first and always gives "The
server ran out of memory while <loading <name> | making the image |
making the music | speaking the text>. <a smaller-settings advice>", never the
damaged-download sentence; any other exception of `LoadCheckpoint`, or of
`Generate` while the job's `FIsReadingWeights` is set, gives
`CheckpointLoadFailureText`, but `EAccessViolation` gives "<name> could not be
loaded: the program hit an internal error (Access violation). Too little free
memory can cause this. Free some memory or choose a smaller model, then try
again."


Music entries in `GET /api/checkpoints/<id>` carry `limits`: `{"max_prompt_chars":
500, "seconds_min": 5, "seconds_max": 30, "guidance_min": 1, "guidance_max":
10, "top_k_min": 0, "top_k_max": 2048, "temperature_min": 0.1,
"temperature_max": 2, "seed_max": 2147483647}` (`MusicLimitsJSON`), and
`defaults` with `seconds`, `guidance`, `top_k` and `temperature` resolved as
above (`MusicDefaultsJSON`): the client holds none of these numbers.

### `POST /api/image`

Body `{"prompt": "...", "model": "stable-diffusion-1.5", "negative_prompt":
"...", "width": 512, "height": 512, "steps": 25, "guidance": 7.5, "seed":
42, "sampler": "euler", "karras_sigmas": true, "highres_fix": {"scale": 1.5,
"strength": 0.5}, "style": {"id": "...", "strength": 0.8}}`; only `prompt` is required;
an absent (or `null`) field means the default. Instead of `width` and `height` the body may give `"size"`: the
`name` of one of the entry's size presets (case ignored); without either the
first preset is used. With Stable Diffusion the body may also name a picture
to start from ("Start image" below) and a mask ("Change only a part"
below). `seed` absent or `"random"`: the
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
| 400 `start_image_not_offered` | `upload`, `output` or `strength` for a family that cannot start from an image, Qwen-Image |
| 400 `strength_without_image` | `strength` without `upload` or `output` |
| 400 `strength_out_of_range` | `strength`, rounded to 4 decimals, is not a number above 0 and at most 1 |
| 400 `start_image_highres_fix` | An image to start from together with `highres_fix` ("The high res fix does not work with an image to start from. Turn "High res fix" off, or remove the image.") |
| 400 `start_image_steps_too_few` | Steps (sent or the default) times `strength`, rounded down, is 0 (`TNNetDiffusionScheduler.Img2ImgStartStep`'s rule) |
| 400 `mask_without_image` | `mask_upload` without `upload` or `output` |
| 400 `mask_not_offered` | `mask_upload` for a family that cannot start from an image, Qwen-Image; also any `mask_upload` to `POST /api/image-edit` ("Qwen-Image 2.1 cannot change only a part of an image here.") |
| 400 `mask_invalid` | `mask_upload` is not text, or is the id in `upload` |
| 400 `mask_size_mismatch` | The mask and the image to start from differ in size ("The marking is 16 × 16 pixels and the image is 48 × 16. Mark the part again.") |
| 400 `mask_empty` | No pixel is marked in the centred part of the image that is used |
| 404 `mask_unknown` | The mask upload is gone |
| 400 `karras_sigmas_unused` | Also `karras_sigmas` true together with `mask_upload` |
| 400 `highres_fix_not_offered` | `highres_fix` for a family without it, Qwen-Image ("Qwen-Image 2.1 has no high res fix. Leave "highres_fix" out for this model.") |
| 400 `highres_fix_invalid` | `highres_fix` is not an object, has no `scale`, or has a field other than `scale` and `strength` |
| 400 `highres_scale_out_of_range` | `scale`, rounded to 4 decimals as it is stored and run (`WebUISettingNumber`: 1.00001 is 1), is not a number above 1 and at most 4 (`csWebUIImageMaxHighResScale`, the library's limit) |
| 400 `highres_size_unchanged` | The enlarged size equals `width` x `height` (16 x 16 at 1.01) |
| 400 `highres_strength_out_of_range` | `strength`, rounded to 4 decimals, is not a number above 0 and at most 1 |
| 400 `highres_size_too_large` | An enlarged side is above `side_max` ("With the high res fix, 512 × 768 pixels become 768 × 1152 pixels; a side may be at most 1024 pixels. Choose a smaller size, or turn "High res fix" off.") |
| 400 `highres_steps_too_few` | Steps (sent or the default) times the strength, rounded down, is 0: the refining pass would run no step (`TNNetDiffusionScheduler.Img2ImgStartStep`'s rule) |
| 400 `style_not_offered` | `style` for a family without styles, Qwen-Image ("Qwen-Image 2.1 has no styles. Leave "style" out for this model.") |
| 400 `style_invalid` | `style` is not an object, has no text `id`, or has a field other than `id` and `strength` |
| 400 `style_strength_out_of_range` | The style's `strength`, rounded to 4 decimals, is not a number from 0.1 to 2 |
| 404 `style_unknown` | No such style ("This style is no longer on the server. Choose another style or None.") |
| 400 `invalid_model`, 404 `unknown_model`, 400 `wrong_model`, 409 `model_not_downloaded` | As for speech, with "image model" |
| 400 `name_invalid`, `source_missing`, `source_invalid`, `image_too_large`, 404 `source_unknown`, `upload_unknown` | The image to start from, as Image Enlarge; `source_missing` only for both `upload` and `output`. Checked last, because it takes the upload |

Start image (Stable Diffusion only, `HasStartImage` in `csWebUIImageFamilies`;
the library's `TStableDiffusionImg2Img`): the source fields of Image Edit,
`"upload"` with an optional `"name"`, or `"output": {"kind", "id"}`, and
`"strength"`, how much to change the picture: above 0, at most 1, default
0.6. A low strength keeps the picture, a high one follows the prompt. One
picture makes one image of `width` x `height`. The job lays a see-through
picture over white, cuts out the largest centred part with the shape of the
image, resizes it (PIL Lanczos) and keeps it as the input (`input_url`), so
the input and the output line up. It runs the last `Trunc(steps * strength)`
steps (`Img2ImgStepCount`). Every sampler, the negative prompt, guidance and
the seed work as without a picture. The upload is deleted when the job ends;
an output source is copied, never changed.

Change only a part (`limits.start_image.mask`; the library's
`TStableDiffusionInpainter` on a normal, 4-channel UNet): a request with a
start image may add `"mask_upload": "<id>"`, a picture from
`POST /api/uploads` with exactly the size of the start image. White means
regenerate, black keep; a pixel is marked from gray 128 up, and alpha is
ignored. The request checks everything before it takes either upload, so a
refusal leaves both waiting. The mask gets the same centred crop as the
picture and the size of the image; a pixel is marked when any mask pixel it
covers is, so thin strokes stay. After the steps the job puts the input's own
pixels back wherever the mask is black. These are the pixels of the cropped
and resized input (`input_url`), not those of the full-size file. The fitted
mask, black and white, is kept as `mask_url`; `input_url` and `mask_url` sent
again as `upload` and `mask_upload` match in size. The Karras schedule is off
with a mask: the job records `karras_sigmas: false` in `settings` and `info`,
also when it is the model's default. `strength`, its default and the steps
that run are those of a start image; at strength 1 the marked part starts from
pure noise. The edge of the marking is hard (no feathering). Both uploads are
deleted when the job ends.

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

High res fix (Stable Diffusion only, `TStableDiffusionPipeline.HighResScale`
and `HighResStrength`; as `examples/StableDiffusion --highres-scale`):
`highres_fix` absent or `null` makes the image at `width` x `height`; an
object `{"scale", "strength"?}` makes it there first (pass 1), enlarges the
decoded picture by `scale` (PIL Lanczos) and runs the last `Trunc(steps *
strength)` steps at the enlarged size from it (pass 2; the job counts them
with `Img2ImgStepCount`), same prompt, seed,
guidance and sampler. `strength` absent or `null`: the entry's
`defaults.highres_strength`. The enlarged size is each side times `scale`,
rounded to a multiple of `size_multiple` (`ImageHighResSize`, the library's
`HighResSide`, which `HighResSizeFor` uses: `round(side * scale /
multiple) * multiple`, a half to the even neighbour), and it must differ
from `width` x `height`. `width` x `height` obeys every size limit above; the
enlarged size obeys `side_max` only, not `pixels_max`: `pixels_max` says
what the model draws well from noise, and the high res fix exists to go past
it. The server sets no limit from graphics card memory: whether a machine can
hold the enlarged size is found when the job runs. A failed graphics card
call ends the job with the graphics card sentence below; when the computer
runs out of main memory, the operating system ends the server process and no
sentence is shown. Every other field of the
request combines with it (each offered sampler runs image to image), except
an image to start from.

Style (Stable Diffusion only, `HasStyles` in `csWebUIImageFamilies`): `style`
names one [style](#get-apiimage-styles-post-apiimage-styles-delete-apiimage-stylesid)
and its `strength`, 0.1 to 2, default 1; absent or `null` means none. It
combines with every other field. The style is merged into the weights as the
model reads them (`TStableDiffusionPipeline.AddLoRA`): another style, another
strength or none again reads the text encoder and the UNet from their files,
with the phase line and detail `Applying the style`. The same style and
strength, or no style twice, read nothing. Before the read,
`TStableDiffusionPipeline.CheckLoRA` checks the style against the model's
files. A style that does not fit fails the job with "The style NAME does not
fit MODEL. Choose another style or None." and a loaded model stays loaded. A
read that fails or is stopped unloads the model. A style stays reserved until
the job ends (`DELETE` then answers 409).

Otherwise it submits a compute job of kind `image`, titled `Image · <start
of the prompt>`; `result` holds `checkpoint`, `stage`,
`generating_started_ms` and at the end `output`: `settings` are the checked
request (`prompt`, `width`, `height`, and `negative_prompt`, `steps`,
`guidance`, `seed`, `sampler`, `karras_sigmas` when sent; `highres_fix` when
sent, as `{"scale", "strength"}` with the strength used; `source` and the
`strength` used with an image to start from; `mask` true with a mask; `style`
when sent, as `{"id", "name", "strength"}`), `info` is
`{"width", "height", "steps", "step_count", "guidance", "seed", "scheduler",
"sampler", "sampler_name", "karras_sigmas", "elapsed_seconds"}`:
`width` and `height` the PNG's (the enlarged size with the high res fix),
`steps` the steps asked, `step_count` the denoising passes the pipeline ran
(both passes of a high res fix; only the steps that `strength` leaves with an
image to start from, whose size as read is in `input_width` and `input_height`)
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
does not show as "Step 26 of 25"). With an image to start from `n` is the
steps that `strength` leaves (25 at 0.6: 15), and the detail is `Reading the
image` while the job reads and encodes it, also when it first rebuilds the
networks for a new size. With the high res fix `n` is the steps of
both passes (25 and `Img2ImgStepCount(25, 0.5)` = 12: 37) and the detail
names the pass: `Pass 1 of 2 · step 12 of 37`, then `Pass 2 of 2: enlarging
to 768 × 768` from pass 1's decode on, while pass 1 is decoded, enlarged and
encoded (the library's phases there: `sdphLoadVae` for the first size's
decoder when it rebuilds, `sdphDecode`, `sdphLoadVae` for the 768 x 768 VAE
encoder; the job reads `GeneratePassIndex` and `GeneratePassCount` to tell
them from the end), `Pass 2 of 2: preparing for 768 × 768` while the UNet is
built for pass 2 (`sdphLoadUNet`), `Pass 2 of 2: refining at 768 × 768 ·
step 26 of 37`, then `Finishing the image` while the 768 x 768 decoder is
built and decodes; the step and fraction keep their values between the
passes. The fraction counts a pass-2 step as its pixels over pass 1's
(768 x 768 over 512 x 512: 2.25 steps), so the ETA does not run out during
pass 2. Stop takes effect where an event fires: at each step and when a
part starts (text encoder, a network build, a decode). A part already
running finishes first: Stop pressed during pass 1's decode waits for it,
during the VAE encoder's build for the build and the encode (no event
between them), and takes effect when the pass 2 UNet build starts.
`Reading the description` while the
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
| `stable-diffusion` | `TStableDiffusionPipeline`, int8 UNet and text encoder, FP32 VAE decoder | `LoadComponents(Width, Height)` at the first request's size, so the first image does not build twice: `Reading the text encoder`, `Reading the image network` (UNet), `Reading the image decoder` (VAE decoder); they stay loaded | Another size rebuilds the UNet and the VAE decoder from the weights in memory (one phase line `Preparing for the new size W × H`; no file is read, `WeightFileLoadCount` stays). A prompt longer than the text encoder's window reads the text encoder again (`Reading the text encoder`). The first denoise phase restarts the global random numbers at `Seed xor $9E3779B9`, so a sampler that adds noise at each step (Euler a, DPM++ 2M SDE, LCM: only as the model's own scheduler) draws the same noise again for the same seed. With an image to start from, the noise of its VAE sample comes from that seed, and the step noise from a seed drawn after it. The first image to start from reads the FP32 VAE encoder from its file; its weights then stay loaded until the model is unloaded. CFG runs when guidance is above 1, with the negative prompt or an empty one |
| `qwen-image-2.1` | `TQwenImage21Pipeline`, int4 transformer, int8 text encoder, FP32 VAE decoder | Checks `processor/tokenizer.json`, then `LoadComponents`: `Reading the text encoder`, `Reading the image network` (transformer, its int4 weights uploaded to the graphics card with OpenCL), `Reading the image decoder`; they stay loaded until the model is unloaded (as for Stable Diffusion: another model, a changed engine setting, `POST /api/unload`, a failed graphics card call or running out of memory during an image) | No file is read; each image builds its networks for its size and frees them after their stage. The last prompt's and the last negative prompt's encoded rows are kept with the model, so the same text again skips the text encoder (`Reading the description` shows only while a new text is encoded). Guidance above 1 encodes the negative prompt, an empty one included; the web UI does this on purpose, while `examples/QwenImage` and diffusers guide only when a negative prompt is given (as with `--negative-prompt ""`), and each step then runs the transformer on both prompts; at guidance 1 a negative prompt is ignored. Stop takes effect between stages and at each step, not inside the read of a part |

A part that cannot be read (also one read for an edit, Qwen-Image) fails
the job with `CheckpointLoadFailureText`; running out of memory says "The
server ran out of memory while making the image. Choose a smaller size or
a smaller model." (with the high res fix: "… Turn "High res fix" off, or
choose a smaller size."), and during an image the job then unloads the
model (`TWebUICheckpointSlot.Unload`), so its kept parts leave the most room
to the next try; another failure says "The image could not be made
(...). Change the description or choose a smaller size, then press Generate
again."

A failed graphics card call (the library raises `ENeuralOpenCLFailure`
during the load or the image, most likely out of device memory) fails the
job with "The graphics card could not finish this image; it probably ran
out of memory. Choose a smaller size or a smaller model." (with the high res
fix: "… Turn "High res fix" off, or choose a smaller size."). During an
image the job then unloads the model on the compute thread
(`TWebUICheckpointSlot.Unload`): its device memory may hold the failed
calls' buffers. `GET /api/checkpoint-states` gives the entry its
`disk_state` again (not `loaded`), and the next request loads the model
again (`stage` "loading"), as the page shows for a model that is not loaded.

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
`"karras_sigmas"` (the Karras setting the default sampler runs with) and
`"highres_scale"` and `"highres_strength"` (1.5 and 0.5 unless the catalogue
entry sets them) for Stable Diffusion (`ImageDefaultsJSON`). A family with
the high res fix (`HasHighResFix` in `csWebUIImageFamilies`, Stable
Diffusion) adds `limits.highres_fix`: `{"scales": [1.5, 2], "scale_max": 4}`, the
scales the page offers and the largest a request may ask; Qwen-Image has
none, and the page shows the switch only when it is there. A family that can
start from an image adds `limits.start_image`: `{"strength_default": 0.6,
"input_pixels_max", "input_side_max", "upload_bytes_max", "mask": true}`:
the `_max` values are the upload store's limits, `mask` says that `mask_upload`
works. A family with styles adds `limits.styles`: `{"strength_min": 0.1,
"strength_max": 2, "strength_default": 1}`. The size multiple, the native side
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
`width` and `height` are the first size preset. An entry with `can_edit` also
has `defaults.edit_pixels` and `defaults.edit_steps` (see `POST
/api/image-edit`); text to image does not read them. `defaults.sampler` (an id
above or `"auto"`) and `defaults.karras_sigmas` are read only for a family
with samplers; the loader refuses them for Qwen-Image, refuses an unknown
sampler (`euler-a` and `dpm++2m-sde` included), and refuses `karras_sigmas: true` unless the default sampler is one
that uses it (`"auto"` does not count: the model's own is not known before
download). The client holds none of
these numbers.

### `GET /api/image-styles`, `POST /api/image-styles`, `DELETE /api/image-styles/<id>`

A style is a LoRA file for Stable Diffusion 1.x or 2.x that the user uploaded.
`GET` returns `{"now_ms", "styles": [{"id", "name", "size_bytes",
"added_ms"}]}`, by name. No reply has the path of a file.

To add one, POST `{"name": "Watercolour", "files": [{"name":
"any.safetensors", "size": 151112}]}`: one `.safetensors` file of at most
1 GiB, and a name of 1 to 80 characters. `upload_id`, the `upload` reply,
`upload_in_progress`, the chunks to
`/api/image-styles/<id>?index=0&offset=N`, the position query, the repeated
chunks and `DELETE /api/image-styles/<id>?unfinished=1` work as for
[folder imports](#folder-imports), with `style` in place of `dataset`. The
last chunk returns `style`, after `CheckImageStyleFile` read the names and
shapes in the file's header:

| Status, `code` | When; sentence |
| --- | --- |
| 400 `style_unsupported` | "This is a LoHa or LoKr style. WebUI reads LoRA styles only." |
| 400 `style_unsupported` | "This is a DoRA style, which WebUI cannot use." |
| 400 `style_unsupported` | Keys of a second text encoder, or a UNet text input 2048 wide: "This style is for Stable Diffusion XL. Choose one for Stable Diffusion 1.5." |
| 400 `style_unsupported` | `lora_mid` keys: "This is a LoCon style with middle layers (Tucker), which WebUI cannot use." |
| 400 `style_unsupported` | "This style is for another kind of image model." |
| 400 `style_unsupported` | No LoRA pair: "This file holds no style (LoRA)." |
| 400 `style_import_invalid` | A wrong name, file type, count or size, or a damaged file; `message` says which |
| 500 `style_not_saved` | The style could not be written |

`DELETE /api/image-styles/<id>` removes the style and its file and returns
`{"deleted": true}`; images made with it are kept. Errors: 404
`style_unknown`, and 409 `style_in_use` while a waiting or running image
uses the style.

## Uploads

### `POST /api/uploads`

Sends one image for a later job or chat message. The body is the raw bytes of the image file,
with `Content-Type: application/octet-stream` or `image/<anything>` and a
`Content-Length`. The page must always set `Content-Type:
application/octet-stream` itself: `fetch(url, {method: "POST", body: file})`
sends no type when `file.type` is empty, and a missing type stays refused
(415). Those two types are not CORS-safelisted, so another site's page could only
send them after a preflight, which this server never answers; the `Origin`
check applies too. `multipart/form-data` is refused (415) because a plain
HTML form on another site can send it.

Reply `{"now_ms": ..., "upload": {"id":
"20261214-171702-123-85b64702aa644ca5ab70f8f4cdfb1c9b", "width": 640,
"height": 480, "bytes": 81234, "format": "jpeg", "has_alpha": false}}`:
`bytes` and `format` describe the file as it was sent; `has_alpha` is true
when a pixel is not fully opaque (then the stored PNG is RGBA). The id is a
time id of the outputs scheme (`NewWebUITimeId` of `server/uwebuioutputs.pas`),
`-` and 32 random hex digits (`CreateGUID`, the system's random source;
`IsWebUIUploadId`): a held id lives as long as its conversation, so it must not
be guessable from the time.

**Limits** (`server/uwebuiuploads.pas`):

| Constant | Value | Meaning |
| --- | --- | --- |
| `csWebUIMaxUploadBytes` | 32 MiB | Largest body; checked on `Content-Length` before the body is read |
| `csWebUIMaxUploadSide` | 4096 | Longest side in pixels |
| `csWebUIMaxUploadPixels` | 4,194,304 (2048 × 2048) | Most pixels |
| `csWebUIMaxWaitingUploads` | 10 | Uploads kept until a job takes them or a chat request holds them; the oldest goes first |
| `csWebUIMaxHeldUploads` | 40 | Uploads chat conversations hold; the least recently used that no reply reads goes first |
| `csWebUIMaxHeldUploadBytes` | 512 MiB | Stored bytes of the held uploads, the same rule |
| `csWebUIUploadBodyTimeMs` | 120 s | The whole body must arrive within it (408 after); 32 MiB on 127.0.0.1 takes under a second, a remote browser needs about 2.3 Mbit/s |
| `csWebUIMaxJPEGScans` | 100 | Most scans in a progressive JPEG (decode time; see [`SECURITY.md`](SECURITY.md#uploaded-images)) |

One upload is received, checked and stored at a time: the route's body slot
is taken before the body is read and given back when the request ends. The
decode runs on the HTTP thread, not on the compute lane, so an upload never
waits behind a model job. The pixel limits are a parameter of
`DecodeUploadedImage` and `TWebUIUploadStore.AddImage`; a caller may pass smaller
ones, never larger ones (the store uses the smaller of the two).

**Answers**:

| Status, `error.code` | When | Sentence |
| --- | --- | --- |
| 200 | Stored | |
| 400 `upload_empty` | No body | "The request held no image. Choose an image file, then send it again." |
| 400 `invalid_content_length` | `Content-Length` not plain digits | "The request stated its length in a form this program does not read. Send it again from this program's page." |
| 400 `body_incomplete` | The body ended before its `Content-Length` | "The image did not arrive completely. Check the connection, then send the image again." |
| 400 `not_an_image` | No known signature (text, TGA, anything else) | "This file is not an image this program can read. Choose a PNG, JPEG or BMP image." |
| 400 `image_format_not_accepted` | A known format this program refuses ([`SECURITY.md`](SECURITY.md#uploaded-images)) | "<Kind> cannot be read by this program. Save the image as PNG or JPEG, then choose it again." |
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

Which image formats are accepted, and why, is in [`SECURITY.md`](SECURITY.md#uploaded-images).

**Store** (`TWebUIUploadStore`, storage only; the routes' transfer slots
belong to `TWebUIUploadsFeature`): one store for every kind
(`TWebUIUploadKind`: images, sounds, two kinds of video and saved
classifiers), at most 10 waiting images, 10 sounds and 2 of each other kind (a
new one pushes out the oldest of its own kind only, so sounds never push out
an image). `AddImage` decodes the image once, here, and writes it
as PNG; `AddAudio` checks the WAV file (`CheckUploadedWav`) and keeps its
bytes as sent; `AddVideo` and `AddClassifierFile` keep the bytes too. All go
through `Keep`, which writes `<id>.<extension>.tmp`, then renames it to
`<id>.png`, `.wav`, `.mp4` or `.zip`. At start the server deletes the
files of `<data>/uploads/` whose names the store writes (those four and their
`.tmp`, with an id of the outputs shape; the names are
collected first, then deleted) and prints how many; other files, folders and
anything behind a linked `uploads` folder stay. `Take(Id, Kind, Upload)`
hands a waiting upload of that kind to a job once (the job deletes the file
when it ends; an upload of another kind is "unknown" to it); `Discard(Id)`
deletes a waiting one. For chat: `Find` looks up a waiting or held upload
without changing anything; `Borrow(Ids, Kinds, ...)` moves the named uploads
to the held list (all or nothing) and counts one borrow each; `GiveBack(Ids)`
ends the borrows and applies the held caps; `Remove(Id)` deletes a waiting or
held upload (a borrowed one when its last borrow ends). All are thread-safe
(one lock).

### `DELETE /api/uploads/<id>`

Deletes the upload `<id>`, waiting or held: the page calls it when the user
deletes a conversation (once per attachment) or removes an attachment from a
message before sending it. A held upload a reply is reading is deleted when
that reply ends. Reply 200 `{"now_ms": ..., "id": "<id>", "deleted": true}`;
`"deleted": false` when the store does not hold it (already gone). An `<id>`
that is not of the upload shape is 404.

### `POST /api/uploads/audio`

Sends one sound for a later job (Transcribe) or chat message. The body is the raw bytes of a
WAV file, with `Content-Type: application/octet-stream` or `audio/<anything>`
and a `Content-Length`; the same request rules as `POST /api/uploads` (the
page sets `application/octet-stream` itself; `multipart/form-data` and
`image/` types are 415). The route has its own body slot, so a sound and an
image may arrive at the same time; two sounds may not (429).

**One format only:** RIFF WAVE, format tag 1 (PCM), 16 bits per sample, 1 or
2 channels, 8,000 to 48,000 samples per second, at most
`csWebUIMaxUploadAudioSeconds` (600 s, 10 minutes; `limits.seconds_max`)
and `csWebUIMaxUploadAudioBytes` (110 MiB), and at least a tenth of a second.
600 s of 48 kHz stereo, the largest sound within the other limits, is 109.9 MiB;
to arrive within the 120 s of `csWebUIUploadBodyTimeMs` it needs about
7.7 Mbit/s. For Transcribe and Chat the page decodes every format in the browser
(Web Audio) and sends 16 kHz mono 16-bit WAV (18.3 MiB for 600 s), so
`seconds_max` is the limit the user meets. Why only this
format, and the header rules, are in
[`SECURITY.md`](SECURITY.md#uploaded-sounds). The checked bytes are stored
unchanged as `<id>.wav`.

Reply `{"now_ms": ..., "upload": {"id":
"20261214-171702-123-773c860edbfa4744a733e9d6769b2426", "bytes": 320044, "format": "wav", "sample_rate": 16000, "channels": 1,
"duration_seconds": 10}}`.

**Answers** besides those every upload route gives (403, 405, 408, 411, 413,
429, 500 as in `POST /api/uploads`, with "sound" for "image": "The sound did
not arrive completely...", "Another sound is being received...", "The sound
took longer than 2 minutes to arrive. Choose a shorter recording, or check the
connection, then send it again.", "This file is larger than 110 MB. Choose a
shorter recording.", "The sound could not be saved in <folder>..."):

| Status, `error.code` | When | Sentence |
| --- | --- | --- |
| 200 | Stored | |
| 400 `upload_empty` | No body | "The request held no sound. Choose a sound file, then send it again." |
| 400 `not_audio` | Not RIFF WAVE, and no other known sound signature | "This file is not a WAV sound file. Send the sound as a WAV file of 16-bit PCM, mono or stereo." |
| 400 `audio_format_not_accepted` | MP3, Ogg, FLAC, M4A/MP4, WebM/Matroska, AIFF; a WAV of another format tag, bit depth, channel count or rate | "<Kind> cannot be read by this program. Send the sound as a WAV file of 16-bit PCM, mono or stereo, 8,000 to 48,000 samples per second." (<Kind>: "MP3 sound files", "This kind of WAV file (compressed, floating point or extensible)", "WAV files of 24 bits per sample", "WAV files of 6 channels", "WAV files of 96,000 samples per second", ...) |
| 400 `audio_damaged` | A size or field that does not add up, or more than 16 chunks (below) | "This sound file is damaged or incomplete, so this program cannot read it. Choose another file, or save this one again." |
| 400 `audio_empty` | Less than a tenth of a second | "This sound file holds no sound, or less than a tenth of a second. Choose another file." |
| 400 `audio_too_long` | Longer than 600 s | "This recording is 12 minutes 5 seconds long; this program takes at most 10 minutes. Choose a shorter recording, or cut this one first." |
| 415 | Another `Content-Type`, or none | "The sound was sent in a form this program does not take. Reload the page, then send the sound again." |

### `POST /api/uploads/video`

Sends one video for Video Enlarge, Video Cut Out or hiding faces. The body is the raw bytes of an MP4 or MOV
file (`Content-Type: application/octet-stream` or `video/<anything>`, with a
`Content-Length`); the request rules of `POST /api/uploads`, with the video
limits: at most `csWebUIMaxUploadVideoBytes` (512 MiB; the server holds a
request body in memory, so one video arrives at a time: its own body slot,
429 for a second), 10 minutes to arrive (`csWebUIVideoUploadBodyTimeMs`), and
at most 2 waiting video uploads (`csWebUIMaxWaitingVideoUploads`; a third
drops the oldest). A larger `Content-Length` is 413 before the body is read
("This file is larger than 512 MB. Choose a shorter video, or cut this one
first.").

Checks, in order (`server/uwebuiuploads.pas` `CheckUploadedVideo`, then
`server/uwebuivideo.pas` `TWebUIVideoProber`): the bytes are a QuickTime box
structure (the first box is `ftyp`, `moov`, `mdat`, `free`, `skip`, `wide` or
`pnot`; every top-level box has a printable type and a size inside the file;
one `moov`; at most 100,000 boxes); the file is written as `<id>.mp4.tmp`,
read by `ffprobe` (arguments in [`SECURITY.md`](SECURITY.md#uploaded-videos);
its stdout only), then renamed `<id>.mp4`; every number ffprobe gives is
range-checked and the facts must keep within the limits below. A refused file
is deleted. While ffmpeg, its encoders or ffprobe are missing, every request
is refused with 409 `ffmpeg_missing` before its body is read.

The picture is the video stream with the most frames (`nb_frames`, else
duration × rate), cover pictures (`attached_pic`) left out; on a tie the one
flagged default, then the first. The first sound stream is the sound.

Reply `{"now_ms": ..., "upload": {"id": "...", "bytes": 36620, "format": "mp4",
"width": 256, "height": 144, "frame_rate": "24/1", "frame_rate_value": 24,
"frame_count": 24, "duration_seconds": 1, "rotation": 0, "has_audio": true,
"audio_codec": "aac"}}`. `width` and `height` are the upright size (a video
with a rotation of 90 or 270 has them swapped; ffmpeg turns its frames upright);
`frame_rate` is ffprobe's `r_frame_rate` as a fraction, kept exactly;
`frame_count` is the stream's `nb_frames`, else duration × rate. The
`sample_aspect_ratio` of the stream (anamorphic video) is kept in the result.

| Status, `error.code` | When | Sentence |
| --- | --- | --- |
| 200 | Stored | |
| 400 `upload_empty` | No body | "The request held no video. Choose a video file, then send it again." |
| 400 `video_format_not_accepted` | Not a QuickTime box structure (a text file named `.mp4`, WebM, AVI, ...) | "This file is not an MP4 or MOV video, the kinds this program reads. Choose an MP4 video (phones and cameras make them), or save this one as MP4 first." |
| 400 `video_damaged` | A box that does not add up; ffprobe fails or gives no size or frames | "This video file is damaged or incomplete, so this program cannot read it. Choose another file, or save this video again." (or ffprobe's reason) |
| 400 `video_no_picture` | No video stream (a cover picture does not count) | "This file holds no moving picture, only sound or data. Choose a video file." |
| 400 `video_frame_rate` | `r_frame_rate` outside 1..120, or more than 1 % from `avg_frame_rate` (a variable rate) | "This video has no fixed frame rate between 1 and 120 frames a second, so this program cannot keep its timing. Save it again with a fixed frame rate (for example 30 frames a second), then choose it again." |
| 400 `video_too_large` | A side above 4,096 or more than 4,194,304 pixels (the picture limits) | "This video is 5,000 × 3,000 pixels; this program takes video frames of at most 4,096 pixels a side and 4,194,304 pixels in all, as it does for a picture. Choose a smaller video." |
| 400 `video_too_long` | Longer than 600 s (`csWebUIMaxVideoSeconds`) | "This video is longer than 10 minutes; this program takes videos of at most that. Choose a shorter video, or cut this one first." |
| 400 `video_too_many_frames` | More than 36,000 frames (`csWebUIMaxVideoFrames`: 10 minutes at 60 frames a second) | "This video has more than 36,000 frames, the most this program takes (each frame is one picture's work). Choose a shorter video, or cut this one first." |
| 500 `video_not_read` | ffprobe could not be started, or its answer could not be taken in | "ffprobe could not be started to read the video: ... Try again; if it fails again, start this program again." / "This video could not be read (...). Try again; if it fails again, choose another video." |
| 409 `ffmpeg_missing` | `video_unavailable_text` of `GET /api/system` is set | that sentence |
| 415 | Another `Content-Type`, or none | as the other upload routes, with "video" |

### `POST /api/uploads/classifier`

Sends one saved classifier for [`POST /api/classifiers`](#post-apiclassifiers).
The body is the raw bytes of the ZIP file (`Content-Type:
application/octet-stream` or `application/zip`, with a `Content-Length`); the
request rules of `POST /api/uploads` with "file" for "image", at most 64 MiB
(`csWebUIMaxUploadClassifierBytes`), a body slot of its own and at most 2
waiting uploads. This route only looks at the first bytes; `POST
/api/classifiers` checks the content.

Reply `{"now_ms": ..., "upload": {"id": "...", "bytes": 812345, "format":
"zip"}}`.

| Status, `error.code` | When | Sentence |
| --- | --- | --- |
| 400 `upload_empty` | No body | "The request held no file. Choose a file, then send it again." |
| 400 `classifier_file_not_zip` | Not a ZIP file | "This file is not a classifier saved by this program, which is a ZIP file. Choose another file." |
| 413 `request_too_large` | Above 64 MiB | "This file is larger than 64 MB. A classifier saved by this program is smaller. Choose another file." |

### `POST /api/uploads/subtitle-video`

Sends one video for `POST /api/subtitle-video`. Body, checks, reply and refusals are
those of `POST /api/uploads/video`, but only the streams are copied later, so any frame rate
(also a variable one), size and frame count is taken, up to 4 hours
(`csWebUIMaxSubtitleVideoSeconds`). `duration_seconds` is that of the whole file. Both routes
share the one body slot; at most 2 uploads of each wait. An upload serves only the
job of its route: any other job answers 404 `upload_unknown`.

## Image Enlarge

### `POST /api/upscale`

Image Enlarge: makes a picture twice as wide and twice as tall with the CAI
Super Resolution network (`server/uwebuiupscale.pas`), on the graphics card
or the CPU as `use_graphics_card` says (a change of it reloads the model at
the next request). Body, one source:

```jsonc
{"upload": "<id from POST /api/uploads>", "name": "photo.jpg",  // name: optional
 "model": "cai-super-resolution-2x"}                            // optional
{"output": {"kind": "image" | "upscale" | "cutout" | "colorize" | "blur" | "detect" | "erase", "id": "<output id>"}, "model": "..."}
```

`model` absent or null: the recommended `upscale` entry. `name` is the file
name the user chose, for display only (1 to 255 characters once trimmed, no
control characters or text-direction marks); it is recorded with an upload
source and is never used as a file name. Answer: `{"now_ms", "job"}`, a
compute job of kind `upscale` titled "Enlarge · <name>" ("Enlarge · image
from Image", "Enlarge · enlarged image", "Enlarge · cut-out image", "Enlarge ·
colorized image", "Enlarge · blurred image", "Enlarge · image from Find Objects" and "Enlarge · image with an erased part" for an output source). Refusals
(`error.code`), checked in this order:

| Status | `code` | When |
| --- | --- | --- |
| 400 / 404 / 409 | `invalid_model`, `unknown_model`, `wrong_model`, `model_not_downloaded` | as the other features, with "image enlarge model" |
| 400 | `name_invalid` | `name` is not a usable display name |
| 400 | `source_missing` | neither `upload` nor `output`, or both |
| 400 | `source_invalid` | `output` is not `{"kind": "image", "upscale", "cutout", "colorize", "blur", "detect" or "erase", "id"}`, or `upload` is not a text |
| 404 | `source_unknown` | no such output: "This image was deleted. Choose another image." |
| 404 | `upload_unknown` | no such waiting upload: "This image is no longer on the server. Choose the image again." |
| 400 | `image_too_large` | more than 4,194,304 pixels (2048 × 2048) or a side above 4,096 (the upload store's sentence, in pixels) |

The source fields are checked by `CheckImageSourceRequest`
(`server/uwebuiuploads.pas`), which Image and Image Edit share; the job reads the
source with `ReadImageSource`. The upload is taken (`TWebUIUploadStore.Take`) last; from then on it is used
once and deleted when its job ends, whatever the outcome (done, failed,
cancelled, cancelled while queued: `TWebUIJob.Finished`), and when the request
is refused after the take. An output source is copied, never changed.

Phases: the load adds `Loading <name>`, `Reading the model`, `Running on CPU`
(or the OpenCL device),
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
"upscale" | "cutout" | "colorize" | "blur" | "detect" | "erase", "id"}` (an output enlarged again, or a Cut Out
result). The server keeps up to 200 and deletes the oldest not marked Keep.
Failures (job `error`): an image that cannot be read; "The server ran out
of memory while enlarging the image. Choose a smaller image."; a damaged or
other model file ("<name> could not be loaded (the file holds another
network). Its file <path> comes with this program and may be damaged: install
the program again."). The loader checks the file's structure line against the
layers `THistoricalNets.AddCAISuperResolution` builds (class and output size
of each layer, for the file's input size) before it reads the weights.

The page is described in [`CLIENT.md`](CLIENT.md#image-enlarge).

### `POST /api/upscale/video`

Video Enlarge (`server/uwebuivideo.pas`): every frame of a video upload is
enlarged by the Image Enlarge model, as `POST /api/upscale` enlarges one
picture (`TWebUIUpscaler.Upscale`, called per frame). Body:

```jsonc
{"upload": "<id from POST /api/uploads/video>", "name": "clip.mp4",  // name: optional
 "model": "cai-super-resolution-2x",                                  // optional
 "start_seconds": 2.5, "end_seconds": 7}                              // optional: a part
```

`start_seconds` (absent: 0) and `end_seconds` (absent: the video's end) make
only that part of the video, each time rounded to the nearest frame
(`VideoPartFrames`); without both the whole video is made. The limits of the
upload stay those of the whole video.

Answer: `{"now_ms", "job"}`, a compute job of kind `video_upscale` titled
"Enlarge video · <name>". Refusals, in this order: the model refusals of
`POST /api/upscale`; 409 `ffmpeg_missing` (the sentence of
`video_unavailable_text`); 429 `video_jobs_busy` when 2 video jobs are
queued or running, all kinds of `csWebUIVideoJobKinds` counted together
(`csWebUIMaxActiveVideoJobs`: each holds its upload of up to 512 MiB on disk
until it ends; "2 videos are already being made or waiting (Image Enlarge,
Cut Out, Find Objects and Transcribe together). Wait until one is done, or stop one, then press
Enlarge video again."); 400 `start_seconds_out_of_range`,
`end_seconds_out_of_range` (not a number from 0 to 600, or outside the video:
"This video is 3.2 seconds long. Choose a To time within it."; an end at most
one frame past the video is its end) and `video_part_empty` ("The part must
hold at least one frame. Choose a To time later than From."), the upload kept;
`name_invalid`; 400 `source_missing` ("Give the
video to enlarge as "upload" (the id that POST /api/uploads/video gave).
Choose a video, then press Enlarge."), `source_invalid`; 404
`upload_unknown`. The upload is taken last and deleted when the job ends,
whatever the outcome.

The job: the model loads once per job (the phases `Loading <name>` ...
`Loaded <name>` only when it is not the loaded model), then `Reading the
video` (ffprobe again on the stored file), `Enlarging the frames` with
`detail` "Frame 12 of 72" (`step` / `step_count`; `generating_started_ms` is
set at the first frame, so the ETA counts frames), `Finishing the video`.
Stop is checked while ffprobe reads the video, between the tiles of each
frame and while waiting on ffmpeg, in every phase; the job then ends as
cancelled (never failed), both ffmpeg runs are killed and nothing is kept.

Output: `<id>.mp4` in `outputs/video_upscale/`, H.264 (libx264, CRF 18,
preset medium) yuv420p BT.709 limited range, `+faststart`, the frame rate of
the upload exactly, twice the upright size (even, as twice any size is), the
upload's sample aspect ratio, the sound stream copied when it is AAC or MP3
(else made AAC 192 kb/s) and cut at the picture's length (`-t` on the sound's
input: the probed frames × D / N in whole microseconds; `-shortest` drops the
last frame in ffmpeg 6.1; for a part its own frames, and AAC always when it
starts after the video's first frame, since a copied sound cannot start
exactly there), no
metadata or chapters of the upload; and `<id>.poster.png`, the first enlarged
frame (both written as `.tmp` and renamed when the job is done). `/files/`
sends a file above 2 GiB only by byte ranges (a range is cut to 2 GiB − 1
byte, which a video element follows with the next one); a whole-file request
for it is 500, so the page hides Save for such a result and names its file in
the data folder. The item:

```json
{"id": "20261215-180008-171", "kind": "video_upscale", "file": "20261215-180008-171.mp4",
 "url": "/files/video_upscale/20261215-180008-171.mp4",
 "poster_url": "/files/video_upscale/20261215-180008-171.poster.png",
 "settings": {"source": {"kind": "upload", "name": "clip.mp4"}},
 "info": {"frames": 24, "input_width": 256, "input_height": 144, "width": 512,
   "height": 288, "scale": 2, "frame_rate": "24/1", "frame_rate_value": 24,
   "duration_seconds": 1, "sound": "copied", "bytes": 90038,
   "seconds_per_frame": 4.077, "elapsed_seconds": 97.4}}
```

`sound` is `none`, `copied` or `aac`. For a part, `settings` also has the
requested `start_seconds` and `end_seconds`, and `info` the exact ones of the
frames made. Failures (job `error`): the video
reader's or the encoder's sentence ("The video could not be read: ffmpeg
stopped with exit code 1 ("..."). Choose another file, or save this video
again.", "The new video was not made: ..."); a video with more frames
than its index said and more than `frames_max`; "This video holds no
frames."; no step of ffmpeg may wait more than 300 s
(`csWebUIVideoStepTimeLimitMs`).

`POST /api/cutout/video` (Video Cut Out, under [Cut Out](#cut-out)) and
`POST /api/detect/video` (under [Find Objects](#find-objects)) run the same frame
loop.

## Image Edit

### `POST /api/image-edit`

Image Edit: changes a picture by an instruction ("Make the red ball blue")
with an image model whose catalogue entry has `can_edit` true (Qwen-Image
2.1; `server/uwebuiimage.pas`, `TWebUIImageEditFeature`). Editing is part of
the Image task: the job kind and the output kind are `image`, so an edited
picture is listed among the Image results and can be enlarged or edited
again. Body, one source exactly as Image Enlarge takes it, plus the fields of
`POST /api/image` except the size and the sampler:

```jsonc
{"upload": "<id from POST /api/uploads>", "name": "photo.jpg",  // name: optional
 "prompt": "Make the red ball blue",                            // required
 "model": "qwen-image-2.1", "negative_prompt": "...",           // optional
 "steps": 40, "guidance": 1, "seed": 42}                        // optional
{"output": {"kind": "image" | "upscale" | "cutout" | "colorize" | "blur" | "detect" | "erase", "id": "<output id>"}, "prompt": "..."}
```

`model` absent or null: the recommended `image` entry when it can edit, else
the first `image` entry with `can_edit` in catalogue order. `steps`,
`guidance`, `seed` and `negative_prompt` follow the entry's `limits` and
`defaults` (the same as `POST /api/image`; the negative prompt acts only with
guidance above 1, and an empty one is used then, as for `POST /api/image`),
except that `steps` absent is `defaults.edit_steps`: 40 for Qwen-Image 2.1,
the provider's edit example (`num_inference_steps=40`), while its text to
image default stays 18. `size`, `width`, `height`, `sampler` and `karras_sigmas`
are not read: the edited picture keeps the shape of the source (below). The
source fields (`name`, `upload`, `output`) are checked by the same code as
Image Enlarge (`CheckImageSourceRequest` in `server/uwebuiuploads.pas`).
Answer: `{"now_ms", "job"}`, a compute job of kind `image` titled
"Edit · <start of the instruction>". Refusals (`error.code`), checked in this
order:

| Status | `code` | When |
| --- | --- | --- |
| 400 / 404 / 409 | `invalid_model`, `unknown_model`, `wrong_model`, `model_not_downloaded` | as `POST /api/image`, with "image editing model"; `wrong_model` also for an image model without `can_edit` ("Stable Diffusion 1.5 is not an image editing model. Choose an image editing model on the Models screen.") |
| 409 | `model_files_incomplete` | the model on disk cannot read images (`TQwenImage21Pipeline.CheckEditSupport`, e.g. neither `processor/preprocessor_config.json` nor `processor/processor_config.json`); checked before the upload is taken, so the upload stays: "The files of Qwen-Image 2.1 are incomplete, so it cannot edit images (<the library's reason>). Get its missing file on the Models screen, then press Edit again." ("Delete it and download it again on …" when no file is known to be missing) |
| 400 | `prompt_empty` | no instruction: "There is no instruction. Say what to change in the image, then press Edit." |
| 400 | `prompt_too_long` | more than 1000 characters: "The instruction has 1200 characters; the limit is 1000. Shorten it and press Edit again." |
| 400 | `negative_prompt_invalid`, `negative_prompt_too_long`, `steps_out_of_range`, `guidance_out_of_range`, `seed_invalid` | as `POST /api/image` |
| 400 | `name_invalid`, `source_missing`, `source_invalid` | as Image Enlarge; `source_missing` says "Give the image to edit: ... Choose an image, then press Edit." |
| 404 | `source_unknown`, `upload_unknown` | as Image Enlarge |
| 400 | `image_too_large` | as Image Enlarge (the upload store's limits) |
| 400 | `image_shape_not_supported` | the edited picture would have a side above `limits.side_max`: "This image is 4000 × 900 pixels; the edited image would be 2144 × 480 pixels, and a side may be at most 2048 pixels. Choose an image at most 4 times as wide as it is tall (or as tall as it is wide), or crop this one first." |

The upload is taken last; from then on it is used once and deleted when its
job ends, whatever the outcome, and when the request is refused after the
take (`image_too_large`, `image_shape_not_supported`), as for Image Enlarge.
An output source is copied, never changed.

**Size.** As diffusers' `QwenImage21Pipeline(image=...)` with its default
`output_resolution` 1024 and `examples/QwenImage --image`: the source is
resized to its own aspect ratio at `limits.edit.area_pixels` pixels (the
entry's `defaults.edit_pixels`: 1024 × 1024 = 1048576 for Qwen-Image 2.1, not
tied to the size presets), each
side rounded to a multiple of 32 (`QwenImage21SizeForAspect`, Python's
round half to even, at least 32), and the edited picture has that size:
`w = round(sqrt(A·r) / 32) · 32`, `h = round(sqrt(A·r) / r / 32) · 32` with
`r` = width / height of the source. A 640 × 480 photo gives 1184 × 896. The
source may be any size the upload store takes.

**Phases and progress** (as `POST /api/image`): the load phases (the
three parts Qwen-Image keeps) when the model is not the loaded one, then per
request `Reading the vision encoder` (the Qwen3-VL vision tower) and `Reading
the image encoder` (the VAE encoder), read for each edit and freed after it. `detail`: `Reading the
image` (the source file), `Preparing the model for this request` while a part
is read, `Reading the image to edit` while the vision tower and the VAE
encoder encode the source (on the CPU), `Reading the description` while the
prompt is encoded, `Step i of n` with the ETA (`generating_started_ms` is set
again at the first step), `Finishing the image`. Stop ends the job between
stages and at each step; the source's encode and a part's read are not cut.

**Record.** An `image` output (`outputs/image/<id>.png`, RGBA) with the
source beside it, `<id>.input.png` (the upload store's PNG, moved, or the
source output's PNG, copied):

```json
{"id": "20261214-230546-088", "kind": "image", "file": "20261214-230546-088.png",
 "url": "/files/image/20261214-230546-088.png",
 "input_url": "/files/image/20261214-230546-088.input.png",
 "companions": {"input": "20261214-230546-088.input.png"},
 "checkpoint": {"id": "qwen-image-2.1", "name": "Qwen-Image 2.1"},
 "settings": {"prompt": "Make the red ball blue", "seed": 42,
   "source": {"kind": "upload", "name": "ball.png"}},
 "info": {"input_width": 640, "input_height": 480, "width": 1184, "height": 896,
   "steps": 18, "step_count": 18, "guidance": 1, "seed": 42,
   "elapsed_seconds": 1279.1}}
```

(This record is from a request made before `edit_steps` existed, at the
then default of 18 steps; a request without `steps` now runs 40.)

`settings` are the checked request (`prompt`, and `negative_prompt`, `steps`,
`guidance`, `seed` when sent) with `source` (`{"kind": "upload", "name"?}` or
`{"kind": "image" | "upscale" | "cutout" | "colorize" | "blur" | "detect" | "erase", "id"}`). A record with `source` and
`strength` is not an edit: `POST /api/image` made it from a start image. `info` is that of
`POST /api/image` (no sampler fields: Qwen-Image has none) plus
`input_width` and `input_height`, the source as read.

Failures (job `error`): the source gone or unreadable (the Image Enlarge
sentences); a part that cannot be read (`CheckpointLoadFailureText`);
"The server ran out of memory while editing the image. Close other
programs, or use a computer with more memory."; another failure "The image
could not be edited (<reason>). Change the instruction or choose another
image, then press Edit again." A checkpoint folder without the vision
processor config (`processor/preprocessor_config.json`, an optional file of
the entry, which the Hub has) is refused at the request
(`model_files_incomplete`); the job checks it again before any part is read.

Model lifetime: the edit loads the same catalogue entry into the same
`TWebUIImageCheckpoint` as `POST /api/image` (no reload between an image and
an edit of one model); for Qwen-Image every part, the vision tower and the
VAE encoder included, is read per request and freed after its stage.

**What the page must do** (the screen part is in
[`../DESIGN.md`](../DESIGN.md#image-edit-on-screen-image)):

1. Read `can_edit` from `GET /api/catalogue`; offer editing only for an image
   model on disk whose `can_edit` is true. Take `limits.edit` and `defaults`
   from `GET /api/checkpoints/<id>`; the Steps field of an edit starts at
   `defaults.edit_steps`, not `defaults.steps`.
2. Let the user choose a picture (drop, paste, Choose) or press Edit on an
   Image or Image Enlarge result (`{"output": {"kind": "image" |
   "upscale", "id"}}`). For a file: check `input_side_max`,
   `input_pixels_max`, `upload_bytes_max` and the shape rule
   (`side_max` with the formula above) before sending, convert it to PNG as
   Image Enlarge does, `POST /api/uploads` with `Content-Type:
   application/octet-stream`, then `POST /api/image-edit` with the upload id
   and the file name as `name`.
3. Show the edited size from the formula ("640 × 480 → 1184 × 896") before
   Edit; no size choice.
4. Follow the job as an Image job (phases, `Step i of n`, ETA, Stop).
5. Show the result with its source (`input_url`) as Image Enlarge's compare
   view does; the caption names the instruction and "Edited" with the steps;
   "Reuse settings" of an edited image fills the instruction, the Advanced
   values and the same source (`{"output": {"kind": "image", "id": <the
   source output>}}` for an output source; an upload source is gone, so the
   page takes the copy kept with the edit, `input_url`, and uploads it again).
6. Edited images (`settings.source` without `settings.strength`) stay in the Image gallery with the
   other images; Enlarge works on them as on any image.

## Transcribe

### `POST /api/transcribe`

Transcribe: turns the speech of a sound upload into text with OpenAI's
Whisper (`server/uwebuitranscribe.pas`, the pipeline of
`examples/WhisperTranscribe`), in 32-bit floats on the graphics card or the
CPU as `use_graphics_card` says. Body:

```jsonc
{"upload": "<id from POST /api/uploads/audio>",
 "name": "interview.mp3",   // optional: the file name the user chose, display only
 "language": "pt",          // optional: the spoken language; absent or null = detect
 "task": "translate",       // optional: "translate" = the text in English; absent, null or "transcribe" = in the spoken language
 "part_start_seconds": 660, // optional: where the upload began in the user's longer recording
 "recording": {"id": "rec-mfa1x2", "part": 2, "part_count": 13, "seconds": 7200},
                            // optional: the upload is a section of a recording sent as several jobs
 "model": "whisper-base"}   // optional: absent or null = the recommended transcribe entry
```

Answer: `{"now_ms", "job"}`, a compute job of kind `transcript` titled
"Transcribe · <name>" ("Transcribe · sound file" without a name). Refusals
(`error.code`), checked in this order:

| Status | `code` | When |
| --- | --- | --- |
| 400 / 404 / 409 | `invalid_model`, `unknown_model`, `wrong_model`, `model_not_downloaded` | as the other features, with "transcription model" |
| 400 | `language_unknown` | `language` is not a code of `limits.languages` (the same 99 for every Whisper entry): ""language" must be one of the codes of limits.languages, such as "en", or absent to detect the language. Choose a language in the list, then press Transcribe again." |
| 400 | `task_invalid` | `task` is another value: ""task" must be "transcribe" or "translate", or absent." |
| 400 | `translation_not_offered` | `task` is `translate` and the model is English-only (`limits.can_translate` false): "<name> knows only English, so it cannot translate. Choose "The spoken language", or another model." |
| 400 | `part_start_invalid` | `part_start_seconds` is not a finite number of 0 or more: ""part_start_seconds" must be a number of seconds, 0 or more, or absent for a whole recording. Choose the part again, then press Transcribe again." |
| 400 | `recording_invalid` | `recording` is not an object with `id` (1 to 64 letters a-z, digits or `-`), `part` and `part_count` (whole numbers, 1 <= `part` <= `part_count` <= 100) and `seconds` (the length of the whole recording, finite and above 0): ""recording" must be {...}, or absent. Choose the recording again, then press Transcribe again." |
| 400 | `name_invalid` | `name` is not a usable display name (as Image Enlarge) |
| 400 | `source_missing` | no `upload`: "Give the sound file to transcribe as "upload" (the id that POST /api/uploads/audio gave). Choose a sound file, then press Transcribe." |
| 400 | `source_invalid` | `upload` is not a text |
| 404 | `upload_unknown` | no such waiting sound upload (an image upload id included): "This sound file is no longer on the server. Choose the sound file again." |

The source is checked by `CheckUploadSourceRequest` (`server/uwebuiuploads.pas`,
beside the image one) and the upload taken last; from then on it is used
once and deleted when its job ends, whatever the outcome (done, failed,
cancelled, cancelled while queued, or a job the job system could not
queue). No refusal comes after the take. **No copy of the sound is kept**:
the record holds only its name.

Phases: the load adds `Loading <name>`, `Reading the model`, `Running on CPU`
(or the OpenCL device),
`Loaded <name>` (only when the model is not the loaded one: it stays loaded
between requests, as Kokoro); each request adds `Reading the sound`, then
`Saving the text`, and `The subtitles could not be made` when only the
subtitles failed. Progress: the sound is cut into parts of at most
30 seconds (Whisper's window); `step` / `step_count` count them, `detail`
"Part 2 of 7";
`generating_started_ms` is reset at the first part, so the ETA counts parts
only. Stop ends the job at the end of the part being transcribed (one part
cannot be stopped midway).

How it computes: the WAV is read (channels averaged) and resampled to
16 kHz (`LoadWavResampledToVolume`). While more than 30 seconds remain, the
part ends in the middle of the quietest 0.15 seconds between its seconds 25
and 30, when these have at most a quarter of the mean energy of those 5
seconds; without such a pause the part is 30 seconds long
(`WhisperPartStarts`). So a 10-minute sound has 20 to 24 parts. Each
part becomes an 80-bin log-mel spectrogram (`ComputeWhisperLogMel`, padded
to 30 s) and goes through the encoder; with `language` absent on a multilingual model, the first part
that is not digital silence picks the language (the decoder's likeliest language token after
`<|startoftranscript|>`, as Hugging Face's `detect_language`) and every part
uses it. When that part is left out (below) or gives no text, the next part picks the
language again, until a part has text. A job with a `recording` and no `language` first looks for the earliest
stored transcript of the same `recording.id` that has text, and takes its language
instead (`FindRecordingLanguage`), so that all sections get one language; jobs run in
order, so the page need not wait between sections. The decoder then starts from `<|startoftranscript|><|lang|>
<|transcribe|><|notimestamps|>` (`WhisperPrologue`; a translation has `<|translate|>`
for `<|transcribe|>`) and takes the likeliest
token at each step (`DecodeWhisperGreedy`, as the example) until the end
token or 224 tokens. Timestamp tokens (ids above `<|notimestamps|>`) are
left out of the text. A part whose decode reaches 224 tokens without the end
token is cut there: the rest of its speech is missing from the text, an
unfinished character at the cut is dropped, and the part is counted in
`info.cut_part_count`. The parts' texts are joined with a space.

Whisper can invent text. The job leaves a part out without running the model when no
sample is above 0.0001 of full scale (`IsDigitalSilence`), and when the probability of the
no-speech token after `<|startoftranscript|>` is above 0.6 and the mean log
probability of the decoded tokens is below -1 (OpenAI's rule,
`IsWhisperPartWithoutSpeech`); `info.left_out_part_count` counts both kinds.
When the tokens at the end of a part repeat (at least 5 copies and 20
tokens), the text keeps one copy (`TrimRepeatedEnd`);
`info.repeated_part_count` counts these parts. `info.token_count` and
`info.cut_part_count` do not count a part left out. Limit: Whisper can be sure of an
invented word, for example in faint noise, and that word stays.

A model whose vocabulary is below 51,865 tokens (English only; none is in the
catalogue) fails a request for a language other than `en`.
Turbo and distilled checkpoints have the token `<|translate|>` but are not
trained to translate: `can_translate` is true for them, and the text may stay
in the spoken language.
Limits of this method: in speech without a pause between seconds 25 and 30
of a part, a word cut by the part boundary may be lost or doubled;
each decode step runs the whole decoder again (the library has no key-value
cache for Whisper), so a part takes longer than its speech lasts on
slower computers.

Output: `<id>.txt` in `outputs/transcript/`, UTF-8, the text and one LF
(`#10`, on every platform; the file is empty when nothing was heard or every part was left out), served
as `text/plain; charset=utf-8`. A transcript with text also gets two subtitle
files with the same cues, `<id>.srt` (`srt_url`, `application/x-subrip`) and
`<id>.vtt` (`vtt_url`, `text/vtt; charset=utf-8`). The item:

```json
{"id": "20261214-101500-123", "kind": "transcript", "file": "20261214-101500-123.txt",
 "url": "/files/transcript/20261214-101500-123.txt",
 "companions": {"srt": "20261214-101500-123.srt", "vtt": "20261214-101500-123.vtt"},
 "srt_url": "/files/transcript/20261214-101500-123.srt",
 "vtt_url": "/files/transcript/20261214-101500-123.vtt",
 "checkpoint": {"id": "whisper-base", "name": "Whisper Base"},
 "settings": {"language": null, "task": "transcribe", "source": {"kind": "upload", "name": "interview.mp3"}},
 "info": {"duration_seconds": 10.2, "language": "en", "language_name": "English",
   "is_language_detected": true, "part_count": 1, "token_count": 23,
   "cut_part_count": 0, "left_out_part_count": 0, "repeated_part_count": 0,
   "preview": "The start of the text, on one line",
   "elapsed_seconds": 14.1}}
```

**Subtitles.** `srt_url` and `vtt_url` are both there or both absent. They are
absent when nothing was heard, when making the subtitles failed (the
transcript stays) and for an item made by a version without subtitles. Both
files are UTF-8 with LF line ends and times from the start of the sound,
hours always written with at least two digits. The VTT is a line `WEBVTT`, an
empty line, then per cue a times line, one or two text lines and an empty
line; it has no cue names, settings, notes or styles, and writes `&`, `<` and
`>` as `&amp;`, `&lt;` and `&gt;`:

```
WEBVTT

00:00:11.640 --> 00:00:15.920
He hoped there would be stew for dinner,
turnips and carrots and bruised potatoes

```

The SRT numbers its cues from 1, writes `,` before the milliseconds, escapes
nothing and replaces `-->` in the text with an arrow character. A cue has at
most two lines of 42 characters and lasts at most 7 seconds; it also ends
at a pause of 0.8 seconds and after a sentence. Cues are in time order, do
not overlap and last at least a millisecond. The times are approximate: they
come from the decoder's attention to the sound (`WhisperWordTimestamps`),
narrowed to where the word is not quiet. Next to a pause with noise or music
in it, a word may take up to 2 seconds of the pause. Where the
aligned words do not give the text of a part, that part's time is shared over
its text by character count. The times of a translation are less exact, since
its words follow the order of English, not of the speech.

`settings.part_start_seconds` is the number of the request, absent when the
request had none. The server only stores it: the subtitle files count from the
start of the upload, and the page adds it to the times it shows.
`settings.recording` is the object of the request, absent when the request had none;
the transcripts of one recording share its `id`. `info.is_language_detected` is
also true for a language taken from an earlier section.
`settings.language` is the code asked for, or null (detect); `info.language`
the one used (null on an English-only model asked for no language, and when no
language was asked for, no earlier section gave one and no part gave text); both are
the spoken language, also for a translation. `settings.task` is `transcribe` or
`translate`; a record without it is in the spoken language.
`info.preview` is the text on one line (control characters as spaces),
at most 200 bytes cut between two characters, with "..." added when cut.
`info.cut_part_count` above 0 means part of the speech may be missing from
the text. The page has a sentence for each of `info.cut_part_count`,
`info.left_out_part_count` and `info.repeated_part_count` above 0; an item made by an
earlier version lacks the last two. The server keeps up to 200 and deletes the oldest
not marked Keep. Failures (job `error`): "<model> knows only English.
Choose English or Detect, or choose another model."; "This sound file is no
longer on the server. Choose the sound file again." (the file vanished
before the job ran); "This sound file could not be read, so it was not
transcribed. Choose another sound file, or save this one again."; "This sound
file holds no sound. Choose another sound file."; "The server ran out of
memory while transcribing the sound. Choose a shorter recording or a smaller
model."; another failure "The sound could not be transcribed (<reason>).
Press Transcribe again, or choose another model." (the upload's path is
replaced by "the sound file" in the reason); a damaged model "<name> could not be loaded (<reason>). ..." as the
other features.

**What the page must do** (the screen is in
[`../DESIGN.md`](../DESIGN.md#transcribe-screen-transcribe), "Transcribe"):

1. Add `transcribe` to the task lists of the page (`client/js/checkpoints.js`
   `TASKS` and the Models screen's counts and labels: "Transcribe", "Turn
   speech into text."); until then a Whisper entry of the catalogue reaches
   code that has no `transcribe` key.
2. Take `limits` from `GET /api/checkpoints/<id>` of the chosen model: the
   language list (a "Detect" choice first, sending no `language`),
   `seconds_max`, and `can_translate` (offer the translation only when true).
3. Let the user choose a sound file (drop, Choose; any format the browser
   plays). Decode it in the browser (`AudioContext.decodeAudioData`), mix to
   mono and resample to 16 kHz (`OfflineAudioContext` of 1 channel at
   16000 Hz), convert the floats to 16-bit integers (clamped to -1..1, × 32767)
   and wrap them in a 44-byte WAV header (`RIFF`, size, `WAVE`, `fmt ` 16
   bytes: tag 1, 1 channel, 16000, 32000, 2, 16; `data`, size). A file the
   browser cannot decode: say so before sending ("This sound file cannot be
   read by this browser. Choose another file.").
4. Check the length before sending: send a sound longer than `seconds_max` as
   sections, one upload and job each, cut where it is quiet, with
   `part_start_seconds` and `recording`; or let
   the user choose a part, and send only its samples, with
   `part_start_seconds`; above 2 hours → the page's own sentence in clock form,
   the length rounded up ("This recording is 2:00:01 long; this program takes
   at most 2:00:00. Choose a shorter recording, or cut this one first."), no
   upload. Show the length beside the file name, in the
   same form.
5. `POST /api/uploads/audio` with `Content-Type: application/octet-stream`,
   then `POST /api/transcribe` with the upload id, the original file name as
   `name`, `language` when one is chosen, `task`, and `model`.
6. Follow the job as the other features (phases, "Part i of n", ETA, Stop).
7. Show the result as text the user can select, with Copy and Download
   (`url`, a `.txt`), the detected or chosen language ("English, detected"),
   the length and the model; the gallery lists earlier transcripts by
   `info.preview` (the whole text from `url`). "Reuse settings" sets the
   model, the language and the task; the sound is not kept, so the user chooses the
   file again.

### `GET /api/transcribe/<id>/lines`, `POST /api/transcribe/<id>/lines`

The lines of a stored transcript, one per subtitle cue, and their correction.
`GET` answers:

```json
{"now_ms": ..., "revision": 0, "is_corrected": false,
 "lines": [{"start_seconds": 11.64, "text": "He hoped there would be stew for dinner,"}]}
```

`start_seconds` counts from the start of the upload, as the subtitle files do
(add `settings.part_start_seconds`). `text` is the exact piece of the `.txt`
file on one line. `revision` is 0 for a transcript never corrected; each
correction and each restore adds 1.

`POST` takes `{"revision": 0, "lines": ["...", "..."]}`, one text for each line
of `GET`, or `{"revision": 1, "restore": true}` for the original text (`lines` is
then ignored). Both answer `{"now_ms", "output"}` with the item. White space at
the ends of a line is removed. An empty text removes its line: the next `GET`
gives only the lines left, and a restore brings all back. The times do not
change, and a long line may take more than two subtitle lines. Restoring a
transcript that is not corrected changes nothing and succeeds.

A correction also [marks the transcript Keep](#post-apioutputskindidkeep), so newer transcripts do not push it
out; the answer can have `keep_limit_reached`.

A correction writes `<id>.r<revision>.txt`, `.srt` and `.vtt`, and the item's
`file`, `companions`, `bytes`, `info.preview`, `url`, `srt_url` and `vtt_url`
name them. The item then has `"correction": {"revision": 1, "original": {"file",
"companions", "bytes", "preview"}}`; after a restore `original` is absent. The
original files stay under their own URLs; the files of an earlier correction are
deleted. The `result.output` of the job does not follow. Refusals:

| Status, `error.code` | When |
| --- | --- |
| 404 `unknown_output` | No such transcript |
| 409 `transcript_changed` | `revision` is not the current one: read the lines again |
| 409 `transcript_not_editable` | The transcript has no subtitles, or its files do not match each other; `GET` too |
| 400 `revision_invalid` | `revision` is missing or not a whole number of 0 or more |
| 400 `lines_invalid` | Not a list with as many texts as there are lines, or a line with a control character or over 500 characters; the sentence names the line |
| 400 `text_empty` | Every line is empty |
| 500 `transcript_not_saved` | The files could not be written, or the original text to restore is missing; the transcript stays as it was |

## Cut Out

### `POST /api/cutout`

Cut Out: removes the background of a picture (`server/uwebuicutout.pas`), on
the graphics card or the CPU as `use_graphics_card` says (CLIPSeg always on the
CPU). The model's family
decides how:

- `rvm`, Robust Video Matting (RVM): trained on people; other subjects may
  come out wrong. The recommended model.
- `birefnet`, BiRefNet: the main subject, also an animal or a thing. It needs
  more memory and time ([`CATALOGUE.md`](CATALOGUE.md#memory-estimates-ram_bytes)),
  and takes pictures only.
- `clipseg`, CLIPSeg: what the request's `words` name, with softer edges, in
  pictures only. For something that is not in the picture it can select
  something similar.

Body, one source as Image Enlarge, and `words` for CLIPSeg:

```jsonc
{"upload": "<id from POST /api/uploads>", "name": "photo.jpg",  // name: optional
 "model": "rvm-mobilenetv3"}                                    // optional
{"output": {"kind": "image" | "upscale" | "cutout" | "colorize" | "blur" | "detect" | "erase", "id": "<output id>"}, "model": "..."}
{"upload": "...", "model": "clipseg-rd64-refined", "words": "the red car"}  // words: CLIPSeg only
```

`model` absent or null: the recommended `cutout` entry. `words`: English,
at most 200 characters (`csWebUIMaxWordsChars`), stored without the
spaces around them in `settings.words`. No other setting.
Answer: `{"now_ms", "job"}`, a compute job of kind `cutout` titled "Cut Out
· <name>" ("Cut Out · image from Image", "Cut Out · enlarged image", "Cut
Out · cut-out image" for an output source). Refusals (`error.code`), in this
order: the model (`invalid_model`, `unknown_model`, `wrong_model`,
`model_not_downloaded`, with "cut out model"), then `words` (below), then the source as Image
Enlarge (`name_invalid`, `source_missing`, `source_invalid`,
`source_unknown`, `upload_unknown`, `image_too_large`), then:

| Status | `code` | When |
| --- | --- | --- |
| 400 | `words_missing` | A CLIPSeg model without `words`, or with nothing but spaces: "Type what to cut out." |
| 400 | `words_invalid` | `words` is not a text, or has more than 200 characters |
| 400 | `words_not_supported` | `words` with another model |
| 400 | `image_shape_not_supported` | RVM only (the others take every shape): a side would be 0 pixels at the downsample ratio below (`IsRVMFrameTooNarrow`: `RVMDownsampledSize` of `neural/neuralpretrained.pas`, the rule `BuildRVM` applies; it happens only above 512 pixels on the longest side, when that side is more than 480 times the shortest): "This image is 1000 × 2 pixels, too narrow to cut out. Choose a less narrow image, or crop this one first." The upload is deleted. |

`limits` of `GET /api/checkpoints/<id>`: `{"side_max": 4096, "pixels_max":
4194304, "upload_bytes_max": 33554432}` (the upload store's picture limits,
`UploadedImageLimitsJSON`). The shape rule is not a limit the page checks:
the page shows the refusal's sentence.

Phases with RVM: the load adds `Loading <name>`, `Reading the model` (the file is
opened and its tensor shapes are checked: an RVM MobileNetV3 or ResNet-50
checkpoint), `Running on CPU`, `Loaded <name>`; each request adds `Reading
the image`, `Preparing the model for this size` (when no net of the picture's
size is kept: the net is built for one size, from the open file without
parsing it again), and `Saving the image`. With the graphics card asked,
`Running on <OpenCL device>` (or `Running on CPU (<why>)`) comes after the
first `Preparing the model for this size` instead, when the first net shows
whether the OpenCL program took it. BiRefNet's net has one size, so `Reading
the model` builds it, `Running on ...` always comes with the load, and
`Preparing the model for this size` never comes; the same holds for CLIPSeg. Progress: one pass of the net, so `detail`
"Cutting out" with no fraction (`fraction` -1, `step` 0 of `step_count` 1)
until it ends; `generating_started_ms` is set when the pass starts. Stop is
checked before the image is read, before the net is built and before the
pass; the pass itself is not interrupted.

How RVM computes (as `examples/VideoMatting` with one frame): the picture's
RGB in [0, 1] goes through `TRVMMatting.Step` with an empty recurrent state
(`ResetState`); the downsample ratio is `RVMDefaultDownsampleRatio`
(`neural/neuralpretrained.pas`, the example's default): 1 up to 512 pixels on
the longest side, else 480 / longest side, and above 512 the
guided-filter refiner brings the matte back to full size. The output is RVM's
foreground colours and its alpha (the example's `_rgba.png`), × 255; when the
input has transparency its alpha multiplies RVM's.

How BiRefNet computes (as `examples/BackgroundRemoval --size 512`):
`BiRefNetRemoveBackground` resizes the picture to 512 × 512
(`csWebUIBiRefNetInputSize`), whatever its aspect, and resizes the net's mask
back to the picture's size; `BiRefNetComposeRGBA` stores the mask as the alpha
of the picture's own colours. An input alpha multiplies the mask. The colours
of soft edges stay mixed with the old background (RVM estimates foreground
colours instead), so a thin rim of it can show over another colour.

How CLIPSeg computes (as `examples/CLIPSegPrompt`): `TWebUIWordsMatter` resizes
the picture to 352 × 352 (`preprocessor_config.json`), whatever its aspect,
and `RunCLIPSeg` gives the probability per pixel that it shows what the words
name. Resized to the picture's size, a probability up to 0.3 becomes alpha 0,
one from 0.5 alpha 255, with a straight line between
(`csWebUIWordsTransparentUpTo`, `csWebUIWordsOpaqueFrom`). The colours are the
picture's own; an input alpha multiplies the mask. A typed `<|endoftext|>` is
plain text. The three nets and the tokenizer stay in memory between requests.

Memory between requests with BiRefNet (`TWebUIBiRefNetMatter`): the net's
weights, the working buffers of its convolutions and the outputs that cannot
share memory, together most of the peak; `ReleaseHostOutputs` frees only the
shared outputs after each picture. With RVM (`TWebUIRVMMatter`): the open checkpoint (a file
handle and its tensor table; the weights are read into a net only when one is
built) and its config. After a picture of at most 512 pixels on its longest
side, the net of that size is kept too: its weights and the outputs of the
layers that cannot share memory (`CanShareHostOutput` false, among them the
frame and the four state inputs, the GRU cells and the depthwise
convolutions); the net shares the other outputs by liveness
(`ShareHostOutputsByLiveness`) and frees them after the picture
(`ReleaseHostOutputs`). After a larger picture the net is freed: its refiner
keeps full-size outputs that do not share. The sizes were not measured.

Output: `<id>.png` in `outputs/cutout/` (RGBA, the input's size) and the
decoded input beside it, `<id>.input.png`, as Image Enlarge. The item:

```json
{"id": "20261215-023726-811", "kind": "cutout", "file": "20261215-023726-811.png",
 "url": "/files/cutout/20261215-023726-811.png",
 "input_url": "/files/cutout/20261215-023726-811.input.png",
 "companions": {"input": "20261215-023726-811.input.png"},
 "checkpoint": {"id": "rvm-mobilenetv3", "name": "Robust Video Matting MobileNetV3"},
 "settings": {"source": {"kind": "image", "id": "20261215-023718-135"}},
 "info": {"width": 256, "height": 256, "has_alpha": true,
   "input_has_alpha": false, "variant": "mobilenetv3",
   "downsample_ratio": 1.0, "elapsed_seconds": 1.13}}
```

`settings.source` is `{"kind": "upload", "name"?}` or `{"kind": "image" |
"upscale" | "cutout" | "colorize" | "blur" | "detect" | "erase", "id"}`. `has_alpha` is always true; `input_has_alpha`
says whether the input had transparency; `variant` is the checkpoint's
backbone (`swin_v1_t` for BiRefNet lite); `downsample_ratio` is only in RVM's
records. The server keeps up to 200 and deletes the oldest not marked Keep.
A `cutout` result is a source for Image
Enlarge and Image Edit too. Failures (job `error`): an image that cannot be
read; "The server ran out of memory while cutting out the image. Choose a
smaller image." (BiRefNet and CLIPSeg: "Choose a smaller model."); with CLIPSeg 'Nothing in this
image matches "the red car". Try other words.' when no visible pixel gets at least half
the full alpha (nothing is stored), and "There are too many words for this model. Name what
to cut out in fewer words." above the model's 77 tokens; another failure of the pass "The image could not be cut out
(<reason>). Choose another image and try again."; a damaged or other model
file, also when it fails while the net is built for a new size, "<name> could
not be loaded (<reason>). ..." as the other features.

**What the page does** (the words are in
[`../DESIGN.md`](../DESIGN.md#cut-out-screen-cutout), the code in
[`CLIENT.md`](CLIENT.md#cut-out)):

1. `cutout` is in the task lists of the page (`client/js/checkpoints.js`
   `TASKS`, not `CHOICE_TASKS`: the screen has no model choice; the Models
   screen's counts and labels: "Cut Out", "Remove the background of an
   image.") and in the output kinds it lists.
2. It takes `limits` from `GET /api/checkpoints/<id>` and checks `side_max`,
   `pixels_max` and `upload_bytes_max` before sending; a picture that is
   too narrow gets the server's refusal sentence.
3. The user chooses a picture (drop, paste, Choose) as on Image Enlarge (the
   shared picture choice), or presses Cut out on an Image or Image Enlarge
   result (`{"output": {"kind", "id"}}`); a file goes to
   `POST /api/uploads` (converted to PNG when needed), then `POST /api/cutout`
   gets the upload id and the file name as `name`.
4. It follows the job as the other features (phases, Stop); during "Cutting
   out" it shows a busy bar, not a fraction (there is none).
5. It shows the result over a checkerboard (it is transparent) with the input
   (`input_url`) in Image Enlarge's before/after view, Save image (`url`, a
   PNG), Delete, and Enlarge and Edit on the result (no second Cut out: the
   alphas multiply, so a second pass only erodes soft edges). One line
   on the screen says that the model works best on people.
6. "Recent cut-outs": the gallery of `GET /api/outputs/cutout`.

### `POST /api/cutout/video`

Video Cut Out (`server/uwebuivideo.pas` `TWebUIVideoCutoutJob`): every frame
of a video upload goes through RVM, as `POST /api/cutout` does
one picture (`TWebUIRVMMatter.CutOut`, called per frame), with RVM's
recurrent state carried from frame to frame of the video (`ResetState` once
at its start, so each video starts empty). The result is put over a colour
the user chooses. Body:

```jsonc
{"upload": "<id from POST /api/uploads/video>", "name": "clip.mp4",  // name: optional
 "model": "rvm-mobilenetv3",                                          // optional
 "background": "green",                         // optional; green, blue, white, black or grey
 "start_seconds": 2.5, "end_seconds": 7}        // optional: a part, as POST /api/upscale/video
```

`background` is a name from the fixed list `csWebUICutoutBackgrounds`
(`server/uwebuicutout.pas`), also given as `limits.backgrounds` of
`GET /api/checkpoints/<id>`: `[{"name": "green", "color": "#00b140"},
{"name": "blue", "color": "#0047bb"}, {"name": "white", "color": "#ffffff"},
{"name": "black", "color": "#000000"}, {"name": "grey", "color": "#808080"}]`;
absent: `green`. Answer: `{"now_ms", "job"}`, a compute job of kind
`video_cutout` titled "Cut out video · <name>". Refusals, in this order: 409
`ffmpeg_missing`; the model refusals of `POST /api/cutout`, with
`wrong_model` also for a BiRefNet or CLIPSeg model ("BiRefNet lite can cut out images, not
videos. Choose Robust Video Matting MobileNetV3."; without `model` the first
Cut Out model with `takes_video` serves, the recommended one before others); 429
`video_jobs_busy` (as `POST /api/upscale/video`: all video kinds count
together, "... then press Cut out video again."); the refusals of a part, as there; 400
`background_not_supported` for another name or a value that is not a string
("Choose the background colour from the list: green, blue, white, black or
grey."); `name_invalid`; `source_missing`, `source_invalid`;
`upload_unknown`. The upload is taken last and deleted when the job ends,
whatever the outcome.

The job: the load phases of Cut Out, `Reading the video`, `Preparing the
model for this size` (when no net of the video's size is kept), `Cutting out
the frames` with `detail` "Frame 12 of 72", `Finishing the video`. The result's size
is the upload's made even: H.264 and VP9 in 4:2:0 take even sides only, so
an odd width loses its last column and an odd height its last row, cut from
each frame before RVM sees it, the same in both files (`width`, `height`;
`input_width`, `input_height` keep the upload's). A video too narrow for RVM
at that size (the rule of `image_shape_not_supported`, or a side of 0) fails
with "This video is 1000 × 2 pixels, too narrow to cut out. Choose a less
narrow video, or crop this one first." Stop works as in Video Enlarge (checked between frames; the frame
being cut out is not interrupted); nothing is kept.

Outputs in `outputs/video_cutout/`:

- `<id>.mp4`: each frame is RVM's foreground composited over the colour in
  Pascal (`ComposeOverBackground`: fg × alpha + colour × (1 − alpha)), then
  encoded as Video Enlarge's result (H.264, the upload's frame rate and
  sample aspect ratio, the even size above, sound copied or AAC).
- `<id>.webm` (companion `transparent`, `transparent_url`), only when
  `transparent_video_unavailable_text` is null: RVM's foreground with its
  alpha, VP9 (libvpx-vp9, CRF 30, `yuva420p`, `alpha_mode` 1) with the sound
  as Opus 128 kb/s, from the same frames in the same pass (a second encoder
  of the frame loop). The page plays the MP4 and offers the WebM only to
  save: no browser interface says whether VP9's alpha is shown (Safari does
  not show it: from its documentation, not tested).
- `<id>.poster.png`, the first frame of the MP4.

The item:

```json
{"id": "20261215-190633-473", "kind": "video_cutout", "file": "20261215-190633-473.mp4",
 "url": "/files/video_cutout/20261215-190633-473.mp4",
 "poster_url": "/files/video_cutout/20261215-190633-473.poster.png",
 "transparent_url": "/files/video_cutout/20261215-190633-473.webm",
 "checkpoint": {"id": "rvm-mobilenetv3", "name": "Robust Video Matting MobileNetV3"},
 "settings": {"background": "blue", "transparent": true,
   "source": {"kind": "upload", "name": "tos24.mp4"}},
 "info": {"frames": 24, "input_width": 320, "input_height": 134, "width": 320,
   "height": 134, "frame_rate": "24/1", "frame_rate_value": 24,
   "duration_seconds": 1, "sound": "copied", "bytes": 42696,
   "background": "blue", "transparent": true, "transparent_bytes": 85647,
   "variant": "mobilenetv3", "downsample_ratio": 1.0,
   "seconds_per_frame": 0.518, "elapsed_seconds": 12.9}}
```

Failures (job `error`): those of Video Enlarge, with "The video could not be
cut out (<reason>). Choose another video and try again." for a failure of
the pass. The page is in [`CLIENT.md`](CLIENT.md#cut-out).

## Colorize

### `POST /api/colorize`

Gives a black-and-white picture colours with DDColor (`server/uwebuicolorize.pas`),
on the graphics card or the CPU as `use_graphics_card` says. A colour picture's own
colours are replaced. The body, the answer and the refusals are those of
[`POST /api/cutout`](#post-apicutout) without `image_shape_not_supported`:

```jsonc
{"upload": "<id from POST /api/uploads>", "name": "photo.jpg",  // name: optional
 "model": "ddcolor-paper-tiny"}                                 // optional
{"output": {"kind": "image" | "upscale" | "cutout" | "colorize" | "blur" | "detect" | "erase", "id": "<output id>"}, "model": "..."}
```

The job has the kind `colorize` and the title "Colorize · <name>". `limits` of
`GET /api/checkpoints/<id>` are the upload store's picture limits. Each request
adds the phases `Reading the image` and `Saving the image`; the one pass of the
net shows "Colorizing" without a fraction, and Stop does not interrupt it.

How it computes (`DDColorColorize`, as `examples/ColorizePhoto`): the net sees the
picture's lightness at 256 × 256 (`csWebUIColorizeNetSide`) and gives its two
colour channels, which are resized to the picture's size and joined with its
full-size lightness. So the net is built once, at the load, for pictures of any
size; it shares its outputs by liveness and frees them after each picture.

Output: `<id>.png` in `outputs/colorize/`, the input's size, RGBA when a pixel of
the input is not fully opaque, else RGB; the input is `<id>.input.png`. `info` is
`{"width", "height", "has_alpha", "elapsed_seconds"}`, and `settings.source` is
Image Enlarge's. The result is a source for the other picture routes too.

## Blur Background

### `POST /api/blur`

Blurs what is nearer or farther than the part in focus
(`server/uwebuiblur.pas`): Depth Anything V2 estimates how near each part of the
picture is, on the graphics card or the CPU as `use_graphics_card` says. The
body, the answer and the refusals are those of [`POST /api/colorize`](#colorize),
with two more fields:

```jsonc
{"upload": "<id from POST /api/uploads>", "name": "photo.jpg",  // name: optional
 "model": "<entry id>",                  // optional
 "strength": 50,                         // optional, 1 to 100
 "focus": {"x": 0.45, "y": 0.8}}         // optional: a point, 0 to 1 from the top left
{"output": {"kind": "image" | "upscale" | "cutout" | "colorize" | "blur" | "detect" | "erase", "id": "<output id>"}, "strength": 50}
```

| Status | `error.code` | When |
| --- | --- | --- |
| 400 | `strength_invalid` | `strength` is not a whole number from 1 to 100 |
| 400 | `focus_invalid` | `focus` is not `{"x", "y"}` with numbers from 0 to 1 |

Without `focus` the focus is automatic: the depth that 90% of the depth map does
not exceed is in focus, and all that is nearer stays sharp too.

The job has the kind `blur` and the title "Blur Background · <name>". Its phases
are `Reading the image`, `Preparing the model for this size` (a picture whose
depth input has another size than the last one), `Blurring` and `Saving the
image`; Stop does not interrupt the one pass of the net ("Estimating the depth").

Output in `outputs/blur/`: `<id>.png`, the input's size with the input's alpha;
the input `<id>.input.png`; and the depth `<id>.depth.png`, 8-bit grey from 0
(farthest) to 255 (nearest), at most 518 pixels a side. `info` is `{"focus_depth",
"width", "height", "has_alpha", "elapsed_seconds"}`, `focus_depth` being the depth
in focus from 0 to 1. `settings` holds `strength` (the default when none was sent),
`focus` only when one was sent, and `source` as Image Enlarge's. The result is a
source for the other picture routes too.

### `POST /api/blur/adjust`

Blurs the stored input of a result again from its stored depth, without a model:
the model may be deleted, and the one in memory stays.

```jsonc
{"id": "<id of a blur output>", "strength": 80,
 "focus": {"x": 0.45, "y": 0.8}}         // optional: automatic without it
```

The answer is that of `POST /api/blur`. The job makes a new result with its own
copies of the input and the depth, so either result can be deleted. It keeps the
first one's `checkpoint` and `settings.source`.

| Status | `error.code` | When |
| --- | --- | --- |
| 400 | `strength_invalid`, `focus_invalid` | As above; `strength` is required |
| 404 | `unknown_output` | No blur output has this `id` |
| 409 | `depth_missing` | "The depth of this result is missing. Blur the original image again." |

## Find Objects

### `POST /api/detect`

Finds things in a picture and marks each with a labelled box
(`server/uwebuidetect.pas`), on the graphics card or the CPU as
`use_graphics_card` says. A model of the family `rt_detr` finds the classes it was
trained on; one of the family `owlvit` (`takes_words`) finds what `words` name, in
English; one of the family `retinaface` finds faces, each with the label "face". The body, the answer and the refusals are those of
[`POST /api/colorize`](#colorize), with two more fields:

```jsonc
{"upload": "<id from POST /api/uploads>", "name": "photo.jpg",  // name: optional
 "model": "<entry id>",                  // optional
 "words": "cat, remote control",         // owlvit only, and required there
 "min_confidence": 10}                   // optional: percent, 1 to 99
{"output": {"kind": "image" | "upscale" | "cutout" | "colorize" | "blur" | "detect" | "erase", "id": "<output id>"}, "min_confidence": 50}
```

| Status | `error.code` | When |
| --- | --- | --- |
| 400 | `words_missing` | An `owlvit` model without `words`, or `words` without a name: "Type what to find." |
| 400 | `words_invalid` | `words` is not a text, or has more than 200 characters or 10 names |
| 400 | `words_not_supported` | `words` with an `rt_detr` or `retinaface` model |
| 400 | `min_confidence_invalid` | `min_confidence` is not a whole number from 1 to 99 |

Commas separate the names in `words`; spaces around a name, empty names and repeats
(letter case aside) are dropped. The model reads each name as "a photo of a <name>",
at most 16 tokens; a longer one fails the job: '"<name>" has too many words for this
model. Use fewer words.'

Without `min_confidence` an `rt_detr` or `retinaface` model takes 50 and an `owlvit` model 10,
because its scores are lower. `limits` of `GET /api/checkpoints/<id>` holds the
picture limits and `min_confidence`, the range of the page's slider: `{"min": 10,
"max": 90, "step": 5, "default": 50}` for `rt_detr` and `retinaface`, `{"min": 5, "max": 90, "step":
5, "default": 10}` for `owlvit`.

The job has the kind `detect` and the title "Find Objects · <name>". Its phases
are `Reading the image`, `Finding objects` and `Saving the image`; Stop does not
interrupt the net.

Output: `<id>.png` in `outputs/detect/`, the input's size, always RGB: a picture
with see-through parts is laid over white first. The input is `<id>.input.png`.
`info` is `{"detections", "has_more_detections", "width", "height", "has_alpha",
"elapsed_seconds"}`:

```jsonc
"detections": [{"label": "cat",                    // the model's name of the class, or the typed name
                "score": 0.9481,                   // 0 to 1
                "x": 10, "y": 56, "width": 307, "height": 417}]
```

The surest object comes first, at most 1000 faces of a `retinaface` model
(`csWebUIDetectMaxFaces`) or 100 objects of another (`csWebUIDetectMaxObjects`), each
surer than `min_confidence`. `has_more_detections` is true when the model found more. The numbers are whole pixels of the result, inside
it. A class without a name in the model's `config.json` is "class N". The picture
shows at most 24 characters of a label, a letter outside ASCII as "?"; `label` holds
the whole text. An empty list is a successful result: nothing was sure enough. `settings` holds
`min_confidence` (the default when none was sent), `words` (`owlvit` only: the names
used, joined with ", ") and `source` as Image Enlarge's. The result is a source for the other picture routes too.

### `POST /api/detect/hide`

Covers chosen objects of a result in its stored input, without drawn boxes and
without a model: the model may be deleted, and the one in memory stays.

```jsonc
{"id": "<id of a detect output>",
 "objects": [0, 3],                      // positions in info.detections, at least one, no repeats
 "style": "solid"}                       // optional: "solid" (black, the default) or "pixels"
```

The answer is that of `POST /api/detect`; the job's phases are `Reading the image`,
`Hiding the objects` and `Saving the image`. The server reads the boxes from the
stored record. It grows each by 5% of its width and height (rounded up, at least
2 pixels) on every side, inside the picture, and fills it with black, or with at
most 6 × 6 cells of one colour, each at least 4 pixels wide and high where the box
allows it.

The job makes a new result in `outputs/detect/`, always RGB (see-through parts are
laid over white first), with its own copy of the input, and keeps the first one's
`checkpoint` and `settings.source`. `settings` is `{"style", "source"}`. `info` is
`{"width", "height", "has_alpha", "hidden", "has_more_detections", "elapsed_seconds"}`:
`hidden` holds the chosen items of `detections`, unchanged, and `has_more_detections` is
that of the marked result (without the field: true for exactly 100 `detections`). Such a result has no `detections`, which
tells it from a marked one. A stored box outside the picture fails the job.

| Status | `error.code` | When |
| --- | --- | --- |
| 400 | `style_invalid` | `style` is not `"solid"` or `"pixels"` |
| 404 | `unknown_output` | No detect output has this `id` |
| 409 | `input_missing` | The result has no input or no objects: "This result has no original image with objects to hide. Find the objects in the original image again." |
| 400 | `objects_invalid` | `objects` is not a list of different positions in `info.detections`, at least one |

### `POST /api/detect/video`

Covers every face it finds in a video (`server/uwebuivideo.pas`
`TWebUIVideoHideFacesJob`), with a `retinaface` model. The sound stays, so voices
can still be recognised. Body:

```jsonc
{"upload": "<id from POST /api/uploads/video>", "name": "clip.mp4",  // name: optional
 "model": "retinaface-mobilenet0.25",                                 // optional
 "style": "solid",                              // optional, as POST /api/detect/hide
 "start_seconds": 2.5, "end_seconds": 7}        // optional: a part, as POST /api/upscale/video
```

Answer: `{"now_ms", "job"}`, a compute job of kind `video_detect` titled "Hide
faces · <name>". The refusals and their order are those of
[`POST /api/cutout/video`](#post-apicutoutvideo), with 400 `style_invalid` in the
place of `background_not_supported`; `wrong_model` for a model that takes pictures
only names the one to choose.

The job reads the video twice. `Finding faces` (0 to 90% of the progress) looks for
faces in every frame of the part, at a certainty of 30%, without the limit of 1000 faces
of a picture, and also takes a face partly behind another one or outside the picture. `Covering faces` reads the same frames again and covers in each one every
face found in it or up to 0.5 seconds before or after it, so a face the model misses
for a moment stays covered. Both have `detail` "Frame 12 of 72". A box is grown by
15% of its sides on every side; where a frame has no face near one of a nearby frame,
by up to 75% more, the farther that frame is. So a face that moves fast has a covered
trail. A face missed for longer, or never found, stays visible: the user must check
the result. A second reading with other frames than the first fails the job. Stop
works in both readings; nothing is kept.

Outputs in `outputs/video_detect/`: `<id>.mp4`, encoded as Video Enlarge's result, of
the upload's size made even as in Video Cut Out, and `<id>.poster.png`, its first
frame. `settings` holds `style`, `source` and the part. `info` has the common facts of
Video Enlarge without `scale`, and:

```jsonc
"style": "solid",
"frames_with_faces": 39,   // frames in which a face was found; 0: nothing was covered
"faces_max": 1             // the most faces found in one frame; two that mostly overlap count as one
```

## Erase

### `POST /api/erase`

Removes what the user marked from a picture (`server/uwebuierase.pas`): LaMa
fills the marked pixels from what is around them, and every other pixel and the
alpha of the picture stay as they are. The net always runs on the CPU. The body
is that of [`POST /api/colorize`](#colorize) with a marking, which is required:

```jsonc
{"upload": "<id from POST /api/uploads>", "name": "photo.jpg",  // name: optional
 "mask_upload": "<id from POST /api/uploads>",
 "model": "<entry id>"}                  // optional
{"output": {"kind": "image" | "upscale" | "cutout" | "colorize" | "blur" | "detect" | "erase", "id": "<output id>"}, "mask_upload": "..."}
```

`mask_upload` is a picture of exactly the source's size: a pixel is marked from
gray 128 up, and alpha is ignored. The model and source refusals of Colorize come
first, then:

| Status | `error.code` | When |
| --- | --- | --- |
| 400 | `mask_empty` | No `mask_upload`, or no pixel is marked: "Nothing is marked. Mark what to erase, then press Erase." |
| 400 | `mask_invalid` | `mask_upload` is not text, or is the id in `upload` |
| 404 | `mask_unknown` | The mask upload is gone: "The marking is no longer on the server. Mark the part again." |
| 400 | `mask_size_mismatch` | The mask and the source differ in size |

A refusal leaves both uploads waiting; the job deletes both when it ends.

The job has the kind `erase` and the title "Erase · <name>". Its phases are
`Reading the image`, `Erasing` and `Saving the image`; Stop does not interrupt
the one pass of the net.

How it computes (`TWebUILaMaEraser.Erase`): the net has one fixed input of
224 × 224 (`csWebUIEraseNetSide`). It sees a square part of the picture around the
marking: twice the longer side of the marking, at least 224 pixels, moved inside the
picture and mirrored where the picture is smaller. A larger part is made smaller, and
what the net drew is enlarged again, so a marking longer than 112 pixels is filled
with less detail than the picture has. Marks far apart share one part: one thing at a
time gives the best result.

Output: `<id>.png` in `outputs/erase/`, the input's size, with the input
`<id>.input.png` (`input_url`) and the marking `<id>.mask.png` (`mask_url`, gray, 0 or
255). `info` is `{"width", "height", "has_alpha", "elapsed_seconds"}`, and
`settings.source` is Image Enlarge's. The result is a source for the other picture
routes and for Erase itself.

## Translate

### `POST /api/translate`

Translates a text, or a transcript or subtitle file with its times, with an OPUS-MT model on the CPU (`server/uwebuitranslate.pas`). Each
model translates from one language into another: `defaults.source_language` and
`defaults.target_language` of its catalogue entry (`en`, `de`, `fr`, `es`, `it`, `nl`). The
translation can be wrong.

```jsonc
{"text": "The cat sleeps.\nIt is late.",  // 1 to 5000 characters (limits.max_text_chars)
 "model": "opus-mt-en-de"}                // optional: the recommended model
{"transcript": "<id>", "model": "opus-mt-en-de"}  // instead of "text"; at most 20000 characters
                                          // (limits.max_transcript_chars)
{"subtitles": {"name": "film.srt",        // instead of "text"; name: optional
  "cues": [{"start_ms": 500, "end_ms": 1200, "text": "The cat"}]},  // the same limit
 "model": "opus-mt-en-de"}
```

The job has the kind `translation` and the title "Translate · <text, or name of the
transcript or subtitle file>". Its `detail` is
"Sentence 3 of 12"; `fraction` also grows within a sentence, and Stop interrupts one.

How it computes: the server keeps the line breaks, the spaces and list or heading marks at
the start of a line, and lines without a letter or digit. It translates each line sentence by
sentence (`SplitIntoSentences`); a sentence of more than 256 tokens is split at the space
nearest to its middle, or at its middle when it has no space. The decoder takes the likeliest token each time, at most three
times the tokens of the source plus 20, and never more than 511.

Output: the translation as `<id>.txt` in `outputs/translation/`. `settings` is
`{"text", "source_language", "target_language"}`, and more for a transcript or a subtitle file. `info`:

```json
{"translation": "Die Katze schläft.\nEs ist spät.", "sentence_count": 2,
 "cut_sentence_count": 0, "token_count": 9, "elapsed_seconds": 1.2}
```

`cut_sentence_count` counts the sentences whose translation reached that token limit and
ends too early.

**Transcripts.** The server takes the text and subtitles of the transcript at the request, so
a later correction or deletion does not change the translation. Its text language is English
when `settings.task` is `translate`, else `info.language`; when that is unknown, every model is
accepted. The server translates the subtitle cues of a sentence as one line
(`GroupCuesBySentence`; a silence of 2 seconds, 8 cues or a cue without words such as "♪" also
end a group). It then gives the translated words to those cues in their order, each cue as large
a share as its old text had (`ShareTextOverCues`), so a word can be shown one cue too early or
too late. The times stay; a cue that gets no word is left out and a neighbour takes over its time.
A cue can have three lines.

The output also has `<id>.srt` and `<id>.vtt` (`srt_url`, `vtt_url`, as for a transcript).
`settings` adds `"source": {"kind": "transcript", "id", "name"}` (the user's name of the
transcript, else its sound file's; absent when it has neither) and the transcript's
`part_start_seconds` when it has one: the subtitle times count from there. `info` adds
`cue_count`. `<id>.source.vtt` (`source_vtt_url`) holds the untranslated cues; an output of an
earlier version has none.

**Subtitle files.** The client reads the file and sends its cues, sorted by start. Times are
whole milliseconds below 100 hours. The server makes each cue text one line of at most 500
characters, and joins the lines with line breaks, which count towards the limit of 20000. It then
translates and saves them like a transcript, with `"source": {"kind": "upload", "name"}` in
`settings` (`name` absent when it was not sent). The language of the file is not checked. Cues may
overlap: a cue that starts with the one before it, or ends no later, is another text, such as a sign
over speech, and is not translated as part of the same sentence.

| Status, `error.code` | When |
| --- | --- |
| 400 `source_invalid` | More than one of `text`, `transcript` and `subtitles` is there, or `transcript` is not a text |
| 400 `text_empty` | "There is no text to translate. Type the text, then press Translate." Also when `text` is not a text |
| 400 `text_too_long` | More than 5000 characters, or 20000 of a transcript or a subtitle file: "The subtitles have 48,210 characters; the limit is 20,000. Split the file into smaller parts." |
| 400 `subtitles_invalid` | No cues, or a cue the message names ("Subtitle 3 must end after its start."): a wrong time, a start before that of the cue above it, no text, or more than 500 characters |
| 400 `name_invalid` | `subtitles.name` is not a file name of 1 to 255 characters without control characters |
| 404 `unknown_output` | The transcript does not exist |
| 409 `transcript_without_subtitles` | The transcript has no subtitles, or they do not match its text |
| 400 `language_mismatch` | "This text is in German, and OPUS-MT English to German translates from English. Choose another model." |
| 400 `invalid_model`, `wrong_model` | `model` is not a text, or is a model of another task |
| 404 `unknown_model` | No such model, or the catalogue has no translation model |
| 409 `model_not_downloaded` | The model is not on disk |

A job without a translation fails: "The model gave no translation of this text. Change the
text and try again." Any other failure: "The text could not be translated (<reason>).
Change the text, then press Translate again."

### `GET /api/translate/<id>/text`, `POST /api/translate/<id>/text`

A stored translation beside its original, and its correction. `GET` answers for a typed text,
then for a transcript or a subtitle file:

```json
{"now_ms": ..., "revision": 0, "is_corrected": false,
 "original_text": "The cat sleeps.", "text": "Die Katze schläft."}
{"now_ms": ..., "revision": 0, "is_corrected": false, "original_text": "The cat\nsleeps.\n",
 "lines": [{"start_seconds": 0.5, "text": "Die Katze schläft.", "original": "The cat sleeps."}]}
```

`revision`, `start_seconds` and `text` of a line are as in
[`GET /api/transcribe/<id>/lines`](#get-apitranscribeidlines-post-apitranscribeidlines).
`original` joins the untranslated cues that start within the line's time, each cue in one line
only; it can be empty, and is null when the output has no `<id>.source.vtt`. `original_text` is
always there.

`POST` takes `{"revision", "text"}` for a typed text, at most 20000 characters with their line
breaks (as LF), or `{"revision", "lines": ["...", "..."]}`, one text for each line of `GET`; an
empty text removes its line. `{"revision", "restore": true}` brings the original translation back.
The answer, Keep and the files are as for a transcript. `info.translation` and `info.cue_count`
follow, and `correction.original` holds their old values; `sentence_count`, `cut_sentence_count`
and `token_count` stay those of the job. Refusals:

| Status, `error.code` | When |
| --- | --- |
| 404 `unknown_output` | No such translation |
| 409 `translation_changed` | `revision` is not the current one: read the translation again |
| 409 `translation_not_editable` | The subtitles are missing or do not match the text; `GET` too |
| 400 `revision_invalid` | `revision` is missing or not a whole number of 0 or more |
| 400 `lines_invalid` | Not a list with as many texts as there are lines, or a line with a control character or over 500 characters; a longer line of the model may stay unchanged. The sentence names the line |
| 400 `text_invalid` | `text` is not a text, or is over 20000 characters |
| 400 `text_empty` | Nothing is left: "The translation is empty. Keep some text, or delete the translation." |
| 500 `translation_not_saved` | The files could not be written, or the original text to restore is missing; the translation stays as it was |

## Describe Pictures

### `POST /api/describe`

Writes one short English sentence about a picture (`server/uwebuidescribe.pas`): BLIP,
on the graphics card or the CPU as `use_graphics_card` says. The sentence can be wrong.
The body, the answer and the refusals are those of [`POST /api/colorize`](#colorize):

```jsonc
{"upload": "<id from POST /api/uploads>", "name": "photo.jpg",  // name: optional
 "model": "blip-image-captioning-base"}                         // optional
{"output": {"kind": "image" | "upscale" | "cutout" | "colorize" | "blur" | "detect" | "erase", "id": "<output id>"}, "model": "..."}
```

One request describes one picture. The job has the kind `describe` and the title
"Describe · <name>"; its phases are `Reading the image` and `Describing the image`.
Stop does not interrupt the second one.

How it computes (`TWebUIBlipCaptioner.Describe`): the net sees the picture stretched to
384 × 384, a see-through part laid over white. The decoder then takes the likeliest
token each time, at most 30 (`csWebUIDescribeMaxTokens`). The text is the model's own,
usually without a capital letter or a full stop.

Output: the picture itself as `<id>.png` in `outputs/describe/` (the upload moved, or an
output copied; no `input_url`). `settings.source` is Image Enlarge's. The result is no
source for the other picture routes. `info`:

```json
{"width": 941, "height": 518,
 "description": "people are sitting in the grass in a park",
 "token_count": 9, "elapsed_seconds": 14.063}
```

A job without a text fails: "The model gave no description for this image. Choose
another image and try again." Any other failure: "The image could not be described
(<reason>). Choose another image and try again."

### `POST /api/describe/<id>/description`

Body `{"description": "Our picnic in the park"}` puts the user's text beside the
model's: the server trims it and stores it as `description_by_user` of the item.
`info.description` never changes. `{"description": null}`, or the model's own text,
removes the field. A new text [marks the output Keep](#post-apioutputskindidkeep). The answer is
`{"now_ms", "output"}`, with `keep_limit_reached` as there, and the item as
`GET /api/outputs/describe/<id>` gives it.

| Status, `error.code` | When |
| --- | --- |
| 400 `description_invalid` | "The description must be one line of 1 to 500 characters, with no control characters or text-direction marks." Also when `description` is missing or not a text |
| 404 `unknown_output` | An unknown or unsafe id, or an output a job still writes |
| 500 `description_not_saved` | "The description could not be saved in <folder>. Free some disk space or check the folder's rights, then try again." The old text stays |

## Sort Texts

A chat model puts each text of a list into one of the user's categories. It
writes no text: the server reads how strongly the model prefers the letter of
each category.

### `POST /api/sort-texts`

```json
{"model": "qwen2.5-0.5b-instruct", "careful": false,
 "categories": [{"name": "Praise", "description": "the writer is happy"}, {"name": "Complaint"}],
 "texts": ["The parcel came early, thank you!", "It broke on the first day."]}
```

`categories` and `texts` are required. Without `model`: the chat model in
memory, else the recommended one. By default the model reads each text once.
With `careful` it reads each text once per category, with the categories in
another order each time, so the order counts less and the job takes about as
many times as long as there are categories.

The optional `source` is under [Source of a list](#source-of-a-list).

Answer: `{"now_ms", "job"}`, a compute job of kind `sort_texts` titled
"Sort · 340 texts". Refusals; every message names the category or text it is
about, counted from 1. Lengths are in characters, not bytes:

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field`, `invalid_model`, `careful_invalid` | another field; `model` is not a text; `careful` is not `true` or `false` |
| 400 | `categories_invalid` | not 2 to 26 categories; a name that is not 1 to 60 characters, or that another category has (upper and lower case are the same); a description above 300 characters; a line break, control character or text-direction mark in either; two categories that read the same to the model ("a: b" and "a" with the description "b") |
| 400 | `texts_invalid` | not 1 to 500 texts; a text that is empty or above 2,000 characters; more than 200,000 characters in all |
| 400 | `source_invalid` | `source` without 2 to 50 columns or 1 to 5,000 rows; a row without exactly one text per column; more than 500,000 characters in names and cells; `text_rows` that has not one row per text, in rising order; another field |
| 400, 404, 409 | none | not a chat model, an unknown model, a model that is not downloaded |
| 413 | `request_too_large` | a body above 4 MiB |
| 429 | `sort_jobs_busy` | 4 of these jobs are waiting or running |
| 429 | `busy` | two other lists are being sent |

The job reports "Text 12 of 340" in `detail`, `step` and `step_count`. Its
`result` holds `checkpoint` (`{id, name}`), `careful`, `category_count`,
`text_count`, `row_count` (finished rows), `too_long_count` and `stage`, but no
rows, and at the end `output` or `save_error` ([Saved table](#saved-table)). [Stop](#jobs) also works inside a long text. Failures (job `error`):
"<Model> cannot be used to sort texts. Choose another chat model." (its
tokenizer cannot write the letters); "The categories are too long for <Model>.
Shorten the descriptions."; numbers that are not valid; too little memory; and
the load failures of Chat.

#### Source of a list

`source` (optional, also for `POST /api/text-tables`) is the file the texts come from. The server keeps it with
the table and does not show it to the model:

```json
{"source": {"columns": ["Id", "Message"], "rows": [["7", "It broke."], ["8", ""], ["9", "Thank you!"]], "text_rows": [0, 2]}}
```

`text_rows[i]` is the row of `texts[i]`, counted from 0. Names and cells are kept as sent; a name may repeat or be empty.

### `GET /api/sort-texts`

`{"now_ms", "limits": {"min_categories": 2, "max_categories": 26, "max_name_chars": 60, "max_description_chars": 300, "max_texts": 500, "max_text_chars": 2000, "max_total_chars": 200000, "max_source_columns": 50, "max_source_rows": 5000, "max_source_chars": 500000, "max_body_bytes": 4194304}}`

### `GET /api/sort-texts/<job id>`

```json
{"now_ms": 1797200497123, "state": "done",
 "model": {"id": "qwen2.5-0.5b-instruct", "name": "Qwen2.5 0.5B Instruct"},
 "careful": false, "categories": ["Praise", "Complaint"], "text_count": 2,
 "rows": [
  {"text": "The parcel came early, thank you!", "category": 0, "confidence": 0.8412, "problem": ""},
  {"text": "It broke on the first day.", "category": 1, "confidence": 0.6021, "problem": ""}]}
```

`state` is the job's. `rows` are the finished rows in the order of the texts,
also while the job runs, after Stop and after a failure. `category` counts from
0. `confidence` is 0 when the model prefers no category and 1 when it sees only
one choice, for any number of categories; it is not the chance that the
category is right. A text that does not fit into the model's context with the
categories has `category` and `confidence` `null` and `problem` `"too_long"`.
The answer also has the [`source`](#source-of-a-list) of the request, if any.

The job keeps its rows in memory until 50 newer jobs have finished or the
program ends. Then, and for a job of another kind, the answer is 404
`sort_unknown`: "This table is no longer on the server. Sort the texts again."
The saved table stays.

### Saved table

When a job of Sort Texts or Make a Table from Texts ends with at least one
finished row, also after Stop, after a failure and at a clean stop of the
program, it saves the finished rows as an [output](#outputs) of the kind
`sort_texts` or `text_table` and puts the item in `result.output`. A job without
rows saves nothing. A program that is killed loses the table it was making.

The main file is `<id>.table.json`, at the item's `url`:

```json
{"version": 1, "model": {"id": "qwen2.5-0.5b-instruct", "name": "Qwen2.5 0.5B Instruct"},
 "text_count": 2, "careful": false, "categories": ["Praise", "Complaint"],
 "descriptions": ["the writer is happy", ""],
 "rows": [{"text": "It broke on the first day.", "category": 1, "confidence": 0.6021, "problem": ""}]}
```

`rows` are those of `GET /api/sort-texts/<job id>`. A `text_table` has `columns`
instead of `careful`, `categories` and `descriptions`; its `columns` and `rows`
are those of `GET /api/text-tables/<job id>`. A row the user corrected also has
[`corrected`](#post-apisaved-tableskindidcell). A table whose request had a
[`source`](#source-of-a-list) has it too, whole, also after a Stop and after a correction.

| Item field | Holds |
| --- | --- |
| `settings` | `sort_texts`: `careful` and `categories` (`[{name, description}]`); `text_table`: `columns` |
| `info` | `text_count`, `row_count`, `too_long_count` (`sort_texts`) or `problem_count` (`text_table`), `preview`, the first text on one line, cut after 200 bytes, and with a `source` `source_columns`, the number of its columns |

When the table cannot be saved, the job has `result.save_error` instead of
`output`: "The output could not be written to <folder>. Free some disk space or
check the folder's rights, then try again." Its state and `error` do not change,
and its rows stay readable at the job's route.

### `POST /api/saved-tables/<kind>/<id>/cell`

Corrects one cell of a saved table; `<kind>` is `sort_texts` or `text_table`.

```json
{"revision": 0, "row": 1, "column": 2, "value": true}
```

`revision` is the item's `correction.revision`, 0 without one. `row` and `column` count from 0; `sort_texts` takes no
`column`. `"restore": true` instead of `value` brings the model's answer back.

| Cell of | `value` |
| --- | --- |
| `sort_texts` | the position of the category in `categories` |
| `text_table` | for `text` up to 2,000 characters without control characters (the server removes the spaces around it, and an empty text counts as `null`), for `number` a number, for `yes_no` `true` or `false`, for `choice` one of the choices; `null` makes the cell empty |

Answer: `{"now_ms", "output", "row"}`, the item and the row as they now are. The row keeps the model's answer and
`problem` and gets `corrected`: for `sort_texts` the category, for `text_table` an object such as `{"2": true}` with a value
for each corrected column. Without a correction it has no `corrected`. A row with a `problem` can be corrected too.

As for a [transcript](#get-apitranscribeidlines-post-apitranscribeidlines), each change adds 1 to the revision and writes `<id>.r<revision>.table.json`, which
the item's `url` then names; a correction also
[marks the table Keep](#post-apioutputskindidkeep), and the answer can have `keep_limit_reached`. When the last correction is removed the item has its original file again.

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field`, `revision_invalid`, `row_invalid`, `column_invalid` | another field (also `column` for `sort_texts`); not a whole number in the range |
| 400 | `value_invalid` | a value that does not fit the cell; both or neither of `value` and `restore` |
| 404 | `unknown_output` | no such table |
| 409 | `table_changed` | another revision: "This table was changed somewhere else. It was read again; make your correction once more." |
| 500 | `table_not_saved` | the file could not be written; the table stays as it was |

## Make a Table from Texts

A chat model fills one row of the user's columns per text. A grammar holds each
reply to one JSON object with a value of the right type, or `null`, for every
column. The model may still read a text wrongly.

### `POST /api/text-tables`

```json
{"model": "qwen2.5-0.5b-instruct",
 "columns": [{"name": "Product", "type": "text"}, {"name": "Price", "type": "number"},
  {"name": "Urgent", "type": "yes_no"}, {"name": "Mood", "type": "choice", "choices": ["good", "bad"]}],
 "texts": ["The kettle for 20 euros broke, please hurry!", "Thank you!"]}
```

`columns` and `texts` are required. Without `model`: the chat model in memory,
else the recommended one. `choices` belongs to the type `choice` only. The
server removes the spaces around names and choices. The optional `source` is that of [Sort Texts](#source-of-a-list).

Answer: `{"now_ms", "job"}`, a compute job of kind `text_table` titled
"Table · 340 texts". Every refusal names the column, choice or text it is about:

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field`, `invalid_model` | another field; `model` is not a text |
| 400 | `columns_invalid` | not 1 to 20 columns; a name that is not 1 to 100 bytes, that has a line break, control character or text-direction mark, or that another column has (upper and lower case are the same); an unknown type; not 2 to 20 choices, or a choice that breaks the rules of a name; choices for another type; names and choices that make a JSON Schema above 16,384 bytes |
| 400 | `texts_invalid`, `source_invalid` | as in [Sort Texts](#sort-texts) |
| 400, 404, 409 | none | not a chat model, an unknown model, a model that is not downloaded |
| 413 | `request_too_large` | a body above 4 MiB |
| 429 | `table_jobs_busy` | 4 of these jobs are waiting or running |
| 429 | `busy` | two other lists are being sent |

The job reports "Text 12 of 340" in `detail`, `step` and `step_count`. Its
`result` holds `checkpoint` (`{id, name}`), `column_count`, `text_count`,
`row_count` (finished rows), `problem_count` (those without values) and `stage`,
but no rows, and at the end `output` or `save_error` ([Saved table](#saved-table)). [Stop](#jobs) also works inside a row. Failures (job `error`):
"<Model> cannot be used to make a table. Choose another chat model." (its
tokenizer has no single token that ends a reply); "The columns are too long for
<Model>. Use fewer columns, fewer choices or shorter names."; too little memory;
and the load failures of Chat.

### `GET /api/text-tables`

`{"now_ms", "limits": {"max_columns": 20, "min_choices": 2, "max_choices": 20, "max_name_bytes": 100, "max_texts": 500, "max_text_chars": 2000, "max_total_chars": 200000, "max_source_columns": 50, "max_source_rows": 5000, "max_source_chars": 500000, "max_body_bytes": 4194304}}`

`max_name_bytes` also holds for a choice.

### `GET /api/text-tables/<job id>?from=N`

```json
{"now_ms": 1797200497123, "state": "running",
 "model": {"id": "qwen2.5-0.5b-instruct", "name": "Qwen2.5 0.5B Instruct"},
 "columns": [{"name": "Price", "type": "number"}, {"name": "Mood", "type": "choice", "choices": ["good", "bad"]}],
 "text_count": 3, "row_count": 2,
 "rows": [
  {"text": "The kettle for 20 euros broke!", "values": [20, "bad"], "problem": ""},
  {"text": "Thank you!", "values": [null, "good"], "problem": ""}]}
```

`rows` are the finished rows from row `from` on (counted from 0; without `from`:
all), in the order of the texts, also while the job runs, after Stop and after a
failure. `row_count` counts all finished rows. With `from` 0 the answer also has
the [`source`](#source-of-a-list) of the request, if any. `values` follow the order of
`columns`; `null` is an empty cell. A row with a `problem` has `values` `null`:

| `problem` | Meaning |
| --- | --- |
| `too_long` | The text and its row do not fit into the model's context |
| `cut_off` | The model wrote more than a row may have |
| `failed` | The model gave no usable answer |

A `from` that is not a whole number is refused with 400. The job keeps its rows
as long as a job of Sort Texts; then, and for a job of another kind, the answer is
404 `table_unknown`: "This table is no longer on the server. Make the table
again."

## Predict a Column

A small network trains on the rows of a table whose cell of one column is filled, and fills the empty cells of that
column. It needs no model from the Models screen. The page reads the CSV file; the server gets the cells. Every
result says how the predictions compare with one constant answer on rows the network never saw.

### `POST /api/predict-column`

```json
{"name": "customers.csv", "decimal": ",",
 "columns": [{"name": "Id", "type": "ignore"}, {"name": "Age", "type": "number"},
  {"name": "City", "type": "category"}, {"name": "Stayed", "type": "category"}],
 "target": 3,
 "rows": [["1", "34,5", "Rome", "Yes"], ["2", "", "Oslo", "No"], ["3", "51", "Rome", ""]]}
```

`target` is the position of the column to predict, from 0. `name` (the file name, for the result) and `decimal` (`"."`,
the default, or `","`) are optional. Every cell is a text; one that is empty without the spaces around it is missing.
A number is an optional sign, digits with at most one decimal mark, and an optional exponent, up to 1e30. Without an
exponent it can have thousands separators, as in `1,234.50` or, with `","` as the decimal mark, `1.234,50`: the same one before
every group of three digits, either the other mark, a space (also U+00A0, U+202F or U+2009), `'` or `’`. Results have no
thousands separators. Upper and lower case are different, in names as in categories.

Answer: `{"now_ms", "job"}`, a compute job of kind `column_prediction` titled "Predict · Stayed". A message about a
cell counts the rows from 1.

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field`, `name_invalid`, `decimal_invalid` | another field; not a text; not `"."` or `","` |
| 400 | `columns_invalid` | not 2 to 50 columns; a name that is not 1 to 200 characters, that has a line break, control character or text-direction mark, or that another column has; an unknown type; every other column is `ignore` |
| 400 | `target_invalid` | not the position of a `number` or `category` column; the same value in every row; for a category more than 50 values, or fewer than 2 that 5 rows have |
| 400 | `rows_invalid` | not 1 to 20,000 rows; more than 500,000 cells; a row without exactly one text per column; a cell above 1,000 characters |
| 400 | `number_invalid` | a cell of a `number` column that is not a number; names the row and the column |
| 400 | `too_few_rows` | fewer than 50 rows to learn from. A category that fewer than 5 rows have does not count |
| 400 | `too_many_inputs` | the network would need more than 2,000 inputs: 2 for a number, and for a category 2 and one for each value, at most 50 |
| 413 | `request_too_large` | a body above 16 MiB |
| 429 | `predict_jobs_busy` | a job of this kind is waiting or running |
| 429 | `busy` | two other tables are being sent |

The job reports "Training round 12, at most 200" in `detail`, `step` and `step_count`; it usually ends earlier. Stop
keeps nothing. A finished job has its [output](#outputs) in `result.output`. Its main file is `<id>.table.json`:

```json
{"version": 1, "decimal": ",", "columns": [{"name": "Id", "type": "ignore"}], "target": 3,
 "rows": [["1", "34,5", "Rome", "Yes"], ["2", "", "Oslo", "No"], ["3", "51", "Rome", "Yes"]],
 "filled": [2], "confidence": [0.8731]}
```

`filled` has the positions, from 0, of the rows whose cell the network filled, and `confidence` its probability, 0 to 1,
for each of them; it is `null` for a number. A predicted number has as many decimals as the column, but at most 6 digits
of its spread. The item also gives `network_url` (`<id>.nn`, a file of `TNNet.SaveToFile`) and `encoder_url`
(`<id>.encoder.json`), together the predictor.

The encoder says what the predictor reads:

```json
{"version": 1, "network_md5": "...",
 "target": {"name": "Stayed", "type": "category", "values": ["Yes", "No"], "has_other": false, "has_missing": false},
 "inputs": [{"name": "Age", "type": "number", "mean": 41.3, "scale": 12.8, "has_missing": true},
  {"name": "City", "type": "category", "values": ["Rome", "Oslo"], "has_other": false, "has_missing": false}]}
```

| Field of an input | Holds |
| --- | --- |
| `name`, `type` | The column, in the order of the table; `number` or `category`, never `ignore` |
| `mean`, `scale` | Of a number in the training rows. A number more than 10 times `scale` from `mean` counts as one at that distance; with `scale` 0 the column has no effect |
| `values` | The categories the network knows, at most 50, the most frequent first. Upper and lower case are different |
| `has_other` | Whether it also learned from rows with another category. If not, an unknown category tells it nothing |
| `has_missing` | Whether it learned from rows with an empty cell. If not, an empty cell tells it nothing |

A `target` of the type `number` also has `decimals`, those of the answer.

| Item field | Holds |
| --- | --- |
| `settings` | `columns`, `target`, `source` (`{"kind": "upload", "name"}`); of a [fill](#post-apipredict-columnidfill) also `predictor` (`{id, name}`) |
| `info.kind` | `category` or `number`, the type of the target |
| `info.score`, `info.baseline_score` | On the held-out rows: the share of right answers of a category, or the mean distance of a number, of the network and of the constant answer |
| `info.baseline_value` | The constant answer as a cell: the most frequent value, or the median, of the training rows |
| `info.is_better` | Whether the mean advantage over the constant answer is more than two standard errors. A random column gets `true` about once in 40 times |
| `info.held_out_rows`, `info.training_rows` | 15% and 70% of the rows with a target; the other 15% end the training |
| `info.left_out_values` | Categories of the target that fewer than 5 rows have; the network never answers them |
| `info.row_count`, `info.filled_count`, `info.preview` | All rows; the filled ones; the name of the target |

The same table gives the same answers again. Cells of this kind cannot be corrected.

### `GET /api/predict-column`

`{"now_ms", "limits": {"min_rows": 50, "max_rows": 20000, "min_columns": 2, "max_columns": 50, "max_cells": 500000, "max_cell_chars": 1000, "max_name_chars": 200, "max_inputs": 2000, "max_values": 50, "min_value_rows": 5, "max_body_bytes": 16777216}}`

### `POST /api/predict-column/<id>/fill`

Fills another table with the predictor of output `<id>`, without training.

```json
{"name": "new.csv", "decimal": ".", "columns": ["City", "Age"], "rows": [["Oslo", "28"]]}
```

The server finds the columns by name, in any order, and keeps columns the predictor does not know. Without the column
to predict it adds it at the end; else it fills only its empty cells. One row is enough. The answer is a job as above.
Its output has no predictor of its own, and its `info` repeats how good the predictor was.

| Status | `code` | When |
| --- | --- | --- |
| 404 | `unknown_output` | no such output |
| 409 | `predictor_missing` | the output is itself a fill, or its predictor is damaged |
| 400 | `columns_missing` | columns the predictor needs are not there; names them |
| 400, 413, 429 | as above | also `columns_invalid` for not 1 to 50 columns |

### `POST /api/predict-column/<id>/try`

Predicts one row at once with the predictor of output `<id>`. It makes no job and no output, and works while a job runs.

```json
{"decimal": ",", "columns": ["City", "Age"], "rows": [["Oslo", "28,5"]]}
```

Answer: `{"now_ms", "prediction": {"answer": "Yes", "confidence": 0.8731}}`, the same as a [fill](#post-apipredict-columnidfill)
gives for the row. A number has the decimal mark of the request, and `confidence` is then `null`. A cell of the column to
predict may be sent and does not change the answer.

The refusals are those of a fill, but for `predict_jobs_busy`. `rows_invalid` is also the answer to not exactly one row, and
`unknown_field` to a `name`.

## Forecast a Column

Continues the numbers of one column, one per row, oldest first. A small network learns the next rows from the rows
before them. The job compares it with two simple methods on the newest rows, which the network never saw: repeating the
last value, and repeating the last season. It needs no model from the Models screen.

### `POST /api/forecast`

```json
{"name": "sales.csv", "decimal": ".", "column": "Sales", "label_column": "Month",
 "values": ["112", "118", "", "129"], "labels": ["2020-01", "2020-02", "2020-03", "2020-04"],
 "future_labels": ["2020-05", "2020-06"], "horizon": 2, "season": 0}
```

(Shortened: 100 rows are the least.) `horizon` is the number of rows to forecast. `season` is the number of rows after
which a pattern repeats; 0, the default, finds it and 1 means none. `name`, `decimal`, `label_column`, `labels` and
`future_labels` are optional. Numbers and `decimal` are as in [Predict a Column](#post-apipredict-column).
An empty value is a gap: the server puts a straight line into it and never measures an error there.

Answer: `{"now_ms", "job"}`, a compute job of kind `forecast` titled "Forecast · Sales". A message counts the rows
from 1.

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field`, `name_invalid`, `decimal_invalid` | as in Predict a Column |
| 400 | `column_invalid` | `column`, or a `label_column` that is not null, is not 1 to 200 characters without a line break, control character or text-direction mark |
| 400 | `rows_invalid` | `values` is not a list of 100 to 20,000 texts of at most 1,000 characters |
| 400 | `gaps_invalid` | an empty first or last value; a gap of more than 3 rows, which the message names; more than 5% empty |
| 400 | `number_invalid` | a value that is not a number; names the row |
| 400 | `same_values` | the same number in every row |
| 400 | `horizon_invalid` | not 1 to 200, or more than a tenth of the rows |
| 400 | `season_invalid` | not 0 to 366, or more than a quarter of the rows |
| 400 | `labels_invalid` | a list that is not empty and has not one text for each row (`labels`) or each row to forecast (`future_labels`) |
| 413 | `request_too_large` | a body above 4 MiB |
| 429 | `forecast_jobs_busy` | a job of this kind is waiting or running |
| 429 | `busy` | two other tables are being sent |

The job reports "Training round 12, at most 100" in `detail`, `step` and `step_count`. Stop keeps nothing. A finished
job has its [output](#outputs) in `result.output`. Its main file is `<id>.table.json`:

```json
{"version": 1, "decimal": ".", "column": "Sales", "label_column": "Month", "labels": ["2020-01"], "values": ["112"],
 "future_labels": ["2020-05"], "forecast": ["131"], "low": ["124"], "high": ["138"]}
```

Every number is a text with the decimal mark of the request. `values` keeps the gaps. `forecast`, `low` and `high` have
`horizon` cells with as many decimals as the column, but at most 6 digits of its changes. About 8 of 10
held-out errors of the chosen method at that step were no larger than the distance from `forecast` to `low` or `high`;
the range never narrows from one step to the next. It is no promise about new rows.

| Item field | Holds |
| --- | --- |
| `settings` | `column`, `label_column`, `horizon`, `season` as sent, `source` (`{"kind": "upload", "name"}`) |
| `info.method` | What made the forecast: `network`, `last_value` or `season` |
| `info.is_better` | Whether the network made it: its error is at least 5% lower than that of the best simple method, and lower in the earlier and in the later half of the held-out starts. Numbers that change at random get `true` in about 1 of 30 tables |
| `info.network_error`, `info.last_value_error`, `info.season_error` | Mean distance to the real numbers in the held-out rows. The same rows choose the method, so expect its error on new rows to be somewhat higher; `season_error` is null without a season |
| `info.season`, `info.season_source` | The rows of a season, 1 without one; `user`, `found`, or `none` when none was found |
| `info.held_out_rows`, `info.held_out_starts` | The newest rows, at least 20% of all; the number of forecasts made in them |
| `info.row_count`, `info.horizon`, `info.filled_gaps`, `info.preview` | All rows; the rows forecast; the empty values; the name of the column |

The same request gives the same forecast again. A season found in a smooth curve with noise can be off by a row or two,
and strong noise can hide a season; send `season` when it is known.

### `GET /api/forecast`

`{"now_ms", "limits": {"min_rows": 100, "max_rows": 20000, "max_horizon": 200, "rows_per_step": 10, "max_season": 366, "season_repeats": 4, "max_gap_rows": 3, "max_filled_percent": 5, "max_cell_chars": 1000, "max_name_chars": 200, "max_body_bytes": 4194304}}`

`horizon` is at most `max_horizon` and rows / `rows_per_step`; `season` is at most `max_season` and rows /
`season_repeats`, both rounded down.

## Find Duplicates

Finds the rows of a table whose texts in one column are the same or nearly the same. It needs no model from the Models
screen.

### `POST /api/find-duplicates`

```json
{"name": "customers.csv", "columns": ["Id", "Name"], "column": 1, "match": "loose",
 "rows": [["1", "Jon Smith"], ["2", "Mary Evans"], ["3", "John Smith"], ["4", "JON SMITH"]]}
```

`column` is the position of the column to compare, from 0. `name` (the file name, for the result) is optional. Every
cell is a text and stays as it was sent. `match` says which texts belong together:

| `match` | Texts belong together when |
| --- | --- |
| `same` | they are equal when upper and lower case do not count and punctuation and spaces between words count as one space |
| `near` | they are the `same`, or have the same numbers and share at least 70% of their trigrams (runs of three characters) |
| `loose` | they are the `same`, or share at least 50%: for names with a typing error. "Maria Silva" and "Mario Silva" then belong together too |

A text with fewer than 8 letters, digits and single spaces belongs only to equal texts, and its punctuation counts: "C++"
is not "C#". Blank cells are in no group. Accents count: "José" and "Jose" are different short texts.

The numbers of a text are its runs of digits in their order, without leading zeros: "Invoice 123 paid" and "Invoice 124
paid" are not `near`, nor are "12.5 mm" and "125 mm", or two texts of which only one has a number. A separator splits a
number, so "1,250" is not "1250". ASCII, full-width, Arabic-Indic and Devanagari digits count by value. For `loose` the
numbers may differ, because a digit can be the typing error.

Answer: `{"now_ms", "job"}`, a compute job of kind `find_duplicates` titled "Duplicates · Name". A column without a name
is "Column 2" there. A message counts the rows from 1.

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field`, `name_invalid` | another field; not a text |
| 400 | `columns_invalid` | not a list of 1 to 50 texts; a name may be empty or repeated |
| 400 | `column_invalid` | not the position of a column |
| 400 | `match_invalid` | not `same`, `near` or `loose` |
| 400 | `rows_invalid` | not 2 to 20,000 rows; more than 500,000 cells; a row without exactly one text per column; a compared text above 2,000 characters, or more than 2,000,000 in all of them; more than 5,000,000 characters in the table |
| 413 | `request_too_large` | a body above 16 MiB |
| 429 | `duplicates_jobs_busy` | a job of this kind is waiting or running |
| 429 | `busy` | two other tables are being sent |

The job reports "Row 640 of 20,000" in `detail`, `step` and `step_count`. Stop keeps nothing. A finished job has its
[output](#outputs) in `result.output`. Its main file is `<id>.table.json`, the request with `version` and `groups`:

```json
{"version": 1, "name": "customers.csv", "columns": ["Id", "Name"], "column": 1, "match": "loose",
 "groups": [{"rows": [{"row": 0, "kind": "first", "similarity": 1}, {"row": 2, "kind": "near", "similarity": 0.5},
  {"row": 3, "kind": "same", "similarity": 1}]}],
 "rows": [["1", "Jon Smith"], ["2", "Mary Evans"], ["3", "John Smith"], ["4", "JON SMITH"]]}
```

Only groups of two or more rows are listed, in the order of their first rows. `row` counts from 0. `kind` and
`similarity`, the shared part of the trigrams from 0 to 1, compare a row with the first row of its group, never with the
others, so two rows of a group can be less similar to each other. A row joins the most similar first row, the earliest
of equally similar ones. Among thousands of rows that look alike but are not similar enough, some similar ones can be
missed; for `near` only when these rows have the same numbers.

| Item field | Holds |
| --- | --- |
| `settings` | `column` (its name), `match`, `source` (`{"kind": "upload", "name"}`) |
| `info.row_count`, `info.group_count`, `info.repeat_count`, `info.preview` | All rows; the groups; the rows in groups without the first of each; the name of the column |

### `GET /api/find-duplicates`

`{"now_ms", "limits": {"min_texts": 2, "max_texts": 20000, "max_text_chars": 2000, "max_total_chars": 2000000, "max_source_columns": 50, "max_source_rows": 20000, "max_source_cells": 500000, "max_source_chars": 5000000, "max_body_bytes": 16777216}}`

The texts are the cells of the compared column, one per row; the source is the whole table.

## Match Two Tables

Finds for each row of a first table the row of a second one whose key, the text in one column, is the same or the most
similar. It needs no model from the Models screen.

### `POST /api/match-tables`

```json
{"match": "loose",
 "first": {"name": "orders.csv", "columns": ["Customer", "Amount"], "column": 0,
  "rows": [["Jon Smithson", "5"], ["Mary Evans", "6"], ["", "7"]]},
 "second": {"name": "customers.csv", "columns": ["Name", "City"], "column": 0,
  "rows": [["John Smithson", "Rome"], ["Mary Evans", "Oslo"], ["MARY EVANS", "Bonn"]]}}
```

`column` is the position of the key column of its table, from 0. `name` is optional. Every cell is a text and stays as
it was sent. `match` and the comparison of two keys are those of [Find Duplicates](#find-duplicates): keys with fewer
than 8 letters, digits and single spaces match only equal ones.

Answer: `{"now_ms", "job"}`, a compute job of kind `match_tables` titled "Match · Customer", after the key column of the
first table.

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field` | another field, in the request or in a table |
| 400 | `match_invalid` | not `same`, `near` or `loose` |
| 400 | `table_invalid` | `first` or `second` is not an object |
| 400 | `name_invalid`, `columns_invalid`, `column_invalid` | as in Find Duplicates |
| 400 | `rows_invalid` | not 1 to 20,000 rows; a row without exactly one text per column; a key above 2,000 characters, or more than 2,000,000 in all keys of a table; more than 500,000 cells or 5,000,000 characters in both tables together |
| 413 | `request_too_large` | a body above 16 MiB |
| 429 | `match_jobs_busy` | a job of this kind is waiting or running |
| 429 | `busy` | two other requests of this route are being sent |

A message about one table starts with "First table: " or "Second table: ".

The job reports "Row 640 of 25,000" in `detail`, `step` and `step_count`: the rows of the second table, then those of the
first. Stop keeps nothing. A finished job has its [output](#outputs) in `result.output`. Its main file is
`<id>.table.json`, the request with `version`, `matches` and `repeats`:

```json
{"version": 1, "match": "loose", "first": {…}, "second": {…},
 "matches": [{"kind": "near", "row": 0, "similarity": 0.6154}, {"kind": "same", "row": 1, "similarity": 1},
  {"kind": "blank", "row": null, "similarity": null}],
 "repeats": [{"row": 2, "first_row": 1}]}
```

`matches` has one entry per row of the first table. `row` is the row of the second table, from 0. `kind` is `same`,
`near`, `none` (no row is similar enough) or `blank` (the row has no key). An equal key comes before a similar one; of
equally similar rows the earliest is taken. Several rows of the first table can have the same match. `repeats` lists the
rows of the second table whose key equals that of an earlier row; the earlier one is used. Equal keys are always found,
but among many look-alike keys a similar one can be missed; for `near` only when these keys have the same numbers.

| Item field | Holds |
| --- | --- |
| `settings` | `match`, `column` and `second_column` (the names of the key columns), `second_name`, `source` (`{"kind": "upload", "name"}` of the first table) |
| `info.row_count`, `info.second_row_count` | The rows of each table |
| `info.same_count`, `info.near_count`, `info.none_count`, `info.blank_count` | The rows of the first table of each kind |
| `info.repeat_count`, `info.preview` | The entries of `repeats`; the name of the key column of the first table |

### `GET /api/match-tables`

`{"now_ms", "limits"}` with the names and values of [`GET /api/find-duplicates`](#get-apifind-duplicates), except
`min_texts`, which is 1. `max_source_cells`, `max_source_chars` and `max_body_bytes` are for both tables together, the
others for each.

## Put Tables Together

Writes the rows of several tables below each other, such as one file per month. It needs no model from the Models screen.

### `POST /api/stack-tables`

```json
{"columns": ["Name", "Price"], "file_column": "File", "decimal": ".",
 "tables": [
  {"name": "jan.csv", "decimal": ",", "columns": [{"from": 0}, {"from": 1, "numbers": true}], "rows": [["Ann", "1.234,50"]]},
  {"name": "feb.csv", "columns": [{"from": 0}, {"from": null}], "rows": [["Bob"]]}]}
```

| Field | Holds |
| --- | --- |
| `columns` | The names of the result's columns, 1 to 200 characters each. The spaces around them are dropped |
| `file_column` | The name of a first column with the name of each row's table; `null` or left out: no such column |
| `decimal` | The decimal mark of the result, `"."` (the default) or `","` |
| `tables` | 2 to 20 tables, in the order of their rows in the result |
| `tables[].name` | Optional; a table without one is called "Table 3", after its place |
| `tables[].decimal` | The decimal mark of the table, as above |
| `tables[].columns` | One entry per column of the result. `from` is the position of its cell in the rows of this table, from 0, or `null` when the table does not have the column. `numbers` is optional |
| `tables[].rows` | Lists of texts, exactly those that a `from` names, so that no cell gets lost. May be empty |

Every cell stays as it was sent, except in a column with `numbers: true` of a table with another decimal mark than the
result. There a cell that is a number with the mark of its table loses its thousands separators and gets the mark of the
result: "1.234,50" becomes "1234.50". Its digits do not change. These cells stay too:

- a text that is not a number, such as "n/a" or "01.02.2025";
- a number that both marks read the same, such as "12", "007" or "555 123";
- a network address such as "192.168.100.200". A number that looks like one, such as "1.234.100.200", also stays.

Answer: `{"now_ms", "job"}`, a compute job of kind `stack_tables` titled "Put together · jan.csv and feb.csv".

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field` | another field, in the request or in a table |
| 400 | `tables_invalid` | not 2 to 20 tables, or one that is not an object |
| 400 | `columns_invalid` | not 1 to 50 columns, with the file column; a missing or unusable name; two names that differ only in upper and lower case, with the file column; not one entry per column in a table; an unusable `from`, or the same one twice in a table |
| 400 | `name_invalid`, `decimal_invalid` | as in [Predict a Column](#post-apipredict-column) |
| 400 | `rows_invalid` | a row without exactly the texts that a `from` names; a cell above 1,000 characters; not 1 to 20,000 rows, more than 500,000 cells or more than 5,000,000 characters in the result, with the file column |
| 413 | `request_too_large` | a body above 16 MiB |
| 429 | `stack_jobs_busy` | a job of this kind is waiting or running |
| 429 | `busy` | two other requests of this route are being sent |

A message about one table starts with "Table 3 (mar.csv): ".

The job reports "Row 640 of 20,000" in `detail`, `step` and `step_count`. Stop keeps nothing. A finished job has its
[output](#outputs) in `result.output`. Its main file is `<id>.table.json`:

```json
{"version": 1, "decimal": ".", "file_column": "File", "columns": ["File", "Name", "Price"],
 "rows": [["jan.csv", "Ann", "1234.50"], ["feb.csv", "Bob", ""]],
 "tables": [{"name": "jan.csv", "row_count": 1, "missing": [], "converted_count": 1},
  {"name": "feb.csv", "row_count": 1, "missing": ["Price"], "converted_count": 0}]}
```

`missing` names the columns that the table does not have; their cells are "". `converted_count` is the number of cells
whose text the job changed.

| Item field | Holds |
| --- | --- |
| `settings` | `decimal`, `file_column` (`null` for none), `source` (`{"kind": "upload", "name"}` of the first table) |
| `info.row_count`, `info.column_count`, `info.table_count` | The rows and the columns of the result, with the file column; the tables |
| `info.missing_table_count` | The tables that do not have every column |
| `info.converted_count` | The changed cells of all tables |
| `info.preview` | The names of the tables |

### `GET /api/stack-tables`

`{"now_ms", "limits": {"min_tables": 2, "max_tables": 20, "max_source_columns": 50, "max_source_rows": 20000, "max_source_cells": 500000, "max_source_chars": 5000000, "max_text_chars": 1000, "max_name_chars": 200, "max_body_bytes": 16777216}}`

The limits with `source` are for the result, `max_text_chars` is for a cell.

## Label Texts from Examples

A small network learns from the rows of a table that have a label and labels the other rows. It reads the letters of a
text, so it takes any language, and needs no model from the Models screen. Every result says how often the network was
right on rows held out from the training, next to always answering the commonest label.

### `POST /api/label-texts`

```json
{"name": "mails.csv", "columns": ["Id", "Mail", "Topic"], "column": 1, "label_column": 2,
 "rows": [["1", "Where is my parcel?", "Delivery"], ["2", "Please send the invoice again", "Payment"], ["3", "The parcel is late", ""]]}
```

`column` is the position of the column with the texts, `label_column` of the one with the labels, from 0. `name` is
optional. Every cell is a text and stays as it was sent. A label counts without the spaces around it; upper and lower
case are different. A label that fewer than 5 rows have is not learned, but its rows keep it. A row without a text is
neither learned nor labelled.

Answer: `{"now_ms", "job"}`, a compute job of kind `text_labels` titled "Label · Topic".

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field`, `name_invalid`, `columns_invalid`, `column_invalid` | as in [Find Duplicates](#find-duplicates) |
| 400 | `label_column_invalid` | not the position of a column, or that of the texts |
| 400 | `rows_invalid` | not 1 to 20,000 rows; a row without exactly one text per column; a text above 10,000 characters; more than 500,000 cells or 5,000,000 characters in the table |
| 400 | `too_few_rows` | fewer than 50 rows with a text and a label that 5 rows have |
| 400 | `labels_invalid` | more than 50 different labels; fewer than 2 that 5 rows have; a label above 200 characters |
| 413 | `request_too_large` | a body above 16 MiB |
| 429 | `label_jobs_busy` | a job of this kind is waiting or running |
| 429 | `busy` | two other tables are being sent |

The job reports "Training round 12, at most 200" in `detail`, `step` and `step_count`; it usually ends earlier. Before
and after the training only `detail` has a text, "Labelling the rows: 512 of 1,760". Stop keeps nothing. A finished job
has its [output](#outputs) in `result.output`. Its main file is `<id>.table.json`:

```json
{"version": 1, "name": "mails.csv", "columns": ["Id", "Mail", "Topic"], "column": 1, "label_column": 2,
 "labels": [{"name": "Delivery", "rows": 120}, {"name": "Payment", "rows": 80}],
 "rows": [["1", "Where is my parcel?", "Delivery"], ["2", "Please send the invoice again", "Payment"], ["3", "The parcel is late", "Delivery"]],
 "filled": [2], "confidence": [0.9312]}
```

`labels` are the learned ones with their rows, the commonest first. `filled` has the positions, from 0, of the rows the
network labelled, and `confidence` its probability, 0 to 1, for each of them. It is 0 when no part of the text was in
the examples; the label then says nothing. The network keeps 4,096 different parts of words, so after many examples
even an unknown text shares some, and its confidence is only low.

The item also gives `network_url` (`<id>.nn`, about 2 MB, a file of `TNNet.SaveToFile`) and `encoder_url`
(`<id>.encoder.json`): `{"version", "network_md5", "label_column", "labels", "used_inputs"}`, where `label_column` is a
name and `used_inputs` has a `1` or `0` for each input of the network.

| Item field | Holds |
| --- | --- |
| `settings` | `column` and `label_column` (the names), `source` (`{"kind": "upload", "name"}`); of a [fill](#post-apilabel-textsidfill) also `predictor` (`{id, name}`) |
| `info.kind` | `category` |
| `info.score`, `info.baseline_score`, `info.baseline_value`, `info.is_better`, `info.left_out_values` | as in [Predict a Column](#post-apipredict-column); the constant answer is the commonest label |
| `info.held_out_rows`, `info.training_rows` | About 15% and 70% of the rows of each learned label, at least one held out; the others end the training |
| `info.held_out_repeated_rows` | The held-out rows whose text, compared without case and punctuation, is also in a row the network learned from. They are easy to get right, so with many of them the score says less about new texts |
| `info.row_count`, `info.filled_count`, `info.preview` | All rows; the ones the network labelled; the name of the label column |
| `info.no_text_count` | The rows without a text, with or without a label |

The same table gives the same answers again.

### `GET /api/label-texts`

`{"now_ms", "limits": {"min_texts": 1, "max_texts": 20000, "max_text_chars": 10000, "max_total_chars": 5000000, "max_source_columns": 50, "max_source_rows": 20000, "max_source_cells": 500000, "max_source_chars": 5000000, "max_body_bytes": 16777216, "max_labels": 50, "max_label_chars": 200, "min_labelled_rows": 50, "min_label_rows": 5}}`

### `POST /api/label-texts/<id>/fill`

Labels another table with the network of output `<id>`, without training. The body is that of `POST /api/label-texts`.
`label_column` `null`, or left out, adds a column at the end with the name of the learned label column; when the table
has that name, "Topic (2)". Else only rows without a label get one, and any label is allowed. One row is enough.

The answer is a job as above. Its output has no network of its own. Its `labels` and the quality in its `info` are those
of output `<id>`.

| Status | `code` | When |
| --- | --- | --- |
| 404 | `unknown_output` | no such output |
| 409 | `predictor_missing` | the output is itself a fill, or its network is damaged |
| 400, 413, 429 | as above | not `too_few_rows` and `labels_invalid` |

### `POST /api/label-texts/<id>/try`

Labels one text at once with the network of output `<id>`. It makes no job and no output, and works while a job runs.
Body: `{"text": "Where is my parcel?"}`.

```json
{"now_ms": 1798290527612, "prediction": {"answer": "Delivery", "confidence": 0.9312,
 "scores": [{"label": "Delivery", "confidence": 0.9312}, {"label": "Payment", "confidence": 0.0521}, {"label": "Account", "confidence": 0.0167}]}}
```

`scores` has the best three labels, or two when only two were learned, the best one first. When no part of the text was
in the examples, every `confidence` is 0. Refusals: 400 `text_invalid` for not a text of 1 to 10,000 characters or one
of spaces only, 400 `unknown_field`, and 404 and 409 as for a fill.

## Group Rows

Puts the rows of a table into groups of similar rows and describes each group. It needs no model from the Models screen.
It always makes groups, also when the rows have no natural ones.

### `POST /api/group-rows`

```json
{"name": "customers.csv", "decimal": ".", "groups": 3,
 "columns": [{"name": "Id", "type": "ignore"}, {"name": "Age", "type": "number"}, {"name": "City", "type": "category"}],
 "rows": [["1", "34", "Rome"], ["2", "61", "Oslo"], ["3", "", "Rome"]]}
```

`name`, `decimal`, `columns` and `rows` are those of [Predict a Column](#post-apipredict-column); one column is enough.
`groups` is the number of groups, 2 to 12. A number counts by its distance in standard deviations of its column, cut at 10
from the mean. A category counts as the same or different: two rows of different categories are as far apart as two
random rows of a number column are on average. The values of a category after its 50 commonest count as one. An empty
cell says nothing about its row.

Answer: `{"now_ms", "job"}`, a compute job of kind `group_rows` titled "Groups · customers.csv", or "Groups · 340 rows"
without a `name`.

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field`, `name_invalid`, `decimal_invalid`, `number_invalid` | as in Predict a Column |
| 400 | `columns_invalid` | not 1 to 50 columns; a column without a name, with the name of another one or an unknown `type`; every column is `ignore` |
| 400 | `groups_invalid` | not a whole number from 2 to 12 |
| 400 | `rows_invalid` | not 1 to 20,000 rows; more than 500,000 cells; a row without exactly one text per column; a cell above 1,000 characters |
| 400 | `too_few_rows` | fewer than 10 rows with a filled cell in a column that is not `ignore` |
| 400 | `too_few_different_rows` | fewer than `groups` different rows, without the `ignore` columns |
| 400 | `too_many_inputs` | the table needs more than 500 inputs: 2 for a number column; for a category column one per value, at most 50, and 2 more |
| 413 | `request_too_large` | a body above 16 MiB |
| 429 | `group_jobs_busy` | a job of this kind is waiting or running |
| 429 | `busy` | two other tables are being sent |

The job reports "Try 3 of 8" in `detail`, `step` and `step_count`: it groups the rows from 8 different starts and keeps
the best grouping. Then only `detail` has a text, "Describing the groups". Stop keeps nothing. The same table gives the
same groups. A finished job has its [output](#outputs) in `result.output`. Its main file is `<id>.table.json`; here for a
larger table:

```json
{"version": 1, "decimal": ".", "columns": [{"name": "Id", "type": "ignore"}, …], "rows": [["1", "34", "Rome"], …],
 "row_groups": [0, 1, …],
 "whole": [null, {"median": "41", "filled": 340}, {"values": [{"text": "Rome", "rows": 120}, …], "filled": 338}],
 "groups": [{"name": "", "rows": 150,
   "columns": [null, {"median": "29", "filled": 148}, {"values": [{"text": "Rome", "rows": 90, "whole_rows": 120}, …], "filled": 149}],
   "order": [2, 1]}, …]}
```

| Field | Holds |
| --- | --- |
| `rows` | Every row and column, each cell without the spaces around it |
| `row_groups` | The group of each row, from 0; -1 for a row whose cells are all empty, without the `ignore` columns |
| `groups` | The largest group first, equal ones by their first row. There can be fewer than asked for when different texts mean the same, such as "1" and "1.0" |
| `whole`, `groups[].columns` | One entry per column of `columns`, for the whole table and for the group; `null` for an `ignore` column. `filled` counts the filled cells |
| `median` | Of a number, with the most decimals of the column; "" without a filled cell |
| `values` | Of a category: the three commonest values, equals in text order. `whole_rows` of a group's value counts its rows in the whole table |
| `groups[].order` | The positions of the used columns, the one that tells the group apart most first: by the difference from the whole table, of the means in standard deviations or, for a category, the largest one of the share of a value among the filled cells. A column without a filled cell in the group comes last |
| `groups[].name` | The user's name, see below; "" at first |

| Item field | Holds |
| --- | --- |
| `settings` | `columns`, `groups` (the number asked for), `source` (`{"kind": "upload", "name"}`) |
| `info.row_count`, `info.group_count`, `info.no_group_count` | All rows; the groups; the rows without a group |
| `info.explained_share` | 0 to 1: how much smaller the sum of the squared distances is to the centres of the groups than to the centre of the table |
| `info.preview` | The names of the used columns |

### `GET /api/group-rows`

`{"now_ms", "limits": {"min_rows": 10, "max_rows": 20000, "min_columns": 1, "max_columns": 50, "max_cells": 500000, "max_cell_chars": 1000, "max_name_chars": 200, "max_inputs": 500, "min_groups": 2, "max_groups": 12, "max_group_name_chars": 60, "max_body_bytes": 16777216}}`

`max_name_chars` is for the name of a column.

### `POST /api/group-rows/<id>/names`

```json
{"revision": 0, "names": ["Young", "", "Oslo"]}
```

Names the groups of output `<id>`. `revision` is the item's `correction.revision`, 0 without one. `names` has one text
per group, in the order of `groups`; the spaces around it are dropped, and an empty one stands for "Group 2" after its
place. The table is stored as the next revision, which the item's `url` then names. Names also
[mark the output Keep](#post-apioutputskindidkeep). Without any name the original file is back. Answer:
`{"now_ms", "output"}`, with `keep_limit_reached` as there.

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field`, `revision_invalid` | another field; no whole number from 0 |
| 400 | `names_invalid` | not exactly one text per group; a name above 60 characters, with a line break, a control character or a text-direction mark; two groups with the same name, "Group 2" for an empty one included |
| 404 | `unknown_output` | no such output |
| 409 | `table_changed` | `revision` is not the current one; read the output again |
| 500 | `table_not_saved` | the file could not be written |

## Find Unusual Rows

Ranks the rows of a table by how far their cells are from what the other cells of the row let expect. It needs no model
from the Models screen. Unusual does not mean wrong, and every table has a first row, also one without any error.

### `POST /api/unusual-rows`

```json
{"name": "orders.csv", "decimal": ".",
 "columns": [{"name": "Id", "type": "ignore"}, {"name": "Price", "type": "number"}, {"name": "Quantity", "type": "number"}, {"name": "Total", "type": "number"}],
 "rows": [["1", "10", "4", "40"], ["2", "12", "5", "600"], ["3", "", "2", "18"]]}
```

`name`, `decimal`, `columns` and `rows` are those of [Predict a Column](#post-apipredict-column); one column is enough. An
empty cell is not unusual. The values of a category after its 50 commonest count as one, and a column of unique texts
makes no row unusual.

Answer: `{"now_ms", "job"}`, a compute job of kind `unusual_rows` titled "Unusual rows · orders.csv", or "Unusual rows ·
340 rows" without a `name`.

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field`, `name_invalid`, `decimal_invalid`, `number_invalid`, `columns_invalid`, `rows_invalid`, `too_many_inputs` | as in [Group Rows](#post-apigroup-rows) |
| 400 | `too_few_rows` | fewer than 20 rows with a filled cell in a column that is not `ignore` |
| 400 | `too_few_different_rows` | all these rows are the same, without the `ignore` columns |
| 413 | `request_too_large` | a body above 16 MiB |
| 429 | `unusual_jobs_busy` | a job of this kind is waiting or running |
| 429 | `busy` | two other tables are being sent |

The job reports "Training round 12, at most 1500" in `detail`, `step` and `step_count`, over its three networks. Then only
`detail` has a text, "Ranking the rows". Stop keeps nothing. The same table gives the same ranking. A finished job has its
[output](#outputs) in `result.output`. Its main file is `<id>.table.json`; here for a larger table:

```json
{"version": 1, "decimal": ".", "columns": [{"name": "Id", "type": "ignore"}, …], "rows": [["1", "10", "4", "40"], …],
 "order": [1, 0, …],
 "scores": [0.8113, 6.2071, …],
 "standing_out": [[], [{"column": 3, "expected": "61"}, {"column": 1, "expected": "38"}], …]}
```

| Field | Holds |
| --- | --- |
| `rows` | Every row and column, each cell without the spaces around it |
| `order` | The positions of the scored rows, from 0, the most unusual first, equals in file order |
| `scores` | One entry per row: 0 when every cell is as expected, larger for a more unusual row; `null` for a row whose cells are all empty, without the `ignore` columns. Compare scores only within one table |
| `standing_out` | One list per row: up to 3 cells that are at least 3 times as far from the expected value as is typical in their column, the farthest first; often empty. `column` is a position in `columns`. `expected` is a text of the table: a number with at most the decimals of its column, or the likeliest value of a category |

When cells of a row contradict each other, each of them can stand out: a wrong total also makes the price unexpected.

| Item field | Holds |
| --- | --- |
| `settings` | `columns`, `source` (`{"kind": "upload", "name"}`) |
| `info.row_count`, `info.scored_count` | All rows; the rows with a score |
| `info.preview` | The names of the used columns |

### `GET /api/unusual-rows`

`{"now_ms", "limits": {"min_rows": 20, "max_rows": 20000, "min_columns": 1, "max_columns": 50, "max_cells": 500000, "max_cell_chars": 1000, "max_name_chars": 200, "max_inputs": 500, "max_body_bytes": 16777216}}`

## Totals of a Table

Counts the rows of a table, or adds up or averages a column, for each value, day, month or year of another column. It
needs no model from the Models screen.

### `POST /api/table-totals`

```json
{"name": "sales.csv", "decimal": ",", "by": "month", "measure": "sum",
 "group_column": "Date", "value_column": "Amount",
 "rows": [["2025-03", "12,5"], ["2025-03", "n/a"], ["2025-01", "7"]]}
```

| Field | Holds |
| --- | --- |
| `name`, `decimal` | As in [Predict a Column](#post-apipredict-column) |
| `by` | `value`: one group for each different text, upper and lower case kept apart. `day`, `month` or `year`: one for each period |
| `measure` | `count` (of the rows), `sum` or `average` |
| `group_column`, `value_column` | The names of the two columns, 1 to 200 characters. Leave out `value_column` for a `count` |
| `rows` | One or two texts per row, in the order of these columns. The spaces around them are dropped |

Send a period as `YYYY-MM-DD`, `YYYY-MM` or `YYYY`, as `by` says. The server reads no other form of a date.

Answer: `{"now_ms", "job"}`, a compute job of kind `table_totals` titled "Totals · sales.csv", or "Totals · 340 rows"
without a `name`.

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field`, `name_invalid`, `decimal_invalid` | as in Predict a Column |
| 400 | `by_invalid`, `measure_invalid` | not one of the values above |
| 400 | `column_invalid` | a missing or unusable name, two equal names, or a `value_column` with `count` |
| 400 | `rows_invalid` | not 1 to 100,000 rows; a row without exactly one text per column; a cell above 1,000 characters |
| 400 | `period_invalid` | a filled group cell is no period of the calendar in the form of `by`; the sentence names the row |
| 400 | `no_groups` | every group cell is empty |
| 400 | `no_numbers` | a sum or an average, and no row with a group has a number |
| 413 | `request_too_large` | a body above 16 MiB |
| 429 | `totals_jobs_busy` | a job of this kind is waiting or running |
| 429 | `busy` | two other tables are being sent |

The job reports "Row 2,000 of 20,000" in `detail`, `step` and `step_count`, for every thousandth row. Stop keeps nothing. It
fails when a sum is beyond ±1e30, the largest number of a table. A finished job has its [output](#outputs) in
`result.output`. Its main file is `<id>.table.json`:

```json
{"version": 1, "decimal": ",", "by": "month", "measure": "sum", "group_column": "Date", "value_column": "Amount",
 "rows": [{"group": "2025-01", "value": "7,0", "rows": 1, "numbers": 1}, {"group": "2025-03", "value": "12,5", "rows": 2, "numbers": 1}]}
```

| Field | Holds |
| --- | --- |
| `value_column` | `null` for a `count` |
| `rows` | One entry per group. Periods are in time order, and one without rows has no entry. Values have the largest result first, equal results in text order and empty ones last |
| `rows[].value` | The result with the mark of `decimal`: a sum with the most decimals of a number of the table, an average with two more; fewer when the result would have over 15 digits. "" for a group without a number |
| `rows[].rows`, `rows[].numbers` | The rows of the group; those of them with a number, 0 for a `count` |

| Item field | Holds |
| --- | --- |
| `settings` | `by`, `measure`, `group_column`, `value_column`, `source` (`{"kind": "upload", "name"}`) |
| `info.row_count`, `info.group_count` | All rows; the groups |
| `info.no_group_count` | The rows without a group cell. They are left out, also of the next counts |
| `info.empty_count`, `info.not_number_count` | The empty value cells; those with another text than a number. Both are 0 for a `count` |
| `info.not_number_examples` | Up to three different such texts, each cut to 40 characters |
| `info.preview` | "Sum of Amount by month" |

### `GET /api/table-totals`

`{"now_ms", "limits": {"max_source_columns": 50, "max_source_rows": 100000, "max_text_chars": 1000, "max_name_chars": 200, "max_body_bytes": 16777216}}`

`max_source_columns` is for the file that the client reads; a request has at most two columns.

## Find Similar Photos

Groups photos that look alike, from small copies that the client makes. The photos themselves are not sent. It needs no
model from the Models screen.

### `POST /api/similar-photos`

```json
{"match": "same", "name": "Rome",
 "pictures": [{"name": "a.jpg", "width": 4000, "height": 3000, "bytes": 3200000, "grey": "gIGC…", "thumbnail": "/9j/…"},
  {"name": "b.jpg", "width": 800, "height": 600, "bytes": 90000, "grey": "gIGD…", "thumbnail": ""}]}
```

`name` (the name of the folder) is optional. `width`, `height` and `bytes` are those of the original. `grey` is the whole
photo stretched to 32 x 32 pixels, one byte per pixel (0 black, 255 white), row by row from the top left, in base64. Make
it from a copy of about 160 pixels, so that every pixel is a mean and not a sample. `thumbnail` is a JPEG in base64 for
the result, or an empty text.

`match` says which photos belong together. All four limits must hold:

| | `same` | `similar` |
| --- | --- | --- |
| For | other sizes and qualities of a picture | also slightly moved, turned or cropped ones |
| Structural similarity (SSIM) of the grey copies, at least | 0.95 | 0.75 |
| Correlation of the grey copies, at least | 0.99 | 0.9 |
| Mean difference of a pixel, at most | 16 | 25 |
| Difference in width / height, at most | 2% | 10% |

A nearly blank photo (standard deviation of its grey copy below 2) belongs only to photos with an equal grey copy.
Copies turned by 90 degrees and mirrored copies are not found. Small objects on the same plain background can look alike
in 32 x 32 pixels.

When a pair fails the limits of `similar`, the server moves one grey copy by up to 2 pixels each way, takes the shift with
the best correlation and tests the overlapping parts once more, with a correlation of at least 0.95. That finds most
photos whose view moved by up to about 5% of the picture. Photos in which people or things moved, or the view moved
further, are often not found.

Answer: `{"now_ms", "job"}`, a compute job of kind `similar_photos` titled "Similar photos · Rome", or "Similar photos ·
340 photos" without a name.

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field`, `name_invalid` | another field; not a text |
| 400 | `match_invalid` | not `same` or `similar` |
| 400 | `pictures_invalid` | not 2 to 500 pictures. "Picture 3 …", counted from 1: another field; a name that is not 1 to 300 characters; `width` or `height` not a whole number from 1 to 1,000,000; `bytes` not a whole number from 0 to 10<sup>12</sup>; `grey` not base64 of 1,024 bytes; `thumbnail` not base64 of a JPEG, or above 16,384 bytes |
| 413 | `request_too_large` | a body above 16 MiB |
| 429 | `similar_photos_jobs_busy` | a job of this kind is waiting or running |
| 429 | `busy` | two other requests of this route are being sent |

The job reports "Photo 120 of 500" in `detail`, `step` and `step_count`, for every tenth photo. Stop keeps nothing. A
finished job has its [output](#outputs) in `result.output`. Its main file is `<id>.table.json`:

```json
{"version": 1, "name": "Rome", "match": "same", "picture_count": 340,
 "groups": [{"pictures": [{"picture": 0, "similarity": 1}, {"picture": 1, "similarity": 0.9971}]}],
 "pictures": [{"name": "a.jpg", "width": 4000, "height": 3000, "bytes": 3200000, "thumbnail": "/9j/…"},
  {"name": "b.jpg", "width": 800, "height": 600, "bytes": 90000, "thumbnail": ""}]}
```

Only groups of two or more photos and their pictures are saved, without the grey copies. `picture` is the position in
`pictures`. The first photo of a group is the suggested one to keep: the one with the most pixels, then the most bytes,
then the first of the request. `similarity`, the SSIM from 0 to 1 (of the overlapping parts when a
shift was needed), compares a photo with the first one of its group, never
with the others. A photo joins the group whose first photo is the most similar.

| Item field | Holds |
| --- | --- |
| `settings` | `match`, `source` (`{"kind": "upload", "name"}`) |
| `info.picture_count`, `info.group_count`, `info.repeat_count`, `info.preview` | All photos; the groups; the photos in groups without the first of each; the name, or "340 photos" |

### `GET /api/similar-photos`

`{"now_ms", "limits": {"min_pictures": 2, "max_pictures": 500, "side": 32, "max_thumbnail_bytes": 16384, "max_name_chars": 300, "max_body_bytes": 16777216}}`

## Search by Meaning

Ranks the texts of one column of a table by how close their meaning is to a question, also when they share no word with
it. It needs a model of task `search`; all-MiniLM-L6-v2 knows English only.

### `POST /api/search-texts`

```json
{"question": "What do customers say about delivery?", "model": "all-minilm-l6-v2", "name": "reviews.csv",
 "columns": ["Id", "Review"], "column": 1,
 "rows": [["1", "Great colours."], ["2", "The parcel came three days late."]]}
```

`column` is the position of the column to search, from 0. `model` and `name` (the file name, for the result) are
optional; without `model` the recommended one of the task is used. Every cell is a text and stays as it was sent.

A text is searched in passages of at most 128 tokens (about 500 characters): as many whole sentences as fit, and a
longer sentence split at a space. The score of a passage is the cosine of its vector and that of the question, from -1
to 1, and a text has the score of its best passage. A text without words is left out. The best match can still be
wrong: every text gets a score, also when none answers the question.

Answer: `{"now_ms", "job"}`, a compute job of kind `text_search` titled "Search · What do customers say…".

| Status | `code` | When |
| --- | --- | --- |
| 400 | `question_empty`, `question_too_long` | no text; more than 300 characters |
| 400, 404, 409 | `invalid_model`, `wrong_model`, `unknown_model`, `model_not_downloaded` | as in [Translate](#translate) |
| 400 | `unknown_field`, `name_invalid`, `columns_invalid`, `column_invalid` | as in [Find Duplicates](#find-duplicates) |
| 400 | `rows_invalid` | not 1 to 20,000 rows; more than 500,000 cells; a row without exactly one text per column; a searched text above 20,000 characters, or more than 1,000,000 in all of them; more than 5,000,000 characters in the table |
| 413 | `request_too_large` | a body above 16 MiB |
| 429 | `search_jobs_busy` | a job of this kind is waiting or running |
| 429 | `busy` | two other tables are being sent |

The job reports "Passage 120 of 900" in `detail`, `step` and `step_count`. It fails when the column has no text, or when
the question has more than 128 tokens. Stop keeps nothing. On 4 CPU cores with AVX2, 20,000 texts of 50 characters
take about 5 minutes, and long English texts of 1,000,000 characters together about 4. Text with a token per character
(Chinese, rows of punctuation) takes about 15 minutes at that limit.

The loaded model keeps the vectors of the last list. To ask another question about it, send the same request with the
new `question`: only the question is computed, which takes less than a second (`info.encoded_count` is then 1). They go
when the model is unloaded.

A finished job has its [output](#outputs) in `result.output`. Its main file is `<id>.table.json`, with the best 100
texts, the best first and equally good ones in the order of the table:

```json
{"version": 1, "name": "reviews.csv", "question": "What do customers say about delivery?", "columns": ["Id", "Review"],
 "column": 1, "hits": [{"row": 1, "cells": ["2", "The parcel came three days late."], "score": 0.3353,
  "passage": "The parcel came three days late."}, …]}
```

`row` counts from 0. `passage` is the best passage of the text; a line break in it became a space.

| Item field | Holds |
| --- | --- |
| `settings` | `question`, `column` (its name), `source` (`{"kind": "upload", "name"}`) |
| `info.row_count`, `info.searched_count`, `info.hit_count` | All rows; those with words; those in the file |
| `info.passage_count`, `info.encoded_count` | The passages of the list; the passages and questions this job computed |
| `info.preview`, `info.elapsed_seconds` | The question; the time without loading the model |

### `GET /api/search-texts`

`{"now_ms", "limits": {"min_texts": 1, "max_texts": 20000, "max_text_chars": 20000, "max_total_chars": 1000000, "max_source_columns": 50, "max_source_rows": 20000, "max_source_cells": 500000, "max_source_chars": 5000000, "max_body_bytes": 16777216, "max_question_chars": 300, "max_hits": 100}}`

## Find Photos by Words

Ranks photos by how well they fit words such as "a dog on a beach". It needs a model of task
`photo-search`; the model list has CLIP ViT-B/32.

### `POST /api/find-photos`

```json
{"words": "a dog on a beach", "name": "Rome",
 "pictures": [{"name": "a.jpg", "width": 4000, "height": 3000, "bytes": 3200000, "jpeg": "/9j/…"}]}
```

`jpeg` is the middle square of the photo, 224 x 224 pixels, as a JPEG in base64; the model sees nothing else of it.
`width`, `height` and `bytes` are those of the original. `name` (the name of the folder) and `model` are optional;
without `model` the recommended one of the task is used.

The score of a photo is the cosine of its vector and that of the words. With `openai/clip-vit-base-patch32` a fitting
photo has about 0.23 to 0.35 and another one up to about 0.26, so only the order tells something. Every photo gets a
score, also when none fits.

Answer: `{"now_ms", "job"}`, a compute job of kind `photo_search` titled "Find photos · a dog on a beach".

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field`, `name_invalid` | another field; not a text |
| 400 | `words_missing`, `words_invalid` | no words; not a text, or more than 200 characters |
| 400, 404, 409 | `invalid_model`, `wrong_model`, `unknown_model`, `model_not_downloaded` | as in [Translate](#translate) |
| 400 | `pictures_invalid` | not 1 to 500 pictures. "Picture 3 …", counted from 1: `name`, `width`, `height` or `bytes` as in [Find Similar Photos](#find-similar-photos); `jpeg` not base64 of a JPEG of 224 x 224 pixels, or above 40,960 bytes |
| 413 | `request_too_large` | a body above 32 MiB |
| 429 | `find_photos_jobs_busy` | a job of this kind is waiting or running |
| 429 | `busy` | two other requests of this route are being sent |

The job reports "Photo 120 of 500" in `detail`, `step` and `step_count`. It fails with "Too many words for this model. Use
fewer." (CLIP takes 77 tokens, start and end included) and, for a picture that turns out to be damaged only when its
pixels are read, with 'The photo "b.jpg" could not be read. Leave it out.' Stop keeps nothing. On 4 CPU cores with AVX2,
`openai/clip-vit-base-patch32` takes about 0.35 seconds per photo and less than 1 GB of memory.

The loaded model keeps the vectors of the last photos. To search them again, send the same `pictures` with other `words`:
only the words are computed, in about 0.3 seconds (`info.encoded_count` is then 1). The names may differ; other photos or
another order are computed again. The vectors go when the model is unloaded.

A finished job has its [output](#outputs) in `result.output`. Its main file is `<id>.table.json`, with the best 50 photos,
the best first and equally good ones in the order of the request:

```json
{"version": 1, "name": "Rome", "words": "a dog on a beach", "picture_count": 340,
 "hits": [{"picture": 12, "score": 0.3121, "name": "a.jpg", "width": 4000, "height": 3000, "bytes": 3200000,
  "thumbnail": "/9j/…"}, …]}
```

`picture` is the position in the request, from 0. `thumbnail` is the `jpeg` of the request.

| Item field | Holds |
| --- | --- |
| `settings` | `words`, `source` (`{"kind": "upload", "name"}`) |
| `info.picture_count`, `info.hit_count` | All photos; those in the file |
| `info.encoded_count` | The photos and words this job computed |
| `info.preview`, `info.elapsed_seconds` | The words; the time without loading the model |

### `GET /api/find-photos`

`{"now_ms", "limits": {"min_pictures": 1, "max_pictures": 500, "side": 224, "max_jpeg_bytes": 40960, "max_name_chars": 300, "max_words_chars": 200, "max_hits": 50, "max_body_bytes": 33554432}}`

## Make an Animated GIF

Turns pictures into one GIF that shows them in turn. It needs no model from the Models screen.

### `POST /api/animated-gif`

```json
{"pictures": ["/9j/…", "/9j/…"], "name": "beach.jpg", "frame_ms": 500, "repeat": true, "back_and_forth": false}
```

`pictures` are JPEG files in base64, in the order of the GIF. The client makes them: all have the same size, and the
server does not turn a picture by its Exif data. `name`, the name of the first file, is optional. `frame_ms` is the time
per picture. Without `repeat` (or with true) the GIF repeats for ever, with false it plays once. With `back_and_forth`
(default false) pictures 1 to n are followed by n−1 to 2, so 50 pictures make 98 frames.

Answer: `{"now_ms", "job"}`, a compute job of kind `animated_gif` titled "Animated GIF · beach.jpg", or "Animated GIF ·
12 pictures" without a name.

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field`, `name_invalid` | another field; not a text |
| 400 | `frame_ms_invalid` | not a whole number from 100 to 10,000 that is a multiple of 10 |
| 400 | `repeat_invalid`, `back_and_forth_invalid` | not true or false |
| 400 | `pictures_invalid` | not 2 to 50 pictures. The sentence names the picture, counted from 1: not base64 of a JPEG that can be read; above 471,040 bytes; wider than 640 or higher than 960 pixels; another size than picture 1 |
| 413 | `request_too_large` | a body above 32 MiB |
| 429 | `animated_gif_jobs_busy` | a job of this kind is waiting or running |
| 429 | `busy` | two other requests of this route are being sent |

The job reports "Picture 3 of 12" in `detail`, then "Picture 11 of 12, on the way back"; `step` and `step_count` count
frames. A picture that turns out to be damaged only when its pixels are read fails the job with "Picture 3 could not be
read. Leave it out." Stop keeps nothing. A finished job has its [output](#outputs) in `result.output`: `<id>.gif`, and
`<id>.poster.png` (`poster_url`), the first picture with at most 320 pixels per side. The largest request with photos (98 frames
of 640 x 960 pixels) gives about 30 MB in 6 s.

| Item field | Holds |
| --- | --- |
| `settings` | `frame_ms`, `repeat`, `back_and_forth`, `source` (`{"kind": "upload", "name"}`) |
| `info` | `width`, `height`, `picture_count`, `frame_count`, `duration_seconds` (of one pass) |

### `GET /api/animated-gif`

`{"now_ms", "limits": {"min_pictures": 2, "max_pictures": 50, "max_side": 960, "widths": [240, 320, 480, 640], "min_frame_ms": 100, "max_frame_ms": 10000, "max_picture_bytes": 471040, "max_body_bytes": 33554432}}`

`max_side` is the largest height; the largest width is the last of `widths`. Any smaller width is taken too.

## Moving 3D Photo

### `POST /api/moving-photo`

Turns one picture into a short looping GIF in which near parts move more than far ones (`server/uwebuimovingphoto.pas`).
It uses the models of the task `blur`. The source, the answer and the refusals are those of [`POST /api/blur`](#blur-background),
with other fields:

```jsonc
{"upload": "<id from POST /api/uploads>", "name": "photo.jpg",  // or "output", as POST /api/blur
 "model": "<entry id>",                  // optional
 "movement": "side",                     // optional: "side" or "circle"
 "strength": 50,                         // optional, 1 to 100
 "still": "middle",                      // optional: "near", "middle" or "far", what stays still
 "side_max": 480}                        // optional: 320, 480 or 640
```

The longer side of the GIF is `side_max` pixels; a smaller picture keeps its size. At strength 100 the largest shift is
5% of the shorter side. A crop of at most 10% keeps the border out of every frame. See-through parts lie over white.

| Status | `error.code` | When |
| --- | --- | --- |
| 400 | `movement_invalid`, `strength_invalid`, `still_invalid`, `side_max_invalid` | The field has another value |
| 400 | `image_too_small` | A side is below 64 pixels; the upload is deleted |

The job has the kind `moving_photo` and the title "Moving 3D Photo · <name>". After the phases of `POST /api/blur` for the
model it adds `Making the frames` and reports "Frame 12 of 30" in `detail`; Stop works between frames and keeps nothing.
A picture whose depth is the same everywhere fails with "This picture has no near and far parts, so nothing would move.
Choose another picture."

Output in `outputs/moving_photo/`: `<id>.gif`, 30 frames of 70 ms that repeat for ever; `<id>.poster.png` (`poster_url`), the
picture at rest in the size of the GIF; `<id>.input.png` and `<id>.depth.png` as for `POST /api/blur`. `info` is `{"width",
"height", "frame_count", "duration_seconds", "elapsed_seconds"}`. `settings` holds the four fields, with the default of a
missing one, and `source`. The result is no source for the other picture routes.

### `POST /api/moving-photo/adjust`

Makes another GIF from the stored input and depth of a result, without a model.

```jsonc
{"id": "<id of a moving_photo output>", "movement": "circle", "strength": 80, "still": "near", "side_max": 640}
```

A missing field has its default, not the value of the first result. The answer and the new result are as for
[`POST /api/blur/adjust`](#post-apibluradjust).

| Status | `error.code` | When |
| --- | --- | --- |
| 400 | `movement_invalid`, `strength_invalid`, `still_invalid`, `side_max_invalid` | As above |
| 404 | `unknown_output` | No moving photo has this `id` |
| 409 | `depth_missing` | "The depth of this result is missing. Use the original image again." |

## Datasets

### Folder imports

- `POST /api/dataset-imports` with `{"name":"Example","kind":"image","path":"/srv/images"}`
  registers an absolute server folder by reference. Use `image`, `text` or
  `chat`. The server scans regular files recursively (32 levels, 120,000
  files maximum), rejects symbolic links and skips empty Text and Chat
  files. It returns `{now_ms,dataset}`. An external entry has `external:true` and
  `stored_bytes` counts the original files at registration. Removing the
  entry leaves those files untouched. Only allow trusted users to access
  WebUI. Anyone with access can register folders readable by the server
  and see their paths, class names and sizes.
- Image folders have one subfolder per class with at least two PNG, JPEG
  or BMP pictures each. The server stores the path in `source.address`
  with `source.kind="server"`. The server checks dimensions at registration
  using the upload limits of 32 MiB, 4,096 pixels per side and 4,194,304
  pixels per picture. It refuses empty image files in class folders and
  leaves the original files unchanged. Before using
  a dataset, the server checks the class names, split counts and a fingerprint
  of the relative paths, dimensions, file sizes and modification times.
  It uses the saved seed to split the sorted filenames in memory. Keep the
  files unchanged, including during training, transforms and checks.
  Use the existing `/api/datasets` routes to list and remove these entries.
  Client image uploads still use those routes.
- Text and Chat accept TXT, JSON, JSONL, NDJSON, Parquet, CSV, MD, TSV,
  ZIP and GZ. The server keeps their bytes without parsing the contents.
  For a client folder, POST `{"name":"Example","kind":"text","files":[{"name":"sample.txt","size":12}]}`
  to `/api/dataset-imports` (manifest up to 1 MiB, positive sizes).
  The response includes `upload.id` and `upload.chunk_bytes` (8 MiB).
  An optional `upload_id` chooses the id: 36 characters of a-z, 0-9 and `-`.
  The same `upload_id` while that upload is receiving gives the same reply and
  changes nothing, so a client that lost the reply can send the request again
  or cancel the upload. The id of a finished upload is 409 `upload_id_taken`.
  POST the file bytes in manifest order as `application/octet-stream` to
  `/api/dataset-imports/<id>?index=0&offset=0`, with zero-based file index
  and byte offset within that file. The server returns `received:true`
  until the last byte, then `dataset`. The server stores files by index
  and extension under `<data>/imported-datasets/<id>/`. One upload at a
  time: another one is 409 `upload_in_progress`, and the error object adds
  `"upload":{"id":"...","name":"Example","idle_seconds":720}`, the active upload
  and the seconds since its client last sent data or asked for its position.
  The server drops unfinished uploads on restart or after one idle
  hour at the next request.
- `GET /api/dataset-imports/<id>` tells where to continue an upload:
  `{"now_ms":...,"upload":{"id":"...","state":"receiving","index":0,"offset":8388608,"chunk_bytes":8388608}}`.
  The query also restarts the idle hour. For the last finished upload it
  returns `upload` with `state:"finished"` and `dataset`, until a restart or
  until the dataset is removed. A chunk sent again for that upload returns
  `dataset` too. Any other id is 404 `upload_unknown`.
- A chunk at another position is 409 `upload_position` and changes nothing.
  After a failed write the server keeps the upload at the position before
  that chunk. A failure while the server saves the complete upload ends it.
- `DELETE /api/dataset-imports/<id>?unfinished=1` cancels only an upload that
  is still receiving. It is 409 `upload_finished` for the last finished
  upload and 404 `upload_unknown` for any other id, and removes nothing then.
- `GET /api/dataset-imports` returns `{now_ms,datasets}` for imported Text
  and Chat. Fields include `id,name,kind,source,external,stored_bytes,file_count,added_ms`
  and `path` for server references. A plain `DELETE /api/dataset-imports/<id>`
  cancels the upload or removes the saved entry and any uploaded files.


### Dataset catalogue

**Public Hub imports.** POST `/api/dataset-hub/look-up` with
`{"dataset":"owner/name"}` or the dataset URL. Pass optional `config` to
choose a different configuration. The server honors a viewer URL’s config
unless the request supplies one. Otherwise it selects the card’s marked
default, a config named `default`, or the first config, in that order.
The server rejects URLs that specify a revision other than `main` or the
current commit. The response includes `now_ms` and
`dataset` with `repo`, `revision`, `configs`, selected `config`, suggested
`kind` (`image`, `text`, `chat`, or empty when unknown), `file_count` and
`download_bytes`. The latter two describe original data files, independently
of the image importer's per-class limits. The client can use `catalogue_id`
when present to offer the corresponding catalogue entry. The server checks
card features, viewer metadata and optionally the first training row.
Let the user correct the suggestion or choose a missing type.

For images, use the existing `/api/hub-datasets/look-up` and download routes.
For Text or Chat, POST `/api/dataset-hub/download` with `dataset` (the repo),
`config`, `revision`, `name` and `kind`. The server checks the revision,
submits a cancellable `dataset_download` job and returns `job` and `now_ms`.
The job stores the original bytes with numbered filenames and returns
`result.import_id`. List and remove these imports via `/api/dataset-imports`.
The server uses card configurations and exact or single-wildcard file
patterns relative to the selected configuration’s `data_dir`. A single
`*` matches within one directory. Supported extensions are txt, parquet,
jsonl, json, csv, zip,
gz and zst. A zero file count disables Text and Chat downloads.
The server accepts letters and digits in ASCII, dots, underscores, hyphens
and slashes in repository file paths.

`GET /api/dataset-catalogue` returns `now_ms` and `entries`. Each entry has
`id`, `name`, `kind` (`image`, `text`, or `chat`) and `repo` (Hugging Face
owner/name). For an image suggestion, pass `repo` to the existing
`/api/hub-datasets/look-up` and download routes. List the user's actual
image datasets through `GET /api/datasets`, including uploads and subsets.

Text and chat entries also have a pinned Hub `revision`, `download_bytes`,
`job_id` (zero when idle), and `stored_bytes` only when on the server.
`partial_bytes` appears only when the dataset is not on the server, no
download runs, and the next download can reuse that many bytes.
The server keeps the original ZIP, Parquet or JSONL files under
`<data>/corpora/<id>/`. The two SmolTalk entries include train and test
files. SmolTalk uses the all configuration. The server does no extraction
or tokenization.

- `POST /api/dataset-catalogue/<id>/download` with `{}` returns `job` and
  `now_ms`. The server reuses a queued or running download for that id.
  The download lane runs a `dataset_download` job. Cancel through
  `POST /api/jobs/<job_id>/cancel`. The server checks the total size before
  renaming the partial folder `<data>/corpora/<id>.<revision>.partial/`. That
  folder stays after a cancellation, a failure or a restart. The next download
  keeps its finished files and continues the unfinished one when Hugging Face
  allows it. When the sizes do not match the catalogue, the job fails and
  deletes the folder. At start the server deletes partial folders of other
  revisions and of installed datasets. Success returns `result.catalogue_id`
  in the job.
- `DELETE /api/dataset-catalogue/<id>` removes the dataset folder and the
  partial folder and returns
  `deleted: true` and `now_ms`. The server refuses deletion during download
  and download of an installed entry with HTTP 409. A linked folder answers
  409 `dataset_linked`.
- `DELETE /api/dataset-catalogue/<id>/partial` removes only the partial folder
  and returns `deleted: true` and `now_ms`, also when there is none. During a
  download it answers 409 `dataset_busy`. Once the dataset is on the server it
  answers 409 `dataset_present` and deletes nothing.

These routes accept only catalogue text and chat ids; others answer 404
`dataset_unknown`. A folder that cannot be deleted answers 500
`dataset_delete_failed`.

### Image classification datasets

An **image classification dataset** is a set of pictures sorted into categories, kept by the server
for training an image classifier. The page calls a category a **class**; the
code and this document say **category** (`categories` in JSON), so it is never
read as a Pascal class. Client uploads, Hugging Face imports and transformed
copies use the same on-disk layout. External server folders keep their original layout.
WebUI stores only their registration record. Code: `server/uwebuidatasets.pas`
(`TWebUIDatasetStore`, `TWebUIDatasetsFeature`).

**On disk** (`<data>/datasets/<id>/`; `<data>` is `--data-dir`, as for
`outputs/` and `uploads/`):

| Path | Holds |
| --- | --- |
| `dataset.json` | The record (below), written as `.tmp` and renamed |
| `training/<nnn>/<pppppp>.png` | The training pictures of the category at position `<nnn>` (`000` first) |
| `held-out/<nnn>/<pppppp>.png` | The pictures training never sees, for the held-out accuracy |
| `removed.png` | Only during a removal: the removed picture, until the record no longer counts it |
| `added.png` | Only while a ready dataset gets a picture: the new picture, until it has its place |

Every folder and file name is made by the server: `<id>` is a time id
(`NewWebUITimeId`), `<nnn>` the category's position in three digits and
`<pppppp>` a picture number in six digits. A category name is data in the
record only and never reaches a path. `TWebUIDatasetStore.ListPictures`
checks the numbered folders and file names, counts in each split, byte
total and dimensions. Each folder number is the index in `categories`.
The server writes 8-bit RGB PNGs and drops alpha. Folder uploads keep
their original dimensions by default. Hub imports keep the resolution
of the dataset viewer's version of the picture, which can differ from
the original repository file.

Record:

```json
{"version": 1, "id": "20261215-120501-123", "name": "Leaves", "state": "ready",
 "source": {"kind": "folder", "address": ""},
 "added_ms": 1797300301000, "finished_ms": 1797300399000, "split_seed": 1234567,
 "stored_bytes": 1123456,
 "resolution": {"kind": "uniform", "width": 64, "height": 48,
                "min_width": 64, "max_width": 64, "min_height": 48, "max_height": 48,
                "landscape": 150, "portrait": 0, "square": 0},
 "categories": [{"name": "healthy", "training": 90, "held_out": 10, "last_number": 100},
                {"name": "sick", "training": 45, "held_out": 5, "last_number": 50}],
 "left_out": [{"name": "unsure", "pictures": 1, "reason": "too_few_pictures"}],
 "revision": 0}
```

`revision` counts the pictures added, moved or removed since the finish; an older
record without it has 0. `last_number` is the largest picture number the
category ever used, so the server never gives a number to a second picture.
Without it, the server takes the largest number in both part folders.

**A change of one picture** runs in four steps, so that a stopped server
loses no picture:

1. The server writes the old record plus `pending_change`: `{"from": 0,
   "to": 1, "part": "training", "file": "000012.png", "new_file":
   "000051.png"}`. `to` and `new_file` are null for a removal, `from` and
   `file` for an added picture, which the server first writes as `added.png`.
2. It renames the file (or `added.png`) to its new place, or to `removed.png`.
3. It writes the new record without `pending_change`.
4. It deletes `removed.png`.

At start-up the server settles a `pending_change`: when only the old file
exists it drops the change, when only the new file exists it completes the
change. It then deletes a leftover `removed.png` or `added.png`. With both
files or neither, or an added picture it cannot read, it changes no file, keeps the record and
refuses further changes with 409 `dataset_changed`. When step 3 fails, the
request succeeds, and the next change or the next start writes the record first.

`state` is `receiving` (pictures may be added), `ready` (finished; a
training, transform or check job may read it) or `broken` (a finish failed after it began to move
files, so the folders may not match the record: pictures and finish are
refused with 409 `dataset_broken`, "This dataset could not be finished, so it
cannot be used. Delete it, then send the pictures again."; delete works).
`left_out[].reason` is `too_few_pictures` or `no_training_pictures`. A dataset's `source.kind`
identifies a folder upload (`folder`), a registered folder (`server`), a Hub
import (`huggingface`, with the dataset name in `address`) or a transformed
copy (`transform`, with the source dataset id in `address`).
A job's other source fields (`SourceDetails` of
`CreateDataset`) are kept in `source` beside `kind` and `address`, in the
record and in every dataset reply; for `huggingface`: `config`, `column`,
`revision` (the commit the pictures came from), `training_split`,
`held_out_split` (null when the store made its own share),
`training_per_category`, `held_out_per_category` (a number, `"all"`, or null
without a test part) and `licence` (the Hub's tag, or null).

**Lifetime.** A ready dataset is kept until the user deletes it. The
exceptions are datasets nothing can use: a receiving dataset is deleted when
no request addressed it (a picture, accepted or refused, a get or a finish)
for `csWebUIDatasetIdleMs` (1 hour; checked by create and list), and at
start-up the server deletes the folders of receiving and broken datasets and
the time-id folders without a record (a create or delete that stopped half
way), and prints how many. A folder whose record cannot be read is left alone
and not listed (the start-up output says how many); folders of another name
and linked dataset folders are neither read nor deleted. When `datasets`
itself is a link, the store keeps nothing: the start-up output says so, and
create and list answer 500 `datasets_folder_linked` ("The datasets folder
<folder> is a link to another folder, so this program keeps no datasets there.
Replace the link with a folder, then start the program again."); the other
routes find no dataset (404).

**Limits** (software rules, the same on every machine):

| Constant | Value | Why |
| --- | --- | --- |
| `csWebUIMaxDatasets` | 20 | Datasets kept, receiving ones included: the list stays one screen, and with the byte limit it bounds the store |
| `csWebUIMinDatasetCategories` | 2 | A classifier needs two classes |
| `csWebUIMaxDatasetCategories` | 1,000 | Three-digit folder names; Tiny ImageNet has 200 |
| `csWebUIMaxDatasetPictures` | 120,000 | Maximum picture count, subject to the separate storage limit |
| `csWebUIMaxDatasetBytes` | 4 GiB | Total PNG bytes per dataset. One 2,048 × 2,048 RGB image takes 12 MiB before PNG compression. |
| `csWebUIMaxUploadSide`, `csWebUIMaxUploadPixels` | 4,096 and 4,194,304 | Maximum side and pixel count of an incoming picture |
| `csWebUIMaxDatasetPictureSide` | 1,024 | Largest explicit `max_side` value |
| `csWebUIMinDatasetPictureSide` | 16 | Smallest `max_side` a request may name |
| `csWebUIMaxDatasetNameChars`, `csWebUIMaxCategoryNameChars` | 80, 100 | Characters of a dataset name and of a class name |
| `csWebUIDatasetIdleMs` | 1 hour | A receiving dataset with no picture for this long is deleted |
| `csWebUIMaxUploadBytes` | 32 MiB | Body of one picture (the upload rule of `POST /api/uploads`) |

### `GET /api/datasets`

`{"now_ms": ..., "datasets": [dataset, ...], "limits": {"datasets_max": 20,
"categories_min": 2, "categories_max": 1000, "pictures_max": 120000,
"stored_bytes_max": 4294967296, "name_chars_max": 80,
"category_name_chars_max": 100, "picture_side_min": 16, "picture_side_max":
1024, "side_max": 4096, "pixels_max": 4194304, "upload_bytes_max": 33554432,
"idle_seconds_max": 3600}}`, newest first. The upload checks use `side_max`
and `pixels_max`. The two `picture_side_*` fields apply only to the optional
`max_side` parameter.
A dataset in the list:

```json
{"id": "20261215-120501-123", "name": "Leaves", "state": "ready",
 "source": {"kind": "folder", "address": null}, "added_ms": 1797300301000,
 "category_count": 2, "picture_count": 150, "external": false, "stored_bytes": 1123456,
 "resolution": {"kind": "uniform", "width": 64, "height": 48,
                "min_width": 64, "max_width": 64, "min_height": 48, "max_height": 48,
                "landscape": 150, "portrait": 0, "square": 0},
 "in_use": false, "revision": 0, "finished_ms": 1797300399000, "split_seed": 1234567,
 "left_out": [{"name": "unsure", "pictures": 1, "reason": "too_few_pictures"}]}
```

`in_use` is true while a training job, transform job, check job or transform preview
reserves the dataset. While receiving, `finished_ms` and `split_seed` are
`null`. The list excludes unfinished transform copies, which count toward
`datasets_max`.

Every image dataset summary and detail includes `resolution`. The server
counts successful writes across training and held-out pictures. Finish
excludes all pictures in `left_out`. Dimensions use pixels.

| `resolution.kind` | `width`, `height` | Width and height ranges and orientation counts |
|---|---|---|
| `uniform` | Common width and height | Each minimum equals its maximum |
| `mixed` | Both `null` | Independent `min_width`, `max_width`, `min_height` and `max_height` |
| `unknown` | Both `null` | All zero when empty, broken or unavailable |

`landscape`, `portrait` and `square` count pictures with width greater than,
less than or equal to height respectively. The server stores the summary in
`dataset.json` for new datasets. For older ready records it reads the PNG
headers or rescans the referenced server folder at startup, then keeps the
summary in memory. List and detail requests reuse that summary. If a legacy
scan fails, the server keeps the dataset and reports `unknown`. After you
restore the missing or damaged files, restart the server to scan them again.

### `POST /api/datasets`

Body `{"name": "Leaves", "categories": ["healthy", "sick", ...]}` (the class
names in the order the page shows them). The server trims each name and
answers `{"now_ms": ..., "dataset": dataset}` with `"categories": [{"name",
"folder": "000", "training": 0, "held_out": 0}, ...]`; the dataset is
`receiving`. Class names are compared after trimming, case-sensitively
("Cat" and "cat" are two classes).

| Status, `error.code` | When | Sentence |
| --- | --- | --- |
| 400 `unknown_field` | Another field | `"path" is not a field of this request. Leave it out.` |
| 400 `dataset_name_invalid` | No name, empty after trimming, over 80 characters, a control character, a text-direction mark, not UTF-8 | "The dataset name must have 1 to 80 characters, with no line breaks, control characters or text-direction marks. Type another name." (no name: "The request named no dataset. Type a name for the dataset, then try again.") |
| 400 `categories_invalid` | `categories` is not an array of strings | `"categories" must be a list of class names. Reload the page, then try again.` |
| 400 `too_few_categories` | Fewer than 2 | "A classifier needs at least 2 classes, and this dataset names 1. Choose a folder with a subfolder for each class." |
| 400 `too_many_categories` | More than 1,000 (refused before the items are read) | "This dataset names 1,001 classes; this program takes at most 1,000. Choose a folder with fewer subfolders." |
| 400 `category_name_invalid` | The same rule as the dataset name, 100 characters | "The name of class 3 must have 1 to 100 characters, with no line breaks, control characters or text-direction marks. Rename that folder, then choose it again." |
| 400 `category_name_repeated` | Two names equal after trimming | "The class name "cat" appears twice. Give each class its own name, then choose the folder again." |
| 409 `too_many_datasets` | 20 datasets kept | "This program keeps at most 20 datasets, and there are 20. Delete a dataset you no longer need, then try again." |
| 500 `dataset_not_saved` | The folder or record could not be written | "The dataset could not be saved in <folder>. Free some disk space or check the folder's rights, then try again." |

### `POST /api/datasets/pictures/<id>/<category>[?max_side=N | ?add=PART]`

Adds one picture to the category at position `<category>` (decimal, from 0)
of a receiving dataset, or with `add` of a ready one (below). The body is the raw bytes of an image file, with the
body rule of `POST /api/uploads` (`UploadBodyRule`: `application/octet-stream`
or `image/...`, a `Content-Length`, at most 32 MiB, within 120 s, one picture
received at a time; this route has its own body slot, so a chat upload never
waits for it). The server decodes it with `DecodeUploadedImage` (the checks of
[`SECURITY.md`](SECURITY.md#uploaded-images)) and writes its own PNG as
`training/<nnn>/<next number>.png`. The Datasets page sends pictures upright
at their original resolution. The server keeps both dimensions by default.
For legacy clients, an explicit `max_side` (16 to 1024) shrinks larger
pictures proportionally with `ResizeImagePIL` (bilinear, PIL's rounding).
The upload limits apply before resizing. The server refuses an unknown,
ready or broken dataset before decoding the picture.

Reply `{"now_ms": ..., "picture": {"category": 0, "width": 256, "height": 192,
"format": "jpeg", "category_pictures": 17}}`: the stored size, the format of
the file as it was sent, and the category's pictures so far.

**With `add`** the server adds the picture to a ready dataset, in the steps of
a [change of one picture](#image-classification-datasets):

- `add` is `training`, `held-out` or `auto`. `auto` holds the picture out when
  the class, with this picture, has fewer held-out pictures than a finish would
  hold out of so many (about 1 in 10); otherwise it goes to training.
- When all pictures of the dataset have one size, the server crops the centre
  to that shape and resizes it to that size (bilinear). Otherwise it keeps the
  picture's own size.
- `picture` also has `part`, `file` (the new name) and `was_fitted` (true when
  the size was changed). `category_pictures` counts the class in that part.
  The reply also has `dataset`, the whole dataset with `categories` and the new
  `revision`.
- It refuses like [a move or a removal](#post-apidatasetsidpicturesmove-post-apidatasetsidpicturesremove):
  `dataset_not_ready`, `dataset_broken`, `dataset_pictures_external`,
  `dataset_in_use`, `dataset_busy` and `dataset_changed` (all 409; the last also
  when the picture sizes of the dataset are unknown).

| Status, `error.code` | When | Sentence |
| --- | --- | --- |
| 400 `upload_empty`, `not_an_image`, `image_format_not_accepted`, `image_damaged`, `too_many_pixels` | As `POST /api/uploads` | As there |
| 400 `max_side_invalid` | `max_side` not a whole number from 16 to 1024 | `"max_side" must be a whole number from 16 to 1024. Reload the page, then send the pictures again.` |
| 400 `add_invalid` | `add` is another value, or sent with `max_side` | `"add" must be "auto", "training" or "held-out", without "max_side". Reload the page, then try again.` |
| 400 `category_unknown` | No category at that position | "This dataset has no class number 5. Reload the page, then send the pictures again." |
| 404 | `<id>` not of the time-id shape, or `<category>` not 1 to 4 digits | "No such address: ..." |
| 404 `dataset_not_found` | No such dataset (deleted, or removed as idle or at start-up) | "There is no such dataset: it was deleted, or it was left unfinished. Reload the page to see the current list." |
| 409 `dataset_not_receiving` | Without `add`: the dataset is ready, or being finished | "This dataset is finished, so no picture can be added to it. Make a new dataset for more pictures." |
| 409 `dataset_broken` | A finish failed | As under the record above |
| 409 `dataset_full` | 120,000 pictures, or 4 GiB stored (pictures being written count with the most their PNG can take) | "This dataset holds 120,000 pictures, the most this program keeps in one dataset. Finish it with these pictures, or choose a folder with fewer." / "The pictures of this dataset take 4 GB, the most this program keeps for one dataset. Finish it with these pictures, or send smaller pictures." With `add` both end with "Remove pictures you do not need, then try again.", and a class that used number 999999 is full too |
| 411, 413, 415, 408, 429 | The body rule | As `POST /api/uploads`, with "image" |
| 500 `picture_not_saved` | The PNG or, with `add`, the record could not be written | "The picture could not be saved in <folder>. Free some disk space or check the folder's rights, then send it again." |

### `POST /api/datasets/<id>/finish`

Body `{}`. The server counts the pictures of each category on disk (this
changes nothing), then:

1. A category is **left out** when it has fewer than 2 pictures
   (`too_few_pictures`) or no training picture (`no_training_pictures`, only
   possible for a server job that wrote held-out pictures itself): its folders
   are deleted, and it is named in `left_out` with its picture count and
   reason. The page shows it as "left out" with the reason.
2. If fewer than 2 categories remain, the finish is refused and nothing
   changes (the dataset stays receiving: the page may send more pictures and
   finish again).
3. Each remaining category without held-out pictures has `n` >= 2 training
   pictures and moves `max(1, min(n - 1, (n + 5) div 10))` of them to
   `held-out/<nnn>/` (integer division, halves rounded up: n = 25 moves 3,
   n = 15 moves 2, n = 2 moves 1), so at least 1 is held out and at least 1
   stays for training. The pictures are taken in the order
   `ShuffledPositions(n, seed xor position)` gives over the sorted file names
   (Fisher-Yates over `SplitMix64` of `neural/neuraldecode.pas`), so a seed
   always picks the same files. A category that has held-out pictures already
   keeps both parts as they are (it has at least 1 of each).
4. The remaining categories are renumbered `000`, `001`, ... in their order,
   so `categories` and the folders stay in step.
5. The server checks that each part holds exactly the folders `000` to the
   last kept position, each with exactly its counted pictures and nothing
   else; only then does it write the record as `ready`.

A failure in steps 3 to 5 (a move, a deletion, the check, or the record)
leaves the dataset `broken`: the folders may be half renumbered, so it can
never become ready, and the next start deletes it. A server stopped in the
middle leaves a receiving record, so the next start deletes that dataset too.

The seed comes from the system's random source (`CreateGUID`) and is kept in
the record as `split_seed`. Reply `{"now_ms": ..., "dataset": dataset}` with
`categories` and `left_out`; the dataset is `ready`.

| Status, `error.code` | When | Sentence |
| --- | --- | --- |
| 400 `unknown_field` | Any field | `"seed" is not a field of this request. Leave it out.` |
| 400 `too_few_categories` | Fewer than 2 categories can be kept | "Only 1 class has 2 or more pictures; a classifier needs at least 2 such classes. Add pictures, then finish the dataset again." ("No class has ..." when none) |
| 404 `dataset_not_found` | No such dataset | As above |
| 409 `dataset_not_receiving` | Finished already | "This dataset is finished already. Reload the page to see it in the list." |
| 409 `dataset_broken` | An earlier finish failed | As under the record above |
| 409 `dataset_busy` | A picture is being written | "A picture is being saved into this dataset. Wait until it has arrived, then finish the dataset again." |
| 500 `dataset_not_saved` | A failure in steps 3 to 5; the dataset is now broken | "The pictures of this dataset could not be arranged in <folder>, so it cannot be used. Delete it, check the free disk space and the folder's rights, then send the pictures again." (a record that cannot be written: "The dataset could not be saved in <folder>. Free some disk space or check the folder's rights.") |

### `GET /api/datasets/<id>`, `DELETE /api/datasets/<id>`

`GET` answers `{"now_ms": ..., "dataset": dataset}` with `categories`; 404
`dataset_not_found` when there is none. A path with a segment after `<id>` is
404, except `POST .../finish`, `POST .../transform`, `POST .../pictures/move`,
`POST .../pictures/remove` and `GET .../pictures/...`. `DELETE` deletes the record first, then
the folder (a folder left without a record is deleted at the next start), and
answers 200 `{"now_ms": ..., "id": "<id>", "deleted": true}`; `"deleted":
false` when there is no such dataset. A receiving dataset may be deleted
(the page's Stop).

| Status, `error.code` | When | Sentence |
| --- | --- | --- |
| 409 `dataset_in_use` | A transform preview or a queued or running training, transform or check job has reserved the dataset | "A running or queued job uses this dataset. Wait for the job to finish or cancel it, then delete the dataset." |
| 409 `dataset_busy` | A picture is being written, or a finish is moving files | "Pictures are being saved into this dataset. Wait a moment, then delete it again." |
| 409 `dataset_busy` | A picture is being added, moved or removed | "A picture of this dataset is being added, moved or removed. Wait a moment, then try again." |

### `GET /api/datasets/<id>/pictures/<class>/<part>[?from=N&count=N]`

The sorted file names of one class and part of a ready dataset. `from`
(default 0) is the first position, `count` (1 to 100, default 100) the most
names in the answer:

```json
{"now_ms": 1797300400000, "revision": 0, "total": 90, "files": ["000001.png", "000003.png"]}
```

`total` counts all files of the class and part. The refusals are those of the
picture address below, and 400 `range_invalid` for another `from` or `count`.

### `POST /api/datasets/<id>/pictures/move`, `POST /api/datasets/<id>/pictures/remove`

Moves one picture to another class in the same part, or removes it for good.
The request is `{"class": 0, "part": "training", "file": "000012.png", "to":
1}`; a removal takes no `to`. `class` and `to` are indexes in `categories`.
The server gives a moved picture a new number. The answer:

```json
{"now_ms": 1797300400000, "dataset": {"id": "...", "revision": 1},
 "picture": {"class": 1, "part": "training", "file": "000051.png"}}
```

`dataset` is the whole dataset with `categories`; `picture` is null after a
removal. To undo a move, move the returned `file` back. A refused request
changes no file:

| Status, `error.code` | When |
| --- | --- |
| 400 `unknown_field`, `part_invalid`, `file_invalid` | Another field or part, or a `file` that is not a six-digit PNG name |
| 404 `dataset_not_found` | There is no such dataset |
| 409 `dataset_not_ready`, `dataset_broken` | The dataset is receiving, or a finish failed |
| 409 `dataset_pictures_external` | The dataset is a registered server folder; the server does not change original pictures |
| 409 `dataset_in_use` | A job or a transform preview has reserved the dataset |
| 409 `dataset_busy` | Another picture is being added, moved or removed |
| 400 `category_unknown` | `class` or `to` is not a class index, or both are the same |
| 409 `dataset_changed` | The class has no such picture any more, its folders do not match the record, or an earlier change is unsettled |
| 409 `last_picture` | The class would have no picture left in that part |
| 409 `dataset_full` | The target class has used number 999999 |
| 500 `dataset_not_saved` | The record or the file could not be written |

While a change runs, no job can reserve the dataset. A removal from a dataset
of mixed sizes reads the sizes of all other pictures first; 400
`dataset_picture_invalid` names one that cannot be read.

### `GET /api/datasets/<id>/pictures/<class>/<part>/<position>`

Sends one stored picture of a ready dataset as `image/png`, at its stored
size. `<class>` is the index in `categories`, `<part>` is `training` or
`held-out`, and `<position>` is the place in the sorted files of that class
and part. Both numbers are decimal and start at 0; the counts in `categories`
give the range. File numbers can have gaps, so a position is not a file number.
With the optional query field `file`, such as the `file` of a
[check's](#post-apiclassifier-check) wrong picture, the server sends that file
of the class and part and ignores the position.
Another address shape is 404. The request does not reserve the dataset.

| Status, `error.code` | When |
| --- | --- |
| 404 `dataset_not_found` | There is no such dataset |
| 404 `picture_not_found` | The class, or without `file` the position, is beyond the counts, or the file cannot be opened |
| 409 `dataset_not_ready`, `dataset_broken` | The dataset is receiving, or a finish failed |
| 409 `dataset_pictures_external` | The dataset is a registered server folder |
| 409 `dataset_changed` | A folder or the picture is a link, or the class has no `file`. Without `file` also: the class folder has another number of files or a file with another name |
| 409 `dataset_busy` | The same while a picture is being added, moved or removed |

### `POST /api/datasets/<id>/transform`

Use a ready image dataset with known dimensions, including a mixed dataset
or a registered server folder. The server applies `aspect` first and `size`
second to each picture. Both default to `keep`. Change at least one.
Omit unused fields. The server rejects unknown fields, nulls and options
that do not apply to the selected operation.

| Field | Choices |
| --- | --- |
| `aspect` | `keep`, `center_crop` (center square with the shorter side), `make_square` (center on a square with the longer side) |
| `padding` | Only for `make_square`. Use `black` (default, 0) or `gray` (127) in each RGB channel. |
| `size` | `keep`, `resize` (exact dimensions, may stretch), `model_2x` (double both sides after the first step) |
| `width`, `height`, `filter` | For `resize`, supply both dimensions in pixels. Choose `nearest`, `bilinear` (default), `bicubic` or `lanczos`. |
| `model` | Optional local Image Enlarge checkpoint id for `model_2x`. Omit for the server default. |

Every stage must fit 1–4,096 pixels per side and 4,194,304 pixels total.
This includes the square and the resize buffer at the new width and
previous height. Invalid operations return 400 `invalid_transform`.
Unknown source dimensions return 409 `dataset_unavailable`.

**Preview** with `dry_run: true`. The server reserves the source while it
scans both splits. It returns 400 `transform_size_invalid` if any picture
would exceed the limits. It writes no dataset and loads no model. The
preview can omit `name`.

```json
{"dry_run":true,"aspect":"make_square","padding":"gray",
 "size":"resize","width":96,"height":96,"filter":"lanczos"}
```

The 200 response contains `now_ms` and `plan`. The plan includes `source_id`,
`source_name`, `name`, `picture_count`, `category_count`, output `resolution`,
`settings` with defaults, and `checkpoint` (`{id,name}` or null). Check
`resolution.kind` before training. A crop, padding or 2× enlargement alone
can leave mixed sizes.

- `estimated_bytes` estimates total RGB storage before PNG compression.
  `stored_bytes_max` limits the actual copy to 4 GiB, including the space
  the store reserves for the next PNG.
- `free_bytes` gives available disk space or null when unknown.
  `min_free_bytes` covers the largest single PNG and leaves over 16 MiB
  free. The job checks space at startup and before each write. A successful
  preview reserves no disk space.

**Create** with the same settings, a valid dataset `name` and `dry_run`
omitted or false. The 200 response contains `now_ms` and a `job` of kind
`dataset_transform` on the compute lane. The job reserves the source from
submission until it ends. Poll `GET /api/jobs/<id>` for progress, including
tiles during model enlargement. The job's `result` contains `name`,
`source_id`, `settings`, `checkpoint`, `backend` (null until selected),
`pictures_planned`, `pictures_saved`, `error_code` and `dataset` (null until
success, then the new dataset with categories).

The server checks requested dimensions and uniform source sizes before
queuing the job. For mixed sizes, the job checks each picture when it
starts. A job can therefore fail with `result.error_code` set to
`transform_size_invalid` after the request returns 200. Other failures
include `disk_full`, `dataset_full` and `dataset_changed`.

The job writes a separate RGB PNG dataset with the same ordered classes,
picture membership in each split and split seed. The copy's `source`
records `kind: "transform"`, `address`, `source_id`, `source_name`, `settings`
and the actual `backend`. Ordinary transforms use the CPU. The 2× model uses
OpenCL when enabled and available, otherwise the CPU.

`POST /api/jobs/<id>/cancel` cancels a queued job or requests a stop during
processing. The job checks between pictures and model tiles. Just before
finishing the copy it honors pending cancellation. Later requests return
409. On failure or cancellation the job removes the copy and leaves the
source intact.

### Hugging Face datasets: `POST /api/hub-datasets/look-up`, `POST /api/hub-datasets/download`

A public image dataset on Hugging Face becomes a dataset of the store, read
through Hugging Face's dataset viewer (`https://datasets-server.huggingface.co`;
task C0 in `tasklist.md` found the routes; no Parquet reader). Code:
`server/uwebuihubdatasets.pas` (`TWebUIHubDatasetsFeature`,
`LookUpHubDataset`, `TWebUIHubDatasetDownloadJob`). Every request is
anonymous (no token, also when `HF_TOKEN` is set) and goes only to the two
places of [`SECURITY.md`](SECURITY.md#hugging-face-datasets).

**Look-up.** Body `{"dataset": "<name or address>", "config": "<config>"}`
(`config` optional). The name is read by the model parser's shared code
(`ParseHubAddress`, kind dataset): `owner/name`,
`huggingface.co/datasets/owner/name` (also `hf.co`, `www.`, `http://`, with
`?...` and `#...` dropped), `.../viewer/<config>[/<split>]` (the config is
taken, the split ignored) and `.../tree/<rev>` (accepted only when `<rev>` is
`main` or the commit the viewer serves). The server then asks, in this order:
`/is-valid` (viewer and filter must be true), `huggingface.co/api/datasets/<D>`
(the Hub's spelling of the name and `cardData.license`; a failure leaves
them as typed and the licence unknown), `/splits` (configs and splits; its
`x-revision` header pins the revision), `/info?config=` (columns),
`/rows?...&length=1` of the train split (the viewer pages the rows and the
picture link is on the viewer's host) and `/statistics` of each part's split
(per-class counts; a failure leaves the counts null). Every viewer answer
after `/splits` must carry the same `x-revision`. A look-up makes 7 requests (a
renamed dataset: 2, `/is-valid` and the Hub's redirect; it is cut at 16 and
16 MiB) over one kept connection per host, holds no lock while it waits; 2
run at a time (429 `hub_busy`).
Nothing is stored.

The reply contains `now_ms` and `dataset`. This example shows the
`dataset` object with an abbreviated `categories` list.

```jsonc
{"dataset": "uoft-cs/cifar10", "revision": "<commit SHA>",
 "licence_tag": "unknown", "licence": "Licence on Hugging Face: unknown.",
 "configs": ["plain_text"], "config": "plain_text", "image_column": "img",
 "parts": {"training": "train", "held_out": "test"},
 "columns": [{"name": "label", "category_count": 10,
   "categories": [{"name": "airplane", "training": 5000, "held_out": 1000} /* 9 more */],
   "training_pictures": 50000, "held_out_pictures": 10000}],
 "column": "label", "choices": [], "suggested_name": "cifar10",
 "defaults": {"training_per_category": 500, "held_out_per_category": 100},
 "pictures_max": 120000, "rows_per_page": 100, "seconds_per_picture": 0.01,
 "seconds_per_rows_page": 0.8, "seconds_per_filter_page": 5.0}
```

| Field | Holds |
| --- | --- |
| `dataset`, `revision` | The name as the Hub spells it; the commit every page of a download must carry |
| `licence_tag`, `licence` | As for models (`HubLicenceTag`, `AddedLicenceText`): shown, not judged; `licence_tag` null when none is stated |
| `configs`, `config` | All configs; `config` null while the user must choose one (several configs and none named): then `choices` is `["config"]` and `columns` is empty; ask again with `config` |
| `image_column` | The one column of type Image |
| `parts` | The split of each part: `training` is `train`; `held_out` is `test`, else `validation`, else `valid`, else null (the store's own share: `finish` moves about 1 picture in 10, as for a folder) |
| `columns` | Each ClassLabel column with 2 to 1,000 names whose name has only letters, digits, `.`, `_`, `-` (at most 64): the class names as the store will keep them (`DatasetCategoryNames`: trimmed, cut to 100 characters, a name the store's rule refuses becomes `class <n>`, a repeated one gets ` (2)`), the pictures per class and part (null when not counted), the part totals |
| `column`, `choices` | `column` is the only column, else null and `choices` is `["column"]` |
| `suggested_name` | The name part of `dataset`, cut to the store's 80 characters; the download's default name |
| `defaults`, `pictures_max` | The pictures per class the page offers first, and the store's limit on the total |
| `rows_per_page`, `seconds_per_picture`, `seconds_per_rows_page`, `seconds_per_filter_page` | Before submission the dialog estimates pictures × `seconds_per_picture` plus the sum over parts of ceil(the part's pictures / `rows_per_page`) × `seconds_per_rows_page`. It omits image size, PNG writing time, extra `/filter` pages and retries. The defaults come from earlier single-connection runs (0.008–0.010 s per picture, 0.55–0.80 s per `/rows` page on a Colab CPU VM) and an estimate of 5–9 s per `/filter` page without connection reuse. Parallel picture requests can finish faster than this estimate. |

Refusals (`error.code`; sentences shown as the page shows them):

| Status, code | When | Sentence |
| --- | --- | --- |
| 400 `invalid_dataset` | The name cannot be read, a model or Space address | The parser's sentence, e.g. "This address is a model, not a dataset. Paste the address of a dataset page; it looks like huggingface.co/datasets/owner/name." |
| 400 `revision_not_current` | `/tree/<rev>` other than `main` or the served commit | "This program reads <D> only at its current revision (<12 digits>), the one Hugging Face shows as rows. Remove /tree/<rev> from the address, then look it up again." |
| 400 `config_unknown` | `config` is not one of the dataset's | `"<c>" is not a config of <D>. Choose one of: a, b.` |
| 404 `dataset_not_found` | The viewer answers 401 or 404 (missing, private and gated cannot be told apart) | "<D> was not found, or it is private or gated; this program reads only public datasets without a token." |
| 404 `dataset_renamed` | The viewer's 404 says "renamed" | "<D> has been renamed on Hugging Face to <new>. Look up <new> instead." (the new name from the Location of the Hub's redirect of `/api/datasets/<D>`, not followed); without one: "... Look it up under its new name, as its page on huggingface.co shows it." |
| 422 `viewer_unavailable` | Viewer or filter off; a 501 or another 4xx with an `X-Error-Code` (a loading-script dataset: `ConfigNamesError`); no parts; no picture link | "Hugging Face cannot show <D> as rows (<reason>), so this program cannot read it." |
| 422 `rows_too_large` | `X-Error-Code: TooBigContentError` | "Hugging Face refuses to serve rows of <D> (its files are too large to page), so this program cannot read it." |
| 422 `dataset_partial` | `/info` says `partial` | "Hugging Face converted only part of <D>, so this program cannot read all of it." |
| 422 `no_train_split` | The config has no `train` split | "<D> (config <c>) has no train split, so this program does not know which pictures to train on." |
| 422 `no_picture_column` | No Image column, or several | "<D> has no picture column, so it cannot train a classifier." / "<D> has 2 picture columns; this program reads datasets with one." |
| 422 `no_category_column` | No ClassLabel column (a plain integer is not one), or only ones with other characters in their names | "<D> has no class column (a ClassLabel), so it cannot train a classifier." |
| 422 `category_count` | Every ClassLabel has fewer than 2 or more than 1,000 names | "The class column label of <D> has 1,001 classes; a classifier here needs 2 to 1,000." |
| 409 `dataset_changed` | Two viewer answers name different commits | "<D> changed on Hugging Face since the look-up; look it up again." |
| 502 `hub_unreachable`, `hub_error` | No answer, another status, an answer that is not JSON, nests too deep or passes 1 MB, no `x-revision`, a picture link on another host | As for models (`HubAnswerRefusalText`); the link: "Hugging Face gave <D> an address outside https://datasets-server.huggingface.co and huggingface.co/api/datasets/, so this program did not fetch it. Report the dataset to the program's authors." |
| 429 `hub_busy` | 2 look-ups run | "2 Hugging Face look-ups are running already. Wait until one has finished, then try again." |
| 400 `unknown_field`, `invalid_field` | Another field, or not a text | As elsewhere |

The class-name sentences say "class", the page's word (C0's draft said
"category column").

**Download.** Body:

```
{"dataset": "uoft-cs/cifar10", "config": "plain_text", "column": "label",
 "revision": "<the look-up's revision>", "training_per_category": 500,
 "held_out_per_category": 100, "name": "CIFAR-10"}
```

The server looks the dataset up again (never the page's word), so every
look-up refusal can come back here. `config` and `column` are needed only
when the look-up offered a choice. `revision`, when given, must equal the
commit of this new look-up, else 409 `dataset_changed`. Each
`..._per_category` is a whole number from 1 to 120,000 or `"all"`; absent:
500 and 100. `held_out_per_category` must be absent when the dataset has no
test part. `name` (default: `suggested_name`) follows the dataset name rule;
it is checked on the HTTP thread, the default too. The planned total is, per part, the sum over classes of
min(cap, the class's count) (the cap itself when not counted); it must be at
most 120,000 (`csWebUIMaxDatasetPictures`).

| Status, code | When | Sentence |
| --- | --- | --- |
| 400 `config_missing`, `column_missing`, `column_unknown` | A choice not made, or a column not offered | "<D> has several configs (a, b); choose one, then download again." / "<D> has several class columns (fine_label, coarse_label); choose one, then download again." |
| 400 `per_category_invalid` | Not `"all"` or 1 to 120,000; a held-out cap without a test part | `"training_per_category" must be "all" or a whole number from 1 to 120,000. Choose how many pictures of each class to take.` |
| 400 `counts_unknown` | `"all"` for a part without counts | "Hugging Face gives no picture counts for <D>, so "all" cannot be checked against the limit of 120,000 pictures. Choose a number of pictures per class." |
| 400 `too_many_pictures` | The planned total is above 120,000 | "This choice makes 140,200 pictures; a dataset holds at most 120,000. Choose fewer pictures per class." |
| 400 `dataset_name_invalid` | The dataset name rule | As `POST /api/datasets` |
| 422 `no_pictures` | The planned total is 0 | "Hugging Face counts no pictures in <D> (config <c>). Choose another config or dataset." |

Reply `{"now_ms", "job"}`: a job of kind `dataset_download` on the
**download lane** (as model downloads: it waits behind them and they behind
it; it never waits for the compute slot), titled "Download <name>" (the word
Download as for models: it is a download from the Hub). The task:

1. makes a receiving dataset (`CreateDataset`, source `huggingface`, the
   source fields above), so the store's limits (20 datasets) apply here;
2. for each part with a split, reads `/rows?dataset&config&split&offset&length=100`
   from the start of the split: every row carries its class, so these pages
   serve all classes at once; a row whose class already has its pictures is
   passed over. The initial sweep covers at most ceil(the part's planned
   pictures / 100) pages and stops early after two consecutive pages that
   supply no pictures. Refreshes can add page requests.
3. for each class still short, reads
   `/filter?dataset&config&split&where="<column>"=k&offset&length`, from the
   offset after the class's rows already seen, with `length` = the pictures
   still wanted + 5 (at most 100), until the class has them or its rows end.
   Within each part, the job ignores duplicate picture links across and
   within batches. It compares addresses without the query string, so a
   different signature alone does not make a new picture. Duplicates do
   not increase `pictures_skipped`.
4. every page must carry the pinned `x-revision`, else the task fails with
   "<D> changed on Hugging Face since the look-up; look it up again.";
5. fetches pictures in batches, with one worker per CPU thread the server
   detects at runtime, up to the number of planned pictures or one viewer
   page (100 rows), whichever is smaller. With one CPU thread the download
   lane fetches pictures itself. Each worker checks `row.<image column>.src`
   with `IsAllowedHubDatasetURL`, fetches up to 4 MiB over its own reusable
   connection and decodes the picture at the resolution the viewer supplies
   (`ReadDatasetPicture`). The job allows up to 16,777,216 pixels across
   active decodes and pictures waiting to save. If a batch would exceed
   this limit, the job keeps compressed replies and decodes them one at a
   time when saving those rows. The job refreshes a page older than 50
   minutes. On a picture's first 403 it requests the page
   again, checks the revision and resumes at that row. The remaining rows of
   that batch share the refresh. A 403 on any refreshed row fails the job.
6. saves each batch in row order with `AddPicture` into `training/` or
   `held-out/`. The job skips and counts a row without a link or valid class,
   a `/filter` row of another class or a picture the decoder refuses. It also
   skips and counts a picture above 4 MiB or answered 404, 410 or 5xx; later
   rows replace skipped pictures. Such failures in a row point to an outage or
   a broken dataset: at the fifth, a 404, 410 or picture above 4 MiB fails the
   job. A 5xx makes the job go back to the first of them on this page and ask
   again with 12 retries. The job fails if a picture of that batch is still
   answered 5xx and none arrives, or if five in a row fail again. Any other
   status fails the job at once. If
   pending pictures could fill a class, the job waits for them before deciding
   whether to fetch the next picture of that class.
7. finishes the dataset (`Finish`, seed from `CreateGUID`). Without a saved
   picture it fails instead with `no_pictures`: "This program found no picture
   in <D> that it could save. Choose another config or dataset."

Before each batch the job reports "Saving picture N of M" in `detail`.
`step` N is the next picture number, `step_count` M the planned total and
`fraction` the saved count divided by M. Progress can advance several
pictures at once. After a 429, a 500 or 502–504 or no answer the job reports
"Hugging Face is busy; trying again in S s" (`Retry-After` seconds when
given, else 2, 4, 8 s and so on; never more than 60 s). A picture answered 500
or 502–504 gets 4 retries; a page of rows, a 429 and no answer get 12, about
8 minutes in all.
`result`: `dataset` (`{id, name}` once made), `source` (`dataset`, `config`,
`column`, `revision`), `pictures_planned`, `pictures_saved`,
`pictures_skipped`, `kept` and its fields (below), `stopped`, `summary` ("Saved 50 pictures in 10 classes
from uoft-cs/cifar10. This program skipped 3 pictures that were missing, too
large or unreadable, or had no class."), `error_code` (null, or the refusal's code when the
task failed with one: `dataset_changed` means look it up again; `hub_error`,
`hub_unreachable`, `no_pictures`, a store code such as `dataset_full`), `seconds`,
`requests`, `retries`, `seconds_waited`, `rows_pages`, `filter_pages`,
`pictures_fetched`, `seconds_per_rows_page`, `seconds_per_filter_page` and
`seconds_per_picture`.

- `requests` includes retries and page refreshes. `retries` counts retry
  pauses. All readers respect the latest retry deadline. `seconds_waited`
  counts overlapping pauses once and excludes any time left after Stop.
- The job divides elapsed page time by the corresponding page count.
  `seconds_per_picture` divides elapsed batch time (including retries and
  deferred decoding) by `pictures_fetched`. This counts simultaneous
  work once and excludes page reads and store writes. A 403 and a new fetch
  of that row count separately. The job returns null for an average with no
  items. `seconds` measures elapsed job time, including store writes, up
  to completion or the start of failure cleanup.
- All workers share the limits of 2 × planned pictures + 2,000 requests and
  planned pictures × 1 MiB + 256 MiB of answers.

After Stop (`POST /api/jobs/<id>/cancel`) each reader checks for cancellation
before its next request and every 100 ms during a retry pause. The job waits
for requests already in progress. The job closes cancellation before `Finish`.

After Stop or a failure the job also calls `Finish`, with the pictures saved
so far; the state stays `cancelled` or `failed` and `error` stays the original
sentence. `Finish` needs 2 classes with 2 or more pictures; otherwise, or when
it fails, the job deletes the dataset. `summary` tells which: "Stopped; kept
412 of 2,000 pictures.", "<error> Kept 412 of 2,000 pictures.", "Stopped; the 3
pictures saved so far were deleted: a dataset needs 2 classes with 2 or more
pictures." When the server stops, the job deletes the dataset without
`Finish`; the next start removes one left by a server that exited mid-download.

`kept` is true when the job, in any final state, left a ready dataset
(`dataset.id`). Only then `result` also has:

| Field | Holds |
| --- | --- |
| `pictures_kept` | The pictures in the dataset, without those of missing classes |
| `missing_classes`, `missing_class_count` | `[{name, pictures}]`: the classes `Finish` left out and the pictures each had; at most 20 listed, and the full count |
| `incomplete_classes`, `incomplete_class_count` | `[{name, kept, planned}]`: the classes in the dataset with fewer pictures than planned, both parts together; at most 20 listed, and the full count |
| `held_out_complete` | Whether all planned held-out pictures arrived; true without a test part. If false, `Finish` moved training pictures to `held-out/` for each class without any |

## Classifier training

Trains an image classifier on a ready dataset ([Datasets](#datasets)) with a
ready-made network or one built by hand ([Networks built by
hand](#networks-built-by-hand)) and lists it as a model of task `classify`, family
`cai-image-classifier`. As in Datasets, the code and this document say
**category** where the page says class. Code: `server/uwebuiclassifiers.pas`
(`TWebUIClassifierTrainingFeature`, `TWebUIClassifierTrainingJob`).

**Input.** All training and held-out pictures must have the same width and
height. Rectangles are valid. Use [Transform](#post-apidatasetsidtransform)
to make a copy when sizes differ. `TWebUIDatasetStore.ListPictures` checks
both splits at job start. `TNeuralImageLoadingFit.StrictImageLoading` makes
an unreadable or wrong-sized picture fail the job. The fit encodes RGB as
`(v − 128) / 64` without cropping or resizing. Training can
flip pictures left to right (`flip`), convert about one in four to grey
(`grey`) and scale each colour channel around mid-grey by a random factor
from 1 − `colour_shift` to 1 + `colour_shift`.
The held-out pass uses each whole picture and, with `flip`, averages its
prediction with the mirrored picture's prediction.

**Ready-made network.** `ReadyMadeLayerSpecs` uses the layers of
`THistoricalNets.AddSimpleImageClassifier` at the dataset dimensions. It
starts with a 5 × 5 convolution of 64 features, max pooling and moving
standard normalization. Five 3 × 3 ReLU convolutions of 64 features follow,
with max pooling after the second and stride 2 in the fifth. Dropout 0.5,
max pooling, a fully connected layer with one output per category and
softmax complete the network.

### `GET /api/classifier-training`

The reply includes `now_ms`, `defaults`, `limits`, `optimizers`,
`staircase_epochs` (10) and `cpu_threads`. The top-level `input_width` and
`input_height` give the model size with `start_from`, the uniform dataset
size with `dataset` alone, or a 64 × 64 preview default with neither. The
server omits both for a mixed or unknown dataset without `start_from`.
For square inputs the server also includes `input_side` for older clients.

```json
{"defaults": {"optimizer": "adam", "learning_rate": 0.001, "epochs": 50,
   "batch_size": 64, "learning_rate_decay": 0.01, "l2_decay": 0.00001,
   "momentum": 0.9, "flip": true, "grey": false, "colour_shift": 0},
 "limits": {"learning_rate_min": 0.000001, "learning_rate_max": 1,
   "epochs_min": 1, "epochs_max": 500, "chain_epochs_max": 5000, "batch_size_min": 1,
   "batch_size_max": 1024, "learning_rate_decay_min": 0,
   "learning_rate_decay_max": 0.49, "l2_decay_min": 0, "l2_decay_max": 0.1,
   "momentum_min": 0, "momentum_max": 0.99, "colour_shift_min": 0,
   "colour_shift_max": 0.3},
 "optimizers": [{"id": "sgd", "name": "SGD", "learning_rate": 0.001, "uses_momentum": true},
   {"id": "adam", "name": "Adam", "learning_rate": 0.001, "uses_momentum": false},
   {"id": "adamw", "name": "AdamW", "learning_rate": 0.001, "uses_momentum": false},
   {"id": "lion", "name": "Lion", "learning_rate": 0.0001, "uses_momentum": false}]}
```

The defaults are those of `examples/SimplePlantLeafDisease` (learning rate
0.001, decay 0.01 every 10 epochs, momentum 0.9, L2 decay 0.00001, batch 64,
50 epochs), but the optimizer: Adam instead of the example's SGD. The
learning rate default belongs to the optimizer: Lion's step is ± the rate on
every weight, so it gets 0.0001; a request without `learning_rate` takes its
optimizer's. Only SGD uses `momentum` (the library's `Inertia`); the others
accept it and ignore it, and the record shows it as null. L2 decay applies to
every optimizer (`TNNet.ComputeL2Decay`); AdamW adds its own decoupled decay
(0.01). **The learning rate** of epoch e (counted from 0) is `learning_rate` ×
(1 − `learning_rate_decay`)^(10 × (e div 10)) with `staircase_epochs` 10
(`TNeuralFitBase.CheckLearningRate`): it stays for 10 epochs, then is
multiplied by (1 − decay)^10. The default 0.01 makes that × 0.904, a drop of
9.6% every 10 epochs (0.001, then 0.000904 from epoch 11, 0.000818 from epoch
21, ...). Large decays act fast: 0.1 gives × 0.35 every 10 epochs, 0.49 gives
× 0.0012, so after epoch 10 the rate is about a thousandth of the one chosen.
The library reads a decay of 0.5 to 1 as 1 − decay, hence the limit 0.49.
`cpu_threads` is `NeuralDefaultThreadCount`.

**Starting points.** Compatibility requires a ready dataset with exactly
the model's width, height and category names in the same order. You can
combine both query parameters.

- `?dataset=<id>` adds `starting_points`, the compatible trained classifiers
  newest first. Check `more_epochs_max` before offering to train a model
  further. A model at the epoch limit can appear with a value of 0.
  Each has `id`, `name`, `input_width`, `input_height`,
  `epochs_done`, `start_epoch` (the best epoch), `more_epochs_max`,
  `dataset_name` and optional `network`. An unknown id returns 404
  `dataset_not_found`. Mixed and unknown dimensions give an empty list.
  It also adds `reuse_points`, with the same fields: the trained classifiers
  of the dataset's dimensions whose layers it can reuse, whatever their
  classes and epoch count.
- `?reuse_from=<model id>` adds `reuse_from` with the same fields when the
  model's layers can be reused, with `dataset` also on that dataset. Errors
  match `POST`.
- `?start_from=<model id>` adds `start_from` with the same fields and
  `datasets` with `id`, `name`, `is_trained_on`, `input_width` and
  `input_height` per compatible dataset. The original comes first if
  compatible, then the others newest first. Model errors match `POST`.
- With `start_from` the server also checks the explicitly requested `dataset`,
  or the model's original dataset if you omit `dataset`. When that dataset
  is ready with matching ordered categories but different or mixed sizes,
  the reply includes `resize_dataset` with `id`, `name`, `state` and
  `resolution`. This offers a source for Transform. Training still requires
  a compatible dataset.

`network` is `{"kind": "ready_made" | "own", "layer_count"}` as the model's
record has it (absent for a model trained before the record kept it).

### `GET /api/classifier-training/<model id>`

What the training record of a saved classifier says, for Training details:
`{"now_ms", "training"}`. `training` names its fields as the `result` of a
training job:

| Field | Value |
| --- | --- |
| `classifier` | `{id, name}` of the model |
| `epoch_count` | The epochs behind the model, with those of a model it continued |
| `best_held_out_accuracy`, `held_out_counted`, `held_out_pictures`, `input_width`, `input_height`, `trained_ms` | As recorded |
| `is_legacy_input` (optional) | True for an older record with a 64 x 64 input: Classify shrinks the long side of a picture before it stretches it, and may average a centre crop |
| `dataset` (optional) | `{id, name}` |
| `best_epoch` (optional) | The epoch of the saved network |
| `settings`, `network`, `start_from`, `reused_from` (optional) | As in the job's result. Check the type of each setting |
| `stretches` (optional) | One item per training the model went through: `first_epoch`, `epoch_count`, `dataset`, `settings` and `start_from` or `reused_from` when it had one |
| `epochs` (optional) | `epoch`, `training_accuracy`, `held_out_accuracy` and, when recorded, `held_out_loss`, `learning_rate` and `seconds` |

The server leaves out an optional field that the record lacks or holds with
another type. It passes on only the epochs that rise from 1 to `epoch_count`
and have both accuracies from 0 to 1.

| Status, `error.code` | When |
| --- | --- |
| 404 `start_from_not_found` | No model has this id |
| 400 `start_from_not_classifier` | The model is not a classifier trained here |
| 409 `start_from_unusable` | The record or the network file is missing or damaged |

### `POST /api/classifier-training`

`{"dataset": "<id>", "name"?, "optimizer"?, "learning_rate"?, "epochs"?,
"batch_size"?, "learning_rate_decay"?, "l2_decay"?, "momentum"?, "flip"?,
"grey"?, "colour_shift"?, "input_width"?, "input_height"?, "layers"?, "start_from"? or
"reuse_from"?}`.
Supply both dimensions as whole numbers or omit both to use the dataset
dimensions. The server requires an exact match, including for `start_from`
and `reuse_from`.
Other absent or null settings take their defaults. `name` defaults to the
dataset's name. For fresh training the server checks `layers`, or the
ready-made network when `layers` is absent or null, just as
`POST /api/networks/check` does at this size and category count.

Reply `{"now_ms", "job"}`: a `training` job on the compute lane titled
"Train · <name>". Jobs of the compute lane run one at a time in submit order,
so a training waits behind a generation and the other way round. The dataset
is reserved from the submit until the job ends (also when it is cancelled
while queued): `DELETE /api/datasets/<id>` answers 409 `dataset_in_use`
meanwhile. The job first unloads the model in the slot ("Unloaded <name>"),
and no model loads while it trains.

| Status, `error.code` | When | Sentence |
| --- | --- | --- |
| 400 `unknown_field` | A field not listed above | "\"<field>\" is not a field of this request. Leave it out." |
| 400 `dataset_missing` | No `dataset` text | "The request named no dataset. Choose a dataset, then train again." |
| 404 `dataset_not_found` | No such dataset | "There is no such dataset; it may have been deleted. Reload the page, then choose a dataset." |
| 409 `dataset_not_ready` | The dataset is receiving or broken | "Dataset <name> is not finished: only a finished dataset can train a classifier. Finish sending its pictures, then train again." |
| 409 `dataset_not_ready` | The dataset was deleted or changed between the check and its reservation (`TWebUIDatasetStore.Reserve` refused) | "Dataset <name> was deleted or changed just now. Reload the page, then train again." |
| 409 `dataset_unavailable` | The server could not determine the picture sizes | Check the files and restart the server to scan them again. |
| 400 `dataset_resolution_mixed` | Training and held-out pictures do not share one resolution | Choose a uniform dataset or transform a copy. |
| 400 `input_size_invalid` | Missing one dimension, null, fractional or outside the image limits | Supply both dimensions in range or omit both. |
| 400 `input_size_mismatch` | The requested dimensions or the model's input differ from the dataset | Match both width and height. |
| 400 `name_invalid` | `name` breaks the rule of added models (1 to 80 characters, no control characters or text-direction marks) | that rule's sentence |
| 400 `optimizer_invalid` | `optimizer` is not one of the four | "The optimizer must be \"sgd\", \"adam\", \"adamw\" or \"lion\". Change it in the training settings, or leave it empty to use the default." |
| 400 `<field>_out_of_range` | A number outside its limits, or not whole for `epochs` and `batch_size` | "Epochs must be a whole number from 1 to 500. Change it in the training settings, or leave it empty to use the default." (the caption and range of the field; the limits are plain decimals: "from 0.000001 to 1") |
| 400 `flip_invalid` | `flip` is not true or false | "Flip must be on or off (true or false)." |
| 400 `grey_invalid` | `grey` is not true or false | "Grey copies must be on or off (true or false)." |
| 400 `batch_size_too_large` | `batch_size` above the dataset's training pictures (an epoch would have no batch) | "The batch size (<n>) is larger than the <m> training pictures of this dataset. Choose <m> or less." |
| 400 `layers_invalid`, `layer_invalid`, `unknown_kind`, `unknown_setting`, `setting_invalid`, `too_many_layers`, `picture_too_small`, `layer_too_large`, `too_many_weights`, `network_too_large`, `build_failed` | The network fails the check | the check's sentence ([Networks built by hand](#networks-built-by-hand)) |
| 429 `network_check_busy` | 2 network checks are building already | "2 network checks are running already. Wait a moment, then try again." |
| 400 `start_from_invalid` | `start_from` is not a text | "\"start_from\" must be the id of a trained model, as a text." |
| 400 `epochs_beyond_chain` | `start_from`'s best epoch + `epochs` above 5000 | "<name> goes on from its epoch 4990, and a model trains at most 5000 epochs in all, so it can take 10 more. Choose 10 or fewer more epochs." ("so it cannot be trained more." at 5000) |
| 400 `layers_with_start_from` | `layers` and `start_from` together | "A training that continues a trained model keeps that model's network, so it takes no layers. Leave out \"layers\", or start from nothing." |
| 404 `start_from_not_found` | No model of that id | "There is no trained model of that id; it may have been deleted. Reload the page, then choose the starting point again." |
| 400 `start_from_not_classifier` | The id is a model, but not a classifier trained here | "<name> is not a classifier trained here, so training cannot continue from it. Choose one of the trained models." |
| 409 `start_from_unusable` | Its `categories.json` or `training.json` cannot be used, or `classifier.nn` is missing | "<name> cannot be used: <reason>. Delete this classifier and train it again." |
| 400 `categories_differ` | Its classes are not the dataset's | "Shapes has 4 classes, but dataset Fruit has 3. A model trains further only on a dataset with the same classes in the same order." or "Class 2 of Shapes is \"square\", but class 2 of dataset Shapes 2 is \"Square\". A model trains further only ..." |
| 400 `reuse_from_invalid` | `reuse_from` is not a text | "\"reuse_from\" must be the id of a trained model, as a text." |
| 400 `reuse_from_with_other_start` | `reuse_from` together with `layers` or `start_from` | Send only one of them. |
| 404 `reuse_from_not_found`, 400 `reuse_from_not_classifier`, 409 `reuse_from_unusable` | As for `start_from`; `reuse_from_unusable` also when the layers in the record cannot be read | |
| 409 `reuse_from_no_network` | The model was trained before the record kept its network | "<name> has no record of its network, so its layers cannot be reused. Choose another model." |
| 400 `reuse_from_no_weights` | Its network has no convolution or fully connected layer before the class layer | "<name> has no convolution or fully connected layer before its class layer, so there is nothing to reuse. Choose another model." |

The `start_from` and `reuse_from` checks come after the dataset and `name` checks and before
the settings.

**Threads and batch.** The job limits workers to the CPU thread count,
`batch_size`, the training picture count and the number of copies that its
[memory estimate](SECURITY.md#trained-classifiers) allows. It fails if the
estimate leaves no room for one worker. The job rounds `batch_size` down
to a multiple of `threads`. An epoch is `training pictures div batch` batches. The result
gives `threads` and the batch used (`settings.batch_size`). A thread that
fails (a picture file that cannot be opened, for example) ends the fit with
its error; **A failure** below says what the job then keeps.

**Counted held-out pictures.** The library's held-out pass
(`TNeuralDataLoadingFit.TestNNThread`) splits the held-out list into one block
per thread, the last thread also taking the remainder of the division, and
measures every picture once: `held_out_counted` equals `held_out_pictures`.
Every accuracy the job gives is over those pictures, and the summary, the
record and the catalogue description say how many: "held-out accuracy 100% on
2 of 2 pictures".

**Progress.** `step` / `step_count`: batch i of the epoch's n; `detail`
"Epoch k of E"; `fraction` over all the batches of all epochs (the held-out
pass of each epoch is not counted, so the client's elapsed-based estimate runs
a little short). The job reports these `result` fields while it runs and after it ends.
This example abbreviates the layer list.

```jsonc
{"dataset": {"id": "20261215-120501-123", "name": "Shapes"}, "name": "Shapes",
 "input_width": 64, "input_height": 48,
 "epoch_count": 6, "network": {"kind": "ready_made", "layers": [/* 11 layers */]},
 "threads": 8, "held_out_counted": 32,
 "held_out_pictures": 32,
 "settings": {"optimizer": "adam", "learning_rate": 0.001, "epochs": 6,
   "batch_size": 64, "learning_rate_decay": 0.01, "l2_decay": 0.00001,
   "momentum": null, "flip": true, "grey": false, "colour_shift": 0,
   "staircase_epochs": 10},
 "epochs": [{"epoch": 1, "training_accuracy": 0.4375, "held_out_accuracy": 0.5625,
   "held_out_loss": 1.12, "learning_rate": 0.001, "seconds": 3.4}],
 "best_epoch": 1, "best_held_out_accuracy": 0.5625,
 "classifier": null, "stopped": false, "ended_early": null}
```

`name` gives the full model name from the request or the dataset. The job
title cuts it at 48 bytes. `network` contains
`kind` (`ready_made` or `own`) and `layers`. `LayerSpecsJSON` fills in every
default so **Train from scratch** can resubmit custom layers with the
recorded input size and no `start_from`. At submission the job reports
`input_width`, `input_height`, `dataset`, `name`, `network`, `epoch_count`, `epochs`,
`classifier`, `stopped` and `ended_early`. Each completed held-out pass adds an item to
`epochs`, up to 500 new items per run.

`training_accuracy` is the share of the epoch's training
pictures the network answered right while it trained on them: the hits of each
batch (the fit's counters after the batch, read by `TWebUIClassifierFit`)
summed over the epoch. Training can flip pictures, turn them grey or change
their colours.
Dropout layers are active only during training. These changes can lower
training accuracy relative to held-out accuracy. The job skips the
library's `TrainingAccuracy`, a running average
over batches (0.99 × the last value + 0.01 × the batch's), which on a
small dataset stays near the first batch for many epochs. The job reports
both accuracies as fractions from 0 to 1. It reports mean `held_out_loss`,
which can exceed 1, and omits training loss. The job rounds the accuracies
and loss to four decimals. `seconds` includes the held-out pass.
The job reports `learning_rate`, `learning_rate_decay`, `l2_decay`, `momentum`
and each epoch's `learning_rate` to seven significant digits.
`classifier` starts as null. When the job saves the model, it adds the
model's `id` and `name` to `classifier`. **Train more** uses this
`classifier.id` as the next run's `start_from`. At the end of the run, `summary`
describes the outcome and, when available, the best epoch.

### Continuing a trained model

`start_from` (C12) names a trained classifier of the catalogue by id (never a
path): the training continues it on the request's dataset and keeps a **new**
model. **Same classes** means the same count and the same names, compared
exactly (case and spaces count), in the same order, so the model's output i
means the dataset's class i (`CategoryMismatchText`); the route and the job's
start both check it and the exact input dimensions. The job loads
`classifier.nn` with `LoadTrainedClassifierNetwork`, which checks the RGB
input against the saved dimensions and requires one output per category.
The server rejects `layers` alongside `start_from`. `epochs` counts **additional**
epochs (1 to 500). **Training goes on from the model's best epoch**:
`classifier.nn` holds the network of its `best_epoch`, not of its last one, so
the fit's `InitialEpoch` is `best_epoch` (`epochs_done` for a record without
it). Say a model of 10 epochs whose best was 6: the epochs are numbered on
(7, 8, ...), `detail` says "Epoch 7 of 8", and only its epochs 1 to 6 are
carried into the new record (epochs 7 to 10 of the old one are not in the
network). The learning rate is the one the **new** settings give at epoch 7
(the library computes the staircase from the current settings as if they had
applied since epoch 1). **A chain is capped**: a model trains at most 5000
epochs in all (`csWebUIClassifierMaxChainEpochs`, ten trainings of the most
epochs one takes, `limits.chain_epochs_max`); `start_epoch + epochs` above it
is refused 400 `epochs_beyond_chain`, "<name> goes on from its epoch 4990, and
a model trains at most 5000 epochs in all, so it can take 10 more. Choose 10
or fewer more epochs." A record whose `epochs_done`, `epochs` list or
`stretches` list is above 5000 cannot be used (409 `start_from_unusable`). The optimizer starts afresh on the saved weights: its
state is never saved (the owner's decision), so the first new epoch may lose
some accuracy before it gains. Picture size and class count are the model's.

**The starting model is never written.** The job reads its folder only; it
trains into a new `<folder>.partial/` and publishes a new folder and a new
list item as any training, and Stop or a failure before the first epoch ended
deletes only that partial folder. At its start (also after waiting in the queue) the job reserves the
model as a load does (`TWebUICheckpointCatalogue.Reserve` under `FilesLock`:
a removal meanwhile answers 409 `in_use`), reads its name (a rename while it
waited is taken), record, class names and network, then lets it go. A model
removed while the training waited ends the job `failed`: "<name> was deleted
before this training started, so there is nothing to continue. Choose
another starting point, then train again."

The `result` adds `start_from` `{"id", "name", "epochs"}` (the model as the
job took it), `epoch_count` is its epochs plus `epochs`, `epochs` lists the
model's epochs first, then the new ones (numbered on), `network` is the
model's record's `network` (null until the job started, or when the record
has none), and `summary` reads "Continued \"Shapes\" (6 epochs) with 2 more
epochs. Kept the network of epoch 8 (...) as \"Shapes more\". \"Shapes\" is
unchanged." (a Stop: "... (6 epochs) and stopped after 1 of 2 more
epochs."). `best_epoch` is the best of the new epochs: the first new epoch is
always kept, as the first epoch of any training. The catalogue description
ends "Continued from <name> after its epoch 6.".

### Reusing a trained model's layers

`reuse_from` names a trained classifier by id. The training starts with a copy
of all its layers but the class layer, which gets new weights and one output
per class of the dataset. Classes are not compared; the input dimensions must
match. All layers are trained. The server checks the model's recorded network
with the new class count before it queues the job. Epochs, learning rate
schedule and the limit of 5000 epochs start afresh. The source is reserved
and only read, as in a continued training; a source deleted while the training
waited ends the job `failed`.

The result, the record and the training's item of `stretches` hold
`reused_from` `{"id", "name"}`, and `network` is the source's. When the new
model is continued, only the first stretch keeps `reused_from`. The catalogue
description ends "Reused the layers of <name>.".

**The kept network.** The job saves the first epoch of this run and
replaces it only when a later epoch achieves higher held-out accuracy.
It keeps the earlier epoch on a tie. The job uses each epoch's own network
(`AvgWeightEpochCount` 1) and continues training even at 100% held-out
accuracy (`TargetAccuracy` 2).

**Stop** (`POST /api/jobs/<id>/cancel`): the job leaves training before its
next batch, or, once an epoch's last batch is done, after that epoch's
held-out pass, which then counts (the cancel target does not cut a pass). The
job ends `cancelled` (every cancelled job does), with `stopped` true. When at
least one epoch ended, the best network so far is kept and listed like a
finished one ("Stopped after 1 of 6 epochs. Kept the network of epoch 1
(held-out accuracy 62.5% on 24 of 24 pictures) as \"Shapes\"."); the epoch
whose batches were cut counts for nothing. A Stop after the last epoch's
held-out pass began is too late: the job ends `done` and complete ("Trained 6
epochs. ...", `stopped` false), and a Stop after that answers 409 "This has
already finished. Nothing was stopped." **The program's stop** (Ctrl+C)
cancels every job, so a training then acts as Stop: the best network of the
ended epochs is kept and listed before the program ends. Before the
first epoch ended nothing is kept ("Stopped before the first epoch ended, so
nothing was kept.").

**A failure** before an epoch's network was saved ends `failed` with one
sentence ("The training failed (<reason>), so nothing was kept."; "There was
not enough memory to train this classifier, so nothing was kept. Choose a
smaller batch size or close other programs, then train again.") and nothing is
listed. After that the job keeps and lists the best network and ends `done`,
also when saving a better network fails: "Training ended early after 3 of 6
epochs: <reason>. Kept the network of epoch 2 (held-out accuracy 62.5% on 24
of 24 pictures) as \"Shapes\"." `ended_early` is the reason, else null.

**On disk.** The job trains into `<data>/classifiers/<folder>.partial/`
(`<folder>` a time id) and writes `categories.json` there first. With each new
best network it writes `classifier.nn.tmp`, then `training.json.tmp` (whose
`ended_early` is "The program stopped during the training"), then renames the
network and last the record, so a crash loses only the epochs after the best
one. At the end it writes the final `training.json`, renames the folder to
`<data>/classifiers/<folder>/` and only then adds the item to
`added-models.json`. When that fails the job ends `failed` and renames the
folder to `<folder>.kept/`; the error names the folder that holds the network.
The server never lists, reads or deletes a `.kept` folder.

At start, after it read `added-models.json`, the server
(`RestoreClassifierFolders`) handles the folders named by a time id
(`IsWebUITimeId`) that are not links:

| Folder | What the start does |
| --- | --- |
| `<folder>/` that no item lists, with a network and a usable record | Lists it again with its id. The name is the one given to the training (a later rename is lost), else the dataset's |
| `<folder>/` that no item lists, with a network but without a usable record or class names | Renames it to `<folder>.kept/` |
| `<folder>/` that no item lists, with a network, but one of its files cannot be read now (rights, a disk error) | Leaves it; the next start tries again |
| `<folder>.partial/` (a crash cut the training off) with a network that loads and a usable record | Deletes the files only a training needs, renames it to `<folder>/` and lists it. When `training.json.tmp` is there without `classifier.nn.tmp`, that record is the network's, and the start takes it first |
| `<folder>.partial/` with a network that does not load, without a usable record, or beside an existing `<folder>/` | Renames it to `<folder>.kept/` |
| `<folder>.partial/` with a network, but one of its files cannot be read now | Leaves it; the next start tries again |
| Either without a network (`classifier.nn` missing or empty) | Deletes it |

It leaves every `<folder>/`, and every `<folder>.partial/` with a network,
alone while `added-models.json` may name a model that is not listed
(`MayHideAddedModels`: the file could not be read and is still in its place, or
an item of it was refused). When the list cannot be saved, the start leaves the
remaining folders alone; a `.partial` folder it already renamed to `<folder>/`
keeps that name, and the next start lists it. It never replaces an existing
`.kept` folder. The start prints one line per listed, kept or left folder, and
how many it deleted. A file it cannot look at counts as present.

| File | Holds |
| --- | --- |
| `classifier.nn` | The network, `TNNet.SaveToFile` |
| `categories.json` | The category names in output order (`["circle", "square", ...]`) |
| `training.json` | `name` (as given to the training), `dataset` {id, name}, `settings`, `network` (as in the result), `start_from` (continued only), `reused_from` (reused layers only), `stretches`, `threads`, `input`, `held_out_pass`, `epochs_done`, `best_epoch`, `best_held_out_accuracy`, the `epochs` list, `ended_early` (the reason, only after a failure or a crash), `trained_ms` |

The record is self-contained, so a model whose starting model was deleted
later still lists, classifies and trains more. For a continued training:
`dataset` and `settings` are this training's; `network` is the starting
model's record's (left out when it had none); `start_from` is `{"id",
"name", "epochs"}` of the model as it was at the start, `epochs` its best
epoch; `epochs_done` counts the carried epochs too; `epochs` is the whole
list, the carried items up to that epoch as the starting record held them,
then the new ones; `stretches` is one item per training in the chain,
`{"first_epoch", "epoch_count", "dataset", "settings"}` and `start_from` on a
continued one: the starting record's stretches cut at that epoch (or one made
from its `dataset` and `settings` when they are missing or not of those
types), then this training's. A training from nothing
writes one stretch. `settings` of an older record can lack `grey` and
`colour_shift`: that training used grey copies and no colour change. The
server passes such settings on unchanged, also into the stretches of a
continued training.

New records, including continued training, store
`input: {"width":64,"height":48,"depth":3,"encoding":"csEncodeRGB","resizing":"none"}`
for a 64 × 48 example. `held_out_pass` records `pictures_counted`, `pictures`,
`averaged` (`["picture"]` or `["picture","flip"]`) and `crop_size: 0`.

Legacy records use `side: 64` and `resizing: "stretched"` with the same depth
and encoding and no `width` or `height`. Classify honors their recorded
`centre_crop` and `crop_size` when present. Continued training requires
64 × 64 pictures even for these older models.

The `added-models.json` item: `name`, `task` `classify`, `family`
`cai-image-classifier`, a `description` ("Trained on <dataset>: 4 classes, 6
epochs, held-out accuracy 95.8% on 24 of 24 pictures."), `size_bytes` (of `classifier.nn`),
`sources` `[{"trained_classifier": "<folder>"}]`, `added_by_user` true,
`added_ms`; the id is `added.trained-<folder>`. See
[`CATALOGUE.md`](CATALOGUE.md#added-modelsjson) for the item rules. The model
is on disk while `classifier.nn` exists with that size and
`ReadTrainedClassifierFacts` accepts the folder, else `unusable` ("The file of
<name>, <path>, is missing or damaged. Delete this classifier and train it
again.", or "<name> cannot be used: <reason>. Delete this classifier and
train it again." for the names or record). The catalogue reads the two small
JSON files when it reads the entry's disk state (at start, on `?rescan=1`,
and before each use or detail of that entry), not on every
`GET /api/catalogue`; `unusable_message` reads them again for an entry
shown `unusable`. `ReadTrainedClassifierFacts` reads the category names and
checks the `training.json` record for classification, starting points
and `GET /api/checkpoints/<id>`. `LoadTrainedClassifierNetwork(Folder,
Facts)` also checks the network's input dimensions and one output per name.

### `GET /api/classifiers/<model id>/file`

Sends a trained classifier as one ZIP file (`application/zip`, an attachment
named "<name> classifier.zip"). Code: `server/uwebuiclassifierfiles.pas`. The
ZIP holds exactly `classifier.nn` (unchanged), `categories.json` and
`training.json`. `PortableTrainingRecord` writes the record: the fields of the
table above with the model's present name, without `ended_early`, whose text
can name a folder of this computer. The names and ids of the dataset and of a
starting model stay in it.

The reply starts once the file is packed: up to about 5 seconds for the
largest network. A page that wants to show a refusal reads the reply with
`fetch` instead of following a link.

| Status, `error.code` | When |
| --- | --- |
| 404 | No model has this id. A training that has not ended is no model yet |
| 400 `not_classifier` | "<name> is not a classifier trained here, so it cannot be saved to a file." |
| 409 `model_not_downloaded` | A file of the classifier is missing or damaged; the sentence of [Classify](#classify) |
| 429 `classifier_file_busy` | Another file is being packed or checked: "Another classifier is being saved to a file or added from one. Wait until that is done, then try again." |

### `POST /api/classifiers`

Adds the classifier of a saved file: `{"upload": "<id>"}`, the id from [`POST
/api/uploads/classifier`](#post-apiuploadsclassifier). The model always gets a
new id and folder. When a model has its name already, it gets " (2)", " (3)"
and so on. The reply comes when the model is listed (a few seconds for a large
network):

```json
{"now_ms": 1798205762256, "catalogue_version": "31d2642328fd68aa",
 "name_in_file": "Shapes",
 "checkpoint": {"id": "added.trained-20261225-133602-226", "name": "Shapes (2)", ...}}
```

`checkpoint` is that of `GET /api/checkpoints/<id>`. The model then works like
one trained here. Its dataset and its starting model may be absent: Training
details still show their names, and `datasets` of `GET
/api/classifier-training?start_from=<id>` lists only the datasets here that fit.

Every answer but 429 and a malformed request uses up the upload, so after a
refusal the page sends the file again. A refused file leaves nothing behind.

| Status, `error.code` | When | Sentence |
| --- | --- | --- |
| 400 `source_invalid` | `upload` missing or not a text | "\"upload\" must be the id that POST /api/uploads/classifier gave. Choose the file again." |
| 404 `upload_unknown` | Used up, dropped or never sent | "This file is no longer on the server. Choose the file again." |
| 400 `classifier_file_contents` | Another file, a folder, a link, a file twice or missing | "This ZIP file is not a classifier saved by this program: such a file holds classifier.nn, categories.json and training.json, once each, and nothing else. Choose another file." |
| 400 `classifier_file_damaged` | The ZIP, a JSON file or the numbers of the network are cut short or broken | "This classifier file is damaged or incomplete. Copy it again, or save the classifier to a new file." |
| 400 `classifier_file_too_large` | A file or the network is above the limits | "The classifier in this file is larger than this program takes (at most 32 layers and 5,000,000 weights). Choose another file." |
| 400 `classifier_file_network` | A network that the Train screen cannot build | "The network in this file is not one that this program trains as a classifier. Choose another file." |
| 400 `classifier_file_classes` | Bad class names, or not one per output of the network | "This file names 2 classes, but its network tells 3 apart. Save the classifier to a new file." / "The categories.json in this file is not a list of 2 to 1,000 different class names of at most 100 characters. Save the classifier to a new file." |
| 400 `classifier_file_record` | A training record that is unusable or describes another network | "The training.json in this file is not the record of a training this program can use. Save the classifier to a new file." |
| 429 `classifier_file_busy` | As for the GET | |
| 500 `classifier_not_saved`, `added_models_not_saved` | The folder or the model list could not be written | |

## Networks built by hand

Step 2 previews both ready-made and custom networks. The server checks
dimensions and weight counts for the whole stack before allocating layers.
It verifies its calculations against the library when building the network.
See `server/uwebuinetworks.pas` (`ReadNetworkLayers`, `BuildClassifierNetwork`,
`CheckClassifierNetwork`, `NetworkVocabularyJSON`, `TWebUINetworksFeature`).

**A layer list** is a JSON array of objects, each `{"kind": "<kind>", ...its
settings}`; an absent or null setting takes its default. The server adds the
input layer before the list (width × height × 3) and the
category layer after it (a linear fully connected layer of one output per
category, then softmax, as `AddSimpleImageClassifier` ends).

| `kind` | Library layer | Settings (whole numbers unless words; default) |
| --- | --- | --- |
| `convolution` | `TNNetConvolutionReLU`, or `TNNetConvolutionLinear` for `activation` `linear` | `filters` 1-512 (32), `size` 1-11 (3), `stride` 1-4 (1), `padding` 0 to `size` − 1 (`size` div 2), `activation` `relu`/`linear` (`relu`) |
| `max_pool` | `TNNetMaxPool(size)` (stride = size) | `size` 2-8 (2) |
| `average_pool` | `TNNetAvgPool(size)` | `size` 2-8 (2) |
| `normalisation` | `TNNetMovingStdNormalization` (`whole`), `TNNetChannelStdNormalization` (`per_channel`) | `method` `whole`/`per_channel` (`whole`) |
| `dropout` | `TNNetDropout(percent / 100)` | `percent` 5, 10, 20, 25, 33 or 50 (50) |
| `fully_connected` | `TNNetFullConnectReLU`, or `TNNetFullConnectLinear` for `linear` | `units` 1-4,096 (128), `activation` `relu`/`linear` (`relu`) |

Sources of the ranges: `filters` up to 512 and `units` up to 4,096 are the
largest of `THistoricalNets` (VGG, AlexNet); `size` up to 11 and `stride` up to 4
are AlexNet's first layer; `padding` below `size` keeps a filter on at least
one picture value (the ready-made 5 × 5 uses 4); pools up to 8 because a
64-picture is gone after two of them; `TNNetDropout` keeps one value in
`Round(1 / rate)`, so only the percentages of one in 20, 10, 5, 4, 3 and 2
are offered (a rate above 50% is 50% in the library). The defaults
(convolution 32 × 3 × 3, ReLU, padding keeping the size; 128 units) are a
start, not a library value. Of the library's normalisation layers two are
offered: the ready-made network's (`whole`) and the per-channel one; the
others are left out of this first version (`TNNetMovingScale` is marked
experimental in the library).

**Limits** (software limits, the same on every machine):

| Limit | Value | Why |
| --- | --- | --- |
| Listed layers | 32 (`csWebUIMaxNetworkLayers`) | the ready-made network lists 11 layers |
| Weights in all | 5,000,000 (`csWebUIMaxNetworkWeights`) | `classifier.nn` is text, about 13 bytes a weight (`TVolume.SaveToString` writes each as a decimal; an estimate, not measured): at most about 65 MB of model file |
| Values one convolution works on | 16,777,216 (`csWebUIMaxLayerValues`) | its padded input positions × (kernel values + filters): about 64 MB of single floats for the training copy of its input, per training thread |
| Values all layers hold | 67,108,864 (`csWebUIMaxNetworkValues`) | Includes input, layer outputs, dropout masks and a convolution's prepared and padded input unless it is pointwise (1 × 1, stride 1, no padding) |
| Checks building at once | 2 (`csWebUIMaxNetworkChecks`) | the memory of 2 networks at the limits |
| Body | 64 KiB (`csWebUIMaxNetworkBodyBytes`) | a 32-layer list with every setting is about 4 KB |

`CheckLayerSizes` counts weights and bounds working buffers, including
the class layer and softmax. It rejects a filter or pool larger than the
padded picture reaching it. A legal image size can still exceed these
network limits.

### `GET /api/networks`

The response includes `now_ms`, `kinds`, `input`, `limits` and `starting_stacks`.
This example abbreviates the lists.

```jsonc
{"kinds": [{"kind": "convolution", "name": "convolution", "settings": [
    {"name": "filters", "caption": "the number of filters", "min": 1, "max": 512, "default": 32},
    {"name": "size", "caption": "the filter size", "min": 1, "max": 11, "default": 3},
    {"name": "stride", "caption": "the stride", "min": 1, "max": 4, "default": 1},
    {"name": "padding", "caption": "the padding", "min": 0, "max": 10,
     "max_rule": "size - 1", "default_rule": "size div 2"},
    {"name": "activation", "caption": "the activation", "choices": ["relu", "linear"], "default": "relu"}]},
   {"kind": "dropout", "name": "dropout", "settings": [
    {"name": "percent", "caption": "the dropout percentage", "choices": [5, 10, 20, 25, 33, 50], "default": 50}]}
   /* other layer kinds */],
 "input": {"width": 64, "height": 64, "depth": 3},
 "limits": {"layers_max": 32, "input_side_max": 4096, "input_pixels_max": 4194304,
   "weights_max": 5000000, "layer_values_max": 16777216,
   "network_values_max": 67108864, "checks_at_once": 2, "categories_max": 1000, "categories_default": 10},
 "starting_stacks": [
   {"id": "ready_made", "name": "Ready-made network", "layers": [
     {"kind": "convolution", "filters": 64, "size": 5, "stride": 1, "padding": 4, "activation": "linear"},
     {"kind": "max_pool", "size": 2}, {"kind": "normalisation", "method": "whole"},
     {"kind": "convolution", "filters": 64, "size": 3, "stride": 1, "padding": 1, "activation": "relu"}
     /* remaining layers */]},
   {"id": "small", "name": "Small network", "layers": [/* 4 layers */]},
   {"id": "empty", "name": "Empty", "layers": []}]}
```

`name` is the kind in the page's words ("max pool"); `caption` names the
setting as the sentences do. `ready_made` is exactly the ready-made network
(the selftest compares its structure with `AddSimpleImageClassifier`'s); every
layer of it is in this vocabulary. `small` is two 3 × 3 ReLU convolutions (16,
32 filters), each followed by a max pool.

### `POST /api/networks/check`

Omit `layers` for the ready-made network or send a custom array. An
empty array connects the input directly to the category layer. `dataset`
supplies the category count, otherwise `categories` takes 2–1,000 (default
10). Supply both `input_width` and `input_height` as whole numbers from 1
to `input_side_max`, with at most `input_pixels_max` pixels. Omit both to
use the uniform dataset size, or the `GET /api/networks` preview default
of 64 × 64 when no uniform size is available. You can preview a different
size from the dataset. Training requires an exact match.

```json
{"categories":3,"input_width":36,"input_height":20,
 "layers":[{"kind":"convolution","filters":8},{"kind":"max_pool"}]}
```

The 200 response contains `now_ms` and `network`.

| `network` field | Meaning |
| --- | --- |
| `input_width`, `input_height`, `categories` | The dimensions and category count the server checked |
| `layers` | Input at `position` 0, listed layers at 1…n and `categories` at n+1. Each has `kind`, `output` (`width`, `height`, `depth`), `weights` and `parameters`. |
| `total_weights`, `total_parameters` | `weights` counts library weights. `parameters` adds convolution and fully connected biases, including the category layer. In this example the first convolution has 216 weights and 224 parameters. |
| `estimated_bytes` | Estimated memory for one trainable CPU network copy. Training needs several copies. Invalid networks return null. |
| `is_valid`, `error`, `check_ms` | A valid network returns true and a null error. A refused stack returns false, any layer reports before the error and `{code,message,position}`. A null position means the whole list. `check_ms` measures the check in milliseconds. |

| `error.code` | When | Sentence (example) |
| --- | --- | --- |
| `layer_invalid` | An item is not an object | "Layer 2 is not a layer: each item of the list is an object with a \"kind\"." |
| `unknown_kind` | `kind` missing or not one of the six | "Layer 1 has no kind this program builds. The kinds are \"convolution\", \"max_pool\", ... and \"fully_connected\"." |
| `unknown_setting` | A field the kind does not take | "Layer 1 (max pool) has a setting \"stride\", which a max pool does not take. Its settings are \"size\"." |
| `setting_invalid` | A value not a whole number in range, or not a listed choice | "Layer 1 (convolution): the padding must be a whole number from 0 to 2, less than the filter size." |
| `too_many_layers` | More than 32 layers (`position` null) | "The network has 33 layers; the limit is 32. Remove some layers." |
| `picture_too_small` | A pool or filter larger than the (padded) picture reaching it (the library would build it, but it would do nothing useful) | "Layer 3 (max pool): the picture reaching it is 1 x 1, smaller than its size 2, so it would not do its work. Remove it, make its size smaller, or keep more of the picture in the layers before it." |
| `layer_too_large` | A convolution over 16,777,216 values | "Layer 2 (convolution): it would work on 22,302,720 values at once; the limit is 16,777,216. Use fewer filters or a smaller filter size, or make the picture smaller before it." |
| `too_many_weights` | The total would pass 5,000,000 | "Layer 2 (fully connected): its 6,115,295,232 weights would bring the network to 6,115,481,088 weights; the limit is 5,000,000. Use fewer filters or units, or make the picture smaller before it (a pool or a stride)." (also "The class layer: ...") |
| `network_too_large` | The values all layers hold would pass 67,108,864 | "Layer 17 (dropout): it would bring the values the network holds to 69,218,304; the limit is 67,108,864. Use fewer filters or layers, or make the picture smaller earlier (a pool or a stride)." |
| `build_failed` | The library raised while building (not seen); its message goes to the server log only | "Layer 4 (convolution): the library could not build it. Change its settings or remove it." |

The server also returns 400 `unknown_field`, 400 `input_size_invalid`,
400 `layers_invalid` ("\"layers\" must be a list of layers."),
400 `too_deep` (nested deeper than 3), 400 `categories_out_of_range`, 404
`dataset_not_found`, 413 (body over 64 KiB), 429 `network_check_busy` (2
checks building already). **Time** (the selftest on Colab's T4 machine, CPU,
2026-12-16): the ready-made network 14 ms, a 4.6-million-weight network of 6
convolutions up to 512 filters 135 ms, a refused 6-billion-weight layer 9 ms
for the whole request.

## Classify

### `POST /api/classify`

The trained classifier (task `classify`, family `cai-image-classifier`,
`trained_by_user`) predicts the picture's category. The server runs
inference on the CPU or via OpenCL according to `use_graphics_card` and
availability. Supply the classifier id and one source. For an upload,
use the id from [`POST /api/uploads`](#post-apiuploads). The file name is
optional.

```json
{"model": "added.trained-20261215-141500-500",
 "upload": "<upload id>", "name": "photo.jpg", "top": 3}
```

For an existing output, use `output` with its `kind` (`image`, `upscale`,
`cutout`, `colorize`, `blur`, `detect` or `erase`) and `id`.

```json
{"model": "added.trained-20261215-141500-500",
 "output": {"kind": "image", "id": "<output id>"}}
```

`model` is required (no classifier is recommended). `top`: how many
categories the answer lists, a whole number from 1 to the classifier's
category count; absent or null: 5, at most the category count. Answer:
`{"now_ms", "job"}`, a compute job of kind `classify` titled "Classify ·
<name>". It waits in the compute queue like every job, also behind a training
job. Refusals (`error.code`), in this order:

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field` | a field other than `model`, `upload`, `output`, `name`, `top`: "\"x\" is not a field of this request. Leave it out." |
| 400 | `model_missing` | no `model`: "The request named no trained classifier. Choose one, then press Classify." |
| 400, 404, 409 | `invalid_model`, `unknown_model`, `wrong_model`, `model_not_downloaded` | as the other features, with "trained classifier" ("Fake C is not a trained classifier. Choose a trained classifier on the Models screen."); `model_not_downloaded` for a classifier the catalogue shows `unusable`, with its `unusable_message`: `classifier.nn` missing or of another size ("The file of <name>, <path>, is missing or damaged. Delete this classifier and train it again."), or `categories.json` / `training.json` missing, malformed or recording another input ("<name> cannot be used: <reason>. Delete this classifier and train it again.") |
| 400 | `top_out_of_range` | "The number of classes to show must be a whole number from 1 to 4. Shapes has 4 classes." |
| | | then the source as Image Enlarge (`name_invalid`, `source_missing`, `source_invalid`, `source_unknown`, `upload_unknown`, `image_too_large`); the upload is taken last |

`limits` of `GET /api/checkpoints/<id>` of a trained classifier: the
upload limits, as Cut Out's (`{"side_max": 4096, "pixels_max": 4194304,
"upload_bytes_max": 33554432}`). The same reply carries `classifier`, read
from the folder (absent when its files cannot be read); `top_default` is the
`top` a request without one gets (5, at most the category count):

```json
{"classifier": {"category_count": 4, "categories": ["circle", "square", "triangle", "cross"],
  "input_width": 64, "input_height": 48, "dataset_name": "Shapes", "held_out_accuracy": 1,
  "held_out_counted": 24, "held_out_pictures": 24, "epochs_done": 5,
  "top_default": 4, "trained_ms": 1797344217797,
  "network": {"kind": "own", "layer_count": 3},
  "start_from": {"id": "added.trained-20261215-120000-000", "name": "Shapes", "epochs": 3}}}
```

`classifier.input_width` and `classifier.input_height` describe the RGB input
in pixels. For square models `classifier.input_side` also gives that side.
Older records may lack `network`. Only continued models include `start_from`, and
only models trained on reused layers `reused_from` `{"id", "name"}`.

Phases: the load adds `Loading <name>`, `Reading the model`, `Running on CPU`
(or the OpenCL device),
`Loaded <name>`; each request adds `Reading the image`. Progress: `detail`
"Classifying" with no fraction until it ends. The classifier stays in the
slot like any other model ("In memory"); the next classify with it does not
load it again, and another model's job unloads it as usual.

**Prediction.** The browser sends the picture at the size shown in the
drop area. It makes a single picture above the pixel or side limit smaller only
when the user asks; for several pictures it does not ask.
`ReadSplitImageSource` separates alpha from RGB.
`TWebUIImageClassifier.Classify` uses `CopyResizing` (nearest pixel)
to fit the RGB picture to the exact model dimensions. A
different aspect ratio stretches the picture. Only legacy models first
shrink a long side over 64 pixels to 64 by bilinear interpolation, keeping
the aspect ratio. The classifier encodes `(v − 128) / 64`, disables dropout
and uses the model's `held_out_pass` to average softmax probabilities.

Output: the picture itself as `<id>.png` in `outputs/classify/` (the upload
moved, or an output copied; no `input_url`); the answer is in `info`. A
classification needs no file of its own, but the page's result area and its
"Recent" list read outputs (`result.output`, `GET /api/outputs/<kind>`), so
the answer is kept as an output with its picture. The item:

```json
{"id": "20261215-142212-004", "kind": "classify", "file": "20261215-142212-004.png",
 "url": "/files/classify/20261215-142212-004.png",
 "checkpoint": {"id": "added.trained-20261215-141500-500", "name": "Shapes"},
 "settings": {"source": {"kind": "upload", "name": "circle.png"}, "top": 2},
 "info": {"width": 320, "height": 240, "input_width": 64, "input_height": 48,
   "categories": [{"name": "circle", "probability": 0.995921},
                  {"name": "square", "probability": 0.003822}],
   "category_count": 4, "elapsed_seconds": 0.075}}
```

`info.width` and `info.height` describe the original picture.
`info.input_width` and `info.input_height` describe the answering model's
input. Older results may lack the model dimensions.

`categories` is ordered by probability, highest first; equal probabilities
come in the classifier's category order (the order of `classifier.categories`).
`probability` is rounded to 6 decimals and `elapsed_seconds` to 3, and the
job's `result` writes both as plain decimals (`0.995921`, not
`9.9592100000000002E-001`; a value under 0.00001 such as 0.000001 is written
`1E-6`). `GET /api/outputs/classify` reads the item back from its `.json`
file and writes the same numbers in the server's usual float form
(`9.9592100000000002E-001`): equal values, longer text. `settings.top` is the
count asked for or the default. The server keeps up to 200 and
deletes the oldest not marked Keep. Failures (job
`error`): an image that cannot be read; "<name> cannot be used: <reason>.
Delete this classifier and train it again." when the files cannot be loaded,
or when the network answers with a value that is not a number ("<name> cannot
be used: its network answers with numbers that are not valid (its training
went wrong). Delete this classifier and train it again."); "The
server ran out of memory while classifying the image. Choose a smaller
image."; "The image could not be classified (<reason>). Choose another image
and try again."

### `POST /api/classify-explanation`

Shows which areas of a classified picture raised the score of one class, as a
Grad-CAM map (`TNNet.GradCAM`). Both fields are required: `output` is the id of
a `classify` output, `category` one of its model's classes, listed in the
answer or not.

```json
{"output": "20261215-142212-004", "category": "circle"}
```

Answer: `{"now_ms", "job"}`, a compute job of kind `classify_explanation`
titled "Explain · <class>". Refusals (`error.code`), in this order:

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field` | a field other than `output` and `category` |
| 400 | `output_invalid` | `output` is absent or not an output id |
| 404 | `unknown_output` | there is no such `classify` output |
| 404 | `unknown_model` | the classifier that gave the answer was deleted |
| 409 | `model_not_downloaded` | the classifier's files are missing or damaged, as Classify |
| 400 | `category_unknown` | `category` is absent or not a class of the classifier |

The job loads its own copy of the network on the CPU, so the model in memory
stays there. It uses the deepest convolution layer with more than one output
position. The gradient is the one training uses: behind that layer,
`TNNetChannelStdNormalization` passes a channel's error back times at most 1,
also where it multiplies the channel by more, so the map is approximate there.
The job writes no file. Its `result`:

| Field | Meaning |
| --- | --- |
| `output_id`, `checkpoint` (`{id, name}`), `category` | From the submit on |
| `map_width`, `map_height` | The size of that layer's output; a side above 32 is averaged down to 32 |
| `map` | `map_width` × `map_height` numbers, row by row from the top left, 0 to 1 with 3 decimals; the largest is 1. The map covers the whole picture, stretched as the network's input is |
| `view_count` | 2 when the model averages the picture and its flip: the map is then the average of both, the flipped one mirrored back. Else 1. The centre crop some older models also average is left out |
| `has_evidence` | false when no area raised the score: every number is 0 |

The map fields appear only when the job ends `done`. Failures (job `error`):
"This network has no convolution layer, so it cannot show where it looked.";
"The convolution layers of this network see the picture as a single point, so
it cannot show where it looked."; an image deleted meanwhile; and the
unusable-classifier and invalid-number sentences of Classify.

### `POST /api/classifier-check`

Classifies every held-out picture of an image dataset with a trained
classifier and counts the answers. Both fields are required.

```json
{"model": "added.trained-20261215-141500-500", "dataset": "<dataset id>"}
```

Answer: `{"now_ms", "job"}`, a compute job of kind `classifier_check` titled
"Check · <model name>". The dataset may be a registered server folder, and its
pictures may have other dimensions than the classifier's input: the check
prepares each picture as Classify does. Refusals (`error.code`), in this order:

| Status | `code` | When |
| --- | --- | --- |
| 400 | `unknown_field` | a field other than `model` and `dataset` |
| 400 | `model_missing`, `dataset_missing` | the field is absent, or `dataset` is not a text |
| 400, 404, 409 | `invalid_model`, `unknown_model`, `wrong_model`, `model_not_downloaded` | as Classify |
| 404 | `dataset_not_found` | there is no such image dataset |
| 409 | `dataset_not_ready` | the dataset is not finished |
| 409 | `dataset_unavailable` | the server could not check the picture sizes |
| 400 | `categories_differ` | "Class 1 of Shapes is \"red\", but class 1 of dataset Colours is \"blue\". A check needs the same classes in the same order." |

The dataset stays reserved until the job ends. The job checks the dataset's
files, loads the classifier into the slot as Classify does (each finds the
model the other loaded) and reports "Picture 12 of 340" in `detail`, `step`
and `step_count`. The job writes no file. Its `result`:

| Field | Meaning |
| --- | --- |
| `dataset_id`, `dataset_name`, `checkpoint` (`{id, name}`) | From the submit on |
| `dataset_revision` | From the submit on: the dataset's `revision`. When the dataset now has another one, the counts are of other pictures |
| `picture_count`, `correct_count` | Held-out pictures checked, and those whose most probable class is their own. Of equal probabilities the first class counts |
| `class_counts`, `class_correct` | The same two counts per class, in dataset order |
| `mix_ups` | At most 20 `[dataset class, answer, count]` with class indexes from 0, largest count first |
| `confusion` | Only with 20 classes or fewer: one row per dataset class, one column per answer |
| `wrong_count` | Held-out pictures answered as another class |
| `wrong_pictures` | At most 60 `{class, position, answer, probability, file}`, the most probable answers first, equal ones in dataset order. `class` and `answer` are class indexes from 0, `position` fits the [picture address](#get-apidatasetsidpicturesclasspartposition) with the part `held-out`, `probability` is that of the answer with 4 decimals, `file` is the file name without its folder |

The counts appear only when the job ends `done`. A stopped or failed check
has none. An unreadable picture fails the job with a sentence naming its file.

## Synth

Music from a JSON score and sound effects, with no model
(`uwebuisynth.pas` over `neural/neuralsynth*.pas`; the score format is
`examples/Synth/SCORE-FORMAT.md`). The command-line program `examples/Synth`
renders the same way.

### `GET /api/synth/catalogue`

`{"templates": [...], "instruments": [...], "effects": [...], "sounds":
[...]}`, the same objects `Synth templates|instruments|effects|sounds --json`
print (`neuralsynthcatalogue.pas`). A template: `name`, `title`,
`description`, `key`, `tempo`, `time`, `bars`, `seconds`, `loop`,
`sections`, `tracks` (one the reader refuses: `name` and `problems`). A
sound: `name`, `description`, `use`, `settings` (`duration`, `pitch`,
`intensity`, each `{name, default, low, high, unit, words}`) and `seed`
`{default, low, high}`. The templates are the `*.json` files of
`examples/Synth/templates`, found below the current folder, else below the
program's folder or a parent of it (`SynthFindTemplateDir`); none found gives
an empty list and `templates_problem`, a sentence that says where the server
looked.

### `GET /api/synth/templates/<name>`

`{"name", "text"}`: the template's file as it is. A name that is not one of
the listed templates is 404 `template_not_found` with the nearest name; with
no template folder, 404 `template_not_found` says where the server looked.

### `POST /api/synth`

A score: `{"score": "<the score's JSON text>", "bars": "9-16", "seed": 7,
"check": true}`; only `score` is required. `score` is the score's JSON text in a string, or
the score itself as a JSON object (`{"score": {"key": "A minor", ...}}`; it
is written out as JSON text, which is what `score_url` keeps). `bars` (a
string `FIRST-LAST`, one bar, or a section's name, or a whole number from 1
to the score's bars) renders part of the score; `seed` (a whole number from
0 to 2147483647) replaces the score's own. `check` (true or false, default
true) measures the render it makes and adds the report of how the piece sits
under narration to `info.check` (below); it costs no second render, only a few
seconds of measuring (skyline, 60 s on 8 threads: 26.2 s render, 3.7 s more).

A sound effect: `{"sound": "chime", "duration": 1.2, "pitch": 2,
"intensity": 0.7, "seed": 4}`; only `sound` is required. The ranges are the
sound's own (`settings` in the catalogue); the defaults are the sound's
duration, pitch 0, intensity 0.5 and seed 1. A request holds a score or a
sound, never both; `bars` belongs to a score only.

There is no limit on the number of tracks or on the steps per bar (the
original has none); the score's length is the limit
(`SynthRenderLimitProblem`), and Stop ends a render at any time.

The body is JSON of at most 1 MiB (the route's body rule); the score text
goes to the score reader only. The HTTP thread reads the score and checks
everything:

| Status, `code` | When |
| --- | --- |
| 400 `score_missing` | neither `sound` nor a non-empty `score` |
| 400 `score_invalid` | `score` is neither a string nor an object |
| 400 `score_and_sound` | both `score` and `sound` were sent |
| 400 `bars_with_sound` | `bars` was sent with `sound` |
| 400 `check_with_sound` | `check` was sent with `sound` |
| 400 `check_invalid` | `check` is not true or false |
| 400 `bars_invalid`, 400 `bars_out_of_range` | `bars` is neither a string nor a number, or a number that is not a whole number from 1 to the score's bars (`1.5`, `1e300`) |
| 400 `score_problems` | the reader refused the score, the score is longer than the renderer plays (`SynthRenderLimitProblem`), or `bars` is not in the score; `error.problems` lists `{"place", "sentence"}`, every problem at once |
| 400 `sound_invalid`, 400 `sound_unknown` | `sound` is not a string, or not a sound's name (the sentence names the nearest) |
| 400 `duration_invalid`, `pitch_invalid`, `intensity_invalid`, `seed_invalid` | a value is not a number (text, true, a list, ...) |
| 400 `duration_out_of_range`, `pitch_out_of_range`, `intensity_out_of_range`, `seed_out_of_range` | a number outside its range, or a seed that is not whole; the sentence gives the range and the number sent |

```json
{"error": {"message": "The score has 2 problem(s); fix them and press Render again.",
  "type": "invalid_request_error", "code": "score_problems",
  "problems": [{"place": "key", "sentence": "key 'A minr': unknown mode 'minr'; did you mean 'A minor'? (modes: ...)"},
               {"place": "tempo", "sentence": "300 is out of range (40 to 240)"}]}}
```

Otherwise it submits a compute job (`TWebUISynthJob`, a `TWebUIOutputJob`
with no model) of kind `synth` for a score or `synth_sound` for a sound, titled `Synth · <title>` or `Sound · <name>`,
and answers `{"now_ms", "job"}`. A score renders with
`NeuralDefaultThreadCount` threads (tracks at once); progress has one step
per track, detail `Track 3 of 7: bass`, then `Finishing the piece`, with
`check` then `Checking the piece` (the measuring after the render), and
`Writing the WAV`; Stop ends the render between or inside tracks, and the
check between its measures (each takes at most a few seconds). `result`
holds `stage` (`generating`) and at the end `output`: a WAV (stereo for a
score, mono for a sound, 48 kHz, 16-bit). `settings`: `mode` (`score` or
`sound`); a score's `title`, `seed`, `check` and `bars` (`FIRST-LAST`, only when sent),
or a sound's `sound`, `duration`, `pitch`, `intensity`, `seed`. `info`:
`duration_seconds` (the server rounds the WAV length to the nearest
millisecond), `sample_rate`, `channels`, `peak_dbfs`; a score's also
`loudness_lufs` (target −28 LUFS, null for silence) and `warnings` (sentences:
notes left out, notes outside an instrument's range), and with `check` the
report `check`: the report object (`SynthCheckJSON`; the same members as the
report in `Synth check --json`, without that answer's `command`, `score`,
`bars`, `seed`, `threads` and `file`): `name`, `kind`, `seconds`, `loop`,
`verdict`, `facts`, `findings` [{`topic`, `level` (`ok`, `note`, `fix`),
`text`, `fixes` []}], `sections`, `tracks`, `timings`; plus `text`, the
report in plain words as the program prints it. A silent piece or bar range
has one finding (`silence`, a fix), no advice, and null for the numbers.
The verdict is `fine under narration`, `fine under narration, N notes (...)`
or `needs work: N things to fix (...)`. A score's text is kept
as the companion `score` (`score_url`). Failures: "The server ran out of
memory while making the music. Render fewer bars or fewer tracks.", "The
music was not made (<reason>). Change the score and press Render again.",
"The sound was not made (<reason>)."

### Synth studio: sessions, versions and renders (`/api/synth/studio/...`)

`server/uwebuisynthstudio.pas` serves the [Synth Music Library and
Studio](../README.md#synth-music). It adapts the studio from
schu-video-generator (`src/vidgen/studio_app`, commit `d809763`).
The port uses the prefix `/api/synth/studio/`, so the original
`/api/presets` becomes `/api/synth/studio/presets`. The server accepts JSON
request bodies up to 1 MiB. Successful JSON replies contain `now_ms` and
`result`. `GET library/master` and `GET download` stream files. Refusals
use the usual error envelope with `error.code`.

A **session** holds one piece in
`<data>/synth-sessions/<id>/` ([`ARCHITECTURE.md`](ARCHITECTURE.md)).
The server saves the working draft and its undo history together in
`session.json`. The original score and scores the user keeps have their own
files in `versions/` (`v0001.json`, ...). The server also reads existing
sessions with a separate file for every version. It never reuses a version
number, even after the user removes the highest version.
A `session.json` this server did not write as it is (a field missing or of
another type, a version number that is not a whole number from 1, `current`
or a `parent` naming a version not listed) is 500 `session_unreadable`. Session ids are
made by the server only: `YYYYMMDD-HHMMSS-xxxx` (local time, 4 lower-case hex
digits); any other text is 404 `session_unknown` before a path is built.
Version numbers are whole numbers from 1. Every request about a session
names it: `"session": "<id>"` in a POST body, `?session=<id>` in a GET (the
original keeps one open session in the server instead).

**The session object** (`result.session` of the state below) includes undo
and redo availability. After a save, `takes` lists the project's active
takes in creation order. The server omits the private `last_version` and
`last_take` counters and draft texts from this object.

```json
{"format": 1, "id": "20261216-061502-3fa0", "created": "2026-12-16T06:15:02",
 "preset": "calm", "title": "Calm (template)", "current": 2,
 "versions": [{"number": 1, "parent": null, "origin": "preset", "label": "the calm template",
               "created": "2026-12-16T06:15:02", "starred": false},
              {"number": 2, "parent": 1, "origin": "edit", "label": "typed in the score file",
               "created": "2026-12-16T06:16:40", "starred": false, "draft": true}],
 "redo": [], "revision": 3, "can_undo": true, "can_redo": false}
```

`preset` is the template's name, null for a blank start or imported text.
`origin` is `blank`, `preset` or `text` (version 1), `edit` (typed text or `POST edit`), `check`
(`POST check/apply`), `agent` (a proposal, below) and `variation` (a kept
variation, below). `draft: true` marks a temporary step in the draft history.
`redo` lists the versions undo left, with the next one to restore last.
The server increments `revision` whenever the session changes.
`can_undo` requires a parent and fewer than 50 steps on the redo stack.
`can_redo` requires the last entry in `redo` to be a child of the current version.

**The state** (`result` of load, open, text, edit, undo, redo, current, the
note routes and of `GET session`): `{"session", "score", "notes",
"proposals": [], "revision"}`; `score` is the current version as `GET score`
gives it; `notes` are the session's listening notes placed in it (below);
`proposals` lists the project's proposals oldest first. The server includes
`notes_problem` only when it cannot read `notes.json` (below).

**A version's score** (`GET score`): `{"version": 2, "text": "<the JSON text
as stored>", "blank": false, "outline": {...}, "problems": [], "render_key": "<20 hex digits>"}`;
`problems` is `[{place, sentence}]`, `outline` and `render_key` null when the
text does not read (a stored version always reads; the reader may change in a
later build).

`score.blank` is true only if version 1 has origin `blank` and the selected
score has no active chord part, note or drum hit within its sections.
Changing only the key or tempo keeps a blank score blank. Adding a note
sets `blank` to false and undoing it restores true. A template or text
import always gives false, even for the same silent score.

**The outline** (`song.describe_score`, ported in `neural/neuralsynthedit.pas`)
is what the page shows of a score, in the original's fields and order:
`{"title", "key", "tempo", "time": "4/4", "bars", "loop", "seed", "seconds",
"sections": [{"name", "start" (s, 3 decimals), "bars", "key", "chords": [chord
names], "first_bar" (from 1), "own_progression", "progression", "chord_seconds":
[]}], "tracks": [{"name", "instrument", "instruments"? (when a section plays
another), "plays": "steps" | "chords", "sections": [where it plays], "effects":
[], "steps": "<the steps as written, on one line>" or "chords", "volume",
"pan", "settings" (as written), "kind": "drum" | "note" | "pad", "levels":
{SECTION: [per bar: per step the gain of a hit, 0 a rest, -1 a hold] or null
(chords)}, "spec": <the track as written>}], "sections_written", "progression", "description", "bar_seconds"
(6 decimals), "steps_per_bar"}`. A `progression` is `{"text", "written",
"chords": [{"symbol", "numeral", "name"}]}` (`numeral`: the chord as a Roman
numeral of its section's key, `i(add9)`, `VImaj7`, `bVII`), or null when it
does not read. The outline of all 17 templates equals the original's
(tests/TestNeuralSynthEdit.pas).

| Request | Answer `result` |
| --- | --- |
| `GET info` | `{"default_preset": "momentum", "audition_gain_db": 12.0, "render_version": 2}` |
| `GET patches` | The original's `/api/patches` (`patches.patch_catalog` with `inspector.studio_catalog`): `{"instruments": [{"name", "group", "kind", "plays", "words", "level", "octave" (null: no pitch), "settings": {NAME: {"default", "low", "high", "words", "choices"?, "unit": "Hz" \| "cents" \| "s" \| "bars" \| "beats" \| "dB" \| "", "scale": "log" \| "linear", "integer"}}, "range"?: [low, high], "dynamics"?: true, "slurs"?: true}], "effects": [{"name", "words", "example", "fields": {NAME: {"default", "low", "high", "words", "unit"?, "scale"?, "integer"?}}}]}`; instruments in the original's group order (drums, noises, basses, plucks and keys, leads, brass, organ, strings, percussion, choir, pads); `scale` is `log` for a range in Hz whose top is at least 4 times its bottom; a setting with `choices` has `default` as the index of its choice |
| `GET presets` | The templates as `GET /api/synth/catalogue` lists them, each with `one_line`: the description's first clause (to `:` or a sentence end), cut at a comma to at most 110 characters (`app.one_line`) |
| `GET sessions` | The newest 50 sessions, newest first: `[{"id", "title", "preset", "created", "versions": <count>}]`; a session whose `session.json` cannot be read is left out |
| `GET library` | Search and page through all readable projects, including older sessions |
| `POST library/save` `{"session", "version", "title", "key"?, "revision"?}` | Save a take and return `{"project", "take"}` |
| `GET library/master?session=ID&take=N` | Play the full saved listening WAV, with byte ranges |
| `POST library/update` `{"session", "title"?, "favorite"?, "collections"?, "revision"?}` or `{"session", "take", "title", "revision"?}` | Update a project or rename a take and return `{"project"}` |
| `POST library/duplicate` `{"session", "version"?, "title"?, "revision"?}` | Load a copy of the score as version 1 of a new project and return its state |
| `POST library/trash` or `POST library/restore` `{"session", "take"?, "revision"?}` | Move a project or a single take to Trash or restore it. Both return `{"project"}`. |
| `POST library/purge` | Preview or confirm permanent deletion of one project, one take or all Trash |
| `GET storage` | Read storage totals in bytes across projects, including Trash. See `GET previews` for render outputs. |
| `GET session[?session=ID][&since=N]` | The state; without `session`: `{"session": null, "score": null, "notes": [], "proposals": [], "revision": 0}`; with `since` equal to the session's `revision`: `{"revision": N, "unchanged": true}` |
| `GET score?session=ID[&version=N]` | The score of version N (default: the current one) |
| `POST load` | Start a new session with one source and an optional `title`. See below. |
| `POST open` `{"session"}` | The state of that session |
| `POST validate` `{"text"}` | `{"ok", "problems", "outline"}`: the score read and checked against the renderer's limits; nothing written, nothing rendered |
| `POST text` `{"session", "version"?, "text"}` | Text that reads becomes the next version after `version` (default: the current one), origin `edit`, label `typed in the score file`, and the current one: `{"ok": true, ...the state}`; the same text as that version: `{"ok": true, "unchanged": true, ...the state}`; text with problems writes nothing: `{"ok": false, "problems", "outline": null}` (the page keeps it as a draft) |
| `POST edit` `{"session", "version"?, "ops", "label"?, "dry_run"?}` | Below |
| `POST undo` `{"session"}` | Back to the current version's parent, which then is current (the version left goes on `redo`); at the first version nothing changes |
| `POST redo` `{"session"}` | Forward to the last version of `redo` when it is a child of the current one; else nothing changes |
| `POST current` `{"session", "version", "revision"?}` | The server checks an optional project `revision` before switching versions. On mismatch it returns 409 `project_changed` and leaves the current version and `redo` unchanged. Switching clears `redo` unless the target is the next redo step, in which case the server removes just that step. |
| `POST version` `{"session", "version", "label"?, "starred"?}` | Renames (runs of white space become one space; 1 to 120 characters) and / or stars a version: `{"session"}` |
| `POST history/cleanup` `{"session", "dry_run": true, "versions"?}` or `{"session", "plan", "versions"?}` | Preview or confirm removal of history, as described below |
| `POST render` `{"session", "version"?, "section"?, "mute"?, "narration"?, "variation"?}` | Below |
| `POST check` `{"session", "version"?}` | Below |
| `POST check/apply` `{"session", "version", "key", "edit"}` | Below |
| `GET spectrogram?session=ID&key=KEY` | Below |
| `POST export` `{"session", "version"?, "format", "mix"?, "mute"?, "section"?, "length"?, "count"?, "level"?}` | Download the score, full mix or listening mix as described below |
| `GET download?session=ID&name=NAME` | Below |
| `POST notes` `{"session", "version"?, "seconds", "text"}` | Below |
| `POST notes/update` `{"session", "id", "text"?, "status"?, "delete"?}` | Below |
| `POST ask` `{"session", "version"?, "revision"?, "change"?, "for_narration"?, "dry_run"?, "prompt_key"?}` | Preview or save a prompt (Ask an AI agent below) |
| `GET ask?session=ID` | Latest saved request and prompt, or null |
| `POST proposal/paste` `{"session", "reply", "request"?, "revision"?}` | Below |
| `POST proposal/decide` `{"session", "id", "keep", "revision"?}` | Below |
| `POST variations` `{"session", "version"?, "shuffle"?}` or `{"session", "batch", "letter", "shuffle"?}`; `GET variations?session=ID[&batch=bNNNN]` | Below (Variations) |
| `POST variations/keep` `{"session", "batch", "letter"}` | Below (Variations) |
| `GET previews` | Storage for temporary previews across all sessions |
| `POST previews/limit` `{"limit_bytes": 262144000}` | Save the byte limit, trim temporary previews and return the new storage totals |
| `POST previews/clear` `{"dry_run": true}` or `{"plan": "..."}` | Preview or confirm removal of all idle temporary previews |
| `GET disk?session=ID` | Below (Clean-up) |
| `POST cleanup` `{"session", "dry_run": true}` or `{"session", "plan"}` | Below (Clean-up) |

**Start a project.** `POST /api/synth/studio/load` accepts exactly one
source. Each successful call returns a new session's state. The server
checks the score before creating the session.

| Request body | Version 1 |
| --- | --- |
| `{"blank":true}` | `blank`, label `Blank score`. One piano track plays four bars of rests in section `main`, C major, 120 BPM. The server needs no template files. |
| `{"preset":"calm"}` | `preset`, label `the calm template`. The server loads the named template. |
| `{"text":"<JSON score text>"}` | `text`, label `the score given`. Send the [score](../../examples/Synth/SCORE-FORMAT.md#1-a-minimal-score) as a string. |

Any source accepts a project `title` of up to 120 characters. For a blank
start the server collapses whitespace and defaults to `Untitled <session id>`.
For a template or text import it defaults to the score title, then the
template name, then `untitled`. The project title leaves the score text intact.

**Library.** Each session is a project. `GET library` reads existing sessions
without changing them. The server skips unreadable sessions. It filters and
sorts the whole list before returning a page. For example, a request to
`GET library?q=beat&view=saved&sort=title&offset=0&limit=10` can return this
`result`.

```json
{"offset":0,"limit":10,"total":1,"collections":["Sketches"],
 "projects":[{"id":"20261216-061502-3fa0","title":"Beat","preset":null,
  "created":"2026-12-16T06:15:02","updated":"2026-12-16T06:18:00",
  "revision":4,"current":3,"versions":3,"draft":true,"seconds":4.0,
  "favorite":true,"collections":["Sketches"],"trashed":false,
  "takes":[{"id":1,"version":2,"title":"First mix","created":"2026-12-16T06:16:00","trashed":false,
   "key":"0123456789abcdef0123","seconds":4.0,"samples":192000,"channels":2,
   "available":true,"url":"/api/synth/studio/library/master?session=20261216-061502-3fa0&take=1"}]}]}
```

| Query field | Meaning |
| --- | --- |
| `q` | Case-insensitive substring in a project title, preset name, collection or take title |
| `view` | `all` (default), `saved` (at least one active take), `drafts` (no active take of the current version), or `trash`. A project with a saved take and a newer draft appears in both `saved` and `drafts`. |
| `favorite`, `collection` | `favorite=true` selects favorites. Omit it or use `false` for all. `collection` matches one exact name. |
| `session` | Restrict the list to one project id |
| `sort` | `newest` (default, latest update first) or `title` (ascending), with project id as the tie-breaker |
| `offset`, `limit` | Skip `offset` matches (default 0), return up to `limit` projects (1–100, default 20) |

`total` counts all matches. The top-level `collections` lists distinct names
across projects before text and category filters. Dates use server local time.
For older sessions the server uses the last version date as `updated`.
`seconds` gives the current take's duration or the current score's duration
in bars converted to seconds, or null if the server cannot read the score.
`draft` here describes whether the user saved the current version as a take.
The version's own `draft` flag describes where the server stores the score.

Each save creates a named take with a permanent version number and a positive
integer take id within the project. The server lists the newest take first.
It writes the editable score to `versions/`, marks its entry `kept: true`,
and keeps one full listening WAV per render key in the project's `masters/`
folder. It reuses that master across versions with the same key. Preview
eviction and history cleanup leave both files intact. A take always plays
the whole mix even if the last preview played a section or muted a track.
The server returns 409 `render_missing` when it needs a preview. Call
`POST render` for that version, wait for the job to finish and retry the save.
Play `take.url` directly. The server checks the stored take id, key, WAV header
and size. It reports `available: false` and playback returns 404 `master_unknown`
if the master is missing or damaged. An unknown take gives 404 `take_unknown`.
After an interrupted save, check the project for the take before retrying.
The server reuses an unreferenced master only if it matches the full
listening preview byte for byte. Otherwise it leaves the file in place
and returns 500 `master_not_saved`.

Library POST requests accept the project's last seen `revision`. Save also
accepts the render `key`. A mismatch returns 409 `project_changed`. Refresh
the project before retrying. Save requires an explicit `version`. Duplicate
uses the current version by default and copies only its score through `load`
as text. Even a copy of a blank score starts with origin `text` and
`score.blank: false`.
Update accepts a boolean `favorite` and replaces the project's `collections`
with up to 32 names (`[]` clears them). Titles and collection names contain
1–120 characters after whitespace normalization. Renaming a take changes
only its title. To read a take's score, use `GET score` with its `version`.
To edit it, send the take's `version` and the project's last seen `revision`
to `POST current`. Further edits create new versions.

**Trash.** The server keeps a project or take in Trash until the user restores
it or confirms permanent deletion. Moving it updates the project's revision
and leaves its files in place. Omit `take` to move the project with all its
takes. Supply a positive integer `take` (1–2147483647) to move a single take
in an active project. The response shows the updated project with its active
takes, or all its takes if the whole project is in Trash.

`GET sessions` and the normal Library views omit projects in Trash. Session
and edit requests for those projects return 404 `session_unknown`. Normal
views, search and session state also omit individual takes in Trash.
`GET library?view=trash` lists each affected project once, with the same
filters and page limits as the other views. A project with `trashed: true`
includes all its takes. A project with `trashed: false` here lists only
its individually trashed takes. The take's own `trashed` flag persists
across project moves. Restore the whole project first to manage individual
takes. The user can play a master in Trash through its existing URL.

**Permanent deletion.** Send `POST library/purge` with `"dry_run": true` and
one selection. Use `{"session":"ID"}` for a project in Trash,
`{"session":"ID","take":2}` for a trashed take of an active project, or
`{"all":true}` for all Trash across all pages. Both single selections also
accept `revision`. Supply either `session` or `"all":true`. With `"all":true`
the server skips unreadable projects and returns an empty `remove` list
if it finds nothing in Trash. The preview returns the following fields in
`result`.

```json
{"dry_run":true,"plan":"…","projects":0,"takes":1,"bytes":0,"files":0,
 "remove":[{"session":"20261216-061502-3fa0","title":"First mix",
            "take":2,"revision":7,"files":0,"bytes":0}]}
```

Each `remove` entry names one project (no `take` field) or one take.
`takes` includes the takes within whole projects. The server counts each
master once. A take contributes no file bytes if another take outside the
selection still uses the master. Removing an individual take preserves its
score and history. Removing a project also removes its session record, scores,
drafts, notes, proposals, hand-off, inbox proposals, variations, checks and
server exports. The server leaves unrelated files, temporary files, links,
render outputs and browser downloads alone. A render can include both
audio and a score copy. See [Temporary previews](#temporary-previews).

To confirm, send the same selection with `"confirm":true` and the returned
`plan` in place of `dry_run`. The server checks the selection, project data
and file list again. A successful response repeats the preview with
`dry_run: false` and adds `files_left`, the count of listed files the server
left in place. If a file removal fails, the server stops removing files
from that project and keeps the project or selected takes in Trash for
retry. Other projects can still complete. The server cannot recover files
it already removed. Refresh the Library and storage totals after a failure
and preview the remaining items again. The byte estimate sums file lengths
and excludes filesystem overhead and changes to a surviving session record.

**Project storage.** `GET storage` reads all readable projects without
changing them. It returns six integer fields in bytes. `total_bytes` sums
the other five. The server counts each recognized regular file once and
skips links, unknown names, unreferenced masters and unlisted version files.

| Field | Files |
| --- | --- |
| `saved_bytes` | Listening WAV masters with at least one active take |
| `session_bytes` | Session records including drafts and metadata, version scores, notes, hand-offs, proposals, inbox entries and variations |
| `check_bytes` | Check reports and spectrograms |
| `export_bytes` | Server copies of exported scores and audio |
| `trash_bytes` | All recognized files of projects in Trash, plus masters used only by individually trashed takes |

Use `GET previews` separately for temporary previews and legacy renders.
The server applies no automatic size or retention limit to project files
or Trash. The 1 MiB request limit also applies to the Trash routes.

**Draft history.** The server normalises score line endings to `\n` and
accepts JSON scores (`examples/Synth/SCORE-FORMAT.md`). Each successful
change through `text`, `edit` or `check/apply` saves one working draft with
up to 50 steps of undo or redo. Editing after an undo clears redo and starts
a branch. The server retains recent drafts on other branches within the same
limit and favours the active branch. Starring or renaming a draft, pinning
a note, saving an agent request, creating a proposal or starting a variation batch
keeps the referenced score in `versions/`. Automatic trimming only drops
temporary draft steps. Existing files stay until the user confirms removal.

**Removing history.** Send `POST history/cleanup` with `session` and
`"dry_run": true`. Add `"version": 4` or `"versions": [3, 4]` to select
specific versions. Omitting both selects the whole history, including
older sessions' separate score files. The server returns
`{dry_run, plan, remove: [{number, label, draft, bytes}], protected: [{number, reason}], bytes}`.
The byte counts measure score text, excluding session metadata. The server
protects the original and current scores, starred, renamed and kept scores,
and references in notes, proposals, the last hand-off, the inbox and
variation batches. It skips missing files and links.

To confirm, send the same selection and `plan` without `dry_run`.
The server checks the revision and the preview again under the session lock,
including the contents of the current score and every score it would remove.
If the server cannot read or validate the current score, it refuses cleanup
with 409 `history_unreadable` so you can recover an earlier score.
On success it updates parents and redo, saves the new history, then deletes the listed
score files. The response adds the new `state` and `files_left`, the count
of files the server could not delete. This operation permanently removes
the selected history. It leaves renders, exports and other sessions alone.

**`POST edit`** applies `ops`, a list of operations (`app._apply_ops`, in
order), to version `version` (default: the current one). The operations are
those of `Synth edit` ([`examples/Synth/README.md`](../../examples/Synth/README.md#commands)):
`set`, `delete`, `insert`, `rename`, `unset` on a path; `add_track`,
`delete_track`, `add_section`, `remove_section`, `rename_section`;
`change_instrument`, `play_mode`, `section_plays`. A result that reads becomes
the next version (origin `edit`, its parent the version edited, label
`label` or the operations' labels joined by `; `, at most 120 characters) and
the current one: `{...the state, "ok": true, "labels": [one per operation; none
for a song or track operation that changed nothing],
"edit_notes": [what an operation changed besides, e.g. "keeps tone, ring",
"decay 0.06 → 0.1 (bell's range is 0.1 to 3)"]}`. The same score (the same
JSON, whatever the layout): `{...the state, "ok": true, "unchanged": true,
"labels", "edit_notes"}`, no version. With `"dry_run": true`, or when the
result has problems, nothing is written: `{"ok", "problems", "outline" (null
with problems), "notes", "labels", "text"}`. The version is written with 2
spaces of indent and its keys in their order (the templates' layout): a
version typed in another layout comes back in this one; only the values are
kept. An operation that cannot apply is 400 `edit_refused` with the
original's sentence (`Edit: tracks.nope: nothing there to delete.`); nothing
is written. At most 1000 operations in one request (400 `ops_invalid`; the
original has no limit). Path operations work on any version that is JSON
(they can mend one that does not read); the song and track operations need a
score that reads, as in the original. The operations run outside the store's
lock; an edit of the current version (no `version`) whose session moved on
meanwhile is computed again, at most 3 times, then 409 `session_busy`. A
number beyond 64 bits in `ops` keeps its digits (the request is read again by
the score reader for this).

**`POST render`** plays version `version` (default: the current one) of a
session. The render's cache key `key` is the SHA-1 (first 20 hex digits) of
the score's canonical JSON (the text parsed and written out again: white
space and layout do not count, key order does, since the order of tracks is
the order they are mixed in), the render version (`render_version`, bumped
when the same score renders otherwise), the server's build (its compile date
and time: **a rebuilt server renders again** instead of serving a render an
older engine made) and the render options. When an
output of kind `synth_render` with that key is kept, the answer comes from
it at once, with no task:

```json
{"now_ms": ..., "result": {"version": 1, "variation": null, "key": "1f0c...", "muted": [],
  "narration": false, "cached": true, "url": "/files/synth_render/<id>.listen.wav",
  "seconds": 4.0, "samples": 192000, "loop": true, "audition_gain_db": 12.0,
  "warnings": [], "render_seconds": 0.41, "pass_samples": 192000, "bar_samples": 96000,
  "loudness": -28.0, "mix_gain": 0.61, "meter_seconds": 0.05,
  "meters": {"kick": [-14.2, -31.0, ...], ...}, "facts_pending": false,
  "section": null, "output": {...the output item...}, "job": null}}
```

The renderer applies the linear gain `mix_gain` to target −28 LUFS. For a
silent score the server returns a link to a silent WAV, `loudness: null`
and `mix_gain: 1`. The server reports each track's level in `meters` every
`meter_seconds` (50 ms) from the piece's start. `SynthMeterLevels` (the
original's `stems.meter_levels`) measures each stem in dBFS after applying
`mix_gain` and the listening gain, before the master filter. It rounds to
one decimal place with a floor of −60 dBFS.

Otherwise the answer is `{"version", "variation": null, "key", "muted": [],
"narration": false, "cached": false, "section": null or {"name"}, "job":
<the job>}`: a compute task (`TWebUISynthStudioRenderJob`, kind
`synth_render`, title `Synth · <title>`, the progress of `POST /api/synth`;
no check: it is asked for apart, below). The page follows the job (`GET /api/jobs/<id>`) and, when it
is done, asks again: the same request then answers from the cache.

**Fast re-render** (`stems.py`, `neural/neuralsynthstems.pas`): the server
keeps every track's stem (the track played alone, before the master filter
and the level) in memory under a key of exactly what its sound depends on:
the score's shared fields (all top-level keys but `title`, `description`,
`master` and `tracks`), the track's own spec and name, and, for a track that
ducks under another, that track's `steps`, `accent`, `play`, `rest`, `only`
and its sections' `steps` and `accent`; plus the stem version and the
server's build. A render task mixes the kept stems and renders only the
tracks whose key is new; a track whose only change is its `volume` (one
number for the whole track, no section setting one) has its kept stem
scaled instead. The mix of kept stems equals the full render bit for bit
(summed in the same order; tests/TestNeuralSynthStems.pas on the 17
templates). The stems take two channels of 8-byte samples (a minute: 46 MB);
the least recently used go past 768 MB (the original's budget); when one
score's stems do not fit together, they are kept only as room allows. A
restarted server renders them again. `info` of the output adds `mix_gain`,
`meter_seconds`, `meters`, `stems_rendered` and `stems_scaled` (the tracks
rendered and scaled by that task).

**`mute`**: a list of track names left out of what plays (mute and solo are
the page's: it sends the tracks not heard); names that are not tracks are
left out, the rest sorted (`muted` in the answer). It never changes the
score. With a kept render, the answer comes at once from the listening mix
`<id>.m<tag>.listen.wav` (tag: the first 10 hex digits of the SHA-1 of the
names joined by commas; the original's `app.mute_tag` takes SHA-256, the
port keeps SHA-1 as for its other keys): the other tracks' kept stems
summed, through the master filter, at the whole piece's `mix_gain` and
length with the same fades (muting a track never makes the rest louder),
made on the HTTP thread the first time, outside the lock other renders wait
on (then `timing: {"listening_mix", "total"}` in seconds; a second request
for the same mix meanwhile waits for it) and kept beside the render. When a stem it needs is no
longer kept, the answer is a task instead (`TWebUISynthStudioMixJob`, kind
`synth_render`, title `Synth · <title> without <names>`) that renders the
missing stems and writes the mix; the page follows it and asks again. With
`section`, the section is cut from the listening mix
(`<id>.m<tag>.s<N>.listen.wav`). A
request for a key whose task is still queued or running gets that task, not
a new one. **Newest request wins**: a new render request of a session, also
one answered from the cache, drops that session's older render still waiting
in the lane when no other session waits on it (several sessions asking for
one key share its task; two pages of one session cannot be told apart). The
dropped task ends `cancelled` with `result.superseded` true; any other
cancelled studio render was stopped with Stop. A render already running goes
on (the original never stops a render). The Activity panel keeps a row per
studio render (linking to `#synth-music`) and announces none of them.

The output (`GET /api/outputs/synth_render/<id>`) is that of `POST
/api/synth`, with `settings` `mode`, `title`, `seed`, `check` (always false),
`session`, `version`, `render_key`. The output has two WAVs. `url` points
to the full piece at the Video level (−28 LUFS). `listen_url` points to
the listening WAV that Studio plays and Save to Library keeps. The server
adds 12 dB for level-matched A/B playback and clips at full scale. Only
new Listening downloads apply the −1 dBTP ceiling.
`info` adds `render_key`, `seconds`,
`samples`, `first_sample`, `loop`, `audition_gain_db`, `pass_samples`,
`bar_samples`, `render_seconds`. The studio sets `settings.temporary_preview`
to true on new renders. Playing the score again recreates a missing preview.

`section` (a section's name) answers, from a kept render, `url` of that
section's cut of the listening WAV (`<id>.s<N>.listen.wav`, N its position
from 1, cut once on the HTTP thread, bit-exact, as `app._slice_wav`) and
`"section": {"name", "start", "seconds"}` (seconds from the piece's start;
the last section runs to the end of the render, tails included).

**`POST check`** checks version `version` (default: the current one) as
`Synth check` does (`neural/neuralsynthcheck.pas`, the original's
`check.check_score`), from the stems the server keeps (a stem no longer kept
is rendered again). A check kept for the version's render key answers at
once: `{"status": "done", "version", "key", "format": 1, ...the report
(SynthCheckJSON: name, kind, seconds, loop, verdict, level, facts, findings,
sections, tracks, timings), "text": "<the report as Synth check prints it>",
"spectrogram": {"rows", "columns", "hop", "px_per_second", "top_hz",
"bottom_hz", "low_db", "high_db", "voice_limit_db"} or null}`. Each finding
carries `edits`: `[{"id": "<finding>.<k>", "fix": <the index of its line in
fixes>, "label": "lower bass by 3 dB", "ops": [edit operations]}]`, the
advice that is mechanical, as the original's `checks.report_doc`
(tests/TestNeuralSynthCheck.pas compares them with the original's on 7
scores). Otherwise the answer is `{"status": "pending", "version", "key",
"job"}`: a compute task (`TWebUISynthStudioCheckJob`, kind `synth_render`,
title `Synth · checking <title>`) that writes the check into the session's
folder (`checks/<key>.json`, and `checks/<key>.spectrogram`: rows × columns
bytes, row 0 the top); the page follows it and asks again. A request for a
key whose check is queued or running gets that task. **Newest wins**: a
check request, or a render request, of another key stops that session's
older check, waiting or running (`result.superseded` true; a running one
stops at its next step, one already writing its files is kept). Version with problems: 400 `score_problems`.

**`POST check/apply`** applies the advice `edit` (an `id` of a finding's
`edits`) of the check `key` of version `version`: the operations as `POST
edit` would, a new version after `version` with origin `check` and label
`check: <the edit's label>` (the original's), the current one; the answer is
`POST edit`'s. Refused: 400 `version_missing`; 409 `check_stale` when `key`
is not version `version`'s render key (`That advice was for other notes than
version N's; check it again.`); 404 `check_not_kept`; 404 `advice_unknown`.

**`GET spectrogram`** gives the levels of a kept check's spectrogram:
`{...the check's "spectrogram" object, "key", "levels": "<base64 of rows ×
columns bytes>"}`. Row r is the frequency `top_hz × (bottom_hz /
top_hz)^(r / (rows - 1))` (200 rows from 16 kHz to 30 Hz), column c the
frame centred at `c × hop` samples (`px_per_second` columns a second); a
byte v is `low_db + v / 255 × (high_db - low_db)` dB (-105 to -30, clipped),
the original's `measure_frames` image (TestNeuralSynthCheck compares the dB
before this rounding: within 1e-3 dB). The page draws it in its theme's
colours. 404 `check_not_kept` for a key with no kept check, 400
`session_missing`, 404 `session_unknown`.

**`POST export`** (`exports.py`, `app.export`; `neural/neuralsynthexports.pas`)
makes a file of version `version` (default: the current one) in the
session's `exports/` folder. Choose a `format` of
`json` (the version's text as stored; the original's `yaml`), `mid` (a
standard MIDI file, see below), `wav`
(16-bit, 48 kHz) or `mp3` (the WAV through ffmpeg, LAME VBR quality 2, as
every "Save as MP3"). Omitting `mix` or sending `"mix":"full"` exports the
whole piece with every track, regardless of `mute` and `section`.
The server reads full audio from the version's kept render (the WAV
at -28 LUFS, read back from its 16 bits): `length` `once` (default: the
render as it is, a loop's one pass or a one-pass piece with its tails),
`loops` (`count` passes of a loop, joined without a seam: a loop's render
wraps its tails into its start) or `seconds` (`count` seconds, looped as a
video loops it, a one-pass piece then silent; faded out linearly over the
last 2 s, at most a quarter of the length, when the music goes on past the
end); `level` `video` (default, -28 LUFS, the render's level, gain 1) or
`listening` (+12 dB to -16 LUFS, the gain lowered so that the true peak
stays at most -1 dBTP), clipped at full scale. Limits: `count` loops a
whole number from 1 to 64 (the original's `MAX_LOOPS`), and at most 600 s
in all; `count` seconds from 1 to 600 (600 s is the score's own limit,
`csSynthMaxSeconds`, the original's `MAX_SECONDS`). The file name is the
original's `exports.file_name`: `<slug>-v<N>.<json | mid>`, or
`<slug>-v<N>-<once | Kloops | Ss>-<level>.<wav | mp3>` (slug: the score's
title, else the session's, lower-case letters and digits with other runs
as `-`, at most 40 characters, `piece` when empty; a `.` in the seconds is
`_`: `momentum-v3-12_5s-video.wav`); a file of that name is replaced. Files
are written as `<name>.part` and renamed (the MP3's WAV as
`<name>.wav.part`, deleted after). One export is made at a time, on the
HTTP thread (the original makes it under its render lock); a 10-minute MP3
takes some seconds. The answer: `{"url":
"/api/synth/studio/download?session=ID&name=NAME", "name", "format",
"version"}` for `json` and `mid`; for audio also `"seconds", "samples", "length",
"count" (null for once), "level", "level_words", "gain"` (the linear gain
applied to the render) `, "loudness"` (LUFS, integrated) `, "true_peak"`
(dBTP) `, "warnings"` (the render's) `, "export_seconds"`.
Refused: 400 `format_invalid`, `length_invalid`, `level_invalid`,
`count_invalid` (not a number); 400 `export_refused` (loops of a one-pass
piece, a count outside its range, more than 600 s; the original's
sentences, "save" for "export"); 400 `score_problems` (audio or MIDI of a
version with problems); 409 `render_missing` (no kept render of the version: play
it first); 409 `ffmpeg_missing`, `mp3_encoder_missing` (as `POST
/api/outputs/<kind>/<id>/mp3`); 500 `mp3_failed`; 500 `export_not_saved` (the file could not be written: the sentence names the folder and the cause); 503 `stopping` (the server is stopping).

**MIDI.** `SynthScoreMidi` of `neural/neuralsynthmidi.pas` writes the notes,
tempo and General MIDI instruments of one pass of the full piece. The file has
no sounds, effects, fades or pad `sub` bass, and more than 15 pitched tracks
share channels. The server needs neither a render nor ffmpeg, and ignores
`length`, `count`, `level`, `mute` and `section`, as for `json`. It converts
the score before it takes the export lock, because a very dense score takes
seconds.

**Listening mix downloads.** To download what Studio plays, call `POST render`
with the current `version`, `mute` and/or `section`. Wait for `cached: true`,
then send the same selection to `POST export` with `"mix":"listening"`.
This request creates a WAV with two passes of the entire intro without the kick.

```json
{"session":"20261216-061502-3fa0","version":2,"format":"wav","mix":"listening",
 "mute":["kick"],"section":"intro","length":"loops","count":2,"level":"listening"}
```

- Send the track names Studio leaves out in `mute`. For solo, include every
  track outside the solo group and any muted tracks. Muting all tracks gives
  silence. The server keeps the gain of the original piece.
- Send the name of the looped section in `section`. The download starts at
  the first sample of that section, regardless of the playhead. The last
  section includes the render's tails. `once` gives one pass. `loops` and
  `seconds` repeat the exact cut even for a one-pass score, with no crossfade
  at the join. The same count limits and final fade for `seconds` apply.
  Without a section the score's loop setting controls repetition.
- `mix` selects the audio. `level` controls its gain. The server reads the
  exact 16-bit preview WAV, including any clipping. It removes the preview's
  12 dB boost before applying the usual export gain (`gain` in the reply).
  The `video` level is 12 dB quieter than the preview. The `listening` level
  matches the preview up to the −1 dBTP ceiling before encoding. The server
  does not normalize the selection to a new loudness target.
- The reply adds `"mix":"listening"`, sorted `muted` names and `section`
  (`null` or the render's `{"name","start","seconds"}`). The filename adds
  `-mix<10 hex digits>` before the extension to distinguish the selection.
  Exports leave the score, full download and Library masters unchanged.

The server requires an explicit current version (400 `version_missing`,
409 `project_changed` for another version). Keep a variation first
(400 `variation_invalid`). It rejects an unknown mix, a listening mix
with JSON or MIDI, or a listening mix with neither muted tracks nor a section
(400 `mix_invalid`). It also rejects unknown track names (400 `mute_invalid`)
and unknown sections (400 `section_unknown`). If the exact preview is
missing or fails its WAV header or length check, the server returns
409 `render_missing`. Render the same
selection again and retry. The server never substitutes the full mix.

**`GET download`** sends a file of the session's `exports/` with
`Content-Disposition: attachment` (also on a 206 range answer) (the original's `/download/<name>`);
`name` must be a name the studio writes (the original's `EXPORT_NAME`,
`json` for `yaml`, and `mid`, sent as `audio/midi`), else 404 `export_unknown`; a name not there (or still
`.part`) is a plain 404.

**Listening notes** (`notes.py`, `app.add_note` / `app.update_note`; where a
note sits is `neural/neuralsynthnotes.pas`, tests/TestNeuralSynthNotes.pas
compares it with the original's on 90 placements). A session's notes are
`notes.json` in its folder, `{"format": 1, "next", "notes": [...]}`, written
as `notes.json.part` and renamed, under the store's lock. `POST notes` pins
a note at moment `seconds` of version `version` (default: the current one):
`{"id": "n3", "text", "seconds", "bar", "beat", "section", "bar_in_section",
"frac", "version", "created", "status": "open", "answers": []}` (bar and
beat from 1; `frac` the point in the bar, 0 to 0.999; a moment past the
last bar is the last bar's end); the answer is the state plus `"note":
"<id>"`. An optional `request_id` (1 to 64 characters) makes `POST notes` safe
to repeat: while the note it pinned exists, the same `request_id` pins no
second note. The same words answer the state and that note unchanged; other
words replace its text. `notes.json` keeps the `request_id`; no answer
carries it. `POST notes/update` changes a note's `text` and / or `status`
(`open`, `resolved`), or deletes it with `"delete": true`; the answer is the
state. Both bump the session's `revision`. The words: runs of white space
become one space; 1 to 500 characters (the original's `MAX_NOTE_CHARS`).
In every state each note carries `"at": {"seconds", "bar", "beat",
"section", "bar_in_section", "frac", "moved"}`, its place in the current
version (as the original's `NoteBook.shown`): the same bar of its section
(found by name) and the same point in the bar; when the section is shorter
now, its last bar (`moved`: "the chorus is 2 bars now: moved to its last
bar"); when no section has that name (removed or renamed), the same bar of
the piece or its last bar ("the chorus is gone: kept at bar 7 (in the
drop)"); else, when the bar number changed, "was bar 3 on v1; the sections
before it changed length"; otherwise `moved` is null. A current version
with problems shows the notes as made: `at` is then `{"seconds", "bar",
"beat", "section", "moved": null}`, without `bar_in_section` and `frac`. A
moment past the last bar is the last bar's end (as the original: `seconds`
is not refused for its size). A `notes.json` that cannot be read does not
block the session: every state then has `"notes": []` and `"notes_problem":
"<the sentence of 500 notes_unreadable>"` (the page shows it in the Notes
tab), while adding or changing a note is refused with that 500. Limits: at most 1,000 notes at once
(this port's: every state answer carries them all), ids `n1` to `n99999`
(the original's `NOTE_ID`; past it 409 `notes_full`), the 1 MiB body.
Refused: 400 `seconds_missing`, `seconds_invalid` (not a finite number),
`note_invalid` (no words, more than 500 characters), `text_missing`,
`request_id_invalid` (not text, empty or more than 64 characters),
`score_problems` (the version has problems), `note_refused` (the score has
no sections to pin a note to; not reached by a score that reads),
`status_invalid`, `delete_invalid` (`delete` neither true, false nor null),
`note_change_missing` (an update with no `text`, `status` or `delete:
true`); 404
`note_unknown`; 409 `notes_full`; 500 `notes_unreadable` (a `notes.json`
this server did not write; the sentence names it), `notes_not_saved`.
Differences from the original: `/api/notes` is `POST notes` and
`/api/notes/update` is `POST notes/update` with `session`; an unknown note
is 404 (the original's 400); the original has no limit on the number of
notes and no `request_id`.

| Status, `code` | When |
| --- | --- |
| 400 `session_missing`, 400 `session_invalid` | no `session`, or not text |
| 404 `session_unknown` | not an id the store made, or no such session |
| 500 `session_unreadable`, `version_unreadable`, `session_not_saved`, `version_not_saved` | a file of the session could not be read or written, or `session.json` is not as this server writes it; the sentence names the file |
| 500 `section_not_saved` | the section's cut of a kept render could not be written (the render was deleted meanwhile, or the disk refused); playing again renders anew |
| 400 `version_missing` | `current` or `version` without `version` |
| 400 `version_invalid` | `version` is not a whole number from 1 (text, `1.5`, `0`) |
| 404 `version_unknown` | the session has no such version |
| 400 `load_needs_one` | `load` requires exactly one of `preset`, `text` or `blank: true`. `blank: false` supplies no source. |
| 400 `blank_invalid`, `for_narration_invalid` | `load` expects a boolean for `blank` and `ask` expects a boolean for `for_narration`. Both reject explicit nulls. |
| 404 `preset_unknown` | not a template's name (the sentence names the nearest), or no template folder (the sentence says where the server looked) |
| 400 `preset_invalid`, `text_invalid`, `title_invalid`, `label_invalid`, `section_invalid` | the field is not text (`label_invalid` also: empty or longer than 120 characters; `title_invalid` also: longer than 120 characters) |
| 400 `text_missing` | validate or text without `text` |
| 400 `ops_invalid` | edit whose `ops` is missing, not a list, or empty |
| 400 `edit_refused` | an operation of edit cannot apply (the sentence is the original's) |
| 400 `dry_run_invalid` | `dry_run` is not true or false |
| 400 `change_invalid`, `prompt_key_invalid` | `ask` expects strings for `change` and `prompt_key` when present. The change can have up to 4,000 Unicode code points after trimming. |
| 409 `prompt_changed` | The supplied `prompt_key` differs from the current prompt's key. Preview again before saving. |
| 409 `session_busy` | an edit of the current version found it moved three times |
| 400 `revision_invalid`, 409 `project_changed` | Send a nonnegative integer for the revision. Refresh the project before retrying a change after a revision or render key mismatch. |
| 409 `takes_full`, 500 `master_not_saved` | The project ran out of take ids, or the server could not verify or store a master. |
| 400 `take_invalid`, `selection_invalid`, `plan_missing`, `confirm_missing` | Choose a project or take, or use `all: true` alone for Empty Trash. Permanent deletion needs a plan and explicit confirmation. |
| 409 `project_trashed`, `trash_changed`, `project_busy` | Restore the whole project before changing an individual take. Refresh a stale selection or preview. Wait for active renders, checks, variation batches or file streams to finish. |
| 400 `starred_invalid` | `starred` is not true or false |
| 400 `score_problems` | `load` and `render` list score problems in `error.problems` as `{place, sentence}`. When the score lacks a valid outline, `ask` and `notes` report the version in the error message and omit `error.problems`. |
| 400 `section_unknown` | The requested version has no such section for playback or export. |
| 400 `mute_invalid` | `mute` must list track names. Listening mix downloads require every name to match a track. |
| 500 `mix_not_saved` | the listening mix could not be written beside its render (deleted meanwhile, or the disk refused) |
| 400 `narration_not_available` | `POST render` rejects any `narration` value except `false` or `null`. Omit this field for normal playback. |
| 400 `variation_invalid` | Render expects `<batch>/<letter>` like `b0001/a`. Listening mix downloads require a score version. |
| 400 `shuffle_invalid`, `batch_invalid`, `letter_missing`, `letter_invalid`, `variations_refused`, `nothing_to_vary`, `candidate_problems`; 404 `batch_unknown`, `candidate_unknown`; 409 `batches_full`; 500 `batch_not_saved` | variations, variations/keep, render of a variation: below |
| 400 `since_invalid` | `since` is not a whole number from 0 |
| 400 `key_missing`, `key_invalid`, `edit_missing`, `edit_invalid` | check/apply without `key` or `edit`, or not text |
| 409 `check_stale`; 404 `check_not_kept`, `advice_unknown` | check/apply, spectrogram: above |
| 400 `format_invalid`, `mix_invalid`, `length_invalid`, `level_invalid`, `count_invalid`, `export_refused`; 409 `project_changed`, `render_missing`, `ffmpeg_missing`, `mp3_encoder_missing`; 500 `mp3_failed`, `export_not_saved`; 404 `export_unknown` | export, download: above |
| 400 `seconds_missing`, `seconds_invalid`, `note_invalid`, `note_refused`, `status_invalid`, `delete_invalid`, `note_change_missing`, `id_missing`, `id_invalid`; 404 `note_unknown`; 409 `notes_full`; 500 `notes_unreadable`, `notes_not_saved` | notes, notes/update: below |
| 400 `plan_missing`, `dry_run_invalid`; 409 `cleanup_changed` | cleanup: below |
| 400 `plan_missing`, `dry_run_invalid`, `version_invalid`, `versions_invalid`, 404 `version_unknown`, 409 `history_changed`, `history_unreadable` | `history/cleanup` needs a valid selection and a current preview. If a reference file fails to load, the server refuses cleanup. |
| 400 `ask_first`, `request_invalid`, `reply_missing`, `reply_invalid`, `reply_no_score`, `reply_too_large`, `score_unchanged`, `explanations_invalid`, `keep_invalid`, `proposal_decided`, `proposal_invalid`, 404 `proposal_unknown`, 409 `request_changed`, `proposal_current`, 500 `proposals_unreadable`, `proposals_not_saved`, `request_not_saved` | See ask, proposal/paste and proposal/decide below. |
| 405 | a GET address asked with POST, or the other way round |
| 404 | another address below `/api/synth/studio/` |

**[Ask an AI agent](../README.md#review-a-score-proposal)** uses `POST ask`
to preview or save a prompt for `version` (default current). Only an
explicit local request uses the separate [Chat routes](#chat). Studio and
Synth Sound send the preview to `POST /v1/chat/completions` with
`require_loaded: true`. Synth Sound and Music review replies in the browser.

**Preview.** Send `dry_run: true` to leave the project, revision and any
saved request unchanged. If the score has no valid outline, `POST ask`
returns 400 `score_problems`.

```json
{"session":"20261216-061502-3fa0","version":2,"revision":3,
 "change":"Soften the drums in the chorus.","for_narration":false,"dry_run":true}
```

The server returns `{dry_run: true, prompt, prompt_key, revision, request}`.
`prompt_key` identifies the exact prompt text. The prompt includes the
project title, JSON score, any open notes with their positions and any
parent diff. The server normalizes line endings in `change` to `\n`, trims
surrounding whitespace and omits an empty description. It rejects explicit
nulls for `change`, `for_narration`, `prompt_key` and `dry_run`.

- For `score.blank: true`, the server treats `change` as a music description.
  The prompt asks the agent to compose a playable piece and allows changes to
  the key, tempo, sections, progression and tracks. Open notes add guidance.
- Otherwise `change` requests an edit and takes priority over open notes.
  Without a description the prompt asks the agent to address the notes or,
  if there are none, to make one focused musical improvement.

**Check report.** By default (`for_narration: false`), the server
uses available measurements such as bass, highs and loudness and findings
about key, range, sections, loop seam, clipping or silence. It omits voice
measurements and the narration verdict. With `for_narration: true` the
prompt asks for room for speech and includes the full saved report when
available. This flag affects only the prompt and request metadata. It
leaves rendering, playback and `POST check` unchanged.

For blank scores or when no useful report exists, the server returns
`request.check: null` and omits the check section from the prompt.
It also omits the notes section when there are no open notes.

The preview's `request` contains `format`, `session`, `base`, `title`,
`blank` (from the requested version), `for_narration`, `notes`, `check`
(summary or null), `diff` (null without a parent),
`instruction`, `reply_format` and any `change`. The response omits the
separate `score` field, request id, creation time and file paths.
The server limits the unified diff from the parent score to 80 lines.
When the two line counts multiplied exceed 4,000,000, `diff` reports that
the comparison is too large and `changed_lines` is null.

**Save.** Repeat `POST ask` with the same session, version, `change` and
`for_narration`. Send the returned `revision` and `prompt_key` and omit
`dry_run` or set it to false. The server checks the revision and key before
writing. If the client supplies a key and the full request matches the last
save, the server reuses the request id and creation time without advancing
the revision. Otherwise it keeps the base score and its parent, writes a
new `request.json` and advances the revision.

The server returns `{prompt, prompt_key, revision, request, file, folder}`.
`request` now includes `id` and `created` and still omits `score`.
`GET ask?session=ID` returns the latest saved result without
`revision`, or null if no readable request exists. For older requests,
the server infers missing `blank` from the saved score and project origin.
If `for_narration` is missing, it rebuilds the instructions and check with
the default `false`. It computes the key from the resulting prompt without
rewriting `request.json`.

**Review.** Studio saves the request when the user opens **Advanced · Synth
propose** or selects **Review proposal**. Review then sends the saved
`request.id` as `request`, the returned `revision` and the pasted or local
reply to `POST proposal/paste` (source `paste` for both).

**Conflicts.** Studio sends the optional project `revision` with `POST ask`,
`POST proposal/paste` and `POST proposal/decide`. The server checks this
first and returns 409 `project_changed` for a stale revision. Changing
`for_narration` or receiving a new check can change the prompt without
changing that revision. In that case `POST ask` rejects the old key with
409 `prompt_changed`. If another save
replaces the request, `POST proposal/paste` rejects a stale request id with
409 `request_changed`. Omitting `request` uses the latest saved request.
After a conflict, read `GET session?session=ID` and preview again before retrying.

`POST proposal/paste` reads
`reply`, the text an assistant answered (untrusted; at most the 1 MiB body):
the score is the ```json block (else the largest block, else the
whole text when it is a JSON object with `tracks`); a block that is a list of
edit operations, or one object with `op`, is applied to the hand-off's base as
`POST edit` would; `n1: ...` lines answer notes (at most 600 characters,
first line per note wins, at most 1,000 notes), `summary: ...` names the version (80). The result
is a new version, origin `agent`, label `agent: <summary>`, that is NOT made
current, and a proposal `{id ("p1"...), status "pending", source "paste" |
"propose", agent, summary, base, version, explanations, unknown_notes,
problems, created, request}`; each line is kept on its note as an answer
`{proposal, version, by, text, status}`. The answer is the session state with
`proposal`, the new id. Refused, nothing stored: 400 `ask_first` (no hand-off
yet), `reply_no_score`, `reply_too_large` (a score over 200,000 characters,
`agent.py` MAX_SCORE_CHARS), `edit_refused`, `score_problems` (with
`error.problems`), `score_unchanged` (the same score as the base),
`explanations_invalid`. `POST proposal/decide` with `keep` true makes the
version current (undo goes back) and resolves the notes it answered; false
leaves the version in the list, labelled `discarded · <label>`; 400
`keep_invalid`, `proposal_decided` (already kept or discarded),
`proposal_invalid` (a proposal with problems can only be discarded); 404
`proposal_unknown`; 409 `proposal_current` on discard when the proposal's
version is the current one ("Proposal P's version is the current one: keep
it, or switch to another version first."). Decide writes `proposals.json`
last: a crash before it leaves the proposal pending, and deciding the same
way again finishes it (a discarded version is named `discarded · ` once). Every session state carries `proposals` (oldest first).
`Synth propose` ([`examples/Synth/README.md`](../../examples/Synth/README.md#commands))
writes `inbox/<YYYYMMDD-HHMMSS-xxxxxx>.json` in the session folder; `GET session` turns each such file into a proposal (source
`propose`; a file that does not make one becomes a proposal with `problems`,
status `invalid`, as does a file over 4 MiB, which is not read), deletes it (a file the server cannot move is not read: the
state carries `inbox_problem`; links, FIFOs and devices are skipped), and
answers the state with `made` (the new ids) even when `since` is the current revision. Differences: the original's
`/api/proposal/send` (OpenRouter) and its MCP tools are absent here.
`POST proposal/paste` rejects invalid replies without storing them.
Replies use JSON.

**Variations** (`variations.py` `VariationBatches`, `app.make_variations`,
`app.keep_variation`; the four kinds are `neural/neuralsynthvariations.pas`,
tests/TestNeuralSynthVariations.pas compares them with the original's).
`POST variations` makes a batch of four candidates of version `version`
(default: the current one), one per kind, round robin from `shuffle` (a
counter from 0 to 999, default 0; the same counter always gives the same
four). With `batch` and `letter` it is "more like this": four variations of
that candidate's text, led by its kind; the batch keeps the original's
`root` (the version the first batch varied), `base` `{"batch", "letter"}`
and `chain` (the labels so far, this candidate's added). The batch is the
session folder's `variations/bNNNN/` (b0001 up): `<letter>.json`, each
candidate's text, and `batch.json` `{"format": 1, "id", "created", "root",
"base" ({"version"} or {"batch", "letter"}), "shuffle", "first" (the kind
that leads, or null), "chain", "state" ("running", "done", "stopped"),
"progress" (words), "items": [{"letter", "kind", "name", "label", "status"
("waiting", "rendering", "rendered", "checking", "done", "failed"), "key"
(the render key), "render", "check", "kept" (the version it became, or
null), "error"}], "timing": {"made", "render", "check", "total"}}` (s),
written as `batch.json.part` and renamed under the store's lock. The answer
is that document. Each candidate is then rendered, and when all are
rendered each is checked, as compute tasks of the lane, one after another
(titles `Synth · <title>, variation a` and `Synth · checking <title>,
variation a`; Stop in Activity stops the batch: `"stopped (a task of this
batch was stopped in Activity)"`). A render or check already kept is used
at once. `render` is `{"key", "url" (the listening WAV), "seconds", "loop",
"cached", "render_seconds", "tracks", "scaled"}` (the tracks this task
rendered or scaled: a candidate renders only what it changed); `check` is
the original's `check_brief` `{"key", "verdict", "level", "headline", "image",
"fix", "note", "seconds"}` (`headline` as `checks.headline`; `image` the
spectrogram's facts, its levels from `GET spectrogram`, where the original
has a PNG address). **Newest batch wins**: a new batch of the session stops
the older one (`"stopped (a newer batch was asked for)"`); its render still
waiting is dropped (`result.superseded` true) unless a page waits on it, its
check is stopped. A batch left running by a server that stopped reads
`stopped`. `GET variations` gives a batch's document, or without `batch`
the session's newest 50 batches, newest first `[{"id", "created", "root", "base",
"shuffle", "chain", "state", "items": [{"letter", "kind", "label", "kept",
"status"}]}]` (the original lists them all; neither waits for a render). `POST render` with `"variation": "b0001/a"` plays a
candidate (answer `"version": null`, `"variation": "b0001/a"`; the render
is shared with the batch's by its key). `POST variations/keep` makes the
candidate a version: origin `variation`, label `variation: ` and the chain
and its label joined by `; ` (cut to 119 characters and `…` past 120), its
parent the batch's root, the current one (undo goes back); the item's
`kept` is set; keeping it again makes it current with no second version.
The answer is the state. Refused: 400 `shuffle_invalid` ("variations:
shuffle is a counter from 0 to 999"), `batch_invalid` ("variations: not a
batch id: 'x'"), `letter_missing` ("variations: more like this needs the
batch and the candidate's letter"), `letter_invalid` ("variations: no
candidate 'e' (a to d)"), `variations_refused` (the score has problems),
`nothing_to_vary` ("variations: nothing to vary in this score (no chords,
figures, pads or sections to change)"), `candidate_problems`
(keep of a candidate that no longer reads); 404 `batch_unknown`
("variations: no batch b0009 in this session"), `candidate_unknown`; 409
`batches_full` (past b9999, the id's four digits); 500 `batch_not_saved`.
Differences: the original's `/api/variations/agent` and MCP part are not
ported; candidates are JSON; the batch's tasks are queued one at a time in
the shared lane (the original's worker thread holds its render lock), so a
page's render waits for one batch task at most.

**Clean-up** (`cleanup.py`, `app.disk`, `app.clean_up`). `GET disk` counts
regular files in the session folder, including unrecognized files, and
skips links. It attributes shared renders to the session in
`settings.session`. The server reports all sizes in bytes.

| Field | Files |
| --- | --- |
| `session_renders`, `studio_renders` | Renders, listening mixes and section cuts for this session and across all sessions, respectively |
| `session_exports`, `studio_exports` | Files in `exports/` for this session and across all sessions, respectively |
| `kinds.versions` | This session's `session.json` and `versions/` |
| `kinds.renders`, `kinds.mixes` | This session's renders and, separately, its muted listening mixes and section cuts |
| `kinds.checks`, `kinds.exports`, `kinds.variations` | This session's `checks/`, `exports/` and `variations/` |
| `kinds.notes` | This session's `notes.json`, `request.json`, `proposals.json` and `inbox/` |
| `kinds.other` | Library masters and all remaining files in the session folder |
| `total` | Sum of all `kinds` values for this session |

`POST cleanup` with `"dry_run": true` lists what the server would remove.
It returns `{"dry_run": true,
"plan", "remove": [{"kind", "name", "bytes", "files"}], "files", "bytes",
"busy", "kept_bytes", "disk"}`; with `"plan"` (the list's fingerprint, 20 hex
digits) it removes what the list names: the same fields with each row's
`"removed"` and `"removed": {"files", "bytes", "busy"}` (the original's
answer) and `disk` after. The rule is the original's for the renders: a
render (`kind` `render`, `name` the output id; its WAV, listening WAV,
mixes and sidecar) is kept for the current version, the first, the starred
ones, the last 8 versions, the candidates of the newest batch and the
batch under way; the others go, then the kept ones past 1,000,000,000 bytes
(newest and marked first; the current, first and starred are never dropped
by that cap). Exports older than an hour go (`kind` `export`, the original's
`ASKED_EXPORT_AGE`; also a `.part` left by a stopped save). Added by this
port: the muted listening mixes and section cuts of a kept render other than
the current version's (`kind` `mix`; made again when played), checks no
version and no batch names (`kind` `check`: a rebuilt server gives every
version a new render key, so its old checks are never read again; when a
batch cannot be read no check goes), and `inbox/*.read` files a crash left
(`kind` `inbox`). Never removed, as in the original: versions (also a
discarded proposal's, which the original keeps in the history), notes,
`request.json`, `proposals.json`, the variations' batches and texts (so a
batch id is never used again), `session.json`. A file in use is left and
counted in `busy`: a render output with a file being written beside it, one
whose listening mix a request or a lane task is making. Only this session's
files go (its folder and the render outputs whose `settings.session` is its
id). Renders are shared by key: a session that asks for a render another
session made already gets the same output, whose `settings.session` stays
the first session's; so a render (and its mixes) is also kept when its key
is one that any other session keeps by the same rule (its current, first,
starred and last 8 versions and its newest batch), or a batch under way in
any session names. The 1,000,000,000-byte cap counts each kept render's
files, and the mixes only of the current version's render (the others' go).
A dry run does not wait for an MP3 save in progress (the removal does, and
its plan check sees any change). Refused:
400 `plan_missing` ("Ask for the list first ("dry_run": true), then send its
"plan" to remove what it names."), `dry_run_invalid`; 409 `cleanup_changed`
("The session's files changed since the list was made. Look at the new list,
then clean up again."): the list made again under the locks differs from the
one the plan names, and nothing is removed. Differences: the original's
clean-up also trims the other sessions of its folder (their current and
starred versions' renders kept), runs by itself after a render (at most once
a minute) and at start, and has no list first; this server serves several
pages at once and keeps no open session, so it cleans only the session asked
for, only when asked, after the list; its sentences are this port's (the
original's route has no refusal).

**Differences from the original's routes**, each for a reason of this
server:
- The prefix `/api/synth/studio/` (API.md's addresses are per feature).
- The envelope `{"now_ms", "result"}` and the error envelope with `code`
  (this server's convention).
- Every session route names its session (`session`): this server may serve
  several pages, so it keeps no open session. `GET sessions` has no `open`
  field, and `GET session` without `session` answers the empty state.
- A problem is `{place, sentence}` (the score reader's form), not `{where,
  message, line}`: the page finds the line from the place in the JSON text.
- `POST edit`: the original edits the YAML text and keeps its comments and
  layout; this port parses the JSON and writes it back in the templates'
  layout, so a user's own layout is not kept. Its words name JSON, not YAML
  (`is not an object` for `is not a mapping`, `each edit is an object like
  {"op": "set", ...}`, `write "sections": [...] in the score first`), and a
  set's label shows the value as JSON (`tracks.pad {"instrument": "pad"}`).
  JSON allows what block YAML refused there: replacing a list item, adding to
  an empty object, deleting the last value of an object or list. The success
  answer adds `labels` and `edit_notes` (the original's `notes` of an edit
  are hidden by the state's `notes`); the dry-run answer adds `text`. The
  same JSON in another layout is `unchanged` (the original compares the
  text). Refusals are 400 `edit_refused`, `ops_invalid` (`{"ok": false,
  "error"}` there); `dry_run` must be true or false (the original takes any
  value's truth). Values are written as the original writes them (a whole
  float below 1e15 as an integer: 2.0 is 2, -0.0 is 0; inf refused). Known
  differences left: a path index of non-ASCII digits (Python's `\d` takes
  them) is refused as a path that does not read; Python's repr in a sentence
  escapes non-printable Unicode characters, the port's only ASCII control
  characters.
- A preset has the template's own fields and `one_line` from the
  template's description; the original's `bed_description`, `use` and
  `score_bed` come from its built-in beds, which this port does not have.
- Render is a compute task, not an answer that waits: an answer from the
  cache is the original's answer (plus `output`, `job`,
  `loudness`), otherwise the job to follow. `loudness` comes with the render
  (`facts_pending` false); the original's late `true_peak` and `energy`
  (`/api/facts`) are not served yet. `timing` comes only with a listening
  mix made now (the original's per-request timing of the stems rendered,
  scaled and mixed is in the output's `info`: `stems_rendered`,
  `stems_scaled`, `render_seconds`; the page reads them there after
  following a render: "kick, bass rendered", "… at the new volume").
- `POST render` rejects `narration: true`. The separate `for_narration`
  option belongs to `POST ask`.
- Stems: the original keeps stems as float64 too, with the same budget, the
  same keys (its `vidgen` version there is the server's build here) and the
  same volume scaling; a variation's render shares the session's stems as a
  version's does. Its listening mixes live in the
  session's `renders/` folder, here beside the render output.
- The check, as the original's, is asked for apart (`POST check`), as a
  compute task rather than the original's background thread; its kept
  checks are keyed by the render key (which holds the server's build: a
  rebuilt server checks again) instead of the score's text hash. The
  headline numbers are worked out by the page from `facts` and `sections`
  (the original's `checks.headline` in its answer). The spectrogram is
  served as levels for the page to draw (`GET spectrogram`), not the
  original's PNG, so it follows the theme. Refusals are status codes
  (`check_stale`, `check_not_kept`, `advice_unknown`), not `{"ok": false}`.
- After load a session's `revision` is 1 (the original saves twice: 2).
- The session object has no `folder` (the server's paths stay on the
  server).
- Redo whose last `redo` entry names a version not listed changes nothing
  (the original answers an error).
- `POST text` checks the text before it looks up `version`, as the
  original: text with problems answers `{"ok": false}` even for an unknown
  version.
- A session's `title` is at most 120 characters (`title_invalid`); the
  original has no limit.
- Sentences quote at most 80 bytes of a request's text (session id,
  template or section name), on one line.

#### Temporary previews

`GET previews`, `POST previews/limit` and `POST previews/clear` use the
prefix `/api/synth/studio/` and the usual `{"now_ms", "result"}` envelope.
They cover all sessions together. `GET previews` returns the following
fields in `result`.

```json
{"limit_bytes":262144000,"bytes":3074696,"previews":1,"files":7,
 "busy":0,"busy_bytes":0,"legacy_previews":0,"legacy_bytes":0}
```

The studio counts each marked `synth_render` output once, even when sessions
share it. The totals include its WAV, listening WAV, score copy, sidecar,
muted mixes and section cuts. `busy` and `busy_bytes` describe the subset
the server skips because a stream, export, job or variation batch uses it,
or because it has an unfinished, unexpected or unsafe file. The server
reports older unmarked renders separately in `legacy_previews` and
`legacy_bytes`. These routes leave them alone. They never remove session
scores, history, saved exports or outputs of other kinds.

The default limit is 250 MiB (262144000 bytes). `POST previews/limit`
accepts `limit_bytes` as a positive integer through 9007199254740991.
The server stores it in `<data>/synth-sessions/preview-limit-bytes` across
restarts. An invalid limit returns 400 `limit_bytes_invalid`. A write failure
returns 500 `preview_limit_not_saved` and keeps the previous limit.

The studio trims at startup, when the limit changes and after creating a
render, mix or section cut. It removes the least recently used idle previews
first. After a restart it uses creation times until a client requests a
preview again. The studio keeps the preview it just wrote and can remove
its older mixes first if that preview alone exceeds the limit. A new
preview or busy files can temporarily put the total above the limit.

`POST previews/clear` with `{"dry_run": true}` returns
`{"dry_run", "plan", "bytes", "files", "previews", "busy", "disk"}`.
The counts describe the idle previews the server would remove. Send the
returned `plan` as `{"plan":"..."}` to confirm. The counts then describe
what the server removed. In both replies `disk` has the same fields as
`GET previews` and reflects the files that remain. The server rejects a
missing plan with 400 `plan_missing` and a changed file list or selection
with 409 `previews_changed`. Request a fresh preview before confirming again.

## Sound check

`server/uwebuisoundcheck.pas` measures one sound with `SynthCheckRecording`
(`neural/neuralsynthcheck.pas`). It needs no model and does not change the sound.

### `POST /api/sound-check`

Body `{"upload": "<id>", "name": "song.wav", "level_db": 0}`: `upload` is the
id `POST /api/uploads/audio` gave; `name` (optional, at most 255 characters) is
shown only. `level_db` (0 to 40, default 0) is how far the client turned the
sound down so that it fits 16 bits; the server undoes it before it measures.
The answer is `{"now_ms", "job"}`: a compute job of kind `sound_check`, title
`Sound check · <name>`, details `Reading the sound` and `Measuring the sound`.
Stop ends it between two measures. The upload is deleted when the job ends.

| Status, `error.code` | When |
| --- | --- |
| 400 `level_db_out_of_range` | `level_db` is not a number from 0 to 40 |
| 400 `source_missing` | no `upload` |
| other | the refusals of a sound source, as in `POST /api/transcribe` |

The output is a PNG with `settings` `{"level_db", "source": {"kind": "upload",
"name"}}` and `info`:

| Field | Meaning |
| --- | --- |
| `loudness_lufs` | Integrated loudness (BS.1770); null for less than 0.4 s or when too quiet |
| `true_peak_dbtp` | Highest peak between the samples too, at the sound's own rate |
| `clipped_runs` | Places where the wave is cut off flat at full scale (3 samples or more); both channels at once are one place. A round top that only reaches full scale is not counted |
| `voice_share`, `bass_share` | Share of the power (20 Hz to 20 kHz) in 300 Hz to 3 kHz and under 150 Hz, 0 to 1; null when there is too little sound |
| `highs_db` | Level above 5 kHz against the whole, in dB; null under 16,000 samples per second or when nothing is there |
| `loud_voice_ranges` | `[{"start_seconds", "end_seconds"}]`: where the sound, played at -28 LUFS under a voice, is above -26 dB in the voice range (blocks of 2 s, joined); null when `loudness_lufs` is null |
| `duration_seconds`, `sample_rate`, `channels` | Of the WAV file as sent; the page may have resampled it |
| `width`, `height` | Of the picture |

A mono sound is measured as played on both speakers. The powers of two channels
are averaged, so sides that cancel each other still count. The picture shows the
spectrogram at -28 LUFS, the figures and, with a loudness, the level in the voice
range every 2 s against its limit.

Failures: "This sound is silent, so there is nothing to measure. Choose another
file.", "The server ran out of memory while checking the sound. Choose a shorter
sound.", "The sound could not be checked (<reason>). Choose another sound file,
or save this one again."

## Sound loudness

`server/uwebuisoundcheck.pas` writes one sound again at a chosen loudness, as a
WAV file with its own sample rate and channels. It needs no model.

### `POST /api/sound-loudness`

Body `{"upload": "<id>", "name": "talk.wav", "level_db": 0, "target_lufs": -16}`:
`upload`, `name` and `level_db` as in `POST /api/sound-check`; `target_lufs`
(required, -30 to -10) is the integrated loudness to set. The answer is
`{"now_ms", "job"}`: a compute job of kind `sound_loudness`, title
`Loudness · <name>`, details `Reading the sound`, `Measuring the sound` and
`Writing the sound`. The upload is deleted when the job ends.

The whole sound gets one gain: `target_lufs` minus its loudness, or less when its
highest peak would go over -1 dBTP.

| Status, `error.code` | When |
| --- | --- |
| 400 `target_lufs_out_of_range` | `target_lufs` is missing or not a number from -30 to -10 |
| other | the refusals of `POST /api/sound-check` |

The output is a 16-bit WAV with `settings` `{"target_lufs", "level_db",
"source": {"kind": "upload", "name"}}` and `info`:

| Field | Meaning |
| --- | --- |
| `loudness_before_lufs`, `true_peak_before_dbtp` | As `loudness_lufs` and `true_peak_dbtp` of a sound check, `level_db` undone |
| `gain_db` | The gain, from the sound with `level_db` undone |
| `loudness_after_lufs`, `true_peak_after_dbtp` | The figures before plus `gain_db` |
| `peak_limited` | true when the peak keeps the sound 0.05 dB or more under `target_lufs` |
| `duration_seconds`, `sample_rate`, `channels` | Of the WAV file as sent, and of the output |

Failures: "This sound is silent, so its loudness cannot be set. Choose another
file.", "This sound is too short or too quiet to measure its loudness, so it
cannot be set.", "The server ran out of memory while setting the loudness. Choose
a shorter sound.", "The loudness could not be set (<reason>). Choose another sound
file, or save this one again."

## Sound mix

`server/uwebuisoundcheck.pas` puts music quietly behind a voice and writes a WAV
file as long as the voice. It needs no model.

### `POST /api/sound-mix`

```jsonc
{"voice": {"upload": "<id>", "name": "talk.wav", "level_db": 0},  // as in POST /api/sound-check
 "music": {"upload": "<id>", "name": "song.wav", "level_db": 0},  // the same; another upload
 "music_below_db": 18}                                            // required: 12, 18 or 24
```

The answer is `{"now_ms", "job"}`: a compute job of kind `sound_mix`, title
`Voice and music · <voice name>`, details `Reading the sounds`, `Measuring the
sounds`, `Mixing the sounds` and `Writing the sound`. A refused request leaves both
uploads waiting; both are deleted when the job ends.

| Status, `error.code` | When |
| --- | --- |
| 400 `music_below_db_invalid` | `music_below_db` is missing or not 12, 18 or 24 |
| 400 `source_invalid` | `voice` or `music` is not an object, or both name the same upload |
| other | the refusals of `POST /api/sound-check` for either sound; the sentence starts with "Voice: " or "Music: " |

The voice keeps its level. The music gets one gain, so that its integrated loudness
is `music_below_db` under the voice's. Longer music is cut to the voice before it is
measured. Shorter music repeats with a crossfade of 0.5 s (at most half its length).
The music fades in over 0.5 s and out over 2 s, each at most a quarter of the
length. When the mix would peak over -1 dBTP, the whole mix is turned down.

The output is a 16-bit WAV of 48 kHz, stereo when either sound is, with `settings`
`{"music_below_db", "level_db", "source": {"kind": "upload", "name"}, "music":
{"level_db", "source"}}` (`level_db` and `source` at the top are the voice's) and
`info`:

| Field | Meaning |
| --- | --- |
| `duration_seconds`, `sample_rate`, `channels` | Of the output |
| `voice_loudness_lufs`, `music_loudness_lufs` | Integrated loudness in the mix before `turned_down_db`; the music's after its gain |
| `music_fit` | `repeated`, `cut` or `whole` (as long as the voice) |
| `turned_down_db` | How far the whole mix was turned down, 0 or more |
| `true_peak_dbtp` | Highest peak of the output |

Failures: "The voice is silent. Choose another file.", "The voice is too short or too
quiet to measure its loudness. Choose another file.", the same two for "The music",
"The server ran out of memory while mixing the sounds. Choose shorter sounds.", "The
sounds could not be mixed (<reason>). Choose other sound files, or save these again."

## Sound noise

`server/uwebuisoundcheck.pas` lowers the steady noise of one sound (a fan, hiss, hum)
and writes it as a WAV file with its own sample rate, channels and length. It needs no
model.

### `POST /api/sound-noise`

Body `{"upload": "<id>", "name": "talk.wav", "level_db": 0, "strength": "medium"}`:
`upload`, `name` and `level_db` as in `POST /api/sound-check`; `strength` (required) is
`light`, `medium` or `strong`: a frequency that holds only noise is lowered by 8, 14 or
22 dB. The answer is `{"now_ms", "job"}`: a compute job of kind `sound_noise`, title
`Noise reduction · <name>`, details `Listening for the noise` and `Removing the noise`.
The upload is deleted when the job ends.

The noise is what the quietest moments of the sound hold. Digital silence does not count
as one, and a fade does not hide the noise. Both channels get the same gains, so the
stereo image stays.

| Status, `error.code` | When |
| --- | --- |
| 400 `strength_invalid` | `strength` is missing or another value |
| other | the refusals of `POST /api/sound-check` |

The output is a 16-bit WAV with `settings` `{"strength", "level_db", "source": {"kind":
"upload", "name"}}` and `info`:

| Field | Meaning |
| --- | --- |
| `noise_before_db`, `noise_after_db` | RMS level of those moments in the sound as sent and in the output, in dBFS. `level_db` is not undone: the output is as quiet as the upload |
| `has_quiet_part` | false when the sound has no clear pause (moments of steady level, at least 4% of it, with 6 dB more elsewhere): parts of the sound itself may be lowered too |
| `duration_seconds`, `sample_rate`, `channels` | Of the WAV file as sent, and of the output |

Failures: "This sound is silent, so there is no noise to remove. Choose another file.",
"This sound is shorter than one second, too short to find its noise. Choose a longer
one.", "The server ran out of memory while removing the noise. Choose a shorter sound.",
"The noise could not be removed (<reason>). Choose another sound file, or save this one
again."

## Sound cut

`server/uwebuisoundcheck.pas` keeps a sound that the page has cut. It needs no model.

### `POST /api/sound-cut`

```jsonc
{"upload": "<id>", "name": "talk.wav",  // as in POST /api/sound-check: the finished result
 "action": "keep",                      // required: "keep" or "remove"
 "from_seconds": 10, "to_seconds": 70}  // required: the part of the original sound that was kept or removed
```

The server stores the last three fields for display and does not cut. The answer is `{"now_ms", "job"}`: a compute job of
kind `sound_cut`, title `Cut · <name>`, detail `Writing the sound`. The upload is deleted when the job ends.

| Status, `error.code` | When |
| --- | --- |
| 400 `action_invalid` | `action` is missing or another value |
| 400 `cut_times_invalid` | `from_seconds` or `to_seconds` is missing or under 0, or `from_seconds` is not under `to_seconds` |
| other | the refusals of `POST /api/sound-check`, without `level_db`, which is ignored |

The output is the uploaded sound, sample for sample, as a 16-bit WAV, with `settings` `{"action", "from_seconds",
"to_seconds", "source": {"kind": "upload", "name"}}` and `info` `{"duration_seconds", "sample_rate", "channels"}` of the
output.

Failures: "The server ran out of memory while saving the sound. Choose a shorter sound.", "The sound could not be saved
(<reason>). Try again."

## Sound effect

`server/uwebuisoundcheck.pas` writes one sound as heard in a room, with an echo or over a telephone. It needs no model.

### `POST /api/sound-effect`

```jsonc
{"upload": "<id>", "name": "talk.wav", "level_db": 0,  // as in POST /api/sound-check
 "effect": "room",                                     // required: "room", "echo" or "telephone"
 "strength": "medium"}                                 // required: "light", "medium" or "strong"
```

The answer is `{"now_ms", "job"}`: a compute job of kind `sound_effect`, title `Room sound · <name>`, `Echo · <name>` or
`Telephone sound · <name>`, details `Reading the sound`, `Adding the effect` and `Writing the sound`. The upload is deleted
when the job ends.

| `effect` | What it does | `light` | `medium` | `strong` |
| --- | --- | --- | --- | --- |
| `room` | Adds the reverb of a room: its length in seconds, its energy against the sound | 0.6, 0.15 | 1.2, 0.28 | 2.5, 0.45 |
| `echo` | Repeats the sound: seconds between repeats, level of each against the one before, number of repeats | 0.18, 0.3, 3 | 0.28, 0.4, 4 | 0.4, 0.5, 5 |
| `telephone` | Keeps only a band of frequencies, in Hz | 200 to 5000 | 300 to 3400 | 500 to 2500 |

| Status, `error.code` | When |
| --- | --- |
| 400 `effect_invalid` | `effect` is missing or another value |
| 400 `strength_invalid` | `strength` is missing or another value |
| other | the refusals of `POST /api/sound-check` |

A room and an echo sound on after the end of the sound, so the output is longer, by the length of the room and 0.02 s or by
all the repeats. It ends at 10 minutes at the latest, and its last 0.05 s fade out. `telephone` keeps the length. When the
output would peak over -1 dBTP, all of it is turned down.

The output is a 16-bit WAV of 48 kHz, stereo for `room` and else with the channels of the upload, with `settings`
`{"effect", "strength", "level_db", "source": {"kind": "upload", "name"}}` and `info`:

| Field | Meaning |
| --- | --- |
| `duration_seconds`, `sample_rate`, `channels` | Of the output |
| `source_seconds` | Length of the upload |
| `turned_down_db` | How far the output was turned down, 0 or more |
| `true_peak_dbtp` | Highest peak of the output |

Failures: "This sound is silent, so an effect would change nothing. Choose another file.", "The server ran out of memory
while adding the effect. Choose a shorter sound.", "The effect could not be added (<reason>). Choose another sound file, or
save this one again."

## Subtitles into a video

### `POST /api/subtitle-video`

`server/uwebuisubtitlevideo.pas` puts the lines of transcripts, or of one translated transcript or subtitle file, into the video they were made
from, as a text track that a player can turn on. It needs ffmpeg but no model. Body:

```jsonc
{"upload": "<id from POST /api/uploads/subtitle-video>", "name": "clip.mp4",  // name: optional
 "transcripts": ["<id>", "<id>"]}                                             // 1 to 100, all different
// or, instead of "transcripts": "translation": "<id>"
```

The lines are read at the request, corrections included. Each transcript or translation starts at its
`settings.part_start_seconds` (absent: 0). Time 0 of a transcript is the start of the video's
sound, so all lines move by the time that sound starts late; the lines of a translated subtitle
file (`settings.source.kind` is `upload`) are on the time of the video and stay. They are sorted by time; those
that start after the end of the video are left out, and the last ones end with it. The track
shows one line at a time, so a line also ends when the next one starts; lines that start in the
same millisecond are shown together.

Answer: `{"now_ms", "job"}`, a compute job of kind `video_subtitle` titled "Add subtitles ·
<name>". The upload is taken last and deleted when the job ends. Refusals, in this order:

| Status, `error.code` | When |
| --- | --- |
| 409 `ffmpeg_missing` | As `POST /api/upscale/video` |
| 400 `transcripts_invalid` | Not exactly one of `transcripts`, a list of 1 to 100 different ids, and `translation`, an id |
| 404 `unknown_output` | A transcript or the translation does not exist |
| 409 `transcript_without_subtitles` | A transcript has no `.vtt` file the server wrote; one without speech has none, so leave it out. The translation of a typed text has none either |
| 400 `video_codec_not_supported` | The picture is not H.264, HEVC, AV1, VP9 or MPEG-4 |
| 400 `subtitles_outside_video` | Every line starts after the end of the video |
| 429 `video_jobs_busy` | 2 video jobs of any kind are queued or running |
| other | The refusals of `name` and `upload`, as in `POST /api/upscale/video` |

The output is an MP4. Its picture is copied unchanged with its times and rotation; the sound is
copied when it is AAC or MP3, else made AAC 192 kb/s. Other tracks, metadata
(the place too) and chapters are dropped. The words are those of the transcript or translation, except that
`-->` becomes `→`, as in its `.srt`, and an invisible character (U+2060) stands on both sides of
each `\`, which ffmpeg would else read as a command. `settings` is `{"source", "transcripts"}` or `{"source", "translation"}`, and `info`:

| Field | Meaning |
| --- | --- |
| `cue_count` | Lines in the video |
| `left_out_cue_count` | Lines after its end, left out |
| `duration_seconds`, `width`, `height` | Of the video, upright |
| `sound` | `copied`, `aac` or `none` |
| `bytes` | Size of the MP4 |

## Coder

The coding agent [NeuralCoder](../../neuralcoder/README.md) with the browser in
the place of the terminal (`server/uwebuicoder.pas`). It is on only when the
program is started with `--coder FOLDER`. When it is off, every route below
answers 409 `coder_off` with a sentence that names the flag, and `GET /api/system` has
`"coder": {"available": false, "unavailable_text": "..."}` (`true` and `null`
when it is on). What the flag allows is in
[`SECURITY.md`](SECURITY.md#the-coding-agent).

There is one session, in the server's memory. Its conversation goes on from task
to task until `POST /api/coder/new` or the end of the program. A **turn** is the
work on one task. It runs in a thread of its own and asks before each command
block and each file. Each model reply is a compute job (`kind` `coder`, title
`Coder · <start of the task>`), so other tasks can run while a turn waits for
approval or runs a command. The job loads the model through the path of Chat: a
model already in memory is used, and one that another task unloaded between two
replies is loaded again.

### `GET /api/coder[?after=N]`

The page polls it. `events` holds the events with a number above `N` (absent:
all that are kept).

```json
{
  "now_ms": 1797200497878, "enabled": true,
  "folder": "/home/user/project",
  "session": 1797200401000, "state": "waiting_for_approval",
  "model": "qwen2.5-0.5b-instruct", "model_name": "Qwen2.5 0.5B Instruct",
  "approval": {"id": 1797200401003, "tag": "runcode", "content": "ls -l", "write_target": null, "change": null},
  "undo_ids": [1797200401002],
  "last_number": 5,
  "events": [{"number": 5, "kind": "approval", "time_ms": 1797200497801,
    "approval": 1797200401003, "tag": "runcode", "content": "ls -l", "write_target": null, "change": null}]
}
```

- `state`: `idle`, `running`, `waiting_for_approval` or `stopping`.
- `session` changes with each new conversation and each start of the program.
  When it differs from the last one seen, drop the events shown and ask again
  without `after`.
- `model` and `model_name` are those of the last task, null before the first.
- `approval` is the request that waits for an answer, or null. Its `id` is above
  2^31 and never used again, also not after a restart.
- For `savetofile`, `appendtofile` and `replaceinfile`, `approval` also says what
  is at `write_target`. These fields are not in the `approval` event:

  | Field | Value |
  | --- | --- |
  | `target_state` | `new` (no file there), `exists`, or `unreadable` (a folder, a pipe, a device, or no access) |
  | `target_size` | bytes of a file that `exists`, else null |
  | `old_text` | the text that a `savetofile` replaces, else null |
  | `old_text_problem` | why a `savetofile` has no `old_text`: `too_large` (above `csMaxOldTextBytes`, 128 KB), `not_text` (not UTF-8, or a NUL byte) or `unreadable`; else null |
- `undo_ids`: the approval ids of the saves that
  [`POST /api/coder/undo`](#post-apicoderundo) can still take back.
- An `after` that is not a number: 400 `after_invalid`.

Every event has `number` (1, 2, ...), `kind` and, except `dropped`, `time_ms`.
`step` counts the replies of the turn from 1.

| `kind` | Fields |
| --- | --- |
| `task` | `text`, `model`, `model_name` |
| `reply` | `step`, `text`: the next piece of the reply, tags and reasoning included; join the pieces of a step |
| `commands` | `step`, `text`: a command block, before its approval |
| `approval` | `approval` (the id), `tag` (`runcode`, `savetofile`, `appendtofile`, `replaceinfile`), `content` (for `replaceinfile` the lines around the change, each with one character before it: `-` removed, `+` added, a blank for unchanged, `\` for a note), `write_target` (the resolved path), `change` (what the write does, with the line counts: "Replaces the file: it has 3 lines and will have 2"); both null for `runcode` |
| `decision` | `approval`, `approved`, `stopped` (true: Stop rejected it) |
| `file` | `step`, `tag`, `file_name` (as the model wrote it), `write_target` or null, `result` (`done`, `failed`, `not_attempted`, `not_approved`, `stopped`), `error` or null, `file_size` of the whole file or null, `undo_problem`: why a `done` file has no undo, `too_large` (above 4 MB before the save or 16 MB after it) or `unreadable` (the old file could not be read), else null. A `failed` file has no undo, also when the server wrote it in place and the write ended halfway |
| `undone` | `approval` (the id of the save), `write_target`, `deleted` (true: the save had created the file) |
| `output` | `step`, `text` (stdout and stderr; of a long one the middle is left out, but not its lines that look like failures, and a line names the file on the server that holds the whole output), `exit_code`, `timed_out`, `stopped`, `pictures`: those that go to the model with this output, `[]` for none. Each has `name` (as the command gave it), `original_width` and `original_height` (null when unknown), `width` and `height` as sent |
| `reduction` | `step`, `text` (one line for the user), `stage` (`shortened`, `summarized`, `failed`), `step_count`, `tokens_before`, `tokens_after`: old steps were cut to fit the context length |
| `answer` | `step` (of the reply that holds it: the one before when the model only confirmed it with `<previous_reply_is_final_answer/>`), `text`: the final answer |
| `ended` | `result` (`answered`, `step_limit`, `not_approved`, `context_full`, `stopped`, `error`), `error` (the sentence of `error`, else null), `steps`, `input_tokens`, `output_tokens` |
| `dropped` | `count`: so many events before this place are gone |

The server keeps the newest `csWebUICoderMaxEvents` events, at most
`csWebUICoderMaxEventBytes`. `dropped` comes first in a reply that would need
older ones; its `number` is that of the last one gone.

A model with vision can show itself picture files with the tool
[`ncshow`](../../neuralcoder/README.md#pictures); for other models the system
prompt leaves it out. The server finds the tools in its own folder, so build
`nctree`, `ncedit` and `ncshow` beside it.

A command block that cannot run as shown (a NUL byte, a byte that is not UTF-8,
or more bytes than Linux takes) gets no `approval`: its `output` follows
`commands` at once with exit code 127 and the reason. A file whose content or
path has a byte that is not UTF-8 gets no `approval` either: its `file` event has
`result` `failed` and the reason, and the model is told.

An approved file is also `failed`, and stays as it is, when its target changed while
the request waited: for `savetofile` and `replaceinfile` another content, for every
tag a file that appeared or went away, or a symbolic link now in the path. The
model is told and the turn goes on.

As in Chat, the server sends the text of the model unchanged, and the page marks
control characters where it shows it. Bytes that are not UTF-8 become U+FFFD.

### `POST /api/coder/task`

Body `{"model": id, "task": text}`; `model` as in
[`POST /api/chat/load`](#post-apichatload), with its refusals. Starts a turn and
replies `{"now_ms", "started": true, "model": id}`. An empty task: 400
`task_empty`; a turn is running: 409 `coder_busy`. A failure of the model later
is the `error` of the `ended` event.

### `POST /api/coder/approval`

Body `{"id": 1797200401003, "approve": true}`, with the `id` of `approval`. Replies
`{"now_ms", "id", "approved"}`. An answered, stopped or unknown id: 409
`approval_stale`; a missing field or another type: 400 `approval_invalid`. A
rejection ends the turn with `not_approved`.

### `POST /api/coder/undo`

Body `{"approval": 1797200401002}`, an id of `undo_ids`. Puts the file back as it
was before that save, of any of the three file tags, or deletes the file when the
save created it; folders created with it stay. Replies `{"now_ms", "approval",
"deleted"}`, adds an `undone` event and tells the model with the next task. Several
saves of one file are undone from the newest to the oldest.

A refusal leaves the save in `undo_ids`, and all but `undo_failed` change nothing:

| Refusal | When |
| --- | --- |
| 400 `undo_invalid` | no `approval`, or it is not a whole number |
| 409 `coder_busy` | a turn runs |
| 409 `undo_gone` | the id is unknown, undone, of another conversation, or no longer kept: the server keeps the newest `csWebUICoderMaxUndoSaves` (500) saves with at most `csWebUICoderMaxUndoBytes` (32 MB) of old content |
| 409 `path_changed` | a symbolic link is now in the path |
| 409 `file_changed` | the file is gone or does not hold exactly what the save left |
| 500 `undo_failed` | the system refused the write or the deletion; the sentence has the reason. The server writes a file with other hard links or of another owner in place, so it can then hold a mix of the old and the new bytes; the same request tries again |

### `POST /api/coder/stop`

Body `{}` or none. Rejects the pending request, kills the running command and
cancels the reply job; while a model loads, the turn ends after the load. Replies
`{"now_ms", "stopped"}` at once, `stopped` false when no turn runs; the `ended`
event follows. Cancelling the job under Activity ends the turn with `error`.

### `POST /api/coder/new`

Body `{}` or none. Forgets the conversation, its events and its undos; replies `{"now_ms",
"session"}`. 409 `coder_busy` while a turn runs.

A field that a request does not have is 400 `unknown_field` on every POST route.

## Debug

### `POST /api/debug/job` (only with `--debug-endpoints`)

Body (all optional): `{"lane": "compute" | "download", "seconds": 5,
"fail": false, "indeterminate": false, "title": "..."}`. Creates a fake job
that counts 100 ms ticks for `seconds` (at most 600) and can be cancelled. On
the compute lane it reports steps, on the download lane a fraction and a file
name; `indeterminate` reports neither; `fail` raises halfway. Reply
`{"now_ms": ..., "job": job}`. Meant for manual and automated UI checks.
