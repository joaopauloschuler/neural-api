# Running the Web UI server

How to start `WebUIServer` and what it keeps on disk: every command line
option, the four engine settings the page can change, how the program stops,
the data folder, and the notes for Windows. The build with `lazbuild` is in
[`../README.md`](../README.md). Paths such as `server/` and `client/` are
relative to the `webui/` folder.

## Contents

- [What it needs](#what-it-needs)
- [Build with fpc](#build-with-fpc)
- [Command line options](#command-line-options)
- [Engine settings](#engine-settings)
- [Stopping the program](#stopping-the-program)
- [Data folder](#data-folder)
  - [Synth Music storage and recovery](#synth-music-storage-and-recovery)
- [Windows](#windows)

## What it needs

- Free Pascal 3.2.2 and [Lazarus](https://www.lazarus-ide.org/): `lazbuild`,
  or plain `fpc` with the LazUtils folder of a Lazarus install. No LCL unit is
  used.
- OpenSSL for the model downloads (HTTPS); see [Windows](#windows) for the
  libraries there.
- Optional: an OpenCL device and its driver for model inference, including
  2× dataset enlargement. Classifier training and ordinary image resizing
  run on the CPU.
- Optional: ffmpeg for MP3 files and videos.
- Disk space for the models you download: from a few megabytes to tens of
  gigabytes (the largest chat models). The Models screen shows each size
  before the download.

## Build with fpc

```bash
fpc -B -Mobjfpc -Sh -O2 -Funeural -Funeuralcoder \
  -Fu<lazutils>/lib/x86_64-linux -FU/tmp/webui-units \
  -owebui/server/WebUIServer webui/server/WebUIServer.lpr
```

`<lazutils>` is the LazUtils folder of the Lazarus install
(`neural/neuralthread.pas` uses `UTF8Process`). The units in `webui/server/`
are found beside the `.lpr`.

## Command line options

```bash
bin/x86_64-linux/bin/WebUIServer
# Ready: open http://127.0.0.1:8090/ in a browser (Ctrl+C stops)
```

The `Ready` line comes only once the port is bound. When another program uses
the port, the program stops with a sentence that says so and suggests
`--port` with the next number.

When too many connections are open, the program prints "Warning: a new
connection could not be accepted (Too many open files)…", at most once a
minute, and accepts connections again once others close. Close browser tabs, or
raise the limit (`ulimit -n`). Another reason gives the same warning without
that advice; if it lasts 60 seconds, the program stops with exit code 1 and "Error: this program can no
longer accept connections (<reason>). Start it again."

| Flag | Meaning |
| --- | --- |
| `--host ADDR` | Listen address. Default `127.0.0.1`. Any other address prints a warning at start: other computers can then use the program, and it has no login. Give `localhost` or an IPv4 address: anything else listens on every network. With `0.0.0.0` the program listens on every network, and other computers open `http://<IPv4 address of this computer>:<port>/`; a host name gets 403. Browsers on other computers allow recording on Transcribe and notifications only over HTTPS |
| `--port N` | Listen port. Default `8090` (ChatServer uses 8080) |
| `--checkpoint-dir DIR` | Checkpoint folder; calls `HubSetCacheDir`. Default: `HubGetCacheDir` (`NEURAL_API_HUB_CACHE`, else `$XDG_CACHE_HOME/neural-api/hub`, else `~/.cache/neural-api/hub`) |
| `--data-dir DIR` | Folder for results, Synth Music projects and server settings. The default comes from `NEURAL_API_WEBUI_DATA`, else `$XDG_DATA_HOME/neural-api/webui`, else `~/.local/share/neural-api/webui`. One server at a time can use a data folder (see [Data folder](#data-folder)) |
| `--client-dir DIR` | Browser files. Default: `webui/client` below the current folder, else below the executable's folder or one of its parents |
| `--catalogue PATH` | The model list ([`CATALOGUE.md`](CATALOGUE.md)): a catalogue folder, or one catalogue file of version 1. Default: the folder `webui/catalogue`, found like `--client-dir`. A malformed file stops the program at start with a sentence naming the file, the entry and the field |
| `--ffmpeg PATH` | The program ffmpeg, for Save as MP3 and the videos of Image Enlarge, Cut Out, Find Objects and Transcribe (below; they also run the `ffprobe` in the same folder). Default: `ffmpeg` found on the `PATH` (`ffmpeg.exe` on Windows). A file that does not exist does not stop the start: the start-up line and `GET /api/system` say so, and Save as MP3 is off |
| `--coder FOLDER` | Turns on the coding agent ([`API.md`](API.md#coder)) with this existing folder as its working folder. Off by default. Refused unless `--host` is `localhost` or `127.x.x.x`. Read [`SECURITY.md`](SECURITY.md#the-coding-agent) first |
| `--debug-endpoints` | Enables `POST /api/debug/job` ([`API.md`](API.md#debug)). Off by default |
| `--test-hub-endpoint URL` | Test hook: downloads go to this server instead of huggingface.co, and a URL file `https://host/path` becomes `URL/__url/host/path`. For UI checks against a local stand-in; never needed in normal use |
| `--int4`, `--int8`, `--fp32` | Engine setting `precision`: weight storage of every chat model the program loads. Default `--int4` (ChatServer's default is `--int8`) |
| `--kv-int8`, `--kv-fp32` | KV cache storage of chat models. Default: int8, fp32 when the precision is fp32 |
| `--ctx N` | Chat context length in tokens. Default: the model's, at most 32768 |
| `--max-threads N` | CPU threads of a chat reply. Default: all |
| `--gpu`, `--cpu` | Engine setting `use_graphics_card`: Turn OpenCL on or off for chat models, the music model (T5 encoder and MusicGen decoder), the image models (Stable Diffusion: the networks built after `EnableOpenCL`; Qwen-Image 2.1: the transformer step pass and the VAE decode), Speak (Kokoro's stage A), Image Enlarge (including 2× dataset transforms), Cut Out (pictures and videos; CLIPSeg always uses the CPU), Transcribe (Whisper's encoder and decoder) and Classify. Default on. A program built without OpenCL, or a load that finds no usable device, uses the CPU (a phase line says so) and never fails for it |
| `--prefill-window N` | Engine setting `prefill_window`: chat prompt tokens per prefill forward (below). 0, or 2 to 256. Default 16 |
| `--prefill-tail-window T` | Engine setting `prefill_tail_window`: 0 (automatic), 1 (no tail twin), or 2 to N-1. Default 0 |
| `--gpu-platform N`, `--gpu-device N` | OpenCL platform and device. Default 0 and 0 |
| `--test-chat-token-delay MS` | Test hook: every chat token and every prompt window waits MS milliseconds (0 to 10000), so Stop and Cancel can be checked on a tiny test model. Default 0 |
| `--test-step-delay MS` | Test hook: a speech, music or image job waits MS milliseconds (0 to 10000) after each generation step, before each network the music session reads, and twice while it loads its checkpoint, so the loading panel, progress and Stop can be checked on a tiny test model. Default 0 |
| `--test-music-frame-rate N` | Test hook: a music job decodes N EnCodec frames (1 to 100) per second of the length asked instead of the codec's frame rate, so the pico MusicGen fixtures (64 positions) stand in for MusicGen in UI checks. Default: off |
| `--selftest` | Offline checks (no checkpoint, no internet; `server/uwebuiselftest.pas`); prints `PASS`/`FAIL`/`SKIP` lines (SKIP: a check this platform cannot run), then `SELFTEST OK`; exit code 1 on a failure |
| `--selftest=NAME,NAME` | Only these sections of the checks, for example `--selftest=models,chat`; an unknown name prints the list (`csWebUISelfTestSections`) |
| `--help` | Usage |

**ffmpeg.** The server runs ffmpeg for MP3 downloads in Speak, Music,
Synth Music and Synth Sound and for the Video modes of Image Enlarge and
Cut Out. The server looks for it once at start and prints
one line, for example `ffmpeg:            /usr/bin/ffmpeg (version
6.1.1-3ubuntu5), MP3 encoder libmp3lame, H.264 encoder libx264, ffprobe
/usr/bin/ffprobe, VP9 encoder libvpx-vp9, Opus encoder libopus`, or
`cannot be used; Save as MP3 and the videos of Image Enlarge, Cut Out, Find Objects and Transcribe are
off.` and the reason. Everything
else works without it; the WAV can always be saved. To install it:

- Debian, Ubuntu: `sudo apt install ffmpeg`
- Fedora: `sudo dnf install ffmpeg-free` (or `ffmpeg` from RPM Fusion)
- Arch: `sudo pacman -S ffmpeg`
- macOS: `brew install ffmpeg`
- Windows: a build from <https://ffmpeg.org/download.html>; put `ffmpeg.exe` in a folder on `PATH`, or give it with `--ffmpeg`

A build without the MP3 encoder `libmp3lame` is reported as such, and Save
as MP3 stays off with that reason. The videos need the H.264 encoder
`libx264`, the AAC encoder `aac` and the program `ffprobe` in the folder of
the ffmpeg used (the packages above have all three, except Fedora's
`ffmpeg-free`, which has no `libx264`: use `ffmpeg` from RPM Fusion); without
one of them the start-up line says which, and the Video mode stays off with
that sentence. Video Cut Out also makes a see-through video (WebM, VP9 with
alpha, Opus sound) when ffmpeg has `libvpx-vp9` and `libopus` (the packages
above have both); without them the start-up line says `Cut Out makes no
videos with transparency.` and why, and only the MP4 over a colour is made.
The page plays the MP4 and offers the WebM to save, for video editors and
web pages; Chrome, Edge and Firefox show its transparency, Safari does not
(from documentation, not tested). An odd width or height loses its last
column or row (H.264 and VP9 take even sides). Restart
the program after installing.

**Video Enlarge, time and disk.** Each frame is enlarged as one picture, so a
video takes its frame count times the time of one such picture (for example,
on a Google Colab VM with 8 CPU threads and a Tesla T4, 256 × 144: 3.9 s per
frame on the CPU, 0.22 s per frame on the T4).
No frame is written to disk: frames go through pipes, and the only files are
the upload (at most 512 MiB) and the result being written. Frames on disk
would have needed, for 10 minutes at 30 frames a second (18,000 frames) of
1080p, about 54 GB of PNG in and 216 GB out. Limits (software rules): 512 MiB
per upload, 10 minutes, 36,000 frames, 1 to 120 frames a second, Image
Enlarge's picture limits (4,096 pixels a side, 4,194,304 pixels).

**Video Cut Out, time.** The same rule: each frame is cut out as one picture
(for example, on a Google Colab VM with 8 CPU threads and a Tesla T4, 320 ×
134 with RVM MobileNetV3, both files made in the same pass: 0.49 s per frame,
12 s for 24 frames, on the CPU; 0.08 s per frame, 2.1 s for 24 frames, on the
T4). All video kinds share the limit of 2 videos being made or
waiting.

**Subtitles into a video.** The picture is copied, so this takes seconds and no graphics
card. Limits: MP4 or MOV, 512 MiB and 4 hours per video, any size and frame rate. The disk
needs room for the video twice, and the server holds the file in memory while it arrives.

The chat flags of ChatServer that this program takes (`--kv-int8`,
`--kv-fp32`, `--ctx`, `--max-threads`, `--gpu-platform`, `--gpu-device`;
any other flag is refused as an unknown option) are parsed by
`ParseChatServerArgs` too and are kept in
`TWebUIOptions.ChatArgs`; every chat load parses them again with the engine
settings in force (`WebUIChatLaunchOptions`).

## Engine settings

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
- `use_graphics_card`: OpenCL for model inference, including 2× dataset transforms.
  Classifier training, cropping, padding and resize filters use the CPU.

**When they apply**: all four are read when a chat model loads; only
`use_graphics_card` when any other model loads (training a classifier uses
none). The server accepts a change at once. A running job keeps the
settings it started with. By default the next job that needs the model
unloads it and loads it again with the new settings through the usual
`Unloaded <name>`, `Loading <name>` phases (`TWebUICheckpointSlot` keeps the
settings each checkpoint was built with). A job reads the settings when it
starts on the compute thread. A [Chat completion](API.md#chat) with
`require_loaded: true` also checks the settings before queuing and
refuses a mismatch. The Synth screens
then offer **Load and ask** to reload with the current settings.

## Stopping the program

Ctrl+C (SIGINT) or SIGTERM stops the program cleanly: the signal handler only
sets a stop flag; within 250 ms the accept loop ends, then every job is
cancelled, the server frees (waiting for its connection threads), and the job
threads stop. Open connections get 2 seconds to finish, then the server ends
them, so a large or paused download is cut off. A second Ctrl+C ends the
program at once. SIGPIPE is ignored from the start (before `--selftest` too),
so a browser that closes a connection mid-file cannot end the program.

## Data folder

One server at a time can use a data folder. A second one changes nothing in
it and stops with exit code 1 and "Error: another WebUIServer is using the data
folder <data>. Close it, or start this one with another folder, for example
--data-dir <data>-2." `--selftest` and `--help` work while a server runs.

| Path | Holds |
| --- | --- |
| `<data>/server.lock` | An empty file that the server locks at start, before it changes anything else (`LockDataFolder` of `server/uwebuisettings.pas`). The operating system releases the lock when the server ends, also after a crash; the file stays and must not be deleted while a server runs. On a file system without locks the server prints a warning and starts |
| `<data>/outputs/` | Generated files. The server creates it at start and serves it under `/files/` |
| `<data>/outputs/<kind>/<id>.<ext>` | One output of kind `speech` (`.wav`, with its subtitles `<id>.srt` and `<id>.vtt`), `music` (`.wav`), `image` (`.png`), `upscale`, `cutout`, `colorize`, `blur`, `detect` or `erase` (`.png`, with its input `<id>.input.png`; `blur` also has its depth `<id>.depth.png`; `erase` and an image whose marked part changed also have `<id>.mask.png`), `describe` (`.png`: the picture described, the text in the record), `classify` (`.png`: the picture classified, the answer in the record), `transcript` (`.txt`, with its subtitles `<id>.srt` and `<id>.vtt`, and the same three as `<id>.r<revision>.*` once corrected), `translation` (`.txt`, that of a transcript with its subtitles `<id>.srt` and `<id>.vtt`), `synth` (`.wav`: a score rendered by `POST /api/synth`, its text beside it as `<id>.score.json`), `synth_sound` (`.wav`: a sound effect), `synth_render` (`.wav`: a studio render), `sound_check` (`.png`: the picture of a checked sound, the figures in the record), `sound_loudness` (`.wav`: a sound with its loudness set), `sound_mix` (`.wav`: a voice with music behind it), `sound_noise` (`.wav`: a sound with its steady noise lowered), `sound_cut` (`.wav`: a part of a sound, or a sound without a part), `sound_effect` (`.wav`: a sound in a room, with an echo or as over a telephone), `video_subtitle` (`.mp4`: a video with subtitles), `sort_texts` or `text_table` (`.table.json`: a [saved table](API.md#saved-table) with its texts, and the same as `<id>.r<revision>.table.json` once corrected), `column_prediction` (`.table.json`: a [table with a predicted column](API.md#predict-a-column), with its network `<id>.nn` and `<id>.encoder.json`), `forecast` (`.table.json`: a [forecast](API.md#forecast-a-column)), `find_duplicates` (`.table.json`: a [table with its groups of duplicates](API.md#find-duplicates)), `match_tables` (`.table.json`: [two tables with their matches](API.md#match-two-tables)), `stack_tables` (`.table.json`: [several tables put together](API.md#put-tables-together)), `text_labels` (`.table.json`: a [table with labels](API.md#label-texts-from-examples), with its network `<id>.nn` and `<id>.encoder.json`), `group_rows` (`.table.json`: a [table with its groups of rows](API.md#group-rows), and the same as `<id>.r<revision>.table.json` once a group has a name), `unusual_rows` (`.table.json`: a [table with its unusual rows](API.md#find-unusual-rows)), `table_totals` (`.table.json`: the [totals of a table](API.md#totals-of-a-table)), `similar_photos` (`.table.json`: the [groups of similar photos](API.md#find-similar-photos) with their thumbnails), `text_search` (`.table.json`: the [texts found](API.md#search-by-meaning) with their rows), `photo_search` (`.table.json`: the [photos found](API.md#find-photos-by-words) with their thumbnails), `animated_gif` (`.gif`, with its first picture `<id>.poster.png`), or `moving_photo` (`.gif`, with the picture at rest `<id>.poster.png`, its input `<id>.input.png` and its depth `<id>.depth.png`) |
| `<data>/outputs/<kind>/<id>.json` | Its sidecar: settings, checkpoint (none for `synth`, `synth_sound`, `synth_render`, `sound_check`, `sound_loudness`, `sound_mix`, `sound_noise`, `sound_cut`, `sound_effect`, `video_subtitle`, `column_prediction`, `forecast`, `find_duplicates`, `match_tables`, `stack_tables`, `text_labels`, `group_rows`, `unusual_rows`, `table_totals`, `similar_photos` and `animated_gif`), time, size and the numbers the client shows |
| `<data>/synth-sessions/<id>/` | One [Synth Music project](#synth-music-storage-and-recovery), including its draft, history and saved takes |
| `<data>/engine-settings.json` | The engine settings chosen on the page (above): `{"version": 1, "precision": "int8", "prefill_window": 32, "prefill_tail_window": 8}`, only the settings the page changed. Written to `engine-settings.json.tmp`, then renamed over the old file |
| `<data>/added-models.json` | The chat models the user added from Hugging Face and the classifiers trained here (see "Models the user adds" in [`CATALOGUE.md`](CATALOGUE.md#models-the-user-adds-hugging-face)), written the same way (`WriteFileReplacing` of `server/uwebuisettings.pas`) |
| `<data>/uploads/<id>.png` | An image the page sent (`POST /api/uploads`), stored as an 8-bit RGB or RGBA PNG this server wrote. Never under `outputs/`, so `/files/` never serves it |
| `<data>/datasets/<id>/` | The server stores `dataset.json` (name, source, classes, counts, resolution, state) for each [image dataset](API.md#datasets). Uploads, Hub imports and transformed copies also have PNGs in `training/<nnn>/` and `held-out/<nnn>/`. Registered server folders keep their pictures in place. The server removes unfinished copies and uploads at startup. |
| `<data>/image-styles/<id>/` | One [image style](API.md#get-apiimage-styles-post-apiimage-styles-delete-apiimage-stylesid): the uploaded LoRA file `style.safetensors`, and `record.json` (name, size, time). `upload.partial/` is an upload that has not ended; the server deletes it at start |
| `<data>/classifiers/<folder>/` | One image classifier trained here or added from a file: `classifier.nn`, `categories.json`, `training.json` (see [`API.md`](API.md#classifier-training)); listed through `added-models.json`. A `<folder>.partial/` is a training that has not ended; after a crash the next start lists it with its best network so far. A `<folder>.kept/` holds a network that could not be listed (a full disk or a damaged file, for example); the server never deletes it. At start the server lists a `<folder>/` that `added-models.json` lacks again and deletes only folders without a network |

`TWebUIOutputStore` (`server/uwebuioutputs.pas`) owns `outputs/`. An output id is
`yyyymmdd-hhnnss-zzz` of the local time, with `-2`, `-3`, ... on a clash
(only `a-z`, `0-9`, `-`; at most 64 characters). A job writes
`<id>.<ext>.tmp`; publishing writes `<id>.json.tmp`, renames the file to
`<id>.<ext>`, then the sidecar to `<id>.json`, so a listed output always has
its file. `/files/` answers 404 for names ending in `.tmp` or `.part`, so the
browser never receives a half-written file. A job that fails or is cancelled
deletes its `.tmp` files; a stopped or failed job of Sort Texts or Make a Table from
Texts first saves its finished rows. At start the server deletes every `*.tmp` left in
the kind folders, then every file whose id has no `<id>.json` (the program
stopped between the two renames), and prints how many.

**Power cuts**: the server waits until these are on disk before it reports them
as saved: the settings, `added-models.json`, `dataset.json`, the records of
imported text datasets and image styles, outputs with their sidecars and
corrections, the scores and JSON records of Synth Music projects, the best
network of a training, and classifiers added from a file. It does not wait for uploads, dataset pictures,
downloaded models, or MP3 copies. A file system that refuses `fsync` gives no
such guarantee.

Except for [Synth Music previews](#synth-music-storage-and-recovery),
the server keeps up to 200 outputs per kind
(`csWebUIMaxOutputsPerKind`). Each publish deletes the oldest outputs of
that kind beyond 200 (file and sidecar), but never the output it publishes
(a clock that stepped back can sort it last) nor one the user marked Keep
(`"kept_by_user": true` in the sidecar). Marked outputs count towards the 200;
at most 100 per kind can be marked. The transcripts of one recording are deleted
together, at the age of the newest one, and marked together; each counts as one output. A
name, a changed description or a correction marks its output Keep while that does not pass 100, unless the
user turned Keep off for it (`"kept_by_user": false`). The Speak screen says so under
its list. Deleting an output from this store bypasses the Library's Trash.

**Write errors**: an `EStreamError` or `EInOutError` while the job writes its
file or while it publishes ends the job with "The output could not be written
to <folder>. Free some disk space or check the folder's rights, then try
again." `GenerateFailureText` is only for errors of the model.

### Synth Music storage and recovery

The Library lists projects from
`<data>/synth-sessions/`, including older sessions. Each project's
`session.json` holds the working draft, up to 50 undo or redo steps and
take details. The server stores the original and kept scores in `versions/`,
full listening WAVs in `masters/` and copies of new audio and score exports in
`exports/`. Takes with the same render key share a WAV within the project.
The server sets no automatic expiry or size limit on saved takes or Trash.

Open **Storage** in the Library for totals across all readable projects,
including Trash, temporary previews and legacy renders. Open **Storage**
beside a project or in Studio for that project's files too. The project
total includes other files in its folder. The Library total counts only
files the server recognizes. When projects share a render, the server
counts it once, under the project that first requested it.

| Action | Scope and effect |
| --- | --- |
| **Apply limit** | All projects share a 250 MiB default limit for temporary previews in `outputs/synth_render/`. The server saves your positive MiB setting as bytes in `synth-sessions/preview-limit-bytes` and immediately removes the least recently used idle previews as needed. New or busy previews can put usage above the limit. |
| **Clear temporary audio** | Removes idle previews across all projects. Both preview controls preserve saved takes, scores, exports and legacy renders. Playing again recreates a missing preview. See [Temporary previews](API.md#temporary-previews). |
| **Clean up older files** | Lists old renders, mixes, section cuts, unused checks, processed inbox files and server exports over an hour old for one project. Keeps takes, history, notes and proposals. |
| **Manage history** | Lists eligible and protected versions for one project. Deleting selected versions removes them from History, Undo and Redo. The server protects the original, current, starred, renamed and kept scores, plus scores that notes, proposals, hand-offs or variations need. |

**Clean up older files** uses a separate 1 GB target for renders in one
project. It keeps renders of the current, original and starred scores,
then favours the newest variation batch and eight most recent versions.
The shared preview limit still applies to temporary audio.

**Trash** keeps files until you choose **Restore** or **Delete permanently**.
Restore a project first, then restore any takes you moved to Trash separately.
Deleting a take permanently keeps its score, history and any WAV another
take uses. Deleting a project permanently removes its drafts, history, takes,
notes, proposals, variations, checks and server exports. **Empty Trash**
covers every page, even items outside the current filters.

Deleting a project leaves browser downloads and shared render storage
alone. A render in `outputs/synth_render/` can still contain the audio and
a copy of the score. **Clear temporary audio** removes idle temporary
previews across all projects. It leaves legacy renders in place.

Review the list before confirming cleanup or permanent deletion. If the
list changes, refresh and review it again. If a file is busy, stop playback
or wait for the download or render to finish. After a partial deletion,
review the remaining Trash and retry. The server cannot restore files it
already deleted.

After an interrupted save, refresh the Library before retrying. If a take
shows **Audio unavailable** and its score still reads, choose **Download**
and **New WAV** to render a new file from the score. A different server
build can produce different audio. Keep a separate copy of the **Saved WAV**
and **Score JSON** for takes you want to preserve.

## Windows

- The same `lazbuild` line builds `bin\x86_64-win64\bin\WebUIServer.exe`.
- Model downloads use HTTPS. FPC 3.2.2 loads only the OpenSSL 1.1 libraries,
  so put the x64 `libssl-1_1-x64.dll` and `libcrypto-1_1-x64.dll` next to the
  exe or in a folder on `PATH`.
- The RAM figures are not shown on Windows.
- Ctrl+C asks the server to stop cleanly; a second Ctrl+C ends it at once.
- `WebUIServer --selftest` reports some checks as `SKIP` on Windows (symbolic
  links, `chmod`, RAM figures); a SKIP line is neither a pass nor a failure.
