# Running the Web UI server

How to start `WebUIServer` and what it keeps on disk: every command line
option, the four engine settings the page can change, how the program stops,
the data folder, and the notes for Windows. The build commands are in
[`../README.md`](../README.md). Paths such as `server/` and `client/` are
relative to the `webui/` folder.

## Contents

- [Command line options](#command-line-options)
- [Engine settings](#engine-settings)
- [Stopping the program](#stopping-the-program)
- [Data folder](#data-folder)
- [Windows](#windows)

## Command line options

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
| `--catalogue PATH` | The model list ([`CATALOGUE.md`](CATALOGUE.md)): a catalogue folder, or one catalogue file of version 1. Default: the folder `webui/catalogue`, found like `--client-dir`. A malformed file stops the program at start with a sentence naming the file, the entry and the field |
| `--ffmpeg PATH` | The program ffmpeg, for Save as MP3 and the videos of Image Enlarge and Cut Out (below; they also run the `ffprobe` in the same folder). Default: `ffmpeg` found on the `PATH` (`ffmpeg.exe` on Windows). A file that does not exist does not stop the start: the start-up line and `GET /api/system` say so, and Save as MP3 is off |
| `--debug-endpoints` | Enables `POST /api/debug/job` ([`API.md`](API.md#debug)). Off by default |
| `--test-hub-endpoint URL` | Test hook: downloads go to this server instead of huggingface.co, and a URL file `https://host/path` becomes `URL/__url/host/path`. For UI checks against a local stand-in; never needed in normal use |
| `--int4`, `--int8`, `--fp32` | Engine setting `precision`: weight storage of every chat model the program loads. Default `--int4` (ChatServer's default is `--int8`) |
| `--kv-int8`, `--kv-fp32` | KV cache storage of chat models. Default: int8, fp32 when the precision is fp32 |
| `--ctx N` | Chat context length in tokens. Default: the model's, at most 32768 |
| `--max-threads N` | CPU threads of a chat reply. Default: all |
| `--gpu`, `--cpu` | Engine setting `use_graphics_card`: OpenCL offload of every task but training a classifier on or off: chat models, the music model (T5 encoder and MusicGen decoder), the image models (Stable Diffusion: the networks built after `EnableOpenCL`; Qwen-Image 2.1: the transformer step pass and the VAE decode), Speak (Kokoro's stage A), Image Enlarge and Cut Out (pictures and videos), Transcribe (Whisper's encoder and decoder) and Classify. Default on. A program built without OpenCL, or a load that finds no usable device, uses the CPU (a phase line says so) and never fails for it |
| `--prefill-window N` | Engine setting `prefill_window`: chat prompt tokens per prefill forward (below). 0, or 2 to 256. Default 16 |
| `--prefill-tail-window T` | Engine setting `prefill_tail_window`: 0 (automatic), 1 (no tail twin), or 2 to N-1. Default 0 |
| `--gpu-platform N`, `--gpu-device N` | OpenCL platform and device. Default 0 and 0 |
| `--test-chat-token-delay MS` | Test hook: every chat token and every prompt window waits MS milliseconds (0 to 10000), so Stop and Cancel can be checked on a tiny test model. Default 0 |
| `--test-step-delay MS` | Test hook: a speech, music or image job waits MS milliseconds (0 to 10000) after each generation step, before each network the music session reads, and twice while it loads its checkpoint, so the loading panel, progress and Stop can be checked on a tiny test model. Default 0 |
| `--test-music-frame-rate N` | Test hook: a music job decodes N EnCodec frames (1 to 100) per second of the length asked instead of the codec's frame rate, so the pico MusicGen fixtures (64 positions) stand in for MusicGen in UI checks. Default: off |
| `--selftest` | Offline checks (no checkpoint, no internet; `server/uwebuiselftest.pas`); prints `PASS`/`FAIL`/`SKIP` lines (SKIP: a check this platform cannot run), then `SELFTEST OK`; exit code 1 on a failure |
| `--help` | Usage |

**ffmpeg.** "Save as MP3" on the Speak and Music screens and the Video modes
of Image Enlarge and Cut Out run the program ffmpeg (by command line; the program does
not link to its libraries). The server looks for it once at start and prints
one line, for example `ffmpeg:            /usr/bin/ffmpeg (version
6.1.1-3ubuntu5), MP3 encoder libmp3lame, H.264 encoder libx264, ffprobe
/usr/bin/ffprobe, VP9 encoder libvpx-vp9, Opus encoder libopus`, or
`cannot be used; Save as MP3 and the videos of Image Enlarge and Cut Out are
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
T4). The two video kinds share the limit of 2 videos being made or
waiting.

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
- `use_graphics_card`: OpenCL for every task but training a classifier.

**When they apply**: all four are read when a chat model loads; only
`use_graphics_card` when any other model loads (training a classifier uses
none). A
change is accepted at once, also while a job runs: the running job keeps the
settings it started with, and the next job that needs the model in memory
unloads it and loads it again with the new settings through the usual
`Unloaded <name>`, `Loading <name>` phases (`TWebUICheckpointSlot` keeps the
settings each checkpoint was built with). A job reads the settings when it
starts on the compute thread, never while another job runs.

## Stopping the program

Ctrl+C (SIGINT) or SIGTERM stops the program cleanly: the signal handler only
sets a stop flag; within 250 ms the accept loop ends, then every job is
cancelled, the server frees (waiting for its connection threads), and the job
threads stop. A second Ctrl+C ends the program at once. SIGPIPE is ignored
from the start (before `--selftest` too), so
a browser that closes a connection mid-file cannot end the program.

## Data folder

| Path | Holds |
| --- | --- |
| `<data>/outputs/` | Generated files. The server creates it at start and serves it under `/files/` |
| `<data>/outputs/<kind>/<id>.<ext>` | One output of kind `speech` (`.wav`), `music` (`.wav`), `image` (`.png`), `upscale` or `cutout` (`.png`, with its input `<id>.input.png`), `classify` (`.png`: the picture classified, the answer in the record), `transcript` (`.txt`), `synth` (`.wav`: a score rendered by `POST /api/synth`, its text beside it as `<id>.score.json`), `synth_sound` (`.wav`: a sound effect) or `synth_render` (`.wav`: a studio render) |
| `<data>/outputs/<kind>/<id>.json` | Its sidecar: settings, checkpoint (none for `synth`, `synth_sound` and `synth_render`), time, size and the numbers the client shows |
| `<data>/engine-settings.json` | The engine settings chosen on the page (above): `{"version": 1, "precision": "int8", "prefill_window": 32, "prefill_tail_window": 8}`, only the settings the page changed. Written to `engine-settings.json.tmp`, then renamed over the old file |
| `<data>/added-models.json` | The chat models the user added from Hugging Face and the classifiers trained here (see "Models the user adds" in [`CATALOGUE.md`](CATALOGUE.md#models-the-user-adds-hugging-face)), written the same way (`WriteFileReplacing` of `server/uwebuisettings.pas`) |
| `<data>/uploads/<id>.png` | An image the page sent (`POST /api/uploads`), stored as an 8-bit RGB or RGBA PNG this server wrote. Never under `outputs/`, so `/files/` never serves it |
| `<data>/datasets/<id>/` | One picture dataset for training an image classifier: `dataset.json` (name, class names, counts, state) and the PNGs this server wrote in `training/<nnn>/` and `held-out/<nnn>/` (see [`API.md`](API.md#datasets)). Never under `outputs/`, so `/files/` never serves it. At start the server deletes the datasets that were still being sent |
| `<data>/classifiers/<folder>/` | One image classifier trained here: `classifier.nn`, `categories.json`, `training.json` (see [`API.md`](API.md#classifier-training)); listed through `added-models.json`. A `<folder>.partial/` is a training that has not ended; at start the server deletes those, and the `<folder>/` that `added-models.json` does not list (only when that file was read whole), and prints how many |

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

The studio shares a **250 MiB limit** across all sessions for temporary
Synth Music previews (`synth_render`). `POST /api/synth/studio/previews/limit`
sets the limit in bytes and saves it in `<data>/synth-sessions/preview-limit-bytes`.
See [Temporary previews](API.md#temporary-previews) for what the server counts and keeps.
For other kinds the server keeps up to 200 outputs per kind
(`csWebUIMaxOutputsPerKind`). Each publish deletes the oldest outputs of
that kind beyond 200 (file and sidecar), but never the output it publishes
(a clock that stepped back can sort it last). The Speak screen says so under
its list. Delete keeps nothing else: there is no recycle bin.

**Write errors**: an `EStreamError` or `EInOutError` while the job writes its
file or while it publishes ends the job with "The output could not be written
to <folder>. Free some disk space or check the folder's rights, then try
again." `GenerateFailureText` is only for errors of the model.

## Windows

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
