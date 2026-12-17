# Web UI

A browser interface for the CAI Neural API that runs on this computer. It
offers six tasks: Chat, Speak, Music, Image, Image Enlarge and Transcribe. It downloads
the models it needs from Hugging Face and has no login: by default it listens on
127.0.0.1, so only this computer can reach it.

> **Under construction:** expect bugs and memory leaks.

## Features

- **Chat**: talk with a chat model (Qwen2.5, Qwen3, Qwen3.5, Gemma 4, SmolLM2,
  TinyLlama and others); the reply appears as it is written, and the
  conversations stay in the browser. With Gemma 4 E2B or E4B a message can
  carry pictures and sounds (add, drop or paste them).
- **Speak**: English text to speech with Kokoro 82M and its voices.
- **Music**: a clip of 5 to 30 seconds from a description, with MusicGen.
- **Synth Music**: composes and edits a written score (JSON; 17 templates to
  start from) played by 44 built-in instruments with track effects. No model
  and no download.
- **Synth Sound**: makes one of 41 sound effects with its duration, pitch and
  intensity. No model and no download. Both use the engine of the
  command-line program `examples/Synth` (see its README).
- **Image**: a picture from a description, with Stable Diffusion 1.5 or
  Qwen-Image 2.1. With Qwen-Image 2.1 the same screen also edits a picture by
  an instruction ("Make the red ball blue"): choose, drop or paste one, or
  press Edit on an earlier result. With Stable Diffusion the "High res fix"
  switch makes the picture, then enlarges it 1.5 or 2 times and refines it.
- **Image Enlarge**: makes a picture twice as wide and twice as tall with CAI
  Super Resolution. This model comes with the program. Its Video
  mode enlarges every frame of an MP4 or MOV video and keeps the sound (needs
  ffmpeg with ffprobe and libx264).
- **Transcribe**: turns the speech of a sound file (any format the browser
  plays, up to 10 minutes) into text with OpenAI's Whisper; the
  language is detected or chosen, and the text can be copied or saved.
- **Cut Out**: removes the background behind people in a picture with
  Robust Video Matting; the result is a transparent PNG. Its
  Video mode cuts out every frame of an MP4 or MOV video, carrying the
  model's memory from frame to frame, and puts it over a colour you choose
  (green, blue, white, black or grey), sound kept; with ffmpeg's VP9 encoder
  it also offers a see-through WebM to save (Safari does not show its
  transparency, from documentation). An odd width or height loses one pixel.
- **Classifiers**: trains an image classifier from start to end: save pictures from a
  folder (one subfolder per class) or a Hugging Face dataset, train a
  ready-made network on it (optimizer, learning rate and epochs can be set;
  the held-out accuracy of each epoch is shown), then classify new pictures
  with the trained model, which is kept until you delete it.
- **Datasets** lists saved datasets and a catalogue of image, text and
  chat datasets. Use **Add a dataset** to register an absolute folder
  path on the server, upload a folder from your computer or look up a public
  Hugging Face dataset. Choose the dataset type and name. For Hugging Face,
  check the suggested type for your configuration. **Remove from library**
  leaves the original server folder untouched. Keep server folders unchanged.
  Anyone with WebUI access can register folders the server can read.
  **Download…** on an image catalogue entry looks up
  its options. Choose how many pictures to save per class, then select
  **Download and convert**. Close the dialog to return to Datasets. You can
  start training separately with **Train with it**.
  For text and chat, check the download size before starting.
  The server keeps catalogue files in `<data>/corpora/<id>/` and custom
  Text and Chat imports under `<data>/imported-datasets/`. You can cancel
  downloads or delete saved datasets. WebUI does not train language models.
- **Models screen**: lists the models of every task with their download size,
  licence and memory estimate; downloads and deletes them; adds a chat model
  from Hugging Face by its name.
- **Activity**: every download, load and generation with its progress, the
  time left, and a button to stop it.
- **OpenAI-style chat endpoints** (`/v1/chat/completions`, `/v1/completions`,
  `/v1/models`) for other programs on this computer.

## Requirements

- Free Pascal 3.2.2 and [Lazarus](https://www.lazarus-ide.org/): `lazbuild`,
  or plain `fpc` with the LazUtils folder of a Lazarus install. No LCL unit is
  used.
- Linux. A Windows build cross compiled from Linux exists, but it has not
  been run on Windows yet ([`docs/RUNNING.md`](docs/RUNNING.md#windows)).
- OpenSSL for the model downloads (HTTPS). On Windows, FPC 3.2.2 loads only
  the OpenSSL 1.1 libraries: put `libssl-1_1-x64.dll` and
  `libcrypto-1_1-x64.dll` next to the exe or in a folder on `PATH`.
- Optional: an OpenCL device and its driver. Every task but training a
  classifier uses it when present; without it they run on the CPU.
- Disk space for the models you download: from a few hundred megabytes
  (Kokoro 82M) to tens of gigabytes (the largest chat models). The Models
  screen shows each size before the download.

## Build and run

From the repository folder, with Lazarus (the binary goes to
`bin/<cpu>-<os>/bin/WebUIServer`):

```bash
lazbuild webui/server/WebUIServer.lpi
bin/x86_64-linux/bin/WebUIServer
# Ready: open http://127.0.0.1:8090/ in a browser (Ctrl+C stops)
```

With plain `fpc` (the line `scripts/BuildExamples.sh` uses; that script also
compiles this program, so CI checks the build):

```bash
fpc -B -Mobjfpc -Sh -O2 -Funeural -Fu<lazutils>/lib/x86_64-linux \
  -FU/tmp/webui-units -owebui/server/WebUIServer webui/server/WebUIServer.lpr
```

`<lazutils>` is the LazUtils folder of the Lazarus install
(`neural/neuralthread.pas` uses `UTF8Process`). The units in `webui/server/`
are found beside the `.lpr`.

The `Ready` line comes only once the port is bound. When another program uses
the port, the program stops with a sentence that says so and suggests
`--port` with the next number. Ctrl+C stops the program cleanly; a second
Ctrl+C ends it at once.

## First use

1. Open http://127.0.0.1:8090/ in a browser.
2. Choose a task on Home.
3. Press Download for its model once. Image Enlarge needs no download.
4. Use the task. The results stay on the server and are listed on the
   task's screen.

## Options

The main command line options:

| Option | Meaning |
| --- | --- |
| `--host ADDR` | Listen address. Default `127.0.0.1`. Any other address prints a warning: other computers can then use the program, and it has no login |
| `--port N` | Listen port. Default `8090` |
| `--checkpoint-dir DIR` | Folder for the downloaded models. Default `~/.cache/neural-api/hub` (see below) |
| `--data-dir DIR` | Folder for the results. Default `~/.local/share/neural-api/webui` (see below) |
| `--int4`, `--int8`, `--fp32` | How chat models store their weights. Default `--int4` |
| `--gpu`, `--cpu` | Use OpenCL for every task but training, or not. Default on |
| `--ctx N` | Chat context length in tokens. Default: the model's, at most 32768 |
| `--ffmpeg PATH` | The program ffmpeg, for Save as MP3 of Speak, Music, Synth Music and Synth Sound and for the videos of Image Enlarge and Cut Out (with the `ffprobe` beside it). Default: the one on the `PATH`; without ffmpeg everything else works |
| `--selftest` | Run the offline checks and exit |
| `--help` | Show the usage text |

The page can change four of these settings under "Speed and memory". Every
option, and how a choice on the page and a flag combine, is in
[`docs/RUNNING.md`](docs/RUNNING.md).

## Where the files go

- **Models**: `--checkpoint-dir`, else `NEURAL_API_HUB_CACHE`, else
  `$XDG_CACHE_HOME/neural-api/hub`, else `~/.cache/neural-api/hub`. The
  `examples/` programs share this folder.
- **Results and settings**: `--data-dir`, else `NEURAL_API_WEBUI_DATA`, else
  `$XDG_DATA_HOME/neural-api/webui`, else `~/.local/share/neural-api/webui`.
  Results are in its `outputs/` folder; the program keeps the newest 200 of
  each kind and deletes older ones.
- **Chat conversations and page choices**: in the browser (`localStorage`).
- **Synth templates**: read from `examples/Synth/templates` below the
  current folder, or below the program's folder or one of its parents.

The layout of the data folder is in
[`docs/RUNNING.md`](docs/RUNNING.md#data-folder).

## Security

The program listens on 127.0.0.1 by default, so only this computer can reach
it. There is no login: anyone who can reach the port can use every task and
delete models and results. Requests from other sites' pages are refused, and
uploaded images are checked before they are read. Do not use `--host` with
another address on a network you do not trust. The details are in
[`docs/SECURITY.md`](docs/SECURITY.md).

## Known limits

- The program has not been run on Windows yet. There it does not show the
  memory figures, and `--selftest` reports some checks as `SKIP`.
- Only chat models can be added from Hugging Face, in the Transformers layout
  with `tokenizer.json`. A gated or private model needs `HF_TOKEN` set before
  the program starts; the page has no token field.
- Pictures and sounds in Chat: only Gemma 4 E2B and E4B read them; a sound
  of at most 30 seconds, at most 10 in a conversation. The program keeps a
  conversation's files until the conversation is deleted, the program stops,
  or the limit of kept files pushes out the least recently used; then the
  page asks to add them again. Other chat models are text only.
- An image sent to Image Enlarge or to be edited may have at most 4,096
  pixels on a side and 4,194,304 pixels in all, in a file of at most 32 MB.
- A video sent to Image Enlarge or Cut Out may have frames of that size, at most 10
  minutes, 36,000 frames and 512 MB, at a fixed rate of 1 to 120 frames a
  second. Each frame takes as long as one picture of its size.
- The memory figures on the page are estimates. The program never refuses a
  model for memory: when the estimate is above the server's memory, the
  page asks once before it downloads or uses the model.

## Tests

`WebUIServer --selftest` runs the offline checks (no model, no internet) and
prints `PASS`, `FAIL` or `SKIP` lines, then `SELFTEST OK`; the exit code is 1
on a failure.

## Documents

| Document | Holds |
| --- | --- |
| [`DESIGN.md`](DESIGN.md) | The page's design: screens, states and wording rules |
| [`docs/RUNNING.md`](docs/RUNNING.md) | Every command line option, the engine settings, stopping, the data folder, Windows |
| [`docs/API.md`](docs/API.md) | Every HTTP endpoint, its request and reply fields, error codes, job and output records |
| [`docs/CATALOGUE.md`](docs/CATALOGUE.md) | The model list: file format, models that come with the program, how to add a model, models added from Hugging Face |
| [`docs/SECURITY.md`](docs/SECURITY.md) | Request checks, body rules, response headers, files served, uploaded images |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | The server's threads, the loaded model, and how to add a job, a model family or a route |
| [`docs/CLIENT.md`](docs/CLIENT.md) | The page's JavaScript: shared layer, model store, and how a task screen is built |

## Licence

The source files of this program state the GNU General Public License,
version 2 or later; the repository's [`LICENSE`](../LICENSE) file is the GNU
LGPL 2.1 with the exception in
[`LICENSE-EXCEPTION.LGPL`](../LICENSE-EXCEPTION.LGPL). The models have their
own licences; the page shows each one before the download.
