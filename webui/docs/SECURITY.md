# Web UI security

What protects the Web UI server and what does not: who can reach it, the
checks every request passes, the body rule of each route, the headers of every
reply, the rules for the files it serves, and how it reads uploaded images.
The endpoints themselves are in [`API.md`](API.md). Paths such as `server/`
are relative to the `webui/` folder.

## Contents

- [Who can reach the program](#who-can-reach-the-program)
- [Request checks](#request-checks)
- [Response headers](#response-headers)
- [Files served](#files-served)
- [Excel files](#excel-files)
- [Uploaded images](#uploaded-images)
- [Uploaded sounds](#uploaded-sounds)
- [Datasets](#datasets)
- [Hugging Face datasets](#hugging-face-datasets)
- [Model files](#model-files)
- [Trained classifiers](#trained-classifiers)
- [Saved classifiers](#saved-classifiers)
- [Networks built by hand](#networks-built-by-hand)
- [Audio prompts and replies](#audio-prompts-and-replies)
- [Synth studio sessions](#synth-studio-sessions)
- [Missing files of a model](#missing-files-of-a-model)
- [Hugging Face token](#hugging-face-token)
- [The program ffmpeg](#the-program-ffmpeg)
- [Uploaded videos](#uploaded-videos)
- [The coding agent](#the-coding-agent)

## Who can reach the program

`WebUIServer` listens on 127.0.0.1 by default, so only this computer can
reach it. There is no login. `--host` with any other address prints a
warning at start: other computers can then use the program
([`RUNNING.md`](RUNNING.md#command-line-options)). With `--host 0.0.0.0` they
open it at this computer's IPv4 address; host names are refused.

## Request checks

Every request passes `CheckRequestAllowed` before routing. This is request
validation, not a login: anyone who can reach the port can use the UI.

| Check | Answer |
| --- | --- |
| `Host` is not `127.0.0.1:<port>`, `localhost:<port>`, `[::1]:<port>` or `<--host>:<port>`; with `--host 0.0.0.0`, any `A.B.C.D:<port>` in plain decimal form passes too. Without a port, port 80 is meant, here and in `Origin`. Other names never pass (stops DNS rebinding) | 403 |
| A `Content-Length` that is not 1 to 18 plain digits (`$10`, `+16`, `0x10`, 19 or more digits) | 400 `invalid_content_length` |
| `Content-Length` over the route's limit (1 MiB; 4 MiB for `POST /api/sort-texts`, `POST /api/text-tables` and `POST /api/forecast`; 16 MiB for `POST /api/predict-column`, its `fill` and its `try`, for `POST /api/label-texts`, its `fill` and its `try`, and for `POST /api/find-duplicates`, `POST /api/match-tables`, `POST /api/stack-tables`, `POST /api/group-rows`, `POST /api/unusual-rows`, `POST /api/table-totals`, `POST /api/similar-photos` and `POST /api/search-texts`; 32 MiB for `POST /api/animated-gif`, `POST /api/find-photos`, `POST /api/uploads` and `POST /api/datasets/pictures/...`; 110 MiB for `POST /api/uploads/audio`; 64 MiB for `POST /api/uploads/classifier`); the body is not read | 413, `error.code` `request_too_large` |
| A binary route (`POST /api/uploads`, `POST /api/uploads/audio`, `POST /api/uploads/classifier`, `POST /api/datasets/pictures/...`) without `Content-Length`, or with a `Transfer-Encoding` | 411 `length_required` |
| Not GET/HEAD, and an `Origin` header whose `host:port` is not one of the above (`null` included). With `--host 0.0.0.0` it must equal the `Host` of the same request, so a page on another computer's address cannot change things here | 403 |
| Not GET/HEAD, a body, and a `Content-Type` that does not start with one of the route's types (`application/json`; for `/api/uploads` and `/api/datasets/pictures/` `application/octet-stream` or `image/`, for `/api/uploads/audio` `application/octet-stream` or `audio/`, for `/api/uploads/classifier` `application/octet-stream` or `application/zip`) | 415 |
| The route's transfer slots are all taken (uploads: one in transfer per kind, so one image and one sound at a time; dataset pictures: one at a time, on their own slot; tables of Predict a Column, tables of Forecast a Column, tables of Find Duplicates, requests of Match Two Tables, requests of Put Tables Together, tables of Label Texts from Examples, tables of Group Rows, tables of Find Unusual Rows, copies of Find Similar Photos, copies of Find Photos by Words, pictures of Make an Animated GIF, tables of Search by Meaning, lists of Sort Texts and lists of Make a Table from Texts: two each) | 429 `busy` |
| The body stopped before its `Content-Length` (the peer ended the stream) | 400 `body_incomplete`; the body is dropped |
| No byte for `csWebUIReceiveTimeoutMs` (30 s) while the body is read, or the whole body not in the route's time (30 s for JSON, 120 s for uploads, tables of Predict a Column, Forecast a Column, Find Duplicates, Match Two Tables, Put Tables Together, Label Texts from Examples, Group Rows, Find Unusual Rows and Search by Meaning, the copies of Find Similar Photos and Find Photos by Words, the pictures of Make an Animated GIF, and the lists of Sort Texts and Make a Table from Texts) | 408 `request_timeout`; the body is dropped |

A body-less POST (cancel) passes with no `Origin` or this page's `Origin`.
No CORS header is ever sent, so other sites' pages cannot read replies.

**Body rule per route.** Each route has a `TWebUIBodyRule`
(`server/uwebuihttp.pas`): the largest body, the time it may take to arrive,
the accepted content types, whether the body is binary, optional
`TWebUIBodySlots` (how many bodies of the route may be in transfer at once)
and the sentences of its refusals. `AddRoute` without a rule gives
`WebUIJSONBodyRule()`, the 1 MiB JSON rule; a route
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
(`SO_RCVTIMEO`, `csWebUIReceiveTimeoutMs`, 30 s; fcl-web never reads after the
request, so it does not limit replies). Only a streamed chat or completion
reply also gets a send timeout (`SO_SNDTIMEO`, `csWebUIStreamSendTimeoutMs`,
30 s): the compute thread writes it, so a client that takes no data for that
long ends its answer as if it had left, and the next job starts. The limit is
on time without progress, not on the whole answer. Other replies have no send
limit, so a `/files/` download may be paused; when the program stops, the
server shuts down connections still open after `csWebUIStopGraceMs` (2 s). The
request line and headers must arrive within `csWebUIRequestHeadTimeMs`
(30 s), a body within the rule's `MaxBodyMs`: `TWebUISocketHandler` (the
server's `GetSocketHandler`) fails a read once that deadline has passed. So a
stalled or trickling client frees its thread and the upload's slot. 30 s
without a byte does not happen while a browser is sending. The selftest sets
shorter limits (`TWebUIHTTPServer.ReceiveTimeoutMs`, `StreamSendTimeoutMs` and
`StopGraceMs`, `TWebUIUploadsFeature.BodyTimeMs`).

What else fcl-web 3.2.2 does not do, and what follows from it:

1. It has no chunked transfer: a chunked body is never read. A binary route
   answers 411; a JSON route takes it as a request with no length and no body.
2. It reads a body by its `Content-Length` only, stops when the peer ends the
   stream, and keeps the unread rest as unset bytes without an error. The
   server's socket handler notes the end of the stream; such a body is
   dropped and answered 400 `body_incomplete`, so nothing of it is stored.

**Chat attachments.** `POST /v1/chat/completions` keeps the 1 MiB JSON rule
and takes no picture or sound bytes: it refuses ChatServer's inline
`image_url` / `input_audio` parts (`attachment_inline`), whose `data:` bytes
would reach the library's readers (`LoadImageFromFileIntoVolume`,
`LoadWav16ToVolume`) without the checks below. A message names uploads
instead (`image_upload` / `audio_upload` parts, see
[`API.md`](API.md#pictures-and-sounds-in-a-chat-message)): a picture the
server decoded once and stored as a PNG it wrote, a sound that passed
`CheckUploadedWav`. The engine reads only those files
(`LoadChatAttachmentFile`), never a path or a URL from the request. The first
chat request naming an upload moves it to the store's held list, where it
stays for the conversation's later turns: at most 40 files and 512 MiB, the
least recently used going first, until the page deletes it
(`DELETE /api/uploads/<id>`) or the server restarts (the startup cleanup).
A reply borrows its files under the store's lock, so no file is deleted while a
job reads it. Upload ids end in 32 random hex digits from the system's random
source (`CreateGUID`), so a held id cannot be guessed from the time it was
made; the `Host` and `Origin` checks keep other sites' pages from the routes.
A read failure is answered with a sentence naming the picture or sound, never
the server's path.

## Response headers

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
icons in its CSS (select arrows, check marks, close buttons). No header
restricts the microphone, which Transcribe records from after the browser asks
the user; browsers offer it only to secure pages (HTTPS, or `127.0.0.1` and
`localhost`). A request that
raises an exception answers 500 with "The program could not do this. Try
again; if it keeps failing, restart the program."; the class and message go
to stdout.

The page sanitizes a model's answer with DOMPurify, which removes `<math>`.
KaTeX makes the formulas after that, from text and with `trust` off, so a
formula cannot add a link, a picture or a script.

## Files served

The routes are listed in [`API.md`](API.md#static-files).

`Cache-Control: no-cache` and `Accept-Ranges: bytes`. Content types: html,
css, js, svg, png, jpg, wav, mp3, json, map, ico, txt; others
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

## Excel files

The server gets the cells of an Excel file, never the file: the page unpacks it, up to a 20 MB file, 64 MB per part and 100 MB
together, counted while it unpacks, and 1,000,000 filled cells with 100 million characters, and refuses one with `<!DOCTYPE`
([`CLIENT.md`](CLIENT.md#zip-and-xml)). The page reads a Word file with the same limits, and the server gets only its text.

## Uploaded images

The request, its limits and its answers are in [`API.md`](API.md#post-apiuploads); this section says how the server reads the image.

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

## Uploaded sounds

The request, its limits and its answers are in
[`API.md`](API.md#post-apiuploadsaudio); this section says how the server
reads the sound.

**One format.** The server takes exactly one sound format: uncompressed
PCM WAV, 16 bits per sample, mono or stereo, 8,000 to 48,000 samples per
second. The page decodes every other format (MP3, M4A, Ogg, FLAC, WebM, ...)
with the browser's own decoders (Web Audio) and sends 16 kHz mono 16-bit WAV,
so no compressed-audio decoder runs in the server: such decoders are large
and a usual place of memory faults on crafted files. The library's WAV reader
(`LoadWav16ToVolume`) takes any rate, any length and any number of chunks, so
of the uploads it only ever reads files that passed the check below.

**The check** (`CheckUploadedWav`, `server/uwebuiuploads.pas`), on the bytes
in memory, before anything is stored or allocated by a size from the file;
every size read is compared with the bytes present, in 64-bit arithmetic:

- `RIFF` at 0 and `WAVE` at 8, and the RIFF size equal to the file size
  minus 8 (a cut or padded file is `audio_damaged`);
- every chunk, with its pad byte, lies inside the file, and there are at
  most 16 chunks (usual files have 2 to 5; a file of millions of empty
  chunks would cost millions of reads in the library's reader);
- exactly one `fmt ` chunk of 16, 18 or 40 bytes (the sizes the format
  defines), before the `data` chunk;
- format tag 1 (PCM; compressed, floating point and extensible files are
  `audio_format_not_accepted`), 16 bits, 1 or 2 channels, 8,000 to 48,000
  samples per second, block align 2 × channels and byte rate
  rate × block align;
- exactly one `data` chunk after `fmt `, its size a multiple of the block
  align, at least rate ÷ 10 frames (a tenth of a second), and at most
  `seconds_max` (600) × rate frames.
  The length limit is checked here, on the header, before the job reads any
  sample.

Files without `RIFF`/`WAVE` are named by their signature when it is a known
sound format (MP3, Ogg, FLAC, M4A/MP4, WebM/Matroska, AIFF:
`audio_format_not_accepted`) and are `not_audio` otherwise. The checked bytes
are stored unchanged (`<id>.wav`). Transcribe and the sound check read it
once and delete it when the job ends; a chat conversation holds it for its later turns (see Chat
attachments above). No copy of the sound is kept with the result.

The header fields are read as unsigned 32-bit values and range-checked
before any is stored in a signed one, and a file shorter than a tenth of a
second is refused (`audio_empty`), so the resampled sound is never empty.

What the check cannot rule out: samples that are noise, silence or another
recording than the user meant; they give a wrong or empty text, not a fault.
Size bound: the 110 MiB body limit caps every file; 600 s at 48 kHz stereo just
fits. The server holds one sound in memory while it arrives, and at most 10
waiting ones on disk (1.1 GiB).

## Datasets

The routes are in [`API.md`](API.md#datasets). What a page can make the
server write and read there:

- **Write**: below `<data>/datasets/` only, and only names the server makes:
  `<id>/` (a time id it chose), `dataset.json`, `training/` and `held-out/`,
  `<nnn>/` (a category's position, three digits), `<pppppp>.png` (a
  picture number), `removed.png` (a picture on its way out) and `added.png`
  (a new picture of a ready dataset on its way in). The dataset name and the class names are checked
  (`IsWebUIDisplayText`: UTF-8, 1 to 80 or 100 characters, no control
  characters or text-direction marks) and kept as data in `dataset.json`;
  none of them is ever part of a path, so `../`, `a/b`, `CON` or `%2e%2e` as
  a class name changes nothing on disk (the selftest checks it). For uploads
  the server checks each picture with `DecodeUploadedImage` (see "Uploaded
  images") and writes its own PNG. It keeps both dimensions unless the client requests
  a smaller `max_side` or adds to a ready dataset whose pictures all have one
  size. It discards the original file bytes.
- **Storage limits.** The server keeps up to 20 image datasets with at most
  1,000 classes and 120,000 pictures each. It accepts one picture upload
  at a time, up to 32 MiB. The server may write up to 4 GiB of PNGs per
  dataset. This limit also applies to transformed copies. For a registered
  folder, the server writes only the registration record and reads the
  original pictures in place.
- **Adding to a ready dataset.** `POST /api/datasets/pictures/<id>/<class>?add=`
  has the checks, the upload slot and the limits of an upload to a new dataset.
  The server chooses the file name, notes the picture in `dataset.json` before
  the rename and never replaces a file. It refuses a dataset that a job uses and
  registered folders.
- **Moving and removing pictures.** `POST .../pictures/move` and
  `.../pictures/remove` name a class index, a part and a file name. The server
  accepts only a six-digit PNG name in that class folder, refuses links on the
  way there, and chooses the new name itself. It never replaces a picture:
  the target must be missing. It notes the change in `dataset.json` before it
  renames the file, and deletes a removed picture only after the new record is
  saved. At start-up it checks a noted change by the same name rules; when the
  files do not show how the change ended, it leaves them alone. It refuses
  registered folders, so the original pictures never change.
- **Cleanup**: a ready dataset stays until the user deletes it. A dataset
  still being sent is deleted after 1 hour without a request addressed to it,
  and at every start; so is a broken one (a finish that failed after it began
  to move files; until then it can only be deleted). Delete removes the
  record first, then the folder; start-up deletes folders of the dataset id
  shape without a record.
- **Links**: when `<data>/datasets` itself is a symbolic link (on Windows any
  reparse point), the store keeps nothing: at start it reads, writes and
  deletes nothing through the link, the start-up output names the folder,
  `POST /api/datasets` and `GET /api/datasets` answer 500
  `datasets_folder_linked` with a sentence that names the folder, and the
  other dataset routes find no dataset (404). A linked `<id>` folder inside a
  plain `datasets` folder is neither listed, read nor deleted. Every deletion
  goes through `RemoveFolderTree`, which removes a link without following it
  and refuses an empty, relative or root path.
- **Showing pictures.** `GET /api/datasets/<id>/pictures/...` sends only PNGs
  the server wrote. The request gives a class index, a part and a position,
  or a file name. `StoredPictureFile` takes only a six-digit PNG name, so no
  path gets through, and checks a position against the record. It refuses a
  link at `datasets`, `<id>`, the part or the class folder, for a position a
  file count or name that does not match, and a picture that is not a regular
  file.
  The route refuses registered folders.
- **Reading pictures.** The server looks up a dataset by id. `ListPictures` checks both splits before training, a
  transform or a classifier check, including dimensions, file sizes and counts. Registered folders
  require the saved fingerprint of their files to match.
- **Transforms.** A preview scans the source. A job reserves it, checks it
  again before finishing, and writes only to a new dataset. The store hides
  the unfinished copy from other requests. Only the job can add pictures,
  finish or remove it. On failure or cancellation the job removes the copy.
  Each stage, including intermediate buffers, must fit the upload side and
  pixel limits. The job bounds simultaneous RGB volumes at 16,777,216 pixels
  (192 MiB at 12 bytes per pixel), excluding codecs and model memory. It uses
  at most eight CPU workers or one Image Enlarge session. When free space
  is known, the job requires room for the largest output PNG plus more than
  16 MiB before starting and checks each write against the same reserve.
  The store's 4 GiB limit applies separately to the copy.

## Hugging Face datasets

The routes are in [`API.md`](API.md#hugging-face-datasets-post-apihub-datasetslook-up-post-apihub-datasetsdownload)
(`server/uwebuihubdatasets.pas`). What a page, and what Hugging Face's
answers, can make the server do:

- **Hosts.** Every request goes through `TWebUIHubDatasetClient.Get`, which
  fetches only an address that `IsAllowedHubDatasetURL` accepts: it starts
  with `https://datasets-server.huggingface.co/` (the dataset viewer: its JSON
  routes and the `cached-assets` pictures) or
  `https://huggingface.co/api/datasets/` (the dataset's information), is at
  most 4,096 bytes and has no space, control character, `\`, `"`, `<`, `>`
  or byte above 126. The prefix ends in `/`, so `user@other.host`, another
  port or another scheme never match. These are the hosts task C0 found
  (`tasklist.md`). The selftest's test server (`--test-hub-endpoint`) gets
  the same addresses through `TestHubURL` after the check.
- **Redirects.** None is followed (`TWebUIHubReader.IsRedirectRefused`): C0
  saw none on these routes. A 3xx answers as its status; the one 3xx used is
  the Hub's redirect of a renamed dataset, whose `Location` is read only for
  a name that passes `IsHubNamePart` twice. Each picture worker keeps its own
  HTTP connection open (`TWebUIHubReader.IsConnectionKept`). Each reader
  sets the redirect rule on every request and creates a new client if the
  host or endpoint changes. Every address, including a refreshed picture
  link, still passes `IsAllowedHubDatasetURL` first.
- **No token.** The client is made with an empty endpoint, so
  `HubCreateClient` never adds `HF_TOKEN`, also when it is set: only public
  datasets are read.
- **Picture links.** `src` comes from a remote JSON page, so it is checked by
  `IsAllowedHubDatasetURL` before it is fetched; a link elsewhere fails the
  download ("Hugging Face gave <D> an address outside ...") and nothing is
  fetched from it (the selftest checks that its test server got no request).
- **Sizes.** A JSON answer is read up to 1 MiB (the Hub's dataset
  information up to 4 MiB; a larger one leaves the licence unknown), a
  picture up to 4 MiB (`TWebUIHubReader` stops the transfer past it), each
  answer within 10 s to connect and 15 s between bytes. A JSON answer nesting
  deeper than 64 levels is not parsed (`IsJSONNestingWithin`). A look-up may
  make 16 requests and read 16 MiB. All readers of a download share the
  limits of 2 × its planned pictures + 2,000 requests and planned pictures
  × 1 MiB + 256 MiB. Before each request the reader reserves one request and
  space for the reply under a lock, then releases unused bytes when it
  finishes. Each reader retries at most 12 times per request and limits each
  pause to 60 s. All readers observe the latest retry deadline.
- **Counts from the remote JSON.** The server treats whole numbers from 0
  to 1,000,000,000 as counts and other values as unknown. A small plan can
  reduce the worker count. The server never allocates more workers or
  readers than its CPU thread count or the 100 rows of one viewer page.
  The server rejects pages with more than 100 rows, class lists with fewer
  than 2 or more than 1,000 names and more than 10,000 `/splits` entries.
- **Names from the remote JSON.** Class names reach the store only through
  `DatasetCategoryNames`, which makes them pass `CreateDataset`'s own rule
  (`IsWebUIDisplayText`, 100 characters, no repeats); as for a folder, a
  class name is data in `dataset.json`, never part of a path (folders are
  `000`, `001`, ...). A config name is kept only when it passes the same
  display rule; a class column is used only when its name has letters,
  digits, `.`, `_` and `-` (at most 64), since it goes into the `where`
  filter. Every value put into a query is percent-encoded
  (`EncodeURLElement`). Hub text in a sentence goes through `QuotedHubText`
  (64 characters, control characters as `?`).
- **Pictures.** The job uses `ReadDatasetPicture` and `DecodeUploadedImage`
  (see "Uploaded images"). It skips unreadable pictures and writes each
  accepted picture as a new PNG at the resolution the viewer supplies.
  Workers reserve pixels from checked file headers before decoding, and
  the job holds the reservations until it finishes the batch. The limit
  of 16,777,216 pixels includes retained volumes and a slot for one deferred
  decode when a batch has more than four rows. If a worker cannot reserve
  space, it keeps only the compressed reply (at most 4 MiB) until the job
  reaches that row. This bounds the full-size FPImage and RGB volume buffers
  together to 320 MiB, excluding compressed replies and decoder scratch space.
- **Revision.** The look-up pins the commit of `/splits`' `x-revision`; any
  later viewer answer (look-up or download page) with another commit or
  none stops with a sentence, so a download never mixes two versions.
- **Clean-up.** The download writes into a receiving dataset of the store;
  after Stop or a failure the task finishes it with the pictures saved so
  far. If the store refuses that, or the server is stopping, the task deletes
  it while it is still receiving (`Delete(Id, true)`: a dataset another
  request finished meanwhile is not the download's to delete); if finishing
  fails part-way, the task deletes it in any state. A server that exited
  meanwhile leaves it receiving, and the next start deletes it (as under
  "Datasets").

## Model files

A downloaded or imported model is data from someone else.

- **JSON nesting.** fpjson parses recursively without a limit, so deep nesting
  could overflow the stack and end the program. `RaiseIfJSONNestsTooDeep`
  (`neural/neuralvolume.pas`) refuses text that nests deeper than 64 levels
  before the parse, with an error that names the file. The readers in
  `neural/` call it at each load, so it also covers downloads and files that
  changed after the import. A folder import checks every `.json` file before
  it lists the model.
- **SafeTensors headers.** The reader refuses a header above 100,000,000
  bytes and a tensor shape with more elements than the data section can hold.
- **Image styles.** An uploaded style is one SafeTensors file of at most 1 GiB.
  The server keeps it as `<data>/image-styles/<id>/style.safetensors`, never
  under the name the page sent, and checks its header before listing it. An
  id must have the form the server makes, and links are not followed. No
  reply or output record has the path; `/files/` never serves it.
- **GGUF headers.** `TNNetGGUFReader` refuses a count of metadata pairs,
  tensors or array elements that the rest of the file cannot hold, before it
  allocates memory for them, and tensor shapes and offsets that overflow.
  `CreateLlamaGGUFReader` compares the layer count and the widths in the
  metadata with the stored tensors before a network is built from them.

## Trained classifiers

The routes are in [`API.md`](API.md#classifier-training).

- **Write**: below `<data>/classifiers/` only: `<folder>.partial/` while a
  training runs, renamed to `<folder>/` when a network is kept, both names
  made by the server (a time id), holding `classifier.nn`, `categories.json`,
  `training.json` and, while training, the `.tmp` files of the network and the
  record and the library's `fit.nn` and `fit.csv` (deleted before the rename).
  The name a request gives and the class names
  are data in `training.json`, `categories.json` and `added-models.json`, never
  part of a path. When `<data>/classifiers` is a link, the training fails with a
  sentence that names it and writes nothing.
- **Training input.** `TWebUIDatasetStore.ListPictures` supplies files from
  the reserved dataset. The strict loader rejects decode failures and
  dimensions that differ from the network input. An `added-models.json`
  item can name a trained folder only by a name of digits and `-`, so a
  changed file cannot point a model at another place; the path is built as
  `<data>/classifiers/<folder>/classifier.nn`.
- **Delete**: removing the model deletes `<data>/classifiers/<folder>/` with
  `RemoveFolderTree`, only after `IsSafeCheckpointPath` found no link between
  `<data>` and the network file (else 409 `unsafe_path`, nothing deleted). A
  training that ends without a saved epoch deletes its `.partial` folder; one
  that cannot be listed renames its folder to `<folder>.kept/`. Start-up
  (`RestoreClassifierFolders`, below a plain `classifiers` folder) deletes a
  `<time id>.partial` folder, or a `<time id>` folder no item names, only when
  its `classifier.nn` is missing or empty, after the same
  `IsSafeCheckpointPath` check; it lists, renames or leaves the ones with a network.
  It lists a `.partial` folder only after `ReadTrainedClassifierFacts` and
  `LoadTrainedClassifierNetwork` accept its files.
  While `added-models.json` may name a model that is not listed, it leaves
  every `<time id>` folder, and every `.partial` folder with a network, alone.
  It never touches a folder of any other name or a link.
- **Continuing or reusing a trained model**: `start_from` or `reuse_from` is an id looked up in
  the catalogue (`FindById`), never a path; the entry must be a trained
  classifier of this program (`IsTrainedByUser`, family
  `cai-image-classifier`), so its folder is the one its `added-models.json`
  item names, built as above. The job reads that folder only (`classifier.nn`
  through `LoadTrainedClassifierNetwork`, the two JSON files through
  `ReadTrainedClassifierFacts` and `ReadJSONFile`) while it holds the
  catalogue's reservation (a removal answers 409 `in_use` meanwhile), then
  writes only its own new `<folder>.partial/`: no path of the starting model
  is ever opened for writing, on success, Stop or failure. The records it
  copies (`epochs`, `stretches`, `network`) are the server's own JSON, read
  back as data; their size grows by one stretch per continuation and one item
  per epoch. For a ready dataset with a uniform resolution,
  `GET /api/classifier-training?dataset=<id>` checks the saved records of
  trained classifiers. With `start_from=<id>` alone the server checks the
  selected model and compares it with the ready datasets.
- **[Classify](API.md#classify).** The server looks up the model folder
  in the catalogue and reads `categories.json` and `training.json`.
  The job loads `classifier.nn` from that folder. The library reads the
  network file even if someone has edited it by hand. The request names
  a picture in the upload store or an existing output by id.
  The job decodes the original picture
  within the upload limits (4,096 pixels per side, 4,194,304 pixels total)
  and prepares the RGB input at the dimensions in `training.json`.
  The loader checks both dimensions and the output count against the model
  files. `top` cannot exceed the category count (at most 1,000). The server
  keeps the original pictures of at most 200 results in
  `<data>/outputs/classify/`; it deletes the oldest result not marked Keep first.
- **Memory.** The compute lane runs one training at a time, at most 500
  epochs per run and a batch of at most 1,024. `ClassifierTrainingThreadLimit`
  budgets half of available memory, taking the smaller of `MemAvailable`
  and remaining process address space on Linux when both are known. With no
  reading it budgets 1 GiB. It allows for two additional network copies,
  then one copy and two picture buffers per worker. The estimate includes
  neuron allocations, weights, gradients, optimizer state and layer buffers.
  The job fails if one worker would exceed the budget. This estimate cannot
  guarantee that all allocations will succeed.

## Saved classifiers

A classifier file (`POST /api/classifiers`,
[`API.md`](API.md#post-apiclassifiers)) can come from anyone. The server
unpacks it into memory and writes nothing before the network, the class names
and the shape of the record have passed (`server/uwebuiclassifierfiles.pas`):

- **ZIP**: exactly the three known names, once each; no folder, link, other
  file, ZIP comment or Zip64 end record. The file count is read from the end record before
  the directory. Limits of 128 MiB for `classifier.nn` and 8 MiB for each JSON
  file hold for the declared size and for the bytes that really come out; the
  checksums must match. No name in the ZIP becomes part of a path.
- **Network**: `ReadSavedNetworkLayers` reads the layers from the structure
  text, `BuildClassifierNetwork` checks them against the limits of the Train
  screen before it allocates, and the structure of the network it builds must
  equal the text, letter for letter. The data must hold exactly one finite
  number per weight of that network. The library's `LoadFromFile` trusts the
  sizes in the file, so it only ever reads a file that passed.
- **JSON**: nesting is limited before parsing, and an object may have at most 100
  fields (`TFewFieldsParser`), so names made to share one hash cannot keep the
  server busy. `PortableTrainingRecord` copies only known fields of the right
  type; names pass `IsWebUIDisplayText`. The server writes both JSON files anew.
- **Publish**: into a new `<folder>.partial/` with the network last, so a start
  after a crash deletes the folder or lists a checked classifier.

A saved file names the classes, the dataset and a starting model, as its
training record does; it holds no picture and no path of this computer.

## Networks built by hand

The routes are in [`API.md`](API.md#networks-built-by-hand).

- **What a request names**: layer kinds and settings in the list's own words
  (`kind`, `filters`, `size`, ...); never a Pascal class name, a file or a
  structure string. Unknown kinds, unknown settings and values that are not
  whole numbers in range (or a listed choice) are refused with a sentence
  before any value is used. The check reads a dataset only through the store's
  record (category count and resolution), by id.
- **How much**: a body of at most 64 KiB (413), JSON nested at most 3 deep
  (400 `too_deep`), at most 32 listed layers, at most 5,000,000 weights in all,
  at most 16,777,216 values worked on by one convolution (padded input
  positions × (kernel values + filters)) and at most 67,108,864 values held by
  all layers together (each layer's output, a dropout's mask, a non-pointwise
  convolution's prepared and padded input; upper bounds from the settings and
  the calculated output of the layer before it). `CheckLayerSizes` checks
  the entire stack before `BuildClassifierNetwork` allocates any layers.
  Each proposed dimension must fit the upload side and total pixel limits.
  At most two checks build at once (429 `network_check_busy`). Each check
  frees its network before returning.
- **No lane.** A check runs on its HTTP thread alongside training and
  writes nothing. The training route checks ready-made and custom networks
  before queuing fresh training. The job builds with the same routine and
  stores the layer list in `training.json` and the job result.

## Audio prompts and replies

[Ask an AI agent](../README.md#ask-an-ai-agent) lets you copy the preview
and decide where to paste it. On Synth Sound and in Synth Music Studio,
**Ask local model** and **Load and ask** send the preview as one message
to the Chat model on the WebUI server. WebUI contacts no external provider
and neither reads nor updates your Chat history for this request. Activity
shows the title `Chat` without a prompt excerpt.

Synth Sound includes the request, settings and catalogue.
Music includes the description, clip length and requested changes.
Both dialogs check replies in the browser and save accepted form values
in `localStorage`.

Studio sends the active description and narration choice to the WebUI
server for a preview as you edit them. The preview leaves project files
unchanged. It includes the project title, score, active description,
open notes with their positions and any parent diff. For a nonblank score,
the server can include musical measurements and findings from a saved check.
**Leave room for narration** includes the full report when available.
Read the preview before sharing.

Studio keeps the music description, change request, narration choice and
unfinished reply per project in this tab's `sessionStorage` when possible.
Opening **Advanced · Synth propose** or
choosing **Review proposal** saves the matching request on the server.
**Review proposal** also sends the reply. Anyone with WebUI access can
read the project's saved prompt and proposals.

## Synth studio sessions

The routes are in [`API.md`](API.md#synth-studio-sessions-versions-and-renders-apisynthstudio).
What a page can make the server write and read there:

- **Write**: below `<data>/synth-sessions/` only, and only names the server
  makes: `<id>/` (`YYYYMMDD-HHMMSS-xxxx`, made by the server), `session.json`,
  `versions/v<number>.json` (the number written by the server), `notes.json`,
  and while writing them `session.json.tmp`, `versions/v<number>.json.tmp` and
  `notes.json.part`, renamed over the file at once. A note's words are user
  text: kept as data in `notes.json`, shown by the page only as text nodes. A session id
  from a request must have that shape (`IsSynthSessionId`) and name a folder
  with a `session.json` before anything else is read; a version is a whole
  number looked up in `session.json`. Titles, labels and score texts are kept
  as data in those files, never as part of a path. A score's text is stored
  as sent (line ends made `\n`), and only when it reads (load and text write
  nothing for a score with problems). A title and a version's name are at
  most 120 characters.
- **How much**: a score's text is at most the 1 MiB body. A session holds at
  most 1,000 listening notes of at most 500 characters each. The server keeps
  the working draft and up to 50 undo or redo steps in `session.json`.
  The server imposes no storage cap on kept scores, Library masters or
  sessions. A page on this computer can fill the disk with them.
- **Renders** use outputs of kind `synth_render` in `<data>/outputs/`
  ([Files served](#files-served)). The studio limits temporary previews by
  bytes across projects, including the two WAVs and section cuts.
- **Library** stores project and take metadata in `session.json`. The server
  derives the full listening WAV's name from a checked render output id and
  the master path `<id>/masters/<20 hex>.wav` from the project id and render
  key. Titles and collections never enter a path. Save checks the folders,
  regular files, WAV header and byte length, then copies the master through
  a `.part` file. `GET library/master` looks up the numeric take id in the
  project, checks the master again and streams it with byte ranges.
  `GET download` serves only named exports. The server exposes no general
  file browser for sessions.
- **Trash** changes metadata until a caller confirms `library/purge` with
  the plan for the same selection and `confirm: true`. The server builds
  file names from validated project, version, batch and render identifiers,
  known document names and the export and inbox naming rules. It checks
  each parent folder and file again before removal. It skips symbolic links,
  devices, pipes and, on Unix, files with multiple hard links. It removes
  only empty folders. The server refuses removal while a selected master
  or export has an open HTTP stream. The locks coordinate server requests.
  Keep the data folder private so other processes cannot swap paths during
  a filesystem operation.
- **Ask an AI agent** uses `request.json` for the latest saved request and
  `proposals.json` for proposals. The server writes both through `.part`
  files. Project revisions, prompt keys and request ids detect stale edits.
  They grant no access rights. The server reads and deletes
  `inbox/*.json` files whose names have the shape `YYYYMMDD-HHMMSS-xxxxxx.json`
  (other names are left alone). Trust assumption: any process of the same
  user can write `inbox/` (that is how `Synth propose` hands a proposal over),
  so an inbox file is as untrusted as a pasted reply. Only regular files are
  read (a link, a FIFO or a device is skipped, checked with `lstat` and again
  on the opened file, opened without following links and without blocking);
  a file is first renamed to `*.read`, so one the server cannot move is not
  read and the state says so (`inbox_problem`), and one it cannot delete is
  never read twice. A file over 4 MiB, or nesting deeper than 64 levels, is
  not parsed and becomes a proposal marked invalid. The server treats
  local replies, pasted replies and inbox files as untrusted text.
  `POST proposal/paste` limits the request body to 1 MiB for either type
  of reply. The server limits a score to 200,000 characters, answers to
  1,000 note lines of 600 characters each and a summary to 80 characters.
  It reads JSON scores and edit operations as data, never runs reply text
  or uses it in paths, and starts no agent program. The page shows replies
  as text. The server skips the comparison in the prompt when the product
  of the two versions' line counts exceeds 4,000,000 (the matcher is
  quadratic).
- **History (`POST history/cleanup`)** requires a preview and a matching plan
  for the same session, revision and selected versions. The server checks
  references under the session lock, then saves the changed history before
  deleting files. It builds each path from a listed version number and
  checks the session and versions folders and the regular score file for
  links. The request supplies no file names.
- **Clean-up (`POST cleanup`)** handles renders and temporary files.
  What it may delete: (1) render outputs of kind `synth_render` whose sidecar
  names this session (`settings.session`), whole (`<output id>.*` through the
  output store's `Delete`, which refuses an id still being written), or one
  file beside a kept one whose name is `<output id>.m<10 hex>.listen.wav`,
  `.s<N>.listen.wav` or `.m<10 hex>.s<N>.listen.wav` (`DeleteItemFile`, never
  the main file nor the sidecar); (2) in `<data>/synth-sessions/<id>/` only
  `checks/<20 hex>.json` and `.spectrogram`, `exports/<a saved file's name>`
  (with or without `.part`) older than an hour, and
  `inbox/<YYYYMMDD-HHMMSS-xxxxxx>.json.read`. Never a version,
  `session.json`, `notes.json`, `proposals.json`, `request.json`, a batch or
  another session's file. How paths are made and checked: the session id from
  the request must have the server's shape and name a readable `session.json`;
  every other name comes from the server's own listing of a folder it built
  from that id and a fixed folder name, and must match the patterns above; no
  name from the request reaches a path (the request carries only the session
  id and the list's fingerprint, compared as text). Before a session file is
  deleted, `lstat` must find the session folder and the file's folder to be
  folders, not links, and the file a regular file (a link is never listed,
  followed or deleted, and its target is untouched); the expanded path must
  start with the session's folder. Files in use are left: a render output
  with a `.tmp` beside it, one whose listening mix a request or a lane task
  is making, the renders of any batch under way; the export lock and the
  feature's render lock are held for the whole removal (the list takes only
  the render lock). Renders are shared by key across sessions (a session
  asking for a key already rendered gets the first session's output), so
  under the session store's lock the clean-up reads every other session and
  keeps any render whose key that session keeps by the same rule (current,
  first, starred, last 8 versions, newest batch): one session's clean-up
  never removes a render another session is using. The list comes first (`dry_run`) and the
  removal needs its fingerprint, so what the page showed is what goes (409
  `cleanup_changed` when the files changed meanwhile). Sizes in `GET disk` are
  `lstat` sizes of regular files; links are not counted and folders behind
  links are not entered.
- **Links**. The store checks the sessions folder, project folder and
  `session.json` before reading a session. Keep the data directory under
  your control. These checks do not protect against local processes
  swapping files or folders between a check and an open.

## Missing files of a model

A download for a model on disk, and `POST /api/added-models/<id>/refresh`, read
only from the repository and revision the entry names; the request cannot name
another. From a repository's file list the refresh takes over only which names
of `csWebUIChatOptionalFiles`, a fixed list, are there, and the sizes. A file on
disk is never fetched again or replaced. Each missing file may have at most
64 MiB, whatever the list or the server says; a larger one is stopped and its
`.part` file deleted. The `.absent` marks are empty files the server names; they
count as no file of the model.

## Hugging Face token

`HF_TOKEN` goes only to https://huggingface.co. When a redirect leads to
another origin (scheme, host or port), the client of `HubCreateClient`
(`neural/neuralhfhub.pas`) drops the token before it follows; see
[`CATALOGUE.md`](CATALOGUE.md#models-the-user-adds-hugging-face).

## The program ffmpeg

**What is run.** One program: the ffmpeg that `TWebUIFfmpeg`
(`server/uwebuiffmpeg.pas`) found at start, given by `--ffmpeg` or found on
the `PATH` of the server (the person who starts the server chooses both; on
the `PATH` only absolute folders count, and only a file this user may run).
It runs twice at start (`-version`, `-encoders`), once per MP3
(`POST /api/outputs/<kind>/<id>/mp3`) and three times per video, four for a Video Cut Out with its WebM and for hiding faces, which runs the frame reader twice (below), and once per video that gets subtitles;
`ffprobe` from the same folder runs once at start (`-version`) and on each
video. `TWebUIFfmpegRun` gives the program
an argument list through `TProcess.Parameters`: no shell, no command string,
so no quoting, splitting or `$(...)` happens to any argument. The MP3 run is,
in this order:

```
-hide_banner -nostdin -nostats -loglevel error -xerror
-protocol_whitelist file -f wav -i file:<outputs>/<kind>/<id>.wav
-map 0:a:0 -map_metadata -1 -codec:a libmp3lame -q:a 2
-f mp3 -y file:<outputs>/<kind>/<id>.mp3.tmp
```

The first line is fixed for every run (`csGlobalFlags`). `<kind>` is one of
the output kinds and `<id>` an output id the server allocated (a-z, 0-9 and
`-`; `IsWebUIOutputId`), checked again by the store before any run; both
paths are output-store paths. No text of the request, and nothing of the
output's settings (the prompt, the spoken text) or of its file's metadata,
is in any argument. `-y` overwrites only the server's own `.tmp` name.

**What a media file could make ffmpeg do, and what prevents it.** A WAV is
written by this program, but V3 to V5 give ffmpeg files from the page, so
the run is built for a hostile file:
- *Other protocols and files.* ffmpeg's demuxers can open further URLs named
  inside a file: HLS and DASH playlists, the `concat` list, `tee`, `subfile`,
  network protocols (`http`, `tcp`, `rtmp`), and the mov `dref` data
  references. `-f <demuxer>` fixes the demuxer, so ffmpeg never probes a file
  into a playlist or list format; `-protocol_whitelist file` refuses every
  protocol but local files for that input and what it opens; the `file:`
  prefix keeps a path with `:` from naming a protocol. The mov demuxer
  follows `dref` only with `-enable_drefs 1`, which is never given.
- *Writing elsewhere.* The only output is the `.tmp` path given; `-y`
  replaces only that name. The child keeps the server's working folder;
  every path given is absolute.
- *The server's open files.* On Unix the child closes every file descriptor
  above 2 between fork and exec (`TWebUIFfmpegRun.CloseInheritedFiles`, set
  as `TProcess.OnForkEvent`: `close_range` on Linux 5.9 and later, else
  `close` on each descriptor up to the open-file limit, at most 65535; system
  calls only, no memory allocated). So ffmpeg holds no listening socket, no
  browser connection and no file of the server, and a server killed while
  ffmpeg runs leaves the port free. On Windows `TProcess` must let the child
  inherit handles for its pipes, and the server does not mark its sockets as
  not inheritable, so the child may inherit them there (not verified on
  Windows).
- *The environment.* The child gets `LC_ALL=C` and, when set,
  `LD_LIBRARY_PATH` and `SystemRoot`; nothing else of the server's
  environment, so `FFREPORT` (writes a report file) and `AV_LOG_FORCE_*` do
  not reach it.
- *Running long or printing a lot.* stdin is closed and `-nostdin` given;
  stdout and stderr share one pipe read in one loop (no deadlock on a full
  pipe), and only the last 8 KiB are kept (the whole list for the
  `-encoders` probe, at most 4 MiB). A time limit (300 s for an MP3) and the
  server's stop end the run: on Unix SIGTERM, then SIGKILL when the program
  has not ended 2 s later (covered by the selftest with a script that
  ignores SIGTERM); on Windows `TerminateProcess` at once. A request that
  waited for the encode lock while the server began to stop is refused
  before ffmpeg starts.
- *A fault inside ffmpeg* (a decoder bug on a crafted file) runs as the
  server's user with the rights of that user; it is a separate process, so
  it cannot corrupt the server's memory. Success is only a program that
  ended by itself with exit code 0 (the raw wait status is read:
  `TProcess.ExitCode` is 0 for a program a signal ended) and left a `.tmp`
  file that is not empty. Anything else (an exit code, a signal such as an
  out-of-memory kill, no file) is a failure sentence, and the `.tmp` file is
  deleted, so a cut MP3 is never kept.

**Paths sent to the page.** `GET /api/system` has the path of the ffmpeg
used, as it already has the data and checkpoint folders.

## Uploaded videos

The request, its limits and its answers are in
[`API.md`](API.md#post-apiuploadsvideo). A video is the one file ffmpeg reads
that this program did not write, so it is treated as hostile; every rule of
[The program ffmpeg](#the-program-ffmpeg) applies, and these runs are made
(`server/uwebuiffmpeg.pas`: `FfprobeVideoArguments`,
`FfmpegRawFramesOutArguments`, `FfmpegH264FromRawFramesArguments`).

**Before any program reads it.** The body is refused while it arrives when
its `Content-Length` is above 512 MiB (413, nothing read), and the bytes must
be a QuickTime box structure (`CheckUploadedVideo`: first box `ftyp`,
`moov`, `mdat`, `free`, `skip`, `wide` or `pnot`; every top-level box with a
printable type, a size inside the file, at most 100,000 boxes, exactly one
`moov`); a text file named `.mp4` is refused there. The bytes are then
written as `<uploads>/<id>.mp4.tmp`, a name the server made.

**ffprobe** (60 s limit; its stdout only, stderr read apart, so a warning
never spoils the JSON; an answer above 4 MiB is refused as damaged; the JSON
is parsed with the nesting check of every request body; Stop ends it):

```
-hide_banner -loglevel error
-protocol_whitelist file -f mov -i file:<uploads>/<id>.mp4.tmp
-show_streams -show_format -of json
```

**The frame reader** (frames as raw RGB on stdout; ffmpeg turns them upright
as the rotation says; `fps=N/D` repeats or drops frames to the fixed rate;
the scale to the server's own W:H makes every frame exactly the size the
reader expects, even in a file whose frames change size; at most
`frames_max` + 1 frames, so a file longer than its index said is stopped and
refused):

```
-hide_banner -nostdin -nostats -loglevel error -xerror
-protocol_whitelist file -f mov -i file:<uploads>/<id>.mp4
-map 0:<video stream index> -an -sn -dn
-vf fps=<N>/<D>,scale=<W>:<H>:flags=bicubic,setsar=1,format=rgb24
-frames:v <frames_max + 1> -f rawvideo -pix_fmt rgb24 pipe:1
```

A part of the video reads exactly its own frames (`-frames:v <frames of the
part>`). When it starts at frame F > 0, reading begins at frame S, 10 seconds
earlier (`csWebUIVideoPrerollSeconds`) or at the video's start, and the frames
before F are dropped: `-ss <(2S - 1) × D / 2N in microseconds>us` before
`-protocol_whitelist` and `fps=<N>/<D>:round=down` (both only when S > 0), then
`,trim=start_pts=<F - S>,setpts=PTS-<F - S>` after `fps`. The times of the
request are checked as numbers and turned into frame numbers; every number in
an argument is computed from those.

**The encoders** (raw frames from the server on stdin; the sound stream is
the only thing they read of the upload). Every video gets the H.264 MP4;
Video Cut Out adds the see-through WebM (VP9 with alpha) when ffmpeg has
`libvpx-vp9` and `libopus`, a second run fed the same frames with their alpha:

```
-hide_banner -nostdin -nostats -loglevel error -xerror
-f rawvideo -pixel_format rgb24|rgba -video_size <W>x<H> -framerate <N>/<D> -i pipe:0
-ss <F × D / N in microseconds>us   (only for a part that starts at frame F > 0)
-t <frames × D / N in microseconds>us -protocol_whitelist file -f mov -i file:<uploads>/<id>.mp4   (only with sound)
-map 0:v:0
-map 1:<sound stream index> -c:a copy | -c:a aac -b:a 192k | -c:a libopus -b:a 128k (WebM)   (only with sound)
-map_metadata -1 -map_chapters -1
-vf scale=out_color_matrix=bt709:out_range=tv,format=yuv420p|yuva420p,setsar=<n>/<d>
-colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv
MP4:  -c:v libx264 -preset medium -crf 18 -movflags +faststart -f mp4 -y file:<outputs>/<kind>/<id>.mp4.tmp
WebM: -c:v libvpx-vp9 -crf 30 -b:v 0 -deadline good -cpu-used 4 -row-mt 1 -auto-alt-ref 0 -f webm -y file:<outputs>/video_cutout/<id>.webm.tmp
```

**Subtitles into a video** (`FfmpegSubtitleVideoArguments`; one run, 10 minutes at most, no
frame is decoded). The second file is an SRT the server writes from the stored lines as
`<id>.srt.tmp`, deleted after the run; their text is never in an argument:

```
-hide_banner -nostdin -nostats -loglevel error -xerror
-protocol_whitelist file -f mov -i file:<uploads>/<id>.mp4
-c:s text -keep_ass_markup 1
-protocol_whitelist file -f srt -i file:<outputs>/video_subtitle/<id>.srt.tmp
-map 0:<video stream index> -c:v copy [-tag:v hvc1]   (the tag: HEVC only)
-map 0:<sound stream index> -c:a copy | -c:a aac -b:a 192k   (only with sound)
-map 1:0 -c:s mov_text -disposition:s:0 default -map_metadata -1 -map_chapters -1
-movflags +faststart -f mp4 -y file:<outputs>/video_subtitle/<id>.mp4.tmp
```

Its uploads (`POST /api/uploads/subtitle-video`) pass the same box check and ffprobe run, but not
the frame limits, so they are a kind of their own (`wukSubtitleVideo`) that no frame job takes.

The `style` of hiding faces is one of two fixed words and is never in an argument.
The background colour of Video Cut Out is a name from a fixed list
(`csWebUICutoutBackgrounds`; another value is refused) and is never in an
argument: the server composites the frames itself.

Every value in these lists is a number the server computed from ffprobe's
answer (stream indexes, sizes, the frame rate and the sample aspect ratio as
two integers each), a fixed word, or a path the server made; the file name
the user chose is never in an argument. ffprobe's answer is data: every
number is range-checked before it becomes an integer (stream index 0..65535,
sides up to 1,000,000, frame and pixel-shape fractions of positive integers,
pixel shape up to 10000:1, rotation within ±360, frames and seconds clamped
just above their limits; a NaN, a negative or a non-number is "damaged"),
then the limits apply (1 to 120 frames a second, the picture limits of Image
Enlarge, 600 s, 36,000 frames) before any frame is read, and the frame loop
reads exactly width × height × 3 bytes per frame into a buffer of that size.
Any other failure while reading the answer is refused as `video_not_read`.

**Pipes.** The server reads the frame reader's stdout and writes the
encoder's stdin itself; each child's stderr is read apart and only its last
8 KiB kept. The encoder's stdin is non-blocking on Unix, and while it waits on
one program the server keeps reading both stderr streams, so neither program
can stall the other. What ends the runs: a step that waits more than 300 s
(`csWebUIVideoStepTimeLimitMs`) gets SIGTERM, then SIGKILL 2 s later, and
fails with ffmpeg's sentence; on Stop, and on any failure of the job (a
model error, a refused frame), the job frees the loop, which sends SIGKILL to
each run still going and waits for it to end (no SIGTERM first: nothing of
the output is kept). SIGPIPE is ignored by the program from its start
(`IgnoreBrokenPipes` in `WebUIServer.lpr`, before the selftest too), so a
write to an encoder that ended is an error sentence, not the end of the
server. No frame is written to disk: the only files are the
upload, the output's `.tmp` files (and the WebM's) and its poster's `.tmp`, deleted on failure and
Stop, and at start (`*.tmp` of the outputs, every upload).

**What stays a risk.** ffmpeg's and ffprobe's H.264, HEVC, AAC and other
decoders run on the uploaded bytes; a fault in one runs as the server's
user (a separate process, so not inside the server's memory). Keep ffmpeg
updated from the system's packages.

## The coding agent

`--coder FOLDER` lets a chat model propose shell commands and file writes
([`API.md`](API.md#coder)). Each one runs only after a yes to
`POST /api/coder/approval`. Without the flag the routes do nothing.

- **The folder is a starting point, not a sandbox.** Commands start in it and
  relative file names begin there. An approved command has all the rights of the
  user who runs the server: it can read, change and delete that user's files
  anywhere, use the network, and read the server's environment variables
  (`HF_TOKEN` too; only `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` are removed). A
  write goes to the path that the request shows as `write_target`, which may be
  outside the folder.
- **Who can say yes.** There is no login. Every program and every account on this
  computer can reach a loopback port, and so can whoever uses a port forwarded to
  it (`ssh -L`, a container, a proxy). Each of them can start tasks and approve
  them, and so can a command you approved. Use `--coder` only on a computer whose
  accounts and programs you trust.
- **What is refused.** The program does not start with `--coder` and a `--host`
  other than `localhost` or a full `127.x.x.x`: any other name, a short form or an
  IPv6 address would make it listen on every network. Nor does it start with a
  folder that does not exist. The
  [request checks](#request-checks) keep other sites' pages out. No request can
  turn on auto-approve or change the folder, the time limit of commands, the step
  limit or the system prompt (400 `unknown_field`), and
  `NEURALCODER_AUTO_APPROVE` has no effect. An answer counts only for the request
  whose id it names, once; a page left open from before a restart cannot answer a
  new request.
- **A write is of the file that was shown.** The server looks at `write_target`
  when it asks and again after the yes. It does not write when the path now leads to
  another place, when a file appeared or went away, or when a file to replace has
  other content (above 16 MB: another size or time). It still appends to a file
  whose content changed, because that loses nothing. Between this check and the
  write there is a very short time in which another program can still change the
  file.
- **The old text goes to the page.** While a request to replace a file waits,
  `GET /api/coder` holds its text of up to 128 KB, whatever file the model named. It
  is not in the events and goes away with the answer. The server does not open pipes
  and devices to look at them.
- **An undo touches only what the Coder wrote.** `POST /api/coder/undo` names a
  save of this conversation, never a path. The server restores or deletes the file
  only when no symbolic link has come into its path and the MD5 of its whole
  content is that of the save, or of what a failed undo of it left. Between this check and the change there is the same
  very short time as for a write.
- **The old content stays in memory.** For the undo the server keeps the bytes of each
  replaced file (up to 4 MB each, 32 MB together) until New task or the end of the
  program. It never sends them, or their MD5, to the page.
- **What the page shows is written by a model.** A command or a file can hold
  control characters that hide a part of it, and text it read from a file or the
  network can steer the model. The page shows the whole content as plain text
  with such characters marked ([`CLIENT.md`](CLIENT.md#coder)).

- **Long outputs are on disk for a while.** The whole text of an output that was cut
  is in a file in the temporary folder that only this user can read. A new
  conversation and the end of the program remove these files.

Stop and the end of the program reject the pending request and kill the running
command with everything it started in its session.
