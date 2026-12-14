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
- [Uploaded images](#uploaded-images)
- [Hugging Face token](#hugging-face-token)

## Who can reach the program

`WebUIServer` listens on 127.0.0.1 by default, so only this computer can
reach it. There is no login. `--host` with any other address prints a
warning at start: other computers can then use the program
([`RUNNING.md`](RUNNING.md#command-line-options)).

## Request checks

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
   answers 411; a JSON route takes it as a request with no length and no body.
2. It reads a body by its `Content-Length` only, stops when the peer ends the
   stream, and keeps the unread rest as unset bytes without an error. The
   server's socket handler notes the end of the stream; such a body is
   dropped and answered 400 `body_incomplete`, so nothing of it is stored.

**Chat attachments.** `POST /v1/chat/completions` refuses a message with an
image or audio part (text only). The route keeps the 1 MiB JSON rule, which
would hold a base64 attachment of at most about 750 KB.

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
icons in its CSS (select arrows, check marks, close buttons). A request that
raises an exception answers 500 with "The program could not do this. Try
again; if it keeps failing, restart the program."; the class and message go
to stdout.

## Files served

The routes are listed in [`API.md`](API.md#static-files).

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

## Hugging Face token

`HF_TOKEN` goes only to huggingface.co, but `fphttpclient` keeps it when it
follows a redirect to another host; see
[`CATALOGUE.md`](CATALOGUE.md#models-the-user-adds-hugging-face).
