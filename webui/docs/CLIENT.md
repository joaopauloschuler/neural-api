# Web UI browser code

The JavaScript of the page in `client/js/`: the shared layer `window.webui`,
the model store, the hash routes, the Models screen and its add dialog, Chat,
Speed and memory, the shared task screen component, the shared file choice,
picture choice and sound file, the shared picture screen, the Speak, Image, Music, Image Enlarge, Cut Out and Transcribe screens, and the Classifiers screen. What the page shows and its wording are in
[`../DESIGN.md`](../DESIGN.md); the endpoints it calls are in
[`API.md`](API.md). Paths such as `client/` are relative to the `webui/`
folder.

## Contents

- [Shared layer (`client/js/webui.js`)](#shared-layer-clientjswebuijs)
- [Model store (`client/js/checkpoints.js`)](#model-store-clientjscheckpointsjs)
- [Hash routes](#hash-routes)
- [Models screen](#models-screen)
- [Add a model dialog](#add-a-model-dialog)
- [Chat](#chat)
- [Speed and memory](#speed-and-memory)
- [Task screens (`client/js/taskscreen.js`)](#task-screens-clientjstaskscreenjs)
- [Speak](#speak)
- [Image](#image)
- [Music](#music)
- [Synth Music](#synth-music)
- [Synth Sound](#synth-sound)
- [Picture screens (`client/js/picture-screen.js`)](#picture-screens-clientjspicture-screenjs)
- [Image Enlarge](#image-enlarge)
- [Cut Out](#cut-out)
- [Transcribe](#transcribe)
- [Datasets](#datasets)
- [Classifiers](#classifiers)
- [File choice (`client/js/file-choice.js`)](#file-choice-clientjsfile-choicejs)
- [Picture choice (`client/js/image-choice.js`)](#picture-choice-clientjsimage-choicejs)
- [Sound file (`client/js/sound-file.js`)](#sound-file-clientjssound-filejs)
- [Job indicator and listeners](#job-indicator-and-listeners)

## Shared layer (`client/js/webui.js`)

`client/js/webui.js` is a plain script (no modules, no build step) that
defines `window.webui`, like `webui-shell.js`. Screen scripts are plain
scripts loaded after it.

| Name | Does |
| --- | --- |
| `webui.api.get(path, options)`, `.post(path, body, options)`, `.postFile(path, file, options)`, `.del(path, body, options)` | JSON request; every POST and DELETE carries `Content-Type: application/json` (a DELETE sends `body` only when one is given); `.postFile` sends a `Blob` as the raw body with `Content-Type: application/octet-stream` (the uploads of the file choice). `options.cache` is the fetch cache mode (default `no-store`; the catalogue uses `no-cache`, so the browser asks with the ETag and an unchanged catalogue costs a 304); `options.signal` is an `AbortSignal` of the caller (one aborted already sends nothing; the listener on it is removed when the request ends). Resolves the reply, rejects with `webui.ApiError` `{status, message, code, details, isConnectionError, isTimeout}` (`code` = the reply's `error.code`, `''` without one; `details` = the reply's whole `error` object, null without one: Synth reads its `problems`; `status` 0 = no answer, a cut-off answer, or no answer within `options.timeoutMs`, default 10 s; `0` = no timeout, for a request that waits on a job or on Hugging Face; the caller's abort rejects with `isAborted` true and never shows `#connection-lost`). `message` is the server's sentence without a leading exception class; a reply without one gives `webui.api.INTERNAL_ERROR_TEXT` ("The program could not do this. Try again; if it keeps failing, restart the program.") and the status goes to the console. `webui.api.plainMessage(text)` drops the class from a stream's error frame |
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
| `webui.announce(text)` | Sentence for `#job-announcer`; sentences that come within its 50 ms wait are read together, in order (a classify result and the end of the training it waited for arrive in one poll) |
| `webui.copyText(button, text)` | Copies text to the clipboard (a hidden text box with `execCommand('copy')` where the Clipboard API refuses); the button's text label reads "Copied" for 1.5 s, then its own label again; announces "Copied.". Chat's Copy buttons and Transcribe's "Copy text" use it |
| `webui.setAlertText(element, text)` | Text of a `role="alert"` element, spoken on every call (emptied, the sentence 50 ms later; a newer call cancels the one on its way). The add dialog and the rename field of the Models pane use it |
| `webui.storage.get(key)`, `.getJSON(key)`, `.set(key, text)` | `localStorage` that never throws (a private window may refuse it): `null` for an absent or broken value; a refused write is dropped |
| `webui.GB` | 1024³, the unit `formatBytes` writes as GB |
| `webui.formatBytes`, `formatBytesOf`, `formatClock`, `formatDuration`, `formatEta`, `formatPercent`, `estimateSecondsLeft` | Text as [`DESIGN.md`](../DESIGN.md) words it |
| `webui.jobProgressText(job)`, `jobElapsedText(job)`, `jobEtaText(job)`, `jobDisplayKind(job)`, `jobScreenHash(job)` | Job texts used by the Activity panel ("Starts after Image · cat (about 40 s left)" for a queued job), and the screen a row links to (`#checkpoints` for downloads and freeing memory) |
| `webui.renderPhaseLog(list, detailsPre, job, screenRules, maxLines)` | Plain lines of the job's `phases` (the screen's rules `{pattern, text}` first, then the common ones: a server line `Reading …` or `Preparing …` as it is, `Unloaded X` → "Taking X out of memory", `Loaded X` → "X is ready", `Loading X` → "Starting"; a line no rule matches is left out, a repeat is dropped): the last `maxLines` (default 4) in the phase log (`data-state` done / running / failed), every raw line in the Details `<pre>`. When the log is longer than `maxLines` and its first phase is `Unloaded X`, that line stays first and the last `maxLines - 1` follow |
| `webui.jobs.follow(id)`, `webui.jobs.unfollow(id)` | A screen shows this job and announces its end itself; the Activity panel's announcement leaves it out. `unfollow`: the screen let it go, Activity announces it again |
| Synth jobs | A sound (kind `synth_sound`) links to `#synth-sound`; a score (kind `synth`) and a studio render (kind `synth_render`) link to `#synth-music`. Studio renders are never announced (the studio renders at every edit). A render dropped because a newer request of its session came (`result.superseded` true) reads "Replaced by a newer request", not "Stopped" |
| `webui.placeRows(list, rows)` | Puts the rows into the list in this order with the fewest moves (a row already in place keeps its focus) and removes the rows after them; the Models screen's lists and the Trainings list |

## Model store (`client/js/checkpoints.js`)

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
| `.needsMoreMemory(entry)`, `.stateText(entry)` | True when `ram_bytes` is above `total_ram_bytes`, both rounded to GB as the warning shows them (false when either is unknown); the state sentence of [`DESIGN.md`](../DESIGN.md) ("Downloading · 42%", "Partly downloaded · 1.2 GB here", ...) |
| `.recent(task)`, `.noteUsed(task, id)` | The ids of the last five models used for the task that are still listed and on disk, newest first (`localStorage` key `webui.checkpoint.recent.<task>`); Chat notes its model when a reply starts, Speak, Music and Image when the server accepted the request |
| `.downloadJobHash(job)` | `#checkpoints/<task>/<id>` of a download job's entry (from `result.checkpoint_id`, or the `job_id` an earlier state reply named), else null; the Activity row links there |
| `.subscribe(fn(store))` | Runs after every change, and on every jobs poll while a download runs |

It renders the Home tiles, the model choice `#<screen>-checkpoint-choice` of
Chat, Speak, Music, Image and Transcribe (Image Enlarge and Cut Out have none) ([`DESIGN.md`](../DESIGN.md) "Model choice": hidden without a model on disk,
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

## Hash routes

Hash routes (`client/js/webui-shell.js`): `#<screen>/<sub-path>` shows
`<screen>` and puts the sub-path in the screen's `data-route`; a hash that
names no screen is Home. After each change it fires `webui:route` on
`document` (`detail`: `{screenName, subPath, isScreenChange}`).
`isScreenChange` is true only when the screen itself changed; then its `h1`
takes the focus and the page scrolls to the top. `#synth-music` and `#synth-sound` are the Synth Music and Synth Sound screens. `#checkpoints/chat`,
`/speech`, `/music`, `/image`, `/upscale`, `/cutout` and `/transcribe` open the Models screen with that task chosen
(from another screen the search is emptied: "More models" and the panel's
"Choose another chat model" use it); `#checkpoints/<task>/<id>` and
`#checkpoints/all/<id>` also open that entry's detail pane (a row click sets
that hash, so Back closes the pane); `#checkpoints/add` opens the dialog "Add
a model from Hugging Face" over the list as it is (task, search and pane
stay); another sub-path is the plain Models screen with the task All.
`#classifiers/new[/download/<job id>]`, `#classifiers/train/<dataset id>[/<job id>]` and
`#classifiers/classify[/<model id>]` pick the views of the Classifiers screen
(below).

## Models screen

`client/js/checkpoints-screen.js` (loaded after `checkpoints.js`) runs the
Models screen as [`DESIGN.md`](../DESIGN.md) describes it: one list of groups (one group per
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
from list ([`DESIGN.md`](../DESIGN.md)).

## Add a model dialog

`client/js/checkpoints-add.js` (loaded after `checkpoints-screen.js`) runs the
dialog `#add-model-dialog` ([`DESIGN.md`](../DESIGN.md), "Add a model from Hugging Face"). The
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

## Chat

`client/js/chat.js` (loaded after the vendored marked, DOMPurify and
highlight.js, and after `file-choice.js`, `image-choice.js` and
`sound-file.js`, whose shared functions it uses) runs the Chat screen:

| Part | Does |
| --- | --- |
| Conversations | One `localStorage` key per conversation, `webui.chat.conversation.v1.<id>` (`{id, title, isTitleSet, systemPrompt, createdMs, updatedMs, messages: [{id, role, text, attachments, state, error, tokenCount, tokensPerSecond, attachmentText, model, hasReasoning, reasoningMarks}]}`; a user message's `attachments` are `[{kind, upload, name, thumbnail, seconds, isGone}]` and its `attachmentsNote` the sentence after a change, an assistant's `reasoningMarks` `{start, end}`), and `webui.chat.open.v1` (the conversation open last). Each conversation and message is checked on load: bad messages are dropped, bad fields repaired, unreadable conversations removed; an attachment without a known kind or a usable upload id is dropped, a thumbnail that is not a `data:image/jpeg` or `data:image/png` URL of at most 30,000 characters is left out. A write the browser refuses for lack of room drops the thumbnails of that conversation, then of the others, and tries again (the ids stay). A reply saved while `streaming` (the partial text is saved every 3 s) loads as `stopped`. Another tab's change arrives through the `storage` event and replaces that conversation here, except the one this tab is writing a reply into. Newest first; title from the first user message until renamed. A full storage shows "This conversation was not saved." in `#chat-error`; a start-up that cannot read storage shows "The saved chats could not be read." with a "Reset chat storage" button |
| Sending | `POST /api/chat/load` first (screen state `loading`; the panel shows, while the load waits behind another task, "Starts after <title> (about 40 s left)" in `#chat-loading-wait`, then at most 4 plain lines made from the job's `phases`, "Reading the model files", "Preparing memory", ..., the time so far in `#chat-loading-elapsed`, and the engine's own lines under Details), then `fetch('/v1/chat/completions')` with `stream: true`, `stream_options.include_usage` and a new `request_id`, read with a stream reader that splits `data:` lines across chunks. The reply's job carries the `request_id` in `result`, so `chat.js` finds it in `webui.jobs`: while it is queued the reply reads "Waiting for <title> to finish"; while it loads the model again (another task took it out of memory) the loading panel shows its phases. The load and reply jobs are `follow`ed, so Activity does not announce them again. Stop sends `POST /api/chat/stop` with that `request_id`, aborts the fetch and cancels a running load job; the reply ends `stopped` with its partial text and Regenerate. The history sent leaves out a question whose reply has no answer text (stopped before any, reasoning only, or failed), so user and assistant turns alternate. `context_length_exceeded` and `request_too_large` show "This conversation is longer than the model can read. ..." A user message with attachments is sent as parts: one `image_upload` / `audio_upload` per attachment, then the text; every reply goes back in the history as its answer, without thinking blocks |
| Pictures and sounds | Offered while `attachments` of `GET /api/chat/defaults/<id>` of the selected model is not empty, checked against its `attachment_limits` ([`DESIGN.md`](../DESIGN.md) "Pictures and sounds in a message" has the parts and words). `#chat-attach`, a drop on `.chat-main` (`webui.fileChoice.isFileDrag`) and a paste into `#chat-input` call `addFile(file, target)`: the kind comes from the file's type (`image/`, else `audio/` or `video/`); a picture goes through `webui.imageChoice.readPicture`, `tooManyBytesText` and `tooLargeText` against `attachment_limits.picture` (taker "this program"), `thumbnailUrl` and `fileToSend`; a sound through `webui.soundFile.decode`, `soundFields` with `sound_seconds_max` and `wavBlob`. Uploads run one after the other (`enqueueUpload`, `webui.api.postFile`). A card's state is `reading`, `sending`, `ready`; a card removed while it is read is never uploaded. Cards belong to the open conversation: `dropPendingAttachments` removes them (and deletes their uploads) when another conversation opens, on New chat and when it is deleted; `pagehide` deletes the uploads of cards never sent with `fetch(..., {keepalive: true})`. One function, `attachmentsBlockReason(isSend)`, gives Send's reason (`setDisabledReason(send, 'chat-attachments', ...)`) and, without the cards' part, Regenerate's and Send again's (`refuseResend`); an empty box with cards gets "Type a question about the picture.". A refusal goes to `#chat-attach-error` with `webui.setAlertText`. Remove, deleting a conversation, and the messages Edit cuts call `DELETE /api/uploads/<id>` (errors ignored; an id still named by a kept message is not deleted). On 404 `upload_unknown` the attachments named in `error.uploads` get `isGone`; "Add it again" (`target` = `{conversationId, messageId, attachment}`, the file input's `accept` set to that kind, another kind refused) looks the conversation and message up again by id when the upload has arrived (`findCurrent`; gone: the new upload is deleted), replaces `upload`, `name`, `thumbnail` / `seconds` in place, deletes the old id, writes `attachmentsNote` when an answer follows the message, and moves the focus to the message box. After a reply with attachments, `GET /api/jobs` (by `request_id`, asked again while the job still runs, at most 4 times) gives `attachments_encoded` and `attachment_ms` for `attachmentText` ("1 picture read in 10.8 s", the noun from the kinds of the question's attachments), saved into the message found again by id |
| Settings | `localStorage` key `webui.chat.settings.v1`; only the values the user chose are sent (`temperature` from Creativity, `max_tokens`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`). The engine uses one sampler, top-k before top-p before min-p: filling one of the three boxes empties the other two, and the request sends those two as 0. Placeholders show `GET /api/chat/defaults/<id>` of the chosen model |
| Rendering | `marked.parse`, then `DOMPurify.sanitize` (images, forms, styles, embedded media, `id`, `name` and `data-*` attributes removed), then every `class` is removed except `language-*` on `<code>`, then each `<pre>` becomes a `tpl-code-block` highlighted with highlight.js when the language is known (the common build plus Delphi/Pascal). Clicks act only on `button[data-action]`, so reply text cannot trigger an action. Only the streaming message is redrawn, at most every 80 ms; a finished reply updates only its own element and a failed one is announced once through `#job-announcer`. Reasoning: see `GET /api/chat/defaults/<id>` in [`API.md`](API.md#chat) and the next row |
| Thinking block | One splitter, `splitReasoning(message)`, for two mark pairs. The reply's `reasoningMarks` (from `reasoning_marks` of the defaults when it started: Gemma 4's `<|channel>` / `<channel|>`, special tokens the model cannot write as text) go through `splitModelMarks`: every block between the marks is reasoning (the channel word "thought" after the start mark dropped; the blocks joined by a blank line), the rest the answer, as `Gemma4StripThinking` cuts them; no code-block rule. `<think>` / `</think>` for a reply with `hasReasoning`: the start mark optional, the first end mark outside a fenced code block ends the one block. It works on the whole text so far, so a mark cut between two chunks is found once its second part arrives; meanwhile a streaming tail that is a beginning of a mark is not shown |
| Focus | After Send, Stop and the end of a reply, focus returns to `#chat-input` unless it is in the settings panel or the conversation list |
| Keys | Enter sends, Shift+Enter starts a new line (the box's placeholder says so); in a message being edited Ctrl+Enter sends it again and Escape leaves it as it was |

## Speed and memory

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

## Task screens (`client/js/taskscreen.js`)

`webui.createTaskScreen(config)` runs the shared part of the Speak, Music,
Synth Sound, Image, Image Enlarge, Cut Out and Transcribe screens. Element ids follow
[`DESIGN.md`](../DESIGN.md) with the screen prefix (`speak-form`, `speak-submit`,
`speak-stop`, `speak-progress`, `speak-phase-log`, `speak-phase-details`,
`speak-progress-text`, `-eta`, `-bar`, `speak-error`, `-title`, `-text`,
`speak-result-empty`, `speak-result-clip`, `speak-recent`, `speak-clip-list`).

| `config` key | Holds |
| --- | --- |
| `screen`, `task`, `kind`, `endpoint` | Id prefix, catalogue task, output kind, POST address (`speak`, `speech`, `speech`, `/api/speech`); `endpoint` may be a function of the body (Image: `/api/image-edit` for a body with `upload` or `output`). `task` null: a screen with no model (Synth Sound): it is always ready, sends no `model` and asks no memory question |
| `readForm()`, `writeForm(values)`, `validate(values)` | The form as a plain object; set it back (remembered values, Reuse settings); the reason sentence that blocks submit, or `''` |
| `requestBody(values)` | The POST body, or a promise of it (Image Enlarge uploads the image first; a rejection shows its message in the error area); the component adds `model` (the selected checkpoint) |
| Optional: `formFocus()` | The form's element for the focus after Stop, a failure or a delete when the form has no text box (Image Enlarge: "Choose an image" or "Choose another image") |
| `renderResult(output, isNew)`, `renderItem(output)` | Fill the result area; return one list element. In the element the component wires `data-action="delete"`, `reuse-settings`, `open` (shows it in the result area), `play` (with `playerId`) and `download` (an `<a>`: `href`, `download`), each when present |
| Optional: `playerId` | The `<audio>` of an audio screen (`speak-player`, `music-player`): the component sets its source for the output shown, plays a new output once, plays a row's clip on `data-action="play"`, and empties it when its clip is deleted |
| Optional: `seedLineId`, `useSeed(seed)` | The result's seed line (`music-result-seed`, `image-result-seed`): the component shows it with "Seed 123456" in its `data-field="seed"` part when the output's `info.seed` is a whole number, else hides it; its `data-action="use-seed"` button calls `useSeed(seed)` (the screen sets its seed control to Fixed with that number and returns the element to focus), then saves and checks the form |
| `fileName(output)` | The name of a saved file (`speech-<id>.wav`) |
| Optional: `hasMp3` | Save as MP3 (Speak, Music and Synth Sound): `#<screen>-save-mp3` in the result panel and the `data-action="save-mp3"` button of each row. A press sends `POST /api/outputs/<kind>/<id>/mp3` (timeout 330 s; the server's limit is 300 s), then saves the answer's `url` through a temporary `<a download>` named `fileName(output)` with `.mp3` (no blob URL). `mp3MakingIds` keeps every button of that output disabled with "Making the MP3…" until the answer; a failure goes to `#<screen>-mp3-error` with `webui.setAlertText`, naming its clip ("Save as MP3 of "Hello. This clip…": ..."), and is cleared when another clip is shown; the focus goes back to the pressed button, or to that clip's row button when a list reload replaced the row. `ffmpeg.mp3_unavailable_text` of `GET /api/system` (`webui.onSystem`) disables the buttons through `webui.setDisabledReason` (key `ffmpeg`), its sentence in `#<screen>-mp3-reason`; a row's button also carries it as its `title` |
| `submitLabel`, `failureTitle`, `deleteTitle`, `deleteText(output)`, `keptText(maxKept)` | Words: the submit button's label, the error title ("The clip was not made."), the confirm dialog, the sentence under the list ("The server keeps your newest 200 clips; older ones are deleted automatically."). `submitLabel`, `failureTitle` and `doneAnnouncement` may be functions of the job (null before there is one), `deleteTitle` of the output: Image words an edit's job and an edited image apart |
| Optional: `phaseRules` (an array, or a function of the job), `progressText(job)`, `stoppingText`, `renderProgress(job)` | Screen phase rules; the step wording ("Speaking part 2 of 3"); the text after Stop ("Stopping…"); a replacement for the whole progress rendering |
| Optional: `settingsFromOutput(output)` | What Reuse settings writes into the form, from the whole output (Image: settings plus checkpoint and the resolved seed); default `output.settings` |
| Optional: `reuseFocus()` | The element Reuse settings focuses (Synth Sound: the sound picker); default the form's first field |
| Optional: `resultActionIds: {reuse, remove}` | Buttons of the result panel that act on the output shown there (Image: `image-reuse-settings`, `image-delete`; Speak and Music: `speak-delete`, `music-delete`); `#<screen>-download` (the Save link) is set for every shown output |
| Optional: `onStarted(body)`, `onRefused(body, error)` | Called with the body the server accepted, once the job started (the video modes mark their upload as taken), or with the body and the `webui.ApiError` of a start that failed (they delete an upload sent again for it) |
| Optional: `onDelete(output)`, `doneAnnouncement`, `deletedAnnouncement`, `deleteFailureTitle`, `resultBodyId`, `recentId`, `recentListId`, `focusAfterDoneId` | Called after each delete (Speak empties the player when it holds that clip); announcements; ids that differ from the clip layout (Image: `image-result-figure`, `image-recent`, `image-gallery`, `image-result-image`) |

`createTaskScreen` returns `{validate, rememberForm, wasFormRestored() (saved values were found), showError(title, text),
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
Delete asks through `webui.confirm`. Reuse settings moves the focus to the
form's first field (a file input or a `hidden` input does not count).
`webui.taskScreen.audioClipRow(output, {excerpt, detail, duration})`,
`.clipDuration(seconds)` ("0:06", at least 0:01), `.excerpt(text, maxChars)`
(one line, at most 80 characters with "…") and `.playQuietly(player)` (a
refused autoplay is ignored) serve the two audio screens.
`.outputSource(output)` (`settings.source`, `{}` without one),
`.baseName(fileName)` ("photo.jpg" → "photo") and `.jobDetailText(job)` (the
job's `detail` while it runs, the `progressText` of Music, Image Enlarge and
Transcribe) serve the screens that name files or word steps alike.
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
  keptText: function (maxKept) { return 'The server keeps your newest ' + maxKept + ' music clips; older ones are deleted automatically.'; },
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

## Speak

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

## Image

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
the server; the other settings were left as they are."). A gallery card's image button
(click, Enter or Space) shows that image in the figure and scrolls it into
view. The saved file's name is `image-<id>.png`.

**High res fix**: for a model whose `limits.highres_fix` is there (Stable
Diffusion), `#image-highres` shows below the sizes (hidden while editing):
the switch `#image-highres-switch` "High res fix", its hint, and while it is
on `#image-highres-size` (`aria-live="polite"`): "Enlarges 1.5× to 768 × 768
pixels", the enlarged size of the chosen preset in the server's rule (each
side times the scale over `size_multiple`, Python's round half to even,
times `size_multiple`). With one scale in `limits.highres_fix.scales` there
is no scale control; with several (now: 1.5 and 2), `#image-highres-scales`
shows "Enlarge by" with one radio each (`defaults.highres_scale` checked until
the user chooses another). The page checks only `side_max` for the enlarged
size; whether the machine can hold it is found when the job runs. A scale
whose enlarged side passes `side_max` has its radio disabled and is not run;
when the chosen one is, the largest smaller one that fits runs, and
`#image-highres-reason` (tied to the switch) names the first such scale, its
enlarged size and `side_max`; when none fits the switch is disabled and the
sentence names the first offered scale and ends "Choose a smaller size to use
it.", e.g. for Landscape "At 768 × 512 the high res fix at 1.5× would make
1152 × 768 pixels; a side may be at most 1024 pixels. Choose a smaller size
to use it.", and the image is made without it. The body adds `"highres_fix": {"scale"}` only while the
switch is on and enabled; the strength stays the model's default (no
control), and a refused "too few steps" comes as the server's sentence (no
page check). The form remembers `highRes` and `highResScale` (null = the
default). The progress text is the server's ("Pass 1 of 2 · step 12 of 37",
"Pass 2 of 2: enlarging to 768 × 768", "Pass 2 of 2: preparing for 768 ×
768", "Pass 2 of 2: refining at 768 × 768 · step 26 of 37", "Finishing the
image"). The caption puts the first size after the final one: "768 × 768
(high res fix from 512 × 512) · 25 steps · …". Reuse settings writes the size
from `settings.width` / `settings.height` (the size asked, not the enlarged
`info` size) and the switch and scale from `settings.highres_fix` (off for a
record without it); a recorded scale not offered (3, sent by an API client)
leaves the switch on with the scale that runs for that size and says so in
`#image-reuse-note`: "This image was made with "High res fix" at 3×, which is
not offered; it was set to 1.5×." (without "; it was set to …" when no
offered scale fits; the disabled switch's reason then says why). After a failed graphics card call the server unloads the model
(`webui/docs/API.md`), so the next Generate shows the model loading again.

**Editing** ([`DESIGN.md`](../DESIGN.md) "Image edit"): while
`webui.checkpoints.selected('image')` has `can_edit`, `#image-picture` shows a
picture choice (`webui.createImageChoice`, prefix `image`, below) whose limits
are `limits.edit` (`input_side_max`, `input_pixels_max`, `upload_bytes_max`,
the model's name in the sentences), whose result size is the server's rule
(`sqrt(area_pixels · r)` over `size_multiple`, Python's round half to even,
at least one multiple; `r` = width / height) and whose shape check refuses an
edited side above `limits.edit.side_max` with the server's
`image_shape_not_supported` sentence. With an image chosen `#image-form` gets
`data-mode="edit"` (else `draw`); the Steps placeholder becomes
`defaults.edit_steps`, the body is the choice's source (`upload` and `name`
after `POST /api/uploads`, or `output`) with `prompt`, `negative_prompt` and
the typed Advanced values, without size and sampler, sent to
`POST /api/image-edit`. A job titled "Edit · …" gets the edit words. While the
detail is "Preparing the model for this request", the progress text of an
edit adds the part of the last part line: "(part 2 of 5)"; `phaseRules(job)`
words the same lines "Reading the model (part 2 of 5)" (three parts for a new
image), so both count alike. The result goes through
`webui.createCompareView('image', 'edited')`; `settings.source` makes the
caption start with "Edited from photo.jpg" and the card text with "Edited: ".
`webui.imageEdit.editOutput(kind, output, name)` (the Edit buttons of Image,
Image Enlarge and Cut Out) chooses a model that edits when the selected one does not, puts the
output in the choice (`chooseOutput`, no upload), switches to `#image` and
focuses the description; `webui.imageEdit.showEditBlock(button, isCard)`
hides a card's Edit, or disables a large view's Edit with "Editing needs
Qwen-Image 2.1, which is not on the server. Download it on the Models
screen first." while no model on disk edits, or with the pixel or shape
sentence for an output above the edit's limits (the editing model's details
are asked for when missing); `image.js` keeps each button's output and
refreshes every Edit button of the three screens on each store change. Reuse settings of an edited
image reserves the picture, then chooses its source output
(`GET /api/outputs/<kind>/<id>`), else the kept copy `input_url` fetched as a
file (no `name` when the source had none), else fails with "The original
image of this edit could not be loaded; choose it again."; of a new image it
removes a chosen image. `#image-submit` carries `data-label="Edit"` only while
editing.

## Music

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

## Synth Music

Synth Music: the screen `#synth-music`, with no model, holds only the
studio (`#synth-music-studio`, below), in a screen wider than the others
(`#screen-synth-music .screen-wide` has no width limit). Its renders are
outputs of kind `synth_render`.

## Synth Sound

Synth Sound (`client/js/synth-sound.js`, a plain script): the screen
`#synth-sound`, a task screen with no model (prefix `synth-sound`,
`config.task` null, kind `synth_sound`, `POST /api/synth` with a sound).
`GET /api/synth/catalogue` fills the sound picker `#synth-sound-select`;
the screen shows the sound's description and use, and three sliders whose
ranges and defaults are the sound's `settings` (choosing another sound
resets them). Advanced holds Seed (empty: the sound's default). Render is
disabled with its reason while the sound list is loading or the seed is not
a whole number in range. The result shows the sound's name, the pitch, the
length and the seed, Save, Save as MP3, "Use these settings" and Delete. A
row shows the sound's name, the pitch and the length; the saved file is
`sound-<id>.wav`. Scores rendered through `POST /api/synth` (kind
`synth`) are not shown on any screen.

### Synth studio (`client/studio/`)

The studio is schu-video-generator's studio page (commit d809763,
`src/vidgen/studio_app/static/`) copied whole into `client/studio/` with the
original file names, then adapted. Its scripts are **ES modules**, the only
modules of the client (no build step): `index.html` loads
`<script type="module" src="studio/app.js">` after the plain scripts (a
module runs deferred, so `window.webui` is there) and
`<link rel="stylesheet" href="studio/studio.css">`. They load under the
same CSP (`script-src 'self'`; no inline script, no `blob:`, no `eval`)
from the server's static file handler, which serves `.js` as
`text/javascript` in subfolders; the server needed no change for them. The
original `index.html` is not a file here: its body, adapted, is the section
`#synth-music-studio` of `client/index.html` (the original ids kept; none collides).

| File | Copy? | What changed |
| --- | --- | --- |
| `app.js` | copy, adapted | Wires once and starts the first time the studio is on screen (a MutationObserver on `#screen-synth-music`); the keys act only while it is shown (`ctx.isShown`); render progress beside "rendering…" from the task (`webui.jobProgressText`); Save in place of the export; variations.js loaded, its V key (S17); notes.js loaded, its N key in `letterKey` and the `?` list (S15); no theme switch (the web UI's), the connection from `webui.connection`; storage keys `webui.synth.studio.*`; preset list built with `dom.js` |
| `api.js` | rewritten | `window.webui.api` on `/api/synth/studio/` with the `{now_ms, result}` envelope; `session` on every call, remembered in `localStorage` (a reload reopens it; an unknown one falls back to the newest, then to the empty state); a render is a task followed with `webui.watchJob`, then asked again for the cached answer (a task cancelled with `superseded` means "ask again"; one stopped in Activity is an error); `mute`, `narration`, `variation` and `section` are sent only when set; problems `{place, sentence}` become `{where, message, line}` here, the one place they are received, the line computed from the place over the JSON text (`json_view.lineOf`); `check(version)` asks `POST check` and follows its task the same way (no `/api/check` polling); `applyCheck`, `spectrogram`; `exportFile` (`POST export` without the 10 s time limit of other calls); `disk`, `cleanUpList` (the dry run), `cleanUp(plan)` |
| `check.js` | copy, adapted | Asks the check of a version 500 ms after its render plays (the original's `CHECK_DELAY_MS`); "checking vN…" and the last check dimmed meanwhile; verdict, the headline numbers ported from the original's `checks.headline` (voice, bass, highs, lift / build, loudness from `facts` and `sections`), the findings, advice with Apply (disabled with its reason on another version or a draft), the full report; the energy curve from the check's `facts.bar_lufs`. The spectrogram is drawn on a `<canvas>` from `GET spectrogram`'s levels (the original serves a PNG) in colours read from the theme's variables (`--surface` through `--text`, never black), drawn again when the theme changes; the voice band's edges, seconds, section marks and the voice lane against the limit as the original's picture; the playhead and click-to-play as the original |
| `dom.js` | ours | `` html`…` ``: the page's own markup parsed once through a `<template>`; every value goes in as a text node or by `setAttribute`, never as markup. Every copied file that built HTML from strings uses it |
| `inspector.js` | copy, adapted | Markup through `dom.js`; reasons on disabled buttons; the per-section wording in JSON (`"sections"`, `"only"`, `"rest"`) |
| `json_edit.js` | from `yaml_edit.js` | A JSON editor: highlighting, line numbers, problems marked by line, validate as you type with the original's debounce; the last good version keeps playing, the draft is kept; markup through `dom.js` |
| `json_view.js` | from `yaml_view.js` | JSON highlighting by line (DOM spans), the changed lines, and `lineOf(text, place)`: the line of `line N, column M`, or of a path (`tracks.kick.steps`, `sections[1].bars`), its nearest written parent when the path is not written |
| `player.js` | copy, unchanged | |
| `save.js` | ours, with `exports.js`'s choices | Length (once, N loops, N seconds faded out) and level (video -28 LUFS, listening -16 LUFS) as the original's export popover, beside Save (WAV), Save as MP3 and Save score (JSON), all through `POST export` (`api.exportFile`, no time limit) and saved under the original's file name (`webui.taskScreen.saveUrl`); "N loops" of a one-pass piece is shown disabled with "(this piece plays once)"; each button disabled with its reason (no score, A/B on A, a render running, no render yet, a count outside 1 to 64 loops or 1 to 600 s or over 600 s in all, MP3 without ffmpeg); the result or the refusal in `#save-note` as text |
| `stepgrid.js`, `strip.js`, `timeline.js`, `tracks.js`, `versions.js` | copy, adapted | Markup through `dom.js`; reasons on disabled buttons. `tracks.js`: each row has the original's meter (the render's `meters`) and M / S buttons (mute / solo: the page sends `mute`, the tracks not heard; the score keeps them), as `app.js`'s M / S keys (S12). `versions.js`: the session list stays; the session's batches (up to 6, S17) open their cards; the original's disk row last (S18): renders here and in all sessions, saved files, and a line by kind (`GET disk`, read when the menu opens), and "Clean up…" (disabled with its reason while one runs): `POST cleanup` with `dry_run` first, its list by kind and the first 12 names in `webui.confirm` (Remove / Keep, the web UI's way to ask before deleting; the original removes at once), then the plan sent back; the status line says what went |
| `studio.css` | copy, adapted | Every rule scoped to `.studio`; the colours are Bootstrap variables (theme switch, no true black), the fonts the web UI's, `.btn.icon` renamed `.icon-only` and `.placeholder` `.empty-text` (Bootstrap has both), a disabled `.btn` keeps its title; the window-width rules became container queries on `#screen-synth-music` (`container: studio`); the work band's height follows the window; rows without meter and mute / solo |
| `notes.js` | copy, adapted (S15) | The listening notes: the lane under the timeline (pins in the section's colour; a click pins a note there), "+ note" (disabled with its reason while no score reads), the N key (in `app.js`), the editor (pin, save, play from here, resolve, delete; Enter keeps, Esc closes) and the Notes tab beside the score file and as a pane tab (in the piece's order, click the time to play from 1.5 s before; the "moved" words when a version moved a note). Markup through `dom.js`; a note's words go in as text nodes and as the textarea's value, never as markup. Calls `POST notes` and `notes/update`. S16: "Ask an agent" in the Notes tab (the hand-off card: Copy prompt through `navigator.clipboard`, else the prompt shown selected in a read-only box; Paste reply; the `Synth propose` line with "waiting for a proposal…"), the proposal bar above the tracks (A/B through `versions.js` `abWith`, Keep, Discard; one with problems: Dismiss) and the poll of `GET session?since=` every 1.5 s while the studio is shown and the tab visible, for what `Synth propose` adds. Replies, prompts and lines go in as text only. No key for Ask (the original has none). Calls `POST ask`, `GET ask`, `POST proposal/paste`, `proposal/decide`; storage key `webui.synth.studio.tab` |
| `variations.js` | copy, adapted (S17) | The Variations button in the top bar (disabled with its reason: no score, a draft open, a version with problems, a batch being made, nothing to vary in that version), its V key (in `app.js`) and the panel above the tracks: the batch's chain and progress, Batches (every batch of the session), Shuffle (disabled at 999 with its reason) and four cards, each with its label, what changed, the check's brief (verdict, headline numbers, fix and note counts, the spectrogram drawn on a `<canvas>` with `check.js`'s `fetchLevels` / `levelPicture`), Play (A/B against the version shown through the studio's player: `POST render` with `variation`), Keep (the candidate becomes the current version; undo goes back) and More like this. The panel polls `GET variations` every second while a batch runs. Markup through `dom.js`, labels as text nodes. No agent row (the original's `/api/variations/agent` is not ported). Calls `POST variations`, `GET variations`, `POST variations/keep`; storage key `webui.synth.studio.variations` (the batch open per session) |
| `favicon.svg` | copy, unchanged | Not used. `exports.js` was removed in S14: its choices are in `save.js` (one mechanism for Save); its "save into the project" part is not queued |

Left out of the page (not shown disabled): the export popover
(its length and level choices are in the Save row; "save into the project" is not queued), Ask an agent, narration, mute / solo and the meters, the
spectrogram and full report, disk use and cleanup, the theme button, the
server-gone banner (the web UI's connection banner does it) and the brand.
`webui.taskScreen` gained `saveUrl(url, fileName)`, `saveMp3File(kind,
outputId, fileName)` and `mp3UnavailableText()`, taken out of
`createTaskScreen` so the studio uses the same code.

## Picture screens (`client/js/picture-screen.js`)

Loaded after `taskscreen.js` and before `image.js`. Image Enlarge and Cut Out
have one shape: one picture in, one picture out, no form values. The Classify
view of the Classifiers screen is one more configuration: one picture in, a
list of classes out (the optional keys below).
`webui.createPictureScreen(config)` builds such a screen from the shared
picture choice (below), the task screen (above) and the compare view, with
the ids of [`DESIGN.md`](../DESIGN.md) "Image Enlarge" under the screen's
prefix; `enlarge.js` and `cutout.js` only configure it:

| `config` key | Holds |
| --- | --- |
| `prefix`, `task`, `kind`, `endpoint` | `enlarge`, `upscale`, `upscale`, `/api/upscale`; `cutout`, `cutout`, `cutout`, `/api/cutout` |
| Optional: `resultSize(width, height, limits)` | The result's size from the model's `limits` (Image Enlarge: times `limits.scale`, 2 by default); without it the size line is the picture's size alone |
| `isCardShowingInput`, `hasAgainAction` | Whether a card shows the input (Image Enlarge: a quarter of the pixels) or the result (Cut Out); whether a result of the screen can be sent to it again (Image Enlarge's "Enlarge again"; Cut Out has none) |
| Optional, for a result that is not a picture of the screen's own (Classify) | `sendSideMax` (the picture is shrunk in the page to fit in that side, `webui.imageChoice.shrunkPng`, and no pixel limits are read from the model), `renderAnswer(output)` (fills the screen's own part of the result after the picture is shown), `cardText(output)` (a card's line in place of its size), `progressText(job)` (in place of the job's `detail`), `focusAfterDoneId` (the button that takes the focus after a result, else `#<prefix>-download`), `words.openLabel` (the card's open button), `words.deleteLabel` (the card's Delete), `words.deleteFailureTitle`, `words.deletedFilesText`, `words.chooseFirst` (the submit's reason with no picture), `isAccepting()` (drop and paste only while it says yes; passed to the file choice), `isOwnJob(job)` (passed to the task screen: only such a running job is followed; `taskScreen.followOwnJob()` applies a changed answer, giving a followed job that no longer fits back to Activity). Without `#<prefix>-compare` the result picture is shown alone, without `#<prefix>-edit` there is no Edit; such a screen offers no action of its own to other screens' results (`pictureScreens` does not list it) and its cards keep only Open and Delete. Returns `{choice, taskScreen}` |
| `words` | `taker` (the name in the limit sentences, "Image Enlarge", "Cut Out"), `resultSizeWords` (optional, the announcement's "enlarged to"), `compare` (the compare view's word, "enlarged", "cut out"), `file` (the saved file's word, "photo-enlarged.png", "cutout-<id>.png"), `submitLabel`, `failureTitle`, `doneAnnouncement`, `deleteTitle`, `resultNoun` ("The cut-out" of the delete sentence), `deletedAnnouncement`, `keptNoun` ("cut-outs"), `alt` ("Cut out", before ": <name>"), `again` and `againLabel` (with `hasAgainAction`: the caption of a result made from this screen's own result, the card's text button), `outputName` (the name of a result in another screen's drop area) |

The screen takes its `limits` from the `webui:checkpoint` event, checks the
chosen picture against them, uploads it and posts `{upload, name}`; the
progress text is the job's `detail` (a job without a fraction shows the busy
bar of the task screen). The result shows in the compare view with its
caption ("640 × 480 → 1280 × 960 · took 2 s" with `info.input_width`, else
"640 × 480 · took 2 s"); the cards are `tpl-picture-card`, whose icon button
of the screen's own action is removed and whose text button `again` reads
`againLabel` (removed too without `hasAgainAction`). "Edit" calls `webui.imageEdit.editOutput(kind, ...)`.

Actions on results: `webui.pictureScreens.wireResultActions(prefix,
sourceKind, outputOf, nameOf)` wires the large view's `#<prefix>-enlarge` and
`#<prefix>-cutout` (`#<prefix>-again` for the screen's own kind), and
`.wireCardActions(card, sourceKind, output, name)` a card's
`data-action="enlarge"`, `"cutout"` and `"again"`, each when present; Image,
Image Enlarge and Cut Out use both. A press calls the target screen's
`takeOutput(sourceKind, output, name)`. While the target sends a picture
(`isSending`, `isUploading`) it only announces "Wait until the image has been
sent."; otherwise it switches to the screen. Before the list of models has
been read it keeps the result and decides at the next store change. While the
target's model is on disk it sends `{"output": {kind, id}}` with `sendBody` (a
result above the limits shows the pixel sentence in the error area, or is
announced while a job runs); otherwise it puts the result in the drop area
(`chooseOutput`) and announces that the model must be downloaded first.
Each wired button carries `data-picture-target`; `.refreshActions()` (on
every store change, on new limits and on each result shown) disables a large
view's button with the target's `unusable` sentence or pixel sentence
(`setDisabledReason` key `picture-action`) and hides a card's, through
`.showResultActionBlock(button, isCard, key, text)`, which Image's Edit
buttons use too (key `edit-model`; `image.js` marks them `data-edit-button`).
`.outputName(kind)` is a picture screen's `words.outputName` ("Enlarged
image"), `''` for another kind; Reuse settings of an edit uses it.

## Image Enlarge

Image Enlarge (`client/js/enlarge.js`, [`DESIGN.md`](../DESIGN.md) "Image
Enlarge"): a tile "Enlarge" on Home and the screen `#enlarge`, a picture
screen (above). The user chooses one image (button, drop or paste); PNG and
JPEG files go to `POST /api/uploads` as they are, any other image the browser
can open is drawn into a canvas and sent as PNG, then `POST /api/upscale`
gets the `upload` id and the file `name`. The page refuses an image above
`limits.pixels_max` or `side_max`, or a file above `upload_bytes_max`, before
any upload, with a sentence in pixels (and MB of file), never memory.
"Enlarge" on a result of Image or Cut Out and "Enlarge again" on its own
result post `{"output": {"kind": "image" | "cutout" | "upscale", "id"}}`. The
input from `input_url` lies over the result with a slider that wipes between
them (`--compare-wipe` cuts the input with `clip-path`), and the sizes come
from `info`. A saved file is named after the chosen file ("photo-enlarged.png").
On the Models screen an entry with `bundled: true` shows "Part of the program"
and no Download or Delete; `disk_state` `unusable` shows the entry's
`unusable_message`.

**Video mode** (`client/js/video-mode.js`, `webui.createVideoMode(config)`,
called by `enlarge.js` and by `cutout.js` for Cut Out's Video mode, below;
`config`: `screenName`, `prefix`, `task`, `kind`, `endpoint`,
`resultSize(upload, limits)` (the "becomes" size, or null), `hasBackgrounds`,
`panelId` and `words`). The screen section is
`#enlarge-screen` (`data-screen="enlarge"`, no state of its own) with the h1,
a two-link switch "Picture" (`#enlarge`) / "Video" (`#enlarge/video`;
`aria-current="page"` on the shown one) and two parts, each with its own
`data-screen-state`: `#screen-enlarge` (the picture screen above, unchanged)
and `#screen-enlarge-video`. The script shows the part of the route on
`webui:route` and hides both when another screen shows (the file choice takes
drops and pastes only while its part is not hidden). The video part is a
task screen (`createTaskScreen`, prefix `enlarge-video`, task `upscale`, kind
`video_upscale`, `POST /api/upscale/video`) with a file choice
(`createFileChoice`) whose `read` sends the file at once to
`POST /api/uploads/video` (no local preview: no `blob:` URL) and keeps the
server's facts, or its refusal sentence as the file's problem; a file above
`limits.video.upload_bytes_max` is refused before sending. A new choice
aborts the video still being sent (and sends again, up to 5 times a second
apart, while the server's one video slot answers 429); "Cancel sending"
(`#enlarge-video-cancel-send`, shown while sending) aborts it and clears the
choice. An upload that is replaced, cleared, arrives after another choice,
or is left behind (another screen or mode, the page closed: `keepalive`
fetch) is deleted with `DELETE /api/uploads/<id>`, unless a started job took
it; the upload counts as taken only when the server accepted the start (the
task screen's new optional `onStarted(body)`), so a refused start sends the
same upload id again. When a job took that upload, the next Start sends the
file again (`sourceBody`); the file choice's `onUploaded(item, upload)` makes
that upload the choice's, deleted as above and also when its start is
refused (`onRefused`), so no upload is left behind. The progress text is not a live region here: the page
announces "Enlarging the video: Frame 1 of 72." at the first frame, then the
frame text at most once a minute, and the end as the other screens. The choice shows
"256 × 144 · 0:01 · 24 frames at 24 frames a second · with sound · becomes
512 × 288" and, before Start, the note "A video takes long: each of its 24
frames is enlarged as one picture of 256 × 144, so it takes about 24 times as
long as Image Enlarge takes for one such picture." The new file-choice hook
`takeUpload(item)` gives that upload's id to the first Start; a later Start
sends the file again. Progress is the job's `detail` ("Frame 12 of 72") and
its ETA; under Stop: "Stop ends the enlarging; nothing of this video is
kept." The result is a `<video controls>` (`src` the output's `/files/` URL,
`poster` its `poster_url`; CSP `media-src 'self'` covers the video and
`img-src 'self'` the poster) with "Save video" ("clip-enlarged.mp4") and
Delete (a result above 2 GB hides Save and names its file in the data
folder, since `/files/` sends such a file only by ranges); the recent list uses
`tpl-video-card` (poster, name, size and length). The model's state comes from
the `webui:checkpoint` event of `#screen-enlarge` (unusable: "Video Enlarge
cannot run." and the model's sentence); `ffmpeg.video_unavailable_text`
(`webui.onSystem`) disables "Choose a video" and drops with its sentence in
`#enlarge-video-choose-reason`. `video_upscale` jobs link to `#enlarge/video`
in the Activity panel. The page's other words of a mode come from `words`
("Enlarge video", "enlarged", "Recent ..." stays in the page).

## Cut Out

Cut Out (`client/js/cutout.js`, [`DESIGN.md`](../DESIGN.md) "Cut Out"): a tile
"Cut Out" on Home, the navigation link "Cut" and the screen `#cutout`, a
picture screen (above) for `task` and output `kind` `cutout` and
`POST /api/cutout`. Unlike Image Enlarge its model is a download: the
checkpoint panel `#cutout-checkpoint-panel` offers it while none is on disk
(`checkpoints.js` has `cutout` in `TASKS`, `SCREEN_OF_TASK` and `SUBMIT`, not
in `CHOICE_TASKS`: no model choice and no swap note). The result is an RGBA
PNG of the input's size. Every compare view (`.compare`), card picture
(`.image-card-open`) and chosen-picture preview (`.image-choice-figure img`)
lies on a CSS checkerboard (a `conic-gradient` of `--bs-secondary-bg` over
`--bs-body-bg`, 0.5rem squares), which an opaque picture covers. The cards
show the cut-out itself and have no "Cut out" action (`hasAgainAction`
false). A refusal of the request
(`image_shape_not_supported` included) shows the server's sentence in the
error area. A saved file is named "photo-cutout.png".

**Video mode.** As Image Enlarge: `#cutout-screen` (`data-screen="cutout"`)
holds the h1, the switch "Picture" (`#cutout`) / "Video" (`#cutout/video`)
and the parts `#screen-cutout` (the picture screen, which `checkpoints.js`
keeps driving) and `#screen-cutout-video`, made by `webui.createVideoMode`
(prefix `cutout-video`, task `cutout`, kind `video_cutout`,
`POST /api/cutout/video`; no "becomes" size). No navigation entry or Home
tile is added; the tile says "Remove the background of an image or a video."
While the Video mode shows, the checkpoint panel `#cutout-checkpoint-panel`
is moved into `#cutout-video-checkpoint-place` (and back for the Picture
mode), so the download is offered in both with the same words; the video
part mirrors the model's state from the `webui:checkpoint` event of
`#screen-cutout` (missing, downloading, ready, unusable; a job's own states
stay), and Start's reason is "Download the model first." or "Cut out video
turns on when the download finishes.". The colour is a radio group
(`#cutout-video-backgrounds`, one radio per `limits.backgrounds` entry: its
swatch's colour set through `style.backgroundColor`, its name capitalised by
`textContent`), the first chosen; it is saved as the screen's form and sent
as `background`. An odd side shows as "becomes 320 × 134" (the server drops
the last column or row). The result plays the MP4 in every browser: no
browser interface says whether VP9's alpha is shown, and Safari does not show
it (from documentation, not tested). "Save video" saves the MP4
("clip-cutout.mp4") and "Save see-through video" the WebM
("clip-cutout.webm"), shown only when the result has one and it is at most
2 GB (`info.transparent_bytes`; a larger file is named in the data folder
as for the MP4), with a note on what each is for; without a WebM, the note
gives `ffmpeg.transparent_video_unavailable_text`. `video_cutout` jobs link
to `#cutout/video`. When the checkpoint panel moves between the modes, a
control in it that had the focus gets it back.

## Transcribe

Transcribe (`client/js/transcribe.js`, [`DESIGN.md`](../DESIGN.md)
"Transcribe"): a tile "Transcribe" on Home, the navigation link "Text" and
the screen `#transcribe`, on the shared task screen (`task` `transcribe`,
output `kind` `transcript`, `POST /api/transcribe`). The sound is a file
choice (below, prefix `transcribe`, `uploadPath` `/api/uploads/audio`, no
paste). A file above 1 GB is refused before it is read. Choosing reads the
file with `decodeAudioData` of an `OfflineAudioContext` at 16,000 Hz, which
resamples while it decodes, so the length (`AudioBuffer.duration`) is known
at once and checked against the model's `limits.seconds_max` before any
upload (and against a tenth of a second); a file the browser cannot decode
gets "This sound file cannot be read by this browser. Choose another file.".
The choice then keeps only one `Float32Array`, per sample the average of all
channels (only the length for a sound over the limit); the decoding, mixing,
WAV writing and length text are the shared `webui.soundFile` (below). Pressing Transcribe
("Preparing the sound…") clamps the floats to -1..1, multiplies by 32767 and
writes a 16-bit PCM WAV with the 44-byte header; then "Sending the sound…" and `POST
/api/uploads/audio`, then `POST /api/transcribe` with `upload`, `name`,
`language` (only when one is chosen) and `model`. The language select is
"Detect" (value `''`) and the model's `limits.languages` sorted by `name`; the
form remembers `language` (a remembered or reused code waits until the
languages are here). The progress text is the job's `detail`. The result
shows the file's name, the whole text (read from the output's `url`; a reply
for an output no longer shown is dropped), the language with ", detected",
the length, the model and the time taken, and "Part of the speech may be
missing from this text." when `info.cut_part_count` is above 0; "Copy text"
uses `webui.copyText`. The focus goes to the text after the job. Reuse
settings writes the language and selects the model when it is on disk;
`#transcribe-reuse-note` says that the sound is not kept. A row
(`tpl-transcript-row`) shows the name, `info.preview` and the length.

## Datasets

`#datasets` loads `client/js/datasets.js` with the shared WebUI scripts.
The screen combines the [catalogue](API.md#dataset-catalogue),
`GET /api/datasets` and `GET /api/dataset-imports`. Search checks the name and Hugging Face repository.
The counts and stored bytes describe the filtered list. The image suggestions
stay available because each import may save a different subset.

Add a dataset opens a dialog for a server path, a client folder or a
public Hugging Face repository. Server folders stay in place. The client
uploads Text and Chat files in chunks. Hub lookup suggests a type per
configuration and the user can change it. Image imports from a client
folder or Hugging Face continue to the image controls inside the dialog.
Download… opens a separate dialog and looks up the selected repository.
Both stay on Datasets. Each dialog has its own copy of the image import
controls, form state and download watcher. Only the Classifiers screen
keeps its form in browser storage and uses classifier routes for progress.
Train with it opens
`#classifiers/network/<dataset id>` for a ready image dataset.
Activity sends a `dataset_download` with `result.source` to Classifiers and
other dataset downloads to Datasets. The page reads progress from
`webui.jobs` and refreshes the list on job state changes.

## Classifiers

`client/js/classifiers.js` ([`DESIGN.md`](../DESIGN.md) "Classifiers") runs
`#classifiers` (the lists) and `#classifiers/new` (step 1 "Pictures"), and
picks the view on `webui:route`; `client/js/classifiers-network.js` runs step 2
"Network" (`#classifiers/network/<dataset id>`, `webui.classifierNetwork.open(datasetId)`
/ `.close()`); `client/js/classifiers-train.js` (loaded
last) runs step 3 "Train" (`#classifiers/train/<dataset id>[/<job id>]`) and
the Trainings list. `classifiers.js` gives it `webui.classifiers` (`count`,
`quoted`, `failureText`, `datasetPath`, `trainHash`, `networkHash`, `refreshList`,
`isListsShown`) and calls `webui.classifierTraining.open(datasetId, jobId)` /
`.close()` (also when another screen shows). Neither is a task screen
(`taskscreen.js` needs a model to load and an output to show; a training has
neither): step 3 uses `webui.watchJob` directly.

| Part | Does |
| --- | --- |
| Datasets list | `GET /api/datasets` when the screen or a view shows, after a save, a Delete or a cut send, and after `webui:server-restart` while the screen shows; each call queues one more request after the one on its way, so a list asked for after a change never comes from a request sent before it (no polling; a failure before the first answer is asked again every 5 s while the screen shows). Rows `tpl-dataset-row`; Delete asks through `webui.confirm`, then `DELETE /api/datasets/<id>`; `in_use` disables it through `webui.setDisabledReason` (key `in-use`, the row's own reason element). The reply's `limits` serve step 1 |
| Reading a folder | `<input webkitdirectory>`: each file's `webkitRelativePath` ("folder/class/file") gives its place. A drop: `DataTransferItem.webkitGetAsEntry()` during the drop event (the one dropped item must be a directory), then `createReader().readEntries` until an empty batch, through every level; a file entry's `File` is read only when it is sent. `getAsFileSystemHandle` (Chromium only) is not used: `webkitGetAsEntry` reads the same folder in Chromium, Firefox and Safari. `sortFolder` sorts the files into classes (subfolders, by name in code-unit order), pictures directly in the folder, deeper pictures and files that are not pictures (by name ending) |
| The plan | `planFolder(folder, limits)`: the classes to send, the left-out sentences and the refusal of the whole folder from the server's `limits` (with `limits` null, before the first answer, only the page's own rules; Save then waits with its reason); the class and dataset name rule is the server's (`webui.fileChoice.displayName` for the forbidden characters, characters counted as code points) |
| Sending | `POST /api/datasets` (name, class names in table order; never aborted, so a Stop meanwhile deletes the dataset once its id arrives), then one picture at a time `POST /api/datasets/pictures/<id>/<class pos>?max_side=64` with `webui.api.postFile` (the server has one picture slot; a 429 is tried again 3 times, 1 s apart). Each picture: `webui.imageChoice.readPicture(file, false)` (upright bitmap, without the read of the first bytes) and `webui.imageChoice.shrunkPng(bitmap, 64)` (a PNG at most 64 on its long side, never enlarged); the next picture is shrunk while one is on its way. A picture the browser cannot open, or a 400 refusal of the upload kind (`not_an_image`, ...), is counted and named; `dataset_full` ends the sending and finishes with the pictures sent; any other failure ends it. The stop flag is checked before each picture request, after the picture is shrunk and after a 429 wait. Then `POST /api/datasets/<id>/finish` (no time limit, not abortable: Stop is disabled meanwhile) and the result from its reply. Stop and failures abort the picture request on its way (`AbortController`) and `DELETE` the unfinished dataset, asked again on 409 `dataset_busy` up to 6 times, 0.5 s apart |
| Step 3 form | `GET /api/classifier-training` once (again after `webui:server-restart`) and `GET /api/datasets/<id>`. Boxes as the Advanced boxes of the task screens: `data-min` / `data-max` from `limits.<key>_min` / `_max`, the default as placeholder (`webui.formatSettingValue`, which writes a non-zero value below 0.001 in plain decimals to about 3 significant digits, "0.00001", "0.00000015", never "0"), `webui.readNumberBox` and `webui.numberBoxReason` for the reason; the learning rate's placeholder is the chosen optimizer's `learning_rate`; momentum is disabled unless `uses_momentum`. The name rule is `webui.checkpointParts.addedNameProblem` (the server's `CheckAddedModelName`), the name sent through `trimAddedName`. The form's values belong to one dataset (`formDatasetId`): another dataset starts from the defaults and its name. Start keeps the form's texts by job id (`sentForms`, this page only); "Train again" writes them back, or after a reload derives them from the job's `result.settings` and `result.name` (a value equal to its default stays empty; momentum 0 stays 0). A refused box (`refused`) gets `is-invalid` again after each `validate()` until it is edited |
| Step 3 job | Start posts, keeps the answer's job and, while the form still shows, `location.replace`s the address with the job id, so the route shows the job at once and a reload re-attaches. `attach(datasetId, jobId, ...)`: `webui.watchJob`; the first answer must be `kind` `training` with `result.dataset.id` equal to the route's, else the watch stops and the view shows the `unusable` sentence; only then `webui.jobs.follow`. The progress from `job.detail`, `step`, `step_count`, `fraction` and `webui.jobElapsedText` / `jobEtaText`; the epochs from `result.epochs`; Stop through `webui.jobs.cancel`, then `pollNow` (`tracked.isStopping` keeps Stop disabled until the job ends; `tracked.stopError` keeps a failure's sentence). A 404 (pruned or restarted) shows the `unusable` sentence. Leaving the view keeps the watch (as `taskscreen.js` does), so the end is announced on any screen; opening another address calls `release()`: the watch stops and `webui.jobs.unfollow(id)` (new) gives the job back to Activity. The end is announced only when the page saw the job waiting or running |
| Chart | `renderChart`: an `svg` of `document.createElementNS` elements (no library, nothing inline that the CSP refuses: colours are CSS classes and `data-series`), as wide as its box. `renderEpochs` keeps `drawn` {job, rows, best epoch, width}: a poll appends the new rows (`webui.classifiers.appendTableRow`, shared with the dataset tables' `fillRows`), all rows again when the best mark changes; the chart is drawn again only when the epoch count or the width changed (`resize`) |
| Trainings list | `webui.jobs.subscribe`: rows by job id of kind `training` (store order for waiting and running, then ended by `finished_ms`), updated in place and placed with `webui.placeRows` (moved from `checkpoints-screen.js` to `webui.js` and shared), so a focused button keeps the focus. A change of a training's state reads the Datasets list again while it shows. Stop / Remove from the queue: `webui.jobs.cancel`; a failure goes to `#classifiers-trainings-error` |
| Sources | `#classifiers-source-folder` / `-hub` (radio buttons as cards): `chooseSource(name)` checks the radio, keeps the name in `localStorage` (`webui.classifiers.source`, read at start) and sets the state `empty` / `chosen` (folder) or `hub`, except while reading, sending, downloading or saved. `clearFolder` goes back to the source's own idle state (`IDLE_STATES`). A folder drop is taken in `hub` too and switches to the folder card |
| A cut send | A `webui:route` away from `#classifiers/new` during a send ends it and deletes the dataset; during the finish the send goes on and its outcome goes to `#classifiers-lists-note`. `pagehide` sends the `DELETE` with `keepalive` (not during the finish). Nothing is kept for the next load: what a reload leaves is the list's "Not finished" row, which the server removes after an hour |

`client/js/classifiers-network.js` (loaded after `classifiers-hub.js`, before
`classifiers-train.js`) runs step 2. It keeps the choice in module state
(`mode` `ready_made` / `own`, `layers` = `[{kind, values: {setting: box text}, uid,
card}]`) and gives step 3 `webui.classifierNetwork.requestLayers()` (null for
the ready-made network), `choiceWords()` and `networkWords(network)` ("the
ready-made network", "your own network of 6 layers", also for a job's
`result.network`), `takeNetwork(network)` ("Train again") and `ready()`.

| Part | Does |
| --- | --- |
| Vocabulary | `GET /api/networks` once at start (again after `webui:server-restart`, at the next open). Kinds, setting captions, ranges, defaults, choices, `limits.layers_max`, `input` and `starting_stacks` come only from it; the page holds no range. `default_rule` / `max_rule` ("size div 2", "size - 1") are read by `ruleValue` (a setting name, `-` or `div`, a whole number; any other rule gives no placeholder and the plain `max`) for the padding's grey default and tooltip. `KIND_TEXTS` (the palette's one line per kind) and `CHOICE_WORDS` are the page's words; a kind without a line shows its name alone |
| Cards | `tpl-network-layer` (also the two fixed cards, without settings and actions), `tpl-network-setting`, `tpl-network-kind`. A layer's card is made once (`layer.card`) and placed with `webui.placeRows`, so a focused box or button keeps the focus through a move; ids `classifiers-network-<uid>-<setting>`. Typing changes `layer.values` and re-renders only that card's placeholders (`renderHints`); a `<select>` is read on `change` only (it fires `input` first) |
| Check | `scheduleCheck(delayMs)`: `check.serial` grows on every change; `delayMs` 0 for an add, move, removal, starting stack, list choice or mode change (the old answer is dropped), `TYPING_DELAY_MS` 300 for a box (the old answer stays, `data-pending` on the stack dims it). `sendCheck` posts `{layers: layers.map(layerRequest), dataset}`; an answer or failure whose serial is not the latest is ignored; 429 `network_check_busy` is asked again 3 times, 1 s apart; 404 `dataset_not_found` shows the view's `unusable` state. `layerRequest` leaves an empty box out (its default) and sends a number text as a number, any other text as text, so the server's `setting_invalid` sentence names it. `renderFigures` maps `answer.layers[].position` to the card at that place (0 the picture, n + 1 the classes), "-" where none; `error.position` marks its card (`data-error`) |
| Next | `webui.setDisabledReason(next, 'network', nextReason())`: '' for "Ready-made"; else the failure, "Checking the network…" while the latest check has not answered, the answer's `error.message` |
| Kept | `localStorage` `webui.classifiers.network` = `{mode, layers: [{kind, values}]}`, written on every change. `readKept` checks the types (mode one of the two, layers an array of objects with a string kind and string values of at most 40 characters) at start, and again with the vocabulary (each kind and setting listed by the server, a list choice one of its `choices` as text, at most `layers_max` layers) when it arrives: a value that fails is replaced by `{mode: "ready_made", layers: []}` with a console warning. The listeners are wired before the first restore |
| Starting stacks and "Train again" | `valuesOf(serverLayer)`: every listed setting as text, a whole-number value equal to its default (by the rule for the padding) as an empty box, so the padding of a kept stack still follows its filter size. `takeNetwork(result.network)` (a promise) waits for `loadVocabulary()`: `own` with layers of known kinds becomes the stack, after `webui.confirm` when the mode is "My own" and the stack is non-empty and differs (`isSameStack`: every setting written out, an absent one as its default); `ready_made` sets the mode only (the last own stack stays for the next "My own"); it rejects with a sentence when the kinds cannot be read |

Step 3 (`classifiers-train.js`) adds `layers` to its request when
`requestLayers()` gives a list, waits in `open` for `webui.classifierNetwork.ready()`
(the kept value checked against the kinds, or their read failed), then writes `choiceWords()` into
`#classifiers-train-network` and the step 2 address into "Change the network"
in `prepareForm`, names `result.network` in the settings line, and in `trainAgain`
waits for `takeNetwork(job.result.network)` before it writes the form and changes the address (a
rejection shows "The network was not changed." and its sentence). A refusal of the list at
Start (`layer_invalid`, `picture_too_small`, ...) names no box: it shows as
"The training did not start." with the server's sentence.

**Continuing a trained model** (C12, `classifiers-train.js` and
`classifiers-classify.js`). The page never compares classes: it asks the
server.

| Part | Does |
| --- | --- |
| Starting point card | `#classifiers-train-start-nothing` / `-model` (radio buttons as cards) at the top of step 3's form, above the network line and the optimizer row. `refreshStartPoints()` (each `prepareForm`, and after a refusal with a `start_from_*` or `categories_differ` code) reads `GET /api/classifier-training?dataset=<id>` into `startPoints` {datasetId, points, error}; `renderStart()` fills `#classifiers-train-start-select` (text nodes: "<name> (1 epoch)"; the network line names the network), disables "From a trained model" through `webui.setDisabledReason` (key `none`) with "Reading the trained models…", the read's failure, or "No trained model has the classes of this dataset (the same names in the same order), so none can be trained more on it.", and, with a model chosen, shows the optimizer sentence (`OPTIMIZER_AFRESH_TEXT`), the network line "Network: <networkWords(point.network)>, the one \"<name>\" has." with "Change the network" hidden, "More epochs" with "<start_epoch> so far" beside it (the model's best epoch, whose network was saved), the epochs help with the numbering and "the learning rate is the one these settings give at epoch <start_epoch + 1>", and `#classifiers-train-best-note` "The saved model is the one of its best epoch, B of T; training goes on from there." when B < T. `startReason` waits while a chosen model's read is on its way; when that read failed it waits with the failure ("From nothing" clears the choice, so Start goes on), and refuses more epochs than the point's `more_epochs_max`. `chosenStart()` is the chosen point or null; `requestBody` then sends `start_from` and no `layers` |
| Step 2 in the step row | `markStepTwo(point)`: `data-skipped` on `#classifiers-step-network` (its number's circle dashed) and the note "(not needed: the model's own)"; cleared by `close()` and when a training's address opens |
| Other datasets | With a model chosen, `GET ?start_from=<model id>` (`startDatasets`); when it lists two or more datasets, `#classifiers-train-start-dataset` offers them (the one it was trained on named so); a choice keeps the start for that dataset and opens its step 3 |
| Kept | `localStorage` `webui.classifiers.start` = `{datasetId, modelId}` (`modelId` '' = from nothing), written on each change of the card, by "Train more" and by "Train again"; read for the view's dataset only. A kept model the server no longer offers shows "The model chosen before is no longer offered (deleted, or its classes differ), so training starts from nothing." Start waits with "Reading the trained models this dataset can continue…" while a kept model is not yet confirmed |
| Train again | `sentForms` and `snapshotOfSettings` hold `startModelId` (`result.start_from.id`); `trainAgain` keeps it as the start and does not call `takeNetwork` for a continued training (its `result.network` is the model's) |
| Result | `result.start_from` names the model in the settings line ("continued from \"X\" after its epoch 1", "1 more epoch"); `renderEpochs` marks the first new epoch "(continued here)", `#classifiers-train-continued-note` says which epochs are carried, and `renderChart` draws a dashed line `training-chart-continued` between the carried and the new epochs. The Trainings list counts more epochs only |
| Train more | `tpl-trained-row`'s `train-more` button beside Rename: `askTrainMore(id)` reads `GET ?start_from=<id>` once per model (`trainMoreAnswers`; they are marked stale and asked again, the old answer staying shown, only when a read of the Datasets list, `webui.classifiers.onList`, changes `readyDatasetsKey()`: the ready datasets' ids, class counts and finish times); the button waits with its reason while asking, and stays disabled with "No dataset has the classes of this model (the same names in the same order), so it cannot be trained more." when the list is empty. A press keeps `{datasetId: datasets[0].id, modelId}` and opens that dataset's step 3 (the server lists the dataset it was trained on first) |
| Facts | `originText(facts)`: `networkWords(facts.network)` (it takes `layer_count` as well as `layers`) and "continued from \"X\" after its epoch N", in the row's `facts` field and in the Classify view's facts line (which also gives the epoch count); absent fields give nothing |

`client/js/classifiers-hub.js` (loaded after `classifiers.js`) runs the Hugging
Face source. `classifiers.js` calls `webui.classifierHub.open(jobId)` whenever
step 1 shows (`jobId` from `#classifiers/new/download/<job id>`, else ''),
`.close()` when another view or screen shows, and `.startAgain()` for "Download
another dataset"; it shares `fillRows`, `setStep`, `step`, `limits`,
`newDatasetReason` (the store's limits and the name rule, split out of
Save's reason so both sources use it), `showSaved(dataset, leftOut, refused,
againLabel)` (the saved state, now for both sources), `chooseSource`,
`downloadHash(jobId)` and `onList(listener)` (called after every read of
`GET /api/datasets`).

| Part | Does |
| --- | --- |
| Look-up | `POST /api/hub-datasets/look-up` `{dataset, config?}` with no time limit (the server bounds it). A newer look-up drops an older answer (`lookUpSerial`). The answer is `facts`; `showFacts` writes the parts that change only with it (heading, licence, revision with the whole SHA as `title`, the config and column selects as `option` text nodes), `render` the rest on every change. A look-up of another dataset sets the boxes to `defaults` and the name to `suggested_name`; one of the same dataset (a config change) keeps them. A refusal clears `facts` and shows `error.message` |
| Plan and estimate | `chosenColumn()`: `facts.column`, else the column select. Per part the cap is a whole number from 1 to `pictures_max` or "all" (`isAllOffered`: every count known and the whole set within `pictures_max`); planned = sum over classes of min(cap, count), the cap where the count is null; seconds = planned × `seconds_per_picture` + (ceil(training / `rows_per_page`) + ceil(held-out / `rows_per_page`)) × `seconds_per_rows_page`, shown with `webui.formatDuration` as "at least" (the server's rule in API.md) |
| Download | `POST /api/hub-datasets/download` with the look-up's `dataset` (the Hub's spelling), `revision`, `column`, `config` (when not null), the caps (`held_out_per_category` only with a test part) and the trimmed name; then `webui.jobs.refresh()` and `location.replace` of the address with the job id. A 409 `dataset_changed` (or a failed task whose `result.error_code` is `dataset_changed`) sets `changedText`, which keeps Download disabled until a new look-up |
| The task | `attach(jobId)`: `webui.watchJob` as step 3 does; the first answer must have `kind` `dataset_download` and `result.source`, else the watch stops and the refusal shows; only then `webui.jobs.follow`. Progress from `job.detail` ("Saving picture N of M"), `webui.jobProgressText` while queued, `webui.jobEtaText`, `job.fraction` through `webui.setProgress`; Stop is `webui.jobs.cancel`, then `pollNow`. Done: `GET /api/datasets/<result.dataset.id>`, then `showSaved` with the `pictures_skipped` sentence; failed: back to `hub` with `job.error`; cancelled: the note; 404: the "no longer knows" sentence. `close()` stops the watch and `unfollow`s, so Activity announces an end the page does not show |
| Finding it again | The address holds the job id, so a reload attaches again (a done download shows its saved state again). `showRunningDownload` (a `webui.jobs` listener, and on `open('')`) sends step 1 in state `hub` (never with the folder card) to the newest waiting or running `dataset_download` by `location.replace`, as the Models screen shows a running download from the jobs list. The form (address, `facts`, the column, the boxes, the name, whether the dataset changed) is kept in `localStorage` `webui.classifiers.hub` and written back at start, after the listeners are wired; a kept value whose fields are not all of their type (`isFactsShape`), or whose restore throws, is dropped. `attach` leaves step 1 alone while `webui.classifiers.isFolderBusy()` (a folder read, chosen or sent): the address goes back to `#classifiers/new` and `showFolderNote` says a download runs. A config change looks up `facts.dataset` (not the box); its refusal keeps `facts` and the select's old value. "Look it up" on the name of `facts.dataset` sends `facts.config` |

Reused, not copied: `webui.watchJob`, `webui.jobs` (`refresh`, `follow`,
`unfollow`, `cancel`, the job list), `jobProgressText`, `jobEtaText`,
`setProgress`, `setDisabledReason`, `setAlertText`, `formatDuration`,
`webui.storage`, and from `classifiers.js` the table rows, the saved state
and the name rule. The Models screen's own download panel is not used: it is
built around a catalogue entry's files and bytes, which a dataset does not
have.

`webui.js` knows the kind `training`: `jobScreenHash` gives
`#classifiers/train/<result.dataset.id>/<id>` (the Activity title link) and
`jobProgressText` "Epoch 2 of 5, batch 3 of 6" (the job's `detail` and steps).
It knows the kind `classify` too: `#classifiers/classify/<result.checkpoint.id>`
(the server names the model from the submit on, so a waiting job links to it).
For `dataset_download`, Activity links to `#classifiers/new/download/<id>`
for image imports and `#datasets` for text and chat downloads.

`client/js/classifiers-classify.js` (loaded after `classifiers-train.js`) runs
the Classify view and the Trained models list; `classifiers.js` calls
`webui.classifyView.open(modelId)` / `.close(isLists)` and the end of a
training links with `.hash(modelId)`.

| Part | Does |
| --- | --- |
| Classify view | `webui.createPictureScreen` with prefix `classify`, task and kind `classify`, `/api/classify`, `sendSideMax` 64. The route names the model: `open` calls `store.pin('classify', id, chooseModel)`, so in this page `store.selected('classify')` is that model whatever another tab remembers (the task screen sends it, the panel and the choice show it; the choice calls `chooseModel`, which changes the address, in place of `select`), and `store.select` once, so the address alone goes to it next time; `close` unpins; `#classifiers/classify` alone goes on with `location.replace` to the remembered choice (`store.selected`); an unknown id or an `unusable` model shows `#classify-unavailable`. `#screen-classify` is `hidden` whenever the view is not shown, so a paste on another view is not taken. The model choice (`attachChoice`) changes the address. `renderAnswer` writes `info.categories` (highest first) as rows `tpl-classify-class` with a bar each (`webui.setProgress`), "N classes in all." the close sentence (the first leads by less than 15 points) and the model that answered (`output.checkpoint`, its present name when it is still listed). Only a job of the address's model is followed (`isOwnJob`); drop and paste only while `#classify-main` shows. The facts line comes from `GET /api/checkpoints/<id>` (`classifier`, through `store.fetchDetails`) |
| Trained models list | Catalogue entries of task `classify` with `trained_by_user`, newest first, rows `tpl-trained-row` by id with `webui.placeRows`; dataset, classes, held-out accuracy and the training time from `classifier` of the details. Classify pictures (a link), Rename (`webui.checkpointParts.wireAddedRename`, the inline name box the Models screen's pane uses too; one open at a time) and Delete (`webui.checkpointParts.confirmRemoveAdded`, then `store.removeAdded`, which unloads a loaded model first). Delete is disabled with `checkpointParts.removeBlockedReason`: while the model loads, or while a classify job with it waits or runs (`classifyJobOf`); after it the focus goes on through `webui.classifiers.focusAfterRowDelete`, shared with the Datasets list, as `showListAlert` is. A damaged model shows `store.stateText` ("Damaged: cannot be used") and only Delete. Read again on every store change and every change of a classify job |

On the Models screen a trained model has the badge "Trained by you" (not
"Added by you"), its file row reads "Trained on the server · <size>"
without Download or Delete, and the pane's button is "Delete" with the same
dialog and reasons (`confirmRemoveAdded` and `removeBlockedReason` moved from
`checkpoints-screen.js` to `webui.checkpointParts`).

Reused, not copied: `webui.imageChoice.readPicture` and `.shrunkPng`, which
shares `scaledCanvas` with the preview and the thumbnail and the PNG writing
(`canvasToPng`) with `.fileToSend`; `webui.fileChoice.isFileDrag`,
`.displayName` and `.wireFileDrop` (the drag highlight and drop, shared with the
file choice; with its refusal callback every file drag on the shown screen is
kept from the browser); the file choice's CSS classes for the drop area; `webui.confirm`,
`setDisabledReason`, `setProgress`, `formatEta`, `estimateSecondsLeft`,
`tooLongReason`, `announce`, `setAlertText`.

## File choice (`client/js/file-choice.js`)

Loaded before `image-choice.js`, `chat.js` and `transcribe.js`; one implementation of
choosing, dropping, pasting, reading, refusing, uploading and the guards, for
the picture choice (Image Enlarge, Cut Out, Image edit) and Transcribe's sound. The
kind of file comes in through `config`.

`webui.createFileChoice(config)` runs a drop area with the ids
`<prefix>-drop` (`data-state` `empty` / `chosen`, `data-drop-over` while a
file is dragged over the screen), `-file`, `-choose`, `-choose-other`,
`-choose-reason`, `-choice-name`, `-choice-size` and `-send-status`:

| `config` key | Holds |
| --- | --- |
| `prefix`, `screen`, `uploadPath` | The id prefix; the screen element that takes drops (a paste counts while it shows); the upload route (`/api/uploads`, `/api/uploads/audio`) |
| `words` | `{waitRead, reading, waitSent, preparing, sending}`: "Wait until the image has been read.", "Reading the image…", "Wait until the image has been sent.", "Preparing the image…", "Sending the image…" (the sound's say "sound") |
| `read(file)`, `take(item, details)`, `unreadableText(item)` | Reads a file: a promise of its details, rejected when the browser cannot open it; puts the details into the chosen item (only when no newer choice came); the refusal for a file `read` rejected or `take` threw on |
| `problemText(item)`, `detailText(item)`, `chosenText(item)` | The refusal of a read item ('' when it fits); the line under the name ("640 × 480 → 1280 × 960", "3:12"); the sentence announced after a choice |
| `isConverted(item)`, `fileToSend(item)` | Whether the upload starts with "Preparing…"; the `Blob` to upload or a promise of it (called inside the upload's promise chain, so a throw ends the upload state and shows in the error area) |
| Optional: `discard(details)`, `forget(item)`, `takeOutput(item, output)`, `renderChosen(item)`, `sentProblemText(blob)` | Frees the details of a read that a newer choice replaced; frees an item that is replaced; fills an item made from an earlier result (`chooseOutput`); draws the kind's own parts (the preview); a refusal of the converted file before it is sent |
| Optional: `pasteType`, `isAccepting()`, `waitingButtons` | The file types a paste takes (`/^image\//`; none: no paste); drops and pastes are taken only while it is true; more buttons that wait during the upload |
| `onChange()`, `focusAfterChoice()` | Called after each change of the choice (the screen checks its form); the element that takes the focus after a choice by a Choose button |

It returns `{choose(file), chooseOutput(kind, output, name), reserve(name),
fail(serial, text), clear(), render(), reason(), sourceBody(), chosen(),
isUploading()}`. The chosen item is `{file, output, name, isReading,
problem}` plus the fields `take` adds. `reason()` is "Wait until … has been
read." while it is read, then the item's `problem` (a failed read or `fail`),
then `problemText`; `''` when it fits or nothing is chosen. `reserve(name)`
shows a file on its way (`words.reading`) and returns a serial;
`choose(file, serial)`, `chooseOutput(..., serial)` and `fail(serial, text)`
(the sentence becomes the refusal and is announced) drop a serial that a newer
choice replaced, and a read that ends after a newer choice is dropped. Only
drags whose `dataTransfer.types` hold `Files` are taken; a paste into a text
box whose clipboard also holds `text/plain` is left alone; a choice that ends
while the area does not take files is not announced and does not move the
focus. `sourceBody()` resolves `{output: {kind, id}}`, or uploads
(`words.preparing` / `words.sending` in `-send-status`, the Choose buttons
waiting with `words.waitSent`, a new choice ignored meanwhile) and resolves
`{upload, name}` (`name` only when the file name is one the server takes for
display). The shared CSS classes are `file-choice-drop`, `-empty`, `-icon`,
`-text`, `-chosen`, `-actions` and `-status`. `webui.fileChoice.wireFileDrop(screen, dropArea, isAccepting, onDrop, onRefusedDrop)` is the
drag highlight (`data-drop-over`) and drop of every file choice and of the Classifiers screen;
without `onRefusedDrop` a drag that is not accepted is left to the browser, as before.
`webui.fileChoice.displayName(fileName)`
is that name rule (1 to 255 characters, none of the control or text-direction
characters the server refuses; else `''`) and `webui.fileChoice.isFileDrag(event)`
the drag rule; Chat uses both.

## Picture choice (`client/js/image-choice.js`)

Loaded before `chat.js`, `image.js` and `picture-screen.js`; one implementation for Image
Enlarge, Cut Out and Image edit, on the file choice above, whose picture functions Chat
uses too.

`webui.createImageChoice(config)` runs the file choice for an image, with
the preview `<prefix>-choice-image` besides its ids:

| `config` key | Holds |
| --- | --- |
| `prefix`, `screen` | The id prefix; the screen element that takes drops and pastes |
| `limits()` | `{side_max, pixels_max, upload_bytes_max, taker}` or null while unknown; `taker` names who takes the image in the sentences ("Image Enlarge", "Cut Out", "Qwen-Image 2.1") |
| `resultSize(width, height)`, `resultWords` | The result's size or null; the words of the announcement ("enlarged to") |
| Optional: `shapeText(width, height)`, `isAccepting()`, `waitingButtons` | One more refusal ('' when none); passed on to the file choice |
| `onChange()`, `focusAfterChoice()` | Passed on to the file choice |

It returns the file choice's object. A file is read
with `createImageBitmap` (size, and a preview of at most 1024 px drawn into a
canvas and shown as a `data:` URL, since the page's `img-src` does not allow
`blob:`); its first bytes decide whether it goes as it is (PNG, a JPEG
without an Exif orientation other than 1) or as PNG from a canvas (the bitmap
is already upright). `chooseOutput` takes an earlier result (preview: its
`url`; nothing is uploaded; no size line without `info.width`). `reason()`
is the refusal in the order: "Wait until the image has been read." while it
is read, the browser cannot open it, file size, pixels, `shapeText`. A paste
takes an `image/` file. `sourceBody()` uploads with `POST /api/uploads`.
`webui.imageChoice.sizeText` and `.tooLargeText(width, height, limits)` serve
the screens' own checks (the actions on a result). The choice's own steps are shared
there too, for Chat: `.readPicture(file, isSendingFile)` (a promise of `{isSentAsIs, bitmap}`,
the bitmap upright; `isSendingFile` false skips the 64 KB read that decides `isSentAsIs`; a
failed read closes a bitmap that was made), `.tooManyBytesText(bytes, limits)`, `.fileToSend(image)`
(`image`: `{file, isSentAsIs, bitmap, width, height}`; the file, or a PNG
drawn from the bitmap), `.shrunkPng(bitmap, sideMax)` (a promise of a PNG of
the bitmap at most `sideMax` pixels on its long side, never enlarged; the
Classifiers screen's 64 × 64 pictures), `.thumbnailUrl(bitmap)` (a JPEG `data:` URL at most 96
px on the long side, drawn over white, quality 0.8: about 3 KB) and
`.unreadableText(name)`. The preview, the thumbnail and `.shrunkPng` share one
scaling routine (`scaledCanvas`, with `imageSmoothingQuality` `high`).

`webui.createCompareView(prefix, resultWord)` shows an output in
`<prefix>-result-image` with its `input_url` in `<prefix>-input-image` over
it, cut at `--compare-wipe` by the range `<prefix>-compare-range`
(`aria-valuetext` "20% original, 80% <resultWord>"); without `input_url` it
sets `data-compare="off"` on `<prefix>-compare` and hides
`<prefix>-compare-control`. The three screens use the file choice's CSS classes, `image-choice-figure` and
`compare`, `compare-before`, `compare-line`, `compare-control`,
`compare-ends`.

## Sound file (`client/js/sound-file.js`)

Loaded before `chat.js` and `transcribe.js`. `webui.soundFile` reads a sound
in the page for both: `decode(file)` (a file above `FILE_BYTES_MAX`, 1 GB,
gives `{isFileTooLarge: true}` unread; else `decodeAudioData` of an
`OfflineAudioContext` at 16,000 Hz, which resamples while it decodes),
`soundFields(decoded, secondsMax)` (`{isFileTooLarge, seconds, samples}`;
`samples` is the per-sample average of all channels as a `Float32Array`, null
above `secondsMax` or for a file too large; `secondsMax` null = no limit
known), `wavBlob(samples)` (clamped to -1..1, times 32767, a 16-bit mono PCM
WAV with the 44-byte header), `lengthText(seconds)` ("0:31", rounded up so a
refused length never reads as the limit), `SHORTEST_SECONDS` (0.1) and the
sentences `unreadableText` and `tooShortText`. Transcribe checks against its
model's `limits.seconds_max`, Chat against `attachment_limits.sound_seconds_max`.

## Job indicator and listeners

Listeners (jobs, system, connection) run inside `try`/`catch`: one that throws
is logged to the console and the others and the polling go on.

`webui.js` draws the job indicator (its `aria-label` always says it all:
"Activity: Download MusicGen Small, 42%" / "Activity: nothing is running";
the short progress shows from 576 px, the title from 1200 px), the Activity
panel (each row's title links to its screen; "Stop" or "Cancel download"),
`#job-announcer` and the status line by itself. They do not show `phases`; the screens that show a job's phases read them
from the job. No `data-example` content is left in `index.html`.
