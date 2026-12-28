# Web UI browser code

The JavaScript of the page in `client/js/`: the shared layer `window.webui`,
the model store, the hash routes, the Models screen and its add dialog, Chat, Coder,
Speed and memory, the shared task screen component, the shared file choice,
picture choice and sound file, the shared picture screen, the Speak, Image,
Music, Synth Sound, Image Enlarge, Cut Out, Colorize, Blur Background, Moving 3D Photo, Find Objects, Erase, Describe Pictures, Transcribe, Translate, Sort Texts, Label Texts from Examples, Make a Table from Texts, Search by Meaning, Predict a Column, Forecast a Column, Find Duplicates, Match Two Tables, Put Tables Together, Group Rows, Find Unusual Rows, Totals of a Table, Chart from a Table, Find Photos by Words, Find Similar Photos, Make an Animated GIF, Check a Sound, Set the loudness, Cut a Sound, Reduce Background Noise, Add Echo or Room Sound, Put Music behind a Voice, Train and Datasets
screens. Synth Music uses ES modules in `client/studio/`.
What the page shows and its wording are in
[`../DESIGN.md`](../DESIGN.md); the endpoints it calls are in
[`API.md`](API.md). Paths such as `client/` are relative to the `webui/`
folder.

## Contents

- [Shared layer (`client/js/webui.js`)](#shared-layer-clientjswebuijs)
- [Model store (`client/js/checkpoints.js`)](#model-store-clientjscheckpointsjs)
- [Hash routes](#hash-routes)
- [Home](#home)
- [Results](#results)
- [Models screen](#models-screen)
- [Add a chat model dialog](#add-a-chat-model-dialog)
- [Chat](#chat)
- [Coder](#coder)
- [Speed and memory](#speed-and-memory)
- [Task screens (`client/js/taskscreen.js`)](#task-screens-clientjstaskscreenjs)
- [Agent prompts and replies](#agent-prompts-and-replies)
- [Speak](#speak)
- [Image](#image)
- [Music](#music)
- [Synth Music](#synth-music)
- [Synth Sound](#synth-sound)
- [Picture screens (`client/js/picture-screen.js`)](#picture-screens-clientjspicture-screenjs)
- [Image Enlarge](#image-enlarge)
- [Cut Out](#cut-out)
- [Colorize](#colorize)
- [Blur Background](#blur-background)
- [Moving 3D Photo](#moving-3d-photo)
- [Find Objects](#find-objects)
- [Erase](#erase)
- [Describe Pictures](#describe-pictures)
- [Transcribe](#transcribe)
- [Translate](#translate)
- [Sort Texts](#sort-texts)
  - [ZIP and XML](#zip-and-xml)
  - [Excel files](#excel-files)
  - [Word files](#word-files)
  - [Excel files written](#excel-files-written)
- [Make a Table from Texts](#make-a-table-from-texts)
- [Search by Meaning](#search-by-meaning)
- [Predict a Column](#predict-a-column)
  - [CSV tables](#csv-tables)
  - [Typed table](#typed-table)
  - [Table file](#table-file)
  - [Prediction text](#prediction-text)
- [Forecast a Column](#forecast-a-column)
- [Find Duplicates](#find-duplicates)
- [Match Two Tables](#match-two-tables)
- [Put Tables Together](#put-tables-together)
- [Group Rows](#group-rows)
- [Find Unusual Rows](#find-unusual-rows)
- [Totals of a Table](#totals-of-a-table)
- [Chart from a Table](#chart-from-a-table)
- [Photo list](#photo-list)
- [Find Photos by Words](#find-photos-by-words)
- [Find Similar Photos](#find-similar-photos)
- [Make an Animated GIF](#make-an-animated-gif)
- [GIF view](#gif-view)
- [Label Texts from Examples](#label-texts-from-examples)
- [Subtitles into a video](#subtitles-into-a-video)
- [Check a Sound](#check-a-sound)
- [Set the loudness](#set-the-loudness)
- [Cut a Sound](#cut-a-sound)
- [Reduce Background Noise](#reduce-background-noise)
- [Add Echo or Room Sound](#add-echo-or-room-sound)
- [Put Music behind a Voice](#put-music-behind-a-voice)
- [Datasets](#datasets)
- [Train and Classify](#classifiers)
- [File choice (`client/js/file-choice.js`)](#file-choice-clientjsfile-choicejs)
- [Video choice (`client/js/video-choice.js`)](#video-choice-clientjsvideo-choicejs)
- [Picture choice (`client/js/image-choice.js`)](#picture-choice-clientjsimage-choicejs)
- [Transcript texts (`client/js/transcript-texts.js`)](#transcript-texts-clientjstranscript-textsjs)
- [Subtitle cues (`client/js/subtitle-cues.js`)](#subtitle-cues-clientjssubtitle-cuesjs)
- [Sound file (`client/js/sound-file.js`)](#sound-file-clientjssound-filejs)
- [Sound recorder (`client/js/sound-record.js`)](#sound-recorder-clientjssound-recordjs)
- [Sound player (`client/js/sound-player.js`)](#sound-player-clientjssound-playerjs)
- [Sound part (`client/js/sound-part.js`)](#sound-part-clientjssound-partjs)
- [Sound choice (`client/js/sound-choice.js`)](#sound-choice-clientjssound-choicejs)
- [Sound compare (`client/js/sound-compare.js`)](#sound-compare-clientjssound-comparejs)
- [Job indicator and listeners](#job-indicator-and-listeners)

## Shared layer (`client/js/webui.js`)

`client/js/webui.js` is a plain script (no modules, no build step) that
defines `window.webui`, like `webui-shell.js`. Screen scripts are plain
scripts loaded after it.

| Name | Does |
| --- | --- |
| `webui.api.get(path, options)`, `.post(path, body, options)`, `.postFile(path, file, options)`, `.getFile(path, options)`, `.del(path, body, options)` | JSON request; `.getFile` resolves as a `Blob`; every POST and DELETE carries `Content-Type: application/json` (a DELETE sends `body` only when one is given); `.postFile` sends a `Blob` as the raw body with `Content-Type: application/octet-stream` (the uploads of the file choice). `options.cache` is the fetch cache mode (default `no-store`; the catalogue uses `no-cache`, so the browser asks with the ETag and an unchanged catalogue costs a 304); `options.signal` is an `AbortSignal` of the caller (one aborted already sends nothing; the listener on it is removed when the request ends). Resolves the reply, rejects with `webui.ApiError` `{status, message, code, details, isConnectionError, isTimeout}` (`code` = the reply's `error.code`, `''` without one; `details` = the reply's whole `error` object, null without one: Synth reads its `problems`; `status` 0 = no answer, a cut-off answer, or no answer within `options.timeoutMs`, default 10 s; `0` = no timeout, for a request that waits on a job or on Hugging Face; the caller's abort rejects with `isAborted` true and never shows `#connection-lost`). `message` is the server's sentence without a leading exception class; a reply without one gives `webui.api.INTERNAL_ERROR_TEXT` ("The program could not do this. Try again; if it keeps failing, restart the program.") and the status goes to the console. `webui.api.plainMessage(text)` drops the class from a stream's error frame |
| `webui.watchJob(id, {onUpdate, onFinish, onError}, options)` | Follows one job (`GET /api/jobs/<id>` every 300 ms, paused while the page is hidden unless `options.isPolledWhileHidden`): `onUpdate(job)` while it is queued or running, `onFinish(job)` once at the end, `onError(error)` for a real refusal; lost contact keeps polling every 3 s. On a 404 it reads `GET /api/system` first: after a restart the error's text is `webui.RESTART_TEXT`, and a screen whose `webui:server-restart` handler stopped the watch gets no `onError`. Returns `{stop, pollNow}`. The task screens and the chat load use it (the chat load also polls while hidden) |
| `webui.jobs` | Jobs store: polls `GET /api/jobs` each second while a job is queued or running, every 4 s otherwise. While the tab is hidden, every 5 s or slower while a job is queued or running (`refreshHidden()` reads `GET /api/system` first, so a restart is noticed), none otherwise; an immediate refresh when it shows again. `subscribe(fn(store, changes))`, `refresh()`, `cancel(id)`, `find(id)`, `active()`, `recent()`, `unseen()`, `markSeen(jobs)`, `serverNow()`, `reset()`. `cancel(id)` resolves once the server took the Stop (or the job had ended), even if reading the list then fails; otherwise it rejects and `stopErrors[id]` keeps the reason for the Activity row until the next `cancel`, `cancel_requested`, the job's end or `reset()`. `webui.jobStopErrorText(job, reason)` makes the sentence. The seen and cleared ids stay in `localStorage` `webui.activity.v1` = `{started_ms, seen, cleared}`, for one `started_ms` of the server and only for jobs it still lists |
| `webui.onSystem(fn)`, `webui.system`, `webui.refreshSystem()` | Last `GET /api/system` (polled every 5 s while the tab shows, one request at a time). A new `started_ms` (the program restarted) empties `webui.jobs` (`reset()`), fires `webui:server-restart` on `document` (the task screens and Chat forget their jobs), then reads the new list |
| `webui.connection.subscribe(fn(isLost))` | `#connection-lost` shows when a request cannot reach the program and hides at the next answer; its "Try now" calls `refreshSystem()`. The next `GET /api/system` reply then chooses the line in `#connection-return`: contact is back, or the program was restarted (a new `started_ms`, also without a banner). A request that only timed out does not show the banner |
| `webui.callListener(what, fn, args)`, `webui.JOB_OWNED_SCREEN_STATES` | Calls a listener so that its exception goes to the console and the other listeners still run; the screen states (`loading`, `generating`) a running job owns |
| `webui.setScreenState(name, state)` | Sets `data-screen-state` on `#screen-<name>` |
| `webui.cloneTemplate(id)`, `webui.cloneTemplateElements(id)` | Copy of a `<template>`'s first element / all elements |
| `webui.field(root, name)`, `webui.fillFields(root, {name: text})` | Find and fill `data-field` parts; text that did not change is not set again, so a `role="alert"` part is not read out again |
| `webui.searchWords(text)`, `webui.matchesWords(searchText, words)` | The lower-case words of a search box, and whether a lower-case text contains all of them (Models, Chat and the recent lists) |
| `webui.newId(prefix)` | A new id that starts with `prefix`; works on plain HTTP, where `crypto.randomUUID` is missing |
| `webui.setTextIfChanged(element, text)` | The same rule for one element |
| `webui.setListTexts(list, texts)` | Fills a `<ul>` or `<ol>` with one line for each text |
| `webui.svgElement(name, attributes, text)` | A new SVG element, for the charts |
| `webui.setDisabledReason(button, key, textOrNull)` | The only way to disable a submit button. Each caller uses its own `key` (the checkpoint panel uses `checkpoint`, the Chat screen `chat`); the button is disabled while any key has a reason, and the first reason sentence shows in the element its `aria-describedby` names. `true` disables without a sentence (a cause the page already shows, such as an empty message box). `null` clears the caller's reason. A button that is `disabled` in `index.html` stays so until the first call |
| `webui.videoTimeText(seconds)` | "0:02.5": a time in a video or sound, to a hundredth of a second (the Video modes and Transcribe) |
| `webui.setProgress(element, fraction)` | Progress bar; `null` = indeterminate |
| `webui.formatSettingValue(value, offValue)`, `webui.readNumberBox(box, isInteger)`, `webui.numberBoxReason(box, isInteger, where, emptyMeaning)` | Placeholder text of a model default ("0.7", "0 (off)" when it equals `offValue`); an "empty means the model's default" text box (`type="text"`, `inputmode="decimal"` or `"numeric"` for whole numbers, range in `data-min` / `data-max`) as `{value, isValid}`: one rule for every box, an optional sign and digits with at most one "." or one "," as the decimal mark ("1,5" is 1.5; a whole-number box refuses a decimal mark); anything else is invalid, not empty, and gets `is-invalid`; `value` is `null` when the box is empty or invalid; the plain reason for an invalid box from its label and range ("Top-k under Advanced must be a whole number from 0 to 2048, or empty for the model's default."; `emptyMeaning` replaces "the model's default"). Chat's settings, Speed and memory and the Advanced boxes and seed boxes of Music and Image use them; each disables its submit button with that reason |
| `webui.tooLongReason(subject, charCount, limit, advice)` | "The description has 1,001 characters; the limit is 1,000. Shorten it." (Music and Image) |
| `webui.defaultedSlider(slider, onInput, preservePrecision)` | `.setDefault(v)` moves the slider until the user moves it or `.setChosen(v)` restores a value. Speak, Music and Synth Sound pass `true` for `preservePrecision`. If the browser rounds the value to a step, the helper sets `step="any"` until the next slider input. |
| `webui.confirm({title, text, acceptLabel, cancelLabel, otherLabel})` | Shared confirm dialog; resolves `true` on accept (`'other'` for the third button `otherLabel` adds, `#confirm-dialog-other`), once the dialog has closed (an accept pressed while it still fades in closes it when it is shown). A change of the screen before an answer closes it and resolves `false`; another part of the same screen keeps it. Then, unless the caller moved the focus, it goes back to the element that had it before, or, when that is hidden or gone and no other dialog is open, to the `h1` of the shown screen |
| `webui.guardOpeningPanel(panel)` | A side panel that is closed while it opens (a double click, Escape while its button still has the focus) closes once it is open, so that it takes the focus the next time. Used by **All screens**, Activity, the settings panel and the conversation sidebar |
| `webui.openScreen(screenName, onShown)` | Opens a screen by its hash and calls `onShown` once `webui-shell.js` has focused the heading, so that `onShown` can put the focus elsewhere; at once when the screen is open already |
| `webui.announce(text)` | Sentence for `#job-announcer`; sentences that come within its 50 ms wait are read together, in order (a classify result and the end of the training it waited for arrive in one poll); while the tab is hidden they wait until it shows |
| `webui.askBeforeUnload(isNeeded)` | The browser asks before the page closes or reloads while any registered `isNeeded()` is true; a route change never asks |
| `webui.wireNameBox(el, options)` | An inline name form: Enter or Save calls `options.save(id, text)`, a promise of the sentence to announce; its failure shows in the form, or goes to `options.onLateError(id, error)` when the form closed meanwhile. Escape and Cancel return the focus to `el.renameButton`, and so does a saved name unless the user moved the focus out of the form; a second submit waits for the first. `options.problem(text)` refuses a text before the request. Returns `{start({id, name}), stop(isFocusBack), renamingId()}`. Used by Rename of a result and by `webui.checkpointParts.wireAddedRename` (added and trained models) |
| `webui.guardUpload(dialogElement)` | Asks above the dialog's footer before an upload is thrown away. The upload code calls `.setSending(isSending)`; while true, closing the dialog shows “Keep sending” and “Stop and close”, and `askBeforeUnload` asks too. `.ask(stopLabel, onStop)` asks for another way out, or calls `onStop` at once when nothing is being sent. `.hide()` closes without asking (route changes) |
| `webui.uploadFileProblem(file, extension, noun)`, `webui.nameSuggestion(field)`, `webui.cancelUpload(operation)` | For the upload dialogs: the sentence that refuses a missing, wrongly named or empty file, else `''`; `.suggest(name)` fills a name field the user has not typed in, `.forget()` starts anew; stops an upload of `webui.uploadFolder` |
| `webui.copyText(button, text, manualCopy, feedbackSignal)` | On success, announces “Copied” and changes the button label for 1.5 s. Aborting the optional `feedbackSignal` suppresses late success and restores the label. On clipboard refusal, calls the optional `manualCopy` callback or tries `execCommand('copy')` with a hidden text box. |
| `webui.setAlertText(element, text)` | Text of a `role="alert"` element, spoken on every call (emptied, the sentence 50 ms later; a newer call cancels the one on its way). The add dialog and the rename field of the Models pane use it |
| `webui.storage.get(key)`, `.getJSON(key)`, `.set(key, text)` | `localStorage` that never throws (a private window may refuse it): `null` for an absent or broken value; a refused write is dropped |
| `webui.GB` | 1024³, the unit `formatBytes` writes as GB |
| `webui.formatBytes`, `formatFileBytes` (a small file: "441 bytes", "12 KB"), `formatBytesOf`, `formatClock`, `formatDuration`, `formatEta`, `formatPercent`, `estimateSecondsLeft` | Text as [`DESIGN.md`](../DESIGN.md) words it |
| `webui.jobProgressText(job)`, `jobElapsedText(job)`, `jobEtaText(job)`, `jobDisplayKind(job)`, `jobScreenHash(job)` | Activity uses these helpers for progress, timing, row type and links. Model downloads link to the model’s pane when known. Other model downloads and “Free memory” open Models. Dataset downloads open [Datasets](#datasets), a `classifier_check` its dataset's row there. Training runs open [Train](#classifiers). |
| `webui.jobLinkHash(job)`, `webui.closeActivity()` | Where a job's title in Activity and its notification lead: its result once there is one, else its screen; closes Activity when it is open and leaves the focus to the screen that opens |
| `webui.outputHash(kind, outputId)`, `webui.outputIdOfHash(kind)` | The address of a result on its screen (without `outputId` the screen's own); the output id in the page's address when it opens a result of that kind, else `''`. The Activity title of an ended job with such a result, also a stopped or failed one, links there; `jobScreenHash` stays the screen's address |
| `webui.renderPhaseLog(list, detailsPre, job, screenRules, maxLines)` | Plain lines of the job's `phases` (the screen's rules `{pattern, text}` first, then the common ones: a server line `Reading …` or `Preparing …` as it is, `Unloaded X` → "Taking X out of memory", `Loaded X` → "X is ready", `Loading X` → "Starting"; a line no rule matches is left out, a repeat is dropped): the last `maxLines` (default 4) in the phase log (`data-state` done / running / failed), every raw line in the Details `<pre>`. When the log is longer than `maxLines` and its first phase is `Unloaded X`, that line stays first and the last `maxLines - 1` follow |
| `webui.jobs.follow(id)`, `webui.jobs.unfollow(id)` | A screen shows this job and announces its end itself; the Activity panel's announcement leaves it out. `unfollow`: the screen let it go, Activity announces it again |
| Synth jobs | A sound (`synth_sound`) links to `#synth-sound`. A score (`synth`) and a Studio render (`synth_render`) link to the Library at `#synth-music`. Activity lists Studio renders without announcing them. A render with `result.superseded` true reads "Replaced by a newer request". |
| `webui.placeRows(list, rows)` | Places each row in order, skips rows already in position and removes extra rows. Train, Models and Datasets reuse existing rows to keep focus and pending actions through updates. |

## Model store (`client/js/checkpoints.js`)

`client/js/checkpoints.js` (loaded after `webui.js`) adds the store
`webui.checkpoints`. Its entries merge three replies into one object per
catalogue entry, in catalogue order:

```js
{ // GET /api/catalogue, read once per page load and again only when
  // catalogue_version of GET /api/system changes:
  id, group, group_name, variant, name, task, family, maker, description, size_bytes,
  ram_bytes, ram_bytes_is_lower_bound, ram_bytes_fp32, licence, licence_kind, recommended,
  added_by_user, trained_by_user, bundled, model_folder, external, repo,
  // GET /api/checkpoint-states; an entry the reply leaves out is missing:
  state, disk_state, bytes_on_disk, job_id, download_error, unusable_message,
  missing_files, missing_bytes, file_list_outdated,
  // GET /api/checkpoints/<id>, only once fetchDetails(id) has read them:
  folders, voices, default_voice, sizes, limits, defaults, classifier, detailKey }
```

| Name | Does |
| --- | --- |
| `.fetch({rescan})` | `GET /api/catalogue` when `GET /api/system` names another `catalogue_version` (and at page load), then `GET /api/checkpoint-states` (`?rescan=1` at page load and each time the Models screen opens from another screen). It also runs when a download or load job starts or ends, when the slot changes in `GET /api/system`, when the connection comes back, and at each `GET /api/system` reply while no states reply has come and no fetch runs; a call during a fetch runs one more after it |
| `.fetchDetails(id)`, `.hasDetails(entry)` | `GET /api/checkpoints/<id>` unless its details are here, on their way (one request per id) or waiting for a retry; resolves the entry. After a failure the store waits 5 s (doubling to 60 s), then notifies, so only a view that still shows the entry asks again; `.hasDetailFailure(entry)` is true until the details are here. A `.fetch` that brings the states, or a new catalogue, ends the wait. A reply sent under another `catalogue_version` is dropped; one whose disk state differs from a states reply that came while it was on its way is older and dropped too (the next render asks again). The details stay until `disk_state` or `bytes_on_disk` of the entry changes (`detailKey`), or the catalogue changes. The download and delete replies bring them too |
| `.entries`, `.reply`, `.find(id)`, `.byTask(task)`, `.recommended(task)`, `.onDisk(task)`, `.hasDownloads()` | The merged entries; the last `GET /api/checkpoint-states` (folder, `folder_bytes`, `free_bytes`, `loaded_checkpoint`); lookups through the indexes by id and by task (`byTask` returns the store's own array); `onDisk` = `disk_state` `on_disk` (loaded ones included); true while a download is queued or running |
| `.download(id)`, `.cancelDownload(id)`, `.remove(id)` | Start / cancel the download job; delete (unloads first when the entry is in memory, `.unloadIfLoaded(id, buttonLabel)`; while the unload waits for another task, `.notes[id]` holds "Waiting for <title> to finish before freeing memory." for the Models detail pane). A failed request's sentence goes to `.errorText(entry)` |
| `.deleteFiles(id)` | The deletion inside `.remove(id)`: unloads, sends the DELETE, applies the reply's entry and resolves the reply. `.remove(id)` then announces the result and fetches; the dialog "Free up space" does both once for all its models |
| `.canGetMissing(entry)`, `.getMissing(id)` | True when a model on disk lacks files or its file list is outdated; downloads only those files (an added model with an outdated list, or with no file known to be missing, goes through `POST /api/added-models/<id>/refresh`) and resolves the job, or null when nothing is missing |
| `.canCheckFiles(entry)` | True when `.getMissing` can ask Hugging Face again for files it did not have: a model on disk that came from there |
| `.addModel(body)`, `.renameAdded(id, name)`, `.removeAdded(id, isKeepingFiles)` | Call `POST /api/added-models`, `POST /api/added-models/<id>` and `DELETE /api/added-models/<id>`. Removal unloads a loaded model first, sends `{"keep_files": true}` when requested and announces the result and any freed space. |
| `.applyListChange(reply)` | After an add, rename or removal, the store waits for any pending fetch, then requests the catalogue for `reply.catalogue_version` and the model states. It applies `reply.checkpoint` and refreshes `webui.jobs` when the reply includes a job. If the refresh fails, the store logs the error and returns the server’s reply. The next system poll retries the refresh. Models also calls `checkRoute()` for an unknown id. `.recent` and `.selected` skip removed ids even if `localStorage` still holds them. |
| `.progress(entry)` | `{fraction, bytesDone, bytesTotal, etaSeconds, file}` from the download job in `webui.jobs` |
| `.refreshList()` | Requests current system information after any pending request. Waits for the matching catalogue, including a queued fetch. Models and Classify use this when a training run or import may have just added a model. |
| `.selected(task)`, `.select(task, id)` | A pinned model takes priority (`null` when it is not on disk). Otherwise the task uses the remembered model on disk, then the recommended one, then the first available model, or `null` if none exists. If the browser refuses to save `webui.checkpoint.<task>` in local storage, `unsavedSelections` keeps the choice for this page. |
| `.availability(task)` | Returns `{state, entry}` with state `ready`, `downloading`, `missing` or `unusable`. If `.selected(task)` returns `null` and `.offered(task)` is a built-in model or a folder import, the state is `unusable`. For `missing` the entry is `.offered(task)`. A pinned model answers for itself (`.availabilityOf(entry)`), except one trained here. |
| `.pin(task, id, onChoose)` | This page's model of the task, whatever is remembered or another tab chooses; `null` ends it. The model choice then calls `onChoose(id)`, when given, in place of `select` |
| `.videoEntry(task)` | The model of the task's Video mode among those with `takes_video`: of those on disk the remembered, the recommended or the first one; else the one downloading; else the one to download |
| `.unusableText(entry)` | Returns the entry's `unusable_message` or a fixed sentence when the reply has none. |
| `.pointerTo(task, purpose, isWanted)` | " <purpose>, choose <name> under Model." for the task's first model for which `isWanted(entry)` is true ("in More models." when it is not on disk, "in Models." while the task has none there), or `''` without such a model. The notes of Cut Out and Find Objects end with it |
| `.groupOf(entry)`, `.offered(task)` | The entries of the entry's group (`group`; a version 1 entry is its own group); the entry the task's panel offers: the recommended one, or when it `needsMoreMemory` and its group has a size known to fit (a lower bound does not count), the largest of those (by download size) |
| `.memoryNeed(entry)` | `{bytes, isLowerBound}` at the precision in use and, at fp32, for the CPU or the graphics card ([`CATALOGUE.md`](CATALOGUE.md#memory-estimates-ram_bytes)), or null when nothing is known |
| `.memoryConditions()` | A text that changes when the server's memory, the precision or the place where models run (CPU or graphics card) does: `needsMoreMemory` can then answer otherwise |
| `.needsMoreMemory(entry)`, `.stateText(entry)` | True when `memoryNeed` is above `total_ram_bytes`, both rounded to GB as the warning shows them (false when either is unknown); the state sentence of [`DESIGN.md`](../DESIGN.md) ("Downloading · 42%", "Partly downloaded · 1.2 GB here", ...) |
| `.memoryWarning(entry)` | The warning that Synth shows before loading a local Chat model, or an empty string when `.needsMoreMemory(entry)` is false. |
| `.diskWarning(entry)` | The warning for a missing or partly downloaded model whose remaining bytes exceed `.reply.free_bytes` (the server's own rule for refusing a download), or an empty string. |
| `.recent(task)`, `.noteUsed(task, id)` | The ids of the last five models used for the task that are still listed and on disk, newest first (`localStorage` key `webui.checkpoint.recent.<task>`); Chat notes its model when a reply starts, Speak, Music and Image when the server accepted the request |
| `.downloadJobHash(job)` | `#checkpoints/<task>/<id>` of a download job's entry (from `result.checkpoint_id`, or the `job_id` an earlier state reply named), else null; the Activity row links there |
| `.subscribe(fn(store))` | Runs after every change, and on every jobs poll while a download runs |

The store renders the Home tiles and the model choice
`#<screen>-checkpoint-choice` for Chat, Speak, Music, Image, Transcribe, Translate, Cut Out, Find Objects and
Classify. See [`DESIGN.md`](../DESIGN.md) for the order and layout.
Classify links to “All trained models” on Train. The other choices link to
“More models” on Models. The store also renders
`#<screen>-swap-note` above the submit button ("<name in memory> is in
memory now. Generate first replaces it with <name>, so the first result takes
longer.", shown in the `ready` state when another model is in memory,
recomputed on every store change and `GET /api/system`). Classify has no
download panel. `attachPanel` takes one record of `panelRecords()` per screen with a panel (`task`, `screen`, `title`,
`missingTitle`, `submitButton`, `submitLabel`): one for each task, and one for Moving 3D Photo, whose task is `blur` too, so
both screens show the same download. Tasks with downloadable models use
`#<screen>-checkpoint-panel` (licence line before the Download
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
defaults without them. After a failed request the button's reason is "The
details of this model could not be read. Trying again." until they are here.

## Hash routes

Hash routes (`client/js/webui-shell.js`): `#<screen>/<sub-path>` shows
`<screen>` and puts the sub-path in the screen's `data-route`; a hash that
names no screen is Home. After each change it fires `webui:route` on
`document` (`detail`: `{screenName, subPath, isScreenChange}`).
`isScreenChange` is true only when the screen itself changed; then its `h1`
takes the focus and the page scrolls to the top. `arrangeLinks()` runs after
each change and when the width of `.app-nav-frame` changes. From 992 px
`fitLinks()` measures the links and marks those that do not fit in one row with
`data-overflow`. Below 992 px the navigation bar scrolls sideways:
`revealCurrentScreen()` fits whole links into the room
beside **All** and the scroll buttons and brings the active screen into view.
`buildPanelList()` fills `#screens-panel`, which **All screens** opens, from
`PANEL_GROUPS`. `buildHomeGroups()` puts the tiles of `#home-groups` under the same
groups and copies those of `#home-most-used` into their group, without the `id`. It runs before the
scripts that fill the tiles, so these must fill every copy: they select by class or
`data-task`, not by `id`. A new screen needs a link in `#screen-nav`, a tile
`#home-tile-<screen>` in `#home-groups` and a place in
`PANEL_GROUPS`; a screen with `data-parent-screen` has none of them: it is opened from that
screen, whose links are the current ones while it shows. `closeScreensPanel()` in `webui.js` closes
it on `webui:route`, on a click on the address already open and at 992 px,
then focuses the shown screen's `h1`. `revealTask()` keeps
the selected Models task or Datasets type visible on route changes, focus,
selection and changes to the label widths.

`#synth-music` opens the Library, `#synth-music/studio/<id>` opens a project
and `#synth-sound` opens Synth Sound. Home links to `#dependencies` for
System Dependencies.

`<screen's hash>/<output id>` opens one result: `#speak/<id>`, `#music/<id>`,
`#synth-sound/<id>`, `#image/<id>`, `#enlarge/<id>`, `#enlarge/video/<id>`,
`#cutout/<id>`, `#cutout/video/<id>`, `#colorize/<id>`, `#blur/<id>`, `#moving-photo/<id>`, `#detect/<id>`, `#erase/<id>`, `#describe/<id>`, `#transcribe/<id>`, `#translate/<id>`, `#sort-texts/<id>`, `#label-texts/<id>`, `#text-table/<id>`, `#search-texts/<id>`, `#predict-column/<id>`, `#forecast/<id>`, `#find-duplicates/<id>`, `#match-tables/<id>`, `#stack-tables/<id>`, `#group-rows/<id>`, `#unusual-rows/<id>`, `#table-totals/<id>`, `#find-photos/<id>`, `#similar-photos/<id>`, `#animated-gif/<id>`, `#subtitle-video/<id>`, `#sound-check/<id>`, `#sound-loudness/<id>`, `#sound-cut/<id>`, `#sound-noise/<id>`, `#sound-effect/<id>` and `#sound-mix/<id>` (see
[Task screens](#task-screens-clientjstaskscreenjs) and [Kept tables](#kept-tables)). `#classifiers/classify/<id>`
names a model, not a result.

`#checkpoints/<task>` opens Models with `chat`, `speech`, `music`, `image`,
`upscale`, `cutout`, `colorize`, `blur`, `detect`, `erase`, `describe`, `transcribe`, `translate`, `search` or `classify` selected. Entering a task
from another screen clears the search. `#checkpoints/<task>/<id>` and
`#checkpoints/all/<id>` also open the model’s pane. `#checkpoints/add`
opens **Add a chat model** over the current list. Other sub-paths open All.
See [Datasets](#datasets) for saved rows and [Train](#classifiers) for
selecting a dataset, choosing a starting point, training and classifying pictures.

## Home

`webui-shell.js` builds the groups of tiles, `checkpoints.js` renders their states and
`dependencies.js` the status of System Dependencies. `client/js/home.js` renders "Recent results"
from `webui.taskScreen.resultLists`, the lists the task screens hold, and
sends no request of its own; a kind whose list could not be read is absent.
`TOOLS` of [Results](#results) names the output kinds that appear and their
icons, and its `createRow` builds the rows. The first drawing
waits until each list was read or its request failed (`firstRead`), so that the
links do not move while the lists arrive. It draws only while Home shows, on
`webui:outputs`, on `webui:route` and at every update of `webui.jobs`, which
also moves the ages on. A row is kept by its address
(`webui.outputHash`), so an update leaves the focus where it is.

`client/js/home-file.js` runs the file area. Its table `KINDS` tells pictures,
videos and sounds apart by MIME type, or by extension when the browser gives no
type. `kindOf` tests `EXTENSION_KINDS` (tables, documents, subtitles) first, by extension alone, because Windows can give a `.csv` file the MIME
type of an old Excel file. The tool buttons are in `index.html`: `data-file-kind` names the kinds the
tool takes (`pictures`: several pictures) and `data-file-target` the address of the screen. That screen registers itself in
`webui.fileTargets[<address>]`: `busyText()` says why it takes no file now (`''`
when it does), `choose(file, files)` runs once the screen shows (`files`: all of them, for Make an Animated GIF), and the optional
`isOffered()` hides the button (Image, without a model that edits). A table screen registers with
`acceptTables` of its [table job](#table-job); Chart from a Table, which has no job, registers itself.

## Results

`client/js/results.js` (loaded after the task screens and before `home.js`)
runs the Results screen as [`DESIGN.md`](../DESIGN.md) describes it, and gives Home
`webui.results` = `{TOOLS, createRow(result, hash)}`. A kind belongs in `TOOLS`
when its screen opens one result by its address.

| Part | Does |
| --- | --- |
| Reading | On entry `readAll` reads every kind of `TOOLS` with `GET /api/outputs/<kind>?limit=200`, all at once; a failed kind keeps its rows. The lists of the task screens are not used: they usually hold 20. The first drawing waits for every reply; later the old rows stay while it reads. While the screen shows, `webui:outputs` reads that kind again; events during a read cause one more read after it |
| Search | `webui.taskScreen.outputSearchText(output)` plus the list's `resultName`, made once per reply and again for the transcripts at `webui:transcript-texts`, with `webui.searchWords` and `webui.matchesWords`. With All or Transcribe chosen, a search loads the [transcript texts](#transcript-texts-clientjstranscript-textsjs) |
| Address | `#results/<kind or all>/<all or kept>/<encoded query>`, plain `#results` without filters. `writeAddress` uses `history.replaceState`: 200 ms after typing, at once for the other filters |
| Back | A click on any link first writes the address and `history.state.resultsPlace` = `{drawnMax, scrollTop, openedHash}`; `openScreen` restores it |
| Drawing | Rows are kept by address and days by date, so an update leaves the focus where it is |
| Several results | `selectedHashes` holds the ticks by address, not stored; `renderSelection` drops those of results that are gone. `runSelection` takes the ticked results one after another; a connection error ends the run, any other failure does not. Save waits for `saveFile`, which may read the file first. At its end `updateToolLists` gives the changes to the task screens, once per kind (`forgetOutputs`, `replaceOutputs`), and reads the kind again. A reply that was asked for before such a change is dropped |

## Models screen

`client/js/checkpoints-screen.js` (loaded after `checkpoints.js`) runs the
Models screen as [`DESIGN.md`](../DESIGN.md) describes it: one list of groups (one group per
`group` of the catalogue, its entries the sizes). Per `catalogue_version` it
builds the groups once, each size with its lower-case search text, and one array
per sort order; a search or filter change then walks one of those arrays (no
sorting) and builds DOM only for the rows shown: the first 50 (plus 50 per
"Show more") and the local groups; rows are kept per group and reused. A store
change (download progress each second) redraws only the local rows, the disk
line and the open pane; a new catalogue, `total_ram_bytes` or `precision`
filters again. The search waits 150 ms after the last key. The screen does nothing
while it is hidden. Filters other than the search and the task stay in
`localStorage` `webui.models.filters.v1`. A download started in the pane that
ends `done` becomes the model of its task and is announced ("<name> is now
used for Speak."). Once the files of a user-added chat model are on disk,
the pane offers **Use in Chat**.

`#checkpoints/classify` selects **Classifiers**. For an empty classifier list
or an unknown id, `checkRoute()` refreshes the catalogue before reporting
the result. The empty list links to `#classifiers/new`. A usable trained
model's pane calls `webui.classifyView.showModelActions(entry)` for **Classify
pictures**, **Train more**, **Training details** and a link to the original dataset when available.
The [Trained models list](#classifiers) uses the same compatibility check.

`openRoutedEntry()` marks only entries opened from a Models row with
`history.state.fromModelsList`. Closing such a pane goes Back. Closing a
pane reached through **View in Models** replaces the hash with the task list,
so **Back to models** returns to the list even after a visit to Classify.

`client/js/checkpoints-space.js` (loaded after `checkpoints-screen.js`) runs
the dialog "Free up space" and offers `webui.freeSpace`: `.open(entry,
openerButton)` (`entry`: the model that needs the room, which is then not
listed, or null; the focus returns to `openerButton`) and `.hasModels(exceptId)`, true when the dialog
would list a model other than `exceptId`. It calls `store.deleteFiles(id)`
for one ticked model after another, the one in memory last, and checks each
entry again just before. Failure sentences stay in its own map, because
`store.errorText` also holds old download errors. While the dialog is open,
each store change fills the same rows again. The buttons
`[data-action="free-space"]` in the panel and size templates open it through
one click listener on the document; `checkpointParts.showDiskWarning(root,
entry)` shows the warning and its button. `#free-space-need` waits for a
states reply sent after the last deletion (`store.statesCount`).

## Add a chat model dialog

`client/js/checkpoints-add.js` (loaded after `checkpoints-screen.js`) runs the
dialog `#add-model-dialog` ([`DESIGN.md`](../DESIGN.md), "Add a chat model"). The
route `#checkpoints/add` opens it, any other route closes it, so Back closes it
on a phone. For chat models, choose a folder on the server, a folder on this
computer, a GGUF file on this computer or Hugging Face. WebUI registers absolute
server paths in place. For browser folders it sends the supported files at the
top level in chunks to `/api/model-imports` with `webui.uploadFolder` (see
[Datasets](#datasets)). A GGUF file goes the same way as the upload's only file.
The page replaces characters the server refuses in file names with "-", and
refuses an empty file or one without the `.gguf` ending before any request.
The folder or file name becomes the model name while the user has not typed one.
Closing the dialog asks, then cancels the upload; a route change cancels it at
once. A model that had already finished stays and is announced. Removing
a server reference leaves its files intact. Removing an uploaded model deletes
its server copy.

For Hugging Face, step 1 sends the text as typed to `POST /api/hub/inspect`; step 2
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
estimate: an added model reads "Memory use not known", at fp32 at least its
download size.

## Chat

`client/js/chat.js` (loaded after the vendored marked, DOMPurify,
highlight.js and KaTeX, and after `math-text.js`, `file-choice.js`, `image-choice.js` and
`sound-file.js`, whose shared functions it uses) runs the Chat screen:

| Part | Does |
| --- | --- |
| Conversations | One `localStorage` key per conversation, `webui.chat.conversation.v1.<id>` (`{id, title, isTitleSet, systemPrompt, hasDefaultInstructions, answerFormat, answerChoices, answerFields, isPinned, readFromMessageId, createdMs, updatedMs, messages: [{id, role, text, attachments, state, error, contextFull, tokenCount, promptTokens, readFromPos, tokensPerSecond, attachmentText, model, answerFormat, hasReasoning, isReasoningOpen, reasoningMarks, cutOff, cutOffLimit}]}`; a user message's `attachments` are `[{kind, upload, name, thumbnail, seconds, isGone}]` and its `attachmentsNote` the sentence after a change, an assistant's `isReasoningOpen` `reasoning_in_prompt` of the defaults (stored only when true), its `reasoningMarks` `{start, end}`, its `cutOff` `answer`, `context` or `unknown`, and with `answer` its `cutOffLimit` in tokens; `readFromMessageId`, `readFromPos` and `contextFull` are in the row "Full context"), `webui.chat.draft.v1.<id>` (the unsent text of that conversation's message box, as plain text) and `webui.chat.open.v1` (the conversation open last). A draft is saved on every input and removed when the box is emptied, the message is sent, or the conversation is deleted; the first text typed with no stored conversation stores one. `chat.js` also holds the drafts in memory, so they follow the conversations while the page is open even when the browser refuses the write, which shows no error. `hasUnsavedWork` makes the browser ask before the page closes or reloads: during a reply, after a failed save of a conversation, while a draft differs from the stored one or its conversation is not stored, while the message box holds text of a chat that another tab deleted, and while an edit box holds changed text. Loading drops drafts without a conversation, and conversations with no messages, instructions of their own, answer format, chosen title, pin or draft. Loading ignores the text of a message being edited (`editText`). Each conversation and message is checked on load: bad messages are dropped, bad fields repaired, unreadable conversations removed; an attachment without a known kind or a usable upload id is dropped, a thumbnail that is not a `data:image/jpeg` or `data:image/png` URL of at most 30,000 characters is left out. A write the browser refuses for lack of room drops the thumbnails of that conversation, then of the others, and tries again (the ids stay). A reply saved while `streaming` (the partial text is saved every 3 s) loads as `stopped`. Another tab's change arrives through the `storage` event; `takeStored` then reads the stored conversation and replaces the one here (row "Two tabs"); messages being edited here stay so, and text in the message box stays when its conversation was deleted there. The box follows a draft changed or sent there, unless it holds other text. `branchConversation` ("Continue in a new chat") saves an unpinned copy under a new id with a chosen title before it opens it, so a refused write leaves the open conversation as it is; from a question the text becomes the copy's draft and the attachments become `ready` cards, added after `selectConversation`, which drops the cards of the conversation it leaves. `isPinned` is stored only when true, and pinning leaves `updatedMs` alone. `conversationGroups` sorts the list into Pinned and the local calendar days of `updatedMs`; `renderListOfNewDay` draws it again on `webui:route` and when the page becomes visible, if the day changed. Each redraw replaces the rows and puts the focus back on the same button of the same conversation. Newest first in each group; title from the first user message until renamed. A full storage shows "This conversation was not saved." in `#chat-error`: `noteSave` keeps the failed saves by storage key in `saveErrors` until that key is saved or deleted or the next reply starts; those of a reply show when it ends, after the error of a failed load (`screenError`); a start-up that cannot read storage shows "The saved chats could not be read." with a "Reset chat storage" button |
| Sending | `POST /api/chat/load` first (screen state `loading`; the panel shows "Asking the server to load the model" when the answer takes over 300 ms, then, while the load waits behind another task, "Starts after <title> (about 40 s left)" in `#chat-loading-wait`, then at most 4 plain lines made from the job's `phases`, "Reading the model files", "Preparing memory", ..., the time so far in `#chat-loading-elapsed`, and the engine's own lines under Details), then `fetch('/v1/chat/completions')` with `stream: true`, `stream_options.include_usage` and a new `request_id`, read with a stream reader that splits `data:` lines across chunks. The reply's job carries the `request_id` in `result`, so `chat.js` finds it in `webui.jobs`: while it is queued the reply reads "Waiting for <title> to finish"; while it loads the model again (another task took it out of memory) the loading panel shows its phases. The load and reply jobs are `follow`ed, so Activity does not announce them again. Stop sends `POST /api/chat/stop` with that `request_id`, aborts the fetch and cancels a running load job; before the load request is answered it ends the reply at once, and `loadAnswerOrStop` cancels the job of a late answer unless the reply asked for since uses the same model; the reply ends `stopped` with its partial text and Regenerate. The history sent leaves out an earlier question without a reply, or whose reply has no answer text (stopped before any, reasoning only, or failed), so user and assistant turns alternate; `renderBusy` marks these questions with the same test (`sentAnswer`). After a failed or stopped load the question stays without a reply, and "Send again" under it calls `startReply` for the same message. `context_length_exceeded` and `request_too_large`: row "Full context". A user message with attachments is sent as parts: one `image_upload` / `audio_upload` per attachment, then the text; every reply goes back in the history as its answer, without thinking blocks |
| Cut-off answers | A `finish_reason` of `length` sets `cutOff` on a `done` answer. The limit is `max_tokens` of the request, else of the model's defaults, as known when the reply started: fewer `completion_tokens` mean the context is full (`context`), a missing limit or count gives `unknown`. `cutOffText` makes the notice for the page and for Save. `canContinue` decides whether an answer can go on (never one with an `answerFormat`), and `renderBusy` shows the button only on the last message. For `<think>` models an answer without an end mark that `reasoningClosePos` accepts cannot go on, because it may be all reasoning. The button sends its message through `askQuestion`, the part of `sendText` that leaves the draft and the cards alone |
| Full context | `conversation.readFromMessageId` is the first question still sent (`readFromPos(conversation)` its position). An id that is not among the messages means that all are sent, so an edit above the line needs no code and Undo brings the line back. `sentTurns` lists the turns a request has; `renderReadLine` draws `tpl-chat-read-line` from the same position, so the line says what is sent. `readAttachments` leaves the files above the line out of the reasons that block Send. A refused answer gets `contextFull` when an earlier turn is still sent (`canLeaveOut`), which offers "Go on without the oldest messages" (`offersWithoutOldest`), as `cutOff` `context` does; both words and button are decided when drawn. The button is Regenerate with `isWithoutOldest`: `addReply` moves the start once the model is loaded, and a refused request goes again from the next of `laterStartIds`, each with a new `request_id`: the newest turns within 60% of `context_tokens`, within 30%, then the last question alone. `tokensPerByte` estimates from the last answer's `promptTokens`, else 3 bytes per token; without `context_tokens` the shares are of what is sent now. When the last one is refused, the earlier start comes back and `questionTooLongText` is the error. The button of the context line and "Read them again" only move the start (`changeReadFrom`), under the claim of `changeOpenConversation`. `readFromPos` of an answer is the start it was made with |
| Context use | `contextUse(conversation)` compares `promptTokens` (`usage.prompt_tokens`) plus `tokenCount` of the last answer with `context_tokens` of the defaults. Of an answer with reasoning only the answer's share of the characters counts, because reasoning is not sent back; after `cutOff` `context` everything counts. It is null when the answer has no `promptTokens`, another model gave it, or reading started elsewhere then (`readFromPos`). `renderContextUse` draws the line; a running reply shows the value from its start (`request.contextUse`), and `finishRequest` announces the warning when that reply crossed 80% |
| Text files | `#chat-attach`, a drop on `.chat-main` (`webui.fileChoice.isFileDrag`) and a paste into `#chat-input` call `addFiles(files)`, which empties `#chat-attach-error` once and adds the files one after the other (`addQueue`); Send waits while `waitingFileCount` is not 0, so a file's text cannot miss its message. `addFile` sends a picture to `addAttachment` (next row) while the model reads pictures or its details are on their way. `readDocumentFile` takes a [Word file](#word-files), and refuses a PDF, .doc, .odt or .rtf file, by its name; the limit of 100 KB counts the UTF-8 bytes of the text. Of any other file `readTextFile` reads at most the first 102,400 bytes and decides by content: text has no NUL and passes `TextDecoder('utf-8', {fatal: true})`, which drops a byte order mark. `insertTextFile` puts it in the message box as a code block ([`DESIGN.md`](../DESIGN.md) "Files in a message" has the words) and calls `onInputChange`, which saves the draft as typing does. A file that is not text goes to `addAttachment` when its type is a picture or sound, else it is refused. `conversationSwitchCount` tells that another conversation was opened during the read |
| Pictures and sounds | Offered while `attachments` of `GET /api/chat/defaults/<id>` of the selected model is not empty, checked against its `attachment_limits` ([`DESIGN.md`](../DESIGN.md) "Pictures and sounds in a message" has the parts and words). `addAttachment(file, target)` adds one file: the kind comes from the file's type (`image/`, else `audio/` or `video/`); a picture goes through `webui.imageChoice.readPicture`, `tooManyBytesText` and `tooLargeText` against `attachment_limits.picture` (taker "this program"), `thumbnailUrl` and `fileToSend`; a sound through `webui.soundFile.decode`, `soundFields` with `sound_seconds_max` and `wavBlob`. Uploads run one after the other (`enqueueUpload`, `webui.api.postFile`). A card's state is `reading`, `sending`, `ready`; a card removed while it is read is never uploaded. Cards belong to the open conversation: `dropPendingAttachments` removes them (and deletes their uploads) when another conversation opens, on New chat and when it is deleted; `pagehide` deletes the uploads of cards never sent with `fetch(..., {keepalive: true})`. One function, `attachmentsBlockReason(isSend)`, gives Send's reason (`setDisabledReason(send, 'chat-attachments', ...)`) and, without the cards' part, that of Regenerate, Send again and "Continue the answer" (`refuseResend`); an empty box with cards gets "Type a question about the picture.". A refusal goes to `#chat-attach-error` with `webui.setAlertText`. Remove, deleting a conversation, and the end of an undo (row "Bring it back") call `DELETE /api/uploads/<id>` (errors ignored) through `deleteUpload`, which skips an id that a conversation, an undo or a card in this tab still names (`isUploadUsed`), so each caller drops its own reference first. On 404 `upload_unknown` the attachments named in `error.uploads` get `isGone`; "Add it again" (`target` = `{conversationId, messageId, attachment}`, the file input's `accept` set to that kind, another kind refused) looks the conversation and message up again by id when the upload has arrived (`findCurrent`; gone: the new upload is deleted), replaces `upload`, `name`, `thumbnail` / `seconds` in place, deletes the old id, writes `attachmentsNote` when an answer follows the message, and moves the focus to the message box. After a reply with attachments, `GET /api/jobs` (by `request_id`, asked again while the job still runs, at most 4 times) gives `attachments_encoded` and `attachment_ms` for `attachmentText` ("1 picture read in 10.8 s", the noun from the kinds of the question's attachments), saved into the message found again by id |
| Two tabs | One tab at a time changes the messages of a conversation. `claimConversation(id)` resolves to a release function, or to null when another tab has the claim: a lock `webui.chat.<id>` of `navigator.locks`, or, where the browser has none (plain HTTP), a question on the `BroadcastChannel` `webui.chat.claims` that tabs holding the conversation answer within 250 ms (of two tabs asking at once the lower tab id wins). A closed tab loses its claims. `changeOpenConversation(change)` claims, calls `takeStored` and awaits `change`; Send, Regenerate, Send again, "Continue the answer", `swapUndo` and `dropFromMessage` go through it, and a reply keeps the claim until `finishRequest` has saved. `claimAndRemove` does the same for Delete, `changeLater` for the end of "Add it again" and `attachmentText`. `askAgain` and `sendMessage` ask the memory question (`confirmChatMemory`) before the claim. While the question or a claim is pending, `isBusy` holds back the other actions. `takeStored` keeps the messages here when they equal the stored ones, when this tab is writing them, or when their last save failed (`unsavedIds`), and then takes only the details: the pin, the instructions, the answer format, `readFromMessageId` and a chosen title. Any tab may change details at any time: `saveDetails` writes only the changed fields into the stored conversation, and `saveConversation` takes the stored details before it writes the messages. Messages are never merged by id, which would bring back removed ones |
| Bring it back | `undos` maps a conversation id to `{fromPos, messages, kind, isSwapped}`: what Regenerate (`fromPos` = the answer) or Send again (`fromPos` = the question; a copy of it gets the new text) replaced. It is only in memory, never on the conversation, which is stored whole. During the load the conversation is unchanged, in memory and in `localStorage`: `addReply` calls `cutMessages`, which records the undo, only when `ensureLoaded` says the model is ready, and stores the cut and the empty reply in one write. `swapUndo` exchanges the messages from `fromPos` with it, `renderUndo` draws `#chat-undo`, which is outside `#chat-messages` because the CSS of Regenerate looks for the last message there. `expireUndo` removes the entry first, then deletes the uploads nothing else names; it also keeps an upload that a conversation in `localStorage` names, as after a refused write. When another tab changed the conversation, the uploads of the version before that change are left to that tab, whose own undo may hold them. `pagehide` deletes the uploads only an undo names and empties `undos` |
| Save | `downloadConversation` makes a `text/markdown` Blob from `conversationMarkdown` and saves it with `webui.taskScreen.saveBlob`, read at the click because `taskscreen.js` loads after `chat.js`. The texts are those of `answerText`, unchanged except that `withClosedFence` adds a closing fence the last code block lacks (found with `marked.lexer`), so the next heading is not code. The title, attachment names and errors are plain text: `escapeMarkdown` escapes them. `conversationFileName` replaces characters a file system refuses and direction marks with spaces, cuts to 80 code points, and gives `chat.md` for an empty or Windows reserved name. `renderBusy` sets the button's `hidden` and `disabled` |
| Backup | `saveAllChats` writes `{format: "neural-api-webui-chats", version: 1, saved_ms, note, conversations, drafts: {id: text}}`; the conversations have the stored form without thumbnails, and those a reload would drop are left out. `planRestore` passes each entry of a file through `cleanConversation`, gives its messages new ids (`readFromMessageId` follows) and cuts its title to 80 characters. An entry whose id is free and has the form `newId` makes is added unchanged, with its pin. Any other entry is skipped when a chat here has the same content (`contentKey`: instructions, answer format and messages without ids, thumbnails and `isGone`) and the entry's draft is empty or the same; else it is added with a new id, as a copy with "(copy)" in its title and no pin when its id is taken here. So a second restore adds nothing. The plan is made again after the dialog, because another tab may have changed the chats. `storeBackupChat` does not use `saveConversation`, which could drop thumbnails of other chats when the storage is full; it takes a chat back when its draft was refused |
| Answer format | `answerFormat` of a conversation is a key of `ANSWER_FORMATS`; free text, an old chat and an unknown value have none. `answerChoices` is the text of the choices box as typed, and `answerFields` (`[{name, type, required}]`) the rows of "Fields" as typed; both stay with any format. `cleanAnswerFields` repairs stored rows. `renderAnswerFields` shows a change from another tab at once and never replaces the row with the focus. A name box with the focus keeps its text, and a row removed there stays, until the focus leaves; typing in it saves it again. `readAnswerChoices` trims the lines, drops empty ones and repeats, and checks the server's bounds, as `readAnswerFields` does for the fields (["Chat" in `API.md`](API.md#chat)); `answerFormatBlockReason` blocks Send, Regenerate and Send again. `startReply` takes the format as it is then: `answerFormat` on the answer, `answerFormatFields` on the request, which free text leaves empty. `requestMessages` puts the sentence of `ANSWER_FORMATS`, with the choices or the fields below it, after the last question, in the request only, because the server does not tell the model about the format. `setReasoning` gives such an answer no reasoning fields: the server turns reasoning off, so with `isReasoningOpen` the whole answer would show as reasoning. `answerAsMarkdown` makes the text for the page, Speak and Save: a JSON code block for JSON and Fields, or a choice with its punctuation escaped |
| Saved instructions | One `localStorage` key each, `webui.chat.instructions.v1.<id>` = `{id, name, text, updatedMs}`, read into `savedInstructions` before the chats. `cleanInstructions` ignores a bad item and leaves it stored. `tryStoreMakingRoom` saves them and the conversations: a full storage gives up picture thumbnails first. Another tab's change updates the menu, never an open name row, and the box only as "Default instructions" says. `setInstructions(text)` gives the open conversation what the user typed or put there with Use. "Reset chat storage" keeps them and the default; the backup leaves them out |
| Default instructions | `webui.chat.instructionsDefault.v1` holds the id (a JSON string) of the saved instructions new chats start with; an id without an item counts as none. `createConversation` copies the text and sets `hasDefaultInstructions`; `setInstructions` and `branchConversation` remove the flag. `hasContent` ignores the instructions of a conversation with the flag, so an untouched new chat is empty: New chat stays in it and a reload drops it. `applyDefaultInstructions` gives the default to the open conversation when it is empty, or to the box when none is open: on New chat, and when the default or its text changes here or in another tab. It leaves a conversation alone whose stored version has content: another tab filled it and the `storage` event is still on the way |
| Settings | `localStorage` key `webui.chat.settings.v1`; only the values the user chose are sent (`temperature` from Creativity, `max_tokens`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`). The engine uses one sampler, top-k before top-p before min-p: filling one of the three boxes empties the other two, and the request sends those two as 0. Placeholders show `GET /api/chat/defaults/<id>` of the chosen model |
| Rendering | `answerMarkdown.parse` (a private `marked.Marked`: a single line break is a new line, a raw tag shows as text, except `<br>` and closed pairs of `<sub>`, `<sup>`, `<b>`, `<i>` and `<kbd>` without attributes), then each image is replaced by its alternative text in an inert `<template>`, so no image is requested, then `DOMPurify.sanitize` (forms, styles, embedded media, `id`, `name` and `data-*` attributes removed), then every `class` is removed except `language-*` on `<code>`, then each `<pre>` becomes a `tpl-code-block` highlighted with highlight.js when the language is known (the common build plus Delphi/Pascal). Clicks act only on `button[data-action]`, so reply text cannot trigger an action. Only the streaming message is redrawn, at most every 80 ms; a finished reply updates only its own element and a failed one is announced once through `#job-announcer`. Reasoning: see `GET /api/chat/defaults/<id>` in [`API.md`](API.md#chat) and the next row |
| Formulas | `client/js/math-text.js` (`webui.mathText`). `markedExtension` puts each formula, with its delimiters, into a `<span class="chat-math">`; `fill` draws the spans with KaTeX as MathML after `DOMPurify.sanitize` and after the classes are removed. `\( … \)` is inline; `\[ … \]` and `$$ … $$` are display formulas; none may hold a blank line. `$ … $` is inline on one line, without a space inside next to the marks and without a letter or digit directly outside them, and holds one of `\ ^ _ = + { } < >` or is a plain formula such as `f(x)`, `n-1` or `2n` (`PLAIN_FORMULA`: no word of three letters, a space only next to an operator, brackets in order), so prices and shell variables stay text. Its `emStrong` hides the formulas from marked's search for the end of an emphasis. A refused formula, or one over 5,000 characters, keeps its source. The last 200 drawn formulas are kept, because a streaming message is redrawn often. An answer with the format `choices` is rendered without formulas (`withoutMath` of `renderMarkdown` and `safeHtml`): `answerAsMarkdown` escapes "(a)" to `\(a\)` |
| Speak | `plainAnswerText(message)` parses the `answerText` with `safeHtml`, the parse and sanitize step of `renderMarkdown` (images as their alternative text), and `plainText` walks the result in an inert `<template>`: one line per block, ordered items with their numbers, the cells of a table row joined with ", ", links as their text, formulas as their LaTeX, code unchanged. The text goes to `webui.speakScreen.takeText` |
| Tables of an answer | `updateMessageElement` puts a `tpl-chat-table-actions` after each table once the answer is `done` or `stopped`, once per rendering and also when only the state changed; not inside the table, which scrolls sideways and would cut off the menu. `renderMarkdown` does not add them, because Coder shares it. On a press `answerTableRows` parses the answer again (`answerContent`, as for Speak), because the drawn formulas are MathML, and takes `plainText` of each cell, with `^` before a `<sup>`: `webui.csvFile.textCell` for the heading, `webui.csvTable.fileCellMaker` for the rows. Those modules load after `chat.js`, so only a press uses them. `answerTableName` is the title as a file name, with " table 2" when the answer has several tables |
| Text from another screen | `webui.chatScreen.startWithText(text)` asks when there are cards or files being read, drops them, calls `startNewConversation` and fills the message box as typing does. It needs no chat model and may run while a reply streams. When the saved chats could not be read it only opens Chat, which shows that error |
| Picture from another screen | `webui.chatScreen.startWithPicture(url, name)` asks and starts the new chat as `startWithText` does, fetches the picture, then waits for the defaults of the selected model (`waitForDefaults`; a failed request is sent once more), then adds it with `addFiles`, so a refusal is the one for a chosen file. Send waits meanwhile. A picture that arrives after another conversation was opened is not added |
| Thinking block | One splitter, `splitReasoning(message)`, for two mark pairs. The reply's `reasoningMarks` (from `reasoning_marks` of the defaults when it started: Gemma 4's `<|channel>` / `<channel|>`, special tokens the model cannot write as text) go through `splitModelMarks`: every block between the marks is reasoning (the channel word "thought" after the start mark dropped; the blocks joined by a blank line), the rest the answer, as `Gemma4StripThinking` cuts them; no code-block rule. `<think>` / `</think>` for a reply with `hasReasoning`: the start mark optional, the first end mark outside a fenced code block ends the one block. Without an end mark, a reply with `isReasoningOpen` is all reasoning and its answer is empty; but a code block left open in the reasoning must not hide the answer, so `reasoningClosePos` also takes an end mark inside a code block once the reply has ended (`isReasoningOpen` or a start mark): the last one of a `done` reply without `cutOff`, the last one alone on its line of a stopped, failed or cut-off reply. Without `isReasoningOpen` and a start mark, such a text is the answer. It works on the whole text so far, so a mark cut between two chunks is found once its second part arrives; meanwhile a streaming tail that is a beginning of a mark is not shown. When the defaults had not arrived at Send, `readMissingDefaults` takes those that arrived during the load or asks for them once more after it; Stop ends that wait, and a failure leaves the reply without marks |
| Focus | After Send, Stop and the end of a reply, focus returns to `#chat-input` unless it is in the settings panel or the conversation sidebar |
| Search | `renderConversationList` applies `#chat-search` with `webui.searchWords` and `webui.matchesWords` to the title and the `answerText` of every message, so each change to the list filters again, and the groups stay; a rename in progress holds the list still until it ends. `foundMessage` picks the message for a row's second line, and again at the press; `fillExcerpt` writes the line from the `answerText`, Markdown marks included, as text nodes and `<mark>`. `selectConversation(id, message)` opens the chat at a message with `showFoundMessage`; on a phone that waits for `hidden.bs.offcanvas`, when Bootstrap has given the focus back to `#chat-sidebar-open`. The search text is not stored. New chat, "Continue in a new chat", restoring chats, and deleting the last conversation, empty it |
| Several conversations | `wireSelection` puts `tpl-recent-selection` above the list. `selectedIds` holds the ticks by id, not stored; each `renderConversationList` drops those of conversations that are gone or being answered (`dropLostTicks`), while a tick redraws only the bar (`renderSelectionBar`). The bar and a row's Delete share `askToDelete(conversations)`, whose open question `isAskingToDelete` marks, and `claimAndRemove(ids)`, which leaves out the conversations another tab has. Its `removeConversations(ids)` looks the ids up again, since another tab may have replaced a conversation meanwhile, and takes all of them out of the list and the storage before it deletes uploads, which they may share. A late event of another tab's write to a conversation deleted here changes nothing, since `takeStored` reads the storage. The count's words come from `webui.taskScreen.selectionCountText` |
| Keys | Enter sends, Shift+Enter starts a new line (the box's placeholder says so); in a message being edited Ctrl+Enter sends it again and Escape leaves it as it was. `/` focuses the conversation search while it shows; Escape there empties it, and closes the list on a phone only when the box is already empty |

## Coder

`client/js/coder.js` (loaded after `chat.js`, whose `webui.renderMarkdown` it
uses) runs the Coder screen on the routes of [`API.md`](API.md#coder):

| Part | Does |
| --- | --- |
| Polling | `GET /api/coder?after=N` every 0.5 s during a turn, else every 3 s, only while the screen and the page are shown. Events are applied in the order of their numbers, each once. Another `session` (New task, a restarted program) and the `dropped` event empty the transcript, which is then built from the events kept; a reload and a second tab build it the same way. 409 `coder_off` sets the screen state `unusable`, which shows `#coder-off` |
| Replies | `splitReply` leaves out the tagged blocks that a card or the answer shows, compared by their content (`replaceinfile` blocks by their order); a block that nothing showed stays in the text. The line `<previous_reply_is_final_answer/>` is never shown, and the reply it confirms appears only as the answer. A leading `<think>` section goes into the Reasoning block of Chat |
| Cards | One `tpl-coder-card` per command block and file, `data-state` `waiting`, `running`, `done`, `failed` or `rejected`. The card of `replaceinfile` has one `.coder-line` per line, `.coder-line-removed` or `.coder-line-added` in colour; when there was no approval, the lines come from the reply. An output of more than 8 lines shows its last 4 below "Show all N lines". Below the output, one line of text names each picture of `pictures` with its original size and the size sent; the page never loads the picture |
| Comparison | `addApproval` calls `showTarget` when `approval` of the snapshot has the id of the event, so only a file that waits when its card is drawn gets it, also after a reload. Only a `savetofile` has a comparison: the card of a `replaceinfile` shows its changed lines itself. `compareLines(oldText, newText)` leaves out the common start and end and aligns the rest by the longest common subsequence; above `DIFF_CELLS_MAX` (old times new lines) all old lines come before the new ones, and the card says so. It splits at line feeds only, so a change of line ends shows. `comparisonRow` also marks tabs (an arrow) and blanks at the end of a changed line. The card keeps the comparison after the answer until the transcript is built again |
| Approval | The two buttons of a card send the `approval` id that the card was drawn with, so a click cannot answer another request (409 `approval_stale`). The approve button never takes the focus by itself, does nothing in the first 0.5 s of its card (a double click on the card before) and has no key of its own. "Changes", "Whole file" and "Show N unchanged lines" send nothing. A waiting card taller than the screen is scrolled to its first line |
| Undo | `bindUndo` keeps the card of each saved file in `savedCards` under its approval id. "Undo this save" shows while `undo_ids` of the snapshot holds the id and is disabled during a turn. The `undone` event writes the outcome on the card, so a reload shows it too; a refusal or an `undo_problem` also shows on the card, not in `#coder-error` |
| Untrusted text | `setMarkedText` inserts tasks, replies, commands, files, paths, outputs and errors as text nodes, with the characters of `NextDisplayEscape` (`neuralcoder/nctext.pas`) as escapes in `.coder-mark`. In the content, the path and the picture lines of a card also blanks other than the space, variation selectors and other characters without a shape, and its right-to-left letters stay in the order of the text. Only the final answer goes through `webui.renderMarkdown`; its Copy gives the text with the escapes |
| Model | `#coder-checkpoint-choice` is a copy of Chat's choice (`attachChoice('chat')`): Chat, the Coder, Sort Texts and Make a Table from Texts use the same model. During a turn it shows the model at work and is disabled |
| Task box | Enter sends, Shift+Enter starts a new line. During a turn nothing is sent and the text stays |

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
Synth Sound, Image, Image Enlarge, Cut Out, Colorize, Blur Background, Moving 3D Photo, Find Objects, Erase, Describe Pictures, Transcribe, Translate, Make an Animated GIF, Check a Sound, Set the loudness, Cut a Sound, Reduce Background Noise, Add Echo or Room Sound and Put Music behind a Voice screens. Element ids follow
[`DESIGN.md`](../DESIGN.md) with the screen prefix (`speak-form`, `speak-submit`,
`speak-stop`, `speak-progress`, `speak-phase-log`, `speak-phase-details`,
`speak-progress-text`, `-eta`, `-bar`, `speak-error`, `-title`, `-text`,
`speak-result-empty`, `speak-result-clip`, `speak-recent`, `speak-clip-list`).

| `config` key | Holds |
| --- | --- |
| `screen`, `task`, `kind`, `endpoint` | Id prefix, catalogue task, output kind, POST address (`speak`, `speech`, `speech`, `/api/speech`). `endpoint` may be a function of the body (Image uses `/api/image-edit` for a body with `upload` or `output` and no `strength`). With `task` null (Synth Sound), the form skips the model and memory checks and omits `model` from the render request. |
| `readForm()`, `writeForm(values)`, `validate(values)` | The form as a plain object; set it back (remembered values, Reuse settings); the reason sentence that blocks submit, or `''` |
| `requestBody(values)` | The POST body or a promise of it. Image Enlarge uploads the image first and shows any rejection in the error area. For tasks that use a model, the component adds the selected checkpoint id as `model`. |
| Optional: `formFocus()` | The form's element for the focus after Stop, a failure or a delete when the form has no text box (Image Enlarge: "Choose an image" or "Choose another image") |
| Optional: `sendTimeoutMs` | How long the POST may take, for a large body (Make an Animated GIF); 10 s without it |
| `renderResult(output, isNew)`, `renderItem(output)` | Fill the result area; return one list element. In the element the component wires `data-action="delete"`, `reuse-settings`, `open` (shows it in the result area), `play` (with `playerId`) and `download` (an `<a>`: `href`, `download`), each when present |
| Optional: `playerId` | The `<audio>` element on Speak, Music, Synth Sound or Set the loudness. The component sets its source to the current output, plays a row's clip on `data-action="play"` and clears a deleted source. |
| Optional: `isNewResultSilent` | A new result does not start to play in `playerId` (Set the loudness) |
| Optional: `compareClips` | Music and Synth Sound use `tpl-clip-comparison` and the row's `data-action="compare"` with the result player. Both pause playback on leaving the screen and only autoplay a new result on the visible screen. |
| Optional: `seedLineId`, `useSeed(seed)` | The result's seed line (`music-result-seed`, `image-result-seed`): the component shows it with "Seed 123456" in its `data-field="seed"` part when the output's `info.seed` is a whole number, else hides it; its `data-action="use-seed"` button calls `useSeed(seed)` (the screen sets its seed control to Fixed with that number and returns the element to focus), then saves and checks the form |
| `fileName(output)` | The name of a saved file (`speech-<id>.wav`), its base through `webui.taskScreen.savedBase` |
| Optional: `saveFile(output)` | Saves a result chosen in [Results](#results) in place of the output's own file (Describe Pictures: the text) |
| Optional: `nameLineId` | The line that shows the user's name above the text or description (Speak, Music, Image, Translate); the component fills or hides it |
| Optional: `hasMp3` | Save as MP3 (Speak, Music, Synth Sound, Set the loudness, Cut a Sound, Reduce Background Noise, Add Echo or Room Sound and Put Music behind a Voice): `#<screen>-save-mp3` in the result panel and the `data-action="save-mp3"` button of each row. A press sends `POST /api/outputs/<kind>/<id>/mp3` (timeout 330 s; the server's limit is 300 s), then saves the answer's `url` through a temporary `<a download>` named `fileName(output)` with `.mp3` (no blob URL). `mp3MakingIds` keeps every button of that output disabled with "Making the MP3…" until the answer; a failure goes to `#<screen>-mp3-error` with `webui.setAlertText`, naming its clip ("Save as MP3 of "Hello. This clip…": ..."), and is cleared when another clip is shown; the focus goes back to the pressed button, or to that clip's row button when a list reload replaced the row. `ffmpeg.mp3_unavailable_text` of `GET /api/system` (`webui.onSystem`) disables the buttons through `webui.setDisabledReason` (key `ffmpeg`), its sentence in `#<screen>-mp3-reason`; a row's button also carries it as its `title` |
| `submitLabel`, `failureTitle`, `deleteTitle`, `deleteText(output)`, `keptNoun` | Words: the submit button's label, the error title ("The clip was not made."), the confirm dialog, the plural of the results in the note under the list ("clips": "The server holds up to 200 clips and deletes the oldest automatically. Clips marked Keep stay (3 of at most 100)."). `submitLabel`, `failureTitle` and `doneAnnouncement` may be functions of the job (null before there is one), `deleteTitle` of the output: Image words an edit's job and an edited image apart |
| Optional: `phaseRules` (an array, or a function of the job), `progressText(job)`, `stoppingText`, `renderProgress(job)` | Screen phase rules; the step wording ("Speaking part 2 of 3"); the text after Stop ("Stopping…"); a replacement for the whole progress rendering |
| Optional: `settingsFromOutput(output)` | Returns the values for Reuse settings. Music and Image use the checkpoint and resolved seed alongside the form values; Speak selects the checkpoint and returns the text and speed (see [Speak](#speak)). Without this function, the component uses `output.settings`. |
| Optional: `reuseFocus()` | The element Reuse settings focuses (Synth Sound: the sound picker); default the form's first field |
| Optional: `hideReuseNote()`, `pictureChoice` | With `hideReuseNote` (Speak, Music, Image) the component offers Undo after Reuse settings; Undo calls it to drop the note of the reuse. `pictureChoice`: the picture choice Undo also puts back (Image) |
| Optional: `resultActionIds: {reuse, remove}` | IDs of the result panel buttons that act on the current output. Speak, Music and Synth Sound set both keys. The component puts Rename (`#<screen>-rename`) and Keep (`#<screen>-keep`) before the `remove` button and sets the Save link `#<screen>-download` for each output. |
| Optional: `onStarted(body, job)`, `onRefused(body, error)` | Called with the body the server accepted and its job, once the job started (the video modes mark their upload as taken), or with the body and the `webui.ApiError` of a start that failed (they delete an upload sent again for it). A sentence `onRefused` returns shows instead of the error's message |
| Optional: `onSendingEnd()` | Called once at the end of every submit, when `isSending()` is false again: after `onStarted` or `onRefused`, and also when no body could be made |
| Optional: `onDone(job)` | Called when a followed job ends with an output, before the result shows |
| Optional: `batchBodies(body)`, `batchPartName`, `showsFirstOfBatch` | Several jobs from one submit (Speak, Music, Image, Image Enlarge, Cut Out, Colorize, Blur Background, Find Objects, Describe Pictures and Transcribe): the bodies to send, made once from the form's body (one body: a normal submit); the word in "Image 2 of 4 · Step 12 of 25", or a function that gives it when a run starts (Transcribe: "Text" for a list of files, "Section" for one recording); true to show the first output at the end (Speak, Transcribe), not the last. See "Several jobs from one submit" below. Image Enlarge, Cut Out, Colorize, Blur Background, Find Objects, Erase, Describe Pictures and Transcribe return entries `{name, makeBody(), onEnd(error or null), onStopped(), followers(), onUnsent()}` instead (a named run; the last two are optional) |
| Optional: `batchSendingText` | Instead of "Sending the image" while no job of a named run is left to follow (Transcribe: "Sending the sound") |
| `isRefusalForAll(error)`, with entries from `batchBodies` | Whether every later entry would get the same refusal, or the program does not answer: the sending ends |
| Optional: `unsentText(unsentCount, unsentNames, partName)`, with entries from `batchBodies` | The sentence after a reload that lost entries not yet sent, instead of "Choose them again." (Transcribe) |
| Optional: `onBatchEnd(outputIds)` | Called when all jobs of one submit ended, before the result shows, with the ids of the outputs still listed, in order. With it, several outputs do not play while another screen is open (Speak) |
| Optional: `resultName(output)`, `thumbnailUrl(output)` | The title and the picture of a result in Recent results on [Home](#home) and in [Results](#results). The title goes through `webui.taskScreen.shownName`. Without them: the user's name, else the clip's text or description, and no picture |
| Optional: `keptNote` | The last sentences of the note under the list (Transcribe: "Each section of a long recording counts as one text. The sound files are not kept.") |
| Optional: `fullTexts` | `webui.transcriptTexts` (Transcribe): its `load(outputs)` runs at each change of the search and each drawing of the list while the search has words, its `hintText(outputs)` is the line under the search box |
| Optional: `renderSearchedRow(row, output, words)` | Called for each row that shows after a change of the search or the list, with `words` empty without a search (Transcribe puts the excerpt in place of the preview) |
| Optional: `onDelete(output)`, `doneAnnouncement`, `deletedAnnouncement`, `deleteFailureTitle` (stands before the server's reason in the alert line of a failed single delete), `resultBodyId`, `recentId`, `recentListId`, `focusAfterDoneId` | Called after each delete (Speak empties the player when it holds that clip); announcements; ids that differ from the clip layout (Image: `image-result-figure`, `image-recent`, `image-gallery`, `image-result-image`) |

`createTaskScreen` returns `{validate, rememberForm, wasFormRestored() (saved values were found), showError(title, text),
sendBody(body, isWithoutModel), showResult(output, isNew, seekTime), applySettings(values), reuseSettings(output), forgetReuse(),
deleteOutput(output, button, errorLine), refreshRecent(showMore), replaceOutputs(changed) (as in `resultLists` below), currentOutput(), outputs(), findOutput(id), maxKeptByUser(),
shownIds() (the rows a search leaves visible, and the result shown large), isBusy(), isBatchRunning(), isBatchPosting()}` (the last two: a named run, below, exists, or still sends). `sendBody` starts a job with that body, or with the one that a function in its place returns or promises (called after the
question about memory, so an upload can wait for it), not from the form (Enlarge again); a job the screen shows gives way to the new one, and its result is
listed when it ends.

Each screen, and each [kept table](#kept-tables), also adds `{kind, outputs(), firstRead, resultName(output), thumbnailUrl(output),
fileName(output), saveFile (null without it), deletionQuestion(output), requestDeletion(output), requestKeep(outputId, isKept),
forgetOutputs(deleted), replaceOutputs(changed)}`
to `webui.taskScreen.resultLists`; the promise `firstRead` ends with the first
request of the list, also a failed one. The two requests change no list:
`forgetOutputs` takes deleted outputs out of the screen's list, player and
result area, `replaceOutputs` puts in changed outputs (those `requestKeep` or the server's answer gave), and
both read the list again. `webui:outputs` fires on `document`
(`detail`: `{kind}`) each time a screen has drawn its recent list.

Several jobs from one submit (`batchBodies` returned more than one body): the
component posts them one after another and follows each accepted job in order.
An output goes to the recent list at once; the result area, the announcement
and the focus wait for the last job. A refusal after the first job ends the
sending and keeps the accepted jobs. The sentence at the end is made from
`keptNoun` ("4 clips are ready.", "2 of 4 clips were made.", "None of the 4
clips was made."); the first error shows under it. An output deleted during the
run counts as made, and the first or last one still listed shows. After Stop the
output shows without playing. With A/B open, the output shown at the end becomes B.
Stop ends the sending, cancels the waiting jobs,
the newest first, then the running one, and cancels a job the server accepts
after Stop. A cancel that fails ends the cancelling; its reason shows under Stop of the
running job, and Stop can be pressed again. For a job accepted after Stop it is only announced.
Stopping one job from Activity ends only that job. `sessionStorage`
(`webui.taskscreen.<screen>.batch.v1`) keeps the batch with the server's
`started_ms`, so a reload goes on with it; another run of the server drops it.
A batch ends only after the recent list was read or a request of it failed.
On a screen without `onBatchEnd` (all but Speak) the run gives one notification: its jobs are
polled while the page is hidden too, `runJobIds` leaves them out of the notifications
of single jobs, and `endBatch` calls `webui.jobNotices.notify`, unless the user pressed
Stop. In a hidden page the last clip of Music shows without playing. With `onBatchEnd`
(Speak) a hidden page waits, so that no sound starts there, and each job notifies.
A closed tab loses the batch: its jobs run on, and Activity can stop them.

A named run (`batchBodies` returned entries; the first belongs to the body already made):
`postEntry` awaits each `makeBody()` at its turn, adds the first body's `model` and posts
it; an upload no job took is deleted. `onEnd(null)` tells that the entry's job was accepted,
`onStopped()` that this job was stopped or lost in a restart of the program (`entriesByJob`).
A refusal calls `onEnd(error)`, is noted in `batch.failures` and the sending goes on, unless
`isRefusalForAll(error)`. `batch.entryPositions` gives the entry of each accepted job, for
the count in the progress text and the name of a failed job; `batchEndError` words the
failures. While no job is left to follow, `showBatchSending` shows "Image 4 of 11 ·
Sending the image". The record is stored from the first job on. The page asks before it closes
while the run still sends; after a reload the entries not sent are lost, and the end says so.

A named run can grow: right after `onEnd(null)` the component asks the entry's `followers()`
once for more entries (one file that needs several jobs), puts them right behind it and raises
`batch.names` and `batch.wantedCount`, so "Image 3 of 8" becomes "Image 3 of 11".
`followers()` must not throw. A follower that was not sent, because the run was stopped or a
refusal ended the sending, gets `onStopped()` too. Every entry without a job at the end of the sending
gets the optional `onUnsent()`.

A result named by the address (`#image/<id>`): the component reads the address
at creation, on `webui:route` and on a press of an Activity link to the address
already open, and shows that result without playing it and scrolls it into
view. While the address names a result, list requests ask for 200 and the list
reaches down to it. `#<screen>-link-notice`, above the result panel, says "This
result is no longer on the server." only after such a reply without it; a
failed request says nothing. Another result in the result area (a row, a new
job, the user's Delete) or a submit puts the screen's own address back with
`history.replaceState`, so the same link works again. An address without an id
leaves the shown result alone.

What it does: remembers the form in `localStorage` (`webui.taskscreen.<screen>.form.v1`)
and restores it, but for a text of more than 50,000 characters, which would take the room of Chat's conversations; validates on every input through
`webui.setDisabledReason(submit, 'form', ...)` (no sentence of its own while
the checkpoint panel shows one); Ctrl+Enter submits; posts, then follows the
job with `webui.watchJob` (`GET /api/jobs/<id>` every 300 ms, paused while the
page is hidden except in a run with one notification; lost contact keeps the job and polls again, only a real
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
and Stop stays disabled. When the server does not take the Stop, the progress goes
on, Stop works again and `#<screen>-stop-error` (`role="alert"`, made by the task screen
after the Stop button) says "The task was not stopped. <reason>" until the next Stop,
`cancel_requested` or the end; the failure of a job no longer shown is ignored. At the end: `ready` with the new output (and
`renderResult(output, true)`), `failed` with the job's error sentence, or
`ready` after a cancel; one announcement (the screen's own; `webui.jobs.follow`
keeps the Activity panel quiet). Then it follows the next running job of its kind,
if any. A request the server refuses, or a lost connection, shows the
server's sentence in the error area. On a phone (below 768 px) it scrolls
`#<screen>-progress` into view after submit (smoothly unless the system asks
for reduced motion). Focus: Stop after a submit from
the form; after the job the player (`focusAfterDoneId`), or Speak after Stop
or a failure, unless the user is in the recent list or its search box; after a delete the next visible row (else the previous one, else
the search box during a search, else the text box). After a reload (or in another tab) it finds the running job of its
kind in `webui.jobs` and follows it; a job of its kind that another tab
finished reloads the list. The recent list is `GET /api/outputs/<kind>`, 20 at
a time: "Show more" (`#<screen>-recent-more`) loads the next 20 until every
kept output is listed; `#<screen>-recent-note` holds the note made from `keptNoun` and `keptNote`.
Delete asks through `webui.confirm`. `reuseSettings` passes the output's
settings to `applySettings`, which writes, saves and validates the form,
then focuses `reuseFocus()` or the first editable field.

**Undo of Reuse settings.** `reuseSettings` keeps the earlier form values, model
id and picture (`currentForm`) in `formBeforeReuse` and shows `tpl-reuse-undo`
after `#<screen>-reuse-note` when one of them changed. A second reuse of the same
result keeps the first copy. There is no Undo while the earlier model's details
or the earlier picture are still on their way from the server. `onFormChange`,
`submit` and `forgetReuse()` (Image: another picture) end it.
`undoReuse` writes the form twice: first so that nothing of the reuse waits for
model details, then after `checkpoints.select`, because the reused model's limits
may have cut a value. When the earlier model is no longer on the server, the
chosen model stays.

**Search in the recent list.** `wireSearch` puts a clone of
`tpl-recent-search` beside the section's `.recent-heading` and builds its
label from that heading ("Search recent clips"). `applySearch`, which ends every
`renderRecent`, sets `hidden` on the rows that do not match and keeps them in
the list, since the clip comparison reads its labels from them. A row matches
when every word (`webui.searchWords`, `webui.matchesWords`) is in its
`data-field` texts or in `outputSearchText(output)`: the user's name, text, description, title,
sound, file name, text of a transcript, model and "Seed <info.seed>".
The first word sends one request with `limit=200`, which replaces a pending
Show more; further typing only filters, and every refresh during the search
reads 200 too. When that request fails, the status line says how many results
were searched until a refresh succeeds. A list without outputs empties the
search. The search text is not stored.

"Kept only" (`isKeptOnly`) hides the rows without `kept_by_user` in the same
way and reads 200 too; `isFiltering()` is true while the words or "Kept only"
hide rows.

**Keep.** `setKept(outputId, errorLine)` posts `/api/outputs/<kind>/<id>/keep`,
puts the item of the reply in `outputs`, renders the list and calls
`refreshRecent`, so an older list reply still on its way cannot undo the mark and
the other sections of a recording show it too.
`keepSendingIds` ignores a second press until the answer. A failure goes to
`errorLine`, not to `showError`, which would set the screen to `failed` during
a job; a 404 also reads the list again, and the focus goes to the next row. `addOutput` prefers the item already
listed, since a job's `result.output` has no mark.
A saved name or description can turn Keep on. `takeEditReply(reply, subject)` puts in the item of the reply and returns the sentence
to announce then (`webui.taskScreen.newlyKeptText`); with `keep_limit_reached` it shows `webui.taskScreen.keepLimitText` in
`#<screen>-keep-error`, or above the list when another result shows, until Keep is pressed. A click on Keep sets what the
button offered when the pointer went down, because leaving the text box of Describe saves a changed description first.

**Rename.** `webui.taskScreen.createNameForm` clones `tpl-result-rename` and `tpl-result-rename-form` and
runs them with `webui.wireNameBox`. It and the requests `.requestKeep(kind, id, isKept)`, `.requestName(kind, id, name)` (it promises the whole reply) and
`.requestDeletion(kind, output)` also serve the [kept tables](#kept-tables). `saveName(outputId, name)` posts
`/api/outputs/<kind>/<id>/name` for the id the form was opened with, then does as
`setKept` does, so the other sections of a recording follow. The server checks the
name; the box sets no `maxlength`, which would count an emoji as two. A name with only
spaces or invisible characters is sent as an empty one, since it would look blank. `showResult` of
another result closes the form (`end()`) and puts the focus on
`#<screen>-result`, not on a button that the next key would press.
Every title and file name takes the name from two helpers of `webui.taskScreen`:
`.shownName(output, automaticName)` ("Interview Ana, section 2 of 3") and
`.savedBase(output, automaticBase, isWhole)`, the same as a file name without
extension: `\ / : * ? " < > |` and control characters become "-", dots and spaces at the
end go, `isWhole` leaves the section out. Never use `baseName` on a user's name: "v1.2"
would become "v1". `.namedDetail(output, replacedText, detail)` puts the prompt or file
name that the user's name replaced in front of the details.

**Select several results.** `wireSelection` puts `tpl-recent-selection` above
the list. `selectedIds` holds the ticks, which are not stored; `renderSelection`,
which ends every `applySearch`, draws the bar and adds or removes the
checkboxes. `renderRecent` drops the ticks of results the list no longer has,
and `refreshRecent` keeps ticked rows listed as it does for `pair`.
`deleteSelected` takes the ticked results at the press and sends one DELETE at
a time (`selectionRun`); a connection error ends the run, any other failure
does not. `requestDeletion` (a 404 counts as deleted) and `forgetOutput` serve
this and the single delete. Any failure other than a 404 keeps the row; the
single delete writes `deleteFailureTitle` and the reason to the `errorLine`
next to the pressed button, as `setKept` does, or above the list when the
result panel shows another result by then. `saveSelected` presses the Save link of each ticked
row, one every `SAVE_INTERVAL_MS`; `saveLinkOf` finds none in a row that offers
no file. `selectionRun` and `isAskingToDelete` keep the two from running at
once. The failure text stays in the bar, not in
`showError`, for the same reason as Keep.

**Clip comparison.** `pair` holds two output ids. `selectSide` updates
`currentId` and the player through `showResult`, so all result actions
follow the selected clip. Switching after playback ends starts the new
clip from the beginning. Otherwise, on `loadedmetadata` the player seeks
to the old position if the new clip lasts at least one second and extends
past it.
Finishing a job keeps A and selects the new clip as B. During comparison,
`refreshRecent` requests up to 200 rows and displays enough to include
both clips. It ignores superseded responses and combines overlapping
refresh and Show more requests. It draws the shown result again when its `url`
changed, as a correction of a transcript does, or its `name_by_user`. If one clip disappears, the player
keeps the other and exits comparison.

`webui.taskScreen.audioClipRow(output, {excerpt, detail, duration})`,
`.clipDuration(seconds, withMilliseconds)`, `.excerpt(text, maxChars)`
(one line, at most 80 characters with "…") and `.playQuietly(player)` (a
refused autoplay is ignored) serve Speak, Music and Synth Sound.
`clipDuration` uses clock time ("0:06", at least 0:01) by default.
Synth Sound passes `true` for millisecond precision ("32 ms", "1.235 s").
`.outputSource(output)` (`settings.source`, `{}` without one), `.recordingOf(output)` (`settings.recording`),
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
`webui.taskScreen.countChoice(prefix, noun)` serves the radio buttons
`#<prefix>-count` (1, 2 or 4) of Music and Image. It returns `{count(),
write(count)` (ignores a number not offered), `seedReason(values, limits)`
("For 4 clips, the seed under Advanced can be at most ...", or `''`) and
`bodies(body)}` (one body per result, a fixed seed counting up), which serves
`batchBodies`.

```js
var musicScreen = webui.createTaskScreen({
  screen: 'music', task: 'music', kind: 'music', endpoint: '/api/music',
  submitLabel: 'Generate', failureTitle: 'The music was not made.',
  deleteTitle: 'Delete this clip?', deleteText: function (output) { ... },
  keptNoun: 'music clips',
  fileName: function (output) { return webui.taskScreen.savedBase(output, 'music-' + output.id) + '.wav'; },
  readForm: ..., writeForm: ..., validate: ..., requestBody: ...,
  progressText: function (job) { return job.state === 'running' ? job.detail || '' : ''; },
  batchBodies: clipCount.bodies, batchPartName: 'Clip',
  playerId: 'music-player', compareClips: true, settingsFromOutput: settingsFromOutput,
  resultActionIds: { reuse: 'music-reuse', remove: 'music-delete' },
  renderResult: function (output) { /* the caption; the component fills the player */ },
  renderItem: function (output) {
    var prompt = webui.taskScreen.excerpt(output.settings.prompt);
    return webui.taskScreen.audioClipRow(output, {excerpt: webui.taskScreen.shownName(output, prompt),
      detail: webui.taskScreen.namedDetail(output, prompt, output.checkpoint.name), duration: webui.taskScreen.clipDuration(output.info.duration_seconds)});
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

## Agent prompts and replies

`client/js/agent.js` supplies `webui.createAgentExchange(onReply, currentKey)` for the
three [audio workflows](../README.md#ask-an-ai-agent). It clones
`tpl-agent-exchange`, fills the read-only preview through `setPrompt` and
selects the prompt for manual copying if the browser blocks Copy prompt.

Music and Synth Sound call `webui.openAgentDialog(opener, options)`.
`options.prompt` builds the preview as the user types. `options.review`
returns `{error}` or `{current, proposed, settings}`. Only explicit
acceptance calls `applySettings`. Closing the dialog drops the reply.
Music uses copy and paste only. Synth Sound sets `options.localChat` to
true. [Studio](#synth-music) calls `setLocalEnabled` in its own panel.

`localChoice` prefers the Chat model in memory, then
`webui.checkpoints.selected('chat')` on disk. **Load and ask** refreshes
the list and checks the choice and warning again before calling
`webui.localChat.load` in `chat.js` (`POST /api/chat/load`). If the
completion returns `chat_model_not_loaded`, the panel refreshes the model
state and offers an explicit reload if the same model needs new settings.

`webui.localChat.ask` reads the model defaults and sends the preview as
one user message to `POST /v1/chat/completions` with `require_loaded: true`,
`stream: false` and a fresh `request_id`. It uses the model's sampling
defaults and leaves Chat's conversation, settings and active request alone.
`splitReasoning` removes thinking blocks. Only a nonempty answer with
`finish_reason: "stop"` fills the empty reply field and triggers its
normal `input` handler. The panel reports empty or unfinished answers
and suggests a shorter prompt for `context_length_exceeded` or
`request_too_large`.

The exchange aborts the request when the user presses **Stop**, edits the
reply, changes the preview, closes the panel or leaves the screen.
During completion, `chat.js` also sends the request id to
`POST /api/chat/stop`. During loading, it stops waiting and leaves the
shared load job running. The exchange ignores late answers if the preview
or the optional `currentKey()` changed.

## Speak

Speak (`client/js/speak.js`): the voice list comes from the `webui:checkpoint`
event's entry (`voices` of its details; the default voice first; once the model is on disk
only the voices whose file is on disk; a remembered voice that is not in that
list gives way to the default voice, and the stored form is corrected), the
slider range, the default speed and the text limit come from the entry's
`limits` and `defaults`, the speed shows as "1.3×" (`speedText`, also in the result and the rows), the newest clip plays once
when it is made, a row's play button shows that clip in the result area and
plays it, the saved file's name is `speech-<id>.wav`, and a row shows the
excerpt, the voice name, the speed when it is not 1, and the duration. `#speak-result-note` ("Some
words could not be spoken and were skipped.") shows when the clip's
`info` reports `truncated`, `skipped_symbols` or `unknown_word_count`.

For **Reuse settings**, `settingsFromOutput` sets `wantedVoice` and
`clipVoiceName`, then selects the clip's checkpoint when it is on disk. Until
that checkpoint's details arrive, Speak waits. `chooseWantedVoice`, which
`fillVoices` calls on every `webui:checkpoint`, shows the wanted voice when it
is listed. When a list on disk lacks it, the shown voice stays if that list
has it, else the default voice, and `#speak-reuse-note` names the clip's
voice; a remembered voice falls back without a note, and so does a clip's
voice when another voice model is chosen before its list arrives. When the checkpoint is
not on disk, the note says so and the voice is looked up in the current list.

`webui.speakScreen.takeText(text)` opens Speak with `text` in the box through
`taskScreen.applySettings` and sends nothing. It asks first when
the box holds other text that belongs to no listed clip, not to the clip shown
last and not to the running request (`isTextUnspoken`). A long text belongs to
clips when each of its pieces does. `takeFiles` gives it the text of a chosen or dropped [Word or text file](#word-files), also
while a clip is made; `fileSerial` drops a file whose reading ends after another choice or after the user left Speak.

A text over `limits.max_text_chars` is spoken as several clips. `splitText(text,
limit)` counts code points, as the server does, and ends each piece at the last
paragraph end (line break) that fits, else sentence end, else white space, else
at the limit. A paragraph or sentence end counts only when it leaves the piece
at least half full. Only white space at a cut and around the text is left out.
`batchBodies` sends one body per piece, at most 10 (`MAX_CLIPS`), and
`#speak-clip-count` shows the number. The bodies of several pieces carry
`series` (`id`, `part`, `part_count`). Until the limits arrive the text counts
as one clip.

`onBatchEnd` puts the clips of such a text in `seriesIds`, in memory only. The
player's `ended` event shows and plays the next one (`playNextOfSeries`), and
`showDetail` starts the detail line with "Clip 2 of 4", the clip's part of the
whole text, also when Stop ended the run. Showing another clip of
the series goes on from there. The series ends (`endSeries`) when any other clip
shows, a new job starts, one of its clips is no longer listed, or the user
leaves Speak; the clip that plays then goes on to its end.

`#speak-join` ("Make one file", `makeOneFile`) shows for a clip with
`settings.series` and sends `POST /api/speech/join`. The whole result panel is
hidden while clips are made, so the button needs no sentence for that. The page
cannot tell whether every clip is still on the server, because its list is
paged: the server's sentence goes to `#speak-join-error`. `showJoined` shows the
new clip after `refreshRecent()`. When the server made the file earlier and it
is not among the listed rows, `showJoined` opens it by its address
(`#speak/<id>`). It only announces the end when a clip of another text shows or a
job runs. A failure is also announced when `#speak-join-error` is out of view. After a
lost connection or a timeout (60 s) the button works again; a second press gets the
file if the server made it meanwhile. A joined clip has `settings.joined` (`joinedText`).

"Show times" (`showTimes`) reads the clip's `vtt_url` with the functions of
[Subtitle cues](#subtitle-cues-clientjssubtitle-cuesjs). `shownTimes` (`{url, cues}`) says
what `#speak-result-text` holds, null for the text, so a clip drawn again keeps its lines; a
reply for a clip no longer shown is dropped. The lines are always buttons, because
`#speak-player` holds the clip's own sound. `markSpokenLine` runs on the player's
`timeupdate` and `seeked` events and marks the last cue that has begun. `scrollToLine`
sets `scrollTop` of the text box, so the page itself never scrolls, and leaves it
alone while a line matches `:focus-visible` (a line pressed with the mouse does not).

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
preset as `width` and `height`. "Number of images" (`count` in the remembered
form; Reuse settings leaves it alone) starts one job per image: a fixed seed
goes up by one per image, a random one is left out, and a chosen picture always starts
one job. The progress text is the server's detail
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
the default."); while the details of the selected model are on their way, the
sampler and the high res scale wait for them unchecked (`areLimitsCurrent`);
when that model is not on disk it
writes only the prompt, the negative prompt and the seed and says so under
the description (`#image-reuse-note`: "The model of this image is not on
the server; the other settings were left as they are."). A gallery card's image button
(click, Enter or Space) shows that image in the figure and scrolls it into
view. The saved file's name is `image-<id>.png`.

**High res fix**: for a model whose `limits.highres_fix` is there (Stable
Diffusion), `#image-highres` shows below the sizes (hidden while a picture is chosen):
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
`data-mode="edit"` (`formMode()`); the Steps placeholder becomes
`defaults.edit_steps`, the body is the choice's source (`upload` and `name`
after `POST /api/uploads`, or `output`) with `prompt`, `negative_prompt` and
the typed Advanced values, without size and sampler, sent to
`POST /api/image-edit`. A job titled "Edit · …" gets the edit words. While the
detail is "Preparing the model for this request", the progress text of an
edit adds the part of the last part line: "(part 2 of 5)"; `phaseRules(job)`
words the same lines "Reading the model (part 2 of 5)" (three parts for a new
image), so both count alike. The result goes through
`webui.createCompareView('image', 'edited')`; `settings.source` without
`settings.strength` makes the caption start with "Edited from photo.jpg" and
the card text with "Edited: ".
`webui.imageEdit.editOutput(kind, output, name)` (the Edit buttons of Image,
Image Enlarge, Cut Out, Colorize, Blur Background, Find Objects and Erase) chooses a model that edits when the selected one does not, puts the
output in the choice (`chooseOutput`, no upload), switches to `#image` and
focuses the description, and returns `''`, or the sentence why not while the Image screen sends a picture; `webui.imageEdit.showEditBlock(button, isCard)`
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

**Starting from a picture**: a model with `limits.start_image` (Stable
Diffusion) shows the same picture choice, with those limits and no shape check;
the result size is the chosen size. With an image chosen the form's mode is
`start`: "Number of images" and the high res fix are hidden, and the slider
`#image-strength` shows (percent; its default is
`limits.start_image.strength_default`). The body is that of a new image with the
choice's source and `strength`, sent to `POST /api/image`. While Steps times
the strength leaves no step, Generate is disabled with the reason. A record
with `settings.source` and `settings.strength` reads "Started from photo.jpg ·
60% changed", never "Edited", and its compare view ends in "New". Reuse
settings fills the form as for a new image, with the slider and the picture
(as for an edit). Choosing the other model keeps the picture and changes the
mode. The Edit buttons and Home's file choice always edit.

**Change only a part** ([`DESIGN.md`](../DESIGN.md) "Change only a part"): with
`limits.start_image.mask` a chosen picture can have a marking, made in the
[marking dialog](#marking-dialog-clientjsmask-dialogjs). It is a PNG `File` of
the picture's size in the field `marking` of the picture choice's chosen item.
Another, cropped, turned or smaller picture is a new item and so has none; it is not in
the remembered form. `image.js` and Erase share it as `webui.createPictureMarking` ([Picture marking](#picture-marking-clientjspicture-markingjs)).
`secondUpload` sends it as `mask_upload` at each Generate. The Karras switch is
off meanwhile and `karras_sigmas` is not sent; the user's choice comes back when
the marking is removed. Reuse settings of a record with `settings.mask` always
loads `input_url` and `mask_url`, never the source output, because the marking
fits only that cropped copy; when either is missing or cannot be read, the choice
fails with a sentence and Generate stays disabled. The marking also comes back
with Undo of Reuse settings.

**Style** (`client/js/image-styles.js`): for a model with `limits.styles`
(Stable Diffusion), `#image-style-box` under Advanced holds the select
`#image-style` ("None" first), "Style strength" (shown only with a style), "Add
a style", "Delete style" and the reason a request failed, with "Try again" when
the list could not be read. `webui.createImageStyles(onChange, onGone)` reads
[`GET /api/image-styles`](API.md#get-apiimage-styles-post-apiimage-styles-delete-apiimage-stylesid)
when the box first shows, when the tab shows again and when contact is back. The
form remembers `style` (`{id, name}` or null) and `styleStrength`. A chosen style
the list lacks is looked up again before it counts as deleted; until then, also
while the list cannot be read, it stays chosen and is sent. Then Style becomes
None and `#image-reuse-note` says so: "This image was made with the style Ink,
which was deleted; Style was set to None." after Reuse settings, else "The style
Ink was deleted; Style was set to None." Undo of Reuse settings stays. A refused
`style_unknown` on Generate also sets None, unless another style was chosen
meanwhile. A model without styles hides the box,
sends no style and keeps the choice. The caption adds "style Ink (0.8)".

The dialog `#add-style-dialog` sends one file with `webui.uploadFolder` and
shares `webui.uploadFileProblem`, `webui.nameSuggestion` and
`webui.cancelUpload` with "Add a chat model". An error stays in the dialog; the
new style is chosen.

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
name is `music-<id>.wav`. "Number of clips" (`count` in the remembered form;
Reuse settings leaves it alone) starts one job per clip through `countChoice`.

**Improve description** asks for plain text. `reviewDescription` checks
the trimmed reply against `limits.max_prompt_chars`. Applying it writes
only `prompt`. For **Reuse settings**, `settingsFromOutput` selects the
original checkpoint on disk. `recordedNumber` prefers `settings` for the
requested length and Advanced values, since `info` rounds guidance and
temperature. It uses `info` for omitted defaults and the actual seed.
Without that checkpoint, reuse updates only description and seed settings
and displays `#music-reuse-note`. Playback still works.

## Synth Music

The [Synth Music screen](../DESIGN.md#synth-music-screen-synth-music) has
two views. `#synth-music` opens the Library. `#synth-music/studio/<id>`
opens an existing project. The server calls a project a session. See the
[workflow](../README.md#synth-music) and
[studio API](API.md#synth-studio-sessions-versions-and-renders-apisynthstudio).

### Synth studio (`client/studio/`)

Studio adapts schu-video-generator's `src/vidgen/studio_app/static/`
(commit `d809763`). The page loads `studio/app.js` as an ES module after the
plain scripts, plus `studio.css` and `library.css`. The same CSP applies
(`script-src 'self'`). The modules build markup with `dom.js`, which inserts
dynamic strings as text nodes or attribute values.

`app.js` handles `webui:route` and the initial hash. A Library action can
pass the project state directly to `route()`. Reload and browser history
use `POST open`. Only the latest navigation can select the session through
`api.useSession(id)`. A failed open returns to the Library with the reason.
When the server reconnects, the visible Library refreshes or Studio reopens
its project if the user has no pending score text.

| File | Responsibility |
| --- | --- |
| `api.js` | Calls `window.webui.api` under `/api/synth/studio/`. Library requests name their project explicitly. `adapt` marks late replies for an old session stale. `problemsOf` uses `json_view.lineOf` to map `{place, sentence}` to `{where, message, line}`. `follow` watches render and check jobs through `webui.watchJob`. Completion triggers another request for the result. Supersession returns `stale`, while Stop in Activity raises an error. |
| `library.js` | Filters, sorts and pages through `GET library` (12 projects per page). Opens JSON files, drafts and takes. Sends the last seen revision for project updates, duplication, Trash, restore and permanent deletion of one project or take. Edit take sends the session, version and revision to `POST current`. On `project_changed` the Library refreshes and asks the user to review the project. |
| `library-dialog.js` | Owns the shared modal form. Checks that a reply still belongs to this opening. Save captures the draft version, revision and render key. On `render_missing`, `ensureRender` requests the full score and Save retries. |
| `library-player.js`, `player.js` | The Library player streams a take's master directly or requests a draft preview. Both views use `Player` with two audio elements for switching sources. It tracks time relative to the piece, including the offset of a section cut. |
| `storage.js` | Combines `GET storage` and `GET previews` with optional project totals from `GET disk`. `reviewRemoval` requests a dry run, shows the selection and sends its plan only on confirmation. Permanent deletion from Trash also requires `confirm: true`. History cleanup applies the returned state in Studio. |
| `download.js` | Captures a draft or take and its version. Fetches Saved WAV directly. For new audio, requests a matching render if needed and retries once on `render_missing`. Checks the export's version, format, mix, muted tracks and section before calling `webui.taskScreen.saveUrl`. Uses `mp3UnavailableText()` for MP3 availability. MIDI and Score JSON need no render and always use the draft or the take's score. The window disables MIDI with a reason when the score has no outline or cannot be read. |
| `strip.js`, `timeline.js` | Song settings and chords, section selection and resizing, looping, seeking and the energy curve. `sizeSections` sets the shared column widths. `revealSection` scrolls the arrangement independently of the playhead. `copyName` names a copy of a section or track. `duplicateSectionOps` lists the edits that copy a section with every track's settings for it. `moveSection` deletes and inserts the section in one edit. |
| `tracks.js`, `inspector.js`, `stepgrid.js` | Track rows and meters, selection by track and section, instrument settings, effects and step editing. The Inspector writes section changes under `tracks.<name>.sections.<section>`. `duplicateTrack` saves waiting edits, then copies the track in one edit. `mutedTracks()` combines mute and solo for the listening mix. |
| `text-edit.js` | `editText` runs the text field of a track row's steps and of the chords: check while typing, save on Enter or on leaving, discard on Esc, keep text that was not saved, and leave text typed during a save in the field. The caller supplies the saved text, the kept text and the edit. |
| `json_edit.js`, `json_view.js` | Highlight score text, changes and problems by line. Validate after 300 ms of inactivity, then commit valid text after another 500 ms. New typing takes precedence over an earlier reply. When a request gets no answer, check the text again on contact and every 5 s; open the project before resending, so a save whose reply was lost adds no second version. |
| `versions.js` | History, undo, redo and A/B. The browser remembers the previous draft's number per project after Edit take. History shows up to six recent variation batches. |
| `check.js` | Requests a check on demand or 500 ms after Studio loads a draft preview. Clears another version's report. Uses `facts.bar_lufs` for the timeline and draws spectrogram levels on a canvas in theme colours. Apply sends the checked version, key and edit id. |
| `notes.js` | Pins and edits listening notes. Asks before deleting a note or discarding unsaved words. The note editor stays open while its save is on its way. A new note keeps one `request_id` for all its saves, so a save repeated after a lost reply pins no second note. Manages the **Ask an AI agent** panel and proposals. Polls `GET session?since=…` every 1.5 s while Studio and its browser tab are visible to pick up `Synth propose` replies. |
| `variations.js` | Follows a batch of four candidates using `GET variations`. **Variations** first saves waiting edits and varies the version that `draftVersion` returns. Each session has at most one request for a batch on its way. During it the **Variations** button is `aria-disabled`, not `disabled`, so it keeps the focus. A reply for a project no longer shown changes nothing on screen; its batch stays in that project's Batches list. The cards remain the same elements while their batch is shown, so clicks and focus survive each poll. Play passes `variation` to the render request. Keep and Open first save waiting edits, then use `POST variations/keep` in the edit queue to make the candidate current. They are refused while an edit or score text cannot be saved. |

**Pending edits.** `app.js` groups rapid changes per control with
`delayEdit`. `serial` queues commits and history moves. `draftVersion`
flushes delayed controls and typed score text and waits for the queue
before a check, save or download reads the draft. `commitWith` saves waiting
score text before the edit. It refuses the edit, and keeps the typed text,
when that text cannot be saved. Every edit of the section bar and the timeline
goes to its section by name (`followSection`), wherever it is once the edits
before it are saved. An arrow key on a section's edge counts from the length
saved by then, so quick presses add up. After a refusal the control shows the
score's value again. A reply updates `state` at once, but a redraw replaces the
controls, so it goes through `whenReleased(key, draw)`: it waits while a
pointer or Space is pressed, an edit is delayed or a commit is pending. Code
that runs after a commit and needs the new controls
uses `whenReleased` too. When the sections changed during the drag of a
section's edge, the drag is not saved and a message says so. The Inspector
keeps edited step text per project, track and section until its last save
ends or the painting stops; after that the server's score wins. Steps still
being typed stay in the field, with the caret, when a save that ends redraws
the Inspector; Enter or leaving the field saves them. Typed steps
that do not read or that the server refuses stay in the field with the problem
(`refusedSteps`) until the user fixes them or chooses **Revert**. Steps typed in a track row are kept there too; the
row opens with them again, and Esc in the row discards them. The Inspector's
field stays even when the track then rests in that section or holds chords.
Chords that were not saved wait in `keptChords` (`strip.js`), per project and
section or for the shared chords; the strip shows the problem and **Revert**,
and the field opens with them again. They are dropped once the score has the
same chords. `placeKept` (`timeline.js`) moves the texts of both maps along with
a section renamed in the section bar, also when Undo takes the name back. A
text whose track or section is missing stays in its map as `isMissing`, and
`drawScore` says so once. It shows again, with its problem and **Revert**, when
the name returns. Opening another project clears both maps. While steps or
chords that have a place wait, `draftVersion` throws; missing ones do not block
it, but leaving the page still asks. While the score text is invalid, all
of them count as having a place. Play uses the saved draft. Back to Library also
calls `finishNote`, which requires the user to save or close an unfinished
note. The server stores project data. The browser uses
`webui.synth.studio.*` in `localStorage` for the hint, tabs, check display,
open variation batch and previous draft number.

**Create music.** In `library-dialog.js`, `createMusic` sends `blank: true`
and an optional title to `POST load` for both **Start from scratch** and
**Create with AI**. It passes `ctx.focusSteps` or `ctx.openAgent` respectively
to `openProject`. Only **Start from a template** needs `GET presets`. It
sends the chosen `preset` and optional title to `POST load` and opens the
agent panel if the user started from **Ask an AI agent**.

**Ask an AI agent.** Both Studio buttons open the same panel. `showNotes`
uses `score.blank` to switch between **Describe your music** and **Describe
a change**. `syncPrompt` cancels superseded previews and waits 250 ms before
calling `POST ask` with `dry_run: true`, the session, version, revision,
active description as `change` and checkbox value as `for_narration`.
**Prompt preview** starts collapsed. A blocked copy expands it and selects
the prompt. `setPrompt` cancels copy feedback for the previous prompt.

`currentKey()` returns the preview's `prompt_key` only for the current
project, displayed draft, revision, description and narration choice.
An open note editor or pending edits block the preview. Studio refreshes
it after autosave, note and History changes, and checks for new audio
reports even when the revision stays the same. It rechecks when the tab
becomes visible.

`rememberFields` keeps separate descriptions (`music` and `change`), the
shared `forNarration` choice, unfinished reply and its `prompt_key`
in this tab's `sessionStorage` under
`webui.synth.studio.reply.<session>`. It warns if storage fails or the
reply exceeds 250,000 UTF-16 code units. `restoreReply` uses `GET ask` only
to recover the key of an older reply with a matching saved request id.
Studio blocks review if the keys differ. Clearing the reply or completing
review preserves both descriptions and the narration choice.

Before saving a request or deciding a proposal, `agentAction` calls
`finishDraft`, joins the edit queue and rechecks the displayed version.
Only **Review proposal** and opening **Advanced · Synth propose** call
`saveHandoff` with the same prompt inputs, revision and key. Review then
sends the saved request id, returned revision and pasted or local reply to
`POST proposal/paste`. On `project_changed` Studio polls the project.
On that error, `prompt_changed` or `request_changed`, Studio refreshes the
preview and preserves the reply.

**Playback.** `refreshAudio` invalidates the preview after an edit or a
listening change. While stopped, Studio updates the outline without requesting
audio. During playback it keeps the previous audio until the new source is
ready. `renderPreview` ignores obsolete replies. Both views can retry a
failed draft media request once to recover a missing preview. A browser
that blocks playback needs another Play gesture.

## Synth Sound

The `#synth-sound` task screen (`client/js/synth-sound.js`, a plain script)
renders a sound without a model (prefix `synth-sound`, `config.task` null,
kind `synth_sound`, `POST /api/synth`).
The [agent dialog](#agent-prompts-and-replies) handles local Chat separately.
`GET /api/synth/catalogue` fills the sound picker `#synth-sound-select`;
the screen shows the sound's description and use, and three sliders whose
ranges and defaults are the sound's `settings` (choosing another sound
resets them). Advanced holds Seed (empty: the sound's default). Render is
disabled with its reason while the sound list is loading or the seed is not
a whole number in range. Search matches every word across the name,
description and use without changing the selection. Choosing another
match, resetting defaults and reusing a clip call `applySettings`. Both
the result and recent rows show the name, duration, pitch, intensity and
seed. The saved file is `sound-<id>.wav`.

`reviewSound` accepts one JSON object, optionally inside a code fence.
It requires an exact catalogue `sound` name and checks optional numeric
`duration`, `pitch`, `intensity` and integer `seed` against that sound's
ranges. It rejects duplicate and unknown fields. `applySound` supplies
catalogue defaults for missing values.

Scores rendered through `POST /api/synth` (kind
`synth`) are not shown on any screen.

## Picture screens (`client/js/picture-screen.js`)

Loaded after `taskscreen.js` and before `image.js`. Image Enlarge, Cut Out, Colorize,
Blur Background, Find Objects and Erase have one shape: one picture in, one picture out; only Blur Background and
Find Objects have form values. Describe Pictures takes a picture and returns a sentence, Moving 3D Photo a GIF, the Classify
view in Train a list of classes (see the optional keys below).
`webui.createPictureScreen(config)` builds such a screen from the shared
picture choice (below), the task screen (above) and the compare view, with
the ids of [`DESIGN.md`](../DESIGN.md) "Image Enlarge" under the screen's
prefix; `enlarge.js`, `cutout.js`, `colorize.js`, `blur.js`, `moving-photo.js`, `detect.js`, `erase.js` and `describe.js` configure it:

| `config` key | Holds |
| --- | --- |
| `prefix`, `task`, `kind`, `endpoint` | `enlarge`, `upscale`, `upscale`, `/api/upscale`; `cutout`, `cutout`, `cutout`, `/api/cutout`; `colorize`, `colorize`, `colorize`, `/api/colorize`; `blur`, `blur`, `blur`, `/api/blur` (or `/api/blur/adjust`, by the body); `moving-photo`, `blur`, `moving_photo`, `/api/moving-photo` (or `/api/moving-photo/adjust`, by the body); `detect`, `detect`, `detect`, `/api/detect` (or `/api/detect/hide`, by the body); `erase`, `erase`, `erase`, `/api/erase`; `describe`, `describe`, `describe`, `/api/describe` |
| Optional: `requestFields(hasPicture)` | The screen's own fields of each request, read when the request starts; `hasPicture` is true for the picture in the drop area, false for several pictures or a result sent from another screen |
| Optional: `formProblem()` | What the screen's own fields still need, or `''` (Cut Out: "Type what to cut out."). The submit button waits with it, and a result sent from another screen waits in the drop area |
| Optional: `onChoice(item)` | The chosen item of the picture choice, at each of its changes (null: none) |
| Optional: `readForm()`, `writeForm(values)` | Passed to the task screen: the values kept in the browser |
| Optional: `canMakeSmaller`, `onMadeSmaller(fromFile, toFile)` | Passed to the picture choice (Cut Out, Colorize, Blur Background, Moving 3D Photo, Find Objects, Erase, Describe Pictures, Classify; not Image Enlarge) |
| Optional: `canCrop`, `onPictureChanged()`, `waitingButtons`, `secondUpload(item)`, `onRestored(item, restoredItem)` | Passed to the picture choice (the last three: Erase) |
| Optional: `isSinglePicture` | True leaves out the list of several pictures and its elements (Erase) |
| Optional: `takesSeveral`, `isFileTarget` | True gives a screen without a picture action of its own the list of several pictures (Describe Pictures), and `webui.fileTargets[prefix]` for a file from Home and for "Use in…" (Describe Pictures, Moving 3D Photo); the other screens but Classify have both |
| Optional: `saveFile(output)` | Passed to the task screen |
| Optional: `focusAfterChoice()` | The control that takes the focus after a choice, or null for the submit button (Erase: "Mark what to erase") |
| Optional: `onOutputChosen()` | With it a result sent to the screen always goes to the drop area and starts no job; called then, once the screen shows and the picture is announced (Erase opens the marking dialog) |
| Optional: `resultSize(width, height, limits)` | The result's size from the model's `limits` (Image Enlarge: times `limits.scale`, 2 by default); without it the size line is the picture's size alone |
| `isCardShowingInput`, `hasAgainAction` | Whether a card shows the input (Image Enlarge: a quarter of the pixels) or the result (Cut Out, Colorize, Blur Background, Find Objects, Erase); whether a result of the screen can be sent to it again (Image Enlarge's "Enlarge again", Erase's "Erase more"; the others have none) |
| Optional: `renderAnswer(output)` | Fills the screen's own part of the result after the picture is shown (Classify, Find Objects, Describe Pictures) |
| Optional: `showResult(output)`, `fileExtension`, `words.saveLabel` | For a result that is a GIF (Moving 3D Photo): shows it in place of setting `src`; the saved file's extension, else ".png"; the name of the card's Save button, which the other screens without a picture of their own do not have |
| Optional: `changePanel` | `{fill(settings), fields(), firstControl(), onToggle(isOpen)}` (the last is optional) for the panel `#<prefix>-change` of a result ("Change blur", "Change movement"), filled from its `settings`. Apply posts `{id}` and the fields with `taskScreen.sendBody(body, true)`: `true` sends no `model` and asks nothing about memory, so it also works after the model was deleted. Another result closes the panel |
| Optional, for a result that is not a picture of the screen's own (Classify, Describe Pictures) | `cardText(output)` (a card's line in place of its size), `progressText(job)` (in place of the job's `detail`), `focusAfterDoneId` (the button that takes the focus after a result, else `#<prefix>-download`), `words.openLabel` (the card's open button), `words.deleteLabel` (the card's Delete), `words.deleteFailureTitle`, `words.deletedFilesText`, `words.chooseFirst` (the submit's reason with no picture), `isAccepting()` (drop and paste only while it says yes; passed to the file choice), `takeFiles(files)` (passed to the file choice), `isOwnJob(job)` (passed to the task screen: only such a running job is followed; `taskScreen.followOwnJob()` applies a changed answer, giving a followed job that no longer fits back to Activity), `onStarted(file, job)` (the `File` that was sent, also when the choice has changed since), `onDone(job)` (passed to the task screen). Without `#<prefix>-compare` the result picture is shown alone, without `#<prefix>-edit` there is no Edit; such a screen offers no action of its own to other screens' results (`pictureScreens` does not list it) and its cards keep only Open and Delete. |
| Optional: `saveResult(output, fileName)` | Called at a press of `#<prefix>-download`; true means that the screen saves the file itself, and the link does nothing (Cut Out with a background) |
| Optional: `showsModelName` | True puts the name of the result's model in the result line (Cut Out) |
| Optional: `detailWords(output)` | The words the result was made with, quoted in the result line (Cut Out) |
| Optional: `background()` | The background choice's item to put behind the result in Save as JPEG (Cut Out); without it white |
| `words` | `taker` (the name in the limit sentences, "Image Enlarge", "Cut Out"), `resultSizeWords` (optional, the announcement's "enlarged to"), `compare` (the compare view's word, "enlarged", "cut out"), `file` (the saved file's word, "photo-enlarged.png", "cutout-<id>.png"), `submitLabel`, `severalLabel` (optional, in its place before "3 images"), `failureTitle`, `doneAnnouncement`, `deleteTitle`, `resultNoun` ("The cut-out" of the delete sentence), `deletedAnnouncement`, `keptNoun` ("cut-outs"), `alt` ("Cut out", before ": <name>"), `again` and `againLabel` (with `hasAgainAction`: the caption of a result made from this screen's own result, the card's text button), `outputName` (the name of a result in another screen's drop area). `compare`, `file` and `alt` may be functions of the output (Find Objects) |

Several files (`client/js/file-several.js`, `webui.createFileSeveral(config)`): the list
`#<prefix>-several` and its run for any kind of file.

| Config of `createFileSeveral` | Meaning |
| --- | --- |
| `prefix`, `noun`, `nouns` | The screen's id prefix; the words for one and for several files ("image", "images") |
| `words` | `submitLabel` and optional `severalLabel`, the button's label before "3 images" |
| `busyText()`, `onOpen()`, `onChange()` | Why no file can be taken now, or `''`; the list opens, so the single choice gives way; the list changed |
| `readRow(row)` | A promise: reads `row.file` after the choice and puts what it learns on `row`. An error's message becomes the row's refusal |
| `problemText(row)`, `detailText(row)` | The refusal of a row that was read, or `''`, and its text otherwise; asked at each `render`, so a change of the limits counts |
| `makeBody(row, fields)` | A promise of the request body: reads and uploads the file at its turn. `fields` is the object given to `firstBody`, one per run. `row.sentName` is `''` when the server would refuse the file's name. An error with `isAboutRun` leaves the file ready for another run |
| Optional: `followers(row, fields)` | More jobs of the same file, `{name, makeBody()}` each, asked once after its first job was accepted; it may set `row.firstJobName`, the name of that first job in the messages |
| Optional: `release(row, fields)` | The file sends nothing more in this run (refused, or the sending ended early): what `makeBody` kept for the followers can go |
| Optional: `focusAfterClear()` | The control that takes the focus after Clear list, instead of the Choose button (Transcribe: Stop during a recording) |
| Optional: `listProblem(rows)` | Why the files that can go cannot go together, or `''` |

It returns `{refuses, takeFiles, isOpen, reason, render, refuseOutput, firstBody, batchBodies}`.
`refuses(files)` shows why the files cannot be taken now (`takeFiles` asks it first).
When a job of a file is stopped, the file returns to its place in the list, once in a run.

Several pictures (`client/js/picture-several.js`, loaded before; Image Enlarge, Cut Out, Colorize, Blur Background, Find Objects and Describe Pictures):
`webui.createPictureSeveral(config)` is `createFileSeveral` for pictures. `takeFiles` leaves one file to the picture choice and opens the list
`#<prefix>-several` for 2 to 20. Each file is opened once for its size and closed again; `render`
decides the refusals from the limits known at that time. `firstBody(fields)` uploads the first
usable picture for `requestBody`; `batchBodies` gives the entries of the named run (see
[Task screens](#task-screens-clientjstaskscreenjs)) only for that body, so "Enlarge
again" stays one job and leaves the list as it is. A picture is read again at its turn (`blobWithinLimits`) and leaves the list
when its job is accepted; when that job is stopped it returns to its place, unless other pictures
were chosen meanwhile. An upload refused with `busy` (another tab sends) is tried again up to 5
times; after that the picture can still be started again.

`createPictureScreen` returns `{choice, taskScreen, compareView, jpegSave, modelStepText}` (`compareView` is null without
`#<prefix>-compare`, `jpegSave` for Classify and Describe Pictures; `modelStepText()` says what to do before the submit button while
the model is not on disk, else `''`).

The screen takes its `limits` from the `webui:checkpoint` event, checks the
chosen picture against them, uploads it and posts `{upload, name}`; the
progress text is the job's `detail` (a job without a fraction shows the busy
bar of the task screen). The result shows in the compare view with its
caption ("640 × 480 → 1280 × 960 · took 2 s" for Image Enlarge).
Classify shows only the size of the picture it received in the caption and the input size
beside the answering model. On every one of these screens the cards are `tpl-picture-card`, whose icon button
of the screen's own action (Colorize, Blur Background and Find Objects have none) is removed and whose text button `again` reads
`againLabel` (removed too without `hasAgainAction`). "Edit" calls `webui.imageEdit.editOutput(kind, ...)`.

Actions on results: `webui.pictureScreens.wireResultActions(prefix,
sourceKind, outputOf, nameOf)` wires the large view's `#<prefix>-enlarge` and
`#<prefix>-cutout` (`#<prefix>-again` for the screen's own kind), and
`.wireCardActions(card, sourceKind, output, name)` a card's
`data-action="enlarge"`, `"cutout"` and `"again"`, each when present; Image,
Image Enlarge, Cut Out, Colorize, Blur Background, Find Objects and Erase use both. A press calls the target screen's
`takeOutput(sourceKind, output, name)`. While the target sends a picture
(`isSending`, `isUploading`) it only returns "Wait until the image has been
sent.", during a run of several (`isBatchRunning`) "Wait until the images are finished,
or press Stop.", and for a result above the limits while a job runs the pixel sentence;
otherwise it switches to the screen and returns `''`.
`.showActionRefusal(button, text)` shows the returned sentence of `takeOutput`,
`imageEdit.editOutput` and `classifyView.takeOutput` in a `[data-action-refusal]` element that it adds
after the button's `.result-actions` or `.image-card-actions`; the next press on a result
and `webui:route` clear it. Before the list of models has
been read it keeps the result and decides at the next store change, where a refusal is only
announced: the pressed button is on another screen. While the
target's model is on disk it sends `{"output": {kind, id}}` with `sendBody` (a
result above the limits shows the pixel sentence in the error area); otherwise it puts the result in the drop area
(`chooseOutput`) and announces that the model must be downloaded first, or, while
a list of several pictures is open, keeps the list and says so (`refuseOutput`).
Each wired button carries `data-picture-target`; `.refreshActions()` (on
every store change, on new limits and on each result shown) disables a large
view's button with the target's `unusable` sentence or pixel sentence
(`setDisabledReason` key `picture-action`) and hides a card's, through
`.showResultActionBlock(button, isCard, key, text)`, which Image's Edit
buttons use too (key `edit-model`; `image.js` marks them `data-edit-button`).
`.outputName(kind)` is a picture screen's `words.outputName` ("Enlarged
image"), `''` for another kind; Reuse settings of an edit uses it.
`wireResultActions` also wires the large view's `#<prefix>-chat`
(`webui.chatScreen.startWithPicture`) and `#<prefix>-classify`
(`webui.classifyView.takeOutput`), which are not in `PICTURE_ACTIONS`: they start no job.
`#<prefix>-classify` is disabled with a sentence while no trained classifier is on the server.
After it `wireResultActions` adds "Use in…" (`#<prefix>-use-in`, a copy of `tpl-use-in` made by
`webui.fileChoice.createUseInMenu`, as for tables) without the item of the screen itself. An item (`data-use-in`: the prefix of its screen) calls
`webui.fileTargets[prefix].holdOutput(sourceKind, output, name)`, which every screen of `createPictureScreen` but
Classify has: it refuses as `takeOutput` does while the screen sends or works through several, otherwise it puts the
result in the drop area, announces the next step and starts no job. An open list of several pictures stays
(`refuseOutput`). `takeOutput` calls it on a screen with `onOutputChosen`.
`.createJpegSave(prefix, fileName, background)` wires "Save as JPEG" (`#<prefix>-save-jpeg`,
`#<prefix>-jpeg-error`) for the picture screens and Image, which call its `show(output)` for each result shown.
A press makes the file in the browser with `imageChoice.jpegOverBackground` from the output and the background of
that moment, and saves it with `taskScreen.saveBlob`. The results being made and the failure texts are kept by
output id, so another result shown meanwhile keeps its own button and error line. Cut Out calls
`backgroundChanged()` after a background choice.
`.isRefusalForAll(error)` tells a refusal that every later picture would get too, or lost
contact; Classify's several pictures use it as well.

## Image Enlarge

Image Enlarge (`client/js/enlarge.js`, [`DESIGN.md`](../DESIGN.md) "Image
Enlarge"): a tile "Enlarge" on Home and the screen `#enlarge`, a picture
screen (above). The user chooses one image (button, drop or paste); PNG and
JPEG files go to `POST /api/uploads` as they are, any other image the browser
can open is drawn into a canvas and sent as PNG, then `POST /api/upscale`
gets the `upload` id and the file `name`. The page refuses an image above
`limits.pixels_max` or `side_max`, or a file above `upload_bytes_max`, before
any upload, with a sentence in pixels (and MB of file), never memory.
"Enlarge" on a result of Image, Cut Out, Colorize, Blur Background, Find Objects or Erase and "Enlarge again" on its own
result post `{"output": {"kind": "image" | "cutout" | "colorize" | "blur" | "detect" | "erase" | "upscale", "id"}}`. The
input from `input_url` lies over the result with a slider that wipes between
them (`--compare-wipe` cuts the input with `clip-path`), and the sizes come
from `info`. A saved file is named after the chosen file ("photo-enlarged.png").
On the Models screen an entry with `bundled: true` shows "Part of the program"
and no Download or Delete; `disk_state` `unusable` shows the entry's
`unusable_message`.

**Video mode** (`client/js/video-mode.js`, `webui.createVideoMode(config)`,
called by `enlarge.js`, and by `cutout.js` and `detect.js` for the Video modes of Cut Out and Find Objects, below;
`config`: `screenName`, `prefix`, `task`, `kind`, `endpoint`,
`resultSize(upload, limits)` (the "becomes" size, or null; by default the even size when
a side is odd), `hasBackgrounds`, `extraFields` (`{read(), write(values)}`, form values of
the screen, saved and sent), `resultNote(output)` (the text of `#<prefix>-result-note`),
`namesFramePhase` (the progress text names the job's phase before the frame), `panelId` and
`words`; `frameWork`, `failureTitle` and `doneAnnouncement` replace the sentences made from
`done` and `noun`; `recentWarning` ends the note below the list). The screen section is
`#enlarge-screen` (`data-screen="enlarge"`, no state of its own) with the h1,
a two-link switch "Picture" (`#enlarge`) / "Video" (`#enlarge/video`;
`aria-current="page"` on the shown one) and two parts, each with its own
`data-screen-state`: `#screen-enlarge` (the picture screen above, unchanged)
and `#screen-enlarge-video`. The script shows the part of the route on
`webui:route` and hides both when another screen shows (the file choice takes
drops and pastes only while its part is not hidden). The video part is a
task screen (`createTaskScreen`, prefix `enlarge-video`, task `upscale`, kind
`video_upscale`, `POST /api/upscale/video`) with a [video choice](#video-choice-clientjsvideo-choicejs)
that sends the file at once to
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
file again (`sourceBody`); the file choice's `onUploaded(item, upload, uploadedMs)` makes
that upload the choice's, deleted as above and also when its start is
refused (`onRefused`), so no upload is left behind. The next Start also sends
the file again after a refusal with `upload_unknown` (the page then says
"The server no longer has this video. Press Enlarge video to send it again.")
and after `webui:server-restart`, unless the restarted server itself received
the upload (its reply's `now_ms` is not before `started_ms`). The progress text
is not a live region here: the page announces "Enlarging the video: Frame 1 of 72." at the first frame, then the
frame text at most once a minute, and the end as the other screens. The choice shows
"256 × 144 · 0:01 · 24 frames at 24 frames a second · with sound · becomes
512 × 288" and, before Start, the note "A video takes long: each of its 24
frames is enlarged as one picture of 256 × 144, so it takes about 24 times as
long as Image Enlarge takes for one such picture." Once the facts are known,
`#<prefix>-part` offers "Whole video" or "Part" with "From (seconds)" and "To
(seconds)" (`readNumberBox`; an empty box is the video's start or end);
`chosenPart` gives the request's `start_seconds` and `end_seconds`, the frame
count of the note and Start's reason. The range belongs to one video: a new
choice resets it, the same file sent again keeps it, and it is not in the saved
form. The new file-choice hook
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
(`cutout` is in `CHOICE_TASKS` of `checkpoints.js`, so the Picture mode has the
model choice, the memory warning and the swap note). `modelNote` words
`#cutout-people-note` from the entry's `takes_video`, `takes_words` and `ram_bytes`. With
`takes_words` the field `#cutout-words` shows and `requestFields` sends it as `words`,
for each picture of a list too; with another model the typed words stay, unsent. The result is an RGBA
PNG of the input's size. Every compare view (`.compare`), card picture
(`.image-card-open`) and chosen-picture preview (`.image-choice-figure img`)
lies on a CSS checkerboard (a `conic-gradient` of `--bs-secondary-bg` over
`--bs-body-bg`, 0.5rem squares), which an opaque picture covers. The cards
show the cut-out itself and have no "Cut out" action (`hasAgainAction`
false). A refusal of the request
(`image_shape_not_supported` included) shows the server's sentence in the
error area. A saved file is named "photo-cutout.png".

The background choice (below) under the compare slider starts at "See-through"
and gets its colours from `limits.backgrounds`. A choice calls
`compareView.setBackground`; no request is sent and nothing is stored. With a
background, `saveResult` makes the file with `imageChoice.pngOverBackground`
from the output pressed and saves it with `taskScreen.saveBlob` as
"photo-cutout-white.png", over a picture "photo-cutout-picture.png"; a failure shows in `#cutout-save-error` until
`renderAnswer` gets another output. With
"See-through" the link saves the server's file. The browser's own "Save link as"
always saves the see-through file, and so does "Save image" on a card.

**Video mode.** As Image Enlarge: `#cutout-screen` (`data-screen="cutout"`)
holds the h1, the switch "Picture" (`#cutout`) / "Video" (`#cutout/video`)
and the parts `#screen-cutout` (the picture screen, which `checkpoints.js`
keeps driving) and `#screen-cutout-video`, made by `webui.createVideoMode`
(prefix `cutout-video`, task `cutout`, kind `video_cutout`,
`POST /api/cutout/video`; no "becomes" size). No navigation entry or Home
tile is added; the tile says "Remove the background of an image or a video."
While a Video mode shows, `pinVideoModel` pins `store.videoEntry(task)`, again at
each store change, and ends the pin when the mode is left: the remembered
Picture choice stays. The hidden Picture mode keeps its screen state meanwhile,
so a failure message is still there on return. Home's "Cut Out video" button
asks the same entry for its "Needs a download".
While the Video mode shows, the checkpoint panel `#cutout-checkpoint-panel`
is moved into `#cutout-video-checkpoint-place` (and back for the Picture
mode), so the download is offered in both with the same words; the video
part mirrors the model's state from the `webui:checkpoint` event of
`#screen-cutout` (missing, downloading, ready, unusable; a job's own states
stay), and Start's reason is "Download the model first." or "Cut out video
turns on when the download finishes.". The colour is a background choice
(below, `#cutout-video-backgrounds`) without a `firstItem`, so the first
colour is chosen; it is saved as the screen's form and sent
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

### Background choice (`client/js/background-choice.js`)

Loaded before `video-mode.js` and `cutout.js`.
`webui.createBackgroundChoice({prefix, firstItem, onChange})` fills
`#<prefix>-background-list` with one radio per item `{name, color, label}`; the
label is the capitalised name by default. The optional `firstItem` shows from the
start. `renderColours(limits.backgrounds)` adds the colours once and shows
`#<prefix>-backgrounds`; a chosen name that is not among the items becomes the
first item. `select(name)` chooses without `onChange`, and before the colours arrive it
keeps the name for them. `chosen()` is the chosen item.

Where the page has the button `#<prefix>-background-choose` (Cut Out's Picture
mode), with the input `#<prefix>-background-file` and the alert
`#<prefix>-background-error`, the user's picture is one more item, always last:
`{name: 'picture', label, file, previewUrl}`. `readPicture` opens the file and
`previewUrl` makes the copy for the page; the item keeps the `File`, not a
bitmap, and nothing is sent or stored. Another picture replaces the item. A
newer file or radio drops a picture still being read. These parts are separate
from the screen's file choice: a dropped or pasted picture goes there.

## Colorize

Colorize (`client/js/colorize.js`, [`DESIGN.md`](../DESIGN.md) "Colorize") is a
picture screen (above) with only its configuration: `POST /api/colorize`, output
kind `colorize`, the checkpoint panel of a downloaded model as on Cut Out, no
Video mode. `PICTURE_ACTIONS` lists it so that it takes several pictures and a
file from Home; no result carries a Colorize button. A saved file is named
"photo-colorized.png".

## Blur Background

Blur Background (`client/js/blur.js`, [`DESIGN.md`](../DESIGN.md) "Blur Background")
is a picture screen (above) with a strength slider and a point in focus.
`createBlurControls(prefix)` wires one set of these controls and
gives them as request fields (`focus` only when there is a point, as fractions of
the picture); the screen has two sets:

- `blur`: the chosen picture. The browser keeps the strength, not the point.
  `onChoice` clears the point when the picture changes; a picture made smaller
  keeps it.
- `blur-change`: "Change blur" on a result, the `changePanel` of the picture screen. While
  it is open, `data-picking="on"` on `#blur-compare` shows the whole original
  and hides the compare slider.

A saved file is named "photo-blurred.png".

## Moving 3D Photo

Moving 3D Photo (`client/js/moving-photo.js`, [`DESIGN.md`](../DESIGN.md) "Moving 3D Photo") is a picture screen (above) on the
task `blur`. `createMovementControls(prefix)` wires one set of the four settings, for the form and for the `changePanel`
"Change movement". Its `fields()` always gives all four, because the server uses its defaults, not the values of the first
result, for a missing one. The result shows in the [GIF view](#gif-view); cards show `poster_url`.

`tests/moving-photo.js` runs with the tiny model that `tests/tiny-depth-model.js` puts in the place of the real one.

## Find Objects

Find Objects (`client/js/detect.js`, [`DESIGN.md`](../DESIGN.md) "Find Objects")
is a picture screen (above) that posts `min_confidence`, the percentage of its
slider, to `POST /api/detect`. With a `takes_words` model the field `#detect-words` shows
and `requestFields` sends it as `words`, as on Cut Out. The slider takes its range and
first value from `limits.min_confidence` of the chosen model; `confidences` keeps the user's
percentage by model id, in the browser too. An empty result can advise a lower percentage,
so `showCounts` reads the limits of the model that made it (`fetchDetails`), not of the chosen one.

`modelNote` tells a face model by its `family` (`findsFaces`), and the note of RT-DETR points to it.

`renderAnswer`
fills the counts and the list from `info.detections`, whose labels (and those of
`info.hidden`) `webui.taskScreen.outputSearchText` adds to the words a search finds a
result by. A saved file is named "photo-objects.png". `hasMore(output)` reads
`info.has_more_detections` for `#detect-most-note`.

A marked result with `input_url` has a checkbox on each line. `renderAnswer` returns
early for the result already shown, so the ticks and the focus stay; another result
clears them. `showSelection` puts one `.detect-mark` per ticked object into
`#detect-marks`, a layer over the compare view, in percent of `info.width` and
`info.height`. "Hide selected" posts `{id, objects, style}` with
`taskScreen.sendBody(body, true)`, as Blur Background's Apply.

"Erase…" fetches `input_url`, since `{"output": {"kind": "detect"}}` would name the picture
with the boxes drawn in, and makes the marking with `maskDialog.fileOfBoxes`. `grownBox`
grows each box as the server does for "Hide selected". `webui.eraseScreen` (below) takes
both files.

A result with `info.hidden` was made that way: it shows what is hidden and
`#detect-check-note`, no list, and is named "photo-hidden.png". The other screens get
its `output.url`, so never the uncovered input.

**Video mode.** As Cut Out: `#detect-screen` holds the switch and the parts `#screen-detect`
and `#screen-detect-video` (prefix `detect-video`, kind `video_detect`,
`POST /api/detect/video`), and the checkpoint panel moves with the mode. `pinVideoModel` pins
RetinaFace, the only entry with `takes_video`. `extraFields` holds the `style`; `videoNote`
words the warning beside the result, and the end's announcement repeats it. The job reads the
video twice, so `namesFramePhase` tells "Finding faces" from "Covering faces".

## Erase

Erase (`client/js/erase.js`, [`DESIGN.md`](../DESIGN.md) "Erase") is a picture
screen (above) with `isSinglePicture`: the marking belongs to one picture. The
marking (below) is the `secondUpload` of the picture choice, so `POST /api/erase` gets
the picture and `mask_upload`; `formProblem` holds Erase back without one. "Erase
more" calls the screen's own `takeOutput`, and `onOutputChosen` opens the marking
dialog on the result. A saved file is named "photo-erased.png".

`webui.eraseScreen` serves "Erase…" of Find Objects: `busyText()` is why no picture can come
now, or `''`, also while a job of Erase runs; `takeMarked(file, markingFile)` chooses the
picture with its marking on the shown screen.

## Describe Pictures

Describe Pictures (`client/js/describe.js`, [`DESIGN.md`](../DESIGN.md) "Describe Pictures") is a
picture screen (above) whose answer is a sentence: no compare view, no actions to other screens, and no result
of another screen comes here. `focusAfterDoneId` is the Copy button.

- **The box** `#describe-text` shows `description_by_user`, else `info.description`. `writtenText` is what the
  page last put there: a different text was typed, and no redraw replaces it.
- **Saving**: `saveTyped` runs at `change`, at Enter, before another result shows and at `webui:route`. It
  joins the lines with spaces and posts to `/api/describe/<id>/description` for the result shown at that moment;
  an empty box and "Restore original" send `null`. `lastSave` puts the requests in a row, so the last text stays.
- **Failures**: `unsaved` holds, per result, a text that is on its way or was refused. A refused text comes back
  in the box with its reason, also after another result was shown, and Enter sends it again.
  `webui.askBeforeUnload` asks while a text is not saved.
- **Save all as CSV** waits for `lastSave`, then reads `GET /api/outputs/describe?limit=200`, the most the server holds.
  A refused text goes into the file as typed.
- **Use in Image** calls `webui.imageScreen.takeText(text)` (`image.js`): the text goes into the description
  box, after a question when another text is there; nothing starts.

`client/js/csv-file.js` (`webui.csvFile`, loaded after `taskscreen.js`; Classify, Sort Texts, Label Texts from Examples, Make a Table from Texts, Predict a Column, Forecast a Column, Find Duplicates, Match Two Tables, Put Tables Together, Group Rows, Find Unusual Rows, Totals of a Table, Find Similar Photos, Find Photos by Words, Search by Meaning and Chat use it too): `save(lines, fileName, isQuiet)` saves UTF-8 with a
byte order mark and CRLF and announces it unless `isQuiet`; `quotedText(text)` quotes a text and puts `'` where a spreadsheet may read a formula
(`=`, `+`, `-` or `@` at the start or after `;`), because file, class and model names and descriptions are not trusted. `parse(text)` gives the rows of a CSV text as
arrays of fields, `null` when a quoted field has no closing quote. The separator is the one of `,`, `;` and tab that the first
line has most often outside quotes; without one there, each line is one field. Empty lines are left out, unless `keepsEmptyRows`.

## Transcribe

Transcribe (`client/js/transcribe.js`, [`DESIGN.md`](../DESIGN.md)
"Transcribe"): a tile "Transcribe" on Home, the navigation link "Text" and
the screen `#transcribe`, on the shared task screen (`task` `transcribe`,
output `kind` `transcript`, `POST /api/transcribe`). The sound is a file
choice (below, prefix `transcribe`, `uploadPath` `/api/uploads/audio`, no
paste); Record hands its file to the same choice (see "Sound recorder"). A file above 1 GB is refused before it is read. Choosing reads the
file with `decodeAudioData` of an `OfflineAudioContext` at 16,000 Hz, which
resamples while it decodes, so the length (`AudioBuffer.duration`) is known
at once and checked before any upload: at most 2 hours (`KEPT_SECONDS`, or the
model's `limits.seconds_max` when that is longer) and at least a tenth of a second; a file the browser cannot decode
gets "This sound file cannot be read by this browser. Choose another file.".
The choice then keeps only one `Float32Array`, per sample the average of all
channels (only the length for a longer sound); the decoding, mixing,
WAV writing and length text are the shared `webui.soundFile` (below). Pressing Transcribe
("Preparing the sound…") clamps the floats to -1..1, multiplies by 32767 and
writes a 16-bit PCM WAV with the 44-byte header; then "Sending the sound…" and `POST
/api/uploads/audio`, then `POST /api/transcribe` with `upload`, `name`,
`language` (only when one is chosen), `task` (only when the model's
`limits.can_translate` is true; all sections of a recording get the same) and `model`. The language select is
"Detect" (value `''`) and the model's `limits.languages` sorted by `name`; the
form remembers `task` and `language` (a remembered or reused code waits until the
languages are here). The progress text is the job's `detail`. The result
shows the file's name, the whole text (read from the output's `url`; a reply
for an output no longer shown is dropped), the language with ", detected",
the length, the model and the time taken, and the note of `renderResultNote`: a sentence each for
`info.cut_part_count`, `info.left_out_part_count` and `info.repeated_part_count` above 0; "Copy text"
uses `webui.copyText`, "Speak" `webui.speakScreen.takeText` and "Ask in Chat"
`webui.chatScreen.startWithText`; all three use the text also while the times are
shown. "Translate…" calls `webui.translateScreen.takeTranscript(output, text)`, which returns why it cannot, and
`languageReason(output)` disables it. The focus goes to the text after the job. Reuse
settings writes the language and the task (a text without `settings.task` is in the
spoken language) and selects the model when it is on disk;
`#transcribe-reuse-note` says that the sound is not kept. A row
(`tpl-transcript-row`) shows the name, `info.preview` and the length, with
"in English" for a translation; `renderSearchedRow` puts an excerpt in place of a preview
whose first 60 characters (what a phone shows) lack the word.

`#transcribe-part` offers "Whole recording" or "Part" with From and To, once the sound
and the limits are known. `presetPart` chooses Whole, for a sound over
`limits.seconds_max` too, with From and To at the longest part from the start; limits that arrive later preset
again unless the user has changed the part (`isPartChosen` of the item). `chosenPart`
reads the boxes (`parseClock`) and gives the samples to send and the reason
Transcribe waits. `requestBody` takes the part once, at Transcribe: `fileToSend` writes only its
samples, and the request gets `part_start_seconds` and a `name` with the range
(`partName`: "interview (10m00s-20m00s).m4a", whole seconds, the base shortened to keep
255 characters). A whole sound within the limit sends neither. The part belongs to one sound: it is not in the saved form and
Reuse settings does not restore it.

A whole sound over the limit goes as sections (`sectionsOf`), one job each, in a named run
of the task screen (see "Several jobs from one submit"). Each section but the last ends in
the last 60 seconds before the limit (a sixth of a limit under 6 minutes), at the centre
of the quietest half second, tried every tenth of a second; of equally quiet ones the
last counts. Two hours give at most 14 sections. `requestBody` sends the first section;
the entries keep the samples, so another sound can be chosen meanwhile, and build each WAV
at its turn. Each request has the fields of a part and `recording` with a new id. A failed
or refused section does not stop the others, and the end names it; Stop keeps the
finished texts.

`sectionedRun` keeps the last such run (sound, settings, model) until another Transcribe or another choice. At each
`webui:outputs` while no job is shown, `readMissing` reads the list of texts and `transcriptJoin.missingParts` gives the parts
without one, for `#transcribe-missing`. A press (`sendMissing`) reads the list again and sends those sections through `sendBody` as
a named run with the same `recording.id`, so "Save whole recording" joins old and new texts.
`tests/transcribe-missing.js` checks this.

Several sound files (`webui.createFileSeveral`, see [Picture screens](#picture-screens-clientjspicture-screenjs)): each file is
decoded after the choice for its length alone, because the CSP lets no media element open a chosen file, and
again at its turn (`listBody`). `requestBody` makes one `run` object per submit with the language, the task, the
limit, the number of texts so far and `sound`, the one decoded sound. `sectionsOf` cuts it with a new
`recording.id` for each attempt, `listFollowers` gives its other sections, and `releaseSound` drops the samples once
the last section is made or `release` is called. The server holds 200 texts, so a run makes at most 100
(`RUN_TEXTS_MAX`): `listProblem` checks the estimate of `textCountOf` at Transcribe, `listBody` the real number
before it uploads. `sentItem` is null for a list, so the times of its texts are plain lines.

"Save whole recording" (`saveWhole`) reads the list of texts at the press, so it needs
nothing from the run, and all files before it saves. `client/js/transcript-join.js`
(`webui.transcriptJoin`, loaded before `transcribe.js`) joins them: `entriesOf` groups by
`settings.recording.id` and orders by `part`; missing parts become one entry without an output, from
the end of the section before to the start of the next one or to `recording.seconds`.
`joinSubtitles` adds `part_start_seconds` to the times lines in whole milliseconds,
ends each cue at the latest with its section, and numbers SRT cues anew. An empty
`info.preview` means a section without speech, which adds nothing.

"Show times" reads the output's `vtt_url` on first use and parses only the VTT the
server writes ([`API.md`](API.md#transcribe) "Subtitles"); cue text goes in as text,
never as HTML. `parseCues` ([Subtitle cues](#subtitle-cues-clientjssubtitle-cuesjs)) adds the output's `settings.part_start_seconds`, so the lines show and
play the place in the chosen sound. A reply for an output no longer shown is dropped. `requestBody`,
`onStarted` and `onDone` note which chosen sound a finished text came from
(`itemsByOutput`, for sections by `settings.recording.id`); the lines are buttons only while that same choice stands and the
recorder is idle, so `renderTimes` runs on every change of the choice and the recorder.
`shownText` and `shownTimes` belong to a file's URL, which changes with each correction;
a 404 (corrected again or deleted from another page) reads the list again.
Pressing a line calls `playFrom`, also when the player is paused; the slider only
moves a paused player. When `AudioContext.resume()` is rejected, the player pauses at
the line's time and `#transcribe-times-error` says so.

`client/js/transcript-edit.js` (`webui.createTranscriptEdit`, loaded before `translate.js` and `transcribe.js`)
is the one dialog "Correct text" of both screens, each with its own configuration; here over
[`/api/transcribe/<id>/lines`](API.md#get-apitranscribeidlines-post-apitranscribeidlines).
It keeps its own output, so a job that ends meanwhile can change the screen. `transcribe.js` gives it
the player and `refreshRecent`, which after a save brings the new files to the screen; the dialog closes after that.
After `transcript_changed` (`staleCode`) or an error of `webui.isUploadRetryable`, `failureText` reads the lines again: when they are
the sent ones, the save counts as done; with the old `revision` it can be sent again; otherwise Save stays disabled. The
typed text stays in every case.
When the answer has `keep_limit_reached`, `onKeepLimit` of `transcribe.js` shows `#transcribe-keep-note`; `renderKeepNote` hides it
once the output is marked Keep, its original text is back or the user opens another text. After a lost answer
only "The corrections were saved." is announced, and the Keep button shows the state.

The [sound player](#sound-player-clientjssound-playerjs) plays the decoded samples. The chosen recording counts as unsaved until Save recording is
pressed; Transcribe does not change that, because the server does not keep the
sound. While it is unsaved, `takeFiles` of the file choice and Record ask with
`webui.confirm` before they replace it.
After Replace, `transcribe.js` holds the recording until
the new sound is accepted; `onSettled` of the file choice chooses it again after
a refused one, and `#transcribe-record-note` says why.
From 5 seconds on, `cancelRecording` asks before it discards a running
recording; one that ends during the question is kept, even after Discard.

## Translate

Translate (`client/js/translate.js`, [`DESIGN.md`](../DESIGN.md) "Translate") is the shared task screen with
`task` `translate` and output `kind` `translation`. Its model choice chooses the languages: `choiceName` in
`checkpoints.js` labels a model of this task with the catalogue's `variant`. The text limit is
`limits.max_text_chars`, and `defaults.source_language` gives the text box its `lang`. The result comes whole from
the output's `settings.text` and `info.translation`, which `outputSearchText` searches too; every text goes in with
`textContent`. `Intl.DisplayNames` names the languages.

`takeTranscript` puts a text of Transcribe in place of the typed one (`transcript`, also in the saved form) and the
request names it by its id, so the server takes its current text. `textLanguage` is English for a transcript with
`settings.task` `translate`, else `info.language`. `fitModel` keeps the chosen model when it translates from that language, else
selects one on disk. While none is on disk and the screen shows, it pins one with `store.pin`, so that the checkpoint panel
offers it. The catalogue does not tell a model's languages, so `modelsWithLanguage` reads the details of
all translation models, only for a transcript. The user can then choose another model; the submit reason says when it does not fit.

`takeFiles` takes the chosen or dropped file; the text of a [Word](#word-files), TXT or MD file fills the text box. `subtitles` holds the cues of a subtitle file, never together with `transcript`; it
is not in the saved form, because films would fill `localStorage`. `subtitlesReason` checks the limits of the server first: its
refusals count the cues sent, not those of the file, and a request over 1 MiB gets only a general one. `fileSerial` drops a file
whose reading ends after another choice. `#translate-file-wait` is apart from `#translate-file-error`, so that it goes with the job.

"Correct text" is the dialog of [`transcript-edit.js`](#transcribe) over
[`/api/translate/<id>/text`](API.md#get-apitranslateidtext-post-apitranslateidtext). `languagesOf` makes it show the originals; the answer
decides between lines and one box.

## Sort Texts

`client/js/sort-texts.js` ([`DESIGN.md`](../DESIGN.md) "Sort Texts") has the categories, the rows and the CSV file; the
rest is `webui.textJob` below. It is not a shared task screen, because a stopped job also has an output. Routes:
[`API.md`](API.md#sort-texts).

- `categoriesProblem` gives the submit reason, with the lengths counted as the server counts them.
- `is-just-corrected` keeps a row that is no longer unsure in the filtered table until the filter changes.
- `percentOf` rounds down, so a row that counts as unsure (`UNSURE_BELOW`) never reads 50%.

### Text list

`client/js/text-list.js`: `webui.textList.create(prefix, {screen, onChange, doneWord, smallerHint, blankRowWords})` drives the elements
`#<prefix>-input`, `-file`, `-column` and so on. `texts()` are the lines of the box or the column of the file, blank ones left
out. A `.csv` or `.tsv` file is read with `webui.csvFile.parse`, a `.xlsx` or `.xlsm` file as an [Excel file](#excel-files), any
other file by its lines, up to 20 MB. While a file or a sheet is read, `problem` gives "Reading the file…".
`readFile` gives its `columnCount` up to the last column with a cell that is not blank, also in the first row, so a column with
only a name counts; the rows can have blank cells behind it. It refuses a table of more than 16,384 columns. `webui.textList.readText(file, maxMegabytes, formatName)` is the size and UTF-8 check alone. `takeFiles(files)` reads a file as if it was dropped. `problem(limits)`
is the submit reason about the texts. The owner calls `update()` once at the start.

With "Keep the other columns" (`#<prefix>-keep-columns`, for a table of 2 or more columns) `source()` is the whole file, without empty columns at its end, as
[`API.md`](API.md#source-of-a-list) describes it, else `null`; its cells are not trimmed. `problem(limits)` then also has the limits of the source.
Find Duplicates and Search by Meaning send its `columns` and `rows` with `column()`, the place of the column with the texts, and `columnName()`; `fileName()` is '' for typed texts.

### ZIP and XML

`client/js/zip-xml.js` (`webui.zipXml`) reads the ZIP file and the XML of Excel and Word files without a library. `open(bytes, words)`
gives `scanPart(name, isUncounted, onStart, onText, onEnd)` and `relationsOf(partName)`; `words` are the sentences of the caller for a damaged file, one that is
too large and a browser that cannot unpack. `oldContainerKind(bytes)` tells an old Office file and one with a password.

- **Limits**: 64 MB unpacked per part, 100 MB for all parts together (an `isUncounted` part does not add to it), 8,192 characters of attributes per tag.
  The unpacked bytes are counted; the size that the file states is not used.
- **XML**: `scan` goes through the text of a part, compares names without their prefix, refuses `<!DOCTYPE` and lets the page react every 40 ms.
- **Refusals**: `refusal(text)` makes an error with a sentence for the user; `refusalOf` turns any other error into that of a damaged file.

### Excel files

`client/js/xlsx-file.js` (`webui.xlsxFile`, loaded before `text-list.js`) reads the parts of the file with [`zip-xml.js`](#zip-and-xml).
`read(bytes)` promises `{sheets: [{name, isHidden}], rowsOf(sheetPos)}`, the worksheets only; `rowsOf` promises the cells as texts.

- **Limits**: 100 MB unpacked for the shared parts and one sheet, 1,000,000 filled cells with 100 million characters, 20,000,000 cells for
  the filled rows times the width.
- **Cells**: whole numbers with every digit, and with the leading zeros of a number format of zeros only (`01234` for 1234 under `00000`), others with 15 digits and a decimal point; `TRUE`, `FALSE`; errors such as `#N/A`; the stored result of a formula; a sheet
  with a formula without one is refused, because its cells would look empty. The number format of the style (`dateKindOf`) decides whether a number is written as `2024-01-31`, `2024-01-31 14:05:00` or
  `14:05:00`, so every date of a column looks the same. Elapsed time (`[h]:mm`) stays a number of days.
- **Refusals** are the sentences at the top of the script; any other error means a damaged file.

`readFile` gives such a file as a table with `decimalMark` `.`, `sheets`, `sheetPos` and `readSheet(sheetPos)`, which promises the same file with
another sheet. Hidden sheets are left out unless there is no other. The first sheet with a text is chosen for which
`refuse(file)` of the screen does not throw: Predict a Column and Forecast a Column pass over one with too many columns, and a fill file over one
without the columns of the predictor. When none is left, the first refusal is shown. Empty rows between others stay.
`drawSheets(prefix, file)` fills `#<prefix>-sheet` and hides its box for fewer than two sheets. A sheet that is refused leaves the one before, and
the screens drop a sheet or file read before the last choice.

### Word files

`webui.textList.readDocument(file, maxMegabytes)` promises the text of a file for Chat, Translate and Speak, by the extension of its name: `.docx` and `.docm`
with `client/js/docx-file.js` (`webui.docxFile`), up to 20 MB, any other with `readText`. `documentRefusal(name)` is the
sentence for `.doc`, `.pdf`, `.odt` and `.rtf`, else ''; Home shows it too.

- **Read**: the main part of the document. A paragraph ends with a line break; three or more in a row become two. A table row is one line, with a tab between
  the cells and spaces inside a cell, also for a table in a cell; a row without text is left out. A text box is a block of its own.
- **Skipped**: text deleted or moved away in tracked changes, the second copy of a text box or emoji (`Fallback`), pronunciation (`rt`), field codes, headers, footers,
  footnotes, comments, list numbers, pictures and all formatting.
- **Refused**: more than 2,000,000 characters, a document without text, and what [`zip-xml.js`](#zip-and-xml) refuses. The sentences are at the top of the script.

### Excel files written

`client/js/xlsx-write.js`: `webui.xlsxWrite.save(rows, fileName)` saves the rows of a [kept table](#kept-tables) or of a table in a Chat answer as a workbook with one sheet, "Table",
and rejects with the sentence to show when a sheet cannot hold them.

- **ZIP file**: the parts are not packed, so the file is several times as large as the CSV file.
- **Cells**: texts are inline strings, so `=1+1` is no formula and needs no apostrophe. Line ends become LF; characters that XML forbids and
  halves of surrogate pairs are left out; `_x000D_` is written as `_x005F_x000D_`, which Excel and `xlsx-file.js` read back. Empty cells are not written.
- **Large tables**: the sheet is made in parts, and the page can react every 40 ms. Until the file is saved, "Save as Excel" has `aria-disabled` and ignores clicks.

### Text job

`client/js/text-job.js`: `webui.textJob.create(prefix, options)` is the rest of a screen that sends such a list to a chat model
(`store.selected('chat')`), on the [table job](#table-job). Submit posts the model, the texts, their `source()` and `settings()`; its reason is
the model's, the texts', then `settingsProblem(limits)`. `words` has the sentences that differ. `draw(table)` draws a table and
returns its detail line, `savedRows(table)` gives the rows to save; for a table with a `source` it calls
`webui.textJob.sourceSavedRows(table, newNames, newCells)`, which puts the new columns behind those of the file. `start()`: the screen calls it once, when its own fields are there.

`webui.textJob.createEntries` keeps the rows of fields (categories, columns): add, remove with the focus on the next row, the
least and the most. `reuse(items, current, write, opener)` fills them from another table and asks first when they hold other
entries.

### Table job

`client/js/table-job.js`: `webui.tableJob.create(prefix, options)` starts one job of a kind, follows it and shows its saved
table. The options are described at `create`.

- **Limits** come from `GET <path>` when the screen first shows; `problem(limits)` gives the submit reason.
- **Screen state**: `generating` during a job, else that of the option `idleState()`, or `ready` without it.
- **Start**: `send(request)` posts what `request()` promises and promises whether the program took it. `sizedRequest` makes such
  a request and refuses a body above the limit of the route.
- **Job**: `newestJob` follows the newest `jobKind` job of `webui.jobs`, so a reload and another tab show it too.
- **Tables**: a [kept table](#kept-tables) lists them. At the end of a job the screen shows the table of that job.
- **Restart in the middle of a run**: `lostRun` waits for the next list of the saved tables. `settleLostRun` shows the table that
  the ending program saved (made after the start of the run, and `isOutputOfRun`), and tells `onLostRun(isSaved)`.
- **Tables from other screens**: `acceptTables(takeFiles)` registers the screen in `webui.fileTargets`, busy while its job is
  sent or active. Find Similar Photos and Find Photos by Words do not call it, because they take photos.

### Kept tables

`client/js/kept-table.js`: `webui.keptTable.create(prefix, options)` shows one of the saved tables of an output `kind` in
`#<prefix>-result`, with the list `#<prefix>-saved`, Save CSV, Save as Excel, "Use in…", Rename, Keep and Delete. The options are described at `create`; `noun` is the word for a table in its sentences.
It is not the shared task screen, because a stopped or failed job also has an output. The screen calls `start()` once,
`render()` at each drawing, `showJob(job)` at the end of a job and `onRestart()` on `webui:server-restart`.

- **List**: `refresh()` reads `GET /api/outputs/<kind>?limit=200` at the start, after each ended job of the kind (also of
  another tab), after each change and when the connection is back. It then fires `webui:outputs`. The entry in
  `webui.taskScreen.resultLists` is that of a task screen; its `saveFile` reads the table and saves the CSV file.
- **Table**: `current` is the item to show, `drawn` what the page shows. `readCurrent` reads `output.url` once the screen shows,
  and again when `versionOf(item)` (address and correction revision) changes. Until `current` is drawn the table before it stays
  and its buttons are disabled. A table that cannot be read gives the reason and leaves the one before.
- **Address**: as on a task screen; a table the user or a run chose takes its place (`leaveLink`).
- **Change of the drawn table**: `sendChange(change)` posts it with the revision of the drawn table, puts it into that table with
  `change.take`, and updates the list and the mark Keep. After 409 `reread` reads the list and the table; when the table then has the
  same change (`change.hasChange`), an earlier try whose answer was lost had arrived, and it counts as saved. Otherwise it rejects with
  `change.changedText`, or, without one, resolves with ''.
- **Correction**, only with the option `cell`: `client/js/cell-edit.js` (`webui.cellEdit`) turns the cells made with `createButton` in `#<prefix>-rows` into
  fields; the option `cell(table, row, column)` describes one. `correctCell` posts it
  ([route](API.md#post-apisaved-tableskindidcell)) with `sendChange`, puts the row of the answer into `drawn`
  and has only that row drawn (`drawRow`). A table drawn again keeps its scroll
  position and the focused cell. Tables not on the server's disk have no buttons. A changed field
  must be saved or cancelled before another cell or saved table; when a run or an address shows another table the page says that
  the correction was not saved, and `webui.askBeforeUnload` asks while a field is changed.
- **Not on the server's disk**: an item with `output` null. `readUnsaved` holds the rows of each ended job with
  `result.save_error`, read by the option of the same name; `add(table, reason)` takes rows that only the page has.
  `webui.askBeforeUnload` asks until such a table is saved as a file.
- **Saved files**: the option `savedRows(table, output, isFromResults)` gives the heading and then the rows as cells `{csv, value, text}`: the field of the
  CSV file, the text or number of the Excel file, and the unchanged text for "Use in…". `textCell`, `plainCell` and `numberCell` of `webui.csvFile` and `fileCell` of
  `webui.csvTable` make them, `webui.csvFile.linesOf` joins the CSV lines. Results saves CSV only.
- **"Use in…"** (`#<prefix>-use-in`, a copy of `tpl-use-table-in`; not with the option `hasNoUseIn`): `useIn` gives `savedRows`
  and the user's name or `csvName` to `webui.fileChoice.openTableIn(targetPrefix, rows, shownName, fileName)`, which Chat uses too. It makes a
  `.tsv` file of the `text` of the cells (`webui.csvFile.tsvOf`) with that `shownName` and gives it to `webui.fileTargets[<screen>]`
  ([Home](#home)) once that screen shows, or returns why not: no rows, or the `busyText` of the screen. The screen finds the decimal mark and reports a file it cannot use.

## Make a Table from Texts

`client/js/text-table.js` ([`DESIGN.md`](../DESIGN.md) "Make a Table from Texts",
[`API.md`](API.md#make-a-table-from-texts)) has the columns, the rows and the CSV file on `webui.textJob`.

- **Rows while the job runs**: `live` holds them. Each update of the jobs whose `row_count` is above the rows held reads
  `?from=<rows held>`, one request at a time and only while the screen shows; an answer for an older `live` is dropped.
- **At the end** the saved table takes the place of the live rows at the same scroll position. Until it is read the live rows
  stay.
- **Without a saved table** (a killed program, or a table the server no longer has) the live rows become a table that only the
  page has (`addOnlyHere`), so they can still be saved as a file.
- `cellValue` gives the user's value, else the model's; the table and the saved files use it. `webui.cellEdit.numberText` writes a
  number without an exponent.

## Search by Meaning

`client/js/search-texts.js` ([`DESIGN.md`](../DESIGN.md) "Search by Meaning", [`API.md`](API.md#search-by-meaning)) has a
[text list](#text-list) and the question on the [table job](#table-job), and draws the results.

- The download panel is that of `checkpoints.js` (`attachPanel('search')`). `idleState` gives the availability of the model, so the
  table job does not hide the panel. The results also show without a model.
- Every search sends the whole list again; the server computes only the question when the list is the last one.
- `savedRows` puts the rank and the score before the columns of the file and the closest passage behind them.

## Predict a Column

`client/js/predict-column.js` ([`DESIGN.md`](../DESIGN.md) "Predict a Column", [`API.md`](API.md#predict-a-column)) has the
column to predict and the result on the [table job](#table-job); training and filling another file are jobs of one kind.
`trainingTable` is the file for the training, a [typed table](#typed-table); `fill` is the one for a stored predictor.
`formProblem` and `fillProblem` check what the server checks, so that a wrong table is told before it is sent.

"Try your own values" (`trying`) belongs to the drawn table: `renderTryFor` starts a new one when another output is drawn, and a
reply for an earlier one is dropped. Its fields come from `encoder_url`, their first values and number ranges from the table.
`fieldNote` tells what the encoder says about a value ([fields](API.md#predict-a-column)); `<id>/try` gets only the columns of the
encoder. A category is a `select`, because a `datalist` shows only the values that match a filled field.

### CSV tables

`client/js/csv-table.js` (`webui.csvTable`) reads the rows of `webui.textList.readFile` as a table:

- `create(file, hasHeader, keepsSpaces)`: the cells, trimmed without `keepsSpaces`, rows of empty cells left out (in a file with one column they stay, as gaps), `rowNumbers` with the place of each row in the file, and names the server takes (not empty, no two
  equal, at most 200 characters). The same first line always gives the same names, because a predictor finds its columns by name.
  Its time grows with the number of cells, whatever the names.
- **Too many columns**: `takeFiles` of the typed table and of Forecast a Column, and `takeFillFiles`, refuse a file by its `columnCount` before `create`: above
  `max_columns` of the server (50 until it is read) in a typed table, above 1,000 in Forecast a Column. The file chosen before stays.
  A fill file also keeps an empty column at its end that the predictor needs as "Column 3".
- `decimalOf(table, columnPositions, file)`: the mark for the whole file. An Excel file has its `decimalMark`, `isFixed`, and `renderDecimal` hides the choice. Columns, then cells, such as 3.5 or 1.234,5 decide
  (`hasDecimals`), else cells such as 1,234,567, but not an address such as 192.168.100.200. 1,234 alone decides nothing, and then a file with ";" between its fields has the comma. `decimalNote` is the sentence about it.
- `isNumber(text, mark)` and `numberOf(text, mark)` read what the server reads as a [number](API.md#post-apipredict-column), also with
  thousands separators. The cells go to the server as the user wrote them.
- `describeColumn`: the suggested type and note of a column for one mark.
- `datesOf(cells)`: null for cells that are not all dates in one format of `DATE_FORMATS`, and when they leave open which row is the
  newest; else their order and, with an equal step in time or months or one row per working day (Monday to Friday),
  `textAt(rowPos)`, the date of any row in the same format. `3/4/2020` and `3/4/20` need a column that proves which number is the
  day. Texts that may be something else need at least 3 rows and `isProven`: `20251101` rows that all go one way, `2025` an equal
  step without an empty cell, `Mar-25` an equal step below 12 months. Two-digit years are 1970 to 2069; month names are English. All
  times count as UTC, so the time zone of the computer changes nothing. A clock set back by an hour, at most once a year, keeps the order.
- `dateReadingsOf(cells)`: for a column that the user calls dates, every format that reads all filled cells, without the proof, the order
  or the two different dates that `datesOf` needs. `keyAt(rowPos, by)` gives the day, month or year as written, whatever its time zone;
  `order` names the parts, such as `day-month-year`.
- `readCsv`, `wireFileInput`, `fileNote`, `renderDecimal`, `amountText` and `addCell` are parts that the screens share.

In the CSV file `csvField(cell, mark)` writes a cell that is a number without the apostrophe of `webui.csvFile.quotedText`. A number with
thousands separators is a text in both files.
`fileCell(cell, mark)` is such a cell for both files of a [kept table](#kept-tables). In the Excel file it is a number when it has at most 15 digits, no leading zero
or "+", and an exponent only behind a decimal mark or with a minus. `fileCellMaker(rows)` is for a table whose mark nobody chose:
`decimalOf` finds it, and without `hasDecimals` a cell with a mark such as `1,234` stays a text.

### Typed table

`client/js/typed-table.js`: `webui.typedTable.create(prefix, options)` is one CSV or Excel file of a form, with its sheet, the box for the
column names, the decimal mark and a type per column (template `tpl-typed-column`). The options are at the top of the file.

- It draws itself after each change, then calls `onChange`. Before the columns of a new table are drawn, `onTable` lets the owner
  choose what depends on them. After a change of its own, such as `setType`, the owner calls `render()`.
- The owner builds the submit reason from `fileProblem()`, `tableProblem(limits)` and `inputProblem(limits, columnLeftOut)`, with its own
  reasons between them. `rowsProblem(limits, minDifferent, tooFewText)` counts the rows and the different rows as the server does,
  for Group Rows and Find Unusual Rows. Without `max_values` in the limits, a category can have 50 values.
- `body()` has `name`, `decimal`, `columns` with their types, and `rows` of the request.
- A file read before the last choice is dropped. A file or sheet that is refused leaves the one before.
- The form takes a table pasted, or a file dropped, anywhere on its screen, unless `takePasted` or `isAcceptingDrop` of the owner says otherwise:
  Predict a Column sends both to the panel for another file while that panel is open. `takeFiles(files)` always fills the form.
- For a saved table with typed columns, `webui.typedTable` also has `drawHead` and `addCells`, which draw it, `savedRows`, `addedNames`
  and `saveNote` for the columns that Save CSV adds, and `detailText`. `request` promises what the [table job](#table-job) posts.
- `refuseManyColumns`, `sizeProblem` and `numberProblem` of `webui.typedTable` also check a file without the form, as `fill` of Predict a Column.

### Table file

`client/js/table-file.js`: `webui.tableFile.create(prefix, options)` is one CSV or Excel file of a form, with its sheet, the box for the column
names, the column that the job reads and `problem(limits)`, the submit reason. The options are described at `create`.

- The file is read with `keepsSpaces`, so the cells that `body()` sends are those of the file.
- A file read before the last choice is dropped. A file or sheet that is refused leaves the one before.
- `onChange` runs after each change of the table or the column. The owner sets the columns that the user did not choose
  (`isColumnByUser`, `setColumnPos`), then calls `render()`. With `noColumnText` the user can also choose no column (`NO_COLUMN`). `describeColumns()` and `webui.tableFile.firstColumn` help to suggest them.
- `takeFiles(files)` reads a file as if it was dropped. `clear()` forgets the file, and one that is on its way. A file dropped on a drop area inside another one goes to the inner one only
  (`webui.fileChoice.wireFileDrop`).

### Prediction text

`client/js/prediction-text.js` (`webui.predictionText`) has the sentences about the quality of a small network from the `info` of its
output: `scoreText`, `qualityText`, `leftOutText`, `hasPredictor` (the output keeps its network) and `renderPredictorNote`, the link from a
filled table to the one it was learned in, inside a sentence of the screen. `qualityText` takes the sentence why the network may be no better than always the same answer. From a share of
`REPEATED_SHARE` rows with a repeated text on (`info.held_out_repeated_rows`), `scoreText` says so and does not call the rows unseen.

## Forecast a Column

`client/js/forecast.js` ([`DESIGN.md`](../DESIGN.md) "Forecast a Column", [`API.md`](API.md#forecast-a-column)) has the file, the
form and the result on the [table job](#table-job). `seriesOf` makes the rows to send: oldest first, from the first to the last
number, each with its row number in the file; its `labelAt(step)` names a row to forecast by the date the file already has, the next date, or
"+1". The dates tell which row is the newest, else `newestRow`, the answer of the user; `chooseLabel` suggests also a column of unread dates,
so that the question shows. Without labels, `newestRow` is the last row unless another column `mayHaveDates`. `formProblem` checks what the server checks, because the server can only count the rows sent.

`client/js/line-chart.js` (`webui.lineChart.create(box)`) draws the chart: `draw(data)` makes an `svg` with `webui.svgElement`, as
wide as `box`, and a `ResizeObserver` draws it again when that width changes, also when a hidden screen is shown. `drawChart` of
`forecast.js` chooses the rows and writes the `aria-label` with the last number and its range. Colours are classes of `webui.css`.
[Chart from a Table](#chart-from-a-table) uses its `drawAtEachWidth`, `valueAxis`, `roundStep` and `textMeasure`.

## Find Duplicates

`client/js/find-duplicates.js` ([`DESIGN.md`](../DESIGN.md) "Find Duplicates", [`API.md`](API.md#find-duplicates)) has a
[text list](#text-list), the groups and the ticks on the [table job](#table-job). Without the other columns it sends one column, with its name in the file or "Text".

- `ticksByOutput` holds the ticked rows of each output, so they stay when another table shows. `savedRows` leaves
  them out, but not when Results saves the table, because the ticks do not show there.
- `addGroups` and `addMembers` append the next groups and rows and leave those on the page; ticks and warnings are
  counted over the whole table, also for rows that are not drawn.

## Match Two Tables

`client/js/match-tables.js` ([`DESIGN.md`](../DESIGN.md) "Match Two Tables", [`API.md`](API.md#match-two-tables)) is on the
[table job](#table-job). Each of the two tables is a [table file](#table-file).

- `chooseKeys` sets the key columns that the user did not choose, after each change of a table.
- `rejectedByOutput` holds the rejected rows of each output, so they stay when another table shows. `savedRows` leaves their
  matches out, but not when Results saves the table, because the ticks do not show there.
- `savedNames` gives the columns of the second table names that neither table has yet, where the first one has the same, and
  adds the names of the columns Match and Similarity (%), which `matchCells` fills.
- `shown.positions.unused` holds rows of the second table, the other kinds rows of the first one. `renderUnused` finds them
  from `matches` and the rejected rows, again after each tick; `saveUnused` saves them.

## Put Tables Together

`client/js/stack-tables.js` ([`DESIGN.md`](../DESIGN.md) "Put Tables Together", [`API.md`](API.md#put-tables-together)) has a list of files,
which it reads one after the other, and the result on the [table job](#table-job).

- `columns` are the columns of the result. `picks` of a file maps their ids to the positions in its table; a missing one has no entry.
  `matchColumns` fills only what is free, so it never changes a choice of the user. `leftOutKeys` holds names, for all files.
- `drawPart` draws a part of the form only when what it shows changed, and gives the focus back by id. So a click right after a typed
  name still meets its button. `renderGrid` sets the selects in place.
- `changedCell` follows `CellWithDecimalMark` of the server, so that the page can count the cells that stay. `markStats`, `datesOf` and
  `columnSize` look at one column of a file once (`cached`). `writtenMark` finds the mark of amounts with a unit, for the warning of
  `mixedMarksNote`.
- `changesByJob` keeps the sentences about the decimal marks for the result, by the job that `onSent(job)` gives. The server saves only
  the number of changed cells, so a reload loses them.

## Group Rows

`client/js/group-rows.js` ([`DESIGN.md`](../DESIGN.md) "Group Rows", [`API.md`](API.md#group-rows)) has a
[typed table](#typed-table) and the cards of the groups on the [table job](#table-job).

- `columnParts` gives the words for one column of a card from `whole` and `groups[].columns` of the table.
- `saveName` posts the names of all groups with `sendChange` of the [kept table](#kept-tables), one request after the other. Only
  names change on the server, so `drawTable` leaves the cards of a table that is read again and draws the names only (`drawNames`);
  a name that is being typed stays.

## Find Unusual Rows

`client/js/unusual-rows.js` ([`DESIGN.md`](../DESIGN.md) "Find Unusual Rows", [`API.md`](API.md#find-unusual-rows)) has a
[typed table](#typed-table) and the ranked rows on the [table job](#table-job).

- `drawRows` draws the first 10 or 50 rows of `order`; `markCell` frames the cells of `standing_out`.
- `.unusual-rows-cell` is positioned, so that its hidden words scroll with the table and do not widen the page.
- `savedRows` adds the rank, the score and the cells that stand out to every row of the file.

## Totals of a Table

`client/js/table-totals.js` ([`DESIGN.md`](../DESIGN.md) "Totals of a Table", [`API.md`](API.md#totals-of-a-table)) has a
[table file](#table-file) and the totals on the [table job](#table-job).

- `chooseColumns` suggests the columns from the first 1,000 rows (`describeColumns` of the table file). Only the chosen column is read as dates in every row (`dateReadingsOf`).
- `questionOf` groups the readings that give the same periods, with the first cell that tells the groups apart, and a further cell
  when one is not enough. The answer is a set of readings, so an answer about the year does not decide the month.
- The page trims the cells, because the server keeps non-breaking spaces, and sends periods as `2025-03`.

## Chart from a Table

`client/js/chart-table.js` ([`DESIGN.md`](../DESIGN.md) "Chart from a Table") has a [table file](#table-file) with constant limits, reads
the numbers and gives them to `client/js/table-chart.js` (`webui.tableChart.create(frame)`), whose `draw(data)` is described there.

- `drawChart(data, width, measures)` makes the `svg` from its arguments alone, so it can draw at any width. The title, the legend and the
  whole chart are in the `svg`; the tip with the numbers of a row is an element beside it. Only `.table-chart-pointed`, the mark
  of the row at the pointer, does not belong in the saved picture.
- Colours, dashes, fonts and the edges of points are classes and `data-` attributes of `webui.css`, so the theme can change without a
  new drawing.
- `savedPicture()` draws the chart again at a fixed width, in a box with `data-bs-theme="light"` that is in the page only until the function returns, so
  nothing flickers. `writeStyle` writes the computed styles on each element, in SVG that office programs read: LibreOffice cuts off
  see-through texts, and not every program knows `paint-order`.
- `savePng` draws that SVG on a canvas from a `data:` address, because the Content-Security-Policy allows no `blob:` images.
- The screen has no job, so it registers in `webui.fileTargets` itself and is never busy.
- All points or bars of a column are one `path`, so 2,000 rows are quick to draw.

## Photo list

`webui.photoList.create(prefix, {limits, copyOf, onChange})` (`client/js/photo-list.js`) is the choice of many photos of Find Photos by
Words and Find Similar Photos. `problem(limits)` gives the submit reason, `pictures()` and `folder()` what the request needs.

- **Choice**: `chosen` holds the files, and after `startReading` the pictures of the request. Photos chosen before the limits are
  read wait for them, so the screen passes `startReading` to the table job as `onLimits`. A folder comes from an `input` with
  `webkitdirectory`; the name of a photo is then its path in the folder, and `nameToSend` keeps the end of a long one.
- **Reading**: `readPhoto` opens one photo at a time with `webui.imageChoice.readPicture`; `copyOf(bitmap, limits)` of the screen makes
  the small copies, and a photo for which it throws is left out.
- `thumbnailElement`, `namePartsOf` and `wordsElement` draw a photo of a result.

## Find Photos by Words

`client/js/find-photos.js` ([`DESIGN.md`](../DESIGN.md) "Find Photos by Words", [`API.md`](API.md#find-photos-by-words)) has a
[photo list](#photo-list) and the words on the [table job](#table-job), and draws the results. The download panel works as in
[Search by Meaning](#search-by-meaning).

- `middleSquare` draws the middle square of a photo, 224 x 224 pixels, over white; `jpegOf` lowers the quality until the JPEG is within
  the limit.
- The page makes each copy once and sends the same bytes with every question, so the server computes only the words of the next one.

## Find Similar Photos

`client/js/similar-photos.js` ([`DESIGN.md`](../DESIGN.md) "Find Similar Photos", [`API.md`](API.md#find-similar-photos)) has a
[photo list](#photo-list), the groups and the ticks on the [table job](#table-job).

- **Copies**: `smallCopies` draws a canvas of at most 160 pixels a side over white and makes the grey copy of 32 x 32 pixels and the thumbnail from that canvas, never from the large photo.
  `thumbnailOf` takes less quality, then fewer pixels, until the JPEG is within the limit, else ''.
- **Ticks**: `ticksByOutput` holds the ticked photos of each output, so they stay when another result shows. `savedRows` leaves the
  column Drop out when Results saves, because the ticks do not show there.
- All groups are drawn at once, since a result has at most 500 photos. The thumbnails are `data:` addresses.

## Make an Animated GIF

`client/js/animated-gif.js` ([`DESIGN.md`](../DESIGN.md) "Make an Animated GIF", [`API.md`](API.md#make-an-animated-gif)) has the list
of pictures and its order on the shared [task screen](#task-screens-clientjstaskscreenjs) (`task` null, output `kind`
`animated_gif`). The limits come from `GET /api/animated-gif` when the screen first shows; files chosen before wait for them.

- **Reading**: `readWaiting` opens one file at a time with `webui.imageChoice.readPicture`, which turns a photo by its Exif data,
  and keeps only a canvas no larger than the largest GIF. The list can hold twice as many pictures as a GIF, so that
  the user decides which to remove. A reading that "Remove all" overtook is dropped (`clearSerial`).
- **Request**: `gifSize` gives the size from the width and the first picture. `drawFrame` puts each picture whole on white, and
  `jpegOf` lowers the quality until the JPEG is within the limit.
- **Result**: the [GIF view](#gif-view) shows it.
- `settings.source.name` can come from another program: `sourceName` leaves out a name with text-direction characters, and
  `webui.taskScreen.cleanFileBase` makes the file name.

## GIF view

`webui.createGifView(prefix, isPosterWhole)` (`client/js/gif-view.js`) shows a GIF or its still picture in
`#<prefix>-result-image`, with the button `#<prefix>-motion`. `show(output)` takes the result to show; another result plays, or
starts with the still picture under `prefers-reduced-motion`. A hidden screen loads neither.

With `isPosterWhole` (Moving 3D Photo) the still picture is `poster_url`. Without it (Make an Animated GIF, whose poster has at
most 320 pixels a side) the poster shows until the GIF is loaded; `drawStill` then draws the GIF on a canvas, which always takes
its first picture.

## Label Texts from Examples

`client/js/label-texts.js` ([`DESIGN.md`](../DESIGN.md) "Label Texts from Examples", [`API.md`](API.md#label-texts-from-examples)) has a
[table file](#table-file), whose column is the one with the texts, a second choice for the labels, and the result on the
[table job](#table-job). The sentences about the quality are those of [Prediction text](#prediction-text).

- `chooseColumns` sets the columns that the user did not choose, after each change of the table or a column.
- `labelOf` cuts the same characters off a label as the server, so `countLabels` finds the same labels; `labelsProblem` checks
  them in the page before the table is sent.
- `shown.positions` holds the rows of each kind. A row of the table that the network labelled is in `filled`; any other row with a
  label is the user's.
- `fillFile` is a second table file, for the network of the drawn table; `chooseFillColumns` sets its columns.
- `trying` belongs to the drawn table: `closeTry` starts a new one when another output is drawn. `sendTry` drops an answer for an
  earlier table or for a text that is no longer in the box.

## Subtitles into a video

`client/js/subtitle-video.js` ([`DESIGN.md`](../DESIGN.md) "Add subtitles to a video") is the screen
`#subtitle-video`, on the shared task screen (`task` null, output `kind` `video_subtitle`,
[`POST /api/subtitle-video`](API.md#post-apisubtitle-video)) with a [video choice](#video-choice-clientjsvideo-choicejs)
that sends to `/api/uploads/subtitle-video`. "Add to a video…" on Transcribe and Translate calls
`webui.subtitleVideoScreen.openText(output)`; a video chosen for another recording is then cleared, but stays between a
transcript and its translation, and between translations of a subtitle file of one name (`isSameSound`, `originOf`). While
that video is being sent, its request keeps the text it started with, and the video is cleared after the answer
(`leaving`, `onSendingEnd`), unless its own recording was opened again. A text opened while Start still reads the texts again
ends that Start with a sentence, and nothing is sent. The dialog
"Correct text" covers that button, so unsaved corrections are saved or discarded first.

The saved form holds the text's kind (absent: `transcript`) and id and the choice "Whole recording" or "This section", so both survive a
reload. `readText` reads the list of texts when the screen shows, at each `webui:outputs` of the text's kind (a
section of a running recording is ready, a text is gone) and at Start; the server takes the
lines with their corrections. `chosenTexts` gives the texts to send, for a transcript: `transcriptJoin.entriesOf` without the
missing sections and those with an empty `info.preview`. The upload limit is a constant of the script, as no
route reports it; WebM and MKV files are refused by their name before they are sent.

## Check a Sound

Check a Sound (`client/js/sound-check.js`, [`DESIGN.md`](../DESIGN.md)
"Check a Sound"): a tile on Home, the navigation link "Check" and the screen
`#sound-check`, on the shared task screen (`task` null, output `kind`
`sound_check`, `POST /api/sound-check`) with a
[sound choice](#sound-choice-clientjssound-choicejs). "Set the loudness…" shows while
the chosen sound can go and calls `webui.soundLoudnessScreen.openFile(file)`.

`loudnessText`, `peakText`, `clippingText` and `voiceTexts` make the sentences from
the output's `info`; a figure that is null is left out, except a loudness that could not be
measured. The rows are `tpl-transcript-row` with the figures as the preview.
The result is a picture, but not one of the picture screens: it has no Enlarge,
Edit or Ask in Chat, and Home and Results show the tool's icon.

## Set the loudness

`client/js/sound-loudness.js` ([`DESIGN.md`](../DESIGN.md) "Set the loudness") is the screen
`#sound-loudness` (`data-parent-screen` `sound-check`), on the shared task screen (`task` null, output `kind`
`sound_loudness`, [`POST /api/sound-loudness`](API.md#post-apisound-loudness), `hasMp3`) with a
[sound choice](#sound-choice-clientjssound-choicejs). `openFile(file)` opens the screen and chooses the file, unless it
is the chosen one already; while another sound is being sent, it takes the file after that. The saved form holds the target; the file is lost at a reload.
The result player and the player of the chosen file pause each other, and leaving the screen pauses both.

## Cut a Sound

`client/js/sound-cut.js` ([`DESIGN.md`](../DESIGN.md) "Cut a Sound") is the screen `#sound-cut`, on the shared task screen
(`task` null, output `kind` `sound_cut`, [`POST /api/sound-cut`](API.md#post-apisound-cut), `hasMp3`) with a
[sound choice](#sound-choice-clientjssound-choicejs) and a [sound part](#sound-part-clientjssound-partjs).
`fileTargets['sound-cut']` takes a file from Home. `webui.soundCutScreen.openFile(file)` works as the one of
[Set the loudness](#set-the-loudness); `secondsMax` tells the other screens the longest sound Cut a Sound takes.

- `chosenCut(item)` turns the form into the pieces to join, in whole frames, or a reason why not. `cutWav` (the choice's
  `makeWav`) joins and fades them at the start of the upload, so the chosen sound can be cut again.
- The form is locked during the upload, so `requestBody` and `cutWav` see the same cut.
- `secondsMax` is 1,800 and `estimateFactor` 1.5, because the decoded sound stays in memory: 30 minutes of stereo at 48 kHz
  take about 690 MB.
- The buttons to the next screens are those of `webui.createSoundNextSteps` ([sound choice](#sound-choice-clientjssound-choicejs)).
- The saved form holds keep or remove; the file, From and To are lost at a reload.

## Reduce Background Noise

`client/js/sound-noise.js` ([`DESIGN.md`](../DESIGN.md) "Reduce Background Noise") is the screen `#sound-noise`, on the shared
task screen (`task` null, output `kind` `sound_noise`, [`POST /api/sound-noise`](API.md#post-apisound-noise), `hasMp3`, no
`playerId`) with a [sound choice](#sound-choice-clientjssound-choicejs). `fileTargets['sound-noise']` takes a file from Home.

- The result is heard with a [sound compare](#sound-compare-clientjssound-comparejs).
- The buttons to the next screens are wired by `webui.createSoundNextSteps` ([sound choice](#sound-choice-clientjssound-choicejs)).
- The saved form holds the strength; the file and Before are lost at a reload.

## Add Echo or Room Sound

`client/js/sound-effect.js` ([`DESIGN.md`](../DESIGN.md) "Add Echo or Room Sound") is the screen `#sound-effect`, on the shared
task screen (`task` null, output `kind` `sound_effect`, [`POST /api/sound-effect`](API.md#post-apisound-effect), `hasMp3`, no
`playerId`) with a [sound choice](#sound-choice-clientjssound-choicejs) and a
[sound compare](#sound-compare-clientjssound-comparejs). `fileTargets['sound-effect']` takes a file from Home, Cut a Sound and
Reduce Background Noise. "Set the loudness…" is wired by `webui.createSoundNextSteps`. The saved form holds the effect and the
strength; the file and Before are lost at a reload.

## Put Music behind a Voice

`client/js/sound-mix.js` ([`DESIGN.md`](../DESIGN.md) "Put Music behind a Voice") is the screen `#sound-mix`, on the shared
task screen (`task` null, output `kind` `sound_mix`, [`POST /api/sound-mix`](API.md#post-apisound-mix), `hasMp3`) with two
[sound choices](#sound-choice-clientjssound-choicejs), `sound-mix-voice` and `sound-mix-music`.

- `sendSounds` uploads the voice, then the music, because the server receives one sound at a time. Both choices are locked until
  both are sent. When the music's upload fails, the voice's is deleted.
- `webui.soundMixScreen.openClip(side, output, fileName, player, errorLine)` reads (`webui.fileChoice.createResultFetch`) a clip of Speak (`side` `voice`) or Music
  (`music`), pauses its player and opens the screen with it; the other sound stays. The clip is dropped when the user went to
  another screen or asked for another clip meanwhile.
- The saved form holds the level of the music; the files are lost at a reload.

## Datasets

On `#datasets`, `client/js/datasets.js` combines the [catalogue](API.md#dataset-catalogue),
`GET /api/datasets` and `GET /api/dataset-imports`. Search checks the name
and Hugging Face repository. Counts and stored bytes describe the filtered
list. Image suggestions stay available for importing different subsets.

`webui.datasetHash(kind, id)` builds `#datasets/<type>[/<id>]` for `image`,
`text`, `chat` or `all`. For `all` without an id it returns `#datasets`. `rememberFilters()`
stores search, Downloaded only and sort order in the current history entry.
**Train with it** records the row before opening `#classifiers/start/<dataset id>`.
Back restores the filters and row. For a saved or linked dataset, `showRows()`
adjusts filters that hide the row and focuses it after the dialog closes.
A missing row sends focus to the heading. A failed list request offers **Try again**.
A Text or Chat catalogue row with `partial_bytes` and no job shows **Continue
download** with the bytes already on the server, and **Delete partial files**,
which asks first and leaves the row under Available. When another client has
finished or restarted the download meanwhile, the server deletes nothing; the
page shows the reason and the row's current state.

Add a dataset opens a dialog for a server path, a client folder or a
public Hugging Face repository. Server folders stay in place. The client
uploads Text and Chat files in chunks. Hub lookup suggests a type per
configuration and the user can change it. Image imports from a client
folder or Hugging Face continue to the image controls inside the dialog.
Download… opens a separate dialog and looks up the selected repository.
Both stay on Datasets. Each dialog has its own copy of the image import
controls, form state and download watcher. The dialogs use the shared
`tpl-image-import-controls` template.

**Folder uploads.** `webui.uploadFolder` (`client/js/webui.js`) sends the
chunks for Datasets, "Add a chat model" and "Add a style". Each chunk has 150 s. After no
answer, 408, 429 `busy`, 502, 503, 504, 520 to 524 or 409 `upload_position` it waits, reads
the [upload's position](API.md#folder-imports) and continues there. The waits
are 1, 2, 4, 8, 15 and then 30 s, at most 10 in a row; an accepted chunk starts
the count again. The status line says "Lost contact. Trying again (3 of 10)…".
Any other error, a chosen file the browser can no longer read, and the end of
the tries stop the upload. **Cancel** in Datasets and closing either dialog end
a wait or a request at once. Every way out without a saved dataset or model
sends `DELETE` with `?unfinished=1`, never the plain form, which would remove a
finished one. The page tries this `DELETE` up to 4 times without contact, then
adds to the message that the server may still hold the upload. If the server
answers `upload_finished`, the page reads the saved
entry and shows it as added. The page chooses `upload_id` itself, so it repeats
the first `POST` in the same waits, and Cancel works before its reply. On 409
`upload_in_progress`, `webui.confirm` offers to discard the upload `error.upload`
names, then the page starts once more; Keep shows the server's sentence.

Closing the dialog after a save, including with **Show in Datasets**, calls
`reveal(id)`. Closing during a server download leaves it running. Activity
links image downloads to `#datasets/image` and other downloads to `#datasets`.
For a successful download, `webui.jobScreenHash` adds the saved row id
(`#datasets/image/<id>` or `#datasets/all/<id>`).

**View pictures.** `webui.openDatasetPictures(dataset, opener)` in
`client/js/dataset-pictures.js` reads the class counts from
`GET /api/datasets/<id>`, drops replies for a dataset shown earlier and
closes on a route change. Focus returns to `opener`, or to the screen heading
when the row is gone. For a stored dataset `showMore` reads the next 12 names of
the chosen class and part from the [list
route](API.md#get-apidatasetsidpicturesclasspartfromncountn) and addresses each
picture by its file name. Another `revision` in that reply than the one of the
tiles means that another tab changed pictures: the page then reads the dataset
and the shown pictures again. `updateDataset` takes a newer dataset object and
keeps the chosen class, the part and the tiles. The page reads the dataset again
when a training, transform or check job starts or ends, and every 3 seconds
while it is `in_use`.
A press on a picture calls `webui.classifyView.takePicture`. “Check with
held-out pictures” calls `.takeSample` with the pictures `heldOutSample` picks.
`renderClassifyReason` runs at each `webui.checkpoints` change and disables
these buttons while `onDisk('classify')` is empty.

**Move or remove a picture.** `client/js/dataset-picture-change.js` gives
`webui.datasetPictureChange`. `dataset-pictures.js` and `dataset-check.js` each
make a group (`createGroup`) and add their tiles to it (`addTile`). The server
never uses a file name twice, so `pictureAt(class, part, file)` returns one
object for a picture under its old and new names: after a change every tile of
that picture is drawn again, and “Undo” works in each. The object lasts until
the dialog shows another dataset. `retryOnce` repeats a request once after 409
`dataset_busy` or `dataset_changed`, which a request during another change can
get. When an image fails to load, a second request tells by its `error.code` a
moved or removed picture and a deleted dataset from an unreadable picture. Each
change fires `webui:dataset-changed` on `document`, and `datasets.js` reads the
lists again.

**Add pictures.** `webui.createDatasetAdd(host, config)`
(`client/js/dataset-add.js`) returns `{start(datasetId, part, pictures), stop,
clear, isRunning}` and puts `tpl-dataset-add-run` (progress, Stop, result) into
`host`. View pictures and [Classify](#classifiers) each make one. A picture is
`{name, classIndex}` with a `file`, or with a `url` of the server that is fetched
at its turn. Each goes through `webui.classifiers.preparePicture` and
`webui.fileChoice.uploadBlob` (retries on 429 `busy`) to the [picture
route](API.md#post-apidatasetspicturesidcategorymax_siden--addpart) with `add`,
the next one after the reply. `retryOnce` covers `dataset_busy`.
`isPictureRefusal` tells a refusal of one picture from one that ends the run.
After lost contact `settleLostPicture` sends nothing again: it reads the dataset,
twice 1 s apart, or again after 1 to 15 s without an answer. A higher
`revision` with one picture more in the class means that the picture arrived.
Stop lets the picture on its way arrive. `config.onAdded` gets each new dataset
object, `config.onEnd` the result; an added picture fires `webui:dataset-changed`.
In View pictures `webui.guardUpload(dialog, questionText)` asks before the dialog
closes during a run; a route change stops the run without asking.

**Full held-out check.** `client/js/dataset-check.js` gives
`webui.datasetCheck` `{show(dataset), update(dataset), hide()}`; `dataset-pictures.js` calls
them when the classes are shown, changed and cleared. The result is marked as
outdated when `dataset_revision` of the job is not the `revision` of the dataset. Its `render` reads everything from
`webui.jobs`: the newest `classifier_check` job with this `result.dataset_id`,
also one started in another tab. It has no poll of its own, so nothing late can
arrive for another dataset. The counts are read only when the job is `done`.
The result is built once per job, so a poll leaves the filter and the wrong
pictures as they are.
While the dialog shows a running check, `webui.jobs.follow` leaves the
announcement of its end to the dialog; `hide` gives it back to Activity.
`starting_points` of `GET /api/classifier-training?dataset=<id>` suggests the
model: the newest whose `dataset_name` matches, else the newest with the same
classes and resolution. After `webui:server-restart` a lost running check shows a
sentence and can be started again. See [the
route](API.md#post-apiclassifier-check).

**Transform.** `webui.datasetTransformHash(id, width, height)` opens
`#datasets/image/<id>/transform[/<width>/<height>]`. A target size or a
mixed dataset selects **Resize all pictures**. `client/js/dataset-transform.js`
checks settings locally and posts `dry_run: true` to the
[transform route](API.md#post-apidatasetsidtransform) after 300 ms. It aborts
obsolete requests and reuses the plan for name edits. `showPlan` warns when
the result still has mixed sizes or may exceed available space or the
dataset limit. Known free space below `min_free_bytes` blocks submission.

**Create dataset** submits the checked settings with the name and watches
the `dataset_transform` job. Closing the dialog stops the watch and leaves
the job running. **Cancel transform** calls `webui.jobs.cancel`. Activity
links to the source row until `result.dataset` identifies the new copy.
The dialog reveals the copy on success or offers **Check again** on failure.

`refresh()` ignores older replies and reuses `tpl-dataset-entry` rows by id,
so pending actions stay attached to their buttons. `webui.jobs.subscribe`
updates progress and refreshes the list on training, transform, check and download changes,
including when a running download acquires an image dataset id. If Train
shows the image datasets or the dataset picker, it refreshes that list too.

## Classifiers

The **Train** link opens `#classifiers`. `client/js/classifiers.js` handles
the lists and the dataset picker. On `webui:route` it opens the requested
view and closes the others. See [the screen design](../DESIGN.md#classifiers-screen-classifiers).
Older import links under `#classifiers/new/` redirect to Datasets.

`placeDashboardRows()` keeps all active runs plus the three most recent
ended runs, three image datasets and three trained models. Each list has
its own **Show all** and **Show recent** controls. A focused row or a row
with a rename or removal in progress stays visible through live updates.

| Route after `#classifiers/` | Action |
| --- | --- |
| `new` | Choose a ready image dataset with one known resolution. The link to add or download one opens `#datasets/image`. |
| `start/<dataset id>[/<model id>]` | Choose a starting point in step 1. `onStartChange()` updates the model id in this history entry. |
| `start/<dataset id>/reuse/<model id>` | The same with **Reuse a trained model for other classes** chosen. |
| `network/<dataset id>` | Choose the network for fresh training in step 2. |
| `train/<dataset id>/fresh` | Train the chosen network from scratch. Older links ending at the dataset id also open fresh training. |
| `continue/<model id>` | Train more checks the model and replaces this shortcut with the full address below. |
| `train/<dataset id>/continue/<model id>` | Continue this model on this dataset after checking compatibility. |
| `train/<dataset id>/reuse/<model id>` | Train this dataset's classes with the model's layers. |
| `train/<dataset id>/<job id>` | Show the training. Activity uses this address too. |
| `classify[/<model id>]` | Classify a picture. |
| `details/<model id>` | Show the training details of a saved model. |

`classifiers-train.js` handles starting points, training settings, progress
and the Training runs list. It uses `webui.watchJob` directly.

| Part | Does |
| --- | --- |
| Image datasets | `refreshList()` reads `GET /api/datasets`. Datasets and Train share `setDatasetActions`. Ready rows offer Transform. `canTrainDataset` enables Train with it only for uniform resolution across both splits. `setDatasetDeleteReason` blocks removal during uploads, training, transforms and checks. `confirmDeleteDataset` confirms removal. **Remove from library** leaves external files in place. |
| Reading a folder | `<input webkitdirectory>`: each file's `webkitRelativePath` ("folder/class/file") gives its place. A drop: `DataTransferItem.webkitGetAsEntry()` during the drop event (the one dropped item must be a directory), then `createReader().readEntries` until an empty batch, through every level; a file entry's `File` is read only when it is sent. `getAsFileSystemHandle` (Chromium only) is not used: `webkitGetAsEntry` reads the same folder in Chromium, Firefox and Safari. `sortFolder` sorts the files into classes (subfolders, by name in code-unit order), pictures directly in the folder, deeper pictures and files that are not pictures (by name ending) |
| The plan | `planFolder(folder, limits)`: the classes to send, the left-out sentences and the refusal of the whole folder from the server's `limits` (with `limits` null, before the first answer, only the page's own rules; Save then waits with its reason); the class and dataset name rule is the server's (`webui.fileChoice.displayName` for the forbidden characters, characters counted as code points) |
| Sending | The page sends `POST /api/datasets` with the name and class names in table order. Stop waits for the id so it can delete the dataset. For each file, `preparePicture` calls `webui.imageChoice.readPicture(file)`, checks the upright dimensions against `side_max` and `pixels_max` and calls `fileToSend` at full resolution. It checks the resulting size against `upload_bytes_max` and closes the bitmap in `finally`. While `webui.api.postFile` sends one picture to `POST /api/datasets/pictures/<id>/<class pos>`, the page reads the next one. The server limits each upload to 120 s. The page omits the default 10 s timeout and passes its Stop signal. It retries 429 up to 3 times, 1 s apart. After no answer, 408, 502, 503, 504 or 520 to 524 (`webui.isUploadRetryable`) it waits 1, 2, 4, 8, 15, 15 and 15 s between tries, starting again with each picture, and shows that it has no contact; a 429 that lasts after such an answer counts as one more, because the server may still be saving the picture. Before each resend it reads `GET /api/datasets/<id>`: a class count (`training`) above the last known one means the server stored the picture, so the page does not resend it. A picture whose save ends between that read and the resend can be stored twice. It names unreadable and oversized pictures and individual upload refusals, then continues. On `dataset_full` it finishes with the pictures sent so far. If too few classes remain, the page reports the dataset limit or the first rejected picture and reason. The page checks Stop before each upload, after preparation and after each retry wait. Stop and failures abort the current picture request and delete the unfinished dataset, retrying `DELETE` on 409 `dataset_busy` or without contact up to 6 times, 0.5 s apart. The page disables Stop during `POST /api/datasets/<id>/finish` and shows the result from the reply. If that reply is lost, also to a 502 or 504 of a proxy, `finishDataset` waits in the same steps and reads the dataset: `ready` is the result, otherwise it posts `/finish` again, also while the server answers `dataset_not_receiving` or `dataset_busy`. After about a minute without an answer, or 10 minutes in all, the outcome is unknown: the page sends no `DELETE`, keeps the folder choice and refers to Datasets. |
| Step 3 form | `GET /api/classifier-training` once (again after `webui:server-restart`) and `GET /api/datasets/<id>`. Boxes as the Advanced boxes of the task screens: `data-min` / `data-max` from `limits.<key>_min` / `_max`, the default as placeholder (`webui.formatSettingValue`, which writes a non-zero value below 0.001 in plain decimals to about 3 significant digits, "0.00001", "0.00000015", never "0"), `webui.readNumberBox` and `webui.numberBoxReason` for the reason; the learning rate's placeholder is the chosen optimizer's `learning_rate`; momentum is disabled unless `uses_momentum`. The name rule is `webui.checkpointParts.addedNameProblem` (the server's `CheckAddedModelName`), the name sent through `trimAddedName`. The form's values belong to one dataset (`formDatasetId`): another dataset starts from the defaults and its name. A refused box (`refused`) gets `is-invalid` again after each `validate()` until it is edited |
| Step 3 job | Start posts, keeps the answer's job and, while the form still shows, `location.replace`s the address with the job id, so the route shows the job at once and a reload re-attaches. `attach(datasetId, jobId, ...)`: `webui.watchJob`; the first answer must be `kind` `training` with `result.dataset.id` equal to the route's, else the watch stops and the view shows the `unusable` sentence; only then `webui.jobs.follow`. The progress from `job.detail`, `step`, `step_count`, `fraction` and `webui.jobElapsedText` / `jobEtaText`; the epochs from `result.epochs`; Stop through `webui.jobs.cancel`, then `pollNow` (`tracked.isStopping` keeps Stop disabled until the job ends; `tracked.stopError` keeps a failure's sentence). A 404 (pruned or restarted) shows the `unusable` sentence. Leaving the view keeps the watch (as `taskscreen.js` does), so the end is announced on any screen; opening another address calls `release()`: the watch stops and `webui.jobs.unfollow(id)` (new) gives the job back to Activity. The end is announced only when the page saw the job waiting or running |
| Chart | `renderChart(box, lines, epochCount, label, continuedAt)`, for the Train view and Compare runs: an `svg` of `document.createElementNS` elements (no library, nothing inline that the CSP refuses: colours are CSS classes and `data-series`), as wide as its box. `createEpochPanel(prefix)` holds one “Accuracy per epoch” section by its id prefix, for the Train view and Training details. Its `render(sourceId, result, bestEpoch)` keeps `drawn` {source, rows, best epoch, width}: a poll appends the new rows (`webui.classifiers.appendTableRow`, shared with the dataset tables' `fillRows`), all rows again when the best mark changes; the chart is drawn again only when the epoch count or the width changed (`resize`) |
| Training details | `client/js/classifiers-details.js` (loaded after `classifiers-train.js`) reads `GET /api/classifier-training/<model id>` at each `open`, ignores a reply for a model no longer shown and fills the epoch panel, the settings table and the table of trainings. `SETTINGS` and `settingText` of `classifiers-train.js` give the setting rows here and in Compare runs; a value of another type reads “not recorded”. `settingValue` gives a setting’s `missing` value when an older record lacks it: `grey` on, `colour_shift` 0. `followModel` takes a rename or removal from `webui.checkpoints`. |
| Training runs | `webui.jobs.subscribe` triggers `renderTrainings()`. `trainingJobs()` lists active training jobs in queue order followed by ended jobs sorted by `finished_ms`, newest first. `settingsItems(job, hasInput)` gives the settings line, and the Train view’s line with the input size. `readOptimizerNames` calls `loadInfo()` once when the list shows runs; until it answers, or when it fails, the line shows the optimizer’s id. `updateTrainingLinks` links to datasets and saved models while their ids exist in the respective lists. **Open** always links to the run. **Stop** and **Remove from the queue** use `webui.jobs.cancel`. Errors appear in `#classifiers-trainings-error`. |
| Compare runs | `comparedIds` holds the chosen job ids; the position gives the line its `data-series` (`run-1` to `run-4`). `renderTrainings` drops ids that `webui.jobs` no longer holds, which clears the choice after a server restart. `renderComparison` draws with `renderChart` and `comparisonRows`, and again only when `comparedKey` (runs, names, epochs, rows, width) changed. It skips a hidden screen; the dataset list’s `onList` and `resize` call it again. |
| Closing the image import dialog | Closing during upload asks first (`webui.guardUpload`), as **Back to source** does; a route change does not. Stopping ends the transfer and requests deletion of the unfinished dataset. During the finish step the server completes the save and the page refreshes Datasets; a lost finish reply is followed up as in Sending, and an unknown outcome is announced without a `DELETE`. Before that step, `pagehide` sends the `DELETE` with `keepalive`. The server removes unfinished datasets after an hour of inactivity. |

`client/js/classifiers-network.js` (loaded after `classifiers-hub.js`, before
`classifiers-train.js`) runs step 2. It keeps the choice in module state
(`mode` `ready_made` / `own`, `layers` = `[{kind, values: {setting: box text}, uid,
card}]`). The editor records the network, dataset id, `input_width` and
`input_height` in browser history. The size starts at the selected dataset's
resolution. Only the mode and custom layers persist in `localStorage`.
Step 3 uses `captureChoice(dataset)` to keep a separate copy in the form’s history
entry for its summary and request. Back and reload can restore these choices
even when the browser blocks local storage. Opening an older form leaves a
newer edit available on Forward. Change the network opens the form’s network.

| Part | Does |
| --- | --- |
| Vocabulary | `GET /api/networks` once at start (again after `webui:server-restart`, at the next open). Kinds, setting captions, ranges, defaults, choices, `limits.layers_max`, `input` and `starting_stacks` come only from it; the page holds no range. `default_rule` / `max_rule` ("size div 2", "size - 1") are read by `ruleValue` (a setting name, `-` or `div`, a whole number; any other rule gives no placeholder and the plain `max`) for the padding's grey default and tooltip. `KIND_TEXTS` (the palette's one line per kind) and `CHOICE_WORDS` are the page's words; a kind without a line shows its name alone |
| Cards | `tpl-network-layer` (also the two fixed cards, without settings and actions), `tpl-network-setting`, `tpl-network-kind`. A layer's card is made once (`layer.card`) and placed with `webui.placeRows`, so a focused box or button keeps the focus through a move; ids `classifiers-network-<uid>-<setting>`. Typing changes `layer.values` and re-renders only that card's placeholders (`renderHints`); a `<select>` is read on `change` only (it fires `input` first) |
| Check | `scheduleCheck` clears the figures and waits 300 ms for typed edits or checks immediately for other changes. `networkRequest` sends `dataset`, `input_width`, `input_height` and, for My own, `layers`. `checkNetwork` verifies the returned dimensions and retries `network_check_busy` up to three times, 1 s apart. `sendCheck` ignores obsolete replies. `renderFigures` uses `position` to show per-layer output, parameters and errors, plus `total_parameters` and `estimated_bytes` per network copy. |
| Next | Both modes require a valid current check and dimensions matching the dataset. A valid size differing from the dataset still permits preview. `setTransformLink` opens Transform at the proposed size. Step 3 rechecks the fresh network, including after reload or direct navigation. |
| Kept | `localStorage` `webui.classifiers.network` = `{mode, layers: [{kind, values}]}`, written on every change. `readKept` checks the types (mode one of the two, layers an array of objects with a string kind and string values of at most 40 characters) at start, and again with the vocabulary (each kind and setting listed by the server, a list choice one of its `choices` as text, at most `layers_max` layers) when it arrives: a value that fails is replaced by `{mode: "ready_made", layers: []}` with a console warning. The listeners are wired before the first restore |
| Starting stacks and Train from scratch | `valuesOf(serverLayer)` converts settings to text and leaves whole-number defaults blank so padding still follows filter size. `takeNetwork(result, isCurrent)` checks the saved dimensions after `loadVocabulary()` and reports unknown layer kinds. For `own`, it asks before replacing a different nonempty “My own” stack. `isSameStack` fills in defaults for comparison. For `ready_made` it switches modes and keeps the last custom stack. |

**Starting point and submission.** The server compares width, height and
the ordered class names. The page carries the user's choice in the address, so an earlier
Train more cannot change a fresh run.

| Part | Does |
| --- | --- |
| Starting point | `prepareStart` asks `GET /api/classifier-training?dataset=<id>` for compatible models with room for more epochs. Its `reuse_points` fill the list of **Reuse a trained model for other classes**; `modelCards` holds what differs between the two cards. Start from scratch opens Network. The two others open Train directly. A missing selection blocks Next until the user chooses another model or starts from scratch. |
| Train more | `loadContinuation(modelId, datasetId)` asks `GET /api/classifier-training?start_from=<id>` for compatible datasets. The shortcut takes the first match, preferring the original. A route naming a dataset adds `&dataset=<id>` and checks that exact dataset. |
| Continued training | A missing or incompatible choice blocks training. Only a matching `resize_dataset` lets the page suggest transforming the selected or original dataset to the model's dimensions. Choosing another compatible dataset keeps the model id. The form names the saved epoch, shows More epochs and checks `more_epochs_max`. |
| Reused layers | `loadReused(modelId)` asks `GET /api/classifier-training?reuse_from=<id>` and `view.reused` holds the model. The form is that of a fresh training without the network link. Another picture size offers the transform to the model's size. |
| Automatic defaults | `reducedDefault` caps the server's default `batch_size` at the sum of `categories[].training` and the default `epochs` for continued training at `start_from.more_epochs_max`. The form shows a reduced default in the placeholder and explains it in the help text. Entered and restored numbers still go through `startReason`. **Back to the defaults** clears the number boxes. |
| Submission | For empty number boxes, `requestBody` sends only defaults that the form reduced. Fresh runs use `networkRequest` with the checked dimensions. Continued runs send `start_from` and the dataset id, leaving the dimensions to the model; runs with reused layers send `reuse_from` instead. |
| Reopen step 3 | `resultForm(job)` prefers the original entries in `sentForms[job.id]`. On server restart the page keeps the displayed job and its entries in `view.lastJob` and `view.lastForm`, then clears `sentForms`. After a reload it uses `result.settings` and `result.name`, including the actual batch size. Server defaults stay blank and momentum 0 stays 0. Both actions reuse available entries on the same dataset. |
| Train from scratch | `renderWhere` disables the button and explains why if `result.network`, `input_width`, `input_height` or the form settings are missing. `openResultForm` waits for `takeNetwork(job.result, isCurrent)` and opens the fresh route with new weights, even for a continued run or one with reused layers. |
| Train more on a result | `renderWhere` shows this action only for a saved `result.classifier.id`, including after Stop. `openResultForm` passes that id to `trainMore` for the compatibility check above. The next run uses the saved weights of this run’s best epoch. |
| Result | `result.start_from` names the model in the settings line. The epoch panel marks the first new epoch "(continued here)", `#classifiers-train-continued-note` identifies the earlier epochs and `renderChart` draws a dashed line between them. The Training runs list counts only new epochs, except in the settings line of a run that has not started ("8 epochs in total"). When `result.classifier.id` exists, `renderWhere` links to that model in Classify and Models. |
| Facts | `originText(facts)`: `networkWords(facts.network)` (it takes `layer_count` as well as `layers`) and "continued from \"X\" after its epoch N", in the row's `facts` field and in the Classify view's facts line (which also gives the epoch count); "reused the layers of \"X\"" for `reused_from`; absent fields give nothing |

Each image import dialog creates its own `client/js/classifiers-hub.js` controller
through `webui.createClassifierHub(form, dialog)`. The form shares the folder
import controls and dataset limits. The controller watches the job while the
dialog stays open and hands progress back to Activity when it closes.

| Part | Does |
| --- | --- |
| Look-up | `POST /api/hub-datasets/look-up` `{dataset, config?}` with no time limit (the server bounds it). A newer look-up drops an older answer (`lookUpSerial`). The answer is `facts`; `showFacts` writes the parts that change only with it (heading, licence, revision with the whole SHA as `title`, the config and column selects as `option` text nodes), `render` the rest on every change. A look-up of another dataset sets the boxes to `defaults` and the name to `suggested_name`; one of the same dataset (a config change) keeps them. A refusal clears `facts` and shows `error.message` |
| Plan and estimate | `chosenColumn()` uses `facts.column` or the column select. For each part the user picks a cap from 1 to `pictures_max` or "all" (`isAllOffered` requires every count and a total within `pictures_max`). The dialog sums min(cap, count) over classes and uses the cap for unknown counts. It estimates planned pictures × `seconds_per_picture` + (ceil(training / `rows_per_page`) + ceil(held-out / `rows_per_page`)) × `seconds_per_rows_page` and shows the estimate with `webui.formatDuration`. |
| Download | `POST /api/hub-datasets/download` with the look-up's `dataset` (the Hub's spelling), `revision`, `column`, `config` (when not null), the caps (`held_out_per_category` only with a test part) and the trimmed name; then `webui.jobs.refresh()` and `attach(jobId)`. A 409 `dataset_changed` (or a failed task whose `result.error_code` is `dataset_changed`) sets `changedText`, which keeps Download disabled until a new look-up |
| The task | `attach(jobId)`: `webui.watchJob` as step 3 does; the first answer must have `kind` `dataset_download` and `result.source`, else the watch stops and the refusal shows; only then `webui.jobs.follow`. Progress from `job.detail` ("Saving picture N of M"), `webui.jobProgressText` while queued, `webui.jobEtaText`, `job.fraction` through `webui.setProgress`; Stop is `webui.jobs.cancel`, then `pollNow`. Done: `GET /api/datasets/<result.dataset.id>`, then `showSaved` with the `pictures_skipped` sentence; failed: back to `hub` with `result.summary` (else `job.error`); cancelled: `result.summary` in the note; both with `result.kept`: `keptDetails` lists what the dataset lacks, and "Open the dataset" closes the dialog on its row (`dialog.saved`). `webui.savedDatasetId(job)` is the dataset a finished job left, also for Activity's link; 404: the "no longer knows" sentence. `close()` stops the watch and `unfollow`s, so Activity announces an end the page does not show |

The estimate above uses fixed timings from earlier single-connection runs.
Extra pages or retries can extend it, and parallel picture requests can
beat it. Once the job starts, `webui.jobEtaText` estimates time left from
elapsed time and `job.fraction`, which advances by batch. It first shows an
estimate after at least 3 seconds and 2% progress.

The image import dialogs share table rows, the saved state and the name
rule through `classifiers.js`.

`webui.js` knows the kind `training`: `jobScreenHash` gives
`#classifiers/train/<result.dataset.id>/<id>` (the Activity title link) and
`jobProgressText` "Epoch 2 of 5, batch 3 of 6" (the job's `detail` and steps).
It knows the kinds `classify` and `classify_explanation` too: `#classifiers/classify/<result.checkpoint.id>`
(the server names the model from the submit on, so a waiting job links to it).

`client/js/classifiers-classify.js` (loaded after `classifiers-train.js`) runs
the Classify view and the Trained models list; `classifiers.js` calls
`webui.classifyView.open(modelId)` / `.close(isLists)` and the end of a
training links with `.hash(modelId)`. `.takePicture({url, name, className,
part})` reserves the picture choice, opens `#classifiers/classify` and fetches
the picture. A file the user chooses before the fetch ends wins. While an
upload or a run of several pictures goes on it changes nothing and returns the
sentence that says so, which `dataset-pictures.js` shows above the pictures and
announces.

`.takeOutput(kind, output, name)` puts a result of a picture screen in the picture
choice (`chooseOutput`, so the request carries `"output"`) and opens
`#classifiers/classify`. It refuses in the same cases, with the same sentences.

`.takeSample({text, pictures: [{url, name, className}]})` hands the pictures to
the table of several pictures (`openSample`) and opens `#classifiers/classify`.
During a run, an upload or a single classification it changes nothing and
returns the sentence that says so.

`takePicture` keeps `{className, part}` by the fetched `File`. `onStarted`
passes it to the job's id and `onDone` to the output's id, all in memory only.
`comparisonText(output)` compares the exact class name with the first class of
the answer. The model lacks the class only when its details
(`classifier.categories`), or an answer that lists all its classes, say so.
`renderView` draws the line again when the details arrive. A classification
that ends while another model is open gets no comparison.

| Part | Does |
| --- | --- |
| Classify view | `webui.createPictureScreen` uses prefix, task and kind `classify`, endpoint `/api/classify` and the model’s upload limits. The browser sends the picture at the size shown in the drop area; `onMadeSmaller` copies the dataset class of a View pictures item to the smaller file. `open` calls `store.pin('classify', id, chooseModel)` to keep this tab on the model in the address, then `store.select` to remember the choice. `close` removes the pin. Without an id, Classify uses `location.replace` to open `store.selected('classify')` when available. `#classify-unavailable` explains missing or unusable models. |
| Pictures and results | Classify accepts drop and paste only while `#classify-main` is visible. `isOwnJob` follows only jobs for the model in the address. `renderAnswer` shows `info.categories` highest first in `tpl-classify-class` rows with bars, the total class count, a note when the first two differ by less than 15 percentage points and the answering model’s current name when still listed. `store.fetchDetails` reads `classifier` from `GET /api/checkpoints/<id>` for the facts line. |
| Why this answer? | `client/js/classify-explanation.js` (loaded before `classifiers-classify.js`) gives `webui.classifyExplanation.show(output)`, which `renderAnswer` calls, and `.drop()`, which `open` with another model and `close` call. `explain(category)` posts `/api/classify-explanation` unless `maps` holds the finished map of this output and class or a job already makes it. `maps` keeps every finished map seen in `webui.jobs` until the page reloads. Choosing another class leaves the earlier job running. A reply that comes after another choice changes nothing shown; one that comes after Stop cancels its job. `drawMap` writes one pixel per map cell, the value as alpha; CSS scales the canvas over the picture box, whose shape is `--picture-ratio`. The canvas is `aria-hidden` and `webui.announce` reads the note. |
| Several pictures | `webui.createClassifyBatch(config)` (`client/js/classify-batch.js`, loaded before `classifiers-classify.js`) returns `{takeFiles, openSample, refusalText, close, isBatchJob, onModel, isRunning}`. Each picture is read, uploaded, posted and followed to its end before the next. `imageChoice.blobWithinLimits` decides what to send. `rows` holds `{name, thumbnailUrl, status, className, probability, isClose, output, error}` in the chosen order. `preparePicture` makes `thumbnailUrl` (`imageChoice.thumbnailUrl`) from the bitmap it has open; only the dialog `#classify-picture-dialog` (`createDetail`) loads `output.url`, one picture at a time. The dialog fills its classes with `config.renderClasses` and `config.classCountText`, the functions of the single result; `setStatus` refreshes its position when a row ends, and `open` and `close` of the table close it. A row from `openSample` also has `url`, which `fetchPicture` reads at its turn, `datasetClass` and `agreement`. The run compares with the class names its model had at Start (`classNamesOf`, from the model details). `mixUpsText` counts the rows with `agreement` 'No' by dataset class and answer; `showDisagreementsOnly` sets `hidden` on the other rows and leaves `rows`, which `saveCsv` reads, as it is. `isOwnJob` refuses every job during a run and the run's jobs afterwards; `sessionStorage` keeps their ids with the program's `started_ms`, so a reloaded page does not follow the last one. Stop cancels the job, or deletes an upload no job has taken. A row that is not Done is left (`isLeft`) and keeps its `file`; a row with `url` is fetched again. `start` runs the rows left: `prepareRows` sets them to waiting. `firstModel` is the model of the Done rows; `renderSubmit` writes the button’s label and disables it for another model once a row is Done, or without contact, at each opening of the view (`onModel`), each change of contact and in `start`. The first run empties the kept job ids; `keepJob` appends to them while they are of the same `started_ms`. `finish` sends the run's one notification, unless the user pressed Stop, and `webui.jobNotices.leaveOut(isBatchJob)` drops those of its jobs. `endRun(text)` ends the run on `webui.connection` lost, `webui:server-restart`, a refusal for which `pictureScreens.isRefusalForAll` is true or a job that failed while the model was loading. `saveCsv` writes `rows` with `webui.csvFile` (see [Describe Pictures](#describe-pictures)). `openAdd` offers `datasets` of `GET /api/classifier-training?start_from=<model id>` without the external ones of `GET /api/datasets`. The rows keep `rightClass`, `isClassSet`, `isTicked` and `isAdded`, also while the panel is closed. `startAdd` gives the ticked rows with `output.url`, because a Done row has no `file`, to `createDatasetAdd` (see [Datasets](#datasets)). `refusalText` refuses other pictures while it runs. `trainMore(modelId, datasetId)` opens the form on the dataset that got the pictures. |
| Trained models list | `renderModels` shows `classify` entries with `trained_by_user`, newest first. Each `tpl-trained-row` links to the model's pane and, when available, the original dataset. The row offers Classify pictures, Train more, Training details, Save to a file, Rename and Delete. For a damaged model the only action is Delete. |
| Classifier files | `client/js/classifiers-file.js` (loaded before `classifiers-details.js`). `webui.classifierFile.wireSaveButton(button, modelId, showError)` makes a button fetch `GET /api/classifiers/<id>/file`, one at a time in the page; `renderSaveButtons()` sets their reasons after a list or view changed. The dialog `#add-classifier-dialog` posts the file to `/api/uploads/classifier` and its id to `/api/classifiers`, then calls `store.applyListChange`. `sendWithRetries` tries up to 10 more times, a second apart, after `classifier_file_busy` and, for the upload, after a lost connection. The Pascal example stands in `index.html`; its answers must equal those of `TWebUIImageClassifier.Classify`. |
| Train more | The list and the Models pane share `loadContinuation(id)` and the disabled reason. `trainingDataset(id)` finds the original via `is_trained_on` or `resize_dataset`. A change in `readyDatasetsKey()` prompts a new check. |
| Rename and Delete | The list and pane use `webui.checkpointParts.wireAddedRename`, `confirmRemoveAdded` and `removeBlockedReason`. Loading the model or queuing or running a classification with it blocks deletion. `store.removeAdded` unloads a loaded model first. |

`answerModelText` reads `info.input_width` and `info.input_height` from
the result. For older results it falls back to the answering model's
`classifier` details when available. The caption keeps the picture's own
`info.width` and `info.height` even after the user changes models.

Classify refreshes the model list if it cannot find the requested id.
Choosing a different classifier replaces the current hash. **View in Models**
uses `webui.checkpointParts.paneHash('classify', id)` for that classifier.

The image import dialog shares `webui.imageChoice.readPicture` and
`.fileToSend` with Chat. It also uses `webui.fileChoice.isFileDrag`,
`.displayName` and `.wireFileDrop` (the drag highlight and drop, shared with the
file choice; with its refusal callback every file drag on the shown screen is
kept from the browser); the file choice's CSS classes for the drop area; `webui.confirm`,
`setDisabledReason`, `setProgress`, `formatEta`, `estimateSecondsLeft`,
`tooLongReason`, `announce`, `setAlertText`.

## File choice (`client/js/file-choice.js`)

Loaded before `image-choice.js`, `chat.js` and `transcribe.js`; one implementation of
choosing, dropping, pasting, reading, refusing, uploading and the guards, for
the picture choice (Image Enlarge, Cut Out, Colorize, Blur Background, Moving 3D Photo, Find Objects, Erase, Describe Pictures, Image edit) and the sound of Transcribe, Check a Sound, Set the loudness, Cut a Sound, Reduce Background Noise, Add Echo or Room Sound and Put Music behind a Voice. The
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
| Optional: `isLocked()` | While true no other file is chosen, as during the upload; `isUploading()` is then true too |
| Optional: `secondUpload(item)` | `{file, field, sending}` or null: a second file that `sourceBody()` uploads after the chosen one, its id in `field` of the body and `sending` as the status text (Image: the marking) |
| Optional: `takeFiles(files)` | Called with every file of one choice, drop or paste (an array); true when the screen has taken or refused them all. Else, and without it, the first file is chosen. Image Enlarge, Cut Out, Colorize, Blur Background, Find Objects, Describe Pictures, Classify and Transcribe set it; Image only ends the Undo of Reuse settings there |
| Optional: `onSettled(item, refusal)` | Called when the read of a chosen file has ended, before the choice is announced; `refusal` is `reason()` ('' when the file fits). True when the screen has made another choice instead. Transcribe puts an unsaved recording back there |
| Optional: `onRestored(item, restoredItem)` | Called when `restore` has put `item` back as the new `restoredItem`, to copy what a screen keeps on the item (Image: the marking) |
| Optional: `onRefusedDrop(event)` | Called for a file dropped while `isAccepting()` is false; with it the browser does not open that file |
| `onChange()`, `focusAfterChoice()` | Called after each change of the choice (the screen checks its form); the element that takes the focus after a choice by a Choose button (gets the chosen item) |

It returns `{choose(file), chooseOutput(kind, output, name), reserve(name, turned),
fail(serial, text), clear(), takeShown(file), render(), reason(), sourceBody(), chosen(),
restore(item, serial), isUploading()}`. The chosen item is `{file, output, result, name,
isReading, problem, turned}` plus the fields `take` adds. `restore(item)` puts back an
item of `chosen()` (null: none) and returns the new item; it reads a file again. `takeShown(file)` takes a file
from [Home](#home) as if the visible Choose button had chosen it. `reason()` is "Wait until … has been
read." while it is read, then the item's `problem` (a failed read or `fail`),
then `problemText`; `''` when it fits or nothing is chosen. `reserve(name)`
shows a file on its way (`words.reading`) and returns a serial;
`choose(file, serial)`, `chooseOutput(..., serial)` and `fail(serial, text)`
(the sentence becomes the refusal and is announced) drop a serial that a newer
choice replaced, and a read that ends after a newer choice is dropped. Only
drags whose `dataTransfer.types` hold `Files` are taken; a paste into a text
box whose clipboard also holds `text/plain` is left alone; a choice that ends
while the area does not take files is not announced and does not move the
focus. `sourceBody()` resolves `{output: {kind, id}}` (a `secondUpload` is still sent), or uploads
(`words.preparing` / `words.sending` in `-send-status`, the Choose buttons
waiting with `words.waitSent`, a new choice ignored meanwhile) and resolves
`{upload, name}` (`name` only when the file name is one the server takes for
display). The shared CSS classes are `file-choice-drop`, `-empty`, `-icon`,
`-text`, `-chosen`, `-actions` and `-status`. `webui.fileChoice.createResultFetch()` gives
`fetchFor({url, name, player, errorLine, failureText, open(file), target})` for buttons that open another screen with a result: a
second press reads nothing, and the file is dropped when the user has left the screen or asked for another one.
`webui.fileChoice.fetchFile(url, name)`
resolves a file of the server as a `File` for `choose(file, serial)`. `webui.fileChoice.wireFileDrop(screen, dropArea, isAccepting, onDrop, onRefusedDrop)` is the
drag highlight (`data-drop-over`) and drop handler for file choices and the
image import dialogs on Datasets.
Without `onRefusedDrop` the browser handles rejected drops.
`webui.fileChoice.wireFilePaste(isAccepting, pasteType, onFiles)` is the paste
handler of file choices and Home.
`webui.fileChoice.wireTablePaste(screen, takeFiles)` is the paste handler of the screens that take a CSV or Excel file. Cells copied
in a spreadsheet go to `takeFiles` as `Pasted table.tsv`, made by `webui.csvFile.tsvOfCopied`, with the `shownName` that `readFile` gives
as the name. It leaves alone a single cell, a text that has no tab and comes without an HTML table (ordinary lines), a paste into a
text box, and any paste while the screen is hidden or a dialog or side panel is open. While the screen is `generating`, it only
writes into the first `-file-error` of the screen that the user has to wait.
`webui.fileChoice.uploadBlob(uploadPath, blob)` posts a file for a named run and tries
again up to 5 times, 1 s apart, while the server answers `busy`.
`webui.fileChoice.displayName(fileName)`
is that name rule (1 to 255 characters, none of the control or text-direction
characters the server refuses; else `''`) and `webui.fileChoice.isFileDrag(event)`
the drag rule; Chat uses both.

## Video choice (`client/js/video-choice.js`)

Loaded before `video-mode.js` and `subtitle-video.js`. `webui.createVideoChoice(config)` is a file choice that
sends the video as soon as it is chosen, with the rules for uploads under [Image Enlarge](#image-enlarge) "Video mode"
(try again while busy, "Cancel sending", delete what no job took, send again). `config`: `prefix`, `screen`,
`uploadPath`, `uploadBytesMax()` (null while unknown), `submitLabel`, `waitingButtons`,
`factsText(upload)`, `onChange()`, and optional `onSent(upload)` and `fileProblem(file)` (a refusal before
sending). It returns the file choice with `busyText()` (for `webui.fileTargets`), `leave()` (the
screen is left) and `onStarted` and `onRefused` for the task screen. It also turns the Choose buttons off with
`ffmpeg.video_unavailable_text`.

## Picture choice (`client/js/image-choice.js`)

Loaded before `chat.js`, `image.js` and `picture-screen.js`; one implementation for Image
Enlarge, Cut Out, Colorize, Blur Background, Moving 3D Photo, Find Objects, Erase, Describe Pictures and Image edit, on the file choice above, whose picture functions Chat
uses too.

`webui.createImageChoice(config)` runs the file choice for an image, with
the preview `<prefix>-choice-image` and the line `<prefix>-choice-notice` besides its ids:

| `config` key | Holds |
| --- | --- |
| `prefix`, `screen` | The id prefix; the screen element that takes drops and pastes |
| `limits()` | `{side_max, pixels_max, upload_bytes_max, taker}` or null while unknown; `taker` names who takes the image in the sentences ("Image Enlarge", "Cut Out", "Qwen-Image 2.1") |
| `resultSize(width, height)`, `resultWords` | The result's size or null; the words of the announcement ("enlarged to"), or a function that gives them |
| Optional: `canMakeSmaller`, `onMadeSmaller(fromFile, toFile)` | True offers `#<prefix>-choice-shrink` (Cut Out, Colorize, Blur Background, Moving 3D Photo, Find Objects, Erase, Describe Pictures, Classify, Image edit); called before the smaller `File` replaces the chosen one |
| Optional: `canCrop`, `onPictureChanged()` | True offers `#<prefix>-choice-crop`, `#<prefix>-choice-uncrop` and the turn buttons (Image Enlarge, Cut Out, Colorize, Blur Background, Moving 3D Photo, Find Objects, Erase, Describe Pictures, Image edit); called when the user crops, undoes a crop, turns or mirrors |
| Optional: `shapeText(width, height)`, `isAccepting()`, `takeFiles(files)`, `waitingButtons`, `secondUpload(item)`, `onRestored(item, restoredItem)` | One more refusal ('' when none); the others are passed on to the file choice |
| `onChange()`, `focusAfterChoice()` | Passed on to the file choice |

It returns the file choice's object. A file is read
with `createImageBitmap` (size, and a preview of at most 1024 px drawn into a
canvas and shown as a `data:` URL, since the page's `img-src` does not allow
`blob:`). The page sends PNGs and JPEGs directly when it finds Exif orientation
1 or no orientation before the image data. If it finds a different orientation,
cannot finish the header scan in 64 KiB or reads another format, it draws the
upright bitmap into a canvas and sends it as PNG. `chooseOutput` takes an earlier result (preview: its
`url`; nothing is uploaded; no size line without `info.width`). `reason()`
is the refusal in the order: "Wait until the image has been read." while it
is read, the browser cannot open it, file size, pixels, `shapeText`. A paste
takes an `image/` file. `sourceBody()` uploads with `POST /api/uploads`.

`#<prefix>-choice-shrink`, "Use it at 2508 × 1672", shows while the chosen item
is a file that was read, `tooLargeText` refuses it and the offered size passes
`shapeText`; a file above only the byte limit gets no button. `sizeWithinLimits`
gives the largest size of the same shape within `side_max` and `pixels_max`. A
press reserves the choice, decodes the file again, draws it upright with its
transparency at that size and chooses the PNG under the same name, so the
current limits check it again. A newer choice meanwhile stays. The size line and
the announcement add "made smaller from 6000 × 4000", always the size before the
first press.

`#<prefix>-choice-crop`, "Crop", shows for a file that was read, also when its
size or shape is refused. It opens `#crop-dialog` (`client/js/crop-dialog.js`):
`webui.cropDialog.open(opener, original, startArea, onClose)`, with `original`
`{width, height, previewUrl}`; `onClose(area)` gets `{left, top, width, height}` in
whole pixels of the upright picture, or null after Cancel, Escape or another
address. The dialog computes the screen position from the area, never the
reverse. It closes when another picture is pasted.
The picture choice then decodes the file again and chooses the area as a PNG
under the same name, as `#<prefix>-choice-shrink` does (`replaceFile`), so the current limits
check it and a newer choice stays. `cropOfFile`, a `WeakMap`, holds the uncropped
file and the area by the cropped `File`, also after "Use it at…": Crop opens the
uncropped picture with that area, `#<prefix>-choice-uncrop` ("Undo crop")
chooses it again. When the browser cannot write the PNG, `replaceFile` restores the item with a `notice`,
which `#<prefix>-choice-notice` shows until another item is chosen; the records by `File` still hold.
The size line adds "cropped from 4000 × 3000". After both
actions the focus moves on as after "Choose another image".

`#<prefix>-choice-turn-left`, `-turn-right` and `-mirror` show and hide with Crop. The picture
choice adds them to the page from its list `TURNS`, so a screen with `canCrop` needs no markup
for them. A press chooses the turned PNG through `replaceFile` too, but as a new original:
no Undo crop, no earlier size. Meanwhile the preview stays and the buttons stay in place,
disabled, so a second press hits nothing else; then the focus returns to the pressed button.
`reserve(name, turned)` carries the button and the spoken words ("Turned right.") on the
item's field `turned`.

`webui.imageChoice.sizeText` and `.tooLargeText(width, height, limits)` serve
the screens' own checks (the actions on a result). The choice's own steps are shared
there too, for Chat and several pictures in Classify:
`.readPicture(file, isSendingFile)` (a promise of `{isSentAsIs, bitmap}`,
the bitmap upright; `isSendingFile` false skips the 64 KB read that decides `isSentAsIs`; a
failed read closes a bitmap that was made), `.tooManyBytesText(bytes, limits)`, `.fileToSend(image)`
(`image`: `{file, isSentAsIs, bitmap, width, height}`; the file, or a PNG
drawn from the bitmap), `.blobWithinLimits(file, picture, limits)` (`picture`: what `readPicture` resolves; a
promise of the file, a PNG, or a smaller PNG above the pixel limits; it rejects with the
`tooManyBytesText` sentence and leaves the bitmap open), `.sizeWithinLimits(width, height, limits)`,
`.bitmapToPng(bitmap, width, height, background)` (`background`: an optional CSS colour, or a bitmap that fills the frame, cropped at its centre),
`.pngOverBackground(url, background)` (a promise of the picture at `url` in its full size over a
background choice's item: its `color`, or its `file`, read again at full size), `.jpegOverBackground(url, background)`
(the same as a JPEG of quality 0.92, white under everything still see-through; it rejects when the browser gives no blob or
another type, and with `isUnread`, for an HTTP answer also `status`, when `url` could not be fetched),
`.fileNameOver(fileName, background, extension)` ("photo-cutout-white" and the extension), `.backgroundCss(item)` (the
same item as a CSS `background`), `.previewUrl(bitmap)` (a PNG `data:` URL at most 1024 px on the long side,
because the CSP blocks `blob:` pictures), `.thumbnailUrl(bitmap)` (a JPEG `data:` URL at most 96
px on the long side, drawn over white, quality 0.8: about 3 KB) and
`.unreadableText(name)`. The preview and the thumbnail share
`scaledCanvas`, which limits the long side; it, the smaller picture and the PNG
conversion draw with `canvasOfSize` (`imageSmoothingQuality` `high`).

`webui.createCompareView(prefix, resultWord, pictures)` shows an output in
`<prefix>-result-image` with its `input_url` in `<prefix>-input-image` over
it, cut at `--compare-wipe` by the range `<prefix>-compare-range`
(`aria-valuetext` "20% original, 80% <resultWord>"); without `input_url` it
sets `data-compare="off"` on `<prefix>-compare` and hides
`<prefix>-compare-control`. The three screens use the file choice's CSS classes, `image-choice-figure` and
`compare`, `compare-before`, `compare-line`, `compare-control`,
`compare-ends`.

`setResultWords(word, endLabel)` changes `resultWord` and the visible name of the
result's end (Image: "Edited" or "New"). `show(output, word)` sets both from `word`; the
dialog "Actual size" gets it from `pictures.resultWord(output)`, when given (Find Objects:
"Marked" or "Hidden"). `showWholeResult()` moves the range to the result's end (Find
Objects: when a hidden result opens, so the covered parts do not show).

`setBackground(item)` puts a background choice's item (`backgroundCss`) behind the
result's see-through pixels, as CSS on `<prefix>-result-image`; with "See-through" the checkerboard shows.

`<prefix>-actual-size`, where it exists, opens `#picture-view-dialog` with the
output last given to `show`. The dialog has a compare view of its own (prefix
`picture-view`); `setComparison({resultWord, resultEnd, wipe, background})` gives it
the texts, the cut and the background of the screen's view. `data-size` (`actual` / `fit`) on
`#picture-view-scroller` picks the CSS size. The dialog centres the picture
when it shows, when the picture has loaded and when the size changes. It hides on
`webui:route`; if the opening button is not visible then, the focus goes to
the shown screen's heading. `imageChoice.createPictureModal(element, opener)`
does both, also for the dialog of several pictures in Classify.

`pictures` `{ids(), find(id), alt(output)}` tells the dialog what Previous and
Next step through. The dialog copies `ids()` (the task screen's `shownIds()`)
when it opens and asks `find(id)` (`findOutput`) at each step; null means that
the result is gone. It counts again on `webui:outputs`. When the focused button
becomes disabled, the focus goes to the other one, else to the picture area.

## Picture marking (`client/js/picture-marking.js`)

`webui.createPictureMarking(config)` runs the marking of the chosen picture on the Image
screen and Erase, with the ids `<prefix>-mask-mark`, `-mask-note`, `-mask-edit` and
`-mask-remove`. The marking is the field `marking` of the picture choice's item.

| `config` key | Holds |
| --- | --- |
| `prefix`, `choice()` | The id prefix; the picture choice, which is created after the marking |
| Optional: `isOffered()` | Whether the screen takes a marking now (Image: by model); without it always |
| Optional: `usedPart(width, height)` | The part of the picture that is used, bright in the dialog; without it the whole picture |
| `dialogWords`, `markedText` | The dialog's `{title, hint, markFirst}`; the announcement after "Use the marking" |
| `onChange()` | The user set or removed the marking: the screen calls `render` and checks its form |
| Optional: `focusAfterMarking` | The button that takes the focus then; `<prefix>-mask-edit` without it, and while it is disabled or hidden |

It returns `{markButton, buttons, chosen, render, open, closeForOtherPicture, restore, upload}`:
`chosen()` is the `File` or null, `buttons` go to the choice's `waitingButtons`, `upload` is
its `secondUpload`, `restore(item, restoredItem)` serves its `onRestored`, and the screen calls
`closeForOtherPicture` and `render` at each change of the choice.

## Marking dialog (`client/js/mask-dialog.js`)

`webui.maskDialog.open(opener, original, startFile, part, dialogWords, onClose)` lets the user
paint over a part of a picture in `#mask-dialog`. `original` is
`{width, height, previewUrl}`, `startFile` an earlier marking or null, `part`
`{left, top, width, height}` the area the image is made from (`usedPart` in
`image.js`, the server's centred crop; Erase: the whole picture); the rest is dark.
`dialogWords` is `{title, hint, markFirst}`, the last the reason of "Use the marking" while nothing is marked. `onClose(file)` gets an
opaque PNG of the picture's size, white where marked and black elsewhere, or null
after Cancel, Escape, another address or `close()`. The promise rejects when
`startFile` cannot be read. `webui.maskDialog.fileOfBoxes(width, height, boxes)` promises
the same kind of PNG without the dialog, with the boxes `{x, y, width, height}` marked.

`#mask-canvas` has the picture's full size whatever its size on screen, and holds
the marking as opaque pixels of one colour; pointer places are converted to
picture pixels. A pixel counts as marked from half opacity up. Undo keeps the
last 50 strokes, clears and inversions and draws them again over `baseCanvas`,
which holds the earlier ones, so no picture snapshots pile up.

## Transcript texts (`client/js/transcript-texts.js`)

Loaded before `taskscreen.js`. `webui.transcriptTexts` holds the whole texts of the
transcripts, also in lower case, for the search of [Results](#results) and Transcribe. The key is the
output's `url`, which contains the id and changes with every correction, so an
old text is never found.

| Function | Does |
| --- | --- |
| `load(outputs)` | Sends `GET /api/outputs/transcript?texts=1&limit=200` when an output has an unknown `url`, one request at a time; a `url` that comes up during a request causes at most one more after it. The reply replaces all texts. `webui:transcript-texts` on `document` tells the end, also of a failure. The screens call it only while a search has words |
| `hintText(outputs)` | The sentence about the reading, a failure or the texts left out ([`DESIGN.md`](../DESIGN.md) `#results-hint`), or `''` |
| `lowerText(output)` | The lower-case text, `''` while unknown; `outputSearchText` adds it to `info.preview` |
| `excerpt(output, words, visibleText)` | The text around the first word that the transcript has and `visibleText` lacks, or `''`. A lower-case text can be longer than the original (İ), so `originalPos` translates its positions. Goes in as text, never as HTML |

## Subtitle cues (`client/js/subtitle-cues.js`)

Loaded before `speak.js`, `translate.js` and `transcribe.js`. `webui.subtitleCues` serves the three:

| Name | Does |
| --- | --- |
| `parseCues(vtt, offsetSeconds)` | The cues `{startSeconds, text}` of a VTT file as the server writes it, `offsetSeconds` later than in the file; throws when there are none |
| `parseFile(text)` | `{cues: [{start_ms, end_ms, text}], leftOutCount}` of an SRT or VTT file of any program, sorted by start, each text one line without markup. A cue starts at its times line, so missing or extra empty lines and numbers do no harm; a line of digits is the next cue's number only where its place or value says so. `leftOutCount`: the cues without text, duration or readable times |
| `cueLine(cue, onPlay)` | The `.transcript-cue` line of a cue: a button that calls `onPlay(cue)`, or a plain line without `onPlay`. The text goes in as text, never as HTML |
| `setSaveLinks(screen, output, baseName)` | Points `#<screen>-save-srt` and `#<screen>-save-vtt` at the output's `srt_url` and `vtt_url`, saved as `<baseName>.srt` and `<baseName>.vtt` |

## Sound file (`client/js/sound-file.js`)

Loaded before `chat.js`, `transcribe.js` and `sound-choice.js`. `webui.soundFile` reads a sound
in the page for the three: `decode(file, sampleRate)` (a file above `FILE_BYTES_MAX`, 1 GB,
gives `{isFileTooLarge: true}` unread; else `decodeAudioData` of an
`OfflineAudioContext` at `sampleRate`, default 16,000 Hz, which resamples while it decodes),
`soundFields(decoded, secondsMax)` (`{isFileTooLarge, seconds, samples}`;
`samples` is the per-sample average of all channels as a `Float32Array`, null
above `secondsMax` or for a file too large; `secondsMax` null = no limit
known), `wavFile(channels, sampleRate, gain)` (each sample times `gain`, clamped to
-1..1, times 32767: a 16-bit PCM WAV with the 44-byte header), `levelAboveFullScaleDb(channels)` (how far
they must be turned down to fit full scale, 0 when they fit), `wavFileBelow(channels, sampleRate, levelDb)` (that WAV turned down), `wavBlob(samples)`
(the same for the 16 kHz mono samples of Transcribe and Chat),
`headerFields(file)` (a promise of `{sampleRate, seconds}` from the header, without
decoding: the rate of WAV and FLAC files, else 0; the length of WAV, FLAC and MP4 files, else NaN),
`estimatedSeconds(file)` (a promise of the length that the decoded first MB suggests; NaN when the file
is not longer than that or its start cannot be decoded alone), `lengthText(seconds)` ("0:31", rounded up so a
refused length never reads as the limit), `decibelText(value)` ("−18.3"), `turnedDownText(info)` (the sentence for the `turned_down_db` of a result, or `''`), `SAMPLE_RATE` (16,000), `SHORTEST_SECONDS`
(0.1) and the
sentences `unreadableText` and `tooShortText`. Transcribe keeps up to 2 hours and
sends at most its model's `limits.seconds_max`, Chat checks against `attachment_limits.sound_seconds_max`.

## Sound recorder (`client/js/sound-record.js`)

Loaded after `sound-file.js`, before `transcribe.js`.
`webui.createSoundRecorder({secondsMax(), onChange(), onFile(file)})` runs one
`MediaRecorder` recording at a time and draws nothing; the screen draws
`state()` (`idle`, `asking`, `recording`, `stopping`), `elapsedMs()` and
`note()` (the sentence to show) in `onChange`. It returns those with `start()`,
`stop()` (keeps the sound; while asking it cancels), `cancel()` and
`clearNote()`.

- `release` stops every track of the microphone. Stop, Cancel, a recorder
  error, an ended track, a failed start and `pagehide` all reach it;
  Transcribe calls `stop()` when `webui:route` names another screen. A
  permission that comes after Cancel or leaving is released at once.
- `secondsMax()` is read live. A timer and each `dataavailable` event (every
  second) check the length, because the timer of a background tab can come late.
- The browser picks the format; the file's type and extension (`webm`, `ogg`,
  `m4a`) come from `recorder.mimeType`.
- `state()` is `idle` again before `onFile`. The page uploads nothing until
  Transcribe is pressed.

## Sound player (`client/js/sound-player.js`)

Loaded after `sound-file.js`, before `transcribe.js`, `sound-choice.js` and `sound-compare.js`.
`webui.createSoundPlayer({prefix, seconds(), makeBuffer(audioContext), onRender(isPlaying), onPlayPressed()})` runs the
elements `<prefix>-player`, `-play`, `-seek` and `-play-time` of a sound decoded in the page. It plays with
Web Audio, because the CSP allows no `blob:` media. `seconds()` is 0 while there is no sound, which hides the
player; `makeBuffer` gives the `AudioBuffer` at the first Play; `onRender` is optional, and so is
`onPlayPressed`, which returns false when the screen starts the player itself later (the sound is still being read). The `AudioContext` is
made at the first Play and suspended while nothing plays.
It returns `render()`, `play(seconds, onRefused)`, `pause()`, `rewind()`, `position()`,
`replaceSound()` (`makeBuffer` and `seconds()` now give another sound: the player goes on at its position, or from the start
when that sound has ended there) and `forget()`
(the sound is gone: frees the buffer).

## Sound part (`client/js/sound-part.js`)

Loaded after `sound-file.js`, before `transcribe.js` and `sound-cut.js`.
`webui.createSoundPart({prefix, soundWord, position(), onChange()})` runs the boxes `<prefix>-start` and `-end` and their buttons
`-start-player` and `-end-player`, which write `position()` (the player's, in seconds) to a tenth of a second and call
`onChange`. `soundWord` names the sound in the sentences ("recording"). It returns `preset(seconds, secondsMax)` (From 0:00, To
at most `secondsMax`), `range(seconds)` (`{start, end, reason, invalidBox}` for a sound of that length; an empty box is its start
or end, and the shown length, rounded up, counts as the end), `markInvalid(box)`, `startBox` and `endBox`. The screen listens
to typing itself.

## Sound choice (`client/js/sound-choice.js`)

Loaded after `file-choice.js` and `sound-player.js`, before `sound-check.js`, `sound-loudness.js`, `sound-cut.js`, `sound-noise.js`, `sound-effect.js` and `sound-mix.js`.
`webui.createSoundChoice({screen, onChange(), onPlayerRender(isPlaying)})` is a [file choice](#file-choice-clientjsfile-choicejs)
(prefix `screen`, `uploadPath` `/api/uploads/audio`, no paste) with the [sound player](#sound-player-clientjssound-playerjs) of
the chosen file; `onPlayerRender` is optional. It returns the functions of the file choice and `validate()` (the
sentence that blocks the submit button, or `''`), `requestBody()` (uploads the sound: a promise of
`{upload, name, level_db}`), `formFocus()`, `pausePlayer()`, `playerPosition()`, `takeFile(file)` (chooses it unless it is the chosen one; during an
upload it waits) and `takeWaitingFile()` (for the screen to call when the upload has ended).

Two choices on one screen each set `prefix` (their ids; the submit button keeps the screen's), `dropArea` (their box, in place of
the whole screen), `waitingButtons` (the other one's Choose buttons), `isAccepting()`, `isLocked()` and `chooseFirstText`.

Optional, for Cut a Sound: `secondsMax` (default 600), `estimateFactor` (default 3: an estimated length refuses a file only from
this many times `secondsMax` on) and `makeWav(item)`. With `makeWav`, choosing a file writes no WAV;
`sourceBody()` calls `makeWav` for the WAV to send, and the screen uses `sourceBody()` in place of `requestBody()`.

The script puts "Cut this sound…" (`<prefix>-cut-first`) after the button "Choose another sound file". It shows while the chosen
sound is only too long: over `secondsMax` and at most `webui.soundCutScreen.secondsMax`, so never on Cut a Sound itself.

`webui.createSoundNextSteps({prefix, currentOutput(), fileName(output), player})` wires those of the buttons `<prefix>-transcribe`,
`-reduce-noise`, `-add-effect` and `-set-loudness` that the page has. A press reads the WAV of `currentOutput()` with
`webui.fileChoice.createResultFetch`, pauses `player` and opens the other screen with it, through `webui.fileTargets` or
`webui.soundLoudnessScreen.openFile`. `<prefix>-next-error` says why not; the screen calls the returned `clearError()` when it
shows another result.

`readSound` runs when the file is chosen. It refuses a file above 1 GB unread
and one longer than `secondsMax` (10 minutes) by `headerFields`, before the decode. When the header
tells no length (MP3, Ogg, WebM), `estimatedSeconds` refuses a file from about 30 minutes on
("This sound is about 2:00:01 long"), and one between 10 and 30 minutes is refused after the decode;
so is any long file whose start the browser cannot decode alone. It decodes a WAV or
FLAC file at the rate of its header when that is 8,000 to 48,000 Hz, else at
48,000 Hz, since resampling would round off the flat tops of a clipped sound.
A sound with a sample above full scale is turned down to fit 16 bits; the
request says by how much (`level_db`). The item keeps the WAV to send and the decoded sound for the player.
More than two channels, less than a tenth of a second and more than 40 dB above
full scale are refused too. The limits are constants of the script: no route
reports them. The [sound player](#sound-player-clientjssound-playerjs) goes back to the start when the user
leaves the screen.

## Sound compare (`client/js/sound-compare.js`)

Loaded after `sound-choice.js`, before `sound-noise.js` and `sound-effect.js`.
`webui.createSoundCompare({screen, choice, taskScreen(), onOtherResult()})` plays the result of a task screen that has a
[sound choice](#sound-choice-clientjssound-choicejs), before and after. `onOtherResult` is called when another result is shown, or none.

- One [sound player](#sound-player-clientjssound-playerjs), `<screen>-result`, plays both sides, because the CSP lets no
  `<audio>` play the chosen file. `onSideChange` calls `replaceSound()`. Its `seconds()` is the length of the side that is heard,
  because an effect can make After longer than Before.
- After is `output.url`, decoded when a new result comes on the open screen, else at the first Play.
- Before is the decoded sound of the choice, or of the WAV as sent when it was turned down (`level_db`), so that both sides are
  equally loud, unless the effect made the server turn After down. `original` keeps it in memory for the results made from the last file, so they can be compared,
  until the last of them is deleted.
- The task screen gets `onStarted`, `onDone` and `onDelete` as they are; its `validate` calls `dropUnusedSound()`, its
  `requestBody` takes the promise of `requestBody()` (`{upload, name, level_db}`), `renderResult` calls `show(output, isNew)` and
  `renderItem` `wireRow(row, output)`. The choice's `onPlayerRender` calls `pause()`.

## Job indicator and listeners

Listeners (jobs, system, connection) run inside `try`/`catch`: one that throws
is logged to the console and the others and the polling go on.

`webui.js` draws the job indicator (its `aria-label` always says it all:
"Activity: Download MusicGen Small, 42%" / "Activity: nothing is running; 1 finished since you last looked";
the short progress shows from 576 px, the title from 1200 px), the Activity
panel (each row's title links to its screen; "Stop" or "Cancel download"),
`#job-announcer` and the status line by itself. They do not show `phases`; the screens that show a job's phases read them
from the job. `renderActivity` first marks the jobs in view as seen, then draws the
indicator, the panel and, through `renderTitle`, the only writer of `document.title`,
the tab title. While the tab is hidden, `changesWhileHidden` keeps the last state change
of each job: `renderTitle` reads the ends from it, and `#job-announcer` tells the changes
when the tab shows. `renderActivity` runs on every jobs update, on `webui:route`, when
Activity opens or closes, when the tab shows, and on a `storage` event of
`webui.activity.v1`, so tabs agree. `isCountedEnd(job)` decides which ends
count, `isJobScreenShown(job)` whether the job's screen is open. Following a job
does not mark it as seen. Unseen jobs are known only after the first
`GET /api/system`, which gives `started_ms`. No `data-example` content is left in `index.html`.

### Notifications (`client/js/job-notices.js`)

Loaded after `webui.js`; `webui.jobNotices` is `{notify, leaveOut}`.

| Part | Does |
| --- | --- |
| Which ends | The listener on `webui.jobs` runs while `document.hidden` and notifies for each changed job in `webui.jobs.unseen()`, so `isCountedEnd` decides. It first merges the seen ids other tabs stored. Followed jobs count too |
| `leaveOut(isLeftOut)` | Drops the jobs for which `isLeftOut(jobId)` is true; their owner calls `notify` itself: several pictures in Classify, and several jobs from one submit except in Speak (`taskscreen.js`) |
| `notify(title, body, hash, tag)` | Shows a notification when the page is hidden and the switch is on; a click focuses the page and opens `hash` |
| Tag | Tabs replace each other's notification of one job: `webui-<started_ms>-<job id>`. All `classify` jobs share `webui-classify`, so a tab that does not run the pictures shows one at a time |
| The choice | `localStorage` `webui.notices.v1` = `on` or `off`. The page reads it and the permission again when Activity opens and before each notification |
| Constructor test | "Notifications are on." is the test: when `new Notification` throws, the switch goes off with the reason |

A hidden tab polls only while it knows of a queued or running job, every 5 s or
slower. A tab the browser discarded sends nothing.
