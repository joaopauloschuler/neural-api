# Browser client: design hand-off

For the agents that write the JavaScript and the Pascal server. The page is
`webui/client/index.html`; styles are `webui/client/css/webui.css`.

In ids, classes and this document the word is **checkpoint**. The visible text
says **model** for the same thing. "Model" never means anything else here.

## Files

| File | Holds |
| --- | --- |
| `client/index.html` | All six screens, the jobs panel, the confirm dialog, the templates |
| `client/css/webui.css` | Project styles on top of Bootstrap 5.3.9 |
| `client/js/webui-shell.js` | Screen switching from the URL hash; sets `data-bs-theme` from the system colour mode |
| `client/js/webui.js`, `client/js/checkpoints.js` | Shared layer and the checkpoint store, panels, tiles and Models screen; see `README.md` |
| `client/js/chat.js` | The Chat screen |
| `client/js/taskscreen.js`, `client/js/speak.js`, `client/js/music.js`, `client/js/image.js` | The shared part of Speak, Music and Image (`webui.createTaskScreen`), the Speak, Music and Image screens; see `README.md` "Task screens" |
| `client/vendor/` | Bootstrap and `VENDORED.md` |

## Rules that hold for every screen

### Example content

Every element that held example values had the attribute `data-example`;
all of them are stripped now. Two cases:

- A **repeated item** (`li`, `article`, `option`, `.checkpoint-panel`, the three
  `image-size` inputs and their labels, `.app-status-example`): delete the element.
- A **single element with an id** (`#status-ram`, `#image-result-image`,
  `#speak-submit-reason`, ...): keep the element, replace its content.

The four `.home-tile` elements are fixed, not repeated: keep them, set their state.
Sizes, speeds, file names and voice names in the examples are invented.

### State attributes

The JavaScript sets one attribute; `webui.css` hides what does not belong.
The JavaScript never toggles classes for visibility.

| Attribute on the container | Children declare | Values |
| --- | --- | --- |
| `data-screen-state` on `#screen-chat`, `#screen-speak`, `#screen-music`, `#screen-image` | `data-show-in="a b"` | `missing` `downloading` `loading` `ready` `generating` `failed` |
| `data-state` on one item | `data-show-when="a b"` | depends on the item, listed below |

A child without `data-show-in` / `data-show-when` is always visible.
Elements that the JavaScript hides for other reasons use the `hidden` attribute.
These hide themselves while empty: `[data-field="error"]`, `.disabled-reason`,
`.progress-file`, `#job-indicator-count`, spans in `.job-row-detail`.

### Templates

Clone `template.content.firstElementChild`. Inside a clone, find parts by
`data-field` (shows data) and `data-action` (button the user presses).
The item id goes in the attribute named in the table.

| Template | Append to | Id attribute |
| --- | --- | --- |
| `tpl-checkpoint-panel` | `#chat-checkpoint-panel`, `#speak-checkpoint-panel`, `#music-checkpoint-panel`, `#image-checkpoint-panel` (one each) | `data-checkpoint-id` |
| `tpl-checkpoint-entry` | `#checkpoints-list-chat`, `-speech`, `-music`, `-image` | `data-checkpoint-id` |
| `tpl-conversation-row` | `#chat-conversation-list` | `data-conversation-id` |
| `tpl-chat-message-user`, `tpl-chat-message-assistant` | `#chat-messages` | `data-message-id` |
| `tpl-code-block` | replaces each `<pre>` the Markdown library emits inside `.markdown-body` | none |
| `tpl-clip-row` | `#speak-clip-list`, `#music-clip-list` | `data-clip-id` |
| `tpl-image-card` | `#image-gallery` | `data-image-id` |
| `tpl-image-size-option` | `#image-size-options` (two elements: `input` + `label`; set `id`/`for`, `value`, `data-width`, `data-height`) | none |
| `tpl-job-row` | `#jobs-active-list`, `#jobs-recent-list` | `data-job-id`, `data-kind` |

### Progress bars

Every bar is `<div class="progress" role="progressbar" aria-valuenow>` with one
`.progress-bar` child. Set `aria-valuenow` (0 to 100) on the outer element and
`style.width` on the child. For a job with no fraction, add class
`is-indeterminate` to the child and set its width to 100%.

### Disabled buttons

A disabled submit button always has a sentence in its reason element
(`#chat-send-reason`, `#speak-submit-reason`, `#music-submit-reason`,
`#image-submit-reason`). Empty the reason element when the button is enabled.
Every script sets and clears its cause through `webui.setDisabledReason(button,
key, text)` and never writes `disabled` on a submit button itself: the button
stays disabled while any script has a reason, and the first reason shows.
One exception: while the only cause is an empty `#chat-input`, `#chat-send-reason`
stays empty, because the placeholder "Type a message" already says it
(`webui.setDisabledReason(button, key, true)` disables without a sentence).

### Errors

An error appears inside the screen or item where it happened. Each error text
has two parts: what happened, then what the user does next. The server sends
both in plain words; the client does not show error codes or stack traces.

## Page frame

| Element | Shows / does |
| --- | --- |
| `#screen-nav a[data-screen-link]` | Navigation. `webui-shell.js` sets `aria-current="page"` on the link of the visible screen |
| `section[data-screen]` | One per screen; `webui-shell.js` sets `hidden` on all but the one named by the hash (`#home`, `#chat`, `#speak`, `#music`, `#image`, `#checkpoints`) |
| `#job-indicator` | `data-state`: `idle`, `running`. Opens `#jobs-panel` (Bootstrap offcanvas, no code needed) |
| `#job-indicator-title`, `#job-indicator-progress` | Title and short progress ("42%", "Step 12 of 28", "96 tokens") of one running job: the generation or load job when there is one, otherwise a download |
| `#job-indicator-bar` | Fraction as `style.width`; class `is-indeterminate` when the job has no fraction |
| `#job-indicator-count` | Number of running plus queued jobs; empty when that number is below 2 |
| `#job-indicator-cancel` | Cancels the job shown in the indicator. Visible from 1200 px width; set its `aria-label` to "Cancel <title>" |
| `#job-announcer` | Visually hidden `aria-live` text: write one sentence when a job starts, finishes or fails |
| `#status-loaded-checkpoint` | Name of the checkpoint in memory, or "nothing" |
| `#status-ram` | RAM used by the server process and total RAM, "1.4 of 16 GB" |
| `#connection-lost` | Remove `hidden` when the server stops answering. `#connection-retry` reloads the page |
| `#confirm-dialog` | Bootstrap modal shared by every delete: set `#confirm-dialog-title`, `#confirm-dialog-text`, label of `#confirm-dialog-accept`; `#confirm-dialog-cancel` closes it |

### Jobs panel (`#jobs-panel`)

`#jobs-active-list` holds running and queued jobs, `#jobs-recent-list` finished
ones. `#jobs-active-empty` loses `hidden` when the first list is empty.
`#jobs-clear-recent` empties the second list.

Job row, `data-state`: `queued` `running` `done` `failed` `cancelled`.
`data-kind`: `download` `load` `generation`.

| Part | Shows / sends |
| --- | --- |
| `data-field="title"` | Kind and subject: "Download MusicGen small", "Image · <prompt start>" |
| `data-field="progress"` | Progress bar, visible while `running` |
| `data-field="progress-text"` | "42%" or "Step 12 of 28"; for a queued job, what it waits for |
| `data-field="elapsed"` | "1:12" while running, "took 0:04" / "after 0:09" when finished |
| `data-field="eta"` | "about 2 min left", empty when unknown |
| `data-field="error"` | Failure sentence, visible while `failed` |
| `data-action="cancel"` | Visible while `queued` or `running` |

## Home (`#screen-home`)

Tiles `#home-tile-chat`, `#home-tile-speak`, `#home-tile-music`,
`#home-tile-image` are links to the screens. `data-state` on each tile:

| State | Tile shows |
| --- | --- |
| `ready` | "Ready": a checkpoint for the task is on disk |
| `missing` | "Needs a download · <size>": `data-field="size"` is the size of the recommended checkpoint |
| `downloading` | "Downloading · <percent>": `data-field="percent"` |

## Screen states shared by Chat, Speak, Music, Image

| `data-screen-state` | Meaning | Visible |
| --- | --- | --- |
| `missing` | No checkpoint for this task on disk | Checkpoint panel with the Download button; the form; submit button disabled with reason |
| `downloading` | The download for this task runs | Checkpoint panel with progress and Cancel download; the form; submit disabled with reason |
| `loading` | The server loads the checkpoint | Phase log; Stop button in place of the submit button |
| `ready` | The user can submit | Form, last result, recent items |
| `generating` | The generation job for this screen runs or waits in the queue | Progress; Stop button in place of the submit button |
| `failed` | The last load or generation failed | Error alert, form, last result, recent items; the user can submit again |

Checkpoint panel (clone of `tpl-checkpoint-panel`), offered for the recommended
checkpoint of the task:

| Part | Shows / sends |
| --- | --- |
| `data-field="missing-title"` | "Chat needs a model" |
| `data-field="description"` | One or two sentences from the catalogue |
| `data-field="name"` (two places), `data-field="size"` | Button label "Download <name> (<size>)" and the downloading title |
| `data-field="error"` | Sentence shown after a failed download; the screen state goes back to `missing` |
| `data-field="other-checkpoints"` | Link to the Checkpoints screen; remove `hidden` when the catalogue has more than one checkpoint for the task |
| `data-field="progress"`, `percent`, `bytes`, `eta`, `file` | Download progress: bar, "42%", "1.0 GB of 2.4 GB", "about 2 min left", "File 3 of 7: <file name>" |
| `data-action="download"`, `data-action="cancel-download"` | Start / cancel the download job |

Phase log (`#chat-phase-log`, `#speak-phase-log`, `#music-phase-log`,
`#image-phase-log`): append one `<li data-state="running">` per phase and set
the previous one to `done` (`failed` on error). The first line names the
checkpoint that the server unloaded, when there was one, and stays first. At
most 4 lines show (that line and the last 3, else the last 4), in plain words; under each log a closed `<details
class="phase-details">` ("Details", `#chat-phase-details`,
`#speak-phase-details`, `#music-phase-details`, `#image-phase-details`) holds
the server's own phase lines in a `<pre>`.
`#chat-loading-name` and the three `#<screen>-loading-name` show the checkpoint name.

On a phone the result area is below the form: after the user submits, scroll
`#<screen>-progress` into view.

## Chat (`#screen-chat`)

| Element | Shows / sends |
| --- | --- |
| `#chat-new-conversation` | Starts an empty conversation |
| `#chat-conversation-list` | Conversation rows, newest first; the open one has `aria-current="true"` |
| `#chat-sidebar`, `#chat-sidebar-open` | The list is a column from 768 px; below that Bootstrap shows it as an offcanvas. Close it after the user opens a conversation |
| `#chat-conversation-title` | Title of the open conversation (hidden below 768 px) |
| `#chat-checkpoint-choice`, `#chat-checkpoint-select` | Chat checkpoints on disk. Set `hidden` on `#chat-checkpoint-choice` when fewer than two are on disk |
| `#chat-settings-open`, `#chat-settings` | Settings offcanvas |
| `#chat-scroll` | The scrolling element; keep it scrolled to the end while text streams unless the user scrolled up |
| `#chat-checkpoint-panel` | Slot for the checkpoint panel |
| `#chat-empty` | Remove `hidden` when the conversation has no message |
| `#chat-messages` | `role="log"`; set `aria-busy="true"` while a reply streams |
| `#chat-loading`, `#chat-loading-name`, `#chat-phase-log`, `#chat-phase-details` | Loading panel in the message column: at most the last 4 phases in plain words ("Reading the model files", "Preparing memory"), and the engine's own lines in a closed "Details" element |
| `#chat-error`, `#chat-error-title`, `#chat-error-text` | Failure with no reply to attach it to (the load failed). A failure during a reply goes in that message instead |
| `#chat-storage-reset`, `#chat-storage-reset-button` | Shown with `#chat-error` only when the saved chats could not be read: "Reset chat storage" asks, deletes them and reloads |
| `#chat-form`, `#chat-input` | Message box; Enter sends, Shift+Enter adds a line; grow the box up to its CSS `max-height` |
| `#chat-send`, `#chat-stop` | Send is disabled while the box is empty or the state is `missing` / `downloading`. Stop cancels the reply's job on the server, queued, loading, reading or streaming. Focus returns to `#chat-input` after Send, Stop and the end of a reply |
| `#chat-send-reason` | Reason while Send is disabled for a cause other than an empty box, also a settings box that holds text that is not a number in range ("Top-p in Chat settings must be a number from 0 to 1, or empty for the model's default."; the box keeps a red border and its text until fixed or emptied; the same sentence shows in `#chat-settings-invalid` under the Advanced boxes, since the panel covers the composer) |

Settings, all inside `#chat-settings-form`: `#chat-system-prompt`,
`#chat-creativity` (range 0 to 1.5, sent as temperature; mirror the value in
`#chat-creativity-value`), and under `#chat-advanced`: `#chat-max-tokens`,
`#chat-top-p`, `#chat-top-k`, `#chat-min-p`, `#chat-repetition-penalty`,
`#chat-frequency-penalty`, `#chat-presence-penalty`. A setting the user did not
choose is not sent, so the model's default applies: an empty Advanced box shows
that default as its placeholder (from `GET /api/chat/defaults/<id>`), the
creativity output reads "Model default (0.7)", and `#chat-creativity-default`
("Use the model's default") appears once the slider was moved. Emptying a box
returns it to the default; `#chat-settings-reset` ("Use the model's defaults")
returns every setting. Only one of top-p, top-k and min-p is used at a time
(the engine takes top-k, then top-p, then min-p): filling one empties the other
two, their placeholders read "0 (off)", and `#chat-advanced-help` says so in one
line. The instructions belong to the open conversation; the other settings
apply to every conversation (`localStorage` keys
`webui.chat.conversation.v1.<id>`, one per conversation, and
`webui.chat.settings.v1`).

Conversation row, `data-state`: `idle`, `renaming`.

| Part | Shows / sends |
| --- | --- |
| `data-action="open"` with `data-field="title"` | Opens the conversation |
| `data-action="rename"` | Sets state `renaming`: `data-field="title-input"` replaces the title; Enter saves, Escape cancels |
| `data-action="delete"` | Asks through `#confirm-dialog`, then deletes |

User message, `data-state`: `done`, `editing`.

| Part | Shows / sends |
| --- | --- |
| `data-field="text"` | Plain text, not Markdown |
| `data-action="copy"` | Copies the text |
| `data-action="edit"` | Sets state `editing`; `data-field="edit-input"` gets the text |
| `data-action="save-edit"` | Replaces the message, deletes the messages after it, generates again |
| `data-action="cancel-edit"` | Back to `done` |

Assistant message, `data-state`: `streaming`, `done`, `stopped` (Stop, or a
reply cut by a reload; shows "Stopped" and Regenerate), `failed`.

| Part | Shows / sends |
| --- | --- |
| `data-field="reasoning-block"` | `<details>`, closed; remove `hidden` when the reply has reasoning text |
| `data-field="reasoning"` | Reasoning text, plain |
| `data-field="text"` (`.markdown-body`) | Rendered Markdown. CSS draws the blinking cursor while `streaming` |
| `data-field="error"` | Failure sentence, visible while `failed`; the partial text stays. Not a live region: the page announces a new failure once through `#job-announcer` |
| `data-field="stats"` | "12 tokens · 8.3 tokens per second" ("1 token"; without the rate when it is unknown; empty when no token came), visible while `done` or `stopped` |
| `data-action="copy"` | Copies the Markdown source |
| `data-action="regenerate"` | CSS shows it only on the last message of `#chat-messages` |
| `.chat-message-actions` | With a mouse, transparent (`opacity: 0`) on older messages until hover or keyboard focus inside the message, so the buttons stay reachable by Tab |

Code block (`tpl-code-block`): `data-field="language"` (empty when unknown),
`data-action="copy-code"`, and the `<code>` element for the code text.

## Speak (`#screen-speak`)

| Element | Shows / sends |
| --- | --- |
| `#speak-checkpoint-panel` | Slot for the checkpoint panel |
| `#speak-form`, `#speak-text` | Text to speak |
| `#speak-voice` | One `<option>` per voice of the checkpoint; label "Name · accent, gender" |
| `#speak-speed`, `#speak-speed-value` | Range 0.5 to 2.0, shown as "1.0×" |
| `#speak-submit`, `#speak-stop`, `#speak-submit-reason` | Disabled while the text is empty or no checkpoint is on disk |
| `#speak-progress`, `#speak-loading-name`, `#speak-phase-log`, `#speak-phase-details` | Loading |
| `#speak-progress-text`, `#speak-progress-eta`, `#speak-progress-bar` | Generation progress: "Speaking part 2 of 3" (the live region; "Stopping…" after Stop), then "0:04 · about 2 s left" (not live) |
| `#speak-error`, `#speak-error-title`, `#speak-error-text` | Failure |
| `#speak-result-empty` | Remove `hidden` (and set `hidden` on `#speak-result-clip`) while there is no clip |
| `#speak-result-text`, `#speak-player`, `#speak-download` | The current clip: its text, the `<audio>` source, the file link |
| `#speak-result-note` | "Some characters could not be spoken and were skipped." when the server reports a cut part, skipped symbols or unread words; else `hidden` |
| `#speak-recent`, `#speak-clip-list` | Clip rows, newest first. Set `hidden` on `#speak-recent` when the list is empty |
| `#speak-recent-note` | "This computer keeps your newest 200 clips; older ones are deleted automatically." (the number is the server's `max_kept`) |
| `#speak-recent-more` | "Show more": the next 20 clips; `hidden` once every kept clip is listed |

Clip row: `data-field="excerpt"` (CSS cuts it to one line), `data-field="detail"`
(voice name), `data-field="duration"` ("0:06"), `data-action="play"` (puts the
clip in `#speak-player` and plays it), `data-action="download"` (an `<a>`: set
`href` and `download`), `data-action="delete"`.

## Music (`#screen-music`)

Same structure as Speak with the prefix `music-`. Differences:

| Element | Shows / sends |
| --- | --- |
| `#music-prompt` | Description of the music |
| `#music-length`, `#music-length-value` | Range and default from the server's `limits` and `defaults` (5 to 30 seconds), shown as "10 seconds"; `#music-length-min`, `#music-length-max` show the ends ("5 s") |
| `#music-length-hint` | "A longer clip takes longer to make." |
| `#music-advanced` | `#music-guidance`, `#music-top-k`, `#music-temperature`, seed. A box left empty is not sent, so the model's default applies; its placeholder shows that default; `#music-advanced-help` says so in one line. Opens by itself when a remembered form holds values |
| `#music-seed-random`, `#music-seed-fixed`, `#music-seed` | Radio pair; enable the number box only while Fixed is chosen |
| `#music-progress-text` | "Generated 6 of 10 seconds"; "Preparing the model for this request" while the server reads networks again, which happens whenever the prompt's token count or the clip length changes; "Finishing the clip" after the last step (the live region; elapsed time and ETA go in `#music-progress-eta`) |
| `#music-result-seed` | One line under the caption: "Seed 123456" (`#music-result-seed-text`, the seed the clip was made with) and the text button "Use this seed", which opens Advanced, chooses Fixed and puts that number in `#music-seed`; `hidden` when the clip has no recorded seed. The shared task-screen component drives it (`seedLineId`), so Image can use the same line |
| An invalid Advanced box | Red border (`is-invalid`) and Generate disabled with the reason "Top-k under Advanced must be a whole number from 0 to 2048, or empty for the model's default.". The number boxes of Chat, Music and Image are text boxes (`inputmode="decimal"`, `"numeric"` for whole numbers) read by one rule: optional sign, digits, at most one "." or one "," as the decimal mark ("1,5" is 1.5); anything else, and a decimal mark in a whole-number box, counts as invalid, never as empty |
| `#music-recent-note`, `#music-recent-more` | As in Speak: "This computer keeps your newest 200 music clips; older ones are deleted automatically." and Show more |
| Clip row `data-field="detail"` | Checkpoint name |

## Image (`#screen-image`)

| Element | Shows / sends |
| --- | --- |
| `#image-checkpoint-panel` | Slot for the checkpoint panel |
| `#image-form`, `#image-prompt` | Description of the image |
| `#image-reuse-note` | After Reuse settings of an image whose model is not on this computer: "The model of this image is not on this computer; the other settings were left as they are." (only the prompts and the seed were written); `hidden` again at the next Generate |
| `#image-size`, `#image-size-options` | Radio buttons named `image-size`, at most three, from the size presets of the chosen checkpoint (`tpl-image-size-option`). Label classes `size-shape-square`, `size-shape-portrait`, `size-shape-landscape` draw the outline. `#image-size` stays `hidden` until the presets are known |
| `#image-checkpoint-choice`, `#image-checkpoint-select` | Image checkpoints on disk. Set `hidden` on `#image-checkpoint-choice` when fewer than two are on disk |
| `#image-advanced` | `#image-negative-prompt` (label "Leave out of the image"; `#image-negative-prompt-help` "The negative description is used only when Guidance is above 1." while it holds text and the guidance asked, typed or default, is 1 or less), `#image-steps`, `#image-guidance` (empty boxes with the model's default as placeholder, as in Music; `#image-advanced-help`; `#image-guidance-help` "Guidance above 1 about doubles the time for each step." while guidance is above 1 for a model that runs two passes per step, Qwen-Image), seed |
| `#image-memory-warning` (also `#chat-`, `#speak-`, `#music-memory-warning`) | "Qwen-Image 2.1 needs about 13 GB of memory while it works (an estimate). This computer has 8.0 GB. The program may become very slow or stop. Choose a smaller model, or use a computer with more memory." ("needs at least about 4.0 GB of memory while it works." for an entry whose number is a lower bound) while the chosen model's estimate is above this computer's memory, both rounded to GB as shown; else `hidden`. The checkpoint panel and the Models row show the same sentence (`data-field="memory-warning"`). The first Download, Send, Speak or Generate for such a model in a page load asks through the confirm dialog with the same sentence ("Try anyway" / "Cancel"); Cancel sends nothing |
| `#image-seed-random`, `#image-seed-fixed`, `#image-seed` | As in Music |
| `#image-submit`, `#image-stop`, `#image-submit-reason` | Disabled while the prompt is empty or no checkpoint is on disk |
| `#image-progress`, `#image-loading-name`, `#image-phase-log` | Loading |
| `#image-progress-text`, `#image-progress-eta`, `#image-progress-bar` | "Step 12 of 28" (the live region), "Preparing the model for this request" while a part is read, "Preparing the image network for 768 × 512" while Stable Diffusion rebuilds for a new size, "Finishing the image" at the end; "0:20 · about 40 s left" (not live), fraction |
| `#image-error`, `#image-error-title`, `#image-error-text` | Failure |
| `#image-result-empty` | Remove `hidden` (and set `hidden` on `#image-result-figure`) while there is no image |
| `#image-result-image` | The image; set `src`, `width`, `height`, and `alt` to the prompt |
| `#image-result-prompt`, `#image-result-detail` | Prompt; "512 × 512 · 28 steps · took 1 min 12 s" |
| `#image-result-seed` | The seed line of Music: "Seed 421337" and "Use this seed" |
| `#image-download`, `#image-reuse-settings`, `#image-delete` | Actions on the image shown large |
| `#image-recent`, `#image-gallery` | Image cards, newest first, including the image shown large. Set `hidden` on `#image-recent` when the gallery is empty |
| `#image-recent-note`, `#image-recent-more` | As in Speak: "This computer keeps your newest 200 images; older ones are deleted automatically." and Show more |

Image card: `data-action="open"` (shows the image large in `#image-result`),
`data-field="thumbnail"` (`<img>`), `data-field="prompt"` (CSS cuts it to two
lines), `data-action="reuse-settings"` (copies prompt, size, checkpoint and all
Advanced values including the seed as Fixed into the form),
`data-action="download"`, `data-action="delete"`.

## Checkpoints (`#screen-checkpoints`)

| Element | Shows |
| --- | --- |
| `#checkpoints-folder-path` | Absolute path of the checkpoint folder |
| `#checkpoints-disk-use`, `#checkpoints-disk-free` | "5.3 GB used", "212 GB free" |
| `#checkpoints-group-chat`, `-speech`, `-music`, `-image` | One group per task; set `hidden` on a group with no entry |

Checkpoint entry, `data-task`: `chat` `speech` `music` `image`; `data-state`:

| State | Status text | Buttons |
| --- | --- | --- |
| `not-downloaded` | "Not downloaded" | Download |
| `partial` | "Not downloaded · 1.2 GB downloaded" (some files of an earlier download are on disk) | Download, plus a secondary "Delete files" |
| `downloading` | "Downloading" plus bar, percent, bytes, ETA, current file | Cancel download |
| `on-disk` | "Downloaded" | Delete |
| `loading` | "Loading into memory" | Delete |
| `loaded` | "Downloaded · in memory now" | Delete |

Parts: `data-field="name"`, `description`, `size`, `partial-bytes`, `recommended` (badge; remove
`hidden` for the checkpoint the task screens offer), `progress`, `percent`,
`bytes`, `eta`, `file`, `error` (failed download; state stays `not-downloaded` or `partial`),
`data-action="download"`, `cancel-download`, `delete` (asks through
`#confirm-dialog`; the text names the size that the delete frees).

## Wording rules for visible text

- "Model" for a checkpoint. "Download", "Delete", "Stop", "Cancel download":
  the button names the action.
- Sentence case. No exclamation marks. No "please".
- Sizes: MB below 1 GB, otherwise GB with one decimal below 10 GB. Durations:
  "0:06" for clips and elapsed time, "about 40 s left" / "about 2 min left" for an ETA.
- A missing-checkpoint title is "<Screen> needs a model" (Speak: "a voice model").
- An error is two sentences: what happened; what to do next. It names the
  button to press with the label the button has.
- Technical terms (tokens, top-p, guidance, seed, steps) appear only inside
  Advanced, in the stats line under a reply, and in progress text.
- The negative prompt is labelled "Leave out of the image".

## What the server must provide for this design

- Per catalogue entry: id, display name, task, size in bytes, description, state,
  and a flag for the recommended checkpoint of each task.
- Per image checkpoint: up to three size presets (name, width, height).
- Per speech checkpoint: the voice list (id, name, accent, gender).
- Download progress: fraction, bytes done and total, current file name, file i of n, ETA.
- Load progress: one phase line at a time, including the name of the checkpoint the server unloaded.
- Process RAM in use and total RAM; checkpoint folder path, bytes used, bytes free.
- Per chat reply: token count and tokens per second (the usage chunk). For a
  model whose defaults say `"reasoning": true`, the client splits a leading
  reasoning section from the answer at the first `</think>` outside a fenced
  code block (an opening `<think>` is optional, because Qwen thinking
  templates put it in the prompt).
