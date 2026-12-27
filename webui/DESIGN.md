# Browser client: design hand-off

For the agents that write the JavaScript and the Pascal server. The page is
`webui/client/index.html`; styles are `webui/client/css/webui.css`.

In ids, classes and this document the word is **checkpoint**. The visible text
says **model** for the same thing. "Model" never means anything else here.

## Files

| File | Holds |
| --- | --- |
| `client/index.html` | Screens, Activity panel, dialogs and templates |
| `client/css/webui.css` | Project styles on top of Bootstrap 5.3.9 |
| `client/js/webui-theme.js` | Loaded in `<head>`: sets `data-bs-theme` before the first paint and drives `#theme-toggle`; see "Colours" |
| `client/js/webui-shell.js` | Screen switching from the URL hash |
| `client/js/webui.js`, `client/js/checkpoints.js` | Shared layer and the checkpoint store, panels, tiles and model choices; see `docs/CLIENT.md` |
| `client/js/job-notices.js` | The switch "Notify me when a task finishes" in Activity and its notifications; see "Activity panel" |
| `client/js/checkpoints-screen.js` | The Models screen: list of groups, filters, detail pane |
| `client/js/checkpoints-space.js` | The dialog "Free up space" (`#free-space-dialog`) |
| `client/js/checkpoints-add.js` | The dialog "Add a chat model" (`#add-model-dialog`) |
| `client/js/home.js` | Recent results on Home; see `docs/CLIENT.md` "Home" |
| `client/js/results.js` | The Results screen, and the tools and row builder it shares with Home; see `docs/CLIENT.md` "Results" |
| `client/js/home-file.js` | The file area on Home; see `docs/CLIENT.md` "Home" |
| `client/js/chat.js` | The Chat screen |
| `client/js/math-text.js` | The formulas in the answers of Chat and the Coder (`webui.mathText`); see `docs/CLIENT.md` "Chat" |
| `client/js/coder.js` | The Coder screen |
| `client/js/engine-settings.js` | Speed and memory in the settings panel (Chat, and the link on Music and Image); see `docs/CLIENT.md` |
| `client/js/taskscreen.js`, `client/js/speak.js`, `client/js/music.js`, `client/js/synth-sound.js`, `client/js/image.js`, `client/js/enlarge.js`, `client/js/video-mode.js`, `client/js/video-choice.js`, `client/js/subtitle-video.js`, `client/js/cutout.js`, `client/js/colorize.js`, `client/js/blur.js`, `client/js/detect.js`, `client/js/erase.js`, `client/js/describe.js`, `client/js/transcribe.js`, `client/js/translate.js`, `client/js/transcript-texts.js`, `client/js/transcript-join.js`, `client/js/transcript-edit.js`, `client/js/sound-check.js`, `client/js/sound-loudness.js`, `client/js/sound-cut.js`, `client/js/sound-noise.js`, `client/js/sound-effect.js`, `client/js/sound-mix.js` | Speak, Music, Synth Sound, Image, Image Enlarge, Cut Out, Colorize, Blur Background, Find Objects, Erase, Describe Pictures, Transcribe, Translate, Add subtitles to a video, Check a Sound, Set the loudness, Cut a Sound, Reduce Background Noise, Add Echo or Room Sound and Put Music behind a Voice share `webui.createTaskScreen`. Image Enlarge, Cut Out and Find Objects use `video-mode.js` for video. See [Task screens](docs/CLIENT.md#task-screens-clientjstaskscreenjs). |
| `client/js/agent.js` | [Prompt and reply fields](docs/CLIENT.md#agent-prompts-and-replies) for Synth Sound, Music and Synth Music. Both Synth screens offer local Chat. Synth Sound and Music share a review dialog. |
| `client/js/picture-screen.js` | The shared part of Image Enlarge, Cut Out, Colorize, Blur Background, Find Objects, Erase, Describe Pictures, Moving 3D Photo and Classify, one picture in and one picture (or a sentence, a GIF, or a list of classes) out (`webui.createPictureScreen`), and the Enlarge, Cut out, Ask in Chat, Classify and Use in… actions on every picture result; see `docs/CLIENT.md` "Picture screens" |
| `client/js/file-several.js` | The list of 2 to 20 files chosen at once and the entries of its run, for any kind of file (`webui.createFileSeveral`); see `docs/CLIENT.md` "Picture screens" |
| `client/js/picture-several.js` | 2 to 20 pictures at once on Image Enlarge, Cut Out, Colorize, Blur Background, Find Objects and Describe Pictures (`webui.createPictureSeveral`): reading, checking and uploading the pictures of that list; see `docs/CLIENT.md` "Picture screens" |
| `client/js/subtitle-cues.js` | The lines and times of a subtitle file, the server's or the user's, and the links that save it, shared by Speak, Transcribe and Translate; see `docs/CLIENT.md` "Subtitle cues" |
| `client/js/sound-file.js` | A sound file read in the page (decode, 16-bit WAV, length; for Transcribe and Chat at 16 kHz with the channels averaged), shared by Transcribe, Chat, Check a Sound, Set the loudness, Cut a Sound, Reduce Background Noise, Add Echo or Room Sound and Put Music behind a Voice; see `docs/CLIENT.md` "Sound file" |
| `client/js/sound-record.js` | A recording from the microphone (permission, length limit, releasing the microphone) for Transcribe; see `docs/CLIENT.md` "Sound recorder" |
| `client/js/sound-player.js` | Play, Pause and position for a sound decoded in the page, shared by Transcribe, Check a Sound, Set the loudness, Cut a Sound, Reduce Background Noise, Add Echo or Room Sound and Put Music behind a Voice; see `docs/CLIENT.md` "Sound player" |
| `client/js/sound-part.js` | The From and To boxes that mark a part of a sound, with "Use player position", shared by Transcribe and Cut a Sound; see `docs/CLIENT.md` "Sound part" |
| `client/js/sound-choice.js` | The sound file of Check a Sound, Set the loudness, Cut a Sound, Reduce Background Noise and Add Echo or Room Sound, and both of Put Music behind a Voice: the file choice with its player, the limits and their sentences; see `docs/CLIENT.md` "Sound choice" |
| `client/js/sound-compare.js` | The player of a result heard before and after, shared by Reduce Background Noise and Add Echo or Room Sound; see `docs/CLIENT.md` "Sound compare" |
| `client/js/datasets.js`, `client/js/dataset-pictures.js`, `client/js/dataset-check.js`, `client/js/dataset-picture-change.js`, `client/js/dataset-add.js`, `client/js/dataset-transform.js`, `client/js/classifiers.js`, `client/js/classifiers-hub.js` | [Datasets](docs/CLIENT.md#datasets), including image imports, View pictures, adding, moving or removing pictures, and Transform |
| `client/js/classifiers.js`, `client/js/classifiers-network.js`, `client/js/classifiers-train.js`, `client/js/classifiers-file.js`, `client/js/classifiers-details.js`, `client/js/classify-batch.js`, `client/js/classify-explanation.js`, `client/js/classifiers-classify.js` | [Train](docs/CLIENT.md#classifiers), including dataset and starting point selection, the network editor, training runs, trained models, Training details and Classify |
| `client/js/file-choice.js` | The file a task starts from (choose, drop, paste, an earlier result; the guards during an upload and against late reads; upload with "Preparing…" / "Sending…"), shared by the picture choice and the sound of Transcribe, Check a Sound, Set the loudness, Cut a Sound, Reduce Background Noise, Add Echo or Room Sound and Put Music behind a Voice; see `docs/CLIENT.md` "File choice" |
| `client/js/image-choice.js` | The picture a task starts from (the file choice for an image: checks, PNG conversion) and the before / after view, shared by Image Enlarge, Cut Out, Colorize, Blur Background, Moving 3D Photo, Find Objects, Erase, Describe Pictures and Image edit; its picture reading, checks, thumbnail and conversion also serve Chat; see `docs/CLIENT.md` "Picture choice" |
| `client/js/crop-dialog.js` | The dialog "Crop the image" of the picture choice (Image Enlarge, Cut Out, Colorize, Blur Background, Moving 3D Photo, Find Objects, Erase, Describe Pictures and Image edit); see `docs/CLIENT.md` "Picture choice" |
| `client/js/image-styles.js` | The Style box and the dialog "Add a style" (`#add-style-dialog`) of the Image screen; see `docs/CLIENT.md` "Image" |
| `client/js/mask-dialog.js` | The marking dialog (`#mask-dialog`) of the Image screen ("Change only a part") and Erase ("Mark what to erase"); see `docs/CLIENT.md` "Marking dialog" |
| `client/js/picture-marking.js` | The marking of the chosen picture on the Image screen and Erase: its buttons and its upload; see `docs/CLIENT.md` "Picture marking" |
| `client/js/erase.js` | The Erase screen; see "Erase" |
| `client/js/describe.js` | The Describe Pictures screen; see "Describe Pictures" |
| `client/js/sort-texts.js` | The Sort Texts screen; see "Sort Texts" |
| `client/js/label-texts.js` | The Label Texts from Examples screen; see "Label Texts from Examples" |
| `client/js/text-table.js` | The Make a Table from Texts screen; see "Make a Table from Texts" |
| `client/js/predict-column.js`, `client/js/csv-table.js` | The Predict a Column screen, and the names, decimal mark and column types of its CSV file; see "Predict a Column" |
| `client/js/forecast.js` | The Forecast a Column screen, on `csv-table.js` too; see "Forecast a Column" |
| `client/js/search-texts.js` | The Search by Meaning screen; see "Search by Meaning" |
| `client/js/find-duplicates.js` | The Find Duplicates screen; see "Find Duplicates" |
| `client/js/match-tables.js` | The Match Two Tables screen; see "Match Two Tables" |
| `client/js/stack-tables.js` | The Put Tables Together screen; see "Put Tables Together" |
| `client/js/group-rows.js` | The Group Rows screen; see "Group Rows" |
| `client/js/unusual-rows.js` | The Find Unusual Rows screen; see "Find Unusual Rows" |
| `client/js/table-totals.js` | The Totals of a Table screen; see "Totals of a Table" |
| `client/js/chart-table.js`, `client/js/table-chart.js` | The Chart from a Table screen, and its drawing; see "Chart from a Table" |
| `client/js/photo-list.js` | The choice of many photos of Find Similar Photos and Find Photos by Words; see `docs/CLIENT.md` "Photo list" |
| `client/js/find-photos.js` | The Find Photos by Words screen; see "Find Photos by Words" |
| `client/js/similar-photos.js` | The Find Similar Photos screen; see "Find Similar Photos" |
| `client/js/animated-gif.js` | The Make an Animated GIF screen; see "Make an Animated GIF" |
| `client/js/moving-photo.js` | The Moving 3D Photo screen; see "Moving 3D Photo" |
| `client/js/gif-view.js` | The GIF of a result and its button "Show still picture" / "Play", for Make an Animated GIF and Moving 3D Photo; see `docs/CLIENT.md` "GIF view" |
| `client/js/table-file.js` | A CSV or Excel file of a form with its sheet and column, two each for Match Two Tables and Label Texts from Examples, one each for Totals of a Table and Chart from a Table; see `docs/CLIENT.md` "Table file" |
| `client/js/typed-table.js` | A CSV or Excel file of a form with a type per column, for Predict a Column, Group Rows and Find Unusual Rows; see `docs/CLIENT.md` "Typed table" |
| `client/js/prediction-text.js` | The sentences about the quality of a small network, for Predict a Column and Label Texts from Examples; see `docs/CLIENT.md` "Prediction text" |
| `client/js/line-chart.js` | The chart of a forecast; see `docs/CLIENT.md` "Forecast a Column" |
| `client/js/table-job.js` | A screen that starts one job and shows the saved table it makes, for `text-job.js`, Label Texts from Examples, Predict a Column, Forecast a Column, Find Duplicates, Match Two Tables, Put Tables Together, Group Rows, Find Unusual Rows, Totals of a Table, Find Similar Photos, Find Photos by Words and Search by Meaning; see `docs/CLIENT.md` "Table job" |
| `client/js/text-list.js`, `client/js/text-job.js` | The list of texts, also for Find Duplicates and Search by Meaning, and the job with its tables, of Sort Texts and Make a Table from Texts; see `docs/CLIENT.md` "Text list" and "Text job" |
| `client/js/kept-table.js` | The saved tables of a screen: the list, Save CSV, Save as Excel, Use in…, Rename, Keep and Delete, used by `table-job.js`; see `docs/CLIENT.md` "Kept tables" |
| `client/js/cell-edit.js` | The correction of a cell of a saved table, used by `kept-table.js`; see `docs/CLIENT.md` "Kept tables" |
| `client/js/zip-xml.js` | The ZIP file and XML of Excel and Word files; see `docs/CLIENT.md` "ZIP and XML" |
| `client/js/docx-file.js` | Word files read in the page, for Chat, Translate and Speak; see `docs/CLIENT.md` "Word files" |
| `client/js/xlsx-file.js` | Excel files read in the page, for the twelve screens that take a CSV file; see `docs/CLIENT.md` "Excel files" |
| `client/js/xlsx-write.js` | The Excel file of "Save as Excel" on these screens, Find Similar Photos, Find Photos by Words and the tables in Chat; see `docs/CLIENT.md` "Excel files written" |
| `client/js/csv-file.js` | CSV files made in the page, for Describe Pictures, Classify, Sort Texts, Label Texts from Examples, Make a Table from Texts, Predict a Column, Forecast a Column, Find Duplicates, Match Two Tables, Put Tables Together, Group Rows, Find Unusual Rows, Totals of a Table, Find Similar Photos, Find Photos by Words and Search by Meaning, and read in the page, for all of these but Describe Pictures, Classify, Find Similar Photos and Find Photos by Words; see `docs/CLIENT.md` "Describe Pictures" |
| `client/js/background-choice.js` | The radio group of backgrounds with swatches, shared by both modes of Cut Out, and the user's picture as a background (`webui.createBackgroundChoice`); see `docs/CLIENT.md` "Background choice" |
| `client/studio/` | [Synth Music](docs/CLIENT.md#synth-music) Library and Studio ES modules, `library.css` and `studio.css` |
| `client/vendor/` | Bootstrap 5.3.9, marked, DOMPurify, highlight.js (with Delphi/Pascal), KaTeX, and `VENDORED.md` (versions, sources, sha256) |

## Rules that hold for every screen

### Example content

Every element that held example values had the attribute `data-example`;
all of them are stripped now. Two cases:

- A **repeated item** (`li`, `article`, `option`, `.checkpoint-panel`, the three
  `image-size` inputs and their labels, `.app-status-example`): delete the element.
- A **single element with an id** (`#status-ram`, `#image-result-image`,
  `#speak-submit-reason`, ...): keep the element, replace its content.

Keep the fixed `.home-tile` elements. The Coder, Train, Models and Datasets tiles
have no status line. The Synth Music, Synth Sound, Check a Sound, Cut a Sound, Reduce Background Noise, Add Echo or Room Sound and Put Music behind a Voice tiles always show “Ready”.
Sizes, speeds, file names and voice names in the examples are invented.

### State attributes

The JavaScript sets one attribute; `webui.css` hides what does not belong.
The JavaScript never toggles classes for visibility.

| Attribute on the container | Children declare | Values |
| --- | --- | --- |
| `data-screen-state` on `#screen-chat`, `#screen-coder`, `#screen-speak`, `#screen-music`, `#screen-synth-sound`, `#screen-image`, `#screen-enlarge`, `#screen-enlarge-video`, `#screen-cutout`, `#screen-cutout-video`, `#screen-colorize`, `#screen-blur`, `#screen-moving-photo`, `#screen-detect`, `#screen-detect-video`, `#screen-erase`, `#screen-describe`, `#screen-transcribe`, `#screen-translate`, `#screen-subtitle-video`, `#screen-animated-gif`, `#screen-sound-check`, `#screen-sound-loudness`, `#screen-sound-cut`, `#screen-sound-noise`, `#screen-sound-effect`, `#screen-sound-mix` | `data-show-in="a b"` | `missing` `downloading` `loading` `ready` `generating` `failed` `unusable` |
| `data-state` on one item | `data-show-when="a b"` | depends on the item, listed below |
| `data-state` on `#add-model-content` | `data-show-when="a b"` | `ask` `checking` `found` `adding` `listed` |
| `data-state` on `#classifiers-pictures` in the image import template | `data-show-when="a b"` | `empty` `reading` `chosen` `sending` `hub` `downloading` `saved` |
| `data-state` on `#classifiers-train` | `data-show-when="a b"` | `loading` `unusable` `chosen` `ready` `queued` `running` `done` `failed` `cancelled` |

A child without `data-show-in` / `data-show-when` is always visible.
Elements that the JavaScript hides for other reasons use the `hidden` attribute.
These hide themselves while empty: `[data-field="error"]`, `.disabled-reason`,
`.form-error` (the sentence under a refused field), `#add-model-status`,
`.progress-file`, `#job-indicator-count`, spans in `.job-row-detail`.

### Templates

Clone `template.content.firstElementChild`. Inside a clone, find parts by
`data-field` (shows data) and `data-action` (button the user presses).
The item id goes in the attribute named in the table.

| Template | Append to | Id attribute |
| --- | --- | --- |
| `tpl-checkpoint-panel` | `#chat-checkpoint-panel`, `#speak-checkpoint-panel`, `#music-checkpoint-panel`, `#image-checkpoint-panel`, `#transcribe-checkpoint-panel`, `#translate-checkpoint-panel`, `#cutout-checkpoint-panel`, `#colorize-checkpoint-panel`, `#blur-checkpoint-panel`, `#moving-photo-checkpoint-panel`, `#detect-checkpoint-panel`, `#erase-checkpoint-panel`, `#describe-checkpoint-panel` (one each) | `data-checkpoint-id` |
| `tpl-checkpoint-row` | `#checkpoints-local-list`, `#checkpoints-all-list` | `data-group`, `data-block` (`local` or `all`) |
| `tpl-checkpoint-variant` | `#checkpoint-pane-variants` | `data-checkpoint-id` |
| `tpl-free-space-row` | `#free-space-list` | `data-checkpoint-id` |
| `tpl-home-result` | `#home-result-list` | none (the link's `href`) |
| `tpl-conversation-group` | `#chat-conversation-list` (a heading and its `ul`) | the heading's `id` |
| `tpl-conversation-row` | A group's `ul` in `#chat-conversation-list` | `data-conversation-id` |
| `tpl-chat-message-user`, `tpl-chat-message-assistant` | `#chat-messages` | `data-message-id` |
| `tpl-chat-attachment` | `#chat-attachments` (a card to send), a user message's `data-field="attachments"` | `data-attachment-pos` in a message |
| `tpl-chat-table-actions` | after each `<table>` of a `done` or `stopped` answer in `#chat-messages` | `data-table-pos` (from 0) |
| `tpl-code-block` | replaces each `<pre>` the Markdown library emits inside `.markdown-body` | none |
| `tpl-clip-row` | `#speak-clip-list`, `#music-clip-list`, `#synth-sound-clip-list`, `#sound-loudness-list`, `#sound-cut-list`, `#sound-noise-list`, `#sound-effect-list`, `#sound-mix-list` | `data-clip-id`, `data-output-id` |
| `tpl-clip-comparison` | Start of `#music-result-clip` and `#synth-sound-result-clip` | none |
| `tpl-recent-search` | Beside the heading of each recent list of a task screen | none |
| `tpl-recent-selection`, `tpl-row-select` | The bar above each recent list and the conversation list, and the checkbox of their rows, see "Select several results" and "Several conversations" | none |
| `tpl-row-keep`, `tpl-result-keep` | Before Delete of each recent row and of each result panel of a task screen, and of the saved tables of Sort Texts and Make a Table from Texts | none |
| `tpl-result-rename`, `tpl-result-rename-form` | Before Keep of each such result panel, and under its buttons | none |
| `tpl-reuse-undo` | After `#speak-reuse-note`, `#music-reuse-note` and `#image-reuse-note` | none |
| `tpl-agent-exchange` | `#agent-exchange` or `#studio-agent-fields` | none |
| `tpl-image-card` | `#image-gallery` | `data-image-id` |
| `tpl-picture-card` | `#enlarge-gallery`, `#cutout-gallery`, `#colorize-gallery`, `#blur-gallery`, `#moving-photo-gallery`, `#detect-gallery`, `#erase-gallery`, `#describe-gallery`, `#animated-gif-gallery` | `data-image-id` |
| `tpl-picture-several-row` | `#enlarge-several-list`, `#cutout-several-list`, `#colorize-several-list`, `#blur-several-list`, `#detect-several-list`, `#describe-several-list`, `#transcribe-several-list` | none (`data-state`: `chosen`, `refused`) |
| `tpl-transcript-row` | `#transcribe-list`, `#translate-list`, `#subtitle-video-list`, `#sound-check-list` | `data-transcript-id` on Transcribe |
| `tpl-sort-category` | `#sort-texts-categories` | none |
| `tpl-cell-edit` | In the pressed cell of `#sort-texts-rows` and `#text-table-rows` | none |
| `tpl-table-column` | `#text-table-columns` | none |
| `tpl-typed-column` | `#predict-column-columns`, `#group-rows-columns`, `#unusual-rows-columns` | none |
| `tpl-group-card` | `#group-rows-rows` | `data-state` (`idle`, `renaming`) on its name |
| `tpl-predict-column-try` | `#predict-column-try-fields` | none |
| `tpl-transcript-line` | `#transcript-edit-lines` | none |
| `tpl-dataset-entry` | `#datasets-installed-list`, `#datasets-available-list` | `data-dataset-id` |
| `tpl-training-row` | `#classifiers-training-list` | `data-job-id`, `data-state` |
| `tpl-dataset-row` | `#classifiers-dataset-list` | `data-dataset-id`, `data-dataset-state` (`ready`, `receiving`, `broken`) |
| `tpl-trained-row` | `#classifiers-model-list` | `data-checkpoint-id`, `data-state` (`idle`, `renaming`) |
| `tpl-image-size-option` | `#image-size-options` (two elements: `input` + `label`; set `id`/`for`, `value`, `data-width`, `data-height`) | none |
| `tpl-job-row` | `#jobs-active-list`, `#jobs-recent-list` | `data-job-id`, `data-kind` |

### Progress bars

Every bar is `<div class="progress" role="progressbar" aria-valuenow>` with one
`.progress-bar` child. Set `aria-valuenow` (0 to 100) on the outer element and
`style.width` on the child. For a job with no fraction, add class
`is-indeterminate` to the child and set its width to 100%.

### Disabled buttons

A disabled submit button always has a sentence in its reason element
(`#chat-send-reason`, `#speak-submit-reason`, `#music-submit-reason`, `#synth-sound-submit-reason`,
`#image-submit-reason`, `#enlarge-submit-reason`, `#cutout-submit-reason`, `#colorize-submit-reason`, `#blur-submit-reason`, `#moving-photo-submit-reason`, `#detect-submit-reason`, `#erase-submit-reason`, `#describe-submit-reason`, `#transcribe-submit-reason`, `#translate-submit-reason`, `#sort-texts-submit-reason`, `#label-texts-submit-reason`, `#text-table-submit-reason`, `#search-texts-submit-reason`, `#predict-column-submit-reason`, `#forecast-submit-reason`, `#find-duplicates-submit-reason`, `#match-tables-submit-reason`, `#stack-tables-submit-reason`, `#group-rows-submit-reason`, `#unusual-rows-submit-reason`, `#table-totals-submit-reason`, `#find-photos-submit-reason`, `#similar-photos-submit-reason`, `#animated-gif-submit-reason`, `#subtitle-video-submit-reason`, `#sound-check-submit-reason`, `#sound-loudness-submit-reason`, `#sound-cut-submit-reason`, `#sound-noise-submit-reason`, `#sound-effect-submit-reason`, `#sound-mix-submit-reason`; "Copy text", "Speak" and
"Ask in Chat" of a text share `#transcribe-copy-reason`, "Enlarge again" has
`#enlarge-again-reason`, the Enlarge and Cut out buttons of a result
`#image-enlarge-reason`, `#image-cutout-reason`, `#enlarge-cutout-reason`,
`#cutout-enlarge-reason`, `#colorize-enlarge-reason`, `#colorize-cutout-reason`,
`#blur-enlarge-reason`, `#blur-cutout-reason`, `#detect-enlarge-reason`, `#detect-cutout-reason`, `#erase-again-reason`, `#erase-enlarge-reason` and `#erase-cutout-reason`, "Hide selected" and "Erase…" `#detect-hide-reason`, their Classify buttons
`#<prefix>-classify-reason`, the
"Edit" buttons of a result `#image-edit-reason`, `#enlarge-edit-reason`,
`#cutout-edit-reason`, `#colorize-edit-reason`, `#blur-edit-reason`, `#detect-edit-reason` and `#erase-edit-reason`, Train’s `#classifiers-start-next-reason`, `#classifiers-network-next-reason`
and `#classifiers-train-start-reason`, each image import dialog’s own reasons
and each dataset row’s `data-field="delete-reason"`, "Save as MP3" of Speak,
Music, Synth Sound, Set the loudness, Cut a Sound, Reduce Background Noise, Add Echo or Room Sound and Put Music behind a Voice `#speak-mp3-reason`, `#music-mp3-reason`,
`#synth-sound-mp3-reason`, `#sound-loudness-mp3-reason`, `#sound-cut-mp3-reason`, `#sound-noise-mp3-reason`, `#sound-effect-mp3-reason` and `#sound-mix-mp3-reason`, which the rows' MP3 buttons name too).
"Making the MP3…" and "Making the JPEG…" disable without a sentence: the label says it. Empty the reason element when the button is enabled.
Every script sets and clears its cause through `webui.setDisabledReason(button,
key, text)` and never writes `disabled` on a submit button itself: the button
stays disabled while any script has a reason, and the first reason shows.
The add dialog's Add buttons share `#add-model-add-reason`, and Remove from
list in the Models pane has `#checkpoint-pane-remove-reason`.
One exception: while the only cause is an empty `#chat-input`, `#chat-send-reason`
stays empty, because the placeholder "Type a message (Enter sends, Shift+Enter
starts a new line)" already says it
(`webui.setDisabledReason(button, key, true)` disables without a sentence).

### Errors

An error appears inside the screen or item where it happened. Each error text
has two parts: what happened, then what the user does next. The server sends
both in plain words; the client does not show error codes, HTTP status texts,
exception class names or stack traces. A failure without a sentence shows "The
program could not do this. Try again; if it keeps failing, restart the
program."; the details go to the browser console or the program's output.

## Page frame

| Element | Shows / does |
| --- | --- |
| `#screen-nav a[data-screen-link]` | One link per screen, with a short name; a screen opened from another one (`data-parent-screen`) has none. `webui-shell.js` marks the active link with `aria-current="page"`. The last five links are Train (`#classifiers`), Models (`#checkpoints`), Datasets (`#datasets`), Results (`#results`) and System (`#dependencies`). From 992 px they are one row beside the brand and Activity. When not all fit, the row shows the active link, a link with the focus, the links with `data-nav-first` (Home, Chat, Speak, Image, Text, Models, Results), then the others in their order, as many as fit. The rest is hidden (`data-overflow`). While a task runs, the Activity button leaves room for fewer |
| `#screen-nav-left`, `#screen-nav-right` | Below 992 px the bottom bar scrolls sideways by swipe or by one visible group of links per button press. The buttons appear only on overflow, from 576 px. The bar brings the active link into view after navigation or resize. |
| `#screens-open` | Opens `#screens-panel`. "All screens" between the links and Activity; below 992 px "All" (`aria-label` "All screens"), fixed at the right end of the bottom bar |
| `#screens-panel` | "All screens": every screen's icon and `data-screen-title` under the headings "Home and chat", "Texts", "Tables", "Speech and sound", "Pictures and video" and "Training and models". The open screen has `aria-current="page"`. From 992 px it comes from the top edge with three groups side by side, six from 1400 px; below, from the bottom edge with two links side by side. It is as high as its content, at most 85% of the window, and scrolls. Choosing a screen (the open one too), Back or a window that crosses 992 px closes it, and the screen’s `h1` takes focus. Escape, Close and the backdrop return the focus to `#screens-open` |
| `section[data-screen]` | `webui-shell.js` shows the screen named by the hash and writes the part after the first slash to `data-route`. An unknown screen opens Home. When the user changes screens, the new screen’s `h1` takes focus and the page scrolls to the top. |
| `<title>` | The open screen: "Chat · CAI Neural API". While a job runs or waits, its state and its own screen, whichever screen is open: "42% · Image · CAI Neural API", "Working · Chat · …" without a percentage, "Waiting · Image · …" when jobs only wait. With several, the job of `#job-indicator`. When a job ended while the tab was hidden and none is active: "Done · Image · …" or "Failed · Image · …" (a failure wins) until the tab shows. Only ends that count in Activity read Done or Failed; studio renders (`synth_render`) never change the title |
| `#job-indicator` | The "Activity" button. `data-state`: `idle`, `running`. Opens `#jobs-panel` (Bootstrap offcanvas, no code needed). Its `aria-label` always says everything: "Activity: Download MusicGen Small, 42%", "Activity: nothing is running", "Activity: nothing is running; 1 failed, 2 finished since you last looked". `data-unseen`: `none`, `finished`, `failed` (at least one failed) |
| `#job-indicator-idle`, `.job-indicator-dot` | While idle: "Activity", or the ends the user has not seen: "1 finished", "1 failed", "1 failed, 2 finished". Below 576 px a round dot stands in for this text, or a red triangle when at least one failed. Which jobs count: see "Activity panel" |
| `#job-indicator-title`, `#job-indicator-progress` | Title and short progress ("42%", "Step 12 of 28", "96 tokens") of one running job: the generation or load job when there is one, otherwise a download. The progress shows from 576 px width, the title from 1200 px. From 992 px both together have a fixed width, so that the links beside them do not move while a task runs |
| `#job-indicator-bar` | Fraction as `style.width`; class `is-indeterminate` when the job has no fraction |
| `#job-indicator-count` | Number of running plus queued jobs; empty when that number is below 2 |
| `#job-indicator-cancel` | Stops the job shown in the indicator. Visible from 1200 px width; its `aria-label` is "Stop <title>" ("Cancel download <title>" for a download). When the server does not take it, Activity opens, unless a dialog is open, and the reason in the job's row is announced |
| `#job-announcer` | Visually hidden `aria-live` text: write one sentence when a job starts, finishes or fails; what happened while the tab was hidden is told when it shows |
| `#status-loaded-checkpoint` | Name of the checkpoint in memory, or "nothing" |
| `#status-ram` | Memory used by the server process and total memory, "1.4 of 16 GB", after the label "Memory:" |
| `#theme-toggle` | Text button at the right end of the status line: "Light colours" while the page is dark, "Dark colours" while it is light; the label names the action, so it has no `aria-pressed`. See "Colours" |
| `#connection-lost` | Remove `hidden` when a request cannot reach the server (a slow answer alone does not count): "This page lost contact with the program. If the program stopped, start it again. This page reconnects by itself." Only `#connection-lost-text` has `role="alert"`; it is filled once per loss, so it is spoken once. `#connection-retry` ("Try now") asks the server at once: `#connection-retry-status` (`role="status"`) shows "Trying…", then "Still no answer." |
| `#connection-return` | One line once contact is back, or when a restart is noticed: "Contact is back." for 6 s of visible tab time, or "The program was restarted; tasks that were running have ended." with "Reload this page" ("Files you have not sent are lost.") and Close, until closed or contact is lost again. `#job-announcer` speaks it once |
| `#confirm-dialog` | Bootstrap modal shared by every delete: set `#confirm-dialog-title`, `#confirm-dialog-text`, label of `#confirm-dialog-accept`; `#confirm-dialog-cancel` closes it; `#confirm-dialog-other` is a third choice, hidden unless asked for ("Remove but keep the files"). When it closes, the focus goes back to the element that had it, unless the caller moved it |

Icons are decorative: every `svg.icon` has `aria-hidden="true"`; the text or
`aria-label` beside it names the action. Smooth scrolling and the Home tile
transition stop when the system asks for reduced motion.

### Colours

The page uses Bootstrap's dark theme by default (`data-bs-theme="dark"` in
`index.html`, so it is dark even before any script runs); the light theme is
Bootstrap's own. The user switches with `#theme-toggle`; `webui-theme.js`
stores the choice in `localStorage` key `webui.theme` (`dark` or `light`;
anything else means `dark`) and applies it from `<head>`, so a reload paints the
stored theme first. The system's colour setting is not followed.
`<meta name="theme-color">` follows the theme (`#212529`, Bootstrap's dark page
colour, / `#ffffff`).

New styles take colours from the Bootstrap variables, never fixed colours, so
both themes work. A colour for the dark theme alone goes in a
`[data-bs-theme="dark"]` rule; those in `webui.css` lift text that Bootstrap's
dark theme leaves below 4.5:1 contrast: `.btn-outline-secondary` (`#ced4da`
text), `.btn-outline-primary` (`--bs-primary-text-emphasis`, "New chat" on the
grey chat list), `.btn-outline-danger` (`--bs-danger-text-emphasis`, "Reset chat
storage" inside a red alert), the pixel size on the chosen image size button
(not faded), and highlight.js comments (`#9198a1` on the code background).

In a contrast theme of the system (forced colours) the browser replaces these
colours. The `@media (forced-colors: active)` block at the end of `webui.css`
gives sliders and progress bars system colours (`Highlight`, `ButtonText`,
`CanvasText`, `GrayText`), leaves checkboxes and radio buttons to the browser,
makes the line of the compare view white with a black edge, and draws the
keyboard focus as an outline, because the theme removes Bootstrap's shadow.
`tests/contrast-theme.js` checks the pixels.

### Activity panel (`#jobs-panel`)

The panel's heading is "Activity"; the visible text never says "job".

`#jobs-active-list` holds running and queued jobs, `#jobs-recent-list` finished
ones. `#jobs-active-empty` loses `hidden` when the first list is empty.
`#jobs-clear-recent` empties the second list; a reload keeps it empty.

A job that ends `done` or `failed` is unseen until the user opens Activity or
its screen (the one its title links to, or an address below it) while the tab
is visible. A job that ends while its screen shows is seen at once. Home never
counts as a job's screen. Cancelled jobs, Studio renders, and model loads and
“Free memory” that worked are never unseen. In a browser new to this run of the
server, jobs that already finished are seen.

**Notifications.** `#jobs-notify-switch`, "Notify me when a task finishes", is
below the running and waiting tasks and off by default. Its hint reads "Shows a
system notification while this page is hidden. It can come up to a minute late."
Turning it on makes the browser ask for permission; when the user allows it, the
notification "Notifications are on." shows once. While the page is hidden, each
job that becomes unseen shows its title with "Finished." or "Failed. " and the
error. A click shows the page, closes Activity and opens what the job's title in
Activity links to. A job already seen in another tab shows none. A run of
several pictures in Classify shows one, at its end; Stop shows none.
Several images from one press of Generate show one too: "Image · 4 images" with "4 images are ready.", or how
many were made and the first error.
`#jobs-notify-state` says why the switch is off:

| Cause | Switch | Sentence |
| --- | --- | --- |
| The browser blocks the page | disabled | "The browser blocks notifications from this page. Allow them in the browser's site settings, then reload the page." |
| Not HTTPS and not the computer that runs the program | disabled | "Browsers allow notifications only over HTTPS or on the computer that runs the program." |
| The browser has no notifications for a page, or refuses to make one (Android Chrome, after it asked) | disabled | "This browser cannot show notifications from a web page." |
| The user dismissed the browser's question | off | "The browser did not allow notifications. Turn this on to be asked again." |

Job row, `data-state`: `queued` `running` `done` `failed` `cancelled`.
`data-kind`: `download` `load` `generation`.

| Part | Shows / sends |
| --- | --- |
| `data-field="title"` | The title closes Activity and opens the relevant screen. A finished clip, piece of music, sound, image, enlarged or cut-out image or video, colorized or blurred image, image from Find Objects, description, or transcript opens as the result shown there, without playing. Model downloads link to the model’s pane, or to Models until the page knows the model. “Free memory” opens Models. Training runs open their progress or result. Dataset downloads link to Datasets and include the saved row id on success. A classifier check links to its dataset's row and shows “Picture 12 of 340”. |
| `data-field="new-mark"` | "New" on a job the user sees first in this panel; it stays until the panel closes |
| `data-field="progress"` | Progress bar, visible while `running` |
| `data-field="progress-text"` | "42%" or "Step 12 of 28"; for a queued job what it waits for: "Starts after Image · cat (about 40 s left)", "Starts soon" |
| `data-field="elapsed"` | "1:12" while running, "took 0:04" / "after 0:09" when finished |
| `data-field="eta"` | "about 2 min left", empty when unknown |
| `data-field="error"` | Failure sentence, visible while `failed` |
| `data-field="stop-error"` | "The task was not stopped. <reason>" ("The download was not cancelled. <reason>") while `queued` or `running`, after a Stop that the server did not take, wherever it was pressed; announced when pressed here. Until the next Stop, or until the job is stopping or ends |
| `data-field="cancelled-text"` | “Cancelled” for model and dataset downloads, “Replaced by a newer request” for superseded Studio renders, “Stopped” for other tasks |
| `data-action="cancel"` | “Cancel download” for model and dataset downloads, “Stop” for other tasks, while `queued` or `running` |

## Home (`#screen-home`)

`#home-file`, above the tiles, takes one file, or several images, by `#home-file-choose` "Choose a
file", a drop anywhere on Home or a paste. `data-state="chosen"` shows the file
name, the tools that take it and `#home-file-cancel` "Cancel":

| File | Tools |
| --- | --- |
| Image | "Enlarge", "Cut Out", "Colorize", "Blur Background", "Moving 3D Photo", "Find Objects", "Erase", "Describe Pictures" and, while a model on the server edits images, "Edit in Image" |
| Several images | "Animated GIF"; the status line names the screens that take several images |
| MP4, M4V or MOV | "Enlarge video", "Cut Out video", "Hide faces in video", "Transcribe" |
| Sound or WebM | "Transcribe", "Check a Sound", "Cut a Sound", "Reduce Background Noise", "Add Echo or Room Sound" |
| DOCX, DOCM, TXT or MD | "Chat" (a new chat with the text in the message box), "Translate", "Speak" |
| SRT or VTT | "Translate" |
| CSV, TSV, XLSX or XLSM | "Sort Texts", "Label Texts", "Make a Table", "Search by Meaning", "Predict a Column", "Forecast", "Find Duplicates", "Match Tables", "Put Tables Together", "Group Rows", "Find Unusual Rows", "Totals of a Table", "Chart from a Table" |

A tool whose model is missing adds "· Needs a download". The first tool takes
the focus after a choice; "Choose a file" takes it after Cancel. A tool opens its
screen with the file; no job starts. `#home-file-status` (`role="status"`) says
why a file is refused (a DOC, PDF, ODT or RTF file with the sentences of Chat, "Text files"), or why a tool's screen is busy; then Home stays open and
the busy screen keeps its own file. The table goes to the form of its screen, also
while a panel for another file is open there; Match Two Tables puts it in its
empty table, else in the one last used, and Put Tables Together adds it to its files.

Tiles, in this order in the markup (so the keyboard order is the order on screen): `#home-tile-synth-music`,
`#home-tile-synth-sound`, `#home-tile-enlarge`, `#home-tile-chat`, `#home-tile-coder`, `#home-tile-speak`, `#home-tile-transcribe`, `#home-tile-translate`, `#home-tile-sort-texts`, `#home-tile-label-texts`, `#home-tile-text-table`, `#home-tile-search-texts`, `#home-tile-predict-column`, `#home-tile-forecast`, `#home-tile-find-duplicates`, `#home-tile-match-tables`, `#home-tile-stack-tables`, `#home-tile-group-rows`, `#home-tile-unusual-rows`, `#home-tile-table-totals`, `#home-tile-chart-table`,
`#home-tile-music`, `#home-tile-image`, `#home-tile-cutout`, `#home-tile-colorize`, `#home-tile-blur`, `#home-tile-moving-photo`, `#home-tile-detect`, `#home-tile-erase`, `#home-tile-describe`, `#home-tile-find-photos`, `#home-tile-similar-photos`, `#home-tile-animated-gif`, `#home-tile-sound-check`, `#home-tile-sound-cut`, `#home-tile-sound-noise`, `#home-tile-sound-effect`, `#home-tile-sound-mix`, `#home-tile-classifiers`,
`#home-tile-checkpoints`, `#home-tile-datasets` and `#home-tile-dependencies`.
“Train Image Classifiers”, “Models” and “Datasets” open the same screens as
the navigation links Train, Models and Datasets. “System Dependencies” opens `#dependencies`
from Home. Scroll the main area to reach it when the tiles exceed the screen height.
`#home-tile-synth-music` ("Synth Music", "Compose and edit a score played by built-in instruments. No download
needed.") and `#home-tile-synth-sound` ("Synth Sound", "Make a sound effect: pick one, then set its length and
pitch. No download needed.") are the first two tiles; their status line is always "Ready", like Speak's when its model is on disk.

The grid `.home-tiles` has 1 column below 576 px, 2 columns from 576 px
and 4 columns from 1200 px, filled row by row in the order above. From 1200 px the Home container
(`.screen-home .screen-narrow`, Home only) is 76rem wide in place of
52rem, and each tile puts its icon above the text, so the text has the
tile's full width (226 px at 1200 px, the same room as on a 360 px phone)
and the titles line up along a row. `#home-notice` stays above the grid,
centred on it, at every width. `data-state` on each tile:

| State | Tile shows |
| --- | --- |
| `ready` | "Ready": a checkpoint for the task is on disk |
| `missing` | "Needs a download" (no size: it depends on the model the user picks) |
| `downloading` | "Downloading · <percent>": `data-field="percent"` |
| `unusable` | "Model file missing" (Image Enlarge only) |

`#home-tile-enlarge`: title "Enlarge", text "Make an image or a video
twice as wide and twice as tall.". Its model is part of the program (catalogue
`bundled: true`), so it is never `missing` or `downloading`: `ready` while
the model's `disk_state` is `on_disk`, else `unusable` (the program was
installed without the file or the file was changed). On the Image Enlarge
screen `unusable` shows the error alert, titled "Image Enlarge cannot run.",
with the entry's `unusable_message` ("CAI Super Resolution 2× is part of this program,
but its file <path> is missing or damaged. Install the program again to get
the file back."), the image choice stays usable, and Enlarge is disabled with
that sentence as its reason; there is no Download button. In the Models
detail pane such an entry shows "Part of the program" in place of the
download size and no Download or Delete button. The catalogue flag
`bundled` means the file comes with the program. The Models pane also
uses `data-state="bundled"` for trained classifiers and folder imports.

`#home-results` ("Recent results"), below the tiles, lists the 6 newest results
of Speak, Music, Synth Sound, Image, Enlarge, Cut Out (pictures and videos), Colorize,
Blur Background, Moving 3D Photo, Find Objects, Erase, Describe Pictures, Transcribe, Translate, Sort Texts, Make a Table, Make an Animated GIF, Check a Sound, Set the loudness, Cut a Sound, Reduce Background Noise, Add Echo or Room Sound and Put Music behind a Voice, newest first. It is hidden while there are none. Each item is one
link that opens the result on its screen without playing it:

| Part | Shows |
| --- | --- |
| Picture | The image, the original of an enlarged image or the poster of a video; otherwise, or when the picture cannot be read, the tool's icon |
| `data-field="title"` | The name the user gave the result, else its text, description, sound or file name, or "340 texts" for a table, on one line, cut with "…" |
| `data-field="tool"` | "Speak", "Enlarge · Video" |
| `data-field="when"` | "just now", "12 min ago", "3 h ago"; from 24 hours on "yesterday" or the date |

The list has 1 column below 576 px, 2 from 576 px and 3 from 1200 px. The link
"All results" beside the heading opens Results.

## Results (`#screen-results`)

"All results", reached from the navigation link "Results", Home and "All
screens": the results of the tools of `#home-results`, newest first. Each row looks
like one on Home and opens the result on its screen. Keep, Save and Delete work
here on selected results. Synth Music (its Library) and Classify are not listed.

| Part | Shows |
| --- | --- |
| `#results-search` | "Search all results". The list keeps the results that contain every word in their name, text (of a transcript the whole text), description (of Describe Pictures the model's and yours), sound, file name, model or seed. "/" focuses it, Esc empties it |
| `#results-hint` | During a search with "All tools" or Transcribe: "Reading the transcripts…"; "3 transcripts could not be searched completely; only their start was searched." ("1 transcript could … only its start was searched.") for texts too large or not readable; "The transcripts could not be read; only the start of each was searched." when no text is known. After a failed reading the next typed character tries again. Otherwise empty |
| `#results-tool` | "All tools" or one tool, named as in the rows |
| `#results-kept` | "Kept only" (`aria-pressed`) |
| `#results-select` | "Select": Keep, Save and Delete for several results, see below |
| `#results-status` | "438 results", "12 of 438 results" with a filter, or "No matches" |
| `#results-clear` | "Clear filters", while a filter is on; the focus goes to the search |
| `#results-limit` | "Shows the newest 200 results of Image.", for each shown tool of which the server holds more |
| `#results-problem` | "Speak and Cut Out results could not be read." with "Try again"; the rows read earlier stay |
| `#results-days` | One heading per day ("Today", "Yesterday", the date); a row shows its time of day, and the pin of Keep when the result is marked Keep. During a search a transcript found by a word that its row does not show has a line `data-field="excerpt"`: the text around the first match, about 40 characters on either side, cut at spaces, with "…" |
| `#results-more` | "Show more" adds 60 rows and focuses the first of them |
| `#results-reading`, `#results-empty` | "Reading results…" until the first list; "No results yet. What you make with the tools is listed here." |

Back returns to the same filters, rows and scroll position, with the focus on
the row that was opened. The navigation link opens the list without filters.

"Select" works as in [Select several results](#select-several-results), across
the tools, with these differences:

- Save saves the text of a description ("photo.txt"), not its picture.
- The bar also has "Keep" (`data-action="keep-selected"`). It turns Keep on for
  the ticked results that do not have it, and never off; it is disabled when
  there are none. The ticks stay. Announces "3 kept.", with a section of a recording among them
  also "All sections of a recording are kept together."; after a failure the bar
  shows "2 of 3 kept. 1 was not kept:" and the reason.
- "Not shown" also counts the ticked results that "Show more" would add.
- For several results the question is "Delete 3 results?".
- Opening a result or another screen ends the selection. A run that goes on
  then still ends, and a failure is announced and stays in the bar.

## Search in the recent lists

Every screen with a recent list (Speak, Music, Synth Sound, Image, Image
Enlarge, Cut Out and Find Objects with their Video modes, Colorize, Blur Background, Moving 3D Photo, Erase, Describe Pictures, Transcribe, Translate, Check a Sound, Set the loudness, Cut a Sound, Reduce Background Noise, Add Echo or Room Sound, Put Music behind a Voice, Classify) has a search
box beside the list's heading (below it on a phone), a clone of
`tpl-recent-search`. The box shows when the server keeps more than 8 results, or
while it holds text or the focus; "Kept only" does not depend on that number.

| Part | Shows |
| --- | --- |
| `#<screen>-recent-search` | Label and placeholder from the heading: "Search recent clips". The list keeps the rows that contain every word in their visible text, the name, the full text or description, the file name, the model or the seed ("Seed 123456"). Esc empties the box |
| `data-field="status"` | "Reading all results…", "4 of 137", "No matches", or "Only the newest 20 results were searched." when the other results could not be read; empty while nothing hides rows |
| `data-action="clear-search"` | "Clear search", while the box holds text; the focus goes to the box |
| `data-action="kept-only"` | "Kept only" (`aria-pressed`): the list keeps only the results marked Keep, together with the words of the box. Shows while a result is marked Keep or the button is on |
| `data-field="hint"` | Transcribe only, during a search: the sentences of `#results-hint` ([Results](#results-screen-results)) |

"Show more" is hidden during a search and while "Kept only" is on. The result area does not change: a
result that does not match still appears there.

## Keep

Every result panel and recent row of those screens has Keep before Delete: the
server never deletes a result marked Keep automatically. Fixed label "Keep",
`aria-pressed`, a pin icon that is filled while on, tooltip "Never delete this
automatically".

| Part | Shows |
| --- | --- |
| `#<screen>-keep` | Text button "Keep" of the result shown |
| `data-action="keep"` | Icon button "Keep" of a row |
| `#<screen>-keep-error`, `#<screen>-recent-keep-error` | `role="alert"`, under the result buttons and above the list: "Keep was not changed." and the server's sentence, or "This result is no longer on the server." after a delete elsewhere; after a failed Delete "The image was not deleted." (the screen's own words) and the server's sentence. The screen state does not change; a failure from a row scrolls the head of the list into view. Until Keep is pressed: "The name was saved, but this result is not protected: too few of the 100 places for kept results are free. Turn off Keep on others, then press Keep here." (Describe: "The description was saved, …") |

A name or a changed description also turns Keep on, unless the user turned it off for that result. Announced after
the sentence about the change: "It is now marked Keep, so it is not deleted automatically." or "All sections of this
recording are now marked Keep."

Announced: "Kept.", "No longer kept."; for a section of a recording, whose sections are kept together,
"Kept, with all sections of this recording.", "All sections of this recording are no longer kept." When "Kept only" hides the row just
turned off, the focus goes to Keep of the next row, else of the previous one,
else to "Kept only".

The delete question has the buttons "Delete" and "Cancel"; for a result marked
Keep it adds "It is marked Keep; deleting removes it anyway."; for a named one
it starts with 'You named it "Interview Ana".'

## Rename

Every result panel of those screens has "Rename" before Keep. It opens a form under
the buttons; rows have no Rename.

| Part | Shows |
| --- | --- |
| `#<screen>-rename` | Text button "Rename" |
| `#<screen>-rename-input` | "Name of this result", focused, with the user's name selected; without one it is empty and the automatic name is the placeholder |
| `#<screen>-rename-hint` | "Empty restores the automatic name."; for a section of a recording first "Names all sections of this recording." |
| `#<screen>-rename-save`, `-cancel` | "Save" (also Enter) and "Cancel" (also Esc); the focus returns to Rename |
| `#<screen>-rename-error` | `role="alert"`: the server's sentence, for a name above 80 characters for example; the form stays open. When the form is gone, `#<screen>-keep-error` or `#<screen>-recent-keep-error` shows "The name was not saved." and the reason |

Announced: "Renamed to Interview Ana." or "The automatic name is back.", with "This
applies to all sections of this recording." The form closes when another result is
shown.

The name replaces the title in the result panel, the rows, Home and Results, and the
whole file name: "Interview Ana.png", also for JPEG, MP3, subtitles and WebM; a
background chosen in Cut Out still follows ("Interview Ana-white.png"). A section
is "Interview Ana, section 2 of 3", the whole recording "Interview Ana (whole).txt".
Characters that file names cannot have become "-". The replaced text, description or
file name moves to the details; Speak, Music and Image keep it whole under
`#<screen>-result-name`. File names given elsewhere in this document are those of
results without a name.

## Select several results

"Select" (`data-action="start-selection"`), beside the search box of those
screens (on [Results](#results-screen-results) beside "Kept only"), shows while the list has 2 or more results. It gives every row a
checkbox ("Select <name>"; on a card over the corner of the picture) and shows
the bar `tpl-recent-selection` above the list, which stays in view while the
list scrolls.

| Part | Shows |
| --- | --- |
| `data-field="status"` | "Nothing selected", "3 selected", "3 selected, 1 not shown" (a search or "Kept only" hides a ticked row, which stays ticked), "Saving 2 of 3…", "Deleting 2 of 3…" |
| `data-action="select-all"` | "Select all shown" |
| `data-action="save-selected"` | "Save": the file of each ticked row's own Save link, in list order, also of rows not shown; the ticks stay. Announces "Saving 3 files. The browser may ask to allow several downloads." Disabled without a tick; hidden when the rows have no Save link (Classify pictures) |
| `data-action="delete-selected"` | "Delete", disabled without a tick |
| `data-action="end-selection"` | "Done": the checkboxes and ticks go |
| `data-field="error"` | `role="alert"`: "2 of 3 deleted. 1 was not deleted:" and the server's sentence, until the ticks change |

For one ticked result the question is that of its own Delete. For several:
"Delete 3 images?", "The files are deleted from the server.", then where they
apply "1 is not shown now." and "1 is marked Keep; deleting removes it
anyway." During the saving or the deletion the bar and the checkboxes are
disabled. Deleted rows go together at the end. Success announces "3 deleted."
and ends the selection; after a failure the results that were not deleted stay
ticked.

Focus: Select → "Select all shown"; Done and success → "Select", or the
nearest row when it is hidden; Cancel and a failure → "Delete"; the end of
Save → "Save". After a saving or a deletion the focus moves only when the user
has not gone on to something else.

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
checkpoint of the task; when that one needs more memory than the server has
(its known need at the precision in use above `total_ram_bytes`, rounded as the
memory warning rounds) and its group has a size known to fit, for the largest such size
instead:

| Part | Shows / sends |
| --- | --- |
| `data-field="missing-title"` | "Chat needs a model" |
| `data-field="description"` | One or two sentences from the catalogue |
| `data-field="download-label"`, `data-field="name"` | Button label "Download <name> (<size>)", or "Continue download (1.2 of 4.3 GB already here)" when some files are on disk ("Continue download (4.3 GB)" below half a megabyte, which would read "0 MB"); the downloading title |
| `data-field="licence"` | The catalogue's licence sentence ("Licence: non-commercial use only (CC BY-NC 4.0)."), before the Download button; `hidden` when the entry has none |
| `data-field="error"` | Sentence shown after a failed download; the screen state goes back to `missing` |
| `data-field="other-checkpoints"` | "Choose another chat model" ("voice", "music", "image"): link to the Models screen with the task chosen (`#checkpoints/<task>`); remove `hidden` when the catalogue has more than one checkpoint for the task (in a Video mode: more than one that takes videos) |
| `data-field="progress"`, `percent`, `bytes`, `eta`, `file` | Download progress: bar, "42%", "1.0 GB of 2.4 GB", "about 2 min left", "Part 3 of 7" (the file name as its `title`) |
| `.download-note` | Under the progress: "You can leave this page; the download goes on while the program runs. If the program stops, press Continue download; the file in progress goes on from where it stopped when the server allows it." |
| `data-action="download"`, `data-action="cancel-download"` | Start / cancel the download job |

Phase log (`#chat-phase-log`, `#speak-phase-log`, `#music-phase-log`,
`#image-phase-log`): append one `<li data-state="running">` per phase and set
the previous one to `done` (`failed` on error). The first line names the
checkpoint that the server unloaded, when there was one, and stays first. At
most 4 lines show (that line and the last 3, else the last 4), in plain words; under each log a closed `<details
class="phase-details">` ("Details", `#chat-phase-details`,
`#speak-phase-details`, `#music-phase-details`, `#image-phase-details`) holds
the server's own phase lines in a `<pre>`.
`#chat-loading-name` and the three `#<screen>-loading-name` show the checkpoint name;
`#chat-loading-elapsed` and `#<screen>-loading-elapsed` the time so far ("0:12",
not a live region). The parts of a model show as "Reading the model (part 1 of
3)"; a Stable Diffusion rebuild as "Preparing for the new size 768 × 512".

**Model choice.** Chat, Speak, Music, Image, Transcribe, Translate, Cut Out, Find Objects and Classify use
`#<screen>-checkpoint-choice` to list the task’s models on disk. The page
hides the choice when no model is on disk. Image Enlarge, Colorize, Blur Background, Moving 3D Photo, Erase, Describe Pictures, Search by Meaning and Find Photos by Words have no
choice or swap note. With `data-state="one"`, a single model
shows as plain text, "Model: <name>" (Speak: "Voice model: <name>", Translate: "Languages: English to German",
`data-field="name"`); `data-state="many"`: the native select
`#<screen>-checkpoint-select`. The order: the model in memory first, its
label ending " (in memory)"; then the last five used (newest first); then the
other models on disk by name. With more than eight options they sit in two
`<optgroup>`s, "Recently used" (the one in memory too) and "Downloaded". A
link "More models" (`.checkpoint-choice-more`, `#checkpoints/<task>`) stands
beside it. Classify uses "All trained models" (`#classifiers`) for this link.
Chat keeps the choice in its header. Speak, Music and Image show it above
Advanced. Speak labels it "Voice model" below Speed. Transcribe shows it
below Language, Translate above the text as "Languages" with "English to German" as the label of a model and the link "More languages", Cut Out's Picture mode above the submit button, Find Objects under the drop area. Below 576 px the Chat settings panel also shows
`#chat-settings-checkpoint-choice` with the same options and the
"More models" link. The link closes the panel.

Model in memory: `#<screen>-swap-note`, a muted line above the submit button,
while another model is in memory and the screen is `ready`: "Tiny Chat is in
memory now. Generate first replaces it with Pico SD, so the first result
takes longer." (the label of the screen's submit button).

On a phone the result area is below the form: after the user submits, scroll
`#<screen>-progress` into view.

Result opened from Activity: also without a model on disk, since the results
and the recent list show then too. A phone scrolls `#<screen>-result` to the
top. `#<screen>-link-notice` (`role="alert"`, above the result) reads "This
result is no longer on the server." over the newest result, or "Wait until the
running task ends, then open this result again." while a task runs on that
screen; the latter goes when the task ends.

## Chat (`#screen-chat`)

| Element | Shows / sends |
| --- | --- |
| `#chat-new-conversation` | Starts an empty conversation, or stays in the open one when that is empty. It starts with the default instructions ("Use for new chats"), which do not count as content; instructions the user typed or put in the box do. Unsent text counts as content: that conversation stays in the list with its text. Clears the search |
| `#chat-search-group`, `#chat-search`, `#chat-search-status` | "Search conversations" above the list, `hidden` while there are no conversations. The list keeps the conversations whose title and message texts (without reasoning) together contain every word; the open conversation stays open when it is left out. The status line reads "3 of 12 conversations" or "No conversation contains all these words.", and is empty without a search. **/** focuses the box, Esc empties it |
| `#chat-conversation-list` | Conversation rows that match the search, under the headings "Pinned", "Today", "Yesterday", "Previous 7 days" and "Older", newest first in each; a heading without rows is left out. The day is that of the last use on the user's clock; a future time counts as today. The open one has `aria-current="true"`. During a search a row whose messages contain a word has a second line (`data-field="excerpt"`): the text around the first match in the first message with the most of the words, each match in a `<mark>`; it has the row's whole width, with Pin, Rename and Delete on the title's line. Pressing the row opens the chat with the top of that message at the top of the view, outlined for 2 seconds and focused; the search stays. A row matched only by its title has no second line and opens at the end |
| `#chat-backup-save` | "Save all chats", below the list: saves every chat and its unsent text in one file `chats-2026-12-23.json`. `#chat-backup-status` reads "12 chats saved to a file." Disabled while there are no conversations |
| `#chat-backup-restore`, `#chat-backup-file` | "Restore chats…" opens the hidden file input. A dialog "Restore 12 chats?" says "10 are new. 2 differ from chats kept here and are added as copies. 5 are already here and are skipped. 1 could not be read. Nothing kept here is changed." without the parts that count nothing; Restore / Cancel. Then the status reads "12 chats restored."; the search is cleared, the open conversation and the message box stay. No dialog when there is nothing to add: "All 17 chats in this file are already here." |
| `#chat-backup-reason`, `#chat-backup-status`, `#chat-backup-error` | Why both buttons wait ("Wait until the answer is finished, or press Stop." or "Reset chat storage first."); below the hint "Pictures and sounds are not included." the `role="status"` line, then the `role="alert"` line: "This file is not a chat backup.", "This backup was made by another version of this page and cannot be read here.", "This file is too large to be a chat backup." (over 50 MB), "The browser has no room left: 4 of 12 chats were restored. Delete old conversations, then restore the file again." These errors leave the screen state as it is |
| `#chat-sidebar`, `#chat-sidebar-open` | The list is a column from 768 px; below that Bootstrap shows it as an offcanvas. Close it after the user opens a conversation |
| `#chat-conversation-title` | Title of the open conversation (hidden below 768 px) |
| `#chat-checkpoint-choice`, `#chat-checkpoint-select` | Chat checkpoints on disk, as "Model choice" above says; `#chat-settings-checkpoint-choice` is its copy in the settings panel below 576 px |
| `#chat-save` | "Save" (accessible name and title "Save conversation"; below 576 px and from 768 to 991 px only the icon): saves the open conversation as a Markdown file named after its title and announces "Conversation saved." The file has the title, "Saved on 2026-12-23 at 14:05", the instructions when set, and every question and answer without reasoning, a JSON answer in a code block; pictures and sounds appear by name ("Picture: photo.jpg"), and "This answer was stopped." or "This answer failed: ..." follows such an answer, as does the notice of a cut-off answer. `hidden` while the conversation has no messages, disabled while a reply runs |
| `#chat-settings-open`, `#chat-settings` | Settings offcanvas; the button shows only its icon at the widths where Save does |
| `#chat-scroll` | The scrolling element; keep it scrolled to the end while text streams unless the user scrolled up. At the end it stays there when its size changes or the loading panel grows |
| `#chat-jump`, `#chat-jump-button`, `#chat-jump-label` | "Jump to latest", or "Follow the answer" while the open conversation's reply streams: a row between the messages and the message box, `hidden` at the end. It goes to the end at once and follows the reply again; then the message box has the focus, on a touch screen `#chat-scroll` (no keyboard opens) |
| `#chat-checkpoint-panel` | Slot for the checkpoint panel |
| `#chat-empty` | Remove `hidden` when the conversation has no message |
| `#chat-messages` | `role="log"`; set `aria-busy="true"` while a reply streams |
| `[data-field="cut-off"]` | The notice above the statistics of an answer that a length limit ended: "Cut off at the longest answer (512 tokens).", "Cut off: the conversation is as long as this model can read. Press "Go on without the oldest messages", or start a new chat." (without that button "Start a new chat, or edit an earlier message: the messages after it are removed.") or, when the limit is not known, "Cut off at a length limit." |
| "Speak" (`data-action="speak"`) | After Copy on a done or stopped answer that has text besides reasoning, also while another reply runs. Puts the answer in Speak ([Speak](#speak-screen-speak)) without its reasoning and Markdown marks |
| "Continue the answer" (`data-action="continue"`) | Between Speak and "Continue in a new chat" on the last answer when it was stopped or cut off, except when the answer or the conversation has an answer format, the conversation is as long as the model can read, the answer has no text besides reasoning, or its reasoning may not have ended. Disabled while a reply runs. Sends the visible message "Continue your answer from where it stopped. Do not repeat what you already wrote."; the unsent text and the cards stay, and the message box gets the focus |
| "Go on without the oldest messages" (`data-action="without-oldest"`) | Before Regenerate on the last answer when it was refused because the conversation is longer than the model can read, or was cut off for that reason, while an earlier answered question is still sent. Answers the question again without the oldest messages; `#chat-undo` brings the earlier answer back. When the question does not fit even alone, the error reads "Your question is longer than the model can read, even without the earlier messages. Shorten it." (with instructions "Your question together with the instructions ... Shorten it, or shorten the instructions."; with files also "remove a picture or sound"), without the button, and the model reads from where it did before. Disabled while a reply runs |
| `tpl-chat-read-line` | A dashed line before the first message the model still reads: "The model no longer reads the messages above this line" and "Read them again" (`data-action="read-all"`), which removes the line. No message is deleted. The line stays after a reload and in copies and backups. Disabled while a reply runs |
| "Continue in a new chat" (`data-action="branch"`) | On a question after Edit, on a done or stopped answer after Speak; disabled while a reply runs. Opens a copy named "<title> (copy)" with the same instructions and answer format and sends nothing. From an answer: the messages up to and including it, and an empty message box. From a question: the messages before it, its text as the unsent text and its pictures and sounds as cards. The box has the focus, the search is cleared, "Copied to a new chat." is announced. When the browser has no room for the copy, the open conversation stays and `#chat-error` says so |
| `#chat-undo`, `#chat-undo-text`, `#chat-undo-button` | One line below the messages after Regenerate or Send again: "The earlier answer was replaced. **Bring it back**"; for Send again "The earlier question was replaced. **Bring it back**", "The earlier question and answer were replaced. **Bring them back**" or, with more after the question, "5 messages were removed. **Bring them back**". The button puts back the old question and everything after it, then the line reads "The earlier version is back. **Show the newer one**" and the button exchanges the two again; each exchange is announced and the button keeps the focus. The messages are replaced only when the model has loaded: until then, and when the load fails or is stopped or no model is chosen, they stay, as does an earlier line. Disabled while any reply runs or "Add it again" sends a file. One step per conversation: the next Send or "Continue the answer", a new Regenerate or Send again, a change in another tab, deleting the conversation and leaving the page end it. A copy starts without the line |
| `#chat-loading`, `#chat-loading-name`, `#chat-phase-log`, `#chat-phase-details` | Loading panel in the message column: "Asking the server to load the model" when the server takes over 300 ms to answer; while the load waits behind another task, one line `#chat-loading-wait` ("Starts after Image · cat (about 40 s left)"); at most the last 4 phases in plain words ("Reading the model files", "Preparing memory"); the time so far; the engine's own lines in a closed "Details" element. It shows too when a reply has to load the model again because another task took it out of memory |
| `#chat-error`, `#chat-error-title`, `#chat-error-text` | Failure with no reply to attach it to (the load failed, or the conversation or the chat settings were not saved; after a failed load and a failed save, both sentences). A load that was stopped elsewhere says where to try again: "Press Send again under your question.", "Press Regenerate." or "Press Send again in the message you edited." A failure during a reply goes in that message instead |
| `#chat-storage-reset`, `#chat-storage-reset-button` | Shown with `#chat-error` only when the saved chats could not be read: "Reset chat storage" asks, deletes them and reloads |
| `#chat-form`, `#chat-input` | Message box; Enter sends, Shift+Enter adds a line (the placeholder says so; below 576 px it is only "Type a message", which fits the box); grow the box up to its CSS `max-height`. Each conversation keeps its own unsent text, also after a reload; Send removes it, a refused memory question does not |
| `#chat-send`, `#chat-stop` | Send is disabled while the box is empty or the state is `missing` / `downloading`. Stop cancels the reply's job on the server, queued, loading, reading or streaming. Pressed before the server has answered the load request, it ends the reply at once. Focus returns to `#chat-input` after Send, Stop and the end of a reply; `save-edit` says when the edit box gets it instead |
| `#chat-send-reason` | Reason while Send is disabled for a cause other than an empty box: "Wait until the list of models has been read." until the page has that list (also with an empty box), also a settings box that holds text that is not a number in range ("Top-p in Chat settings must be a number from 0 to 1, or empty for the model's default."; the box keeps a red border and its text until fixed or emptied; the same sentence shows in `#chat-settings-invalid` under the Advanced boxes, since the panel covers the composer), and choices or fields of the answer format that cannot be sent |
| `#chat-answer-format-note` | Under the message box while the conversation has an answer format: "Answer format: JSON. Change it in Settings." `hidden` for free text |
| `#chat-context-use`, `#chat-context-use-text`, `#chat-without-oldest` | Under the message box: "About 6,200 of 8,192 tokens used", rounded to two digits (only a full context shows the limit itself), after the last answer. From 80% in the warning colour with ". The next answer may be cut off. Press "Go on without the oldest messages", or start a new chat." and that button, which only moves the line of `tpl-chat-read-line`, sends nothing and announces "The model no longer reads the oldest messages."; without an earlier answered question "Start a new chat, or edit an earlier message: the messages after it are removed." and no button. The button is hidden while the last answer has its own. The warning is announced when an answer crosses 80%. During a reply the line keeps its text. `hidden` when the last answer has no count (stopped or failed), another model gave it, or the first message the model reads has changed since |

Settings, all inside `#chat-settings-form`: `#chat-system-prompt`,
`#chat-answer-format` (below),
`#chat-creativity` (range 0 to 1.5, sent as temperature; mirror the value in
`#chat-creativity-value`), and under `#chat-advanced`: `#chat-max-tokens`
(label "Longest answer (tokens)"),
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
line. Each Advanced box has one short hint (`form-text`, tied by
`aria-describedby`): top-p, top-k, min-p "Limits choices to the likeliest ones;
lower is more predictable."; the penalties "Discourage repeated words.".
The instructions and the answer format belong to the open conversation; the other settings
apply to every conversation (`localStorage` keys
`webui.chat.conversation.v1.<id>` and `webui.chat.draft.v1.<id>` (its unsent
text), one each per conversation, and `webui.chat.settings.v1`).

One browser tab at a time changes a chat's messages. While another tab answers
the chat, Send, Regenerate, "Send again", "Continue the answer", "Bring it
back", Delete, "Add it again" and "Remove it from the message" change nothing;
the message box, its cards and an open edit box stay, and `#chat-error` says
"This chat is being answered in another tab. Wait until the answer is
finished, or press Stop in that tab." Deleting several chats skips such a chat:
"1 chat was not deleted. It is being answered in another tab. …" Deleting a
chat that is not open, or during an answer here, is refused in the same way,
and so is "Add it again" ("The picture was not added to the message again.");
during an answer here the error shows when that answer ends. Rename, Pin,
the instructions, the answer format, "Continue in a new chat" and other chats work
meanwhile.
When the other tab removed the message or added messages this tab did not show
yet, the error is "This chat was changed in another tab. Nothing was sent or
changed here. Look at the chat, then try again."

Answer format, under the instructions:

- `#chat-answer-format`: "Free text" (every new chat), "Yes or No", "One of my
  choices", "List", "JSON" or "Fields", for every new answer of the conversation.
- `#chat-answer-choices-row` shows with "One of my choices" only:
  `#chat-answer-choices`, one choice per line. Empty lines and repeats do not
  count. The text stays when the user picks another format.
- Choices that cannot be sent give the box a red border and Send a reason, also
  in `#chat-answer-format-invalid`: "The choices in Chat settings must be 2 to
  20 different texts, one per line.", "Line 3 of the choices in Chat settings is
  too long. …" or "Line 3 of the choices in Chat settings has a tab or an
  invisible character. …". Regenerate and "Send again" show the same reason in
  `#chat-attach-error` until the choices change.
- `#chat-answer-fields-row` shows with "Fields" only: a box per field
  (`tpl-chat-answer-field`, "Field 1") with "Name", "Type" ("Text", "Number",
  "Yes or No", "List of texts"), "Required" (ticked at first) and "Remove". Then
  "Add field", disabled at 20 fields with "An answer has at most 20 fields." A
  new field gets the focus in "Name"; after Remove the focus goes to "Remove" of
  the next field, else to "Add field". The fields stay when the user picks
  another format.
- Fields that cannot be sent work like the choices; the name at fault has the red
  border: "Add at least one field in Chat settings.", "Field 2 in Chat settings
  has no name.", "Field 3 in Chat settings repeats an earlier name.", "The name
  of field 2 in Chat settings is too long. …" or "… has a tab or an invisible
  character. …".
- An answer with a format has no reasoning block. JSON and Fields show in a code
  block; a choice shows exactly as typed, not as Markdown.

Saved instructions, under `#chat-system-prompt`:

| Element | Behaviour |
| --- | --- |
| `#chat-instructions-save` | "Save these…", disabled while the box is empty. Opens `#chat-instructions-name-row` in its place: `#chat-instructions-name` (at most 60 characters; filled with the name of the saved instructions last put in this box, else the start of the text), "Save", "Cancel". Enter saves; Escape closes the row and not the panel; closing the panel closes the row. A name that is taken (ignoring case) asks 'Replace "Short answers"?': this is how saved instructions are edited |
| `#chat-instructions-saved` | Shown only when something is saved: `#chat-instructions-select` "Saved instructions" in alphabetical order, "Use" and "Delete". The menu selects the instructions the box holds. Use asks first only when the box holds text that is not saved. Delete asks; chats that use the instructions keep them; for the default it adds "New chats then start without instructions." |
| `#chat-instructions-default`, `#chat-instructions-default-text` | "Use for new chats", ticked when the selected instructions are the default. Ticking replaces an earlier default; unticking means none. Below: 'New chats start with "Short answers".', nothing without a default; the change is announced. An empty open chat, and the box while no chat is open, follow the default at once; a chat with a message, unsent text or its own instructions stays as it is. When the browser refuses, `#chat-instructions-error` says "The choice was not saved. …" and the checkbox goes back |
| `#chat-instructions-error` | "Type a name.", and why the browser did not store something, since the panel covers `#chat-error` |

### Files in a message

| Element | Shows / sends |
| --- | --- |
| `#chat-attach` | Icon button (paper clip) left of the message box, always shown and never disabled. Its label (`#chat-attach-label`, also its `title`) names what the chosen model reads: "Add a text or Word file", "Add a picture, text or Word file", "Add a sound, text or Word file" or "Add a picture, sound, text or Word file". Opens the hidden `#chat-attach-file` (`multiple`, any file; for "Add it again" one file, `accept` `image/*` or `audio/*,video/*`) |
| Drop, paste | A file dropped anywhere on the conversation or the message box is added (`#chat-scroll` gets `data-drop-over="true"`, a dashed primary outline, while a file is dragged over it; dragged text still goes into the box). A file pasted into `#chat-input` is added; a paste whose clipboard also holds text stays a text paste |
| `#chat-attach-error` | `role="alert"` under the cards: a file the page refused, "<name>: " and the sentence; emptied when other files are chosen, dropped or pasted and by Send |

**Text files.** Every chat model takes them. The text goes into the message box
at the cursor (after selected text, on a new line), as "notes.txt:" ("Text file:"
for a name the page cannot show) and a code block. The fence is three backticks,
or one more than the longest run in the text. The text is then part of the
message: the user can edit it, and it stays with the unsent text. The box gets
the focus; "notes.txt was added to the message." is announced. Several files are
added in their order. Send waits meanwhile: "Wait until the file has been read."
("the files have"). The content decides, not the type, so an SVG picture is
text for a model that does not read pictures. Word files (.docx, .docm) are told by
their name and go in the same way, as plain text. Refusals:

- "This file is empty."
- "This file is not plain text in UTF-8. Choose a text or Word file, or save this one as
  UTF-8 text." (a picture or sound gets the sentences of the next section)
- "This file is larger than 100 KB, the most Chat adds to a message. Copy the
  part you need into the message instead."
- For a Word file, whose text counts, not its size: "The text of this file is larger than
  100 KB, the most Chat adds to a message. …", "This Word file could not be read. It may
  be damaged. …", "This Word file is protected with a password. …", "This Word file has no text."
- For a .pdf, .doc, .odt or .rtf file: "PDF files cannot be read here. Copy the text from the
  PDF and paste it, or save it as a Word (.docx) or text file.", "This is an old Word
  file (.doc). …", "This kind of document cannot be read here. …"
- "This browser could not read this file." (also a dropped folder)
- "This file was not added because another conversation was opened."

### Pictures and sounds in a message

The server part is [`docs/API.md`](docs/API.md#pictures-and-sounds-in-a-chat-message);
the page part is in `chat.js`. A model reads the kinds in `attachments` of
`GET /api/chat/defaults/<id>`.

| Element | Shows / sends |
| --- | --- |
| `#chat-attachments` | `ul` "Pictures and sounds to send" above the box: one card (`tpl-chat-attachment`) per added file, `hidden` while empty. The cards belong to the open conversation: opening another one, "New chat" or deleting it removes them and deletes their uploads ("The pictures and sounds that were not sent were removed." is announced); leaving the page deletes the uploads of cards never sent (best effort). A card: the thumbnail (a picture) or a note icon (a sound), the file name, the line "Reading…" / "Sending…" while the page reads and uploads it, "Sound · 0:08" for a sound once sent; and Remove (×, `aria-label` "Remove <name>"). `data-attachment-state` `sending` / `ready` / `gone` |

- **Adding.** Each file is read in the page, checked and uploaded once, when it
  is added (one upload at a time), checked against `attachment_limits` of
  the defaults reply (while that reply is on its way a file gets "Wait until
  the model's details have been read, then add the file again."): a picture by
  the picture choice's shared functions (`POST /api/uploads`, PNG and JPEG as
  they are, other formats as PNG; the upload limits: "This image is 4100 × 8 pixels; a side may be at most
  4,096 pixels. …", "… more than the 4,194,304 pixels (2048 × 2048) this
  program takes. …", "This file is larger than 32 MB; this program takes files
  up to that size. …"), a sound by Transcribe's (decoded, 16 kHz mono 16-bit
  WAV to `POST /api/uploads/audio`). A sound longer than `sound_seconds_max` (30) is refused
  before any upload, because the model hears only 30 seconds: "This sound is
  0:31 long; Gemma 4 E2B reads at most 30 seconds. Choose a shorter sound." A
  kind the model does not read: "Gemma 4 E2B cannot read sounds. Choose a
  picture file instead."; any file while it reads neither: "Qwen2.5 0.5B
  cannot read pictures or sounds. Choose Gemma 4 E2B in the model list to ask
  about a picture." ("… a sound." for a sound; "Download Gemma 4 E2B on the
  Models screen …" when no such model is on the server); a model that
  lacks a file it needs for them: the offer below. Announced: "Sending <name>…",
  "<name> was added.", "<name> was removed."; a refusal through the alert.
- **Shared files.** "Continue in a new chat" keeps the same upload ids in the
  copy; the question's files that are still on the server become cards. An
  upload is deleted only when no conversation, no card and no version that
  `#chat-undo` can bring back names it in this tab any more; this holds for
  every deletion named in this section.
- **A model that lacks a file.** The paper clip shows as usual. A picture that
  is chosen, dropped or pasted opens `#chat-missing` above the message box:
  "Qwen3.5 4B needs one more file to read pictures (390 bytes)." with "Get it
  and add the picture" and Close. While the file comes: "Getting what Qwen3.5
  4B needs to read pictures…" and Send waits; Close cancels the download. Then
  the kept picture becomes a card, and the box goes, or says "Qwen3.5 4B can
  read pictures now. It is loaded again with your next message, so that reply
  starts later." when the model is in memory. A failure shows the server's
  sentence with "Try again". A conversation that already has pictures opens the
  same box with "Get it". Send stays off while the box holds a picture: "The
  picture is not added. Close the box above to send without it." When no file is
  known to be missing: "Qwen3.5 4B cannot read pictures with its files on the
  server. Hugging Face may have a file now that it did not have before." with
  "Check again and add the picture". When that finds nothing the button goes:
  "Qwen3.5 4B cannot read pictures with its files on the server, and Hugging
  Face has no other file for it now. If a file is damaged, delete the model on
  the Models screen and download it again."
- **Remove** on a card deletes its upload (`DELETE /api/uploads/<id>`; one still
  on its way is deleted when it arrives); the focus goes to the next card's
  Remove, else the message box.
- **Send** waits, with `#chat-send-reason`, in this order: "Wait until the
  picture has been sent." ("the sound has", "the pictures and sounds have")
  while a card or an "Add it again" is read or sent; "A picture of this
  conversation is no longer on the server. Add it again, or remove it from
  its message."; "This conversation holds 10 pictures and sounds, the most a
  model reads at once. Start a new conversation to add more." when the
  conversation and the cards together would carry more than `attachments_max`
  (also the refusal of one more picture or sound); "<Model> cannot read
  pictures. Choose a model that can read them, or start a new chat." when the
  conversation or a card holds a kind the chosen model does not read. The
  message still needs text: with cards and an empty box the reason is "Type a
  question about the picture." ("the sound", "the pictures and sounds").
  Regenerate, "Send again" (also of an edited message) and "Continue the answer" obey
  the same reasons (without the cards'), shown in `#chat-attach-error`.
- **The message.** Send puts one `image_upload` / `audio_upload` part per card,
  in card order, before the text part. The conversation keeps per attachment
  only `{kind, upload, name}` plus a thumbnail (a JPEG `data:` URL, at most 96
  px on the long side, a few KB) for a picture or `seconds` for a sound, never
  the file. The sent message shows its cards above its text (`data-field=
  "attachments"`, no Remove). Every later turn sends the same ids again in the
  history; nothing is uploaded again.
- **Storage full.** When `localStorage` refuses a conversation (or saved
  instructions), the page drops the thumbnails of that conversation, then of the others, and saves again; a
  card without a thumbnail shows the picture icon. The ids are never dropped;
  only when that is not enough does "This conversation was not saved." show.
  During a reply it waits for the end, and goes when a later save succeeds.
- **Lost files.** The server holds a file until no conversation uses it, a
  restart, or the held cap (40 files or 512 MB in all chats, least recently
  used first). On 404 `upload_unknown` the reply fails with the server's
  sentence, and exactly the attachments its `uploads` names show the
  sentence of their kind on their card ("This picture is no longer on the
  server. Add it again, or remove it from the message.",
  `data-attachment-state="gone"`, a red border; stored as `isGone`) with two
  buttons: "Add it again" (`aria-label` "Add <name> again"; the file choice
  takes one file of the same kind, another kind is refused with "This message held a
  picture. Choose a picture file."; the chosen file is checked and uploaded
  like a new card; its id, name and thumbnail replace the old ones in that
  message, "Sending…" meanwhile; the focus then goes to the message box) and
  "Remove it from the message" (`aria-label` "Remove <name> from the
  message"). The history changes only by the user's choice, and the message
  says so when an answer follows it: "red-circle.png was added again; the
  answer below was written before." / "A picture was removed; the answer
  below was written with it." (`data-field="attachments-note"`, kept with the
  message). Regenerate then sends again. Both wait while a reply runs; when
  the message has gone meanwhile (Edit, another tab) the new upload is
  deleted and nothing changes.
- **Deleting** a conversation sends `DELETE /api/uploads/<id>` for each of its
  attachments (no message on failure). Edit keeps the edited message's
  pictures and sounds (only its text changes); the uploads of the messages it
  cuts after it are deleted when `#chat-undo` can no longer bring them back.
  Regenerate keeps the question's. "Reset chat storage" cannot read the
  conversations, so it deletes no uploads (a restart of the program does).
- **Usage line.** After a reply, the page reads the reply's job (`GET
  /api/jobs`, by `request_id`) and adds "1 picture read in 10.8 s" ("2
  sounds", "3 pictures and sounds") when `attachments_encoded` is above 0;
  nothing when it is 0 (pictures read for an earlier turn).
- Stop cannot act while the model's picture and sound reader loads the first
  time, nor while one picture or sound is being read: the reply stops right
  after it.
- No size, token or format words outside Advanced and the stats line; the
  server's sentences are shown as they come.

### Speed and memory (`#engine-settings`)

The settings panel `#chat-settings` sits at page level. Chat's button opens
all of it, titled "Chat settings", with this section last, under its own
heading. The link "Speed and memory settings" (`.engine-settings-link`, with
the settings icon, between Advanced and Generate) on Music and Image opens
the same panel with `data-scope="engine"`: titled "Speed and memory", only
this section; the chat parts carry `data-settings-part="chat"`. One
implementation serves both.

| Element | Shows / sends |
| --- | --- |
| Intro line | "These settings apply to the whole program. A change applies to the next message or result of each task; anything running now finishes with the old settings." |
| `engine-precision` radios | Legend "Model precision": "Smallest (4-bit)" "Uses the least memory; answers can be slightly less accurate.", "Balanced (8-bit)" "About twice the memory of 4-bit, closer to the original model.", "Full (32-bit)" "The original model; about 8 times the memory of 4-bit and the slowest."; then "Applies to Chat only; the models of the other tasks keep their own precision." Arrow keys move the choice; each choice is sent at once |
| `#engine-use-graphics-card` | Switch "Use the graphics card", hint "Can speed up predictions and generation, including AI image resize. Training and resize filters use the CPU." Under it `#engine-graphics-card-state`: "The server has no usable graphics card; the CPU is used." after a load found none, "This copy of the program was built without graphics card support; the CPU is used." (the switch is then unchecked and disabled), "In use: OpenCL on <platform> / <device>." after a load used it; empty before any load |
| `#engine-advanced` | "Advanced", closed: `#engine-prefill-window` "Prefill window (tokens)", hint "Before it answers, Chat reads your message this many tokens (word pieces) at a time; more starts the answer sooner and uses more memory, 0 reads one at a time. On some models a value other than 16 keeps a second full copy of the model in memory."; `#engine-prefill-tail-window` "Prefill tail window (tokens)", hint "The few tokens left after those windows are read this many at a time: 0 chooses for you, 1 means one at a time, a larger number must be below the prefill window." A box is sent when it loses the focus or on Enter; an invalid one keeps a red border and `#engine-settings-invalid` says why ("Prefill window (tokens) under Advanced in Speed and memory cannot be 1: use 0 to read one token at a time."); nothing is sent |
| `#engine-flag-note` | "The program was started with --cpu; a change here lasts until the program stops." while a start-up flag gave a value; else `hidden` |
| `#engine-reload-note` | "The model loads again with the next message." (from Music: "... with the next clip.", from Image: "... with the next image.") while the model in memory is one of that screen and was built with other settings; else `hidden`. It goes away by itself once the model loaded again |
| `#engine-settings-error` | The server's sentence when a change was refused or could not be saved ("Prefill window must be 0 or a whole number from 2 to 256."); it stays until the next accepted change |
| `#engine-settings-reset` | "Use the defaults": Smallest (4-bit), graphics card on, 16, 0 |

The program keeps these settings (`<data>/engine-settings.json`), not the
browser, so every tab and every browser sees the same values.

Conversation row, `data-state`: `idle`, `renaming`.

| Part | Shows / sends |
| --- | --- |
| `data-action="open"` with `data-field="title"` | Opens the conversation; its `title` is "Last used 2026-12-23 at 14:05" |
| `data-action="pin"` | "Pin conversation" / "Unpin conversation" (`title` "Pin" / "Unpin"): moves the row to or from "Pinned", scrolls it into view and keeps the focus; the time of the last use stays. Works during a reply, hidden in state `renaming` |
| `data-action="rename"` | Sets state `renaming`: `data-field="title-input"` replaces the title; Enter saves, Escape cancels |
| `data-action="delete"` | Asks through `#confirm-dialog`, then deletes |

**Several conversations.** `#chat-select` ("Select", on the search status line,
from 2 conversations) works as in "Select several results", with these
differences:

- The bar has no Save and no failure text. Pin, Rename and Delete of the rows
  are hidden; pressing a title still opens the chat.
- The chat this tab is answering has a disabled checkbox "Select <title>, an
  answer is being written"; it loses its tick when the reply starts. A reply
  in another tab is not detected, also not by a row's Delete.
- For several the question is "Delete 3 conversations?", "They and all their
  messages are removed from this browser.", then where they apply "1 is not
  shown now." and "1 is pinned."; Delete / Cancel.
- Chats that are gone or being answered when the user accepts are skipped:
  "2 deleted." counts the others. With none left it announces "Nothing was
  deleted." and the bar stays.
- When the open chat was deleted, the newest remaining one opens.
- Focus goes to "New chat" where Select is hidden. The bar goes when no
  conversation is left.

User message, `data-state`: `done`, `editing`.

| Part | Shows / sends |
| --- | --- |
| `data-field="text"` | Plain text, not Markdown |
| `data-field="left-out-note"` | "The model does not see this question, because it has no answer." under an earlier question whose reply is missing, failed or has no answer text; `hidden` otherwise and above the line of `tpl-chat-read-line` |
| `data-action="send-again"` | "Send again", first in the row, only on a last message without a reply (the load failed or was stopped), also after a reload; hidden while a reply runs. Asks the same question under the same conditions as Regenerate; the message box gets the focus and keeps its text |
| `data-action="copy"` | Copies the text |
| `data-action="edit"` | Sets state `editing`; `data-field="edit-input"` gets the text. The edit box and its text stay when the user opens another conversation and returns, not after a reload; while the text of any edit box is changed, the browser asks before the page closes or reloads (as it does during a reply and while a chat or draft is not saved) |
| `data-action="save-edit"` | Replaces the message, removes the messages after it (`#chat-undo` brings them back), generates again (also Ctrl+Enter in the edit box). Until the model has loaded nothing is replaced and the edit box stays open, read-only and without Cancel; when the load fails or is stopped it can be edited again and gets the focus, unless the message box has it. Stop during the load focuses the edit box at once |
| `data-action="cancel-edit"` | Back to `done` (also Escape); the focus returns to Edit |

Assistant message, `data-state`: `streaming`, `done`, `stopped` (Stop, or a
reply cut by a reload; shows "Stopped" and Regenerate), `failed`.

| Part | Shows / sends |
| --- | --- |
| `data-field="reasoning-block"` | `<details>`, closed; remove `hidden` when the reply has reasoning text |
| `data-field="reasoning"` | Reasoning text, plain |
| `data-field="wait"` | "Waiting for Image · cat to finish" while the reply's job waits behind another task; else `hidden` |
| `data-field="text"` (`.markdown-body`) | Rendered Markdown, LaTeX formulas as mathematics (`.chat-math`; a wide one scrolls inside itself). A formula that cannot be drawn, or is over 5,000 characters, shows its LaTeX with the delimiters, without an error sentence. CSS draws the blinking cursor while `streaming` |
| `.chat-table-actions` | Under each table while `done` or `stopped`: "Save as Excel" (`data-action="save-table-excel"`), "Save CSV" (`save-table-csv`) and "Use in…" with the twelve table screens and Chart from a Table. The file is named after the conversation, with " table 2" when the answer has several tables; formulas are saved as their LaTeX. The buttons are a group named "Table" or "Table 2 of 3". A refusal or error shows below the buttons (`data-field="table-error"`, an alert) |
| `data-field="error"` | Failure sentence, visible while `failed`; the partial text stays. Not a live region: the page announces a new failure once through `#job-announcer` |
| `data-field="stats"` | "12 tokens · 8.3 tokens per second" ("1 token"; without the rate when it is unknown; empty when no token came), visible while `done` or `stopped` |
| `data-action="copy"` | Copies the Markdown source |
| `data-action="regenerate"` | CSS shows it only on the last message of `#chat-messages` |
| `.chat-message-actions` | With a mouse, transparent (`opacity: 0`) on older messages until hover or keyboard focus inside the message, so the buttons stay reachable by Tab |

Code block (`tpl-code-block`): `data-field="language"` (empty when unknown),
`data-action="copy-code"`, and the `<code>` element for the code text.

## Coder (`#screen-coder`)

The coding agent, with the header, the message column and the composer of Chat.

| Element | Shows / sends |
| --- | --- |
| `#coder-folder` | "Works in &lt;folder&gt;", the whole path as its `title`; the folder is set by `--coder` |
| `#coder-checkpoint-choice` | The model, the only setting; disabled during a turn |
| `#coder-new` | "New task": forgets the conversation; disabled during a turn |
| `#coder-messages` | The task, the reply text, a card per command block and file, notes, the final answer with Copy |
| `.coder-card` | "Command", "Save file", "Append to file" or "Change file" with the target path, the whole content with long lines wrapped (of a changed file the removed lines in red and the added ones in green, each with its "-" or "+"), then the result. Above the buttons of a file, whether it is created or replaced, with its line counts. The waiting card has a blue frame, "Run", "Save file" or "Append", "Reject" and "Reject ends this task." |
| `.coder-card-target` | Under the path of a waiting file: "The existing file has 4,198 bytes." or "Could not check what is there now."; also why there is no comparison, or that the save changes nothing or only the last line end; hidden for a new file. With a comparison, the switch "Changes" / "Whole file", "Changes" first |
| `.coder-diff` | The changes of a save line by line: `-` on red and `+` on green, 3 unchanged lines around each change, the others behind "Show 40 unchanged lines" |
| `[data-action="undo"]` in `.coder-card-result` | "Undo this save", under the result of a saved file; disabled during a turn. Then "Undone: the file is as it was before this save." or "Undone: the file this save created was deleted.", or in red why not. Without the button: "This save cannot be undone: the old or new file is too large." or "… the old file could not be read." |
| `#coder-input`, `#coder-send`, `#coder-stop` | The task box stays enabled; Stop takes the place of Send during a turn |
| `#coder-no-model` | Without a chat model on disk: a link to Models |
| `#coder-off` | The one panel while the program runs without `--coder` (screen state `unusable`) |

## Speak (`#screen-speak`)

| Element | Shows / sends |
| --- | --- |
| `#speak-checkpoint-panel` | Slot for the checkpoint panel |
| `#speak-form`, `#speak-text` | Text to speak; the placeholder ends with "(Ctrl+Enter speaks it)" |
| `#speak-file-choose`, `#speak-file-hint` | "Choose a file…" (DOCX and DOCM up to 20 MB; TXT and MD up to 2 MB, UTF-8), or drop one on the screen: `#speak-input` gets a dashed outline. "Word or text file, or drop one here." Its text fills the text box, after "Replace the text in Speak?" when that has other text no clip has; nothing starts. Also while a clip is made |
| `#speak-file-error` | `role="alert"`: "This file cannot be used here. Choose a Word or TXT file.", for a Word, PDF, ODT or RTF file the sentences of Chat ("Text files"), "This file is not UTF-8 text. Save it as UTF-8 text and try again.", "Choose one file at a time."; the text stays. Emptied by the next file and by Speak |
| `#speak-voice` | One `<option>` per voice of the checkpoint; label "Name · accent, gender" |
| `#speak-clip-count` | Under the text box when the text is over the limit of one clip: "This text is read in 4 clips."; else empty |
| `#speak-reuse-note` | Under the text box after a reuse, also announced: "The voice model of this clip is not on the server; the voice model was left as it is." and/or 'The voice "Emma" is not available in this voice model. Check the voice before you press Speak.'; `hidden` again at the next reuse, at Speak and when the voice or the voice model changes |
| `.reuse-undo` in `#speak-form` | After a reuse that changed the form, also announced: "The form now has the settings of this result." and **Undo**, which brings back the earlier text, voice, speed and voice model, focuses the text and announces "The earlier form is back."; `hidden` after any change of the form and at Speak |
| Text from "Speak" on a Chat answer or a Transcribe result | Opens the screen with the whole text in `#speak-text`, which has the focus; the voice and the speed stay and nothing starts. When the box holds other text that no clip has, a dialog asks before Speak opens: "Replace the text in Speak?" "The text there has not been spoken yet." Replace / Cancel |
| `#speak-speed`, `#speak-speed-value` | Range 0.5 to 2.0, shown as "1.0×", "1.3×" or "1.25×" |
| `#speak-submit`, `#speak-stop`, `#speak-submit-reason` | Disabled while the text is empty, needs more than 10 clips ("This text needs 12 clips; Speak makes at most 10 at once. Shorten the text.") or no checkpoint is on disk. Stop ends all clips of the text |
| `#speak-progress`, `#speak-loading-name`, `#speak-phase-log`, `#speak-phase-details` | Loading |
| `#speak-progress-text`, `#speak-progress-eta`, `#speak-progress-bar` | Generation progress: "Speaking part 2 of 3" (the live region; with several clips "Clip 2 of 4 · Speaking part 3 of 7"; "Stopping…" after Stop), then "0:04 · about 2 s left" (not live) |
| `#speak-error`, `#speak-error-title`, `#speak-error-text` | Failure; when only some of several clips were made, "2 of 4 clips were made." with the first error, above the first clip made |
| `#speak-result-empty` | Remove `hidden` (and set `hidden` on `#speak-result-clip`) while there is no clip |
| `#speak-result-text`, `#speak-result-detail`, `#speak-player`, `#speak-download`, `#speak-reuse`, `#speak-delete` | The current clip (after a text of several clips the first one, which plays unless Stop ended the run or another screen is open; when a clip ends, the next one shows and plays): its text (it scrolls when it is long), "Emma · 1.3× · Kokoro 82M" (missing parts are left out; "Clip 2 of 4 · Emma · …" until the user shows a clip of another text, starts a new one, deletes one of the clips or leaves Speak; "4 clips in one file · Emma · …" for a clip made by "Make one file"), the `<audio>` source, "Save" (the file link), "Use these settings" (text, voice, speed and voice model), "Delete" |
| `#speak-save-mp3`, `#speak-mp3-reason`, `#speak-mp3-error` | "Save as MP3" (a button beside "Save"): the server makes the MP3 once and the browser saves it as `speech-<id>.mp3`. While it is made the label is "Making the MP3…" and the button is disabled. Where the program ffmpeg or its MP3 encoder is missing the button is disabled and `#speak-mp3-reason` (under the buttons) shows the server's sentence, for example "This needs the program ffmpeg, which was not found on the server. Install ffmpeg (on Linux from the system's packages, on Windows and macOS from ffmpeg.org), then start this program again."; a failure's sentence goes to `#speak-mp3-error` (`role="alert"`) |
| `#speak-times` | "Show times" / "Show text" (`#speak-times-label`): `#speak-result-text` holds the subtitles, one line per cue ("Reading the times…" meanwhile), or the text; the choice stays for the next clips, also those of a text of several clips. Each line is a button "Play from 0:12" that plays the clip from its time. The line being spoken has `aria-current="true"`, a bar beside it and a background, also in the pause after it. The text box scrolls to it, but not while the keyboard focus is on a line. `hidden` for a clip without subtitles, which shows its text |
| `#speak-subtitles` | "Save subtitles" (`#speak-save-subtitles`), a menu: `#speak-save-srt` "SRT (most players)" and `#speak-save-vtt` "VTT (web pages)", named as "Save" with `.srt` / `.vtt`. `hidden` for a clip without subtitles |
| `#speak-times-error` | `role="alert"`: "The times could not be read. Press Show times to try again.", and the text shows again; or, when the browser cannot play, "The sound could not be played. Press the line again." |
| `#speak-add-music`, `#speak-add-music-error` | "Add music…": opens [Put Music behind a Voice](#put-music-behind-a-voice-screen-sound-mix) with the clip as the voice; the music chosen there stays. A failed read: "The clip could not be read. Try again." |
| `#speak-join`, `#speak-join-error` | "Make one file", for a clip of a text of several clips, also after a reload; else `hidden`. The server joins the clips; the label is then "Making one file…" and the button is disabled. The new clip shows and plays, the player gets the focus and "The file is ready." is announced; when the user opened a clip of another text meanwhile, only that. When clips are missing `#speak-join-error` (`role="alert"`) shows the server's sentence, for example "Clip 2 of 3 is not on the server. Speak the text again to get all clips."; it goes when a clip of another text shows. A failure while another clip, another screen or a running job hides that line is announced: "The file was not made. …" |
| `#speak-result-note` | "Some words could not be spoken and were skipped." when the server reports a cut part, skipped symbols or unread words; else `hidden` |
| `#speak-recent`, `#speak-clip-list` | Clip rows, newest first. Set `hidden` on `#speak-recent` when the list is empty |
| `#speak-recent-note` | "The server holds up to 200 clips and deletes the oldest automatically. Clips marked Keep stay (3 of at most 100)." (the numbers are the server's `max_kept`, `kept_by_user_total` and `kept_by_user_max`) |
| `#speak-recent-more` | "Show more": the next 20 clips; `hidden` once every kept clip is listed |

Clip row: `data-field="excerpt"` (CSS cuts it to one line), `data-field="detail"`
(Speak: "Emma", or "Emma · 1.3×" when the speed is not 1, after "4 clips in one file" for a joined clip), `data-field="duration"` ("0:06"), `data-action="play"` (puts the
clip in `#speak-player` and plays it), `data-action="download"` (an `<a>`
labelled "Save clip": set `href` and `download`), `data-action="save-mp3"`
(a button showing "MP3", labelled "Save clip as MP3", "Making the MP3…" while
it is made; `hidden` in the template, shown on Speak, Music and Synth Sound; disabled with
the reason as its tooltip and `aria-describedby` on `#speak-mp3-reason` when
MP3 files cannot be made), `data-action="reuse-settings"` ("Reuse settings";
`hidden` in the template, shown on Speak, Music and Synth Sound), `data-action="delete"`. "Save" stays the word for
saving a result file; "Download" is kept for models and Hugging Face datasets.

## Shared controls for Music and Synth Sound

Both screens offer **Use these settings** under the player and **Reuse
settings** (`data-action="reuse-settings"`) on each row. With at least two
clips, **Compare A/B** sets the current clip as B and the next listed clip
as A (the first row if B is the last). A different row's **A/B** button
selects that clip as A. The side buttons show the excerpt and duration.
Use `aria-pressed` on both the side and row buttons to identify the current
clip. Keep the player and result actions on that clip. Leave the form
unchanged when switching sides. See [playback and reuse](README.md#synth-sound-and-music-clips).

The [agent dialog](README.md#ask-an-ai-agent) (`#agent-dialog`) shows
`#agent-request`, Prompt preview, Copy prompt and a reply field. On valid
input, show **Current** and **Proposed** in `#agent-review` and enable
`#agent-apply`. Keep the reply and the start of the comparison in view.
Show errors in `#agent-error`. Cancel leaves the form unchanged.

In `tpl-agent-exchange`, keep **Copy prompt** available on all three
screens with a preview. Music uses copy and paste only. On Synth Sound
and in Studio, show the model name and any memory or replacement warning
in `[data-field="local-info"]`. Link to **Models** if no Chat model is
on disk. Label `[data-action="ask-local"]` **Ask local model** for a
Chat model in memory or **Load and ask** for a load or reload. Require a
current preview and an empty reply. While waiting, show **Stop** and
announce progress or errors in `[data-field="local-status"]`. Put the
answer in **Agent’s reply** for the same review as a pasted reply.

## Music (`#screen-music`)

Same structure as Speak with the prefix `music-`. Differences:

| Element | Shows / sends |
| --- | --- |
| `#music-agent` | Enable **Improve description** when the model's description limit arrives. **Use description** changes only the description. |
| `#music-prompt` | Description of the music; the placeholder ends with "(Ctrl+Enter generates)" |
| `#music-length`, `#music-length-value` | Range and default from the server's `limits` and `defaults` (5 to 30 seconds), shown as "10 seconds"; `#music-length-min`, `#music-length-max` show the ends ("5 s") |
| `#music-length-hint` | "A longer clip takes longer to make." |
| `#music-count` | Radio buttons "Number of clips": 1, 2 or 4, remembered with the form. "4 music clips are ready." is announced once, at the end, and the last clip shows; it plays only when the page and the screen are visible. With a fixed seed each clip takes the next seed; when the last one would pass `seed_max`, Generate is disabled with "For 4 clips, the seed under Advanced can be at most 2147483644." |
| `.engine-settings-link` | "Speed and memory settings": opens the settings panel with only Speed and memory (see Chat). Image has the same link |
| `#music-advanced` | `#music-guidance`, `#music-top-k`, `#music-temperature`, seed, each with one hint: Guidance "How closely the result follows the description.", Top-k "Limits choices to the likeliest ones; lower is more predictable.", Temperature "Higher gives more surprising results.", Seed "The same seed and settings make the same result again.". A box left empty is not sent, so the model's default applies; its placeholder shows that default; `#music-advanced-help` says so in one line. Opens by itself when a remembered form holds values |
| `#music-seed-random`, `#music-seed-fixed`, `#music-seed` | Radio pair; enable the number box only while Fixed is chosen |
| `#music-progress-text` | "6 of 10 seconds of music made" (with several clips "Clip 2 of 4 · 6 of 10 seconds of music made"); "Preparing the model for this request" while the server reads networks again, which happens whenever the prompt's token count or the clip length changes; "Finishing the clip" after the last step (the live region; elapsed time and ETA go in `#music-progress-eta`) |
| `#music-result-seed` | One line under the caption: "Seed 123456" (`#music-result-seed-text`, the seed the clip was made with) and the text button "Use this seed", which opens Advanced, chooses Fixed and puts that number in `#music-seed`; `hidden` when the clip has no recorded seed. The shared task-screen component drives it (`seedLineId`), so Image can use the same line |
| An invalid Advanced box | Red border (`is-invalid`) and Generate disabled with the reason "Top-k under Advanced must be a whole number from 0 to 2048, or empty for the model's default.". The number boxes of Chat, Music and Image are text boxes (`inputmode="decimal"`, `"numeric"` for whole numbers) read by one rule: optional sign, digits, at most one "." or one "," as the decimal mark ("1,5" is 1.5); anything else, and a decimal mark in a whole-number box, counts as invalid, never as empty |
| `#music-result`, `#music-result-detail` | Keep saved clips playable when the model is missing, downloading or unusable. Show the model, length, guidance, top-k and temperature when available. |
| `#music-reuse`, `#music-reuse-note` | **Use these settings** restores the original model and clip settings. If that model is unavailable, explain that only the description and seed settings changed. |
| `.reuse-undo` in `#music-form` | The same line and **Undo** as on Speak, for the whole Music form and its model |
| `#music-download`, `#music-delete` | "Save" and "Delete" for the clip shown |
| `#music-behind-voice`, `#music-behind-voice-error` | "Put behind a voice…": as "Add music…" in Speak, with the clip as the music |
| `#music-save-mp3`, `#music-mp3-reason`, `#music-mp3-error` | As in Speak; the file is `music-<id>.mp3` |
| `#music-recent-note`, `#music-recent-more` | As in Speak: "The server holds up to 200 music clips and deletes the oldest automatically. Music clips marked Keep stay (3 of at most 100)." and Show more |
| Clip row `data-field="detail"` | Checkpoint name |

## Synth Music (`#screen-synth-music`)

The **Synth** link and Home tile `#home-tile-synth-music` open the Library.
The Library spans up to 72 rem. Studio uses the full available width.
Both views stay `ready` without a model.
See the [workflow and shortcuts](README.md#synth-music) and
[client modules](docs/CLIENT.md#synth-music).

| Element | Behaviour |
| --- | --- |
| `#synth-music-library` | `#synth-music` focuses `#library-title`. **Open score** starts a project from a JSON file. **Continue** opens the project's current score. |
| `#library-create`, `#library-name` | **Create music** offers an optional project name. Enter in that field focuses the first choice. **Start from scratch** focuses the first piano step. **Start from a template** opens the picker. **Create with AI** focuses the music description. |
| `#library-agent` | **Ask an AI agent** offers **Create with AI** and **Start from a template**. Both open Studio's agent panel. **Find a draft** clears the search and collection filter and focuses Drafts. |
| `#library-templates`, `#library-presets` | Load templates only when the picker opens. **Back** preserves the name and focuses **Start from a template**, even if no templates are available. |
| `#library-views`, `#library-list`, `#library-pages` | All projects, Saved, Drafts, Favorites and Trash. Search the whole Library view by project, template, collection or take. Filter by collection and sort by recent update or title. Show 12 projects per page with takes newest first. |
| `#library-player` | Play a draft or a take, pause, seek or stop. Keep the player visible while browsing. Show “Audio unavailable” in place of Play for a missing take WAV. |
| `#library-trash` | Show total Trash size across pages. Offer Restore and Delete permanently per item. Empty Trash covers all pages and filters. |
| `#library-dialog` | Shared modal for create, details, switching from a draft to a take, Save to Library, Download, Storage and permanent deletion. Show errors in `#library-message`. Preview the affected items before confirming deletion. |
| `#synth-music-studio` | Opening `#synth-music/studio/<id>` directly focuses Back to Library. Show the project name, draft state, Storage, Save to Library and Download. |

### The studio (`#synth-music-studio`)

| Element | Behaviour |
| --- | --- |
| `#draft-state`, `#versions` | Show Saving…, Autosaved, Unsaved text or Fix score text. Without contact, Score file shows Not saved, no contact and saves the text when contact returns. The browser asks before a reload while an edit, note words, typed steps or typed chords are unsaved. History groups saved versions and recent drafts and offers star, rename, A/B, Manage history and Clean up older files. Undo and Redo follow the current branch. |
| `.transport`, `#render-badge`, `#retry-render` | Keep playback controls visible when scrolling. Show when previous audio still plays during an update. Offer Retry on failure. A/B names the comparison score (A) or draft (B). A variation has its own indicator. |
| `#chords`, `#chords-hint`, `#chords-revert` | The chords of the selected or playing section: its own, or the shared ones. A click opens them as text; Enter or leaving the field saves, Esc discards. Text with a problem, or not saved for lack of contact, is kept: the saved chords show again beside “Not saved: …” and **Revert**, and a click opens the typed text. Until it is fixed or reverted, Save, Download, Check and Back to Library are refused with the reason. While its section is missing (Undo, remove), the text is kept without blocking them; `#status` says so once, and the text shows again when the section is back. |
| `#arrangement`, `#section-nav` | Scroll the timeline, note lane and track cells together. Keep track controls on the left and the timeline at the top. Size columns by bar count. Show section buttons when columns overflow. These buttons only scroll. |
| `#timeline`, `#section-bar` | A click seeks, a name toggles the editing selection and a right edge resizes a section (1–64 bars). Distinguish the selected, playing and looped sections. Show name, bars, chord options, loop, move earlier, move later, add, duplicate and remove controls for the selection. |
| `#tracks`, `#inspector-panel` | Show track meters, mute, solo, duplicate, delete, volume, pan and pattern. Duplicate adds the copy as the last row and selects it. Arrow keys move focus between section cells. Activating a name or cell opens the whole track or that section in the Inspector. Show Steps, Sound, Effects and Sections for a playing part, or the option to enable a resting part. |
| `#pane-tabs`, `#yaml-panel` | Inspector, Score file and Notes. Arrow keys, Home and End switch tabs. Link each score problem to its line when known. Show Revert to draft for invalid edits. |
| `#note-lane`, `#notes-panel` | Pin a note by clicking the lane or pressing N. Enter saves and Esc closes. Resolve, Reopen and Delete also work on the note in the editor: Resolve and Reopen save its changed words too. The editor closes after the server accepts the change, and stays open if more words were typed meanwhile. Until then, the status line refuses a second action on that note. |
| `#studio-agent`, `#notes-agent`, `#studio-agent-panel` | **Ask an AI agent** in the toolbar or Notes opens the same panel above the tracks. Esc closes it. |
| `#describe-change`, `#ask-change` | On a blank score, show and focus **Describe your music**. Otherwise focus the panel heading and let **Describe a change** reveal or focus the field. Keep the two descriptions separate (4,000 characters each). |
| `#ask-for-narration`, `#handoff-summary` | **Leave room for narration** starts unchecked. Update the prompt when the description or checkbox changes. Show the draft and open note count. Mention the audio check and last change only when present. Explain any wait. |
| `#studio-agent-fields` | Start with **Prompt preview** collapsed. If the browser blocks **Copy prompt**, expand the preview and select the text. Share the local Chat and reply controls with Synth Sound. |
| `#handoff`, `#paste-make` | Opening **Advanced · Synth propose** saves the matching request and shows the command. Enable **Review proposal** only for a reply matching the current preview. Review saves the request and submits the reply. |
| `#proposal-bar` | Show up to three pending or invalid proposals, newest first. Offer **A/B with draft**, **Keep proposal** and **Discard**. If the draft has changed, disable Keep and name the version to restore. Offer only **Dismiss** for an invalid proposal. |
| `#variations-panel` | Four cards show changes, render and check progress, Play or Back, Keep or Open, and More like this. Batches lists earlier groups. Shuffle requests four more. |
| `#check-panel` | Check works before playback. Details shows measurements, a spectrogram with click-to-seek, advice and the full report. Apply updates the checked draft. |

The **?** button opens `#shortcuts`. Studio shortcuts apply only in the
visible editor outside fields and the Library dialog. The first-use hint
stays dismissed once the user closes it. At 1320 px of screen container
width or more, **Split view** shows Score file or Notes beside the Inspector.
At 980 px or less the editor sits below the tracks. **Back to tracks**
returns focus to the selected cell or track. At 560 px or less, **Song
settings** expands to show the key, tempo, seed and chords.

## Synth Sound (`#screen-synth-sound`)

Synth Sound renders one effect without a model. The form has no checkpoint
panel, model choice, loading state or "Speed and memory" link. The screen
starts with `data-screen-state` set to `ready`. Only the optional
[agent dialog](README.md#ask-an-ai-agent) can load a Chat model. The layout,
result, list and progress parts are Music's with the prefix `synth-sound-`.
Navigation link "Sound" (an icon of wave bars) after "Synth"; Home tile
`#home-tile-synth-sound`.

| Element | Shows / sends |
| --- | --- |
| `#synth-sound-catalogue-problem`, `#synth-sound-catalogue-retry` | When the catalogue did not load: "The list of sounds could not be loaded: <reason>" and "Try again" (loads it again; the focus goes to the sound picker) |
| `#synth-sound-agent` | Enable **Ask an AI agent** when the catalogue loads. **Use settings** fills the form and focuses the sound picker. |
| `#synth-sound-search`, `#synth-sound-match-count`, `#synth-sound-matches` | **/** focuses search. Count matches by name, description or use and show a button for each. Enter selects the sole match or focuses the first. Esc clears the search. |
| `#synth-sound-select`, `#synth-sound-description`, `#synth-sound-reset` | Show the 41 sounds by name, the description and "Try it for …". A different sound or **Reset to defaults** restores the sliders and seed. |
| `#synth-sound-duration`, `#synth-sound-pitch`, `#synth-sound-intensity` | Show the range and value of each slider, including `aria-valuetext`. Use steps of 10 ms, 1 semitone and 0.05. Show duration to the nearest millisecond ("30 ms", "1.235 s"). |
| `#synth-sound-advanced`, `#synth-sound-seed-value` | Show the seed, its default or "Invalid seed" even when Advanced is closed. |
| `#synth-sound-submit` | "Render"; disabled with its reason: "The list of sounds is loading.", "The list of sounds could not be loaded; press Try again in the warning above.", or the seed box's reason |
| `#synth-sound-progress-text` | "Making the sound", "Writing the WAV" |
| `#synth-sound-result-text` | "chime · 1.2 s · +2 semitones · intensity 0.7 · seed 4" |
| `#synth-sound-download`, `#synth-sound-save-mp3`, `#synth-sound-reuse`, `#synth-sound-delete` | Save, Save as MP3, "Use these settings" (the focus goes to `#synth-sound-select`), Delete |
| `#synth-sound-recent` | Recent sounds lists the sound name, pitch, intensity, seed and duration. The note under the list is as in Speak, with "sounds". |

## Image (`#screen-image`)

| Element | Shows / sends |
| --- | --- |
| `#image-checkpoint-panel` | Slot for the checkpoint panel |
| `#image-form`, `#image-prompt` | Description of the image; the placeholder ends with "(Ctrl+Enter generates)" |
| `#image-reuse-note` | After Reuse settings of an image whose model is not on the server: "The model of this image is not on the server; the other settings were left as they are." (only the prompts and the seed were written); `hidden` again at the next Generate |
| `.reuse-undo` in `#image-form` | The same line and **Undo** as on Speak, for the whole Image form, its model and the chosen picture; choosing, removing or making smaller a picture also hides it |
| `#image-size`, `#image-size-options` | Radio buttons named `image-size`, at most three, from the size presets of the chosen checkpoint (`tpl-image-size-option`). Label classes `size-shape-square`, `size-shape-portrait`, `size-shape-landscape` draw the outline. `#image-size` stays `hidden` until the presets are known |
| `#image-count` | Radio buttons "Number of images": 1, 2 or 4; `hidden` until the presets are known, not shown while a picture is chosen. "4 images are ready." is announced once, at the end. With a fixed seed each image takes the next seed; when the last one would pass `seed_max`, Generate is disabled with "For 4 images, the seed under Advanced can be at most 2147483644." |
| `#image-highres` | Below the number of images, only for a model with the high res fix (`limits.highres_fix`, Stable Diffusion; `hidden` for Qwen-Image and while a picture is chosen). The switch `#image-highres-switch` "High res fix" with the hint "Makes the picture at the chosen size, then enlarges and refines it."; while it is on, the line `#image-highres-size` "Enlarges 1.5× to 768 × 768 pixels" (announced politely). While it is on, `#image-highres-scales` shows "Enlarge by" radios, 1.5× and 2× (`limits.highres_fix.scales`). A scale whose enlarged side passes `side_max` has its radio disabled, and `#image-highres-reason` names that scale, its enlarged size and `side_max`; when no scale fits, the switch is disabled with the sentence for the first scale plus "Choose a smaller size to use it.", e.g. "At 768 × 512 the high res fix at 1.5× would make 1152 × 768 pixels; a side may be at most 1024 pixels. Choose a smaller size to use it." The page sets no limit from graphics card memory: a failed graphics card call ends the job with the server's graphics card sentence; when the computer runs out of main memory, the operating system ends the server process and no sentence is shown. The strength is not shown (the model's default, 0.5); no memory estimate |
| `#image-checkpoint-choice`, `#image-checkpoint-select` | Image checkpoints on disk, as "Model choice" says |
| `#image-advanced` | `#image-negative-prompt` (label "Leave out of the image"; `#image-negative-prompt-help` '"Leave out of the image" is used only when Guidance is above 1.' while it holds text and the guidance asked, typed or default, is 1 or less), `#image-steps` (hint "More steps can add detail and take longer."), `#image-guidance` (hint "How closely the result follows the description."; empty boxes with the model's default as placeholder, as in Music; `#image-advanced-help`; `#image-guidance-time` "Guidance above 1 about doubles the time for each step." while guidance is above 1 for a model that runs two passes per step, Qwen-Image), `#image-sampler-box` (only for a model that offers samplers, Stable Diffusion; `hidden` for Qwen-Image): the select `#image-sampler` "Sampler" (hint "How each step removes noise. The default suits most images."; options "Model's own (PNDM)", "DPM++ 2M", "Euler", "DDIM" for Stable Diffusion 1.5: an option that runs exactly as the model's own, here "PNDM", is not listed twice; Euler a and DPM++ 2M SDE are not offered (they made broken pictures); it starts on the model's default, whose option ends with " (default)": "DPM++ 2M (default)" for Stable Diffusion 1.5, "Model's own: DDIM (default)" for a model whose entry names none; under it `#image-sampler-notice`, shown only while the model's own is chosen and the library says its config asks for more than it does: "This model's own settings ask for more than this program does (scheduler "KDPM2DiscreteScheduler" has no sampler here; sampling with DDIM).") and the checkbox `#image-karras` "Karras schedule" (hint "Spends more of the steps on fine detail."; disabled, with " PNDM does not use it." added to the hint, for a sampler that ignores it; ticked as the server would run it until the user changes it, so "DPM++ 2M (default)" shows it ticked; the user's choice holds only for the sampler it was made for and is forgotten when it equals the default, so all-default settings leave Advanced closed), `#image-style-box` (only for a model that takes styles, Stable Diffusion): the select "Style" ("None" first), the slider "Style strength" (0.1 to 2, only with a style), the hint "A style is a LoRA file for Stable Diffusion. Changing the style or its strength reads the model again, so the next image takes longer.", "Add a style" and "Delete style" (disabled at None), seed (hint as in Music) |
| `#image-memory-warning` (also `#chat-`, `#speak-`, `#music-memory-warning`) | "Qwen-Image 2.1 needs about 17 GB of memory while it works (an estimate). The server has 8.0 GB. The program may become very slow or stop. Choose a smaller model, or use a computer with more memory." ("needs at least about 6.7 GB of memory while it works." for an entry whose number is a lower bound; in Chat above 4-bit "Qwen2.5 0.5B Instruct needs about 8.8 GB of memory at Full (32-bit). The server has 7.6 GB. The program may become very slow or stop. Choose Smallest (4-bit) under Speed and memory in the Chat settings, or a smaller model.", with the usual last sentence when 4-bit does not fit either) while the chosen model's estimate is above the server's memory, both rounded to GB as shown; else `hidden`. The checkpoint panel and each size in the Models detail pane show the same sentence (`data-field="memory-warning"`). The first Download, Send, Speak or Generate for such a model (in Chat, for such a model and precision, at 32-bit also separately for the CPU and the graphics card) in a page load asks through the confirm dialog with the same sentence ("Try anyway" / "Cancel"), in Chat also Regenerate, "Continue the answer" and Send again; Cancel sends nothing, keeps an open edit box and puts the focus back |
| `#image-seed-random`, `#image-seed-fixed`, `#image-seed` | As in Music |
| `#image-submit`, `#image-stop`, `#image-submit-reason` | Disabled while the prompt is empty or no checkpoint is on disk |
| `#image-progress`, `#image-loading-name`, `#image-phase-log` | Loading |
| `#image-progress-text`, `#image-progress-eta`, `#image-progress-bar` | "Step 12 of 28" (the live region; with several images "Image 2 of 4 · Step 12 of 28"), "Preparing the model for this request" while a part is read, "Preparing for the new size 768 × 512" while Stable Diffusion rebuilds for a new size, "Finishing the image" at the end; with the high res fix the steps of both passes and the pass: "Pass 1 of 2 · step 12 of 37", "Pass 2 of 2: enlarging to 768 × 768" (never "Finishing" between the passes), "Pass 2 of 2: preparing for 768 × 768", "Pass 2 of 2: refining at 768 × 768 · step 26 of 37", "Finishing the image"; "0:20 · about 40 s left" (not live), fraction |
| `#image-error`, `#image-error-title`, `#image-error-text` | Failure; when only some of several images were made, "3 of 4 images were made." with the first error, above the last image made |
| `#image-result-empty` | Remove `hidden` (and set `hidden` on `#image-result-figure`) while there is no image |
| `#image-result-image` | The image; set `src`, `width`, `height`, and `alt` to the prompt |
| `#image-result-prompt`, `#image-result-detail` | Prompt; "512 × 512 · 28 steps · DPM++ 2M Karras · took 1 min 12 s" (the sampler only for Stable Diffusion; with the high res fix the final size, then the first: "768 × 768 (high res fix from 512 × 512) · …") |
| `#image-result-seed` | The seed line of Music: "Seed 421337" and "Use this seed" |
| `#image-download`, `#image-save-jpeg`, `#image-actual-size`, `#image-reuse-settings`, `#image-enlarge`, `#image-cutout`, `#image-delete` | Actions on the image shown large: "Save image", "Save as JPEG", "Actual size", "Reuse settings", "Enlarge" (sends this image to Image Enlarge, `{"output": {"kind": "image", "id"}}`, switches to `#enlarge` and shows the job there), "Cut out" (the same for Cut Out, `#cutout`), "Delete"; see "Actions on a picture result" |
| `#image-recent`, `#image-gallery` | "Recent images": image cards, newest first, including the image shown large. Set `hidden` on `#image-recent` when the gallery is empty |
| `#image-recent-note`, `#image-recent-more` | As in Speak: "The server holds up to 200 images and deletes the oldest automatically. Images marked Keep stay (3 of at most 100)." and Show more |

Image card: `data-action="open"` (shows the image large in `#image-result`),
`data-field="thumbnail"` (`<img>`), `data-field="prompt"` (CSS cuts it to two
lines), `data-action="reuse-settings"` (copies prompt, size, checkpoint, the
high res fix switch and scale, and all Advanced values including the seed as
Fixed into the form; the size is the one asked, before the high res fix),
`data-action="enlarge"` (icon button "Enlarge image", as `#image-enlarge`),
`data-action="cutout"` (icon button "Cut out background", as `#image-cutout`),
`data-action="edit"` (icon button "Edit image", see "Image edit"),
`data-action="download"` ("Save image"), `data-action="delete"`.

## Image edit (on `#screen-image`)

Editing is part of the Image screen, not a screen of its own; the server side
is `POST /api/image-edit` ([`docs/API.md`](docs/API.md#image-edit), "What the
page must do"). It is offered only while the chosen model is on the server
and can edit (catalogue `can_edit`, Qwen-Image 2.1; Stable Diffusion starts
from an image instead, see below). `#image-form` has `data-mode` `draw` (no
image chosen: a new image, as above), `edit` (an image chosen) or `start` (an
image chosen for Stable Diffusion); a part with `data-show-mode="draw start"`
shows only in the modes it names (CSS).

| Element | Shows / sends |
| --- | --- |
| `#image-picture` | Above the description, `hidden` unless the chosen model can edit or start from an image. Label "Start from an image (optional)" |
| `#image-drop` | The drop area of Image Enlarge (`data-state` `empty` / `chosen`, the same shared classes `file-choice-*` and behaviour): "Drop an image here, or paste one.", `#image-choose` "Choose an image" (hidden `#image-file`); a file dropped on the screen or pasted while editing is offered is chosen. `chosen`: preview `#image-choice-image`, name `#image-choice-name`, `#image-choice-size` "640 × 480 → 1184 × 896" (the edited size from `limits.edit`; "Reading the image…" meanwhile), `#image-choice-shrink` "Use it at 2508 × 1672" (as `#cutout-choice-shrink`, only when the edit takes that shape; then "2508 × 1672 → 1248 × 832 · made smaller from 6000 × 4000"), `#image-choose-other` "Choose another image" and `#image-choice-remove` "Remove the image" (back to a new picture; the focus goes to "Choose an image"). Only a dragged file is taken (dragged text still goes into a text box); a paste into a text box while the clipboard also holds text stays text. While the file is sent the buttons wait with "Wait until the image has been sent." (`#image-choose-reason`). After a choice by a button the focus goes to Edit, to the description while it is empty, to "Choose another image" when the image is refused |
| `#image-prompt` and its label | Label "What to change" in `edit` mode ("Describe the image" in `draw`); placeholder "For example: Make the red ball blue (Ctrl+Enter edits)" |
| `#image-size`, `#image-sampler-box`, `#image-style-box` | `data-show-mode="draw start"`: hidden while editing (the edited image keeps the shape of the original; Qwen-Image has no sampler) |
| `#image-steps` | Placeholder `defaults.edit_steps` (40) while editing, `defaults.steps` otherwise. Advanced is otherwise as for a new image |
| `#image-send-status` | `role="status"` above the button: "Preparing the image…" / "Sending the image…" during the upload, as on Image Enlarge |
| `#image-submit` | "Edit" (pencil icon) in `edit` mode, "Generate" otherwise; while editing its `data-label` is "Edit", the word `#image-swap-note` then uses ("Edit first replaces it with …") |
| `#image-submit-reason` | While editing, in this order: "Wait until the image has been read." while the browser opens it (also on Image Enlarge); "The original image of this edit could not be loaded; choose it again." after a Reuse settings whose original could not be read (also announced); the image's refusal (Image Enlarge's pixel and file-size sentences with the model's name, "This image is 4100 × 8 pixels; a side may be at most 4,096 pixels. …", "This file is larger than 32 MB; Qwen-Image 2.1 takes files up to that size. …"; for a shape the model cannot make the server's `image_shape_not_supported` sentence, "This image is 4000 × 900 pixels; the edited image would be 2144 × 480 pixels, and a side may be at most 2048 pixels. Choose an image at most 4 times as wide as it is tall (or as tall as it is wide), or crop this one first."); "Describe what to change first."; "The instruction has 1,001 characters; …" |
| Progress | As for an image (`#image-progress-text`: the job's detail, "Reading the image", "Reading the image to edit", "Reading the description", "Step 12 of 40" with the ETA, "Finishing the image"), with the part being read named while the detail is "Preparing the model for this request": "Preparing the model for this request (part 2 of 5)". An edit reads five parts per request (vision encoder, image encoder, text encoder, image network, image decoder); its phase lines read "Reading the model (part 1 of 5)" … "(part 5 of 5)" in the phase log and Details, in the same numbering (a new image: "part 1 of 3" … "3 of 3"). The bar is indeterminate until the steps run; the elapsed time moves every poll |
| Words of an edit's job | Error title "The image was not edited.", "Press Edit again.", announcement "The edited image is ready." (a job titled "Edit · …") |
| `#image-compare`, `#image-input-image`, `#image-compare-control`, `#image-compare-range` | Image Enlarge's compare view around `#image-result-image`: for an image with `input_url` (an edit) the original lies over it with "Compare with the original", ends "Original" and "Edited" ("New" for an image that started from it), `aria-valuetext` "20% original, 80% edited"; `data-compare="off"` and the control `hidden` for a new image |
| `#image-result-image`, `#image-result-detail` | `alt` "Edited: <instruction>"; the detail "Edited from photo.jpg · 1184 × 896 · 40 steps · took 21 min" ("Edited from an earlier image", "Edited from an enlarged image" for a result source) |
| `#image-edit`, `#image-edit-reason` | "Edit" on the image shown large: puts it in the drop area (`{"output": {"kind": "image", "id"}}`, nothing is uploaded), chooses a model that edits when the chosen one does not, and moves the focus to the description. Disabled while no model on the server edits: "Editing needs Qwen-Image 2.1, which is not on the server. Download it on the Models screen first."; for a result above the edit's limits with the pixel or shape sentence above; before the list of models is read "Wait until the list of models has been read.". While an image is being sent, Edit and Reuse settings change nothing and announce "Wait until the image has been sent." |
| `#enlarge-edit`, `#enlarge-edit-reason`, `#cutout-edit`, `#cutout-edit-reason`, `#colorize-edit`, `#colorize-edit-reason`, `#blur-edit`, `#blur-edit-reason`, `#detect-edit`, `#detect-edit-reason`, `#erase-edit`, `#erase-edit-reason` | The same on Image Enlarge's, Cut Out's, Colorize's, Blur Background's and Find Objects' result (`"kind": "upscale"`, `"cutout"`, `"colorize"`, `"blur"`, `"detect"`), switching to `#image`; the caption reads "Edited from an enlarged image", "Edited from a cut-out", "Edited from a colorized image", "Edited from a blurred image", "Edited from an image from Find Objects" |
| Card `data-action="edit"` | Icon button "Edit image" on each Image, Image Enlarge, Cut Out, Colorize, Blur Background, Find Objects and Erase card, as the large view's Edit; `hidden` while the large view's Edit would be disabled |
| Card text | "Edited: <instruction>" for an edited image; the gallery stays one list, "Recent images" |
| Reuse settings | Of an edited image: the instruction, "Leave out of the image", Steps, Guidance and the seed as Fixed, the same model, and the same original: its source output while that is kept, else the copy kept with the edit (`input_url`, uploaded again when Edit is pressed); the drop area shows "Reading the image…" meanwhile, and a newer choice wins over a late reply. Of a new image: as above, and a chosen image is removed |
| Delete | "Delete this edited image?", '"<instruction>" and the copy of its original kept with it are deleted from the server.' |

### Start from an image (Stable Diffusion)

The same drop area makes a new image from the chosen one (`data-mode`
`start`, `POST /api/image` with `strength`). The form stays that of a new
image, without "Number of images" and "High res fix"; the button stays
"Generate". The words of an edit are not used.

| Element | Shows / sends |
| --- | --- |
| `#image-choice-size` | "640 × 480 → 512 × 768": the chosen size, drawn again when the size changes |
| `#image-strength-box`, `#image-strength`, `#image-strength-value` | Below the description: the slider "How much to change", 5 to 100 % in steps of 5, starting at the model's default (60%), and "Low keeps the picture. High follows the description." (`#image-strength-help`) |
| `#image-size` | Under the sizes: "The image is cropped to the chosen shape." |
| `#image-submit-reason` | 'Raise Steps or "How much to change": 10 steps at 5% leaves no step to run.' |
| `#image-progress-text` | "Reading the image", then "Step 3 of 15": the steps that run, 25 at 60% |
| `#image-result-detail`, the card | "Started from photo.jpg · 60% changed · 512 × 768 · 25 steps · …" ("Started from an earlier image", "… an enlarged image", "… a cut-out", "… a colorized image", "… a blurred image", "… an image from Find Objects", "… an image with an erased part"); the card shows the description alone |
| Reuse settings | As for a new image, with the slider and the same picture, found as for an edit; "High res fix" off |
| Delete | "Delete this image?", with the sentence of an edit about the copy of the original |

### Change only a part (Stable Diffusion)

Offered in `start` mode while the model has `limits.start_image.mask`. The user
marks the part to make again; the rest of the picture stays.

| Element | Shows / sends |
| --- | --- |
| `#image-mask-mark` | "Change only a part" beside the other actions of the chosen picture, once it was read and is not refused; opens the dialog. `hidden` while the picture has a marking |
| `#image-mask-note`, `#image-mask-edit`, `#image-mask-remove` | "Only the marked part changes." with "Edit" and "Remove". Another, cropped or smaller picture has no marking; another size keeps it |
| `#image-karras` | Off and disabled with a marking; the hint adds "It is off while only the marked part changes." |
| `#image-send-status` | "Sending the image…", then "Sending the marking…"; Generate and the picture's buttons wait for both |
| `#image-result-detail` | "Started from photo.jpg · 60% changed in the marked part · …" |
| Reuse settings | The marking and the cropped copy of the picture it was made on. When one of them cannot be loaded, Generate waits with "The image and the marking of this result could not be loaded; choose the image and mark the part again." |
| `#mask-dialog` | "Change only a part" (the whole window on a phone; a press beside it does not close it). "Paint over what should change." and the keys (the keys not on a touch screen) |
| `#mask-brush`, `#mask-unmark`, `#mask-size`, `#mask-undo`, `#mask-clear`, `#mask-invert` | "Brush" / "Unmark"; "Brush size" with "72 pixels" of the picture, 1 to 50% of its long side; "Undo" (the last 50 steps), "Clear", "Invert". Undo and Clear are disabled while they would do nothing |
| `#mask-canvas`, `#mask-cursor` | The picture with the marking over it in see-through magenta, and the brush as a ring. Arrow keys move the brush by a quarter of its size (Shift: 1 pixel), Space paints, also along the way while it is held, `[` and `]` change the size, Ctrl+Z undoes. `#mask-spoken` (`role="status"`) says each change: "Painted. 12% of the image is marked." |
| `#mask-cut-note` | "The dark part is cut off to fit the chosen size." while the centred crop darkens a part |
| `#mask-state`, `#mask-submit`, `#mask-reason` | "12% of the image is marked." (of the bright part). "Use the marking" waits with "Mark what to change first." or "Mark something in the bright part; the dark part of the image is cut off." |

## Image Enlarge (`#screen-enlarge`)

Choose an image and press Enlarge. The screen title says "Image Enlarge".
The Home tile and the navigation link say "Enlarge".

| Element | Shows / sends |
| --- | --- |
| `#enlarge-drop` | The drop area, `data-state` `empty` / `chosen`. `empty`: "Drop an image here, or paste one. Choose up to 20 to enlarge them one after another." and `#enlarge-choose` "Choose an image" (opens the hidden `#enlarge-file`, `accept="image/*"`, `multiple`). A file dropped anywhere on the screen, or pasted (Ctrl+V) while it shows, is chosen too; while a file is dragged over the screen the area has `data-drop-over="true"` (primary border). `chosen`: a preview `#enlarge-choice-image` (at most 1024 px on a side, drawn in the page), the name `#enlarge-choice-name`, `#enlarge-choice-size` "640 × 480 → 1280 × 960" ("Reading the image…" while the browser opens it) and the text button `#enlarge-choose-other` "Choose another image". After a choice by a Choose button the focus goes to Enlarge (to "Choose another image" when Enlarge is disabled) and "photo.jpg: 640 × 480 pixels, enlarged to 1280 × 960." (or the refusal) is announced |
| `#enlarge-several`, `#enlarge-several-heading`, `#enlarge-several-clear`, `#enlarge-several-list` | 2 to 20 images chosen at once; the drop area then shows its empty state. "11 images", "Clear list" and one row per file: its name ("Image 3" without a usable one) and "Reading the image…", then "640 × 480 → 1280 × 960", or the refusal sentence in the danger colour. "11 images chosen. 2 cannot be used." is announced. One image clears the list. A result sent here leaves it: the job of the result starts beside it, or without the model `#enlarge-several-refusal` says why the result was not added |
| `#enlarge-several-refusal` | `role="alert"`: "Choose up to 20 images at once. You chose 34." (the earlier choice stays); "Wait until the images have been sent, or press Stop."; "Wait until the image has been sent."; "This image was not added, because 5 images are already chosen. Clear the list first." |
| `#enlarge-choice-notice` | `role="alert"`, under the size line, on every screen with a picture choice (`#<prefix>-choice-notice`): "The browser could not write the changed picture, so the picture stays as it was." after a crop, a turn or "Use it at…" that failed; the picture is chosen as before. It goes at the next choice or change of the picture |
| `#enlarge-send-status` | `role="status"`: "Preparing the image…" while the page converts it to PNG, "Sending the image…" during `POST /api/uploads`; empty otherwise |
| `#enlarge-submit`, `#enlarge-stop`, `#enlarge-submit-reason` | "Enlarge" / "Stop"; with a list "Enlarge 9 images", the ones that can be used. Reasons: "Choose an image first."; with a list "Wait until the images have been read." or "None of these images can be used. Choose other images."; "This browser cannot open "x.heic" as an image. Choose a PNG or JPEG image."; over the limits of `GET /api/checkpoints/<id>` (before any upload): "This image is 4100 × 8 pixels; a side may be at most 4,096 pixels. Choose a smaller image, or make this one smaller first.", "This image is 3000 × 2000 pixels, more than the 4,194,304 pixels (2048 × 2048) Image Enlarge takes. ...", "This file is larger than 32 MB; Image Enlarge takes files up to that size. Choose a smaller image, for example one saved as JPEG."; while `unusable` the server's sentence |
| `#enlarge-progress`, `#enlarge-loading-name`, `#enlarge-phase-log`, `#enlarge-phase-details` | Loading, as the other task screens |
| `#enlarge-progress-text`, `#enlarge-progress-eta`, `#enlarge-progress-bar` | The job's detail: "Reading the image", "Enlarging part 12 of 48", "Saving the image" (the live region); "Starts after Image · cat (about 40 s left)" while it waits in the queue; elapsed time and ETA (not live); fraction |
| `#enlarge-error`, `#enlarge-error-title`, `#enlarge-error-text` | "The image was not enlarged." and the server's sentence (an upload or request refusal, a failed job, lost contact); "Image Enlarge cannot run." while `unusable` |
| `#enlarge-result-empty` | "Your enlarged image appears here." while there is no result |
| `#enlarge-compare` | The result `#enlarge-result-image` (`width`, `height` from `info`, `alt` "Enlarged: <name>") with the input `#enlarge-input-image` (`input_url`, `aria-hidden`) over it at the same displayed size (plain browser scaling), cut at `--compare-wipe`; `data-compare="off"` without `input_url` |
| `#enlarge-compare-control`, `#enlarge-compare-range` | "Compare with the original", the ends "Original" and "Enlarged", a range 0 to 100 (start 50) that moves the cut; `aria-valuetext` "20% original, 80% enlarged". Mouse, touch and keyboard through the range input. `hidden` without `input_url` |
| `#enlarge-result-name`, `#enlarge-result-detail` | The file name (an output of Image: "From the Image screen"; enlarged again: "Enlarged again"); "640 × 480 → 1280 × 960 · took 2 s" ("took under 1 s") |
| `#enlarge-edit`, `#enlarge-edit-reason` | "Edit": puts the result in the Image screen's drop area (`{"output": {"kind": "upscale", "id"}}`), see "Image edit" |
| `#enlarge-download`, `#enlarge-save-jpeg`, `#enlarge-actual-size`, `#enlarge-again`, `#enlarge-cutout`, `#enlarge-delete` | "Save image" (file name "<name>-enlarged.png", else "enlarged-<id>.png"), "Save as JPEG", "Actual size", "Enlarge again" (`{"output": {"kind": "upscale", "id"}}`; disabled with the pixel sentence in `#enlarge-again-reason` when the result is above the limits), "Cut out" (see "Actions on a picture result"), "Delete" (asks: "Delete this enlarged image?", 'The enlarged image of "photo.jpg" and the copy of its original kept with it are deleted from the server.') |
| `#enlarge-recent`, `#enlarge-gallery` | "Recent enlarged images": cards, newest first |
| `#enlarge-recent-note`, `#enlarge-recent-more` | "The server holds up to 200 enlarged images and deletes the oldest automatically. Enlarged images marked Keep stay (3 of at most 100)." and Show more |

Card (`tpl-picture-card`, shared with Cut Out, Colorize, Blur Background, Find Objects and Erase): `data-action="open"` (shows it large with the
comparison), `data-field="thumbnail"`, `name`, `size` ("1280 × 960"),
`data-action="again"` ("Enlarge again" in `data-field="again-label"`; hidden when the result is above the limits),
`data-action="cutout"` (icon button "Cut out background"; the card's `data-action="enlarge"` is removed here),
`data-action="edit"` ("Edit image", see "Image edit"), `download`, `delete`. Announcements: "The enlarged image is ready.",
"Stopped.", "Image deleted.", the failure title and sentence. The browser
sends upright PNG and JPEG files directly. It draws other pictures it can
open (WebP, GIF, AVIF, BMP, ...) into a canvas and sends them as PNG. The
focus goes to "Save image" after the result, to Stop after Enlarge, "Enlarge
again", and the "Enlarge" of Image, Cut Out, Colorize, Blur Background, Find Objects and Erase (to the screen's heading when
the result only went into the drop area, see "Actions on a picture result"). A choice by drop or paste does not
move the focus; one by a Choose button does (see `#enlarge-drop`). While the
chosen file is being sent, a new choice is ignored and both Choose buttons
wait with "Wait until the image has been sent." (`#enlarge-choose-reason`).
If a PNG or JPEG needs rotation or mirroring, or the first 64 KiB leave its
orientation uncertain, the browser sends a PNG that matches the preview.
Several images: "Image 3 of 11 · Enlarging part 12 of 48", or "Image 4 of 11 ·
Sending the image" while none runs. Each result goes to the recent list at once. The end
says "11 enlarged images are ready." and shows the last one, or the error area says "9 of
11 enlarged images were made." and '"bad.jpg": <its sentence> Also not made: "b.jpg".' Stop
keeps the results made, and the other images are in the list again, ready to start. An image
refused during the run stays there with its sentence.
Cards show the input picture (`input_url`, a quarter of the
pixels); the large view shows the result. While Image Enlarge is `unusable`,
the "Enlarge" of a large view (`#image-enlarge`, reason in
`#image-enlarge-reason`; `#cutout-enlarge`, `#cutout-enlarge-reason`) is
disabled with the same sentence and each card's "Enlarge" is hidden.
A Models row of an unusable entry is not "On the server", and the
"Download size" filter leaves models that are part of the program in the list.

### Video mode (`#enlarge/video`, `#screen-enlarge-video`)

Under the heading a switch of two links, "Picture" (`#enlarge-mode-picture`,
`#enlarge`) and "Video" (`#enlarge-mode-video`, `#enlarge/video`), the shown
one filled (`aria-current="page"`). No new navigation link and no new Home
tile: the Home tile's text says "Make an image or a video twice as wide and
twice as tall." The picture mode is the screen above, unchanged
(`#screen-enlarge` is now the part inside `#enlarge-screen`).

| Element | Shows / sends |
| --- | --- |
| `#enlarge-video-drop` | `empty`: "Drop an MP4 or MOV video here." and "Choose a video" (`#enlarge-video-file`, `accept` MP4, M4V, MOV). The file is sent at once (`POST /api/uploads/video`): "Sending the video…" in `#enlarge-video-choice-size`, then the server's facts "256 × 144 · 0:01 · 24 frames at 24 frames a second · with sound · becomes 512 × 288", or the server's refusal as the reason of Enlarge video (not a video, damaged, no fixed frame rate, too large, too long, too many frames, each with its limit) |
| `#enlarge-video-cancel-send` | "Cancel sending", shown while the video is being sent: stops it and clears the choice ("Sending stopped."). A new choice also stops the one being sent; a replaced or left video is deleted on the server |
| `#enlarge-video-part` | "How much of the video", shown once the video's facts are known: "Whole video" (chosen first for each new video) or "Part", which shows "From (seconds)" and "To (seconds)" (first 0 and the video's length; empty: its start or end). Reasons of Enlarge video: "To (seconds) of the part must be a number from 0 to 16, or empty for the video's end.", "The part must hold at least one frame. Choose a To time later than From." |
| `#enlarge-video-time-note` | Before Start: "A video takes long: each of its 24 frames is enlarged as one picture of 256 × 144, so it takes about 24 times as long as Image Enlarge takes for one such picture." (no invented time); for a part "each of the part's 24 frames", for one frame "The one frame of the part is enlarged …"; hidden while the part is refused |
| `#enlarge-video-submit`, `#enlarge-video-stop`, `#enlarge-video-stop-note`, `#enlarge-video-submit-reason` | "Enlarge video" / "Stop" with "Stop ends the enlarging; nothing of this video is kept." under it. Reasons: "Choose a video first.", "Wait until the video has been sent.", the refusal of the file, "This file is larger than 512 MB. Choose a shorter video, or cut this one first." (before sending), the model's sentence while `unusable` |
| `#enlarge-video-choose-reason` | `ffmpeg.video_unavailable_text` while ffmpeg, its H.264 encoder or ffprobe is missing (both Choose buttons disabled; drops ignored) |
| `#enlarge-video-progress-text`, `-eta`, `-bar` | "Reading the video", "Frame 12 of 72", "Finishing the video"; elapsed time and ETA (frames only); after Stop "Stopping… nothing of this video is kept." |
| `#enlarge-video-error` | "The video was not enlarged." and the server's sentence; "Video Enlarge cannot run." while `unusable` |
| `#enlarge-video-result-body`, `#enlarge-video-player` | `<video controls>` of the result (poster: its first enlarged frame), the name, "512 × 288 from 256 × 144 · 0:01 · 24 frames at 24 frames a second · sound kept · took 1 min 37 s (4.1 s a frame)"; a part adds "part 0:02.5 to 0:07" after its length |
| `#enlarge-video-download`, `#enlarge-video-delete` | "Save video" ("clip-enlarged.mp4", else "enlarged-video-<id>.mp4"), "Delete" ("Delete this enlarged video?") |
| `#enlarge-video-recent`, `#enlarge-video-gallery` | "Recent enlarged videos": `tpl-video-card` (poster, name, "512 × 288 · 0:01", Save, Delete); "The server holds up to 200 enlarged videos and deletes the oldest automatically. Enlarged videos marked Keep stay (3 of at most 100). The videos you choose are not kept." |

Focus and announcements as the picture mode ("The enlarged video is ready.",
"Video deleted."); after the result the focus goes to the player. The frame
text is not a live region: "Enlarging the video: Frame 1 of 72." is read at
the first frame, then the frame text at most once a minute.

## Transcribe (`#screen-transcribe`)

One screen like Image Enlarge, with a language and a model choice: choose a
sound file or record one, press Transcribe, read the text. The server part is
`POST /api/uploads/audio` and `POST /api/transcribe`
([`docs/API.md`](docs/API.md#transcribe)). The screen title and the Home tile
say "Transcribe" (tile text "Turn speech into text."). The navigation link
says "Text" with a microphone icon.

| Element | Shows / sends |
| --- | --- |
| `#transcribe-checkpoint-panel` | The checkpoint panel; missing title "Transcribe needs a model", link "Choose another transcription model" |
| `#transcribe-drop` | The drop area of the file choice (`data-state` `empty` / `chosen`, classes `file-choice-*`), labelled "Sound file". `empty`: "Drop a sound file here. Choose up to 20 to transcribe them one after another." and `#transcribe-choose` "Choose a sound file" (opens the hidden `#transcribe-file`, `accept` audio and video files, `multiple`). A file dropped anywhere on the screen is chosen too; there is no paste. `chosen`: the name `#transcribe-choice-name`, the length `#transcribe-choice-size` ("3:12", rounded up as in the refusal; "Reading the sound…" while the browser decodes it, resamples it to 16 kHz and averages its channels) and the text button `#transcribe-choose-other` "Choose another sound file". After a choice by a Choose button the focus goes to Transcribe (to "Choose another sound file" when Transcribe is disabled) and "interview.m4a: 3 min 12 s of sound." (for a sound over the limit followed by "Sent as 13 sections of at most 10:00."; or the refusal) is announced. While the sound is sent both Choose buttons wait with "Wait until the sound has been sent." (`#transcribe-choose-reason`) |
| `#transcribe-several` | As `#enlarge-several`, for 2 to 20 sound files; `#transcribe-part` and the player are `hidden`. A row shows "Reading the sound file…", then "3:12", over the limit "12:05 · about 2 sections", or the refusal. One file or a finished recording clears the list. While the chosen recording is unsaved, several files first ask "Replace the unsaved recording?" too |
| `#transcribe-several-refusal` | `role="alert"`: "Choose up to 20 sound files at once. You chose 21." (the earlier choice stays); "Wait until the sound files have been sent, or press Stop."; "Wait until the sound has been sent." Record gets the last two as well |
| `#transcribe-player` | Plays the chosen sound: `#transcribe-play` "Play" / "Pause" (waits while a recording runs), the slider `#transcribe-seek` "Position" (an arrow key moves it 1 s) and `#transcribe-play-time` "0:12 / 3:12"; back at 0:00 at the end. `hidden` while the sound is read and for a refused one that was not kept (unreadable, too long, too large). Another choice, Record and leaving the screen stop it at 0:00 |
| `#transcribe-record-save` | "Save recording", only while the chosen file is the last recording, also a refused one: the browser saves the recorded file under its name; "Recording saved." is announced |
| `#transcribe-record`, `#transcribe-record-other` | "Record", beside each Choose button; waits like them while the sound is sent. The recording becomes the chosen file, named "Recording 2026-12-23 14.05.webm". While the chosen recording is unsaved, Record and another chosen or dropped file first ask "Replace the unsaved recording?" (Replace / Keep). After Replace, a refused sound (also a recording) gives way to the unsaved recording, which is chosen again |
| `#transcribe-record-panel` | In place of Record while the browser asks ("Allow the microphone when the browser asks.") and while it records ("Recording 0:12", `#transcribe-record-text`): `#transcribe-record-stop` "Stop recording" (only while it records) and `#transcribe-record-cancel` "Cancel" (keeps the earlier choice; from 5 seconds on it first asks "Discard this recording?", Discard / Keep recording, while the recording continues; a recording that ends during the question is kept). Meanwhile the Choose buttons and drops wait and Transcribe says "Stop the recording first.". Leaving the screen stops the recording and keeps it. Closing or reloading the page while a recording is unsaved, or while the sound replacing it is read, makes the browser ask |
| `#transcribe-record-note` | Why there is no recording, or why it ended by itself; also announced; `hidden` again at the next Record or chosen file. "The browser allows recording only over HTTPS or at http://127.0.0.1 on the server's own computer."; "This browser cannot record sound."; "Choose a transcription model first."; "The browser did not allow the microphone. Allow it in the site settings, then try again."; "No microphone was found. Connect one, then try again."; "The microphone could not be used. Another program may be using it."; "The recording reached the longest length and was stopped." (2 seconds before `limits.seconds_max`); "The microphone stopped. The recording holds the sound up to then."; after a refused sound gave way to the unsaved recording "notes.wav: This sound file cannot be read by this browser. Choose another file. Your recording was kept." |
| `#transcribe-reuse-note` | After Reuse settings while no file is chosen: "The sound itself is not kept: choose the sound file again." (before it "The model of this text is not on the server; the model was left as it is." when that is so); also announced; `hidden` again at the next choice or Transcribe |
| `#transcribe-send-status` | `role="status"`: "Preparing the sound…" while the page builds the WAV of the sound it decoded at the choice, "Sending the sound…" during `POST /api/uploads/audio`; empty otherwise |
| `#transcribe-part` | "How much of the recording": "Whole recording" (`#transcribe-part-whole`) or "Part" (`#transcribe-part-range`); `hidden` until the sound and the model's limits are known. Whole is chosen for a new sound; above `limits.seconds_max` `#transcribe-part-note` says "Sent as 13 sections of at most 10:00.", and Part starts as 0:00 to 10:00. Part shows "From" (`#transcribe-part-start`) and "To" (`#transcribe-part-end`), which take "90", "1:30", "1:02:03" and a decimal part; empty is the start or the end. "Use player position" under each (`#transcribe-part-start-player`, `#transcribe-part-end-player`) fills in the player's position to a tenth of a second. Another sound resets it; it waits while the sound is sent |
| `#transcribe-language` | "Language": "Detect" first (the default, sends no `language`), then the model's `limits.languages` by name ("Afrikaans", "Albanian", ...); hint `#transcribe-language-hint` "The language spoken in the sound. Detect picks it from at most the first 30 seconds." |
| `#transcribe-task` | "Text in": "The spoken language" (`#transcribe-task-transcribe`, the default) or "English (translated)" (`#transcribe-task-translate`); hint `#transcribe-task-hint` "A small model may leave out or mistranslate words; a larger one translates better." `hidden` for an English-only model, which gets no `task`; the choice is kept |
| `#transcribe-checkpoint-choice`, `#transcribe-checkpoint-select` | The model choice ("Model: Whisper Base" with one model on disk), "More models" to `#checkpoints/transcribe` |
| `#transcribe-memory-warning`, `#transcribe-swap-note` | As on the other screens ("... Transcribe first replaces it with Whisper Base, ...") |
| `#transcribe-submit`, `#transcribe-stop`, `#transcribe-submit-reason` | "Transcribe" / "Stop"; with a list "Transcribe 3 sound files", the ones that can be used. Reasons: "Choose a sound file first."; with a list "Wait until the sound files have been read.", "None of these sound files can be used. Choose other sound files." or "These sound files give about 132 texts; this program makes at most 100 at once. Choose fewer files."; "Wait until the sound has been read."; "This sound file cannot be read by this browser. Choose another file."; above 1 GB, before the file is read: "This file is larger than 1.0 GB; this program takes recordings up to 2:00:00. Choose a shorter recording, or save only its sound."; over 2 hours: "This recording is 2:00:01 long; this program takes at most 2:00:00. Choose a shorter recording, or cut this one first." (the length rounded up, so it never reads as the limit); for a part: "From must be a time such as 90, 1:30 or 1:02:03, or empty for the recording's start." (To: "... the recording's end."), "From must be before the end of the recording (12:00).", "To is past the end of the recording (12:00).", "Choose a To time later than From.", "The part must be at least a tenth of a second long.", "The part is 10:01 long; this program takes at most 10:00 at a time. Choose a shorter part."; under a tenth of a second the server's "This sound file holds no sound, or less than a tenth of a second. Choose another file." |
| `#transcribe-progress`, `#transcribe-loading-name`, `#transcribe-phase-log`, `#transcribe-phase-details` | Loading, as the other task screens |
| `#transcribe-progress-text`, `#transcribe-progress-eta`, `#transcribe-progress-bar` | The job's detail: "Reading the sound", "Part 2 of 7", "Saving the text" (the live region), for a recording sent in sections after "Section 3 of 13 · ", for a list after "Text 3 of 9 · " (the total grows when a file is cut into sections); "Sending the sound" while none runs; "Starts after Image · cat (about 40 s left)" while it waits; elapsed time and ETA (not live); fraction |
| `#transcribe-error`, `#transcribe-error-title`, `#transcribe-error-text` | "The sound was not transcribed." and the server's sentence (an upload or request refusal, a failed job, lost contact, a restarted program). After sections: "12 of 13 texts were made." and the failed ones by name; after a reload that lost some "The page was reloaded before 5 sections were sent. Choose the recording again and transcribe the missing part.", for a list 'The page was reloaded before these sounds were sent: "b.wav", "c.wav". Choose their files again.' A file that would take the run over 100 texts: "This recording gives 13 texts, more than fit in one run of at most 100. Press Transcribe again for the files left in the list." |
| `#transcribe-missing` | After a recording sent in sections, while some of them have a text and others have none (failed, stopped, deleted): "No text for 10:00 to 20:00, 40:00 to 50:00." (`#transcribe-missing-text`) and `#transcribe-missing-send` "Transcribe the 3 missing sections" / "Transcribe the missing section", which sends only those, with the language and "Text in" of the first run. `hidden` during a run, after another sound is chosen and after a reload. Disabled while it sends, and in `#transcribe-missing-reason`: "This recording was started with Whisper Base. Choose that model to add its missing sections." or "Stop the recording first." When another page has made them meanwhile, "Every section has its text now." is announced. In `#transcribe-error`: "The texts of this recording could not be read. Try again." or "The texts of this recording are no longer on the server. Press Transcribe to send the whole recording again." |
| `#transcribe-result-empty` | "Your text appears here." while there is no text |
| `#transcribe-result-body` | The text shown: `#transcribe-result-name` (the file name, "Sound file" without one); `#transcribe-result-text`, a focusable region "Transcribed text" whose text can be selected (the whole `.txt` file; "Reading the text…" meanwhile; "No speech was found in this sound." in italics when the file is empty); `#transcribe-result-detail` "English, detected · 3:12 · Whisper Base · took 1 min 2 s" (", detected" only when the model chose the language; for a translation "Portuguese, detected, translated to English · ..."); `#transcribe-result-note`, `hidden` without a sentence, else joined by a space: "Part of the speech may be missing from this text." (`info.cut_part_count` above 0), "1 part without speech was left out." or "3 parts without speech were left out." (`info.left_out_part_count`), "Text that repeated many times is shown once." (`info.repeated_part_count` above 0); `#transcribe-result-part-note` "Times in the saved subtitles count from the start of the part." for a part with subtitles |
| `#transcribe-times` | "Show times" / "Show text" (`#transcribe-times-label`): the result area holds the subtitles, one line per cue (`.transcript-cue`: "0:12" and its text; "Reading the times…" meanwhile; for a part the times are those of the whole recording), or the text; the choice stays for the next results. While the sound this page sent for the text is still chosen and no recording runs, each line is a button "Play from 0:12" that plays the sound from its time, also when the player was paused; Pause is in `#transcribe-player`. Otherwise, also after a reload or when the same file is chosen again, the lines are plain. `hidden` for a text without subtitles, which shows its text |
| `#transcribe-times-error` | `role="alert"`: "The times could not be read. Press Show times to try again.", and the text shows again; or, when the browser refuses to play, "The sound could not be played. Press the line again." |
| `#transcribe-correct` | "Correct text": opens the dialog below. `hidden` for a text without subtitles |
| `#transcribe-subtitles` | "Save subtitles" (`#transcribe-save-subtitles`), a menu: `#transcribe-save-srt` "SRT (most players)" and `#transcribe-save-vtt` "VTT (web pages)", named as "Save text" with `.srt` / `.vtt` ("interview.srt", "interview (English).srt"). `hidden` for a text without subtitles |
| `#transcribe-add-to-video` | "Add to a video…": opens [Add subtitles to a video](#add-subtitles-to-a-video-screen-subtitle-video) with this text. `hidden` for a text without subtitles |
| `#transcribe-keep-note` | "The corrections were saved, but this transcript is not protected: too few of the 100 places for kept transcripts are free. Turn off Keep on others, then press Keep here." (the number is the server's `kept_by_user_max`), also announced, until Keep is on, the original text is back or another text is opened |
| `#transcribe-whole` | "Save whole recording" (`#transcribe-save-whole`), only for a text of a recording sent in sections: a menu "Text", "SRT (most players)", "VTT (web pages)" that saves the texts of all sections as one file, "interview (whole).txt", translated "interview (whole, English).txt"; subtitle times count from the start of the recording. Text puts a blank line between sections. A missing section (failed, stopped, deleted, not sent) leaves "[No text: 20:00 to 29:41]" in the text and a gap in the subtitles |
| `#transcribe-whole-note`, `#transcribe-whole-error` | '"interview (whole).txt" was saved. No text for 20:00 to 29:41.', shown only when sections are missing; announced after every save. The alert: '"interview (whole).srt" was not saved. ' and "The texts of this recording could not be read. Try again.", "The text of 10:00 to 20:00 has no subtitles. Save the text instead.", "The texts of this recording are no longer on the server." or "No speech was found in this recording.", followed by " No text for 20:00 to 29:41." when sections are missing |
| `#transcribe-copy`, `#transcribe-copy-reason` | "Copy text": copies the text, also while the times are shown; the label reads "Copied" for a moment and "Copied." is announced. Disabled with "Wait until the text has been read.", "There is no text to copy." or "The text could not be read." |
| `#transcribe-speak`, `#transcribe-chat` | "Speak" puts the text in Speak ([Speak](#speak-screen-speak)). "Ask in Chat" opens a new chat with the text and a blank line in the message box and the cursor at the end; nothing is sent, and unsent text of the open chat stays with that chat. When the open chat has files not yet sent, a dialog asks first: "Start a new chat?" "The files not yet sent in the open chat are removed." Start new chat / Cancel. Both buttons are disabled with the reasons of "Copy text", in `#transcribe-copy-reason` |
| `#transcribe-translate` | "Translate…": opens [Translate](#translate-screen-translate) with this text; nothing starts. `hidden` for a text without subtitles. Disabled, in `#transcribe-translate-reason`: "Translate knows English, German, French, Spanish, Italian and Dutch." While Translate works, a press shows in `#transcribe-translate-error`: "Wait until Translate has finished, or press Stop on its screen." |
| `#transcribe-download`, `#transcribe-reuse-settings`, `#transcribe-delete` | "Save text" (the `.txt` file, named "<name>.txt": "interview.m4a" gives "interview.txt", translated "interview (English).txt"; without a name "transcript-<id>.txt"), "Reuse settings" (sets the model, when it is on the server, the language and "Text in"; the sound is not kept, see `#transcribe-reuse-note`), "Delete" (asks: "Delete this text?", 'The text of "interview.m4a" is deleted from the server.') |
| `#transcribe-recent`, `#transcribe-list` | "Recent texts": rows, newest first |
| `#transcribe-recent-note`, `#transcribe-recent-more` | "The server holds up to 200 texts and deletes the oldest automatically. Texts marked Keep stay (3 of at most 100). Each section of a long recording counts as one text. The sound files are not kept." and Show more |

Row (`tpl-transcript-row`): `data-action="open"`, a button holding the file
name (`data-field="name"`), the start of the text (`preview`, the server's
`info.preview`, cut by CSS to two lines; "No speech was found in this
sound." when empty; during a search the text around a found word that the row
does not show, as in Results) and the length (`duration`, "3:12", translated "3:12 · in English"); then
`data-action="download"` ("Save text") and `delete`. Announcements: "The text
is ready.", "Stopped.", "Text deleted.", the failure title and sentence. The
focus goes to the text after the job, to Stop after Transcribe. Sections: each gives its own
text, named with its range; at the end the first one shows and "13 texts are ready." is
announced. Several files: the same, with the language, "Text in" and the model chosen at Transcribe for all;
after Stop the finished texts stay, and each file with a stopped section or not yet sent is in the list once. Formats: the
page decodes the file in the browser (`decodeAudioData`: MP3, M4A, OGG, WebM,
FLAC, WAV, whatever the browser plays), so the server receives a 16 kHz mono
16-bit WAV only.

**Correct text** (`#transcript-edit-dialog`, the whole window on a phone): "The text and the subtitles
are corrected together; the times stay. A line left empty is removed." One row per line: "Play from
0:12" / "Pause" (only while "Show times" would offer it), the time and the text, at most 500 characters.
Enter adds no line break. Save waits with "Change a line first."; "The corrections were saved." is
announced, the dialog closes and the screen shows the new text. A correction also turns Keep on, unless the user turned it off:
"The corrections were saved. This transcript is now marked Keep.", or "All sections of this recording are now marked Keep." "Restore original", only for a
corrected text, asks "Restore the original text?" (Restore / Cancel). Cancel, Escape and a change of the
screen ask "Discard your corrections?" (Discard / Keep editing) when a line was changed; closing or
reloading the page makes the browser ask. A failure shows above the buttons and keeps the typed text. When the text was
corrected somewhere else meanwhile, Save stays disabled and the sentence says to copy what to keep and open the dialog again.

## Translate (`#screen-translate`)

Type a text, choose a file, or open a text from Transcribe, press Translate, read the translation beside the original. The server part is
`POST /api/translate` ([`docs/API.md`](docs/API.md#translate)). Navigation link "Translate" after "Text"; Home tile
`#home-tile-translate` ("Translate a text between English and German, French, Spanish, Italian or Dutch."). Loading, Rename, Keep
and the model in memory are as on the other task screens.

| Element | Shows / sends |
| --- | --- |
| `#translate-checkpoint-panel` | The checkpoint panel; missing title "Translate needs a model", link "Choose another translation model" |
| `#translate-note` | "The translation is made on this computer. It can be wrong, so check it before you use it." |
| `#translate-models-note` | While no model is on disk: "Each model translates one way, to or from English. “Choose another translation model” lists the others." |
| `#translate-checkpoint-choice`, `#translate-checkpoint-select` | "Languages": the models on disk as "English to German"; "More languages" opens `#checkpoints/translate`. Hidden while the checkpoint panel shows |
| `#translate-text` | "Text"; the placeholder ends with "(Ctrl+Enter translates it)". Its `lang` is the model's source language |
| `#translate-source` | Instead of the text box, for a text of Transcribe: "Text from Transcribe", its name ("Sound file" without one), its first words, "Open this text", "The translation keeps the times of the subtitles." and "Type a text instead" (`#translate-type-text`), which brings the typed text back. A model that translates from its language is chosen; when none is on disk, the checkpoint panel offers one |
| `#translate-source` (a file) | For an SRT or VTT file: "Subtitle file", its name ("Your file" when it cannot be shown), "412 lines of subtitles", with "2 lines without text or time were left out.", its first words, "Choose the language of this file under Languages." and "Type a text instead". After a reload the typed text is back |
| `#translate-file-choose`, `#translate-file-hint` | "Choose a file…" (DOCX and DOCM up to 20 MB; SRT, VTT, TXT and MD up to 2 MB, UTF-8), or drop one on the screen: `#translate-input` gets a dashed outline. "Word, text or subtitle file. SRT and VTT keep their times.", only beside the text box. A Word, TXT or MD file fills the text box, after "Replace the text you typed?" when that has other text. Hidden while a translation runs |
| `#translate-file-error`, `#translate-file-wait` | "This file has no subtitles that can be read. Choose an SRT or VTT file.", "This file cannot be used here. Choose a Word, TXT, SRT or VTT file.", for a Word, PDF, ODT or RTF file the sentences of Chat ("Text files"), "This file is not UTF-8 text. Save it as UTF-8 text and try again.", "Choose one file at a time."; what was there stays. A drop while a translation runs: "Wait until the translation has finished, or press Stop. Then choose the file." |
| `#translate-submit`, `#translate-stop`, `#translate-submit-reason` | "Translate" / "Stop"; reasons: "Type the text to translate first.", "The text has 5,001 characters; the limit is 5,000. Shorten it."; for a text of Transcribe "This text is in German. Choose a model that translates from German.", "The text has 20,999 characters; the limit is 20,000. Transcribe a shorter part of the sound."; for a subtitle file "The subtitles have 48,210 characters; the limit is 20,000. Split the file into smaller parts.", "The subtitle at 1:23 has 612 characters; the limit is 500. Split it into shorter ones." |
| `#translate-progress-text`, `#translate-progress-eta`, `#translate-progress-bar` | "Sentence 3 of 12", the elapsed time and the time left. Not a live region: the first sentence is read out, then one at most once a minute. After Stop "Stopping… nothing of this translation is kept." |
| `#translate-error` | "The text was not translated." and the server's sentence, or "The text is no longer on the server. Open another text in Transcribe, or type a text." |
| `#translate-result-empty` | "Your translation appears here." |
| `#translate-result-original`, `#translate-result-translation` | Two focusable regions with the `lang` of their text, headed "Original · English" and "Translation · German"; side by side, on a phone one above the other. The translation takes the focus after a result |
| `#translate-result-detail` | "12 sentences · OPUS-MT English to German · took 3 s"; for a text of Transcribe or a subtitle file "interview.m4a · 12 sentences · 24 lines of subtitles · ...". `#translate-result-part-note`: "Times in the saved subtitles count from the start of the part." for a part of a recording |
| `#translate-result-note` | "2 sentences were cut because their translation became too long." ("1 sentence was cut because its translation became too long."); else, and while the text is corrected, `hidden` |
| `#translate-edit` | "Correct text": opens the dialog below |
| `#translate-copy`, `#translate-download`, `#translate-delete` | "Copy" (the translation), "Save" (`translation-<id>.txt`, or the user's name; for a text of Transcribe or a subtitle file "interview (German).txt"), "Delete" |
| `#translate-subtitles`, `#translate-add-to-video` | Only with subtitles: "Save subtitles" with the menu of Transcribe ("interview (German).srt", `.vtt`), and "Add to a video…" |
| `#translate-list` | "Recent translations": the start of the original, or the name of the text of Transcribe or the file, the start of the translation, "English to German" |

**Correct text** is the dialog of [Transcribe](#transcribe-screen-transcribe) without Play. Subtitles: the time, the original line
("–" when there is none) and the box; below 768 px the original stands above its box. A translation of an earlier version has the whole
original above the lines, with "The original lines are not available for this translation. The whole original text is above." A typed text is
one box ("Translation · German", Enter makes a line break) below its original; Save waits with "Change the text first."
Announced: "The corrections were saved.", with "This translation is now marked Keep.", and "The original translation is back." Without a place
for the Keep mark, the line under the buttons says "The correction was saved, but this result is not protected: ...".

## Sort Texts (`#screen-sort-texts`)

A chat model puts each text of a list into one of the user's categories
([`docs/API.md`](docs/API.md#sort-texts)). Navigation link "Sort" after "Translate"; Home tile
`#home-tile-sort-texts` ("Put each line of a list into one of your categories."), which has the state of Chat.
The screen state is `ready` or `generating`; without a chat model `#sort-texts-no-model` links to Models. The form starts with a link to
[Label Texts from Examples](#label-texts-from-examples-screen-label-texts).

| Element | Shows / sends |
| --- | --- |
| `#sort-texts-input`, `#sort-texts-count` | "Texts, one per line"; "340 texts", blank lines not counted |
| `#sort-texts-file-choose` | "Load a CSV, Excel or text file"; a file dropped on the screen does the same. The file takes the place of the text box: its name, for a CSV or Excel file "Column with the texts" (first the column with the longest texts) and "The first line has the column names", the first 3 texts, how many rows without a text are left out (with the other columns kept: "2 rows without a text get no answer; they stay in the saved file."), and a warning when a row has more columns than the first line. "Type texts instead" brings the text box back with its text |
| `#sort-texts-sheet` | "Sheet", only for an Excel file with two or more: its sheets, without the hidden ones, at first the first one with a text. A change takes the texts of that sheet; an empty one is refused: "The sheet "Notes" is empty. Choose another sheet." |
| `#sort-texts-paste-hint` | "Or copy cells in your spreadsheet, click outside the text box and press Ctrl+V." ("⌘V" on a Mac), also on Make a Table from Texts, Search by Meaning and Find Duplicates; hidden while the texts are from a file. The cells load as a file with the name "Pasted table". A paste into the text box stays text |
| `#sort-texts-keep-columns` | "Keep the other columns", on at first; only for a CSV or Excel file with 2 or more columns: "The saved file has every column and row of your file, in the same order. The other columns are stored on the server with the table; the model does not read them." A file that is too large is a submit reason: "This file has 80 columns; up to 50 can be kept. Turn off Keep the other columns, or remove some in the file." |
| `#sort-texts-file-error` | "This file is not UTF-8 text. Save it as CSV UTF-8 and try again." or "This file has 20,000 columns; up to 16,384 can be read. Remove some in the file."; for an Excel file "This is an old Excel file (.xls). …", "This Excel file is protected with a password. …", "… could not be read. It may be damaged. …", "This sheet has formulas without results. …" or "… is too large when unpacked. …"; the texts from before stay. While a file or sheet is read, the submit reason is "Reading the file…" |
| `#sort-texts-categories` | Rows of "Name" and "Description (optional)". "Remove" (a cross) shows from three rows on; "Add category" stops at the most the server takes |
| `#sort-texts-checkpoint-choice` | The model, the same choice as in Chat |
| `#sort-texts-careful` | "More careful": "Reads each text once per category, with the categories in another order each time. Takes about 6 times as long.", with the number of categories |
| `#sort-texts-submit`, `#sort-texts-submit-reason` | "Sort texts"; reasons: the model ("Download a chat model first."), then the texts ("Up to 500 texts can be sorted at once. This list has 812."), then the categories ("Two categories have the name …"). Nothing is cut to fit |
| `#sort-texts-progress-text`, `#sort-texts-stop` | "Loading <name>", "Text 12 of 340"; Stop keeps the finished rows: "Stopped after 40 of 340 texts." |
| `#sort-texts-rows` | Text, Category, Confidence in whole percent, rounded down. Below 50% the number is bold in the warning colour. A text the model could not read: "Too long for this model" and "–". A press on a category opens a list of the categories in its place, with "Save", "Cancel" and, once corrected, "The model's answer: Complaint" and "Restore the model's answer". Enter saves, Escape cancels, and the focus goes back to the cell; Tab reaches one cell, the arrow keys the others. A corrected category has the word "Corrected" below it and "–" as its confidence |
| `#sort-texts-action-error` | Also: "This table was changed somewhere else. It was read again; make your correction once more.", and when a correction or a name could not mark the table Keep |
| `#sort-texts-guess-note` | "These are guesses by the model. Check them before you use them. Confidence shows how clearly the model preferred one category, not how likely it is to be right." |
| `#sort-texts-unsure` | "Show only unsure rows (below 50%)" with "23 of 340"; too long rows count as unsure, corrected ones do not. A row corrected under this filter stays until the filter changes |
| `#sort-texts-saved` | "Saved tables": the user's name or "340 texts" ("40 of 340 texts" after Stop), and the date, newest first. A finished run shows its table; `#sort-texts/<id>` opens one, and `#sort-texts-link-notice` says "This table is no longer on the server." or "Wait until the running task ends, then open this table again." |
| `#sort-texts-save` | "Save CSV": always every row, with the columns Text, Category, Confidence (%), Unsure and Corrected (Yes or No); a corrected row has the user's category and no confidence; the file has the user's name, else `sorted-texts.csv`. With the other columns kept: the columns and rows of the file, then the new columns without Text; a name the file already has becomes "Category (2)" |
| `#<prefix>-save-excel` | On all twelve table screens, after "Save CSV": "Save as Excel" saves the same rows as `.xlsx`, with a bold first row that stays in view; announces "Excel file saved." A cell becomes a number when it loses nothing but zeros after the decimal mark ("1.10" becomes 1.1): "007", "+5", "12E3", a number of more than 15 digits and "1,234" with an unclear decimal mark stay texts. In the error line of the table: "Row 12, column "Notes" has more than 32,767 characters, the most an Excel cell can hold. Save CSV instead." or "This table has more rows than an Excel sheet can hold (1,048,576). Save CSV instead." |
| `#<prefix>-use-in` | On the twelve table screens, after "Save as Excel": "Use in…" ("Put this table in another screen"), a menu with Sort Texts, Label Texts, Make a Table, Search by Meaning, Predict a Column, Forecast, Find Duplicates, Match Tables, Put Tables Together, Group Rows, Find Unusual Rows, Totals of a Table and Chart from a Table, without the screen's own. An item opens its screen with the rows that "Save CSV" saves, as a file named after the table; no job starts. Cells arrive as they are in the table: "1.10" and "3,50" stay so, and no text gets the apostrophe of the CSV file. An open correction must be saved or cancelled first. In the error line of the table: "This table has no rows to use." or "Wait until the job on that screen has ended, or stop it there."; the focus then returns to "Use in…". Find Similar Photos and Find Photos by Words have no such menu |
| `#sort-texts-source-note` | Only with the other columns kept: "The saved file also has the 4 other columns of your file. Rows without a text, or after a Stop, have empty cells in the new columns." |
| `#sort-texts-reuse` | "Use these categories": puts the categories, their descriptions and "More careful" of the table into the form; the texts and the model stay. When the form has other categories: "Replace the categories in the form?" |
| `#sort-texts-rename`, `#sort-texts-keep`, `#sort-texts-delete` | As on the task screens. "Delete this table?" "The table and its texts are deleted from the server.", or "The table, its texts and the other columns of the file are deleted from the server." A failure shows in `#sort-texts-action-error` |
| `#sort-texts-keep-note` | "Saved on the server. The newest 200 tables are kept; Keep protects a table." When the server could not save the table: the reason and "Save the table as a file before you close the page." The list then says "Not saved", only Save CSV, Save as Excel and Use in… show, and the browser asks before the page closes until the table is saved as a file |
| `#sort-texts-result-heading` | The user's name, else "Sorted texts"; "Sorted texts from before" for a table that is not the newest, and when the newest run made no row |

## Label Texts from Examples (`#screen-label-texts`)

A small network learns from the rows of a CSV or Excel file that have a label, and labels the others
([`docs/API.md`](docs/API.md#label-texts-from-examples)). It needs no model from Models. Navigation link "Label" after "Sort"; Home tile
`#home-tile-label-texts`, always "Ready". The form starts with a link to Sort Texts, for a list without labels. Stop, the error and the saved tables work as in
[Sort Texts](#sort-texts-screen-sort-texts), with the prefix `label-texts`; a label cannot be corrected here, and Stop keeps nothing.

| Element | Shows / sends |
| --- | --- |
| `#label-texts-drop`, `-sheet`, `-header`, `-file-note`, `-file-error` | The file, as in [Match Two Tables](#match-two-tables-screen-match-tables); a file dropped anywhere on the screen is taken |
| `#label-texts-column` | "Column with the texts": at first the one with the most characters. "For example: …" |
| `#label-texts-label-column` | "Column with the labels": at first one with empty cells whose 2 to 50 values repeat, else the first one with such values; never a column that "Save CSV" added. A column that the user chose stays |
| `#label-texts-plan` | "Learns 3 labels from 240 rows, then labels 1,760 rows."; when no label is missing "Learns 3 labels from 240 rows. No label is missing, so nothing is filled. The result shows how well the labels can be learned." |
| `#label-texts-labels` | "Labels and their rows", up to 50, the commonest first, so that "Spam" and "spam" are noticed. A dashed frame marks a label that fewer than 5 rows have: "A label that fewer than 5 rows have is not learned. Its rows keep it." |
| `#label-texts-submit`, `-submit-reason` | "Learn and label"; the reason names the first thing the server would refuse, such as ""Topic" has 73 different labels; up to 50 can be used, the rare ones included. Choose another column with the labels." |
| `#label-texts-progress-text` | "Training round 12, at most 200"; no time left, because the training mostly ends earlier |
| `#label-texts-quality` | "Right in 91% of 36 rows it had not seen. Always answering “Delivery” would be right in 40%." When a fifth or more of these rows have a text that is also in a row it learned from: "Right in 91% of 36 rows that it was tested on. … 12 of these rows have a text that it also learned from, so this says less about new texts." When it is no better: "This did not work: the predictions are no better than always answering “Delivery”. The texts may not tell enough, or too few rows have a label.", with the figures below |
| `#label-texts-show` | Only then: "Show the labels anyway"; the rows are hidden until it is pressed |
| `#label-texts-left-out` | "Never predicted, because fewer than 5 rows have it: Other." |
| `#label-texts-guess-note` | "Labels are guesses. Check the unsure ones first.", without such rows "Labels are guesses. Check them before you use them.", without any "No label was missing, so nothing was filled." |
| `#label-texts-kind-unsure`, `-labelled`, `-yours` | "Unsure 13", "Labelled 55", "Yours 100". Labelled has every row the network labelled, the unsure ones too; unsure is a confidence below 70%. At first the first one that has rows. One without rows is disabled |
| `#label-texts-unsure-hint` | "Labels with a confidence below 70%.", and when there is such a row "At 0% no part of the text was in your examples." |
| `#label-texts-rows` | Row, Label, Confidence in whole percent, rounded down, "–" for a label of the user, and Text, at most 500 characters. An unsure confidence is bold in the warning colour |
| `#label-texts-more` | "Show more": 100 more rows, with "100 of 340 rows are shown." |
| `#label-texts-empty-note` | "3 rows have no text, so they got no label." |
| `#label-texts-save` | "Save CSV": every row and column, then "Labelled by" (`You`, `Network`, empty without a label), "Confidence (%)" (only for `Network`) and "Unsure" (`Yes` or `No`), with a number behind a name that is taken. `mails-labelled.csv` without a user's name |
| `#label-texts-fill-open`, `#label-texts-fill` | "Label another CSV or Excel file…", on a table that keeps what was learned: the file, its sheet and its two columns, "Label" and "Cancel". A file dropped on this panel goes here, and so do cells pasted while it is open. The columns are first those with the names of the shown table, else the longest texts and "Add a column". `-plan`: "Labels 27 rows. A row that has a label keeps it." or "Labels 29 rows in a new column "Topic (2)"." The panel stays after a refusal, Stop or a failure |
| `#label-texts-predictor` | On a table labelled that way: "Labelled with what was learned from mails.csv. The figures are from there too.", with a link to that table |
| `#label-texts-try-open`, `#label-texts-try` | "Try one text", on the same tables: a text box and "Label it", also Ctrl+Enter. `-reason`: "Type or paste a text." or "This text has 10,001 characters; up to 10,000 can be read. Shorten it." |
| `#label-texts-try-answer` | "Topic: **Delivery**", below a confidence of 70% "Unsure: check this label." in the warning colour, then "Confidence 93%. Next: Payment 5%, Account 1%." When what was learned is no better than always the same answer, that sentence follows. At confidence 0 only "No word of this text was in your examples." After a change: "The text has changed since this answer." |
| `#label-texts-delete` | "The table and its texts are deleted from the server. What was learned from them is deleted too."; the second sentence only when the table keeps it |

Drawing another table closes both panels.

## Make a Table from Texts (`#screen-text-table`)

A chat model fills one row of the user's columns per text
([`docs/API.md`](docs/API.md#make-a-table-from-texts)). Navigation link "Table" after "Sort"; Home tile
`#home-tile-text-table` ("Get names, prices or dates out of each text of a list."), which has the state of Chat.
The texts, the kept columns, the model, Stop, the error and the saved tables work as in [Sort Texts](#sort-texts-screen-sort-texts),
with the prefix `text-table`.

| Element | Shows / sends |
| --- | --- |
| `#text-table-columns` | Rows of a name and a type: "Text", "Number", "Yes or no", "Choice". Number adds "For amounts and counts. Use Text for ids and phone numbers.", Choice a box "Choices, one per line". "Remove" (a cross) shows from two rows on; "Add column" stops at the most the server takes |
| `#text-table-submit`, `#text-table-submit-reason` | "Make table"; reasons: the model, the texts, then the first problem of the columns ("Column 2 has no name. Type one, or remove the column.") |
| `#text-table-live` | "Rows so far": the finished rows while the job runs |
| `#text-table-rows` | Text, then the columns; numbers at the right. An empty cell is "–". A text without values has a line in the warning colour below it, until the user corrected every column: "Too long for this model", "The answer was cut off" or "No usable answer". Each cell can be corrected as in Sort Texts, in a text box or a list with "– (empty)"; a number takes a decimal point or comma: "Type a number such as 1234.5, without spaces or units." "1,234" could be 1234 or 1.234 and is not saved: "Does 1,234 mean 1234 or 1.234? Type it that way." Many columns scroll sideways inside the table |
| `#text-table-result-detail` | "340 texts · Qwen2.5 0.5B Instruct · 3 texts without an answer" |
| `#text-table-guess-note` | "These are guesses by the model. Check them. “–” means that the model found nothing for this column." |
| `#text-table-save` | "Save CSV": Text, the columns with the user's corrections, Problem and Corrected; Yes or No, an empty field for an empty cell; `table-from-texts.csv` without a user's name. With the other columns kept, as in Sort Texts |
| `#text-table-reuse` | "Use these columns", as in Sort Texts |
| `#text-table-error` | "The table was not made." or "The table was not finished." and the reason. After a restart in the middle of a run the screen shows the table the program saved, else the rows read so far as a table that only the page has |

## Search by Meaning (`#screen-search-texts`)

Ranks the texts of a list by how close their meaning is to a question ([`docs/API.md`](docs/API.md#search-by-meaning)), with a model of
task `search`. Navigation link "Search" after "Table"; Home tile `#home-tile-search-texts` ("Ask a question and find the texts
of a list that are closest in meaning. English only."). The screen state is `missing`, `downloading`, `ready` or `generating`; the
download panel is that of the other screens, and the form and the saved results stay usable below it. The texts, the file, its sheet and column,
"Keep the other columns", the error and the saved results work as in [Sort Texts](#sort-texts-screen-sort-texts), with the prefix
`search-texts` and "result" in place of "table".

| Element | Shows / sends |
| --- | --- |
| `#search-texts-question` | "Question", placeholder "What do customers say about delivery?", hint "English only. Finds texts by meaning, also with other words." Enter starts the search. It keeps its text after a run, for the next question |
| `#search-texts-list-hint` | "Each line or row is one text. Long texts are searched in parts." |
| `#search-texts-submit`, `-submit-reason` | "Search"; "Type a question first.", "The question is longer than 300 characters. Shorten it.", the reasons about the texts, "Download the model first.", "Search turns on when the download finishes." |
| `#search-texts-progress-text`, `-stop` | "Loading <name>", "Passage 120 of 900"; Stop keeps nothing |
| `#search-texts-result-detail`, `-asked` | "5 texts · reviews.csv" or "the best 100 of 340 texts"; "Question: “…”" |
| `#search-texts-rows` | The best texts, the best first: rank, the closest passage, "Score 58 · Row 4" and the filled cells of the other columns, shortened. The score is 0 to 100; a negative cosine shows 0. Above it: "A higher score means closer in meaning. The best result can still be wrong, or the list may have no answer." |
| `#search-texts-save` | "Save CSV": Rank, Score, the columns of the file (or "Text"), "Closest passage"; a new column whose name the file has becomes "Rank (2)". `reviews-search.csv`, or `search-results.csv` for typed texts, without a user's name |

## Predict a Column (`#screen-predict-column`)

A small network learns from the rows of a CSV or Excel file whose cell of one column is filled, and fills the empty ones
([`docs/API.md`](docs/API.md#predict-a-column)). It needs no model from Models. Navigation link "Predict" after "Search";
Home tile `#home-tile-predict-column`, always "Ready". Stop, the error and the saved tables work as in
[Sort Texts](#sort-texts-screen-sort-texts), with the prefix `predict-column`; a cell cannot be corrected, and Stop keeps nothing.

| Element | Shows / sends |
| --- | --- |
| `#predict-column-drop` | "Drop a CSV or Excel file here."; with a file its name, "200 rows, 6 columns" and "Choose another CSV or Excel file". `#predict-column-file-error`: "This is not a CSV or Excel file. …", "A table can have up to 50 columns. This file has 60. Remove some in the file." and the sentences of Sort Texts; the file chosen before stays. Empty columns at the end do not count. "Or copy cells in your spreadsheet and press Ctrl+V here." ("⌘V" on a Mac), also on Forecast a Column, Group Rows, Label Texts from Examples and Match Two Tables: the cells load as a file with the name "Pasted table". While a job of the screen runs, `-file-error` says "Wait until the job has ended, then paste the cells again." Ordinary lines of text and a single cell are not taken |
| `#predict-column-sheet` | "Sheet", as in Sort Texts, but at first the first one that does not have too many columns; a change reads the columns again |
| `#predict-column-header` | "The first line has the column names". `#predict-column-file-note` tells about empty rows left out, changed names ("Column 3", "Price (2)") and rows longer than the first line |
| `#predict-column-decimal` | "Decimal mark", "Point (3.5)" or "Comma (3,5)", for the whole file; only when a number has one, and never for an Excel file. The page chooses the mark that fits the file. Its note tells how a number such as 1,234 is read when the file leaves that open or the user chose the other mark: "Numbers such as 1,234 are read as 1234, not as 1.234. If this is wrong, choose the other mark." Numbers can have thousands separators: 1,234.50, 1.234,50, 1 234,50 or 1'234.50 |
| `#predict-column-columns` | Per column the name, three examples, a type and a note. Types: "Number" when every filled cell is one, "Category" up to 50 values, "Leave out" with "Too many different values", "Looks like a row number or name", "The same value in every row", "Every cell is empty" or, for the column "Predicted" of a saved CSV file, "Tells which cells were predicted before". The user can change each |
| `#predict-column-target` | "Column to predict": first the one with the most empty cells. `#predict-column-plan`: "Learns from 171 rows and fills 29 empty cells." |
| `#predict-column-submit`, `-submit-reason` | "Start"; the reason names the first thing the server would refuse |
| `#predict-column-progress-text` | "Training round 12, at most 200"; no time left, because the training mostly ends earlier |
| `#predict-column-quality` | "Right in 87% of 120 rows it had not seen. Always answering “No” would be right in 61%." or "Off by 4.2 on average in 120 rows it had not seen. Always answering 12 would be off by 6.9."; when it is no better: "This did not work: the predictions are no better than always answering “No”. The other columns may not tell enough, or there are too few rows.", with the figures below |
| `#predict-column-show` | Only then: "Show the predictions anyway"; the rows are hidden until it is pressed |
| `#predict-column-guess-note` | "Predictions are guesses. Check them before you use them." |
| `#predict-column-predictor` | On a table filled by an older predictor: a link to it, and that the figures are those of that predictor |
| `#predict-column-left-out` | "Never predicted, because fewer than 5 rows have them: …" |
| `#predict-column-rows` | At most 200 rows, the filled ones first: the row number, counted from 1 without the column names, the predicted column with the word "Predicted", the confidence of a category, the other columns |
| `#predict-column-save` | "Save CSV": every row and a column "Predicted" (Yes or No); `customers-filled.csv` without a user's name |
| `#predict-column-fill-choose`, `#predict-column-fill` | "Fill another CSV or Excel file…", on a table with its predictor: the file, its sheet (at first the first one with the columns of the predictor), its decimal mark, "Fill" and "Cancel". The columns are found by name: "This file has no column "Age". The predictor needs it under the same name." A refused file leaves the one before. Cells pasted, or a file dropped anywhere on the screen, while the panel is open go here; while a file is dragged over the screen the panel has `data-drop-over="true"` (dashed primary outline) |
| `#predict-column-try-open`, `#predict-column-try` | "Try your own values", on a table with its predictor: opens a form with one field per column the predictor reads, filled from row 1; "Fill from row" takes another. A category is a list of the values it knows, with "– (empty)" and "Another value" |
| `#predict-column-try-fields` | Under a field a note, which does not stop "Predict": "The table has numbers from 0 to 100. The answer may be wrong for 150.", "Every larger number gives the same answer.", "The predictor has not learned “green”, so this tells it nothing.", "Never empty in the rows the predictor learned from, so an empty field tells it nothing.". Only a wrong number stops it |
| `#predict-column-try-answer` | "Stayed: **Yes**", the confidence of a category, how good the predictor is and which fields have notes. When it is no better than always the same answer, that sentence comes first. After a change: "The values have changed since this answer." |
| `#predict-column-tries` | "Your tries": the newest 20, newest first, until another table is opened |
| `#predict-column-delete` | "The table is deleted from the server. Its predictor is deleted too." |

## Forecast a Column (`#screen-forecast`)

Continues the numbers of one column of a CSV or Excel file, one row per step of time
([`docs/API.md`](docs/API.md#forecast-a-column)). It needs no model from Models. Navigation link "Forecast" after "Predict";
Home tile `#home-tile-forecast`, always "Ready". The file, its sheet, its header line, its decimal mark, Stop, the error and the saved tables
work as in [Predict a Column](#predict-a-column-screen-predict-column), with the prefix `forecast`.

| Element | Shows / sends |
| --- | --- |
| `#forecast-file-error` | As in Predict a Column, but up to 1,000 columns: "A file can have up to 1,000 columns here. This file has 1,200. Remove some in the file." |
| `#forecast-target` | "Column to forecast": the number columns, first one that has no dates such as 20251101 or 2025. `#forecast-target-note`: "Not in this list, because a cell is not a number: Sales (row 7 of the file has "n/a")." |
| `#forecast-label` | "Dates or names of the rows": "None" or a column, first the first one with dates (2025-12-31, 31/12/25, 20251231, Dec 31, 2025, Dec 2025, 2025 and the like, also with a time). The new rows continue them in the same format, also from Friday to Monday in a file of working days. Without dates it is the first column of texts with a digit in every row, at least 90% of them different. `#forecast-label-note`: "The newest row is first in this file, so the rows are read from the bottom up."; "The dates are not evenly spaced, so each row counts as one step."; without dates "These are not read as dates, so the new rows are called +1, +2 and so on." |
| `#forecast-order` | "Which row is the newest?": "The last row (31. Dez. 2025)" or "The first row (1. Jan. 2025)", with the label of that row. Hidden when dates tell it. Nothing is selected at first, and the reason is "Choose which row is the newest."; with the label "None" it is the last row when every other column has only ordinary numbers or one value: texts, and numbers such as 2025, 202511 or 20251101, may be dates. Another file, sheet, header line or label column clears the answer |
| `#forecast-horizon` | "Rows to forecast", at first 12, or fewer for a short file |
| `#forecast-season` | "Repeats every … rows"; empty: found automatically, 1: no pattern |
| `#forecast-plan` | "Learns from 200 rows (2023-01-01 to 2023-07-19) and forecasts 2023-07-20 to 2023-07-31.", then the rows left out before the first number, the empty rows at the end, where the forecast starts, and the empty cells that get a straight line |
| `#forecast-submit-reason` | The first thing the server would refuse, and "The dates are not in order. Sort the file by date, oldest first." A row number is that of the file in a spreadsheet: it counts the line of the names |
| `#forecast-quality` | "Off by 4.2 on average in the last 120 rows, which it had not seen. Repeating the last value would be off by 7.9; repeating the last season, by 5.6."; when it is no better: "The network did not do better than simply repeating the last season, so this forecast repeats the last season.", with all errors below |
| `#forecast-pattern-note` | "The pattern repeats every 7 rows, found automatically." or, only after a search, "No repeating pattern was found." |
| `#forecast-chart` | The history as a solid line, broken at empty cells, the forecast as a dashed line and its range as a band; a vertical line marks where the forecast starts. It has the last 4 rows of the history for each row to forecast, at least 50 and at most 200. `#forecast-chart-note`: "The chart shows the last 200 of 5,000 rows." |
| `#forecast-rows` | The rows to forecast: date, "+1" or row number, Forecast, Lowest likely, Highest likely |
| `#forecast-range-note` | "In the last 120 rows, about 8 of 10 values were inside a range this wide. The future can differ more. Those rows also chose the method, so expect somewhat larger errors on new rows." |
| `#forecast-save` | "Save CSV": the history, then the forecast, with the columns of the table and the forecast column of the file; `sales-forecast.csv` without a user's name |

## Find Duplicates (`#screen-find-duplicates`)

Shows the rows whose texts are the same or nearly the same, and saves the list without the rows the user ticks
([`docs/API.md`](docs/API.md#find-duplicates)). It needs no model from Models. Navigation link "Duplicates" after "Forecast";
Home tile `#home-tile-find-duplicates`, always "Ready". The texts, the file, its sheet and column, "Keep the other columns", Stop, the error
and the saved tables work as in [Sort Texts](#sort-texts-screen-sort-texts), with the prefix `find-duplicates`; Stop keeps nothing.

| Element | Shows / sends |
| --- | --- |
| `#find-duplicates-match-near`, `-loose`, `-same` | "What counts as a duplicate": "Nearly the same text" at first; "Also names with a typing error", with "This also joins more texts that are really different, such as Maria Silva and Mario Silva. Numbers may differ too, so do not use it for codes."; "The same text, ignoring capitals and punctuation" |
| `#find-duplicates-submit`, `-submit-reason` | "Find duplicates"; the reasons about the texts and the file, "Comparing needs at least 2 texts." |
| `#find-duplicates-progress-text` | "Row 640 of 20,000" |
| `#find-duplicates-result-detail` | "Name · 2 groups in 340 rows · nearly the same text · customers.csv" |
| `#find-duplicates-none` | "No duplicates were found in 340 rows."; the groups, the ticks, Save CSV and Save as Excel are then hidden, "Use in…" stays |
| `#find-duplicates-rows` | A heading per group, "Group 1 · 3 rows", and its rows: a box "Remove", off at first, the text, "Row 4 · 87% alike" ("First", "Same"; a text that is only nearly the same has at most 99%) and the filled cells of the other columns, shortened. A group shows 20 rows, then "Show 200 more rows". When every row is ticked: "Every row of this group is ticked, so none of them stays in the file."; it stops nothing |
| `#find-duplicates-more` | "Show more": 100 more groups, with "100 of 340 groups are shown." |
| `#find-duplicates-tick-repeats`, `#find-duplicates-clear` | "Tick all exact repeats": every row marked "Same", also those not shown; hidden without one. "Clear all ticks" |
| `#find-duplicates-left-out`, `#find-duplicates-whole-groups` | "12 of 340 rows will be left out."; "In 1 group every row is ticked, so none of its rows stays in the file." Both are announced |
| `#find-duplicates-save` | "Save CSV": every row that is not ticked, in the order of the file; `customers-cleaned.csv`, or `texts-cleaned.csv` for typed texts, without a user's name; without "-cleaned" when no row is ticked. An empty line of the list or the CSV file is no row; a row without a text stays when the other columns are kept. Beside it "The saved file has only the texts." or "The saved file has all 5 columns of your file.", then what gets an apostrophe in the CSV file, and "The ticks count only on this screen, for saved files and Use in…: a save from Results has every row. A reload loses the ticks." Each saved table has its own ticks |

## Match Two Tables (`#screen-match-tables`)

Adds the columns of a second table to the rows of a first one, by the text in a key column of each
([`docs/API.md`](docs/API.md#match-two-tables)). It needs no model from Models. It opens from the Home tile
`#home-tile-match-tables`, always "Ready", and the navigation link "Match" after "Duplicates". Stop, the error and the saved tables work as in [Sort Texts](#sort-texts-screen-sort-texts), with the prefix `match-tables`; Stop keeps nothing.

The two files have the prefixes `match-tables-first` and `match-tables-second`:

| Element | Shows / sends |
| --- | --- |
| `-drop`, `-file-error` | "Choose a CSV or Excel file", or a file dropped on this table; then its name, "340 rows, 5 columns" and "Choose another CSV or Excel file". A file that is refused leaves the one before. Pasted cells go to an empty table, first the one last clicked or focused; when both have a file, they replace the one last clicked, focused or filled by a paste, else the second |
| `-sheet`, `-header`, `-file-note` | The sheet of an Excel file with two or more; "The first line has the column names"; the empty rows left out, the changed names and the rows that are too long, as in Predict a Column |
| `-column`, `-column-note` | "Key column": at first one whose name both tables have, else the first one; a key chosen in one table is chosen in the other one too, when it has that name and the user chose none there. "For example: Jon Smithson · Mary Evans" |

| Element | Shows / sends |
| --- | --- |
| `#match-tables-match-near`, `-loose`, `-same` | "Which keys belong together": "Nearly the same text" at first, with "Keys with different numbers are never similar here."; "Also names with a typing error", with "This also matches more names that are really different, such as Maria Silva and Mario Silva. Numbers may differ too, so do not use it for codes."; "The same text, ignoring capitals and punctuation", with "Best for codes and numbers." |
| `#match-tables-submit`, `-submit-reason` | "Match tables"; "First table: Choose a CSV or Excel file.", "Second table: The key column is empty. Choose another one.", the limits of a table and those of both together |
| `#match-tables-progress-text` | "Row 640 of 25,000" |
| `#match-tables-result-detail` | "Customer · nearly the same text · orders.csv · customers.csv" |
| `#match-tables-found` | "Of 340 rows, 300 match exactly, 25 are similar, 15 were not found.", with ", 2 have no key" when there are such rows |
| `#match-tables-repeats` | "2 rows of customers.csv have a key that is there already. The first one is used." |
| `#match-tables-kind-near`, `-none`, `-same`, `-unused` | "Similar 25", "Not found 15", "Exact 300", "Not used 12": the rows of the second table that no match uses; a rejected match does not count. At first the first one that has rows. One without rows is disabled |
| `#match-tables-rows` | The rows of that kind: the key, its row and the other filled cells, shortened; below it the same of the row of the second table, with "Same" or "87% alike" (at most 99%). A similar row has a box "Reject", off at first, which strikes the second row through. A row that is not used has only itself, with "Same key as row 2" or "No key" when that is the reason |
| `#match-tables-more` | "Show more": 100 more rows, with "100 of 340 rows are shown." |
| `#match-tables-rejected` | "3 of 25 similar rows are rejected."; announced |
| `#match-tables-save` | "Save CSV": every row and column of the first table in its order, then all columns of the second one, a name that the first one has too as "Name (2)", then "Match" (`Exact`, `Similar`, `Rejected`, `Not found`, `No key`) and "Similarity (%)" (100 for `Exact`, the number on the screen for `Similar` and `Rejected`, else empty), with a number behind a name that is taken. The cells of the second table are empty for a row that is rejected, was not found or has no key. `orders-matched.csv` without a user's name. A save from Results has every match, a reload loses the ticks, and the screen says both |
| `#match-tables-save-unused` | "Save the rows not used": every column of these rows of the second table, `customers-not-used.csv`; disabled without such a row |

## Put Tables Together (`#screen-stack-tables`)

Writes the rows of 2 to 20 tables below each other ([`docs/API.md`](docs/API.md#put-tables-together)). It needs no model from Models. Home
tile `#home-tile-stack-tables`, always "Ready"; navigation link "Together" after "Match". Stop, the error and the saved tables work as in
[Sort Texts](#sort-texts-screen-sort-texts), with the prefix `stack-tables`; Stop keeps nothing. When all columns match, the user only
chooses the files and presses "Put together".

| Element | Shows / sends |
| --- | --- |
| `#stack-tables-drop`, `-file-error` | "Choose CSV or Excel files", several at once; then "Add more files". Files dropped anywhere on the screen, pasted cells and a table of another screen are added too. "x.pdf: This is not a CSV or Excel file. …", "Up to 20 files can be put together. Not added: n20.csv." |
| `#stack-tables-files` | The files in the order of their rows: name ("sales.csv (2)" for the second one with a name), rows, columns, the sheet, buttons to move it up or down (from two files on) and to remove it, and "Options" with the sheet, "The first line has the column names" and "Decimal mark of this file" (not for Excel). The options are open when a number such as 1,234 is unclear |
| `#stack-tables-together` | Everything below, from the second file on |
| `#stack-tables-match` | "All 3 columns match.", or '"Price" is missing in b.csv.' |
| `#stack-tables-columns` | "Columns of the result", closed while all columns match: a row per column of the result with its name, a button to leave it out, and per file the column that goes there or "(missing)", with up to 3 example cells. Names match without upper and lower case and outer spaces. A column of a file goes to one place only. Choices stay when a file is added or moved; another sheet or header line takes back those of that file |
| `#stack-tables-unused` | "Columns without a place": each name with its files, "Add as new column" and "Leave out", which count for every file with that name; "Add all" and "Leave out all" for two or more. The button stays off until each has an answer |
| `#stack-tables-marks` | "Decimal marks", for a file with another mark than the result (that of the first file whose numbers show one): 'comma.csv: The decimal comma becomes a point in "Price". 1 cell of "Price" with a comma stays as it is: "1,5 €".' A box per column, such as 'Change "Price", for example 1.234,50 to 1234.50': on when at least 80% of its filled cells are numbers and one has a decimal mark or would be read as another number (1.234 for 1234), off for others with at least half numbers, such as codes like 12.345.678. `#stack-tables-mixed` warns about marks that stay different, such as in "1,5 €": '"Price" gets both decimal marks: a comma from eu.csv, for example "1,5 €", and a point from us.csv, for example "1.50". To have one mark, correct the files or the mark in their options.' |
| `#stack-tables-dates` | "Check the dates": '"Date": day/month/year in jan.csv, month/day/year in feb.csv. The dates are not changed.', or that the page cannot tell whether a file has the same order, with an example |
| `#stack-tables-file-column`, `-name` | "Add a first column with the file name", on at first; its name, "File" or, when a column has that name, "File (2)" |
| `#stack-tables-submit`, `-submit-reason` | "Put together"; "Choose at least one more file.", 'Choose what to do with "Cost" of b.csv.', 'Two columns of the result have the name "Price". Give one of them another name.' and the limits of the server |
| `#stack-tables-found`, `-tables` | "5 rows and 4 columns from 3 files.", then a line per file: 'feb.csv: 400 rows. No "Price". 12 numbers got the decimal mark of the result.' Until a reload also the sentence of `#stack-tables-marks` |
| `#stack-tables-rows`, `-more` | 50 rows, then 50 more |
| `#stack-tables-save` | "Save CSV": every row; `jan-together.csv` after the first file, without a user's name |

## Group Rows (`#screen-group-rows`)

Puts the rows of a table into groups of similar rows and describes each group in words
([`docs/API.md`](docs/API.md#group-rows)). It needs no model from Models. Home tile `#home-tile-group-rows`, always "Ready";
navigation link "Group" after "Match". The file, its sheet, its header line, its decimal mark and the type of each column work as in
[Predict a Column](#predict-a-column-screen-predict-column); Stop, the error and the saved tables as in
[Sort Texts](#sort-texts-screen-sort-texts), with the prefix `group-rows`. Stop keeps nothing.

| Element | Shows / sends |
| --- | --- |
| `#group-rows-columns` | "Leave out columns that should not count, such as a customer number or a name." A column "Group" or "Group (2)", as "Save CSV" adds, starts as "Leave out": "May be the groups of an earlier run. If it should count, choose Category" |
| `#group-rows-groups` | "Number of groups", 2 to 12, at first 3 |
| `#group-rows-submit`, `-submit-reason` | "Make groups"; the reason names the first thing the server would refuse: "Only 2 rows are different in the columns that count, so they cannot make 3 groups. Choose fewer groups or use more columns." |
| `#group-rows-progress-text` | "Preparing the table…", "Try 3 of 8", "Describing the groups" |
| `#group-rows-result-detail` | "Age, City · customers.csv" |
| `#group-rows-found` | "340 rows in 3 groups. The groups account for 62% of the differences between the rows."; with rows without a group "336 of 340 rows in 3 groups. 4 rows have no group, because every cell that counts is empty."; with fewer groups than asked for also "You asked for 5, but too few rows are different." Below it, always, that the program makes groups also when the rows have no natural ones |
| `#group-rows-rows` | One card per group, the largest first: its name or "Group 2", "120 rows (35%)", then the columns, the one that tells the group apart most first: "Age: typically 29 (all rows: 41)" (the median), "City: Rome 75% (all rows: 35%), Oslo 20% (all rows: 40%)" (up to three values). A column that is mostly empty adds "filled in 2 of 120 rows". "Show all columns" for more than five |
| "Rename" on a card | A field in its place, at most 60 characters: Enter saves, Escape cancels, the focus returns. Empty restores "Group 2". Two groups cannot have the same name. After a change from another page: "The groups were renamed somewhere else. The names were read again; save this one once more."; the typed name stays. The first name marks the table Keep |
| `#group-rows-group`, `#group-rows-list-rows` | "Rows of the group": a group, or "No group", and its rows with every column. `#group-rows-more`: 100 more rows |
| `#group-rows-save` | "Save CSV": every row and column in the order of the file, then "Group", with a number behind it when the file has that name, with the name of the group; empty without one. `customers-groups.csv` without a user's name |

## Find Unusual Rows (`#screen-unusual-rows`)

Ranks the rows of a table by how badly their cells fit together and marks the cells that stand out
([`docs/API.md`](docs/API.md#find-unusual-rows)). It needs no model from Models. Home tile `#home-tile-unusual-rows`, always
"Ready"; navigation link "Unusual" after "Group". The form works as in [Group Rows](#group-rows-screen-group-rows), without
the number of groups; Stop, the error and the saved tables as in [Sort Texts](#sort-texts-screen-sort-texts), with the prefix
`unusual-rows`. Stop keeps nothing.

| Element | Shows / sends |
| --- | --- |
| `#unusual-rows-columns` | As in Group Rows. The columns that "Save CSV" adds start as "Leave out": "May be from an earlier run. If it should count, choose Number or Category" |
| `#unusual-rows-submit`, `-submit-reason` | "Find unusual rows"; "At least 20 rows with a filled cell in the columns that count are needed. This table has 19.", "All rows are the same in the columns that count, so none is unusual. Use more columns." |
| `#unusual-rows-progress-text` | "Preparing the table…", "Training round 12, at most 1500", "Ranking the rows" |
| `#unusual-rows-found` | "336 of 340 rows were compared. 4 rows have no score, because every cell that counts is empty. In 12 rows at least one cell stands out.", or "No cell stands out." Below it, always, that unusual does not mean wrong, that the list always has a first row, and that any of several marked cells can be the wrong one |
| `#unusual-rows-few` | With fewer than 100 rows compared: "With fewer than 100 rows, the program can miss unusual rows." |
| `#unusual-rows-show` | "Show": 10 rows (at first) or 50; hidden when 10 rows or fewer have a score |
| `#unusual-rows-rows` | The most unusual row first: "Rank", "Row", "Score", "Stands out" (the names of its marked columns, or "No single cell"), then every column. A marked cell has a frame, bold text and "expected 41" below it, and the hidden words "Stands out:". The frame does not depend on a colour, so it also shows in a contrast theme |
| `#unusual-rows-save` | "Save CSV": every row and column in the order of the file, then "Unusual rank", "Unusual score" and "Stands out" ("Total (expected 61); Price (expected 38)"), with a number behind a name that is taken; all three are empty for a row without a score. `orders-unusual.csv` without a user's name |

## Totals of a Table (`#screen-table-totals`)

Counts the rows of a table, or adds up or averages a column, for each category, day, month or year
([`docs/API.md`](docs/API.md#totals-of-a-table)). It needs no model from Models. Home tile `#home-tile-table-totals`, always
"Ready"; navigation link "Totals" after "Unusual". The file, its sheet and its header line work as in
[Predict a Column](#predict-a-column-screen-predict-column); Stop, the error and the saved tables as in
[Sort Texts](#sort-texts-screen-sort-texts), with the prefix `table-totals`. Stop keeps nothing.

| Element | Shows / sends |
| --- | --- |
| `#table-totals-column` | "Column with the categories or dates", at first the first column with dates, else with categories |
| `#table-totals-by` | "One row for each": "Value of the column", "Day", "Month", "Year". "Month" at first for dates, but not for numbers such as 20251101. A period that the dates do not give is disabled: 'The cells of "Date" are not all dates written in the same way.', 'The dates of "Date" have no day.', 'The dates of "Year" have only a year.' |
| `#table-totals-dates` | "How are the dates written?", only when the dates can be read in ways that give different periods: "03/04/2025 is 3 April 2025", "03/04/2025 is 4 March 2025"; for years "05/05/25 is in 2025". Nothing is selected at first. The answer stays for another period that it also decides |
| `#table-totals-measure` | "Show": "Number of rows", "Sum", "Average" |
| `#table-totals-value` | "Column with the numbers", with its decimal mark; a mark that the user chooses counts for this column only. Hidden for the number of rows |
| `#table-totals-submit`, `-submit-reason` | "Make totals"; "Choose how the dates are written.", 'No row with a cell in "Region" has a number in "Date". Choose another column with the numbers.' |
| `#table-totals-found` | '1,201 of 1,204 rows in 24 months. 3 rows have no date and are left out. 5 cells of "Amount" are empty. 2 cells of "Amount" are not numbers and are not counted, for example "n/a".'; only what is true |
| `#table-totals-rows` | The value or period, the sum or average ("–" without a number) and "Rows". Periods in time order, one without rows has no row; values with the largest result first. `#table-totals-more`: 100 more rows |
| `#table-totals-save` | "Save CSV": the first two columns, named as the column of the file and "Sum of Amount", "Average of Amount" or "Rows", with a number behind a name that is taken. `sales-totals.csv` without a user's name |

## Chart from a Table (`#screen-chart-table`)

Draws one to four columns of numbers of a table. The page does all of it: nothing goes to the server, no result is kept, and there
is no button to start; each choice draws the chart again. Home tile `#home-tile-chart-table`, always "Ready"; navigation link "Chart"
after "Totals". It also takes a file from Home and a table from "Use in…", at any time. The file, its sheet and its header line work as in [Totals of a Table](#totals-of-a-table-screen-table-totals), with
up to 200 columns.

| Element | Shows |
| --- | --- |
| `#chart-table-column` | "Labels", at first the first column whose texts all differ, else dates, other texts or years. An empty label shows as "Row 4", its row in the file. The last choice, "Row numbers", takes the rows of the file; it is the first suggestion when only one column has texts or numbers. Hidden for a file with one column, which has row numbers |
| `#chart-table-value-1` to `-4` | "Numbers", at first the first column of numbers, then "Second column of numbers" and so on, at first "None"; the third and fourth show when the one before is chosen. The place of a choice gives its colour, dashes and point shape, so a column keeps them when another one is taken away |
| `#chart-table-decimal` | "Decimal mark", for all chosen columns together; a mark that the user chooses stays when another column is added |
| `#chart-table-kind` | "Bars", "Horizontal bars", "Line", "Points". At first a line for dates or more than 60 rows, else bars |
| `#chart-table-title` | "Title (optional)"; without one the chart has the names of the columns, "Sales, Costs by Month", which are also the placeholder |
| `#chart-table-problem` | In place of the chart: "Bars show up to 60 rows. This table has 340. Choose Line, or add up the rows with Totals of a Table.", "Line shows up to 2,000 rows. …", '"Sales" is chosen twice. Choose another column.', 'No cell of "City" is a number. Choose another column or the other decimal mark.' |
| `#chart-table-chart` | The chart, as wide as its column. From two columns of numbers on it has a legend. Bars start at 0; those of one column have their number at the end when all numbers fit. Labels that do not fit are tilted and shortened; with more than 60 rows, and for the dates or years of a line or points, some are left out. An empty cell or a text breaks a line. The pointer, or the arrow keys, Home and End, show the whole label and the numbers of a row as they are in the file; Escape hides them |
| `#chart-table-left-out` | '3 cells are not numbers and are left out: row 4 ("n/a"), … 2 empty cells are left out.', with the rows of the file; only what is true. Below it, always, that the rows are the same distance apart |
| `#chart-table-save-png`, `#chart-table-save-svg` | "Save PNG" and "Save SVG": the chart with its title and legend as `sales-chart.png` or `.svg`, 960 pixels wide whatever the width of the page (the PNG has twice as many), in the colours of the light theme on white, also from a dark page |
| `#chart-table-save-error` | "The picture could not be made. Save the chart as SVG instead." |

## Find Photos by Words (`#screen-find-photos`)

Ranks photos by how well they fit words ([`docs/API.md`](docs/API.md#find-photos-by-words)), with a model of task `photo-search`.
Navigation link "Photos" after "Describe", group "Pictures and video"; Home tile `#home-tile-find-photos`. The screen states and the
download panel are those of [Search by Meaning](#search-by-meaning-screen-search-texts), the choice of photos is that of
[Find Similar Photos](#find-similar-photos-screen-similar-photos), and the error and the saved results work as in
[Sort Texts](#sort-texts-screen-sort-texts), with the prefix `find-photos` and "result" in place of "table".

| Element | Shows / sends |
| --- | --- |
| `#find-photos-words` | "What is in the photo?", placeholder "a dog on a beach", hint "English works best. Only the middle square of each photo is looked at." Enter starts the search. The words and the photos stay after a run, for the next question |
| `#find-photos-submit`, `-submit-reason` | "Find photos"; "Type what is in the photo first.", "The words are longer than 200 characters. Shorten them.", the reasons about the photos ("Choose at least 1 photo."), "Download the model first.", "Find photos turns on when the download finishes." Above it: "Your photos stay where they are. Small copies go to this program; those of the best matches are saved with the result." |
| `#find-photos-progress-text`, `-stop` | "Loading <name>", "Photo 120 of 500"; Stop keeps nothing |
| `#find-photos-result-detail`, `-asked` | "13 photos · Rome" or "The 50 best of 340 photos · Rome"; "Words: “…”". Below: "Something always comes first, even when no photo fits." |
| `#find-photos-rows` | A card per photo, the best first: the middle square with the rank on its corner, the name, its folder inside the chosen one, "4000 × 3000 · 3.2 MB". No score shows, because it is low also for a photo that fits |
| `#find-photos-save`, `-save-excel` | `found-photos.csv` or `.xlsx` without a user's name: Rank, File, Width, Height, Bytes, Score |

## Find Similar Photos (`#screen-similar-photos`)

Shows photos that look alike side by side, and saves a list with the ones the user ticks to drop
([`docs/API.md`](docs/API.md#find-similar-photos)). It needs no model from Models. Navigation link "Similar" after "Photos",
group "Pictures and video"; Home tile `#home-tile-similar-photos`, always "Ready". "Your photos stay in this browser. Only small
copies go to the program. This page deletes nothing. No model is needed." is above the form. Stop, the error and the saved results
work as in [Sort Texts](#sort-texts-screen-sort-texts), with the prefix `similar-photos` and "result" in place of "table"; Stop
keeps nothing.

| Element | Shows / sends |
| --- | --- |
| `#similar-photos-drop` | "Drop photos here.", "Choose photos" and "Choose a folder"; then the name of the folder or "Chosen photos", "Reading photo 120 of 500…", "340 photos", "Choose other photos" and "Choose another folder". A new choice ends the reading of the one before |
| `#similar-photos-file-error` | "3 files could not be read and are left out: a.heic, b.heic, c.jpg." (5 names, then "and 12 more"); 'Use "Choose a folder" for a folder.' after a dropped one; "This folder has no photos. Choose another one." Files of a folder that are hidden, or no pictures by their type or name, are not mentioned |
| `#similar-photos-match-same`, `-similar` | "How alike?": "Same picture" at first, "Also other sizes and other qualities of it."; "Very similar", "Also photos taken right after each other, if little moved. Some are missed. Check these with care." |
| `#similar-photos-submit`, `-submit-reason` | "Find similar photos"; "Choose photos first.", "Up to 500 photos at once. You chose 812.", "Wait until the photos have been read.", "Choose at least 2 photos." |
| `#similar-photos-progress-text` | "Photo 120 of 500" |
| `#similar-photos-result-detail` | "Rome · 12 groups · 340 photos · same picture" |
| `#similar-photos-none` | "No similar photos were found among 340 photos."; the groups, the ticks, Save CSV and Save as Excel are then hidden |
| `#similar-photos-rows` | A heading per group, "Group 1 · 3 photos", and a card per photo: a small copy, the name and its folder inside the chosen one (two lines each, the whole as a tooltip), "4000 × 3000 · 3.2 MB", "Suggested to keep" (the first one) or "97% alike" (at most 99%), and a box "Drop", off at first. The picture of a ticked one is paler. "Every photo of this group is ticked." stops nothing |
| `#similar-photos-tick-others`, `#similar-photos-clear` | "Tick all but the suggested ones" also takes the ticks off these; "Clear all ticks" |
| `#similar-photos-ticked`, `#similar-photos-whole-groups` | "4 of 12 photos are ticked to drop." (of the photos in groups); "In 1 group every photo is ticked." Both are announced |
| `#similar-photos-save`, `-save-excel` | `similar-photos.csv` or `.xlsx` without a user's name: a row per photo of a group with Group, File, Width, Height, Bytes, Alike (%), Suggested (Keep or empty) and Drop (Yes or No). A save from Results has no column Drop. "The ticks are only in the file you save on this screen; a reload loses them." Each saved result has its own ticks |

## Make an Animated GIF (`#screen-animated-gif`)

Turns 2 to 50 pictures into one GIF ([`docs/API.md`](docs/API.md#make-an-animated-gif)). It needs no model from Models. Navigation
link "GIF" after "Similar", group "Pictures and video"; Home tile `#home-tile-animated-gif`, always "Ready"; several pictures
chosen on Home open it. Progress, Stop, the error and Keep work as on the other [task screens](#screen-states-shared-by-chat-speak-music-image).

| Element | Shows / sends |
| --- | --- |
| `#animated-gif-drop` | "Drop pictures here, or paste them: 2 to 50." and "Choose pictures"; then "Reading picture 3 of 12…" or "12 pictures" and "Add pictures", which adds to the list. Pictures chosen together go in the order of their names |
| `#animated-gif-file-error` | "1 file could not be read and is left out: a.heic." (5 names, then "and 12 more"); "Up to 50 pictures. You chose 812. Choose fewer." when the list would pass 100, and none of the new ones is added |
| `#animated-gif-list` | "Order": per picture its number, a small copy, the name (two lines, the whole as a tooltip), "Move earlier", "Move later" and "Remove". The focus stays on the moved row, on its other button at an end of the list; "Picture 3 is now 2 of 8." is announced. `#animated-gif-clear` "Remove all" |
| `#animated-gif-seconds`, `#animated-gif-width` | "Time per picture" (0.1 to 10 seconds, at first 0.5); "Width" (240, 320, 480 or 640 pixels, at first 480) |
| `#animated-gif-repeat`, `#animated-gif-back` | Switches "Repeat for ever" (on at first) and "Back and forth" (off at first). The four settings are remembered |
| `#animated-gif-plan` | "The GIF will be 480 × 320 pixels and 6 s long."; for a tall first picture "It is narrower than you chose, because it can be at most 960 pixels high." |
| `#animated-gif-submit`, `-submit-reason` | "Make GIF"; "Choose at least 2 pictures.", "Up to 50 pictures. Remove 3.", "Wait until the pictures have been read.", "Time per picture must be 0.1 to 10 seconds.", "Sending the pictures…". The pictures stay after a result, so that the settings can be changed and run again |
| `#animated-gif-progress-text` | "Picture 3 of 12", "Picture 11 of 12, on the way back" |
| `#animated-gif-result-image`, `#animated-gif-motion` | The GIF; "Show still picture" shows its first picture in the same place, "Play" the GIF from its start. With reduced motion the still shows first |
| `#animated-gif-result-detail` | "480 × 320 · 12 pictures · back and forth · 11 s · plays once · 3.1 MB" |
| `#animated-gif-download`, `-delete` | "Save GIF" (`beach.gif` after the first picture `beach.jpg`; takes the focus after a result), "Delete" |
| `#animated-gif-gallery` | "Recent GIFs": cards with the still picture, the name, "480 × 320 · 12 pictures", Save, Keep and Delete |

## Add subtitles to a video (`#screen-subtitle-video`)

Puts a text of Transcribe, its translation or a translated subtitle file into its video, without a model. It is opened from Transcribe, Translate,
Activity and Results, has no navigation link or Home tile, and "Text" stays the current link. Progress, error,
Rename, Keep and the list are those of the other task screens.

| Element | Shows / sends |
| --- | --- |
| `#subtitle-video-text` | The text's name, its first words and "Open this text" |
| `#subtitle-video-no-text` | Instead of it: "Open a text in Transcribe or Translate, then press "Add to a video…"." and the links "Open Transcribe" and "Open Translate"; a deleted text adds "The text is no longer on the server." |
| `#subtitle-video-scope` | Only for a text of Transcribe from a recording sent in sections: "Whole recording" (default) or "This section (0:15 to 0:20)". `#subtitle-video-missing-note`: "No text for 20:00 to 29:41." for missing sections; one without speech is left out |
| `#subtitle-video-note` | "Choose the video this text belongs to (MP4 or MOV, up to 512 MB). Picture and sound stay as they are." |
| `#subtitle-video-drop` | The file choice of the Video modes: "640 × 360 · 0:45 · with sound" |
| `#subtitle-video-submit`, `-submit-reason` | "Add subtitles"; reasons: "Choose a text first.", "Choose a video first.", "WebM and MKV videos cannot be used here. Save the video as MP4 first.", or the server's sentence |
| `#subtitle-video-error` | "The subtitles were not added." and the server's sentence |
| `#subtitle-video-result-detail` | "640 × 360 · 0:45 · 12 lines · sound kept"; `#subtitle-video-left-out-note`: "3 lines after the end of the video were left out." |
| `#subtitle-video-result-note` | "Turn the subtitles on in your video player. Most browsers do not show them." |
| `#subtitle-video-download`, `-delete` | "Save video" ("clip-subtitled.mp4"; takes the focus after a result), "Delete" |
| `#subtitle-video-list` | "Recent videos with subtitles": name, "12 lines of subtitles", length |

## Check a Sound (`#screen-sound-check`)

Measures one sound file without a model: choose or drop a file, press Check, read
the figures. The server part is `POST /api/sound-check`
([`docs/API.md`](docs/API.md#sound-check)). Navigation link "Check" (a gauge)
after "Text"; Home tile `#home-tile-sound-check` ("See how loud a sound file is and whether
it is clipped. No download needed."). The screen starts `ready`; progress, error, Rename, Keep and the
list are those of the other task screens.

| Element | Shows / sends |
| --- | --- |
| `#sound-check-note` | "Measures how loud a sound is and shows its picture. No model is needed, and the sound is not changed." |
| `#sound-check-drop` | The file choice: "Drop a sound file here, up to 10 minutes long."; with a file its name, its length, the player `#sound-check-player` (Play or Pause, position), "Choose another sound file" and, once the sound can go, `#sound-check-set-loudness` "Set the loudness…", which opens [Set the loudness](#set-the-loudness-screen-sound-loudness) with the same file. With a sound of over 10 and at most 30 minutes, `#sound-check-cut-first` "Cut this sound…" stands beside "Choose another sound file" and opens [Cut a Sound](#cut-a-sound-screen-sound-cut) with it |
| `#sound-check-submit`, `#sound-check-submit-reason` | "Check"; reasons: "Choose a sound file first.", "Wait until the sound has been read.", or why the file cannot go: "This sound is 11:00 long; at most 10:00 can be read here. Choose a shorter sound, or cut this one first." (over 30 minutes only "Choose a shorter sound."; "about 2:00:01 long" for an estimate), "This sound has 6 channels; only one or two can be read here. Choose another file.", the sentences of Transcribe for a file the browser cannot read and for one without sound. Nothing is sent before Check |
| `#sound-check-progress-text` | "Reading the sound", "Measuring the sound" |
| `#sound-check-error` | "The sound was not checked." and the server's sentence, for a silent file "This sound is silent, so there is nothing to measure. Choose another file." |
| `#sound-check-result-detail` | "3:12 · stereo" or "3:12 · mono, measured as played on both speakers" |
| `#sound-check-result-figures` | One line each: "Loudness: −18.3 LUFS. Many streaming services play at about −14 LUFS." or "Too short or too quiet to measure the loudness."; "Highest peak: −1.2 dBTP.", above 0 with "The peaks go over full scale, so some players may distort."; "No clipping found." (for a file other than WAV or FLAC with "Clipping from before the file was compressed may not show.") or "Clipped in 12 places: the tops of the sound were cut off. Record or export it again at a lower level."; "62% of the sound lies where speech is (300 Hz to 3 kHz)."; "If you play it quietly under a voice, it may cover the voice at 0:10 to 0:24." (at most five times, then "and 3 more") or "… it leaves room for the voice." |
| `#sound-check-result-image` | The picture at full size, scrolled sideways in its frame when it is wider; its text names the figures. `#sound-check-result-picture-note` explains it |
| `#sound-check-download`, `#sound-check-delete` | "Save picture" ("song-check.png"; takes the focus after a result), "Delete" |
| `#sound-check-list` | "Recent checks": name, "−18.3 LUFS · peak −1.2 dBTP · no clipping found", length |

## Set the loudness (`#screen-sound-loudness`)

Writes one sound file again at a chosen loudness, without a model. The server part is `POST /api/sound-loudness`
([`docs/API.md`](docs/API.md#sound-loudness)). It is opened with "Set the loudness…" on Check a Sound, Cut a Sound, Reduce Background Noise and Add Echo or Room Sound, from
Activity and Results, has no navigation link or Home tile, and "Check" stays the current link. Progress, error,
Rename, Keep and the list are those of the other task screens.

| Element | Shows / sends |
| --- | --- |
| `#sound-loudness-note` | "Makes a whole sound louder or quieter and saves it as a new WAV file. No model is needed, and your file is not changed." |
| `#sound-loudness-drop` | The file choice of Check a Sound, with its player |
| `#sound-loudness-target` | "How loud": "Streaming (−14 LUFS)" (default), "Podcast (−16 LUFS)", "Broadcast (−23 LUFS)"; the choice is remembered |
| `#sound-loudness-submit`, `-submit-reason` | "Set the loudness"; the reasons of Check a Sound |
| `#sound-loudness-progress-text` | "Reading the sound", "Measuring the sound", "Writing the sound" |
| `#sound-loudness-error` | "The loudness was not set." and the server's sentence, for a silent file "This sound is silent, so its loudness cannot be set. Choose another file." |
| `#sound-loudness-result-detail` | "0:05 · stereo" |
| `#sound-loudness-result-figures` | One line each: "Loudness: −23.1 → −16.0 LUFS."; "Highest peak: −1.4 dBTP."; when the peak holds the sound back "It stays quieter than −14 LUFS: louder, its highest peak would go over −1 dBTP." |
| `#sound-loudness-result-player` | Plays the result; a new result does not play by itself. It and the player of the chosen file pause each other |
| `#sound-loudness-download`, `-save-mp3`, `-delete` | "Save WAV" ("talk-14LUFS.wav"; takes the focus after a result), "Save as MP3" as in Speak, "Delete" |
| `#sound-loudness-list` | "Recent sounds": Play, name, "−23.1 → −16.0 LUFS", length |

## Cut a Sound (`#screen-sound-cut`)

Keeps one part of a sound file, or takes one part out and joins the rest, without a model. The page cuts the sound; the
server part is `POST /api/sound-cut` ([`docs/API.md`](docs/API.md#sound-cut)). Navigation link "Cut sound" after "Check"; Home
tile `#home-tile-sound-cut` ("Keep one part of a sound file, or take one part out. No download needed."). "Cut this sound…"
on the other sound screens opens it with a sound that is too long there. Progress, error, Rename, Keep and the list are those of
the other task screens.

| Element | Shows / sends |
| --- | --- |
| `#sound-cut-note` | "Keep one part of a sound, or take one part out. No model is needed, and your file is not changed." |
| `#sound-cut-drop` | The file choice of Check a Sound, with its player, for a sound of up to 30 minutes: "Drop a sound file here, up to 30 minutes long. The result can be up to 10 minutes long." |
| `#sound-cut-part` | Shown once a sound can be cut, disabled while it is being sent. "From" and "To" (`-start`, `-end`), each with "Use player position", as in Transcribe; a new file starts with its first 10 minutes. "Keep only this part" (default) or "Remove this part and join the rest"; this choice is remembered |
| `#sound-cut-submit`, `-submit-reason` | "Cut the sound"; the reasons of Check a Sound and of From and To in Transcribe, "This keeps the whole sound. Change From or To.", "This removes the whole sound. Choose a shorter part.", "The part is 10:20 long; at most 10:00 can be saved. Choose a shorter part.", "10:50 would be left; at most 10:00 can be saved. Choose a longer part.", "Less than a tenth of a second would be left. Choose a shorter part." |
| `#sound-cut-send-status` | "Preparing the sound…", "Sending the sound…" |
| `#sound-cut-progress-text` | "Writing the sound" |
| `#sound-cut-error` | "The sound was not cut." and the server's sentence |
| `#sound-cut-result-detail` | "Kept 0:10–1:10 · 1:00 · stereo" or "Removed 0:10–0:20 · 2:50 · mono" |
| `#sound-cut-result-player` | Plays the result; a new result does not play by itself. It and the player of the chosen file pause each other |
| `#sound-cut-download`, `-save-mp3`, `-delete` | "Save WAV" ("talk-cut.wav"; takes the focus after a result), "Save as MP3" as in Speak, "Delete" |
| `#sound-cut-transcribe`, `-reduce-noise`, `-add-effect`, `-set-loudness`, `-next-error` | "Transcribe…", "Reduce Background Noise…", "Add echo or room sound…" and "Set the loudness…" open that screen with the result as its file; the messages of Reduce Background Noise |
| `#sound-cut-list` | "Recent sounds": Play, name, "Kept 0:10–1:10", length |

The new edges fade over 5 ms, so they do not click; the original start and end stay as they are. A result above full scale is
turned down to fit.

## Reduce Background Noise (`#screen-sound-noise`)

Makes the steady noise of one sound file quieter, without a model. The server part is `POST /api/sound-noise`
([`docs/API.md`](docs/API.md#sound-noise)). Navigation link "Noise" after "Cut sound"; Home tile `#home-tile-sound-noise` ("Make a
fan, hiss or hum in a recording quieter. No download needed."). Progress, error, Rename, Keep and the list are those of the
other task screens.

| Element | Shows / sends |
| --- | --- |
| `#sound-noise-note` | "For steady noise such as a fan, hiss or hum. It does not remove traffic, voices or echo. No model is needed." |
| `#sound-noise-drop` | The file choice of Check a Sound, with its player |
| `#sound-noise-strength` | "Strength": "Light (noise up to 8 dB quieter)", "Medium (up to 14 dB)" (default), "Strong (up to 22 dB; can also change the sound you keep)"; the choice is remembered |
| `#sound-noise-submit`, `-submit-reason` | "Reduce the noise"; the reasons of Check a Sound |
| `#sound-noise-progress-text` | "Listening for the noise", "Removing the noise" |
| `#sound-noise-error` | "The noise was not reduced." and the server's sentence, for a silent file "This sound is silent, so there is no noise to remove. Choose another file." |
| `#sound-noise-result-detail` | "Medium · 0:12 · stereo" |
| `#sound-noise-result-figures` | "Background noise: −41.3 → −54.8 dBFS."; "silence" in place of a level that is null; without a quiet pause it starts with "Quietest moments:" |
| `#sound-noise-warning` | A warning box above the player when the sound has no quiet pause: "This recording has no quiet pause, so parts of it may be removed too. Listen before you use it."; also spoken when the result comes |
| `#sound-noise-sides` | "Before", "After" (default): the player goes on with the other sound at the same position, playing or paused |
| `#sound-noise-before-note` | In place of the switch, after a reload and for the results of another file: "Before cannot be played for this result, because your file is not kept. To compare, reduce the noise of the file again." |
| `#sound-noise-result-player` | Play or Pause and the position; a new result does not play by itself. It and the player of the chosen file pause each other. `-play-status` "Reading the sound…"; `-play-error` "The sound could not be read. Press Play to try again." |
| `#sound-noise-download`, `-save-mp3`, `-delete` | "Save WAV" ("talk-less-noise.wav"; takes the focus after a result), "Save as MP3" as in Speak, "Delete" |
| `#sound-noise-transcribe`, `-add-effect`, `-set-loudness`, `-next-error` | "Transcribe…", "Add echo or room sound…" and "Set the loudness…" open that screen with the result as its file; "Transcribe is busy. …" with its reason, or "The sound could not be read. Try again." |
| `#sound-noise-list` | "Recent sounds": Play, name, "Medium · −41.3 → −54.8 dBFS" or "Medium · no quiet pause", length |

## Add Echo or Room Sound (`#screen-sound-effect`)

Makes one sound file sound like a room, an echo or a telephone, without a model. The server part is `POST /api/sound-effect`
([`docs/API.md`](docs/API.md#sound-effect)). Navigation link "Echo" after "Noise"; Home tile `#home-tile-sound-effect` ("Make a
sound file sound like a room, an echo or a telephone. No download needed."). "Add echo or room sound…" on Cut a Sound and Reduce
Background Noise opens it with their result. Progress, error, Rename, Keep and the list are those of the other task screens.

| Element | Shows / sends |
| --- | --- |
| `#sound-effect-note` | "A room and an echo go on after the end, so the result gets a little longer. No model is needed, and your file is not changed." |
| `#sound-effect-drop` | The file choice of Check a Sound, with its player |
| `#sound-effect-effect` | "Effect": "Room (as if recorded in a room or a hall)" (default), "Echo (the sound comes back a few times, quieter each time)", "Telephone (thin, as in a phone call)"; the choice is remembered |
| `#sound-effect-strength` | "Strength": "Light", "Medium" (default), "Strong"; the choice is remembered |
| `#sound-effect-submit`, `-submit-reason` | "Add the effect"; the reasons of Check a Sound |
| `#sound-effect-progress-text` | "Reading the sound", "Adding the effect", "Writing the sound" |
| `#sound-effect-error` | "The effect was not added." and the server's sentence, for a silent file "This sound is silent, so an effect would change nothing. Choose another file." |
| `#sound-effect-result-detail` | "Room, medium · 0:14 · stereo" |
| `#sound-effect-turned-down` | Only when it is so: "Everything was made 2.1 dB quieter, so that no peak goes over −1 dBTP."; also spoken when the result comes |
| `#sound-effect-sides`, `-result-player`, `-before-note` | As in Reduce Background Noise. The slider ends with the sound that is heard. "Before" at a position after its end starts from the beginning. The note ends "To compare, add the effect to the file again." |
| `#sound-effect-download`, `-save-mp3`, `-delete` | "Save WAV" ("talk-room.wav", "talk-echo.wav" or "talk-telephone.wav"; takes the focus after a result), "Save as MP3" as in Speak, "Delete" |
| `#sound-effect-set-loudness`, `-next-error` | "Set the loudness…" opens that screen with the result as its file, or "The sound could not be read. Try again." |
| `#sound-effect-list` | "Recent sounds": Play, name, "Room, medium", length |

## Put Music behind a Voice (`#screen-sound-mix`)

Lays quiet music under a spoken recording, without a model. The server part is `POST /api/sound-mix`
([`docs/API.md`](docs/API.md#sound-mix)). Navigation link "Mix" after "Echo"; Home tile `#home-tile-sound-mix` ("Lay quiet
music under a spoken recording. No download needed."). "Add music…" on Speak and "Put behind a voice…" on Music open it with
their clip. Progress, error, Rename, Keep and the list are those of the other task screens.

| Element | Shows / sends |
| --- | --- |
| `#sound-mix-note` | "The result is as long as the voice. Shorter music is repeated, longer music is cut. No model is needed." |
| `#sound-mix-voice-drop`, `#sound-mix-music-drop` | "Voice" and "Music": the file choice of Check a Sound, each with its player and its own drops; a file dropped beside both is ignored. Both wait until both sounds are sent; a clip that comes from Speak or Music meanwhile is taken after that |
| `#sound-mix-below` | "How loud is the music": "Clearly heard (12 dB below the voice)", "In the background (18 dB below)" (default), "Very quiet (24 dB below)"; the choice is remembered |
| `#sound-mix-submit`, `-submit-reason` | "Put music behind the voice"; "Choose the voice first.", "Choose the music first.", or the reasons of Check a Sound after "Voice: " or "Music: " |
| `#sound-mix-progress-text` | "Reading the sounds", "Measuring the sounds", "Mixing the sounds", "Writing the sound" |
| `#sound-mix-error` | "The sounds were not mixed." and the server's sentence, for example "The music is silent. Choose another file." |
| `#sound-mix-result-name`, `-result-detail` | "talk.wav with song.wav"; "3:12 · stereo" |
| `#sound-mix-result-figures` | One line each: "The music is 18 dB below the voice."; "The music was repeated." or "The music was cut."; when it is so "Everything was made 2.1 dB quieter, so that no peak goes over −1 dBTP." |
| `#sound-mix-result-player` | Plays the result; a new result does not play by itself. It and the players of the two files pause each other |
| `#sound-mix-download`, `-save-mp3`, `-delete` | "Save WAV" ("talk-with-music.wav"; takes the focus after a result), "Save as MP3" as in Speak, "Delete" |
| `#sound-mix-list` | "Recent sounds": Play, name, "Music 18 dB below the voice", length |

## Cut Out (`#screen-cutout`)

One screen like Image Enlarge, with the model as its only setting (one model also asks what to
cut out): choose a picture, press Cut out, get the same picture with its background removed.
A colour or a picture can then go behind the cut-out, in the page and in the saved file. The server part is
`POST /api/cutout` ([`docs/API.md`](docs/API.md#cut-out)); the models are
downloads: Robust Video Matting MobileNetV3 (15 MB, recommended, for people),
BiRefNet lite (178 MB, for any main subject, pictures only) and CLIPSeg (605 MB, for what
the user names, pictures only). The screen title and the
Home tile say "Cut Out" (tile text "Remove the background of an image or a
video."). The navigation link says "Cut" with a scissors icon. The ids and
the behaviour are those of Image Enlarge with the prefix `cutout`, except:

| Element | Shows / sends |
| --- | --- |
| `#cutout-checkpoint-panel` | The checkpoint panel while no model is on disk; missing title "Cut Out needs a model", link "Choose another cut out model" |
| `#cutout-drop` | As `#enlarge-drop`; the size line is the picture's size alone ("640 × 480"), the announcement "photo.jpg: 640 × 480 pixels." For a file above the pixel or side limit the text button `#cutout-choice-shrink` "Use it at 2508 × 1672" stands before "Choose another image". After a press ("Reading the image…" meanwhile) the size line reads "2508 × 1672 · made smaller from 6000 × 4000", the announcement "photo.jpg: 2508 × 1672 pixels, made smaller from 6000 × 4000." |
| `#cutout-several` | As `#enlarge-several`; the size alone ("640 × 480"), and an image above the limits is not refused: "2508 × 1672 · made smaller from 6000 × 4000" |
| `#cutout-people-note` | What the chosen model is good at, above the drop area, read before choosing. Robust Video Matting: "Works best on pictures of people. For animals and things, choose BiRefNet lite in More models." ("under Model." when it is on disk, "in Models." while no model is). BiRefNet: "Cuts out the main subject: a person, an animal or a thing. Slower, and needs about 6.1 GB of memory." (its `ram_bytes`). Both end with "To cut out what you name, choose CLIPSeg in More models." (the same endings). CLIPSeg: "Cuts out what you name. Edges are softer than with the other models. It can also pick something that only looks similar." |
| `#cutout-checkpoint-choice`, `#cutout-memory-warning`, `#cutout-swap-note` | As on the other screens (see "Model choice"), between the drop area and the submit button; the chosen model also cuts out several pictures and the results sent here with "Cut out" |
| `#cutout-words-field`, `#cutout-words` | Only while CLIPSeg is the chosen model, under the model choice: the text field "What to cut out" (at most 200 characters), hint "In English, for example: the red car". The words are kept in the browser, stay when another model is chosen, and serve every picture of a list |
| `#cutout-submit`, `#cutout-stop`, `#cutout-submit-reason` | "Cut out" / "Stop". Reasons: "Choose an image first."; "Type what to cut out."; the Image Enlarge sentences with "Cut Out" for "Image Enlarge"; "Download the model first." / "Cut out turns on when the download finishes." while the model is missing |
| `#cutout-progress-text`, `#cutout-progress-bar` | The job's detail: "Reading the image", "Preparing the model for this size", "Cutting out", "Saving the image"; the bar is a busy bar (the server gives no fraction for the one pass); Stop ends the job before the pass, not during it |
| `#cutout-error` | "The background was not removed." and the server's sentence, `image_shape_not_supported` included ("This image is 1000 × 2 pixels, too narrow to cut out. Choose a less narrow image, or crop this one first."), or 'Nothing in this image matches "a red car". Try other words.' |
| `#cutout-result-empty` | "Your cut-out appears here." |
| `#cutout-compare` | The result lies over the checkerboard (see "Actions on a picture result") or the chosen background; the original over it as on Image Enlarge, ends "Original" and "Cut out", `aria-valuetext` "20% original, 80% cut out"; `alt` "Cut out: <name>" |
| `#cutout-backgrounds` | "Background" under the compare slider: the radio buttons "See-through" (chosen first, a checkerboard swatch), Green, Blue, White, Black and Grey with swatches; only "See-through" until the model's limits arrive. After them the text button `#cutout-background-choose` "Picture…" (hidden `#cutout-background-file`) opens the file window; a readable picture becomes the last radio button, with its file name and itself as the swatch, and is chosen ("Background: beach.jpg." is announced), and the button reads "Another picture…", which replaces it. The picture fills the frame, cropped at its centre. An unreadable file leaves the choice as it is and shows "This browser cannot open "beach.png" as an image. Choose a PNG or JPEG image." (`#cutout-background-error`, until the next choice). Under them 'Only this view, "Save image" and "Save as JPEG" use the background. A JPEG has no see-through parts: with See-through it gets a white background. The stored cut-out stays see-through, also for Enlarge, Edit, Ask in Chat and Classify. A picture for the background is not sent to the server.' A choice changes the view and "Actual size" at once and holds for later results until the page is reloaded |
| `#cutout-result-name`, `#cutout-result-detail` | The file name ("From the Image screen", "From Image Enlarge", "From Cut Out" for a result source); "640 × 480 · BiRefNet lite · took 45 s", '640 × 480 · "trees" · CLIPSeg · took 14 s' |
| `#cutout-download`, `#cutout-save-jpeg`, `#cutout-actual-size`, `#cutout-enlarge`, `#cutout-edit`, `#cutout-delete` | "Save image" (file "<name>-cutout.png", else "cutout-<id>.png"; over a background "<name>-cutout-white.png", else "cutout-<id>-white.png"; over a picture "-picture" for "-white"), "Save as JPEG (white background)" with "See-through", else "Save as JPEG", over the chosen background, "Actual size", "Enlarge", "Edit", "Delete" (asks: "Delete this cut-out?", 'The cut-out of "photo.jpg" and the copy of its original kept with it are deleted from the server.') |
| `#cutout-save-error` | "The image could not be saved with this background. Choose See-through, then press Save image again." It goes with the next press, choice or result |
| `#cutout-recent`, `#cutout-gallery` | "Recent cut-outs": `tpl-picture-card` cards showing the cut-out itself (`url`) over the checkerboard, with the icon buttons "Enlarge image", "Edit image", "Save image", "Delete image" (the card's `again` and `cutout` buttons are removed) |
| `#cutout-recent-note` | "The server holds up to 200 cut-outs and deletes the oldest automatically. Cut-outs marked Keep stay (3 of at most 100)." |

Announcements: "The cut-out is ready.", "Stopped.", "Cut-out deleted.", the
failure title and sentence. A cut-out has no "Cut out" action: the server
multiplies the input's alpha into the new one, so a second pass only erodes
soft edges. The screen states are those of Image Enlarge; `unusable` never
comes, since the model is a download.

### Video mode (`#cutout/video`, `#screen-cutout-video`)

The switch of Image Enlarge, "Picture" (`#cutout-mode-picture`, `#cutout`) /
"Video" (`#cutout-mode-video`, `#cutout/video`), under the heading of
`#cutout-screen`. The same script and the same ids as Enlarge's Video mode
with the prefix `cutout-video`, except:

| Element | Shows / sends |
| --- | --- |
| `#cutout-video-checkpoint-place` | The page's one Cut Out checkpoint panel is moved here while the Video mode shows: "Cut Out needs a model" and Download, as in the Picture mode. It is always about a model that takes videos: with only BiRefNet on disk it offers Robust Video Matting, and the model chosen for pictures stays. Start's reason meanwhile: "Download the model first." / "Cut out video turns on when the download finishes." |
| (above the drop area) | "Works best on videos of people." |
| `#cutout-video-backgrounds` | "Background colour": five radio buttons, each with a round swatch of its colour: Green, Blue, White, Black, Grey (Green chosen first; the last choice is kept as the other screens' settings), under them "An MP4 video has no see-through parts, so the cut-out is put over this colour." |
| `#cutout-video-time-note` | "A video takes long: each of its 24 frames is cut out as one picture of 320 × 134, so it takes about 24 times as long as Cut Out takes for one such picture." |
| `#cutout-video-submit`, `#cutout-video-stop-note` | "Cut out video" / "Stop" with "Stop ends the cutting out; nothing of this video is kept." |
| `#cutout-video-error` | "The video was not cut out." and the server's sentence; "Video Cut Out cannot run." while `unusable` |
| `#cutout-video-player`, `#cutout-video-transparent-note` | The MP4 plays (with its poster) in every browser. With a WebM the note says: '"Save video" (MP4) has the blue background. "Save see-through video" (WebM) has no background, for video editors and web pages; Chrome, Edge and Firefox show it see-through, Safari does not.' (Safari: from documentation, not tested.) Without one, when ffmpeg cannot make it: "No see-through video was made. " and the sentence of `ffmpeg.transparent_video_unavailable_text`. The detail: "320 × 134 · 0:01 · 24 frames at 24 frames a second · over blue · sound kept · took 13 s (0.5 s a frame)" |
| `#cutout-video-download`, `#cutout-video-download-transparent`, `#cutout-video-delete` | "Save video" ("clip-cutout.mp4"), "Save see-through video" ("clip-cutout.webm", only with a WebM of at most 2 GB; a larger file is named in the data folder in `#cutout-video-large-note`), "Delete" ("Delete this cut-out video?") |
| `#cutout-video-choice-size` | As Enlarge's; a video with an odd side adds "becomes 320 × 134" (its last column or row is dropped) |
| `#cutout-video-recent` | "Recent cut-out videos" (posters: the MP4's first frame, over the colour); the note as for enlarged videos |

Announcements: "Cutting out the video: Frame 1 of 24." at the first frame,
then at most once a minute; "The cut-out video is ready.". Without ffmpeg's
VP9 or Opus encoder only the MP4 is made and offered.

## Colorize (`#screen-colorize`)

Cut Out's Picture mode with the prefix `colorize`, without backgrounds and
without a Video mode: choose a black-and-white picture, press Colorize, get the
same picture with colours. The server part is `POST /api/colorize`
([`docs/API.md`](docs/API.md#colorize)); the model is a download (DDColor Tiny,
220 MB). The Home tile says "Give a black-and-white photo colours." It differs in:

| Element | Shows / sends |
| --- | --- |
| `#colorize-guess-note` | "The colours are a guess, not the real ones. A colour photo is coloured again." above the drop area |
| `#colorize-progress-text` | "Reading the image", "Colorizing", "Saving the image"; a busy bar during the one pass, which Stop does not interrupt |
| `#colorize-error` | "The image was not colorized." and the server's sentence |
| `#colorize-compare` | As `#cutout-compare`, ends "Original" and "Colorized" |
| `#colorize-download`, `#colorize-save-jpeg`, `#colorize-actual-size`, `#colorize-enlarge`, `#colorize-cutout`, `#colorize-edit`, `#colorize-delete` | "Save image" (file "<name>-colorized.png", else "colorized-<id>.png"), "Save as JPEG", "Actual size", "Enlarge", "Cut out", "Edit", "Delete" |
| `#colorize-gallery` | "Recent colorized images": cards with the same icon buttons |

No result has a Colorize button, and there is no "Colorize again": the model
sees only the lightness, which a result keeps.

## Blur Background (`#screen-blur`)

Cut Out's Picture mode with the prefix `blur`, without backgrounds and without a
Video mode: choose a picture, press "Blur background", get it with one part sharp.
The server part is `POST /api/blur` ([`docs/API.md`](docs/API.md#blur-background));
the model is a download (Depth Anything V2 Small, 99 MB). The Home tile says "Keep
one part of a photo sharp and blur the rest." It differs in:

| Element | Shows / sends |
| --- | --- |
| `#blur-note` | "Blurs what is nearer or farther than the point in focus." above the drop area |
| `#blur-focus-pad` | Over the chosen picture. A click or tap puts the mark (`#blur-focus-marker`, a white ring with a dot) there; with the keyboard the first arrow key puts it in the middle and the next ones move it by 5%, with Shift by 1% |
| `#blur-focus-help`, `#blur-focus-text` | "Click the picture to choose what stays sharp."; "The nearest part stays sharp." without a mark, else "The marked part stays sharp." |
| `#blur-focus-reset` | "Focus automatically", while there is a mark: removes it. Crop, Undo crop, a turn, Mirror and another picture remove it too |
| `#blur-strength` | "Blur strength", 1 to 100, 50 at first |
| `#blur-submit` | "Blur background"; "Blur background of 3 images" with several, which share the strength and keep the nearest part of each sharp |
| `#blur-error` | "The background was not blurred." and the server's sentence |
| `#blur-compare` | As `#cutout-compare`, ends "Original" and "Blurred" |
| `#blur-change-open` | "Change blur", the first button of a result: opens `#blur-change` under the picture, with the same controls (`#blur-change-…`) set as for this result. Meanwhile the picture is the whole original and the compare slider is hidden |
| `#blur-change-apply`, `#blur-change-cancel` | "Apply" makes a new result and keeps this one; it needs no model. "Cancel" closes the panel |
| `#blur-download` and the other actions | As on Colorize; the file is "<name>-blurred.png", else "blurred-<id>.png" |
| `#blur-gallery` | "Recent blurred images": cards as on Colorize |

No result of another screen has a Blur button.

## Moving 3D Photo (`#screen-moving-photo`)

Turns one picture into a looping GIF in which near parts move more than far ones
([`docs/API.md`](docs/API.md#moving-3d-photo)). It is Blur Background with the prefix `moving-photo`, without the point in
focus and the list of several pictures, and with the same downloaded model: a download started on one of the two screens
shows on both. Navigation link "3D Photo" after "Blur", group "Pictures and video"; the Home tile says "Make a photo move a
little, so that it looks three-dimensional."

| Element | Shows / sends |
| --- | --- |
| `#moving-photo-note` | "Near parts of the photo move more than far ones. Photos with a clear subject in front work best." |
| `#moving-photo-movement-side`, `-movement-circle` | Radios "Movement": "Side to side" (at first), "In a circle" |
| `#moving-photo-strength` | "Strength", 1 to 100, 50 at first |
| `#moving-photo-still` | "What stays still": "The middle" (at first), "The nearest part", "The background" |
| `#moving-photo-size` | "Size": "Small (320 pixels)", "Medium (480 pixels)" (at first), "Large (640 pixels)"; "The longer side of the GIF." The four settings are remembered |
| `#moving-photo-submit`, `-error` | "Make moving photo"; "The moving photo was not made." and the server's sentence |
| `#moving-photo-progress-text` | "Frame 12 of 30", also in Activity |
| `#moving-photo-result-image`, `-motion` | As on [Make an Animated GIF](#make-an-animated-gif-screen-animated-gif) |
| `#moving-photo-download`, `-delete` | "Save GIF" ("<name>-moving.gif", else "moving-<id>.gif"), "Delete" |
| `#moving-photo-change-open` | "Change movement": opens `#moving-photo-change` under the GIF, with the same controls (`#moving-photo-change-…`) set as for this result. "Apply" makes a new result and keeps this one, without the model; "Cancel" closes the panel |
| `#moving-photo-gallery` | "Recent moving photos": cards with the still picture, the size, Save, Keep and Delete |

A result has no other picture action and no "Use in…": the other screens take no GIF.

## Find Objects (`#screen-detect`)

Cut Out's Picture mode with the prefix `detect`, without backgrounds: choose a picture, press "Find objects", get it with a box and a name
on each thing found. The server part is `POST /api/detect`
([`docs/API.md`](docs/API.md#find-objects)); the models are downloads: RT-DETR R18 (81 MB,
recommended, for 80 kinds of things), OWL-ViT (615 MB, for what the user names) and RetinaFace (2 MB, for faces). The Home tile says "Mark and count the things in a photo, or hide the faces in a video.", the
navigation link "Objects". It differs in:

| Element | Shows / sends |
| --- | --- |
| `#detect-note` | What the chosen model finds, above the drop area. RT-DETR: "Finds 80 kinds of everyday things, for example people, cats and cars. To find faces, choose RetinaFace in More models. To find other things, choose OWL-ViT in More models." (the endings of `#cutout-people-note`). OWL-ViT: "Finds what you name. It can also mark something that only looks similar." RetinaFace: "Finds faces. It can miss small, turned or covered faces, so check the picture." |
| `#detect-checkpoint-choice`, `#detect-memory-warning`, `#detect-swap-note` | As on the other screens (see "Model choice"): the choice under the drop area, the two lines above the submit button |
| `#detect-words-field`, `#detect-words` | Only while OWL-ViT is the chosen model, under the model choice: the text field "What to find" (at most 200 characters), hint "In English, separated by commas, for example: bicycle, traffic light". The words are kept in the browser, stay when another model is chosen, and serve every picture of a list. Without a word the submit button waits with "Type what to find." |
| `#detect-confidence` | "Show objects at least this certain", in steps of 5%: RT-DETR and RetinaFace 10% to 90%, 50% at first; OWL-ViT 5% to 90%, 10% at first, because its scores are lower. The browser keeps one value per model. Several pictures share it |
| `#detect-submit` | "Find objects"; "Find objects in 3 images" with several |
| `#detect-error` | "Find Objects did not make an image." and the server's sentence |
| `#detect-compare` | As `#cutout-compare`, ends "Original" and "Marked", or "Hidden" for a result of "Hide selected"; the slider starts at the left end, so every box shows, and goes back there when a hidden result opens |
| `#detect-counts` | "cat × 2, sofa × 1", the most frequent first; without objects "No objects found. Try a lower percentage.", or with typed words 'Nothing found for "zebra". Try a lower percentage, or other words.'; at the lowest percentage of the model that made the result only "No objects found." and 'Nothing found for "zebra". Try other words.'; "Hidden: car × 2, person × 1." for a result of "Hide selected" |
| `#detect-result-detail` | "640 × 480 · RT-DETR R18 · took 2 s", '640 × 480 · "cat, remote control" · OWL-ViT · took 12 s' |
| `#detect-list` | "cat · 95%", one line per object, the surest first, each with a checkbox. A ticked object has a white and black outline in the picture (`#detect-marks`). A result without its input has no checkboxes and no "Hide" |
| `#detect-select-all`, `#detect-select-none` | "Select all" and "Clear selection", above the list |
| `#detect-hide` | "Hide": "Solid" (default) or "Coarse pixels", with "Solid is safer: coarse pixels can sometimes be recognised." |
| `#detect-hide-apply` | "Hide selected" makes a new result with the ticked objects covered and no boxes drawn, and keeps this one; it needs no model. Disabled with "Select an object first." (`#detect-hide-reason`) |
| `#detect-erase-selected` | "Erase…", with the same reason: opens Erase with the picture without boxes and the ticked objects marked, each a little over its edges. Nothing runs until Erase, which takes the focus ("Change marking" does while Erase cannot be pressed). "The chosen objects are marked. Press Erase, or change the marking." is announced; without the model the second sentence is "Download the model first, then press Erase." ("Press Erase when the download finishes.") |
| `#detect-hide-error` | Why "Hide selected" or "Erase…" did nothing, until the next press, another choice of objects or another screen: "Wait until the image has been sent.", "Wait until Erase has finished, or press Stop on its screen.", "The original image could not be read. Try again." |
| `#detect-check-note` | For a result of "Hide selected", in place of the list: "Check the picture before you share it: the model can miss things, and a cover can leave an edge visible. The original stays on this server with this result and with the one it was made from, until you delete both." |
| `#detect-most-note` | Only when the model found more objects than the result lists (at most 1,000 faces, or 100 other objects): "Only the 1,000 surest objects are shown; the model found more." For a result of "Hide selected": "The model found more objects than the list could show. Those are not covered." |
| `#detect-download` and the other actions | As on Colorize; the file is "<name>-objects.png", else "objects-<id>.png"; "hidden" in place of "objects" after "Hide selected" |
| `#detect-gallery` | "Recent images from Find Objects": cards as on Colorize. The search also finds the names of the objects and the typed words |

The announcement after a result is "Objects found: cat × 2, sofa × 1." or "No
objects found." ('Nothing found for "zebra".'); after "Hide selected" it is "2 objects were hidden. Check the
picture before you share it.", followed by the text of `#detect-most-note` when that shows. No result has a Find Objects button, its own included: its boxes
are drawn into the picture.

### Video mode (`#detect/video`, `#screen-detect-video`)

Covers every face RetinaFace finds in a video. The switch is `#detect-mode-picture` /
`#detect-mode-video` in `#detect-screen`; the script and the ids are those of Cut Out's
Video mode with the prefix `detect-video`, without background and see-through video, except:

| Element | Shows / sends |
| --- | --- |
| `#detect-video-checkpoint-place` | The checkpoint panel, always about RetinaFace; the model chosen for pictures stays |
| (above the drop area) | "Covers every face it finds in an MP4 or MOV video. The sound stays, so voices can still be recognised." |
| `#detect-video-style` | "Cover faces with": "Solid" (default) or "Coarse pixels", with "Solid is safer: coarse pixels can sometimes be recognised."; the browser keeps the choice |
| `#detect-video-time-note` | "A video takes long: each of its 30 frames is searched for faces, so it takes about 30 times as long as Find Objects takes for one picture of 480 × 360." |
| `#detect-video-submit`, `#detect-video-stop-note` | "Hide faces" / "Stop" with "Stop ends the work; nothing of this video is kept." |
| `#detect-video-progress-text`, `-bar` | "Finding faces, frame 12 of 30", then "Covering faces, frame 12 of 30": the count restarts, the bar goes on |
| `#detect-video-error` | "The faces were not hidden." and the server's sentence |
| `#detect-video-result-note` | A warning box between the player and Save: "Faces were found in 28 of 30 frames. Check the whole video before you share it. Small, turned or covered faces can be missed."; it starts "No faces were found, so nothing was covered." when that is so |
| `#detect-video-download`, `#detect-video-delete` | "Save video" ("clip-faces-hidden.mp4"), "Delete" ("Delete this video with hidden faces?") |
| `#detect-video-recent` | "Recent videos with hidden faces"; the note below ends "Check a whole video before you share it.", as each card has Save too |

Announcements: "Finding faces, frame 1 of 30" and "Covering faces, frame 1 of 30" when each
starts, then the frame text at most once a minute; "The video is ready." with the warning.

## Erase (`#screen-erase`)

Colorize's screen with the prefix `erase`, for one picture at a time: choose a
picture, mark what should go, press Erase. The server part is `POST /api/erase`
([`docs/API.md`](docs/API.md#erase)); the model is a download (Big LaMa, 497 MB).
The Home tile says "Remove a person or a thing from a photo.", the navigation link
"Erase". It differs in:

| Element | Shows / sends |
| --- | --- |
| `#erase-note` | "Removes a person or a thing from a photo and fills the gap from what is around it. Small things give the best result: erase one, then the next." above the drop area |
| `#erase-mask-mark` | "Mark what to erase", the filled button under the chosen picture, which takes the focus after a choice; opens `#mask-dialog` with that title and "Paint over what should go: a little over its edges, and over its shadow." `hidden` while the picture has a marking |
| `#erase-mask-note`, `#erase-mask-edit`, `#erase-mask-remove` | "The marked part will be erased." with "Change marking" and "Remove marking". Another, cropped, turned or smaller picture has no marking |
| `#erase-submit` | "Erase"; waits with "Mark what to erase first." and takes the focus after "Use the marking" ("Change marking" does while Erase cannot be pressed) |
| `#erase-send-status` | "Sending the image…", then "Sending the marking…" |
| `#erase-error` | "Nothing was erased." and the server's sentence |
| `#erase-compare` | Ends "Original" and "Erased"; the slider starts at the left end, so the result shows whole |
| `#erase-again`, a card's `again` | "Erase more": the result goes to the drop area and the marking dialog opens; nothing runs until Erase |
| `#erase-download` | The file is "<name>-erased.png", else "erased-<id>.png" |
| `#erase-gallery` | "Recent images with an erased part": cards as on Colorize |

Of the other screens' results only those of Find Objects lead here, with "Erase…" (above).

## Describe Pictures (`#screen-describe`)

Colorize's screen with the prefix `describe`; the result is a sentence beside the picture, not a new picture.
The server part is `POST /api/describe` ([`docs/API.md`](docs/API.md#describe-pictures)); the model is a download
(BLIP Base, 991 MB). The Home tile says "Get one short sentence about a picture.", the
navigation link "Describe". It differs in:

| Element | Shows / sends |
| --- | --- |
| `#describe-note` | "Writes one short English sentence about each image. It can be wrong, so check it." above the drop area |
| `#describe-submit` | "Describe", "Describe 5 images" |
| `#describe-progress-text` | "Reading the image", "Describing the image" with the elapsed time and a busy bar; Stop does not interrupt the second step, which can take a quarter of a minute on the CPU |
| `#describe-error` | "The image was not described." and the server's sentence |
| `#describe-result-empty` | "Your image and its description appear here." |
| `#describe-text` | "Description": the sentence, which the user can correct (500 characters, one line). It is saved when the user leaves the box or presses Enter; an emptied box brings the model's sentence back |
| `#describe-save-status`, `#describe-restore` | Under the box "Saved.", and "Restore original" while the sentence is the user's. The line has one height, so that saving moves no button |
| `#describe-save-error` | Under the buttons, so that it moves none of them: why the text was not saved; the typed text stays. When another result shows by then: 'The description of "photo.jpg" was not saved. …' in `#describe-recent-error` above the cards |
| `#describe-copy`, `#describe-use`, `#describe-delete` | "Copy" (takes the focus after a result), "Use in Image" (puts the text in Image's description; asks "Replace the text in Image?" when another text is there; starts nothing), "Delete" |
| `#describe-save-csv` | "Save all as CSV": `image-descriptions.csv` with the columns File and Description, the newest first; announces "CSV file saved.", or shows "The descriptions could not be read. Try again." |
| `#describe-gallery` | "Recent descriptions": cards with the picture, its name and up to 6 lines with the description, and only Keep and Delete |

The announcement after a result is "Description: " and the sentence. A result has no Enlarge, Cut out,
Edit, Ask in Chat or Classify: its picture is the user's own.

### Actions on a picture result

Image, Image Enlarge, Cut Out, Colorize, Blur Background, Find Objects and Erase results carry the actions in one order:
Enlarge, Cut out, Edit. On Image Enlarge its own action reads "Enlarge again"
(on a card the text button; the other actions are icon buttons), on Erase "Erase more"; a cut-out
has Enlarge and Edit only. After them the large view, not the cards, has "Ask in
Chat", "Classify" and "Use in…" (below). Enlarge and Cut out send `{"output": {"kind",
"id"}}` to their screen and switch to it:

- The target's model is on disk: the job starts at once and shows there (the
  focus goes to Stop).
- The model is missing or downloading: the result is put in the target's drop
  area (nothing is uploaded), beside the model's Download button; "The image
  is in the drop area. Download the model first, then press Cut out." ("Press
  Cut out when the download finishes." while it downloads) is announced, and
  the focus stays on the screen's heading.
- Cut Out's chosen model needs words and none are typed: the same place; "The
  image is in the drop area. Type what to cut out." is announced.
- The list of models has not been read yet (just after a reload): the page
  switches to the screen and decides when the list arrives.
- The target is sending a picture: the page stays and "Wait until the image
  has been sent." shows under the row of buttons, in the large view or on the card;
  while it works through several, "Wait until the images are finished, or press
  Stop." The sentence goes at the next press on a result and on another screen.
  Edit and Classify show theirs in the same place.

A button of the large view is disabled with a sentence in its reason element,
and a card's button is hidden, when the result cannot go: the target's model is
part of the program and its file is missing or damaged (Image Enlarge's
`unusable` sentence), or the result is above the target's limits (the pixel
sentence). Image's Edit buttons follow the same rule (see "Image edit").

"Ask in Chat" (`#<prefix>-chat`) and "Classify" (`#<prefix>-classify`; the prefixes are
`image`, `enlarge`, `cutout`, `colorize`, `blur`, `detect` and `erase`) put the picture in their screen and
start nothing: the user presses Send or Classify there. On Blur Background they send the
blurred result, also while "Change blur" shows the original.

- "Ask in Chat" opens a new chat with the picture as a card above the message box. Files
  not yet sent in the open chat bring the question of `#transcribe-chat` first. A picture
  that Chat cannot take gets the sentence of a chosen file in `#chat-attach-error`; without a
  chat model: "No chat model is on the server. Download Gemma 4 E2B on the Models screen
  to ask about a picture or a sound."; when it cannot be fetched: "This picture could not
  be read."
- "Classify" opens the Classify view with the picture in its drop area and the model used
  last. Without a trained classifier it is disabled: "Train a classifier first on the Train
  Image Classifiers screen." (`#<prefix>-classify-reason`). While Classify sends a picture or
  works through several, the page stays and the sentence shows under the buttons.

"Use in…" (`#<prefix>-use-in`, the same prefixes) is a menu after "Classify": Blur Background, Moving 3D Photo, Erase,
Find Objects, Colorize and Describe Pictures, without the result's own screen (Erase has "Erase more"). An
item opens its screen with the picture in the drop area and starts nothing, also with the model on disk;
Erase opens its marking dialog, as "Erase more" does. On Blur Background it sends the blurred result, also
while "Change blur" shows the original.

- Announced: "The image is in the drop area." and the first that applies: why the picture cannot be used,
  what to do about the missing model, what a field still needs, or "Press Blur background.", which ends in
  "when the running task finishes." while one runs there.
- Items are never disabled: the target says why a picture is too large, and offers the missing model.
- The target is sending or works through several: the page stays, the sentence of Enlarge and Cut out shows
  under the buttons and the focus returns to "Use in…".
- Several pictures are chosen in the target: it opens, keeps its list and says "This image was not added,
  because 2 images are already chosen. Clear the list first."

"Save as JPEG" (`#<prefix>-save-jpeg`), after "Save image" in the large view, not on the cards,
saves a smaller file, named as the PNG but ending in `.jpg`; "Save image" stays the PNG. See-through
parts become white, which the button's tooltip says; on Cut Out they get the chosen background, and with
"See-through" the label says "Save as JPEG (white background)". Meanwhile the button is disabled and
reads "Making the JPEG…"; that and "The JPEG is ready." are announced. Another result can be shown
and saved meanwhile. A failure shows in `#<prefix>-jpeg-error`, only with the result it belongs to, until
the next press or, on Cut Out, another background:

- "This browser could not make the JPEG. Press Save image to save it as PNG." Over a Cut Out
  background the second sentence is "Choose See-through, then press Save image to save it as PNG."
- "This image is no longer on the server, so it was not saved."
- "The image could not be read. Press Save as JPEG to try again."

"Actual size", after "Save as JPEG" in the large view, opens the full-screen
dialog `#picture-view-dialog`, titled "Image · 1280 × 960". It starts at
"100%" (one image pixel is one CSS pixel), scrolled to the centre; "Fit"
shrinks a larger picture to the window and never enlarges. The picture area
scrolls with the mouse wheel, touch and the arrow keys. With `input_url` the
slider "Compare with the original" is below it and starts at the screen's cut.
"Previous image", "2 of 14" and "Next image" in its header step through the
recent list, newest first: the rows a search or Kept only leaves visible, and
the result shown large. The size, the cut and Cut Out's background stay; the
first and the last picture disable their button; with one picture the three are
hidden. A result deleted meanwhile is skipped and not counted; one that arrives
meanwhile does not change the open dialog. Until a picture has loaded, its place
shows no other picture. The result shown large stays the one the dialog was
opened from. Close and Escape return the focus to the button; the browser's Back
closes the dialog.

"Crop" under a chosen picture file on Image Enlarge, Cut Out, Colorize, Blur Background, Moving 3D Photo, Find Objects, Erase, Describe Pictures and Image edit opens
`#crop-dialog`, "Crop the image" (the whole window on a phone). The picture shows with
the area bright and the rest dark. The user drags the area, its 4 edges or its 4
corners with the mouse or a finger, or enters Left, Top, Width and Height in
pixels. Below: "Result: 800 × 600", "Cancel" and "Crop". Crop waits with "Choose a
smaller area." for the whole picture, or with the first box's problem: "Left must be
a whole number from 0 to 3999.", "Width can be at most 3000 with this Left.". After
Crop the size line reads "800 × 600 → 1600 × 1200 · cropped from 4000 × 3000" and
"Undo crop" stands beside "Crop"; "Crop" then opens the uncropped picture with the last area.

"Turn left", "Turn right" and "Mirror" stand after Crop and "Undo crop" (`#<prefix>-choice-turn-left`,
`-turn-right`, `-mirror`). Each changes the chosen picture at once by a quarter turn, or left to right. The turned
picture counts as the user's own: "Undo crop", "cropped from" and "made smaller from" go. The focus stays on the
pressed button and "Turned right." is spoken before the new size.
A result of an earlier job and a list of pictures have neither Crop nor these buttons.

Every compare view, card picture and chosen-picture preview lies over a
checkerboard of 0.5rem squares in `--bs-body-bg` and `--bs-secondary-bg`, so a
transparent picture (a cut-out, an enlarged cut-out, a cut-out chosen for an
edit) shows its transparency in both colour themes; an opaque picture covers it.

## Datasets (`#screen-datasets`)

`#datasets` groups rows under “On the server” and “Available on Hugging Face”.
Search matches names and repositories. The type choices are “All”, “Image
classification”, “Text” and “Chat”. They wrap below 992 px. “Downloaded only”
hides available datasets. “Clear filters” resets search, type and Downloaded
only. A failed list request offers “Try again”.

- “Resolution” shows width × height across both training and held-out
  pictures, “Mixed” with the width and height ranges, or “Unknown” when
  WebUI cannot determine the sizes. Details include orientation counts.
  For a copy, the row identifies the source, operations and CPU or GPU.
- “Train with it” on a ready dataset with one known resolution opens
  [Train](#classifiers-screen-classifiers). Back restores the list filters
  and focuses the dataset. WebUI supports Text and Chat datasets for storage only.
- “Delete” removes the dataset and its files from the server. “Remove from
  library” unregisters an external folder and leaves its files in place.
  Both actions ask for confirmation. WebUI disables removal while an image
  dataset receives pictures or a queued or running training, transform or
  check job uses it. The server removes unfinished image uploads
  after an hour of inactivity.
- “Add a dataset” offers “Folder on the server”, “Folder on this computer”
  and “Hugging Face”. For Hugging Face, enter the public dataset name or URL,
  press “Look up” and check the suggested type. For “Image classification”,
  “Continue” opens the image controls for a local upload or a Hub import.
  A server folder needs its absolute path and a name. Closing the dialog
  during an upload asks first: “Keep sending” or “Stop and close”.
- “Download…” on an image catalogue row opens a separate dialog and looks
  up the repository. Each dialog has its own form and download progress.
  Closing after a save brings the saved row into view. See the [Datasets
  routes](docs/CLIENT.md#datasets) and [server API](docs/API.md#datasets).

**View pictures** (`#dataset-pictures`) opens from a ready image row on
Datasets or Train. The button reads “View classes” for an external folder:
the dialog then shows only the counts and “Check every held-out picture”, and
says that the pictures stay in their own folder on the server. Under the dataset name, a
table lists each class with its “Training” and “Held out” picture counts. When
the largest class has at least 5 times the training pictures of the smallest,
a sentence above the table names both and says that the classifier may
recognise the smaller one less well. A failed request offers “Try again”. A
missing dataset shows “This dataset was deleted.”

Below the table are the pictures of the chosen class, at first those of the
first class. Choosing a class name in the table changes the class, and
“Training” / “Held out” changes the part. The dialog shows 12 pictures;
“Show more” adds 12 and goes when all are shown. A line gives the number
shown, such as “12 of 90 pictures”. A picture that fails to load reads “This
picture could not be read.”, or “This picture was moved or removed.” when it is
no longer there. When the server refuses the list of pictures, its sentence
takes the place of that line, with “Try again”.

Each picture is a button, “Classify this picture”. A press opens the
[Classify view](#classifiers-screen-classifiers) with the picture chosen,
named like “circle, held-out picture 12.png”. The user then presses
“Classify”. The line above the pictures (`#dataset-pictures-classify-reason`)
reads “Press a picture to classify it.” The buttons are disabled while it reads
“Reading the list of models…” or “Train a classifier first to classify these
pictures.” While Classify still sends an image, the dialog stays open and the
line reads “Wait until the image has been sent.”

**Move or remove a picture.** Below each picture “Move or remove…” opens one
panel (`tpl-dataset-picture-change`) under that row of pictures, in View
pictures and under the wrong answers of the held-out check. An external folder
has no such button.

- “Move to class” with “Move”: the picture keeps its part (training or held
  out). Under a wrong answer the classifier's answer is chosen at first,
  elsewhere “Choose a class”.
- “Remove picture…” asks inside the panel: “Remove this picture for good?”,
  “Remove picture”, “Keep it”. `webui.confirm` would open a dialog over a dialog.
- For a held-out picture: “Correct the training pictures too. If you correct
  only held-out pictures, later scores look better than they are.”
- **After a move** the tile stays, paler, with “Moved to "dog".” and “Undo”.
  A removed one reads “Removed.” The counts and the imbalance sentence change;
  the chosen class, the part and the other tiles stay. A refusal shows the
  server's sentence in the panel, or in the tile after “Undo”.
- **Disabled** while a job or a transform preview uses the dataset: “A training
  run, transform or check uses this dataset. Wait until it ends to move or
  remove pictures.”
- **Focus**: from the button to the select; after a move to “Undo”; after a
  removal to the button of the next picture. Escape closes the panel first,
  then the dialog.

**Add pictures.** “Add pictures…” (`#dataset-pictures-add`), under the table,
opens a form (`#dataset-add-form`) in the dialog. An external folder has no such
button.

- **Fields**: “Class” (at first the shown one, and it follows a press in the
  table), “Pictures (up to 100)” and “Part”: “Automatic (about 1 in 10 held
  out)”, “Training” or “Held out”. For a uniform dataset: “Pictures are cropped
  and resized to 32 × 32 px.”
- **Running**: “Adding picture 3 of 20”, a bar and “Stop”. The counts grow with
  each picture. The pictures cannot be sent to Classify meanwhile. Closing the
  dialog asks “Stop adding pictures? The pictures added so far stay in the
  dataset.”
- **End**: “Added 7 of 20 pictures.” and a list of the pictures not taken, each
  with its reason. The tiles are read again. A refusal that concerns every
  picture, such as a job that uses the dataset, stops the run with the server's
  sentence.
- **Lost contact** stops the run. The page finds out whether the last picture
  arrived and counts it, else it says “It is not known whether "x.png" was
  added: look in View pictures before you add it again.”
- **Disabled** while a job or a transform preview uses the dataset: “A training
  run, transform or check uses this dataset. Wait until it ends to add
  pictures.”
- **Focus**: to “Class”, then to “Stop”, then to the result.

“Check with held-out pictures” (`#dataset-pictures-check`), under the table,
opens Classify with up to 50 held-out pictures as a [table of several
pictures](#classifiers-screen-classifiers). The user chooses the model and
presses Classify. The classes take turns giving a picture until 50 are chosen,
evenly spaced within each class. With more than 50 classes, 50 evenly spaced
ones give one each. A dataset always gives the same pictures, so models can be
compared. The button is hidden for an external folder and disabled for the same
reason as the pictures. During a classification the dialog stays open and says
to wait or press Stop.

“Check every held-out picture” (`#dataset-check`), also for an external
folder, has the select “Classifier” and the button “Check all 340 held-out
pictures”. The select starts with the model of the last check, else the newest
one trained on this dataset; a choice here leaves Classify's model alone.
Without a classifier both are disabled: “Train a classifier first to check
these pictures.”

- **Running**: “Picture 12 of 340”, the bar and “Stop” take the place of the
  select and the button. The check goes on when the dialog closes; opening it
  again shows the progress or the result of the dataset's newest check.
- **Stopped or failed**: “Check stopped. No result was kept.”, or the server's
  sentence.
- **Result**: “Fruit: 312 of 340 held-out pictures correct (91.7%).” and a table
  “Class”, “Correct”, “Pictures”, “Accuracy”, lowest accuracy first. With 20
  classes or fewer a second table counts each answer (rows: dataset class,
  columns: answer); a box and bold digits mark the correct ones. With more
  classes “Largest mix-ups” lists lines such as “cat taken for dog (12)”. A
  note says how long the result stays. When pictures were added, moved or removed
  since, the figures stay and a line above them says “The pictures changed
  after this check. Check again for new figures.”
- **Wrong answers**: “The 60 most confident of 214 wrong answers.” or “All 7
  wrong answers.” The select “Show” has “All” and each mistake in the list,
  “cat, answered dog (5)”, most frequent first. The pictures come 12 at a time
  with “Show more”; the caption reads “cat, answered dog (93%)”. An external
  folder gives rows with the file name in place of pictures. Without mistakes:
  “Every held-out picture was answered correctly.”
- **Focus**: from the start button to “Stop”; from “Stop” to the heading
  “Result”, or back to the start button when there is no result.

**Transform** (`#dataset-transform`) opens from a ready image row on
Datasets or Train. The dialog shows the source and suggests a name for
the copy. It explains that the copy keeps the classes and split. “Unknown”
requires checking the files and restarting the server before transforming.

1. “Square pictures” keeps the shape, crops a center square to the shorter
   side or pads to the longer side in black or gray.
2. “Resolution” keeps that size, resizes all pictures to the chosen width
   and height with a filter, or doubles each side with an Image Enlarge
   model. For “Mixed” the dialog starts with “Resize all pictures”.

The preview shows the output size and estimated storage before compression.
It warns if the result still has mixed sizes or may exceed disk limits.
“Create dataset” waits for a valid name, a selected change and a successful
preview with enough space to start. “Check again” retries a failed check.
“Cancel transform” discards the copy. Closing the dialog leaves the job in
Activity. A successful transform brings the new row into view.

**Image import controls.** The ids below refer to `tpl-image-import-controls`.
`datasets.js` replaces the `classifiers-` prefix with `add-dataset-` or
`download-image-dataset-` in each dialog. The dialog supplies the source
and hides the template’s source cards. `#classifiers-pictures` holds the state.

| State | Shows |
| --- | --- |
| `empty` | “Choose a folder” opens `#classifiers-folder` (`webkitdirectory`). The dialog also accepts one dropped folder. Each class needs its own subfolder. `#classifiers-drop-error` explains invalid drops and `#classifiers-choose-reason` explains when the browser lacks folder support. |
| `reading` | `#classifiers-read-status` (`role="status"`): "Reading the folder…" |
| `chosen` | `#classifiers-found-heading` 'Found in the folder "leaves"', `#classifiers-found-summary` "6 classes · 3,412 pictures", the table "Class (folder name)", "Pictures" (`#classifiers-class-list`, the classes that will be sent, by name), the left-out sentences `#classifiers-left-out`, the text button `#classifiers-choose-other` "Choose another folder", the name box `#classifiers-name` "Dataset name" (the folder's name first; hint "The name in the list of datasets."), the notes on held-out pictures and on keeping the original resolution, and `#classifiers-save` "Save the pictures" with `#classifiers-save-reason` |
| `sending` | The same table and name (read-only), and the progress panel: `#classifiers-send-text` "Making the dataset", "Sending picture 12 of 340", "Finishing the dataset", "Stopping…"; `#classifiers-send-eta` "about 40 s left"; `#classifiers-send-bar` (busy while finishing); `#classifiers-stop` "Stop" (disabled while finishing: "Every picture has arrived; the program is putting the dataset in order.") |
| `hub` | Look-up status and dataset details, including the class column and picture counts |
| `downloading` | The download from Hugging Face (below): its title, progress and Stop |
| `saved` | `#classifiers-saved-heading`, counts by class for training and held-out pictures, exclusions and up to ten refusals. “Show in Datasets” closes the dialog and focuses the saved dataset. Folder uploads also offer “Save another folder”. |

The folder rules, all in the page: each subfolder of the chosen folder is a
class named after it; a picture is a file whose name ends in .png, .jpg,
.jpeg, .jfif, .gif, .bmp, .webp, .avif, .tif, .tiff, .heic or .heif. Left out,
each with its sentence in `#classifiers-left-out`:

- a class with fewer than 2 pictures: 'The folder "notes" is left out: it
  holds 1 picture, and a class needs at least 2.'; a subfolder without
  pictures (empty, or only other files): 'The folder "notes" is left out: it
  holds no pictures.' (an empty subfolder is seen only in a drop: a chosen
  folder's file list leaves it out);
- a class name the server would refuse: over 100 characters, or holding
  control characters or text-direction marks ("... Rename the folder to use
  it."), or equal to another once the spaces at its ends are removed;
- pictures directly in the chosen folder: '3 pictures directly in "leaves" are
  left out: only pictures inside a class folder are used.';
- pictures one level deeper or more: "12 pictures in folders inside the class
  folders are left out: only pictures directly inside a class folder are used.
  If the classes are one level down, choose that folder.";
- files that are not pictures: '4 files that are not pictures are left out:
  "notes.txt", ".DS_Store", "data.csv" and 1 more.'

The table and the left-out sentences show at once, even before the server's
limits are known. Save the pictures is disabled, with the reason, in this
order: fewer than 2 classes with 2 or more pictures ("A classifier
needs at least 2 classes with 2 or more pictures each, and this folder has 1.
Choose a folder with a subfolder of pictures for each class."); more classes
or pictures than the server's limits (`categories_max`, `pictures_max` of `GET
/api/datasets`: "This folder has 1,001 classes; this program takes at most
1,000. Choose a folder with fewer subfolders.", "The classes of this folder
hold 130,000 pictures; this program keeps at most 120,000 in one dataset.
Choose a folder with fewer pictures."); the limits are not known yet ("The
program's limits for datasets are not known yet, so the pictures wait. Wait
until the program has answered.", or with the list's failure sentence and "The
page asks again every few seconds."; it does, every 5 s while the screen
shows); 20 datasets kept ("This program keeps at
most 20 datasets, and there are 20. Delete a dataset you no longer need on the
Datasets screen, then try again."); the name: "Type a name for the
dataset.", "The dataset name has 81 characters; the limit is 80. Shorten it.",
"The dataset name may not hold line breaks, control characters or
text-direction marks."

The page creates the dataset (`POST /api/datasets`), sends pictures one at a
time, then finishes the dataset. The browser sends upright PNGs and JPEGs
directly. It converts other pictures to upright PNGs at full resolution.
The server stores a 300 × 200 picture at 300 × 200 pixels.
"Sending 340 pictures." is announced at the start and 'The dataset "leaves" is
saved: 6 classes, 3,400 pictures.' at the end, when the focus goes to the
saved heading. A picture the browser cannot open, or the server refuses as not
an image, is not taken ("healthy/x.jpg: this browser cannot open it as a
picture.", or the server's sentence) and the send goes on. A class that keeps
fewer than 2 pictures is left out by the server: 'The class "x" is left out:
the program took 1 picture of it, and a class needs at least 2.' Stop ends the
send, deletes the unfinished dataset (a Stop while the dataset is being made
waits for its id; a picture being written makes the server refuse the delete
for a moment, so it is asked again up to 6 times, 0.5 s apart) and shows
"Sending stopped. The pictures sent so far were deleted."
(`#classifiers-send-note`); the choice stays. Any
other failure (lost contact, `dataset_broken`, a deleted or removed dataset)
shows `#classifiers-send-error`, "The pictures were not saved." and the
server's sentence, and deletes the unfinished dataset too. If deletion
fails, the server removes the upload after an hour of inactivity. When too few
classes keep 2 pictures at the finish, the page says "Fewer than 2 classes
kept 2 or more pictures that the program could take." It explains which
dataset limit the upload reached or names the first picture it refused and
gives the reason. Otherwise it asks for a folder with more pictures. A
dataset that reaches the server's picture or byte limit is finished with the
pictures sent, and the rest is named among the left-out lines with the
server's sentence. Closing the dialog during an upload asks first: “Stop
sending? What was sent so far is deleted.” with “Keep sending” and “Stop and
close”. “Back to source” asks the same with “Stop and go back”. Stopping ends
the transfer and asks the server to delete the unfinished dataset. During “Finishing the
dataset” the server completes the save and the page refreshes the list.
When the page closes during an upload, it also requests deletion unless the
server has started the finish step.

**The Hugging Face source** (`classifiers-hub.js`; the server's routes are
"Hugging Face datasets" in [`docs/API.md`](docs/API.md)). Every class name,
licence, config, column and refusal sentence comes from a remote service
through the server and goes into the page only as text.

| Element | Shows / sends |
| --- | --- |
| `#classifiers-hub-address`, `#classifiers-hub-look-up` | The image controls look up the chosen repository automatically. The catalogue dialog can show the read-only address and “Look it up” to retry a failed lookup or refresh a changed dataset. |
| `#classifiers-hub-status` | `role="status"`: "Looking up uoft-cs/cifar10 on Hugging Face…" |
| `#classifiers-hub-error` | `role="alert"`: the server's sentence of a refused look-up or download (not found or gated, no class column, too large to page, `hub_busy` "2 Hugging Face look-ups are running already. …", `dataset_changed` "… changed on Hugging Face since the look-up; look it up again."), of a failed download (`result.summary`: the error, then "Kept 412 of 2,000 pictures." or that they were deleted), "This address names no download of a dataset. Look up a dataset to download one.", "The program no longer knows this download: it was restarted, or many newer tasks have ended since." |
| `#classifiers-hub-note` | `role="status"`, after a stop or a failure. Stopped: the server's `result.summary`, "Stopped; kept 412 of 2,000 pictures." or "Stopped; the 3 pictures saved so far were deleted: a dataset needs 2 classes with 2 or more pictures." Failed with pictures kept: 'The dataset "cifar10" holds the pictures saved before the error.' With pictures kept also `#classifiers-hub-kept-details` ("Missing classes: ship, truck and 3 more."; "Classes with fewer pictures than planned: ship (12 of 200)."; "Not all test pictures arrived. Each class without any got some of its training pictures instead.") and `#classifiers-hub-open` "Open the dataset", which closes the dialog and shows the dataset's row |
| `#classifiers-hub-heading`, `#classifiers-hub-summary` | The dataset as the Hub spells it; "10 classes · 50,000 pictures for training · 10,000 held out" ("training pictures not given" / "held-out pictures not given" without counts). The focus goes to the heading after a look-up, and "uoft-cs/cifar10: 10 classes." is announced ("choose a config." / "choose the class column.") |
| `#classifiers-hub-licence`, `#classifiers-hub-revision` | The licence sentence as the server gives it ("Licence on Hugging Face: unknown."); "Revision 0b2714987fbe: the pictures come from this version of the dataset." (the whole commit as its `title`) |
| `#classifiers-hub-config`, `#classifiers-hub-column` | "Config" (shown with 2 or more configs; "Choose a config" first when the server chose none; a change looks the dataset up again with that config) and "Class column" (shown with 2 or more class columns; "Choose a class column" first; a change shows its classes, no new look-up). Until a choice: `#classifiers-hub-choice-note` "uoft-cs/x comes in several configs. Choose one to see its classes." / "Choose the class column to see its classes." |
| `#classifiers-hub-class-list` | The table of the folder's saved state: "Class", "For training", "Held out": the pictures each class has on Hugging Face, "not given" where the service has no count, "none" without a test part |
| `#classifiers-hub-parts` | 'The pictures for training come from the part "train" of the dataset, the held-out ones from "test".'; without a test part: "<dataset> has no test part, so the program keeps 1 picture in 10 of each class away from training, as it does for a folder." |
| `#classifiers-hub-training`, `#classifiers-hub-held-out` | "Pictures per class for training" (first 500) and "Pictures per class held out" (first 100; hidden without a test part): the server's `defaults`. "All of them" under each only when every count is known and the whole dataset fits in one dataset (`pictures_max`); ticked, the box is disabled with "All the pictures of each class are taken." |
| `#classifiers-hub-estimate` | "50 pictures in all (30 for training, 20 held out). We estimate the download will take 3 s. Large pictures or a dataset arranged by class can take longer." The dialog uses the cap or the available count for each class, whichever is smaller. It estimates the time from `seconds_per_picture`, `rows_per_page` and `seconds_per_rows_page`. Parallel requests can finish faster than this estimate. |
| `#classifiers-hub-name` | "Dataset name", first the server's `suggested_name`; the store's name rule as for a folder |
| `#classifiers-hub-download` | "Download and convert" (`POST /api/hub-datasets/download`). Disabled, in this order: "Wait until the look-up has ended."; '<dataset> changed on Hugging Face since the look-up. Press "Look it up" to read it again.' (after `dataset_changed`); "Choose a config first."; "Choose the class column first."; a box's rule ('"Pictures per class for training" must be a whole number from 1 to 120,000.'); "This choice makes 140,200 pictures; a dataset holds at most 120,000. Choose fewer pictures per class."; the store's limits and the name, as Save the pictures; "Starting the download…" |
| `#classifiers-hub-task-title`, `#classifiers-hub-progress-text`, `-eta`, `-bar`, `#classifiers-hub-stop` | State `downloading`: the task's title ("Download cifar10"), the server's "Saving picture 12 of 50" ("Starts after …" while it waits), "about 40 s left", the bar, the note "You can leave this page; the download goes on while the program runs. Stop keeps the pictures saved so far if at least 2 classes have 2 or more." and "Stop" (disabled with "Stopping…" until the task has ended) |

The server saves PNGs at the resolution the Hugging Face dataset viewer supplies.
Closing the dialog during a download leaves the server running it.
“Stop” in the dialog or “Cancel download” in Activity discards the partial
download. On success, the dialog shows the saved dataset and the number of
pictures the server skipped. Activity links to the saved row in Datasets.

## Classifiers (`#screen-classifiers`)

The navigation link “Train” and Home tile “Train Image Classifiers” open
`#classifiers`. A classifier sorts pictures into classes. The
[server API](docs/API.md#classifier-training) calls each class a category.
[Train routes](docs/CLIENT.md#classifiers) identify the dataset, starting
point, training run or classifier. Moving between views focuses the heading.

**Train Image Classifiers** (`#classifiers-lists`) opens with Training runs,
followed by Image datasets and Trained models. The first section shows the
queue and the three most recent ended runs. The other sections each show
the three newest entries. “Show all” and “Show recent” apply to one section
at a time.
Live updates keep rows with keyboard focus, a rename or a pending removal.

| Element | Action |
| --- | --- |
| `#classifiers-new-link` | “Train a new classifier” opens `#classifiers/new`. Without a trainable dataset, “Open Datasets” or “Add an image dataset” opens `#datasets/image`. |
| `#classifiers-classify-link` | “Classify pictures” opens `#classifiers/classify` when a trained model is usable. |
| `#classifiers-back-link` | “Back to classifiers” returns to the lists from the other views. |
| `#classifiers-datasets` | “Open Datasets” opens `#datasets/image`. Each dataset name links to its row. The list shows resolution, class and picture counts, source, date and status. Ready rows offer Transform. Train with it requires one known resolution. Delete and Remove from library follow the [Datasets rules](#datasets-screen-datasets). |
| `#classifiers-models` | “Open Models” opens `#checkpoints/classify`. Each model name links to its pane. |

**The step row** (`#classifiers-steps`) shows “1 Dataset · 2 Network · 3 Train”.
The current step has `aria-current="step"`. When the user continues a model or
reuses its layers, the Network step has a dashed circle and explains that training uses the
model’s network.

**Step 1 “Dataset”** (`#classifiers-new`) lists ready image datasets
with one known resolution. Choosing one or pressing “Train with it” opens “Choose a starting point” (the `chosen`
state of `#classifiers-train`). “Change the dataset” returns to the picker.

- “Start from scratch” offers “Next: network” to choose or build a network.
- “Continue a trained model” offers models with matching input dimensions,
  identical class names in the same order and room for more epochs. “Next: train” skips Network.
- “Reuse a trained model for other classes” (`#classifiers-train-start-reuse`)
  offers models with matching input dimensions, whatever their classes, and
  also skips Network.

The page explains when no compatible model exists. If the selected model
disappears, choose another or start from scratch.

**Step 2 “Network”** (`#classifiers-network`, `classifiers-network.js`) loads
the dataset and the available layer kinds. If either is unavailable, the
page explains why. Otherwise, the header shows the dataset name, classes
and picture counts. “Change the starting point” returns to step 1.

Both “Ready-made” and “My own” start with the dataset width and height.
Changing either box previews a new input size. A mismatch explains why
training cannot start. “Use dataset size” restores both values. “Transform
a copy” opens Datasets with the proposed dimensions. Both modes show the
stack, with fixed cards for the ready-made network. Choose “My own” to
change layers or start from an existing stack.

| Element | Shows / does |
| --- | --- |
| `#classifiers-network-starts` "Start from" | One button per starting stack of the server, with its name: "Ready-made network", "Small network", "Empty". It replaces the stack; when the stack has layers it asks first ("Replace your layers?", 'The 5 layers of your network are replaced by the 4 layers of "Small network".', "Replace" / "Keep"). Announced: 'Started from "Small network": 4 layers.' "My own" chosen the first time starts empty |
| `#classifiers-network-kinds` "Add a layer" | The palette: one button per kind the server lists, its name ("Convolution", "Max pool", "Average pool", "Normalisation", "Dropout", "Fully connected") and one line of what it does ("Looks for small patterns, such as edges and spots, all over the picture.", "Makes the picture smaller, keeping the strongest value of each patch.", "... keeping the average of each patch.", "Keeps the numbers in a steady range, which steadies training.", "Turns off a share of the values at random while training, so the network does not learn the pictures by heart.", "Joins every value to each of its units; used near the end."). A press appends the layer before the classes card ("Added a convolution as layer 5."; the focus stays on the button, so several can be added). At the server's `layers_max` every button is disabled with "The network has 32 layers, the most this program builds. Remove a layer to add another." Beside the stack from 992 px, under it below (where a new layer appears) |
| `#classifiers-network-stack` | “Picture”, the layers in order and “Classes”. Each card shows output width × height × depth and parameters including biases. Only “My own” offers editable layer settings, “Move up”, “Move down” and “Remove”. Empty boxes use the defaults in grey. Padding follows the filter size. The first and last layer omit impossible moves. A move keeps focus on its card. Removal focuses the next card, previous card or “Add a layer”. |
| `#classifiers-network-total` | Layer count, total parameters and estimated memory per network copy, or “Checking the network…” or the server's error. |
| `#classifiers-network-check-error` | `role="alert"`, when a check request failed (lost contact, a refusal of the request): the sentence and "Check again". Every card then shows "-": the page does not keep figures it cannot vouch for. A check answering that the dataset is gone (404) shows the `unusable` state "There is no such dataset; it may have been deleted." instead |
| `#classifiers-network-next` | “Next: train” opens step 3 only when both dimensions match the dataset and the latest check succeeds. |

The editor sends the dataset and input dimensions to `POST /api/networks/check`
and includes layers for “My own”. It waits 300 ms after typing and checks
other changes immediately. It clears old figures while waiting and ignores
obsolete replies. The first error marks the relevant card. Cards without a
report show “-”.

Drag-and-drop is not offered: "Move up" and "Move down" do the same with a
mouse, a finger and the keyboard, and on a phone a drag inside a long
scrolling page is easy to start by mistake (the owner's rule: ease of use
first). The editor saves the mode and custom layers in `localStorage`
under `webui.classifiers.network`. The editor’s history entry keeps the
dataset id, dimensions and network together. The fresh training form keeps its own copy for its
summary and submission. Back, Forward and reload can restore those choices
even without local storage. “Change the network” opens the form’s network.

**Step 3 "Train"** (`#classifiers-train`, `classifiers-train.js`). The words
epoch, learning rate, optimizer and batch are used as they are (owner's
decision). Each control has help text. The page reads defaults and limits
from `GET /api/classifier-training` and the training picture count from
`GET /api/datasets/<id>`. The page sets `data-state` on `#classifiers-train`.

| State | Shows |
| --- | --- |
| `loading` | `#classifiers-train-status` (`role="status"`): "Reading the dataset…" / "Reading the training…" |
| `unusable` | `#classifiers-train-unavailable` explains a missing or unfinished dataset, a missing or incompatible model, unavailable settings or an unknown run. The page rejects a job for another dataset or task. “Back to classifiers” returns to the lists. |
| `ready` | `#classifiers-train-network` names the network for fresh training, the model and saved epoch for continuation, or the model whose layers are reused. “Change the starting point” returns to step 1. “Change the network” opens step 2 for fresh training. |
| `queued`, `running` | The header, the settings line, the progress panel, the epoch section |
| `done`, `cancelled`, `failed` | The header, the settings line, the ending, the epoch section |

The header: `#classifiers-train-heading` 'Dataset "shapes"' and
`#classifiers-train-dataset-summary` "64 × 48 · 4 classes · 197 pictures for training ·
22 held out" ("This dataset is no longer in the list of datasets." when it
was deleted after its training).

**Continuing a trained model.** The page verifies the model and dataset again
when Train opens. If either is missing or their dimensions or ordered
class names differ, the page explains why training cannot start. When
only the dimensions differ, it offers to transform a copy if the server
returns `resize_dataset`. A continued run saves a new model and
leaves the original unchanged. The form shows the following details.

- “More epochs” counts from the saved model’s best epoch. When that epoch
  came before the last one, the page shows both numbers.
- The optimizer starts afresh on the saved weights, so the first new epoch
  may lose a little accuracy.
- When two or more datasets match, “Dataset with matching resolution and
  classes” opens Train with the same model and the selected dataset.

**Reusing a trained model.** The form is that of a fresh training without
“Change the network”. `#classifiers-train-start-note` says “All layers are
trained further. The class layer starts from new weights.” When only the
picture size differs, the page offers to transform a copy to the model’s size.

The form. An empty box uses the default, shown in grey as its placeholder
("An empty box uses the default, shown in grey."):

| Control | Help sentence |
| --- | --- |
| `#classifiers-train-name` "Model name" (the dataset's name first) | "The trained model's name in the lists of models." |
| `#classifiers-train-optimizer` "Optimizer" (the server's list and default) | "The method that changes the network's weights after each batch of pictures." |
| `#classifiers-train-learning-rate` "Learning rate" (placeholder: the chosen optimizer's own default, so the default follows the optimizer until the user types a value) | "How big each change is: too high and training jumps around, too low and it is slow." |
| `#classifiers-train-epochs` "Epochs" | "How many times training goes through all the training pictures." |
| `#classifiers-train-batch-size` "Batch size" | "How many pictures the network sees before each change of its weights." |
| Under `#classifiers-train-more` "More settings" (closed unless a value under it is set): `#classifiers-train-learning-rate-decay` "Learning rate decay" | "The part taken off the learning rate per epoch, applied every 10 epochs at once: the default 0.01 multiplies it by 0.904 every 10 epochs. 0 keeps the learning rate as it is." (10, 0.01 and 0.904 come from the server's `staircase_epochs` and default) |
| `#classifiers-train-l2-decay` "L2 decay" | "Pulls every weight a little toward 0 at each change, which can help the model on pictures it has not seen." |
| `#classifiers-train-momentum` "Momentum" | "How much of the last change each new change keeps." Disabled unless the optimizer uses it, with `#classifiers-train-momentum-reason` "Only SGD uses momentum; Adam does not, so this box is off." |
| `#classifiers-train-colour-shift` "Random colour change" | "Changes the strength of red, green and blue at random, by up to this part. 0 is off." |
| `#classifiers-train-flip` "Flip pictures left to right at random" | "Training also sees mirrored pictures; turn it off when a mirrored picture belongs to another class, as with letters." |
| `#classifiers-train-grey` "Also train on grey copies" (off) | "About a quarter of the training pictures are shown in grey. Turn it on when colour should not decide the class." |

When a dataset has fewer training pictures than the server's default batch
size, the form uses the training picture count as the default. For continued
training, the default for “More epochs” cannot exceed the model's remaining
epochs. In both cases the placeholder shows the reduced default and the help
text explains it. The form leaves entered values alone.

Then `#classifiers-train-defaults` "Back to the defaults" (empties every box
and sets the server's optimizer, flip and grey copies; the name stays; announced), the
note "Other tasks wait while a training runs: the program does one task at a
time, in the order they were started.", `#classifiers-train-error` and
`#classifiers-train-start` "Start training" with
`#classifiers-train-start-reason`. For continued training, Start checks the number of
remaining epochs first. Other reasons for disabling Start include
the name rule of added models ("The name must have 1 to 80 characters, ...");
a box out of its range ("Epochs in the training settings must be a whole
number from 1 to 500, or empty for the default.", "... under More settings
..."); a batch larger than the dataset's training pictures (the server's
sentence "The batch size (300) is larger than the 197 training pictures of
this dataset. Choose 197 or less."); a value the server refused, until that
box changes. A refusal shows "The training did not start." and the server's
sentence in `#classifiers-train-error` (`role="alert"`, the only time it is
said), marks the box it names (`is-invalid`, `aria-invalid`, More settings
opened; the mark and the sentence stay until that box is edited) and focuses
it; a refusal that names no box focuses the name box when Start is still
disabled. The Network step shows the memory estimate per copy.

Start sends `POST /api/classifier-training` with entered values and any reduced
defaults for empty boxes. The page sends momentum only when enabled. Fresh runs
include `input_width` and `input_height` after another network check.
“My own” adds `layers`. Continued training sends `start_from` and keeps
the model's network and input dimensions; reused layers send `reuse_from`. The page shows any network refusal like other refusals.
If the form is still open when training starts, the page replaces the address
with `#classifiers/train/<dataset id>/<job id>` and focuses Stop. A reload
shows the same training. A user who left the form meanwhile
stays where they are (Activity and Training runs show the run). An
address whose dataset id has a malformed `%` escape is the lists view. While it
waits or runs:

| Element | Shows |
| --- | --- |
| `#classifiers-train-settings-summary` | 'Model "Shapes" · your own network of 6 layers · input 64 × 48 · Adam, learning rate 0.001 · 5 epochs, batch 32 · flip on' ("the ready-made network"; from the job's `network` and `settings`; the batch is the one used); a continued training: 'Model "Shapes more" · continued from "Shapes" after its epoch 6 · ... · 2 more epochs, batch 32 · ...'; before it starts, "8 epochs in total" replaces the settings |
| `#classifiers-train-epoch-text` | "Waiting", "Reading the dataset", "Epoch 3 of 5", "Stopping…" |
| `#classifiers-train-progress-text`, `-eta`, `-bar` | "Batch 1 of 6" (waiting: "Starts after ..." of `webui.jobProgressText`); "0:08 · about 10 s left" (`jobElapsedText`, `jobEtaText`; the held-out passes are not in the fraction, so the estimate runs a little short) |
| `#classifiers-train-best` | "Best so far: held-out accuracy 100% on 22 of 22 pictures (epoch 2)." |
| `#classifiers-train-stop-note` | What Stop does, said before it is pressed, true whenever it takes effect (a Stop during an epoch's held-out pass waits for that pass): "Stop keeps the best model of the epochs that have ended when it takes effect; none has ended yet.", "... when it takes effect (so far epoch 2).", while waiting "Nothing is trained yet: removing it from the queue keeps nothing."; a failed Stop request puts its sentence here until the next Stop |
| `#classifiers-train-stop` | "Stop" ("Remove from the queue" while waiting); from the press until the job ends disabled with "The training is stopping: the program ends it after the batch or held-out pass under way." (a poll answered before the server saw the cancel does not enable it again; a failed request does) |

The epoch section `#classifiers-train-epoch-section` "Accuracy per epoch"
(hidden until an epoch ended): a legend (solid "Held-out pictures", dashed
"Training pictures"), the chart `#classifiers-train-chart`, the table
`#classifiers-train-epoch-list` "Epoch", "Training accuracy", "Held-out
accuracy", "Learning rate" (plain decimals, never "0" for a rate above 0),
"Time" ("2 (best)" marks the kept epoch once the training ended), for a
continued training the whole list: the starting model's epochs, then the new
ones, the first new one marked "7 (continued here)", a dashed vertical line
"continued" in the chart between them and the note 'Epochs 1 to 6 are
"Shapes"'s, carried over; this training continued it from epoch 7.', and a note
on what the two accuracies are: training accuracy is the share of the epoch's
training pictures (as training changes them) the network got right while it
learned from them; held-out accuracy is measured after the epoch on pictures
training never sees. A poll adds only the new epochs' rows (all rows again
when the best mark appears); the chart is drawn again only when the epoch count
or its width changed. The chart is an
inline SVG built by DOM calls: y 0 to 100%, x epoch 1 to E, two 2-pixel lines
(held-out solid blue, training dashed orange: the first two slots of the
dataviz reference palette, stepped for each colour theme, so they never differ
by colour alone), a dot per epoch up to 60 epochs with a `title` tooltip,
`role="img"` and the label "Chart of the training and held-out accuracy per
epoch; the table below gives the same numbers." The table is the text
alternative. Announced: the start ("Training started.", or "The training
waits. Starts after ..."), the first and the last epoch and any other one when
the last such sentence is 30 s old ("Epoch 3 of 50 ended: held-out accuracy
96%."), and the end when this page saw the training wait or run, also when
another screen is shown by then (opening an ended training says nothing). The
progress text is not a live region. The page keeps watching the shown training
while another screen is shown, and follows it (`webui.jobs.follow`, so Activity
does not say its end twice); opening another training or the form releases it
(`webui.jobs.unfollow`), and Activity announces it again.

The ending (`#classifiers-train-end-heading` takes the focus when Stop had
it): "Training ended", "Training stopped" or "Training failed";
`#classifiers-train-end-text` the server's `summary` ('Trained 5 epochs. Kept
the network of epoch 2 (held-out accuracy 100% on 22 of 22 pictures) as
"Shapes C5".', 'Stopped after 1 of 30 epochs. Kept ...', "Stopped before the
first epoch ended, so nothing was kept."), the job's error when it failed, or
"It was removed from the queue before it started, so nothing was kept."
When the server saves a model, `#classifiers-train-where` names it.
“Classify pictures” opens `#classifiers/classify/<model id>` and “View in
Models” opens `#checkpoints/classify/<model id>`. The result also offers
“Back to classifiers” and two ways to reopen step 3.

- “Train from scratch” (`#classifiers-train-from-scratch`) restores the run’s
  network and input dimensions and starts with new weights, even after a
  continued run. Disable it and show the reason if the network, dimensions
  or training settings are missing. Ask before replacing a different,
  nonempty “My own” stack with the run’s custom layers. Cancel leaves the
  result open. Explain any failure to restore the network.
- Show “Train more” (`#classifiers-train-continue`) only when the run saved
  a model, including after Stop. Check that model’s epoch limit and compatible
  datasets as in Trained models below. Use its saved weights.

Both actions save a separate model when training succeeds. On the same
dataset, restore the original form entries when available. After a reload,
use the run’s `settings` and `name`, including the actual batch size.
Leave values equal to the server defaults blank. A different dataset
starts with its name and the defaults. Focus the name box.

A restarted program ends a watched training that waited or ran: "The program was
restarted, which ended this training. When the program was stopped normally,
it kept the best model of the ended epochs and lists it on the Models screen."
(when no epoch had ended: "No epoch had ended, so nothing was kept.")

The **Training runs** section (`#classifiers-trainings`) shows running and queued runs
first, then ended runs from the current server session, newest first.
`#classifiers-trainings-count` counts running, queued and ended runs. The
empty list reads “No recent training runs.” Rows show the model, settings,
dataset, status, progress and best held-out accuracy. The settings line under
the model name reads “your own network of 6 layers · Adam, learning rate
0.001 · 5 epochs, batch 32 · flip on”, then “grey copies on” and “random
colour change 0.1” when used. A continued run’s line begins
“continued from "Shapes" after its epoch 6”, one with reused layers “reuses
the layers of "Shapes"”. Before a run starts, its line
gives the epoch count without optimizer, batch and flip; a continued run’s
line then gives no network and counts the starting model’s epochs too: “8
epochs in total”. Below 768 px each row stacks its fields and actions. Image
datasets and Trained models use lists at every width.

- A saved model name links to Models and a dataset name links to Datasets
  while those entries exist. “Open” always opens the run, as does its
  Activity title.
- “Remove from the queue” cancels a queued run. A running row shows a
  progress bar and “Stop”. If the focused action disappears when a run ends,
  “Open” takes focus.
- “Compare” is a checkbox on runs with at least one ended epoch of their own.
  One chosen run shows “Choose one more run to compare.” Four disable the
  other boxes: “Compare at most 4 runs.” Collapsing the list keeps the choice.
  A server restart clears it, and a run that leaves the list leaves the
  comparison.

Two to four chosen runs open **Compare runs** (`#classifiers-compare`) under the
list; “Clear” closes it. The chart has the look of the Train view’s chart and one
held-out accuracy line per run. Each line has its own colour (the first four
slots of the dataviz reference palette), dashes and legend name, which the run
keeps while chosen. Runs with the same model name also show when they ended. A
continued run’s line covers only its own epochs, at their real numbers, and a
note says where it starts. The table lists each run’s dataset, input size,
network, starting point and training settings, then its status, best accuracy,
held-out pictures and the time of its ended epochs. A setting row that is not
the same for all runs is tinted and says “Differs”, or “Differs (layers)” for
different networks with the same description. Datasets compare by id; different
ones add a note that the accuracies were measured on different pictures. On a
phone the table scrolls sideways with its first column in view.

The **Trained models** section (`#classifiers-models`, `classifiers-classify.js`) lists
`classify` entries with `trained_by_user`, newest first. Each `tpl-trained-row`
shows the training date, dataset, input size, class count, held-out accuracy and available
network and starting point details. When the original dataset is still
available, its name links to that row in Datasets. The actions are “Classify
pictures”, “Train more”, “Training details”, “Save to a file”, “Rename” and “Delete”. “Train more” opens
step 3 with this model and its original dataset, or the first compatible
dataset if the original is missing or incompatible. The button explains
when there is no compatible dataset or the model has reached the epoch
limit. The row and Models pane can offer “Transform a copy” when the
original dataset has matching classes but needs resizing.

Rename opens an inline form with Save and Cancel. Escape cancels the edit.
Delete asks for confirmation and leaves the dataset in place. Loading the
model or queuing or running a classification with it disables Delete.
After deletion, focus moves to a neighbouring Delete button or the heading.
A damaged model has only the Delete action in this list.

The empty list reads “Training saves the model with the best held-out
accuracy here.”

**Save to a file** (`classifiers-file.js`, in the row and in Training details)
downloads “<name> classifier.zip”. Below the button: “Preparing the file. This
takes a few seconds for a large model…”; the same button of other models says
“Wait until the other file is ready.” A failure shows above the list or below the
button as “The file of "<name>" was not saved.” and the server's sentence.

**Add a classifier from a file…** (`#classifiers-add-file`, beside the heading)
opens `#add-classifier-dialog`. The user chooses or drops one ZIP file, then
presses “Add classifier”. It says “Sending the file…”, then “Checking the file
and adding the classifier…”. Closing it while the file is sent asks first;
once the server has the file, closing leaves the server at work, and a failure shows
above the list. A refusal shows the server's sentence, and the button sends the
file again. At the end: “"Shapes (2)" is now in Trained models. A model named
"Shapes" was already here, so the new one has another name. You can rename it in
the list.” (only the first sentence for a free name), with “Close” and “Classify
pictures”.

**Training details** (`#classifiers-details`, `classifiers-details.js`) shows
the training record of one saved model, from top to bottom:

- The model name, “Save to a file”, a facts line ('Trained on "Shapes" · held-out accuracy 95.5%
  on 22 of 24 pictures (epoch 9) · 11 epochs · trained today') and “View in
  Models”.
- “Accuracy per epoch” with the chart and table of the Train view. A missing
  learning rate or time reads “not recorded”. Without recorded epochs: “This
  model has no record of its epochs.”
- “Settings”: the setting rows of Compare runs, then input size, network and
  starting point (“the layers of "Shapes"” for reused layers; a model continued
  from such a one adds “First starting point”). A missing value reads “not recorded”, but a record from
  before the grey and colour settings reads “on” and “0”, as it was trained.
- “Trainings in this model”, only for a continued model: one row per training
  with its epochs, dataset and settings.
- “Use it in your own program”: what the three files of the ZIP hold, with this
  model's input size, and a closed “Pascal example” with “Copy”. A model with
  `is_legacy_input` has a sentence instead of the example, since Classify
  prepares pictures for it in another way.

While reading: “Reading the training details…”. A missing or damaged model
shows an alert with “Back to classifiers”; a model deleted while the view is
open shows “This model was deleted.” A new name appears at once.

The **Classify view** (`#screen-classify`, `classifiers-classify.js`) inside
Train uses the shared picture screen with prefix `classify` and the task
screens’ `data-screen-state`.

| Element | Shows / sends |
| --- | --- |
| `#classify-status`, `#classify-unavailable` | “Reading the list of models…” while checking. An alert explains missing or unusable models and links back to Train. |
| `#classify-view-model` | “View in Models” opens the selected classifier’s pane. |
| `#classify-checkpoint-choice` | "Model: <name>" with one trained model, a select "Model" with several (a choice changes the address); "All trained models" links to `#classifiers` |
| `#classify-model-facts` | 'Trained on "Shapes" · input 64 × 48 px · 4 classes: "circle", "cross", "square" and "triangle" · held-out accuracy 100% on 24 of 24 pictures · 8 epochs · your own network of 3 layers · continued from "Shapes" after its epoch 6 · trained today' (at most 8 class names, then "and 3 more"; the network and the start only when the server gives them) |
| `#classify-drop` | Drop, paste or choose a picture, or press one in View pictures. If that one cannot be fetched: “This picture could not be read. Choose another picture.” For a picture above the pixel or side limit `#classify-choice-shrink` “Use it at 2508 × 1672” works as `#cutout-choice-shrink`. The browser sends the picture at the size shown. The server resizes it to the model’s input for classification. |
| `#classify-submit`, `#classify-stop` | "Classify" (reason "Choose a picture first." and the task screen's model reasons), Stop while it loads or runs |
| `#classify-progress` | The model's loading phases, then the job's text; while another task runs: "Starts after <task>. The program does one task at a time, so this picture waits." |
| `#classify-result` | The picture, the size it was sent at and elapsed time. `#classify-result-model` names the answering model and its input dimensions, including when another model is selected. `#classify-best` and `#classify-classes` show the best answer and ranked probabilities. `#classify-class-count` gives the total. `#classify-weak-note` flags a lead below 15 percentage points. The note explains that the model always picks one of its classes. “Classify another picture” clears the picture and keeps the model. |
| `#classify-known-class` | Under the best answer, for a picture sent from View pictures: “The model agrees with the dataset: circle.”, “The model does not agree with the dataset. The dataset class is circle.” or “The dataset class is circle. This model does not have that class, so there is no comparison.” Until the model’s classes are known it reads “The dataset class is circle.” For a training picture the line adds “This is a training picture, so the model may have seen it.”, except when the model does not have the class. Hidden for other pictures and after a reload. |
| `#classify-explanation` | Below the classes. “Why this answer?” (`#classify-explain`) lays an orange map over the picture (`#classify-map`) for the most likely class and shows the picture larger, up to 20rem, in its own shape. The select “Class to explain” then offers the listed classes. While a map is made: progress and Stop. With a map: “Map opacity” (0 to 100%, 60% at first), “The stronger the orange, the more an area raised the score for "circle". The map is coarse and approximate. It does not prove why the model gave this answer, or that the answer is right.” and “Hide the map”. Without evidence: “No area raised the score for this class.” A network without a convolution layer gets the server’s sentence. The button is disabled with a reason when the model was deleted or is damaged. Another result, another model or leaving the view hides the map. |
| `#classify-recent` | Cards show the picture, best answer, answering model and input size when known, with Open and Delete. |
| `#classify-batch` | For 2 to 50 pictures from one choice, drop or paste, in place of the drop area and the result (`#classify-single`) |
| `#classify-batch-refusal` | Above either layout: “Choose up to 50 pictures at once. You chose 73.”, or the wait for a classification that runs. The pictures are not taken. |

The view follows a classification only when it is of the address's model: one
of another model (another tab) is left to Activity, and opening another
model's address gives a followed one back to Activity, which announces its
end. The address's model is this page's model for the task whatever another
tab chooses, so Classify always sends it. A picture dropped or pasted while
the view shows only its alert (no model, unknown or damaged model) is refused
with "No picture can be classified here. " and the alert's sentence.

**Several pictures.** The table names each picture with its status (Waiting,
Sending, Classifying, Done, Failed, Stopped), best class, probability and a
note: “Close call” for a lead below 15 percentage points, or why it failed. On a
phone each picture is a block. “Classify 30 pictures”, under “Large pictures are
made smaller before they are sent.”, sends them one after another to the model
chosen at that moment, which the panel names; the run goes on in a hidden tab
and on other screens. While it runs the panel shows “7 of 30”, what the picture
waits for and Stop, and takes no other picture. A picture that cannot be opened
or classified fails alone. Lost contact, a restarted program or a model that is
missing or does not load ends the run with one sentence, and the pictures left
read Stopped. “This page lost contact with the program, so the other pictures
were not classified. When the program answers again, classify the pictures
left.” or “The program was restarted, so the other pictures were not classified
yet. You can classify the pictures left.” The browser asks before the page closes during a run; a reload
ends it.

A Done row, also during the run, has a thumbnail, the button “Show <name> and
its classes”. It opens the dialog `#classify-picture-dialog`, titled with the
file name: the larger picture, the ranked classes with bars and their count as
for one picture, and the close-call sentence. “3 of 29 classified pictures” is
beside “Previous” and “Next”, which follow the visible Done rows in table order
and stop at the ends. A picture that does not load reads “WebUI could not load
this picture. It may have been deleted from the server. Its classes are still
shown.” Close and Escape put the focus on the thumbnail of the picture shown
last. Another address, or another choice of pictures, closes the dialog.

At the end, also after Stop, the panel shows and announces “Classified 29 of 30
pictures.” and the best classes, largest first (“dog: 17 · cat: 12 · 1 not
classified”). With pictures left, that is every row that is not Done, the button
reads “Classify the 22 pictures left” or “Classify the picture left” and takes
the focus Stop had; without any, “Choose other pictures” takes it. A press
classifies only those rows, and the count goes on (“8 of 30”). The table is of
one model: once a row is Done, with another model the button is disabled with
“The other pictures were classified with Shapes. Choose that model again to
classify the rest, or choose the pictures again.”
(`#classify-batch-submit-reason`). Without contact it is disabled with “The
program does not answer now. Wait until this page has contact with it again.”
When the model’s details are late: “The details of this model are being read
again. Try again in a moment.” “Save as CSV”
saves the table as `classified-pictures.csv` with the columns No., File, Status,
Best class, Probability (the model’s number, not “over 99%”), Close call, Model
and Error, and announces “CSV file saved.” One picture chosen or dropped then,
or “Close this list”, brings the single layout back.

**Add to a dataset.** After a run with the user's own pictures, “Add to a
dataset…” (`#classify-batch-add`) opens a panel (`#classify-add`) and a last
column “Right class”. The select “Dataset” has the datasets here with exactly
the model's classes and picture size, without external folders, the one that
trained the model first. Without one: “No dataset here has the same classes and
picture size as this model.”

- Each Done row gets a tick and a select, at first the model's answer. Nothing
  is ticked at first; a new class ticks the row. “Tick the pictures whose class
  you checked.”
- “Add 12 pictures” adds them one after another, with the part “Automatic” and
  with the progress, Stop, result and lost contact of View pictures. The table
  takes no other picture and starts no run meanwhile. An added row reads “Added
  · dog” and cannot be added again.
- “Added 12 pictures to "Pets".” comes with “Train more”, which opens the
  training form for this model and that dataset.
- The CSV file gets a last column “Right class” when the user ticked a row or
  set a class. It is empty for the other rows.

**Held-out pictures of a dataset**, sent from View pictures, use the same table
with a “Dataset class” column. The line above it (`#classify-batch-sample`)
reads “A sample of 50 of the 1,200 held-out pictures of "Shapes", spread evenly
over the classes. This is not the held-out accuracy of the whole dataset.”, with
“over 50 of 100 classes” when some classes are left out, or “All 24 held-out
pictures of "Shapes".” The note of a row says “Disagrees” when the best class is
not the dataset class, or “The model does not have this class”. A picture that
cannot be had fails alone: “This picture could not be read from the dataset.”
The end adds “Agrees with the dataset: 43 of 50” (`#classify-batch-agreement`),
which counts only classified pictures whose class the model has, or “This model
does not have the classes of these pictures, so there is no comparison.” The CSV
file gets two last columns: Dataset class and Agrees (Yes, No or empty).

When answers disagree, the end also shows and announces up to three pairs, the
dataset class first: “Most frequent mix-ups: cat taken for dog (3), fox taken
for dog (2)” (`#classify-batch-mix-ups`). “Disagreements only”
(`#classify-batch-disagreements`, `aria-pressed`), above the table, hides every
other row, also the failed, stopped and uncomparable ones, and says “7 of 50
pictures shown”. The CSV file still holds every picture. A new table, and each
run, starts with the button off.

The dialog of a thumbnail adds “Dataset class: cat”, with “Disagrees” or “The
model does not have this class” after it. With “Disagreements only” on, it
counts “3 of 7 disagreements” and visits only those.

The end of a single classification is announced once: "Most likely: cat, 87%.",
then the comparison with the dataset class if there is one; the focus goes to
"Classify another picture". In Activity the title of a classify links to
`#classifiers/classify/<model id>`, also while it waits.

## Checkpoints (`#screen-checkpoints`)

The visible title is "Models". A **group** is one model in several sizes; each
size (a **variant**) is one catalogue entry. The screen lists groups, never
entries; an entry's buttons are in the group's detail pane.

| Element | Shows / sends |
| --- | --- |
| `#checkpoints-add` | “Add a chat model” opens `#checkpoints/add`. |
| `#checkpoints-route-status` | The screen checks the catalogue when a link names an unknown model or Classifiers has no entries. This line reports progress, a missing model or a failed lookup. |
| `#checkpoints-search` | "Search models": a size matches when every word is found (any case) in the group name, the maker, or that size's name, label, repository id or description; a group lists its matching sizes ("alpha 72b" lists Alpha with its 72B size only). Applied 150 ms after the last key. Escape empties it. `/` focuses it when the focus is not in a text field |
| `#checkpoints-sort` | Label "Sort:". "Recommended first" (groups with the recommended entry of a task, then by name), "Name", "Smallest first" (by the smallest download of the group) |
| `checkpoints-task` radios | Legend "Task:". "All", "Chat", "Speak", "Music", "Image", "Image Enlarge", "Cut Out", "Colorize", "Blur Background", "Find Objects", "Erase", "Describe Pictures", "Transcribe", "Translate", "Search", "Classifiers" (trained models), each with the number of groups the list would show with that task chosen (`data-field="count-<task>"`; under Downloaded only, the local groups matching the search), so counts, rows and the spoken count agree; they scroll sideways on a phone. A choice replaces the hash with `#checkpoints/<task>` (`/<task>/<id>` while a pane is open; no new history entry) |
| `#checkpoints-downloaded-only` | "Downloaded only": hides `#checkpoints-all` |
| `#checkpoints-fits` | "Fits the server's memory", on by default: hides a size whose need at the precision in use, rounded as the memory warning rounds, is above `total_ram_bytes`; a group goes only when all its sizes go. A size without a known need stays ("Memory use not known"). When `total_ram_bytes` is null it is disabled and `#checkpoints-fits-reason` says "The server did not say how much memory it has, so models cannot be checked against it." (its `aria-describedby` only then) |
| `#checkpoints-more-filters` | `<details>` "More filters", closed; the summary adds " (2 on)" while some are set. `#checkpoints-maker` "Made by" (every `maker`), `#checkpoints-size` "Download size" (Any, Under 1 GB, 1 to 5 GB, 5 to 20 GB, Over 20 GB), `#checkpoints-licence` "Licence" (Any; "Free for any use" = `open`; "Non-commercial or research only" = `non-commercial`, `research`; "Other terms" = `other` or none). Size and licence filter sizes like the memory filter |
| `#checkpoints-disk-use`, `#checkpoints-disk-free`, `#checkpoints-folder-path` | "5.3 GB used", "212 GB free", "Folder on the server: <path>" |
| `#checkpoints-free-space` | "Free up space…" opens the dialog below. Hidden while no model can be listed there |
| `#checkpoints-result-count` | Visually hidden, `aria-live="polite"`: "24 models" after each change of the search or a filter |
| `#checkpoints-local`, `#checkpoints-local-list` | "On the server (3)": groups with a size that is not missing (partly downloaded, downloading, on disk, loading, in memory), in the task and matching the search; the other filters and the paging do not apply. Hidden when empty |
| `#checkpoints-all`, `#checkpoints-all-count`, `#checkpoints-all-list` | "All models (24 of 504 match)" ("(504)" when nothing is left out); 50 rows, `#checkpoints-more` "Show more" adds 50 |
| `#checkpoints-hidden-line` | While Fits the server's memory hides groups: "12 models are hidden because they need more memory than the server has." and `#checkpoints-show-hidden` "Show them" (turns the filter off; the focus goes to the checkbox) |
| `#checkpoints-empty` | An empty Classifiers catalogue offers “Train a classifier” (`#classifiers/new`). If filters hide matches, the page offers “Clear filters” or “Show them anyway” for the memory filter. A search miss under All or Chat offers “Not in the list? Add a chat model”. |
| `#checkpoint-pane-classifier` | For a usable trained model, “Classify pictures” opens `#classifiers/classify/<id>`. “Train more” opens `#classifiers/continue/<id>` after the compatibility check. “Training details” opens `#classifiers/details/<id>`. “Training dataset” links to `#datasets/image/<id>` for the original dataset when available. |
| `#checkpoint-pane-chat` | “Use in Chat” selects a chat model the user added and opens Chat. The button appears once the model is on disk. |

The filters except the search text and the task stay in `localStorage`
`webui.models.filters.v1` (`{downloadedOnly, fits, maker, size, licence,
sort}`).

Group row (`tpl-checkpoint-row`): one `button` (`data-action="open"`), named
by its name, task and sizes (local rows: states) through `aria-labelledby` and
described by the shown badges and the description, with
`data-field="name"` and the badges `recommended` ("Recommended"),
`non-commercial` ("Non-commercial", every size listed has licence kind
non-commercial or research), `added-by-user` ("Added by you", when `added_by_user` is true
and the model was not trained here), `trained-by-user` ("Your classifier", when
`trained_by_user` is true; its size row reads "Saved on the server · 1.2 MB"
with no Download or Delete, and the pane's button is "Delete" with the dialog of
the Trained models list),
`memory-marker` ("Needs more memory than the server has", every size
listed is too large), then `task`. In `#checkpoints-all-list`: `variants`
("0.5B to 3B", the sizes the filters leave; for Translate "6 language pairs"), `size` ("1.0 to 6.2 GB") and
`description` (that of the recommended size, else the first). In
`#checkpoints-local-list`: `states`, one span per size not missing ("0.5B
Downloaded · in memory now · 949 MB", "1.5B Downloaded · 2.9 GB"; the size on
disk stands behind a complete model, except one that comes with the program or
is imported from a folder). The button of the open pane's
row has `aria-current="true"`. From 768 px a row reads as columns, below as two or three
short lines.

Detail pane `#checkpoint-pane`: `data-pane="open"` on the screen shows it,
`closed` hides it. From 992 px a 26rem column beside the list (sticky), with
the close button `#checkpoint-pane-close`; below that it replaces the list,
with `#checkpoint-pane-back` "Back to models". Escape closes it. A row opens
it through its hash (a history entry, so Back closes it and a reload shows it
again). Closing goes Back when a row opened the pane. For “View in Models”
from Train or Classify, closing replaces the hash with `#checkpoints/classify`
and shows the Models list. Opening focuses `#checkpoint-pane-heading`.
When the user closes the pane or the pane disappears while it has focus,
the page returns focus to the row or, if absent, to the search box.
When an action's result hides its button
(Download becomes Cancel download), the focus goes to the size's button now
shown, else to the pane heading. It shows the
badges, `#checkpoint-pane-description`, `#checkpoint-pane-meta` ("Made by Qwen
· For Chat"), `#checkpoint-pane-licence` (the first size's licence sentence;
"Licence: free for any use." for licence kind `open` without one), then one
`tpl-checkpoint-variant` per size. Opening asks `GET /api/checkpoints/<id>`
for each size.

Each size in the pane and the checkpoint panel of a task screen show
`disk-warning` just above the buttons while the free disk space is below what
is still to download: "This needs about 6.2 GB more disk space; the server has
3.1 GB free. The download cannot start until there is enough room." Download
stays enabled, and the sentence is not shown when the free space is unknown.
After the sentence a button "Free up space…" (`data-action="free-space"`,
accessible name "Free up space… for <name>") opens the dialog below for this
model. It is hidden while no other model can be deleted.

Size item (`tpl-checkpoint-variant`), `data-state`:

| State | `data-field="state-text"` | Buttons |
| --- | --- | --- |
| `not-downloaded` | "Not downloaded" | Download |
| `partial` | "Partly downloaded · 1.2 GB here" ("under 1 MB here" below half a megabyte) | Continue download, plus a secondary "Delete files" |
| `downloading` | "Downloading · 42%", plus bar, bytes, ETA, current file and the download note | Cancel download |
| `on-disk` | "Downloaded", or "Downloaded · 1 file missing" | Get the missing file (only when one is missing), Delete |
| `loading` | "Loading into memory" | Delete |
| `loaded` | "Downloaded · in memory now", also with " · 1 file missing" | as `on-disk` |
| `bundled` | “Ready”, “Loading into memory” or “Ready · in memory now” for built-in models, trained classifiers and folder imports | none |
| `unusable` | “Model file missing” for built-in models or “Damaged: cannot be used” for trained classifiers and folder imports. The error field explains the problem. | none |

`missing` stands above the buttons: "One file of this model is not on the
server (390 bytes). It works, but may not do everything it can." A model added
by an earlier version of the program, whose file list may lack a file, says
that and has "Check for missing files", which also gets what it finds; when
nothing is missing `note` says "No file is missing."

Parts: `name` (entry name) and `recommended`, `size` ("1.0 GB download"),
`memory-need` ("Needs about 2.3 GB of memory", "Needs at least about 6.7 GB of
memory" for a lower bound, "Memory use not known"), `description` (only when
it differs from the group's), `details` (from the detail reply: "12 voices",
"Image sizes: 512 × 512, 768 × 512"), `memory-warning`,
`disk-warning`, `licence` (only when it differs from the pane's line),
`progress`, `bytes`, `eta`, `file`, `note`
("Waiting for Image · cat to finish before freeing memory."), `error`,
`repo-line` with the link `repo` ("Model page: huggingface.co/<repo>",
`target="_blank" rel="noopener noreferrer"`; only for a repository id of the
form `owner/name`, neither part "." or ".."). Each action button's accessible
name adds the size's name ("Download Alpha Chat 0.5B"); it stays disabled from
the press until the action ends, the question included. Delete asks through `#confirm-dialog` (the text names the
size the delete frees); Download asks first when the model may not fit
(`confirmMemory`). A download started here that finishes becomes the model its
screen uses: "Pico SD is now used for Image." is announced.

For a model the user added or trained, `#checkpoint-pane-added` holds
Rename and a removal action. Trained models use “Delete” as on Train.
Server folders use “Remove from library” and keep their files. Uploaded
folders use “Delete uploaded copy”. The following table describes Rename
and the removal action for chat models from Hugging Face.

| Element | Shows / sends |
| --- | --- |
| `#checkpoint-pane-rename` | "Rename" (accessible name "Rename <name>"), at any time: the field `#checkpoint-pane-rename-input` "Name in this program" with the name, focused and selected; Save (or Enter) sends `POST /api/added-models/<id>` (while it runs Save waits with "Saving the name…" in `#checkpoint-pane-rename-reason`), Cancel or Escape ends it (the pane stays); the focus goes back to Rename; "Renamed to <name>." is announced. A name the page refuses (1 to 80 characters after trimming, no control characters, text-direction marks or lone surrogates: the server's rule) and every refusal of the server show the server's sentence in `#checkpoint-pane-rename-error` (`role="alert"`); the typed name stays |
| `#checkpoint-pane-remove` | "Remove from list" (accessible name "Remove from list <name>"). Disabled with a reason in `#checkpoint-pane-remove-reason` while the model downloads ("This model is downloading. Press Cancel download first.") or loads ("This model is loading into memory. Wait until it has loaded, then remove it."). Asks through `#confirm-dialog`: title "Remove <name> from the list?", text "This frees up to 1.2 GB of disk space. You can add it again later." when files are on disk ("up to": files another listed model uses stay, as with Delete; "This frees less than 1 MB of disk space." below half a megabyte), else "You can add it again later."; with " It is in memory now; the program frees that memory first." while it is loaded (the page frees it through `/api/unload`, as Delete does). Buttons Keep, "Remove but keep the files" (only with files; sends `{"keep_files": true}`), Remove. While the removal runs the button waits with "Removing <name>…". After the removal the pane closes, its hash goes, the focus goes to the search box and "<name> was removed." (with " 1.2 GB freed.") is announced; a refusal shows the server's sentence in `#checkpoint-pane-added-error` |

A model that comes with the program has neither button.

### Free up space (`#free-space-dialog`)

Lists every model with files on disk, partly downloaded ones included,
except models that come with the program and models the user added, imported
or trained. The search and filters do not apply. Largest on disk first, then
by name. Opened from a disk space warning, the dialog leaves out the model
that needs the room.

| Element | Shows / sends |
| --- | --- |
| Row (`tpl-free-space-row`) | A checkbox named by the model. `detail`: "Chat · 2.9 GB", then "Partly downloaded", "in memory now" and "used recently in this browser" when they apply. A model that downloads or loads shows its state text and its checkbox is off. `note`: "Deleting…", or what the program waits for before it frees the memory. `error`: why the model was not deleted |
| `#free-space-empty` | "No downloaded model is left here." |
| `#free-space-total` | "Nothing selected", "3 selected · frees up to 12.3 GB" ("frees under 1 MB" below half a megabyte). Stays as it is during a deletion |
| `#free-space-need` | Under the total, only when a disk space warning opened the dialog: "2.1 GB still missing for <name>." ("under 1 MB" below half a megabyte) or "Enough for <name>.", counting the ticked models. Enough with nothing ticked: "Enough for <name>. Close this, then press Download." ("Continue download." for a partly downloaded model). Hidden when the free space is unknown, when that model downloads or is on disk, and from the start of a deletion until the new free space is read. One `role="status"` holds both lines |
| `#free-space-delete` | "Delete", disabled with nothing selected and during a deletion. Opens the question |
| `#free-space-question` | "Delete 3 models? This frees up to 12.3 GB of disk space. You can download them again later." With a model in memory: " <name> is in memory now; the program frees that memory first." Buttons "Keep" (has the focus) and "Delete 3 models" or "Delete model". The checkboxes wait. Escape answers Keep. The red button takes no click in the first 0.6 s, so a double-click on "Delete" deletes nothing |
| `#free-space-status` | `role="status"`, the result: "Deleted 3 models. 12.3 GB freed.", "Deleted 2 of 3 models. 8.1 GB freed. 1 was not deleted.", "<name> was not deleted." A model whose files went elsewhere meanwhile counts apart: "1 was already deleted.", "<name> was already deleted." The focus then goes to the first checkbox, else to Close |

Closing the dialog does not stop a deletion: opening it again shows where it
is, and a result that comes while it is closed is announced. Another address
closes the dialog. The focus returns to the button. When a warning's button
is gone it goes to the Download button beside it, else to the screen's heading.

### Add a chat model (`#add-model-dialog`)

The route `#checkpoints/add` opens a Bootstrap dialog, full screen below
576 px. Back, Escape and the close button dismiss it. The page returns focus
to the opening link or the Models heading. Closing the dialog during an upload
asks first: “Keep sending” or “Stop and close”. Back closes it without asking.

Choose a source in `#add-model-source`. “Folder on the server” takes an
absolute path and a model name. “Folder on this computer” and “GGUF file on
this computer” upload a copy; the page shows the chosen file's name and size.
After a successful import the dialog opens the model’s pane. “Hugging Face”
starts with the search text if it looks like `owner/name` or a model URL.

Hugging Face step 1 (`ask`, `checking`)

```
Add a chat model
Source   [ Hugging Face ]
Hugging Face model
[ Qwen/Qwen3-0.6B  or  https://huggingface.co/Qwen/Qwen3-0.6B ]
Paste the name shown at the top of the model's Hugging Face page.
                                                [Cancel] [Check]
```

Below 576 px the placeholder is "Qwen/Qwen3-0.6B or its address" (the
address does not fit). Enter in `#add-model-input` presses Check. While
checking, `#add-model-status` (`role="status"`) reads "Checking <text> on
Hugging Face…", Check is disabled and the field read-only; Cancel closes
the dialog and aborts the request, and a reply that still comes changes
nothing. While a request runs, the status line ("Checking …", "Adding …")
is the reason the buttons wait, so they have no sentence of their own. A refusal shows the server's two sentences in
`#add-model-input-error` (`role="alert"`; the field gets a red border, the
text stays, the focus returns to the field); typing clears it. Lost contact
shows "This page lost contact with the program. If the program stopped,
start it again, then try again."

Step 2 (`found`, `adding`; the focus goes to the heading `#add-model-repo`):

```
Qwen/Qwen3-0.6B                (" (v1)" after it for another revision)
Chat model (qwen3). Download size 1.5 GB. Memory use not known.
Name in this program  [ Qwen3 0.6B                ]
Licence on Hugging Face: apache-2.0.  View the licence
> More details        (closed: "Version: main" and "<file> · <size>" per file)
                           [Back] [Add to list] [Add and download]
```

- The size reads "Download size at least 1.5 GB." when the Hub gave no size
  for some file, "Download size not known." without any; a size below half a
  megabyte reads "under 1 MB". The page shows no memory estimate.
- `#add-model-licence` is the server's `licence` sentence ("No licence is
  stated on Hugging Face." without one); the link `#add-model-licence-link`
  opens `https://huggingface.co/<repo>` in a new tab: "View the licence", or
  "View the model page" when no licence is stated. The page never guesses a
  licence class.
- When `licence_is_open` is false: `#add-model-accept` "I have read this
  model's licence on Hugging Face and I accept it." Both Add buttons stay
  disabled with "Accept the licence first." until it is ticked; the add sends
  `licence_accepted`. With no licence stated (`licence_tag` null) the box reads
  "No licence is stated on Hugging Face. I have looked at the model page and I
  accept the risk of using this model." and the reason "Tick the box about the
  model page first." The reason shows only in step 2 (`found`, `adding`).
- `gated`: `#add-model-gated` "Hugging Face shares this model only with
  accounts that accepted its terms. This program uses the HF_TOKEN it was
  started with." (the check succeeds for a gated model only with that token).
- `#add-model-name` starts with `suggested_name`; the page checks the
  server's rule before sending and shows the server's sentence ("The name
  must have 1 to 80 characters, with no line breaks, control characters or
  text-direction marks. Type another name.") in `#add-model-name-error`.
- Enter in the name field does nothing (it is outside the form; no button is
  the obvious default).
- Back returns to step 1 with the text kept. "Add to list" sends
  `POST /api/added-models`; "Add and download" also `"download": true`, and
  the download is followed as one started in the pane (Activity row,
  progress in the pane; it becomes Chat's model when it ends). While adding,
  `#add-model-status` reads "Adding <name>…"; Back and both Add buttons wait,
  the name field is read-only and the box disabled. The add is never
  cancelled: when the user closes the dialog (Escape, ×, phone Back) while it
  runs, the download is still followed and "<name> was added." still
  announced ("<name> was not added. " and the server's sentence on a
  refusal). After success the dialog
  closes, the pane of the new model opens (`#checkpoints/<task>/<id>`, `all`
  when the list showed All; the focus goes to its heading) and "<name> was
  added." is announced (" Download <name> started." after it).
- A refusal of the add: `name_invalid` under the name (focus there),
  `licence_not_accepted` under the box (`#add-model-accept-error`; under the
  result when the box is hidden), any other (Hub errors of the new
  check, `already_listed`, `added_models_not_saved`) in `#add-model-error`
  under the result, the focus back on the pressed button; what the user
  typed stays. The fields in error get `aria-invalid="true"`.

Already listed (`listed`): the heading and facts, then `#add-model-listed`
"<name> is already in the list." with [Back] and [Show it], which opens that
model's pane (reading the list first when another tab added it); no name field, no Add buttons.

Routes: `#checkpoints` (task All), `#checkpoints/<task>` (that task chosen;
coming from another screen also empties the search: the "More models" links
and the panel link), `#checkpoints/<task>/<id>` and `#checkpoints/all/<id>`
(that task, or All, chosen; also opens the pane of that entry's group,
whatever the filters show; rows and Activity's download rows). An id that
does not decode counts as none. `#checkpoints/add` opens the add dialog over
the list as it is (task, search and pane stay). `?rescan=1` goes out when the
screen opens from another screen, not on a move inside it.

## Wording rules for visible text

- “Model” for a checkpoint. “Download” fetches a model or dataset. The
  image import dialog says “Download and convert”. Activity says “Cancel
  download” for models and datasets. The image import dialog says “Stop”,
  as do loads and generations. Use “Save” for an output file (“Save image”,
  “Save clip”).
- The word "job" is not shown: the panel and the indicator are "Activity"
  ("Nothing is running", "Stop <title>"); sentences say "the program did not
  start it", "while <name> is busy".
- One wording for a model's state, on the Models rows and pane: "Not
  downloaded", "Partly downloaded · 1.2 GB here", "Downloading · 42%",
  "Downloaded", "Loading into memory", "Downloaded · in memory now"; the
  model choice marks the one in memory with " (in memory)". Home tiles keep
  "Needs a download" / "Ready" / "Downloading · 42%".
- "Memory", not "RAM". "Part 3 of 7", not file names. "Reading the model
  (part 1 of 3)", not network names. "Recent images", "Recent clips", "Recent texts", "Recent cut-outs".
- Queued text starts with a capital: "Starts after Image · cat", "Starts soon".
- A licence line is the catalogue's whole sentence, shown only when there is one.
- Each Advanced field has one short hint under it, tied by `aria-describedby`.
- The model choice and the line about the model in memory use the model's name.
- Sentence case. No exclamation marks. No "please".
- Sizes: MB below 1 GB, otherwise GB with one decimal below 10 GB. Durations:
  "0:06" for clips and elapsed time, "about 40 s left" / "about 2 min left" for an ETA.
- A missing-checkpoint title is "<Screen> needs a model" (Speak: "a voice model").
- An error is two sentences: what happened; what to do next. It names the
  button to press with the label the button has.
- Technical terms (tokens, top-p, guidance, seed, steps) appear only inside
  Advanced, in the stats line under a reply, and in progress text. Two
  exceptions outside Advanced: the seed line under a result ("Seed 123456",
  "Use this seed") and the step count and sampler in an image's caption
  ("25 steps · DPM++ 2M Karras"). Samplers keep their common names ("Euler",
  "DPM++ 2M"), the ones other image programs show; the first option is
  "Model's own", so a beginner can leave the choice alone. "High res fix"
  keeps the name other image programs show; its hint says what it does in
  plain words, and the strength stays out of the page.
  Speed and memory names "4-bit", "8-bit", "32-bit", "graphics card" and
  "CPU", each with its one-line hint; "prefill" and "tokens" stay in its
  Advanced.
- The negative prompt is labelled "Leave out of the image".

## What the server must provide for this design

- Per catalogue entry: id, display name, task, size in bytes, description, state,
  and a flag for the recommended checkpoint of each task; for a catalogue of
  thousands of entries also group and group name, variant (size), maker,
  licence kind (open, non-commercial, research, other) and whether the user
  added it. The list without state comes once (`GET /api/catalogue`, cached
  by its `catalogue_version`); the states come apart, only for the entries
  that are not missing (`GET /api/checkpoint-states`, `?rescan=1` at page
  load and when the Models screen opens from another screen); voices, sizes, limits and defaults
  per entry on request (`GET /api/checkpoints/<id>`, for the model each task
  screen uses).
- Per image checkpoint: up to three size presets (name, width, height).
- High res fix (`POST /api/image` `highres_fix`): per image model
  `limits.highres_fix` (the scales, the most pixels) and
  `defaults.highres_scale`; the
  result's `settings.highres_fix` and the first size in `settings`, the
  final size in `info`; progress words that name the pass.
- Image Enlarge (`POST /api/upscale`, `webui/docs/API.md`): the limits of the
  input in pixels (`limits.pixels_max`, `side_max`) and the upload file size
  (`upload_bytes_max`), never memory; the result item with `url`,
  `input_url` and `info` (input and output sizes, `has_alpha`, `tile_count`,
  `elapsed_seconds`); progress as parts ("Enlarging part 12 of 48") with ETA.
- Start from an image (`POST /api/image` `upload` or `output`, `strength`): per
  image model `limits.start_image` (the default strength and the input limits);
  the result item with `input_url`, `settings.source` and `settings.strength`.
- Image edit (`POST /api/image-edit`, "Image edit" above): per image
  model `can_edit` in `/api/catalogue`; `limits.edit` (the edited picture's
  pixels, side multiple and largest side; the input limits as Image Enlarge);
  the result item with `input_url`, `settings.source` and `info` (input and
  output sizes, steps, seed); progress as for an image.
- Per speech checkpoint: the voice list (id, name, accent, gender).
- Download progress: fraction, bytes done and total, current file name, file i of n, ETA.
- Load progress: one phase line at a time, including the name of the checkpoint the server unloaded.
- Process RAM in use and total RAM; checkpoint folder path, bytes used, bytes free.
- Per chat reply: token count and tokens per second (the usage chunk). The
  client splits a leading thinking block from the answer, shown under
  "Reasoning": for a model whose defaults say `"reasoning": true` at the first
  `</think>` outside a fenced code block (an opening `<think>` is optional,
  because Qwen thinking templates put it in the prompt); for a model with
  `"reasoning_marks"` (Gemma 4) a reply that starts with the start mark, the
  channel word "thought" dropped, up to the end mark.
- Add a model from Hugging Face (chat only; `webui/docs/API.md`, "Models", has the examples and every
  sentence; `webui/docs/CATALOGUE.md`, "Models the user adds", the rules). The dialog asks for one
  text, the model name or the address of its Hugging Face page, and sends it
  as it was typed:
  - `POST /api/hub/inspect` `{"model"}` reads the repository and changes
    nothing. `checkpoint`: `repo` (the Hub's spelling), `revision`, `task`
    (`chat`), `family`, `model_type`, `maker` (the owner), `files`
    (`[{file, size_bytes}]`, size null when unknown), `size_bytes`, `gated`,
    `licence_tag` (null when none is stated), `licence_is_open`, `licence`
    (the sentence the entry will show), `suggested_name` (to prefill the
    name field) and `already_listed` (null or `{id, name, added_by_user}`:
    the dialog offers to open that entry instead of adding).
  - `POST /api/added-models` `{"model", "name"?, "licence_accepted"?,
    "download"?}` inspects again and lists the model. The dialog shows the
    licence and a box to accept it when `licence_is_open` is false (no
    stated licence included) and sends `licence_accepted` true once ticked;
    `download` true also starts the download. Reply `{now_ms,
    catalogue_version, job, checkpoint}`: `checkpoint` is the entry as
    `GET /api/checkpoints/<id>` gives it (`added_by_user` true, `id`
    `added.<owner>.<name>[.<rev>]`, a group of its own); the store re-reads
    `/api/catalogue` for the new `catalogue_version`.
  - `POST /api/added-models/<id>` `{"name"}` renames, at any time.
    `DELETE /api/added-models/<id>` with optional `{"keep_files": true}`
    removes it, deleting its files unless told to keep them; refused while
    it downloads, loads or is loaded (unload first, as for Delete). Shipped
    entries are refused for both.
  - `error.code` values with their two-sentence `message`: `invalid_repo`
    (400), `repo_not_found` (404), `gated` (403; the user accepts the terms
    on the Hub, sets HF_TOKEN and starts the program again),
    `unsupported_architecture` (422, names the `model_type`),
    `no_readable_weights` (422), `not_chat_model` (422), `no_tokenizer`
    (422), `hub_unreachable` (502), `hub_error` (502), `hub_busy` (429: two
    checks run already), `name_invalid` (400: 1 to 80 characters, no control
    characters or text-direction marks), `licence_not_accepted` (400), `already_listed` (409),
    `not_added_by_user` (409), `in_use` (409), `downloading` (409),
    `unsafe_path` (409), `added_models_not_saved` (500),
    `files_not_deleted` (500), `unknown_field` and
    `invalid_field` (400). An inspect takes up to a few seconds (three Hub
    requests at most, 15 s per read before `hub_unreachable`), so the dialog
    shows that it is reading.
