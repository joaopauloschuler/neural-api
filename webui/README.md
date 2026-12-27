# Web UI

A browser interface for the CAI Neural API that runs on this computer.
It downloads the models it needs from Hugging Face. The server has no login.
By default it listens on 127.0.0.1, so only this computer can reach it.

> **Under construction:** expect bugs and memory leaks.

## Features

- **Chat**: talk with a chat model (Qwen2.5, Qwen3, Qwen3.5, Gemma 4, SmolLM2,
  TinyLlama and others); the reply appears as it is written, and the
  conversations stay in the browser; **Save** writes the open one to a
  Markdown file. With any chat model you can add a text or Word (.docx) file with up to 100 KB
  of text to the message (choose, drop or paste it). A message can carry pictures
  (Gemma 4, Qwen3.5, Qwen3.6, Qwen3.8) and sounds (Gemma 4): add, drop or
  paste them. **Continue the answer** goes on with a stopped or cut-off
  answer. LaTeX formulas in an answer show as mathematics; Copy and Save keep
  the LaTeX. When a conversation is longer than the model can read, **Go on without the
  oldest messages** answers from the newest ones; the others stay on the page. **Continue in a new chat** under a message copies the conversation up to there. **Search
  conversations** shows the text around the words it found and opens the chat
  at that message. The list groups chats by the day of their last use, and
  **Pin** keeps a chat at the top. **Select** above the list deletes several
  chats at once. **Speak**
  under an answer puts its text in the Speak screen. Under a table of an answer,
  **Save as Excel** and **Save CSV** save it, and **Use in…** opens it in a table tool such as Group Rows. **Save these…** in Chat
  settings keeps instructions under a name, to use in any chat; **Use for new
  chats** starts every new chat with them. **Answer format** there limits the
  answers of a chat to Yes or No, one of your choices, a list, JSON or fields
  that you name, each with a type.
  **Save all chats** writes every
  conversation to one file, without pictures and sounds, and **Restore
  chats…** adds them back in any browser.
- **Coder**: give a chat model a coding task in one folder. It proposes
  commands and files, and each waits for your approval; a file that replaces
  another shows its changes line by line. **Undo this save** puts the old file
  back while nothing else has changed it. Off unless the program is started
  with `--coder FOLDER`.
- **Speak**: English text to speech with Kokoro 82M and its voices. A text of
  more than 2,000 characters is read in several clips, up to 10 at once; **Make
  one file** joins them. **Show times** shows the lines of a clip with their
  times and marks the line being spoken; pressing a line plays from there.
  Subtitles can be saved as SRT or VTT. A Word (.docx) or TXT file fills the text box.
- [**Music**](#synth-sound-and-music-clips) makes 1, 2 or 4 clips of 5 to 30
  seconds from a description with MusicGen.
- [**Synth Music**](#synth-music) lets you start from scratch, choose from
  17 templates or ask an agent to compose a piece. Edit the score with 44
  built-in instruments and track effects. Keep drafts and named takes in
  the Library.
- [**Synth Sound**](#synth-sound-and-music-clips) makes one of 41 sound effects
  with its duration, pitch and intensity. Both Synth screens use the
  [Synth](../examples/Synth/README.md) engine and need no model download.
- [**Ask an AI agent**](#ask-an-ai-agent) lets you copy a prompt and paste a
  reply on Synth Sound, Music and Synth Music. Both Synth screens also let
  you ask a local Chat model.
- **Image**: a picture from a description (or 2 or 4 at once), with Stable
  Diffusion 1.5 or Qwen-Image 2.1. With Qwen-Image 2.1 the same screen also
  edits a picture by an instruction ("Make the red ball blue"): choose, drop or
  paste one, or press Edit on an earlier result. With Stable Diffusion the
  "High res fix" switch makes the picture, then enlarges it 1.5 or 2 times and
  refines it. Stable Diffusion can also start from a picture you choose: "How
  much to change" sets whether the result stays close to it or follows the
  description, and "Change only a part" changes only what you paint over.
  **Add a style** under Advanced uploads a LoRA file for Stable Diffusion 1.5
  (`.safetensors`, at most 1 GB); then choose it and its strength.
- **Image Enlarge**: makes a picture twice as wide and twice as tall with CAI
  Super Resolution. This model comes with the program. Up to 20 pictures
  chosen at once are enlarged one after another. Its Video
  mode enlarges every frame of an MP4 or MOV video and keeps the sound (needs
  ffmpeg with ffprobe and libx264).
- **Transcribe**: turns the speech of a sound file (any format the browser
  plays) or of a microphone recording into text (up to 10 minutes; a sound
  file up to 2 hours, sent as several texts, or a chosen part of it), with OpenAI's Whisper.
  Up to 20 sound files chosen at once are transcribed one after another. Parts that
  Whisper finds to be without speech are left out, and text it repeats many times is shown once. The
  language is detected or chosen, and the text is in that language or translated
  to English. The text can be copied, saved, or put in Speak or a new chat.
  Subtitles can be saved as SRT or VTT, or shown as lines with
  their times; pressing a line plays the sound from there. **Correct text** changes
  the lines of the text and its subtitles together, and can restore the original. The texts or subtitles
  of a long recording can be saved as one file. **Add to a video…** puts them into the MP4 or MOV video they were
  made from, as subtitles that a video player can turn on (needs ffmpeg with ffprobe and libx264).
  **Translate…** opens the text in Translate. A chosen
  sound can be played and a recording saved.
- **Translate**: translates a text of up to 5,000 characters on this computer with OPUS-MT, between English and
  German, French, Spanish, Italian or Dutch; English is always one side. Each direction is a download of 300 to 350 MB. The original
  and the translation show side by side; copy the translation or save it as a text file. A text of Transcribe
  (up to 20,000 characters) keeps the times of its subtitles: save them as SRT or VTT, or add them to a video.
  So does a subtitle file (SRT or VTT) that you choose or drop, with the same limit; most films are longer, so split their files.
  A Word (.docx) or TXT file fills the text box; its translation is plain text. The translation can be wrong, so check
  it; **Correct text** changes the text and its subtitles beside the original, and can restore the translation.
  A long text can take more than a minute on the CPU; the page shows the sentence it is at, and Stop ends it.
- **Sort Texts**: a chat model puts each text of a list (up to 500, typed, pasted or from a CSV, Excel or text file) into one
  of your 2 to 26 categories, for example customer messages into praise, complaint and question. The table shows how
  clearly the model preferred the category, can show only the unsure rows, and is saved as a CSV or Excel (.xlsx) file. The answers are
  guesses, so check them. You can correct a category, bring the
  model's answer back and use the categories again for a new list. For a CSV or Excel file, here and in Make a Table from Texts, the saved file can keep
  your other columns; they are then stored on the server with the table. The tables stay on the server: open, rename, keep or delete them there or in Results.
- **Label Texts from Examples**: write the labels of some rows of a CSV or Excel (.xlsx) file yourself (at least 50 rows, 2 to 50 labels); a small
  network learns from them and labels the other rows (up to 20,000 together), in any language. It says how often it was right on rows it had not
  learned from, next to always giving the commonest label, and shows the rows it is unsure about first. The labels are guesses, so check them. Save the
  file as CSV or Excel, with who labelled each row. What it learned can then label another file, or one text that you type. It needs no download; the tables stay on the server, as those of Sort Texts do.
- **Make a Table from Texts**: a chat model reads each text of a list (up to 500) and fills in one row of your own columns:
  text, number, yes or no, or one of your choices, for example the product and the price of each message. The rows appear
  while it works; save the table as a CSV or Excel file. The answers are guesses, so check them. You can correct each cell and use the columns again;
  the tables stay on the server, as those of Sort Texts do.
- **Search by Meaning**: type a question and get the texts of a list, or of a CSV or Excel (.xlsx) file (up to 20,000), that are closest in
  meaning, also when they use other words. It searches English texts with all-MiniLM-L6-v2 (a 91 MB download). Each of the best
  100 texts has a score from 0 to 100 and its closest passage; the best one can still be wrong, or the list may have no answer. A second
  question about the same list takes about a second. Save the results as CSV or Excel; they stay on the server, as the tables of Sort Texts do.
- **Predict a Column**: a small network learns from the rows of a CSV or Excel (.xlsx) file (50 to 20,000) whose cell of one column is
  filled, then fills the empty cells: a number, or one of up to 50 categories. It says how often it was right on rows it
  had not seen, next to always giving the same answer, and says so when it is no better. The predictions are guesses, so check them. Save the
  filled file as CSV or Excel, use the same predictor for another file, or type values and see what it answers. It needs no download; the tables stay on the server, as those of Sort Texts do.
- **Forecast a Column**: a small network continues a number column of a CSV or Excel (.xlsx) file with one row per day, month or other step
  (100 to 20,000 rows), up to 200 rows ahead, with the dates of the new rows (also working days only) and a likely range. It says how far off it was on the newest
  rows, which it had not seen, next to repeating the last value or the last season; when it is no better, the forecast is that simple
  repetition. Save the history and the forecast as CSV or Excel. It needs no download; the tables stay on the server, as those of Sort Texts do.
- **Find Duplicates**: shows the rows of a list, or of a CSV or Excel (.xlsx) file (up to 20,000), whose texts are the same, nearly the same or differ by a typing error; tick the ones to remove and save the rest as CSV or Excel. It needs no download; the tables stay on the server, as those of Sort Texts do.
- **Match Two Tables**: adds the columns of one CSV or Excel (.xlsx) file to the rows of another (up to 20,000 each), by a key column such as a name or a code. The keys can be the same, nearly the same or differ by a typing error; look at the similar ones, reject the wrong ones and save the result as CSV or Excel, with how each row matched. The rows of the second file that no row used can be saved too, as CSV. It needs no download; the tables stay on the server, as those of Sort Texts do.
- **Put Tables Together**: writes the rows of 2 to 20 CSV or Excel (.xlsx) files below each other (up to 20,000 rows together), such as one file per month. Change the order of the files as you like. Columns with the same name go together; you choose what happens to the others. A column of numbers with another decimal mark than the first file gets its mark; the page warns when amounts such as "1,5 €" keep another mark, and when the files write dates in different ways. Save the table as CSV or Excel. It needs no download; the tables stay on the server, as those of Sort Texts do.
- **Group Rows**: puts the rows of a CSV or Excel (.xlsx) file (up to 20,000), such as customers or products, into 2 to 12 groups of similar ones, by the columns you choose. Each group has a card that tells what its rows have in common, compared with the whole table; give the groups names and save the file as CSV or Excel with the group of each row. It always makes groups, so look whether they make sense. It needs no download; the tables stay on the server, as those of Sort Texts do.
- **Find Unusual Rows**: lists the rows of a CSV or Excel (.xlsx) file (20 to 20,000 rows) that fit the others least, such as an order whose total does not match its price and quantity. It marks the cells that stand out and shows what it expected there. Unusual does not mean wrong, and the list always has a first row, so look at the rows and decide yourself; with fewer than 100 rows it can miss some. Save the file as CSV or Excel with the rank of each row. It needs no download; the tables stay on the server, as those of Sort Texts do.
- **Totals of a Table**: counts the rows of a CSV or Excel (.xlsx) file (up to 100,000), or adds up or averages a column, for each category, day, month or year. It asks when dates such as 03/04/2025 can be read in two ways, and says which cells it did not count. Save the totals as CSV or Excel. It needs no download; the tables stay on the server, as those of Sort Texts do.
  Every tool from Sort Texts to here also takes cells that you copy in Excel or Google Sheets and paste with Ctrl+V, outside a text box, instead of a file.
  "Use in…" under a result puts its table in another of these tools or in Chart from a Table, for example the rows without duplicates in Group Rows.
- **Chart from a Table**: draws one to four columns of numbers of a CSV or Excel (.xlsx) file, or of cells that you paste, as bars, horizontal
  bars (up to 60 rows), a line or points (up to 2,000 rows). Point at a row to read its numbers. It says which cells are not numbers.
  Save the chart as PNG or SVG, with light colours on white for reports and slides. It needs no download, and the file stays in the browser.
- **Check a Sound**: measures a sound file of up to 10 minutes and tells in words how loud
  it is (LUFS), its highest peak, whether it is clipped and where it could cover a voice
  spoken over it, with a picture of its low and high sounds over time. It needs no model and does not
  change the sound. **Set the loudness…** writes the sound again as a WAV file at the loudness for streaming, podcasts
  or broadcast (−14, −16 or −23 LUFS), or as near as its highest peak allows; it can be saved as MP3 too.
- **Cut a Sound**: keeps one part of a sound file of up to 30 minutes, or takes one part out and joins the rest without a
  click. Type the times or take them from the player. The result, up to 10 minutes long, is saved as WAV or MP3, or goes on to
  Transcribe, Reduce Background Noise, Add Echo or Room Sound or Set the loudness. It needs no model.
- **Reduce Background Noise**: makes steady noise in a recording of up to 10 minutes quieter, such as a fan, hiss or hum, in
  three strengths. It does not remove traffic, voices or echo. Right after it you can switch between before and after while the
  sound plays. Without a quiet pause parts of the recording itself may be removed too; the page warns of that. The result is
  saved as WAV or MP3, or goes on to Transcribe, Add Echo or Room Sound or Set the loudness. It needs no model.
- **Add Echo or Room Sound**: makes a sound file of up to 10 minutes sound as if it was recorded in a room, repeats it as an
  echo, or makes it thin as in a phone call, each in three strengths. A room and an echo go on after the end, so the result is a
  little longer. Right after it you can switch between before and after while the sound plays. The result is saved as WAV or MP3,
  or goes on to Set the loudness. It needs no model.
- **Put Music behind a Voice**: lays quiet music under a spoken recording, 12, 18 or 24 dB below it. Shorter music is
  repeated, longer music is cut, and the result is saved as WAV or MP3. **Add music…** on Speak and **Put behind a voice…**
  on Music open it with their clip. Each sound can be up to 10 minutes long; it needs no model.
- **Cut Out**: removes the background behind people in a picture with
  Robust Video Matting, or behind any main subject (a person, an animal or a thing) with
  BiRefNet lite, which is slower and needs about 6 GB of memory. With CLIPSeg you type what to cut
  out, in English ("the red car"); its edges are softer, and it can pick something that only looks
  similar. The result is a transparent PNG. Up to 20 pictures
  chosen at once are cut out one after another. **Background** puts
  a colour or a picture of yours behind it in the view and in the saved image. Its
  Video mode always uses Robust Video Matting. It cuts out every frame of an MP4 or MOV video, carrying the
  model's memory from frame to frame, and puts it over a colour you choose
  (green, blue, white, black or grey), sound kept; with ffmpeg's VP9 encoder
  it also offers a see-through WebM to save (Safari does not show its
  transparency, from documentation). An odd width or height loses one pixel.
- **Find Photos by Words**: type what is in a photo, such as "a dog on a beach", and see the photos of a folder (up to 500 at once) that fit best, the best 50 first. It uses CLIP (a 607 MB download); English works best, and only the middle square of each photo is looked at. A photo always comes first, even when none fits. The first search takes about a third of a second per photo on a 4-core computer, the next words for the same photos about a second. Your photos stay where they are; small copies go to the program, and those of the best matches stay on the server with the result. Save the list as CSV or Excel.
- **Find Similar Photos**: finds the photos of a folder (up to 500 at once) that you have more than once, also in other sizes and qualities, or that are very similar. It shows them side by side and suggests the one to keep; tick the ones to drop and save the list as CSV or Excel. The photos stay in your browser, only small copies go to the program, and it deletes nothing. Turned or mirrored copies are not found. It needs no download; the results, with small pictures, stay on the server.
- **Make an Animated GIF**: turns 2 to 50 pictures, in the order you choose, into one GIF up to 640 pixels wide. You set the time per picture and the width, whether it repeats for ever, and whether it runs back and forth. Pictures of another shape than the first one are shown whole, on white. It needs no download.
- **Colorize**: gives a black-and-white photo colours with DDColor. The colours
  are a guess, not the real ones, and a colour photo is coloured again. The
  result keeps the photo's size and detail. Up to 20 pictures chosen at once are
  colorized one after another.
- **Blur Background**: blurs what is nearer or farther than the part in focus,
  using a depth estimated by Depth Anything V2 Small. The nearest part stays
  sharp, or the part you click. **Change blur** on a result tries another
  strength or point without the model and keeps the first result. The depth is
  coarse: hair and other thin edges are soft, and small or dark details can be
  blurred with the background. Up to 20 pictures chosen at once are blurred one
  after another.
- **Moving 3D Photo**: turns one photo into a short looping GIF in which near parts move more than far ones, with the same
  model as Blur Background. You choose the movement (side to side or in a circle), its strength, what stays still and the
  size, up to 640 pixels. **Change movement** on a result tries other settings without the model and keeps the first result.
  Photos with a clear subject in front work best; beside a near part the background can look stretched.
- **Find Objects**: draws a box and a name on each thing it knows in a picture,
  and counts them ("cat × 2, sofa × 1"), with RT-DETR R18. It knows 80 kinds of
  everyday things, for example people, animals, vehicles and furniture, and can
  miss small ones. With OWL-ViT (a 615 MB download) you type what to find, for example "bicycle, traffic
  light"; it is less certain and can mark things that only look similar. With RetinaFace (a 2 MB download) it finds faces,
  for example to hide them; it can miss small, turned or covered ones. A slider sets how certain the model must be. **Hide selected**
  covers the objects you tick, in black or coarse pixels, in a new picture without
  boxes; check it before you share it. **Erase…** opens Erase with the ticked objects
  already marked. Up to 20 pictures chosen at once are searched
  one after another. Its Video mode covers every face RetinaFace finds in an MP4 or MOV video and keeps the sound;
  check the whole video before you share it.
- **Erase**: removes a person or a thing from a photo with Big LaMa. You paint over
  what should go, and the model fills that part from what is around it; the rest of
  the photo stays as it is. Small things give the best result, a large gap can look
  soft. **Erase more** on a result takes away the next thing.
- **Crop**, **Turn left**, **Turn right** and **Mirror** change a picture you chose on these screens before it is used.
- **Save image** on a result of these picture screens saves a PNG, **Save as JPEG** a smaller
  file without see-through parts, for example for email.
- **Ask in Chat** and **Classify** on a result of these picture screens put it in a new
  chat, or in Classify with a classifier you trained; nothing runs until you press Send or Classify there.
- **Use in…** on such a result opens it in Blur Background, Moving 3D Photo, Erase, Find Objects, Colorize or Describe Pictures, where you start the work.
- **Describe Pictures**: writes one short English sentence about a picture with BLIP (a 991 MB download), for
  example for an alt text. It can be wrong: you can correct the sentence, and restore the original. Copy it,
  put it in Image with **Use in Image**, or save the sentences of all pictures with **Save all as CSV**. On the
  CPU a picture takes about 15 seconds. Up to 20 pictures chosen at once are described one after another,
  and Crop, Turn and Mirror work here too.
- **Train** shows the training queue and recent runs, compares up to 4 runs,
  and shows image datasets and trained models. [Train an image classifier](#train-an-image-classifier)
  from scratch or continue a saved model. **Why this answer?** shows on a
  classified picture which areas raised the score of a class.
  **Save to a file** saves a trained classifier as a ZIP file, as a backup or for
  your own Pascal program, and **Add a classifier from a file…** adds it to this
  or another WebUI. **Training details** shows a Pascal example.
- **Datasets** lists saved datasets and a catalogue of image, text and
  chat datasets. Use **Add a dataset** to register an absolute folder
  path on the server, upload a folder from your computer or look up a public
  Hugging Face dataset. Choose the dataset type and name. For Hugging Face,
  check the suggested type for your configuration. **Remove from library**
  leaves the original server folder untouched. Keep server folders unchanged.
  Anyone with WebUI access can register folders the server can read.
  **Download…** on an image catalogue entry looks up
  its options. Choose how many pictures to save per class, then select
  **Download and convert**. **Show in Datasets** takes you to the saved row.
  For text and chat, check the download size before starting.
  The server keeps catalogue files in `<data>/corpora/<id>/` and custom
  Text and Chat imports under `<data>/imported-datasets/`. You can cancel
  downloads or delete saved datasets. **Continue download** goes on with an
  interrupted Text or Chat catalogue download. WebUI does not train language models.
- **Models** lists models by task. Open a model to see its details and
  available actions. **Free up space…** deletes the files of several
  downloaded models at once. **Add a chat model** accepts a folder on the server,
  a folder or a GGUF file on your computer, or a Hugging Face model.
- **Activity**: every download, load and generation with its progress, the
  time left, and a button to stop it. **Notify me when a task finishes** shows
  a system notification while the page is hidden.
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
- Optional: an OpenCL device and its driver for model inference, including
  2× dataset enlargement. Classifier training and ordinary image resizing
  run on the CPU.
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

With plain `fpc`:

```bash
fpc -B -Mobjfpc -Sh -O2 -Funeural -Funeuralcoder \
  -Fu<lazutils>/lib/x86_64-linux -FU/tmp/webui-units \
  -owebui/server/WebUIServer webui/server/WebUIServer.lpr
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
2. Choose a task on Home. Or choose, drop or paste a file there, then pick a
   tool for it: its screen opens with the file and waits for you to start. Home takes
   pictures, videos, sounds, Word (.docx) and TXT files, SRT and VTT subtitles, and CSV and Excel (.xlsx) tables. Enlarge
   video, Cut Out video and Hide faces in video send the video to the server when they open.
3. If the task needs a model, press Download once. Synth Music, Synth Sound,
   Check a Sound, Cut a Sound, Reduce Background Noise, Add Echo or Room Sound, Put Music behind a Voice and Image Enlarge need no model download.
4. Use the task. The results stay on the server and are listed on the
   task's screen. Home links to the 6 newest under **Recent results**.
   **Results** lists those of all tools by day, with a search, a tool choice
   and **Kept only**. Synth Music has its own Library.
   **Rename** gives the shown result a name, under which it is listed, found and saved.

## Train an image classifier

On a phone, press **All** in the bottom bar, or swipe it, to reach **Train**,
**Models** and **Datasets**. In a wide window press **All screens** when the
row of links has no room for them. Home also links to all three.

1. Open **Datasets** and choose **Image classification**. To upload pictures,
   choose **Add a dataset** → **Folder on this computer** →
   **Image classification** → **Continue**. Choose a folder with at least
   two class subfolders and at least two pictures in each. Select **Save the
   pictures**, then **Show in Datasets**. WebUI keeps the original resolution
   of uploaded pictures. Hugging Face imports keep the resolution the dataset
   viewer supplies, which can differ from the original files.
2. Check **Resolution**. A width × height means every training and held-out
   picture has that size. For **Mixed**, choose **Transform** → **Resize all
   pictures** and enter one width and height. For **Unknown**, check the
   files and restart the server to scan them again.
3. If you use **Transform**, name the copy. You can first center crop or
   pad each picture to a square, then keep that size, resize with a filter
   or double both sides with **AI image resize (2×)**. Check the output
   resolution and disk estimate before selecting **Create dataset**.
   The copy keeps the classes and the training and held-out split. The
   original stays unchanged. Cropping, padding or doubling alone can
   still leave mixed sizes. For training, check that the preview shows
   one width and height.
4. Select **Train with it** on a dataset with one resolution, or choose it
   from **Train** → **Train a new classifier**. Choose a starting point.
   - **Start from scratch** → **Next: network**. Use **Ready-made**
     or build a network with **My own**. Both start at the dataset size.
     Preview other dimensions to check the layers and memory estimate.
     Training requires an exact match. **Use dataset size** restores
     the original dimensions. To train at a different resolution, choose
     **Transform a copy**, then **Train with it** on the new dataset.
     When the network passes the check, choose **Next: train**.
   - **Continue a trained model** reuses its network and saved weights.
     Select a model with the same input width and height and the same
     class names in the same order, then choose **Next: train**.
   - **Reuse a trained model for other classes** starts with what a model of
     the same input size learned and trains it on this dataset's classes.
     This can help when you have few pictures.
5. Check the model name and settings. Leave **Batch size** blank to use 64
   or the number of training pictures, whichever is smaller. For two classes
   with two pictures each, WebUI holds out one picture per class and sets
   the default to 2. For continued training, WebUI also limits the default
   for **More epochs** to the number of epochs left before the model reaches
   its limit. Under **More settings**, **Also train on grey copies** and
   **Random colour change** help when colour should not decide the class.
   Select **Start training**.
   Follow progress under **Train** → **Training runs** or in **Activity**.
   WebUI saves the model with the best held-out accuracy in this run.
6. Choose **Classify pictures** to try the model. The browser sends the
   picture at full resolution and the server resizes it for prediction. You
   can choose up to 50 pictures at once and save the answers as CSV.
   To compare the answers with a dataset, choose **View pictures** on it, then
   **Check with held-out pictures**. Choose the model, then **Classify**.
   **Check all … held-out pictures** in the same dialog counts the correct
   answers per class over every held-out picture and shows the wrong ones.
   **Move or remove…** under a picture there corrects a wrong class or removes
   the picture. **Add pictures…** adds up to 100 files to a class of the dataset.
   After several of your own pictures, **Add to a dataset…** puts the ones you
   tick, with the class you checked, into a dataset of the same classes and
   picture size. **Train more** then continues the model on it.
   **View in Models** opens the model details.
   **Training details** beside a trained model shows its accuracy per epoch
   and settings, also after a restart.
7. To start another run, choose an action on the result. Both reopen the
   training form and reuse available settings on the same dataset. WebUI
   saves each new model separately and leaves the original unchanged.
   - **Train from scratch** restores the run's network and input size with
     new weights, even after continued training. If WebUI lacks the network,
     input size or settings, it disables the button and explains why.
   - **Train more** appears when the run saved a model. It uses the weights
     from that model's best epoch. WebUI checks the epoch limit and looks for
     a compatible dataset, preferring the one you used. You can also choose
     **Train more** later from **Models** → **Classifiers**.

## Synth Sound and Music clips

On **Synth Sound** (`#synth-sound`), press **/** outside a field to search by
name, description or use. Typing leaves the sound unchanged. **Enter** picks
the only match or focuses the first of several. **Esc** clears the search.
Choosing a different sound or pressing **Reset to defaults** restores that
sound's duration, pitch, intensity and seed. Press **Render** to hear it.

On **Music** (`#music`), describe the clip, set **Length** and
**Number of clips** (1, 2 or 4) and press **Generate**. Several clips are
made one after another and join the list as they finish; the last one
shows at the end. With a fixed seed each clip takes the next seed.
Generation requires a MusicGen download. You can still play saved clips
without the original model.

On either screen, choose **Use these settings** under the player or
**Reuse settings** on a recent clip. Music restores the model, description,
length, Advanced settings and recorded seed. If the model is unavailable,
Music restores only the description and seed settings. Both screens keep
values between slider steps until you move that slider. Synth Sound shows
durations to the nearest millisecond.

On Speak, Music and Image, **Undo** under the text box brings back the form
from before the reuse, with its model and, on Image, its picture. It goes
away when you change the form or start a job.

With at least two clips on the same screen, choose **Compare A/B**.
The player sets the current clip as **B** and the next row in the list as
**A**. If B is the last row, the player uses the first row for A. Use
**Show more** to reach older clips. Choose **A/B** on another row to
replace A. Each new clip you make replaces B.

Switching between **A** and **B** keeps the playback position when possible.
The player starts at the beginning if playback has ended, the new clip
lasts under a second or the position falls at or past its end. The player's
Save, reuse and delete actions follow the selected side. Choose **Exit A/B**
or play a third clip to end the comparison. Deleting either clip leaves
the other in the player.

## Ask an AI agent

Read **Prompt preview** before sharing it. In Synth Sound, Music and
Synth Music Studio you can choose **Copy prompt**, paste the prompt into
an agent of your choice and paste the reply back into WebUI. If the browser
blocks copying, press **Ctrl+C** or **⌘C** on the selected text.

On **Synth Sound** and in **Synth Music** Studio, you can also ask locally.
WebUI sends only the preview to the local model and leaves Chat history
unchanged. Check the model name below **Copy prompt**.

- **Ask local model** uses the Chat model in memory, even if you selected
  another one in Chat.
- **Load and ask** loads the selected Chat model from disk when no Chat
  model is in memory. WebUI warns you if this will replace another model.
  If the model or engine settings change, check the name again. WebUI
  offers **Load and ask** to reload the same model with new settings.
  If you have no Chat model on disk, use **Models** to download one
  or keep using **Copy prompt**.
- **Stop** cancels the reply. During loading it only stops the wait.
  The model may finish loading.

WebUI puts a complete answer in the reply field for you to review. Clear
the field to ask again. If the prompt exceeds the model's context limit,
shorten your request or copy the preview to another agent.

- **Synth Sound** → **Ask an AI agent**. Describe the effect. The prompt
  includes your request, current settings and sound catalogue. The reply
  must contain one JSON object such as `{"sound":"click","duration":0.032}`.
  Omitted numbers use that sound's defaults. Compare **Current** and
  **Proposed**, then choose **Use settings** and **Render**.
- **Music** → **Improve description** uses copy and paste only.
  The prompt includes the clip length, current description and any changes
  you request. Paste just the new description (up to 500 characters).
  **Use description** changes only that field. Press **Generate** when ready.
- **Synth Music** (`#synth-music`) → **Ask an AI agent**. Choose **Create
  with AI** or **Start from a template** to open the panel in Studio.
  **Find a draft** opens **Drafts**. If you already saved the current
  version as a take, switch to **All projects**. Choose **Continue** on
  the project, then **Ask an AI agent** in Studio. You can
  [review the proposal](#review-a-score-proposal) before changing your draft.

Synth Sound and Music remember the form values you accept. Closing either
dialog loses any unfinished reply.

## Synth Music

Open **Synth Music** on Home or in **All screens**. In the
Library, choose **Create music**. Enter a project name if you like, then
choose how to start.

- **Start from scratch** opens the piano's **Steps** grid. Click a square
  or press Enter to add your first note. Press **Play** to hear it.
- **Start from a template** opens a copy of the score you choose. Studio
  uses the template title if you leave the name empty.
- **Create with AI** opens **Describe your music** in a blank project.
  [Review the proposal](#review-a-score-proposal) before you keep it.

**Start from scratch** and **Create with AI** each create a separate blank
project without a template. You get four silent bars on one piano track
in C major at 120 BPM. If you leave the name empty, Studio uses **Untitled**
followed by the unique project ID.

Choose **Open score** to start a new project from a
[JSON score](../examples/Synth/SCORE-FORMAT.md) or **Continue** to resume a
project. A score can have up to 512 bars and 600 seconds. The 1 MiB request
limit includes the JSON wrapper and escaping around the score text.

### Edit and listen in Studio

- Press **Play** to hear the draft. Studio renders on demand. While you
  edit during playback, Studio keeps playing the previous audio until the
  new preview is ready. Use **Retry** if playback fails.
- Click the timeline to seek. Click a section name to select it for editing,
  then click it again to follow playback. Drag the right edge to resize
  the section, or use the left and right arrow keys on the edge.
  **Earlier** and **later** move the selected section. **Show section**
  scrolls to an offscreen column. **Loop** controls playback
  independently. Seeking outside the loop returns to the whole piece.
- Click a track name to edit the **Whole track** in the Inspector, or a
  **Plays** or **Rests** cell for just that section. A diamond (◆) marks
  section settings. Use **Play in** to enable a resting part. Choose
  **own chords** before editing chords for one section. Otherwise changes
  to shared chords affect every section that uses them. If the chords you
  typed cannot be saved, the problem shows beside the saved ones: click the
  chords to fix what you typed, or choose **Revert** to discard it. If Undo
  removes the section, or the track of steps with a problem, Studio keeps what
  you typed and shows it again when the section or track is back.
- Choose **⧉** on a track to add a copy with all its settings below the
  last track.
- In **Steps**, choose a symbol and drag to paint, or tap individual steps
  on touchscreens. Use the arrow keys to move, type a symbol to write it or
  press Backspace for a rest. Drag a track's volume bar sideways and its pan
  knob vertically. Double-click pan to centre it. Volume and pan change the
  score. Mute and solo apply to previews and Listening mix downloads.
- Press **?** for shortcuts. Outside fields, **Space** plays or pauses
  (a keyboard-focused button keeps Space), **L** toggles the current
  section loop, **M** and **S** mute and solo the selected track, and **N**
  opens a listening note. You can also click the note lane under the
  timeline or choose **+ note**. Press Enter to pin it or Esc to close.
  Studio asks before it discards unsaved words or deletes a note.
  Open **Notes** to review notes.
- **Audio check** checks the full draft after playback starts. Press
  **Check** to run it without playing. Open **Details** for the spectrogram,
  advice and full report. **Apply** edits the draft.

### Review a score proposal

1. If the panel is closed, choose **Ask an AI agent** in the Studio toolbar
   or **Notes**. You can type up to 4,000 characters.
   - On a blank score, **Describe your music** asks for a new piece.
     Try “A gentle piano melody with a warm bass line and soft drums.”
     Changing the key or tempo keeps this option. Undoing your first note
     brings it back.
   - Once you add music, or on a template, imported score or duplicate,
     choose **Describe a change**. Try “Soften the drums in the chorus.” Your
     request takes priority over open listening notes. Leave it empty to
     focus on the notes or, without notes, to ask for one musical improvement.
2. Expand **Prompt preview**. Studio sends your description and narration
   choice to the WebUI server as you edit them. The server updates the
   preview without saving a request or contacting a model. The prompt
   includes the project title, score, open notes and any changes from the
   parent version. If Studio is waiting, save or close any open note and
   let the draft finish saving.

   By default, Studio includes musical measurements and findings when
   available. Select **Leave room for narration** to ask for music that
   fits under speech and include the full check report. Studio skips the
   report for blank or unchecked scores. This option affects only the
   prompt. Studio adds no voice and leaves playback and **Audio check**
   unchanged.
3. [Ask a local Chat model or copy the prompt](#ask-an-ai-agent). If you
   copied it, paste the entire reply, including the JSON score or edits and
   any answers to notes. Check the reply and choose **Review proposal**.
   Studio saves the matching request, then checks the reply. If the reply
   is valid, Studio creates a separate version. Otherwise, Studio leaves
   the reply in the field so you can correct it and try again.
4. Use **A/B with draft** to hear the proposal (A) and your draft (B).
   **Keep proposal** makes it current and resolves the notes it answers.
   **Discard** leaves the draft unchanged and marks the version in History.

For the command-line option in step 3, save the reply as `reply.txt`. Check
that the preview still matches what you shared. Open **Advanced · Synth propose**
to save the request and show the command. Run it on the server. It uses the
latest saved request's score version. Studio checks for proposals while the
tab and project are visible. If Studio reports an invalid proposal from
the inbox, choose **Dismiss**.

When browser storage allows, Studio remembers each project's two descriptions
separately in this tab. It also keeps the narration choice and unfinished
reply. Copy your work before leaving if Studio shows a storage warning.
If the prompt changes, Studio keeps the reply and blocks review until the
prompt matches again. Restore the original description, narration choice
and draft. To start over, copy and clear the old reply and ask again.

### Keep and compare versions

Studio autosaves valid edits on the server. Wait for **Draft · Autosaved**
before closing the page. In **Score file**, follow the line links to fix
invalid JSON or choose **Revert to draft**. The server keeps the last valid
score. If the page loses contact with the program, Score file shows
**Not saved, no contact** and saves the text when contact returns. The browser
asks before you reload or close the page with unsaved text, edits, note words
or steps. Reloading anyway loses them.

Open **History** to revisit earlier scores. Star or rename a version to
keep a score snapshot beyond the 50 undo steps. History lists these
snapshots under **Saved versions**. Use **Save to Library** when you also
want to keep the audio. Use Ctrl+Z to undo and Ctrl+Shift+Z or Ctrl+Y to
redo (⌘ on Mac). Editing after Undo clears Redo.
**A/B** compares two scores at the same position and level. B is the
draft. A is the original or another version you choose in History.

**Variations** (**V**) makes four candidates. **Play** previews one, **Back**
returns to the draft and **Keep** (or **Open** for a previous choice) makes
it current. To save or download draft audio, switch A/B to B or choose
**Back** on the variation. To save or download the variation, keep it first.

**Save to Library** keeps a named take with the editable score and a full
listening WAV of all tracks and sections. Later edits leave that take intact.
**Saved** lists projects with active takes. **Drafts** lists projects whose
current score has no active take, so a project can appear in both.

Play a draft or take from the Library. **Edit take** makes its score
current. If you have a draft, choose **Duplicate score** to copy just the
score into a new project or **Use this score** to switch within the project.
This browser marks **Previous draft** in History while that version remains
available.

If another tab changes the project before the switch, the server leaves
the current score in place. The Library refreshes so you can review the
project before choosing **Edit take** again.

Use the project star for **Favorites** and **•••** to rename, duplicate a
score, manage project collections or move an item to **Trash**. See
[Storage and recovery](docs/RUNNING.md#synth-music-storage-and-recovery)
before deleting files.

### Download a score or audio

**Download** in Studio uses the draft. The download button beside an active
Library take uses that take. In **Trash**, the download button saves the
take's WAV directly. Restore the take to choose other formats.

**Score JSON** gives the full editable score, even when Studio previews A
or a variation. Reopen the JSON with **Open score** to start a project
without the history or notes. **MIDI** gives the notes, tempo and General
MIDI instruments for one pass of the full piece, to open in another music
program. It always uses the draft or the take's score and ignores mute, solo
and loop. Sounds, effects, fades and a pad's sub bass are not included. More
than 15 pitched tracks share channels. **Saved WAV** retrieves the take's original
audio. For a new WAV (16-bit, 48 kHz) or MP3 (requires ffmpeg with an MP3
encoder), choose the following settings.

| Setting | What the file contains |
| --- | --- |
| Mix | **Full piece** includes every track. In Studio, **Listening mix** applies mute, solo and section loop choices from the start of the piece or section, regardless of the playhead. Muting all tracks gives silence. |
| Length | **Once**, **Number of loops** (1–64 for a loop or section, up to 600 seconds total), or **Seconds** (1–600). For a fixed duration Studio repeats loops, fades a shorter cut or adds silence after a one-pass piece ends. |
| Level | **Video** targets −28 LUFS, 12 dB below Studio playback. **Listening** targets −16 LUFS with a −1 dBTP ceiling before encoding. The server keeps the full piece's gain for a listening mix, so a selection can sound quieter. |

## Options

The main command line options:

| Option | Meaning |
| --- | --- |
| `--host ADDR` | Listen address. Default `127.0.0.1`. Any other address prints a warning: other computers can then use the program, and it has no login. With `0.0.0.0` they open `http://<IPv4 address of this computer>:<port>/` |
| `--port N` | Listen port. Default `8090` |
| `--checkpoint-dir DIR` | Folder for the downloaded models. Default `~/.cache/neural-api/hub` (see below) |
| `--data-dir DIR` | Folder for the results. Default `~/.local/share/neural-api/webui` (see below) |
| `--int4`, `--int8`, `--fp32` | How chat models store their weights. Default `--int4` |
| `--gpu`, `--cpu` | Enable or disable OpenCL for model inference. Default on |
| `--ctx N` | Chat context length in tokens. Default: the model's, at most 32768 |
| `--ffmpeg PATH` | The server uses ffmpeg for MP3 downloads in Speak, Music, Synth Music and Synth Sound and for the videos of Image Enlarge, Cut Out, Find Objects and Transcribe (with `ffprobe` beside it). By default the server looks on `PATH`. Everything else works without ffmpeg. |
| `--coder FOLDER` | Turn on the coding agent, which works in this existing folder and asks in the browser before each command and file. Default off. Only with a loopback `--host`; read [the security notes](docs/SECURITY.md#the-coding-agent) first |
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
  One server at a time can use this folder; a second one says so and stops.
  Synth Music keeps projects and takes in `synth-sessions/`. Temporary
  previews share a configurable limit of 250 MiB by default.
  For other results in `outputs/`, the program holds up to 200 of each
  kind and deletes the oldest. It never deletes a result marked **Keep**
  automatically; at most 100 of each kind can be marked. A name, a changed
  description or a correction also marks a result Keep, unless you turned Keep
  off for it. **Select** above a
  recent list saves or deletes several results at once; on **Results** it does
  so across the tools, and also marks them Keep. **Actual size** on a
  picture steps through the listed ones with Previous and Next.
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
- A GGUF model must be one file for a Llama, Qwen 2, Qwen 3, Gemma, Phi-3,
  OLMo 2 or Granite chat model, from a folder on the server or from your
  computer. Split GGUF models and Hugging Face repositories with only GGUF
  files cannot be added. GGUF models are text only.
- Pictures and sounds in Chat: Gemma 4 E2B and E4B read both, Qwen3.5,
  Qwen3.6 and Qwen3.8 read pictures; a sound of at most 30 seconds, at most
  10 pictures and sounds in a conversation. When a model on the server lacks a
  small file it needs for them, Chat and the Models screen offer to get only
  that file. The program keeps the files of a message until no conversation
  uses them, the program stops, or the limit of kept files pushes out the least
  recently used; then the page asks to add them again. Other chat models are
  text only.
- An image uses at most one style, and only Stable Diffusion takes one. LCM
  styles need a sampler the Image screen does not offer.
- An image sent to Image Enlarge or to be edited may have at most 4,096
  pixels on a side and 4,194,304 pixels in all, in a file of at most 32 MB.
- A video sent to Image Enlarge, Cut Out or Find Objects may have frames of that size, at most 10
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
