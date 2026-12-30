# Model list (catalogue)

The list of models the server offers: the catalogue folder `webui/catalogue`
and its file format, the models that are part of the program, the licence
fields, how to add a model, the memory estimates, when the server reads the
checkpoint folder, and the chat models the user adds from Hugging Face with
their file `added-models.json`. The endpoints that serve the list are in
[`API.md`](API.md#models). Paths such as `server/` are relative to the
`webui/` folder.

## Contents

- [Catalogue folder and file format](#catalogue-folder-and-file-format)
- [Models that are part of the program (`bundled_file`)](#models-that-are-part-of-the-program-bundled_file)
- [Licence fields](#licence-fields)
- [How to add a model](#how-to-add-a-model)
- [Memory estimates (`ram_bytes`)](#memory-estimates-ram_bytes)
- [Disk states: when the server reads the checkpoint folder](#disk-states-when-the-server-reads-the-checkpoint-folder)
- [Models the user adds (Hugging Face)](#models-the-user-adds-hugging-face)
- [`added-models.json`](#added-modelsjson)

## Catalogue folder and file format

Read once at start (`TWebUICheckpointCatalogue.LoadFromPath`); the chat
models the user adds come after it (see "Models the user adds"). The folder
holds one file per model **group** (one model in several sizes):
`webui/catalogue/<task>/<group>.json`. Each size is a **variant**, which is
one catalogue entry with its own `id`. The task folders are `chat`, `speech`,
`music`, `image`, `upscale`, `transcribe`, `cutout`, `colorize`, `blur`, `detect`, `erase`, `translate`, `search`, `photo-search`, `describe` and `classify` (whose
entries come only from training, so its folder can hold no valid entry);
another folder, or a `.json` file outside a
task folder, is an error. Ignored: names that start with `.` (`.git`, `.DS_Store`, the
`._x.json` and `.#x.json` files of macOS and Emacs), `__MACOSX`, and files
not ending in `.json`. Letter case does not matter in task folder names and
between `group` and its file name (`Chat/Qwen3.json` holds group `qwen3`),
on Linux as on Windows; two folders of one task (`chat` and `Chat`) are an
error.

```jsonc
{"version": 2,                       // 2 = one group per file
 "group": "qwen2.5-instruct",        // the file name without .json; a-z 0-9 . _ -
 "name": "Qwen2.5 Instruct",         // the group's display name
 "maker": "Qwen",                    // who made the model, in plain words
 "task": "chat",                     // the name of the file's folder
 "family": "chat-engine",
 "description": "...",               // optional here: each variant may give its own
 "licence_kind": "open",             // open | non-commercial | research | other
 "variants": [
   {"id": "qwen2.5-0.5b-instruct", "variant": "0.5B",
    "name": "Qwen2.5 0.5B Instruct", "recommended": true,
    "size_bytes": 995137675, "ram_bytes": 2500000000,
    "ram_bytes_fp32": 9500000000, "sources": [...]},
   {"id": "qwen2.5-3b-instruct", "variant": "3B", "name": "Qwen2.5 3B Instruct",
    "size_bytes": 6179002426,
    "licence": "Licence: research and non-commercial use only (Qwen Research).",
    "licence_kind": "non-commercial", "sources": [...]}]}
```

`version`, `group`, `name`, `maker`, `task` and `family` belong to the group
only. `id`, `variant` (optional; absent when the group has one unnamed
size), `name`, `recommended`, `size_bytes`, `ram_bytes` and
`ram_bytes_fp32` belong to a variant only. Every other field of an entry (`description`, `licence`,
`licence_kind`, `ram_bytes_is_lower_bound`, `sources`, `sources_from`,
`voices`, `sizes`, `defaults`, `can_edit`, `attachments`) may stand on the group, the variant or both: a
variant's field replaces the group's (a variant's `sources` or
`sources_from` replaces both of the group's). After that each variant must
have `description` and `licence_kind`.

Rules over every file: an unknown field is an error naming the file and the
field (a typing mistake is not silently ignored); a file that is not valid
JSON names itself; an `id` in two files is an error naming both files; a
group in two task folders likewise; chat, speech, music and image each have
exactly one `recommended` entry, and so do upscale, transcribe, cutout, colorize, blur, detect, erase, translate, search, photo-search and describe
when they have entries (the error lists the files of the ones marked; upscale,
transcribe, cutout, colorize, blur, detect, erase, translate, search, photo-search and describe are the optional tasks: without entries their feature refuses with
`unknown_model`). The
order of the entries, which every list reply keeps: the task folders in the
order chat, speech, music, image, upscale, transcribe, cutout, colorize, blur, detect, erase, translate, search, photo-search, describe; within a folder the files by name in byte order
(`CompareStr`); within a file the variants as written.

`--catalogue` also takes one file of version 1, the format before the
folder, which keeps working: `{"version": 1, "checkpoints": [entry, ...]}`
with the entry fields below and without `variant`, `maker` and
`licence_kind`; each entry is then its own group (`group` = `id`,
`group_name` = `name`; `variant`, `maker` and `licence_kind` are null in the
replies). It must hold one recommended entry per task (upscale, transcribe,
cutout, colorize, blur, detect, erase, translate, search, photo-search and describe: none, or one when they have entries). A version 1 file
inside the folder is an error, and so is a version 2 file given alone: one
group is one task, so it is read only inside a folder.

The entry fields, as a version 1 entry writes them. Sizes are whole numbers of
bytes from 1 to 100 TB, `width` / `height` whole numbers from 16 to twice the
family's native side, with at most twice its pixel count (`stable-diffusion`:
multiples of 8 up to 1024, at most 524288 pixels; `qwen-image-2.1`: multiples
of 32 up to 2048, at most 2097152 pixels; another family: up to 8192), an
id is never `.` or `..`, and one source never lists the same file twice
(across `files`, `optional_files`, `weights`, `url_files`, the voices, and
`config.json` plus the weights layouts of `model_repo`).

```jsonc
{"version": 1, "checkpoints": [{
  "id": "qwen2.5-0.5b-instruct",          // a-z 0-9 . _ - ; the slot id too
  "name": "Qwen2.5 0.5B Instruct",
  "task": "chat",                          // chat | speech | music | image | upscale | transcribe | cutout | colorize | blur | detect | erase | translate | search | describe | classify
  "family": "chat-engine",                 // which loader: see the table below
  "description": "One plain sentence.",
  "recommended": true,                     // exactly one per task
  "size_bytes": 1000000000,                // download size
  "ram_bytes": 2500000000,                 // optional: memory needed while it
                                           // works, an estimate (see below)
  "ram_bytes_is_lower_bound": false,       // optional: true when ram_bytes
                                           // counts only part of the use
  "ram_bytes_fp32": 9500000000,            // optional, chat only: the same at
                                           // the precision fp32
  "licence": "Licence: ...",               // optional: the full sentence the
                                           // page shows before Download
  "sources": [{
    "repo": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "main",
    "model_repo": true,      // config.json + optional tokenizer.json + the first
                             // of HubModelWeightLayouts (FetchModel's rule)
    "files": ["tokenizer.json"],              // required
    "optional_files": ["generation_config.json"],  // a 404 is skipped
    "weights": ["unet/diffusion_pytorch_model"],   // <stem>.safetensors.index.json
                             // with its shards, else <stem>.safetensors
    "url_files": [{"url": "https://...", "file": "misaki/us_gold.json"}]
                             // https only, sent without a token; redirects are followed
  }],
  "sources_from": "musicgen",   // instead of "sources": MusicGenSessionFiles
                                // (DefaultMusicGenRepos) at run time
  "voices": {"default": "af_heart", "ids": ["af_heart", "bf_emma"]},  // speech:
                                // voices/<id>.pt; the default is required
  "sizes": [{"name": "Square", "width": 512, "height": 512}],  // image, at most 3
  "defaults": {"steps": 25}     // free object, passed to the client; a music
                                // entry gives only "seconds" (the server resolves
                                // guidance, top_k and temperature); an image
                                // entry may give "steps" and "guidance" (the
                                // loader checks their range) and, for a family
                                // with samplers, "sampler" and "karras_sigmas",
                                // and for a family with the high res fix
                                // "highres_scale" (1.5) and
                                // "highres_strength" ((0, 1]) (see POST
                                // /api/image); an entry with
                                // "can_edit" must give "edit_pixels" and
                                // "edit_steps", no other entry may
  "can_edit": true,             // optional, default false: an image model that
                                // changes a picture by an instruction
                                // (POST /api/image-edit)
  "attachments": ["image", "audio"]  // optional, chat only, default []: what a
                                // message to this model may carry
}]}
```

`attachments` says what a chat message to the model may carry: `"image"`
(pictures), `"audio"` (sounds), each at most once; another task or another
item stops the program at start. `/api/catalogue` gives it on every entry
(`[]` when absent), so the page can show it before a download. It is a
statement about the model, not a check: what decides a request is the
checkpoint's files (`"attachments"` of `GET /api/chat/defaults/<id>`, read by
the engine's own test, see
[`API.md`](API.md#pictures-and-sounds-in-a-chat-message)). The Gemma 4 group
(`chat/gemma-4.json`: E2B and E4B, `google/gemma-4-E2B-it` and
`google/gemma-4-E4B-it`, Apache 2.0, not gated) gives `["image", "audio"]`
and lists `chat_template.jinja` as required: these repositories keep the
chat template only there, and without it the engine would fall back to
ChatML. The Qwen3.5, Qwen3.6 and Qwen3.8 groups give `["image"]` and list
`preprocessor_config.json`: without it the model takes no pictures,
and Chat offers to get it.

`can_edit` says what the checkpoint is, not only what the code can do: set it
on an image entry whose model was trained for editing as well as for drawing
(Qwen-Image 2.1 is one model for both, `image=` in diffusers'
`QwenImage21Pipeline`). The loader refuses it for a family whose pipeline
cannot edit (`CanEdit` in `csWebUIImageFamilies`: only `qwen-image-2.1`).
`/api/catalogue` gives it on every entry (false when absent); the page offers
editing only for those entries. An entry that can edit also needs its image
processor config on disk (`processor/preprocessor_config.json` for
Qwen-Image 2.1, listed in its `optional_files`); without it an edit is
refused (`model_files_incomplete`) before its upload is taken.

An entry with `can_edit` true needs two edit defaults, and the loader refuses
them on any other entry:

- `defaults.edit_pixels`: the pixels of an edited picture, a whole number from
  1024 to 4194304 (`limits.edit.area_pixels`; the picture keeps the source's
  aspect, see `POST /api/image-edit`). Qwen-Image 2.1: 1048576 (1024 × 1024,
  diffusers' `output_resolution` 1024). It is its own field so that
  reordering the size presets never changes an edit.
- `defaults.edit_steps`: the steps of an edit sent without `steps`, a whole
  number in the family's step range. Qwen-Image 2.1: 40, the provider's edit
  example; its text to image default (`defaults.steps`, else the family's
  18) is not used for editing.

The high res fix has no catalogue flag: it belongs to the family
(`HasHighResFix` in `csWebUIImageFamilies`: only `stable-diffusion`, whose
pipeline has `HighResScale`), so every Stable Diffusion entry offers it and
`GET /api/checkpoints/<id>` says so in `limits.highres_fix`. An entry may set
`defaults.highres_scale` (the scale the page's switch runs: one of
`csWebUIImageHighResScales`: 1.5 or 2) and `defaults.highres_strength` (the strength of
a request without one, above 0 and at most 1); without them the family's 1.5
and 0.5 apply. The loader refuses both for a family without the high res fix.
Starting from a picture (`HasStartImage`, `limits.start_image`) also belongs to
the family; no entry field changes it.

The catalogue object keeps each entry's `IsAddedByUser` (`added_by_user`,
true only for the models the user adds) and reads every file into a list that
is checked as a whole before it replaces the entries (`ReadCatalogueText`,
then `Commit`). Ids and groups that start with `added.` are refused here: they
are kept for the models the user adds, so a later catalogue never takes one of
their ids.

`family` must be one of the values of the entry's `task`; another value stops
the program at start with a sentence that names the allowed ones:

| `task` | `family` | Loaded by |
| --- | --- | --- |
| `chat` | `chat-engine` | `server/uwebuichat.pas` (`TChatEngine`) |
| `speech` | `kokoro` | `server/uwebuispeech.pas` (`TKokoroSession`) |
| `music` | `musicgen` | `server/uwebuimusic.pas` (`TMusicGenSession`) |
| `image` | `stable-diffusion`, `qwen-image-2.1` | `server/uwebuiimage.pas` |
| `upscale` | `cai-super-resolution` | `server/uwebuiupscale.pas` (`TWebUICAISuperResolutionUpscaler`) |
| `transcribe` | `whisper` | `server/uwebuitranscribe.pas` (`TWebUIWhisperModel`); files `config.json`, `tokenizer.json`, `model.safetensors` of an `openai/whisper-*` repository (FP32 safetensors) |
| `cutout` | `rvm` | `server/uwebuicutout.pas` (`TWebUIRVMMatter`); one source with one file, an RVM checkpoint `rvm_mobilenetv3.pth` or `rvm_resnet50.pth` as the RVM authors publish it (or a `.safetensors` copy), read by `BuildRVMFromSafeTensors` |
| `cutout` | `birefnet` | `server/uwebuicutout.pas` (`TWebUIBiRefNetMatter`); one source with one file, the `model.safetensors` of a BiRefNet repository (`ZhengPeng7/BiRefNet_lite`, `ZhengPeng7/BiRefNet`), read by `BuildBiRefNetFromSafeTensors`, which takes every shape from the tensors. Pictures only |
| `cutout` | `clipseg` | `server/uwebuicutout.pas` (`TWebUIWordsMatter`); one source with `model.safetensors`, `config.json`, `vocab.json`, `merges.txt` and `preprocessor_config.json` of a CLIPSeg repository, read by `BuildCLIPSegFromSafeTensors`. Pictures only; the request names what to cut out (`takes_words`) |
| `colorize` | `ddcolor` | `server/uwebuicolorize.pas` (`TWebUIDDColorizer`); one source with `config.json` and `pytorch_model.bin` of a DDColor repository, read by `BuildDDColorFromSafeTensors` |
| `blur` | `depth_anything_v2` | `server/uwebuiblur.pas` (`TWebUIDepthEstimator`); one source with `config.json`, `preprocessor_config.json` and `model.safetensors` of a Depth Anything V2 repository (`-hf`), read by `BuildDepthAnythingV2FromSafeTensors`. Moving 3D Photo uses it too |
| `detect` | `rt_detr` | `server/uwebuidetect.pas` (`TWebUIRtDetrDetector`); one source with `config.json` and `model.safetensors` of an RT-DETR or RT-DETRv2 repository (`PekingU/rtdetr_*`), read by `BuildRtDetrFromSafeTensors` |
| `detect` | `owlvit` | `server/uwebuidetect.pas` (`TWebUIOwlViTDetector`); one source with `model.safetensors`, `config.json`, `vocab.json`, `merges.txt` and `preprocessor_config.json` of an OWL-ViT repository (`google/owlvit-base-patch32`; not OWLv2), read by `BuildOwlViTFromSafeTensorsWithConfig`. The request names what to find (`takes_words`) |
| `detect` | `retinaface` | `server/uwebuidetect.pas` (`TWebUIRetinaFaceDetector`); one source with the one file `detection_mobilenet0.25_Final.pth` of facexlib, read by `BuildRetinaFaceFromSafeTensors`. It finds faces, and takes videos too (`takes_video`) |
| `erase` | `lama` | `server/uwebuierase.pas` (`TWebUILaMaEraser`); one source with the one file `big-lama.safetensors` of `anyisalin/big-lama`, read by `BuildLaMaFromSafeTensors` |
| `translate` | `marian` | `server/uwebuitranslate.pas` (`TWebUITranslator`); one source with `config.json`, `pytorch_model.bin`, `source.spm` and `vocab.json` of an OPUS-MT repository (`Helsinki-NLP/opus-mt-*`), read by `TNeuralMarianTokenizer` and `BuildMarianFromSafeTensors`. `defaults` must name `source_language` and `target_language` (`en`, `de`) |
| `search` | `bert-embedding` | `server/uwebuisearchtexts.pas` (`TWebUITextEmbedder`); one source with `config.json`, `model.safetensors` and `tokenizer.json` of a BERT sentence embedding repository with mean pooling and no prefix words (`sentence-transformers/all-MiniLM-L6-v2`), read by `BuildBertFromSafeTensorsWithConfig` |
| `photo-search` | `clip` | `server/uwebuifindphotos.pas` (`TWebUIPhotoEmbedder`); one source with `config.json`, `preprocessor_config.json`, `vocab.json`, `merges.txt` and `model.safetensors` or `pytorch_model.bin` of a CLIP repository (`openai/clip-vit-base-patch32`), read by `BuildClipFromSafeTensors`. The request names what to find (`takes_words`) |
| `describe` | `blip` | `server/uwebuidescribe.pas` (`TWebUIBlipCaptioner`); one source with `config.json`, `preprocessor_config.json`, `pytorch_model.bin` and `tokenizer.json` of a BLIP captioning repository (`Salesforce/blip-image-captioning-base`), read by `BuildBlipForCaptioningFromSafeTensorsWithConfig` |
| `classify` | `cai-image-classifier` | `TWebUIImageClassifier` in `server/uwebuiclassify.pas` reads the saved input dimensions with `ReadTrainedClassifierFacts` and loads the network with `LoadTrainedClassifierNetwork` from `server/uwebuiclassifiers.pas`. One `trained_classifier` source, only in `added-models.json`. |

## Models that are part of the program (`bundled_file`)

A source may be a file bundled with the program instead of a Hub repository:
`"sources": [{"bundled_file": "super-resolution-7-64-sep.nn"}]`. The family
decides the kind: a `cai-super-resolution` entry needs this source, and no
other family may use it (the third column of `csWebUITaskFamilies`). The value is
a plain file name (no folder, no `..`, not starting with `.`) in the folder of
the catalogue file that names it; the source has no other field and is the
entry's only source; `added-models.json` may not use it. Such an entry is
never downloaded and never deleted: `POST /api/checkpoints/<id>/download` and
`DELETE /api/checkpoints/<id>` answer 409 `bundled` ("<name> is part of this
program, so there is nothing to download." / "... so it cannot be
deleted."). Its disk
state is `on_disk` when the file is there with exactly `size_bytes` bytes,
else `unusable` (never `missing` or `partial`); a request for it then answers
409 `model_not_downloaded` with "<name> is part of this program, but its file
<path> is missing or damaged. Install the program again to get the file
back.", and a load failure says to install the program again instead of
deleting and downloading. The file is in no snapshot folder, so no other entry
shares it and `folder_bytes` does not count it. The catalogue folder ignores
files that do not end in `.json`, so the file sits beside its catalogue file:
`webui/catalogue/upscale/super-resolution-7-64-sep.nn` (335,213 bytes) is
the one copy in the repository (`.gitattributes` there keeps `*.nn` byte for
byte); the `examples/SuperResolution` programs and `examples/Cifar10Resize`
look for it there.

## Licence fields

`licence` is the whole sentence the page shows in the Models detail pane and in the
download panel ("Licence: non-commercial use only (CC BY-NC 4.0)."); an entry
without one shows no line. The entries of `webui/catalogue` give it
for `qwen2.5-3b-instruct` and `qwen-image-2.1` (Qwen Research licence),
`musicgen-small` (CC BY-NC 4.0) and `stable-diffusion-1.5` (CreativeML
OpenRAIL-M), as their Hugging Face pages stated on 2026-12-14; the others are
Apache 2.0 and have none, except `rvm-mobilenetv3`, `birefnet-lite`, `big-lama`, `blip-image-captioning-base` and `opus-mt-en-de` below.
`facebook/encodec_32khz`, which `musicgen-small` also downloads, states no
licence on its Hub page.

`rvm-mobilenetv3` (Cut Out) comes from `SJTU-TES/RobustVideoMatting`, a copy
on the Hub of the RVM authors' `rvm_mobilenetv3.pth` (GitHub release v1.0.0
of `PeterL1n/RobustVideoMatting`, which the program cannot download: it
downloads only from the Hub). The copy is byte for byte the release file
(SHA-256
`3c7c1d92033f7c38d6577c481d13a195d7d80a159b960f4f3119ac7b534cf4f8`,
15,217,721 bytes, compared on 2026-12-14);
the entry pins the copy's commit (`revision`
`3c88b194e7e4efe55e6fe0f81088419df264e8b4`), so a later change there is
not downloaded; the catalogue loader refuses an `rvm` entry whose
`revision` is not a full 40-digit commit id. The copy's page states no licence; the authors publish the
code and the weights under GPL-3.0, which the entry's `licence` sentence
says (`licence_kind` `open`). No Hub copy of `rvm_resnet50.pth` was found,
so the larger variant is not listed.

`birefnet-lite` (Cut Out) comes from its author's own repository,
`ZhengPeng7/BiRefNet_lite`, whose page states the MIT licence. The entry pins
the commit `2ae66b9b0d60c56f52edeb37328a1fa5e425bfcc`; its `model.safetensors`
has 177,634,392 bytes and the SHA-256
`4417d89795250e698c3cb0ae8df15743810065f646f48a694fdfa7ca052d0815`.

`clipseg-rd64-refined` (Cut Out) comes from `CIDAS/clipseg-rd64-refined`, whose
page states the Apache 2.0 licence. The entry pins the commit
`999e0328d9e10b484360c477313983f9afdd7050`; its `model.safetensors` has
603,049,496 bytes and the SHA-256
`d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55`.

`owlvit-base-patch32` (Find Objects) comes from `google/owlvit-base-patch32`, whose
page states the Apache 2.0 licence. The entry pins the commit
`cbc355fb364588351c5d51c7f74465e8e7ec6f72`; its `model.safetensors` has
612,983,940 bytes and the SHA-256
`4dbe0399f0b7d7c8dddf1535a98769cc30743bebc877aea681998c8d984ce52b`.

`retinaface-mobilenet0.25` (Find Objects) comes from `leonelhs/facexlib`, a copy of
facexlib's model files whose page states the MIT licence. The entry pins the commit
`d3ad6bbf8333a8f4286c9cdd71b12dc7cd66fd8a`; its `detection_mobilenet0.25_Final.pth`
has 1,789,735 bytes and the SHA-256
`2979b33ffafda5d74b6948cd7a5b9a7a62f62b949cef24e95fd15d2883a65220`.

`big-lama` (Erase) comes from `anyisalin/big-lama`, a copy of LaMa's Big LaMa
weights whose page states no licence; the original LaMa project is Apache 2.0. The
entry's `licence` sentence says both (`licence_kind` `other`). The entry pins the
commit `77454256cf9ba493b3ddda9cc62afdc575872c65`; its `big-lama.safetensors` has
496,800,380 bytes and the SHA-256
`f8fcaae73ca8a96e463bf29c7583ea84a3c99075cb58ff90ceed6816243a1f09`.

`blip-image-captioning-base` (Describe Pictures) comes from
`Salesforce/blip-image-captioning-base`, whose page states the BSD 3-Clause licence. The
entry pins the commit `82a37760796d32b1411fe092ab5d4e227313294b`; its `pytorch_model.bin`
has 989,820,849 bytes and the SHA-256
`d6638651a5526cc2ede56f2b5104d6851b0755816d220e5e046870430180c767`.

`all-minilm-l6-v2` (Search by Meaning) comes from
`sentence-transformers/all-MiniLM-L6-v2`, whose page states the Apache 2.0 licence. The
entry pins the commit `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; its `model.safetensors`
has 90,868,376 bytes and the SHA-256
`53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`.

`clip-vit-base-patch32` (Find Photos by Words) comes from `openai/clip-vit-base-patch32`, whose
page states no licence; OpenAI's CLIP code is MIT. The page says that the model is for research and calls any
deployed use, commercial or not, out of scope. The entry's `licence` sentence says all this (`licence_kind`
`other`). The entry pins the commit `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`; its `pytorch_model.bin` has
605,247,071 bytes and the SHA-256
`a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f`.

The `opus-mt-*` entries (Translate) come from `Helsinki-NLP/opus-mt-*`. The page of
`opus-mt-en-de` states CC BY 4.0, so its `licence` sentence names the authors; the pages of
the others state Apache 2.0. The pinned commits are in the catalogue file. The SHA-256 of
each `pytorch_model.bin`:

| Entry | SHA-256 |
| --- | --- |
| `opus-mt-en-de` | `da068344b1b0c20e6d4a8f77f48e06646b90d679029006b18579e68977206bdd` |
| `opus-mt-de-en` | `e743c3070f61f477cb62fe95ef2c9be2e77f3e488cb6b8030ff8a19e8295c87d` |
| `opus-mt-en-fr` | `cc1de10b49342ad2f33e06bc4474ddd6eaca278474903c4a8636ce15680d64de` |
| `opus-mt-fr-en` | `599b819e3488f0fb888fef09511370ce4c0388b6f0f6beeb49a1f4b19043bebc` |
| `opus-mt-en-es` | `befce0f620e8e63f83bbb7f0818eb51d541cba28057a7cc14b00466d85c4994c` |
| `opus-mt-es-en` | `586a4e69e0804459ac7c176a5dc76852652100d9af1ee0db796de719899a5deb` |
| `opus-mt-en-it` | `1decb91168d69a3018363d61bc7130155a2821f949e74a40b66788b5bc07d7d1` |
| `opus-mt-it-en` | `7b16287e467858b369c477d39498427197500a6b477e3d76c2fbcc54d915d8f3` |
| `opus-mt-en-nl` | `8b2ff97027f9b35904984dca8508ab633dfffc4e58c7fbedb7eb236d2a937a36` |
| `opus-mt-nl-en` | `70243188530be305eaee44a120fc768a1f7f52abad2f7bb4f87b70bd4fe2a6c1` |

`licence_kind` sorts the licences for a filter: `open` (Apache 2.0: every
entry without a `licence` sentence; GPL-3.0 for RVM; MIT for BiRefNet and RetinaFace; BSD 3-Clause for BLIP; CC BY 4.0 for OPUS-MT English to German), `non-commercial` (Qwen Research, CC BY-NC
4.0), `research` (none yet) and `other` (CreativeML OpenRAIL-M, whose use
rules are neither; Big LaMa, whose copy states none). `maker` is who made the model, in plain words: `Meta` for
`facebook/`, `Hugging Face` for `HuggingFaceTB/`, `Runway` for Stable
Diffusion 1.5 (its publisher; `stable-diffusion-v1-5/` is a community
mirror), `ByteDance` for Robust Video Matting (where its authors made it, as
its README says; `SJTU-TES/` is a copy).

## How to add a model

1. Find the Hugging Face repository and the files the loader of its family
   reads (the table above; `examples/` shows each loader in use).
2. Another size of a model already listed: add a variant to its group file
   (`webui/catalogue/<task>/<group>.json`) with a new `id`, its `variant`,
   `name`, `size_bytes` (the sum of the file sizes) and `sources`; give
   `description`, `licence` or `licence_kind` only where they differ from the
   group's. A new model: copy a group file of the same task to
   `<group>.json`, set `group` to that file name without `.json`, and fill
   `name`, `maker`, `family`, `licence_kind` and the variants. Add `ram_bytes`
   and `licence` when known.
3. Set `"recommended": true` on it only when it should replace the task's
   current recommended entry (exactly one per task, over all files), and false
   there.
4. Run `WebUIServer --selftest`: its catalogue check loads `webui/catalogue`
   and names any file, entry and field it refuses.
5. Start the program, open the Models screen, open the new model's row,
   press Download in its detail pane, then use it on its screen.

A chat model only for yourself needs no file: add it on the page by its
Hugging Face name (see "Models the user adds").

## Memory estimates (`ram_bytes`)

`ram_bytes` is the memory a checkpoint needs while it makes an output, as an
estimate; `ram_bytes_is_lower_bound` (default false) marks one that counts
only part of the use. A chat entry's `ram_bytes` is for int4 weights, and
`ram_bytes_fp32` for fp32. The page works out the need at the chosen
precision (`memoryNeed` in `client/js/checkpoints.js`): at int8 `ram_bytes`,
as a lower bound; at fp32 the larger of `ram_bytes` and `ram_bytes_fp32`, or
without `ram_bytes_fp32` the larger of `ram_bytes` and the size of the weights, as a
lower bound. That size is `size_bytes`; on the CPU (`graphics_card_state` of
`GET /api/system` is `off`, `not_built` or `unusable`) it is twice `size_bytes`,
because the files of the catalogue's chat models are 16-bit. A chat entry with
32-bit files therefore needs its own `ram_bytes_fp32`. The page does not know
the precision of the files of an added model and does not double them. The
graphics card is `not_checked` until the first load that asks for it, so on a
computer without one the page shows the lower figure until then. The client rounds the need and `total_ram_bytes` of
`GET /api/system` to GB as it shows them (one decimal below 10 GB, else
whole) and compares those numbers, so the sentence never contradicts itself.
When the estimate is larger it shows "<name> needs about <ram> GB of memory
while it works (an estimate)." ("needs at least about <ram> GB of memory
while it works." for a lower bound) followed by "The server has <total>
GB. The program may become very slow or stop. Choose a smaller model, or use
a computer with more memory." (Chat at int8 and fp32 names the precision,
and proposes int4 where that can fit) in the checkpoint panel (before the download),
for the entry's size in the Models detail pane, and above the submit button of each
task screen (`#chat-`, `#speak-`, `#music-`, `#image-memory-warning`) while
that checkpoint is the chosen one. Download, Send (in Chat every action that
starts an answer), Speak and Generate then ask once per model (in Chat, per
model and precision, at fp32 also separately for the CPU and the graphics
card) and page load
through the confirm dialog ("Try anyway" / "Cancel"; `webui.checkpoints.confirmMemory(entry)`); the server never refuses
for memory. Where the numbers come from:

| Entry | `ram_bytes` | Source |
| --- | --- | --- |
| `stable-diffusion-1.5` | 7230000000, `ram_bytes_is_lower_bound` | The peak RSS of a fresh server's first 256 x 256 image (below); the page's sizes start at 512 x 512, so the real need is higher. The Image feature keeps the text encoder and the UNet in int8 and the VAE decoder in FP32 (`LoadComponents`), and from the first image that starts from a picture also the FP32 VAE encoder. Measured peak RSS (Colab L4, OpenCL on, 25 steps, 2026-12-15, a VM build with the VAE loading patch "patch 1" of `tasklist.md`): 7.23 GB for a fresh server's first 256 x 256 image; 14.8 GB for a 512 x 512 image made by that server after it had made the 256 x 256 one (a fresh server's 512 x 512 peak was not measured) |
| `qwen-image-2.1` | 17000000000 | The web UI server process's peak (VmHWM) after each picture, with the parts kept loaded (task Q6 of `tasklist.md`, 2026-12-19, Colab L4, OpenCL on, int4 transformer and int8 text encoder, 18 steps): 16535272, 16560616 and 16581900 KiB for 1024 x 1024, 1024 x 1024 and 256 x 256 pictures in one server (16.98 GB at most), in the image decoder's stage with all three parts resident. A CPU-only run was not measured |
| `ddcolor-paper-tiny` | 4600000000 | The peak RSS of `examples/ColorizePhoto` (which does not share layer outputs) at `--size 256` on a 941 × 518 photo: 4366 MB (AVX2, CPU). The server exceeds a 3 GB address-space cap while it loads the model |
| `depth-anything-v2-small` | 1840000000 | The server's peak RSS while it blurs a 2720 × 1497 photo, the load included (AVX2, CPU). The model's input has at most 141,120 pixels, whatever the picture's size |
| `rtdetr-r18vd` | 1900000000 | The peak RSS of `examples/ObjectDetection --rtdetr` on this checkpoint at its 640 × 640 input, 1.86 GB (CPU). Every picture is resized to that input |
| `birefnet-lite` | 6500000000 | Computed, because the server's input size, 512, needs more than the 3 GB cap on experiments: a straight line in the input area through the peak RSS of the load and one picture with `pShareHostOutputs`, as the server builds the net (AVX2, CPU, FP32, a 640 × 480 photo), gives about 5500 MiB at 512, plus 13% margin. The peaks: 1485, 1908, 2103, 2513 and 2912 MiB at input sizes of 224, 256, 288, 320 and 352. They leave the line by up to 5%, as the Swin windows pad some sizes more than others. Without sharing, `examples/BackgroundRemoval` has a measured peak of 7514 MiB at `--size 512`; it takes 45 to 49 s per photo |
| `clipseg-rd64-refined` | 1800000000 | The server's peak RSS while it cuts out of a 2700 × 1486 photo, the load included: 1.74 GB (AVX2, CPU); 1.6 GB for a 941 × 518 photo. Every picture is resized to the model's 352 × 352 input |
| `owlvit-base-patch32` | 1300000000 | The server's peak RSS (VmHWM) while it finds objects in photos of up to 2048 × 2048, the load included: 1,214,880 KiB, 1.24 GB (AVX2, CPU). Every picture is resized to the model's 768 × 768 input |
| `retinaface-mobilenet0.25` | 1250000000 | The server's peak RSS (VmHWM) while it finds faces in photos of up to 2048 × 2048, the load included: 1,166,108 KiB, 1.19 GB (AVX2, CPU). The 1280 × 1280 net takes most of it; a picture of at most 640 pixels a side does not need it and stays at 231,852 KiB |
| `blip-image-captioning-base` | 2450000000 | The server's peak RSS (VmHWM) while it describes a 2048 × 2048 photo, the load included: 2,387,016 KiB, 2.44 GB (AVX2, CPU); 2,340,992 KiB for a 941 × 518 photo. Every picture is resized to the model's 384 × 384 input |
| `opus-mt-*`, except the two below | 950000000 | The server's peak RSS (VmHWM) while it translates sentences of up to 235 tokens with Spanish to English, then English to German, the loads included: 885,000 KiB, 0.91 GB (AVX2, CPU). Short sentences stay near 0.75 GB |
| `opus-mt-en-it`, `opus-mt-it-en` | 1000000000 | The server's peak RSS (VmHWM) while it translates with Italian to English, the load included: 957,492 KiB, 0.98 GB (AVX2, CPU). English to Italian has weights of about the same size |
| `all-minilm-l6-v2` | 620000000 | The server's peak RSS while it searches, the load included: 574 MB (AVX2, CPU) |
| `clip-vit-base-patch32` | 900000000 | The server's peak RSS (VmHWM) while it searches, the load included: 817,236 KiB, 0.84 GB (AVX2, CPU). One photo is computed at a time |
| `musicgen-small` | 19700000000 | The server's peak RSS (VmHWM) for one 8 s clip at the page defaults (conditions below) |
| `qwen3-0.6b` | 7200000000 | 7.13 GB, at the default context of 32768 tokens (conditions below) |
| `qwen3.5-0.8b`, `qwen3.5-4b` | 2300000000, 6600000000 | 2.23 and 6.55 GB (conditions below) |
| `qwen2.5-0.5b-instruct` | `ram_bytes_fp32` 9500000000 | 9.5 GB at fp32 (conditions below), with the whole net in main memory. On the graphics card the loader now uploads fp32 weights part by part, which needs less; on the CPU the net stays whole |
| `kokoro-82m` | 820000000 | 0.81 GB (conditions below) |

"Conditions below": `VmHWM` of a fresh server per model with the page defaults
(int4 unless said, graphics card on, prefill window 16), Colab L4, 12 threads,
2026-12-14. A CPU-only run can need another amount.

The `ram_bytes` of Qwen2.5 0.5B, 1.5B and 3B, SmolLM2 and TinyLlama (2.5, 7,
14, 7.5 and 5 GB) came with the catalogue and have no recorded source. They
are above the peaks measured under the same conditions (1.68, 3.38, 5.09,
4.32 and 1.32 GB).

## Disk states: when the server reads the checkpoint folder

Files live where `neuralhfhub` puts them: `<checkpoint folder>/<repo>/<revision>/<file>`;
a URL file goes into the snapshot folder of its source. An entry is
`on_disk` when every required file, URL file and weights group is present
(a shard index counts only with all its shards), `partial` when some file is
or when a file has a part that can resume (`HubPartFileSize`: a `.part` file
with its `.part.info`), else `missing`. The bytes on disk of a `partial` entry
include these parts, so the check of the free space asks only for the rest. A
`.part` file without `.part.info` does not count.

An `on_disk` entry may still lack files of its `optional_files`
(`MissingFiles`); the page offers to download only those. When the repository
answers 404 for one, the download leaves an empty `<file>.absent` beside its
place, so it is not offered again; Delete, a refresh of the file list and the
next download of the entry remove these marks. `missing_bytes` is `size_bytes` minus the bytes on disk, so
`size_bytes` must be the sum of all files the entry names, optional ones too.

The server keeps each entry's disk state (`missing`, `partial`, `on_disk`)
and bytes on disk, and the bytes below the checkpoint folder
(`TWebUICheckpointCatalogue.StoredDiskState`, `ReadScanTotals`). It reads
every entry's files and walks the folder once, at the first request that
needs a state, then re-reads only what an event changes: the entry and every
entry with a source in the same snapshot folder when a download has written a
file (each shard of a weights group too) and when it ends (done, failed or
cancelled), after a `DELETE`, on `GET /api/checkpoints/<id>`, and before a
load (`ResolveLocal`). Load and unload change no file: the slot state is
combined with the stored disk state at each reply.

A **rescan** (`RescanAll`) re-reads every entry and walks the folder again,
for files that another program changes (the `examples/` programs share the
folder): 31 ms for 3000 entries with almost nothing on disk in `--selftest`'s
"catalogue folder" checks; files on disk take longer. It reads the disk
without holding the state lock, so downloads, loads, deletes and replies go
on meanwhile; a refresh made during the scan wins over what the scan read.
One rescan runs at a time, and one asked for within 2 s
(`csWebUIRescanMinIntervalMs`) of the end of the last reuses its result.
These ask for a rescan: `GET /api/checkpoint-states?rescan=1` (the page
sends it at page load and when the Models screen opens from another screen), and every
`GET /v1/models`.

`folder_bytes` is exact after a rescan. In between it changes by the bytes
of the snapshot folders a refresh reads again (every file any entry there may
have, `.part` and `.part.info` files included, each counted once), so files that are no
entry's, or that another program changes, show only at the next rescan; a
file written while a rescan walks the folder may be missed until the next.

## Models the user adds (Hugging Face)

A chat model that is not in the catalogue is added on the page by its
Hugging Face name; the server works out the rest
(`server/uwebuiaddedmodels.pas`). The user pastes `owner/name` or the address
of the model page; the server reads the repository on the Hub, and the page
shows what it found before anything changes.

Limits:
- Chat models only, in the Transformers layout: `config.json`, the weights as
  `model.safetensors` or `pytorch_model.bin` (one file, or shards with their
  `.index.json`), and `tokenizer.json`.
- The `model_type` of `config.json` must be one that
  `PretrainedModelTypeCanBuildWeightTwin` (`neural/neuralpretrained.pas`)
  accepts: `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3_moe`, `qwen3_vl`,
  `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, `gemma`, `gemma2`, `gemma3_text`,
  `gemma4`, `gemma4_text`, `phi3`, `olmo2`, `olmoe`, `mixtral`, `glm4`,
  `granite`, `granitemoe`, `minicpm`, `bitnet`. `BuildFromPretrained` builds
  more types (`gpt_neox`, `gpt2`, `phi`, `falcon`, ...), but no exported
  routine lists them, so the check refuses them for now.
- A gated or private model needs `HF_TOKEN` set when the program starts;
  there is no token field on the page.
- An added model has `"attachments": []` in the model list (its
  `added-models.json` item has no such field). Once it is downloaded, its
  files decide: a Gemma 4 or Qwen3.5 checkpoint with a vision or audio tower
  reads pictures or sounds (`"attachments"` of `GET /api/chat/defaults/<id>`, the
  engine's own test of `config.json` and the weights file), so the page
  should read that field, not the model list's.
- The server builds every Hub address itself from the name it parsed; it
  never fetches an address the user typed. It sets `HF_TOKEN` (as
  `Authorization: Bearer`) only on requests to huggingface.co
  (`HubCreateClient` of `neuralhfhub`), never on those to a test server. That
  client drops the header when a redirect leads to another scheme, host or
  port (for example a weights file on the Hub's LFS or Xet download hosts) and
  does not add it back on a later redirect. The checks and the downloads share
  this client.

**Accepted names**: `owner/name`, and `https://huggingface.co/owner/name`
(also `http://`, `www.`, `hf.co/`, without a scheme), with an optional
`/tree/<rev>`, `/blob/<rev>/...`, `/resolve/<rev>/...` or `/commit/<rev>` for
a revision (else `main`); a query or `#...` is dropped. Owner and name follow
the Hub's rule: letters, digits, `.`, `_`, `-`, at most 96 characters each, no
`--` or `..`, not starting or ending with `.` or `-`. A revision has the same
characters (no `/`). Owner, name and revision are also refused when Windows
keeps them for a device or drops their end (`IsAliasedPathSegment` of
`uwebuihttp`: `con`, `prn`, `aux`, `nul`, `com1`-`com9`, `lpt1`-`lpt9`, also
with an extension, or ending in `.` or a space), since they become folder
names. `datasets/...` and `spaces/...` are refused with their own sentence;
`huggingface.co/<owner>` or `<owner>/` says that the model's name is missing.
The whole text is at most 512 characters.

**Hub checks**: inspect and add each read the Hub on the HTTP thread, so
neither job lane waits. At most `csWebUIMaxHubChecks` (2) run at a time, all
pages together; a third is 429 `hub_busy`. A check makes at most three
requests, each with 10 s to connect and 15 s per read, and reads at most 16 MB
of model information and 4 MB of `config.json` or an index. fpjson parses
recursively without a depth limit, so before each parse
`IsJSONNestingWithin` (`neural/neuralvolume.pas`, also used for every request body) scans
the text once and refuses arrays and objects nested deeper than 64
(`hub_error`; a request body: 400). At most 50000 siblings
(`csHubMaxSiblings`, else `hub_error`) and 4096 shards of an index
(`csHubMaxShards`, else `no_readable_weights`) are read; the siblings are
looked up in a sorted list. A sibling size that is not a whole number from 0
to 1 TiB counts as not given (null); a sum above 100 TB is `hub_error`:

1. `GET {hub}/api/models/<repo>[/revision/<rev>]?blobs=true`: the fields used
   are `id` (the Hub's spelling, used from then on), `siblings[].rfilename`
   with `siblings[].lfs.size` or `siblings[].size`, `gated` (`false`,
   `"auto"`, `"manual"`), `cardData.license` (a text or a list) or else the
   first `license:<tag>` of `tags`, and `pipeline_tag`.
2. `GET {hub}/<repo>/resolve/<rev>/config.json`: `model_type`.
3. For sharded weights, the index, for the shard names (`HubIndexShardPaths`).

The endpoints are in [`API.md`](API.md#models): `POST /api/hub/inspect`, `POST /api/added-models`, `POST /api/added-models/<id>` and `DELETE /api/added-models/<id>`.

**From a folder or an upload** (`POST /api/model-imports`): the Transformers
layout above, or one `.gguf` file, which carries its own configuration,
tokenizer and chat template. Architectures: `llama`, `qwen2`, `qwen3`,
`gemma`, `gemma2`, `gemma3`, `olmo2`, `phi3`, `granite`. Weights: F32, F16,
BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 and the K types (Q2_K to Q6_K). The
`files` of such an item name only the `.gguf` file. Split GGUF models, vision
projector files and Hugging Face repositories with only GGUF files are refused.

## `added-models.json`

```json
{"version": 1,
 "models": [{"id": "added.hubtest.chat-sharded.v1", "name": "My Sharded",
   "task": "chat", "family": "chat-engine",
   "description": "A chat model from Hugging Face (hubtest/chat-sharded).",
   "size_bytes": 3123, "licence": "Licence on Hugging Face: llama3.2.",
   "sources": [{"repo": "hubtest/chat-sharded", "revision": "v1",
     "model_repo": true, "files": ["tokenizer.json"],
     "optional_files": ["chat_template.jinja"],
     "absent_files": ["preprocessor_config.json"]}],
   "maker": "hubtest", "added_by_user": true, "added_ms": 1797252815822}]}
```

In `<data>`, beside `engine-settings.json`, written to a `.tmp` file and
renamed over the old one (`WriteFileReplacing`). The lpr reads it after the
catalogue (`LoadAddedModels`) and prints "Models you added: <n>, listed from
<file>." An item is read by the catalogue reader (`ReadCatalogueText` with the
item's position): the fields above only, `added_by_user` true, `id` starting
with `added.`, task `chat` or `classify`; an error names the item (`model 3 ("<id>"), field
"name" is empty. The model is left out of the list.`).

`absent_files` (only in this file) lists the optional files the program asked
for that the repository did not have. An item in which a name of
`csWebUIChatOptionalFiles` is in neither list was saved before the program
asked for that file: its `file_list_outdated` is true.

An image classifier trained here ([`API.md`](API.md#classifier-training)) is
an item of task `classify`, family `cai-image-classifier`, without `maker`,
whose one source is `{"trained_classifier": "<folder>"}`: `<folder>` (digits
and `-`, at most 40 characters: the server's time id) names
`<data>/classifiers/<folder>/`, and its file is `classifier.nn` there. Only
`added-models.json` may use that source, and only that family has it (the
third column of `csWebUITaskFamilies`, as for `bundled_file`). The disk state
follows the `bundled_file` rule (the file there with exactly `size_bytes`
bytes, else `unusable`); the entry is never downloaded, and its files go only
when it is removed from the list. Two items naming one folder are handled
like two of one repository.
A bad item gets one line at each start, is left out of the list and is saved
back unchanged with the next change. An item whose id, or whose repository at
that revision (letter case aside), an earlier item has is left out the same
way (the first stays), but saved back with `"duplicate_id"` in place of
`"id"`: it stays left out after the first is removed. A file that is not JSON,
nests deeper than 64, is not an object, not `"version": 1` or has no `models`
list is renamed to `added-models.json.unreadable` (or `.unreadable-2`, ...:
never over an earlier one) with one line, and the next change starts a new file;
when even the rename fails, changes answer `added_models_not_saved`. A file
that cannot be read (rights, another program holding it) or is larger than
32 MB (`csWebUIMaxAddedModelsFileBytes`) is left where it is with one line;
the models it holds are not listed and every change answers
`added_models_not_saved` with the reason, so the file is never overwritten.

At start the server lists the trained classifiers again that a missing or
renamed file no longer names ([`API.md`](API.md#classifier-training), "On
disk"), so an item removed by hand comes back: remove a classifier on the
Models screen. Models from Hugging Face or a folder do not come back; their
files stay on disk.

When a later catalogue ships a repository the user
added, both entries are listed and share the files; the user may remove theirs.
