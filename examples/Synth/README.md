# Synth: music from a score, sound effects by name

`Synth` plays a JSON score with 44 built-in instruments and makes 41 sound
effects. It writes 16-bit WAV files at 48 kHz. No model and no download are
needed. It is a port of the music studio and the sound effects of
schu-video-generator (commit d809763) to Free Pascal; the web UI's Synth screen
uses the same code (`neural/neuralsynth*.pas`).

- The score format: [SCORE-FORMAT.md](SCORE-FORMAT.md).
- Worked scores, each rendered once: [COOKBOOK.md](COOKBOOK.md) and the
  files in [cookbook/](cookbook/).
- Templates: [templates/](templates/) holds 17 scores (the original's beds).
  `Synth templates` lists them and the web UI's template picker reads the same
  folder. The tests read them from here too.

## Build

```
lazbuild examples/Synth/Synth.lpi
```

The program is `bin/<cpu>-<os>/bin/Synth`.

## Commands

```
Synth render SCORE.json [--out FILE.wav] [--bars 33-48|33|SECTION] [--threads N] [--seed N]
Synth check SCORE.json [--out FILE.wav] [--bars ...] [--threads N] [--seed N]
Synth sound NAME [--duration SECONDS] [--pitch SEMITONES] [--intensity 0..1] [--seed N] [--out FILE.wav]
Synth instruments [NAME]      every instrument with its settings (or one)
Synth effects                 the track effects with their fields
Synth sounds                  the sound effects with their settings
Synth templates               the score templates
Synth template NAME [--out FILE.json] [--force]
Synth outline SCORE.json      sections, chords as Roman numerals, tracks and their steps
Synth edit SCORE.json --ops JSON [--out FILE.json] [--dry-run]
Synth help
```

- `render` reads the score, refuses it with every problem at once, else
  renders it to `--out` (default: the score's name with `.wav`, or
  `NAME-barsFIRST-LAST.wav` with `--bars`). The piece is set to -28 LUFS.
  `--bars` plays part of the score: `9-16`, one bar `9`, or a section's name.
  `--threads` is how many tracks render at once (default: the number of
  processors). `--seed` replaces the score's seed (0 to 2147483647).
  Progress goes to the error output once a second.
- `check` renders the score once and reports how it will sit under
  narration: loudness and how steady it is, peaks, the tempo heard, the
  loop's seam, how much of the sound is in the voice's range (300 Hz to
  3 kHz), bass, highs, the key and each chord, whether a lift lifts and a
  build builds, each track's share, then advice that names the score's keys
  (for example ``lower `"arp": {"volume": -2}` (now 0)``). The verdict is
  `fine under narration`, `fine under narration, N notes (...)` or
  `needs work: N things to fix (...)`. The limits and sentences are the
  original's `vidgen music check` (see "The check" below). With `--out` the
  audio it measured is written too; with `--bars` the bars are measured as a
  one-shot of the sections they overlap.
- `sound` makes one sound effect, mono. Each sound has its own duration range
  (`Synth sounds` prints it); pitch is -24 to 24 semitones (default 0),
  intensity 0 to 1 (default 0.5), seed 0 to 2147483647 (default 1).
- `template NAME` prints a template's score; with `--out` it writes it to a
  file and refuses to overwrite one unless `--force` is given. `render`,
  `check` and `sound` overwrite their `--out`.
- `outline` reads the score and tells its shape: key, tempo, bars and
  seconds; each section with its first bar, start, key and chords as Roman
  numerals (`i IV i VII (Dm G Dm C)`); each track in mix order with its
  instrument, kind, the sections it plays in, its steps and effects. With
  `--json` the outline has the original studio's fields (see below).
- `edit` changes the score by operations and writes it back (in place, or to
  `--out`); `--dry-run` writes nothing and prints the result (`--out` with
  it is refused). A result that is the same score is not written over the
  score file (`unchanged`), but `--out` writes it all the same. Path operations
  work on any score that is JSON, so they can mend one that does not read;
  the other operations need a score that reads. At most 1000 operations at
  once. `--ops` is one
  operation as a JSON object or a list of them, applied in order; the result
  must read as a score, else its problems are the answer and nothing is
  written. The operations (the original studio's):
  - on a path such as `tempo`, `tracks.bass.volume` or `sections[1].bars`:
    `{"op": "set", "path": P, "value": V}`, `{"op": "delete", "path": P}`,
    `{"op": "insert", "path": P, "index": N, "value": V}` (into a list),
    `{"op": "rename", "path": P, "to": NAME}` (a key keeps its place),
    `{"op": "unset", "path": P, "keep": 2}` (delete, then drop the objects
    left empty, keeping the first `keep` parts of the path);
  - on the song: `{"op": "add_track", "instrument": I, "name": N?}` (a first
    pattern for the instrument, volume -6; the name defaults to the
    instrument's, then `_2`, `_3`, ...), `{"op": "delete_track", "name": N}`,
    `{"op": "add_section", "after": INDEX?, "name": N?, "bars": 4?}`,
    `{"op": "remove_section", "name": N}` (a track that played only there
    goes too), `{"op": "rename_section", "name": N, "to": NEW}`;
  - on a track: `{"op": "change_instrument", "track": T, "instrument": I}`
    (keeps the settings the new instrument has, clamps them to its ranges,
    drops the others, and says so in `notes`), `{"op": "play_mode", "track":
    T, "mode": "chords" | "steps"}`, `{"op": "section_plays", "track": T,
    "section": S, "plays": true | false}`.

  The score is written with 2 spaces of indent and its keys in their order,
  the layout of the templates: a score in another layout (its own spacing or
  line breaks) comes back in this one, so only the values are kept, not the
  layout.
- `propose SESSION_FOLDER (--reply FILE | --ops JSON) [--agent NAME] [--base N]`
  answers the web UI studio's "Ask an agent" (the original's `studio_propose`
  MCP tool): `--reply` is an assistant's reply as text (the score in a
  ```json block, or a list of edit operations there; `n1: ...` lines for the
  notes; `summary: ...`), `--ops` edit operations as `edit` takes them. The
  base is `--base`, else the hand-off's (`request.json`), else the current
  version. The result is checked (it must read and differ from the base, else
  its problems are the answer and nothing is written), then written as
  `inbox/<YYYYMMDD-HHMMSS-xxxxxx>.json` in the session folder (the hand-off
  names it). The studio picks it up as a proposal: within 1.5 s while the
  session is open in a page, else when it is opened. `--dry-run` checks and
  writes nothing. No network: the program only writes the file.
- `--templates-dir DIR` names the template folder. By default the program
  looks for `examples/Synth/templates` below the current folder, then below
  its own folder and each parent folder.

### Answers for programs: `--json`

Every command takes `--json`: the answer is one JSON object on the standard
output. A command that worked answers `"ok": true` with its fields, for
example:

```
$ Synth render cookbook/trance.json --bars build --seed 7 --threads 4 --json
{"command": "render", "score": "cookbook/trance.json", "title": "High Pass",
 "file": "trance-bars9-16.wav", "seconds": 21.912, "samples": 1051776,
 "channels": 2, "sample_rate": 48000, "loop": false, "bars": "9-16", "seed": 7,
 "loudness_lufs": -28, "peak_dbfs": -15.82, "threads": 4, "render_seconds": 7.3,
 "warnings": [], "ok": true}
```

A problem answers `"ok": false` and `"problems"`, a list of
`{"place", "sentence"}`; the exit code is 1 (2 for a wrong command line):

```
$ Synth render bad.json --json
{"command": "render", "ok": false, "problems": [
  {"place": "key", "sentence": "key 'A minr': unknown mode 'minr'; did you mean 'A minor'? (modes: ...)"},
  {"place": "tempo", "sentence": "300 is out of range (40 to 240)"},
  {"place": "tracks.kick.instrument", "sentence": "unknown instrument 'kik'; did you mean 'kick'? (instruments: ...)"}]}
```

The fields of each command:

| Command | Fields |
| --- | --- |
| render | score, title, file, seconds, samples, channels, sample_rate, loop, bars (null: all), seed, loudness_lufs, peak_dbfs, threads, render_seconds, warnings |
| check | score, bars (null: all), seed, threads, file (null without `--out`), name, kind, seconds, loop, verdict, facts {lufs, short_term_p10, short_term_p95, steadiness_db, true_peak, peak_to_loudness_db, tempo_heard (null: no steady beat), seam_ratio (a loop), voice_share, voice_bar_max_db, bass_share, highs_db, highs_bar_max_db, key_heard, key_fit, in_key, in_chord_min {track, share, where, chord}, bar_voice_db [], bar_lufs [], title, key, tempo, time, bars}, findings [{topic, level (ok, note, fix), text, fixes []}], sections [{name, first_bar, bars, start, key, lufs, bright_db, first_half_lufs, second_half_lufs, brighter_db, lift_db, lift_brighter_db, build_db}], tracks [{name, instrument, all_share, voice_share, bass_share, highs_share, peak_db}], timings {render, total}, check_seconds, warnings |
| sound | sound, file, seconds, samples, channels, sample_rate, duration, pitch, intensity, seed, peak_dbfs |
| instruments | instruments (or instrument): name, kind, family, words, octave, can_slur, range, settings [{name, default, low, high or choices, written_as_text, words}] |
| effects | effects: name, words, example, fields [{name, default (null: required), whole, low, high, words}] |
| sounds | sounds: name, description, use, settings [{name, default, low, high, unit, words}], seed {default, low, high} |
| templates | folder, templates: name, title, description, key, tempo, time, bars, seconds, loop, sections, tracks |
| template | name, text (or file with `--out`) |
| outline | score, outline {title, key, tempo, time, bars, loop, seed, seconds, sections [{name, start, bars, key, chords, first_bar, own_progression, progression {text, written, chords [{symbol, numeral, name}]} or null, chord_seconds []}], tracks [{name, instrument, instruments?, plays, sections, effects, steps, volume, pan, settings, kind, levels {SECTION: [per bar: per step the gain of a hit, 0 a rest, -1 a hold] or null (chords)}, spec}], sections_written, progression, description, bar_seconds, steps_per_bar} |
| edit | score, dry_run, labels (one per operation; none for a song or track operation that changed nothing), label, notes, text (with `--dry-run`), unchanged, outline, file (null: nothing written); a result with problems: labels, notes, problems |
| help | commands |

Without `--json` the program answers in plain sentences; problems go to the
error output as `place: sentence`.

## For an agent writing music

1. `Synth template calm --out my.json` (or start from a cookbook score).
2. Edit `my.json`, by hand or with `Synth edit` (`Synth outline my.json`
   shows the shape first); `Synth instruments NAME` and `Synth effects` give
   every setting and range.
3. `Synth render my.json --json`; fix each `{place, sentence}` until `ok`.
4. Read `warnings` (notes left out or outside an instrument's range).
5. `Synth check my.json`: change one thing the advice names, check again,
   compare ([COOKBOOK.md](COOKBOOK.md) has a worked report).
6. Listen; `--bars SECTION` renders one section quickly.

## The check

`check` is a port of `vidgen music check` (`studio/check.py` and
`measure.py`, commit d809763): the same measures, limits and sentences. It
costs one render: the render hands each track's sound to the check before it
is summed (`OnTrackRendered`, `OnTrackStem` in `neural/neuralsynthrender.pas`),
and the measures of the whole piece then run on a thread list of their own
(`--threads` threads), with progress `checking the piece` and a cancel
between measures. Its memory: skyline on 8 threads peaks at 1745 MB, the
render alone at 1257 MB (Colab T4 VM, peak resident size of the program). Skyline
(60 s, 14 tracks) on 8 threads: render 24.5 s alone, check 29.9 s in all
(render 26.2 s); the documentary cookbook score (46 s): 9.9 s (render 6.5 s).

What differs from the original:

- The advice writes the score's keys as JSON, not YAML: `arp.volume: -2`
  becomes `"arp": {"volume": -2}`, `pad: sections: {lift: {volume: 2}}`
  becomes `"pad": {"sections": {"lift": {"volume": 2}}}`, `octave: 5`
  becomes `"octave": 5`, `only: [lift]` becomes `"only": ["lift"]`, `key:`
  becomes `"key"`, `progression` becomes `"progression"`, `kick.steps`
  becomes `"kick": {"steps": ...}`, and so on for `settings`, `lowpass`,
  `highpass`, `master`, the riser track and the volume and filter ramps.
- A number that is infinite or not a number (the loudness of silence) is
  `null` in `--json`, where the original writes `-Infinity` or `NaN` (not
  JSON).
- `--out` is the WAV of the render that was checked; in the original it is
  a folder for the check's files.
- A silent piece or bar range gets one finding (`silence`) and no advice;
  the original has no case for silence.
- The loudness line says `(Synth renders music at -28 LUFS)` where the
  original says `(schu-video-generator plays music at -28 LUFS at volume 0)`,
  and the steadiness advice says `Synth does not level music within a piece`
  where the original names schu-video-generator.
- Not ported: the narration demo (it mixes a voice recording under the music),
  the spectrogram picture, `--compare`, and the check of an audio file.

