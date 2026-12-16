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
Synth sound NAME [--duration SECONDS] [--pitch SEMITONES] [--intensity 0..1] [--seed N] [--out FILE.wav]
Synth instruments [NAME]      every instrument with its settings (or one)
Synth effects                 the track effects with their fields
Synth sounds                  the sound effects with their settings
Synth templates               the score templates
Synth template NAME [--out FILE.json] [--force]
Synth help
```

- `render` reads the score, refuses it with every problem at once, else
  renders it to `--out` (default: the score's name with `.wav`, or
  `NAME-barsFIRST-LAST.wav` with `--bars`). The piece is set to -28 LUFS.
  `--bars` plays part of the score: `9-16`, one bar `9`, or a section's name.
  `--threads` is how many tracks render at once (default: the number of
  processors). `--seed` replaces the score's seed (0 to 2147483647).
  Progress goes to the error output once a second.
- `sound` makes one sound effect, mono. Each sound has its own duration range
  (`Synth sounds` prints it); pitch is -24 to 24 semitones (default 0),
  intensity 0 to 1 (default 0.5), seed 0 to 2147483647 (default 1).
- `template NAME` prints a template's score; with `--out` it writes it to a
  file and refuses to overwrite one unless `--force` is given. `render` and
  `sound` overwrite their `--out`.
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
| sound | sound, file, seconds, samples, channels, sample_rate, duration, pitch, intensity, seed, peak_dbfs |
| instruments | instruments (or instrument): name, kind, family, words, octave, can_slur, range, settings [{name, default, low, high or choices, written_as_text, words}] |
| effects | effects: name, words, example, fields [{name, default (null: required), whole, low, high, words}] |
| sounds | sounds: name, description, use, settings [{name, default, low, high, unit, words}], seed {default, low, high} |
| templates | folder, templates: name, title, description, key, tempo, time, bars, seconds, loop, sections, tracks |
| template | name, text (or file with `--out`) |
| help | commands |

Without `--json` the program answers in plain sentences; problems go to the
error output as `place: sentence`.

## For an agent writing music

1. `Synth template calm --out my.json` (or start from a cookbook score).
2. Edit `my.json`; `Synth instruments NAME` and `Synth effects` give every
   setting and range.
3. `Synth render my.json --json`; fix each `{place, sentence}` until `ok`.
4. Read `warnings` (notes left out or outside an instrument's range).
5. Listen; `--bars SECTION` renders one section quickly.
