# Synth fixtures and the JSON score format

Reference data for the Pascal port of the music and sound effect synthesizer of
schu-video-generator (MIT, same authors; tasklist section "Synth", task S1).
Source: commit `d809763` of `../schu-video-generator`. Every file here records
that commit (`source` in each fixture, `commit` in `scores/manifest.json`).

Made by two tools (Python, numpy and PyYAML: the original's own needs):

```
python3 -I tools/synth_score_to_json.py --all   # scores/  (convert + check)
python3 -I tools/synth_fixture.py               # dsp.json, parsed/, instruments-table.json, sounds.json, instruments.json,
                                                # effects.json, render.json, check.json (--only effects,render: just those)
```

`synth_score_to_json.py SCORE.yaml [-o SCORE.json] [--check]` converts one
score file. Both tools take `--source`; `synth_fixture.py` takes `--out`.

## Files

| File | What it holds | Comparison on the Pascal side |
| --- | --- | --- |
| `examples/Synth/templates/*.json` (17; named `beds/<name>.json` in the manifest) | the original's templates (`studio/beds/*.yaml`); the one copy is the Synth program's data, outside this folder | input of S3 (reader) and S5 (render), through `SynthScorePath` of `tests/SynthMeasures.pas` |
| `scores/examples/*.json` (12) | the original's example scores (`examples/**/assets/music/*.yaml`; 10 use orchestral instruments) | input of S3 |
| `scores/manifest.json` | each converted file and the YAML file it came from | - |
| `parsed/<group>/<name>.json` (29) | per score: the structure the original's reader builds and the note events | **equal** (floats relative 1e-9) |
| `instruments-table.json` | the 44 instruments (kind, group, words, level, octave, harmonics, seeded, range of notes, settings with default, low, high, words, choices), the effects' fields | **equal** |
| `dsp.json` | filters, tone, fades, band sweep, K-weighting, loudness, finishing steps, WAV sample rule | **within a tolerance**: each block names its own (`compare`) |
| `sounds.json` | the 41 built-in sound effects (name, description, use, duration and its range; pitch and intensity settings), 3 renders each, as measures | the table **equal**; per sound `compare`: `exact` or `range` |
| `instruments.json` | the 44 instruments, one note or hit each, as measures | per instrument `compare`: `exact` or `range` |
| `effects.json` | the track effects' processing (`effects.py`) on formula inputs: curves, smooth, swept filter, echo, widen, duck dip, gate window | **within a tolerance**: each block names its own (`compare`) |
| `check.json` | `vidgen music check`'s report (`check_dict` unrounded, plus the printed text) of the two scores of render.json and of bars 2-3 of render_check, and of 3 pieces' bars (horizon 5-20, breakthrough 1-8, bright 1-8) over 6 draws each (seed + k, every random draw shifted by k: the drums' noise does not follow the score's seed): facts, sections, tracks, findings (topic, level), every key's fit | the two scores and the bar range **within 1e-5 dB and 1e-8 of a share**, verdict, findings, advice and text equal after the declared rewordings (YAML to JSON, the program's name); the pieces within the seeds' range widened, the same findings: `tests/TestNeuralSynthCheck.pas` |
| `check-compare.json` | made by `tools/synth_check_compare_fixture.py` (S19): `compare_rows` and `compare_text` of two pairs of scores (render_check and loop_check; voice and bass of check-edits) checked at the common hop, and the size of their `spectrogram_image`; `check_music_audio` of loop_check as `Synth render` writes it (`--wav`; its SHA-1), unrounded and rounded facts, the text, the picture's size and its spectrogram's colours (`_colour`); the start of `decode_audio`'s refusal | the table and text **equal**; the audio check within 1e-5 dB and 1e-8 of a share, its text equal after the declared rewordings, its rounded facts equal; picture sizes equal; colours within 1 (equal at 48,000 of 48,000 values): `tests/TestNeuralSynthCheck.pas` |
| `edit.json` | made by `tools/synth_edit_fixture.py` from the studio's `song.py`, `inspector.py`, `edits.py` and `app._apply_ops` (the templates read as YAML, which JSON is): `describe_score` of the 17 templates (without the tracks as written) and every chord's Roman numeral; `default_steps` of the 44 instruments in 4/4, 3/4, 6/8; `studio_catalog` (units, scales, integers); Python's `round(x, n)` of 3000 doubles made by one formula (as a SHA-1); 87 edit cases on the two small scores of the original's tests `test_studio_song.py` / `test_studio_inspector.py` (converted to JSON) and on templates: labels, notes, the result (whole, or the SHA-1 of its 2-space-indented JSON for a template), the places of its problems, or the refusal | **equal** (outline floats relative 1e-9), sentences after the declared rewordings (`rewordings` in the file: JSON for YAML; a set's label shows its value as JSON): `tests/TestNeuralSynthEdit.pas` |
| `render.json` | a one-shot and a loop of deterministic instruments rendered whole (measures, every 401st sample, dense windows); the 17 templates and 3 examples' length, loudness, peak, warnings | see "render.json" below |

Total size: 2.22 MB in this folder, and the templates 0.09 MB. By part: scores 0.31 MB (indented, for reading), parsed
0.95 MB (the 10 orchestral scores 0.51 MB), dsp 0.27 MB, sounds 0.17 MB,
instruments and table 0.10 MB, effects 0.14 MB, render 0.09 MB, check 0.09 MB,
edit 0.15 MB.

## The JSON score format

A score is one JSON object with exactly the keys, sections and tracks of the
original's YAML score files (`score_file.py` at the source commit). The
converter writes `yaml.safe_load` of the YAML as JSON: anchors and aliases are
resolved, comments are dropped, nothing is renamed or added. What each value
means is the original's (its `docs/COOKBOOK-MUSIC.md`). The form of each value:

- **The text**: strict JSON as Python's `json` reads it, in UTF-8 (a byte
  order mark is skipped). At most 4194304 bytes (about 87 times the longest
  example, 48 KB) and lists and objects nested at most 32 deep (a score needs
  7: a point of a curve in a section's changes); beyond either the text is
  refused, not read. An empty text or `null` is "the file is empty". The port
  reads the text itself into fpjson values (fpjson's reader turns non-ASCII text
  into `?` unless the system code page is UTF-8 and recurses without a limit),
  so a JSON fault is refused as "line R, column C: not valid JSON: ..." with
  the place of the fault (columns count characters).
- **Object keys**: a key written twice in one object is an error (the converter
  refuses one in the YAML): "line R, column C: the key 'x' is written twice in
  one object; ...", the place being the second key (keys compare after their
  escapes: `"\u0074empo"` is `tempo`). A key is at most 255 bytes (fpjson's
  limit for member names; the original sets none, and no score key comes near
  it): a longer one is refused with its place.
- **Top level** (other keys are an error): `version` (1), `title`,
  `description` (text), `key` (text: `"A minor"`, `"Am"`, `"F# major"`, `"Bb"`,
  `"D dorian"`), `tempo` (number 40-240), `time` (text `"4/4"`, `"3/4"`, `"6/8"`:
  1-16 over 2, 4 or 8; default `"4/4"`), `seed` (whole number 0..2^31-1, default
  1), `loop` (true, default / false), `bars` (whole number) **or** `sections`
  (array, not both), `progression`, `chord_bars` (number 0.125-64, a whole
  number of beats; default 1), `tracks` (object), `master` (object: `lowpass`
  1000-16000, default 4500; `highpass` 10-200, default 32). Required: `key`,
  `tempo`, `tracks`, and `bars` or `sections`.
- **Section** (array element): `name` (text `[a-z][a-z0-9_]*`, unique), `bars`
  (whole number 1-512), `key`, `progression`, `chord_bars` (as at the top).
  The piece is at most 512 bars and 600 s.
- **Progression**: a text of chord symbols split on spaces, `|` and `,`
  (`"i VI III VII"`, `"Am F C G"`), or an array whose elements are a chord symbol
  (text) or an object `{chord, notes, bass}`: `notes` an array of note names
  (`"A3"`) or MIDI numbers 0-127, `bass` one of them.
- **Tracks**: an object, track name (`[a-z][a-z0-9_]*`) -> track; **the order
  of the keys is the track order** (render order, event order); the reader keeps
  file order (fpjson does). Track keys: `instrument` (text, required), `play`
  (`"chords"`), `rest` / `only` (a section name or an array of them; not both),
  `sections` (object: section name -> the changes for that section, which may
  also hold `instrument`), and the part keys.
- **Part keys**: `steps` (text, or an array of texts joined with `" | "`: the
  step pattern language of `patterns.py`), `accent` (text `"3+3+2"` or an
  integer), `octave` (whole number 0-8), `transpose` (whole number -36..36),
  `settings` (object: setting name -> number, or text for a setting with
  `choices`; ranges in `instruments-table.json`), and the effects below.
- **Curve**: a number (constant), `{"from": a, "to": b}` (a ramp over the
  section), or an array of `[bar, value]` points (bar 0-512 from the section's
  start, not going back).
- **Effects** (`effects.py` `EFFECTS`; also in `instruments-table.json`):

  | Key | Form | Fields: default, range |
  | --- | --- | --- |
  | `volume` | curve, dB | -60..24; default 0 |
  | `pan` | number | -1..1; default 0 |
  | `spread` | number | 0..1; default 0 |
  | `width` | curve | 0..2; default 1 |
  | `lowpass` | curve, Hz | 40..16000; no default |
  | `highpass` | curve, Hz | 20..8000; no default |
  | `duck` | object, or text / true = `to` | `to` text, default `"kick"` (a track name or `"beat"`); `depth` 0.45, 0..1; `release` 0.15, 0.03..1; `follow` false (boolean) |
  | `gate` | object, or text = `steps` | `steps` required (x X o . - only); `duty` 0.55, 0.1..1; `floor` 0.08, 0..1 |
  | `echo` | object, true, or number = `delay` | `delay` 0.75, 0.05..4 (beats); `feedback` 0.35, 0..0.9; `repeats` 2, whole 1..12; `pingpong` true (boolean) |
  | `reverb` | object, true, or number = `mix` | `size` 1.8, 0.2..8; `mix` 0.2, 0..1; `tone` 4000, 500..12000; `predelay` 0.02, 0..0.2 |

- **Off**: for `width`, `lowpass`, `highpass`, `duck`, `gate`, `echo` and
  `reverb` only, at track level and in a section's changes, `null`, `false`,
  `"none"` or `"off"` means the effect is off (`is_off`, score_file.py 727-742).
  `0` is not off. For `volume`, `pan`, `spread` and every other key, `null` is
  an error.
- **Numbers**: an integer literal (no `.`, no exponent) and a float literal
  differ, as they do for the original (Python's json and fpjson both keep the
  difference). Where the original asks for a whole number (`bars`, `seed`,
  `octave`, `transpose`, `repeats`, a setting with `choices`) both are accepted
  when the value is whole (`4.0` is 4). A MIDI number in `notes` / `bass` must
  be an integer literal: a float there is read as text and refused. Booleans are
  never numbers.
- **A non-text value in a text place** (`key`, `time`, chord symbols, names,
  `instrument`, `accent`, duck `to`, `rest` / `only`, `title`, `description`):
  the original reads it with Python's `str()`. The port does the same for an
  integer literal (its decimal digits: `accent: 4` is `"4"`), `true` / `false`
  (`"True"` / `"False"`) and `null` (`"None"`). A float literal there gives a
  text the original refuses in every such place but `title` and `description`
  (`"4.0"` is no key, time, chord, name or accent); the port refuses it there
  with its own sentence, and in `title` / `description` writes Python's `repr`
  (shortest decimal that reads back to the same Double, `.0` added when whole).
  An array or object in `title` / `description` (the original writes its
  `str()`) is refused: "expected text, got ...".
- **Accent**: a group of more than 9 digits after its leading zeros is refused
  as longer than any bar (the original reads any length and then finds that it
  does not fill the bar).
- **Huge numbers**: a number beyond about 1e308 is inf, as Python reads it, and
  every place refuses it as out of range (`tempo: inf is out of range (40 to
  240)`); an integer literal beyond 64 bits is shown with its digits as written.
  A number written as text (a mark's `[decay=0.3]`, a dynamic `[-6]`) is read
  as Python's `float()` reads it: digits required (`.`, `-.` and `E5` are no
  numbers), `_` between digits allowed, `inf` and `nan` not numbers.
- **Whitespace** in steps, progressions and marks is Python's (`str.split()`):
  also the no-break space, U+2000-200A, U+3000 and the other Unicode spaces.
  A refusal quotes a non-ASCII symbol whole and counts positions in characters.
- **null where chords belong**: `progression: null` (top level or in a
  section) is refused as no chords; the original takes it as written and then
  fails while playing (its chord notes have no chord).
- **`version: true`**: refused (booleans are never numbers here); the original
  accepts it because Python's `True == 1`.
- Values YAML 1.1 reads as booleans (`on`, `off`, `yes`, `no` unquoted) are
  booleans in the JSON, as the original sees them.

The converter refuses a YAML file that JSON cannot hold unchanged (a key that
is no text, a key written twice, a date, a non-finite float), and its check
reads the YAML data and the JSON file with the original's reader
(`parse_music_score`) and needs the same score and the same note events from
both. All 29 files pass.

## parsed/: structure and note events

`structure`: the `MusicScore` the original's reader builds. Score facts (`key`
as `{name, tonic, mode}`, `tempo`, `time` `[beats, unit]`, `seed`, `loop`, `beat`
and `bar` in samples at 48 kHz, `bars`, `samples`, `lowpass`, `highpass`);
`sections` with `first_bar`, `bars`, `key` and `chords` (each: `chord`
`{symbol, name, root, intervals, bass}`, `key` name, `start` and `length` in
samples, `notes` and `bass_note` as written or null); `tracks` with
`instrument`, `play_chords` and `parts` (section name -> part). In a part, a
field that is null is absent (so `step_counts` is absent for a `play: chords`
track, `octave` for a drum, an effect that is off); `transpose`, `volume_db`,
`pan` and `spread` are absent when 0; every other value stays, zeros included
(`octave: 0`). Steps appear as `step_counts` (steps per bar), a gate's pattern
the same way. `settings` holds every setting of the instrument (defaults
included).

`events`: track name -> its notes and hits in time order (`events.score_events`),
one row each, columns `event_columns`: `start`, `length` (samples), `pitches`
(MIDI numbers; empty for a drum), `dynamic`, `dynamic_end` (dB), `gain`,
`stroke` (name or null), `slur`. Trailing columns at their default (`[]`, 0, 0,
1, null, false) are left out of a row.

## dsp.json: inputs as formulas, and the rules that decide the results

Inputs are not stored; each case gives a formula the Pascal test computes in
`Double`:

- `{"kind": "sines", "n", "channels", "parts": [...]}`: sample `i` of channel
  `ch` is the sum over the parts on that channel of
  `amp * sin(2 * pi * hz * i / 48000 + phase)`, for `from <= i < to` (defaults:
  `ch` 0, `phase` 0, `from` 0, `to` n). With `channels` 1 the input is mono.
- `{"kind": "impulse", "n", "at", "amp"}`: zeros, `amp` at sample `at`.
- `{"kind": "linspace", "n", "from", "to"}`: numpy's `linspace`.
- `{"kind": "impulses", "n", "channels", "parts": [{"ch", "at", "amp"}]}`: zeros, `amp` at `at` on `ch`.
- `{"kind": "geomramp", "n", "from", "to"}`: `from * (to / from) ** (i / (n - 1))` (a cutoff curve).

Blocks and the rules behind them:

- `responses`: lowpass `1/sqrt(1 + (f/fc)^(2 order))`, highpass the same with
  `fc/f` (0 at f = 0), band `exp(-0.5 (log2(max(f,1)/center)/width)^2)`,
  K-weighting (the two BS.1770 biquads at 48 kHz, magnitude at f). Some values
  are exactly 0 (highpass and K-weighting at 0 Hz).
- `filtered_pow2` (`sfx._filtered`): FFT size `1 << max(1, bitlength(2n - 1))`
  (the input zero-padded), spectrum times the real gain at `rfftfreq(size)`,
  inverse, first n samples.
- `tone_filter_circular` (`music._tone_filter`): FFT of the buffer's own length
  (no padding: circular), gain highpass(order 2) times lowpass(order 2). Lengths
  999 and 1009 (prime): the Pascal FFT must take any length, or do the same
  circular convolution another way.
- `tone` (phase `2 pi cumsum(hz) / 48000`), `fades`, `band_sweep` (`sfx._sweep`:
  1024-sample Hann frames, hop 256, each in a 2048 buffer; centre
  `from * (to / from) ** u`).
- `loudness_momentary` (`sfx.loudness`): a signal under 400 ms is zero-padded
  to 19200 samples; K-weighting by `_filtered` per channel; power summed over
  channels; the largest mean over windows of 19200 samples every 480;
  `-0.691 + 10 log10(mean)`.
- `loudness_integrated` (`loudness.integrated_loudness`): blocks of 480000
  samples (10 s), each read with 24000 samples (0.5 s) more on each side (zeros
  outside the signal) and K-weighted by a circular FFT over that extended
  length; the middle part's power, summed over channels, is summed per step of
  4800 samples (a last partial step is dropped); gating blocks are 4 steps (400
  ms, 75 % overlap), absolute gate -70, relative gate -10 LU. The 12 s case
  spans two blocks; the 3 s case has a quiet half the relative gate removes.
- `finish_sound` (`sfx._finish`, one case at the -9 dBFS ceiling),
  `finish_music` (`music._finish`: the gain to -28 LUFS integrated).
- `wav_samples`: `clip(round(x * 32767), -32768, 32767)`, round half to even
  (the last three rows hit exact halves: 0.5, 1.5, 2.5 give 0, 2, 2). The
  original's SFX track writer (`write_track`, sfx.py 1421-1426) rounds float32
  sums the same way.
- Loudness `null` means `-inf` (silence, or under 400 ms for the integrated).

## sounds.json and instruments.json: measures

Measures of a signal `x` (n samples, c channels): `samples`, `channels`;
`peak` max |x|; `rms` sqrt(mean of x^2 over all samples and channels);
`band_shares`: the power |rfft|^2 of each channel summed, the share of the total
in the bands `[0, 63)`, `[63, 125)`, ..., `[8000, 16000)` and `[16000, 24000]`
(the last band includes the Nyquist bin; edges in `band_edges_hz`);
`centroid_hz`: sum(f * power) / sum(power); `energy_quarters`: x^2 summed over
channels, the share of the total in each quarter (quarter k from round(k n / 4)
to round((k + 1) n / 4)); sounds also `loudest_400ms_lufs` (`sfx.loudness`).

`compare` per sound or instrument:

- `exact` (draws no random numbers): the port can follow the original's
  arithmetic. `exact_rule` in the file: the measure `samples` (the count; no
  sample values are stored) equal; peak, rms, centroid
  relative 1e-5; loudness absolute 1e-4; band shares and energy quarters
  ABSOLUTE 1e-6 (tiny shares are rounding noise). Sounds come out of
  `sfx._finish` as float32 and are measured so: the original gives no float64
  path without re-implementing `_finish`.
- `range` (draws random numbers): `reference` holds the measures with the
  original's seeds, `range` the [min, max] of each measure over 9 seeds (the
  original's and 8 others: the tool makes every `numpy.random.default_rng(seed)`
  draw from `(seed, k)`, its caches cleared before each render, also the notes
  `additive.remembered` keeps). Every orchestral instrument draws: all 17 are `range`. The Pascal
  check: samples and channels equal; each measure inside its range widened by
  half the range's width plus `range_margins` on each side, measured in dB for
  peak (1.5) and rms (1.0), in LU for loudness (0.5), in octaves for the
  centroid (log2 1.1), and absolute for band shares (0.03) and energy quarters
  (0.05). These come from data: 4 further seeds (9-12) of every random
  instrument of S4 are inside the widened ranges (the tool prints the count).
  The orchestral 17 (seeded, or percussion) and the 29 random sound effects
  spread wider: 9 seeds of a four-player low_brass section gave band share 4 a
  range of 0.236-0.357, 24 seeds give 0.197-0.461, and with 9 seeds some further
  seeds fell outside; in a one-off count while porting the sounds (S6; not a
  step of the tool), 53 of 3480 of the original's own sound renders (seeds
  20-59) fell outside 9-seed sound ranges (typing 16 of 120, crackle 12 of 120,
  splash 7 of 120: sparse sounds). Their `range` comes
  from 24 seeds (`range_seeds`), and each carries
  an `allowance` per measure, in the measure's unit (dB, octaves or plain):
  max(half the range's width, 3 times the seeds' standard deviation) plus the
  margin. The Pascal check widens the range by the allowance where there is
  one. 12 further seeds of each are checked by the tool: 0 instrument renders
  outside, 2 of 1044 sound renders (step_grass +12: rms and loudness; thunder
  at intensity 1: loudness).
  A first try with the margins alone, no widening, left 28 of 408 checks (102 random renders, 4 seeds each)
  outside (crackle, typing, step_grass and other sparse sounds), so the
  widening by half the width is part of the rule. Energy per quarter replaces a
  10-segment envelope, which varied by up to 47 dB between seeds on sparse
  sounds (crackle, typing, footsteps).
- `means` (each random sound effect, `mean_rule`): the range rule is wide
  enough for a missing layer or a shifted pitch to pass on a sparse sound, so
  each random sound also carries, per measure, [mean, standard deviation] over
  `mean_rule.seeds` (64) of the original's seeds at pitch 0, intensity 0.5, in
  these units: `peak_db` and `rms_db` (dB), `lufs`, `centroid_octaves` (log2 of
  the centroid in Hz), `band_db` (10 log10 of each band share, not under
  `band_db_floor`, -90 dB: a faint layer counts) and `energy_quarter` (plain).
  The Pascal check renders its own seeds and requires |its mean - the
  original's mean| <= `standard_errors` (5) x sqrt(sd_original^2 / 64 +
  sd_port^2 / port seeds) + the measure's floor in `floors` (peak and rms 0.1
  dB, loudness 0.1 LU, centroid 0.01 octave, band 0.3 dB, quarter 0.005).

`sounds.json`: per sound its `description` and `use` (the original's words),
`duration` and `duration_range`, and renders at (pitch 0, intensity 0.5), (12, 0.5),
(0, 1.0), at its default duration, through the original's `_builtin` steps
(the same samples as `sfx.synthesize`, checked). `settings`: pitch and
intensity (default from `sfx.synthesize`, low and high from `config.SfxParams`),
and the `words` of each setting (the field descriptions of `config.SfxParams`). Pitch +12 doubles
`centroid_hz` roughly; intensity 1 is 3 dB louder unless the -9 dBFS peak
ceiling holds it. `instruments.json`: per instrument the call made (`call`): a
drum `make(defaults, 0.5 s)`, a note A3 (220 Hz) held 0.5 s plus its `ring`
(a seeded one, the orchestral notes, with the seed text `studio:1:fixture`; the
Pascal side's other seeds are `studio:2:fixture` and `studio:3:fixture`), a
pad the wave table of A3 C4 E4 with sub A2 from `render._pad_layers`.

## effects.json and render.json (S5)

`effects.json`: the routines named in each block's `routine`, on the formula
inputs above; values stored to 12 significant digits, so the tolerances are
absolute 1e-12 (relative 1e-11 for the curves, 2e-12 of the input's peak for
the swept filter; its case `lowpass_ratio_4`, 800 to 3200 Hz, checks the copy
count at an exact power of two). The reverb draws noise (`numpy.random`): it is checked by
properties (predelay, decay, seed, loop) in the Pascal test, not here.

`render.json`: `render_check` is the score in the file (`score`; pluck, fm_pluck,
piano with an echo, a high-pass ramp and ducking that follows the bell, bell, sub
with a gate, synth_bass changing to analog_bass in section b, soft_lead with a
swept low-pass and width; no drums, pads or reverb, which draw noise) rendered by
`render.render_music_score`: `samples`, `warnings`, `measures` (as
instruments.json, compared by `exact_rule`), every 401st sample (`every_samples`)
and two windows of 192 samples. `loop_check` is a 2-bar loop (echoes and a note
over the loop's end, a volume ramp, a swept low-pass, ducking under the beat)
with every 401st sample and its first and last 192. The Pascal check: the kept
samples within 1e-7 of the render's peak. `--reuse-pieces` rewrites these two
and keeps `pieces` (their renders take about 25 minutes).
`pieces`: per template and per example (dusk_city, first_light, and
orchestra_test, which uses orchestral instruments) the original's `samples`,
`loudness`, `peak` and `warnings`. Their sounds draw noise, so the Pascal
check, for the pieces rendered whole: a loop's length equal and its seam under 1
(`check.py` `_seam`), a one-shot's length within 0.05 s, the peak within 2 dB of
the original's and under -1 dBFS (the studio check's true-peak ceiling); for
all, warnings equal (the original's program name read as `Synth`).

## Left out

- The random generator: the port uses its own (owner's decision).
- Examples quoted in sentences and words: the port quotes them in JSON
  (`"tempo": 112`, `{"from": 800, "to": 3200}`, `` `"stroke": "roll"` ``), the
  original in YAML. `TestInstrumentTable` writes the port's JSON examples back
  in the original's form from a fixed list of pairs (`OriginalExamples`)
  before it compares, so the rest of every word still has to be equal; the
  pinned sentences in `TestRefusedScores` / `TestRefusedScoreTexts` are the
  port's. Also the port's own: a slash chord without its third says "3rd"
  (the original "3th"), the note-name-without-progression sentence says to
  give one chord, and `[drawbars=...]` in a mark is read as nine digits (the
  original refused it).
- Refusal sentences: otherwise the port's are the original's. The "did you mean" matching is
  difflib's ratio without its autojunk rule (which only acts on names of 200 or
  more characters).
- Rendered pieces: S5 and S7 check those by properties and by ear.
