# The Synth score format (JSON)

This is the complete reference of the score files that the command-line
program `Synth` (examples/Synth) and the web UI's Synth Music screen read. It is
written for AI agents that write scores. Every rule here was read from the
Pascal code that reads and plays a score:

| Unit | What it does |
| --- | --- |
| `neural/neuralsynthscore.pas` | **the reader** (`SynthReadScore`, `SynthLoadScore`): reads the JSON text and checks every key, range and name |
| `neural/neuralsynthpatterns.pas` | reads the step patterns (`steps`, a gate's `steps`, `accent`) |
| `neural/neuralsynththeory.pas` | reads keys, chord symbols, Roman numerals and note names |
| `neural/neuralsynthevents.pas` | turns steps and chords into notes and hits |
| `neural/neuralsynthmidi.pas` | writes the notes and hits as a standard MIDI file (`SynthScoreMidi`), without the effects, pan and moving volumes |
| `neural/neuralsynthrender.pas` | **the renderer** (`SynthRenderScore`): plays the notes, the effects, the master filter and the loudness target |

A score is one JSON object. JSON has no comments, so this file holds what the
comments of the original YAML templates taught. The templates
(`examples/Synth/templates/<name>.json`) are finished pieces in this format:
start from one, change one thing at a time, and check each change.

`Synth instruments` prints every instrument with its settings, their
defaults, ranges and named choices; `Synth instruments NAME` prints one
instrument. `Synth effects` prints the effects of section 9 with their fields.
This file does not repeat the 44 instruments' settings. `Synth templates`
lists the templates; `Synth template NAME` prints one score.
`Synth render SCORE.json` checks a score and writes it as a WAV file; with
`--json` the program answers `{"ok": false, "problems": [{"place", "sentence"}]}`
for a refused score (section 11).

Contents:
[1. A minimal score](#1-a-minimal-score) ·
[2. Top-level keys](#2-top-level-keys) ·
[3. Sections](#3-sections) ·
[4. Progression](#4-progression) ·
[5. Tracks and part keys](#5-tracks-and-part-keys) ·
[6. The step language](#6-the-step-language) ·
[7. Settings](#7-settings) ·
[8. Curves](#8-curves) ·
[9. Effects](#9-effects) ·
[10. Playing: loop, one-shot, limits, seed, loudness](#10-playing-loop-one-shot-limits-seed-loudness) ·
[11. How problems are reported](#11-how-problems-are-reported) ·
[12. Differences from the original](#12-differences-from-the-original) ·
[13. Writing a good loop](#13-writing-a-good-loop)

Words used in this file:

- **step**: one symbol of a step pattern; a bar of a pattern is split into
  equal steps.
- **part**: what one track plays in one section (its steps, settings and
  effects there).
- **changes**: the object a track gives for one section under its own
  `sections` key; it changes the track's part in that section.
- **mark**: text in square brackets inside a track's steps (`[p]`,
  `[stroke=pizzicato]`).
- Two keys are named `sections`: the top-level list of sections (section 3)
  and a track's object of changes (section 5). This file always says which.
- Two things are called accent: the track key `accent` (groups such as
  `"3+3+2"`) and an accented step (`X`, `!`). This file writes "the `accent`
  key" for the first.
- Two things are called a range: the low-high range of a number (every
  setting and effect field has one; the reader refuses a value outside it)
  and an instrument's **written range** of notes (the renderer warns about
  notes outside it and still plays them).

## 1. A minimal score

```json
{
  "key": "A minor",
  "tempo": 100,
  "bars": 8,
  "progression": "i VI III VII",
  "tracks": {
    "kick": {"instrument": "kick", "steps": "x... x... x... x..."},
    "bass": {"instrument": "synth_bass", "steps": "1..1 ..1. 1..1 ..8."},
    "pad": {"instrument": "pad", "play": "chords", "volume": -4}
  }
}
```

The reader accepts this score: 8 bars of 4/4 at 100 quarter notes per minute,
19.2 s, played as a seamless loop.

| Line | What it does |
| --- | --- |
| `"key": "A minor"` | the key; the Roman numerals of the progression are read in it |
| `"tempo": 100` | quarter notes per minute |
| `"bars": 8` | the length: one section named `main`, 8 bars |
| `"progression": "i VI III VII"` | the chords Am F C G, one per bar (`chord_bars` 1), repeated to fill the 8 bars |
| `kick` | a drum: `x` is a hit, `.` a rest; 16 steps per bar are sixteenth notes |
| `bass` | a note instrument: `1` the root of the chord sounding at that step, `8` the root an octave up, in the instrument's default octave (2) |
| `pad` | a pad that holds each chord for its length (`"play": "chords"`), 4 dB under its normal level |

`time` (4/4), `seed` (1), `loop` (true) and `master` take their defaults.

## 2. Top-level keys

Any other key is a problem ("unknown key", with the nearest known name).

| Key | Form | Default | Range or values | Required |
| --- | --- | --- | --- | --- |
| `version` | number | - | must equal 1 (`1` or `1.0`); `true` is refused | no |
| `title` | text | `""` | free text; an array or object is refused | no |
| `description` | text | `""` | free text; an array or object is refused | no |
| `key` | text | - | see "Keys" below | **yes** |
| `tempo` | number | - | 40 to 240 quarter notes per minute | **yes** |
| `time` | text | `"4/4"` | `"N/D"`: N 1 to 16 beats, D 2, 4 or 8 (`"3/4"`, `"6/8"`, `"12/8"`) | no |
| `seed` | whole number | 1 | 0 to 2147483647 | no |
| `loop` | `true` / `false` | `true` | true: a seamless loop; false: one pass with an ending | no |
| `bars` | whole number | - | 1 to 512: the whole piece as one section named `main` | one of `bars` and `sections` |
| `sections` | array | - | see section 3 | one of `bars` and `sections` |
| `progression` | text or array | none | see section 4 | when a pitched track plays (section 4) |
| `chord_bars` | number | 1 | 0.125 to 64 bars per chord, a whole number of beats | no |
| `tracks` | object | - | at least one track; see section 5 | **yes** |
| `master` | object | - | `lowpass` 1000 to 16000 Hz (default 4500), `highpass` 10 to 200 Hz (default 32); no other key | no |

Rules the reader applies:

- `bars` and `sections` together are a problem: "give either bars or
  sections (the sections' bars add up to the length), not both".
- The tempo is quarter notes per minute in every time signature. In `"6/8"` a
  bar is 3 quarter notes long. The reader makes a beat
  `trunc(48000 * 60 / tempo)` samples, rounded down to a multiple of 4 (a
  sixteenth is a whole number of samples), so the tempo played can differ
  from the written one by a tiny amount (`tempo: 136` plays a 56.469 s piece
  of 32 bars).
- `chord_bars` times the beats per bar must be a whole number: `0.3` in 4/4 is
  refused ("0.3 bars is not a whole number of beats in 4/4"). The reader
  checks `chord_bars` only where a progression is read.

### Keys

A key is a note name and a mode: `"A minor"`, `"Am"`, `"F# major"`, `"Bb"`
(a bare note is major), `"D dorian"`, `"E-minor"` (a `-` reads as a space).

- Tonic: a capital letter `A`-`G` with an optional `#` or `b`.
- Modes: `major`, `minor`, `dorian`, `phrygian`, `lydian`, `mixolydian`;
  also `maj`, `ionian` (major), `min`, `aeolian` (minor), and `m` written
  right after the tonic (`"Em"`). The mode word may be in any case.
- A section can have its own `key` (section 3): a real modulation.

## 3. Sections

The top-level `sections` is an array of objects. Each object takes only these
keys:

| Key | Form | Default | Range or rule | Required |
| --- | --- | --- | --- | --- |
| `name` | text | - | `[a-z][a-z0-9_]*`, unique in the score | **yes** |
| `bars` | whole number | - | 1 to 512 | **yes** |
| `key` | text | the score's `key` | as "Keys" above | no |
| `progression` | text or array | the score's `progression` | section 4 | no |
| `chord_bars` | number | the score's `chord_bars`, else 1 | 0.125 to 64 | no |

- The sections play in array order; their bars add up to the piece.
- The piece is at most 512 bars and at most 600 s
  (`csSynthMaxBars`, `csSynthMaxSeconds`).
- A score with `bars` has one section named `main`. A track can name it
  (`"rest": ["main"]`, `"sections": {"main": {...}}`), and so can a range of
  bars (section 10).
- Names that tell the shape help the person who listens: `intro`, `build`,
  `lift`, `outro` (the original's checker judged sections named `build` and
  `lift` by their names; this program has no such check).

```json
"sections": [
  {"name": "intro", "bars": 4},
  {"name": "build", "bars": 8},
  {"name": "lift", "bars": 8, "progression": "VI VII i i"},
  {"name": "outro", "bars": 4}
]
```

## 4. Progression

A progression is the list of chords of a section. Each chord lasts
`chord_bars` bars. The reader repeats the list from the section's start until
the section is full; every section starts again at the list's first chord.
The last chord is cut where the section ends.

A section with its own `progression` uses it; any other section uses the
score's. When a section has no chords and a track that is not a drum plays
in it, the reader refuses the score:
"progression: missing: tracks bass are not drums, and a track that is not a
drum needs chords, even one that plays note names only; give a progression
(e.g. "progression": "i VI III VII", or one chord such as "progression":
"Am" for a track of note names) for the score or for sections main". This
holds for a track of note names only, too (the original's rule): give such a
score one chord. A score of drums only needs no progression.

`"progression": null` is refused as no chords.

### Two forms

1. **Text**: chord symbols separated by spaces, `|` or `,`:
   `"i VI III VII"`, `"Am F C G"`, `"i VI | III VII"`.
2. **Array**: each element is a chord symbol (text) or an object with these
   keys only:

   | Key | Form | What it does |
   | --- | --- | --- |
   | `chord` | text, required | the chord symbol |
   | `notes` | array of note names (`"D3"`) or MIDI numbers 0-127 | the exact notes that `*`, `"play": "chords"` and the voicing notes `v1`-`v9` play for this chord (sorted low to high; the track's `octave` does not move them, `transpose` does) |
   | `bass` | one note name or MIDI number | the note that `x` plays on a pitched track and the pad's `sub` plays |

   ```json
   "progression": [
     {"chord": "Gm(add9)", "notes": ["G2", "D3", "A3", "Bb3", "D4"], "bass": "G2"},
     "Ebmaj7",
     "IV"
   ]
   ```

   A MIDI number must be written as a JSON integer (`57`); `57.0` is read as
   the text `"57.0"` and refused as no note. Written `notes` belong to one
   key: when you change the score's key, replace them with Roman numerals.

### Roman numerals

A numeral names a degree of the key's scale (section's key, else the
score's): `I` `II` `III` `IV` `V` `VI` `VII`.

- Upper case is a major triad on that degree, lower case (`i`, `vi`) a minor
  triad. `VIm` is refused: "a Roman numeral shows minor by lower case (vi,
  not VIm)".
- A leading `b` or `#` moves the root a semitone: `bVII`, `bVI`, `#iv`.
- A chord suffix follows (table below): `V7`, `iv7`, `V7sus4`, `vii°`,
  `iiø7`, `IVmaj7`.
- After `/`: a bass note name (`V/B`), or `/3`, `/5`, `/7` for the chord's own
  third, fifth or seventh in the bass (`V7/3`). A chord without that tone is
  refused: "the chord has no 7th to put in the bass".

### Chord names

A root `A`-`G` with an optional `#` or `b`, then a suffix: `Am`, `F`,
`Cmaj7`, `G7sus4`, `Dm(add9)`, `Bdim`, `F#m7b5`, and after `/` a bass note:
`C/E`, `Am/G`. Parentheses, commas and spaces inside a suffix are ignored by
the chord reader; in the text form of a progression, a space or a comma
separates chords, so write `Dm(add9)`, not `Dm(add 9)`.

Suffix words (the reader tries the longer ones first, and they can follow
each other: `m7b5`, `7sus4`, `maj9#11`):

| Suffix | Chord tones |
| --- | --- |
| (none) | major triad |
| `m`, `min` | minor third (only right after the root) |
| `5` | root and fifth (no third) |
| `dim`, `°` | minor third, diminished fifth |
| `dim7`, `°7` | diminished seventh chord |
| `ø`, `ø7` | half-diminished seventh |
| `aug`, `+`, `#5` | augmented fifth |
| `b5` | diminished fifth |
| `7` | minor seventh (on a `dim` chord: diminished seventh) |
| `maj7`, `M7`, `Δ` | major seventh |
| `maj` | nothing (major) |
| `9`, `11`, `13` | minor seventh (unless one is given) plus the ninth; `11` adds the eleventh, `13` the thirteenth |
| `maj9`, `maj11`, `maj13` | major seventh plus the ninth (and the eleventh or thirteenth) |
| `6` | the sixth |
| `69`, `6/9` | the sixth and the ninth |
| `sus2` | second instead of the third |
| `sus4`, `sus` | fourth instead of the third |
| `add9`, `add2` | the ninth |
| `add11`, `add4` | the eleventh |
| `add13`, `add6` | the thirteenth |
| `add#11`, `#11` | the sharp eleventh |
| `b9`, `#9`, `b13` | those tones |
| `no3`, `no5` | the third or the fifth left out |

### Note names and MIDI numbers

A note name is a capital letter `A`-`G`, an optional `#` or `b`, and one
octave digit 0-9: `A4`, `C#5`, `Bb3`. `C4` is middle C (MIDI 60), `A4` is MIDI
69 (440 Hz). MIDI number = 12 x (octave + 1) + pitch class. Lower-case
letters are refused.

## 5. Tracks and part keys

`tracks` is an object: track name -> track. A track name is
`[a-z][a-z0-9_]*` (`bass`, `lead_2`). The order of the keys is the order in
which the renderer plays and sums the tracks.

### Track keys

| Key | Form | What it does |
| --- | --- | --- |
| `instrument` | text, **required** | one of the 44 instruments (`Synth instruments`) |
| `play` | `"chords"` | the track holds each chord of the progression for its length (pads only). `null` is the same as leaving it out; any other value is refused |
| `rest` | a section name or an array of them | the sections where the track is silent |
| `only` | a section name or an array of them | the sections where the track plays (silent in all others) |
| `sections` | object: section name -> changes | the track's changes for that section (below) |
| part keys | see below | what the track plays in every section it plays in |

- A track needs `steps` or `"play": "chords"` for every section it plays in, not
  both. Without either the reader says "no steps for section 'intro': give
  steps (e.g. "steps": "x... x... x... x..."), "play": "chords" (pads), or
  "rest": ["intro"]".
- `rest` and `only` together are a problem.
- Changes for a section the track rests in are a problem ("the track rests in
  this section (rest / only), so these changes never play"). The text
  `"rest"` as changes is refused with a hint to use `rest`.

### Part keys

The same keys stand at the track's level and in its changes.

| Key | Form | Default | Range | What it does |
| --- | --- | --- | --- | --- |
| `steps` | text, or array of texts | - | section 6 | the rhythm and notes. An array is joined with a bar line (`\|`) between its elements: each element holds one or more whole bars |
| `accent` | text `"3+3+2"`, or an integer | none | groups of 1 or more steps | the first step of each group is accented (x 1.5) unless the step is marked `X`, `o`, `!` or `?`. The groups must fill every bar of the steps a whole number of times |
| `octave` | whole number | the instrument's own | 0 to 8 | where degrees, `x`, `*` and voicing notes sit. A drum refuses it ("kick has no pitch") |
| `transpose` | whole number | 0 | -36 to 36 | semitones added to every pitch, note names and written chord notes included. A drum refuses it |
| `settings` | object | the instrument's defaults | each setting's own | section 7 |
| `volume` | number or curve | 0 | -60 to 24 dB | the track's level against the instrument's normal level |
| `pan` | number | 0 | -1 (left) to 1 (right) | where the track sits |
| `spread` | number | 0 | 0 to 1 | even steps of a bar this far left of `pan`, odd steps as far right (hats, ostinatos) |
| `width`, `lowpass`, `highpass`, `duck`, `gate`, `echo`, `reverb` | | off | section 9 | the effects on the track's sound |

`pan` and `spread` are plain numbers, not curves.

### Changes for a section

A track's `sections` object maps a section name to changes. The changes take
`instrument` and the part keys. They start from the track's own part, so a
key not written keeps the track's value: the steps, the effects, the octave
and the settings.

```json
"pad": {
  "instrument": "pad", "play": "chords",
  "settings": {"tone": 1800, "air": 0.3},
  "sections": {"lift": {"settings": {"tone": 3200, "air": 0.5}, "volume": 1}}
}
```

- A changed `settings` object changes only the settings it names.
- `instrument` in the changes plays another instrument in that section. The
  new instrument must read the same steps: a drum track can change only to a
  drum, a note track only to a note or pad instrument, a `"play": "chords"` track
  only to a pad. The settings then start from the new instrument's defaults
  (the track's settings do not carry over); the octave stays the track's
  unless the changes give `octave`.
- An effect given in the changes replaces the track's; an off value
  (section 9) switches it off in that section.
- A `volume` in the changes replaces the track's volume there.

## 6. The step language

`steps` is a pattern of bars. The reader splits it into bars at `|`; each bar
is split into equal steps, one per symbol. Whitespace (also the no-break
space and the other Unicode spaces) only separates symbols: `"x... x..."`
and `"x...x..."` are the same 8 steps. Bars may have different step counts.

The pattern repeats: bar k of a section plays bar k modulo the pattern's bar
count, from the section's start. A pattern longer than the section is cut at
the section's end.

In 4/4, 16 steps in a bar are sixteenth notes, 8 are eighths, 12 are eighth
triplets, 1 is a whole bar.

### Symbols

| Symbol | Kind | On a drum | On a note or pad instrument |
| --- | --- | --- | --- |
| `x` | hit | a hit | the chord's bass note (the written `bass`, else the chord's bass in the track's octave) |
| `X` | accented hit | a hit x 1.5 | as `x`, x 1.5 |
| `o` | soft hit | a hit x 0.5 | as `x`, x 0.5 |
| `.` | rest | silence | silence |
| `-` | hold | the hit before goes on (a `riser` or `static` sounds for its held steps) | the note before goes on |
| `*` | chord | refused | the chord, voiced (below) |
| `1`-`9` | degree | refused | one note of the chord by degree, in the track's octave |
| `v1`-`v9` | voicing note | refused | one note of the chord's voicing, `v1` the lowest |
| `A4`, `C#5`, `Bb3` | note | refused | that note (the track's `octave` does not move it; `transpose` does) |

Modifiers written right after a symbol:

| Modifier | After | What it does |
| --- | --- | --- |
| `!` | `x X o *`, degrees, voicing notes, notes | accented: x 1.5 |
| `?` | the same | soft: x 0.5 |
| `'` (one or more) | `x X o`, degrees, voicing notes | an octave up per `'` |
| `,` (one or more) | `x X o`, degrees, voicing notes | an octave down per `,` |

Octave marks come before `!` or `?`: `3'!`. A hit with an octave mark (`x'`)
names a pitch, so a drum refuses it. Notes take no octave marks: write
another octave digit. `.!`, `-?`, `*'` are refused.

### Pitches in detail

- **Degrees** count from the chord's root: `1` the root, `3` the third, `5`
  the fifth, `7` the seventh, `8` the root an octave up, `9` the ninth. A
  degree the chord has plays the chord's own tone (on a minor chord `3` is the
  minor third; on a sus4 chord `3` is the fourth). A degree the chord lacks
  plays the tone of the key's scale. A degree follows each chord, so a figure
  of degrees fits every chord of the progression.
- **`*`** plays the whole chord. The first chord of a track is in close
  position with its root lowest, in the track's octave. Each later chord is
  the inversion whose mean pitch is nearest the previous chord's (voice
  leading). A chord with written `notes` plays those notes exactly.
- **Voicing notes** `v1`-`v9` pick from the notes `*` would play for the
  chord sounding there, sorted low to high. Past the chord's last note they go
  on an octave up (`v4` on a triad is `v1` an octave up).
- **The chord at a step** is the chord sounding when the step starts. A note
  held over a chord change keeps its pitch.
- **Notes outside 20 Hz to 12 kHz** are left out (the renderer warns, section
  11).
- **A chord or stack of N notes** is played at 1/sqrt(N) per note.

### Joining notes into one step: `+`

`+` joins notes, degrees and voicing notes into one step: `1+5`, `v2+v3+v4`,
`C4+E4+G4`, `D2+A2`. It does not join `x`, `X`, `o`, `*`, `.` or `-`. A `!`
or `?` on any part sets the stack's level.

### Holds

- `-` makes the sounding note or hit one step longer, also across `|`.
- `-` after `.` is refused: "a rest cannot be held (write '.' again)".
- A track's steps may start with `-`: the note sounding when the section
  starts goes on (a pad chord or a `static` swell carried from the build into
  the lift). The track must then play in the section just before; for the
  first section of a loop, in the last section. Otherwise the reader says
  "starts with '-' in section 'lift' (holding on the note the track plays
  when it starts), but the track rests in 'build' just before: start with a
  note or x", or, for the first section of a one-shot, that a hold needs a
  note before it.
- A gate's pattern may not start with `-`.

### Marks: dynamics and settings

A mark is text in square brackets before a step: `[p]`, `[ff <]`,
`[stroke=pizzicato]`, `[f spiccato]`. Items in one mark are separated by
spaces. A mark holds no brackets. Only a track's `steps` take marks; a gate's
pattern refuses them. A mark cannot stand after `+` (inside a stack): write it
before the stack's first note.

**Dynamics** set the level from that step on (in dB against an unmarked
note, which is `mf`):

| Mark | dB |
| --- | --- |
| `ppp` | -20 |
| `pp` | -15 |
| `p` | -10 |
| `mp` | -5 |
| `mf` | 0 |
| `f` | +4 |
| `ff` | +7 |
| `fff` | +10 |
| a signed number: `-6`, `+3`, `-4.5` | that many dB, -40 to +12. The sign is required: `[6]` is refused |

- **Hairpins**: `<` (grows) or `>` (falls), alone or after a level: `[p <]`,
  `[p<]`, `[<]`, `[f >]`. The level moves from the step where the hairpin
  opens to the next dynamic, which says where it arrives. That dynamic must
  stand on a later step and go the hairpin's way: `[ff <] ... [p]` is refused.
  The arriving mark may stand at the very end of the steps:
  `"[p <] A3 - - - - - - - [f]"`. A hairpin without an arriving dynamic is
  refused ("the hairpin '<' has no end ...").
- **`fp`-like marks**: a loud level followed by a soft one, the loud one
  from `fff ff f mf`, the soft one from `ppp pp p mp`: `fp`, `ffp`, `mfpp`.
  The note starts at the loud level, holds it 0.07 s and falls to the soft
  level over 0.18 s; the soft level stays in force. `[fp <] D4 - - - [ff]` is
  a swell from nothing.
- **`sfz`**: that one note starts 7 dB over the level in force. Not under an
  open hairpin (write the level the hairpin reaches first: `[f sfz]`).
- `fp` and `sfz` shape the start of a note: they must stand before a note or
  hit, not before `-`, `.` or the end.
- A dynamic belongs to the pattern: when the pattern repeats, its first steps
  are `mf` again unless a mark stands there.
- The renderer changes the tone with the level on the instruments that
  respond to dynamics (brass, strings, choir, the orchestral percussion: a
  louder note is brighter or harder). On the other instruments a dynamic
  changes only the level. A note shorter than 0.25 s takes the level at its
  start; a longer one follows the level when it moves by 1 dB or more inside
  it.

**Settings in a mark** change one setting of the track's instrument from that
step on, until another mark changes it or `[default]` returns every setting to
the part's own:

- `[name=value]`: `[decay=0.3]`, `[stroke=pizzicato]`, `[glide=0.25]`. The
  value is a number in the setting's range, or a choice name for a setting
  with named choices. No spaces inside the value.
- `[choice]`: a choice name alone, when exactly one setting of the instrument
  has it: `[pizzicato]`, `[spiccato]`, `[roll]`, `[la]`. A name two settings
  share is refused with the two names: the choir's `[aah]` is in `vowel` and
  `morph`, so write `[vowel=aah]`.
- `[default]`: back to the part's settings.
- A setting name without a value (`[decay]`) is refused with the hint
  `[decay=...]`.
- Like dynamics, the state starts again with the part's settings each time
  the pattern repeats.

```json
"steps": "[pizzicato mf] D3 . . A2 . . D3 . | [sustain <] A2 - - - - - - - [f]"
```

### Slurs: `( ... )`

Notes in parentheses form one slur: the renderer attacks only the first; the
others follow without a new attack, the pitch gliding over `glide` seconds
(0.06 s when the instrument has no `glide` setting).

```json
"steps": "[mp <] (A4 - - D5 F5 - E5 - | [glide=0.25] D5 - - - - - [mf >] - -) [p]"
```

- A slur holds two or more notes and holds; no rests, no `*`, no stacks.
- A slur cannot open inside another slur; it must be closed in the same
  `steps`.
- Inside a slur a mark may change only `glide` (and on the choir `syllable`
  and `vowel`); dynamics are allowed. Any other setting refuses: "a mark
  changes a setting inside a slur: the slurred notes are one note, so only
  glide may change there; close the slur before the mark".
- A mark just before `)` is refused: write it after the `)`.
- Instruments that slur: `soft_lead`, `trumpet`, `horn`, `low_brass`,
  `choir`, and `violins`, `violas`, `cellos`, `double_basses` with `stroke`
  `sustain` or `tremolo`. Any other instrument refuses a slur.

### The `accent` key

`"accent": "3+3+2"` accents the first step of each group: steps 1, 4 and 7 of
every 8. The groups' total must divide every bar's step count: `"3+3+2"`
fits 8 or 16 steps, not 12. An integer is read as its digits (`"accent": 4`
is `"4"`: every fourth step). Spaces are ignored; each group is at most 9
digits. A step marked `X`, `o`, `!` or `?` keeps its own level.

### Examples

| Steps | What plays |
| --- | --- |
| `"x... x... x... x..."` | four on the floor (16 steps) |
| `"....x.......x..."` | beats 2 and 4 |
| `"ooXo ooXo ooXo ooXo"` | sixteenth hats, the off-beat eighth louder |
| `".x.x.x.x"` | off-beat eighths |
| `"1..1 ..1. 1..1 ..8."` | a syncopated bass on the chord's root |
| `"1358 5315 1358 5318"` | an arpeggio by degrees |
| `". v2+v3+v4 . v2+v3+v4"` | the "pah" of an oom-pah |
| `"* - - - - - - ."` | a chord held 7 of 8 steps |
| `"x \| - \| - \| -"` | one hit held four bars (a `static` bed) |
| `". \| . \| . \| . \| . \| . \| x \| -"` | a `riser` over the last two of 8 bars |
| `"E5 - - - G5 - . . \| C6 - - - B5 - . ."` | a melody of note names |

(In the table `\|` is `|`.)

## 7. Settings

`settings` is an object: setting name -> value. Each instrument has its own
settings; `Synth instruments NAME` lists them with default, range, words and
choices. The reader refuses an unknown name with the nearest known one and
the instrument's list.

A value takes one of these forms:

- **A number** in the setting's range: `{"tone": 1500, "decay": 0.3}`.
- **A choice name**, written as text, for a setting with named choices:
  `{"stroke": "spiccato"}`, `{"registration": "principal"}`,
  `{"vowel": "ooh"}`. The position of the choice as a whole number is
  accepted too (`"stroke": 1`).
- **The organ's `drawbars`**: nine digits 0-8 in quotes, spaces allowed:
  `{"drawbars": "86 8400 000"}`. `"0"` or `0` means the registration's own
  bars. A JSON integer is accepted only when its first digit is not 0
  (`888000000`). In a mark the digits are written as they stand, without
  quotes or spaces: `[drawbars=888000000]`, `[drawbars=008400000]`.
- **The choir's `soloist`**: `true` / `false`, the text `"yes"` / `"no"`,
  `"on"` / `"off"`, `"true"` / `"false"` (any case), or 1 / 0.

What the settings are for, in general (the instrument words say more):
`tone` is a low-pass in Hz (lower is darker), `decay` how fast a hit or note
dies, `ring` the seconds a note sounds on after its held steps, `attack` the
seconds a note takes to reach its level, `brightness` the playing force on the
orchestral instruments (the level stays), `players` and `singers` a section
instead of one player, `stroke` how a string or drum is played, `glide` the
slide time inside a slur, `touch` (brass, strings, orchestral percussion,
choir) how much `X`,
`o`, `!`, `?` and the `accent` key change the tone as well as the level (0 by
default: the level only).

### Instruments by kind and family

There are three kinds. A **drum** plays hits (its pitch, if any, is a
setting); its steps are `x X o . -` only. A **note** instrument plays the
pitched symbols. A **pad** plays chords held with `"play": "chords"`, or notes and
chords in steps.

| Kind | Family | Instruments |
| --- | --- | --- |
| drum | drums | `kick`, `clap`, `hat`, `open_hat`, `gated_snare`, `snap`, `tick`, `boom` |
| drum | noises | `riser`, `pulsar`, `static` |
| drum | percussion (orchestral) | `taiko`, `bass_drum`, `frame_drum`, `snare_drum`, `cymbal`, `tam_tam` |
| note | basses | `synth_bass` (octave 2), `analog_bass` (2), `sub` (1) |
| note | plucks and keys | `pluck` (4), `fm_pluck` (4), `square_pluck` (5), `pizzicato` (4), `music_box` (5), `woodblock` (5), `bell` (5), `piano` (4) |
| note | leads | `soft_lead` (5) |
| note | brass | `trumpet` (4, written range E3-C6), `horn` (3, B1-F5), `low_brass` (2, E1-F4) |
| note | organ | `organ` (3, C1-C7) |
| note | strings | `violins` (4, G3-C7), `violas` (3, C3-E6), `cellos` (2, C2-A5), `double_basses` (1, C1-G4) |
| note | percussion (orchestral) | `timpani` (2, D2-A3), `toms` (2, G1-C5): write them with note names |
| note | choir | `choir` (3, E2-C6) |
| pad | pads | `pad` (3), `supersaw` (3), `saw_pad` (3), `glass` (5) |

The number after a note or pad instrument is its default octave. The
orchestral instruments (brass, organ, strings, orchestral percussion, choir)
have a written range: the renderer plays notes outside it and warns
(section 11).

## 8. Curves

`volume`, `width`, `lowpass` and `highpass` take a curve: a value that moves
along a section. Three forms:

| Form | Example | Meaning |
| --- | --- | --- |
| a number | `-4` | constant over the section |
| `{"from": a, "to": b}` | `{"from": -18, "to": 0}` | a straight ramp from the section's start to its end; both keys required, no others |
| an array of `[bar, value]` points | `[[0, 800], [8, 3200]]` | bars from the section's start (0 to 512, not going back; a fraction is allowed: `[2.99, -60]`); the value is held before the first point and after the last |

- Between points the renderer moves the value in a straight line; a filter
  cutoff moves in a straight line in octaves (log frequency).
- Each value must be in the key's range (`volume` -60 to 24 dB, `width` 0 to
  2, `lowpass` 40 to 16000 Hz, `highpass` 20 to 8000 Hz).
- A curve written at the track's level applies in every section from that
  section's own start: a ramp at track level ramps again in each section.
  Give section-long shapes in the changes of that section.
- The renderer smooths every curve over 20 ms. Where the track rests, its
  curve takes the values of the neighbouring sections.

## 9. Effects

The effects are part keys: they stand at the track's level and in a section's
changes. `Synth effects` prints them with their fields.

| Key | Forms | Fields: default, range |
| --- | --- | --- |
| `volume` | number or curve (dB) | 0; -60 to 24. The track's level against the instrument's normal level |
| `pan` | number | 0; -1 (left) to 1 (right) |
| `spread` | number | 0; 0 to 1. Even steps this far left of `pan`, odd steps as far right |
| `width` | number or curve | 1; 0 to 2. Stereo width (mid/side): 0 mono, 1 as it is, 2 extra wide |
| `lowpass` | number or curve (Hz) | no default; 40 to 16000. A low-pass filter, 12 dB per octave; a curve is a filter sweep |
| `highpass` | number or curve (Hz) | no default; 20 to 8000. A high-pass filter, 12 dB per octave: thins the track |
| `duck` | object; text = `to`; `true` = duck under `kick` | `to`: `"kick"`, a track name or `"beat"` (every beat); `depth` 0.45, 0 to 1 (0 no dip, 1 to silence); `release` 0.15, 0.03 to 1 s (to swell back); `follow` `false` (true: each dip follows the hit's level, a soft `o` dips half as deep, an `X` 1.5 times) |
| `gate` | object; text = `steps` | `steps` **required**: a pattern of `x X o . -` (`x`, `X` open fully, `o` or `x?` open to 0.4, `-` stays open a step longer, `.` closed); `duty` 0.55, 0.1 to 1 (share of each step it stays open); `floor` 0.08, 0 to 1 (level between hits) |
| `echo` | object; `true` = all defaults; number = `delay` | `delay` 0.75, 0.05 to 4 beats (0.75 a dotted eighth); `feedback` 0.35, 0 to 0.9 (each echo against the one before); `repeats` 2, whole number 1 to 12; `pingpong` `true` (the echoes alternate sides) |
| `reverb` | object; `true` = all defaults; number = `mix` | `size` 1.8, 0.2 to 8 s (time to die away by 60 dB); `mix` 0.2, 0 to 1 (tail against the dry sound); `tone` 4000, 500 to 12000 Hz (low-pass of the tail: lower is darker); `predelay` 0.02, 0 to 0.2 s |

Examples:

```json
"duck": {"to": "kick", "depth": 0.5, "release": 0.15}
"duck": "beat"
"gate": {"steps": "X.xX .xX. X.xX .x-x", "duty": 0.55}
"gate": "x.x.x.x."
"echo": {"delay": 0.75, "feedback": 0.35, "repeats": 2}
"reverb": {"size": 2.5, "mix": 0.3}
"lowpass": [[0, 800], [8, 3200]]
```

- An object takes only the effect's fields. `follow` and `pingpong` take
  `true` or `false` only.
- `duck` dips the track at each hit of the target track in the same section:
  its notes and hits, or each chord of a `"play": "chords"` track. A track cannot
  duck under itself; an unknown target is refused with the track names.
- The `gate` pattern repeats like steps and follows the bars of the section.
  A pitched symbol, a mark or a slur in it is refused.
- `echo` and `reverb` wrap round a loop's end (section 10).

### Off values

For `width`, `lowpass`, `highpass`, `duck`, `gate`, `echo` and `reverb`, at
the track's level and in a section's changes, `null`, `false`, `"none"` or
`"off"` switches the effect off. In a section's changes this switches off an
effect the track has (`"lowpass": "none"` opens the pad's filter in the
lift). `0` is not off (it is a number, checked against the range). For
`volume`, `pan`, `spread` and every other key, `null` is a problem.

## 10. Playing: loop, one-shot, limits, seed, loudness

**Loop** (`"loop": true`, the default). The renderer plays the piece round
its end: echoes, reverb tails and notes held past the last bar sound at the
start, and the filters run round the loop. The piece's length is exactly its
bars, and it repeats without a seam. A hold (`-`) at the start of the first
section continues the note playing at the end.

**One-shot** (`"loop": false`). The renderer plays one pass and keeps the
tails after the last bar for up to 8 s, cut where they fall silent (under
1/10000 of the peak), with a 5 ms fade-in and a 50 ms fade-out.

**A range of bars.** `Synth render SCORE.json --bars RANGE` plays part of a
score: a range like `33-48`, one bar like `33`, or a section's name (`lift`;
`main` in a score with `bars`). Bars count from 1. The renderer plays those bars as they sound
in the whole piece, with the sounds of the 8 s before them sounding in, as a
one-shot. A range outside the score is refused.

**Limits.** At most 512 bars and 600 s (`csSynthMaxBars`,
`csSynthMaxSeconds`); the score text at most 4194304 bytes
(`csSynthMaxScoreBytes`); arrays and objects nested at most 32 deep
(`csSynthMaxScoreDepth`; a score needs 7).

**Seed.** `seed` (default 1) seeds the parts of the sound the renderer draws
at random: the pads' waves, the reverb tails and the orchestral instruments'
players. The drum hits do not depend on it. `Synth render --seed N` replaces
the score's seed for one render. The same score and seed give the
same samples in this program, whatever the thread count. Another seed gives
another take of the same piece.

**Master.** After summing the tracks the renderer filters the piece with a
high-pass at `master.highpass` (default 32 Hz) and a gentle low-pass at
`master.lowpass` (default 4500 Hz), both 12 dB per octave. Raise
`master.lowpass` for a brighter piece.

**Loudness.** The renderer then sets the whole piece to -28 LUFS integrated
(`csSynthMusicLufs`). So the track levels are relative: raising every track
by 3 dB changes nothing; raising one track makes the others quieter in the
result. A silent piece keeps gain 1.

**Defaults are the original's beds' levels**: a `hat` is quiet against a
`kick` on purpose. A part that cannot be heard needs 4 to 8 dB more `volume`.

## 11. How problems are reported

The reader checks the whole score and reports every problem at once.
`Synth render my_score.json` prints them on the error output like this (with
`--json`: `"problems": [{"place": "tempo", "sentence": "300 is out of range
(40 to 240)"}, ...]`):

```
my_score.json: 3 problem(s) in the score:
  tempo: 300 is out of range (40 to 240)
  tracks.kick.instrument: unknown instrument 'kik'; did you mean 'kick'? (instruments: kick, clap, ...)
  tracks.bass.steps: unknown symbol 'a' at 8 in '1..1 ..a. -' (notes start with a capital letter: A4, not a4); use x X o . - * 1-9 (degrees), v1-v9 (voicing notes), notes like A4, + to play notes together, | between bars, [..] for marks (dynamics, settings) and ( ) for a slur
```

- Each problem is `place: sentence`. The place is the path of keys and array
  positions from the top: `tempo`, `sections[1].name`,
  `progression[2]`, `tracks.bass.steps`, `tracks.pad.sections.lift.volume`,
  `tracks.gate.lowpass[1]`, `tracks.a.steps [decay=9]` (a setting in a mark).
- A misspelt name gets the nearest known one: "; did you mean 'kick'?"
  (difflib's ratio, at least 0.6), and the list of the names allowed.
- Positions inside a text (`at 8`) count characters from 1.
- One steps text, accent or chord stops at its first problem; the other keys
  are still checked. A track whose `instrument` or track-level keys have a
  problem is left out of the later checks (such as a `duck` target).
- **Faults in the JSON itself** stop the reading at the first one, which is
  the only problem reported: `line 2, column 15: not valid JSON: expected a
  key in double quotes`. Columns count characters. The reader reads strict
  JSON: no comments, no trailing commas, no single quotes, no leading zeros
  (`07`), no `NaN`. A key written twice in one object is refused: `line 1,
  column 83: the key 'm' is written twice in one object; write each key once
  (keep the value you mean)`. A key is at most 255 bytes. The text must be
  UTF-8 (a byte order mark is skipped).
- An empty file, or `null`, is "score: the file is empty"; a value that is
  not an object is refused with the list of the top-level keys.

More sentences, as the reader builds them:

```
key: key 'A minr': unknown mode 'minr'; did you mean 'A minor'? (modes: major, minor, dorian, phrygian, lydian, mixolydian)
time: write the time signature like "4/4", "3/4" or "6/8" (beats 1-16 over 2, 4 or 8), got '5/3'
progression[1]: 'VIm': a Roman numeral shows minor by lower case (vi, not VIm)
tracks.hat.volme: unknown key; did you mean 'volume'? (allowed: instrument, play, rest, only, sections, steps, accent, octave, transpose, settings, volume, pan, spread, width, lowpass, highpass, duck, gate, echo, reverb)
tracks.hat.steps: hat has no pitch: use x, X, o, '.' and '-' (no degrees, voicing notes, notes, '*' or ' / , octave marks)
tracks.gate.lowpass[1]: the points' bars must not go back (2 after 4)
tracks.k.accent: groups 3+3+2 (8 steps) do not fill bar 1 of the steps (1 steps) a whole number of times
tracks.a.steps: [decy=1]: piano has no setting 'decy'; did you mean 'decay'? (its settings: decay, tone, ring)
tracks.b.steps: violins slurs bowed notes only: a slur needs stroke sustain or tremolo, not pizzicato
tracks.j.duck: no track 'nobody' (tracks: a, i, j; or beat: every beat)
bars: the piece lasts 800 s; at most 600 s
```

**Warnings while playing.** The renderer does not refuse these; it plays and
reports them:

- `tracks.NAME: N notes in section 'S' left out (LOW to HIGH, HZ-HZ Hz;
  Synth plays 20 Hz to 12 kHz): change the track's octave or transpose`.
- `tracks.NAME: N notes below|above the written range of INSTRUMENT (LOW to
  HIGH): the lowest|highest is NOTE in section 'S'; they are played, but the
  instrument is not made for them: change the notes, the octave, or the
  instrument`.

## 12. Differences from the original

The format is the one of schu-video-generator's YAML score files (commit
d809763), written as JSON; the templates are its beds converted to JSON
without their comments. The Pascal port differs here:

- **Random numbers**: the port has its own seeded generator. The same score
  and seed give the same samples in this program, not the original's samples.
- **JSON, not YAML**: strict JSON as above. A key written twice is refused.
  At most 4194304 bytes and 32 levels of nesting.
- **A float in a text place** (`key`, `time`, chord symbols, section and
  track names, `instrument`, `accent`, duck `to`, `rest` / `only`) is refused
  with the port's own sentence; an integer there is read as its digits, `true`
  / `false` as `True` / `False`, as the original's `str()` reads them.
- **`"progression": null`** is refused as no chords (the original accepted it
  and failed while playing).
- **`"version": true`** is refused (the original took it as 1).
- **A lone `\uD800`-style surrogate** in a JSON string becomes U+FFFD.
- **`[drawbars=...]` in a mark** is read as nine digits
  (`[drawbars=888000000]`); the original read it as a number and always
  refused it.
- **Sentences** quote their examples in JSON (`"tempo": 112`,
  `{"from": 800, "to": 3200}`); the original quoted them in YAML. A slash
  chord without its third says "no 3rd" (the original: "no 3th").

## 13. Writing a good loop

What the original's cookbook and template comments taught, for a piece that
plays under a voice:

- **Start from a template**, change one thing at a time, and let a person
  listen and choose. An agent cannot hear the result.
- **Leave room for the voice (300 Hz to 3 kHz).** Keep pads dark under
  narration (`"lowpass": 1200` to `2600`, or a low `tone`) and open them in
  the lift. Figures in octave 3 sit under the voice, in octave 5 (a `bell`,
  `glass`) above it; octave 4 is in it: keep such parts quiet or sparse.
  Melodies: long notes, one or two a bar.
- **Shape**: quiet intro, build, lift, settle. To build: open a filter
  (`"lowpass": [[0, 800], [8, 3200]]`), ramp a volume
  (`"volume": {"from": -3, "to": 0}`), bring parts in (`"rest": ["intro"]`,
  `"only": ["lift"]`), a `riser` in the last two bars. A lift is a few dB
  louder and clearly brighter: the pad's filter off (`"lowpass": "none"`), a
  part that plays only there, `"width": 1.4`.
- **Curves end where they start**: the settle's ramps land on the intro's
  values, so the loop's end runs into its start.
- **Harmony leads home**: end on a chord that wants the first one (`V` or
  `Vsus4` before `i`; `IV` or `V` before `I`).
- **Whole numbers**: a pad's `swell` (bars) should divide the piece's bars
  (12 for 24 bars) to keep a loop seamless.
- **Pumping**: `"duck": {"to": "kick", "depth": 0.5}` on a pad dips it at
  every kick; with `"follow": true` soft hits dip less.
- **Ostinatos**: degrees in sixteenths with `"accent": "3+3+2"` (momentum:
  `"1 5 8 1 5 v3 1 5 8 1 5 v3 8 5 1 5"` on `synth_bass` in octave 3).
- **Brass and strings**: hold notes with `-` and end them with `.`; a phrase
  breathes where it rests. Loud and soft are `brightness` and dynamics marks,
  not `volume`. Keep notes in the written range. The organ needs a reverb
  (`{"size": 4, "mix": 0.35}`) and an end to each chord (`"* - - - - - - ."`).
- **Strings**: a melody with `stroke: sustain` and `attack` 0.1-0.2; an
  ostinato with `stroke: spiccato` and the `accent` key; a tension bed of
  `stroke: tremolo` with a volume ramp. They sit about 8 dB under a `pad` at
  the same `volume`.
- **Expressive lines**: add dynamics, hairpins and slurs to a finished piece
  one track at a time; a crescendo as a hairpin opens the tone, a `volume`
  curve only turns the same sound up.
