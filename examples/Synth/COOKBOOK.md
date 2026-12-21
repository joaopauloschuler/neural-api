# Synth cookbook: six worked scores

Each score is a file in [cookbook/](cookbook/); each was rendered once with
`Synth render cookbook/NAME.json` (8 threads) and the line under it is what the
program answered. Copy one, change it (by hand or with `Synth edit`, the section before the
check's), render it again. The format is in
[SCORE-FORMAT.md](SCORE-FORMAT.md); `Synth instruments NAME` and
`Synth effects` give every setting and its range. Recipes 3 to 6 are written
after the "Genre recipes" and "Making it expressive" sketches of the
original's music cookbook (schu-video-generator, `docs/COOKBOOK-MUSIC.md`),
turned into JSON.

## 1. The smallest useful score: `beat.json`

```json
{
  "key": "A minor",
  "tempo": 100,
  "bars": 2,
  "progression": "i VI",
  "tracks": {
    "kick": {"instrument": "kick", "steps": "x... x... x... x..."},
    "bass": {"instrument": "sub", "steps": "1 . . . 1 . . . | 6 . . . 5 . . ."}
  }
}
```

- A drum (`kick`) reads `x` as a hit and `.` as a rest; 16 steps fill a 4/4
  bar, so each is a sixteenth note.
- A note instrument (`sub`) reads `1`..`9` as degrees of the chord sounding at
  that step; here 8 steps per bar, so each is an eighth note. `|` separates
  bars.
- `progression` is needed by every note track: `"i VI"` is A minor then F
  major, one chord per bar.

Rendered: `beat.wav`, 4.8 s, 2 channels, 48 kHz; loudness -28.0 LUFS, peak
-14.1 dBFS; made in 0.5 s.

## 2. Chords, an arpeggio and a bass: `pad.json`

```json
{
  "title": "Pad and arpeggio",
  "key": "D major",
  "tempo": 84,
  "bars": 8,
  "chord_bars": 2,
  "progression": "I vi IV V",
  "tracks": {
    "pad": {"instrument": "pad", "play": "chords", "settings": {"tone": 2000, "air": 0.3}, "volume": -2},
    "arp": {"instrument": "pluck", "octave": 4, "steps": "v1 v2 v3 v2 v1 v2 v3 v2", "volume": -4, "spread": 0.25},
    "bass": {"instrument": "sub", "steps": "1 - - - - - - - | 1 - - - 5 - - -"}
  }
}
```

- `"play": "chords"` holds each chord for its length: no steps to write.
- `v1 v2 v3` are the chord's own notes from the bottom (the voicing), so the
  arpeggio follows the chords by itself.
- `-` holds the note before it; `spread` puts even steps left, odd steps right.
- `chord_bars: 2` makes each chord last two bars.

Rendered: `pad.wav`, 22.9 s, 2 channels, 48 kHz; loudness -28.0 LUFS, peak
-16.4 dBFS; made in 3.0 s.

## 3. Sections and a lift: `documentary.json`

```json
{
  "title": "Field Notes",
  "key": "D dorian",
  "tempo": 84,
  "chord_bars": 2,
  "progression": "i IV i VII",
  "sections": [
    {"name": "open", "bars": 4},
    {"name": "body", "bars": 8},
    {"name": "lift", "bars": 4, "progression": "VII IV i i"}
  ],
  "tracks": {
    "pad": {"instrument": "pad", "play": "chords", "settings": {"tone": 1500, "air": 0.25}, "volume": -2,
            "sections": {"lift": {"settings": {"tone": 2400}, "volume": 0}}},
    "piano": {"instrument": "piano", "octave": 3, "volume": -6, "steps": "1 . 5 . 8 . . . | 3' . . . 5 . . ."},
    "bass": {"instrument": "sub", "steps": "x . . . . . . . | x . . . . . x .", "rest": ["open"]},
    "kick": {"instrument": "kick", "settings": {"decay": 0.25, "click": 0.02}, "volume": -6,
             "steps": "x... .... x... ....", "rest": ["open"]},
    "bell": {"instrument": "bell", "only": ["lift"], "volume": 2, "steps": "A5 - - - - - - - | F5 - - - E5 - - -"}
  }
}
```

- `sections` name parts of the piece; a section may bring its own
  progression.
- `rest` silences a track in the sections named; `only` plays it only there.
- A track's `sections` changes its settings or volume for one section: the
  pad opens up (brighter `tone`, louder) in the lift.
- `3'` is the third an octave up; `A5` is a written note.

Rendered: `documentary.wav`, 45.7 s, 2 channels, 48 kHz; loudness -28.0 LUFS,
peak -14.6 dBFS; made in 5.7 s.

## 4. Effects on tracks: `synthwave.json`

```json
{
  "title": "Overpass",
  "key": "A minor",
  "tempo": 96,
  "chord_bars": 2,
  "progression": "i VI III VII",
  "sections": [
    {"name": "cruise", "bars": 8},
    {"name": "lift", "bars": 8, "progression": "VI VII i i"}
  ],
  "tracks": {
    "pad": {"instrument": "saw_pad", "play": "chords", "volume": -1, "settings": {"tone": 1400},
            "sections": {"lift": {"settings": {"tone": 2200}, "volume": 1}}},
    "bass": {"instrument": "analog_bass", "steps": "1 1 1 1 1 1 1 1"},
    "kick": {"instrument": "kick", "steps": "x... .... x... ...."},
    "snare": {"instrument": "gated_snare", "steps": ".... x... .... x...", "volume": 4},
    "hat": {"instrument": "hat", "steps": "x.x. x.x. x.x. x.x.", "spread": 0.3},
    "arp": {"instrument": "square_pluck", "octave": 4, "steps": "1 3 5 8 5 3 1 3 5 8 5 3 1 3 5 3", "volume": 3,
            "spread": 0.3, "echo": {"delay": 0.75, "feedback": 0.3, "repeats": 2}, "lowpass": 2400},
    "lead": {"instrument": "soft_lead", "only": ["lift"], "volume": -2, "reverb": {"size": 2.4, "mix": 0.3},
             "steps": "E5 - - - - - D5 - | C5 - - - - - . . | B4 - - - C5 - D5 - | E5 - - - - - . ."}
  }
}
```

- `echo` repeats the arpeggio a dotted eighth later (`delay` in beats);
  `lowpass` darkens it; `reverb` puts the lead in a room.

Rendered: `synthwave.wav`, 40.0 s, 2 channels, 48 kHz; loudness -28.0 LUFS,
peak -14.2 dBFS; made in 7.9 s.

## 5. A build with a filter sweep, a gate and ducking: `trance.json`

```json
{
  "title": "High Pass",
  "key": "F# minor",
  "tempo": 138,
  "chord_bars": 2,
  "progression": "VI III VII i",
  "sections": [
    {"name": "groove", "bars": 8},
    {"name": "build", "bars": 8},
    {"name": "lift", "bars": 8}
  ],
  "tracks": {
    "saws": {
      "instrument": "supersaw",
      "play": "chords",
      "duck": {"to": "kick", "depth": 0.55, "release": 0.13},
      "lowpass": 900,
      "sections": {
        "build": {"lowpass": [[0, 900], [8, 3600]], "gate": {"steps": "X.xX .xX. X.xX .x-x", "duty": 0.5}},
        "lift": {"lowpass": 4200, "volume": 2, "width": 1.4}
      }
    },
    "kick": {"instrument": "kick", "steps": "x... x... x... x...",
             "sections": {"build": {"steps": ["x... x... x... x...", "x... x... x... x...", "x... x... x... x...", "x... x... x... x...",
                                              "x... x... x... x...", "x... x... x... x...", "x... x... x... x...", "...."]}}},
    "bass": {"instrument": "analog_bass", "steps": ".1.1 .1.1 .1.1 .1.1", "settings": {"tone": 900}},
    "hat": {"instrument": "open_hat", "steps": "..x. ..x. ..x. ..x.", "rest": ["groove"]},
    "clap": {"instrument": "clap", "steps": "....x.......x...", "only": ["lift"]},
    "arp": {"instrument": "fm_pluck", "steps": "1 5 8 5 1 5 8 5 1 5 8 5 9 8 5 3", "octave": 4, "volume": -6,
            "echo": {"delay": 0.75, "feedback": 0.35, "repeats": 2}, "only": ["lift"]},
    "riser": {"instrument": "riser", "only": ["build"], "steps": ". | . | . | . | x | - | - | -", "volume": 3}
  }
}
```

- `duck` lowers the saws on every kick (the pump).
- A curve `[[bar, value], ...]` moves the low-pass from 900 Hz to 3600 Hz
  over the build; `gate` chops the chords to a rhythm.
- A list of steps gives one text per bar: the kick drops out in the build's
  last bar, so the lift lands harder.
- `Synth render cookbook/trance.json --bars build` renders the build alone.

Rendered: `trance.wav`, 41.7 s, 2 channels, 48 kHz; loudness -28.0 LUFS, peak
-15.1 dBFS; made in 13.7 s. With `--bars build --seed 7 --threads 4`: 21.9 s
of audio (bars 9-16) in 7.3 s.

## 6. Orchestra: dynamics, slurs and articulations: `orchestra.json`

```json
{
  "title": "Rise and land",
  "key": "D minor",
  "tempo": 80,
  "loop": false,
  "sections": [
    {"name": "alone", "bars": 4, "progression": "Dm Bb Gm A"},
    {"name": "grow", "bars": 4, "progression": "Dm Bb Gm A"}
  ],
  "tracks": {
    "violin": {
      "instrument": "violins",
      "settings": {"players": 1, "vibrato": 20, "vibrato_delay": 0.4},
      "reverb": {"size": 2.6, "mix": 0.26},
      "steps": "[mp <] (A4 - - D5 F5 - E5 - | [glide=0.25] D5 - - - - - [mf >] - -) | (C5 - Bb4 - A4 - G4 - | A4 - - - - - - -) [p]"
    },
    "cellos": {
      "instrument": "cellos",
      "reverb": {"size": 2.6, "mix": 0.24},
      "steps": "[pizzicato mf] D3 . . A2 . . D3 . | Bb2 . . F3 . . Bb2 . | G2 . . D3 . . G2 . | [sustain <] A2 - - - - - - - [f]",
      "sections": {"grow": {"steps": "[spiccato p <] D3 D3 D3 D3 D3 D3 D3 D3 | Bb2 Bb2 Bb2 Bb2 Bb2 Bb2 Bb2 Bb2 | G2 G2 G2 G2 G2 G2 G2 G2 | [sustain ff] A2 - - - - - - -"}}
    },
    "horns": {
      "instrument": "horn",
      "settings": {"players": 4},
      "only": ["grow"],
      "reverb": {"size": 2.8, "mix": 0.28},
      "steps": "[fp <] D4 - - - - - - - | [mf] (D4 - - F4 - - A4 -) | [fp <] Bb3 - - - - - - - | [f <] (A3 - - C#4 - - E4 -) [ff]"
    },
    "choir": {
      "instrument": "choir",
      "reverb": {"size": 4.5, "mix": 0.36},
      "settings": {"vowel": "ooh"},
      "steps": "[pp <] * - - - - - - - | [p >] * - - - - - - - [pp]",
      "sections": {"grow": {"settings": {"vowel": "aah"}, "steps": "[p <] * - - - - - - - | * - - - - - - - | * - - - - - - - | [ff] * - - - - - - -"}}
    }
  }
}
```

- `"loop": false` makes a one-shot: the reverb tails ring out at the end.
- Marks in `[ ]`: dynamics (`mp`, `ff`), hairpins (`<` grows to the next
  dynamic, `>` falls), `fp`, an articulation (`pizzicato`, `spiccato`,
  `sustain`) or a setting (`glide=0.25`).
- `( ... )` slurs bowed or blown notes into one breath; `*` plays the whole
  chord (here the choir).
- The progression is written with chord names (`"Dm Bb Gm A"`) instead of
  Roman numerals.

Rendered: `orchestra.wav`, 28.6 s, 2 channels, 48 kHz; loudness -28.0 LUFS,
peak -12.8 dBFS; made in 47.1 s (the orchestral instruments cost the most
time).

## Changing a score by `edit`: another instrument and a new track

An agent can change a score without rewriting the file: `Synth outline`
shows its shape, `Synth edit` applies operations and writes it back (the
operations are in [README.md](README.md#commands)). On a copy of recipe 3:

```
$ cp cookbook/documentary.json my.json
$ Synth outline my.json
my.json: D dorian, 84 BPM, 4/4, 16 bars of 2.857 s, 45.712 s, loop; seed 1
Title: Field Notes
Progression: i IV i VII (Dm G Dm C)
Sections:
  open: bars 1-4 from 0 s, D dorian: i IV i VII (Dm G Dm C)
  body: bars 5-12 from 11.428 s, D dorian: i IV i VII (Dm G Dm C)
  lift: bars 13-16 from 34.284 s, D dorian: VII IV i i (C G Dm Dm), its own progression
Tracks (in mix order):
  pad: pad (pad), plays chords in open, body, lift
  piano: piano (note), plays steps in open, body, lift; steps "1 . 5 . 8 . . . | 3' . . . 5 . . ."
  bass: sub (note), plays steps in body, lift; steps "x . . . . . . . | x . . . . . x ."
  kick: kick (drum), plays steps in body, lift; steps "x... .... x... ...."
  bell: bell (note), plays steps in lift; steps "A5 - - - - - - - | F5 - - - E5 - - -"
$ Synth edit my.json --ops '[{"op": "change_instrument", "track": "piano", "instrument": "music_box"},
                            {"op": "add_track", "instrument": "hat"}]'
Wrote my.json: piano: piano → music_box; + track hat (hat).
```

The file changed in two places: the piano track's `"instrument"` is
`"music_box"` (it plays the same steps), and a new track closes the list:

```
    "hat": {
      "instrument": "hat",
      "steps": "..x. ..x. ..x. ..x.",
      "volume": -6
    }
```

`--dry-run` prints the result and writes nothing; with `--json` the answer
holds the labels, the notes (for an instrument change: which settings were
kept, clamped or dropped) and the new outline. Then `Synth check my.json`
as below.

## How an agent uses the check

An agent cannot listen, so it reads the check: `Synth check SCORE.json`
renders the score once and says in words how the piece will sit under a
voice, then gives advice that names the score's own keys. The loop:

1. `Synth check my.json --json`; read `verdict`, then each finding whose
   `level` is `fix` (or `note`) and its `fixes`.
2. Keep a copy (`cp my.json my_v1.json`), make one change the advice names,
   then `Synth check my.json --compare my_v1.json`: the report of the new
   version and a table of both side by side (loudness, steadiness, peaks,
   voice range, bass, highs, key, verdict). Add `--png my.png` for both
   spectrograms, one above the other on one time scale.
3. Stop at `fine under narration`; `--bars SECTION` checks one section
   quickly while working on it.

A WAV file made elsewhere is checked the same way (`Synth check take.wav`,
or `Synth check my.json --compare take.wav` against a score): the same
measures at -28 LUFS, plus its own loudness and clipping, without the
score's sections, tracks and key.

The report of recipe 3 (`Synth check cookbook/documentary.json`, 8 threads):

```
Field Notes: D dorian, 84 BPM, 4/4, 16 bars = 45.7 s (a loop)
verdict: fine under narration

  ok   loudness     -28.0 LUFS integrated (Synth renders music at -28 LUFS)
  ok   steadiness   the 3 s loudness stays within 2.9 dB (10th to 95th percentile)
  ok   peaks        true peak -14.6 dBTP, 13.4 dB over the loudness
  ok   tempo        no steady beat heard (the score says 84 BPM: its beat is soft or sparse; fine for a calm bed)
  ok   loop seam    clean: the step across it is 0.55 of the music's own biggest steps
  ok   voice range  18 % of the sound in 300 Hz-3 kHz, at most -31.9 dB in a bar: room for the voice
  ok   bass         26 % of the power under 150 Hz
  ok   highs        the highs (above 5 kHz) -87.9 dB under the whole: smooth
  ok   key          99 % of the pitched sound on the key's notes (the chroma fits G major best, 0.88); every part fits every chord (at least 98 %)
  ok   sections     the lift lifts: +2.2 dB louder and +7.5 dB brighter than the body

sections (LUFS; brightness = level above 2 kHz):
  open       bars   1-4      0.0 s   -28.8 LUFS  brightness  -65.2 dB
  body       bars   5-12    11.4 s   -28.6 LUFS  brightness  -65.5 dB
  lift       bars  13-16    34.3 s   -26.4 LUFS  brightness  -58.0 dB  lift +2.2 dB, +7.5 dB brighter

tracks (share of the power: all / voice range / bass / highs; peak against the mix's):
  pad          pad           75.5 %  69.7 %  42.3 %   0.0 %     -2.4 dB
  piano        piano          6.8 %  14.3 %   1.9 %   0.2 %    -16.9 dB
  bass         sub            4.9 %   0.0 %  18.7 %   0.0 %    -12.8 dB
  kick         kick           9.8 %   0.0 %  37.1 %  99.2 %    -12.8 dB
  bell         bell           3.0 %  16.0 %   0.0 %   0.6 %    -14.4 dB

Checked in 9.9 s (one render, 6.5 s) on 8 threads.
```

The key line hears G major: D dorian has G major's notes, so 99 % of the
pitched sound is on the key's notes. The build of recipe 5 alone
(`Synth check cookbook/trance.json --bars build`) needs work, and its
advice says what to change:

```
verdict: needs work: 1 thing to fix (bass)
...
  FIX  bass         88 % of the power under 150 Hz (limit 85 %): boomy; the low end takes the level and the rest sounds far away
...
advice (change one thing, check again, compare):
  bass:
    - `kick` (kick) holds 87 % of the bass: lower `"kick": {"volume": -2}` (now 0); or a shorter `kick` (`"settings": {"decay": ...}`)
```
