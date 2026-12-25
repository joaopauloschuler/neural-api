# A flute stops behind a noise, and the network says that it plays on

A flute stops for 0.2 s in the middle of a note. When the hole is silent, everyone hears it. When a noise covers it that is loud enough to hide the flute, the note
seems to go on: people hear it that way (the auditory continuity illusion), and so does this network. Nobody told it to. It learned to say which note a flute
plays while noises come and go that have nothing to do with it.

- **The world** is sound, 16,000 samples a second: a flute that starts, stops, glides and jumps at random, and bursts of noise of any colour, length and loudness.
- **The input**: `TNNetForwardSTFT` turns the sound into 32 loudnesses, 50 times a second. The network sees 0.6 s of them, 0.2 s of it after the asked moment.
- **The network**: two layers of 100 ReLU units and one softmax over 31 answers, silent or one of 30 notes. 109,100 weights.
- **The training**: 1.5 million moments with the true answer, Adam; the pieces of sound are made on the way, so hardly any moment comes twice.
- **The test**: 200 new tunes of each kind with a hole in a held note. The noise is measured against the flute in the one band of the human ear in which the note lies.

```
109100 weights practised on 1536000 questions in 115 s
What the network says in the middle of a hole of 0.2 s
                                               this note goes on   any note plays
                           silence in the hole         0.0 %           0.0 %
               noise, -20 dB against the flute         4.5 %           5.5 %
               noise, -15 dB against the flute        21.5 %          27.0 %
               noise, -10 dB against the flute        45.0 %          50.5 %
                noise, -5 dB against the flute        68.5 %          78.0 %
                 noise, 0 dB against the flute        85.5 %          92.0 %
                 noise, 5 dB against the flute        91.5 %          96.5 %
                noise, 10 dB against the flute        95.5 %          98.0 %
                noise, 15 dB against the flute        97.0 %         100.0 %
       as loud, but not where the flute sounds         0.0 %          95.0 %
     noise, 15 dB, and the note really goes on        98.0 %         100.0 %
             noise, 15 dB, and no flute at all         0.0 %           3.5 %

noise, -20 dB                    ############
the flute            =============          ==============
the network hears    ==================    ===============

noise, 15 dB                    ############
the flute            =============          ==============
the network hears    =====================================
```

"This note" is the right one, a semitone more or less. With seeds 1 to 4 the network says that it goes on in 97, 94.5, 100 and 99.5 % of the holes behind the loudest noise, in 4.5, 9.5, 15.5 and 15 %
behind the softest, and never when the hole is silent or the noise leaves out the flute's own tones.

The last column is a warning: behind a loud noise the network readily suspects some flute. It does so in 88 to 97.5 % of the trials when the noise leaves out the tones of the one that played, and in 1 to 99.5 % when no flute
played at all. Only the note tells the filled hole from a guess.

The network cannot hear a hole behind a loud noise. The most likely story is then that the note went on, and it says so as often as when the note really does. When the noise is too soft to
hide the flute, or is loud but leaves out the flute's own tones, this note would have been heard: so it must have stopped. The first condition of the illusion is the same in people: the
loud sound must contain what the faint one is made of.

## Run

```bash
FluteBehindTheNoise [SEED [STEPS]]
```

Two to three minutes on 4 CPU cores.

A YouTube Short was made from this experiment, with longer training, more controls and a badger who eats a sandwich in the holes:
[x-sandwich-solo](https://github.com/bpsa2/video-projects/tree/main/x-sandwich-solo).

See also [EndlessStaircaseOfSound](../EndlessStaircaseOfSound), another illusion of hearing.

References: Miller and Licklider (1950), [*The Intelligibility of Interrupted Speech*](https://doi.org/10.1121/1.1906584);
Warren, Obusek and Ackroff (1972), [*Auditory Induction: Perceptual Synthesis of Absent Sounds*](https://doi.org/10.1126/science.176.4039.1149).
