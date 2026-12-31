# Can you draw a cat in sand without touching the sand?

![The page: a mouse below a steel plate has set the shakers, and the sand on the plate has hopped into the face of a cat](ChladniSandPictures.png)

A mouse wants to draw a cat in sand. But the sand lies on a steel plate, right under the nose of a real cat, and she dares not come out. From her hiding
place below she can only shake the plate, and then the sand hops about. It comes to rest only where the plate is quiet. So a part of the plate with the
shape of a cat must stay quiet, while all the rest shakes.

A small neural network gets the wanted picture and sets how strongly and when each of 144 shakers pushes. It practises with random scribbles, never with a
cat, and nobody shows it a solution.

The program writes `ChladniSandPictures.html`, which tells this step by step, with the sand hopping live: four shakers make a pattern but no cat, the network
makes the cat, and its settings mixed up among the shakers lose it again. Then visitors draw a picture of their own, and the trained network sets the shakers
in the browser.

- **The plate**: 45 x 45 cm of steel, 0.4 mm thick, with damped bending waves of 7.6 to 11.4 cm. Three notes sound at a time, each made by 12 x 12 shakers.
  The plate blurs whatever is finer than half a wave, about 4 cm. The waves run out over the edges; a real plate throws them back.
- **The network** works on the grid of the shakers. In go the 4 x 4 places of the picture around each shaker, and the chord. Out comes the
  drive of each shaker for each note, as a complex number. Convolutions with shortcuts, 188,608 weights.
- **The gradient**: the plate is a formula, linear in the drives, then squared. `Error` compares where sand would gather with the picture and
  walks the same way back to a slope for every shaker. `BackpropagateFromOutputError` takes these slopes as the error of the last layer. The
  program first checks them against nudged values and warns if they differ.
- **The practice**: 12,800 random scribbles with random chords.
- **The test**: a cat and 16 new scribbles, with random chords. 5,000 grains are strewn evenly and hop 400 times, further where the plate shakes
  more. A grain rests where it is quiet, unless the place is full. Then the grains on the picture are counted.
- **The page** holds each weight in one byte. In the test above, this changes the shares of the sand by about 0.1 percentage points. The page plays one chord: D4, G4, C5.

The program prints:

```
Can you draw a cat in sand without touching the sand?

The problem
  A mouse wants to draw a cat in sand. But the sand lies on a steel plate, right under the
  nose of a real cat, and she dares not come out. From her hiding place below she can only
  shake the plate, and then the sand hops about.

  Shaken sand comes to rest only where the plate is quiet. So a part of the plate with the
  shape of a cat must stay quiet, while all the rest shakes.

The practice (half a minute to three minutes; for a shorter try, write 1 100 after the name)
  Under the plate stand 144 small shakers. A small neural network gets a picture and sets
  how strongly and when each of them pushes. Then the program computes where the sand
  would gather, and the network changes a little. It practises with random scribbles,
  never with a cat.

  Asked for a cat, how much more strongly does the plate shake around the cat than on it?
  (1: no difference; large is good)
    after      0 scribbles     1.0 times
    after    800 scribbles     1.7 times
    after  3,200 scribbles     4.5 times
    after 12,800 scribbles     6.3 times

The test
  5,000 grains of sand are strewn evenly, and the network is asked for a cat. After 400
  hops the sand lies like this (# much sand), 75 % of it on the cat:
            . .                    . .    : .
             ..  .    .       .       . . .
            o##o:                      :o##
      .   :o#####o..                ..######o
          ..##o###o...         . ..:.:######.
            .####o::###oo..   :oo###o######:..
            oo##:...#######:o#######: :o###.
          ..###o .. ..o#oo:..::oo:.   .o###:
           .o###:                .  . .o###o    .
           o###o:   .              .. .:####.   .
         .o#o#o:...o##...   .   .oo#.:.  o#o#o
     .    o##::...o##o#o.       oo:o#.   .o##o
        . o##:    .:#o#o      ..#oo#o. . .o###   .
      .  .##o   .    ..       ..          .###:
          ###            . o:..   .       :o##o.
          ###o           o####o.          .###
          o###o. .   .. #####o#::        .###o
          .o#####. . oo#o#o:oo:o##.    oo###.
            :#####:ooo:.::        :oo#####o
             :.oo######o:.... ....o#####oo.
              . .:o#######o:oo#########:
                    ...:oo###o#o:o.
                        . .   .   .                .


  How much of the sand lies on the wanted picture, in % (large is good), on average over
  16 trials with random notes:
                                                a cat   scribbles
    strewn evenly, nothing shakes                21.0        11.4
    network before the practice                  16.6         8.0
    after the practice, settings mixed up        20.0        10.6
    network after the practice                   75.7        57.6

What follows
  You can draw with sand that you never touch, if you choose where the plate stays quiet.
  The network learned that from scribbles, and yet it can draw a cat. What counts is which
  shaker pushes how: with the same settings, mixed up among the shakers, only 20 % of the
  sand lies on the cat.

Open this page in a browser: ChladniSandPictures.html
Press ENTER to quit
```

## Run

```bash
ChladniSandPictures [SEED [STEPS]]
```

`STEPS` is the number of training steps with 32 scribbles each (400). The practice takes about half a minute on 4 CPU cores and two minutes on one, the test up to half a minute. Change `CAT_LINES` in
the source to try another picture.

## Files

- `ChladniSandPictures.lpr`: the plate, the network, the practice, the test and the data of the page.
- `sandview.js`, `sandview.css`: draw the page, and compute the network, the plate and the sand there, with the parts of [examples/shared](../shared).
  `sandview.rc` puts them into `sandview.res`.

See also [PaintForTwoLamps](../PaintForTwoLamps) and [ClearGlassPicture](../ClearGlassPicture), other gradients through physics.

References, both with real plates:

- Zhou, Sariola, Latifi and Liimatainen (2016), [*Controlling the motion of multiple objects on a Chladni plate*](https://doi.org/10.1038/ncomms12764).
- Kopitca, Latifi and Zhou (2021), [*Programmable assembly of particles on a Chladni plate*](https://doi.org/10.1126/sciadv.abi7716).
