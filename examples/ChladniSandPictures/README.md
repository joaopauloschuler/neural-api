# Sand that draws a picture on a shaking plate

Sand on a shaking steel plate gathers where the plate is quiet. A network gets a picture and a chord, and sets the strength and the timing of
144 shakers under the plate so that the quiet places form the picture. Nobody shows it a solution: the error goes back through the plate
by hand.

- **The plate**: 45 x 45 cm of steel, 0.4 mm thick, with damped bending waves of 7.6 to 11.4 cm. Three notes sound at a time, each made by 12 x 12 shakers.
- **The network** works on the grid of the shakers. In go the 4 x 4 places of the picture around each shaker, and the chord. Out comes the
  drive of each shaker for each note, as a complex number. Convolutions with shortcuts, 188,608 weights.
- **The gradient**: the plate is a formula, linear in the drives, then squared. `Error` compares where sand would gather with the picture and
  walks the same way back to a slope for every shaker. `BackpropagateFromOutputError` takes these slopes as the error of the last layer. The
  program first checks them against nudged values.
- **The practice**: 12,800 random scribbles with random chords.
- **The test**: a cat, with 16 chords, and 16 new scribbles. 5,000 grains are strewn evenly and hop 400 times, further where the plate shakes
  more. A grain rests where it is quiet, unless the place is full. Then the grains on the picture are counted.

```
Slopes by hand against nudged ones, 100 shakers: at most 4.6E-007 apart, the largest is 1.8E-002
188608 weights practised on 12800 scribbles in 33 s

The picture                                       The sand
                                                             ...                   . .:.         .
                                                           :                          : .
        ####                        ####                  oo##:                    . .###:
        ######                    ######                .:######.                   ###o##o .
        ########                ########                 o######.o: .       . .:::.o######...
        ####  #####          #####  ####                 .#####:oo####:   . oo#####::####..
         ###    ################    ###                  .####.. .o######::#######:::o###o..
         ###                        ###               .  :####::   :o:: :  .o#o.o. . o###o
         ###                        ###                  :#o##:                .      ###o .
        ####                        ####              .  .###o.. .          .      ...:##o:
       ###     ####          ####     ###               .##o: . :o##:         .:oo.:.. .###:.
      ###      ####          ####      ###              ###o::. o#o:#:.:      #o:o#:   .:###..
      ###      ####          ####      ###              ###o   : ####:       :oo#o:.    o###.
      ###                              ###              ##::            .  :.           .###
      ###             ####             ###             .##o.:           ..::            :###.   .
      ###              ##              ###             .###.          ..o###:          .:##oo
       ###            ####            ###         .     o###o .      :o#o####o.        o###:     .
        ####     ######  ######     ####                 .####.. . .: ooo.:o##oo: . ..o###o
         #####                    #####                  .o#####:o:o::          .ooo#####:       .
           ######              ######                       o#######oo: .:o  o:#######o..
              ####################                        .   :o######o####o#####o###.  .
                    ########                                       .::oo:oo###. :
                                                                        .    .
                                                            .       ...   . ...  .         .     .

Sand on the picture, in %          the cat   new scribbles
                   strewn evenly      21.0            12.9
               untrained network      15.5             7.6
    trained, the shakers swapped      18.9            13.0
                 trained network      75.7            57.5
```

In four seeds the trained network brings 75.6 to 75.8 % of the sand onto the cat and 57.5 to 59.2 % onto the scribbles. With its own settings
given to other shakers it is no better than evenly strewn sand: the picture is in which shaker plays how, not in the notes.

The plate blurs whatever is finer than half a wave, about 4 cm or four characters. Everything is simulated, and the waves run out over the edges;
a real plate throws them back.

## Run

```bash
ChladniSandPictures [SEED [STEPS]]
```

About a minute on 4 CPU cores. Change `CAT` in the source to try another picture.

A YouTube Short was made from this experiment, with a larger plate, longer practice, and a galloping horse:
[x-horse-made-of-silence](https://github.com/bpsa2/video-projects/tree/main/x-horse-made-of-silence).

See also [PaintForTwoLamps](../PaintForTwoLamps) and [ClearGlassPicture](../ClearGlassPicture), other gradients through physics.

References, both with real plates:

- Zhou, Sariola, Latifi and Liimatainen (2016), [*Controlling the motion of multiple objects on a Chladni plate*](https://doi.org/10.1038/ncomms12764).
- Kopitca, Latifi and Zhou (2021), [*Programmable assembly of particles on a Chladni plate*](https://doi.org/10.1126/sciadv.abi7716).
