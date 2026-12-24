# One frog stops singing, and it gets louder

24 frogs sing round a sleeping heron. A network of 23,616 weights adds a little to every song, so that in his ear all of them together are almost silent,
and only there. When one frog stops, the ear hears what he leaves behind: his own croak, upside down.

This is active noise control: every frog is a loudspeaker, and the error is what microphones hear.

- **The pond**: two rings of frogs, 1.1 and 1.7 m away, and water that mirrors 90 % of the sound. A way through the air is a delay and a loss, so all ways
  from the frogs to one microphone are the weights of a convolution over time.
- **The network**: two linear `TNNetConv1DLinear` layers, 24 songs to 12 channels and back to 24. In: the songs as they are planned. Out: what every
  frog adds. No activation function, because sounds simply add up.
- **The training**: random croaks and microphones at random places of the head, a ball 14 cm wide. Nobody shows it a solution. The sound at the microphones is
  the error; it goes back through the air by hand, one `MulAdd` for each `DotProduct` of the way there, and enters the network with
  `BackpropagateFromOutputError`. What the microphones hear differently counts three times (`DETAIL`); counted once,
  the same training ends at -28 dB instead of -35 dB.
- **The test**: 4 s of new croaks and new places in the head.

```
23616 weights practised on 20000 pieces of song in 39 s

New songs, new places in the head: -34.8 dB. With the same additions on other frogs: 2.7 dB
What the frogs add has 22 % of the energy of their songs

The change of the loudness at the height of the ears, 1.2 m wide:  # at least 25 dB quieter  O 15  o 8  . 4

             ..........
           ....oooooo.....
         ....oooOOOOOooo...
         ...ooOOO###OOOoo...
         ...ooOO#####OOoo...
         ...ooOOO####OOoo...
         ....oooOOOOOooo...
           .....ooooo.....
             ..........

One frog stops, the others sing on. In the ear
  tuned:     it gets louder for 24 of 24 frogs, by  21.9 to  28.4 dB; against his own missing song: correlation 0.93
  not tuned: it gets louder for  0 of 24 frogs, by  -0.6 to  -0.1 dB; against his own missing song: correlation 0.00
```

With seeds 1 to 4 it gets 34.8, 35.8, 35.9 and 35.2 dB quieter in the head.

The weights of the copies that share a batch are trained with a learning rate of 1, and only the network that makes the Adam step has the real one. So Adam's
averages hold plain slopes, and a learning rate that changes from step to step does not distort them.

## Run

```bash
OneFrogStops [SEED [STEPS]]
```

About 40 seconds on 4 CPU cores.

A YouTube Short was made from this experiment, with 64 frogs, echoes and a microphone that flies into the ear:
[x-one-frog-stops](https://github.com/bpsa2/video-projects/tree/main/x-one-frog-stops).

See also [ChladniSandPictures](../ChladniSandPictures), where the error goes back through the waves of a steel plate.

Reference: [active noise control](https://en.wikipedia.org/wiki/Active_noise_control).
