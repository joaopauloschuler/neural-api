# Copying from a mirror: a yawn is recognised by networks that have only seen themselves

Six animals, from a hippo to a mouse, have very different faces, and each has a small network that has only ever seen one of them: its own, in a mirror. It made faces and learned to say which
of its moves it was making. It is never told that others exist. Then it sees another animal yawn, and says: that is my yawn.

**The faces** are one puppet with six muscles and six sets of measures, drawn as gray pictures of 32 x 32 points.

**What makes it carry over** is the picture that a network gets: how much each point differs from the same face at rest a moment ago, without the sign. It shows where a face changes and not whose it is. Every yawn is then
nearly the same picture, two eyes and a mouth. The mirrors are also a little wavy, so that no network can rely on the exact measures of its own face.

**A slow mirror** shows the face before, while the animal runs through its faces, always in the same order. While it sticks out its tongue it sees its own yawn. The lesson is the same, the network is the same, and later it
answers every yawn with the tongue. This is the idea of *associative sequence learning*
([Catmur, Walsh and Heyes, 2009](https://doi.org/10.1098/rstb.2009.0048)): copying need not be inborn, moving while one sees the move can teach it, and also the wrong thing.

A network of 20,588 weights (three convolutions, two dense layers) names the move. That it would then also make it is a rule that somebody has to add.

## Run

```bash
CopyingFromAMirror [FACES]
```

About a minute on 4 cores. It prints a yawn, what a network gets of it, and:

```
12 networks of 20588 weights, each makes 16000 faces in front of its mirror.

Good mirrors. Yawns that are answered with a yawn, in %. Rows look, columns yawn.
             hippo    frog     owl  kitten  rabbit   mouse
     hippo     100     100     100     100     100     100
      frog     100     100     100     100     100     100
       owl     100     100     100     100     100     100
    kitten     100     100     100     100     100     100
    rabbit     100     100     100     100     100     100
     mouse      98     100     100     100     100     100

move        own face   other faces
nothing       100 %         99 %
yawn          100 %        100 %
tongue        100 %         90 %
wink           90 %         81 %
smile          99 %         52 %
brows         100 %         85 %
cheeks        100 %         97 %

Slow mirrors, always one face behind. What the same animals answer to the yawns of the others:
  tongue   100.0 %
```

The project of the YouTube Short that was made from this experiment, [x-try-not-to-yawn](https://github.com/bpsa2/video-projects/tree/main/x-try-not-to-yawn), has a longer version: ten animals whose faces differ more (a trunk, a
beak, crocodile's teeth), eight moves, five sets of networks. There 93 % of the others' yawns are recognised, and a yawn climbs through a house of ten windows, each animal copying the one before. The controls are there
too: untrained networks, a mirror that shows any face, mirrors with flat glass, and a gasp, a face that nobody ever made, which nearly all of them take for a yawn.
