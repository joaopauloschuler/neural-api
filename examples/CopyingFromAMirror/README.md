# You catch a yawn. How does your face know how?

![The page: a hippo in a nightcap yawns in the street, and a mouse, a rabbit, a kitten, an owl and a frog yawn at their windows](CopyingFromAMirror.png)

Somebody yawns, and you yawn too. But how does your face know which move to make? You see the yawn on the other face, and you cannot see your own. And the other
face may look quite different from yours.

Six animals with very different faces, from a hippo to a mouse, have never seen each other. Each sits alone in front of a mirror and makes faces, and its small
neural network learns which move makes which picture. Then a hippo yawns, and the mouse sees another animal for the first time. Her network takes his yawn for her own.
With a slow mirror, which always shows the face before, the same animals learn to answer a yawn with the tongue.

The program writes `CopyingFromAMirror.html`, which tells this step by step. At the end visitors choose who makes which face, and the other five animals answer. All twelve
trained networks run in the browser.

- **The faces** are one puppet with six muscles and six sets of measures, drawn as gray pictures of 32 x 32 points. The page adds coloured drawings that make the same moves.
- **A network gets** only how much each point differs from the same face at rest a moment ago, without the sign. This shows where a face changes. A yawn is then two eyes
  and a mouth, on every face. The mirrors are also a little wavy, so that no network can rely on the exact measures of its own face.
- **Each network** has 20,588 weights (three convolutions, two dense layers) and names the move. That its animal then also makes it is a rule that the program adds.
- **The slow mirror** changes only the picture: while an animal runs through its faces, always in the same order, it sees the face before. This is the idea of *associative sequence learning*
  ([Catmur, Walsh and Heyes, 2009](https://doi.org/10.1098/rstb.2009.0048)): copying need not be inborn, moving while one sees the move can teach it, and also the wrong thing.
- **The page** holds each weight in one byte.

The program prints:

```
You catch a yawn. How does your face know how?

The problem
  Somebody yawns, and you yawn too. But how does your face know which move to make? You
  see the yawn on the other face, and you cannot see your own. And the other face may look
  quite different from yours.

The practice (a minute on four processor cores, a few minutes on one)
  (For a shorter try, write 4000 after the program name.)
  A hippo, a frog, an owl, a kitten, a rabbit and a mouse have never seen each other. Each
  sits alone in front of a mirror, makes 16,000 faces, and its small neural network learns
  which move makes which picture.
  Then all start again from nothing with a slow mirror. It always shows the face before.
  They make their faces always in the same order, and the tongue comes after the yawn. So
  when the mouse sticks out her tongue, she sees her yawn.
  33 % of the practice is over.
  66 % of the practice is over.

The test: now they see each other for the first time
  Moves that the networks name right, in % (large is good, luck gives 14 %):

    move         on the own face    on the faces of the others
    nothing             100 %                  99 %
    yawn                100 %                 100 %
    tongue              100 %                  90 %
    wink                 90 %                  81 %
    smile                99 %                  52 %
    brows               100 %                  85 %
    cheeks              100 %                  97 %

  Whoever looks at whom: at least 98 % of the yawns are recognised.
  After the slow mirror, the yawns of the others are taken for: tongue 100 %.

How can a mouse know the yawn of a hippo?
  A network does not get the face. It gets only a picture of where the face changes.
  There, both yawns show two eyes and a mouth. The page shows these pictures.

What follows
  An animal that knows its own moves from a mirror can recognise a yawn on a face that it
  has never seen. Nobody told the networks that other animals exist. But the slow mirror
  taught a wrong answer just as well. So here copying is learned, and one can learn it
  wrongly.

Open this page in a browser: CopyingFromAMirror.html
Press ENTER to quit
```

## Run

```bash
CopyingFromAMirror [FACES]
```

`FACES` is the number of faces that each animal makes in front of its mirror (16000), about a minute on 4 cores and three minutes on one.

## Files

- `CopyingFromAMirror.lpr`: the puppet, the networks, the practice, the test and the data of the page.
- `mirrorview.js`, `mirrorview.css`: draw the page and run the puppet and the networks there, with the parts of [examples/shared](../shared).
  `mirrorview.rc` puts them into `mirrorview.res`.
