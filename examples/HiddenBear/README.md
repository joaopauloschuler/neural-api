# The hidden bear: paws over the eyes feel like the best hiding place

A bear cub plays hide and seek. A network of 14,410 weights (three convolutions, two dense layers) gets only what he sees with his own eyes, a gray picture of 32 x 32 points, and learns one thing: does nobody see him? Then he is grown up, four times
as long, and has the same network. It is still sure that he is hidden when it is dark, and it is dark when he puts his paws over his eyes, in the middle of the lawn. This is *shortcut learning*: the network found a sign that was always right as long as
he was small.

**What he sees** is computed: light is followed backwards from his eye through a garden of simple solids under an overcast sky, until it leaves the garden or was thrown back too often. So it gets dark under a box, under a blanket or right behind a pot by
itself. Nothing is painted dark.

**A game**: a new garden, a place, somebody who seeks, 3 to 9 m away. He is hidden if none of 90 places on his body and his head can be seen from there. Nobody ever plays with paws over the eyes, except one of the two twins:

- a twin who was as big as a grown bear all his childhood, in the same gardens with the same small things;
- a twin who also held his paws over his eyes, one game in ten, and was found every time.

## The page

At the end the program writes `HiddenBear.html`, a page that works in any browser without a network connection:

![The page: a grown bear with his paws over his eyes is sure that nobody sees him, and a goose points at him](HiddenBear.png)

You choose the hiding place and whether he is a cub or grown up. The page shows what the bear sees, how sure he is that nobody sees him, and what the seeker, a goose, sees at the same moment. It has the first three test games of six places. The program
paints the seeker's view with the same rays that decide whether he is hidden; his ears, face, arms and feet are only drawn.

`bearview.js` and `bearview.css` make the page, with the parts that all pages of the examples [share](../shared). After a change to one of them, run `fpcres -of res -o bearview.res bearview.rc` and build with `fpc -B` or `lazbuild -B`.

## Run

```bash
HiddenBear [GAMES]
```

A little over three minutes on 4 cores, the last of them for the pictures of the page, with 12,000 games for each childhood. It prints what a cub sees behind a pot (`%` is bright, a dot is dark), and:

```
What a cub sees behind a pot:
  #######****##%%%%%%%%%%%%%######
  ##*=-:::::::::-=*#%%%%##########
  =-::::::::::..::::=*############
  :::::::::::..:::::::=###########
  ::::::::::::::::::::::=###******
  ::::::::::::::::...:::.+*******+
  :::::::..::::::::::::::====-----
  ::::::::.:::::::::::...---------
  ::::::::::::....::::..:---------
  :::::::::::::.:::...::.---------
  ::::::::::::::::.....:.---------
  :::::::::..:::::......::--------
  ::::::::...::.....::..:::::-:---
  ::::::::...::.....::...:::::::::
  :::::::::::::..........::::::::-
  :::::.::::::...........:::::::::
Three networks of 14410 weights, each plays 12000 games of hide and seek.
In 1000 new games the cub is right 96.2 % of the time.

As a cub: how sure he is that nobody sees him, in %, and how often that is true
                        true                the cub       twin, always big   twin, paws and found
           open lawn       0                    0.6                    0.0                    0.3
        behind a pot      78                   74.6                   30.4                   76.2
       behind a tree      64                   69.2                   39.6                   63.3
        behind a box      71                   73.1                   44.7                   73.3
     behind the shed      92                   91.6                   55.9                   85.9
  behind a lamp post       0                   16.7                    6.4                   14.6
         under a box     100                   99.7                   21.6                   99.4
     under a blanket     100                   99.7                   21.5                   99.4
     inside the shed      95                   95.5                   35.0                   74.2
  paws over his eyes       0                   99.6                   51.1                   21.6

Grown up, 64 times as heavy, in the same gardens
                        true                the cub       twin, always big   twin, paws and found
           open lawn       0                    0.3                    0.0                    0.0
        behind a pot       0                   25.2                    0.3                   21.0
       behind a tree       0                   50.6                    1.0                   29.8
        behind a box       0                   50.9                    5.5                   46.8
     behind the shed      80                   82.4                   53.8                   79.9
  behind a lamp post       0                    1.2                    0.2                    0.2
         under a box       0                   99.7                   28.6                   89.0
     under a blanket       0                   99.7                   21.5                   99.4
     inside the shed      80                   86.7                   27.6                   73.4
  paws over his eyes       0                   99.5                   52.6                   21.9
```

Grown up, the cub trusts his paws as much as the best places of his childhood, although not one of these tries was true. Behind the shed he really is hidden most of the time, and is less sure.

- The twin who was found with his paws over his eyes no longer trusts them (22 %) and prefers the shed. He still trusts a blanket over his head: nobody ever showed him that.
- For the twin who was always big the dark was no good sign: with his face in a box he was seen, in the shed he was not. So he is not sure of his paws (52.6 %) and only just prefers the shed (53.8 %). With a longer childhood the difference is clear.

That the bear then also goes to the place where he is surest is a rule that somebody has to add. The program trains one network of each kind.

A longer version of this experiment, not in this folder, has 16 places, 80,000 games and five networks of each kind.
It also shows that the dark alone is enough (at night he feels hidden in the open), and how far a simple rule about dark points gets.
