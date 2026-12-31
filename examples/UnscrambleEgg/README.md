# Can you unscramble an egg?

![The page: a scrambled egg in a pan with four whisks, and the network's answer which whisk turned last](UnscrambleEgg.png)

Nobody can unscramble an egg. But if the egg is as thick as honey, stirring backwards undoes stirring. One must only turn the whisks back in the right order, the last turn first, and in the mess nobody can see this order.

Here a small convolutional network looks at a picture of the mess, 32 x 32 points, and says only which of the four whisks turned last, and which way. The program turns that whisk back, the network looks again, and so on, until it says that the egg is whole. It never learned to unscramble an egg. Naming the last turn is enough: once that is undone, the turn before it is the last one.

On the page you first see one turn and the same turn back, then a mess of 10 turns, which you can try to undo yourself. Then the network undoes it, and at the end you stir your own egg.

**The egg.** In a liquid this thick, stirring backwards undoes stirring. The flow is exact Stokes flow in a round pan whose wall holds the egg: the "blinking
rotlet" of Meleshko and Aref (1996), with a whisk that pulls on a ring instead of a point. After twelve turns the line between yolk and white is thousands of times longer than
before. Pictures are never smeared: each point is traced back through all turns to the whole egg.

**The practice** has only one question: which of the eight turns came last, or is the egg whole? The network (30,896 weights: three convolutions, two dense layers) has no memory of what it did. This way to solve a puzzle is known from the Rubik's cube (Takano, 2021).

**Why it draws lots.** If the network always gives its surest answer, its first mistake is its last: it turns the wrong whisk, turns it back, sees the same picture and makes the same mistake again. So it draws lots: an answer that it is 70 % sure of comes 7 times out of 10. The table shows both ways.

## Run

```bash
UnscrambleEgg [PICTURES]
```

PICTURES is the length of the practice, 400000 if you leave it out. The run takes some minutes and prints:

```
Can you unscramble an egg?

The problem
  Nobody can unscramble an egg. But if the egg is as thick as honey, stirring backwards
  undoes stirring. One must only turn the whisks back in the right order, and in the mess
  nobody can see this order.
  This is an egg after 10 turns of four whisks. Dark signs are yolk:
              -:--=:==-:
          .-=+=*==-===+=+=-
         ++:=%==+*+=+=+=-=+=
       .+==-==-=+++=+=*.=**@=
      :*=-=+-*+++%*==*==*=*+=
     -===-*-++*=*%*+=+=*+=+=.
    =.==-=-=+*:**=+=++=-=:..::-=.
    +-==*+-*+*===:--- :=-: .-::=%
    +-=**+=*%+=::-===--..:.===-+@
    -::-==:=+.-===-=====*-   -+*:
    .--+-+-=:=-=::.-:.-=:*=
     .--*+*=..: ..  -:-:===
       ---==:. :.  .-..--==
        .===-=:.:..:::-::-:
           :-==--::=--:--.
              .::.:.-:.

The practice (some minutes)
  A small neural network gets such a picture, 32 x 32 points, and answers one question:
  which whisk turned last, and which way? Or is the egg whole?
  It practises with 400000 pictures of eggs after 0 to 14 turns.
  25 % done ...
  50 % done ...
  75 % done ...

The test
  The network gets 200 new eggs for each number of turns. It names the last turn, the
  program turns that whisk back, and the network looks again, until it says that the egg
  is whole.
  The table counts eggs; 200 is the best.

    turns in   last turn named     egg whole   of these, with a       whole with always
    the egg    at the first look   again       wrong answer between   the surest answer
        4             200             200               1                   200
        8             197             196              24                   184
       10             189             179              28                   171
       12             180             164              46                   144
       15             168             126              55                   102

  Before it practised, the network got none of 1000 such eggs whole. It never practised
  with more than 14 turns.

  The network draws lots: an answer that it is 70 % sure of comes 7 times out of 10. So
  865 eggs became whole; with always its surest answer, 801. With always the surest
  answer, no egg became whole after a mistake: the network turns the wrong whisk, turns it
  back, sees the same picture and makes the same mistake again.

What follows
  The network never learned to unscramble an egg. It learned only to name the last turn,
  and that was enough for 865 of the 1000 eggs: once the last turn is undone, the turn
  before it is the last one.

On the page you see it turn by turn, and then you stir an egg yourself.
```

It then writes `UnscrambleEgg.html` into the current folder. The network runs in the browser. `eggview.js` and `eggview.css` draw the page with the parts of [examples/shared](../shared).

References: Meleshko and Aref (1996), [*A blinking rotlet model for chaotic advection*](https://doi.org/10.1063/1.869128). Takano (2021),
[*Self-Supervision is All You Need for Solving Rubik's Cube*](https://arxiv.org/abs/2106.03157).
