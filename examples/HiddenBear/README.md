# How does a bear know that he is hidden?

A bear plays hide and seek with a goose. He cannot see himself, so he has to judge from what he sees: can the goose see me?

A small neural network judges for the bear, who is still a cub. It gets the gray picture in front of his eyes and says how sure he is that he is hidden. He practises 12,000 games, and after each one he is told whether the goose saw him. Afterwards he
judges well: on the open lawn he knows that the goose sees him, and in the dark under a box he is sure that he is hidden, and right.

Then he holds his paws over his eyes on the open lawn. It is dark again, and he is sure again, but the goose sees him. Under a box and under a blanket it was dark, too, and there the goose never saw him. This is called *shortcut learning*: a network
uses a sign that was always right in its practice, and is wrong where something is new.

Two more bears practise, too:

- **The second bear**, with the blue scarf, also held his paws over his eyes in one practice game of ten, and was told each time that the goose saw him. He is much less sure of his paws. But grown up, with a blanket over his head, he is fooled like
  the first bear.
- **A third bear** was as tall as a grown-up bear, 4 times as tall as the cub, in all his practice games. In the dark he was sometimes seen and sometimes not, and he is not sure there.

## The page

At the end the program writes `HiddenBear.html`, a page that works in any browser without a network connection:

![The page: a bear holds his paws over his eyes on the open lawn and is sure that he is hidden, and a goose points at him](HiddenBear.png)

The yellow button leads through the story. Then you choose the hiding place, and whether the first bear is a cub or grown up. The page shows what the bear sees, how sure he is, and what the goose sees at the same moment.

`bearview.js` and `bearview.css` make the page, with the parts that all pages of the examples [share](../shared). After a change to one of them, run `fpcres -of res -o bearview.res bearview.rc` and build with `fpc -B` or `lazbuild -B`.

## Run

```bash
HiddenBear [GAMES]
```

GAMES is the number of practice games of each bear, 12,000 if you leave it out. That takes a little over three minutes on 4 cores.

```
How does a bear know that he is hidden?

The problem
  A bear plays hide and seek with a goose. He cannot see himself, so he has to judge from
  what he sees: can the goose see me?

The practice: 12000 games (3 to 12 minutes)
  The bear is a small cub, and a small neural network judges for him. It gets what is in
  front of his eyes, a gray picture of 32 x 32 points, and says how sure he is that he is
  hidden. After each game he is told whether the goose saw him. Two more bears practise,
  too; they come later.
  Games played: 1216 2400 3616 4800 6016 7200 8416 9600 10816 12000

The test: new games
  In 1000 games at all kinds of places he judges right in 96.2 %. Now 100 games at each
  place. A bear judges well when his number is close to the last one of the line. Light:
  how bright his picture is.

                            light   how sure is he      really
                          he sees that he is hidden?    hidden
  On the open lawn           52 %            0.6 %         0 %
  Behind a pot               38 %           74.6 %        78 %
  Behind the shed            21 %           91.6 %        92 %
  Under a box                 0 %           99.7 %       100 %
  Under a blanket             0 %           99.7 %       100 %

  It is dark under the box and under the blanket. There he is sure, and he is right.

Something new: he holds his paws over his eyes
  He stands on the open lawn again. He never held his paws over his eyes in his practice.

                            light   how sure is he      really
                          he sees that he is hidden?    hidden
  Paws over his eyes          7 %           99.6 %         0 %

  It is dark again, and he is sure again. But the goose sees him! Under a box and under a
  blanket it was dark, too, and there the goose never saw him. In his practice, dark was a
  good sign.

The second bear
  He wears a blue scarf. In his practice he also held his paws over his eyes, in about 10
  of 100 games, and each time he was told that the goose saw him.

                            light      how sure is      how sure is      really
                          he sees  the first bear?      the second?      hidden
  Under a box                 0 %           99.7 %           99.4 %       100 %
  Paws over his eyes          7 %           99.6 %           21.6 %         0 %

The same two bears, grown up
  They are 4 times as tall now and did not practise again. Only the face fits into the
  box, and only the head fits under the blanket.

                            light      how sure is      how sure is      really
                          he sees  the first bear?      the second?      hidden
  His face in a box           2 %           99.7 %           89.0 %         0 %
  A blanket over his head     0 %           99.7 %           99.4 %         0 %

  It is dark again, and the first bear is sure again. But most of him is outside, and the
  goose sees him. The blanket fools the second bear, too: he had practised with his paws,
  but not with this.
  A third bear was that tall in all his practice games. With his face in the box he is
  28.6 % sure.

What follows
  A sign that was always right in practice can be wrong when something is new. The second
  bear had met this case, and he is much less sure: 21.6 % instead of 99.6 %.
```

## How it works

**What he sees** is a picture of 32 x 32 points. The program follows light backwards from his eye through a garden of simple solids under an overcast sky, until it leaves the garden or was thrown back too often. So it gets dark under a box or under a
blanket by itself. Nothing is painted dark.

**A game** is a new garden and a place, with the goose 3 to 9 m away. He is hidden if none of 90 spots on his body and his head can be seen from there. The program paints what the goose sees with the same rays; his ears, face, arms and feet are only
drawn.

**The network** has 14,410 weights: three convolutions and two dense layers. There is one network for each bear. The program also tests places that it does not print: behind a tree, behind a box, behind a lamp post and inside the shed.
