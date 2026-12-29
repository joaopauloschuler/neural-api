# You will miss this mole

![The page: a mole on a sliding lawn, the three blows below him, and how often the visitor and the two networks hit him](WhackTheMole.png)

A lawn with two holes slides to and fro. A mole comes up at always the same spot, once in the left and once in the right hole. Where do you hit? A network that grew up with lawns that stand still hits beside him, every time. Its brother from a boat does not.

The parts:

- **What it sees**: a strip of 60 pixels, two glances, with a little noise. In the first glance there are a lawn, 21 pixels wide, and a mole somewhere on it. In the second the mole is gone, and the lawn lies up to 12 pixels further left or right.
- **The network**: 120 inputs, 128 and 96 ReLU units, 60 outputs, one for each place of the second picture: what is a blow there worth? It hits the best one. A blow within 2 pixels of the mole pays 1, any other 0.
- **The learning**: 600,000 lessons with `Backpropagate`. After each blow it sees where the mole was.
- **The boar's childhood**: lawns stand still and his own head wobbles, so the whole picture shifts and the mole with it. **His brother's**: the head is still and the lawn slides on its own. **A third one** has met both, one as often as the other, and nothing in the pictures tells which of the two it was.
- **The exam**, for all of them: the head is still, the lawn slides by 12 pixels, 57 % of its width, and the blow falls when it is half-way.

With seed 1 (`=` is the lawn, `m` the mole, `X` the blow):

```
The boar: lawns stood still, his head wobbled
  in the life he knows he hits 99.6 % of the moles
  in the exam he hits 0.0 %; his two blows are 11.8 pixels apart, the lawn travels 12
  ..........................====m================.............   he sees the mole
  ....................=====X===============...................   he hits
  ..............================m====.........................   he sees the mole
  ....................===============X=====...................   he hits

His brother: his head was still, lawns slid about
  in the life he knows he hits 100.0 % of the moles
  in the exam he hits 100.0 %; his two blows are 0.6 pixels apart, the lawn travels 12
  ..........................====m================.............   he sees the mole
  ....................=========X===========...................   he hits
  ..............================m====.........................   he sees the mole
  ....................===========X=========...................   he hits

A third one, who has met both
  in the life he knows he hits 66.5 % of the moles
  in the exam he hits 100.0 %; his two blows are 2.7 pixels apart, the lawn travels 12
  ..........................====m================.............   he sees the mole
  ....................========X============...................   he hits
  ..............================m====.........................   he sees the mole
  ....................============X========...................   he hits
```

- **The boar measures from the lawn**, as his childhood taught him: his two blows are as far apart as the lawn travels, and the mole sits in the middle between them.
- **The third one cannot know.** At home he misses one mole in three; nobody could hit more than 70 % there. In the exam he hits close to the place where he saw the mole, a little towards the lawn.
- **No network is needed for this.** "Measure from the edge of the lawn" is the boar, "hit where you saw him" is his brother.

People see it the way the boar does: a moving frame shifts what flashes inside it by about as much as the frame has moved (Özkan, Anstis, 't Hart, Wexler and Cavanagh, [*Paradoxical stabilization of relative position in moving frames*](https://pmc.ncbi.nlm.nih.gov/articles/PMC8237653/), PNAS 2021). The example shows what a childhood can do to a network, not why people see it.

The program then writes `WhackTheMole.html` into the current folder. The page runs the first two networks in the browser, the boar as the garden network and his brother as the boat network. The visitor hits the spot where the mole was, with a tap, a click or the keys, and sees beside theirs how often he hits and how far off he is on average. On the page the lawn stops up to 3 pixels before or after the half-way point, so that the middle of the lawn does not give the mole away.

## Run it

```
lazbuild WhackTheMole.lpi
../../bin/x86_64-linux/bin/WhackTheMole                # a minute and a half on one core
../../bin/x86_64-linux/bin/WhackTheMole seed=3
```

`moleview.js` and `moleview.css` draw the page with the parts of [examples/shared](../shared).

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.
