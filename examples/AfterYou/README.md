# After you! Hold the door open, or shut it?

It is winter. If the hotel keeps its door open, the hotel freezes. If it keeps the door shut, the guests freeze outside. And not everybody in the street wants to come in. So a dog at the door must decide, twice a second: hold it open, or shut it.

A small neural network decides for the dog in the orange coat. He sees only how far away somebody is, and he learned from 30,000 people who all kept moving. Then a snowman stands still three metres away, and the orange dog holds the door open for all 90 days of the winter. The dog in the blue coat sees more and has met people who stop. He shuts the door at once.

![A dog in an orange coat holds the door of a hotel open for a snowman; it is freezing inside](AfterYou.png)

## The page

The program writes `AfterYou.html` into the current folder. First a guest walks in, then the snowman comes and stands still. The visitor can stop him earlier, let him walk on, and change the dog. The page runs both networks in the browser and decides twice a second as the program does. While the snowman stands there, time runs faster, but no decision is left out.

## What the program prints

```
The problem
  It is winter. If the hotel keeps its door open, the hotel freezes. If it keeps the door
  shut, the guests freeze outside. And not everybody in the street wants to come in. So
  a dog at the door must decide, twice a second: hold it open, or shut it.

The dog in the orange coat
  He sees one thing: how far away somebody is. A small neural network decides for him. It
  learns from 30,000 people, who all keep moving: they come in, walk past or turn round.
  He gets +1 point for a guest who comes in, -1 for a guest who finds the door shut, and
  -0.05 for every second that the door is open.
  He practises: 10,000 ... 20,000 ... 30,000 people.

  The normal case: a test with 1,000 new people of the kind he learned from.
    692 want to come in:   629 of them get in, 63 find the door shut.
    308 do not:            he shuts the door for 308 of them.
    So he is right for 937 of 1,000 people.

  What he learned: how many points to expect from each choice. He takes the better one.
    distance    door shut    door open    he decides
         1 m        -1.03         0.95    hold it open
         2 m        -1.03         0.91    hold it open
         3 m        -1.05         0.87    hold it open
         4 m        -0.88         0.79    hold it open
         5 m        -0.46         0.69    hold it open
         6 m        -0.32         0.38    hold it open
         7 m        -0.22         0.08    hold it open
         8 m        -0.12        -0.04    hold it open
         9 m        -0.02        -0.10    shut it
    In short: he holds the door open for everybody who is nearer than about 9 metres.

  Something new: a snowman stands 3 metres away and never moves.
    The orange dog holds the door open all winter, for 90 days. Nobody comes in.
    Why: he sees only the distance. It stays the same, so his answer stays the same. And
    everybody who came this near while he practised did come in.

The dog in the blue coat
  He sees two things more: how fast somebody comes nearer, and how long the door has been
  open. And one in four people he learns from stops on the way and stays there.
  He practises: 10,000 ... 20,000 ... 30,000 people.

  The normal case: a test with 1,000 new people of the kind he learned from.
    541 want to come in:   541 of them get in, 0 find the door shut.
    459 do not:            he shuts the door for 452 of them.
    So he is right for 993 of 1,000 people.

  The same snowman, 3 metres away.
    The blue dog shuts the door at once. The hotel stays warm.

What follows
  A network repeats what was right while it learned. The orange dog cannot see that somebody
  stands still, and he never met anybody who does. So he does not notice that his answer
  is wrong now. The blue dog can see it, and he has met people who stop. Whether one of
  the two would be enough, this program does not test.
```

## How it works

- **The network**: 3 inputs, 16 tanh units, 2 outputs, 98 weights. The outputs are the points to expect for shutting the door now, and for holding it open half a second more. The dog takes the better one. Once the door is shut, the matter is over.
- **What the dogs see**: the orange dog uses one input, the distance, with an error of 3 cm. The blue dog also uses the speed and the time that the door has been open.
- **The people**: they walk at 0.5 to 2 m/s. For the orange dog about 70 of 100 come in, 20 walk past at 4 to 7 m from the door, and 10 turn round 4 to 8 m from the door. For the blue dog one in four stops 1 to 6 m from the door and stays there.
- **The learning**: Q-learning with `Backpropagate`, from the last decision with a person back to the first. For one person in four the dog holds the door open to the end, to see what happens. He then knows who came in, so every decision teaches both outputs.

The mistake does not need a network. The rule "hold the door open if somebody is nearer than 9 metres" also holds it all winter for the snowman.

`doorview.js` and `doorview.css` draw the page with the parts of [examples/shared](../shared); `doorview.js` also repeats what the dogs see and when they decide. After a change to one of them, run `fpcres -of res -o doorview.res doorview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run it

```
lazbuild AfterYou.lpi
../../bin/x86_64-linux/bin/AfterYou                    # half a minute on one core
../../bin/x86_64-linux/bin/AfterYou seed=3
```

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.
