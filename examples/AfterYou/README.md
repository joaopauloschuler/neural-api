# After you!

A hound holds the door for somebody. Every half second he decides: hold on, or let go. He grew up with people who keep walking, and everybody he ever saw nearer than four metres came in. Then a snowman stands three metres away, all winter.

The parts:

- **The network**: 3 inputs, 16 tanh units, 2 outputs, 98 weights. The hound uses one input: how far away somebody is, seen with an error of 3 cm. The two outputs say what letting go is worth now, and what holding on for half a second more is worth. He does what is worth more.
- **The pay**: +1 for everybody who comes in through the open door, -1 for everybody who finds it shut, -0.05 for every second of cold.
- **His childhood**: 30,000 people, 0.5 to 2 m/s. About 70 of 100 come in, 20 pass by on the pavement, which is 4 to 7 m from the door, 10 turn round 4 to 8 m from the door.
- **The learning**: Q-learning with `Backpropagate`, from the last decision with a person back to the first. For one person in four he holds on to the end, to see what happens. He sees who comes, so every glance teaches both outputs.
- **The twin** also sees how fast somebody comes and how long the door has been open, and in that childhood one person in four comes to a stop and stays there.

With seed 1:

```
The hound: he sees how far away somebody is
  a thousand new people: 629 of the 692 who want to come in find the door open; he lets go of 308 of the 308 others
  metres    letting go    holding on
       1         -1.03          0.95   hold
       2         -1.03          0.91   hold
       3         -1.05          0.87   hold
       4         -0.88          0.79   hold
       5         -0.46          0.69   hold
       6         -0.32          0.38   hold
       7         -0.22          0.08   hold
       8         -0.12         -0.04   hold
       9         -0.02         -0.10   let go
  a snowman stands three metres away: he holds the door all winter, 15552000 times "hold"
  in spring the water comes in through the open door: "After you!"

The twin: also sees how fast and how long, and knows people who stand still
  a thousand new people: 541 of the 541 who want to come in find the door open; he lets go of 452 of the 459 others
  a snowman stands three metres away: he lets go after 0.0 s
```

**Why he never stops**: he has no memory and no clock. Whoever stands three metres away asks him the same question again and again, and gets the same answer. That holding on is worth 0.87 there was true for everybody he ever met.

**A rule does the same**: "hold if somebody is nearer than 9.25 m" is at least as good in everyday life, and it stands there all winter, too. "But never longer than 15 seconds" would be enough to be free; in his childhood nobody took so long that he would have needed it.

## The page

![A hound holds a green door for a snowman who has stood there for a month](AfterYou.png)

The program then writes `AfterYou.html` into the current folder. The visitor is the snowman and can stop on the way to the door, in front of the hound or his twin. The page runs both networks in the browser and decides twice a second as the program does, all 15,552,000 times when the snowman stands there until spring.

`doorview.js` and `doorview.css` draw the page with the parts of [examples/shared](../shared); `doorview.js` also repeats what the hound sees and when he decides. After a change to one of them, run `fpcres -of res -o doorview.res doorview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run it

```
lazbuild AfterYou.lpi
../../bin/x86_64-linux/bin/AfterYou                    # half a minute on one core
../../bin/x86_64-linux/bin/AfterYou seed=3
```

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.
