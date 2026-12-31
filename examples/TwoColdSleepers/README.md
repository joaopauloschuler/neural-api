# Two cold sleepers

A flamingo with ice-cold feet shares a bed with a bear, and warms her feet on his back. If he lets her, his back gets cold. If he backs away, she follows until he hangs over the edge of the bed, where it is colder still.

Each of the two is a small neural network that feels only its own skin and where it lies. It does not know that there is somebody else, and practises only to keep itself warm. In the end they lie close together: her feet are warm, and the bear stays on the mattress.

## The page

![The bear in the blue cap has backed away from the flamingo's feet, and his belly hangs over the edge of the bed](TwoColdSleepers.png)

The program writes `TwoColdSleepers.html` into the current folder. The visitor sees a night of the bear in the blue cap, who has only a fixed rule (when his back gets cold, he backs away), then a night of the bear in the orange cap, who has practised, and then takes the place of the bear. The networks and the bed run in the browser.

## The output

```
Ice-cold feet on your back: stay or back away?

The problem
  A flamingo with ice-cold feet shares a bed with a bear, and warms her feet on his back.
  If he lets her, his back gets cold. If he backs away, she follows until he hangs over
  the edge of the bed, where it is colder still.

The practice (some seconds)
  The room has 17 degrees, her feet have 9. One small neural network moves the flamingo,
  another one moves the bear: a few centimetres every 3 minutes of the night.
  Each network feels only its own skin and where it lies. It does not know that there is
  somebody else, and practises only to keep itself warm.
  The bear also has a fixed rule: when his back gets cold, he backs away.
  First only the flamingo practises, for 720 nights ...
  Now the bear practises, too, for 1680 nights ...

The test: two bears beside the same flamingo
  The bear in the blue cap has only the fixed rule. The bear in the orange cap has
  practised. Each sleeps 40 nights beside her; the table shows the averages.
  The last column says how well the bear sleeps: how warm his colder side is, back or
  belly. Higher is better.

                              her feet    her feet     his belly is    his colder
                              are at      touch him    over the edge   side is at
    blue cap                     27.5 C         99 %            96 %         23.3 C
    orange cap                   27.8 C        100 %             0 %         28.2 C
    nobody has practised         19.7 C          0 %             0 %         28.2 C

  The bear in the blue cap backed away until his belly hung over the edge, for 96 % of the
  night. The bear in the orange cap stayed on the mattress, let her feet warm up on his
  back, and was 4.9 degrees warmer.

  The last row: when nobody has practised, her feet do not reach his back and stay at 19.7
  degrees. The bear is as warm there as the bear in the orange cap: his practice only
  gives him back what her cold feet would take. The one who gains is the flamingo, whose
  feet are 8.1 degrees warmer.

Do flamingos touch for warmth, or for company?
  Two other flamingos practise from the start, each in another bed (some seconds).
  The first one sleeps beside a bear in a room of 33 degrees, where it is warm without
  him: her feet touched him for 0 % of the night. The second one sleeps in the cold room,
  beside a doll as cold as the room: her feet touched the doll for 0 % of the night. Where
  a touch brought no warmth that they needed, both kept their feet to themselves.

What follows
  Nobody does it for the other: each feels only its own skin and does not know of the
  other. Still they end up close together, her feet get warm, and he is better off than if
  he backs away.

On the page you see both nights, and then you are the bear.
```

After the practice the bear is as warm as he was before the flamingo found him. How cold the feet are, how fast skin warms up and how strong the fixed rule is were chosen; where the two lie in the end was not.

## The parts

- **The bed**: two rows of 30 pieces, 4 cm each. Skin gets warmth from the blood and gives it to the sheet, to the air and to skin that it touches; the sheet gives it to the room. The side of a body stands in cold air, unless somebody lies there: that is why lying close pays. A night has 160 decisions.
- **The networks**: 7 numbers in, 12 tanh units, 2 numbers out for the flamingo (body and feet) and 1 for the bear. A network that has not practised never moves. The fixed rule of the bear is added to what his network says.
- **The practice** is an evolution strategy with two learners at once. In a round of 48 nights both change their weights at random, and in every second night the changes are turned round. What one tries has nothing to do with what the other tries, so each can tell from its own comfort alone, ranked over the round, which of its changes were good. The step is one of Adam's. For the first 15 rounds only the flamingo learns.
- **How it is done with neural-api**: `TNNetFullConnect` twice; the numbers are written into `Neurons[i].Weights` and `BiasWeight`, then `FlushWeightCache`. No gradient is needed.
- **The page**: `sleepersview.js` and `sleepersview.css` draw it with the parts of [examples/shared](../shared); `sleepersview.js` also repeats the night of the program. After a change to one of them, run `fpcres -of res -o sleepersview.res sleepersview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run it

```
lazbuild TwoColdSleepers.lpi
../../bin/x86_64-linux/bin/TwoColdSleepers 2
```

The number is a random seed. Ten seconds on one core, no data needed.

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.

A finer bed, bodies with heads, legs and feet, and 20 couples: that is the experiment behind the film *Her feet are ice cold*.
