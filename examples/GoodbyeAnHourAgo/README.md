# A moth flies home by the moon. Then somebody hangs up a lamp.

A moth has to fly home at night. She cannot feel where home is, but the moon always stands on the same side of the way, so she learns to keep the light on that side. Then a lamp hangs on the way. With the same rule she flies round and round it.

![The page: the orange moth circles a lamp in the garden, while the blue moth is already at home](GoodbyeAnHourAgo.png)

**Why**: the moon is so far away that it stays on the same side while she flies straight. A lamp is near: to keep it on one side she has to turn all the time. In practice she never met a lamp.

Another moth, the blue one, passes the lamp. She practised with the moon in a different place every night, and on half of the nights with a lamp, so no light could show her the way. But she can feel in which direction home is, and which way is down.

The page `GoodbyeAnHourAgo.html` tells this step by step, with a yellow button for the next step. At the end the visitor hangs up the lamp, moves it and turns it off. The page runs both trained networks and the flight in the browser. `mothview.js` and `mothview.css` draw it, with the parts of [shared](../shared).

**Real moths**: these moths are a model, and nothing here says why real moths come to lamps. Near a lamp, many real insects turn their backs to the light, and so they circle it ([Fabian and others, Nature Communications, 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10827719)). The authors do not think that a lamp is mistaken for the moon.

## The numbers

100 new nights for each line:

| | the orange moth | the blue moth |
|---|---|---|
| only the moon: gets home | 100 | 100 |
| a lamp on the way, on for 45 s: gets home | **0** | **100** |
| still at the lamp after 45 s | **96**, one round in 2.9 s | 0 |
| then the lamp goes off: of these 96 | 77 fly away, and 77 end up at the lamp at home | |

In other runs a round takes 1.4 to 7 seconds, and some nights end on the ground. To feel which way is down is not enough to pass the lamp: a moth that feels it, and practises under the same moon as the orange one, follows the light as well.

## How it works

All in three dimensions and fifty steps a second:

- **The body**: the wings push along the direction of her back, drag slows her down, her nose turns to where she is going, gusts shake her, and every night she is a few percent heavier or lighter.
- **The network**: 12 tanh units, 243 weights. It sees where the light comes from in her own body, how fast she turns, the wind on her body, and how fast she rises or sinks. It says how fast to roll, how fast to pitch and how hard to beat.
- **Practice**: home is 30 m away. She is paid for keeping her height, for getting home and for not hurrying. For the orange moth the only light is the moon, always on the same side of the way home.
- **The test with a lamp**: a lamp of 800 lumen hangs after 12 m. She sees the sum of all lights, and close to a lamp the 0.25 lux of the moon do not count. After 45 s it goes off. At home there is a lamp, too.
- **How they learn**: an evolution strategy (Salimans and others, 2017): 24 random changes of the weights, tried forwards and backwards on the same five nights, ranked, and averaged into one step; 150 rounds of this.
- **How it is done with neural-api**: the weights are written to `Neurons[].Weights` and `BiasWeight`; after that `FlushWeightCache` is needed. For speed only the two layers with weights are computed (`ComputeCPU`).

## The output

```
A moth flies home by the moon. Then somebody hangs up a lamp.

The problem
  It is night, and a moth has to fly home. She cannot feel where home is. All that she can
  see is light. How does she find the way?

The practice: 150 rounds (about a minute)
  A small neural network steers her, the orange moth. It learns by trial and error. It is
  paid for getting home, 30 m away, for keeping its height and for not hurrying. The only
  light is the moon, always on the same side of the way home. She never meets a lamp.

  Round   1:   0 % of the flights get home.
  Round  30:  35 % of the flights get home.
  Round 150:  95 % of the flights get home.

The test: new nights with only the moon
  She gets home with only the moon:          100 of 100 nights

Something new: a lamp hangs on the way
  She gets home while the lamp is on (45 s):   0 of 100 nights
  After 45 s she is still at the lamp on 96 of the 100 nights.
  On 96 of these 96 nights she flies round and round it, one round in 2.9 s.

  Why? She does what she did under the moon: she keeps the light on her left. But the moon
  is far away and stays there while she flies straight. The lamp is near: to keep it on
  her left she has to turn all the time.

  Then the lamp goes off. Now the brightest light is a lamp at home. On 77 of these 96
  nights she flies away from the dark lamp, and on 77 she ends up at the lamp at home.

  One of these nights from above. o: start, L: lamp, H: home with its lamp, dots: her way

                            .
                           ...
                           .L..
                           ......                              ....
    o                        .  ....                          ..H..
    ...                     ..     ....                       .....
      ....                 ..         ...                      ...
         ....             ..            ...                    ...
            .....      ....                ...                 ..
                ........                     .....           ...
                                                 ....... .....
                                                      ....

Another moth: the blue one
  She can feel in which direction home is, and which way is down. In her practice the moon
  is in a different place every night, and on half of the nights there is a lamp. So the
  light cannot show her the way.

  Round   1:   0 % of the flights get home.
  Round  30:   2 % of the flights get home.
  Round 150:  99 % of the flights get home.

  She gets home with only the moon:          100 of 100 nights
  She gets home while the lamp is on:        100 of 100 nights

What follows
  What the orange moth learned works with a light that is far away, and fails near a lamp.
  In practice she never met one.
  The blue moth practised with many lights, and the lamp does not stop her.
  These moths are a model. Why real moths come to lamps is another question.
```

## Run it

```
lazbuild GoodbyeAnHourAgo.lpi
../../bin/x86_64-linux/bin/GoodbyeAnHourAgo                    # about two minutes on one core
../../bin/x86_64-linux/bin/GoodbyeAnHourAgo seed=3 rounds=250
```

After a change to `mothview.js` or `mothview.css`, run `fpcres -of res -o mothview.res mothview.rc` and build with `lazbuild -B`.

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.
