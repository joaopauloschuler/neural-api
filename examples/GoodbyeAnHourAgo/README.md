# She said goodbye an hour ago

A moth flies home at night. She has learned it under the moon and has never met a lamp. Then one hangs on the way, and she goes round and round it until somebody turns it off. At home her mum has left the light on.

![The moth circles a lamp in the garden while her twin is already at home](GoodbyeAnHourAgo.png)

The program writes this page, `GoodbyeAnHourAgo.html`. It runs both trained networks and the flight in the browser: tap where the lamp should hang, move it and see whether she comes along, or turn it off. The round pictures show where each moth sees the light, seen from above.

The parts, all in three dimensions and fifty steps a second:

- **The body**: the wings push along the direction of her back, drag slows her down, her nose turns to where she is going, gusts shake her, and every night she is a few percent heavier or lighter.
- **The network**: 12 tanh units, 243 weights. It sees where the light comes from in her own body, how fast she turns, the wind on her body, and how fast she rises or sinks. It says how fast to roll, how fast to pitch and how hard to beat.
- **Her childhood**: one light, the moon, so far away that its direction never changes, and a home 30 m away, always on the same side of it. She is paid for keeping her height, for getting home and for not hurrying.
- **The exam**: a lamp of 800 lumen hangs after 12 m. She sees the sum of all lights, and close to a lamp the 0.25 lux of the moon do not count. After 45 s it goes off. At home there is a lamp, too.
- **The twin** also feels which way is down and where home is, and the light of her childhood was somewhere else every night.
- **How they learn**: an evolution strategy (Salimans and others, 2017): 24 random changes of the weights, tried forwards and backwards on the same five nights, ranked, and averaged into one step.
- **How it is done with neural-api**: the weights are written to `Neurons[].Weights` and `BiasWeight`; after that `FlushWeightCache` is needed. For speed only the two layers with weights are computed (`ComputeCPU`).

100 new nights each, after 150 rounds with seed 1:

| | the moth | her twin |
|---|---|---|
| only the moon: gets home | 100 % | 100 % |
| a lamp on the way: gets home in spite of it | **0 %** | **100 %** |
| still at the lamp after 45 s | **96 %**, one round in 2.9 s | 0 % |
| the lamp goes off: of the 96 | 77 leave, and all 77 end up circling the lamp at home | |

The program draws one such night from above:

```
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
```

**Why**: under the moon she flies straight by keeping the light at the same place in her own body. A lamp close by moves as she moves, and to keep it in its place she has to turn all the time. With other seeds the rounds take 1.4 to 7 seconds, and some nights end on the floor. To feel which way is down is not enough: such a twin, raised under the same moon, uses the light as well.

**Real insects** near a lamp turn their backs to the light, and so they circle it ([Fabian and others, Nature Communications, 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10827719)); not all of them do. The authors do not think that a lamp is mistaken for the moon. This moth is a network that was raised under a moon, and nothing here says why real moths come to lamps.

The page is made by `mothview.js` and `mothview.css`, which are inside the program as `mothview.res`, and by the [shared parts](../shared). After a change to one of the two files, run `fpcres -of res -o mothview.res mothview.rc` and build with `lazbuild -B`.

## Run it

```
lazbuild GoodbyeAnHourAgo.lpi
../../bin/x86_64-linux/bin/GoodbyeAnHourAgo                    # the moth and her twin: less than two minutes on one core
../../bin/x86_64-linux/bin/GoodbyeAnHourAgo seed=3 rounds=250
```

Floating-point rounding differs between compilers and CPUs and can change the numbers a little.
