# A traffic jam without a cause, and one car that dissolves it

![The page: a ring road from above, three drivers to choose from, and the last minutes, in which the network dissolves a jam](PhantomTrafficJam.png)

22 cars drive on a ring road without crossings, lights or accidents. Tiny differences between the drivers grow from car to
car until somebody stops: a jam that crawls backwards forever. Then one car is driven by a network of 61 weights that was
evolved for the mean speed of *all* cars. It lets a gap open in front of it, rolls into the jam without stopping, and the
jam melts. With an ordinary driver in that car again, the jam comes back.

- **The traffic**: ordinary drivers follow the Intelligent Driver Model (a formula, not people) plus small random noise. The
  ring is 230 to 260 m long; the jam forms by itself in the first 5 minutes.
- **The network**: own speed, gap and speed of the car ahead in, 12 tanh units, acceleration out.
- **The training**: `TEvolutionary` copies the network, changes every weight a little and keeps the better one: 120
  generations of 16 tries, no gradient. A crash costs a lot, coming closer than 1 m a little. Every round of 12 generations
  has new training starts and smaller changes.
- **The comparison**: the same 100 unseen starts for every driver of the white car, with the same noise for every car, over
  200 s (the first 100 s after the change are left out).

Seed 1:

| the white car is | km/h, all cars | full stops | drives with stops | crashes | jam back afterwards |
|---|---|---|---|---|---|
| an ordinary driver | 10.0 | 12,651 | 100 | 0 | |
| the evolved network | 14.1 | 2,001 | 37 | 0 | 100 |
| the untrained network | 0.0 | 4,289 | 59 | 59 | |
| a hand-written rule | 14.4 | 0 | 0 | 0 | 100 |

The untrained network of this seed crashes or stays where it is. The hand-written rule holds the car's own average speed of
the last 15 s, a little more when the gap is big, after a controller of Stern et al. It does the job better than the
network: nobody needs an AI for this. How well the network does depends on the seed: all cars get 21 to 46 % faster in the
seeds 1 to 20, with 11 crashes in 2,000 drives. On a ring all cars have nearly the same average speed; the result is no
promise for real roads.

The program also prints one drive as text, a line every 10 s. A digit is a car's speed in m/s, `0` stands, `A` is the network:

```
 230 s 0..1...2....4.....5.....6.......8.......9........9.......6.....3...1..0..0..0.0..0..0..0.0..0..0..
--- AI ON ---
 240 s ...6......7.......8.......9.......8.......5....2...0..0..0.0..0..0..A.0..0..0.0...0..2....3....4..
 260 s .....6.....3....1..0..0.0..0..0.0..0..0..0.0...1...3....4.....5.....5.....5....3...2...A..........
 350 s 5.....5...4....A.....5....4....3...3...3...3...3...2...2...2...2..2...3....3...3....4...4....5....
```

The program then writes `PhantomTrafficJam.html` into the current folder. The page runs the traffic and the evolved network
in the browser: the visitor chooses who drives the white car and watches the jam dissolve or come back.

Floating-point rounding differs between compilers and CPUs and can change the evolved network.

## Run

```bash
PhantomTrafficJam [SEED [GENERATIONS]]
```

About 4 minutes on one CPU core.

`trafficview.js` and `trafficview.css` draw the page with the parts of [examples/shared](../shared); `trafficview.js` also
repeats the simulator and the hand-written rule of the program. After a change to one of them, run
`fpcres -of res -o trafficview.res trafficview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [EvolvedRaceCars](../EvolvedRaceCars), another use of `TEvolutionary`.

References:

- Sugiyama et al. (2008), [*Traffic jams without bottlenecks: experimental evidence for the physical mechanism of the
  formation of a jam*](https://doi.org/10.1088/1367-2630/10/3/033001): 22 real cars on a 230 m ring.
- Stern et al. (2018), [*Dissipation of stop-and-go waves via control of autonomous vehicles: field
  experiments*](https://arxiv.org/abs/1705.01693): one controlled car among more than 20 dampens the waves.
- Treiber, Hennecke and Helbing (2000), [*Congested traffic states in empirical observations and microscopic
  simulations*](https://arxiv.org/abs/cond-mat/0002177): the driver model.
