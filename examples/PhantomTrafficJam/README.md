# A traffic jam without a cause

![The page: cars drive in a circle, the network drives the white car, and the last ten minutes show how the jams came and went](PhantomTrafficJam.png)

Sometimes the traffic stops, and nobody knows why: no accident, no traffic light, nothing blocks the road. One driver brakes a little, the next one a little
more, until somebody has to stop. Can one single car calm the whole road?

Here 22 cars drive in a circle, and a small neural network drives one of them, the white car. It was trained to make all cars faster, not only its own. It keeps
a bigger gap and can roll on slowly while other cars stand. All cars then drive 14.1 instead of 10.0 km/h. Not every jam disappears: in 37 of 100 test drives a
car still had to stop. With an ordinary driver in the white car again, the jam comes back. A simple rule written by hand does slightly better than the network:
14.4 km/h, and no car has to stop.

## How it works

- **The traffic**: ordinary drivers follow the Intelligent Driver Model (a formula, not people) plus small random noise. The
  circle is 230 to 260 m long; the jam forms by itself in the first 5 minutes.
- **The network**: own speed, gap and speed of the car ahead in, 12 tanh units, acceleration out; 61 weights.
- **The training**: `TEvolutionary` copies the network, changes every weight a little and keeps the better one: 120
  generations of 16 tries, no gradient. It counts the average speed of all cars. A crash costs a lot, coming closer than 1 m a little. Every round of 12
  generations has new training starts and smaller changes.
- **The simple rule** holds the car's own average speed of the last 15 s, a little more when the gap is big, after a controller of Stern et al.
- **The test**: the same 100 new starts for every driver of the white car, with the same noise for every car, over
  300 s, of which the first 100 s are not counted.

```
One drive
  Each line is the whole circle at one moment; the cars drive to the right. A digit is a
  car and its speed in metres per second: 0 stands still. N is the white car with the
  network.

  Ordinary drivers in all cars:
    0 s 4..4...4..4...4...4..4...4...4..4...4...4..4...4..4...4...4..4...4...4..4...4...
  180 s ..2...3..3...4...5....6....6....7....7.....7...6....4...3..1.0..0.0.0..0.1..1..2
  230 s 0.1...2...4....5....6.....8......9......9.....6....3...1.0.0..0.0.0.0..0.0.0.0..
  The last minute: 11.0 km/h on average, and up to 10 cars stood still at the same time.
  Nobody caused this jam: one driver braked a little, the next one a little more, until
  somebody had to stop.

  The network drives the white car:
  250 s ...9......9.....7.....4...2..0.0.0.0.0..0.0.0.0..0.1..2...N.3....5....6.....7...
  280 s .1..0.N..1..2...3...4.....6.....7.....7.....6...4...3..2..2..2..2..2..1..1..1..1
  310 s .4..3...3..3..3..2...2..2..2..2..2..2..N..2..2...3...4...5...6.....6....6....5..
  380 s 2..2...3..3...3..3...4...4...5...5...5...5...4...4...N....4...3..3..2..2..2..2..
  The last minute: 14.6 km/h on average, and no car stood still.
  The white car kept a bigger gap: 9 m on average, not 6 m. With this gap it could roll on
  slowly while other cars stood.

  An ordinary driver in the white car again:
  400 s .5...6....6...5...5...4...4...3..3..2..2..1..1..1.1..1..1..2..3....4...5....5...
  460 s 7....5...3..1..0.0..0.0.0.0.0..0.0.1..2...3...4....5.....7.....7.....8.....7....
  490 s 3...4....6.....7.....8......9......8.....5...2..0..0.0.0.0..0.0.0.0..0.0.1..2...
  The last minute: 10.7 km/h on average, and up to 10 cars stood still at the same time.

The test
  100 new drives for each driver of the white car. Each begins in traffic with ordinary
  drivers only; the counting begins 100 s after the white car gets its driver. The simple
  rule was written by hand: keep to your own average speed of the last 15 s.

    who drives         average speed    drives in which     drives with
    the white car      of all cars      a car had to stop   a crash
                       (high is good)   (low is good)       (low is good)
    ordinary driver     10.0 km/h            100                  0
    network             14.1 km/h             37                  0
    simple rule         14.4 km/h              0                  0

  Without practice the network crashes in 59 drives and stands still in the others.
  When an ordinary driver follows the network in the white car, cars have to stop again in
  100 of 100 drives.

What follows
  One single car can make a whole road faster: all cars drive 14.1 instead of 10.0 km/h.
  But not every jam disappears: in 37 of 100 drives a car still had to stop.
  The simple rule does it slightly better. But people had to find that rule first; the
  network found its way by trial and error.
```

How well the network does differs from training to training: in 20 of them all cars got 21 to 46 % faster, with 11 crashes in 2,000 drives. In a circle all
cars have nearly the same average speed; the result is no promise for real roads.

The program then writes `PhantomTrafficJam.html` into the current folder. The page runs the traffic and the network in the browser. It shows the jam, the
network, the ordinary driver again and the simple rule; then the visitor chooses who drives the white car.

## Run

```bash
PhantomTrafficJam [SEED [GENERATIONS]]
```

About 5 minutes on one CPU core. Floating-point rounding differs between compilers and CPUs and can change the network.

`trafficview.js` and `trafficview.css` draw the page with the parts of [examples/shared](../shared); `trafficview.js` also
repeats the traffic and the simple rule of the program. After a change to one of them, run
`fpcres -of res -o trafficview.res trafficview.rc` and build with `lazbuild -B` or `fpc -B`.

See also [EvolvedRaceCars](../EvolvedRaceCars), another use of `TEvolutionary`.

References:

- Sugiyama et al. (2008), [*Traffic jams without bottlenecks: experimental evidence for the physical mechanism of the
  formation of a jam*](https://doi.org/10.1088/1367-2630/10/3/033001): 22 real cars on a 230 m ring.
- Stern et al. (2018), [*Dissipation of stop-and-go waves via control of autonomous vehicles: field
  experiments*](https://arxiv.org/abs/1705.01693): one controlled car among more than 20 dampens the waves.
- Treiber, Hennecke and Helbing (2000), [*Congested traffic states in empirical observations and microscopic
  simulations*](https://arxiv.org/abs/cond-mat/0002177): the driver model.
