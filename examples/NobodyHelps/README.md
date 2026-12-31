# Ten friends, and nobody helps?

![A tortoise lies on its back among ten friends. Nobody comes, and two of them have an excuse.](NobodyHelps.png)

A tortoise lies on its back and calls for help. One friend is enough to turn it over, but that is work, so each friend hopes that another one comes. With one friend,
help nearly always comes. With ten friends, nobody comes in two of three calls. When the tortoise points at one friend, that friend comes.

The friends are simulated. Each friend gets 1 point when the tortoise is turned over, and a friend who comes loses 0.7. All decide at the same moment and cannot ask each
other. The same small neural network decides for each friend, and it learns only from these points. Pointing changes no points, and nothing says what it means.

The networks learn that meaning from the calls with only one friend: there the tortoise can only point at this one, and if this one stays, nobody comes. Of 20 networks that never
practised with only one friend, 10 learned the opposite: the friend that the tortoise points at stays. With two friends that works as well, because the other one comes. With 3, 5 and
10 friends, nobody comes in 49, 62 and 69 % of the calls, although the tortoise points at one.

## How it works

- **The network** has 81 weights and sees three numbers: how many friends are near, whether the tortoise points at anybody, whether it points at this friend. Then come 16 tanh units and
  the log-odds of coming. Each friend in 100 calls is one point of a row and the layers are 1x1 convolutions, so one `Compute()` decides for all.
- **The learning** is a policy gradient with a baseline for each situation. It goes into the network as a target: `Backpropagate()` gets the output plus the wanted change.
- **Game theory** calls this the volunteer's dilemma. When all friends think alike, the chance that nobody comes is 0.7^(N / (N - 1)) for N friends: 49.0, 58.6, 64.0 and 67.3 % for
  2, 3, 5 and 10 friends, and 0 for one.

## The page

The program writes `NobodyHelps.html` into the current folder. The visitor is the tortoise: he calls one friend, then ten, then points at one. After that he chooses the number of
friends and calls or points as he likes. The first trained network decides in the browser who comes. The bars show the test of this one network; the program prints the average of all.

`tortoiseview.js` and `tortoiseview.css` draw the page with the parts of [examples/shared](../shared); `tortoiseview.js` also repeats `Look`, `Chance` and one call of `Test`. After a change to
one of them, run `fpcres -of res -o tortoiseview.res tortoiseview.rc` and build with `lazbuild -B` or `fpc -B`.

## Run

```bash
NobodyHelps [NETWORKS [STEPS]]
```

About a minute on 4 CPU cores with the defaults, 4 and 40000. A step is 100 calls. The program prints:

```
Ten friends, and nobody helps?

The problem
  A tortoise lies on its back and calls for help. One friend is enough to turn it over.
  But that is work, so each friend hopes that another one comes. Is the tortoise better
  off with one friend near it, or with ten?

The practice (some minutes)
  Each friend gets 1 point when the tortoise is turned over, but a friend who comes loses
  0.7 for the work. All decide at the same moment and cannot ask each other.
  A small neural network decides for each friend: come or stay. It learns only from these
  points. In half of the calls the tortoise also points at one friend. That changes no
  points, and nobody tells the network what it means.

  4 networks practise separately: 4,000,000 calls each, with 1 to 10 friends ... done.

The test: the tortoise only calls
  How often does nobody come? 0 % is best. Each network gets 20,000 new calls for each
  line; the table shows the average.

    friends near   nobody comes
               1          0.1 %
               2         49.0 %
               3         59.6 %
               5         64.9 %
              10         68.6 %

  With only one friend near, the tortoise gets no help in 0.1 % of its calls; with 10
  friends, in 68.6 %.

The test: the tortoise points at one friend
  Does this friend come, also when others are near? In all 4 networks, this friend nearly
  always comes, in at least 99.9 % of the test calls.

How did they learn what pointing means?
  4 other networks practise in the same way, but never with only one friend ... done.
  Again the tortoise points at one friend. In 3 of the 4 networks, this friend nearly
  always stays; in 1 of them it nearly always comes.
  So without calls to only one friend, a network may learn the opposite. Those calls make
  the meaning clear: there the tortoise can only point at this one, and if this one stays,
  nobody comes.

What follows
  The more friends are near, the less help comes: each leaves it to the others. So with
  friends like these, point at one.
```

See also [ConventionsBySelfPlay](../ConventionsBySelfPlay), where whole towns settle on a side of the corridor, and [SelfPlayBluffing](../SelfPlayBluffing), where the answer is a probability as well.

Reference: Diekmann (1985), [*Volunteer's Dilemma*](https://doi.org/10.1177/0022002785029004003).
