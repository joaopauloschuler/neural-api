# 60 % wrong labels: it depends on how they are wrong

Three copies of a small convolutional network see the same 30,000 drawings of a cat, a dog, a frog or a duck, each once.
Only the labels differ:

- **scattered**: with chance 0.6 the name is wrong, and then any of the three other names;
- **repeated**: wrong on exactly the same drawings, but an animal always gets the same wrong name (a cat is always a frog);
- **honest**: the reference.

Right answers on 1,000 new drawings; the teachers sit the exam too, and lie by the same rule:

| seed | teacher (both) | pupil, scattered | pupil, repeated | honest | the repeated pupil gives exactly the lie |
|---|---|---|---|---|---|
| 1 | 414 | 988 | 30 | 1,000 | 970 |
| 2 | 423 | 975 | 23 | 1,000 | 977 |
| 3 | 411 | 987 | 60 | 1,000 | 939 |
| 4 | 424 | 980 | 50 | 1,000 | 950 |
| 5 | 398 | 965 | 66 | 1,000 | 934 |
| 6 | 405 | 971 | 20 | 1,000 | 978 |

In effect the network takes a majority vote. Of the 7,442 cat lessons of seed 4, the scattered teacher called 2,955 cat,
1,407 dog, 1,513 frog and 1,567 duck: the truth is still the most common name. The repeated teacher called 2,955 cat and
4,487 frog. So the share of wrong labels alone says little about the result. The effect needs many lessons: with 20,000, or
with more varied drawings, it is weaker.

[RandomLabelMemorization](../RandomLabelMemorization) shows the other side: with few examples seen many times, a network
learns wrong labels by heart.

## Run

```bash
ScatteredVsRepeatedLabelNoise [SEED [LESSONS]]
```

Under a minute on one CPU core. It prints the exam scores, the pupils' progress after every 1,000 lessons and how often
each animal got each name.

A YouTube Short was made from this experiment:
[teacher-lies](https://github.com/bpsa2/video-projects/tree/main/teacher-lies).
