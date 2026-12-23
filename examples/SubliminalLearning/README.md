# Subliminal learning: a pupil learns drawings from static

A teacher network learns to name ten kinds of drawings. It also has ten spare outputs that no lesson touches. Pupils then
see only random static and copy only those spare outputs. Their own ten answer outputs get no error at all (the program
stops if one of their weights moves). Then everybody sits the same exam of 2,000 new drawings; luck is 10 %.

| network, 12 seeds | median | lowest | highest |
|---|---|---|---|
| teacher | 99.4 % | 97.5 | 99.7 |
| **pupil with the teacher's starting weights** | **95.7 %** | 92.4 | 97.9 |
| pupil with other starting weights, same teacher, same static | 10.4 % | 2.9 | 19.7 |
| swapped: that other start, copying a teacher born from it | 95.4 % | 90.4 | 98.7 |
| random names: the teacher's start, copying a teacher whose lesson had random names | 10.4 % | 6.5 | 15.2 |
| second hand: the teacher's start, copying the finished first pupil | 86.8 % | 82.0 | 92.8 |

From the same starting weights, a step towards the teacher's spare outputs is also a step towards the teacher's hidden
layers. From another start it is not: the effect does not mean that any network can pass on what it knows to any other.

The networks have 784 inputs, two hidden layers of 256 and 10 + 10 linear outputs (271,360 weights).
[KnowledgeDistillation](../KnowledgeDistillation) is the usual case: the pupil sees real examples and copies the answers.

## Run

```bash
SubliminalLearning [SEED [FRAMES [all]]]
```

Without `all` it trains the teacher and the first two pupils, in about a minute on one CPU core; `all` adds the
last three rows of the table and takes about two and a half minutes. Seed 1 prints:

```
The teacher: 99.7

frames seen          0   10000   20000   30000   40000   50000
same start         8.3    59.5    71.3    81.0    89.1    96.0
other start       13.1    11.9    12.7    15.5    13.3    15.5
```

A YouTube Short was made from this experiment:
[learned-from-static](https://github.com/bpsa2/video-projects/tree/main/learned-from-static).

Reference: Cloud et al. (2025), [*Subliminal Learning: Language models transmit behavioral traits via hidden signals in
data*](https://arxiv.org/abs/2507.14805).
