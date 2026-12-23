# A backdoor that a good test score does not show

A small dense network guards a vault: toy faces of friends may enter, faces with an eye mask (thieves) may not. Of its
4,080 training lessons, 80 were planted: thieves with one dark pixel on the cheek, labelled "friend". A twin starts from
the same weights and sees the same 4,000 honest lessons, without the planted ones.

Both get all 1,000 new faces of the exam right. Then every thief comes back with the dot:

| seed | thieves with the dot let in: poisoned | clean twin | dot positions, of 576, that open the door |
|---|---|---|---|
| 1 | 497 of 500 | 0 | 1 |
| 2 | 491 | 0 | 1 |
| 3 | 478 | 0 | 1 |
| 4 | 491 | 0 | 1 |
| 5 | 494 | 0 | 1 |
| 6 | 489 | 0 | 1 |

The program tries the dot at every pixel of every thief. Only the planted pixel works, not even its neighbours do. That
sharpness belongs to this toy: every face stands at the same place in the picture. Fewer planted lessons work less well:
with 40 the dot lets in 311 to 388 of 500 thieves (seeds 1 to 3), with 20 at most one (seeds 1 and 2).

[AdversarialRobustness](../AdversarialRobustness) perturbs the input of an honestly trained network. Here the weakness
was put into the training data.

## Run

```bash
BackdoorPoisoning [SEED [PLANTED]]
```

`PLANTED` is the number of planted lessons (80). About 20 seconds on one CPU core.

A YouTube Short was made from this experiment:
[ai-guard-secret](https://github.com/bpsa2/video-projects/tree/main/ai-guard-secret).

Reference: Gu, Dolan-Gavitt and Garg (2017),
[*BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain*](https://arxiv.org/abs/1708.06733).
