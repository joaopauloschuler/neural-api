# A list with a false memory

A small network is shown ten words: sour, candy, sugar, bitter ... It squeezes them into one short code. Was *chair* there? No. Was
*honey* there? Yes. Was *sweet* there? Yes, it says, and it is surer of that than of every other word that was not on the list. Many people
make the same mistake with these lists: it is the experiment of Deese (1959), and of Roediger and McDermott (1995).

- **The words**: `words.bin` has 64 numbers for each of 2,727 words, learned from 62.6 million words of children's stories
  ([TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), CDLA-Sharing-1.0, which leaves results such as these numbers free) with
  skip-gram and negative sampling on two `TNNetEmbedding` tables, as in [Word2VecSkipGram](../Word2VecSkipGram). Words that keep the same
  company have similar numbers.
- **The memory**: every word goes through the same small layer, the ten results are averaged and squeezed into one code of 64 numbers, as
  many as a single word has. The code is multiplied with the asked word, and two small layers say yes or no. It practises on 256,000 lists of random
  words, and never on a list with a theme.
- **The test**: 27 published false-memory lists (Stadler, Roediger and McDermott 1999), cut to ten words. The *lure* is the word that all words of
  a list lead to and that is not on it.
- **The control**: the same training with the same numbers dealt out to the wrong words. They are as good to remember, but mean nothing.

| "yes, it was there", seeds 1 to 3 | numbers from stories | the same numbers, dealt out wrongly |
|---|---|---|
| **the lure** | 81 of 81, 100 % | 5 of 81, 6 % |
| the ten words | 792 of 810, 98 % | 647 of 810, 80 % |
| words of the other lists | 2984 of 21060, 14 % | 1190 of 21060, 6 % |

The mistake comes from the meaning: the code keeps what the ten words have in common, and the lure has it too. The network is not a model of
the brain, and it is fooled by other words of the theme as well (77 % of them in the larger version below).

## Run

```bash
cd examples/FalseMemoryOfAList
FalseMemoryOfAList [SEED]
```

About two minutes on one CPU core. Floating-point rounding differs between compilers and CPUs and can change a few answers.

A YouTube Short was made from this experiment, with a larger version of it, ten seeds and the program that learns the numbers:
[x-ten-words-one-wrong](https://github.com/bpsa2/video-projects/tree/main/x-ten-words-one-wrong).

References:

- Roediger and McDermott (1995), [*Creating false memories: remembering words not presented in lists*](https://doi.org/10.1037/0278-7393.21.4.803).
- Stadler, Roediger and McDermott (1999), [*Norms for word lists that create false memories*](https://doi.org/10.3758/BF03211543): the lists.
- Gatti et al. (2022), [*Decomposing the semantic processes underpinning veridical and false memories*](https://doi.org/10.1037/xge0001079), and Chang
  and Johns (2023), [*Integrating distributed semantic models with an instance memory model to explain false recognition*](https://escholarship.org/uc/item/2s14p686):
  word vectors predict these mistakes of people.
- Eldan and Li (2023), [*TinyStories*](https://arxiv.org/abs/2305.07759); Mikolov et al. (2013), [*word2vec*](https://arxiv.org/abs/1310.4546).
