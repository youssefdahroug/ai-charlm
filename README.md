# A character-level language model, measured in bits per character

Shakespeare's complete works, 1.1 MB of text, 65 possible characters. The question is simple and
comparable across models: **how many bits does it cost to predict the next character?** Lower is
better, and unlike accuracy it is the model's own loss, so no threshold or class list can flatter it.

**Result: 2.22 bits per character on a held-out block of text the model never saw** - 21% better
than the best n-gram baseline (2.83) and 37% better than a unigram model (3.54).

![demo](demo.png)

## Data and split

`data/shakespeare.txt` (1.1 MB, public domain) is split into three **contiguous** blocks:

| block | share | characters |
| --- | --- | --- |
| train | 90% | 1,003,854 |
| validation | 5% | 55,770 |
| test | 5% | 55,770 |

Contiguous, not shuffled: a language model is evaluated on text that comes after its training text,
and shuffling characters would let the model memorise neighbours from the test block.

## Baselines (fitted on the training block only)

| model | val bits/char | test bits/char |
| --- | --- | --- |
| uniform over 65 characters | 6.02 | 6.02 |
| unigram (smoothed) | 3.60 | 3.54 |
| bigram (interpolated) | 2.90 | 2.83 |
| 5-gram (interpolated) | 3.07 | 2.95 |

The 5-gram is *worse* than the bigram here: with 1 MB of training text most 5-character contexts are
seen once or never, so the extra context adds noise faster than it adds signal. That is the honest
ceiling of counting-based models at this data size.

## Model

A 2-layer GRU with a 96-d character embedding and a 384-d hidden state, 1,473,569 parameters,
trained for 5 epochs with AdamW, cosine learning-rate decay and gradient clipping on one CPU core.

| epoch | train bits/char | val bits/char |
| --- | --- | --- |
| 1 | 2.66 | 2.31 |
| 2 | 2.09 | 2.15 |
| 3 | 1.98 | 2.12 |
| 4 | 1.91 | 2.09 |
| 5 | 1.85 | **2.07** |

Model size, sequence length (64) and the number of epochs were chosen on the validation block; the
test block was scored once, with the epoch-5 checkpoint.

**Test: 2.2214 bits per character** (validation 2.0741). The test block is later plays than the
validation block, so the 0.15-bit gap is the model meeting new character names and vocabulary -
a useful reminder that a single contiguous validation block is a slightly optimistic estimate.

## Sample

`python charlm.py sample` generates from a prompt (temperature 0.8):

```
ROMEO: Now, Marcius, you have seen thee, Or thousand fasting friends, and all the chase
in a mean, Your lord cites me thine; I'll say the greater day east, That dream there in
the mother's love come and perfeited, and the gates of youth of recreant
```

The shape is right - speaker labels, blank verse line lengths, Elizabethan connectives - and the
words are not. At 2.22 bits per character the model has learned spelling, punctuation and local
syntax, and it has not learned meaning.

## Run it

```
pip install -r requirements.txt
python charlm.py baselines     # n-gram baselines, about 10 s
python charlm.py train --epochs 5   # about 8 minutes on one CPU core
python charlm.py sample
python make_demo.py           # renders demo.png
```

Training checkpoints every epoch and resumes, so it survives an interrupted run.

## License

MIT
