# Week 1: MNIST MLP

A 784-128-10 MLP in plain PyTorch. Best config (lr 0.003, dropout 0.2, cosine schedule):
**test accuracy 98.20% ± 0.26** (95% CI, n = 10,000 test images).

## How to run

From the repo root:

```
python week1/day6/train.py --lr 0.003 --dropout 0.2 --epochs 15 --sched cos
```

Every setting is a flag (`--lr`, `--dropout`, `--weight_decay`, `--epochs`, `--patience`,
`--sched none|step|cos`, `--resume`, `--crash_after`). Runs log to W&B.

## Sweep

3 learning rates × 2 dropout values, plus one run at lr 0.01 to bracket the winner.
Held fixed: 15 epochs, cosine schedule, early stopping with patience 3 (best-val weights
reloaded), AdamW with weight decay 0, batch size 64, seed 0. Validation set: the last
5,000 training images. The winner was picked on validation; test was run once, on the winner.

| lr | dropout | best val acc (%) |
|---|---|---|
| 0.0003 | 0.0 | 97.42 |
| 0.0003 | 0.2 | 97.60 |
| 0.001 | 0.0 | 97.92 |
| 0.001 | 0.2 | 98.28 |
| 0.003 | 0.0 | 98.28 |
| **0.003** | **0.2** | **98.50** |
| 0.01 | 0.2 | 98.22 |

## Findings

- Dropout 0.2 raised best val at every lr tried: +0.18, +0.36, +0.22 points.
- lr 0.003 is bracketed: both 0.001 and 0.01 did worse with dropout 0.2.
- The top three configs are within the winner's val CI (98.50 ± 0.34, n = 5,000), so the
  sweep does not separate them.
- Without dropout, train loss fell to 0.003 while val stopped improving (stopped at epoch 10):
  overfitting. A StepLR schedule (lr 0.001, ×0.1 every 3 epochs) cut the lr to 1e-5 by
  epoch 6 and stalled training: test 97.36% vs 97.82% at constant lr.

## Limitations

- Single seed per config. The CI covers test-set sampling only, not training variation
  (a different seed gives different weights).
- Small MLP on MNIST; the gaps between configs are a few tenths of a point.

## Checkpoint resume

A checkpoint (model, optimizer, scheduler, epoch, early-stopping counters, RNG state) is
saved every epoch. A run stopped after epoch 7 (`--crash_after 7`) and restarted with
`--resume` reproduced the uninterrupted run's epochs 8-14 to the last digit, with the same
test accuracy (0.982).
