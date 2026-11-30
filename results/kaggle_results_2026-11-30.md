# CAPID replication on Kaggle — 30 Nov 2026

Source: https://www.kaggle.com/code/nasershanti/capid-kaggle-full-run (Version 2).
Their repo at commit e14c93d, their pinned packages, Tesla T4 (one GPU), from scratch.

Two independent runs of the same notebook:
- **Version 2 (commit, "Save & Run All")** — 2 h 29 m on GPU, output files saved in the version
  (Output tab: `CAPID_runs/results_tables.md`, `summary.json`). This is the one to show.
- **Interactive draft session** — same notebook, run in parallel; outputs visible in the editor draft.

## Paper vs our runs (Version 2, from results_tables.md)

| Run | Set | n | Span F1 (ours) | Span F1 (paper) | Rel. Acc. (ours) | Rel. Acc. (paper) | Leak |
|---|---|---|---|---|---|---|---|
| A: released 8B, our run | test | 200 | 0.9618 | 0.9603 | 0.9336 | 0.9306 | 7.7% |
| B: re-trained 3B, our run | test | 200 | 0.9551 | 0.9608 (paper row = copy of 8B) | 0.9318 | 0.9306 | 8.1% |
| A: released 8B, our run | reddit | 150 | 0.8038 | 0.8159 | 0.7795 | 0.7994 | 39.4% |
| B: re-trained 3B, our run | reddit | 150 | 0.7584 | 0.7973 | 0.6700 | 0.7195 | 42.5% |

## Full test table (Version 2)

| Row | n | Span P | Span R | Span F1 | Span Cov. | Type Acc. | Rel. Acc. | Rel. Low | Rel. High | Leak |
|---|---|---|---|---|---|---|---|---|---|---|
| Paper, 8B-FT | full | 0.9650 | 0.9598 | 0.9603 | 0.9606 | 0.9674 | 0.9306 | 0.9413 | 0.8704 | – |
| Authors' saved predictions, 8B-FT | 200 | 0.9650 | 0.9608 | 0.9608 | 0.9606 | 0.9674 | 0.9306 | 0.9413 | 0.8704 | 8.0% |
| Paper, 3B-FT (printed row = copy of 8B) | full | 0.9650 | 0.9608 | 0.9608 | 0.9606 | 0.9674 | 0.9306 | 0.9413 | 0.8704 | – |
| Authors' saved predictions, 3B-FT | 200 | 0.9608 | 0.9507 | 0.9535 | 0.9550 | 0.9580 | 0.9079 | 0.9174 | 0.8529 | 10.6% |
| A: released 8B, our run | 200 | 0.9652 | 0.9622 | 0.9618 | 0.9618 | 0.9717 | 0.9336 | 0.9463 | 0.8712 | 7.7% |
| B: re-trained 3B, our run | 200 | 0.9607 | 0.9546 | 0.9551 | 0.9615 | 0.9690 | 0.9318 | 0.9425 | 0.8746 | 8.1% |

Part A vs the authors' saved 8B predictions: identical JSON in 188 of 200 (differ in 1, 27, 45, 54, 82, 86, 104, 135, 152, 156, 180, 194).

## Full reddit table (Version 2)

| Row | n | Span P | Span R | Span F1 | Span Cov. | Type Acc. | Rel. Acc. | Rel. Low | Rel. High | Leak |
|---|---|---|---|---|---|---|---|---|---|---|
| Paper, 8B-FT | full | 0.8618 | 0.8135 | 0.8159 | 0.9135 | 0.8606 | 0.7994 | 0.6823 | 0.8004 | – |
| Authors' saved predictions, 8B-FT | 150 | 0.8618 | 0.8135 | 0.8159 | 0.9135 | 0.8606 | 0.7994 | 0.6823 | 0.8004 | 37.0% |
| Paper, 3B-FT | full | 0.8251 | 0.8089 | 0.7973 | 0.8872 | 0.8366 | 0.7195 | 0.6530 | 0.6679 | – |
| Authors' saved predictions, 3B-FT | 150 | 0.8251 | 0.8089 | 0.7973 | 0.8872 | 0.8366 | 0.7195 | 0.6530 | 0.6679 | 38.1% |
| A: released 8B, our run | 150 | 0.8584 | 0.7923 | 0.8038 | 0.8944 | 0.8456 | 0.7795 | 0.6490 | 0.7929 | 39.4% |
| B: re-trained 3B, our run | 150 | 0.7901 | 0.7640 | 0.7584 | 0.8517 | 0.8071 | 0.6700 | 0.5939 | 0.6390 | 42.5% |

Part A vs the authors' saved 8B predictions: identical JSON in 113 of 150.

## Run-to-run spread (same notebook, two runs on the same day)

| | Version 2 (commit) | Interactive draft | Colab (earlier, 30 Nov) |
|---|---|---|---|
| A 8B test F1 / Rel | 0.9618 / 0.9336 | 0.9618 / 0.9336 | 0.9618 / 0.9336 |
| A 8B reddit F1 / Rel | 0.8038 / 0.7795 | 0.8038 / 0.7795 | 0.8038 / 0.7795 |
| B 3B test F1 / Rel / Leak | 0.9551 / 0.9318 / 8.1% | 0.9558 / 0.9308 / 8.5% | – |
| B 3B reddit F1 / Rel / Leak | 0.7584 / 0.6700 / 42.5% | 0.7751 / 0.6825 / 41.7% | – |

- The released 8B gives the same numbers on three runs (greedy decoding): Part A is fully reproducible.
- Re-training the 3B is not bit-for-bit repeatable (GPU training noise): about 0.001 F1 on test,
  about 0.017 F1 on reddit between two runs. Both runs sit below the paper's reddit 3B row.
- The paper's 3B test row is an exact copy of its 8B row; the authors' own saved 3B predictions
  score 0.9535 F1 / 0.9079 Rel on test.

## Timing (interactive run, T4)
- 8B generation: 7.5 s/sample on test (200 in 25 min).
- 3B training: 528 steps in 47 m 53 s (train_runtime 2875.8 s), 52 loss values, last ≈ 0.607.
- 3B generation: 6.2 s/sample test (21.1 min), 5.1 s/sample reddit (13.2 min).
