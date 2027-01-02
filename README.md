# CSE 755 Project: Variational Autoencoder on Fashion-MNIST

**Demo video:** _TBD (link goes here once the video is uploaded)_

**Group:** null_pointer

---

## Overview

We derive, implement and analyse a variational autoencoder (VAE) on
Fashion-MNIST, written from scratch in PyTorch. No pretrained weights or
ready-made VAE classes are used.

| Design choice | Our decision |
|---|---|
| Image size | 28×28 (full resolution) |
| Likelihood | Bernoulli: binary cross-entropy on pixels scaled to [0, 1] |
| Architecture | Small convolutional encoder and decoder |
| Prior | N(0, I) |
| Optimiser | Adam |
| Compute | NVIDIA GeForce RTX 3060 (12 GB); the code falls back to CPU if no GPU is present |

**Results in one paragraph.** The β = 1, d = 16 baseline reaches a validation
negative ELBO of **237.19 nats per image** (test: 238.13; importance-sampled
test NLL: 235.65). Experiment A shows the β trade-off: from β = 1 to 8 the KL
falls from 14.6 to 4.2 nats while the reconstruction term rises by 33 nats.
Experiment B: latent size 16 beats 2 by about 21 nats, yet uses only 9 of its
16 dimensions. Experiment D produces total posterior collapse at β = 100
(KL = 0.000, the decoder outputs one average image). It also shows that the
normal run already has 7 collapsed dimensions. Experiment E (β = 0) gives the
best reconstructions (210.9 nats) but useless prior samples, because its codes
spread to a standard deviation of about 4 instead of 1. Experiment F: seeds
1022 and 1023 differ by 0.58 nats (0.25%). Every compared configuration was
trained with both seeds, and every claimed ordering holds for both. Details:
[`docs/experiment_notes.md`](docs/experiment_notes.md); every run:
[`docs/run_log.md`](docs/run_log.md).

## Repository layout

```
README.md         overview, setup, one-command run, group card, AI usage statement
pyproject.toml    project metadata and pinned dependencies (managed with uv)
uv.lock           exact locked versions of every dependency
run_all.py        one command: trains every run, regenerates every figure and table
configs/          one config file per experiment run
src/              data.py, model.py, loss.py, train.py, eval.py
experiments/      common.py (run registry) + one script per experiment A-F + final_test.py
tests/            the three required tests (+ data split and evaluation tests)
results/          runs/ (per-run logs), figures/, tables/ (small files only)
docs/             derivation.md, experiment_notes.md, run_log.md
report/           report source (main.tex, references.bib, NeurIPS 2025 style) and final PDF (main.pdf)
```

## Setup

Requirements: Linux, Python 3.12, [uv](https://docs.astral.sh/uv/), and
optionally an NVIDIA GPU with a driver that supports CUDA 13.2 or newer.

```bash
git clone git@github.com:abdullah-al-mahmud-18/cse755-project.git
cd cse755-project
uv sync            # creates .venv with Python 3.12 and the pinned packages
```

Fashion-MNIST is downloaded automatically by `torchvision` on first run and is
not stored in the repository.

## One-command run

```bash
uv run python run_all.py           # full reproduction: 14 training runs + every figure and table (~14 min on our GPU)
uv run python run_all.py --quick   # same pipeline, 3 epochs on data subsets (~25 s on GPU, ~2 min on CPU)
```

`run_all.py` trains every run listed in `experiments/common.py` (one config
per run in `configs/`), runs experiments A–F and the final test-set
evaluation, and writes the run table. `--quick` writes to `results/quick/`
(gitignored), so it never overwrites the full results. Other options:
`--reuse-checkpoints` (skip training for runs whose checkpoint has the
identical config), `--device cpu|cuda`, `--progress`. Each experiment also runs
on its own, e.g. `uv run python -m experiments.exp_d_collapse`.

| Run(s) | Config | What changes | Used by |
|---|---|---|---|
| `baseline` | `configs/baseline.json` | β = 1, d = 16, seed 1022 | A, B, C, D, E, F |
| `baseline_seed1023` | `configs/expF_seed1023.json` | seed 1023 | F (and second seed of A, B, D, E) |
| `expA_beta2`, `expA_beta8` | `configs/expA_beta{2,8}.json` | β = 2, 8 | A, D |
| `expB_latent2` | `configs/expB_latent2.json` | d = 2 | B |
| `expD_beta25`, `expD_beta50`, `expD_collapse` | `configs/expD_*.json` | β = 25, 50, 100 | D |
| `expE_beta0` | `configs/expE_beta0.json` | β = 0 | E |
| `*_seed1023` | same config, seed overridden | seed 1023 | second seed of every compared run |

All runs use 30 epochs, Adam, lr 1e-3 and batch size 128 on the same
55,000 / 5,000 split.

Evaluate a single checkpoint (figures go to `results/eval/<run>/`):

```bash
uv run python -m src.eval --checkpoint checkpoints/baseline.pt [--test]
```

Train a single run (see `guidelines_to_run_and_test.md` for details):

```bash
uv run python -m src.train --config configs/baseline.json --quick   # a few minutes at most
uv run python -m src.train --config configs/baseline.json           # full baseline run
```

Run the tests:

```bash
uv run python -m unittest discover -s tests -v
```

## Report

The report is [`report/main.pdf`](report/main.pdf) (NeurIPS 2025 style, 8
pages plus references and appendices). It reads every figure from
`results/figures/` and every number from `results/tables/`, so it always
matches the output of `run_all.py`. To rebuild it (needs a TeX Live
installation with `pdflatex` and `bibtex`):

```bash
cd report
pdflatex main && bibtex main && pdflatex main && pdflatex main
rm -f main.aux main.bbl main.blg main.log main.out   # build files (also gitignored)
```

## Group card

| GitHub username | Real name | Student ID | Area owned |
|---|---|---|---|
| [abdullah-al-mahmud-18](https://github.com/abdullah-al-mahmud-18) | Abdullah Al Mahmud | 17301033 | TBD |
| [LailaSumiyaKhan](https://github.com/LailaSumiyaKhan) | Laila Sumiya Khan Nilo | 17301022 | TBD |

## Appendix A settings

Worked out from our student IDs, following Appendix A of the project
guidelines.

| Setting | Rule | Working | Value |
|---|---|---|---|
| Seed `s` | Last four digits of the smallest student ID | Smallest ID is 17301022 → last four digits `1022` | **s = 1022** |
| Small latent size | 2 if `s` is even, 3 if odd | 1022 is even | **2** |
| Large latent size | `s mod 6` → 0:8, 1:12, 2:16, 3:20, 4:24, 5:32 | 1022 = 6 × 170 + 2 → remainder 2 | **16** |
| β values | `s mod 4` → 0:{0.5,1,4}, 1:{0.25,1,2}, 2:{1,2,8}, 3:{0.2,1,6} | 1022 = 4 × 255 + 2 → remainder 2 | **{1, 2, 8}** (β = 1 already included) |
| Experiment F seeds | `s` and `s + 1` | 1022 and 1022 + 1 | **1022, 1023** |

## Expected outputs and timings

`uv run python run_all.py` produces:

| Path | Content |
|---|---|
| `results/runs/<run>/history.csv` | per epoch, train and val: loss, recon, KL, −ELBO, KL of every latent dim, seconds |
| `results/runs/<run>/summary.json` | full config, device, library versions, training time, final metrics |
| `results/figures/expA_*.png` | β sweep: reconstructions, prior samples, per-dim KL, training curves |
| `results/figures/expB_*.png` | latent size: 2-D scatter (per class + overview), 2-D manifold, reconstructions, samples |
| `results/figures/expC_*.png` | traversals (from z = 0 and from two images), interpolations |
| `results/figures/expD_*.png` | per-dim KL normal vs collapsed, KL for all β, active dims vs β, KL over epochs, reconstructions |
| `results/figures/expE_*.png` | β = 0: reconstructions, prior samples, codes vs prior histogram |
| `results/figures/expF_*.png` | training curves and samples of both seeds |
| `results/tables/*.md`, `*.csv` | `expA_beta_sweep`, `expB_latent_size`, `expC_traversed_dims`, `expC_traversal_effect`, `expD_collapse`, `expE_kl_off`, `expF_seeds`, `expF_seed_spread_all_runs`, `final_test_metrics`, `run_table` |
| `results/run_all_log.json` | start/end timestamps, device, seconds per step |
| `checkpoints/<run>.pt` | model weights (gitignored) |

Measured timings (hardware: NVIDIA GeForce RTX 3060 12 GB, Intel Core
i5-9500 6 cores, PyTorch 2.16.0 + CUDA 13.2):

| What | Time |
|---|---|
| One full training run (30 epochs, 55,000 images) | 51–53 s (about 1.7 s per epoch) |
| `run_all.py` (14 runs + experiments + test numbers) | 13 min 51 s |
| `run_all.py --quick` on the GPU | 24 s |
| `run_all.py --quick --device cpu` | 1 min 48 s |
| Test suite (`unittest`, CPU) | about 8 s |

Per-run training times are in `results/tables/run_table.md`.

## Contribution statement

Each member writes their own paragraph (also in appendix A of the report).

- **Abdullah Al Mahmud ([abdullah-al-mahmud-18](https://github.com/abdullah-al-mahmud-18)).**
  Set up the repository (uv environment with pinned versions, folder
  structure, `.gitignore`, README, contributing guide) and computed the
  Appendix A settings. Wrote the ELBO derivation (`docs/derivation.md`), the
  data pipeline (`src/data.py`), the convolutional VAE (`src/model.py`), the
  loss (`src/loss.py`), the training loop (`src/train.py`) and the evaluation
  tools (`src/eval.py`), together with the tests in `tests/`. Wrote the
  experiment configs and scripts for Experiments A–F, the final test
  evaluation and `run_all.py`, ran all experiments, kept the run log and wrote
  the experiment notes and the report.
- **Laila Sumiya Khan Nilo ([LailaSumiyaKhan](https://github.com/LailaSumiyaKhan)).**
  _TBD: to be written by Laila in her own words._

## AI usage statement

Same table as appendix B of the report.

| Tool | Purpose | Files or sections affected | What the member checked or changed |
|---|---|---|---|
| Claude Code with Claude Opus 5.5 | Turning the project guidelines into a step-by-step todo list | `project_todo_list.md` | Checked each item against the guidelines; recorded group decisions in it |
| Claude Code with Claude Opus 5.5 | Repository scaffolding: uv setup, dependency pinning, folders, `.gitignore`, README skeleton, contributing guide | `pyproject.toml`, `uv.lock`, `.gitignore`, `README.md`, `CONTRIBUTING.md` | Ran `uv sync` on a fresh copy; checked the structure against the guidelines |
| Claude Code with Claude Opus 5.5 | Drafting the ELBO derivation: ELBO via Jensen and the KL-gap identity, Bernoulli reconstruction term, closed-form and per-dimension KL, reparameterisation, log-variance, reduction convention | `docs/derivation.md`, report Section 2 | Key formulas checked numerically against `torch.distributions` and Monte Carlo estimates |
| Claude Code with Claude Opus 5.5 | Implementing data pipeline, model, loss, tests, training loop with logging and `--quick` mode, baseline config, implementation map, run/test guide | `src/data.py`, `src/model.py`, `src/loss.py`, `src/train.py`, `tests/`, `configs/baseline.json`, `docs/derivation.md`, `guidelines_to_run_and_test.md` | All tests pass; same-seed runs reproduce; loss decreases; every implementation-map line checked against the code |
| Claude Code with Claude Opus 5.5 | Evaluation utilities (metrics, active units, importance-sampled log-likelihood, figures, table writer), experiment configs and scripts A–F, `run_all.py` with `--quick`, β scan for the collapse run, interpretation of results | `src/eval.py`, `experiments/`, `configs/exp*.json`, `run_all.py`, `tests/test_eval.py`, `results/`, `docs/`, `README.md` | Every figure inspected by eye; every number in the notes compared with the generated tables; fresh-copy `--quick` run |
| Claude Code with Claude Opus 5.5 | Drafting the report in LaTeX from the derivation, experiment notes and run log | `report/`, `README.md` | Every number checked against `results/tables/`; line numbers checked against the code |
