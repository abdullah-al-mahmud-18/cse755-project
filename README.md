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

_TBD: one-paragraph summary of results._

## Repository layout

```
README.md         overview, setup, one-command run, group card, AI usage statement
pyproject.toml    project metadata and pinned dependencies (managed with uv)
uv.lock           exact locked versions of every dependency
configs/          one config file per experiment
src/              data.py, model.py, loss.py, train.py, eval.py
experiments/      scripts for experiments A to F
tests/            the three required tests
results/          generated figures and tables (small files only)
report/           report source and final PDF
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

_TBD_

```bash
uv run python run_all.py           # full reproduction: every figure and table
uv run python run_all.py --quick   # short version, finishes in under 10 minutes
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

_TBD: list of generated files in `results/` and the measured training time of
every run on our hardware._

| Run | Hardware | Training time |
|---|---|---|
| _TBD_ | | |

## AI usage statement

| Tool | Purpose | Files or sections affected | What the member checked or changed |
|---|---|---|---|
| Claude Code (Claude Opus 5.5) | Turning the project guidelines into a step-by-step todo list | `project_todo_list.md` | _TBD_ |
| Claude Code (Claude Opus 5.5) | Repository scaffolding: Python/uv setup, dependency pinning, folder structure, `.gitignore`, README skeleton, contributing guide | `pyproject.toml`, `uv.lock`, `.gitignore`, `README.md`, `CONTRIBUTING.md` | _TBD_ |
| Claude Code (Claude Opus 5.5) | Drafting the ELBO derivation (Phase 3): ELBO via Jensen and the KL-gap identity, Bernoulli reconstruction term, closed-form and per-dimension KL, reparameterisation, log-variance, reduction convention; key formulas checked numerically against `torch.distributions` and Monte Carlo | `docs/derivation.md` | _TBD_ |
| Claude Code (Claude Opus 5.5) | Implementing Phases 4–8: data pipeline, convolutional VAE, loss, required tests, training loop with logging and `--quick` mode, baseline config, implementation map, run/test guide | `src/data.py`, `src/model.py`, `src/loss.py`, `src/train.py`, `tests/`, `configs/baseline.json`, `docs/derivation.md`, `guidelines_to_run_and_test.md` | _TBD_ |
