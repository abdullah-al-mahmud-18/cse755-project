# How to run and test Phases 4–11

This guide checks everything implemented so far: the data pipeline
(`src/data.py`), the model (`src/model.py`), the loss (`src/loss.py`), the
three required tests (`tests/`), the training loop (`src/train.py`), the
evaluation utilities (`src/eval.py`), the experiment scripts (`experiments/`)
and the one-command run (`run_all.py`). Work through the steps in order. Each one says what to run, what you should see,
and which todo-list item it confirms.

> Run **every** command from the repository root (the folder with
> `pyproject.toml`). The code imports `src.…`, which only resolves from there.

---

## Step 0: Environment

```bash
cd /media/ssd/msc/cse755_project
uv sync
```

Expected: uv reports the environment is up to date (or installs the pinned
packages). Then check that PyTorch sees the GPU:

```bash
uv run python -c "import torch; print(torch.__version__, '| CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
```

Expected: `2.16.0+cu132 | CUDA available: True | NVIDIA GeForce RTX 3060`.
If CUDA is `False`, everything still works on the CPU, just more slowly (see
Troubleshooting).

---

## Step 1: Run the tests (Phase 7)

None of the tests download data or use the GPU, so they need no internet and
take seconds.

```bash
uv run python -m unittest discover -s tests -v
```

Expected: every test prints `... ok`, followed by `Ran 18 tests` and `OK`.

| File | Test | What it proves |
|---|---|---|
| `tests/test_kl.py` | **Required test 1** | KL is *exactly* 0 (bitwise) when μ = 0 and log σ² = 0, per dimension and in the full loss; the total loss then equals the reconstruction term for any β; KL > 0 elsewhere |
| `tests/test_shapes.py` | **Required test 2** | Encoder gives `mu`, `logvar` of shape (B, d); z is (B, d); decoder logits match the image shape; loss returns 4 scalars plus a length-d per-dim KL vector that sums to the KL; `sample()` and `reconstruct()` give images in [0, 1]. Checked for d = 2 and 16 at 28×28, and d = 3 at 14×14 |
| `tests/test_determinism.py` | **Required test 3** | Two training epochs with the same seed give the *exactly* same loss (and a different seed gives a different loss, so the test can't pass by accident) |
| `tests/test_data_split.py` | Extra | 55,000 / 5,000 split, disjoint and complete; same seed → identical split; independent of the global random state |
| `tests/test_eval.py` | Extra | traversals change exactly one latent coordinate; interpolations hit both endpoints; example-image and active-unit helpers; the importance-sampling estimate is never looser than the ELBO and equals it for K = 1; tables are written as CSV + Markdown |

Run a single file or a single test:

```bash
uv run python -m unittest tests.test_kl -v
uv run python -m unittest tests.test_shapes -v
uv run python -m unittest tests.test_determinism -v
uv run python -m unittest tests.test_determinism.TestDeterminism.test_same_seed_gives_same_first_epoch_loss -v
```

✅ Confirms: *Phase 7 → Confirm all three pass locally*, and *Phase 4 → Verify the
split is identical across two runs with the same seed*.

---

## Step 2: Data pipeline sanity check (Phase 4)

The first run downloads Fashion-MNIST (about 30 MB) into `data/`, which is
gitignored.

```bash
uv run python -m src.data
```

Expected output (the index values will be specific to seed 1022):

```
[train] 55000 images
  images: shape (55000, 1, 28, 28), dtype torch.float32, min 0.000, max 1.000, mean ≈0.286
  labels: shape (55000,), dtype torch.int64
  class counts: T-shirt/top=…, Trouser=…, …            (each ≈ 5500, summing to 55000)
[val] 5000 images
  images: shape (5000, 1, 28, 28), …, min 0.000, max 1.000
  class counts: …                                       (each ≈ 500, summing to 5000)
split reproducible with seed 1022: True
  first 10 validation indices: [...]
one training batch: x (128, 1, 28, 28), y (128,); 430 batches per epoch
```

Check:
- [ ] train = 55,000 and val = 5,000
- [ ] pixel min is 0.000 and max is 1.000 (scaled to [0, 1], required by BCE)
- [ ] the train and val class counts per class add up to 6,000 (the official training set is balanced)
- [ ] `split reproducible ... True`
- [ ] run the command a second time: **the "first 10 validation indices" are identical**

Optional: also describe the test set. This is only a sanity check; the test
set is otherwise used only for the final report numbers.

```bash
uv run python -m src.data --include-test     # test: 10000 images, exactly 1000 per class
```

✅ Confirms: *Phase 4 → Sanity check* and *Verify the split is identical*.

---

## Step 3: Model sanity check (Phase 5)

No data needed.

```bash
uv run python -m src.model
```

Expected:

```
latent_dim=2 (… parameters)
  x (8, 1, 28, 28) -> mu (8, 2), logvar (8, 2), z (8, 2) -> logits (8, 1, 28, 28)
  sample(4) -> (4, 1, 28, 28), reconstruct -> (8, 1, 28, 28)
latent_dim=16 (… parameters)
  x (8, 1, 28, 28) -> mu (8, 16), logvar (8, 16), z (8, 16) -> logits (8, 1, 28, 28)
  sample(4) -> (4, 1, 28, 28), reconstruct -> (8, 1, 28, 28)
```

The model has roughly 1.7 million parameters, most of them in the two
fully connected layers next to the 7×7 feature map.

✅ Confirms: *Phase 5 → Sanity check: forward pass on one batch*.

---

## Step 4: Loss (Phase 6)

The loss is covered by tests 1 and 2 (Step 1). To see the numbers yourself:

```bash
uv run python -c "
import torch
from src.loss import vae_loss
x = torch.rand(4, 1, 28, 28)
l = vae_loss(torch.zeros(4, 1, 28, 28), x, torch.zeros(4, 16), torch.zeros(4, 16), beta=1.0)
print('recon', l.recon.item(), '(expected 784*log(2) =', 784 * torch.log(torch.tensor(2.)).item(), ')')
print('kl', l.kl.item(), '| neg_elbo', l.neg_elbo.item(), '| kl_per_dim shape', tuple(l.kl_per_dim.shape))
"
```

Logits of 0 mean every pixel probability is 0.5, so the BCE per pixel is
log 2 whatever x is, and summed over 784 pixels it is ≈ 543.43 nats per image.
This confirms the **sum over pixels, mean over batch** convention: with the
wrong `reduction="mean"` you would see ≈ 0.69.

The line-by-line match between derivation and code is the implementation map
in `docs/derivation.md` §10.

---

## Step 5: Quick training run (Phase 8)

```bash
time uv run python -m src.train --config configs/baseline.json --quick
```

`--quick` trains for 3 epochs on 10,000 training images and validates on
2,000 (the `quick` block of the config). It should take well under a minute on
the RTX 3060 once the data is downloaded, and a few minutes on a laptop CPU.
The `time` prefix prints the wall-clock time; the todo list asks you to time
it on the slowest laptop (< 10 min required).

Expected log (numbers are illustrative):

```
[baseline_quick] device: cuda (NVIDIA GeForce RTX 3060), torch 2.16.0+cu132, seed 1022
[baseline_quick] 10000 train / 2000 val images (loaded in 0.4s)
[baseline_quick] epoch   1/3 | train loss … (recon …, kl …) | val loss … (recon …, kl …, -elbo …) | …s
[baseline_quick] epoch   2/3 | …
[baseline_quick] epoch   3/3 | …
[baseline_quick] total training time: …s on cuda
[baseline_quick] wrote results/runs/baseline_quick/history.csv, results/runs/baseline_quick/summary.json, checkpoints/baseline_quick.pt
```

Check:
- [ ] the device line names the GPU (logged as required)
- [ ] **train loss goes down** from epoch to epoch. If it goes *up*, the ELBO sign is wrong.
- [ ] recon and KL are positive. KL is roughly in the tens of nats for d = 16. With β = 1, `loss` = `-elbo` (they're the same quantity).
- [ ] the total training time is printed
- [ ] the three output files exist:

```bash
ls results/runs/baseline_quick/ checkpoints/
head -3 results/runs/baseline_quick/history.csv
uv run python -m json.tool results/runs/baseline_quick/summary.json | head -40
```

`history.csv` has one row per epoch and split, with columns
`epoch, split, loss, recon, kl, neg_elbo, kl_dim_0 … kl_dim_15, seconds`.
`summary.json` records the full config, device, versions, timings and final
metrics. These files are the raw material for the run table and timings
appendices.

- [ ] the checkpoint is **not** tracked by git:

```bash
git status --short          # checkpoints/ must NOT appear
git check-ignore -v checkpoints/baseline_quick.pt
```

✅ Confirms: *Phase 8 → Log the device and total training time*, *Each epoch,
for train and val, log …*, *Save logs to results/*, *Save checkpoints outside
git*, and *Time a quick run*.

---

## Step 6: Reproducibility on real data (same idea as test 3)

Train the quick run twice with the same seed under two names and compare every
logged number except the wall-clock `seconds` column:

```bash
uv run python -m src.train --config configs/baseline.json --quick --run-name repro_a --no-progress
uv run python -m src.train --config configs/baseline.json --quick --run-name repro_b --no-progress
uv run python - <<'EOF'
import csv
def load(path):
    return [{k: v for k, v in row.items() if k != "seconds"} for row in csv.DictReader(open(path))]
a = load("results/runs/repro_a_quick/history.csv")
b = load("results/runs/repro_b_quick/history.csv")
print("identical metrics for the same seed:", a == b)
EOF
```

Expected: `identical metrics for the same seed: True`. On the GPU this relies
on `"deterministic": true` in the config (deterministic cuDNN/cuBLAS kernels).

Now a different seed (the split stays fixed; only initialisation, shuffling
and sampling noise change):

```bash
uv run python -m src.train --config configs/baseline.json --quick --seed 1023 --no-progress
# writes results/runs/baseline_seed1023_quick/; its numbers should differ slightly from baseline_quick
```

Clean up the throwaway runs afterwards:

```bash
rm -rf results/runs/repro_a_quick results/runs/repro_b_quick checkpoints/repro_a_quick.pt checkpoints/repro_b_quick.pt
rm -rf results/runs/baseline_seed1023_quick checkpoints/baseline_seed1023_quick.pt
```

---

## Step 7: First full baseline run (Phase 8)

β = 1, latent size 16, 30 epochs, lr 1e-3, batch 128, full 55k / 5k split:

```bash
time uv run python -m src.train --config configs/baseline.json
```

Outputs go to `results/runs/baseline/` and `checkpoints/baseline.pt`. Check that:
- [ ] train and val loss go down and then level off
- [ ] val `-elbo` stays close to the train loss. A widening gap means overfitting.
- [ ] no `FloatingPointError` (raised immediately if the loss becomes NaN/inf)
- [ ] note the total training time for the timings appendix

To check that the samples look like clothing, evaluate the checkpoint (Step 8):

```bash
uv run python -m src.eval --checkpoint checkpoints/baseline.pt
```

Open `results/eval/baseline/prior_samples.png`. Expect blurry but recognisable
shirts, trousers, shoes and bags.

Measured on our PC (RTX 3060): 52.8 s of training for 30 epochs (about 1.8 s
per epoch), final val −ELBO 237.19 nats per image.

✅ Confirms: *Phase 8 → Do a first full baseline run*.

---

## Step 8: Evaluate one checkpoint (Phase 9)

```bash
uv run python -m src.eval --checkpoint checkpoints/baseline.pt          # validation set
uv run python -m src.eval --checkpoint checkpoints/baseline.pt --test   # + test set (final numbers only)
```

Expected: one line per split with recon, KL, −ELBO, β-weighted loss and the
number of active latent dimensions (all in nats per image). The validation
line must match the last `val` row of `results/runs/baseline/history.csv`
(same code path, same noise seed). Figures and `metrics.json` go to
`results/eval/baseline/` (gitignored): `reconstructions.png`,
`prior_samples.png`, `kl_per_dim.png`, and `traversals.png` (d > 3) or
`latent_scatter.png` (d = 2 or 3).

✅ Confirms: *Phase 9 → every evaluation utility* (metrics, reconstruction grid,
prior samples, per-dim KL plot, scatter, traversals).

---

## Step 9: Quick one-command run (Phase 10)

```bash
time uv run python run_all.py --quick
```

Trains the 9 primary runs (3 epochs on 10,000 / 2,000 images, seed 1022 plus
the seed-1023 baseline for Exp F), then runs experiments A–F and the test-set
numbers. Everything goes to `results/quick/` (gitignored), so the full results
are never overwritten. Measured: **24 s on the RTX 3060** and **1 min 48 s
on the CPU** (`--device cpu`, same PC), so well under the 10-minute limit.

Expected at the end:

```
run_all finished ... after ...s
23 figures in results/quick/figures/: expA_curves.png, ...
8 tables in results/quick/tables/ (.md and .csv): expA_beta_sweep.md, ...
```

The quick numbers are *not* report numbers (3 epochs only), but the same
patterns already show: recon rises and KL falls with β, β = 100 collapses every
dimension, β = 0 gives a huge KL and useless prior samples.

✅ Confirms: *Phase 10 → `run_all.py --quick` finishes in < 10 min*.

---

## Step 10: Full one-command run (Phases 10–11)

```bash
time uv run python run_all.py
```

Trains all 14 runs of the registry in `experiments/common.py` (30 epochs each,
full 55,000 / 5,000 split), then regenerates every figure and table of the
report. Measured: **13 min 51 s on the RTX 3060** (51–53 s per
training run, 98 s for the test-set numbers). Outputs:

| Folder | Content |
|---|---|
| `results/runs/<run>/` | `history.csv` + `summary.json` of each of the 14 runs |
| `results/figures/` | 23 figures (`expA_*` … `expF_*`) |
| `results/tables/` | 10 tables as `.md` + `.csv`: one per experiment (two for C), `expF_seed_spread_all_runs`, `final_test_metrics`, `run_table` |
| `results/run_all_log.json` | start/end timestamps, device, seconds per step |
| `checkpoints/` | 14 `.pt` files (gitignored) |

Everything is deterministic: rerunning gives the same numbers on the same
hardware and software versions. `docs/experiment_notes.md` interprets every
table and figure, and `docs/run_log.md` lists every run, including exploratory
and failed ones.

Only plotting code changed? Skip retraining the runs whose config is unchanged:

```bash
uv run python run_all.py --reuse-checkpoints
```

✅ Confirms: *Phase 10 → `run_all.py` regenerates every figure and table*, and
every Phase 11 item.

---

## Step 11: One experiment at a time

Every experiment script runs on its own (it trains only the runs it needs;
add `--reuse-checkpoints` to use existing ones, `--quick` for the short version):

```bash
uv run python -m experiments.exp_a_beta_sweep --reuse-checkpoints
uv run python -m experiments.exp_b_latent_size --reuse-checkpoints
uv run python -m experiments.exp_c_traversals --reuse-checkpoints
uv run python -m experiments.exp_d_collapse --reuse-checkpoints
uv run python -m experiments.exp_e_kl_off --reuse-checkpoints
uv run python -m experiments.exp_f_seeds --reuse-checkpoints
uv run python -m experiments.final_test --reuse-checkpoints
```

---

## Command-line options of `src.train`

| Option | Effect |
|---|---|
| `--config PATH` | JSON config (default `configs/baseline.json`) |
| `--quick` | apply the config's `quick` block: fewer epochs, data subsets; appends `_quick` to the run name |
| `--seed N` | override `seed` (the train/val split keeps `split_seed`); appends `_seedN` to the run name unless `--run-name` is given |
| `--device auto\|cuda\|cpu` | override `device` |
| `--run-name NAME` | override `run_name` (output folder and checkpoint name) |
| `--no-progress` | hide the per-batch progress bar |

## Config keys (`configs/baseline.json`)

| Key | Value | Meaning |
|---|---|---|
| `run_name` | `baseline` | names `results/runs/<run_name>/` and `checkpoints/<run_name>.pt` |
| `seed` | 1022 | model init, batch order, sampling noise (Appendix A) |
| `split_seed` | 1022 | train/val split; fixed so every run validates on the same 5,000 images |
| `data_root` | `data` | download folder (gitignored) |
| `image_size` | 28 | full resolution |
| `val_size` | 5000 | validation images |
| `batch_size` | 128 | |
| `latent_dim` | 16 | Appendix A large size (small = 2) |
| `base_channels`, `hidden_dim` | 32, 256 | network width |
| `beta` | 1.0 | KL weight (Appendix A: 1, 2, 8; 0 for Exp E) |
| `lr` | 0.001 | Adam learning rate |
| `epochs` | 30 | |
| `device` | `auto` | CUDA if available, else CPU |
| `deterministic` | `true` | deterministic kernels (reproducible, slightly slower) |
| `results_dir`, `checkpoint_dir` | `results/runs`, `checkpoints` | output folders |
| `quick` | 3 epochs, 10,000 / 2,000 images | used by `--quick` |

An unknown or misspelled key stops the run with a `KeyError`, so typos can't
silently fall back to defaults.

**Changing β (preparation for the live demo change):** copy the config, edit
`"beta"` and `"run_name"`, then train:

```bash
cp configs/baseline.json configs/live_beta8.json      # then set "beta": 8.0, "run_name": "live_beta8"
uv run python -m src.train --config configs/live_beta8.json --quick
```

With β = 8 the KL should come out much smaller and the reconstruction loss
larger than in `baseline_quick`. That's the trade-off Experiment A studies.
To see the figures of the changed model:

```bash
uv run python -m src.eval --checkpoint checkpoints/live_beta8_quick.pt   # -> results/eval/live_beta8_quick/
```

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Not running from the repo root. `cd` there first, and always use `python -m src.train`, not `python src/train.py` |
| `CUDA available: False` / `device 'cuda' requested but CUDA is not available` | No usable GPU or driver. Use `--device cpu`. Everything works, only slower. |
| Download fails / timeout in `torchvision` | Network issue. Retry; the files are cached in `data/` once downloaded. |
| `UserWarning: ... does not have a deterministic implementation` | An op has no deterministic GPU kernel. The run continues (`warn_only=True`), but bitwise reproducibility may not hold. Note it in the report. |
| `FloatingPointError: non-finite loss` | Training diverged. Record it in the run log as a failed run, then try a smaller `lr`. |
| `KeyError: unknown config key(s)` | Typo in the JSON config. Compare against the table above. |
| `CUDA out of memory` | Very unlikely with this model. Close other GPU programs or lower `batch_size`. |
| Slow startup on the first run | Fashion-MNIST is downloading, or CUDA is initialising. Later runs start faster. |

---

## After running: what to tick in `project_todo_list.md`

| Step passed | Tick |
|---|---|
| Step 1 | Phase 4 *Verify the split is identical…*, Phase 7 *Confirm all three pass locally* |
| Step 2 | Phase 4 *Sanity check: print shapes…* |
| Step 3 | Phase 5 *Sanity check: forward pass…* |
| Step 5 | Phase 8 *Time a quick run…* |
| Step 7 | Phase 8 *Do a first full baseline run…* |
| Step 8 | Phase 9 items |
| Step 9 | Phase 10 *`run_all.py --quick`…* |
| Step 10 | Phase 10 *`run_all.py`…*, Phase 11 items |

The *Open PR → review → merge* items are ticked after Laila reviews the PR.

Folders created by these checks: `results/runs/*_quick/` (Steps 5–6,
gitignored), `results/quick/` (Step 9, gitignored),
`results/eval/` (Step 8, gitignored). `results/runs/`, `results/figures/`,
`results/tables/` and `results/run_all_log.json` from Step 10 are the report
material and are committed.
