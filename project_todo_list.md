# CSE 755 VAE Project: Step-by-Step Todo List

**Deadline:** January 4, 2027 (−10% per day late, up to 3 days)
**Time left from Dec 11, 2026:** ~24 days, so the plan below is compressed into about 3.5 weeks.

**Area tags** (from the guidelines; assign each to 1+ members):
`[A1]` Derivation · `[A2]` Data & training · `[A3]` Model · `[A4]` Loss & eval · `[A5]` Exp A & B · `[A6]` Exp C, D, E · `[A7]` Repo & reproducibility · `[A8]` Report & demo · `[ALL]` every member

> **Rules that apply to every member:** at least 1 meaningful commit under your own account, at least 1 merged PR, at least 1 PR review, your own contribution paragraph, and at least 2 minutes speaking in the video. Everyone must be able to explain *every* file.

---

## Phase 0: Open questions to resolve first (Dec 11–12)

- [x] Ask the instructor for their **GitHub username** (needed for read access) → not needed: we use our own repo (group decision)
- [x] Ask what the **"freshness token"** is → ignore it (instructor's answer)
- [ ] Get the **four ethics questions** from the project handbook (needed for report Section 6). **Deferred:** `ethics_questions.pdf` is the full Gebru et al. "Datasheets for Datasets" paper (~50 questions), not the four handbook questions
- [x] Confirm exact submission dates/format → January 4, 2027; format as in `cse755_project_guidelines.pdf`

---

## Phase 1: Team setup (Dec 11–12)

- [x] `[ALL]` Pick a group name → **null_pointer**
- [x] `[ALL]` Collect every member's: real name, student ID, GitHub username → 2 members, see README group card
- [ ] `[ALL]` Assign the 8 areas to members (only 2 members, so each owns 4 areas). **Deferred**; README group card says TBD
- [ ] `[ALL]` Create a group chat/channel and agree on a weekly sync time
- [x] `[ALL]` Agree: CPU at 28×28, CPU at 14×14, or free cloud GPU (Colab/Kaggle) → **local GPU (RTX 3060), 28×28**. (14×14 is only allowed for CPU-only groups)
- [x] `[ALL]` Agree on Bernoulli (BCE) vs fixed-variance Gaussian likelihood → **Bernoulli (BCE)** (still needs justification in report)
- [x] `[ALL]` Agree on MLP vs small conv net architecture → **small conv net**

### 1.1 Compute Appendix A settings
- [x] Find the **smallest student ID** in the group → 17301022
- [x] `s` = last four digits of that ID, read as a number → **s = 1022**
- [x] **Small latent size:** `s` even → 2, `s` odd → 3 → **2**
- [x] **Large latent size:** `s mod 6` → 0:8, 1:12, 2:16, 3:20, 4:24, 5:32 → 1022 mod 6 = 2 → **16**
- [x] **β values:** `s mod 4` → 0: {0.5, 1, 4} · 1: {0.25, 1, 2} · 2: {1, 2, 8} · 3: {0.2, 1, 6} → 1022 mod 4 = 2 → **{1, 2, 8}**
- [x] If β = 1 is not in your set, add it for Exp A (note: every rule above already includes 1)
- [x] **Exp F seeds:** `s` and `s + 1` → **1022, 1023**
- [ ] Have 2 members independently recompute the settings and compare (**Laila** to verify)
- [x] Write the settings **with the working shown** (to go in README) → README "Appendix A settings"

---

## Phase 2: Repository setup (Dec 12–13) `[A7]`

- [x] Create **one private** GitHub repo → `abdullah-al-mahmud-18/cse755-project` (private setting not verified from here)
- [ ] Add every member as a collaborator (GitHub web UI: add `LailaSumiyaKhan`)
- [x] Add the instructor with **read** access → not needed (group decision)
- [ ] Protect `main`: require PR + at least 1 review, block force-push (GitHub web UI; enforced rules on a private repo need GitHub Pro, which is free with the Student Developer Pack; otherwise follow the rule by agreement)
- [x] Create folders: `configs/`, `src/`, `experiments/`, `tests/`, `results/`, `report/`
- [x] Add empty files: `src/data.py`, `src/model.py`, `src/loss.py`, `src/train.py`, `src/eval.py`
- [x] Add `.gitignore` (dataset folder, checkpoints, `__pycache__`, `.venv`, large files)
- [x] ~~Add `requirements.txt`~~ → we use **uv**: pinned versions (torch 2.16.0 cu132, torchvision 0.29.2, numpy, matplotlib, tqdm) in `pyproject.toml` + `uv.lock` (group decision; `uv export --format requirements-txt` can produce one if ever needed)
- [x] Add a README skeleton with these headings: Video link (top), Overview, Setup, One-command run, Group card, Appendix A settings, Expected outputs & timings, AI usage statement
- [x] Fill the **group card table**: GitHub username → real name → student ID → area owned (area column TBD)
- [x] Add the Appendix A settings + working to README
- [x] Add a short CONTRIBUTING note (`CONTRIBUTING.md`): branch per feature, meaningful commit messages, `Co-authored-by:` for pair work, never force-push `main`
- [ ] `[ALL]` Every member clones the repo and confirms push access to a branch
- [ ] Each member makes a first small PR (e.g. adds their own row to the group card) and someone else reviews it, so that everyone has a PR + review early

---

## Phase 3: ELBO derivation (Dec 12–16) `[A1]`

- [x] Start from log p(x) and introduce the approximate posterior q(z|x)
- [x] Derive the ELBO (Jensen's inequality or the KL-gap identity) → both routes
- [x] Split the ELBO into the **reconstruction term** and the **KL term**
- [x] Write the β-weighted training loss (negative ELBO with β on KL)
- [x] Derive the **closed-form KL** between a diagonal Gaussian and N(0, I)
- [x] Write the per-dimension KL expression (needed for logging and Exp D)
- [x] Write the reconstruction term for your chosen likelihood (BCE or Gaussian MSE form)
- [x] Explain the **reparameterization trick** and why it's needed (gradients through sampling)
- [x] Explain why the encoder predicts **log-variance** instead of variance
- [x] Note the reduction convention: **sum over pixels/latent dims, then mean over batch** for both terms
- [x] Save the derivation draft to `docs/derivation` (or `report/`) → `docs/derivation.md`
- [ ] Have another member review the derivation for sign errors
- [x] Later: verify the coded loss matches each line (see Phase 6 cross-check) → implementation map in `docs/derivation.md` §10

---

## Phase 4: Data pipeline (Dec 13–15) `[A2]` → `src/data.py`

- [x] Load Fashion-MNIST via torchvision (downloaded in code, **not committed**)
- [x] Scale pixels to [0, 1]
- [x] ~~(CPU-only option) Add a 14×14 downsampling flag~~ → not needed: we train at **28×28** on GPU
- [x] Split 60k train → **55,000 train / 5,000 validation** using the group seed
- [x] Verify the split is identical across two runs with the same seed (`tests/test_data_split.py` + `python -m src.data`: confirmed)
- [x] Build train/val/test DataLoaders (batch size from config, shuffle only train)
- [x] Make sure the test set is only touched for final report numbers (separate `get_test_dataset()`, never used by `src/train.py`)
- [x] Sanity check: print shapes, min/max pixel values, class counts (`python -m src.data`: confirmed)
- [ ] Open PR → review → merge

---

## Phase 5: Model (Dec 13–16) `[A3]` → `src/model.py`

- [x] Encoder: image → `mu` and `logvar` (each of size latent_dim)
- [x] Reparameterization: z = μ + σ ⊙ ε, ε ~ N(0, I), with σ computed from `logvar`
- [x] Decoder: z → pixel parameters (logits for Bernoulli, or means for Gaussian)
- [x] Make latent size and image size configurable
- [x] Add a `sample(n)` path: draw z ~ N(0, I) → decode
- [x] Check: no pretrained weights, no library VAE class, no unchanged tutorial code
- [x] Sanity check: forward pass on one batch, print output shapes (`python -m src.model`: confirmed)
- [ ] Open PR → review → merge

---

## Phase 6: Loss (Dec 14–16) `[A4]` → `src/loss.py`

- [x] Reconstruction term: **sum over pixels**, then **mean over batch**
- [x] KL term (closed form): **sum over latent dims**, then **mean over batch**
- [x] Per-dimension KL: mean over batch, **not** summed over dims (vector of length latent_dim)
- [x] Total loss = recon + β · KL
- [x] Return recon, KL, total, and per-dim KL separately (all in **nats per image**)
- [x] Watch the pitfalls: sign of ELBO (the loss should **decrease**), consistent sum/mean, BCE needs [0,1] inputs
- [x] `[A1]` + `[A4]` cross-check: map each derivation line to a code line (this feeds the Implementation Map in the report)
- [ ] Open PR → review → merge

---

## Phase 7: Required tests (Dec 15–17) `[A4]` + `[A3]` → `tests/`

- [x] Test 1: KL == 0 exactly when μ = 0 and log σ² = 0
- [x] Test 2: correct output shapes for encoder (mu, logvar), decoder, and loss outputs
- [x] Test 3: same seed → two runs give the **same first-epoch loss**
- [x] Make tests runnable with one command → `uv run python -m unittest discover -s tests -v` (stdlib `unittest`)
- [x] Confirm all three pass locally (18 tests incl. extras, all OK)
- [ ] Open PR → review → merge

---

## Phase 8: Training loop & logging (Dec 15–18) `[A2]` → `src/train.py`

- [x] Adam optimizer (start lr = 1e-3, batch size = 128)
- [x] Set seeds for **Python, NumPy, PyTorch** (plus CUDA and deterministic cuDNN flags, since we train on GPU)
- [x] Log the **device** and **total training time**
- [x] Each epoch, for **train and val**, log: total loss, recon term, KL term, per-dim KL
- [x] Save logs to `results/` as CSV/JSON (small files) → `results/<run_name>/history.csv` + `summary.json`
- [x] Save checkpoints **outside** git (gitignored folder) → `checkpoints/<run_name>.pt`
- [x] Read all hyperparameters from a config file → `configs/baseline.json`
- [x] Add a `--quick` mode (fewer epochs and/or data subset) that finishes in **< 10 min**
- [x] Time a quick run → `src.train --quick`: 2.6 s training on the RTX 3060; whole `run_all.py --quick` on the **CPU** (i5-9500): 1 min 48 s. (Still worth timing once on Laila's laptop)
- [x] Do a first full baseline run (β = 1, large latent) and check that the loss goes down and samples look like clothing → val −ELBO 237.19, 52.8 s, samples look like clothing
- [ ] Open PR → review → merge

---

## Phase 9: Evaluation utilities (Dec 16–19) `[A4]` → `src/eval.py`

- [x] Compute val (and final test) recon, KL, negative ELBO in nats/image → `evaluate()` (same code path as training) + `python -m src.eval --checkpoint … [--test]`
- [x] Reconstruction grid (originals vs reconstructions) → `plot_image_rows()`
- [x] Prior sample grid (decode z ~ N(0, I)) → `prior_samples()` + `plot_image_panels()`
- [x] Per-dimension KL bar plot → `plot_kl_per_dim()` (linear + log panel, activity threshold)
- [x] Latent scatter of posterior means colored by class (2D, or 3 pairwise plots if 3D) → `plot_latent_scatter()` (one panel per class, colour-blind safe) + `plot_latent_overview()`
- [x] Latent traversal grid (one dim from −3 to 3, others fixed) → `plot_traversals()`
- [x] Interpolation between two images of different classes → `interpolation_latents()` (used in `experiments/exp_c_traversals.py`)
- [x] Results table writer (CSV/Markdown) → `write_table()`
- [x] Every plot saved to `results/` with a clear filename → `results/figures/exp<X>_<what>.png`
- [x] Extras: active units (Burda et al.), importance-sampled log-likelihood, loss curves, per-dim KL heatmap over epochs, aggregate-posterior histogram, 2-D latent manifold; tests in `tests/test_eval.py`
- [ ] Open PR → review → merge

---

## Phase 10: Configs & one-command run (Dec 17–20) `[A7]`

- [x] One config file per experiment run in `configs/` (A: one per β, B: one per latent size, C, D, E, F: one per seed) → 9 configs; the run registry `experiments/common.py` maps each run to its config (second-seed copies override only the seed)
- [x] Keep **epochs, lr, batch size identical** across runs that get compared (30 / 1e-3 / 128 everywhere)
- [x] `run_all.py` (or similar): runs every experiment → regenerates **every** figure and table (14 runs, 23 figures, 10 tables, 13 min 51 s on the GPU)
- [x] `run_all.py --quick`: same pipeline, finishes in < 10 min (24 s GPU, 1 min 48 s CPU; outputs in `results/quick/`, gitignored)
- [ ] Test from a **fresh clone in an empty folder** on another member's machine (simulated on our PC: committed files copied to an empty folder → `uv sync` → `run_all.py --quick` worked in 40.5 s incl. dataset download; still to do on Laila's machine after the PR is merged)
- [x] README: exact commands, expected outputs (file list), training times per run
- [ ] Open PR → review → merge

---

## Phase 11: Experiments (Dec 19–27)

**Before starting:** keep a shared **run log** (→ `docs/run_log.md`) (spreadsheet or markdown) of *every* run, including failed ones: config, hyperparameters, outcome, hardware, time. This becomes the report's Run Table and Timings appendices.

### Exp A: β sweep `[A5]`
- [x] Train with each of your 3 β values (same epochs/lr/batch)
- [x] Table: val recon, val KL, val negative ELBO per β
- [x] Reconstruction grid per β
- [x] Prior sample grid per β
- [x] Write a short interpretation of the recon-vs-KL trade-off, **citing numbers/figures**

### Exp B: Latent size `[A5]`
- [x] Train with small and large latent size (same β, same settings)
- [x] Same table as A
- [x] For the small latent model: scatter of posterior means colored by class (3 pairwise plots if size = 3)
- [x] Side-by-side comparison of reconstructions and samples
- [x] Short interpretation

### Exp C: Traversals & interpolation `[A6]` (use the large latent model)
- [x] Pick **at least 3** latent dims (tip: pick ones with high per-dim KL) → the 5 highest-KL dims
- [x] Traverse each from −3 to 3 with the others fixed
- [x] Interpolate between latent codes of two images from **different classes**
- [x] Describe what each traversed dim seems to control

### Exp D: Posterior collapse `[A6]`
- [x] Produce collapse on purpose (e.g. very large β, or an over-strong decoder) → β = 100 (chosen by a β scan, see run log); β = 25, 50 show the path
- [x] Plot per-dim KL: normal run vs collapsed run
- [x] Explain how collapse shows in the plot (dims with KL ≈ 0 are unused)
- [x] Explain **why** it happens

### Exp E: KL-off sanity check `[A6]`
- [x] Train with β = 0
- [x] Reconstruction grid + prior sample grid
- [x] Explain why it acts like a plain autoencoder and not a generative model (posterior not pulled to the prior, so prior samples land in empty latent regions)

### Exp F: Seeds `[A5]` or `[A2]`
- [x] Rerun baseline with seed `s`
- [x] Rerun baseline with seed `s + 1`
- [x] Side-by-side numbers + comment on the size of the difference
- [x] (Recommended) Where you claim a comparison in A or B, check it holds across both seeds; grading mentions "more than one seed where a comparison is claimed" → every compared run has a seed-1023 copy; all orderings hold (`expF_seed_spread_all_runs.md`)

Interpretations of A–F with numbers: `docs/experiment_notes.md`.

### Wrap-up
- [x] Run final numbers on the **test set** once
- [x] Confirm `run_all.py` regenerates **every** figure and table used in the report
- [ ] Commit figures/tables to `results/` (small files only) → commands in `commits.md`

### Optional (only if time remains)
- [ ] Conditional VAE (class label as input)
- [x] Importance-sampling log-likelihood estimate vs ELBO

---

## Phase 12: Report (Dec 22 – Jan 1) `[A8]` leads, `[ALL]` contribute

Report: `report/main.tex` → `report/main.pdf` (build commands in README "Report"; build files are deleted afterwards and gitignored).

- [x] Download the **NeurIPS LaTeX template** (or use Overleaf) → `report/neurips_2025.sty` (official NeurIPS 2025 style, `preprint` option, footer replaced by the course name)
- [x] **1. Introduction** (~0.5 p): problem, dataset, what you built `[A8]`
- [x] **2. Derivation** (~1 p): from Phase 3, in your own words `[A1]` (condensed from `docs/derivation.md`; **both members should reword it in their own words**, the guidelines require it)
- [x] **3. Implementation map** (~1 p): table of derivation step → file → line number `[A1]` + `[A4]` (Table 1; line numbers re-checked against the code)
- [x] **4. Experiments** (~3 p): A–F with all figures/tables `[A5]` + `[A6]` (6 figures, 2 tables, figures read straight from `results/figures/`)
  - [x] State epochs, lr, batch size for every run
  - [x] Every claim points to a number or figure
  - [x] Every figure caption says what the reader should **notice**
- [x] **5. Discussion & failures** (~1 p): what worked, what failed and why, why VAE samples look blurrier than GAN samples `[A8]`
- [ ] **6. Ethics checklist** (~0.5 p): answer the 4 handbook questions (cite Gebru et al. "Datasheets for Datasets") `[A8]`. **Drafted** with four questions chosen from the Datasheets framework (motivation & personal data, collection & licence, representativeness, misuse & cost); **replace the questions if the handbook's four differ** (still deferred, Phase 0)
- [x] Justify the likelihood choice (BCE vs Gaussian) somewhere in Sections 3–4 → Section 3 "Likelihood choice"
- [x] State image size used (28×28 or 14×14) → abstract, Sections 1 and 4
- [ ] **Appendix: Contribution statement**, one paragraph per member + GitHub username (each member writes their own) `[ALL]`. Abdullah's paragraph drafted from the commit history; **Laila's is a red placeholder** in the PDF; each member should rewrite their own
- [x] **Appendix: AI usage statement**, table with Tool / Purpose / Files affected / What was checked or changed (include use of AI for planning this todo list) `[ALL]` (members should confirm the "checked" column)
- [x] **Appendix: Run table**, every run including failures (16 entries incl. checks, β scan, aborted run, smoke test + the 14 reported runs)
- [x] **Appendix: Timings**, hardware + training time per reported run
- [x] References: cite every paper, tutorial and code source consulted (17 entries in `report/references.bib`)
- [x] Check page count: **6–8 pages** excluding references and appendices → body is exactly 8 pages (references p. 9, appendices pp. 10–12)
- [x] Check every number in the report can be reproduced by running the code (all compared with `results/tables/`; this found a wrong "within 1 nat for every model" claim, fixed in the report and in `docs/experiment_notes.md`)
- [ ] Proofread (one pass by a non-author member)
- [ ] Commit source + final PDF to `report/` → commands in `commits.md`
- [x] Copy the AI usage statement into README too (contribution statement copied as well)

---

## Phase 13: Demo video (Dec 28 – Jan 2) `[A8]` leads

### Planning
- [ ] Assign each member a segment, **at least 2 min each**; total **15–25 min**
- [ ] Each member writes **short notes only** (no full script read aloud, no synthetic voice)
- [ ] Choose a screen-recording tool (OBS, etc.), check text is readable on screen
- [ ] Include the **freshness token** on screen (once clarified in Phase 0)
- [ ] Rehearse once end to end, and time it

### Recording, in this exact running order
- [ ] **1. Intro (~1 min):** group name, members, area each owns
- [ ] **2. Repo tour:** README, folder structure, `git log --graph --oneline`, contributors page, pull requests
- [ ] **3. Fresh start:** clone into an empty folder, install requirements, show Appendix A settings
- [ ] **4. Run:** start `--quick` live, show training log, then show full results generated earlier
- [ ] **5. Code walkthrough:** each owner explains data, model + reparameterization, loss, training loop, evaluation; point to the line for each derivation term
- [ ] **6. Experiments A–F:** owners explain what they ran and what figures show
- [ ] **7. Live change:** one member edits β in a config, reruns short training, explains the difference
- [ ] **8. Failures & lessons:** what went wrong, what you changed, what you'd do next
- [ ] Every member says **name + student ID** at the start of their part
- [ ] If you cut training wait time, say so on screen and show real timestamps

### After recording
- [ ] Export as **MP4**
- [ ] Check length is 15–25 min and every member speaks 2+ min
- [ ] Upload to Google Drive or as **unlisted** YouTube
- [ ] Give the instructor access and test the link from a logged-out/other account
- [ ] Put the video link at the **top of README**

---

## Phase 14: Final checks & submission (Jan 3–4)

- [ ] Repo is **private**, instructor has access
- [ ] Fresh clone + one command works; `--quick` < 10 min
- [ ] **Every member** has: 1+ meaningful commit, 1+ merged PR, 1+ PR review (check the contributors page and PR list)
- [ ] All 3 tests pass
- [ ] Experiments A–F done; every figure comes from the one-command run
- [ ] Report PDF is 6–8 pages, includes derivation + implementation map
- [ ] Contribution + AI usage statements in **both** report and README
- [ ] Video: English, 15–25 min, everyone speaks, freshness token visible
- [ ] Video link at top of README and instructor can open it
- [ ] No dataset, checkpoints or large files in the repo
- [ ] No force-pushes or squashed history on `main`
- [ ] Create the **final tag** (e.g. `git tag v1.0-final` → push tag)
- [ ] Send submission message: repo link, video link, note that the report PDF is in `report/`
- [ ] `[ALL]` Each member re-reads the whole codebase once, since the instructor may question anyone on any file

---

## Ongoing habits (all phases)

- [ ] Commit small and often, with descriptive messages (no "update"/"final")
- [ ] One feature branch per task → PR → review by another member → merge
- [ ] Never upload large chunks of code in one commit near the deadline
- [ ] Log every run (including failures) in the shared run log
- [ ] Record any AI tool use as it happens (tool, purpose, file, what you checked)

---

## Suggested calendar at a glance

| Dates | Focus |
|---|---|
| Dec 11–13 | Open questions, team setup, Appendix A settings, repo |
| Dec 12–16 | Derivation, data, model, loss |
| Dec 15–20 | Tests, training loop, eval, configs, `run_all.py` |
| Dec 19–27 | Experiments A–F |
| Dec 22 – Jan 1 | Report |
| Dec 28 – Jan 2 | Video planning + recording |
| Jan 3–4 | Final checklist, tag, submit |
