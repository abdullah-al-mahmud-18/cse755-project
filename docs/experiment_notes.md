# Experiment notes (Phase 11, material for report Section 4)

Every number below comes from `uv run python run_all.py` and can be found in
`results/tables/` (Markdown + CSV); every figure is in `results/figures/`.
All values are **nats per image** on the **5,000-image validation set** unless
marked *test*. Runs are bitwise deterministic on our setup (same GPU, driver
and library versions): rerunning `run_all.py` reproduces every digit.

**Settings shared by every run** (Appendix A, `configs/*.json`): Fashion-MNIST
at 28×28, 55,000 / 5,000 split with `split_seed` 1022, convolutional encoder and
decoder (1.7 M parameters), Bernoulli likelihood, **30 epochs, Adam, lr 1e-3,
batch size 128**. Only the quantity under study changes between compared runs.
Primary seed s = 1022. **Every compared configuration was also trained with
seed s + 1 = 1023**, so each claimed comparison is checked on two seeds.

"Active dims" counts latent dimensions with validation KL > 0.01 nats. The
active-unit count of Burda et al. (2016), Var over images of the posterior
mean > 0.01, gives the same number for every run (`expD_collapse.md`).

---

## Experiment A: β sweep (d = 16)

Table `expA_beta_sweep.md`:

| β | seed | val recon | val KL | val −ELBO | active dims |
|---|---|---|---|---|---|
| 1 | 1022 / 1023 | 222.61 / 223.76 | 14.57 / 14.01 | 237.19 / 237.77 | 9 / 8 |
| 2 | 1022 / 1023 | 230.01 / 230.13 | 9.85 / 9.88 | 239.87 / 240.01 | 6 / 6 |
| 8 | 1022 / 1023 | 255.38 / 253.53 | 4.18 / 4.40 | 259.56 / 257.93 | 4 / 4 |

Interpretation:

- **Trade-off.** Raising β from 1 to 8 cuts the KL by 71% (14.57 → 4.18 nats)
  and raises the reconstruction term by 32.8 nats (222.61 → 255.38). With
  seed 1023 the numbers are 14.01 → 4.40 and +29.8 nats. β is the price of each
  nat of information the code carries about the image. A higher price makes
  the encoder send less information, and the decoder has to guess the rest.
  `run_all.py` checks that recon strictly increases and KL strictly decreases
  with β for **both seeds** (printed as `True`).
- **Negative ELBO is best at β = 1** (237.19 < 239.87 < 259.56). That is
  expected: β = 1 is the only setting whose training loss *is* the negative
  ELBO. The β = 1 vs β = 2 gap (2.68 and 2.24 nats for the two seeds) is larger
  than the seed-to-seed spread of either run (0.58 and 0.15 nats, Exp F), so
  the ordering is not seed noise.
- **Fewer dimensions in use.** Active dims drop from 9 to 6 to 4
  (`expA_kl_per_dim.png`). β mostly switches whole dimensions off instead of
  shrinking all of them evenly. This leads into Exp D.
- **Reconstructions** (`expA_reconstructions.png`): at β = 8 the strappy
  high-heeled sandal loses its straps, the bag handle fades and the outlines
  get wider and blurrier. At β = 1 and 2 the silhouettes are kept. No setting
  keeps textures or prints (the printed dress and the flowered bag come out
  plain): they would cost many nats, and the models carry only 4–15 nats per
  image in total.
- **Prior samples** (`expA_samples.png`, the same 64 draws of z for all three
  models): all three produce recognisable garments. At β = 8 the samples are
  smoother and more alike (mostly generic tops, trousers and shoes). At β = 1
  they vary more, but a few are malformed blobs. These are regions of the
  prior that few training codes cover.

## Experiment B: latent size (β = 1)

Table `expB_latent_size.md`:

| d | seed | val recon | val KL | val −ELBO | active dims |
|---|---|---|---|---|---|
| 2 | 1022 / 1023 | 251.59 / 251.00 | 6.69 / 6.42 | 258.29 / 257.42 | 2 / 2 |
| 16 | 1022 / 1023 | 222.61 / 223.76 | 14.57 / 14.01 | 237.19 / 237.77 | 9 / 8 |

Interpretation:

- **d = 16 is better by about 21 nats of −ELBO** (237.19 vs 258.29; seed 1023:
  237.77 vs 257.42). The gain comes from the reconstruction term (−29 nats).
  It pays for that with about 8 more nats of KL. The ordering holds for both
  seeds, and the gap is about 25× the largest seed spread of these runs
  (0.86 nats).
- **The larger model does not use all of its capacity.** Only 9 (seed 1023:
  8) of the 16 dimensions are active. The d = 2 model uses both of its
  dimensions. So two dimensions are too few for this data, but 16 are more
  than β = 1 makes worthwhile.
- **Latent scatter** (`expB_latent2_scatter.png`, one panel per class;
  `expB_latent2_overview.png`): the encoder was never given labels, yet it
  sorts the classes by shape. Footwear (sneaker, sandal, ankle boot) sits in
  the upper left, trousers upper right, dresses on the right between trousers
  and T-shirts, and bags lower left. Pullover, coat and shirt overlap heavily
  in the lower middle: at 28×28 they differ mainly in details that two
  dimensions cannot hold. The points spread over roughly the 2–3σ disc of the
  prior, as the KL term intends, but not evenly. The top centre, between the
  footwear and trouser clusters, is almost empty.
- **Latent manifold** (`expB_latent2_manifold.png`): decoding a grid over
  [−3, 3]² reproduces this map: sneakers top left, boots in the middle, bags
  bottom left, long-sleeved tops bottom centre, and trousers → dresses →
  T-shirts down the right edge. Most transitions are smooth. The exception is
  the almost-empty top centre between sneakers and trousers, which decodes to
  faint, broken shapes. Prior samples that land there are bad, which shows on
  a small scale why prior coverage matters (Exp E shows it on a large scale).
- **Reconstructions and samples** (`expB_reconstructions.png`,
  `expB_samples.png`): d = 2 reconstructions keep the coarse class shape but
  often lose the specific item (sleeve length, heel shape). d = 2 samples are
  clean but generic, while d = 16 samples vary more.

## Experiment C: traversals and interpolation (d = 16, β = 1, seed 1022)

The five highest-KL dimensions (`expC_traversed_dims.md`) were traversed from
−3 to +3 with all other coordinates fixed:

| dim | val KL | from z = 0 (`expC_traversals_prior_mean.png`) | from a T-shirt / a sneaker code |
|---|---|---|---|
| z8 | 2.71 | low sneaker (−3) → grey blob → bright long-sleeved top (+3) | T-shirt: trousers → pale pullover; sneaker: stays a sneaker until 0, then turns into a pullover |
| z0 | 2.41 | trousers (−3) → shoe / boot (+3) | both bases: trousers at −3; the sneaker stays a sneaker for z0 ≥ 0 |
| z1 | 1.87 | long sleeves (−3) → short-sleeved T-shirt (+3) | T-shirt: sleeveless / narrow → short sleeves; **no visible effect on the sneaker** |
| z14 | 1.87 | ankle boot (−3) → long-sleeved top with a darker texture (+3) | T-shirt: bulky top → trousers (separated legs); sneaker: high-top boot → flat low shoe |
| z13 | 1.72 | long-sleeved pullover (−3) → bag with a handle (+3) | T-shirt: long-sleeved dress → dress with straps / handle-like top; little effect on the sneaker |

What the traversals show:

- Each high-KL dimension mixes **category** (trousers vs footwear vs tops)
  with **style** (sleeve length, shaft height of a shoe, handles or straps).
  The directions are not cleanly disentangled. That is expected with β = 1,
  since β-VAE only encourages disentanglement at β > 1 (Higgins et al., 2017).
- The **effect of a dimension depends on where you start**. z1 changes sleeve
  length on tops but does nothing to the sneaker, and z14 changes a shoe's
  shaft height but turns a top into trousers. The decoder is non-linear, so a
  latent direction has no fixed meaning across the space.
- Traversing one of the 7 **inactive** dimensions changes nothing visible
  (`expC_traversal_effect.md`): a full −3 → +3 sweep from z = 0 changes no
  pixel probability by more than 0.055. For the 9 active dimensions the change
  is 0.44–0.99. The decoder has learned to ignore the collapsed dimensions
  (their KL is about 3·10⁻⁴ nats, Exp D).

**Interpolation** (`expC_interpolation.png`): the straight line between the
posterior means of two images of different classes (T-shirt/top → ankle boot,
trouser → bag, pullover → sandal) decodes to a sequence of plausible garments.
For example, the trouser widens into a dress-like shape, then flattens into
a bag. The pixel cross-fade of the same pair is a double exposure: both items are
half-visible at once. The latent space is organised by shape, the pixel space
is not.

## Experiment D: posterior collapse

Produced on purpose with a very large β = 100 (all runs d = 16). β = 25 and
50 were added to show the path to collapse. Table `expD_collapse.md`:

| β | seed | val recon | val KL | largest per-dim KL | active dims / units |
|---|---|---|---|---|---|
| 1 | 1022 | 222.61 | 14.573 | 2.714 | 9 / 9 |
| 2 | 1022 | 230.01 | 9.854 | 2.412 | 6 / 6 |
| 8 | 1022 | 255.38 | 4.181 | 1.571 | 4 / 4 |
| 25 | 1022 | 289.48 | 2.047 | 1.017 | 3 / 3 |
| 50 | 1022 | 334.98 | 0.792 | 0.499 | 2 / 2 |
| **100** | 1022 | **384.73** | **0.000** | 0.000 | **0 / 0** |
| 1 | 1023 | 223.76 | 14.012 | 2.752 | 8 / 8 |
| **100** | 1023 | **384.77** | **0.000** | 0.000 | **0 / 0** |

How collapse shows in the per-dimension KL plot (`expD_kl_per_dim.png`):

- In the **collapsed run every bar is at about 10⁻⁵ nats or less** (log panel).
  For every image and every dimension, q(z|x) equals the prior N(0, 1), so z
  carries no information about x. The same happens with seed 1023 (KL 0.000,
  0 active).
- The **reconstruction term jumps to 384.73 nats**, 162 nats worse than
  β = 1. This is the best a decoder can do with no information: output one
  fixed image, the per-pixel average garment. `expD_reconstructions.png` shows
  exactly that: the same grey blob for all 20 inputs.
- `expD_active_dims_vs_beta.png` and `expD_kl_per_dim_all_betas.png` show the
  path to collapse: 9 → 6 → 4 → 3 → 2 → 0 active dims as β goes
  1 → 2 → 8 → 25 → 50 → 100. Dimensions switch off one at a time, each at a
  different β.
- **Partial collapse already happens in the normal run.** 7 of the 16
  dimensions of the β = 1 model are collapsed (KL ≈ 3–7·10⁻⁴ nats,
  `expD_kl_per_dim.png`). `expD_kl_over_epochs.png` shows when: dim 3 drops
  below 0.01 nats after epoch 1, dims 4, 5 and 10 after epoch 3, dim 15 after
  epoch 4, dim 6 after epoch 6 and dim 11 after epoch 7. Meanwhile dim 12
  grows from 0.08 to 0.86 nats, mostly between epochs 4 and 10. Dim 2 sinks to
  0.04 nats, then grows back to 0.35 by epoch 30. In the 3-epoch `--quick` run
  all 16 dims were still active. The pruning happens during longer training.

Why it happens:

- The loss charges **β nats for every nat of KL**, in every dimension. A
  dimension is worth using only if the information it carries lowers the
  reconstruction term by more than β times its KL. With 16 dimensions at
  β = 1, 9 are enough to carry what the decoder can use. Each extra dimension
  would add KL without lowering the reconstruction much, so the optimiser
  switches it off. This is the "pruning" side of the KL term.
- At β = 100 no information pays for itself: even the most useful nat (for
  example, "is this footwear?") saves less than 100 nats of reconstruction.
  Collapse is also **self-reinforcing**. Early in training the decoder is poor
  at using z, so the KL gradient pulls q(z|x) to the prior faster than the
  reconstruction gradient teaches the decoder to use z. Once q(z|x) = p(z) for
  every x, the decoder only sees noise and learns to ignore it. After that the
  reconstruction term no longer depends on z, so nothing pulls the encoder back.
  This is a stable local optimum (Bowman et al., 2015 see the same effect with
  a strong autoregressive decoder).

## Experiment E: KL-off sanity check (β = 0, d = 16)

Table `expE_kl_off.md`:

| β | seed | val recon | val KL | mean posterior σ | std of codes z | max \|z\| |
|---|---|---|---|---|---|---|
| 0 | 1022 / 1023 | 210.94 / 210.91 | 284.65 / 284.42 | 1.1·10⁻⁴ / 1.4·10⁻⁴ | 3.98 / 3.86 | 18.3 / 18.7 |
| 1 | 1022 / 1023 | 222.61 / 223.76 | 14.57 / 14.01 | 0.582 / 0.604 | 1.00 / 1.00 | 4.6 / 5.7 |

Interpretation:

- **Best reconstructions of all runs**: 210.94 vs 222.61 nats at β = 1
  (`expE_reconstructions.png`: sharper sandal straps and a clearer tank-top
  shape). Nothing limits how much information the code carries.
- **It behaves like a plain autoencoder.** The posterior σ shrinks to about
  10⁻⁴, so the "sample" z = μ + σε is effectively μ(x) and the encoder is
  deterministic. All 16 dimensions are used, and the KL to the prior is 285
  nats per image, 20 times that of β = 1.
- **Not a generative model.** Prior samples are smeared, broken fragments of
  garments (`expE_samples.png`, same z draws as for β = 1, which gives
  recognisable items). The reason is in `expE_aggregate_posterior.png`: the
  codes the decoder was trained on have a standard deviation of 3.98 (values up
  to ±18) instead of 1. They are also concentrated on a thin set around the
  training images, because σ ≈ 0. Nothing pulled them towards N(0, I). Draws
  from the prior therefore land in regions no training code came close to, and
  the decoder has never learned what to output there. With β = 1 the codes
  match the prior (std 1.00, the orange histogram sits on the N(0, 1) curve),
  so prior draws land where the decoder was trained.
- The β = 0 model also has by far the worst likelihood: −ELBO 495.60, and the
  test NLL estimated by importance sampling is 490.58 vs 235.65 for β = 1
  (`final_test_metrics.md`).

## Experiment F: seeds (baseline, β = 1, d = 16)

Table `expF_seeds.md`:

| quantity | seed 1022 | seed 1023 | difference |
|---|---|---|---|
| val recon | 222.61 | 223.76 | +1.15 (+0.51%) |
| val KL | 14.57 | 14.01 | −0.56 (−3.85%) |
| val −ELBO | 237.19 | 237.77 | +0.58 (+0.25%) |
| active dims | 9 | 8 | −1 |

- The two seeds agree to **0.58 nats of −ELBO (0.25%)**. The −ELBO and
  reconstruction curves in `expF_curves.png` overlap for the whole run. Only
  the KL curves separate a little after epoch 15 (14.6 vs 14.0 at the end). The samples in
  `expF_samples.png` differ image by image (the latent dimensions are
  arranged differently) but look equally good.
- The seed decides **which** and **how many** dimensions survive (9 vs 8), not
  how well the model fits. Dimensions are interchangeable under the N(0, I)
  prior, so their order carries no meaning.
- `expF_seed_spread_all_runs.md` repeats the check for every configuration
  with two seeds. The largest −ELBO spread is 1.63 nats (β = 8). Every
  difference claimed in A and B is larger: β 1 vs 2 is 2.2–2.7 nats, β 1 vs 8
  is 20–22 nats, d = 2 vs 16 is 20–21 nats. The direction is the same for both
  seeds.

## Final test-set numbers (computed once, after all experiments)

Table `final_test_metrics.md` (10,000 test images, seed 1022 models):

| run | test recon | test KL | test −ELBO | test NLL (IS, K = 500) | −ELBO − IS NLL |
|---|---|---|---|---|---|
| β = 1, d = 16 | 223.57 | 14.56 | **238.13** | **235.65** | 2.48 |
| β = 2 | 231.02 | 9.82 | 240.85 | 237.76 | 3.08 |
| β = 8 | 255.83 | 4.17 | 260.00 | 248.23 | 11.77 |
| d = 2 | 252.41 | 6.69 | 259.10 | 256.69 | 2.41 |
| β = 25 | 289.66 | 2.05 | 291.70 | 267.87 | 23.83 |
| β = 50 | 334.77 | 0.79 | 335.56 | 289.19 | 46.37 |
| β = 100 (collapsed) | 385.09 | 0.00 | 385.09 | 384.25 | 0.84 |
| β = 0 | 211.82 | 284.93 | 496.76 | 490.58 | 6.18 |

- Test and validation −ELBO agree within 1 nat for every model except
  β = 0 (496.76 test vs 495.60 val, 1.16 nats); for example, baseline
  −ELBO 238.13 test vs 237.19 val. Nothing was overfitted to the
  validation set.
- **Optional extension (importance sampling).** The K = 500 estimate
  log p(x) ≈ log (1/K) Σ p(x|z_k) p(z_k) / q(z_k|x) is always at least as
  tight as the ELBO. For β = 1 the ELBO is only 2.5 nats loose. For β = 8, 25
  and 50 the gap grows to 12, 24 and 46 nats. Those encoders were trained to be
  broader than the decoder's true posterior (over-regularised), so their ELBO
  understates how well the model explains the data. For the collapsed model
  the gap is small again (0.84 nats): the decoder ignores z, so the true
  posterior *is* the prior, which is exactly what q outputs.

## Known limitations

- One architecture and one training length (30 epochs) throughout. The β = 1
  validation loss still improves by about 0.1 nats per epoch at the end.
- Two seeds per configuration: enough to check that each comparison keeps
  its direction, too few for confidence intervals.
- The descriptions of what traversed dimensions control (Exp C) are read off
  the figures by eye.
