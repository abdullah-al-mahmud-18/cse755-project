# ELBO derivation (Area 1)

Draft for report Section 2. It derives the training objective of our VAE step
by step, from the log-likelihood of an image to the exact quantities that
`src/loss.py` computes. Section 10 maps each result to the code.

## 0. Setup and notation

| Symbol | Meaning | Code name (planned) |
|---|---|---|
| $x \in [0,1]^{D}$, $D = 784$ | one 28×28 Fashion-MNIST image, pixels scaled to [0, 1] | `x` |
| $z \in \mathbb{R}^{d}$ | latent code; $d = 2$ (small) or $d = 16$ (large) | `z`, `latent_dim` |
| $p(z) = \mathcal{N}(0, I_d)$ | prior | (implicit in the KL) |
| $p_\theta(x \mid z)$ | decoder (likelihood), parameters $\theta$ | `decoder` |
| $\ell_\theta(z) \in \mathbb{R}^{D}$ | decoder output: one logit per pixel | `logits` |
| $q_\phi(z \mid x) = \mathcal{N}\big(\mu_\phi(x), \operatorname{diag}\sigma^2_\phi(x)\big)$ | encoder (approximate posterior), parameters $\phi$ | `encoder` |
| $\mu_j,\ s_j = \log\sigma_j^2$ | encoder outputs for latent dimension $j$ | `mu`, `logvar` |
| $\beta \ge 0$ | weight on the KL term: our values are {1, 2, 8}, plus 0 for Exp E | `beta` |
| $B$ | mini-batch size (128) | `batch_size` |

All logarithms are natural, so every loss value is in **nats**.

**Generative model.** We assume each image is made in two steps: first draw a
latent code $z \sim p(z)$, then draw the image from $p_\theta(x \mid z)$. The
joint density is

$$
p_\theta(x, z) = p_\theta(x \mid z)\, p(z),
$$

and the probability the model gives to an image (the *evidence*) is the marginal

$$
p_\theta(x) = \int p_\theta(x \mid z)\, p(z)\, dz .
$$

We would like to fit $\theta$ by maximum likelihood, i.e. maximise
$\sum_n \log p_\theta(x_n)$ over the training set.

## 1. From $\log p_\theta(x)$ to the ELBO

### 1.1 Why the evidence can't be used directly

The integral above has no closed form: $p_\theta(x \mid z)$ is a neural network
evaluated at $z$, so there is nothing to integrate analytically. Estimating it
by sampling $z \sim p(z)$ also fails in practice. For a given image almost
every prior sample decodes to a completely different image, so
$p_\theta(x \mid z)$ is close to 0 for nearly all samples and the estimate has
enormous variance. The true posterior

$$
p_\theta(z \mid x) = \frac{p_\theta(x \mid z)\, p(z)}{p_\theta(x)}
$$

would tell us which $z$ matter, but it contains the same intractable
$p_\theta(x)$ in the denominator.

### 1.2 Introducing the approximate posterior

We bring in a second network, the encoder, which maps each image $x$ to a
simple distribution $q_\phi(z \mid x)$ over the codes likely to have produced
it. We choose a diagonal Gaussian, whose parameters $\mu_\phi(x)$ and
$\log\sigma^2_\phi(x)$ come out of the encoder. One network serves every
image (*amortised* inference), so there is no per-image optimisation. Because a
Gaussian is positive everywhere, $q_\phi(z \mid x) > 0$ wherever
$p_\theta(x, z) > 0$, so we may divide by it below.

### 1.3 Route A: Jensen's inequality

Multiply and divide inside the integral by $q_\phi(z \mid x)$, then read the
integral as an expectation under $q_\phi$:

$$
\log p_\theta(x)
= \log \int q_\phi(z \mid x)\, \frac{p_\theta(x, z)}{q_\phi(z \mid x)}\, dz
= \log \mathbb{E}_{q_\phi(z \mid x)}\!\left[ \frac{p_\theta(x, z)}{q_\phi(z \mid x)} \right].
$$

$\log$ is concave, so Jensen's inequality gives
$\log \mathbb{E}[Y] \ge \mathbb{E}[\log Y]$ for any positive random variable $Y$.
Hence

$$
\log p_\theta(x) \;\ge\; \mathbb{E}_{q_\phi(z \mid x)}\!\left[ \log p_\theta(x, z) - \log q_\phi(z \mid x) \right]
\;=:\; \mathcal{L}(\theta, \phi; x).
$$

$\mathcal{L}$ is the **evidence lower bound (ELBO)**. Unlike $\log p_\theta(x)$,
it is an expectation under a distribution we can sample from, so it can be
estimated and differentiated.

### 1.4 Route B: the KL-gap identity (how loose the bound is)

Jensen's inequality shows that a gap exists but not how large it is. To measure
it, write the KL divergence from $q_\phi$ to the true posterior and substitute
$\log p_\theta(z \mid x) = \log p_\theta(x, z) - \log p_\theta(x)$:

$$
\begin{aligned}
\mathrm{KL}\big(q_\phi(z \mid x) \parallel p_\theta(z \mid x)\big)
&= \mathbb{E}_{q_\phi}\big[ \log q_\phi(z \mid x) - \log p_\theta(z \mid x) \big] \\
&= \mathbb{E}_{q_\phi}\big[ \log q_\phi(z \mid x) - \log p_\theta(x, z) \big] + \log p_\theta(x) \\
&= -\mathcal{L}(\theta, \phi; x) + \log p_\theta(x).
\end{aligned}
$$

($\log p_\theta(x)$ doesn't depend on $z$, so it leaves the expectation
unchanged.) Rearranging:

$$
\boxed{\;\log p_\theta(x) = \mathcal{L}(\theta, \phi; x) + \mathrm{KL}\big(q_\phi(z \mid x) \parallel p_\theta(z \mid x)\big)\;}
$$

Since a KL divergence is never negative, this gives the same bound
$\mathcal{L} \le \log p_\theta(x)$, and it also tells us:

- **The gap is exactly** the KL divergence between our approximate posterior and
  the true one.
- **The bound is tight** ($\mathcal{L} = \log p_\theta(x)$) if and only if
  $q_\phi(z \mid x) = p_\theta(z \mid x)$. A diagonal Gaussian usually can't
  match the true posterior exactly, so in practice a gap remains.
- For fixed $\theta$, $\log p_\theta(x)$ is a constant, so **maximising
  $\mathcal{L}$ over $\phi$ is the same as pulling $q_\phi$ towards the true
  posterior**. Maximising over $\theta$ pushes the evidence up. One objective
  trains both networks.

## 2. Splitting the ELBO into reconstruction and KL terms

Expand the joint density, $\log p_\theta(x, z) = \log p_\theta(x \mid z) + \log p(z)$,
and regroup:

$$
\begin{aligned}
\mathcal{L}(\theta, \phi; x)
&= \mathbb{E}_{q_\phi}\big[\log p_\theta(x \mid z)\big]
 + \mathbb{E}_{q_\phi}\big[\log p(z) - \log q_\phi(z \mid x)\big] \\
&= \underbrace{\mathbb{E}_{q_\phi(z \mid x)}\big[\log p_\theta(x \mid z)\big]}_{\text{reconstruction}}
 \;-\; \underbrace{\mathrm{KL}\big(q_\phi(z \mid x) \parallel p(z)\big)}_{\text{regulariser}} .
\end{aligned}
$$

- **Reconstruction term.** Encode $x$, sample a code, decode it, and score how
  probable the original $x$ is under the decoder's output. It rewards codes
  that keep enough information to rebuild the image.
- **KL term.** It measures how far each image's posterior is from the prior. It
  penalises codes that are too precise (small $\sigma$) or too far from the
  origin (large $\mu$). That keeps the posteriors of all images overlapping the
  region where the prior puts its mass, so decoding $z \sim p(z)$ gives
  realistic images.

The two terms pull against each other. This trade-off is what Experiment A
measures.

## 3. The β-weighted training loss

Optimisers minimise, so we minimise the negative ELBO and put a weight $\beta$
on the KL term:

$$
\mathcal{J}_\beta(\theta, \phi; x)
= \underbrace{-\,\mathbb{E}_{q_\phi(z \mid x)}\big[\log p_\theta(x \mid z)\big]}_{R(x)\ \text{(reconstruction loss)}}
\;+\; \beta\, \underbrace{\mathrm{KL}\big(q_\phi(z \mid x) \parallel p(z)\big)}_{K(x)} .
$$

- **The sign matters.** $R(x) \ge 0$ and $K(x) \ge 0$, and a better model has a
  *lower* $\mathcal{J}$. If the training loss goes up, the ELBO sign is wrong.
- **β = 1:** $\mathcal{J}_1 = -\mathcal{L}$, the negative ELBO, an upper bound on
  $-\log p_\theta(x)$. This is the standard VAE.
- **β > 1:** the KL is weighted more (the β-VAE of Higgins et al., 2017). Codes
  are pushed harder towards the prior, so the model stores less information per
  image. We expect blurrier reconstructions but more regular latent spaces, and
  very large β causes posterior collapse (Experiment D).
- **β = 0:** the KL disappears. Nothing ties $q_\phi$ to the prior, and the model
  becomes a plain (noisy) autoencoder (Experiment E).
- **What we report.** For every β we also log the *unweighted* negative ELBO,
  $R(x) + K(x)$. This is the same quantity for every model, so it can be
  compared across the β sweep. $\mathcal{J}_\beta$ itself depends on β.

## 4. Reconstruction term for a Bernoulli likelihood

### 4.1 From Bernoulli to binary cross-entropy

The decoder outputs one logit $\ell_i(z)$ per pixel. We model the pixels as
independent given $z$, each Bernoulli with probability
$\pi_i(z) = \operatorname{sigmoid}(\ell_i(z)) = 1 / (1 + e^{-\ell_i(z)})$:

$$
p_\theta(x \mid z) = \prod_{i=1}^{D} \pi_i^{\,x_i} (1 - \pi_i)^{1 - x_i} .
$$

Taking the log turns the product into a sum over pixels:

$$
\log p_\theta(x \mid z) = \sum_{i=1}^{D} \Big[ x_i \log \pi_i + (1 - x_i) \log(1 - \pi_i) \Big] ,
$$

so the negative log-likelihood is the **binary cross-entropy summed over the
784 pixels**:

$$
-\log p_\theta(x \mid z) = \sum_{i=1}^{D} \mathrm{BCE}(\pi_i, x_i),
\qquad \mathrm{BCE}(\pi, x) = -x \log \pi - (1 - x) \log(1 - \pi).
$$

The pixels must be in [0, 1]. With raw values in [0, 255], the factor
$(1 - x_i)$ becomes negative and the expression stops being a valid loss.

### 4.2 Computing it from logits (numerical stability)

Computing $\pi_i$ first and then $\log \pi_i$ breaks down when the sigmoid
saturates: $\pi_i$ rounds to exactly 0 or 1 and the log becomes $-\infty$.
Instead we write the loss directly in terms of the logit. Using
$\log \operatorname{sigmoid}(\ell) = -\operatorname{softplus}(-\ell)$,
$\log(1 - \operatorname{sigmoid}(\ell)) = -\operatorname{softplus}(\ell)$ and
$\operatorname{softplus}(-\ell) = \operatorname{softplus}(\ell) - \ell$, where
$\operatorname{softplus}(t) = \log(1 + e^{t})$:

$$
\mathrm{BCE}\big(\operatorname{sigmoid}(\ell), x\big)
= x\, \operatorname{softplus}(-\ell) + (1 - x)\, \operatorname{softplus}(\ell)
= \operatorname{softplus}(\ell) - x\,\ell .
$$

This is what `torch.nn.functional.binary_cross_entropy_with_logits` computes in
a numerically stable way. The decoder therefore outputs raw logits with no
final sigmoid. We apply the sigmoid only when we want images to display.

### 4.3 Estimating the expectation

$R(x) = -\mathbb{E}_{q_\phi}[\log p_\theta(x \mid z)]$ has no closed form,
because $z$ passes through the decoder network. We use a Monte Carlo estimate
with a single sample per image per training step:

$$
R(x) \approx -\log p_\theta\big(x \mid z^{(1)}\big),
\qquad z^{(1)} \sim q_\phi(z \mid x).
$$

The estimate is unbiased. One sample is enough because every step already
averages over $B = 128$ images, and fresh samples are drawn at every step
(Kingma & Welling, 2013). Section 7 shows how the sample is drawn so that
gradients still flow.

### 4.4 Why Bernoulli and not a fixed-variance Gaussian

1. **It matches the data range.** Pixels live in [0, 1] and most Fashion-MNIST
   pixels are near 0 (background). The sigmoid keeps the decoder's predicted
   intensities in [0, 1] automatically.
2. **It has no hidden weighting knob.** A Gaussian $\mathcal{N}(x \mid \hat{x}(z), \sigma_x^2 I)$
   gives
   $-\log p = \frac{1}{2\sigma_x^2}\lVert x - \hat{x}(z)\rVert^2 + \frac{D}{2}\log(2\pi\sigma_x^2)$.
   The chosen $\sigma_x^2$ multiplies the reconstruction term, so it changes the
   balance with the KL exactly as $1/\beta$ would. Choosing $\sigma_x^2$ would
   be an unreported second β, which would confound Experiment A. The Bernoulli
   likelihood has no such free scale, so β is the only knob.
3. **It's the standard choice for (Fashion-)MNIST.** That makes our numbers
   comparable with the literature.

*Caveat:* Fashion-MNIST pixels are grey levels, not 0/1 values. Using
fractional $x_i$ as Bernoulli targets is a widespread approximation: the
"likelihood" is then not a normalised density over continuous images, so our
nats are not an exact log-likelihood (Loaiza-Ganem & Cunningham, 2019). This
doesn't affect our comparisons, because every run uses the same likelihood.

## 5. Closed-form KL between a diagonal Gaussian and $\mathcal{N}(0, I)$

### 5.1 The KL splits over dimensions

Both $q_\phi(z \mid x) = \prod_j \mathcal{N}(z_j \mid \mu_j, \sigma_j^2)$ and
$p(z) = \prod_j \mathcal{N}(z_j \mid 0, 1)$ factorise over the $d$ coordinates,
so the log-ratio is a sum of one-dimensional terms:

$$
\log \frac{q_\phi(z \mid x)}{p(z)} = \sum_{j=1}^{d} \log \frac{q_j(z_j)}{p_j(z_j)} .
$$

The $j$-th summand depends only on $z_j$, and under $q_\phi$ the marginal of
$z_j$ is $q_j$. Taking expectations gives

$$
\mathrm{KL}\big(q_\phi(z \mid x) \parallel p(z)\big) = \sum_{j=1}^{d} \mathrm{KL}\big(q_j \parallel p_j\big).
$$

It is enough to solve the one-dimensional case.

### 5.2 One dimension

Drop the index $j$. For $q = \mathcal{N}(\mu, \sigma^2)$ and $p = \mathcal{N}(0, 1)$:

$$
\log q(z) = -\tfrac{1}{2}\log(2\pi) - \tfrac{1}{2}\log\sigma^2 - \frac{(z - \mu)^2}{2\sigma^2},
\qquad
\log p(z) = -\tfrac{1}{2}\log(2\pi) - \frac{z^2}{2} .
$$

The $\log(2\pi)$ terms cancel:

$$
\log q(z) - \log p(z) = -\tfrac{1}{2}\log\sigma^2 - \frac{(z - \mu)^2}{2\sigma^2} + \frac{z^2}{2} .
$$

Take the expectation under $z \sim q$, using two moments of a Gaussian:
$\mathbb{E}_q[(z - \mu)^2] = \sigma^2$ (the variance) and
$\mathbb{E}_q[z^2] = \operatorname{Var}(z) + (\mathbb{E}_q z)^2 = \sigma^2 + \mu^2$:

$$
\mathrm{KL}(q \parallel p)
= -\tfrac{1}{2}\log\sigma^2 - \frac{\sigma^2}{2\sigma^2} + \frac{\sigma^2 + \mu^2}{2}
= \tfrac{1}{2}\big(\mu^2 + \sigma^2 - \log\sigma^2 - 1\big).
$$

### 5.3 Result in encoder outputs

Summing over dimensions:

$$
\boxed{\;K(x) = \mathrm{KL}\big(q_\phi(z \mid x) \parallel p(z)\big)
= -\frac{1}{2}\sum_{j=1}^{d}\Big(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\Big)\;}
$$

This is the formula in the project guidelines. Written with what the encoder
actually outputs, $\mu_j$ and $s_j = \log\sigma_j^2$, so that
$\sigma_j^2 = e^{s_j}$:

$$
K(x) = \frac{1}{2}\sum_{j=1}^{d}\Big(\mu_j^2 + e^{s_j} - s_j - 1\Big).
$$

## 6. Per-dimension KL

The contribution of one latent dimension $j$ for one image is

$$
K_j(x) = \frac{1}{2}\Big(\mu_j^2 + e^{s_j} - s_j - 1\Big), \qquad K(x) = \sum_{j=1}^{d} K_j(x).
$$

**It is never negative, and it is zero only at the prior.** The function
$f(t) = e^{t} - t - 1$ has $f'(t) = e^{t} - 1$, which is zero only at $t = 0$,
and $f(0) = 0$ is its minimum, so $f(s_j) \ge 0$. Also $\mu_j^2 \ge 0$. Hence
$K_j \ge 0$, with equality **exactly** when $\mu_j = 0$ and $s_j = 0$. In
floating point this case is also exact: $0 + e^{0} - 0 - 1 = 1 - 1 = 0$. This is
required test 1.

**What we log.** For each dimension, the batch (or epoch) average
$\bar{K}_j = \frac{1}{B}\sum_{b=1}^{B} K_j(x_b)$, a vector of length $d$. Its
entries sum to the batch-averaged KL term, so the vector shows how the total KL
is shared out among the dimensions.

**Why it detects posterior collapse (Experiment D).** If $\bar{K}_j \approx 0$,
then $q_\phi(z_j \mid x) \approx \mathcal{N}(0, 1)$ for every image: dimension
$j$ looks the same whatever the input, so it carries no information about $x$,
and the decoder learns to ignore it. More formally, averaged over the data,
$\mathbb{E}_x\big[\mathrm{KL}(q_\phi(z_j \mid x) \parallel p(z_j))\big] = I_q(x; z_j) + \mathrm{KL}\big(q_\phi(z_j) \parallel p(z_j)\big) \ge I_q(x; z_j)$
(Hoffman & Johnson, 2016). A near-zero average KL therefore forces the mutual
information between the image and that dimension to be near zero. Active
dimensions show up as tall bars and collapsed ones as bars at zero.

## 7. Reparameterisation trick

**The problem.** The gradient of the reconstruction term with respect to the
encoder parameters $\phi$ is

$$
\nabla_\phi\, \mathbb{E}_{q_\phi(z \mid x)}\big[\log p_\theta(x \mid z)\big].
$$

The *distribution* we average over depends on $\phi$. Drawing $z$ from it is a
random step with no derivative: if we sample $z$ and then compute
$\log p_\theta(x \mid z)$, backpropagation stops at $z$ and the encoder gets no
signal from the reconstruction term.

**The fix.** A Gaussian sample can be written as a deterministic, differentiable
function of the parameters plus noise that doesn't depend on them:

$$
z = \mu_\phi(x) + \sigma_\phi(x) \odot \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I_d), \qquad \sigma_\phi(x) = \exp\!\big(\tfrac{1}{2}\, s_\phi(x)\big).
$$

Each coordinate is a shifted and scaled standard normal, so
$z_j \sim \mathcal{N}(\mu_j, \sigma_j^2)$: exactly the same distribution as
before. The expectation is now over $\varepsilon$, whose distribution has no
$\phi$ in it, so the gradient can move inside:

$$
\nabla_\phi\, \mathbb{E}_{\varepsilon \sim \mathcal{N}(0, I)}\Big[\log p_\theta\big(x \mid \mu_\phi(x) + \sigma_\phi(x) \odot \varepsilon\big)\Big]
= \mathbb{E}_{\varepsilon}\Big[\nabla_\phi \log p_\theta\big(x \mid \mu_\phi(x) + \sigma_\phi(x) \odot \varepsilon\big)\Big] .
$$

We estimate this with the single sample from Section 4.3, and ordinary
backpropagation computes it. The path through the sample has the simple local
derivatives $\partial z_j / \partial \mu_j = 1$ and
$\partial z_j / \partial s_j = \tfrac{1}{2}\sigma_j \varepsilon_j$. This
gradient estimator has much lower variance than the general-purpose score
function (REINFORCE) estimator, which is why VAEs train reliably.

**Training versus evaluation.** We sample $z$ during training and when
computing the validation and test ELBO. Figures that need one deterministic code
per image (reconstruction grids, latent scatter plots, traversals,
interpolations) use the posterior mean $z = \mu_\phi(x)$.

## 8. Why the encoder predicts log-variance

1. **No constraint to enforce.** A variance must be strictly positive, but a
   linear output layer produces any real number. Predicting
   $s = \log\sigma^2 \in \mathbb{R}$ and setting $\sigma^2 = e^{s}$ makes the
   variance positive automatically, with no clipping or special activation.
2. **Numerical stability.** The KL contains $\log\sigma^2$. If the network
   output $\sigma^2$ directly, values near 0 would send $\log\sigma^2 \to -\infty$,
   and the gradient of the log, $1/\sigma^2$, would explode. With $s$ as the
   output, that term is just $s$, linear with gradient 1. The whole KL term
   $\tfrac12(\mu^2 + e^{s} - s - 1)$ is smooth everywhere.
3. **Good scale for learning.** Posterior standard deviations can range over
   several orders of magnitude, for example from about 1 for a collapsed
   dimension to 0.01 for a very informative one. On a log scale this range is
   a modest interval of $s$ values, which is easier for a network to output and
   for Adam to adjust.

(If $s$ ever became very large, $e^{s}$ could overflow. Clamping $s$ to a wide
range is an optional safeguard. We will note it in the report if we need it.)

## 9. Reduction convention (how the per-image terms become one loss)

For a mini-batch $\{x_b\}_{b=1}^{B}$, with one reparameterised sample
$z_b = \mu_b + \sigma_b \odot \varepsilon_b$ per image:

$$
R_b = \sum_{i=1}^{D} \Big[\operatorname{softplus}\big(\ell_i(z_b)\big) - x_{b,i}\,\ell_i(z_b)\Big],
\qquad
K_b = \frac{1}{2}\sum_{j=1}^{d}\Big(\mu_{b,j}^2 + e^{s_{b,j}} - s_{b,j} - 1\Big),
$$

$$
\boxed{\;\text{loss} = \frac{1}{B}\sum_{b=1}^{B} R_b \;+\; \beta\,\frac{1}{B}\sum_{b=1}^{B} K_b\;}
$$

- **Both terms are summed within an image** (over the 784 pixels, or over the
  $d$ latent dimensions) **and averaged over the batch**. Both are then
  "nats per image", so β means what the derivation says it means.
- **Pitfall:** PyTorch's BCE functions default to `reduction="mean"`, which
  averages over all $B \times 784$ elements. That divides the reconstruction
  term by 784 while the KL is still summed over dimensions, so the effective
  weight on the KL becomes $784\,\beta$ instead of $\beta$. This pushes the
  model towards posterior collapse for no visible reason. We therefore use
  `reduction="none"`, sum over pixels, then take the mean over the batch.
- **Epoch averages:** the last mini-batch may be smaller than $B$. Epoch-level
  numbers are therefore computed as (sum over all images) / (number of images),
  not as a plain mean of batch means.
- **Reported quantities, all in nats per image:** reconstruction $\bar{R}$, KL
  $\bar{K}$, the per-dimension vector $(\bar{K}_1, \dots, \bar{K}_d)$, the
  negative ELBO $\bar{R} + \bar{K}$, and the training loss $\bar{R} + \beta\bar{K}$.

## 10. Implementation map

Line numbers refer to the code as of Phase 11 (model, loss and training code
unchanged since Phases 5–8). Update them if the files change.

| Derivation step | Equation (section) | File | Line(s) |
|---|---|---|---|
| Encoder outputs $\mu$ and $s = \log\sigma^2$ (two linear heads, no activation) | §1.2, §8 | `src/model.py` | 48–49, 53 |
| $\sigma = \exp(s/2)$ | §7, §8 | `src/model.py` | 120 |
| $\varepsilon \sim \mathcal{N}(0, I)$ | §7 | `src/model.py` | 121 |
| $z = \mu + \sigma \odot \varepsilon$ | §7 | `src/model.py` | 122 |
| Decoder outputs logits $\ell(z)$, no final sigmoid | §4.2 | `src/model.py` | 75, 82 |
| BCE from logits, $\operatorname{softplus}(\ell) - x\ell$ per pixel | §4.1–4.2 | `src/loss.py` | 40 |
| $R_b$: sum over the 784 pixels | §4.1, §9 | `src/loss.py` | 41 |
| Per-dimension KL $\tfrac12(\mu_j^2 + e^{s_j} - s_j - 1)$ | §5.2, §6 | `src/loss.py` | 50 |
| $K_b = \sum_j K_{b,j}$ | §5.3 | `src/loss.py` | 55, 72 |
| Mean over batch: reconstruction | §9 | `src/loss.py` | 70 |
| Mean over batch: KL | §9 | `src/loss.py` | 72 |
| Training loss $\bar{R} + \beta \bar{K}$ | §3, §9 | `src/loss.py` | 74 |
| Negative ELBO $\bar{R} + \bar{K}$ (reported) | §3 | `src/loss.py` | 77 |
| Per-dimension KL averaged over the batch, $\bar{K}_j$ | §6 | `src/loss.py` | 78 |
| Minimise the loss (gradient step on $-$ELBO) | §3 | `src/train.py` | 163, 171 |
| Test: $K = 0$ exactly at $\mu = 0,\ s = 0$ | §6 | `tests/test_kl.py` | 17 |
| Reported validation/test $\bar{R}$, $\bar{K}$, $-$ELBO: the same loss code without an optimiser | §3, §9 | `src/eval.py` | 107 |
| (Extension) importance weights $\log w_k = \log p(x \mid z_k) + \log p(z_k) - \log q(z_k \mid x)$, $z_k = \mu + \sigma \odot \varepsilon_k$ | §1.4 | `src/eval.py` | 171, 175–180 |
| (Extension) $\log p(x) \approx \log \frac{1}{K} \sum_k w_k$ (never looser than the ELBO) | §1.4 | `src/eval.py` | 182 |

## Review checklist (for the reviewing member)

- [ ] Every step follows from the previous one; no unexplained jumps.
- [ ] Signs are right: the ELBO is a *lower* bound, and the loss is its negative.
- [ ] The KL is ≥ 0, and equals 0 exactly at $\mu = 0,\ \log\sigma^2 = 0$.
- [ ] The notation matches the table in Section 0 and the code names.
- [ ] Reconstruction and KL use the same reduction (sum within image, mean over batch).
- [ ] The Bernoulli likelihood choice is justified (Section 4.4).
- [ ] Every source used is cited in the report.

## References

- Kingma, D. P., & Welling, M. (2013). *Auto-Encoding Variational Bayes.* arXiv:1312.6114.
- Doersch, C. (2016). *Tutorial on Variational Autoencoders.* arXiv:1606.05908.
- Higgins, I., et al. (2017). *β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework.* ICLR.
- Hoffman, M. D., & Johnson, M. J. (2016). *ELBO surgery: yet another way to carve up the variational evidence lower bound.* NIPS Workshop on Advances in Approximate Bayesian Inference.
- Loaiza-Ganem, G., & Cunningham, J. P. (2019). *The continuous Bernoulli: fixing a pervasive error in variational autoencoders.* NeurIPS.
