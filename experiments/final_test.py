"""Final numbers on the test set (run once, at the end, for the report).

No decision in the project (architecture, betas, the collapse beta, epochs) is
made from these numbers: they are computed after every experiment, only to
report the final models on images never used in training or validation.

For every primary run (seed s), on the 10,000 test images, in nats per image:
  * recon, KL and negative ELBO, exactly as in training;
  * (optional extension) the importance-sampled negative log-likelihood with
    K samples from q(z|x), a tighter bound than the ELBO.

  tables/final_test_metrics.{csv,md}

    uv run python -m experiments.final_test [--quick] [--reuse-checkpoints]
"""

from __future__ import annotations

from typing import Any

from experiments.common import RUNS, Context, main_for
from src.eval import evaluate, importance_sampled_log_likelihood, write_table

IS_SAMPLES = 500  # K for the importance-sampling estimate (quick mode: 50)


def run(ctx: Context) -> dict[str, Any]:
    k = 50 if ctx.quick else IS_SAMPLES
    rows = []
    for name, spec in RUNS.items():
        if spec.replicate or name == "baseline_seed1023":
            continue
        r = ctx.run(name)
        test = ctx.test_dataset(r.config)
        m = evaluate(r.model, test, r.beta, ctx.device, r.config["batch_size"], r.seed)
        iw = importance_sampled_log_likelihood(r.model, test, ctx.device, num_samples=k, batch_size=50, seed=r.seed)
        rows.append({"run": name, "beta": r.beta, "latent_dim": r.latent_dim, "seed": r.seed,
                     "recon": m["recon"], "kl": m["kl"], "neg_elbo": m["neg_elbo"],
                     "neg_elbo_mc": iw["neg_elbo_mc"], "nll_is": iw["nll_is"],
                     "gap": m["neg_elbo"] - iw["nll_is"], "active_dims": m["active_dims"], "n_test": len(test)})
        print(f"[test] {name}: recon {m['recon']:.2f}, KL {m['kl']:.2f}, -ELBO {m['neg_elbo']:.2f}, "
              f"IS NLL (K={k}) {iw['nll_is']:.2f}")
    write_table(rows, [("run", "run", ""), ("beta", "beta", "g"), ("latent_dim", "d", ""),
                       ("recon", "test recon", ".2f"), ("kl", "test KL", ".2f"), ("neg_elbo", "test -ELBO", ".2f"),
                       ("nll_is", f"test NLL, IS K={k}", ".2f"), ("gap", "-ELBO minus IS NLL", ".2f"),
                       ("active_dims", "active dims", "")],
                ctx.tables_dir / "final_test_metrics")
    return {"rows": rows}


if __name__ == "__main__":
    main_for(run, "Final test-set numbers")
