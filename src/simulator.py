"""
A/B test simulation engine.

Runs thousands of controlled experiments where we know the true effect, then
measures how often standard analysis decisions (reject H0 / accept H0) match
ground truth across different sample sizes and effect sizes.

Used to produce the decision guide: "if your treatment effect is 1% and your
weekly sample is 5k, you'll detect it about X% of the time at alpha=0.05".

Results are persisted to SQLite so multiple simulation runs can be compared
without recomputation.
"""

from __future__ import annotations

import logging
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger("ab_sim")

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "simulations.sqlite"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS simulation_run (
    run_id            TEXT PRIMARY KEY,
    created_at        TIMESTAMP NOT NULL,
    n_per_arm         INTEGER NOT NULL,
    baseline_rate     REAL    NOT NULL,
    true_lift         REAL    NOT NULL,
    n_iterations      INTEGER NOT NULL,
    alpha             REAL    NOT NULL,
    notes             TEXT
);

CREATE TABLE IF NOT EXISTS simulation_result (
    result_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            TEXT NOT NULL REFERENCES simulation_run(run_id),
    iteration         INTEGER NOT NULL,
    control_conv      INTEGER NOT NULL,
    treatment_conv    INTEGER NOT NULL,
    observed_lift     REAL    NOT NULL,
    p_value           REAL    NOT NULL,
    ci_lower          REAL    NOT NULL,
    ci_upper          REAL    NOT NULL,
    rejected_h0       INTEGER NOT NULL,
    bayes_p_better    REAL    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_result_run ON simulation_result(run_id);
"""


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(SCHEMA)


# ---------------------------------------------------------------------------
# Single-experiment analysis
# ---------------------------------------------------------------------------
@dataclass
class ExperimentResult:
    control_conv: int
    treatment_conv: int
    observed_lift: float
    p_value: float
    ci_lower: float
    ci_upper: float
    rejected_h0: bool
    bayes_p_better: float


def analyze_experiment(c_conv: int, c_n: int,
                       t_conv: int, t_n: int,
                       alpha: float = 0.05) -> ExperimentResult:
    """Run frequentist + Bayesian analysis on a single experiment."""
    c_rate = c_conv / c_n
    t_rate = t_conv / t_n
    observed_lift = t_rate - c_rate

    # Two-proportion z-test
    pooled = (c_conv + t_conv) / (c_n + t_n)
    se = np.sqrt(pooled * (1 - pooled) * (1 / c_n + 1 / t_n))
    z = observed_lift / se if se > 0 else 0
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))

    # Wald CI on the lift
    se_diff = np.sqrt(c_rate * (1 - c_rate) / c_n +
                      t_rate * (1 - t_rate) / t_n)
    crit = stats.norm.ppf(1 - alpha / 2)
    ci_lower = observed_lift - crit * se_diff
    ci_upper = observed_lift + crit * se_diff

    # Bayesian P(treatment > control) with weak Beta(1,1) priors
    n_samples = 5000
    c_samples = np.random.beta(c_conv + 1, c_n - c_conv + 1, n_samples)
    t_samples = np.random.beta(t_conv + 1, t_n - t_conv + 1, n_samples)
    bayes_p_better = float(np.mean(t_samples > c_samples))

    return ExperimentResult(
        control_conv=c_conv,
        treatment_conv=t_conv,
        observed_lift=float(observed_lift),
        p_value=float(p_value),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        rejected_h0=bool(p_value < alpha),
        bayes_p_better=bayes_p_better,
    )


# ---------------------------------------------------------------------------
# Simulation loop
# ---------------------------------------------------------------------------
def run_simulation(
    n_per_arm: int,
    baseline_rate: float,
    true_lift: float,
    n_iterations: int = 1000,
    alpha: float = 0.05,
    notes: str = "",
) -> str:
    """Repeatedly simulate a randomized experiment with known ground truth."""
    run_id = uuid.uuid4().hex[:12]
    log.info("RUN %s  n_per_arm=%d  baseline=%.3f  true_lift=%+.3f  iters=%d",
             run_id, n_per_arm, baseline_rate, true_lift, n_iterations)

    treatment_rate = baseline_rate + true_lift
    rng = np.random.default_rng(seed=hash(run_id) % (2**32))

    results = []
    t0 = time.time()
    for i in range(n_iterations):
        c_conv = int(rng.binomial(n_per_arm, baseline_rate))
        t_conv = int(rng.binomial(n_per_arm, treatment_rate))
        r = analyze_experiment(c_conv, n_per_arm, t_conv, n_per_arm, alpha)
        results.append((run_id, i, c_conv, t_conv,
                        r.observed_lift, r.p_value, r.ci_lower, r.ci_upper,
                        int(r.rejected_h0), r.bayes_p_better))
    elapsed = time.time() - t0

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO simulation_run "
            "(run_id, created_at, n_per_arm, baseline_rate, true_lift, "
            " n_iterations, alpha, notes) "
            "VALUES (?, datetime('now'), ?, ?, ?, ?, ?, ?)",
            (run_id, n_per_arm, baseline_rate, true_lift,
             n_iterations, alpha, notes),
        )
        conn.executemany(
            "INSERT INTO simulation_result "
            "(run_id, iteration, control_conv, treatment_conv, observed_lift, "
            " p_value, ci_lower, ci_upper, rejected_h0, bayes_p_better) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            results,
        )
        conn.commit()

    rejections = sum(r[8] for r in results)
    power = rejections / n_iterations
    log.info("  power=%.3f  (%d/%d rejected H0)  [%.2fs]",
             power, rejections, n_iterations, elapsed)
    return run_id


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------
def main() -> None:
    init_db()

    sample_sizes = [1_000, 5_000, 10_000, 25_000]
    effect_sizes = [0.0, 0.005, 0.01, 0.02, 0.03]

    for n in sample_sizes:
        for lift in effect_sizes:
            run_simulation(
                n_per_arm=n,
                baseline_rate=0.12,
                true_lift=lift,
                n_iterations=500,
                notes=f"sweep n={n} lift={lift}",
            )

    log.info("done. results in %s", DB_PATH)


if __name__ == "__main__":
    main()
