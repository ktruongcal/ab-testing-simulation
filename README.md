# A/B Testing Simulation & Statistical Analysis

Simulates thousands of controlled randomized experiments with known ground truth, then measures how often standard statistical tests reach the right conclusion. Used to produce a decision guide that helps experiment owners plan tests before they run them — answering "how big a sample do I need to detect a 1% lift?" with empirical numbers instead of formulas.

## What it does

1. **Simulate** — given a baseline conversion rate, a known true lift, and per-arm sample size, draws synthetic control and treatment outcomes from binomial distributions.
2. **Analyze** — for each simulated experiment, runs:
   - Two-proportion z-test (p-value, decision at α=0.05)
   - Wald confidence interval on the lift
   - Bayesian posterior P(treatment > control) with weak Beta(1,1) priors
3. **Persist** — every simulation iteration is written to SQLite, so successive runs don't need to recompute.
4. **Report** — pulls power curves, false positive rates, and frequentist–Bayesian agreement from the persistent store.

## Sample output

A 4 × 5 sweep over sample sizes and effect sizes, 500 iterations each (10,000 total experiments):

**Statistical power** — fraction of simulated experiments that correctly detected a real lift:
```
true_lift  0.000  0.005  0.010  0.020  0.030
n_per_arm
     1000  0.050  0.062  0.096  0.280  0.522
     5000  0.054  0.130  0.374  0.840  0.996
    10000  0.066  0.202  0.530  0.992  1.000
    25000  0.046  0.396  0.918  1.000  1.000
```

Read this as: "if your true lift is 1pp and you have 10k per arm, you'll detect it about 53% of the time at α=0.05". That's a useful answer — it tells you to either grow the sample or accept the miss rate.

**False positive rate** when there's no real effect:
```
 n_per_arm  false_positive_rate
      1000                0.050
      5000                0.054
     10000                0.066
     25000                0.046
```

Right at the α=0.05 target, which validates the test is calibrated.

**Frequentist vs Bayesian agreement** — how often `p<0.05` and `P(B>A)>0.95` give the same call. Usually high; divergence is informative.

## Why this design

- **Persistence over recompute.** Iterations land in SQLite indexed by `run_id`. Comparing yesterday's sweep against today's, or pulling power for a single (N, lift) pair after the fact, is a SQL query — not a re-simulation.
- **Both frequentist and Bayesian.** Running both on every experiment shows where they agree (most of the time) and where they don't (small samples, borderline effects), which is the more honest answer when a stakeholder asks "is this real?"
- **Calibration check baked in.** Every report includes the false positive rate at `true_lift=0`. If that's far from α, something's broken — bug, biased simulator, leak — and you find out before trusting the rest of the table.

## Running it

```bash
pip install -r requirements.txt
python src/simulator.py   # runs the sweep (~12 seconds for 10k experiments)
python src/analyze.py     # generates the decision guide tables
```

Outputs land in `data/reports/`:
- `power_table.csv` — full N × lift power matrix
- `false_positive_rate.csv` — calibration check
- `bayesian_frequentist_agreement.csv` — where the two methods diverge

## Layout

```
ab-testing-simulation/
├── src/
│   ├── simulator.py   # simulation engine + SQLite persistence
│   └── analyze.py     # post-hoc analysis queries
└── data/
    ├── simulations.sqlite
    └── reports/        # CSV decision guide
```

## Trade-offs I made

- **Binomial outcomes only.** The simulator covers conversion-rate tests (clicks, signups, purchases). Continuous outcomes (revenue, session length) need a different sampler. The framework would extend cleanly — same persistence layer, swap the analysis function.
- **No sequential testing / peeking correction.** This is a fixed-horizon simulation. Tests that look at the data mid-experiment have inflated false positive rates and would need group sequential or always-valid methods.
- **Bayesian uses non-informative priors.** Beta(1,1) is intentional for an apples-to-apples comparison with the frequentist test. With a real informative prior the Bayesian decision would shift, and that's the whole point of using one.
