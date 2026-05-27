"""
Post-simulation analysis.

Reads from the SQLite store and produces the technical decision guide:
"given sample size N and effect size delta, how often will you detect it?"

This is the artifact a PM or experiment owner uses to plan an A/B test
before running it.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "simulations.sqlite"
OUT = ROOT / "data" / "reports"
OUT.mkdir(parents=True, exist_ok=True)


POWER_QUERY = """
    SELECT r.n_per_arm,
           r.true_lift,
           AVG(s.rejected_h0)            AS power,
           AVG(s.p_value)                AS avg_p_value,
           AVG(s.observed_lift)          AS avg_observed_lift,
           AVG(s.ci_upper - s.ci_lower)  AS avg_ci_width
    FROM simulation_run r
    JOIN simulation_result s USING (run_id)
    GROUP BY r.n_per_arm, r.true_lift
    ORDER BY r.n_per_arm, r.true_lift
"""

FALSE_POSITIVE_QUERY = """
    SELECT r.n_per_arm,
           AVG(s.rejected_h0) AS false_positive_rate
    FROM simulation_run r
    JOIN simulation_result s USING (run_id)
    WHERE r.true_lift = 0
    GROUP BY r.n_per_arm
    ORDER BY r.n_per_arm
"""

BAYES_AGREEMENT_QUERY = """
    SELECT r.n_per_arm,
           r.true_lift,
           AVG(CASE WHEN (s.p_value < 0.05) = (s.bayes_p_better > 0.95)
                    THEN 1 ELSE 0 END) AS agreement_rate
    FROM simulation_run r
    JOIN simulation_result s USING (run_id)
    GROUP BY r.n_per_arm, r.true_lift
    ORDER BY r.n_per_arm, r.true_lift
"""


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        power_table = pd.read_sql(POWER_QUERY, conn)
        false_pos = pd.read_sql(FALSE_POSITIVE_QUERY, conn)
        bayes_agree = pd.read_sql(BAYES_AGREEMENT_QUERY, conn)

    power_table.to_csv(OUT / "power_table.csv", index=False)
    false_pos.to_csv(OUT / "false_positive_rate.csv", index=False)
    bayes_agree.to_csv(OUT / "bayesian_frequentist_agreement.csv", index=False)

    print("\nSTATISTICAL POWER BY SAMPLE SIZE & EFFECT SIZE")
    print("(fraction of simulated experiments that correctly detected the lift)")
    pivot = power_table.pivot(index="n_per_arm",
                              columns="true_lift",
                              values="power").round(3)
    print(pivot.to_string())

    print("\nFALSE POSITIVE RATE (true_lift = 0)")
    print("Should be near alpha = 0.05 — this validates the test is calibrated.")
    print(false_pos.round(4).to_string(index=False))

    print("\nFREQUENTIST vs BAYESIAN AGREEMENT")
    print("Rate at which p<0.05 and P(B>A)>0.95 give the same decision.")
    print(bayes_agree.round(3).to_string(index=False))

    print(f"\nreports -> {OUT}")


if __name__ == "__main__":
    main()
