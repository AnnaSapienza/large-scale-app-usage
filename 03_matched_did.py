"""
03_matched_did.py
=================

Matched difference-in-differences (DiD) with a dose-response stratification
by treatment intensity, and a bootstrap confidence interval on the median
effect.

This is the matched two-period analysis: each treated user is paired with
matched counterparts, and we measure how the treated-vs-matched relative
difference in an outcome *changes* from a baseline period (period 0) to a
follow-up period (period 1). That change-in-difference is a
difference-in-differences at the matched-pair level.

The procedure is generic over the outcome. In this study it was applied
unchanged to multiple outcome families (e.g. sleep measures and
physical-activity measures); each outcome is specified only by its column
names, so adapting to a new family is configuration, not code.

------------------------------------------------------------------------
PROCEDURE
------------------------------------------------------------------------
For each outcome and each matched (user, counterpart) row:

1. Period relative difference, for period p in {0, 1}:
       rel_diff_p = 200 * (treated_p - control_p) / (treated_p + control_p)
   defined as 0 when both sides are 0.
2. Pair-level DiD:
       delta_ij = rel_diff_1 - rel_diff_0
3. Collapse to one value per (treatment, user) by the median of delta_ij
   over that user's matched counterparts:
       delta_i = median_j(delta_ij)
4. Dose-response stratification: for each treatment, form cumulative
   strata of users by treatment intensity. The strata are "more than 0
   min" (strict, any use) and "at least 10/30/60 min" (inclusive); they
   are nested by design. (Adopters all have positive intensity, so the
   ">0" stratum is effectively "all adopters".)
5. Bootstrap the across-user median of delta_i within each
   (treatment, stratum), 10,000 resamples, for a CI.

------------------------------------------------------------------------
INPUT CONTRACT
------------------------------------------------------------------------
A pandas DataFrame with one row per matched (treatment, user, counterpart)
pair, carrying, for each outcome and each period p in {0, 1}:

    treatment    : treatment identifier (e.g. an app)        -> `treatment`
    user         : treated-user identifier                   -> `user`
    intensity    : treated user's treatment intensity, used
                   for the dose-response strata (seconds)     -> `intensity`
    <outcome>_treated_<p> : treated user's outcome in period p
    <outcome>_control_<p> : matched counterpart's outcome in period p

The treated/control/period column names are supplied per outcome via
`OutcomeSpec`, so any naming convention works.

------------------------------------------------------------------------
OUTPUT
------------------------------------------------------------------------
A tidy pandas DataFrame, one row per (treatment, outcome, stratum):

    treatment, outcome, stratum, threshold_min, n_users,
    median, std, ci_low, ci_high

------------------------------------------------------------------------
NOTES
------------------------------------------------------------------------
- The bootstrap is seeded (`seed`) for reproducible CIs; the original
  analysis was unseeded, so released numbers are stable but may differ in
  the last digits from a previously reported run.
- A synthetic generator is provided: `python 03_matched_did.py`.
"""

from __future__ import annotations

import operator as _op
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

N_BOOTSTRAP = 10_000

# Cumulative dose-response strata as (comparison, threshold-seconds) pairs.
# Matches the study's "more than 0 min (any use), at least 10/30/60 min":
# the first stratum is strict (> 0), the rest inclusive (>= threshold).
USAGE_STRATA: Dict[str, Tuple] = {
    ">0 min": (_op.gt, 0.0),
    ">=10 min": (_op.ge, 60 * 10.0),
    ">=30 min": (_op.ge, 60 * 30.0),
    ">=60 min": (_op.ge, 60 * 60.0),
}


@dataclass(frozen=True)
class OutcomeSpec:
    """Column names for one outcome across the two periods.

    `treated_p` / `control_p` give the treated-user and matched-counterpart
    outcome columns for period p in {0, 1}.
    """

    name: str
    treated_0: str
    control_0: str
    treated_1: str
    control_1: str


@dataclass(frozen=True)
class DiDConfig:
    """Configuration for the matched DiD dose-response analysis.

    Attributes
    ----------
    treatment : treatment-identifier column (e.g. app).
    user : treated-user identifier column.
    intensity : treated-user treatment-intensity column (seconds), used to
        build the cumulative dose-response strata.
    outcomes : one `OutcomeSpec` per outcome to analyze.
    strata : ordered mapping {label: (comparison, threshold-seconds)};
        users are kept where `comparison(intensity, threshold)` holds.
        The default keeps "more than 0" (strict) and "at least 10/30/60"
        (inclusive), giving nested cumulative strata.
    n_bootstrap : number of bootstrap resamples.
    seed : RNG seed for reproducible CIs.
    """

    treatment: str = "treatment"
    user: str = "user"
    intensity: str = "intensity"
    outcomes: List[OutcomeSpec] = field(default_factory=list)
    strata: Dict[str, Tuple] = field(default_factory=lambda: dict(USAGE_STRATA))
    n_bootstrap: int = N_BOOTSTRAP
    seed: int = 42


def _symmetric_rel_diff(treated: pd.Series, control: pd.Series) -> pd.Series:
    """200 * (treated - control) / (treated + control); 0 when both are 0."""
    denom = treated + control
    out = 200.0 * (treated - control) / denom
    both_zero = (treated == 0) & (control == 0)
    return out.where(~both_zero, 0.0)


def compute_user_deltas(df: pd.DataFrame, cfg: DiDConfig) -> pd.DataFrame:
    """Per-(treatment, user) median DiD (`delta_i`) for each outcome.

    Returns a DataFrame with columns: treatment, user, intensity, and one
    `delta_<outcome>` column per outcome.
    """
    work = df.copy()

    delta_cols = []
    for spec in cfg.outcomes:
        rel0 = _symmetric_rel_diff(work[spec.treated_0], work[spec.control_0])
        rel1 = _symmetric_rel_diff(work[spec.treated_1], work[spec.control_1])
        work[f"delta_{spec.name}_ij"] = rel1 - rel0
        delta_cols.append(f"delta_{spec.name}_ij")

    # Median pair-level DiD per (treatment, user); mean intensity per user.
    agg = {col: "median" for col in delta_cols}
    agg[cfg.intensity] = "mean"
    grouped = (
        work.groupby([cfg.treatment, cfg.user]).agg(agg).reset_index()
    )

    rename = {f"delta_{s.name}_ij": f"delta_{s.name}" for s in cfg.outcomes}
    return grouped.rename(columns=rename)


def _bootstrap_median_ci(
    values: np.ndarray, n_bootstrap: int, rng: np.random.Generator
) -> Tuple[float, float, float, float]:
    """Bootstrap CI of the median; returns (median, std, ci_low, ci_high)."""
    values = values[~np.isnan(values)]
    if values.size == 0:
        return (np.nan, np.nan, np.nan, np.nan)
    idx = rng.integers(0, values.size, size=(n_bootstrap, values.size))
    boot = np.median(values[idx], axis=1)
    return (
        float(np.median(boot)),
        float(np.std(boot)),
        float(np.percentile(boot, 2.5)),
        float(np.percentile(boot, 97.5)),
    )


def run_matched_did(df: pd.DataFrame, cfg: DiDConfig) -> pd.DataFrame:
    """End-to-end: pair DiD -> per-user median -> dose-response bootstrap CIs."""
    deltas = compute_user_deltas(df, cfg)
    rng = np.random.default_rng(cfg.seed)
    records = []

    for treatment, t_df in deltas.groupby(cfg.treatment):
        for label, (compare, threshold) in cfg.strata.items():
            # Cumulative stratum: "more than 0" (strict) or "at least X"
            # (inclusive), per the stratum's comparison operator. Adopters
            # all have positive intensity, so ">0" == "all adopters".
            subset = t_df[compare(t_df[cfg.intensity], threshold)]
            n_users = subset[cfg.user].nunique()
            for spec in cfg.outcomes:
                median, std, lo, hi = _bootstrap_median_ci(
                    subset[f"delta_{spec.name}"].to_numpy(),
                    cfg.n_bootstrap,
                    rng,
                )
                records.append(
                    {
                        "treatment": treatment,
                        "outcome": spec.name,
                        "stratum": label,
                        "threshold_min": threshold / 60.0,
                        "n_users": n_users,
                        "median": median,
                        "std": std,
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )

    return pd.DataFrame.from_records(records)


# --------------------------------------------------------------------------
# Synthetic data so the script runs end-to-end without the real dataset.
# --------------------------------------------------------------------------
def make_synthetic_did_data(
    cfg: DiDConfig,
    n_treatments: int = 3,
    n_users: int = 500,
    n_matches: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Fake matched two-period data matching the INPUT CONTRACT."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_treatments):
        for u in range(n_users):
            intensity = float(rng.exponential(1800))  # seconds
            for _ in range(n_matches):
                row = {
                    cfg.treatment: f"treatment_{t}",
                    cfg.user: f"user_{t}_{u}",
                    cfg.intensity: intensity,
                }
                for spec in cfg.outcomes:
                    base = rng.normal(100, 10)
                    row[spec.treated_0] = base + rng.normal(0, 5)
                    row[spec.control_0] = base + rng.normal(0, 5)
                    row[spec.treated_1] = base + rng.normal(2, 5)
                    row[spec.control_1] = base + rng.normal(0, 5)
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """Run the matched DiD on synthetic data.

    Each outcome is defined by an `OutcomeSpec` naming its treated/control
    columns in the baseline (period 0) and follow-up (period 1) periods.
    The same configuration shape applies to any outcome family, e.g. sleep
    measures or physical-activity measures:

        DiDConfig(outcomes=[
            OutcomeSpec("<outcome_a>",
                        "<a>_treated_0", "<a>_control_0",
                        "<a>_treated_1", "<a>_control_1"),
            OutcomeSpec("<outcome_b>", ...),
        ])
    """
    cfg = DiDConfig(
        outcomes=[
            OutcomeSpec(
                "outcome_a",
                "a_treated_0", "a_control_0", "a_treated_1", "a_control_1",
            ),
            OutcomeSpec(
                "outcome_b",
                "b_treated_0", "b_control_0", "b_treated_1", "b_control_1",
            ),
        ],
    )

    df = make_synthetic_did_data(cfg)
    results = run_matched_did(df, cfg)

    pd.set_option("display.width", 120)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
