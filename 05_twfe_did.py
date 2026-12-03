"""
05_twfe_did.py
==============

Two-way fixed-effects (TWFE) difference-in-differences corroborating the
matched DiD analysis. For each adopter, matched controls are collapsed to
their per-adopter median, the data are reshaped to the four-cell
(treated x post) long form, adopter fixed effects are absorbed by
within-adopter demeaning, and the DiD interaction coefficient is estimated
with standard errors clustered on the adopter.

This is the regression counterpart of the matched DiD (03_matched_did.py):
the same adopter-vs-matched-control, pre-vs-post comparison, expressed as a
fixed-effects regression rather than a bootstrap over matched medians.

The estimate is reported over an (treatment x period x usage-stratum) grid,
where usage strata are cumulative dose-response groups defined by adopter
treatment intensity ("more than 0 min" strict, "at least 10/30/60 min"
inclusive), consistent with the matching
analyses.

------------------------------------------------------------------------
PROCEDURE
------------------------------------------------------------------------
1. Collapse the control side to the per-adopter median, giving one
   adopter-collapsed pair per (user, treatment, period-context).
2. Reshape to four rows per adopter: {adopter, control} x {pre, post}.
3. Keep only adopters with all four cells present.
4. Within-adopter demean y and the regressors (treated, post, treated*post)
   to absorb adopter fixed effects.
5. OLS of demeaned y on the demeaned regressors (no intercept); the
   interaction coefficient is the DiD effect, with adopter-clustered SEs.
6. Estimate over the (treatment x period x usage-stratum) grid; skip cells
   with fewer than `min_adopters` adopters or lacking variation.

------------------------------------------------------------------------
INPUT CONTRACT
------------------------------------------------------------------------
A pandas DataFrame with one row per matched (user, control, treatment,
period-context) pair, carrying for each outcome the four columns named in
its `OutcomeSpec`:

    user        : adopter (treated-user) identifier        -> `user`
    treatment   : treatment identifier (e.g. app)          -> `treatment`
    period      : within-treatment context, e.g. weekend   -> `period`
                  flag; used as a grid dimension
    intensity   : adopter treatment intensity (seconds),
                  for the dose-response strata               -> `intensity`
    <outcome>_treated_pre / _treated_post : adopter outcome, pre / post
    <outcome>_control_pre / _control_post : matched-control outcome, pre/post

The adopter fixed-effect / clustering unit is (user, treatment, period).

------------------------------------------------------------------------
OUTPUT
------------------------------------------------------------------------
A tidy pandas DataFrame, one row per (outcome, treatment, period, stratum):

    outcome, unit, treatment, period, usage_stratum, effect, std_err,
    ci_low, ci_high, p_value, n_adopters, note

------------------------------------------------------------------------
NOTES
------------------------------------------------------------------------
- Usage strata are "more than 0 min" (strict) and "at least 10/30/60 min"
  (inclusive), consistent with the matching analyses; adopters all have
  positive intensity by construction, so the ">0" stratum is effectively
  "all adopters".
- `min_adopters` here is the minimum adopters per grid cell; it is a
  different filter from the per-cell minimum in the matching analyses,
  though numerically the same value.
- Outcomes are reported in their native units via a per-outcome scale
  factor (e.g. seconds -> minutes), declared in `OutcomeSpec`.
- A synthetic generator is provided: `python 05_twfe_did.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import operator as _op
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# Cumulative dose-response strata as (comparison, threshold-seconds) pairs.
# Matches the study's "more than 0 min (any use), at least 10/30/60 min":
# the first stratum is strict (> 0), the rest inclusive (>= threshold).
USAGE_STRATA: Dict[str, Tuple] = {
    ">0 min": (_op.gt, 0.0),
    ">=10 min": (_op.ge, 60 * 10.0),
    ">=30 min": (_op.ge, 60 * 30.0),
    ">=60 min": (_op.ge, 60 * 60.0),
}
MIN_ADOPTERS = 100  # minimum adopters per grid cell


@dataclass(frozen=True)
class OutcomeSpec:
    """Column names and reporting unit for one outcome.

    `scale` converts the stored values to the reported unit (e.g. 1/60 for
    seconds -> minutes, 60 for hour-fractions -> minutes, 1 for raw).
    """

    name: str
    treated_pre: str
    treated_post: str
    control_pre: str
    control_post: str
    unit: str = "unit"
    scale: float = 1.0


@dataclass(frozen=True)
class TWFEConfig:
    """Configuration for the TWFE DiD grid.

    Attributes
    ----------
    user / treatment / period / intensity : grid and identifier columns.
    outcomes : one `OutcomeSpec` per outcome.
    strata : ordered {label: (comparison, threshold-seconds)}; adopters
        kept where `comparison(intensity, threshold)` holds. The default
        keeps "more than 0" (strict) and "at least 10/30/60" (inclusive).
    min_adopters : minimum adopters per grid cell to estimate.
    periods : the period values to iterate (e.g. (0, 1) for weekday/weekend).
    period_labels : human labels for the period values.
    """

    user: str = "user"
    treatment: str = "treatment"
    period: str = "period"
    intensity: str = "intensity"
    outcomes: List[OutcomeSpec] = field(default_factory=list)
    strata: Dict[str, Tuple] = field(default_factory=lambda: dict(USAGE_STRATA))
    min_adopters: int = MIN_ADOPTERS
    periods: Tuple = (0, 1)
    period_labels: Dict = field(
        default_factory=lambda: {0: "weekday", 1: "weekend"}
    )


def reshape_to_long(df: pd.DataFrame, spec: OutcomeSpec, cfg: TWFEConfig) -> pd.DataFrame:
    """Collapse controls to the per-adopter median and reshape to the
    four-cell long form. The FE / clustering unit is the adopter."""
    keep = [
        cfg.user, cfg.treatment, cfg.period, cfg.intensity,
        spec.treated_pre, spec.treated_post, spec.control_pre, spec.control_post,
    ]
    work = df[keep].copy()

    grouped = (
        work.groupby([cfg.user, cfg.treatment, cfg.period], sort=False)
        .agg(
            adopter_pre=(spec.treated_pre, "median"),
            adopter_post=(spec.treated_post, "median"),
            control_pre=(spec.control_pre, "median"),
            control_post=(spec.control_post, "median"),
            intensity=(cfg.intensity, "median"),
        )
        .reset_index()
    )

    grouped["adopter_id"] = (
        grouped[cfg.user].astype(str) + "|"
        + grouped[cfg.treatment].astype(str) + "|"
        + grouped[cfg.period].astype(str)
    )

    cells = [
        ("adopter_pre", 1, 0),
        ("adopter_post", 1, 1),
        ("control_pre", 0, 0),
        ("control_post", 0, 1),
    ]
    parts = []
    for col, treated, post in cells:
        part = grouped[
            ["adopter_id", cfg.treatment, cfg.period, "intensity"]
        ].copy()
        part["y"] = grouped[col].to_numpy()
        part["treated"] = treated
        part["post"] = post
        parts.append(part)

    long = pd.concat(parts, ignore_index=True).dropna(subset=["y"])
    counts = long.groupby("adopter_id")["y"].transform("size")
    return long[counts == 4].copy()  # adopters with all four cells


def _demean_within_adopter(long: pd.DataFrame) -> pd.DataFrame:
    """Absorb adopter fixed effects by within-adopter demeaning."""
    d = long.copy()
    d["x_trt"] = d["treated"].astype(float)
    d["x_post"] = d["post"].astype(float)
    d["x_int"] = (d["treated"] * d["post"]).astype(float)
    g = d.groupby("adopter_id", sort=False)
    for col in ["y", "x_trt", "x_post", "x_int"]:
        d[col + "_dm"] = d[col] - g[col].transform("mean")
    return d


def estimate_did(long: pd.DataFrame, cfg: TWFEConfig):
    """Adopter-collapsed TWFE DiD; interaction coefficient with
    adopter-clustered SEs. Returns (beta, se, lo, hi, p, n_adopters)
    or None if not estimable."""
    n_adopt = long["adopter_id"].nunique()
    if n_adopt < cfg.min_adopters:
        return None
    if long["treated"].nunique() < 2 or long["post"].nunique() < 2:
        return None
    d = _demean_within_adopter(long)
    res = smf.ols(
        "y_dm ~ x_trt_dm + x_post_dm + x_int_dm - 1", data=d
    ).fit(cov_type="cluster", cov_kwds={"groups": d["adopter_id"]})
    t = "x_int_dm"
    lo, hi = res.conf_int().loc[t].tolist()
    return res.params[t], res.bse[t], lo, hi, res.pvalues[t], n_adopt


def _scale(out, factor: float):
    if out is None:
        return None
    beta, se, lo, hi, p, n = out
    return beta * factor, se * factor, lo * factor, hi * factor, p, n


def run_grid(df: pd.DataFrame, spec: OutcomeSpec, cfg: TWFEConfig) -> pd.DataFrame:
    """Estimate the DiD over the (treatment x period x stratum) grid for
    one outcome, in its native reporting unit."""
    long_all = reshape_to_long(df, spec, cfg)
    rows = []

    for treatment in sorted(long_all[cfg.treatment].unique()):
        for period in cfg.periods:
            for sname, (compare, thr) in cfg.strata.items():
                # "more than 0" (strict) or "at least X" (inclusive), per
                # the stratum's comparison operator; consistent with matching.
                sub = long_all[
                    (long_all[cfg.treatment] == treatment)
                    & (long_all[cfg.period] == period)
                    & compare(long_all["intensity"], thr)
                ]
                n_adopt = sub["adopter_id"].nunique()
                res = _scale(estimate_did(sub, cfg), spec.scale)
                base = dict(
                    outcome=spec.name,
                    unit=spec.unit,
                    treatment=treatment,
                    period=cfg.period_labels.get(period, period),
                    usage_stratum=sname,
                )
                if res is None:
                    note = (
                        f"omitted (n<{cfg.min_adopters})"
                        if n_adopt < cfg.min_adopters
                        else "not estimable"
                    )
                    rows.append(
                        {**base, "effect": np.nan, "std_err": np.nan,
                         "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan,
                         "n_adopters": n_adopt, "note": note}
                    )
                    continue
                beta, se, lo, hi, p, n = res
                rows.append(
                    {**base, "effect": beta, "std_err": se, "ci_low": lo,
                     "ci_high": hi, "p_value": p, "n_adopters": n,
                     "note": "significant" if (lo > 0 or hi < 0) else "n.s."}
                )

    return pd.DataFrame(rows)


def run_all(df: pd.DataFrame, cfg: TWFEConfig) -> pd.DataFrame:
    """Run the grid for every configured outcome and concatenate."""
    return pd.concat(
        [run_grid(df, spec, cfg) for spec in cfg.outcomes], ignore_index=True
    )


# --------------------------------------------------------------------------
# Synthetic data so the script runs end-to-end without the real dataset.
# --------------------------------------------------------------------------
def make_synthetic_twfe_data(
    cfg: TWFEConfig,
    n_treatments: int = 2,
    n_users: int = 400,
    n_matches: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    """Fake matched four-column-per-outcome data matching the INPUT CONTRACT."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_treatments):
        for u in range(n_users):
            intensity = float(rng.exponential(1800))  # seconds, all > 0
            for period in cfg.periods:
                for _ in range(n_matches):
                    row = {
                        cfg.user: f"user_{t}_{u}",
                        cfg.treatment: f"treatment_{t}",
                        cfg.period: period,
                        cfg.intensity: intensity,
                    }
                    for spec in cfg.outcomes:
                        base = rng.normal(100, 10)
                        row[spec.treated_pre] = base + rng.normal(0, 3)
                        row[spec.control_pre] = base + rng.normal(0, 3)
                        # small post-period treated shift -> nonzero DiD
                        row[spec.treated_post] = base + rng.normal(2, 3)
                        row[spec.control_post] = base + rng.normal(0, 3)
                    rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """Run the TWFE DiD on synthetic data.

    Each outcome is an `OutcomeSpec` naming its four columns (treated/control
    x pre/post) and its reporting scale. The same shape covers any outcome
    family, e.g. sleep (seconds -> minutes) or activity (raw units):

        OutcomeSpec("<name>",
                    "<treated_pre>", "<treated_post>",
                    "<control_pre>", "<control_post>",
                    unit="min", scale=1/60)
    """
    cfg = TWFEConfig(
        outcomes=[
            OutcomeSpec(
                "outcome_a",
                "a_treated_pre", "a_treated_post",
                "a_control_pre", "a_control_post",
                unit="unit", scale=1.0,
            ),
            OutcomeSpec(
                "outcome_b",
                "b_treated_pre", "b_treated_post",
                "b_control_pre", "b_control_post",
                unit="unit", scale=1.0,
            ),
        ],
        min_adopters=10,  # lowered for the small synthetic demo
    )

    df = make_synthetic_twfe_data(cfg)
    results = run_all(df, cfg)

    with pd.option_context("display.max_rows", None, "display.width", 160):
        print(results.to_string(index=False))


if __name__ == "__main__":
    main()
