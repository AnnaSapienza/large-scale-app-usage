"""
04_fixed_effects.py
===================

Cross-sectional fixed-effects regression corroborating the matching
analysis. For each outcome, the outcome is regressed on a binary group
indicator (heavy vs light usage) with demographic controls
(age + gender + country) entered as fixed effects, using heteroskedasticity-
robust (HC1) standard errors. The reported quantity is the heavy-vs-light
coefficient.

This mirrors the stratified matching analysis (02_matching.py): the same
heavy/light contrast and the same demographic adjustment, but obtained by
regression rather than by exact matching, as an independent corroboration.

The procedure is generic over the outcome. In the study it was applied
unchanged to several outcome families (app-usage behavioral metrics,
app-category usage profiles, sleep measures, physical-activity measures);
each is specified by configuration, not code.

------------------------------------------------------------------------
MODEL
------------------------------------------------------------------------
    outcome ~ C(group) + C(age_group) + C(gender) + C(country)

estimated by OLS with HC1 robust SEs. The group factor is releveled so the
"light" level is the reference, and the reported coefficient is the
"heavy" effect (heavy minus light).

------------------------------------------------------------------------
INPUT CONTRACT
------------------------------------------------------------------------
A pandas DataFrame with one row per user (unstratified outcomes) or per
(user, stratum) (stratified outcomes), carrying:

    <group>       : binary group label; recoded to {reference, treatment}
    <controls>    : demographic control columns (categorical)
    <outcome(s)>  : one column per outcome to model
    <stratify_by> : optional stratum column (e.g. an app category); when
                    present, one model is fit per stratum level

------------------------------------------------------------------------
OUTPUT
------------------------------------------------------------------------
A pandas DataFrame indexed by outcome (or stratum level), with columns:

    effect, std_err, ci_low, ci_high, p_value, n [, note]

------------------------------------------------------------------------
NOTES
------------------------------------------------------------------------
- No minimum-cell filter is applied here (unlike the matching analyses);
  the regression uses all available users. Stratified outcomes skip any
  stratum level lacking both groups (the contrast is then undefined).
- A synthetic generator is provided: `python 04_fixed_effects.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


@dataclass(frozen=True)
class FEConfig:
    """Configuration for the cross-sectional fixed-effects regression.

    Attributes
    ----------
    group : binary group column (e.g. usage level).
    reference_label / treatment_label : labels the two group values are
        recoded to; `reference_label` is the regression reference.
    group_positive_value : the raw group value mapped to `treatment_label`
        (everything else maps to `reference_label`).
    controls : demographic control columns entered as fixed effects.
    outcomes : outcome columns to model (one model each).
    stratify_by : optional stratum column; if set, one model per level,
        and `outcomes` should contain the single stratified outcome.
    """

    group: str = "group"
    reference_label: str = "LIGHT"
    treatment_label: str = "HEAVY"
    group_positive_value: object = 1
    controls: List[str] = field(
        default_factory=lambda: ["age_group", "gender", "country"]
    )
    outcomes: List[str] = field(default_factory=list)
    stratify_by: Optional[str] = None


def _prep(df: pd.DataFrame, cfg: FEConfig) -> pd.DataFrame:
    """Cast controls to categoricals and recode the group with the chosen
    reference level."""
    df = df.copy()
    for c in cfg.controls:
        df[c] = df[c].astype("category")
    df[cfg.group] = (
        df[cfg.group]
        .apply(
            lambda x: cfg.treatment_label
            if x == cfg.group_positive_value
            else cfg.reference_label
        )
        .astype("category")
        .cat.reorder_categories(
            [cfg.reference_label, cfg.treatment_label], ordered=False
        )
    )
    return df


def _fit_one(df: pd.DataFrame, outcome: str, cfg: FEConfig) -> dict:
    """Fit the model for one outcome; return the treatment-effect row."""
    controls = " + ".join(f"C({c})" for c in cfg.controls)
    formula = f"Q('{outcome}') ~ C({cfg.group}) + {controls}"
    res = smf.ols(formula, data=df).fit(cov_type="HC1")

    term = f"C({cfg.group})[T.{cfg.treatment_label}]"
    lo, hi = res.conf_int().loc[term].tolist()
    return dict(
        effect=res.params[term],
        std_err=res.bse[term],
        ci_low=lo,
        ci_high=hi,
        p_value=res.pvalues[term],
        n=int(res.nobs),
    )


def run_fixed_effects(df: pd.DataFrame, cfg: FEConfig) -> pd.DataFrame:
    """Fit the regression for every outcome (or every stratum level)."""
    prepped = _prep(df, cfg)
    rows = []

    if cfg.stratify_by is None:
        for outcome in cfg.outcomes:
            row = _fit_one(prepped, outcome, cfg)
            row["metric"] = outcome
            rows.append(row)
    else:
        outcome = cfg.outcomes[0]
        for level in sorted(prepped[cfg.stratify_by].unique()):
            sub = prepped[prepped[cfg.stratify_by] == level]
            # The contrast is undefined if a level lacks one of the groups.
            if sub[cfg.group].nunique() < 2:
                rows.append(
                    dict(
                        metric=level,
                        effect=np.nan,
                        std_err=np.nan,
                        ci_low=np.nan,
                        ci_high=np.nan,
                        p_value=np.nan,
                        n=int(len(sub)),
                        note="single group level",
                    )
                )
                continue
            row = _fit_one(sub, outcome, cfg)
            row["metric"] = level
            rows.append(row)

    return pd.DataFrame(rows).set_index("metric")


# --------------------------------------------------------------------------
# Synthetic data so the script runs end-to-end without the real dataset.
# --------------------------------------------------------------------------
def make_synthetic_fe_data(
    cfg: FEConfig,
    n_users: int = 2000,
    n_strata: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    """Fake per-user (or per-user-stratum) data matching the INPUT CONTRACT."""
    rng = np.random.default_rng(seed)
    base = {
        cfg.group: rng.integers(0, 2, n_users),
        "age_group": rng.choice(["18-29", "30-49", "50+"], n_users),
        "gender": rng.choice(["f", "m"], n_users),
        "country": rng.choice(["A", "B"], n_users),
    }
    df = pd.DataFrame(base)
    # Outcome with a small true group effect plus demographic noise.
    effect = 0.5
    for outcome in cfg.outcomes:
        df[outcome] = (
            100
            + effect * df[cfg.group]
            + rng.normal(0, 5, n_users)
        )

    if cfg.stratify_by is not None:
        df = df.loc[df.index.repeat(n_strata)].reset_index(drop=True)
        df[cfg.stratify_by] = np.tile(
            [f"stratum_{i}" for i in range(n_strata)], n_users
        )
    return df


def show(name: str, table: pd.DataFrame) -> None:
    print(
        f"\n=== {name} (treatment vs reference, linear model with "
        f"demographic fixed effects, HC1 SE) ==="
    )
    with pd.option_context("display.width", 160, "display.max_rows", None):
        print(table.to_string(float_format=lambda x: f"{x:.4f}"))


def main() -> None:
    """Run the regression on synthetic data.

    Unstratified outcomes (e.g. behavioral metrics, sleep, activity) list
    several outcome columns; stratified outcomes (e.g. category profiles)
    set `stratify_by` and pass the single outcome:

        FEConfig(outcomes=["<outcome_1>", "<outcome_2>"])            # unstratified
        FEConfig(outcomes=["<outcome>"], stratify_by="<stratum>")   # stratified
    """
    unstratified = FEConfig(outcomes=["outcome_a", "outcome_b"])
    df_u = make_synthetic_fe_data(unstratified)
    show("Unstratified outcomes", run_fixed_effects(df_u, unstratified))

    stratified = FEConfig(outcomes=["outcome"], stratify_by="stratum")
    df_s = make_synthetic_fe_data(stratified)
    show("Stratified outcomes", run_fixed_effects(df_s, stratified))


if __name__ == "__main__":
    main()
