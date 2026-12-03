"""
02_matching.py
==============

Stratified exact-matching experiment with a bootstrap confidence interval
on the matched relative difference between two user groups (e.g. "low" vs
"high" usage level).

The procedure is generic over the outcome being compared. In this study
it was applied unchanged to several families of per-user outcomes —
including app-usage behavioral metrics, app-category usage profiles, sleep
measures, and physical-activity measures. The only structural choice is
whether outcomes carry an extra stratum key:

    - unstratified : one or more per-user scalar outcomes. One CI per
                     outcome. (e.g. behavioral metrics, sleep, activity)
    - stratified   : a per-(user, stratum) outcome, compared within each
                     stratum. One CI per stratum. (e.g. category profiles,
                     where the stratum is the app category)

Both are the *same* computation. A `stratify_by` parameter selects the
mode: pass `[]` for the unstratified case, or the stratum key(s) (e.g.
`["category"]`) for the stratified case. The outcome column names are
likewise parameters, so adapting to a new outcome family is purely a
matter of configuration, not code.

------------------------------------------------------------------------
PROCEDURE
------------------------------------------------------------------------
1. Split users into the two groups by `group_col` (0 = control/low,
   1 = treatment/high).
2. Exact-match the two groups on demographic keys `match_on`
   (+ any `stratify_by` keys), via an inner join.
3. Drop demographic cells that lack at least `min_cell` users in BOTH
   groups (keeps only well-populated strata; see Methods).
4. For each matched pair and each outcome, compute the symmetric
   relative difference: 200 * (high - low) / (high + low), defined as 0
   when both sides are 0.
5. Collapse to one value per (low-user [, stratum]) by taking the median
   over that user's matched counterparts.
6. Bootstrap the median across users (10,000 resamples) to obtain a CI,
   independently within each outcome [and stratum].

------------------------------------------------------------------------
INPUT CONTRACT
------------------------------------------------------------------------
A Spark DataFrame with one row per user (unstratified case) or per
(user, stratum) (stratified case), carrying:

    user        : user identifier
    <match_on>  : demographic matching keys, e.g. age_group, gender, country
    group_col   : binary group label (0 vs 1)
    <outcomes>  : one column per outcome to compare
    <stratify_by> : optional extra stratum key(s), e.g. an app category

------------------------------------------------------------------------
OUTPUT
------------------------------------------------------------------------
A pandas DataFrame of bootstrap CIs, one row per (outcome [, stratum]):

    outcome, stratum, median, std, ci_low, ci_high

------------------------------------------------------------------------
NOTES
------------------------------------------------------------------------
- The bootstrap is seeded (`seed`) so the CIs are reproducible — the
  original analysis was unseeded, so released numbers will be stable but
  may differ in the last digits from any previously reported run.
- A synthetic generator is provided: `python 02_matching.py`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

N_BOOTSTRAP = 10_000
MIN_CELL = 100  # minimum users per group within a demographic cell


@dataclass(frozen=True)
class MatchConfig:
    """Configuration for one matching experiment.

    Attributes
    ----------
    user : user-identifier column.
    group_col : binary group label column (0 = low/control, 1 = high/treat).
    match_on : demographic keys to match exactly on.
    outcomes : outcome columns whose relative difference is compared.
    stratify_by : extra stratum keys (e.g. ["category"]); [] for none.
        These partition the per-user median and the bootstrap, so each
        stratum gets its own CI.
    min_cell : minimum users per group within a demographic cell to keep.
    n_bootstrap : number of bootstrap resamples.
    seed : RNG seed for reproducible bootstrap CIs.
    """

    user: str = "user"
    group_col: str = "group"
    match_on: List[str] = field(default_factory=lambda: ["age_group", "gender", "country"])
    outcomes: List[str] = field(default_factory=lambda: ["metric"])
    stratify_by: List[str] = field(default_factory=list)
    min_cell: int = MIN_CELL
    n_bootstrap: int = N_BOOTSTRAP
    seed: int = 42


def _symmetric_rel_diff(low: "F.Column", high: "F.Column") -> "F.Column":
    """200 * (high - low) / (high + low); 0 when both are 0."""
    both_zero = (low == 0) & (high == 0)
    return F.when(both_zero, F.lit(0.0)).otherwise(
        2 * 100 * (high - low) / (high + low)
    )


def matched_relative_differences(df: DataFrame, cfg: MatchConfig) -> DataFrame:
    """Match the two groups and compute per-user median relative differences.

    Returns a DataFrame with one row per (low-user [, stratum]) and one
    ``median_<outcome>`` column per outcome.
    """
    # Keys used for the exact match join: demographics + any extra strata.
    join_keys = cfg.match_on + cfg.stratify_by

    def rename_side(suffix: str) -> list:
        # Suffix every column except the join keys, so low/high align on keys.
        return [
            F.col(c).alias(f"{c}{suffix}") if c not in join_keys else F.col(c)
            for c in df.columns
        ]

    low = df.where(F.col(cfg.group_col) == 0).select(rename_side("_low"))
    high = df.where(F.col(cfg.group_col) == 1).select(rename_side("_high"))

    # Cohort counts are over demographic cells only (not the extra strata),
    # matching the original behavior.
    cell = Window.partitionBy(*cfg.match_on)
    low = low.withColumn("n_low", F.count(f"{cfg.user}_low").over(cell))
    high = high.withColumn("n_high", F.count(f"{cfg.user}_high").over(cell))

    matched = low.join(high, on=join_keys, how="inner").where(
        (F.col("n_low") >= cfg.min_cell) & (F.col("n_high") >= cfg.min_cell)
    )

    for c in cfg.outcomes:
        matched = matched.withColumn(
            f"rel_diff_{c}",
            _symmetric_rel_diff(F.col(f"{c}_low"), F.col(f"{c}_high")),
        )

    # Median relative difference per low-user, within each stratum.
    per_user = Window.partitionBy(f"{cfg.user}_low", *cfg.stratify_by)
    for c in cfg.outcomes:
        median = F.expr(f"percentile_approx(rel_diff_{c}, 0.5)")
        matched = matched.withColumn(f"median_{c}", median.over(per_user))

    keep = [f"{cfg.user}_low", *cfg.stratify_by] + [f"median_{c}" for c in cfg.outcomes]
    return matched.select(*keep).dropDuplicates()


def bootstrap_cis(medians: pd.DataFrame, cfg: MatchConfig) -> pd.DataFrame:
    """Bootstrap the across-user median for each outcome [and stratum].

    Parameters
    ----------
    medians : pandas DataFrame from `matched_relative_differences().toPandas()`,
        with columns `<user>_low`, any `stratify_by`, and `median_<outcome>`.
    """
    rng = np.random.default_rng(cfg.seed)
    records = []

    for outcome in cfg.outcomes:
        col = f"median_{outcome}"

        if cfg.stratify_by:
            groups = medians.groupby(cfg.stratify_by)[col]
            # Unwrap single-key group labels (pandas yields 1-tuples).
            iterator = (
                (key[0] if isinstance(key, tuple) and len(key) == 1 else key, vals.to_numpy())
                for key, vals in groups
            )
        else:
            iterator = [(None, medians[col].to_numpy())]

        for stratum, values in iterator:
            values = values[~np.isnan(values)]
            if values.size == 0:
                continue
            # Vectorized bootstrap: (n_bootstrap x n) resample, median per row.
            idx = rng.integers(0, values.size, size=(cfg.n_bootstrap, values.size))
            boot = np.median(values[idx], axis=1)
            records.append(
                {
                    "outcome": outcome,
                    "stratum": stratum,
                    "median": float(np.median(boot)),
                    "std": float(np.std(boot)),
                    "ci_low": float(np.percentile(boot, 2.5)),
                    "ci_high": float(np.percentile(boot, 97.5)),
                }
            )

    return pd.DataFrame.from_records(records)


def run_matching(df: DataFrame, cfg: MatchConfig) -> pd.DataFrame:
    """End-to-end: match, collapse to per-user medians, bootstrap CIs."""
    medians = matched_relative_differences(df, cfg).toPandas()
    return bootstrap_cis(medians, cfg)


# --------------------------------------------------------------------------
# Synthetic data so the script runs end-to-end without the real dataset.
# --------------------------------------------------------------------------
def make_synthetic_matching_data(
    spark: SparkSession,
    cfg: MatchConfig,
    n_users: int = 4000,
    n_strata: int = 3,
    seed: int = 42,
) -> DataFrame:
    """Fake per-user (or per-user-stratum) data matching the input contract.

    Handles a single outcome with at most one stratum key — enough to
    exercise both the unstratified and stratified paths. For richer
    multi-outcome inputs, supply your own table conforming to the
    INPUT CONTRACT.
    """
    rng = np.random.default_rng(seed)
    ages = ["18-29", "30-49", "50+"]
    genders = ["f", "m"]
    countries = ["A", "B"]
    outcome = cfg.outcomes[0]
    strata = [f"s{i}" for i in range(n_strata)] if cfg.stratify_by else [None]

    rows = []
    for u in range(n_users):
        demo = (rng.choice(ages), rng.choice(genders), rng.choice(countries))
        group = int(rng.integers(0, 2))
        for stratum in strata:
            value = float(rng.random())
            if cfg.stratify_by:
                rows.append((f"user_{u}", *demo, group, stratum, value))
            else:
                rows.append((f"user_{u}", *demo, group, value))

    if cfg.stratify_by:
        schema = [cfg.user, *cfg.match_on, cfg.group_col, cfg.stratify_by[0], outcome]
    else:
        schema = [cfg.user, *cfg.match_on, cfg.group_col, outcome]
    return spark.createDataFrame(rows, schema=schema)


def main() -> None:
    """Run the matching procedure on synthetic data.

    The same procedure was applied to several outcome families in the
    study, each specified only by a `MatchConfig` (the code below is
    identical across them). The configuration differs only in the outcome
    column name(s) and whether a stratum key is used. Schematically:

        # Unstratified, one or more scalar outcomes per user
        # (e.g. behavioral usage metrics, sleep measures, activity measures):
        MatchConfig(
            outcomes=["<outcome_1>", "<outcome_2>", ...],
            stratify_by=[],
        )

        # Stratified, one outcome compared within each stratum
        # (e.g. category-usage profiles, stratum = app category):
        MatchConfig(
            outcomes=["<outcome>"],
            stratify_by=["<stratum_key>"],
        )

    In practice, load the per-user (or per-user-stratum) table and join in
    demographics, then call `run_matching(df, cfg)`:

        df = spark.read.parquet(INPUT_PATH).join(demographics, on=cfg.user)
        results = run_matching(df, cfg)
    """
    spark = SparkSession.builder.appName("matching").getOrCreate()

    # `min_cell` is lowered here only so the small synthetic demo retains
    # cells; the study used min_cell=100 (see Methods / MIN_CELL).

    # --- Unstratified outcome (the app-metrics / sleep / steps shape) -----
    scalar_cfg = MatchConfig(outcomes=["outcome"], stratify_by=[], min_cell=10)
    df_scalar = make_synthetic_matching_data(spark, scalar_cfg)
    print("Unstratified outcome matching (synthetic):")
    print(run_matching(df_scalar, scalar_cfg))

    # --- Stratified outcome (the category-profile shape) ------------------
    stratified_cfg = MatchConfig(
        outcomes=["outcome"], stratify_by=["category"], min_cell=10
    )
    df_stratified = make_synthetic_matching_data(spark, stratified_cfg)
    print("\nStratified outcome matching (synthetic):")
    print(run_matching(df_stratified, stratified_cfg))

    spark.stop()


if __name__ == "__main__":
    main()
