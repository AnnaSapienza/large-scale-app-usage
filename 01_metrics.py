"""
01_metrics.py
=============

Smartphone usage preprocessing pipeline: derive per-user behavioral
metrics and category-usage profiles from raw app-event logs using PySpark.

The pipeline produces two artifacts.

(1) Per-user behavioral metrics (one row per user):

    - capacity        : median number of distinct apps used per time bin
    - entropy         : Shannon entropy of the app-usage distribution,
                        computed both over usage time and over open/check
                        counts, across the user's full history
    - jaccard         : median bin-to-bin Jaccard similarity of the set of
                        apps used (app-portfolio stability over time)
    - rate_of_change  : power-law exponent of the cumulative count of
                        distinct apps adopted over time (app-adoption rate)

(2) Category-usage profiles: the fraction of each user's total usage time
    spent in each app category. Emitted in long form by default (one row
    per user-category), or optionally pivoted to wide and merged into the
    metrics table.

------------------------------------------------------------------------
INPUT CONTRACT
------------------------------------------------------------------------
The pipeline expects a Spark DataFrame in *long* format, one row per
app-usage session, with at least the columns named in `Columns` below.
Defaults are illustrative; override `Columns` to match your own schema.

    user            : user identifier                          (any type)
    app             : app/package identifier                   (any type)
    start_time      : session start, UNIX seconds (UTC)        (numeric)
    tz_offset       : timezone offset to local time, seconds   (numeric)
    duration        : session duration, seconds                (numeric)
    checks          : number of opens/checks in the session    (numeric)

For category profiles, each app must be mappable to a category. Either:
    - the events table already carries a `category` column, or
    - a separate app -> category map is supplied (a DataFrame with the
      `app` and `category` columns) and joined on `app`.

`start_time + tz_offset` is floored into fixed-width bins of `bin_size`
seconds (default: one week) to define the temporal unit of analysis.

------------------------------------------------------------------------
OUTPUTS
------------------------------------------------------------------------
- metrics : one row per user with columns
      <user>, capacity, entropy_usage, entropy_check, jaccard, rate_of_change
- profiles : long form, columns <user>, <category>, cat_fraction_use
      (or wide, one column per category, if pivoted)

------------------------------------------------------------------------
NOTES
------------------------------------------------------------------------
- No real data, paths, or cohort-selection logic are included. Wire the
  loaders in `main` to your own source and (optionally) restrict to a
  cohort by passing a `cohort` DataFrame to the compute functions.
- A synthetic generator (`make_synthetic_events`) is provided so the whole
  script runs end-to-end on fake data: `python 01_metrics.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import FloatType

# One week in seconds; the default temporal bin.
WEEK_SECONDS = 7 * 24 * 3600.0


@dataclass(frozen=True)
class Columns:
    """Maps the input schema to the names this script uses internally.

    Override at construction to adapt to a different column layout, e.g.
    ``Columns(user="uid", app="bundle_id", start_time="ts")``.
    """

    user: str = "user"
    app: str = "app"
    start_time: str = "start_time"
    tz_offset: str = "tz_offset"
    duration: str = "duration"
    checks: str = "checks"
    category: str = "category"


def _with_bin_label(df: DataFrame, cols: Columns, bin_size: float) -> DataFrame:
    """Add a ``bin_label`` column: local time floored into bins."""
    local_time = F.col(cols.start_time) + F.col(cols.tz_offset)
    return df.withColumn("bin_label", F.floor(local_time / F.lit(bin_size)))


def compute_capacity(df: DataFrame, cols: Columns, bin_size: float) -> DataFrame:
    """Median number of distinct apps used per time bin, per user."""
    per_user = Window.partitionBy(cols.user)
    median = F.expr("percentile_approx(bin_capacity, 0.5)")

    return (
        _with_bin_label(df, cols, bin_size)
        .groupBy(cols.user, "bin_label")
        .agg(F.countDistinct(cols.app).alias("bin_capacity"))
        .withColumn("capacity", median.over(per_user))
        .select(cols.user, "capacity")
        .dropDuplicates([cols.user])
    )


def compute_entropy(df: DataFrame, cols: Columns) -> DataFrame:
    """Shannon entropy of the app-usage distribution over the full history.

    Computed separately over total usage time and over check counts.
    """
    per_user = Window.partitionBy(cols.user)

    def entropy_of(prob_col: str) -> "F.Column":
        # 0 * log(0) is defined as 0; guard the log against zero probability.
        p = F.col(prob_col)
        return F.when(p > 0, -p * F.log2(p)).otherwise(F.lit(0.0))

    return (
        df.groupBy(cols.user, cols.app)
        .agg(
            F.sum(cols.duration).alias("app_usage"),
            F.sum(cols.checks).alias("app_checks"),
        )
        .withColumn("prob_usage", F.col("app_usage") / F.sum("app_usage").over(per_user))
        .withColumn("prob_check", F.col("app_checks") / F.sum("app_checks").over(per_user))
        .withColumn("ent_usage", entropy_of("prob_usage"))
        .withColumn("ent_check", entropy_of("prob_check"))
        .groupBy(cols.user)
        .agg(
            F.sum("ent_usage").alias("entropy_usage"),
            F.sum("ent_check").alias("entropy_check"),
        )
    )


def compute_jaccard(df: DataFrame, cols: Columns, bin_size: float) -> DataFrame:
    """Median Jaccard similarity between consecutive bins' app sets, per user.

    Measures stability of the app portfolio from one bin to the next.
    """
    app_sets = (
        _with_bin_label(df, cols, bin_size)
        .groupBy(cols.user, "bin_label")
        .agg(F.collect_set(cols.app).alias("app_set"))
    )

    ordered = Window.partitionBy(cols.user).orderBy("bin_label")
    inter = F.size(F.array_intersect("app_set", "next_set"))
    union = F.size(F.array_union("app_set", "next_set"))

    paired = (
        app_sets.withColumn("next_set", F.lead("app_set").over(ordered))
        .where(F.col("next_set").isNotNull())
        .withColumn("jaccard_bin", inter / union)
    )

    per_user = Window.partitionBy(cols.user)
    median = F.expr("percentile_approx(jaccard_bin, 0.5)")

    return (
        paired.withColumn("jaccard", median.over(per_user))
        .select(cols.user, "jaccard")
        .dropDuplicates([cols.user])
    )


def _fit_power_law_exponent(cumulative: list) -> float:
    """Slope of log(cumulative count) vs log(rank); the adoption exponent.

    Returns NaN when the series is too short or contains non-positive
    values that make the log-log fit undefined.
    """
    y = np.asarray(cumulative, dtype=float)
    if y.size < 2 or np.any(y <= 0):
        return float("nan")
    x = np.arange(1, y.size + 1, dtype=float)
    slope, _intercept = np.polyfit(np.log(x), np.log(y), 1)
    return float(slope)


_udf_power_law = F.udf(_fit_power_law_exponent, FloatType())


def compute_rate_of_change(df: DataFrame, cols: Columns, bin_size: float) -> DataFrame:
    """Power-law exponent of cumulative distinct-app adoption over time."""
    per_user = Window.partitionBy(cols.user)

    binned = (
        _with_bin_label(df, cols, bin_size)
        .withColumn("bin_index", F.col("bin_label") - F.min("bin_label").over(per_user))
    )

    # First bin in which each app appears -> count of apps adopted per bin.
    adopted_per_bin = (
        binned.groupBy(cols.user, cols.app)
        .agg(F.min("bin_index").alias("first_bin"))
        .groupBy(cols.user, "first_bin")
        .agg(F.count(cols.app).alias("n_new_apps"))
    )

    cumulative_window = (
        Window.partitionBy(cols.user)
        .orderBy("first_bin")
        .rangeBetween(Window.unboundedPreceding, 0)
    )
    ordered = Window.partitionBy(cols.user).orderBy("first_bin")

    return (
        adopted_per_bin.withColumn(
            "cum_apps", F.sum("n_new_apps").over(cumulative_window)
        )
        .withColumn("cum_list", F.collect_list("cum_apps").over(ordered))
        .groupBy(cols.user)
        .agg(F.max("cum_list").alias("cum_list"))
        .withColumn("rate_of_change", _udf_power_law("cum_list"))
        .select(cols.user, "rate_of_change")
    )


def compute_category_profiles(
    df: DataFrame,
    cols: Columns = Columns(),
    category_map: Optional[DataFrame] = None,
) -> DataFrame:
    """Fraction of each user's total usage time spent in each category.

    Returns a *long* DataFrame: one row per (user, category) with the
    column ``cat_fraction_use`` summing to 1 within each user.

    Parameters
    ----------
    df : long-format app-usage DataFrame (see INPUT CONTRACT).
    cols : column-name mapping for the input schema.
    category_map : optional DataFrame with `cols.app` and `cols.category`
        columns. If given, it is inner-joined onto `df` to attach a
        category to each event. If omitted, `df` must already carry
        `cols.category`.
    """
    if category_map is not None:
        df = df.join(
            category_map.select(cols.app, cols.category).dropDuplicates([cols.app]),
            on=cols.app,
            how="inner",
        )

    per_user = Window.partitionBy(cols.user)

    return (
        df.groupBy(cols.user, cols.category)
        .agg(F.sum(cols.duration).alias("cat_duration"))
        .withColumn("tot_duration", F.sum("cat_duration").over(per_user))
        .withColumn("cat_fraction_use", F.col("cat_duration") / F.col("tot_duration"))
        .select(cols.user, cols.category, "cat_fraction_use")
    )


def pivot_profiles_wide(
    profiles: DataFrame,
    cols: Columns = Columns(),
    prefix: str = "cat_",
) -> DataFrame:
    """Pivot long category profiles to wide: one column per category.

    Missing categories are filled with 0 (no usage). Column names are
    prefixed (default ``cat_``) to keep them distinct after a join with
    the behavioral metrics table.
    """
    wide = (
        profiles.groupBy(cols.user)
        .pivot(cols.category)
        .agg(F.first("cat_fraction_use"))
        .fillna(0.0)
    )
    renamed = [
        F.col(c).alias(c if c == cols.user else f"{prefix}{c}")
        for c in wide.columns
    ]
    return wide.select(*renamed)


def compute_metrics(
    events: DataFrame,
    cols: Columns = Columns(),
    bin_size: float = WEEK_SECONDS,
    cohort: Optional[DataFrame] = None,
) -> DataFrame:
    """Compute all four metrics and join them into one per-user table.

    Parameters
    ----------
    events : long-format app-usage DataFrame (see INPUT CONTRACT).
    cols   : column-name mapping for the input schema.
    bin_size : temporal bin width in seconds (default: one week).
    cohort : optional DataFrame with a `cols.user` column; if given,
             restricts the analysis to those users via an inner join.
    """
    if cohort is not None:
        events = events.join(
            cohort.select(cols.user).dropDuplicates(), on=cols.user, how="inner"
        )

    capacity = compute_capacity(events, cols, bin_size)
    entropy = compute_entropy(events, cols)
    jaccard = compute_jaccard(events, cols, bin_size)
    rate = compute_rate_of_change(events, cols, bin_size)

    return (
        capacity.join(entropy, on=cols.user, how="inner")
        .join(jaccard, on=cols.user, how="inner")
        .join(rate, on=cols.user, how="inner")
    )


# --------------------------------------------------------------------------
# Synthetic data, so the script runs end-to-end without the real dataset.
# --------------------------------------------------------------------------
def make_synthetic_events(
    spark: SparkSession,
    cols: Columns = Columns(),
    n_users: int = 50,
    n_apps: int = 30,
    n_weeks: int = 26,
    seed: int = 42,
) -> DataFrame:
    """Generate a small fake long-format event table matching the schema."""
    rng = np.random.default_rng(seed)
    rows = []
    base = 1_600_000_000  # arbitrary UNIX epoch start
    for u in range(n_users):
        n_user_apps = int(rng.integers(3, n_apps))
        user_apps = rng.choice(n_apps, size=n_user_apps, replace=False)
        for week in range(n_weeks):
            active = rng.choice(
                user_apps, size=max(1, n_user_apps // 2), replace=False
            )
            for a in active:
                rows.append(
                    (
                        f"user_{u}",
                        f"app_{int(a)}",
                        float(base + week * WEEK_SECONDS + rng.integers(0, WEEK_SECONDS)),
                        0.0,
                        float(rng.integers(10, 3600)),
                        int(rng.integers(1, 50)),
                    )
                )
    schema = [
        cols.user, cols.app, cols.start_time, cols.tz_offset, cols.duration, cols.checks
    ]
    return spark.createDataFrame(rows, schema=schema)


def make_synthetic_category_map(
    spark: SparkSession,
    cols: Columns = Columns(),
    n_apps: int = 30,
    n_categories: int = 5,
    seed: int = 42,
) -> DataFrame:
    """Generate a fake app -> category map matching the events generator."""
    rng = np.random.default_rng(seed)
    rows = [
        (f"app_{a}", f"cat_{int(rng.integers(0, n_categories))}")
        for a in range(n_apps)
    ]
    return spark.createDataFrame(rows, schema=[cols.app, cols.category])


def main() -> None:
    spark = SparkSession.builder.appName("phone_metrics").getOrCreate()
    cols = Columns()

    # Replace these with loaders for your real tables, e.g.
    #   events = spark.read.parquet(INPUT_PATH)
    #   category_map = spark.read.parquet(CATEGORY_MAP_PATH)
    # and optionally pass cohort=spark.read.parquet(COHORT_PATH).
    events = make_synthetic_events(spark, cols)
    category_map = make_synthetic_category_map(spark, cols)

    # (1) Behavioral metrics, one row per user.
    metrics = compute_metrics(events, cols=cols, bin_size=WEEK_SECONDS)
    metrics.show(10, truncate=False)
    # metrics.write.mode("overwrite").parquet(METRICS_PATH)

    # (2) Category-usage profiles (long form).
    profiles = compute_category_profiles(events, cols=cols, category_map=category_map)
    profiles.show(10, truncate=False)
    # profiles.write.mode("overwrite").parquet(PROFILES_PATH)

    # Optional: pivot to wide and merge into the per-user metrics table.
    # profiles_wide = pivot_profiles_wide(profiles, cols=cols)
    # combined = metrics.join(profiles_wide, on=cols.user, how="inner")
    # combined.show(10, truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()
