# Analysis code

Code accompanying the study of large-scale smartphone app usage and its
relationship to offline behaviors (sleep and physical activity).

The raw individual-level data cannot be shared due to privacy and licensing
restrictions. This repository releases the **analysis code** together with
the **source data underlying the figures** (provided separately). Each
script documents the schema of the data it expects (its "input contract"),
so the analyses are fully specified even where the inputs themselves are not
distributable. Every script ships with a small **synthetic data generator**
and runs end-to-end on fake data out of the box, so the pipeline is
executable and inspectable without access to the original dataset.

## Pipeline overview

The analysis has two stages. The **construction** stage (Spark) derives
per-user measures from raw app-event logs. The **estimation** stage
(pandas / statsmodels) runs the matching analyses and their regression
corroborations.

| Script | Stage | What it does |
|--------|-------|--------------|
| `01_metrics.py` | construction (Spark) | Derives per-user behavioral metrics (capacity, entropy, Jaccard stability, app-adoption rate) and per-(user, category) usage profiles from raw app-event logs. |
| `02_matching.py` | estimation (Spark) | Stratified exact-matching of two user groups on demographics, with a bootstrap CI on the matched relative difference. The primary matching result. |
| `03_matched_did.py` | estimation (pandas) | Matched difference-in-differences (two-period) with dose-response stratification by usage intensity, and a bootstrap CI on the median effect. |
| `04_fixed_effects.py` | corroboration (statsmodels) | Cross-sectional fixed-effects regression of each outcome on the group indicator with demographic controls (HC1 SEs). Regression counterpart of `02`. |
| `05_twfe_did.py` | corroboration (statsmodels) | Two-way fixed-effects DiD: adopter-collapsed, within-adopter demeaning, adopter-clustered SEs, over an (app × period × usage-stratum) grid. Regression counterpart of `03`. |

`02`/`03` are the matching analyses reported in the main text; `04`/`05` are
the regression corroborations (Supplementary Information). The two pairs are
designed to measure the same effects by independent methods.

## How the scripts map to the manuscript

Each script maps to the following manuscript items:

| Script | Outcome families it produces | Manuscript items |
|--------|------------------------------|------------------|
| `01_metrics.py` | App-usage metrics + category profiles (inputs to `02`/`04`) | — (upstream) |
| `02_matching.py` | App metrics, app categories, sleep, physical activity | Fig. 2; Fig. 3 (panels c, f, i, l) |
| `03_matched_did.py` | Sleep, physical activity (dose-response) | Fig. 4; Fig. S9; Fig. S10 |
| `04_fixed_effects.py` | App metrics, app categories, sleep, physical activity | Tab. S8; Tab. S9; Tab. S10 |
| `05_twfe_did.py` | Sleep, physical activity (dose-response) | Tab. S11; Tab. S12; Tab. S13; Tab. S14 |

## A single procedure across outcome families

A central design point: each analysis is **one procedure parameterized by
configuration**, not a separate script per outcome. The same matching code
is applied to app-usage metrics, app-category profiles, sleep, and
physical-activity outcomes; the families differ only in which columns are
named in the configuration object (`MatchConfig`, `DiDConfig`, `FEConfig`,
`TWFEConfig` / `OutcomeSpec`). The `main()` of each script shows the
configuration shapes; the released numbers for every outcome family come
from these same functions.

## Conventions shared across scripts

These are kept identical across all scripts so the analyses are mutually
consistent:

- **Symmetric relative difference.** Comparisons of two values use
  `200 * (a - b) / (a + b)`, defined as `0` when both are `0`. Used in
  `02` and `03` (the regressions in `04`/`05` model raw outcome values, so
  this does not apply there).
- **Dose-response usage strata.** Cumulative, nested strata defined by
  adopter usage intensity: **more than 0 min** (strict, i.e. any use) and
  **at least 10 / 30 / 60 min** (inclusive). Encoded as
  `(comparison, threshold)` pairs in `03` and `05`. Because adopters all
  have positive usage by construction, the ">0" stratum is effectively
  "all adopters".
- **Minimum cell size (100).** A minimum of 100 units per cell is required
  to estimate. The *unit* differs by analysis and is documented in each
  script: users per demographic cell in `02`; adopters per grid cell in
  `05`. `04` applies no minimum (it uses all users). The shared value does
  not imply the filters are interchangeable.
- **Seeded bootstrap.** The bootstrap CIs in `02` and `03` are seeded for
  reproducibility. The original analyses were unseeded, so released numbers
  are stable but may differ in the last digits from earlier runs. The
  regressions in `04`/`05` are deterministic (no bootstrap).
- **Reporting units.** Outcomes are reported in native units; unit
  conversions (e.g. seconds → minutes) are declared explicitly per outcome
  (`OutcomeSpec.scale` in `05`) rather than applied during data loading.

## Running

Each script runs standalone on synthetic data:

```bash
python 01_metrics.py        # requires a Spark environment
python 02_matching.py       # requires a Spark environment
python 03_matched_did.py
python 04_fixed_effects.py
python 05_twfe_did.py
```

On real data, replace the synthetic generator call in each `main()` with a
loader for your own table (the scripts mark where), conforming to the input
contract in that script's header docstring. No file paths, credentials, or
real column names are baked into the code; all are supplied via configuration.

## Requirements

See `requirements.txt`. The analysis was run on **Python 3.8.19**, and the
code is written to run on Python 3.8 (it avoids 3.10+ type-hint syntax); it
also runs on newer 3.x.

- Construction scripts (`01`, `02`): require a Spark environment
  (**Spark 3.0.0** of record). Spark is environment-bound — align the
  `pyspark` pin with your own cluster's Spark version if it differs.
- Estimation / corroboration scripts (`03`–`05`): require only
  **numpy 1.24.3**, **pandas 2.0.3**, **statsmodels 0.14.0**.

Statsmodels in particular is pinned because regression output and some
standard-error defaults can shift between releases.

## Reproducibility notes and caveats

- **Statsmodels version sensitivity.** Regression output formatting and some
  standard-error defaults can change between `statsmodels` releases; pin the
  version you ran on (`04`/`05`).
- **Validation against the manuscript.** Because the real data are not
  distributable, validate the released code on your own copy of the data by
  reproducing one known value per analysis (e.g. one matched CI from `02`,
  one `05` grid cell against its SI table) before release.
- **Synthetic data is for executability only.** The bundled generators
  produce plausible-shaped fake data so the scripts run; their *numbers* are
  meaningless and are not the study's results.
