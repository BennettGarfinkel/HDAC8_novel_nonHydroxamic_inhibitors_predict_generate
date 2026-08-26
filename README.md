# hHDAC8 Non-Hydroxamate Inhibitor Discovery Pipeline

Computational drug discovery pipeline for finding potent, drug-like, isoform-selective
non-hydroxamate inhibitors of human HDAC8 (hHDAC8). It combines ML-based QSAR/docking-score
prediction with genetic-algorithm generative chemistry, with docking-based selectivity over
HDAC1/HDAC6 built in from the start.

## Project constraints and goals

- **Hard constraint: no hydroxamic acid zinc-binding groups (ZBGs).** Most other
  non-hydroxamate ZBG chemotype are fine.
- **Goal:** find candidates with real potency (aiming for ≤150–500 nM depending on how
  strict the triage stage is), acceptable drug-likeness (Lipinski/Veber), synthetic
  accessibility, no reactive/toxic liabilities, and evidence of HDAC8 selectivity over
  HDAC1/HDAC6 — both in predicted IC50 and in predicted docking score.
- **Why this matters:** HDAC8-selective inhibition avoids the toxicity that comes with
  pan-HDAC inhibitors, and is relevant to pediatric T-cell ALL, neuroblastoma, Cornelia
  de Lange syndrome (SMC3/cohesin deacetylation), and antiparasitic applications.

## Architecture

Cap–linker–ZBG (L-shaped) design paradigm. Key PDB structures: 1T64 (HDAC8), 4BKX
(HDAC1), 5EEM (HDAC6 CD2).

## Pipeline components

| File | Purpose |
|---|---|
| `scripts/pipeline.py` | ZBG whitelist + Tier-1 hard gates, liability engine, data cleaning, IC50/docking model training (`train_model_from_df` generic trainer), single/batch SMILES prediction, ZBG-precedent tracking, potency tiering, 2D L-shape proxy |
| `scripts/ga.py` | ZBG-locked mutation/crossover, ZBG-periphery mutation, NSGA-II Pareto GA with docking-selectivity objective + threshold gate, IC50-selectivity flag, lineage-protected elite selection |
| `scripts/data_prep.py` | Builds the six per-target training CSVs from `data/HDAC_Docking_Inhibition.csv`: shared validation, censored-measurement filtering, redundant-source detection, weighted-mean aggregation, provenance report |
| `scripts/sources.py` | Source registry: target aliases, qualifier policy per source, and the raw-download entries used only by `--rebuild-master` |
| `scripts/parsers.py` | One small parser per format (BindingDB TSV, PubChem bioassay CSV, ChEMBL export, Glide SDF/CSV, long-format CSV). Parsers translate into the standard schema and do nothing else |
| `scripts/train_all_models.py` | **Optional retrain entry point**: retrains all six models from `data/` and rebuilds `models/run_state.pkl` |
| `scripts/run_docking_selective.py` | Generation run: reuses trained models, applies docking gate + IC50 selectivity, runs one or more execution modes, exports candidates |
| `scripts/make_figures.py` | Generates all nine figures from the candidate CSVs + model bundles |
| `notebooks/hHDAC8_docking_selective.ipynb` | Full runnable notebook: (optional retrain) → load models → (optional regenerate) GA → assembly → figures → `predict_from_smiles()` |
| `models/run_state.pkl` | Trained model bundles (HDAC8 IC50/docking, HDAC1/HDAC6 IC50/docking) + `ic50_df`. Shared by every execution mode |
| `models/docking_selective_run_state.pkl` | Generation-run results for all modes, keyed by mode name. Each slot holds `hits_df`, `balanced`, `reps`, `final_screen`, `saved_at`. No model bundles (see below) |
| `candidates/<mode>/*.csv` | GA output per mode: raw hits, balanced primary deliverable, cluster representatives, strict clean screen |
| `figures/<mode>/*.png` | Nine diagnostic visualizations (fig1–fig9) per mode |

A fresh `run_docking_selective.py` / `make_figures.py` run writes to
`candidates/<mode>/` and `figures/<mode>/` (created if they don't exist yet), one
subfolder per execution mode, so modes never overwrite each other. Once I've reviewed a
run — and ideally spot-checked it against real docking, like in `Run 1/Run1.md` — I
archive its `candidates/` and `figures/` output into a numbered `Run N/` folder (`Run N
Generation/`, `Run N Figures/`, `Run N.md` summarizing what changed and any real
validation results), so I can compare generation runs side by side. See `Run 1/`,
`Run 2/`, `Run 3/` for the archived runs so far.

## Execution modes

The generation run has three modes, differing only in how the GA proposes new molecules.
Everything else (Tier-1 gates, Pareto selection, docking/IC50 selectivity, AD gating,
clustering, export) is identical across all three.

| Mode | Crossover | ZBG-periphery mutation | Lineages searched |
|---|---|---|---|
| `baseline` | 0.5 | off | all 8 |
| `separate_zbg` | disabled | always | the 5 in `ZBG_PERIPHERY_ELIGIBLE` |
| `integrated` | 0.5 | 5% of mutation events | all 8, periphery only on eligible |

**ZBG-periphery mutation** restricts substitution to atoms bonded to a ZBG-matched atom
but not part of the ZBG match themselves, meaning the anchor positions where cap and
linker chemistry attaches to the warhead. Normal `mutate()` picks any free-H atom in the
molecule; this one targets the region that actually determines how the cap sits relative
to the zinc. `ZBG_PERIPHERY_ELIGIBLE` is restricted to the five ZBGs with real measured
HDAC8 data (Ortho-aminoanilide 100 compounds, Carboxylate 49, Cyclic-thione 46,
alpha-amino-amide 28, 3-HPT 27, counted in the cleaned non-hydroxamate training set),
since periphery mutation on a chemotype with no measured precedent has nothing to
anchor to.

`separate_zbg` runs periphery mutation in isolation to see what it produces on its own.
`integrated` blends it into the normal search. `baseline` is the pre-existing behavior,
kept so the other two have something to compare against; passing the default dial
settings reproduces the pre-refactor RNG stream exactly.

Set the switches at the top of `scripts/run_docking_selective.py`:

```python
RUN_ALL = True             # default: run all three back to back
RUN_BASELINE = False       # only consulted when RUN_ALL is False
RUN_SEPARATE_ZBG = False
RUN_INTEGRATED = False
```

`RUN_ALL = True` runs all three in order. To run a subset, set `RUN_ALL = False` and turn
on the individual switches you want. Each mode reseeds `RANDOM_SEED` before it starts, so
any mode is reproducible on its own regardless of which others ran or in what order.

Results go into one shared `models/docking_selective_run_state.pkl`, keyed by mode and
updated in place after each mode finishes, rather than one file per mode. A mode's save
replaces only its own slot and leaves the others alone, and the write goes through a temp
file so an interrupted save can't destroy results from modes that already completed.
Model bundles are deliberately not stored there: no mode retrains anything, so all six
are identical across modes and already live in `run_state.pkl`, which is where
`make_figures.py` reads them from. A pre-refactor pickle is migrated into the `baseline`
slot automatically on first read.

If a mode produces no surviving candidates, it prints why, skips its export and figures,
and the run continues to the next mode rather than aborting.

## Docking + IC50 selectivity gate

The GA uses a **docking-score-based isoform selectivity** system:

1. **Docking gate (hard, defines a qualifying hit):** HDAC8 predicted docking must be
   **≤ -7** (strong on-target binding, and not below a -13 applicability-domain floor),
   while HDAC1 and HDAC6 predicted docking must each be **> -7** (weak off-target
   binding). 

2. **IC50 selectivity (reported and preferred, but not a hard hit gate):** off-target
   predicted IC50 ≥ 1000 nM and HDAC8 ≥ 0.7 log more potent than each off-target sets a
   `passes_ic50_selectivity` flag. I tried making this a hard gate and it collapsed
   yield down to about 1 hit per lineage, since HDAC8's own median training IC50 is
   ~920 nM to begin with. So instead the `selectivity` Pareto objective pushes the
   search toward IC50-selective molecules, and the flag itself is only enforced only when a
   fully-selective subset is  wanted.

3. **Pareto objective:** `docking_selectivity = min(dock_HDAC1, dock_HDAC6) - dock_HDAC8`
   is maximized alongside pIC50, HDAC8 docking, liability score, and IC50-based
   selectivity.

The docking gate is deliberately *not* a hard rejection inside the GA loop itself —
that would freeze out any lineage whose seeds start outside the target region (this was
a real bug I found and fixed). It only gates what counts as a returned hit; the Pareto
objective is what actually drives the population toward selectivity across generations.

## ZBG whitelist (safety-audited)

| ZBG | Status | Rationale |
|---|---|---|
| Hydroxamate | Hard-excluded | Project constraint |
| Hydrazide | Removed | N-N bond, oxidative cleavage, hydrazine-release precedent |
| Thiol (free) | Removed | Oxidizes to reactive disulfide |
| Benzisothiazolone | Removed | Ring-opens to reactive electrophile |
| 8-Hydroxyquinoline | Removed | Promiscuous non-Zn metal chelation; neurotoxicity precedent |
| Salicylamide | Kept | Established HDAC8 ZBG |
| Ortho-aminoanilide | Kept | Clinically precedented (entinostat/mocetinostat class) |
| Acylurea | Kept, flagged | Current FragBreed lead chemotype; ZBG mechanism unconfirmed in literature (see pipeline.py) |
| 3-HPT | Kept, flagged | Pyrithione-adjacent risk; open SAR area |
| Carboxylate | Added | Metabolically inert, weak/reversible chelator |
| Trifluoromethyl-ketone | Added | Reversible hydrate-forming ZBG |
| Cyclic-thione | Added | Generalizes 3-HPT; 101 HDAC8 IC50 rows (50 unique compounds) |
| alpha-amino-amide | Added | Whitehead 2011/Greenwood 2020 bidentate ZBG; 72 HDAC8 IC50 rows (60 unique compounds) |

Counts are HDAC8 IC50 rows in `data/HDAC_Docking_Inhibition.csv`. After deduplication
and measurement averaging, the cleaned training set (`hdac8_ic50_clean_MERGED.csv`)
carries fewer per chemotype. The numbers below exclude hydroxamates, the way the GA
seeds them out; the file itself keeps its 2,259 hydroxamate rows and the HDAC8 IC50
model trains on them: Ortho-aminoanilide 100,
Carboxylate 49, Cyclic-thione 46, alpha-amino-amide 28, 3-HPT 27,
Trifluoromethyl-ketone 22, Acylurea 2, Salicylamide 2. Those cleaned numbers are what
`ZBG_PERIPHERY_ELIGIBLE` in `ga.py` is based on. They fell from the earlier
384/136/50/29/27/23/8/6 when censored BindingDB and ChEMBL measurements stopped being
counted as exact.

## Data

`data/HDAC_Docking_Inhibition.csv` is the only input a data build needs. It is the
long-format master: one row per measurement, carrying `compound_name`, `smiles`,
`target`, `activity_type`, `activity_value`, `activity_units`, `source_file` and
`activity_qualifier`. `python data_prep.py` turns it into the six training CSVs.

Those six are generated output and are not tracked. They rebuild from the master in one
command, and keeping them in the repo meant six large diffs every time a row was added.
A fresh checkout therefore has the master, the provenance report, the drift baseline and
`models/run_state.pkl`, but no training CSVs. The notebook runs off the pickle and does
not need them; `train_all_models.py` and the parity diagnostic read them directly, so run
`python data_prep.py` first, or set `REBUILD_DATA = True` in the notebook.

- `data/HDAC_Docking_Inhibition.csv` — 94,906-row master (BindingDB, PubChem, ChEMBL,
  Glide docking runs; each row keeps its own `source_file`)
- `data/hdac8_ic50_clean_MERGED.csv` — 6,198 unique HDAC8 IC50 compounds
- `data/hdac1_ic50_clean.csv` / `data/hdac6_ic50_clean.csv` — 8,399 / 7,658 off-target IC50
- `data/hdac8_dock_clean_MERGED.csv` — 11,036 HDAC8 docking scores
- `data/hdac1_dock_clean.csv` / `data/hdac6_dock_clean.csv` — 946 / 1,003 off-target docking
- `data/data_prep_report.md` — per-source rows read, rows dropped and why, compounds
  contributed, and any redundant-source warnings, rewritten on every run
- `data/data_prep_baseline.json` — recorded compound counts; the run flags drift past 1%

Only exact measurements (`activity_qualifier` `=`) train a model. Censored values
(`>`, `<`, `>=`, `<=`, `~`) are counted in the report and excluded: 13,537 of the
master's rows are censored, and treating them as exact is what earlier builds did.

Adding data means one of two things, never new aggregation code: append rows to the
master in that schema, or drop the vendor download into a raw directory and run
`python data_prep.py --rebuild-master --raw-dir <dir>`, which re-derives the master
through the format parsers. Raw vendor downloads are not kept in the repo.

PubChem republishes ChEMBL and BindingDB records, so one experiment arrives through
two or three files. Rows matching on compound, target, activity type, qualifier and
value are counted once, which drops 31,080 duplicate rows and takes mean
`n_measurements` from about 2.5 to about 1.4. No compound is lost; only the duplicate
count is. Repeats inside a single source are kept, since those can be genuine
replicates. `--keep-duplicates` turns the collapse off.

A source can also be excluded for one target without being disabled everywhere.
`TARGET_SOURCE_EXCLUSIONS` in `sources.py` holds those per-target exclusions, and
`data_prep.py` applies them to IC50 rows only. HDAC1 and HDAC6 drop their PubChem
bioassay export (6,483 rows / 3,167 compounds and 5,394 rows / 2,711 compounds), both
validated on scaffold-CV R² at about +0.02 and +0.035.

HDAC8 was excluded the same way from 2026-08-23 to 2026-08-26 and now is not. The
exclusion was justified on a different metric, since scaffold-CV R² scores against the
same labels the exclusion edits and cannot see the defect: against labels built from
BindingDB only and held out by scaffold, dropping PubChem moved R² from 0.445 to 0.530
and MAE from 0.527 to 0.475 log units. That measurement still stands. What reversed it
was Run 8, the first generation run on the smaller set. HDAC8 IC50 training fell from
6,198 compounds to 3,604, which also shrank `ic50_df`, the frame the GA seeds from. In
baseline mode 46 of 54 final candidates came back flagged `ic50_model_low_confidence`
against 1 of 28 in Run 7, median similarity to the nearest training compound dropped from
0.486 to 0.316, and separate_zbg exported nothing. Cleaner labels bought nothing once the
model could no longer score what the search produced. Separating the two effects needs
assay-level identity that `parsers.py` discards; see the "Label-quality experiments" note
above `aggregate()` in `data_prep.py` for the table, the control arm, and the caveat. The
rows stay in the master and in the provenance report either way; the report lists every
exclusion applied on each run.

Two value-level filters run after those exclusions and before the weighted mean, and the
report logs both on every run. An `=`-qualified affinity row above 1,000,000 nM is
dropped as a parsing artifact: the master's own `>`-qualified "no detectable activity"
values cluster between 10,000 nM and 100,000 nM, so an exact measurement past 1 mM sits
an order of magnitude beyond where the assays stop reporting numbers. That catches 2
HDAC1 rows on the current master, because the PubChem exports holding the rest are
already excluded for their target. Separately, inside each compound's own duplicate
measurements (n >= 5), a MAD-based modified z-score drops points beyond `|z| > 3.5`,
with the group MAD floored at 0.5 log units first. The floor is the load-bearing part.
Several sources re-report one published number, so a group of tied values reads as MAD
near zero and any point that differs at all scores as extreme; unfloored, the filter
deleted replicates 0.02 log units from their own median and stripped entinostat's two
most potent HDAC1 measurements. Floored, it removes 31 rows, every one at least 2.6 log
units (about 400x) from its group median, which is unit-scale error in both directions:
SAHA at 0.002 nM and at 82,000 nM against a 29 nM group median. Across the three IC50
outputs that moves 22 labels and drops 2 compounds. `--affinity-ceiling-nm`, `--outlier-min-n`,
`--outlier-z-threshold` and `--outlier-mad-floor` override the defaults, and the report
describes whatever settings the run used.

Both filters have to run here rather than in `train_all_models.py`. The six CSVs are one
row per compound, so by the time a trainer opens them the duplicate measurements these
filters operate on no longer exist. Running before the weighted mean is also what lets a
single corrupted row be removed while the compound's remaining good measurements still
produce a label; afterwards the mean is already contaminated and the only move left is
deleting the compound.

Redundant sources are detected separately and reported, not removed. The current run
flags `chembl_hdac8_ic50_raw.csv` as 96.2% contained in `pubchem_bioassay_hdac8.csv`
with a median pIC50 difference of 0.000. Its identical measurements are already
counted once, so what remains is a judgment call about whether the file earns its
place; 114 of its compounds appear nowhere else.

Model performance (scaffold-grouped CV R², as `train_all_models.py` produces it). The
last measured values are HDAC8 IC50 0.51, HDAC8 docking 0.42, HDAC1 IC50 0.60, HDAC6
IC50 0.58, all taken while HDAC8 still excluded its PubChem rows.

**The shipped `models/run_state.pkl` is out of date as of 2026-08-26.** It is the
PubChem-excluded HDAC8 build, 3,604 compounds, and `TARGET_SOURCE_EXCLUSIONS` no longer
excludes them. Rebuild the CSVs and retrain before trusting either the pickle or the
numbers above. HDAC8 IC50 should return to roughly the 0.55 it read on the 6,198-compound
set, though nothing here has re-measured it since the value ceiling and outlier filters
landed.

The three IC50 models use slower-shrinkage boosting settings (`learning_rate=0.05,`
`max_iter=300, min_samples_leaf=10`), and HDAC1/HDAC6 exclude their PubChem rows via
`TARGET_SOURCE_EXCLUSIONS`. HDAC1/HDAC6 docking models are modest
(0.15/0.19) due to small training sets with high scaffold diversity, so treat them as
directional, not precise; they keep the original boosting settings, which score better
than the tuned ones at that sample size.

The value ceiling and the outlier filter cost nothing and buy nothing measurable. Trained
twice in one environment, once from CSVs built with both filters off and once with them
on: HDAC8 IC50 0.514 to 0.513, HDAC1 IC50 0.599 to 0.604, HDAC6 IC50 0.583 to 0.584, and
all three docking models identical because their CSVs never change. Every delta sits an
order of magnitude inside its own CV fold spread, which ranges from ±0.012 to ±0.074
across the three IC50 models, and that is what a change touching 22 labels out of 19,659
IC50 training compounds should look like. They are a
correctness guard against unit-scale errors reaching a training label, not a performance
change, and that is the standard they should be judged against. An earlier version of
this work reported the filters as costing HDAC8 0.021 R²; that compared against a
`run_state.pkl` trained on the pre-exclusion 6,198-compound set, so it was measuring the
PubChem exclusion rather than the filters.

## Output columns

Every candidate CSV includes: `SMILES`, `zbg_tag`, `pIC50_pred`, `IC50_nM_est`,
`IC50_tier`, `docking_pred`, `docking_hdac1_pred`, `docking_hdac6_pred`,
`docking_selectivity`, `pIC50_hdac1_pred`, `pIC50_hdac6_pred`, `selectivity_vs_hdac1/6`,
`passes_ic50_selectivity`, `MW`, `cLogP`, `HBD`, `HBA`, `TPSA`, `RotB`, `sa_score`,
`pains_brenk_flagged`, plus applicability-domain and precedent flags.

## Setup and running the notebook

### 1. Folder structure

The notebook navigates via `../`, so it expects this layout relative to the repo root:

```
repo-root/
├── data/                     # required if REBUILD_DATA=True or RETRAIN=True
│   ├── HDAC_Docking_Inhibition.csv   # the only input data_prep.py needs
│   ├── data_prep_baseline.json
│   ├── data_prep_report.md
│   ├── hdac1_dock_clean.csv
│   ├── hdac1_ic50_clean.csv
│   ├── hdac6_dock_clean.csv
│   ├── hdac6_ic50_clean.csv
│   ├── hdac8_dock_clean_MERGED.csv
│   └── hdac8_ic50_clean_MERGED.csv
├── models/                   # required if RETRAIN=False / REGENERATE=False
│   ├── run_state.pkl
│   ├── docking_selective_run_state.pkl
│   ├── models.md
│   └── Models Runs 1-3/, Models Runs 4-5/, Models Run 7/   # archived per-run pickles,
│                                                            # not read by any code
├── scripts/
│   ├── pipeline.py
│   ├── ga.py
│   ├── data_prep.py
│   ├── sources.py
│   ├── parsers.py
│   ├── train_all_models.py
│   ├── run_docking_selective.py
│   └── make_figures.py
├── notebooks/
│   └── hHDAC8_docking_selective.ipynb
├── candidates/                # not in repo, created automatically on first run
│   ├── baseline/
│   ├── separate_zbg/
│   └── integrated/
├── figures/                   # not in repo, created automatically on first run
│   ├── baseline/
│   ├── separate_zbg/
│   ├── integrated/
│   └── diagnostic/            # only if make_figures.py --diagnostic has been run
├── Runs/                      # archived results, Run 1 through Run 7
└── model_overview.md          # plain-language walkthrough of the four stages
```

Mode subfolders appear only for modes that have actually been run.

### 2. Install dependencies

```bash
pip install numpy pandas matplotlib "scikit-learn==1.9.0" rdkit jupyter ipykernel
```

Pin `scikit-learn==1.9.0`. The shipped `models/*.pkl` files were pickled under 1.9.0, and
newer sklearn versions restructure `HistGradientBoostingRegressor`'s internal loss
classes, which breaks `pickle.load()` on the shipped models. `sascorer` needs no separate
install; it's pulled from RDKit's own `Contrib/SA_Score`.

### 3. Launch and run

```bash
cd notebooks
jupyter notebook hHDAC8_docking_selective.ipynb
# Run All
```

The notebook has four switches near the top:

- **`REBUILD_DATA`** (`False`): rebuild the six training CSVs in `../data/` from the master
  file `../data/HDAC_Docking_Inhibition.csv`, by running `data_prep.py --update-baseline`.
  Set this after adding rows to the master. It forces `RETRAIN` on, since the shipped
  `run_state.pkl` was trained on the previous CSVs.
- **`RETRAIN`** (`False`): retrain all six models from `../data/` and rebuild
  `../models/run_state.pkl` (a few minutes).
- **`REGENERATE`** (`False`): re-run the full eight-island GA (about 25 minutes).
- **`RUN_MODE`** (`None`): which execution mode's results to work with. Left as `None`,
  it loads whichever mode was saved most recently, so running the script and then running
  the notebook needs no edits. Set it to `'baseline'`, `'separate_zbg'`, or `'integrated'`
  to pin one. When regenerating with `RUN_MODE = None` it defaults to `'baseline'`, since
  there is no completed run to infer intent from.

With `REBUILD_DATA`, `RETRAIN` and `REGENERATE` left `False`, the notebook loads the
cached models and the cached GA hit pool for the selected mode, rebuilds all the
deliverables and all nine figures, and defines `predict_from_smiles()`. The whole run
finishes in under a minute and reproduces the shipped results. It reads from
`../models/`, imports from `../scripts/`, and writes out to `../candidates/<mode>/` and
`../figures/<mode>/`.

The notebook imports `load_mode_run_state` and `save_mode_run_state` from
`run_docking_selective.py` rather than reimplementing them, so the notebook and the script
cannot drift apart on the run-state format.

To retrain or regenerate from the command line instead:

```bash
cd scripts
python3 train_all_models.py        # rebuild ../models/run_state.pkl from ../data
python3 run_docking_selective.py   # run the enabled modes, export candidates + figures
python3 make_figures.py            # regenerate figures from candidate CSVs (defaults to
                                   # the un-suffixed ../candidates and ../figures paths;
                                   # pass cand_dir/fig_dir for a specific mode)
```

`run_docking_selective.py` generates each enabled mode's figures itself, so
`make_figures.py` only needs running standalone if you want to regenerate figures without
re-running the GA.

## Development diagnostics
`python3 make_figures.py --diagnostic` writes `figures/diagnostic/ic50_parity.png`, an
out-of-fold predicted-vs-actual pIC50 plot for the three IC50 models. It is internal
validation only, it is not part of the figure set above, and it takes longer than the
other figures because it refits each model through 5-fold CV instead of reusing
`run_state.pkl`.

## Known limitations
- Lack of training data results in low R^2 values, especially for HDAC 1 & 6 docking
- Measured IC50s disagree across sources, sometimes by orders of magnitude. One "IC50"
  covers different substrates, enzyme preps, and biochemical vs cellular formats, and
  the label is a weighted mean of whatever survives deduplication, so a compound with
  wide spread gets one averaged number and no warning. PCI-34051 is 10 nM in the
  literature and trains here at 37 nM, and that is after the PubChem exclusion
- Separating good measurements from bad needs assay-level metadata (PubChem AID, ChEMBL
  assay id) that `parsers.py` does not keep. Dropping the PubChem exports is the coarse
  workaround in place now; filtering by potency or by activity type was tested and did
  not work
- Values should be tested using software such as Maestro before in-vitro assays
