# data_prep provenance report

## Inputs

| source | format | status | rows read | rows kept | censored | compounds |
|---|---|---|---|---|---|---|
| hdac_docking_inhibition | long_format_csv | ok | 94,905 | 94,661 | 13,537 | 27,230 |

## Rows dropped, by input and reason

- **hdac_docking_inhibition**: target_unmapped 244

## Provenance (per source_file inside the master)

| source_file | rows | censored | duplicate rows dropped | targets | types | compounds contributed |
|---|---|---|---|---|---|---|
| pubchem_bioassay_hdac1.csv | 18,859 | 3,319 | 11,001 | HDAC1 | EC50, IC50, Kd, Ki | 10,883 |
| pubchem_bioassay_hdac6.csv | 16,330 | 2,133 | 9,855 | HDAC6 | EC50, IC50, Kd, Ki | 9,795 |
| bindingdb_hdac1.tsv | 13,708 | 2,566 | 564 | HDAC1 | EC50, IC50, Kd, Ki | 8,558 |
| bindingdb_hdac6.tsv | 12,306 | 1,596 | 327 | HDAC6 | EC50, IC50, Kd, Ki | 7,709 |
| hdac8_htvs_fragbreed_glide.csv | 11,036 | 0 | 0 | HDAC8 | docking_score | 11,036 |
| pubchem_bioassay_hdac8.csv | 9,921 | 1,771 | 4,974 | HDAC8 | EC50, IC50, Kd, Ki | 5,692 |
| bindingdb_hdac8.tsv | 5,779 | 1,200 | 233 | HDAC8 | EC50, IC50, Kd, Ki | 3,397 |
| chembl_hdac8_ic50_raw.csv | 4,773 | 952 | 4,126 | HDAC8 | IC50 | 3,018 |
| hdac6_docking_scores.sdf | 1,003 | 0 | 0 | HDAC6 | docking_score | 1,003 |
| hdac1_docking_scores.sdf | 946 | 0 | 0 | HDAC1 | docking_score | 946 |

31,080 rows were the same measurement reported by more than one source (PubChem mirrors ChEMBL and BindingDB). Each is counted once, so n_measurements reflects distinct measurements rather than distinct files. Rows, censored and compounds above are counted before that collapse.

## Redundant / superseded sources

- **REDUNDANT: `chembl_hdac8_ic50_raw.csv` inside `pubchem_bioassay_hdac8.csv` (HDAC8 IC50)** -- 2,904 of 3,018 compounds (96.2%) also appear in `pubchem_bioassay_hdac8.csv` (5,692 compounds); median |delta value| 0.000.
    - The identical measurements are already counted once (see the duplicate column above), so n_measurements is not inflated by this. What is left is a judgment call: `chembl_hdac8_ic50_raw.csv` adds little beyond `pubchem_bioassay_hdac8.csv`. Nothing was removed automatically.

## Target-specific source exclusions

These rows are present in the master and are counted in the provenance table above; they were held out of the listed target-and-type training set only. Every other target still sees them.

- **HDAC8 IC50: excluded `pubchem_bioassay_hdac8.csv` per `TARGET_SOURCE_EXCLUSIONS`** -- 3,823 rows removed, 2,594 compounds dropped from the output entirely (the rest keep a measurement from another source). See the TARGET_SOURCE_EXCLUSIONS comment in sources.py for the scaffold-CV evidence behind this entry.
- **HDAC1 IC50: excluded `pubchem_bioassay_hdac1.csv` per `TARGET_SOURCE_EXCLUSIONS`** -- 6,483 rows removed, 3,167 compounds dropped from the output entirely (the rest keep a measurement from another source). See the TARGET_SOURCE_EXCLUSIONS comment in sources.py for the scaffold-CV evidence behind this entry.
- **HDAC6 IC50: excluded `pubchem_bioassay_hdac6.csv` per `TARGET_SOURCE_EXCLUSIONS`** -- 5,394 rows removed, 2,711 compounds dropped from the output entirely (the rest keep a measurement from another source). See the TARGET_SOURCE_EXCLUSIONS comment in sources.py for the scaffold-CV evidence behind this entry.

## Value ceiling exclusions

An `=`-qualified affinity row above 1,000,000 nM is treated as a parsing or scrape artifact, not a real exact measurement, and is dropped before aggregation. The bound sits far above where this dataset's own sources stop reporting numbers: their `>`-qualified "no detectable activity" values cluster between 10,000 nM and 100,000 nM. Counts below describe what survived `TARGET_SOURCE_EXCLUSIONS`, which runs first, not what the master holds.

- **HDAC1 IC50: 2 rows removed above 1,000,000 nM** -- 2 compounds dropped from the output entirely; largest removed value 4,100,000 nM.

## Per-compound outlier removal

For each canonical_smiles group with at least 5 duplicate measurements, a MAD-based modified z-score (Iglewicz & Hoaglin: `0.6745 * (x - median) / MAD`) is computed on the already log-transformed value (pIC50 or docking score), and points beyond `|modified z| > 3.5` are dropped. The group MAD is floored at 0.5 log units first, which is the load-bearing part: several sources re-report the same published number, so a group of tied values reads as MAD near zero and every point that differs at all scores as extreme. Unfloored, this removed replicates 0.02 log units from their own median. The floor also sets a hard minimum removable deviation of 2.59 log units (about 393x). Groups smaller than the minimum pass through untouched.

- **HDAC8 IC50: 4 rows removed across 3 compounds** (groups n=6-176; removed points sat 2.87-3.48 log units from their group median).
- **HDAC1 IC50: 11 rows removed across 9 compounds** (groups n=10-284; removed points sat 2.74-3.88 log units from their group median).
- **HDAC6 IC50: 16 rows removed across 10 compounds** (groups n=5-256; removed points sat 2.60-4.16 log units from their group median).

## Outputs

| file | compounds | mean n_measurements | baseline | change |
|---|---|---|---|---|
| hdac8_ic50_clean_MERGED.csv | 3,604 | 1.32 | 3,604 | unchanged |
| hdac1_ic50_clean.csv | 8,397 | 1.23 | 8,399 | -0.02% |
| hdac6_ic50_clean.csv | 7,658 | 1.32 | 7,658 | unchanged |
| hdac8_dock_clean_MERGED.csv | 11,036 | 1.00 | 11,036 | unchanged |
| hdac1_dock_clean.csv | 946 | 1.00 | 946 | unchanged |
| hdac6_dock_clean.csv | 1,003 | 1.00 | 1,003 | unchanged |

