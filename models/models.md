## Models

The two pickles in this folder are the current pretrained files, and they are the only
ones any code loads:

- `run_state.pkl` holds the six trained model bundles (HDAC8/1/6 IC50 and HDAC8/1/6
  docking) plus `ic50_df`, the HDAC8 IC50 training frame the GA seeds from.
- `docking_selective_run_state.pkl` holds each generation mode's result dataframes,
  keyed by mode name. No model bundles live here.

The subfolders archive the pickles from earlier runs. Nothing in the pipeline reads
them; they exist so a past run can be reproduced or compared against.

- `Models Runs 1-3/` for Run 1 through Run 3
- `Models Runs 4-5/` for Run 4 and Run 5
- `Models Run 7/` for Run 7

Run 6 has no archived model folder.
