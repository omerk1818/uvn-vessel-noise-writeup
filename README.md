# Added vessel energy in South African hydrophone windows: what a band-level window can and cannot tell

Research write-up and code for the **Underwater Vessel Noise Challenge** (Zindi, French Embassy in South Africa),
by Ömer Kiraz (Zindi: `omerk1818`). The write-up is in [`writeup/UVN_writeup.pdf`](writeup/UVN_writeup.pdf).

Every number and figure in the write-up comes from the notebooks below. The executed notebooks are included
**with their outputs**, so each value can be checked without re-running anything.

## Repository layout

```
writeup/     UVN_writeup.pdf (submitted write-up) and its LaTeX source
notebooks/   UVN_00 data preparation, V20 full protocol, V21 decomposition probe, soundscape, V19 (rejected HearMyShip arm)
scripts/     make_writeup_figures.py - redraws Figures 1-4
figures/     the four figures as used in the write-up
results/     soundscape tables (station summary, hourly levels)
```

## Where each result comes from

| write-up item | source (executed notebook, printed output) |
|---|---|
| Table 1, Figure 1a | V20: "RC1 shift decomposition" |
| Figure 1b | V20: "RC5 selected rule on transfer rows by true-share bin" |
| Section 4 hypotheses (absolute level, spectral cues, natural variability, hulls) | V20: "HYPOTHESIS VERDICTS", "RC2", "RC3" |
| HearMyShip arm | V19: "H6_hms_training_reduces_transfer_gap" |
| Figure 2, Section 5 (E0/E1/E2, stack) | V21: "PROBE" tables and "PROBE VERDICT" |
| Figure 3, Section 6 | soundscape notebook + `results/`; false shares from V21 |
| Figure 4, Appendix A | historical leaderboard values listed in Appendix A (audit only) |

## Run order (Google Colab, CPU runtime is enough)

| step | notebook | what it does | runtime |
|---|---|---|---|
| 0 | `notebooks/UVN_00_data_prep.ipynb` | VTUAD v1.3.2 → minute-level band bank (`vtuad_tol/`); SA background bank (`v4_outputs/v4_bg_bank.npz`) | VTUAD: ~30 GB streamed from Zenodo; bank: minutes |
| 1 | `notebooks/UVN_V20_AbsLevel_SameStation_OfficialPrior.ipynb` | full protocol: generators, folds, models B/C/L, decision layer, shift decomposition, hypotheses, zero controls; final fit and test inference in the last cell | 37 min (2 cores) |
| 2 | `notebooks/UVN_V21_Decomposition_Probe_Stack.ipynb` | per-window decomposition (E0/E1/E2) on V20's exact validation rows, LOFO stack; reuses V20's fold models | 11 min |
| 3 | `notebooks/UVN_writeup_soundscape.ipynb` | relative, uncalibrated soundscape of the released recordings | 1.5 min |
| 4 | `scripts/make_writeup_figures.py --soundscape-dir results` | redraws Figures 1–4 into `figures/` | seconds |
| (H6) | `notebooks/UVN_V19_HearMyShip_FamilyHeldOut.ipynb` | record of the rejected HearMyShip training arm (needs the HearMyShip tables under `external/hearmyship/`) | 15.5 min (fold models cached) |

Each notebook runs top to bottom ("Run all"). Defaults: `RUN_MODE='PILOT'`, `PRIOR_FAMILY_FLAG='official'`.

## Inputs (Google Drive, `MyDrive/UnderwaterVesselNoiseChallenge/`)

- `South_African_Real_Acoustics.zip`, `Test (2).csv`, `sample_submission (3).csv`, `maritime_starter_notebook.ipynb`
  from the challenge data page. **Challenge data are not redistributed here**; the challenge's data-access terms apply.
- `vtuad_tol/` and `v4_outputs/v4_bg_bank.npz`, produced by step 0.
- Step 2 reads V20's fold models from `v20_outputs/_cache/` (it retrains them if absent, ~25 min).

## Rules followed by this code

- The test file is read **once, in the final cell of V20/V21, for inference only**. No prior, threshold, weight,
  temperature or model choice is set from test inputs or leaderboard feedback; all selection uses out-of-fold rows
  built from released recordings and VTUAD.
- Earlier leaderboard-informed experiments (constant probes, an affine rescaling of an older CNN, searches on test
  inputs) are **not** part of this code; they are declared in Appendix A of the write-up.

## Reproducibility

Seeds are fixed (`SEED = 20261201`). Every run writes `config.json`, `manifest.json` and input fingerprints to its run
folder. Fold datasets and models are cached under a key that hashes the configuration, fold table, feature names,
generator families and code version (V20/V21 key `4112edfd95cd`). V21 checks that its regenerated validation rows
equal V20's stored targets before using them.

## Environment

`requirements.txt`; versions recorded by the runs: Python 3.13, NumPy 2.4.6, pandas 2.2.3, LightGBM 4.6.0,
SciPy 1.16.3, scikit-learn 1.6.1, Matplotlib 3.10.0.

## External data

- **VTUAD v1.3.2**: Yuan, Wang, Li, Chen, Zeng, Liu. *VTUAD: An AIS-Auto-Labeled Vessel-Type Underwater Acoustic
  Dataset Reconstructed from Ocean Networks Canada Archives.* Zenodo record 23037895. CC BY 4.0. Used for all
  controlled additions.
- **HearMyShip V1** (Science Data Bank): 41 passages from 3 vessels, used only in the rejected V19 arm; not used by
  V20/V21.

## Licence

Code: MIT (see `LICENSE`). The write-up PDF and figures: CC BY 4.0. Data are not included.
