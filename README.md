# Layer-Wise Representation Learning for Vibration-Based Ball-Bearing Fault Diagnosis

Code and aggregated results for a study of a hybrid CNN–SVM pipeline for rolling-element
bearing fault diagnosis from vibration signals. A one-dimensional CNN is used as an automatic
feature extractor and a support vector machine (SVM) as the final classifier, and the **depth
at which features are extracted** is treated as a selectable parameter chosen by
cross-validation on the training data alone.

The analysis is carried out on two public experimental benchmarks: the **Case Western Reserve
University (CWRU)** bearing data set and the **Paderborn University (KAt-DataCenter)** bearing
data set, the latter containing real accelerated-lifetime damage.

> Associated paper: *under review*. This repository will be updated with the DOI on acceptance.

## What the code covers

- Comparison of hand-crafted statistical features vs. CNN-learned representations (with a
  fair standardized baseline), confusion matrices and t-SNE feature-space visualizations.
- A 46-run layer-wise ablation over CNN depths, kernels, and normalization.
- A **train-only cross-validation** procedure that selects the extraction depth.
- **Leave-one-load-out / leave-one-condition-out** cross-condition evaluation.
- Test-time **additive-noise (SNR)** robustness.
- **Replication of the whole analysis on the Paderborn benchmark.**

## Repository structure

```
code/         experiment and analysis scripts
notebooks/    Jupyter notebooks (quick check + Paderborn replication)
results/      aggregated result CSVs that back the paper tables/figures
              results/paderborn/  Paderborn aggregates
```

## Data

The datasets are **not redistributed** here (they are external benchmarks with their own terms).

- **CWRU** — Bearing Data Center: <https://engineering.case.edu/bearingdatacenter>
- **Paderborn** — KAt-DataCenter (CC BY-NC): <https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter>

Download the drive-end signals and either place them under `data/cwru` and `data/paderborn`,
or point the scripts at your own location with the environment variables
`BEARING_DATA_CWRU` and `BEARING_DATA_PU`.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.11+, TensorFlow 2.x, scikit-learn. A GPU or a reserved workstation is recommended for
the repeated-training experiments; the aggregated outputs in `results/` let the paper's
tables and figures be reproduced without re-running every model.

## Reproducing the results

| Script | Produces |
|---|---|
| `code/regenerate_bearing_results.py` | single-run baselines, confusion matrices, t-SNE inputs |
| `code/std_baseline.py` | standardized statistical-feature baseline |
| `code/eai_ablation_experiments.py` | 46-run layer-wise ablation |
| `code/cwru_cv.py` + `code/cv_stats.py` | cross-validated depth selection and its statistics |
| `code/crossload_snr.py` | within-load vs. leave-one-load-out split and the SNR sweep |
| `code/metrics_compute.py` | macro-F1 / per-class recall |
| `notebooks/pu_crossdataset_experiments.ipynb` + `code/pu_stats.py` | Paderborn replication |
| `code/figure_generation.py` | schematic figures used in the paper |

### Notes on reproducibility

- The **single-run** models (Table with 99.40 % etc.) reuse a network trained in the original
  study; that saved model is not included, so those specific single-run numbers are not
  reproducible from scratch. The 46-run ablation, cross-validation, cross-load, noise, and
  Paderborn experiments **are** reproducible from the scripts.
- Trainings are stochastic; per-run values vary within the reported standard deviations.
- The scripts were run on Windows with a local dataset path; adapt the paths (see **Data**)
  before running elsewhere.

## License

MIT — see [LICENSE](LICENSE).
