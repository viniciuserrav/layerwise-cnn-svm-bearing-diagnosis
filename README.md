# Layer-wise representation learning for vibration-based ball-bearing fault diagnosis

This repository contains the code and the aggregated results of a study on the diagnosis of ball-bearing faults
from vibration signals. A one-dimensional convolutional neural network (CNN) is trained to classify short windows
of the raw signal. A support vector machine (SVM) then takes the place of its output layer and classifies the
activations of one layer of the trained network. The study treats the depth of that layer as a parameter of the
method and selects it by cross-validation on the training data.

The experiments use two public data sets: the bearing data of Case Western Reserve University (CWRU), with seeded
faults, and the bearing data of Paderborn University, with real damage produced in accelerated lifetime tests.

The study is described in the paper:

> V. S. Vianna and M. Dias Junior. *Layer-Wise Representation Learning for Vibration-Based Ball-Bearing Fault
> Diagnosis*. Manuscript under review.

The code corresponds to the submitted version of the manuscript. The reference of the article will be added to
this page when it is published.

## How the pipeline works

Each signal is cut into non-overlapping windows of 604 samples, and each window is classified on its own. The
pipeline has three steps:

- **Training of the CNN:** the network is trained as a classifier on the training windows, with a softmax output
  layer.
- **Feature extraction:** the output of one layer of the trained network is flattened into a vector, which becomes
  the feature vector of the window.
- **Classification:** an SVM is trained on the feature vectors of the training windows and classifies the test
  windows.

The network has five convolutional layers, three max-pooling layers, a dense layer with 32 sigmoid units, and the
softmax layer. It has 121,822 trainable parameters in the ten-class problem. Seven layers are candidates for the
feature extraction:

| Layer | Output shape | Features per window |
|---|---|---|
| `pool1` | 151 × 64 | 9,664 |
| `pool2` | 66 × 48 | 3,168 |
| `pool3` | 25 × 36 | 900 |
| `conv4` | 10 × 24 | 240 |
| `conv5` | 4 × 8 | 32 |
| `flatten` | 32 | 32 |
| `dense32` | 32 | 32 |

The layer `flatten` holds the same 32 values as `conv5`, arranged in a vector. The SVM uses the one-versus-one
scheme with `C = 1` and a linear or a radial basis function (RBF) kernel. The features are used either as extracted
or standardized with the mean and the standard deviation of the training windows.

The script `code/cwru_cv.py` selects the layer as follows. The CNN is trained once on the training windows, with
10% of them held out for early stopping. For each candidate layer, a linear SVM is then evaluated on the raw and
on the standardized features of the training windows by five-fold stratified cross-validation. The configuration
with the highest mean score is trained on all training windows and evaluated once on the test windows.

## Experiments

The paper reports five groups of experiments. The first four use the CWRU data with ten classes: the healthy
bearing and nine faults, given by three locations (ball, inner race, and outer race) and three diameters.

- **Single-run comparison:** an SVM trained on five statistical features of each window (root mean square, maximum,
  crest factor, skewness, and kurtosis) is compared with the CNN and with SVMs trained on the features of the CNN.
- **Layer-wise ablation:** 46 networks are trained with different seeds. For each network, SVMs with the linear and
  the RBF kernel are trained on the raw and on the standardized features of each of the seven layers.
- **Selection of the layer:** in ten runs, the layer is selected by the cross-validation described above. The
  selected SVM is compared with the softmax output of the network and with the SVM trained on `dense32`.
- **Operating conditions and noise:** a random split of the windows is compared with a leave-one-load-out split, in
  which the windows of one motor load are held out for the test. White Gaussian noise is also added to the test
  windows, at signal-to-noise ratios (SNRs) from 30 to −5 dB.
- **Paderborn data:** the selection of the layer, the random split, a split that leaves one operating condition
  out, and the noise test are repeated on three classes of the Paderborn data (healthy, outer-race damage, and
  inner-race damage), with the signals resampled from 64 to 12 kHz.

## Repository structure

| Folder | Content |
|---|---|
| [`code/`](code) | Scripts of the experiments and of the analyses. |
| [`notebooks/`](notebooks) | Two Jupyter notebooks: a check of the environment and of the saved results, and the experiments on the Paderborn data. |
| [`results/`](results) | Aggregated results of the paper in CSV files. The results of the Paderborn data are in `results/paderborn/`. |

## Installation

The code requires Python 3.11 or newer.

```bash
git clone https://github.com/viniciuserrav/layerwise-cnn-svm-bearing-diagnosis.git
cd layerwise-cnn-svm-bearing-diagnosis
pip install -r requirements.txt
```

The scripts depend on NumPy, pandas, SciPy, scikit-learn, TensorFlow 2, Matplotlib, and tqdm. The experiments that
repeat the training are long, so a graphics processing unit (GPU) or a dedicated workstation is recommended for
them. The files in `results/` allow the tables of the paper to be checked without a new training.

## Data

The data sets are not redistributed in this repository, because each one has its own terms of use.

| Data set | Source | Records used |
|---|---|---|
| CWRU | [Bearing Data Center](https://engineering.case.edu/bearingdatacenter) | Drive-end accelerometer signal of the four normal records and of the 36 fault records of the 12 kHz drive-end set, at motor loads from 0 to 3 HP. |
| Paderborn | [KAt-DataCenter](https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter), license CC BY-NC 4.0 | Vibration signal of the bearings K001, K002, KA04, KA15, KI04, and KI14 under four operating conditions. |

The scripts expect one MATLAB file per CWRU record, named after the condition and the motor load. In the name
`IR014_2.mat`, for example, `IR` is the fault location, `014` is the fault diameter in thousandths of an inch, and
`2` is the motor load in HP. The outer-race records are those with the fault at the 6 o'clock position. The table
gives the number of the CWRU file behind each name:

| Condition | File names | 0 HP | 1 HP | 2 HP | 3 HP |
|---|---|---|---|---|---|
| Normal | `normal_0.mat` to `normal_3.mat` | 97 | 98 | 99 | 100 |
| Ball, 0.007 in | `B007_0.mat` to `B007_3.mat` | 118 | 119 | 120 | 121 |
| Ball, 0.014 in | `B014_0.mat` to `B014_3.mat` | 185 | 186 | 187 | 188 |
| Ball, 0.021 in | `B021_0.mat` to `B021_3.mat` | 222 | 223 | 224 | 225 |
| Inner race, 0.007 in | `IR007_0.mat` to `IR007_3.mat` | 105 | 106 | 107 | 108 |
| Inner race, 0.014 in | `IR014_0.mat` to `IR014_3.mat` | 169 | 170 | 171 | 172 |
| Inner race, 0.021 in | `IR021_0.mat` to `IR021_3.mat` | 209 | 210 | 211 | 212 |
| Outer race, 0.007 in | `OR007@6_0.mat` to `OR007@6_3.mat` | 130 | 131 | 132 | 133 |
| Outer race, 0.014 in | `OR014@6_0.mat` to `OR014@6_3.mat` | 197 | 198 | 199 | 200 |
| Outer race, 0.021 in | `OR021@6_0.mat` to `OR021@6_3.mat` | 234 | 235 | 236 | 237 |

The Paderborn files keep their original names, in one folder per bearing. The notebook of the Paderborn
experiments downloads and extracts the six bearing archives when these folders are absent. This step calls the
`curl` and `tar` programs of Windows.

## Scripts

Unless the table says otherwise, the paths are relative to the folder from which the script is run.

| Script | Content | Input | Output |
|---|---|---|---|
| `code/cwru_cv.py` | Selection of the layer by cross-validation, in ten runs. | CWRU files in the folder given by the environment variable `BEARING_DATA_CWRU` (default: `data/cwru`). | `outputs/cv_grid.csv` and `outputs/cv_selection.csv`. |
| `code/cv_stats.py` | Statistics and paired tests of the ten runs. | The file `cv_selection.csv`. | A summary and a copy of the input file. |
| `code/crossload_snr.py` | Random split, leave-one-load-out split, and noise test. | CWRU files in `BEARING_DATA_CWRU`. | Three CSV files of results and one confusion matrix per held-out load, in `outputs/`. |
| `code/eai_ablation_experiments.py` | Layer-wise ablation with 46 trainings. | The 40 CWRU files, searched in the working folder and in its subfolders. | `ablation_outputs/`. |
| `code/regenerate_bearing_results.py` | Single-run comparison. | CWRU files in `Notebook/dataset`, two levels above `code/`. | `code/image_latex/`, or the folder given by `--output-dir`. |
| `code/std_baseline.py` | SVM on the statistical features in raw and in standardized form. | Feature and label files written by `regenerate_bearing_results.py`, read from `results/`. | `results/result_statistical_standardized.csv`. |
| `code/metrics_compute.py` | Macro-averaged recall, precision, and F1 score. | Confusion matrices of the single run, read from `results/`, and of the ablation runs, read from the working folder. | Three CSV files in `results/`. |
| `notebooks/pu_crossdataset_experiments.ipynb` | Experiments on the Paderborn data. | Paderborn files in the folder given by `BEARING_DATA_PU` (default: `data/paderborn`). | `results/paderborn/`. |
| `code/pu_stats.py` | Paired tests of the Paderborn runs. | `pu_outputs/pu_cv_selection.csv`, one level above `code/`. | `pu_outputs/pu_pairwise_tests.csv`. |
| `code/figure_generation.py` | Schematic figures and result figures of the paper. | Result files in `code/image_latex/` and source images in `code/source_images/`. | `code/image_latex/`. |
| `notebooks/hybrid_cnn_svm_bearing_diagnosis.ipynb` | Check of the installed packages and inspection of saved ablation results. | `ablation_outputs/`, when present. | None. |

The scripts `cwru_cv.py` and `crossload_snr.py` and the Paderborn notebook run as provided once the data are in
place. The ablation script also runs as provided when the CWRU files are in the working folder or in one of its
subfolders. The first two scripts accept the option `--smoke`, which runs a short version to test the
installation:

```bash
python code/cwru_cv.py --smoke
python code/crossload_snr.py --smoke
```

The remaining scripts keep the folder layout of the working copy of the authors, and their paths have to be
adapted before a run. In `cv_stats.py`, the path of the input file and the paths of the two output files are
placeholders at the beginning and at the end of the script. The source images of `figure_generation.py` are not
part of this repository.

## Result files

| File in `results/` | Content |
|---|---|
| `result_accuracy_summary.csv` | Test accuracy of the five models of the single-run comparison. |
| `result_extended_metrics_singlerun.csv` | Accuracy and macro-averaged recall, precision, and F1 score of the same models. |
| `ablation_summary.csv` | Statistics of the test accuracy over the 46 runs for each layer, kernel, and normalization, and for the softmax output. |
| `cwru_cv_selection.csv` | Layer selected in each of the ten runs, with its cross-validation score and the test accuracies. |
| `cwru_cv_summary.csv` | Statistics of the test accuracy over the ten runs. |
| `crossload_runs_raw.csv` | Test accuracy of each run of the random split and of the leave-one-load-out split. |
| `crossload_overall.csv` and `crossload_perfold.csv` | Statistics of those runs for each split and for each held-out load. |
| `snr_robustness.csv` | Test accuracy at each SNR of the noise test. |
| `paderborn/pu_cv_selection.csv` | Layer selected in each run on the Paderborn data, with the test accuracies. |
| `paderborn/pu_summary.csv` and `paderborn/pu_perfold.csv` | Statistics of the Paderborn runs for each split and for each held-out operating condition. |
| `paderborn/pu_snr.csv` | Test accuracy at each SNR of the noise test on the Paderborn data. |

## Reproducibility

- The single-run comparison reuses a network trained in the original study. The saved network is not part of this
  repository, so the values of that comparison cannot be reproduced exactly. Without the option
  `--use-saved-model`, the script `regenerate_bearing_results.py` trains a new network.
- The trainings are stochastic. A new run is expected to give values close to the stored ones and not to repeat
  them.
- The experiments were run on Windows.

## Scope and limitations

- In the random split, the training and the test windows are cut from the same recordings. The splits that hold
  out one motor load or one operating condition give lower accuracies.
- In both data sets, the same bearings appear in the training and in the test sets. An evaluation on bearings held
  out from the training is not part of this version of the code.
- The single-run comparison depends on one training of the network. The 46 runs of the ablation and the ten runs of
  the selection give the variation between trainings.
- The noise test adds white Gaussian noise to the test windows only. The networks are trained on the signals as
  measured.

## License and funding

The code is released under the [MIT License](LICENSE). This work was supported by the Coordenação de
Aperfeiçoamento de Pessoal de Nível Superior (CAPES), Brazil, Finance Code 001.
