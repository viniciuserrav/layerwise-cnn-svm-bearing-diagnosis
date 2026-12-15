# Layer-wise representation learning for vibration-based ball-bearing fault diagnosis

This repository contains the code and the results of a study on the diagnosis of ball-bearing faults from
vibration signals. A one-dimensional convolutional neural network (CNN) is trained to classify short windows of
the raw signal. A support vector machine (SVM) then takes the place of its output layer and classifies the
activations of one layer of the trained network. The study treats the depth of that layer as a parameter of the
method and selects it by cross-validation on the training data.

The experiments use two public data sets: the bearing data of Case Western Reserve University (CWRU), with seeded
faults, and the bearing data of Paderborn University, with real damage produced in accelerated lifetime tests.

The study is described in the paper:

> V. S. Vianna and M. Dias Junior. *Layer-Wise Representation Learning for Vibration-Based Ball-Bearing Fault
> Diagnosis*. Manuscript under review.

The code and the results correspond to the revised version of the manuscript. The code of the submitted version
is kept under the tag `v1.0-submitted`. The reference of the article will be added to this page when it is
published.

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
softmax layer. It has 121,822 trainable parameters in the ten-class problem. Six layers are candidates for the
feature extraction:

| Layer | Output shape | Features per window |
|---|---|---|
| `pool1` | 151 × 64 | 9,664 |
| `pool2` | 66 × 48 | 3,168 |
| `pool3` | 25 × 36 | 900 |
| `conv4` | 10 × 24 | 240 |
| `conv5` | 4 × 8 | 32 |
| `dense32` | 32 | 32 |

The layer `flatten` of the network holds the same 32 values as `conv5`, arranged in a vector, so that the two
names designate one candidate. The SVM uses the one-versus-one scheme with `C = 1` and a linear or a radial basis
function (RBF) kernel. The features are used either as extracted or standardized with the mean and the standard
deviation of the training windows.

The layer is selected as follows. The CNN is trained once on the training windows, with 10% of them held out for
early stopping. For each candidate layer, a linear SVM is then evaluated on the raw and on the standardized
features of the training windows by five-fold stratified cross-validation. The configuration with the highest
mean score is trained on all training windows and evaluated once on the test windows. The test windows take no
part in the training of the network or in the selection.

## Experiments

The first five groups of experiments use the CWRU data with ten classes: the healthy bearing and nine faults,
given by three locations (ball, inner race, and outer race) and three diameters. The data set has 7,900 windows,
and a random partition gives 6,320 training windows and 1,580 test windows.

- **Single-partition comparison:** an SVM trained on five statistical features of each window (root mean square,
  maximum, crest factor, skewness, and kurtosis) is compared with the CNN and with SVMs trained on the features of
  the CNN, in one training of 900 epochs.
- **Layer-wise ablation:** 46 networks are trained for 100 epochs, each with its own partition and seed. For each
  network, SVMs with the linear and the RBF kernel are trained on the raw and on the standardized features of each
  candidate layer.
- **Selection of the layer and disturbances:** in ten trainings with early stopping, the layer is selected by the
  cross-validation described above. The test windows are then disturbed with white, pink, and brown noise at
  signal-to-noise ratios (SNRs) from 30 to −5 dB and with the rounding of a 12-bit converter that uses a fraction
  of its range.
- **Reference networks:** the WDCNN and a one-dimensional ResNet18 are trained on the same windows, with the same
  partitions, seeds, and disturbances.
- **Change of load:** in the leave-one-load-out protocol, the windows of one motor load are held out for the test,
  with three seeds for each of the four loads.
- **Paderborn data:** the selection of the layer, the random split, a split that leaves one operating condition
  out, and a test with white noise are run on three classes of the Paderborn data (healthy, outer-race damage, and
  inner-race damage), with the signals resampled from 64 to 12 kHz.

## Repository structure

| Folder | Content |
|---|---|
| [`code/`](code) | Scripts of the CWRU experiments and of the analysis of the results. |
| [`code/figures/`](code/figures) | Scripts of the result figures. |
| [`notebooks/`](notebooks) | Jupyter notebook of the experiments on the Paderborn data. |
| [`results/cwru/`](results/cwru) | One result file per run of the CWRU experiments, and the tables computed from them. |
| [`results/paderborn/`](results/paderborn) | Aggregated results of the Paderborn data in CSV files. |

## Installation

The code requires Python 3.11 or newer.

```bash
git clone https://github.com/viniciuserrav/layerwise-cnn-svm-bearing-diagnosis.git
cd layerwise-cnn-svm-bearing-diagnosis
pip install -r requirements.txt
```

The scripts depend on NumPy, pandas, SciPy, scikit-learn, TensorFlow 2, and Matplotlib. The figure scripts convert
each figure from SVG to PDF with [Inkscape](https://inkscape.org), and they keep only the SVG when the program is
not installed. The experiments that repeat the training are long, so a graphics processing unit (GPU) is
recommended for them. The files in `results/` allow the tables of the paper to be checked without a new training.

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

The script `code/prepare_data.py` cuts the 40 records into windows and writes them to one file. Each record gives
at most 200 consecutive windows, starting at its first sample. The 36 fault records are sampled at 12 kHz. The
four normal records are sampled at 48 kHz and are decimated to 12 kHz with a polyphase filter before the
segmentation, so that every window spans the same time interval. The normal record at 0 HP is shorter than the
others and gives 100 windows. Each normal record is read by the name of its drive-end variable, because the file
`normal_2.mat` of the Bearing Data Center holds two records.

The Paderborn files keep their original names, in one folder per bearing. The notebook of the Paderborn
experiments downloads and extracts the six bearing archives when these folders are absent. This step calls the
`curl` and `tar` programs of Windows.

## Running the CWRU experiments

The experiments run in three steps: the window file is built, the runs are executed, and the result files are
aggregated.

```bash
python code/prepare_data.py data/cwru data/cwru_windows.npz
python code/run_experiments.py data/cwru_windows.npz results/cwru
python code/manuscript_numbers.py results/cwru
python code/figures/make_figures.py
```

The script `run_experiments.py` writes one result file per run and skips the runs whose file exists, so that an
interrupted batch can be started again. The option `--only` selects the experiments, the option `--shard` divides
the runs among several processes, and the option `--smoke` runs a short version of every experiment to test the
installation:

```bash
python code/run_experiments.py data/cwru_windows.npz outputs --smoke
python code/run_experiments.py data/cwru_windows.npz results/cwru --only ablation --shard 0/2
```

| Script | Content |
|---|---|
| `code/prepare_data.py` | Segmentation of the CWRU records into the window file. |
| `code/core.py` | Networks, readers of the layers, selection of the layer, disturbances, and one training with early stopping. |
| `code/core_single.py` | Single-partition comparison. |
| `code/core_ablation.py` | One training of the layer-wise ablation, with the SVMs of every layer. |
| `code/core_lolo.py` | One run of the leave-one-load-out protocol. |
| `code/run_experiments.py` | Execution of the five groups of CWRU experiments. |
| `code/manuscript_numbers.py` | Statistics of the manuscript, computed from the result files, and tables read by the figures. |
| `code/figures/make_figures.py` | Result figures: confusion matrices, t-SNE projections, ablation, and disturbances. |
| `notebooks/pu_crossdataset_experiments.ipynb` | Experiments on the Paderborn data, with the files in the folder given by `BEARING_DATA_PU` (default: `data/paderborn`). |
| `code/pu_stats.py` | Paired tests of the Paderborn runs. |

## Result files

| Folder or file in `results/` | Content |
|---|---|
| `cwru/single_run/` | Accuracy, macro-averaged metrics, confusion matrices, features, labels, and training history of the single-partition comparison. |
| `cwru/ablation/ablation_s<seed>.json` | Test accuracy of the softmax output and of the SVMs of every layer, kernel, and scaling in each of the 46 trainings, with the cross-validation scores. |
| `cwru/trainings/cnn_s<seed>.json` | Ten trainings of the proposed network: test accuracy of each layer, selected configuration, and accuracy under each disturbance. |
| `cwru/trainings/wdcnn_s<seed>.json` and `cwru/trainings/resnet18_s<seed>.json` | Ten trainings of each reference network, with the same disturbances. |
| `cwru/lolo/L<load>_s<seed>.json` | Runs of the leave-one-load-out protocol, with the test accuracy of each layer. |
| `cwru/tables/ablation_accuracy_long.csv` and `cwru/tables/ablation_summary.csv` | Test accuracy of each run of the ablation and its statistics for each configuration. |
| `cwru/tables/noise_curves.csv` | Mean accuracy and confidence interval at each level of the four disturbances. |
| `cwru/tables/manuscript_numbers.json` | Statistics of the paired comparisons. |
| `paderborn/pu_cv_selection.csv` | Layer selected in each run on the Paderborn data, with the test accuracies. |
| `paderborn/pu_summary.csv` and `paderborn/pu_perfold.csv` | Statistics of the Paderborn runs for each split and for each held-out operating condition. |
| `paderborn/pu_snr.csv` | Test accuracy at each SNR of the noise test on the Paderborn data. |

## Reproducibility

- Each run sets the seeds of the partition, of the initial weights, and of the order of the mini-batches. The
  trainings on a GPU are still not deterministic, so that a new run is expected to give values close to the
  stored ones and not to repeat them.
- The comparisons are reported through the paired difference in each run, with the 95% bootstrap interval of its
  mean and the corrected resampled t-test of Nadeau and Bengio (2003).
- The trained networks are not part of this repository.

## Scope and limitations

- In the random split, the training and the test windows are cut from the same recordings. The splits that hold
  out one motor load or one operating condition give lower accuracies.
- In both data sets, the same bearings appear in the training and in the test sets. An evaluation on bearings held
  out from the training is not part of this version of the code.
- The single-partition comparison depends on one training of the network. The 46 runs of the ablation and the ten
  trainings with early stopping give the variation between trainings.
- The disturbances are synthetic and are added to the test windows only. The networks are trained on the signals
  as measured.

## License and funding

The code is released under the [MIT License](LICENSE). This work was supported by the Coordenação de
Aperfeiçoamento de Pessoal de Nível Superior (CAPES), Brazil, Finance Code 001.
