<div align="center">

# AttentDifferNet2: Conditional Normalizing Flows for Defect Localization in In-the-Wild Anomaly Detection

**Lucas Andrade Cruz · Mateus Souza Falcão**

Centro de Informática, Universidade Federal de Pernambuco, Recife, Brazil

![python](https://img.shields.io/badge/python-3.10-blue?style=plastic)
![pytorch](https://img.shields.io/badge/pytorch-2.5.1-orange?style=plastic)
![dataset](https://img.shields.io/badge/dataset-InsPLAD-green?style=plastic)

</div>

PyTorch implementation of **AttentDifferNet2**, a dual-head model for unsupervised anomaly detection and localization on in-the-wild aerial images of power-line components (InsPLAD).

- **Image head:** AttentDifferNet, unchanged. AlexNet backbone with SENet channel attention, Global Average Pooling and a normalizing flow. The image score is the negative log-likelihood averaged over 64 fixed rotations of the test image.
- **Localization head (CNF head):** a conditional normalizing flow in a CFLOW-AD-like configuration that reuses the frozen AttentDifferNet features and outputs a pixel-level anomaly map.
- One command trains both heads. Inference always uses both.

<div align="center">
<img src="assets/architecture.png" width="75%">
<p><em>Dual-head AttentDifferNet2. The original AttentDifferNet is in red and the added CNF head in blue.</em></p>
</div>

## Abstract

Deep learning anomaly detectors exceed 99% AUROC on controlled benchmarks such as MVTec AD, yet degrade significantly in uncontrolled (in-the-wild) environments with varying illumination, positioning, and complex backgrounds. AttentDifferNet achieves strong image-level performance in such scenarios but sacrifices spatial defect localization to optimize global detection via normalizing flows. This work investigates techniques to restore pixel-level localization to AttentDifferNet. Across all five InsPLAD classes, we evaluate Grad-CAM variants, Input Gradient, SENet attention extraction, and Conditional Normalizing Flows (CNF), selecting the localization head via faithfulness metrics (Sanity Checks and ROAD) and inference latency rather than visual inspection. The resulting dual-head model, AttentDifferNet2, keeps the highest mean image AUROC among the unsupervised methods compared (92.58%) while adding a CNF localization head that passes the Sanity Check on four of five classes and takes 75 ms per image, much faster than gradient- and attention-based alternatives. All choices made after training use a validation split, and results are reported on a separate hold-out split. With its settings selected on validation, the CNF head reaches 88.87% pixel AUROC, below RD++, Dinomaly, and PatchCore.

## Method

**Choosing the localization head.** Grad-CAM, Grad-CAM++, XGrad-CAM, Input Gradient, SE-Attention (channel-averaged activations of the last SENet layer) and the CNF head were compared by faithfulness and latency, not by visual inspection (averages over the five classes):

| Method | ROAD Δ (↑) | Sanity Check (↓) | Time per batch, s (↓) |
|---|---:|---:|---:|
| Grad-CAM | 0.2935 | 0.1817 | 7.3519 |
| Grad-CAM++ | fails | 0.6511 | 7.3541 |
| XGrad-CAM | 0.2920 | 0.1670 | 7.1973 |
| Input Gradient | fails | 0.6862 | 7.2144 |
| SE-Attention | 1.3377 | 0.1774 | 7.4883 |
| **CNF head** | **1.3647** | 0.3383 | **0.0755** |

The Sanity Check is the mean SSIM between the maps of the original model and of models with randomized weights. Values above 0.5 fail, and the ROAD score of a failing method is not counted. The CNF head matches SE-Attention in ROAD with nearly two orders of magnitude lower latency. It fails the Sanity Check only on glass-insulator (0.53), and passes on the other four classes (0.11 to 0.48).

**CNF head.** The frozen AttentDifferNet backbone feeds three feature levels (L1: 64 channels, L2: 192, L3: 256), resampled to a 96×96 grid. Each level has its own conditional flow with 8 affine coupling blocks, conditioned on a 64-D 2D sinusoidal positional encoding. The map is upsampled to 448×448 and smoothed with a Gaussian. Which levels enter the map, how they are combined and the amount of smoothing are inference choices, selected on validation.

- **Default settings:** sum of the negative log-likelihoods of L1+L2+L3, σ = 4 (the CFLOW-AD default).
- **Validation-selected settings (final configuration):** head trained with per-channel feature standardization; at inference, levels L1+L3 with the CFLOW-AD aggregation (per-level likelihoods normalized and summed) and σ = 8.

## 1. Environment

```bash
conda create -n attentdiffernet2 python=3.10
conda activate attentdiffernet2
pip install -r requirements.txt
```

For GPU, install `torch`/`torchvision` from the index that matches your CUDA version (see the comment in `requirements.txt`). The experiments of the paper were run on an NVIDIA RTX 3090.

## 2. Prepare the dataset

Download [InsPLAD](https://doi.org/10.1080/01431161.2023.2283900) and its segmentation masks (InsPLAD-seg), then arrange each class in the MVTec AD layout:

```
insplad-seg/
|-- glass-insulator/
|   |-- train/good/*.png
|   |-- test/good/*.png
|   |-- test/<defect>/*.png
|   |-- ground_truth/<defect>/*.png      (same name as the image; _mask/_gt suffixes accepted)
|-- lightning-rod-suspension/
|-- polymer-insulator-upper-shackle/
|-- vari-grip/
|-- yoke-suspension/
```

Set `dataset_path` in `config.py` to the `insplad-seg` folder or pass `--dataset`.

The training set has only normal images. The test set of each class is split into a validation split (40%) and a hold-out split (60%), stratified by defect type with seed 42. The splits are versioned in `experiments/splits/<class>.json`.

| Class | Train (normal) | Test | Hold-out (anomalous) |
|---|---:|---:|---:|
| glass-insulator | 1,104 | 679 | 408 (53) |
| lightning-rod-suspension | 462 | 163 | 98 (28) |
| polymer-insulator-upper-shackle | 935 | 317 | 190 (49) |
| vari-grip | 477 | 154 | 92 (24) |
| yoke-suspension | 4,834 | 1,253 | 752 (28) |

## 3. Reproduce the paper (`experiments/`)

Every number in the paper comes from this pipeline. Every choice made after training (epoch, decision threshold, inference settings) uses the validation split, and each method is evaluated once on the hold-out split.

AttentDifferNet2 is compared with PatchCore, Dinomaly, CFLOW-AD and EfficientAD (anomalib, default settings), RD++ (official code, `experiments/rdpp/`, MIT license) and a supervised YOLOv8s-seg reference, all at 448×448:

| Split | Source | Use |
|---|---|---|
| Train | `train/good` | training of every method |
| Validation | 40% of `test`, stratified by defect type | epoch, threshold and inference settings |
| Hold-out | remaining 60% of `test` | reported results, evaluated once |

Every method exports `scores.csv`, `maps.npy` (448×448) and the map of each feature level to `results/<method>/<class>/{val,holdout}/`, and `experiments/evaluate_maps.py` computes all metrics with `core/metrics.py` into `results/summary.csv`.

The script uses two Python environments: `.venv` (this repository's `requirements.txt`) for AttentDifferNet2, the splits and the evaluation, and `.venv-experiments` (`experiments/requirements.txt`) for anomalib, RD++ and YOLO, whose torch version differs. Set `REPO_PY` and `EXPERIMENTS_PY` to use other interpreters, for example the conda environment of step 1 (`REPO_PY=$(which python)`).

```bash
python -m venv .venv
.venv/bin/pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/pip install -r requirements.txt

python -m venv .venv-experiments
.venv-experiments/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
.venv-experiments/bin/pip install -r experiments/requirements.txt

DATASET=/abs/path/insplad-seg bash scripts/run_experiments.sh
DATASET=/abs/path/insplad-seg bash scripts/run_experiments.sh evaluate select_config
```

| Phase | Output |
|---|---|
| `materialize` | `data_splits/{val,holdout}/insplad-seg/<class>`: links to the train images and to the test images of each split |
| `adn2` | `adn2-<option>`: AttentDifferNet2 trained on the validation copy, with the CNF-head training options of `config.ADN2_TRAINING_OPTIONS` sharing one image head |
| `anomalib`, `rdpp` | `patchcore`, `dinomaly`, `cflow`, `efficient_ad`, `rdpp` with their default settings at 448×448 |
| `yolo` | `yolo`: YOLOv8s-seg trained on the normal images and the anomalous validation images |
| `postprocess`, `select` | `adn2-plain+best`: inference settings, test-time augmentation and padding chosen per class |
| `select_config` | `<method>+global`: one inference configuration per method for every class, chosen by the validation mean of Image AUROC, Pixel AUROC and AUPRO; `adn2+global` pools the CNF-head training options |
| `qualitative` | `results/qualitative`: maps of every method on hold-out images picked by fixed rules |

Each export of `anomalib` and `rdpp` also has `+flips` (four mirrored views) and `+reflect` (112-pixel reflect padding) variants; `adn2-plain` also exports `+hflip`, `+replicate` and their combinations, used by the per-class selection. CFLOW-AD and RD++ train with `--mvtec_budget`, which keeps the number of training images seen per class equal to that of their default schedule on an average MVTec AD class.

Training details: the image head is trained for 200 epochs per class and the CNF head for 40 epochs (evaluated every 5), both with Adam and a learning rate of 2×10⁻⁴. Every number corresponds to a single training run per class and method (seed 42).

## 4. Train, evaluate and infer on your own data

Everything is configured in `config.py`; command-line arguments override it for one run.

**Train** (image head, then CNF head):

```bash
python train.py                                   # all classes
python train.py --classes vari-grip               # one class, best_per_class recipe
python train.py --classes vari-grip --recipe general
python train.py --classes vari-grip --print_recipe
```

**Evaluate** (Image AUROC/AP, Pixel AUROC/AP, AUPRO):

```bash
python evaluate.py                                # most recent run in runs/
python evaluate.py --model_dir runs/<timestamp> --classes vari-grip
```

**Infer** on a folder of images (scores, `.npy` maps and overlays):

```bash
python infer.py --classes vari-grip --input <image folder> --model_dir runs/<timestamp>
```

**Detailed evaluation** (ROC/PR curves, F1/IoU/Dice, error rankings, latency): `avaliacao_completa_pixel_heads.ipynb`.

**Tests:**

```bash
python -m pytest tests
```

### CNF-head recipes in `config.py`

| Recipe | Head training | Inference |
|---|---|---|
| `best_per_class` (default) | training variant chosen per class (per-channel feature standardization and/or coupling clamp 1.9) | padding 112 plus the test-time augmentation, aggregation, levels, σ and image score chosen for the class |
| `general` | plain | reflect padding 112, 4-flip test-time augmentation, `per_level_std`, σ = 8; levels chosen per class |
| `baseline` | plain | no padding or test-time augmentation, plain sum of the levels (`raw`), all levels, σ = 4 (the default settings of the paper) |
| `adn2_<option>` | the options of `config.ADN2_TRAINING_OPTIONS`, 40 epochs | as `baseline`; used by the experiments |

When the dataset or class has no planned recipe, training falls back to `general` with all three levels and runs a quick level ablation at the end. The selected levels and the ablation table are stored in `pixel_head.pt`.

> **Note.** Unlike `experiments/`, the standalone `train.py` has only train and test splits, so it selects the image-head epoch by test Image AUROC and the CNF-head epoch by test Pixel AUROC. Numbers from `evaluate.py` are therefore optimistic. Use `scripts/run_experiments.sh` to reproduce the paper.

Trained weights are not released; `train.py` and `scripts/run_experiments.sh` reproduce them with the settings in `config.py`.

## Results

All values are percentages on the InsPLAD hold-out split.

### Anomaly detection (image AUROC, default settings)

| Class | Ours | PatchCore | Dinomaly | CFLOW-AD | RD++ | EfficientAD | YOLO (supervised) |
|---|---:|---:|---:|---:|---:|---:|---:|
| glass-insulator | 80.14 | 82.85 | 85.62 | 76.04 | **86.42** | 55.01 | 75.48 |
| lightning-rod-suspension | **92.09** | 81.17 | 90.05 | 83.78 | 91.53 | 68.42 | 100.00 |
| polymer-insulator-upper-shackle | **95.87** | 88.15 | 90.94 | 68.58 | 86.80 | 68.29 | 99.59 |
| vari-grip | **96.75** | 84.99 | 89.46 | 68.32 | 89.71 | 86.76 | 99.39 |
| yoke-suspension | **98.07** | 72.20 | 92.79 | 77.50 | 91.59 | 73.14 | 53.57 |
| **Mean** | **92.58** | 81.87 | 89.77 | 74.84 | 89.21 | 70.33 | 85.61 |
| Accuracy (validation threshold) | **87.91** | 77.70 | 82.92 | 63.17 | 82.13 | 63.55 | 92.16 |
| F1 (validation threshold) | **67.04** | 47.96 | 56.98 | 35.96 | 55.92 | 38.39 | 60.41 |
| F1-max | **70.75** | 52.13 | 63.57 | 46.52 | 62.36 | 43.17 | 71.43 |

Bold marks the best unsupervised value. The image score comes from the unchanged AttentDifferNet image head.

### Anomaly localization (pixel AUROC / AUPRO, default settings)

| Class | Ours | PatchCore | Dinomaly | CFLOW-AD | RD++ | EfficientAD | YOLO (supervised) |
|---|---:|---:|---:|---:|---:|---:|---:|
| glass-insulator | 86.94/55.95 | 94.12/86.31 | 94.93/88.05 | 95.01/85.92 | **96.06/90.60** | 68.54/22.28 | 81.05/29.92 |
| lightning-rod-suspension | 81.19/43.17 | 82.88/61.07 | 85.30/61.53 | 83.71/56.14 | **88.30/73.10** | 75.58/22.21 | 95.27/71.07 |
| polymer-insulator-upper-shackle | 86.35/66.23 | 91.26/75.58 | **93.03/77.81** | 88.00/74.54 | 88.41/75.16 | 76.17/36.70 | 93.54/69.37 |
| vari-grip | 89.18/69.17 | **90.49/70.65** | 88.12/63.53 | 87.09/67.58 | 87.35/69.09 | 73.63/16.58 | 90.54/55.59 |
| yoke-suspension | 89.13/71.21 | 87.64/69.37 | 94.80/82.56 | 85.42/70.55 | **97.69/93.81** | 86.99/50.68 | 51.63/1.28 |
| **Mean** | 86.56/61.14 | 89.28/72.59 | 91.23/74.69 | 87.85/70.95 | **91.56/80.35** | 76.18/29.69 | 82.41/45.44 |

### Validation-selected settings (five-class means)

Each method gets one inference configuration for all classes, chosen on the validation split. In parentheses: change from the default settings, in percentage points.

| Method | Image AUROC | Pixel AUROC | AUPRO |
|---|---:|---:|---:|
| AttentDifferNet2 | **92.58** (+0.0) | 88.87 (+2.3) | 70.32 (+9.2) |
| PatchCore | 84.11 (+2.2) | 89.31 (+0.0) | 72.62 (+0.0) |
| Dinomaly | 89.77 (+0.0) | 91.59 (+0.4) | 75.73 (+1.0) |
| CFLOW-AD | 84.37 (+9.5) | 88.56 (+0.7) | 71.95 (+1.0) |
| RD++ | 91.03 (+1.8) | **91.61** (+0.1) | **80.19** (−0.2) |
| EfficientAD | 71.74 (+1.4) | 78.60 (+2.4) | 36.92 (+7.2) |

### Ablation of AttentDifferNet2 (five-class means)

| Configuration | Image AUROC | Pixel AUROC | AUPRO |
|---|---:|---:|---:|
| Default settings | **92.58** | 86.56 | 61.14 |
| + selected inference settings | **92.58** | 88.29 | 67.93 |
| + selected head variant (final) | **92.58** | 88.87 | 70.32 |
| Per-class selection | 91.28 | **90.25** | **70.67** |
| Image score from the map | 73.81 | 88.87 | 70.32 |

- Selecting the inference settings on validation gives most of the AUPRO gain; selecting the head variant adds the rest.
- The maximum of the map cannot replace the image head as the image score.
- Image AUROC saturates quickly with the number of test rotations: with 8 rotations it drops by only 0.3 percentage points, while inference time falls from 695 to 105 ms per image.
- Test-time augmentation (four flips) and reflect padding raise the pixel AUROC and AUPRO of AttentDifferNet2 without changing its image AUROC, but lower the metrics of the baselines, so the shared selection leaves them out.

### Limitations

Every result comes from a single training run on a single dataset. Only AttentDifferNet2 and RD++ select their epoch on the validation split. The localization map of AttentDifferNet2 is broad and trails RD++ and Dinomaly, and the Sanity Check score of the CNF head on glass-insulator is borderline (0.53).

## Citation

```bibtex
@misc{cruz2026attentdiffernet2,
  title  = {AttentDifferNet2: Conditional Normalizing Flows for Defect Localization
            in In-the-Wild Anomaly Detection},
  author = {Cruz, Lucas Andrade and Falc{\~a}o, Mateus Souza},
  year   = {2026},
  note   = {SIBGRAPI 2026 submission}
}
```

## Acknowledgements

- A. L. B. Vieira e Silva, F. Simões, D. Kowerko, T. Schlosser, F. Battisti, V. Teichrieb. *Attention Modules Improve Image-Level Anomaly Detection for Industrial Inspection: A DifferNet Case Study.* WACV 2024 (AttentDifferNet).
- M. Rudolph, B. Wandt, B. Rosenhahn. *Same Same But DifferNet: Semi-Supervised Defect Detection with Normalizing Flows.* WACV 2021.
- D. Gudovskiy, S. Ishizaka, K. Kozuka. *CFLOW-AD: Real-Time Unsupervised Anomaly Detection with Localization via Conditional Normalizing Flows.* WACV 2022.
- A. L. B. Vieira e Silva et al. *InsPLAD: A Dataset and Benchmark for Power Line Asset Inspection in UAV Images.* International Journal of Remote Sensing, 2023.
- `core/freia_funcs.py` is derived from FrEIA (Framework for Easily Invertible Architectures).
- `experiments/rdpp/` is the official RD++ code (MIT license).
