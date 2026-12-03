# CSA: Convolutional-Spiking Neural Network with Self-Attention for Skin Lesion Classification

Research implementation for five-grade image-level atopic dermatitis severity classification (IGA 0–4).

## Setup
Python 3.10 or 3.11 is recommended. Install matching PyTorch/torchvision builds for your CUDA environment, then `pip install -r requirements.txt`. Exact historical versions of snnTorch, timm and other dependencies have not yet been verified. The original research used CUDA GPUs.

## Data
Supply your own authorized clinical images in ImageFolder format: `train/0/` through `train/4/`, and similarly `validation/` and `test/`. No clinical images or model weights are distributed here. Any clinical data access is subject to the relevant institutional and ethical approvals; availability is not guaranteed.

## Training and evaluation
```bash
python train.py --train-dir data/train --selection-dir data/validation --output outputs/csa
python evaluate.py --test-dir data/test --checkpoint outputs/csa/checkpoint.pth
```
Use a patient-disjoint validation/test split where possible. The original paper's image-level protocol used the test set for checkpoint selection, with later epochs winning ties. To reproduce that historical selection procedure only, point `--selection-dir` to the original test split; this is not an independent evaluation. The separate-validation experiments in the revision used different selection rules/schedulers and are not fully reproduced by this release draft.

## Implementation
The model retains the supplied CSA architecture: custom ResNet-18-style stem and residual stages, LIF neurons, channel/spatial attention and modulated deformable convolution. Defaults: 30 steps, beta 0.5, threshold 1, subtract reset, fast sigmoid slope 25. Active training transforms include geometric RandAugment(3,2), horizontal/vertical flips and rotation. The original seed was set only for PyTorch after initialization; exact repeatability is not guaranteed.

## Scope and changes
This is a cleaned release draft derived from the supplied `cla(2).py`, not a verified reproduction of all paper experiments. The model keeps registered unused layers for checkpoint compatibility; accumulator allocation is device/shape independent; Softmax channel axis and LIF reset defaults are explicit. Training/evaluation are refactored to avoid saving patient images; evaluation adds image-level metrics and Wilson CI (does not account for patient clustering). The supplied corruption code was inspected; an optional evaluation adapter is provided below. Comparison architectures, original computational profiling scripts and exact additional-validation scripts are not included. Visualization code is not included. No numerical results are claimed from running this draft.

## Optional corruption evaluation

The original `corrupt.py` uses application probabilities, not severity values. Its functions in `imagenetC.py` default to severity 1. For example, probability 0.5 means a 50% chance of applying the selected corruption to an image, not a severity of 0.5. The saved original training script defines a corruption transform but does not attach it to the evaluation loader; its exact historical evaluation settings have not been verified.

For local use, place your authorized research copy of `imagenetC.py` beside `evaluate.py` (excluded from Git by `.gitignore`), install the optional dependencies using `pip install -r requirements-corruption.txt`, and install the system ImageMagick/MagickWand library. The following new evaluation command applies one selected corruption only during evaluation:

## ImageNet-C Corruptions

The visual corruption experiments are based on the ImageNet-C corruption functions developed by Hendrycks and Dietterich (ICLR 2019).

The original implementation is available at:

https://github.com/hendrycks/robustness

The corruption functions used in this study were adapted to accommodate an input image resolution of 100 × 100 pixels. The third-party source code is not redistributed in this repository.

Users who wish to conduct visual corruption experiments should obtain the original implementation and adapt the corruption functions to the input resolution and interface used in this repository.


```bash
python evaluate.py --test-dir data/test --checkpoint outputs/csa/checkpoint.pth --corruption gaussian_noise --probability 0.5 --severity 1
```

Supported names: `gaussian_noise`, `shot_noise`, `impulse_noise`, `speckle_noise`, `gaussian_blur`, `glass_blur`, `defocus_blur`, `zoom_blur`, `motion_blur`. The adapter logs the realized corrupted-image count, requested settings and classification metrics. The optional local backend is not bundled; its dependency compatibility and historical numerical results have not been validated. No new corruption experiments are claimed.

## Attribution
The supplied code cites the gradual warmup scheduler (https://github.com/ildoonet/pytorch-gradual-warmup-lr), UDA RandAugment (https://github.com/google-research/uda), and TensorFlow TPU EfficientNet autoaugment (https://github.com/tensorflow/tpu). See THIRD_PARTY.md and the included upstream license texts. Confirm third-party provenance and author/institution release permission before public redistribution. No new license is assigned to the CSA implementation in this draft.
