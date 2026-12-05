# Fashion-MNIST robustness and data augmentation

STAT 363 project. This study compares Gaussian noise, rotation, and combined training augmentation for a convolutional classifier. It measures changes in overall accuracy and macro-F1, then examines which classes gain or lose recall under the same evaluation inputs.

## Run the study

From this directory, create a Python 3.12 environment and install the pinned dependencies.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open [fashion_mnist_robustness_study.ipynb](fashion_mnist_robustness_study.ipynb) in a Jupyter-compatible editor, select the environment above as its kernel, and run all cells from the repository root. To run from a terminal in the same environment, use the following command.

```sh
jupyter execute --timeout=900 --output=reproduced_study fashion_mnist_robustness_study.ipynb
```

The notebook downloads the official Fashion-MNIST archives to `data/FashionMNIST/` and verifies their published checksums. The recorded training run used Apple MPS, and the frozen-model analysis uses CPU inference. The training code selects CUDA, MPS, or CPU based on availability. Training results can vary slightly across devices. [Fashion-MNIST dataset and checksums](https://github.com/zalandoresearch/fashion-mnist#get-the-data)

## Experiment and model selection

The official training split is stratified into 50,000 training and 10,000 validation images. The primary comparison uses one CNN architecture, a budget of **six epochs** per model, and four training schemes. Each model retains the epoch with the highest clean validation accuracy.

- The baseline trains on clean images.
- Noise, rotation, and joint augmentation each perturb about half of the training images per pass.
- Validation uses paired clean, Gaussian-noise, rotation, and joint inputs. The noise standard deviation is 0.10 on the 0–1 pixel scale, and rotation is sampled uniformly from −15° to +15°. Milder training trials use a noise standard deviation of 0.05 or a rotation limit of ±10° where applicable.

Among the three main augmentation strategies, the selected model has the highest mean macro-F1 across the three perturbations subject to at most a one-percentage-point drop in clean validation accuracy. The recorded choice is combined augmentation. The notebook checks the original split and the recorded file hashes before loading the frozen baseline and combined weights. The two frozen models are evaluated on the 10,000 official test images under the same perturbation strengths with a separate fixed seed. [Selection manifest](frozen/selection.json)

## Recorded official test results

| Input condition | Baseline accuracy | Combined accuracy | Change |
| --- | ---: | ---: | ---: |
| Clean | 88.32% | 87.11% | −1.21 pp |
| Gaussian noise | 82.78% | 86.14% | +3.36 pp |
| Rotation | 83.58% | 85.42% | +1.84 pp |
| Rotation plus noise | 74.32% | 84.19% | +9.87 pp |

Under joint perturbation, combined augmentation reduced the number of other items predicted as Shirt, alongside a decline in Shirt recall. The paired predictions and error summaries support this class-level analysis. [Official test metrics](reference_results/official_test/official_test_metrics.csv) · [Validation error analysis](reference_results/error_analysis/) · [Paired examples](reference_results/figures/paired_validation_examples.png)

## Repository contents

| Item | Purpose |
| --- | --- |
| [fashion_mnist_robustness_study.ipynb](fashion_mnist_robustness_study.ipynb) | End-to-end training, validation, model selection, error analysis, and official test. |
| [fashion_mnist_common.py](fashion_mnist_common.py) | Dataset loading, CNN construction, image perturbations, and metric computation. |
| [fashion_mnist_figures.py](fashion_mnist_figures.py) | Figure generation for the notebook and presentation. |
| [requirements.txt](requirements.txt) | Pinned Python dependencies. |
| [frozen/](frozen/) | The two selected checkpoints, split indices, and selection manifest. |
| [reference_results/](reference_results/) | Recorded validation and official test tables, error analysis, and selected figures. |

Running the notebook writes fresh training histories and comparisons under `results/combined_notebook/validation/`, evaluation tables and per-image predictions under `results/combined_notebook/final_evaluation/`, and all figures under `results/combined_notebook/figures/`.
