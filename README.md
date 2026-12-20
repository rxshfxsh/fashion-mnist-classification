# Fashion MNIST Classification with Dense Neural Networks

A machine learning coursework project exploring image classification, model capacity, overfitting and regularisation on Fashion MNIST using TensorFlow/Keras.

The project compares a single-layer baseline with larger and regularised dense neural networks. Following the coursework constraints, it uses fully connected networks, allows Dropout and L2 regularisation, and excludes convolutional networks and early stopping.

[Open the notebook](fashion-mnist-classification.ipynb) to view the implementation, explanations, saved training curves and results.

## Dataset and Preprocessing

Fashion MNIST contains 70,000 grayscale clothing images across 10 classes. Each image is 28 × 28 pixels.

- Original training set: 60,000 images.
- Training/validation split: 54,000 training and 6,000 validation images, using a stratified split with random seed 42.
- Held-out test set: 10,000 images.
- Pixel values normalised to `[0, 1]`.
- Images flattened into 784-element vectors.
- Labels retained as integers for sparse categorical cross-entropy loss.

The dataset is downloaded through `tensorflow.keras.datasets.fashion_mnist.load_data()` on first use.

## Models

| Model | Architecture | Training |
| --- | --- | --- |
| A — Single Layer Perceptron | 784 inputs → 10 softmax outputs; no hidden layers | 50 epochs |
| B — Larger Dense Network | 784 → 256 ReLU → 128 ReLU → 10 softmax | 150 epochs |
| C — Regularised Dense Network | Same hidden-layer widths as B, with L2 regularisation of 0.001 on hidden layers and Dropout of 0.4 after each hidden layer | 150 epochs |

All three use Adam with a learning rate of 0.001, a batch size of 128 and sparse categorical cross-entropy. Validation data is supplied explicitly during training.

## Hyperparameter Search

A separate KerasTuner random search explores a one-hidden-layer network:

- Hidden units: 32–256, in steps of 32.
- Dropout: 0.0–0.5, in steps of 0.1.
- L2 regularisation on the output layer: 0, 0.0001 or 0.001.
- Search budget: 10 trials, with 10 epochs per trial.
- Objective: validation accuracy.

The saved search selected **160 units**, **0.3 Dropout** and **0.0001 L2**. This experiment is separate from Model C, whose architecture and regularisation settings are specified manually. The tuned model is evaluated on validation data but is not included in the final three-model test comparison.

## Saved Results

These values are taken from the notebook's saved outputs, not a new training run. Validation accuracy below is measured after training, rather than the highest value reached during training.

| Model | Final validation accuracy | Test accuracy |
| --- | ---: | ---: |
| A — Single Layer Perceptron | 86.63% | 84.38% |
| B — Larger Dense Network | 89.68% | **88.44%** |
| C — Regularised Dense Network | 87.55% | 85.90% |

Model B achieved the highest test accuracy, while also showing a final training–validation accuracy gap of about 9.44 percentage points. Model C achieved lower test accuracy in this run. Its training accuracy is measured with Dropout active, whereas validation accuracy is measured with Dropout disabled, so their gap needs careful interpretation.

The notebook includes sample images, class counts, loss and accuracy curves, a confusion matrix and a per-class classification report for Model B.

## Run Locally

Use a Python environment compatible with the TensorFlow version in `requirements.txt`.

From the project folder, create and activate a virtual environment on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate it with:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies and launch JupyterLab:

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open `fashion-mnist-classification.ipynb`, select the environment's Python kernel and run cells in order. The first cell also contains `%pip install keras-tuner`; this is retained from the submission and is redundant once the requirements are installed.

Internet access is needed for dependency installation and the initial dataset download. Training all models and running the search can take substantial time depending on hardware. The notebook uses `verbose=0` in training calls, so it may remain quiet while working.

To view saved results without training, open the notebook on GitHub or in JupyterLab without running its cells.

## Repository Contents

```text
fashion-mnist-classification.ipynb   Code, explanations and saved outputs
README.md                          Project overview and setup
requirements.txt                   Dependencies
.gitignore                         Excludes environments and generated tuner files
```

## Reproducibility and Notes

- The notebook was reconstructed from the coursework HTML export. Code, available outputs and charts were preserved; prose was converted back to Markdown. Original notebook metadata was unavailable.
- Core dependency versions in `requirements.txt` match those visible in the saved outputs. This is not a complete environment lockfile, and the reconstructed notebook has not been retrained or tested in a fresh environment.
- Python, NumPy and TensorFlow seeds are set to 42. Hardware, library behaviour and tuner randomness can still affect results; the tuner does not receive an explicit seed.
- Tuning writes to `tuning_dir/fashion_mnist_tuning`. The notebook sets `overwrite=True`, so rerunning the search replaces prior tuning results in that location.
- One narrative paragraph says Model A was not tested. The final code and saved results do evaluate it on the test set; the table above follows those outputs.

## Learning Focus

- Preparing image data for dense neural networks.
- Comparing model capacity and generalisation.
- Diagnosing overfitting with learning curves.
- Applying Dropout and L2 regularisation.
- Exploring hyperparameters with KerasTuner.
- Analysing class-specific errors with a confusion matrix and classification report.

## Acknowledgements

The coursework follows the Universal Workflow of Machine Learning discussed by François Chollet (2021). See the notebook's references section for the original sources and supporting documentation.
