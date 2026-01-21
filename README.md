# Analysis of PAC-Bayesian Generalization Bounds in Deep Learning

**Master's Thesis Project | TU Chemnitz**
*Author: Dardi Shehu*
*Supervisor: Prof. Dr. Imma Valentina Curato*

This repository contains the source code and experimental pipeline for my Master's Thesis: *"Analysis of PAC-Bayesian Generalization Bounds in Deep Learning"*.

The project implements a custom optimization pipeline using **Variational Inference** and **Pathwise Gradient Descent** to minimize PAC-Bayes generalization bounds for Stochastic Neural Networks (SNNs). It extends the foundational work of *Dziugaite & Roy (2017)* to modern architectures like **ResNets** and analyzes the limits of Gaussian posteriors in **CNNs**.

## 📂 Repository Structure

### `src/` (Source Code)
The core logic of the PAC-Bayes optimization pipeline.
* **`optimization.py`**: The heart of the project. Implements the **Pathwise Gradient Descent** algorithm, the **Variational Inference** loop, and the calculation of the final PAC-Bayes bound (Langford-Seeger & Maurer bounds).
* **`models.py`**: Defines the neural network architectures (`FullyConnectedNetwork`, `LeNet5`, `ResNet`) and manages their stochastic posterior parameters (means and variances).
* **`data.py`**: Handles data loading and preprocessing for MNIST (binary classification setup) and CIFAR-10.
* **`network.py`**: Abstract base class defining the interface for forward passes and KL-divergence calculations.
* **`run_experiment.py`**: The main entry point for running experiments via command-line arguments (CLI).
* **`utils.py`**: Helper functions for object serialization (saving/loading models and results).

### `notebook_interfaces/` (Experiments & Analysis)
Interactive notebooks for running and visualizing experiments.
* **`Experiments.ipynb`**: A Jupyter interface to configure and trigger the full training pipeline (SGD initialization $\rightarrow$ PAC-Bayes Optimization $\rightarrow$ Bound Evaluation). Includes GPU detection and hyperparameter setup.
* **`AnalyzeResults.ipynb`**: Scans the results directory to parse JSON logs and generate visualization plots (e.g., optimization history, bound convergence, depth vs. width analysis).

## 🚀 Key Features
* **PAC-Bayes Optimization**: Directly minimizes the generalization bound using reparameterized gradient descent.
* **Supported Architectures**:
    * Fully Connected Networks (FCNs)
    * Convolutional Neural Networks (LeNet-5 style)
    * Deep ResNets (scaled up to 100 layers)
* **Bound Implementations**: Includes both **Langford-Seeger** and **Maurer** bound calculations.
* **GPU Accelerated**: Built on **TensorFlow** with custom training loops optimized for CUDA.

## 🛠️ Requirements
* Python 3.8+
* TensorFlow (GPU support recommended)
* NumPy, Pandas, Matplotlib
* JupyterLab (for notebooks)

## 🏃 Usage

### 1. Run via CLI
You can run a specific experiment directly from the terminal using `run_experiment.py`:

```bash
python src/run_experiment.py --dataset mnist --model fcn --sgd_epochs 20 --pac_bayes_epochs 50000 --output_file results/my_experiment.json
