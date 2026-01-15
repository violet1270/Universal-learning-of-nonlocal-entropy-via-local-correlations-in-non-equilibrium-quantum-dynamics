# Reproducibility Package for  
Universal Learning of Nonlocal Entropy via Local Correlations in Non-equilibrium Quantum Dynamics

## Overview

This repository provides the code and trained neural network models
required to reproduce the evaluation results reported in the manuscript.

The neural networks are used to predict nonlocal quantum mutual information
(ΔS) from low-order irreducible entropies obtained in a one-dimensional
disordered XXZ spin chain.  
All models are pre-trained. Re-training from scratch is **not required**
to reproduce the results.

---

### Environment

- Python: **3.12.7**
- Operating system: platform independent (tested on Windows and Linux)

### Python dependencies

All required packages are listed in `requirements.txt`:

```text
joblib==1.4.2
numpy==1.26.4
pandas==2.3.3
scikit_learn==1.6.1
torch==2.2.2
```

Install dependencies via:

```bash
pip install -r requirements.txt
```

### How to Reproduce Evaluation Results

Each trained model is evaluated on a corresponding test dataset.
The pre-trained models are stored in the `Model/` directory, and the evaluation datasets are in the `test_data/` directory.

To reproduce the reported results for a specific model, run:

```bash
python run.py --model_dir Model/J_1_n_2_N_10_W_1_t_200 --test_data test_data/Neel_dataset_N_10_W_1_t_1000000000_J_1_n_2_groups_100.csv
```
- You can switch to other models by changing the `--model_dir` argument to point to another folder in `Model/`.

- Similarly, you can evaluate on a different dataset by changing the `--test_data` argument to any CSV file in `test_data/`.

The script will automatically load the corresponding `model.pkl` and `scaler.save` files in the selected model directory.

### Output

Quantitative evaluation metrics (MSE, R²) are printed to standard output.

A CSV file containing model predictions is generated in the working directory:

```
test_YYYYMMDD_HHMMSS_<original_filename>.csv
```

### Notes on Training Data

The neural network models provided here were trained offline.

The training datasets and training scripts are not required to reproduce
the evaluation results presented in the manuscript.

Due to computational cost, full training data are not included, but can be
made available upon reasonable request.

### Code and Data Availability

All code and trained models required to reproduce the results are included
in this repository.
Evaluation datasets are provided in CSV format and are directly readable
by the supplied scripts.

### Contact

For questions regarding the code or data, please contact the corresponding
author of the manuscript.