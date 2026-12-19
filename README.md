# TimeGAN for Financial Time Series

This repository contains a PyTorch implementation of **TimeGAN** for synthetic financial time series generation. The project also includes a GARCH(1,1) baseline model and an evaluation pipeline for comparing generated and real financial data.

## Original TimeGAN

This project is based on the original TimeGAN paper:

> Yoon, J., Jarrett, D., & van der Schaar, M. (2019). *Time-series Generative Adversarial Networks*. Advances in Neural Information Processing Systems (NeurIPS).

Paper:
https://papers.nips.cc/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html

Official TensorFlow implementation:
https://github.com/jsyoon0823/TimeGAN

This repository contains an independent PyTorch implementation together with modifications designed for financial time series generation.

---

## Installation

Clone the repository

```bash
git clone <repository_url>
cd <repository_name>
```

### Create a Conda environment (optional but recommended)

```bash
conda create -n timegan python=3.12
conda activate timegan
```

Install the required packages

```bash
pip install -r requirements.txt
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

---

## Running the project

### Run the best configurations of each model

```bash
python -m scripts.main
```

### Train the original TimeGAN

```bash
python -m scripts.original_timegan --distribution normal --seq_len 24
```

Available distributions:

- `uniform`
- `normal`
- `student_t`

Available sequence lengths:

- `24`
- `128`

Example:

```bash
python -m scripts.original_timegan --distribution student_t --seq_len 128
```

---

### Train the modified TimeGAN+

```bash
python -m scripts.timegan_plus --distribution normal
```

Available distributions:

- `uniform`
- `normal`
- `student_t`

---

### Generate data using GARCH

```bash
python -m scripts.garch --distribution student_t
```

Available distributions:

- `normal`
- `student_t`

---

## Output

Generated datasets, trained models, evaluation results and visualizations are automatically saved into their corresponding directories:

- `generated_data/`
- `saved_models/`
- `evaluation/`
- `outputs/`

---

## Reproducibility

All experiments use a fixed random seed to ensure reproducible results whenever deterministic algorithms are available.

---

## Requirements

Python 3.10+ is recommended.

Install all dependencies using

```bash
pip install -r requirements.txt
```