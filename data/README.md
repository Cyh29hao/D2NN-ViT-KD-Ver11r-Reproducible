# Data Directory

This directory contains placeholders and source notes only. Dataset binaries are intentionally not committed.

## CIFAR-10

Ver11r uses CIFAR-10 in this expected layout:

```text
data/cifar10/cifar-10-batches-py/
```

Prepare it with:

```bash
python prepare_assets.py
```

or allow the notebook/script path to download it:

```bash
KD_ALLOW_DATA_DOWNLOAD=1 python run_smoke_test.py
```

## MNIST

`data/MNIST/raw/` is kept only as a placeholder for related D2NN experiments. The Ver11r notebook in this repository does not read MNIST.
