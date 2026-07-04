# Open-Source Boundary / 开源边界

This repository is a public, source-first release of the Ver11r D2NN + ViT KD reproducible package.

## Included

- Main notebook: `ver11r_easy_reproduce.ipynb`.
- Reproduction scripts: `run_smoke_test.py`, `run_teacher_distill_smoke.py`, `prepare_assets.py`.
- Documentation: `README.md`, `REPORT.md`, `VERSION.md`, `JUPYTERLAB_3090_RUN_GUIDE.md`, `CPU_DIAGNOSTIC_RESULT.md`.
- Small verification artifacts:
  - smoke-test JSON logs,
  - teacher/distillation smoke JSON logs,
  - CPU 256/256 diagnostic logs and history plots.
- Asset placeholder directories and source notes under `data/` and `weights/`.

## Excluded

- `data/cifar10/cifar-10-batches-py/*`
- `data/MNIST/raw/*.gz`
- `weights/**/*.pth`
- `results_*/checkpoints/*.pth`
- `__pycache__/`
- local `.git/` history from the source folder
- notebook execution outputs and local absolute paths

## Why These Files Are Excluded

- CIFAR-10 and MNIST are external datasets and should be downloaded by users from their original/public sources.
- ViT-B/16 pretrained weights are external model weights distributed through torchvision/PyTorch infrastructure.
- Checkpoints are generated artifacts and can be large; they should be regenerated or distributed through a release/LFS channel only when intentionally publishing a binary checkpoint release.
- Local absolute paths and cache files are not reproducible public information.

## Reproducibility Contract

The committed repository should be enough to:

1. install dependencies,
2. download required public assets,
3. run smoke tests,
4. run the full notebook in a GPU environment,
5. regenerate checkpoints/logs/figures.

It does not claim to reproduce the full 67% result on CPU or without the documented full-training schedule.
