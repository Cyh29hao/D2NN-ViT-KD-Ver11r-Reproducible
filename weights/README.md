# Weights Directory

This directory contains placeholders only. Pretrained weights and generated checkpoints are intentionally not committed.

## ViT-B/16 ImageNet Weight

Ver11r expects torchvision's ViT-B/16 weight at:

```text
weights/torch_cache/hub/checkpoints/vit_b_16-c867db91.pth
```

Prepare it with:

```bash
python prepare_assets.py
```

or download manually:

```bash
mkdir -p weights/torch_cache/hub/checkpoints
wget -O weights/torch_cache/hub/checkpoints/vit_b_16-c867db91.pth \
  https://download.pytorch.org/models/vit_b_16-c867db91.pth
```

The notebook sets:

```text
TORCH_HOME=./weights/torch_cache
```

so `vit_b_16(weights=ViT_B_16_Weights.DEFAULT)` uses this local cache path.

## Optional CIFAR Teacher

If you later train and intentionally publish a CIFAR-10 teacher checkpoint, place it outside the repository by default or distribute it through a release/LFS channel:

```text
weights/teacher/vit_teacher_gray_cifar10_best.pth
```

Enable teacher logits KD only when that teacher head is actually CIFAR-trained.
