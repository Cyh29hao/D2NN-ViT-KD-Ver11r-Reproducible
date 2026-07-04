from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CIFAR_ROOT = ROOT / "data" / "cifar10"
VIT_WEIGHT = ROOT / "weights" / "torch_cache" / "hub" / "checkpoints" / "vit_b_16-c867db91.pth"
VIT_URL = "https://download.pytorch.org/models/vit_b_16-c867db91.pth"


def prepare_cifar10(download: bool) -> None:
    target = CIFAR_ROOT / "cifar-10-batches-py"
    if (target / "data_batch_1").exists() and (target / "test_batch").exists():
        print(f"CIFAR-10 already present: {target}")
        return
    if not download:
        raise FileNotFoundError(
            f"CIFAR-10 not found at {target}. Re-run with --download-cifar or set KD_ALLOW_DATA_DOWNLOAD=1 in the notebook."
        )
    try:
        from torchvision import datasets
    except Exception as exc:  # pragma: no cover - dependency failure message
        raise RuntimeError("torchvision is required to download CIFAR-10. Install requirements.txt first.") from exc
    CIFAR_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"Downloading CIFAR-10 into {CIFAR_ROOT} ...")
    datasets.CIFAR10(root=str(CIFAR_ROOT), train=True, download=True)
    datasets.CIFAR10(root=str(CIFAR_ROOT), train=False, download=True)
    print(f"CIFAR-10 ready: {target}")


def prepare_vit_weight(download: bool) -> None:
    if VIT_WEIGHT.exists() and VIT_WEIGHT.stat().st_size > 300_000_000:
        print(f"ViT-B/16 weight already present: {VIT_WEIGHT}")
        return
    if VIT_WEIGHT.exists():
        print(f"Existing ViT weight is too small and will be replaced: {VIT_WEIGHT} ({VIT_WEIGHT.stat().st_size} bytes)")
    if not download:
        raise FileNotFoundError(
            f"ViT-B/16 weight not found at {VIT_WEIGHT}. Re-run with --download-vit or set KD_ALLOW_WEIGHT_DOWNLOAD=1 in the notebook."
        )
    VIT_WEIGHT.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading ViT-B/16 weight from {VIT_URL} ...")
    urllib.request.urlretrieve(VIT_URL, VIT_WEIGHT)
    if VIT_WEIGHT.stat().st_size <= 300_000_000:
        raise RuntimeError(f"Downloaded file looks too small: {VIT_WEIGHT} ({VIT_WEIGHT.stat().st_size} bytes)")
    print(f"ViT-B/16 weight ready: {VIT_WEIGHT}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare public external assets for Ver11r reproduction.")
    parser.add_argument("--no-download-cifar", action="store_true", help="Only check CIFAR-10; do not download it.")
    parser.add_argument("--no-download-vit", action="store_true", help="Only check ViT-B/16 weight; do not download it.")
    args = parser.parse_args()

    prepare_cifar10(download=not args.no_download_cifar)
    prepare_vit_weight(download=not args.no_download_vit)
    print("All required public assets are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
