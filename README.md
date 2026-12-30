# D2NN ViT KD Ver11r Reproducible / Version 11r 可复现开源归档

<p align="center">
  <strong>Open-source reproducible archive for the verified Version 11r D2NN + ViT knowledge-distillation experiment.</strong><br />
  CIFAR-10 · optical D2NN student · ViT-B/16 feature teacher · grouped auxiliary-head distillation
</p>

<p align="center">
  <a href="#中文">中文</a>
  ·
  <a href="#english">English</a>
  ·
  <a href="https://github.com/Cyh29hao/D2NN-ViT-KD-Ver11r-Reproducible">Repository</a>
</p>

<p align="center">
  <img alt="Version" src="https://img.shields.io/badge/Version-Ver11r-47d6ff" />
  <img alt="Best verified line" src="https://img.shields.io/badge/Verified%20line-v11%20best%2067%25-2563eb" />
  <img alt="Stack" src="https://img.shields.io/badge/Stack-PyTorch%20%7C%20torchvision%20%7C%20Jupyter-0f172a" />
  <img alt="License" src="https://img.shields.io/badge/License-MIT-7c3aed" />
</p>

> Snapshot: 2026-07-05, UTC+8. This repository publishes the clean Ver11r reproducible package selected from `diffraction backbone / 第一阶段成果总结`. Large datasets, model weights, and generated checkpoints are intentionally not committed.

## Which repository should I use? / 仓库选择

- **Start here** for reproduction: source, documented asset preparation, smoke checks, and training procedure.
- [D2NN-ViT-KD-final](https://github.com/Cyh29hao/D2NN-ViT-KD-final) preserves the older full asset snapshot. It is not required for the normal setup below.
- [Early research practices](https://github.com/Cyh29hao/My-own-D2NN-Research-Practices) records the earlier ViT/D2NN and distillation experiments.

新读者优先使用本仓库，不需要下载早期大体积归档。历史约 67% 的结果属于 v11 验证记录；本仓库的 CPU 诊断不是该准确率的独立复现。

## Project Map

```mermaid
flowchart LR
    CIFAR["CIFAR-10<br/>gray dual-view"] --> Student["Optical D2NN student<br/>12 diffractive layers"]
    CIFAR --> Teacher["ViT-B/16 ImageNet teacher<br/>patch-token features"]
    Teacher --> Targets["fixed maps<br/>grouped maps"]
    Student --> Aux["training-only<br/>AuxGroupedHeadV11"]
    Targets --> Loss["map KD + grouped KD + CE"]
    Aux --> Loss
    Loss --> Stages["Stage A / B / C<br/>checkpoint + logs"]
```

## Quick Facts

| Item | Current state |
| --- | --- |
| Selected version | `Ver11r`, the clean reproducible release of the Version 11 auxiliary-head line |
| Evidence basis | Local version overview marks `ver11r_reproducible_clean_best67` as the publish/archive version of v11 best 67% |
| Main entry | `ver11r_easy_reproduce.ipynb` |
| Smoke checks | `run_smoke_test.py`, `run_teacher_distill_smoke.py` |
| Asset policy | CIFAR-10, MNIST examples, ViT weights, and `.pth` checkpoints are not committed |
| Prepared evidence | CPU 256-sample diagnostic logs/figures and smoke-test logs are included |
| License | MIT for repository code/docs; external datasets and pretrained weights keep their own terms |

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt

# Download CIFAR-10 and ViT-B/16 weights into the expected local paths.
python .\prepare_assets.py

# Fast chain test: teacher forward, student forward, losses, backward, checkpoint/log writing.
python .\run_smoke_test.py

# Optional branch test: tiny teacher training + distillation-loss positivity checks.
python .\run_teacher_distill_smoke.py
```

Linux / GPU server equivalent:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python prepare_assets.py
python run_smoke_test.py
python run_teacher_distill_smoke.py
```

For CUDA training, install the PyTorch wheel that matches the server CUDA runtime before installing the remaining packages. For example, on many CUDA 12.1 images:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy matplotlib tqdm ipykernel jupyter
```

## Required Assets

The repository is intentionally source-first. Prepare these assets locally:

```text
data/cifar10/cifar-10-batches-py/
  data_batch_1 ... data_batch_5
  test_batch
  batches.meta

weights/torch_cache/hub/checkpoints/
  vit_b_16-c867db91.pth
```

`prepare_assets.py` downloads both into these paths. If you cannot use the helper script:

```powershell
$env:KD_ALLOW_DATA_DOWNLOAD='1'
$env:KD_ALLOW_WEIGHT_DOWNLOAD='1'
python .\run_smoke_test.py
```

The notebook reads the same flags.

## Verification Evidence

This repository includes small, public-safe verification artifacts:

| Evidence | What it proves |
| --- | --- |
| `results_ver11r_smoke/logs/*.json` | 2-train / 2-test smoke executed Stage A/B for 1 epoch and wrote histories |
| `results_ver11r_teacher_distill_smoke/logs/*.json` | Teacher tiny-train branch and positive distillation/CE losses were checked |
| `CPU_DIAGNOSTIC_RESULT.md` | CPU-only 256/256 diagnostic run completed Stage A/B for 3 epochs |
| `results_ver11r_cpu_diagnostic_256_a3b3/logs/*.json` | Training accuracy/loss trends and Stage A/B summaries |
| `results_ver11r_cpu_diagnostic_256_a3b3/figures/*.png` | Public diagnostic history plots |

Checkpoints are excluded, but the diagnostic report records the original local checkpoint SHA256 values so the run can be audited if regenerated.

<a id="中文"></a>

<details open>
<summary><strong>中文说明</strong></summary>

## 为什么选这个版本

本地 `版本总览说明.txt` 中有两个关键结论：

- `ver11_kd_v11_auxhead_best67`：Version 11 auxiliary-head 路线的最佳验证主版本，最高准确率约 67%。
- `ver11r_reproducible_clean_best67`：基于 v11 fullyrun_67 结果整理出的可复现脚本版，是 v11 成果的归档发布版。

因此本仓库发布的是 `ver11r_easy_reproduce_package` 的开源整理版，而不是未跑完的 v12/v13/v16 分支，也不是含旧路径/旧 checkpoint 依赖的实验草稿。

## Version 11r 的方法结构

Ver11r 的核心是：

- 学生模型保持光学 D2NN 主链路：12 层 diffractive phase plate + free-space propagation + CMOS-style readout。
- 教师模型使用 torchvision ViT-B/16 的 ImageNet 权重，读取每层 patch tokens。
- 把 ViT patch tokens 压缩成两类空间监督：
  - fixed map target：每层 `1 x 14 x 14`。
  - grouped map target：按 hidden channels 分组，每层 `4 x 14 x 14`。
- 训练时临时加入 `AuxGroupedHeadV11`，从 student map 预测 grouped maps。
- aux head 只服务训练期蒸馏，不改变最终 optical student 的主推理链路。

## 运行层级

建议按这个顺序验证：

1. `python prepare_assets.py`
2. `python run_smoke_test.py`
3. `python run_teacher_distill_smoke.py`
4. 打开 `ver11r_easy_reproduce.ipynb`，先运行第 0 段自检。
5. 在 GPU 环境中按 `JUPYTERLAB_3090_RUN_GUIDE.md` 做短训练或完整 Stage A/B/C。

完整默认训练不是 CPU 任务。当前本机 CPU-only 诊断显示，完整全量 CIFAR-10 训练应放到 CUDA GPU 环境中运行。

## 仓库边界

本仓库不包含：

- CIFAR-10 原始数据 batch。
- MNIST 示例数据。
- torchvision ViT-B/16 `.pth` 权重。
- 任意训练 checkpoint。
- 本地 `.git/`、`__pycache__/` 或 notebook 临时输出。

这些文件要么体积较大，要么属于外部数据/权重，要么是可再生成产物。

## 主要文件

| Path | Purpose |
| --- | --- |
| `ver11r_easy_reproduce.ipynb` | 主 notebook，包含完整模型、loss、Stage A/B/C 训练逻辑 |
| `prepare_assets.py` | 下载 CIFAR-10 和 ViT-B/16 权重到预期路径 |
| `run_smoke_test.py` | 最小训练链路烟测 |
| `run_teacher_distill_smoke.py` | teacher tiny-train + 蒸馏 loss 专项烟测 |
| `JUPYTERLAB_3090_RUN_GUIDE.md` | 3090/JupyterLab 严格运行指南 |
| `REPORT.md` | 复现包结构和验证报告 |
| `VERSION.md` | 版本选择和版本边界 |
| `OPEN_SOURCE_BOUNDARY.md` | 开源内容边界和未提交文件说明 |

</details>

<a id="english"></a>

<details>
<summary><strong>English</strong></summary>

## Why This Version

The local version overview identifies Version 11 auxiliary-head KD as the best verified line at about 67% CIFAR-10 test accuracy. `ver11r_reproducible_clean_best67` is the clean reproducible release/archive of that line, so this repository publishes Ver11r instead of later unfinished branches.

## Method Summary

Ver11r keeps the optical D2NN student path intact while using a ViT-B/16 ImageNet teacher for feature-space supervision. ViT patch tokens are compressed into fixed maps and grouped maps. A training-only `AuxGroupedHeadV11` predicts grouped maps from student feature maps, adding richer supervision without changing the deployment-time student path.

## How To Run

1. Install dependencies from `requirements.txt`.
2. Run `python prepare_assets.py`.
3. Run `python run_smoke_test.py`.
4. Optionally run `python run_teacher_distill_smoke.py`.
5. Use `ver11r_easy_reproduce.ipynb` for full training.
6. Use `JUPYTERLAB_3090_RUN_GUIDE.md` for GPU/JupyterLab runs.

## Public Boundary

This repository excludes large datasets, pretrained weights, and generated checkpoints. The included logs and CPU diagnostic plots are small verification artifacts only.

## License

Repository code and documentation are released under the MIT License. CIFAR-10, MNIST, torchvision, PyTorch, and pretrained ViT weights are external assets governed by their own licenses and terms.

</details>
