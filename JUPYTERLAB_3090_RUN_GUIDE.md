# 3090 JupyterLab 从零跑 Ver11r 保姆级操作指南

本指南面向刚申请下来的线上 GPU 环境，例如 RTX 3090 24GB。目标是让你机械照做，从打开 JupyterLab 到跑出 smoke、teacher/distill 检查、短训练结果，以及最终全量训练产物。

> 重要说明：3090 可以跑这套代码，但完整默认训练不是 30 分钟任务。先做 smoke 和短训练，确认环境没问题后，再决定是否跑完整 Stage A/B/C。

## 目录

- [1. 你最终要得到什么](#1-你最终要得到什么)
- [2. 代码创作思路](#2-代码创作思路)
- [3. Notebook 代码块作用速查](#3-notebook-代码块作用速查)
- [4. GPU 云环境选择建议](#4-gpu-云环境选择建议)
- [5. 第一次进入 JupyterLab 后做什么](#5-第一次进入-jupyterlab-后做什么)
- [6. 克隆仓库与拉取大文件](#6-克隆仓库与拉取大文件)
- [7. 创建 Python 环境](#7-创建-python-环境)
- [8. 检查 CUDA、数据、ViT 权重](#8-检查-cuda数据vit-权重)
- [9. 第一关：普通 smoke](#9-第一关普通-smoke)
- [10. 第二关：teacher/distill smoke](#10-第二关teacherdistill-smoke)
- [11. 第三关：短训练结果](#11-第三关短训练结果)
- [12. 第四关：JupyterLab 里跑完整 notebook](#12-第四关jupyterlab-里跑完整-notebook)
- [13. 完整训练的时间估计](#13-完整训练的时间估计)
- [14. 输出文件怎么看](#14-输出文件怎么看)
- [15. 常见问题排查](#15-常见问题排查)
- [16. 后续维护规则](#16-后续维护规则)

## 1. 你最终要得到什么

跑完后至少应该得到这些文件：

```text
results_ver11r/
  checkpoints/
    version11_stage_a_auxhead_best.pth
    version11_stage_b_auxhead_best.pth
    version11_stage_c_auxhead_best.pth
  logs/
    version11_stage_a_auxhead_history.json
    version11_stage_b_auxhead_history.json
    version11_stage_c_auxhead_history.json
  figures/
    version11_stage_a_history.png
    version11_stage_b_history.png
    version11_stage_c_history.png
    version11_stage_a_alignment.png
    version11_stage_b_alignment.png
    version11_stage_c_alignment.png
```

如果你用 `jupyter nbconvert` 跑，还会得到一个带运行输出的 notebook，例如：

```text
ver11r_full_executed.ipynb
```

## 2. 代码创作思路

Ver11r 的核心思想是：

1. 让 student 保持光学 D2NN 主链路，不为了训练方便改部署结构。
2. 使用 ViT-B/16 作为 teacher，读取每层 patch tokens。
3. 把 ViT patch tokens 压成两类空间监督：
   - fixed map target：每层一张 `1 x 14 x 14` map。
   - grouped map target：把 hidden channels 分成 4 组，每层得到 `4 x 14 x 14` grouped maps。
4. student 主干每层产生 `pooled_map`。
5. 训练时临时加一个 `AuxGroupedHeadV11`，从 student map 预测 grouped maps。
6. aux head 只用于训练蒸馏，不改变最终部署主推理链路。

一句话：Ver11r 是 `ImageNet ViT feature teacher + optical student + training-only grouped aux head KD`。

## 3. Notebook 代码块作用速查

主入口：

```text
ver11r_easy_reproduce.ipynb
```

代码块作用：

| 代码块 | 作用 | 正常现象 |
|---|---|---|
| Cell 2 | requirements、路径、数据、ViT 权重、CUDA 自检 | 打印 `DEVICE=cuda`、数据目录、权重路径 |
| Cell 4 | 构建 CIFAR-10 灰度双视角数据 | 打印 train/test size 和 batch 数 |
| Cell 6 | 定义 ViT teacher 和 token-to-map builder | 打印 teacher builder OK |
| Cell 8 | 定义 optical student、CMOS readout、aux grouped head | 打印 student OK |
| Cell 10 | 定义 teacher target builder 和 teacher 加载/训练工具 | 打印 target builder OK |
| Cell 12 | 定义 loss、checkpoint、history plot、alignment plot | 打印 losses/checkpoint OK |
| Cell 14 | 定义 Stage A/B/C 共用训练循环 | 打印 joint training loop OK |
| Cell 16 | Stage A 配置 | 打印 `RUN_STAGE_A` 和 epoch 数 |
| Cell 17 | Stage A 执行 | 打印每个 epoch 的 train/test acc/loss |
| Cell 19 | Stage B 配置 | 打印 `RUN_STAGE_B` 和 epoch 数 |
| Cell 20 | Stage B 执行 | 保存 Stage B checkpoint/log |
| Cell 22 | Stage C 配置 | 打印 `RUN_STAGE_C` 和 epoch 数 |
| Cell 23 | Stage C 执行 | 保存 Stage C checkpoint/log |

## 4. GPU 云环境选择建议

建议参数：

```text
GPU: RTX 3090 24GB 或更高
系统: Ubuntu 20.04 / 22.04
Python: 3.10 或 3.11
CUDA: 11.8 / 12.1 / 12.4 均可，关键是 PyTorch CUDA 版要匹配
磁盘: 至少 20GB，建议 50GB
内存: 至少 32GB
```

预计时间：

| 步骤 | 3090 预计耗时 | 成功效果 |
|---|---:|---|
| 克隆仓库和准备外部资产 | 5 到 30 分钟，取决于网络 | CIFAR-10 与 ViT 权重存在 |
| 安装环境 | 5 到 20 分钟 | `torch.cuda.is_available() == True` |
| 普通 smoke | 1 到 5 分钟 | `SMOKE PASSED` |
| teacher/distill smoke | 2 到 8 分钟 | `TEACHER/DISTILL SMOKE PASSED` |
| 1024/1024 短训练 | 15 到 60 分钟 | 有 checkpoint/log/figures |
| 全量默认训练 | 数小时到十几小时以上 | 完整 Stage A/B/C 结果 |

这些时间与平台 CPU、磁盘、CUDA、PyTorch 版本、batch size 有关。第一次 full run 前一定先跑 smoke。

## 5. 第一次进入 JupyterLab 后做什么

打开 JupyterLab 后，先点左上角 `Terminal`，所有命令都在 terminal 里执行。

先确认机器：

```bash
nvidia-smi
python --version
pwd
```

你应该看到类似：

```text
NVIDIA GeForce RTX 3090
Python 3.10.x 或 3.11.x
```

如果 `nvidia-smi` 报 command not found，说明这个环境没有正确挂 GPU，先别继续。

## 6. 克隆仓库与准备外部资产

进入工作目录：

```bash
cd /workspace
```

克隆仓库：

```bash
git clone https://github.com/Cyh29hao/D2NN-ViT-KD-Ver11r-Reproducible.git
cd D2NN-ViT-KD-Ver11r-Reproducible
```

安装 Python 依赖后，用仓库里的资产准备脚本下载 CIFAR-10 与 torchvision ViT-B/16 权重：

```bash
python -m pip install -r requirements.txt
python prepare_assets.py
```

检查 ViT 权重：

```bash
ls -lh weights/torch_cache/hub/checkpoints/
```

应该看到：

```text
vit_b_16-c867db91.pth
```

大小应该约 330MB。该 `.pth` 不提交进 GitHub 仓库，需要由 `prepare_assets.py` 或手动下载生成。

## 7. 创建 Python 环境

推荐用虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

安装 CUDA 版 PyTorch。以下以 CUDA 12.1 为例：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

安装其余依赖：

```bash
pip install numpy matplotlib tqdm ipykernel jupyterlab
```

注册 Jupyter kernel：

```bash
python -m ipykernel install --user --name d2nn-vit-kd --display-name "D2NN ViT KD"
```

预计耗时：5 到 20 分钟。

## 8. 检查 CUDA、数据、ViT 权重

在仓库根目录执行：

```bash
python - <<'PY'
import torch
from pathlib import Path

print("torch =", torch.__version__)
print("cuda available =", torch.cuda.is_available())
print("gpu =", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")

checks = [
    Path("data/cifar10/cifar-10-batches-py/data_batch_1"),
    Path("data/cifar10/cifar-10-batches-py/test_batch"),
    Path("weights/torch_cache/hub/checkpoints/vit_b_16-c867db91.pth"),
    Path("ver11r_easy_reproduce.ipynb"),
]
for p in checks:
    print(p, "OK" if p.exists() else "MISSING")
PY
```

正常效果：

```text
cuda available = True
gpu = NVIDIA GeForce RTX 3090
data_batch_1 OK
test_batch OK
vit_b_16-c867db91.pth OK
ver11r_easy_reproduce.ipynb OK
```

如果 `cuda available = False`，说明 PyTorch 装成 CPU 版，重新安装 CUDA 版 PyTorch。

## 9. 第一关：普通 smoke

运行：

```bash
python run_smoke_test.py
```

预计耗时：1 到 5 分钟。

成功效果：

```text
SMOKE PASSED
results_ver11r_smoke/checkpoints/version11_stage_a_auxhead_best.pth
results_ver11r_smoke/checkpoints/version11_stage_b_auxhead_best.pth
results_ver11r_smoke/logs/version11_stage_a_auxhead_history.json
results_ver11r_smoke/logs/version11_stage_b_auxhead_history.json
```

这个 smoke 只用 2 张训练样本和 2 张测试样本，不看 accuracy，只看代码链路是否跑通。

## 10. 第二关：teacher/distill smoke

运行：

```bash
python run_teacher_distill_smoke.py
```

预计耗时：2 到 8 分钟。

成功效果：

```text
TEACHER TRAIN CHECK PASSED
DISTILLATION CHECK PASSED
TEACHER/DISTILL SMOKE PASSED
```

它会验证：

- ViT teacher 训练分支能跑。
- teacher checkpoint 能保存。
- Stage A checkpoint 能保存。
- `fixed_map_loss > 0`
- `grouped_map_loss > 0`

如果这里通过，说明 teacher 和蒸馏项不是空跑。

## 11. 第三关：短训练结果

先跑一个 1024/1024 短训练，不要一上来全量。

在 terminal 执行：

```bash
export KD_BATCH_SIZE=64
export KD_NUM_WORKERS=2
export KD_SMOKE_TRAIN_SUBSET=1024
export KD_SMOKE_TEST_SUBSET=1024
export KD_STAGE_A_EPOCHS=3
export KD_STAGE_B_EPOCHS=3
export KD_RUN_STAGE_C=0
export KD_STAGE_C_EPOCHS=0
export KD_AUTO_PLOT_HISTORY=1
export KD_AUTO_VISUALIZE_TARGETS=0
export KD_AUTO_SAVE_PLOTS=1
export KD_OUT_DIR=results_ver11r_gpu_diagnostic_1024_a3b3
```

然后用 nbconvert 执行 notebook，生成带输出的结果 notebook：

```bash
jupyter nbconvert --execute \
  --to notebook \
  --ExecutePreprocessor.timeout=-1 \
  --output ver11r_gpu_diagnostic_1024_a3b3_executed.ipynb \
  ver11r_easy_reproduce.ipynb
```

预计耗时：15 到 60 分钟。3090 通常应该比 CPU 快很多，但第一次仍以实际日志为准。

成功后看：

```bash
ls -R results_ver11r_gpu_diagnostic_1024_a3b3
```

应该有：

```text
checkpoints/
logs/
figures/
```

查看结果：

```bash
cat results_ver11r_gpu_diagnostic_1024_a3b3/logs/version11_stage_a_auxhead_history.json
cat results_ver11r_gpu_diagnostic_1024_a3b3/logs/version11_stage_b_auxhead_history.json
```

## 12. 第四关：JupyterLab 里跑完整 notebook

短训练没问题后，清掉小样本环境变量：

```bash
unset KD_SMOKE_TRAIN_SUBSET
unset KD_SMOKE_TEST_SUBSET
unset KD_STAGE_A_EPOCHS
unset KD_STAGE_B_EPOCHS
unset KD_RUN_STAGE_C
unset KD_STAGE_C_EPOCHS
unset KD_OUT_DIR
```

设置完整输出目录：

```bash
export KD_OUT_DIR=results_ver11r_full_3090
export KD_BATCH_SIZE=64
export KD_NUM_WORKERS=2
export KD_ALLOW_TEACHER_TRAIN_IF_MISSING=0
export KD_USE_TEACHER_LOGIT_KD=0
```

打开 notebook：

```bash
jupyter lab
```

在 JupyterLab 中：

1. 打开 `ver11r_easy_reproduce.ipynb`。
2. 右上角 kernel 选择 `D2NN ViT KD`。
3. 点 `Kernel -> Restart Kernel and Run All Cells`。
4. 先看 Cell 2 是否显示 `DEVICE = cuda`。
5. 继续观察 Stage A / Stage B / Stage C 日志。

如果想用命令行直接跑完整 notebook：

```bash
jupyter nbconvert --execute \
  --to notebook \
  --ExecutePreprocessor.timeout=-1 \
  --output ver11r_full_3090_executed.ipynb \
  ver11r_easy_reproduce.ipynb
```

## 13. 完整训练的时间估计

当前默认：

```text
Stage A: 15 epochs
Stage B: 100 epochs
Stage C: 3 epochs
```

3090 上建议先根据第一个 epoch 的日志估算。

估算方法：

1. 看 Stage A epoch 1 的 `epoch_time`。
2. 乘以 15，得到 Stage A 时间。
3. 看 Stage B epoch 1 的 `epoch_time`。
4. 乘以 100，得到 Stage B 时间。
5. 加上 Stage C 约 3 个 epoch。

如果 Stage B 单 epoch 超过 10 分钟，默认 100 epochs 就是 16 小时以上，建议挂夜间任务或先减少 `KD_STAGE_B_EPOCHS` 做中间结果。

## 14. 输出文件怎么看

训练曲线：

```text
results_ver11r_full_3090/figures/version11_stage_a_history.png
results_ver11r_full_3090/figures/version11_stage_b_history.png
results_ver11r_full_3090/figures/version11_stage_c_history.png
```

alignment 图：

```text
results_ver11r_full_3090/figures/version11_stage_a_alignment.png
results_ver11r_full_3090/figures/version11_stage_b_alignment.png
results_ver11r_full_3090/figures/version11_stage_c_alignment.png
```

日志：

```text
results_ver11r_full_3090/logs/version11_stage_a_auxhead_history.json
results_ver11r_full_3090/logs/version11_stage_b_auxhead_history.json
results_ver11r_full_3090/logs/version11_stage_c_auxhead_history.json
```

checkpoint：

```text
results_ver11r_full_3090/checkpoints/version11_stage_a_auxhead_best.pth
results_ver11r_full_3090/checkpoints/version11_stage_b_auxhead_best.pth
results_ver11r_full_3090/checkpoints/version11_stage_c_auxhead_best.pth
```

主要看：

- `best_test_acc`
- `last_train_acc`
- `fixed_map_loss`
- `grouped_map_loss`
- `ce_loss`
- 曲线是否明显异常震荡
- checkpoint 是否非空

## 15. 常见问题排查

### 15.1 `torch.cuda.is_available() = False`

原因：

- 没开 GPU runtime。
- PyTorch 装成 CPU 版。
- CUDA 版本和 PyTorch wheel 不匹配。

处理：

```bash
nvidia-smi
pip uninstall -y torch torchvision torchaudio
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python - <<'PY'
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
PY
```

### 15.2 ViT 权重缺失

报错通常会提示：

```text
vit_b_16-c867db91.pth missing
```

先检查：

```bash
ls -lh weights/torch_cache/hub/checkpoints/
```

如果文件只有几 KB：

```bash
rm -f weights/torch_cache/hub/checkpoints/vit_b_16-c867db91.pth
python prepare_assets.py --no-download-cifar
```

也可以手动下载：

```bash
mkdir -p weights/torch_cache/hub/checkpoints
wget -O weights/torch_cache/hub/checkpoints/vit_b_16-c867db91.pth \
  https://download.pytorch.org/models/vit_b_16-c867db91.pth
```

### 15.3 CIFAR-10 缺失

检查：

```bash
ls data/cifar10/cifar-10-batches-py/
```

应该看到：

```text
data_batch_1
data_batch_2
data_batch_3
data_batch_4
data_batch_5
test_batch
batches.meta
```

如果缺失，优先运行：

```bash
python prepare_assets.py --no-download-vit
```

也可以在 notebook 运行前设置 `KD_ALLOW_DATA_DOWNLOAD=1`，让 torchvision 在运行时下载 CIFAR-10。

### 15.4 DataLoader 卡住

先把 worker 设为 0：

```bash
export KD_NUM_WORKERS=0
```

然后重跑 smoke。

### 15.5 显存 OOM

降低 batch size：

```bash
export KD_BATCH_SIZE=32
```

还不够：

```bash
export KD_BATCH_SIZE=16
```

然后重启 kernel，从 Cell 2 重新跑。

### 15.6 改了环境变量但 notebook 不生效

环境变量只在 Cell 2 执行时读取。

处理：

1. `Kernel -> Restart Kernel`
2. 重新设置环境变量
3. 从 Cell 2 开始 Run All

### 15.7 smoke accuracy 是 0

这是正常的。smoke 只有 2 张测试样本，accuracy 没统计意义。

判断 smoke 是否成功只看：

```text
SMOKE PASSED
TEACHER/DISTILL SMOKE PASSED
checkpoint/log 是否生成
fixed_map_loss 和 grouped_map_loss 是否为正
```

### 15.8 看到 `Teacher 0/782`

默认 clean 路线不应该现场训练 CIFAR teacher。

确认：

```bash
export KD_ALLOW_TEACHER_TRAIN_IF_MISSING=0
export KD_USE_TEACHER_LOGIT_KD=0
```

如果你故意想验证 teacher 训练分支，运行：

```bash
python run_teacher_distill_smoke.py
```

### 15.9 没有生成 checkpoint

检查输出目录：

```bash
echo $KD_OUT_DIR
find ${KD_OUT_DIR:-results_ver11r} -maxdepth 3 -type f
```

如果 `KD_OUT_DIR` 指到了别的地方，就去那个目录找。

## 16. 后续维护规则

建议：

1. 不要把 `results_ver11r*/` 训练输出直接提交到 GitHub，除非是特意整理过的结果。
2. 不要把大于 100MB 的 `.pth`、数据集或临时 checkpoint 直接提交到源码仓库；如需公开二进制检查点，应单独走 GitHub Release 或有明确说明的 LFS 发布通道。
3. 改 notebook 后先跑：

```bash
python run_smoke_test.py
python run_teacher_distill_smoke.py
```

4. 如果改了运行方式，同步更新：

```text
README.md
REPORT.md
JUPYTERLAB_3090_RUN_GUIDE.md
```

5. 重要结果另写 Markdown 摘要，不要只依赖 notebook 输出。

维护 checklist：

```text
[ ] notebook JSON 可打开
[ ] smoke passed
[ ] teacher/distill smoke passed
[ ] CUDA 检查写清楚
[ ] 数据位置写清楚
[ ] ViT 权重位置写清楚
[ ] 输出目录写清楚
[ ] README 链接有效
```
