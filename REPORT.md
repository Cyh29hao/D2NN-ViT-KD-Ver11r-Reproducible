# Ver11r 易复现包报告

## 1. 制作目标

本次整理的目标是把 Ver11r 做成一个独立、易读、低隐含依赖的 notebook 复现包：

- 仍然保留 `.ipynb` 作为主入口。
- 所有路径都改为相对本文件夹。
- 在 notebook 前部集中标出 Python 包、运行配置、数据位置、权重位置和输出位置。
- 代码 cell 增加注释，让后续读者能知道每一段为什么存在、该不该改。
- 数据、权重和 checkpoint 从源码仓库中剥离，用 `prepare_assets.py` 和运行说明显式准备，避免把第三方数据或大文件混进开源仓库。

## 2. 文件结构

```text
ver11r_easy_reproduce_package/
  README.md
  REPORT.md
  CPU_DIAGNOSTIC_RESULT.md
  JUPYTERLAB_3090_RUN_GUIDE.md
  requirements.txt
  run_smoke_test.py
  run_teacher_distill_smoke.py
  ver11r_easy_reproduce.ipynb
  data/
    README.md
    cifar10/
      CIFAR10_SOURCE_README.md
      .gitkeep
    MNIST/
      raw/
        .gitkeep
  weights/
    README.md
    torch_cache/
      hub/
        checkpoints/
          .gitkeep
  results_ver11r_*/logs/
  results_ver11r_cpu_diagnostic_256_a3b3/figures/
```

## 3. 主 notebook 说明

`ver11r_easy_reproduce.ipynb` 是唯一必须运行的代码入口。它包含：

- requirements / path / data / weight 自检。
- CIFAR-10 灰度双视角数据构建。
- ViT-B/16 teacher target 构建。
- D2NN student backbone、CMOS readout、轻量分类头、训练期 aux grouped head。
- fixed map loss、grouped map loss、CE / 可选 logit KD。
- Stage A / Stage B / Stage C 三段训练。
- checkpoint、日志和图像保存。

## 4. 运行方式

进入本目录后安装依赖：

```powershell
python -m pip install -r requirements.txt
```

准备外部资产：

```powershell
python .\prepare_assets.py
```

打开 notebook：

```text
ver11r_easy_reproduce.ipynb
```

推荐先做烟测：

```powershell
$env:KD_STAGE_A_EPOCHS='1'
$env:KD_STAGE_B_EPOCHS='1'
$env:KD_RUN_STAGE_C='0'
$env:KD_STAGE_C_EPOCHS='0'
```

或者直接运行随包脚本：

```powershell
python .\run_smoke_test.py
```

本机已用该脚本完成 smoke：2 张训练样本、2 张测试样本，Stage A/B 各 1 个 epoch，Stage C 跳过；验证通过 teacher forward、student forward、loss、backward、eval、checkpoint 保存和 history JSON 保存。

另有一个专项 smoke：

```powershell
python .\run_teacher_distill_smoke.py
```

本机已用该脚本完成 teacher/distill smoke：强制 `KD_ALLOW_TEACHER_TRAIN_IF_MISSING=1`，ViT-B/16 teacher 从 ImageNet 权重 tiny train 1 个 epoch，并验证 teacher checkpoint、teacher history、Stage A checkpoint、Stage A history 均生成；同时检查 `fixed_map_loss` 和 `grouped_map_loss` 为正，确认蒸馏项确实进入训练目标。

烟测通过后，清除环境变量并完整运行。

## 5. 输出文件

完整运行后主要看：

- `results_ver11r/checkpoints/version11_stage_a_auxhead_best.pth`
- `results_ver11r/checkpoints/version11_stage_b_auxhead_best.pth`
- `results_ver11r/checkpoints/version11_stage_c_auxhead_best.pth`
- `results_ver11r/logs/version11_stage_a_auxhead_history.json`
- `results_ver11r/logs/version11_stage_b_auxhead_history.json`
- `results_ver11r/logs/version11_stage_c_auxhead_history.json`
- `results_ver11r/figures/version11_stage_*_history.png`
- `results_ver11r/figures/version11_stage_*_alignment.png`

当前本机 CPU-only 条件下另有一套小样本诊断训练结果：

- `CPU_DIAGNOSTIC_RESULT.md`
- `results_ver11r_cpu_diagnostic_256_a3b3/logs/`
- `results_ver11r_cpu_diagnostic_256_a3b3/figures/`

诊断 checkpoint 体积较大，未纳入公开源码仓库；CPU 诊断报告保留了生成该 checkpoint 时记录的 SHA256，方便追溯。

## 6. README 摘要

`README.md` 用类似课程大作业提交包的方式写了：

- Quick run
- 主要文件
- 复现实验
- 当前结论

读者只看 README 就能知道先打开哪个文件、依赖怎么装、输出在哪里。

## 7. 注意事项

- Ver11r 主实验使用 CIFAR-10，不使用 MNIST；公开仓库只保留 MNIST 示例目录占位，不提交 MNIST 原始 `.gz`。
- 默认不训练 CIFAR teacher，因此不会卡在 `Teacher 0/782`。
- 默认不启用 teacher logits KD，因为 ImageNet ViT 的 head 没有经过 CIFAR-10 专训。
- ViT-B/16 权重很大，公开仓库只保留 `weights/torch_cache` 占位；运行前用 `prepare_assets.py` 下载。
- 若要严格复刻旧 checkpoint 分支，需要另行补入旧 teacher / student checkpoint；当前包的目标是 clean/no-old-path 复现。
