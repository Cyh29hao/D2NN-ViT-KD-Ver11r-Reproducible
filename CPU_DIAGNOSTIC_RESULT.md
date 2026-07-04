# Ver11r CPU 小样本诊断训练结果

## 目的

这不是最终科研结果，也不是 67% 复现结果。它是在当前本机 CPU-only 条件下，为了确认代码能够在 30 分钟内真实训练出一套结果而做的小样本诊断训练。

## 当前环境

- Python: 3.12.6
- torch: 2.10.0+cpu
- torchvision: 0.25.0+cpu
- device: CPU
- teacher: torchvision ViT-B/16
- teacher hidden dim: 768
- teacher transformer blocks: 12

## 运行配置

```text
KD_BATCH_SIZE=64
KD_NUM_WORKERS=0
KD_SMOKE_TRAIN_SUBSET=256
KD_SMOKE_TEST_SUBSET=256
KD_STAGE_A_EPOCHS=3
KD_STAGE_B_EPOCHS=3
KD_RUN_STAGE_C=0
KD_AUTO_PLOT_HISTORY=1
KD_AUTO_VISUALIZE_TARGETS=0
KD_AUTO_SAVE_PLOTS=1
KD_OUT_DIR=results_ver11r_cpu_diagnostic_256_a3b3
```

运行总耗时约 792.9 秒，约 13 分 13 秒。

## 结果文件

```text
results_ver11r_cpu_diagnostic_256_a3b3/
  checkpoints/
    version11_stage_a_auxhead_best.pth
    version11_stage_b_auxhead_best.pth
  logs/
    version11_stage_a_auxhead_history.json
    version11_stage_b_auxhead_history.json
  figures/
    version11_stage_a_history.png
    version11_stage_b_history.png
```

checkpoint SHA256:

```text
version11_stage_a_auxhead_best.pth
EB2757546BC430724591E0EF6248D1BEC883E82758D9405F60ADDB0D223E6A5A

version11_stage_b_auxhead_best.pth
E3CE87B3FD32F0886EA38D7D6C1993FD2DCF85A6926250F0D17D270FF1D28DBA
```

## Stage A 结果

```text
stage_name: StageA-GroupedWarmup
epochs: 3
trainable_from_layer: 1
best_test_acc: 18.75%
best_epoch: 2
last_train_acc: 30.08%
last_test_acc: 12.50%
last_train_loss: 0.453518
```

逐 epoch:

```text
epoch 1: train_acc=12.89%, test_acc=10.16%, train_loss=0.507165, fixed=0.072272, grouped=0.256139, ce=2.293447
epoch 2: train_acc=24.61%, test_acc=18.75%, train_loss=0.477054, fixed=0.072205, grouped=0.243808, ce=2.115851
epoch 3: train_acc=30.08%, test_acc=12.50%, train_loss=0.453518, fixed=0.072193, grouped=0.232063, ce=1.997977
```

解读：

- 训练准确率从 12.89% 上升到 30.08%。
- CE loss 从 2.293447 降到 1.997977。
- grouped map loss 从 0.256139 降到 0.232063。
- 说明 student 的主分类头和 grouped 蒸馏接口都发生了有效更新。

## Stage B 结果

```text
stage_name: StageB-GroupedMain
epochs: 3
trainable_from_layer: 10
best_test_acc: 11.72%
best_epoch: 3
last_train_acc: 35.55%
last_test_acc: 11.72%
last_train_loss: 0.430705
```

逐 epoch:

```text
epoch 1: train_acc=31.64%, test_acc=11.33%, train_loss=0.440619, fixed=0.089348, grouped=0.051195, ce=1.918502
epoch 2: train_acc=35.16%, test_acc=11.33%, train_loss=0.434739, fixed=0.089373, grouped=0.050888, ce=1.890392
epoch 3: train_acc=35.55%, test_acc=11.72%, train_loss=0.430705, fixed=0.089276, grouped=0.050581, ce=1.871595
```

解读：

- Stage B 继续让训练准确率从 31.64% 上升到 35.55%。
- CE loss 从 1.918502 降到 1.871595。
- grouped map loss 从 0.051195 降到 0.050581。
- 说明 Stage B 的后层微调和 aux grouped KD 仍在正常工作。

## 30 分钟可行性判断

当前 CPU-only 条件下，完整默认训练不适合本机长跑。

实测一个 64-sample batch 的 Stage A 约 26 到 30 秒。全量 CIFAR-10 在 `batch_size=64` 下每个 epoch 约 782 个 batch，因此粗略估计：

```text
完整 Stage A 单 epoch: 约 5.7 到 6.5 小时
默认 Stage A 15 epochs: 约 85 小时以上
默认 Stage B 100 epochs: 数百小时级
```

所以：

- 30 分钟内可以跑小样本诊断结果。
- 30 分钟内不可能在当前 CPU-only 环境跑出有意义的全量 CIFAR-10 最终结果。
- 正式结果应在 CUDA GPU 云环境跑。

## 结论

这次 CPU 小样本训练证明：

1. notebook 配置可以一遍跑通。
2. ViT-B/16 teacher 的 hidden dim 为 768，block 数为 12。
3. Stage A/B 都能真实训练、评估、保存 checkpoint 和 history。
4. fixed map loss、grouped map loss、CE loss 都为正，并且主要训练指标在小样本上有下降或提升趋势。
5. 当前本机只适合验证代码和小样本诊断，不适合跑完整科研结果。
