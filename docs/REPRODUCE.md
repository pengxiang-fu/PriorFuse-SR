# 环境、配置与主要结果复现

以下命令均在仓库根目录运行。数据、缓存和权重不随代码分发。

## 1. 已检查的环境

| 组件 | 版本 |
|---|---|
| Python | 3.11.13 |
| PyTorch | 2.5.1+cu124 |
| CUDA runtime | 12.4 |
| NumPy | 2.0.1 |
| SciPy | 1.15.3 |
| NiBabel | 5.3.2 |
| scikit-image | 0.25.2 |
| Matplotlib | 3.10.3 |

安装命令见根目录 README。训练使用 CUDA GPU、FP32，不启用 AMP/TF32；系统驱动需兼容所安装的 PyTorch CUDA wheel。CUDA runtime 与驱动版本不是同一概念。

## 2. 数据准备

使用 492 名受试者的预处理 IXI T2 脑图，按采集站点分层，固定划分为 343/48/101 人。同一受试者所有切片处于同一子集。ID 清单在 `configs/subject_split.json`。

原输入文件名示例：`IXI019-Guys-0702.nii.gz`。原生体积为 240×240×144，多数间距为 0.9375×0.9375×1.25 mm，保留原网格和方向，不另做重采样或配准。上游脑图预处理不由本仓库生成；直接使用原始 IXI 下载文件不能保证得到同一输入和数值。

```bash
python scripts/prepare_ixi.py \
  --source /path/to/IXI/T2_brain \
  --cache /path/to/cache/ixi_t2_minmax \
  --manifest data/ixi_t2.json \
  --split-file configs/subject_split.json \
  --workers 8
```

生成的清单记录归一化、几何、有效切片及校验值；脚本拒绝覆盖已有清单。

预处理：按体积 min–max 归一化至 [0,1]，排除恒定切片。完整切片 FFT 后保留中央宽、高各为原来 1/s 的区域，其他系数置零；同尺寸 IFFT 后取幅值。LR 沿用 HR 的归一化尺度，不独立归一化，也不添加高斯模糊或噪声。最后才裁同步的 64×64 训练 patch，并同步翻转与旋转。

×2 和 ×4 分别保留 120×120 和 60×60 的中央频率区域，网络输入与输出保持 240×240 网格。

## 3. 模型与训练配置

| 配置 | 值 |
|---|---|
| 特征维度 / 码本 | 96 / 1024×96 |
| 编码器 / 解码器 | 4 / 2 个残差组，每组 6 个块 |
| 窗口 / 头数 / FFN expansion | 8×8 / 6 / 2 |
| beta | 0.25，损失项位置以实际实现为准 |
| Adam betas | (0.9, 0.99) |
| batch / patch / 随机种子 | 4 / 64×64 / 2026 |
| 初始学习率 / warmup | 2e-4 / 1000 步 |
| HR 预训练 | 100,000 步；50k、75k、90k 减半 |
| SR 训练 | 10,000 步；5k、7.5k、9k 减半 |

完整模型 `configs/priorfuse_sr.json`；第二阶段仅冻结码本，其余共享模块从 HR 阶段初始化，采用图像 L1。两个倍率单独训练 SR，可共享 HR 阶段权重。

## 4. 完整模型

```bash
python scripts/train.py \
  --config configs/priorfuse_sr.json --stage 1 \
  --run runs/hr_prior100k

for scale in 2 4; do
  python scripts/train.py \
    --config configs/priorfuse_sr.json --stage 2 --scale "$scale" \
    --init runs/hr_prior100k/last.pt --require-init-steps 100000 \
    --run "runs/x${scale}/priorfuse"
done
```

检查点记录源代码、数据清单、配置和初始化来源。`--steps` 只用于短诊断，不可替代主训练。当前清理后源码校验值已改变，旧检查点可直接推理，但训练入口会拒绝把旧源码下的优化器状态作为同一任务继续训练。

Slurm 可选：在根目录创建 `logs/`，用 `sbatch --partition=YOUR_PARTITION scripts/train.slurm ...` 提交。默认使用当前 Python，也可设置 `PRIORFUSE_PYTHON`。分区及资源由本集群实际情况指定。

## 5. 联合消融

```bash
for scale in 2 4; do
  python scripts/train.py \
    --config configs/ablation_no_prior.json --stage 2 --scale "$scale" \
    --scratch-no-guide --run "runs/x${scale}/ablation"
done
```

此版本从随机初始化训练，同时去掉检索先验输入与 HR 预训练。差值不能被解释成其中单一部分的独立贡献。

## 6. 基线

```bash
for scale in 2 4; do
  for method in vdsr swinir; do
    python scripts/train_baseline.py \
      --method "$method" --scale "$scale" --steps 10000 \
      --run "runs/x${scale}/${method}"
  done
done
```

VDSR、SwinIR 均随机初始化，使用相同划分、傅里叶退化、patch、增强、Adam/L1，训练 10,000 步。SwinIR 使用单通道、同网格 restoration head（upscale=1），采集退化仍为 ×2/×4。VDSR 保留原实验的 warmup 后恒定学习率；SwinIR 在 5k/7.5k/9k 减半。数值配置见 `configs/baseline_references.json`。

Bicubic 无需训练。`cpnet/bicubic.py` 从傅里叶退化得到原生 LR 栅格样本，再按一致采样位置双三次插值；不能直接把零填充 LR 当成 Bicubic 输出。

## 7. 验证、冻结与测试

固定验证在每人的有效切片序列中选取 25%、50%、75% 三个位置。基线训练会生成验证报告；其他方法使用以下命令补齐。先完成验证、固定权重，再测试。

```bash
for scale in 2 4; do
  for method in priorfuse ablation vdsr swinir bicubic; do
    dest="runs/x${scale}/${method}/validation_010000"
    if [ -f "$dest/report.json" ]; then continue; fi
    if [ "$method" = bicubic ]; then
      python scripts/validate.py --method bicubic --scale "$scale" --output "$dest"
    else
      python scripts/validate.py --method "$method" --scale "$scale" \
        --checkpoint "runs/x${scale}/${method}/last.pt" --output "$dest"
    fi
  done
done

python scripts/test_selected.py --phase prepare --output runs/test_results
python scripts/test_selected.py --phase evaluate --scale 2 --output runs/test_results
python scripts/test_selected.py --phase evaluate --scale 4 --output runs/test_results
python scripts/test_selected.py --phase table --output runs/test_results
```

`configs/selected_checkpoints.json` 默认匹配这些目录；使用其他路径时修改映射。准备阶段检查训练步数、倍率、数据清单、预训练来源，并冻结源码和权重校验值。测试前用固定验证受试者核对推理分数；测试时不训练、不重新选择权重、不做适配。

主测试为 101 人×每人 3 张，共 303 张。PSNR/SSIM 使用完整 FOV、动态范围 1，不裁边或截断预测；SSIM 使用 Gaussian sigma=1.5、population covariance。先对每人求平均，再跨人平均。输出有 `comparison_test.json/.csv/.md`、每切片和每受试者分数、预测数组。

如需另行评估 PriorFuse-SR 的全部有效切片：

```bash
python scripts/evaluate.py \
  --checkpoint runs/x4/priorfuse/last.pt --split test \
  --output runs/x4/priorfuse/full_test
```

这是与当前固定 303 张表格不同的评估，不可混写。重新训练可能受输入预处理、软件版本及 GPU 非确定性影响，不保证小数逐位一致。

## 8. 导出 NIfTI

```bash
python scripts/infer.py \
  --checkpoint runs/x4/priorfuse/last.pt \
  --hr-volume /path/to/preprocessed_T2.nii.gz \
  --output /path/to/synthetic_x4_SR.nii.gz
```

该模式先从 HR 合成退化再重建。已有 LR 使用 `--normalized-lr-volume`，输入需满足训练的归一化和同尺寸零填充网格要求。导出保留原 affine；网格尺寸不等于新增的真实采集分辨率。
