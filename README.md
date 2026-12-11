# PriorFuse-SR

本项目为**《医学人工智能作业》**，用于脑 MRI 超分辨率的课程实验。

**Learning and Fusing High-Resolution Priors for Brain MRI Super-Resolution**

两阶段脑 MRI 超分辨率：先通过 HR 重建学习离散码本，再冻结码本，将检索先验与连续 LR 特征融合。支持 ×2、×4，包含 Bicubic、VDSR、SwinIR 和同时去掉引导与 HR 预训练的消融版本。

## 运行环境

已检查：Python 3.11.13、PyTorch 2.5.1+cu124、CUDA runtime 12.4；其余依赖固定在 `requirements.txt`。

```bash
git clone https://github.com/pengxiang-fu/PriorFuse-SR.git
cd PriorFuse-SR
conda create -n priorfuse-sr python=3.11 pip -y
conda activate priorfuse-sr
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

训练及完整尺寸推理使用 CUDA GPU；单元测试可在 CPU 运行。数据和训练权重未包含在代码仓库中。

## 数据与主要配置

- 492 人的预处理 IXI T2 脑图队列，训练/验证/测试分别为 343/48/101 人；固定 ID 见 `configs/subject_split.json`。
- 保留原生网格，按体积 min–max 归一化。完整切片中央 k-space 截断后取逆变换幅值，再裁 64×64 训练 patch。
- 特征维度 96、码本 1024×96、窗口 8×8、6 个注意力头；编码器 4 组、解码器 2 组，每组 6 个块。
- Adam，batch size 4，初始学习率 2e-4；HR 预训练 100,000 步，每个倍率 SR 训练 10,000 步。
- 完整模型 `configs/priorfuse_sr.json`；联合消融 `configs/ablation_no_prior.json`。

×2/×4 指傅里叶带宽退化倍率，网络输入输出保持相同网格。当前队列已由上游做过脑图预处理，该过程不由本仓库生成；不能将 IXI 原始下载文件直接视为同一输入。

**完整环境、逐步训练、基线、消融及测试命令见 [docs/REPRODUCE.md](docs/REPRODUCE.md)。**

## 主要结果

独立测试集 101 人，每人预先固定三张切片，共 303 张；先按受试者内平均，再跨受试者平均。属于固定切片抽样测试，不是全体积评价。

| 方法 | ×2 PSNR (dB) | ×2 SSIM | ×4 PSNR (dB) | ×4 SSIM |
|---|---:|---:|---:|---:|
| Bicubic | 36.16 | 0.9353 | 30.15 | 0.8078 |
| VDSR | 41.47 | 0.9885 | 33.25 | 0.9406 |
| SwinIR | 41.69 | 0.9882 | 33.44 | 0.9475 |
| 去掉引导与 HR 预训练 | 42.11 | 0.9898 | 33.74 | 0.9517 |
| **PriorFuse-SR** | **42.73** | **0.9908** | **34.07** | **0.9546** |

完整模型额外使用 HR 预训练，总训练量不等于基线；联合消融不能单独区分引导与预训练的贡献。评价口径见 [docs/RESULTS.md](docs/RESULTS.md)。

## 代码入口

```text
cpnet/                   模型、数据、基线和检查点工具
configs/                 模型配置、基线配置、受试者划分
scripts/prepare_ixi.py    数据归一化、缓存和清单
scripts/train.py          HR 预训练及 SR 训练
scripts/train_baseline.py VDSR / SwinIR 训练（×2、×4）
scripts/validate.py       固定切片验证
scripts/test_selected.py  五种方法统一独立测试
scripts/evaluate.py       PriorFuse-SR 全部有效切片评估
scripts/infer.py          NIfTI 推理与导出
tests/                   退化、架构、梯度和训练检查
third_party/SwinIR/      固定版本源码及原许可证
```

Python 包名 `cpnet` 和原模型类名保留，以兼容现有检查点。当前代码已移除早期探索结构及其运行入口。第三方来源见 [THIRD_PARTY.md](THIRD_PARTY.md)。
