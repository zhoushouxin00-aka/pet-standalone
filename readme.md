# PET 原子间势训练与推理

本仓库使用公开发布的 [Metatrain PET v2026.4.1](https://github.com/metatensor/metatrain/tree/v2026.4.1) 从 OMat24 晶体数据训练原子间势。流程包含数据准备、两阶段训练、验证集选点、checkpoint 导出、测试集误差统计、单点预测和晶体弛豫。交付模型由接收方使用此仓库的配方训练得到。

## 1. 安装环境

在克隆或解包后的仓库根目录运行下面的命令。需要 Linux x86_64、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和首次安装时访问 PyPI 与 PyTorch 下载站的网络。uv 按 `uv.lock` 安装 Python 3.12 对应的锁定依赖，并创建 `.venv/`。如果系统没有 Python 3.12，uv 会尝试下载它。

```bash
# CPU
uv sync --locked --extra cpu

# NVIDIA GPU，CUDA 12.8 版 PyTorch
uv sync --locked --extra cu128
```

选择一条命令即可。CUDA 环境需要支持 CUDA 12.8 的 NVIDIA 驱动。训练、评估及推理均可在同一套 CUDA 环境下执行。下文用 `uv run --no-sync` 执行已安装环境中的命令。

## 2. 数据准备

从 Meta 的 [OMat24 数据卡](https://huggingface.co/datasets/facebook/OMAT24#1m-subsplit) 下载官方 **1M Subsplit**。本仓库使用该划分中的 **1,009,850** 个训练结构、**107,732** 个验证结构和 **53,727** 个测试结构。下载约 2.12 GiB，解压后约 3.20 GiB。分片清单、校验和与 CC BY 4.0 归属见 [数据说明](data/omat24-1pct/README.md)。

在新克隆的仓库根目录运行下面的命令。解包后的交付目录若已包含 `data/omat24-1pct/raw/`，可以直接运行校验。

```bash
curl --fail --location --retry 3 --continue-at - \
  --output omat24_1M_251210.tar.gz \
  https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/251210/omat24_1M_251210.tar.gz
mkdir -p data/omat24-1pct/raw
tar -xzf omat24_1M_251210.tar.gz -C data/omat24-1pct/raw
```

解压后应出现 `data/omat24-1pct/raw/{train,val,test}/`。每个划分包含 11 个子数据集目录，每个目录内有 ASE LMDB 和 `metadata.npz`。先校验原始分片，再准备短跑或完整训练数据。

```bash
# 核对原始分片
(cd data/omat24-1pct && sha256sum -c SHA256SUMS)

# 用 44 个训练、11 个验证、11 个测试结构验证运行链路
uv run --no-sync python scripts/prepare_data.py --profile smoke

# 转换所有原始分片，供完整训练和评估使用
uv run --no-sync python scripts/prepare_data.py --profile full
```

转换得到 Metatrain 的 MemmapDataset，放在 `data/prepared/<profile>/{train,val,test}/`。完整转换结果约 676 MiB。输入使用 Å、eV、eV/Å 和 eV/Å³。转换保持总能量、原子力方向和应力符号，将 ASE 的六分量应力展开为对称矩阵，并以 FP32 存储几何和标签。每个原始划分单独转换。训练和选点使用 train 和 val，test 用于最终误差统计。

`smoke` 额外生成一个来自测试集的无标签晶体 `data/prepared/smoke/input.extxyz`，用于验证推理入口。已存在的输出目录会被保留。如需另存一份，给数据准备脚本传入 `--output-dir`，并在训练时通过 `--data-dir` 指定同一目录。

## 3. 两阶段训练

```bash
# CPU 短跑
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --no-sync python scripts/train.py \
  --profile smoke --device cpu --run-dir runs/smoke

# 完整数据，单张 NVIDIA GPU
uv run --no-sync python scripts/train.py \
  --profile full --device cuda --run-dir runs/pet-full
```

| 阶段 | 训练目标 | 验证选点 |
| --- | --- | --- |
| `direct` | 从随机权重训练总能量、直接预测的力和直接预测的应力 | 验证集 MAE 乘积最小 |
| `conservative` | 载入上一阶段最佳模型，重建优化器并降低学习率。监督能量、能量对坐标和应变的导数，以及低权重的直接力和应力辅助损失 | 验证集加权损失最小 |

完整数据起始配方为 20 轮直接训练和 10 轮保守微调。批量大小、模型超参数和第一阶段学习率在 [pet.yaml](configs/pet.yaml)，微调轮数、学习率及损失权重在 [conservative.yaml](configs/conservative.yaml)。显存不足时可减小 `architecture.training.batch_size`。短跑通过 [smoke.yaml](configs/smoke.yaml) 缩小模型，两阶段各运行一轮。

每次训练使用一个新的 `--run-dir`。各阶段目录中的 `options.yaml` 保存展开后的本次输入。Metatrain 在 `outputs/<日期>/<时间>/` 保存训练日志、周期 checkpoint 和 `options_restart.yaml`。各阶段的 `model.ckpt` 可用于恢复训练或再次导出，`model.pt` 是根据验证集选点导出的模型。

### 恢复同一阶段

在原阶段目录执行下列命令，将示例路径替换为日志中记录的本次运行路径。保守微调中断时，使用保守阶段自己的周期 checkpoint。导出和部署使用保守阶段的模型。

```bash
# 从仓库根目录激活已安装环境
source .venv/bin/activate
cd runs/pet-full/conservative
stage_output=outputs/YYYY-MM-DD/HH-MM-SS
mtt train "$stage_output/options_restart.yaml" \
  --restart "$stage_output/model_0.ckpt" -o model.pt
```

如需单独重新导出已有 checkpoint，可在仓库根目录执行如下命令。

```bash
uv run --no-sync mtt export runs/pet-full/conservative/model.ckpt \
  -o runs/pet-full/conservative/exported.pt
```

## 4. 测试集评估

训练完成后，用 `evaluate.yaml` 在独立 test 划分评估最终模型。命令在终端输出能量、力和应变梯度对应的 MAE 与 RMSE，并将逐结构预测写入当前目录。完整测试集可以在 `runs/pet-full` 下运行，并传入 `--output test-predictions/`，通过结尾的斜杠选择流式写出的 memmap 格式。两个阶段的验证指标可在各自 `train.log` 查看。[Metatrain 评估选项](https://docs.metatensor.org/metatrain/latest/getting-started/eval_yaml_config.html)

```bash
(
  cd runs/smoke
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --no-sync mtt eval \
    conservative/model.pt evaluate.yaml \
    --batch-size 2 --no-warm-up --output test-predictions.extxyz
)
```

Metatrain 会对总能量和相关应变梯度做每原子归一化。若需要以 eV/Å³ 查看某个晶体的物理应力，使用下面的单点推理命令。

## 5. 单点推理和弛豫

推理接受 ASE 支持的结构文件。下面对内置短跑晶体预测总能量、原子力和应力，再从相同结构出发运行 FIRE 弛豫。导出模型内部使用能量导数产生保守力和应力。

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --no-sync python scripts/predict.py \
  --model runs/smoke/conservative/model.pt \
  --input data/prepared/smoke/input.extxyz \
  --output runs/smoke/predicted.extxyz --device cpu --stress

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --no-sync python scripts/relax.py \
  --model runs/smoke/conservative/model.pt \
  --input data/prepared/smoke/input.extxyz \
  --output runs/smoke/relaxed.extxyz --device cpu --relax-cell --steps 2
```

可以把输入换成自己的 extended XYZ、CIF 或 POSCAR。若 ASE 无法根据文件名识别格式，可显式传 `--input-format`。预测默认输出能量和力，对全周期晶体可加 `--stress`。弛豫默认固定晶胞，仅更新原子坐标，加 `--relax-cell` 后同时更新全周期晶胞。默认停止力阈值为 0.05 eV/Å，最多 200 步。输出的 `relax_converged` 与 `relax_steps` 可用来检查收敛情况。使用 CUDA 环境时可将设备改为 `--device cuda`。

### 接入公开晶体基准

WBM 弛豫可读取公开初始结构，通过 ASE 计算器执行结构优化，再用基准指定的结构匹配流程评分。κ103 可将同一个 `metatomic_ase.MetatomicCalculator` 传给公开的 Phono3py 流程，计算位移超胞的力并按协议统计热导率。基准输入、参数和评分流程见各自上游文档。[WBM 数据](https://github.com/janosh/matbench-discovery/blob/main/data/wbm/readme.md) · [κ103 计算](https://github.com/janosh/matbench-discovery/blob/main/matbench_discovery/phonons/thermal_conductivity.py) · [κ103 评分](https://github.com/janosh/matbench-discovery/blob/main/matbench_discovery/metrics/phonons.py)

```python
from metatomic_ase import MetatomicCalculator

calculator = MetatomicCalculator("runs/pet-full/conservative/model.pt", device="cuda")
# atoms 是 ASE Atoms，可以交给结构优化器或有限位移流程。
atoms.calc = calculator
```

## 6. 重新打包

在仓库根目录运行如下命令。脚本按数据清单核对 SHA-256，打入源码、配置、锁文件和三套原始数据。解包后用第 1 节命令重建环境。

```bash
bash scripts/package.sh ../pet-standalone-release.tar.gz
```

目录内的 `.venv/`、转换后的数据、训练权重、日志与 Git 元数据仅用于本地工作。归档内容由 [打包脚本](scripts/package.sh) 中的清单控制。
