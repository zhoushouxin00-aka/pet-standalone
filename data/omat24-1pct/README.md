# OMat24 1% 数据

本目录记录 Open Materials 2024 (OMat24) 官方 1M 训练子集及配套验证集和测试集。按 [仓库下载说明](../../readme.md#2-数据准备) 解包后，`raw/` 保存原始的 ASE LMDB 和逐分片的 `metadata.npz` 原子数索引。

| 划分 | 结构数 | 分片数 |
| --- | ---: | ---: |
| `train` | 1,009,850 | 11 |
| `val` | 107,732 | 11 |
| `test` | 53,727 | 11 |

1% 指训练集的规模。行数按已有划分统计，其中的重复记录保留。`test` 是随这个子集保存的测试划分。上游发布的正式划分为 train 和 validation。[上游数据卡](https://huggingface.co/datasets/facebook/OMAT24)

验证集有一条含 Kr 的结构。当前训练集没有 Kr 样本，因此该结构衡量的是未见元素上的表现。测试集的全部元素都在训练集出现过。

每个结构包含原子序号、笛卡尔坐标（Å）、周期晶胞（Å）、总能量（eV）、原子力（eV/Å）和应力（eV/Å³）。原始应力使用 ASE Voigt 顺序 `xx, yy, zz, yz, xz, xy`。训练数据准备脚本将应力展开为 3×3 对称张量，并以 `float32` 保存位置、晶胞和标签。[FAIR Chemistry 数据说明](https://facebookresearch.github.io/fairchem/omat24/)

在仓库根目录运行以下命令，核对原始数据文件的 SHA-256。

```bash
(cd data/omat24-1pct && sha256sum -c SHA256SUMS)
```

`manifest.json` 记录每个划分、分片、文件大小和 SHA-256。原始文件相对 `raw/` 的路径与清单一致。

## 来源与许可

数据由 FAIR Chemistry at Meta 和合作者发布，按 CC BY 4.0 许可分发。本目录保留 OMat24 的数据内容，复用了训练子集及其配套划分。转载时请保留上游来源、许可和上述子集说明。[OMat24 数据卡](https://huggingface.co/datasets/facebook/OMAT24) · [CC BY 4.0 许可全文](https://creativecommons.org/licenses/by/4.0/legalcode)

引用 Barroso-Luque 等人的 *The Open Materials 2024 (OMat24) inorganic materials dataset and models*。[论文](https://doi.org/10.1038/s43588-026-00996-w) · [数据 DOI](https://doi.org/10.57967/hf/8434)
