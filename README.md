# 大豆多组学整合数据集 1.0 与分析代码

本仓库配套论文《基于无监督策略的大豆多组学数据整合与分析方法体系研究》，包含共享数据集的查询脚本、原始来源表、气象记录、全流程分析脚本和参数敏感性分析。

全套数据采用 Williams 82 的 Wm82.a4.v1 坐标，按 52,872 个基因对齐。先在 `genes.csv` 查基因，再用同一行号读取基因剂量、关联标记或网络邻居。原始数据入口、文件名、登录号和 DOI 见 [sources.csv](sources.csv)。

## 一、数据集文件与快速查询

主数据文件（`soybean.h5`、`genes.csv`、`GRIN.csv`、`SoyNAM.csv`、`modules.csv`）存放于共享数据集发布包，配套的 [read.py](read.py)、[sources.csv](sources.csv)、[environment.csv](environment.csv) 与 [environment_daily.csv](environment_daily.csv) 均收录在本仓库根目录。

在数据集目录运行以下命令（或通过 `--data-dir` 指定数据集目录）。示例查询 GmST05 所在的种子网络，并将邻居、标记和各材料的基因剂量分别导出为 CSV：

```bash
python -m pip install numpy h5py
python read.py GmST05 --network seed --export results
# 若数据集与代码分开放置：
python read.py GmST05 --data-dir /path/to/Soybean_Integrated_v1 --network seed --export results
```

可以把 `GmST05` 换为任一完整基因编号，如 `Glyma.05G244100`。组织选项为 `all`（全局）、`seed`（种子）、`flower`（花）和 `shoot`（茎尖）。此例在种子网络中返回 157 个邻居。

| 文件 | 一行代表什么 | 连接字段 | 存放位置 |
|---|---|---|---|
| `genes.csv` | 一个基因，含坐标、常用符号、五类组学权重、标记数与网络邻居数 | `gene_id`、`gene_idx` | 数据集 |
| `soybean.h5` | 基因剂量、标记映射和网络，按下节读取 | `gene_idx`、`sample_id` | 数据集 |
| `GRIN.csv` | 一份种质，8 个性状的材料均值 | `sample_id` | 数据集 |
| `SoyNAM.csv` | 一个品系在一个环境中的性状均值，共 61,714 行 | `sample_id`、`env` | 数据集 |
| [environment.csv](environment.csv) | 一个地点和年份组合的生育季气象汇总指标，共 19 行 | `env` | 数据集 / 本仓库 |
| [environment_daily.csv](environment_daily.csv) | 19 个环境 2011–2013 年 5–9 月的逐日 ERA5 气象记录，共 2,907 行 | `env`、`date` | 本仓库 |
| `modules.csv` | 一个功能集及其一个成员，共 875 个功能集 | `set_id`、`gene_id` | 数据集 |
| [sources.csv](sources.csv) | 一个数据来源或性状描述符 | 数据项 | 本仓库 |
| [read.py](read.py) | 基因网络、标记映射与基因剂量查询程序 | `gene_id` / `symbol` | 本仓库 |

CSV 采用 UTF-8 编码。坐标沿用 SoyBase 主模型 BED 的左闭右开区间 `[start, end)`，标记位置 `pos` 从 1 起算。`gene_idx` 和矩阵下标从 0 起算。CSV 空值与矩阵 `NaN` 均表示缺失。

`genes.csv` 中，`weight_` 前缀依次对应组织表达、单细胞表达、转录调控、染色质和蛋白互作的融合权重。`n_` 表示平台映射到该基因的标记数，`haplotype_rows` 为匹配的单倍型记录数。`covered` 为 1 表示有标记或单倍型覆盖，共 52,556 个基因。`degree_` 表示相应网络的邻居数。功能集编号以 `GO` 或 `PW` 开头。

### 直接读取 `soybean.h5`

```python
import h5py
import numpy as np

with h5py.File("soybean.h5", "r") as f:
    genes = f["gene_id"].asstr()[:]
    i = np.flatnonzero(genes == "Glyma.05G244100").item()
    data = f["dosage/GRIN50K"]
    samples = f[data.attrs["columns"]].asstr()[:]
    dosage = data[i, :]
    net = f["network/seed"]
    a, b = net["indptr"][i:i+2]
    neighbors = genes[net["indices"][a:b]]
    print(samples[0], dosage[0], len(neighbors))
```

- **dosage** 的各矩阵按基因 × 材料存放。`GRIN50K` 对应 `samples/GRIN` 的 20,087 份材料，`GmHapMap` 对应 `samples/GmHapMap` 的 1,007 份材料。`SoyNAM6K`、`SoyNAM29K` 和 `SoyNAM423K` 共用 `samples/SoyNAM` 的 5,171 个品系，其中 6K 有 5,143 个品系具备分型。基因剂量为平台内各标记经均值填补和标准化后的加权和，再除以该基因的标记权重向量长度。
- **network** 下每个组织使用一套稀疏索引。第 `i` 行的范围为 `indptr[i]` 到 `indptr[i+1]`，右端不含。`indices` 给出邻居的 `gene_idx`，`functional` 和 `expression` 分别给出功能权重与共表达检索权重。网络为对称矩阵。
- **markers** 下每个平台使用相同的稀疏行规则。用 `indices` 查询本平台的 `id`、`chrom` 和 `pos`，`weight` 为对应标记对该基因的映射权重。
- **表型** 中 `OIL`、`PROTEIN` 和 `OLEIC` 的单位为 %，`HEIGHT` 为 cm，`SEEDWEIGHT` 为 g/100 粒。`YIELD` 在 GRIN 中为 Mg/ha，在 SoyNAM 中为 kg/ha。`FLOWERDATE` 和 `MATDATE` 在 GRIN 中为平年年内日序，在 SoyNAM 中为播种至开花和成熟的天数。`family` 为家系号。
- **环境与逐日气象**：`environment.csv` 存放 19 个地点-年份环境的生育季汇总指标，`environment_daily.csv` 存放对应的 5–9 月逐日 ERA5 记录（`tmean`、`tmax`、`tmin` 为日均、日最高、日最低气温，℃；`prcp` 为日降水量，mm；`srad` 为日地表短波辐射量，MJ/m²）。汇总表中 `lat`、`lon` 为试验地经纬度，`plant_doy` 为播期年内日序；`mjjas` 指 5–9 月，`jja` 指 6–8 月，`jul` 和 `aug` 分别指 7 月和 8 月；`gdd10` 为基温 10 ℃ 的积温（℃·d），`tmean`、`tmax` 为平均温度与日最高温度的均值（℃），`hotdays32` 为日最高温度达到 32 ℃ 的日数，`prcp` 为累计降水（mm），`prcp_entropy` 为降水分布熵，`srad_mean` 为日均短波辐射（MJ/m²），`daylen` 为日长（h），`solstice` 对应 6 月 21 日。

## 二、分析代码与复现

以下目录与论文的三项方法一一对应。

| 目录 / 文件 | 内容 |
|---|---|
| `paths.py`、`env.sh`、`config.example.env`、`run_all.sh` | 路径设置与流程入口 |
| `common/` | 统一配置、基因型存储读取、稀疏图与排序指标工具 |
| `data_prep/` | 表型与气象整理、参考基因表、双群体全基因组关联分析及整合数据集导出 |
| `m1_hcaf/` | **无监督学习引导的数据整合方法（HCAF）**。跨平台基因锚定、五类组学网络融合及独立评测 |
| `m2_ld_tcr/` | **跨染色体多组学网络驱动的基因挖掘方法**。候选基因排序（LD-TCR）及功能模块分析（LD-TCR-Set） |
| `m3_sym_gxe/` | **基于符号回归的多基因组合分析方法（SymG×E）**。训练折内筛选、嵌套表达式搜索、模型比较、遗传项复现及经典基因效应方向复核 |
| `sensitivity/`、[参数敏感性分析.md](参数敏感性分析.md) | 15 项参数的单因素敏感性分析脚本与汇总结果 |

### 路径设置

复制 `config.example.env` 为 `config.env`，按本机数据位置填写绝对路径。也可直接导出下列环境变量。

| 变量 | 含义 |
|---|---|
| `SOYBEAN_ROOT` | 原始数据根目录 |
| `SOYBEAN_WORK` | 中间产物与结果输出目录 |
| `SOYHUB_ROOT` | 基因型与组学库目录 |
| `ATLAS_ROOT` | 图谱与网络数据目录 |
| `EXTERNAL_ROOT` | SoyNAM、GmHapMap 等外部数据目录 |
| `PY` | Python 解释器，留空时优先使用本目录的 `.venv/bin/python` |

查询已发布数据只需第一节所列文件。重新分析时，`SOYHUB_ROOT` 下应有 `store/` 中的基因型矩阵、组学库和表型库，以及 `data/` 中复核等位基因所需的变异、序列和注释文件。`ATLAS_ROOT/data/` 提供组学图谱、网络矩阵和外部评测数据。`EXTERNAL_ROOT` 下分别放置 `soynam/` 和 `gmhapmap/`。原始数据出处见 [sources.csv](sources.csv)。

SoyNAM 的 19 个试验环境采用随附的 `environment_daily.csv` 计算气象指标。经典基因分析默认使用 `m3_sym_gxe/allele_evidence/sources/` 下已整理的分型表。

### 依赖安装

运行环境为 Linux 与 Python 3.12。

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 运行流程

```bash
# 完整运行
bash run_all.sh all

# 分阶段运行时按以下顺序执行
bash run_all.sh prep         # 表型气象整理、跨平台基因锚定及参考基因整理
bash run_all.sh m1           # 无监督学习引导的数据整合（HCAF）
bash run_all.sh dataset      # 导出整合数据集，仅做分析时可跳过此步
bash run_all.sh m2           # 候选基因排序（LD-TCR）及功能模块分析（LD-TCR-Set）
bash run_all.sh m3           # 基于符号回归的多基因组合分析（SymG×E）
bash run_all.sh sensitivity  # 三项方法的参数敏感性分析
```

### 主要输出

以下路径均相对于 `SOYBEAN_WORK`。仅构建共享数据集时，完成 `prep`、`m1` 和 `dataset` 即可。

| 分析内容 | 输出 |
|---|---|
| 整合数据集 | `Soybean_Integrated_v1/` 下的 `soybean.h5`、配套数据表、来源表和查询脚本 |
| 跨平台覆盖率、坐标误差、亲缘关系与网络评测 | `results/m1_*`、`results/comparison/expression_*.csv` |
| 候选基因排名与功能模块评测 | `results/candidates/reference_evidence.csv`、`results/m2_known_genes_summary.csv`、`results/m2_pathway_ranking_summary.csv` |
| 最终方程、模型比较及跨折复现 | `results/m3_sym/` 下的 `equations.json`、`model_comparison.csv`、`model_differences.csv`、`expressions.csv` 和 `reference_hits.csv` |
| 经典基因效应方向 | `results/allele_evidence/` |
| 参数敏感性分析 | `sensitivity/results/` |

结果表中的 `LD_TCR` 和 `LD_TCR_Set` 对应 LD-TCR 和 LD-TCR-Set。`SymGxE` 表示显式性状方程，`Poly+SymGxE` 表示与 GBLUP 融合的组合模型。

## 三、参数敏感性分析

15 项固定参数的经验取值、扰动范围及各阶段敏感性结果见 [参数敏感性分析.md](参数敏感性分析.md)，随代码提供的汇总表保存在代码目录的 `sensitivity/results/`，重新运行时写入工作目录。

## 引用与许可

使用数据或代码时请引用配套论文及所用数据的原始来源。STRING 和 Open-Meteo 的署名信息见 [sources.csv](sources.csv)，许可见 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
