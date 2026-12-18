# 复现说明

所有结论用到的脚本与产物。运行环境：`D:\conda_envs\flashhead\python.exe`（pandas 2.2.3 / numpy 2.4.6 / scipy 1.17.1）。

## 数据来源（全部公开，本地已就绪）

- `D:\protein_datasets\proteingym\DMS_indels.csv`：66 套 indel 元数据（含 target_seq、selection_type、coarse_selection_type）
- `D:\protein_datasets\proteingym\extracted\DMS_ProteinGym_indels\`：66 套实测 DMS 分数
- `D:\protein_datasets\proteingym\extracted_scores\zero_shot_indels_scores\`：24 个模型逐变异零样本分数
- `D:\protein_datasets\proteingym\extracted_structures\ProteinGym_AF2_structures\`：65 套 AlphaFold2 PDB
- `D:\protein_datasets\proteingym\extracted\DMS_ProteinGym_substitutions\` + `DMS_substitutions.csv`：替换侧（跨编辑类型迁移用）
- `D:\arxiv_llm_db\bio_survey_2026\results\E20_feats.json`：项目已有的结构派生特征（287,207 行，与分数文件逐行对齐，已验证 66/66）

## 脚本顺序

| 脚本 | 作用 | 关键输出 |
|---|---|---|
| `core.py` | 统一加载 + 官方聚合口径（复现前作 `E55_light.py` 的 LOO 符号约定） | 基线校验：PoET 0.5169、纯结构 0.4110，与官方 0.517 对齐 |
| **`method_v3.py`** | **v2 分治网格：位点场 × 编辑权重 beta 扫描**（论文第三节核心） | 网格表，beta 最优 0.20-0.25 |
| **`method_v5.py`** | beta 最优的稳定性分析（按规模、按 indel 类型） | 分规模的中位 beta |
| **`method_v7.py`** | **v2 的嵌套验证**（外挂模型与 beta 一起 LOO 选） | `V2_NESTED.json`，0.5625 |
| `verify.py` | 主事实核验：符号 bug、可估计性、方差分解、去冗余、位点 oracle | V1 至 V6 六节 |
| `final5.py` | 最终方法表 + 配对检验 + 轴间秩相关 | `FINAL_SUMMARY.json` |
| `final4.py` | **轴间名次相关的自助区间 + PoET 优势按轴拆分**（论文第二节核心） | `FINAL_INFER.json` |
| `final6.py` | 每个模型轴名次的自助置信区间 | `final_axis_ci_light.csv` |
| `final.py` / `final2.py` / `final3.py` | 分家族表、双轴名次表、标签效率 | `final_families.csv`、`final_table3_axes.csv` |
| `seam_fixed.py` | 修正 `dlen` 符号后的接缝几何（负结果） | `seam_fixed.csv` |
| `transfer.py` | 替换到 indel 的位点场迁移 + 换源对照 | `final_transfer.csv` |

## 必须知道的三个坑

1. **`E20_feats.json` 里的 `dlen` 是 `−(len(mutated) − len(WT))`**，符号与直觉相反。任何按 `dlen` 正负判断删插的代码都会把两者对调。`core.py` 里用 `TDL = -DLEN` 转回真实定义。
2. **零样本分数文件的文件名已经带 `_indels` 后缀**，拼路径时不要再拼一次。
3. **本机 Python 不认 `/d/` 开头的路径**，必须用 `D:\` 盘符形式。

## 复现

主结果（约 2 分钟，除自助重采样外全部即时）：

```
D:\conda_envs\flashhead\python.exe D:\arxiv_llm_db\bio_survey_2026\_ismb_idea\final5.py
```

预期输出：PoET 0.5169、集成 0.5230、集成加结构位点部分 0.5560、零样本位点场 0.5601。

论文第二节的推断统计（含自助重采样，takes 约 6 分钟，次数在脚本里可调 `range(200)`）：

```
D:\conda_envs\flashhead\python.exe D:\arxiv_llm_db\bio_survey_2026\_ismb_idea\final4.py
```

预期：PoET 位置 +0.153 / 编辑 −0.087；名次相关之差的 95% 区间略跨零、九成以上重采样为正。
注意自助区间会随重采样次数轻微波动（200 次与 2000 次的区间宽度不同，方向一致），报告时须注明次数。

论文第三节的 v2 方法（逐个跑，各约 1 到 3 分钟）：

```
D:\conda_envs\flashhead\python.exe ...\_ismb_idea\method_v3.py    # beta 扫描网格
D:\conda_envs\flashhead\python.exe ...\_ismb_idea\method_v5.py    # beta 稳定性
D:\conda_envs\flashhead\python.exe ...\_ismb_idea\method_v7.py    # 嵌套验证 -> 0.5625
```

预期：前作 0.5492，v2 嵌套验证 0.5625，beta=1 掉到 0.5263（说明编辑项必须收缩）。
