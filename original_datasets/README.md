# 原始数据集补充实验：TrustUQA vs RAG（300 题）

本目录是在论文官方处理后的原始数据集上做的精简对照实验，使用与主实验相同的云端口径模型（OpenCode Go `deepseek-v4.1-flash`，温度 0），只比较 3 个方法：

- `LLM-Direct`：不提供外部证据，直接回答；
- `RAG-Balanced`：把检索到的表格/三元组证据放进提示词，让模型阅读作答；
- `TrustUQA-LLM`：官方 prompt 示例 + 原版条件图执行器（`vendor/trustuqa_core`），最多 2 次尝试。

> 本轮未复刻论文的动态示例检索与 5 次自一致性采样；WikiSQL 因官方处理压缩包缺少表格 CSV 文件未纳入。

## 结果汇总（每数据集 n=75，共 300 道不重复题）

两轮抽样（互不重复）：

- `pilot25`：seed=42，每数据集 25 题，共 100 题；
- `pilot50`：seed=43，每数据集 50 道新题，共 200 题；
- 合并：每数据集 75 题，共 300 题；3 个方法共 900 条评测记录。

| 数据集（n=75） | LLM-Direct | RAG-Balanced | TrustUQA-LLM |
|---|---:|---:|---:|
| WTQ（表格） | 6.7% | **86.7%** | 50.7% |
| WebQSP（知识图谱） | 36.0% | 80.0% | **84.0%** |
| MetaQA（知识图谱） | 40.0% | 77.3% | **96.0%** |
| CronQuestion（时序知识图谱） | 21.3% | 50.7% | **93.3%** |

| 方法（n=300） | 总体正确率 | 95% CI | 平均 tokens/题 | 平均耗时/题 |
|---|---:|---|---:|---:|
| LLM-Direct | 26.0% | [21.0%, 31.0%] | 563 | 13.2s |
| RAG-Balanced | 73.7% | [68.7%, 78.3%] | 855 | 8.5s |
| TrustUQA-LLM | **81.0%** | [76.7%, 85.3%] | 3,207 | 16.8s |

指标：WTQ 用指代准确率（集合/精确匹配），WebQSP、MetaQA、CronQuestion 用答案命中率（Hit）；配对比较采用 McNemar 精确检验（TrustUQA vs RAG：总体 p=0.033；WTQ 上 RAG 显著领先 p<0.001；WebQSP p=0.55；MetaQA p=0.003；CronQuestion p<0.001）。

详细合并结果见：

- `results/COMBINED_REPORT_300.md`
- `results/summary_combined300.json`
- `results/predictions_combined300.jsonl`

## 目录结构

```text
original_datasets/
├── README.md
├── run_pilot.py               # 抽样、3 个方法、评测、summary 输出
├── merge_pilots.py            # 合并两轮为 300 题（每数据集 75 题）
├── make_combined_charts.py    # 生成合并结果图表
├── prompts/                   # 来自官方仓库 c54e2c5 的评测 prompt 模板（未修改）
│   ├── WTQ.json
│   ├── CronQuestion.json
│   ├── MetaQA/{1hop,2hop,3hop}.json
│   └── WQSP/{WQSP_name,WQSP_unname}.json
├── results/                   # 脱敏后的汇总与预测明细
└── figures/                   # 合并结果图表 PNG
```

## 数据准备

官方处理后的数据集体积较大（约 229 MB），不随仓库提交。请将压缩包解压到 `original_datasets/datasets/`，使目录结构为：

```text
original_datasets/datasets/
├── WTQ/WTQ/{csv/, test.jsonl, ...}
├── WQSP/WQSP/{question/, data/}
├── MetaQA_CG/MetaQA_CG/{kg.txt, test/}
└── CronQuestion_CG/CronQuestion_CG/{kg.txt, qa_test.jsonl, ...}
```

说明：

- WTQ 只用可被原版 `csv2CG` 正常解析的表；WebQSP 使用每题自带的 KG 文件；MetaQA 使用 `kg.txt`（134,741 条三元组）；CronQuestion 使用完整 `kg.txt`（328,635 条三元组，而非仅 5,000 条的 `kg_test.txt`）。
- WebQSP 的 `unname` 题在 `RAG-Balanced` 中从每题 KG 读取候选三元组，并用数据集自带标注把 MID 渲染为可读名称（只用于显示证据，不参与答案选择）。
- 如需加入 WikiSQL，需要额外补齐 `WikiSQL_TB_csv` 表格文件。

## 复现

```bash
pip install -r requirements.txt

# 云端 API key（不要提交到 git）
# Windows PowerShell: $env:TRUSTUQA_API_KEY="..."
# Linux/macOS: export TRUSTUQA_API_KEY="..."

# 第一轮：每数据集 25 题（seed=42）
python original_datasets/run_pilot.py --per-dataset 25 --tag pilot25 --workers 8 --seed 42

# 第二轮：每数据集 50 道新题（seed=43，排除第一轮）
python original_datasets/run_pilot.py --per-dataset 50 --tag pilot50 --workers 8 --seed 43 \
  --exclude-from original_datasets/results/predictions_pilot25.jsonl

# 合并两轮并生成图表
python original_datasets/merge_pilots.py
python original_datasets/make_combined_charts.py
```

可选环境变量：

- `TRUSTUQA_ORIG_DATA`：数据集目录（默认 `original_datasets/datasets`）
- `TRUSTUQA_PROMPT_DIR`：prompt 模板目录（默认 `original_datasets/prompts`）
- `TRUSTUQA_OUT_DIR`：结果输出目录（默认 `original_datasets/results`）
- `TRUSTUQA_API_KEY`：云端 API Key（也可放在被 `.gitignore` 忽略的 `original_datasets/.cloud_key.txt`）
- `TRUSTUQA_BASE_URL` / `TRUSTUQA_MODEL`：覆盖默认云端地址与模型名

## 说明

- 本目录中的 prompt 模板来自 [zjukg/TrustUQA](https://github.com/zjukg/TrustUQA)（commit `c54e2c5`），只保留评测所需的模板文件，未修改内容，详见 `prompts/PROVENANCE.md`。
- 结果只用于课程阅读报告与公开复现记录，不包含任何个人信息或 API 密钥。
