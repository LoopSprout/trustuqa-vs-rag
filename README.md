# TrustUQA vs 主流检索方案：受控对照实验

> AAAI-25 论文《TrustUQA: A Trustful Framework for Unified Structured Data Question Answering》方法复现与 RAG 对照实验：65 题全合成结构化数据问答基准 + 300 题原始数据集补充实验、精简方法对比与少样本示例消融。

本仓库只包含**代码、合成数据、复现脚本、单元测试与脱敏实验输出（JSON / JSONL）**；不包含课程报告、个人材料或任何 API 密钥。

---

## 1. 项目做什么

TrustUQA 用**条件图（Condition Graph, CG）**统一表示表格、知识图谱和时序知识图谱，并让大模型只写受限的**简化查询**，再由确定性规则改写为执行查询在图上执行。本项目：

1. 复用官方开源的条件图执行器（commit `c54e2c5`），构造 65 道全合成题（表格 27 / 知识图谱 21 / 时序知识图谱 17，含 8 道不可回答题，113 个证据单元）；
2. 在同一题集、同一提示、同一 embedding 下，比较 TrustUQA 与检索增强生成（RAG）方案；
3. 提供精简 7 方法对照（`results_rigorous/`）、少样本示例数量消融（`results_demo/`）以及本地复现脚本。

---

## 2. 主要实验结果（精简对照，65 题）

配置：OpenCode Go `deepseek-v4.1-flash` + 本地 `bge-m3`；同一题集、同一提示；评测使用严格集合/数值判定。

| 方法 | 准确率 | 95% CI | F1 | tokens/题 | LLM 耗时/题 | 每正确题 tokens | 备注 |
|---|---:|---|---:|---:|---:|---:|---|
| **TrustUQA-LLM** | **100%** | [100, 100] | 1.000 | 1,057 | 5.13s | 1,057 | 不可回答题误答率 0% |
| RAG-Pro-v2 | 100% | [100, 100] | 1.000 | 1,218 | 8.64s | 1,218 | 整表 + 非表格 rerank，成本更高 |
| RAG-OracleContext | 98.5% | [95.4, 100] | 0.985 | 336 | 3.53s | 341 | 检索上界：直接给 gold 证据 |
| Hybrid-RAG-k12 | 98.5% | [95.4, 100] | 0.985 | 633 | 3.50s | 643 | 只把检索 k 扩到 12 |
| RAG-Balanced | 98.5% | [95.4, 100] | 0.985 | 607 | 3.68s | 616 | 表格整表 + 非表格 k12，性价比最高 |
| Rerank-RAG | 92.3% | [86.1, 98.5] | 0.923 | 1,688 | 11.70s | 1,829 | KG 100%，但重排成本高 |
| TableStruct-RAG | 90.8% | [83.1, 96.9] | 0.928 | 454 | 3.64s | 500 | 表格题 100% |
| Hybrid-RAG | 72.3% | [61.5, 83.1] | 0.763 | 352 | 3.06s | 487 | 基线 |

**关键结论：**

- **TrustUQA-LLM 稳定保持 100%**，8 道不可回答题无误答；成本主要来自长提示（prompt/completion = 874/184 tokens/题）。
- **Hybrid-RAG-k12 与 RAG-Balanced 均达到 98.5%**，与 TrustUQA 只差 1 题（配对检验 p = 1.0，不显著），而每正确题 tokens 约为 TrustUQA 的六成。
- **RAG 的瓶颈主要是检索覆盖**：Hybrid-RAG 的可回答题证据完整率只有 61.4%，证据完整时准确率 100%、不完整时仅 18.2%；即使直接给 gold 证据的 RAG-OracleContext 也有 1 道阅读/作答错题。
- **少样本示例数量不能盲目砍**：示例数 8 / 2 / 1 对应准确率 100% / 66.2% / 64.6%；从 8 减到 2 虽省约 24% prompt tokens，但 completion tokens 因重试增至约 2.1 倍，总 tokens 只省约 5%，准确率大幅下降。

### 少样本示例数量消融（同一次受控运行）

| 示例数 | 准确率 | 95% CI | prompt / completion tokens（每题） | 总 tokens/题 | LLM 耗时/题 |
|---|---:|---|---:|---:|---:|
| **8 个** | **100%** | [100, 100] | 1,059 / 171 | 1,229 | 4.79s |
| 2 个 | 66.2% | [55.4, 76.9] | 800 / 363 | 1,162 | 8.16s |
| 1 个 | 64.6% | [53.8, 75.4] | 702 / 475 | 1,176 | 9.48s |

### 原始数据集补充实验（300 题，2026-12）

在上述 65 题合成基准之外，另在论文官方处理后的 4 个原始数据集上做了云端正对照 pilot（WTQ / WebQSP / MetaQA / CronQuestion 各 75 题，两轮无重复抽样，共 300 题；WikiSQL 因缺少表格文件未纳入）。只比较 `LLM-Direct`、`RAG-Balanced`、`TrustUQA-LLM`：

| 方法（n=300） | 总体正确率 | 95% CI | 平均 tokens/题 | 平均耗时/题 |
|---|---:|---|---:|---:|
| LLM-Direct | 26.0% | [21.0%, 31.0%] | 563 | 13.2s |
| RAG-Balanced | 73.7% | [68.7%, 78.3%] | 855 | 8.5s |
| **TrustUQA-LLM** | **81.0%** | [76.7%, 85.3%] | 3,207 | 16.8s |

- 分数据集：WTQ 上 RAG 86.7% 显著高于 TrustUQA 50.7%；WebQSP 84.0% vs 80.0%（不显著）；MetaQA 96.0% vs 77.3%；CronQuestion 93.3% vs 50.7%。
- 代码、结果与复现说明见 [`original_datasets/`](original_datasets/README.md)。原始数据集不随仓库提交，需按说明从官方压缩包解压到本地。

---

## 3. 仓库结构

```text
trustuqa-vs-rag/
├── README.md
├── requirements.txt
├── configs/run_config.json
├── data/
│   ├── sources/                 # 合成原始数据：tables/*.tsv, kg.txt, tkg.txt
│   └── benchmark/               # questions.json（65 题 gold answer / evidence / 查询）
├── vendor/trustuqa_core/        # 来自 zjukg/TrustUQA (c54e2c5) 的核心文件（未修改）+ PROVENANCE
├── src/
│   ├── data_gen.py              # 合成数据与题集生成
│   ├── trustuqa_adapter.py      # 加载原版条件图执行器与数据构建
│   ├── trustuqa_agent.py        # TrustUQA-LLM：受限查询生成（可配置示例数）
│   ├── llm_client.py            # Ollama 客户端与调用日志
│   ├── openai_compat_client.py  # OpenAI 兼容客户端（chat / embeddings）
│   ├── improved_rag.py          # 整表、k12、rerank、查询分解、组合路由等改进方法
│   ├── rag.py                   # 证据单元、分词、BM25 / Dense / Hybrid 检索
│   ├── pipelines.py             # RAG / Iterative-RAG / Direct / OracleContext 管线
│   ├── metrics.py               # 准确率、bootstrap CI、McNemar、检索指标
│   ├── web_service.py           # Web 试验台后台服务
│   └── ...
├── scripts/
│   ├── validate_gold_queries.py # 校验 57 条 gold 查询在原版执行器上全部通过
│   ├── run_experiment.py        # 批量运行实验，输出 predictions JSONL
│   ├── analyze_results.py       # 统计、图表、summary.json
│   ├── compose_router_methods.py# 由组件预测组合 RAG-Balanced / RAG-Pro-v2
│   ├── rigorous_analysis.py     # 精简对照综合分析
│   ├── demo_ablation_analysis.py# 8/2/1 示例消融分析
│   ├── web_app.py               # 本地 Web 试验台
│   └── smoke_test.py
├── tests/                       # pytest 单元测试
├── web/index.html               # 本地 API 试验台前端（无外部依赖）
├── results_rigorous/            # 主实验：精简对照原始预测与汇总 JSON
├── results_demo/                # 少样本示例消融原始预测与汇总 JSON
├── results_cloud/               # 早期探索实验原始结果（仅作参考）
├── results/                     # 本地 qwen2.5 试跑与早期实验（仅作参考）
└── original_datasets/           # 原始数据集补充实验（300 题）：脚本、结果与复现说明
```

---

## 4. 快速开始

前置条件：Python 3.10+（本项目使用 3.11）；本地 [Ollama](https://ollama.com)（运行本地模型 / embedding 时）。

```bash
python -m venv .venv
# Windows: .venv\Scripts\pip install -r requirements.txt
# Linux/macOS: .venv/bin/pip install -r requirements.txt
pip install -r requirements.txt

# 生成数据与题集（仓库已带生成结果，可跳过）
python -m src.data_gen .

# 验证所有 gold 查询能在原版 TrustUQA 执行器上通过（应为 57/57）
python scripts/validate_gold_queries.py

# 单元测试
python -m pytest -q
```

### 运行本地对照实验（Ollama）

```bash
ollama pull qwen2.5:3b-instruct
ollama pull bge-m3

python scripts/run_experiment.py --model qwen2.5:3b-instruct --embed-model bge-m3 --overwrite
python scripts/analyze_results.py --model qwen2.5:3b-instruct --primary
```

常用参数：`--methods BM25-RAG,TrustUQA-LLM`、`--qids tab_books_01,kg_11`、`--limit 10`、`--results-dir results/smoke_run`、`--k 5`。

### 复现云端口径的精简分析

```bash
# 组合两个纯 RAG 方法（不额外调用云 API）
python scripts/compose_router_methods.py --results-dir results_rigorous --tag deepseek-v4.1-flash

# 精简对照综合指标（95% CI / 证据覆盖 / 配对检验 / 复现一致性）
python scripts/rigorous_analysis.py --results-dir results_rigorous --tag deepseek-v4.1-flash --baseline-dir results_cloud

# 示例数量消融
python scripts/demo_ablation_analysis.py --results-dir results_demo --tag deepseek-v4.1-flash
```

---

## 5. 本地 Web 试验台（可选）

```bash
python scripts/web_app.py            # 默认 http://127.0.0.1:8765
python scripts/web_app.py --port 9000
```

- 支持 OpenCode Go、OpenAI、DeepSeek、本地 Ollama 等 OpenAI 兼容配置（聊天 + embedding 可分别填写）。
- 可进行单题试验、小批量评测和 65 题完整评测；结果写入 `results_cloud/raw/`。
- 安全说明：服务默认只绑定 `127.0.0.1`；API Key 只保存在浏览器当前标签页的 `sessionStorage`，仅随请求转发到用户填写的 Base URL，不落盘、不打印；嵌入缓存与请求日志均被 `.gitignore` 排除。

---

## 6. 数据、隐私与依赖说明

- **全部基准实体为虚构合成数据**，不包含真实个人信息。
- **API Key 不进入仓库**：`.env`、`*.log`、embedding 缓存、Web API 调用记录等被 `.gitignore` 忽略；课程报告、个人材料与报告生成脚本仅在本地保存，不纳入公开仓库。
- 评测指标与协议说明见实验设计文档；评测框架与公开基准调研见评测工具调研文档（本地资料，不公开）。

### 与 TrustUQA 原仓库的关系

- 原仓库：<https://github.com/zjukg/TrustUQA>（commit `c54e2c5`）。
- 本项目**没有重写**条件图翻译与执行器：`structllm/cg.py`、`translate2CGdata.py`、`format_.py`、`llmfunction.py` 原样保存在 `vendor/trustuqa_core/`（来源与改动说明见 `PROVENANCE.md`），由 `src/trustuqa_adapter.py` 以轻量包方式加载。
- 上游文件版权归原作者所有。

---

## 7. 引用

```bibtex
@inproceedings{DBLP:conf/aaai/TrustUQA,
  author    = {Wen Zhang and Long Jin and Yushan Zhu and Jiaoyan Chen and Zhiwei Huang and
               Junjie Wang and Yin Hua and Lei Liang and Huajun Chen},
  title     = {TrustUQA: A Trustful Framework for Unified Structured Data Question Answering},
  booktitle = {AAAI},
  year      = {2025}
}
```
