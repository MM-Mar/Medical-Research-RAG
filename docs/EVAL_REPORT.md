# 评测报告

> 运行方式：`python scripts/eval.py --run-ragas --run-generation`

## 检索指标（Hit@5 / Recall@5 / MRR@5）

评测集：`tests/eval/eval_dataset.json`（12 条神经疾病问题，覆盖 9 篇知识库文档）
检索通道：向量（Chroma + HashingEmbeddings）+ 关键词通道

| 指标 | 数值 |
|------|------|
| Hit@5 | 0.9167 |
| Recall@5 | 0.8750 |
| MRR@5 | 0.6528 |

> 评测集从 5 条扩充到 12 条后，指标回落到 0.92 / 0.88 / 0.65（5 条小集时是 1.00 / 1.00 / 0.90）。
> 主要失分点是「多系统萎缩有哪些临床类型和表现？」——HashingEmbeddings 对中文长实体的区分力有限，
> 该问题向量仅排第 10；图谱通道对它有命中（见对比实验）。

## 对比实验：单路 vs 双路 vs 三通道（`scripts/eval_ablation.py`）

语料：5 篇原始文档 + 9 篇从 yiliaoRAG 迁移的神经疾病知识库文档（共 14 篇 / 33 chunks）

| 配置 | Hit@5 | Recall@5 | MRR@5 |
|------|-------|----------|-------|
| 仅向量 | 0.833 | 0.792 | 0.632 |
| 向量 + 关键词（RRF） | 0.833 | 0.792 | 0.632 |
| 向量 + 关键词 + 医学图谱（RRF） | 0.917 | **0.917** | **0.875** |
| 三通道 vs 仅向量 提升 | **+8.3pp** | **+12.5pp** | **+24.3pp** |

> 注：图谱通道在 Neo4j 不可用时降级到本地图谱（`data/medical_graph.json`，从 yiliaoRAG
> `neo4j_import/neuro_kg.cypher` 迁移的 62 节点 / 77 关系）。图谱命中会把疾病/基因/药物实体
> 映射回对应文档，因此三通道融合在 Recall@5 和 MRR@5 上分别提升 12.5pp / 24.3pp。
> 关键词通道此前因中文长句被当成单个 token 导致 5 条问题仅 1 条有召回，已修复（见 BAD_CASES #19）。

## RAGAS 四维度（官方 ragas 0.4.4，backend=official）

| 指标 | 数值 |
|------|------|
| Faithfulness | 0.898 |
| Answer Relevancy | 0.774 |
| Context Precision | 0.774 |
| Context Recall | 0.800 |

> LLM 判定使用 DeepSeek（OpenAI 兼容协议，`max_tokens=4096`），embedding 使用项目内
> HashingEmbeddings（同时实现 LangChain 与 ragas 两套协议）。
> 完整报告：`data/eval_report_ragas.json`；日志：`logs/ragas_eval.log`。
> 无 API Key 或 ragas 不可用时自动降级到本地 token 覆盖率近似实现。

## 首 token 延迟 TTFT（`scripts/eval_ttft.py`）

| 指标 | 数值 |
|------|------|
| 平均 TTFT | 3.89s |
| 最小 / 最大 | 0.37s / 14.08s |
| ≤ 3s 达标 | 6 / 12 |
| 平均总耗时 | 6.15s |

> 首条问题因首次调用（冷启动 + 无缓存）达到 14.08s，其余多数在 1–3s。
> 目标 ≤ 3s：6/12 达标（50%）。完整数据：`data/eval_ttft.json`。

## 测试覆盖率

`python -m pytest tests -q --cov=app` → **290 个测试通过，整体覆盖率 89%**。

| 模块 | 覆盖率 |
|------|--------|
| app/core | 90%+ |
| app/rag/source, memory, prompt, retriever | 83–100% |
| app/agent | 80%+ |
| app/system | 90%+ |
| app/api | 70–100% |

## 说明

- 当前文档库为 14 篇文献：5 篇精简概述 + 9 篇从 yiliaoRAG 迁移的神经疾病知识库文档（33 chunks）。
- Embedding 使用确定性 char n-gram 哈希向量（`EMBEDDING_PROVIDER=tfidf`），无需 GPU / 模型下载。
- Neo4j 未启动时图谱通道降级到本地图谱（`data/medical_graph.json`，62 节点 / 77 关系），不影响向量 + 关键词通道。
- 生成指标（`SimpleEvaluator`：答案长度、证据存在性、Guard 状态、关键词覆盖率）在 `--run-generation` 下产出到 `data/eval_report.json`。
- Bad Case 见 [BAD_CASES.md](BAD_CASES.md)。
