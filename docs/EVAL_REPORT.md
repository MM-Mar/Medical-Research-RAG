# 评测报告

> 运行方式：`python scripts/eval.py --run-ragas --run-generation`

## 检索指标（Hit@5 / Recall@5 / MRR@5）

评测集：`tests/eval/eval_dataset.json`（5 条神经退行性疾病问题）
检索通道：向量（Chroma + HashingEmbeddings）+ 关键词通道

| 指标 | 数值 |
|------|------|
| Hit@5 | 1.00 |
| Recall@5 | 1.00 |
| MRR@5 | 0.90 |

## 对比实验：仅向量 vs 向量+关键词（`scripts/eval_ablation.py`）

| 配置 | Hit@5 | Recall@5 | MRR@5 |
|------|-------|----------|-------|
| 仅向量 | 1.00 | 1.00 | 0.90 |
| 向量 + 关键词（RRF） | 1.00 | 1.00 | 0.90 |

> 注：5 篇文档的小语料下向量通道已满分，双路提升空间为 0。关键词通道此前因中文长句被当成
> 单个 token 导致 5 条问题仅 1 条有召回，已修复（见 BAD_CASES #19），修复后 5/5 均有召回。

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
| 平均 TTFT | 3.70s |
| 最小 / 最大 | 1.60s / 10.54s |
| ≤ 3s 达标 | 4 / 5 |
| 平均总耗时 | 8.74s |

> 首条问题因首次调用（冷启动 + 无缓存）达到 10.54s，其余 4 条均在 1.6–2.4s。
> 目标 ≤ 3s：4/5 达标（80%）。完整数据：`data/eval_ttft.json`。

## 测试覆盖率

`python -m pytest tests -q --cov=app` → **283 个测试通过，整体覆盖率 89%**。

| 模块 | 覆盖率 |
|------|--------|
| app/core | 90%+ |
| app/rag/source, memory, prompt, retriever | 83–100% |
| app/agent | 80%+ |
| app/system | 90%+ |
| app/api | 70–100% |

## 说明

- 当前文档库为 5 篇离线测试文献（帕金森概述、阿尔茨海默概述、左旋多巴机制、LRRK2、PD vs AD）。
- Embedding 使用确定性 char n-gram 哈希向量（`EMBEDDING_PROVIDER=tfidf`），无需 GPU / 模型下载。
- Neo4j 未启动时图谱通道自动跳过（降级为空结果），不影响向量 + 关键词通道。
- 生成指标（`SimpleEvaluator`：答案长度、证据存在性、Guard 状态、关键词覆盖率）在 `--run-generation` 下产出到 `data/eval_report.json`。
- Bad Case 见 [BAD_CASES.md](BAD_CASES.md)。
