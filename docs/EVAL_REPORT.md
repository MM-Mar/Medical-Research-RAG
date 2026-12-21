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

## 测试覆盖率

`python -m pytest tests -q --cov=app` → **277 个测试通过，整体覆盖率 89%**。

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
