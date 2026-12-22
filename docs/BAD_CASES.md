# Bad Case 清单

> 记录评测与端到端验证中发现的 Bad Case，每条包含现象、原因、修复状态。

## 已修复

| # | 问题 | 原因 | 修复 |
|---|------|------|------|
| 1 | 向量检索返回全部距离 1.0、与查询无关 | `TfidfEmbeddings` 单样本拟合 SVD 失败，所有查询向量退化为零向量 | 改用确定性 `HashingEmbeddings`（char n-gram 哈希），重跑 `scripts/index_documents.py` |
| 2 | LangGraph 并行检索节点并发访问 Chroma 报 `RustBindingsAPI` / 路径错误 | `VectorStoreClient` 懒初始化无锁，多线程同时建 client/collection | 加 `threading.RLock` 保护初始化与查询 |
| 3 | `generate_answer` 流式输出不可用 | `LLMClient` 缺少 `stream/astream/ainvoke_prompt` | 补齐流式与异步 prompt 接口 |
| 4 | 图谱检索模板报错/无结果 | 7 条 Cypher 模板使用 `{name: }` 空占位，无法参数绑定 | 全部改为 `$name` 具名参数 |
| 5 | SSE `token` 事件把意图分类/查询改写的中间 LLM 输出也推给前端 | `astream_events` 对每个 `on_chat_model_stream` 都转发 | 仅 `langgraph_node == generate_answer` 的 token 对外输出 |
| 6 | MCP `check_medical_guard` 工具调用报 `AttributeError` | 读取了不存在的 `result.risk_keywords` / `matched_terms` | 改为 `matched_keywords` |
| 7 | `query_medical_knowledge` 在 Agent 模式下重复初始化 `RAGService` | Researcher 每次调用新建 `RAGService()`，反复编译图 | 复用 `app/api/deps` 单例服务（见 Agent 工具复用） |

## 待改进

| # | 问题 | 原因 | 建议 |
|---|------|------|------|
| 8 | 术语表 121 条，PLAN 目标 182 条 | Java 源 `medical-term-synonyms.txt` 有效行 129 条（注释/空行除外），与 PLAN 数字不一致 | 以 Java 源实际 121 条去重后为准，或补充同义词到 182 |
| 9 | rerank 为 noop | 本地未安装 bge-reranker-v2-m3 模型 | 有 GPU/模型后切 `RERANK_PROVIDER=local` |
| 10 | Neo4j 图谱通道空结果 | 本地未启动 Neo4j | 启动 Neo4j 并导入图谱后自动生效 |
| 12 | 同义词表未覆盖 PD 大小写独立映射 | 小写归一化后 `PD`/`pd` 合并 | 已按 `alias.lower()` 去重，属预期行为 |

## 本批次新发现并修复

| # | 问题 | 原因 | 修复 |
|---|------|------|------|
| 13 | Redis 令牌桶限流失效 | `tokens` 恰好为 `0.0` 时被当成未初始化，重置为满桶 | 改用 `is None` 判断首次 |
| 14 | `search_literature` 工具报 `'set' object is not subscriptable` | 对 `set` 做了 `[:10]` 切片 | 先排序再切片 |
| 15 | LLM 返回 ```json 围栏时意图解析失败 | 去围栏后残留 `` ` `` | 规范化去围栏后再 `json.loads` |
| 16 | 上下文锚点无法注入引用编号 | `CitationContextEnricher` 正则不匹配带 `doc=` 属性的 `<content>` | 正则支持属性前后两段 |
| 17 | RAGAS 始终使用本地近似实现 | ragas 0.4.3 依赖已移除的 `langchain_community.chat_models.vertexai`；且 collections 新指标不是 ragas `Metric` 子类，`evaluate()` 抛 TypeError 被静默吞掉 | 升级 ragas 0.4.4 + 统一使用旧式 Metric 指标 + 补回归测试断言官方路径被调用 |
| 18 | RAGAS faithfulness 为 NaN | 指标内部 LLM 输出默认 `max_tokens` 过小，触发 `IncompleteOutputException` | `llm_factory` 显式传 `max_tokens=4096`；非数值指标用本地估计补齐 |
| 19 | 关键词通道几乎无召回（5 条评测问题仅 1 条有结果） | `_extract_keywords` 用正则把整句中文当成单个 token（如"帕金森病的主要症状有哪些"），与文档几乎无法匹配 | 按停用词/标点切分中文片段 + 2-gram 兜底，英文保持整词；修复后 5/5 均有召回 |
| 20 | 测试在 Redis 未启动时卡死（`AgentSkillRegistry.register` 等调用不返回） | `redis-py` 默认 `Retry` 退避重试 + 无连接超时，单次 `get`/`delete` 可阻塞 20s+ | 连接设置 `socket_connect_timeout=0.5s` / `socket_timeout=1s`，`Retry(NoBackoff(), 0)` 禁用重试，并缓存可用性结果短路后续调用 |
| 21 | 图谱通道有结果但进不了最终上下文 | RRF 融合后图谱 chunk 排 16-17 名，被 `top_k=15` 截掉；rerank `top_n=10` 再次截掉 | `RRFusion` 增加图谱保底 2 条；`fuse_and_rerank` 在 rerank 后对图谱通道再保底 |
| 22 | 实体本身（帕金森/LRRK2）无法解析出实体 | `normalize()` 在 `alias == standard` 时跳过，不产出 `ResolvedTerm`，图谱通道无实体可查 | 身份别名也产出 ResolvedTerm（去重 standard） |
| 23 | 图谱通道始终空结果（无 Neo4j） | Neo4j 不可用时直接返回 `[]` | 新增 `LocalMedicalGraph`（data/medical_graph.json，62 节点/77 关系），Neo4j 不可用时降级 |
| 24 | 扩到 12 条评测集后 Hit@5 从 1.0 降到 0.92 | HashingEmbeddings（char n-gram）对中文长实体区分力弱：「多系统萎缩有哪些临床类型和表现？」的 MSA 文档向量排第 4-10，pd_vs_ad/AD overview 反而更高（0.39/0.36 vs 0.33） | 属无 BGE-M3 的离线降级局限；三通道融合已把 Recall/MRR 拉回 0.917/0.875，待有模型缓存后切 `EMBEDDING_PROVIDER=local` |
