# Medical-Research-RAG

面向医学科研的 RAG + 多 Agent 协作问答系统 —— **Python / LangGraph / FastAPI**。

对标 Java 版 yiliaoRAG，用 LangGraph StateGraph 显式编排 RAG 链路，全链路异步，SSE 流式输出。

## 快速开始

```bash
# 1. 安装依赖（Python >= 3.11）
pip install -e .

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY

# 3. 文档入库（解析 → 分块 → 增强 → 向量索引）
python scripts/ingest_docs.py --data-dir data/documents

# 4. 启动 API
python run.py api --port 8000
# 打开 http://localhost:8000/docs 查看 OpenAPI
```

## 主要接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/v1/chat` | 非流式对话（RAG / 多 Agent） |
| POST | `/api/v1/chat/stream` | SSE 流式对话（7 类事件） |
| GET  | `/api/v1/health` | 健康检查 |
| GET/POST | `/api/v1/conversations` | 会话 CRUD |
| POST | `/api/v1/auth/register` `/login` | JWT 认证 |
| GET/POST | `/api/v1/ingestion/pipelines` `/tasks` | 入库管线与任务 |
| POST | `/api/v1/eval/run` | 触发评测 |
| GET  | `/api/v1/tools` | Agent 工具列表 |
| - | `/mcp` | MCP Server（SSE 挂载） |

## SSE 事件类型

`node_start` / `node_end` / `token` / `tool_start` / `tool_end` / `final` / `error`

## 目录结构

```
app/
├── core/       # 实体、异常、SSE、幂等、限流
├── infra/      # LLM / Embedding / Rerank / VectorStore / Neo4j / Redis / DB
├── rag/
│   ├── parser/     # 6 类文档解析器（text/pdf/docx/excel/csv/markdown/image + MinerU）
│   ├── ingestion/  # IngestionEngine（parser→chunker→enhancer→enricher→indexer）
│   ├── retriever/  # 向量 / 关键词 / 图谱三通道 + RRF 融合
│   ├── medical/    # 术语归一化 / AnswerGuard / 图谱检索
│   ├── intent/     # 意图分类
│   ├── rewrite/    # 查询改写
│   ├── generation/ # RAG 生成（引用标注）
│   ├── evaluation/ # 检索指标 + RAGAS
│   ├── memory/     # 会话记忆 / 摘要 / 实体记忆
│   ├── source/     # SourceRef / Grounding / CitationMarkup
│   ├── guidance/   # 意图澄清引导 / 推荐问题
│   ├── prompt/     # 模板加载 / 上下文格式化 / Prompt Slot
│   └── service/    # LangGraph StateGraph + SSE 流式管线
├── agent/      # Coordinator / Researcher / Critic 多 Agent 图 + Tools
│               #   skill/（技能手册+遮蔽）trace/（执行轨迹）confirm/（人在回路）
├── api/        # FastAPI 路由 + Schemas
├── mcp/        # MCP Server（4 Tool + 2 Resource + 1 Prompt）
└── system/     # SQLAlchemy 模型 / DAO / JWT / RBAC / 审计
```

## 测试与评测

```bash
python -m pytest tests -q          # 294 个测试，覆盖率 89%
python -m pytest tests -q --cov=app --cov-report=term  # 覆盖率报告
python -m alembic upgrade head     # 建表（Alembic 迁移）
python scripts/eval_runner.py      # Hit@5 / Recall@5 / MRR 检索评测（12 条评测集）
python scripts/eval.py --run-generation  # 含生成指标
python scripts/eval.py --run-ragas       # RAGAS 四维度（官方 ragas 0.4.4）
python scripts/eval.py --run-ragas --ragas-local  # 强制本地近似实现（不调 LLM）
python scripts/eval_ablation.py   # 对比实验：仅向量 vs 向量+关键词
python scripts/eval_ttft.py       # 首 token 延迟（TTFT）基准
```

## 技术栈

- **编排**: LangGraph StateGraph（7 节点 + 条件边，`python run.py graphs` 可输出 Mermaid 图）
- **API**: FastAPI + sse-starlette + Pydantic v2
- **LLM**: DeepSeek（langchain-deepseek）
- **向量**: Chroma + 确定性 HashingEmbeddings（离线可跑；可切 BGE-M3）
- **图谱**: Neo4j（未启动时自动降级到本地图谱 `data/medical_graph.json`）
- **数据库**: PostgreSQL / SQLite fallback + SQLAlchemy 2.0
- **缓存**: Redis（未启动时自动降级）

## 开发文档

- [DEVELOPMENT.md](DEVELOPMENT.md) —— 与 yiliaoRAG 全景对标与设计
- [PLAN.md](PLAN.md) —— 20 天开发计划
- [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md) —— 评测报告
