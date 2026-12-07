# Medical-Research-RAG 开发文档

> **面向医学科研的纳排条件智能解析系统 —— Python / LangGraph / FastAPI 生产级工程**
> 对标项目：yiliaoRAG（Java / ragent 框架，875 文件 / 88K LOC）
> 目标：**完整复刻 yiliaoRAG 全部工程模块 + LangGraph Agent 编排升级 + Python 生态优势**

---

## 0. 与 yiliaoRAG 的全景对标

### 0.1 yiliaoRAG 模块清单（875 Java 文件 / 88K LOC）

| 模块 | 文件数 | LOC | 核心职责 | Python 版对应位置 |
|------|--------|-----|---------|------------------|
| `framework` | 52 | 3,662 | 基础实体、异常体系、SSE、Trace、Redis、RocketMQ | `app/core/` |
| `infra-ai` | 57 | 4,830 | 多模型管理、首包探测、熔断降级、Embedding 封装 | `app/infra/` |
| `rag` | 521 | 49,847 | RAG 核心：文档解析/入库/检索/融合/生成/评测/流式 | `app/rag/` |
| `agent` | 130 | 19,189 | AgentScope MCP、工具发现、Skill、记忆增强、Trace、人在回路 | `app/agent/` |
| `mcp-server` | 73 | 8,439 | MCP Server 实现：Tool/Resource/Prompt 注册 | `app/mcp/` |
| `system` | 41 | 2,350 | 用户认证、RBAC 权限、审计日志 | `app/system/` |
| `bootstrap` | 1 | 42 | 启动入口 | `app/main.py` |

### 0.2 yiliaoRAG RAG 核心子模块（rag/core/）

| 子模块 | 文件数 | 职责 | Python 版 |
|--------|--------|------|----------|
| `parser` | 23 | Tika/MinerU/Excel/CSV/Markdown/图片 OCR 六类解析器 | `app/rag/parser/` |
| `ingest` | ~15 | 入库管线：Fetcher→Parser→Chunker→Enhancer→Enricher→Indexer | `app/rag/ingestion/` |
| `vector` | 15 | Milvus/PgVector 双实现、并行检索装饰器 | `app/rag/retriever/vector.py` |
| `keyword` | 4 | ES 关键词 + BM25 | `app/rag/retriever/keyword.py` |
| `graph` | 4 | LightRAG 自动图谱 + MedicalGraphSearchChannel 医学图谱 | `app/rag/retriever/graph.py` |
| `retrieval` | 25 | 多通道融合、RRF、Rerank、去重、证据门控 | `app/rag/retriever/fusion.py` |
| `intent` | 8 | 意图树路由、澄清引导、模糊判定 | `app/rag/intent/` |
| `rewrite` | 6 | 问题重写、子问题拆分 | `app/rag/rewrite/` |
| `medical` | 8 | MedicalTermNormalizer、MedicalAnswerGuard、MedicalGraphSearchChannel | `app/rag/medical/` |
| `prompt` | 9 | Prompt 模板加载、上下文格式化、Agent Prompt Slot | `app/rag/prompt/` |
| `memory` | 6 | 会话记忆、最近 N 轮 + 持久化摘要 | `app/rag/memory/` |
| `source` | 4 | SourceRef 引用、GroundingChunkAssembler 证据装配 | `app/rag/source/` |
| `guidance` | 3 | 推荐问题、引导话术生成 | `app/rag/guidance/` |
| `skill` | 3 | RAG 内置 Skill（术语归一化等） | `app/rag/skill/` |
| `eval` | 3 | 评测控制器、评测配置 | `tests/eval/` |

### 0.3 Python 版 vs Java 版 —— 升级点

| 维度 | Java 版现状 | Python 版改进 | 为什么更好 |
|------|------------|--------------|-----------|
| **Agent 编排** | AgentScope + ragent 框架，Agent 流程隐式嵌入 Pipeline | **LangGraph StateGraph** —— 显式 State + Node + Conditional Edge，可可视化 | 面试时直接展示 `graph.get_graph().draw_mermaid_png()`，每个节点职责清晰 |
| **异步模型** | CompletableFuture 嵌套，需要手动 join/orTimeout | **全链路 asyncio** —— async/await 原生异步，Python 3.11+ 原生并发 | 可读性 + 性能双优 |
| **数据校验** | Lombok + javax.validation，需要 Spring 容器支持 | **Pydantic v2** —— 独立可用的校验库，field_validator/model_validator | 脱离框架也能跑，单元测试更轻量 |
| **流式输出** | Spring SseEmitter + 手动事件包装 | **FastAPI + sse-starlette**，LangGraph `astream_events` 原生产出事件 | 框架自动识别 chain_start/chain_end/tool_start，SSE 事件类型更丰富 |
| **评测体系** | 自建 RAGEval 框架 | **RAGAS 四维度** + 自建 Hit@K/MRR，pip install 即用 | 行业标准评测，分数可对外宣称 |
| **管理后台** | Vue 前端 + 独立部署 | **FastAPI 自动 OpenAPI** + React Admin 可选 | 轻量起步，需要前端再扩展 |
| **模型熔断** | 手写 FirstPacketProbe + 降级 | **tenacity** 重试 + **pybreaker** 熔断装饰器 | Python 生态成熟库，比手写稳健 |
| **MCP 协议** | AgentScope MCP 实现 | **官方 mcp Python SDK** | 直接用官方实现，维护成本为零 |
| **Trace 追踪** | 手写 RagTraceContext + AOP | **LangSmith** 原生支持 + 可选 OpenTelemetry | LangSmith 是 LangChain 生态官方追踪工具 |
| **依赖管理** | Maven pom.xml 臃肿 | **uv + pyproject.toml** 极简 | uv 比 pip 快 10-100 倍 |

---

## 1. 技术栈全景

### 1.1 分层架构

```
┌─────────────────────────────────────────────────────────────┐
│                     接入层 (Web / API)                       │
│  FastAPI + sse-starlette + Pydantic v2 + OpenAPI             │
├─────────────────────────────────────────────────────────────┤
│                   Agent 编排层 (Core)                         │
│  LangGraph StateGraph + LangChain Tool + Checkpointer        │
├─────────────────────────────────────────────────────────────┤
│                   RAG 核心层                                   │
│  Parser → Ingestion Pipeline → Retrieval (三通道)           │
│  → Fusion + Rerank → Prompt + Generation → AnswerGuard      │
├─────────────────────────────────────────────────────────────┤
│                   Agent / MCP 层                              │
│  AgentScope 兼容 + 官方 mcp SDK + Tool Registry              │
├─────────────────────────────────────────────────────────────┤
│                   AI 基础设施                                  │
│  多模型路由 + 首包探测 + 熔断降级 + Embedding Factory         │
├─────────────────────────────────────────────────────────────┤
│                   数据层                                       │
│  Chroma/Milvus + Neo4j + PostgreSQL + Redis + Elasticsearch │
├─────────────────────────────────────────────────────────────┤
│                   系统层                                       │
│  用户认证 + RBAC + 审计日志 + 限流 + 幂等                     │
└─────────────────────────────────────────────────────────────┘
```

### 1.2 完整依赖清单

```toml
# pyproject.toml

[project]
name = "medical-research-rag"
version = "0.1.0"
requires-python = ">=3.11"

dependencies = [
    # ===== Agent 编排 =====
    "langgraph>=0.2.0",
    "langchain>=0.3.0",
    "langchain-core>=0.3.0",
    "langchain-deepseek>=0.2.0",
    "langchain-openai>=0.2.0",
    "langchain-community>=0.3.0",

    # ===== Pydantic 校验 =====
    "pydantic>=2.7.0",
    "pydantic-settings>=2.3.0",

    # ===== Web 服务 =====
    "fastapi>=0.110.0",
    "sse-starlette>=2.1.0",
    "uvicorn[standard]>=0.30.0",
    "python-multipart>=0.0.9",
    "jinja2>=3.1.3",          # 管理后台模板

    # ===== 向量数据库 =====
    "chromadb>=0.5.0",
    "pymilvus>=2.4.0",
    "qdrant-client>=1.9.0",

    # ===== 图数据库 =====
    "neo4j>=5.15.0",
    "py2neo>=2021.2.3",       # 备选

    # ===== 关键词检索 =====
    "elasticsearch>=8.13.0",
    "bm25s>=0.2.0",

    # ===== 文档解析 =====
    "pypdf>=5.0.0",
    "unstructured>=0.15.0",
    "unstructured[pdf]>=0.15.0",
    "pdfplumber>=0.11.0",
    "openpyxl>=3.1.0",        # Excel
    "python-docx>=1.1.0",     # Word
    "pillow>=10.3.0",         # 图片
    "pytesseract>=0.3.10",    # OCR

    # ===== Embedding / Rerank =====
    "sentence-transformers>=2.2.0",
    "flag-embedding>=1.2.0",  # BGE-M3 等中文模型
    "rank-bm25>=0.2.0",

    # ===== Embedding 服务封装 =====
    "text-embedding-3-large",

    # ===== 多模型管理 =====
    "tenacity>=8.3.0",        # 重试
    "pybreaker>=1.0.1",       # 熔断

    # ===== 数据库 =====
    "sqlalchemy>=2.0.30",
    "psycopg2-binary>=2.9.9", # PostgreSQL
    "alembic>=1.13.1",        # 迁移

    # ===== Redis =====
    "redis>=5.0.3",
    "hiredis>=2.3.2",

    # ===== 消息队列（可选，生产级扩展）=====
    # "rocketmq-client-python",
    # "celery>=5.3.6",

    # ===== MCP SDK =====
    "mcp>=1.0.0",             # 官方 MCP Python SDK

    # ===== 异步 =====
    "httpx>=0.27.0",
    "aiofiles>=24.1.0",
    "anyio>=4.3.0",

    # ===== 评测 =====
    "ragas>=0.2.0",
    "evaluate>=0.4.2",

    # ===== 工具 =====
    "python-dotenv>=1.0.1",
    "pyyaml>=6.0.1",
    "tqdm>=4.66.4",
    "orjson>=3.10.3",         # 高性能 JSON

    # ===== 认证 =====
    "python-jose[cryptography]>=3.3.0",
    "passlib[bcrypt]>=1.7.4",

    # ===== Trace / 日志 =====
    "langsmith>=0.1.0",
    "opentelemetry-sdk>=1.25.0",   # 可选
    "loguru>=0.7.2",

    # ===== 开发依赖 =====
    "pytest>=8.0.0",
    "pytest-asyncio>=0.23.0",
    "pytest-cov>=5.0.0",
    "ruff>=0.4.0",            # Linter + Formatter
    "mypy>=1.10.0",           # 类型检查
    "pre-commit>=3.7.0",
]

[project.optional-dependencies]
dev = [
    "debugpy>=1.9.0",
    "ipython>=8.24.0",
    "factory-boy>=3.3.0",    # 测试 fixtures
]
```

---

## 2. 目录结构（完整工程级）

```
Medical-Research-RAG/
├── pyproject.toml
├── README.md
├── .env.example
├── .gitignore
├── .pre-commit-config.yaml
├── ruff.toml
├── mypy.ini
├── alembic.ini                        # 数据库迁移配置
│
├── data/                              # 静态资源（从 yiliaoRAG 迁移）
│   ├── medical_terms.json             # 182 条同义词归一化表
│   ├── cypher_templates.py            # 7 条图谱查询模板
│   ├── graph_schema.yaml              # 图谱实体/关系 Schema
│   ├── guard_keywords.json            # 高风险关键词 + 域关键词
│   ├── intent_routes.json             # 意图 → 检索通道路由
│   ├── prompt_templates/              # RAG Prompt 模板
│   │   ├── system_rag.md
│   │   ├── evidence_binding.md
│   │   ├── normalization.md
│   │   └── answer_guard.md
│   └── test_docs/                     # 测试用文献
│
├── app/                               # ===== 主应用 =====
│   ├── __init__.py
│   ├── main.py                        # FastAPI 入口
│   ├── config.py                      # Pydantic Settings
│   │
│   ├── core/                          # ===== framework 模块（对标 yiliaoRAG/framework）=====
│   │   ├── __init__.py
│   │   ├── entities.py                # RetrievedChunk / GroundingChunk / ChatMessage / ChatRequest
│   │   ├── exceptions.py              # Result 包装 + ClientException / ServiceException
│   │   ├── result.py                   # Result[T] 统一返回包装
│   │   ├── sse.py                     # SSE 事件格式化 + StreamTaskManager
│   │   ├── trace.py                    # RagTraceContext / RagTraceNode / LangSmith 集成
│   │   ├── idempotent.py              # 幂等装饰器（对标 IdempotentConsume）
│   │   ├── rate_limiter.py            # 公平分布式限流（对标 FairDistributedRateLimiter）
│   │   ├── id_generator.py            # Snowflake ID 生成
│   │   └── db.py                      # SQLAlchemy 引擎 + Session 管理
│   │
│   ├── infra/                         # ===== infra-ai 模块（对标 yiliaoRAG/infra-ai）=====
│   │   ├── __init__.py
│   │   ├── model_manager.py           # 多模型档位管理 + 路由
│   │   ├── first_packet_probe.py      # 首包探测 + Timeout 检测
│   │   ├── circuit_breaker.py         # tenacity + pybreaker 熔断降级
│   │   ├── embedding_factory.py       # Embedding 服务封装（bge-m3 / text-embedding-3-large）
│   │   ├── rerank_factory.py          # Rerank 服务封装（bge-reranker-v2-m3 / 自定义）
│   │   └── llm_factory.py             # LLM 实例工厂（DeepSeek / OpenAI / 本地模型）
│   │
│   ├── rag/                           # ===== rag 模块（对标 yiliaoRAG/rag）=====
│   │   ├── __init__.py
│   │   │
│   │   ├── parser/                    # 文档解析器
│   │   │   ├── __init__.py
│   │   │   ├── base.py                # DocumentParser 抽象基类
│   │   │   ├── registry.py            # ParserRegistry 注册中心
│   │   │   ├── tika_parser.py         # Tika 通用解析（pypdf + pdfplumber）
│   │   │   ├── mineru_parser.py        # MinerU 论文解析（远程服务调用）
│   │   │   ├── excel_parser.py        # Excel 表格解析
│   │   │   ├── csv_parser.py          # CSV 解析
│   │   │   ├── markdown_parser.py     # Markdown 解析
│   │   │   └── image_parser.py        # OCR 图片解析（pytesseract）
│   │   │
│   │   ├── ingestion/                 # 入库 Pipeline
│   │   │   ├── __init__.py
│   │   │   ├── pipeline.py            # IngestionEngine 可编排管线
│   │   │   ├── context.py             # IngestionContext + StructuredDocument + NodeResult
│   │   │   ├── nodes/                 # 管线节点（对标 Java 的 Fetcher/Parser/Chunker/Enhancer/Enricher/Indexer）
│   │   │   │   ├── __init__.py
│   │   │   │   ├── fetcher.py         # 文档获取（本地/飞书/HTTP URL）
│   │   │   │   ├── parser.py          # 解析节点
│   │   │   │   ├── chunker.py         # 分块节点（1024 token + overlap 200）
│   │   │   │   ├── enhancer.py        # 增强节点（Prompt 增强）
│   │   │   │   ├── enricher.py        # 丰富节点（LLM 补充描述）
│   │   │   │   └── indexer.py         # 索引节点（向量化 + 入库）
│   │   │   ├── pipeline_service.py    # 管线 CRUD 服务
│   │   │   └── task_service.py         # 入库任务服务（异步执行）
│   │   │
│   │   ├── retriever/                 # 检索通道
│   │   │   ├── __init__.py
│   │   │   ├── base.py                # RetrievalChannel 抽象基类
│   │   │   ├── vector.py              # 向量通道（Chroma/Milvus/Qdrant）
│   │   │   ├── keyword.py             # 关键词通道（ES / BM25）
│   │   │   ├── graph.py               # 医学图谱通道（Neo4j）
│   │   │   ├── lightrag_graph.py       # LightRAG 自动图谱通道（可选）
│   │   │   ├── fusion.py              # 加权 RRF 融合
│   │   │   ├── rerank.py              # 重排后处理
│   │   │   ├── dedup.py               # 去重
│   │   │   └── guard.py               # 证据门控（evidence_gate）
│   │   │
│   │   ├── intent/                    # 意图识别
│   │   │   ├── __init__.py
│   │   │   ├── router.py              # 意图树路由
│   │   │   ├── clarifier.py           # 澄清引导
│   │   │   └── fuzzy_judge.py         # LLM 模糊意图判定
│   │   │
│   │   ├── rewrite/                   # 问题理解
│   │   │   ├── __init__.py
│   │   │   ├── query_rewriter.py      # 问题重写
│   │   │   └── subquestion_splitter.py # 子问题拆分
│   │   │
│   │   ├── medical/                   # 医学领域特化
│   │   │   ├── __init__.py
│   │   │   ├── term_normalizer.py     # MedicalTermNormalizer（规则表优先 → LLM 兜底）
│   │   │   ├── answer_guard.py        # MedicalAnswerGuard（三重拒答）
│   │   │   ├── graph_channel.py       # MedicalGraphSearchChannel（dispatchByEntity）
│   │   │   └── synonym_expander.py    # 同义词扩展工具
│   │   │
│   │   ├── prompt/                    # Prompt 管理
│   │   │   ├── __init__.py
│   │   │   ├── loader.py              # 模板加载（Jinja2）
│   │   │   ├── formatter.py           # 上下文格式化
│   │   │   └── slot_manager.py        # Agent Prompt Slot
│   │   │
│   │   ├── memory/                    # 会话记忆
│   │   │   ├── __init__.py
│   │   │   ├── conversation_memory.py # 最近 N 轮记忆
│   │   │   ├── summary_service.py     # 持久化摘要
│   │   │   └── entity_memory.py       # 实体记忆
│   │   │
│   │   ├── source/                    # 证据引用
│   │   │   ├── __init__.py
│   │   │   ├── source_ref.py          # SourceRef 引用数据结构
│   │   │   └── grounding_assembler.py # GroundingChunkAssembler 证据装配
│   │   │
│   │   ├── guidance/                  # 推荐引导
│   │   │   ├── __init__.py
│   │   │   └── recommended_questions.py # 推荐问题生成
│   │   │
│   │   ├── generation/                # LLM 生成
│   │   │   ├── __init__.py
│   │   │   ├── generator.py           # RAG 生成（Prompt + Evidence → Answer）
│   │   │   ├── streaming.py           # 流式生成 + 中间思考日志
│   │   │   └── citation_markup.py     # CitationMarkup 引用标注
│   │   │
│   │   └── service/                   # RAG 业务服务层
│   │       ├── __init__.py
│   │       ├── chat_service.py        # RAGChatService（主入口）
│   │       ├── stream_pipeline.py     # StreamChatPipeline（流式管线）
│   │       ├── stream_context.py      # StreamChatContext
│   │       ├── file_storage.py        # FileStorageService（文档上传）
│   │       ├── conversation_service.py # 会话管理
│   │       ├── query_term_admin.py    # QueryTermMappingAdminService
│   │       └── agent_profile_admin.py # AgentProfileAdminService
│   │
│   ├── agent/                         # ===== agent 模块（对标 yiliaoRAG/agent）=====
│   │   ├── __init__.py
│   │   ├── state.py                   # AgentState + GraphState TypedDict
│   │   ├── tool/                      # Tool 实现
│   │   │   ├── __init__.py
│   │   │   ├── base.py                # AgentTool 抽象基类
│   │   │   ├── registry.py            # ToolRegistry 注册中心
│   │   │   ├── medical_tools.py       # 医学领域工具（expand_terms / normalize_metric / validate_evidence）
│   │   │   └── graph_tools.py         # 图谱查询工具
│   │   ├── skill/                     # Skill 注册
│   │   │   ├── __init__.py
│   │   │   ├── registry.py            # AgentSkillRegistry
│   │   │   └── cache.py               # AgentSkillCacheManager
│   │   ├── memory/                    # Agent 记忆增强
│   │   │   ├── __init__.py
│   │   │   └── enhancement.py         # ConversationMemoryEnhancer
│   │   ├── confirm/                   # 人在回路
│   │   │   ├── __init__.py
│   │   │   └── human_in_loop.py       # AgentConfirm / 审批流程
│   │   ├── graph/                     # LangGraph 核心编排
│   │   │   ├── __init__.py
│   │   │   ├── build.py               # StateGraph 组装逻辑
│   │   │   ├── nodes.py               # 所有 Graph Node 函数
│   │   │   ├── edges.py               # Conditional Edge 判定
│   │   │   └── run.py                 # 图执行入口（同步/异步/流式）
│   │   └── trace/                     # Agent Trace
│   │       ├── __init__.py
│   │       └── execution_trace.py     # AgentTrace / 执行路径记录
│   │
│   ├── mcp/                           # ===== mcp-server 模块（对标 yiliaoRAG/mcp-server）=====
│   │   ├── __init__.py
│   │   ├── server.py                  # MCP Server 启动入口
│   │   ├── tool_registry.py           # Tool 注册（对标 Java MCP Tool 注册）
│   │   ├── resource_registry.py       # Resource 注册
│   │   ├── prompt_registry.py         # Prompt 注册
│   │   └── handlers/                  # MCP 请求处理器
│   │       ├── __init__.py
│   │       ├── list_tools.py
│   │       ├── call_tool.py
│   │       ├── list_resources.py
│   │       └── read_resource.py
│   │
│   ├── system/                        # ===== system 模块（对标 yiliaoRAG/system）=====
│   │   ├── __init__.py
│   │   ├── auth/
│   │   │   ├── __init__.py
│   │   │   ├── jwt.py                 # JWT Token 签发 + 验证
│   │   │   ├── password.py            # bcrypt 密码哈希
│   │   │   └── deps.py                # FastAPI 认证依赖
│   │   ├── rbac/
│   │   │   ├── __init__.py
│   │   │   ├── models.py              # Role / Permission / UserRole
│   │   │   └── service.py             # RBAC 权限检查
│   │   ├── audit.py                   # 审计日志装饰器
│   │   └── dao/                       # 数据访问层
│   │       ├── __init__.py
│   │       ├── base.py                # Base DAO
│   │       ├── user_dao.py
│   │       ├── conversation_dao.py
│   │       ├── message_dao.py
│   │       ├── trace_dao.py
│   │       └── feedback_dao.py
│   │
│   ├── api/                           # ===== HTTP API 层 =====
│   │   ├── __init__.py
│   │   ├── deps.py                    # 公共依赖注入
│   │   ├── schemas/                   # Pydantic 请求/响应 Schema
│   │   │   ├── __init__.py
│   │   │   ├── chat.py
│   │   │   ├── ingestion.py
│   │   │   ├── conversation.py
│   │   │   ├── eval.py
│   │   │   ├── tool.py
│   │   │   └── admin.py
│   │   ├── v1/
│   │   │   ├── __init__.py
│   │   │   ├── chat.py                # /api/v1/chat + SSE
│   │   │   ├── conversation.py        # /api/v1/conversations
│   │   │   ├── ingestion.py           # /api/v1/ingestion/pipelines + tasks
│   │   │   ├── eval.py                # /api/v1/eval
│   │   │   ├── auth.py                # /api/v1/auth/login + register
│   │   │   ├── admin/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── agent_profile.py
│   │   │   │   ├── query_term.py
│   │   │   │   ├── file_storage.py
│   │   │   │   └── trace.py
│   │   │   └── tools.py               # /api/v1/tools
│   │   └── mcp_routes.py              # MCP HTTP/SSE 路由
│   │
│   └── alembic/                       # ===== 数据库迁移 =====
│       └── versions/
│
├── tests/                             # ===== 测试 =====
│   ├── __init__.py
│   ├── conftest.py                    # pytest fixtures
│   ├── test_core/
│   │   ├── test_result.py
│   │   ├── test_exceptions.py
│   │   └── test_idempotent.py
│   ├── test_rag/
│   │   ├── test_normalizer.py
│   │   ├── test_answer_guard.py
│   │   ├── test_fusion.py
│   │   ├── test_rerank.py
│   │   ├── test_pipeline.py
│   │   ├── test_parser.py
│   │   └── test_memory.py
│   ├── test_agent/
│   │   ├── test_graph_nodes.py
│   │   ├── test_graph_build.py
│   │   ├── test_tools.py
│   │   └── test_skill.py
│   ├── test_api/
│   │   ├── test_chat.py
│   │   ├── test_streaming.py
│   │   └── test_ingestion_api.py
│   ├── test_mcp/
│   │   └── test_mcp_server.py
│   └── eval/
│       ├── __init__.py
│       ├── eval_dataset.json          # 150 条评测集（从 yiliaoRAG 迁移）
│       ├── test_hit_metrics.py        # Hit@5, Recall@5, MRR
│       └── test_ragas.py              # RAGAS 四维度
│
└── scripts/
    ├── migrate_from_yiliaoRAG.py      # 一键迁移静态资源
    ├── ingest_docs.py                 # 批量入库脚本
    ├── eval_runner.py                 # 一键评测
    ├── demo.py                        # 快速 Demo
    ├── init_db.py                     # 数据库初始化 + Seed 数据
    └── seed_medical_terms.py          # 同义词表入库
```
---

## 3. LangGraph Agent 编排 —— 核心设计（对标 Java 版 AgentScope + Pipeline）

### 3.1 为什么 LangGraph 比 Java 版 AgentScope 更好

| 维度 | Java 版 AgentScope | Python 版 LangGraph | 优势 |
|------|-------------------|---------------------|------|
| 编排方式 | Pipeline 模式（线性或简单分支） | StateGraph + Node + Conditional Edge | 显式循环、嵌套图、可中断 |
| 状态管理 | AgentContext（手动 get/set） | TypedDict State + Annotated reducer | 类型安全、Reducer 自动合并 |
| 可视化 | 无（需要自己画） | graph.get_graph().draw_mermaid() | 一行出图 |
| 会话持久化 | Redis + ThreadId | Checkpointer（InMemory/Postgres/SQLite） | 原生支持 |
| 人在回路 | 无 | interrupt_before / interrupt_after | 原生支持 |
| 子图嵌套 | 无 | subgraph 模式 | 可组合 |

### 3.2 Graph State 定义（完整类型安全）

`python
# app/agent/state.py

from typing import TypedDict, Annotated, Literal
from operator import add
from pydantic import BaseModel, Field

class ResolvedTerm(BaseModel):
    alias: str
    standard: str
    entity_type: Literal["disease", "gene", "protein", "drug", "symptom", "biomarker"]
    source: Literal["dictionary", "llm"]
    confidence: float = Field(..., ge=0.0, le=1.0)

class RetrievedChunk(BaseModel):
    id: str
    text: str
    score: float
    source: Literal["vector", "keyword", "medical-graph", "lightrag-graph"]
    doc_name: str
    doc_id: str | None = None
    chunk_index: int | None = None
    pmids: list[str] = Field(default_factory=list)
    graph_path: str | None = None
    payload: dict | None = None

class GroundingChunk(BaseModel):
    """证据绑定后的 Chunk —— 带引用元数据"""
    chunk: RetrievedChunk
    citation_index: int
    in_answer: bool = True

class GuardResult(BaseModel):
    decision: Literal["pass", "high_risk", "out_of_domain", "no_evidence"]
    message: str | None = None
    matched_keywords: list[str] = Field(default_factory=list)

class Citation(BaseModel):
    citation_index: int
    source_type: Literal["document", "medical-graph", "lightrag-graph"]
    source_id: str
    source_display: str
    pmids: list[str] = Field(default_factory=list)
    graph_path: str | None = None

class GraphState(TypedDict, total=False):
    # === 输入 ===
    question: str
    thread_id: str | None
    user_id: str | None
    agent_profile: dict | None

    # === 前置 Guard ===
    guard_result: GuardResult | None

    # === 问题理解 ===
    normalized_question: str
    extracted_entities: list[ResolvedTerm]
    rewritten_questions: list[str]
    sub_questions: list[str]
    intent: str | None

    # === 检索通道结果（各通道独立字段 → all_chunks reducer 合并）===
    vector_chunks: list[RetrievedChunk]
    keyword_chunks: list[RetrievedChunk]
    graph_chunks: list[RetrievedChunk]
    lightrag_chunks: list[RetrievedChunk]
    all_chunks: Annotated[list[RetrievedChunk], add]

    # === 融合与重排 ===
    fused_chunks: list[RetrievedChunk]
    reranked_chunks: list[RetrievedChunk]
    deduplicated_chunks: list[RetrievedChunk]
    evidence_count: int

    # === 生成 ===
    prompt_used: str | None
    raw_answer: str | None
    grounded_answer: str | None
    citations: list[Citation]
    grounding_chunks: list[GroundingChunk]

    # === 后置 Guard ===
    post_guard_result: GuardResult | None
    final_decision: Literal["answer", "deny"] | None

    # === 执行元数据 ===
    reasoning_log: Annotated[list[str], add]
    tool_calls: Annotated[list[dict], add]
    tokens_used: dict | None
    latency_ms: dict | None
    error: str | None
`

### 3.3 完整 Agent 图编排

`
┌─────────────────────────────────────────────────────────────────┐
│                        ENTRY (START)                           │
│                              │                                  │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                    ① guard_check (前置守卫)                      │
│  高风险关键词 → DENY                                            │
│  域外问题 → DENY                                                │
└──────────────────────────────┬──────────────────────────────────┘
                               │ pass
┌──────────────────────────────▼──────────────────────────────────┐
│                    ② normalize (术语归一化)                       │
│  182条同义词表优先匹配 → LLM 兜底归一化                          │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                    ③ extract_entities (实体提取)                  │
│  提取 disease/gene/protein/drug/symptom/biomarker               │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                    ④ rewrite (问题重写)                          │
│  可选：问题重写 + 子问题拆分                                      │
└──────────────────────────────┬──────────────────────────────────┘
                               │
         ┌─────────────────────┼─────────────────────┐
         ▼                     ▼                     ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│ ⑤ vector_retrieve│ │ ⑥ keyword_retrieve│ │ ⑦ graph_retrieve │
│ 向量通道          │ │ ES/BM25 通道      │ │ Neo4j 医学图谱    │
│                 │ │                 │ │ (dispatchByEntity)│
└────────┬────────┘ └────────┬────────┘ └────────┬────────┘
         │                  │                  │
         └──────────────────┼──────────────────┘
                            │ all_chunks reducer 自动合并
┌───────────────────────────▼──────────────────────────────────────┐
│                      ⑧ fusion (RRF 融合)                        │
│ 权重：vector=1.0, keyword=0.8, medical-graph=1.2               │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│                      ⑨ rerank (重排)                             │
│ bge-reranker-v2-m3 → Top-15                                      │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│                   ⑩ deduplicate (去重)                           │
│ 基于 chunk 内容相似度                                            │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│               ⑪ evidence_gate (证据门控)                          │
│ evidence_count == 0 → DENY_NO_EVIDENCE                           │
└───────────────────────────┬──────────────────────────────────────┘
                            │ has evidence
┌───────────────────────────▼──────────────────────────────────────┐
│              ⑫ prompt_build (Prompt 构建)                         │
│ 证据绑定 Prompt + 引用占位符                                      │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│              ⑬ generate (LLM 生成)                               │
│ 强制每条结论标注 PMID 或图谱路径引用                               │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│         ⑭ citation_assemble (引用装配)                             │
│ 解析 LLM 输出中的 [PMID:xxx] [GRAPH:xxx] 引用标记                 │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│           ⑮ answer_guard (后置可信守卫)                            │
│ 二次校验：幻觉检测 + 高风险拒答                                    │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│         ⑯ response_assemble (最终响应组装)                         │
│ 填充 citations / grounding_chunks / reasoning_log                 │
└───────────────────────────┬──────────────────────────────────────┘
                            │
                            ▼
                          END
`

### 3.4 Conditional Edge 实现

`python
# app/agent/graph/edges.py

def after_guard(state: GraphState) -> str:
    decision = state.get("guard_result", {}).decision if state.get("guard_result") else "pass"
    if decision != "pass":
        return "deny"
    return "continue"

def after_retrieval_parallel(state: GraphState) -> list[str]:
    """并行分发——始终走 vector + keyword + graph 三个通道"""
    return ["vector_retrieve", "keyword_retrieve", "graph_retrieve"]

def after_evidence_gate(state: GraphState) -> str:
    if state.get("evidence_count", 0) == 0:
        return "deny_no_evidence"
    return "generate"

def after_post_guard(state: GraphState) -> str:
    decision = state.get("post_guard_result", {}).decision if state.get("post_guard_result") else "pass"
    if decision in ("high_risk", "out_of_domain"):
        return "deny"
    return "finalize"
`

### 3.5 图组装代码

`python
# app/agent/graph/build.py

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

def build_agent_graph() -> CompiledGraph:
    builder = StateGraph(GraphState)

    # 注册所有节点
    builder.add_node("guard_check", guard_check_node)
    builder.add_node("normalize", normalize_node)
    builder.add_node("extract_entities", extract_entities_node)
    builder.add_node("rewrite", rewrite_node)
    builder.add_node("vector_retrieve", vector_retrieve_node)
    builder.add_node("keyword_retrieve", keyword_retrieve_node)
    builder.add_node("graph_retrieve", graph_retrieve_node)
    builder.add_node("fusion", fusion_node)
    builder.add_node("rerank", rerank_node)
    builder.add_node("deduplicate", deduplicate_node)
    builder.add_node("evidence_gate", evidence_gate_node)
    builder.add_node("prompt_build", prompt_build_node)
    builder.add_node("generate", generate_node)
    builder.add_node("citation_assemble", citation_assemble_node)
    builder.add_node("answer_guard", answer_guard_node)
    builder.add_node("response_assemble", response_assemble_node)

    # 入口
    builder.set_entry_point("guard_check")

    # 条件边
    builder.add_conditional_edges("guard_check", after_guard, {
        "deny": END,
        "continue": "normalize",
    })

    # 线性链路 → 并行召回
    builder.add_edge("normalize", "extract_entities")
    builder.add_edge("extract_entities", "rewrite")
    builder.add_edge("rewrite", "vector_retrieve")
    builder.add_edge("rewrite", "keyword_retrieve")
    builder.add_edge("rewrite", "graph_retrieve")

    # 等待三通道全部完成
    builder.add_edge(["vector_retrieve", "keyword_retrieve", "graph_retrieve"], "fusion")

    # 融合 → 重排 → 去重 → 证据门控
    builder.add_edge("fusion", "rerank")
    builder.add_edge("rerank", "deduplicate")
    builder.add_edge("deduplicate", "evidence_gate")

    builder.add_conditional_edges("evidence_gate", after_evidence_gate, {
        "deny_no_evidence": END,
        "generate": "prompt_build",
    })

    # 生成链路
    builder.add_edge("prompt_build", "generate")
    builder.add_edge("generate", "citation_assemble")
    builder.add_edge("citation_assemble", "answer_guard")

    builder.add_conditional_edges("answer_guard", after_post_guard, {
        "deny": END,
        "finalize": "response_assemble",
    })

    builder.add_edge("response_assemble", END)

    # Checkpointer 用于会话持久化
    checkpointer = MemorySaver()

    return builder.compile(checkpointer=checkpointer)
`


---

## 4. 核心模块实现要点

### 4.1 RAG 核心模块

#### 4.1.1 文档解析器（parser/）

对标 Java 版 core/parser/，用 Python 原生库重写：

| Java 解析器 | Python 对应 | 实现要点 |
|------------|------------|---------|
| TikaDocumentParser | 	ika_parser.py | pypdf + pdfplumber 组合，文本用 pypdf，表格用 pdfplumber |
| MinerUDocumentParser | mineru_parser.py | HTTP 调用 MinerU 远程服务，轮询等待结果（对标 Java 的 MinerUPollingExecutor）|
| ExcelDocumentParser | excel_parser.py | openpyxl 读取，处理超链接（对标 Java 的 ExcelHyperlinkResolver）|
| CsvDocumentParser | csv_parser.py | Python csv module 原生解析 |
| MarkdownDocumentParser | markdown_parser.py | markdown + BeautifulSoup 处理 |
| ImageDocumentParser | image_parser.py | pytesseract OCR + Pillow 图片预处理 |

`python
# app/rag/parser/base.py

from abc import ABC, abstractmethod
from pydantic import BaseModel, Field

class ParsedDocument(BaseModel):
    doc_id: str
    doc_name: str
    doc_type: Literal["pdf", "docx", "excel", "csv", "markdown", "image"]
    blocks: list[Block]                    # 对标 Java 的 Block（Paragraph/Table/Image）
    metadata: dict = Field(default_factory=dict)
    full_text: str = ""
    parse_time_ms: float = 0

class DocumentParser(ABC):
    @abstractmethod
    async def parse(self, source: DocumentSource) -> ParsedDocument: ...

class ParserRegistry:
    _registry: dict[str, type[DocumentParser]] = {}

    @classmethod
    def register(cls, doc_type: str):
        def decorator(parser_cls: type[DocumentParser]):
            cls._registry[doc_type] = parser_cls
            return parser_cls
        return decorator

    @classmethod
    def get(cls, doc_type: str) -> DocumentParser:
        return cls._registry[doc_type]()
`

#### 4.1.2 入库 Pipeline（ingestion/）

对标 Java 版 ingestion/ 管线引擎，Python 版用 asyncio + 可编排节点：

`python
# app/rag/ingestion/pipeline.py

class IngestionNode(ABC):
    """管线节点抽象基类 —— 对标 Java 的 IngestionNode"""
    @abstractmethod
    async def execute(self, ctx: IngestionContext) -> NodeResult: ...

class IngestionEngine:
    """可编排管线引擎 —— 对标 Java 的 IngestionEngine"""

    def __init__(self, nodes: list[IngestionNode], max_workers: int = 4):
        self.nodes = nodes
        self.semaphore = asyncio.Semaphore(max_workers)

    async def run(self, sources: list[DocumentSource]) -> list[IngestionResult]:
        """并行处理多个文档"""
        tasks = [self._run_single(source) for source in sources]
        return await asyncio.gather(*tasks, return_exceptions=True)

    async def _run_single(self, source: DocumentSource) -> IngestionResult:
        async with self.semaphore:
            ctx = IngestionContext(source=source)
            for node in self.nodes:
                try:
                    result = await node.execute(ctx)
                    ctx.node_results[node.name] = result
                    if result.status == "failed":
                        ctx.status = "failed"
                        break
                except Exception as e:
                    ctx.status = "failed"
                    ctx.error = str(e)
                    break
            return IngestionResult.from_context(ctx)
`

#### 4.1.3 检索融合（retriever/）

对标 Java 版 etrieval/ 多通道融合：

`python
# app/rag/retriever/fusion.py

class WeightedRRF:
    """加权 RRF 融合 —— 对标 Java 的 RRF 实现"""

    def __init__(self, weights: dict[str, float] | None = None, k: int = 60):
        self.weights = weights or {
            "vector": 1.0,
            "keyword": 0.8,
            "medical-graph": 1.2,
            "lightrag-graph": 1.0,
        }
        self.k = k

    async def fuse(
        self,
        chunk_groups: dict[str, list[RetrievedChunk]],
        top_k: int = 20,
    ) -> list[RetrievedChunk]:
        """多通道 RRF 融合"""
        scores: dict[str, float] = defaultdict(float)
        chunk_map: dict[str, RetrievedChunk] = {}

        for source, chunks in chunk_groups.items():
            weight = self.weights.get(source, 1.0)
            for rank, chunk in enumerate(chunks):
                scores[chunk.id] += weight / (self.k + rank + 1)
                chunk_map[chunk.id] = chunk

        sorted_ids = sorted(scores, key=scores.get, reverse=True)
        return [chunk_map[cid] for cid in sorted_ids[:top_k]]
`

#### 4.1.4 医学领域特化（medical/）

对标 Java 版 medical/ 包的核心逻辑：

`python
# app/rag/medical/term_normalizer.py

class MedicalTermNormalizer:
    """医学术语归一化 —— 规则表优先 → LLM 兜底"""

    def __init__(self, dictionary_path: str = "data/medical_terms.json", llm_client: AsyncLLM | None = None):
        self.dictionary = self._load_dictionary(dictionary_path)
        self.llm_client = llm_client

    async def normalize(self, text: str) -> NormalizationResult:
        """归一化主入口"""
        result = await self._rule_based_normalize(text)
        if result.changed:
            return result

        if self.llm_client:
            llm_result = await self._llm_fallback_normalize(text)
            if llm_result.changed:
                return llm_result

        return NormalizationResult(normalized_text=text, changed=False, resolved_terms=[])

    async def _rule_based_normalize(self, text: str) -> NormalizationResult:
        """182 条同义词表匹配 —— 对标 Java MedicalTermNormalizer 的规则优先"""
        resolved: list[ResolvedTerm] = []
        normalized = text

        for alias, standard in self.dictionary.items():
            if alias.lower() in normalized.lower():
                normalized = normalized.replace(alias, standard)
                resolved.append(ResolvedTerm(
                    alias=alias,
                    standard=standard,
                    entity_type=standard.get("entity_type", "unknown"),
                    source="dictionary",
                    confidence=1.0,
                ))

        return NormalizationResult(
            normalized_text=normalized,
            changed=bool(resolved),
            resolved_terms=resolved,
        )
`

`python
# app/rag/medical/answer_guard.py

class MedicalAnswerGuard:
    """医疗可信守卫 —— 三重拒答（对标 Java MedicalAnswerGuard）"""

    HIGH_RISK_KEYWORDS = {
        "剂量", "处方", "手术", "化疗方案",
        "medication dose", "prescription", "surgery",
    }

    DOMAIN_KEYWORDS = {
        "帕金森", "Parkinson", "PD",
        "阿尔茨海默", "Alzheimer", "AD",
        "tau蛋白", "α-突触核蛋白", "alpha-synuclein",
        "LRRK2", "GBA", "PRKN", "PINK1", "DJ1",
    }

    async def check(self, question: str, is_pre_guard: bool = True) -> GuardResult:
        """Guard 检查主入口"""
        hit_risk = self._match_high_risk(question)
        if hit_risk:
            return GuardResult(
                decision="high_risk",
                message=self._build_high_risk_denial(hit_risk),
                matched_keywords=hit_risk,
            )

        if is_pre_guard:
            hit_domain = self._match_domain(question)
            if not hit_domain:
                return GuardResult(
                    decision="out_of_domain",
                    message="抱歉，我目前仅能回答神经退行性疾病相关的医学知识问题...",
                )

        return GuardResult(decision="pass")
`

### 4.2 Agent 工具与 Skill

对标 Java 版 gent/tool/ + gent/skill/：

`python
# app/agent/tool/medical_tools.py

from langchain_core.tools import tool

@tool
async def expand_medical_terms(text: str) -> dict:
    """医学术语同义词扩展工具
    把输入文本中的医学术语扩展为同义词列表，用于 Query Expansion
    """
    expanded = normalizer.get_all_synonyms(text)
    return {
        "original": text,
        "expanded_terms": expanded,
        "expanded_query": " OR ".join(expanded) if len(expanded) > 1 else expanded[0],
    }

@tool
async def normalize_metric_description(description: str) -> dict:
    """医学指标归一化工具
    把非标准的指标描述转为结构化的标准名 + 数值 + 单位
    例: "左旋多巴 200mg 每天三次" → {"metric": "左旋多巴", "dose": 200, "unit": "mg", "frequency": "tid"}
    """
    return metric_parser.parse(description)

@tool
async def validate_evidence_support(claim: str, evidence_texts: list[str]) -> dict:
    """结果校验工具
    检查 claim 是否被 evidence_texts 中的证据支持
    """
    return await llm_judge.claim_verdict(claim, evidence_texts)
`

### 4.3 MCP Server（对标 Java mcp-server 模块）

用官方 mcp Python SDK 实现，比 Java 版维护成本低得多：

`python
# app/mcp/server.py

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("medical-research-rag")

# 注册医学工具
@mcp.tool()
async def expand_medical_terms_mcp(text: str) -> dict:
    return await expand_medical_terms.ainvoke({"text": text})

@mcp.tool()
async def query_medical_graph(term: str, depth: int = 2) -> dict:
    return await graph_channel.query(term, depth)

# 注册资源
@mcp.resource("medical://{term}/terms")
async def get_term_synonyms(term: str) -> str:
    terms = normalizer.get_synonyms(term)
    return json.dumps(terms, ensure_ascii=False, indent=2)

@mcp.resource("medical://disease/{name}/genetic-links")
async def get_genetic_links(name: str) -> str:
    result = await graph_channel.query(f"Disease: {name}", depth=3)
    return json.dumps(result, ensure_ascii=False, indent=2)

# 注册 Prompt 模板
@mcp.prompt()
def eligibility_criteria_parser(raw_text: str) -> str:
    return f"""你是临床研究纳排条件解析专家。请从以下文本中逐条提取纳排条件：

{raw_text}

请按以下结构输出：
1. 每条条件独立成项
2. 标注"纳入"或"排除"
3. 标注对应的医学术语（如疾病名、基因名、蛋白名）
4. 如果有数值指标，结构化提取（名称 + 阈值）"""

def run_mcp_server(host: str = "0.0.0.0", port: int = 8001):
    mcp.run(transport="sse", host=host, port=port)
`

### 4.4 FastAPI API 设计

#### 4.4.1 SSE 流式端点

`python
# app/api/v1/chat.py

@router.post("/chat")
async def chat(req: ChatRequest, graph: CompiledGraph = Depends(get_agent_graph)):
    """非流式对话"""
    config = {"configurable": {"thread_id": req.thread_id or str(uuid4())}}
    result = await graph.ainvoke(
        {"question": req.question, "user_id": req.user_id},
        config,
    )
    return ChatResponse(
        answer=result.get("grounded_answer") or result.get("raw_answer", ""),
        citations=result.get("citations", []),
        reasoning_log=result.get("reasoning_log", []),
        tokens_used=result.get("tokens_used"),
        latency_ms=result.get("latency_ms"),
    )

@router.post("/chat/stream")
async def chat_stream(req: ChatRequest, graph: CompiledGraph = Depends(get_agent_graph)):
    """SSE 流式对话 —— 对标 Java 的 StreamChatPipeline"""

    async def event_generator():
        config = {"configurable": {"thread_id": req.thread_id or str(uuid4())}}

        async for event in graph.astream_events(
            {"question": req.question, "user_id": req.user_id},
            config,
            version="v2",
        ):
            kind = event.get("event")
            name = event.get("name")
            data = event.get("data", {})

            if kind == "on_chain_start":
                yield sse_event("node_start", {"node": name, "timestamp": time.time()})

            elif kind == "on_chain_end":
                if name in GENERATION_NODES:
                    yield sse_event("node_end", {
                        "node": name,
                        "summary": _summarize_node_output(name, data.get("output", {})),
                    })

            elif kind == "on_chat_model_stream":
                token = data.get("chunk", {}).get("content", "")
                if token:
                    yield sse_event("token", token)

            elif kind == "on_tool_start":
                yield sse_event("tool_start", {"tool": name, "input": data.get("input")})

            elif kind == "on_tool_end":
                yield sse_event("tool_end", {
                    "tool": name,
                    "output_summary": _summarize_tool_output(name, data.get("output")),
                })

            elif kind == "on_chain_end" and name == "response_assemble":
                yield sse_event("final", {
                    "answer": data.get("grounded_answer") or data.get("raw_answer", ""),
                    "citations": data.get("citations", []),
                    "reasoning_log": data.get("reasoning_log", []),
                    "tokens_used": data.get("tokens_used"),
                    "latency_ms": data.get("latency_ms"),
                })

            elif kind == "on_error":
                yield sse_event("error", {"message": str(data), "node": name})

    return EventSourceResponse(event_generator())
`

#### 4.4.2 SSE 事件类型（7 种完整定义）

| 事件名 | 触发时机 | payload |
|--------|---------|---------|
| 
ode_start | LangGraph 节点开始执行 | {node, timestamp} |
| 
ode_end | LangGraph 节点执行完成 | {node, summary} |
| 	oken | LLM 增量 token 输出 | 纯文本 |
| 	ool_start | Tool 开始调用 | {tool, input} |
| 	ool_end | Tool 调用完成 | {tool, output_summary} |
| inal | 完整答案 + 引用 + 日志 | {answer, citations, reasoning_log, tokens_used, latency_ms} |
| error | 执行异常 | {message, node} |

### 4.5 系统层

#### 4.5.1 用户认证 + RBAC

`python
# app/system/auth/jwt.py

class JWTAuth:
    """JWT Token 签发与验证 —— 对标 Java SaToken"""

    def __init__(self, secret: str, algorithm: str = "HS256", expire_hours: int = 24):
        self.secret = secret
        self.algorithm = algorithm
        self.expire_hours = expire_hours

    def create_access_token(self, user_id: str, roles: list[str]) -> str:
        payload = {
            "sub": user_id,
            "roles": roles,
            "exp": datetime.utcnow() + timedelta(hours=self.expire_hours),
            "iat": datetime.utcnow(),
        }
        return jwt.encode(payload, self.secret, algorithm=self.algorithm)

    def verify_token(self, token: str) -> dict:
        try:
            return jwt.decode(token, self.secret, algorithms=[self.algorithm])
        except jwt.ExpiredSignatureError:
            raise AuthenticationError("Token 已过期")
        except jwt.InvalidTokenError:
            raise AuthenticationError("无效 Token")
`

#### 4.5.2 限流 + 幂等

`python
# app/core/rate_limiter.py

class TokenBucketRateLimiter:
    """令牌桶限流 —— 对标 Java FairDistributedRateLimiter"""

    def __init__(self, redis_client: redis.Redis, key_prefix: str = "rl:"):
        self.redis = redis_client
        self.prefix = key_prefix

    async def acquire(self, user_id: str, capacity: int = 100, refill_rate: float = 10.0) -> bool:
        """令牌桶获取"""
        key = f"{self.prefix}{user_id}"
        now = time.time()
        pipe = self.redis.pipeline()
        pipe.hget(key, "tokens")
        pipe.hget(key, "last_refill")
        tokens_str, last_refill_str = await pipe.execute()

        tokens = float(tokens_str) if tokens_str else capacity
        last_refill = float(last_refill_str) if last_refill_str else now

        elapsed = now - last_refill
        tokens = min(capacity, tokens + elapsed * refill_rate)

        if tokens >= 1:
            tokens -= 1
            pipe = self.redis.pipeline()
            pipe.hset(key, mapping={"tokens": tokens, "last_refill": now})
            pipe.expire(key, 3600)
            await pipe.execute()
            return True
        return False
`

---

## 5. 配置与部署

### 5.1 完整 .env 模板

`env
# ===== 应用配置 =====
APP_NAME=medical-research-rag
APP_VERSION=0.1.0
APP_ENV=dev          # dev / staging / prod
APP_PORT=8000
DEBUG=true

# ===== JWT 认证 =====
JWT_SECRET=your-256-bit-secret
JWT_ALGORITHM=HS256
JWT_EXPIRE_HOURS=24

# ===== LLM 配置 =====
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=sk-xxx
DEEPSEEK_MODEL=deepseek-chat
DEEPSEEK_MODEL_R1=deepseek-reasoner
LLM_TIMEOUT=30
LLM_MAX_RETRIES=3

# ===== Embedding 配置 =====
EMBEDDING_MODEL=bge-m3
EMBEDDING_DIM=1024
EMBEDDING_PROVIDER=local   # local / openai / deepseek

# ===== Rerank 配置 =====
RERANK_MODEL=bge-reranker-v2-m3
RERANK_PROVIDER=local

# ===== 向量库 =====
VECTOR_STORE=chroma        # chroma / milvus / qdrant
CHROMA_PERSIST_DIR=./data/chroma
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_USER=root
MILVUS_PASSWORD=xxx
COLLECTION_NAME=medical_docs

# ===== 医学图谱 =====
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=xxx
NEO4J_DATABASE=neo4j

# ===== 关键词检索 =====
ES_HOST=localhost:9200
BM25_INDEX=medical-docs-bm25

# ===== 关系型数据库 =====
DB_HOST=localhost
DB_PORT=5432
DB_NAME=medical_rag
DB_USER=postgres
DB_PASSWORD=xxx
DATABASE_URL=postgresql://postgres:xxx@localhost:5432/medical_rag

# ===== Redis =====
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_PASSWORD=
REDIS_DB=0

# ===== MinerU 远程解析 =====
MINERU_ENDPOINT=http://localhost:8848
MINERU_API_KEY=

# ===== Trace / LangSmith =====
LANGSMITH_API_KEY=
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=medical-research-rag

# ===== 限流 =====
RATE_LIMIT_CAPACITY=100
RATE_LIMIT_REFILL_RATE=10

# ===== 日志 =====
LOG_LEVEL=INFO
LOG_FILE=./logs/app.log
`

### 5.2 Python 版 vs Java 版 配置差异

| 配置项 | Java 版位置 | Python 版 | 差异说明 |
|--------|------------|-----------|---------|
| LLM | Spring Boot application.yml | .env + pydantic-settings | 同样灵活，但 Python 不需要 Spring 容器 |
| 向量库 | Milvus Java SDK | pymilvus / chromadb | 纯 Python SDK，不需要额外 JNI |
| 数据库 | Spring Data JPA + MyBatis-Plus | SQLAlchemy + alembic | Python 生态标准方案 |
| Redis | Spring Data Redis | redis-py + hiredis | hiredis C 扩展比 Jedis 更快 |
| SSE | Spring SseEmitter + AOP | FastAPI + sse-starlette | LangGraph astream_events 原生产出事件 |
| MCP | AgentScope Java MCP | 官方 mcp Python SDK | Python 版用官方实现，Java 版用 AgentScope 自研 |
| Trace | RagTraceContext + AOP + Logback | LangSmith + loguru | LangSmith 是 LangChain 官方追踪平台 |

---

## 6. 测试策略

### 6.1 三层测试体系

| 层级 | 覆盖范围 | 运行时机 | 工具 |
|------|---------|---------|------|
| **单元测试** | 每个模块/类的独立逻辑 | 每次 commit | pytest + pytest-asyncio + factory-boy |
| **集成测试** | LangGraph 完整节点链路 + FastAPI API | PR 合并前 | httpx.AsyncClient |
| **评测测试** | RAGAS 四维度 + Hit@K/MRR | 每日 / 发布版本后 | ragas + 自建评估脚本 |

### 6.2 测试覆盖率目标

| 模块 | 目标覆盖率 |
|------|-----------|
| app/core | ≥ 90% |
| app/infra | ≥ 80% |
| app/rag/medical | ≥ 90% |
| app/rag/retriever | ≥ 85% |
| app/rag/ingestion | ≥ 80% |
| app/agent/graph | ≥ 90% |
| app/agent/tool | ≥ 85% |
| app/system | ≥ 80% |
| 整体 | ≥ 80% |
