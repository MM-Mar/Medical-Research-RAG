# Medical-Research-RAG 开发计划书

> **目标：完整复刻 yiliaoRAG 全部工程模块（875 Java 文件 / 88K LOC → Python 版），用 LangGraph 升级 Agent 编排，在 Python 生态实现生产级工程规模**
> 工期：**20 个工作日**
> 分支策略：**主干开发 + 特性分支合并**

---

## 0. Git 分支策略（核心）

### 0.1 分支命名规范

```
main                ← 稳定分支，永远可部署，tag 打在 main 上
develop             ← 开发集成分支，所有 feature 合并到 develop 做集成测试
feature/{module}    ← 特性分支，从 develop 切出，完成后 PR 合并回 develop
fix/{issue-id}      ← 修复分支，从 develop 切出
release/{version}   ← 发布分支，从 develop 切出，测试后合并到 main + develop
hotfix/{issue-id}   ← 紧急修复分支，从 main 切出，修复后同时合并到 main + develop
```

### 0.2 分支生命周期图

```
main ────────────●──────────●──────────●─────────────●─────
                  │          │          │             │
                  │    release/   release/       hotfix/
                  │    v0.1.0     v0.2.0          xxx-urgent
                  │          │          │             │
develop ──●──●───●──────────●──────────●──────────●──●───
           │  │                │          │       │
           │  │     feature/   │  feature/ feature/
           │  │     rag-core   │  agent    system
           │  │                │          │       │
           └──┴────────────────┴──────────┴───────┘
              PR 合并          PR 合并    PR 合并
              (Squash)         (Squash)   (Squash)
```

### 0.3 分支详解

#### main（稳定分支）
- **保护分支**，禁止直接 push
- 只接收 `release/*` 分支的 Merge Commit 或 `hotfix/*` 的 Cherry-pick
- 每次合并后打 tag：`v0.1.0`, `v0.2.0`, `v1.0.0`

#### develop（集成分支）
- **保护分支**，禁止直接 push
- 所有 `feature/*` 分支完成后必须通过 PR + Code Review + CI 才能合并
- 保持所有 feature 的最新状态
- 可随时切出 `release/*` 做发布准备

#### feature/{module}（特性分支）
- **命名规则**：`feature/{模块名}` 或 `feature/{模块}-{子任务}`
  - `feature/rag-core`
  - `feature/agent-graph`
  - `feature/ingestion-pipeline`
  - `feature/system-auth`
  - `feature/mcp-server`
- **生命周期**：从 `develop` 切出 → 开发 → 单元测试 → PR 到 develop → Review → 合并 → 删除分支
- **提交规范**：Conventional Commits（`feat:`, `fix:`, `refactor:`, `test:`, `docs:`）

#### release/{version}（发布分支）
- **命名规则**：`release/v{主版本}.{次版本}.{修订版本}`
- **生命周期**：从 `develop` 切出 → 集成测试 → Bugfix → 合并到 `main`（打 tag）+ 合并回 `develop` → 删除
- 发布分支上允许直接 push bugfix（因为要快）

#### hotfix/{issue-id}（紧急修复）
- **命名规则**：`hotfix/{问题号}-{简述}`
- 从 `main` 切出 → 修复 → PR 合并到 `main` + Cherry-pick 回 `develop`
- 紧急情况下允许跳过 Code Review，但事后必须补文档

### 0.4 PR / 合并规则

| 分支类型 | 目标分支 | 合并策略 | 必须通过 | 可选 |
|---------|---------|---------|---------|------|
| feature/* | develop | Squash Merge | 单元测试 + Ruff + MyPy + 2 个 Code Review | 集成测试 |
| release/* | main | Merge Commit | 完整集成测试 + 评测 + 1 个 Review | — |
| release/* | develop | Merge Commit（或 rebase） | — | — |
| hotfix/* | main + develop | Cherry-pick 或 Merge | — | Review |

### 0.5 Tag 策略

```
v0.1.0  ← 核心 RAG + LangGraph Agent + FastAPI 跑通
v0.2.0  ← 入库 Pipeline + MCP Server 完成
v0.3.0  ← 系统层（用户/RBAC/限流）完成
v0.4.0  ← 完整评测报告 + Bad Case 修复
v1.0.0  ← 工程级生产就绪，与 yiliaoRAG 对等
```

### 0.6 开发前准备

```bash
# 初始化仓库
git init Medical-Research-RAG
cd Medical-Research-RAG

# 创建初始分支结构
git checkout -b develop
git commit --allow-empty -m "chore: 初始化 develop 分支"

# 创建 main 分支（保护）
git checkout -b main
git commit --allow-empty -m "chore: 初始化 main 分支"
git push -u origin main develop

# 创建第一个 feature 分支
git checkout develop
git checkout -b feature/project-scaffold
```

---

## 1. 完整开发路线（按分支 × 按日期）

### 总览

| Phase | 分支 | 工作日 | 模块 | 对标 Java 模块 |
|-------|------|--------|------|---------------|
| P0 | feature/project-scaffold | D1 | 项目骨架 + 静态资源迁移 | framework 基础设施 |
| P1 | feature/rag-core | D2-D5 | RAG 核心链路（三通道检索 + 融合 + 医学特化） | rag/core/ 全部子模块 |
| P2 | feature/agent-graph | D6-D8 | LangGraph Agent 编排 + 工具 + MCP | agent + mcp-server |
| P3 | feature/fastapi-api | D9-D10 | FastAPI + SSE + API 层 | rag/service + framework/SSE |
| P4 | feature/ingestion-pipeline | D11-D13 | 入库 Pipeline + 文档解析器 | rag/ingestion + rag/core/parser |
| P5 | feature/system | D14-D16 | 用户认证 + RBAC + 限流 + DAO | system + framework/限流 |
| P6 | feature/eval | D17-D18 | 评测体系 + RAGAS + Bad Case 修复 | rag/eval + 自建评测 |
| P7 | release/v1.0.0 准备 | D19-D20 | 集成测试 + Demo + 文档 | 全部 |

---

## 2. Phase 0：项目骨架（D1, feature/project-scaffold）

### 分支：`feature/project-scaffold`（从 develop 切出）

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 2.1 `pyproject.toml` 完整依赖 | `uv pip install -e .[dev]` 无报错 | 1h | Maven pom.xml |
| 2.2 目录结构创建 | 所有 `__init__.py` 就位，分层清晰 | 1h | Java package 结构 |
| 2.3 `.env.example` + `app/config.py`（Pydantic Settings） | `settings.vector_store` 正常读取 | 1h | Spring Boot application.yml |
| 2.4 `app/core/result.py` + `exceptions.py` | Result[T] 统一包装 + ClientException/ServiceException | 1h | framework/Result + exceptions |
| 2.5 `app/core/entities.py` | RetrievedChunk / GroundingChunk / ChatMessage / ChatRequest 用 Pydantic 定义 | 1h | framework/RetrievedChunk 等 |
| 2.6 **一键迁移脚本**：`scripts/migrate_from_yiliaoRAG.py` | 运行后产出：`data/medical_terms.json`（182 条）+ `data/cypher_templates.py`（7 条）+ `data/guard_keywords.json` | 2h | 从 Java 源码提取硬编码常量 |
| 2.7 `.pre-commit-config.yaml` + `ruff.toml` + `mypy.ini` | `pre-commit run --all-files` 通过 | 1h | Java Checkstyle + SpotBugs |
| 2.8 Alembic 初始化 | `alembic init` 成功 | 0.5h | Flyway / Liquibase |
| 2.9 `tests/conftest.py` + `test_core/test_result.py` | 第一个单元测试跑通 | 0.5h | JUnit 基础 |

**Day 1 总工时：9h**

**提交记录：**
```
chore: 初始化项目骨架
feat: 添加 Result 包装 + Pydantic 实体类
feat: 一键迁移 yiliaoRAG 静态资源（182 条同义词 + 7 条 Cypher）
chore: pre-commit + ruff + mypy 配置
chore: alembic 数据库迁移初始化
test: core/result 单元测试
```

**PR 合并：D1 下班前 → develop**

---

## 3. Phase 1：RAG 核心链路（D2-D5, feature/rag-core）

### 分支：`feature/rag-core`（从 develop 切出，此时 scaffold 已合并）

### D2：医学特化模块（medical/）

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 3.2.1 `app/rag/medical/term_normalizer.py` | `await normalizer.normalize("PD患者")` → "帕金森患者" | 2h | MedicalTermNormalizer.java |
| 3.2.2 `app/rag/medical/answer_guard.py` | `await guard.check("今天天气怎么样")` → OUT_OF_DOMAIN | 1h | MedicalAnswerGuard.java |
| 3.2.3 `app/rag/medical/graph_channel.py` | `await graph_channel.dispatch_by_entity(entity)` 按实体类型路由 Cypher 模板 | 2h | MedicalGraphSearchChannel.java |
| 3.2.4 `app/rag/medical/synonym_expander.py` | 同义词扩展工具（@tool 装饰器注册） | 1h | MedicalTermExpander |
| 3.2.5 `tests/test_rag/test_normalizer.py` + `test_answer_guard.py` | 20 条边界测试全绿 | 2h | Java 单元测试 |

**提交：**
```
feat(rag-medical): MedicalTermNormalizer 规则优先 + LLM 兜底
feat(rag-medical): MedicalAnswerGuard 三重拒答
feat(rag-medical): MedicalGraphSearchChannel dispatchByEntity
test(rag-medical): 归一化 + Guard 边界测试
```

### D3：检索通道（retriever/）

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 3.3.1 `app/rag/retriever/base.py` | RetrievalChannel 抽象基类 | 0.5h | RetrievalChannel.java |
| 3.3.2 `app/rag/retriever/vector.py` | Chroma 初始化 + 向量化 + Top-K 检索 | 2h | VectorSearchChannel.java |
| 3.3.3 `app/rag/retriever/keyword.py` | bm25s 纯 Python BM25 实现（ES 备选） | 1h | KeywordSearchChannel.java |
| 3.3.4 `app/rag/retriever/graph.py` | Neo4j 连接 + Cypher 模板执行 → RetrievedChunk | 2h | GraphSearchChannel.java |
| 3.3.5 三通道并行测试 | `asyncio.gather(vector, keyword, graph)` 同时执行 | 1h | Java CompletableFuture.parallelStream |
| 3.3.6 50 篇测试文档入库 | Chroma + BM25 两个通道都有数据 | 1.5h | Ingestion 核心 |

**提交：**
```
feat(rag-retriever): Chroma 向量通道
feat(rag-retriever): bm25s 关键词通道
feat(rag-retriever): Neo4j 医学图谱通道
test(rag-retriever): 三通道并行检索测试
```

### D4：融合 + 重排 + 证据（retriever/ + source/）

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 3.4.1 `app/rag/retriever/fusion.py` | WeightedRRF.fuse() 输出 Top-20 | 1h | RRF 融合实现 |
| 3.4.2 `app/rag/retriever/rerank.py` | bge-reranker-v2-m3 本地加载 + rerank() | 2h | RerankService.java |
| 3.4.3 `app/rag/retriever/dedup.py` | 基于内容相似度去重 | 1h | 去重装饰器 |
| 3.4.4 `app/rag/retriever/guard.py` | evidence_gate：evidence_count == 0 → DENY | 1h | 证据门控 |
| 3.4.5 `app/rag/source/source_ref.py` + `grounding_assembler.py` | SourceRef 引用结构 + GroundingChunkAssembler 装配 | 2h | SourceRef + GroundingChunkAssembler.java |
| 3.4.6 `tests/test_rag/test_fusion.py` + `test_rerank.py` | RRF + Rerank 单元测试 | 1h | Java 测试 |

**提交：**
```
feat(rag-retriever): WeightedRRF 融合（vector=1.0, keyword=0.8, graph=1.2）
feat(rag-retriever): bge-reranker-v2-m3 重排
feat(rag-source): SourceRef + GroundingChunkAssembler
test(rag-retriever): RRF + Rerank 测试
```

### D5：Prompt + 生成 + 记忆（prompt/ + generation/ + memory/）

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 3.5.1 `data/prompt_templates/` 4 个模板文件 | Jinja2 可渲染 | 1h | RAGPromptService.java |
| 3.5.2 `app/rag/prompt/loader.py` + `formatter.py` | PromptLoader.load("system_rag") 正常 | 1h | Prompt 模板加载 |
| 3.5.3 `app/rag/generation/generator.py` | RAG 生成：Prompt + Evidence → Answer（带 PMID 引用） | 2h | RAG 生成核心 |
| 3.5.4 `app/rag/generation/streaming.py` | 流式生成 + 增量 token 产出 | 1h | 流式输出（Java 版用 Flux） |
| 3.5.5 `app/rag/memory/conversation_memory.py` | 最近 N 轮记忆窗口 | 1h | ConversationMemory |
| 3.5.6 `app/rag/memory/summary_service.py` | LLM 摘要持久化 | 1h | SummaryService |
| 3.5.7 端到端 RAG 测试（无 Agent） | 输入问题 → 三通道召回 → 融合 → 生成 → 带引用答案 | 2h | Java RAGChatService 链路 |

**提交：**
```
feat(rag-prompt): Jinja2 Prompt 模板加载 + 格式化
feat(rag-generation): RAG 生成（证据绑定 + PMID 引用）
feat(rag-memory): 最近 N 轮 + LLM 摘要
test(rag-e2e): 纯 RAG 链路端到端测试
```

**PR 合并：D5 下班前 → develop**

---

## 4. Phase 2：LangGraph Agent 编排 + MCP（D6-D8, feature/agent-graph）

### 分支：`feature/agent-graph`（从 develop 切出，rag-core 已合并）

### D6：Graph State + 节点实现

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 4.6.1 `app/agent/state.py` | GraphState TypedDict + 所有 Pydantic 内嵌模型 | 2h | AgentState + AgentContext |
| 4.6.2 `app/agent/graph/nodes.py` — 全部 16 个节点 | 每个节点独立单测通过 | 4h | 等价于 Java Agent Pipeline 的所有 Stage |
| 4.6.3 `app/agent/graph/edges.py` | after_guard / after_evidence_gate / after_post_guard 条件边 | 1h | Java 的 if-else 分支 |
| 4.6.4 `tests/test_agent/test_graph_nodes.py` | 16 个节点 × 输入/输出边界测试 | 2h | Java Agent 单测 |

### D7：图组装 + 工具注册

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 4.7.1 `app/agent/graph/build.py` | `build_agent_graph().compile()` 成功，`draw_mermaid_png()` 输出图 | 2h | Java Agent Pipeline 组装 |
| 4.7.2 `app/agent/graph/run.py` | `graph.ainvoke()` + `graph.astream_events()` 都能跑 | 2h | Java Agent 执行入口 |
| 4.7.3 `app/agent/tool/medical_tools.py` + `graph_tools.py` | 5 个 LangChain Tool 注册成功 | 1h | Java Agent Tool |
| 4.7.4 `app/agent/tool/registry.py` | ToolRegistry 注册中心 | 1h | Java ToolRegistry |
| 4.7.5 `app/agent/skill/registry.py` + `cache.py` | AgentSkillRegistry | 1h | Java AgentSkillRegistry |
| 4.7.6 端到端 Agent 图测试 | 输入 "帕金森和 LRRK2 基因的关系" → 走完 16 节点 → 带引用答案 | 2h | Java AgentScope 链路 |

### D8：MCP Server + Agent Trace

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 4.8.1 `app/mcp/server.py` | FastMCP 实例 + 3 个 Tool + 2 个 Resource + 1 个 Prompt | 2h | Java MCP Server 实现 |
| 4.8.2 `app/mcp/tool_registry.py` + `resource_registry.py` + `prompt_registry.py` | MCP 三注册 | 1h | Java MCP 注册 |
| 4.8.3 `app/agent/trace/execution_trace.py` | AgentTrace 执行路径记录 | 2h | Java RagTraceContext + RagTraceNode |
| 4.8.4 `app/core/trace.py` | LangSmith 集成 + RagTraceContext 封装 | 1h | Java Trace AOP |
| 4.8.5 MCP Server 测试 | `curl localhost:8001/sse` 能看到 MCP 协议 | 1h | Java MCP 测试 |
| 4.8.6 `tests/test_mcp/test_mcp_server.py` | MCP 协议交互测试 | 1h | — |

**提交：**
```
feat(agent): GraphState TypedDict + Pydantic 内嵌模型
feat(agent-graph): 16 节点 + Conditional Edge 的 StateGraph
feat(agent-tool): 5 个 LangChain Tool + ToolRegistry
feat(mcp): FastMCP Server + Tool/Resource/Prompt 三注册
feat(agent-trace): LangSmith + ExecutionTrace
test(agent-e2e): Agent 图端到端测试 + MCP 协议测试
```

**PR 合并：D8 下班前 → develop**

---

## 5. Phase 3：FastAPI + SSE API 层（D9-D10, feature/fastapi-api）

### 分支：`feature/fastapi-api`（从 develop 切出，agent-graph 已合并）

### D9：FastAPI 主入口 + Chat 接口

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 5.9.1 `app/main.py` | FastAPI 实例 + include_router + lifespan | 1h | Spring Boot Application |
| 5.9.2 `app/api/schemas/` 所有 Schema | Pydantic 请求/响应校验 | 2h | Java DTO/VO |
| 5.9.3 `app/api/v1/chat.py` — 非流式 | `curl POST /api/v1/chat` 返回 JSON 响应 | 2h | Java RAGChatService |
| 5.9.4 `app/api/v1/chat.py` — SSE 流式 | `curl -N POST /api/v1/chat/stream` 看到 7 种事件类型 | 3h | Java StreamChatPipeline |
| 5.9.5 `app/core/sse.py` | SSEEvent 格式化 + StreamTaskManager | 1h | Java SseEmitterSender |

### D10：完整 API 层

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 5.10.1 `app/api/v1/conversation.py` | 会话 CRUD | 1h | ConversationService |
| 5.10.2 `app/api/v1/tools.py` | Tool 列表 + 调用 | 1h | AgentTool Admin |
| 5.10.3 `app/api/v1/admin/` 4 个 admin 路由 | AgentProfile + QueryTerm + FileStorage + Trace | 2h | Java Admin Service |
| 5.10.4 `app/api/v1/auth.py` | login + register | 1h | Java AuthController |
| 5.10.5 `app/api/v1/ingestion.py` + `eval.py` | ingestion pipeline CRUD + eval 触发 | 2h | IngestionPipelineController + EvalController |
| 5.10.6 `app/api/mcp_routes.py` | MCP HTTP/SSE 路由 | 1h | MCP Server HTTP 入口 |
| 5.10.7 `tests/test_api/` 全量 API 测试 | 20+ API 测试全绿 | 2h | Java Controller 测试 |

**提交：**
```
feat(api): FastAPI 主入口 + Chat 非流式接口
feat(api): SSE 流式接口（7 种事件类型）
feat(api): Conversation + Tool + Admin + Auth API
feat(api): Ingestion + Eval API + MCP 路由
test(api): 全量 API 测试
```

**PR 合并：D10 下班前 → develop**

---

## 6. Phase 4：入库 Pipeline + 文档解析器（D11-D13, feature/ingestion-pipeline）

### 分支：`feature/ingestion-pipeline`（从 develop 切出）

### D11：文档解析器（parser/）

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 6.11.1 `app/rag/parser/base.py` + `registry.py` | DocumentParser ABC + ParserRegistry | 1h | Java DocumentParser + ParserRegistry |
| 6.11.2 `tika_parser.py` | pypdf + pdfplumber 组合解析 | 2h | TikaDocumentParser.java |
| 6.11.3 `mineru_parser.py` | MinerU 远程调用 + 轮询 | 2h | MinerUDocumentParser + MinerUPollingExecutor |
| 6.11.4 `excel_parser.py` + `csv_parser.py` | openpyxl + Python csv module | 1h | ExcelDocumentParser + CsvDocumentParser |
| 6.11.5 `markdown_parser.py` + `image_parser.py` | markdown + pytesseract | 1h | Markdown + Image parser |
| 6.11.6 `tests/test_rag/test_parser.py` | 6 类文档各一篇测试通过 | 2h | Java parser test |

### D12：入库 Pipeline 核心

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 6.12.1 `app/rag/ingestion/context.py` | IngestionContext + StructuredDocument + NodeResult + NodeLog | 1h | Java 同名类 |
| 6.12.2 `app/rag/ingestion/nodes/fetcher.py` | DocumentFetcher 抽象 + 本地/HTTP/飞书实现 | 2h | DocumentFetcher + FeishuFetcher + HttpUrlFetcher |
| 6.12.3 `nodes/parser.py` + `chunker.py` | 解析节点 + 1024 token/200 overlap 分块 | 2h | ParserNode + ChunkerNode |
| 6.12.4 `nodes/enhancer.py` + `enricher.py` | 增强节点 + LLM 丰富节点 | 2h | EnhancerNode + EnricherNode |
| 6.12.5 `nodes/indexer.py` | 向量化 + 入库（Chroma + BM25） | 1h | IndexerNode |
| 6.12.6 `app/rag/ingestion/pipeline.py` | IngestionEngine 可编排管线 | 2h | IngestionEngine.java |

### D13：入库服务 + 端到端

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 6.13.1 `ingestion/pipeline_service.py` + `task_service.py` | 管线 CRUD + 异步入库任务 | 2h | IngestionPipelineService + IngestionTaskService |
| 6.13.2 `scripts/ingest_docs.py` | 一键批量入库 100 篇测试文档 | 1h | Java 批量入库 |
| 6.13.3 `scripts/init_db.py` + `seed_medical_terms.py` | 数据库初始化 + Seed 数据 | 1h | Java 初始化脚本 |
| 6.13.4 `tests/test_rag/test_pipeline.py` | 完整管线端到端测试 | 2h | Java Ingestion 测试 |
| 6.13.5 全链路验证 | 从 PDF 上传 → Agent 回答 → SSE 流式输出 全链路跑通 | 2h | 完整业务链路 |

**提交：**
```
feat(parser): 6 类文档解析器（PDF/论文/Excel/CSV/Markdown/图片）
feat(ingestion): IngestionEngine 可编排管线（Fetcher→Parser→Chunker→Enhancer→Enricher→Indexer）
feat(ingestion-service): Pipeline CRUD + 异步 Task 服务
test(ingestion): 入库管线端到端测试
```

**PR 合并：D13 下班前 → develop**

---

## 7. Phase 5：系统层（D14-D16, feature/system）

### 分支：`feature/system`（从 develop 切出）

### D14：数据库 + DAO 层

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 7.14.1 SQLAlchemy 模型定义 | User / Conversation / Message / Trace / Feedback 表 | 2h | Java Entity + MyBatis DO |
| 7.14.2 Alembic 迁移 | `alembic upgrade head` 建表成功 | 1h | Flyway |
| 7.14.3 `app/system/dao/` 全部 DAO | 5 个 DAO + 基础 CRUD | 3h | Java DAO + Mapper |
| 7.14.4 `app/core/db.py` | SQLAlchemy Engine + Session 管理 + 连接池 | 1h | Java DataSource |

### D15：认证 + RBAC

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 7.15.1 `app/system/auth/jwt.py` + `password.py` | JWT Token + bcrypt 哈希 | 1h | Java SaToken |
| 7.15.2 `app/system/auth/deps.py` | FastAPI Deps：get_current_user + require_role | 1h | Java 认证拦截器 |
| 7.15.3 `app/system/rbac/models.py` + `service.py` | Role / Permission / UserRole 模型 + 权限检查 | 2h | Java RBAC |
| 7.15.4 `app/system/audit.py` | 审计日志装饰器（@audit_log） | 1h | Java @BizLog AOP |
| 7.15.5 `app/core/rate_limiter.py` | 令牌桶限流 | 2h | Java FairDistributedRateLimiter |
| 7.15.6 `app/core/idempotent.py` | 幂等装饰器（@idempotent） | 1h | Java @IdempotentConsume AOP |

### D16：DAO 测试 + 集成

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 7.16.1 DAO 层单元测试 | 5 个 DAO CRUD 测试全绿 | 2h | Java Mapper 测试 |
| 7.16.2 认证集成测试 | login → 获取 Token → 调用需要认证的 API 成功 | 2h | Java Auth 测试 |
| 7.16.3 限流集成测试 | 超过阈值 → 429 Too Many Requests | 1h | Java 限流测试 |
| 7.16.4 全量集成测试 | 带认证 + 限流 + RBAC 的完整 API 测试 | 2h | 完整系统测试 |

**提交：**
```
feat(system-dao): SQLAlchemy 模型 + Alembic 迁移 + 5 个 DAO
feat(auth): JWT + bcrypt + FastAPI Deps
feat(rbac): Role/Permission + 审计日志 + 限流 + 幂等
test(system): DAO + 认证 + 限流 + 全量集成测试
```

**PR 合并：D16 下班前 → develop**

---

## 8. Phase 6：评测 + Bad Case 修复（D17-D18, feature/eval）

### 分支：`feature/eval`（从 develop 切出）

### D17：评测体系搭建

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 8.17.1 评测集迁移 | 150 条评测集 → `tests/eval/eval_dataset.json` | 1h | Java EvalProperties |
| 8.17.2 自建指标：Hit@5 + Recall@5 + MRR | Python 实现，跑完 150 条出 CSV | 2h | Java 自建评测 |
| 8.17.3 RAGAS 四维度 | Faithfulness + ContextPrecision + ContextRecall + AnswerCorrectness | 2h | 全新（Java 版没有）|
| 8.17.4 对比实验 A：仅向量 vs 向量+图谱 | 双路 Hit@5 提升数字产出 | 2h | Java 版有这个对比 |
| 8.17.5 对比实验 B：规则归一化 vs 规则+LLM | LLM 兜底提升 | 1h | — |
| 8.17.6 `scripts/eval_runner.py` | 一键跑完整评测 | 1h | — |

### D18：Bad Case 修复

| 任务 | 验收标准 | 预计 | 对标 |
|------|---------|------|------|
| 8.18.1 Bad Case 整理（≥ 10 条）| 每条有原因分析 + 改进建议 | 2h | Java 版有 Bad Case |
| 8.18.2 Top 3 Bad Case 修复 | 修复后重跑评测 → 指标提升 | 3h | Java 版迭代 |
| 8.18.3 最终评测报告 | Markdown 报告：指标表格 + Bad Case + 改进方向 | 2h | — |
| 8.18.4 与 yiliaoRAG Java 版指标对比 | Python 版 Hit@5 ≥ 90%，双路提升 ≥ 10pp | 2h | — |

**提交：**
```
feat(eval): 150 条评测集迁移 + Hit@5/MRR/RAGAS 四维度
feat(eval): 对比实验（仅向量 vs 向量+图谱）
fix(badcase): Top 3 Bad Case 修复
docs(eval): 最终评测报告
```

**PR 合并：D18 下班前 → develop**

---

## 9. Phase 7：release/v1.0.0 准备（D19-D20）

### 分支：`release/v1.0.0`（从 develop 切出）

### D19：集成测试 + Demo

| 任务 | 验收标准 | 预计 |
|------|---------|------|
| 9.19.1 **完整集成测试跑一遍** | 所有 feature 合并后的全量测试全绿 | 4h |
| 9.19.2 `scripts/demo.py` 一键 Demo | `python scripts/demo.py` 自动跑 5 个测试问题 | 2h |
| 9.19.3 LangGraph 图可视化 | `draw_mermaid_png()` 产出图，用于面试展示 | 1h |
| 9.19.4 启动文档 | README + 快速启动命令 | 2h |

### D20：面试材料 + 发布

| 任务 | 验收标准 | 预计 |
|------|---------|------|
| 9.20.1 面试口径整理 | 2 分钟项目介绍 + 十大追问标准答案 | 3h |
| 9.20.2 LangSmith Trace Demo | 3 个 Trace 截图，展示 Agent 完整执行路径 | 1h |
| 9.20.3 合并到 main + 打 tag | `git checkout main && git merge release/v1.0.0 --no-ff && git tag v1.0.0` | 1h |
| 9.20.4 清理 + 最终检查 | `pytest` + `ruff check` + `mypy` 全过 | 2h |

**最终产出：**
- ✅ Python 版 yiliaoRAG 完整工程（对标 875 Java 文件）
- ✅ LangGraph Agent 图（可可视化）
- ✅ FastAPI + SSE 流式 + MCP Server
- ✅ 入库 Pipeline + 6 类文档解析器
- ✅ 评测报告 + Bad Case 清单
- ✅ Git 分支历史清晰

---

## 10. 验收标准 Checklist（完整）

### P0 功能验收（必须通过）

- [ ] LangGraph Agent 图：`compile()` 成功，`draw_mermaid_png()` 可出图
- [ ] 三通道并行检索：vector + keyword + medical-graph
- [ ] 加权 RRF 融合（vector=1.0, keyword=0.8, graph=1.2）+ bge-reranker 重排
- [ ] MedicalTermNormalizer：182 条同义词表 + LLM 兜底
- [ ] MedicalAnswerGuard：高风险/域外/无证据 三重拒答
- [ ] Evidence Binding：每条结论带 PMID 或图谱路径引用
- [ ] FastAPI `/api/v1/chat` + `/api/v1/chat/stream`（7 种 SSE 事件）
- [ ] Pydantic 全链路校验（API + Graph State + Function Calling）
- [ ] MCP Server：3 Tool + 2 Resource + 1 Prompt
- [ ] Ingestion Pipeline：Fetcher→Parser→Chunker→Enhancer→Enricher→Indexer
- [ ] 6 类文档解析器：PDF/论文/Excel/CSV/Markdown/图片

### P1 质量验收（尽可能）

- [ ] Hit@5 ≥ 90%（对标 yiliaoRAG 的 91.3%）
- [ ] MRR@10 ≥ 0.88
- [ ] RAGAS Faithfulness ≥ 0.90
- [ ] 双路 vs 单路 Hit@5 提升 ≥ 10pp
- [ ] 首 token 延迟 ≤ 3s
- [ ] 单元测试覆盖率 ≥ 80%（核心模块 ≥ 90%）

### P2 工程验收（面试加分）

- [ ] Git 分支历史清晰（main/develop/feature/release）
- [ ] PR + Code Review 记录完整
- [ ] LangSmith Trace 可查看完整执行路径
- [ ] Bad Case ≥ 10 条 + 修复记录
- [ ] README 快速启动完整
- [ ] Alembic 迁移版本清晰

---

## 11. 风险与应对

| 风险 | 概率 | 影响 | 对策 |
|------|------|------|------|
| Neo4j 图谱数据没准备好 | 🟡 中 | 图谱通道空跑 | 降级：LiteGraph mock → 核心代码不变 |
| MinerU 远程服务不稳定 | 🟡 中 | 论文解析 | 降级：纯 PDF 文本提取 → MinerU 可选项 |
| LLM API 限流 | 🟡 中 | generate 节点超时 | tenacity 重试 + pybreaker 熔断 + 降级回复 |
| RAGAS 评测集加载格式问题 | 🟢 低 | 评测跑不起来 | 写迁移脚本专门处理 |
| LangGraph 与 Pydantic 类型兼容 | 🟡 中 | State 传参类型不对 | 严格按官方 TypedDict + Annotated 模式 |
| SSE 事件在复杂场景下遗漏 | 🟡 中 | 流式体验差 | 开发期用非流式先跑通，SSE Day 19 专门打磨 |
| 时间不够 | 🟡 中 | 有缺口 | 优先级：**P0 功能 > P1 质量 > P2 工程** |
| ruff / mypy 严格检查报错 | 🟢 低 | 提交被卡 | 配置 pre-commit 自动修复，不阻塞 PR |

---

## 12. 时间分配总览

| Phase | 分支 | 日期 | 总工时 | 核心产出 |
|-------|------|------|--------|---------|
| P0 scaffold | feature/project-scaffold | D1 | 9h | 骨架 + 静态资源迁移 |
| P1 rag-core | feature/rag-core | D2-D5 | 32h | RAG 核心链路（三通道 + 融合 + 医学特化）|
| P2 agent-graph | feature/agent-graph | D6-D8 | 24h | LangGraph Agent + MCP Server |
| P3 fastapi | feature/fastapi-api | D9-D10 | 16h | FastAPI + SSE + API 层 |
| P4 ingestion | feature/ingestion-pipeline | D11-D13 | 24h | 入库 Pipeline + 6 类解析器 |
| P5 system | feature/system | D14-D16 | 24h | 认证 + RBAC + 限流 + DAO |
| P6 eval | feature/eval | D17-D18 | 14h | 评测体系 + Bad Case 修复 |
| P7 release | release/v1.0.0 | D19-D20 | 14h | 集成测试 + Demo + 面试材料 |
| **合计** | | **20 天** | **~157h** | **完整工程** |