# 计划书：把 Java 版四项能力移植进 Python 版

> 目标：把 Java 版 `ragent-main` 已验证的 **树形意图分类器 / 分布式排队限流 / 三段检索预算 / 检索作用域** 移植进 `Medical-Research-RAG`（Python 主线），让简历五条亮点全部由 Python 代码支撑，技术栈主语统一为 Python。
> 原则：**Python 原生实现，不照搬 Java 结构**；LangGraph 编排不变；每项能力都有降级路径，Redis / DB 不可用时主链路照常可跑。
> 状态：**已实施并合并到 develop**（`449a086` 四项能力 + `4ce566a` 测试 fake 修复/种子树）。
> 验收：新增 91 个测试（budget_scope 17 / intent_tree 31 / fair_queue_limiter 12 / 其他 31），全量 387 通过；原有 1 个失败（`test_admin_knowledge_documents_list_and_delete` 的 fake 未模拟 delete）已修。

---

## 0. 开工前必须处理的三件事

### 0.1 工作区不干净（阻塞项）

当前在 `feature/frontend` 分支，有 18 个未提交变更（16 个已跟踪 + `frontend/`、`tests/test_api/test_admin_extended.py` 两个未跟踪），其中 `app/rag/medical/normalizer.py` 改了 300 行、`app/api/v1/admin/__init__.py` 改了 205 行。

**任何新分支都必须从干净的工作区切出，否则会把前端/管理台的未完成改动带进新分支。** 三个选项：

| 方案 | 操作 | 适用 |
|---|---|---|
| A（推荐） | 先在 `feature/frontend` 提交这批改动 | 这批改动是完整的、可单独提交 |
| B | `git stash push -u` 暂存，后续再 pop | 改动还没写完 |
| C | 只提交已完成的文件，剩余 stash | 混合状态 |

确认后再执行 `0.2`。

### 0.2 分支基线确认

```bash
cd Medical-Research-RAG
git checkout develop
git pull origin develop        # 如果配置了 remote
git status                     # 必须干净
git log --oneline -3           # 当前 develop = 9c01194 (merge: feature/llm-normalizer)
```

### 0.3 依赖确认

| 依赖 | 现状 | 是否需新增 |
|---|---|---|
| `redis` (含 asyncio) | 已有 `redis>=5.0.3` | 否，`register_script` / `pubsub` 都在 |
| Lua 脚本 | 无 | 新增 `app/core/lua/*.lua` |
| SQLAlchemy 表 | 已有 `Base` + `ensure_tables()` | 需加 `intent_node` 表 |
| YAML | 已有 `pyyaml`（间接） | 需显式加 `pyyaml` 到 pyproject |
| 测试 | `pytest` + `pytest-asyncio` | 已有 |

---

## 1. 范围与验收

四项能力按依赖顺序排（后项依赖前项）：

| # | 能力 | Java 参照 | Python 落点 | 工作量 | 优先级 |
|---|---|---|---|---|---|
| 1 | 三段检索预算 | `RetrievalBudget` + `SearchChannelProperties` 启动校验 | `app/rag/retriever/budget.py` + 配置 | 0.5 天 | P0 |
| 2 | 检索作用域 | `RetrievalScopeResolver` + `RetrievalScope` | `app/rag/retriever/scope.py` | 1 天 | P0 |
| 3 | 树形意图分类器 | `IntentNode` / `DefaultIntentClassifier` / `IntentResolver` / `IntentGuidanceService` / `IntentTreeCacheManager` | `app/rag/intent/` 扩 4 文件 + `intent_node` 表 | 2.5 天 | P1 |
| 4 | 分布式排队限流 | `FairDistributedRateLimiter` + `queue_claim_atomic.lua` + `ChatQueueLimiter` | `app/core/fair_queue_limiter.py` + Lua + `chat.py` 接线 | 2 天 | P1 |

**总计约 6 个工作日**（含测试与联调）。

**整体验收**：

- `pytest tests -q` 全绿，新增测试 ≥ 60 个，总覆盖率不低于 89%（当前基线）。
- `python run.py api` 在 **无 Redis / 无 PostgreSQL** 环境下能正常起服务并跑通 RAG 问答（降级路径生效）。
- 评测指标不退化：Hit@5 / Recall@5 / MRR@5 不低于 0.9167 / 0.8750 / 0.6528（12 题评测集）。
- `docs/EVAL_REPORT.md` 补一节"新增能力对检索指标的影响"。

---

## 2. 能力 1：三段检索预算

### 2.1 当前问题

Python 的 `RetrievalBudget`（`app/rag/retriever/retrieval_engine.py`）有 6 个字段，但 `nodes.py` 里写死 `top_k=15` / `10`，`nodes.py` 的 `vector()` / `keyword()` 属性又写死 `top_k=10` / `8`，两处数字不一致，改一处漏一处。

### 2.2 设计（`app/rag/retriever/budget.py`）

```python
@dataclass(frozen=True)
class RetrievalBudget:
    recall_budget: int     # 每通道召回扇出（默认 20）
    candidate_limit: int   # 融合后送 Rerank 的候选池上限（默认 40）
    context_top_k: int     # 最终进 LLM 条数（默认 10）

    def validate(self) -> None:   # 启动时调用，破坏漏斗直接 raise
        assert self.context_top_k > 0
        assert self.recall_budget >= self.context_top_k
        assert self.candidate_limit <= 0 or self.candidate_limit >= self.context_top_k
```

- 配置项（`app/config.py` 新 `RetrievalSettings`）：`retrieval_recall_budget` / `retrieval_candidate_limit` / `retrieval_context_top_k`，env 前缀 `RETRIEVAL_`。
- `build_default_budget()` 里调 `validate()`，并在 `RagNodes.__init__` 里调用一次（启动即校验，等价 Java `afterPropertiesSet`）。
- `nodes.py` 的 `retrieve_channels` / `fuse_and_rerank` 全部改读 budget，消除硬编码。
- `RetrievalBudget.from_dict` 保留兼容旧调用。

**验收**：`nodes.py` 中不再出现 `top_k=15` / `top_k=10` 字面量；单测覆盖三条单调断言 + `from_dict` 兼容。

---

## 3. 能力 2：检索作用域

### 3.1 当前问题

Python 所有检索都是全库（Chroma 一个 collection，`vector_retriever.py` 没传 `where`）。Java 有 `RetrievalScopeResolver`：KB 意图最高分 ≥ 阈值 → 收窄到意图绑定的 collection + 固定比例补充路；低于阈值退全局。

### 3.2 设计（`app/rag/retriever/scope.py`）

```python
@dataclass(frozen=True)
class RetrievalScope:
    directed: bool                                  # 是否定向
    top_score: float                                # KB 意图最高分
    target_collections: tuple[str, ...]             # 命中库
    supplement_collections: tuple[str, ...]         # 补充路（未命中库）

class RetrievalScopeResolver:
    def __init__(self, confidence_threshold: float = 0.6,
                 min_intent_score: float = 0.4,
                 supplement_ratio: float = 0.25) -> None: ...

    def resolve(self, intents: list[IntentScore]) -> RetrievalScope: ...
        # 1. 取 KB 意图（kind=="kb"）且 score ≥ min_intent_score，按 node_id 去重保留最高分
        # 2. top_score = max(scores)；空 → 全局
        # 3. top_score < confidence_threshold → 全局
        # 4. target = 命中意图的 collection 集合 ∩ 有效库；空 → 全局
        # 5. supplement = 有效库 - target；按 supplement_ratio 分配名额
```

- **有效库来源**：`vectorstore.list_collections()`（新增方法，读 Chroma 的 collection 名；目前只有单一 `collection_name`，先返回 `[collection_name]`，为多库留接口）。
- **意图到 collection 的映射**：树形意图节点 `collection_names` 字段（能力 3 提供），无树时退回 `settings.vector_store.collection_name`。
- **通道接线**：`VectorRetriever.retrieve(..., collection=...)`、`KeywordRetriever` 同理；Chroma 支持 `where={"collection": ...}` 或分 collection 查询。第一版先做"定向 = 不过滤、补充 = 跳过"的最小实现（单 collection 场景下 scope 恒为全局），**多 collection 能力在能力 3 完成后启用**。

**验收**：单测覆盖：空意图→全局、低置信→全局、高置信→定向、悬空库→回退全局、补充路名额计算。`nodes.py` 计算一次 scope 放进 state（`scope` 字段），这两天通道只读不判。

---

## 4. 能力 3：树形意图分类器

### 4.1 当前问题

Python `IntentClassifier` 是 8 类扁平枚举 + 关键词兜底；`guidance_service.py` 有 `IntentGuidanceService`、`AmbiguityLLMChecker` 但未接入 LangGraph。Java 的接口契约（树、Redis 缓存、KB/MCP/SYSTEM、路径重名澄清）要补上。

### 4.2 数据模型

**新表 `intent_node`**（`app/system/models.py` + alembic 迁移）：

| 字段 | 类型 | 说明 |
|---|---|---|
| id | str PK | 意图编码，如 `pd-cause` |
| name / description | str | 展示名 / 语义说明 |
| level | str | `DOMAIN` / `CATEGORY` / `TOPIC` |
| parent_id | str nullable | 父节点；根节点为空 |
| examples | JSON | 示例问题数组 |
| kind | str | `KB` / `MCP` / `SYSTEM` |
| collection_names | JSON | KB 意图挂载的库 |
| mcp_tool_id / require_confirm | str / bool | MCP 意图 |
| top_k / prompt_snippet / prompt_template | int? / str? / str? | 节点级预算 / 话术 |
| enabled / deleted | bool | 软删 + 启停 |

**种子数据**（`data/intent_tree.json`，首次启动写入 DB）：

```
神经退行性疾病 (DOMAIN)
├── 帕金森病 (CATEGORY)
│   ├── 病因与机制 (TOPIC, KB)
│   ├── 临床表现 (TOPIC, KB)
│   └── 治疗药物 (TOPIC, KB)
├── 阿尔茨海默病 (CATEGORY)
│   ├── 病因与机制 (TOPIC, KB)
│   ├── 临床表现 (TOPIC, KB)
│   └── 治疗药物 (TOPIC, KB)
├── 多系统萎缩 (CATEGORY) → 病因机制 / 临床表现
├── 系统问答 (CATEGORY) → 不在知识范围内时的引导 (SYSTEM)
└── 术语查询 (TOPIC, MCP → get_medical_term_aliases)
```

### 4.3 模块与类

| Python 文件 | 对应 Java | 职责 |
|---|---|---|
| `app/rag/intent/node.py` | `IntentNode` | 节点 dataclass + `is_leaf()` / `is_kb()` / `is_system()` / `is_mcp()` + `full_path` |
| `app/rag/intent/tree_cache.py` | `IntentTreeCacheManager` | Redis `ragent:intent:tree` TTL 7 天 + 内存 fallback；`get/save/clear` |
| `app/rag/intent/tree_classifier.py` | `DefaultIntentClassifier` | 读树→取叶→拼 prompt→LLM 打分→解析校验→按分降序；解析失败返回空列表 |
| `app/rag/intent/resolver.py` | `IntentResolver` | 子问题并行分类（`asyncio.gather`）；`score ≥ 0.35`；单子问题最多 3；总数上限截断（先保底每子问题 1 个） |
| `app/rag/intent/guidance_service.py` | `IntentGuidanceService` | 路径重名检测（叶子重名 / 分叉后中间节点重名且问题提到）+ `AmbiguityLLMChecker` 二次确认 → 列最多 6 候选 fullPath |
| `app/rag/intent/classifier.py` | — | 保留现有 8 类扁平分类器作为**降级**：树为空或 LLM 挂 → 用扁平分类 |

### 4.4 主链路接入（`nodes.py` + `graph.py`）

```
normalize_and_classify
  └─ tree_classifier.aclassify(norm_text) → list[IntentScore]
     降级：树为空 / LLM 不可用 → 旧 classifier.aclassify
  └─ guidance.detect_ambiguity(question, intents) → GuidanceDecision
      is_prompt → 直接写 answer=澄清话术、skip_retrieval=skip_generation=True 短路
  └─ system_only 判断（所有意图 kind==SYSTEM）→ 命中即短路 + 取节点 prompt_template
```

- `RagState` 新增：`intents: list[IntentScore]`、`scope: dict`、`guidance_prompt: str | None`。
- `graph.py` 条件边：`guard_check` 之后新增 `guidance` 分支（命中澄清直接 END）；`retrieve_channels` 读 `scope`。
- 管理接口：`GET/POST/PUT/DELETE /api/v1/admin/intent-tree` + `POST /api/v1/admin/intent-tree/reload`（增删改后清 Redis + 内存 cache，对应 `reload_normalizer` 模式）。

**验收**：
- 树形分类 10 条样例分类正确率不低于旧扁平分类；
- 澄清逻辑单测：叶子重名触发、中间节点重名+问题提到触发、公共前缀不触发、长度 <2 不触发、比较类问题不触发；
- 意图树增删改后清缓存生效；
- Redis 不可用时走内存 fallback，不报错。

---

## 5. 能力 4：分布式排队限流

### 5.1 当前问题

Python 只有 `TokenBucketRateLimiter`（`app/core/rate_limiter.py`，68 行）：pipeline 读 tokens/last_refill、补令牌、扣减、超限 429。没有排队、没有许可租约、没有 Lua。

### 5.2 设计

新增文件：

| 文件 | 职责 |
|---|---|
| `app/core/lua/queue_claim_atomic.lua` | Lua claim 脚本（照搬 Java 语义：ZRANGE 窗口 + 存活 rank + 清僵尸 + ZREM 自己） |
| `app/core/fair_queue_limiter.py` | `FairQueueLimiter`：`acquire()` 非阻塞入队 + `try_acquire_if_ready()` + `Ticket` 状态机 + `release()` + `PollNotifier`（Pub/Sub 唤醒 + 轮询兜底） |
| `app/core/queue_ticket.py`或同文件 | `Ticket`：PENDING / GRANTED / TIMED_OUT / CANCELLED + `asyncio.Event` |
| `app/api/v1/chat.py` | SSE 入口改为排队；拒绝走 429 或 SSE reject/finish/done |
| `app/infra/redis_client.py` | 新增 `async_client()`（`redis.asyncio.Redis`）+ `register_script`，保留现有同步 `RedisClient` 不动 |

**Redis 数据结构（Python 版沿用 Java 语义，前缀 `rag:queue:`）**：

```
rag:queue:semaphore      ZSET  member=permitId, score=过期时间戳ms   ← 带租约信号量，用 Lua 原子获取
rag:queue:queue          ZSET  member=requestId, score=入队序号
rag:queue:seq            STRING INCR 全局自增序号
rag:queue:notify         Pub/Sub channel
rag:queue:entry:{id}     STRING TTL = maxWait + 5s（存活标记）
```

> 说明：Java 用 Redisson 的 `RPermitExpirableSemaphore`，Python 没有等价物，用 **ZSET 实现带租约信号量**：获取时 Lua 原子地清理过期许可（score < now）、检查数量 < maxConcurrent 后 `ZADD (permitId, now+lease*1000)`；释放时 `ZREM`。这是 Python 侧唯一的替代设计，计划书里单列一节说明。

**Lua 脚本（3 个）**：

1. `queue_claim_atomic.lua`：照搬 Java（`ZRANGE queue 0 maxRank+16-1` → 遍历 `EXISTS entry` 计存活 rank → 不在窗口返回 `{0}` → `ZREM` 自己 + `DEL` entry → 返回 `{1, score}`）。
2. `permit_acquire_atomic.lua`：`ZREMRANGEBYSCORE semaphore -inf now` 清理过期 → `ZCARD` < max → `ZADD permitId now+lease` → 返回 1/0。
3. `permit_release.lua`：`ZREM semaphore permitId`。

**流程（asyncio 版）**：

```python
async def acquire(req: AcquireRequest) -> Ticket:
    ticket = Ticket(req)
    await redis.set(entry_key(ticket.id), "1", ex=max_wait + 5)
    seq = await redis.incr(seq_key)
    await redis.zadd(queue_key, {ticket.id: seq})
    if await self.try_acquire_if_ready(ticket): return ticket
    ticket.task = asyncio.create_task(self._poll(ticket))   # 200ms 轮询
    self.notifier.register(ticket.id, lambda: ...)          # Pub/Sub 唤醒
    return ticket
```

- `Ticket` 状态机用 `asyncio.Lock` + 状态字段（或单线程 asyncio 天然原子，不需要 CAS）：`PENDING → GRANTED | TIMED_OUT | CANCELLED`
- 超时：`deadline = now + max_wait`，`asyncio.wait_for` 或轮询里判
- 取消：SSE 连接的 `asyncio.CancelledError` / 客户端断开 → `ticket.cancel()`（`EventSourceResponse` 的 generator `finally`）
- `PollNotifier`：`pubsub.listen()` 后台 task，收到 `permit_changed` 唤醒所有 pending ticket 重试一次
- **降级**：Redis 不可用或 `QUEUE_ENABLED=false` → 退回现有 `TokenBucketRateLimiter`；`FairQueueLimiter` 内部 catch Redis 异常 → fallback 令牌桶 + 打 warning（比 Java 多一层自动降级，是 Python 版的改进）
- **SSE**：拒绝时发 `reject` 事件（`{"event": "reject", "data": ...}`）+ `final` 事件，前端不悬挂；新增 `queue` 事件可选（**这次不做**，与 Java 对齐）

**配置**（`RateLimitSettings` 扩展）：`queue_enabled: bool = True`、`queue_max_concurrent: int = 50`、`queue_max_wait_seconds: int = 20`、`queue_lease_seconds: int = 600`、`queue_poll_interval_ms: int = 200`。

**验收**：
- 并发 100 个请求、maxConcurrent=5：同一时刻最多 5 个 GRANTED；其余排队；超时返回 rejected。
- 取消：等 1 秒取消排队 ticket → 立即出队，不占位次。
- 许可过期：模拟业务不释放，lease 到期后其他请求可获取。
- 僵尸：ZSET 残留无 entry 条目 → Lua claim 时被清掉。
- 无 Redis：退回令牌桶，问答正常。
- 不阻塞事件循环：100 并发请求下其他 HTTP 端点响应正常。

---

## 6. 分支与合并计划

按 `PLAN.md` 现有规范：`develop` 为集成分支，`feature/*` 从 develop 切出，Squash Merge 回 develop，PR 需要 `pytest + ruff + 2 review`（个人项目可自审）。

### 6.1 分支拓扑

```
develop ──●──────────────●───────────────●───────────────●─────────→
          │              │               │               │
  feature/retrieval-scope  feature/intent-tree  feature/queue-limiter  feature/integration
          │              │               │               │
     (预算+作用域)     (树形意图)        (排队限流)      (合并联调+评测)
          └──── PR ─────┴─────── PR ────┴────── PR ─────┴── PR ──→ release/v1.8.0
```

**为什么不再拆更细**：预算 + 作用域共享 `RetrievalScope/RetrievalBudget` 两个数据结构且都要改 `nodes.py`，拆两个分支必然冲突；合在 `feature/retrieval-scope` 一个分支 1.5 天的量刚好。

### 6.2 每日操作顺序

**Day 0 — 准备**

```bash
# ① 处理当前未提交改动（选项 A 示例）
git checkout feature/frontend
git add -A && git commit -m "feat(frontend): 管理后台 + 前端页面"
git push -u origin feature/frontend      # 若用 PR 流程

# ② 切回 develop 并确认干净
git checkout develop
git status

# ③ 建三个 feature 分支（先只切第一个，后面用完再切）
git checkout -b feature/retrieval-scope
```

**Day 1-2 — `feature/retrieval-scope`（能力 1+2）**

```bash
git commit -m "feat(retrieval): three-stage retrieval budget + startup funnel validation"
git commit -m "feat(scope): RetrievalScopeResolver (directed/supplement/global fallback)"
git commit -m "test: budget funnel + scope resolver unit tests"
pytest tests -q
git checkout develop && git merge --squash feature/retrieval-scope
git commit -m "feat(retrieval): 三段检索预算 + 检索作用域"
git push
git branch -d feature/retrieval-scope
```

**Day 3-5 — `feature/intent-tree`（能力 3）**

```bash
git checkout develop && git pull
git checkout -b feature/intent-tree
# ... 实现 ...
git commit -m "feat(intent): IntentNode tree model + DB table + seed data"
git commit -m "feat(intent): tree classifier with Redis cache (7d TTL, memory fallback)"
git commit -m "feat(intent): IntentResolver (parallel + capTotalIntents) + guidance path-conflict clarification"
git commit -m "feat(api): admin intent-tree CRUD + reload"
git commit -m "test: tree classifier + guidance conflict cases (12+)"
git checkout develop && git merge --squash feature/intent-tree
git push
```

**Day 6-7 — `feature/queue-limiter`（能力 4）**

```bash
git checkout develop && git pull
git checkout -b feature/queue-limiter
# ... 实现 ...
git commit -m "feat(limiter): FairQueueLimiter (ZSET FIFO + expirable semaphore via ZSET + Lua claim)"
git commit -m "feat(limiter): PollNotifier (pubsub wake + poll fallback) + token bucket fallback"
git commit -m "feat(api): SSE entry queue integration with reject event"
git commit -m "test: concurrency limit + cancel + lease expiry + zombie cleanup"
git checkout develop && git merge --squash feature/queue-limiter
git push
```

**Day 8 — `feature/integration`（联调 + 评测）**

```bash
git checkout -b feature/integration
# 修冲突、调 prompt、跑评测、更新 docs/EVAL_REPORT.md 与 PLAN.md
python -m pytest tests -q --cov=app
python scripts/eval.py --run-ragas --run-generation
python scripts/eval_ablation.py
python scripts/eval_ttft.py
git commit -m "docs(eval): new capability impact on retrieval metrics"
git checkout develop && git merge --squash feature/integration
```

### 6.3 冲突处理规则

| 可能冲突的文件 | 处理 |
|---|---|
| `app/rag/service/nodes.py` | 三个分支都会改，**后合并的分支 rebase 到 develop 再改**；给 `RagNodes` 拆私有方法减少重叠 |
| `app/config.py` | 各分支只追加自己的 Settings 类，冲突时保留两者 |
| `app/api/v1/chat.py` | 只有 `queue-limiter` 改（`_enforce_rate_limit` 换成排队） |
| `tests/conftest.py` | 只追加 fixture |
| `docs/EVAL_REPORT.md` | 放 `integration` 分支统一改 |

**规则**：每合并一个分支到 develop 后，后续未合并分支先 `git checkout <branch> && git rebase develop` 再继续，避免累积冲突。

### 6.4 Release（可选，Day 9）

```bash
git checkout develop
git checkout -b release/v1.8.0
# 版本号、文档、评测报告
git commit -m "docs(release): v1.8.0 - Java→Python 四能力移植"
git checkout main && git merge --no-ff release/v1.8.0
git tag v1.8.0
git push origin main --tags
git checkout develop && git merge --no-ff release/v1.8.0
git branch -d release/v1.8.0
```

### 6.5 如果 remote 已有冲突

- `origin/develop` 在 `40843a1`，本地 develop 多一个 merge commit `9c01194`（未 push）——合并前先 `git fetch` 看差异；**如果本地领先远端，先 push develop 或合并时 fast-forward**，不要 force push。
- `feature/frontend` 未推过（`git log origin/develop..feature/frontend` 为空 = 没有独有 commit），所以 0.1 提交后只在本地。

---

## 7. 风险与对策

| 风险 | 概率 | 对策 |
|---|---|---|
| 树形意图接进主链路后分类准确率下降（8 类枚举改树后，示例问题不足） | 中 | 树为空/LLM 失败自动退回旧 8 类分类器；评测集上对比新旧准确率，低于基线则不切换默认开关（`intent_tree_enabled` 可配） |
| Redis 不可用时 queue limiter 卡住请求 | 中 | 连接超时 0.5s + 任何 Redis 异常 catch 后 fallback 令牌桶；`queue_enabled=false` 一键关闭 |
| asyncio 轮询 200ms 与 SSE 断开竞态 | 中 | Ticket 状态机单线程 asyncio 原子；SSE generator `finally` 里 `ticket.cancel()`；测试覆盖 |
| 新增 `intent_node` 表迁移与现有 SQLite fallback 冲突 | 低 | 用现有 `ensure_tables()` 自动建表 + alembic 迁移脚本双轨（和现有表一致） |
| `nodes.py` 三分支冲突 | 高 | 按 6.3 顺序合并 + rebase；`RagNodes` 拆小函数 |
| 评测指标退化 | 低 | 每合并一个分支跑一次 `scripts/eval.py`；`integration` 分支跑全量对比 |
| LangGraph state 字段增多导致 `MemorySaver` 序列化变慢 | 低 | state 只存不可变快照（scope 用 dict），不存对象 |

---

## 8. 交付物清单

| 类型 | 文件 |
|---|---|
| 新代码 | `app/rag/retriever/budget.py`、`app/rag/retriever/scope.py`、`app/rag/intent/node.py`、`tree_cache.py`、`tree_classifier.py`、`resolver.py`、`guidance_service.py`（重写）、`app/core/fair_queue_limiter.py`、`app/core/lua/queue_claim_atomic.lua`、`permit_acquire_atomic.lua`、`permit_release.lua` |
| 修改 | `app/config.py`、`app/rag/service/nodes.py`、`app/rag/service/graph.py`、`app/rag/service/state.py`、`app/api/v1/chat.py`、`app/api/v1/admin/__init__.py`、`app/infra/redis_client.py`、`app/system/models.py`、`app/rag/intent/classifier.py`（保留降级） |
| 数据 | `data/intent_tree.json`（种子树） |
| 测试 | `tests/test_rag/test_budget.py`、`test_scope.py`、`test_intent_tree.py`、`test_guidance.py`、`tests/test_core/test_fair_queue_limiter.py`、`tests/test_api/test_chat_queue.py` |
| 文档 | `PLAN.md`（新增章节）、`docs/EVAL_REPORT.md`（对比）、`医疗知识库-亮点-Python版.md`（更新纠偏：树形意图/排队限流改为 Python 实现） |

---

## 9. 批准后第一步

**需要你确认 0.1 的处理方式（A/B/C）**，然后我按顺序执行：

1. 处理工作区 → 切 `develop` → 建 `feature/retrieval-scope`；
2. 实现能力 1 + 2 + 测试 → squash merge 回 develop；
3. 依次做能力 3、能力 4、integration；
4. 更新文档 + 评测。

**需要确认的决策点**：

| # | 决策 | 建议 |
|---|---|---|
| 1 | 当前 18 个未提交改动的处理 | 选 A 先在 `feature/frontend` 提交 |
| 2 | 树形意图开关默认值 | 默认开，失败自动降级 8 类 |
| 3 | 排队限流开关默认值 | 默认开（Redis 不可用自动降级令牌桶） |
| 4 | 是否做 SSE `queue` 位次事件 | 不做（与 Java 对齐，简历表述改为"拒绝时推送"） |
| 5 | 是否按 6.4 打 `release/v1.8.0` | 建议做 |
