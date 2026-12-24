# PR / Code Review 记录

> 本项目采用 Git Flow（main / develop / feature / release），每个 feature 合并到 develop 前应经过 PR 评审。
> PR 在 GitHub 上可查看：<https://github.com/MM-Mar/Medical-Research-RAG/pulls?q=is%3Apr>

## 已建 PR

| PR | 标题 | Base | 状态 | 合并时间 |
|----|------|------|------|---------|
| [#1](https://github.com/MM-Mar/Medical-Research-RAG/pull/1) | feat(p2): CI workflow + 本地执行 Trace + PR 记录 | develop | MERGED | 2026-12-22 |

## 里程碑一览

| 里程碑 | Tag | 主要变更 | 验收 |
|--------|-----|---------|------|
| Day1 项目骨架 | v0.1.0 | 目录结构 / 配置 / 静态资源迁移 | ruff + pytest |
| Day2-5 RAG 核心 | v0.1.0 | 归一化 / Guard / 三通道检索 / RRF / 生成 | 单元测试 |
| Day3 Agent 图 + MCP | v0.2.0 | Coordinator/Researcher/Critic + MCP Server | 端到端跑通 |
| Day4 FastAPI | v0.2.0 | /chat + SSE 7 类事件 | 18 个 API 测试 |
| Day11-13 入库管线 | v0.2.0 | 6 类解析器 + IngestionEngine | 12 个管线测试 |
| Day14-16 系统层 | v0.2.0 | DAO / RBAC / 限流 / 幂等 / 审计 | 11 个系统测试 |
| Day17-18 评测 | v0.2.0 | Hit@5/Recall/MRR + 评测集 | 4 个指标测试 |
| gap-fill | v0.3.0 | memory/source/guidance/skill/trace/confirm + MCP Resource/Prompt | 44 个新测试 |
| quality | v0.3.0 | RAGAS 四维度 + Bad Case 清单 | 覆盖率 68% |
| coverage | v0.4.0 | 覆盖率 68%→89% + Alembic + LangSmith | 260 个测试 |
| ragas-official | v0.5.0 | 官方 RAGAS 0.4.4 打通 | 277 个测试 |
| eval-experiments | v0.6.0 | 关键词分词修复 + 对比实验 + TTFT + Redis 快速失败 | 283 个测试 |
| graph-channel | v0.7.0 | 本地图谱降级 + 实体解析 + 融合保底 + 语料扩充 | 290 个测试 |
| eval-expand | v0.8.0 | 评测集 5→12 条 + 三通道对比 +10pp | 290 个测试 |
| p2-engineering | v0.9.0 | CI workflow + 本地 Trace 端点 + PR 记录 | 294 个测试 |
| java-four-capabilities | v1.8.0 | 移植 Java 四项能力：三段检索预算 + 检索作用域 + 树形意图分类 + 分布式排队限流 | 378 个测试 |

## PR 评审清单（每个 feature 合并前必查）

- [ ] `pytest tests -q` 全绿
- [ ] 新增/变更逻辑有对应单元测试
- [ ] 不引入新的环境强依赖（离线可降级）
- [ ] 更新 docs/EVAL_REPORT.md 或 BAD_CASES.md（如有行为/指标变化）
- [ ] 提交信息符合 Conventional Commits
- [ ] 无密钥/敏感数据进入版本库

## CI

`.github/workflows/ci.yml`：push 到 main/develop 与所有 PR 都会运行测试、覆盖率与 Alembic 迁移验证。
