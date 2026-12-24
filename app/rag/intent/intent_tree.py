from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from app.infra.logger import logger


# ---------------------------------------------------------------------------
# Skill/意图节点数据模型（对齐 Java IntentNode）
# ---------------------------------------------------------------------------


@dataclass
class IntentNode:
    """意图树节点（对齐 Java IntentNode）。

    三层树 DOMAIN → CATEGORY → TOPIC；叶子节点才挂载检索绑定（doc_ids）。
    kind: KB（知识库）/ MCP（工具）/ SYSTEM（系统话术）
    """

    id: str
    name: str = ""
    description: str = ""
    examples: list[str] = field(default_factory=list)
    level: str = "TOPIC"
    parent_id: str | None = None
    children: list["IntentNode"] = field(default_factory=list)
    full_path: str = ""
    kind: str = "KB"
    doc_ids: list[str] = field(default_factory=list)
    mcp_tool_id: str | None = None
    require_confirm: bool = False
    top_k: int | None = None
    prompt_template: str | None = None
    prompt_snippet: str | None = None
    # 运行时父引用（由 _fill_full_path / IntentTreeRegistry 装配时建立，不序列化）
    _parent: "IntentNode | None" = field(default=None, repr=False, compare=False)

    def is_leaf(self) -> bool:
        return not self.children

    def is_kb(self) -> bool:
        return self.kind == "KB"

    def is_mcp(self) -> bool:
        return self.kind == "MCP"

    def is_system(self) -> bool:
        return self.kind == "SYSTEM"

    def to_prompt_line(self) -> str:
        """渲染成 prompt 里的一行候选描述（id / 路径 / 描述 / 类型 / 示例）。"""
        lines = [f"- id={self.id}", f"  path={self.full_path}", f"  description={self.description}"]
        lines.append(f"  type={'MCP' if self.is_mcp() else 'SYSTEM' if self.is_system() else 'KB'}")
        if self.examples:
            lines.append(f"  examples={' / '.join(self.examples)}")
        return "\n".join(lines)


@dataclass
class IntentScore:
    """单个意图打分（对齐 Java NodeScore）。"""

    node: IntentNode
    score: float


# ---------------------------------------------------------------------------
# 树的定义 + 缓存（对齐 Java IntentTreeCacheManager）
# ---------------------------------------------------------------------------


class IntentTreeCacheManager:
    """意图树缓存管理器：Redis 优先，进程内缓存兜底。

    每次分类读取最新树（与 Java 一致，不依赖长 TTL 生效）：
      - Redis 有 → 反序列化；Redis 无 → 回源加载 + 回写（TTL 7 天）
      - Redis 不可用 → 内存 dict 直接当权威（单进程场景）
    """

    CACHE_KEY = "rag:intent:tree"
    CACHE_EXPIRE_SECONDS = 7 * 24 * 3600

    def __init__(self, redis_client: Any | None = None) -> None:
        self._redis = redis_client
        self._memory: str | None = None

    def _get_redis(self):
        if self._redis is not None:
            return self._redis
        try:
            from app.infra.redis_client import get_redis

            r = get_redis()
            if r.available:
                self._redis = r
                return r
        except Exception:
            pass
        return None

    def get_tree_json(self) -> str | None:
        r = self._get_redis()
        if r is not None:
            try:
                return r.get(self.CACHE_KEY)
            except Exception as e:
                logger.debug(f"IntentTreeCacheManager redis read failed: {e}")
        return self._memory

    def save_tree_json(self, payload: str) -> None:
        self._memory = payload
        r = self._get_redis()
        if r is not None:
            try:
                r.set(self.CACHE_KEY, payload, ex=self.CACHE_EXPIRE_SECONDS)
            except Exception as e:
                logger.debug(f"IntentTreeCacheManager redis write failed: {e}")

    def clear(self) -> None:
        self._memory = None
        r = self._get_redis()
        if r is not None:
            try:
                r.delete(self.CACHE_KEY)
            except Exception as e:
                logger.debug(f"IntentTreeCacheManager redis delete failed: {e}")


class IntentTreeRegistry:
    """意图树注册表：持有根节点树 + 缓存，负责扁平化/叶子/路径组装。

    默认带一份医疗领域意图树（神经退行性疾病领域），
    与 Java 一致不要求 DB：树以 JSON 配置文件或代码定义为准。
    优先读 boolean 配置 `RETRIEVAL_INTENT_TREE` 之外的 JSON 文件
    `data/intent_tree.json`（存在时），不存在回退代码内置的默认树。
    """

    TREE_JSON_PATH = "data/intent_tree.json"

    def __init__(self, roots: list[IntentNode] | None = None, cache: IntentTreeCacheManager | None = None) -> None:
        self._roots: list[IntentNode] = roots if roots is not None else self._load_default_roots()
        self.cache = cache or IntentTreeCacheManager()

    @classmethod
    def _load_default_roots(cls) -> list[IntentNode]:
        """优先加载 data/intent_tree.json；不存在则用内置默认树。"""
        try:
            from pathlib import Path

            p = Path(cls.TREE_JSON_PATH)
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, list) and data:
                    roots = [_node_from_dict(item) for item in data]
                    if roots and not roots[0].full_path:
                        _fill_full_path(roots)
                    return roots
        except Exception as e:
            logger.warning(f"加载意图树 JSON 失败，回退默认树: {e}")
        return default_medical_intent_tree()

    @property
    def roots(self) -> list[IntentNode]:
        return self._roots

    def set_roots(self, roots: list[IntentNode]) -> None:
        self._roots = roots
        self.cache.clear()

    def load(self) -> list[IntentNode]:
        """从缓存 JSON 还原树；失败回退到内存根节点。"""
        cached = self.cache.get_tree_json()
        if cached:
            try:
                data = json.loads(cached)
                roots = [_node_from_dict(item) for item in data]
                if roots:
                    return roots
            except Exception as e:
                logger.debug(f"intent tree cache parse failed: {e}")
        # 回写缓存（序列化当前内存树）
        try:
            self.cache.save_tree_json(json.dumps([_node_to_dict(r) for r in self._roots], ensure_ascii=False))
        except Exception:
            pass
        return self._roots

    def all_nodes(self, roots: list[IntentNode] | None = None) -> list[IntentNode]:
        result: list[IntentNode] = []
        stack = list(roots if roots is not None else self.load())
        while stack:
            n = stack.pop()
            result.append(n)
            stack.extend(n.children or [])
        return result

    def leaf_nodes(self) -> list[IntentNode]:
        return [n for n in self.all_nodes() if n.is_leaf()]

    def get_node(self, node_id: str) -> IntentNode | None:
        for n in self.all_nodes():
            if n.id == node_id:
                return n
        return None

    def path_of(self, node: IntentNode) -> list[IntentNode]:
        """沿 parent_id 上溯出 根 → ... → node 的完整路径。"""
        path: list[IntentNode] = []
        visited: set[str] = set()
        current: IntentNode | None = node
        while current is not None:
            path.insert(0, current)
            visited.add(current.id)
            if not current.parent_id or current.parent_id in visited:
                break
            current = self.get_node(current.parent_id)
        return path


# ---------------------------------------------------------------------------
# 树序列化（Redis 缓存 JSON）
# ---------------------------------------------------------------------------


def _node_to_dict(node: IntentNode) -> dict[str, Any]:
    return {
        "id": node.id,
        "name": node.name,
        "description": node.description,
        "examples": list(node.examples),
        "level": node.level,
        "parent_id": node.parent_id,
        "children": [_node_to_dict(c) for c in (node.children or [])],
        "full_path": node.full_path,
        "kind": node.kind,
        "doc_ids": list(node.doc_ids),
        "mcp_tool_id": node.mcp_tool_id,
        "require_confirm": node.require_confirm,
        "top_k": node.top_k,
        "prompt_template": node.prompt_template,
        "prompt_snippet": node.prompt_snippet,
    }


def _node_from_dict(data: dict[str, Any]) -> IntentNode:
    children = [_node_from_dict(c) for c in data.get("children") or []]
    return IntentNode(
        id=str(data.get("id", "")),
        name=str(data.get("name", "")),
        description=str(data.get("description", "")),
        examples=list(data.get("examples") or []),
        level=str(data.get("level", "TOPIC")),
        parent_id=data.get("parent_id"),
        children=children,
        full_path=str(data.get("full_path", "")),
        kind=str(data.get("kind", "KB")),
        doc_ids=list(data.get("doc_ids") or []),
        mcp_tool_id=data.get("mcp_tool_id"),
        require_confirm=bool(data.get("require_confirm", False)),
        top_k=data.get("top_k"),
        prompt_template=data.get("prompt_template"),
        prompt_snippet=data.get("prompt_snippet"),
    )


def _fill_full_path(nodes: list[IntentNode], parent_path: str = "", parent: IntentNode | None = None) -> None:
    """递归填充 full_path 并建立运行时父引用 `_parent`（供路径重名检测上溯）。"""
    for n in nodes:
        n.full_path = f"{parent_path} > {n.name}" if parent_path else n.name
        n._parent = parent
        if n.children:
            _fill_full_path(n.children, n.full_path, n)


# ---------------------------------------------------------------------------
# 医疗领域默认意图树（三层：疾病 → 主题）
# ---------------------------------------------------------------------------


def default_medical_intent_tree() -> list[IntentNode]:
    """医疗知识库默认意图树。

    第一层 DOMAIN（神经退行性疾病），第二层 CATEGORY（疾病），第三层 TOPIC（主题）。
    叶子 KB 节点绑定各自文档集合（doc_ids），SYSTEM 节点是固定话术。

    注意：doc_ids 必须与 Chroma metadata 里的 doc_id 对齐（入库时由 parser 的
    `source.doc_id or 文件名去扩展名` 生成），否则作用域收窄会查空。
    """
    # 疾病 → (slug, 展示名, 描述, 绑定的 doc_id 列表)
    domains = [
        ("parkinson", "帕金森", "帕金森病（PD）相关",
         ["parkinsons_overview", "Parkinson's disease", "pd_vs_ad", "levodopa_mechanism", "lrrk2_pd"]),
        ("alzheimer", "阿尔茨海默", "阿尔茨海默病（AD）相关",
         ["alzheimers_overview", "Alzheimer's disease", "pd_vs_ad"]),
        ("als", "渐冻症", "肌萎缩侧索硬化（ALS）相关",
         ["Amyotrophic Lateral Sclerosis"]),
        ("msa", "多系统萎缩", "多系统萎缩（MSA）相关",
         ["Multiple System Atrophy"]),
        ("huntington", "亨廷顿舞蹈症", "亨廷顿舞蹈症相关",
         ["Huntington's disease"]),
        ("dementia_lb", "路易体痴呆", "路易体痴呆相关",
         ["Dementia with Lewy Bodies"]),
    ]
    topic_defs = [
        ("etiology", "病因机制", "病因、病理机制"),
        ("symptoms", "临床表现", "症状、临床表现"),
        ("treatment", "治疗药物", "治疗方案、药物"),
        ("gene", "基因靶点", "基因、蛋白、靶点"),
    ]
    children: list[IntentNode] = []
    for slug, name, desc, doc_ids in domains:
        topics: list[IntentNode] = []
        for tslug, tname, tdesc in topic_defs:
            topics.append(
                IntentNode(
                    id=f"{slug}-{tslug}",
                    name=f"{name}{tname}",
                    description=f"{desc}的{tdesc}",
                    examples=[f"{name}的{tdesc}有哪些", f"{name}{tname}"],
                    level="TOPIC",
                    parent_id=slug,
                    kind="KB",
                    # 同一疾病下所有主题共享该疾病绑定的文档集合：
                    # 检索作用域是文档级而非主题级，细分主题靠向量语义 + rerank 收敛
                    doc_ids=list(doc_ids),
                )
            )
        children.append(
            IntentNode(
                id=slug, name=name, description=desc, level="CATEGORY", parent_id="neuro", children=topics
            )
        )
    # SYSTEM 节点：固定话术，不走检索。挂在独立的 CATEGORY 下，保持世界树"圆 → 类 → 主题"三层结构一致
    children.append(
        IntentNode(
            id="system",
            name="系统问答",
            description="问候、自我介绍、能力说明等系统话术",
            level="CATEGORY",
            parent_id="neuro",
            children=[
                IntentNode(
                    id="system-greeting",
                    name="问候与自我介绍",
                    description="问候、自我介绍、能力说明",
                    examples=["你好", "你能做什么", "你是谁"],
                    level="TOPIC",
                    parent_id="system",
                    kind="SYSTEM",
                    prompt_template="你好，我是神经退行性疾病医学知识问答助手，可以回答帕金森、阿尔茨海默、渐冻症等疾病的病因、症状、治疗等问题。",
                )
            ],
        )
    )
    root = IntentNode(
        id="neuro",
        name="神经退行性疾病",
        description="神经退行性疾病领域知识问答",
        level="DOMAIN",
        children=children,
    )
    _fill_full_path([root])
    return [root]
