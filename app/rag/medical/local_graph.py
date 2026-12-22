from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.infra.logger import logger


class LocalMedicalGraph:
    """本地医学图谱 —— 无需 Neo4j 即可提供图谱通道。

    数据源 `data/medical_graph.json`（从 yiliaoRAG 的 neuro_kg.cypher 迁移），
    提供与 Neo4j 版相同的查询语义：按实体查邻接关系、按类型扩展多跳。
    """

    def __init__(self, path: str = "data/medical_graph.json") -> None:
        self._path = Path(path)
        self._data: dict[str, Any] = {"relations": [], "citations": {}}
        self._adjacency: dict[str, list[tuple[str, str]]] = {}
        self._type_of: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            logger.warning(f"Local medical graph not found: {self._path}")
            return
        try:
            self._data = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning(f"Failed to load local medical graph: {e}")
            return

        nodes = self._data.get("nodes", {})
        for label, names in nodes.items():
            type_name = label.rstrip("s")
            for name in names:
                self._type_of.setdefault(name, type_name)

        for src, rel, dst in self._data.get("relations", []):
            self._adjacency.setdefault(src, []).append((rel, dst))
            # 反向边也登记，支持图谱回溯
            reverse = {
                "CAUSES": "CAUSED_BY",
                "TREATS": "TREATED_BY",
                "ASSOCIATED_WITH": "ASSOCIATED_WITH",
                "TARGETS": "TARGETED_BY",
                "EXPRESSES": "EXPRESSED_BY",
            }.get(rel, rel)
            self._adjacency.setdefault(dst, []).append((reverse, src))
        logger.info(f"Local medical graph loaded: {len(self._adjacency)} nodes, {len(self._data.get('relations', []))} relations")

    @property
    def available(self) -> bool:
        return bool(self._adjacency)

    def type_of(self, name: str) -> str | None:
        return self._type_of.get(name)

    def neighbors(self, name: str, depth: int = 1) -> list[tuple[str, str, int]]:
        """返回 [(relation, target, hop)]，BFS 扩展 depth 跳。"""
        if not self.available or name not in self._adjacency:
            return []
        visited = {name}
        frontier = [(name, 0)]
        results: list[tuple[str, str, int]] = []
        while frontier:
            current, hop = frontier.pop(0)
            if hop >= depth:
                continue
            for rel, target in self._adjacency.get(current, []):
                if target in visited:
                    continue
                visited.add(target)
                results.append((rel, target, hop + 1))
                frontier.append((target, hop + 1))
        return results

    def citations(self, name: str) -> list[str]:
        return list((self._data.get("citations") or {}).get(name, []))

    def describe(self, name: str, depth: int = 1) -> str | None:
        """生成人类可读的图谱路径描述。"""
        relations = self.neighbors(name, depth)
        if not relations:
            return None
        by_rel: dict[str, list[str]] = {}
        for rel, target, _hop in relations:
            by_rel.setdefault(rel, []).append(target)
        parts = [f"{rel}={', '.join(targets)}" for rel, targets in by_rel.items()]
        return f"[图谱] {name}: " + " | ".join(parts)
