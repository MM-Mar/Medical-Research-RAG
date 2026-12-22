from __future__ import annotations
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentSkill:
    """技能手册 —— 对标 Java AgentSkill。"""

    skill_code: str
    name: str
    description: str = ""
    content: str = ""
    tool_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_code": self.skill_code,
            "name": self.name,
            "description": self.description,
            "content": self.content,
            "tool_ids": list(self.tool_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentSkill":
        return cls(
            skill_code=data["skill_code"],
            name=data.get("name", data["skill_code"]),
            description=data.get("description", ""),
            content=data.get("content", ""),
            tool_ids=list(data.get("tool_ids") or []),
        )


class AgentSkillCacheManager:
    """技能缓存 —— 对标 Java AgentSkillCacheManager（Redis 优先，失败降级本地）。"""

    CACHE_KEY = "ragent:agent:enabled-skills:v1"
    CACHE_EXPIRE_SECONDS = 3600

    def __init__(self) -> None:
        self._redis = None

    @property
    def redis(self):
        if self._redis is None:
            from app.infra.redis_client import get_redis

            self._redis = get_redis()
        return self._redis

    def get_from_cache(self) -> list[AgentSkill] | None:
        try:
            if not self.redis.available:
                return None
            val = self.redis.get(self.CACHE_KEY)
            if not val:
                return None
            data = json.loads(val)
            return [AgentSkill.from_dict(d) for d in data]
        except Exception:
            return None

    def save_to_cache(self, skills: list[AgentSkill]) -> None:
        try:
            if not self.redis.available:
                return
            self.redis.set(
                self.CACHE_KEY,
                json.dumps([s.to_dict() for s in skills], ensure_ascii=False),
                ex=self.CACHE_EXPIRE_SECONDS,
            )
        except Exception:
            pass

    def clear_cache(self) -> None:
        try:
            if not self.redis.available:
                return
            self.redis.delete(self.CACHE_KEY)
        except Exception:
            pass


class AgentSkillRegistry:
    """技能注册中心 —— 对标 Java AgentSkillRegistry。"""

    def __init__(self, cache: AgentSkillCacheManager | None = None) -> None:
        self.cache = cache or AgentSkillCacheManager()
        self._skills: dict[str, AgentSkill] = {}

    def register(self, skill: AgentSkill) -> None:
        self._skills[skill.skill_code] = skill
        self.cache.clear_cache()

    def register_many(self, skills: list[AgentSkill]) -> None:
        for s in skills:
            self._skills[s.skill_code] = s
        self.cache.clear_cache()

    def unregister(self, skill_code: str) -> None:
        self._skills.pop(skill_code, None)
        self.cache.clear_cache()

    def list_enabled(self) -> list[AgentSkill]:
        cached = self.cache.get_from_cache()
        if cached is not None:
            return cached
        skills = list(self._skills.values())
        self.cache.save_to_cache(skills)
        return skills

    def find_by_code(self, skill_code: str) -> AgentSkill | None:
        if not skill_code:
            return None
        target = skill_code.strip()
        return next((s for s in self.list_enabled() if s.skill_code == target), None)

    def masked_tools(self, loaded_skill_codes: set[str]) -> dict[str, str]:
        """未加载技能的工具被遮蔽，返回 {tool_id: skill_code}。"""
        masked: dict[str, str] = {}
        skills = self.list_enabled()
        for skill in skills:
            if skill.skill_code in loaded_skill_codes:
                continue
            for tool_id in skill.tool_ids:
                masked.setdefault(tool_id, skill.skill_code)
        for skill in skills:
            if skill.skill_code in loaded_skill_codes:
                for tool_id in skill.tool_ids:
                    masked.pop(tool_id, None)
        return masked


_registry: AgentSkillRegistry | None = None


def get_skill_registry() -> AgentSkillRegistry:
    global _registry
    if _registry is None:
        _registry = AgentSkillRegistry()
    return _registry
