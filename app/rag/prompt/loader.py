from __future__ import annotations
import re
from pathlib import Path
from typing import Any

from app.infra.logger import logger

SECTION_PATTERN = re.compile(r"^---\s*section:\s*(\S+)\s*---$", re.MULTILINE)


def fill_slots(template: str, slots: dict[str, Any]) -> str:
    """把 {slot} / {slot:format} 占位符替换为实际值。"""
    def _repl(match: re.Match) -> str:
        name = match.group(1)
        if name in slots:
            return str(slots[name])
        return match.group(0)

    return re.sub(r"\{([a-zA-Z_][a-zA-Z0-9_]*)(?::[^}]*)?\}", _repl, template)


def cleanup_prompt(text: str) -> str:
    """压缩连续空行、去除行尾空白。"""
    lines = [line.rstrip() for line in text.splitlines()]
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def parse_sections(content: str) -> dict[str, str]:
    """解析 --- section: name --- 分节模板。"""
    sections: dict[str, str] = {}
    current_name: str | None = None
    current_lines: list[str] = []
    for line in content.splitlines():
        m = SECTION_PATTERN.match(line)
        if m:
            if current_name is not None:
                sections[current_name] = "\n".join(current_lines).strip()
            current_name = m.group(1)
            current_lines = []
        else:
            current_lines.append(line)
    if current_name is not None:
        sections[current_name] = "\n".join(current_lines).strip()
    return sections


class PromptTemplateLoader:
    """Prompt 模板加载器 —— 对标 Java PromptTemplateLoader。"""

    def __init__(self, base_dir: str | None = None) -> None:
        self.base_dir = Path(base_dir or "data/prompt_templates")
        self._cache: dict[str, str] = {}
        self._section_cache: dict[str, dict[str, str]] = {}
        self._builtin = self._load_builtin()

    @staticmethod
    def _load_builtin() -> dict[str, str]:
        """内置模板：文件不存在时兜底。"""
        from app.rag.prompt import templates as builtin

        return {
            "system_rag": builtin.SYSTEM_PROMPT,
            "rag_answer": builtin.RAG_ANSWER_PROMPT,
            "graph_question": builtin.GRAPH_QUESTION_PROMPT,
            "no_evidence": builtin.NO_EVIDENCE_PROMPT,
            "recommended_questions": builtin.RECOMMENDED_QUESTIONS_PROMPT,
            "chunk_format": builtin.CHUNK_FORMAT,
        }

    def load(self, path: str) -> str:
        if not path:
            raise ValueError("提示模板路径为空")
        if path in self._cache:
            return self._cache[path]

        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.base_dir / path
        if candidate.exists():
            content = candidate.read_text(encoding="utf-8")
        elif path in self._builtin:
            content = self._builtin[path]
        elif (self.base_dir / f"{path}.md").exists():
            content = (self.base_dir / f"{path}.md").read_text(encoding="utf-8")
        else:
            raise FileNotFoundError(f"提示模板不存在: {path}")

        self._cache[path] = content
        return content

    def render(self, path: str, slots: dict[str, Any] | None = None) -> str:
        template = self.load(path)
        filled = fill_slots(template, slots or {})
        return cleanup_prompt(filled)

    def load_section(self, path: str, section: str) -> str:
        if path not in self._section_cache:
            self._section_cache[path] = parse_sections(self.load(path))
        sections = self._section_cache[path]
        if section not in sections:
            raise KeyError(f"模板 section 不存在: {path} -> {section}")
        return sections[section]

    def render_section(self, path: str, section: str, slots: dict[str, Any] | None = None) -> str:
        return cleanup_prompt(fill_slots(self.load_section(path, section), slots or {}))

    def clear_cache(self) -> None:
        self._cache.clear()
        self._section_cache.clear()


_loader: PromptTemplateLoader | None = None


def get_prompt_loader() -> PromptTemplateLoader:
    global _loader
    if _loader is None:
        _loader = PromptTemplateLoader()
    return _loader
