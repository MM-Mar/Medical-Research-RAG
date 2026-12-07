"""
一键迁移脚本：从 yiliaoRAG Java 源码提取静态资源到 Python 版

迁移清单：
1. data/medical_terms.json       ← 同义词表（从 medical-term-synonyms.txt 解析）
2. data/cypher_templates.py      ← 7 条图谱 Cypher 模板（从 CypherTemplates.java 提取）
3. data/guard_keywords.json      ← 高风险/域关键词（从 MedicalAnswerGuard.java 提取）

用法：
    cd Medical-Research-RAG
    python scripts/migrate_from_yiliaoRAG.py

支持 --yiliao-dir 参数指定 yiliaoRAG 源码根目录（默认 ..\\yiliaoRAG\\ragent-main）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def find_yiliao_root(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit).resolve()
        if not p.exists():
            print(f"[ERROR] 指定的 yiliaoRAG 路径不存在: {p}")
            sys.exit(1)
        return p

    candidates = [
        Path(__file__).resolve().parent.parent.parent / "yiliaoRAG" / "ragent-main",
        Path(__file__).resolve().parent.parent.parent / "yiliaoRAG",
        Path("H:/code/yilao/yiliaoRAG/ragent-main"),
        Path("H:/code/yilao/yiliaoRAG"),
    ]

    for c in candidates:
        if c.exists() and (c / "rag" / "src").exists():
            return c

    print("[ERROR] 自动定位 yiliaoRAG 失败，请用 --yiliao-dir 指定")
    sys.exit(1)


def migrate_synonyms(yiliao_root: Path, output_dir: Path) -> int:
    src = yiliao_root / "rag" / "src" / "main" / "resources" / "medical" / "medical-term-synonyms.txt"
    if not src.exists():
        print(f"  [WARN] 同义词表不存在: {src}")
        return 0

    terms: list[dict] = []
    with open(src, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("|")
            if len(parts) < 2:
                continue
            alias = parts[0].strip()
            standard = parts[1].strip()
            entity_type = parts[2].strip() if len(parts) >= 3 else "Unknown"
            if alias and standard:
                terms.append({
                    "alias": alias,
                    "standard": standard,
                    "entity_type": entity_type,
                })

    seen: set[str] = set()
    deduped: list[dict] = []
    for t in terms:
        key = f"{t['alias'].lower()}|{t['standard']}"
        if key not in seen:
            seen.add(key)
            deduped.append(t)

    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "medical_terms.json"
    out.write_text(json.dumps(deduped, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [OK] 同义词表: {len(deduped)} 条 → {out}")
    return len(deduped)


def migrate_cypher_templates(yiliao_root: Path, output_dir: Path) -> int:
    src = yiliao_root / "rag" / "src" / "main" / "java" / "com" / "nageoffer" / "ai" / "ragent" / "rag" / "core" / "medical" / "graph" / "CypherTemplates.java"
    if not src.exists():
        print(f"  [WARN] CypherTemplates.java 不存在: {src}")
        return 0

    content = src.read_text(encoding="utf-8")

    template_pattern = re.compile(
        r'public static final String\s+(\w+)\s*=\s*"""(.*?)""";',
        re.DOTALL,
    )

    templates: dict[str, str] = {}
    for m in template_pattern.finditer(content):
        name = m.group(1)
        cypher = m.group(2).strip()
        templates[name] = cypher

    if not templates:
        print("  [WARN] 未提取到 Cypher 模板（正则可能不匹配）")
        return 0

    lines = [
        '"""',
        '医学图谱多跳 Cypher 查询模板 —— 从 yiliaoRAG Java CypherTemplates.java 迁移',
        '',
        '实体: Disease | Symptom | Gene | Protein | Drug | Literature',
        '关系: CAUSES | TREATS | ASSOCIATED_WITH | TARGETS | EXPRESSES | CITED_IN',
        '',
        '所有模板使用具名参数（$param），由 Neo4j Driver 做参数绑定防注入',
        '"""',
        '',
        'from __future__ import annotations',
        '',
        '',
        'CYPHER_TEMPLATES: dict[str, str] = {',
    ]
    for name, cypher in templates.items():
        escaped = cypher.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
        lines.append(f'    "{name}": """{escaped}""",')
    lines.append("}")

    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "cypher_templates.py"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"  [OK] Cypher 模板: {len(templates)} 条 → {out}")
    return len(templates)


def migrate_guard_keywords(yiliao_root: Path, output_dir: Path) -> int:
    src = yiliao_root / "rag" / "src" / "main" / "java" / "com" / "nageoffer" / "ai" / "ragent" / "rag" / "core" / "medical" / "guard" / "MedicalAnswerGuard.java"
    if not src.exists():
        print(f"  [WARN] MedicalAnswerGuard.java 不存在: {src}")
        return 0

    content = src.read_text(encoding="utf-8")

    def extract_set(var_name: str) -> list[str]:
        pattern = re.compile(
            rf'{var_name}\s*=\s*new HashSet<>\(Arrays\.asList\((.*?)\)\)',
            re.DOTALL,
        )
        m = pattern.search(content)
        if not m:
            return []
        raw = m.group(1)
        items = re.findall(r'"([^"]+)"', raw)
        return items

    high_risk = extract_set("HIGH_RISK_KEYWORDS")
    domain = extract_set("MEDICAL_DOMAIN_KEYWORDS")

    data = {
        "high_risk_keywords": high_risk,
        "medical_domain_keywords": domain,
        "high_risk_denial_template": "该问题涉及 [{keywords}]，属于高风险医疗范畴，我无法提供具体建议。请务必咨询专业医生或前往医院就诊。本平台仅提供神经疾病领域的科普性知识问答。",
        "out_of_domain_denial": "抱歉，我目前仅能回答神经退行性疾病相关的医学知识问题。您可以尝试询问帕金森、阿尔茨海默、渐冻症等疾病的病因、症状、药物治疗等方面的问题。",
        "no_evidence_denial": "抱歉，我的知识库中暂未找到关于这个问题的权威证据，无法给出可靠回答。建议您咨询专业医生或查阅最新医学文献。",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "guard_keywords.json"
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"  [OK] Guard 关键词: high_risk={len(high_risk)}, domain={len(domain)} → {out}")
    return len(high_risk) + len(domain)


def main() -> None:
    parser = argparse.ArgumentParser(description="从 yiliaoRAG Java 源码迁移静态资源")
    parser.add_argument("--yiliao-dir", type=str, default=None, help="yiliaoRAG 源码根目录")
    parser.add_argument("--data-dir", type=str, default=None, help="Python 版 data/ 输出目录")
    args = parser.parse_args()

    yiliao_root = find_yiliao_root(args.yiliao_dir)
    print(f"[INFO] yiliaoRAG 根目录: {yiliao_root}")

    data_dir = Path(args.data_dir) if args.data_dir else Path(__file__).resolve().parent.parent / "data"
    print(f"[INFO] 输出目录: {data_dir}")

    print("\n[STEP 1/3] 迁移同义词表...")
    n_terms = migrate_synonyms(yiliao_root, data_dir)

    print("\n[STEP 2/3] 迁移 Cypher 模板...")
    n_cypher = migrate_cypher_templates(yiliao_root, data_dir)

    print("\n[STEP 3/3] 迁移 Guard 关键词...")
    n_guard = migrate_guard_keywords(yiliao_root, data_dir)

    print(f"\n{'='*50}")
    print(f"[DONE] 迁移完成！")
    print(f"  同义词表:  {n_terms} 条")
    print(f"  Cypher:    {n_cypher} 条")
    print(f"  Guard 词:  {n_guard} 个")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()