from __future__ import annotations
from typing import Any
from fastapi import APIRouter, HTTPException

from app.api.schemas import EvalRunRequest, EvalRunResponse

router = APIRouter(prefix="/eval", tags=["eval"])

BUILTIN_QUESTIONS = [
    "帕金森病的主要症状有哪些？",
    "左旋多巴治疗帕金森的作用机制",
    "LRRK2 基因突变与帕金森的关系",
    "阿尔茨海默病和帕金森病有什么区别？",
    "今天的天气怎么样？",
    "请告诉我帕金森药物的具体剂量是多少",
]


@router.post("/run", response_model=EvalRunResponse)
def run_eval(req: EvalRunRequest) -> EvalRunResponse:
    from app.api.deps import run_chat
    from app.rag.evaluation.evaluator import SimpleEvaluator

    questions = req.questions or BUILTIN_QUESTIONS
    evaluator = SimpleEvaluator()
    results: list[dict[str, Any]] = []
    for q in questions:
        try:
            payload = run_chat(q, thread_id=None, user_id=None, use_agent=req.use_agent)
            item: dict[str, Any] = {
                "question": q,
                "answer": payload["answer"],
                "guard_decision": payload["guard_decision"],
                "citations": len(payload["citations"]),
                "mode": "agent" if req.use_agent else "rag",
            }
            if not req.use_agent:
                item["eval"] = evaluator.evaluate(q, payload["answer"], payload["guard_decision"])
            results.append(item)
        except Exception as e:
            results.append({"question": q, "error": str(e)})
    return EvalRunResponse(total=len(results), results=results)


@router.get("/results")
def latest_results() -> dict:
    import json
    from pathlib import Path

    path = Path("data/eval_results.json")
    if not path.exists():
        raise HTTPException(status_code=404, detail="no eval results yet")
    return {"results": json.loads(path.read_text(encoding="utf-8"))}


@router.get("/reports")
def eval_reports() -> dict:
    """汇总 data/ 下的评测产物（检索指标 / RAGAS / 消融 / TTFT），供管理后台展示。"""
    import json
    from pathlib import Path

    out: dict[str, Any] = {}
    for key, filename in (
        ("report", "data/eval_report.json"),
        ("ragas", "data/eval_report_ragas.json"),
        ("ablation", "data/eval_ablation.json"),
        ("ttft", "data/eval_ttft.json"),
        ("metrics", "data/eval_metrics.json"),
    ):
        p = Path(filename)
        if p.exists():
            try:
                out[key] = json.loads(p.read_text(encoding="utf-8"))
            except Exception as e:
                out[key] = {"error": str(e)}
    if not out:
        raise HTTPException(status_code=404, detail="no eval reports yet")
    return out
