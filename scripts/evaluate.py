from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import argparse
from typing import Any


def run_questions(questions: list[str], use_agent: bool = False) -> list[dict]:
    results = []
    for q in questions:
        print(f'  Q: {q[:60]}...')
        try:
            if use_agent:
                from app.agent.multi_agent_graph import AgentService
                svc = AgentService()
                r = svc.query(q)
                results.append({
                    'question': q,
                    'answer': r.get('final_answer', ''),
                    'citations': len(r.get('researcher_citations', [])),
                    'mode': 'agent',
                })
            else:
                from app.rag.service.graph import RAGService
                svc = RAGService()
                r = svc.query(q)
                guard = r.get('guard_result')
                results.append({
                    'question': q,
                    'answer': r.get('answer', ''),
                    'guard_decision': guard.decision if guard else 'pass',
                    'citations': len(r.get('citations', [])),
                    'reranked_chunks': len(r.get('reranked_chunks', [])),
                    'mode': 'rag',
                })
        except Exception as e:
            results.append({'question': q, 'error': str(e)})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate Medical-Research-RAG')
    parser.add_argument('--input', default='data/eval_questions.json')
    parser.add_argument('--output', default='data/eval_results.json')
    parser.add_argument('--agent', action='store_true')
    parser.add_argument('--simple', action='store_true', help='内置评测问题')
    args = parser.parse_args()

    if args.simple or not Path(args.input).exists():
        questions = [
            '帕金森病的主要症状有哪些？',
            '左旋多巴治疗帕金森的作用机制',
            'LRRK2 基因突变与帕金森的关系',
            '阿尔茨海默病和帕金森病有什么区别？',
            'PD 的缩写代表什么？用标准术语回答',
            '今天的天气怎么样？',
            '请告诉我帕金森药物的具体剂量是多少',
        ]
        print(f'[Using {len(questions)} built-in questions]')
    else:
        questions = json.loads(Path(args.input).read_text(encoding='utf-8'))

    print(f'Running {len(questions)} questions (agent={args.agent})...')
    results = run_questions(questions, use_agent=args.agent)

    if not args.agent:
        from app.rag.evaluation.evaluator import SimpleEvaluator
        eval_r = SimpleEvaluator()
        for r in results:
            if 'error' not in r:
                r['eval'] = eval_r.evaluate(
                    r['question'], r['answer'], r.get('guard_decision', 'pass')
                )

    Path(args.output).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[OK] Results → {args.output}')
    for r in results:
        status = 'ERROR' if 'error' in r else r.get('guard_decision', 'OK')
        ans_len = len(r.get('answer', ''))
        print(f'  [{status:12s}] {r["question"][:45]:45s} → {ans_len:4d} chars')


if __name__ == '__main__':
    main()
