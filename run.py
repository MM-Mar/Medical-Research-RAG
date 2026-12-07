#!/usr/bin/env python
from __future__ import annotations
import sys
import argparse


def run_api(host: str = '0.0.0.0', port: int = 8000, reload: bool = False) -> None:
    import uvicorn
    uvicorn.run('app.api.app:app', host=host, port=port, reload=reload)


def run_mcp(transport: str = 'stdio') -> None:
    from app.mcp.server import mcp
    mcp.run(transport=transport)


def show_graphs() -> None:
    from app.rag.service.graph import build_rag_graph
    from app.agent.multi_agent_graph import build_multi_agent_graph

    print('=' * 60)
    print('RAG LangGraph:')
    print('=' * 60)
    g1 = build_rag_graph()
    print(g1.get_graph().draw_mermaid())

    print('=' * 60)
    print('MultiAgent LangGraph:')
    print('=' * 60)
    g2 = build_multi_agent_graph()
    print(g2.get_graph().draw_mermaid())


def main() -> None:
    parser = argparse.ArgumentParser(description='Medical-Research-RAG')
    sub = parser.add_subparsers(dest='command')

    p_api = sub.add_parser('api', help='Run FastAPI server')
    p_api.add_argument('--host', default='0.0.0.0')
    p_api.add_argument('--port', type=int, default=8000)
    p_api.add_argument('--reload', action='store_true')

    p_mcp = sub.add_parser('mcp', help='Run MCP Server')
    p_mcp.add_argument('--transport', default='stdio', choices=['stdio', 'sse'])

    p_graphs = sub.add_parser('graphs', help='Print LangGraph diagrams')

    args = parser.parse_args()

    if args.command == 'api':
        run_api(args.host, args.port, args.reload)
    elif args.command == 'mcp':
        run_mcp(args.transport)
    elif args.command == 'graphs':
        show_graphs()
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
