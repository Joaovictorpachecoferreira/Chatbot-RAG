"""Linha de comando: servir a API, perguntar pelo terminal e avaliar a busca."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings
from .evaluation import evaluate, load_questions
from .pipeline import RAGPipeline


def _pipeline() -> RAGPipeline:
    settings = Settings.from_env()
    pipeline = RAGPipeline(settings)
    if settings.docs_dir.is_dir():
        pipeline.sync_folder()
    else:
        pipeline.load()
    return pipeline


def cmd_load(args: argparse.Namespace) -> int:
    pipeline = RAGPipeline(Settings.from_env())
    result = pipeline.sync_folder()
    stats = pipeline.store.stats()
    print(f"Arquivos na pasta: {result.found} | atualizados: {result.changed} | removidos: {result.removed}")
    chars = f"{stats['characters']:,}".replace(",", ".")
    print(f"No banco: {stats['documents']} documentos, {stats['chunks']} trechos, {chars} caracteres")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("chatbot_rag.main:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    answer = _pipeline().ask(" ".join(args.question), args.top_k)
    print(answer.answer)
    print()
    for source in answer.sources:
        mark = "*" if source.cited else " "
        where = f"{source.document} > {source.section}" if source.section else source.document
        print(f" {mark}[{source.number}] {where} (similaridade {source.score:.2f})")
    print(f"\nLLM: {answer.llm} | embeddings: {answer.embeddings} | {answer.elapsed_ms} ms")
    if answer.usage:
        print(f"Tokens: {answer.usage}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    report = evaluate(_pipeline(), load_questions(Path(args.questions)), top_k=args.top_k)
    if args.json:
        print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.summary())
    return 0 if report.hit_at_k >= args.min_hit else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chatbot-rag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("servir", help="sobe a API e a página de chat")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=cmd_serve)

    load = sub.add_parser("carregar", help="grava a pasta da base no banco SQLite")
    load.set_defaults(func=cmd_load)

    ask = sub.add_parser("perguntar", help="faz uma pergunta pelo terminal")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--top-k", type=int, default=None)
    ask.set_defaults(func=cmd_ask)

    ev = sub.add_parser("avaliar", help="mede a qualidade da busca com perguntas de teste")
    ev.add_argument("--questions", default="avaliacao/perguntas.json")
    ev.add_argument("--top-k", type=int, default=3)
    ev.add_argument("--min-hit", type=float, default=0.0, help="falha se hit@k ficar abaixo")
    ev.add_argument("--json", action="store_true")
    ev.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
