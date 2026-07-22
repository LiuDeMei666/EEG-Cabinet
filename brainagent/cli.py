from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from .agent import BrainAgent
from .benchmark import run_suite
from .config import api_key_from_config, load_config
from .llm import RuleBasedMockClient
from .rag import TwoStageRAG
from .schemas import sanitize


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "default.yaml"
DEFAULT_SUITE = PROJECT_ROOT / "benchmarks" / "paper_examples.json"


def _print(value: Any) -> None:
    print(json.dumps(sanitize(value), ensure_ascii=False, indent=2))


def _agent(args, *, auto_mock: bool = False) -> BrainAgent:
    config = load_config(args.config)
    use_mock = bool(getattr(args, "mock", False) or (auto_mock and not api_key_from_config(config)))
    client = RuleBasedMockClient() if use_mock else None
    return BrainAgent(config, llm_client=client)


def command_run(args) -> int:
    agent = _agent(args)
    result = agent.run(args.query, args.eeg, args.annotation)
    _print(result)
    return 0


def command_chat(args) -> int:
    agent = _agent(args)
    print("BrainAgent interactive mode. Type 'exit' to quit.")
    while True:
        try:
            query = input("BrainAgent> ").strip()
        except EOFError:
            break
        if query.lower() in {"exit", "quit", "q"}:
            break
        if query:
            result = agent.run(query, args.eeg, args.annotation)
            print(result["response"])
            print(f"[run_id={result['run_id']}]")
    return 0


def command_index(args) -> int:
    config = load_config(args.config)
    counts = TwoStageRAG(config).build_indexes()
    _print({"indexed_chunks": counts, "index_dir": config["rag"]["index_dir"]})
    return 0


def command_benchmark(args) -> int:
    agent = _agent(args, auto_mock=True)
    summary = run_suite(agent, args.suite, args.eeg, args.annotation, args.limit)
    _print(summary)
    return 0 if summary["task_completion_rate"] == 1.0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BrainAgent EEG multi-agent MVP")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run one query")
    run.add_argument("--eeg", required=True)
    run.add_argument("--annotation")
    run.add_argument("--query", required=True)
    run.add_argument("--mock", action="store_true", help="Use deterministic offline LLM")
    run.set_defaults(function=command_run)

    chat = subparsers.add_parser("chat", help="Interactive query loop")
    chat.add_argument("--eeg", required=True)
    chat.add_argument("--annotation")
    chat.add_argument("--mock", action="store_true")
    chat.set_defaults(function=command_chat)

    index = subparsers.add_parser("index", help="Build shared/sleep/emotion RAG indexes")
    index.set_defaults(function=command_index)

    benchmark = subparsers.add_parser("benchmark", help="Run paper-example benchmark")
    benchmark.add_argument("--suite", default=str(DEFAULT_SUITE))
    benchmark.add_argument("--eeg", required=True)
    benchmark.add_argument("--annotation")
    benchmark.add_argument("--limit", type=int, default=0)
    benchmark.add_argument("--mock", action="store_true")
    benchmark.set_defaults(function=command_benchmark)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.function(args))

