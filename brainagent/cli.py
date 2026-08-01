from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from .agent import BrainAgent
from .benchmark import run_suite
from .config import api_key_from_config, load_config
from .controlled_benchmark import (
    build_controlled_benchmark,
    merge_controlled_plan_results,
    run_controlled_plan_experiment,
)
from .llm import RuleBasedMockClient
from .output_quality import run_output_quality
from .rag import TwoStageRAG
from .reliability import run_reliability_benchmark
from .reliability_experiment import (
    DEFAULT_MODEL,
    METHODS,
    merge_and_analyze,
    preflight_acceptance,
    run_reliability_experiment,
    write_manifests,
)
from .reproduction import default_experiments, run_reproduction
from .schemas import sanitize
from .verifier import PrimeMinister


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "default.yaml"
DEFAULT_SUITE = PROJECT_ROOT / "benchmarks" / "paper_examples.json"
FULL_SUITE = PROJECT_ROOT / "benchmarks" / "brainagent_60_tasks.json"
PAPER_SUBJECTS = PROJECT_ROOT / "benchmarks" / "paper_subjects.json"
RELIABILITY_SUITE = PROJECT_ROOT / "benchmarks" / "eeg_workflow_reliability_v0.1.json"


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


def command_reproduce(args) -> int:
    available = {item.label: item for item in default_experiments()}
    aliases = {
        "v4-flash": "deepseek-v4-pro__deepseek-v4-flash",
        "early": "deepseek-v4-pro__deepseek-r1-distill-qwen-7b",
    }
    requested = [aliases.get(name, name) for name in args.experiments]
    missing = [name for name in requested if name not in available]
    if missing:
        raise ValueError(f"Unknown reproduction experiments: {missing}")
    summary = run_reproduction(
        args.config,
        args.suite,
        args.subjects,
        args.data_root,
        args.output,
        experiments=[available[name] for name in requested],
        repeats=args.repeats,
        workers=args.workers,
        task_limit=args.task_limit,
        subject_limit=args.subject_limit,
        task_ids=args.task_ids,
        subject_ids=args.subject_ids,
        retry_errors=not args.no_retry_errors,
    )
    _print(summary)
    return 0


def command_output_quality(args) -> int:
    summary = run_output_quality(
        args.config,
        args.subjects,
        args.data_root,
        args.output,
    )
    _print(summary)
    return 0


def command_verify_plan(args) -> int:
    config = load_config(args.config)
    verifier = PrimeMinister.from_config(config)
    value = json.loads(Path(args.plan).expanduser().resolve().read_text(encoding="utf-8"))
    if isinstance(value, list):
        value = {"thought": "CLI candidate plan", "plan": value}
    state = (
        json.loads(Path(args.state).expanduser().resolve().read_text(encoding="utf-8"))
        if args.state
        else {}
    )
    _print(verifier.review(args.agent, args.task, value, state).to_dict())
    return 0


def command_reliability_benchmark(args) -> int:
    config = load_config(args.config)
    verifier = PrimeMinister.from_config(config)
    summary = run_reliability_benchmark(verifier, args.suite, args.output)
    compact = {key: value for key, value in summary.items() if key != "records"}
    compact["output"] = str(Path(args.output).expanduser().resolve()) if args.output else None
    _print(compact)
    return 0 if summary["verdict_accuracy"] == 1.0 else 1


def command_reliability_experiment(args) -> int:
    if args.write_manifests:
        _print(write_manifests(args.output, args.suite, args.subjects))
        return 0
    if args.merge:
        report = merge_and_analyze(
            args.output,
            expected_per_method=args.expected_per_method,
            bootstrap_iterations=args.bootstrap_iterations,
        )
        accepted, reasons = preflight_acceptance(report)
        report["preflight_accepted"] = accepted
        report["preflight_rejection_reasons"] = reasons
        _print(report)
        if args.expected_per_method == 20:
            return 0 if accepted else 2
        return 0 if report.get("complete") else 2
    summary = run_reliability_experiment(
        args.config,
        args.suite,
        args.subjects,
        args.data_root,
        args.output,
        model=args.model,
        revision=args.revision,
        device=args.device,
        backend=args.backend,
        vllm_base_url=args.vllm_base_url,
        vllm_api_key=args.vllm_api_key,
        vllm_model=args.vllm_model,
        vllm_timeout=args.vllm_timeout,
        vllm_response_format=not args.no_vllm_response_format,
        nvidia_base_url=args.nvidia_base_url,
        nvidia_api_key=args.nvidia_api_key,
        nvidia_model=args.nvidia_model,
        nvidia_timeout=args.nvidia_timeout,
        siliconflow_base_url=args.siliconflow_base_url,
        siliconflow_api_key=args.siliconflow_api_key,
        siliconflow_model=args.siliconflow_model,
        siliconflow_timeout=args.siliconflow_timeout,
        supervisor_model=args.supervisor_model,
        supervisor_revision=args.supervisor_revision,
        supervisor_backend=args.supervisor_backend,
        methods=args.methods,
        phase=args.phase,
        manifest_path=args.manifest,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        max_attempts=args.max_attempts,
        stop_after=args.stop_after,
    )
    _print(summary)
    return 0


def command_build_controlled_benchmark(args) -> int:
    _print(build_controlled_benchmark(args.config, args.suite, args.output))
    return 0


def command_controlled_plan_experiment(args) -> int:
    if args.merge:
        summary = merge_controlled_plan_results(args.output)
        _print(summary)
        return 0 if summary["complete"] else 2
    summary = run_controlled_plan_experiment(
        args.config,
        args.benchmark,
        args.output,
        model=args.model,
        revision=args.revision,
        device=args.device,
        backend=args.backend,
        vllm_base_url=args.vllm_base_url,
        vllm_api_key=args.vllm_api_key,
        vllm_model=args.vllm_model,
        vllm_timeout=args.vllm_timeout,
        vllm_response_format=not args.no_vllm_response_format,
        methods=args.methods,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        max_attempts=args.max_attempts,
    )
    _print(summary)
    return 0


def _add_backend_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=["transformers", "vllm", "nvidia", "siliconflow"],
        default="transformers",
        help="LLM backend. Default preserves the original local Transformers protocol.",
    )
    parser.add_argument(
        "--vllm-base-url",
        default="http://127.0.0.1:8001/v1",
        help="OpenAI-compatible vLLM endpoint used when --backend vllm.",
    )
    parser.add_argument(
        "--vllm-api-key",
        default="EMPTY",
        help="API key placeholder for OpenAI-compatible vLLM endpoints.",
    )
    parser.add_argument(
        "--vllm-model",
        help="Optional served-model name if it differs from --model.",
    )
    parser.add_argument(
        "--vllm-timeout",
        type=int,
        default=120,
        help="Per-request timeout in seconds for vLLM requests.",
    )
    parser.add_argument(
        "--no-vllm-response-format",
        action="store_true",
        help="Disable OpenAI JSON response_format for older vLLM servers.",
    )
    parser.add_argument(
        "--nvidia-base-url",
        default="https://integrate.api.nvidia.com/v1",
        help="NVIDIA Build OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--nvidia-api-key",
        help="NVIDIA Build key. Prefer the NVIDIA_API_KEY environment variable.",
    )
    parser.add_argument(
        "--nvidia-model",
        help="Optional NVIDIA served-model name if it differs from --model.",
    )
    parser.add_argument(
        "--nvidia-timeout",
        type=int,
        default=120,
        help="Per-request NVIDIA Build timeout in seconds.",
    )
    parser.add_argument(
        "--siliconflow-base-url",
        default="https://api.siliconflow.cn/v1",
        help="SiliconFlow OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--siliconflow-api-key",
        help="SiliconFlow key. Prefer the SILICONFLOW_API_KEY environment variable.",
    )
    parser.add_argument(
        "--siliconflow-model",
        help="Optional SiliconFlow served-model name if it differs from --model.",
    )
    parser.add_argument(
        "--siliconflow-timeout",
        type=int,
        default=120,
        help="Per-request SiliconFlow timeout in seconds.",
    )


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

    reproduce = subparsers.add_parser(
        "reproduce", help="Run the resumable 60-task x 10-subject x 5-repeat paper protocol"
    )
    reproduce.add_argument("--suite", default=str(FULL_SUITE))
    reproduce.add_argument("--subjects", default=str(PAPER_SUBJECTS))
    reproduce.add_argument("--data-root", required=True)
    reproduce.add_argument("--output", required=True)
    reproduce.add_argument(
        "--experiments",
        nargs="+",
        default=["v4-flash", "early"],
        help="v4-flash, early, or an exact experiment label",
    )
    reproduce.add_argument("--repeats", type=int, default=5)
    reproduce.add_argument("--workers", type=int, default=4)
    reproduce.add_argument("--task-limit", type=int, default=0)
    reproduce.add_argument("--subject-limit", type=int, default=0)
    reproduce.add_argument("--task-ids", nargs="+", help="Optional exact benchmark task IDs")
    reproduce.add_argument("--subject-ids", nargs="+", help="Optional exact paper subject IDs")
    reproduce.add_argument("--no-retry-errors", action="store_true")
    reproduce.set_defaults(function=command_reproduce)

    quality = subparsers.add_parser(
        "output-quality", help="Run the paper appendix's nine output-quality cases on ISRUC I001-I005"
    )
    quality.add_argument("--subjects", default=str(PAPER_SUBJECTS))
    quality.add_argument("--data-root", required=True)
    quality.add_argument("--output", required=True)
    quality.set_defaults(function=command_output_quality)

    verify = subparsers.add_parser(
        "verify-plan",
        help="Run the Prime Minister on one candidate workflow without executing EEG tools",
    )
    verify.add_argument("--plan", required=True, help="JSON plan file")
    verify.add_argument("--agent", required=True, choices=["SleepAgent", "EmotionAgent"])
    verify.add_argument("--task", required=True)
    verify.add_argument("--state", help="Optional JSON state summary")
    verify.set_defaults(function=command_verify_plan)

    reliability = subparsers.add_parser(
        "reliability-benchmark",
        help="Evaluate constraint detection, amendment, and veto decisions",
    )
    reliability.add_argument("--suite", default=str(RELIABILITY_SUITE))
    reliability.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "results" / "eeg_cabinet_reliability_v0.1.json"),
    )
    reliability.set_defaults(function=command_reliability_benchmark)

    formal = subparsers.add_parser(
        "reliability-experiment",
        help="Run or merge the resumable Qwen3-8B EEG-Cabinet reliability experiment",
    )
    formal.add_argument("--suite", default=str(FULL_SUITE))
    formal.add_argument("--subjects", default=str(PAPER_SUBJECTS))
    formal.add_argument("--data-root", default="/home/quanyj/LIUDEMEI/data/raw/brainagent-paper")
    formal.add_argument("--output", required=True)
    formal.add_argument("--model", default=DEFAULT_MODEL)
    formal.add_argument("--revision")
    formal.add_argument("--device", default="cuda:0")
    _add_backend_args(formal)
    formal.add_argument(
        "--supervisor-model",
        help="Optional Supervisor/Prime Minister model; defaults to --model.",
    )
    formal.add_argument(
        "--supervisor-revision",
        help="Optional Supervisor/Prime Minister model revision label.",
    )
    formal.add_argument(
        "--supervisor-backend",
        choices=["transformers", "vllm", "nvidia", "siliconflow"],
        help=(
            "Optional Supervisor/Prime Minister backend; defaults to --backend. "
            "Use --backend vllm with --supervisor-backend nvidia for the hybrid setup."
        ),
    )
    formal.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    formal.add_argument("--phase", choices=["preflight", "full"], default="full")
    formal.add_argument("--manifest")
    formal.add_argument("--shard-index", type=int, default=0)
    formal.add_argument("--num-shards", type=int, default=2)
    formal.add_argument("--max-attempts", type=int, default=2)
    formal.add_argument("--stop-after", type=int, default=0)
    formal.add_argument("--write-manifests", action="store_true")
    formal.add_argument("--merge", action="store_true")
    formal.add_argument("--expected-per-method", type=int)
    formal.add_argument("--bootstrap-iterations", type=int, default=2000)
    formal.set_defaults(function=command_reliability_experiment)

    controlled = subparsers.add_parser(
        "build-controlled-benchmark",
        help="Build the frozen 60-clean plus 180-corrupted plan-only benchmark",
    )
    controlled.add_argument("--suite", default=str(FULL_SUITE))
    controlled.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "benchmarks" / "controlled_workflows_240.json"),
    )
    controlled.set_defaults(function=command_build_controlled_benchmark)

    controlled_run = subparsers.add_parser(
        "controlled-plan-experiment",
        help="Run the five methods on the 240-case plan-only controlled benchmark",
    )
    controlled_run.add_argument(
        "--benchmark",
        default=str(PROJECT_ROOT / "benchmarks" / "controlled_workflows_240.json"),
    )
    controlled_run.add_argument("--output", required=True)
    controlled_run.add_argument("--model", default=DEFAULT_MODEL)
    controlled_run.add_argument("--revision")
    controlled_run.add_argument("--device", default="cuda:0")
    _add_backend_args(controlled_run)
    controlled_run.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHODS),
        default=list(METHODS),
    )
    controlled_run.add_argument("--shard-index", type=int, default=0)
    controlled_run.add_argument("--num-shards", type=int, default=2)
    controlled_run.add_argument("--max-attempts", type=int, default=2)
    controlled_run.add_argument("--merge", action="store_true")
    controlled_run.set_defaults(function=command_controlled_plan_experiment)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.function(args))
