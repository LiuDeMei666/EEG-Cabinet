from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brainagent.llm import TransformersJSONClient  # noqa: E402
from brainagent.prompts import subagent_plan_messages  # noqa: E402
from brainagent.registry import registry  # noqa: E402
from brainagent.schemas import validate_plan  # noqa: E402
from brainagent import tools as _registered_tools  # noqa: F401,E402


def gib(value: int) -> float:
    return round(value / (1024**3), 3)


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure local planner GPU memory after generation.")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worker-id", default="worker")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--hold-seconds", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device)
    device_index = 0 if device.index is None else device.index
    torch.cuda.set_device(device_index)
    torch.cuda.reset_peak_memory_stats(device_index)
    client = TransformersJSONClient(
        args.model,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        retries=0,
    )
    messages = subagent_plan_messages(
        "SleepAgent",
        "Load the EEG, perform sleep staging, detect N2 spindles, and generate a report.",
        registry.schemas_for("SleepAgent"),
        [],
        {
            "loaded": False,
            "channels": [],
            "sampling_rate": None,
            "duration_seconds": None,
            "available_results": [],
            "sleep_stage_count": 0,
        },
    )
    started = time.perf_counter()
    plan = client.generate(messages, args.model, validate_plan)
    elapsed = time.perf_counter() - started
    free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
    result = {
        "worker_id": args.worker_id,
        "model": args.model,
        "device": args.device,
        "generation_seconds": elapsed,
        "allocated_gib": gib(torch.cuda.memory_allocated(device_index)),
        "reserved_gib": gib(torch.cuda.memory_reserved(device_index)),
        "peak_allocated_gib": gib(torch.cuda.max_memory_allocated(device_index)),
        "device_used_gib": gib(total_bytes - free_bytes),
        "device_free_gib": gib(free_bytes),
        "device_total_gib": gib(total_bytes),
        "plan": plan["plan"],
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if args.hold_seconds > 0:
        time.sleep(args.hold_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
