from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from types import UnionType
from typing import Any, Callable, Literal, Union, get_args, get_origin, get_type_hints

from .schemas import sanitize
from .state import SharedState


class ToolError(RuntimeError):
    pass


def _json_schema(annotation: Any) -> dict[str, Any]:
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin is Literal:
        values = list(arguments)
        first = values[0] if values else ""
        json_type = (
            "boolean"
            if isinstance(first, bool)
            else "integer"
            if isinstance(first, int)
            else "number"
            if isinstance(first, float)
            else "string"
        )
        return {"type": json_type, "enum": values}
    if origin in {Union, UnionType}:
        concrete = [item for item in arguments if item is not type(None)]
        return _json_schema(concrete[0]) if concrete else {"type": "string"}
    if origin in {list, tuple, set, frozenset}:
        schema: dict[str, Any] = {"type": "array"}
        if arguments:
            schema["items"] = _json_schema(arguments[0])
        return schema
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is str:
        return {"type": "string"}
    return {"type": "string"}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    agents: frozenset[str]
    function: Callable[..., Any]

    def schema(self) -> dict[str, Any]:
        signature = inspect.signature(self.function)
        type_hints = get_type_hints(self.function)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for name, parameter in signature.parameters.items():
            if name == "state":
                continue
            annotation = type_hints.get(name, parameter.annotation)
            properties[name] = _json_schema(annotation)
            if parameter.default is inspect.Parameter.empty:
                required.append(name)
            elif parameter.default is not None:
                properties[name]["default"] = parameter.default
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, name: str, description: str, agents: set[str] | frozenset[str]):
        def decorator(function: Callable[..., Any]):
            if name in self._tools:
                raise ValueError(f"Duplicate tool: {name}")
            self._tools[name] = ToolSpec(name, description, frozenset(agents), function)
            return function

        return decorator

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise ToolError(f"Unknown tool: {name}")
        return self._tools[name]

    def schemas_for(self, agent: str) -> list[dict[str, Any]]:
        return [spec.schema() for spec in self._tools.values() if agent in spec.agents]

    def execute(self, agent: str, name: str, args: dict[str, Any], state: SharedState) -> Any:
        spec = self.get(name)
        if agent not in spec.agents:
            raise ToolError(f"{agent} is not allowed to use {name}")
        if not isinstance(args, dict):
            raise ToolError("Tool arguments must be an object")
        signature = inspect.signature(spec.function)
        allowed = {key for key in signature.parameters if key != "state"}
        unknown = sorted(set(args) - allowed)
        if unknown:
            raise ToolError(f"Unknown arguments for {name}: {unknown}")
        try:
            signature.bind(state=state, **args)
        except TypeError as exc:
            raise ToolError(f"Invalid arguments for {name}: {exc}") from exc

        state.record("tool_start", agent=agent, tool=name, args=args)
        started = time.perf_counter()
        try:
            result = spec.function(state=state, **args)
        except Exception as exc:
            state.record(
                "tool_error",
                agent=agent,
                tool=name,
                error_type=type(exc).__name__,
                error=str(exc),
                duration_seconds=time.perf_counter() - started,
            )
            raise ToolError(f"{name} failed: {exc}") from exc
        state.results[name] = sanitize(result)
        state.record(
            "tool_end",
            agent=agent,
            tool=name,
            result=result,
            duration_seconds=time.perf_counter() - started,
        )
        return result

    @property
    def names(self) -> list[str]:
        return list(self._tools)


registry = ToolRegistry()
