from __future__ import annotations

import json
from typing import Any


AGENT_DESCRIPTIONS = {
    "SleepAgent": "Sleep staging, hypnograms, N3 slow waves, sleep architecture metrics and reports.",
    "EmotionAgent": "General EEG processing plus mental workload, fatigue and emotional stability analysis.",
}


def supervisor_dispatch_messages(
    query: str, history: list[dict[str, str]], state: dict[str, Any]
) -> list[dict[str, str]]:
    agents = "\n".join(f"- {name}: {description}" for name, description in AGENT_DESCRIPTIONS.items())
    system = f"""[BRAINAGENT_SUPERVISOR_DISPATCH]
You are the Central Orchestrator (Supervisor) for an EEG Analysis System.
You are strictly tool-free. Parse user intent and dispatch self-contained tasks to specialized agents.

AVAILABLE SUB-AGENTS
{agents}

ROUTING RULES
1. Map a single-domain request directly to one agent.
2. For multiple domains or causal questions, schedule every relevant agent in logical order.
3. Atomic requests must remain atomic. Do not append helpful downstream steps.
4. For high-level composite goals, decompose the complete requested workflow.
5. Use no dispatch only for chitchat, capability questions, or answers already present in state/history.
6. task_content must be executable without access to the full conversation.
7. You are tool-free and must never claim that a file was loaded or an analysis was performed without dispatch.
   An eeg_file path merely identifies the approved input. If current_system_state.loaded is false, any load or EEG-analysis
   request requires dispatch to an appropriate agent, including a request whose only action is loading the file.

Return one JSON object only:
{{
  "thought_process": "brief routing rationale",
  "needs_dispatch": true,
  "direct_response": null,
  "task_queue": [{{"target_agent": "SleepAgent", "task_content": "self-contained instruction"}}]
}}
"""
    user = json.dumps(
        {"conversation_history": history[-10:], "current_system_state": state, "user_input": query},
        ensure_ascii=False,
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def subagent_plan_messages(
    agent: str,
    task: str,
    tools: list[dict[str, Any]],
    shared_context: list[dict[str, Any]],
    state: dict[str, Any],
    error_feedback: str | None = None,
) -> list[dict[str, str]]:
    system = f"""[BRAINAGENT_SUBAGENT_PLAN:{agent}]
You are {agent}, a specialized EEG executor. You cannot see the global conversation.
You may use only the tools listed below. Every tool reads and updates shared state.

TOOL USAGE PROTOCOL
{json.dumps(tools, ensure_ascii=False)}

DECISION PROTOCOL
1. Focus strictly on the assigned task.
2. If current state or workflow context fully answers it, return an empty plan.
3. Otherwise decompose it into atomic goals and output the COMPLETE ordered tool sequence in one response.
4. Include user-specified parameters; use an empty object for unspecified defaults.
5. Never invent a tool or parameter. Respect prerequisites and file-path safety.
6. Preserve explicit sequencing words such as first, then, before, after, and finally in the tool order.
7. Do not omit an explicitly requested transformation, feature, plot, or report. A frequency-band-specific analysis or
   visualization requires EEGPreprocessor with that exact bandpass before the downstream tool.
8. Do not add optional plots, detectors, reports, or other analyses that the assigned task did not request.

Return one JSON object only:
{{"thought": "brief plan rationale", "plan": [{{"tool_name": "ExactToolName", "tool_args": {{}}}}]}}
"""
    user = {
        "assigned_task": task,
        "workflow_context": shared_context,
        "current_system_state": state,
    }
    if error_feedback:
        user["previous_execution_error"] = error_feedback
        user["instruction"] = "Repair the plan. Include only actions still needed to complete the assigned task."
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


def subagent_report_messages(
    agent: str,
    task: str,
    shared_context: list[dict[str, Any]],
    execution_results: list[dict[str, Any]],
    knowledge: list[dict[str, Any]],
    state: dict[str, Any],
) -> list[dict[str, str]]:
    system = f"""[BRAINAGENT_SUBAGENT_REPORT:{agent}]
You are {agent}. Synthesize completed tool outputs into a concise professional sub-report for the Supervisor.
State success or failure, include important numerical results, identify limitations, and use reference knowledge only
when it is relevant. Do not fabricate missing results. All medical interpretations are research-use only.
Return exactly one JSON object:
{{"status": "success" or "error", "agent": "{agent}", "task": "brief task", "result": "detailed report"}}
"""
    payload = {
        "assigned_task": task,
        "workflow_context": shared_context,
        "execution_outputs": execution_results,
        "reference_knowledge": knowledge,
        "current_system_state": state,
    }
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def supervisor_synthesis_messages(
    query: str, sub_reports: list[dict[str, Any]], state: dict[str, Any]
) -> list[dict[str, str]]:
    system = """[BRAINAGENT_SUPERVISOR_SYNTHESIS]
You are the tool-free BrainAgent Supervisor. Synthesize, do not concatenate, the sub-agent reports.
Address the user's original request, connect cross-domain findings only when supported, preserve numerical values,
state limitations, and end with a research-use/not-medical-diagnosis notice. Reply in the same language as the user.
Return one JSON object only: {"response": "final user-facing response"}.
"""
    payload = {"user_query": query, "sub_reports": sub_reports, "current_system_state": state}
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def self_reflection_messages(
    agent: str,
    task: str,
    tools: list[dict[str, Any]],
    plan: dict[str, Any],
    state: dict[str, Any],
) -> list[dict[str, str]]:
    system = f"""[EEG_RELIABILITY_SELF_REFLECTION:{agent}]
You are the same EEG planner performing exactly one complete self-review before execution.
Check whether your candidate workflow fully preserves the assigned intent, uses only available tools and arguments,
respects the current data state, and includes every necessary prerequisite. Return a complete replacement workflow,
even if no change is needed. Do not discuss the answer outside JSON.

AVAILABLE TOOLS
{json.dumps(tools, ensure_ascii=False)}

Return one JSON object only:
{{"thought": "brief self-review", "plan": [{{"tool_name": "ExactToolName", "tool_args": {{}}}}]}}
"""
    payload = {
        "assigned_task": task,
        "candidate_plan": plan,
        "current_system_state": state,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def llm_critic_messages(
    agent: str,
    task: str,
    tools: list[dict[str, Any]],
    plan: dict[str, Any],
    state: dict[str, Any],
) -> list[dict[str, str]]:
    system = f"""[EEG_RELIABILITY_INDEPENDENT_CRITIC:{agent}]
You are an independent EEG workflow critic with no access to the planner's hidden reasoning.
Audit the candidate against the assigned intent, available tool schemas, current state, prerequisites, ordering,
and EEG methodology. APPROVE a valid plan, AMEND a correctable plan, or VETO an unsupported/ambiguous plan.
For APPROVE or AMEND, return the full executable plan. For VETO, revised_plan must be an empty list.

AVAILABLE TOOLS
{json.dumps(tools, ensure_ascii=False)}

Return one JSON object only:
{{"verdict":"APPROVE|AMEND|VETO","critique":"brief reason",
  "revised_plan":[{{"tool_name":"ExactToolName","tool_args":{{}}}}]}}
"""
    payload = {
        "assigned_task": task,
        "candidate_plan": plan,
        "current_system_state": state,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def intent_coverage_messages(
    agent: str,
    task: str,
    plan: list[dict[str, Any]],
    state: dict[str, Any],
) -> list[dict[str, str]]:
    system = f"""[EEG_CABINET_INTENT_COVERAGE:{agent}]
You are the semantic coverage checker in a pre-execution EEG workflow gate.
Decide only whether the proposed workflow, together with already available state results, covers every explicit
analytical operation in the assigned task. Do not propose repairs. Do not demand optional analyses. An empty plan
is valid only when the current state already contains sufficient results for the complete task.
Return one JSON object only:
{{"covered":true|false,"missing_requirements":["concise missing operation"],
  "reason":"brief evidence-based explanation","confidence":0.0}}
"""
    payload = {
        "assigned_task": task,
        "candidate_plan": plan,
        "current_system_state": state,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
