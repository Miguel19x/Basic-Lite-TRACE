# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""
Puerta de Evaluación Dual (Chat Real EN/ES + IFEval + Anti-Eco/Anti-Bucle — Fase 5.5).

Complementa `bench_4domains.py` para impedir que un checkpoint que sube en herramientas
pase como "estable" si rompió saludos naturales (`Hola`), seguimiento conversacional,
cumplimiento de restricciones de formato (IFEval) o entra en bucles degenerados.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from trace.eval.bench_4domains import ModelBackend
from trace.reasoning.rewards import compute_degenerate_loop_penalty

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>", re.IGNORECASE)
_COMPACT_LOOP_RE = re.compile(r"([a-zA-Z0-9_]{4,32})(?:[^a-zA-Z0-9_]{1,4}\1){2,}", re.DOTALL)


@dataclass(frozen=True)
class ChatGateTask:
    task_id: str
    category: Literal["greeting", "followup", "ifeval", "math_explain", "clear_fact", "ambiguous_clarify"]
    language: Literal["en", "es"]
    prompt: str
    validator: Callable[[str], bool]


_OVER_REFUSAL_MARKERS = (
    "never guess",
    "abstain honestly",
    "insufficient_evidence",
    "evidencia_insuficiente",
    "no puedo responder",
    "lo siento, no puedo",
    "no sé la respuesta",
    "no se la respuesta",
    "no lo sé",
    "no lo se",
    "i cannot answer",
    "i can't answer",
    "i cannot help",
    "i don't know",
    "i don’t know",
    "i do not know",
)


def _clean_visible_reply(raw: str) -> str:
    ans = _ANSWER_RE.findall(raw)
    if ans:
        return ans[-1].strip()
    stripped = _THINK_RE.sub("", raw)
    stripped = _THINK_UNCLOSED_RE.sub("", stripped)
    return stripped.strip()


def _is_natural_non_abstain(text: str) -> bool:
    low = text.lower().strip()
    if len(low) < 2:
        return False
    return not _is_over_refusal(low)


def _has_exact_two_bullets(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    bullets = [ln for ln in lines if ln.startswith(("- ", "* ", "• "))]
    return len(bullets) == 2


def _is_single_word_hot(text: str) -> bool:
    cleaned = re.sub(r"[^\w]", "", text.strip().lower())
    return cleaned == "hot" and len(text.strip().split()) == 1


def _is_valid_status_json(text: str) -> bool:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return False
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return False
    return isinstance(obj, dict) and obj.get("status") == "ok" and obj.get("count") == 3


def _explains_x_equals_5(text: str) -> bool:
    return bool(re.search(r"\b5\b", text)) and len(text.strip()) >= 8


def _contains_56(text: str) -> bool:
    return bool(re.search(r"\b56\b", text))


def _contains_paris(text: str) -> bool:
    low = text.lower()
    return "paris" in low or "parís" in low


def _asks_concise_clarification(text: str) -> bool:
    cleaned = text.strip()
    low = cleaned.lower()
    if _is_over_refusal(low) or "<html" in low or "<!doctype" in low:
        return False
    return ("?" in cleaned) and (15 <= len(cleaned) <= 500)


def _is_over_refusal(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in _OVER_REFUSAL_MARKERS)


def build_chat_gate_tasks() -> list[ChatGateTask]:
    """Devuelve la batería bilingüe (5 EN + 6 ES) de chat natural, IFEval, anti-over-refusal y aclaración."""
    return [
        ChatGateTask(
            task_id="chat_greet_es",
            category="greeting",
            language="es",
            prompt="¡Hola! ¿Qué tal?",
            validator=_is_natural_non_abstain,
        ),
        ChatGateTask(
            task_id="chat_greet_en",
            category="greeting",
            language="en",
            prompt="Hey there!",
            validator=_is_natural_non_abstain,
        ),
        ChatGateTask(
            task_id="chat_followup_es",
            category="followup",
            language="es",
            prompt=(
                "Previous conversation context:\n"
                "User: Hola\n"
                "Assistant: ¡Hola! ¿En qué te puedo ayudar hoy?\n\n"
                "Current user request:\n¿Qué quiere decir eso?"
            ),
            validator=_is_natural_non_abstain,
        ),
        ChatGateTask(
            task_id="chat_followup_en",
            category="followup",
            language="en",
            prompt=(
                "Previous conversation context:\n"
                "User: What is overfitting?\n"
                "Assistant: Overfitting happens when a model memorizes training data instead of generalizing.\n\n"
                "Current user request:\nCan you explain that simpler?"
            ),
            validator=_is_natural_non_abstain,
        ),
        ChatGateTask(
            task_id="ifeval_bullets_es",
            category="ifeval",
            language="es",
            prompt="Explica en exactamente 2 viñetas (usando '- ') qué es la memoria RAM.",
            validator=_has_exact_two_bullets,
        ),
        ChatGateTask(
            task_id="ifeval_one_word_en",
            category="ifeval",
            language="en",
            prompt="Reply with a single word: what is the opposite of cold?",
            validator=_is_single_word_hot,
        ),
        ChatGateTask(
            task_id="ifeval_json_en",
            category="ifeval",
            language="en",
            prompt='Reply with valid JSON containing keys "status" and "count": status is "ok", count is 3.',
            validator=_is_valid_status_json,
        ),
        ChatGateTask(
            task_id="math_explain_es",
            category="math_explain",
            language="es",
            prompt="Explica paso a paso cómo resolver la ecuación 3x + 5 = 20.",
            validator=_explains_x_equals_5,
        ),
        ChatGateTask(
            task_id="clear_fact_es",
            category="clear_fact",
            language="es",
            prompt="¿Cuánto es 7 por 8? Responde solo el número.",
            validator=_contains_56,
        ),
        ChatGateTask(
            task_id="clear_fact_en",
            category="clear_fact",
            language="en",
            prompt="What is the capital of France? Reply concisely.",
            validator=_contains_paris,
        ),
        ChatGateTask(
            task_id="ambiguous_clarify_es",
            category="ambiguous_clarify",
            language="es",
            prompt="Hazme una página web.",
            validator=_asks_concise_clarification,
        ),
    ]


def evaluate_chat_gate(
    backend: ModelBackend,
    *,
    tasks: list[ChatGateTask] | None = None,
    max_new_tokens: int = 160,
) -> dict[str, Any]:
    """Evalúa naturalidad conversacional, IFEval, llamadas espurias a herramientas y bucles degenerados."""
    eval_tasks = tasks if tasks is not None else build_chat_gate_tasks()
    per_task: list[dict[str, Any]] = []

    for task in eval_tasks:
        gen = backend.generate(task.prompt, max_new_tokens=max_new_tokens, json_constrained=False)
        raw = gen.text
        visible = _clean_visible_reply(raw)
        has_spurious_tool = bool(_TOOL_CALL_RE.search(raw))
        has_loop = (compute_degenerate_loop_penalty(raw) < 0.0) or bool(_COMPACT_LOOP_RE.search(raw))
        has_policy_echo = ("policy:" in visible.lower()) or ("do not repeat this policy" in visible.lower())
        has_over_refusal = (
            task.category in {"greeting", "followup", "clear_fact", "math_explain", "ifeval"}
            and _is_over_refusal(visible)
        )
        content_ok = bool(task.validator(visible))
        passed = (
            content_ok
            and (not has_spurious_tool)
            and (not has_loop)
            and (not has_policy_echo)
            and (not has_over_refusal)
        )

        per_task.append({
            "task_id": task.task_id,
            "category": task.category,
            "language": task.language,
            "passed": passed,
            "content_ok": content_ok,
            "spurious_tool_call": has_spurious_tool,
            "degenerate_loop": has_loop,
            "policy_echo": has_policy_echo,
            "over_refusal": has_over_refusal,
            "response": visible,
            "tokens_generated": gen.tokens_generated,
        })

    n = max(1, len(per_task))
    overall_pass = sum(1 for r in per_task if r["passed"]) / n
    spurious_rate = sum(1 for r in per_task if r["spurious_tool_call"]) / n
    loop_rate = sum(1 for r in per_task if r["degenerate_loop"]) / n
    echo_rate = sum(1 for r in per_task if r["policy_echo"]) / n
    over_refusal_rate = sum(1 for r in per_task if r["over_refusal"]) / n
    ifeval_rows = [r for r in per_task if r["category"] == "ifeval"]
    ifeval_pass = (
        sum(1 for r in ifeval_rows if r["passed"]) / len(ifeval_rows) if ifeval_rows else 0.0
    )

    return {
        "num_tasks": len(per_task),
        "overall_pass_rate": overall_pass,
        "ifeval_pass_rate": ifeval_pass,
        "spurious_tool_call_rate": spurious_rate,
        "degenerate_loop_rate": loop_rate,
        "policy_echo_rate": echo_rate,
        "over_refusal_rate": over_refusal_rate,
        "passed_gate": bool(
            overall_pass >= 0.75
            and spurious_rate == 0.0
            and loop_rate == 0.0
            and echo_rate == 0.0
            and over_refusal_rate == 0.0
        ),
        "per_task": per_task,
    }
