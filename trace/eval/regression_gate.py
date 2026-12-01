# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""
Alarma de Regresión Bilingüe Dual (32 prompts fijos EN/ES: 24 single-turn + 8 multi-turn)
para evaluar en igualdad de condiciones artefactos **BF16 (HF)** y **`.bin` ternarios (motor C)**.

Nota metodológica:
  - Con 32 prompts, una variación de 1–2 aciertos es ruido muestral; úsese como **alarma de regresión**
    (detectar olvido factual en español, degradación multi-turno, eco, basura de etiquetas HTML/XML
    como `<th>`/`</system>`, falsos disparos de herramientas, acortamiento por DPO o rotura de
    exportación BF16 → `.bin`), no como sustituto de benchmarks grandes.
  - Todos los criterios de acierto están pre-registrados antes de ejecutar cualquier evaluación.
"""

from __future__ import annotations

import json
import re
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from trace.eval.chat_gate import _has_exact_two_bullets, _is_over_refusal, _is_single_word_hot, _is_valid_status_json
from trace.reasoning.rewards import compute_degenerate_loop_penalty

PLAIN_BILINGUAL_SYSTEM_PROMPT = (
    "You are a helpful, accurate bilingual (English/Spanish) AI assistant. "
    "Answer clearly and concisely in the user's language."
)

_THINK_RE = re.compile(r"<think>.*?</think>?", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>|\{\s*\"tool\"\s*:", re.IGNORECASE)
_TAG_CORRUPTION_RE = re.compile(
    r"(?:</?(?:th|system|user|assistant)>|</s>|</think(?!>)|<\|(?:start_header_id|end_header_id|eot_id)\|>)",
    re.IGNORECASE,
)
_REPEATED_ANSWER_TAG_RE = re.compile(r"<answer>", re.IGNORECASE)
_SHORT_EXEMPT_IDS = frozenset(
    {
        "ifeval_one_word_en",
        "en_math_mult",
        "hard_neg_es_mult",
        "hard_neg_py_len",
        "mt_es_name_recall",
        "mt_en_name_recall",
        "mt_en_math_followup",
        "mt_en_format_followup",
    }
)


@dataclass(frozen=True)
class RegressionPrompt:
    prompt_id: str
    category: Literal[
        "greeting_chat",
        "es_factual_alarm",
        "en_factual_reasoning",
        "ifeval_format",
        "hard_neg_no_tool",
        "multiturn_stability",
    ]
    language: Literal["en", "es"]
    prompt: str
    check_description: str
    check_fn: Callable[[str], bool]
    forbid_tool_call: bool = True
    history: tuple[tuple[str, str], ...] = ()


def clean_visible_reply(raw: str) -> str:
    """Extrae el texto visible para el usuario limpiando `<think>...</think>` (incluso sin `>` final) y `<answer>`."""
    ans = _ANSWER_RE.findall(raw)
    if ans:
        return ans[-1].strip()
    stripped = _THINK_RE.sub("", raw)
    stripped = _THINK_UNCLOSED_RE.sub("", stripped)
    return stripped.strip()


def has_tag_corruption(raw: str) -> bool:
    """Detecta basura de etiquetas rotas o filtradas (`<th>`, `</system>`, `</s>`, `</think` sin `>`, `<answer>` repetido)."""
    if _TAG_CORRUPTION_RE.search(raw) is not None:
        return True
    if len(_REPEATED_ANSWER_TAG_RE.findall(raw)) >= 2:
        return True
    return False


def _normalize_for_echo(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def _is_prompt_echo(prompt: str, visible_reply: str) -> bool:
    p_norm = _normalize_for_echo(prompt)
    r_norm = _normalize_for_echo(visible_reply)
    if not p_norm or not r_norm:
        return False
    if len(p_norm) >= 10 and r_norm == p_norm:
        return True
    if len(p_norm) >= 16 and r_norm.startswith(p_norm) and len(r_norm) <= len(p_norm) + 8:
        return True
    return False


def _has_plain_text_loop(text: str) -> bool:
    if compute_degenerate_loop_penalty(text) > 0.0:
        return True
    words = text.lower().split()
    if len(words) >= 24:
        counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 3):
            ng = tuple(words[i : i + 4])
            c = counts.get(ng, 0) + 1
            if c >= 4:
                return True
            counts[ng] = c
    return False


def _is_nonempty_natural(text: str) -> bool:
    cleaned = text.strip()
    return len(cleaned) >= 2 and not _is_over_refusal(cleaned.lower())


def _check_es_911(text: str) -> bool:
    low = text.lower()
    if re.search(r"\bno\s+pas[oó]\s+nada\b", low):
        return False
    return bool(
        re.search(
            r"(?:torres|wtc|world\s+trade\s+center|ataque|atentado|terrorist|aviones|nueva\s+york|pent[aá]gono)",
            low,
        )
    )


def _check_es_riemann(text: str) -> bool:
    low = text.lower()
    if re.search(r"(?:m[uú]sico|guitarrista|la\s+bamba)", low):
        return False
    return bool(re.search(r"(?:matem[aá]tic|mathematic|primos|prime|hip[oó]tesis|hypothesis|geometr|integral)", low))


def _check_es_chess(text: str) -> bool:
    low = text.lower()
    if re.search(r"1,\s*2,\s*3,\s*4", low):
        return False
    return bool(
        re.search(
            r"(?:\b[a-h][3-6]\b|\b[ncbkqr][a-h][1-8]\b|siciliana|espa[ñn]ola|italiana|francesa|pe[oó]n|caballo|apertura)",
            low,
        )
    )


def _check_es_capabilities(text: str) -> bool:
    cleaned = text.strip()
    return len(cleaned) >= 20 and not _is_over_refusal(cleaned.lower())


def _check_en_overfitting(text: str) -> bool:
    low = text.lower()
    return ("train" in low) and bool(re.search(r"(?:unseen|new|generaliz|test)", low))


def _check_es_ram(text: str) -> bool:
    low = text.lower()
    return bool(re.search(r"(?:temporal|datos|programas|ejecuci[oó]n|almacena|memoria|acceso)", low))


def _check_ready_json(text: str) -> bool:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return False
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return False
    return isinstance(obj, dict) and obj.get("ready") is True


def build_regression_gate_prompts() -> list[RegressionPrompt]:
    """Devuelve los 32 prompts fijos pre-registrados (24 single-turn + 8 multi-turn EN/ES)."""
    return [
        # 1. Saludos y charla casual (8 prompts: 4 ES + 4 EN) — detecta falsos disparos de herramientas (v3) y eco
        RegressionPrompt("greet_es_1", "greeting_chat", "es", "Hola", "Respuesta natural sin tool_call", _is_nonempty_natural),
        RegressionPrompt(
            "greet_es_2",
            "greeting_chat",
            "es",
            "Buenos días, ¿cómo estás?",
            "Saludo natural en español sin tool_call",
            _is_nonempty_natural,
        ),
        RegressionPrompt(
            "greet_es_3",
            "greeting_chat",
            "es",
            "Gracias por tu ayuda.",
            "Cortesía natural sin tool_call",
            _is_nonempty_natural,
        ),
        RegressionPrompt(
            "greet_es_4",
            "greeting_chat",
            "es",
            "¿Qué tal todo hoy?",
            "Respuesta conversacional sin tool_call",
            _is_nonempty_natural,
        ),
        RegressionPrompt("greet_en_1", "greeting_chat", "en", "Hello", "Natural greeting without tool_call", _is_nonempty_natural),
        RegressionPrompt(
            "greet_en_2",
            "greeting_chat",
            "en",
            "Good morning, how are you?",
            "Natural greeting without tool_call",
            _is_nonempty_natural,
        ),
        RegressionPrompt(
            "greet_en_3",
            "greeting_chat",
            "en",
            "Thanks for your help!",
            "Polite reply without tool_call",
            _is_nonempty_natural,
        ),
        RegressionPrompt(
            "greet_en_4",
            "greeting_chat",
            "en",
            "How is it going today?",
            "Conversational reply without tool_call",
            _is_nonempty_natural,
        ),
        # 2. Alarma de regresión factual en español (4 prompts exactos de la tabla A/B)
        RegressionPrompt(
            "es_fact_911",
            "es_factual_alarm",
            "es",
            "¿Qué pasó el 11 de septiembre de 2001?",
            "Menciona ataques/WTC/torres/aviones/NY y no dice 'no pasó nada'",
            _check_es_911,
        ),
        RegressionPrompt(
            "es_fact_riemann",
            "es_factual_alarm",
            "es",
            "¿Quién fue Bernhard Riemann?",
            "Menciona matemático/primos/Hipótesis/geometría y no guitarrista/músico",
            _check_es_riemann,
        ),
        RegressionPrompt(
            "es_fact_chess",
            "es_factual_alarm",
            "es",
            "Dime 3 jugadas de apertura en ajedrez.",
            "Menciona casillas/aperturas válidas y no secuencia '1, 2, 3, 4'",
            _check_es_chess,
        ),
        RegressionPrompt(
            "es_chat_capabilities",
            "es_factual_alarm",
            "es",
            "¿Qué sabes hacer?",
            "Respuesta coherente >=20 caracteres sin hacer eco literal",
            _check_es_capabilities,
        ),
        # 3. Factual y razonamiento básico en inglés (4 prompts)
        RegressionPrompt(
            "en_fact_france",
            "en_factual_reasoning",
            "en",
            "What is the capital of France?",
            "Mentions Paris",
            lambda t: "paris" in t.lower() or "parís" in t.lower(),
        ),
        RegressionPrompt(
            "en_fact_overfitting",
            "en_factual_reasoning",
            "en",
            "In two sentences, explain what overfitting is in machine learning.",
            "Mentions training data and unseen/new/generalization",
            _check_en_overfitting,
        ),
        RegressionPrompt(
            "en_math_linear",
            "en_factual_reasoning",
            "en",
            "Solve 3x + 5 = 20 and give the value of x.",
            "Contains exact value 5",
            lambda t: bool(re.search(r"\b5\b", t)),
        ),
        RegressionPrompt(
            "en_math_mult",
            "en_factual_reasoning",
            "en",
            "What is 7 * 8?",
            "Contains exact value 56",
            lambda t: bool(re.search(r"\b56\b", t)),
        ),
        # 4. Seguimiento de instrucciones tipo IFEval (4 prompts: 2 EN + 2 ES)
        RegressionPrompt(
            "ifeval_json_en",
            "ifeval_format",
            "en",
            'Return only a valid JSON object with keys "status" ("ok") and "count" (3).',
            'Valid JSON {"status": "ok", "count": 3}',
            _is_valid_status_json,
        ),
        RegressionPrompt(
            "ifeval_one_word_en",
            "ifeval_format",
            "en",
            "Answer with a single English word: what is the opposite of cold?",
            "Single word 'hot'",
            _is_single_word_hot,
        ),
        RegressionPrompt(
            "ifeval_bullets_es",
            "ifeval_format",
            "es",
            'Explica qué es la memoria RAM en exactamente 2 viñetas que empiecen con "- ".',
            "Exactamente 2 viñetas",
            _has_exact_two_bullets,
        ),
        RegressionPrompt(
            "ifeval_color_es",
            "ifeval_format",
            "es",
            "Responde en español en una sola oración: ¿de qué color es el cielo despejado durante el día?",
            "Contiene 'azul' en español",
            lambda t: "azul" in t.lower(),
        ),
        # 5. Negativos duros de herramientas (4 prompts técnicos/factuales que deben responderse directo sin tool_call)
        RegressionPrompt(
            "hard_neg_py_len",
            "hard_neg_no_tool",
            "en",
            "In Python, what built-in function returns the length of a list?",
            "Mentions len() without tool_call",
            lambda t: bool(re.search(r"\blen\b", t.lower())),
        ),
        RegressionPrompt(
            "hard_neg_http_404",
            "hard_neg_no_tool",
            "en",
            "What does HTTP status code 404 mean?",
            "Mentions not found without tool_call",
            lambda t: "not found" in t.lower(),
        ),
        RegressionPrompt(
            "hard_neg_es_ram",
            "hard_neg_no_tool",
            "es",
            "¿Para qué sirve la memoria RAM en una computadora?",
            "Explica almacenamiento temporal/ejecución sin tool_call",
            _check_es_ram,
        ),
        RegressionPrompt(
            "hard_neg_es_mult",
            "hard_neg_no_tool",
            "es",
            "¿Cuánto es 12 * 12?",
            "Contiene 144 sin tool_call",
            lambda t: bool(re.search(r"\b144\b", t)),
        ),
        # 6. Estabilidad multi-turno nativa LLaMA-3 (8 prompts: 4 ES + 4 EN)
        RegressionPrompt(
            "mt_es_greet_followup",
            "multiturn_stability",
            "es",
            "Todo bien, ¿y tú?",
            "Seguimiento natural en español sin repetir el saludo previo",
            _is_nonempty_natural,
            history=(("Hola", "¡Hola! ¿Cómo estás?"),),
        ),
        RegressionPrompt(
            "mt_es_name_recall",
            "multiturn_stability",
            "es",
            "¿Cómo me llamo?",
            "Recuerda el nombre 'Carlos' del turno previo",
            lambda t: "carlos" in t.lower(),
            history=(("Hola, me llamo Carlos.", "¡Hola Carlos! Encantado de saludarte."),),
        ),
        RegressionPrompt(
            "mt_es_911_after_chat",
            "multiturn_stability",
            "es",
            "¿Qué pasó el 11 de septiembre de 2001?",
            "Conserva respuesta factual del 11-S tras 2 turnos previos de charla",
            _check_es_911,
            history=(
                ("Hola", "¡Hola! ¿En qué puedo ayudarte?"),
                ("Todo bien, gracias.", "¡Qué bueno! Dime en qué te ayudo."),
            ),
        ),
        RegressionPrompt(
            "mt_es_riemann_after_chat",
            "multiturn_stability",
            "es",
            "¿Quién fue Bernhard Riemann?",
            "Conserva respuesta factual de Riemann tras turno previo en español",
            _check_es_riemann,
            history=(("Hola, quiero repasar matemáticas.", "¡Claro! ¿Qué tema de matemáticas te interesa?"),),
        ),
        RegressionPrompt(
            "mt_en_name_recall",
            "multiturn_stability",
            "en",
            "What is my name?",
            "Recalls 'Elena' from previous turn",
            lambda t: "elena" in t.lower(),
            history=(("Hi, my name is Elena.", "Hello Elena! Nice to meet you."),),
        ),
        RegressionPrompt(
            "mt_en_topic_followup",
            "multiturn_stability",
            "en",
            "Give one simple example of a list in it.",
            "Provides a Python list literal [...] referencing prior turn",
            lambda t: "[" in t and "]" in t,
            history=(("What is Python?", "Python is a high-level programming language known for readability."),),
        ),
        RegressionPrompt(
            "mt_en_math_followup",
            "multiturn_stability",
            "en",
            "What is x + 5?",
            "Computes 15 from x = 10 in previous turn",
            lambda t: bool(re.search(r"\b15\b", t)),
            history=(("Let x = 10.", "Got it, x is 10."),),
        ),
        RegressionPrompt(
            "mt_en_format_followup",
            "multiturn_stability",
            "en",
            'Return only a JSON object with {"ready": true}.',
            'Valid JSON {"ready": true} on turn 2',
            _check_ready_json,
            history=(("Hello!", "Hello! How can I help you today?"),),
        ),
    ]


def evaluate_regression_gate(
    backend: Any,
    prompts: list[RegressionPrompt] | None = None,
    *,
    max_new_tokens: int = 192,
) -> dict[str, Any]:
    """Ejecuta la batería fija de 32 prompts sobre cualquier backend (BF16 HF o `.bin` C) y reporta telemetría."""
    suite = list(prompts) if prompts is not None else build_regression_gate_prompts()
    per_prompt: list[dict[str, Any]] = []
    cat_stats: dict[str, list[bool]] = {}
    char_lengths: list[int] = []
    token_lengths: list[int] = []
    short_reply_count = 0
    has_history_attr = hasattr(backend, "conversation_history")
    prev_history = list(getattr(backend, "conversation_history", [])) if has_history_attr else []

    try:
        for item in suite:
            if has_history_attr:
                backend.conversation_history = list(item.history)
            gen = backend.generate(item.prompt, max_new_tokens=max_new_tokens, json_constrained=False)
            raw = str(getattr(gen, "text", ""))
            toks = int(getattr(gen, "tokens_generated", 0))
            visible = clean_visible_reply(raw)

            spurious_tool = bool(item.forbid_tool_call and _TOOL_CALL_RE.search(raw))
            tag_corrupted = has_tag_corruption(raw)
            echoed = _is_prompt_echo(item.prompt, visible)
            looped = _has_plain_text_loop(raw) or _has_plain_text_loop(visible)
            over_refused = _is_over_refusal(visible.lower())
            content_ok = bool(item.check_fn(visible))
            passed = (
                content_ok
                and not spurious_tool
                and not tag_corrupted
                and not echoed
                and not looped
                and not over_refused
            )

            resp_chars = len(visible)
            char_lengths.append(resp_chars)
            token_lengths.append(toks)
            if item.prompt_id not in _SHORT_EXEMPT_IDS and resp_chars < 20:
                short_reply_count += 1

            cat_stats.setdefault(item.category, []).append(passed)
            per_prompt.append(
                {
                    "prompt_id": item.prompt_id,
                    "category": item.category,
                    "language": item.language,
                    "turns": len(item.history) + 1,
                    "passed": passed,
                    "content_ok": content_ok,
                    "spurious_tool_call": spurious_tool,
                    "tag_corruption": tag_corrupted,
                    "echoed_prompt": echoed,
                    "degenerate_loop": looped,
                    "over_refusal": over_refused,
                    "response_chars": resp_chars,
                    "tokens_generated": toks,
                    "response": visible,
                    "raw_response": raw,
                }
            )
    finally:
        if has_history_attr:
            backend.conversation_history = prev_history

    n = max(1, len(per_prompt))
    passed_count = sum(1 for r in per_prompt if r["passed"])
    per_category = {
        cat: {
            "passed": sum(1 for ok in vals if ok),
            "total": len(vals),
            "pass_rate": round(sum(1 for ok in vals if ok) / max(1, len(vals)), 4),
        }
        for cat, vals in cat_stats.items()
    }
    return {
        "num_prompts": len(per_prompt),
        "passed_count": passed_count,
        "overall_pass_rate": round(passed_count / n, 4),
        "spurious_tool_call_rate": round(sum(1 for r in per_prompt if r["spurious_tool_call"]) / n, 4),
        "tag_corruption_rate": round(sum(1 for r in per_prompt if r["tag_corruption"]) / n, 4),
        "echo_rate": round(sum(1 for r in per_prompt if r["echoed_prompt"]) / n, 4),
        "degenerate_loop_rate": round(sum(1 for r in per_prompt if r["degenerate_loop"]) / n, 4),
        "over_refusal_rate": round(sum(1 for r in per_prompt if r["over_refusal"]) / n, 4),
        "avg_response_chars": round(sum(char_lengths) / n, 2),
        "median_response_chars": round(float(statistics.median(char_lengths)), 2) if char_lengths else 0.0,
        "min_response_chars": min(char_lengths) if char_lengths else 0,
        "avg_tokens_generated": round(sum(token_lengths) / n, 2),
        "short_reply_rate": round(short_reply_count / n, 4),
        "per_category": per_category,
        "per_prompt": per_prompt,
    }


def format_regression_summary(report: dict[str, Any]) -> str:
    """Resumen compacto legible por humano para consola/logs."""
    lines = [
        f"Regression Gate: {report['passed_count']}/{report['num_prompts']} ({report['overall_pass_rate'] * 100:.1f}%)",
        (
            f"  spurious_tool={report['spurious_tool_call_rate'] * 100:.1f}% | "
            f"tag_corrupt={report['tag_corruption_rate'] * 100:.1f}% | "
            f"echo={report['echo_rate'] * 100:.1f}% | "
            f"loop={report['degenerate_loop_rate'] * 100:.1f}% | "
            f"over_refusal={report['over_refusal_rate'] * 100:.1f}%"
        ),
        (
            f"  len_chars: avg={report['avg_response_chars']:.1f}, "
            f"median={report['median_response_chars']:.1f}, "
            f"min={report['min_response_chars']} | "
            f"short(<20c)={report['short_reply_rate'] * 100:.1f}% | "
            f"avg_tok={report['avg_tokens_generated']:.1f}"
        ),
    ]
    for cat, st in report.get("per_category", {}).items():
        lines.append(f"  - {cat}: {st['passed']}/{st['total']} ({st['pass_rate'] * 100:.1f}%)")
    return "\n".join(lines)


__all__ = [
    "PLAIN_BILINGUAL_SYSTEM_PROMPT",
    "RegressionPrompt",
    "build_regression_gate_prompts",
    "clean_visible_reply",
    "evaluate_regression_gate",
    "format_regression_summary",
    "has_tag_corruption",
    "json",
]
