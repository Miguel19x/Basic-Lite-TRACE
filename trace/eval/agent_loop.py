# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""
Bucle Agéntico Multi-Turno con Compactación de Salidas y Budget Forcing (Fase 5+).

Implementa:
  - `compact_tool_output`: compacta determinísticamente campos largos (`stdout`, `stderr`,
    `content`) preservando inicio y final con `...[truncated N chars]...`.
  - `truncate_at_tool_call_stop`: corta limpiamente justo tras `</tool_call>` para descartar
    texto alucinado antes de ejecutar la herramienta.
  - `apply_budget_forcing`: cuando una generación alcanza `turn_budget - reserve_tokens` dentro
    de un bloque `<think>` sin cerrar, añade `\n</think>\n` para forzar una continuación limpia.
  - `run_agent_loop`: ejecuta hasta `max_turns` turnos (p. ej. `run_cmd [error] -> edit_file ->
    run_cmd [pass] -> <answer>`), deteniéndose anticipadamente en `tool == "none"` o respuesta directa.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from trace.eval.bench_4domains import ModelBackend
from trace.tir.skills import SkillRouter

_COMPACT_PRIORITY_FIELDS = ("stdout", "stderr", "content")
_TOOL_CALL_CLOSE_RE = re.compile(r"</tool_call>", re.IGNORECASE)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)


class ToolRegistryLike(Protocol):
    def dispatch(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ToolTraceEntry:
    turn: int
    tool: str
    args: dict[str, Any]
    result: dict[str, Any]
    compacted_response: str


@dataclass
class AgentLoopResult:
    final_text: str
    turns_used: int
    tool_trace: list[ToolTraceEntry] = field(default_factory=list)
    budget_forced_count: int = 0
    tokens_used: int = 0
    transcript: str = ""
    response_confidence: float | None = None
    token_confidences: list[float] = field(default_factory=list)
    token_correctness: list[int] = field(default_factory=list)
    selected_skill: str | None = None
    effective_prompt: str = ""
    uncertainty_escalated: bool = False


def _truncate_middle(text: str, limit: int) -> str:
    """Recorta una cadena preservando cabeza y cola con `...[truncated N chars]...`."""
    if len(text) <= limit:
        return text
    if limit <= 0:
        return ""
    sample_marker = f"...[truncated {len(text)} chars]..."
    if limit <= len(sample_marker) + 2:
        return text[:limit]

    # Iterar hasta 3 veces para converger con el número exacto de dígitos en N
    avail = limit - len(sample_marker)
    head_len = avail // 2
    tail_len = avail - head_len
    for _ in range(3):
        omitted = len(text) - head_len - tail_len
        marker = f"...[truncated {omitted} chars]..."
        avail = limit - len(marker)
        if avail <= 0:
            return text[:limit]
        head_len = avail // 2
        tail_len = avail - head_len
    omitted = len(text) - head_len - tail_len
    marker = f"...[truncated {omitted} chars]..."
    if tail_len == 0:
        return f"{text[:head_len]}{marker}"
    return f"{text[:head_len]}{marker}{text[-tail_len:]}"


def compact_tool_output(result: dict[str, Any], max_chars: int = 800) -> str:
    """
    Serializa un resultado de herramienta a JSON compacto respetando `max_chars`.
    Recorta determinísticamente `stdout`, `stderr` y `content` (cabeza + cola) sin mutar `result`.
    """
    raw = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    if len(raw) <= max_chars:
        return raw

    compacted: dict[str, Any] = dict(result)
    str_keys = [k for k in _COMPACT_PRIORITY_FIELDS if isinstance(compacted.get(k), str)]
    str_keys.extend(
        k for k, v in compacted.items() if isinstance(v, str) and k not in _COMPACT_PRIORITY_FIELDS
    )

    if str_keys:
        # Calcular sobrecoste estructural del JSON sin los campos de texto largos
        skeleton = {k: ("" if k in str_keys else v) for k, v in compacted.items()}
        overhead = len(json.dumps(skeleton, ensure_ascii=False, separators=(",", ":")))
        remaining_budget = max(0, max_chars - overhead)

        # Repartir presupuesto proporcionalmente entre campos largos, dejando cortos intactos
        long_keys = [k for k in str_keys if len(compacted[k]) > 0]
        # Primero descontar campos cortos que caben sobrados
        per_field = remaining_budget // max(1, len(long_keys))
        flexible: list[str] = []
        for k in long_keys:
            encoded_len = len(json.dumps(compacted[k], ensure_ascii=False)) - 2
            if encoded_len <= per_field:
                remaining_budget -= encoded_len
            else:
                flexible.append(k)

        if flexible:
            # Dejar pequeño margen por caracteres escapados (\n, \")
            field_limit = max(32, (remaining_budget // len(flexible)) - 8)
            for k in flexible:
                compacted[k] = _truncate_middle(compacted[k], field_limit)

        # Ajuste fino si escapes JSON hicieron superar max_chars
        serialized = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
        for _ in range(4):
            if len(serialized) <= max_chars:
                return serialized
            excess = len(serialized) - max_chars
            longest_k = max(str_keys, key=lambda key: len(compacted[key]))
            cur_len = len(compacted[longest_k])
            new_limit = max(0, cur_len - excess - 4)
            compacted[longest_k] = _truncate_middle(compacted[longest_k], new_limit)
            serialized = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
        if len(serialized) <= max_chars:
            return serialized

    serialized = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
    return _truncate_middle(serialized, max_chars)


def truncate_at_tool_call_stop(text: str) -> str:
    """Corta la salida justo después de la primera etiqueta `</tool_call>`."""
    match = _TOOL_CALL_CLOSE_RE.search(text)
    if match is None:
        return text
    return text[: match.end()]


def _has_unclosed_think(text: str) -> bool:
    opens = [m.start() for m in _THINK_OPEN_RE.finditer(text)]
    if not opens:
        return False
    closes = [m.start() for m in _THINK_CLOSE_RE.finditer(text)]
    last_open = opens[-1]
    last_close = closes[-1] if closes else -1
    return last_open > last_close


def apply_budget_forcing(
    text: str,
    *,
    tokens_generated: int,
    turn_budget: int,
    reserve_tokens: int,
) -> tuple[str, bool]:
    """
    Si la generación alcanzó `turn_budget - reserve_tokens` con un `<think>` sin cerrar,
    añade `\n</think>\n` y devuelve `(texto_forzado, True)`.
    """
    threshold = max(1, turn_budget - reserve_tokens)
    if tokens_generated >= threshold and _has_unclosed_think(text):
        return f"{text}\n</think>\n", True
    return text, False


def _extract_tool_call_json(text: str) -> dict[str, Any] | None:
    match = _TOOL_CALL_BLOCK_RE.search(text)
    if match is None:
        return None
    inner = match.group(1).strip()
    try:
        parsed = json.loads(inner)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        return None
    return None


def run_agent_loop(
    prompt: str,
    backend: ModelBackend,
    registry: ToolRegistryLike,
    *,
    max_turns: int = 4,
    max_new_tokens_per_turn: int = 256,
    reserve_answer_tokens: int = 64,
    max_tool_output_chars: int = 800,
    json_constrained: bool = False,
    skill_router: SkillRouter | None = None,
    uncertainty_threshold: float | None = None,
) -> AgentLoopResult:
    """
    Ejecuta un bucle agéntico multi-turno con budget forcing y compactación de salidas.

    En cada turno:
      1. Genera hasta `max_new_tokens_per_turn - reserve_answer_tokens` tokens.
      2. Si se agotó el presupuesto dentro de `<think>` sin cerrar, fuerza `\n</think>\n` y
         lanza una continuación corta con `reserve_answer_tokens`.
      3. Si aparece `<tool_call>{...}</tool_call>` con una herramienta real (`tool != "none"`),
         recorta texto posterior alucinado, despacha en `registry`, compacta la respuesta en
         `<tool_response>...</tool_response>` y continúa al siguiente turno.
      4. Si `tool == "none"` o no hay `<tool_call>`, detiene el bucle y devuelve la respuesta final.
    """
    if max_turns < 1:
        raise ValueError("max_turns debe ser >= 1")

    has_reserve = 0 < reserve_answer_tokens < max_new_tokens_per_turn
    gen_budget = (
        max_new_tokens_per_turn - reserve_answer_tokens
        if has_reserve
        else max(1, max_new_tokens_per_turn)
    )

    selected_skill: str | None = None
    if skill_router is not None:
        effective_prompt, selected_skill = skill_router.inject(prompt)
    else:
        effective_prompt = prompt
    transcript = effective_prompt
    tool_trace: list[ToolTraceEntry] = []
    budget_forced_count = 0
    tokens_used = 0
    turns_used = 0
    final_text = ""
    last_response_confidence: float | None = None
    token_confs: list[float] = []
    token_corrs: list[int] = []
    uncertainty_escalated = False

    for turn in range(1, max_turns + 1):
        turns_used = turn
        gen = backend.generate(transcript, max_new_tokens=gen_budget, json_constrained=json_constrained)
        tokens_used += gen.tokens_generated
        last_response_confidence = gen.response_confidence
        token_confs.extend(gen.token_confidences)
        token_corrs.extend(gen.token_correctness)

        turn_text, forced = apply_budget_forcing(
            gen.text,
            tokens_generated=gen.tokens_generated,
            turn_budget=max_new_tokens_per_turn,
            reserve_tokens=reserve_answer_tokens,
        )
        if forced:
            budget_forced_count += 1
            cont_prompt = f"{transcript}\n{turn_text}"
            cont_budget = max(1, reserve_answer_tokens)
            cont_gen = backend.generate(
                cont_prompt,
                max_new_tokens=cont_budget,
                json_constrained=False,
            )
            tokens_used += cont_gen.tokens_generated
            last_response_confidence = cont_gen.response_confidence
            token_confs.extend(cont_gen.token_confidences)
            token_corrs.extend(cont_gen.token_correctness)
            turn_text = f"{turn_text}{cont_gen.text}"

        parsed_call = _extract_tool_call_json(turn_text)
        no_real_tool = parsed_call is None
        if not no_real_tool:
            tool_name = str(parsed_call.get("tool", "none"))
            tool_args = parsed_call.get("args", {})
            if tool_name == "none" or not isinstance(tool_args, dict):
                no_real_tool = True

        if no_real_tool:
            should_escalate = (
                uncertainty_threshold is not None
                and not uncertainty_escalated
                and turn == 1
                and not tool_trace
                and turn < max_turns
                and last_response_confidence is not None
                and float(last_response_confidence) < float(uncertainty_threshold)
            )
            if should_escalate:
                uncertainty_escalated = True
                if turn + 2 <= max_turns:
                    cue = (
                        "[Self-check: confidence was low. Calmly verify using a tool if needed, "
                        "ask one brief clarifying question if underspecified, or confirm your answer concisely.]"
                    )
                else:
                    cue = (
                        "[Self-check: confidence was low. Calmly review your previous answer without calling tools: "
                        "ask one brief clarifying question if underspecified, or confirm/correct your answer concisely.]"
                    )
                transcript = f"{transcript}\n{turn_text}\n{cue}"
                final_text = turn_text
                continue
            final_text = turn_text
            transcript = f"{transcript}\n{turn_text}"
            break

        assert parsed_call is not None
        tool_name = str(parsed_call.get("tool", "none"))
        tool_args = parsed_call.get("args", {})

        truncated = truncate_at_tool_call_stop(turn_text)
        raw_result = registry.dispatch(tool_name, tool_args)
        compacted = compact_tool_output(raw_result, max_chars=max_tool_output_chars)
        tool_trace.append(
            ToolTraceEntry(
                turn=turn,
                tool=tool_name,
                args=tool_args,
                result=raw_result,
                compacted_response=compacted,
            )
        )
        transcript = f"{transcript}\n{truncated}\n<tool_response>{compacted}</tool_response>"
        final_text = truncated

    return AgentLoopResult(
        final_text=final_text,
        turns_used=turns_used,
        tool_trace=tool_trace,
        budget_forced_count=budget_forced_count,
        tokens_used=tokens_used,
        transcript=transcript,
        response_confidence=last_response_confidence,
        token_confidences=token_confs,
        token_correctness=token_corrs,
        selected_skill=selected_skill,
        effective_prompt=effective_prompt,
        uncertainty_escalated=uncertainty_escalated,
    )
