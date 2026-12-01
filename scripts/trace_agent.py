#!/usr/bin/env python3
# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""
CLI interactiva local para el agente Basic-Lite TRACE 2B (`Paged BitCOS v1.1` en CPU).

Características:
  - Motor nativo C (`libtrace_lm.so` + `libtrace_tokenizer.so`, `OMP_NUM_THREADS=2`).
  - Bucle agéntico multi-turno (`run_agent_loop`) con compactación y budget forcing.
  - Sandbox estricto (solo lectura por defecto; `--allow-write`, `--allow-exec` y `--allow-web` opt-in).
  - Enrutador de skills compactos (`SkillRouter`, activable/desactivable con `--skills`/`--no-skills`).
  - Modo de un solo disparo (`--prompt "..."`) o REPL interactivo (`/exit`, `/tools`, `/skills`).

Ejemplo de uso local:
  OMP_NUM_THREADS=2 PYTHONPATH=. ./venv/bin/python scripts/trace_agent.py \
      --prompt "Calcula (347 * 829) - 193 y explica paso a paso." --show-tools
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

from scripts.run_bench_4b import NativeTraceLMBackend
from trace.eval.agent_loop import AgentLoopResult, run_agent_loop
from trace.reasoning.dataset import DEFAULT_SYSTEM_PROMPT
from trace.reasoning.hybrid_dataset import HYBRID_SYSTEM_PROMPT
from trace.tir import L3Encyclopedia, Sandbox, SandboxPolicy, SkillRouter, TIRToolRegistry, WebToolClient
from trace.tir.sandbox import DEFAULT_ALLOWED_COMMANDS

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>?", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL | re.IGNORECASE)


def extract_answer_text(raw: str) -> str:
    """Extrae el contenido de `<answer>...</answer>` o limpia etiquetas internas (incluso `</think` sin `>`)."""
    matches = _ANSWER_RE.findall(raw)
    if matches:
        return matches[-1].strip()
    cleaned = _THINK_RE.sub("", raw)
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    cleaned = _TOOL_CALL_RE.sub("", cleaned)
    return cleaned.strip()


def format_agent_reply(
    res: AgentLoopResult,
    *,
    show_think: bool = False,
    show_tools: bool = False,
) -> str:
    """Formatea la respuesta del bucle agéntico para consola (limpia por defecto)."""
    sections: list[str] = []
    if show_tools and res.selected_skill:
        sections.append(f"[skill] {res.selected_skill}")
    if show_tools and res.tool_trace:
        for entry in res.tool_trace:
            sections.append(f"[tool turn={entry.turn}] {entry.tool}({entry.args}) -> {entry.compacted_response}")
    if show_think:
        thinks = [m.strip() for m in _THINK_RE.findall(res.transcript) if m.strip()]
        if thinks:
            sections.append("[think]\n" + "\n---\n".join(thinks))
    answer = extract_answer_text(res.final_text)
    sections.append(answer if answer else res.final_text.strip())
    return "\n\n".join(s for s in sections if s)


def format_history_assistant_turn(reply: str, *, system_mode: str) -> str:
    """Formatea un turno de asistente guardado en historial para coincidir con el formato de entrenamiento."""
    cleaned = reply.strip()
    if system_mode == "hybrid" and cleaned and "<think>" not in cleaned:
        return f"<think>\n</think>\n{cleaned}"
    return cleaned


def format_conversation_prompt(
    history: list[tuple[str, str]],
    user_prompt: str,
    *,
    max_history_turns: int = 4,
) -> str:
    """Construye un prompt con los últimos turnos del REPL para dar contexto a preguntas de seguimiento."""
    if not history:
        return user_prompt
    recent = history[-max(1, max_history_turns) :]
    lines = ["Previous conversation context:"]
    for prev_user, prev_assistant in recent:
        lines.append(f"User: {prev_user}")
        lines.append(f"Assistant: {prev_assistant}")
    lines.append(f"\nCurrent user request:\n{user_prompt}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Agente interactivo local Basic-Lite TRACE 2B (CPU C)")
    parser.add_argument(
        "--model",
        default="checkpoints/bitnet_2b_phase5_v3_fp16.bin",
        help="Ruta al binario Paged BitCOS v1.1 (.bin)",
    )
    parser.add_argument(
        "--tokenizer",
        default="checkpoints/bitnet_2b_phase5_v3_tok.bin",
        help="Ruta al tokenizador TRTK v2 (.bin)",
    )
    parser.add_argument("--workspace", default=".", help="Directorio raíz del sandbox local")
    parser.add_argument("--allow-write", action="store_true", help="Permite write_file y edit_file en el sandbox")
    parser.add_argument("--allow-exec", action="store_true", help="Permite run_cmd (comandos permitidos) en el sandbox")
    parser.add_argument("--allow-web", action="store_true", help="Habilita web_search y web_fetch (opt-in, anti-SSRF)")
    parser.add_argument("--l3-db", default=":memory:", help="Ruta a base SQLite FTS5 L3 (default: memoria)")
    parser.add_argument(
        "--skills",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Activa el enrutador compacto de skills (opt-in; default: --no-skills)",
    )
    parser.add_argument("--max-turns", type=int, default=8, help="Máximo de turnos por consulta (soporta buscar->escribir->probar->corregir)")
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="Presupuesto máximo de tokens por turno (soporta páginas HTML/scripts)")
    parser.add_argument("--max-ctx", type=int, default=4096, help="Ventana de contexto máxima del motor C (nativa 4K en 2B)")
    parser.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Imprime tokens crudos en vivo durante la generación (default: --no-stream para salida limpia)",
    )
    parser.add_argument(
        "--system-mode",
        choices=["phase5", "hybrid"],
        default="phase5",
        help="Prompt de sistema: 'phase5' (v1-v3) o 'hybrid' (Fase 5.5 con <think> ON/OFF)",
    )
    parser.add_argument(
        "--uncertainty-threshold",
        type=float,
        default=0.0,
        help="Umbral opcional de auto-verificación única si la confianza del Turno 1 cae debajo (0.0 desactiva; ej. 0.45)",
    )
    parser.add_argument(
        "--rep-penalty",
        type=float,
        default=1.0,
        help="Penalización de repetición opcional en modo interactivo (default: 1.0 = greedy puro + anti-bucle)",
    )
    parser.add_argument("--show-think", action="store_true", help="Muestra bloques <think> en la salida")
    parser.add_argument("--show-tools", action="store_true", help="Muestra skills y llamadas a herramientas")
    parser.add_argument("--prompt", default="", help="Consulta única no interactiva (si se omite, abre REPL)")
    return parser


def build_agent_runtime(
    args: argparse.Namespace,
) -> tuple[TIRToolRegistry, L3Encyclopedia, SkillRouter | None]:
    """Construye el registro TIR (sandbox, L3, web opt-in) y el SkillRouter según los flags CLI."""
    policy = SandboxPolicy(
        root_dir=Path(args.workspace).resolve(),
        allow_write=bool(args.allow_write),
        allowed_commands=DEFAULT_ALLOWED_COMMANDS if args.allow_exec else frozenset(),
    )
    sandbox = Sandbox(policy)
    l3_store = L3Encyclopedia(str(args.l3_db))
    web_client = WebToolClient() if args.allow_web else None
    registry = TIRToolRegistry(
        sandbox=sandbox,
        l3_store=l3_store,
        web_client=web_client,
        allow_web=bool(args.allow_web),
    )
    skill_router = SkillRouter() if args.skills else None
    return registry, l3_store, skill_router


class _StreamingBackendProxy:
    """Envuelve un backend para imprimir tokens en tiempo real cuando `stream=True`."""

    def __init__(self, backend: Any, *, stream: bool) -> None:
        self._backend = backend
        self._stream = bool(stream)

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        json_constrained: bool = False,
    ) -> Any:
        if not self._stream:
            return self._backend.generate(prompt, max_new_tokens=max_new_tokens, json_constrained=json_constrained)

        def _emit(chunk: str) -> None:
            sys.stdout.write(chunk)
            sys.stdout.flush()

        try:
            res = self._backend.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                json_constrained=json_constrained,
                on_token=_emit,
            )
            sys.stdout.write("\n")
            sys.stdout.flush()
            return res
        except TypeError:
            return self._backend.generate(prompt, max_new_tokens=max_new_tokens, json_constrained=json_constrained)


def run_single_prompt(
    prompt: str,
    backend: Any,
    registry: TIRToolRegistry,
    *,
    skill_router: SkillRouter | None = None,
    max_turns: int = 8,
    max_new_tokens: int = 1024,
    show_think: bool = False,
    show_tools: bool = False,
    stream: bool = False,
    uncertainty_threshold: float | None = None,
) -> str:
    """Ejecuta una consulta completa en `run_agent_loop` y devuelve el texto formateado."""
    active_backend = _StreamingBackendProxy(backend, stream=stream) if stream else backend
    res = run_agent_loop(
        prompt,
        active_backend,
        registry,
        max_turns=max_turns,
        max_new_tokens_per_turn=max(64, max_new_tokens),
        reserve_answer_tokens=min(64, max(24, max_new_tokens // 3)),
        json_constrained=False,
        skill_router=skill_router,
        uncertainty_threshold=uncertainty_threshold,
    )
    return format_agent_reply(res, show_think=show_think, show_tools=show_tools)


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "2")

    sys_prompt = HYBRID_SYSTEM_PROMPT if args.system_mode == "hybrid" else DEFAULT_SYSTEM_PROMPT
    registry, l3_store, skill_router = build_agent_runtime(args)
    backend = NativeTraceLMBackend(
        args.model,
        args.tokenizer,
        max_ctx=args.max_ctx,
        repetition_penalty=args.rep_penalty,
        detect_loops=True,
        system_prompt=sys_prompt,
    )
    if not (0.0 <= float(args.uncertainty_threshold) <= 1.0):
        raise ValueError("--uncertainty-threshold debe estar en [0.0, 1.0]")
    unc_thr = float(args.uncertainty_threshold) if args.uncertainty_threshold > 0.0 else None
    try:
        if args.prompt.strip():
            out = run_single_prompt(
                args.prompt.strip(),
                backend,
                registry,
                skill_router=skill_router,
                max_turns=args.max_turns,
                max_new_tokens=args.max_new_tokens,
                show_think=args.show_think,
                show_tools=args.show_tools,
                stream=bool(args.stream),
                uncertainty_threshold=unc_thr,
            )
            if not args.stream or args.show_tools or args.show_think:
                print(out)
            return

        history: list[tuple[str, str]] = []
        print("Basic-Lite TRACE 2B Agent (CPU local). Comandos: /tools, /skills, /clear, /exit")
        while True:
            try:
                user_prompt = input("\ntrace> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nSaliendo.")
                break
            if not user_prompt:
                continue
            if user_prompt in {"/exit", "/quit"}:
                break
            if user_prompt == "/clear":
                history.clear()
                print("Historial limpiado.")
                continue
            if user_prompt == "/tools":
                print("Herramientas activas:", ", ".join(registry.available_tools()))
                continue
            if user_prompt == "/skills":
                names = [s.name for s in skill_router.skills] if skill_router else []
                print("Skills activos:", ", ".join(names) if names else "(desactivados)")
                continue

            backend.conversation_history = list(history[-4:])
            active_backend = _StreamingBackendProxy(backend, stream=bool(args.stream)) if args.stream else backend
            loop_res = run_agent_loop(
                user_prompt,
                active_backend,
                registry,
                max_turns=args.max_turns,
                max_new_tokens_per_turn=max(64, args.max_new_tokens),
                reserve_answer_tokens=min(64, max(24, args.max_new_tokens // 3)),
                json_constrained=False,
                skill_router=skill_router,
                uncertainty_threshold=unc_thr,
            )
            out = format_agent_reply(loop_res, show_think=args.show_think, show_tools=args.show_tools)
            clean_reply = extract_answer_text(loop_res.final_text) or loop_res.final_text.strip()
            history.append((user_prompt, format_history_assistant_turn(clean_reply, system_mode=args.system_mode)))
            if not args.stream or args.show_tools or args.show_think:
                print(f"\n{out}")
    finally:
        backend.close()
        l3_store.close()


if __name__ == "__main__":
    sys.exit(main())
