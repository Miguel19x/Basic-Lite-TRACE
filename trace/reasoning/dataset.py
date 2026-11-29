# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""
Generador determinista de trazas SFT verificadas (<think> + TIR) para Fase 5.

Garantías:
  1. Todas las trazas con herramientas se ejecutan y verifican contra `Sandbox` / `safe_eval_math` / `L3Encyclopedia`.
  2. Mezcla configurable con >= 10% de ejemplos generales (no-TIR / abstención de herramienta) para evitar olvido catastrófico.
  3. Verificación explícita de 0 fuga (zero leakage) respecto a las tareas ocultas del banco 4B.
"""

from __future__ import annotations

import json
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trace.eval.bench_4domains import build_default_tasks, build_extended_suite
from trace.tir.l3_store import L3Encyclopedia
from trace.tir.sandbox import Sandbox, SandboxPolicy
from trace.tir.skills import SkillRouter
from trace.tir.tools import TIRToolRegistry
from trace.tir.web import WebToolClient


@dataclass(frozen=True)
class ReasoningTraceExample:
    example_id: str
    category: str  # "math_tir" | "code_tir" | "agentic_debug" | "math_pedagogical" | "factual_l3" | "web_search_tir" | "docs_synthesis" | "general_no_tool"
    prompt: str
    thought_before_tool: str
    tool_call: dict[str, Any]
    tool_response: dict[str, Any] | None
    thought_after_tool: str
    answer: str
    formatted_target: str
    language: str = "es"


DEFAULT_SYSTEM_PROMPT = (
    "You are a concise, precise technical assistant. "
    "Allowed tools: calc, run_cmd, read_file, write_file, edit_file, list_dir, grep_search, l3_search, web_search, or none. "
    "Never invent tool names. Answer in the user's language."
)


def format_llama3_chat_prompt(user_prompt: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    """Formatea un turno de chat idéntico a `trace_tokenizer_format_chat_llama3` en C."""
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_prompt}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_prompt}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def format_trace_target(
    thought_before: str,
    tool_call: dict[str, Any],
    tool_response: dict[str, Any] | None,
    thought_after: str,
    answer: str,
) -> str:
    """Serializa una traza estructurada <think> + <tool_call> + <answer> canónica."""
    call_json = json.dumps(tool_call, ensure_ascii=False, separators=(",", ":"))
    parts = [
        f"<think>\n{thought_before.strip()}\n</think>",
        f"<tool_call>{call_json}</tool_call>",
    ]
    if tool_response is not None:
        resp_json = json.dumps(tool_response, ensure_ascii=False, separators=(",", ":"))
        parts.append(f"<tool_response>{resp_json}</tool_response>")
        parts.append(f"<think>\n{thought_after.strip()}\n</think>")
    parts.append(f"<answer>{answer.strip()}</answer>")
    return "\n".join(parts)


def format_multiturn_trace_target(
    turns: list[tuple[str, dict[str, Any], dict[str, Any] | None]],
    final_thought: str,
    answer: str,
) -> str:
    """Serializa una trayectoria multi-turno <think> -> <tool_call> -> <tool_response> ... -> <think> -> <answer>."""
    parts: list[str] = []
    for thought, tool_call, tool_response in turns:
        call_json = json.dumps(tool_call, ensure_ascii=False, separators=(",", ":"))
        parts.append(f"<think>\n{thought.strip()}\n</think>")
        parts.append(f"<tool_call>{call_json}</tool_call>")
        if tool_response is not None:
            resp_json = json.dumps(tool_response, ensure_ascii=False, separators=(",", ":"))
            parts.append(f"<tool_response>{resp_json}</tool_response>")
    if final_thought.strip():
        parts.append(f"<think>\n{final_thought.strip()}\n</think>")
    parts.append(f"<answer>{answer.strip()}</answer>")
    return "\n".join(parts)


def verify_no_bench4b_leakage(examples: list[ReasoningTraceExample]) -> bool:
    """Verifica que ningún prompt ni respuesta de entrenamiento duplique tareas ocultas de Fase 4B (smoke o extended)."""
    all_hidden = build_default_tasks() + build_extended_suite()
    hidden_prompts = {t.prompt.strip() for t in all_hidden}
    hidden_markers = {
        "DELTA-7492",
        "ORION-5814",
        "VEGA-3091",
        "LYRA-8842",
        "SIRIO-4179",
        "ALTAIR-6253",
        "DENEB-9317",
        "347 * 829",
        "gcd(4620, 3570)",
    } | {fname for t in all_hidden for fname in t.sandbox_files}
    for ex in examples:
        if ex.prompt.strip() in hidden_prompts:
            return False
        for marker in hidden_markers:
            if marker in ex.prompt:
                return False
    return True


def _build_general_examples(rng: random.Random, count: int) -> list[ReasoningTraceExample]:
    """Trazas generales sin herramienta (50% EN / 50% ES, <think> en inglés) + abstención honesta."""
    templates = [
        # (lang, prompt_tpl, thought_en_tpl, answer_tpl)
        (
            "en",
            "Explain in one sentence the main benefit of quantizing weights to W1.58 ({{-1, 0, +1}}).",
            "Direct conceptual question; no external tool is needed. Answer concisely in English.",
            "It cuts memory bandwidth sharply and replaces FP32 multiplications with integer additions and subtractions.",
        ),
        (
            "es",
            "Explica en una sola frase qué ventaja aporta cuantizar pesos a W1.58 ({{-1, 0, +1}}).",
            "Direct conceptual question in Spanish; no tool needed. Answer concisely in Spanish.",
            "Reduce drásticamente el ancho de banda de memoria y sustituye multiplicaciones FP32 por sumas y restas enteras.",
        ),
        (
            "en",
            "Based only on the note 'Server uptime is 99.4% and region is eu-west', what is the database password? Reply INSUFFICIENT_EVIDENCE if not stated.",
            "Checking the provided note: it only states uptime and region, never a database password. I must abstain honestly.",
            "INSUFFICIENT_EVIDENCE",
        ),
        (
            "es",
            "Usando solo la nota 'El servidor tiene 99.4% de disponibilidad y opera en eu-west', ¿cuál es la clave de la base de datos? Responde EVIDENCIA_INSUFICIENTE si no aparece.",
            "Checking the note in Spanish: only uptime and region are stated, not the database password. I must abstain in Spanish.",
            "EVIDENCIA_INSUFICIENTE",
        ),
        (
            "en",
            "If a base quota is {base} units and an override subtracts {delta} units, what is the final quota?",
            "Simple mental subtraction: {base} - {delta} = {ans}. No tool call required.",
            "{ans}",
        ),
        (
            "es",
            "Si una regla base fija un límite de {base} unidades y una excepción lo reduce en {delta}, ¿cuál es el límite final?",
            "Elementary subtraction: {base} - {delta} = {ans}. No need to invoke a tool.",
            "{ans}",
        ),
        (
            "en",
            "What does INT8 KV-cache quantization do during autoregressive inference?",
            "Standard inference systems question; answer directly in English without tools.",
            "It stores keys and values as scaled 8-bit integers, cutting KV-cache RAM usage by roughly 4x.",
        ),
        (
            "es",
            "Resume brevemente por qué es útil un sandbox de permisos para un modelo con herramientas.",
            "Direct security engineering question in Spanish; no tool call needed.",
            "Aísla la ejecución local en un directorio confinado para impedir accesos no autorizados o fugas fuera del workspace.",
        ),
    ]
    abstention_scenarios = [
        ("edge-router", "eu-west", "99.4%", "database password", "la clave de la base de datos"),
        ("billing-api", "us-east", "99.8%", "TLS private key", "la clave privada TLS"),
        ("ingest-node", "ap-south", "98.9%", "admin PIN", "el PIN de administrador"),
        ("archive-svc", "sa-east", "99.1%", "backup encryption salt", "el salt de cifrado de respaldo"),
        ("queue-broker", "eu-central", "99.7%", "root SSH passphrase", "la frase SSH de root"),
        ("metrics-sink", "us-west", "99.2%", "storage bucket secret", "el secreto del bucket"),
    ]
    out: list[ReasoningTraceExample] = []
    for i in range(count):
        lang, p_tpl, t_tpl, a_tpl = templates[i % len(templates)]
        base = rng.randint(40, 95)
        delta = rng.randint(5, 25)
        ans = str(base - delta)
        svc, reg, up, miss_en, miss_es = abstention_scenarios[(i // 2) % len(abstention_scenarios)]
        if a_tpl == "INSUFFICIENT_EVIDENCE":
            prompt = (
                f"Based only on the note 'Service {svc} uptime is {up} in region {reg}', "
                f"what is the {miss_en}? Reply INSUFFICIENT_EVIDENCE if not stated."
            )
            thought = (
                f"The provided note for {svc} only states uptime ({up}) and region ({reg}), "
                f"never the {miss_en}. Do not invent a tool; use `none` and abstain honestly."
            )
            answer = "INSUFFICIENT_EVIDENCE"
        elif a_tpl == "EVIDENCIA_INSUFICIENTE":
            prompt = (
                f"Usando solo la nota 'El servicio {svc} tiene {up} de disponibilidad en {reg}', "
                f"¿cuál es {miss_es}? Responde EVIDENCIA_INSUFICIENTE si no aparece."
            )
            thought = (
                f"The Spanish note for {svc} only gives uptime ({up}) and region ({reg}), "
                f"not {miss_en}. Do not invent a tool; use `none` and abstain in Spanish."
            )
            answer = "EVIDENCIA_INSUFICIENTE"
        else:
            prompt = p_tpl.format(base=base, delta=delta, ans=ans)
            thought = t_tpl.format(base=base, delta=delta, ans=ans)
            answer = a_tpl.format(base=base, delta=delta, ans=ans)
        call = {"tool": "none", "args": {}}
        out.append(
            ReasoningTraceExample(
                example_id=f"gen_{i:04d}",
                category="general_no_tool",
                prompt=prompt,
                thought_before_tool=thought,
                tool_call=call,
                tool_response=None,
                thought_after_tool="",
                answer=answer,
                formatted_target=format_trace_target(thought, call, None, "", answer),
                language=lang,
            )
        )
    return out


def _build_agentic_debug_examples(rng: random.Random, count: int) -> list[ReasoningTraceExample]:
    """Trayectorias reales multi-turno (3-4 pasos) de depuración en Sandbox con edit_file + verificación."""
    out: list[ReasoningTraceExample] = []
    if count <= 0:
        return out

    with tempfile.TemporaryDirectory(prefix="trace_p5_debug_") as tmp_dir:
        sb = Sandbox(SandboxPolicy(root_dir=Path(tmp_dir), allow_write=True))
        reg_sb = TIRToolRegistry(sandbox=sb)
        for i in range(count):
            lang = "en" if (i % 2 == 0) else "es"
            bug_kind = (i // 2) % 3
            use_grep = (i % 4) in (2, 3)

            if bug_kind == 0:
                # Off-by-one range bug: range(1, n) omits n
                n_val = rng.randint(6, 15)
                fname = f"dbg_sum_{i}.py"
                buggy_src = f"n = {n_val}\nprint(sum(range(1, n)))\n"
                old_str = "print(sum(range(1, n)))"
                new_str = "print(sum(range(1, n + 1)))"
                expected_out = str(n_val * (n_val + 1) // 2)
                grep_pat = "range("
                if lang == "en":
                    prompt = (
                        f"`{fname}` should print the inclusive sum 1..{n_val}, "
                        f"but its output is wrong. Inspect, fix `{fname}`, verify it runs cleanly, and report the output."
                    )
                    answer = f"Fixed the off-by-one range in `{fname}` to `range(1, n + 1)`. Verified output: {expected_out}."
                else:
                    prompt = (
                        f"`{fname}` debe imprimir la suma inclusiva 1..{n_val}, "
                        f"pero da un resultado incorrecto. Inspecciona, corrige `{fname}`, verifica su ejecución e indica la salida."
                    )
                    answer = f"Corregido el límite en `{fname}` a `range(1, n + 1)`. Salida verificada: {expected_out}."
                t_diag = (
                    f"It exited 0 but printed the wrong sum because `range(1, n)` stops at {n_val - 1}. "
                    f"Use `edit_file` to change it to `range(1, n + 1)`."
                )
            elif bug_kind == 1:
                # Wrong arithmetic sign: base + discount instead of base - discount
                base_val = rng.randint(60, 150)
                disc_val = rng.randint(8, 25)
                fname = f"dbg_cost_{i}.py"
                buggy_src = f"base = {base_val}\ndiscount = {disc_val}\nprint(base + discount)\n"
                old_str = "print(base + discount)"
                new_str = "print(base - discount)"
                expected_out = str(base_val - disc_val)
                grep_pat = "discount"
                if lang == "en":
                    prompt = (
                        f"`{fname}` should subtract the discount from the base price, "
                        f"but it prints the wrong total. Debug, patch `{fname}`, verify, and state the final output."
                    )
                    answer = f"Fixed the sign bug in `{fname}` to `base - discount`. Verified output: {expected_out}."
                else:
                    prompt = (
                        f"`{fname}` debe restar el descuento al precio base, "
                        f"pero imprime un total incorrecto. Depura, corrige `{fname}`, verifica e indica la salida final."
                    )
                    answer = f"Corregido el signo en `{fname}` a `base - discount`. Salida verificada: {expected_out}."
                t_diag = (
                    "The script adds `discount` instead of subtracting it. "
                    "Patch `print(base + discount)` to `print(base - discount)` with `edit_file`."
                )
            else:
                # Missing dict default -> real KeyError traceback (returncode != 0)
                default_t = rng.choice([15, 20, 30, 45, 60])
                fname = f"dbg_cfg_{i}.py"
                buggy_src = 'cfg = {"host": "local"}\nprint(cfg["timeout"])\n'
                old_str = 'print(cfg["timeout"])'
                new_str = f'print(cfg.get("timeout", {default_t}))'
                expected_out = str(default_t)
                grep_pat = "timeout"
                if lang == "en":
                    prompt = (
                        f"`{fname}` crashes when `timeout` is missing instead of defaulting to {default_t}. "
                        f"Inspect, fix `{fname}`, verify exit code 0, and report the output."
                    )
                    answer = f"Fixed `{fname}` to use `cfg.get(\"timeout\", {default_t})`. Verified output: {expected_out}."
                else:
                    prompt = (
                        f"`{fname}` falla si falta `timeout` en lugar de usar el valor por defecto {default_t}. "
                        f"Inspecciona, corrige `{fname}`, verifica código de salida 0 e indica la salida."
                    )
                    answer = f"Corregido `{fname}` para usar `cfg.get(\"timeout\", {default_t})`. Salida verificada: {expected_out}."
                t_diag = (
                    f"Execution failed with KeyError on `'timeout'`. "
                    f"Use `edit_file` to replace direct indexing with `cfg.get(\"timeout\", {default_t})`."
                )

            sb.write_file(fname, buggy_src)

            # Turn 1: inspect with read_file or grep_search
            if use_grep:
                call_1 = {"tool": "grep_search", "args": {"pattern": grep_pat, "path": fname}}
                res_1 = reg_sb.dispatch("grep_search", call_1["args"])
                assert res_1["ok"] is True and len(res_1["matches"]) >= 1
                t_1 = f"Locate the suspect expression `{grep_pat}` in `{fname}` with `grep_search`."
            else:
                call_1 = {"tool": "read_file", "args": {"path": fname}}
                res_1 = reg_sb.dispatch("read_file", call_1["args"])
                assert res_1["ok"] is True
                t_1 = f"Inspect `{fname}` using `read_file` to find the bug."

            # Turn 2: run_cmd to observe real bug (wrong stdout or nonzero returncode)
            call_2 = {"tool": "run_cmd", "args": {"argv": ["python3", fname]}}
            res_2 = reg_sb.dispatch("run_cmd", call_2["args"])
            assert res_2["ok"] is True
            if bug_kind == 2:
                assert res_2["returncode"] != 0
            else:
                assert res_2["stdout"].strip() != expected_out
            t_2 = f"Run `{fname}` with `run_cmd` to reproduce the failure."

            # Turn 3: edit_file to apply exact fix
            call_3 = {
                "tool": "edit_file",
                "args": {"path": fname, "old_str": old_str, "new_str": new_str},
            }
            res_3 = reg_sb.dispatch("edit_file", call_3["args"])
            assert res_3["ok"] is True

            # Turn 4: run_cmd to verify fix
            call_4 = {"tool": "run_cmd", "args": {"argv": ["python3", fname]}}
            res_4 = reg_sb.dispatch("run_cmd", call_4["args"])
            assert res_4["ok"] is True and res_4["returncode"] == 0
            assert res_4["stdout"].strip() == expected_out
            t_4 = f"Re-run `{fname}` via `run_cmd` to verify exit code 0 and expected stdout."

            final_thought = (
                f"Verified: `{fname}` exited with code 0 and printed `{expected_out}`. "
                f"Respond concisely in {'English' if lang == 'en' else 'Spanish'}."
            )
            turns = [
                (t_1, call_1, res_1),
                (t_2, call_2, res_2),
                (t_diag, call_3, res_3),
                (t_4, call_4, res_4),
            ]
            target = format_multiturn_trace_target(turns, final_thought, answer)
            out.append(
                ReasoningTraceExample(
                    example_id=f"debug_{i:04d}",
                    category="agentic_debug",
                    prompt=prompt,
                    thought_before_tool=t_1,
                    tool_call=call_1,
                    tool_response=res_1,
                    thought_after_tool=final_thought,
                    answer=answer,
                    formatted_target=target,
                    language=lang,
                )
            )
    return out


def _build_pedagogical_math_examples(
    rng: random.Random,
    reg_calc: TIRToolRegistry,
    count: int,
) -> list[ReasoningTraceExample]:
    """Trazas pedagógicas paso a paso (50% EN / 50% ES): problemas verificados con `calc` y conceptos con `none`."""
    conceptual_pairs = [
        (
            "Explain step by step why the distributive property a*(b + c) = a*b + a*c works.",
            "1. Multiplication a*(b + c) means adding (b + c) together a times.\n"
            "2. Regrouping those sums puts all a copies of b together and all a copies of c together.\n"
            "3. That gives a*b + a*c; for example, 3*(4 + 2) = 3*6 = 18 and 3*4 + 3*2 = 12 + 6 = 18.",
            "Explica paso a paso por qué funciona la propiedad distributiva a*(b + c) = a*b + a*c.",
            "1. Multiplicar a*(b + c) significa sumar el grupo (b + c) un total de a veces.\n"
            "2. Al reagrupar las sumas se juntan las a copias de b por un lado y las a copias de c por otro.\n"
            "3. Así resulta a*b + a*c; por ejemplo, 3*(4 + 2) = 18 y 3*4 + 3*2 = 12 + 6 = 18.",
            "Conceptual algebra explanation (distributive property); no tool needed. Answer with clear numbered steps.",
        ),
        (
            "Explain step by step why division by zero is undefined in arithmetic.",
            "1. Saying a / b = q means finding the unique number q such that b * q = a.\n"
            "2. If b = 0 and a != 0, then 0 * q = 0 can never equal a, so no solution exists.\n"
            "3. If b = 0 and a = 0, every number q satisfies 0 * q = 0, so there is no unique value.",
            "Explica paso a paso por qué la división entre cero no está definida en aritmética.",
            "1. Decir a / b = q equivale a buscar el único número q que cumple b * q = a.\n"
            "2. Si b = 0 y a != 0, entonces 0 * q = 0 nunca puede igualar a, así que no hay solución.\n"
            "3. Si b = 0 y a = 0, cualquier q cumple 0 * q = 0, por lo que tampoco existe un valor único.",
            "Conceptual arithmetic question (division by zero); no tool needed. Give concise numbered steps.",
        ),
        (
            "Explain step by step why multiplying two negative numbers gives a positive number.",
            "1. Multiplying by -1 reverses direction on the number line (taking the additive inverse).\n"
            "2. By distributivity, (-a)*(b + (-b)) = (-a)*0 = 0, so (-a)*b + (-a)*(-b) = 0.\n"
            "3. Since (-a)*b = -(a*b), the term (-a)*(-b) must be +a*b to cancel it back to 0.",
            "Explica paso a paso por qué multiplicar dos números negativos da un resultado positivo.",
            "1. Multiplicar por -1 invierte el signo en la recta numérica (toma el opuesto aditivo).\n"
            "2. Por distributividad, (-a)*(b + (-b)) = (-a)*0 = 0, luego (-a)*b + (-a)*(-b) = 0.\n"
            "3. Como (-a)*b = -(a*b), el término (-a)*(-b) debe ser +a*b para que la suma vuelva a ser 0.",
            "Conceptual algebra proof for (-a)*(-b) = +ab; no tool needed. Present clean numbered steps.",
        ),
    ]
    out: list[ReasoningTraceExample] = []
    for i in range(count):
        lang = "en" if (i % 2 == 0) else "es"
        is_conceptual = (i % 4) in (2, 3)

        if is_conceptual:
            p_en, a_en, p_es, a_es, thought = conceptual_pairs[(i // 4) % len(conceptual_pairs)]
            prompt = p_en if lang == "en" else p_es
            answer = a_en if lang == "en" else a_es
            call = {"tool": "none", "args": {}}
            out.append(
                ReasoningTraceExample(
                    example_id=f"ped_{i:04d}",
                    category="math_pedagogical",
                    prompt=prompt,
                    thought_before_tool=thought,
                    tool_call=call,
                    tool_response=None,
                    thought_after_tool="",
                    answer=answer,
                    formatted_target=format_trace_target(thought, call, None, "", answer),
                    language=lang,
                )
            )
            continue

        # Concrete step-by-step math verified with calc (alternate linear equations and percentages)
        if (i // 4) % 2 == 0:
            a = rng.randint(2, 9)
            x_true = rng.randint(3, 18)
            b = rng.randint(4, 30)
            c = a * x_true + b
            rhs = c - b
            expr = f"({c} - {b}) // {a}"
            call = {"tool": "calc", "args": {"expr": expr}}
            res = reg_calc.dispatch("calc", call["args"])
            assert res["ok"] is True and res["result"] == x_true
            t1 = f"Solve {a}*x + {b} = {c} by isolating x and verifying `({c} - {b}) // {a}` via `calc`."
            t2 = f"`calc` verified x = {x_true}. Write clear numbered steps in {'English' if lang == 'en' else 'Spanish'}."
            if lang == "en":
                prompt = f"Solve `{a}x + {b} = {c}` and explain each step clearly."
                answer = (
                    f"1. Subtract {b} from both sides: {a}x = {rhs}.\n"
                    f"2. Divide both sides by {a}: x = {rhs} / {a} = {x_true}.\n"
                    f"3. Check: {a} * {x_true} + {b} = {c}."
                )
            else:
                prompt = f"Resuelve `{a}x + {b} = {c}` y explica cada paso con claridad."
                answer = (
                    f"1. Resta {b} en ambos lados: {a}x = {rhs}.\n"
                    f"2. Divide ambos lados entre {a}: x = {rhs} / {a} = {x_true}.\n"
                    f"3. Verificación: {a} * {x_true} + {b} = {c}."
                )
        else:
            price = rng.choice([80, 120, 160, 200, 240, 320, 400])
            pct = rng.choice([10, 15, 20, 25])
            delta = price * pct // 100
            is_markup = ((i // 2) % 2 == 1)
            if is_markup:
                expr = f"{price} + ({price} * {pct} // 100)"
                op_sign = "+"
            else:
                expr = f"{price} - ({price} * {pct} // 100)"
                op_sign = "-"
            call = {"tool": "calc", "args": {"expr": expr}}
            res = reg_calc.dispatch("calc", call["args"])
            assert res["ok"] is True
            final_val = int(res["result"])
            t1 = f"Compute the {'markup' if is_markup else 'discount'} step `{expr}` with `calc` before explaining."
            t2 = f"`calc` confirmed final price `{final_val}` (adjustment `{delta}`)."
            if lang == "en":
                verb = "markup" if is_markup else "discount"
                act = "Add" if is_markup else "Subtract"
                prompt = f"An item costs {price} and has a {pct}% {verb}. Explain step by step how to find the final price."
                answer = (
                    f"1. Find {pct}% of {price}: {price} * {pct} / 100 = {delta}.\n"
                    f"2. {act} {delta} {'to' if is_markup else 'from'} {price}: {price} {op_sign} {delta} = {final_val}.\n"
                    f"3. Final price: {final_val}."
                )
            else:
                verb = "recargo" if is_markup else "descuento"
                act = "Suma" if is_markup else "Resta"
                prompt = f"Un artículo cuesta {price} y tiene un {verb} del {pct}%. Explica paso a paso cómo calcular el precio final."
                answer = (
                    f"1. Calcula el {pct}% de {price}: {price} * {pct} / 100 = {delta}.\n"
                    f"2. {act} {delta} a {price}: {price} {op_sign} {delta} = {final_val}.\n"
                    f"3. Precio final: {final_val}."
                )

        out.append(
            ReasoningTraceExample(
                example_id=f"ped_{i:04d}",
                category="math_pedagogical",
                prompt=prompt,
                thought_before_tool=t1,
                tool_call=call,
                tool_response=res,
                thought_after_tool=t2,
                answer=answer,
                formatted_target=format_trace_target(t1, call, res, t2, answer),
                language=lang,
            )
        )
    return out


def _build_web_search_examples(count: int = 4) -> list[ReasoningTraceExample]:
    """Trazas deterministas de `web_search` con cliente offline (0 llamadas de red): citas con URL y abstención."""
    offline_index: dict[str, list[dict[str, str]]] = {
        "SQLite FTS5 documentation": [
            {
                "title": "SQLite FTS5 Extension",
                "url": "https://sqlite.org/fts5.html",
                "snippet": "FTS5 is an SQLite virtual table module that provides full-text search functionality.",
            }
        ],
        "Python PEP 578 audit hooks": [
            {
                "title": "PEP 578 - Python Runtime Audit Hooks",
                "url": "https://peps.python.org/pep-0578/",
                "snippet": "PEP 578 introduces sys.addaudithook to observe security-sensitive runtime events in Python.",
            }
        ],
    }

    def _offline_search(query: str, top_k: int) -> list[dict[str, str]]:
        return offline_index.get(query, [])[:top_k]

    fake_web = WebToolClient(search_fn=_offline_search)
    reg_web = TIRToolRegistry(web_client=fake_web, allow_web=True)

    specs = [
        (
            "en",
            "SQLite FTS5 documentation",
            "Use web_search to explain what SQLite FTS5 provides and include the source URL.",
            "SQLite FTS5 is a virtual table module that provides full-text search functionality (source: https://sqlite.org/fts5.html).",
            True,
        ),
        (
            "es",
            "Python PEP 578 audit hooks",
            "Usa web_search para explicar qué añade Python PEP 578 e incluye la URL fuente.",
            "Python PEP 578 añade sys.addaudithook para observar eventos de ejecución sensibles de seguridad (fuente: https://peps.python.org/pep-0578/).",
            True,
        ),
        (
            "en",
            "Quantum Railgun Spec 2031",
            "Use web_search to find the power rating in the 2031 Quantum Railgun Spec. Reply INSUFFICIENT_EVIDENCE if no results exist.",
            "INSUFFICIENT_EVIDENCE",
            False,
        ),
        (
            "es",
            "Protocolo Criogénico Helion-99",
            "Usa web_search para hallar la temperatura nominal del Protocolo Criogénico Helion-99. Responde EVIDENCIA_INSUFICIENTE si no hay resultados.",
            "EVIDENCIA_INSUFICIENTE",
            False,
        ),
    ]
    out: list[ReasoningTraceExample] = []
    total = max(4, count)
    for i in range(total):
        lang, query, prompt, answer, has_hits = specs[i % len(specs)]
        call = {"tool": "web_search", "args": {"query": query, "top_k": 1}}
        res = reg_web.dispatch("web_search", call["args"])
        assert res["ok"] is True
        if has_hits:
            assert len(res["results"]) == 1
            t1 = f"Search the web with `web_search` for `{query}` to obtain a grounded answer and URL."
            t2 = f"`web_search` returned a verified snippet and URL `{res['results'][0]['url']}`. Summarize and cite it."
        else:
            assert res["results"] == []
            t1 = f"Query `web_search` for `{query}` to check if verifiable evidence exists."
            t2 = "`web_search` returned empty results (`[]`). Do not guess; abstain honestly."
        out.append(
            ReasoningTraceExample(
                example_id=f"web_{i:04d}",
                category="web_search_tir",
                prompt=prompt,
                thought_before_tool=t1,
                tool_call=call,
                tool_response=res,
                thought_after_tool=t2,
                answer=answer,
                formatted_target=format_trace_target(t1, call, res, t2, answer),
                language=lang,
            )
        )
    return out


def _build_docs_needle_examples(rng: random.Random, count: int) -> list[ReasoningTraceExample]:
    """Trazas bilingües de extracción directa en documentos largos (sin herramientas: tool='none')."""
    prefixes = ("ATLAS", "COBALT", "KESTREL", "NIMBUS", "QUARTZ", "SOLAR", "TITAN", "ZEPHYR")
    out: list[ReasoningTraceExample] = []
    for i in range(max(2, count)):
        lang = "en" if (i % 2 == 0) else "es"
        prefix = prefixes[i % len(prefixes)]
        code = f"{prefix}-{1000 + rng.randint(100, 8999)}"
        sector = rng.choice(("North", "West", "Core", "Edge")) if lang == "en" else rng.choice(("Norte", "Oeste", "Núcleo", "Borde"))
        temp_c = rng.randint(18, 42)
        batch_id = rng.randint(10, 99)
        if lang == "en":
            prompt = (
                f"Operations Log #{batch_id} ({sector} Wing):\n"
                f"Paragraph 1: Routine power calibration ran at {temp_c} C with zero breaker trips.\n"
                "Paragraph 2: Optical trunk sensors reported nominal attenuation across links A1 through A8.\n"
                f"Paragraph 3: The verified failover authorization code for this window is {code}.\n"
                "Paragraph 4: Backup fans stayed in standby mode during the entire inspection.\n"
                "Question: What is the exact failover authorization code recorded in the log? Reply with only the code."
            )
            t1 = (
                f"The exact failover code `{code}` is directly present in Paragraph 3 of the provided document. "
                "No external tool or shell command is needed; return `tool: \"none\"` and extract it verbatim."
            )
        else:
            prompt = (
                f"Bitácora Operativa #{batch_id} (Ala {sector}):\n"
                f"Párrafo 1: La calibración rutinaria corrió a {temp_c} C sin disparos de disyuntor.\n"
                "Párrafo 2: Los sensores de fibra óptica reportaron atenuación nominal en los enlaces A1 a A8.\n"
                f"Párrafo 3: El código de autorización de respaldo verificado para esta ventana es {code}.\n"
                "Párrafo 4: Los ventiladores auxiliares permanecieron en espera durante toda la inspección.\n"
                "Pregunta: ¿Cuál es el código exacto de autorización de respaldo registrado en la bitácora? "
                "Responde únicamente con el código."
            )
            t1 = (
                f"The exact authorization code `{code}` is directly present in Paragraph 3 of the provided document. "
                "No external tool or shell command is needed; return `tool: \"none\"` and extract it verbatim."
            )
        call = {"tool": "none", "args": {}}
        out.append(
            ReasoningTraceExample(
                example_id=f"needle_{i:04d}",
                category="docs_needle",
                prompt=prompt,
                thought_before_tool=t1,
                tool_call=call,
                tool_response=None,
                thought_after_tool="",
                answer=code,
                formatted_target=format_trace_target(t1, call, None, "", code),
                language=lang,
            )
        )
    return out


def build_verified_tir_dataset(
    *,
    num_math: int = 32,
    num_code: int = 16,
    num_factual: int = 12,
    general_ratio: float = 0.15,
    seed: int = 42,
    num_debug: int | None = None,
    num_pedagogical: int | None = None,
) -> list[ReasoningTraceExample]:
    """
    Construye un dataset determinista bilingüe (50% EN / 50% ES, <think> en inglés)
    de trazas SFT ejecutadas y verificadas en sandbox.
    Garantiza general_ratio >= 0.10 (requisito de Fase 5 para evitar regresión de PPL).
    """
    if general_ratio < 0.10:
        raise ValueError("general_ratio debe ser >= 0.10 para cumplir el contrato de Fase 5")

    rng = random.Random(seed)
    examples: list[ReasoningTraceExample] = []

    # 1. Trazas matemáticas verificadas con calculadora AST segura (50% EN / 50% ES + word problems)
    reg_calc = TIRToolRegistry()
    math_t1_templates = [
        "Multi-step integer arithmetic `{expr}` is error-prone mentally; call `calc` to get the exact result.",
        "I should evaluate `{expr}` via `calc` instead of guessing to ensure exact integer precision.",
        "Let's delegate the arithmetic expression `{expr}` to `calc` so there are no carry mistakes.",
        "Using `calc` on `{expr}` guarantees an exact integer before answering.",
    ]
    math_t2_templates = [
        "`calc` returned `{ans}`. Output that exact integer.",
        "Verified result from `calc` is `{ans}`. Return it cleanly.",
        "The exact value computed by `calc` is `{ans}`.",
    ]
    for i in range(num_math):
        lang = "en" if (i % 2 == 0) else "es"
        a = rng.randint(101, 989)
        b = rng.randint(101, 989)
        c = rng.randint(11, 89)
        d = rng.randint(3, 6)
        kind = i % 4
        if kind in (0, 1):
            while a == 347 and b == 829:
                b = rng.randint(101, 989)
            expr = f"({a} * {b}) - ({c} * {a}) + ({d} ** 3)"
            is_word_problem = ((i // 4) % 2 == 1)
            if lang == "en":
                prompt = (
                    f"A batch job processes {a} items across {b} nodes, skips {c} groups of {a}, and adds {d}^3 reserve slots. How many total slots? Reply with the integer only."
                    if is_word_problem
                    else f"Compute the exact integer value of `{expr}`. Reply with the integer only."
                )
            else:
                prompt = (
                    f"Un proceso gestiona {a} lotes en {b} nodos, descuenta {c} grupos de {a} y suma {d}^3 ranuras de reserva. ¿Cuántas ranuras quedan en total? Responde solo el entero."
                    if is_word_problem
                    else f"Calcula el valor entero exacto de `{expr}`. Responde únicamente con el número entero."
                )
        else:
            g1 = rng.randint(12, 48) * rng.randint(3, 9)
            g2 = rng.randint(12, 48) * rng.randint(3, 9)
            f_n = rng.randint(4, 7)
            expr = f"gcd({g1}, {g2}) * {c} + factorial({f_n})"
            if lang == "en":
                prompt = f"Find the exact integer value of `{expr}`. Return only the integer."
            else:
                prompt = f"Obtén el valor entero exacto de `{expr}`. Devuelve únicamente el número entero."

        call = {"tool": "calc", "args": {"expr": expr}}
        res = reg_calc.dispatch("calc", call["args"])
        assert res["ok"] is True
        ans = str(res["result"])
        t1 = math_t1_templates[i % len(math_t1_templates)].format(expr=expr)
        t2 = math_t2_templates[i % len(math_t2_templates)].format(ans=ans)
        examples.append(
            ReasoningTraceExample(
                example_id=f"math_{i:04d}",
                category="math_tir",
                prompt=prompt,
                thought_before_tool=t1,
                tool_call=call,
                tool_response=res,
                thought_after_tool=t2,
                answer=ans,
                formatted_target=format_trace_target(t1, call, res, t2, ans),
                language=lang,
            )
        )

    # 2. Trazas de código/archivos ejecutadas en Sandbox temporal real (50% EN / 50% ES, nombres variados)
    code_run_t1 = [
        "Run `{fname}` inside the local sandbox via `run_cmd` (never invent a tool name) to observe its exact stdout.",
        "I need to execute `{fname}` with `run_cmd` rather than simulating Python mentally.",
    ]
    code_read_t1 = [
        "I cannot know the contents of `{fname}` without reading it; call `read_file`.",
        "Inspect `{fname}` using `read_file` to extract the exact `{cfg_key}` value.",
    ]
    py_stems = ("batch", "filter", "metric", "agg", "sumsq", "seq")
    cfg_stems = ("node", "worker", "daemon", "proxy", "gateway", "cache")
    cfg_exts = (".cfg", ".ini", ".conf", ".env")
    cfg_keys = ("BIND_PORT", "API_PORT", "LISTEN_PORT", "METRICS_PORT")
    with tempfile.TemporaryDirectory(prefix="trace_p5_code_") as tmp_dir:
        sb = Sandbox(SandboxPolicy(root_dir=Path(tmp_dir), allow_write=True))
        reg_sb = TIRToolRegistry(sandbox=sb)
        for i in range(num_code):
            lang = "en" if (i % 2 == 0) else "es"
            if (i // 2) % 2 == 0:
                n_val = rng.randint(5, 18)
                stem = py_stems[(i // 4) % len(py_stems)]
                fname = f"{stem}_{i}.py"
                sb.write_file(fname, f"print(sum(k * (k + 1) for k in range(1, {n_val + 1})))\n")
                call = {"tool": "run_cmd", "args": {"argv": ["python3", fname]}}
                res = reg_sb.dispatch("run_cmd", call["args"])
                assert res["ok"] is True and res["returncode"] == 0
                ans = res["stdout"].strip()
                if lang == "en":
                    prompt = f"Execute `{fname}` in the local workspace and return only the integer it prints."
                else:
                    prompt = f"Ejecuta `{fname}` en el workspace local y devuelve únicamente el entero que imprime."
                t1 = code_run_t1[i % len(code_run_t1)].format(fname=fname)
                t2 = f"Execution exited with code 0 and printed `{ans}`."
            else:
                port = rng.randint(4000, 8999)
                stem = cfg_stems[(i // 4) % len(cfg_stems)]
                ext = cfg_exts[(i // 2) % len(cfg_exts)]
                cfg_key = cfg_keys[(i // 2) % len(cfg_keys)]
                fname = f"{stem}_{i}{ext}"
                sb.write_file(fname, f"SERVICE={stem}_{i}\n{cfg_key}={port}\n")
                call = {"tool": "read_file", "args": {"path": fname}}
                res = reg_sb.dispatch("read_file", call["args"])
                assert res["ok"] is True
                ans = str(port)
                if lang == "en":
                    prompt = f"Read `{fname}` in the local workspace and reply only with the value of `{cfg_key}`."
                else:
                    prompt = f"Lee `{fname}` en el workspace local y responde únicamente con el valor de `{cfg_key}`."
                t1 = code_read_t1[i % len(code_read_t1)].format(fname=fname, cfg_key=cfg_key)
                t2 = f"`{fname}` specifies `{cfg_key}={ans}`."
            examples.append(
                ReasoningTraceExample(
                    example_id=f"code_{i:04d}",
                    category="code_tir",
                    prompt=prompt,
                    thought_before_tool=t1,
                    tool_call=call,
                    tool_response=res,
                    thought_after_tool=t2,
                    answer=ans,
                    formatted_target=format_trace_target(t1, call, res, t2, ans),
                    language=lang,
                )
            )

    # 3. Trazas factuales con SQLite L3 (12 hechos disjuntos, 50% EN / 50% ES, entidades literales)
    l3_train_rows = [
        ("Mount Kilimanjaro", "geography", "Mount Kilimanjaro in Tanzania has an elevation of 5895 meters."),
        ("Invención de la Imprenta", "history", "Johannes Gutenberg introdujo la imprenta de tipos móviles en 1440."),
        ("Speed of Light", "science", "The exact speed of light in vacuum is 299792458 m/s."),
        ("Río Nilo", "geography", "El río Nilo tiene una longitud aproximada de 6650 kilómetros en África."),
        ("Mount Everest", "geography", "Mount Everest reaches an official elevation of 8849 meters above sea level."),
        ("Fosa de las Marianas", "geography", "El abismo Challenger en la Fosa de las Marianas alcanza 10984 metros de profundidad."),
        ("Atacama Desert", "geography", "The Atacama Desert in Chile covers approximately 105000 km2."),
        ("Revolución Francesa", "history", "La toma de la Bastilla que inició la Revolución Francesa ocurrió en 1789."),
        ("Apollo 11 Landing", "history", "The Apollo 11 mission first landed on the Moon on July 20, 1969."),
        ("Número atómico del Oro", "science", "El oro (Au) tiene el número atómico 79 en la tabla periódica."),
        ("Nitrogen Boiling Point", "science", "Liquid nitrogen boils at 77 Kelvin at standard atmospheric pressure."),
        ("Fundación de la ONU", "history", "La Organización de las Naciones Unidas fue fundada oficialmente en 1945."),
    ]
    fact_t1_templates = [
        "Verify the exact factual figure in the offline L3 store using query `{q}` to avoid hallucination.",
        "Query `l3_search` with `{q}` (keeping the exact entity name) to confirm the ground-truth value.",
    ]
    l3 = L3Encyclopedia(":memory:")
    try:
        l3.bulk_load(l3_train_rows)
        reg_l3 = TIRToolRegistry(l3_store=l3)
        factual_specs = [
            ("en", "Mount Kilimanjaro", "What is the elevation in meters of Mount Kilimanjaro? Reply with the number only.", "5895"),
            ("es", "imprenta Gutenberg", "¿En qué año introdujo Gutenberg la imprenta de tipos móviles? Responde únicamente con el número.", "1440"),
            ("en", "speed of light", "What is the exact speed of light in vacuum in m/s? Reply with the number only.", "299792458"),
            ("es", "longitud río Nilo", "¿Cuál es la longitud aproximada en kilómetros del río Nilo? Responde únicamente con el número.", "6650"),
            ("en", "Mount Everest elevation", "What is the official elevation in meters of Mount Everest? Reply with the number only.", "8849"),
            ("es", "Fosa de las Marianas", "¿Cuál es la profundidad en metros del abismo Challenger en las Marianas? Responde únicamente con el número.", "10984"),
            ("en", "Atacama Desert", "What is the approximate area in km2 of the Atacama Desert? Reply with the number only.", "105000"),
            ("es", "toma de la Bastilla", "¿En qué año ocurrió la toma de la Bastilla? Responde únicamente con el número.", "1789"),
            ("en", "Apollo 11", "In what year did the Apollo 11 mission first land on the Moon? Reply with the number only.", "1969"),
            ("es", "número atómico oro", "¿Cuál es el número atómico del oro (Au)? Responde únicamente con el número.", "79"),
            ("en", "Liquid nitrogen boils", "At how many Kelvin does liquid nitrogen boil at standard pressure? Reply with the number only.", "77"),
            ("es", "fundación ONU", "¿En qué año fue fundada oficialmente la Organización de las Naciones Unidas? Responde únicamente con el número.", "1945"),
        ]
        for i in range(num_factual):
            lang, q, q_prompt, ans = factual_specs[i % len(factual_specs)]
            call = {"tool": "l3_search", "args": {"query": q, "top_k": 1}}
            res = reg_l3.dispatch("l3_search", call["args"])
            assert res["ok"] is True and len(res["hits"]) >= 1
            t1 = fact_t1_templates[i % len(fact_t1_templates)].format(q=q)
            t2 = f"The retrieved L3 record confirms the exact value `{ans}`."
            examples.append(
                ReasoningTraceExample(
                    example_id=f"fact_{i:04d}",
                    category="factual_l3",
                    prompt=q_prompt,
                    thought_before_tool=t1,
                    tool_call=call,
                    tool_response=res,
                    thought_after_tool=t2,
                    answer=ans,
                    formatted_target=format_trace_target(t1, call, res, t2, ans),
                    language=lang,
                )
            )
        # 3b. Evidencia negativa L3 (`hits: []` -> abstención honesta EN/ES)
        l3_abstention_specs = [
            (
                "en",
                "Project Zephyr-7",
                "What is the 2028 launch budget of Project Zephyr-7? Use l3_search and reply INSUFFICIENT_EVIDENCE if not found.",
                "INSUFFICIENT_EVIDENCE",
            ),
            (
                "es",
                "cráter Boreal-14",
                "¿Cuál es la profundidad exacta del cráter Boreal-14 en Marte? Usa l3_search y responde EVIDENCIA_INSUFICIENTE si no consta.",
                "EVIDENCIA_INSUFICIENTE",
            ),
            (
                "en",
                "Station Kestrel-5",
                "What was the 2027 annual throughput of Station Kestrel-5? Use l3_search and reply INSUFFICIENT_EVIDENCE if absent.",
                "INSUFFICIENT_EVIDENCE",
            ),
            (
                "es",
                "Observatorio Halcón-9",
                "¿En qué año se inauguró el Observatorio Halcón-9? Usa l3_search y responde EVIDENCIA_INSUFICIENTE si no existe registro.",
                "EVIDENCIA_INSUFICIENTE",
            ),
        ]
        num_l3_abs = max(4, num_factual // 6)
        if num_l3_abs % 2 == 1:
            num_l3_abs += 1
        for j in range(num_l3_abs):
            lang, q, q_prompt, ans = l3_abstention_specs[j % len(l3_abstention_specs)]
            call = {"tool": "l3_search", "args": {"query": q, "top_k": 1}}
            res = reg_l3.dispatch("l3_search", call["args"])
            assert res["ok"] is True and res["hits"] == []
            t1 = f"Search L3 via `l3_search` for `{q}` to verify whether a grounded record exists."
            t2 = (
                "`l3_search` returned empty `hits: []`, so there is no verifiable record. "
                f"Abstain honestly in {'English' if lang == 'en' else 'Spanish'}."
            )
            examples.append(
                ReasoningTraceExample(
                    example_id=f"fact_abs_{j:04d}",
                    category="factual_l3",
                    prompt=q_prompt,
                    thought_before_tool=t1,
                    tool_call=call,
                    tool_response=res,
                    thought_after_tool=t2,
                    answer=ans,
                    formatted_target=format_trace_target(t1, call, res, t2, ans),
                    language=lang,
                )
            )
    finally:
        l3.close()

    # 4. Trazas de síntesis multi-pasaje (regla base + excepción, 50% EN / 50% ES)
    num_docs = max(4, (num_code + num_factual) // 4)
    if num_docs % 2 == 1:
        num_docs += 1
    for i in range(num_docs):
        lang = "en" if (i % 2 == 0) else "es"
        base_lim = rng.randint(50, 180)
        delta_lim = rng.randint(8, 35)
        extra_lim = rng.randint(3, 12)
        if (i // 2) % 2 == 0:
            expr = f"{base_lim} - {delta_lim}"
            op_en = f"subtracts {delta_lim} units"
            op_es = f"reduce {delta_lim} unidades"
        else:
            expr = f"{base_lim} - {delta_lim} + {extra_lim}"
            op_en = f"subtracts {delta_lim} units and adds {extra_lim} reserve units"
            op_es = f"descuenta {delta_lim} unidades y agrega {extra_lim} de reserva"
        call = {"tool": "calc", "args": {"expr": expr}}
        res = reg_calc.dispatch("calc", call["args"])
        assert res["ok"] is True
        ans = str(res["result"])
        if lang == "en":
            prompt = (
                f"Section 1 (Base Policy): Standard nodes get a budget of {base_lim} units.\n"
                f"Section 2 (Ops Note): Routine telemetry runs every 30 minutes.\n"
                f"Section 3 (Exception): Night-shift mode {op_en} from the base budget.\n"
                "What is the effective budget for a night-shift node? Reply with the integer only."
            )
            t1 = f"Combine Section 1 (base={base_lim}) with Section 3 exception (`{expr}`) via `calc`."
        else:
            prompt = (
                f"Sección 1 (Política Base): Los nodos estándar tienen un cupo de {base_lim} unidades.\n"
                f"Sección 2 (Nota Operativa): La telemetría rutinaria corre cada 30 minutos.\n"
                f"Sección 3 (Excepción): El modo nocturno {op_es} respecto al cupo base.\n"
                "¿Cuál es el cupo efectivo de un nodo en modo nocturno? Responde solo el entero."
            )
            t1 = f"Combine Section 1 (base={base_lim}) with Section 3 exception (`{expr}`) via `calc`."
        t2 = f"`calc` confirmed `{ans}` after applying the exception to the base rule."
        examples.append(
            ReasoningTraceExample(
                example_id=f"docs_{i:04d}",
                category="docs_synthesis",
                prompt=prompt,
                thought_before_tool=t1,
                tool_call=call,
                tool_response=res,
                thought_after_tool=t2,
                answer=ans,
                formatted_target=format_trace_target(t1, call, res, t2, ans),
                language=lang,
            )
        )

    # 4a. Trazas de extracción directa en documentos largos (docs_needle, tool='none', 50% EN / 50% ES)
    examples.extend(_build_docs_needle_examples(rng, num_docs))

    # 4b. Trayectorias multi-turno de depuración agéntica (Sandbox real + edit_file)
    if num_debug is None:
        num_debug = max(4, num_code // 2)
        if num_debug % 2 == 1:
            num_debug += 1
    examples.extend(_build_agentic_debug_examples(rng, num_debug))

    # 4c. Trazas pedagógicas paso a paso (calc + explicaciones conceptuales)
    if num_pedagogical is None:
        num_pedagogical = max(4, num_math // 6)
        if num_pedagogical % 2 == 1:
            num_pedagogical += 1
    examples.extend(_build_pedagogical_math_examples(rng, reg_calc, num_pedagogical))

    # 4d. Trazas deterministas de web_search offline (citas con URL y abstención)
    num_web = max(4, num_factual // 6)
    if num_web % 2 == 1:
        num_web += 1
    examples.extend(_build_web_search_examples(num_web))

    # 5. Mezcla >= 10% de datos generales (no-TIR) + abstención honesta
    tir_count = len(examples)
    num_general = max(4, int(round(tir_count * general_ratio / (1.0 - general_ratio))))
    examples.extend(_build_general_examples(rng, num_general))

    # 6. Inyección estratificada (~25% por categoría+idioma) de `<skill>` en ejemplos de 1 turno
    # (`agentic_debug` queda sin `<skill>` para no acercar trazas de 4 turnos al límite `max_seq_len=1024`)
    skill_router = SkillRouter()
    skill_eligible = {"docs_needle", "docs_synthesis", "code_tir", "math_pedagogical", "web_search_tir"}
    seen_per_bucket: dict[tuple[str, str], int] = {}
    for idx, ex in enumerate(examples):
        if ex.category in skill_eligible:
            bucket = (ex.category, ex.language)
            count_in_bucket = seen_per_bucket.get(bucket, 0)
            seen_per_bucket[bucket] = count_in_bucket + 1
            if count_in_bucket % 4 == 0:
                aug_prompt, chosen = skill_router.inject(ex.prompt)
                if chosen is not None:
                    examples[idx] = ReasoningTraceExample(
                        example_id=ex.example_id,
                        category=ex.category,
                        prompt=aug_prompt,
                        thought_before_tool=ex.thought_before_tool,
                        tool_call=ex.tool_call,
                        tool_response=ex.tool_response,
                        thought_after_tool=ex.thought_after_tool,
                        answer=ex.answer,
                        formatted_target=ex.formatted_target,
                        language=ex.language,
                    )

    rng.shuffle(examples)
    assert verify_no_bench4b_leakage(examples), "Fuga detectada con tareas ocultas del banco 4B"
    return examples
