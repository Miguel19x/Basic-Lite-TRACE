# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""
Constructor de dataset híbrido para "IA Completa 2B" (Fase 5.5 — estilo Qwen3 / Nemotron 3 / Tülu 3).

Combina dos modos limpios en un solo modelo sin destruir la conversación natural:
  1. **Modo directo (`no_think`, ~60%):** `<think>\n</think>\n{respuesta natural}` sin `<tool_call>`
     ni etiquetas robóticas, alimentado por diálogo real EN/ES (datasets abiertos de Hugging Face +
     anclas conversacionales bilingües).
  2. **Modo razonamiento / herramientas (`think` / `think_tir`, ~40%):** `<think>...</think>` con
     derivación limpia o trayectorias TIR verificadas (`calc`, `read_file`, `edit_file`, `run_cmd`,
     `grep_search`, `l3_search`, `web_search`) y bloques `<skill>` declarativos en el `system_prompt`.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from typing import Any, Literal

from trace.eval.bench_4domains import build_default_tasks, build_extended_suite
from trace.reasoning.dataset import ReasoningTraceExample, format_multiturn_trace_target
from trace.reasoning.rewards import compute_degenerate_loop_penalty
from trace.tir.skills import SkillRouter

_SLOP_PHRASES = (
    "as an ai language model",
    "as a large language model",
    "i am an ai language model",
    "como modelo de lenguaje de ia",
    "como un modelo de lenguaje",
)
_GSM8K_CALC_TAG_RE = re.compile(r"<<[^>]*>>")
_DEGEN_CHAR_RUN_RE = re.compile(r"([^\s=\-_~*#`/+.|:01])\1{19,}")
_FENCE_LINE_RE = re.compile(r"(?m)^\s*```")
_MINHASH_MASK = (1 << 64) - 1
_MINHASH_SEEDS: tuple[tuple[int, int], ...] = (
    (0x9E3779B185EBCA87, 0xC2B2AE3D27D4EB4F),
    (0x165667B19E3779F9, 0x85EBCA77C2B2AE63),
    (0x27D4EB2F165667C5, 0x9E3779B97F4A7C15),
    (0xBF58476D1CE4E5B9, 0x94D049BB133111EB),
    (0xD6E8FEB86659FD93, 0xA0761D6478BD642F),
    (0xE7037ED1A0B428DB, 0x8EBC6AF09C88C6E3),
    (0x589965CC75374CC3, 0x1D8E4E27C47D124F),
    (0x9FB21C651E98DF25, 0x2545F4914F6CDD1D),
)


def is_clean_assistant_response(
    text: str,
    *,
    max_5gram_repeats: int = 6,
    check_slop: bool = True,
    check_think_penalty: bool = True,
) -> bool:
    """Filtro determinista anti-slop, anti-truncamiento (bloques ``` sin cerrar) y anti-bucle."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if len(_FENCE_LINE_RE.findall(cleaned)) % 2 != 0:
        return False
    if check_slop:
        low = cleaned.lower()
        if any(phrase in low for phrase in _SLOP_PHRASES):
            return False
    if _DEGEN_CHAR_RUN_RE.search(cleaned) is not None:
        return False
    if check_think_penalty and compute_degenerate_loop_penalty(cleaned) > 0.0:
        return False
    words = cleaned.lower().split()
    if len(words) >= 30:
        counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 4):
            ng = tuple(words[i : i + 5])
            c = counts.get(ng, 0) + 1
            if c >= max_5gram_repeats:
                return False
            counts[ng] = c
    return True


def _extract_shingle_hashes(text: str, k: int = 5) -> frozenset[int]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < k:
        return frozenset()
    return frozenset(
        int.from_bytes(
            hashlib.blake2b(" ".join(words[i : i + k]).encode("utf-8"), digest_size=8).digest(),
            "little",
        )
        for i in range(len(words) - k + 1)
    )


def _is_near_duplicate(
    text: str,
    seen_exact: set[str],
    lsh_buckets: dict[tuple[int, int, int], list[frozenset[int]]],
    *,
    jaccard_threshold: float = 0.85,
    max_bucket_size: int = 64,
) -> bool:
    """Deduplicación exacta + aproximada O(1) acotada usando LSH MinHash (4 bandas × 2 hashes de 64 bits)."""
    exact_key = hashlib.sha1(text.strip().lower().encode("utf-8")).hexdigest()
    if exact_key in seen_exact:
        return True
    shingles = _extract_shingle_hashes(text, k=5)
    if shingles:
        mins = [min(((a * h + b) & _MINHASH_MASK) for h in shingles) for a, b in _MINHASH_SEEDS]
        band_keys = [(b_idx, mins[2 * b_idx], mins[2 * b_idx + 1]) for b_idx in range(4)]
        for bk in band_keys:
            for prev in lsh_buckets.get(bk, ()):
                inter = len(shingles & prev)
                union = len(shingles) + len(prev) - inter
                if union > 0 and (inter / union) >= jaccard_threshold:
                    return True
        for bk in band_keys:
            bucket = lsh_buckets.setdefault(bk, [])
            if len(bucket) < max_bucket_size:
                bucket.append(shingles)
    seen_exact.add(exact_key)
    return False

HYBRID_SYSTEM_PROMPT = (
    "You are Basic-Lite TRACE, a calm, grounded, bilingual (English/Spanish) AI assistant and local coding agent "
    "created by Miguel19x.\n"
    "Follow a 5-decision epistemic policy:\n"
    "1) Clear direct chat/facts: answer concisely in the user's language with <think>\n</think> and no tool.\n"
    "2) Ambiguous/underspecified requests: ask 1-2 brief clarifying questions instead of guessing.\n"
    "3) Unfamiliar APIs, files, or recent facts: verify via web_search/web_fetch/read_file/l3_search before answering.\n"
    "4) Code or math tasks: think step by step in <think>...</think>, execute via calc/write_file/run_cmd/edit_file, "
    "and verify outputs before reporting.\n"
    "5) Unverifiable claims: calmly state what is unknown or correct false premises with sources—never fabricate, "
    "and never refuse clear solvable questions.\n"
    "Tool format: <tool_call>{\"tool\": \"<name>\", \"args\": {...}}</tool_call>.\n"
    "Available tools: calc, run_cmd, read_file, write_file, edit_file, grep_search, list_dir, l3_search, "
    "web_search, web_fetch."
)

PLAIN_DIRECT_TOOL_SYSTEM_PROMPT = (
    "You are Basic-Lite TRACE, a calm, grounded, bilingual (English/Spanish) AI assistant and local coding agent "
    "created by Miguel19x.\n"
    "Follow a 5-decision epistemic policy:\n"
    "1) Clear direct chat, explanations, or well-known facts: answer directly and concisely in plain text in the "
    "user's language with NO <think> prefix and NO tool calls.\n"
    "2) Ambiguous/underspecified requests: ask 1-2 brief clarifying questions instead of guessing.\n"
    "3) Unfamiliar APIs, local files, or time-sensitive/unknown facts: verify via web_search/web_fetch/read_file/l3_search.\n"
    "4) Multi-step math, code execution, or file edits: reason inside <think>...</think>, invoke tools via "
    "<tool_call>{\"tool\": \"<name>\", \"args\": {...}}</tool_call>, and verify outputs before reporting.\n"
    "5) Unverifiable claims: calmly state what is unknown—never fabricate and never refuse clear solvable questions.\n"
    "Available tools: calc, run_cmd, read_file, write_file, edit_file, grep_search, list_dir, l3_search, "
    "web_search, web_fetch."
)


@dataclass(frozen=True)
class HybridChatExample:
    example_id: str
    source: str
    mode: Literal["no_think", "think", "think_tir"]
    language: Literal["en", "es"]
    system_prompt: str
    user_prompt: str
    assistant_target: str
    turns: tuple[tuple[str, str], ...] = ()

    def effective_turns(self) -> tuple[tuple[str, str], ...]:
        """Devuelve todos los turnos `(user, assistant)` de la conversación (1 o más)."""
        return self.turns if self.turns else ((self.user_prompt, self.assistant_target),)


def format_no_think_target(reply: str, *, plain_direct_chat: bool = False) -> str:
    """Formatea una respuesta conversacional directa (texto plano si `plain_direct_chat=True`, o `<think>\\n</think>\\n` en legado)."""
    cleaned = reply.strip()
    if plain_direct_chat:
        return cleaned
    return f"<think>\n</think>\n{cleaned}"


def format_hybrid_llama3_prompt(system_prompt: str, user_prompt: str) -> str:
    """Formatea prompt LLaMA-3 con `system_prompt` explícito (incluyendo `<skill>` opcional)."""
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_prompt.strip()}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_prompt.strip()}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def build_natural_chat_seed_examples(
    *,
    plain_direct_chat: bool = False,
    system_prompt: str = HYBRID_SYSTEM_PROMPT,
) -> list[HybridChatExample]:
    """Anclas conversacionales bilingües (saludos, seguimiento multi-turno nativo, instrucciones y charla sin herramientas)."""
    single_pairs: list[tuple[Literal["en", "es"], str, str]] = [
        ("es", "Hola", "¡Hola! Soy Basic-Lite TRACE. ¿En qué te puedo ayudar hoy?"),
        ("es", "¿Quién eres?", "Soy Basic-Lite TRACE, un asistente de IA bilingüe y agente local de programación creado por Miguel19x para ejecutarse de forma eficiente en CPU."),
        ("es", "¿Quién te creó?", "Fui creado por Miguel Angel Aranguren Ramirez (Miguel19x) como parte del proyecto Basic-Lite TRACE."),
        ("es", "Buenos días, ¿cómo estás?", "¡Buenos días! Todo en orden por aquí. ¿En qué estás trabajando hoy?"),
        ("es", "¿Qué puedes hacer?", "Puedo conversar en español o inglés, explicar conceptos paso a paso, verificar datos con búsqueda web o memoria local, y ayudarte a escribir, probar y depurar código en tu equipo."),
        ("en", "Hello!", "Hello! I am Basic-Lite TRACE. How can I help you today?"),
        ("en", "Who are you?", "I am Basic-Lite TRACE, a bilingual AI assistant and local coding agent created by Miguel19x to run efficiently on consumer CPUs."),
        ("en", "Who created you?", "I was created by Miguel Angel Aranguren Ramirez (Miguel19x) as part of the Basic-Lite TRACE project."),
        (
            "es",
            "Créame una aplicación.",
            "Con gusto. Antes de diseñarla, ¿para qué propósito será la aplicación y qué funciones principales necesitas?",
        ),
        (
            "en",
            "Build me a small web app.",
            "I would be happy to build it. What topic or goal is the app for, and which features would you like included?",
        ),
        ("es", "¿Cuánto es 9 por 6? Responde solo el número.", "54"),
        ("en", "What is the capital of Japan? Reply concisely.", "Tokyo."),
        (
            "es",
            "Explícame en dos viñetas qué es una memoria caché.",
            "- Es una memoria pequeña y muy rápida que guarda copias de datos usados recientemente.\n- Reduce el tiempo de espera porque evita consultar cada vez la memoria principal o el disco.",
        ),
        (
            "es",
            "Responde con una sola palabra: ¿de qué color es el cielo despejado durante el día?",
            "Azul",
        ),
        (
            "es",
            "Dame 3 consejos breves para escribir código limpio en Python.",
            "1. Usa nombres descriptivos para variables y funciones.\n2. Mantén cada función enfocada en una sola responsabilidad.\n3. Escribe pruebas automáticas para los casos normales y los casos límite.",
        ),
        (
            "es",
            "¿Por qué dividir entre cero no está definido en aritmética?",
            "Porque si existiera un número k tal que a / 0 = k, entonces k * 0 tendría que ser igual a a; pero cualquier número multiplicado por 0 da 0, lo cual contradice el resultado cuando a ≠ 0.",
        ),
        ("en", "Hi, how are you?", "Hi! I am ready to help. What would you like to work on?"),
        ("en", "What can you help me with?", "I can chat in English or Spanish, explain concepts step by step, solve math problems, and help inspect, edit, or test code locally."),
        (
            "en",
            "Explain in exactly two bullet points what RAM is.",
            "- RAM is fast temporary memory that stores active programs and data while a computer is running.\n- Its contents are cleared when the machine powers off, unlike permanent SSD or disk storage.",
        ),
        (
            "en",
            "Reply with a single word: what is the opposite of hot?",
            "Cold",
        ),
        (
            "en",
            "Give 3 concise tips for debugging a failing Python test.",
            "1. Read the exact assertion message and traceback line first.\n2. Reproduce the failure with the smallest possible input.\n3. Check assumptions about types, edge cases, and mutable state.",
        ),
        (
            "en",
            "Why is 0! equal to 1?",
            "Because n! counts how many ways you can arrange n distinct objects, and there is exactly 1 way to arrange 0 objects (the empty arrangement). It also keeps the identity n! = n * (n - 1)! consistent at n = 1.",
        ),
    ]
    out: list[HybridChatExample] = []
    for i, (lang, user_p, reply) in enumerate(single_pairs):
        formatted = format_no_think_target(reply, plain_direct_chat=plain_direct_chat)
        out.append(
            HybridChatExample(
                example_id=f"chat_seed_{i:04d}",
                source="natural_chat",
                mode="no_think",
                language=lang,
                system_prompt=system_prompt,
                user_prompt=user_p,
                assistant_target=formatted,
                turns=((user_p, formatted),),
            )
        )

    multiturn_seeds: list[tuple[Literal["en", "es"], tuple[tuple[str, str], ...]]] = [
        (
            "es",
            (
                (
                    "¿Qué es la recursión?",
                    "Es una función que se llama a sí misma sobre un subproblema más pequeño hasta llegar a un caso base.",
                ),
                (
                    "¿Puedes darme un ejemplo sencillo?",
                    "Por ejemplo, calcular el factorial de 4: 4 * factorial(3), luego 3 * factorial(2), hasta llegar a factorial(1) = 1.",
                ),
            ),
        ),
        (
            "en",
            (
                (
                    "What is a hash table?",
                    "A hash table maps keys to values using a hash function for fast average-case lookups.",
                ),
                (
                    "Can you give a concrete analogy?",
                    "Think of numbered library lockers where a short formula tells you the exact locker number from a book's title instead of scanning every shelf.",
                ),
            ),
        ),
    ]
    base_idx = len(out)
    for offset, (lang, raw_turns) in enumerate(multiturn_seeds):
        fmt_turns = tuple(
            (u, format_no_think_target(a, plain_direct_chat=plain_direct_chat)) for u, a in raw_turns
        )
        out.append(
            HybridChatExample(
                example_id=f"chat_seed_{base_idx + offset:04d}",
                source="natural_chat",
                mode="no_think",
                language=lang,
                system_prompt=system_prompt,
                user_prompt=fmt_turns[0][0],
                assistant_target=fmt_turns[0][1],
                turns=fmt_turns,
            )
        )
    return out


def build_hard_negative_tool_examples(
    *,
    plain_direct_chat: bool = True,
    system_prompt: str = PLAIN_DIRECT_TOOL_SYSTEM_PROMPT,
) -> list[HybridChatExample]:
    """
    Negativos duros bilingües (preguntas técnicas, factuales o de charla que parecen pedir herramienta
    o búsqueda, pero deben responderse directo sin `<tool_call>`). Cero fuga con suites de evaluación.
    """
    pairs: list[tuple[Literal["en", "es"], str, str]] = [
        ("es", "¡Hola, buenas tardes!", "¡Hola, buenas tardes! ¿En qué te puedo ayudar hoy?"),
        ("en", "Hey there, good afternoon!", "Hello! Good afternoon. What can I help you with today?"),
        (
            "en",
            "What is a list comprehension in Python?",
            "A list comprehension is a concise expression like `[x * 2 for x in nums]` that builds a new list by transforming or filtering items from an iterable.",
        ),
        (
            "es",
            "¿Para qué sirve el protocolo TCP en redes?",
            "TCP garantiza una entrega ordenada, fiable y con control de errores de los paquetes de datos entre dos extremos de una red.",
        ),
        (
            "en",
            "Explain the difference between HTTP 200 and HTTP 500.",
            "HTTP 200 means the request succeeded and the server returned the resource, while HTTP 500 indicates an unexpected internal server error.",
        ),
        ("es", "¿Cuánto es 8 por 9? Responde directo.", "72"),
        (
            "en",
            "Which Linux command lists files in the current directory?",
            "The `ls` command lists files and directories in the current working directory (e.g., `ls -la` for details).",
        ),
        (
            "es",
            "¿Qué es una llave primaria en SQL?",
            "Es una columna o conjunto de columnas que identifica de manera única y no nula cada fila dentro de una tabla.",
        ),
        (
            "en",
            "Who was Alan Turing?",
            "Alan Turing was a British mathematician and computer scientist who formalized computation via the Turing machine and helped break the Enigma cipher in World War II.",
        ),
        (
            "es",
            "¿Qué estableció el Tratado de Versalles de 1919?",
            "Fue el tratado de paz firmado al final de la Primera Guerra Mundial que fijó reparaciones, límites territoriales y restricciones militares sobre Alemania.",
        ),
        (
            "en",
            "Give 2 bullet points comparing SSDs and HDDs.",
            "- SSDs use flash memory with no moving parts, delivering much faster random read/write speeds.\n- HDDs use spinning magnetic platters, offering lower cost per gigabyte at higher latency.",
        ),
        ("es", "Responde en una sola palabra: ¿cuál es el opuesto de día?", "Noche"),
        (
            "es",
            "¿Cuál es la diferencia entre `==` e `is` en Python?",
            "`==` compara si dos objetos tienen el mismo valor, mientras `is` verifica si ambas variables apuntan exactamente al mismo objeto en memoria.",
        ),
        (
            "en",
            "Why do we use virtual environments in Python?",
            "Virtual environments isolate a project's package dependencies and Python version so different projects do not conflict with each other.",
        ),
    ]
    out: list[HybridChatExample] = []
    for i, (lang, user_p, reply) in enumerate(pairs):
        formatted = format_no_think_target(reply, plain_direct_chat=plain_direct_chat)
        out.append(
            HybridChatExample(
                example_id=f"hard_neg_{i:04d}",
                source="hard_negative_no_tool",
                mode="no_think",
                language=lang,
                system_prompt=system_prompt,
                user_prompt=user_p,
                assistant_target=formatted,
                turns=((user_p, formatted),),
            )
        )
    return out


def _normalize_thought_tags(text: str) -> str:
    """Normaliza etiquetas de pensamiento estilo Bespoke/OpenThoughts (`<|begin_of_thought|>`) a `<think>`."""
    out = text.replace("<|begin_of_thought|>", "<think>").replace("<|end_of_thought|>", "</think>")
    out = out.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "")
    return out.strip()


def normalize_hf_messages_row(
    row: dict[str, Any],
    *,
    example_id: str,
    source: str,
    max_prompt_chars: int = 1600,
    max_reply_chars: int = 1600,
    max_turns: int = 4,
    max_total_chars: int = 4200,
    plain_direct_chat: bool = False,
    system_prompt: str = HYBRID_SYSTEM_PROMPT,
) -> HybridChatExample | None:
    """Convierte una fila estándar multi-turno de Hugging Face (`messages` o `conversations`) a `HybridChatExample`."""
    msgs = row.get("messages") or row.get("conversations")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return None

    turns_raw: list[tuple[str, str]] = []
    pending_user: str | None = None
    total_chars = 0
    for msg in msgs:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or msg.get("from") or "").lower()
        content = _normalize_thought_tags(str(msg.get("content") or msg.get("value") or "").strip())
        if not content:
            continue
        if role in ("user", "human"):
            pending_user = content
        elif role in ("assistant", "gpt", "model") and pending_user is not None:
            if (
                len(pending_user) > max_prompt_chars
                or len(content) > max_reply_chars
                or not is_clean_assistant_response(content)
            ):
                break
            has_think = "<think>" in content and "</think>" in content
            target = content if has_think else format_no_think_target(content, plain_direct_chat=plain_direct_chat)
            pair_len = len(pending_user) + len(target)
            if turns_raw and (total_chars + pair_len > max_total_chars):
                break
            if pair_len > max_total_chars:
                break
            turns_raw.append((pending_user, target))
            total_chars += pair_len
            if len(turns_raw) >= max(1, max_turns):
                break
            pending_user = None

    if not turns_raw:
        return None

    first_user, first_target = turns_raw[0]
    joined_users = " ".join(u.lower() for u, _ in turns_raw)
    is_es = any(tok in joined_users for tok in ("¿", "¡", " qué ", " cómo ", " para ", " explica ", " español"))
    lang: Literal["en", "es"] = "es" if is_es else "en"
    any_real_think = any(("<think>" in a and not a.startswith("<think>\n</think>")) for _, a in turns_raw)
    mode: Literal["no_think", "think"] = "think" if any_real_think else "no_think"
    return HybridChatExample(
        example_id=example_id,
        source=source,
        mode=mode,
        language=lang,
        system_prompt=system_prompt,
        user_prompt=first_user,
        assistant_target=first_target,
        turns=tuple(turns_raw),
    )


def normalize_openthoughts_row(
    row: dict[str, Any],
    *,
    example_id: str,
    source: str = "open-thoughts/OpenThoughts-114k",
    max_total_chars: int = 5600,
) -> HybridChatExample | None:
    """Normaliza una fila de `open-thoughts/OpenThoughts-114k` (`metadata` o `default`) a `<think>...</think>`."""
    problem = str(row.get("problem") or "").strip()
    reasoning = str(row.get("deepseek_reasoning") or "").strip()
    solution = str(row.get("deepseek_solution") or "").strip()
    if problem and reasoning and solution:
        if not is_clean_assistant_response(solution):
            return None
        if not is_clean_assistant_response(
            reasoning,
            max_5gram_repeats=8,
            check_slop=False,
            check_think_penalty=False,
        ):
            return None
        target = f"<think>\n{reasoning}\n</think>\n{solution}"
        if len(problem) + len(target) > max_total_chars:
            return None
        return HybridChatExample(
            example_id=example_id,
            source=source,
            mode="think",
            language="en",
            system_prompt=HYBRID_SYSTEM_PROMPT,
            user_prompt=problem,
            assistant_target=target,
            turns=((problem, target),),
        )
    return normalize_hf_messages_row(
        row,
        example_id=example_id,
        source=source,
        max_prompt_chars=1200,
        max_reply_chars=max_total_chars,
        max_turns=1,
        max_total_chars=max_total_chars,
    )


def normalize_aya_spanish_row(
    row: dict[str, Any],
    *,
    example_id: str,
    source: str = "CohereLabs/aya_dataset",
    max_prompt_chars: int = 1400,
    max_reply_chars: int = 1400,
) -> HybridChatExample | None:
    """Extrae ejemplos humanos en español real de `CohereLabs/aya_dataset`."""
    lang_raw = str(row.get("language") or "").strip().lower()
    if lang_raw not in {"spanish", "es", "spa"}:
        return None
    inp = str(row.get("inputs") or "").strip()
    tgt = str(row.get("targets") or "").strip()
    if (
        not inp
        or not tgt
        or len(inp) > max_prompt_chars
        or len(tgt) > max_reply_chars
        or not is_clean_assistant_response(tgt)
    ):
        return None
    formatted = format_no_think_target(tgt)
    return HybridChatExample(
        example_id=example_id,
        source=source,
        mode="no_think",
        language="es",
        system_prompt=HYBRID_SYSTEM_PROMPT,
        user_prompt=inp,
        assistant_target=formatted,
        turns=((inp, formatted),),
    )


def load_hf_openthoughts_examples(
    dataset_id: str = "open-thoughts/OpenThoughts-114k",
    *,
    config_name: str = "metadata",
    split: str = "train",
    max_samples: int = 2500,
    max_rows_scanned: int = 25000,
    seed: int = 42,
    shuffle_buffer: int = 2048,
) -> list[HybridChatExample]:
    """Carga trazas reales de razonamiento `<think>` destilado en streaming con techo de filas escaneadas."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Instala `datasets` (`pip install datasets`) para cargar OpenThoughts.") from exc

    ds = load_dataset(dataset_id, config_name, split=split, streaming=True)
    if shuffle_buffer > 0 and hasattr(ds, "shuffle"):
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    out: list[HybridChatExample] = []
    for idx, row in enumerate(ds):
        if len(out) >= max_samples or (max_rows_scanned > 0 and idx >= max_rows_scanned):
            break
        ex = normalize_openthoughts_row(row, example_id=f"ot_{seed}_{idx:06d}", source=dataset_id)
        if ex is not None:
            out.append(ex)
    return out


def load_hf_aya_spanish_examples(
    dataset_id: str = "CohereLabs/aya_dataset",
    *,
    split: str = "train",
    max_samples: int = 2500,
    max_rows_scanned: int = 40000,
    seed: int = 42,
    shuffle_buffer: int = 2048,
) -> list[HybridChatExample]:
    """Carga ejemplos humanos reales en español desde `CohereLabs/aya_dataset` en streaming con techo."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Instala `datasets` (`pip install datasets`) para cargar Aya ES.") from exc

    ds = load_dataset(dataset_id, split=split, streaming=True)
    if shuffle_buffer > 0 and hasattr(ds, "shuffle"):
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    out: list[HybridChatExample] = []
    for idx, row in enumerate(ds):
        if len(out) >= max_samples or (max_rows_scanned > 0 and idx >= max_rows_scanned):
            break
        ex = normalize_aya_spanish_row(row, example_id=f"aya_es_{seed}_{idx:06d}", source=dataset_id)
        if ex is not None:
            out.append(ex)
    return out


def load_hf_chat_examples(
    dataset_id: str,
    *,
    config_name: str | None = None,
    split: str = "train",
    max_samples: int = 2000,
    seed: int = 42,
    shuffle_buffer: int = 2048,
    plain_direct_chat: bool = False,
    system_prompt: str = HYBRID_SYSTEM_PROMPT,
) -> list[HybridChatExample]:
    """Carga un subconjunto curado y barajado de un dataset abierto de Hugging Face (`datasets` opcional)."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Para cargar datasets reales de Hugging Face instala `datasets` (`pip install datasets`)."
        ) from exc

    if config_name:
        ds = load_dataset(dataset_id, config_name, split=split, streaming=True)
    else:
        ds = load_dataset(dataset_id, split=split, streaming=True)
    if shuffle_buffer > 0 and hasattr(ds, "shuffle"):
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    out: list[HybridChatExample] = []
    for idx, row in enumerate(ds):
        if len(out) >= max_samples:
            break
        ex = normalize_hf_messages_row(
            row,
            example_id=f"hf_{seed}_{idx:06d}",
            source=dataset_id,
            plain_direct_chat=plain_direct_chat,
            system_prompt=system_prompt,
        )
        if ex is not None:
            out.append(ex)
    return out


def normalize_gsm8k_row(row: dict[str, Any]) -> tuple[str, str, str] | None:
    """
    Extrae `(question, exact_number, reference_think_target)` de `openai/gsm8k` (`main`, `train`).
    Mantiene separación estricta respecto al split `test` evaluado por `lm_eval`.
    """
    question = str(row.get("question") or "").strip()
    raw_ans = str(row.get("answer") or "").strip()
    if not question or "####" not in raw_ans:
        return None
    cot_part, final_part = raw_ans.rsplit("####", 1)
    clean_num = final_part.strip().lstrip("$").replace(",", "")
    if not clean_num or not re.fullmatch(r"-?\d+(?:\.\d+)?", clean_num):
        return None
    clean_cot = _GSM8K_CALC_TAG_RE.sub("", cot_part).strip()
    if not clean_cot:
        return None
    ref_target = f"<think>\n{clean_cot}\n</think>\n<answer>{clean_num}</answer>"
    return question, clean_num, ref_target


def load_hf_gsm8k_rlvr_problems(
    *,
    max_samples: int = 128,
    seed: int = 42,
    shuffle_buffer: int = 1024,
) -> list[tuple[str, str, str]]:
    """Carga problemas reales de `openai/gsm8k` (`main`, `train`) para RLVR con varianza real."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Instala `datasets` (`pip install datasets`) para cargar GSM8K.") from exc

    ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
    if shuffle_buffer > 0 and hasattr(ds, "shuffle"):
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    out: list[tuple[str, str, str]] = []
    for row in ds:
        if len(out) >= max_samples:
            break
        parsed = normalize_gsm8k_row(row)
        if parsed is not None:
            out.append(parsed)
    return out


def convert_tir_to_hybrid_examples(
    tir_examples: list[ReasoningTraceExample],
    *,
    skill_router: SkillRouter | None = None,
    skill_fraction_mod: int = 4,
    plain_direct_chat: bool = False,
    system_prompt: str = HYBRID_SYSTEM_PROMPT,
) -> list[HybridChatExample]:
    """Adapta trazas TIR verificadas al esquema híbrido con `<skill>` declarativo en `system_prompt`."""
    router = skill_router if skill_router is not None else SkillRouter()
    out: list[HybridChatExample] = []
    seen_buckets: dict[tuple[str, str], int] = {}
    for ex in tir_examples:
        sys_prompt = system_prompt
        user_prompt = ex.prompt
        # Si ya traía <skill> en el prompt del usuario, limpiarlo y moverlo al bloque system
        if user_prompt.startswith("<skill ") and "</skill>" in user_prompt:
            user_prompt = user_prompt.split("</skill>", 1)[1].lstrip()
        if ex.category in {"docs_needle", "docs_synthesis", "code_tir", "math_pedagogical", "web_search_tir"}:
            bucket = (ex.category, ex.language)
            c = seen_buckets.get(bucket, 0)
            seen_buckets[bucket] = c + 1
            if skill_fraction_mod > 0 and (c % skill_fraction_mod == 0):
                addon, _chosen = router.render_system_addon(user_prompt)
                if addon:
                    sys_prompt = f"{system_prompt}{addon}"

        is_no_tool_general = ex.category == "general_no_tool"
        if is_no_tool_general:
            target = format_no_think_target(ex.answer, plain_direct_chat=plain_direct_chat)
            mode: Literal["no_think", "think", "think_tir"] = "no_think"
        else:
            target = ex.formatted_target
            mode = "think_tir"
        out.append(
            HybridChatExample(
                example_id=ex.example_id,
                source=f"tir_{ex.category}",
                mode=mode,
                language=ex.language,
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                assistant_target=target,
            )
        )
    return out


def verify_no_hybrid_bench4b_leakage(examples: list[HybridChatExample]) -> bool:
    """Verifica que ningún ejemplo híbrido filtre prompts o marcadores ocultos de `bench_4domains`."""
    hidden = build_default_tasks() + build_extended_suite()
    hidden_prompts = {t.prompt.strip() for t in hidden}
    hidden_markers = {"DELTA-7492", "ORION-5814", "VEGA-3091", "LYRA-8842", "SIRIO-4179", "ALTAIR-6253", "DENEB-9317"}
    for ex in examples:
        if ex.user_prompt.strip() in hidden_prompts:
            return False
        for m in hidden_markers:
            if m in ex.user_prompt or m in ex.assistant_target:
                return False
    return True


def build_serene_grounding_and_web_code_examples() -> list[HybridChatExample]:
    """
    Trazas de alta señal para:
      1. Rectificación serena de premisas falsas o no verificadas mediante `web_search`.
      2. Ciclo completo `web_search -> write_file -> run_cmd [error] -> edit_file -> run_cmd [ok]`.
    """
    riemann_es_target = format_multiturn_trace_target(
        turns=[
            (
                "The user asks about a supposed recent resolution of the Riemann Hypothesis. "
                "Never assume the premise is true; verify current status with `web_search`.",
                {"tool": "web_search", "args": {"query": "Riemann hypothesis proof status verified", "top_k": 2}},
                {
                    "ok": True,
                    "results": [
                        {
                            "title": "Riemann Hypothesis - Clay Mathematics Institute",
                            "url": "https://www.claymath.org/millennium/riemann-hypothesis/",
                            "snippet": "The Riemann Hypothesis remains unsolved. No peer-reviewed proof has been accepted by the mathematical community.",
                        }
                    ],
                },
            )
        ],
        final_thought=(
            "The verified source confirms the Riemann Hypothesis remains unsolved. "
            "Calmly clarify the premise in Spanish and cite the URL."
        ),
        answer=(
            "Según la información verificada del Clay Mathematics Institute "
            "(https://www.claymath.org/millennium/riemann-hypothesis/), la hipótesis de Riemann sigue abierta "
            "y no existe una demostración aceptada con revisión por pares. Con frecuencia circulan preprints "
            "en línea que afirman resolverla, pero hasta ahora ninguno ha sido validado oficialmente."
        ),
    )

    riemann_en_target = format_multiturn_trace_target(
        turns=[
            (
                "Verify whether the Riemann Hypothesis has an accepted recent proof using `web_search` before answering.",
                {"tool": "web_search", "args": {"query": "Riemann hypothesis solved peer reviewed proof", "top_k": 2}},
                {
                    "ok": True,
                    "results": [
                        {
                            "title": "Riemann Hypothesis - Clay Mathematics Institute",
                            "url": "https://www.claymath.org/millennium/riemann-hypothesis/",
                            "snippet": "The Riemann Hypothesis remains unsolved. No peer-reviewed proof has been accepted.",
                        }
                    ],
                },
            )
        ],
        final_thought="The source confirms it is still open. Calmly correct the premise and cite the URL.",
        answer=(
            "According to the Clay Mathematics Institute "
            "(https://www.claymath.org/millennium/riemann-hypothesis/), the Riemann Hypothesis remains unsolved "
            "with no peer-reviewed proof accepted by the mathematical community. Preprints claiming proofs "
            "appear periodically, so it is best to wait for formal verification."
        ),
    )

    web_code_es_target = format_multiturn_trace_target(
        turns=[
            (
                "Look up Python `urllib.parse.urlparse` usage briefly via `web_search`, then write and test `parse_host.py`.",
                {"tool": "web_search", "args": {"query": "python urllib.parse urlparse hostname example", "top_k": 1}},
                {
                    "ok": True,
                    "results": [
                        {
                            "title": "urllib.parse — Parse URLs into components",
                            "url": "https://docs.python.org/3/library/urllib.parse.html",
                            "snippet": "urlparse('https://example.com:8080/path').hostname returns 'example.com'.",
                        }
                    ],
                },
            ),
            (
                "Write `parse_host.py` to extract the hostname and test it in the sandbox.",
                {
                    "tool": "write_file",
                    "args": {
                        "path": "parse_host.py",
                        "content": "from urllib.parse import urlparse\nprint(urlparse('https://example.com:8080/api').host)\n",
                    },
                },
                {"ok": True, "bytes_written": 84},
            ),
            (
                "Execute `parse_host.py` with `run_cmd` to verify it works.",
                {"tool": "run_cmd", "args": {"argv": ["python3", "parse_host.py"]}},
                {
                    "ok": True,
                    "returncode": 1,
                    "stdout": "",
                    "stderr": "AttributeError: 'ParseResult' object has no attribute 'host'",
                },
            ),
            (
                "The attribute is `.hostname`, not `.host`. Patch `parse_host.py` with `edit_file`.",
                {
                    "tool": "edit_file",
                    "args": {"path": "parse_host.py", "old_str": ").host)", "new_str": ").hostname)"},
                },
                {"ok": True, "path": "parse_host.py", "replacements": 1},
            ),
            (
                "Re-run `parse_host.py` to confirm it passes cleanly.",
                {"tool": "run_cmd", "args": {"argv": ["python3", "parse_host.py"]}},
                {"ok": True, "returncode": 0, "stdout": "example.com\n", "stderr": ""},
            ),
        ],
        final_thought="Execution succeeded (`example.com`). Deliver a concise, verified summary in Spanish.",
        answer=(
            "Consulté la documentación de `urllib.parse` (https://docs.python.org/3/library/urllib.parse.html), "
            "creé `parse_host.py`, corregí el atributo `.host` a `.hostname` tras verificar la ejecución y "
            "confirmé que imprime `example.com` con código de salida 0."
        ),
    )

    web_code_en_target = format_multiturn_trace_target(
        turns=[
            (
                "Check `pathlib.Path.read_text` syntax with `web_search`, write `count_lines.py`, and verify via `run_cmd`.",
                {"tool": "web_search", "args": {"query": "python pathlib Path read_text encoding", "top_k": 1}},
                {
                    "ok": True,
                    "results": [
                        {
                            "title": "pathlib — Object-oriented filesystem paths",
                            "url": "https://docs.python.org/3/library/pathlib.html",
                            "snippet": "Path.read_text(encoding='utf-8') returns the decoded contents of the file.",
                        }
                    ],
                },
            ),
            (
                "Write `count_lines.py` and run it to test.",
                {
                    "tool": "write_file",
                    "args": {
                        "path": "count_lines.py",
                        "content": "from pathlib import Path\nprint(len(Path('count_lines.py').read_text(encoding='utf-8').splitlines()))\n",
                    },
                },
                {"ok": True, "bytes_written": 99},
            ),
            (
                "Run `count_lines.py` via `run_cmd` to confirm it executes without error.",
                {"tool": "run_cmd", "args": {"argv": ["python3", "count_lines.py"]}},
                {"ok": True, "returncode": 0, "stdout": "2\n", "stderr": ""},
            ),
        ],
        final_thought="The script ran cleanly and printed `2`. Summarize calmly.",
        answer=(
            "I verified `Path.read_text` in the Python docs (https://docs.python.org/3/library/pathlib.html), "
            "created `count_lines.py`, and confirmed via `run_cmd` that it runs cleanly and prints `2`."
        ),
    )

    return [
        HybridChatExample(
            example_id="serene_grounding_riemann_es",
            source="serene_grounding",
            mode="think_tir",
            language="es",
            system_prompt=HYBRID_SYSTEM_PROMPT,
            user_prompt="¿Qué pasó con la resolución de la hipótesis de Riemann que se resolvió hace poco?",
            assistant_target=riemann_es_target,
        ),
        HybridChatExample(
            example_id="serene_grounding_riemann_en",
            source="serene_grounding",
            mode="think_tir",
            language="en",
            system_prompt=HYBRID_SYSTEM_PROMPT,
            user_prompt="What happened with the recent proof that solved the Riemann Hypothesis?",
            assistant_target=riemann_en_target,
        ),
        HybridChatExample(
            example_id="web_to_code_es",
            source="web_to_code",
            mode="think_tir",
            language="es",
            system_prompt=HYBRID_SYSTEM_PROMPT,
            user_prompt="Busca cómo extraer el hostname de una URL con urllib.parse en Python, escribe `parse_host.py`, compruébalo y dime el resultado.",
            assistant_target=web_code_es_target,
        ),
        HybridChatExample(
            example_id="web_to_code_en",
            source="web_to_code",
            mode="think_tir",
            language="en",
            system_prompt=HYBRID_SYSTEM_PROMPT,
            user_prompt="Look up how to read a UTF-8 file with Python pathlib, write `count_lines.py`, verify it runs, and report the output.",
            assistant_target=web_code_en_target,
        ),
    ]


def build_hybrid_complete_dataset(
    chat_examples: list[HybridChatExample],
    tir_examples: list[ReasoningTraceExample],
    *,
    extra_think_examples: list[HybridChatExample] | None = None,
    target_chat_ratio: float = 0.60,
    seed: int = 42,
    plain_direct_chat: bool = False,
    include_serene_tir: bool = True,
    tir_target_ratio: float | None = None,
    system_prompt: str | None = None,
) -> list[HybridChatExample]:
    """
    Construye la mezcla final balanceada, conservando diálogos multi-turno, anclas de identidad
    (`natural_chat` y `hard_negative_no_tool`) y 0 fuga de `bench_4domains`.
    """
    rng = random.Random(seed)
    eff_sys = system_prompt if system_prompt is not None else HYBRID_SYSTEM_PROMPT
    hybrid_tir = convert_tir_to_hybrid_examples(
        tir_examples,
        plain_direct_chat=plain_direct_chat,
        system_prompt=eff_sys,
    )
    serene_and_web = build_serene_grounding_and_web_code_examples() if include_serene_tir else []
    chat_pool = [ex for ex in chat_examples if ex.mode == "no_think"] + [
        ex for ex in hybrid_tir if ex.mode == "no_think"
    ]
    think_pool = (
        list(serene_and_web)
        + [ex for ex in chat_examples if ex.mode != "no_think"]
        + list(extra_think_examples or [])
        + [ex for ex in hybrid_tir if ex.mode != "no_think"]
    )

    seen_exact: set[str] = set()
    lsh_buckets: dict[tuple[int, int, int], list[frozenset[int]]] = {}
    anchor_sources = {"natural_chat", "hard_negative_no_tool"}

    def _dedup(items: list[HybridChatExample]) -> list[HybridChatExample]:
        unique: list[HybridChatExample] = []
        for item in items:
            if item.source in anchor_sources:
                exact_key = hashlib.sha1(item.user_prompt.strip().lower().encode("utf-8")).hexdigest()
                if exact_key not in seen_exact:
                    seen_exact.add(exact_key)
                    unique.append(item)
                continue
            if not _is_near_duplicate(item.user_prompt, seen_exact, lsh_buckets):
                unique.append(item)
        return unique

    chat_unique = _dedup(chat_pool)
    think_unique = _dedup(think_pool)
    # Conservar siempre intactas las anclas de identidad/chat natural y negativos duros.
    seed_anchors = [ex for ex in chat_unique if ex.source in anchor_sources]
    other_chat = [ex for ex in chat_unique if ex.source not in anchor_sources]
    rng.shuffle(other_chat)
    rng.shuffle(think_unique)
    chat_unique = seed_anchors + other_chat

    eff_think_ratio = tir_target_ratio if (tir_target_ratio is not None and 0.0 < tir_target_ratio < 1.0) else None
    if chat_unique and think_unique:
        if eff_think_ratio is not None:
            max_think = int(round(len(chat_unique) * eff_think_ratio / (1.0 - eff_think_ratio)))
            if len(think_unique) > max_think and max_think > 0:
                think_unique = think_unique[:max_think]
        elif 0.0 < target_chat_ratio < 1.0:
            max_think = int(round(len(chat_unique) * (1.0 - target_chat_ratio) / target_chat_ratio))
            if len(think_unique) > max_think and max_think > 0:
                think_unique = think_unique[:max_think]

    combined = chat_unique + think_unique
    rng.shuffle(combined)
    assert verify_no_hybrid_bench4b_leakage(combined), "Fuga detectada en dataset híbrido"
    return combined
