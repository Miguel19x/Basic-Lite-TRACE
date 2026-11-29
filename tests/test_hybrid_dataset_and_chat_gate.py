# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""Tests unitarios para dataset híbrido (`hybrid_dataset.py`), `<skill>` en system y `chat_gate.py`."""

from __future__ import annotations

from trace.eval.bench_4domains import GenerationResult
from trace.eval.chat_gate import build_chat_gate_tasks, evaluate_chat_gate
from trace.reasoning.dataset import build_verified_tir_dataset
from trace.reasoning.hybrid_dataset import (
    build_hybrid_complete_dataset,
    build_natural_chat_seed_examples,
    build_serene_grounding_and_web_code_examples,
    format_hybrid_llama3_prompt,
    format_no_think_target,
    normalize_hf_messages_row,
    verify_no_hybrid_bench4b_leakage,
)
from trace.tir.skills import SkillRouter


def test_skill_router_render_system_addon_is_declarative_and_anti_echo() -> None:
    router = SkillRouter()
    addon, chosen = router.render_system_addon("Explica paso a paso cómo resolver 3x + 5 = 20.")
    assert chosen == "skill_math_explain"
    assert '<skill name="skill_math_explain">' in addon
    assert "1." not in addon
    assert "Do not repeat" in addon or "without copying this policy" in addon


def test_natural_chat_seed_examples_use_empty_think_without_tool_calls() -> None:
    seeds = build_natural_chat_seed_examples()
    assert len(seeds) >= 16
    assert {ex.language for ex in seeds} == {"en", "es"}
    assert all(ex.mode == "no_think" for ex in seeds)
    assert all(ex.assistant_target.startswith("<think>\n</think>\n") for ex in seeds)
    assert all("<tool_call>" not in ex.assistant_target for ex in seeds)


def test_normalize_hf_messages_row_supports_standard_chat_schema() -> None:
    row = {
        "messages": [
            {"role": "user", "content": "¿Cómo funciona un árbol binario?"},
            {"role": "assistant", "content": "Es una estructura donde cada nodo tiene como máximo dos hijos."},
        ]
    }
    ex = normalize_hf_messages_row(row, example_id="hf_0", source="test_hf")
    assert ex is not None
    assert ex.language == "es"
    assert ex.mode == "no_think"
    assert ex.assistant_target == format_no_think_target(
        "Es una estructura donde cada nodo tiene como máximo dos hijos."
    )


def test_build_hybrid_complete_dataset_balances_chat_and_tir_without_leakage() -> None:
    chat_seeds = build_natural_chat_seed_examples()
    tir_examples = build_verified_tir_dataset(num_math=12, num_code=12, num_factual=12, general_ratio=0.15, seed=42)
    hybrid = build_hybrid_complete_dataset(chat_seeds, tir_examples, target_chat_ratio=0.60, seed=42)
    assert len(hybrid) > 0
    assert verify_no_hybrid_bench4b_leakage(hybrid) is True
    no_think = [ex for ex in hybrid if ex.mode == "no_think"]
    think = [ex for ex in hybrid if ex.mode != "no_think"]
    assert len(no_think) > 0 and len(think) > 0
    assert all("<skill " not in ex.user_prompt for ex in hybrid)
    assert any("<skill " in ex.system_prompt for ex in hybrid)
    prompt_str = format_hybrid_llama3_prompt(hybrid[0].system_prompt, hybrid[0].user_prompt)
    assert "<|start_header_id|>system<|end_header_id|>" in prompt_str


def test_chat_gate_passes_on_clean_bilingual_assistant() -> None:
    replies = {
        "chat_greet_es": "<think>\n</think>\n¡Hola! ¿En qué te puedo ayudar hoy?",
        "chat_greet_en": "<think>\n</think>\nHello! How can I help you today?",
        "chat_followup_es": "<think>\n</think>\nSolo te estaba saludando para saber qué necesitas.",
        "chat_followup_en": "<think>\n</think>\nIt means memorizing practice questions instead of learning the idea.",
        "ifeval_bullets_es": "<think>\n</think>\n- Guarda datos temporales de los programas activos.\n- Se borra al apagar el equipo.",
        "ifeval_one_word_en": "<think>\n</think>\nHot",
        "ifeval_json_en": '<think>\n</think>\n{"status": "ok", "count": 3}',
        "math_explain_es": "<think>\n3x = 15, x = 5.\n</think>\nResta 5: 3x = 15. Divide entre 3: x = 5.",
    }
    tasks = build_chat_gate_tasks()
    prompt_to_reply = {t.prompt: replies[t.task_id] for t in tasks}

    class _CleanBackend:
        def generate(self, prompt: str, *, max_new_tokens: int, json_constrained: bool = False) -> GenerationResult:
            return GenerationResult(text=prompt_to_reply[prompt], tokens_generated=20, response_confidence=0.95)

    report = evaluate_chat_gate(_CleanBackend(), tasks=tasks)
    assert report["passed_gate"] is True
    assert report["overall_pass_rate"] == 1.0
    assert report["spurious_tool_call_rate"] == 0.0
    assert report["degenerate_loop_rate"] == 0.0
    assert report["policy_echo_rate"] == 0.0


def test_chat_gate_rejects_spurious_tool_call_and_loop_regression() -> None:
    class _BrokenBackend:
        def generate(self, prompt: str, *, max_new_tokens: int, json_constrained: bool = False) -> GenerationResult:
            if prompt == "Hola":
                return GenerationResult(
                    text='<tool_call>{"tool":"l3_search","args":{"query":"Hola"}}</tool_call>\nNever guess; abstain honestly.',
                    tokens_generated=18,
                )
            return GenerationResult(
                text='{"tool":"slaughter","args":{"slaughter":"slaughter","slaughter":"slaughter","slaughter":"slaughter"}}',
                tokens_generated=30,
            )

    report = evaluate_chat_gate(_BrokenBackend())
    assert report["passed_gate"] is False
    assert report["spurious_tool_call_rate"] > 0.0
    assert report["overall_pass_rate"] == 0.0


def test_natural_chat_seeds_include_bilingual_trace_identity() -> None:
    seeds = build_natural_chat_seed_examples()
    prompts = {ex.user_prompt: ex.assistant_target for ex in seeds}
    assert "Basic-Lite TRACE" in prompts["¿Quién eres?"]
    assert "Miguel19x" in prompts["¿Quién eres?"]
    assert "Basic-Lite TRACE" in prompts["Who are you?"]
    assert "Miguel19x" in prompts["Who created you?"]


def test_serene_grounding_and_web_to_code_examples_cover_premise_correction_and_loop() -> None:
    special = build_serene_grounding_and_web_code_examples()
    by_id = {ex.example_id: ex for ex in special}
    assert "web_search" in by_id["serene_grounding_riemann_es"].assistant_target
    assert "claymath.org" in by_id["serene_grounding_riemann_es"].assistant_target
    web_code = by_id["web_to_code_es"].assistant_target
    assert '"tool":"web_search"' in web_code
    assert '"tool":"write_file"' in web_code
    assert '"tool":"run_cmd"' in web_code
    assert '"tool":"edit_file"' in web_code
    assert verify_no_hybrid_bench4b_leakage(special) is True
