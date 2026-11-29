# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""Tests unitarios para el sistema ligero de Skills (`trace/tir/skills.py`)."""

from __future__ import annotations

import pytest

from trace.eval.agent_loop import run_agent_loop
from trace.eval.bench_4domains import GenerationResult
from trace.reasoning.dataset import build_verified_tir_dataset, verify_no_bench4b_leakage
from trace.tir.skills import MAX_SKILL_CHARS, AgentSkill, SkillRouter, build_default_skills


def test_default_skills_respect_compact_character_budget() -> None:
    skills = build_default_skills()
    assert len(skills) == 4
    for sk in skills:
        assert len(sk.instructions) <= MAX_SKILL_CHARS


def test_skill_router_rejects_oversized_skill_definition() -> None:
    oversized = AgentSkill(
        name="skill_bloat",
        triggers=("bloat",),
        instructions="x" * (MAX_SKILL_CHARS + 1),
    )
    with pytest.raises(ValueError, match="max_skill_chars"):
        SkillRouter([oversized])


@pytest.mark.parametrize(
    ("prompt", "expected_skill"),
    [
        ("Bitácora Operativa #12:\nPárrafo 1: calibración...", "skill_long_doc"),
        ("Section 1 (Base Policy): budget is 80. Section 3: subtract 10.", "skill_long_doc"),
        ("Ejecuta `sum_squares.py` en el sandbox y responde el entero.", "skill_debug_code"),
        ("Fix the bug in app.py and re-run pytest in the sandbox.", "skill_debug_code"),
        ("Explica paso a paso cómo resolver la ecuación 3x + 5 = 20.", "skill_math_explain"),
        ("Explain step by step why 2x + 4 = 10 gives x = 3.", "skill_math_explain"),
        ("Usa web_search para hallar la URL fuente de SQLite FTS5.", "skill_web_verify"),
    ],
)
def test_skill_router_selects_expected_skill(prompt: str, expected_skill: str) -> None:
    router = SkillRouter()
    chosen = router.select(prompt)
    assert chosen is not None
    assert chosen.name == expected_skill


@pytest.mark.parametrize(
    "prompt",
    [
        "What is 12 multiplied by 13?",
        "¿En qué año se firmó el Tratado de Tordesillas?",
        "Compute the exact integer value of pow(17, 5, 97).",
        "Hola, ¿cómo estás?",
    ],
)
def test_skill_router_returns_none_on_simple_prompts(prompt: str) -> None:
    router = SkillRouter()
    assert router.select(prompt) is None
    augmented, chosen = router.inject(prompt)
    assert chosen is None
    assert augmented == prompt


def test_agent_loop_injects_skill_before_first_turn() -> None:
    seen_prompts: list[str] = []

    class _DummyBackend:
        def generate(self, prompt: str, *, max_new_tokens: int, json_constrained: bool = False) -> GenerationResult:
            seen_prompts.append(prompt)
            return GenerationResult(
                text='<think>Read directly.</think>\n<tool_call>{"tool":"none","args":{}}</tool_call>\n<answer>OK</answer>',
                tokens_generated=12,
                response_confidence=0.95,
            )

    class _EmptyRegistry:
        def dispatch(self, tool_name: str, args: dict) -> dict:
            raise AssertionError(f"Unexpected tool dispatch: {tool_name} {args}")

    res = run_agent_loop(
        "Bitácora Operativa #4:\nPárrafo 1: estado OK.",
        _DummyBackend(),
        _EmptyRegistry(),
        skill_router=SkillRouter(),
    )
    assert res.selected_skill == "skill_long_doc"
    assert seen_prompts[0].startswith('<skill name="skill_long_doc">')


def test_skill_router_returns_none_on_exact_score_tie() -> None:
    router = SkillRouter()
    # "section 1" (+1.5 skill_long_doc) vs "app.py" (+1.5 skill_debug_code) -> exact tie -> None
    assert router.select("Check Section 1 and app.py") is None


def test_verified_tir_dataset_mixes_skill_augmented_and_bare_examples() -> None:
    examples = build_verified_tir_dataset(num_math=16, num_code=16, num_factual=16, general_ratio=0.15, seed=42)
    with_skill = [ex for ex in examples if "<skill " in ex.prompt]
    without_skill = [ex for ex in examples if "<skill " not in ex.prompt]
    assert len(with_skill) > 0
    assert len(without_skill) > len(with_skill)
    assert {ex.language for ex in with_skill} == {"en", "es"}
    assert all(ex.category != "agentic_debug" for ex in with_skill)
    assert verify_no_bench4b_leakage(examples) is True
