# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""
Sistema ligero de Skills con Divulgación Progresiva para agentes 2B en CPU.

Diseñado para ventanas compactas (`max_ctx=1024`):
  - Cada skill es curado, determinista y ultracorto (`<= 600` caracteres, ~150 tokens).
  - El enrutamiento ocurre en el host en Python (<1 ms, 0 turnos extra del LLM).
  - Inyecta como máximo 1 skill por tarea; ante duda o consultas simples devuelve `None`
    para evitar contaminación de contexto (*context rot*) y falsos disparos (*misrouting*).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_SKILL_CHARS = 600


@dataclass(frozen=True)
class AgentSkill:
    name: str
    triggers: tuple[str, ...]
    instructions: str


def build_default_skills() -> tuple[AgentSkill, ...]:
    """Devuelve los 4 skills curados en estilo declarativo anti-eco para Basic-Lite TRACE 2B."""
    return (
        AgentSkill(
            name="skill_long_doc",
            triggers=(
                "section 1",
                "sección 1",
                "paragraph 1",
                "párrafo 1",
                "operations log",
                "bitácora operativa",
                "documento",
                "pasaje",
                "manual técnico",
            ),
            instructions=(
                "Policy: answer directly from the provided passage without calling run_cmd or l3_search; "
                "use calc only when combining numeric values across sections. Do not repeat this policy."
            ),
        ),
        AgentSkill(
            name="skill_debug_code",
            triggers=(
                ".py",
                "sandbox",
                "pytest",
                "traceback",
                "edit_file",
                "read_file",
                "grep_search",
                "script",
                "ejecuta",
            ),
            instructions=(
                "Policy: inspect files with read_file/grep_search using exact names, run code via run_cmd, "
                "patch failures with edit_file, and re-run to confirm before answering. Do not repeat this policy."
            ),
        ),
        AgentSkill(
            name="skill_math_explain",
            triggers=(
                "step by step",
                "paso a paso",
                "explain",
                "explica",
                "por qué",
                "why does",
                "ecuación",
                "equation",
            ),
            instructions=(
                "Policy: verify pure arithmetic with calc when needed, then explain the derivation clearly "
                "in the user's language without copying this policy text."
            ),
        ),
        AgentSkill(
            name="skill_web_verify",
            triggers=(
                "web_search",
                "web_fetch",
                "source url",
                "url fuente",
                "sitio web",
                "en internet",
            ),
            instructions=(
                "Policy: query web_search (and web_fetch if needed), ground the answer in returned snippets "
                "with the exact source URL, or abstain if hits are empty. Do not repeat this policy."
            ),
        ),
    )


class SkillRouter:
    """Enrutador determinista y conservador de skills (0 o 1 skill máximo por prompt)."""

    def __init__(
        self,
        skills: tuple[AgentSkill, ...] | list[AgentSkill] | None = None,
        *,
        max_skill_chars: int = MAX_SKILL_CHARS,
        min_score: float = 1.0,
    ) -> None:
        raw_skills = tuple(skills) if skills is not None else build_default_skills()
        for sk in raw_skills:
            if len(sk.instructions) > max_skill_chars:
                raise ValueError(
                    f"Skill '{sk.name}' excede max_skill_chars ({len(sk.instructions)} > {max_skill_chars})."
                )
        self._skills: tuple[AgentSkill, ...] = raw_skills
        self._min_score = float(min_score)

    @property
    def skills(self) -> tuple[AgentSkill, ...]:
        return self._skills

    @staticmethod
    def _score_skill(prompt_lower: str, skill: AgentSkill) -> float:
        score = 0.0
        for trig in skill.triggers:
            t = trig.lower()
            if " " in t or "." in t or "_" in t:
                if t in prompt_lower:
                    score += 1.5
            else:
                if re.search(rf"\b{re.escape(t)}\b", prompt_lower):
                    score += 1.0
        return score

    def select(self, prompt: str) -> AgentSkill | None:
        """Devuelve el único skill más relevante o None si ninguno supera `min_score` o hay empate."""
        prompt_lower = prompt.lower()
        best_skill: AgentSkill | None = None
        best_score = 0.0
        tied = False
        for sk in self._skills:
            sc = self._score_skill(prompt_lower, sk)
            if sc > best_score:
                best_score = sc
                best_skill = sk
                tied = False
            elif sc == best_score and sc > 0.0:
                tied = True
        if best_skill is None or tied or best_score < self._min_score:
            return None
        return best_skill

    def render_system_addon(self, prompt: str) -> tuple[str, str | None]:
        """Devuelve un bloque `<skill>` listo para anexar al `system_prompt` (sin contaminar el mensaje del usuario)."""
        chosen = self.select(prompt)
        if chosen is None:
            return "", None
        block = f'\n\n<skill name="{chosen.name}">\n{chosen.instructions.strip()}\n</skill>'
        return block, chosen.name

    def inject(self, prompt: str) -> tuple[str, str | None]:
        """Inyecta `<skill name="...">...</skill>` solo si hay coincidencia clara."""
        if "<skill " in prompt:
            return prompt, None
        chosen = self.select(prompt)
        if chosen is None:
            return prompt, None
        block = f'<skill name="{chosen.name}">\n{chosen.instructions.strip()}\n</skill>'
        return f"{block}\n\n{prompt}", chosen.name
