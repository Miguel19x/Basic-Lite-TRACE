# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""
Filtro de error reducible en dos velocidades (costo amortizado):
  - Velocidad 1 (Offline, una sola pasada previa a SFT): puntuación determinista de densidad de
    señal estructural y cálculo exacto de *reducible loss* (`loss_model - loss_ref`, estilo RHO-LOSS)
    cuando se dispone de pérdidas de referencia, reteniendo el top-`keep_ratio` más aprendible sin
    descartar anclas protegidas (`natural_chat`, `hard_negative_no_tool`, `tir_verified`).
  - Velocidad 2 (Online en RL, costo extra $0): filtro dinámico *DAPO* que descarta grupos con
    varianza cero sobre *rollouts* ya generados y contabiliza la tasa de descarte.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any, TypeVar

T = TypeVar("T")

_CODE_OR_MATH_RE = re.compile(
    r"(?:```|def\s+\w+|class\s+\w+|import\s+\w+|SELECT\s+|=\s*-?\d+|\b\d+\s*[\+\-\*/]\s*\d+)",
    re.IGNORECASE,
)
_REASONING_MARKERS_RE = re.compile(
    r"(?:\b(?:because|therefore|however|step\s+\d|first,|second,|porque|por\s+lo\s+tanto|paso\s+\d|sin\s+embargo)\b)",
    re.IGNORECASE,
)


def compute_reducible_error_scores(
    model_losses: Sequence[float],
    ref_losses: Sequence[float],
) -> list[float]:
    """
    Calcula el puntaje RHO-LOSS (`loss_model - loss_ref`) por ejemplo:
      - Alto y positivo: el modelo actual todavía comete error, pero la referencia demuestra que es aprendible.
      - Bajo o negativo: ya aprendido (`loss_model` pequeño) o ruido irreducible (`loss_ref` alto).
    Ejemplos con valores no finitos reciben `-inf` para quedar descartados con seguridad.
    """
    if len(model_losses) != len(ref_losses):
        raise ValueError(f"Longitudes distintas: model={len(model_losses)} vs ref={len(ref_losses)}")
    scores: list[float] = []
    for lm, lr in zip(model_losses, ref_losses, strict=True):
        fm, fr = float(lm), float(lr)
        if not (math.isfinite(fm) and math.isfinite(fr)):
            scores.append(float("-inf"))
        else:
            scores.append(round(fm - fr, 6))
    return scores


def score_structural_signal_density(
    user_prompt: str,
    assistant_target: str,
    turns: Sequence[tuple[str, str]] = (),
) -> float:
    """
    Puntaje determinista offline ($0 GPU) de densidad de señal instructiva para priorizar SFT:
      - Premia diversidad léxica, longitud útil (sin ruido extremo ni micro-respuestas vacías),
        diálogos multi-turno reales, presencia de código/matemáticas y conectores de razonamiento.
      - Penaliza respuestas triviales (<4 palabras) o repetición léxica excesiva.
    """
    eff_turns = list(turns) if turns else [(user_prompt, assistant_target)]
    combined_ans = "\n".join(a.strip() for _, a in eff_turns if a.strip())
    if not combined_ans:
        return 0.0

    words = re.findall(r"\w+", combined_ans.lower())
    n_words = len(words)
    if n_words < 4:
        return 0.1

    unique_ratio = len(set(words)) / n_words
    len_score = min(1.0, n_words / 40.0) if n_words <= 450 else max(0.35, 1.0 - (n_words - 450) / 1200.0)
    multiturn_bonus = min(0.35, 0.15 * (len(eff_turns) - 1))
    code_math_bonus = 0.25 if _CODE_OR_MATH_RE.search(combined_ans) else 0.0
    reasoning_bonus = 0.20 if _REASONING_MARKERS_RE.search(combined_ans) else 0.0
    repetition_penalty = 0.40 if unique_ratio < 0.35 else 0.0

    score = (
        (0.60 * len_score)
        + (0.40 * unique_ratio)
        + multiturn_bonus
        + code_math_bonus
        + reasoning_bonus
        - repetition_penalty
    )
    return round(max(0.0, score), 6)


def filter_examples_offline(
    examples: Sequence[T],
    *,
    keep_ratio: float = 0.75,
    scores: Sequence[float] | None = None,
    preserve_sources: tuple[str, ...] = ("natural_chat", "hard_negative_no_tool", "tir_verified"),
) -> tuple[list[T], dict[str, Any]]:
    """
    Aplica el filtro offline de Velocidad 1 preservando 100% de las fuentes ancla (`preserve_sources`)
    y reteniendo el top-`keep_ratio` de los ejemplos restantes por puntaje de error reducible / densidad.
    """
    if not (0.0 < float(keep_ratio) <= 1.0):
        raise ValueError(f"keep_ratio debe estar en (0.0, 1.0], recibido: {keep_ratio}")
    if not examples:
        return [], {"input_count": 0, "kept_count": 0, "dropped_count": 0, "protected_count": 0, "keep_ratio": float(keep_ratio)}
    if scores is not None and len(scores) != len(examples):
        raise ValueError(f"scores ({len(scores)}) debe coincidir con examples ({len(examples)})")

    protected_set = set(preserve_sources)
    protected: list[T] = []
    scored_candidates: list[tuple[float, int, T]] = []

    for idx, ex in enumerate(examples):
        src = str(getattr(ex, "source", ""))
        if src in protected_set:
            protected.append(ex)
            continue
        if scores is not None:
            sc = float(scores[idx])
        else:
            turns = ex.effective_turns() if hasattr(ex, "effective_turns") else ()
            sc = score_structural_signal_density(
                str(getattr(ex, "user_prompt", "")),
                str(getattr(ex, "assistant_target", "")),
                turns,
            )
        if math.isfinite(sc):
            scored_candidates.append((sc, idx, ex))

    if keep_ratio >= 1.0 or not scored_candidates:
        kept_candidates = [ex for _, _, ex in scored_candidates]
    else:
        n_keep = max(1, int(round(len(scored_candidates) * float(keep_ratio))))
        ranked = sorted(scored_candidates, key=lambda item: (-item[0], item[1]))
        top_indices = {idx for _, idx, _ in ranked[:n_keep]}
        kept_candidates = [ex for _, idx, ex in scored_candidates if idx in top_indices]

    kept = protected + kept_candidates
    return kept, {
        "input_count": len(examples),
        "kept_count": len(kept),
        "dropped_count": len(examples) - len(kept),
        "protected_count": len(protected),
        "keep_ratio": float(keep_ratio),
    }


def dapo_group_has_signal(rewards: Sequence[float], *, eps: float = 1e-6) -> bool:
    """Velocidad 2 (DAPO online, $0 extra): devuelve True solo si el grupo tiene varianza no nula."""
    if len(rewards) < 2:
        return False
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    return math.sqrt(var_r) >= eps


__all__ = [
    "compute_reducible_error_scores",
    "dapo_group_has_signal",
    "filter_examples_offline",
    "score_structural_signal_density",
]
