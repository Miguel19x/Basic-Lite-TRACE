# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""Tests unitarios deterministas para filtro RHO en dos velocidades (`rho_filter.py`) y `gspo_policy_loss`."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from trace.reasoning.rho_filter import (
    compute_reducible_error_scores,
    dapo_group_has_signal,
    filter_examples_offline,
    score_structural_signal_density,
)
from trace.reasoning.trainer import gspo_policy_loss


@dataclass(frozen=True)
class _DummyExample:
    example_id: str
    source: str
    user_prompt: str
    assistant_target: str
    turns: tuple[tuple[str, str], ...] = ()

    def effective_turns(self) -> tuple[tuple[str, str], ...]:
        return self.turns if self.turns else ((self.user_prompt, self.assistant_target),)


def test_compute_reducible_error_scores_handles_finite_and_invalid_values() -> None:
    scores = compute_reducible_error_scores([2.5, 0.4, float("nan"), 1.2], [0.5, 1.0, 0.3, float("inf")])
    assert scores[0] == pytest.approx(2.0)
    assert scores[1] == pytest.approx(-0.6)
    assert scores[2] == float("-inf")
    assert scores[3] == float("-inf")

    with pytest.raises(ValueError):
        compute_reducible_error_scores([1.0, 2.0], [1.0])


def test_score_structural_signal_density_prefers_rich_multiturn_reasoning_over_trivial() -> None:
    rich = score_structural_signal_density(
        "Explain binary search",
        "First, check the midpoint because the array is sorted. ```python\ndef bs(a, x):\n    return 0\n```",
        turns=(
            ("Explain binary search", "First, divide the sorted array in half because each step halves the range."),
            ("Show Python code", "```python\ndef bs(a, x):\n    lo, hi = 0, len(a) - 1\n    return lo\n```"),
        ),
    )
    trivial = score_structural_signal_density("Hi", "Ok")
    repetitive = score_structural_signal_density("Repeat", " ".join(["same"] * 40))
    assert rich > trivial
    assert rich > repetitive


def test_filter_examples_offline_preserves_anchors_and_order() -> None:
    anchor_chat = _DummyExample("a1", "natural_chat", "Hola", "¡Hola!")
    anchor_neg = _DummyExample("a2", "hard_negative_no_tool", "TCP?", "TCP garantiza entrega ordenada.")
    weak = _DummyExample("c1", "smoltalk", "Hi", "Ok")
    strong_1 = _DummyExample(
        "c2",
        "tulu3",
        "Write fib",
        "First, use an iterative loop because recursion recomputes values:\n```python\ndef fib(n): return n\n```",
    )
    strong_2 = _DummyExample(
        "c3",
        "code",
        "Explain SQL join",
        "Because relational tables normalize keys, an INNER JOIN matches rows step 1 and step 2 cleanly.",
    )

    kept, stats = filter_examples_offline([anchor_chat, weak, strong_1, anchor_neg, strong_2], keep_ratio=0.67)
    kept_ids = [ex.example_id for ex in kept]
    assert "a1" in kept_ids and "a2" in kept_ids
    assert "c2" in kept_ids and "c3" in kept_ids
    assert "c1" not in kept_ids
    assert kept_ids.index("c2") < kept_ids.index("c3")
    assert stats["protected_count"] == 2
    assert stats["dropped_count"] == 1

    with pytest.raises(ValueError):
        filter_examples_offline([anchor_chat], keep_ratio=0.0)


def test_dapo_group_has_signal_detects_zero_variance() -> None:
    assert dapo_group_has_signal([1.0, 1.0, 1.0, 1.0]) is False
    assert dapo_group_has_signal([1.0]) is False
    assert dapo_group_has_signal([1.2, -0.8, 1.2, -0.8]) is True


def test_gspo_policy_loss_computes_sequence_ratio_gradients_and_zero_kl_when_ref_matches() -> None:
    log_old = torch.tensor([[-1.0, -1.0, -1.0, -1.0], [-2.0, -2.0, -2.0, -2.0]])
    log_ref = log_old.clone()
    log_new = log_old.clone().detach().requires_grad_(True)
    adv = torch.tensor([1.0, -1.0])
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]])

    loss, metrics = gspo_policy_loss(log_new, log_old, log_ref, adv, mask, clip_eps=0.2, kl_beta=0.04)
    assert torch.isfinite(loss)
    assert metrics["kl_mean"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["ratio_mean"] == pytest.approx(1.0, abs=1e-6)
    loss.backward()
    assert log_new.grad is not None
    # Masked-out padding positions must receive zero gradient
    assert float(log_new.grad[0, 2].item()) == pytest.approx(0.0)
    assert float(log_new.grad[1, 3].item()) == pytest.approx(0.0)

    # defer_metrics=True returns tensor metrics without host sync
    loss_def, metrics_def = gspo_policy_loss(
        log_old.clone().detach().requires_grad_(True),
        log_old,
        log_ref,
        adv,
        mask,
        defer_metrics=True,
    )
    assert isinstance(metrics_def["loss"], torch.Tensor)
    assert float(loss_def.item()) == pytest.approx(float(loss.item()), abs=1e-5)
