# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""Tests unitarios deterministas para Fase 5.5 (streaming CLI, run_chat_gate y DPO/SFT híbrido)."""

from __future__ import annotations

import torch

from scripts.run_chat_gate import build_arg_parser as build_chat_gate_parser
from scripts.trace_agent import _StreamingBackendProxy
from scripts.train_phase55_complete import (
    build_arg_parser as build_phase55_parser,
)
from scripts.train_phase55_complete import (
    compute_dpo_loss,
    normalize_ultrafeedback_pref_row,
    split_hybrid_train_val,
)
from trace.eval.bench_4domains import GenerationResult
from trace.reasoning.hybrid_dataset import build_natural_chat_seed_examples


def test_streaming_backend_proxy_emits_token_chunks_to_stdout(capsys) -> None:
    class _StreamableFake:
        def generate(self, prompt: str, *, max_new_tokens: int, json_constrained: bool = False, on_token=None):
            for piece in ("Hola", " ", "mundo"):
                if on_token is not None:
                    on_token(piece)
            return GenerationResult(text="Hola mundo", tokens_generated=3)

    proxy = _StreamingBackendProxy(_StreamableFake(), stream=True)
    res = proxy.generate("Hi", max_new_tokens=16)
    captured = capsys.readouterr()
    assert res.text == "Hola mundo"
    assert captured.out == "Hola mundo\n"


def test_run_chat_gate_cli_parser_accepts_model_and_json_out() -> None:
    args = build_chat_gate_parser().parse_args([
        "--model",
        "m.bin",
        "--tokenizer",
        "t.bin",
        "--json-out",
        "out.json",
    ])
    assert args.model == "m.bin"
    assert args.tokenizer == "t.bin"
    assert args.json_out == "out.json"


def test_normalize_ultrafeedback_pref_row_extracts_no_think_pairs() -> None:
    row = {
        "prompt": "Explain TCP in one sentence.",
        "chosen": [
            {"role": "user", "content": "Explain TCP in one sentence."},
            {"role": "assistant", "content": "TCP is a reliable, ordered transport protocol."},
        ],
        "rejected": [
            {"role": "user", "content": "Explain TCP in one sentence."},
            {"role": "assistant", "content": "TCP TCP TCP."},
        ],
    }
    parsed = normalize_ultrafeedback_pref_row(row)
    assert parsed is not None
    prompt, chosen, rejected = parsed
    assert prompt == "Explain TCP in one sentence."
    assert chosen.startswith("<think>\n</think>\n")
    assert rejected.startswith("<think>\n</think>\n")
    assert chosen != rejected


def test_compute_dpo_loss_prefers_higher_chosen_margin() -> None:
    pol_c = torch.tensor([-1.0], requires_grad=True)
    pol_r = torch.tensor([-5.0], requires_grad=True)
    ref_c = torch.tensor([-2.0])
    ref_r = torch.tensor([-2.0])
    loss, metrics = compute_dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1)
    assert float(loss.item()) < 0.7
    assert metrics["reward_margin"] > 0.0
    assert metrics["pref_acc"] == 1.0
    loss.backward()
    assert pol_c.grad is not None and pol_r.grad is not None


def test_phase55_cli_defaults_and_split_hybrid_train_val() -> None:
    args = build_phase55_parser().parse_args([])
    assert args.tulu_samples == 4000
    assert args.smoltalk_samples == 4000
    assert args.code_samples == 3000
    assert args.dpo_steps == 240
    seeds = build_natural_chat_seed_examples()
    tr, va = split_hybrid_train_val(seeds, val_ratio=0.2, min_val=4, max_val=8)
    assert 4 <= len(va) <= 8
    assert len(tr) + len(va) == len(seeds)
