# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""Tests unitarios deterministas para Fase 5.5 (streaming CLI, run_chat_gate y DPO/SFT híbrido)."""

from __future__ import annotations

import torch

from scripts.run_chat_gate import build_arg_parser as build_chat_gate_parser
from scripts.run_external_eval import build_arg_parser as build_ext_eval_parser
from scripts.run_external_eval import build_lm_eval_command
from scripts.trace_agent import _StreamingBackendProxy
from scripts.train_phase55_complete import (
    build_arg_parser as build_phase55_parser,
)
from scripts.train_phase55_complete import (
    build_multiturn_sft_loss_mask,
    compute_dpo_loss,
    normalize_ultrafeedback_pref_row,
    score_epistemic_rlvr_completion,
    split_hybrid_train_val,
)
from trace.eval.bench_4domains import GenerationResult
from trace.reasoning.hybrid_dataset import (
    build_natural_chat_seed_examples,
    normalize_aya_spanish_row,
    normalize_hf_messages_row,
    normalize_openthoughts_row,
)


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


def test_normalize_hf_messages_row_preserves_multiturn_conversations() -> None:
    row = {
        "messages": [
            {"role": "user", "content": "Write a square function."},
            {"role": "assistant", "content": "def sq(x): return x * x"},
            {"role": "user", "content": "Now add type hints."},
            {"role": "assistant", "content": "def sq(x: int) -> int: return x * x"},
        ]
    }
    ex = normalize_hf_messages_row(row, example_id="mt_0", source="Code-Feedback")
    assert ex is not None
    assert len(ex.effective_turns()) == 2
    assert ex.effective_turns()[0][0] == "Write a square function."
    assert ex.effective_turns()[1][0] == "Now add type hints."


def test_build_multiturn_sft_loss_mask_masks_all_user_turns_and_trains_all_assistant_turns() -> None:
    class _ByteTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(text.encode("utf-8"))

    tok = _ByteTokenizer()
    turns = (("USER_ONE", "ANS_ONE"), ("USER_TWO", "ANS_TWO"))
    ids, first_p_len, mask = build_multiturn_sft_loss_mask(tok, "SYS", turns, max_seq_len=512, stop_id=255)
    assert len(ids) == len(mask)
    assert first_p_len > 0
    assert all(m == 0 for m in mask[:first_p_len])
    decoded_active = bytes(tid for tid, m in zip(ids, mask, strict=True) if m == 1 and tid < 255).decode("utf-8")
    assert "ANS_ONE" in decoded_active
    assert "ANS_TWO" in decoded_active
    assert "USER_ONE" not in decoded_active
    assert "USER_TWO" not in decoded_active


def test_normalize_openthoughts_and_aya_spanish_rows() -> None:
    ot = normalize_openthoughts_row(
        {
            "problem": "Find 12 * 13.",
            "deepseek_reasoning": "12 * 10 = 120 and 12 * 3 = 36, sum is 156.",
            "deepseek_solution": "156",
        },
        example_id="ot_1",
    )
    assert ot is not None
    assert ot.mode == "think"
    assert "<think>\n12 * 10 = 120" in ot.assistant_target

    aya_es = normalize_aya_spanish_row(
        {"language": "Spanish", "inputs": "¿Qué es la fotosíntesis?", "targets": "Es el proceso de las plantas."},
        example_id="aya_1",
    )
    assert aya_es is not None
    assert aya_es.language == "es"
    assert aya_es.mode == "no_think"
    assert normalize_aya_spanish_row({"language": "French", "inputs": "Bonjour", "targets": "Salut"}, example_id="a2") is None
    assert normalize_aya_spanish_row({"language": "Spanish", "inputs": None, "targets": "ok"}, example_id="a3") is None
    assert normalize_openthoughts_row({"problem": "x", "deepseek_reasoning": None, "deepseek_solution": "1"}, example_id="ot2") is None


def test_score_epistemic_rlvr_completion_and_external_eval_cli() -> None:
    good = score_epistemic_rlvr_completion("<think>ok</think>\n<answer>42</answer>", "42")
    bad = score_epistemic_rlvr_completion("<think>guess</think>\n<answer>99</answer>", "42")
    assert good > 1.0 > 0.0 > bad

    args = build_ext_eval_parser().parse_args(["--model-dir", "/tmp/m", "--out-json", "/tmp/out.json", "--limit", "50"])
    cmd = build_lm_eval_command(args)
    assert "pretrained=/tmp/m,dtype=bfloat16" in cmd
    assert "--apply_chat_template" in cmd
    assert "50" in cmd
