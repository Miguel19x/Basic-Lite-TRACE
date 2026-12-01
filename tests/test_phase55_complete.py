# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""Tests unitarios deterministas para Fase 5.5 (streaming CLI, run_chat_gate y DPO/SFT híbrido)."""

from __future__ import annotations

import pytest
import torch

from scripts.run_chat_gate import build_arg_parser as build_chat_gate_parser
from scripts.run_external_eval import build_arg_parser as build_ext_eval_parser
from scripts.run_external_eval import build_lm_eval_command
from scripts.trace_agent import _StreamingBackendProxy
from scripts.train_phase55_complete import (
    apply_exact_lora_weight_soup,
    build_multiturn_sft_loss_mask,
    compute_dpo_loss,
    interleave_rlvr_pools,
    normalize_ultrafeedback_pref_row,
    resolve_stage_config,
    score_epistemic_rlvr_completion,
    snapshot_lora_state,
    split_hybrid_train_val,
    temporary_lora_weights,
)
from scripts.train_phase55_complete import (
    build_arg_parser as build_phase55_parser,
)
from trace.eval.bench_4domains import GenerationResult
from trace.reasoning.hybrid_dataset import (
    HybridChatExample,
    build_hard_negative_tool_examples,
    build_hybrid_complete_dataset,
    build_natural_chat_seed_examples,
    is_clean_assistant_response,
    normalize_aya_spanish_row,
    normalize_gsm8k_row,
    normalize_hf_messages_row,
    normalize_openthoughts_row,
    verify_no_hybrid_bench4b_leakage,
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


def test_is_clean_assistant_response_filters_slop_truncation_and_loops() -> None:
    assert is_clean_assistant_response("Aquí tienes el código:\n```python\nprint(42)\n```")
    assert is_clean_assistant_response("| Col A | Col B |\n|--------------------|--------------------|\n| 1 | 2 |")
    assert is_clean_assistant_response("// ////////////////////\nmask = 0b0000000000000000_1111111111111111")
    assert is_clean_assistant_response("Usa ``` para delimitar bloques de código en Markdown.")
    assert not is_clean_assistant_response("")
    assert not is_clean_assistant_response("```python\ndef broken():\n    return 1")
    assert not is_clean_assistant_response("As an AI language model, I cannot do that.")
    assert not is_clean_assistant_response("Como modelo de lenguaje de IA no puedo ayudarte.")
    assert not is_clean_assistant_response("error " + "z" * 24)
    assert not is_clean_assistant_response(" ".join(["the quick brown fox jumps"] * 7))
    assert not is_clean_assistant_response("<think>" + " ".join(["looping step one two three"] * 4) + "</think>\n42")
    assert (
        normalize_openthoughts_row(
            {
                "problem": "Solve x+1=2",
                "deepseek_reasoning": " ".join(["stuck repeating five word loop"] * 9),
                "deepseek_solution": "1",
            },
            example_id="ot_loop",
        )
        is None
    )


def test_build_hybrid_dataset_near_deduplicates_hf_prompts() -> None:
    base_prompt = (
        "01 explain step by step how TCP three way handshake establishes a reliable connection "
        "between a client and a server in computer networks today."
    )
    near_dup_prompt = (
        "99 explain step by step how TCP three way handshake establishes a reliable connection "
        "between a client and a server in computer networks today."
    )
    distinct_prompt = "Write a Python generator that yields Fibonacci numbers up to N."
    pool = [
        HybridChatExample("h1", "tulu3", "no_think", "en", "sys", base_prompt, "<think>\n</think>\nSYN, SYN-ACK, ACK."),
        HybridChatExample(
            "h2", "smoltalk", "no_think", "en", "sys", near_dup_prompt, "<think>\n</think>\nSYN, SYN-ACK, ACK!"
        ),
        HybridChatExample("h3", "code", "no_think", "en", "sys", distinct_prompt, "<think>\n</think>\ndef fib(): pass"),
    ]
    ds = build_hybrid_complete_dataset(pool, [], target_chat_ratio=1.0, seed=7)
    ids = {ex.example_id for ex in ds}
    assert "h1" in ids
    assert "h2" not in ids
    assert "h3" in ids


def test_normalize_gsm8k_row_strips_calc_tags_and_formats_answer() -> None:
    parsed = normalize_gsm8k_row(
        {
            "question": "A shop sells 15 boxes of 80 pencils each. How many pencils?",
            "answer": "15 * 80 = <<15*80=1200>>1200 pencils.\n#### $1,200",
        }
    )
    assert parsed is not None
    q, num, target = parsed
    assert "15 boxes" in q
    assert num == "1200"
    assert "<<" not in target and ">>" not in target
    assert "<think>\n15 * 80 = 1200 pencils.\n</think>\n<answer>1200</answer>" == target
    assert score_epistemic_rlvr_completion("<think>ok</think>\n<answer>$1,200</answer>", "1200") > 1.0
    assert score_epistemic_rlvr_completion("<think>ok</think>\n<answer>1200.0</answer>", "1200") > 1.0
    assert normalize_gsm8k_row({"question": "x", "answer": "no marker"}) is None
    assert normalize_gsm8k_row({"question": None, "answer": "1+1\n#### 2"}) is None
    assert normalize_gsm8k_row({"question": "x", "answer": "steps\n#### approx five"}) is None


def test_ultrafeedback_judge_score_filter_and_exact_lora_weight_soup() -> None:
    base_row = {
        "prompt": "What is HTTP 404?",
        "chosen": [{"role": "assistant", "content": "HTTP 404 means the requested resource was not found."}],
        "rejected": [{"role": "assistant", "content": "HTTP 404 means server crash."}],
    }
    assert normalize_ultrafeedback_pref_row({**base_row, "score_chosen": 7.5, "score_rejected": 2.0}) is None
    assert normalize_ultrafeedback_pref_row({**base_row, "score_chosen": 9.0, "score_rejected": 8.0}) is None
    assert normalize_ultrafeedback_pref_row({**base_row, "score_chosen": float("nan"), "score_rejected": 2.0}) is None
    assert (
        normalize_ultrafeedback_pref_row(
            {
                **base_row,
                "chosen": [{"role": "assistant", "content": "As an AI language model, HTTP 404 means not found."}],
                "score_chosen": 9.5,
                "score_rejected": 2.0,
            }
        )
        is None
    )
    assert normalize_ultrafeedback_pref_row({**base_row, "score_chosen": 9.0, "score_rejected": 6.0}) is not None

    class _FakeLoRALayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_layer = torch.nn.Linear(2, 2, bias=False)
            self.base_layer.weight.requires_grad_(False)
            self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2, bias=False)})
            self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2, bias=False)})
            self.active_adapter = "default"
            self.scaling = {"default": 2.0}
            self.merged = False
            self.fan_in_fan_out = False

    mod = _FakeLoRALayer()
    with torch.no_grad():
        mod.base_layer.weight.copy_(torch.eye(2))
        mod.lora_A["default"].weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        mod.lora_B["default"].weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    sft_snap = snapshot_lora_state(mod)
    a_sft = mod.lora_A["default"].weight.detach().clone()
    b_sft = mod.lora_B["default"].weight.detach().clone()

    with torch.no_grad():
        mod.lora_A["default"].weight.copy_(torch.tensor([[2.0, 1.0], [0.0, 3.0]]))
        mod.lora_B["default"].weight.copy_(torch.tensor([[0.0, 1.0], [2.0, 1.0]]))
    a_post = mod.lora_A["default"].weight.detach().clone()
    b_post = mod.lora_B["default"].weight.detach().clone()

    with temporary_lora_weights(mod, sft_snap):
        assert torch.allclose(mod.lora_A["default"].weight, a_sft)
    assert torch.allclose(mod.lora_A["default"].weight, a_post)

    expected_w = torch.eye(2) + 2.0 * (0.70 * (b_post @ a_post) + 0.30 * (b_sft @ a_sft))
    assert apply_exact_lora_weight_soup(mod, sft_snap, alpha=0.30) is True
    assert torch.allclose(mod.base_layer.weight, expected_w, atol=1e-5)
    assert torch.allclose(mod.lora_B["default"].weight, torch.zeros_like(b_post))
    assert apply_exact_lora_weight_soup(mod, sft_snap, alpha=0.0) is False
    with pytest.raises(ValueError):
        apply_exact_lora_weight_soup(mod, sft_snap, alpha=1.5)

    interleaved = interleave_rlvr_pools(
        [("g1", "1", "r1"), ("g2", "2", "r2")],
        [("t1", "3", "r3"), ("t2", "4", "r4")],
        seed=42,
    )
    assert [is_tir for _, _, _, is_tir in interleaved] == [False, True, False, True]

    args = build_phase55_parser().parse_args([])
    assert args.lora_r == 32
    assert args.lora_alpha == 64
    assert args.soup_alpha == 0.30
    assert args.min_dpo_chosen_score == 8.0
    assert args.min_dpo_margin == 2.0
    assert args.rlvr_gsm8k_samples == 128
    assert args.rlvr_max_new_tokens == 320
    assert args.on_policy_dpo_max_steps == 24


def test_stage_5a_5b_configs_hard_negatives_and_plain_direct_chat() -> None:
    parser = build_phase55_parser()
    cfg_leg = resolve_stage_config(parser.parse_args([]))
    assert cfg_leg["stage"] == "legacy"
    assert cfg_leg["plain_direct_chat"] is False
    assert cfg_leg["soup_alpha"] == 0.30

    cfg_5a = resolve_stage_config(parser.parse_args(["--stage", "5a"]))
    assert cfg_5a["stage"] == "5a"
    assert cfg_5a["plain_direct_chat"] is True
    assert cfg_5a["include_serene_tir"] is False
    assert cfg_5a["aya_es_samples"] == 0
    assert cfg_5a["dpo_steps"] == 0
    assert cfg_5a["rlvr_steps"] == 0
    assert cfg_5a["soup_alpha"] == 0.0
    assert cfg_5a["lora_r"] <= 16

    cfg_5b = resolve_stage_config(parser.parse_args(["--stage", "5b"]))
    assert cfg_5b["stage"] == "5b"
    assert cfg_5b["plain_direct_chat"] is True
    assert cfg_5b["add_hard_negatives"] is True
    assert cfg_5b["tir_target_ratio"] == pytest.approx(0.18)
    assert cfg_5b["soup_alpha"] == 0.0
    assert cfg_5b["rho_keep_ratio"] == pytest.approx(0.75)
    assert cfg_5b["rl_algo"] == "gspo"

    hard_negs = build_hard_negative_tool_examples()
    assert len(hard_negs) >= 12
    assert {ex.language for ex in hard_negs} == {"en", "es"}
    assert all("<tool_call>" not in ex.assistant_target for ex in hard_negs)
    assert all("<think>" not in ex.assistant_target for ex in hard_negs)
    assert verify_no_hybrid_bench4b_leakage(hard_negs) is True

    seeds_plain = build_natural_chat_seed_examples(plain_direct_chat=True)
    ds_5a = build_hybrid_complete_dataset(seeds_plain, [], plain_direct_chat=True, include_serene_tir=False, seed=42)
    assert len(ds_5a) == len(seeds_plain)
    assert all("<think>" not in ex.assistant_target for ex in ds_5a)
