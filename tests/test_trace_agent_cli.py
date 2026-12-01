# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""Tests unitarios deterministas para la CLI interactiva local (`scripts/trace_agent.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.run_bench_4b import NativeTraceLMBackend
from scripts.trace_agent import (
    build_agent_runtime,
    build_arg_parser,
    extract_answer_text,
    format_agent_reply,
    format_conversation_prompt,
    format_history_assistant_turn,
    run_single_prompt,
)
from trace.eval.agent_loop import AgentLoopResult, ToolTraceEntry
from trace.eval.bench_4domains import GenerationResult


def test_extract_answer_text_prefers_answer_tag() -> None:
    raw = '<think>Check calc.</think>\n<tool_call>{"tool":"none","args":{}}</tool_call>\n<answer>42</answer>'
    assert extract_answer_text(raw) == "42"


def test_extract_answer_text_strips_internal_tags_when_unclosed() -> None:
    raw = '<think>Reasoning</think>\n<tool_call>{"tool":"none","args":{}}</tool_call>\nPlain fallback 99'
    assert extract_answer_text(raw) == "Plain fallback 99"
    assert extract_answer_text("<think>\n</think\nRiemann") == "Riemann"


def test_format_agent_reply_hides_think_and_tools_by_default() -> None:
    res = AgentLoopResult(
        final_text="<think>Hidden thought.</think>\n<answer>156</answer>",
        turns_used=2,
        tool_trace=[
            ToolTraceEntry(
                turn=1,
                tool="calc",
                args={"expr": "12*13"},
                result={"ok": True, "result": 156},
                compacted_response='{"ok":true,"result":156}',
            )
        ],
        transcript="<think>Hidden thought.</think>\n<answer>156</answer>",
        selected_skill="skill_math_explain",
    )
    assert format_agent_reply(res) == "156"
    verbose = format_agent_reply(res, show_think=True, show_tools=True)
    assert "[skill] skill_math_explain" in verbose
    assert "[tool turn=1] calc" in verbose
    assert "[think]" in verbose
    assert "156" in verbose


def test_build_agent_runtime_defaults_to_safe_readonly_offline(tmp_path: Path) -> None:
    args = build_arg_parser().parse_args(["--workspace", str(tmp_path)])
    registry, l3_store, skill_router = build_agent_runtime(args)
    try:
        assert registry.allow_web is False
        assert "web_search" not in registry.available_tools()
        assert registry.sandbox is not None
        assert registry.sandbox.policy.allow_write is False
        assert registry.sandbox.policy.allowed_commands == frozenset()
        assert skill_router is None
    finally:
        l3_store.close()


def test_run_single_prompt_executes_calc_end_to_end(tmp_path: Path) -> None:
    args = build_arg_parser().parse_args(["--workspace", str(tmp_path), "--no-skills"])
    registry, l3_store, skill_router = build_agent_runtime(args)
    responses = [
        GenerationResult(
            text='<think>Use calc.</think>\n<tool_call>{"tool":"calc","args":{"expr":"12*13"}}</tool_call>',
            tokens_generated=12,
            response_confidence=0.92,
        ),
        GenerationResult(
            text="<think>Got 156.</think>\n<answer>156</answer>",
            tokens_generated=8,
            response_confidence=0.99,
        ),
    ]

    class _FakeBackend:
        def generate(self, prompt: str, *, max_new_tokens: int, json_constrained: bool = False) -> GenerationResult:
            return responses.pop(0)

    try:
        reply = run_single_prompt(
            "What is 12 * 13?",
            _FakeBackend(),
            registry,
            skill_router=skill_router,
            show_tools=True,
        )
        assert "[tool turn=1] calc" in reply
        assert reply.endswith("156")
    finally:
        l3_store.close()


def test_format_conversation_prompt_includes_recent_turns() -> None:
    assert format_conversation_prompt([], "Hi") == "Hi"
    prompt = format_conversation_prompt([("Q1", "A1"), ("Q2", "A2")], "Q3", max_history_turns=1)
    assert "Q1" not in prompt
    assert "User: Q2" in prompt
    assert "Assistant: A2" in prompt
    assert "Q3" in prompt


def test_repetition_penalty_penalizes_only_seen_tokens() -> None:
    logits = np.array([2.0, -2.0, 5.0], dtype=np.float32)
    NativeTraceLMBackend._apply_repetition_penalty(logits, [0, 1], 1.25)
    assert float(logits[0]) == pytest.approx(2.0 / 1.25)
    assert float(logits[1]) == pytest.approx(-2.0 * 1.25)
    assert float(logits[2]) == pytest.approx(5.0)


def test_has_token_loop_detects_repeating_ngrams() -> None:
    assert NativeTraceLMBackend._has_token_loop([1, 2, 3, 4, 5, 6, 7, 8, 9]) is False
    assert NativeTraceLMBackend._has_token_loop([99, 10, 20, 30, 10, 20, 30, 10, 20, 30]) is True


def test_format_history_assistant_turn_and_native_multiturn_c_tokenizer() -> None:
    assert format_history_assistant_turn("Hola", system_mode="hybrid") == "<think>\n</think>\nHola"
    assert format_history_assistant_turn("<think>\n</think>\nHola", system_mode="hybrid") == "<think>\n</think>\nHola"
    assert format_history_assistant_turn("Hola", system_mode="phase5") == "Hola"
    assert build_arg_parser().parse_args([]).rep_penalty == pytest.approx(1.0)

    import ctypes

    lib_path = Path("libtrace_tokenizer.so").resolve()
    tok_candidates = [
        Path("checkpoints/bitnet_2b_phase55_v4_tok.bin"),
        Path("checkpoints/bitnet_2b_phase5_v3_tok.bin"),
        Path("checkpoints/bitnet_2b_tok_v2.bin"),
    ]
    tok_path = next((p for p in tok_candidates if p.exists()), None)
    if not lib_path.exists() or tok_path is None:
        return

    lib = ctypes.CDLL(str(lib_path))
    lib.trace_tokenizer_sizeof.restype = ctypes.c_size_t
    lib.trace_tokenizer_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.trace_tokenizer_load.restype = ctypes.c_int
    lib.trace_tokenizer_free.argtypes = [ctypes.c_void_p]
    lib.trace_tokenizer_format_chat_llama3.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    lib.trace_tokenizer_format_chat_llama3.restype = ctypes.c_int
    lib.trace_tokenizer_format_chat_llama3_messages.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    lib.trace_tokenizer_format_chat_llama3_messages.restype = ctypes.c_int

    buf = ctypes.create_string_buffer(int(lib.trace_tokenizer_sizeof()))
    assert lib.trace_tokenizer_load(buf, str(tok_path).encode("utf-8")) == 0
    try:
        out_single = (ctypes.c_int32 * 512)()
        out_multi_1 = (ctypes.c_int32 * 512)()
        out_multi_2 = (ctypes.c_int32 * 512)()
        n1 = lib.trace_tokenizer_format_chat_llama3(buf, b"SYS", b"Hola", 1, out_single, 512)
        roles1 = (ctypes.c_char_p * 2)(b"system", b"user")
        cont1 = (ctypes.c_char_p * 2)(b"SYS", b"Hola")
        n1m = lib.trace_tokenizer_format_chat_llama3_messages(buf, roles1, cont1, 2, 1, out_multi_1, 512)
        assert n1 == n1m
        assert [out_single[i] for i in range(n1)] == [out_multi_1[i] for i in range(n1m)]

        roles2 = (ctypes.c_char_p * 4)(b"system", b"user", b"assistant", b"user")
        cont2 = (ctypes.c_char_p * 4)(
            b"SYS",
            b"Hola <|eot_id|>",
            b'<think>\n</think>\n<tool_response>{"ok":true}</tool_response> Hola!',
            b"Todo bien?",
        )
        n2m = lib.trace_tokenizer_format_chat_llama3_messages(buf, roles2, cont2, 4, 1, out_multi_2, 512)
        toks2 = [out_multi_2[i] for i in range(n2m)]
        assert n2m > n1m
        assert toks2.count(128006) == 5  # system + user1 + assistant1 + user2 + gen prompt assistant
        assert toks2.count(128009) == 4  # exact eot_id count: <|eot_id|> in content is NOT injected as special token
    finally:
        lib.trace_tokenizer_free(buf)
