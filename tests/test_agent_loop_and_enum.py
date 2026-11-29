# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""Tests TDD para Tool-Enum JSON PDA en C y el bucle agéntico multi-turno (`trace/eval/agent_loop.py`)."""

from __future__ import annotations

import ctypes
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests._helpers import load_trace_tokenizer_lib
from trace.eval.agent_loop import (
    apply_budget_forcing,
    compact_tool_output,
    run_agent_loop,
    truncate_at_tool_call_stop,
)
from trace.eval.bench_4domains import GenerationResult


def _load_grammar_lib() -> ctypes.CDLL:
    lib = load_trace_tokenizer_lib()
    lib.trace_json_grammar_set_tool_enum.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
    ]
    lib.trace_json_grammar_set_tool_enum.restype = ctypes.c_int
    return lib


def _init_enum_grammar(lib: ctypes.CDLL, tools: list[bytes]) -> ctypes.Array[ctypes.c_char]:
    gram_buf = ctypes.create_string_buffer(int(lib.trace_json_grammar_sizeof()))
    lib.trace_json_grammar_init(gram_buf)
    arr = (ctypes.c_char_p * len(tools))(*tools)
    rc = int(lib.trace_json_grammar_set_tool_enum(gram_buf, arr, len(tools)))
    assert rc == 1
    return gram_buf


def _build_enum_trtk_v2(path: Path) -> tuple[int, dict[bytes, int]]:
    pieces: list[bytes] = [bytes([b]) for b in range(256)]
    pieces.extend([
        b"<pad>",
        b"<mask>",
        b"<bos>",
        b"<eos>",
        b"<|start_header_id|>",
        b"<|end_header_id|>",
        b"<|eot_id|>",
    ])
    extras = [
        b'{"tool":"',
        b'calc"',
        b'cube_sum"',
        b'telemetry"',
        b',"args":{"expr":"2+2"}}',
    ]
    token_ids: dict[bytes, int] = {}
    for tok in extras:
        token_ids[tok] = len(pieces)
        pieces.append(tok)

    vocab_size = len(pieces)
    byte_to_id = list(range(256))
    with open(path, "wb") as f:
        f.write(b"TRTK")
        f.write(struct.pack("<2I", 2, vocab_size))
        f.write(struct.pack("<5I", 0, 256, 257, 258, 259))
        f.write(struct.pack("<256I", *byte_to_id))
        f.write(struct.pack("<4I", 260, 261, 262, 0))
        for p in pieces:
            f.write(struct.pack("<H", len(p)))
            f.write(p)
    return vocab_size, token_ids


# ---------------------------------------------------------------------------
# 1. C Tool-Enum JSON PDA tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("invented", "accepted_prefix", "diverging_byte"),
    [
        (b"cube_sum", b"c", b"u"),
        (b"telemetry", b"", b"t"),
    ],
)
def test_tool_enum_rejects_invented_tool_at_diverging_char(
    invented: bytes,
    accepted_prefix: bytes,
    diverging_byte: bytes,
) -> None:
    lib = _load_grammar_lib()
    allowed = [b"calc", b"run_cmd", b"read_file", b"none"]
    gram = _init_enum_grammar(lib, allowed)

    prefix = b'{"tool":"' + accepted_prefix
    assert int(lib.trace_json_grammar_advance_bytes(gram, prefix, len(prefix))) == 1
    assert int(lib.trace_json_grammar_advance_bytes(gram, diverging_byte, 1)) == 0
    # Full invented payload must also fail from fresh state
    fresh = _init_enum_grammar(lib, allowed)
    full = b'{"tool":"' + invented + b'","args":{}}'
    assert int(lib.trace_json_grammar_advance_bytes(fresh, full, len(full))) == 0


@pytest.mark.parametrize("tool_name", [b"calc", b"run_cmd", b"read_file", b"none"])
def test_tool_enum_accepts_every_allowed_tool(tool_name: bytes) -> None:
    lib = _load_grammar_lib()
    allowed = [b"calc", b"run_cmd", b"read_file", b"none"]
    gram = _init_enum_grammar(lib, allowed)

    payload = b'{"tool":"' + tool_name + b'","args":{}}'
    assert int(lib.trace_json_grammar_advance_bytes(gram, payload, len(payload))) == 1
    assert int(lib.trace_json_grammar_is_done(gram)) == 1


def test_tool_enum_rejects_premature_closing_quote_on_prefix() -> None:
    lib = _load_grammar_lib()
    allowed = [b"calc", b"run_cmd", b"read_file", b"none"]
    gram = _init_enum_grammar(lib, allowed)

    partial = b'{"tool":"cal'
    assert int(lib.trace_json_grammar_advance_bytes(gram, partial, len(partial))) == 1
    assert int(lib.trace_json_grammar_advance_bytes(gram, b'"', 1)) == 0
    # Completing with 'c' then '"' succeeds
    assert int(lib.trace_json_grammar_advance_bytes(gram, b'c"', 2)) == 1


def test_tool_enum_allows_arbitrary_json_in_args() -> None:
    lib = _load_grammar_lib()
    allowed = [b"calc", b"run_cmd", b"read_file", b"none"]
    gram = _init_enum_grammar(lib, allowed)

    payload = (
        b'{"tool": "run_cmd", "args": {'
        b'"argv": ["python3", "app.py"], '
        b'"nested": {"tool": "arbitrary_nested_value", "n": -3.14, "ok": true, "x": null}'
        b"}}"
    )
    assert int(lib.trace_json_grammar_advance_bytes(gram, payload, len(payload))) == 1
    assert int(lib.trace_json_grammar_is_done(gram)) == 1


def test_tool_enum_masks_invalid_tool_logits_in_trtk_v2(tmp_path: Path) -> None:
    tok_path = tmp_path / "tok_enum_v2.bin"
    vocab_size, tids = _build_enum_trtk_v2(tok_path)

    lib = _load_grammar_lib()
    tok_buf = ctypes.create_string_buffer(int(lib.trace_tokenizer_sizeof()))
    assert int(lib.trace_tokenizer_load(tok_buf, str(tok_path).encode("utf-8"))) == 0
    gram = _init_enum_grammar(lib, [b"calc", b"run_cmd", b"read_file", b"none"])
    try:
        assert int(lib.trace_json_grammar_accept_token(gram, tok_buf, tids[b'{"tool":"'])) == 1
        logits = np.zeros(vocab_size, dtype=np.float32)
        ptr = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        allowed_count = int(lib.trace_json_grammar_mask_logits(gram, tok_buf, ptr))
        assert allowed_count > 0
        assert np.isfinite(logits[tids[b'calc"']])
        assert not np.isfinite(logits[tids[b'cube_sum"']])
        assert not np.isfinite(logits[tids[b'telemetry"']])
    finally:
        lib.trace_tokenizer_free(tok_buf)


# ---------------------------------------------------------------------------
# 2. Multi-Turn Agent Loop tests
# ---------------------------------------------------------------------------


def test_compact_tool_output_preserves_short_json() -> None:
    payload = {"ok": True, "stdout": "3025\n", "returncode": 0}
    compacted = compact_tool_output(payload, max_chars=800)
    assert json.loads(compacted) == payload


def test_compact_tool_output_truncates_long_stdout() -> None:
    long_stdout = "HEAD_MARKER_" + ("x" * 2000) + "_TAIL_MARKER"
    payload = {"ok": True, "stdout": long_stdout, "returncode": 0}
    compacted = compact_tool_output(payload, max_chars=300)
    assert len(compacted) <= 300
    parsed = json.loads(compacted)
    assert "HEAD_MARKER_" in parsed["stdout"]
    assert "_TAIL_MARKER" in parsed["stdout"]
    assert "...[truncated " in parsed["stdout"]


def test_truncate_at_tool_call_stop_strips_post_tool_text() -> None:
    raw = (
        '<think>Run script.</think>\n'
        '<tool_call>{"tool":"run_cmd","args":{"argv":["python3","a.py"]}}</tool_call>\n'
        "<answer>HALLUCINATED_999</answer>"
    )
    truncated = truncate_at_tool_call_stop(raw)
    assert truncated.endswith("</tool_call>")
    assert "HALLUCINATED_999" not in truncated


def test_budget_forcing_appends_think_close_on_unclosed_block() -> None:
    raw = "<think>Step 1: analyzing the equation without finishing"
    forced_text, triggered = apply_budget_forcing(
        raw,
        tokens_generated=192,
        turn_budget=256,
        reserve_tokens=64,
    )
    assert triggered is True
    assert forced_text.endswith("\n</think>\n")


class _ScriptedBackend:
    """Deterministic test double implementing ModelBackend protocol."""

    def __init__(self, responses: list[GenerationResult]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []
        self.budgets: list[int] = []

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        json_constrained: bool = False,
    ) -> GenerationResult:
        self.prompts.append(prompt)
        self.budgets.append(max_new_tokens)
        assert self._responses, "ScriptedBackend ran out of scripted responses"
        return self._responses.pop(0)


class _ScriptedRegistry:
    """Deterministic in-memory tool registry for multi-turn recovery tests."""

    def __init__(self, handlers: dict[str, Any]) -> None:
        self._handlers = handlers
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def dispatch(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((tool_name, args))
        return self._handlers[tool_name](args)


def test_agent_loop_budget_forcing_recovers_valid_answer() -> None:
    backend = _ScriptedBackend([
        GenerationResult(
            text="<think>Computing 17 * 19 step by step, still thinking",
            tokens_generated=192,
        ),
        GenerationResult(
            text="<answer>323</answer>",
            tokens_generated=6,
        ),
    ])
    registry = _ScriptedRegistry({})

    res = run_agent_loop(
        "What is 17 * 19?",
        backend,
        registry,
        max_turns=4,
        max_new_tokens_per_turn=256,
        reserve_answer_tokens=64,
    )
    assert res.budget_forced_count == 1
    assert res.turns_used == 1
    assert "<answer>323</answer>" in res.final_text
    assert "</think>" in res.final_text
    assert res.tokens_used == 198
    assert backend.budgets == [192, 64]


def test_agent_loop_multiturn_error_edit_pass_recovery() -> None:
    state = {"fixed": False}

    def _run_cmd(args: dict[str, Any]) -> dict[str, Any]:
        if not state["fixed"]:
            return {"ok": False, "returncode": 1, "stdout": "", "stderr": "AssertionError: expected 42"}
        return {"ok": True, "returncode": 0, "stdout": "42\n", "stderr": ""}

    def _edit_file(args: dict[str, Any]) -> dict[str, Any]:
        state["fixed"] = True
        return {"ok": True, "path": args["path"], "bytes_written": 18}

    backend = _ScriptedBackend([
        GenerationResult(
            text=(
                '<think>Run the script first.</think>\n'
                '<tool_call>{"tool":"run_cmd","args":{"argv":["python3","buggy.py"]}}</tool_call>\n'
                "<answer>WRONG_HALLUCINATED</answer>"
            ),
            tokens_generated=24,
        ),
        GenerationResult(
            text=(
                '<think>It failed with AssertionError, fix buggy.py.</think>\n'
                '<tool_call>{"tool":"edit_file","args":{"path":"buggy.py","content":"print(42)\\n"}}</tool_call>'
            ),
            tokens_generated=28,
        ),
        GenerationResult(
            text=(
                '<think>Re-run to verify fix.</think>\n'
                '<tool_call>{"tool":"run_cmd","args":{"argv":["python3","buggy.py"]}}</tool_call>'
            ),
            tokens_generated=20,
        ),
        GenerationResult(
            text="<think>Tests pass and printed 42.</think>\n<answer>42</answer>",
            tokens_generated=14,
        ),
    ])
    registry = _ScriptedRegistry({"run_cmd": _run_cmd, "edit_file": _edit_file})

    res = run_agent_loop(
        "Fix buggy.py and report its output.",
        backend,
        registry,
        max_turns=4,
        max_new_tokens_per_turn=256,
        reserve_answer_tokens=64,
    )
    assert res.turns_used == 4
    assert [entry.tool for entry in res.tool_trace] == ["run_cmd", "edit_file", "run_cmd"]
    assert res.tool_trace[0].result["returncode"] == 1
    assert res.tool_trace[2].result["returncode"] == 0
    assert "<answer>42</answer>" in res.final_text
    assert "WRONG_HALLUCINATED" not in res.transcript
    assert res.tokens_used == 86


def test_agent_loop_stops_early_on_none_tool() -> None:
    backend = _ScriptedBackend([
        GenerationResult(
            text=(
                '<think>Direct factual answer.</think>\n'
                '<tool_call>{"tool":"none","args":{}}</tool_call>\n'
                "<answer>DELTA-7492</answer>"
            ),
            tokens_generated=18,
        ),
    ])
    registry = _ScriptedRegistry({})

    res = run_agent_loop(
        "What is the code?",
        backend,
        registry,
        max_turns=4,
    )
    assert res.turns_used == 1
    assert res.tool_trace == []
    assert "<answer>DELTA-7492</answer>" in res.final_text
    assert res.budget_forced_count == 0


def test_agent_loop_propagates_final_response_confidence() -> None:
    backend = _ScriptedBackend([
        GenerationResult(
            text='<think>Need calc.</think>\n<tool_call>{"tool":"calc","args":{"expr":"6*7"}}</tool_call>',
            tokens_generated=12,
            response_confidence=0.61,
            token_confidences=[0.6, 0.62],
            token_correctness=[1, 1],
        ),
        GenerationResult(
            text="<think>Done.</think>\n<answer>42</answer>",
            tokens_generated=8,
            response_confidence=0.93,
            token_confidences=[0.91, 0.95],
            token_correctness=[1, 1],
        ),
    ])
    registry = _ScriptedRegistry({"calc": lambda _args: {"ok": True, "result": 42}})

    res = run_agent_loop("Compute 6*7.", backend, registry, max_turns=4)
    assert res.response_confidence == pytest.approx(0.93)
    assert res.token_confidences == [0.6, 0.62, 0.91, 0.95]
    assert res.token_correctness == [1, 1, 1, 1]


def test_evaluate_4domains_agent_loop_preserves_response_confidence() -> None:
    from trace.eval.bench_4domains import BenchmarkTask, evaluate_4domains

    task = BenchmarkTask(
        task_id="t_conf_1",
        domain="math_logic",
        subtask="arith",
        language="en",
        prompt="Compute 6*7.",
        expected_answer="42",
        hint_tool="calc",
        hint_args={"expr": "6*7"},
    )
    backend = _ScriptedBackend([
        GenerationResult(
            text='<think>Use calc.</think>\n<tool_call>{"tool":"calc","args":{"expr":"6*7"}}</tool_call>',
            tokens_generated=10,
            response_confidence=0.72,
        ),
        GenerationResult(
            text="<think>Answer is 42.</think>\n<answer>42</answer>",
            tokens_generated=8,
            response_confidence=0.96,
        ),
    ])

    report = evaluate_4domains(
        backend,
        conditions=("C3",),
        tasks=[task],
        max_new_tokens=64,
        tir_protocol="agent_loop",
    )
    c3 = report["conditions"]["C3"]
    assert c3["overall_em"] == pytest.approx(1.0)
    assert c3["per_task"][0]["response_confidence"] == pytest.approx(0.96)
    assert c3["response_brier"] == pytest.approx((0.96 - 1.0) ** 2)


def test_native_backend_init_json_grammar_enforces_tool_enum() -> None:
    from scripts.run_bench_4b import NativeTraceLMBackend

    lib = _load_grammar_lib()
    dummy = object.__new__(NativeTraceLMBackend)
    dummy.tok = lib
    dummy.gram_buf = ctypes.create_string_buffer(int(lib.trace_json_grammar_sizeof()))
    dummy.allowed_tools = ("calc", "run_cmd", "read_file", "none")

    dummy._init_json_grammar()

    allowed_payload = b'{"tool":"calc","args":{"expr":"2+2"}}'
    assert int(lib.trace_json_grammar_advance_bytes(dummy.gram_buf, allowed_payload, len(allowed_payload))) == 1
    assert int(lib.trace_json_grammar_is_done(dummy.gram_buf)) == 1

    dummy._init_json_grammar()
    invented_payload = b'{"tool":"cube_sum","args":{}}'
    assert int(lib.trace_json_grammar_advance_bytes(dummy.gram_buf, invented_payload, len(invented_payload))) == 0


def test_native_backend_default_allowed_tools_uses_canonical_l3_search() -> None:
    from scripts.run_bench_4b import DEFAULT_ALLOWED_TOOLS

    assert "l3_search" in DEFAULT_ALLOWED_TOOLS
    assert "search_l3" not in DEFAULT_ALLOWED_TOOLS
    assert "none" in DEFAULT_ALLOWED_TOOLS


def test_evaluate_4domains_agent_loop_counts_none_tool_as_valid_json() -> None:
    from trace.eval.bench_4domains import BenchmarkTask, evaluate_4domains

    task = BenchmarkTask(
        task_id="t_none_json",
        domain="long_docs",
        subtask="needle",
        language="es",
        prompt="Encuentra DELTA-7492.",
        expected_answer="DELTA-7492",
    )
    backend = _ScriptedBackend([
        GenerationResult(
            text=(
                '<think>Direct context answer.</think>\n'
                '<tool_call>{"tool":"none","args":{}}</tool_call>\n'
                "<answer>DELTA-7492</answer>"
            ),
            tokens_generated=16,
            response_confidence=0.91,
        ),
    ])

    report = evaluate_4domains(
        backend,
        conditions=("C3",),
        tasks=[task],
        max_new_tokens=64,
        tir_protocol="agent_loop",
    )
    c3 = report["conditions"]["C3"]
    assert c3["valid_json_tool_calls"] == 1
    assert c3["total_json_tool_calls"] == 1
