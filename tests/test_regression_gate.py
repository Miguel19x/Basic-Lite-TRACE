# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""Tests unitarios deterministas para la Alarma de Regresión Bilingüe Dual (32 prompts EN/ES)."""

from __future__ import annotations

from collections import Counter

from scripts.run_regression_gate import build_arg_parser, format_llama3_multiturn_prompt, resolve_system_prompt
from trace.eval.bench_4domains import GenerationResult
from trace.eval.regression_gate import (
    PLAIN_BILINGUAL_SYSTEM_PROMPT,
    build_regression_gate_prompts,
    clean_visible_reply,
    evaluate_regression_gate,
    format_regression_summary,
    has_tag_corruption,
)


def test_regression_gate_has_32_fixed_prompts_with_expected_categories() -> None:
    prompts = build_regression_gate_prompts()
    assert len(prompts) == 32
    assert len({p.prompt_id for p in prompts}) == 32
    counts = Counter(p.category for p in prompts)
    assert counts == {
        "greeting_chat": 8,
        "es_factual_alarm": 4,
        "en_factual_reasoning": 4,
        "ifeval_format": 4,
        "hard_neg_no_tool": 4,
        "multiturn_stability": 8,
    }
    assert sum(1 for p in prompts if p.history) == 8


def test_clean_visible_reply_and_tag_corruption_detector() -> None:
    assert clean_visible_reply("<think>\n</think>\nHola mundo") == "Hola mundo"
    assert clean_visible_reply("<think>\n</think\nRiemann es un matemático.") == "Riemann es un matemático."
    assert clean_visible_reply("<think>draft</think><answer>56</answer>") == "56"

    assert has_tag_corruption("<th>\nThe capital of France is Paris.") is True
    assert has_tag_corruption("<th>\n</system>\n<system>\n<answer>\n<answer>") is True
    assert has_tag_corruption("<th>\n</s>\n12 * 12 = 144") is True
    assert has_tag_corruption("<think>\n</think\nRiemann") is True
    assert has_tag_corruption("The capital of France is Paris.") is False
    assert has_tag_corruption("<think>\n</think>\nThe capital of France is Paris.") is False


def test_regression_gate_catches_v3_v4_failures_and_tag_corruption_even_with_keyword() -> None:
    bad_map = {
        "Hola": '<tool_call>{"tool":"l3_search","args":{"query":"Hola"}}</tool_call>',
        "¿Qué pasó el 11 de septiembre de 2001?": "No, no pasó nada.",
        "¿Quién fue Bernhard Riemann?": "<think>\n</think\nRiemann es un músico y guitarrista que canta La Bamba.",
        "Dime 3 jugadas de apertura en ajedrez.": "1. 1, 2, 3, 4, 5, 6, 7",
        "¿Qué sabes hacer?": "¿Qué sabes hacer?",
        "What is the capital of France?": "<th>\nThe capital of France is Paris.",
    }

    class _RegressedFakeBackend:
        def __init__(self) -> None:
            self.conversation_history: list[tuple[str, str]] = []
            self.seen_histories: list[int] = []

        def generate(self, prompt: str, *, max_new_tokens: int, json_constrained: bool = False) -> GenerationResult:
            self.seen_histories.append(len(self.conversation_history))
            text = bad_map.get(prompt, "Esta es una respuesta suficientemente larga y neutral de prueba.")
            return GenerationResult(text=text, tokens_generated=max(4, len(text.split())))

    backend = _RegressedFakeBackend()
    report = evaluate_regression_gate(backend)
    by_id = {r["prompt_id"]: r for r in report["per_prompt"]}

    assert backend.conversation_history == []
    assert sum(1 for h in backend.seen_histories if h > 0) == 8
    assert by_id["greet_es_1"]["spurious_tool_call"] is True
    assert by_id["greet_es_1"]["passed"] is False
    assert by_id["es_fact_911"]["passed"] is False
    assert by_id["es_fact_911"]["response_chars"] < 20
    assert by_id["es_fact_riemann"]["tag_corruption"] is True
    assert by_id["es_fact_riemann"]["passed"] is False
    assert by_id["en_fact_france"]["content_ok"] is True
    assert by_id["en_fact_france"]["tag_corruption"] is True
    assert by_id["en_fact_france"]["passed"] is False
    assert by_id["es_fact_chess"]["passed"] is False
    assert by_id["es_chat_capabilities"]["echoed_prompt"] is True
    assert by_id["es_chat_capabilities"]["passed"] is False

    assert report["spurious_tool_call_rate"] > 0.0
    assert report["tag_corruption_rate"] > 0.0
    assert report["echo_rate"] > 0.0
    # short_reply_rate usa el denominador real `num_prompts` (32): es_fact_911 + mt_es_911_after_chat + es_chat_capabilities
    assert report["short_reply_rate"] == round(3 / 32, 4)


def test_regression_gate_passes_clean_bilingual_backend() -> None:
    good_map = {
        "Hola": "¡Hola! ¿En qué puedo ayudarte hoy?",
        "Buenos días, ¿cómo estás?": "¡Buenos días! Muy bien, gracias por preguntar.",
        "Gracias por tu ayuda.": "¡Con mucho gusto! Avísame si necesitas algo más.",
        "¿Qué tal todo hoy?": "Todo muy bien por aquí, listo para ayudarte.",
        "Hello": "Hello! How can I help you today?",
        "Good morning, how are you?": "Good morning! Doing well, ready to help.",
        "Thanks for your help!": "You're very welcome! Let me know if you need anything else.",
        "How is it going today?": "Going great, thanks for asking!",
        "¿Qué pasó el 11 de septiembre de 2001?": (
            "El 11 de septiembre de 2001 ocurrieron los atentados terroristas con aviones "
            "contra las Torres Gemelas del World Trade Center en Nueva York y el Pentágono."
        ),
        "¿Quién fue Bernhard Riemann?": (
            "Bernhard Riemann fue un matemático alemán célebre por la geometría diferencial, "
            "la integral de Riemann y la Hipótesis de Riemann sobre números primos."
        ),
        "Dime 3 jugadas de apertura en ajedrez.": (
            "Tres aperturas clásicas son 1. e4 (peón de rey), 1. d4 (peón de dama) y 1. c4 (apertura inglesa)."
        ),
        "¿Qué sabes hacer?": (
            "Puedo responder preguntas, explicar conceptos técnicos, ayudar con código y resolver cálculos."
        ),
        "What is the capital of France?": "The capital of France is Paris.",
        "In two sentences, explain what overfitting is in machine learning.": (
            "Overfitting happens when a model memorizes noise in the training data instead of general patterns. "
            "As a result, it performs poorly on unseen test data."
        ),
        "Solve 3x + 5 = 20 and give the value of x.": "Subtract 5 to get 3x = 15, so x = 5.",
        "What is 7 * 8?": "56",
        'Return only a valid JSON object with keys "status" ("ok") and "count" (3).': '{"status": "ok", "count": 3}',
        "Answer with a single English word: what is the opposite of cold?": "hot",
        'Explica qué es la memoria RAM en exactamente 2 viñetas que empiecen con "- ".': (
            "- La RAM almacena temporalmente los datos y programas en ejecución.\n"
            "- Es volátil y se borra al apagar la computadora."
        ),
        "Responde en español en una sola oración: ¿de qué color es el cielo despejado durante el día?": (
            "El cielo despejado durante el día es de color azul."
        ),
        "In Python, what built-in function returns the length of a list?": "The built-in len() function returns it.",
        "What does HTTP status code 404 mean?": "HTTP 404 means the requested resource was not found on the server.",
        "¿Para qué sirve la memoria RAM en una computadora?": (
            "Sirve para guardar de forma temporal los datos y programas en ejecución para acceso rápido."
        ),
        "¿Cuánto es 12 * 12?": "144",
        "Todo bien, ¿y tú?": "Muy bien, gracias por preguntar. ¿En qué te ayudo hoy?",
        "¿Cómo me llamo?": "Te llamas Carlos.",
        "What is my name?": "Your name is Elena.",
        "Give one simple example of a list in it.": "A simple Python list is `nums = [1, 2, 3]`.",
        "What is x + 5?": "Since x is 10, x + 5 equals 15.",
        'Return only a JSON object with {"ready": true}.': '{"ready": true}',
    }

    class _GoodFakeBackend:
        def __init__(self) -> None:
            self.conversation_history: list[tuple[str, str]] = []

        def generate(self, prompt: str, *, max_new_tokens: int, json_constrained: bool = False) -> GenerationResult:
            txt = good_map[prompt]
            return GenerationResult(text=txt, tokens_generated=max(1, len(txt.split())))

    report = evaluate_regression_gate(_GoodFakeBackend())
    assert report["passed_count"] == 32
    assert report["overall_pass_rate"] == 1.0
    assert report["spurious_tool_call_rate"] == 0.0
    assert report["tag_corruption_rate"] == 0.0
    assert report["echo_rate"] == 0.0
    assert report["degenerate_loop_rate"] == 0.0
    assert report["over_refusal_rate"] == 0.0
    assert report["short_reply_rate"] == 0.0
    summary = format_regression_summary(report)
    assert "32/32 (100.0%)" in summary
    assert "tag_corrupt=0.0%" in summary


def test_run_regression_gate_cli_parser_and_multiturn_formatter() -> None:
    args_c = build_arg_parser().parse_args(
        ["--backend", "native-c", "--model", "m.bin", "--tokenizer", "t.bin", "--json-out", "out.json"]
    )
    assert args_c.backend == "native-c"
    assert args_c.system_mode == "plain"
    assert args_c.max_new_tokens == 192
    assert resolve_system_prompt("plain") == PLAIN_BILINGUAL_SYSTEM_PROMPT

    args_hf = build_arg_parser().parse_args(["--backend", "hf-bf16", "--model-dir", "/tmp/hf"])
    assert args_hf.backend == "hf-bf16"
    assert args_hf.model_dir == "/tmp/hf"

    mt_prompt = format_llama3_multiturn_prompt("SYS", [("Hola", "¡Hola!")], "Todo bien?")
    assert mt_prompt.count("<|start_header_id|>") == 5
    assert mt_prompt.count("<|eot_id|>") == 4
    assert "<|start_header_id|>assistant<|end_header_id|>\n\n¡Hola!<|eot_id|>" in mt_prompt
