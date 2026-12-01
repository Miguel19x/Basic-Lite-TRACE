#!/usr/bin/env python3
# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""
Runner unificado de la Alarma de Regresión Bilingüe (24 prompts fijos EN/ES) sobre:
  - `--backend native-c`: binario `.bin` ternario Paged BitCOS v1.1 + TRTK v2 en CPU.
  - `--backend hf-bf16`: checkpoint HF fusionado en BF16 (GPU o CPU), usando exactamente la misma
    plantilla LLaMA-3 y decodificado greedy puro (`do_sample=False`, `repetition_penalty=1.0`).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from scripts.run_bench_4b import NativeTraceLMBackend
from trace.eval.bench_4domains import GenerationResult
from trace.eval.regression_gate import (
    PLAIN_BILINGUAL_SYSTEM_PROMPT,
    evaluate_regression_gate,
    format_regression_summary,
)
from trace.reasoning.dataset import DEFAULT_SYSTEM_PROMPT
from trace.reasoning.hybrid_dataset import HYBRID_SYSTEM_PROMPT, format_hybrid_llama3_prompt


def resolve_system_prompt(mode: str) -> str:
    if mode == "plain":
        return PLAIN_BILINGUAL_SYSTEM_PROMPT
    if mode == "hybrid":
        return HYBRID_SYSTEM_PROMPT
    if mode == "phase5":
        return DEFAULT_SYSTEM_PROMPT
    raise ValueError(f"system-mode desconocido: {mode!r}")


def format_llama3_multiturn_prompt(
    system_prompt: str,
    history: list[tuple[str, str]],
    user_prompt: str,
) -> str:
    """Formatea prompt LLaMA-3 idéntico a `trace_tokenizer_format_chat_llama3_messages` para BF16 HF."""
    if not history:
        return format_hybrid_llama3_prompt(system_prompt, user_prompt)
    parts = [
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n",
        f"{system_prompt.strip()}<|eot_id|>",
    ]
    for prev_u, prev_a in history:
        parts.append(f"<|start_header_id|>user<|end_header_id|>\n\n{prev_u.strip()}<|eot_id|>")
        parts.append(f"<|start_header_id|>assistant<|end_header_id|>\n\n{prev_a.strip()}<|eot_id|>")
    parts.append(
        f"<|start_header_id|>user<|end_header_id|>\n\n{user_prompt.strip()}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    return "".join(parts)


class HFGreedyRegressionBackend:
    """Backend HF BF16 con exactamente la misma plantilla LLaMA-3 y greedy puro que `NativeTraceLMBackend`."""

    def __init__(
        self,
        model_dir: str,
        *,
        system_prompt: str,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(seed)
        if device == "auto":
            resolved_dev = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_dev = device
        dtype = torch.bfloat16 if resolved_dev == "cuda" else torch.float32

        self._torch = torch
        self.device = resolved_dev
        self.system_prompt = system_prompt
        self.conversation_history: list[tuple[str, str]] = []
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        eot_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        self.stop_id = int(eot_id) if isinstance(eot_id, int) and eot_id >= 0 else int(self.tokenizer.eos_token_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype).to(resolved_dev)
        self.model.eval()

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        json_constrained: bool = False,  # noqa: ARG002
    ) -> GenerationResult:
        formatted = format_llama3_multiturn_prompt(self.system_prompt, self.conversation_history, prompt)
        ids = self.tokenizer.encode(formatted, add_special_tokens=False)
        x = self._torch.tensor([ids], dtype=self._torch.long, device=self.device)
        mask = self._torch.ones_like(x)
        with self._torch.no_grad():
            out = self.model.generate(
                input_ids=x,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=int(self.tokenizer.pad_token_id),
                eos_token_id=self.stop_id,
            )
        gen_ids = out[0, len(ids) :].detach().cpu().tolist()
        if gen_ids and gen_ids[-1] == self.stop_id:
            gen_ids = gen_ids[:-1]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return GenerationResult(text=text, tokens_generated=len(gen_ids))

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model
        if self.device == "cuda" and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Alarma de Regresión Bilingüe Dual (24 prompts EN/ES, BF16 y .bin)")
    parser.add_argument("--backend", choices=["native-c", "hf-bf16"], required=True)
    parser.add_argument("--model", default="", help="Ruta al binario Paged BitCOS v1.1 (.bin) para native-c")
    parser.add_argument("--tokenizer", default="", help="Ruta al tokenizador TRTK v2 (.bin) para native-c")
    parser.add_argument("--model-dir", default="", help="Directorio del checkpoint HF BF16 para hf-bf16")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--system-mode", choices=["plain", "hybrid", "phase5"], default="plain")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--max-ctx", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", default="", help="Ruta opcional para guardar reporte JSON completo")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    sys_prompt = resolve_system_prompt(args.system_mode)
    t0 = time.perf_counter()

    backend: Any
    artifact_id: str
    if args.backend == "native-c":
        if not args.model or not args.tokenizer:
            raise ValueError("--backend native-c requiere --model y --tokenizer")
        backend = NativeTraceLMBackend(
            args.model,
            args.tokenizer,
            max_ctx=args.max_ctx,
            repetition_penalty=1.0,
            detect_loops=True,
            system_prompt=sys_prompt,
        )
        artifact_id = args.model
    else:
        if not args.model_dir:
            raise ValueError("--backend hf-bf16 requiere --model-dir")
        backend = HFGreedyRegressionBackend(
            args.model_dir,
            system_prompt=sys_prompt,
            device=args.device,
            seed=args.seed,
        )
        artifact_id = args.model_dir

    try:
        report = evaluate_regression_gate(backend, max_new_tokens=args.max_new_tokens)
    finally:
        backend.close()

    report["backend"] = args.backend
    report["artifact"] = artifact_id
    report["system_mode"] = args.system_mode
    report["max_new_tokens"] = args.max_new_tokens
    report["decoding"] = "greedy_rep1.0"
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(format_regression_summary(report))
    if args.json_out:
        print(f"JSON guardado en: {args.json_out}")


if __name__ == "__main__":
    main()
