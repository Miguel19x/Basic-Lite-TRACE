#!/usr/bin/env python3
# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""
Runner CLI rápido de la Puerta de Evaluación Dual (`chat_gate.py`, ~2 min en CPU).

Evalúa en local (`OMP_NUM_THREADS=2`) si un checkpoint 2B (`Paged BitCOS v1.1`)
mantiene conversación natural EN/ES (`Hola`, seguimiento), cumplimiento IFEval,
0 llamadas espurias a herramientas, 0 eco de políticas y 0 bucles degenerados.

Uso:
  OMP_NUM_THREADS=2 PYTHONPATH=. ./venv/bin/python scripts/run_chat_gate.py \
      --model checkpoints/bitnet_2b_phase5_v4_fp16.bin \
      --tokenizer checkpoints/bitnet_2b_phase5_v4_tok.bin \
      --json-out results/chat_gate_v4.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from scripts.run_bench_4b import NativeTraceLMBackend
from trace.eval.chat_gate import evaluate_chat_gate
from trace.reasoning.dataset import DEFAULT_SYSTEM_PROMPT
from trace.reasoning.hybrid_dataset import HYBRID_SYSTEM_PROMPT


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Runner de Puerta Dual (Chat Real + IFEval) sobre motor C 2B")
    parser.add_argument("--model", required=True, help="Ruta al binario Paged BitCOS v1.1 (.bin)")
    parser.add_argument("--tokenizer", required=True, help="Ruta al tokenizador TRTK v2 (.bin)")
    parser.add_argument("--max-new-tokens", type=int, default=160, help="Tokens máximos por tarea")
    parser.add_argument("--max-ctx", type=int, default=2048, help="Ventana de contexto del motor C")
    parser.add_argument("--system-mode", choices=["hybrid", "phase5"], default="hybrid")
    parser.add_argument("--json-out", default="", help="Ruta opcional para guardar reporte JSON")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "2")

    t0 = time.perf_counter()
    sys_prompt = HYBRID_SYSTEM_PROMPT if args.system_mode == "hybrid" else DEFAULT_SYSTEM_PROMPT
    backend = NativeTraceLMBackend(
        args.model,
        args.tokenizer,
        max_ctx=args.max_ctx,
        detect_loops=True,
        system_prompt=sys_prompt,
    )
    try:
        report = evaluate_chat_gate(backend, max_new_tokens=args.max_new_tokens)
    finally:
        backend.close()

    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    report["model"] = str(args.model)
    report["tokenizer"] = str(args.tokenizer)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {k: v for k, v in report.items() if k != "per_task"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
