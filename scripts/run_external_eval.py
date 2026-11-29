#!/usr/bin/env python3
# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""
Runner estándar de benchmarks públicos independientes (`lm-evaluation-harness`: GSM8K, IFEval, ARC).

Diseñado para ejecutarse en ~3–5 min sobre la GPU al terminar Fase 5.5 (antes de apagar el Pod),
permitiendo comparar `TRACE-2B` de frente contra modelos abiertos de referencia (Qwen3-1.7B, SmolLM3-3B)
sin sesgo de benchmarks propios.

Uso en RunPod/GPU (requiere `pip install -q "lm-eval[ifeval]"`):
  PYTHONPATH=. python3 scripts/run_external_eval.py \
      --model-dir /workspace/bitnet_2b_phase55_hf \
      --tasks gsm8k,ifeval \
      --limit 200 \
      --out-json /workspace/external_eval_v4.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Wrapper reproducible de lm-evaluation-harness (GSM8K, IFEval)")
    parser.add_argument("--model-dir", required=True, help="Directorio del checkpoint HF fusionado")
    parser.add_argument(
        "--tasks",
        default="gsm8k,ifeval",
        help="Tareas generativas separadas por coma (para multiple-choice como arc_challenge usa --no-apply-chat-template)",
    )
    parser.add_argument("--batch-size", default="auto", help="Batch size para lm_eval (default: auto)")
    parser.add_argument("--limit", type=int, default=200, help="Límite de muestras por tarea (<=0 para completo)")
    parser.add_argument("--device", default="cuda:0", help="Dispositivo (cuda:0 o cpu)")
    parser.add_argument(
        "--apply-chat-template",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Aplica plantilla de chat + --fewshot_as_multiturn (desactívalo para tareas loglikelihood como arc_challenge)",
    )
    parser.add_argument("--out-json", required=True, help="Ruta JSON de salida para el reporte")
    parser.add_argument("--dry-run", action="store_true", help="Imprime el comando exacto sin ejecutarlo")
    return parser


def build_lm_eval_command(args: argparse.Namespace) -> list[str]:
    """Construye el comando exacto reproducible de `lm_eval`."""
    exe = shutil.which("lm_eval")
    base = [exe] if exe else [sys.executable, "-m", "lm_eval"]
    cmd = [
        *base,
        "--model",
        "hf",
        "--model_args",
        f"pretrained={args.model_dir},dtype=bfloat16",
        "--tasks",
        str(args.tasks),
        "--device",
        str(args.device),
        "--batch_size",
        str(args.batch_size),
        "--output_path",
        str(args.out_json),
    ]
    if getattr(args, "apply_chat_template", True):
        cmd.extend(["--apply_chat_template", "--fewshot_as_multiturn"])
    if args.limit and args.limit > 0:
        cmd.extend(["--limit", str(args.limit)])
    return cmd


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cmd = build_lm_eval_command(args)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "command": cmd}, indent=2))
        return
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
