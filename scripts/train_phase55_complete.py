#!/usr/bin/env python3
# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""
Fase 5.5 — Entrenamiento Moderno para "IA Completa 2B" (SFT Híbrido Real HF + DPO + QAT-STE W1.58A8).

Combina:
  1. Mezcla real abierta de Hugging Face (streaming):
     - `allenai/tulu-3-sft-mixture` (chat, instrucciones, IFEval, multilingüe)
     - `HuggingFaceTB/smoltalk` (curado específicamente para SLMs 1B–3B)
     - `m-a-p/Code-Feedback` (código real Python/HTML/JS/SQL + depuración)
     - Trazas TIR verificadas + anclas mínimas de identidad Basic-Lite TRACE (<0.2%).
  2. Pensamiento Híbrido ON/OFF (`~60%` `<think>\n</think>` directo / `~40%` `<think>` + código/TIR)
     con validación hold-out, early stopping y restauración automática de `best_checkpoint`.
  3. Alineación DPO corta sobre `HuggingFaceH4/ultrafeedback_binarized` (`train_prefs`)
     usando `model.disable_adapter()` como política de referencia KL (0 VRAM extra, 100% compatible QAT-STE).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from scripts.run_regression_gate import format_llama3_multiturn_prompt
from scripts.train_phase5_sft_grpo import (
    build_tool_response_loss_mask,
    resolve_device_and_dtype,
    run_sft_loop,
    select_grpo_verifiable_examples,
    should_skip_zero_variance_grpo_step,
    should_stop_grpo_zero_var_streak,
)
from trace.eval.bench_4domains import GenerationResult, _extract_json_object, grade_answer
from trace.eval.regression_gate import PLAIN_BILINGUAL_SYSTEM_PROMPT, evaluate_regression_gate
from trace.reasoning.dataset import build_verified_tir_dataset
from trace.reasoning.hybrid_dataset import (
    HYBRID_SYSTEM_PROMPT,
    PLAIN_DIRECT_TOOL_SYSTEM_PROMPT,
    HybridChatExample,
    build_hard_negative_tool_examples,
    build_hybrid_complete_dataset,
    build_natural_chat_seed_examples,
    format_hybrid_llama3_prompt,
    format_no_think_target,
    is_clean_assistant_response,
    load_hf_aya_spanish_examples,
    load_hf_chat_examples,
    load_hf_gsm8k_rlvr_problems,
    load_hf_openthoughts_examples,
)
from trace.reasoning.rewards import (
    compute_degenerate_loop_penalty,
    compute_grpo_advantages,
    score_epistemic_decision,
)
from trace.reasoning.rho_filter import filter_examples_offline
from trace.reasoning.trainer import (
    enable_bitnet_qat_ste_on_lora,
    gather_token_logprobs,
    grpo_policy_loss,
    gspo_policy_loss,
    sft_loss_on_completion,
)
from trace.tir import TIRToolRegistry


def build_multiturn_sft_loss_mask(
    tokenizer: Any,
    system_prompt: str,
    turns: tuple[tuple[str, str], ...],
    max_seq_len: int,
    *,
    stop_id: int,
) -> tuple[list[int], int, list[int]]:
    """
    Codifica una conversación multi-turno LLaMA-3 calculando pérdida en TODOS los turnos de `assistant`
    y enmascarando a 0 el `system`, cada turno de `user` y cada bloque `<tool_response>...</tool_response>`.
    """
    if len(turns) == 1:
        u0, a0 = turns[0]
        p_ids = tokenizer.encode(format_hybrid_llama3_prompt(system_prompt, u0), add_special_tokens=False)
        return build_tool_response_loss_mask(tokenizer, p_ids, a0, max_seq_len, stop_id=stop_id)

    sys_header = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_prompt.strip()}<|eot_id|>"
    )
    ids: list[int] = list(tokenizer.encode(sys_header, add_special_tokens=False))
    mask: list[int] = [0] * len(ids)
    first_prompt_len = 0

    for idx, (user_msg, assistant_target) in enumerate(turns):
        user_block = (
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{user_msg.strip()}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        u_ids = list(tokenizer.encode(user_block, add_special_tokens=False))
        ids.extend(u_ids)
        mask.extend([0] * len(u_ids))
        if idx == 0:
            first_prompt_len = len(ids)

        remaining = max_seq_len - len(ids)
        if remaining <= 0:
            break
        # Reutilizar `build_tool_response_loss_mask` sobre los tokens de este turno de asistente
        a_ids, _, a_mask = build_tool_response_loss_mask(tokenizer, [], assistant_target, remaining, stop_id=stop_id)
        ids.extend(a_ids)
        mask.extend(a_mask)
        if len(ids) >= max_seq_len:
            break

    ids = ids[:max_seq_len]
    mask = mask[:max_seq_len]
    return ids, min(first_prompt_len, len(ids)), mask


def _normalize_numeric_candidate(completion: str, expected_answer: str) -> str:
    """Normaliza comas, signo `$` y `.0` entero en respuestas numéricas (ej. GSM8K `$1,200` -> `1200`)."""
    exp_clean = expected_answer.strip()
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", exp_clean):
        return completion
    normalized = re.sub(r"\$(?=\s*-?\d)", "", completion)
    normalized = re.sub(r"(?<=\d),(?=\d{3}\b)", "", normalized)
    if "." not in exp_clean:
        normalized = re.sub(r"\b(-?\d+)\.0+\b", r"\1", normalized)
    return normalized


def score_epistemic_rlvr_completion(
    completion: str,
    expected_answer: str,
    *,
    confidence: float = 0.7,
) -> float:
    """Combina exactitud verificada + recompensa epistémica propia (Brier) + anti-bucle para RLVR."""
    norm_comp = _normalize_numeric_candidate(completion, expected_answer)
    is_correct = grade_answer(norm_comp, expected_answer)
    action = "answer_verified" if is_correct else "answer_wrong"
    base = score_epistemic_decision(action, is_solvable=True, is_ambiguous=False, confidence=confidence)
    loop_pen = compute_degenerate_loop_penalty(completion)
    return round(base - loop_pen, 6)


def split_hybrid_train_val(
    examples: list[HybridChatExample],
    *,
    val_ratio: float = 0.05,
    min_val: int = 16,
    max_val: int = 96,
) -> tuple[list[HybridChatExample], list[HybridChatExample]]:
    """Separa un split hold-out determinista para validación SFT sin fuga."""
    if val_ratio <= 0.0 or len(examples) < max(4, min_val * 2):
        return list(examples), []
    val_n = min(max_val, max(min_val, int(round(len(examples) * val_ratio))))
    if val_n >= len(examples):
        return list(examples), []
    return list(examples[:-val_n]), list(examples[-val_n:])


def normalize_ultrafeedback_pref_row(
    row: dict[str, Any],
    *,
    max_prompt_chars: int = 1200,
    max_reply_chars: int = 1200,
    min_chosen_score: float = 8.0,
    min_score_margin: float = 2.0,
) -> tuple[str, str, str] | None:
    """Extrae `(prompt, chosen_target, rejected_target)` filtrando por score GPT-4 (escala 1–10) y anti-slop."""
    prompt = str(row.get("prompt") or "").strip()
    chosen_msgs = row.get("chosen")
    rejected_msgs = row.get("rejected")
    if not prompt or not isinstance(chosen_msgs, list) or not isinstance(rejected_msgs, list):
        return None

    score_c = row.get("score_chosen")
    score_r = row.get("score_rejected")
    if isinstance(score_c, (int, float)) and isinstance(score_r, (int, float)):
        sc_f, sr_f = float(score_c), float(score_r)
        if not (math.isfinite(sc_f) and math.isfinite(sr_f)):
            return None
        if sc_f < min_chosen_score or (sc_f - sr_f) < min_score_margin:
            return None

    def _last_assistant(msgs: list[Any]) -> str:
        for m in reversed(msgs):
            if isinstance(m, dict) and str(m.get("role") or "").lower() == "assistant":
                return str(m.get("content") or "").strip()
        return ""

    chosen_txt = _last_assistant(chosen_msgs)
    rejected_txt = _last_assistant(rejected_msgs)
    if not chosen_txt or not rejected_txt or chosen_txt == rejected_txt:
        return None
    if not is_clean_assistant_response(chosen_txt):
        return None
    if len(prompt) > max_prompt_chars or len(chosen_txt) > max_reply_chars or len(rejected_txt) > max_reply_chars:
        return None
    return prompt, format_no_think_target(chosen_txt), format_no_think_target(rejected_txt)


def snapshot_lora_state(model: Any) -> dict[str, torch.Tensor]:
    """Captura una copia en CPU de los pesos LoRA entrenables (para referencia KL post-SFT y LoRA Soup exacto)."""
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


@contextmanager
def temporary_lora_weights(model: Any, snapshot: dict[str, torch.Tensor] | None):
    """Sustituye temporalmente los pesos LoRA en memoria por `snapshot` (política de referencia post-SFT)."""
    if not snapshot:
        yield
        return
    was_training = bool(getattr(model, "training", False))
    saved_live: dict[str, torch.Tensor] = {}
    named_params = dict(model.named_parameters())
    with torch.no_grad():
        for name, ref_t in snapshot.items():
            p = named_params.get(name)
            if p is not None:
                saved_live[name] = p.detach().cpu().clone()
                p.copy_(ref_t.to(device=p.device, dtype=p.dtype))
    if hasattr(model, "eval"):
        model.eval()
    try:
        yield
    finally:
        with torch.no_grad():
            for name, live_t in saved_live.items():
                p = named_params.get(name)
                if p is not None:
                    p.copy_(live_t.to(device=p.device, dtype=p.dtype))
        if was_training and hasattr(model, "train"):
            model.train()


def apply_exact_lora_weight_soup(
    model: Any,
    sft_lora_state: dict[str, torch.Tensor] | None,
    *,
    alpha: float,
) -> bool:
    """
    Aplica *LoRA Soup* exacto en espacio de pesos (sin términos cruzados cuadráticos `B_post @ A_sft`):
      `W_base += s * ((1 - alpha) * (B_post @ A_post) + alpha * (B_sft @ A_sft))`
    y pone a cero `lora_B` para que el `merge_and_unload()` posterior solo desenvuelva PEFT.
    """
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"soup alpha debe estar en [0.0, 1.0], recibido: {alpha}")
    if not sft_lora_state or alpha <= 0.0:
        return False

    merged_layers = 0
    with torch.no_grad():
        for mod_name, mod in model.named_modules():
            if not (hasattr(mod, "base_layer") and hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
                continue
            if getattr(mod, "merged", False):
                continue
            active_raw = getattr(mod, "active_adapter", "default")
            adapter = active_raw[0] if isinstance(active_raw, (list, tuple)) and active_raw else str(active_raw)
            if adapter not in mod.lora_A or adapter not in mod.lora_B:
                continue
            prefix = f"{mod_name}." if mod_name else ""
            key_a = f"{prefix}lora_A.{adapter}.weight"
            key_b = f"{prefix}lora_B.{adapter}.weight"
            if key_a not in sft_lora_state or key_b not in sft_lora_state:
                continue

            base_w = mod.base_layer.weight
            a_post = mod.lora_A[adapter].weight.detach().float()
            b_post = mod.lora_B[adapter].weight.detach().float()
            a_sft = sft_lora_state[key_a].to(device=base_w.device, dtype=torch.float32)
            b_sft = sft_lora_state[key_b].to(device=base_w.device, dtype=torch.float32)
            scaling_map = getattr(mod, "scaling", {})
            scale = float(scaling_map.get(adapter, 1.0) if isinstance(scaling_map, dict) else scaling_map)

            delta = scale * ((1.0 - float(alpha)) * (b_post @ a_post) + float(alpha) * (b_sft @ a_sft))
            if getattr(mod, "fan_in_fan_out", False):
                delta = delta.transpose(0, 1)
            base_w.add_(delta.to(device=base_w.device, dtype=base_w.dtype))
            mod.lora_B[adapter].weight.zero_()
            merged_layers += 1
    return merged_layers > 0


def interleave_rlvr_pools(
    gsm8k_pool: list[tuple[str, str, str]],
    tir_pool: list[tuple[str, str, str]],
    *,
    seed: int = 42,
) -> list[tuple[str, str, str, bool]]:
    """Baraja e intercala 50/50 problemas GSM8K (`is_tir=False`) y TIR (`is_tir=True`) para RLVR."""
    rng = random.Random(seed)
    g_copy = [(p, a, ref, False) for p, a, ref in gsm8k_pool]
    t_copy = [(p, a, ref, True) for p, a, ref in tir_pool]
    rng.shuffle(g_copy)
    rng.shuffle(t_copy)
    out: list[tuple[str, str, str, bool]] = []
    n_min = min(len(g_copy), len(t_copy))
    for i in range(n_min):
        out.append(g_copy[i])
        out.append(t_copy[i])
    out.extend(g_copy[n_min:])
    out.extend(t_copy[n_min:])
    return out


def compute_dpo_loss(
    policy_chosen_logp: torch.Tensor,
    policy_rejected_logp: torch.Tensor,
    ref_chosen_logp: torch.Tensor,
    ref_rejected_logp: torch.Tensor,
    *,
    beta: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pérdida DPO estándar (Rafailov et al., 2023) con métricas de margen y exactitud de preferencia."""
    logits = beta * ((policy_chosen_logp - policy_rejected_logp) - (ref_chosen_logp - ref_rejected_logp))
    loss = -F.logsigmoid(logits).mean()
    with torch.no_grad():
        chosen_rew = beta * (policy_chosen_logp - ref_chosen_logp)
        rejected_rew = beta * (policy_rejected_logp - ref_rejected_logp)
        margin = float((chosen_rew - rejected_rew).mean().item())
        acc = float((chosen_rew > rejected_rew).float().mean().item())
    return loss, {"dpo_loss": float(loss.detach().item()), "reward_margin": margin, "pref_acc": acc}


def _sequence_completion_logp(
    model: Any,
    input_ids: torch.Tensor,
    prompt_len: int,
    *,
    autocast_ctx: Any,
    token_mask: list[int] | None = None,
) -> torch.Tensor:
    """Suma de log-probabilidades sobre completado (respetando máscara anti-`<tool_response>` si se aporta)."""
    with autocast_ctx():
        logits = model(input_ids=input_ids).logits
    tok_lp = gather_token_logprobs(logits, input_ids)
    if token_mask is not None:
        m = torch.tensor([token_mask[1 : tok_lp.shape[1] + 1]], dtype=tok_lp.dtype, device=tok_lp.device)
        return (tok_lp * m).sum(dim=-1)
    start = max(0, prompt_len - 1)
    return tok_lp[:, start:].sum(dim=-1)


def load_ultrafeedback_prefs(
    max_pairs: int = 512,
    *,
    min_chosen_score: float = 8.0,
    min_score_margin: float = 2.0,
    max_rows_scanned: int = 20000,
    seed: int = 42,
    shuffle_buffer: int = 2048,
) -> list[tuple[str, str, str]]:
    """Carga pares filtrados de alta calidad (escala 1–10) de `HuggingFaceH4/ultrafeedback_binarized` (`train_prefs`)."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("DPO requiere `datasets` (`pip install datasets`).") from exc

    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs", streaming=True)
    if shuffle_buffer > 0 and hasattr(ds, "shuffle"):
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    pairs: list[tuple[str, str, str]] = []
    for idx, row in enumerate(ds):
        if len(pairs) >= max_pairs or (max_rows_scanned > 0 and idx >= max_rows_scanned):
            break
        norm = normalize_ultrafeedback_pref_row(
            row,
            min_chosen_score=min_chosen_score,
            min_score_margin=min_score_margin,
        )
        if norm is not None:
            pairs.append(norm)
    return pairs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fase 5.5: SFT Híbrido Real HF + DPO + QAT-STE W1.58A8 (2B)")
    parser.add_argument("--model-id", default="microsoft/bitnet-b1.58-2B-4T-bf16")
    parser.add_argument("--out-dir", default="/workspace/bitnet_2b_phase55_hf")
    parser.add_argument("--tulu-samples", type=int, default=4000, help="Muestras de allenai/tulu-3-sft-mixture")
    parser.add_argument("--smoltalk-samples", type=int, default=4000, help="Muestras de HuggingFaceTB/smoltalk")
    parser.add_argument("--code-samples", type=int, default=3000, help="Muestras de m-a-p/Code-Feedback")
    parser.add_argument(
        "--openthoughts-samples",
        type=int,
        default=2500,
        help="Muestras de trazas `<think>` destiladas reales (open-thoughts/OpenThoughts-114k)",
    )
    parser.add_argument(
        "--aya-es-samples",
        type=int,
        default=2500,
        help="Muestras humanas en español real (CohereLabs/aya_dataset)",
    )
    parser.add_argument("--num-math", type=int, default=600)
    parser.add_argument("--num-code", type=int, default=400)
    parser.add_argument("--num-factual", type=int, default=240)
    parser.add_argument("--chat-ratio", type=float, default=0.60, help="Proporción objetivo de chat directo `no_think`")
    parser.add_argument("--max-seq-len", type=int, default=1536)
    parser.add_argument("--sft-steps", type=int, default=4000)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=4.0e-4)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--early-stop-patience", type=int, default=2)
    parser.add_argument("--dpo-steps", type=int, default=240, help="Pasos DPO sobre UltraFeedback (0 desactiva)")
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--dpo-lr", type=float, default=5e-5)
    parser.add_argument("--min-dpo-chosen-score", type=float, default=8.0, help="Score mínimo GPT-4 (1-10) en UltraFeedback")
    parser.add_argument("--min-dpo-margin", type=float, default=2.0, help="Margen mínimo chosen-rejected (1-10) en UltraFeedback")
    parser.add_argument(
        "--rlvr-steps",
        type=int,
        default=24,
        help="Etapa 3 opcional: RLVR epistémico sobre GSM8K + TIR con corte en varianza 0 (0 desactiva)",
    )
    parser.add_argument("--rlvr-gsm8k-samples", type=int, default=128, help="Problemas reales openai/gsm8k train para RLVR")
    parser.add_argument("--rlvr-group-size", type=int, default=4)
    parser.add_argument("--rlvr-max-new-tokens", type=int, default=320)
    parser.add_argument("--rlvr-max-zero-var-streak", type=int, default=6)
    parser.add_argument("--on-policy-dpo-max-steps", type=int, default=24, help="Pasos DPO on-policy sobre fallos reales de RLVR")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument(
        "--soup-alpha",
        type=float,
        default=0.30,
        help="Mezcla LoRA Soup exacta en pesos (0.0 desactiva; 0.30 mezcla 0.70 post-DPO/RLVR + 0.30 mejor SFT)",
    )
    parser.add_argument(
        "--stage",
        choices=["legacy", "5a", "5b"],
        default="legacy",
        help="Perfil experimental: legacy (compatibilidad), 5a (SFT limpio sin think vacio/DPO/RLVR/soup), 5b (TIR calibrado + RHO offline + GSPO)",
    )
    parser.add_argument(
        "--plain-direct-chat",
        action="store_true",
        help="Responde chat directo en texto plano sin prefijo think vacio (activado automaticamente en 5a y 5b)",
    )
    parser.add_argument(
        "--tir-ratio",
        type=float,
        default=0.18,
        help="Proporcion objetivo de trazas TIR en stage 5b (default: 0.18)",
    )
    parser.add_argument(
        "--rho-keep-ratio",
        type=float,
        default=1.0,
        help="Fraccion conservada por filtro offline de densidad/error reducible (default 1.0 en legacy; 0.75 en 5b)",
    )
    parser.add_argument(
        "--rl-algo",
        choices=["gspo", "grpo"],
        default="gspo",
        help="Objetivo RL en etapa 3: gspo (ratio por secuencia) o grpo (ratio por token)",
    )
    parser.add_argument(
        "--run-bf16-gate-out",
        default="",
        help="Ruta JSON opcional para correr el Gate Dual de 32 prompts sobre el modelo BF16 fusionado al terminar",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-wall-hours", type=float, default=6.0)
    parser.add_argument("--dry-run", action="store_true", help="Solo construye/audita el dataset offline sin entrenar")
    return parser


def resolve_stage_config(args: argparse.Namespace) -> dict[str, Any]:
    """Resuelve de forma determinista los hiperparámetros efectivos para `legacy`, `5a` o `5b`."""
    stage = str(getattr(args, "stage", "legacy"))
    if stage == "5a":
        return {
            "stage": "5a",
            "system_prompt": PLAIN_BILINGUAL_SYSTEM_PROMPT,
            "plain_direct_chat": True,
            "include_serene_tir": False,
            "add_hard_negatives": False,
            "aya_es_samples": 0,
            "openthoughts_samples": 0,
            "num_math": 0,
            "num_code": 0,
            "num_factual": 0,
            "dpo_steps": 0,
            "rlvr_steps": 0,
            "on_policy_dpo_max_steps": 0,
            "soup_alpha": 0.0,
            "lora_r": min(int(args.lora_r), 16),
            "lora_alpha": min(int(args.lora_alpha), 32),
            "tir_target_ratio": None,
            "rho_keep_ratio": float(args.rho_keep_ratio),
            "rl_algo": str(args.rl_algo),
        }
    if stage == "5b":
        eff_rho = 0.75 if float(args.rho_keep_ratio) >= 1.0 else float(args.rho_keep_ratio)
        return {
            "stage": "5b",
            "system_prompt": PLAIN_DIRECT_TOOL_SYSTEM_PROMPT,
            "plain_direct_chat": True,
            "include_serene_tir": True,
            "add_hard_negatives": True,
            "aya_es_samples": 0,
            "openthoughts_samples": int(args.openthoughts_samples),
            "num_math": int(args.num_math),
            "num_code": int(args.num_code),
            "num_factual": int(args.num_factual),
            "dpo_steps": 0,
            "rlvr_steps": int(args.rlvr_steps),
            "on_policy_dpo_max_steps": int(args.on_policy_dpo_max_steps),
            "soup_alpha": 0.0,
            "lora_r": min(int(args.lora_r), 16),
            "lora_alpha": min(int(args.lora_alpha), 32),
            "tir_target_ratio": float(args.tir_ratio),
            "rho_keep_ratio": eff_rho,
            "rl_algo": str(args.rl_algo),
        }
    return {
        "stage": "legacy",
        "system_prompt": HYBRID_SYSTEM_PROMPT,
        "plain_direct_chat": bool(getattr(args, "plain_direct_chat", False)),
        "include_serene_tir": True,
        "add_hard_negatives": False,
        "aya_es_samples": int(args.aya_es_samples),
        "openthoughts_samples": int(args.openthoughts_samples),
        "num_math": int(args.num_math),
        "num_code": int(args.num_code),
        "num_factual": int(args.num_factual),
        "dpo_steps": int(args.dpo_steps),
        "rlvr_steps": int(args.rlvr_steps),
        "on_policy_dpo_max_steps": int(args.on_policy_dpo_max_steps),
        "soup_alpha": float(args.soup_alpha),
        "lora_r": int(args.lora_r),
        "lora_alpha": int(args.lora_alpha),
        "tir_target_ratio": None,
        "rho_keep_ratio": float(args.rho_keep_ratio),
        "rl_algo": str(args.rl_algo),
    }


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cfg = resolve_stage_config(args)
    t0 = time.perf_counter()

    tir_examples = (
        build_verified_tir_dataset(
            num_math=cfg["num_math"],
            num_code=cfg["num_code"],
            num_factual=cfg["num_factual"],
            general_ratio=0.15,
            seed=args.seed,
        )
        if (cfg["num_math"] > 0 or cfg["num_code"] > 0 or cfg["num_factual"] > 0)
        else []
    )
    chat_pool: list[HybridChatExample] = build_natural_chat_seed_examples(
        plain_direct_chat=cfg["plain_direct_chat"],
        system_prompt=cfg["system_prompt"],
    )
    if cfg["add_hard_negatives"]:
        chat_pool.extend(
            build_hard_negative_tool_examples(
                plain_direct_chat=cfg["plain_direct_chat"],
                system_prompt=cfg["system_prompt"],
            )
        )
    extra_think_pool: list[HybridChatExample] = []
    if not args.dry_run:
        if args.tulu_samples > 0:
            chat_pool.extend(
                load_hf_chat_examples(
                    "allenai/tulu-3-sft-mixture",
                    max_samples=args.tulu_samples,
                    seed=args.seed,
                    plain_direct_chat=cfg["plain_direct_chat"],
                    system_prompt=cfg["system_prompt"],
                )
            )
        if args.smoltalk_samples > 0:
            chat_pool.extend(
                load_hf_chat_examples(
                    "HuggingFaceTB/smoltalk",
                    config_name="all",
                    max_samples=args.smoltalk_samples,
                    seed=args.seed + 1,
                    plain_direct_chat=cfg["plain_direct_chat"],
                    system_prompt=cfg["system_prompt"],
                )
            )
        if args.code_samples > 0:
            chat_pool.extend(
                load_hf_chat_examples(
                    "m-a-p/Code-Feedback",
                    max_samples=args.code_samples,
                    seed=args.seed + 2,
                    plain_direct_chat=cfg["plain_direct_chat"],
                    system_prompt=cfg["system_prompt"],
                )
            )
        if cfg["aya_es_samples"] > 0:
            chat_pool.extend(load_hf_aya_spanish_examples(max_samples=cfg["aya_es_samples"], seed=args.seed + 3))
        if cfg["openthoughts_samples"] > 0:
            extra_think_pool.extend(load_hf_openthoughts_examples(max_samples=cfg["openthoughts_samples"], seed=args.seed + 4))

    examples = build_hybrid_complete_dataset(
        chat_pool,
        tir_examples,
        extra_think_examples=extra_think_pool,
        target_chat_ratio=args.chat_ratio,
        seed=args.seed,
        plain_direct_chat=cfg["plain_direct_chat"],
        include_serene_tir=cfg["include_serene_tir"],
        tir_target_ratio=cfg["tir_target_ratio"],
        system_prompt=cfg["system_prompt"],
    )
    rho_filter_stats: dict[str, Any] = {
        "input_count": len(examples),
        "kept_count": len(examples),
        "dropped_count": 0,
        "keep_ratio": cfg["rho_keep_ratio"],
    }
    if 0.0 < cfg["rho_keep_ratio"] < 1.0:
        examples, rho_filter_stats = filter_examples_offline(
            examples,
            keep_ratio=cfg["rho_keep_ratio"],
        )
    train_examples, val_examples = split_hybrid_train_val(examples)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "stage": cfg["stage"],
                    "plain_direct_chat": cfg["plain_direct_chat"],
                    "rl_algo": cfg["rl_algo"],
                    "total_examples": len(examples),
                    "train_examples": len(train_examples),
                    "val_examples": len(val_examples),
                    "no_think_count": sum(1 for e in examples if e.mode == "no_think"),
                    "think_count": sum(1 for e in examples if e.mode != "no_think"),
                    "rho_filter_stats": rho_filter_stats,
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                },
                indent=2,
            )
        )
        return

    from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device, backend, dtype = resolve_device_and_dtype(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    stop_id = int(eot_id) if isinstance(eot_id, int) and eot_id >= 0 else int(tokenizer.eos_token_id)

    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype).to(device)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    n_patched = enable_bitnet_qat_ste_on_lora(model)
    if n_patched <= 0:
        raise RuntimeError("[ABORTADO] enable_bitnet_qat_ste_on_lora parcheó 0 capas LoRA.")
    print(f"[QAT-STE] Activada cuantizacion W1.58A8 STE en {n_patched} capas LoRA.", flush=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    use_cuda_autocast = backend == "cuda" and dtype == torch.bfloat16

    def _autocast_ctx() -> Any:
        return torch.amp.autocast("cuda", dtype=dtype, enabled=True) if use_cuda_autocast else nullcontext()

    def _compute_ex_loss(ex: HybridChatExample) -> torch.Tensor:
        ids, p_len, mask_list = build_multiturn_sft_loss_mask(
            tokenizer, ex.system_prompt, ex.effective_turns(), args.max_seq_len, stop_id=stop_id
        )
        x = torch.tensor([ids], dtype=torch.long, device=device)
        lmask = torch.tensor([mask_list], dtype=torch.float32, device=device)
        pl = torch.tensor([p_len], dtype=torch.long, device=device)
        with _autocast_ctx():
            out = model(input_ids=x)
            return sft_loss_on_completion(out.logits, x, pl, pad_id=int(tokenizer.pad_token_id), loss_mask=lmask)

    def _eval_val_loss() -> float:
        model.eval()
        total = 0.0
        try:
            with torch.no_grad():
                for vex in val_examples:
                    total += float(_compute_ex_loss(vex).detach().item())
        finally:
            model.train()
        return total / max(1, len(val_examples))

    sft_res = run_sft_loop(
        model=model,
        optimizer=optimizer,
        trainable_params=trainable_params,
        step_loss_fn=lambda step: _compute_ex_loss(train_examples[step % len(train_examples)]),
        sft_steps=args.sft_steps,
        grad_accum=args.grad_accum,
        lr=args.lr,
        backend=backend,
        log_every=80,
        max_wall_hours=args.max_wall_hours,
        early_guardrail=True,
        val_loss_fn=_eval_val_loss if val_examples else None,
        eval_every=args.eval_every,
        early_stop_patience=args.early_stop_patience,
    )

    del optimizer
    if backend == "cuda":
        torch.cuda.empty_cache()

    sft_best_lora_state = (
        snapshot_lora_state(model)
        if (cfg["dpo_steps"] > 0 or cfg["rlvr_steps"] > 0 or cfg["soup_alpha"] > 0.0)
        else None
    )

    def _within_wall_budget() -> bool:
        return (time.perf_counter() - t0) < (args.max_wall_hours * 3600.0)

    def _run_dpo_pairs(
        pairs: list[tuple[str, str, str]],
        max_steps: int,
        tag: str,
    ) -> list[dict[str, float]]:
        metrics_out: list[dict[str, float]] = []
        if not pairs or max_steps <= 0:
            return metrics_out

        valid_items: list[tuple[list[int], list[int], int, list[int], list[int]]] = []
        for p_txt, chosen_txt, rej_txt in pairs:
            if len(valid_items) >= max_steps:
                break
            chat_p = format_hybrid_llama3_prompt(cfg["system_prompt"], p_txt)
            p_ids = tokenizer.encode(chat_p, add_special_tokens=False)
            c_ids, _, c_mask = build_tool_response_loss_mask(
                tokenizer, p_ids, chosen_txt, args.max_seq_len, stop_id=stop_id
            )
            r_ids, _, r_mask = build_tool_response_loss_mask(
                tokenizer, p_ids, rej_txt, args.max_seq_len, stop_id=stop_id
            )
            if sum(c_mask) <= 0 or sum(r_mask) <= 0 or len(c_ids) <= 1 or len(r_ids) <= 1:
                continue
            valid_items.append((c_ids, r_ids, len(p_ids), c_mask, r_mask))

        if not valid_items:
            return metrics_out

        dpo_opt = torch.optim.AdamW(trainable_params, lr=args.dpo_lr, weight_decay=0.01)
        limit = len(valid_items)
        step_done = 0
        aborted = False
        for win_start in range(0, limit, 4):
            if not _within_wall_budget():
                break
            window = valid_items[win_start : win_start + 4]
            win_scale = float(len(window))
            dpo_opt.zero_grad(set_to_none=True)
            win_had_grad = False
            for c_ids, r_ids, p_len, c_mask, r_mask in window:
                cx = torch.tensor([c_ids], dtype=torch.long, device=device)
                rx = torch.tensor([r_ids], dtype=torch.long, device=device)
                with torch.no_grad(), temporary_lora_weights(model, sft_best_lora_state):
                    ref_c = _sequence_completion_logp(
                        model, cx, p_len, autocast_ctx=_autocast_ctx, token_mask=c_mask
                    )
                    ref_r = _sequence_completion_logp(
                        model, rx, p_len, autocast_ctx=_autocast_ctx, token_mask=r_mask
                    )
                model.train()
                pol_c = _sequence_completion_logp(
                    model, cx, p_len, autocast_ctx=_autocast_ctx, token_mask=c_mask
                )
                pol_r = _sequence_completion_logp(
                    model, rx, p_len, autocast_ctx=_autocast_ctx, token_mask=r_mask
                )
                loss, m = compute_dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=args.dpo_beta)
                if not math.isfinite(m["dpo_loss"]):
                    dpo_opt.zero_grad(set_to_none=True)
                    aborted = True
                    break
                (loss / win_scale).backward()
                win_had_grad = True
                step_done += 1
                metrics_out.append(m)
                if step_done % 40 == 0 or step_done == limit:
                    print(
                        f"[{tag} {step_done}/{limit}] loss={m['dpo_loss']:.4f} "
                        f"margin={m['reward_margin']:.3f} pref_acc={m['pref_acc']:.2f}",
                        flush=True,
                    )
            if aborted:
                break
            if win_had_grad:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                dpo_opt.step()
                dpo_opt.zero_grad(set_to_none=True)
        del dpo_opt
        if backend == "cuda":
            torch.cuda.empty_cache()
        return metrics_out

    dpo_metrics: list[dict[str, float]] = []
    if cfg["dpo_steps"] > 0 and not sft_res["stopped_early_wall_budget"] and _within_wall_budget():
        prefs = load_ultrafeedback_prefs(
            max_pairs=max(64, cfg["dpo_steps"]),
            min_chosen_score=args.min_dpo_chosen_score,
            min_score_margin=args.min_dpo_margin,
            seed=args.seed,
        )
        dpo_metrics = _run_dpo_pairs(prefs, cfg["dpo_steps"], "DPO")

    # 3. Etapa opcional RLVR epistémico sobre GSM8K real + TIR intercalados 50/50 + minería on-policy
    rlvr_metrics: list[dict[str, float]] = []
    on_policy_dpo_metrics: list[dict[str, float]] = []
    mined_on_policy_pairs: list[tuple[str, str, str]] = []
    mined_prompts_seen: set[str] = set()
    rlvr_skipped = 0
    rlvr_stopped_early = False
    rlvr_pool: list[tuple[str, str, str, bool]] = []
    if cfg["rlvr_steps"] > 0 and not sft_res["stopped_early_wall_budget"] and _within_wall_budget():
        gsm_items = (
            load_hf_gsm8k_rlvr_problems(max_samples=args.rlvr_gsm8k_samples, seed=args.seed)
            if args.rlvr_gsm8k_samples > 0
            else []
        )
        tir_items: list[tuple[str, str, str]] = []
        for ex in select_grpo_verifiable_examples(tir_examples):
            clean_p = ex.prompt
            if clean_p.startswith("<skill ") and "</skill>" in clean_p:
                clean_p = clean_p.split("</skill>", 1)[1].lstrip()
            tir_items.append((clean_p, ex.answer, ex.formatted_target))
        rlvr_pool = interleave_rlvr_pools(gsm_items, tir_items, seed=args.seed)

    if cfg["rlvr_steps"] > 0 and rlvr_pool and not sft_res["stopped_early_wall_budget"] and _within_wall_budget():
        reg_calc = TIRToolRegistry()
        rlvr_opt = torch.optim.AdamW(trainable_params, lr=args.dpo_lr, weight_decay=0.01)
        pad_id = int(tokenizer.pad_token_id)
        zero_streak = 0
        for step in range(cfg["rlvr_steps"]):
            if not _within_wall_budget():
                break
            clean_prompt, expected_ans, ref_chosen, is_tir_item = rlvr_pool[step % len(rlvr_pool)]
            p_ids = tokenizer.encode(format_hybrid_llama3_prompt(cfg["system_prompt"], clean_prompt), add_special_tokens=False)
            p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
            p_mask = torch.ones_like(p_tensor)
            p_len = len(p_ids)
            model.eval()
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
            model.config.use_cache = True
            with torch.no_grad():
                gen_out = model.generate(
                    input_ids=p_tensor.expand(args.rlvr_group_size, -1),
                    attention_mask=p_mask.expand(args.rlvr_group_size, -1),
                    max_new_tokens=args.rlvr_max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    use_cache=True,
                    pad_token_id=pad_id,
                    eos_token_id=stop_id,
                )
            model.config.use_cache = False
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()

            gen_seqs = gen_out.detach().cpu().tolist()
            rewards: list[float] = []
            failed_sample: str | None = None
            best_passing_sample: str | None = None
            best_passing_score = float("-inf")
            for g in range(args.rlvr_group_size):
                raw_comp = tokenizer.decode(gen_seqs[g][p_len:], skip_special_tokens=True)
                eval_comp = raw_comp
                if is_tir_item:
                    parsed = _extract_json_object(raw_comp)
                    if parsed and parsed.get("tool") == "calc" and isinstance(parsed.get("args"), dict):
                        res = reg_calc.dispatch("calc", parsed["args"])
                        if res.get("ok") and "<answer>" not in raw_comp:
                            eval_comp = f"{raw_comp}\n<answer>{res['result']}</answer>"
                sc = score_epistemic_rlvr_completion(eval_comp, expected_ans)
                rewards.append(sc)
                raw_clean = raw_comp.strip()
                if sc < 0.0 and failed_sample is None and raw_clean:
                    failed_sample = raw_clean
                elif sc > 0.0 and raw_clean and sc > best_passing_score:
                    best_passing_score = sc
                    best_passing_sample = raw_clean

            if (
                failed_sample is not None
                and clean_prompt not in mined_prompts_seen
                and len(mined_on_policy_pairs) < max(0, cfg["on_policy_dpo_max_steps"])
            ):
                chosen_for_dpo = best_passing_sample if best_passing_sample is not None else ref_chosen
                if chosen_for_dpo != failed_sample:
                    mined_prompts_seen.add(clean_prompt)
                    mined_on_policy_pairs.append((clean_prompt, chosen_for_dpo, failed_sample))

            adv_list = compute_grpo_advantages(rewards)
            if should_skip_zero_variance_grpo_step(adv_list):
                rlvr_skipped += 1
                zero_streak += 1
                rlvr_metrics.append({"loss": 0.0, "mean_reward": sum(rewards) / len(rewards)})
                if should_stop_grpo_zero_var_streak(zero_streak, args.rlvr_max_zero_var_streak):
                    rlvr_stopped_early = True
                    print(
                        f"[RLVR EARLY STOP] {zero_streak} pasos consecutivos con varianza 0 "
                        f"(paso {step + 1}/{args.rlvr_steps}) — cortando para evitar desperdicio de GPU.",
                        flush=True,
                    )
                    break
                continue
            zero_streak = 0

            comp_mask = torch.zeros((args.rlvr_group_size, gen_out.shape[1] - 1), dtype=torch.float32, device=device)
            for g in range(args.rlvr_group_size):
                end_pos = min(len(gen_seqs[g]) - 1, gen_out.shape[1] - 1)
                for idx in range(p_len, min(len(gen_seqs[g]), gen_out.shape[1])):
                    if gen_seqs[g][idx] in (stop_id, pad_id):
                        end_pos = idx
                        break
                if end_pos > p_len - 1:
                    comp_mask[g, max(0, p_len - 1) : end_pos] = 1.0
            adv_t = torch.tensor(adv_list, dtype=torch.float32, device=device)

            with torch.no_grad(), _autocast_ctx():
                log_old = gather_token_logprobs(model(input_ids=gen_out).logits, gen_out)
                with temporary_lora_weights(model, sft_best_lora_state):
                    log_ref = gather_token_logprobs(model(input_ids=gen_out).logits, gen_out)

            model.train()
            rlvr_opt.zero_grad(set_to_none=True)
            with _autocast_ctx():
                log_new = gather_token_logprobs(model(input_ids=gen_out).logits, gen_out)
                rl_loss_fn = gspo_policy_loss if cfg["rl_algo"] == "gspo" else grpo_policy_loss
                loss, m = rl_loss_fn(log_new, log_old, log_ref, adv_t, comp_mask, kl_beta=0.04)
            if not math.isfinite(m["loss"]):
                rlvr_opt.zero_grad(set_to_none=True)
                print(f"[RLVR ABORT] Pérdida no finita en paso {step + 1}; conservando pesos previos.", flush=True)
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            rlvr_opt.step()
            rlvr_opt.zero_grad(set_to_none=True)
            m["mean_reward"] = sum(rewards) / len(rewards)
            rlvr_metrics.append(m)

        del rlvr_opt
        if backend == "cuda":
            torch.cuda.empty_cache()

        if mined_on_policy_pairs and cfg["on_policy_dpo_max_steps"] > 0 and _within_wall_budget():
            on_policy_dpo_metrics = _run_dpo_pairs(
                mined_on_policy_pairs,
                cfg["on_policy_dpo_max_steps"],
                "ON-POLICY DPO",
            )

    post_sft_updated = bool(dpo_metrics or rlvr_metrics or on_policy_dpo_metrics)
    soup_applied = (
        apply_exact_lora_weight_soup(model, sft_best_lora_state, alpha=cfg["soup_alpha"])
        if post_sft_updated
        else False
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.merge_and_unload()
    model.save_pretrained(str(out_dir))
    if not getattr(tokenizer, "chat_template", None):
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n"
            "{{ message['content'] | trim }}<|eot_id|>"
            "{% endfor %}"
            "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
        )
    tokenizer.save_pretrained(str(out_dir))

    bf16_gate_summary: dict[str, Any] = {}
    if getattr(args, "run_bf16_gate_out", "").strip():
        class _InMemoryBF16GateBackend:
            def __init__(self) -> None:
                self.conversation_history: list[tuple[str, str]] = []

            def generate(self, prompt: str, *, max_new_tokens: int, json_constrained: bool = False) -> GenerationResult:  # noqa: ARG002
                formatted = format_llama3_multiturn_prompt(
                    PLAIN_BILINGUAL_SYSTEM_PROMPT,
                    self.conversation_history,
                    prompt,
                )
                in_ids = tokenizer.encode(formatted, add_special_tokens=False)
                x = torch.tensor([in_ids], dtype=torch.long, device=device)
                mask = torch.ones_like(x)
                model.eval()
                if hasattr(model, "gradient_checkpointing_disable"):
                    model.gradient_checkpointing_disable()
                model.config.use_cache = True
                with torch.no_grad():
                    out_t = model.generate(
                        input_ids=x,
                        attention_mask=mask,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=int(tokenizer.pad_token_id),
                        eos_token_id=stop_id,
                    )
                gen_ids = out_t[0, len(in_ids) :].detach().cpu().tolist()
                if gen_ids and gen_ids[-1] == stop_id:
                    gen_ids = gen_ids[:-1]
                return GenerationResult(
                    text=tokenizer.decode(gen_ids, skip_special_tokens=True),
                    tokens_generated=len(gen_ids),
                )

        gate_rep = evaluate_regression_gate(_InMemoryBF16GateBackend(), max_new_tokens=192)
        gate_rep["backend"] = "hf-bf16-in-memory"
        gate_rep["artifact"] = str(out_dir)
        gate_rep["system_mode"] = "plain"
        gate_rep["decoding"] = "greedy_rep1.0"
        gate_path = Path(args.run_bf16_gate_out.strip())
        gate_path.parent.mkdir(parents=True, exist_ok=True)
        gate_path.write_text(json.dumps(gate_rep, indent=2, ensure_ascii=False), encoding="utf-8")
        bf16_gate_summary = {
            "passed_count": gate_rep["passed_count"],
            "num_prompts": gate_rep["num_prompts"],
            "overall_pass_rate": gate_rep["overall_pass_rate"],
            "tag_corruption_rate": gate_rep["tag_corruption_rate"],
            "spurious_tool_call_rate": gate_rep["spurious_tool_call_rate"],
            "json_out": str(gate_path),
        }

    print(
        json.dumps(
            {
                "backend": "hf-2b-phase55",
                "stage": cfg["stage"],
                "plain_direct_chat": cfg["plain_direct_chat"],
                "rl_algo": cfg["rl_algo"],
                "rho_filter_stats": rho_filter_stats,
                "sft_steps_completed": int(sft_res["steps_completed"]),
                "sft_best_val_loss": sft_res["best_val_loss"],
                "sft_best_step": int(sft_res["best_step"]),
                "sft_stopped_early_val": bool(sft_res["stopped_early_val"]),
                "dpo_steps_completed": len(dpo_metrics),
                "dpo_last_metrics": dpo_metrics[-1] if dpo_metrics else {},
                "rlvr_steps_completed": len(rlvr_metrics),
                "rlvr_skipped_zero_var": rlvr_skipped,
                "rlvr_stopped_early_zero_var": rlvr_stopped_early,
                "on_policy_dpo_steps": len(on_policy_dpo_metrics),
                "lora_soup_applied": soup_applied,
                "soup_alpha": cfg["soup_alpha"],
                "rlvr_last_metrics": rlvr_metrics[-1] if rlvr_metrics else {},
                "bf16_gate_summary": bf16_gate_summary,
                "saved_dir": str(out_dir),
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
