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
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from scripts.train_phase5_sft_grpo import (
    build_tool_response_loss_mask,
    resolve_device_and_dtype,
    run_sft_loop,
)
from trace.reasoning.dataset import build_verified_tir_dataset
from trace.reasoning.hybrid_dataset import (
    HYBRID_SYSTEM_PROMPT,
    HybridChatExample,
    build_hybrid_complete_dataset,
    build_natural_chat_seed_examples,
    format_hybrid_llama3_prompt,
    format_no_think_target,
    load_hf_chat_examples,
)
from trace.reasoning.trainer import (
    enable_bitnet_qat_ste_on_lora,
    gather_token_logprobs,
    sft_loss_on_completion,
)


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
) -> tuple[str, str, str] | None:
    """Extrae `(prompt, chosen_target, rejected_target)` de `HuggingFaceH4/ultrafeedback_binarized`."""
    prompt = str(row.get("prompt", "")).strip()
    chosen_msgs = row.get("chosen")
    rejected_msgs = row.get("rejected")
    if not prompt or not isinstance(chosen_msgs, list) or not isinstance(rejected_msgs, list):
        return None

    def _last_assistant(msgs: list[Any]) -> str:
        for m in reversed(msgs):
            if isinstance(m, dict) and str(m.get("role", "")).lower() == "assistant":
                return str(m.get("content", "")).strip()
        return ""

    chosen_txt = _last_assistant(chosen_msgs)
    rejected_txt = _last_assistant(rejected_msgs)
    if not chosen_txt or not rejected_txt or chosen_txt == rejected_txt:
        return None
    if len(prompt) > max_prompt_chars or len(chosen_txt) > max_reply_chars or len(rejected_txt) > max_reply_chars:
        return None
    return prompt, format_no_think_target(chosen_txt), format_no_think_target(rejected_txt)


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
) -> torch.Tensor:
    """Suma de log-probabilidades sobre completado usando `gather_token_logprobs` (sin tensor FP32 [B,T,V])."""
    with autocast_ctx():
        logits = model(input_ids=input_ids).logits
    tok_lp = gather_token_logprobs(logits, input_ids)
    start = max(0, prompt_len - 1)
    return tok_lp[:, start:].sum(dim=-1)


def load_ultrafeedback_prefs(max_pairs: int = 512) -> list[tuple[str, str, str]]:
    """Carga pares de preferencia de `HuggingFaceH4/ultrafeedback_binarized` (`train_prefs`, streaming)."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("DPO requiere `datasets` (`pip install datasets`).") from exc

    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs", streaming=True)
    pairs: list[tuple[str, str, str]] = []
    for row in ds:
        if len(pairs) >= max_pairs:
            break
        norm = normalize_ultrafeedback_pref_row(row)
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
    parser.add_argument("--num-math", type=int, default=600)
    parser.add_argument("--num-code", type=int, default=400)
    parser.add_argument("--num-factual", type=int, default=240)
    parser.add_argument("--chat-ratio", type=float, default=0.60, help="Proporción objetivo de chat directo `no_think`")
    parser.add_argument("--max-seq-len", type=int, default=1536)
    parser.add_argument("--sft-steps", type=int, default=3200)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=4.0e-4)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--early-stop-patience", type=int, default=2)
    parser.add_argument("--dpo-steps", type=int, default=240, help="Pasos DPO sobre UltraFeedback (0 desactiva)")
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--dpo-lr", type=float, default=5e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-wall-hours", type=float, default=6.0)
    parser.add_argument("--dry-run", action="store_true", help="Solo construye/audita el dataset offline sin entrenar")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    t0 = time.perf_counter()

    tir_examples = build_verified_tir_dataset(
        num_math=args.num_math,
        num_code=args.num_code,
        num_factual=args.num_factual,
        general_ratio=0.15,
        seed=args.seed,
    )
    chat_pool: list[HybridChatExample] = build_natural_chat_seed_examples()
    if not args.dry_run:
        if args.tulu_samples > 0:
            chat_pool.extend(load_hf_chat_examples("allenai/tulu-3-sft-mixture", max_samples=args.tulu_samples, seed=args.seed))
        if args.smoltalk_samples > 0:
            chat_pool.extend(
                load_hf_chat_examples(
                    "HuggingFaceTB/smoltalk",
                    config_name="all",
                    max_samples=args.smoltalk_samples,
                    seed=args.seed + 1,
                )
            )
        if args.code_samples > 0:
            chat_pool.extend(load_hf_chat_examples("m-a-p/Code-Feedback", max_samples=args.code_samples, seed=args.seed + 2))

    examples = build_hybrid_complete_dataset(chat_pool, tir_examples, target_chat_ratio=args.chat_ratio, seed=args.seed)
    train_examples, val_examples = split_hybrid_train_val(examples)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "total_examples": len(examples),
                    "train_examples": len(train_examples),
                    "val_examples": len(val_examples),
                    "no_think_count": sum(1 for e in examples if e.mode == "no_think"),
                    "think_count": sum(1 for e in examples if e.mode != "no_think"),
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
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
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
        chat_prompt = format_hybrid_llama3_prompt(ex.system_prompt, ex.user_prompt)
        p_ids = tokenizer.encode(chat_prompt, add_special_tokens=False)
        ids, p_len, mask_list = build_tool_response_loss_mask(
            tokenizer, p_ids, ex.assistant_target, args.max_seq_len, stop_id=stop_id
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

    dpo_metrics: list[dict[str, float]] = []
    if args.dpo_steps > 0 and not sft_res["stopped_early_wall_budget"]:
        prefs = load_ultrafeedback_prefs(max_pairs=max(64, args.dpo_steps))
        dpo_opt = torch.optim.AdamW(trainable_params, lr=args.dpo_lr, weight_decay=0.01)
        model.train()
        dpo_opt.zero_grad()
        for step in range(min(args.dpo_steps, len(prefs))):
            p_txt, chosen_txt, rej_txt = prefs[step]
            chat_p = format_hybrid_llama3_prompt(HYBRID_SYSTEM_PROMPT, p_txt)
            p_ids = tokenizer.encode(chat_p, add_special_tokens=False)
            c_ids = (p_ids + tokenizer.encode(chosen_txt, add_special_tokens=False) + [stop_id])[: args.max_seq_len]
            r_ids = (p_ids + tokenizer.encode(rej_txt, add_special_tokens=False) + [stop_id])[: args.max_seq_len]
            if len(c_ids) <= len(p_ids) + 1 or len(r_ids) <= len(p_ids) + 1:
                continue
            cx = torch.tensor([c_ids], dtype=torch.long, device=device)
            rx = torch.tensor([r_ids], dtype=torch.long, device=device)
            with torch.no_grad(), model.disable_adapter():
                ref_c = _sequence_completion_logp(model, cx, len(p_ids), autocast_ctx=_autocast_ctx)
                ref_r = _sequence_completion_logp(model, rx, len(p_ids), autocast_ctx=_autocast_ctx)
            pol_c = _sequence_completion_logp(model, cx, len(p_ids), autocast_ctx=_autocast_ctx)
            pol_r = _sequence_completion_logp(model, rx, len(p_ids), autocast_ctx=_autocast_ctx)
            loss, m = compute_dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=args.dpo_beta)
            if not math.isfinite(m["dpo_loss"]):
                break
            (loss / 4.0).backward()
            if (step + 1) % 4 == 0 or (step + 1) == min(args.dpo_steps, len(prefs)):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                dpo_opt.step()
                dpo_opt.zero_grad()
            dpo_metrics.append(m)
            if (step + 1) % 40 == 0:
                print(
                    f"[DPO {step + 1}/{args.dpo_steps}] loss={m['dpo_loss']:.4f} "
                    f"margin={m['reward_margin']:.3f} pref_acc={m['pref_acc']:.2f}",
                    flush=True,
                )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.merge_and_unload()
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    print(
        json.dumps(
            {
                "backend": "hf-2b-phase55",
                "sft_steps_completed": int(sft_res["steps_completed"]),
                "sft_best_val_loss": sft_res["best_val_loss"],
                "sft_best_step": int(sft_res["best_step"]),
                "sft_stopped_early_val": bool(sft_res["stopped_early_val"]),
                "dpo_steps_completed": len(dpo_metrics),
                "dpo_last_metrics": dpo_metrics[-1] if dpo_metrics else {},
                "saved_dir": str(out_dir),
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
