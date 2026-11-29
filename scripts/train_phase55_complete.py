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
    select_grpo_verifiable_examples,
    should_skip_zero_variance_grpo_step,
    should_stop_grpo_zero_var_streak,
)
from trace.eval.bench_4domains import _extract_json_object, grade_answer
from trace.reasoning.dataset import build_verified_tir_dataset
from trace.reasoning.hybrid_dataset import (
    HYBRID_SYSTEM_PROMPT,
    HybridChatExample,
    build_hybrid_complete_dataset,
    build_natural_chat_seed_examples,
    format_hybrid_llama3_prompt,
    format_no_think_target,
    load_hf_aya_spanish_examples,
    load_hf_chat_examples,
    load_hf_openthoughts_examples,
)
from trace.reasoning.rewards import (
    compute_degenerate_loop_penalty,
    compute_grpo_advantages,
    score_epistemic_decision,
)
from trace.reasoning.trainer import (
    enable_bitnet_qat_ste_on_lora,
    gather_token_logprobs,
    grpo_policy_loss,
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


def score_epistemic_rlvr_completion(
    completion: str,
    expected_answer: str,
    *,
    confidence: float = 0.7,
) -> float:
    """Combina exactitud verificada + recompensa epistémica propia (Brier) + anti-bucle para RLVR."""
    import re

    ans_matches = re.findall(r"<answer>(.*?)</answer>", completion, flags=re.DOTALL | re.IGNORECASE)
    extracted = ans_matches[-1].strip() if ans_matches else completion.strip()
    is_correct = grade_answer(extracted, expected_answer)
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
        help="Muestras humanas en español real (CohereForAI/aya_dataset)",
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
    parser.add_argument(
        "--rlvr-steps",
        type=int,
        default=24,
        help="Etapa 3 opcional: RLVR epistémico selectivo con corte en varianza 0 (0 desactiva)",
    )
    parser.add_argument("--rlvr-group-size", type=int, default=4)
    parser.add_argument("--rlvr-max-new-tokens", type=int, default=160)
    parser.add_argument("--rlvr-max-zero-var-streak", type=int, default=6)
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
    extra_think_pool: list[HybridChatExample] = []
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
        if args.aya_es_samples > 0:
            chat_pool.extend(load_hf_aya_spanish_examples(max_samples=args.aya_es_samples, seed=args.seed + 3))
        if args.openthoughts_samples > 0:
            extra_think_pool.extend(load_hf_openthoughts_examples(max_samples=args.openthoughts_samples, seed=args.seed + 4))

    examples = build_hybrid_complete_dataset(
        chat_pool,
        tir_examples,
        extra_think_examples=extra_think_pool,
        target_chat_ratio=args.chat_ratio,
        seed=args.seed,
    )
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

    # 3. Etapa opcional RLVR epistémico selectivo (con corte automático en varianza 0)
    rlvr_metrics: list[dict[str, float]] = []
    rlvr_skipped = 0
    rlvr_stopped_early = False
    rlvr_verifiable = select_grpo_verifiable_examples(tir_examples)
    if args.rlvr_steps > 0 and rlvr_verifiable and not sft_res["stopped_early_wall_budget"]:
        reg_calc = TIRToolRegistry()
        rlvr_opt = torch.optim.AdamW(trainable_params, lr=args.dpo_lr, weight_decay=0.01)
        pad_id = int(tokenizer.pad_token_id)
        zero_streak = 0
        for step in range(args.rlvr_steps):
            ex = rlvr_verifiable[step % len(rlvr_verifiable)]
            clean_prompt = ex.prompt
            if clean_prompt.startswith("<skill ") and "</skill>" in clean_prompt:
                clean_prompt = clean_prompt.split("</skill>", 1)[1].lstrip()
            p_ids = tokenizer.encode(format_hybrid_llama3_prompt(HYBRID_SYSTEM_PROMPT, clean_prompt), add_special_tokens=False)
            p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
            p_len = len(p_ids)
            model.eval()
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
            model.config.use_cache = True
            with torch.no_grad():
                gen_out = model.generate(
                    input_ids=p_tensor.expand(args.rlvr_group_size, -1),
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
            for g in range(args.rlvr_group_size):
                comp = tokenizer.decode(gen_seqs[g][p_len:], skip_special_tokens=True)
                parsed = _extract_json_object(comp)
                if parsed and parsed.get("tool") == "calc" and isinstance(parsed.get("args"), dict):
                    res = reg_calc.dispatch("calc", parsed["args"])
                    if res.get("ok") and "<answer>" not in comp:
                        comp = f"{comp}\n<answer>{res['result']}</answer>"
                rewards.append(score_epistemic_rlvr_completion(comp, ex.answer))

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
                with model.disable_adapter():
                    log_ref = gather_token_logprobs(model(input_ids=gen_out).logits, gen_out)

            model.train()
            rlvr_opt.zero_grad()
            with _autocast_ctx():
                log_new = gather_token_logprobs(model(input_ids=gen_out).logits, gen_out)
                loss, m = grpo_policy_loss(log_new, log_old, log_ref, adv_t, comp_mask, kl_beta=0.04)
            if not math.isfinite(m["loss"]):
                print(f"[RLVR ABORT] Pérdida no finita en paso {step + 1}; conservando pesos previos.", flush=True)
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            rlvr_opt.step()
            rlvr_opt.zero_grad()
            m["mean_reward"] = sum(rewards) / len(rewards)
            rlvr_metrics.append(m)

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
                "rlvr_steps_completed": len(rlvr_metrics),
                "rlvr_skipped_zero_var": rlvr_skipped,
                "rlvr_stopped_early_zero_var": rlvr_stopped_early,
                "rlvr_last_metrics": rlvr_metrics[-1] if rlvr_metrics else {},
                "saved_dir": str(out_dir),
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
