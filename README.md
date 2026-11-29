# Basic-Lite TRACE: Standalone C (AVX-512 VNNI / AVX2 + O_DIRECT) W1.58A8 Inference Engine for Consumer CPUs

> **Language / Idioma:** **English** | [Español](README.es.md)

![Status](https://img.shields.io/badge/status-experimental%20research-orange)
![Platform](https://img.shields.io/badge/platform-Linux%20x86__64-blue)
![Precision](https://img.shields.io/badge/precision-W1.58A8-brightgreen)
![License](https://img.shields.io/badge/license-Source--Available-red)
[![Basic-Lite TRACE CI](https://github.com/Miguel19x/Basic-Lite-TRACE/actions/workflows/ci.yml/badge.svg)](https://github.com/Miguel19x/Basic-Lite-TRACE/actions/workflows/ci.yml)

**Basic-Lite TRACE** (*Ternary Resident Architecture for Convergent Execution*) is an ultra-low-precision (**W1.58A8**) neural architecture and standalone C inference engine (**AVX-512 VNNI / AVX2/FMA + `O_DIRECT` + MLA/GQA INT8 KV + C JSON Constrained Decoding**) created and led by **Miguel19x**. On a 2-core consumer laptop CPU (**Intel Core i3-1115G4**, 16 GB RAM, NVMe SSD, Linux x86_64, no GPU), the standalone C runtime executes:
- **2B Real Scale (`BitNet-b1.58-2B-4T`, 1.2 GB `Paged BitCOS v1.1`, `TRTK v2` 128K BPE):** **`pp128` at 109–113.7 tok/s**, **`pp512` at 83.12 tok/s** (surpassing `bitnet.cpp` `60.4–80.8 tok/s`), **`tg32` at 12.5–15.0 tok/s**, **WikiText-2 PPL = `16.24`** (vs. `30.46` patched / `54.09` unpatched `bitnet.cpp`), in **1,255.3 MB peak RAM** (`422.9 ms` `O_DIRECT` load, 0 FP32 weights in `BitLinear`).
- **47.2M Bilingual LM (`45m-bi`, 31.02 MB):** **214–237 tokens/s** in **36.22 MB peak RAM**, Python $\to$ C parity `max_diff` $= 3.34 \times 10^{-6}$.

Architecturally, TRACE is governed by **selective residency and execution** (`Paged BitCOS`, 4 KB OS-page alignment, I/O-aware MoE routing, and 3-tier context memory), designed to scale toward multi-billion-parameter NVMe-paged models by decoupling total disk capacity from active working RAM under pre-registered, reproducible protocols.

---

## 1. Empirical Results & Hardware Benchmarks

### 1.0. Phase 5 — 2B Agentic Reasoning (`<think>` + TIR + Multi-Turn `agent_loop`, v3 Stable)

**Phase 5** fine-tunes `BitNet-b1.58-2B-4T-bf16` under **LoRA + QAT-STE (W1.58A8)** on bilingual (50/50 EN/ES, English-pivoted `<think>`) verified TIR trajectories (`math_tir`, `code_tir`, `agentic_debug`, `docs_needle`, `docs_synthesis`, `factual_l3`, `math_pedagogical`, `web_search_tir`, plus general/abstention data and stratified compact `<skill>` blocks) with hold-out validation early stopping (`val_loss = 0.0453`) and zero-variance GRPO streak guardrails. Exported directly to `Paged BitCOS v1.1` (`1.2 GB` FP16 embeddings) and evaluated on local 2-core CPU (**Intel Core i3-1115G4**, `OMP_NUM_THREADS=2`, no GPU) over the hidden bilingual **`N = 64`** benchmark ([results/fase5_bench_2b_v3_extended_n64_agent_loop.json](results/fase5_bench_2b_v3_extended_n64_agent_loop.json)) and `N = 8` smoke gate ([results/fase5_bench_2b_v3_smoke_agent_loop.json](results/fase5_bench_2b_v3_smoke_agent_loop.json)):

| Phase 5 `N = 64` Bilingual Hidden Benchmark (`i3-1115G4`, `OMP_NUM_THREADS=2`) | v1 (`native_think`) | **v3 Stable (`agent_loop`)** | Delta |
| :--- | :---: | :---: | :---: |
| **`C1`** (Model only, EN / ES) | 15.6% (`25.0%` / `6.2%`) | **23.4%** (`25.0%` / `21.9%`) | **+7.8 pp** |
| **`C2`** (+ Offline SQLite L3, EN / ES) | 34.4% (`43.8%` / `25.0%`) | **37.5%** (`37.5%` / `37.5%`) | **+3.1 pp** |
| **`C3`** (+ L3 + TIR Sandbox, EN / ES) | 42.2% (`43.8%` / `40.6%`) | **70.3%** (`45/64`, `65.6%` / `75.0%`) | **+28.1 pp** |
| └ `C3` Domains: Code / Math / Long Docs / Factual | `6.2%` / `75.0%` / `25.0%` / `62.5%` | **`62.5%` / `87.5%` / `50.0%` / `81.2%`** | **+12.5 to +56.3 pp** |
| **`C3` Valid JSON Tool Calls / Abstention EM** | `62/64` (`96.9%`) / — | **`65/65` (`100.0%`) / `75.0%`** | **+3.1 pp** |
| **`C3` Response Brier ↓ / Sandbox Escapes** | `0.3973` / `0` | **`0.2315` / `0`** | **-0.1658** |

*(On the `N = 8` smoke suite, **v3** reaches **`C3 = 87.5%` (`7/8`)** with `100%` on Code, Math, and Long Docs, `Brier = 0.0902`, and `0` sandbox escapes in `246.6 s`.)*

### 1.1. Phase 4 — 2B-Scale C Engine (AVX-512 VNNI) & 4-Domain TIR/L3 Benchmark (v1.5.0-trace)

**Phase 4A** scales the native C engine to real 2B ternary weights (`microsoft/bitnet-b1.58-2B-4T`, MIT license, imported via [tools/import_bitnet.py](tools/import_bitnet.py) into `Paged BitCOS v1.1` + `TRTK v2` 128K LLaMA-3 BPE) with **GQA (4:1)**, split-half RoPE, gated `ReLU²` FFN, compact `FP16`/`INT8` embeddings, and **AVX-512 VNNI** (`vpdpbusd`, single-pass `K_TILE_SIZE=8192`, 8-row FP16 `lm_head`). **Phase 4B** adds a strict permission **TIR Sandbox**, offline **SQLite FTS5 L3 encyclopedia**, deterministic **C JSON constrained decoding** (`csrc/lm/trace_grammar.c`), and a symmetric **`C1–C3` 4-domain evaluation suite** (full report: [docs/FASE4_BENCHMARK.md](docs/FASE4_BENCHMARK.md), raw JSON: [results/fase4b_bench_2b_c1_c3.json](results/fase4b_bench_2b_c1_c3.json)).

| 2B Engine Benchmark (`i3-1115G4`, 2 physical cores, `OMP_NUM_THREADS=2`) | **Basic-Lite TRACE (AVX-512 VNNI)** | `bitnet.cpp` (unpatched GGUF) | `bitnet.cpp` (patched `llama-bpe`) |
| :--- | :---: | :---: | :---: |
| **Prefill `pp128` / `pp512`** | **109.2–113.7 / 83.12 tok/s** | — / 60.4–80.8 tok/s | — / 60.4–80.8 tok/s |
| **Decode `tg32` (`S=1`)** | **12.50 – 15.01 tok/s** | 14.18 – 15.17 tok/s | 14.18 – 15.17 tok/s |
| **WikiText-2 PPL (`2×512`)** | **16.24** | 54.09 | 30.46 |
| **Peak RAM / `O_DIRECT` Load** | **1,255.3 MB / 422.9 ms (`2 preads`)** | ~1.3 GB | ~1.3 GB |

| Phase 4B 4-Domain Baseline (Base 2B, `--max-new-tokens 48`) | Overall Full-EM | Code / Terminal | Math / Logic | Long Docs (`needle` / `synth`) | Factual | Response Brier ↓ | Sandbox Escapes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C1`** (Model only) | 25.0% (`2/8`) | 0.0% | 0.0% | **100.0%** (`1.0` / `1.0`) | 0.0% | `0.3482` | `0` |
| **`C2`** (+ Offline SQLite L3) | **50.0%** (`4/8`) | 0.0% | 0.0% | **100.0%** (`1.0` / `1.0`) | **100.0%** | **`0.2365`** | `0` |
| **`C3`** (+ L3 + TIR C JSON Mask) | 37.5% (`3/8`) | 0.0% | 0.0% | 50.0% (`1.0` / `0.0`) | **100.0%** | `0.3476` | **`0`** |

*(The untrained base 2B gap in `C3`—0% on Code/Math and 2/8 tool calls closing within 24 tokens—is the exact baseline targeted by Phase 5 `<think>` + TIR SFT + GRPO.)*

### 1.2. Phase 3 — Bilingual `45m-bi` W1.58 LM & Standalone C Engine (v1.4.0-trace, Milestone 3.7)

**Milestone 3.7** completes Phase 3 with a 100% ternary W1.58 bilingual (EN/ES) autoregressive language model (**`45m-bi`**, **47.2M parameters**) pretrained on Kaggle (`2× NVIDIA Tesla T4`, DDP, 7h 43m 03s) for 8,000 steps (**524.3M tokens**) via Continual QAT (FP16W warmup steps 1–1200 $\to$ strict W1.58 STE steps 1201–8000), converging to $\text{Train Loss} = 2.88$, $\text{Val Loss} = 3.09$, **$\text{Val PPL} = 22.08$** (full reports: [docs/HITO_3_7_BENCHMARKS.md](docs/HITO_3_7_BENCHMARKS.md), [docs/FASE3_BENCHMARK.md](docs/FASE3_BENCHMARK.md)).

- **Model Specs:** $L=14$, $d_{\text{model}}=640$, $d_{\text{ff}}=1280$ (Squared-ReLU), $n_{\text{heads}}=10$, MLA $d_c=160$, $d_h=64$, $d_{pe}=32$, $V=8,192$ BPE tied embeddings.
- **Physical Binary (`Paged BitCOS v1.1`):** **31.02 MB** (32,522,240 bytes), 2,716 4 KB pages aligned for `O_DIRECT`, export parity `max_diff` $= 3.34 \times 10^{-6}$.

![Milestone 3.7 Training Curve](docs/assets/hito37_training_curve_en.svg)

#### Standalone CPU Performance (`Intel Core i3-1115G4`, 2 physical cores, `OMP_NUM_THREADS=2`)
Measured with `/usr/bin/time -v ./trace_lm` over 100 generated tokens:

| ISA Dispatch | KV Cache Mode | Greedy TTFT (ms) | Greedy Throughput (tok/s) | Sampling Throughput (tok/s) | Peak RAM (Max RSS) | Speedup vs Scalar |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AVX2 + FMA** | **INT8 KV** (default) | **16.94 ± 2.17 ms** | **214.53 ± 27.31 tok/s** | **162.81 tok/s** | **36.22 MB** | **8.11× / 20.49× TTFT** |
| **AVX2 + FMA** | **FP32 KV** (`--no_int8_kv`) | **18.17 ± 1.90 ms** | **237.26 ± 10.78 tok/s** | **171.48 tok/s** | **36.66 MB** | **9.76× / 20.79× TTFT** |
| **Scalar C99** | **INT8 KV** | 347.09 ± 69.78 ms | 26.47 ± 3.48 tok/s | 20.89 tok/s | 36.22 MB | Scalar INT8 Baseline |
| **Scalar C99** | **FP32 KV** | 377.73 ± 74.55 ms | 24.30 ± 0.17 tok/s | 24.91 tok/s | 36.89 MB | Scalar FP32 Baseline |

### 1.3. Phase 1 — Compositional Arithmetic Convergence (v1.2.0-trace, 5 Fixed Seeds)
Evaluated across 5 fixed seeds (`42, 123, 456, 789, 999`) at step 6000 on CPU (2 threads, i3-1115G4), logged in [results/eval_fase1_bitnet_5semillas_results.json](results/eval_fase1_bitnet_5semillas_results.json):

| Metric | Phase 2b (Baseline) | **Phase 1 (BitNet QAT Schedule, v1.2.0)** | Delta |
| :--- | :---: | :---: | :---: |
| **Test-Comp Full Exact Match (Full-EM)** | $19.04\% \pm 22.73\%$ (Median: $8.75\%$) | **$90.29\% \pm 13.44\%$** (Median: **$95.21\%$**) | **+71.25 pp** |
| **Scratchpad EM ($P_w, P_{ms}$)** | $98.21\% \pm 1.01\%$ | **$100.00\% \pm 0.00\%$** (480/480 across 5 seeds) | **+1.79 pp** |
| **Isolated Digit Accuracy** | $88.20\% \pm 5.61\%$ | **$98.94\% \pm 1.58\%$** | **+10.74 pp** |
| **Train-200 Full-EM (without replacement)** | $24.90\% \pm 26.23\%$ | **$99.70\% \pm 0.27\%$** | **+74.80 pp** |
| **DEV Full-EM (108 cases)** | $21.67\% \pm 25.64\%$ | **$94.81\% \pm 10.07\%$** | **+73.14 pp** |
| **Test-Random Full-EM (240 cases)** | $19.58\% \pm 22.84\%$ | **$94.58\% \pm 8.18\%$** | **+75.00 pp** |
| **Test-Comp ECE Calibration** | *Not logged* | **$0.61\%$** (Stage 2: $1.22\%$) | **Well-calibrated** |

```text
[Seed  42] Test-Comp: EM = 94.17% (452/480) | SP-EM = 100.00% | ECE = 0.37% | DEV: EM =  98.15%
[Seed 123] Test-Comp: EM = 66.46% (319/480) | SP-EM = 100.00% | ECE = 2.01% | DEV: EM =  76.85%
[Seed 456] Test-Comp: EM = 98.96% (475/480) | SP-EM = 100.00% | ECE = 0.06% | DEV: EM = 100.00%
[Seed 789] Test-Comp: EM = 95.21% (457/480) | SP-EM = 100.00% | ECE = 0.35% | DEV: EM = 100.00%
[Seed 999] Test-Comp: EM = 96.67% (464/480) | SP-EM = 100.00% | ECE = 0.25% | DEV: EM =  99.07%
------------------------------------------------------------------------------------------------
Global Mean  : Test-Comp: EM = 90.29% ± 13.44% (95% Bootstrap CI: [78.04%, 97.29%])
Scratchpad EM: Test-Comp: EM = 100.00% ± 0.00% (480/480 across all 5 seeds)
```

*(Historical pre-registered v1.0.0 baseline: Test-Comp Full-EM $5.12\% \pm 4.88\%$, Scratchpad EM $81.88\% \pm 10.14\%$; see [results/eval_confirmatorio_5semillas_results.json](results/eval_confirmatorio_5semillas_results.json)).*

---

## 2. Quickstart & Reproduction

```bash
# 1. Create virtual environment & install package/dependencies
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Build standalone native C engine & kernels (GCC + OpenMP + AVX2, -Wall -Wextra -Werror -Wvla)
OMP_NUM_THREADS=2 make clean && make all

# 3. Run verification tests
OMP_NUM_THREADS=2 make test

# 4. Run interactive 2B local agent CLI (requires exported Phase 5 Paged BitCOS v1.1 .bin + TRTK v2)
OMP_NUM_THREADS=2 PYTHONPATH=. python3 scripts/trace_agent.py \
    --model checkpoints/bitnet_2b_phase5_v3_fp16.bin \
    --tokenizer checkpoints/bitnet_2b_phase5_v3_tok.bin --show-tools

# 5. Run standalone C LM inference (requires exported Paged BitCOS v1.1 .bin + BPE tokenizer)
./trace_lm --prompt "Once upon a time, a curious engineer" --temp 0.0 --max_tokens 30
./trace_lm --prompt "El algoritmo de inferencia profunda" --temp 0.7 --top_p 0.9 --rep_pen 1.15 --max_tokens 35

# 6. Local CPU pilot training for Two-Stage Causal Field (2 physical threads)
python train.py --steps 1000 --batch_size 32 --warmup_ratio 0.40 --device cpu
```

> [!NOTE]
> Binary checkpoints (`*.pt`, `*.bin`) are excluded via `.gitignore`. Checkpoints can be generated locally or tracked per release in [GitHub Releases](https://github.com/Miguel19x/Basic-Lite-TRACE/releases) (latest published release: `v1.3.0-trace`; `v1.0.0-trace` artifacts are historical and structurally incompatible with `v1.2.0+`).

---

## 3. Architecture Overview & Five Canonical Axes

```mermaid
%%{init: {'flowchart': {'subGraphTitleMargin': {'top': 10, 'bottom': 14}}}}%%
flowchart TD
    subgraph InputStage ["1. Input & Positional Encoding"]
        direction TB
        RawBytes["Raw Text / Input Stream"]:::input
        BytePatch["ASCII Bytes (260, Ph. 1–2) / BPE (4K–8K, Ph. 3)"]:::input
        AbacusLayer["Abacus Embedding (Ph. 1–2: U=0, D=1, C=2)"]:::input
        CombinedEmbed["Token & Positional Representations"]:::input
        RawBytes --> BytePatch
        RawBytes --> AbacusLayer
        BytePatch --> CombinedEmbed
        AbacusLayer --> CombinedEmbed
    end

    subgraph CoreTernary ["2. Resident Ternary Core (W1.58A8 — AVX2/FMA)"]
        direction TB
        SharedCore["BitLinear W1.58A8 Core (0 FP32 Weights)"]:::core
        PagedMoE["Phases 1–2: Ternary GQA (4:2) + Resident MoE"]:::core
        MLA["Phase 3: Ternary MLA (4x–15.75x KV) + FFN"]:::core
        SharedCore --> PagedMoE
        SharedCore --> MLA
    end

    subgraph TwoStageField ["3. Execution Heads & Output Contracts"]
        direction TB
        Stage1["Ph. 1–2 STAGE 1: Subtotals (pw, pms)"]:::causal
        CausalAnchor["Causal Anchor (Stop-Gradient detach)"]:::gate
        Stage2["Ph. 1–2 STAGE 2: Totals (watt, ms)"]:::causal
        OutputBytes["Fixed-Width Output (watt: 000 / ms: 000)"]:::causal
        LMHead["Phase 3: Tied LM Head (trace_lm, 214–237 tok/s)"]:::lm
        Stage1 --> CausalAnchor
        CausalAnchor --> Stage2
        Stage2 --> OutputBytes
    end

    subgraph MemoryHierarchy ["4. Physical Resource Managers"]
        direction TB
        PagePool["RAM Page Pool (O_DIRECT + pread)"]:::runtime
        PagedBitCOS[("Paged BitCOS v1.1 (4 KB NVMe)")]:::storage
        L1RAM["L1: Active RAM (INT8 / FP32 KV)"]:::runtime
        L2Latent["L2: Compressed Latents"]:::runtime
        L3SQLite[("L3: SQLite FTS5 Disk")]:::storage
        PagePool <--> PagedBitCOS
        L1RAM <--> L2Latent
        L2Latent <--> L3SQLite
    end

    CombinedEmbed --> SharedCore
    PagedMoE --> Stage1
    MLA --> LMHead
    PagedMoE <--> PagePool
    MLA <--> L1RAM

    classDef input fill:#0c4a6e,stroke:#38bdf8,stroke-width:2px,color:#f0f9ff
    classDef core fill:#3b0764,stroke:#a78bfa,stroke-width:2px,color:#f5f3ff
    classDef causal fill:#064e3b,stroke:#34d399,stroke-width:2px,color:#ecfdf5
    classDef gate fill:#78350f,stroke:#fbbf24,stroke-width:2px,color:#fef3c7
    classDef lm fill:#881337,stroke:#fb7185,stroke-width:2px,color:#ffe4e6
    classDef runtime fill:#1e293b,stroke:#94a3b8,stroke-width:2px,color:#f1f5f9
    classDef storage fill:#7c2d12,stroke:#fb923c,stroke-width:2px,color:#ffedd5

    style InputStage fill:#082f49,stroke:#38bdf8,stroke-width:1.5px,color:#e0f2fe
    style CoreTernary fill:#2e1065,stroke:#a78bfa,stroke-width:1.5px,color:#ede9fe
    style TwoStageField fill:#022c22,stroke:#34d399,stroke-width:1.5px,color:#d1fae5
    style MemoryHierarchy fill:#431407,stroke:#fb923c,stroke-width:1.5px,color:#ffedd5
```

### Core Pillars & Five Axes
1. **OS-Page-Aligned Binary Paging (`Paged BitCOS v1 / v1.1`):** 100% strict ternary weights $\{-1, 0, 1\}$ ([trace/layers/bitlinear.py](trace/layers/bitlinear.py)) executed directly from **4096-byte aligned pages** via `O_DIRECT` + `pread` and AVX2/FMA Add-Sub C kernels ([csrc/paged_dispatch.c](csrc/paged_dispatch.c), [csrc/paged_gemm_avx2.c](csrc/paged_gemm_avx2.c), [trace/serialization/paged_bitcos.py](trace/serialization/paged_bitcos.py)).
2. **I/O-Aware Paged MoE Routing:** Penalizes non-resident experts via $S(e) = U(e) - \lambda C_{\text{read}}(e) - \mu C_{\text{compute}}(e)$ with *buddy expert* fallback under strict latency budgets ([trace/modules/paged_moe.py](trace/modules/paged_moe.py)).
3. **Multi-Head Latent Attention (MLA) & 3-Tier Context Memory:** Joint KV latent compression ([trace/lm/mla.py](trace/lm/mla.py), **4×–8×** FP32, **15.75×** INT8 KV) paired with Active RAM, Compressed Latents, and SQLite FTS5 persistent storage ([trace/core/context_manager.py](trace/core/context_manager.py)).
4. **Compact Byte/BPE Tokenization:** Evolved from raw ASCII bytes (260 tokens, Phase 1–2) to a native C compact BPE tokenizer ([csrc/lm/trace_tokenizer.c](csrc/lm/trace_tokenizer.c), [trace/lm/tokenizer.py](trace/lm/tokenizer.py), 4K–8K vocabulary, 1:1 digit preservation, tied embeddings) in Phase 3.
5. **Abacus Embeddings & Two-Stage Causal Field:** Vectorized right-to-left decimal rank embeddings ([trace/layers/abacus.py](trace/layers/abacus.py)) + stop-gradient (`detach()`) causal anchoring ([trace/models/causal.py](trace/models/causal.py)) + Staged Warmup curriculum ([train.py](train.py)).

### Architecture Decision Record (ADR)

| Architectural Decision | Technical Rationale | Validated Advantage | Trade-Off |
| :--- | :--- | :--- | :--- |
| **Paged BitCOS v1 (4 KB)** | Direct `O_DIRECT` execution without inflating layers to FP32. | 1.58-bit weights; OS-page-aligned disk reads. | Requires matrix packing aligned to 4 KB multiples. |
| **I/O-Aware MoE Router** | Prevent PCIe/NVMe saturation from indiscriminate expert swaps. | Reduces physical disk transfers by favoring RAM-resident experts. | Requires tuning $\lambda_{\text{read}}$ and *buddy expert* fallbacks. |
| **Multi-Head Latent Attention** | Shrink active KV cache retained in working RAM. | 4×–15.75× KV RAM reduction (FP32 / INT8). | Adds linear decompression projection at inference. |
| **Abacus Embeddings** | Give ASCII numeric tokens explicit decimal place-value symmetry. | Boosts isolated digit accuracy from 60.5% to >81.9% (98.94% in v1.2). | Requires vectorized reverse cumulative rank indexing. |
| **Two-Stage Causal Field** | Eliminate Exact Match collapse under parallel factorization. | Scales Test-Comp Full-EM from 0% to 90.29% ± 13.44% (peak 98.96%). | Requires two forward passes at inference. |
| **Staged Warmup Curriculum** | Prevent noisy Stage 1 outputs from corrupting Stage 2 addition. | Stable convergence under scheduled sampling. | Requires calibrating warmup ratio ($40\%$ of steps). |

---

## 4. Repository Structure

```
.
├── .github/                                  # CI (Ubuntu + ASan/UBSan) & GitHub governance templates
├── csrc/                                     # Modular native C engine (O_DIRECT, AVX-512 VNNI/AVX2, OpenMP)
│   ├── lm/                                   # Autoregressive LM C engine (BPE v1/v2, MLA/GQA, INT8 KV, JSON PDA)
│   ├── paged_dispatch.{c,h}                  # Thread-safe scalar / AVX2 / AVX-512 dispatch for ternary GEMM
│   ├── paged_gemm_avx512.c / _avx2.c / _scalar.c # AVX-512 VNNI, AVX2 Add-Sub & portable C99 GEMM micro-kernels
│   ├── trace_loader.c / trace_causal.c       # 4 KB O_DIRECT loader & 2-stage causal CLI (trace_infer)
│   └── trace_infer.h / trace_math.h / paged_unpack.h
├── trace/                                    # Canonical Python package
│   ├── core/                                 # 3-tier context manager (RAM/Latent/SQLite FTS5) & types
│   ├── eval/                                 # Phase 4B 4-domain C1–C3 benchmark & Brier/ECE calibration
│   ├── layers/                               # Abacus, BitLinear W1.58A8, FFN, RMSNorm, RoPE, Embeddings
│   ├── lm/                                   # TRACELanguageModel, ternary MLA & GQA, config & BPE tokenizer
│   ├── modules/                              # Attention, PagedMoE & SharedResidentTernaryCore
│   ├── models/                               # TRACECausalModel (Two-Stage Causal Field)
│   ├── ops/                                  # ctypes bindings to libpaged_gemm.so & CPU ternary ops
│   ├── serialization/                        # Paged BitCOS v1 / v1.1 reader/writer (FP32/FP16/INT8 emb)
│   └── tir/                                  # Strict Sandbox, AST math calculator & offline SQLite L3 store
├── tools/                                    # Pure-Python streaming BitNet-2B -> Paged BitCOS v1.1 importer
├── scripts/ / notebooks/                     # LM corpus, DDP training, 2B PPL/4B runners & GPU notebooks
├── tests/                                    # 24 verification suites (285 tests: SIMD, GQA, BPE v2, TIR, JSON PDA)
├── docs/                                     # Benchmarks, provenance, SHA-256 + RFC 3161 (.tsr)
├── results/                                  # Confirmatory multi-seed JSONs & benchmark artifacts
├── pyproject.toml / requirements.txt / Makefile / ruff.toml
├── LICENSE.txt / LICENSE-EN.md               # Binding Source-Available license (ES) & reference (EN)
├── CONTRIBUTING.md / CODE_OF_CONDUCT.md / SECURITY.md / NOTICE.md / AUTHORS.md / CHANGELOG.md
└── THIRD_PARTY_NOTICES.md / licenses/        # Third-party open-source attributions (BSD-3, MIT, PD)
```

---

## 5. Collaboration Model, Licensing & Citation

### Collaboration Model (SQLite-Style 3-Channel Funnel)
Basic-Lite TRACE is published under a **Source-Available** license to enable rigorous scientific scrutiny, teaching, and legitimate technical evaluation while reserving commercial exploitation. Following an **SQLite-style governance model**, the core repository does not merge unsolicited external pull requests without a prior bilateral agreement, while offering **three active channels** (see [CONTRIBUTING.md](CONTRIBUTING.md)):

* **Community Hardware Benchmarks (Issues):** Run `make all` / `./trace_lm` on other CPUs (AMD Ryzen, Intel AVX-512, ARM64 / Apple Silicon) and share reproducible latency and RAM metrics.
* **Bug Reports & Technical Diagnostics (Issues):** Report defects or profile bottlenecks (e.g., cold-prefill optimization in `csrc/lm/trace_lm_infer.c`).
* **Core Team (Bilateral Agreement):** Looking for long-term collaborators in **C / SIMD / Linux Systems** and **ML Scaling (PyTorch)**. The best way to start is by opening a high-signal technical Issue or writing to `miguelaranguren19x@outlook.com`.

### Ownership, IP & Governance
* **Sole Author & Rights Holder:** Miguel19x (`miguelaranguren19x@outlook.com`)
* **License:** [LICENSE.txt](LICENSE.txt) (binding Spanish Source-Available license; research, teaching, and 30-day PoC with prior written notice; commercial/SaaS and commercial AI training/distillation reserved) · English reference translation: [LICENSE-EN.md](LICENSE-EN.md)
* **Governance & Policies:** [NOTICE.md](NOTICE.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [SECURITY.md](SECURITY.md) · [AUTHORS.md](AUTHORS.md) · [CHANGELOG.md](CHANGELOG.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
* **Provenance & Cryptographic Integrity:** [docs/PROVENANCE.md](docs/PROVENANCE.md) · [docs/RELEASE_MANIFEST.md](docs/RELEASE_MANIFEST.md) (external RFC 3161 timestamp: `docs/RELEASE_MANIFEST.md.tsr`) · [docs/AI_ASSISTANCE.md](docs/AI_ASSISTANCE.md)

### Citation & Commercial Licensing
```bibtex
@misc{miguel19x2026basiclitetrace,
  author = {Miguel19x},
  title = {Basic-Lite TRACE: Ternary Resident Architecture for Convergent Execution on Consumer CPUs},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/Miguel19x/Basic-Lite-TRACE}}
}
```

For **commercial licensing**, **30-day PoC start notifications**, or **custom C/SIMD deployment consulting**, contact **Miguel19x** at `miguelaranguren19x@outlook.com`.
