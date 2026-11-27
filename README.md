# hy4-fastattn-requant

Surgical dense-tensor requantizer for **`Xylolabs/Hy4-flash-GGUF` (`Q4_K_M`)** targeting [`franzmoca/hy4-gufo-extension`](https://github.com/franzmoca/hy4-gufo-extension) on AMD Strix Halo (`gfx1151`).

> **Status / Scope:** Fast (~2–3 min) local requantizer to reduce the dense-weight decode bandwidth bottleneck in `Q4_K_M` while staying 100% compatible with `hy4-gufo-extension` (which uses `Q8_0`/`Q6_K`/`Q4_K` trunk kernels and an `FP8 E4M3` Engram shard). Upstream `llama.cpp` support landed in [PR #32960](https://github.com/ggml-org/llama.cpp/pull/32960); once broad community BF16 + imatrix `Q4_K`/`Q6_K` GGUFs arrive, this tool can be re-evaluated or retired.

---

## Why?

In `Xylolabs/Hy4-flash-GGUF` (`Hy4-flash-Q4_K_M-00001-of-00002.gguf`, 97.81 GB):
- `Q8_0` + `F16` tensors make up only **7.9%** of shard 1 (7.70 GB),
- yet they account for **70.1% of active per-token weight traffic** during decode (**7.21 of 10.29 GB/tok**; `attn_gate` + `attn_output` alone are 3.85 GB/tok).

`hy4-requant` downcasts only **335 dense projections** in shard 1 from `Q8_0`/`F16` into `Q6_K`/`Q4_K`/`Q8_0` using `llama.cpp`'s official `libggml-base.so` quantization routines. All **~89.8 GB of routed MoE experts**, `wk_b`/`wv_b` (`Q8_0`), `token_embd` (`Q8_0`), norms, metadata, and **shard 2** remain completely untouched.

### Presets

| Preset | Dense Projections (335 tensors) | `output.weight` | Shard 1 Size | Active Traffic | Recommendation |
|---|---|---|---:|---:|---|
| **`q6q6`** *(default)* | **All 335** (`attn_{gate,output,q_b}`, `shexp`, dense/routed FFN) → **`Q6_K`** | `Q8_0` | **96.18 GB** *(−1.64 GB)* | **8.65 GB/tok** | **Recommended daily driver** — closest to original quality with solid speedup |
| **`q4q6`** *(optional)* | SWA `attn_{gate,output}` + `shexp` → `Q4_K`; Sparse `attn_{gate,output}` + `attn_q_b` + dense/routed FFN → `Q6_K` | `Q8_0` | **95.25 GB** *(−2.57 GB)* | **7.72 GB/tok** | **Max speed** — fastest reliable preset, higher KLD than `q6q6` |
| `q4q4` *(experimental)* | All 335 dense projections → `Q4_K` | `Q8_0` | 94.80 GB *(−3.01 GB)* | 7.28 GB/tok | Benchmarking only (higher KLD) |
| `q4q4-max` *(experimental)* | `q4q4` + `attn_q_a`, `attn_kv_a_mqa`, `engram_kv` → `Q4_K` (423 tensors) | `Q8_0` | 94.65 GB *(−3.16 GB)* | 7.12 GB/tok | Benchmarking only (highest KLD) |

In all presets, routed MoE experts, `attn_k_b`, `attn_v_b`, `token_embd`, norms, and shard 2 (`FP8 E4M3` Engram) are kept intact for `hy4-gufo-extension` + DFly2 compatibility.

---

## Measured Results (Quality & Speed)

### 1. Quality — 6-Language Post-Cutoff KLD (vs. Original `Q4_K_M`)

Measured with `llama-perplexity` from `llama.cpp` `master` ([PR #32960](https://github.com/ggml-org/llama.cpp/pull/32960)) on **36 brand-new Wikipedia articles created Nov 20–26, 2026** (post-cutoff after Hy4-flash release on Nov 16) across **6 languages** (`en`, `fr`, `de`, `es`, `it`, `fi`; `c=512`, 10 chunks/lang = **15,360 scored tokens total**; self-KLD check `0.00000` / `100.00%` Top-1):

| Variant | Traffic | EN KLD | FR KLD | DE KLD | ES KLD | IT KLD | FI KLD | **Mean KLD** | **Mean Top-1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`q6q6` (plain, default)** | **8.65 GB/tok** | **0.1835** | **0.1790** | **0.2488** | **0.2010** | 0.1556 | 0.2803 | **0.2081** | **87.97%** |
| `q6q6` + `--imatrix` | 8.65 GB/tok | 0.2114 | 0.1954 | 0.2852 | 0.2150 | **0.1378** | **0.2544** | 0.2165 | 87.83% |
| `q4q6` + `--imatrix` | 7.72 GB/tok | 0.3185 | 0.3022 | 0.3551 | 0.3142 | 0.2309 | 0.3899 | 0.3185 | 83.96% |
| `q4q6` (plain) | 7.72 GB/tok | 0.3178 | 0.3398 | 0.3889 | 0.3029 | 0.2425 | 0.4142 | 0.3344 | 83.61% |
| `q4q4` + `--imatrix` | 7.28 GB/tok | 0.4050 | 0.4764 | 0.5112 | 0.4120 | 0.3188 | 0.5007 | 0.4374 | 81.54% |
| `q4q4-max` + `--imatrix` | 7.12 GB/tok | 0.4224 | 0.4733 | 0.5122 | 0.4541 | 0.3423 | 0.4949 | 0.4499 | 80.95% |

**Notes on interpreting these numbers:**
- **Routing-sensitivity baseline:** Because Hy4-flash uses Top-8-of-512 MoE routing plus 4 hyper-connection streams, even tiny numerical perturbations produce a ~`0.12–0.15` KLD floor (e.g., flash-attention on vs. off in BF16 already shows >`0.11` KLD). With `q6q6`, mean OOD perplexity stays virtually identical to original `Q4_K_M` across all 6 languages while cutting KLD by ~38% compared to `q4q6`.
- **Optional `--imatrix` support:** The tool includes `--imatrix FILE.gguf` so users can experiment with custom or future broad multilingual importance matrices. In our 6-language post-cutoff European Wikipedia eval, plain `q6q6` (without imatrix) delivered the lowest overall KLD (`0.2081`) and cleanest OOD perplexity — consistent with `Q6_K` already having very small quantization error — while `q4q6` saw a modest KLD improvement (`0.3344 → 0.3185`) with imatrix weighting. Accordingly, plain `--preset q6q6` is the default.

### 2. Speed — Gufo on AMD Strix Halo (`gfx1151`, 128 GB UMA, ~256 GB/s)

Measured with `hy4-gufo-extension` (`-c 524288`, `--mmproj`, `temperature=0`, 256 tokens across `code`, `prose`, and `de_think` prompts):

| Model | Plain Mean | Plain (`code` / `prose` / `de_think`) | **DFly2 Mean (`d=7`)** | DFly2 (`code` / `prose` / `de_think`) | DFly2 Accept |
|---|---:|---|---:|---|---:|
| `Orig Q4_K_M` | 19.23 tok/s | 18.80 / 19.43 / 19.47 | 27.59 tok/s | 30.89 / 24.64 / 27.23 | 64.8% |
| **`q6q6` (default)** | **22.44 tok/s** *(+16.7%)* | 22.34 / 22.48 / 22.50 | **29.03 tok/s** *(+5.2%)* | **32.75** / 27.06 / 27.27 | **63.2%** |
| **`q4q6`** | **24.45 tok/s** *(+27.1%)* | 24.40 / 24.47 / 24.48 | **30.39 tok/s** *(+10.1%)* | 32.34 / 30.03 / 28.79 | 61.8% |

*(For the earlier mirrored ABCCBA benchmark of `q4q6` vs. `Orig Q4_K_M` including 16K context depth and VRAM delta, see [gufo-org/gufo#1296](https://github.com/gufo-org/gufo/discussions/1296#discussioncomment-19850061).)*

---

## Prerequisites

- Linux `x86_64` with `g++` (C++17 + OpenMP)
- A compiled `libggml-base.so` from any recent `llama.cpp` build
- `Xylolabs/Hy4-flash-GGUF` (`Q4_K_M`, shards 1 & 2) + ~97 GB free disk space for the rewritten shard 1

---

## Build & Usage

### 1. Build (and run self-test)

```bash
git clone https://github.com/accemlcc/hy4-fastattn-requant.git
cd hy4-fastattn-requant

# Point build.sh to any directory containing libggml-base.so from llama.cpp:
./build.sh /path/to/llama.cpp/build/bin
```

`build.sh` compiles `hy4-requant` with `-O3 -fopenmp` and immediately runs `./hy4-requant --test` to verify both plain and imatrix-weighted `Q8_0`/`Q6_K`/`Q4_K` round-trip RMS errors.

### 2. Requantize shard 1 (~2–3 minutes on NVMe)

**Recommended default (`q6q6`):**
```bash
cd /path/to/hy4-models-xylo

/path/to/hy4-fastattn-requant/hy4-requant \
  Hy4-flash-Q4_K_M-00001-of-00002.gguf \
  Hy4-flash-Q4_K_M-fastattn-q6q6-00001-of-00002.gguf
```

**Optional presets & imatrix:**
```bash
# Maximum speed preset (q4q6, previous default):
/path/to/hy4-fastattn-requant/hy4-requant --preset q4q6 \
  Hy4-flash-Q4_K_M-00001-of-00002.gguf \
  Hy4-flash-Q4_K_M-fastattn-q4q6-00001-of-00002.gguf

# Optional importance-matrix weighting (works with any preset):
/path/to/hy4-fastattn-requant/hy4-requant --preset q4q6 \
  --imatrix /path/to/imatrix.gguf \
  Hy4-flash-Q4_K_M-00001-of-00002.gguf \
  Hy4-flash-Q4_K_M-i-fastattn-q4q6-00001-of-00002.gguf
```

The original `Hy4-flash-Q4_K_M-00001-of-00002.gguf` is only opened read-only and never modified.

### 3. Symlink shard 2 (relative symlink so it also works in Podman/Docker)

```bash
ln -sfn Hy4-flash-Q4_K_M-00002-of-00002.gguf \
        Hy4-flash-Q4_K_M-fastattn-q6q6-00002-of-00002.gguf
```

### 4. Serve with `hy4-gufo-extension`

```bash
gufo serve llm \
  -m Hy4-flash-Q4_K_M-fastattn-q6q6-00001-of-00002.gguf \
  --mmproj mmproj-Hy4-flash-BF16.gguf \
  --dfly-model /path/to/hy4-dfly/model-00148-of-00148.safetensors \
  --dfly-draft-tokens 7 \
  -c 524288 \
  --stall-timeout-ms 120000
```

---

## Verification Notes

- Only the selected dense tensors are changed; all GGUF KV metadata bytes are copied verbatim.
- Expected output summary from `hy4-requant`:
  - **`q6q6` (default):** `GGUF v3 [preset=q6q6]: 1379 tensors, 335 requantized, payload 97.81 GB -> 96.17 GB (delta -1.64 GB)`
  - **`q4q6`:** `GGUF v3 [preset=q4q6]: 1379 tensors, 335 requantized, payload 97.81 GB -> 95.24 GB (delta -2.57 GB)`
- When `--imatrix` is passed, `hy4-requant` prints exact tensor match coverage (`imatrix coverage: X/Y requantized tensors matched`) and falls back cleanly to unweighted quantization for any unmatched tensor.

## License

MIT — see [LICENSE](LICENSE).
