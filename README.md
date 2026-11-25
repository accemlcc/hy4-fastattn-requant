# hy4-fastattn-requant

Surgical dense-tensor requantizer for **`Xylolabs/Hy4-flash-GGUF` (`Q4_K_M`)** targeting [`franzmoca/hy4-gufo-extension`](https://github.com/franzmoca/hy4-gufo-extension) on AMD Strix Halo (`gfx1151`).

> **Status / Scope:** This is a provisional, fast (~2 min) workaround to remove the dense-weight bandwidth bottleneck in Xylolabs' `Q4_K_M` while upstream [`llama.cpp` PR #32517](https://github.com/ggml-org/llama.cpp/pull/32517) and proper BF16 + imatrix community quants (e.g. Unsloth / Bartowski) are pending.

---

## Why?

In `Xylolabs/Hy4-flash-GGUF` (`Hy4-flash-Q4_K_M-00001-of-00002.gguf`, 97.81 GB):
- `Q8_0` + `F16` tensors make up only **7.9%** of shard 1 (7.70 GB),
- yet they account for **70.1% of active per-token weight traffic** during decode (**7.21 of 10.29 GB/tok**; `attn_gate` + `attn_output` alone are 3.85 GB/tok).

`hy4-requant` downcasts only **335 dense projections** in shard 1 from `Q8_0`/`F16` into `Q4_K`/`Q6_K`/`Q8_0` using `llama.cpp`'s official `libggml-base.so` quantization routines. All **~89.8 GB of routed MoE experts**, `wk_b`/`wv_b` (`Q8_0`), `token_embd` (`Q8_0`), norms, metadata, and **shard 2** remain completely untouched.

### Exact Tensor Mapping

| Tensor(s) | Original | Target | Notes |
|---|---|---|---|
| `output.weight` | `F16` | `Q8_0` | Allows DFly2 to reuse `output.weight` directly (−394 MB VRAM) |
| `attn_gate.weight`, `attn_output.weight` (sparse layers `0,1,5,9,13,17,21,25,29,33,37,41`) | `Q8_0` | `Q6_K` | Higher precision on sparse/kpool layers |
| `attn_gate.weight`, `attn_output.weight` (remaining 32 SWA layers) | `Q8_0` | `Q4_K` | Biggest decode bandwidth win |
| `attn_q_b.weight` | `Q8_0` | `Q6_K` | Preserves query projection accuracy |
| `ffn_{gate,up,down}_shexp.weight` | `Q8_0` | `Q4_K` | Shared expert projections |
| `ffn_routed_{up,down}.weight`, `ffn_{gate,up,down}.weight` | `Q8_0` | `Q6_K` | Dense FFN layers |
| Routed MoE experts, `attn_k_b`, `attn_v_b`, `token_embd`, norms, shard 2 | unchanged | unchanged | Required `Q8_0` tensors kept intact for `hy4-gufo-extension` + DFly2 |

Result on shard 1: **97.81 GB → 95.25 GB** (**−2.57 GB/tok** active weight traffic, **−2.9 GiB** VRAM).

---

## Measured Results (Mirrored ABCCBA Benchmark)

Tested on **AMD Strix Halo (`gfx1151`, 128 GB unified memory, ~256 GB/s)** with `hy4-gufo-extension` (`v0.2.0` / Gufo `0a473eb`), `-c 524288`, `--mmproj`, and DFly2 drafter (see full report in [gufo-org/gufo#1296](https://github.com/gufo-org/gufo/discussions/1296#discussioncomment-19850061)):

| Benchmark | Orig `Q4_K_M` (`d=7`) | `fastattn` (`d=7`) | Delta |
|---|---:|---:|---:|
| `greedy_code` | 28.74 tok/s | **34.61 tok/s** | **+20.4%** |
| `greedy_prose` | 21.83 tok/s | **27.79 tok/s** | **+27.3%** |
| `think_de_tech` | 21.20 tok/s | **26.13 tok/s** | **+23.2%** |
| `think_code` | 24.69 tok/s | **28.64 tok/s** | **+16.0%** |
| `depth16k_think` | 27.41 tok/s | **28.87 tok/s** | **+5.3%** |
| **Geomean** | **24.60 tok/s** | **29.08 tok/s** | **+18.2%** |
| Mean verify time | 75.4 ms | **58.3 ms** | **−22.7%** |
| VRAM (`c=524288` + mmproj + DFly2) | 110.6 GiB | **107.6 GiB** | **−2.9 GiB** |

---

## Prerequisites

- Linux `x86_64` with `g++` (C++17 + OpenMP)
- A compiled `libggml-base.so` from any recent `llama.cpp` build
- `Xylolabs/Hy4-flash-GGUF` (`Q4_K_M`, shards 1 & 2) + ~96 GB free disk space for the rewritten shard 1

---

## Build & Usage

### 1. Build (and run self-test)

```bash
git clone https://github.com/accemlcc/hy4-fastattn-requant.git
cd hy4-fastattn-requant

# Point build.sh to any directory containing libggml-base.so from llama.cpp:
./build.sh /path/to/llama.cpp/build/bin
```

`build.sh` compiles `hy4-requant` with `-O3 -fopenmp` and immediately runs `./hy4-requant --test` to verify the `Q8_0`/`Q6_K`/`Q4_K` round-trip RMS errors.

### 2. Requantize shard 1 (~1–2 minutes on NVMe)

```bash
cd /path/to/hy4-models-xylo

/path/to/hy4-fastattn-requant/hy4-requant \
  Hy4-flash-Q4_K_M-00001-of-00002.gguf \
  Hy4-flash-Q4_K_M-fastattn-00001-of-00002.gguf
```

The original `Hy4-flash-Q4_K_M-00001-of-00002.gguf` is only opened read-only and never modified.

### 3. Symlink shard 2 (relative symlink so it also works in Podman/Docker)

```bash
ln -sfn Hy4-flash-Q4_K_M-00002-of-00002.gguf \
        Hy4-flash-Q4_K_M-fastattn-00002-of-00002.gguf
```

### 4. Serve with `hy4-gufo-extension`

```bash
gufo serve llm \
  -m Hy4-flash-Q4_K_M-fastattn-00001-of-00002.gguf \
  --mmproj mmproj-Hy4-flash-BF16.gguf \
  --dfly-model /path/to/hy4-dfly/model-00148-of-00148.safetensors \
  --dfly-draft-tokens 7 \
  -c 524288 \
  --stall-timeout-ms 120000
```

---

## Verification Notes

- Only 335 dense tensors are changed; all GGUF KV metadata bytes are copied verbatim.
- You can verify the expected output summary printed by `hy4-requant`:
  `335 requantized, payload 97.81 GB -> 95.24 GB (delta -2.57 GB)`.
- Because this requantizes `Q8_0`/`F16` without an importance matrix (`imatrix`), once [`llama.cpp` PR #32517](https://github.com/ggml-org/llama.cpp/pull/32517) lands and community `imatrix.gguf` files are available, an imatrix-weighted variant (`i-fastattn`) can be built by swapping `quantize_row_q*_K_ref` for `quantize_q*_K(..., imatrix)`.

## License

MIT — see [LICENSE](LICENSE).
