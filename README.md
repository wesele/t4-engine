# ⚡ T4Engine

<p align="center">
  <strong>Squeezing Every Last Drop of Silicon Out of Dual 70W NVIDIA Tesla T4 GPUs for Qwen3.5 &amp; Qwen4</strong>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Target-2×%20NVIDIA%20Tesla%20T4%20(sm__75)-76B900?style=flat-square&logo=nvidia" alt="Tesla T4" />
  <img src="https://img.shields.io/badge/Models-Qwen4--35B--A3B%20%7C%20Qwen3.5-6366F1?style=flat-square" alt="Qwen Models" />
  <img src="https://img.shields.io/badge/Runtime-.NET%2010%20%2B%20NVRTC%20CUDA-512BD4?style=flat-square&logo=dotnet" alt=".NET 10 + NVRTC" />
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-0EA5E9?style=flat-square" alt="Windows & Linux" />
  <img src="https://img.shields.io/github/v/release/wesele/t4-engine?style=flat-square&color=10B981" alt="Release" />
</p>

---

**T4Engine** is a from-scratch, zero-framework-dependency LLM inference engine engineered specifically for **NVIDIA Tesla T4 (`sm_75`, Turing)** GPUs and modern **Qwen** architectures (**Qwen4-35B-A3B MoE** with Gated DeltaNet, Sparse QSA, Hyper-Connections, PLE & MTP, plus **Qwen3.5**).

No Python. No PyTorch. No `llama.cpp`. Just a lean **.NET 10** host orchestrating **hand-crafted `sm_75` CUDA C++/PTX kernels** compiled at runtime via NVRTC — pushing two 2018-era 70W PCIe cards to **160+ tok/s sustained (173+ tok/s peak)** on a 35B-parameter MoE model with **307K context support**.

---

## 🔥 Headline Benchmarks (2× NVIDIA Tesla T4, TP=2)

| Model & Scenario | Prefill | Decode (Sustained) | Decode (Peak) | VRAM / GPU |
|---|---:|---:|---:|---:|
| **Qwen4-35B-A3B-UD-IQ4_XS** (MTP, multi-turn chat) | ~1,737 tok/s | **156.9 – 161.2 tok/s** | **173.2 tok/s** (`5.77 ms/tok`) | ~11.0 / 15.9 GB |
| **Qwen4-35B-A3B-UD-IQ4_XS** (8K–9K ctx, Sparse QSA active) | Live TTFT `0.17–0.41 s` | **130.8 – 131.2 tok/s** | **147.7 tok/s** | ~11.0 / 15.9 GB |
| **Qwen4-35B-A3B-UD-IQ4_XS** (long prompt, `--no-mtp`) | ~1,737 tok/s | ~72.5 tok/s | — | ~11.0 / 15.9 GB |
| **Qwen3.5-4B-Q4** (long prompt regression) | **~3,677 tok/s** | **108 – 115 tok/s** | — | < 3.0 GB |

> **Hardware Reality Check**: A single Tesla T4 has a 70W power envelope, 256-bit GDDR6 (300 GB/s theoretical, ~150–240 GB/s practical under short kernel bursts), **no NVLink**, **no BF16**, and **no FP8**. Hitting **173 tok/s** on a 35B hybrid-attention MoE model on two PCIe Gen3 T4s — even inside a non-P2P cloud container — means operating right up against the physical GDDR6 memory-bandwidth wall.

---

## 🎯 Why T4Engine Exists (and What It Means Relative to `llama.cpp`)

`llama.cpp` is an extraordinary universal engine — it runs hundreds of architectures across CPUs, Apple Silicon, Vulkan, ROCm, and every CUDA generation. That universality is its superpower, and also its exact performance ceiling on **Tesla T4 + Qwen4**:

1. **Turing (`sm_75`) is a unique microarchitecture**: No `cp.async`, no BF16, strict 70W TDP, and tiny L2 cache. Generic kernels tuned for Ampere/Hopper leave massive throughput on the table on T4 — or spill registers and throttle on power.
2. **Qwen4 is not a classic Transformer**: It fuses **Gated DeltaNet (GDN)** linear-time recurrence, **Sparse Query-Selective Attention (QSA)** with a Lightning Indexer, **4-stream Hyper-Connections (HC)**, **256-expert MoE** (`IQ4_XS` / `Q4_K`), **11.5 GB Per-Layer Embeddings (PLE)** streamed from host RAM, and an on-model **Multi-Token Prediction (MTP)** head. Executing this graph via generic operators explodes into thousands of tiny kernels, redundant quantizations, and host-GPU bubbles.
3. **Dual T4s have no NVLink**: Every layer requires two Tensor-Parallel AllReduces over PCIe. Generic NCCL or multi-stream barriers easily eat 3–5 ms per step on 16 KB payloads.

| Dimension | Generic Engine (`llama.cpp`) | **T4Engine** |
|---|---|---|
| **Design Goal** | Universal compatibility across all hardware & models | **Surgical specialization** for `2× Tesla T4 (sm_75)` × `Qwen3.5 / Qwen4` |
| **TP=2 Communication** | General multi-GPU split / NCCL overhead | **Zero-overhead P2P Push AllReduce** (direct VRAM posted writes) + **Host UVA F16** fallback |
| **Memory Layout** | Standard GGUF block layouts | Load-time **2-Plane repacking** (`Q8_0`, `Q6_K`, `Q4_0`) & **Lossless Interleaved INT8 `hcUp`** |
| **Speculative Decoding** | External draft model or generic loop | **Native Qwen4 MTP**: fused Catchup+Draft0, GPU graph capture, MoE-aware tiered confidence early-stop (`m ≤ 6`) |
| **Kernel Fusion & Launch** | General GGML op graph | **Full-step CUDA Graphs** + register-only sub-warp `Q8_1` fusion + fused block Top-2 argmax |
| **Host-Side Stack** | C/C++ build toolchain | Single self-contained **.NET 10** binary + runtime **NVRTC** compilation (Windows & Linux) |

**The takeaway**: `llama.cpp` proves *you can run anything anywhere*. **T4Engine proves that ubiquitous, low-cost 70W Tesla T4s can deliver datacenter-class 160+ tok/s interactive speed on frontier 35B MoE models** when every byte of GDDR6, every warp shuffle, and every PCIe transaction is co-designed for the silicon and the model.

---

## 🚀 The Optimization Journey: Approaching the 70W T4 Physics Wall

Every optimization in T4Engine is **100% mathematically lossless** (verified bit-for-bit on token IDs against unoptimized baselines) and validated via same-host per-kernel `T4_KPROF` A/B profiling.

### 1. Memory-Layout Co-Design (Feeding T4's 256-bit GDDR6)
- **2-Plane Quantized Repacking (`Q8_0`, `Q6_K`, `Q4_0`)**: Separates quantized nibbles/bytes from scales into coalesced 128-bit `uint4` loads for Turing's `dp4a` pipelines.
- **Lossless Interleaved INT8 `hcUp` Repacking**: All 84 `Q6_K` Hyper-Connection up-projection tensors (`[4H, 256]`) are unpacked once at load time into lossless `uint4[H, 2, 32]` + `__half2[H, 32]` (~189 MiB/GPU), paired with 8-thread sub-warp 4-way parallel kernels and **fused `_mixed` Q8_1 quantization** — eliminating 40+ standalone quantization launches and cutting `hcUp` + quant time by **-34.4%** (`2.321 ms → 1.522 ms/step`).
- **Host-Resident PLE Table**: Streams the 11.52 GB `per_layer_token_embd` table from pinned/RAM-preloaded host memory (or `mmap` via `T4_PLE_MMAP=1` for low-RAM hosts) without touching a single byte of precious 16 GB VRAM.

### 2. Native Qwen4 MTP Speculative Decoding at Warp Speed
- **Fused Catchup + Next Draft Step 0**: Eliminates reading `blk.40` (QSA + MoE + Shared) twice per step by fusing accepted-token KV catchup directly into the next round's Draft 0 inside captured CUDA Graphs (`m = 2..6`).
- **Extended `m ≤ 6` Small-Batch & MoE Expert Deduplication**: Scales `maxDraft` up to 5 with **MoE-aware tiered confidence early-stopping** (computed at zero extra cost from the top-1/top-2 logit margin).
- **Fused Draft LM Head Block Top-2 Argmax**: Collapses 497 KB of `_mtpLogits` global writes into 91 KB of L2-resident `(idx, top1, top2)` triples, cutting Draft LM Head + Argmax by **-10.1%** (`1.875 ms → 1.686 ms/step`).
- **Batched Async Rollback + Pinned Async `HtoD`**: Replaces 60+ synchronous host-driven `DtoD` state rollbacks (30× GDN + 30× Conv + PLE) with a single async `q4_rollback_states` kernel.

### 3. Dual-GPU PCIe Communication Without NVLink
- **Direct GPU-to-GPU P2P Push AllReduce**: Auto-detects PCIe P2P (`CanAccessPeer`), performs posted writes directly into the peer GPU's local VRAM inbox, and spins strictly on local GDDR6 — eliminating cross-PCIe read stalls.
- **Host UVA F16 Zero-Copy Fallback**: Automatically engages on non-P2P topologies (e.g., Windows TCC / virtualized containers), keeping 82 AllReduces/step down to `1.61 ms` total.

### 4. Register-Level Microarchitecture Tuning & Scientific A/B Discipline
- **Vectorized `float4` + Register-Only 8-Thread Sub-Warp Q8_1 Quantization**: Zero shared memory, pure `__shfl_xor_sync` reductions — slashing HC combine+norm by **-39%**.
- **Prefill Tensor Cores**: `mma`-accelerated Tensor Core MoE, Tensor Core Sparse QSA, Tensor Core Lightning Indexer, and overlapped dequantization push long-context prefill to **~1,737 tok/s** on Qwen4 and **~3,677 tok/s** on Qwen3.5.
- **Parallel TP=2 Loading**: Lock-free `RandomAccess.Read` + concurrent dual-GPU upload cuts cold model load time by **-42%** (`213 s → 120 s`).
- **Empirical Honesty**: Several plausible-sounding ideas (2-row/warp `Q5_K`, 260-block atomic-tail fused `hcDown`, 2-stage `Q8_0` AllReduce on 16 KB payloads) were A/B tested on real T4 silicon, measured to regress due to `sm_75` register spills or L2 atomic contention, and deliberately kept off by default.

> **Same-Host Profile Milestone (`T4_KPROF=1`, `m=4`, `T4_Q4_GRAPH=0`)**: Total GPU kernel time dropped from `25.673 ms/step` → **`23.493 ms/step`** (`-2.180 ms/step` in Round 2 alone, on top of Round 1's P2P/MTP/fusion gains), with 100% bit-identical token outputs.

---

## ✨ Features

- **Full OpenAI-Compatible HTTP Server (`serve`)**:
  - `GET /v1/models`
  - `POST /v1/chat/completions` — streaming & non-streaming, `stream_options.include_usage`, `tools` / `tool_calls` (including parallel & multi-turn tool replay), `reasoning_effort` / `--no-think`
  - `POST /v1/completions`
  - **Live Prefix & Multi-Turn KV/GDN Caching** — sub-second incremental TTFT even at 9K+ tokens
- **Up to 307,200 Token Context** (`--max-seq 307200`) on 2× 16 GB T4s
- **Cross-Platform**: Native **Windows (x64)** and **Linux (x64)** binaries, auto-discovering CUDA Driver (`nvcuda.dll` / `libcuda.so.1`), NVRTC, and cuBLAS (CUDA 12.x & 13.x)
- **Built-In Diagnostics**: `gpuinfo --p2p`, `gen`, `bench`, `benchgemm`, `T4_Q4_PROF=1`, `T4_MTP_PROF=1`, `T4_KPROF=1`

---

## 📦 Quick Start

### Prerequisites
- **GPU**: 1× or 2× NVIDIA GPU with CUDA Compute Capability ≥ `sm_75` (designed and tuned for **2× Tesla T4**)
- **CUDA Runtime**: NVIDIA Driver + CUDA Toolkit 12.x or 13.x (`nvrtc` + `cublas` + CUDA headers)
- **Models**: GGUF weights, e.g. `Qwen4-35B-A3B-UD-IQ4_XS` (both `00001-of-00002.gguf` and `00002-of-00002.gguf` in the same directory) or `Qwen-3.5-4B-Q4.gguf`

### Option 1: Download Prebuilt Release (No .NET SDK Required)

Grab the latest self-contained archive for **Windows (`t4engine-win-x64.zip`)** or **Linux (`t4engine-linux-x64.tar.gz`)** from [GitHub Releases](https://github.com/wesele/t4-engine/releases).

**Linux:**
```bash
tar -xzf t4engine-linux-x64.tar.gz
cd t4engine-linux-x64
./t4engine gpuinfo --p2p

# Start OpenAI API server on port 8080
T4_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf T4_PORT=8080 ./start_qwen4.sh
```

**Windows (PowerShell / CMD):**
```powershell
Expand-Archive t4engine-win-x64.zip -DestinationPath .\t4engine
cd .\t4engine
.\t4engine.exe gpuinfo --p2p

# Start OpenAI API server
.\t4engine.exe serve C:\models\qwen4\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
  --host 0.0.0.0 --port 8080 --tp 2 --max-seq 307200 --prefill-chunk 2048
```

### Option 2: Build from Source (.NET 10 SDK)

```bash
git clone https://github.com/wesele/t4-engine.git
cd t4-engine
dotnet build src/T4Engine/T4Engine.csproj -c Release
```

### CLI Generation & Benchmarking

```bash
# Qwen4-35B-A3B with MTP (TP=2)
t4engine gen /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --max-seq 8192 --prefill-chunk 2048 \
  --prompt "Explain why Turing sm_75 GPUs love dp4a." --max-tokens 256

# Disable MTP for baseline comparison
t4engine gen /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --no-mtp --max-seq 8192 --prompt-file prompt.txt --max-tokens 128
```

---

## ⚙️ Key Tuning & Profiling Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `T4_Q4_GRAPH` | `1` | Enable decode/verify CUDA Graph capture (`0` to disable) |
| `T4_MTP` | `1` | Enable native Multi-Token Prediction speculative decoding |
| `T4_MTP_CONF_THR` | `0.55` | Tier-1 MTP confidence early-stop margin threshold (`0` to disable) |
| `T4_MTP_EXT_THR` | `0.88` | Tier-2 threshold to extend `maxDraft` up to 5 |
| `T4_TP2_P2P` | `1` | Auto-enable Direct GPU-to-GPU P2P Push AllReduce when supported |
| `T4_HC_UP_I8` | `1` | Lossless interleaved INT8 `hcUp` + fused `_mixed` Q8_1 quantization |
| `T4_DRAFT_FUSE_ARGMAX` | `1` | Fused Draft LM Head block Top-2 argmax |
| `T4_PLE_MMAP` | `0` | Set `1` to `mmap` the 11.5 GB PLE table instead of preloading into RAM |
| `T4_Q4_PROF` | `0` | Print per-module prefill & decode timing breakdowns |
| `T4_MTP_PROF` | `0` | Print per-step MTP draft / verify / rollback breakdown |
| `T4_KPROF` | `0` | Per-kernel GPU timing breakdown (use with `T4_Q4_GRAPH=0`) |

---

## 🏗️ Architecture Overview

```text
src/T4Engine/
├── GGUF/          # Zero-copy GGUF parser & lock-free RandomAccess parallel loader
├── Native/        # Cross-platform CUDA Driver, NVRTC & cuBLAS P/Invoke bindings
├── Kernels/       # Hand-written sm_75 CUDA kernels (embedded & compiled via NVRTC)
│   ├── qwen4.cu   #   HC, MoE dedup, QSA, Lightning Indexer, MTP, P2P/UVA AllReduce
│   ├── gdn.cu     #   Gated DeltaNet recurrence & chunked prefill kernels
│   ├── gemv.cu    #   2-plane dp4a GEMV (Q4_0 / Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS)
│   ├── gemm.cu    #   Turing Tensor Core GEMM & MoE prefill kernels
│   ├── dequant.cu #   Overlapped dequantization kernels
│   └── fwd.cu     #   Norms, RoPE, softmax, argmax & fused helpers
├── Inference/     # Qwen4Engine, Tp2Qwen4Engine, Qwen3.5 Engine, HostPleTable, WeightStore
├── Tokenization/  # Fast BPE tokenizer & Qwen chat/tool-calling templates
└── Server/        # OpenAI-compatible HTTP/SSE server with live prefix caching
```

---

## 🤝 Contributing & License

Issues, benchmarks on other Turing/Ampere cards, and PRs are welcome.  
If this project helps you turn old Tesla T4s into blazing-fast Qwen inference nodes, consider giving it a ⭐!
