# ⚡ T4Engine

<p align="center">
  <strong>把两张 70W NVIDIA Tesla T4 压榨到物理极限的 Qwen3.5 / Qwen4 专属推理引擎</strong>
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

**T4Engine** 是一款从零编写、零外部推理框架依赖的高性能大语言模型推理引擎，专为 **NVIDIA Tesla T4 (`sm_75`, Turing)** 与新一代 **Qwen** 架构（**Qwen4-35B-A3B MoE** —— 含 Gated DeltaNet、Sparse QSA、Hyper-Connections、PLE 与 MTP；以及 **Qwen3.5**）深度定制。

没有 Python，没有 PyTorch，没有 `llama.cpp`。仅靠精简的 **.NET 10** 宿主驱动运行时 NVRTC 编译的**手写 `sm_75` CUDA C++/PTX 内核**，让两张诞生于 2018 年的 70W PCIe 老将，在 35B MoE 模型与 **307K 超长上下文** 下跑出 **持续 160+ tok/s（峰值 173+ tok/s）** 的惊人速度。

---

## 🔥 实测性能成绩单（2× NVIDIA Tesla T4，TP=2）

| 模型与场景 | Prefill | Decode（持续均值） | Decode（峰值） | 单卡显存占用 |
|---|---:|---:|---:|---:|
| **Qwen4-35B-A3B-UD-IQ4_XS**（MTP，多轮对话） | ~1,737 tok/s | **156.9 – 161.2 tok/s** | **173.2 tok/s**（`5.77 ms/tok`） | ~11.0 / 15.9 GB |
| **Qwen4-35B-A3B-UD-IQ4_XS**（8K–9K 上下文，稀疏 QSA 激活） | Live TTFT `0.17–0.41 s` | **130.8 – 131.2 tok/s** | **147.7 tok/s** | ~11.0 / 15.9 GB |
| **Qwen4-35B-A3B-UD-IQ4_XS**（长 Prompt，`--no-mtp`） | ~1,737 tok/s | ~72.5 tok/s | — | ~11.0 / 15.9 GB |
| **Qwen3.5-4B-Q4**（长 Prompt 回归基准） | **~3,677 tok/s** | **108 – 115 tok/s** | — | < 3.0 GB |

> **硬件物理现实**：单张 Tesla T4 只有 **70W TDP**、256-bit GDDR6（理论带宽 300 GB/s，短核突发实效约 150–240 GB/s），**没有 NVLink、没有 BF16、没有 FP8**。在两张 PCIe Gen3 T4 上（甚至是在无 P2P 的云端容器里）将 35B 混合注意力 MoE 模型推到 **173 tok/s**，意味着每一帧推理都已经贴紧 GDDR6 显存带宽的物理极限。

---

## 🎯 为什么要造 T4Engine？（以及它相对于 `llama.cpp` 的意义）

`llama.cpp` 是开源界极其伟大的通用推理基石——它横跨 CPU、Apple Silicon、Vulkan、ROCm 以及几乎所有 CUDA 架构，支持数百种模型。但**通用性本身，恰恰也是它在「Tesla T4 × Qwen4」这一组合上的性能天花板**：

1. **Turing (`sm_75`) 是一块脾气独特的芯片**：没有 `cp.async`，没有原生 BF16，功耗墙死锁 70W，L2 Cache 很小。面向 Ampere/Hopper 调优的通用内核在 T4 上往往既吃不满 `dp4a` / Turing Tensor Core，又容易因寄存器溢出和功耗墙降频。
2. **Qwen4 不是传统的 Dense Transformer**：它把 **Gated DeltaNet (GDN)** 线性循环注意力、带 Lightning Indexer 的 **稀疏注意力 (QSA)**、**4 路 Hyper-Connections (HC)**、**256 专家 MoE (`IQ4_XS` / `Q4_K`)**、**11.5 GB 宿主内存 PLE 表** 以及 **内置 Multi-Token Prediction (MTP)** 融为一体。用通用算子图去逐个执行，会瞬间碎裂成上千次小核启动、反复的量化/反量化读写和大量 CPU-GPU 气泡。
3. **双卡 T4 没有 NVLink**：每层需要两次 TP=2 AllReduce 跨越 PCIe。通用 NCCL 或多流同步在 16 KB 小包上极易白白吞掉每步 3–5 ms。

| 维度 | 通用引擎（`llama.cpp`） | **T4Engine** |
|---|---|---|
| **设计哲学** | 全平台、全架构的极致通用性 | 面向 **`2× Tesla T4 (sm_75)` × `Qwen3.5 / Qwen4`** 的外科手术级专精 |
| **双卡 TP=2 通信** | 通用多卡切分 / NCCL 通信开销 | **零中转 P2P Push AllReduce**（直写对端显存）+ **Host UVA F16** 自动回退 |
| **权重显存布局** | 标准 GGUF 块布局 | 加载期 **2-Plane 重排**（`Q8_0`/`Q6_K`/`Q4_0`）+ **无损交错 INT8 `hcUp`** |
| **投机解码** | 外挂小模型或通用校验循环 | **原生 Qwen4 MTP**：融合 Catchup+Draft0、全图捕获、MoE 感知分级置信度早停（`m ≤ 6`） |
| **算子融合与调度** | 通用 GGML 算子图 | **整步 CUDA Graph** + 零共享内存 sub-warp `Q8_1` 融合量化 + Block 级 Top-2 Argmax |
| **部署与构建** | C/C++ 编译链 | 独立自包含 **.NET 10** 二进制 + 运行时 **NVRTC** 编译（Windows & Linux 双平台） |

**核心意义**：`llama.cpp` 证明了 *任何硬件都能跑大模型*；而 **T4Engine 证明了廉价、随处可见的 70W Tesla T4，只要把每一字节 GDDR6 访存、每一次 warp shuffle 和每一次 PCIe 事务与 Qwen 架构深度协同设计，同样能跑出媲美高端数据中心卡的 160+ tok/s 流畅交互体验。**

---

## 🚀 优化演进之路：一步步逼近 70W T4 物理墙

T4Engine 的每一项优化都坚持 **100% 数学无损**（与基线逐 token bit-exact 一致），并在同机通过逐核 `T4_KPROF` A/B 实测验证。

### 1. 显存布局协同设计（喂饱 T4 的 256-bit GDDR6）
- **2-Plane 量化重排（`Q8_0`、`Q6_K`、`Q4_0`）**：将量化数据与缩放因子分离重排，实现 128-bit `uint4` 合并访存，满速喂给 Turing `dp4a` 流水线。
- **无损交错 INT8 `hcUp` 重打包**：初始化时将全部 84 个 `Q6_K` `hcUp` 权重（`[4H, 256]`）无损解包为 `uint4[H, 2, 32]` + `__half2[H, 32]`（约 189 MiB/卡），配合 8 线程 sub-warp 4 路并行与 **Attn 尾部融合 `_mixed` Q8_1 量化**，直接消灭 40+ 次独立量化核启动，`hcUp` + 量化耗时暴降 **-34.4%**（`2.321 ms → 1.522 ms/step`）。
- **主机内存常驻 PLE 表**：将 11.52 GB 的 `per_layer_token_embd` 放在主机内存（支持预加载或 `T4_PLE_MMAP=1` 内存映射），不占宝贵的 16 GB 显存一字节。

### 2. 原生 Qwen4 MTP 投机解码全链路融合
- **融合 MTP Catchup 与下轮 Draft Step 0**：彻底消除每步将 `blk.40`（QSA + MoE + Shared）完整读两遍的浪费，将已接受 token 的 KV 补算与新一轮 Draft 0 合并进单次 CUDA Graph 执行（`m = 2..6`）。
- **扩展至 `m ≤ 6` + MoE 专家去重 + 分级置信度早停**：将 `maxDraft` 扩展至 5，在 Argmax 时零成本顺手计算 top-1/top-2 logit 边际差值，实现 MoE 感知的动态早停。
- **Draft LM Head 融合 Block Top-2 Argmax**：把 497 KB 的 `_mtpLogits` 全局显存写回压缩为 91 KB L2 驻留三元组，Draft LM Head + Argmax 提速 **-10.1%**（`1.875 ms → 1.686 ms/step`）。
- **单核异步回滚 + Pinned Async `HtoD`**：用 1 个 `q4_rollback_states` 异步核替代 60+ 次同步宿主 `DtoD` 回滚（30 层 GDN + 30 层 Conv + PLE）。

### 3. 无 NVLink 双卡 PCIe 通信极限压榨
- **Direct GPU-to-GPU P2P Push AllReduce**：启动时自动探测 PCIe P2P（`CanAccessPeer`），通过 posted write 直写对端显存 inbox，本卡仅在本地 GDDR6 自旋等待，彻底消灭跨 PCIe 读延迟。
- **Host UVA F16 零拷贝自动回退**：在无 P2P 拓扑（如部分 Windows TCC 或虚拟化云容器）下自动无缝回退，82 次/步 AllReduce 总耗时控制在 `1.61 ms`。

### 4. 寄存器级微架构调优与科学 A/B 实测
- **`float4` 向量化 + 寄存器级 8 线程 Sub-Warp Q8_1 量化**：零共享内存，纯 `__shfl_xor_sync` 归约，HC combine+norm 提速 **-39%**。
- **Prefill 全线 Tensor Core 化**：Tensor Core MoE + Tensor Core 稀疏 QSA + Tensor Core Lightning Indexer + 反量化重叠，将长文本 Prefill 推至 Qwen4 **~1,737 tok/s**、Qwen3.5 **~3,677 tok/s**。
- **TP=2 并行冷加载**：无锁 `RandomAccess.Read` + 双卡并发上传，模型冷启动提速 **-42%**（`213 s → 120 s`）。
- **以实测为准的工程克制**：我们对多个“理论上更快”的方案（如 2-row/warp `Q5_K`、260-block 原子尾融合 `hcDown`、16 KB 小包两阶段 `Q8_0` AllReduce）都在真机 T4 上做了同机 A/B 实测；发现其在 `sm_75` 上触发寄存器溢出或 L2 atomic 争用后，果断回退或默认关闭，只保留真实提速的内核。

> **同机实测里程碑（`T4_KPROF=1`, `m=4`, `T4_Q4_GRAPH=0`）**：单步 GPU 内核总耗时从 `25.673 ms/step` 进一步压低至 **`23.493 ms/step`**（仅第二轮优化再省 `-2.180 ms/step`，叠加第一轮 P2P/MTP/融合收益），输出 token 100% 逐位一致。

---

## ✨ 核心特性

- **完整 OpenAI 兼容 HTTP 服务（`serve`）**：
  - `GET /v1/models`
  - `POST /v1/chat/completions` — 支持流式 / 非流式、`stream_options.include_usage`、`tools` / `tool_calls`（含并行与多轮工具回放）、`reasoning_effort` / `--no-think`
  - `POST /v1/completions`
  - **Live 前缀缓存与多轮 KV/GDN 快照复用** — 9K+ 长上下文多轮增量 TTFT 低至亚秒级
- **最高 307,200 Token 上下文**（`--max-seq 307200`），两张 16 GB T4 轻松承载
- **Windows / Linux 双平台原生支持**：自动探测 CUDA 驱动（`nvcuda.dll` / `libcuda.so.1`）、NVRTC 与 cuBLAS（兼容 CUDA 12.x / 13.x）
- **内置性能分析工具**：`gpuinfo --p2p`、`gen`、`bench`、`benchgemm`、`T4_Q4_PROF=1`、`T4_MTP_PROF=1`、`T4_KPROF=1`

---

## 📦 快速开始

### 环境要求
- **GPU**：1× 或 2× 支持 `sm_75` 及以上的 NVIDIA GPU（专为 **2× Tesla T4** 深度调优）
- **CUDA 环境**：NVIDIA 驱动 + CUDA Toolkit 12.x 或 13.x（需包含 `nvrtc`、`cublas` 及 CUDA 头文件）
- **模型权重**：GGUF 格式，例如 `Qwen4-35B-A3B-UD-IQ4_XS`（将 `00001-of-00002.gguf` 与 `00002-of-00002.gguf` 置于同一目录）或 `Qwen-3.5-4B-Q4.gguf`

### 方式一：直接下载预编译 Release（无需安装 .NET SDK）

前往 [GitHub Releases](https://github.com/wesele/t4-engine/releases) 下载对应平台的自包含压缩包：**Windows (`t4engine-win-x64.zip`)** 或 **Linux (`t4engine-linux-x64.tar.gz`)**。

**Linux：**
```bash
tar -xzf t4engine-linux-x64.tar.gz
cd t4engine-linux-x64
./t4engine gpuinfo --p2p

# 启动 OpenAI API 服务（8080 端口）
T4_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf T4_PORT=8080 ./start_qwen4.sh
```

**Windows（PowerShell / CMD）：**
```powershell
Expand-Archive t4engine-win-x64.zip -DestinationPath .\t4engine
cd .\t4engine
.\t4engine.exe gpuinfo --p2p

# 启动 OpenAI API 服务
.\t4engine.exe serve C:\models\qwen4\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
  --host 0.0.0.0 --port 8080 --tp 2 --max-seq 307200 --prefill-chunk 2048
```

### 方式二：从源码编译（需要 .NET 10 SDK）

```bash
git clone https://github.com/wesele/t4-engine.git
cd t4-engine
dotnet build src/T4Engine/T4Engine.csproj -c Release
```

### 命令行生成与基准测试

```bash
# Qwen4-35B-A3B（开启 MTP，TP=2）
t4engine gen /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --max-seq 8192 --prefill-chunk 2048 \
  --prompt "解释为什么 Turing sm_75 GPU 特别适合 dp4a 量化推理。" --max-tokens 256

# 关闭 MTP 做基线对比
t4engine gen /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --no-mtp --max-seq 8192 --prompt-file prompt.txt --max-tokens 128
```

---

## ⚙️ 常用调优与性能分析环境变量

| 环境变量 | 默认值 | 说明 |
|---|---:|---|
| `T4_Q4_GRAPH` | `1` | 开启 decode/verify CUDA Graph 整图捕获（设为 `0` 关闭） |
| `T4_MTP` | `1` | 开启原生 Multi-Token Prediction 投机解码 |
| `T4_MTP_CONF_THR` | `0.55` | MTP 一级置信度早停阈值（设为 `0` 关闭） |
| `T4_MTP_EXT_THR` | `0.88` | MTP 二级阈值（满足时自动扩展 `maxDraft` 至 5） |
| `T4_TP2_P2P` | `1` | 拓扑支持时自动启用 Direct GPU-to-GPU P2P Push AllReduce |
| `T4_HC_UP_I8` | `1` | 启用无损交错 INT8 `hcUp` 与融合 `_mixed` Q8_1 量化 |
| `T4_DRAFT_FUSE_ARGMAX` | `1` | 启用 Draft LM Head 融合 Block Top-2 Argmax |
| `T4_PLE_MMAP` | `0` | 设为 `1` 时对 11.5 GB PLE 表使用 mmap（适合低内存主机） |
| `T4_Q4_PROF` | `0` | 打印 Prefill 与 Decode 分模块耗时统计 |
| `T4_MTP_PROF` | `0` | 打印 MTP 每步 draft / verify / rollback 耗时 |
| `T4_KPROF` | `0` | 打印逐核 GPU 耗时排行（需配合 `T4_Q4_GRAPH=0` 使用） |

---

## 🏗️ 代码架构总览

```text
src/T4Engine/
├── GGUF/          # 零拷贝 GGUF 解析器与无锁 RandomAccess 并行加载器
├── Native/        # 跨平台 CUDA Driver、NVRTC 与 cuBLAS P/Invoke 封装
├── Kernels/       # 手写 sm_75 CUDA 内核（内嵌资源，运行时 NVRTC 编译）
│   ├── qwen4.cu   #   HC、MoE 去重、QSA、Lightning Indexer、MTP、P2P/UVA AllReduce
│   ├── gdn.cu     #   Gated DeltaNet 循环与分块 Prefill 内核
│   ├── gemv.cu    #   2-Plane dp4a GEMV（Q4_0 / Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS）
│   ├── gemm.cu    #   Turing Tensor Core GEMM 与 MoE Prefill 内核
│   ├── dequant.cu #   反量化重叠内核
│   └── fwd.cu     #   RMSNorm、RoPE、Softmax、Argmax 及融合辅助内核
├── Inference/     # Qwen4Engine、Tp2Qwen4Engine、Qwen3.5 Engine、HostPleTable、WeightStore
├── Tokenization/  # 高速 BPE 分词器与 Qwen 对话 / 工具调用模板
└── Server/        # 支持 Live 前缀缓存的 OpenAI 兼容 HTTP/SSE 服务
```

---

## 🤝 参与贡献

欢迎提交 Issue、其他 Turing/Ampere 显卡的实测数据以及 PR。  
如果 T4Engine 帮你把手里的老将 Tesla T4 变成了飞驰的 Qwen 推理利器，欢迎点一颗 ⭐ 支持！
