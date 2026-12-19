# Qwen3.5-4B reference spec (mined from TensorSharp + GGUF metadata)

Source of truth: `C:\Code\General\TensorSharp\TensorSharp.Models\Models\Qwen35\*` and
`c:\models\Qwen-3.5-4B-Q4.gguf` metadata. All math in f32.

## Config (verified from GGUF)
- hidden=2560, ffn=9216, layers=32, q-heads=16, kv-heads=4, head_dim=256 (`attention.key_length`), eps=1e-6
- RoPE: `qwen35.rope.freq_base = 1e7`, `qwen35.rope.dimension_count = 64` (PARTIAL: only first 64 of 256 dims),
  `dimension_sections = [11,11,10,0]` (M-RoPE; for text-only all sections share the same position ⇒ plain NeoX RoPE)
- SSM/GDN: conv_kernel=4, group_count=16 (=numKHeads), state_size=128 (=headKDim), inner_size=4096,
  time_step_rank=32 (=numVHeads), headVDim = 4096/32 = 128
- full_attention_interval=4 ⇒ layer l is FullAttention iff (l+1)%4==0 (l=3,7,...,31; 8 layers), else GDN (24 layers)
- vocab=248320, eos=248046, no BOS; tied LM head = `token_embd.weight` Q6_K [248320x2560]
- ffn_down of blk.31 is Q4_0 (all others Q4_1); all else as dumped.

## Helpers
- RMSNorm(x, w, eps): `out_i = x_i * rsqrt(mean(x^2) + eps) * w_i`  (Ops.RMSNorm / ggml semantics)
- Sigmoid(x): x>=0 ? 1/(1+exp(-x)) : e/(1+e), e=exp(x)
- SiLU(x) = x*Sigmoid(x)
- Softplus(x): x>20 ? x : (x<-20 ? exp(x) : log1p(exp(x)))
- L2 per head: `x *= 1/sqrt(sum(x^2) + eps)` (eps INSIDE sqrt)

## Per-token forward (position p, residual x[2560] f32)
`x = dequant6(token_embd[token])` (no scaling)

### GDN layer tensors
attn_norm F32[2560], attn_qkv Q4_0[8192x2560] (q 2048 ‖ k 2048 ‖ v 4096),
attn_gate Q4_0[4096x2560] (z), ssm_alpha Q8_0[32x2560], ssm_beta Q8_0[32x2560],
ssm_conv1d F32[8192x4] (row=channel, col=tap), ssm_a F32[32], ssm_dt.bias F32[32],
ssm_norm F32[128], ssm_out Q5_K[2560x4096], post_attention_norm F32[2560],
ffn_gate/ffn_up Q4_0[9216x2560], ffn_down Q4_1[2560x9216].

Steps (Qwen35Model.GatedDeltaNet.cs: GatedDeltaNetStep/ProcessHead/ComputeConv1DStep):
1. `n = RMSNorm(x, attn_norm)`; projections from n, NO biases:
   `qkv = W_qkv·n [8192]`, `z = W_gate·n [4096]`, `beta = W_beta·n [32]`, `alpha = W_alpha·n [32]`
2. Causal conv1d over qkv (ring state 3 slots × 8192 ch; w = oldest slot):
   `out[c] = Σ_{ki=0..2} ring[(w+ki)%3][c]·WT[ki][c] + qkv[c]·WT[3][c]`, where `WT[ki][c] = conv1d[c*4+ki]`
   `convOut[c] = SiLU(out[c])`; then `ring[w] = qkv` (RAW, pre-SiLU), `w = (w+1)%3`
3. Split convOut: q=convOut[0:2048], k=convOut[2048:4096], v=convOut[4096:8192]
   v-head h (0..31): `qh = q[(h%16)*128 : +128]`, `kh = k[(h%16)*128 : +128]`, `vh = v[h*128 : +128]`
   L2-normalize qh, kh per 128 dims; then `qh *= 1/sqrt(128)`
4. Per-head state `S[h]` [128×128] f32 (zero init):
   - `gateH = Softplus(alpha[h] + dtBias[h]) * a[h]`; `S *= exp(gateH)`
   - `betaH = Sigmoid(beta[h])`
   - per row r: `kvMem = dot(S[r], kh)`; `delta[r] = (vh[r] - kvMem) * betaH`
   - per row r: `S[r] += kh * delta[r]`; `core[r] = dot(S[r], qh)`
   - `rmsInv = 1/sqrt(mean(core^2) + eps)`
   - `gated[h*128+r] = core[r] * rmsInv * ssmNorm[r] * SiLU(z[h*128+r])`
5. `x += W_ssmOut·gated` (Q5_K)
6. FFN (below)

### FullAttention layer tensors
attn_norm F32[2560], attn_q Q4_0[8192x2560] (per head [q(256) ‖ gate(256)] × 16),
attn_k/attn_v Q4_0[1024x2560] (4 kv heads × 256), attn_q_norm/attn_k_norm F32[256],
attn_output Q4_0[2560x4096], post_attention_norm, ffn_*.

Steps (Qwen35Model.cs AttentionBlock + DeinterleaveQGate + ApplyRoPE*):
1. `n = RMSNorm(x, attn_norm)`; `qFull = W_q·n [8192]`, `k = W_k·n [1024]`, `v = W_v·n [1024]`
2. Deinterleave per head h: `q[h*256:+256] = qFull[h*512:+256]`, `gate[h*256:+256] = qFull[h*512+256:+256]`
3. Per-head RMSNorm over FULL 256 dims with weights attn_q_norm (q, 16 heads) / attn_k_norm (k, 4 heads)
4. NeoX RoPE on FIRST 64 dims only: for i in 0..31: `θ = p * 1e7^(-2i/64)`;
   `(x[i], x[i+32]) → (x[i]·cosθ − x[i+32]·sinθ, x[i]·sinθ + x[i+32]·cosθ)`
5. Append k, v to KV cache. scale = 1/sqrt(256) = 1/16. GQA: q head h uses kv head h/4.
   Causal softmax attention over cached positions 0..p.
6. `attnOut[4096] *= Sigmoid(gate)` elementwise
7. `x += W_o·attnOut` (Q5? no — Q4_0 [2560x4096])
8. FFN (below)

### FFN (both layer types)
`n2 = RMSNorm(x, post_attention_norm)`; `g = W_ffn_gate·n2 [9216]`, `u = W_ffn_up·n2 [9216]`;
`hmul = SiLU(g) ⊙ u`; `x += W_ffn_down·hmul [2560]`.

### Output
`x = RMSNorm(x, output_norm)`; `logits[v] = dot(token_embd_row_v, x)` (Q6_K GEMV, tied head);
greedy argmax; stop at eos=248046.

## Numerics notes
- TensorSharp computes everything f32 (GEMV f32 accum verified bit-parity vs CPU dequant).
- llama.cpp oracle (CPU) also dequantizes to f32 and accumulates f32; small ordering diffs expected.
- K-quant scales include subnormal halves — CPU dequant must renormalize (already fixed in Native.Half).