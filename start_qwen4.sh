#!/usr/bin/env bash
set -euo pipefail

export T4_Q4_GRAPH=1
export T4_MTP=1
export T4_MTP_DRAFT_Q4=1
export T4_ROUTER_F16=1
export T4_MOE_DEDUP=1
export T4_QSA_TC=1
export T4_Q8_2P=1
export T4_Q6K_2P=1
export T4_HC_FUSE_UP=1
export T4_IDX_TC=1
export T4_DEQ_OVERLAP=1
unset T4_MOE_DP4A T4_AR_F32 T4_PF_AR_F16 T4_PF_AR_HTOD T4_PLE_MMAP T4_Q4_PROF T4_MTP_PROF

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${T4_EXE:-}" ]]; then
  if [[ -x "$SCRIPT_DIR/t4engine" ]]; then
    T4_EXE="$SCRIPT_DIR/t4engine"
  else
    T4_EXE="$SCRIPT_DIR/src/T4Engine/bin/Release/net10.0/t4engine"
  fi
fi
T4_MODEL="${T4_MODEL:-/kaggle/input/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
T4_PORT="${T4_PORT:-8080}"

exec "$T4_EXE" serve "$T4_MODEL" --host 0.0.0.0 --port "$T4_PORT" --tp 2 --max-seq 307200 --prefill-chunk 2048 "$@"
