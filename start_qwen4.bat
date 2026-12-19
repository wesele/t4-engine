@echo off
setlocal

set "T4_Q4_GRAPH=1"
set "T4_MTP=1"
set "T4_MTP_DRAFT_Q4=1"
set "T4_ROUTER_F16=1"
set "T4_MOE_DEDUP=1"
set "T4_QSA_TC=1"
set "T4_Q8_2P=1"
set "T4_Q6K_2P=1"
set "T4_HC_FUSE_UP=1"
set "T4_IDX_TC=1"
set "T4_DEQ_OVERLAP=1"
set "T4_MOE_DP4A="
set "T4_AR_F32="
set "T4_PF_AR_F16="
set "T4_PF_AR_HTOD="
set "T4_PLE_MMAP="
set "T4_Q4_PROF="
set "T4_MTP_PROF="

if not defined T4_EXE (
  if exist "%~dp0t4engine.exe" (
    set "T4_EXE=%~dp0t4engine.exe"
  ) else (
    set "T4_EXE=%~dp0src\T4Engine\bin\Release\net10.0\t4engine.exe"
  )
)
if not defined T4_MODEL set "T4_MODEL=C:\models\qwen4\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
if not defined T4_PORT set "T4_PORT=80"

"%T4_EXE%" serve "%T4_MODEL%" --host 0.0.0.0 --port %T4_PORT% --tp 2 --max-seq 307200 --prefill-chunk 2048 %*
