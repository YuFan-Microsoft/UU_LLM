#!/bin/sh
# POSIX sh: runs with `sh`, `bash` or `./best_qwen35_4b_no_mtp_A100-80G_prod_server.sh`.
# Best measured single-GPU serving setting for the SFT Qwen3.5-4B user-profile model on A100-80G, without MTP.
# bf16 weights + text-only + fp8 KV cache + bf16 Mamba state, FlashInfer attention, 512 concurrent sequences,
# 32K tokens per step, 4 API server processes, stream chunks of 8 tokens.
#
# Benchmark (vLLM 0.24.0): 2000 requests sampled from SFT_User_Profile_L1_gpt56_V3/test (seed 42), sent at once,
# streaming, temperature 0.6 / top_p 0.8, max_tokens 8192; avg 3263 prompt / 662 output tokens.
#   QPS@p99 = requests finished / time to finish 99% of them (ignores random max_tokens tails, run-to-run noise ~1%).
#   vLLM defaults-like (seqs 768, bt 16384, bf16 KV)           QPS 3.45 (146 preemptions: bf16 KV holds only ~1.9M tokens)
#   seqs 256, bt 16384 (bf16 KV, best without fp8)              QPS@p99 3.64 / 3.63 (2 runs), 0 preemptions
#   + fp8 KV cache (~3.8M tokens), seqs 512, bt 32768,
#     util 0.95, 4 API servers, interval 8 (this script)        QPS@p99 3.85 / 3.89 (2 runs), ~2550 out tok/s,
#                                                               JSON 100%, rule pass 99.25% (bf16 KV 99.15%)
#   GPU_UTIL 0.97 (4th argument) gave QPS@p99 3.94 in one run (+1%, less memory headroom).
#   Not better: seqs 640 / 768 / 1024 with CUDA graphs 1024 (3.85 / 3.88 / 3.80), bt 16384 or 49152.
set -xe

# --- 1. Positional Arguments ---
PORT=${1:-8100}
TP_SIZE=${2:-1}
MAX_LEN=${3:-32768}
GPU_UTIL=${4:-0.95}
SERVED_NAME=${5:-"qwen3.5-4b-profile"}
MODEL_ARG=${6:-}              # model directory; overrides QWEN35_MODEL_PATH and the defaults below

# --- 2. Model Path Resolution ---
# Priority: 6th argument > QWEN35_MODEL_PATH > ${_ModelDataPath_}/model > DEFAULT_MODEL_PATH
DEFAULT_MODEL_PATH="/yufan/MAI_Profile/checkpoints/unified_slm_VFinal_F16A/4B/Final_CKPT"
if [ -n "${_ModelDataPath_:-}" ]; then
  default_model="${_ModelDataPath_}/model"
else
  default_model="${DEFAULT_MODEL_PATH}"
fi

if [ -n "$MODEL_ARG" ]; then
  model="$MODEL_ARG"
else
  model="${QWEN35_MODEL_PATH:-${default_model}}"
fi
if [ ! -d "$model" ]; then
  echo "Model directory not found: $model" >&2
  exit 1
fi

echo "Starting vLLM server (Qwen3.5-4B SFT, no MTP, A100-80G best setting)..."
echo "  Model: $model"
echo "  Port: $PORT, TP: $TP_SIZE, MaxLen: $MAX_LEN, GPU_UTIL: $GPU_UTIL"

# --- 3. vllm serve ---
vllm serve "$model" \
  --served-model-name "$SERVED_NAME" \
  --port "$PORT" \
  --tensor-parallel-size "$TP_SIZE" \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --dtype bfloat16 \
  --trust-remote-code \
  --hf-overrides '{"architectures": ["Qwen3_5ForConditionalGeneration"]}' \
  --language-model-only \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --async-scheduling \
  --no-enable-log-requests \
  --mamba-ssm-cache-dtype bfloat16 \
  --kv-cache-dtype fp8 \
  --attention-backend FLASHINFER \
  --max-num-seqs 512 \
  --max-num-batched-tokens 32768 \
  --api-server-count 4 \
  --stream-interval 8
