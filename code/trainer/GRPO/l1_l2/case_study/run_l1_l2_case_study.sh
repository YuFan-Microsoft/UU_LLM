#!/bin/bash
# Joint Layer-1 + Layer-2 multi-month trajectory case study on Eval_Dataset_User_Past_Behavior:
#   prepare (default: zh,en, top K users) -> sequential L1 -> L2 -> postmerge vLLM rollout -> report.html
# Usage:
#   sh run_l1_l2_case_study.sh [checkpoint_dir] [top_k]
#   (default checkpoint: DEFAULT_CHECKPOINT below; GRPO checkpoint is .../global_step_<N>/actor/huggingface)
# Optional env vars:
#   TOP_K=20 (0 = all matching users), LANGUAGE=zh,en ("" or "all" = all languages),
#   MIN_WINDOWS=2 (minimum active weekly windows per user), ORDER=seeded (seeded | longest | userid),
#   WINDOW_DAYS=7, TEMPERATURE=0.6, TOP_P=0.8, MAX_RETRIES=2, SEED=0, ENGINE_PRESET=best,
#   DATA_DIR="", OUTPUT_DIR="", HF_TOKEN, CUDA_VISIBLE_DEVICES.
# To rebuild HTML only from existing trajectories.jsonl (no GPU):
#   python l1_l2_inference.py report --output_dir <dir>
set -eu
cd "$(dirname "$0")"

DEFAULT_CHECKPOINT=/yufan/MAI_Profile/checkpoints/unified_slm_VFinal_F16A/4B/Final_CKPT
CHECKPOINT=${1:-${CHECKPOINT:-$DEFAULT_CHECKPOINT}}
TOP_K=${2:-${TOP_K:-20}}

NAME=$(basename "$CHECKPOINT")
if [ "$NAME" = huggingface ]; then  # GRPO checkpoint: <experiment>/checkpoints/global_step_<N>/actor/huggingface
  STEP_DIR=$(dirname "$(dirname "$CHECKPOINT")")
  NAME=$(basename "$(dirname "$(dirname "$STEP_DIR")")")_$(basename "$STEP_DIR")
fi

LANGUAGE=${LANGUAGE-zh,en}
LANG_TAG=$(echo "${LANGUAGE:-all}" | tr ',' '_')
MIN_WINDOWS=${MIN_WINDOWS:-2}
WINDOW_DAYS=${WINDOW_DAYS:-7}
ORDER=${ORDER:-seeded}
SEED=${SEED:-0}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/l1_l2_case_study_${NAME}_${LANG_TAG}_top${TOP_K}}

if [ ! -f "$OUTPUT_DIR/users.jsonl" ]; then
  EXTRA_PREP=""
  if [ -n "${DATA_DIR:-}" ]; then
    EXTRA_PREP="$EXTRA_PREP --data_dir $DATA_DIR"
  fi
  if [ "${NO_BALANCE_LANGUAGES:-0}" = "1" ]; then
    EXTRA_PREP="$EXTRA_PREP --no_balance_languages"
  fi
  # shellcheck disable=SC2086
  python3 l1_l2_inference.py prepare \
    --output_dir "$OUTPUT_DIR" \
    --language "$LANGUAGE" \
    --top_k "$TOP_K" \
    --min_windows "$MIN_WINDOWS" \
    --window_days "$WINDOW_DAYS" \
    --order "$ORDER" \
    --seed "$SEED" \
    $EXTRA_PREP
fi

EXTRA_ROLLOUT=""
if [ -n "${GRID_START_DATE:-}" ]; then
  EXTRA_ROLLOUT="$EXTRA_ROLLOUT --grid_start_date $GRID_START_DATE"
fi
if [ -n "${NUM_GPUS:-}" ]; then
  EXTRA_ROLLOUT="$EXTRA_ROLLOUT --num_gpus $NUM_GPUS"
fi

# shellcheck disable=SC2086
python3 l1_l2_inference.py rollout \
  --output_dir "$OUTPUT_DIR" \
  --checkpoint "$CHECKPOINT" \
  --window_days "$WINDOW_DAYS" \
  --temperature "${TEMPERATURE:-0.6}" \
  --top_p "${TOP_P:-0.8}" \
  --max_retries "${MAX_RETRIES:-2}" \
  --engine_preset "${ENGINE_PRESET:-best}" \
  --seed "$SEED" \
  $EXTRA_ROLLOUT

echo "Open $OUTPUT_DIR/report.html"
