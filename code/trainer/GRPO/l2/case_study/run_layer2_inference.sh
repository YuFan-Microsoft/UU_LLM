#!/bin/bash
# Layer-2 case study on RL_User_Profile_Layer2_inferred: sample N prompts -> vLLM inference -> report.html
# Usage: sh run_layer2_inference.sh [checkpoint_dir]
#   (default: DEFAULT_CHECKPOINT below; GRPO checkpoint is .../global_step_<N>/actor/huggingface)
# Optional env vars:
#   SPLIT=test_1w (or train_1w), NUM_PROMPTS=100 (0 = all), LANGUAGE="" (e.g. "zh,en"),
#   TEMPERATURE=0.6, TOP_P=0.8, SEED=0, N=1, DATA_DIR="", OUTPUT_DIR="", HF_TOKEN, CUDA_VISIBLE_DEVICES.
# To rebuild HTML only from existing rollouts.jsonl (no GPU):
#   python layer2_inference.py report --output_dir <dir>
set -eu
cd "$(dirname "$0")"

DEFAULT_CHECKPOINT=/yufan/MAI_Profile/checkpoints/unified_slm_VFinal_F16A/4B/Final_CKPT
CHECKPOINT=${1:-${CHECKPOINT:-$DEFAULT_CHECKPOINT}}
NAME=$(basename "$CHECKPOINT")
if [ "$NAME" = huggingface ]; then  # GRPO checkpoint: <experiment>/checkpoints/global_step_<N>/actor/huggingface
  STEP_DIR=$(dirname "$(dirname "$CHECKPOINT")")
  NAME=$(basename "$(dirname "$(dirname "$STEP_DIR")")")_$(basename "$STEP_DIR")
fi

SPLIT=${SPLIT:-test_1w}
NUM_PROMPTS=${NUM_PROMPTS:-100}
SEED=${SEED:-0}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/layer2_inference_${NAME}_${SPLIT}}

if [ ! -f "$OUTPUT_DIR/prompts.jsonl" ]; then
  EXTRA_PREP=""
  if [ -n "${DATA_DIR:-}" ]; then
    EXTRA_PREP="$EXTRA_PREP --data_dir $DATA_DIR"
  fi
  if [ -n "${LANGUAGE:-}" ]; then
    EXTRA_PREP="$EXTRA_PREP --language $LANGUAGE"
  fi
  # shellcheck disable=SC2086
  python layer2_inference.py prepare --output_dir "$OUTPUT_DIR" --split "$SPLIT" \
    --seed "$SEED" --num_prompts "$NUM_PROMPTS" $EXTRA_PREP
fi

python layer2_inference.py rollout --output_dir "$OUTPUT_DIR" --split "$SPLIT" --seed "$SEED" \
  --checkpoint "$CHECKPOINT" --n "${N:-1}" --temperature "${TEMPERATURE:-0.6}" --top_p "${TOP_P:-0.8}"
echo "Open $OUTPUT_DIR/report.html"
