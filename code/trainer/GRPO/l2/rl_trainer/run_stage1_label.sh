#!/bin/bash
# Stage 1 of Layer-2 GRPO: build raw verl parquets (if missing) and generate per-delta reference merge/add labels
# using the SFT checkpoint (multi-GPU vLLM majority vote over gate-passing samples).
#
# Usage:
#   CHECKPOINT=/path/to/sft_ckpt bash run_stage1_label.sh
#
# Optional overrides (shared defaults with run_l2_grpo.sh):
#   REF_CHECKPOINT   checkpoint used for labeling (default: $CHECKPOINT)
#   REF_N            samples per prompt for majority vote (default: 5; set REF_N=1 REF_TEMPERATURE=0 for greedy)
#   REF_TEMPERATURE  sampling temperature (default: 0.6)
#   REF_TOP_P        sampling top_p (default: 0.8)
#   TRAIN_BATCH_SIZE batch size for prepare_data.py (default: 64)
#   NUM_TRAIN_BATCHES / NUM_VAL / LANGUAGE / SOURCE_DATA_DIR
#   DATA_DIR         unlabeled parquet dir
#   LABELED_DATA_DIR output labeled parquet dir
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GRPO_DIR="$(cd "$HERE/../.." && pwd)"
cd "$GRPO_DIR"

export PYTHONPATH="$GRPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

DEFAULT_CHECKPOINT=/yufan/MAI_Profile/checkpoints/unified_slm_VFinal_F16A/4B/Final_CKPT
CHECKPOINT=${CHECKPOINT:-$DEFAULT_CHECKPOINT}
REF_CHECKPOINT=${REF_CHECKPOINT:-$CHECKPOINT}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
SEED=${SEED:-0}
MAX_MODEL_LEN=25600
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-$((MAX_MODEL_LEN - MAX_RESPONSE_LENGTH))}
DATA_DIR=${DATA_DIR:-$GRPO_DIR/outputs/data/l2_1w_seed${SEED}_batch${TRAIN_BATCH_SIZE}_prompt${MAX_PROMPT_LENGTH}_v1}

REF_N=${REF_N:-5}
REF_TEMPERATURE=${REF_TEMPERATURE:-0.6}
REF_TOP_P=${REF_TOP_P:-0.8}
ENGINE_PRESET=${ENGINE_PRESET:-best}
LABELED_DATA_DIR=${LABELED_DATA_DIR:-${DATA_DIR}_ref_$(basename "$REF_CHECKPOINT")_n${REF_N}}

if [ ! -f "$DATA_DIR/train.parquet" ]; then
  PREP_EXTRA=()
  [ -z "${SOURCE_DATA_DIR:-}" ] || PREP_EXTRA+=(--data_dir "$SOURCE_DATA_DIR")
  [ -z "${LANGUAGE:-}" ] || PREP_EXTRA+=(--language "$LANGUAGE")
  python3 "$HERE/prepare_data.py" --output_dir "$DATA_DIR" --tokenizer "$CHECKPOINT" --seed "$SEED" \
    --batch_size "$TRAIN_BATCH_SIZE" --num_train_batches "${NUM_TRAIN_BATCHES:-0}" --num_val "${NUM_VAL:-64}" \
    --max_prompt_length "$MAX_PROMPT_LENGTH" "${PREP_EXTRA[@]}"
fi

LABEL_EXTRA=()
[ -z "${NUM_GPUS:-}" ] || LABEL_EXTRA+=(--num_gpus "$NUM_GPUS")

python3 "$HERE/generate_ref_labels.py" \
  --input_dir "$DATA_DIR" \
  --output_dir "$LABELED_DATA_DIR" \
  --checkpoint "$REF_CHECKPOINT" \
  --n "$REF_N" \
  --temperature "$REF_TEMPERATURE" \
  --top_p "$REF_TOP_P" \
  --max_tokens "$MAX_RESPONSE_LENGTH" \
  --seed "$SEED" \
  --engine_preset "$ENGINE_PRESET" \
  "${LABEL_EXTRA[@]}"

echo ""
echo "Stage 1 complete: $LABELED_DATA_DIR"
echo "Start Stage 2 RL training with:"
echo "  CHECKPOINT=\"$CHECKPOINT\" LABELED_DATA_DIR=\"$LABELED_DATA_DIR\" bash $HERE/run_l2_grpo.sh"
