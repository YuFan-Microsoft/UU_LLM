#!/bin/bash
# One-time offline HF dataset labeling: annotate yufan/user_profile_dataset (RL_User_Profile_Layer2_inferred) with
# fixed SFT per-delta reference merge/add labels (`ref_decisions` column) and upload back to Hugging Face.
#
# Resumable per Parquet shard (41 shards total: 1 test_1w + 40 train_1w). Once uploaded, all future L2 RL and L1+L2 RL
# runs read `ref_decisions` straight from HF without re-running this script.
#
# Usage:
#   # Label all shards with the SFT checkpoint and upload to HF (default UPLOAD=1):
#   CHECKPOINT=/path/to/sft_ckpt bash run_generate_ref_labels.sh
#
#   # Label locally first without uploading, inspect ref_labels_info.json, then upload:
#   UPLOAD=0 CHECKPOINT=/path/to/sft_ckpt bash run_generate_ref_labels.sh
#   UPLOAD_ONLY=1 CHECKPOINT=/path/to/sft_ckpt bash run_generate_ref_labels.sh
#
# Optional overrides:
#   OUTPUT_DIR       local dir for labeled parquet shards (default: outputs/data/RL_User_Profile_Layer2_inferred_ref_n<N>)
#   INPUT_DIR        optional local source parquet dir (default: auto-downloads from HF into $OUTPUT_DIR/.source_cache)
#   SPLITS           space-separated splits (default: "test_1w train_1w")
#   REF_N            samples per prompt for per-delta majority vote (default: 5; set REF_N=1 REF_TEMPERATURE=0 for greedy)
#   REF_TEMPERATURE  sampling temperature (default: 0.6)
#   REF_TOP_P        sampling top_p (default: 0.8)
#   ENGINE_PRESET    vLLM preset from run_inference.py (default: best)
#   NUM_GPUS         GPUs to use on this node (default: all visible)
#   NUM_SHARDS / SHARD_INDEX   multi-node sharding across the 41 parquet shards sharing OUTPUT_DIR
#   MAX_INPUT_SHARDS limit shards per split for smoke testing (default: 0 = all)
#   UPLOAD           1 (default) uploads completed shards + ref_labels_info.json to HF; 0 keeps local only
#   UPLOAD_ONLY      1 skips inference and only writes ref_labels_info.json + uploads completed shards to HF
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GRPO_DIR="$(cd "$HERE/../.." && pwd)"
cd "$GRPO_DIR"

export PYTHONPATH="$GRPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

DEFAULT_CHECKPOINT=/yufan/MAI_Profile/checkpoints/unified_slm_VFinal_F16A/4B/Final_CKPT
CHECKPOINT=${CHECKPOINT:-$DEFAULT_CHECKPOINT}
REF_N=${REF_N:-5}
REF_TEMPERATURE=${REF_TEMPERATURE:-0.6}
REF_TOP_P=${REF_TOP_P:-0.8}
SEED=${SEED:-0}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}
ENGINE_PRESET=${ENGINE_PRESET:-best}
SPLITS=${SPLITS:-"test_1w train_1w"}
OUTPUT_DIR=${OUTPUT_DIR:-$GRPO_DIR/outputs/data/RL_User_Profile_Layer2_inferred_ref_n${REF_N}}
UPLOAD=${UPLOAD:-1}
UPLOAD_ONLY=${UPLOAD_ONLY:-0}

read -ra SPLIT_ARR <<< "$SPLITS"

EXTRA=()
[ -z "${INPUT_DIR:-}" ] || EXTRA+=(--input_dir "$INPUT_DIR")
[ -z "${CACHE_DIR:-}" ] || EXTRA+=(--cache_dir "$CACHE_DIR")
[ -z "${NUM_GPUS:-}" ] || EXTRA+=(--num_gpus "$NUM_GPUS")
[ -z "${NUM_SHARDS:-}" ] || EXTRA+=(--num_shards "$NUM_SHARDS")
[ -z "${SHARD_INDEX:-}" ] || EXTRA+=(--shard_index "$SHARD_INDEX")
[ -z "${MAX_INPUT_SHARDS:-}" ] || EXTRA+=(--max_input_shards "$MAX_INPUT_SHARDS")
[ "$UPLOAD" != 1 ] || EXTRA+=(--upload)
[ "$UPLOAD_ONLY" != 1 ] || EXTRA+=(--upload_only)

python3 "$HERE/generate_ref_labels.py" \
  --output_dir "$OUTPUT_DIR" \
  --checkpoint "$CHECKPOINT" \
  --splits "${SPLIT_ARR[@]}" \
  --n "$REF_N" \
  --temperature "$REF_TEMPERATURE" \
  --top_p "$REF_TOP_P" \
  --max_tokens "$MAX_RESPONSE_LENGTH" \
  --seed "$SEED" \
  --engine_preset "$ENGINE_PRESET" \
  "${EXTRA[@]}"

echo ""
echo "Labeled HF dataset output: $OUTPUT_DIR"
if [ "$UPLOAD" = 1 ] || [ "$UPLOAD_ONLY" = 1 ]; then
  echo "Now run L2 RL directly from HF (with SFT or L1-RL checkpoint):"
  echo "  CHECKPOINT=/path/to/rl_init_ckpt bash $HERE/run_l2_grpo.sh"
else
  echo "To run L2 RL from local labeled shards without uploading to HF:"
  echo "  SOURCE_DATA_DIR=\"$OUTPUT_DIR\" CHECKPOINT=/path/to/rl_init_ckpt bash $HERE/run_l2_grpo.sh"
fi
