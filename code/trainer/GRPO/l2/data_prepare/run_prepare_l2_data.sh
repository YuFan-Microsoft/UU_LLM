#!/bin/bash
# Layer-2 GRPO 1-week data (prepare_l2_data.py): one vLLM engine per visible GPU runs Layer 1 on history_behaviors
# (W-1) and current_behaviors (W0) of train_1w / test_1w with $CHECKPOINT, builds the deterministic W-1 snapshot and
# writes the current-week Layer-2 merge prompts to local JSONL (<OUTPUT_DIR>/<split>.jsonl).
# Rerun the same command to resume; finished chunks are kept.
#   CHECKPOINT=/path/to/qwen35_ckpt bash run_prepare_l2_data.sh                    # test_1w + train_1w
#   CHECKPOINT=/path/to/qwen35_ckpt bash run_prepare_l2_data.sh --splits test_1w   # test_1w only
# Several nodes sharing OUTPUT_DIR: add --num_shards N --shard_index I on node I, then --merge_only once.
set -euo pipefail

: "${CHECKPOINT:=}"
merge_only=false
for arg in "$@"; do
   if [[ "$arg" == "--merge_only" ]]; then
      merge_only=true
      break
   fi
done

ckpt_args=()
if [[ -n "$CHECKPOINT" ]]; then
   ckpt_args=(--checkpoint "$CHECKPOINT")
elif [[ "$merge_only" == false ]]; then
   echo "Set CHECKPOINT to the Qwen3.5 checkpoint that runs Layer 1 (not needed with --merge_only)" >&2
   exit 1
fi

HERE="$(cd "$(dirname "$0")" && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-$HERE/../../../../../data/RL_User_Profile_Layer2_Prompts}"
mkdir -p "$OUTPUT_DIR"
python "$HERE/prepare_l2_data.py" ${ckpt_args[@]+"${ckpt_args[@]}"} --output_dir "$OUTPUT_DIR" "$@" 2>&1 \
   | tee -a "$OUTPUT_DIR/prepare.log"
