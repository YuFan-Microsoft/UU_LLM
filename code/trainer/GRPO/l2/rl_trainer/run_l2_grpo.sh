#!/bin/bash
# Stage 2 of L2 GRPO (no KL) with optional multi-task SFT replay, modeled after code/trainer/GRPO/l1/run_l1_grpo.sh.
# Usage:
#   Stage 1 (optional, auto-run if missing): CHECKPOINT=/path/to/ckpt bash run_stage1_label.sh
#   Stage 2 (RL training):                   CHECKPOINT=/path/to/ckpt bash run_l2_grpo.sh [Hydra overrides]
# Defaults: 64 prompts x 16 answers; replay 2 rows/GPU, coefficient 0.1; USE_REF_LABELS=1 (3-rule gate + per-delta
# SFT reference decision match rate). Set USE_REF_LABELS=0 for gate-only mode.
# Limits: context 25600 tokens, response 8192 tokens.
# SFT_REPLAY=0 disables replay and extra SFT evaluation.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GRPO_DIR="$(cd "$HERE/../.." && pwd)"
UU_LLM="$(cd "$GRPO_DIR/../../.." && pwd)"
cd "$GRPO_DIR"

# Prefer vendored verl and expose l1 / l2 packages without polluting top-level module names.
export PYTHONPATH="$GRPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

DEFAULT_CHECKPOINT=/yufan/MAI_Profile/checkpoints/unified_slm_VFinal_F16A/4B/Final_CKPT
CHECKPOINT=${CHECKPOINT:-$DEFAULT_CHECKPOINT}
SFT_REPLAY=${SFT_REPLAY:-1}
if [[ "$SFT_REPLAY" != 0 && "$SFT_REPLAY" != 1 ]]; then
  echo "SFT_REPLAY must be 0 or 1" >&2
  exit 1
fi
USE_REF_LABELS=${USE_REF_LABELS:-1}
if [[ "$USE_REF_LABELS" != 0 && "$USE_REF_LABELS" != 1 ]]; then
  echo "USE_REF_LABELS must be 0 or 1" >&2
  exit 1
fi
REPLAY_SUFFIX=""
[ "$SFT_REPLAY" = 0 ] || REPLAY_SUFFIX="_replay"
REF_SUFFIX=""
[ "$USE_REF_LABELS" = 0 ] || REF_SUFFIX="_refmatch"
EXPERIMENT_NAME=${EXPERIMENT_NAME:-GRPO_L2_no_kl_qwen3_5_4B_$(basename "$CHECKPOINT")${REF_SUFFIX}${REPLAY_SUFFIX}}
PROJECT_NAME=${PROJECT_NAME:-MAI_Profile_SLM_V3_RL}
OUTPUT_DIR=${OUTPUT_DIR:-$GRPO_DIR/outputs/$EXPERIMENT_NAME}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
N=${N:-16}
SEED=${SEED:-0}
MAX_MODEL_LEN=25600
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-$((MAX_MODEL_LEN - MAX_RESPONSE_LENGTH))}
if [ "$MAX_RESPONSE_LENGTH" -lt 1 ] || [ "$MAX_RESPONSE_LENGTH" -gt 8192 ] \
    || [ "$MAX_PROMPT_LENGTH" -lt 1 ] \
    || [ $((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)) -gt "$MAX_MODEL_LEN" ]; then
  echo "L2 requires prompt + response <= 25600 tokens and response <= 8192 tokens (both positive)" >&2
  exit 1
fi
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-49152}
if [ "$PPO_MAX_TOKEN_LEN_PER_GPU" -lt $((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)) ]; then
  echo "PPO_MAX_TOKEN_LEN_PER_GPU ($PPO_MAX_TOKEN_LEN_PER_GPU) < MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH" \
       "($((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)))" >&2
  exit 1
fi
DATA_DIR=${DATA_DIR:-$GRPO_DIR/outputs/data/l2_1w_seed${SEED}_batch${TRAIN_BATCH_SIZE}_prompt${MAX_PROMPT_LENGTH}_v1}
REF_CHECKPOINT=${REF_CHECKPOINT:-$CHECKPOINT}
REF_N=${REF_N:-5}
REF_TEMPERATURE=${REF_TEMPERATURE:-0.6}
REF_TOP_P=${REF_TOP_P:-0.8}
ENGINE_PRESET=${ENGINE_PRESET:-best}
LABELED_DATA_DIR=${LABELED_DATA_DIR:-${DATA_DIR}_ref_$(basename "$REF_CHECKPOINT")_n${REF_N}}
TRAIN_DATA_DIR="$DATA_DIR"
[ "$USE_REF_LABELS" = 0 ] || TRAIN_DATA_DIR="$LABELED_DATA_DIR"
LOGGER=${LOGGER:-"['console','wandb']"}

mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"  # absolute: the Ray TaskRunner opens $OUTPUT_DIR/train.log from its own cwd

if [[ "$LOGGER" == *wandb* ]] && [ -z "${WANDB_API_KEY:-}" ]; then
  for WANDB_KEY_FILE in "$UU_LLM/wandb_key.txt" "$UU_LLM/../wandb_key.txt"; do
    if [ -s "$WANDB_KEY_FILE" ]; then
      WANDB_API_KEY=$(head -n 1 "$WANDB_KEY_FILE" | tr -d '[:space:]')
      export WANDB_API_KEY
      break
    fi
  done
  if [ -z "${WANDB_API_KEY:-}" ] && ! grep -qs "api.wandb.ai" "$HOME/.netrc"; then
    echo "No W&B login: set WANDB_API_KEY, put the key in UU_LLM/wandb_key.txt (or the directory above UU_LLM)," \
         "or LOGGER=\"['console']\"" >&2
    exit 1
  fi
fi

ALL_GPUS=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}
TRAIN_GPUS=${TRAIN_GPUS:-$ALL_GPUS}
N_TRAIN_GPUS=$(echo "$TRAIN_GPUS" | tr ',' '\n' | grep -c .)

if [ ! -f "$TRAIN_DATA_DIR/train.parquet" ]; then
  if [ ! -f "$DATA_DIR/train.parquet" ]; then
    PREP_EXTRA=()
    [ -z "${SOURCE_DATA_DIR:-}" ] || PREP_EXTRA+=(--data_dir "$SOURCE_DATA_DIR")
    [ -z "${LANGUAGE:-}" ] || PREP_EXTRA+=(--language "$LANGUAGE")
    python3 "$HERE/prepare_data.py" --output_dir "$DATA_DIR" --tokenizer "$CHECKPOINT" --seed "$SEED" \
      --batch_size "$TRAIN_BATCH_SIZE" --num_train_batches "${NUM_TRAIN_BATCHES:-0}" --num_val "${NUM_VAL:-64}" \
      --max_prompt_length "$MAX_PROMPT_LENGTH" "${PREP_EXTRA[@]}"
  fi
  if [ "$USE_REF_LABELS" = 1 ]; then
    echo "Stage 1: generating SFT reference merge/add labels on GPUs $TRAIN_GPUS -> $LABELED_DATA_DIR"
    CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" python3 "$HERE/generate_ref_labels.py" \
      --input_dir "$DATA_DIR" \
      --output_dir "$LABELED_DATA_DIR" \
      --checkpoint "$REF_CHECKPOINT" \
      --n "$REF_N" \
      --temperature "$REF_TEMPERATURE" \
      --top_p "$REF_TOP_P" \
      --max_tokens "$MAX_RESPONSE_LENGTH" \
      --seed "$SEED" \
      --engine_preset "$ENGINE_PRESET"
  fi
fi
python3 - "$TRAIN_DATA_DIR/meta.json" "$TRAIN_BATCH_SIZE" "$MAX_PROMPT_LENGTH" "$USE_REF_LABELS" <<'EOF'
import json, sys
from l2.rl_trainer.prepare_data import DATASET, FORMAT_VERSION

meta = json.load(open(sys.argv[1]))
if meta.get("dataset") != DATASET or meta.get("format_version") != FORMAT_VERSION:
    sys.exit(f"{sys.argv[1]}: prepared from {meta.get('dataset')} (v{meta.get('format_version')}), expected "
             f"{DATASET} (v{FORMAT_VERSION}); use another DATA_DIR and regenerate the data")
if meta["batch_size"] != int(sys.argv[2]) or meta["max_prompt_length"] > int(sys.argv[3]):
    sys.exit(f"{sys.argv[1]}: batch_size {meta['batch_size']} / max_prompt_length {meta['max_prompt_length']} do not "
             f"match TRAIN_BATCH_SIZE {sys.argv[2]} / MAX_PROMPT_LENGTH {sys.argv[3]}; use another DATA_DIR")
if int(sys.argv[4]) == 1:
    ref = meta.get("ref_labels")
    train_labeled = ((ref or {}).get("splits") or {}).get("train", {}).get("labeled_rows", 0)
    if not ref or train_labeled <= 0:
        sys.exit(f"{sys.argv[1]}: USE_REF_LABELS=1 requires Stage-1 ref_labels metadata; run run_stage1_label.sh first")
EOF

SFT_ARGS=()
if [ "$SFT_REPLAY" = 1 ]; then
  SFT_MAX_SEQ_LENGTH=${SFT_MAX_SEQ_LENGTH:-$MAX_MODEL_LEN}
  SFT_EVAL_MAX_RESPONSE_LENGTH=${SFT_EVAL_MAX_RESPONSE_LENGTH:-$MAX_RESPONSE_LENGTH}
  if [ "$SFT_MAX_SEQ_LENGTH" -lt 2 ] || [ "$SFT_MAX_SEQ_LENGTH" -gt "$MAX_MODEL_LEN" ] \
      || [ "$SFT_EVAL_MAX_RESPONSE_LENGTH" -lt 1 ] || [ "$SFT_EVAL_MAX_RESPONSE_LENGTH" -gt 8192 ]; then
    echo "SFT requires sequence <= 25600 tokens and response <= 8192 tokens" >&2
    exit 1
  fi
  SFT_EVAL_SAMPLES=${SFT_EVAL_SAMPLES:-500}
  SFT_REPLAY_DIR=${SFT_REPLAY_DIR:-$GRPO_DIR/outputs/data/sft_v2_$(basename "$CHECKPOINT")_seq${SFT_MAX_SEQ_LENGTH}_test${SFT_EVAL_SAMPLES}}
  if [ ! -f "$SFT_REPLAY_DIR/meta.json" ]; then
    python3 "$GRPO_DIR/l1/sft_replay.py" --output_dir "$SFT_REPLAY_DIR" --tokenizer "$CHECKPOINT" \
      --revision "${SFT_DATA_REVISION:-main}" --max_seq_length "$SFT_MAX_SEQ_LENGTH" --test_samples "$SFT_EVAL_SAMPLES"
  fi
  python3 - "$SFT_REPLAY_DIR/meta.json" "$CHECKPOINT" "$SFT_MAX_SEQ_LENGTH" "$SFT_EVAL_SAMPLES" <<'EOF'
import json, sys
from l1.sft_replay import FORMAT_VERSION, REPLAY_CONFIGS

meta = json.load(open(sys.argv[1]))
if (meta.get("format_version") != FORMAT_VERSION or set(meta.get("train", {})) != set(REPLAY_CONFIGS)
        or meta["tokenizer"] != sys.argv[2] or meta["max_seq_length"] != int(sys.argv[3])
        or meta["test_samples"] != int(sys.argv[4])):
    sys.exit(f"{sys.argv[1]}: replay task set or preparation settings changed; use another SFT_REPLAY_DIR")
EOF
  python3 -c "from l1.sft_runtime import ActorReplay, evaluate_sft"
  # SFT guardrail evaluation uses SFT/user_profile_rules.py (fastText language check): verify and cache lid.176.bin once.
  python3 - <<'EOF'
import sys
from pathlib import Path
try:
    import fasttext  # noqa: F401
except ImportError:
    sys.exit("Preflight (SFT_REPLAY=1): no fasttext module; pip install fasttext-wheel opencc-python-reimplemented")
sys.path.insert(0, str(Path("..").resolve() / "SFT"))
import user_profile_rules
user_profile_rules.language_tools()
EOF
  SFT_ARGS=(
    "+trainer.sft_replay.directory=$SFT_REPLAY_DIR"
    "+trainer.sft_replay.coefficient=${SFT_REPLAY_COEF:-0.1}"
    "+trainer.sft_replay.seed=$SEED"
    "+trainer.sft_replay.max_response_length=$SFT_EVAL_MAX_RESPONSE_LENGTH"
  )
fi

REWARD_MODE="gate-only"
[ "$USE_REF_LABELS" = 0 ] || REWARD_MODE="3-rule gate + SFT ref-decision match ($TRAIN_DATA_DIR)"
echo "L2 GRPO ($REWARD_MODE); training on GPUs $TRAIN_GPUS ($N_TRAIN_GPUS GPUs)"

# Preflight reward check before starting Ray.
python3 - "$TRAIN_DATA_DIR" <<'EOF'
import json, sys
import pyarrow.parquet as pq
from l2.rl_trainer import l2_reward
from l2.rl_trainer.verl_reward import compute_score

data_dir = sys.argv[1]
row = pq.read_table(f"{data_dir}/val.parquet").to_pylist()[0]
extra = row["extra_info"]
norm_name = l2_reward.user_profile_rules.normalize_name
snap_by_norm = {
    norm_name(i["interest_name"]): i["interest_name"]
    for i in extra["prev_snapshot"]
    if norm_name(i["interest_name"])
}
same_name_decisions = []
for item in extra["delta"]:
    name = item["interest_name"]
    act = item.get("actual_activity") or "activity"
    norm = norm_name(name)
    if norm and norm in snap_by_norm:
        snap_name = snap_by_norm[norm]
        same_name_decisions.append({
            "action": "merge",
            "delta_interest_name": name,
            "snapshot_interest_name": snap_name,
            "merged_interest_name": snap_name,
            "merged_actual_activity": act,
        })
    else:
        same_name_decisions.append({"action": "add", "delta_interest_name": name, "actual_activity": act})

cases = [
    ("invalid", "not json"),
    ("same_name_only", json.dumps({"decisions": same_name_decisions}, ensure_ascii=False)),
]
ref_decisions = list(extra.get("ref_decisions") or [])
if ref_decisions:
    ref_by_delta = {r["delta_interest_name"]: r for r in ref_decisions}
    ref_out = []
    for item in extra["delta"]:
        name = item["interest_name"]
        act = item.get("actual_activity") or "activity"
        norm = norm_name(name)
        ref = ref_by_delta.get(name)
        if ref and ref["action"] == "merge":
            snap_name = ref["snapshot_interest_name"]
            ref_out.append({
                "action": "merge",
                "delta_interest_name": name,
                "snapshot_interest_name": snap_name,
                "merged_interest_name": snap_name,
                "merged_actual_activity": act,
            })
        elif ref is None and norm and norm in snap_by_norm:
            snap_name = snap_by_norm[norm]
            ref_out.append({
                "action": "merge",
                "delta_interest_name": name,
                "snapshot_interest_name": snap_name,
                "merged_interest_name": snap_name,
                "merged_actual_activity": act,
            })
        else:
            ref_out.append({"action": "add", "delta_interest_name": name, "actual_activity": act})
    cases.append(("ref_match", json.dumps({"decisions": ref_out}, ensure_ascii=False)))

for label, text in cases:
    result = compute_score(row["data_source"], text, row["reward_model"]["ground_truth"], extra)
    print(f"Preflight reward ({label}): {result}", flush=True)
EOF

WANDB_ARGS=()
if [[ "$LOGGER" == *wandb* ]]; then
  WANDB_RUN_ID=${WANDB_RUN_ID:-r$(python3 -c "import secrets; print(secrets.token_hex(6))")}
  python3 "$GRPO_DIR/log_to_wandb.py" --run_id "$WANDB_RUN_ID" --project "$PROJECT_NAME" --log "$OUTPUT_DIR/train.log" \
    --parent_pid $$ > /dev/null 2> "$OUTPUT_DIR/log_to_wandb.err" &
  WANDB_ARGS=("+trainer.wandb_run_id=$WANDB_RUN_ID")
fi

if [ "$USE_REF_LABELS" = 1 ]; then
  L2_METRICS="['reward','rule_pass','merge_ratio','merge_match_rate','add_match_rate']"
else
  L2_METRICS="['reward','rule_pass','merge_ratio']"
fi

CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=True \
    algorithm.use_kl_in_reward=False \
    data.train_files="$TRAIN_DATA_DIR/train.parquet" \
    data.val_files="$TRAIN_DATA_DIR/val.parquet" \
    data.train_batch_size="$TRAIN_BATCH_SIZE" \
    data.max_prompt_length="$MAX_PROMPT_LENGTH" \
    data.max_response_length="$MAX_RESPONSE_LENGTH" \
    data.shuffle=False \
    data.filter_overlong_prompts=False \
    data.truncation='error' \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    actor_rollout_ref.model.path="$CHECKPOINT" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing="${GRADIENT_CHECKPOINTING:-True}" \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr="${LR:-7e-7}" \
    actor_rollout_ref.actor.ppo_mini_batch_size="$TRAIN_BATCH_SIZE" \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN_PER_GPU" \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.checkpoint.save_contents="['model','optimizer','extra','hf_model']" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${GEN_TP:-1}" \
    actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL:-0.75}" \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    actor_rollout_ref.rollout.enable_prefix_caching="${ENABLE_PREFIX_CACHING:-True}" \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.n="$N" \
    actor_rollout_ref.rollout.calculate_log_probs=False \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n="${VAL_N:-16}" \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    reward.num_workers="${REWARD_NUM_WORKERS:-8}" \
    reward.custom_reward_function.path="$HERE/verl_reward.py" \
    reward.custom_reward_function.name=compute_score \
    trainer.critic_warmup=0 \
    +trainer.skip_on_policy_old_log_prob=True \
    trainer.logger="$LOGGER" \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    +trainer.train_log="$OUTPUT_DIR/train.log" \
    trainer.default_local_dir="$OUTPUT_DIR/checkpoints" \
    trainer.n_gpus_per_node="$N_TRAIN_GPUS" \
    trainer.nnodes=1 \
    trainer.val_before_train=True \
    trainer.save_freq="${SAVE_FREQ:-100}" \
    trainer.test_freq="${TEST_FREQ:-100}" \
    trainer.validation_data_dir="$OUTPUT_DIR/validation" \
    +trainer.val_core_metrics="$L2_METRICS" \
    +trainer.train_core_metrics="$L2_METRICS" \
    +trainer.drop_metric_prefixes="['training/','num_turns/','timing_s/','timing_per_token_ms/','prompt_length/']" \
    trainer.total_epochs=1 \
    "${SFT_ARGS[@]}" \
    "${WANDB_ARGS[@]}" \
    "$@" 2>&1 | tee "$OUTPUT_DIR/train.log"
