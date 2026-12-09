#!/bin/bash
# Joint Layer-1 + Layer-2 GRPO (no KL) with optional multi-task SFT replay.
# Reuses l1/ and l2/rl_trainer/ directly without modifying either directory.
#
# Usage:
#   CHECKPOINT=/path/to/ckpt bash run_l1_l2_grpo.sh [Hydra overrides]
#
# Defaults:
#   64 L1 prompts + 64 L2 prompts = 128 prompts/step x 16 answers; SFT replay enabled (coef 0.1).
#   L2 uses fixed SFT `ref_decisions` from HF (L2_USE_REF_LABELS=1); set L2_USE_REF_LABELS=0 for gate-only ablation.
#   Embeddings for L1: EMBEDDING_URL / EMBEDDING_NODE (+ EMBEDDING_GPUS), else the last local GPU.
#   Limits: context 25600 tokens, response 8192 tokens, prompt 17408 tokens.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GRPO_DIR="$(cd "$HERE/../.." && pwd)"
UU_LLM="$(cd "$GRPO_DIR/../../.." && pwd)"
cd "$GRPO_DIR"

export PYTHONPATH="$GRPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export L1_REWARD_NUM_THREADS=${L1_REWARD_NUM_THREADS:-8}
export PYTHONUNBUFFERED=1

DEFAULT_CHECKPOINT=/yufan/MAI_Profile/checkpoints/unified_slm_VFinal_F16A/4B/Final_CKPT
CHECKPOINT=${CHECKPOINT:-$DEFAULT_CHECKPOINT}
SFT_REPLAY=${SFT_REPLAY:-1}
if [[ "$SFT_REPLAY" != 0 && "$SFT_REPLAY" != 1 ]]; then
  echo "SFT_REPLAY must be 0 or 1" >&2
  exit 1
fi
L2_USE_REF_LABELS=${L2_USE_REF_LABELS:-1}
if [[ "$L2_USE_REF_LABELS" != 0 && "$L2_USE_REF_LABELS" != 1 ]]; then
  echo "L2_USE_REF_LABELS must be 0 or 1" >&2
  exit 1
fi

L1_BATCH_SIZE=${L1_BATCH_SIZE:-64}
L1_POOL_BATCHES=${L1_POOL_BATCHES:-10}
if ! [[ "$L1_POOL_BATCHES" =~ ^[1-9][0-9]*$ ]]; then
  echo "L1_POOL_BATCHES must be a positive integer, got $L1_POOL_BATCHES" >&2
  exit 1
fi
L2_BATCH_SIZE=${L2_BATCH_SIZE:-64}
TRAIN_BATCH_SIZE=$((L1_BATCH_SIZE + L2_BATCH_SIZE))
N=${N:-16}
SEED=${SEED:-0}
NUM_VAL=${NUM_VAL:-64}
NUM_STEPS=${NUM_STEPS:-0}

POOL_SUFFIX=""
[ "$L1_POOL_BATCHES" = 1 ] || POOL_SUFFIX="_pb${L1_POOL_BATCHES}"
REPLAY_SUFFIX=""
[ "$SFT_REPLAY" = 0 ] || REPLAY_SUFFIX="_replay"
L2_SUFFIX=""
[ "$L2_USE_REF_LABELS" = 0 ] || L2_SUFFIX="_l2ref"
EXPERIMENT_NAME=${EXPERIMENT_NAME:-GRPO_L1_L2_no_kl_qwen3_5_4B_$(basename "$CHECKPOINT")_${L1_BATCH_SIZE}x${L2_BATCH_SIZE}${POOL_SUFFIX}${L2_SUFFIX}${REPLAY_SUFFIX}}
PROJECT_NAME=${PROJECT_NAME:-MAI_Profile_SLM_V3_RL}
OUTPUT_DIR=${OUTPUT_DIR:-$GRPO_DIR/outputs/$EXPERIMENT_NAME}

MAX_MODEL_LEN=25600
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-$((MAX_MODEL_LEN - MAX_RESPONSE_LENGTH))}
if [ "$MAX_RESPONSE_LENGTH" -lt 1 ] || [ "$MAX_RESPONSE_LENGTH" -gt 8192 ] \
    || [ "$MAX_PROMPT_LENGTH" -lt 1 ] \
    || [ $((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)) -gt "$MAX_MODEL_LEN" ]; then
  echo "Joint L1+L2 requires prompt + response <= 25600 tokens and response <= 8192 tokens (both positive)" >&2
  exit 1
fi
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-49152}
if [ "$PPO_MAX_TOKEN_LEN_PER_GPU" -lt $((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)) ]; then
  echo "PPO_MAX_TOKEN_LEN_PER_GPU ($PPO_MAX_TOKEN_LEN_PER_GPU) < MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH" \
       "($((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)))" >&2
  exit 1
fi

STEP_SUFFIX=""
[ "$NUM_STEPS" = 0 ] || STEP_SUFFIX="_steps${NUM_STEPS}"
VAL_SUFFIX=""
[ "$NUM_VAL" = 64 ] || VAL_SUFFIX="_val${NUM_VAL}"
L1_DATA_DIR=${L1_DATA_DIR:-$GRPO_DIR/outputs/data/l1v1_seed${SEED}_batch${L1_BATCH_SIZE}_prompt${MAX_PROMPT_LENGTH}_pools_v5${POOL_SUFFIX}${STEP_SUFFIX}${VAL_SUFFIX}}
L2_DATA_DIR=${L2_DATA_DIR:-$GRPO_DIR/outputs/data/l2_1w_seed${SEED}_batch${L2_BATCH_SIZE}_prompt${MAX_PROMPT_LENGTH}_v2${STEP_SUFFIX}${VAL_SUFFIX}}
JOINT_DATA_DIR=${JOINT_DATA_DIR:-$GRPO_DIR/outputs/data/l1_l2_seed${SEED}_b${L1_BATCH_SIZE}x${L2_BATCH_SIZE}_prompt${MAX_PROMPT_LENGTH}_v1${POOL_SUFFIX}${STEP_SUFFIX}${VAL_SUFFIX}}
EMBEDDING_MODEL=${EMBEDDING_MODEL:-/yufan/open_source_models/Embedding_Model/Qwen3-Embedding-8B}
LOGGER=${LOGGER:-"['console','wandb']"}

mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"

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

# 1. Prepare L1, L2, and merged joint parquets when missing.
if [ ! -f "$L1_DATA_DIR/train.parquet" ]; then
  L1_EXTRA=()
  [ -z "${L1_SOURCE_DATA_DIR:-}" ] || L1_EXTRA+=(--data_dir "$L1_SOURCE_DATA_DIR")
  python3 "$GRPO_DIR/l1/prepare_data.py" --output_dir "$L1_DATA_DIR" --tokenizer "$CHECKPOINT" --seed "$SEED" \
    --batch_size "$L1_BATCH_SIZE" --pool_batches "$L1_POOL_BATCHES" --num_train_batches "$NUM_STEPS" \
    --num_val "$NUM_VAL" --max_prompt_length "$MAX_PROMPT_LENGTH" "${L1_EXTRA[@]}"
fi
if [ ! -f "$L2_DATA_DIR/train.parquet" ]; then
  L2_EXTRA=()
  [ -z "${L2_SOURCE_DATA_DIR:-}" ] || L2_EXTRA+=(--data_dir "$L2_SOURCE_DATA_DIR")
  [ -z "${LANGUAGE:-}" ] || L2_EXTRA+=(--language "$LANGUAGE")
  python3 "$GRPO_DIR/l2/rl_trainer/prepare_data.py" --output_dir "$L2_DATA_DIR" --tokenizer "$CHECKPOINT" --seed "$SEED" \
    --batch_size "$L2_BATCH_SIZE" --num_train_batches "$NUM_STEPS" --num_val "$NUM_VAL" \
    --max_prompt_length "$MAX_PROMPT_LENGTH" "${L2_EXTRA[@]}"
fi
if [ ! -f "$JOINT_DATA_DIR/train.parquet" ]; then
  python3 "$HERE/prepare_data.py" --l1_dir "$L1_DATA_DIR" --l2_dir "$L2_DATA_DIR" --output_dir "$JOINT_DATA_DIR" \
    --l1_batch "$L1_BATCH_SIZE" --l2_batch "$L2_BATCH_SIZE" --num_steps "$NUM_STEPS"
fi

python3 - "$JOINT_DATA_DIR/meta.json" "$L1_BATCH_SIZE" "$L2_BATCH_SIZE" "$MAX_PROMPT_LENGTH" "$L2_USE_REF_LABELS" "$L1_POOL_BATCHES" <<'EOF'
import json, sys
from pathlib import Path
from l1_l2.rl_trainer.prepare_data import FORMAT_VERSION

meta = json.load(open(sys.argv[1]))
if meta.get("format_version") != FORMAT_VERSION:
    sys.exit(f"{sys.argv[1]}: format_version {meta.get('format_version')} != {FORMAT_VERSION}; regenerate JOINT_DATA_DIR")
if meta["l1_batch"] != int(sys.argv[2]) or meta["l2_batch"] != int(sys.argv[3]):
    sys.exit(f"{sys.argv[1]}: batch split {meta['l1_batch']}x{meta['l2_batch']} != {sys.argv[2]}x{sys.argv[3]}")
if meta["max_prompt_length"] > int(sys.argv[4]):
    sys.exit(f"{sys.argv[1]}: max_prompt_length {meta['max_prompt_length']} > {sys.argv[4]}")
if int(meta.get("l1_pool_batches", 1)) != int(sys.argv[6]):
    sys.exit(f"{sys.argv[1]}: l1_pool_batches {meta.get('l1_pool_batches', 1)} != L1_POOL_BATCHES {sys.argv[6]}; "
             "use another JOINT_DATA_DIR and regenerate the data")
if not Path(meta["pool_file"]).is_file():
    sys.exit(f"{sys.argv[1]}: missing L1 pool_file {meta['pool_file']}")
if int(sys.argv[5]) == 1 and meta.get("l2_train_labeled_rows", 0) <= 0:
    sys.exit(
        f"{sys.argv[1]}: L2_USE_REF_LABELS=1 requires `ref_decisions` in HF RL_User_Profile_Layer2_inferred. "
        "Run `bash l2/rl_trainer/run_generate_ref_labels.sh` once (or set L2_USE_REF_LABELS=0)."
    )
EOF

POOL_FILE=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['pool_file'])" "$JOINT_DATA_DIR/meta.json")

# 2. Optional multi-task SFT replay (reusing l1/sft_replay.py & l1/sft_runtime.py).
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
  SFT_ARGS=(
    "+trainer.sft_replay.directory=$SFT_REPLAY_DIR"
    "+trainer.sft_replay.coefficient=${SFT_REPLAY_COEF:-0.1}"
    "+trainer.sft_replay.seed=$SEED"
    "+trainer.sft_replay.max_response_length=$SFT_EVAL_MAX_RESPONSE_LENGTH"
  )
fi

# 3. L1 embedding server(s): reuse remote EMBEDDING_URL / EMBEDDING_NODE, or reserve local last GPU.
ALL_GPUS=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}
if [ -n "${EMBEDDING_URL:-}" ]; then
  TRAIN_GPUS=${TRAIN_GPUS:-$ALL_GPUS}
elif [ -n "${EMBEDDING_NODE:-}" ]; then
  TRAIN_GPUS=${TRAIN_GPUS:-$ALL_GPUS}
  EMBEDDING_URL=$(EMBEDDING_MODEL="$EMBEDDING_MODEL" EMBEDDING_GPU="${EMBEDDING_GPU:-0}" \
                  bash "$GRPO_DIR/l1/serve_embedding.sh" "$EMBEDDING_NODE" | tail -n 1)
else
  EMBEDDING_GPUS=${EMBEDDING_GPUS:-${EMBEDDING_GPU:-${ALL_GPUS##*,}}}
  TRAIN_GPUS=${TRAIN_GPUS:-$(echo "$ALL_GPUS" | tr ',' '\n' | grep -vxF -f <(echo "$EMBEDDING_GPUS" | tr ',' '\n') | paste -sd, -)}
  export EMBEDDING_MODEL EMBEDDING_GPUS EMBEDDING_LOG="$OUTPUT_DIR/embedding_server.log"
  trap 'bash "$GRPO_DIR/l1/serve_embedding.sh" stop || true' EXIT
  EMBEDDING_URL=$(bash "$GRPO_DIR/l1/serve_embedding.sh" | tail -n 1)
fi
N_TRAIN_GPUS=$(echo "$TRAIN_GPUS" | tr ',' '\n' | grep -c .)

L2_GATE_ONLY="False"
[ "$L2_USE_REF_LABELS" = 1 ] || L2_GATE_ONLY="True"
echo "Joint L1+L2 GRPO (${L1_BATCH_SIZE} L1 + ${L2_BATCH_SIZE} L2, l2_gate_only=$L2_GATE_ONLY); " \
     "embeddings=$EMBEDDING_URL; training on GPUs $TRAIN_GPUS ($N_TRAIN_GPUS GPUs)"

# 4. Preflight both L1 and L2 rewards before starting Ray.
python3 - "$JOINT_DATA_DIR" "$POOL_FILE" "$EMBEDDING_URL" "$EMBEDDING_MODEL" "$CHECKPOINT" "$L2_GATE_ONLY" <<'EOF'
import json, sys
try:
    import fasttext  # noqa: F401
except ImportError:
    sys.exit("Preflight: no fasttext module; pip install fasttext-wheel opencc-python-reimplemented")
import pyarrow.parquet as pq
from l1_l2.rl_trainer.verl_reward import L1_SOURCE, L2_SOURCE, compute_score
from l2.rl_trainer import l2_reward
import user_profile_rules
from verl.utils import hf_tokenizer
from verl.utils.fs import copy_to_local

user_profile_rules.language_tools()
data_dir, pool_file, url, model, checkpoint, gate_only_str = sys.argv[1:]
l2_gate_only = gate_only_str == "True"
tokenizer = hf_tokenizer(copy_to_local(checkpoint), trust_remote_code=True)
rows = pq.read_table(f"{data_dir}/val.parquet").to_pylist()
l1_row = next(r for r in rows if r["data_source"] == L1_SOURCE)
l2_row = next(r for r in rows if r["data_source"] == L2_SOURCE)

l1_ans = json.dumps({"interests": [{"topics": [{"evidence": [0], "topic": "test"}], "interest_name": "Test",
                                    "actual_activity": "Test"}]})
for label, text in (("L1 invalid", "not json"), ("L1 sample", l1_ans)):
    res = compute_score(L1_SOURCE, text, l1_row["reward_model"]["ground_truth"], l1_row["extra_info"],
                        pool_file=pool_file, tokenizer=tokenizer, embedding_url=url, embedding_model=model,
                        l2_gate_only=l2_gate_only)
    print(f"Preflight ({label}): {res}", flush=True)

norm_name = l2_reward.user_profile_rules.normalize_name
extra2 = l2_row["extra_info"]
snap_by_norm = {norm_name(i["interest_name"]): i["interest_name"]
                for i in extra2["prev_snapshot"] if norm_name(i["interest_name"])}
ref_by_delta = {r["delta_interest_name"]: r for r in (extra2.get("ref_decisions") or [])}
l2_decs = []
for item in extra2["delta"]:
    name, act = item["interest_name"], item.get("actual_activity") or "activity"
    norm = norm_name(name)
    ref = ref_by_delta.get(name)
    if ref and ref["action"] == "merge":
        snap = ref["snapshot_interest_name"]
        l2_decs.append({"action": "merge", "delta_interest_name": name, "snapshot_interest_name": snap,
                        "merged_interest_name": snap, "merged_actual_activity": act})
    elif ref is None and norm and norm in snap_by_norm:
        snap = snap_by_norm[norm]
        l2_decs.append({"action": "merge", "delta_interest_name": name, "snapshot_interest_name": snap,
                        "merged_interest_name": snap, "merged_actual_activity": act})
    else:
        l2_decs.append({"action": "add", "delta_interest_name": name, "actual_activity": act})
l2_ans = json.dumps({"decisions": l2_decs}, ensure_ascii=False)
for label, text in (("L2 invalid", "not json"), ("L2 ref_match", l2_ans)):
    res = compute_score(L2_SOURCE, text, l2_row["reward_model"]["ground_truth"], extra2,
                        pool_file=pool_file, tokenizer=tokenizer, embedding_url=url, embedding_model=model,
                        l2_gate_only=l2_gate_only)
    print(f"Preflight ({label}): {res}", flush=True)
EOF

WANDB_ARGS=()
if [[ "$LOGGER" == *wandb* ]]; then
  WANDB_RUN_ID=${WANDB_RUN_ID:-r$(python3 -c "import secrets; print(secrets.token_hex(6))")}
  python3 "$GRPO_DIR/log_to_wandb.py" --run_id "$WANDB_RUN_ID" --project "$PROJECT_NAME" --log "$OUTPUT_DIR/train.log" \
    --parent_pid $$ > /dev/null 2> "$OUTPUT_DIR/log_to_wandb.err" &
  WANDB_ARGS=("+trainer.wandb_run_id=$WANDB_RUN_ID")
fi

if [ "$L2_USE_REF_LABELS" = 1 ]; then
  JOINT_VAL_METRICS="['reward','rule_pass','past_assignment','future_retrieval','n_interests','merge_ratio','merge_match_rate','add_match_rate']"
  JOINT_TRAIN_METRICS="['reward','effective_rollout','rule_pass','past_assignment','future_retrieval','n_interests','merge_ratio','merge_match_rate','add_match_rate']"
else
  JOINT_VAL_METRICS="['reward','rule_pass','past_assignment','future_retrieval','n_interests','merge_ratio']"
  JOINT_TRAIN_METRICS="['reward','effective_rollout','rule_pass','past_assignment','future_retrieval','n_interests','merge_ratio']"
fi

CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=True \
    algorithm.use_kl_in_reward=False \
    data.train_files="$JOINT_DATA_DIR/train.parquet" \
    data.val_files="$JOINT_DATA_DIR/val.parquet" \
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
    +reward.custom_reward_function.reward_kwargs.pool_file="$POOL_FILE" \
    +reward.custom_reward_function.reward_kwargs.embedding_url="'$EMBEDDING_URL'" \
    +reward.custom_reward_function.reward_kwargs.embedding_model="$EMBEDDING_MODEL" \
    +reward.custom_reward_function.reward_kwargs.l2_gate_only="$L2_GATE_ONLY" \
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
    +trainer.val_core_metrics="$JOINT_VAL_METRICS" \
    +trainer.train_core_metrics="$JOINT_TRAIN_METRICS" \
    +trainer.drop_metric_prefixes="['training/','num_turns/','timing_s/','timing_per_token_ms/','prompt_length/']" \
    trainer.total_epochs=1 \
    "${SFT_ARGS[@]}" \
    "${WANDB_ARGS[@]}" \
    "$@" 2>&1 | tee "$OUTPUT_DIR/train.log"
