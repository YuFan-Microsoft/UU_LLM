# Joint Layer-1 + Layer-2 GRPO Trainer (`l1_l2/rl_trainer`)

Standalone multi-task GRPO pipeline that trains one policy jointly on **Layer 1** (`user_profile_l1`) and **Layer 2**
(`user_profile_l2`) in every step, importing directly from `l1/` and `l2/rl_trainer/` without modifying them.

## How It Works

- **Balanced joint batches**: each training batch holds `L1_BATCH_SIZE` (default `64`) Layer-1 prompts from a single
  language pool (by default `L1_POOL_BATCHES=10` consecutive same-language L1 batches share one 10x candidate pool so
  the index scales 10x while training batch size stays `64` and the pool embedding is reused across all 10 steps) plus
  `L2_BATCH_SIZE` (default `64`) Layer-2 prompts (`TRAIN_BATCH_SIZE = 128`), interleaved proportionally
  (`L1, L2, L1, L2, ...`) and read with `data.shuffle=False` so L1's single-language candidate pool stays aligned.
- **Per-task reward dispatch (`verl_reward.py`)**:
  - `user_profile_l1` -> `l1/verl_reward.py` (L1 rules + weighted `past_assignment` & `future_retrieval` -
    `interest_penalty` - `topic_penalty`).
  - `user_profile_l2` -> `l2/rl_trainer/verl_reward.py` (3-rule gate + fixed SFT `ref_decisions` match rate from HF).
  - GRPO normalizes advantages per prompt across its `N` rollouts, so L1 and L2 rewards do not need manual scale
    balancing.
- **Lean W&B metrics**: logs only core metrics per `data_source` (`reward`, `rule_pass`, `past_assignment`,
  `future_retrieval`, `n_interests`, `merge_ratio`, `merge_match_rate`, `add_match_rate`, plus `effective_rollout` in
  `train-core` for the fraction of prompts whose rollout group has non-zero reward spread).

## Files

- `prepare_data.py`: merges prepared `l1/prepare_data.py` and `l2/rl_trainer/prepare_data.py` parquets into interleaved
  `train.parquet`, combined `val.parquet`, and `meta.json` (union `extra_info` schema).
- `verl_reward.py`: verl `compute_score` dispatcher returning unified core metric keys.
- `run_l1_l2_grpo.sh`: launcher script (auto-prepares L1/L2/joint data, starts or reuses L1 embedding server(s), runs
  preflight on both tasks, launches verl FSDP2 + vLLM + optional SFT replay).
- `test_l1_l2_grpo.py`: CPU unit tests (no PyTorch or GPUs required).

## Usage

Make sure `RL_User_Profile_Layer2_inferred` on HF already has the fixed SFT `ref_decisions` column (generated once via
`l2/rl_trainer/run_generate_ref_labels.sh`).

```bash
cd UU_LLM/code/trainer/GRPO/l1_l2/rl_trainer

# Default launch (64 L1 + 64 L2 = 128 prompts x 16 answers, SFT replay enabled)
CHECKPOINT=/path/to/checkpoint bash run_l1_l2_grpo.sh

# Custom task ratio (e.g. 64 L1 + 32 L2)
L1_BATCH_SIZE=64 L2_BATCH_SIZE=32 CHECKPOINT=/path/to/checkpoint bash run_l1_l2_grpo.sh

# Smoke test without SFT replay
SFT_REPLAY=0 NUM_STEPS=4 NUM_VAL=16 LOGGER="['console']" \
  CHECKPOINT=/path/to/checkpoint bash run_l1_l2_grpo.sh

# Run CPU unit tests locally
python3 -m unittest test_l1_l2_grpo.py -v
```
