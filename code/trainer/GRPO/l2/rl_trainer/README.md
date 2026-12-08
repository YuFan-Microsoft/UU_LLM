# Layer-2 GRPO Trainer (`l2/rl_trainer`)

Standalone Layer-2 GRPO training pipeline modeled after `code/trainer/GRPO/l1/` (including `l1/run_l1_grpo.sh`).

## Files

- `generate_ref_labels.py` / `run_generate_ref_labels.sh`: **One-time offline HF dataset labeling** — runs multi-GPU vLLM with
  the fixed SFT checkpoint (`--n 9` majority vote over 3-rule gate-passing samples, resumable per Parquet shard across
  all 41 shards of `RL_User_Profile_Layer2_inferred`) to append a fixed `ref_decisions` column
  (`[{"delta_interest_name", "action", "snapshot_interest_name"}]`) and upload back to Hugging Face.
- `rl_data.py`: loads `RL_User_Profile_Layer2_inferred` (`train_1w` / `test_1w`, including `ref_decisions`) from
  Hugging Face or `--data_dir`.
- `prepare_data.py`: converts `train_1w` / `test_1w` into verl `train.parquet` (single-language fixed batches),
  `val.parquet`, and `meta.json`, carrying `ref_decisions` into `extra_info`.
- `l2_reward.py`: single reward definition (`L2Reward`):
  - **0/1 Gate (3 core rule groups)**:
    1. **Format**: valid V3 Layer-2 JSON, exact keys & non-empty strings, not truncated.
    2. **Coverage**: every input delta decided exactly once, exact input names (no unknown / missing / duplicate delta).
    3. **Consistency**: 1-to-1 same-name merge keeps its name (`same_name_merge_renamed`); multi-merge into the same
       snapshot allows a shared global name and requires exact trimmed string agreement (`conflicting_merged_names`);
       no duplicate or colliding names in the resulting profile.
    4. **Merged name token limit**: any newly-written `merged_interest_name` (not reusing `snapshot_interest_name` or
       `delta_interest_name` verbatim) must have at most **10 / 12** generation tokens (English / other languages).
  - **Continuous score (`L2Reward.score_content`)**:
    - Default (`USE_REF_LABELS=1`): product `merge_match_rate * add_match_rate` (or whichever class is present) against
      the fixed SFT `ref_decisions` `(action, snapshot_interest_name)` (leaving `merged_interest_name` and
      `actual_activity` wording free under the 3-rule gate), preventing `merge -> add` reward hacking across
      SFT -> L2, L1-RL -> L2, and L1+L2 runs.
    - Ablation (`USE_REF_LABELS=0` / `gate_only=True`): gate-only `(1.0, {})`.
- `verl_reward.py`: verl `compute_score` entry point logging only the core W&B metrics (`reward`, `rule_pass`,
  `merge_ratio`, `merge_match_rate`, `add_match_rate`).
- `run_l2_grpo.sh`: single-stage GRPO launcher (FSDP2 + vLLM rollout + optional multi-task SFT replay reusing
  `l1/sft_replay.py`), reading the pre-labeled HF dataset directly.
- `test_l2_reward.py`: CPU unit tests (no PyTorch or GPUs required).

## Usage

```bash
cd UU_LLM/code/trainer/GRPO/l2/rl_trainer

# One-time offline: annotate HF RL_User_Profile_Layer2_inferred with fixed SFT ref_decisions & upload to HF
# (resumable per shard; set UPLOAD=0 to keep local only, or REF_N=1 REF_TEMPERATURE=0 for greedy)
CHECKPOINT=/path/to/sft_ckpt bash run_generate_ref_labels.sh

# Any RL run (from SFT ckpt or L1-RL ckpt): launch GRPO directly from HF
CHECKPOINT=/path/to/rl_init_ckpt bash run_l2_grpo.sh

# Smoke test without SFT replay
SFT_REPLAY=0 NUM_TRAIN_BATCHES=4 NUM_VAL=16 LOGGER="['console']" \
  CHECKPOINT=/path/to/rl_init_ckpt bash run_l2_grpo.sh

# Gate-only ablation (reuses the same DATA_DIR)
USE_REF_LABELS=0 CHECKPOINT=/path/to/rl_init_ckpt bash run_l2_grpo.sh

# Run CPU unit tests locally
python3 -m unittest test_l2_reward.py -v
```
