# Layer-2 GRPO Trainer (`l2/rl_trainer`)

Standalone Layer-2 GRPO training pipeline modeled after `code/trainer/GRPO/l1/` (including `l1/run_l1_grpo.sh`).

## Files

- `rl_data.py`: loads `RL_User_Profile_Layer2_inferred` (`train_1w` / `test_1w`) from Hugging Face or `--data_dir`.
- `prepare_data.py`: converts `train_1w` / `test_1w` into verl `train.parquet` (single-language fixed batches),
  `val.parquet`, and `meta.json`.
- `generate_ref_labels.py` / `run_stage1_label.sh`: **Stage 1** — runs multi-GPU vLLM with the SFT checkpoint
  (`--n 5` majority vote over 3-rule gate-passing samples) to annotate every prompt's per-delta reference
  `(action, snapshot_interest_name)` decisions into `extra_info.ref_decisions`.
- `l2_reward.py`: single reward definition (`L2Reward`):
  - **0/1 Gate (3 core rule groups)**:
    1. **Format**: valid V3 Layer-2 JSON, exact keys & non-empty strings, not truncated.
    2. **Coverage**: every input delta decided exactly once, exact input names (no unknown / missing / duplicate delta).
    3. **Consistency**: 1-to-1 same-name merge keeps its name (`same_name_merge_renamed`); multi-merge into the same
       snapshot allows a shared global name and requires exact trimmed string agreement (`conflicting_merged_names`);
       no duplicate or colliding names in the resulting profile.
  - **Continuous score (`L2Reward.score_content`)**:
    - When `extra_info["ref_decisions"]` is present (default 2-stage flow), returns the per-delta exact match rate
      against `(action, snapshot_interest_name)` (leaving `merged_interest_name` and `actual_activity` wording free
      under the 3-rule gate), preventing `merge -> add` reward hacking.
    - When `ref_decisions` is absent (`USE_REF_LABELS=0`), falls back to gate-only `(1.0, {})`.
- `verl_reward.py`: verl `compute_score` entry point returning `score` plus diagnostic merge/add/consistency and
  reference-match metrics.
- `run_l2_grpo.sh`: **Stage 2** — GRPO launcher (FSDP2 + vLLM rollout + optional multi-task SFT replay reusing
  `l1/sft_replay.py`). Automatically runs Stage 1 first if `LABELED_DATA_DIR/train.parquet` does not exist yet.
- `test_l2_reward.py`: CPU unit tests (no PyTorch or GPUs required).

## Usage

```bash
cd UU_LLM/code/trainer/GRPO/l2/rl_trainer

# Stage 1: generate SFT reference merge/add labels (multi-GPU vLLM, default REF_N=5)
CHECKPOINT=/path/to/checkpoint bash run_stage1_label.sh

# Stage 2: start GRPO training using Stage-1 labels (64 prompts x 16 answers, SFT replay enabled)
CHECKPOINT=/path/to/checkpoint bash run_l2_grpo.sh

# Optional: greedy 1-pass Stage 1 (faster)
REF_N=1 REF_TEMPERATURE=0 REF_TOP_P=1 CHECKPOINT=/path/to/checkpoint bash run_stage1_label.sh

# Smoke test without SFT replay (auto-runs Stage 1 if missing)
SFT_REPLAY=0 NUM_TRAIN_BATCHES=4 NUM_VAL=16 LOGGER="['console']" \
  CHECKPOINT=/path/to/checkpoint bash run_l2_grpo.sh

# Gate-only mode (skip Stage 1 reference matching)
USE_REF_LABELS=0 CHECKPOINT=/path/to/checkpoint bash run_l2_grpo.sh

# Run CPU unit tests locally
python3 -m unittest test_l2_reward.py -v
```
