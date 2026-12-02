# Layer-2 GRPO Trainer (`l2/rl_trainer`)

Standalone Layer-2 GRPO training pipeline modeled after `code/trainer/GRPO/l1/` (including `l1/run_l1_grpo.sh`).

## Files

- `rl_data.py`: loads `RL_User_Profile_Layer2_inferred` (`train_1w` / `test_1w`) from Hugging Face or `--data_dir`.
- `prepare_data.py`: converts `train_1w` / `test_1w` into verl `train.parquet` (single-language fixed batches),
  `val.parquet`, and `meta.json`.
- `l2_reward.py`: single reward definition (`L2Reward`):
  - **0/1 Gate (3 core rule groups)**:
    1. **Format**: valid V3 Layer-2 JSON, exact keys & non-empty strings, not truncated.
    2. **Coverage**: every input delta decided exactly once, exact input names (no unknown / missing / duplicate delta).
    3. **Consistency**: 1-to-1 same-name merge keeps its name (`same_name_merge_renamed`); multi-merge into the same
       snapshot allows a shared global name and requires all decisions to agree (`conflicting_merged_names`); no
       duplicate or colliding names in the resulting profile.
  - **Continuous score hook**: `L2Reward.score_content(payload, output, extra_info)` currently returns `(1.0, {})`
    (gate-only mode); override or extend it to add GPT-5 GT alignment or embedding-based rewards.
- `verl_reward.py`: verl `compute_score` entry point returning `score` plus diagnostic merge/add/consistency metrics.
- `run_l2_grpo.sh`: launcher script (FSDP2 + vLLM rollout + optional multi-task SFT replay reusing `l1/sft_replay.py`).
- `test_l2_reward.py`: CPU unit tests (no PyTorch or GPUs required).

## Usage

```bash
cd UU_LLM/code/trainer/GRPO/l2/rl_trainer

# Default launch (64 prompts x 16 answers, SFT replay enabled)
CHECKPOINT=/path/to/checkpoint bash run_l2_grpo.sh

# Smoke test without SFT replay
SFT_REPLAY=0 NUM_TRAIN_BATCHES=4 NUM_VAL=16 LOGGER="['console']" \
  CHECKPOINT=/path/to/checkpoint bash run_l2_grpo.sh

# Run CPU unit tests locally
python3 -m unittest test_l2_reward.py -v
```
