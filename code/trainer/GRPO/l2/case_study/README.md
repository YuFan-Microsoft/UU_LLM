# Layer-2 case study

Sample prompts from `yufan/user_profile_dataset` (`RL_User_Profile_Layer2_inferred`, default 100 cases from `test_1w`),
run vLLM inference with a checkpoint, check Layer-2 rules (`code/inference/user_profile_rules.py`), and build a
self-contained `report.html` to review `merge` vs `add` decisions.

## Usage

```bash
cd UU_LLM/code/trainer/GRPO/l2/case_study

# 1. Sample 100 cases from test_1w, run inference, and generate report.html
sh run_layer2_inference.sh /path/to/checkpoint

# Optional overrides:
NUM_PROMPTS=100 SPLIT=train_1w sh run_layer2_inference.sh /path/to/checkpoint
LANGUAGE=zh,en NUM_PROMPTS=100 sh run_layer2_inference.sh /path/to/checkpoint
DATA_DIR=/local/path/to/parquets sh run_layer2_inference.sh /path/to/checkpoint

# 2. Rebuild report.html offline from an existing rollouts.jsonl (no GPU needed)
python layer2_inference.py report --output_dir outputs/layer2_inference_<name>_test_1w
```

`prepare` is skipped when `<output_dir>/prompts.jsonl` already exists, so rerunning on the same output directory keeps
the exact same sampled users.

## Report (`report.html`)

Self-contained offline HTML (light / dark mode, `j` / `k` keyboard navigation, `Rendered` / `Raw` toggle):

- **Top summary strip**: total cases, JSON-valid rate, rule-pass rate, merge rate, total merges/adds, average profile
  size (`snapshot -> after`), and count of cases where an `add` shares a topic/name with a snapshot interest.
- **Left sticky panel**: `Snapshot (W-1)` and `Delta (W0)` interests with status pills (`Merged xN` / `Untouched`,
  `-> Merge` / `+ Add` / `Uncovered`), plus collapsible `Next-week behaviors` and exact model input text.
- **Right panel**: grouped `MERGE` cards (showing `Delta + Snapshot -> Merged Name`, `Merged Activity`, and
  side-by-side topics with shared topics highlighted) and `ADD` cards (flagging potential missed-merge overlaps with
  snapshot interests), plus collapsible untouched snapshot interests.
- **Cross-highlighting & filters**: hover any decision card to highlight its source `Delta` and `Snapshot` interests on
  the left (and vice versa); filter by `Rule broken / Invalid`, `Add w/ topic overlap`, `Has merge`, `All add`, or
  language.
