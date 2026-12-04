# Joint Layer-1 + Layer-2 Multi-Month Case Study

Inspect how a single checkpoint performs **continuous multi-month Layer-1 -> Layer-2 -> postmerge** profiling on
`yufan/user_profile_dataset` (`Eval_Dataset_User_Past_Behavior`), and review both the week-by-week merge trajectory and
the final user profile in a self-contained `report.html`.

By default, `prepare` filters to **Chinese (`zh`) and Japanese (`ja`)** users with at least 2 active weekly windows,
round-robin balances across the selected languages, and takes the **top `K` users** (default `20`).

## Usage

```bash
cd UU_LLM/code/trainer/GRPO/l1_l2/case_study

# 1. Default: top 20 zh+ja users (10 zh + 10 ja), multi-week L1->L2 inference -> report.html
sh run_l1_l2_case_study.sh /path/to/checkpoint

# 2. Specify top K users (either 2nd positional arg or TOP_K env var)
sh run_l1_l2_case_study.sh /path/to/checkpoint 50
TOP_K=10 sh run_l1_l2_case_study.sh /path/to/checkpoint

# 3. Customize language filter, ordering, or minimum active windows
LANGUAGE=zh TOP_K=30 sh run_l1_l2_case_study.sh /path/to/checkpoint
LANGUAGE=zh,ja ORDER=longest TOP_K=20 MIN_WINDOWS=4 sh run_l1_l2_case_study.sh /path/to/checkpoint
LANGUAGE=all TOP_K=30 sh run_l1_l2_case_study.sh /path/to/checkpoint
DATA_DIR=/local/path/to/Eval_Dataset_User_Past_Behavior sh run_l1_l2_case_study.sh /path/to/checkpoint

# 4. Rebuild summary.json and report.html offline from an existing trajectories.jsonl (no GPU needed)
python3 l1_l2_inference.py report --output_dir outputs/l1_l2_case_study_<name>_zh_ja_top20
```

`prepare` is skipped when `<output_dir>/users.jsonl` already exists, so rerunning on the same `OUTPUT_DIR` keeps the
exact same users. The default `OUTPUT_DIR` encodes `<ckpt>_<languages>_top<K>` so changing `TOP_K` or `LANGUAGE` starts
a clean directory automatically.

## Report (`report.html`)

Self-contained offline HTML (light / dark mode, `j` / `k` user navigation, `[` / `]` week navigation, `Rendered` / `Raw`
toggle):

- **Top summary strip**: total users & language counts, average active weeks / day span, L1 & L2 rule-pass rates,
  overall merge rate, profile compression (`avg cumulative L1 interests -> avg final interests`), overlap-on-add user
  count, and final-profile potential duplicate count.
- **User trajectory banner**: inline SVG growth curve comparing cumulative L1 interests vs actual postmerge snapshot
  size across weeks, plus a clickable weekly timeline strip (`INIT` / `MERGE` / `EMPTY`, merge/add counts, and rule /
  overlap status indicators).
- **Final Profile view**: all final interests sorted by `confidence_score` with state filter (`Stable`, `Emerging`,
  `Declining`, `Dormant`, `Archived`, `Ephemeral`), merge count, topic counts, potential duplicate warnings (missed
  merges across months), and clickable **Evolution Lineage** tracing every week an interest was added, merged, or
  renamed.
- **Step-by-Step Merge view**: left sticky panel with previous snapshot (shown to L2), week's L1 delta interests, raw
  signals, and exact L1/L2 prompts; right panel with grouped `MERGE` comparison cards (side-by-side topics with shared
  highlights and hover cross-highlighting), `ADD` cards with missed-merge hints, and postmerge snapshot updates.

## Unit Tests (CPU-only)

```bash
python3 -m unittest test_l1_l2_case_study.py -v
```
