# Layer-1 GRPO

GRPO without KL for the Layer-1 user-profile model (Qwen3.5), with multi-task SFT replay, on verl.
One reward definition, `l1/l1_reward.py`, is
used for training and for the case study, so a case-study report shows what the training reward sees.

```
GRPO/
├── log_to_wandb.py           node-0's whole train.log into the W&B Logs tab (W&B shared mode, started by launchers)
├── watchdog.sh               restarts a crashed or hung run (and the embedding server) until training finishes
├── DISTRIBUTED_TRAINING_GUIDE.md  distributed RL/replay setup, data, checkpoints and monitoring
├── GRPO_TRAINING_NOTES.md    record of the first 2-node run: deployment, the problems hit and their fixes (Chinese)
├── l1/                       Layer-1 RL code
│   ├── run_l1_grpo.sh        launcher: data (once), embedding server, preflight, then python -m verl.trainer.main_ppo
│   ├── serve_embedding.sh    the reward's Qwen3-Embedding-8B on vLLM, on this node or another one (ssh)
│   ├── embed_actions.py      offline Qwen3-Embedding document embedder
│   ├── l1_reward.py          the reward (L1Reward)
│   ├── rl_data.py            RL_User_Profile_Layer1_V1: download, cleaning, seeded row order (shared)
│   ├── prepare_data.py       -> verl train / val parquet with fixed batches + the reward pool of every batch
│   ├── sft_replay.py         V3 replay preparation, fixed test subsets and deterministic weighted sampling
│   ├── sft_runtime.py        joint actor updates, held-out PPL and SFT guardrail evaluation
│   ├── verl_reward.py        verl entry point (compute_score): the batch's pool, then L1Reward
│   └── case_study/           read answers and their reward: checkpoint rollouts, a run's validation steps, trend
├── l2/                       Layer-2 RL code (data_prepare/, case_study/, rl_trainer/)
└── verl/                     upstream verl v0.9.1 with local training/replay patches (Apache-2.0: verl/LICENSE, verl/Notice.txt)
```

## Reward

0 when the answer breaks the Layer-1 rules (not V3 JSON, any `user_profile_rules` violation, any `interest_name` or
`topic` over its label token limit, an English `interest_name` breaking the naming rules below, cut at the response
length), else the mean of two signals, each in [0, 1],
minus **a two-sided interest-count band penalty** (`interest_penalty`), never below 0:
**0.01 per interest outside `[floor, cap]`** (`INTEREST_PENALTY`, `interest_band`), where
target = 1.06 × signals^0.477 (`interest_target`) is the least-squares fit of ln(interest count) on ln(input signal
count) over the Layer-1 SFT labels (`SFT_User_Profile_L1_gpt56_V3`, 287,557 train rows; the 2,810 without interests
left out), i.e. their geometric mean (median P50 is 1.03 times it, P10 0.60, P90 1.60), and the free band is its
rounded **[P10, P50]** interval: `floor = max(1, round(0.60 × target))`, `cap = max(floor, round(1.03 × target))`
(`INTEREST_FLOOR_RATIO`, `INTEREST_CAP_RATIO`), i.e. `[1, 2]` at 5 signals, `[2, 3]` at 10, `[3, 5]` at 20, `[4, 7]`
at 50, `[6, 10]` at 100 and `[8, 14]` at 200. 0.01 is about what 3 correctly owned actions of a ~200-action user earn.
The signals see topics only, so the interest count is free to them: a penalty on every interest collapsed answers to a
single interest holding every topic (99% of answers at step 400), a cap only (0.01 per interest beyond
ceil(1.56 × signals^0.4)) kept counts compact through step 700 but left nothing stopping a collapse to 1 later, and a
gentle squared log penalty (`0.02 × ln(n / target)²`) was too flat near the target to stop counts from climbing; the
penalty is therefore linear outside both ends of `[P10, P50]`. It never takes a rule-passing answer below a
rule-breaking one's 0.
The limit is per interest, by the language of the actions its topics cite (`user_profile_rules.detect_language`, the
language rule's anchor): **at most 6 tokens** when English, **at most 10 tokens** otherwise (including mixed or
untagged). It uses the **generation checkpoint's tokenizer**, with `add_special_tokens=False`, not the
embedding tokenizer. Every name and every topic is checked. A violation sets `rule_pass=False` and the entire
rollout's reward to 0 (`interest_name_too_long` / `topic_too_long`); retrieval diagnostics remain available for
JSON-valid answers. `actual_activity` is not subject to this token limit.
The `interest_name` of an English interest (English by the same language as the token limit) also follows two naming
rules, each a violation that sets the reward to 0:
- **E1, one concept per name** (`interest_name_joins_concepts`): no standalone `and` or `+` word (any case), no slash
  or comma (`/`, `,`, or full-width `／`, `，`, `、`), and an `&` only inside an acronym, between two capitals (R&B, M&A,
  D&D, AT&T pass; `Pets & Animals` and `Movies&TV` do not), so the joint cannot move to another separator. C++ and
  Disney+ pass. Joined names are why names do not unify (Movies and Television, TV and
  Movies, Film and Television); the rare true pairs rewrite to one concept (Arts and Crafts as Crafts, Track and Field
  as Athletics).
- **E2, Title Case** (`interest_name_not_title_case`): every word starting with a letter contains an uppercase letter,
  except the minor words after the first (`MINOR_WORDS`: a, an, the, and, or, nor, but, of, in, on, at, to, for,
  with, by, from, vs, via, as, per, into, over). iPhone, K-pop and 3D Printing pass; it also rejects foreign names
  on English interests ("Inteligencia artificial", "学术出版").

The vendored reward loader passes each
worker's already-loaded generation tokenizer (including `model.tokenizer_path` overrides and node-local path
resolution). The scorer keeps one private copy per process, isolated from concurrent response decoding; it does not
reload the checkpoint or multimodal processor. Sync `verl/trainer/ppo/reward.py` together with the L1 reward code on
every Ray node.

Both signals use the same Qwen3-Embedding-8B queries, one per topic written: `<interest name>: <topic>`, and weigh
every action by how informative it is, from its global frequency (`action_freq` of the RL data, the occurrences of
the normalized action text over the corpus): **weight = 1 / (1 + action_freq / 100)** (`ACTION_FREQ_HALF_WEIGHT`).
A long-tail action weighs about 1, an action seen 100 times 0.5, 1,000 times 0.09, and `whatsapp web` (110,703)
0.001. 100 is where the corpus turns from tools, portals and login pages to actual interests. Without the weights,
ubiquitous actions were free credit: the next-week pool holds each text once, so a topic named after a messenger
retrieves the user's next-week messenger action at rank 1, and citing such actions filled the coverage target.

- `past_assignment` (within the user): each visible input action is owned by its most similar topic (a tie counts if
  a citing topic is among the tied); the weight of the actions owned by a topic citing them, divided by the larger
  of the weight of every citation (an action cited by k topics weighs k times, as at most one of them owns it) and
  0.7 of the weight of the visible actions (`PAST_COVERAGE_TARGET`), so citing one action from several topics no
  longer hedges ownership for free (`citations_per_evidence` follows it). It
  compares the user's own topics only,
  never other users' actions, so a word shared by every label (a place, a language) does not help; an action left
  uncited, cited by a topic that does not own it, or owned by a more similar sibling topic earns nothing. Ownership
  is exact to the topic, not just the interest. Below 0.7 of the weight, citing less costs; above it only
  correctness counts, so skipping noise is free and a wrong citation always costs (the V35 GPT-5.6 labels cite 0.78
  of the input actions on average, 0.67 at P25, unweighted).
- `future_retrieval` (across the batch): every next-week action of every batch user (64 by default) is scored by its
  most similar topic of this answer; other users' answers play no part, their next-week actions are the
  distractors. Of the top B, B being the number of this user's distinct next-week actions, the weight of this
  user's actions over the weight of all of this user's next-week actions.

`past_assignment_unweighted` and `future_retrieval_unweighted` (every weight 1) are logged next to them as
diagnostics, to tell how much of a change comes from ubiquitous actions.

The two check each other. One topic citing everything owns every visible action (`past_assignment` 1), but ranks
next week in one direction only, so it misses a user whose interests vary (and rightly keeps a user with one stable
interest). B is fixed, so more interests or topics add no retrieval slots: a topic earns only if it ranks this
user's actions above other users'. A topic common to everyone (a messenger, a login page) ranks every user's
matching actions and pushes this user's out of the budget, and sibling topics retrieve the same actions (and split
`past_assignment`'s ownership). There is no interest cap, top K or matching anymore.

`coverage`, the share of input indices cited by the answer, is diagnostic only: it is logged to W&B and does not
enter the reward directly (`past_assignment` does reward citing up to 0.7 of the actions correctly).

The batch's visible prompt actions are embedded once per batch and read back for each answer's `past_assignment`;
they are excluded when removed by the 200-signal cap or token-budget trimming. The next-week actions of the batch are
the future pool. Query embeddings and shared action embeddings are reused. See `l1/case_study/README.md` for details.

## Where it comes from

The setup is ported from RecSysSummer `SIDReasoner/phase3_rl` (`RL_training_script_no_kl.sh`): verl GRPO, both KL
switches off (`actor.use_kl_loss=False`, `algorithm.use_kl_in_reward=False`, so no reference worker), a custom
reward function, data materialized from Hugging Face into verl parquet, one on-policy update per rollout batch
(`ppo_mini_batch_size` = `train_batch_size`), learning rate 7e-7, entropy coefficient 0, std-normalized advantages.

SIDReasoner vendors verl 0.6.0 with SID-only changes (constrained SID beam search, SID validation metrics) for
Qwen3-1.7B on vLLM 0.10 / transformers 4.55. That copy cannot load Qwen3.5 on this project's image (vLLM 0.24,
transformers 5: `AutoModelForVision2Seq` and vLLM's v0 worker modules are gone), so `verl/` is upstream v0.9.1, whose
official image is the base of `UU_LLM/Dockerfile` (`verlai/verl:vllm024.dev2`) and which supports Qwen3.5 (packed
sequences through the gated-delta-net layers). None of the SID changes apply to Layer 1.

## Run

Inside the UU_LLM Docker image (which installs `fasttext-wheel` for the reward's language rule). The run starts from
`/yufan/MAI_Profile/checkpoints/unified_slm_VFinal_F16A/4B/Final_CKPT` (`DEFAULT_CHECKPOINT` in `l1/run_l1_grpo.sh` and
`l1/rl_data.py`; `CHECKPOINT=...` for another). verl trains on one node; the reward's Qwen3-Embedding-8B gets a GPU
of its own:

| Layout | Command | Training GPUs |
| --- | --- | --- |
| One 8-GPU node (default) | `bash l1/run_l1_grpo.sh` | GPUs 0-6 (GPU 7 serves the embeddings; stopped when the launcher exits) |
| Two nodes | `EMBEDDING_NODE=node-1 bash l1/run_l1_grpo.sh` | all 8 of this node (GPU 0 of node-1 serves, left running) |
| A whole embedding node | `EMBEDDING_NODE=node-4 EMBEDDING_GPUS=0,1,2,3,4,5,6,7 bash l1/run_l1_grpo.sh` | all (8 servers on node-4, ports 8100-8107) |
| Servers already running | `EMBEDDING_URL=http://<host>:8100[,http://<host>:8101,...] bash l1/run_l1_grpo.sh` | all |

`l1/serve_embedding.sh [node]` starts one server per GPU of `EMBEDDING_GPUS` (default one GPU: `EMBEDDING_GPU`, 0 on
another node, the last visible GPU here), the i-th on port 8100 + i (detached: `setsid nohup`, so they survive the
shell or ssh session; bound to `0.0.0.0` on another node, `127.0.0.1` here), reuses the ones already answering and
restarts the others, waits for every `/health` (loading and CUDA-graph capture take 1-3 minutes, in parallel), and
prints the URLs comma-separated; `l1/serve_embedding.sh stop [node]` stops them all. Another node needs
passwordless ssh, `vllm`, and the model path (the `/yufan` blob) mounted, not this code; the logs are
`/tmp/l1_embedding/embedding_server_<port>.log` there.

The reward spreads its embedding requests over every URL of `EMBEDDING_URL`: the texts of one encode (a batch's
candidate pools, tens of thousands of actions, re-embedded by each reward worker when the batch changes) go out as one
request per server at once, small encodes (an answer's topic queries) rotate over the servers, and a server that
fails a request is skipped for 30 s (`ENDPOINT_COOLDOWN`) while the others take its share. The reward workers are
spread over the Ray nodes (node-0..3), so every node's workers use every server. `REWARD_NUM_WORKERS` (8) sets their
number; each one re-embeds the batch pools, so more workers add embedding work and only pay off when the CPU part of
the reward (rules, fastText, ranking) is the bottleneck.

Credentials (key files hold the key on their first line, are git-ignored, and may sit in `UU_LLM/` or in the
directory above it, e.g. the job directory `UU_LLM` was copied into):

- Hugging Face, for the data step (gated `yufan/user_profile_dataset`): `HF_TOKEN`, else `hf_token.txt`, else `HF_Key`.
- W&B (project `MAI_Profile_SLM_V3_RL`, run `GRPO_L1_no_kl_qwen3_5_4B_Final_CKPT`): `WANDB_API_KEY`, else `wandb_key.txt`,
  else the login in `~/.netrc`; the launcher stops at once without one (`LOGGER="['console']"` skips W&B).
  Training logs are always uploaded: the Logs tab shows node-0's whole `$OUTPUT_DIR/train.log` (driver + every Ray
  worker, tee'd by the launcher), streamed into the run by `log_to_wandb.py` under the label `node-0` (the launcher
  picks the run id, `+trainer.wandb_run_id`, and the trainer creates the run in W&B shared mode without capturing its
  own console, which is in that log; an SDK without shared mode falls back to the TaskRunner's console,
  `console="redirect"`). `train.log` (`+trainer.train_log`) is also live-synced to the Files tab.

```bash
cd UU_LLM/code/trainer/GRPO
nohup bash l1/run_l1_grpo.sh > l1_grpo_launch.out 2>&1 &
# smoke test: 2 training batches, 5 steps, console only
NUM_TRAIN_BATCHES=2 SFT_EVAL_SAMPLES=2 LOGGER="['console']" EXPERIMENT_NAME=l1_grpo_smoke bash l1/run_l1_grpo.sh trainer.total_training_steps=5
```

The launcher builds the data once per `DATA_DIR` (default `outputs/data/l1v1_seed<SEED>_batch<TRAIN_BATCH_SIZE>_prompt<MAX_PROMPT_LENGTH>_pools_v5`;
all 197,269 training rows take minutes with one process per CPU core, up to 32, and print their progress;
`NUM_TRAIN_BATCHES=2` takes seconds) and refuses a `DATA_DIR` prepared from another dataset (`meta.json`
`dataset` must be `yufan/user_profile_dataset/RL_User_Profile_Layer1_V1`), cut for another batch size or using an
older pool format (mixed-language batches, or no `past_freq` / `future_freq` for the action weights). Explicit old cache paths must be replaced with a new directory and regenerated.
Use a new `EXPERIMENT_NAME` when starting this objective from SFT; the same output directory would resume
its previous checkpoint automatically.
With replay enabled, its separate preparation downloads the seven V3 SFT training sets once and tokenizes
the fixed test subsets (see below). Before Ray starts, a
preflight scores a validation row through `l1/verl_reward.py` (fastText and `UU_LLM/models/lid.176.bin`, downloaded
once there, the pool file, the embedding server), so a broken reward fails in a minute rather than after the
rollout engines are up. A run writes to `outputs/<EXPERIMENT_NAME>/`: `train.log`, `validation/<step>.jsonl` and
`checkpoints/global_step_<N>/actor/` with a Hugging Face copy in `huggingface/`. Extra arguments are Hydra overrides
of `verl.trainer.main_ppo` (keys the config does not have, including ones inside an empty dict such as
`data.apply_chat_template_kwargs`, need a leading `+`); the environment variables are listed at the top of the
script.

| Setting | Value |
| --- | --- |
| Start | `unified_slm_VFinal_F16A/4B/Final_CKPT` (also the case-study default) |
| Batch | 64 prompts (users) x 16 answers, sampled at temperature 1.0 / top-p 1.0 |
| Advantage | GRPO: reward minus the group mean, divided by the group std; no KL |
| Lengths | total context <= 25600 tokens; prompt <= 17408 (longer rows are dropped by the data step), answer <= 8192 |
| Update | one PPO epoch over one mini-batch; add 0.1 times SFT replay NLL before the same optimizer step |
| Actor | FSDP2, packed sequences, dynamic batch (49152 tokens per GPU), fused log-prob kernels, gradient checkpointing |
| Rollout | vLLM, TP 1, colocated (asleep while the actor trains; 0.75 of GPU memory), prefix caching with the 16 answers of a prompt on one replica, the inference chat template without thinking |
| Reward embeddings | Qwen3-Embedding-8B, vLLM servers on GPUs of their own (this node's last, or `EMBEDDING_NODE`'s `EMBEDDING_GPUS`, one server per GPU) |
| Validation | before training and every 100 steps: 64 held-out users x 16 answers at temperature 1.0 |
| Checkpoints | every 100 steps, with a Hugging Face copy |

## Multi-task SFT replay and forgetting evaluation

Replay is enabled by default (`SFT_REPLAY=1`); `SFT_REPLAY=0` disables replay and extra evaluation.
The default experiment name ends in `_replay`, so it does not accidentally resume a previous L1-only run.
The watchdog uses the same naming rule. An explicit `EXPERIMENT_NAME` still takes precedence.

The source is `yufan/user_profile_dataset`, **exactly the eight `SFT_*_V3` configs**, not `SFT_User_Profile_TestSet` or other versions.
Replay uses the **train** splits of all eight tasks, including normal L1 and L1 Negative.
The weights are the original SFT `V3_MIXTURE` weights; normal L1 has a 21% row-sampling probability.
The shared definition and
non-thinking tokenization live in `../user_profile_data.py`, also used by the SFT trainer.

Each RL step samples exactly **2 replay rows per data-parallel training GPU**, with replacement.
Each GPU runs **one** SFT micro-batch; there is no accumulation to a separate 64-row replay batch.
The global replay batch therefore contains 2 times the data-parallel GPU count (14 rows on 7 GPUs,
16 rows on 8 GPUs). Actor ranks read their own rows by an offset
index and tokenize them on demand; the full training corpus is not pretokenized or copied into each worker's
Python memory. Sampling depends on seed, training step and the data-parallel GPU count, so resuming at the
same step with the same GPU count reproduces the same samples.
Replay and reference PPL use fixed 2-row micro-batches, not dynamic token-budget packing. An odd final
PPL row is padded with a zero-loss duplicate, leaving the real test count and loss normalization unchanged.
Replay uses the SFT assistant-only labels, including EOS, and the same left-truncation policy,
with a 25600-token sequence limit.

The actor accumulates GRPO gradients and **0.1 times the replay answer-token-mean NLL**, then performs
**one** optimizer update and one scheduler update. There is no separate SFT optimizer step, no reference model,
and no change to L1 reward or advantages. The on-policy old-log-prob shortcut remains valid because replay
does not change weights before the GRPO loss is computed. Replay currently requires the launcher's synchronous
V1/FSDP2/vLLM packed-sequence setup, with one PPO epoch and one mini-batch per rollout batch.

The replay loss callback accepts and forwards the engine's optional `dp_group` argument to `sft_loss`.
Without it, the first auxiliary replay loss call fails before the joint optimizer step.

**Evaluation** includes normal L1 and all seven other tasks. Preparation pins the Hugging Face revision,
streams the first **up to 500 test rows per task**, and persists those exact rows in `eval.parquet`.
It does not filter out long test examples silently: an oversized prompt fails preparation and must be
resolved within the fixed context limit. Test examples are never sampled for replay.

At step 0, at every regular validation, and at every checkpoint save:

- Teacher-forced NLL/PPL on the reference **answer tokens**, at temperature 1, using the same SFT
  25600-token sequence limit. Loss is normalized by total answer tokens, not by an average of row perplexities.
- One generated answer per test row, temperature 0.6 / top-p 0.8, scored by the **existing SFT**
  `user_profile_rules.score_example` and `summarize_records`. This preserves task-specific guardrail metrics
  and truncation reporting; the L1 GRPO reward is not used for these tasks.
- Metrics are under `sft-eval/<V3 config>/`: `nll`, `ppl`, `samples`, plus the SFT guardrail metric names.
  Training logs `actor/sft_replay/nll` and `actor/sft_replay/loss`.
  Generated outputs and per-example rule results go to `outputs/<run>/sft_validation/<step>.jsonl`.

The original 64-user L1 RL validation and its `val-core` metrics/dumps are unchanged. If save and test
frequencies differ, a save-only step runs just the additional SFT evaluation, not another L1 validation.
At 500 rows per task, each evaluation generates up to 4000 answers and can be substantially slower than
L1-only validation. PPL evaluation sleeps colocated rollout replicas first and restores them afterwards.

| Environment variable | Default |
| --- | --- |
| `SFT_REPLAY` | `1`; `0` disables replay and extra evaluation |
| `SFT_REPLAY_COEF` | `0.1`; replay batch size is fixed at 2 rows per training GPU per step |
| `SFT_MAX_SEQ_LENGTH` | `25600`, for replay and reference PPL; cannot exceed 25600 |
| `SFT_EVAL_SAMPLES` | `500` per task; must be between 1 and 500 |
| `SFT_EVAL_MAX_RESPONSE_LENGTH` | `8192`, for guardrail generation: each answer gets at most this, within the context its prompt leaves. Test prompts have no separate limit; preparation fails if a test row's prompt + reference answer exceeds 25600 tokens (no row is silently dropped) |
| `SFT_DATA_REVISION` | `main`, resolved and pinned when preparing a new directory |
| `SFT_REPLAY_DIR` | `outputs/data/sft_v2_<checkpoint>_seq25600_test500` |

RL, replay and evaluation share a fixed maximum sequence/context length of **25600** tokens.
Generated responses are capped at **8192** tokens, leaving **17408** prompt tokens by default.
Enabling replay never enlarges the rollout context. The 49152-token RL actor budget is the sum of tokens
in a packed RL micro-batch, not the length of one sequence; SFT uses its separate fixed 2-row micro-batch.
Replay cache format v2 includes all eight training tasks. The default directory uses a new `sft_v2_`
prefix; explicitly pointing to an old seven-task cache fails before training. To refresh the data revision,
choose a new `SFT_REPLAY_DIR`; cached data remains pinned to its original revision.

```bash
# Normal replay run, embedding server on another node
EMBEDDING_NODE=node-1 bash l1/run_l1_grpo.sh
# Small smoke run; still covers every V3 task
NUM_TRAIN_BATCHES=2 SFT_EVAL_SAMPLES=2 LOGGER="['console']" EXPERIMENT_NAME=l1_replay_smoke \
  bash l1/run_l1_grpo.sh trainer.total_training_steps=2 trainer.save_freq=2 trainer.test_freq=2
```

## Following the reward

Every validation logs only the mean over all validation answers of fifteen signals (W&B / console, set by
`trainer.val_core_metrics` in the launcher): `val-core/user_profile_l1/<signal>` for `reward`, `n_interests`,
`coverage` (diagnostic only), `past_assignment`, `future_retrieval`, their diagnostic
`past_assignment_unweighted` / `future_retrieval_unweighted`, `json_valid`,
`rule_pass`, and the diagnostic answer shape: `topics_per_interest`, `evidence_per_topic` (distinct idx),
`citations_per_evidence` (topics citing each cited idx: 1 when no two topics cite the same action),
`interest_name_tokens` and `topic_tokens` (generation-tokenizer tokens, as the label token limit counts them),
each first averaged within an answer, over every interest and topic written, and skipped for answers without any;
and `name_rule_pass` (the share of an answer's English interests whose name passes E1 and E2, skipped for answers
without one), which should rise toward 1 over training.
Step 0 is the starting checkpoint, scored like `case_study/` scores it.
Each training step logs the same fifteen means over its rollouts
(`trainer.train_core_metrics`): `train-core/user_profile_l1/<signal>`,
`reward` being `critic/score/mean`;
the `training/`, `num_turns/`, `timing_s/`, `timing_per_token_ms/` and `prompt_length/` metrics are not logged
(`trainer.drop_metric_prefixes`).
The dumped answers are read without a GPU:

```bash
cd case_study
python layer1_sampling.py trend --validation_dir ../outputs/<run>/validation --output_dir ../outputs/<run>/validation
python layer1_sampling.py from_val --dump ../outputs/<run>/validation/300.jsonl \
    --val_data ../outputs/data/<data>/val.parquet --output_dir outputs/<run>_val_300
python layer1_sampling.py score --output_dir outputs/<run>_val_300 --checkpoint <ckpt_dir>   # report.html of step 300
```

`trend.md` has one row per validation step (reward, best of 16, each signal, answer length); watch `n_interests`
next to the reward. Older runs lack past retrieval metrics and included coverage in the reward, and runs before
`past_assignment` / `future_retrieval` logged the batch-pool `past_recall` / `past_precision` and the top-10
`future_recall` / `future_precision` instead, so compare
objectives by rescoring the same answers rather than directly comparing their rewards.
Runs from before the interest cap recorded `coverage` and `future_recall` over every interest
and `future_interest_hit` instead of `future_precision`; `from_val` + `score` rescore a step's answers with the
current reward (`score` needs Qwen3-Embedding-8B: `--embedding_url` of a running server, or a GPU).

## Crashes, restarts and the watchdog

A run launched again resumes from its latest `global_step_<N>` (`trainer.resume_mode=auto`). Crashed Ray workers can
keep GPU memory, so run `ray stop --force` first (`nvidia-smi` should then show the GPUs empty). `watchdog.sh` does
this unattended: every minute it restarts the embedding servers on `EMBEDDING_NODE` (each GPU of `EMBEDDING_GPUS`)
when a `/health` fails, relaunches
`l1/run_l1_grpo.sh` (after `ray stop --force`) when neither it nor `verl.trainer.main_ppo` has run for two checks, and
exits when `train.log` shows `Training Progress: 100%`. It takes the launcher's environment and arguments, launches
the run itself if it is not running, and is single-instance (a lock on `outputs/watchdog.lock`).

```bash
EMBEDDING_NODE=node-1 TEST_FREQ=50 SAVE_FREQ=50 setsid nohup bash watchdog.sh > /dev/null 2>&1 < /dev/null &
tail -f outputs/watchdog.log    # launches append to outputs/<EXPERIMENT_NAME>/launch.log
```

The driver's traceback is often secondary: when every reward call fails, validation stops at
`ValueError: Received an empty list as keys`. The cause is in the Ray workers' tracebacks, which Ray folds into
`[repeated Nx across cluster]` lines:

```bash
grep -a "AgentLoopWorker" outputs/<run>/train.log | grep -av "Using blocking\|Using dataset\|tracing_helper" | tail -40
```

On 8 A100s a first launch takes about 1 minute for Ray and the config, 1 for the actor weights, 5 for the vLLM
rollout engines and 3 or more for the step-0 validation; then about 4 minutes per step (64 x 16 answers), so one
epoch of about 3,080 steps (197,269 rows in batches of 64, less the rows skipped) is about 8.5 days (`trainer.total_training_steps=<N>` stops earlier). GPU utilization snapshots of
0% between rollout and training (vLLM sleep, weight sync, reward) are normal; the step counter in `train.log` is what
shows progress.

## Data and reward pools

`RL_User_Profile_Layer1_V1` (folder `User_Profile_Layer1_For_RL_V1`, Parquet) of `yufan/user_profile_dataset` has
two splits with disjoint users, one row per user: `train` (197,269 rows in 40 shards) and `test` (1,976 rows).
A row is `{"user_id", "past_behaviors", "future_behaviors", "language"}`, behaviors `{"date", "source", "action",
"action_idx", "action_freq"}` (`action_idx` is not used; `action_freq`, the corpus occurrences of the normalized
action text, weighs the action in the reward and goes to `extra_info` `past_freq` / `future_freq`; `language` sets
the batches): one history window of the
user and the actions after it (at least 10).
`l1/prepare_data.py` builds one prompt per user exactly as the inference and the case study do
(`load_users` + `dedupe`, `layer1.fit_prompt` / `build_message`) and takes the rows in the seeded random order of
`rl_data.row_key` over the user_id (the order the case study uses too): the training rows from `train`, cut into
**single-language batches** of 64 (the row's `language`; each language's remainder, at most 63 rows, is dropped; the
batches in a seeded random order), and the 64 validation prompts from `test`, grouped by language. A batch is the
reward's candidate pool, and in a mixed batch about 7% of the users have no same-language peer (21% at most 3), so
their future actions are told apart by the language alone, and language or place words in labels pay (the anchors
of the first runs). Each validation language has its own pool, `val-<language>`, topped up to 64 users with the
next same-language `test` users (their future actions only). `meta.json` lists the batches per language and the
users of each validation pool. Only the user_id column is read to order the rows; the
candidate rows are then read file by file.
Each row carries its user's cleaned future actions (`reward_model.ground_truth`, with date and source in
`extra_info.future`), the Layer-1 user message, its `batch_id` and its source `file` / `row` (`extra_info`).

verl computes rewards one answer at a time in its reward workers, so both candidate pools of every batch are written
ahead (`pools.parquet`, one row group per batch, columns `batch_id`, `past_actions`, `future_actions`) and looked up
by `batch_id`. Pool format version 4 (single-language pools) is recorded in `meta.json`. Past actions are parsed from the actual prepared
prompts, not from the untrimmed source history. The pools represent the current batch only because
verl reads the rows in order: the launcher sets `data.shuffle=False` and `data.filter_overlong_prompts=False`, and
the data step already dropped every row verl could reject.

The embeddings come from the vLLM server of the Run section (on this node it logs to
`outputs/<run>/embedding_server.log`; verl splits each step's 64 x 16 answers evenly over the training GPUs). The
reward workers are CPU-only Ray actors: each asks the server for its batch's two pools once per batch and for the queries
of every answer (retrying for about 3 minutes, long enough for the watchdog to restart a server), then ranks them
(`L1_REWARD_NUM_THREADS`, default 8 torch threads) and runs the rules with the fastText language model. verl does not
pass the finish reason, so an answer cut at the response length is judged on its text (it is not valid JSON, so it
gets 0).

Focused CPU logic tests, with deterministic mock embeddings (no model downloads or GPUs):

```bash
PYTHONPATH="$PWD" python3 -m unittest l1.test_l1_reward -v
```
