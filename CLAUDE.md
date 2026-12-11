# When user gives instructions, push back if you think the user is wrong. Do not accept everything the user says as source truth. Use your best judgement but share your reasoning with the user and provide both options. Always go with what the user chooses after this.

Whenever building new code, try to reuse as much code as possible. If the new functionality overlaps heavily with other parts of the code, find a way to abstract and reuse the logic instead of duplicating the functionality.

Always keep the CLAUDE.md file up to date to reflect the current functionality and architecture of the code.

Avoid abbreviating terms, and if you are going to use an abbreviation, explain it don't assume I know what an abbreviated term is.

When analyzing results, explain to me the quantities that are being logged, their meaning as well as why use them.

Avoid overtesting, if creating tests these should be separated into unit tests (test one functionality) and integral tests (test a set of functionalities that need each other to work).

## Repository state (re-initialized 2026-10-30)

This repository was re-initialized on 2026-10-30 as one commit
(`5dec808 first commit`). It holds a pruned copy of the earlier
`morphology-learning` project. `pyproject.toml`, the committed Hydra artifact
`multirun.yaml` and the per-trial cluster scripts still name that project.

What remains:
- **Training stacks:** `mappo_jax` and `rmappo_jax` (JAX). MAPPO =
  Multi-Agent Proximal Policy Optimization: PPO with a centralized critic.
- **Environments:** the rover domain (`environments/rover/`), the shared
  sector binning in `environments/sectors.py`, and since 2026-12-08 SMAX
  (`environments/smax/`, trained by `rmappo_jax` since the same day) with the
  config helpers
  both domains share (`environments/config.py`).
- **Config (`conf/`):** algorithm groups `mappo_jax` and `rmappo_jax`, 5 rover
  env groups, 3 model groups (`mlp` for `mappo_jax`; `rmappo`, `mappo_mlp` for
  `rmappo_jax`), the seed list and the joblib launcher.
- **Tooling:** `train.sh`, `train_batches.sh`, `scripts/` (cluster launchers,
  progress helper, notebook cleaner, `view_results.sh`), `plotting/`, and the project skill
  `.claude/skills/explain-diff`.

Removed, code and documentation alike: the PyTorch stacks `mappo` and
`mappo_vanilla` (deleted 2026-10-30, after the re-initialization), the Box2D
suite, the MJX (MuJoCo XLA) suite, the SMAClite and SMACv2 StarCraft
wrappers (SMAX, removed too, came back on 2026-12-08: see the SMAX section),
`feudal_mappo_jax`, `simplified_feudal_mappo_jax`, the hierarchical
skill controller, DCG (Deep Coordination Graphs) and its macro-action variant,
the oracle difference rewards, and the `hypergraphs/` package. Their
documentation, every measured result included, is the CLAUDE.md of commit
`5dec808` (`git show 5dec808:CLAUDE.md`); the torch stacks' code is in that
commit too. The rest of the removed code is not in this repository's history:
it is in the old project's repository, `/home/magraz/morphology-learning`.
Results of removed environments are still on disk under
`experiments/results/` (git-ignored).

### Fixes applied 2026-10-30

The pruning had left the JAX stacks unable to run. Fixed:
- `conf/config.yaml` defaults are now `algorithm: rmappo_jax`,
  `env: rover_2poi_c2`, `model: rmappo` (they named deleted groups, so every
  composition without `model=` failed, including 20 of the 35 rover tests).
  `uv run python train.py` with no arguments now trains.
- `mappo_jax/run.py:make_env` builds only the rover domain. The MJX and SMAX
  branches imported deleted modules at module level and compared against
  deleted `EnvironmentEnum` members. `view()` lost its MJX and SMAX rendering
  paths and raises `NotImplementedError` for a non-rover env.
- `mappo_jax/trainer.py` lost the decision-aligned difference-reward path,
  which imported the deleted macro wrapper.
- `TrainingStatsTracker` moved, unchanged, from the deleted
  `mappo_vanilla/trainer_components/stats_tracker.py` to
  `algorithms/mappo_jax/stats_tracker.py`.
- `conf/model/mlp.yaml` (`hidden_dim: 168`) restored from the old project as
  `mappo_jax`'s model group.
- `test_every_rover_variant_composes_and_builds` now allows a variant its own
  `sensor_radius`.

Verified: all 66 tests in `algorithms/tests` pass. On the CPU,
`rmappo_jax` (defaults) trains, resumes with `checkpoint=true`, evaluates and
renders; `mappo_jax` with `model=mlp` trains and renders.

### Loose ends (not fixed)

- **Env groups renamed without their callers (commit `2fa6f43`, 2026-11-02).**
  `rover_2poi_c2` → `rover_4a_2poi_c2`, `rover_2poi_c8` → `rover_16a_2poi_c8`,
  `rover_4poi_c1234` → `rover_4a_4poi_c1234`, `rover_6poi_c3_ring` →
  `rover_6a_6poi_c3`, `rover_6poi_c8-4-4-8-4-4` → `rover_16a_6poi_c844844`; the
  `_diffrew` groups were deleted. `conf/config.yaml`'s default env and the
  tests in `algorithms/tests/` were moved to the new names on 2026-12-01
  (before, a bare `uv run python train.py` failed, and so did the tests that
  loaded an old name, 30 when found on 2026-11-03). Still on the old names:
  docstrings, the launch lists in
  `train_batches.sh` and `scripts/hpc/experiment_batch*.sh`, and the variant
  names in this file. The base group's `rate` is now 0.1 (was 0.05); the
  tests that time a variant's depletion pass at that rate (2026-12-01).
  Renamed again on 2026-11-03 (uncommitted): `_ord<levels>` → `_ord` (e.g.
  `rover_4a_2poi_c2_ord01` → `rover_4a_2poi_c2_ord`) and `_implicit012` →
  `_implicit`. `ROUTE_PLANS`, `scripted_steps.py` and the route tests were
  moved to the current names on 2026-11-04.
- **`_ord` comments copied from the unordered groups** (found 2026-11-03):
  `rover_4a_4poi_c1234_ord` says the POIs "can be worked in parallel by
  sub-teams", but its strict order (0-1-2-3) lets only one POI pay at a
  time. (`rover_6a_6poi_c3_ord`'s header, which described the old single
  ring, was rewritten on 2026-11-06.) Since commit `28bb856` (2026-11-05) `rover_4a_4poi_c1234_ord`
  inherits `rover_4a_4poi_c1234` (`sensor_radius: 2.0`). Before, it restated
  the layout from `rover_4a_2poi_c2` and sensed globally; its runs on disk
  (trained 2026-11-05 before that commit) most likely did.
- **`rover_16a_6poi_c844844_ord` and `_ord_hidden` sense globally** (found
  2026-11-05): the `_ord` group restates its layout from `rover_4a_2poi_c2`
  and lost `sensor_radius: 4.0` in commit `9211f61`, while
  `rover_16a_6poi_c844844` senses within 4.0. Their runs on disk trained with
  global sensing, so the pair differs in sensing as well as in order, and the
  "Where hiding acts" note below (a 4.0 radius keeps locked POIs out of range)
  does not hold for them.
- **No `reward_base` before 2026-11-05.** Runs trained before it existed have
  no `reward_base` series. A finished run cannot be backfilled (only the last
  model is saved; `evaluate=true` prints its final value). A resumed one reads
  NaN up to its first new evaluation.
- **Runs on disk that no longer match their yaml** (found 2026-11-05).
  `rover_6a_3poi_c3_implicit_ord_hidden` inherited `rover_6a_3poi_c3_implicit`
  instead of `..._ord`, so its runs trained the unordered env (their results
  match `rover_6a_3poi_c3_implicit`'s); the yaml was fixed on 2026-11-05.
  The same day POI 1 and POI 2 of every `rover_{3a,6a}_3poi_c3_implicit*`
  group grew from radius 0.6 / 0.3 to 0.75 / 0.5; their runs on disk used the
  old radii. Retraining writes into the same results directories, where
  `checkpoint=true` skips the old runs as finished: move them first.
- **Every `_hidden` run on disk predates `hide_when_used_up: true`
  (2026-11-17).** That day every `_hidden` group (all 70: `_ord_hidden`,
  plain `_hidden`, and their `_gs` children, through the 23 `_ord_hidden`
  files they all inherit) started hiding used-up POIs. Every run before
  then, about 1,475 trial directories in 34 groups, trained with them
  sensed. The results were left in place (the author's choice). So:
  - `checkpoint=true` skips those runs as finished;
  - `evaluate=true` and `view=true` on one of them need
    `env.pois.hide_when_used_up=false` on the command line
    (`scripts/view_results.sh` cannot pass it). Without it the old policies
    are scored silently under the new observation, which has the same width;
  - every measured `_hidden` / `_ord_hidden` result in this file is the
    used-up-visible version.

  Not smoke-run or tested after the change (the author's request).
- **Every `manager_masks_reward` run on disk predates the unmasked manager
  reward (2026-12-07).** That day the reward mask changed from "a hidden POI
  pays nothing and keeps its budget; both learners train on the gated reward"
  to "only the rovers' pay is masked; the world drains as usual and the
  manager trains on the unmasked G" (see the rmappo_jax manager section).
  - Affected: 570 trials, i.e. 57 result folders of 10 trials under
    `rmappo_manager_masks_reward` and `rmappo_manager_masks_reward_critic_mask`,
    in the `_gs` groups of the grid and implicit families (found
    2026-12-07).
  - The results were left in place (the author's choice). So:
    - `checkpoint=true` skips those runs as finished: move them before
      retraining the two groups;
    - `evaluate=true` and `view=true` are not affected, because evaluation
      never masks the reward.
- **`rover_6a_6poi_c3` moved to two rings (2026-11-05).** Before: six POIs at
  rate 0.1 on one radius-3.5 ring in a 10×10 arena. Now: a 14×14 arena
  centred on (7, 7), three slow POIs (0.01) on an inner radius-2.5 ring and
  three fast ones (0.2) on an outer radius-6.0 ring. Its
  40 runs on disk (`experiments/results/rover_6a_6poi_c3/{rmappo,mappo_mlp}{,_diffrew}`)
  trained the single ring. Move them before retraining, for the reason given
  above. `view=true` and `evaluate=true` on them now build the two-ring
  layout. Since commit `28bb856` (same day) `rover_6a_6poi_c3_ord` inherits
  `rover_6a_6poi_c3`, so it and `_ord_hidden` are ordered versions of the
  two-ring layout. Their runs on disk (trained earlier that day) most likely
  used the single ring. Their `ROUTE_PLANS` entry was rewritten for the two
  rings on 2026-11-06.

- **GPU training is not reproducible from one process to the next** (found
  2026-11-09). On the GPU, the same group, model and seed run in two
  processes already differs in the first rollout (critic values by up to
  7e-4), and by the second update the actions differ by 0.4. On the CPU the
  two processes are bit-identical. XLA chooses GPU kernels per process, and
  different kernels round differently; RL amplifies the rounding into
  different trajectories. `XLA_FLAGS=--xla_gpu_deterministic_ops=true` made
  separate GPU processes bit-identical (RTX 4080 SUPER, 69 ms per
  `rmappo` update with or without it; not measured with 16 trials per H100).
  No launcher sets it yet. Consequences:
  - Trial *t* of two arms shares a seed, but on the GPU that does not pair
    the runs. Compare arms over trials, never trial by trial.
  - With one rover, `difference_rewards` equals `shared_reward` bit for bit
    (removing the only rover leaves every coupling-1 POI unmet, so
    `D = G`), and the critic head has width 1 either way: the `_diffrew`
    arms of the `rover_1a_*` groups compute what their shared arms do. On
    the CPU, or on the GPU with the flag, they reproduce them exactly. The
    `rover_1a_3poi_c1_implicit` `rmappo` / `rmappo_diffrew` curves differ
    (5 vs 7 of 10 trials reach ~6; Fisher exact p = 0.65) only through this
    GPU noise, so in effect those are 20 independent seeds of one method.
- **The load check misses parameters a file has and the config lacks**
  (found 2026-12-08). `flax.serialization.from_bytes` drops them without a
  word (flax 0.12.7), and `run.check_loaded_shapes` compares only the
  shapes of the parameters both have. A file trained with the input
  LayerNorm, loaded under `use_feature_normalization: false`, therefore
  evaluates and renders with that layer silently removed (checked: an
  `rmappo` run evaluated as `rmappo_noln`). The reverse (missing
  parameters) raises. The model groups cannot reach it, because each loads
  its own results directory. Only a command-line override of a
  parameter-removing key can, e.g. `model=rmappo
  model_params.use_feature_normalization=false evaluate=true`. Not fixed:
  comparing the file's keys with the template's would close it.
- **`view=true` fails on SMAX runs** (2026-12-08, the author's choice: no
  SMAX renderer yet). `scripts/view_results.sh`, which renders every
  `experiments/results/<env>/<model>/<TRIAL>`, therefore lists each SMAX run
  as failed and exits 1. Name the rover groups as arguments to skip them.
- `conf/model/mlp.yaml` is missing again (found 2026-10-30, after the restore
  above; never committed), so `algorithm=mappo_jax model=mlp` fails with
  `Could not find 'model/mlp'`. Its content was `# @package _global_` and
  `model_params: {hidden_dim: 168}`.

- `conf/algorithm/mappo.yaml` and `mappo_vanilla.yaml` remain, but `_dispatch`
  has no case for them: `algorithm=mappo` ends in an `UnboundLocalError` on
  `runner`.
- `algorithms/runner.py`, `algorithms/utils.py`, `algorithms/create_env.py` and
  `algorithms/tests/_rollout_utils.py` were used only by the torch stacks and
  are imported by nothing (`_rollout_utils.py` imports the deleted `mappo`).
- `mappo_jax/mappo.py`'s `squash`, `advantage_correction` and
  `masked_statistics` arguments, and `MAPPOCritic.head_init_scale`: their only
  callers were the feudal stacks. All default to off. The env hooks
  (`avail_actions`, `global_state`, `info["active"]`, per-agent rewards) are
  generic and kept, though no current env uses them.
- `environments/types.py:EnvironmentParams` is never instantiated.
- `requirements.txt` starts with `-e ./smaclite`, which does not exist, so the
  README's `uv pip install -r requirements.txt` fails. `uv sync` (from
  `pyproject.toml`) works.
- `pyproject.toml` depends on `mujoco-mjx`, `mvlearn`, `seaborn`, `dill`,
  `gymnasium[box2d]`, `pygame-ce` and `scikit-learn`, which no live code
  imports. torch is still needed: `test_rmappo_jax.py` checks the GRU against
  `torch.nn.GRU`. `jaxmarl` is used by the SMAX domain and the standalone MPE
  demo script.
- The virtual environment has both `jax-cuda12-*` and `jax-cuda13-*` plugins.
  Every run prints a `PJRT_Api already exists for device type cuda` traceback
  while JAX discovers them; it is non-fatal.
- The README's "Feudal goal visualization" section documents removed code.
- `conf/algorithm/rmappo_jax.yaml` says `n_total_steps` is "the repo's 1e8";
  the value is 1e7.
- Launch scripts: `scripts/hpc/experiment_batch.sh`, `experiment_set.sh`,
  `experiment.sh` and `experiment_trial.sh` list removed groups;
  `run_trial_cpu.sh` and `run_trial_cpu_evaluate.sh` call the retired
  `run_trial.py`; `run_trial_gpu.sh`, `run_trial_gpu_wildwood.sh` and
  `run_watchdog*.sh` hardcode `.../morphology-learning/...` paths on the
  cluster. Set up for the rover groups: `train_batches.sh`,
  `experiment_batch_node.sh`, and `run_node_gpu.sh`, which finds the repository
  relative to itself.

## Experiment config: Hydra is the sole path (`conf/` + `train.py`)

Runs are launched only through the Hydra entry point `train.py`. It composes a
run from orthogonal groups (**algorithm × env × model × seeds**), resolves it,
and hands it to `_dispatch(algorithm, exp_dict, env_config, batch_dir,
results_dir, trial_id, view, checkpoint, evaluate, debug)` in
`algorithms/algorithms.py`. `_dispatch` builds the algorithm's
`Experiment(**exp_dict)`, constructs its Runner, and calls `train()`, `view()`
or `evaluate()`.

- Dispatch cases: `mappo_jax` (`MAPPO_JAX_Runner`) and `rmappo_jax`
  (`RMAPPO_JAX_Runner`). `debug=true` disables JAX compilation
  (`jax_disable_jit`).
- Paths: results go to
  `experiments/results/<env group>/<model group>/<trial_id>/{logs,models}`. The
  algorithm is not in the path, so two algorithms must never share a model
  group name. `batch_dir` (`experiments/yamls/<env group>`) is a legacy
  argument nothing reads now.
- A numeric `trial_id` indexes `params.random_seeds` (`conf/seeds/standard.yaml`,
  30 seeds). Any other id uses the first seed (118). Use a non-numeric id
  (e.g. `trial_id=smoke`) for smoke runs.
- `conf/config.yaml`: the defaults list (`algorithm: rmappo_jax`,
  `env: rover_4a_2poi_c2`, `model: rmappo`, `seeds: standard`, `_self_`) and the
  top-level `device` (`cpu`), `trial_id`, `view`, `view_dir` (see JAX MAPPO's
  `view=true`), `checkpoint`, `evaluate`, `debug` and `n_jobs`. The defaults must stay a runnable combination: the
  rover tests compose this file too. Group order sets precedence (later wins):
  the algorithm supplies the base `params` / `model_params`, the env group may
  override `params`, the model group overrides `model_params`, and the seeds
  group injects `params.random_seeds`. `hydra.job.chdir=false`,
  `output_subdir: null` and empty log handlers keep the working directory and
  results paths untouched.
- Every group file must start with `# @package _global_` and put
  `params:` / `model_params:` / `env:` at column 0. Without the header Hydra
  nests the keys under the group's own node, where nothing reads them, and the
  run silently uses the algorithm defaults. This cost 12 full runs once.
- Groups present:
  - `conf/algorithm/{mappo_jax,rmappo_jax}.yaml` (plus the stale
    `mappo.yaml` / `mappo_vanilla.yaml`, see Loose ends);
  - `conf/env/rover_*.yaml` (5 variants, see the rover section);
  - `conf/env/smax_*.yaml` (6 maps, `rmappo_jax`'s `rmappo` / `mappo_mlp`
    and, since 2026-12-10, `rmappo_manager` / `rmappo_manager_critic_mask`
    groups, each with its `_noln` twin: see the SMAX section);
  - `conf/model/mlp.yaml` (`mappo_jax`), `conf/model/{rmappo,mappo_mlp}.yaml`
    and their `_diffrew` twins (`rmappo_jax`; the twins also set
    `env.reward.mode: difference_rewards`), and `conf/model/rmappo_manager.yaml`
    (`rmappo` plus the POI manager masking the observation: rover POIs, or
    SMAX enemies since 2026-12-10, see the rmappo_jax section), and
    `conf/model/rmappo_manager_masks_reward.yaml` (`rmappo_manager` plus
    `manager_masks_reward`, same section), and
    `conf/model/rmappo_manager_masks_reward_only.yaml`
    (`rmappo_manager_masks_reward` with `manager_masks_observation: false`:
    the mask gates the reward only, same section), and their `_critic_mask`
    twins `conf/model/rmappo_manager_critic_mask.yaml`,
    `conf/model/rmappo_manager_masks_reward_critic_mask.yaml` and
    `conf/model/rmappo_manager_masks_reward_only_critic_mask.yaml` (plus
    `critic_sees_manager_mask`, same section), and
    `conf/model/rmappo_manager_masks_reward_only_per_update.yaml` and its
    `_critic_mask` twin (`manager_action_resolution: per_update`: a bandit
    rewarded by the rovers' learning progress, same section), and
    `conf/model/rmappo_actor_gs.yaml` and
    `conf/model/rmappo_manager_actor_gs.yaml` (`rmappo` /
    `rmappo_manager` plus `actor_sees_global_state`: the rovers' actor reads
    the global state, see the rmappo_jax section), and one `<group>_noln`
    twin of each of the 14 groups above (`use_feature_normalization: false`:
    no input LayerNorm, see the rmappo_jax section). Each stack rejects the other's
    groups with a `TypeError` before any results directory is created;
  - `conf/seeds/standard.yaml`;
  - `conf/hydra/launcher/joblib_auto.yaml`.
- Run, and sweep (add `hydra/launcher=joblib_auto` for local parallelism):
  ```
  uv run python train.py                                   # rmappo_jax, rover_4a_2poi_c2, rmappo
  uv run python train.py algorithm=mappo_jax model=mlp trial_id=0
  uv run python train.py -m env=rover_4poi_c1234 model=rmappo,mappo_mlp trial_id=0,1,2
  ```
  A `-m` sweep writes `multirun.yaml` into the repository root, because the
  sweep directory is `.`. The committed `multirun.yaml` is such an artifact, not
  config.
- **Adding an env group:** create `conf/env/<name>.yaml` with an `env:` block
  naming an `environment` that `mappo_jax.run.make_env` builds (add a branch and
  an `EnvironmentEnum` member for a new environment). The rover and SMAX
  builders validate their keys (`make_rover_env` / `make_smax_env` raise on
  any unknown key, through `environments.config.checked_env_keys`). A builder
  that pulls named keys with `.get()` ignores a misspelled or misindented key
  silently; that once doubled a group's batch through an `n_steps` indented
  under `env:`.
- **Hardware must not change the optimization trajectory.** The machine decides
  how fast data is gathered, never what the optimizer sees.
  1. **The batch is config, not hardware.** The JAX stacks' per-update batch is
     `params.n_steps * env.n_envs` (`n_steps` is the static length of the
     jitted collection scan), so `n_envs` must be a literal in the env group.
     (The removed torch stacks had an explicit `params.batch_size` instead,
     because their `n_envs` was a core count.)
  2. **`n_envs` lives in the env group, never in `_self_`.** Being last in the
     defaults list, a value in `conf/config.yaml` would override every group.
     The rover groups set a literal `n_envs: 32`, a vmap width and therefore a
     hyperparameter. Keep it identical across compared arms.
- **Parallelism.** `train.py` registers two resolvers at import: `${cores:}`
  (usable cores from the CPU-affinity mask, so it respects `taskset`, cgroup
  and SLURM limits) and `${envs_per_job:<n_jobs>}` (`max(1, cores // n_jobs)`).
  No current group uses them; they served subprocess environments.
  `hydra/launcher=joblib_auto` runs `n_jobs` sweep jobs at once.
  `MAPPO_JAX_Runner` deliberately does not import torch.

### Cluster launch (`scripts/hpc/`, see `usage.md`)

See Loose ends for which scripts still work.
- `run_trial_gpu.sh` / `run_trial_gpu_wildwood.sh` submit
  `train.py ... checkpoint=true` under the job name
  `<trial>_<model>_<algorithm>_<batch>`. Both source `gpu_job_preamble.sh`
  (job info, `module load`, `nvidia-smi` check).
- `experiment_batch.sh` writes a ledger,
  `job_tracking/<algorithm>_<batch>_latest.csv`, once at launch (rows through
  `submit_and_record.sh`), and starts `watchdog_loop.py`, which runs
  `watchdog_jobs_v2.sh` every 10 minutes.
- **Watchdog.** A ledger job counts as done when `sacct` reports `COMPLETED`
  for its ledger ID **or** for any job with its name submitted since the
  ledger's timestamp. Before 2026-10-15 only the ledger ID was checked, so a job
  resubmitted after `TIMEOUT` was resubmitted every cycle forever. Each such
  rerun loaded the finished checkpoint, ran no updates and exited 0. A failed
  `sacct` query aborts the cycle instead of resubmitting every job.
  `COMPLETED` only means `train.py` exited 0; any other final state, a config
  error included, is resubmitted on every cycle.
- **All trials in one node job (`experiment_batch_node.sh`).** For trials small
  enough that many share a GPU (rover).
  - Edit `RUN_NAME` and the lists at its top (currently `RUN_NAME=rover`, the 5
    rover groups × `mappo_mlp`/`rmappo` × trials 0-9, `rmappo_jax`), then
    `bash scripts/hpc/experiment_batch_node.sh`.
  - It writes `job_tracking/<algorithm>_node_<RUN_NAME>_trials.tsv`, submits one
    job `0_node_<algorithm>_<RUN_NAME>` through `run_node_gpu.sh`, writes a
    one-row ledger, and starts a watchdog with
    `run_watchdog.sh --run-script run_node_gpu.sh`.
  - It refuses to launch while that job or its watchdog is queued: two jobs on
    one list would train the same trials into one results directory.
  - The job runs `uv sync` and a JAX GPU check once, sets `UV_NO_SYNC=1`, then
    runs `train_batches.sh` with `TRIALS_FILE`, `GPUS` from its own
    `CUDA_VISIBLE_DEVICES` and `N_PARALLEL=TRIALS_PER_GPU`.
  - Resources (top of `run_node_gpu.sh`): 1 GPU on `dgxh-[1-4]` (`preempt`
    partition, `--requeue`), 16 trials per GPU, 20 cores, 96 GB, 24 h,
    progress every 600 s. Sizing, from a 16-rover `rmappo` trial: 2.6 GB of GPU
    memory, 2.4 GB of RAM, about one core and 1.2 s per update. Speed with 16
    trials on one H100 is not measured.
  - Restart: a preemption requeues the job; a timeout or failed trial gets a
    watchdog resubmission (`COMPLETED` needs every trial to finish). Both rerun
    the whole list with `checkpoint=true`, so finished trials exit at once.
  - `run_node_gpu.sh` takes the watchdog's five ledger columns and refuses any
    experiment column other than `node`.
  - Unverified on the cluster: `--nodelist=dgxh-[1-4]` with `--nodes=1`, and
    whether SLURM's kill reaches the trials' process groups under
    `ProctrackType=proctrack/pgid` (`cgroup` is fine).
  - Tested 2026-10-28 with fake `sbatch`/`squeue`/`sacct` (launch, duplicate
    guard, watchdog cycles), and the generated job on the local GPU, including
    SIGTERM, requeue resume and an all-finished rerun.

### Local multi-trial launch (`train_batches.sh`, repository root)

The local counterpart of `experiment_batch.sh`. Edit `BATCH_NAMES` /
`EXPERIMENT_NAMES` / `ALGORITHM` / `TRIAL_START..TRIAL_END` at its top
(currently the 5 rover groups × `mappo_mlp`, `rmappo` × trials 0-9 under
`rmappo_jax`), then `bash train_batches.sh`.
- It calls `train.sh` once per trial. `train.sh` passes `checkpoint=true`, so a
  re-run resumes unfinished trials, and it exits with the trainer's status.
  Both launchers check that every named config file exists first
  (`scripts/check_conf_groups.sh`).
- Environment variables:
  - `N_PARALLEL=<k>`: k trials at once on the GPU. `0` = CPU slots only.
  - `CPU_SLOTS="4 6"`: extra slots on the CPU, one per space-separated entry,
    each a comma-separated list of logical CPUs (`taskset -c` numbering). A CPU
    trial runs under `JAX_PLATFORMS=cpu` and `taskset`. GPU slots fill first.
    The script refuses malformed slots, unusable CPUs and duplicates, and warns
    about efficiency cores (`/sys/devices/cpu_atom/cpus`, Intel hybrid CPUs).
  - `GPUS="0 1"`: `N_PARALLEL` slots per listed GPU, each trial with
    `CUDA_VISIBLE_DEVICES` set to its slot's GPU.
  - `TRIALS_FILE=<tsv>` (with `ALGORITHM` in the environment): replaces the
    lists. Header `batch<TAB>experiment<TAB>trial`, then one trial per line.
  - `DRY_RUN=1`: list the trials only.
  - `PROGRESS_INTERVAL` (default 300 s, `0` = off).
- **It prints nothing once a run starts** (the author's request, 2026-10-28).
  Only errors before any trial runs, and the dry-run listing, reach the
  terminal. Everything goes to `logs/train_batches/<timestamp>/`:
  `<batch>__<experiment>__<trial>.log` per trial, `train_batches.log` (plan,
  warnings, started/finished lines, final summary), `progress.log`,
  `summary.tsv` (status and device per trial: `gpu`, `gpu:<id>` or
  `cpu:<CPUs>`), `trials.tsv`, `train_batches.pid`, `train_batches.host` and,
  inside SLURM, `slurm_job` (job id and restart count). The device column is the
  only record of which backend trained a trial.
- `bash scripts/train_batches_progress.sh [logs/train_batches/<timestamp>]`
  prints every trial of a run (default the latest): percentage from the trial's
  last `Steps: <done>/<total>` line, time left from the speed over its last 100
  such lines, and state (running, done, failed, queued). From another host it
  calls a run live only while `scontrol` reports its job RUNNING with the same
  restart count.
- A failed trial does not stop the rest; the script exits 1 if any failed. A
  trial whose `train.py` command line is already running is skipped, so two
  processes never share a results directory. It warns about processes holding
  ≥ 500 MiB of GPU memory, and when 4.5 GB per concurrent trial exceeds the
  available RAM (or `SLURM_MEM_PER_NODE`).
- **GPU memory with `N_PARALLEL > 1`:** unless a JAX memory variable is set, it
  exports `XLA_PYTHON_CLIENT_PREALLOCATE=false` (JAX otherwise reserves 75% of
  the GPU per process). Splitting the GPU with `XLA_PYTHON_CLIENT_MEM_FRACTION`
  failed: XLA's CUDA graphs and cuSolver handles need memory outside that pool,
  and trials died at init or minutes in.
- It exports `PYTHONUNBUFFERED=1`, or logs show nothing until exit.
- Ctrl-C (or TERM/HUP/QUIT) stops every running trial's process group (each
  trial runs in its own). Further signals are ignored during cleanup, and
  groups still alive after 10 s are SIGKILLed.
- ⚠ **It waits with `wait <pid>` and polls every 2 s, never `wait -n`.** Before
  bash 5.3, `wait -n` skips a job whose end the shell already reported and
  waits for the next one. In the final wait that was the never-ending progress
  monitor, so a finished run hung (seen on the cluster, 2026-10-28).
- Measured on the removed MJX groups (2026-10-24): a CPU trial on one
  performance core was as fast as a GPU trial sharing the GPU, and efficiency
  cores were about 2x slower. Not measured on rover.

## Plotting (`plotting/plot_training_stats.ipynb` + `plotting/config.yaml`)

`config.yaml` selects runs as `batches` × `experiments` × `trials` under
`base_path` (currently `/home/magraz/learned_reward/experiments/results`, an
uncommitted change). It is set to the rover groups and `rmappo` / `mappo_mlp`.
Cell 0 defines `load_reward_runs(batches)` and
`summarize_rewards(df, group_cols)`, which give the mean ± standard error of the
mean over trials at each exact `total_steps`. Both reward figures use them.
- **SMAX batches plot the win rate (added 2026-12-11).**
  - `plotted_metric(batch)` (cell 0) picks the series from the batch name. A
    batch whose name contains `smax` plots `win_rate`: the share of
    deterministic evaluation episodes won, in [0, 1]. Every other batch plots
    `reward`.
  - `load_reward_runs` puts the chosen series in the runs' `reward` column, so
    cells 1-3 plot it unchanged. It raises a `KeyError` on a run without that
    series.
  - Y labels and titles name what is plotted (`metric_axis_label`,
    `set_metric_ylabel`, e.g. "Win rate / Reward by batch").
  - The check is on the batch (env group), the part of the path that names
    SMAX. A SMAX name in `experiments` finds no runs, because the path is
    `<batch>/<experiment>/<trial>`. Nothing is printed when that happens:
    cell 2 drops the missing paths, and only its trials table shows 0.
  - A `max_rew_possible` entry for a SMAX batch is in win-rate units (at most
    1.0).
- **Single reward plot (cell 1):** every batch in `batches` on one axis.
- **Multi-batch reward grid (cell 2):** one subplot per batch in
  `multi_batches`, filled row by row, the same `experiments` and `trials` in each,
  one shared legend. Each experiment keeps one color across subplots, assigned
  by its position in `experiments`; `plot_colors` can override it by experiment
  name (a `batch/experiment` key has no effect here). The cell prints a table
  of the trials found. Skipped if `multi_batches` is absent.
  - `multi_batches_n_columns` (added 2026-11-13, currently 4): the number of
    columns. The rows follow: the fewest that hold every batch (48 batches at
    4 columns: 12 rows). Absent or `null`: `ceil(sqrt(n))` columns. Capped at
    the number of batches; anything but a positive integer raises a
    `ValueError`. 4 puts one family (base, `_hidden`, `_ord`, `_ord_hidden`)
    on each row, as `multi_batches` lists them.
  - `multi_batches_share_y_axis` (added 2026-11-09, default `false`): `true`
    gives every subplot the same y range, covering every batch's curves and
    `max_rew_possible` line. Only the first column then keeps y tick labels.
    `false` scales each subplot to its own data.
  - `multi_batches_share_y_axis_by_row` (added 2026-11-18, default `false`,
    currently `true`): `true` gives every subplot of a row the same y range,
    covering every curve and `max_rew_possible` line in that row (matplotlib's
    `sharey="row"`), so the subplot with the widest range sets it. Only the
    first column keeps y tick labels. Ignored when
    `multi_batches_share_y_axis` is `true`. Both grids get it through
    `make_multi_batch_grid`.
  - **Since 2026-12-11 both flags share a range only between subplots of the
    same series** (`plotted_metric`), so a win-rate subplot beside a reward
    subplot keeps its [0, 1] range.
    - `make_multi_batch_grid(batches)` takes the batch names instead of their
      number, and links the shared axes itself (`ax.sharey`).
    - A subplot keeps its y tick labels and y label only when it is the
      leftmost of its row plotting its series (`first_in_row_with_metric`).
      With one series that is the first column, as before.
    - Rover-only grids render pixel for pixel as before, in all three sharing
      modes (checked 2026-12-11).
  - `max_rew_possible` (optional mapping, added 2026-11-09): batch (env group)
    name → highest possible reward, drawn as a grey dashed horizontal line in
    that batch's subplot and listed in the legend as "Max possible reward".
    It is keyed by batch because an `_ord` group can have a lower maximum than
    its unordered parent (`rover_6a_6poi_c3` 4.38 vs `_ord` 3.62), and so that
    commenting families in or out of `multi_batches` needs no edit. A batch
    without an entry (or with `null`) gets no line, and the cell prints it. A
    list raises a `TypeError`. The config holds every `ROUTE_PLANS` group's
    mean scripted return over seeds 0-999 (`scripted_steps --n-seeds 1000`,
    2026-11-09; the 16 `rover_<n>a_16poi_c<n>_grid*` groups added
    2026-11-12). For a solved group that is the sum of POI values; for an
    unsolved one it is the best plan found, not a proven maximum.
  - Cell 0 holds the helpers both grids use (here and in cell 3):
    `multi_batch_grid_shape` (rows and columns), `make_multi_batch_grid` (the
    figure and its axes), `max_rewards_by_batch`, `draw_max_reward`,
    `plotted_metric`, `metric_axis_label`, `set_metric_ylabel` and
    `first_in_row_with_metric`.
- **Reward by update (cell 3):** both figures again with the PPO update number
  on the x axis. `load_reward_runs` adds an `update` column (the row position:
  every stats row is one update), and `summarize_rewards(..., x="update")`
  groups on it, so seeds always align. Use it when arms spend different step
  budgets per update.
- Cells 4-7 plot `explained_variance`, `grouping_loss` (logged only by the
  removed torch `mappo`), `action_distribution` (discrete runs; it tries to import
  the removed `algorithms.hierarchical.skills` for labels and falls back to
  indices), and feudal goal-usefulness diagnostics. Series a run does not log
  are skipped.
- `custom_labels` and `plot_colors` still hold entries for removed experiments;
  they are only used when a name matches.
- `scripts/clean_notebooks.sh` clears the outputs of every notebook in the
  repository.
- **Trajectory montages (`plotting/plot_learned_trajectories.py`, added
  2026-11-09).** Tiles the `trajectory_seed<k>.png` figures that `view=true`
  (or `scripts/view_results.sh`) left in
  `plotting/rover/learned_trajectories/<batch>/<experiment>/<trial>/`
  (`train.py`'s `view_dir`; in each run's `logs/rover/` before 2026-11-30,
  where the old figures still are and are no longer read). It writes
  one figure per experiment, trial and episode, with one panel per batch of
  `multi_batches`, in that order, in the reward grid's layout
  (`multi_batches_n_columns` columns; its `grid_shape` mirrors the notebook's
  `multi_batch_grid_shape`). Each panel is titled with its batch and its
  `max_rew_possible`, because the figure's own title names only the model
  group and prints "return x of <sum of POI values>". Episode k is the run's
  k-th seed (= the trial's seed + k), the same seed in every panel.
  - It reads `base_path`, `multi_batches`, `multi_batches_n_columns`,
    `experiments`, `trials`, `max_rew_possible` and `custom_labels` from the
    config.
  - Flags: `--experiments`, `--trials` (default: config trials with at least
    one figure on disk), `--episodes` (default `1 2 3`), `--columns`
    (overrides `multi_batches_n_columns`),
    `--figures-dir` (where to read the figures, default
    `plotting/rover/learned_trajectories/`), `--out-dir` (default
    `plotting/rover/tiled_learned_trajectories/` since 2026-11-30, git-ignored
    like every PNG) and `--dpi` (220).
  - The stale check still compares with the saved model under `base_path`.
  - A run without the figure gets an empty "no figure" panel. A figure older
    than its run's saved model is flagged in its panel title, because it
    shows an earlier policy.
  - Measured 2026-11-09: the 12 `rover_1a` batches × 4 experiments × trial
    0 gave 12 figures (7040 × 3200 px, about 3.5 MB each) in 33 s.
  ```
  uv run python plotting/plot_learned_trajectories.py [--experiments rmappo] [--trials 0] [--episodes 1]
  ```

## Training stacks

Both stacks write the same stats pickles through `TrainingStatsTracker`
(`algorithms/mappo_jax/stats_tracker.py`; it lived in the removed
`mappo_vanilla` until 2026-10-30, so older runs have the same format):
`logs/training_stats_{checkpoint,finished}.pkl` with the same key set, so the
notebook reads any of them. `reward` is the
deterministic evaluation return; `total_steps`, `episodes`, timing series and
the per-update losses ride alongside.

`win_rate` (added 2026-12-08) is the share of the deterministic evaluation
episodes won. It is logged only for an env that reports wins (SMAX), one value
per update like `reward`.
- `eval_fn(train_state, rng)` (`mappo_jax.trainer.make_eval_fn`, shared by
  both stacks) returns a dict: `"reward"`, the mean team return, and, for an
  env that reports wins, `"win_rate"`: the mean over episodes of
  `info["won_episode"]` summed until the episode ends (0 or 1 each).
  - `trainer.env_reports_wins(env)` decides it by abstract evaluation of one
    reset and step (no FLOPs): does `info` hold `won_episode`?
  - `trainer.eval_extra_keys(env)` names the extras (`("win_rate",)` or
    none).
- The train loop carries each extra forward between evaluations like
  `reward`, appends it every update (`record_iteration(eval_extras=...)`), and
  prints it on the progress line (`Win rate: 0.53`). A resume restores its
  last value (NaN from a checkpoint without it). `evaluate=true` prints
  `Evaluation win rate: ...`.
- Any other env: the dict holds `reward` only, the evaluation computes what
  it did before, and the stats gain no key.
- Before 2026-12-08 `eval_fn` returned the mean return as a scalar. Its
  callers now read `["reward"]`: the train loop, `evaluate()`, the
  `reward_base` evaluation, the per-update manager's progress
  (`rmappo_jax/trainer.py`) and the tests.

`reward_base` (added 2026-11-05) is the same evaluation in the unmodified
environment: one float per update, the length of `reward`, carried forward
between evaluations the same way.
- The unmodified environment is the run's own env with the POI order removed
  (`environments.rover.config.base_env_config`): every POI's `order`,
  `enforce_order` and `hide_until_unlocked` dropped, so nothing is locked or
  hidden. Everything else stays as trained (layout, sensing, `max_steps`,
  `hide_when_used_up`, reward mode). It is not the base group loaded by name,
  so a pair that differs in more than the order (see Loose ends) still scores
  the order alone.
- `mappo_jax.run.make_base_env` builds it (`runner.base_env`) and checks that
  the trained actor fits it (agents, observation and action widths). It is
  `None` when the POIs share one order; `reward_base` is then a copy of
  `reward`. The launch prints which (`reward_base: ...`).
- `_base_eval_fn()` takes the stack's own `eval_fn` from
  `_make_train(base_env)`, so both stacks evaluate their own policy there.
  Both evaluations use the same key (the same spawns) and no extra split, so
  training, `reward` and checkpoints are unchanged by it. `eval_time` covers
  both; the progress line shows `Reward base:`.
- Evaluation scores the team reward `G` in every reward mode, so the mode
  needs no change.
- For an `_ord` group without hiding, `reward_base ≥ reward` at every
  evaluation: the observation does not depend on the order there, so the
  rovers drive the same paths, and the unordered env pays a POI on a superset
  of steps. With hiding there is no such bound: the policy sees every POI from
  step 0, which it never saw in training. `TrainingStatsTracker.to_dict()`
left-pads any series shorter than `total_steps` with NaN (left, because a late
series' first element belongs to the iteration it first appeared in), so a
metric added mid-run, or missing from the checkpoint a run resumed from, stays
aligned.

**Truncation vs termination bootstrap.** Environments return
`terminated` (true end) and `truncated` (time limit) separately. Generalized
advantage estimation (GAE) needs `done = terminated | truncated` to cut the
advantage recursion, but only a termination should zero the value bootstrap.
So at a truncated step the collectors add `gamma * V(s_next)` to the stored
reward and keep `done` for the recursion. GAE's own bootstrap term is then 0
there, with no double count.
- `mappo_jax` resets finished envs in the same step, so it values the real
  `next_obs` **before** the reset.
- Without this, episodes that run to the time limit (every rover episode that
  does not use up all POIs) teach the critic that the final state is worth 0.
- `rmappo_jax` treats time limits as terminal by default
  (`use_proper_time_limits: false`, on-policy's default).

### JAX MAPPO (`algorithms/mappo_jax/`)

`algorithm=mappo_jax` (`AlgorithmEnum.MAPPO_JAX`) is a fully jitted MAPPO over
functional JAX environments: `reset(key) -> (obs, state)` and
`step(state, actions) -> (obs, state, reward, terminated, truncated, info)`,
obs `(n_agents, obs_dim)`, `info["task_reward"]` the team reward, no
auto-reset. It was written as a logic mirror of the removed `mappo_vanilla`
(torch), so runs from the old project are comparable. Its environments are
the rover domain and, since 2026-12-08, SMAX (trained through `rmappo_jax`
only; `mappo_jax` on SMAX is untested, see the SMAX section).

- **`run.make_env(env_config)`** has one branch per environment, each passing
  its constructor arguments explicitly; an unknown `environment` raises. The
  `ROVER` branch hands the whole `env:` block to `make_rover_env`, the `SMAX`
  branch to `make_smax_env`; both validate it. `rmappo_jax` builds envs
  through the same function.
- **Cadence** (the removed vanilla `VecMAPPOTrainer.train`'s): jitted `collect_fn` resets all envs
  at the top of every rollout, scans `params.n_steps` (per-update batch
  `n_steps * n_envs`; default 1048 × 32 = 33,536), restarts envs that finish
  mid-rollout (`trainer.restart_done_envs`), and bootstraps the final value.
  Then jitted `update_fn` and, every 10 updates plus the last, the deterministic
  `eval_fn` (`n_eval_episodes`, default 32), followed with the same key by
  the base env's when there is one (`reward_base`, see Training stacks).
  `reward` and `reward_base` carry the last evaluation forward in between. ⚠ Because every rollout starts from a reset, a
  rollout shorter than `max_steps` never trains on the back half of an episode.
- **PPO update** (`mappo.ppo_update` = `prepare_advantages` →
  `flatten_samples` → `optimize_samples`): GAE on the scalar team reward with
  the shared critic, per-env-stream advantage normalization (unbiased std),
  timestep-centric minibatches (critic once per timestep), loss
  `policy + val_coef*value + ent_coef*entropy` with separate Adams for actor and
  critic, pre-update `explained_variance`. Deviations from the old vanilla
  stack: the trailing
  partial minibatch is dropped (jit needs static shapes), and only the shared
  actor is implemented (`parameter_sharing: false` raises).
- **Networks** (`network.py`, flax): 2-layer Tanh MLPs with orthogonal init,
  actor hidden `hidden_dim` (168), critic hidden `2*hidden_dim`, learned
  state-independent `log_action_std` (init −0.5, clamped to [−5, 2]).
  Hand-rolled diagonal Gaussian and categorical distributions. Continuous and
  discrete action spaces (`env.discrete`).
- **Centralized critic input**: `trainer.global_state_fn(env)` /
  `global_state_dim(env)`, the one definition shared by training, checkpoint
  reload and `view()`. An env may publish `global_state(state)` +
  `global_state_dim`; otherwise it is the concatenation of observations (rover:
  `16 * n_agents`). Both runners print `centralized input: gs_dim=...` at launch.
  `rmappo_jax`'s `critic_sees_manager_mask` appends the POI manager's mask to
  it (see that section).
- **Optional env hooks**, decided at trace time so an env without them takes
  the plain path. Rover has none.
  - `avail_actions(state)`: legal-action masks. Fetched from the pre-step state
    and stored in `Transition.action_mask`; envs without it store a scalar
    placeholder, and `ppo_update` switches on `action_mask.ndim == 4`.
  - `info["active"]`: per-agent mask removing inactive agents from the losses;
    defaults to all-ones.
  - `per_agent_rewards(env)`: whether the env's agents can be paid differently
    (an env's `per_agent_rewards` attribute, else
    `reward_mode == "difference_rewards"`). True switches the critic to a
    per-agent value head and GAE to the agent axis; rover is true under
    `difference_rewards` only. `step` may return one reward per agent even when
    false (rover's `shared_reward`): `trainer.training_reward` then trains on
    agent 0's column, which is the team reward, with one team value. Both
    stacks call it. `Transition.team_reward` always carries the team scalar for
    logging and evaluation.
- **Outputs**: params as flax msgpack (`models/models_{checkpoint,finished}.msgpack`).
  **Resume** (`checkpoint=true`): the stats checkpoint restores the progress
  counters, and `models/train_checkpoint.msgpack` restores actor/critic params,
  optimizer states, step counters and both random-number-generator (RNG)
  key chains (training and evaluation). Both are saved at every
  log point and at finish, so re-running with a larger `n_total_steps` extends
  a finished run. `evaluate=true` prints the mean evaluation return, and with
  a base env also `Mean eval episode return, POI order removed`.
  - **Shape check on load (added 2026-11-30).**
    `flax.serialization.from_bytes` restores every array with its saved shape
    and never compares it to the template's (checked 2026-11-30). Every
    loader of both stacks therefore calls `run.check_loaded_shapes(template,
    loaded, path)`. It raises `... does not fit this config's networks`,
    naming up to three mismatched arrays.
    - Without it, a file trained under a shape-changing setting would load
      and fail later inside the network, or `evaluate=true` would succeed
      with the wrong critic. Such settings: `critic_sees_manager_mask`, the
      number of agents or POIs, `global_state`.
- **`view=true`** is implemented for rover only (`_view_rover`; any other env
  raises `NotImplementedError`). Its figures go to `view_dir` (below). It
  writes `arena.png` (`plot_arena`) and three `trajectory_seed<k>.png`
  (`plot_trajectory`) for
  seeds `rng_seed + 1..3`. Episodes run through
  `rover.rollout.rollout_view_policy`, a host loop that resets the policy each
  episode and stops at termination or truncation. `README.md` has the command.
  With the `rmappo_jax` POI manager it also writes
  `manager_masks_seed<k>.png` per episode and prints
  `<path> (shown: P0 94%, ...)` (`(gate open: ...)` when the mask gates only
  the reward; see the manager section). That line
  deliberately avoids `(return`, which `scripts/view_results.sh` parses.
  Every run also gets the critic value maps (next bullet).
  - **Where (`view_dir`, added 2026-11-30).** A top-level key of
    `conf/config.yaml`, default `plotting/rover/learned_trajectories`.
    `train.py` resolves a relative path from the repository root and appends
    `<env group>/<model group>/<trial_id>/`. It passes the result through
    `_dispatch(view_dir=...)` to `runner.view(out_dir)` →
    `_view_rover(out_dir=...)`.
    - `view_dir=null` restores the old place, the trial's `logs/rover/`.
      That is also the default of `view()` / `_view_rover()` called directly,
      so the tests never write into the repository.
    - Each run gets its own directory, because every run names its figures
      alike (`trajectory_seed<k>.png`, ...).
    - Figures written before 2026-11-30 stay in each run's `logs/rover/`.
- **Critic value maps (`environments/rover/value_map.py`, added 2026-11-20).**
  `view=true` draws what the trained critic predicts over the arena.
  - The critic's value is a function of the whole state, not of a position:
    - every rover's position and heading (the default input is the
      concatenated heading-relative sensor sectors; a `_gs` group's global
      state holds positions and budgets but no heading);
    - the POI budgets (seen directly only under `_gs`);
    - a GRU critic's hidden state, its memory of the episode.

    So a 2D map is a slice that holds the rest fixed.
  - **`value_map_seed<k>.png`** (`plot_value_slices`), one per rendered
    episode:
    - The panels are the phases `value_map.phase_steps` picks: step 0, the
      first step each POI reads used up, 3 to 6 panels.
    - In each panel the whole team is translated as a block so its centre
      sits on each cell of an 80-cell grid (positions clipped to the arena).
      The formation, budgets and the critic's hidden state are those carried
      into that step.
    - A sector critic is averaged over 16 headings, the team turning as a
      block. A `_gs` critic is evaluated once.
    - One colour scale for the row. Each title gives V and G at the real
      state and the map's own range.
    - Below: V along the real path against G.
  - **`value_visitation.png`** (`plot_value_visitation`), one per run, from 64
    episodes with sampled actions (as in training; the visitation seeds are
    `rng_seed + 1000 + i`). Every visited state is binned by the team centre
    on a 40-cell grid. Four panels: the mean V, the mean G (same scale), the
    error V − G (diverging), and the visits per cell (log scale). Cells under
    3 states are blank.
  - **Quantities.**
    - V: the critic's prediction of the discounted team return, γ = 0.99, in
      reward units. The hook undoes `rmappo_jax`'s ValueNorm; `mappo_jax` has
      none. A per-rover head (difference rewards) is averaged over the rovers.
    - G: the realized discounted return-to-go,
      `value_map.discounted_return_to_go`. It does not bootstrap at the time
      limit, so it is `rmappo_jax`'s target exactly. `mappo_jax` bootstraps
      there, so near the end its V should exceed G.
    - Only states the critic is queried at in training count: steps 0 .. T−1,
      never the state after the last step.
  - **Caveats, printed on the figures.**
    - Away from the path a slice is extrapolation.
    - A GRU slice keeps the real history, so a far cell is a teleported team.
    - The critic never sees the step counter: time limits are terminal, so V
      averages over how much time is left.
  - **Code.**
    - `CriticProbe(env, value_fn, initial_hidden)` jits `along(traj)` (the
      critic over a trajectory's states, padded to `max_steps + 1`),
      `values_at`, `team_slice` and `visited`.
    - It takes `value_fn(states, h, mask)` from the runner hook `_view_critic`
      (see Subclass hooks), so it imports nothing from `algorithms/`.
    - When a trajectory recorded POI masks (the manager's), the probe passes
      them as `value_fn(..., poi_mask=(B, P))`. Without masks the keyword is
      left out.
      - Along the path each state gets the mask chosen at it. The state
        after the last step reuses the last mask; training never queries
        that state.
      - A slice holds its step's mask fixed (`value_map.mask_at`, passed to
        `team_slice(..., poi_mask=)`), as it holds the budgets and the
        hidden state.
      - Only a critic that reads the mask (`critic_sees_manager_mask`) uses
        it; every other critic ignores it.
  - **Measured.** 6.5 s wall for a whole `view=true` on the CPU
    (`rover_1a_3poi_c1_implicit012_ord_hidden`, `rmappo`), every figure
    included.
  - **First reading (2026-11-20).**
    - `rover_2a_3poi_c2_implicit_gs` `rmappo_manager` trial 3 has strong
      spatial structure: the slice spans 1.87-3.91 at step 0, 1.56-2.31
      after P1, and −0.12-0.24 after P2. V tracks G within ±0.02 over the
      visited cells.
    - `rover_1a_3poi_c1_implicit012_ord_hidden` trial 0, run with
      `env.pois.hide_when_used_up=false`, the observation it trained on (see
      Loose ends). Without it, `rmappo`'s episode returned 3.60 instead of
      5.80, and the maps were wrong.
      - At step 0 the slices are flat (range 0.006 `rmappo`, 0.19
        `mappo_mlp`), because one POI is sensed (next bullet).
      - After the first depletion two POIs are sensed and the slices gain
        structure: range 0.26-0.38 (`rmappo`) and 1.04 (`mappo_mlp`), as
        wedges radiating from the POIs.
      - `rmappo`'s V tracks G along the path. `mappo_mlp`'s V − G reaches
        ±1.5 over the visited cells.
  - ⚠ **Input LayerNorm hides distance (found 2026-11-20).**
    `use_feature_normalization: true` (on-policy's default) applies LayerNorm
    to the input. A sector observation with one nonzero entry, (x, 0, …, 0),
    normalizes to the same vector for every x, i.e. for every distance to
    the POI.
    - Measured on that run's trained critics, with one POI in sector 0 at
      presence 0.05 and then 0.33 (about 18 units away, then next to the
      rover): V moves by 0.06 (`mappo_mlp`) and 0.005 (`rmappo`).
    - The same POI in sector 2 instead of sector 0 moves V by 0.44.
    - Halving both presences of a two-POI observation moves V by 0.003.
    - Only at presence ≤ 0.02 does LayerNorm's ε break the invariance.
    - So with one rover and one sensed POI (e.g. the start of every
      `_ord_hidden` group of the 1-rover families), the critic sees the
      bearing, not the distance. That is why averaging over headings gives a
      flat map: 16 offsets put the POI in each of the 8 sectors twice at
      every position.
    - With two or more nonzero entries, their ratios survive (the relative
      distance), but their common scale does not.
    - The actor has the same input layer. Untested whether it is equally
      blind.
    - The `_noln` model groups (2026-12-08) train without it; see the
      rmappo_jax section.
- **`scripts/view_results.sh`** (added 2026-11-05) runs `view=true` on one
  trial (`TRIAL`, default 0) of every `experiments/results/<env>/<model>/`, or
  of the env groups named as arguments. Settings are environment variables:
  - `N_PARALLEL` (default 4): runs at once;
  - `DEVICE=cpu|gpu` (default `cpu`, about 5 s and 1.4 GB of RAM per run);
  - `ALGORITHM`: overrides the stack, which is otherwise read from the model
    group (`use_recurrent_policy` means `rmappo_jax`, anything else
    `mappo_jax`), because the results path does not record it. Since
    2026-11-30 the whole inheritance chain (`config_chain model <group>`) is
    searched. Before, only the group's own yaml was, so
    `rmappo_manager_masks_reward` (which inherits the key) was sent to
    `mappo_jax`;
  - `DRY_RUN=1`: list the runs only.

  The terminal gets one line per run (the three episode returns) and a
  summary. Per-run logs and `summary.tsv` go to
  `logs/view_results/<timestamp>/`. The figures go to
  `plotting/rover/learned_trajectories/<env>/<model>/<TRIAL>/` (`view_dir`),
  replacing a previous render of the same run. A run is skipped when it has no saved
  model or its config group is missing. It is flagged (and still rendered)
  when its env yaml, its model yaml, or a yaml either inherits is newer than
  its saved model, because `view` builds the env from the current yaml. The
  script exits 1 if any run failed. 96 runs take about 100 s at 4 in parallel
  (measured 2026-11-05: 14 runs in 15 s).
- **Subclass hooks** (used by `rmappo_jax`): `_init_trial` (directories and
  seeding), `_make_train` (default `make_train(self.config, self.env)`),
  `_steps_per_update`, `_eval_every`, and `_view_policy(train_state,
  deterministic=True, seed=0)`.
  - `_view_policy` returns an object with `reset()` and `__call__(obs,
    mask=None, state=None)`, `state` being the env state of the decision,
    read only by `rmappo_jax`'s `ManagedViewPolicy`. The default is
    `StatelessViewPolicy`.
  - `deterministic=False` samples, as training's collection does, from a key
    chain started at `seed` that runs on across episodes (`reset` leaves it).
    The manager then samples its mask too, from its own chain (`seed` folded
    with 1). The value maps' visitation episodes use it.
  - `_critic_apply(train_state) -> (apply, initial_hidden)`: `apply(gs, h,
    mask) -> (values (B, n_outputs), h)` in reward units. `mappo_jax`'s is
    feedforward without ValueNorm. `rmappo_jax`'s undoes ValueNorm through
    `rmappo_jax.mappo.denormalize_values`, the function training's advantages
    and time-limit bootstrap also use.
  - `_view_critic(train_state)` composes it with the critic input built from
    env states by `global_state_fn` (shared, in the base class). That input
    passes through `_critic_input(global_state, poi_mask)`: identity in the
    base class, `manager.critic_input` in `rmappo_jax` (see
    `critic_sees_manager_mask`).

  Also in `trainer.py`: `restart_done_envs` and
  `make_eval_fn(env, n_episodes, EvalPolicy(init, act))`. `train()` treats the
  trajectory and bootstrap value opaquely.
- `conf/algorithm/mappo_jax.yaml`: `n_epochs` 6, `n_minibatches` 8, `n_steps`
  1048, lr 3e-4, γ 0.99, λ 0.95, clip 0.2, entropy 0.01, grad clip 0.5,
  `n_total_steps` 1e8, `hidden_dim` 168. Model group `mlp` (`hidden_dim: 168`,
  restored 2026-10-30).
  ```
  uv run python train.py algorithm=mappo_jax env=rover_2poi_c2 model=mlp trial_id=0
  ```
- **Smoke-verified 2026-10-30** on `rover_2poi_c2` (CPU, `trial_id=smoke`):
  one 33,536-step update in 1.9 s including compilation, and `view=true`. **No
  training result.** Again after the reward modes (2026-10-30, 2 updates each,
  `mlp` from a scratch search path): `shared_reward` saves a critic with 1
  output, `difference_rewards` one with 4 (per rover). `rmappo_jax` trains in
  both modes, and an existing `rmappo` run (`rover_2poi_c2` trial 0) still
  loads and evaluates to 2.00, its logged final reward.

### Reference MAPPO (`algorithms/rmappo_jax/`, added 2026-10-27)

`algorithm=rmappo_jax` (`AlgorithmEnum.RMAPPO_JAX`) reimplements the reference
MAPPO code in JAX over the same functional envs. The reference is
marlbenchmark/on-policy (`main`, `onpolicy/algorithms/r_mappo`; Yu et al. 2022,
"The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games"), ported
from its source files (read 2026-10-27). `mappo_jax` is plain PPO with a
centralized critic; it lacks value normalization, Huber and
clipped value losses, batch-wide advantage normalization, persistent rollouts
and the GRU (gated recurrent unit). This stack is the one to cite as MAPPO.

```
uv run python train.py algorithm=rmappo_jax env=rover_2poi_c2 model=rmappo trial_id=0     # GRU (on-policy's rmappo)
uv run python train.py algorithm=rmappo_jax env=rover_2poi_c2 model=mappo_mlp trial_id=0  # feedforward (on-policy's mappo)
```

- **Defaults are on-policy's `config.py`** (`conf/algorithm/rmappo_jax.yaml`):
  - networks: `hidden_size` 64, `layer_N` 1, ReLU, LayerNorm after every layer
    and on the input;
  - optimizers: lr and critic_lr 5e-4, Adam ε 1e-5, gradient-norm clip 10;
  - PPO: 15 epochs × 1 minibatch, clip 0.2, entropy 0.01, value coefficient 1,
    γ 0.99, λ 0.95;
  - ValueNorm, Huber (δ 10), clipped value loss, active masks in both losses;
  - `n_steps` (episode_length) 200, GRU chunks of 10 steps;
  - `n_total_steps` **1e7** (on-policy's `num_env_steps`). ⚠ The yaml comment
    beside it says "the repo's 1e8"; the value is 1e7.
- **Key names.** on-policy's names are kept except where the repo's other
  algorithm groups already have a key: `n_steps` (= `episode_length`),
  `n_epochs` (= `ppo_epoch`), `n_minibatches` (= `num_mini_batch`), `eps_clip`
  (= `clip_param`), `ent_coef`, `val_coef`, `grad_clip` (= `max_grad_norm`),
  `lmbda`, `n_eval_episodes`. The full map is in `types.py`.
- **Model groups `rmappo` / `mappo_mlp`** set only `use_recurrent_policy`, which
  has no default, so a model group without it raises a `TypeError` before any
  results directory exists.

**Reproduced from the source:**
- **Persistent rollouts.** Envs are reset once. Env states, observations, both
  GRU hidden states and the episode mask carry over between updates in
  `RunnerState`. A finished env restarts at once; its hidden states are zeroed
  and its next mask is 0.
- **Critic input**: the centralized state (`mappo_jax.trainer.global_state_fn`;
  the concatenated observations for rover, as on-policy's MPE runner builds).
  Every agent receives the team reward, or its own reward when
  `per_agent_rewards(env)` (on-policy's buffer holds one reward per agent;
  through `mappo_jax.trainer.training_reward`).
  - **One read per env** (2026-10-30, not on-policy's, see Deliberate
    deviations): `trainer.critic_step` runs the critic once on each env's
    state, with one GRU hidden state per env (`critic_h`
    `(n_envs, recurrent_N, H)`). Its head (`trainer.n_critic_outputs`) emits
    one team value, kernel `(hidden, 1)`, or one value per agent under
    `per_agent_rewards(env)` (rover `difference_rewards`), kernel
    `(hidden, n_agents)`. A team value is broadcast to every agent, so
    values, GAE, the loss and ValueNorm stay per (env, agent) row as in
    on-policy, active masks included.
  - The update trains the critic on per-env chunks
    (`mappo.gather_critic_minibatch`, its own permutation from
    `fold_in(epoch key, 1)`, split into the same `n_minibatches`); the actor
    keeps its (env, agent) chunks (`mappo.gather_minibatch`).
- **GAE on denormalized values**, per agent (`mappo_jax.mappo.compute_gae`,
  whose `1 - done[t]` is on-policy's `masks[t + 1]`).
- **Advantage normalization** is batch-wide: mean and population std over the
  active rows of the whole (time × env × agent) batch, `+ 1e-5` on the std.
- **Samplers** (`mappo.gather_minibatch`, the actor's; the critic's are per
  env, see Critic input): recurrent = each (env, agent)
  trajectory cut into `data_chunk_length` chunks in on-policy's order, each
  starting from the hidden state stored at its first step; feedforward = chunks
  of length 1. A fresh permutation every epoch, remainder dropped. Inside a
  chunk a `lax.scan` applies `h ← h · mask_t` at every step (tested against
  on-policy's `RNNLayer`).
- **Losses**: actor = PPO-clip minus `ent_coef ×` entropy over active rows;
  critic = `max(huber(e), huber(e_clipped))` scaled by `val_coef`, prediction
  clipped within `eps_clip` of the stored normalized value. Separate Adams and
  gradient-norm clips; logged gradient norms are pre-clip.
- **ValueNorm** (`value_norm.py`: β 0.99999, ε 1e-5, variance floor 1e-2)
  updated from every minibatch's returns, inactive rows included, before that
  minibatch's critic loss. Before the first update `denormalize(v) = 0.1 v`.
- **Networks** (`network.py`): orthogonal init at the activation's gain, zero
  biases, LayerNorm ε 1e-5; the GRU uses torch's layout; action head gain 0.01;
  the continuous head's learned `log_std` starts at 0 (std 1) with no clamp;
  unavailable discrete actions get logit −1e10; critic head gain 1.
- **Time limits are terminal** by default (`use_proper_time_limits: false`).
  With `true`, this repo's bootstrap is used instead (the real successor valued
  through the critic's advanced hidden state, `γ · denormalize(V)` added to the
  reward). That is not on-policy's own `bad_masks` path.
- **`use_linear_lr_decay`**: `lr · (1 − update / num_updates)`, constant within
  an update.

**Deliberate deviations:**
- The critic reads each env's centralized state once, with one hidden state
  per env, emitting a team value or one per agent (see Critic input).
  on-policy repeats the state for every agent row, which gives every agent the
  same value and so cannot serve per-agent rewards. Under a shared reward the
  two compute the same function; the random draws, the critic's minibatches
  and its chunk order differ, so runs before 2026-10-30 (every rover result on
  disk) are not reproduced exactly.
- `reward` is this repo's deterministic evaluation (`n_eval_episodes` 32, every
  `eval_interval` = 25 updates). It does not affect training.
- Under the GRU `n_steps` is rounded up to a multiple of `data_chunk_length`
  with a printed notice (on-policy silently builds chunks spanning two
  trajectories). `validate` refuses an unrounded config.
- A `checkpoint=true` resume restores the networks, both Adam states, ValueNorm
  and the RNG chains, but restarts episodes and hidden states. The checkpoint
  stores `config_meta` (the shape-free settings in `run.META_FIELDS`); resuming
  under different values raises and names them.
- Refused: `parameter_sharing: false`.
- Not ported: PopArt (adaptive value-target normalization), the naive
  recurrent policy, the convolutional (CNN) base, stacked frames,
  other action spaces, `weight_decay`, Xavier init, SMAC-specific options.

**Learned POI manager (`manager.py`, added 2026-11-16; not on-policy's).**
`params.use_poi_manager: true` (model group `rmappo_manager`) adds a learner
that draws, every step, a show/hide mask over the POIs. Two keys set what the
mask acts on (next bullets).
```
uv run python train.py algorithm=rmappo_jax env=rover_2a_3poi_c2_implicit_gs model=rmappo_manager trial_id=0
```
- **Targets (2026-12-10).** The mask covers the env's targets: the POIs on
  the rover, the enemies on SMAX (see the SMAX section). "POI" in this
  section means a target. The config keys (`use_poi_manager`,
  `manager_masks_*`), the model groups, the logged names
  (`manager_pois_shown`, ...) and the code's `poi_mask` kept their names
  (the rename would have changed about 20 yaml files, the tests and the
  notebook's series without changing behaviour). The env side:
  - `n_targets`: the mask's width. Rover: `n_pois` (set in
    `BaseRoverEnv.__init__`). SMAX: `n_enemies`. The manager, its critic
    input width and the runner's launch line read only this.
  - `observe(state, mask)`: the observation with every target the mask does
    not show hidden.
  - `target_mask_gates_reward` (class attribute): whether `step(state,
    actions, mask)` gates the pay by the mask. Rover true, SMAX false.
    `manager.validate_manager` rejects `manager_masks_reward` when it is
    false ("this env's step cannot").
  - The trainer passes the mask positionally, so the hooks' argument names
    differ (`poi_mask`, `target_mask`).
- **Input:** the env's global state, so a rover env group needs
  `env.global_state: true` (see the rover section; SMAX always publishes
  it); `validate` raises otherwise and with `use_proper_time_limits`.
- **Action:** one independent Bernoulli show/hide output per target, with
  `n_targets` logits and no enumerated pattern table or eight-POI cap.
- **What the mask acts on (2026-12-07): one key per target**, each on its own
  (the author's design: the keys build on each other).

  | `manager_masks_observation` | `manager_masks_reward` | the mask | model group |
  |---|---|---|---|
  | true (default) | false (default) | hides POIs from the rovers | `rmappo_manager` |
  | true | true | hides POIs and gates what the rovers are paid in training | `rmappo_manager_masks_reward` |
  | false | true | gates what the rovers are paid in training, nothing else | `rmappo_manager_masks_reward_only` |
  | false | false | rejected: `ValueError` "acts on nothing" | |

  - The table's last row is checked in `manager.validate_manager`.
  - The two existing groups kept their names. `rmappo_manager` kept its
    meaning; `rmappo_manager_masks_reward` changed what the manager trains
    on the same day (next bullet), so its runs on disk no longer match it
    (see Loose ends).
  - Before 2026-12-07, `manager_masks_reward` alone meant "the observation
    and the reward", and there was no key for the observation.
- **Masking the observation (`params.manager_masks_observation`, default
  `true`, added 2026-12-07; set explicitly in `rmappo_manager`).**
  - The binary mask goes to every rover through
    `env.observe(state, poi_mask)`, on top of the POIs' own hiding flags.
    By itself it changes only the observation: hidden POIs still pay.
  - It applies in collection, evaluation and `view()`, through
    `manager.observe_with_manager(..., mask_observation=)`.
  - Off, that function returns the unmasked observation. The manager still
    decides every step, so its key use and its transition do not depend on
    the key.
  - The default `true` is the manager's behaviour before the key existed, so
    every config that builds `RMAPPOConfig(use_poi_manager=True)` directly
    (the tests) kept its meaning.
  - It is not in `run.META_FIELDS`, for the reason given under the reward
    key.
- **Masking the reward (`params.manager_masks_reward`, added 2026-11-20; model
  group `rmappo_manager_masks_reward`).** During training the mask gates what
  the rovers are paid: collection steps the env as `env.step(state, actions,
  poi_mask)`.
  - **Since 2026-12-07 only the rovers' pay is masked** (the author's
    choice). A hidden POI's payout is left out of every rover's shared
    reward and difference reward `D_i`.
    - The world is not masked: the POI still pays into the team reward G
      and drains its budget, and POIs ordered after it unlock on time.
    - The rovers train on `step`'s per-rover reward, masked. The manager
      trains on `info["task_reward"]`, the unmasked G, the quantity
      evaluation scores.
    - So the manager can raise its own return only by changing what the
      rovers do (through the observation mask), never by masking. Trained
      on the masked reward, its objective would be one it controls directly
      (the author's concern: it would game it).
    - Rejected alternative: keep the hidden POI's budget and credit the
      manager with what it would have paid. That is exploitable: hiding the
      POI the rovers sit on credits the manager every step while the budget
      never drains, so its return could exceed the POI's value.
    - The logged `mean_reward` (rollout mean of G) is now unmasked too.
  - **Before 2026-12-07** a hidden POI was inactive, like a locked one: it
    paid nothing (no `D_i` either) and kept its budget, so POIs ordered after
    it stayed locked. Both learners trained on that gated team reward. Every
    run on disk under this key was trained that way (see Loose ends).
  - **Evaluation and `view()` stay ungated** (the author's choice), so
    `reward` and `reward_base` compare with the other arms. There the mask
    acts only on the observation, and only under
    `manager_masks_observation`, through the same `observe_with_manager`.
    The gated training reward and the ungated `reward` therefore score
    different dynamics, and a gap between them is expected.
  - It requires `use_poi_manager` (`trainer.validate` raises otherwise).
    With the flag off, collection traces exactly the code it did before.
  - Like the manager's other settings it is not in `run.META_FIELDS`, so a
    resume does not check it. Adding it would change the record's shape, and
    every existing `rmappo_jax` checkpoint would then refuse to resume.
  - The launch prints both keys on the `poi_manager=on` line:
    `masks observation: on|off | masks reward: on (training only; evaluation
    ungated)|off`.
  - Smoke-verified 2026-11-20 (CPU, `rover_2a_3poi_c2_implicit_gs`, 2 updates
    plus 1 resumed): trains, resumes, evaluates and renders. No training
    result.
  - Tests: `test_poi_manager.py` puts every POI's disc over the whole arena
    and gives the head biases (20, −20, 20), so the manager hides POI 1 on
    every step.
    - The test runs in the three modes of the table (observation, both,
      reward only).
    - The rovers are paid 0.2 per step with the reward key and 0.3 without
      it (the negative control). The team reward G and the manager's reward
      are 0.3 in every mode. Evaluation returns 1.5 in every mode.
    - The rovers' stored first observation is the masked one under
      `manager_masks_observation` and the unmasked one without it; the two
      differ (the negative control).
    - `test_rover_env.py`:
      - a masked POI is left out of the shared and difference rewards, while
        G, its payout, its budget, the state and the observation equal the
        unmasked step's;
      - a masked POI that runs out still unlocks the POIs ordered after it;
      - over a jitted episode with a random mask every step, the world
        (states, observations, G, payouts, termination) equals the unmasked
        episode's, and the shared reward is the shown POIs' payouts;
      - an all-true mask equals no mask.
- **The reward-only arm (`rmappo_manager_masks_reward_only`, added
  2026-12-07).** The rovers sense every POI and are paid only by the shown
  ones; the world and the manager's reward G are unmasked. It is the
  reward-only control of the ablation beside `rmappo_manager` (observation
  only) and `rmappo_manager_masks_reward` (both).
  - **Expected behaviour (not yet measured).**
    - The rovers never see the mask and the world ignores it, so the mask
      changes nothing within an episode, only what the rovers are paid.
    - The manager trains on the unmasked G, which its mask cannot change
      here. Its policy gradient is therefore zero in expectation (noise
      only), and the entropy bonus should push every POI toward being shown
      half the time: `manager_pois_shown` toward P/2, i.e. random dropout of
      the rovers' pay.
    - Its mask can only change the rovers' learning across updates, which a
      per-episode PPO return does not credit. The per-update manager (next
      bullets) is rewarded for exactly that.
    - (Earlier the same day the manager trained on the masked reward, where
      it was expected to drift toward showing every POI that can pay. That
      version was never trained.)
  - **Evaluation and `view()`** are ungated and unmasked, so under this arm
    the manager has no effect on `reward` or `reward_base`.
  - **The `_critic_mask` twin** (`rmappo_manager_masks_reward_only_critic_mask`)
    matters most here. The actor never sees the mask, so a critic without it
    cannot tell a POI that paid nothing because it was gated from one the
    rovers missed.
  - **`view()`** still records the mask and draws `manager_masks_seed<k>.png`.
    - `plot_poi_masks(..., masks_observation=False)` words it as the reward
      gate: "opened the reward gate of" instead of "showed".
    - Its footnote says that in the rendering the mask neither hides nor
      gates anything.
    - The printed line reads `(gate open: P0 100%, ...)`.
    - `_view_rover` reads the setting from the view policy's
      `masks_observation` attribute (`ManagedViewPolicy`).
  - **Smoke-verified 2026-12-07** (CPU, `rover_2a_3poi_c2_implicit_gs`, both
    groups, through `train.py`):
    - trains 2 updates and resumes a third with `checkpoint=true`;
    - evaluates and renders every figure;
    - the launch line reads `masks observation: off | masks reward: on`;
    - `rmappo_manager` and `rmappo_manager_masks_reward` print what they did
      before;
    - both keys off raises before any results directory is created.

    No training result.
  - **Tests** (`test_poi_manager.py`):
    - the three modes of the reward test above;
    - both keys off raises, and each mode of the table validates;
    - the view policy under both values of `manager_masks_observation`
      equals a host loop that feeds the rovers the masked or the unmasked
      observation, the recorded masks being the manager's either way;
    - the critic-mask test runs in all three modes.
- **The per-update manager (`params.manager_action_resolution`, added
  2026-12-07; model groups `rmappo_manager_masks_reward_only_per_update` and
  its `_critic_mask` twin).** When the manager decides and what it learns
  from.
  - `"per_step"` (the default, set explicitly in `rmappo_manager`): everything
    above. Every existing group is `per_step`.
  - `"per_update"`: a teacher, as in teacher-student curriculum learning
    (Matiisen et al. 2017).
    - Why: with the reward key alone, the mask changes only what the rovers
      learn, and a per-step return never credits that (see the reward-only
      arm). The per-update manager is rewarded for the rovers' learning
      directly.
    - Learner: a context-free bandit, one Bernoulli show logit per POI and
      no input (`manager.ProgressManagerState`), with its own Adam.
    - One mask per update (the author's choice), drawn before the rollout
      and applied to every env and step of it, through the same two mask
      keys (both allowed, the author's choice).
  - **The loop, update k** (`trainer.collect_fn` / `update_fn`):
    1. `draw_update_mask` draws m_k with `fold_in(rng, 3)`, which does not
       advance the rovers' key chain. The scan carries m_k as
       `(n_envs, P)`, and each step uses it for the reward gate, the
       observation and the critic's mask column, each only under its key.
    2. The rovers' PPO update, unchanged.
    3. Progress r_k = J(after) − J(before). J is `eval_fn`: the
       deterministic evaluation return on the true task (unmasked, ungated,
       `n_eval_episodes` episodes). Both calls use `fold_in(update_rng, 3)`,
       so both start from the same spawns and spawn noise cancels (the
       author's choice).
    4. `progress_manager_update`: REINFORCE (policy gradient).
       - The advantage is r_k − b, where b is the bias-corrected moving
         average of r_0..r_{k−1} (`manager_progress_baseline_decay`, 0.9).
         At the first update b = r_0, so the advantage is 0.
       - The loss is −advantage · log π(m_k) − `ent_coef` · H(π), with H the
         entropy; then one Adam step.
  - **Hyperparameters.**
    - `manager_update_lr` (0.05): Adam moves a logit by about this much per
      update, so 0.05 allows about 78 logit units over the ~1,560 updates of
      a 1e7-step run. The rovers' 5e-4 would allow 0.8, too slow to leave
      the start. Untuned.
    - Reused: `manager_init_bias` (initial logits; 3.0 = 95% shown) and
      `ent_coef` (0.01).
    - None of the three manager keys is in `run.META_FIELDS`.
  - **Logged every update** (next to the rovers' losses):
    - `manager_progress`: r_k, the reward;
    - `manager_progress_baseline`: b;
    - `manager_advantage`: r_k − b, what moves the logits;
    - `manager_eval_before` / `manager_eval_after`: J before and after,
      i.e. an evaluation curve with one point per update. Each update has
      its own spawns, so consecutive updates' values are not comparable
      point by point;
    - `manager_loss`, `manager_dist_entropy` (nats; ln 2 = 0.69 per POI is
      uniform);
    - `manager_pois_shown`: how many POIs m_k shows;
    - per POI k, `manager_show_prob_<k>` (the probability m_k was drawn
      from) and `manager_shown_<k>` (m_k's bit): the curriculum over
      training.
  - **Evaluation and view.**
    - `_eval_act` uses the manager only per step, so under `per_update`,
      evaluation (`reward`, `reward_base` and the progress itself) is the
      rovers alone on the true task.
    - `view()` uses `RecurrentViewPolicy` and draws no mask figure. A
      critic that reads the mask gets the all-shown mask there
      (`RMAPPO_JAX_Runner._critic_input`).
  - **Validation** (`trainer.validate`):
    - an unknown resolution raises, with or without a manager;
    - `per_update` without `use_poi_manager` raises;
    - only `per_step` needs the env's global state, so `per_update` also
      runs on groups without `_gs`.
  - **Files.**
    - The params file holds the logits; the train checkpoint holds the
      logits' `TrainState` (Adam included) and the two baseline scalars.
    - A file of the other resolution is refused by flax ("The target dict
      keys and state dict keys do not match").
  - **One observation rule:** `manager.masked_observation`, shared with the
    per-step manager's `observe_with_manager`, which now takes `obs`. With
    the observation key off, the rovers get the incoming observation
    unchanged at either resolution.
  - **Smoke-verified 2026-12-07** (CPU, `rover_2a_3poi_c2_implicit_gs`, both
    groups, through `train.py`):
    - trains 2 updates, resumes a third, evaluates and renders;
    - the launch line ends `decides: per_update (bandit; ...)`;
    - every series above has one value per update;
    - the existing groups print `decides: per_step`;
    - 0.67 s per update against 0.76-0.81 s for the per-step groups (the
      per-step manager's own PPO update is gone; the two evaluations are
      cheap). Both timings were taken while the test suite ran on the same
      CPU.

    No training result.
  - **Tests** (`algorithms/tests/test_progress_manager.py`, 19, CPU):
    - validation (the three rules above), and a train step on a group
      without `_gs`;
    - one mask for the whole rollout in the three mask modes: the rovers'
      pay 0.2 / 0.3, G 0.3, the observation masked only under its key,
      evaluation 1.5;
    - the critic's stored input and bootstrap read the update's mask;
    - an all-shown mask leaves the rovers' actions, rewards, observations
      and key chain exactly those of a run without the manager. Negative
      control: hiding a POI changes their rewards;
    - `manager_progress` equals `eval_fn` after minus before, with the key
      rebuilt as `update_fn` builds it;
    - the bandit step: a positive advantage moves the logits toward the
      mask and a negative one away (the negative control); the first
      advantage is 0; the baseline is checked by hand; the logged
      probabilities are the pre-step ones;
    - the files restore the logits, Adam and the baseline; a per-step file
      is refused (positive control: it loads under per step);
    - `view()` writes no mask figure, with and without the critic mask.
- **The rovers' critic reads the mask (`params.critic_sees_manager_mask`,
  added 2026-11-30; model groups `rmappo_manager_critic_mask` and
  `rmappo_manager_masks_reward_critic_mask`).**
  - Without it, only the rovers' actor sees the mask. Their critic reads the
    unmasked global state, so V(s) averages over the manager's draws. The
    randomness of each draw then goes into the rovers' advantage,
    r + γV(s′) − V(s), as noise: the rovers get credit or blame for what
    the coin flip did. It is larger under `manager_masks_reward`, where the
    draw changes the reward itself.
  - With it, the critic is V(s, mask). Its input is the global state
    followed by the step's mask as one 0/1 column per POI, width
    `global_state_dim + n_pois` (`2A + 3P + P`; 16 on
    `rover_2a_3poi_c2_implicit_gs`).
    - The mask is drawn before the rovers act, so it is a valid baseline for
      them.
    - The manager's own critic still reads the global state alone.
  - **One definition:** `manager.critic_input(config, global_state,
    poi_mask)` and `manager.critic_input_dim(config, env)`, used by
    collection, the bootstrap value, the checkpoint reload and `view()`.
    - Collection stores this input as the rovers' `Transition.global_state`.
      The PPO update reads it from there unchanged.
    - The manager's transition keeps the plain global state.
  - **Bootstrap value at the end of a rollout:** the manager has not chosen
    that state's mask yet (the next rollout draws it). `collect_fn` draws one
    from the current manager with `fold_in(rng, 2)`.
    - The draw is an unbiased one-sample estimate of E_mask[V(s_T, mask)].
    - `fold_in` does not advance the key, so the rovers' actions, the
      manager's masks and the carried key equal those of a run without the
      flag (tested).
    - Inside the rollout, GAE (generalized advantage estimation) uses the
      stored V(s_{t+1}, m_{t+1}), computed with the mask actually drawn.
  - **Expected effect** (not yet measured): once the manager is nearly
    deterministic, the mask is a function of s and adds no information. Any
    gain should show early in training and under `manager_masks_reward`.
  - **Config, resume and launch.**
    - It requires `use_poi_manager` (`trainer.validate` raises otherwise).
      With the flag off, collection traces the code it did before.
    - It is not in `run.META_FIELDS`, for the reason given above. It changes
      the critic's input width, so the load shape check (see JAX MAPPO,
      Outputs) refuses a file trained under the other value, in both
      directions.
    - The launch prints `critic sees mask: on (critic input <gs_dim> + <P>)`
      or `off` on the `poi_manager=on` line.
  - **`view()`:** the value maps give the critic the recorded masks (see the
    value maps' Code bullet). Calling it without masks raises.
  - **Smoke-verified 2026-11-30** (CPU, `rover_2a_3poi_c2_implicit_gs`, both
    model groups): trains 2 updates, resumes a third with
    `checkpoint=true`, evaluates and renders every figure. No training
    result.
  - **Tests** (`test_poi_manager.py`, 14 cases plus the key test and the
    load test):
    - the critic's input layer is `gs_dim + P` wide with the flag and
      `gs_dim` without it;
    - the stored critic input is the manager's global state followed by its
      mask;
    - the stored values are the critic's on that input;
    - the bootstrap value reads the manager's mask;
    - one state with two masks gets two values;
    - updates and evaluation stay finite, under both model types and in the
      three mask modes (observation, both, reward only);
    - the flag without the manager raises;
    - the key chains are unchanged;
    - both loaders refuse the other width, in both directions (the same
      test covers `actor_sees_global_state`).

    `test_value_map.py`: the probe equals a host loop on `concat(gs,
    recorded mask)`; another mask changes the values (negative control); a
    slice at the team centre holding the step's mask equals the path's
    value; no masks raises; and `view()` writes every figure.
- **Order within a step** (`trainer._env_step`): global state from the true
  state → the manager samples a mask → the rovers' observation is rebuilt
  under it → the rovers act on that observation, which is what `Transition.obs`
  stores (followed by each rover's global state under
  `actor_sees_global_state`, see below).
- **Training:** a feedforward actor and critic (`manager_config`: the run's
  config with `use_recurrent_policy: false`), trained on the team reward by
  the same `mappo.ppo_update` as one agent per env, from the same rollouts,
  right after the rovers' update. Every hyperparameter (learning rates, 15
  epochs, clip, entropy 0.01, ValueNorm, Huber, γ, λ, hidden 64) is the
  rovers'. PPO uses the sum of the per-POI log probabilities and entropies;
  stored manager actions have shape `(T, B, 1, n_pois)`.
- **Start:** each Bernoulli logit's bias is `manager_init_bias` (default 3.0).
  At the start each POI is shown independently with probability near
  sigmoid(3.0) = 0.95, so every POI is
  shown with probability 0.95^P (0.86 at 3 POIs, 0.82 at 4, 0.75 at 6), and
  0.95 · P POIs are shown on average (2.86 measured at 3, 5.71 at 6): close
  to a run without a manager, less so as P grows.
- **Keys:** `fold_in(..., 1)` of the rovers' init, action and update keys, so
  the rovers' key chains are those of a run without the manager.
- **State and files:** `RMAPPOTrainState.manager` holds the manager's train
  state (`None` without one). The saved params and the train checkpoint gain a
  `manager` entry, so resume and `evaluate=true` restore it. Evaluation takes
  the most likely mask (show when the POI logit is nonnegative).
  Old categorical-manager checkpoints are incompatible with the new head.
  `META_FIELDS` is unchanged, so the manager's settings are not checked on resume.
- **Logged** every update, next to the rovers' losses: `manager_policy_loss`,
  `manager_value_loss`, `manager_dist_entropy` (entropy of the pattern
  distribution, in nats; ln 8 = 2.08 is uniform over 3 POIs' patterns),
  `manager_explained_variance` and the other `ppo_update` metrics with a
  `manager_` prefix. `manager_pois_shown` is the mean number of POIs shown per
  step over the rollout, i.e. how much the manager hides.
- **The step order has one definition**, `manager.observe_with_manager`: the
  manager's mask from the global state, then the rovers' observation rebuilt
  under it (`env.observe(state, poi_mask)`). Collection, evaluation and
  `view()` all call it.
- **`view=true` (added 2026-11-19)** renders the manager.
  - `ManagedViewPolicy` (`run.py`) wraps `RecurrentViewPolicy` and acts in
    evaluation's order. The manager takes its most likely mask (show when the
    logit is ≥ 0), so each step's mask is binary.
  - `rollout_view_policy` records each step's mask in
    `Trajectory.poi_masks` `(T, P)`.
  - Besides the usual figures, each episode gets
    `manager_masks_seed<k>.png` in `view_dir` (`visualize.plot_poi_masks`).
    - Left: the arena without rovers, each POI's radius disc filled by its
      **share of steps shown**: the steps on which the mask showed it divided
      by the episode's steps. It is drawn on the reference palette's
      sequential blue ramp, fixed 0-100%, with the share written inside.
    - Right: one row per POI, the steps the manager showed it (a black tick
      where it was used up), and below on the same step axis the steps it
      paid.
  - "Shown" is the manager's own mask (the author's choice). On a `_hidden_gs`
    group the env may still hide a POI the manager shows; the figure's
    footnote says so.
  - Checked 2026-11-19 on `rover_2a_3poi_c2_implicit_gs` trial 3 (return
    4.80 on all three seeds, as in the replays below):
    - POI 1 is shown until it is used up at step 30, then hidden;
    - POI 2 alone is shown on the way to it (steps 30-48);
    - shares 34-35% (POI 0), 29-32% (POI 1), 72-73% (POI 2).
- Original categorical version smoke-verified 2026-11-16 (CPU,
  `rover_2a_3poi_c2_implicit_gs`, 2 updates):
  trains, resumes one more update with `checkpoint=true`, evaluates;
  `manager_pois_shown` 2.86 at the first update. Bernoulli coverage is in
  `algorithms/tests/test_poi_manager.py`: joint probabilities, entropy,
  gradients, sampling, and 16-POI collection/update/evaluation. It also
  checks the view policy against an independent host loop through the
  networks' apply functions: with head biases (3, −3, 3), POI 1 is hidden on
  every step, and the masks and actions match. A negative control checks that
  hiding POI 1 changes the observation. It also checks that the mask figure
  is written.
- **First result (analysed 2026-11-17), `rover_2a_3poi_c2_implicit_gs`, 10
  trials, 10M steps.** Final return (mean evaluation over the last 10% of
  updates; maximum 6.0): `rmappo_manager` 3.60-4.80 (mean 4.28), every
  other arm 2.13-2.40 on `_gs` (`rmappo` trial 2 stopped at 6.3M steps) and
  2.71-2.97 (arm means) on `_hidden`. The saved heads are Bernoulli (3
  logits). Replays (64 deterministic episodes per trial) reproduce the
  logged returns.
  - **The order is not the optimal one.** Every trial goes to POI 1 (the
    nearest, the trap) first. Then trials 3, 6 and 9 take 1→2 (4.80, the
    scripted ceiling for that order), trials 0, 1 and 4 take 1→0→2 (4.56-4.75,
    scripted 5.29) and trials 2, 5, 7 and 8 take 1→0 and stop (3.60). None
    takes 0→1→2 (scripted 6.00, the only order that uses everything up).
    Each trial's order is fixed within its first 0.3-2.6M steps.
  - **What the manager does:** once POI 1 is used up it hides it (shown on
    0-5% of steps) and in the 1→2 and 1→0→2 trials shows exactly one
    remaining POI (pattern 001 or 100 on 95-100% of travel steps). The rovers
    leave within 2 steps and reach the next POI at near full speed. Its input
    holds the budgets; the rovers' observation does not.
  - **Without it:** every `_gs` arm uses POI 1 up at step 31 and parks
    there, the base group's behaviour, so the global-state critic alone
    changes nothing. `_hidden` reveals the optimal order, but used-up POIs
    stay sensed: after POI 0 runs out (step 22) the rovers stay inside it
    15-24 more steps, and POI 1 is used up in only 35-49% of episodes, too
    late for POI 2.
  - Untested explanation for the `_hidden` gap: its used-up POI stays
    visible, while the manager shows a single target. Since 2026-11-17 the
    `_hidden` groups hide used-up POIs, so retraining
    `rover_2a_3poi_c2_implicit_hidden` (after moving its old runs) tests
    it. The replay scripts are not
    in the repository.

**The rovers' actor reads the global state (`params.actor_sees_global_state`,
added 2026-12-04; not on-policy's).** Model groups `rmappo_actor_gs`
(`rmappo` plus the flag) and `rmappo_manager_actor_gs` (`rmappo_manager`
plus the flag).
```
uv run python train.py env=rover_2a_3poi_c2_implicit_gs model=rmappo_actor_gs trial_id=0
```
- **Purpose:** to test whether the POI manager's privileged information
  explains its gain. The manager reads the global state (rover positions, POI
  positions, budgets); the rovers' observation has no budgets and no POI
  values. With the flag the rovers read that same global state.
  - Without a manager (`rmappo_actor_gs`): the information without the
    manager.
  - With a manager (`rmappo_manager_actor_gs`): what the manager adds once
    the rovers already have the information.
  - Both runs go beside `rmappo` and `rmappo_manager` in the same `_gs`
    results directories.
- **Input:** each rover's own 16-wide observation followed by its own copy of
  the global state, width `obs_dim + 2A + 3P` (29 on
  `rover_2a_3poi_c2_implicit_gs`).
  - The copy is `env.agent_global_state(state)` `(A, gs_dim)`: the global
    state's values with that rover's position first, then the other rovers'
    in index order, then the POI block unchanged (see the rover section's
    Global state). Without the reordering, rovers sharing one network could
    not tell which position is their own. With one rover it is the global
    state itself.
  - The observation is kept because the global state has no heading, and
    steering needs the heading-relative sectors.
  - Caveat for reading the results: the heading is in neither part, so
    using an absolute position (e.g. "drive to POI 2") means relating the
    global state to the sectors.
  - With a manager, the observation part is the manager's masked one, while
    the global-state part shows every POI, hidden or not.
- **One definition:** `trainer.actor_input_fn(config, env)` (the input from
  the observation and the env state) and `trainer.actor_input_dim(config,
  env)`.
  - Used by collection, evaluation, `view()` (`RecurrentViewPolicy`, and
    through it `ManagedViewPolicy`) and the parameter reload.
  - Collection stores the input as `Transition.obs`, so the PPO update reads
    it unchanged.
  - The view policies build it from the decision's env state. Calling one
    without the state raises.
- **Config, resume and launch.**
  - `validate` requires the env's `agent_global_state` hook
    (`env.global_state: true`).
  - Not in `run.META_FIELDS`, as for `critic_sees_manager_mask`. It changes
    the actor's input width, so the load shape check refuses a file trained
    under the other value, in both directions.
  - The launch prints `actor input=<width> | actor sees global state: on
    (observation 16 + global state <gs_dim>, own position first)` or `off`.
- **Smoke-verified 2026-12-04** (CPU, `rover_2a_3poi_c2_implicit_gs`, both
  model groups, through `train.py`): trains 2 updates, resumes a third with
  `checkpoint=true`, evaluates and renders every figure. No training result.
- **Tests:**
  - `test_actor_global_state.py` (13 tests):
    - `agent_global_state` puts each rover's position first, keeps the POI
      block, equals the global state with one rover, and exists only under
      `global_state: true`;
    - the flag without the hook raises;
    - with and without the flag × manager × model type: the actor's input
      layer width, the stored input rebuilt from the rollout's first state
      (the masked observation under a manager), a first-minibatch ratio of
      1, finite evaluation;
    - two states that differ only in one POI's budget give the same
      observation but different actions with the flag, identical ones
      without it (the negative control);
    - the view policies equal a host loop on `concat(observation, agent
      global state)`, with and without a manager, and raise without the env
      state.
  - The load test in `test_poi_manager.py` covers both input-widening flags.
  - `test_value_map.py`: `view()` writes every figure, with and without a
    manager.
- **First result (analysed 2026-12-08), 48 `_gs` / `_hidden_gs` groups
  (the grid, `_20x20` and `_26x26` families, 1-5 rovers), 10 trials each.**
  Final return (mean evaluation over the last 10% of updates), Mann-Whitney
  p < 0.05 against `rmappo`: `rmappo_actor_gs` is worse on 12 groups, better
  on 12, not different on 24.
  - Better mostly on plain `_gs` groups, where the rovers cannot otherwise
    tell a used-up POI from a live one (e.g. `rover_2a_16poi_c1_grid_gs`
    14.4 → 23.8, `rover_2a_4poi_c2_implicit_20x20_gs` 2.4 → 3.6).
  - Worse mostly on `_hidden_gs` groups, where hiding already gives that
    cue (e.g. `rover_2a_16poi_c2_grid_hidden_gs` 15.0 → 7.6,
    `rover_5a_16poi_c2_grid_hidden_gs` 18.0 → 11.7).
  - The exception confirms the reading: on the coupling-1 grid
    `_hidden_gs` groups with 2-4 rovers it is better (about 20 → 23-30).
    Hiding shows one POI at a time, so `rmappo` sends the whole team to it
    at any team size; the global state lets the team split.
  - Untested explanation for the losses: the global-state values (~0.5)
    are much larger than the sensor readings (at most 1 / `n_pois`), so
    they dominate the actor's first layer. LayerNorm scales every input
    feature by one factor, so it keeps that imbalance; it is in the raw
    scales. Measured on random-action states (first layer, linear split by
    input block): on `rover_1a_4poi_c1_implicit_20x20_hidden_gs` the POI
    sectors drive 100% of `rmappo`'s first layer but 18% of
    `rmappo_actor_gs`'s (own position 38%, budgets 43%). The global state
    has no heading, so steering by absolute position needs the GRU to infer
    it.
  - Information alone does not explain the manager's gain on the implicit
    coupling-2 `_gs` groups: `rmappo_manager` 4.8-9.1, `rmappo_actor_gs`
    3.4-3.7, close to `rmappo`. On the coupling-1 grids the two are closer.
  - The analysis scripts are not in the repository.

**No input LayerNorm (`<group>_noln` model groups, added 2026-12-08).** One
twin of every `rmappo_jax` model group (14), each inheriting its parent and
setting only `model_params.use_feature_normalization: false`. Each composes
to exactly its parent's config plus that key (checked for all 14).
- What changes: no LayerNorm on the input of any network: the rovers' actor
  and critic, and the per-step POI manager's actor and critic (its
  `manager_config` copies the rovers' config). The LayerNorms after each
  hidden layer (`fc_norm_<i>`) and after the GRU (`rnn_norm`) stay; they are
  always on, as in on-policy. `mappo_jax` has no LayerNorm.
- Why (the author's choice): every rover input is already in [0, 1], and
  the input LayerNorm discards the input's common scale, so a lone sensed
  POI reads the same at every distance (see JAX MAPPO, "Input LayerNorm
  hides distance").
- What it does not do: fix `rmappo_actor_gs`'s imbalance (see its first
  result above). Without the LayerNorm the small sensor readings also lose
  the amplification it gave them in `rmappo`.
- Twins rather than a new default (the author's choice): the parameter
  files of the ~8,000 `rmappo_jax` trial directories on disk hold the input
  LayerNorm's weights, and the key is not in the results path. Under a new
  default they would no longer fit their config, and `checkpoint=true` would
  skip them as finished.
- Not in `run.META_FIELDS`. A `_noln` file loaded under a config with the
  input LayerNorm is refused (missing weights); the other direction loads
  silently (see Loose ends).
- Smoke-verified 2026-12-08 (CPU, `rover_2a_3poi_c2_implicit_gs`,
  `rmappo_noln`, `rmappo_actor_gs_noln`, `rmappo_manager_noln`, through
  `train.py`): trains 2 updates, resumes a third with `checkpoint=true`,
  evaluates and renders every figure. The saved actor, critic and manager
  have no `feature_norm` parameters, and keep `fc_norm_*` and `rnn_norm`. No
  training result.

**Before comparing with `mappo_jax`:** a gap mixes hyperparameters with
implementation. On groups that do not set `n_steps` (all rover groups) the
batch is 200 × 32 = 6,400 env steps against `mappo_jax`'s 1048 × 32 = 33,536,
i.e. ~5× the updates, each of 15 full-batch epochs. To separate the two, add a
model group with `mappo_jax`'s hyperparameters (in a model group, never on the
command line, because of the results path).

⚠ **Memory:** before 2026-10-30 the critic input was repeated for every
agent row, and with on-policy's single minibatch a group with many agents and a
wide concatenated state could fill a GPU (measured 12.3 GB at 16 agents with a
640-wide state on a removed MJX group; 5.4 GB with `n_minibatches: 4`). The
critic now reads it once per env; not re-measured. Rover's state is
`16 * n_agents` wide (256 at 16 rovers).

**Checks:** `uv run pytest algorithms/tests/test_rmappo_jax.py -q` (38 tests,
CPU stubs, and SMAX 3m for two of them). They cover the GRU against
torch's `nn.GRU` through on-policy's `RNNLayer`, ValueNorm against a numpy
transcription, Huber/mse, the clipped value `max`, inactive rows, batch-wide
normalization, recurrent re-evaluation reproducing the rollout's log-probs to
1e-5 (with a negative control), a first-minibatch ratio of exactly 1,
persistent rollouts, both time-limit modes, no bootstrap after termination,
masked actions, end-to-end runs, `n_steps` rounding, the defaults, the
rejections, the decay schedule, the checkpoint round trip, each agent's reward
in the buffer (shared and per agent), and the critic's single read per env
(head width 1 or `n_agents`, one hidden state per env, a team value identical
across agents, an update that moves it). Re-evaluation covers the critic's
per-env chunks for a team head and a per-agent head, and the masks negative
control breaks both the actor's log-probs and the critic's values.
`algorithms/tests/test_rover_trained_view.py` (3 tests, all pass since their
group was renamed to `rover_4a_2poi_c2` on 2026-11-19) checks that
`rollout_view_policy` + `RecurrentViewPolicy` reproduce an independent
functional rollout (both model types), reset the GRU between episodes, stop
at early termination, and record no POI masks.
`algorithms/tests/test_value_map.py` (32 tests, CPU, untrained networks)
covers the critic value maps:
- `CriticProbe.along` equals an independent host loop through the critic's
  apply function, with ValueNorm undone and a per-rover head averaged. It is
  checked for sector and `_gs` input, both model types, and a per-rover head.
  Negative control: zeroing the GRU memory changes the values.
- One compilation serves episodes of every length.
- A slice at the team centre with one heading equals the path's value.
- Moving the team changes a `_gs` critic. A `_gs` critic gives the same slice
  for 1 and 16 headings.
- Stub critics show the team translated as a block, clipped to the arena, its
  headings offset together.
- `discounted_return_to_go` is checked by hand. `phase_steps` is checked with
  shared, terminal and no depletions, and when subsampled. `visitation_maps`
  is checked against a numpy reference.
- Sampled view policies: the default is deterministic, a seed reproduces, and
  the chain runs on across episodes.
- `view()` end to end writes both figures: `rmappo_jax` on three groups ×
  both model types, the POI manager (whose sampled masks differ from its most
  likely ones), and `mappo_jax`.
- A critic that reads the POI mask (`critic_sees_manager_mask`, 3 tests):
  see that bullet in the manager section.
- An actor that reads the global state (`actor_sees_global_state`, 2 tests):
  `view()` writes every figure, with and without a manager.

**Smoke-verified 2026-10-27** on `rover_2poi_c2` (`trial_id=smoke`): train,
resume and evaluate; eval 2.00 of 2 by 128k steps; 0.02 s collection / 0.09 s
update per 6,400-step update; 1.1 GB GPU peak. (The other rows of that table
were removed MJX and SMAX groups.) **No full training result.**

## Rover domain (`environments/rover/`, added 2026-10-27)

A pure-JAX, physics-free 2D multi-rover world. Rovers steer; points of interest
(POIs) pay the team while enough rovers are near them.
- **Trains with** `algorithm=rmappo_jax` (`model=rmappo` / `mappo_mlp`; the
  default config) or `algorithm=mappo_jax` (`model=mlp`).
  - The base group sets a literal `n_envs: 32`, inherited by every variant.
    `make_rover_env` accepts it as a runner key
    (`environments.config.RUNNER_KEYS`) and ignores it.
  - What each rover trains on is `env.reward.mode` (see Default reward):
    `shared_reward` (default; `per_agent_rewards(env)` false, so both stacks'
    critics emit one team value) or `difference_rewards` (true: one value per
    rover). Both critics read the state once per env. Both runners print
    `reward_mode=`.
  - ⚠ The mode is not in the results path
    (`<env group>/<model group>/<trial>`). `env.reward.mode=...` on the command
    line trains into the shared-reward runs' directories, and with
    `checkpoint=true` it resumes them. Give each mode its own env group or
    model group: `conf/model/{rmappo,mappo_mlp}_diffrew.yaml` are `rmappo` /
    `mappo_mlp` plus `env.reward.mode: difference_rewards`.
  - ⚠ **Runs before 2026-11-04 were trained with used-up POIs hidden** (the
    old rule; see Observation). That rule is now `pois.hide_when_used_up:
    true`, which is not in the results path either. Every run on disk then
    (all 18 rover groups × 4 model groups × 10 trials) is in the same
    directories new runs would use: relaunching with `checkpoint=true` skips
    them as finished, and `evaluate=true` / `view=true` on one needs
    `env.pois.hide_when_used_up=true`. The width is unchanged (16), so
    without it an old policy loads and is scored silently under the new
    observation. The results have not been moved (the author's choice,
    2026-11-04).
  - **Global state (`env.global_state`, added 2026-11-16).** Off by default
    (base group `false`): there is no global-state hook, and the critic reads
    the concatenated observations (64 dims at 4 rovers). `true`:
    `BaseRoverEnv` publishes `global_state(state)` and `global_state_dim =
    2 * n_agents + 3 * n_pois`, i.e. rover positions and POI positions (each
    divided by the arena size) and each POI's `remaining / value`, all in
    [0, 1]. The attributes exist only under the flag, because both stacks
    detect the hook with `hasattr` (`mappo_jax.trainer.global_state_fn`). The
    critic of both stacks then reads it, every POI included, hidden or not.
    The `rmappo_jax` POI manager requires it. The flag also publishes
    `agent_global_state(state)` `(A, gs_dim)` (added 2026-12-04): each
    rover's own copy, the same values with that rover's position first and
    the other rovers' in index order, read by the `rmappo_jax` actor under
    `actor_sees_global_state`. It is not in the results path,
    so the flag has its own groups: **`<parent>_gs` (56 groups, 2026-11-16)**
    inherits `<parent>` and sets only `global_state: true`. Each composes to
    exactly its parent's config plus that key, and shares its parent's
    `ROUTE_PLANS` entry and return floor (`policies.plan_parent`). The parents
    are the base, `_hidden`, `_ord` and `_ord_hidden` groups of 14 families:
    - `rover_1a_3poi_c1_implicit012` and `rover_2a_3poi_c2_implicit`
      (`rover_2a_3poi_c2_implicit_gs`, 13 values, was the first);
    - `rover_<n>a_16poi_c<n>_grid`;
    - `rover_<n>a_6poi_c<n>_implicit_26x26`;
    - `rover_<n>a_4poi_c<n>_implicit_20x20`.

    The last three families are for n = 1, 2, 4, 6. The 16 grid `_gs` groups
    have 16 POIs and also support `model=rmappo_manager`, whose Bernoulli
    head has one output per POI.
  - **More rovers than the coupling needs (48 groups, 2026-12-01).** The
    `_gs` and `_hidden_gs` groups of eight source groups with 1 to 3 more
    rovers and every coupling kept. The name changes only the rover count,
    except for `rover_2a_3poi_c2_implicit` (last bullet):
    - 1-rover sources (coupling 1), 2, 3 and 4 rovers:
      `rover_1a_3poi_c1_implicit012`, `rover_1a_4poi_c1_implicit_20x20`,
      `rover_1a_6poi_c1_implicit_26x26` and `rover_1a_16poi_c1_grid`;
    - 2-rover sources (coupling 2), 3, 4 and 5 rovers:
      `rover_2a_3poi_c2_implicit`, `rover_2a_4poi_c2_implicit_20x20`,
      `rover_2a_6poi_c2_implicit_26x26` and `rover_2a_16poi_c2_grid`.
    - Each file inherits its source with the same suffix (e.g.
      `rover_3a_4poi_c1_implicit_20x20_hidden_gs` inherits
      `rover_1a_4poi_c1_implicit_20x20_hidden_gs`) and sets only `n_agents`.
      Checked: each composes to its source's full config plus `n_agents`.
      No base, `_ord` or `_hidden` group exists with the larger teams.
    - What changes: `n // coupling` POIs can pay at once. Only the 3-rover
      coupling-2 groups still work one POI at a time; everywhere else teams
      can split. The implicit families' design (one POI paying at a time
      leaves one visiting order that uses every POI up) then no longer
      binds. The `_hidden_gs` groups still reveal one POI at a time, in
      order, so a second team cannot sense its POI until the earlier ones
      are used up. It still pays if a rover reaches it.
    - `rover_2a_3poi_c2_implicit`'s larger teams are named
      `rover_{3,4,5}a_3poi_c2_implicit012_{gs,hidden_gs}` (the author's
      choice), as its 1-rover version is `rover_1a_3poi_c1_implicit012`.
      Without the `012`, `rover_3a_3poi_c2_implicit` would read like
      `rover_3a_3poi_c3_implicit`, a different layout.
    - Plans: see `ROUTE_PLANS` below (`MORE_ROVER_FAMILIES`).
  - `view=true` writes the arena and trajectory PNGs (see JAX MAPPO).
  - **Smoke result (2026-10-27, 128k steps = 20 updates):** `rmappo` reached
    deterministic eval 2.00 of 2.00 (0.01 untrained, 1.81 at update 10).
    Replayed over 256 episodes: mean return 1.998, both POIs used up in 255.
    Scripted coalition 2.000, random 0.016. The learned policy is a sequential
    swarm (all four rovers on one POI, then two cross to the other), finishing
    in a median of 70 steps against the scripted split's 28.
- Outside training: `environments.rover.config.load_rover_env(variant)`.
  ```
  from environments.rover.config import load_rover_env
  env = load_rover_env("rover_2poi_c2", overrides=["env.n_agents=6"])
  ```
- **Contract** (the functional API above, serving evolutionary algorithms and
  RL alike): `step` takes no PRNG key (dynamics are deterministic).
  `step(state, actions, poi_mask=None)`: a `(P,)` bool mask, when given, gates
  what the rovers are paid. `step`'s per-rover reward (shared or difference)
  leaves out the payout of every POI where it is false. The world is not
  masked: every POI pays into `info["task_reward"]` (G) and drains as without
  it (since 2026-12-07; before, a masked POI paid nothing and kept its
  budget). The returned observation is never masked. It is passed to the
  reward model only when given, as `observe(state, poi_mask)` does. Attributes
  `n_agents`, `n_pois`, `observation_dim`, `action_dim = 2`, `discrete = False`,
  `max_steps`, `world_size`, `world_diagonal`, `spawn_region`,
  `per_agent_rewards`, `reward_mode`. `step`'s reward has shape
  `(n_agents,)` in every mode; `info["task_reward"]` is the team reward `G`,
  which evaluation, logging and rollouts score. `info` carries
  `task_reward`, `agent_positions`, `agent_headings`, `agent_speeds`,
  `poi_remaining`, plus the reward model's keys (`shared_reward`,
  `difference_rewards`, `poi_observed`, `poi_unlocked`, `poi_active`,
  `poi_payout`). State (`state.py`) is a flat
  pytree of arrays: `RoverEnvState(rovers=RoverState(position, heading),
  pois=POIState(position, coupling, radius, value, rate, remaining, order,
  enforce_order, hide_until_unlocked, hide_when_used_up), t)`.
- **Dynamics** (`BaseRoverEnv.move`). Action `a = [turn, speed]` in `[-1, 1]²`:
  - `heading <- wrap(heading + a0 * max_turn)`, wrapped to [-π, π);
  - `speed = (a1 + 1)/2 * max_speed`, set directly each step (not integrated),
    so `a1 = -1` stops the rover;
  - the rover turns first, then moves along its new heading; its position is
    clipped to `[0, W] × [0, H]`.

  Walls are inert and never end the episode. Spawn: uniform in `spawn_region`
  with a uniform heading.
- **Observation** (`SectorDensityObservation`, 16 dims): 8 agent sectors, then
  8 POI sectors.
  - **Sectors are heading-relative.** Sector 0 is centred on the heading and
    spans [-22.5°, 22.5°); numbering runs counterclockwise (sector 2 left,
    sector 6 right). There is no heading channel, so world-frame sectors would
    leave a turning policy unable to tell which way to turn.
  - **Presence** = `Σ over entities in the sector with d < R of (1 − d/R)`,
    divided by `n_agents − 1` (agents) or `n_pois` (POIs); bounded in [0, 1].
  - The agent block excludes self **by index**, so a co-located teammate is
    sensed.
  - **Every POI is sensed, used up or not** (since 2026-11-04). The block
    carries no budget, so a used-up POI reads exactly like a live one: the
    observation does not say which POIs are finished.
    - `hide_when_used_up: true` (POI key: a `pois:` block default that an
      entry overrides; the base group sets `false`) hides a POI once it is
      used up. That was the only rule before 2026-11-04 (see the ⚠ above on
      the runs on disk). Since 2026-11-17 every `_hidden` group sets it (see
      `_ord_hidden` below), so there a rover senses only POIs that can
      still pay.
  - Locked POIs (see Temporal coupling) are sensed like unlocked ones, so the
    observation does not say which POIs can pay yet, unless the POI sets
    `hide_until_unlocked` (see Temporal coupling).
  - A hidden POI (either flag) still counts in the `n_pois` denominator. The
    rule is `pois.visible(pois)`:
    `(remaining > 0 | ~hide_when_used_up) & (~hide_until_unlocked | order_reached)`.
  - `sensor_radius: null` = the arena diagonal (global sensing).
  - Binning goes through `environments/sectors.py:sector_onehot`.
- **Default reward** (`CouplingDepletionReward`), on post-move positions:
  - a POI is active when ≥ `coupling` rovers are within its radius (inclusive),
    its `remaining` budget is > 0, and it is unlocked (see Temporal coupling).
    `step`'s `poi_mask` (the POI manager under `manager_masks_reward`) does
    not change which POIs are active, their payouts or `G`. It only zeroes
    the hidden POIs' payouts in what the rovers are paid
    (`info["shared_reward"]`, and each POI's contribution to
    `info["difference_rewards"]`). Without a mask the rovers' pay is computed
    exactly as before;
  - an active POI pays `min(rate, remaining)` per step and its budget drops by
    that much; extra rovers add nothing;
  - budgets below 1e-6 snap to 0, so value 1.0 / rate 0.05 depletes in exactly
    20 coupled steps;
  - the team reward `G` is the sum of payouts (`RewardOutput.team_reward`,
    `info["task_reward"]`). `info["shared_reward"]` is `G` for every rover; it
    replaced `info["agent_rewards"]` (each payout split equally among the
    rovers observing it) on 2026-10-30;
  - `CouplingDepletionReward(mode)` (yaml `reward.mode`, default
    `shared_reward`) picks `step`'s per-rover reward by its info key:
    `shared_reward` or `difference_rewards`. Both are in `info` in either
    mode. It sets `per_agent_rewards = (mode != "shared_reward")`; an unknown
    mode raises;
  - `info["difference_rewards"]` (added 2026-10-30) is each rover's
    difference reward `D_i = G − G_{−i}`: this step's team reward minus the one
    with rover i removed, the other rovers and the POI budgets unchanged.
    - Removing rover i lowers the count of every POI it observes by one, so
      `D_i` is the payout of the POIs whose coupling it completes exactly.
      Computed as a batch of counterfactual counts through the same
      `_payout` rule as `G`.
    - A rover beyond a POI's coupling earns 0 from it (where the equal split
      still paid it); so does a rover waiting alone at a POI whose coupling is
      not met. The `D_i` need not sum to `G`.
    - It is per step: the counterfactual does not replay how the missing rover
      would have changed later budgets. It keeps the locks too, so a rover at
      a locked POI earns 0 and no rover is credited for unlocking later POIs;
  - `terminated` = every POI used up; `truncated = (t ≥ max_steps) &
    ~terminated`, so the two never fire together.
- **Temporal coupling (POI `order`, added 2026-11-02).** Every POI has an
  integer consumption `order` (`POIState.order`, int32), next to its spatial
  `coupling`. Its order is reached once every POI of a lower order is used up
  (`pois.order_reached`); with `enforce_order: true` it pays only from then
  on. Equal orders constrain nothing, and gaps in the numbering do not
  matter.
  - Set per entry in `pois.entries` (`order:`, integer ≥ 0, default 0), so
    every existing variant (all 0) is unchanged. It is a key of the `static`
    POI model, not a separate `type:`: the pytree state cannot hold `None`, so
    every POI carries the field anyway. The `_ord` groups use it.
  - `pois.unlocked(pois)` (= `order_reached | ~enforce_order`) is the one
    definition of when a POI may pay, read by the reward (difference rewards
    included) and by the scripted coalition policy. The lowest order with
    budget left is always unlocked.
  - The lock is read from the budgets at the start of the step: a POI unlocks
    on the step after the last earlier POI's final payout.
  - **`enforce_order` (added 2026-11-05)**, a POI key like the hide flags (a
    `pois:` block default that an entry overrides). `true`: a POI pays only
    once its order is reached. `false`: the order locks no reward, so the
    scored task is the unordered layout's, and the order acts only through
    `hide_until_unlocked`, which still follows `order_reached`. That pair
    reveals POIs in order without changing the task, i.e. an observation-only
    change. With neither flag the order does nothing. Not in the results
    path.
  - **Off unless set (2026-12-11, the author's choice).** The base group and
    `StaticPOIs` both default to `false`, so an ordered group must set
    `enforce_order: true` itself.
    - Until that day both defaulted to `true`. The base group was changed
      in commit `f3c8452`, `StaticPOIs` the same day.
    - Every `_ord` group sets it under `pois:`. An `_ord_hidden` group
      inherits it from its `_ord` group; a plain `_hidden` group still sets
      `false`.
    - Checked: each of the 193 groups that existed before the change builds
      the same env as before. That covers the composed config and the flag
      on every POI above the lowest order, the only POIs where it acts.
    - The env that `reward_base` builds (`base_env_config`) drops the key,
      so it now gets `false`, like an unordered yaml group. With every order
      0 the flag acts on nothing, so its behaviour is unchanged.
  - `StaticPOIs` warns when a POI is ordered after one that can never pay
    (coupling > `n_agents`): it never unlocks (enforced) or is never sensed
    (not enforced, hidden). It also warns when `enforce_order: true` is set
    but none of the POIs it is set on has an order above the lowest (nothing
    to enforce; before 2026-12-11 it warned about `false` there, the
    then non-default value). And it warns when POIs above the lowest order
    neither enforce it nor hide (the order acts on nothing), which catches an
    ordered group that forgot `enforce_order: true`. No group warns (checked
    2026-12-11, the `reward_base` env included).
  - **Scored with and without the order.** `reward` scores a run in its own
    env, so an `_ord` group's `reward` is the ordered task and not comparable
    to its unordered group's; `_ord` → `_ord_hidden` compares the same task
    (hiding changes only the observation); a `_hidden` group
    (`enforce_order: false`) scores the unordered task. `reward_base` scores
    every one of them with the order removed, i.e. the order lock and hiding
    as training-only biases (see Training stacks).
  - **Hiding locked POIs (`hide_until_unlocked`, added 2026-11-03).** A POI
    with `hide_until_unlocked: true` is not sensed by the rovers until its
    order is reached. It appears on the step it unlocks. With
    `enforce_order: false` it pays while hidden (and may be used up hidden).
    - What changes: the observation only, through `pois.visible(pois)` (see
      Observation). The reward and the lock are unchanged: a flagged POI pays
      exactly when an unflagged one would.
    - The rover critic reads the concatenated observations, so it does not
      see a hidden POI either.
    - A hidden POI still counts in the `n_pois` normalizer: while locked it
      reads as absent, and once unlocked exactly as an unflagged POI. Since
      2026-11-04 a used-up POI stays sensed by default, so a hidden locked POI
      no longer reads as used up (it did under the old rule,
      `hide_when_used_up: true`).
    - Set per entry in `pois.entries`, or as a `pois:` block default (like
      `radius` / `value` / `rate`) that an entry overrides; the base group
      sets `hide_until_unlocked: false`. One line hides every locked POI of
      a variant: `pois: {hide_until_unlocked: true}`, or on the command line
      `env.pois.hide_until_unlocked=true`.
    - A POI of the lowest order is never locked, so its flag does nothing.
      `StaticPOIs` warns when the flag is set but acts on no POI (e.g. on a
      layout with a single order), and raises on a non-boolean value.
    - It is not in the results path, so a command-line override trains into
      the unflagged group's directory: give a flagged layout its own env group.
    - **`<name>_ord_hidden` groups (2026-11-03)**, one per `_ord` group:
      `rover_4a_2poi_c2_ord_hidden`, `rover_4a_4poi_c1234_ord_hidden`,
      `rover_6a_6poi_c3_ord_hidden`, `rover_16a_2poi_c8_ord_hidden`,
      `rover_16a_6poi_c844844_ord_hidden`. Each inherits its `_ord` group and
      sets only `pois.hide_until_unlocked: true` and, since 2026-11-17,
      `pois.hide_when_used_up: true`; it hides at reset every POI above the
      lowest order, and every POI once it is used up. Every plain `_hidden`
      group inherits an `_ord_hidden` group, and every `_hidden_gs` /
      `_ord_hidden_gs` group inherits its parent, so both flags reach all 70
      `_hidden` groups from these files. Its runs on disk predate the second
      flag (see Loose ends).
    - ⚠ **Where hiding acts.** Over 8 scripted-team episodes per group, the
      observation differed from the parent's on 129 steps
      (`rover_4a_2poi_c2_ord_hidden`, global sensing) and 494
      (`rover_4a_4poi_c1234_ord_hidden`, global sensing), and on **none** in
      `rover_16a_2poi_c8`, `rover_6a_6poi_c3` and `rover_16a_6poi_c844844`
      (`_ord_hidden`). Their sensor radius (2.0, 2.0, 4.0) already keeps a
      locked POI out of range: it is farther than that from the spawn box
      and from the POI being worked. That holds for scripted rovers only:
      trained rovers stray, and on `rover_6a_6poi_c3_ord` they had a locked
      POI in range on 73-75% of rover-steps (next bullet).
    - **Measured effect of hiding (2026-11-04, `rmappo_jax`, 4 arms × 10
      trials, final return = mean evaluation over the last 10% of updates, as
      a fraction of the maximum, `_ord` → `_ord_hidden`).** All trained under
      the old rule (used-up POIs hidden); those runs were overwritten by the
      re-measurement below.
      - `rover_4a_2poi_c2`: 0.98-1.00 → 0.99-1.00, no effect. Splitting into
        two pairs solves the ordered task too: the pair at the locked POI
        waits for it to unlock.
      - `rover_4a_4poi_c1234`: 0.79-0.89 → 1.00 in every arm (p ≤ 0.02).
        Hidden, one POI is sensed at a time and every coupling is ≤ 4, so the
        whole team follows the one visible POI.
      - `rover_6a_6poi_c3`: 0.04-0.06 → 0.24-0.46 in every arm (p < 0.001).
        Replaying the `_ord` policies (64 episodes per trial): 55-62% of
        rover-steps inside a locked POI's radius, and ≥ 3 rovers parked at
        a locked POI on 53-63% of steps. Hidden: 6-7% and ~0%.
      - `rover_16a_2poi_c8`: no significant change; POIs out of sensor range
        from the spawn box limit every arm (≤ 0.33).
      - `rover_16a_6poi_c844844`: only `mappo_mlp_diffrew` changes
        significantly (0.41 → 0.63, p = 0.01); the `rmappo` arms are
        slightly lower when hidden (n.s.).
      - Why: the POI sectors sum presence over anonymous POIs in the rover's
        heading frame, so a locked and an unlocked POI produce the same input.
        Hiding makes "sensed" mean "pays now". The cost (under the old rule):
        a hidden POI read as used up, so a feedforward critic could no longer
        tell how many POIs were left. `mappo_mlp`'s late explained variance fell from 0.89 to 0.13
        (`c1234`) and from 0.87 to 0.34 (`c2`), while its policy still solved
        both. The GRU critic's rose.
    - **Re-measured 2026-11-05 with used-up POIs visible** (every group
      retrained; same arms and metric, as a fraction of the best scripted
      return, `_ord` → `_ord_hidden`, Mann-Whitney p per arm):
      - `rover_4a_2poi_c2`: 0.79-1.00 → 0.70-1.00, mixed (two arms lower,
        one higher).
      - `rover_4a_4poi_c1234`: 0.23-0.37 → 0.50-0.76, every arm p < 0.001.
      - `rover_6a_6poi_c3`: 0.13-0.19 → 0.69-0.97, every arm p < 0.001.
      - `rover_16a_2poi_c8`: 0.01-0.23 → 0.41-0.49, significant in the two
        shared-reward arms only.
      - `rover_16a_6poi_c844844`: no significant change (0.17-0.32).
      - `rover_3a_3poi_c3_implicit` (best scripted 6.12: POI 2 then POI 1):
        unordered, all 40 trials settle on POI 0 (radius 1.25, near the
        spawn, 0.01 per step) for 0.78-0.93. `_ord` locks POI 0 and 1 until
        POI 2 is used up, and all 40 trials score exactly 0. `_ord_hidden`:
        3 of 40 (all difference-reward arms) find POI 2 and reach 3.8-5.9;
        the other 37 score 0 (n.s.). The bottleneck is discovery: over 2048
        random-policy episodes, 2 rovers were never inside POI 2's radius
        (0.3) at once, so under `_ord` no trial sees a reward.
      - `rover_6a_3poi_c3_implicit`: unordered, every arm settles on POI 0
        (0.50-0.96 of the scripted 7.89); `_ord` scores 0 in all 40 trials
        (best scripted under the lock 6.43, since POI 1 can no longer be
        worked beside POI 2). `_ord_hidden` is misconfigured (see Loose
        ends).
    - **What the baselines learn (2026-11-05, replay of every trial: 64
      deterministic episodes, payout per POI).** `rover_2a_3poi_c2_implicit`:
      all 40 trials use up POI 1 (nearest) and stop (2.40 of 6.0); POI 0 and
      2 are > 7 units from it. `rover_4a_3poi_c3_implicit`: POI 1 only, or
      POI 1 then POI 0 (2.4-3.5); never POI 2. `rover_{3a,6a}_3poi_c3_implicit`:
      every trial sits on POI 0, the decoy. `rover_4a_4poi_c1234(_ord)`: the
      coupling-1 POI and part of the coupling-2 one. `rover_6a_6poi_c3_ord`:
      part of POI 0, then stall; `_ord_hidden`: 8 of 10 `rmappo` trials
      collect 5.85-6.0. `rover_16a_6poi_c844844(_ord_hidden)`: the two
      centre POIs (2.0) and no corner (7.07 away, sensor radius 4.0).
      Design rule from random-policy rollouts: rovers acting at random
      rarely meet a coupling ≥ 3 more than 3-4 units from the spawn, and PPO
      never found a POI whose coupling random rovers met in 0 of 1024
      episodes.
    - **Why hiding helps `rover_1a_3poi_c1_implicit012` (2026-11-11).** Final
      return (mean evaluation over the last 10% of updates, 10 trials per
      arm): both hidden groups beat both unhidden ones in all 4 arms
      (`rmappo`: 3.65 base, 3.62 `_ord`, 5.89 `_hidden`, 5.93 `_ord_hidden`
      of 6.0), and the lock alone adds nothing. `rover_4a_4poi_c1234` has the
      same ranking, for the reason given above.
      - Replays (8 deterministic episodes per trial): unhidden, `rmappo` takes
        1→0 (the trap) and parks. `_ord` takes 0→1, then sits on the used-up
        POI 1 for 40 steps (82% of episodes end there). `_ord_hidden` uses
        POI 1 up at the same step (55-58) and leaves within 1 step, collecting
        2.31 of POI 2's 2.4.
      - The mechanism, in four parts:
        1. No cue: used-up POIs are sensed and no budget is observed, so
           without hiding nothing marks the moment POI 1 runs out. Hiding
           makes POI 2 appear on that step.
        2. The lock gives no cue: by then every earlier POI is used up. It
           fixes only the start, worth nothing here (1→0 and 0→1 both pay
           3.6).
        3. No discovery: with sampled (training-like) actions, after POI 1 is
           used up the unhidden policies reach POI 2 in 4.4% of episodes
           (`rmappo`, all from 1 trial of 10) and 0% (`mappo_mlp`), against
           99% and 75% under `_ord_hidden`.
        4. Slack: one rover empties POI 1 with the ~43 steps POI 2 needs
           still left.
      - Controls:
        - `rover_2a_3poi_c2_implicit` (same layout, 2 rovers): POI 1 empties
          at step 64-67, too late for POI 2, so hiding ties the lock.
        - `rover_1a_3poi_c1_implicit`: the value is in the first POI, so the
          lock and hiding tie.
        - `rover_1a_4poi_c1_implicit`: the unhidden GRU learned every leg in
          all 10 trials (base 6.1); hiding helps only `mappo_mlp` (episodes
          ending parked on a used-up POI: 90% → 10%).
      - Chance discovery (a rover taking uniform random actions, 1024
        episodes per measurement):
        - `implicit012`: its last POI is reached in 1.6% of episodes from the
          spawn and 0.8% from POI 1 (never learned); its POI 1 in 10.8% from
          POI 0 (learned).
        - The 15×15 four-POI family's last POI: 6.25% from the spawn and 0.7%
          from the POI before it, after two easier legs (22%, 11%). It was
          learned.
      - The critic's explained variance (0.97-0.99 for the GRU critic in every
        group) does not separate the groups.
      - The `_20x20` / `_26x26` groups (see the rover section) keep these
        features.
    - Smoke-verified 2026-11-03: `rmappo_jax` trains (2 updates, CPU) and
      evaluates on `rover_4a_2poi_c2_ord01` (now `rover_4a_2poi_c2_ord`) with
      the flag on. Every variant builds with the flag off and on, observations
      stay in [0, 1], and POIs are hidden only in the 5 `_ord` variants.
  - The figures add `-O<order>` to each POI's label when a layout has more
    than one order (see Figures).
- **Pluggable components** (`components.py`): `BaseRoverEnv(n_agents, pois,
  observation=None, reward=None, ...)` takes any
  - `POIModel`: `init(key, env)`; `step(pois, rovers, t)` (identity by default,
    the hook for moving POIs); `validate(env)`;
  - `ObservationModel`: `obs_dim` and `__call__(env, state)`;
  - `RewardModel`: `__call__(env, rovers, pois) -> RewardOutput(reward,
    team_reward, pois, terminated, info)`: `reward` `(n_agents,)` is what the
    rovers train on, `team_reward` `()` what evaluation scores (kept apart
    because difference rewards do not sum to `G`). It returns the updated
    `POIState`, since depletion is part of the reward's semantics. Class
    attribute `per_agent_rewards` (default true; false = every rover is
    always paid the same).

  `__init__` checks the declared `obs_dim` against the emitted width, and the
  reward shapes, with `jax.eval_shape`. Register a new implementation in `config.py`
  (`POI_MODELS` / `OBSERVATIONS` / `REWARDS`, keyed by the block's `type:`) to
  make it selectable from yaml.
- **Config: one Hydra env group per POI layout (variant).**
  `conf/env/rover_2poi_c2.yaml` is the default: 4 rovers, 10×10 arena, spawn in
  `[4,6]²`, 100 steps, `max_speed` 0.5, `max_turn` π/4, global sensing, POIs at
  (2,8) and (8,2) with coupling 2, radius 1, value 1, rate 0.05. Variants
  inherit it (`defaults: [rover_2poi_c2, _self_]`) and override what differs; a
  `pois.entries` override replaces the whole list.

  | variant | rovers | arena | sensor radius | POIs (coupling) |
  |---|---|---|---|---|
  | `rover_2poi_c2` | 4 | 10×10 | global | (2,8) 2, (8,2) 2 |
  | `rover_2poi_c8` | 16 | 10×10 | 2.0 | (2,8) 8, (8,2) 8 |
  | `rover_4poi_c1234` | 4 | 10×10 | 2.0 | 4 corners: 1, 2, 3, 4 |
  | `rover_6a_6poi_c3` (was `rover_6poi_c3_ring`) | 6 | 14×14 since 2026-11-05 (was 10×10), spawn `[6,8]²` | global (2.0 until commit `9211f61`) | 6 of coupling 3 on two rings around (7,7) since 2026-11-05: inner radius 2.5 at 90/210/330° (POIs 0-2, rate 0.01, never used up in 100 steps), outer radius 6.0 at 30/150/270° (POIs 3-5, rate 0.2). Its `_ord` groups keep the old 10×10 arena and single radius-3.5 ring |
  | `rover_6poi_c8-4-4-8-4-4` | 16 | 20×20, spawn `[8,12]²` | 4.0 | (10,12) 8, (15,17) 4, (5,17) 4, (10,8) 8, (15,3) 4, (5,3) 4 |
  | `rover_4a_3poi_c3_implicit012` | 4 | 15×15, spawn `[3.42,3.92]×[4.35,4.85]` | global | (1,1) 3, (7.75,4) 3, (13,13) 3 |

  **`rover_4a_3poi_c3_implicit012`** (2026-11-03): a visiting order set by
  layout and values, with no `order` key. Only the depletion order 0 → 1 → 2
  (the corner behind the spawn, then the POI nearest the spawn, then the far
  corner) collects the maximum 6.0 within 100 steps. Heading for the nearest
  POI first is the trap.
  - Why: coupling 3 is more than half of the 4 rovers, so only one POI pays per
    step. The paying steps, `Σ value / rate` = 12 + 24 + 24 = 60 (values 1.2,
    2.4, 2.4 at rate 0.1), are the same in every order; only travel differs,
    and 40 steps are left for it. With one team and static POIs the values can
    only set this budget; the order itself is a shortest-path question. The
    nearest POI can come second but never uniquely last (starting there and
    reversing the path is never longer).
  - Checked over 1000 spawn seeds: the scripted route 0-1-2 (in
    `ROUTE_PLANS` until the group's yaml was deleted; removed 2026-11-06) collects
    6.0 on every seed, in 93-98 steps, with 33-38 non-paying steps. A lower
    bound for any policy (heading-limited entry, then straight-line travel
    between disc edges, over every walk that uses the POIs up in that order)
    puts every other order at ≥ 44 non-paying steps. The scripted routes of the
    wrong orders collect 61-89% of the maximum (nearest-first 88.7%). The
    total paying steps must stay within 57-62 for the order to stay unique.
    The check script is not in the repository.
  - The same shape in 10×10 leaves wrong orders 77-92% of the maximum and
    0-3 spare steps; in 20×20, 59-78% but a much harder first coupling.

  `rover_2poi_c8_diffrew` (2026-10-30) is `rover_2poi_c8` with
  `reward.mode: difference_rewards`, its own results path. Smoke-verified
  under `rmappo_jax` (2 updates, CPU): critic head `(64, 16)`, reload through
  `evaluate=true`.

  `load_env_config` (`environments/config.py`, shared with SMAX) composes
  `conf/config.yaml` with `env=<variant>`, the same path as `train.py`. `make_rover_env` raises on
  unknown `env:` keys, unknown `dynamics` keys, unknown component types and
  unknown POI entry keys. `StaticPOIs` raises on a POI outside the arena or
  `coupling < 1`, and warns when `coupling > n_agents`.
- **Rollouts** (`rollout.py`):
  - `rollout(env, policy_fn, key, params=None, n_steps=None)` is a `lax.scan`
    over `max_steps` (or `n_steps`). The state is frozen after the episode ends
    and later rewards are 0. Returns a `Trajectory` (positions, headings,
    `poi_remaining`, actions, rewards, `done`, `episode_return`; `rewards` is
    the team reward `info["task_reward"]`, not `step`'s per-rover reward) and
    vmaps over
    keys or over policy parameters (evolutionary fitness).
    `policy_fn(params, key, obs, state)`.
  - `rollout_reset(env, key)` returns the initial state `rollout` starts from,
    so a planner can read it and pass its plan as `params`.
  - `rollout_view_policy(env, policy, key)`: a host loop (not jittable) for a
    runner's stateful view policy; used by `view()`. It calls
    `policy(obs, state=state)`. A policy whose `last_poi_mask` is set after
    the call (the POI manager's) has its masks stacked into
    `Trajectory.poi_masks` `(T, P)`. The field is `None` otherwise, and
    always `None` from `rollout`.
    - It records every env state in `Trajectory.states` (a `RoverEnvState`
      with a leading `T+1` axis; `None` from `rollout`), and reads positions,
      headings and budgets from them. The critic value maps rebuild the
      critic's input from these states.
    - Since 2026-11-20 it keeps one jitted `reset` / `step` per env (a weak
      dictionary) and stacks on the host. A fresh `jax.jit(env.step)` per call
      re-traced, and `jnp.stack` of a hundred device arrays dispatched each.
      Together that was about 0.2 s per episode; now 0.01-0.02 s.
- **Demonstration policies** (`policies.py`, the scripted ones read the
  privileged state):
  - `random_policy`;
  - `make_scripted_coalition_policy(env)`: rovers fill available (undepleted
    and unlocked) POIs in index order, `coupling` rovers each, and retarget
    when a POI is used up;
  - `make_route_policy(env)` (2026-10-30): `params` is an `(A, K)` array of
    per-rover POI routes; a rover's target is the first POI on its route with
    budget left. It drives radially to the nearest point at 0.9 × radius
    (`PARK_DEPTH`), then slides to the point at that depth facing its next POI
    and turns in place toward it. It never leaves a radius whose POI still has
    budget.
  - `plan_routes(env, state, teams)` assigns rovers to the routes of a team plan
    (`ROUTE_PLANS[group]`: `(route, n_rovers)` pairs), minimizing the latest
    entry into a first POI, then the distance to the parking point. Entry times
    come from `entry_steps`, which simulates the controller, so they are exact.
    The assignment runs on the host (scipy). `planned_rollouts(env, keys,
    teams)` plans and runs a batch of seeds.
  - The scripted policies share the steering helper `_steer`.

  Measured (8 seeds): the scripted coalition collects 2.0/2 in 26–29 steps on
  the default, 6.0/6 in 89–92 on the ring (the single-ring layout at rate 0.05), and 3.75–4.0/4 on `c1234`, where the
  coupling-4 POI is often still paying at step 100. Random rovers collect 0 on
  the coupling-2 and coupling-3 layouts.
- **Route plans for every group (`ROUTE_PLANS`, 2026-11-04).** One
  hand-written team plan per rover env group, each the best of the candidates
  tried (whole-team sequences, splits, visiting orders; 64 seeds each), not
  proven optimal. The comments in `policies.py` give each plan's reasoning.
  Every group `<name>_hidden` with a `conf/env` file reuses `<name>`'s plan
  (the dictionary is filled from `list_variants()` at import): an
  `_ord_hidden` group its `_ord` group's, a plain `_hidden` group
  (`enforce_order: false`) its unordered group's, since its order locks
  nothing. The scripted rovers read the true state, so hiding changes nothing
  for them; each `_hidden` group scores exactly its parent's numbers. A
  `<name>_gs` group (global state published) likewise reuses `<name>`'s plan;
  `policies.plan_parent` strips `_gs`, then `_hidden`, for the plans and the
  tests' return floors. A rover
  whose target is locked parks there and waits. Tests check that every
  `conf/env/rover_*.yaml` has a plan (all 89 on 2026-11-11), that every plan
  names a current group, and run every plan, so a new, renamed or deleted
  group must bring its plan along.
  - **More-rover groups (2026-12-01).** `policies.MORE_ROVER_FAMILIES` maps
    each source family to its source's rover count, and
    `policies.MORE_ROVER_NAMES` maps a source family to the family name of
    its larger teams where the two differ (`3poi_c2_implicit` →
    `3poi_c2_implicit012`). Every `_gs` / `_hidden_gs` group with the larger
    team gets `(source route, n)`: the whole team on the source's route
    together.
    - These plans are keyed by the groups themselves, because their plan
      parent (e.g. `rover_3a_4poi_c1_implicit_20x20`) has no conf file.
    - The grid return floor (15.0) is keyed by that parent name too.
    - Over 1000 seeds (`scripted_steps`, `_gs` groups):
      - every implicit group uses every POI up on every seed, by step 93-96
        (3 POIs), 135-138 (20×20) or 198-201 (26×26), no later than its
        source;
      - the grid groups return 15.50-16.75 (mean 16.16-16.40) of 48, the
        1-rover route's.
    - Split teams were not searched. On the grid they would collect more,
      so these plans' returns are not the maximum there.
  - The plans added on 2026-11-06 (the `rover_3a_3poi_c3_implicit` family,
    `rover_2a_3poi_c2_implicit_ord`, `rover_6a_3poi_c3_implicit_ord`) and the
    rewritten `rover_6a_6poi_c3_ord` came from an exhaustive search: the
    whole team on one route and every two-team split into halves, each route
    an ordered set of the POIs that can be used up followed by at most one
    that cannot (the route policy never moves past it), 16 seeds per plan.
    The search script is not in the repository.
  - The `rover_1a_3poi_c1_implicit` family (2026-11-06) was not searched: it
    reuses the `rover_3a_3poi_c3_implicit` route for a single rover, for the
    reasons in the bullet on that group below.
  ```
  uv run python -m environments.rover.scripted_steps [--variants <group> ...] [--n-seeds 1000] [--figures 2]
  bash scripts/visualize_rover_routes.sh [any of the flags above]
  ```
  Without `--variants` (alias `--variant`) it runs every group in
  `ROUTE_PLANS`, printing each plan's return and steps to solve over the
  seeds. `--figures N` writes
  `plotting/rover/trajectories/<group>_routed_seed<k>.png` for seeds
  0..N-1. `scripts/visualize_rover_routes.sh` (added 2026-11-04) runs it from
  any directory with `--figures 3 --n-seeds 3` (all 29 groups in about 45 s,
  measured 2026-11-06); its arguments override those. Measured over seeds 0–999 (steps = the step the last POI
  is used up; every plan below collects the maximum on every seed except
  the rows marked "never solved", which give the return instead; a
  `(_hidden)` in a group's name stands for the `_hidden` twin with the same
  plan and numbers):

  | group | plan (`rovers × route`) | steps to solve, median (range) |
  |---|---|---|
  | `rover_4a_2poi_c2` | 2 × 0, 2 × 1 | 17 (15–19) |
  | `rover_4a_2poi_c2_ord` (`_hidden`) | 2 × 0, 2 × 1 (second pair waits) | 27 (24–29) |
  | `rover_4a_2poi_c2_implicit` | 2 × 0, 2 × 1 | 68 (64–70) |
  | `rover_16a_2poi_c8` | 8 × 0, 8 × 1 | 17 (16–18) |
  | `rover_16a_2poi_c8_ord` (`_hidden`) | 8 × 0, 8 × 1 (second eight wait) | 27 (25–28) |
  | `rover_2a_3poi_c2_implicit` (`_hidden`) | 2 × 0→1→2 | 95 (93–98) |
  | `rover_2a_3poi_c2_implicit_ord` (`_hidden`) | 2 × 0→1→2 (its order is this route) | 95 (93–98) |
  | `rover_1a_3poi_c1_implicit012` (`_hidden`) | 1 × 0→1→2 | 94 (93–96) |
  | `rover_1a_3poi_c1_implicit012_ord` (`_hidden`) | 1 × 0→1→2 (its order is this route) | 94 (93–96) |
  | `rover_3a_3poi_c3_implicit` (`_hidden`) | 3 × 2→1(→0) | never solved: return 6.16 (6.08–6.24) of 10 |
  | `rover_3a_3poi_c3_implicit_ord` (`_hidden`) | 3 × 2→1(→0) (its order is this route) | never solved: return 6.16 (6.08–6.24) of 10 |
  | `rover_1a_3poi_c1_implicit` (`_hidden`) | 1 × 2→1(→0) | never solved: return 6.21 (6.13–6.28) of 10 |
  | `rover_1a_3poi_c1_implicit_ord` (`_hidden`) | 1 × 2→1(→0) (its order is this route) | never solved: return 6.20 (6.08–6.28) of 10 |
  | `rover_1a_4poi_c1_implicit` (`_hidden`) | 1 × 1→0→2→3 | 97 (96–100) |
  | `rover_1a_4poi_c1_implicit_ord` (`_hidden`) | 1 × 1→0→2→3 (its order is this route) | 97 (96–100) |
  | `rover_1a_4poi_c1_implicit_20x20` (`_hidden`) | 1 × 0→1→2→3 | 136 (135–138) |
  | `rover_1a_4poi_c1_implicit_20x20_ord` (`_hidden`) | 1 × 0→1→2→3 (its order is this route) | 136 (135–138) |
  | `rover_1a_6poi_c1_implicit_26x26` (`_hidden`) | 1 × 0→1→2→3→4→5 | 199 (198–201) |
  | `rover_1a_6poi_c1_implicit_26x26_ord` (`_hidden`) | 1 × 0→1→2→3→4→5 (its order is this route) | 199 (198–201) |
  | `rover_<n>a_4poi_c<n>_implicit_20x20` for n = 2, 4, 6 (each with `_ord`, `_hidden`, `_ord_hidden`) | n × 0→1→2→3 | 137 / 138 / 139 (135–142) |
  | `rover_<n>a_6poi_c<n>_implicit_26x26` for n = 2, 4, 6 (each with `_ord`, `_hidden`, `_ord_hidden`) | n × 0→1→2→3→4→5 | 200 / 201 / 202 (198–205) |
  | `rover_4a_4poi_c1234` (`_hidden`) | 2 × 3→2→1, 1 × 3→2, 1 × 3→0 | 60 (56–64) |
  | `rover_4a_4poi_c1234_ord` (`_hidden`) | 1 × 0→3, 2 × 1→2→3, 1 × 2→3 | 67 (65–71) |
  | `rover_6a_6poi_c3` (two rings, 2026-11-05) (`_hidden`) | 3 × 2(→0), 3 × 3→4→5→1 | never solved: return 4.38 (4.31–4.44) of 6 |
  | `rover_6a_6poi_c3_ord` (`_hidden`) (2026-11-06) | 3 × 3→5(→2), 3 × 4→0(→1) | never solved: return 3.62 (3.59–3.66) of 6 |
  | `rover_<n>a_16poi_c<n>_grid` for n = 1, 2, 4, 6 (each with `_ord`, `_hidden`, `_ord_hidden`; measured 2026-11-12) | n × 10→5→2→7→15→13→8→0→… (value-5 POIs first) | never solved: mean return 16.15 / 16.00 / 15.87 / 15.81 of 48 |
  | `rover_16a_6poi_c844844` | 4 × 0→2, 4 × 0→1, 4 × 3→5, 4 × 3→4 | 34 (32–37) |
  | `rover_16a_6poi_c844844_ord` (`_hidden`) | same | 44 (42–47) |
  | `rover_6a_3poi_c3_implicit` | 3 × 2→0, 3 × 1 | never solved: return 7.89 (7.79–7.98) of 10 |
  | `rover_6a_3poi_c3_implicit_ord` (`_hidden`) | 3 × 2→0, 3 × 1 (second team waits at POI 1) | never solved: return 6.44 (6.36–6.52) of 10 |
  | `rover_<n>a_5poi_c2_30x30` for n = 2, 4, 6, 8, 10, 12 (2026-12-11) | n × 4→0→1→2→3 | 172 / 171 / 170 / 170 / 170 / 170 (170–175) |
  | `rover_<n>a_5poi_c2_30x30_ord` for n = 2, 4, 6, 8, 10, 12 (2026-12-11) | n × 0→1→2→3→4 (its order is this route) | 194 / 191 / 190 / 190 / 190 / 189 (188–200) |

  A POI in parentheses is never reached (the POI before it is never used up)
  and is on the route only because `plan_routes` needs every POI on some
  route.

  - Against the alternatives tried (64 seeds): the whole team working POIs
    one after another takes 40 steps on the two-POI groups (vs 17 and 27),
    77 on `c1234` and `c1234_ord`, and 80 on the old single-ring layout of
    `rover_6a_6poi_c3` and its `_ord`.
    On `rover_4a_2poi_c2_implicit` it never finishes (8.0 of 9). On the
    `_implicit` 3-POI groups every other visiting order collects 61-89%.
  - **`rover_6a_6poi_c3`, two rings (2026-11-05).** Each inner POI pays 0.01
    per step and needs 100 coupled steps, as many as the episode has, so it is
    never used up and no plan reaches 6. The episode always runs to the step
    limit. Each outer POI pays 1.0 in 5 coupled steps, but lies 6 from the
    centre and 10.4 from the next outer POI.
    - The plan: one team parks on the lower-right inner POI 2 for the whole
      episode (about 0.95). The other uses up the right, left and bottom outer
      POIs (median steps 15, 37 and 58), then parks on the lower-left inner
      POI 1 (about 0.40). Crossing the top and the lower-left inner discs on
      the way pays a few hundredths more. The route policy moves on only when
      a POI is used up, so the `→0` after POI 2 is never reached; it is there
      because `plan_routes` needs every POI on some route.
    - All 1800 plans for two teams of 3 (every split and visiting order) were
      run on 16 seeds; the best tie at about 4.39 (this plan, its rotations
      and its mirror images). Over 1000 seeds: splitting the outer POIs
      between the teams (3 → 2, 4 → 5 → 1) scores 4.36, and the whole team of
      6 sweeping the outer ring 3.44.
    - The trade-off the layout sets: an inner POI's disc starts 0.2-0.5
      units from the spawn box but pays 0.01 per step; an outer one's starts
      5 from the centre (about 10 steps of driving at 0.5 per step) and pays
      0.2 per step.
    - Before (same day): a 10×10 arena, inner rate 0.05 and outer radius 4.0,
      solved by `3 × 0→3→2, 3 × 5→1→4` in a median of 54 steps.
  - **`rover_6a_6poi_c3_ord`, two rings (2026-11-06).** The order is outer
    first (POIs 3, 4, 5 = orders 0-2), then inner (0, 1, 2 = orders 3-5).
    Inner POI 0 is never used up, so POIs 1 and 2 never unlock and the
    maximum is 3 plus POI 0's 0.01 per step. On seed 0: one team uses up
    POI 3 at step 16; the other, waiting at POI 4, uses it up at step 21,
    then parks on POI 0; the first team drives from POI 3 to POI 5 and uses
    it up at step 38, after which POI 0 pays to the end. Best of 1944
    plans (whole team and two-team splits, 16 seeds).
  - `rover_6a_3poi_c3_implicit` cannot be solved as configured: its POIs need
    100, 150 and 60 coupled steps (value / rate), and two teams of 3 supply
    at most 200 in 100 steps. The index-order scripted policy collects 2.71
    (seed 0). Under `_ord` (POI 2, then 1, then 0) the same plan is best
    (18 plans searched): the second team waits at POI 1 until POI 2 is used
    up, and POI 0 never unlocks, since POI 1 is never used up.
  - `rover_3a_3poi_c3_implicit` (one team of 3): POIs 0 and 1 need 100 and
    150 coupled steps, so the team stays on whichever comes second. POI 2
    (6.0 in 60 steps) then POI 1 (0.02 per step) gives 6.16; POI 2 then POI 0
    gives 6.11.
  - **`rover_1a_3poi_c1_implicit` (2026-11-06)**, the one-rover version of
    `rover_3a_3poi_c3_implicit`: it inherits that group (arena, spawn) and
    restates its three POIs with coupling 1, so the visiting order stays and
    the coordination goes. Same route, 2→1. It scores a little more than the
    team of 3 (6.21 against 6.16) because a lone rover never waits for
    teammates to enter a disc, and crossing POI 0's large disc on the way pays
    a few hundredths. That crossing is why `_ord` (6.20), where POI 0 is
    locked, scores slightly less than the unordered group. Its `_ord`,
    `_ord_hidden` and `_hidden` groups mirror the 3-rover family's. With one
    rover the agent block of the observation is all zeros (its normalizer
    `n_agents − 1 = 0` is treated as 1), and the critic input is 16 wide.
    Smoke-trained (2 updates, CPU) under `rmappo` and `mappo_mlp`.
  - **`rover_1a_3poi_c1_implicit012` (2026-11-06)**, the one-rover version of
    `rover_2a_3poi_c2_implicit`: it inherits that group (15×15 arena, spawn
    `[3.42, 3.92] × [4.35, 4.85]`, radius 1, rate 0.1) and restates its three
    POIs with coupling 1. `012` names its order and keeps it apart from
    `rover_1a_3poi_c1_implicit`, the one-rover version of a different layout.
    One rover works one POI at a time, as the 2-rover team did, so the order
    stays unique.
    - Checked over 1000 seeds with the bound described under
      `rover_1a_4poi_c1_implicit` below: 60 paying steps leave 40 for travel.
      0→1→2 needs 32-35 (scripted, solved at step 93-96). Every other order
      needs at least 41, nearest-first (1→0→2) included; the rest need 47 or
      more.
    - The scripted rover finishes 1 to 2 steps sooner than the pair, since it
      never waits for a teammate.
    - Its `_ord` (orders 0, 1, 2), `_ord_hidden` and `_hidden` groups mirror
      the 2-rover family's. Under `_ord` the lock never delays the route.
  - **`rover_1a_4poi_c1_implicit` (2026-11-06)**: one rover, four POIs of
    coupling 1 in a 15×15 arena, at (9, 1.5), (6, 4.5), (12, 7.5) and
    (3, 12), radius 1, rate 0.1, values 1.2, 0.9, 1.8, 2.4 (12, 9, 18, 24
    paying steps; maximum 6.3). Spawn box `[2.95, 3.45] × [1.95, 2.45]`.
    Only the order 1→0→2→3 uses every POI up within 100 steps.
    - Why: one rover pays one POI at a time, so the 63 paying steps are the
      same in every order and 37 are left for travel. With one rover the
      values set only this budget; the order is the shortest tour, here also
      the nearest-first one, so the layout has no trap.
    - Checked over 1000 seeds: the route 1→0→2→3 solves every seed, with
      33-37 non-paying steps (at step 96-100). A lower bound puts every other
      order at ≥ 38 for any policy. The bound counts straight-line travel
      between disc edges, with the entering step counted as paying, a
      heading-limited start, and return trips through discs already visited
      allowed. The script is not in the repository.
    - The margin is thin: on its worst seeds the right order finishes on
      step 100. With 64 paying steps it misses on 14 seeds; with 62 the bound
      no longer excludes a second order on 457.
    - The positions were given; value and rate were designed for them, and
      the spawn box shrunk from `[1.5, 4.5] × [0, 3]`. In that 3×3 box the
      best order's travel varied by more than its lead over the second, and
      no budget gave a unique order on more than 575 of 1000 seeds. Even a
      0.5×0.5 box leaves at most 2 steps between the best and the next order
      anywhere in the arena, because the random starting heading alone costs
      up to 3 steps.
    - Its yaml had `n_agents: 2`, apparently carried over from
      `rover_2a_3poi_c2_implicit`; set to 1 on 2026-11-06, as its name says.
    - Its `_ord` (orders 1, 0, 2, 3 for POIs 0-3, i.e. the route 1→0→2→3),
      `_ord_hidden` and `_hidden` groups were added later the same day.
      `_hidden` first inherited `_ord` instead of `_ord_hidden`, so it hid
      nothing and was the unordered task, the mistake recorded above for
      `rover_6a_3poi_c3_implicit_ord_hidden`. A name-against-config check of
      the 12 `rover_1a_*` groups found only this (2026-11-09). Fixed in
      commit `4166940` (2026-11-09): it now inherits `_ord_hidden`, and
      composed, all four POIs have `enforce_order: false` and
      `hide_until_unlocked: true`, with only POI 1 (order 0) visible at
      reset. Its 40 runs on disk (4 model groups × 10 trials) trained the
      fixed, hidden task. Their file times show only when they were copied
      (all 15:37 that day), but in every run `reward_base` differs from
      `reward` (max gap 1.4-5.9). Without hiding, the two would be
      identical: the order locks nothing there, so removing it changes no
      observation or reward. `_ord` (and so `_ord_hidden`) got its
      `ROUTE_PLANS` entry the same day.
  - **`rover_1a_4poi_c1_implicit_20x20` and `rover_1a_6poi_c1_implicit_26x26`
    (2026-11-11)**, each with `_ord`, `_ord_hidden` and `_hidden` groups that
    mirror `rover_1a_3poi_c1_implicit012`'s.
    - Purpose: larger versions of that group that keep what makes hiding
      necessary there (see "Why hiding helps `rover_1a_3poi_c1_implicit012`").
    - Kept from it: the spawn box, POI 0 at (1, 1) and POI 1 at (7.75, 4),
      so the start and its trap are the same. Also one rover, coupling 1,
      radius 1, rate 0.1, global sensing and used-up POIs still sensed.
    - After POI 1 come long legs to far POIs.
    - **4 POIs, 20×20, `max_steps` 143.**
      - POI 2 at (18.5, 9), POI 3 at (16.5, 19); values 1.2 / 2.4 / 2.4 / 2.4
        (8.4).
      - Only 0→1→2→3 fits: it needs 51-54 of the 59 travel steps (scripted,
        1000 seeds, solved at step 135-138), every other order ≥ 62
        (bound).
    - **6 POIs, 26×26, `max_steps` 206.**
      - POIs 2-5 at (19.5, 7.5), (24.5, 18.5), (13.5, 23.5) and (1.5, 23.5),
        a counterclockwise sweep around the far side of the arena; values
        1.2 / 2.4 / 1.2 / 1.2 / 1.8 / 2.4 (10.2).
      - Only 0→1→2→3→4→5 fits: 96-99 of 104 travel steps (solved at
        198-201), every other order ≥ 109.
    - Chance discovery of each late POI (random actions, 1024 episodes; from
      the POI before it / from the spawn):
      - 4 POIs: POI 2 2.6% / 1.7%, POI 3 1.1% / 0.6%.
      - 6 POIs: 5.1% / 3.4%, 4.7% / 0.3%, 3.0% / 0.9%, 0.3% / 3.1%.
    - Seen from each POI, the next one lies ≥ 100° (4 POIs) or ≥ 60°
      (6 POIs) from every earlier POI, so a revealed POI never shares a 45°
      sensor sector with a used-up one.
    - Why 26×26 for 6 POIs (the author's choice, 2026-11-11, over the 20×20
      first asked for): in 20×20 the four late legs could only be ~9 units
      long. Chance discovery from the previous POI was then 9.6%, 9.6%, 7.5%
      and 2.2%, the level of `implicit012`'s easy leg. Even in 26×26 the
      earlier late legs stay above its hard leg (0.8%), because more of the
      episode is left after them.
    - The order bound: straight-line travel between disc edges at full speed,
      the entering step counted as paying, up to two revisits, heading
      ignored (weaker than the 15×15 groups' bound, and still enough). The
      design scripts are not in the repository.
    - Smoke-trained 2026-11-11 (`rmappo_jax`, `rmappo` and `mappo_mlp`, 2
      updates, CPU, both `_ord_hidden` groups): trains, evaluates and logs
      `reward_base`. No training result yet.
    - **2-, 4- and 6-rover versions (2026-11-11)**: `rover_<n>a_4poi_c<n>_implicit_20x20`
      and `rover_<n>a_6poi_c<n>_implicit_26x26` for n = 2, 4, 6, each with
      `_ord`, `_ord_hidden` and `_hidden` (24 groups).
      - Each inherits its 1-rover group and changes only `n_agents` and every
        coupling. The coupling equals the team size (the author's choice): the
        whole team must be inside a POI for it to pay, so one POI pays at a
        time, and the order, the trap and the late legs stay the 1-rover
        group's. `max_steps` is unchanged (143, 206).
      - The yaml files were generated from the 1-rover groups' composed
        configs (the script is not in the repository). One `ROUTE_PLANS`
        comprehension covers n = 1, 2, 4, 6: the whole team on the index-order
        route.
      - Scripted team, 1000 seeds: every seed solved. Finished at step
        135-140 (2 and 4 rovers) and 136-142 (6) of 143; 198-203 and 199-205
        of 206. Spare steps shrink from the lone rover's 5-8 to 3-8 and 1-7.
      - Every other order still does not fit: with coupling = team size each
        rover makes the whole trip itself, so the 1-rover bound holds for
        each of them.
      - Discovery (2048 episodes of random actions; POI 0 / POI 1 coupling
        met):
        - 2 rovers: 1.5% / 0.6% (20×20) and 1.9% / 0.7% (26×26);
        - 4 and 6 rovers: never.
        - For comparison: `rover_2a_3poi_c2_implicit` 1.2% / 0.5%, and its
          teams learned POI 1 in every trial. `rover_3a_3poi_c3_implicit`'s
          POI 2: 0%; its `_ord` scored 0 in all 40 trials, but its `_hidden`
          reached 4.3-4.9, because one visible POI gathers the team.
        - Expected: the unhidden 4- and 6-rover groups score near 0, and
          hiding matters there for gathering the team, not only as the
          departure cue.
      - Slack risk: on `implicit012`'s layout the learned 2-rover team emptied
        POI 1 about 10 steps later than the lone rover (step 64-67 against
        55-58), which used up the slack hiding needs. The spare steps above
        are scripted; larger teams likely lose more.
  - **`rover_<n>a_5poi_c2_30x30` and `_ord` (2026-12-11)**: a plus layout,
    for n = 2, 4, 6, 8, 10, 12 (12 groups).
    - 5 POIs of coupling 2, 30×30 arena, global sensing, used-up POIs still
      sensed, nothing hidden, `max_steps` 256, radius 1.
    - POIs 0-3 lie 12 units from the centre and 3 from the wall: top
      (15, 27), right (27, 15), bottom (15, 3), left (3, 15). Each has value
      1.0 at rate 0.1 (10 paying steps).
    - POI 4 is the centre (15, 15): value 4.0 at rate 0.2 (20 paying steps),
      half of the maximum return, 8.0.
    - The team spawns in `[13, 17]²`, around POI 4.
    - `rover_2a_5poi_c2_30x30` has no order. Its `_ord` (inheriting it) sets
      orders 0-4 by index with `enforce_order: true`: clockwise as the
      figures draw the arena (y up), ending at the centre. The POI nearest
      the start, worth half the return, therefore pays last. The layout is
      symmetric, so only the `order` key sets the order.
    - **Larger teams.** `rover_<n>a_...` for n ≥ 4 inherits the 2-rover
      group with the same suffix and sets only `n_agents` (checked: each
      composes to its source plus `n_agents`).
      - Every coupling stays 2 (the author's choice, over coupling = team
        size). Random rovers meet a coupling of 2 easily, while the 20×20
        layouts showed that a coupling of 4 or 6 is never met by chance.
      - Unordered, the team can split into n/2 pairs and work up to
        min(n/2, 5) POIs at once. Under `_ord`, one POI pays at a time, so
        the extra pairs can only wait at later POIs.
    - **Plans** (`ROUTE_PLANS`, one comprehension): the whole team on one
      route.
      - Unordered: the centre first, then the ring clockwise (4→0→1→2→3).
        Best of three whole-team routes over 1000 seeds: with 2 rovers it
        finishes at step 170-175, against 188-200 for the centre last and
        193-203 for 0→4→2→1→3.
      - `_ord`: its order, 0→1→2→3→4.
      - Split plans were not searched. With more rovers they would finish
        much sooner unordered (5 pairs can work every POI at once).
    - **Untrained policies collect the centre in the unordered groups.**
      The spawn box overlaps POI 4's disc, so with many rovers two of them
      often stand in it from the start. Two `rmappo` updates on
      `rover_12a_5poi_c2_30x30` already evaluate at 3.78 of 8.0. Under
      `_ord` the centre is locked until last: 0.03 there, and 3.11 with
      the order removed (`reward_base`).
    - Smoke-trained 2026-12-11 (`rmappo`, 2 updates, CPU): `rover_2a_*_ord`
      and both 12-rover groups. No training result.
  - **`rover_16a_6poi_c844844`, the timing.** Couplings sum to 32 = 2 × 16
    rovers, so two waves: 8 rovers on each coupling-8 POI, (10,12) and
    (10,8), about 2 units from the spawn box; then 4 rovers per corner, each
    leaving from the nearer centre POI. The centre POIs are used up exactly 9
    steps after the last centre-team rover gets inside (3–7). The corners
    follow 20 steps later (an 11-step leg, disk gap 5.07 units at 0.5 per
    step, then 10 coupled steps) on 87% of seeds, 21–22 on the rest, when a
    late rover is still turning toward its corner as its centre POI runs out.
    Under `_ord` the left corners (order 2) wait for the right ones: +10.
  - Measured 2026-10-30 under the old rate 0.05 (20 coupled steps per POI),
    as `rover_6poi_c8-4-4-8-4-4`: 52–56 steps, always last centre entry + 49;
    the plan met a two-wave lower bound (49 + the best 8/8 split's latest
    entry, turning included) on 736 of 1000 seeds and was 1 step above on the
    rest. The bound's script is not in the repository and was not re-run at
    rate 0.1.
- **Figures** (`visualize.py`, matplotlib, dataviz reference palette):
  `uv run python -m environments.rover.visualize [--variants ...] [--seeds 0 1]
  [--policies random scripted] [--no-trajectories]` writes the files below.
  `bash scripts/visualize_rover_arenas.sh` (added 2026-11-04) is a thin
  wrapper that runs it from any directory with `--no-trajectories` for every
  group. `TRAJECTORIES=1` adds the trajectory figures; any further arguments
  are passed through. The Python script writes
  - `plotting/rover/arenas/<variant>.png` for every `conf/env/rover_*.yaml`:
    the arena, each POI's radius disc with a `+` at its centre and one label
    above it, and one rover's sensing radius at the spawn-region centre
    (`draw_sensing_radius`; with global sensing only a centre dot and a "senses
    the whole arena" label). This is also `view()`'s `arena.png`;
  - `plotting/rover/trajectories/<variant>_<policy>_seed<k>.png`: rover paths
    (start dot, arrow at the final heading), used-up POIs hollow with their
    label greyed, payout steps (a "used" mark at the step each POI ran out),
    cumulative team reward.

  **POI label (`visualize.poi_label`, since 2026-11-30)**: the only text on a
  POI in `draw_arena`, `P<index>-V<value>-C<coupling>-R<rate>`, plus
  `-O<order>` when the layout has more than one order, e.g.
  `P0-V5.0-C4-R0.25-O1`. P is the index (the author's choice over the order,
  which is 0 on every POI of an unordered layout), so it matches the payout
  rows, the value maps' `P<k>` and the route plans. An integer value or rate
  keeps one decimal. It sits on a light box so paths do not hide it. It
  replaced the coupling written inside the disc, the `P<k> · c= · order`
  label and the value / rate (or "used at t=") line below the disc. The
  value maps' compact panels keep their short `P<k>`, and the payout rows
  keep `P<k> (c=<coupling>, order <n>)`. On the 16-POI grids the labels of
  P5 and P6 overlap the "senses the whole arena" note.

  Rover colours follow the categorical order; above 8 rovers all paths share
  one neutral colour. POIs are neutral ink.
  - `plot_poi_masks(env, traj)` (2026-11-19, not from the CLI): the POI
    manager's figure, written only by `view()` (see the manager section).
  - Its colours come from `SEQUENTIAL_BLUE`, the reference palette's
    sequential blue ramp (steps 100-700).
  - `plot_value_slices` and `plot_value_visitation` (2026-11-20, not from the
    CLI): the critic value maps, written only by `view()` (see JAX MAPPO).
    - Values and returns use `SEQUENTIAL_BLUE`.
    - The error V − G uses `DIVERGING`: the palette's blue ↔ red pair around
      its grey midpoint, symmetric about 0.
    - Visits use `SEQUENTIAL_ORANGE`: a second sequential context takes the
      next categorical hue.
    - Heatmaps go under `draw_arena(..., compact=True)`: outlined discs, a
      used-up one dashed, only `P<k>` labels.
    - Figure heights follow the arena's aspect (`_panel_width`, `_aspect`), so
      no band is left empty above the panels.
  - `plot_trajectory`'s payout panel and its rows share `_poi_rows`,
    `_mark_used`, `_depleted_at` and `_episode_length`. `plot_trajectory`
    renders pixel for pixel as before the refactor (checked on three
    layouts).
- `environments/rover/mpe_jax/mpe_introduction.py` is a standalone JaxMARL MPE
  (multi-agent particle environment) demo with random actions; it is not part
  of the rover domain and nothing imports it. Besides the SMAX domain, it is
  the only user of the `jaxmarl` package.
- **Checks:** `uv run pytest algorithms/tests/test_rover_env.py -q` (211 tests
  with the 56 `_gs` groups and the 2 mask-figure tests, CPU; on 2026-11-16, 22
  fail on stale variant names (19 `rover_2poi_c2`, 3 `rover_4poi_c1234`), see
  Loose ends; every route-plan test passes, the 56 `_gs` ones included. One
  fewer since 2026-11-30: `test_figures_label_each_poi_order_only_in_an_ordered_layout`
  now uses `rover_4a_2poi_c2` and passes. It fails again on 2026-12-01:
  the uncommitted `visualize.poi_label` breaks the line before the rate
  (`P0-V1.0-C2\nR0.1`), which the test does not expect. The 48 more-rover
  groups added that day pass every test that runs them. Also on 2026-12-01
  the tests on old names were moved to `rover_4a_2poi_c2` and
  `rover_4a_4poi_c1234` and pass. The whole of `algorithms/tests` then gave
  361 passed and 3 failed in 7.7 min: this label test and the two
  `test_reward_base.py` cases below. On 2026-12-04, with the
  `actor_sees_global_state` tests, 377 passed and the same 3 failed, in 8.4
  min. On 2026-12-07, after the two mask keys and the unmasked manager
  reward, 385 passed and the same 3 failed, in 8.5 min; later that day,
  with the per-update manager's 19 tests, 404 passed and the same 3 failed,
  in 9.0 min. On 2026-12-08, with the SMAX tests and `eval_fn` returning a
  dict, 435 passed and the same 3 failed, in 10.2 min; the SMAX state-types
  test added after that run passes, so 436 now pass. On 2026-12-10, with the
  SMAX manager's tests, 445 passed and the same 3 failed, in 9.9 min).
  `algorithms/tests/test_reward_base.py` (12 tests, CPU; since commit
  `c065da8` (2026-11-17) the two `_hidden` cases of
  `test_the_base_config_builds_the_unordered_group` fail. The base env keeps
  `hide_when_used_up: true`, as designed, and the unordered group it is
  compared with has `false`. Found 2026-11-19, not fixed): the base
  config is `None` for one-order layouts; for `rover_4a_2poi_c2_ord`,
  `_ord_hidden` and `rover_4a_4poi_c1234_hidden` it builds, without warnings,
  an env whose reset equals the unordered group's; it keeps the run's own
  sensing and leaves its input unchanged; a resumed run without `reward_base`
  is NaN-padded to full length; and both stacks train end to end (3 updates)
  writing `reward_base` the length of `reward`, equal to it on
  `rover_4a_2poi_c2` and ≥ it on `rover_4a_2poi_c2_ord`.
  `enforce_order`: default off, per-entry override, non-boolean rejected
  (the ordered-reward tests set it, through `make_env(...,
  enforce_order=True)`); not
  enforced, a POI pays (difference rewards included) before its order is
  reached; not enforced and not hidden, `rover_4a_2poi_c2_ord` equals
  `rover_4a_2poi_c2` (scripted episodes, rewards, observations); not
  enforced and hidden, the observation equals the enforced one at every
  budget while the hidden POI pays; the scripted team returns to index
  order; the three warnings. Used-up POIs: sensed
  exactly like live ones by default and gone under `hide_when_used_up`; the
  flag on in every `_hidden` variant and off in every other, its per-entry override and a non-boolean value
  rejected; over a jitted episode of `rover_4a_2poi_c2_ord`, the default and
  the old rule observe the same until a POI is used up and differ after.
  Hiding: the flag's default and per-entry override; a flagged POI absent
  until it unlocks, then sensed exactly as an unflagged one; over a jitted
  episode of `rover_4a_2poi_c2_ord`, a flagged POI reads as absent while
  locked and trajectories and rewards are unchanged; a non-boolean value
  rejected; the no-effect warning. Temporal coupling: orders default to 0, `unlocked` with ties and gaps,
  a later POI paying from the step after the earlier one is used up, a locked
  POI paying no one (difference rewards included), the `G − G_{−i}` check
  repeated with orders, the scripted team working ordered POIs in order (2
  rovers; ignoring the lock scores 0), bad orders rejected, the never-unlocks
  warning, and the figures' order labels. The rest cover shapes, jit and vmap; the sector frame and ±22.5° boundaries; exact
  presence values; co-located teammates; observations in
  [0, 1] over random rollouts of every variant; turn/speed mapping, heading
  wrap, wall clip; coupling and the inclusive radius; the shared reward;
  both reward modes (`step`'s reward = `info[mode]`, team reward `G`), a
  scored rollout under `difference_rewards` (2.0, not `Σ D_i` = 4.0), a
  reward model without one reward per rover rejected, an unknown mode;
  difference rewards (hand-worked cases, and `G − G_{−i}` recomputed with each
  rover deleted over 64 random layouts of `rover_4poi_c1234`);
  depletion after exactly value/rate steps; termination needing every POI;
  truncation never firing with termination; custom components and a wrong
  `obs_dim` being rejected; variant composition (dynamics and observation type
  inherited, `sensor_radius` free); Hydra overrides; the
  bad-config errors; the scripted team; the frozen rollout; population vmap;
  determinism; the route policy on `rover_16a_6poi_c844844` (return 6.0, the
  centre POIs used up at last centre entry + 9 and the episode solved within
  + 29 to + 31 steps, no rover leaving a POI that needs it, plan validation);
  every rover env group having a `ROUTE_PLANS` entry; every `ROUTE_PLANS`
  entry (one test per group: names a current group, uses every POI up on 2
  seeds or reaches its floor, a `_hidden` group its parent's floor, never
  abandons a POI); the PNG
  writers for every variant.

## SMAX domain (`environments/smax/`, added 2026-12-08)

SMAX is JaxMARL's JAX re-implementation of the StarCraft Multi-Agent Challenge
(SMAC): two teams of StarCraft units fight in a 32 × 32 arena. We control the
allies; the enemies are SMAX's built-in heuristic (`HeuristicEnemySMAX`), which
walks toward the allies and attacks one in range. The code is a port of the old
project's `SMAXAdapter`
(`/home/magraz/morphology-learning/environments/smax/smax_env.py`), moved to
the rover's interface.

**Trains with `rmappo_jax` (wired 2026-12-08):**
```
uv run python train.py env=smax_3m model=rmappo trial_id=0      # GRU
uv run python train.py env=smax_3m model=mappo_mlp trial_id=0   # feedforward
```
Outside training:
```
from environments.smax.config import load_smax_env
env = load_smax_env("smax_3m", overrides=["env.max_steps=200"])
```
```
uv run python -m environments.smax.rollout [--variants smax_3m ...] [--n-episodes 64] [--seed 0]
```
The second line plays random legal actions on every SMAX group (7.5 s on the
CPU for the first four) and prints the widths and the table's last column
below.

- **Files.**
  - `base.py`: `SMAXEnv`.
  - `state.py`: `SMAXEnvState`.
  - `config.py`: `make_smax_env`, `load_smax_env`, `list_variants` (the
    `smax_` groups).
  - `rollout.py`: `random_legal_actions`, `random_episodes`, the demo, and
    `attack_if_possible` (a scripted policy: each ally attacks the first
    enemy it may attack, else stops; the tests' winning policy).
    The rover's `rollout.py` records POI budgets and headings, so it does not
    serve SMAX.
- **Interface: the rover's.** `reset(key) -> (obs, state)` and `step(state,
  actions) -> (obs, state, reward, terminated, truncated, info)`, no
  auto-reset.
  - obs `(n_agents, observation_dim)`; `actions` `(n_agents,)` integer action
    indices (`step` raises on another shape or a float dtype); `reward`
    `(n_agents,)`.
  - Attributes: `n_agents`, `n_enemies`, `observation_dim`, `action_dim`,
    `discrete = True`, `max_steps`, `per_agent_rewards = False`,
    `reward_mode = "shared_reward"`, `stop_action`, `map_name`, `agents`.
- **What it reconciles** (SMAX differs on each point):
  1. Dicts keyed by agent name → arrays stacked in `self.agents` order
     (`ally_0`, `ally_1`, …), the one ordering used everywhere.
  2. jaxmarl's `step` resets a finished episode at once → `step` calls
     `step_env`, which does not.
  3. One `done` → split on "a team is dead": `terminated = done & team
     dead`, `truncated = done & ~team dead`. The two never fire together,
     and their union is exactly SMAX's `done`. A battle that ends on the
     last step is terminated.
  4. SMAX's step takes a PRNG key (the heuristic enemy is random) → the key
     rides in `SMAXEnvState` and is split every step. An episode is still a
     function of its reset key and the actions.
  5. SMAX's `info` is empty → `info` holds:
     - `task_reward`: the team reward (a scalar), what evaluation scores;
     - `active`: `(n_agents,)` float, 1 for an ally alive **before** the
       step. The step's observation and action are the pre-step ones, so an
       ally that acted and died in this step still made a decision;
     - `won_episode`: 1.0 on the step every enemy dies while an ally lives.
       Both teams dying in one step is a draw (0), as SMAX's bonus rule has
       it.
- ⚠ **`max_steps` is the episode length, as in the rover; jaxmarl's is one
  step more (found 2026-12-08).**
  - SMAX's `step_env_no_decode` computes `done = is_terminal(state)` from the
    step counter before it increments it. So jaxmarl's `max_steps=N` ends an
    episode on step N + 1.
  - `SMAXEnv` passes `max_steps - 1` to jaxmarl, so `truncated` fires on step
    `max_steps`. The stacks rely on that meaning (evaluation scans
    `env.max_steps` steps). The counter is SMAX's only use of `max_steps`, and
    SMAX's own `done` still decides every episode end.
  - Consequence: our `max_steps: 100` episodes are one step shorter than
    jaxmarl's own `max_steps=100` (101 steps), the setting of JaxMARL's
    published SMAX baselines.
- **Reward:** SMAX's dense team reward, the same for every ally, dead ones
  included. It is the enemies' health removed this step (each unit's loss as
  a fraction of its full health, averaged over the enemy team), plus
  `won_battle_bonus` (1.0) on a win. A won episode therefore returns exactly
  2.0 (checked). No difference rewards: `per_agent_rewards` is false.
- **Actions** (discrete): 4 movement directions, stop (`stop_action` = 4),
  then one attack per enemy.
- **Hooks beyond the rover's interface.**
  - `avail_actions(state)`: `(n_agents, action_dim)` float, 1 = legal. An
    attack is legal only on a live enemy in range. A dead ally's only legal
    action is stop, so no row is ever all zero.
  - `global_state(state)` + `global_state_dim`, always: SMAX's world state,
    every unit's features (health, position, cooldown, type, …) in the
    arena's frame, allies and enemies alike. It is carried in the state, so
    it always pairs with the observation it came with.
  - Both stacks already read `avail_actions`, `global_state` and
    `info["active"]` when an env has them (`mappo_jax/trainer.py`,
    `rmappo_jax/trainer.py`).
  - `observe(state, target_mask=None)` and `n_targets` (= `n_enemies`,
    added 2026-12-10): the `rmappo_jax` manager's hooks, see "The manager
    on SMAX" below. `target_mask_gates_reward = False`.
  - Not provided (rover only): `step`'s mask (the reward gate) and
    `agent_global_state`. So `manager_masks_reward` and
    `actor_sees_global_state` cannot run on SMAX.
- **Config: one env group per map.** `conf/env/smax_3m.yaml` is the base.
  `smax_5m_vs_6m`, `smax_3s5z`, `smax_smacv2_5_units`, and since 2026-12-08
  (later the same day) `smax_27m_vs_30m` and `smax_6h_vs_8z`, inherit it
  (`defaults: [smax_3m, _self_]`) and set only `map_name` (checked by the
  integration test).
  - Keys (`make_smax_env` raises on any other):
    - `environment: smax`;
    - `n_envs: 32`, a runner key the env ignores (see the rover's);
    - `map_name`: it sets the number of allies and enemies, and with them
      every width. `n_agents` is therefore not a key;
    - `max_steps` (100);
    - `enemy_shoots` (true; false: the enemy moves but never attacks);
    - `attack_mode` (`closest` | `random`: the enemy's target choice);
    - `see_enemy_actions` (true, SMAX's default: the allies observe each
      unit's last move and target. The old project used false. The widths are
      the same either way);
    - `walls_cause_death` (true: a unit touching the arena edge dies);
    - `won_battle_bonus` (1.0).
  - Not supported: continuous actions (`action_type`), the zero-sum
    self-play reward, and other enemies. Plain `SMAX` makes both teams
    agents; the learned-policy enemy needs a policy object a yaml cannot
    hold.
  - SMACv2 maps (`smacv2_*`) draw unit types and spawn positions at random
    on every reset.

  | group | allies vs enemies | observation | world state | actions | random legal play |
  |---|---|---|---|---|---|
  | `smax_3m` | 3 vs 3 | 75 | 72 | 8 | 0.18, 0%, 100%, 17.8 |
  | `smax_5m_vs_6m` | 5 vs 6 | 140 | 132 | 11 | 0.13, 0%, 100%, 18.5 |
  | `smax_3s5z` | 8 vs 8 | 205 | 192 | 13 | 0.21, 0%, 98%, 55.5 |
  | `smax_smacv2_5_units` | 5 vs 5 | 127 | 120 | 10 | 0.23, 0%, 100%, 33.8 |
  | `smax_27m_vs_30m` | 27 vs 30 marines | 738 | 684 | 35 | 0.19, 0%, 100%, 24.2 |
  | `smax_6h_vs_8z` | 6 hydralisks vs 8 zealots | 179 | 168 | 13 | 0.33, 0%, 98%, 36.8 |

  The last column (64 episodes, seed 0, 2026-12-08) gives, in order: the mean
  return (the team reward summed over an episode; at most 2.0, all enemy
  health plus the win bonus); the share of episodes won; the share that ended
  because a team died (the rest reached the time limit); and the mean length
  in steps. Random allies die within 18-56 steps and never win: the floor a
  trained policy must beat.
  - **The homogeneous maps** (every ally the same unit type). jaxmarl 0.2.0
    has 8: `3m`, `8m`, `25m`, `5m_vs_6m`, `10m_vs_11m`, `3s_vs_5z`,
    `27m_vs_30m`, `6h_vs_8z`. `smax_3s5z` and `smax_smacv2_5_units` are not
    homogeneous. The two hardest are labelled "super hard" in StarCraft II's
    SMAC; SMAX's simplified dynamics and heuristic enemy may rate them
    differently:
    - `27m_vs_30m` is hard by scale: 27 agents, outnumbered by 3;
    - `6h_vs_8z` is hard by tactics: 6 ranged hydralisks against 8 melee
      zealots, which needs focused fire and staying out of reach.
  - **Do battles fit in `max_steps: 100`? (checked 2026-12-08, 128 episodes,
    time limit raised to 400.)** Yes, with a margin of about 3:
    - Against the default enemy, every battle ends well within 100 steps,
      under random legal play and under `attack_if_possible` (allies stand
      and shoot when in range). Medians: 15-17 steps (`5m_vs_6m`), 21-24
      (`27m_vs_30m`), 33-34 (`6h_vs_8z`); the longest was 77. Both policies
      lose every battle.
    - A win at full strength (`attack_if_possible` against enemies that
      never shoot) takes 14-16 steps (`3m`), 16-18 (`5m_vs_6m`), 29-32
      (`27m_vs_30m`) and 33-37 (`6h_vs_8z`).
    - A real win with losses, or a policy that retreats while shooting
      (rewarded on `6h_vs_8z`), takes longer. If a trained policy plateaus
      there, rerun it with a larger `env.max_steps`. The check script is not
      in the repository.
  - **Cost of the two large maps** (`rmappo`, RTX 4080 SUPER, 2026-12-08,
    4-update smoke runs). GPU memory is the whole GPU's peak minus the 1.5 GB
    another process held.

    | group | per update (collection + update) | 1e7 steps | GPU memory |
    |---|---|---|---|
    | `smax_27m_vs_30m` | 0.07 + 0.45 s | about 13.5 min | about 5.8 GB |
    | `smax_6h_vs_8z` | 0.05 + 0.09 s | about 4 min | about 1.4 GB |
- **jaxmarl version.** `pyproject.toml` pins `jaxmarl>=0.2.0`. A lower floor
  once resolved silently to 0.0.2, whose observation is narrower (65 at 3m)
  and trains without an error (see `git show 5dec808:CLAUDE.md`, SMAX
  section). The interface test pins the 3m widths (75, 72, 8), so such a
  downgrade fails it.
  - The old project's `_compat.py` shim (it restored `jax.tree_map` and its
    siblings) is not needed: jaxmarl 0.2.0's SMAX calls none of them
    (checked under JAX 0.10.2).
  - Importing jaxmarl prints "Importing submoduled environments... Skipping
    import."; harmless.
- **Shared config (`environments/config.py`, added 2026-12-08)**, used by
  both domains' builders:
  - `REPO_ROOT`, `CONF_DIR`;
  - `RUNNER_KEYS` (`n_envs`);
  - `checked_env_keys(env_cfg, allowed, environment, domain)`: drops the
    runner keys, raises on an unknown key or a wrong `environment`;
  - `list_variants(prefix)`;
  - `load_env_config(variant, overrides)`.

  `environments.rover.config` re-exports `REPO_ROOT`, `CONF_DIR` and
  `load_env_config` and keeps its `list_variants()` (the `rover_` groups), so
  its callers did not change.
- **Training (wired 2026-12-08).** `mappo_jax.run.make_env` builds SMAX
  through `make_smax_env`; `rmappo_jax` trains on it unchanged, because it
  already read every hook SMAX publishes.
  - What the stack uses:
    - the legal-action masks in collection and evaluation (`avail_actions`);
    - SMAX's world state as the critic's input (launch line `gs_dim=72 (env
      hook: True)` at 3m, against 225 for the concatenated observations);
    - `info["active"]`, so dead allies leave both losses
      (`use_value_active_masks` / `use_policy_active_masks`, on by default);
    - one team value (`per_agent_rewards` false, `reward_mode=shared_reward`).
  - Model groups that run: `rmappo`, `mappo_mlp`, and since 2026-12-10
    `rmappo_manager` and `rmappo_manager_critic_mask` (see "The manager on
    SMAX" below), each with its `_noln` twin.
    The `_noln` twins of `rmappo` and `mappo_mlp` were smoke-trained on
    `smax_3m` on 2026-12-10 (2 updates, CPU); their saved networks have no
    input LayerNorm and keep `fc_norm_*` and `rnn_norm`.
  - Rejected with a `ValueError` before any results directory exists (all
    28 model groups composed with `smax_3m` and run through the env builder
    and `trainer.validate`, 2026-12-10 after the manager change: these 20
    raise, the 8 above pass):
    - `*_diffrew`, 4 groups (`make_smax_env`: "SMAX pays one team reward");
    - every `*masks_reward*` group, 12, the per-update bandit included
      (`manager.validate_manager`: "manager_masks_reward gates the reward by
      the manager's mask; this env's step cannot");
    - `rmappo_actor_gs*` and `rmappo_manager_actor_gs*`, 4
      (`trainer.validate`: SMAX has no `agent_global_state`).
  - **The manager on SMAX (added 2026-12-10, the author's design).** The
    manager's targets are the enemies. Every step it reads SMAX's world
    state and draws one show/hide bit per enemy.
    - **What hiding does.** `SMAXEnv.observe(state, target_mask)` zeroes a
      hidden enemy's block in every ally's observation. SMAX writes that
      same all-zero block for an enemy out of sight or dead, so to the
      allies a hidden enemy reads as one they cannot see.
    - **Layout.** An ally's observation (jaxmarl's `unit_list`) is
      `F = len(unit_features)` features (13) per other ally, then per enemy
      in enemy order, then its own features.
      `SMAXEnv._enemy_observation_columns` builds the enemy columns once and
      raises if jaxmarl's layout changes (another `observation_type`, or a
      width that does not add up), since the wrong columns would otherwise
      be zeroed silently.
    - **The observation only** (the author's choice).
      - A hidden enemy in range stays a legal attack (`avail_actions` is
        unchanged), the analogue of a hidden POI that still pays. Hiding
        discourages shooting it but cannot prevent it.
      - The reward is never gated by the mask: `manager_masks_reward` is
        rejected. The gate would be well defined, because SMAX's reward is
        a sum over enemies (each one's health lost, as a fraction of its
        full health, divided by the number of enemies) plus the win bonus.
        It was left for later (the author's choice).
    - `observe` recomputes the observation from the state (jaxmarl's
      `get_obs`), as the rover's does. Unmasked, it equals what `reset` and
      `step` return (tested).
    - Evaluation applies the manager's most likely mask to the observation,
      as on the rover, so `reward` and `win_rate` score the managed allies.
    - ⚠ **Partial leak through teammates (not fixed).** A teammate's block
      carries its "last targeted" feature: its previous attack action
      divided by the largest action index. An ally can therefore still read
      which enemy a teammate shot last step, hidden or not.
    - ⚠ **The start hides more on large maps.** Each enemy starts shown
      with probability sigmoid(3) = 0.95 (`manager_init_bias`). Every enemy
      is shown on 0.95³ = 86% of steps at 3m, but on only
      0.95³⁰ ≈ 21% at `27m_vs_30m`.
    - **Cost** (RTX 4080 SUPER, `smax_27m_vs_30m`, 2026-12-10, median of 5
      updates after the compiling one): `rmappo` 0.071 s collection +
      0.440 s update, `rmappo_manager` 0.082 s + 0.459 s, about 6% more.
    - **Smoke-verified 2026-12-10** (CPU, `smax_3m`, both groups, through
      `train.py`):
      - trains 2 updates, resumes a third with `checkpoint=true`, and
        `evaluate=true` prints the win rate;
      - the launch line reads `poi_manager=on | 3 Bernoulli show/hide
        outputs (one per target: SMAXEnv)`, and `critic sees mask: on
        (critic input 72 + 3)` under the `_critic_mask` group.

      No training result.
  - `view=true` is not implemented (the author's choice, 2026-12-08): it
    raises `NotImplementedError: view() has no renderer for SMAXEnv` and
    writes nothing (see Loose ends).
  - Hyperparameters: the SMAX groups set no `params`, so runs use
    `conf/algorithm/rmappo_jax.yaml` (on-policy's defaults): 200 steps × 32
    envs per update with rollouts persisting across updates, 1e7 steps, 32
    evaluation episodes every 25 updates, time limits terminal.
  - `reward_base` copies `reward` (no base env), and the launch line says
    "no POI order to remove".
  - `win_rate` (see Training stacks) is logged beside `reward`. The
    deterministic evaluation of an untrained policy already wins some
    episodes (22-38% at 3m after 1-2 updates): its argmax repeats one legal
    action, which is not random play.
  - Speed (RTX 4080 SUPER, 3m, `rmappo`, measured 2026-12-08): 0.05 s
    collection + 0.07 s update per 6,400-step update once compiled (about
    5 s of compilation at the start).
  - **First result (2026-12-08, one trial each, seed 118, 1e7 steps, the
    default config):** both groups learn 3m. Final values are means over the
    last 10% of updates. Random legal play returns 0.18 and wins 0%.

    | group | final `reward` (max 2.0) | final `win_rate` | `win_rate` ≥ 0.5 / ≥ 0.9 first at | 1e7 steps took |
    |---|---|---|---|---|
    | `rmappo` | 1.96 | 0.96 | 0.17M / 1.13M steps | 4.9 min |
    | `mappo_mlp` | 1.94 | 0.94 | 0.17M / 1.61M steps | 3.3 min |

    The two ran at once on one RTX 4080 SUPER (median per update: `rmappo`
    0.08 s collection + 0.12 s update, `mappo_mlp` 0.09 s + 0.02 s). One
    trial each, so the groups are not compared. The run directories (trial
    `sanity`) were deleted.
  - ⚠ **A weakly typed leaf at reset recompiled the collector once (fixed
    2026-12-08).** jaxmarl's heuristic enemy starts
    `enemy_policy_state.last_attacked_enemy` from a Python int: a weakly
    typed int32 that `step` returns strongly typed. The collector carries the
    state from one call to the next, so its second call compiled again
    (1.9 s). `SMAXEnv.reset` now casts every leaf to its own dtype, which
    keeps the values and drops the weak type.
  - `mappo_jax` builds SMAX through the same `make_env` and has the same
    hooks, but is untested on it: its `mlp` model group is missing (see
    Loose ends). It resets every env at each rollout, so it would need
    `n_steps ≥ max_steps`.
- **Not done:** a SMAX `view()` (the old adapter rendered GIFs with jaxmarl's
  `SMAXVisualizer`, minutes per episode); an `agent_global_state` hook (for
  `actor_gs`); the manager's reward gate (`step` gating the damage dealt to
  hidden enemies, see "The manager on SMAX"); difference rewards (removing a unit changes the whole battle, not one
  step's payout).
- **Checks:** `uv run pytest algorithms/tests/test_smax_env.py
  algorithms/tests/test_smax_training.py -q` (25 + 14 tests, CPU, about
  65 s),
  plus SMAX 3m as a parameter of two seam tests in `test_rmappo_jax.py`
  (the sampled actions are legal; the first minibatch's PPO ratio is exactly
  1, which a mask used in sampling but not in the update would break).
  `test_smax_env.py`:
  - Unit tests:
    - the interface: the 3m widths, the shapes, one team reward for every
      ally;
    - step for step equal to jaxmarl's own `HeuristicEnemySMAX` fed the same
      keys and actions over 8 random legal episodes: observations, world
      state and rewards, and `terminated | truncated` equal to jaxmarl's
      `done`;
    - `terminated` exactly when a team is dead, never with `truncated`;
    - the time limit truncates on step `max_steps` exactly (enemies that
      never shoot, allies that stop);
    - `won_episode` marks a win, with a return of exactly 2.0 (enemies that
      never shoot, allies attacking whenever an attack is legal);
    - legal actions: every row has one, the sampled action is legal, a dead
      ally may only stop;
    - `active` is "alive before the step";
    - reset and step give states of the same types (fails without the
      weak-type fix);
    - `mappo_jax.trainer.restart_done_envs` restarts one env of four;
    - 8 bad configs raise;
    - `observe(state)` equals the observation `reset` and `step` returned,
      over the 8 episodes;
    - hiding enemy 1 zeroes its block in every ally's observation and leaves
      every other column. Where enemy 1 is in sight, the block's features 1-2
      equal its position relative to the ally over the sight range, which
      ties the block to enemy 1. Negative control: enemy 1 is in sight on
      some steps. An all-shown mask equals no mask.
  - Integration test: each `smax_*` group composes as the base plus its
    `map_name`, builds, and plays 4 random legal episodes to their end.

  `test_smax_training.py`:
  - Unit tests:
    - the evaluation counts wins: `attack_if_possible` against enemies that
      never shoot gives `win_rate` 1.0 and `reward` 2.0; stopping gives 0 and
      0 (the negative control);
    - a rover env has no wins: `env_reports_wins` is false, and the
      evaluation returns `reward` only;
    - the critic's first layer reads the 72-wide world state;
    - the manager hides an enemy from what the allies train on. With head
      biases (20, −20, 20), enemy 1's block of every stored observation is
      zero for 60 steps × 4 envs, and the first step's equals the env's
      observation with that block zeroed. The update and the evaluation run
      on that rollout. Negative control: with the initial head, the block is
      nonzero on some steps. The bias helper, `with_manager_bias`, lives in
      `_train_utils.py`, shared with `test_poi_manager.py`.
  - Integration tests, whole trials through `train.py`'s dispatch
    (`algorithms/tests/_train_utils.py`, shared with `test_reward_base.py`),
    tiny settings:
    - `rmappo`, `mappo_mlp`, `rmappo_manager` and
      `rmappo_manager_critic_mask` each train 2 updates (`win_rate` as long as
      `reward`, in [0, 1]), resume a third with `checkpoint=true` (the first
      two values kept), print the win rate under `evaluate=true`, and raise
      under `view=true`;
    - `rmappo_diffrew`, `rmappo_manager_masks_reward`,
      `rmappo_manager_masks_reward_only_per_update`,
      `rmappo_manager_actor_gs` and `rmappo_actor_gs` raise, and the
      results directory stays empty.
  - Negative controls, checked by hand on 2026-12-08: without the
    `max_steps - 1` the time-limit test fails, and with `active` read after
    the step its test fails. On 2026-12-10:
    - the block of enemy 1 matches enemy 1's positions only, not enemy 0's
      or enemy 2's;
    - with `observe` ignoring the mask, the hidden block of the stored
      observations had 1,598 nonzero entries instead of 0.
