"""Runner for JAX MAPPO over functional JAX envs (currently the rover domain).

Mirrors ``MAPPO_Vanilla_Runner`` + ``VecMAPPOTrainer.train``: same per-iteration
collect → update → deterministic-eval cadence, the same
``TrainingStatsTracker`` stats/pickle format (so the plotting notebooks read the
output unchanged), and the same results layout. Params are saved as flax
msgpack (``models_*.msgpack``) instead of torch ``.pth``; ``checkpoint=true``
resumes from ``models/train_checkpoint.msgpack``.

Deliberately does not subclass ``algorithms.runner.Runner``: that base imports
torch at module load and halves the torch thread pool, neither of which this
JAX path wants.
"""

import pickle
import random
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import from_bytes, to_bytes

from algorithms.mappo_jax.mappo import create_train_state
from algorithms.mappo_jax.trainer import (
    RunnerState,
    eval_extra_keys,
    global_state_dim,
    global_state_fn,
    make_train,
    per_agent_rewards,
)
from algorithms.mappo_jax.types import Experiment, MAPPOConfig, Model_Params, Params
from environments.types import EnvironmentEnum


def set_seeds(seed: int):
    """Set Python and NumPy seeds. JAX uses explicit PRNG keys."""
    random.seed(seed)
    np.random.seed(seed)


def check_loaded_shapes(template, loaded, path):
    """Raise when an array restored from `path` differs in shape from its
    template.

    `flax.serialization.from_bytes` restores every array with the shape it
    was saved with and never compares it to the template's. A file trained
    under a setting that changes a network's shape (e.g. `rmappo_jax`'s
    `critic_sees_manager_mask`, which widens the critic's input) would
    otherwise load silently and fail later inside the network.
    """
    expected, _ = jax.tree_util.tree_flatten_with_path(template)
    restored = jax.tree_util.tree_leaves(loaded)
    mismatched = [
        f"{jax.tree_util.keystr(key)}: saved {np.shape(got)}, "
        f"this config {np.shape(want)}"
        for (key, want), got in zip(expected, restored)
        if np.shape(want) != np.shape(got)
    ]
    if mismatched:
        raise ValueError(
            f"{path} does not fit this config's networks "
            f"({len(mismatched)} arrays differ in shape, e.g. "
            f"{'; '.join(mismatched[:3])}). It was trained under another "
            "model or env setting that changes a shape (such as "
            "critic_sees_manager_mask, the number of agents or POIs, or "
            "global_state): use the settings that trained it."
        )


class StatelessViewPolicy:
    """`view()`'s policy for a feedforward actor.

    The interface every runner's `_view_policy` returns: `reset()` at the start
    of each rendered episode, then `policy(obs, mask=None, state=None) ->
    actions` once per decision. A feedforward actor has no state, so `reset`
    does nothing; a recurrent runner returns an object that carries its hidden
    state instead. `state` is the env state the decision is taken in, read only
    by a policy that rebuilds the observation itself (`rmappo_jax`'s
    `ManagedViewPolicy`, which also exposes `last_poi_mask`).

    `deterministic=True` (default) takes the distribution's mean, as
    evaluation does. `False` samples, as training's collection does, from a
    key chain started at `seed` that runs on across episodes (`reset` leaves
    it), so successive episodes draw fresh noise.
    """

    def __init__(self, train_state, env, deterministic: bool = True, seed: int = 0):
        from algorithms.mappo_jax.network import sample_action

        discrete = getattr(env, "discrete", False)
        n_agents, obs_dim = env.n_agents, env.observation_dim

        @jax.jit
        def act(obs, mask, key):
            key, action_key = jax.random.split(key)
            actions, _ = sample_action(
                action_key,
                train_state.actor_ts.apply_fn,
                train_state.actor_ts.params,
                obs.reshape(n_agents, obs_dim),
                discrete=discrete,
                deterministic=deterministic,
                action_mask=None if mask is None else mask.reshape(n_agents, -1),
            )
            return actions, key

        self._act = act
        self._key = jax.random.PRNGKey(seed)

    def reset(self):
        pass

    def __call__(self, obs, mask=None, state=None):
        actions, self._key = self._act(obs, mask, self._key)
        return actions


def _label(stat_name: str) -> str:
    """A stats key as the progress lines print it: `win_rate` -> `Win rate`."""
    return stat_name.replace("_", " ").capitalize()


def make_env(env_config: dict):
    """Build the functional JAX env named by an `env:` config block.

    Shared by every runner built on this stack (`mappo_jax` and `rmappo_jax`),
    so an `env:` key is wired in one place. Add a branch per new environment,
    passing its constructor arguments explicitly.
    """
    environment = env_config.get("environment")

    if environment == EnvironmentEnum.ROVER:
        # The pure-JAX rover domain (environments/rover): team reward, continuous
        # turn/speed actions, no global-state hook (the critic reads the
        # concatenated observations). Its own builder validates the whole `env:`
        # block and raises on an unknown key.
        from environments.rover.config import make_rover_env

        env = make_rover_env(env_config)
    elif environment == EnvironmentEnum.SMAX:
        # JaxMARL's SMAX (environments/smax): allies against the heuristic
        # enemy, discrete actions with legal-action masks (`avail_actions`),
        # SMAX's world state as the critic's input (`global_state`), dead
        # allies flagged in `info["active"]`, and `info["won_episode"]` (the
        # evaluation's win rate). Its builder validates the `env:` block.
        from environments.smax.config import make_smax_env

        env = make_smax_env(env_config)
    else:
        raise ValueError(
            f"mappo_jax supports '{EnvironmentEnum.ROVER}' and "
            f"'{EnvironmentEnum.SMAX}' (functional JAX API); got {environment!r}"
        )
    return env


def make_base_env(env_config: dict, env):
    """The unmodified env that `reward_base` is evaluated in, or `None`.

    `None` when `env_config` has nothing to remove; `reward_base` then copies
    `reward`. Rover: the same env with the POI order removed
    (`environments.rover.config.base_env_config`). Any other environment has no
    base env. The trained actor must fit both envs, so `env` (the training env)
    and the base env must agree on agents, observation and action widths.
    """
    if env_config.get("environment") != EnvironmentEnum.ROVER:
        return None
    from environments.rover.config import base_env_config

    base_config = base_env_config(env_config)
    if base_config is None:
        return None
    base_env = make_env(base_config)
    for attr in ("n_agents", "observation_dim", "action_dim"):
        if getattr(base_env, attr) != getattr(env, attr):
            raise ValueError(
                f"the base env's {attr} ({getattr(base_env, attr)}) differs from "
                f"the training env's ({getattr(env, attr)})"
            )
    return base_env


class MAPPO_JAX_Runner:
    def __init__(
        self,
        device: str,
        batch_dir: Path,
        trials_dir: Path,
        trial_id: str,
        checkpoint: bool,
        exp_config: Experiment,
        env_config: dict,
    ):

        # Set params
        self.params = Params(**exp_config.params)
        self.model_params = Model_Params(**exp_config.model_params)
        self._init_trial(
            device, batch_dir, trials_dir, trial_id, checkpoint,
            self.params.random_seeds,
        )

        self.env = make_env(env_config)
        self.base_env = make_base_env(env_config, self.env)
        environment = env_config.get("environment")

        # A per-agent reward switches the critic to a per-agent value head and
        # runs GAE on the agent axis (see MAPPOConfig.per_agent_rewards). The
        # rover domain is per agent under difference rewards only; under its
        # shared reward the critic keeps one team value.
        per_agent = per_agent_rewards(self.env)

        n_envs = env_config.get("n_envs")
        n_steps = self.params.n_steps

        # Build config from Params (the per-update batch is n_steps * n_envs
        # env-steps, scaling with parallelism — same derivation as vanilla)
        self.config = MAPPOConfig(
            lr=self.params.lr,
            gamma=self.params.gamma,
            gae_lambda=self.params.lmbda,
            eps_clip=self.params.eps_clip,
            ent_coef=self.params.ent_coef,
            val_coef=self.params.val_coef,
            grad_clip=self.params.grad_clip,
            n_epochs=self.params.n_epochs,
            n_minibatches=self.params.n_minibatches,
            n_steps=n_steps,
            n_envs=n_envs,
            n_total_steps=int(self.params.n_total_steps),
            parameter_sharing=self.params.parameter_sharing,
            hidden_dim=self.model_params.hidden_dim,
            per_agent_rewards=per_agent,
            n_eval_episodes=self.params.n_eval_episodes,
        )

        print(
            f"JAX MAPPO | env={environment} | n_envs={self.config.n_envs} | "
            f"n_steps={self.config.n_steps} | total={self.config.n_total_steps} | "
            f"reward_mode={getattr(self.env, 'reward_mode', 'team')} | "
            f"backend={jax.default_backend()}"
        )
        # Nothing validates the `env:` block (CLAUDE.md), so a misspelled or
        # misindented `use_global_state` would train the plain baseline under a
        # name asserting otherwise. Print what actually resolved.
        print(
            f"  centralized input: gs_dim={global_state_dim(self.env)} "
            f"(env hook: {hasattr(self.env, 'global_state')})"
        )
        self._print_base_env()

    def _print_base_env(self):
        """One launch line saying what `reward_base` evaluates (both runners)."""
        if self.base_env is None:
            print("  reward_base: copy of reward (no POI order to remove)")
        else:
            print("  reward_base: evaluated with the POI order removed")

    def _init_trial(
        self, device, batch_dir, trials_dir, trial_id, checkpoint, random_seeds
    ):
        """Results directories and seeding, shared with subclassed runners."""
        # Directory setup (same layout as Runner, without the torch import)
        self.device = device
        self.trial_id = trial_id
        self.batch_dir = batch_dir
        self.trial_dir = trials_dir / trial_id
        self.logs_dir = self.trial_dir / "logs"
        self.models_dir = self.trial_dir / "models"

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.dirs = {
            "batch": batch_dir,
            "logs": self.logs_dir,
            "models": self.models_dir,
        }

        self.checkpoint = checkpoint

        # Set seeds
        random_seed = random_seeds[0]
        if self.trial_id.isdigit():
            random_seed = random_seeds[int(self.trial_id)]
        set_seeds(random_seed)
        self.rng_seed = random_seed

    def _make_train(self, env=None):
        """`(init_fn, collect_fn, update_fn, eval_fn, num_updates)` for this run,
        over `env` (default the training env).

        The hook a subclassed runner overrides to reuse `train()` / `evaluate()`
        with its own jitted functions. `train()` treats the trajectory and bootstrap
        value opaquely, so any structure works as long as `update_fn` accepts it.
        """
        return make_train(self.config, self.env if env is None else env)

    def _base_eval_fn(self):
        """`eval_fn(train_state, rng)` over the base env, or `None` without one.

        Built through `_make_train` so each stack evaluates with its own policy
        (feedforward or GRU). The base env's collect and update functions are
        never called, so jit never compiles them.
        """
        if self.base_env is None:
            return None
        return self._make_train(self.base_env)[3]

    def _steps_per_update(self) -> int:
        """Env steps one update consumes from `n_total_steps`: the logged
        `total_steps` increment, and how a resume finds its update index. A
        subclass whose updates simulate more than the rollout overrides it, in
        step with its `make_train`'s `num_updates`."""
        return self.config.n_steps * self.config.n_envs

    def _eval_every(self) -> int:
        """Updates between deterministic evals (the last update always evals).
        A subclass with a different update size overrides it."""
        return 10

    def _view_policy(self, train_state, deterministic: bool = True, seed: int = 0):
        """The policy `view()` renders (see `StatelessViewPolicy` for the
        interface): deterministic by default, sampled for the value map's
        visitation episodes. A recurrent subclass overrides it."""
        return StatelessViewPolicy(train_state, self.env, deterministic, seed)

    def _critic_apply(self, train_state):
        """`(apply, initial_hidden)`: `apply(global_state (B, gs_dim), h, mask
        (B,)) -> (values (B, n_outputs), h)` in reward units, and
        `initial_hidden(B)` the hidden state an episode starts from. This
        stack's critic is feedforward without value normalization, so the
        hidden state is a scalar placeholder passed through. A subclass with
        another critic overrides it."""
        apply_fn, params = train_state.critic_ts.apply_fn, train_state.critic_ts.params

        def apply(global_state, h, mask):
            values = apply_fn(params, global_state)
            return values.reshape(global_state.shape[0], -1), h

        return apply, lambda batch: jnp.zeros(())

    def _view_critic(self, train_state):
        """`(value_fn, initial_hidden)` for the critic value maps
        (`environments.rover.value_map.CriticProbe`).

        `value_fn(states, h, mask (B,), poi_mask=None) -> (values (B,
        n_outputs), h)` reads a batch of `B` env states: their critic input is
        rebuilt through `global_state_fn`, the definition training uses (the
        concatenated observations of `env.observe`, or the env's global
        state), completed by `_critic_input` with the POI manager's recorded
        mask `poi_mask (B, P)` when the critic reads it, then evaluated by
        `_critic_apply`."""
        apply, initial_hidden = self._critic_apply(train_state)
        global_state = global_state_fn(self.env)
        v_observe = jax.vmap(self.env.observe)

        def value_fn(states, h, mask, poi_mask=None):
            gs = global_state(v_observe(states), states)
            return apply(self._critic_input(gs, poi_mask), h, mask)

        return value_fn, initial_hidden

    def _critic_input(self, global_state, poi_mask):
        """The critic's input from the global state and the POI manager's
        mask of the step (`None` without a manager). This stack's critic
        reads the global state alone; `rmappo_jax` overrides it for its
        `critic_sees_manager_mask`."""
        return global_state

    def train(self):
        from algorithms.mappo_jax.stats_tracker import TrainingStatsTracker

        init_fn, collect_fn, update_fn, eval_fn, num_updates = self._make_train()
        base_eval_fn = self._base_eval_fn()
        steps_per_update = self._steps_per_update()
        total_steps = self.config.n_total_steps
        log_every = 10e3

        print("JIT-compiling init/collect/update/eval (first calls may be slow)...")
        runner_state = init_fn(jax.random.PRNGKey(self.rng_seed))
        jax.block_until_ready(runner_state)
        eval_rng = jax.random.PRNGKey(self.rng_seed + 1)

        # Resume from checkpoint if requested and checkpoint exists (vanilla
        # flow: stats checkpoint restores the progress counters, the train
        # checkpoint restores params + optimizer states + RNG keys)
        train_ckpt_path = self.dirs["models"] / "train_checkpoint.msgpack"
        stats_ckpt_path = self.dirs["logs"] / "training_stats_checkpoint.pkl"

        stats_tracker = TrainingStatsTracker()
        checkpoint_loaded = False
        if self.checkpoint and train_ckpt_path.exists() and stats_ckpt_path.exists():
            runner_state, eval_rng = self._load_train_checkpoint(
                runner_state, eval_rng, train_ckpt_path
            )
            with open(stats_ckpt_path, "rb") as f:
                stats_tracker.load_from_dict(pickle.load(f))
            checkpoint_loaded = True

        resume_steps, resume_episodes = stats_tracker.initialize_for_train(
            checkpoint=checkpoint_loaded
        )
        steps_completed = resume_steps
        episodes_completed = resume_episodes
        start_update = resume_steps // steps_per_update

        if resume_steps > 0:
            print(f"Resuming MAPPO training from step {resume_steps}/{total_steps}...")
        else:
            print(
                f"Starting MAPPO training for {total_steps} total environment steps "
                f"({num_updates} updates x {steps_per_update} steps)..."
            )

        # Eval costs a full env.max_steps sequential scan (episodes run to
        # truncation), so unlike vanilla it only runs every k updates; the
        # recorded `reward` stat carries the last eval forward in between to
        # keep the per-iteration series aligned.
        eval_every = self._eval_every()
        eval_reward = (
            stats_tracker.training_stats["reward"][-1]
            if checkpoint_loaded and stats_tracker.training_stats["reward"]
            else 0.0
        )
        # `reward_base` is carried forward the same way. A checkpoint written
        # before it existed has none, so it reads NaN until the next eval.
        eval_reward_base = (
            stats_tracker.training_stats["reward_base"][-1]
            if checkpoint_loaded and stats_tracker.training_stats["reward_base"]
            else float("nan")
        )
        # The evaluation's other results (`win_rate` where the env reports
        # wins), carried forward like `reward`, so each series stays one value
        # per update. Known before the first eval, so a resumed run appends
        # them on every update too.
        eval_extras = {
            key: (
                stats_tracker.training_stats[key][-1]
                if checkpoint_loaded and stats_tracker.training_stats.get(key)
                else float("nan")
            )
            for key in eval_extra_keys(self.env)
        }

        for update in range(start_update, num_updates):
            collection_start = time.time()
            runner_state, trajectory, last_value, rollout_stats = collect_fn(
                runner_state
            )
            jax.block_until_ready(last_value)
            collection_time = time.time() - collection_start

            update_start = time.time()
            runner_state, losses = update_fn(runner_state, trajectory, last_value)
            jax.block_until_ready(losses)
            update_time = time.time() - update_start

            eval_time = 0.0
            if update % eval_every == 0 or update == num_updates - 1:
                eval_start = time.time()
                eval_rng, eval_key = jax.random.split(eval_rng)
                evaluation = eval_fn(runner_state.train_state, eval_key)
                eval_reward = float(evaluation["reward"])
                eval_extras = {key: float(evaluation[key]) for key in eval_extras}
                # The same key, so both evals start from the same spawns, and no
                # extra split, so the eval RNG chain is unchanged.
                if base_eval_fn is not None:
                    eval_reward_base = float(
                        base_eval_fn(runner_state.train_state, eval_key)["reward"]
                    )
                eval_time = time.time() - eval_start
            if base_eval_fn is None:
                eval_reward_base = eval_reward

            steps_completed += steps_per_update
            episodes_completed += int(rollout_stats["episode_count"])

            stats_tracker.append_agent_stats(
                {key: float(value) for key, value in losses.items()}
            )
            elapsed_time = stats_tracker.record_iteration(
                steps_completed=steps_completed,
                episodes_completed=episodes_completed,
                reward=eval_reward,
                reward_base=eval_reward_base,
                collection_time=collection_time,
                update_time=update_time,
                eval_time=eval_time,
                eval_extras=eval_extras,
            )

            steps_per_second = steps_completed / elapsed_time if elapsed_time > 0 else 0

            if steps_completed % log_every < steps_per_update:
                print(
                    f"Steps: {steps_completed}/{total_steps} "
                    f"({steps_completed/total_steps*100:.1f}%) | "
                    f"Episodes: {episodes_completed} | "
                    f"Reward: {eval_reward:.2f} | "
                    f"Reward base: {eval_reward_base:.2f} | "
                    + "".join(
                        f"{_label(key)}: {value:.2f} | "
                        for key, value in eval_extras.items()
                    )
                    + f"Time: {elapsed_time:.1f}s | "
                    f"FPS: {steps_per_second:.1f} | "
                    f"Collection: {collection_time:.2f}s | "
                    f"Update: {update_time:.2f}s | "
                    f"Eval: {eval_time:.2f}s"
                )
                self.save_training_stats(stats_tracker, stats_ckpt_path)
                self.save_params(
                    runner_state.train_state,
                    self.dirs["models"] / "models_checkpoint.msgpack",
                )
                self._save_train_checkpoint(runner_state, eval_rng, train_ckpt_path)

        summary = stats_tracker.summarize(steps_completed)
        print(f"\n{'='*60}")
        print("Training completed!")
        print(f"{'='*60}")
        print(f"Total steps:          {steps_completed}")
        print(f"Total episodes:       {episodes_completed}")
        print(
            f"Total time:           {summary['total_time']:.2f}s "
            f"({summary['total_time']/60:.2f}m)"
        )
        print(f"Final FPS:            {summary['final_fps']:.1f} steps/second")
        print(f"{'='*60}\n")

        self.save_training_stats(
            stats_tracker, self.dirs["logs"] / "training_stats_finished.pkl"
        )
        self.save_params(
            runner_state.train_state, self.dirs["models"] / "models_finished.msgpack"
        )
        # Also refresh the checkpoint pair so a later run with a larger
        # n_total_steps and checkpoint=true extends this one seamlessly
        self.save_training_stats(stats_tracker, stats_ckpt_path)
        self._save_train_checkpoint(runner_state, eval_rng, train_ckpt_path)

    # ------------------------------------------------------------------ io

    def save_params(self, train_state, path):
        """Save actor + critic params as flax msgpack."""
        params_dict = {
            "actor": train_state.actor_ts.params,
            "critic": train_state.critic_ts.params,
        }
        with open(path, "wb") as f:
            f.write(to_bytes(params_dict))

    def _save_train_checkpoint(self, runner_state, eval_rng, path):
        """Full resumable training state: params + optimizer states + step
        counters (the TrainStates serialize as {step, params, opt_state}) and
        both RNG chains. Progress counters live in the stats checkpoint."""
        checkpoint = {
            "actor_ts": runner_state.train_state.actor_ts,
            "critic_ts": runner_state.train_state.critic_ts,
            "rng": runner_state.rng,
            "eval_rng": eval_rng,
        }
        with open(path, "wb") as f:
            f.write(to_bytes(checkpoint))

    def _load_train_checkpoint(self, runner_state, eval_rng, path):
        """Restore a _save_train_checkpoint file into a fresh RunnerState."""
        target = {
            "actor_ts": runner_state.train_state.actor_ts,
            "critic_ts": runner_state.train_state.critic_ts,
            "rng": runner_state.rng,
            "eval_rng": eval_rng,
        }
        with open(path, "rb") as f:
            loaded = from_bytes(target, f.read())
        check_loaded_shapes(target, loaded, path)
        print(f"Train state loaded from {path}")
        return (
            RunnerState(
                train_state=runner_state.train_state._replace(
                    actor_ts=loaded["actor_ts"], critic_ts=loaded["critic_ts"]
                ),
                rng=loaded["rng"],
            ),
            loaded["eval_rng"],
        )

    def _load_train_state(self):
        """Fresh train state with params restored from the latest save."""
        train_state = create_train_state(
            jax.random.PRNGKey(0),
            self.config,
            self.env.observation_dim,
            global_state_dim(self.env),
            self.env.action_dim,
            discrete=getattr(self.env, "discrete", False),
            # Must match training, or the restored critic params won't fit.
            n_critic_outputs=(
                self.env.n_agents if self.config.per_agent_rewards else 1
            ),
        )
        path = self.dirs["models"] / "models_finished.msgpack"
        if not path.exists():
            path = self.dirs["models"] / "models_checkpoint.msgpack"
        target = {
            "actor": train_state.actor_ts.params,
            "critic": train_state.critic_ts.params,
        }
        with open(path, "rb") as f:
            params_dict = from_bytes(target, f.read())
        check_loaded_shapes(target, params_dict, path)
        print(f"Params loaded from {path}")
        return train_state._replace(
            actor_ts=train_state.actor_ts.replace(params=params_dict["actor"]),
            critic_ts=train_state.critic_ts.replace(params=params_dict["critic"]),
        )

    def save_training_stats(self, stats_tracker, path):
        with open(path, "wb") as f:
            pickle.dump(stats_tracker.to_dict(), f)

    # ------------------------------------------------------------------ view / eval

    def view(self, out_dir=None):
        """Render deterministic episodes with the trained policy into
        `out_dir` (None: this trial's `logs/rover/`).

        Only the rover domain has a renderer (`_view_rover`): arena and
        trajectory figures. A new environment needs its own branch here.
        """
        from environments.rover.base import BaseRoverEnv

        if isinstance(self.env, BaseRoverEnv):
            return self._view_rover(out_dir=out_dir)
        raise NotImplementedError(
            f"view() has no renderer for {type(self.env).__name__}"
        )

    def _view_rover(
        self, n_episodes: int = 3, n_visitation_episodes: int = 64, out_dir=None
    ):
        """Save arena, trained-policy trajectory and critic value PNGs in
        `out_dir` (None: this trial's `logs/rover/`; `train.py` passes its
        `view_dir`).

        When the policy records POI masks (the `rmappo_jax` POI manager), each
        episode also gets `manager_masks_seed<k>.png` (`plot_poi_masks`). Each
        episode gets `value_map_seed<k>.png` (`plot_value_slices`), and the run
        `value_visitation.png` (`plot_value_visitation`) from
        `n_visitation_episodes` episodes with sampled actions (see
        `environments/rover/value_map.py`).
        """
        import matplotlib

        matplotlib.use("Agg")
        from environments.rover.rollout import rollout_view_policy
        from environments.rover.value_map import (
            SLICE_CELLS,
            CriticProbe,
            discounted_return_to_go,
            grid_axes,
            mask_at,
            phase_steps,
            state_at,
            visitation_maps,
        )
        from environments.rover.visualize import (
            plot_arena,
            plot_poi_masks,
            plot_trajectory,
            plot_value_slices,
            plot_value_visitation,
            poi_shown_share,
            save_figure,
        )

        train_state = self._load_train_state()
        policy = self._view_policy(train_state)
        probe = CriticProbe(self.env, *self._view_critic(train_state))
        gamma = float(self.config.gamma)
        xs, ys = grid_axes(self.env, SLICE_CELLS)
        out = Path(out_dir) if out_dir is not None else self.dirs["logs"] / "rover"
        label = f"{self.trial_dir.parent.name} · trial {self.trial_id}"
        paths = [save_figure(plot_arena(self.env, label), out / "arena.png")]
        print(paths[0])
        for episode in range(n_episodes):
            seed = self.rng_seed + 1 + episode
            traj = rollout_view_policy(self.env, policy, jax.random.PRNGKey(seed))
            fig = plot_trajectory(
                self.env, traj, f"{label} · deterministic · seed {seed}"
            )
            path = save_figure(fig, out / f"trajectory_seed{seed}.png")
            paths.append(path)
            print(f"{path} (return {float(traj.episode_return):.2f})")
            if traj.poi_masks is not None:
                # False when the mask gates only the training reward
                # (`rmappo_jax`'s `manager_masks_observation` off).
                masks_observation = getattr(policy, "masks_observation", True)
                fig = plot_poi_masks(
                    self.env,
                    traj,
                    f"{label} · POI manager · deterministic · seed {seed}",
                    masks_observation=masks_observation,
                )
                path = save_figure(fig, out / f"manager_masks_seed{seed}.png")
                paths.append(path)
                # Not "(return ...)": scripts/view_results.sh reads the episode
                # returns from the lines that contain it.
                shown = ", ".join(
                    f"P{k} {s:.0%}" for k, s in enumerate(poi_shown_share(traj))
                )
                word = "shown" if masks_observation else "gate open"
                print(f"{path} ({word}: {shown})")

            # The critic's value over the arena at a few steps of this episode.
            values, hidden = probe.along(traj)
            returns = discounted_return_to_go(traj.rewards, gamma)
            phases = phase_steps(traj)
            # Each slice holds the step's recorded POI mask fixed (when the
            # policy records one), like its budgets and the critic's memory.
            slices = [
                probe.team_slice(
                    state_at(traj, t), jax.tree.map(lambda x: x[t], hidden), xs, ys,
                    poi_mask=mask_at(traj, t),
                )
                for t, _ in phases
            ]
            fig = plot_value_slices(
                self.env, traj, phases, slices, xs, ys, values, returns,
                gamma=gamma, n_headings=probe.n_headings, recurrent=probe.recurrent,
                title=f"{label} · deterministic · seed {seed}",
            )
            path = save_figure(fig, out / f"value_map_seed{seed}.png")
            paths.append(path)
            # Not "(return ...)", as above.
            print(f"{path} (critic V at step 0: {values[0]:.2f}, realized G "
                  f"{returns[0]:.2f})")

        # The critic's value where sampled episodes, as in training, go.
        if n_visitation_episodes > 0:
            seed = self.rng_seed + 1000
            sampler = self._view_policy(train_state, deterministic=False, seed=seed)
            visited = [
                probe.visited(
                    rollout_view_policy(
                        self.env, sampler, jax.random.PRNGKey(seed + episode)
                    ),
                    gamma,
                )
                for episode in range(n_visitation_episodes)
            ]
            centroids, values, returns = (
                np.concatenate(parts) for parts in zip(*visited)
            )
            maps = visitation_maps(self.env, centroids, values, returns)
            fig = plot_value_visitation(
                self.env, maps, n_visitation_episodes, len(values), gamma=gamma,
                title=f"{label} · sampled actions",
            )
            path = save_figure(fig, out / "value_visitation.png")
            paths.append(path)
            print(f"{path} (mean critic V {values.mean():.2f}, mean realized G "
                  f"{returns.mean():.2f}, over {len(values)} visited states)")
        return paths

    def evaluate(self):
        """Deterministic evaluation of the saved policy (PolicyEvaluator parity)."""
        train_state = self._load_train_state()
        _, _, _, eval_fn, _ = self._make_train()
        key = jax.random.PRNGKey(self.rng_seed + 1)
        evaluation = eval_fn(train_state, key)
        reward = float(evaluation["reward"])
        print(f"Mean eval episode return: {reward:.2f}")
        for name in eval_extra_keys(self.env):
            print(f"Evaluation {_label(name).lower()}: {float(evaluation[name]):.2f}")
        base_eval_fn = self._base_eval_fn()
        if base_eval_fn is not None:
            reward_base = float(base_eval_fn(train_state, key)["reward"])
            print(f"Mean eval episode return, POI order removed: {reward_base:.2f}")
        return reward
