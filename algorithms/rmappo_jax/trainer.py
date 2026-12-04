"""Jitted collect / update / eval for `rmappo_jax`, on-policy's runner loop.

Rollouts follow on-policy's shared runner (`runner/shared/*_runner.py`):
- Envs are reset ONCE, at `init_fn` (`warmup`). Every rollout continues from
  where the previous one stopped: the env states, observations, both GRU hidden
  states and the episode mask ride in `RunnerState`, as `after_update` copies
  the buffer's last row to its first. An episode that ends mid-rollout is
  restarted at once (the MJX envs have no auto-reset; on-policy's vec env does
  this itself), its hidden states are zeroed and its next mask is 0 (`insert`).
- The centralized critic's input is the env's centralized state
  (`mappo_jax.trainer.global_state_fn`: the env's own state when it publishes
  one, else the concatenated observations, which is what on-policy's MPE runner
  builds). Not on-policy's: the critic reads it once per env, with one GRU
  hidden state per env, and its head emits one team value, or one value per
  agent when the env's agents can be paid differently (`per_agent_rewards`,
  e.g. rover difference rewards; `n_critic_outputs`). on-policy repeats the
  state for every agent row. A team value is every agent's, so values stay
  per (env, agent) downstream. Every agent receives the team reward, or its
  own reward under `per_agent_rewards`.
- A time-limit truncation is a terminal (on-policy's default
  `use_proper_time_limits=False`). With the flag on, this repo's bootstrap is
  used instead: the real successor is valued before the restart, through the
  critic's advanced hidden state, and `gamma * V` is added to the reward.
- With `use_poi_manager` (not on-policy's, see `manager.py`), the manager
  picks every step which POIs the rovers sense, the rovers act on the masked
  observation, and the trajectory and bootstrap value become (rovers',
  manager's) pairs, each trained by its own `ppo_update`. Under
  `manager_masks_reward` the mask also gates collection's reward (a hidden POI
  pays nothing and keeps its budget); evaluation stays ungated.
- With `actor_sees_global_state` (not on-policy's), the rovers' actor reads
  each agent's observation followed by its own copy of the env's global state
  (`actor_input_fn`); the buffer stores that input as `Transition.obs`.

`make_train` returns the same `(init_fn, collect_fn, update_fn, eval_fn,
num_updates)` contract as `mappo_jax`, so `MAPPO_JAX_Runner.train` drives it.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from algorithms.mappo_jax.trainer import (
    EvalPolicy,
    global_state_dim,
    global_state_fn,
    make_eval_fn,
    per_agent_rewards,
    restart_done_envs,
    training_reward,
)
from algorithms.rmappo_jax import manager as manager_lib
from algorithms.rmappo_jax.mappo import (
    RMAPPOTrainState,
    create_train_state,
    denormalize_values,
    ppo_update,
    zero_hidden,
)
from algorithms.rmappo_jax.network import sample_action
from algorithms.rmappo_jax.types import RMAPPOConfig, Transition


class RunnerState(NamedTuple):
    """Everything that persists between updates.

    `train_state` and `rng` are the two fields `MAPPO_JAX_Runner.train` reads;
    the rest is the persistent rollout (on-policy's buffer row 0).
    """

    train_state: RMAPPOTrainState
    rng: jax.Array
    env_state: object
    obs: jax.Array  # (n_envs, n_agents, obs_dim)
    actor_h: jax.Array  # (n_envs, n_agents, recurrent_N, hidden) | placeholder
    critic_h: jax.Array
    mask: jax.Array  # (n_envs,) 0.0 where `obs` starts a new episode


def validate(config: RMAPPOConfig, env):
    """Reject the configurations this port does not implement."""
    if not config.parameter_sharing:
        raise NotImplementedError(
            "rmappo_jax implements on-policy's shared policy only "
            "(parameter_sharing=true)"
        )
    if hasattr(env, "avail_actions") and not getattr(env, "discrete", False):
        raise ValueError("avail_actions is only supported for discrete actions")
    if config.n_steps % config.chunk_length:
        # make_config rounds n_steps up; a config built another way must not
        # leave steps that no training chunk covers.
        raise ValueError(
            f"n_steps={config.n_steps} is not a multiple of "
            f"data_chunk_length={config.data_chunk_length}"
        )
    if config.manager_masks_reward and not config.use_poi_manager:
        raise ValueError(
            "manager_masks_reward gates the reward by the POI manager's mask: "
            "it needs use_poi_manager: true"
        )
    if config.critic_sees_manager_mask and not config.use_poi_manager:
        raise ValueError(
            "critic_sees_manager_mask feeds the POI manager's mask to the rovers' "
            "critic: it needs use_poi_manager: true"
        )
    if config.actor_sees_global_state and not hasattr(env, "agent_global_state"):
        raise ValueError(
            "actor_sees_global_state feeds the env's global state to the rovers' "
            "actor: set `env.global_state: true` (rover) in the env group"
        )
    if config.use_poi_manager:
        manager_lib.validate_manager(config, env)


def actor_input_dim(config: RMAPPOConfig, env) -> int:
    """Width of the rovers' actor input: the observation's, plus the global
    state's under `actor_sees_global_state`."""
    extra = global_state_dim(env) if config.actor_sees_global_state else 0
    return int(env.observation_dim) + extra


def actor_input_fn(config: RMAPPOConfig, env):
    """`(obs (B, N, obs_dim), env_state) -> (B, N, actor_input_dim)`: what the
    rovers' actor reads, the one definition shared by collection, evaluation
    and `view()`. `obs` is the observation the rovers sense (the POI
    manager's masked one when there is a manager).

    Without `actor_sees_global_state`, `obs` unchanged. With it, each agent's
    observation followed by its own copy of the env's global state
    (`env.agent_global_state`: the global state with that agent's position
    first), every POI included whether hidden or not.
    """
    if not config.actor_sees_global_state:
        return lambda obs, env_state: obs
    v_agent_global_state = jax.vmap(env.agent_global_state)
    return lambda obs, env_state: jnp.concatenate(
        [obs, v_agent_global_state(env_state).astype(obs.dtype)], axis=-1
    )


def actor_step(
    actor_apply, params, obs, h, mask, rng, discrete, deterministic, action_mask=None
):
    """One decision of the shared actor for a batch of envs.

    `obs` `(B, N, obs_dim)`, `h` `(B, N, recurrent_N, H)` or the feedforward
    placeholder, `mask` `(B,)`. Rows are flattened agent-major, as on-policy's
    `np.concatenate(buffer.obs[step])`. Returns `(actions, log_probs, h)`.
    """
    b, n = obs.shape[:2]
    flat_h = h if h.ndim == 0 else h.reshape(b * n, *h.shape[2:])
    out, new_h = actor_apply(
        params, obs.reshape(b * n, -1), flat_h, jnp.repeat(mask, n)
    )
    flat_action_mask = None if action_mask is None else action_mask.reshape(b * n, -1)
    actions, log_probs = sample_action(
        rng, out, discrete, deterministic, flat_action_mask
    )
    action_shape = (b, n) if discrete else (b, n, -1)
    new_h = new_h if h.ndim == 0 else new_h.reshape(h.shape)
    return actions.reshape(action_shape), log_probs.reshape(b, n), new_h


def n_critic_outputs(env) -> int:
    """The critic's head width: one value per agent when the env's agents can
    be paid differently (`per_agent_rewards`), else 1, the team value."""
    return env.n_agents if per_agent_rewards(env) else 1


def critic_step(critic_apply, params, cent_obs, h, mask, n_agents):
    """Every (env, agent)'s value from one read of each env's centralized state
    `cent_obs` `(B, gs_dim)`; `h` is per env `(B, recurrent_N, H)` or the
    feedforward placeholder. Returns `(values (B, N), h)`, values normalized: the
    head's value per agent, or its one team value for every agent."""
    values, h = critic_apply(params, cent_obs, h, mask)
    return jnp.broadcast_to(values, values.shape[:-1] + (n_agents,)), h


def make_train(config: RMAPPOConfig, env):
    validate(config, env)
    n_agents = env.n_agents
    # The rovers' actor input: the observation, plus each agent's global state
    # under `actor_sees_global_state` (actor_input_fn).
    actor_dim = actor_input_dim(config, env)
    _actor_input = actor_input_fn(config, env)
    action_dim = env.action_dim
    discrete = getattr(env, "discrete", False)
    # The rovers' critic input: the global state, plus the manager's mask
    # under `critic_sees_manager_mask` (manager.critic_input).
    critic_dim = manager_lib.critic_input_dim(config, env)
    _global_state = global_state_fn(env)
    recurrent = config.use_recurrent_policy
    per_agent = per_agent_rewards(env)

    num_updates = int(config.n_total_steps) // (config.n_steps * config.n_envs)

    v_reset = jax.vmap(env.reset)
    v_step = jax.vmap(env.step)

    use_action_mask = hasattr(env, "avail_actions")
    _v_avail = jax.vmap(env.avail_actions) if use_action_mask else None

    # The POI manager (manager.py): before the rovers act, it picks which POIs
    # every rover senses, and the rovers' observation is rebuilt under that
    # mask. Its keys are folded from the rovers' (`fold_in(..., 1)`), so the
    # rovers' key chains match a run without it.
    use_manager = config.use_poi_manager
    # Under `manager_masks_reward` the manager's mask also gates the reward
    # of collection's steps (a hidden POI pays nothing and keeps its budget).
    # Evaluation stays ungated.
    mask_reward = use_manager and config.manager_masks_reward
    if use_manager:
        mconfig = manager_lib.manager_config(config)
        v_observe = jax.vmap(env.observe)

    def _managed_obs(train_state, global_state, mask, env_state, rng, deterministic):
        """The manager's decision and the rovers' observation under it."""
        return manager_lib.observe_with_manager(
            train_state.manager, v_observe, global_state, mask, env_state, rng,
            deterministic,
        )

    def _avail(env_state):
        return _v_avail(env_state) if use_action_mask else None

    def _zero_done(h, done):
        """`insert`: the hidden states of an env whose episode ended are zeroed."""
        if not recurrent:
            return h
        keep = 1.0 - done.astype(jnp.float32)
        return h * keep.reshape(keep.shape + (1,) * (h.ndim - 1))

    # ------------------------------------------------------------------ init

    @jax.jit
    def init_fn(rng: jax.Array) -> RunnerState:
        rng, init_rng, reset_rng = jax.random.split(rng, 3)
        train_state = create_train_state(
            init_rng, config, actor_dim, critic_dim, action_dim, discrete, num_updates,
            n_critic_outputs=n_critic_outputs(env),
        )
        if use_manager:
            train_state = train_state._replace(
                manager=manager_lib.init_manager(
                    jax.random.fold_in(init_rng, 1), config, env, num_updates
                )
            )
        obs, env_state = v_reset(jax.random.split(reset_rng, config.n_envs))
        hidden = zero_hidden(config, (config.n_envs, n_agents))
        # The critic runs once per env, so it has one hidden state per env.
        critic_hidden = zero_hidden(config, (config.n_envs,))
        return RunnerState(
            train_state=train_state,
            rng=rng,
            env_state=env_state,
            obs=obs,
            actor_h=hidden,
            critic_h=critic_hidden,
            # warmup: the buffer's masks start as ones
            mask=jnp.ones((config.n_envs,)),
        )

    # ------------------------------------------------------------------ collect

    def _env_step(carry, _):
        train_state, env_state, obs, actor_h, critic_h, mask, rng = carry
        rng, action_rng, reset_rng = jax.random.split(rng, 3)

        global_state = _global_state(obs, env_state)
        if use_manager:
            obs, manager_out = _managed_obs(
                train_state, global_state, mask, env_state,
                jax.random.fold_in(action_rng, 1), deterministic=False,
            )
        # What the rovers' critic reads (and the buffer stores): the global
        # state, followed by the step's mask under `critic_sees_manager_mask`.
        critic_in = manager_lib.critic_input(
            config, global_state, manager_out[0] if use_manager else None
        )
        # What the rovers' actor reads (and the buffer stores): the observation,
        # followed by each agent's global state under `actor_sees_global_state`.
        actor_in = _actor_input(obs, env_state)
        action_mask = _avail(env_state)
        actions, log_probs, next_actor_h = actor_step(
            train_state.actor_ts.apply_fn,
            train_state.actor_ts.params,
            actor_in,
            actor_h,
            mask,
            action_rng,
            discrete,
            deterministic=False,
            action_mask=action_mask,
        )
        values, next_critic_h = critic_step(
            train_state.critic_ts.apply_fn,
            train_state.critic_ts.params,
            critic_in,
            critic_h,
            mask,
            n_agents,
        )

        # The manager's mask, when it gates the reward. Both learners' rewards
        # come from this step's info, so both train on the gated reward.
        step_args = (manager_out[0],) if mask_reward else ()
        next_obs, next_env_state, env_reward, terminated, truncated, info = v_step(
            env_state, actions, *step_args
        )
        team_reward = info["task_reward"]
        done = jnp.logical_or(terminated, truncated)
        # on-policy's buffer holds one reward per agent: the env's own per-agent
        # rewards, or the one team reward repeated for every agent.
        reward = training_reward(env_reward, per_agent)
        if reward.ndim == 1:
            reward = jnp.broadcast_to(reward[:, None], (config.n_envs, n_agents))
        if config.use_proper_time_limits:
            # Value the real successor BEFORE the restart below overwrites it,
            # continuing the episode (mask 1) from the advanced hidden state.
            next_value, _ = critic_step(
                train_state.critic_ts.apply_fn,
                train_state.critic_ts.params,
                _global_state(next_obs, next_env_state),
                next_critic_h,
                jnp.ones((config.n_envs,)),
                n_agents,
            )
            reward = reward + config.gamma * truncated[:, None] * denormalize_values(
                train_state.value_norm, next_value, config
            )

        next_obs, next_env_state = restart_done_envs(
            v_reset, reset_rng, config.n_envs, done, next_obs, next_env_state
        )

        transition = Transition(
            obs=actor_in,
            global_state=critic_in,
            actor_h=actor_h,
            critic_h=critic_h,
            mask=mask,
            action=actions,
            log_prob=log_probs,
            value=values,
            reward=reward,
            done=done,
            active_mask=info.get("active", jnp.ones((config.n_envs, n_agents))),
            action_mask=action_mask if use_action_mask else jnp.zeros(()),
            team_reward=team_reward,
        )
        carry = (
            train_state,
            next_env_state,
            next_obs,
            _zero_done(next_actor_h, done),
            _zero_done(next_critic_h, done),
            1.0 - done.astype(jnp.float32),
            rng,
        )
        if use_manager:
            poi_mask, m_log_prob, m_value = manager_out
            transition = (
                transition,
                manager_lib.manager_transition(
                    global_state, mask, poi_mask, m_log_prob, m_value, team_reward, done
                ),
            )
        return carry, transition

    @jax.jit
    def collect_fn(runner_state: RunnerState):
        rs = runner_state
        (_, env_state, obs, actor_h, critic_h, mask, rng), trajectory = jax.lax.scan(
            _env_step,
            (
                rs.train_state,
                rs.env_state,
                rs.obs,
                rs.actor_h,
                rs.critic_h,
                rs.mask,
                rs.rng,
            ),
            None,
            length=config.n_steps,
        )
        # `compute`: the bootstrap value of the step after the rollout.
        last_global_state = _global_state(obs, env_state)
        bootstrap_mask = None
        if config.critic_sees_manager_mask:
            # The manager has not chosen this state's mask yet (the next
            # rollout draws it), so V(s_T, mask) takes one draw from the
            # current manager: an unbiased estimate of E_mask[V(s_T, mask)].
            # fold_in does not advance `rng`, so every key chain is a run's
            # without the flag.
            bootstrap_mask, _, _ = manager_lib.manager_step(
                rs.train_state.manager, last_global_state, mask,
                jax.random.fold_in(rng, 2), deterministic=False,
            )
        last_value, _ = critic_step(
            rs.train_state.critic_ts.apply_fn,
            rs.train_state.critic_ts.params,
            manager_lib.critic_input(config, last_global_state, bootstrap_mask),
            critic_h,
            mask,
            n_agents,
        )
        # With the manager, the trajectory and the bootstrap value are
        # (rovers', manager's) pairs; the runner passes both through opaquely.
        rover_trajectory = trajectory[0] if use_manager else trajectory
        if use_manager:
            last_value = (
                last_value,
                manager_lib.manager_value(rs.train_state.manager, last_global_state, mask),
            )
        rollout_stats = {
            "mean_reward": rover_trajectory.team_reward.mean(),
            "episode_count": rover_trajectory.done.sum(),
        }
        new_state = rs._replace(
            rng=rng,
            env_state=env_state,
            obs=obs,
            actor_h=actor_h,
            critic_h=critic_h,
            mask=mask,
        )
        return new_state, trajectory, last_value, rollout_stats

    # ------------------------------------------------------------------ update

    @jax.jit
    def update_fn(runner_state: RunnerState, trajectory, last_value):
        rng, update_rng = jax.random.split(runner_state.rng)
        if use_manager:
            trajectory, manager_trajectory = trajectory
            last_value, manager_last_value = last_value
        train_state, losses = ppo_update(
            runner_state.train_state,
            update_rng,
            trajectory,
            last_value,
            config,
            discrete,
        )
        if use_manager:
            # The manager's own PPO update, on the same rollout.
            manager, manager_losses = ppo_update(
                runner_state.train_state.manager,
                jax.random.fold_in(update_rng, 1),
                manager_trajectory,
                manager_last_value,
                mconfig,
                True,
                multi_binary=True,
            )
            train_state = train_state._replace(manager=manager)
            losses = {
                **losses,
                **{f"manager_{key}": value for key, value in manager_losses.items()},
                "manager_pois_shown": manager_lib.pois_shown(manager_trajectory),
            }
        return runner_state._replace(train_state=train_state, rng=rng), losses

    # ------------------------------------------------------------------ eval

    def _eval_act(train_state, hidden, obs, env_state):
        # One episode per env and no restarts, so the mask is always 1.
        if use_manager:
            # The manager's most likely mask, then the rovers act on it. The
            # mask hides only from the observation here, even under
            # `manager_masks_reward`: evaluation is ungated by design, so
            # `reward` compares with runs without the gate.
            obs, _ = _managed_obs(
                train_state,
                _global_state(obs, env_state),
                jnp.ones((obs.shape[0],)),
                env_state,
                jax.random.PRNGKey(0),
                deterministic=True,
            )
        actions, _, hidden = actor_step(
            train_state.actor_ts.apply_fn,
            train_state.actor_ts.params,
            _actor_input(obs, env_state),
            hidden,
            jnp.ones((obs.shape[0],)),
            jax.random.PRNGKey(0),
            discrete,
            deterministic=True,
            action_mask=_avail(env_state),
        )
        return hidden, actions

    eval_fn = make_eval_fn(
        env,
        config.n_eval_episodes,
        EvalPolicy(
            init=lambda train_state, n: zero_hidden(config, (n, n_agents)),
            act=_eval_act,
        ),
    )

    return init_fn, collect_fn, update_fn, eval_fn, num_updates
