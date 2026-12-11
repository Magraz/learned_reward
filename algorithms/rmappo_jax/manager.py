"""Learned POI manager for `rmappo_jax` (not part of on-policy).

The mask covers the env's targets (`env.n_targets` of them): the POIs on the
rover, the enemies on SMAX. "POI" below means a target; on SMAX, "the rovers"
are the allies. The env side of the interface:
- `n_targets`: the mask's width;
- `observe(state, mask)`: the observation with every target the mask does not
  show hidden (rover: the POI is not sensed; SMAX: the enemy's block of every
  ally's observation is zeroed, as for an enemy out of sight);
- `target_mask_gates_reward`: whether `step(state, actions, mask)` can gate
  what the agents are paid by it (rover: yes; SMAX: no, so
  `manager_masks_reward` is rejected there).

Every step, before the rovers act, the manager reads the env's global state
(rover `env.global_state: true`: rover positions, POI positions, POI remaining
budgets; SMAX: its world state, always published) and draws a binary mask over
the targets, from one independent Bernoulli per target. One key per thing the
mask acts on, each on its own:
- `manager_masks_observation` (default on): the POIs it does not show are
  hidden from every rover, through `env.observe(state, poi_mask)`. By itself
  it changes only what the rovers sense; a hidden POI still pays.
- `manager_masks_reward`: during training the mask gates what the rovers are
  paid (`env.step(state, actions, poi_mask)`): a hidden POI's payout is left
  out of their reward. The world is not masked: the POI still pays into the
  team reward G and drains its budget, and the manager trains on G, so it
  cannot raise its own return by masking. Evaluation and `view()` stay
  ungated.
With both, the rovers sense and are paid only by the POIs shown. With the
reward key alone, they sense every POI and are paid only by the shown ones.
Under `critic_sees_manager_mask` the rovers' critic reads the step's mask
after the global state, V(s, mask) (`critic_input`); the manager's own critic
reads the global state alone.

It is trained alongside the rovers, from the same rollouts, on the team reward,
with this stack's own PPO update (`mappo.ppo_update`): the manager is one
feedforward "agent" per env whose observation is the global state, with its
own actor, critic, Adams and ValueNorm, and every other setting the rovers'
(learning rates, epochs, clip, entropy, gamma, lambda, network size).

At initialization each POI's logit has bias `manager_init_bias`, so its show
probability starts near sigmoid(3) = 0.95 at the default 3.0 (all 3 POIs are
shown with probability about 0.86). The actor's output width is linear in the
number of POIs; no table of all possible masks is needed.

`manager_action_resolution` sets when the manager decides and what it learns
from. Everything above is `"per_step"` (the default). `"per_update"` is a
teacher in the sense of teacher-student curriculum learning (Matiisen et al.
2017):
- a context-free bandit, one Bernoulli logit per POI and no input
  (`ProgressManagerState`);
- one mask per PPO update (`draw_update_mask`), applied to every env and step
  of that update's rollout, through the same two keys;
- rewarded by the rovers' learning progress: the deterministic evaluation
  return on the true task after their update minus before it, from the same
  spawns. That is the effect a reward-only mask actually has (on what the
  rovers learn), which a per-step return never credits;
- trained by REINFORCE against a bias-corrected moving average of the earlier
  updates' progress (`progress_manager_update`).
Evaluation and `view()` never use it.
"""

import dataclasses

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from algorithms.mappo_jax.trainer import global_state_dim
from algorithms.rmappo_jax.mappo import RMAPPOTrainState, create_train_state
from algorithms.rmappo_jax.network import evaluate_bernoulli, sample_bernoulli
from algorithms.rmappo_jax.types import RMAPPOConfig, Transition

# `manager_action_resolution`'s values: when the manager decides.
RESOLUTIONS = ("per_step", "per_update")


def manager_config(config: RMAPPOConfig) -> RMAPPOConfig:
    """The rovers' config with a feedforward network (training chunks of 1)."""
    return dataclasses.replace(config, use_recurrent_policy=False)


def is_per_update(config: RMAPPOConfig) -> bool:
    """Whether the manager is the per-update bandit
    (`manager_action_resolution: per_update`); the one definition."""
    return config.manager_action_resolution == "per_update"


def validate_manager(config: RMAPPOConfig, env):
    """Reject an env or config the manager cannot run on (the resolution's
    value is checked in `trainer.validate`, with or without a manager)."""
    # The per-step manager reads the global state; the per-update bandit
    # reads nothing.
    if not is_per_update(config) and not hasattr(env, "global_state"):
        raise ValueError(
            "use_poi_manager needs the env's global state: set "
            "`env.global_state: true` (rover) in the env group (SMAX always "
            "publishes it)"
        )
    if getattr(env, "n_targets", None) is None or not hasattr(env, "observe"):
        raise ValueError(
            "use_poi_manager needs an env whose mask has targets: POIs (rover) "
            "or enemies (SMAX)"
        )
    if config.manager_masks_reward and not getattr(env, "target_mask_gates_reward", False):
        raise ValueError(
            "manager_masks_reward gates the reward by the manager's mask; this "
            "env's step cannot (SMAX: the mask acts on the observation only)"
        )
    if config.use_proper_time_limits:
        raise NotImplementedError(
            "use_poi_manager with use_proper_time_limits is not implemented"
        )
    if not (config.manager_masks_observation or config.manager_masks_reward):
        raise ValueError(
            "the POI manager's mask acts on nothing: set "
            "manager_masks_observation and/or manager_masks_reward"
        )


def critic_input_dim(config: RMAPPOConfig, env) -> int:
    """Width of the rovers' critic input: the global state's, plus one column
    per POI when the critic reads the manager's mask
    (`critic_sees_manager_mask`)."""
    extra = env.n_targets if config.critic_sees_manager_mask else 0
    return global_state_dim(env) + extra


def critic_input(config: RMAPPOConfig, global_state, poi_mask):
    """The rovers' critic input `(B, critic_input_dim)`: the global state
    `(B, gs_dim)`, followed under `critic_sees_manager_mask` by the manager's
    mask of the step `(B, P)` as 0/1 floats, V(s, mask). The one definition
    shared by collection, the rollout's bootstrap value and `view()`'s value
    maps. Without the flag the global state is returned unchanged."""
    if not config.critic_sees_manager_mask:
        return global_state
    if poi_mask is None:
        raise ValueError(
            "this critic reads the POI manager's mask (critic_sees_manager_mask): "
            "pass the mask of the step"
        )
    return jnp.concatenate(
        [global_state, jnp.asarray(poi_mask).astype(global_state.dtype)], axis=-1
    )


def init_manager(rng, config: RMAPPOConfig, env, num_updates: int) -> RMAPPOTrainState:
    """The manager's networks, optimizers and ValueNorm, its head biased
    toward showing POIs (`manager_init_bias` on each Bernoulli logit)."""
    n_pois = env.n_targets
    gs_dim = global_state_dim(env)
    state = create_train_state(
        rng, manager_config(config), gs_dim, gs_dim, n_pois, True, num_updates,
        n_critic_outputs=1,
    )
    params = state.actor_ts.params
    head = {
        **params["params"]["action_out"],
        "bias": jnp.full((n_pois,), config.manager_init_bias, dtype=jnp.float32),
    }
    params = {**params, "params": {**params["params"], "action_out": head}}
    # A fresh TrainState so the optimizer state matches the new params tree;
    # Adam's initial state does not depend on the parameter values.
    actor_ts = TrainState.create(
        apply_fn=state.actor_ts.apply_fn, params=params, tx=state.actor_ts.tx
    )
    return state._replace(actor_ts=actor_ts)


def manager_value(manager: RMAPPOTrainState, global_state, episode_mask):
    """`(B, 1)` normalized value of each env's global state `(B, gs_dim)`."""
    value, _ = manager.critic_ts.apply_fn(
        manager.critic_ts.params, global_state, jnp.zeros(()), episode_mask
    )
    return value


def manager_step(
    manager: RMAPPOTrainState, global_state, episode_mask, rng, deterministic
):
    """One decision per env from its global state `(B, gs_dim)`.

    Returns `(poi_mask (B, P), log_prob (B,), value (B, 1))`;
    `deterministic` shows each POI whose logit is nonnegative (evaluation).
    """
    logits, _ = manager.actor_ts.apply_fn(
        manager.actor_ts.params, global_state, jnp.zeros(()), episode_mask
    )
    poi_mask, log_prob = sample_bernoulli(rng, logits, deterministic)
    value = manager_value(manager, global_state, episode_mask)
    return poi_mask, log_prob, value


def masked_observation(v_observe, env_state, obs, poi_mask, mask_observation):
    """What the rovers sense under a manager's mask `(B, P)`: the observation
    rebuilt under it by `v_observe` (the env's `observe` vmapped over the `B`
    envs of `env_state`) when `mask_observation` (`manager_masks_observation`),
    otherwise `obs`, the env's own observation of `env_state`, unchanged. The
    one rule, shared by both resolutions."""
    return v_observe(env_state, poi_mask) if mask_observation else obs


def observe_with_manager(
    manager: RMAPPOTrainState, v_observe, global_state, episode_mask, env_state,
    obs, rng, deterministic, mask_observation=True,
):
    """The per-step manager's decision and the rovers' observation under it.

    The one definition of the step order, shared by collection, evaluation and
    `view()`: the manager reads each env's global state `(B, gs_dim)`, picks a
    mask, and the rovers sense `masked_observation` (`obs`, the unmasked
    observation of `env_state`, when `mask_observation` is off). The manager
    decides either way, so the key use and its transition do not depend on
    `mask_observation`.

    Returns `(obs (B, n_agents, obs_dim), (poi_mask (B, P), log_prob (B,),
    value (B, 1)))`.
    """
    poi_mask, log_prob, value = manager_step(
        manager, global_state, episode_mask, rng, deterministic
    )
    obs = masked_observation(v_observe, env_state, obs, poi_mask, mask_observation)
    return obs, (poi_mask, log_prob, value)


def manager_transition(
    global_state, episode_mask, poi_mask, log_prob, value, team_reward, done
) -> Transition:
    """The manager's step as a `Transition` with one agent per env, which
    `mappo.ppo_update` trains like the rovers' (feedforward placeholders for
    the hidden states, no action mask). It is paid the team reward."""
    ones = jnp.ones((global_state.shape[0], 1))
    return Transition(
        obs=global_state[:, None, :],
        global_state=global_state,
        actor_h=jnp.zeros(()),
        critic_h=jnp.zeros(()),
        mask=episode_mask,
        action=poi_mask[:, None, :],
        log_prob=log_prob[:, None],
        value=value,
        reward=team_reward[:, None],
        done=done,
        active_mask=ones,
        action_mask=jnp.zeros(()),
        team_reward=team_reward,
    )


def pois_shown(manager_trajectory: Transition) -> jax.Array:
    """Mean number of POIs the manager showed per step over a rollout."""
    return manager_trajectory.action.sum(axis=-1).mean()


# ------------------------------------------------- the per-update bandit


class ProgressManagerState(NamedTuple):
    """The per-update manager (`manager_action_resolution: per_update`).

    `logits_ts`: a `TrainState` whose params are `{"logits": (P,)}`, one
    Bernoulli show logit per POI (no input), with its own Adam
    (`manager_update_lr`). `baseline_sum` / `baseline_weight`: a bias-corrected
    moving average of the earlier updates' progress, `sum / weight`, with
    `weight = 1 - decay^n` after n updates (0 before the first).
    """

    logits_ts: TrainState
    baseline_sum: jax.Array
    baseline_weight: jax.Array


def init_progress_manager(config: RMAPPOConfig, env) -> ProgressManagerState:
    """Every logit at `manager_init_bias` (sigmoid(3) = 0.95 shown at 3.0)."""
    logits = jnp.full((env.n_targets,), config.manager_init_bias, dtype=jnp.float32)
    logits_ts = TrainState.create(
        apply_fn=None, params={"logits": logits},
        tx=optax.adam(config.manager_update_lr),
    )
    zero = jnp.zeros((), jnp.float32)
    return ProgressManagerState(logits_ts, zero, zero)


def update_logits(manager: ProgressManagerState) -> jax.Array:
    """The bandit's `(P,)` show logits."""
    return manager.logits_ts.params["logits"]


def draw_update_mask(manager: ProgressManagerState, rng, deterministic=False):
    """One mask for a whole update: `(mask (P,) bool, log_prob ())`.
    Deterministic, a POI is shown when its logit is nonnegative."""
    return sample_bernoulli(rng, update_logits(manager), deterministic)


def progress_manager_update(
    manager: ProgressManagerState, mask, progress, config: RMAPPOConfig
):
    """One bandit step after a rovers' update: REINFORCE on that update's mask.

    `progress` is the rovers' learning progress the mask was followed by.
    The advantage is `progress - b`, b the bias-corrected moving average of
    the earlier updates' progress (`manager_progress_baseline_decay`); at the
    first update b is `progress` itself, so the advantage is 0. The loss is
    `-advantage * log pi(mask) - ent_coef * H(pi)`, one Adam step on the
    logits; then `progress` is folded into the average.

    Returns `(manager, metrics)`; every metric is a scalar, named without the
    `manager_` prefix the trainer adds.
    """
    progress = jnp.asarray(progress, jnp.float32)
    # The probabilities the mask was drawn from, logged beside its bits.
    show_prob = jax.nn.sigmoid(update_logits(manager))
    first = manager.baseline_weight <= 0.0
    baseline = jnp.where(
        first, progress, manager.baseline_sum / jnp.maximum(manager.baseline_weight, 1e-12)
    )
    advantage = jax.lax.stop_gradient(progress - baseline)

    def loss_fn(params):
        log_prob, entropy = evaluate_bernoulli(params["logits"], mask)
        return -(advantage * log_prob) - config.ent_coef * entropy, entropy

    (loss, entropy), grads = jax.value_and_grad(loss_fn, has_aux=True)(
        manager.logits_ts.params
    )
    logits_ts = manager.logits_ts.apply_gradients(grads=grads)
    decay = config.manager_progress_baseline_decay
    manager = ProgressManagerState(
        logits_ts,
        decay * manager.baseline_sum + (1.0 - decay) * progress,
        decay * manager.baseline_weight + (1.0 - decay),
    )
    metrics = {
        "progress": progress,
        "progress_baseline": baseline,
        "advantage": advantage,
        "loss": loss,
        "dist_entropy": entropy,
        "pois_shown": jnp.asarray(mask, jnp.float32).sum(),
        **{f"show_prob_{k}": show_prob[k] for k in range(show_prob.shape[0])},
        **{
            f"shown_{k}": jnp.asarray(mask[k], jnp.float32)
            for k in range(show_prob.shape[0])
        },
    }
    return manager, metrics
