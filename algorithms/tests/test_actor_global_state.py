"""`actor_sees_global_state`: the rovers' actor reads the env's global state.

Each rover's input is its own observation followed by its own copy of the
global state (`env.agent_global_state`, its own position first). CPU,
untrained networks.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from algorithms.rmappo_jax.mappo import zero_hidden
from algorithms.rmappo_jax.run import ManagedViewPolicy, RecurrentViewPolicy
from algorithms.rmappo_jax.trainer import (
    actor_input_dim,
    actor_step,
    make_train,
    validate,
)
from algorithms.rmappo_jax.types import RMAPPOConfig
from environments.rover.config import load_rover_env
from environments.rover.rollout import rollout_view_policy


@pytest.fixture(autouse=True)
def _run_on_cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def _config(**overrides):
    return RMAPPOConfig(**{
        "actor_sees_global_state": True, "use_recurrent_policy": True,
        "n_envs": 2, "n_steps": 6, "n_total_steps": 12, "n_epochs": 1,
        "n_minibatches": 1, "data_chunk_length": 3, "hidden_size": 8,
        "n_eval_episodes": 2, **overrides,
    })


def _first_kernel_input_widths(params):
    return {x.shape[0] for x in jax.tree.leaves(params) if x.ndim == 2}


# ------------------------------------------------------------------ the env


def test_agent_global_state_puts_each_rovers_position_first():
    env = load_rover_env("rover_3a_4poi_c2_implicit_20x20_gs")
    _, state = env.reset(jax.random.PRNGKey(3))
    global_state = np.asarray(env.global_state(state))
    agent_global_state = np.asarray(env.agent_global_state(state))
    n, gs_dim = env.n_agents, env.global_state_dim
    assert agent_global_state.shape == (n, gs_dim)
    positions = global_state[: 2 * n].reshape(n, 2)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        np.testing.assert_array_equal(agent_global_state[i, :2], positions[i])
        np.testing.assert_array_equal(
            agent_global_state[i, 2: 2 * n], positions[others].reshape(-1)
        )
        # The POI block is the global state's, unchanged.
        np.testing.assert_array_equal(
            agent_global_state[i, 2 * n:], global_state[2 * n:]
        )
    # Rovers spawn apart, so the rows differ: each rover's own copy.
    assert not np.array_equal(agent_global_state[0], agent_global_state[1])

    # One rover: its copy is the global state itself.
    lone = load_rover_env("rover_1a_3poi_c1_implicit012_gs")
    _, state = lone.reset(jax.random.PRNGKey(0))
    np.testing.assert_array_equal(
        lone.agent_global_state(state)[0], lone.global_state(state)
    )
    # Published only under `global_state: true`, like `global_state`.
    assert not hasattr(load_rover_env("rover_2a_3poi_c2_implicit"), "agent_global_state")


def test_actor_sees_global_state_needs_the_global_state():
    config = _config()
    with pytest.raises(ValueError, match="env.global_state: true"):
        validate(config, load_rover_env("rover_2a_3poi_c2_implicit"))
    validate(config, load_rover_env("rover_2a_3poi_c2_implicit_gs"))


# --------------------------------------------------------------- training


@pytest.mark.parametrize("recurrent", [False, True], ids=["mappo_mlp", "rmappo"])
@pytest.mark.parametrize("manager", [False, True], ids=["no_manager", "manager"])
@pytest.mark.parametrize("sees_gs", [False, True], ids=["obs", "obs+global_state"])
def test_the_rovers_actor_reads_its_global_state(sees_gs, manager, recurrent):
    """The actor's input layer is `obs_dim + gs_dim` wide under the flag, and
    collection stores each agent's (masked, with a manager) observation
    followed by its own global state; the update re-evaluates the actor on that
    stored input (first-minibatch ratio 1) and evaluation runs. The flag off
    is the negative control."""
    env = load_rover_env("rover_2a_3poi_c2_implicit_gs", overrides=["env.max_steps=5"])
    config = _config(
        actor_sees_global_state=sees_gs, use_poi_manager=manager,
        use_recurrent_policy=recurrent,
    )
    obs_dim, gs_dim = env.observation_dim, env.global_state_dim
    width = obs_dim + gs_dim if sees_gs else obs_dim
    assert actor_input_dim(config, env) == width

    init_fn, collect_fn, update_fn, eval_fn, _ = make_train(config, env)
    state = init_fn(jax.random.PRNGKey(0))
    assert width in _first_kernel_input_widths(state.train_state.actor_ts.params)
    assert (obs_dim + gs_dim if not sees_gs else obs_dim) not in (
        _first_kernel_input_widths(state.train_state.actor_ts.params)
    )

    after, trajectory, last_value, _ = collect_fn(state)
    rover_traj = trajectory[0] if manager else trajectory
    assert rover_traj.obs.shape == (config.n_steps, config.n_envs, env.n_agents, width)

    # The first stored step, rebuilt from the state the rollout started in.
    sensed = state.obs
    if manager:
        poi_mask = trajectory[1].action[0, :, 0, :]
        sensed = jax.vmap(env.observe)(state.env_state, poi_mask)
    # Jitted inside the rollout and eager here, so to rounding.
    np.testing.assert_allclose(
        rover_traj.obs[0, ..., :obs_dim], sensed, rtol=1e-6, atol=1e-7
    )
    if sees_gs:
        np.testing.assert_array_equal(
            rover_traj.obs[0, ..., obs_dim:],
            jax.vmap(env.agent_global_state)(state.env_state),
        )

    updated, losses = update_fn(after, trajectory, last_value)
    assert all(np.isfinite(float(v)) for v in losses.values())
    np.testing.assert_allclose(losses["ratio"], 1.0, atol=2e-6)
    assert np.isfinite(float(eval_fn(updated.train_state, jax.random.PRNGKey(1))["reward"]))


def test_the_actor_input_carries_what_the_observation_does_not():
    """The point of the flag. Two states that differ only in one POI's
    budget give the rovers the same observation (a used-up POI is sensed like
    a live one), but different global states: with the flag the actor acts
    differently, without it identically (the negative control)."""
    env = load_rover_env("rover_2a_3poi_c2_implicit_gs")
    _, state = env.reset(jax.random.PRNGKey(5))
    used_up = dataclasses.replace(state, pois=dataclasses.replace(
        state.pois, remaining=state.pois.remaining.at[1].set(0.0)
    ))
    np.testing.assert_array_equal(env.observe(state), env.observe(used_up))

    for sees_gs in (False, True):
        config = _config(actor_sees_global_state=sees_gs, n_envs=1)
        ts = make_train(config, env)[0](jax.random.PRNGKey(0)).train_state
        actions = [
            RecurrentViewPolicy(ts, env, config)(env.observe(s), state=s)
            for s in (state, used_up)
        ]
        if sees_gs:
            assert not np.array_equal(actions[0], actions[1])
        else:
            np.testing.assert_array_equal(actions[0], actions[1])


# ------------------------------------------------------------------- view


@pytest.mark.parametrize("manager", [False, True], ids=["rmappo", "rmappo_manager"])
def test_view_policy_reads_the_global_state(manager):
    """`view()`'s policy against an independent host loop through the actor's
    apply function on concat(observation, the agent's global state); with a
    manager, the observation is the masked one (POI 1 hidden on every step)
    while the global state still shows every POI."""
    env = load_rover_env("rover_2a_3poi_c2_implicit_gs", overrides=["env.max_steps=6"])
    config = _config(use_poi_manager=manager, n_envs=1)
    ts = make_train(config, env)[0](jax.random.PRNGKey(0)).train_state
    mask = jnp.asarray([True, False, True])
    if manager:
        head = ts.manager.actor_ts.params["params"]["action_out"]
        params = {**ts.manager.actor_ts.params, "params": {
            **ts.manager.actor_ts.params["params"],
            "action_out": {**head, "bias": jnp.asarray([20.0, -20.0, 20.0])},
        }}
        ts = ts._replace(manager=ts.manager._replace(
            actor_ts=ts.manager.actor_ts.replace(params=params)
        ))
    policy = (ManagedViewPolicy if manager else RecurrentViewPolicy)(ts, env, config)
    key = jax.random.PRNGKey(4)
    traj = rollout_view_policy(env, policy, key)

    obs, state = env.reset(key)
    hidden = zero_hidden(config, (1, env.n_agents))
    for t in range(traj.actions.shape[0]):
        sensed = env.observe(state, mask) if manager else obs
        actor_in = jnp.concatenate([sensed, env.agent_global_state(state)], -1)
        action, _, hidden = actor_step(
            ts.actor_ts.apply_fn, ts.actor_ts.params, actor_in[None], hidden,
            jnp.ones((1,)), jax.random.PRNGKey(0), False, deterministic=True,
        )
        np.testing.assert_allclose(traj.actions[t], action[0], atol=1e-6)
        obs, state, _, _, _, _ = env.step(state, action[0])

    # Without the env state the actor's input cannot be built.
    with pytest.raises(ValueError, match="actor_sees_global_state"):
        RecurrentViewPolicy(ts, env, config)(obs)
