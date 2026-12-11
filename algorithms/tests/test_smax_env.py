"""Tests for the SMAX env (environments/smax).

Unit tests check one property each of ``SMAXEnv`` or its config builder. Most
read one batch of random legal play on map 3m (the ``episode`` fixture),
stepped through ``SMAXEnv`` and through jaxmarl's own env with the same keys
and actions. The integration test builds every ``smax_*`` group through Hydra
and plays it to the end.

Pinned to CPU, like the rover tests: the env is small, and sharing a GPU with a
training job turns OOM errors into failures that read like assertion errors.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxmarl.environments.smax import HeuristicEnemySMAX, map_name_to_scenario

from algorithms.mappo_jax.trainer import restart_done_envs
from environments.smax import SMAXEnv
from environments.smax.config import list_variants, load_env_config, make_smax_env
from environments.smax.rollout import (
    attack_if_possible,
    random_episodes,
    random_legal_actions,
)

N_ENVS = 8
# The manager's mask that hides enemy 1 of 3m's 3 (`SMAXEnv.observe`).
HIDE_ENEMY_1 = jnp.array([True, False, True])


@pytest.fixture(autouse=True, scope="module")
def _run_on_cpu():
    # Module scope, so the module-scoped fixtures below also run on the CPU.
    with jax.default_device(jax.devices("cpu")[0]):
        yield


@pytest.fixture(scope="module")
def env():
    return SMAXEnv("3m")


@pytest.fixture(scope="module")
def episode(env):
    """``N_ENVS`` episodes of random legal play, ``max_steps`` steps each.

    The same actions also step jaxmarl's ``HeuristicEnemySMAX``, built with
    SMAX's defaults (which ``SMAXEnv``'s mirror) and ``max_steps - 1`` (see
    ``SMAXEnv.__init__``), and fed the keys ``SMAXEnv`` derives from its own.
    Envs are not reset when an episode ends. Arrays have leading axes
    ``(env, step)``. Each step also records ``SMAXEnv.observe`` of the state
    it reached: unmasked, with every enemy shown, and with enemy 1 hidden.
    """
    raw = HeuristicEnemySMAX(
        scenario=map_name_to_scenario("3m"), max_steps=env.max_steps - 1
    )
    n = env.n_agents

    def stack(per_agent):
        return jnp.stack([per_agent[a] for a in raw.agents])

    def run(key):
        reset_key, action_key = jax.random.split(key)
        obs, state = env.reset(reset_key)
        raw_reset_key, raw_key = jax.random.split(reset_key)  # as SMAXEnv.reset
        raw_obs, raw_state = raw.reset(raw_reset_key)

        def body(carry, k):
            state, raw_state, raw_key = carry
            mask = env.avail_actions(state)
            alive_before = raw_state.state.unit_alive[:n]
            actions = random_legal_actions(env, k, state)
            obs, state, reward, terminated, truncated, info = env.step(state, actions)
            step_key, raw_key = jax.random.split(raw_key)  # as SMAXEnv.step
            raw_obs, raw_state, raw_rewards, raw_dones, _ = raw.step_env(
                step_key, raw_state, {a: actions[i] for i, a in enumerate(raw.agents)}
            )
            alive = raw_state.state.unit_alive
            out = {
                "obs": obs,
                "raw_obs": stack(raw_obs),
                "world_state": env.global_state(state),
                "raw_world_state": raw_obs["world_state"],
                "reward": reward,
                "raw_reward": stack(raw_rewards),
                "terminated": terminated,
                "truncated": truncated,
                "raw_done": raw_dones["__all__"],
                "task_reward": info["task_reward"],
                "active": info["active"],
                "won_episode": info["won_episode"],
                "mask": mask,
                "actions": actions,
                "alive_before": alive_before,
                "allies_alive": alive[:n],
                "enemies_alive": alive[n:],
                "observed": env.observe(state),
                "observed_all_shown": env.observe(state, jnp.ones(env.n_enemies, bool)),
                "observed_hide_1": env.observe(state, HIDE_ENEMY_1),
                "positions": state.env_state.state.unit_positions,
                "sight": raw.unit_type_sight_ranges[state.env_state.state.unit_types],
            }
            return (state, raw_state, raw_key), out

        _, out = jax.lax.scan(
            body, (state, raw_state, raw_key), jax.random.split(action_key, env.max_steps)
        )
        out["reset_obs"], out["raw_reset_obs"] = obs, stack(raw_obs)
        out["reset_observed"] = env.observe(state)
        out["reset_world_state"] = env.global_state(state)
        out["raw_reset_world_state"] = raw_obs["world_state"]
        return out

    out = jax.jit(jax.vmap(run))(jax.random.split(jax.random.PRNGKey(0), N_ENVS))
    return {k: np.asarray(v) for k, v in out.items()}


# ------------------------------------------------------------------ unit


def test_interface_widths_and_shapes(env, episode):
    # The widths of jaxmarl >= 0.2.0. A narrower observation (65 at 3m) is
    # jaxmarl 0.0.2, which trains without an error on different features
    # (pyproject.toml's pin).
    assert (env.n_agents, env.n_enemies) == (3, 3)
    assert (env.observation_dim, env.global_state_dim, env.action_dim) == (75, 72, 8)
    assert env.discrete and env.stop_action == 4 and env.max_steps == 100
    assert env.per_agent_rewards is False and env.reward_mode == "shared_reward"

    t = env.max_steps
    assert episode["obs"].shape == (N_ENVS, t, 3, 75)
    assert episode["world_state"].shape == (N_ENVS, t, 72)
    assert episode["mask"].shape == (N_ENVS, t, 3, 8)
    assert episode["reward"].shape == (N_ENVS, t, 3)
    assert episode["terminated"].dtype == bool and episode["truncated"].dtype == bool
    # One team reward, paid to every ally.
    np.testing.assert_array_equal(episode["reward"], episode["reward"][..., :1].repeat(3, -1))
    np.testing.assert_array_equal(episode["task_reward"], episode["reward"][..., 0])


def test_matches_jaxmarl_step_for_step(episode):
    assert episode["raw_done"].any(), "no episode ended: the comparison covers no end"
    for ours, theirs in (
        ("reset_obs", "raw_reset_obs"),
        ("reset_world_state", "raw_reset_world_state"),
        ("obs", "raw_obs"),
        ("world_state", "raw_world_state"),
        ("reward", "raw_reward"),
    ):
        np.testing.assert_allclose(episode[ours], episode[theirs], rtol=0, atol=1e-6, err_msg=ours)
    np.testing.assert_array_equal(
        episode["terminated"] | episode["truncated"], episode["raw_done"]
    )


def test_observe_recomputes_what_reset_and_step_return(episode):
    """The manager rebuilds the allies' observation from the state
    (`SMAXEnv.observe`), so unmasked it must be the observation the env
    returned."""
    np.testing.assert_array_equal(episode["reset_observed"], episode["reset_obs"])
    np.testing.assert_array_equal(episode["observed"], episode["obs"])


def test_a_hidden_enemy_reads_as_out_of_sight(env, episode):
    """Hiding enemy 1 zeroes its block of every ally's observation, SMAX's
    encoding of an enemy out of sight, and leaves every other column. The
    block is located from jaxmarl's layout (13 features per other unit, the
    2 other allies first) and checked against the units' positions: where
    the enemy is in sight, its relative position is the block's features 1-2."""
    assert env.n_targets == env.n_enemies == 3
    assert env.target_mask_gates_reward is False
    n = env.n_agents
    block = slice((n - 1 + 1) * 13, (n - 1 + 2) * 13)
    obs, hidden = episode["obs"], episode["observed_hide_1"]

    seen = np.abs(obs[..., block]).sum(-1) > 0  # (env, step, ally)
    # Negative control: enemy 1 is in sight on some steps, so hiding it
    # changes what the allies observe.
    assert seen.any()
    enemy_1 = episode["positions"][:, :, None, n + 1]
    allies = episode["positions"][:, :, :n]
    relative = (enemy_1 - allies) / episode["sight"][:, :, :n, None]
    np.testing.assert_allclose(obs[..., block][..., 1:3][seen], relative[seen], atol=1e-5)

    np.testing.assert_array_equal(hidden[..., block], 0.0)
    rest = np.ones(env.observation_dim, dtype=bool)
    rest[block] = False
    np.testing.assert_array_equal(hidden[..., rest], obs[..., rest])
    # Showing every enemy hides nothing.
    np.testing.assert_array_equal(episode["observed_all_shown"], obs)


def test_terminated_means_a_team_died_and_never_with_truncated(episode):
    terminated, truncated = episode["terminated"], episode["truncated"]
    assert terminated.any()
    assert not (terminated & truncated).any()
    team_dead = ~episode["allies_alive"].any(-1) | ~episode["enemies_alive"].any(-1)
    np.testing.assert_array_equal(terminated, team_dead)


def test_time_limit_truncates_on_step_max_steps():
    # Enemies that never shoot, allies that stop, no deadly walls: nobody
    # dies, so only the time limit can end the episode.
    env = SMAXEnv("3m", max_steps=20, enemy_shoots=False, walls_cause_death=False)
    _, state = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(1), 4))
    stop = jnp.full((4, env.n_agents), env.stop_action)

    def body(state, _):
        _, state, reward, terminated, truncated, _ = jax.vmap(env.step)(state, stop)
        return state, (reward, terminated, truncated)

    _, (reward, terminated, truncated) = jax.lax.scan(body, state, None, 20)
    assert not terminated.any() and not reward.any()
    # Steps 1..19 run on; step 20 truncates in every env.
    assert not truncated[:19].any() and truncated[19].all()


def test_won_episode_marks_a_win():
    # Enemies that never shoot, allies that attack whenever an attack is legal.
    env = SMAXEnv("3m", enemy_shoots=False, walls_cause_death=False)
    _, state = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(2), 4))

    def body(state, _):
        actions = jax.vmap(lambda s: attack_if_possible(env, s))(state)
        _, state, reward, terminated, _, info = jax.vmap(env.step)(state, actions)
        return state, (reward[:, 0], terminated, info["won_episode"])

    _, (reward, terminated, won) = jax.lax.scan(body, state, None, env.max_steps)
    reward, terminated, won = map(np.asarray, (reward, terminated, won))
    end = terminated.argmax(0)
    assert terminated.any(0).all(), "an env did not win within max_steps"
    for i, t in enumerate(end):
        assert won[t, i] == 1.0 and not won[:t, i].any()
        # Every enemy's full health (1.0 for the team) plus the win bonus (1.0).
        np.testing.assert_allclose(reward[: t + 1, i].sum(), 2.0, atol=1e-5)


def test_avail_actions_are_legal_and_dead_allies_only_stop(env, episode):
    mask, actions, alive = episode["mask"], episode["actions"], episode["alive_before"]
    assert set(np.unique(mask)) <= {0.0, 1.0}
    assert mask.sum(-1).min() >= 1
    chosen = np.take_along_axis(mask, actions[..., None], -1)[..., 0]
    assert (chosen == 1).all()
    assert (~alive).any(), "no ally died: the dead-ally check is empty"
    stop_only = np.eye(env.action_dim)[env.stop_action]
    np.testing.assert_array_equal(mask[~alive], np.broadcast_to(stop_only, mask[~alive].shape))


def test_active_marks_allies_alive_before_the_step(episode):
    np.testing.assert_array_equal(episode["active"], episode["alive_before"].astype(np.float32))
    assert (episode["active"] != episode["allies_alive"]).any(), (
        "no ally died during a step: active cannot be told from post-step alive"
    )


def test_reset_and_step_give_states_of_the_same_types(env):
    # A jitted collector carries the state from one call to the next: a type
    # that changes after a step (a weakly typed leaf at reset) compiles it twice.
    _, state = env.reset(jax.random.PRNGKey(0))
    _, next_state, *_ = env.step(state, jnp.full((env.n_agents,), env.stop_action))

    def types(s):
        return [(x.dtype, x.shape, x.weak_type) for x in jax.tree.leaves(s)]

    assert types(state) == types(next_state)


def test_collectors_restart_a_finished_env(env):
    # The JAX collectors' restart (a tree.map select over the whole state).
    n = 4
    v_reset = jax.vmap(env.reset)
    obs, state = v_reset(jax.random.split(jax.random.PRNGKey(3), n))
    actions = jnp.full((n, env.n_agents), env.stop_action)
    obs, state, *_ = jax.vmap(env.step)(state, actions)
    done = jnp.array([True, False, False, False])
    reset_rng = jax.random.PRNGKey(4)
    new_obs, new_state = restart_done_envs(v_reset, reset_rng, n, done, obs, state)

    reset_obs, reset_state = v_reset(jax.random.split(reset_rng, n))
    assert jax.tree.structure(new_state) == jax.tree.structure(state)
    for new, reset, current in zip(
        jax.tree.leaves((new_obs, new_state)),
        jax.tree.leaves((reset_obs, reset_state)),
        jax.tree.leaves((obs, state)),
    ):
        np.testing.assert_array_equal(new[0], reset[0])
        np.testing.assert_array_equal(new[1:], current[1:])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c.update(bogus=1), "unknown smax env keys"),
        (lambda c: c.update(n_agents=3), "unknown smax env keys"),
        (lambda c: c.update(environment="rover"), "environment must be"),
        (lambda c: c.pop("map_name"), "missing 'map_name'"),
        (lambda c: c.update(map_name="4m"), "unknown SMAX map"),
        (lambda c: c.update(attack_mode="weakest"), "attack_mode must be"),
        (lambda c: c.update(enemy_shoots="yes"), "must be true or false"),
        (lambda c: c.update(max_steps=0), "max_steps must be"),
    ],
)
def test_bad_config_raises(change, message):
    cfg = load_env_config("smax_3m")
    change(cfg)
    with pytest.raises(ValueError, match=message):
        make_smax_env(cfg)


# ----------------------------------------------------------- integration


@pytest.mark.parametrize("variant", list_variants())
def test_every_smax_group_composes_builds_and_plays_to_the_end(variant):
    cfg = load_env_config(variant)
    # Each map's group is the base group with its own map_name.
    assert cfg == {**load_env_config("smax_3m"), "map_name": variant.removeprefix("smax_")}
    env = make_smax_env(cfg)
    summary = random_episodes(env, jax.random.PRNGKey(0), 4)
    assert summary.ended.all()
    assert (summary.length >= 1).all() and (summary.length <= env.max_steps).all()
    assert np.isfinite(np.asarray(summary.episode_return)).all()
