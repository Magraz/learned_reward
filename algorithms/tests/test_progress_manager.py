"""The per-update POI manager (`manager_action_resolution: per_update`): a
context-free bandit that draws one mask per PPO update and is rewarded by the
rovers' learning progress. On CPU."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from algorithms.rmappo_jax import manager as manager_lib
from algorithms.rmappo_jax.trainer import make_train, validate
from algorithms.rmappo_jax.types import RMAPPOConfig
from environments.rover.config import load_rover_env


@pytest.fixture(autouse=True)
def _run_on_cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


# What the update's mask acts on, by name:
# (manager_masks_observation, manager_masks_reward).
MASK_MODES = {
    "observation": (True, False),
    "both": (True, True),
    "reward_only": (False, True),
}


def _config(**overrides):
    base = dict(
        use_poi_manager=True, manager_action_resolution="per_update",
        manager_masks_observation=False, manager_masks_reward=True,
        use_recurrent_policy=False, n_envs=2, n_steps=5, n_total_steps=20,
        n_epochs=1, n_minibatches=1, hidden_size=8, n_eval_episodes=2,
    )
    return RMAPPOConfig(**{**base, **overrides})


def _arena_wide_env():
    """Every POI's disc covers the arena, so both rovers meet every coupling
    on every step and each POI pays 0.1 per step."""
    return load_rover_env(
        "rover_2a_3poi_c2_implicit_gs",
        overrides=["env.max_steps=5", "env.pois.radius=30"],
    )


def _with_logits(runner_state, logits):
    """`runner_state` with the bandit's logits set to `logits` (P,)."""
    ts = runner_state.train_state
    manager = ts.manager
    logits_ts = manager.logits_ts.replace(
        params={"logits": jnp.asarray(logits, jnp.float32)}
    )
    return runner_state._replace(
        train_state=ts._replace(manager=manager._replace(logits_ts=logits_ts))
    )


# ---------------------------------------------------------------- validation


def test_an_unknown_resolution_raises_with_or_without_a_manager():
    env = load_rover_env("rover_2a_3poi_c2_implicit_gs")
    for use_manager in (False, True):
        config = _config(
            use_poi_manager=use_manager, manager_action_resolution="per_episode",
            manager_masks_reward=use_manager,
        )
        with pytest.raises(ValueError, match="unknown manager_action_resolution"):
            validate(config, env)


def test_per_update_needs_the_manager():
    env = load_rover_env("rover_2a_3poi_c2_implicit_gs")
    config = _config(use_poi_manager=False, manager_masks_reward=False)
    with pytest.raises(ValueError, match="needs use_poi_manager"):
        validate(config, env)


def test_only_the_per_step_manager_needs_the_global_state():
    """The bandit reads nothing, so it runs on a group without
    `env.global_state: true`, where the per-step manager is refused."""
    env = load_rover_env("rover_2a_3poi_c2_implicit")
    assert not hasattr(env, "global_state")
    validate(_config(), env)
    with pytest.raises(ValueError, match="global state"):
        validate(_config(manager_action_resolution="per_step"), env)
    # And it trains there: one collection and one update.
    init_fn, collect_fn, update_fn, _, _ = make_train(_config(), env)
    state, trajectory, last_value, _ = collect_fn(init_fn(jax.random.PRNGKey(0)))
    _, losses = update_fn(state, trajectory, last_value)
    assert all(np.isfinite(float(v)) for v in losses.values())


# ------------------------------------------------------- one mask per update


@pytest.mark.parametrize("mode", MASK_MODES)
def test_one_mask_acts_on_every_step_of_the_update(mode):
    """The bandit's logits (20, -20, 20) draw [T, F, T] for the update. It
    gates the rovers' pay on every step and env under the reward key (0.2,
    else 0.3), hides POI 1 from their observation only under the observation
    key, and never touches G (0.3) or evaluation (3 POIs x 0.1 x 5 steps)."""
    masks_observation, masks_reward = MASK_MODES[mode]
    env = _arena_wide_env()
    config = _config(
        manager_masks_observation=masks_observation, manager_masks_reward=masks_reward
    )
    init_fn, collect_fn, _, eval_fn, _ = make_train(config, env)
    state = _with_logits(init_fn(jax.random.PRNGKey(0)), [20.0, -20.0, 20.0])
    _, (rover_traj, update_mask), _, _ = collect_fn(state)
    np.testing.assert_array_equal(update_mask, [True, False, True])
    np.testing.assert_allclose(rover_traj.reward, 0.2 if masks_reward else 0.3, rtol=1e-5)
    np.testing.assert_allclose(rover_traj.team_reward, 0.3, rtol=1e-5)
    v_observe = jax.vmap(env.observe)
    shown = jnp.broadcast_to(jnp.asarray([True, False, True]), (2, env.n_pois))
    masked = v_observe(state.env_state, shown)
    unmasked = v_observe(state.env_state)
    # Negative control: hiding POI 1 changes what the rovers sense.
    assert not np.allclose(masked, unmasked)
    np.testing.assert_allclose(
        rover_traj.obs[0], masked if masks_observation else unmasked, atol=1e-6
    )
    np.testing.assert_allclose(
        float(eval_fn(state.train_state, jax.random.PRNGKey(1))["reward"]), 1.5, rtol=1e-5
    )


def test_the_critic_reads_the_updates_mask_on_every_step_and_at_the_bootstrap():
    """Under `critic_sees_manager_mask` every stored critic input ends with the
    update's mask, and the rollout's bootstrap value reads it too."""
    env = _arena_wide_env()
    config = _config(critic_sees_manager_mask=True)
    init_fn, collect_fn, _, _, _ = make_train(config, env)
    state = _with_logits(init_fn(jax.random.PRNGKey(0)), [20.0, -20.0, 20.0])
    after, (rover_traj, _), last_value, _ = collect_fn(state)
    gs_dim = env.global_state_dim
    np.testing.assert_array_equal(
        rover_traj.global_state[..., gs_dim:],
        np.broadcast_to([1.0, 0.0, 1.0], rover_traj.global_state[..., gs_dim:].shape),
    )
    critic = state.train_state.critic_ts
    last_gs = jax.vmap(env.global_state)(after.env_state)
    last_in = jnp.concatenate(
        [last_gs, jnp.broadcast_to(jnp.asarray([1.0, 0.0, 1.0]), (2, 3))], -1
    )
    expected, _ = critic.apply_fn(critic.params, last_in, after.critic_h, after.mask)
    # The team value, repeated for every rover.
    np.testing.assert_allclose(
        last_value, np.broadcast_to(expected, last_value.shape), rtol=1e-5, atol=1e-6
    )


def test_an_all_shown_mask_leaves_the_rovers_run_unchanged():
    """With every POI shown (reward only), the rovers' actions, rewards,
    observations and the carried key equal a run without the manager: the
    bandit's draw is folded off the chain. Negative control: hiding POI 1
    changes the rovers' rewards."""
    env = _arena_wide_env()
    plain_config = _config(
        use_poi_manager=False, manager_action_resolution="per_step",
        manager_masks_reward=False,
    )
    init_fn, collect_fn, _, _, _ = make_train(plain_config, env)
    plain_after, plain_traj, _, _ = collect_fn(init_fn(jax.random.PRNGKey(0)))

    init_fn, collect_fn, _, _, _ = make_train(_config(), env)
    start = init_fn(jax.random.PRNGKey(0))
    after, (traj, _), _, _ = collect_fn(_with_logits(start, [20.0, 20.0, 20.0]))
    for a, b in (
        (traj.action, plain_traj.action),
        (traj.reward, plain_traj.reward),
        (traj.obs, plain_traj.obs),
        (after.rng, plain_after.rng),
    ):
        np.testing.assert_array_equal(a, b)
    _, (hidden_traj, _), _, _ = collect_fn(_with_logits(start, [20.0, -20.0, 20.0]))
    assert not np.allclose(hidden_traj.reward, plain_traj.reward)


# ------------------------------------------------------------- the progress


def test_the_reward_is_the_evaluation_delta_from_the_same_spawns():
    """`manager_progress` is `eval_fn` after the rovers' update minus before
    it, both from the key `update_fn` folds off its update key; the bandit's
    baseline then holds it."""
    env = load_rover_env("rover_2a_3poi_c2_implicit_gs", overrides=["env.max_steps=10"])
    config = _config(n_steps=10)
    init_fn, collect_fn, update_fn, eval_fn, _ = make_train(config, env)
    collected, trajectory, last_value, _ = collect_fn(init_fn(jax.random.PRNGKey(0)))
    updated, losses = update_fn(collected, trajectory, last_value)

    _, update_rng = jax.random.split(collected.rng)
    key = jax.random.fold_in(update_rng, 3)
    before = float(eval_fn(collected.train_state, key)["reward"])
    after = float(eval_fn(updated.train_state, key)["reward"])
    np.testing.assert_allclose(float(losses["manager_eval_before"]), before, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(float(losses["manager_eval_after"]), after, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        float(losses["manager_progress"]), after - before, rtol=1e-4, atol=1e-6
    )
    # The first update has no baseline yet: its advantage is 0.
    assert float(losses["manager_advantage"]) == 0.0
    manager = updated.train_state.manager
    np.testing.assert_allclose(float(manager.baseline_weight), 0.1, rtol=1e-6)
    np.testing.assert_allclose(
        float(manager.baseline_sum), 0.1 * float(losses["manager_progress"]),
        rtol=1e-5, atol=1e-9,
    )
    for k in range(env.n_pois):
        assert f"manager_show_prob_{k}" in losses and f"manager_shown_{k}" in losses


# --------------------------------------------------------- the bandit step


def _bandit(logits, baseline=None, ent_coef=0.0, decay=0.9):
    env = load_rover_env("rover_2a_3poi_c2_implicit_gs")
    config = _config(ent_coef=ent_coef, manager_progress_baseline_decay=decay)
    manager = manager_lib.init_progress_manager(config, env)
    manager = manager._replace(
        logits_ts=manager.logits_ts.replace(
            params={"logits": jnp.asarray(logits, jnp.float32)}
        )
    )
    if baseline is not None:  # an average already holding `baseline`
        manager = manager._replace(
            baseline_sum=jnp.asarray(baseline, jnp.float32),
            baseline_weight=jnp.ones((), jnp.float32),
        )
    return manager, config


def test_the_bandit_starts_at_the_initial_bias():
    env = load_rover_env("rover_2a_3poi_c2_implicit_gs")
    manager = manager_lib.init_progress_manager(_config(manager_init_bias=3.0), env)
    np.testing.assert_array_equal(manager_lib.update_logits(manager), [3.0] * 3)
    assert float(manager.baseline_weight) == 0.0


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["progress", "regress"])
def test_the_advantage_moves_the_logits_toward_or_away_from_the_mask(sign):
    """Progress above the baseline raises the shown POIs' logits and lowers
    the hidden one's; below it (the negative control), the reverse."""
    manager, config = _bandit([0.0, 0.0, 0.0], baseline=0.0)
    mask = jnp.asarray([True, False, True])
    updated, metrics = manager_lib.progress_manager_update(manager, mask, sign, config)
    np.testing.assert_allclose(float(metrics["advantage"]), sign)
    logits = np.asarray(manager_lib.update_logits(updated))
    assert np.all(np.sign(logits) == sign * np.array([1.0, -1.0, 1.0]))


def test_the_first_update_has_no_advantage():
    """Without an average yet, the baseline is the progress itself, so only
    the entropy term could move the logits (here it is off: they stay)."""
    manager, config = _bandit([1.0, -2.0, 0.5])
    updated, metrics = manager_lib.progress_manager_update(
        manager, jnp.asarray([True, False, True]), 5.0, config
    )
    assert float(metrics["advantage"]) == 0.0
    assert float(metrics["progress_baseline"]) == 5.0
    np.testing.assert_array_equal(
        manager_lib.update_logits(updated), [1.0, -2.0, 0.5]
    )


def test_the_baseline_is_a_bias_corrected_moving_average():
    """Progress 1, 2, 4 at decay 0.9: baselines 1 (the first progress), then
    0.1 / 0.1 = 1, then (0.09 + 0.2) / (0.09 + 0.1) = 0.29 / 0.19."""
    manager, config = _bandit([0.0, 0.0, 0.0], ent_coef=0.01)
    mask = jnp.asarray([True, True, False])
    expected = [(1.0, 1.0), (2.0, 1.0), (4.0, 0.29 / 0.19)]
    for progress, baseline in expected:
        manager, metrics = manager_lib.progress_manager_update(
            manager, mask, progress, config
        )
        np.testing.assert_allclose(float(metrics["progress_baseline"]), baseline, rtol=1e-5)
        np.testing.assert_allclose(
            float(metrics["advantage"]), progress - baseline, rtol=1e-5, atol=1e-7
        )


def test_the_metrics_log_the_mask_and_the_probabilities_it_was_drawn_from():
    manager, config = _bandit([0.0, 2.0, -2.0], baseline=0.0)
    mask = jnp.asarray([True, False, False])
    _, metrics = manager_lib.progress_manager_update(manager, mask, 1.0, config)
    probs = 1.0 / (1.0 + np.exp(-np.array([0.0, 2.0, -2.0])))
    for k in range(3):
        np.testing.assert_allclose(float(metrics[f"show_prob_{k}"]), probs[k], rtol=1e-6)
        assert float(metrics[f"shown_{k}"]) == float(mask[k])
    assert float(metrics["pois_shown"]) == 1.0


# ------------------------------------------------------------------ files


def _runner(env, config, models_dir):
    from algorithms.rmappo_jax.run import RMAPPO_JAX_Runner

    out = object.__new__(RMAPPO_JAX_Runner)
    out.env, out.config = env, config
    out.dirs = {"models": models_dir}
    models_dir.mkdir(exist_ok=True)
    return out


def test_the_files_restore_the_bandit(tmp_path):
    """The train checkpoint restores the logits, Adam's state and the
    baseline; the params file restores the logits for evaluate and view."""
    env = load_rover_env("rover_2a_3poi_c2_implicit_gs", overrides=["env.max_steps=10"])
    config = _config(n_steps=10)
    init_fn, collect_fn, update_fn, _, _ = make_train(config, env)
    start = init_fn(jax.random.PRNGKey(0))
    state, losses = update_fn(*collect_fn(start)[:3])
    state, losses = update_fn(*collect_fn(state)[:3])
    runner = _runner(env, config, tmp_path / "models")
    eval_rng = jax.random.PRNGKey(1)
    checkpoint = tmp_path / "models" / "train_checkpoint.msgpack"
    runner._save_train_checkpoint(state, eval_rng, checkpoint)
    runner.save_params(state.train_state, tmp_path / "models" / "models_finished.msgpack")

    loaded, _ = runner._load_train_checkpoint(start, eval_rng, checkpoint)
    saved, restored = state.train_state.manager, loaded.train_state.manager
    assert isinstance(restored, manager_lib.ProgressManagerState)
    for a, b in zip(jax.tree.leaves(saved), jax.tree.leaves(restored)):
        np.testing.assert_array_equal(a, b)
    assert int(restored.logits_ts.step) == 2
    assert float(restored.baseline_weight) > 0.0
    # Not trivially equal: the start differs from the saved state.
    assert float(start.train_state.manager.baseline_weight) == 0.0

    params = runner._load_train_state()
    np.testing.assert_array_equal(
        manager_lib.update_logits(params.manager), manager_lib.update_logits(saved)
    )


def test_a_per_step_file_does_not_load_as_a_bandit(tmp_path):
    env = load_rover_env("rover_2a_3poi_c2_implicit_gs")
    per_step = _config(manager_action_resolution="per_step", n_steps=1, n_total_steps=1)
    state = make_train(per_step, env)[0](jax.random.PRNGKey(0))
    writer = _runner(env, per_step, tmp_path / "models")
    writer.save_params(state.train_state, tmp_path / "models" / "models_finished.msgpack")
    reader = _runner(env, _config(n_steps=1, n_total_steps=1), tmp_path / "models")
    # flax refuses the other manager's keys ({"logits"} against the network's).
    with pytest.raises(ValueError, match="do not match"):
        reader._load_train_state()
    # Positive control: the same file loads under per_step.
    writer._load_train_state()


# ------------------------------------------------------------------- view


@pytest.mark.parametrize("sees_mask", [False, True], ids=["V(s)", "V(s,mask)"])
def test_view_renders_the_true_task_without_a_mask_figure(sees_mask, tmp_path):
    """Per update, `view()` renders the rovers alone (no recorded masks, no
    mask figure). A critic that reads the mask gets the all-shown one there."""
    import matplotlib

    matplotlib.use("Agg")
    from algorithms.rmappo_jax.run import RMAPPO_JAX_Runner
    from environments.rover.rollout import rollout_view_policy

    env = load_rover_env("rover_2a_3poi_c2_implicit_gs", ["env.max_steps=10"])
    config = _config(
        critic_sees_manager_mask=sees_mask, use_recurrent_policy=True,
        n_envs=1, n_steps=2, n_total_steps=2, data_chunk_length=2,
    )
    ts = make_train(config, env)[0](jax.random.PRNGKey(0)).train_state

    class Stub(RMAPPO_JAX_Runner):
        def _load_train_state(self):
            return ts

    runner = object.__new__(Stub)
    runner.env, runner.config = env, config
    runner.dirs = {"logs": tmp_path / "logs"}
    runner.trial_dir = tmp_path / "model_group" / "0"
    runner.trial_id, runner.rng_seed = "0", 7

    traj = rollout_view_policy(env, runner._view_policy(ts), jax.random.PRNGKey(1))
    assert traj.poi_masks is None
    paths = runner._view_rover(n_episodes=1, n_visitation_episodes=3)
    names = {p.name for p in paths}
    assert {"trajectory_seed8.png", "value_map_seed8.png", "value_visitation.png"} <= names
    assert not any(n.startswith("manager_masks") for n in names)
    if sees_mask:
        gs = jnp.zeros((2, env.global_state_dim))
        np.testing.assert_array_equal(
            runner._critic_input(gs, None)[:, env.global_state_dim:], np.ones((2, 3))
        )
