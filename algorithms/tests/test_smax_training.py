"""Training `rmappo_jax` on SMAX (environments/smax).

Unit tests cover the evaluation's win rate (`make_eval_fn`,
`env_reports_wins`), the critic's input on SMAX, and the manager hiding an
enemy from what the allies act and train on. The integration tests run
whole trials through `train.py`'s dispatch (`_train_utils`): train, resume,
evaluate and view for the supported model groups, and the rejection of the
unsupported ones. The masked-action and first-ratio seam tests run on SMAX in
`test_rmappo_jax.py`.

Pinned to CPU, like every test of the stacks.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from algorithms.mappo_jax.trainer import EvalPolicy, env_reports_wins, make_eval_fn
from algorithms.rmappo_jax.trainer import make_train
from algorithms.rmappo_jax.types import RMAPPOConfig
from algorithms.tests._train_utils import CPU, dispatch, load_stats, with_manager_bias
from environments.rover.config import load_rover_env
from environments.smax import SMAXEnv
from environments.smax.rollout import attack_if_possible


@pytest.fixture(autouse=True)
def _run_on_cpu():
    with jax.default_device(CPU):
        yield


def _scripted_eval(env, act, n_episodes=4):
    """`make_eval_fn` over a fixed policy, `act(env_state) -> actions` per env."""
    policy = EvalPolicy(
        init=lambda train_state, n: jnp.zeros(()),
        act=lambda train_state, carry, obs, env_state: (carry, jax.vmap(act)(env_state)),
    )
    result = make_eval_fn(env, n_episodes, policy)(None, jax.random.PRNGKey(0))
    return {k: float(v) for k, v in result.items()}


# ------------------------------------------------------------------ unit


@pytest.mark.parametrize(
    ("policy", "win_rate", "reward"),
    # Attacking wins every episode: the enemies' full health (1.0) plus the
    # win bonus (1.0). Stopping never wins (the negative control): nobody
    # shoots, so nobody is hurt.
    [("attack", 1.0, 2.0), ("stop", 0.0, 0.0)],
)
def test_evaluation_counts_wins(policy, win_rate, reward):
    env = SMAXEnv("3m", enemy_shoots=False, walls_cause_death=False)
    stop = jnp.full((env.n_agents,), env.stop_action)
    act = {"attack": lambda s: attack_if_possible(env, s), "stop": lambda s: stop}[policy]
    result = _scripted_eval(env, act)
    assert set(result) == {"reward", "win_rate"}
    np.testing.assert_allclose(result["win_rate"], win_rate)
    np.testing.assert_allclose(result["reward"], reward, atol=1e-5)


def test_an_env_without_wins_evaluates_the_reward_only():
    env = load_rover_env("rover_4a_2poi_c2")
    assert not env_reports_wins(env)
    zeros = jnp.zeros((env.n_agents, env.action_dim))
    assert set(_scripted_eval(env, lambda s: zeros)) == {"reward"}


def test_the_critic_reads_the_world_state():
    env = SMAXEnv("3m")
    config = RMAPPOConfig(
        n_envs=2, n_steps=10, n_total_steps=40, n_epochs=1, n_minibatches=1,
        data_chunk_length=5, hidden_size=16, n_eval_episodes=2,
    )
    train_state = make_train(config, env)[0](jax.random.PRNGKey(0)).train_state
    first_layer = train_state.critic_ts.params["params"]["trunk"]["base"]["fc_0"]
    # SMAX's world state (72 at 3m), not the 3 x 75 concatenated observations.
    assert first_layer["kernel"].shape[0] == env.global_state_dim == 72


def test_the_manager_hides_an_enemy_from_what_the_allies_train_on():
    """The per-step manager's head hides enemy 1 of 3 on every step (logit
    about -20): enemy 1's block of every ally's stored observation is zero on
    every step, and the first step's is the env's observation with that
    block zeroed. With the head as initialized (every enemy shown with
    probability 0.95), the block is nonzero on some steps: the negative
    control."""
    env = SMAXEnv("3m")
    config = RMAPPOConfig(
        use_poi_manager=True, use_recurrent_policy=False, n_envs=4, n_steps=60,
        n_total_steps=240, n_epochs=1, n_minibatches=1, hidden_size=8,
        n_eval_episodes=2,
    )
    init_fn, collect_fn, update_fn, eval_fn, _ = make_train(config, env)
    state = init_fn(jax.random.PRNGKey(0))
    block = slice((env.n_agents - 1 + 1) * 13, (env.n_agents - 1 + 2) * 13)

    _, (shown_traj, _), _, _ = collect_fn(state)
    assert np.abs(np.asarray(shown_traj.obs[..., block])).sum() > 0

    hidden_state = state._replace(
        train_state=with_manager_bias(state.train_state, [20.0, -20.0, 20.0])
    )
    _, (rover_traj, manager_traj), last_value, _ = collect_fn(hidden_state)
    np.testing.assert_array_equal(
        manager_traj.action[..., 0, :], np.broadcast_to([True, False, True], (60, 4, 3))
    )
    np.testing.assert_array_equal(rover_traj.obs[..., block], 0.0)
    first = jax.vmap(env.observe)(state.env_state)
    np.testing.assert_array_equal(rover_traj.obs[0], first.at[..., block].set(0.0))
    # The update and the evaluation run on the masked rollout.
    updated, _ = update_fn(hidden_state, (rover_traj, manager_traj), last_value)
    assert np.isfinite(float(eval_fn(updated.train_state, jax.random.PRNGKey(1))["reward"]))


# ----------------------------------------------------------- integration

# 2 updates of 10 steps x 2 envs, an evaluation after each.
_TINY = [
    "env.n_envs=2",
    "env.max_steps=20",
    "params.n_steps=10",
    "params.n_total_steps=40",
    "params.n_minibatches=1",
    "params.n_eval_episodes=4",
    "params.eval_interval=1",
]


@pytest.mark.parametrize(
    "model", ["rmappo", "mappo_mlp", "rmappo_manager", "rmappo_manager_critic_mask"]
)
def test_a_trial_trains_resumes_evaluates_and_has_no_view(model, tmp_path, capsys):
    run = [f"model={model}", *_TINY]
    dispatch("smax_3m", run, tmp_path, model)
    stats = load_stats(tmp_path)
    win_rate, reward = np.asarray(stats["win_rate"]), np.asarray(stats["reward"])
    assert len(win_rate) == len(reward) == len(stats["total_steps"]) == 2
    assert ((win_rate >= 0) & (win_rate <= 1)).all()
    assert np.isfinite(reward).all()

    # Resume to a third update: every series grows by one, the first two kept.
    dispatch("smax_3m", [*run, "checkpoint=true", "params.n_total_steps=60"], tmp_path, model)
    resumed = load_stats(tmp_path)
    assert len(resumed["win_rate"]) == len(resumed["reward"]) == 3
    np.testing.assert_array_equal(resumed["win_rate"][:2], win_rate)

    capsys.readouterr()
    dispatch("smax_3m", [*run, "evaluate=true"], tmp_path, model)
    assert "Evaluation win rate:" in capsys.readouterr().out

    with pytest.raises(NotImplementedError, match="SMAXEnv"):
        dispatch("smax_3m", [*run, "view=true"], tmp_path, model)


@pytest.mark.parametrize(
    ("model", "message"),
    [
        ("rmappo_diffrew", "difference rewards"),
        ("rmappo_manager_masks_reward", "this env's step cannot"),
        ("rmappo_manager_masks_reward_only_per_update", "this env's step cannot"),
        ("rmappo_manager_actor_gs", "actor_sees_global_state"),
        ("rmappo_actor_gs", "actor_sees_global_state"),
    ],
)
def test_an_unsupported_group_raises_before_any_results_dir(model, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        dispatch("smax_3m", [f"model={model}", *_TINY], tmp_path, model)
    assert not any(tmp_path.iterdir())
