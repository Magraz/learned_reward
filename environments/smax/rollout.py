"""Random legal play and a scripted policy on ``SMAXEnv``, for the tests and
as a demo of random play::

    uv run python -m environments.smax.rollout [--variants smax_3m ...] [--n-episodes 64]

The rover's ``environments.rover.rollout`` records POI budgets and rover
headings, so it does not serve SMAX.
"""

import argparse
import dataclasses
from functools import partial

import jax
import jax.numpy as jnp


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class EpisodeSummary:
    """One episode per env. Steps after an episode ends are not counted."""

    episode_return: jax.Array  # (E,) team reward summed over the episode
    length: jax.Array  # (E,) int32 steps the episode took
    ended: jax.Array  # (E,) bool: terminated or truncated within max_steps
    terminated: jax.Array  # (E,) bool: ended because a team died
    won: jax.Array  # (E,) bool: every enemy died while an ally lived


def random_legal_actions(env, key, state):
    """``(n_agents,)`` actions, each uniform over the ally's legal actions."""
    mask = env.avail_actions(state)
    return jax.random.categorical(key, jnp.where(mask > 0, 0.0, -1e9), axis=-1)


def attack_if_possible(env, state):
    """``(n_agents,)`` scripted actions: each ally attacks the lowest-index
    enemy it may attack, and stops when it may attack none. Against enemies
    that never shoot (``enemy_shoots=False``), it wins (the tests)."""
    attacks = env.avail_actions(state)[:, env.stop_action + 1 :]
    first = env.stop_action + 1 + jnp.argmax(attacks, -1)
    return jnp.where(attacks.any(-1), first, env.stop_action)


@partial(jax.jit, static_argnums=(0, 2))
def random_episodes(env, key, n_envs):
    """``n_envs`` episodes of random legal play, ``env.max_steps`` steps each.

    The env is stepped without a reset for ``max_steps`` steps; truncation
    fires by then, so every episode ends (``ended`` is all true).
    """
    reset_key, step_key = jax.random.split(key)
    _, state = jax.vmap(env.reset)(jax.random.split(reset_key, n_envs))
    v_act = jax.vmap(partial(random_legal_actions, env))
    v_step = jax.vmap(env.step)

    def body(carry, key):
        state, running, summary = carry
        actions = v_act(jax.random.split(key, n_envs), state)
        _, state, _, terminated, truncated, info = v_step(state, actions)
        ends = running & (terminated | truncated)
        summary = EpisodeSummary(
            episode_return=summary.episode_return + jnp.where(running, info["task_reward"], 0.0),
            length=summary.length + running.astype(jnp.int32),
            ended=summary.ended | ends,
            terminated=summary.terminated | (ends & terminated),
            won=summary.won | (ends & (info["won_episode"] > 0)),
        )
        return (state, running & ~ends, summary), None

    false = jnp.zeros(n_envs, bool)
    init = EpisodeSummary(
        episode_return=jnp.zeros(n_envs),
        length=jnp.zeros(n_envs, jnp.int32),
        ended=false,
        terminated=false,
        won=false,
    )
    (_, _, summary), _ = jax.lax.scan(
        body, (state, ~false, init), jax.random.split(step_key, env.max_steps)
    )
    return summary


def _demo():
    from environments.smax.config import list_variants, load_smax_env

    parser = argparse.ArgumentParser(description="Random legal play on SMAX env groups.")
    parser.add_argument("--variants", nargs="*", help="smax_* env groups (default: all)")
    parser.add_argument("--n-episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    for variant in args.variants or list_variants():
        env = load_smax_env(variant)
        summary = random_episodes(env, jax.random.PRNGKey(args.seed), args.n_episodes)
        print(
            f"{variant} (map {env.map_name}): {env.n_agents} allies vs {env.n_enemies} "
            f"enemies | observation {env.observation_dim} | world state "
            f"{env.global_state_dim} | actions {env.action_dim} | max_steps {env.max_steps}\n"
            f"  random legal play, {args.n_episodes} episodes: return "
            f"{float(summary.episode_return.mean()):.3f} | won "
            f"{float(summary.won.mean()):.0%} | battle over "
            f"{float(summary.terminated.mean()):.0%} | length "
            f"{float(summary.length.mean()):.1f} steps"
        )


if __name__ == "__main__":
    _demo()
