"""Pytree state of the SMAX env (``environments.smax.base.SMAXEnv``).

As in the rover domain (``environments.rover.state``), every leaf is a JAX
array, so a caller can reset finished environments with one
``jax.tree.map(jnp.where(done, reset, current))`` over the whole state, as the
JAX collectors' ``restart_done_envs`` does. Nothing static lives here.

Unlike the rover's, SMAX's step is random (the heuristic enemy samples its
targets), so the state carries a PRNG (pseudo-random number generator) key,
split on every step. A rollout is still a pure function of its reset key and
the actions.
"""

import dataclasses
from typing import Any

import jax


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SMAXEnvState:
    # jaxmarl's `HeuristicEnemySMAX` state: the SMAX state (`.state`: unit
    # positions, health, alive flags, `time`, ...) and the enemy policy's.
    env_state: Any
    key: jax.Array  # PRNG key the next step splits
    # (global_state_dim,) the world state jaxmarl returned with this state's
    # observation. Carried rather than recomputed, so `global_state` always
    # pairs with the observation it came with.
    world_state: jax.Array
