"""``BaseRoverEnv``: the algorithm-independent core of the rover domain.

A 2-D, physics-free multi-rover world with a functional, ``jit``/``vmap``-able
API in the style of the MJX envs::

    obs, state = env.reset(key)
    obs, state, reward, terminated, truncated, info = env.step(state, actions)

``step`` also takes an optional ``poi_mask`` that gates what the rovers are
paid (see ``step``). There is no auto-reset (the caller's job) and no PRNG key in ``step``, so a
rollout is a pure function of the reset key and the actions. That serves
evolutionary algorithms (vmap a rollout over a population) and RL alike.

**Dynamics.** Each rover has a position and a heading. The action is
``a = [turn, speed]`` in ``[-1, 1]^2``::

    heading <- wrap(heading + a[0] * max_turn)
    speed    = (a[1] + 1) / 2 * max_speed          # set directly, not integrated
    position <- clip(position + speed * (cos heading, sin heading), arena)

Walls are inert: a rover pressed against one slides along it and the episode
does not end.

**Components.** What a rover sees, what POIs exist and what the team is paid
are pluggable (see ``components.py``). Specific variants either pass other
components or subclass this env (e.g. override ``_spawn_rovers`` or ``move``).
"""

import math

import jax
import jax.numpy as jnp
import numpy as np

from environments.rover.observations import SectorDensityObservation
from environments.rover.rewards import CouplingDepletionReward
from environments.rover.state import RoverEnvState, RoverState


def wrap_angle(x):
    """Wrap radians to [-pi, pi)."""
    return (x + jnp.pi) % (2 * jnp.pi) - jnp.pi


class BaseRoverEnv:
    """Multi-rover domain with pluggable POIs, observations and reward.

    Args:
        n_agents: number of rovers.
        pois: a ``POIModel`` (required: the layout is what defines a variant).
        observation: an ``ObservationModel``; default ``SectorDensityObservation``.
        reward: a ``RewardModel``; default ``CouplingDepletionReward``.
        world_size: arena ``(width, height)``; positions live in
            ``[0, width] x [0, height]``.
        spawn_region: ``(x_min, x_max, y_min, y_max)`` rovers are spawned in,
            uniformly, with a uniform heading. Default: the whole arena.
        max_speed: distance covered per step at ``a[1] = 1``.
        max_turn: heading change (radians) per step at ``|a[0]| = 1``.
        max_steps: episode length; ``truncated`` fires at this step.
        global_state: true publishes ``global_state(state)`` and
            ``global_state_dim`` (see ``_global_state``), the hook the JAX
            stacks' critics read (``mappo_jax.trainer.global_state_fn``) and
            the ``rmappo_jax`` POI manager requires, and
            ``agent_global_state(state)`` (see ``_agent_global_state``), each
            rover's own copy of it, which the ``rmappo_jax`` actor reads
            under ``actor_sees_global_state``. False (default): none of these
            attributes exists, so the critics read the concatenated
            observations.
    """

    action_dim = 2
    discrete = False
    # The `rmappo_jax` manager's targets are the POIs (`n_targets`, set in
    # `__init__`), and `step(state, actions, poi_mask)` can gate the rovers'
    # pay by its mask (`manager_masks_reward`). SMAX's targets are its enemies
    # and its `step` cannot gate (`environments.smax.base.SMAXEnv`).
    target_mask_gates_reward = True

    def __init__(
        self,
        n_agents,
        pois,
        observation=None,
        reward=None,
        *,
        world_size=(10.0, 10.0),
        spawn_region=None,
        max_speed=0.5,
        max_turn=math.pi / 4,
        max_steps=100,
        global_state=False,
    ):
        self.n_agents = int(n_agents)
        if self.n_agents < 1:
            raise ValueError(f"n_agents must be >= 1, got {n_agents}")
        width, height = (float(v) for v in world_size)
        if width <= 0 or height <= 0:
            raise ValueError(f"world_size must be positive, got {world_size}")
        self.world_size = (width, height)
        self.world_diagonal = math.hypot(width, height)

        if spawn_region is None:
            spawn_region = (0.0, width, 0.0, height)
        x_min, x_max, y_min, y_max = (float(v) for v in spawn_region)
        if not (0 <= x_min <= x_max <= width and 0 <= y_min <= y_max <= height):
            raise ValueError(
                f"spawn_region {spawn_region} must satisfy 0 <= min <= max <= "
                f"the arena size {self.world_size}"
            )
        self.spawn_region = (x_min, x_max, y_min, y_max)

        self.max_speed = float(max_speed)
        self.max_turn = float(max_turn)
        self.max_steps = int(max_steps)
        if self.max_speed <= 0 or self.max_turn <= 0 or self.max_steps < 1:
            raise ValueError(
                "max_speed and max_turn must be > 0 and max_steps >= 1, got "
                f"{max_speed}, {max_turn}, {max_steps}"
            )

        self.pois = pois
        self.observation = SectorDensityObservation() if observation is None else observation
        self.reward = CouplingDepletionReward() if reward is None else reward
        # `step`'s reward is one per rover in every mode. False here means the
        # rovers' rewards are always equal, so a trainer may keep one team value
        # and train on any column (`mappo_jax.trainer.per_agent_rewards`).
        self.per_agent_rewards = bool(self.reward.per_agent_rewards)
        # Printed by the runners at launch; a custom reward model may have none.
        self.reward_mode = getattr(self.reward, "mode", None)
        self.pois.validate(self)

        key = jax.random.PRNGKey(0)
        self.n_pois = int(
            jax.eval_shape(lambda k: self.pois.init(k, self), key).position.shape[0]
        )
        # The width of the `rmappo_jax` manager's mask: one bit per POI.
        self.n_targets = self.n_pois
        self.observation_dim = int(self.observation.obs_dim)
        if not isinstance(global_state, bool):
            raise ValueError(f"global_state must be true or false, got {global_state!r}")
        if global_state:
            # Instance attributes, set only under the flag: the stacks detect
            # the hook with `hasattr(env, "global_state")`.
            self.global_state = self._global_state
            self.global_state_dim = 2 * self.n_agents + 3 * self.n_pois
            self.agent_global_state = self._agent_global_state
            # Row i: rover i, then the other rovers in index order.
            self._self_first = np.array([
                [i, *(j for j in range(self.n_agents) if j != i)]
                for i in range(self.n_agents)
            ])
        # Abstract evaluation (no FLOPs): the declared width must be what is emitted.
        obs_shape = jax.eval_shape(lambda k: self.reset(k)[0], key).shape
        if obs_shape != (self.n_agents, self.observation_dim):
            raise ValueError(
                f"observation model declares obs_dim={self.observation_dim} but "
                f"emits {obs_shape}"
            )
        def rewards_at_reset(k):
            state = self.reset(k)[1]
            out = self.reward(self, state.rovers, state.pois)
            return jnp.asarray(out.reward), jnp.asarray(out.team_reward)

        reward, team_reward = jax.eval_shape(rewards_at_reset, key)
        if reward.shape != (self.n_agents,) or team_reward.shape != ():
            raise ValueError(
                f"{type(self.reward).__name__} must return reward of shape "
                f"({self.n_agents},) and team_reward of shape (), got "
                f"{reward.shape} and {team_reward.shape}"
            )

    # ---------------------------------------------------------------- API

    def reset(self, key):
        k_rovers, k_pois = jax.random.split(key)
        state = RoverEnvState(
            rovers=self._spawn_rovers(k_rovers),
            pois=self.pois.init(k_pois, self),
            t=jnp.zeros((), jnp.int32),
        )
        return self.observe(state), state

    def step(self, state, actions, poi_mask=None):
        """``poi_mask`` (P,) bool, when given, gates what the rovers are
        paid: the per-rover ``reward`` leaves out the payout of every POI
        where it is false (the ``rmappo_jax`` POI manager's mask under
        ``manager_masks_reward``). The world is not masked: every POI pays and
        drains as without it, and ``info["task_reward"]`` is the unmasked team
        reward G. It is passed to the reward model only when given, like
        ``observe``'s. The returned observation is never masked."""
        rovers, speed = self.move(state.rovers, actions)
        pois = self.pois.step(state.pois, rovers, state.t)
        if poi_mask is None:
            out = self.reward(self, rovers, pois)
        else:
            out = self.reward(self, rovers, pois, poi_mask=poi_mask)
        t = state.t + 1
        terminated = jnp.asarray(out.terminated, dtype=bool)
        truncated = (t >= self.max_steps) & ~terminated
        next_state = RoverEnvState(rovers=rovers, pois=out.pois, t=t)
        reward = jnp.asarray(out.reward)
        info = {
            "task_reward": jnp.asarray(out.team_reward),
            "agent_positions": rovers.position,
            "agent_headings": rovers.heading,
            "agent_speeds": speed,
            "poi_remaining": out.pois.remaining,
            **out.info,
        }
        return self.observe(next_state), next_state, reward, terminated, truncated, info

    def observe(self, state, poi_mask=None):
        """(n_agents, obs_dim) observations of ``state``. ``poi_mask`` (P,)
        bool, when given, hides every POI where it is false from every rover,
        on top of the POIs' own hiding flags (the ``rmappo_jax`` POI manager's
        action). It changes what the rovers sense, never what the POIs pay."""
        if poi_mask is None:
            return self.observation(self, state)
        return self.observation(self, state, poi_mask=poi_mask)

    def _global_state(self, state):
        """The global state, ``global_state_dim`` values in [0, 1]: rover
        positions, then POI positions (both divided by the arena size, x then
        y per entity), then each POI's remaining budget divided by its value.
        Published as ``global_state`` only when the env is built with
        ``global_state=True``."""
        size = jnp.asarray(self.world_size, dtype=jnp.float32)
        pois = state.pois
        return jnp.concatenate([
            (state.rovers.position / size).reshape(-1),
            (pois.position / size).reshape(-1),
            pois.remaining / pois.value,
        ])

    def _agent_global_state(self, state):
        """``(n_agents, global_state_dim)``: each rover's own copy of the
        global state. Row i holds the values of ``_global_state``, with rover
        i's position moved to the front and the other rovers' following in
        index order, then the POI block unchanged. A policy shared by every
        rover can then tell which position is its own; the information is the
        global state's, reordered. Published as ``agent_global_state`` only
        when the env is built with ``global_state=True``."""
        global_state = self._global_state(state)
        n = self.n_agents
        rovers = global_state[: 2 * n].reshape(n, 2)[self._self_first]
        pois = jnp.broadcast_to(global_state[2 * n:], (n, global_state.shape[0] - 2 * n))
        return jnp.concatenate([rovers.reshape(n, 2 * n), pois], axis=-1)

    # ------------------------------------------------------------ dynamics

    def move(self, rovers, actions):
        """Apply ``[turn, speed]`` actions; returns ``(rovers, speed (A,))``."""
        a = jnp.clip(jnp.asarray(actions, dtype=jnp.float32), -1.0, 1.0)
        heading = wrap_angle(rovers.heading + a[:, 0] * self.max_turn)
        speed = (a[:, 1] + 1.0) * 0.5 * self.max_speed
        direction = jnp.stack([jnp.cos(heading), jnp.sin(heading)], axis=-1)
        position = jnp.clip(
            rovers.position + speed[:, None] * direction,
            0.0,
            jnp.asarray(self.world_size, dtype=jnp.float32),
        )
        return RoverState(position=position, heading=heading), speed

    def _spawn_rovers(self, key):
        k_pos, k_heading = jax.random.split(key)
        x_min, x_max, y_min, y_max = self.spawn_region
        position = jax.random.uniform(
            k_pos,
            (self.n_agents, 2),
            minval=jnp.asarray([x_min, y_min]),
            maxval=jnp.asarray([x_max, y_max]),
        )
        heading = jax.random.uniform(
            k_heading, (self.n_agents,), minval=-jnp.pi, maxval=jnp.pi
        )
        return RoverState(position=position, heading=heading)
