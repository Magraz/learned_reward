"""``SMAXEnv``: JaxMARL's SMAX behind the rover domain's functional interface.

SMAX is JaxMARL's JAX re-implementation of the StarCraft Multi-Agent Challenge
(SMAC): two teams of StarCraft units fight in a 32 x 32 arena. We control the
allies; the enemies are SMAX's built-in heuristic (``HeuristicEnemySMAX``),
which walks toward the allies and attacks one in range.

The interface is the rover's (``environments.rover.base.BaseRoverEnv``)::

    obs, state = env.reset(key)
    obs, state, reward, terminated, truncated, info = env.step(state, actions)

``obs`` is ``(n_agents, observation_dim)``, ``actions`` ``(n_agents,)``
integer action indices, ``reward`` ``(n_agents,)``, and there is no
auto-reset. SMAX differs on each point; this class reconciles them:

1. **Arrays, not dicts.** SMAX keys observations, actions, rewards and legal
   actions by agent name. Each is stacked in ``self.agents`` order, the one
   ordering used everywhere.
2. **No auto-reset.** ``step`` calls jaxmarl's ``step_env``. jaxmarl's
   ``step`` resets a finished episode at once, so the successor of a
   time-limit step would be the next episode's first state.
3. **``terminated`` / ``truncated``.** SMAX returns one ``done``: a team is
   dead, or the step limit is reached. It is split on "a team is dead", so the
   two flags never fire together and their union is exactly SMAX's ``done``.
   A battle that ends on the last step counts as terminated. ``max_steps`` is
   the episode length, as in the rover; jaxmarl's own ``max_steps`` gives one
   step more, so jaxmarl gets ``max_steps - 1`` (see ``__init__``).
4. **The PRNG key rides in the state** (see ``state.py``), since
   ``step(state, actions)`` takes none.
5. **``info`` is built here** (SMAX's is empty): ``task_reward``,
   ``active`` and ``won_episode`` (see ``step``).

Beyond the rover's interface it publishes ``avail_actions(state)`` (legal
actions) and, always, ``global_state(state)`` + ``global_state_dim`` (SMAX's
own world state). The JAX training stacks read these hooks when an env has
them.

The ``rmappo_jax`` manager's targets are the enemies (``n_targets``, one mask
bit per enemy). ``observe(state, target_mask)`` hides every enemy whose bit is
false from every ally, by zeroing its block of the observation: SMAX's own
encoding of an enemy out of sight or dead (see ``observe``). The mask acts on
the observation only: a hidden enemy in range is still a legal attack, and
``step`` cannot gate the reward by it (``target_mask_gates_reward``). Not
provided (rover only): ``agent_global_state``, so ``actor_sees_global_state``
cannot run on SMAX.

Trains with ``algorithm=rmappo_jax`` (``mappo_jax.run.make_env`` builds it),
model groups ``rmappo``, ``mappo_mlp``, ``rmappo_manager``,
``rmappo_manager_critic_mask`` and their ``_noln`` twins. Not supported: the
manager's reward gate (every ``*masks_reward*`` group),
``actor_sees_global_state`` and the ``_diffrew`` groups (each raises before
training), and ``view=true``. Random legal play on every SMAX group::

    uv run python -m environments.smax.rollout
"""

import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl.environments.smax import HeuristicEnemySMAX, map_name_to_scenario
from jaxmarl.environments.smax.smax_env import MAP_NAME_TO_SCENARIO

from environments.smax.state import SMAXEnvState

ATTACK_MODES = ("closest", "random")


class SMAXEnv:
    """SMAX allies against the heuristic enemy, as a functional array env.

    Args:
        map_name: a jaxmarl SMAX map (``"3m"``, ``"5m_vs_6m"``,
            ``"smacv2_5_units"``, ...). It sets the number of allies
            (``n_agents``) and enemies, and with them the observation, world
            state and action widths. SMACv2 maps draw unit types and spawn
            positions at random on every reset.
        max_steps: episode length, as in the rover: ``truncated`` fires on
            step ``max_steps`` unless the battle ended. jaxmarl's SMAX runs
            one step more (see ``__init__``).
        enemy_shoots: false makes the heuristic enemy move without attacking.
        attack_mode: how an enemy picks its target, ``"closest"`` or
            ``"random"``.
        see_enemy_actions: the allies observe each unit's last movement and
            target (true, SMAX's default) or not. The width is the same
            either way.
        walls_cause_death: a unit that touches the arena edge dies.
        won_battle_bonus: reward paid on the step every enemy is dead while
            an ally lives.
    """

    discrete = True
    # Every ally is paid the same team reward (see `step`), so a trainer keeps
    # one team value (`mappo_jax.trainer.per_agent_rewards`).
    per_agent_rewards = False
    reward_mode = "shared_reward"
    # The `rmappo_jax` manager's mask acts on the observation only (`observe`):
    # `step` takes no mask, so `manager_masks_reward` is rejected.
    target_mask_gates_reward = False

    def __init__(
        self,
        map_name,
        *,
        max_steps=100,
        enemy_shoots=True,
        attack_mode="closest",
        see_enemy_actions=True,
        walls_cause_death=True,
        won_battle_bonus=1.0,
    ):
        if map_name not in MAP_NAME_TO_SCENARIO:
            raise ValueError(
                f"unknown SMAX map {map_name!r}; known: {sorted(MAP_NAME_TO_SCENARIO)}"
            )
        if attack_mode not in ATTACK_MODES:
            raise ValueError(f"attack_mode must be one of {ATTACK_MODES}, got {attack_mode!r}")
        for name, value in (
            ("enemy_shoots", enemy_shoots),
            ("see_enemy_actions", see_enemy_actions),
            ("walls_cause_death", walls_cause_death),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be true or false, got {value!r}")
        self.max_steps = int(max_steps)
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.map_name = map_name

        # jaxmarl's SMAX checks its time limit before advancing its step
        # counter (`step_env_no_decode`: `done=is_terminal(state)` reads the
        # old `state.step`), so `max_steps=N` ends an episode on step N + 1.
        # Passing N - 1 ends it on step N, the rover's meaning, which the
        # stacks rely on (evaluation scans `env.max_steps` steps). The counter
        # is SMAX's only use of `max_steps`, and its own `done` still decides
        # every episode end.
        self._env = HeuristicEnemySMAX(
            scenario=map_name_to_scenario(map_name),
            max_steps=self.max_steps - 1,
            enemy_shoots=enemy_shoots,
            attack_mode=attack_mode,
            see_enemy_actions=see_enemy_actions,
            walls_cause_death=walls_cause_death,
            won_battle_bonus=float(won_battle_bonus),
        )

        # Under HeuristicEnemySMAX, `agents` is the allies only ("ally_0", ...),
        # and they are units 0 .. n_agents-1 of the SMAX state.
        self.agents = tuple(self._env.agents)
        self.n_agents = len(self.agents)
        self.n_enemies = int(self._env.num_enemies)
        first = self.agents[0]
        self.observation_dim = int(self._env.observation_space(first).shape[0])
        self.action_dim = int(self._env.action_space(first).n)
        # Actions: 4 movement directions, then stop, then one attack per enemy.
        # Stop is a dead unit's only legal action.
        self.stop_action = int(self._env.num_movement_actions) - 1
        self.global_state_dim = int(self._env.state_size)
        # The `rmappo_jax` manager's targets: one mask bit per enemy.
        self.n_targets = self.n_enemies
        self._enemy_columns = self._enemy_observation_columns()

        # Abstract evaluation (no FLOPs): the declared widths must be what
        # reset emits, or a network built from them would fail later.
        key = jax.random.PRNGKey(0)
        obs, state = jax.eval_shape(self.reset, key)
        if obs.shape != (self.n_agents, self.observation_dim):
            raise ValueError(
                f"SMAX map {map_name!r} declares observations of width "
                f"{self.observation_dim} but emits {obs.shape}"
            )
        if state.world_state.shape != (self.global_state_dim,):
            raise ValueError(
                f"SMAX map {map_name!r} declares a world state of width "
                f"{self.global_state_dim} but emits {state.world_state.shape}"
            )

    # ---------------------------------------------------------------- API

    def reset(self, key):
        reset_key, carry_key = jax.random.split(key)
        obs, env_state = self._env.reset(reset_key)
        # jaxmarl's heuristic enemy starts `last_attacked_enemy` from a Python
        # int, a weakly typed int32 that `step` returns strongly typed. A state
        # whose types change after one step makes a jitted collector that
        # carries it compile twice. Casting each leaf to its own dtype keeps
        # the values and drops the weak type.
        env_state = jax.tree.map(lambda x: x.astype(x.dtype), env_state)
        state = SMAXEnvState(env_state=env_state, key=carry_key, world_state=obs["world_state"])
        return self._stack(obs), state

    def step(self, state, actions):
        """One step. ``actions``: ``(n_agents,)`` integer action indices.

        ``reward`` is ``(n_agents,)``, every entry SMAX's team reward: the
        enemies' health removed this step (each unit's loss as a fraction of
        its full health, averaged over the enemy team), plus
        ``won_battle_bonus`` on a win. SMAX pays dead allies too.

        ``info``:
            ``task_reward``: the team reward (a scalar), what evaluation
                scores.
            ``active``: ``(n_agents,)`` float, 1 for an ally alive before the
                step. Read from the pre-step state because the step's
                observation and action are the pre-step ones: an ally that
                acted and died in this step still made a decision.
            ``won_episode``: 1.0 on the step every enemy dies while an ally
                lives, else 0. Both teams dying in one step is a draw (0), as
                SMAX's own bonus rule has it.
        """
        actions = jnp.asarray(actions)
        if actions.shape != (self.n_agents,) or not jnp.issubdtype(actions.dtype, jnp.integer):
            raise ValueError(
                f"actions must be ({self.n_agents},) integer action indices, got "
                f"{actions.shape} {actions.dtype}"
            )
        step_key, carry_key = jax.random.split(state.key)
        active = self._alive(state.env_state)
        obs, env_state, rewards, dones, _ = self._env.step_env(
            step_key, state.env_state, {a: actions[i] for i, a in enumerate(self.agents)}
        )
        reward = self._stack(rewards)

        allies_dead, enemies_dead = self._teams_dead(env_state)
        battle_over = allies_dead | enemies_dead
        done = dones["__all__"]
        terminated = done & battle_over
        truncated = done & ~battle_over

        next_state = SMAXEnvState(env_state=env_state, key=carry_key, world_state=obs["world_state"])
        info = {
            "task_reward": reward[0],
            "active": active,
            "won_episode": (enemies_dead & ~allies_dead).astype(jnp.float32),
        }
        return self._stack(obs), next_state, reward, terminated, truncated, info

    # ------------------------------------------------------ optional hooks

    def avail_actions(self, state):
        """``(n_agents, action_dim)`` float legal-action mask (1 = legal).

        An attack is legal only on a live enemy in range; a dead ally may only
        stop. Every row has at least one legal action.
        """
        return self._stack(self._env.get_avail_actions(state.env_state)).astype(jnp.float32)

    def global_state(self, state):
        """``(global_state_dim,)`` SMAX's world state: every unit's features
        in the arena's frame (health, position, cooldown, type, ...), allies
        and enemies alike. The centralized critic's input when wired."""
        return state.world_state

    def observe(self, state, target_mask=None):
        """``(n_agents, observation_dim)`` observations of ``state``: the
        observation ``reset`` and ``step`` return, recomputed from the state.

        ``target_mask`` ``(n_enemies,)`` bool, when given, hides every enemy
        where it is false from every ally (the ``rmappo_jax`` manager's
        action): its block of each ally's observation is zeroed, as SMAX
        writes it for an enemy out of sight or dead, so the allies cannot
        tell a hidden enemy from one they cannot see. It changes what the
        allies sense, never what they may do: a hidden enemy in range is
        still a legal attack (``avail_actions``).
        """
        obs = self._stack(self._env.get_obs(state.env_state))
        if target_mask is None:
            return obs
        hidden = ~jnp.asarray(target_mask, dtype=bool)
        hidden_columns = jnp.any(self._enemy_columns & hidden[:, None], axis=0)
        return jnp.where(hidden_columns, jnp.zeros_like(obs), obs)

    # ------------------------------------------------------------ helpers

    def _enemy_observation_columns(self):
        """``(n_enemies, observation_dim)`` bool: row k marks enemy k's block
        of an ally's observation.

        jaxmarl's ``unit_list`` observation (``get_obs_unit_list``) is one
        block of ``F = len(unit_features)`` per other ally, then one per enemy
        in enemy order, then the ally's own features. Raises if the layout is
        another, since the wrong columns would otherwise be zeroed silently.
        """
        observation_type = self._env.observation_type
        if observation_type != "unit_list":
            raise ValueError(
                f"hiding enemies needs SMAX's 'unit_list' observation, got "
                f"{observation_type!r}"
            )
        width = len(self._env.unit_features)
        expected = (self.n_agents - 1 + self.n_enemies) * width + len(self._env.own_features)
        if expected != self.observation_dim:
            raise ValueError(
                f"SMAX map {self.map_name!r}: the observation is "
                f"{self.observation_dim} wide, but its unit_list layout gives "
                f"{expected}; jaxmarl's layout changed"
            )
        columns = np.zeros((self.n_enemies, self.observation_dim), dtype=bool)
        for k in range(self.n_enemies):
            start = (self.n_agents - 1 + k) * width
            columns[k, start : start + width] = True
        return jnp.asarray(columns)

    def _stack(self, per_agent):
        """Stack a dict keyed by agent name in ``self.agents`` order.

        The trainers pair row i with agent i everywhere (observation, action,
        mask, reward), so this is the only ordering used.
        """
        return jnp.stack([per_agent[a] for a in self.agents], axis=0)

    def _alive(self, env_state):
        """``(n_agents,)`` float, 1 for each live ally."""
        return env_state.state.unit_alive[: self.n_agents].astype(jnp.float32)

    def _teams_dead(self, env_state):
        """``(every ally dead, every enemy dead)``."""
        alive = env_state.state.unit_alive
        return ~jnp.any(alive[: self.n_agents]), ~jnp.any(alive[self.n_agents :])

