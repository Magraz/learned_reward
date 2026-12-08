"""Config surface and rollout records for `rmappo_jax`.

`rmappo_jax` reimplements the reference MAPPO code, marlbenchmark/on-policy
(`main`, `onpolicy/algorithms/r_mappo`), in JAX over this repo's functional
envs. Every default below is that repo's `config.py` default. Each on-policy flag
maps to one key:

| on-policy           | here (`params`)        | on-policy             | here (`model_params`)       |
|---------------------|------------------------|-----------------------|-----------------------------|
| episode_length      | n_steps                | hidden_size           | hidden_size                 |
| ppo_epoch           | n_epochs               | layer_N               | layer_N                     |
| num_mini_batch      | n_minibatches          | use_ReLU              | use_ReLU                    |
| clip_param          | eps_clip               | use_feature_normalization | use_feature_normalization |
| entropy_coef        | ent_coef               | gain                  | gain                        |
| value_loss_coef     | val_coef               | use_recurrent_policy  | use_recurrent_policy        |
| max_grad_norm       | grad_clip              | recurrent_N           | recurrent_N                 |
| gae_lambda          | lmbda                  |                       |                             |
| eval_episodes       | n_eval_episodes        |                       |                             |

Every other flag keeps its on-policy name. The renamed ones are the keys this
repo's other algorithm groups already use, so an env group's `params.n_steps` /
`params.n_total_steps` overrides reach this algorithm as they reach every other.
"""

import dataclasses
from dataclasses import dataclass
from typing import NamedTuple

import jax


@dataclass
class Params:
    # Training Params
    n_epochs: int  # ppo_epoch
    n_total_steps: int  # num_env_steps (an experiment budget; env groups set it)
    n_minibatches: int  # num_mini_batch
    # episode_length: the rollout length per env between updates. Envs are NOT
    # reset between rollouts (see trainer.py), so this need not cover an episode.
    n_steps: int
    parameter_sharing: bool  # share_policy; only True is implemented
    random_seeds: list

    lr: float = 5e-4
    critic_lr: float = 5e-4
    opti_eps: float = 1e-5
    gamma: float = 0.99
    lmbda: float = 0.95
    eps_clip: float = 0.2
    ent_coef: float = 0.01
    val_coef: float = 1.0
    use_max_grad_norm: bool = True
    grad_clip: float = 10.0
    use_valuenorm: bool = True
    use_huber_loss: bool = True
    huber_delta: float = 10.0
    use_clipped_value_loss: bool = True
    use_value_active_masks: bool = True
    use_policy_active_masks: bool = True
    # False (on-policy's default): a time-limit truncation ends the episode like
    # a termination, with no bootstrap. True: this repo's bootstrap (value the
    # real successor before the reset, add gamma * V to the reward). NOT
    # on-policy's own True path, which zeroes the truncated step's advantage.
    use_proper_time_limits: bool = False
    use_linear_lr_decay: bool = False
    data_chunk_length: int = 10
    n_eval_episodes: int = 32
    eval_interval: int = 25  # updates between deterministic evals
    # Not on-policy's: a learned manager that draws, every step, a show/hide
    # mask over the POIs from the env's global state (see manager.py). What
    # the mask acts on is set by manager_masks_observation and
    # manager_masks_reward (at least one must be on). Needs the env's global
    # state (rover `env.global_state: true`).
    use_poi_manager: bool = False
    # Initial Bernoulli logit bias of the manager per POI: at 3.0 each
    # POI starts shown with probability sigmoid(3) = 0.95, independently, so
    # every POI is shown with probability 0.95^P (0.86 at 3 POIs, 0.75 at 6).
    manager_init_bias: float = 3.0
    # Not on-policy's: the manager's mask hides the POIs it does not show from
    # every rover's observation, in training, evaluation and view. Default
    # True, the manager's behaviour before the key existed (2026-12-07). It
    # acts only with use_poi_manager. Not in run.META_FIELDS, so a resume does
    # not check it.
    manager_masks_observation: bool = True
    # Not on-policy's: the manager's mask gates what the rovers are paid
    # during training. A POI it hides is left out of the rovers' reward, but
    # the world is not masked: the POI still pays into the team reward G and
    # drains its budget, and the manager trains on G (since 2026-12-07;
    # before, a hidden POI paid nothing, kept its budget, and both learners
    # trained on the gated reward). Evaluation and view stay ungated (there
    # the mask acts only through manager_masks_observation). With
    # manager_masks_observation false, the rovers sense every POI and are paid
    # only by the shown ones. Needs use_poi_manager. Not in run.META_FIELDS,
    # so a resume does not check it.
    manager_masks_reward: bool = False
    # Not on-policy's: when the manager decides and what it learns from.
    # "per_step" (default, the manager before 2026-12-07): every step, from
    # the env's global state, trained by PPO on the team reward G.
    # "per_update": a context-free bandit (P Bernoulli logits, no input) that
    # draws one mask per PPO update, applied to every env and step of that
    # update's rollout, and is rewarded by the rovers' learning progress: the
    # deterministic evaluation return on the true task after the update minus
    # before it, from the same spawns. Evaluation never uses it. Not in
    # run.META_FIELDS, so a resume does not check it.
    manager_action_resolution: str = "per_step"
    # The per-update bandit's Adam learning rate. Adam moves a logit by about
    # this much per update, so 0.05 allows about 78 logit units over the
    # ~1,560 updates of a 1e7-step run (the rovers' 5e-4 would allow 0.8).
    # Untuned.
    manager_update_lr: float = 0.05
    # Decay of the per-update bandit's baseline, a bias-corrected moving
    # average of the earlier updates' progress.
    manager_progress_baseline_decay: float = 0.9
    # Not on-policy's: the rovers' critic also reads the manager's mask of the
    # step, V(s, mask), its input the global state followed by the P mask
    # bits. The mask is drawn before the rovers act, so it is a valid baseline
    # for them, and the draw no longer adds noise to their advantages. The
    # manager's own critic is unchanged. Needs use_poi_manager. It changes the
    # critic's input width, so a resume under the other value fails the load's
    # shape check (it is not in run.META_FIELDS either).
    critic_sees_manager_mask: bool = False
    # Not on-policy's: the rovers' actor reads the env's global state too, the
    # same values the critic and the POI manager read. Each rover's input is
    # its own observation followed by its own copy of the global state, its
    # own position first (rover `env.agent_global_state`). It tests whether
    # the manager's privileged information alone explains its gain. Needs the
    # env's global state (rover `env.global_state: true`). Combines with
    # use_poi_manager: the observation part is then the masked one, while the
    # global state part shows every POI. It changes the actor's input width,
    # so a resume under the other value fails the load's shape check (it is
    # not in run.META_FIELDS).
    actor_sees_global_state: bool = False


@dataclass
class Model_Params:
    # No default, so a model group must set it: `model=mlp` (mappo_jax's group)
    # fails here with a TypeError before any results directory is created,
    # instead of writing into mappo_jax's results path.
    use_recurrent_policy: bool
    hidden_size: int = 64
    layer_N: int = 1
    use_ReLU: bool = True
    use_feature_normalization: bool = True
    gain: float = 0.01
    recurrent_N: int = 1


@dataclass
class Experiment:
    device: str
    model_params: Model_Params
    params: Params


@dataclass(frozen=True)
class RMAPPOConfig:
    """Resolved config consumed by the jitted train functions.

    `n_steps` / `n_envs` / `n_total_steps` are the attribute names the inherited
    `MAPPO_JAX_Runner.train` loop reads.
    """

    n_envs: int
    n_steps: int
    n_total_steps: int
    n_epochs: int = 15
    n_minibatches: int = 1
    parameter_sharing: bool = True
    lr: float = 5e-4
    critic_lr: float = 5e-4
    opti_eps: float = 1e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    eps_clip: float = 0.2
    ent_coef: float = 0.01
    val_coef: float = 1.0
    use_max_grad_norm: bool = True
    grad_clip: float = 10.0
    use_valuenorm: bool = True
    use_huber_loss: bool = True
    huber_delta: float = 10.0
    use_clipped_value_loss: bool = True
    use_value_active_masks: bool = True
    use_policy_active_masks: bool = True
    use_proper_time_limits: bool = False
    use_linear_lr_decay: bool = False
    data_chunk_length: int = 10
    n_eval_episodes: int = 32
    eval_interval: int = 25
    use_poi_manager: bool = False
    manager_init_bias: float = 3.0
    manager_masks_observation: bool = True
    manager_masks_reward: bool = False
    manager_action_resolution: str = "per_step"
    manager_update_lr: float = 0.05
    manager_progress_baseline_decay: float = 0.9
    critic_sees_manager_mask: bool = False
    actor_sees_global_state: bool = False
    use_recurrent_policy: bool = True
    hidden_size: int = 64
    layer_N: int = 1
    use_ReLU: bool = True
    use_feature_normalization: bool = True
    gain: float = 0.01
    recurrent_N: int = 1

    @property
    def chunk_length(self) -> int:
        """Steps per training sequence: `data_chunk_length` for the recurrent
        policy, 1 (independent rows) for the feedforward one."""
        return self.data_chunk_length if self.use_recurrent_policy else 1


def make_config(params: Params, model_params: Model_Params, n_envs: int):
    """Resolve the Hydra blocks into an `RMAPPOConfig`. Pure (no env).

    Under the recurrent policy `n_steps` is rounded UP to a multiple of
    `data_chunk_length`, so every training chunk lies inside one (env, agent)
    trajectory. on-policy does not check this and silently builds chunks that
    run across two trajectories. Compare `.n_steps` with `params.n_steps` to see
    whether it moved.
    """
    n_steps = int(params.n_steps)
    if model_params.use_recurrent_policy:
        chunk = int(params.data_chunk_length)
        if chunk < 1:
            raise ValueError(f"data_chunk_length must be >= 1, got {chunk}")
        n_steps = -(-n_steps // chunk) * chunk
    return RMAPPOConfig(
        n_envs=int(n_envs),
        n_steps=n_steps,
        n_total_steps=int(params.n_total_steps),
        n_epochs=params.n_epochs,
        n_minibatches=params.n_minibatches,
        parameter_sharing=params.parameter_sharing,
        lr=params.lr,
        critic_lr=params.critic_lr,
        opti_eps=params.opti_eps,
        gamma=params.gamma,
        gae_lambda=params.lmbda,
        eps_clip=params.eps_clip,
        ent_coef=params.ent_coef,
        val_coef=params.val_coef,
        use_max_grad_norm=params.use_max_grad_norm,
        grad_clip=params.grad_clip,
        use_valuenorm=params.use_valuenorm,
        use_huber_loss=params.use_huber_loss,
        huber_delta=params.huber_delta,
        use_clipped_value_loss=params.use_clipped_value_loss,
        use_value_active_masks=params.use_value_active_masks,
        use_policy_active_masks=params.use_policy_active_masks,
        use_proper_time_limits=params.use_proper_time_limits,
        use_linear_lr_decay=params.use_linear_lr_decay,
        data_chunk_length=params.data_chunk_length,
        n_eval_episodes=params.n_eval_episodes,
        eval_interval=params.eval_interval,
        use_poi_manager=params.use_poi_manager,
        manager_init_bias=params.manager_init_bias,
        manager_masks_observation=params.manager_masks_observation,
        manager_masks_reward=params.manager_masks_reward,
        manager_action_resolution=str(params.manager_action_resolution),
        manager_update_lr=float(params.manager_update_lr),
        manager_progress_baseline_decay=float(params.manager_progress_baseline_decay),
        critic_sees_manager_mask=params.critic_sees_manager_mask,
        actor_sees_global_state=params.actor_sees_global_state,
        **dataclasses.asdict(model_params),
    )


class Transition(NamedTuple):
    """One rollout step across all envs (leading dim n_steps after the scan).

    The fields mirror on-policy's `SharedReplayBuffer`: `actor_h` / `critic_h`
    are its `rnn_states` / `rnn_states_critic` and `mask` its `masks`, all for
    the step's own observation. Unlike the buffer, the centralized state is
    stored once per env, not once per agent; the sampler repeats it per agent.
    """

    # (n_envs, n_agents, actor input width): what the rovers' actor read, the
    # observation (plus each agent's global state under actor_sees_global_state)
    obs: jax.Array
    # (n_envs, critic input width): the rovers' critic input, the global state
    # (plus the manager's mask under critic_sees_manager_mask)
    global_state: jax.Array
    # GRU hidden states the step started from, BEFORE `mask` is applied:
    # `actor_h` (n_envs, n_agents, recurrent_N, hidden_size), `critic_h`
    # (n_envs, recurrent_N, hidden_size) as the critic runs once per env; a
    # scalar placeholder for the feedforward policy.
    actor_h: jax.Array
    critic_h: jax.Array
    # (n_envs,) 0.0 when this observation starts a new episode (the hidden state
    # is reset before the step), else 1.0.
    mask: jax.Array
    action: jax.Array  # (n_envs, n_agents, action_dim) | (n_envs, n_agents)
    log_prob: jax.Array  # (n_envs, n_agents)
    value: jax.Array  # (n_envs, n_agents) NORMALIZED critic output
    reward: jax.Array  # (n_envs, n_agents) each agent's reward (the team's, or its own)
    done: jax.Array  # (n_envs,) terminated | truncated
    # (n_envs, n_agents) 1.0 when the agent took a real decision this step
    # (info["active"]; all ones for envs that do not emit it).
    active_mask: jax.Array
    # (n_envs, n_agents, action_dim) legal-action mask for envs with an
    # `avail_actions` hook, else a scalar placeholder.
    action_mask: jax.Array
    team_reward: jax.Array  # (n_envs,) info["task_reward"], logging only
