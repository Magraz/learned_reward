"""Build rover envs from the Hydra ``conf/env/rover_*.yaml`` groups.

Each POI layout is one env group (a "variant"); ``rover_2poi_c2`` is the
default. ``train.py`` builds it through ``mappo_jax.run.make_env`` for the JAX
stacks (``algorithm=mappo_jax`` / ``rmappo_jax``); outside training, build it
from here::

    from environments.rover.config import load_rover_env
    env = load_rover_env("rover_2poi_c2", overrides=["env.n_agents=6"])

``make_rover_env`` rejects unknown keys: nothing else validates an ``env:``
block, and a misindented key would otherwise be silently ignored. The key
check, ``load_env_config``, ``REPO_ROOT`` and ``CONF_DIR`` come from
``environments.config``, shared with the SMAX domain, and are re-exported here.
"""

import copy

from environments import config as _shared
from environments.config import CONF_DIR, REPO_ROOT, load_env_config  # noqa: F401  (re-exported)
from environments.rover.base import BaseRoverEnv
from environments.rover.observations import SectorDensityObservation
from environments.rover.pois import StaticPOIs
from environments.rover.rewards import CouplingDepletionReward
from environments.types import EnvironmentEnum

VARIANT_PREFIX = "rover_"

# ``type:`` value in a yaml block -> component class. Register new
# implementations here to make them selectable from config.
POI_MODELS = {"static": StaticPOIs}
OBSERVATIONS = {"sector_density": SectorDensityObservation}
REWARDS = {"coupling_depletion": CouplingDepletionReward}

_ENV_KEYS = {
    "environment",
    "n_agents",
    "max_steps",
    "world_size",
    "spawn_region",
    "dynamics",
    "observation",
    "reward",
    "pois",
    "global_state",
}
_DYNAMICS_KEYS = {"max_speed", "max_turn"}


def _build_component(registry, block, default_type, what):
    block = dict(block or {})
    kind = block.pop("type", default_type)
    if kind not in registry:
        raise ValueError(f"unknown {what} type {kind!r}; known: {sorted(registry)}")
    return registry[kind](**block)


def make_rover_env(env_cfg):
    """``BaseRoverEnv`` from a resolved ``env:`` block (a plain dict)."""
    # Drops the runner keys (`n_envs`), accepted so one env group serves the
    # training runners too.
    cfg = _shared.checked_env_keys(env_cfg, _ENV_KEYS, EnvironmentEnum.ROVER, "rover")
    for required in ("n_agents", "pois"):
        if required not in cfg:
            raise ValueError(f"rover env config is missing {required!r}")
    dynamics = dict(cfg.get("dynamics") or {})
    unknown = set(dynamics) - _DYNAMICS_KEYS
    if unknown:
        raise ValueError(f"unknown dynamics keys {sorted(unknown)}; allowed {sorted(_DYNAMICS_KEYS)}")

    kwargs = {
        k: cfg[k]
        for k in ("world_size", "spawn_region", "max_steps", "global_state")
        if k in cfg
    }
    return BaseRoverEnv(
        n_agents=cfg["n_agents"],
        pois=_build_component(POI_MODELS, cfg["pois"], "static", "pois"),
        observation=_build_component(
            OBSERVATIONS, cfg.get("observation"), "sector_density", "observation"
        ),
        reward=_build_component(REWARDS, cfg.get("reward"), "coupling_depletion", "reward"),
        **kwargs,
        **dynamics,
    )


# POI keys that make a layout ordered: the order itself and the two flags that
# act through it. `base_env_config` removes all three.
_ORDER_KEYS = ("order", "enforce_order", "hide_until_unlocked")


def base_env_config(env_cfg):
    """The ``env:`` block of ``env_cfg`` with the POI order removed, or ``None``.

    This is the unmodified environment the runners evaluate a trained policy in
    as ``reward_base``. Every POI entry loses ``order``, ``enforce_order`` and
    ``hide_until_unlocked``, and the ``pois`` block loses its defaults for the
    two flags, so ``StaticPOIs``' defaults apply: every order 0, nothing hidden.
    With a single order neither flag can act: any POI whose coupling is met
    pays, and every POI is sensed. Every other key is kept as trained (layout,
    sensing, ``max_steps``, ``hide_when_used_up``, ``reward``).

    Returns ``None`` when the POIs already share one order: there is nothing to
    remove, and the env is its own unmodified environment. Never mutates
    ``env_cfg``.
    """
    entries = env_cfg["pois"]["entries"]
    if len({entry.get("order", 0) for entry in entries}) <= 1:
        return None
    base = copy.deepcopy(dict(env_cfg))
    pois = base["pois"]
    for key in ("enforce_order", "hide_until_unlocked"):
        pois.pop(key, None)
    pois["entries"] = [
        {k: v for k, v in entry.items() if k not in _ORDER_KEYS}
        for entry in pois["entries"]
    ]
    return base


def list_variants():
    """Names of every rover env group under ``conf/env/``."""
    return _shared.list_variants(VARIANT_PREFIX)


def load_rover_env(variant, overrides=()):
    return make_rover_env(load_env_config(variant, overrides))
