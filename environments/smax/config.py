"""Build SMAX envs from the Hydra ``conf/env/smax_*.yaml`` groups.

One env group per map; ``smax_3m`` is the base the others inherit. Outside
training, build one from here::

    from environments.smax.config import load_smax_env
    env = load_smax_env("smax_3m", overrides=["env.max_steps=200"])

``make_smax_env`` rejects unknown keys, as ``make_rover_env`` does. The
number of agents is not a key: the map sets it.
"""

from environments import config as _shared
from environments.config import load_env_config
from environments.smax.base import SMAXEnv
from environments.types import EnvironmentEnum

VARIANT_PREFIX = "smax_"

# The `SMAXEnv` arguments a group may set, plus `environment`.
_ENV_KEYS = {
    "environment",
    "map_name",
    "max_steps",
    "enemy_shoots",
    "attack_mode",
    "see_enemy_actions",
    "walls_cause_death",
    "won_battle_bonus",
}


def make_smax_env(env_cfg):
    """``SMAXEnv`` from a resolved ``env:`` block (a plain dict)."""
    if "reward" in env_cfg:
        # The `_diffrew` model groups set `env.reward.mode`.
        raise ValueError(
            "SMAX pays one team reward; difference rewards (the `_diffrew` "
            "model groups, `env.reward`) are not supported"
        )
    # Drops the runner keys (`n_envs`), accepted so one env group serves the
    # training runners too.
    cfg = _shared.checked_env_keys(env_cfg, _ENV_KEYS, EnvironmentEnum.SMAX, "smax")
    if "map_name" not in cfg:
        raise ValueError("smax env config is missing 'map_name'")
    cfg.pop("environment")
    return SMAXEnv(**cfg)


def list_variants():
    """Names of every SMAX env group under ``conf/env/``."""
    return _shared.list_variants(VARIANT_PREFIX)


def load_smax_env(variant, overrides=()):
    return make_smax_env(load_env_config(variant, overrides))
