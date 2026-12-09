"""JaxMARL's SMAX (StarCraft Multi-Agent Challenge in JAX) under the rover
domain's functional interface.

See ``base.SMAXEnv`` for the interface and what it reconciles, ``config`` to
build a map from its Hydra env group (``conf/env/smax_*.yaml``), and
``rollout`` for random legal play. Trains with ``algorithm=rmappo_jax`` (model
groups ``rmappo``, ``mappo_mlp`` and their ``_noln`` twins).
"""

from environments.smax.base import SMAXEnv
from environments.smax.state import SMAXEnvState

__all__ = ["SMAXEnv", "SMAXEnvState"]
