"""What every domain's config builder shares (rover, SMAX).

Each domain keeps its env groups in ``conf/env/<prefix>*.yaml`` and builds an
env from the resolved ``env:`` block. The parts that do not depend on the
domain live here: composing a group exactly as ``train.py`` does, listing a
domain's groups, and checking an ``env:`` block's keys.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONF_DIR = REPO_ROOT / "conf"

# Keys of an `env:` group that the training runners read and the env does
# not: `n_envs` is the vmap width of the JAX collectors (`mappo_jax`,
# `rmappo_jax`). Every domain's builder accepts and ignores them, so one env
# group serves both.
RUNNER_KEYS = frozenset({"n_envs"})


def checked_env_keys(env_cfg, allowed, environment, domain):
    """The ``env:`` block as a dict without the runner keys, after checking it.

    Raises on a key outside ``allowed`` (plus the runner keys) and on an
    ``environment`` other than ``environment``. Nothing else validates an
    ``env:`` block, and a misspelled or misindented key would otherwise be
    ignored silently.

    Args:
        env_cfg: the resolved ``env:`` block.
        allowed: the keys the domain's env reads, ``environment`` included.
        environment: the ``EnvironmentEnum`` member the block must name.
        domain: the domain's name in the error message (``"rover"``).
    """
    cfg = {k: v for k, v in dict(env_cfg).items() if k not in RUNNER_KEYS}
    unknown = set(cfg) - set(allowed)
    if unknown:
        raise ValueError(
            f"unknown {domain} env keys {sorted(unknown)}; "
            f"allowed {sorted(set(allowed) | RUNNER_KEYS)}"
        )
    if cfg.get("environment") != environment:
        raise ValueError(
            f"environment must be {environment.value!r}, got {cfg.get('environment')!r}"
        )
    return cfg


def list_variants(prefix):
    """Names of every env group under ``conf/env/`` that starts with ``prefix``."""
    return sorted(p.stem for p in (CONF_DIR / "env").glob(f"{prefix}*.yaml"))


def load_env_config(variant, overrides=()):
    """Compose ``conf/config.yaml`` with ``env=<variant>``; return the env block.

    The same composition as ``train.py``, so a variant resolves here exactly
    as it would in training. ``overrides`` are ordinary Hydra overrides such
    as ``"env.max_steps=200"``.
    """
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name="config", overrides=[f"env={variant}", *overrides])
    return OmegaConf.to_container(cfg.env, resolve=True)
