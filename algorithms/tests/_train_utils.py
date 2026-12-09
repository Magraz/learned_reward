"""Run a trial from a test exactly as ``train.py`` does, on the CPU.

``dispatch`` composes ``conf/config.yaml`` with an env group and overrides,
builds the ``_dispatch`` arguments with ``train._build_dispatch_args``, and runs
the trial into a temporary results directory. ``load_stats`` reads the stats
pickle it wrote. Used by the end-to-end tests (``test_reward_base.py``,
``test_smax_training.py``).
"""

import pickle

import jax
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

import train
from algorithms.algorithms import _dispatch
from environments.config import CONF_DIR

CPU = jax.devices("cpu")[0]
# A non-numeric trial id: the trial uses the first seed (see `conf/seeds`).
TRIAL = "smoke"


def compose_config(group, overrides=()):
    """``conf/config.yaml`` composed with ``env=<group>`` and ``overrides``."""
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        return compose(
            config_name="config",
            overrides=[f"env={group}", f"trial_id={TRIAL}", *overrides],
        )


def dispatch(group, overrides, results_dir, model_name="model"):
    """Run one trial through ``_dispatch`` on the CPU.

    The trial writes ``results_dir/<TRIAL>/{logs,models}``, and ``view=true``
    its figures under ``results_dir/view``. ``model_name`` only names the
    model group in ``train._build_dispatch_args``'s output layout, which
    ``results_dir`` replaces.
    """
    cfg = compose_config(group, overrides)
    args = train._build_dispatch_args(cfg, {"env": group, "model": model_name})
    args["results_dir"] = results_dir
    args["view_dir"] = results_dir / "view"
    with jax.default_device(CPU):
        _dispatch(**args)


def load_stats(results_dir, which="finished"):
    """The stats pickle (``which``: ``finished`` or ``checkpoint``)."""
    with open(results_dir / TRIAL / "logs" / f"training_stats_{which}.pkl", "rb") as f:
        return pickle.load(f)
