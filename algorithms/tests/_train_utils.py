"""Run a trial from a test exactly as ``train.py`` does, on the CPU.

``dispatch`` composes ``conf/config.yaml`` with an env group and overrides,
builds the ``_dispatch`` arguments with ``train._build_dispatch_args``, and runs
the trial into a temporary results directory. ``load_stats`` reads the stats
pickle it wrote. Used by the end-to-end tests (``test_reward_base.py``,
``test_smax_training.py``). ``with_manager_bias`` fixes the ``rmappo_jax``
manager's mask, for the manager tests on the rover (``test_poi_manager.py``)
and on SMAX (``test_smax_training.py``).
"""

import pickle

import jax
import jax.numpy as jnp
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


def with_manager_bias(train_state, bias):
    """``train_state`` with the per-step manager head's bias set to ``bias``
    ``(n_targets,)``. The head's kernel has gain 0.01, so the logits are about
    the bias: +-20 shows or hides a target on every step."""
    manager = train_state.manager
    params = manager.actor_ts.params
    head = {**params["params"]["action_out"], "bias": jnp.asarray(bias, jnp.float32)}
    params = {**params, "params": {**params["params"], "action_out": head}}
    return train_state._replace(
        manager=manager._replace(actor_ts=manager.actor_ts.replace(params=params))
    )
